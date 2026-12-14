"""Minimal bar-level split, cut, space, and concatenate utilities for music track classes."""

from __future__ import annotations

import math
from typing import Any, List, Sequence, Union

import numpy as np

from drum import DrumTrack
from utils import MelodyTrack, array_to_midi, array_to_wav


class _DrumRollTrack(MelodyTrack):
    """Internal MelodyTrack-compatible wrapper for edited DrumTrack objects."""

    def to_midi(self, output_path=None, fs: float = 100.0):
        return array_to_midi(
            self.to_array(fs=fs),
            output_path=output_path,
            fs=fs,
            programs=[0],
            is_drums=[True],
            tempo=float(self.bar_bpms[0]),
        )

    def to_wav(self, wav_path, fs: float = 100.0, sr: int = 44100) -> np.ndarray:
        return array_to_wav(
            self.to_array(fs=fs),
            wav_path=wav_path,
            fs=fs,
            sr=sr,
            programs=[0],
            is_drums=[True],
            tempo=float(self.bar_bpms[0]),
        )


def _drum_to_grid_roll(drum: DrumTrack) -> np.ndarray:
    """Convert DrumTrack's 16th-note pattern into a (2, 128, S) grid roll."""
    seq = drum.pattern
    roll = np.zeros((2, 128, len(seq)), dtype=np.float32)
    weak_vel = float(max(1, int(round(drum.velocity * drum.weak_ratio))))
    strong_vel = float(drum.velocity)
    for i, hit in enumerate(seq):
        if hit == 0:
            continue
        pitch = drum.strong_pitch if hit == 2 else drum.weak_pitch
        roll[0, pitch, i] = strong_vel if hit == 2 else weak_vel
        roll[1, pitch, i] = 1.0
    return roll


def _extract_grid(music: Any) -> tuple[np.ndarray, np.ndarray, int, float, tuple[int, int]]:
    """Extract (roll, bar_bpms, steps_per_bar, base_bpm, (num, den)) from any track."""
    if isinstance(music, DrumTrack):
        roll = _drum_to_grid_roll(music)
        bar_bpms = np.full(music.bars, music.bpm, dtype=np.float32)
        return roll, bar_bpms, music.steps_per_bar, music.bpm, (music.num, music.den)
    if isinstance(music, MelodyTrack):
        return (
            music.roll.copy(),
            music.bar_bpms.copy(),
            music.steps_per_bar,
            music.bpm,
            (music.num, music.den),
        )
    raise TypeError(f"Unsupported music class: {type(music).__name__}")


def _rebuild_track(
    template: Any,
    roll: np.ndarray,
    bar_bpms: np.ndarray,
) -> MelodyTrack:
    """Rebuild a track instance preserving the template's class metadata."""
    if isinstance(template, (DrumTrack, _DrumRollTrack)):
        return _DrumRollTrack(
            roll=roll,
            time_signature=(template.num, template.den),
            bpm=float(bar_bpms[0]),
            program=0,
            bar_bpms=bar_bpms,
        )
    return MelodyTrack(
        roll=roll,
        time_signature=(template.num, template.den),
        bpm=float(bar_bpms[0]),
        key=getattr(template, "key", "C"),
        program=getattr(template, "program", 0),
        bar_bpms=bar_bpms,
    )


def split(music: Any, mask: Sequence[Union[int, bool]]) -> Union[Any, List[Any]]:
    """Split music into len(mask) segments by bar and keep those marked 1/True.

    When total bars is not divisible by len(mask), segments round outward
    (err on keeping more bars). Returns a single track object if exactly one
    entry in ``mask`` is truthy, or a list of track objects (with a printed
    notice) if multiple entries are truthy.
    """
    flags = [bool(x) for x in mask]
    n = len(flags)
    if n == 0 or not any(flags):
        raise ValueError("mask must be non-empty and contain at least one 1/True.")

    roll, bar_bpms, spb, _, _ = _extract_grid(music)
    total_bars = len(bar_bpms)
    segments = []

    for i, keep in enumerate(flags):
        if not keep:
            continue
        b0 = math.floor(i * total_bars / n)
        b1 = math.ceil((i + 1) * total_bars / n)
        b1 = max(b0 + 1, min(total_bars, b1))
        seg_roll = roll[:, :, b0 * spb : b1 * spb].copy()
        seg_bpms = bar_bpms[b0:b1].copy()
        segments.append(_rebuild_track(music, seg_roll, seg_bpms))

    if len(segments) == 1:
        return segments[0]

    print(f"[split] 已按 {mask} 切分为 {len(segments)} 个音乐片段并作为列表返回。")
    return segments


def cut(music: Any, n_bars: int) -> Any:
    """Trim bars from the start (n_bars > 0) or end (n_bars < 0)."""
    roll, bar_bpms, spb, _, _ = _extract_grid(music)
    total_bars = len(bar_bpms)
    k = int(n_bars)

    if k == 0:
        return _rebuild_track(music, roll, bar_bpms)
    if abs(k) >= total_bars:
        raise ValueError(f"Cannot cut {abs(k)} bars from a {total_bars}-bar track.")

    if k > 0:
        new_roll = roll[:, :, k * spb :].copy()
        new_bpms = bar_bpms[k:].copy()
    else:
        end_bar = total_bars + k
        new_roll = roll[:, :, : end_bar * spb].copy()
        new_bpms = bar_bpms[:end_bar].copy()

    return _rebuild_track(music, new_roll, new_bpms)


def space(music: Any, n_bars: int) -> Any:
    """Insert empty rest bars before the start (n_bars > 0) or after the end (n_bars < 0)."""
    roll, bar_bpms, spb, base_bpm, _ = _extract_grid(music)
    k = int(n_bars)
    if k == 0:
        return _rebuild_track(music, roll, bar_bpms)

    pad_bars = abs(k)
    pad_steps = pad_bars * spb
    pad_bpms = np.full(pad_bars, float(base_bpm), dtype=np.float32)

    if k > 0:
        new_roll = np.pad(roll, ((0, 0), (0, 0), (pad_steps, 0)))
        new_bpms = np.concatenate([pad_bpms, bar_bpms])
    else:
        new_roll = np.pad(roll, ((0, 0), (0, 0), (0, pad_steps)))
        new_bpms = np.concatenate([bar_bpms, pad_bpms])

    return _rebuild_track(music, new_roll, new_bpms)


def cat(musics: Sequence[Any]) -> Any:
    """Concatenate a sequence of music track objects in order."""
    items = list(musics)
    if not items:
        raise ValueError("musics list must not be empty.")

    rolls = []
    bpms_list = []
    ref_spb = None

    for m in items:
        roll, bar_bpms, spb, _, _ = _extract_grid(m)
        if ref_spb is None:
            ref_spb = spb
        elif spb != ref_spb:
            raise ValueError(f"Time signature mismatch: {spb} vs {ref_spb} steps/bar.")
        rolls.append(roll)
        bpms_list.append(bar_bpms)

    return _rebuild_track(
        items[0],
        np.concatenate(rolls, axis=-1),
        np.concatenate(bpms_list, axis=0),
    )