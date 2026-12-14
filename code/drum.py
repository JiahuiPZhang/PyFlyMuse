"""Minimal drum track generator compatible with utils.py."""

from __future__ import annotations

from typing import Iterable, Sequence, Tuple, Union

import numpy as np

from utils import PathLike, array_to_midi, array_to_wav

TimeSig = Union[str, Tuple[int, int]]


def _parse_time_signature(ts: TimeSig) -> Tuple[int, int]:
    if isinstance(ts, str):
        num, den = ts.strip().split("/")
        return int(num), int(den)
    return int(ts[0]), int(ts[1])


class DrumTrack:
    """16th-note grid drum pattern with BPM, dynamics, and bar-repetition support.

    Pattern values:
        0 = rest, 1 = weak hit, 2 = strong hit.
    """

    def __init__(
        self,
        time_signature: TimeSig = "4/4",
        bpm: float = 120.0,
        velocity: int = 100,
        pattern: Sequence[int] | None = None,
        bars: int = 1,
        strong_pitch: int = 36,  # GM Kick
        weak_pitch: int = 42,    # GM Closed Hi-Hat
        weak_ratio: float = 0.6,
    ) -> None:
        self.num, self.den = _parse_time_signature(time_signature)
        if 16 % self.den != 0:
            raise ValueError(f"Unsupported beat unit /{self.den}; must divide 16.")
        if bpm <= 0:
            raise ValueError(f"bpm must be positive, got {bpm}")

        self.bpm = float(bpm)
        self.velocity = int(np.clip(velocity, 1, 127))
        self.bars = max(1, int(bars))
        self.strong_pitch = int(np.clip(strong_pitch, 0, 127))
        self.weak_pitch = int(np.clip(weak_pitch, 0, 127))
        self.weak_ratio = float(weak_ratio)

        self.steps_per_bar = self.num * (16 // self.den)
        if pattern is None:
            # Default: strong hit (2) on every quarter note (every 4 sixteenth steps)
            self.unit_pattern = np.array(
                [2 if i % 4 == 0 else 0 for i in range(self.steps_per_bar)],
                dtype=np.int8,
            )
        else:
            arr = np.asarray(pattern, dtype=np.int8)
            if arr.ndim != 1 or len(arr) != self.steps_per_bar:
                raise ValueError(
                    f"Pattern length must be {self.steps_per_bar} for {self.num}/{self.den}, got {len(arr)}"
                )
            self.unit_pattern = arr

    @property
    def step_sec(self) -> float:
        """Duration of one 16th note in seconds (1 beat = quarter note = 60/bpm)."""
        return 15.0 / self.bpm

    @property
    def pattern(self) -> np.ndarray:
        """Full 1D step sequence expanded across ``self.bars``."""
        return np.tile(self.unit_pattern, self.bars)

    @property
    def duration(self) -> float:
        """Total duration in seconds."""
        return len(self.pattern) * self.step_sec

    def repeat(self, bars: int) -> DrumTrack:
        """Return a new DrumTrack repeated for ``bars`` bars."""
        return DrumTrack(
            time_signature=(self.num, self.den),
            bpm=self.bpm,
            velocity=self.velocity,
            pattern=self.unit_pattern,
            bars=bars,
            strong_pitch=self.strong_pitch,
            weak_pitch=self.weak_pitch,
            weak_ratio=self.weak_ratio,
        )

    def __mul__(self, bars: int) -> DrumTrack:
        return self.repeat(self.bars * int(bars))

    def __rmul__(self, bars: int) -> DrumTrack:
        return self.__mul__(bars)

    def to_array(self, fs: float = 100.0) -> np.ndarray:
        """Convert to ``(2, 128, T)`` float32 piano-roll compatible with ``utils``."""
        seq = self.pattern
        num_frames = max(1, int(round(self.duration * fs)))
        roll = np.zeros((2, 128, num_frames), dtype=np.float32)

        weak_vel = float(max(1, int(round(self.velocity * self.weak_ratio))))
        strong_vel = float(self.velocity)

        for i, hit in enumerate(seq):
            if hit == 0:
                continue
            start_idx = min(num_frames - 1, int(round(i * self.step_sec * fs)))
            end_idx = min(num_frames, int(round((i + 1) * self.step_sec * fs)))
            end_idx = max(start_idx + 1, end_idx)

            pitch = self.strong_pitch if hit == 2 else self.weak_pitch
            vel = strong_vel if hit == 2 else weak_vel
            roll[0, pitch, start_idx:end_idx] = vel
            roll[1, pitch, start_idx] = 1.0

        return roll

    def to_midi(self, output_path: PathLike | None = None, fs: float = 100.0):
        """Export drum track to a ``PrettyMIDI`` object (and optional ``.mid`` file)."""
        return array_to_midi(
            self.to_array(fs=fs),
            output_path=output_path,
            fs=fs,
            programs=[0],
            is_drums=[True],
            tempo=self.bpm,
        )

    def to_wav(self, wav_path: PathLike, fs: float = 100.0, sr: int = 44100) -> np.ndarray:
        """Export drum track directly to a WAV file."""
        return array_to_wav(
            self.to_array(fs=fs),
            wav_path=wav_path,
            fs=fs,
            sr=sr,
            programs=[0],
            is_drums=[True],
            tempo=self.bpm,
        )


def combine_tracks(tracks: Iterable[np.ndarray]) -> np.ndarray:
    """Pad and stack ``(2, 128, T_i)`` track arrays into ``(N, 2, 128, T_max)`` for ``utils``."""
    arrays = [np.asarray(t, dtype=np.float32) for t in tracks]
    max_t = max(a.shape[-1] for a in arrays)
    padded = [
        np.pad(a, ((0, 0), (0, 0), (0, max_t - a.shape[-1]))) if a.shape[-1] < max_t else a
        for a in arrays
    ]
    return np.stack(padded, axis=0)