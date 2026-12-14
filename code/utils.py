"""Minimal utilities for converting between MIDI, NumPy piano-roll arrays, and WAV audio.

Array representation:
    - Multi-instrument shape: ``(N, 2, 128, T)``
    - Single-instrument shape (when ``merge_instruments=True``): ``(2, 128, T)``
    - Channel 0 (``[0, pitch, t]``): MIDI velocity in ``[0, 127]``. ``0`` denotes a rest/silence.
    - Channel 1 (``[1, pitch, t]``): Note onset flag (``1.0`` = new attack/re-articulation,
      ``0.0`` = sustained/tied continuation or rest). This distinguishes a tied/held note
      from consecutive re-articulated notes of the same pitch.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Union

import numpy as np
import pretty_midi
from scipy.io import wavfile

MidiInput = Union[str, Path, pretty_midi.PrettyMIDI]
PathLike = Union[str, Path]


# ---------------------------------------------------------------------------
# 1. MIDI <-> NumPy Array
# ---------------------------------------------------------------------------


def load_midi(midi_input: MidiInput) -> pretty_midi.PrettyMIDI:
    """Load a ``PrettyMIDI`` object from a file path or pass through an existing one."""
    if isinstance(midi_input, pretty_midi.PrettyMIDI):
        return midi_input
    if isinstance(midi_input, (str, Path)):
        return pretty_midi.PrettyMIDI(str(midi_input))
    raise TypeError(f"Unsupported midi_input type: {type(midi_input).__name__}")


def _instrument_to_pianoroll(
    instrument: pretty_midi.Instrument,
    num_frames: int,
    fs: float,
) -> np.ndarray:
    """Convert a single ``pretty_midi.Instrument`` into a ``(2, 128, T)`` float32 array.

    Channel 0 stores velocity (0 for rest, 1..127 for active note).
    Channel 1 stores onset flags (1.0 at each note's start frame, 0.0 for sustain/tie).
    """
    roll = np.zeros((2, 128, num_frames), dtype=np.float32)
    for note in instrument.notes:
        pitch = int(np.clip(note.pitch, 0, 127))
        vel = float(np.clip(note.velocity, 1, 127))

        start_idx = max(0, int(round(note.start * fs)))
        end_idx = int(round(note.end * fs))
        if end_idx <= start_idx:
            end_idx = start_idx + 1
        if start_idx >= num_frames:
            continue
        end_idx = min(end_idx, num_frames)

        # Preserve maximum velocity when overlapping notes share the same pitch
        roll[0, pitch, start_idx:end_idx] = np.maximum(
            roll[0, pitch, start_idx:end_idx], vel
        )
        # Mark explicit onset so consecutive/overlapping same-pitch notes are not merged
        roll[1, pitch, start_idx] = 1.0

    return roll


def midi_to_array(
    midi_input: MidiInput,
    fs: float = 100.0,
    merge_instruments: bool = False,
) -> np.ndarray:
    """Convert any MIDI file or ``PrettyMIDI`` object into a NumPy piano-roll array.

    Args:
        midi_input: Path to a ``.mid``/``.midi`` file or a ``pretty_midi.PrettyMIDI`` object.
        fs: Time resolution in frames per second (default ``100.0`` -> 10 ms per frame).
        merge_instruments: If ``True``, merge all instruments into a ``(2, 128, T)`` array.
            If ``False`` (default), return ``(N, 2, 128, T)`` preserving each track.

    Returns:
        ``np.ndarray`` of dtype ``np.float32`` representing polyphonic notes, rests,
        velocities, and tie/re-attack boundaries.
    """
    if fs <= 0:
        raise ValueError(f"fs must be positive, got {fs}")

    pm = load_midi(midi_input)
    end_time = pm.get_end_time()
    num_frames = max(1, int(np.ceil(end_time * fs)))

    if not pm.instruments:
        shape = (2, 128, num_frames) if merge_instruments else (1, 2, 128, num_frames)
        return np.zeros(shape, dtype=np.float32)

    rolls = [
        _instrument_to_pianoroll(inst, num_frames=num_frames, fs=fs)
        for inst in pm.instruments
    ]
    stacked = np.stack(rolls, axis=0)  # (N, 2, 128, T)

    if not merge_instruments:
        return stacked

    merged = np.zeros((2, 128, num_frames), dtype=np.float32)
    merged[0] = np.max(stacked[:, 0], axis=0)
    merged[1] = np.max(stacked[:, 1], axis=0)
    return merged


def _normalize_array_shape(array: np.ndarray) -> np.ndarray:
    """Normalize input array to ``(N, 2, 128, T)`` float32 format.

    Accepts:
        - ``(128, T)``: single-instrument velocity roll (auto-infers onsets on rising edges)
        - ``(2, 128, T)``: single-instrument velocity + onset roll
        - ``(N, 2, 128, T)``: multi-instrument velocity + onset roll
    """
    arr = np.asarray(array, dtype=np.float32)
    if arr.ndim == 2:
        if arr.shape[0] != 128:
            raise ValueError(f"Expected shape (128, T), got {arr.shape}")
        onsets = np.zeros_like(arr)
        active = arr > 0
        onsets[:, 0] = active[:, 0].astype(np.float32)
        if arr.shape[1] > 1:
            onsets[:, 1:] = (active[:, 1:] & ~active[:, :-1]).astype(np.float32)
        arr = np.stack([arr, onsets], axis=0)[None, ...]
    elif arr.ndim == 3:
        if arr.shape[:2] != (2, 128):
            raise ValueError(f"Expected shape (2, 128, T), got {arr.shape}")
        arr = arr[None, ...]
    elif arr.ndim == 4:
        if arr.shape[1:3] != (2, 128):
            raise ValueError(f"Expected shape (N, 2, 128, T), got {arr.shape}")
    else:
        raise ValueError(
            f"Unsupported array ndim={arr.ndim}; expected 2D, 3D, or 4D array."
        )
    return arr


def _pianoroll_to_instrument(
    roll: np.ndarray,
    fs: float,
    program: int = 0,
    is_drum: bool = False,
    name: str = "",
) -> pretty_midi.Instrument:
    """Convert a ``(2, 128, T)`` piano-roll array into a ``pretty_midi.Instrument``."""
    vel_roll = roll[0]
    onset_roll = roll[1]
    num_frames = vel_roll.shape[1]

    instrument = pretty_midi.Instrument(
        program=int(np.clip(program, 0, 127)),
        is_drum=bool(is_drum),
        name=name,
    )

    for pitch in range(128):
        v_seq = vel_roll[pitch]
        o_seq = onset_roll[pitch]

        active_start: int | None = None
        active_vel: int = 0

        for t in range(num_frames):
            v = float(v_seq[t])
            is_onset = float(o_seq[t]) >= 0.5

            if v > 0.0:
                if active_start is None:
                    # Rising edge from rest starts a new note
                    active_start = t
                    active_vel = int(np.clip(round(v), 1, 127))
                elif is_onset:
                    # Explicit re-articulation ends previous note and starts a new one
                    instrument.notes.append(
                        pretty_midi.Note(
                            velocity=active_vel,
                            pitch=pitch,
                            start=active_start / fs,
                            end=t / fs,
                        )
                    )
                    active_start = t
                    active_vel = int(np.clip(round(v), 1, 127))
                # Otherwise: tied/sustained continuation (keep active_start)
            else:
                if active_start is not None:
                    instrument.notes.append(
                        pretty_midi.Note(
                            velocity=active_vel,
                            pitch=pitch,
                            start=active_start / fs,
                            end=t / fs,
                        )
                    )
                    active_start = None
                    active_vel = 0

        if active_start is not None:
            instrument.notes.append(
                pretty_midi.Note(
                    velocity=active_vel,
                    pitch=pitch,
                    start=active_start / fs,
                    end=num_frames / fs,
                )
            )

    return instrument


def array_to_midi(
    array: np.ndarray,
    output_path: PathLike | None = None,
    fs: float = 100.0,
    programs: Iterable[int] | None = None,
    is_drums: Iterable[bool] | None = None,
    tempo: float = 120.0,
) -> pretty_midi.PrettyMIDI:
    """Inverse of ``midi_to_array``: convert a NumPy piano-roll array to ``PrettyMIDI``.

    Args:
        array: NumPy array of shape ``(N, 2, 128, T)``, ``(2, 128, T)``, or ``(128, T)``.
        output_path: Optional path to write the resulting ``.mid`` file.
        fs: Frame rate used when encoding the array (frames per second).
        programs: Optional General MIDI program numbers (0-127) per instrument.
        is_drums: Optional drum-track flags per instrument.
        tempo: Initial tempo in BPM for the created ``PrettyMIDI`` object.

    Returns:
        Constructed ``pretty_midi.PrettyMIDI`` instance.
    """
    if fs <= 0:
        raise ValueError(f"fs must be positive, got {fs}")

    rolls = _normalize_array_shape(array)
    num_inst = rolls.shape[0]

    prog_list = list(programs) if programs is not None else [0] * num_inst
    drum_list = list(is_drums) if is_drums is not None else [False] * num_inst

    if len(prog_list) != num_inst:
        raise ValueError(
            f"Length of programs ({len(prog_list)}) must match instruments ({num_inst})"
        )
    if len(drum_list) != num_inst:
        raise ValueError(
            f"Length of is_drums ({len(drum_list)}) must match instruments ({num_inst})"
        )

    pm = pretty_midi.PrettyMIDI(initial_tempo=float(tempo))
    for idx in range(num_inst):
        inst = _pianoroll_to_instrument(
            rolls[idx],
            fs=fs,
            program=prog_list[idx],
            is_drum=drum_list[idx],
            name=f"track_{idx}",
        )
        pm.instruments.append(inst)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        pm.write(str(out))

    return pm


# ---------------------------------------------------------------------------
# 2 & 3. MIDI / NumPy Array -> WAV
# ---------------------------------------------------------------------------


def _normalize_audio_to_int16(audio: np.ndarray, peak: float = 0.95) -> np.ndarray:
    """Normalize a floating-point waveform and convert it to 16-bit PCM."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return np.zeros(1, dtype=np.int16)

    max_abs = float(np.max(np.abs(arr)))
    if max_abs > 0.0:
        arr = arr * (float(peak) / max_abs)
    return np.clip(arr * 32767.0, -32767.0, 32767.0).astype(np.int16)


def _pretty_midi_to_audio(
    pm: pretty_midi.PrettyMIDI,
    sr: int = 44100,
    use_fluidsynth: bool = False,
) -> np.ndarray:
    """Synthesize a ``PrettyMIDI`` object into a normalized 16-bit PCM waveform."""
    if sr <= 0:
        raise ValueError(f"Sample rate sr must be positive, got {sr}")

    if use_fluidsynth:
        raw_audio = pm.fluidsynth(fs=sr)
    else:
        raw_audio = pm.synthesize(fs=sr)

    return _normalize_audio_to_int16(raw_audio)


def midi_to_wav(
    midi_input: MidiInput,
    wav_path: PathLike,
    sr: int = 44100,
    use_fluidsynth: bool = False,
) -> np.ndarray:
    """Convert a MIDI file (or ``PrettyMIDI`` object) into a WAV audio file.

    Args:
        midi_input: Input ``.mid`` path or ``pretty_midi.PrettyMIDI`` object.
        wav_path: Destination ``.wav`` file path.
        sr: Audio sample rate in Hz (default ``44100``).
        use_fluidsynth: Use ``pm.fluidsynth`` instead of ``pm.synthesize`` if available.

    Returns:
        The written 16-bit PCM NumPy audio array.
    """
    pm = load_midi(midi_input)
    audio_int16 = _pretty_midi_to_audio(pm, sr=sr, use_fluidsynth=use_fluidsynth)

    out = Path(wav_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(out), sr, audio_int16)
    return audio_int16


def array_to_wav(
    array: np.ndarray,
    wav_path: PathLike,
    fs: float = 100.0,
    sr: int = 44100,
    programs: Iterable[int] | None = None,
    is_drums: Iterable[bool] | None = None,
    tempo: float = 120.0,
    use_fluidsynth: bool = False,
) -> np.ndarray:
    """Convert a NumPy piano-roll array from ``midi_to_array`` into a WAV audio file.

    Args:
        array: NumPy array of shape ``(N, 2, 128, T)``, ``(2, 128, T)``, or ``(128, T)``.
        wav_path: Destination ``.wav`` file path.
        fs: Frame rate of the piano-roll array (frames per second).
        sr: Audio sample rate in Hz (default ``44100``).
        programs: Optional General MIDI program numbers per instrument.
        is_drums: Optional drum-track flags per instrument.
        tempo: Initial tempo in BPM.
        use_fluidsynth: Use ``pm.fluidsynth`` instead of ``pm.synthesize`` if available.

    Returns:
        The written 16-bit PCM NumPy audio array.
    """
    pm = array_to_midi(
        array=array,
        output_path=None,
        fs=fs,
        programs=programs,
        is_drums=is_drums,
        tempo=tempo,
    )
    return midi_to_wav(pm, wav_path=wav_path, sr=sr, use_fluidsynth=use_fluidsynth)


# ---------------------------------------------------------------------------
# 4. MelodyTrack, MIDI -> MelodyTrack, & Tuning Actions
# ---------------------------------------------------------------------------

TimeSig = Union[str, tuple[int, int]]
BarAdjust = Union[int, float, Iterable[Union[int, float]]]


def _parse_time_signature(ts: TimeSig) -> tuple[int, int]:
    if isinstance(ts, str):
        num, den = ts.strip().split("/")
        return int(num), int(den)
    return int(ts[0]), int(ts[1])


def _expand_bar_adjust(adjust: BarAdjust, bars: int) -> np.ndarray:
    """将标量或按小节循环的调整序列展开为长度为 bars 的数组（超出部分截断）。"""
    if np.ndim(adjust) == 0:
        return np.full(bars, float(adjust), dtype=np.float32)
    seq = np.asarray(list(adjust), dtype=np.float32).ravel()
    if seq.size == 0:
        return np.zeros(bars, dtype=np.float32)
    reps = int(np.ceil(bars / seq.size))
    return np.tile(seq, reps)[:bars]


class MelodyTrack:
    """16 分音符网格旋律类，与 DrumTrack 共享拍号与 bpm 规范。"""

    def __init__(
        self,
        roll: np.ndarray,
        time_signature: TimeSig = "4/4",
        bpm: float = 120.0,
        key: str = "C",
        program: int = 0,
        bar_bpms: Iterable[float] | None = None,
    ) -> None:
        self.num, self.den = _parse_time_signature(time_signature)
        if 16 % self.den != 0:
            raise ValueError(f"Unsupported beat unit /{self.den}; must divide 16.")
        if bpm <= 0:
            raise ValueError(f"bpm must be positive, got {bpm}")

        arr = np.asarray(roll, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[0] == 128:
            onsets = np.zeros_like(arr)
            active = arr > 0
            onsets[:, 0] = active[:, 0].astype(np.float32)
            if arr.shape[1] > 1:
                onsets[:, 1:] = (active[:, 1:] & ~active[:, :-1]).astype(np.float32)
            arr = np.stack([arr, onsets], axis=0)
        elif arr.ndim != 3 or arr.shape[:2] != (2, 128):
            raise ValueError(f"Expected shape (2, 128, S) or (128, S), got {arr.shape}")

        self.steps_per_bar = self.num * (16 // self.den)
        self.bpm = float(bpm)
        self.key = str(key)
        self.program = int(np.clip(program, 0, 127))

        # 不足完整小节则用休止符（0）在末尾补齐
        steps = arr.shape[-1]
        rem = steps % self.steps_per_bar
        if rem != 0 or steps == 0:
            pad = self.steps_per_bar - rem if steps > 0 else self.steps_per_bar
            arr = np.pad(arr, ((0, 0), (0, 0), (0, pad)))

        self.roll = arr
        self.bars = self.roll.shape[-1] // self.steps_per_bar
        if bar_bpms is None:
            self.bar_bpms = np.full(self.bars, self.bpm, dtype=np.float32)
        else:
            bpms = np.asarray(list(bar_bpms), dtype=np.float32).ravel()
            if bpms.size != self.bars:
                raise ValueError(f"bar_bpms length ({bpms.size}) != bars ({self.bars})")
            self.bar_bpms = np.maximum(1.0, bpms)

    def to_array(self, fs: float = 100.0) -> np.ndarray:
        """按各小节的 bpm 渲染为 (2, 128, T) 时间帧数组，可直接用于合成。"""
        step_times = np.empty(self.roll.shape[-1] + 1, dtype=np.float64)
        step_times[0] = 0.0
        idx = 0
        for b in range(self.bars):
            step_sec = 15.0 / float(self.bar_bpms[b])
            for _ in range(self.steps_per_bar):
                step_times[idx + 1] = step_times[idx] + step_sec
                idx += 1

        num_frames = max(1, int(round(step_times[-1] * fs)))
        out = np.zeros((2, 128, num_frames), dtype=np.float32)
        for s in range(self.roll.shape[-1]):
            active = self.roll[0, :, s] > 0
            if not np.any(active):
                continue
            f0 = min(num_frames - 1, int(round(step_times[s] * fs)))
            f1 = max(f0 + 1, min(num_frames, int(round(step_times[s + 1] * fs))))
            out[0, active, f0:f1] = self.roll[0, active, s][:, None]
            on = active & (self.roll[1, :, s] >= 0.5)
            out[1, on, f0] = 1.0
        return out

    def to_midi(self, output_path: PathLike | None = None, fs: float = 100.0):
        return array_to_midi(
            self.to_array(fs=fs),
            output_path=output_path,
            fs=fs,
            programs=[self.program],
            is_drums=[False],
            tempo=float(self.bar_bpms[0]),
        )

    def to_wav(self, wav_path: PathLike, fs: float = 100.0, sr: int = 44100) -> np.ndarray:
        return array_to_wav(
            self.to_array(fs=fs),
            wav_path=wav_path,
            fs=fs,
            sr=sr,
            programs=[self.program],
            is_drums=[False],
            tempo=float(self.bar_bpms[0]),
        )


def midi_to_melody(
    midi_input: MidiInput,
    key: str = "C",
    time_signature: TimeSig = "4/4",
    bpm: float | None = None,
    track_index: int | None = None,
) -> MelodyTrack:
    """读取任意 MIDI 文件并量化为 16 分音符网格的 MelodyTrack。

    适合处理信息可能不完整的简易简谱 MIDI 导出文件，支持手动指定调号与拍子。

    Args:
        midi_input: MIDI 文件路径或 ``PrettyMIDI`` 对象。
        key: 手动指定调号主音（默认 ``"C"``，如 ``"C"``, ``"G"``, ``"Eb"``）。
        time_signature: 手动指定拍号（默认 ``"4/4"``）。
        bpm: 手动指定速度（BPM）。为 ``None`` 时优先读取 MIDI 内置速度，缺省回退到 ``120.0``。
        track_index: 指定读取的轨道索引；为 ``None`` 时合并所有非打击乐轨道。
    """
    pm = load_midi(midi_input)

    if bpm is None:
        _, tempos = pm.get_tempo_changes()
        resolved_bpm = float(tempos[0]) if len(tempos) > 0 and tempos[0] > 0 else 120.0
    else:
        resolved_bpm = float(bpm)

    if resolved_bpm <= 0:
        raise ValueError(f"bpm must be positive, got {resolved_bpm}")

    step_sec = 15.0 / resolved_bpm
    if track_index is not None:
        instruments = [pm.instruments[track_index]]
    else:
        non_drums = [inst for inst in pm.instruments if not inst.is_drum]
        instruments = non_drums if non_drums else pm.instruments

    notes = [n for inst in instruments for n in inst.notes]
    program = instruments[0].program if instruments else 0

    if not notes:
        return MelodyTrack(
            roll=np.zeros((2, 128, 1), dtype=np.float32),
            time_signature=time_signature,
            bpm=resolved_bpm,
            key=key,
            program=program,
        )

    max_end = max(n.end for n in notes)
    num_steps = max(1, int(np.ceil(max_end / step_sec)))
    roll = np.zeros((2, 128, num_steps), dtype=np.float32)

    for note in notes:
        pitch = int(np.clip(note.pitch, 0, 127))
        vel = float(np.clip(note.velocity, 1, 127))
        s0 = max(0, int(round(note.start / step_sec)))
        s1 = max(s0 + 1, int(round(note.end / step_sec)))
        if s0 >= num_steps:
            continue
        s1 = min(s1, num_steps)

        roll[0, pitch, s0:s1] = np.maximum(roll[0, pitch, s0:s1], vel)
        roll[1, pitch, s0] = 1.0

    return MelodyTrack(
        roll=roll,
        time_signature=time_signature,
        bpm=resolved_bpm,
        key=key,
        program=program,
    )


def tune_melody(
    melody: MelodyTrack,
    semitone: int = 0,
    src_key: str | None = None,
    dst_key: str | None = None,
    octave: int = 0,
    vel_shift: BarAdjust = 0,
    bpm_shift: BarAdjust = 0,
) -> MelodyTrack:
    """对 MelodyTrack 进行移调、按小节调节强弱与速度，保持乐谱总小节/拍数不变。"""
    effective_src = src_key if src_key is not None else (melody.key if dst_key else None)
    key_shift = 0
    if effective_src and dst_key:
        src_pc = pretty_midi.note_name_to_number(f"{effective_src.capitalize()}4") % 12
        dst_pc = pretty_midi.note_name_to_number(f"{dst_key.capitalize()}4") % 12
        key_shift = (dst_pc - src_pc + 6) % 12 - 6
    total_shift = int(semitone) + int(key_shift) + int(octave) * 12

    new_roll = np.zeros_like(melody.roll)
    if total_shift == 0:
        new_roll[...] = melody.roll
    else:
        for p in range(128):
            if np.any(melody.roll[0, p] > 0):
                np_idx = max(0, min(127, p + total_shift))
                new_roll[0, np_idx] = np.maximum(new_roll[0, np_idx], melody.roll[0, p])
                new_roll[1, np_idx] = np.maximum(new_roll[1, np_idx], melody.roll[1, p])

    vel_deltas = _expand_bar_adjust(vel_shift, melody.bars)
    for b in range(melody.bars):
        s0, s1 = b * melody.steps_per_bar, (b + 1) * melody.steps_per_bar
        seg = new_roll[0, :, s0:s1]
        mask = seg > 0
        seg[mask] = np.clip(seg[mask] + vel_deltas[b], 1.0, 127.0)

    bpm_deltas = _expand_bar_adjust(bpm_shift, melody.bars)
    new_bar_bpms = np.maximum(1.0, melody.bar_bpms + bpm_deltas)

    return MelodyTrack(
        roll=new_roll,
        time_signature=(melody.num, melody.den),
        bpm=float(new_bar_bpms[0]),
        key=dst_key if dst_key else melody.key,
        program=melody.program,
        bar_bpms=new_bar_bpms,
    )