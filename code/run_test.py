"""Minimal end-to-end test script combining utils.py, chord.py, and drum.py."""

from pathlib import Path
import numpy as np

from utils import array_to_midi, array_to_wav, midi_to_melody
from utils import array_to_wav, midi_to_melody
from chord import generate_chords
from drum import DrumTrack, combine_tracks


def find_single_midi(directory: Path = Path(".")) -> Path:
    """Locate the single .mid / .midi file in the given directory."""
    midi_files = sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in {".mid", ".midi"}
    )
    if len(midi_files) != 1:
        raise FileNotFoundError(
            f"Expected exactly 1 MIDI file in {directory.resolve()}, found {len(midi_files)}: {midi_files}"
        )
    return midi_files[0]


def main() -> None:
    fs = 100.0
    out_dir = Path("output")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Read MIDI into MelodyTrack (default C major, 4/4)
    midi_path = find_single_midi()
    melody = midi_to_melody(midi_path, key="C", time_signature="4/4")

    # 2. Generate chords & drums matching melody's bars and bpm
    chord_track = generate_chords(melody)
    drum_track = DrumTrack(
        time_signature="4/4",
        bpm=melody.bpm,
        pattern=[2, 0, 1, 0] * 4,
        bars=melody.bars,
    )

    # 3. Export chord & drum .npy and .mid files
    chord_arr = chord_track.to_array(fs=fs)
    drum_arr = drum_track.to_array(fs=fs)

    np.save(out_dir / "chord.npy", chord_arr)
    chord_track.to_midi(out_dir / "chord.mid", fs=fs)

    np.save(out_dir / "drum.npy", drum_arr)
    drum_track.to_midi(out_dir / "drum.mid", fs=fs)

    # 4. Combine melody + chord + drum and export final WAV
    melody_arr = melody.to_array(fs=fs)
    full_mix = combine_tracks([melody_arr, chord_arr, drum_arr])
    array_to_wav(
        full_mix,
        wav_path=out_dir / "final_mix.wav",
        fs=fs,
        programs=[melody.program, chord_track.program, 0],
        is_drums=[False, False, True],
        tempo=melody.bpm,
    )
    array_to_midi(
        full_mix,
        output_path=out_dir / "final_mix.mid",
        fs=fs,
        programs=[melody.program, chord_track.program, 0],
        is_drums=[False, False, True],
        tempo=melody.bpm,
    )

    print(f"Loaded: {midi_path.name} | bars={melody.bars} | bpm={melody.bpm}")
    print("Generated files in ./output/:")
    for name in ("chord.npy", "chord.mid", "drum.npy", "drum.mid", "final_mix.mid", "final_mix.wav"):
        print(f"  - {out_dir / name}")


if __name__ == "__main__":
    main()