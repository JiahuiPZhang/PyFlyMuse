"""Minimal foolproof chord generator compatible with MelodyTrack and utils.py."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from utils import MelodyTrack


class ChordTrack(MelodyTrack):
    """Stores generated chord progression while sharing MelodyTrack's tempo, meter, and export API."""

    def __init__(
        self,
        roll: np.ndarray,
        melody: MelodyTrack,
        chords: List[Optional[Tuple[int, int, int]]],
        program: int = 0,
    ) -> None:
        super().__init__(
            roll=roll,
            time_signature=(melody.num, melody.den),
            bpm=melody.bpm,
            program=program,
            bar_bpms=melody.bar_bpms,
        )
        self.chords = chords  # Per-bar (root, third, fifth) MIDI pitches, or None for silent bars


def generate_chords(
    melody: MelodyTrack,
    program: int = 0,
    octave_shift: int = 0,
) -> ChordTrack:
    """Generate a classic major triad (do-mi-sol: 0, +4, +7) for each bar of a MelodyTrack.

    For each bar, picks the first non-rest note (lowest pitch if polyphonic), builds a
    3-note major triad with matching velocity, and preserves the melody's meter and bar BPMs.
    """
    chord_roll = np.zeros_like(melody.roll)
    chords: List[Optional[Tuple[int, int, int]]] = []

    for b in range(melody.bars):
        s0 = b * melody.steps_per_bar
        s1 = (b + 1) * melody.steps_per_bar
        bar_vel = melody.roll[0, :, s0:s1]

        # Find the earliest non-rest step in this bar
        active_steps = np.where(np.any(bar_vel > 0, axis=0))[0]
        if active_steps.size == 0:
            chords.append(None)
            continue

        first_step = int(active_steps[0])
        active_pitches = np.where(bar_vel[:, first_step] > 0)[0]
        root = int(active_pitches[0]) + int(octave_shift) * 12

        # Keep triad strictly inside valid MIDI range [0, 127]
        while root + 7 > 127:
            root -= 12
        while root < 0:
            root += 12

        triad = (root, root + 4, root + 7)
        vel = float(bar_vel[int(active_pitches[0]), first_step])

        for p in triad:
            chord_roll[0, p, s0:s1] = vel
            chord_roll[1, p, s0] = 1.0

        chords.append(triad)

    return ChordTrack(roll=chord_roll, melody=melody, chords=chords, program=program)


if __name__ == "__main__":
    # Minimal runnable demo
    demo_roll = np.zeros((2, 128, 32), dtype=np.float32)  # 2 bars of 4/4
    demo_roll[0, 60, 0:4] = 90   # Bar 1 starts on C4 (do) -> C major (60, 64, 67)
    demo_roll[1, 60, 0] = 1.0
    demo_roll[0, 67, 18:24] = 75 # Bar 2 first non-rest is G4 (sol) -> G major (67, 71, 74)
    demo_roll[1, 67, 18] = 1.0

    mel = MelodyTrack(demo_roll, time_signature="4/4", bpm=120)
    chord_track = generate_chords(mel)
    print("Generated chords per bar:", chord_track.chords)