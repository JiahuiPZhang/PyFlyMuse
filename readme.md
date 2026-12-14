&lt;!--
  Image placement tip:
  Right now, ./figs/1.png appears directly beneath the short introduction.
  If you want the mascot image at the VERY TOP of your GitHub README (above the
  &quot;# PyFlyMuse&quot; heading), simply cut and paste the &lt;p align=&quot;center&quot;&gt;...&lt;/p&gt;
  block below to line 1 of this file. You can insert future figures the same way
  using ./figs/2.png, ./figs/3.png, etc.
--&gt;

# PyFlyMuse

**PyFlyMuse** is a lightweight, scriptable Python toolkit for indie musicians and hobbyists who prefer composing from the command line. Built on `numpy`, `pretty_midi`, and `scipy`, it converts MIDI files to structured piano-roll arrays, writes melodies using plain-text numbered notation (Jianpu) with automatic rhythm repair, generates basic drum and chord tracks, slices or concatenates musical sections by bar, and exports MIDI/WAV files ready for SoundFont rendering.

&lt;p align=&quot;center&quot;&gt;
  &lt;img src=&quot;./figs/1.png&quot; alt=&quot;PyFlyMuse Mascot&quot; width=&quot;420&quot;&gt;
&lt;/p&gt;

## Repository Layout

| Directory | Description |
| :--- | :--- |
| `./code/` | Core modules and runnable scripts (`utils.py`, `drum.py`, `chord.py`, `split.py`, `composer.py`, `config.json`, `melody.txt`, `demo_compose.py`, `run_test.py`). |
| `./demo/` | An original MIDI track created by the author along with outputs processed by PyFlyMuse. **Note:** the musical composition and rendered demo assets in `./demo/` are copyrighted by the author and are not covered by open-source code reuse. |
| `./figs/` | Project images indexed sequentially (`1.png`, `2.png`, ...), currently containing `./figs/1.png`. |

## 1. Dependencies & Sound Rendering

### Python Environment

Python 3.10+ is recommended. Install the core packages:

```bash
pip install numpy pretty_midi scipy
```

Optional Python binding for FluidSynth (see the system library note below):

```bash
pip install pyfluidsynth
```

### Rendering Realistic Audio with FluidSynth and a SoundFont (`.sf2`)

`pretty_midi.synthesize()` (used by default with `scipy.io.wavfile`) outputs raw sine-wave synthesis—fast for quick structural checks, but harsh and unrealistic (especially for drums). To turn any `.mid` file into natural-sounding WAV audio, install **FluidSynth** and pair it with a free General MIDI SoundFont (`.sf2`).

**1. Install the FluidSynth runtime**

- **Windows (portable archive — recommended):** Note that `pip install pyfluidsynth` only installs a Python wrapper; it does **not** bundle `fluidsynth.exe` or its DLLs. Download the latest `fluidsynth-*-win10-x64*.zip` from [FluidSynth GitHub Releases](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2FFluidSynth%2Ffluidsynth%2Freleases), extract it (for example, into `.\fluidsynth`), and add the extracted `bin` folder to your user `Path` in PowerShell:

  ```powershell
  Expand-Archive -Path .\fluidsynth-v2.6.4-win10-x64-cpp11.zip -DestinationPath .\fluidsynth -Force
  $bin = (Get-ChildItem -Path .\fluidsynth -Recurse -Filter "fluidsynth.exe" | Select-Object -First 1).DirectoryName
  $env:Path += ";$bin"
  [Environment]::SetEnvironmentVariable("Path", [Environment]::GetEnvironmentVariable("Path", "User") + ";$bin", "User")
  fluidsynth --version
  ```

  *(Alternatively, if you use Chocolatey, run `choco install fluidsynth`.)*
- **macOS:** `brew install fluidsynth`
- **Ubuntu / Debian:** `sudo apt-get install fluidsynth`

**2. Download a free SoundFont (`.sf2`)**

- **[GeneralUser GS](https://github.com/mrbumpy409/GeneralUser-GS)** (recommended, ~30 MB): Click `GeneralUser-GS.sf2` and download the raw file (also available on the [official site](https://www.schristiancollins.com/generaluser)). Permissive license allowing you to produce and publish music recordings.
- **[FluidR3_GM.sf2](https://sourceforge.net/projects/pianobooster/files/pianobooster/1.0.0/FluidR3_GM.sf2/download)** (~141 MB): Larger, fuller bank (credit the original author, Frank Wen, per its license).

**3. Convert MIDI to WAV (and optionally MP3)**

On FluidSynth 2.6.x, place flags (`-ni`, `-F`, `-r`) **before** the `.sf2` and `.mid` file paths, and double-check hyphens versus underscores in the SoundFont filename:

```bash
fluidsynth -ni -F output.wav -r 44100 GeneralUser-GS.sf2 input.mid
```

To compress the WAV into a 320 kbps MP3 using `ffmpeg`:

```bash
ffmpeg -i output.wav -b:a 320k output.mp3
```

### Recommended Visual MIDI Editors

If you want to draft melodies visually or polish PyFlyMuse's exported `.mid` tracks before rendering audio:

| Platform | Tool | Notes |
| :--- | :--- | :--- |
| Windows / macOS / Linux | [MuseScore Studio](https://github.com/musescore/musescore) | Open-source (GPL-3.0) staff notation software with MIDI import/export. |
| Windows / macOS / Linux | [LMMS](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2FLMMS%2Flmms) | Open-source (GPL-2.0) DAW featuring a piano roll, mixer, and native SoundFont2 support. |
| Windows / macOS / Linux | [Aria Maestosa](https://ariamaestosa.github.io/ariamaestosa/docs/index.html) | Lightweight open-source (GPL-2.0) MIDI sequencer with score, keyboard, and drum views. |
| Browser (Desktop) | [signal](https://signalmidi.app/) ([source](https://github.com/ryohey/signal/)) | Open-source online multi-track MIDI editor for Chrome/Firefox/Safari with SoundFont playback and WAV export. |
| Windows | [Domino](https://takabosoft.com/domino) | Freeware (closed-source), compact piano-roll MIDI editor suited for quick post-editing before rendering with FluidSynth. |
| macOS / iOS | GarageBand / mobile Jianpu apps | Free on Apple devices (see [GarageBand for macOS](https://www.apple.com/mac/garageband/)); any simple iOS numbered-notation app that exports `.mid` works seamlessly via `midi_to_melody()`. |
| Android | [cryboard](https://github.com/crylent/cryboard) | Open-source Android MIDI keyboard supporting multi-track recording plus `.mid` import and export. |

## 2. `utils.py` — Data Representation & Core Utilities

PyFlyMuse models audio schedules as `float32` NumPy piano-roll tensors with shape `(N, 2, 128, T)` (single-track helpers accept `(2, 128, T)` and `(128, T)` as well):

- **Axis 0 (`N`):** Instrument track index.
- **Axis 1 (`2` channels):**
  - Channel `0` — MIDI velocity in `[0, 127]` (`0` encodes a **rest**).
  - Channel `1` — Note **onset** flag (`1.0` = fresh attack / re-articulation, `0.0` = sustained / tied continuation or rest), preserving tied notes versus consecutive repeated notes of the same pitch.
- **Axis 2 (`128`):** Standard MIDI pitch (`0–127`, where middle C / `C4 = 60`).
- **Axis 3 (`T`):** Time frame index at frame rate `fs` (default `100.0` Hz = 10 ms per frame), or 16th-note grid step inside `MelodyTrack`.

Key components provided by `code/utils.py`:

- `load_midi(midi_input)`: Reads a `.mid`/`.midi` path into a `pretty_midi.PrettyMIDI` object (or passes through an existing instance).
- `midi_to_array(midi_input, fs=100.0, merge_instruments=False)`: Converts MIDI tracks into a `(N, 2, 128, T)` (or merged `(2, 128, T)`) piano-roll array while preserving polyphony, rests, velocities, and onset boundaries.
- `array_to_midi(array, output_path=None, fs=100.0, programs=None, is_drums=None, tempo=120.0)`: Inverse conversion from a 2D/3D/4D piano-roll array back to `PrettyMIDI`, optionally writing to disk.
- `midi_to_wav(midi_input, wav_path, sr=44100, use_fluidsynth=False)` & `array_to_wav(...)`: Synthesizes waveforms (normalized to 16-bit PCM) and writes `.wav` output via `scipy.io.wavfile`. Set `use_fluidsynth=True` to render through `pretty_midi.fluidsynth()`.
- `MelodyTrack(roll, time_signature="4/4", bpm=120.0, key="C", program=0, bar_bpms=None)`: Core 16th-note grid melody container aligned across the package. Incomplete trailing bars are automatically padded with rests (`0`). Exposes `.to_array(fs=100.0)`, `.to_midi(output_path, fs=100.0)`, and `.to_wav(wav_path, fs=100.0, sr=44100)`.
- `midi_to_melody(midi_input, key="C", time_signature="4/4", bpm=None, track_index=None)`: Safeguarded importer for external MIDI files (such as exports from minimalist mobile Jianpu apps that may omit key or meter metadata). Quantizes notes onto the 16th-note grid using manual `key` (default `"C"`) and `time_signature` (default `"4/4"`). When `bpm=None`, it reads the first tempo event from the MIDI file and falls back to `120.0`.
- `tune_melody(melody, semitone=0, src_key=None, dst_key=None, octave=0, vel_shift=0, bpm_shift=0)`: Returns a new `MelodyTrack` adjusted in pitch, dynamics, and tempo without changing its written bar/step count:
  - **Pitch:** combines `semitone`, shortest-path key transposition (`src_key` defaults to `melody.key` when `dst_key` is supplied, mapped within `[-6, +6]` semitones), and `octave * 12`.
  - **Velocity & tempo (`vel_shift`, `bpm_shift`):** accepts either a single scalar offset applied globally or a per-bar sequence (e.g., `[10, 0, -10, 0]`) tiled across the track and truncated to match the exact bar count.

## 3. `drum.py` — Drum Pattern Rules

`DrumTrack` operates on a **16th-note grid** governed by the repository-wide `bpm` variable (`1 beat = quarter note = 60 / bpm` s; `1 sixteenth step = 15.0 / bpm` s). You only define a **single-bar repeating unit**:

| Value | Meaning | Default GM Pitch | Velocity |
| :---: | :--- | :--- | :--- |
| `0` | Rest (silence) | — | `0` |
| `1` | Weak hit | `42` (Closed Hi-Hat) | `round(velocity * weak_ratio)` (default `weak_ratio = 0.6`) |
| `2` | Strong hit | `36` (Acoustic Bass Drum / Kick) | `velocity` (default `100`) |

- **Default pattern (`pattern=None`):** places a strong hit (`2`) on every quarter note (e.g., `[2, 0, 0, 0] * 4` in `4/4`).
- **Custom single-bar length:** must equal `num * (16 // den)` steps (16 steps for `4/4`, 12 steps for `3/4` or `6/8`).
- **Repeating across bars:** pass `bars=N` at initialization, call `drum.repeat(N)`, or multiply directly (`drum * 4` or `4 * drum`).
- **Combining with other tracks:** render each track with `.to_array(fs=100.0)` and call `combine_tracks([melody_arr, chord_arr, drum_arr])`, which zero-pads shorter tracks at the end and stacks them into `(N, 2, 128, T_max)`.

```python
from drum import DrumTrack

groove = DrumTrack(time_signature="4/4", bpm=120, velocity=100, pattern=[2, 0, 1, 0] * 4)
verse_drums = groove * 8
verse_drums.to_midi("drums.mid")
```

## 4. `chord.py` — Chord Generation Rules

> **Prototype notice:** Because this release is a minimal test version, `chord.py` currently implements **only one** chord generation rule. Additional voicings (minor, diminished, seventh chords, inversions, rhythmic accompaniment patterns, and scale-aware progressions) will be added in future versions.

- `generate_chords(melody, program=0, octave_shift=0)` inspects each bar of a `MelodyTrack`, locates the **earliest non-rest step** (choosing the lowest active pitch if multiple notes sound simultaneously), and builds a consonant 3-note **major triad** (`root`, `root + 4`, `root + 7`, e.g., `do–mi–sol`).
- Triads exceeding MIDI `[0, 127]` are shifted cleanly by octaves to stay in range; completely silent bars remain rests (`None`).
- Each chord is sustained across its entire bar and returned inside a `ChordTrack` (a subclass of `MelodyTrack`) that automatically matches the anchor note's velocity plus the melody's `time_signature`, `bpm`, and per-bar `bar_bpms`. The per-bar pitch tuples are also accessible via `chord_track.chords`.

## 5. `split.py` — Bar-Level Track Editing

`split.py` works uniformly on `MelodyTrack`, `ChordTrack`, and `DrumTrack` (preserving drum export flags on edited drum tracks):

- **`split(music, mask)`** — Divides `music` into `len(mask)` segments by bar using a list of `0`/`1` (or `False`/`True`) values and keeps the truthy slices. When total bars are not evenly divisible by `len(mask)`, boundaries round **outward** (`floor` start, `ceil` end) so slices err on the side of keeping more bars.
  - `[1, 0]` keeps the first half; `[0, 1]` keeps the second half; `[0, 1, 0]` keeps the middle third.
  - If **exactly one** entry is `1`/`True`, `split()` returns the track object **directly** (no `result[0]` indexing needed).
  - If **two or more** entries are `1`/`True` (e.g., `[1, 0, 1, 0]`), `split()` prints a console notification and returns a **list** of track objects.
- **`cut(music, n_bars)`** — Trims full bars from either end (`cut(m, 1)` drops the first bar; `cut(m, -1)` drops the last bar; `cut(m, -2)` drops the last two bars).
- **`space(music, n_bars)`** — Inserts full-rest empty bars (`space(m, 1)` prepends 1 empty bar before bar 1; `space(m, -2)` appends 2 empty bars at the end).
- **`cat(musics)`** — Concatenates a list of tracks sharing the same time signature in sequence (e.g., `cat([intro, verse, chorus])`).

## 6. `composer.py` — Numbered-Notation (Jianpu) Composer

`composer.py` turns a JSON metadata config (`config.json`) and a monophonic plain-text Jianpu file (`melody.txt`) into a validated `MelodyTrack`.

### Configuration (`config.json`)

Default settings use C major, `4/4` meter, the standard MIDI default tempo (`120` BPM), and standard mezzo-forte (`mf`) dynamics (`velocity = 80`):

```json
{
  "key": "C",
  "time_signature": "4/4",
  "bpm": 120,
  "velocity": 80,
  "program": 0
}
```

### Jianpu Syntax (`melody.txt`, shown for `4/4`)

Notes are separated by one or more spaces (or line breaks), and `|` forces the end of a bar. Lines starting with `//` are comments, and an optional first line such as `1=C` is cross-checked against `config.json`.

| Syntax | Meaning | Example |
| :--- | :--- | :--- |
| `1`–`7` | 1-beat scale degree (`1 = tonic` at octave 4) | `1 1 2 3 \|` (`do do re mi`) |
| `0` | 1-beat rest | `1 2 0 3 \|` |
| `+`, `++`, `-`, `--` | Leading octave shifts up or down | `+1` (`C5`), `--1` (`C2`), `-0.2` (low 8th `re` = `D3`, MIDI 50) |
| `#`, `b` | Optional accidental before the digit / `0.` | `#4`, `b7` |
| `0.x` / `0.xx` | 1/2-beat (8th) note or grouped 8th notes | `0.11 0.12 0.23 0.34 \|` (`do do do re re mi mi fa`) |
| `0.0x` / `0.0xx` | 1/4-beat (16th) note or grouped 16th notes | `0.01`, `0.01234` |
| `0.0`, `0.00` | Sub-beat rest (`1 / 2^len` beat) | `0.0` (8th rest), `0.00` (16th rest) |
| `-` (trailing / standalone) | Sustain / tie (+1 beat per dash; crosses barline if placed at start of next bar) | `1-2- \| 2-3- \|` (half notes), `1--- \|` (whole note) |

### Validation & Minimum-Cost Auto-Fix

- **`check_consistency(config_path, txt_path, debug_path="debug.json")`**: Uses exact `fractions.Fraction` arithmetic to check bar beat sums, full-width punctuation mistakes, header key mismatches, invalid tokens/degrees, multi-digit integer typos, orphan `-` ties, pitch range `[0, 127]`, and sub-16th-note granularity. It prints a confirmation message when valid, or prints bar-by-bar diagnostics and writes a structured `debug.json` report when errors are found.
- **`autofix_score(config_path, txt_path, output_txt_path=None)`**: Designed for beginners whose drafts do not yet line up with the meter. It applies minimum-cost repairs—normalizing full-width symbols, fixing mismatched `1=X` headers, removing empty `||` bars, replacing orphan `-` dashes in place with rests, splitting multi-digit integer typos to the best-fitting subdivision, quantizing sub-16th notes, wrapping out-of-range pitches by octaves, shifting notes bidirectionally across adjacent mismatched barlines, uniformly stretching/compressing exact `2×`/`4×` bars, trimming trailing rests or sustain dashes, compressing note durations before truncating only as a last resort, and clearing broken cross-bar ties. The repaired text is re-validated automatically before returning `(fixed_text, melody_track, edits)`.
- **Quick run:** with `config.json`, `melody.txt`, `composer.py`, `utils.py`, and `demo_compose.py` in the same folder, run:

  ```bash
  python demo_compose.py
  ```

  This validates `melody.txt` (calling auto-fix to save `melody_fixed.txt` if needed) and writes `composed_melody.mid`.

## 7. Walkthrough: `run_test.py` & Converting MIDI to WAV in VS Code

`code/run_test.py` is the minimal end-to-end integration test linking `utils.py`, `chord.py`, and `drum.py`. Place **exactly one** `.mid` (or `.midi`) file in the same directory as the scripts and run `python run_test.py`.

### What `run_test.py` Does Step by Step

1. **Locate the input MIDI (`find_single_midi`):** Scans the current directory for files ending in `.mid` or `.midi`. If zero or more than one MIDI file exists, it raises a `FileNotFoundError` to prevent picking the wrong track.
2. **Import melody:** Calls `midi_to_melody(midi_path, key="C", time_signature="4/4")` to quantize the melody onto the 16th-note grid under default C major and `4/4` meter while preserving its detected BPM (or defaulting to `120.0`).
3. **Generate companion tracks:**
   - Calls `generate_chords(melody)` to build per-bar major triads matching the melody's velocity and tempo.
   - Instantiates `DrumTrack(time_signature="4/4", bpm=melody.bpm, pattern=[2, 0, 1, 0] * 4, bars=melody.bars)` with default velocity and tempo.
4. **Save individual companion assets (`fs = 100.0`):** Creates `./output/` and writes `chord.npy`, `chord.mid`, `drum.npy`, and `drum.mid`.
5. **Mix and export final files:** Stacks `[melody_arr, chord_arr, drum_arr]` via `combine_tracks()` and calls both `array_to_wav()` and `array_to_midi()` with `programs=[melody.program, chord_track.program, 0]`, `is_drums=[False, False, True]`, and `tempo=melody.bpm`, producing:
   - `./output/final_mix.wav` (quick raw sine-wave preview)
   - `./output/final_mix.mid` (multi-track MIDI suitable for DAW/Domino editing and SoundFont rendering)

*(Minor housekeeping note: the attached copy of `run_test.py` repeats `from utils import array_to_wav, midi_to_melody` on line 7; it is harmless in Python and can be removed safely.)*

### Turning `final_mix.mid` into Listen-Worthy WAV in the VS Code Terminal

After running `python run_test.py` (and optionally polishing `final_mix.mid` in Domino or another MIDI editor), copy your SoundFont file (e.g., `GeneralUser-GS.sf2`) into `./output/`, open the integrated terminal in VS Code (PowerShell on Windows), and run:

```powershell
cd .\output
ls *.sf2
fluidsynth -ni -F test_output.wav -r 44100 GeneralUser-GS.sf2 final_mix.mid
```

Check three quick details if FluidSynth throws an error:

- Confirm `fluidsynth --version` works (if not, verify your extracted `bin` directory is in `Path` and reopen the VS Code terminal).
- Match the SoundFont filename verbatim (`GeneralUser-GS.sf2` uses a hyphen `-`, not an underscore `_`).
- Keep `-ni -F test_output.wav -r 44100` **before** `GeneralUser-GS.sf2 final_mix.mid` on FluidSynth 2.6.x.

## Contributing & Contact

**PyFlyMuse** is an early-stage, actively evolving open-source project—more accompaniment styles, richer chord rules, and cleaner CLI packaging are on the way. If you find this idea interesting or would like to contribute, share feedback, or collaborate, feel free to get in touch at **jiahui.p.zhang@gmail.com**.
