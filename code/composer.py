"""Jianpu (numbered musical notation) parser, consistency checker, auto-fixer, and MIDI composer.

Seamless companion to ``utils.py`` (outputs standard ``MelodyTrack`` objects).

Notation rules (example in 4/4 where 1 beat = quarter note = 4 sixteenth-note steps):
    - Barline: ``|`` forces the end of a bar.
    - Whitespace separates notes/tokens (arbitrary consecutive spaces or newlines).
    - Scale degrees: ``1``-``7`` map to the key defined in ``config.json``; ``0`` is a rest.
    - Octaves: leading ``+`` raises one octave (``+1``, ``++1``); leading ``-`` lowers one
      octave (``-1``, ``--1``, ``-0.2`` -> low eighth-note re, D3 = MIDI 50 in C major).
    - Optional accidentals: ``#`` / ``b`` directly before the degree or ``0.`` prefix (e.g. ``#4``, ``b7``).
    - Sub-beat durations via ``0.`` prefix:
        * No leading zero after decimal (``0.1``, ``0.11``, ``0.12``): each digit is 1/2 beat (8th in 4/4).
        * ``k`` leading zeros before nonzero digits (``0.01``, ``0.0123``): each remaining digit is
          ``1 / 2^(k + 1)`` beat (16th in 4/4 when ``k = 1``).
        * All-zero fractional token (``0.0``, ``0.00``): single rest of ``1 / 2^len(frac)`` beat.
    - Sustain / tie (``-``): after a note (``1-2-``, ``1---``, ``1 - 2 -``) extends the previous
      note by 1 beat per dash. A ``-`` at the start of a later bar ties over the barline.
    - Comments: lines starting with ``//`` are ignored. An optional header line ``1=C`` is
      checked against ``config.json``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pretty_midi

from utils import MelodyTrack, PathLike, _parse_time_signature

MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
MINOR_SCALE = (0, 2, 3, 5, 7, 8, 10)
DEFAULT_CONFIG: Dict[str, Any] = {
    "key": "C",
    "time_signature": "4/4",
    "bpm": 120,
    "velocity": 80,
    "program": 0,
}

_FULLWIDTH_MAP = {"｜": "|", "－": "-", "—": "-", "＋": "+", "．": ".", "。": "."}
_HEADER_KEY_RE = re.compile(r"^1\s*=\s*([A-Ga-g][#b]?m?)$")
_KEY_RE = re.compile(r"^([A-Ga-g])([#b]?)(m?)$")

ConfigInput = Union[PathLike, Dict[str, Any]]


@dataclass
class NoteEvent:
    """Single parsed melodic note, rest, or barline tie segment."""

    degree: int  # 0 for rest, 1..7 for scale degree
    octave: int = 0
    accidental: int = 0  # -1 flat, 0 natural, +1 sharp
    beats: Fraction = Fraction(1, 1)
    tied_from_prev: bool = False
    raw: str = ""

    def copy(self) -> NoteEvent:
        return NoteEvent(
            degree=self.degree,
            octave=self.octave,
            accidental=self.accidental,
            beats=self.beats,
            tied_from_prev=self.tied_from_prev,
            raw=self.raw,
        )


@dataclass
class PendingMultiDigit:
    """Placeholder for a multi-digit integer typo (e.g. '12') resolved during autofix."""

    digits: str
    octave: int
    accidental: int
    insert_index: int
    raw: str


@dataclass
class Issue:
    """Structured error or warning discovered while parsing/checking a Jianpu file."""

    bar: int  # 0 for file-level/header issue, 1-indexed otherwise
    line: int
    type: str
    message: str
    suggestion: str = ""
    token: str = ""
    raw_bar: str = ""
    actual_beats: Optional[float] = None
    expected_beats: Optional[float] = None
    diff_beats: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bar": self.bar,
            "line": self.line,
            "type": self.type,
            "token": self.token,
            "raw_bar": self.raw_bar,
            "actual_beats": self.actual_beats,
            "expected_beats": self.expected_beats,
            "diff_beats": self.diff_beats,
            "message": self.message,
            "suggestion": self.suggestion,
        }


@dataclass
class BarData:
    index: int  # 1-indexed
    line: int
    raw: str
    events: List[NoteEvent] = field(default_factory=list)
    pending_multi: List[PendingMultiDigit] = field(default_factory=list)
    orphan_sustain_positions: List[int] = field(default_factory=list)
    is_empty: bool = False

    @property
    def total_beats(self) -> Fraction:
        return sum((e.beats for e in self.events), Fraction(0, 1))


@dataclass
class ParsedScore:
    header_key: Optional[str]
    bars: List[BarData]
    errors: List[Issue]
    warnings: List[Issue]
    expected_beats: Fraction
    steps_per_beat: int
    steps_per_bar: int


# ---------------------------------------------------------------------------
# 1. Config & Pitch Helpers
# ---------------------------------------------------------------------------


def _normalize_key(key_str: str) -> Tuple[str, int, Tuple[int, ...]]:
    """Validate key signature and return (canonical_name, tonic_midi_at_octave4, scale_intervals)."""
    m = _KEY_RE.match(key_str.strip())
    if not m:
        raise ValueError(f"不支持的调号 '{key_str}'，示例: 'C', 'G', 'Eb', 'F#', 'Am'")
    letter, acc, mode = m.group(1).upper(), m.group(2), m.group(3)
    tonic_name = f"{letter}{acc}"
    tonic_midi = int(pretty_midi.note_name_to_number(f"{tonic_name}4"))
    scale = MINOR_SCALE if mode == "m" else MAJOR_SCALE
    return f"{tonic_name}{mode}", tonic_midi, scale


def _event_to_pitch(event: NoteEvent, tonic_midi: int, scale: Tuple[int, ...]) -> Optional[int]:
    if event.degree == 0:
        return None
    return tonic_midi + scale[event.degree - 1] + event.octave * 12 + event.accidental


def load_config(config_input: ConfigInput) -> Dict[str, Any]:
    """Load and validate a composer JSON configuration file (or dict)."""
    raw = dict(config_input) if isinstance(config_input, dict) else json.loads(
        Path(config_input).read_text(encoding="utf-8")
    )
    cfg = {**DEFAULT_CONFIG, **raw}
    canonical_key, _, _ = _normalize_key(str(cfg["key"]))
    num, den = _parse_time_signature(cfg["time_signature"])
    if num <= 0 or 16 % den != 0:
        raise ValueError(
            f"不支持的拍号 '{cfg['time_signature']}'：分子需为正整数，分母必须整除 16（如 2/4, 3/4, 4/4, 6/8）。"
        )
    bpm = float(cfg["bpm"])
    if bpm <= 0:
        raise ValueError(f"bpm 必须大于 0，当前为 {bpm}")
    velocity = int(cfg["velocity"])
    if not (1 <= velocity <= 127):
        raise ValueError(f"velocity 必须在 1~127 之间，当前为 {velocity}")
    program = int(cfg["program"])
    if not (0 <= program <= 127):
        raise ValueError(f"program 必须在 0~127 之间，当前为 {program}")

    return {
        "key": canonical_key,
        "time_signature": f"{num}/{den}",
        "bpm": bpm,
        "velocity": velocity,
        "program": program,
    }


def _frac_to_float(val: Fraction) -> float:
    return round(float(val), 4)


# ---------------------------------------------------------------------------
# 2. Jianpu Lexer & Parser
# ---------------------------------------------------------------------------


def _split_raw_bars(text: str) -> Tuple[Optional[str], int, List[Tuple[int, str]], List[Issue]]:
    """Strip ``//`` comments, extract optional ``1=X`` header, and split into (line_no, raw_bar)."""
    header_key: Optional[str] = None
    header_line = 0
    cleaned_chars: List[Tuple[str, int]] = []
    warnings: List[Issue] = []

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.split("//", 1)[0].replace("\u3000", " ").strip()
        if not line:
            continue
        hm = _HEADER_KEY_RE.match(line)
        if hm and header_key is None and not cleaned_chars:
            header_key = hm.group(1)
            header_line = line_no
            continue
        if cleaned_chars:
            cleaned_chars.append((" ", line_no))
        for ch in line:
            cleaned_chars.append((ch, line_no))

    bars: List[Tuple[int, str]] = []
    buf: List[str] = []
    buf_line: Optional[int] = None
    ended_with_barline = False

    for ch, line_no in cleaned_chars:
        if ch == "|":
            bars.append((buf_line or line_no, "".join(buf).strip()))
            buf.clear()
            buf_line = None
            ended_with_barline = True
        else:
            if buf_line is None and not ch.isspace():
                buf_line = line_no
            buf.append(ch)
            ended_with_barline = False

    tail = "".join(buf).strip()
    if tail:
        bars.append((buf_line or (cleaned_chars[-1][1] if cleaned_chars else 1), tail))
        if not ended_with_barline:
            warnings.append(
                Issue(
                    bar=len(bars),
                    line=bars[-1][0],
                    type="missing_trailing_barline",
                    raw_bar=tail,
                    message="最后一小节末尾缺少小节线 '|'。",
                    suggestion=f"建议在末尾补上 '|'：{tail} |",
                )
            )

    return header_key, header_line, bars, warnings


def _apply_sustain(
    bar: BarData,
    prev_pitched: Optional[NoteEvent],
    line: int,
    token: str,
    errors: List[Issue],
) -> Optional[NoteEvent]:
    """Extend the current note by 1 beat, or tie across the barline from ``prev_pitched``."""
    if bar.events:
        last = bar.events[-1]
        if last.degree == 0:
            bar.orphan_sustain_positions.append(len(bar.events))
            errors.append(
                Issue(
                    bar=bar.index,
                    line=line,
                    type="orphan_sustain",
                    token=token,
                    raw_bar=bar.raw,
                    message="连音线 '-' 不能紧跟在休止符 '0' 后面。",
                    suggestion="若要延长休止，请直接写多个 '0'（如 '0 0'）。",
                )
            )
            return None
        last.beats += Fraction(1, 1)
        return last

    if prev_pitched is not None:
        tied = NoteEvent(
            degree=prev_pitched.degree,
            octave=prev_pitched.octave,
            accidental=prev_pitched.accidental,
            beats=Fraction(1, 1),
            tied_from_prev=True,
            raw="-",
        )
        bar.events.append(tied)
        return tied

    bar.orphan_sustain_positions.append(len(bar.events))
    errors.append(
        Issue(
            bar=bar.index,
            line=line,
            type="orphan_sustain",
            token=token,
            raw_bar=bar.raw,
            message="出现孤立连音线 '-'，前方没有可延长的音符。",
            suggestion="删除该 '-'，或改为休止符 '0'。",
        )
    )
    return None


def _parse_token(
    token: str,
    bar: BarData,
    prev_pitched: Optional[NoteEvent],
    errors: List[Issue],
) -> Optional[NoteEvent]:
    """Parse a single whitespace-delimited token inside a bar."""
    if set(token) == {"-"}:
        for _ in token:
            prev_pitched = _apply_sustain(bar, prev_pitched, bar.line, token, errors)
        return prev_pitched

    pos = 0
    n = len(token)
    while pos < n:
        if pos > 0 and token[pos] == "-":
            prev_pitched = _apply_sustain(bar, prev_pitched, bar.line, token, errors)
            pos += 1
            continue

        octave = 0
        saw_plus = False
        saw_minus = False
        while pos < n and (
            token[pos] == "+"
            or (pos == 0 and token[pos] == "-")
            or (saw_minus and token[pos] == "-")
        ):
            if token[pos] == "+":
                octave += 1
                saw_plus = True
            else:
                octave -= 1
                saw_minus = True
            pos += 1

        if saw_plus and saw_minus:
            errors.append(
                Issue(
                    bar=bar.index,
                    line=bar.line,
                    type="invalid_octave",
                    token=token,
                    raw_bar=bar.raw,
                    message=f"记号 '{token}' 同时混用了 '+' 和 '-' 作为八度前缀。",
                    suggestion="请统一使用 '+'（升八度）或 '-'（降八度）。",
                )
            )
            return prev_pitched

        acc = 0
        if pos < n and token[pos] in ("#", "b"):
            acc = 1 if token[pos] == "#" else -1
            pos += 1

        if pos >= n or not token[pos].isdigit():
            errors.append(
                Issue(
                    bar=bar.index,
                    line=bar.line,
                    type="invalid_token",
                    token=token,
                    raw_bar=bar.raw,
                    message=f"无法识别的简谱记号 '{token}'。",
                    suggestion="请检查是否包含非法字符、孤立的 '+/-/#/b' 或拼写错误。",
                )
            )
            return prev_pitched

        # Sub-beat fractional notation: 0.x / 0.xx / 0.0x / 0.0
        if token.startswith("0.", pos):
            pos += 2
            start_frac = pos
            while pos < n and token[pos].isdigit():
                pos += 1
            frac = token[start_frac:pos]
            if not frac:
                errors.append(
                    Issue(
                        bar=bar.index,
                        line=bar.line,
                        type="invalid_fraction",
                        token=token,
                        raw_bar=bar.raw,
                        message=f"小数音符 '{token}' 小数点后缺少音符数字。",
                        suggestion="例如八分音符 do 应写为 '0.1'，八分休止符写为 '0.0'。",
                    )
                )
                return prev_pitched

            if any(ch in ("8", "9") for ch in frac):
                errors.append(
                    Issue(
                        bar=bar.index,
                        line=bar.line,
                        type="invalid_degree",
                        token=token,
                        raw_bar=bar.raw,
                        message=f"简谱音符 '{token}' 中包含超出 0~7 范围的数字。",
                        suggestion="高音 1 请写作 '+0.1' 而不是 '0.8'。",
                    )
                )
                return prev_pitched

            if set(frac) == {"0"}:
                subdiv = len(frac)
                digits = "0"
            else:
                leading_zeros = len(frac) - len(frac.lstrip("0"))
                subdiv = leading_zeros + 1
                digits = frac[leading_zeros:]

            dur = Fraction(1, 2 ** subdiv)
            for ch in digits:
                deg = int(ch)
                ev = NoteEvent(
                    degree=deg,
                    octave=0 if deg == 0 else octave,
                    accidental=0 if deg == 0 else acc,
                    beats=dur,
                    raw=token,
                )
                bar.events.append(ev)
                prev_pitched = ev if deg > 0 else None
            continue

        # Integer note (1 beat)
        start_num = pos
        while pos < n and token[pos].isdigit():
            pos += 1
        num_str = token[start_num:pos]

        if pos < n and token[pos] == ".":
            errors.append(
                Issue(
                    bar=bar.index,
                    line=bar.line,
                    type="invalid_decimal",
                    token=token,
                    raw_bar=bar.raw,
                    message=f"不支持非 '0.' 开头的小数记号 '{token}'。",
                    suggestion="细分时值请用 '0.1'（半拍）、'0.01'（四分之一拍）；1.5 拍可用 '0.1-' 表示。",
                )
            )
            return prev_pitched

        if len(num_str) > 1:
            if all(ch in "01234567" for ch in num_str):
                bar.pending_multi.append(
                    PendingMultiDigit(
                        digits=num_str,
                        octave=octave,
                        accidental=acc,
                        insert_index=len(bar.events),
                        raw=token,
                    )
                )
                errors.append(
                    Issue(
                        bar=bar.index,
                        line=bar.line,
                        type="multi_digit_integer",
                        token=token,
                        raw_bar=bar.raw,
                        message=f"多位数 '{token}' 缺少空格或小数前缀。",
                        suggestion=(
                            f"若为多个一拍音符请写为 '{' '.join(num_str)}'；"
                            f"若为多个半拍音符请写为 '0.{num_str}'。"
                        ),
                    )
                )
            else:
                errors.append(
                    Issue(
                        bar=bar.index,
                        line=bar.line,
                        type="invalid_degree",
                        token=token,
                        raw_bar=bar.raw,
                        message=f"无效音符数字 '{token}'，简谱仅允许 0~7。",
                        suggestion="请用空格分隔音符，并使用 '+1' 表示高音 do。",
                    )
                )
            return prev_pitched

        deg = int(num_str)
        if deg > 7:
            errors.append(
                Issue(
                    bar=bar.index,
                    line=bar.line,
                    type="invalid_degree",
                    token=token,
                    raw_bar=bar.raw,
                    message=f"音符 '{token}' 超出简谱范围 0~7。",
                    suggestion="高音 1 请写作 '+1'，高音 2 请写作 '+2'。",
                )
            )
            return prev_pitched

        ev = NoteEvent(
            degree=deg,
            octave=0 if deg == 0 else octave,
            accidental=0 if deg == 0 else acc,
            beats=Fraction(1, 1),
            raw=token,
        )
        bar.events.append(ev)
        prev_pitched = ev if deg > 0 else None

    return prev_pitched


def parse_jianpu(text: str, config_input: ConfigInput) -> ParsedScore:
    """Parse Jianpu text against ``config_input`` and collect all structural/rhythm issues."""
    cfg = load_config(config_input)
    canonical_key, tonic_midi, scale = _normalize_key(cfg["key"])
    num, den = _parse_time_signature(cfg["time_signature"])
    expected_beats = Fraction(num, 1)
    steps_per_beat = 16 // den
    steps_per_bar = num * steps_per_beat

    errors: List[Issue] = []

    for fw, hw in _FULLWIDTH_MAP.items():
        if fw in text:
            errors.append(
                Issue(
                    bar=0,
                    line=0,
                    type="fullwidth_symbol",
                    token=fw,
                    message=f"检测到中文全角符号 '{fw}'，可能导致切分或解析错误。",
                    suggestion=f"请全部替换为英文半角符号 '{hw}'。",
                )
            )

    header_key, header_line, raw_bars, warnings = _split_raw_bars(text)
    if header_key is not None:
        try:
            norm_header, _, _ = _normalize_key(header_key)
            if norm_header != canonical_key:
                errors.append(
                    Issue(
                        bar=0,
                        line=header_line,
                        type="key_mismatch",
                        token=f"1={header_key}",
                        message=f"txt 中声明的调号 '1={norm_header}' 与 config.json 中的 '{canonical_key}' 不一致。",
                        suggestion=f"请统一两者（例如将 txt 调号行改为 '1={canonical_key}'）。",
                    )
                )
        except ValueError as exc:
            errors.append(
                Issue(
                    bar=0,
                    line=header_line,
                    type="invalid_header_key",
                    token=f"1={header_key}",
                    message=str(exc),
                )
            )

    if not raw_bars:
        errors.append(
            Issue(
                bar=0,
                line=1,
                type="empty_score",
                message="输入 txt 文件中没有任何有效音符或小节。",
                suggestion="例如在 4/4 拍下可写入：1 1 2 3 | 3 2 1 1 |",
            )
        )

    bars: List[BarData] = []
    prev_pitched: Optional[NoteEvent] = None

    for idx, (line_no, raw_bar) in enumerate(raw_bars, start=1):
        bar = BarData(index=idx, line=line_no, raw=raw_bar)
        tokens = raw_bar.split()
        if not tokens:
            bar.is_empty = True
            prev_pitched = None
            errors.append(
                Issue(
                    bar=idx,
                    line=line_no,
                    type="empty_bar",
                    raw_bar=raw_bar,
                    actual_beats=0.0,
                    expected_beats=_frac_to_float(expected_beats),
                    diff_beats=_frac_to_float(-expected_beats),
                    message=f"第 {idx} 小节为空（可能多打了一个 '|'）。",
                    suggestion="删除多余的 '|'，或填入休止符补满该小节。",
                )
            )
            bars.append(bar)
            continue

        err_count_before = len(errors)
        for tok in tokens:
            prev_pitched = _parse_token(tok, bar, prev_pitched, errors)

        for ev in bar.events:
            pitch = _event_to_pitch(ev, tonic_midi, scale)
            if pitch is not None and not (0 <= pitch <= 127):
                errors.append(
                    Issue(
                        bar=idx,
                        line=line_no,
                        type="pitch_out_of_range",
                        token=ev.raw,
                        raw_bar=bar.raw,
                        message=f"第 {idx} 小节音符 '{ev.raw}' 对应 MIDI 音高 {pitch}，超出合法范围 [0, 127]。",
                        suggestion="请减少 '+' 或 '-' 的八度偏移数量。",
                    )
                )
            step_val = ev.beats * steps_per_beat
            if step_val.denominator != 1:
                errors.append(
                    Issue(
                        bar=idx,
                        line=line_no,
                        type="resolution_too_fine",
                        token=ev.raw,
                        raw_bar=bar.raw,
                        message=(
                            f"第 {idx} 小节音符 '{ev.raw}' 时值为 {_frac_to_float(ev.beats)} 拍，"
                            f"细于当前 MelodyTrack 的十六分音符最小网格。"
                        ),
                        suggestion="请减少小数点后的前导 0，使最小时值不短于十六分音符。",
                    )
                )

        actual = bar.total_beats
        diff = actual - expected_beats
        if diff != 0 and len(errors) == err_count_before:
            err_type = "bar_too_long" if diff > 0 else "bar_too_short"
            verb = "多出" if diff > 0 else "缺少"
            errors.append(
                Issue(
                    bar=idx,
                    line=line_no,
                    type=err_type,
                    raw_bar=bar.raw,
                    actual_beats=_frac_to_float(actual),
                    expected_beats=_frac_to_float(expected_beats),
                    diff_beats=_frac_to_float(diff),
                    message=(
                        f"第 {idx} 小节（第 {line_no} 行）拍数不自洽："
                        f"实际 {_frac_to_float(actual)} 拍，应为 {_frac_to_float(expected_beats)} 拍"
                        f"（{verb} {_frac_to_float(abs(diff))} 拍）。"
                    ),
                    suggestion=(
                        "可缩短/合并部分音符、删掉多余尾音，或把多出的音移至下一小节。"
                        if diff > 0
                        else "可在末尾补休止符 '0' / '0.0' / '0.00'，或用 '-' 延长尾音。"
                    ),
                )
            )
        elif diff != 0:
            errors.append(
                Issue(
                    bar=idx,
                    line=line_no,
                    type="bar_beat_mismatch_with_syntax_error",
                    raw_bar=bar.raw,
                    actual_beats=_frac_to_float(actual),
                    expected_beats=_frac_to_float(expected_beats),
                    diff_beats=_frac_to_float(diff),
                    message=(
                        f"第 {idx} 小节（第 {line_no} 行）因存在语法错误，"
                        f"当前已解析拍数为 {_frac_to_float(actual)} 拍（应为 {_frac_to_float(expected_beats)} 拍）。"
                    ),
                )
            )

        bars.append(bar)

    return ParsedScore(
        header_key=header_key,
        bars=bars,
        errors=errors,
        warnings=warnings,
        expected_beats=expected_beats,
        steps_per_beat=steps_per_beat,
        steps_per_bar=steps_per_bar,
    )


def check_consistency(
    config_input: ConfigInput,
    txt_path: PathLike,
    debug_path: PathLike = "debug.json",
    verbose: bool = True,
) -> Tuple[bool, Dict[str, Any]]:
    """Check whether a Jianpu ``.txt`` score matches ``config.json``'s meter and rules.

    Prints a confirmation if valid; otherwise prints detailed diagnostics and writes ``debug.json``.
    """
    cfg = load_config(config_input)
    source = Path(txt_path)
    parsed = parse_jianpu(source.read_text(encoding="utf-8"), cfg)
    is_valid = len(parsed.errors) == 0

    bar_summary = [
        {
            "bar": b.index,
            "line": b.line,
            "raw_bar": b.raw,
            "actual_beats": _frac_to_float(b.total_beats),
            "expected_beats": _frac_to_float(parsed.expected_beats),
            "status": "ok" if b.total_beats == parsed.expected_beats and not b.is_empty else "mismatch",
            "events": [
                {
                    "degree": e.degree,
                    "octave": e.octave,
                    "accidental": e.accidental,
                    "beats": _frac_to_float(e.beats),
                    "tied_from_prev": e.tied_from_prev,
                }
                for e in b.events
            ],
        }
        for b in parsed.bars
    ]

    report: Dict[str, Any] = {
        "is_valid": is_valid,
        "source_file": str(source),
        "config": cfg,
        "expected_beats_per_bar": _frac_to_float(parsed.expected_beats),
        "total_bars": len(parsed.bars),
        "error_count": len(parsed.errors),
        "warning_count": len(parsed.warnings),
        "errors": [e.to_dict() for e in parsed.errors],
        "warnings": [w.to_dict() for w in parsed.warnings],
        "bar_summary": bar_summary,
    }

    if is_valid:
        if verbose:
            print(
                f"[好消息] 旋律 '{source.name}' 与配置完全自洽！"
                f"调号: {cfg['key']} | 拍号: {cfg['time_signature']} | "
                f"共 {len(parsed.bars)} 小节 | BPM: {cfg['bpm']} | 力度: {cfg['velocity']}"
            )
            for w in parsed.warnings:
                print(f"  [提示] 第 {w.bar} 小节: {w.message}")
    else:
        dbg = Path(debug_path)
        dbg.parent.mkdir(parents=True, exist_ok=True)
        dbg.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        if verbose:
            print(f"[检查未通过] 发现 {len(parsed.errors)} 处不自洽问题：")
            for i, err in enumerate(parsed.errors, start=1):
                loc = f"第 {err.bar} 小节" if err.bar > 0 else "全局/文件头"
                if err.line > 0:
                    loc += f" (第 {err.line} 行)"
                print(f"  {i}. [{loc}] {err.message}")
                if err.raw_bar:
                    print(f"     原文: {err.raw_bar} |")
                if err.suggestion:
                    print(f"     建议: {err.suggestion}")
            print(f"详细诊断报告已写入: {dbg.resolve()}")

    return is_valid, report


# ---------------------------------------------------------------------------
# 3. Minimum-Cost Auto-Fixer & Formatter
# ---------------------------------------------------------------------------


def _binary_decompose(steps: int, spb: int) -> List[int]:
    """Decompose a positive integer step count into canonical binary units <= spb."""
    units: List[int] = []
    u = spb
    while u >= 1:
        units.append(u)
        u //= 2
    out: List[int] = []
    rem = steps
    for u in units:
        while rem >= u:
            out.append(u)
            rem -= u
    return out


def _single_event_tokens(ev: NoteEvent, spb: int) -> List[str]:
    """Format one NoteEvent into canonical whitespace-separated Jianpu tokens."""
    steps = int(round(float(ev.beats * spb)))
    if steps <= 0:
        return []

    if ev.tied_from_prev and ev.degree > 0:
        full_beats, rem = divmod(steps, spb)
        tokens = ["-"] * full_beats
        for u in _binary_decompose(rem, spb):
            tokens.extend(
                _single_event_tokens(NoteEvent(ev.degree, ev.octave, ev.accidental, Fraction(u, spb)), spb)
            )
        return tokens

    if ev.degree == 0:
        tokens = []
        for u in _binary_decompose(steps, spb):
            if u == spb:
                tokens.append("0")
            else:
                subdiv = int(round(np.log2(spb / u)))
                tokens.append("0." + "0" * subdiv)
        return tokens

    oct_prefix = "+" * ev.octave if ev.octave > 0 else "-" * (-ev.octave)
    acc_prefix = "#" if ev.accidental > 0 else ("b" if ev.accidental < 0 else "")
    prefix = f"{oct_prefix}{acc_prefix}"

    full_beats, rem = divmod(steps, spb)
    if rem == 0:
        return [f"{prefix}{ev.degree}" + "-" * (full_beats - 1)]

    parts = _binary_decompose(rem, spb)
    if len(parts) == 1:
        subdiv = int(round(np.log2(spb / parts[0])))
        return [f"{prefix}0." + "0" * (subdiv - 1) + str(ev.degree) + "-" * full_beats]

    tokens = []
    if full_beats > 0:
        tokens.append(f"{prefix}{ev.degree}" + "-" * (full_beats - 1))
    for u in parts:
        subdiv = int(round(np.log2(spb / u)))
        tokens.append(f"{prefix}0." + "0" * (subdiv - 1) + str(ev.degree))
    return tokens


def _format_bar_events(events: Sequence[NoteEvent], spb: int) -> str:
    """Format a bar's events cleanly, pairing adjacent plain eighth notes when unambiguous."""
    raw_tokens: List[Tuple[str, Optional[NoteEvent], int]] = []
    for ev in events:
        steps = int(round(float(ev.beats * spb)))
        toks = _single_event_tokens(ev, spb)
        if len(toks) == 1:
            raw_tokens.append((toks[0], ev, steps))
        else:
            for t in toks:
                raw_tokens.append((t, None, 0))

    merged: List[str] = []
    i = 0
    half_beat = spb // 2
    beat_cursor = 0
    while i < len(raw_tokens):
        tok, ev, steps = raw_tokens[i]
        if (
            half_beat >= 1
            and i + 1 < len(raw_tokens)
            and ev is not None
            and raw_tokens[i + 1][1] is not None
            and steps == half_beat
            and raw_tokens[i + 1][2] == half_beat
            and beat_cursor % spb == 0
            and not ev.tied_from_prev
            and not raw_tokens[i + 1][1].tied_from_prev
            and ev.degree > 0  # avoid merging '0.0 0.1' into '0.01' (16th note)
            and ev.accidental == 0
            and raw_tokens[i + 1][1].accidental == 0
            and (ev.octave == raw_tokens[i + 1][1].octave or raw_tokens[i + 1][1].degree == 0)
        ):
            ev2 = raw_tokens[i + 1][1]
            oct_prefix = "+" * ev.octave if ev.octave > 0 else "-" * (-ev.octave)
            merged.append(f"{oct_prefix}0.{ev.degree}{ev2.degree}")
            beat_cursor += spb
            i += 2
            continue
        merged.append(tok)
        beat_cursor += steps
        i += 1

    return " ".join(merged)


def _is_expressible_steps(steps: int, spb: int) -> bool:
    if steps <= 0:
        return False
    rem = steps % spb
    return rem == 0 or (rem & (rem - 1)) == 0


def _ensure_expressible(events: List[NoteEvent], spb: int) -> List[NoteEvent]:
    """Split any event whose step count cannot be written directly without altering bar sum."""
    out: List[NoteEvent] = []
    for ev in events:
        steps = int(round(float(ev.beats * spb)))
        if steps <= 0:
            continue
        if _is_expressible_steps(steps, spb) and not (ev.tied_from_prev and steps % spb != 0):
            out.append(ev)
        else:
            full_beats, rem = divmod(steps, spb)
            if full_beats > 0:
                first = ev.copy()
                first.beats = Fraction(full_beats, 1)
                out.append(first)
            for u in _binary_decompose(rem, spb):
                out.append(NoteEvent(ev.degree, ev.octave, ev.accidental, Fraction(u, spb)))
    return out


def _fix_single_bar(
    bar_idx: int,
    events: List[NoteEvent],
    target_steps: int,
    spb: int,
) -> Tuple[List[NoteEvent], float, List[Dict[str, Any]]]:
    """Repair one bar's duration sum to ``target_steps`` with minimal musical edit cost."""
    steps_list = [max(1, int(round(float(e.beats * spb)))) for e in events]
    actual = sum(steps_list)
    if actual == target_steps:
        return _ensure_expressible(events, spb), 0.0, []

    if not events:
        rests = [NoteEvent(0, beats=Fraction(u, spb)) for u in _binary_decompose(target_steps, spb)]
        return rests, 1.0, [{"bar": bar_idx, "action": "fill_empty_bar", "cost": 1.0, "detail": "空小节补满休止符"}]

    candidates: List[Tuple[float, List[NoteEvent], Dict[str, Any]]] = []

    if actual < target_steps:
        deficit = target_steps - actual

        if target_steps % actual == 0:
            factor = target_steps // actual
            if factor in (2, 4) and all(s < spb for s in steps_list):
                stretched = [e.copy() for e in events]
                for e in stretched:
                    e.beats *= factor
                candidates.append(
                    (
                        0.4,
                        stretched,
                        {
                            "bar": bar_idx,
                            "action": "stretch_bar",
                            "cost": 0.4,
                            "detail": f"该小节时值恰好为标准拍数的 1/{factor}，已将全部音符等比拉长 {factor} 倍",
                        },
                    )
                )

        pad_units = _binary_decompose(deficit, spb)
        padded = [e.copy() for e in events] + [NoteEvent(0, beats=Fraction(u, spb)) for u in pad_units]
        cost_pad = round(0.5 * len(pad_units), 2)
        candidates.append(
            (
                cost_pad,
                padded,
                {
                    "bar": bar_idx,
                    "action": "pad_rests",
                    "cost": cost_pad,
                    "detail": f"缺 {_frac_to_float(Fraction(deficit, spb))} 拍，在末尾补入 {len(pad_units)} 个休止符",
                },
            )
        )
    else:
        excess = actual - target_steps

        if actual % target_steps == 0:
            factor = actual // target_steps
            if factor in (2, 4) and all(s % factor == 0 for s in steps_list):
                shrunk = [e.copy() for e in events]
                for e in shrunk:
                    e.beats /= factor
                candidates.append(
                    (
                        0.4,
                        shrunk,
                        {
                            "bar": bar_idx,
                            "action": "compress_bar_uniform",
                            "cost": 0.4,
                            "detail": f"该小节时值恰好为标准拍数的 {factor} 倍，已将全部音符等比压缩为 1/{factor}",
                        },
                    )
                )

        working = [e.copy() for e in events]
        rem_excess = excess
        cost = 0.0
        notes_detail: List[str] = []

        # 1. Trim trailing rests first
        trimmed_rest = 0
        while rem_excess > 0 and working and working[-1].degree == 0:
            s = int(round(float(working[-1].beats * spb)))
            take = min(s, rem_excess)
            if take == s:
                working.pop()
            else:
                working[-1].beats = Fraction(s - take, spb)
            rem_excess -= take
            trimmed_rest += take
            cost += 0.4
        if trimmed_rest > 0:
            notes_detail.append(f"裁剪末尾休止 {_frac_to_float(Fraction(trimmed_rest, spb))} 拍")

        # 2. Trim excess sustain beats (> 1 beat) from right to left
        trimmed_sustain = 0
        for e in reversed(working):
            if rem_excess <= 0:
                break
            s = int(round(float(e.beats * spb)))
            while rem_excess >= spb and s > spb:
                s -= spb
                rem_excess -= spb
                trimmed_sustain += spb
                cost += 0.5
            e.beats = Fraction(s, spb)
        if trimmed_sustain > 0:
            notes_detail.append(f"缩短多余连音 {_frac_to_float(Fraction(trimmed_sustain, spb))} 拍")

        # 3. Halve note durations without dropping pitches
        compressed_count = 0
        while rem_excess > 0:
            best_idx = None
            best_gain = 0
            for idx in range(len(working) - 1, -1, -1):
                s = int(round(float(working[idx].beats * spb)))
                if s >= 2 and s % 2 == 0:
                    gain = s // 2
                    if gain <= rem_excess and gain > best_gain:
                        best_idx = idx
                        best_gain = gain
            if best_idx is None:
                for idx in range(len(working) - 1, -1, -1):
                    s = int(round(float(working[idx].beats * spb)))
                    if s > 1:
                        new_s = max(1, s - rem_excess)
                        working[idx].beats = Fraction(new_s, spb)
                        rem_excess -= s - new_s
                        compressed_count += 1
                        cost += 0.8
                        break
                else:
                    break
            else:
                s = int(round(float(working[best_idx].beats * spb)))
                working[best_idx].beats = Fraction(s - best_gain, spb)
                rem_excess -= best_gain
                compressed_count += 1
                cost += 0.7
        if compressed_count > 0:
            notes_detail.append(f"压缩 {compressed_count} 个音符时值以保留全部音高")

        # 4. Last resort: truncate overflow tail
        dropped_count = 0
        while rem_excess > 0 and working:
            s = int(round(float(working[-1].beats * spb)))
            if s <= rem_excess:
                working.pop()
                rem_excess -= s
                dropped_count += 1
                cost += 2.0
            else:
                working[-1].beats = Fraction(s - rem_excess, spb)
                rem_excess = 0
                cost += 1.0
        if dropped_count > 0:
            notes_detail.append(f"超出网格上限，截断末尾 {dropped_count} 个音符")

        candidates.append(
            (
                round(cost, 2),
                working,
                {
                    "bar": bar_idx,
                    "action": "trim_or_compress",
                    "cost": round(cost, 2),
                    "detail": f"超 {_frac_to_float(Fraction(excess, spb))} 拍：" + "；".join(notes_detail),
                },
            )
        )

    best_cost, best_events, edit_info = min(candidates, key=lambda item: item[0])
    return _ensure_expressible(best_events, spb), best_cost, [edit_info]


def autofix_score(
    config_input: ConfigInput,
    txt_path: PathLike,
    output_txt_path: Optional[PathLike] = None,
    verbose: bool = True,
) -> Tuple[str, MelodyTrack, List[Dict[str, Any]]]:
    """Repair a Jianpu ``.txt`` file with minimal edit cost so it matches ``config.json``.

    Returns:
        ``(fixed_text, melody_track, edits)`` where ``fixed_text`` is verified self-consistent.
    """
    cfg = load_config(config_input)
    canonical_key, tonic_midi, scale = _normalize_key(cfg["key"])
    norm_text = Path(txt_path).read_text(encoding="utf-8")
    edits: List[Dict[str, Any]] = []

    # Step 1: normalize accidental full-width symbols
    for fw, hw in _FULLWIDTH_MAP.items():
        if fw in norm_text:
            count = norm_text.count(fw)
            norm_text = norm_text.replace(fw, hw)
            edits.append(
                {
                    "bar": 0,
                    "action": "normalize_punctuation",
                    "cost": round(0.2 * count, 2),
                    "detail": f"将 {count} 处全角符号 '{fw}' 替换为半角 '{hw}'",
                }
            )

    parsed = parse_jianpu(norm_text, cfg)
    spb = parsed.steps_per_beat
    target_steps = parsed.steps_per_bar

    if parsed.header_key is not None:
        try:
            hk, _, _ = _normalize_key(parsed.header_key)
        except ValueError:
            hk = None
        if hk != canonical_key:
            edits.append(
                {
                    "bar": 0,
                    "action": "fix_header_key",
                    "cost": 0.5,
                    "detail": f"文件头调号 '1={parsed.header_key}' 已修正为 '1={canonical_key}'",
                }
            )

    bar_events_list: List[Tuple[int, List[NoteEvent]]] = []
    for bar in parsed.bars:
        if bar.is_empty:
            edits.append(
                {
                    "bar": bar.index,
                    "action": "drop_empty_bar",
                    "cost": 0.5,
                    "detail": "移除多余的空白小节 '||'",
                }
            )
            continue

        evs = [e.copy() for e in bar.events]

        # Insertions sorted in descending original index so earlier indices stay valid
        insertions: List[Tuple[int, str, Any]] = [
            (pm.insert_index, "multi", pm) for pm in bar.pending_multi
        ] + [(pos, "orphan", None) for pos in bar.orphan_sustain_positions]
        ordered_insertions = sorted(enumerate(insertions), key=lambda x: (x[1][0], x[0]), reverse=True)

        for _, (ins_idx, kind, payload) in ordered_insertions:
            if kind == "orphan":
                evs.insert(ins_idx, NoteEvent(0, beats=Fraction(1, 1)))
                edits.append(
                    {
                        "bar": bar.index,
                        "action": "replace_orphan_sustain",
                        "cost": 0.4,
                        "detail": "将孤立连音线 '-' 原地替换为 1 拍休止符 '0'",
                    }
                )
            else:
                cur_steps = sum(int(round(float(e.beats * spb))) for e in evs)
                need = target_steps - cur_steps
                best_dur = Fraction(1, 1)
                best_gap = abs(len(payload.digits) * spb - need)
                u = spb // 2
                while u >= 1:
                    gap = abs(len(payload.digits) * u - need)
                    if gap < best_gap:
                        best_gap = gap
                        best_dur = Fraction(u, spb)
                    u //= 2
                expanded = [
                    NoteEvent(
                        degree=int(ch),
                        octave=0 if ch == "0" else payload.octave,
                        accidental=0 if ch == "0" else payload.accidental,
                        beats=best_dur,
                    )
                    for ch in payload.digits
                ]
                evs[ins_idx:ins_idx] = expanded
                edits.append(
                    {
                        "bar": bar.index,
                        "action": "split_multi_digit",
                        "cost": 0.5,
                        "detail": f"将多位整数 '{payload.raw}' 拆分为 {len(expanded)} 个 {_frac_to_float(best_dur)} 拍音符",
                    }
                )

        # Quantize sub-16th durations and wrap out-of-range pitches by octaves into [0, 127]
        for ev in evs:
            step_frac = ev.beats * spb
            if step_frac.denominator != 1:
                q_steps = max(1, int(round(float(step_frac))))
                edits.append(
                    {
                        "bar": bar.index,
                        "action": "quantize_duration",
                        "cost": 0.5,
                        "detail": f"音符 '{ev.raw}' 时值量化为 {_frac_to_float(Fraction(q_steps, spb))} 拍以对齐十六分网格",
                    }
                )
                ev.beats = Fraction(q_steps, spb)

            pitch = _event_to_pitch(ev, tonic_midi, scale)
            while pitch is not None and pitch > 127:
                ev.octave -= 1
                pitch -= 12
                edits.append(
                    {
                        "bar": bar.index,
                        "action": "clamp_octave",
                        "cost": 0.5,
                        "detail": f"音符 '{ev.raw}' 过高，已降八度至 MIDI {pitch}",
                    }
                )
            while pitch is not None and pitch < 0:
                ev.octave += 1
                pitch += 12
                edits.append(
                    {
                        "bar": bar.index,
                        "action": "clamp_octave",
                        "cost": 0.5,
                        "detail": f"音符 '{ev.raw}' 过低，已升八度至 MIDI {pitch}",
                    }
                )

        bar_events_list.append((bar.index, evs))

    if not bar_events_list:
        rests = [NoteEvent(0, beats=Fraction(u, spb)) for u in _binary_decompose(target_steps, spb)]
        bar_events_list.append((1, rests))
        edits.append({"bar": 1, "action": "create_rest_bar", "cost": 1.0, "detail": "原乐谱为空，已生成 1 小节休止符"})

    # Step 2: low-cost bidirectional barline shift between adjacent mismatched bars
    for i in range(len(bar_events_list) - 1):
        idx_a, evs_a = bar_events_list[i]
        idx_b, evs_b = bar_events_list[i + 1]
        sum_a = sum(int(round(float(e.beats * spb))) for e in evs_a)
        sum_b = sum(int(round(float(e.beats * spb))) for e in evs_b)

        moved_right = 0
        while sum_a > target_steps and sum_b < target_steps and len(evs_a) > 1:
            tail_steps = int(round(float(evs_a[-1].beats * spb)))
            if tail_steps <= (sum_a - target_steps) and tail_steps <= (target_steps - sum_b):
                ev_moved = evs_a.pop()
                ev_moved.tied_from_prev = False
                evs_b.insert(0, ev_moved)
                sum_a -= tail_steps
                sum_b += tail_steps
                moved_right += 1
            else:
                break
        if moved_right > 0:
            edits.append(
                {
                    "bar": idx_a,
                    "action": "shift_barline",
                    "cost": 0.1,
                    "detail": f"将第 {idx_a} 小节末尾多出的 {moved_right} 个音符移入第 {idx_b} 小节开头",
                }
            )

        moved_left = 0
        while sum_a < target_steps and sum_b > target_steps and len(evs_b) > 1:
            head_steps = int(round(float(evs_b[0].beats * spb)))
            if head_steps <= (target_steps - sum_a) and head_steps <= (sum_b - target_steps):
                ev_moved = evs_b.pop(0)
                evs_a.append(ev_moved)
                sum_a += head_steps
                sum_b -= head_steps
                moved_left += 1
            else:
                break
        if moved_left > 0:
            edits.append(
                {
                    "bar": idx_b,
                    "action": "shift_barline",
                    "cost": 0.1,
                    "detail": f"将第 {idx_b} 小节开头多出的 {moved_left} 个音符前移至第 {idx_a} 小节末尾",
                }
            )

    # Step 3: per-bar minimum-cost duration alignment
    fixed_bars: List[List[NoteEvent]] = []
    for bar_idx, evs in bar_events_list:
        repaired, _, bar_edits = _fix_single_bar(bar_idx, evs, target_steps, spb)
        fixed_bars.append(repaired)
        edits.extend(bar_edits)

    # Step 4: prevent newly broken cross-barline ties
    for i, evs in enumerate(fixed_bars):
        if evs and evs[0].tied_from_prev:
            prev_bar = fixed_bars[i - 1] if i > 0 else []
            if not prev_bar or prev_bar[-1].degree == 0:
                evs[0].tied_from_prev = False
                evs[0].degree = 0
                evs[0].octave = 0
                evs[0].accidental = 0
                edits.append(
                    {
                        "bar": i + 1,
                        "action": "clear_broken_tie",
                        "cost": 0.3,
                        "detail": "前一小节末尾变为休止，已将本小节开头跨小节连音线转为休止符",
                    }
                )

    formatted_lines: List[str] = []
    if parsed.header_key is not None:
        formatted_lines.append(f"1={canonical_key}")
    bar_strings = [f"{_format_bar_events(evs, spb)} |" for evs in fixed_bars]
    for start in range(0, len(bar_strings), 4):
        formatted_lines.append(" ".join(bar_strings[start : start + 4]))
    fixed_text = "\n".join(formatted_lines) + "\n"

    verified = parse_jianpu(fixed_text, cfg)
    if verified.errors:
        raise RuntimeError(f"自动修复后仍存在异常，请检查: {[e.message for e in verified.errors]}")

    if output_txt_path is not None:
        out = Path(output_txt_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(fixed_text, encoding="utf-8")

    total_cost = round(sum(item["cost"] for item in edits), 2)
    if verbose:
        if edits:
            print(f"[自动修复完成] 共执行 {len(edits)} 处最小代价修改（总代价 {total_cost}）：")
            for item in edits:
                loc = f"第 {item['bar']} 小节" if item["bar"] > 0 else "全局"
                print(f"  - [{loc}] {item['detail']} (cost={item['cost']})")
        else:
            print("[自动修复] 原旋律已完全自洽，无需修改。")
        if output_txt_path is not None:
            print(f"已保存修正后的简谱: {Path(output_txt_path).resolve()}")

    return fixed_text, score_to_melody(verified, cfg), edits


# ---------------------------------------------------------------------------
# 4. Score -> MelodyTrack
# ---------------------------------------------------------------------------


def score_to_melody(parsed: ParsedScore, config_input: ConfigInput) -> MelodyTrack:
    """Convert a validated ``ParsedScore`` into a ``MelodyTrack`` compatible with ``utils.py``."""
    cfg = load_config(config_input)
    canonical_key, tonic_midi, scale = _normalize_key(cfg["key"])
    spb = parsed.steps_per_beat
    total_steps = max(1, len(parsed.bars) * parsed.steps_per_bar)
    roll = np.zeros((2, 128, total_steps), dtype=np.float32)
    vel = float(cfg["velocity"])

    for b_idx, bar in enumerate(parsed.bars):
        cursor = b_idx * parsed.steps_per_bar
        for ev in bar.events:
            n_steps = max(1, int(round(float(ev.beats * spb))))
            end = min(total_steps, cursor + n_steps)
            pitch = _event_to_pitch(ev, tonic_midi, scale)
            if pitch is not None and 0 <= pitch <= 127:
                roll[0, pitch, cursor:end] = vel
                if not ev.tied_from_prev:
                    roll[1, pitch, cursor] = 1.0
            cursor = end

    return MelodyTrack(
        roll=roll,
        time_signature=cfg["time_signature"],
        bpm=cfg["bpm"],
        key=canonical_key,
        program=cfg["program"],
    )


def compose_from_files(
    config_path: PathLike = "config.json",
    txt_path: PathLike = "melody.txt",
    auto_fix: bool = False,
    debug_path: PathLike = "debug.json",
    fixed_txt_path: Optional[PathLike] = "melody_fixed.txt",
    verbose: bool = True,
) -> MelodyTrack:
    """High-level entry point: validate Jianpu txt against JSON config and return MelodyTrack."""
    cfg = load_config(config_path)
    is_valid, _ = check_consistency(cfg, txt_path, debug_path=debug_path, verbose=verbose)
    if is_valid:
        parsed = parse_jianpu(Path(txt_path).read_text(encoding="utf-8"), cfg)
        return score_to_melody(parsed, cfg)
    if not auto_fix:
        raise ValueError(f"简谱与拍号配置不自洽，请查看 '{debug_path}' 或设置 auto_fix=True 自动修正。")
    _, melody, _ = autofix_score(cfg, txt_path, output_txt_path=fixed_txt_path, verbose=verbose)
    return melody