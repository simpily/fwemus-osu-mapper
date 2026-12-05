"""Parse and write osu! beatmap files (.osu).

The goal is a faithful round trip: parse(text) -> Beatmap -> write() gives a
file that osu! loads identically. Sections we model (timing points, hit
objects, difficulty, ...) are parsed into objects; sections we don't model
(Events, unknown sections) are kept as raw lines so nothing is lost.

Format reference: https://osu.ppy.sh/wiki/en/Client/File_formats/osu_(file_format)
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

# Hit object type bit flags
CIRCLE = 1 << 0
SLIDER = 1 << 1
NEW_COMBO = 1 << 2
SPINNER = 1 << 3
COMBO_SKIP_MASK = 0b0111_0000  # bits 4-6: how many combo colours to skip
HOLD = 1 << 7  # osu!mania hold note

# Sections written as "key: value" vs "key:value" (Editor/General use a space)
_KV_SECTIONS_SPACED = {"General", "Editor", "Colours"}
_KV_SECTIONS_TIGHT = {"Metadata", "Difficulty"}


def fmt_num(x: Union[int, float]) -> str:
    """Format a number the way it most likely appeared in the file."""
    if isinstance(x, int):
        return str(x)
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "Infinity" if x > 0 else "-Infinity"
    if math.isfinite(x) and x == int(x) and abs(x) < 1e15:
        return str(int(x))
    return repr(x)


def _num(s: str) -> Union[int, float]:
    s = s.strip()
    try:
        return int(s)
    except ValueError:
        return float(s)


# --------------------------------------------------------------------------
# Data classes
# --------------------------------------------------------------------------


@dataclass
class HitSample:
    normal_set: int = 0
    addition_set: int = 0
    index: int = 0
    volume: int = 0
    filename: str = ""
    n_fields: int = 5  # how many fields were present in the file

    @classmethod
    def parse(cls, s: str) -> "HitSample":
        parts = s.split(":")
        vals = [0, 0, 0, 0]
        for i in range(min(4, len(parts))):
            vals[i] = int(parts[i]) if parts[i] else 0
        # Everything after the 4th colon is the filename (kept verbatim, so a
        # stray trailing ":" survives the round trip)
        filename = ":".join(parts[4:]) if len(parts) > 4 else ""
        return cls(*vals, filename=filename, n_fields=min(len(parts), 5))

    def write(self) -> str:
        parts = [str(self.normal_set), str(self.addition_set), str(self.index),
                 str(self.volume), self.filename]
        return ":".join(parts[: self.n_fields])


@dataclass
class TimingPoint:
    time: float
    beat_length: float  # ms per beat if uninherited; negative = SV (-100/x) if inherited
    meter: int = 4
    sample_set: int = 0
    sample_index: int = 0
    volume: int = 100
    uninherited: bool = True
    effects: int = 0  # bit 0 = kiai, bit 3 = omit first barline
    n_fields: int = 8

    @property
    def bpm(self) -> Optional[float]:
        if self.uninherited and self.beat_length > 0:
            return 60000.0 / self.beat_length
        return None

    @property
    def slider_velocity(self) -> float:
        """SV multiplier for inherited points (1.0 for uninherited)."""
        if not self.uninherited and self.beat_length < 0:
            return -100.0 / self.beat_length
        return 1.0

    @property
    def kiai(self) -> bool:
        return bool(self.effects & 1)

    @classmethod
    def parse(cls, line: str) -> "TimingPoint":
        p = [x.strip() for x in line.split(",")]
        tp = cls(time=_num(p[0]), beat_length=float(p[1]), n_fields=len(p))
        if len(p) > 2: tp.meter = int(p[2])
        if len(p) > 3: tp.sample_set = int(p[3])
        if len(p) > 4: tp.sample_index = int(p[4])
        if len(p) > 5: tp.volume = int(p[5])
        if len(p) > 6: tp.uninherited = p[6] == "1"
        if len(p) > 7: tp.effects = int(p[7])
        return tp

    def write(self) -> str:
        parts = [fmt_num(self.time), fmt_num(self.beat_length), str(self.meter),
                 str(self.sample_set), str(self.sample_index), str(self.volume),
                 "1" if self.uninherited else "0", str(self.effects)]
        return ",".join(parts[: self.n_fields])


@dataclass
class HitObject:
    x: float
    y: float
    time: int
    type: int
    hitsound: int = 0
    # Slider fields
    curve_type: str = ""  # B (bezier), P (perfect circle), L (linear), C (catmull)
    # Control points. A str entry (e.g. "B") marks a new segment type inside
    # the slider (lazer multi-segment sliders); normal maps only have tuples.
    curve_points: list[Union[tuple[float, float], str]] = field(default_factory=list)
    slides: int = 1
    length: float = 0.0
    edge_sounds: Optional[list[int]] = None
    edge_sets: Optional[list[str]] = None
    # Spinner / hold end time
    end_time: Optional[int] = None
    hit_sample: Optional[HitSample] = None

    # -- convenience --------------------------------------------------------
    @property
    def is_circle(self) -> bool: return bool(self.type & CIRCLE)
    @property
    def is_slider(self) -> bool: return bool(self.type & SLIDER)
    @property
    def is_spinner(self) -> bool: return bool(self.type & SPINNER)
    @property
    def is_hold(self) -> bool: return bool(self.type & HOLD)
    @property
    def new_combo(self) -> bool: return bool(self.type & NEW_COMBO)
    @property
    def combo_skip(self) -> int: return (self.type & COMBO_SKIP_MASK) >> 4

    @property
    def kind(self) -> str:
        if self.is_slider: return "slider"
        if self.is_spinner: return "spinner"
        if self.is_hold: return "hold"
        return "circle"

    @classmethod
    def parse(cls, line: str) -> "HitObject":
        p = line.split(",")
        obj = cls(x=_num(p[0]), y=_num(p[1]), time=int(float(p[2])),
                  type=int(p[3]), hitsound=int(p[4]))
        rest = p[5:]
        if obj.is_slider:
            curve = rest[0].split("|")
            obj.curve_type = curve[0]
            for pt in curve[1:]:
                if not pt:
                    continue
                if ":" not in pt:
                    obj.curve_points.append(pt)  # segment type marker
                    continue
                cx, cy = pt.split(":")
                obj.curve_points.append((_num(cx), _num(cy)))
            obj.slides = int(rest[1])
            obj.length = _num(rest[2])
            tail = rest[3:]
            # Some maps skip edgeSounds/edgeSets and put the hit sample right
            # after the length ("...,1,475,0:0:0:0:")
            if tail and "|" not in tail[0] and tail[0].count(":") >= 3:
                obj.hit_sample = HitSample.parse(tail[0])
            else:
                if len(tail) > 0: obj.edge_sounds = [int(v) for v in tail[0].split("|")]
                if len(tail) > 1: obj.edge_sets = tail[1].split("|")
                if len(tail) > 2: obj.hit_sample = HitSample.parse(tail[2])
        elif obj.is_spinner:
            obj.end_time = int(float(rest[0]))
            if len(rest) > 1: obj.hit_sample = HitSample.parse(rest[1])
        elif obj.is_hold:
            # mania hold: endTime:hitSample
            end, _, sample = rest[0].partition(":")
            obj.end_time = int(float(end))
            if sample: obj.hit_sample = HitSample.parse(sample)
        else:
            if rest: obj.hit_sample = HitSample.parse(rest[0])
        return obj

    def write(self) -> str:
        parts = [fmt_num(self.x), fmt_num(self.y), str(self.time), str(self.type),
                 str(self.hitsound)]
        if self.is_slider:
            curve = "|".join([self.curve_type] +
                             [p if isinstance(p, str) else f"{fmt_num(p[0])}:{fmt_num(p[1])}"
                              for p in self.curve_points])
            parts += [curve, str(self.slides), fmt_num(self.length)]
            if self.edge_sounds is not None:
                parts.append("|".join(map(str, self.edge_sounds)))
            if self.edge_sets is not None:
                parts.append("|".join(self.edge_sets))
            if self.hit_sample is not None:
                parts.append(self.hit_sample.write())
        elif self.is_spinner:
            parts.append(str(self.end_time))
            if self.hit_sample is not None:
                parts.append(self.hit_sample.write())
        elif self.is_hold:
            s = str(self.end_time)
            if self.hit_sample is not None:
                s += ":" + self.hit_sample.write()
            parts.append(s)
        else:
            if self.hit_sample is not None:
                parts.append(self.hit_sample.write())
        return ",".join(parts)


# --------------------------------------------------------------------------
# Timing lookups (rules follow osu!lazer's legacy decoder)
# --------------------------------------------------------------------------

MIN_BEAT_LENGTH, MAX_BEAT_LENGTH = 6.0, 60000.0  # lazer clamps uninherited points
MIN_SV, MAX_SV = 0.1, 10.0                       # and slider velocity


class TimingIndex:
    """Fast lookups over a beatmap's timing points.

    - Uninherited points with a NaN/non-positive beat length are ignored.
    - The timing section at time t is the last valid uninherited point at or
      before t; times before the first one use the first one.
    - Slider velocity at t comes from the last point of either kind at or
      before t (ties: file order). An uninherited point resets it to 1.0,
      an inherited one sets 100 / -beat_length, clamped to [0.1, 10]; NaN
      gives 1.0.
    """

    def __init__(self, bm: "Beatmap"):
        self.slider_multiplier = bm.difficulty("SliderMultiplier", 1.4)
        # stable sort keeps file order for points that share a time
        pts = sorted(bm.timing_points, key=lambda tp: tp.time)
        self.sections: list[TimingPoint] = [
            tp for tp in pts
            if tp.uninherited and math.isfinite(tp.beat_length) and tp.beat_length > 0]
        self._section_times = [tp.time for tp in self.sections]
        self._all = pts
        self._all_times = [tp.time for tp in pts]

    @staticmethod
    def beat_length(tp: TimingPoint) -> float:
        return min(max(tp.beat_length, MIN_BEAT_LENGTH), MAX_BEAT_LENGTH)

    def section_index(self, t: float) -> Optional[int]:
        if not self.sections:
            return None
        return max(0, bisect.bisect_right(self._section_times, t) - 1)

    def timing_point_at(self, t: float) -> Optional[TimingPoint]:
        i = self.section_index(t)
        return None if i is None else self.sections[i]

    def beat_length_at(self, t: float) -> Optional[float]:
        tp = self.timing_point_at(t)
        return None if tp is None else self.beat_length(tp)

    def slider_velocity_at(self, t: float) -> float:
        i = bisect.bisect_right(self._all_times, t) - 1
        if i < 0:
            return 1.0
        tp = self._all[i]
        if tp.uninherited or not tp.beat_length < 0:  # also catches NaN
            return 1.0
        return min(max(-100.0 / tp.beat_length, MIN_SV), MAX_SV)

    def beat_position(self, t: float) -> Optional[tuple[int, float]]:
        """(section index, beats since that section's timing point).

        Measure snaps from the fractional part of the beat count. Beats are
        counted from each section's own point, so a mid-song offset reset
        doesn't push later objects off the grid.
        """
        i = self.section_index(t)
        if i is None:
            return None
        tp = self.sections[i]
        return i, (t - tp.time) / self.beat_length(tp)

    def slider_span_duration(self, obj: HitObject) -> float:
        """Time for one pass along the slider (ms)."""
        bl = self.beat_length_at(obj.time)
        if bl is None or obj.length <= 0:
            return 0.0
        px_per_beat = 100.0 * self.slider_multiplier * self.slider_velocity_at(obj.time)
        return obj.length / px_per_beat * bl

    def end_time(self, obj: HitObject) -> float:
        """When the object ends: slider end (all repeats), spinner/hold end,
        or the start time for circles. Sliders with no stored length (which
        osu! would compute from the curve) are treated as zero-length."""
        if obj.is_slider:
            return obj.time + self.slider_span_duration(obj) * obj.slides
        if obj.end_time is not None:
            return float(obj.end_time)
        return float(obj.time)


@dataclass
class Beatmap:
    format_version: int = 14
    # Ordered list of section names as they appeared (for faithful output order)
    section_order: list[str] = field(default_factory=list)
    # key/value sections: General, Editor, Metadata, Difficulty, Colours
    kv: dict[str, dict[str, str]] = field(default_factory=dict)
    timing_points: list[TimingPoint] = field(default_factory=list)
    hit_objects: list[HitObject] = field(default_factory=list)
    # Sections kept verbatim (Events, unknown sections)
    raw: dict[str, list[str]] = field(default_factory=dict)

    # -- convenience accessors --------------------------------------------
    def get(self, section: str, key: str, default=None):
        return self.kv.get(section, {}).get(key, default)

    @property
    def title(self) -> str: return self.get("Metadata", "Title", "")
    @property
    def artist(self) -> str: return self.get("Metadata", "Artist", "")
    @property
    def version(self) -> str: return self.get("Metadata", "Version", "")
    @property
    def creator(self) -> str: return self.get("Metadata", "Creator", "")
    @property
    def audio_filename(self) -> str: return self.get("General", "AudioFilename", "")
    @property
    def mode(self) -> int: return int(self.get("General", "Mode", "0"))

    def difficulty(self, key: str, default: float = 5.0) -> float:
        """HPDrainRate, CircleSize, OverallDifficulty, ApproachRate,
        SliderMultiplier, SliderTickRate. AR falls back to OD (old maps)."""
        v = self.get("Difficulty", key)
        if v is None and key == "ApproachRate":
            v = self.get("Difficulty", "OverallDifficulty")
        return float(v) if v is not None else default

    @property
    def uninherited_points(self) -> list[TimingPoint]:
        return [tp for tp in self.timing_points if tp.uninherited]

    # -- timing ----------------------------------------------------------------
    # Build a TimingIndex once when doing many lookups; the methods below
    # build a fresh one per call (fine for one-off use).
    def timing(self) -> "TimingIndex":
        return TimingIndex(self)

    def timing_point_at(self, t: float) -> Optional[TimingPoint]:
        return self.timing().timing_point_at(t)

    def slider_velocity_at(self, t: float) -> float:
        return self.timing().slider_velocity_at(t)

    def beat_position(self, t: float) -> Optional[tuple[int, float]]:
        return self.timing().beat_position(t)

    def end_time(self, obj: HitObject) -> float:
        return self.timing().end_time(obj)

    @property
    def last_end_time(self) -> Optional[float]:
        if not self.hit_objects:
            return None
        idx = self.timing()
        return max(idx.end_time(o) for o in self.hit_objects)

    def is_single_bpm(self, rel_tol: float = 1e-3, fold_octaves: bool = True) -> bool:
        """True if every timing section that is in play has the same tempo.

        Only uninherited points at or before the last object's end count
        (trailing points after the map ends are ignored). With fold_octaves,
        BPMs that differ by a power of two (182 vs 91) count as the same,
        because they share one beat grid. Note this says nothing about the
        offsets: maps often re-place a timing point mid-song with the same
        BPM, so always use beat_position() rather than one BPM + one offset.
        """
        idx = self.timing()
        end = self.last_end_time
        pts = [tp for i, tp in enumerate(idx.sections) if i == 0 or end is None or tp.time <= end]
        if not pts:
            return True
        base = idx.beat_length(pts[0])
        for tp in pts[1:]:
            r = math.log2(idx.beat_length(tp) / base)
            if not fold_octaves and abs(r) > rel_tol:
                return False
            if abs(r - round(r)) > rel_tol:
                return False
        return True

    @property
    def main_bpm(self) -> Optional[float]:
        """BPM that covers the most time between the first timing point and
        the end of the last object."""
        idx = self.timing()
        pts = idx.sections
        if not pts:
            return None
        end = self.last_end_time
        if end is None:
            end = pts[-1].time
        durations: dict[float, float] = {}
        for i, tp in enumerate(pts):
            start = tp.time
            stop = pts[i + 1].time if i + 1 < len(pts) else max(end, start)
            span = max(0.0, min(stop, end) - start)
            if i + 1 == len(pts) or span > 0:
                bpm = round(60000.0 / idx.beat_length(tp), 3)
                durations[bpm] = durations.get(bpm, 0.0) + span
        return max(durations, key=durations.get)

    # -- I/O -----------------------------------------------------------------
    @classmethod
    def parse(cls, text: str) -> "Beatmap":
        bm = cls()
        text = text.lstrip("﻿")
        section = None
        for raw_line in text.splitlines():
            line = raw_line.rstrip("\r\n")
            stripped = line.strip()
            if section is None and stripped.startswith("osu file format v"):
                bm.format_version = int(stripped.rsplit("v", 1)[1])
                continue
            if stripped.startswith("[") and stripped.endswith("]"):
                section = stripped[1:-1]
                if section not in bm.section_order:
                    bm.section_order.append(section)
                continue
            if section is None:
                continue
            if section in _KV_SECTIONS_SPACED or section in _KV_SECTIONS_TIGHT:
                if not stripped or stripped.startswith("//"):
                    continue
                key, sep, val = line.partition(":")
                if sep:
                    bm.kv.setdefault(section, {})[key.strip()] = val.strip()
            elif section == "TimingPoints":
                if stripped and not stripped.startswith("//"):
                    bm.timing_points.append(TimingPoint.parse(stripped))
            elif section == "HitObjects":
                if stripped and not stripped.startswith("//"):
                    bm.hit_objects.append(HitObject.parse(stripped))
            else:
                bm.raw.setdefault(section, []).append(line)
        # Trim trailing blank lines from raw sections
        for lines in bm.raw.values():
            while lines and not lines[-1].strip():
                lines.pop()
        return bm

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Beatmap":
        return cls.parse(Path(path).read_text(encoding="utf-8-sig", errors="replace"))

    def write(self) -> str:
        out = [f"osu file format v{self.format_version}", ""]
        if self.section_order:
            # Parsed map: keep its sections, in its order
            order = list(self.section_order)
            for s in self.kv:
                if s not in order:
                    order.append(s)
            for s, has in (("TimingPoints", self.timing_points), ("HitObjects", self.hit_objects)):
                if has and s not in order:
                    order.append(s)
        else:
            # Map built from scratch: standard layout
            order = ["General", "Editor", "Metadata", "Difficulty", "Events",
                     "TimingPoints", "Colours", "HitObjects"]
            order = [s for s in order
                     if s in self.kv or s in self.raw or s in ("Events", "TimingPoints", "HitObjects")]
            order += [s for s in self.raw if s not in order]
        for s in order:
            out.append(f"[{s}]")
            if s in _KV_SECTIONS_SPACED or s in _KV_SECTIONS_TIGHT:
                sep = ": " if s in _KV_SECTIONS_SPACED else ":"
                for k, v in self.kv.get(s, {}).items():
                    out.append(f"{k}{sep}{v}")
            elif s == "TimingPoints":
                out += [tp.write() for tp in self.timing_points]
            elif s == "HitObjects":
                out += [ho.write() for ho in self.hit_objects]
            else:
                out += self.raw.get(s, [])
            out.append("")
        return "\r\n".join(out)

    def save(self, path: Union[str, Path]) -> None:
        Path(path).write_text(self.write(), encoding="utf-8", newline="")
