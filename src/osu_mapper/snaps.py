"""Where objects fall on the beat grid.

A "snap" is the beat division an object sits on: 1 means on a beat (1/1),
2 means on a half beat (1/2) but not a full beat, 4 means on a quarter beat
but not a half beat, and so on. Each object gets the coarsest division it
fits within a tolerance in milliseconds, or None if it fits none.

Beats are counted from the object's own timing section (TimingIndex.
beat_position), so mid-song timing resets don't push objects off the grid.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .beatmap import Beatmap, HitObject, TimingIndex

# Coarsest first, so an object on a full beat counts as 1/1, not 1/2 or 1/4
DIVISORS = (1, 2, 3, 4, 6, 8, 12, 16)
TOLERANCE_MS = 2.0  # object times are whole ms; slider ends are computed


def snap_divisor(beats: float, beat_length: float, tol_ms: float = TOLERANCE_MS,
                 divisors: tuple[int, ...] = DIVISORS) -> Optional[int]:
    """Coarsest divisor d such that `beats` is within tol_ms of a 1/d tick."""
    for d in divisors:
        ticks = beats * d
        if abs(ticks - round(ticks)) / d * beat_length <= tol_ms:
            return d
    return None


@dataclass
class ObjectSnap:
    index: int
    time: int
    kind: str                     # circle / slider / spinner
    new_combo: bool
    section: int                  # timing section index
    beat: float                   # beats since the section's timing point
    beat_length: float
    snap: Optional[int]           # divisor of the start, None = off grid
    end_time: float
    end_snap: Optional[int]       # sliders only: divisor of the slider end
    gap_beats: Optional[float]    # start-to-start gap from the previous object
    rest_beats: Optional[float]   # gap from the previous object's end


def analyse(bm: Beatmap, tol_ms: float = TOLERANCE_MS,
            idx: Optional[TimingIndex] = None) -> list[ObjectSnap]:
    """Snap information for every hit object in time order."""
    idx = idx or bm.timing()
    out: list[ObjectSnap] = []
    prev: Optional[HitObject] = None
    prev_end = 0.0
    for i, obj in enumerate(sorted(bm.hit_objects, key=lambda o: o.time)):
        pos = idx.beat_position(obj.time)
        if pos is None:  # no usable timing point at all
            return []
        section, beat = pos
        bl = idx.beat_length(idx.sections[section])
        end = idx.end_time(obj)
        end_snap = None
        if obj.is_slider:
            end_section, end_beat = idx.beat_position(end)
            end_snap = snap_divisor(end_beat, idx.beat_length(idx.sections[end_section]), tol_ms)
        gap = rest = None
        if prev is not None:
            gap = (obj.time - prev.time) / bl
            rest = (obj.time - prev_end) / bl
        out.append(ObjectSnap(
            index=i, time=obj.time, kind=obj.kind, new_combo=obj.new_combo,
            section=section, beat=beat, beat_length=bl,
            snap=snap_divisor(beat, bl, tol_ms), end_time=end, end_snap=end_snap,
            gap_beats=gap, rest_beats=rest))
        prev, prev_end = obj, end
    return out


def snap_label(d: Optional[int]) -> str:
    return "off" if d is None else f"1/{d}"
