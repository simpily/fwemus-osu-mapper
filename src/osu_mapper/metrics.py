"""Metrics for comparing generated maps with human maps (roadmap step 6).

- rhythm_f1: how many object start times match a reference map within a
  tolerance (each reference object can be matched once)
- map_stats: density, slider/1-4 shares, spacing, and playability checks
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .beatmap import Beatmap
from .snaps import analyse


@dataclass
class F1:
    precision: float
    recall: float
    f1: float
    matched: int


def rhythm_f1(times: Sequence[float], ref_times: Sequence[float], tol_ms: float = 20.0) -> F1:
    """Greedy one-to-one matching of sorted times within +-tol_ms."""
    a, b = sorted(times), sorted(ref_times)
    i = j = hit = 0
    while i < len(a) and j < len(b):
        d = a[i] - b[j]
        if abs(d) <= tol_ms:
            hit += 1
            i += 1
            j += 1
        elif d < 0:
            i += 1
        else:
            j += 1
    p = hit / len(a) if a else 0.0
    r = hit / len(b) if b else 0.0
    return F1(p, r, 2 * p * r / (p + r) if p + r else 0.0, hit)


def _circle_radius(bm: Beatmap) -> float:
    return 54.4 - 4.48 * bm.difficulty("CircleSize")


def map_stats(bm: Beatmap) -> dict:
    """Per-map numbers that can be compared between generated and human maps.

    Playability checks:
      out_of_field   objects whose start is outside 0-512 x 0-384
      time_overlaps  objects starting before the previous one ends
      off_grid       starts not on the 1/16 grid of their timing section
      close_overlaps objects drawn on top of a recent object (non-consecutive,
                     < 2 s apart, centres closer than one circle radius)
    """
    objs = sorted(bm.hit_objects, key=lambda o: o.time)
    idx = bm.timing()
    snaps = analyse(bm, idx=idx)
    radius = _circle_radius(bm)
    n = len(objs)
    if not n:
        return {"objects": 0}
    first, last = objs[0].time, idx.end_time(objs[-1])
    bl = idx.beat_length_at(objs[n // 2].time) or 500.0
    half_beat_dists = []
    for a, b in zip(objs, objs[1:]):
        if a.is_slider or a.is_spinner or b.is_spinner:
            continue  # slider end positions need curve maths; skip those gaps
        gap = (b.time - a.time) / (idx.beat_length_at(b.time) or bl)
        if abs(gap - 0.5) < 0.02:
            half_beat_dists.append(math.dist((a.x, a.y), (b.x, b.y)))
    close = 0
    for i, a in enumerate(objs):
        for b in objs[i + 2:i + 12]:
            if b.time - a.time < 2000 and math.dist((a.x, a.y), (b.x, b.y)) < radius:
                close += 1
    return {
        "objects": n,
        "obj_per_beat": n / max((last - first) / bl, 1e-9),
        "slider_share": sum(o.is_slider for o in objs) / n,
        # v1.6.1: sliders lasting 1/4 beat or less, as a share of sliders
        "slider_quarter": (sum(idx.slider_span_duration(o) <= 0.3 * (idx.beat_length_at(o.time) or bl)
                               for o in objs if o.is_slider)
                           / max(1, sum(o.is_slider for o in objs))),
        "quarter_share": sum(s.snap in (4, 8, 16) for s in snaps) / n,
        "new_combo_share": sum(o.new_combo for o in objs) / n,
        "half_beat_spacing": float(np.median(half_beat_dists)) if half_beat_dists else float("nan"),
        "out_of_field": sum(not (0 <= o.x <= 512 and 0 <= o.y <= 384) for o in objs),
        "time_overlaps": sum(idx.end_time(a) >= b.time for a, b in zip(objs, objs[1:])
                             if not (a.is_spinner or b.is_spinner)),
        "off_grid": sum(s.snap is None for s in snaps),
        "close_overlaps": close,
        **placement_stats(bm),
    }


PAUSE_BEATS = (0.9, 2.5)   # a pause: this long from one object's end to the next start
PAUSE_AROUND = 4           # start-to-start gaps looked at on each side


def pause_stats(bm: Beatmap) -> dict:
    """Holes in steady rhythm (v1.5, play-test of v1.4.5: "an awkward pause
    that makes things feel choppy", "rest pockets" in FREEDOM DiVE).

    A pause is an end-to-start gap of 0.9-2.5 beats where the start-to-start
    gaps of the 4 objects before and after it are steady and short: their
    median at most half the pause and the second longest at most 3/4 of it.
    Breaks between sections are longer or not surrounded by steady play, so
    they don't count. A pocket is a pause inside dense play (neighbours 1/2
    beat or less)."""
    idx = bm.timing()
    objs = [o for o in sorted(bm.hit_objects, key=lambda o: o.time) if not o.is_spinner]
    if len(objs) < 2 * PAUSE_AROUND + 2:
        return {"pauses_per_min": 0.0, "pockets_per_min": 0.0}
    gaps, starts = [], []
    for a, b in zip(objs, objs[1:]):
        bl = idx.beat_length_at(b.time) or 500.0
        gaps.append((b.time - idx.end_time(a)) / bl)
        starts.append((b.time - a.time) / bl)
    starts = np.array(starts)
    k, n_p, n_k = PAUSE_AROUND, 0, 0
    for i, gap in enumerate(gaps):
        if not PAUSE_BEATS[0] <= gap <= PAUSE_BEATS[1] or i < k or i + k >= len(gaps):
            continue
        around = np.r_[starts[i - k:i], starts[i + 1:i + 1 + k]]
        if np.median(around) <= gap / 2 + 1e-6 and np.sort(around)[-2] <= 0.75 * gap + 1e-6:
            n_p += 1
            n_k += bool(np.median(around) <= 0.5 + 1e-6)
    minutes = max((objs[-1].time - objs[0].time) / 60000.0, 1e-3)
    return {"pauses_per_min": n_p / minutes, "pockets_per_min": n_k / minutes}


def placement_stats(bm: Beatmap) -> dict:
    """How the cursor moves (v1.4 measures), from each object's move off the
    previous object's end (slider paths included):
      move_half / move_quarter / move_beat  median distance (px) of moves
                     whose gap (previous end to this start) is 1/2, 1/4, 1 beat
      turn_sharp     share of turns over 120 degrees (back-and-forth jumps)
      turn_straight  share under 30 degrees (straight-line flow)
      turn_mean      mean |turn| in degrees
      spacing_consistency  median |d1 - d2| / mean(d1, d2) over consecutive
                     moves with the same gap (1/2 or 1 beat): 0 = equal rhythm,
                     equal spacing
      slider_turn    median |angle| between the move into a slider and the
                     direction its body leaves (degrees)
      slider_bend    median |bend| of slider bodies, end direction minus
                     head direction (degrees; v1.4.3)
      after_slider_turn  mean |turn| of the move after a slider's end
                     (degrees; v1.4.3: does the slider lead into the next note)
      stream_spacing  like spacing_consistency, for consecutive moves 1/4
                     beat apart (unstacked; v1.4.4)
      stream_turn_mean / stream_turn_sharp  mean |turn| and share over 45
                     degrees of moves inside streams (both moves 1/4 beat,
                     unstacked; v1.4.4: curved and angled streams)
    Stacks (moves under 8 px) count for distances but not turns.
    """
    from .placement import STACK_PX, Walk, advance, move_targets, objects_from_beatmap, wrap

    objs = objects_from_beatmap(bm)
    w, dists, gaps, turns, sl, bends, after, tlist = Walk(), [], [], [], [], [], [], []
    for ob in objs:
        if ob.first:
            w = Walk(x=w.x, y=w.y, heading=w.heading)
        heading = w.heading
        _, _, _, move_dir, d, _ = move_targets(ob, w)
        dists.append(d); gaps.append(ob.gap if not ob.first else np.nan)
        tlist.append(np.nan)
        if d >= STACK_PX and not ob.first:
            turns.append(abs(math.degrees(wrap(move_dir - heading))))
            tlist[-1] = turns[-1] if ob.kind == 1 else np.nan
            if w.last_kind == 2:
                after.append(turns[-1])
        if ob.kind == 2 and ob.body >= 10:
            bends.append(abs(math.degrees(ob.bend)))
        if ob.kind == 2 and ob.body >= 10 and d >= STACK_PX:
            sl.append(abs(math.degrees(wrap(ob.head_dir - move_dir))))
        advance(ob, w, move_dir, d)
    d, g = np.array(dists), np.array(gaps)
    out = {}
    for name, gap in (("move_quarter", 0.25), ("move_half", 0.5), ("move_beat", 1.0)):
        m = np.abs(g - gap) < 0.03
        out[name] = float(np.median(d[m])) if m.any() else float("nan")
    tr = np.array(turns)
    out["turn_sharp"] = float((tr > 120).mean()) if len(tr) else float("nan")
    out["turn_straight"] = float((tr < 30).mean()) if len(tr) else float("nan")
    out["turn_mean"] = float(tr.mean()) if len(tr) else float("nan")
    rel = []
    for i in range(1, len(d)):
        for gap in (0.5, 1.0):
            if abs(g[i] - gap) < 0.03 and abs(g[i - 1] - gap) < 0.03 and d[i] + d[i - 1] > 2 * STACK_PX:
                rel.append(abs(d[i] - d[i - 1]) / ((d[i] + d[i - 1]) / 2))
    out["spacing_consistency"] = float(np.median(rel)) if rel else float("nan")
    srel, sturn = [], []
    for i in range(1, len(d)):
        if abs(g[i] - 0.25) < 0.03 and abs(g[i - 1] - 0.25) < 0.03 and min(d[i], d[i - 1]) >= STACK_PX:
            srel.append(abs(d[i] - d[i - 1]) / ((d[i] + d[i - 1]) / 2))
            if not np.isnan(tlist[i]):
                sturn.append(tlist[i])
    out["stream_spacing"] = float(np.median(srel)) if srel else float("nan")
    out["stream_turn_mean"] = float(np.mean(sturn)) if sturn else float("nan")
    out["stream_turn_sharp"] = float((np.array(sturn) > 45).mean()) if sturn else float("nan")
    out["slider_turn"] = float(np.median(sl)) if sl else float("nan")
    out["slider_bend"] = float(np.median(bends)) if bends else float("nan")
    out["after_slider_turn"] = float(np.mean(after)) if after else float("nan")
    return out



SWING_SMOOTH = 8        # strain sections (400 ms each) averaged: 3.2 s


def swing_stats(bm: Beatmap) -> dict:
    """v1.6: how evenly the difficulty is spread over the map (friends'
    play-test of v1.5.2: "some dead space and then suddenly a nightmare").
    From rosu-pp's aim + speed strain per 400 ms, averaged over 3.2 s,
    between the first and last object:
      dead_share   share of the time under 40% of the map's median strain
      peak_ratio   90th percentile of the strain over its median
      swing        90th percentile of the change over 3.2 s, over the median
                   (how suddenly it gets harder or easier)"""
    import rosu_pp_py as rosu
    nan = {"dead_share": float("nan"), "peak_ratio": float("nan"), "swing": float("nan")}
    if len(bm.hit_objects) < 20:
        return nan
    st = rosu.Difficulty().strains(rosu.Beatmap(content=bm.write()))
    c = np.asarray(st.aim, float) + np.asarray(st.speed, float)
    first = min(o.time for o in bm.hit_objects)
    last = max(o.time for o in bm.hit_objects)
    c = c[int(first // st.section_length): int(last // st.section_length) + 1]
    if len(c) < 2 * SWING_SMOOTH:
        return nan
    sm = np.convolve(c, np.ones(SWING_SMOOTH) / SWING_SMOOTH, mode="valid")
    med = float(np.median(sm))
    if med <= 0:
        return nan
    return {"dead_share": float((sm < 0.4 * med).mean()),
            "peak_ratio": float(np.quantile(sm, 0.9) / med),
            "swing": float(np.quantile(np.abs(sm[SWING_SMOOTH:] - sm[:-SWING_SMOOTH]), 0.9) / med)}

def star_rating(bm: Beatmap) -> float:
    import rosu_pp_py as rosu
    return float(rosu.Difficulty().calculate(rosu.Beatmap(content=bm.write())).stars)


def wrap_ms(x: float, period: float) -> float:
    return (x + period / 2) % period - period / 2


def nearest_by_stars(stars: float, candidates: dict, exclude: Optional[str] = None):
    """(key, value) with the closest star rating; values are (stars, ...)."""
    pool = [(k, v) for k, v in candidates.items() if k != exclude]
    return min(pool, key=lambda kv: abs(kv[1][0] - stars)) if pool else (None, None)
