"""Place a map's notes with the placement model (v1.4).

For each note in order: the model reads the note's rhythm and the walk so
far and gives distributions over the move's distance and turn (and, for a
slider, the direction it leaves its head). A move is sampled from them and
kept if it passes v1's rules (inside the playfield, not on top of a recent
note unless it is a stack, the slider fits); otherwise it is drawn again,
up to MAX_TRIES times, then v1's rule-based choice is used. The spacing
scale from the star calibration multiplies the sampled distances.
"""

from __future__ import annotations

import math
import os
from dataclasses import replace
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from .placement import (BANDS, CIRCLE, DIST_EDGES, SLIDER, STACK_PX, Obj, Walk, advance, angle_from_bin,
                        audio_inputs, dist_bin, dist_from_bin, features, wrap)
from .placement_model import PlacementConfig, PlacementModel, build_model

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models" / "placement"
MAX_TRIES = 24
TURN_TRIES = 6
TEMPERATURE = 0.85
# v1.4.2: a move with the same rhythm as the one before leans towards the
# same distance (human maps: spacing consistency 0.14, v1.4.1: 0.23). The
# model's distance odds are multiplied by 1 + SAME_PULL * k, k a bump around
# the previous distance (SAME_WIDTH in log distance); a draw in the previous
# distance's own bin copies it exactly.
SAME_PULL = 2.0   # val: consistency 0.12 (human 0.14; 5 gives 0.09, 15 gives 0.06)
SAME_WIDTH = 0.12
# v1.4.3: the stack chance inside runs of 3+ 1/4 notes is capped by stars.
# Ranked maps at 140-250 BPM stack (median share of run moves): under 4*
# 100%, 4-5.5* 43%, 5.5-6.5* 25%, 6.5-8* 14%. FREEDOM DiVE 7.2* (v1.4.2)
# stacked 32%, which made its streams choppy.
STREAM_STACK_STARS = (4.0, 4.75, 6.0, 7.25)
STREAM_STACK_MAX = (1.0, 0.45, 0.25, 0.18)
STREAM_STACK_FLOOR = 0.5   # and at least half that: unstacked runs cost stars,
                           # and the star calibration then cuts notes
# v1.4.3: a slider's shape comes from the model's bend (exit direction minus
# head direction). Under STRAIGHT_BEND it is a straight line or, if long, an
# S-curve (which leaves and arrives the same way); above, an arc that turns
# by the bend, capped at MAX_BEND.
STRAIGHT_BEND = 0.1
BEND_TEMPERATURE = 1.0   # the model's own odds: 0.85 favoured straight lines
WAVE_SHARE = 0.5      # of long (WAVE_MIN px+) low-bend sliders; v1.3's mix
WAVE_MIN = 120
MAX_BEND = 2.5
# v1.4.4: inside streams (a move 1/4 beat after a 1/4-beat move) the
# distance leans to the previous one much harder (val maps: consecutive
# stream moves differ by a median 2% in ranked maps, 22% in v1.4.3, 2% now).
# (A pull of the turn towards the previous turn, 3-10, and a lower turn
# temperature in streams were tried: neither brought stream turns closer.)
STREAM_PULL = 10.0
# ranked maps keep quarter-beat chains even only for some patterns (kinds of
# the objects i-2, i-1, i; median change between the two moves): circle
# circle circle 2%, circle circle slider 2%, slider circle slider 3%, but
# slider-end to circle moves vary (circle slider circle 26%, slider circle
# circle 27%: kicksliders), and slider chains a little (9-17%). Multiplier
# of STREAM_PULL per pattern; patterns not listed get none.
STREAM_PULL_BY_KINDS = {(CIRCLE, CIRCLE, CIRCLE): 1.0, (CIRCLE, CIRCLE, SLIDER): 1.0,
                        (SLIDER, CIRCLE, SLIDER): 1.0, (SLIDER, SLIDER, CIRCLE): 0.2,
                        (CIRCLE, SLIDER, SLIDER): 0.2, (SLIDER, SLIDER, SLIDER): 0.2}
# v1.4.5: in generation the model draws stream moves (1/4 beat apart,
# unstacked) wider than ranked maps: val maps above 140 BPM, ranked
# ~40 px, generated 1.36-1.52x that in every BPM band from 140 to 210 and
# every star band from 4*; with human context it matches them (40 px), so
# it is drift. Wide streams cost stars, and the calibration then cut notes
# (FREEDOM DiVE 7.2*: 1359 -> 1155). Stream moves are scaled by 0.7 from
# 160 BPM (eased in from 140); slower songs' 1/4 notes are spaced rhythms,
# not streams (ranked 84 px, generated 74), and keep their distance.
STREAM_SCALE_BPM = (140.0, 160.0)
STREAM_SCALE = (1.0, 0.7)
# a move is redrawn if it lands within OVERLAP_R circle radii of a note
# from the last OVERLAP_MS (not the one just before it)
# v1.5.1: calmer easy maps. Under 3 stars generated maps move 69 px per
# 1/2 beat (ranked 54) and turn over 120 degrees 14% of the time (ranked 2%);
# at 3-4 stars 109 vs 92 px and 24% vs 8% (eval_placement, val). Both ease
# off by stars: full effect up to CALM_STARS[0], none from CALM_STARS[1].
# With star calibration (generated val maps) the distance is already right
# (<3 stars 48 px, ranked 54), so only the turns are calmed. Sharp turns,
# penalty 0 / 1 / 2 / 4: <3 stars 9 / 4 / 2 / 1% (ranked 2%), 3-4 stars
# 16 / 11 / 7 / 3% (ranked 8%); from 4 stars generated maps already turn
# less than ranked ones (24% vs 30%), so the effect ends at 4.
CALM_STARS = (3.0, 4.0)
CALM_SCALE = 1.0          # distance factor at full effect (1 = off)
CALM_SHARP = 2.0          # logit penalty on turns over 120 degrees at full effect (0 = off)
# v1.5.1: a slider that doesn't fit tries nearby head angles (radians) before
# the whole move is redrawn: redrawing favoured sliders aimed sideways
# (slider vs move 96 degrees, ranked 68). Generated val maps (185), slider
# vs move per map: +-0.2/0.4 rad -3.0 +- 1.8 degrees, +-0.3/0.6/0.9 rad
# -5.1 +- 2.1 (5-6 stars 103 -> 96, 6+ 114 -> 103, ranked 87 / 84);
# 1/2-beat moves unchanged (-0.8 +- 3.7 px), stars and pauses unchanged.
HEAD_NUDGES = (0.0, 0.3, -0.3, 0.6, -0.6, 0.9, -0.9)

# v1.6-alpha: phrase planning. Notes are placed PLAN_TICKS (1/4 beats) at a
# time; with PLAN_K > 1 each phrase is rolled out PLAN_K times from the same
# state and the best kept: "lp" = the model's log-probability of its own
# draws, "tries" = fewest redraws by the rules (the phrase that fit as drawn).
# PLAN_K = 1 is v1.5.2 exactly. By stars (val, 341 maps): "tries" x8 keeps
# the model's own spread under 5.5 stars ("lp" made 4-5.5 star maps too calm:
# sharp turns 12% vs ranked 24%, moves 100 vs 124 px); "lp" x4 from 5.5 stars
# fixes slider direction and stream turns there without losing spacing.
PLAN_BY_STARS = ((4.0, 8, "tries"), (99.0, 1, "lp"))   # (below stars, K, score); v1.6-beta: plan only < 4★
DEFAULT_PLACEMENT = "v1.6_tf_audio"   # v1.6-beta: Transformer
PLAN_K = None          # set to override PLAN_BY_STARS (sweeps)
PLAN_TICKS = 32
PLAN_SCORE = None
FALLBACK_LP = 10.0      # lp cost of a note v1's rules had to place
FALLBACK_TRIES = 2 * 24  # tries cost of the same
OVERLAP_MS = 2000
OVERLAP_R = 1.6
# v1.4.4: inside streams a note may land on the notes of the last half beat
# (ranked circle streams turn back and forth: 10% of their turns are over
# 150 degrees; the overlap rule turned those into in-between turns: 3% in
# v1.4.3, 8% now)
STREAM_OVERLAP_BEATS = 0.55
_CENTRES = np.array([dist_from_bin(b, 0.5) for b in range(len(DIST_EDGES))])


class BandedPlacement:
    """One placement model per star band (v1.4.1): models/placement/<name>/b<k>/."""

    def __init__(self, models: list):
        self.models = models

    def for_stars(self, stars: float) -> PlacementModel:
        for (lo, hi), m in zip(BANDS, self.models):
            if stars < hi:
                return m
        return self.models[-1]


def load_placement_model(name: Optional[str] = None):
    """models/placement/<name>; default: $OSU_MAPPER_PLACEMENT, else DEFAULT_PLACEMENT."""
    name = name or os.environ.get("OSU_MAPPER_PLACEMENT", DEFAULT_PLACEMENT)
    if (MODELS / name / "b0" / "best.pt").exists():
        return BandedPlacement([load_placement_model(f"{name}/b{k}") for k in range(len(BANDS))])
    path = MODELS / name / "best.pt"
    if not path.exists():
        raise FileNotFoundError(f"no placement model at {path}: run scripts/build_placement.py "
                                f"and scripts/train_placement.py --name {name}")
    state = torch.load(path, map_location="cpu")
    model = build_model(PlacementConfig(**state["config"]))
    model.load_state_dict(state["model"])
    return model.eval()


def _snap(tick: int) -> int:
    return {0: 0, 2: 1}.get(tick % 4, 2)


def note_objects(notes) -> list[Obj]:
    """Placement objects for generator notes (ticks on the 1/4 grid)."""
    out = []
    for i, n in enumerate(notes):
        end = n.tick + n.slider_beats * n.slides * 4
        prev_end = None if i == 0 else notes[i - 1].tick + notes[i - 1].slider_beats * notes[i - 1].slides * 4
        gap = 99.0 if prev_end is None else (n.tick - prev_end) / 4
        out.append(Obj(time=n.time, kind=SLIDER if n.slider_beats else CIRCLE, gap=gap,
                       gap_start=99.0 if i == 0 else (n.tick - notes[i - 1].tick) / 4,
                       gap_next=99.0 if i + 1 == len(notes) else (notes[i + 1].tick - end) / 4,
                       slide_beats=n.slider_beats, slides=n.slides, new_combo=n.new_combo,
                       snap=_snap(n.tick), first=i == 0 or gap > 8))
    return out


def in_stream(objs: list[Obj], i: int) -> bool:
    """A circle 1/4 beat (or less) after a circle."""
    return (i > 0 and objs[i].kind == CIRCLE and objs[i - 1].kind == CIRCLE
            and not objs[i].first and objs[i].gap_start <= 0.25)


def in_run(objs: list[Obj], i: int) -> bool:
    """Inside a run of 3+ notes 1/4 beat apart (not a double, which mappers
    stack about half the time)."""
    return in_stream(objs, i) and ((i + 1 < len(objs) and in_stream(objs, i + 1))
                                   or in_stream(objs, i - 1))


def stream_stack_max(stars: float) -> float:
    return float(np.interp(stars, STREAM_STACK_STARS, STREAM_STACK_MAX))


def same_rhythm(objs: list[Obj], i: int) -> bool:
    """The move into note i has the same gap (1/2 beat or more) as the move
    before it."""
    return (i > 1 and not objs[i].first and not objs[i - 1].first and objs[i].gap >= 0.5
            and abs(objs[i].gap - objs[i - 1].gap) < 0.03)


def calm_weight(stars: float) -> float:
    """1 at CALM_STARS[0] and below, 0 from CALM_STARS[1]."""
    lo, hi = CALM_STARS
    return float(np.clip((hi - stars) / (hi - lo), 0.0, 1.0))


_SHARP_BINS = torch.tensor([abs(angle_from_bin(b, 0.5)) > math.radians(120) for b in range(36)])


def _pull(logits: torch.Tensor, prev: float, strength: Optional[float] = None) -> torch.Tensor:
    """Distance logits leaning towards `prev` px (see SAME_PULL)."""
    with np.errstate(divide="ignore"):
        k = np.exp(-0.5 * (np.log(np.maximum(_CENTRES, 1e-6) / prev) / SAME_WIDTH) ** 2)
    k[0] = 0.0
    s = SAME_PULL if strength is None else strength
    return logits + TEMPERATURE * torch.from_numpy(np.log1p(s * k)).to(logits.dtype)


def in_stream_move(objs: list[Obj], i: int) -> bool:
    """Move i and the move before it both start 1/4 beat (or less) after
    the previous object ends, circles or sliders: the middle of a stream,
    or a quarter-beat chain through sliders (ranked maps keep those even
    too: circle, circle, slider differ by 2%; v1.4.3 15%)."""
    return (i > 1 and not objs[i].first and not objs[i - 1].first
            and objs[i].gap <= 0.26 and objs[i - 1].gap <= 0.26)


def slider_shape(length: float, bend: float, rng: np.random.Generator) -> tuple[str, float]:
    """(shape, bend) for _slider_path from the model's drawn bend."""
    if abs(bend) < STRAIGHT_BEND:
        if length >= WAVE_MIN and rng.random() < WAVE_SHARE:
            return "wave", rng.choice([-1, 1]) * rng.uniform(0.6, 1.0)
        return "arc", 0.0
    return "arc", float(np.clip(bend, -MAX_BEND, MAX_BEND))


def _sample(logits: torch.Tensor, rng: np.random.Generator, temperature: Optional[float] = None) -> int:
    p = torch.softmax(logits / (temperature or TEMPERATURE), -1).double().numpy()
    return int(rng.choice(len(p), p=p / p.sum()))


@torch.no_grad()
def place_with_model(notes, st, rng: np.random.Generator, spacing_scale: float,
                     model: PlacementModel, bpm: float, trace: Optional[list] = None,
                     audio: Optional[np.ndarray] = None) -> dict:
    """Sets pos / curve / end_pos of every note. Returns counts of how notes
    were placed (model, fallback).

    v1.6-alpha: notes are placed a phrase (PLAN_TICKS) at a time. With
    PLAN_K > 1 each phrase is rolled out PLAN_K times from the same state
    and the rollout with the best PLAN_SCORE is kept (see the module doc)."""
    if hasattr(model, "for_stars"):
        model = model.for_stars(st.stars)
    objs = note_objects(notes)
    ctx = _Ctx(notes, objs, st, rng, spacing_scale, model, bpm)
    ctx.audio_in = audio_inputs([ob.time for ob in objs], bpm, audio)   # v1.6
    w = Walk()
    state = None
    recent: list[tuple[float, float, float]] = []
    stats = {"model": 0, "fallback": 0}
    k_plan, plan_score = plan_settings(st.stars)
    for lo, hi in _phrases(notes, objs):
        if k_plan == 1:
            for i in range(lo, hi):
                w, state, _ = _place_note(ctx, i, w, state, recent, stats, trace)
            continue
        best = None
        for _ in range(k_plan):
            w_c, state_c, recent_c = replace(w, history=list(w.history)), state, list(recent)
            stats_c = {"model": 0, "fallback": 0}
            trace_c = [] if trace is not None else None
            score = {"lp": 0.0, "tries": 0.0}
            for i in range(lo, hi):
                w_c, state_c, sc = _place_note(ctx, i, w_c, state_c, recent_c, stats_c, trace_c)
                score["lp"] += sc["lp"]
                score["tries"] -= sc["redraws"] + FALLBACK_TRIES * sc["fallback"]
            s = _plan_score(score, plan_score)
            if best is None or s > best[0]:
                best = (s, w_c, state_c, recent_c, stats_c, trace_c, [_snapshot(notes[i], objs[i]) for i in range(lo, hi)])
        _, w, state, recent, stats_c, trace_c, snaps = best
        for i, snap in zip(range(lo, hi), snaps):
            _restore(notes[i], objs[i], snap)
        for key in stats:
            stats[key] += stats_c[key]
        if trace is not None:
            trace.extend(trace_c)
    return stats


def plan_settings(stars: float) -> tuple[int, str]:
    """(candidates per phrase, score) for a map of `stars`."""
    k, score = next((k, sc) for hi, k, sc in PLAN_BY_STARS if stars < hi)
    if PLAN_K is not None:
        k = PLAN_K
    if PLAN_SCORE is not None:
        score = PLAN_SCORE
    return max(1, int(k)), score


def _plan_score(score: dict, kind: str) -> float:
    if kind == "lp":
        return score["lp"]
    if kind == "tries":   # fewest redraws; ties go to the likelier phrase
        return score["tries"] + 1e-3 * score["lp"]
    raise ValueError(f"plan score {kind!r}")


def _phrases(notes, objs) -> list[tuple[int, int]]:
    """(start, end) index ranges: PLAN_TICKS-long blocks of the 1/4-beat grid,
    also split where a new section starts (first notes)."""
    out = []
    lo = 0
    for i in range(1, len(notes) + 1):
        if i == len(notes) or objs[i].first or notes[i].tick // PLAN_TICKS != notes[lo].tick // PLAN_TICKS:
            out.append((lo, i))
            lo = i
    return out


_NOTE_FIELDS = ("pos", "curve", "curve_type", "end_pos")
_OBJ_FIELDS = ("x", "y", "ex", "ey", "head_dir", "tail_dir", "body")


def _snapshot(n, ob) -> tuple:
    return tuple(getattr(n, f) for f in _NOTE_FIELDS), tuple(getattr(ob, f) for f in _OBJ_FIELDS)


def _restore(n, ob, snap) -> None:
    for f, v in zip(_NOTE_FIELDS, snap[0]):
        setattr(n, f, v)
    for f, v in zip(_OBJ_FIELDS, snap[1]):
        setattr(ob, f, v)


class _Ctx:
    """What every note of one placement run shares."""

    def __init__(self, notes, objs, st, rng, spacing_scale, model, bpm):
        self.notes, self.objs, self.st, self.rng, self.model = notes, objs, st, rng, model
        self.spacing_scale = spacing_scale
        self.radius = 54.4 - 4.48 * st.cs
        self.px_per_beat = 100.0 * st.slider_multiplier
        self.cond = np.array([st.stars, st.cs, bpm, st.slider_multiplier], np.float32)
        self.near_ms = STREAM_OVERLAP_BEATS * 60000.0 / bpm
        self.stream_scale = float(np.interp(bpm, STREAM_SCALE_BPM, STREAM_SCALE))
        calm = calm_weight(st.stars)
        self.calm_scale = 1.0 + (CALM_SCALE - 1.0) * calm
        self.calm_sharp = CALM_SHARP * calm


def _logp(logits: torch.Tensor, b: int) -> float:
    return float(torch.log_softmax(logits, -1)[b])


def _place_note(ctx: _Ctx, i: int, w: Walk, state, recent: list, stats: dict,
                trace: Optional[list]) -> tuple[Walk, object, dict]:
    """Places note i (sets its pos / curve / end_pos and the Obj's placed
    fields), appends to `recent`, counts into `stats`. Returns the new walk,
    the model's new state and the note's score: log-probability of the
    model's own draws (lp), redraws and whether v1's rules placed it."""
    from .generate import (PLAY_H, PLAY_W, _choose, _fit_slider, _gap_factor, _inside, _path_points,
                           _slider_path, _slider_style)

    notes, objs, st, rng, model = ctx.notes, ctx.objs, ctx.st, ctx.rng, ctx.model
    spacing_scale, radius, px_per_beat = ctx.spacing_scale, ctx.radius, ctx.px_per_beat
    n, ob = notes[i], objs[i]
    if ob.first:
        w = Walk(x=w.x, y=w.y, heading=w.heading)
    x = torch.from_numpy(np.concatenate([features(ob, w, ctx.cond), ctx.audio_in[i]]))[None, None]
    out, state = model(x, state)
    lg = {k: v[0, 0] for k, v in out.items() if k != "hidden"}
    turn_cache: dict = {}

    def turn_lg(b: int) -> torch.Tensor:   # v1.4.3: the turn knows the distance
        if b not in turn_cache:
            t = lg["turn"] if "turn" in lg else model.turn_logits(out["hidden"], torch.tensor([[b]]))[0, 0]
            if ctx.calm_sharp > 0:
                t = t - ctx.calm_sharp * _SHARP_BINS.to(t.dtype)
            turn_cache[b] = t
        return turn_cache[b]
    length = n.slider_beats * px_per_beat
    placed = None
    # stack or not is decided once; retries only redraw real moves, so
    # rejections (walls, overlaps) can't push the map into stacking
    # (at the model's own odds: temperature would push the yes/no choice
    # towards whichever is likelier, e.g. 76% stacked 1/4 notes in Fatal)
    p_stack = float(torch.softmax(lg["dist"], -1)[0])
    if in_run(objs, i):
        cap = stream_stack_max(st.stars)
        p_stack = min(max(p_stack, STREAM_STACK_FLOOR * cap), cap)
    stack = i > 0 and not ob.first and rng.random() < p_stack
    far = lg["dist"].clone()
    far[0] = -1e9
    prev = None
    mid_stream = not stack and not w.last_stack and w.last_dist >= STACK_PX and in_stream_move(objs, i)
    if SAME_PULL > 0 and not stack and not w.last_stack and w.last_dist >= STACK_PX \
            and same_rhythm(objs, i):
        prev = w.last_dist
        far = _pull(far, prev)
    elif mid_stream and STREAM_PULL > 0:
        k = STREAM_PULL_BY_KINDS.get((objs[i - 2].kind, objs[i - 1].kind, ob.kind), 0.0)
        if k > 0:
            prev = w.last_dist
            far = _pull(far, prev, STREAM_PULL * k)
    first_head = None
    # v1.4.5: every 1/4-beat move gets STREAM_SCALE, sliders included: the
    # stream pull copies distances across circle -> slider moves too, and
    # scaling only circle moves made those 1.4x longer than the stream
    quarter = i > 0 and not ob.first and ob.gap <= 0.26
    move_scale = spacing_scale * (ctx.stream_scale if quarter else 1.0) * ctx.calm_scale
    lp = 0.0
    for k in range(MAX_TRIES):
        # a drawn distance gets TURN_TRIES directions before it is redrawn:
        # redrawing at once would favour short moves (long ones hit walls)
        if k % TURN_TRIES == 0:
            if stack:
                d, db = 0.0, 0
            else:
                db = _sample(far, rng)
                d = (prev if prev is not None and db == dist_bin(prev)
                     else dist_from_bin(db, rng.random())) * move_scale
        if ob.first and i > 0:
            turn = rng.uniform(-math.pi, math.pi)
            tb = -1
        elif stack:
            turn, tb = 0.0, -1
        else:
            tb = _sample(turn_lg(db), rng)
            turn = angle_from_bin(tb, rng.random())
        move_dir = w.heading + turn
        if k == 0:
            first_draw = (d, turn)
        p = (w.x + d * math.cos(move_dir), w.y + d * math.sin(move_dir))
        if i == 0:
            p = (PLAY_W / 2 + rng.uniform(-80, 80), PLAY_H / 2 + rng.uniform(-60, 60))
        if not _inside(p):
            continue
        if not stack and any(n.time - t < OVERLAP_MS and math.dist(p, (rx, ry)) < OVERLAP_R * radius
                             and not (mid_stream and n.time - t <= ctx.near_ms)
                             for t, rx, ry in recent[:-1]):
            continue
        hb = -1
        if n.slider_beats:
            hb = _sample(lg["slider"], rng)
            head = move_dir + angle_from_bin(hb, rng.random())
            if first_head is None:
                first_head = wrap(head - move_dir)
            if "bend" in lg:
                shape, bend = slider_shape(
                    length, angle_from_bin(_sample(lg["bend"], rng, BEND_TEMPERATURE), rng.random()), rng)
            else:
                shape, bend = _slider_style(length, rng, True)
            if shape == "wave":   # its first tangent leans off the chord: aim the tangent
                head -= math.atan2(0.22 * bend, 1 / 3)
            fit = None
            for nudge in HEAD_NUDGES:
                for b in (bend, -bend, 0.0):
                    ct, pts, end, out_h = _slider_path(p, head + nudge, length, b, shape)
                    if all(_inside(q) for q in _path_points(p, ct, pts)):
                        fit = (ct, pts, end, out_h)
                        break
                if fit is not None:
                    break
            if fit is None:
                continue
            placed = (p, move_dir, d, fit)
        else:
            placed = (p, move_dir, d, None)
        break
    if i > 0 and not ob.first:
        lp = _logp(lg["dist"], 0 if stack else db)
        if placed is not None:
            if tb >= 0:
                lp += _logp(turn_lg(db), tb)
            if hb >= 0:
                lp += _logp(lg["slider"], hb)
    fell_back = placed is None
    if placed is None:   # v1's rules
        stats["fallback"] += 1
        gap = max(ob.gap, 0.25) if not ob.first else 1.0
        dist = max(st.spacing * spacing_scale * _gap_factor(gap), 1.1 * radius)
        p = _choose((w.x, w.y), w.heading, dist, n, recent, radius, px_per_beat, rng)
        d = math.dist(p, (w.x, w.y))
        move_dir = math.atan2(p[1] - w.y, p[0] - w.x) if d >= STACK_PX else w.heading
        move_scale = spacing_scale   # v1's distance: no stream factor to undo
        fit = None
        if n.slider_beats:
            shape, bend = _slider_style(length, rng, True)
            fit = _fit_slider(p, move_dir, length, bend, shape)
        placed = (p, move_dir, d, fit)
        lp -= FALLBACK_LP
    else:
        stats["model"] += 1
    if trace is not None and i > 0 and not ob.first:
        trace.append({"gap": ob.gap, "kind": ob.kind, "prev_slider": w.last_kind == SLIDER, "stack": stack, "first_d": first_draw[0],
                      "first_turn": first_draw[1], "d": placed[2],
                      "turn": wrap(placed[1] - w.heading), "tries": k + 1, "mid_stream": mid_stream, "prev_d": w.last_dist * spacing_scale,
                      "first_head": first_head})
    p, move_dir, d, fit = placed
    n.pos = p
    ob.x, ob.y = p
    if fit is not None:
        n.curve_type, n.curve, end, out_h = fit
        path = _path_points(p, n.curve_type, n.curve)
        ob.head_dir = math.atan2(path[1][1] - p[1], path[1][0] - p[0])
        ob.body = math.dist(p, end)
        if n.slides == 2:
            n.end_pos, ob.tail_dir = p, wrap(ob.head_dir + math.pi)
        else:
            n.end_pos, ob.tail_dir = end, out_h
    else:
        n.end_pos = p
    ob.ex, ob.ey = n.end_pos
    recent.append((n.time, *n.pos))
    if n.end_pos != n.pos:
        recent.append((n.time, *n.end_pos))
    # the model sees its own (unscaled) distances
    advance(ob, w, move_dir, d / move_scale if d >= STACK_PX else d)
    return w, state, {"lp": lp, "redraws": k if not fell_back else MAX_TRIES, "fallback": fell_back}
