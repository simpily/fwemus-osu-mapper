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
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from .placement import (BANDS, CIRCLE, DIST_EDGES, SLIDER, STACK_PX, Obj, Walk, advance, angle_from_bin,
                        dist_bin, dist_from_bin, features, wrap)
from .placement_model import PlacementConfig, PlacementModel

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
# a move is redrawn if it lands within OVERLAP_R circle radii of a note
# from the last OVERLAP_MS (not the one just before it)
OVERLAP_MS = 2000
OVERLAP_R = 1.6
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


def load_placement_model(name: str = "main"):
    if (MODELS / name / "b0" / "best.pt").exists():
        return BandedPlacement([load_placement_model(f"{name}/b{k}") for k in range(len(BANDS))])
    path = MODELS / name / "best.pt"
    if not path.exists():
        raise FileNotFoundError(f"no placement model at {path}: run scripts/build_placement.py "
                                f"and scripts/train_placement.py --name {name}")
    state = torch.load(path, map_location="cpu")
    model = PlacementModel(PlacementConfig(**state["config"]))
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


def _pull(logits: torch.Tensor, prev: float) -> torch.Tensor:
    """Distance logits leaning towards `prev` px (see SAME_PULL)."""
    with np.errstate(divide="ignore"):
        k = np.exp(-0.5 * (np.log(np.maximum(_CENTRES, 1e-6) / prev) / SAME_WIDTH) ** 2)
    k[0] = 0.0
    return logits + TEMPERATURE * torch.from_numpy(np.log1p(SAME_PULL * k)).to(logits.dtype)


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
                     model: PlacementModel, bpm: float, trace: Optional[list] = None) -> dict:
    """Sets pos / curve / end_pos of every note. Returns counts of how notes
    were placed (model, fallback)."""
    from .generate import (PLAY_H, PLAY_W, _choose, _fit_slider, _gap_factor, _inside,
                           _path_points, _slider_path, _slider_style)

    if hasattr(model, "for_stars"):
        model = model.for_stars(st.stars)
    radius = 54.4 - 4.48 * st.cs
    px_per_beat = 100.0 * st.slider_multiplier
    cond = np.array([st.stars, st.cs, bpm, st.slider_multiplier], np.float32)
    objs = note_objects(notes)
    w = Walk()
    state = None
    recent: list[tuple[float, float, float]] = []
    stats = {"model": 0, "fallback": 0}
    for i, (n, ob) in enumerate(zip(notes, objs)):
        if ob.first:
            w = Walk(x=w.x, y=w.y, heading=w.heading)
        x = torch.from_numpy(features(ob, w, cond))[None, None]
        out, state = model(x, state)
        lg = {k: v[0, 0] for k, v in out.items() if k != "hidden"}
        turn_cache: dict = {}

        def turn_lg(b: int) -> torch.Tensor:   # v1.4.3: the turn knows the distance
            if "turn" in lg:
                return lg["turn"]
            if b not in turn_cache:
                turn_cache[b] = model.turn_logits(out["hidden"], torch.tensor([[b]]))[0, 0]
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
        if SAME_PULL > 0 and not stack and not w.last_stack and w.last_dist >= STACK_PX \
                and same_rhythm(objs, i):
            prev = w.last_dist
            far = _pull(far, prev)
        first_head = None
        for k in range(MAX_TRIES):
            # a drawn distance gets TURN_TRIES directions before it is redrawn:
            # redrawing at once would favour short moves (long ones hit walls)
            if k % TURN_TRIES == 0:
                if stack:
                    d, db = 0.0, 0
                else:
                    db = _sample(far, rng)
                    d = (prev if prev is not None and db == dist_bin(prev)
                         else dist_from_bin(db, rng.random())) * spacing_scale
            if ob.first and i > 0:
                turn = rng.uniform(-math.pi, math.pi)
            else:
                turn = 0.0 if stack else angle_from_bin(_sample(turn_lg(db), rng), rng.random())
            move_dir = w.heading + turn
            if k == 0:
                first_draw = (d, turn)
            p = (w.x + d * math.cos(move_dir), w.y + d * math.sin(move_dir))
            if i == 0:
                p = (PLAY_W / 2 + rng.uniform(-80, 80), PLAY_H / 2 + rng.uniform(-60, 60))
            if not _inside(p):
                continue
            if not stack and any(n.time - t < OVERLAP_MS and math.dist(p, (rx, ry)) < OVERLAP_R * radius
                                 for t, rx, ry in recent[:-1]):
                continue
            if n.slider_beats:
                head = move_dir + angle_from_bin(_sample(lg["slider"], rng), rng.random())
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
                for b in (bend, -bend, 0.0):
                    ct, pts, end, out_h = _slider_path(p, head, length, b, shape)
                    if all(_inside(q) for q in _path_points(p, ct, pts)):
                        fit = (ct, pts, end, out_h)
                        break
                if fit is None:
                    continue
                placed = (p, move_dir, d, fit)
            else:
                placed = (p, move_dir, d, None)
            break
        if placed is None:   # v1's rules
            stats["fallback"] += 1
            gap = max(ob.gap, 0.25) if not ob.first else 1.0
            dist = max(st.spacing * spacing_scale * _gap_factor(gap), 1.1 * radius)
            p = _choose((w.x, w.y), w.heading, dist, n, recent, radius, px_per_beat, rng)
            d = math.dist(p, (w.x, w.y))
            move_dir = math.atan2(p[1] - w.y, p[0] - w.x) if d >= STACK_PX else w.heading
            fit = None
            if n.slider_beats:
                shape, bend = _slider_style(length, rng, True)
                fit = _fit_slider(p, move_dir, length, bend, shape)
            placed = (p, move_dir, d, fit)
        else:
            stats["model"] += 1
        if trace is not None and i > 0 and not ob.first:
            trace.append({"gap": ob.gap, "kind": ob.kind, "prev_slider": w.last_kind == SLIDER, "stack": stack, "first_d": first_draw[0],
                          "first_turn": first_draw[1], "d": placed[2],
                          "turn": wrap(placed[1] - w.heading), "tries": k + 1,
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
        advance(ob, w, move_dir, d / spacing_scale if d >= STACK_PX else d)
    return stats
