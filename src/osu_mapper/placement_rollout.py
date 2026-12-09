"""Training data from the model's own placements (v1.4.4).

The placement model learned only from human maps, where every earlier note
sits where a human put it. In generation the earlier notes are its own, so
small differences add up and it drifts: with human context its stream turns
match ranked maps bin for bin, in generation 35% of them are 45-120 degrees
against 11%.

`encode_rollout` replays a ranked map with a mixed walk: at each object the
model's own sampled move is taken with probability `p_model`, otherwise the
human's move (its distance and turn, from wherever the walk now is). The
inputs are computed from that walk, and the target is always the human's
move. The model so learns what the human did next from positions like its
own, not only from perfect human context.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import torch

from .placement import (N_BASE, N_FEATURES, PLAY_H, PLAY_W, SLIDER, STACK_PX, Obj, Walk, advance,
                        angle_from_bin, dist_from_bin, encode_map, features, move_targets, wrap)

TEMPERATURE = 0.85


def _reflect(v: float, size: float) -> float:
    if v < 0:
        v = -v
    if v > size:
        v = 2 * size - v
    return min(max(v, 0.0), size)


def _sample(logits: torch.Tensor, rng: np.random.Generator, temperature: float = TEMPERATURE) -> int:
    p = torch.softmax(logits / temperature, -1).double().numpy()
    return int(rng.choice(len(p), p=p / p.sum()))


@torch.no_grad()
def encode_rollout(objs: list[Obj], cond: np.ndarray, model, rng: np.random.Generator,
                   p_model: float = 0.5):
    """(X, Y) like encode_map, X from a walk that takes the model's own move
    with probability p_model, Y the human's moves."""
    _, Y = encode_map(objs, cond)
    # the human's own walk: move direction, distance and turn of each object
    hw, human = Walk(), []
    for ob in objs:
        if ob.first:
            hw = Walk(x=hw.x, y=hw.y, heading=hw.heading)
        heading = hw.heading
        *_, move_dir, d, _ = move_targets(ob, hw)
        human.append((move_dir, d, 0.0 if d < STACK_PX or ob.first else wrap(move_dir - heading)))
        advance(ob, hw, move_dir, d)

    X = np.zeros((len(objs), N_FEATURES), np.float32)   # audio columns 0 (v1.4.4 rollouts)
    w, state = Walk(), None
    for i, ob in enumerate(objs):
        if ob.first:
            w = Walk(x=w.x, y=w.y, heading=w.heading)
        X[i, :N_BASE] = features(ob, w, cond)
        out, state = model(torch.from_numpy(X[i])[None, None], state)
        h_dir, h_d, h_turn = human[i]
        if i == 0 or ob.first:          # a new section: start where the human did
            p, move_dir, d = (ob.x, ob.y), h_dir, h_d
            if i > 0:
                d = math.dist(p, (w.x, w.y))
                move_dir = math.atan2(p[1] - w.y, p[0] - w.x) if d >= STACK_PX else w.heading
        else:
            if rng.random() < p_model:
                dist = out["dist"][0, 0]
                if rng.random() < float(torch.softmax(dist, -1)[0]):
                    d, turn, db = 0.0, 0.0, 0
                else:
                    far = dist.clone(); far[0] = -1e9
                    db = _sample(far, rng)
                    d = dist_from_bin(db, rng.random())
                    t = out["turn"][0, 0] if "turn" in out else \
                        model.turn_logits(out["hidden"], torch.tensor([[db]]))[0, 0]
                    turn = angle_from_bin(_sample(t, rng), rng.random())
            else:
                d, turn = h_d, h_turn
            move_dir = w.heading + turn
            p = (_reflect(w.x + d * math.cos(move_dir), PLAY_W),
                 _reflect(w.y + d * math.sin(move_dir), PLAY_H))
            d = math.dist(p, (w.x, w.y))
            move_dir = math.atan2(p[1] - w.y, p[0] - w.x) if d >= STACK_PX else w.heading
        # the slider keeps its human shape, turned with the move
        rot = move_dir - h_dir
        c, s = math.cos(rot), math.sin(rot)
        bx, by = ob.ex - ob.x, ob.ey - ob.y
        ex = min(max(p[0] + c * bx - s * by, 0.0), PLAY_W)
        ey = min(max(p[1] + s * bx + c * by, 0.0), PLAY_H)
        moved = replace(ob, x=p[0], y=p[1], ex=ex, ey=ey,
                        head_dir=wrap(ob.head_dir + rot), tail_dir=wrap(ob.tail_dir + rot))
        advance(moved, w, move_dir, d)
    return X, Y
