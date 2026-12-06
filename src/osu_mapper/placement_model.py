"""Placement model (roadmap step 11, v1.4): a GRU over a map's objects in
order. At each object it reads that object's rhythm and the walk so far
(placement.features) and gives three distributions:
    dist    distance of the move from the previous object's end (42 bins: stack, 8-640 px)
    turn    turn of that move from the cursor's heading (36 bins of 10 degrees)
    slider  direction a slider leaves its head, relative to the move (36 bins)
Generation samples them one object at a time, feeding back what was placed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .placement import N_ANGLE, N_DIST, N_FEATURES


@dataclass
class PlacementConfig:
    hidden: int = 256
    layers: int = 2
    dropout: float = 0.1
    # v1.4.1 option 2: the conditions (stars, CS, BPM, SV) also set the GRU's
    # start state and scale/shift its input and output (FiLM), instead of
    # being 4 of 26 inputs
    film: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


class PlacementModel(nn.Module):
    def __init__(self, cfg: PlacementConfig = PlacementConfig()):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden
        self.inp = nn.Sequential(nn.Linear(N_FEATURES, h), nn.GELU(), nn.Linear(h, h))
        self.gru = nn.GRU(h, h, num_layers=cfg.layers, batch_first=True,
                          dropout=cfg.dropout if cfg.layers > 1 else 0.0)
        self.out = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h), nn.GELU(), nn.Dropout(cfg.dropout))
        self.head_dist = nn.Linear(h, N_DIST)
        self.head_turn = nn.Linear(h, N_ANGLE)
        self.head_slider = nn.Linear(h, N_ANGLE)
        if cfg.film:
            self.cond = nn.Sequential(nn.Linear(4, h), nn.GELU(), nn.Linear(h, 4 * h + cfg.layers * h))
            nn.init.zeros_(self.cond[-1].weight)
            nn.init.zeros_(self.cond[-1].bias)

    def forward(self, x: torch.Tensor, state=None):
        """x (B, T, N_FEATURES) -> dict of logits (B, T, bins), new GRU state."""
        z = self.inp(x)
        if self.cfg.film:
            h, L = self.cfg.hidden, self.cfg.layers
            c = self.cond(x[..., 13:17])
            g1, b1, g2, b2 = (c[..., k * h:(k + 1) * h] for k in range(4))
            z = z * (1 + g1) + b1
            if state is None:   # start state from the first step's conditions
                state = torch.tanh(c[:, 0, 4 * h:]).reshape(x.shape[0], L, h).transpose(0, 1).contiguous()
        y, state = self.gru(z, state)
        y = self.out(y)
        if self.cfg.film:
            y = y * (1 + g2) + b2
        return {"dist": self.head_dist(y), "turn": self.head_turn(y),
                "slider": self.head_slider(y)}, state


def placement_loss(out: dict, y: torch.Tensor, mask: torch.Tensor, smoothing: float = 0.05):
    """y (B, T, 3): dist / turn / slider bins, -1 where they don't apply."""
    parts = {}
    for k, name in enumerate(("dist", "turn", "slider")):
        t = y[..., k].masked_fill(~mask, -1)
        parts[name] = F.cross_entropy(out[name].transpose(1, 2), t, ignore_index=-1,
                                      label_smoothing=smoothing)
    loss = parts["dist"] + parts["turn"] + 0.5 * parts["slider"]
    return loss, {k: float(v.detach()) for k, v in parts.items()}


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
