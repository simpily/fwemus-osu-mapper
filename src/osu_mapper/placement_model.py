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
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .placement import N_ANGLE, N_BASE, N_DIST


@dataclass
class PlacementConfig:
    hidden: int = 256
    layers: int = 2
    dropout: float = 0.1
    # v1.4.1 option 2: the conditions (stars, CS, BPM, SV) also set the GRU's
    # start state and scale/shift its input and output (FiLM), instead of
    # being 4 of 26 inputs
    film: bool = False
    # v1.4.3: the turn head also sees the move's distance bin (drawn first
    # at generation, the human's in training), and a fourth head predicts a
    # slider's bend (end tangent - head tangent)
    turn_on_dist: bool = False
    bend: bool = False
    # v1.6-beta: "transformer" looks back over the last `window` objects
    # (causal self-attention, rotary positions) instead of one GRU state
    arch: str = "gru"
    heads: int = 4
    window: int = 512
    # v1.6: how many audio inputs (placement.audio_inputs) follow the base
    # features; 0 for the models before v1.6, which see only the first N_BASE
    n_audio: int = 0

    @property
    def n_in(self) -> int:
        return N_BASE + self.n_audio

    def to_dict(self) -> dict:
        return asdict(self)


def build_model(cfg: PlacementConfig) -> nn.Module:
    return PlacementTransformer(cfg) if cfg.arch == "transformer" else PlacementModel(cfg)


class PlacementModel(nn.Module):
    def __init__(self, cfg: PlacementConfig = PlacementConfig()):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden
        self.inp = nn.Sequential(nn.Linear(cfg.n_in, h), nn.GELU(), nn.Linear(h, h))
        self.gru = nn.GRU(h, h, num_layers=cfg.layers, batch_first=True,
                          dropout=cfg.dropout if cfg.layers > 1 else 0.0)
        self.out = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h), nn.GELU(), nn.Dropout(cfg.dropout))
        self.head_dist = nn.Linear(h, N_DIST)
        if cfg.turn_on_dist:
            self.dist_emb = nn.Embedding(N_DIST, 32)
            self.head_turn = nn.Sequential(nn.Linear(h + 32, h), nn.GELU(), nn.Linear(h, N_ANGLE))
        else:
            self.head_turn = nn.Linear(h, N_ANGLE)
        self.head_slider = nn.Linear(h, N_ANGLE)
        if cfg.bend:
            self.head_bend = nn.Linear(h, N_ANGLE)
        if cfg.film:
            self.cond = nn.Sequential(nn.Linear(4, h), nn.GELU(), nn.Linear(h, 4 * h + cfg.layers * h))
            nn.init.zeros_(self.cond[-1].weight)
            nn.init.zeros_(self.cond[-1].bias)

    def turn_logits(self, y: torch.Tensor, dist_bin: torch.Tensor) -> torch.Tensor:
        """Turn logits from the hidden output y (B, T, h) and the move's
        distance bin (B, T) (only used when cfg.turn_on_dist)."""
        if not self.cfg.turn_on_dist:
            return self.head_turn(y)
        return self.head_turn(torch.cat([y, self.dist_emb(dist_bin.clamp(min=0))], -1))

    def forward(self, x: torch.Tensor, state=None, dist_bin: Optional[torch.Tensor] = None):
        """x (B, T, >= cfg.n_in features) -> dict of logits (B, T, bins), new GRU state.
        With cfg.turn_on_dist the turn needs the distance bin: pass it
        (training), or leave it out and call turn_logits(out["hidden"], bin)
        once a distance is drawn (generation)."""
        x = x[..., :self.cfg.n_in]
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
        out = {"dist": self.head_dist(y), "slider": self.head_slider(y), "hidden": y}
        if not self.cfg.turn_on_dist or dist_bin is not None:
            out["turn"] = self.turn_logits(y, dist_bin)
        if self.cfg.bend:
            out["bend"] = self.head_bend(y)
        return out, state


_ROPE_CACHE: dict = {}


def _rope(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Rotary position embedding: x (B, H, T, D), pos (T,) absolute positions.
    Attention scores then depend only on the distance between objects."""
    d = x.shape[-1] // 2
    key = (d, x.device, x.dtype)
    need = int(pos[-1]) + 1
    table = _ROPE_CACHE.get(key)
    if table is None or table[0].shape[0] < need:   # cos / sin per position, grown in blocks
        n = max(need, 4096, 2 * (0 if table is None else table[0].shape[0]))
        freq = 1.0 / (10000.0 ** (torch.arange(d, device=x.device, dtype=torch.float32) / d))
        ang = torch.arange(n, device=x.device, dtype=torch.float32)[:, None] * freq[None]
        table = (ang.cos().to(x.dtype), ang.sin().to(x.dtype))
        _ROPE_CACHE[key] = table
    cos, sin = table[0][pos], table[1][pos]
    a, b = x[..., :d], x[..., d:]
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)


class _Block(nn.Module):
    def __init__(self, h: int, heads: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(h), nn.LayerNorm(h)
        self.qkv = nn.Linear(h, 3 * h)
        self.proj = nn.Linear(h, h)
        self.mlp = nn.Sequential(nn.Linear(h, 4 * h), nn.GELU(), nn.Linear(4 * h, h))
        self.drop = nn.Dropout(dropout)
        self.p = dropout

    def forward(self, z: torch.Tensor, pos: torch.Tensor, cache, window: int):
        B, T, h = z.shape
        q, k, v = self.qkv(self.ln1(z)).reshape(B, T, 3, self.heads, h // self.heads).permute(2, 0, 3, 1, 4)
        q, k = _rope(q, pos), _rope(k, pos)
        if cache is not None:          # generation: one new object at a time
            k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
            k, v = k[:, :, -window:], v[:, :, -window:]
            a = F.scaled_dot_product_attention(q, k, v)
        else:
            mask = None
            if T > window:
                i = torch.arange(T, device=z.device)
                mask = (i[None, :] <= i[:, None]) & (i[:, None] - i[None, :] < window)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None,
                                               dropout_p=self.p if self.training else 0.0)
        z = z + self.drop(self.proj(a.transpose(1, 2).reshape(B, T, h)))
        z = z + self.drop(self.mlp(self.ln2(z)))
        return z, (k, v)


class PlacementTransformer(nn.Module):
    """v1.6-beta: same inputs, heads and call as PlacementModel, but each
    object attends to every earlier object in the last cfg.window (the GRU
    squeezes the past into one state). The conditions (stars, CS, BPM, SV)
    scale and shift the input and output (FiLM), as in the GRU.

    state: None at the start, then {"pos": next position, "kv": per-layer
    (keys, values)}; a new dict every call, so a state can be reused
    (phrase planning rolls several candidates out from one state)."""

    def __init__(self, cfg: PlacementConfig):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden
        self.inp = nn.Sequential(nn.Linear(cfg.n_in, h), nn.GELU(), nn.Linear(h, h))
        self.blocks = nn.ModuleList(_Block(h, cfg.heads, cfg.dropout) for _ in range(cfg.layers))
        self.out = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h), nn.GELU(), nn.Dropout(cfg.dropout))
        self.head_dist = nn.Linear(h, N_DIST)
        self.dist_emb = nn.Embedding(N_DIST, 32)
        self.head_turn = nn.Sequential(nn.Linear(h + 32, h), nn.GELU(), nn.Linear(h, N_ANGLE))
        self.head_slider = nn.Linear(h, N_ANGLE)
        self.head_bend = nn.Linear(h, N_ANGLE)
        self.cond = nn.Sequential(nn.Linear(4, h), nn.GELU(), nn.Linear(h, 4 * h))
        nn.init.zeros_(self.cond[-1].weight)
        nn.init.zeros_(self.cond[-1].bias)

    def turn_logits(self, y: torch.Tensor, dist_bin: torch.Tensor) -> torch.Tensor:
        return self.head_turn(torch.cat([y, self.dist_emb(dist_bin.clamp(min=0))], -1))

    def forward(self, x: torch.Tensor, state=None, dist_bin: Optional[torch.Tensor] = None):
        h = self.cfg.hidden
        x = x[..., :self.cfg.n_in]
        c = self.cond(x[..., 13:17])
        g1, b1, g2, b2 = (c[..., k * h:(k + 1) * h] for k in range(4))
        z = self.inp(x) * (1 + g1) + b1
        start = 0 if state is None else state["pos"]
        pos = torch.arange(start, start + x.shape[1], device=x.device)
        kv = []
        for i, blk in enumerate(self.blocks):
            z, cache = blk(z, pos, None if state is None else state["kv"][i], self.cfg.window)
            kv.append(cache if state is not None or x.shape[1] <= self.cfg.window
                      else (cache[0][:, :, -self.cfg.window:], cache[1][:, :, -self.cfg.window:]))
        y = self.out(z) * (1 + g2) + b2
        out = {"dist": self.head_dist(y), "slider": self.head_slider(y), "hidden": y, "bend": self.head_bend(y)}
        if dist_bin is not None:
            out["turn"] = self.turn_logits(y, dist_bin)
        return out, {"pos": start + x.shape[1], "kv": kv}


def placement_loss(out: dict, y: torch.Tensor, mask: torch.Tensor, smoothing: float = 0.05):
    """y (B, T, 3 or 4): dist / turn / slider / bend bins, -1 where they
    don't apply. Heads the model doesn't have are skipped."""
    parts = {}
    for k, name in enumerate(("dist", "turn", "slider", "bend")):
        if name not in out or k >= y.shape[-1]:
            continue
        t = y[..., k].masked_fill(~mask, -1)
        parts[name] = F.cross_entropy(out[name].transpose(1, 2), t, ignore_index=-1,
                                      label_smoothing=smoothing)
    weight = {"dist": 1.0, "turn": 1.0, "slider": 0.5, "bend": 0.5}
    loss = sum(weight[k] * v for k, v in parts.items())
    return loss, {k: float(v.detach()) for k, v in parts.items()}


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
