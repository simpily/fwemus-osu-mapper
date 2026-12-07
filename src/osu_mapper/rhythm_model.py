"""v1.2 rhythm model (roadmap step 9): for every 1/12-beat tick, the chance a
mapper puts an object there, given the music and the target difficulty.

    frames (163 ch, ~10 ms) --conv--> frame embeddings (64 ch)
        --pick each tick's 17 frames (-50..+110 ms)--> tick vectors
        + position in beat / bar + difficulty (stars, BPM, CS, AR, OD, HP, SM)
        --transformer over 384 ticks (32 beats)--> per-tick heads:
            start      object starts here (logit)
            kind       circle / slider / spinner (logits, where an object starts)
            end        a slider or spinner ends here (logit)
            new_combo  (logit, where an object starts)

The convolution runs once per frame and the tick lookup happens on its small
output, which is much cheaper than expanding every tick's window of raw
features first (step 8 notes).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dataset import WINDOW
from .features import CH_MIX_MEL, CH_MIX_ONSET, CH_RMS, CH_VOC_MEL, CH_VOC_ONSET, CHANNELS, DB_FLOOR
from .dataset import OFFSETS_MS


@dataclass
class RhythmConfig:
    frame_dim: int = 64
    d_model: int = 192
    layers: int = 4
    heads: int = 4
    ff: int = 512
    dropout: float = 0.1
    use_vocals: bool = True     # ablation: hide the vocal channels
    onset_only: bool = False    # ablation: only the onset (and loudness) channels
    use_cond: bool = True       # ablation: no star/BPM/CS... conditioning
    # v1.5 option C: the conditions also scale and shift the tick vectors
    # before the transformer and after each of its layers (FiLM), as the
    # placement model does since v1.4.1, instead of only being added once
    film: bool = False
    window: int = WINDOW
    offsets: int = len(OFFSETS_MS)

    def to_dict(self) -> dict:
        return asdict(self)


def channel_mask(cfg: RhythmConfig) -> torch.Tensor:
    keep = torch.ones(CHANNELS, dtype=torch.bool)
    if cfg.onset_only:
        keep[:] = False
        keep[CH_MIX_ONSET] = keep[CH_VOC_ONSET] = keep[CH_RMS] = True
    if not cfg.use_vocals:
        keep[CH_VOC_MEL] = False
        keep[CH_VOC_ONSET] = False
    return keep


class ResBlock(nn.Module):
    def __init__(self, ch: int, dilation: int):
        super().__init__()
        self.norm = nn.GroupNorm(8, ch)
        self.conv = nn.Conv1d(ch, ch, 3, padding=dilation, dilation=dilation)

    def forward(self, x):
        return x + self.conv(F.gelu(self.norm(x)))


class RhythmModel(nn.Module):
    def __init__(self, cfg: RhythmConfig = RhythmConfig()):
        super().__init__()
        self.cfg = cfg
        db = torch.zeros(CHANNELS, dtype=torch.bool)
        db[CH_MIX_MEL] = db[CH_VOC_MEL] = True
        db[CH_RMS] = True
        self.register_buffer("db_channels", db, persistent=False)
        self.register_buffer("keep", channel_mask(cfg), persistent=False)
        fd, d = cfg.frame_dim, cfg.d_model
        self.frame_in = nn.Conv1d(CHANNELS, fd, 3, padding=1)
        self.frame_blocks = nn.Sequential(*[ResBlock(fd, dl) for dl in (1, 2, 4, 1)])
        self.tick_in = nn.Linear(fd * cfg.offsets, d)
        self.sub_emb = nn.Embedding(12, d)
        self.bar_emb = nn.Embedding(8, d)
        self.pos_emb = nn.Parameter(torch.zeros(cfg.window, d))
        nn.init.normal_(self.pos_emb, std=0.02)
        self.cond = nn.Sequential(nn.Linear(7, d), nn.GELU(), nn.Linear(d, d))
        if cfg.film:
            # (1 + gamma, beta) for the input and each layer's output; starts
            # at the identity, so training begins where the additive model does
            self.film = nn.Sequential(nn.Linear(7, d), nn.GELU(), nn.Linear(d, 2 * d * (cfg.layers + 1)))
            nn.init.zeros_(self.film[-1].weight)
            nn.init.zeros_(self.film[-1].bias)
        layer = nn.TransformerEncoderLayer(d, cfg.heads, cfg.ff, cfg.dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False) \
            if cfg.layers else None
        self.norm = nn.LayerNorm(d)
        self.head_start = nn.Linear(d, 1)
        self.head_kind = nn.Linear(d, 3)
        self.head_end = nn.Linear(d, 1)
        self.head_nc = nn.Linear(d, 1)

    def frames_in(self, frames: torch.Tensor) -> torch.Tensor:
        x = frames.float()
        x = torch.where(self.db_channels[None, :, None], (x - DB_FLOOR) / -DB_FLOOR, x)
        return x * self.keep[None, :, None].to(x.dtype)

    def forward(self, b: dict) -> dict:
        x = self.frames_in(b["frames"])
        h = self.frame_blocks(self.frame_in(x))                       # (B, fd, F)
        B, fd, _ = h.shape
        idx = b["frame_idx"]                                         # (B, W, K)
        W, K = idx.shape[1:]
        t = torch.gather(h, 2, idx.reshape(B, 1, W * K).expand(B, fd, W * K))
        t = t.reshape(B, fd, W, K) * b["audio_mask"][:, None].to(t.dtype)
        t = t.permute(0, 2, 1, 3).reshape(B, W, fd * K)
        z = self.tick_in(t)
        z = z + self.sub_emb(b["sub"]) + self.bar_emb(b["beat_in_bar"].clamp(0, 7))
        z = z + self.pos_emb[None, :W]
        cond = b["cond"] if self.cfg.use_cond else torch.zeros_like(b["cond"])
        z = z + self.cond(cond)[:, None]
        if self.cfg.film:
            d = self.cfg.d_model
            f = self.film(cond)[:, None]                              # (B, 1, 2d(L+1))

            def mod(z, k):
                return z * (1 + f[..., 2 * k * d:(2 * k + 1) * d]) + f[..., (2 * k + 1) * d:(2 * k + 2) * d]
            z = mod(z, 0)
            for k, layer in enumerate(self.encoder.layers if self.encoder is not None else [], 1):
                z = mod(layer(z, src_key_padding_mask=~b["valid"]), k)
        elif self.encoder is not None:
            z = self.encoder(z, src_key_padding_mask=~b["valid"])
        z = self.norm(z)
        return {"start": self.head_start(z).squeeze(-1), "kind": self.head_kind(z),
                "end": self.head_end(z).squeeze(-1), "new_combo": self.head_nc(z).squeeze(-1)}


def rhythm_loss(out: dict, b: dict, pos_weight: float = 4.0) -> tuple[torch.Tensor, dict]:
    valid = b["valid"].float()
    n = valid.sum().clamp(min=1)
    is_start = (b["start"] > 0).float()
    pw = torch.tensor(pos_weight, device=valid.device)
    l_start = (F.binary_cross_entropy_with_logits(out["start"], is_start, pos_weight=pw,
                                                  reduction="none") * valid).sum() / n
    l_end = (F.binary_cross_entropy_with_logits(out["end"], b["end"].float(), pos_weight=pw,
                                                reduction="none") * valid).sum() / n
    on = is_start * valid
    m = on.sum().clamp(min=1)
    kind_target = (b["start"] - 1).clamp(min=0)
    l_kind = (F.cross_entropy(out["kind"].transpose(1, 2), kind_target, reduction="none") * on).sum() / m
    l_nc = (F.binary_cross_entropy_with_logits(out["new_combo"], b["new_combo"].float(),
                                               reduction="none") * on).sum() / m
    total = l_start + 0.5 * l_kind + 0.5 * l_end + 0.3 * l_nc
    return total, {"start": l_start.item(), "kind": l_kind.item(), "end": l_end.item(),
                   "new_combo": l_nc.item()}


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
