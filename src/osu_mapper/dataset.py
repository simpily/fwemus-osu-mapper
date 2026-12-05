"""PyTorch dataset for the v1.2 rhythm model (roadmap steps 8-9).

Each item is a window of 32 beats (384 ticks at 1/12 beat) of one difficulty:

    frames     float16 (163, 4096)     the song's raw features (dB) for the frames
                                       this window touches, zero-padded
    frame_idx  int64   (384, 17)       for each tick, the frames from -50 to
                                       +110 ms around it, as indices into `frames`
                                       (the onset peaks ~50 ms after where ranked
                                       maps put the note, so the window leans late)
    audio_mask bool    (384, 17)       False where the frame is outside the song
    sub        int64   (384,)          position in the beat, 0-11
    beat_in_bar int64  (384,)
    start      int64   (384,)          0 none, 1 circle, 2 slider, 3 spinner
    end        int64   (384,)          slider/spinner ends
    new_combo  int64   (384,)
    valid      bool    (384,)          False on padding after the map's last tick
    cond       float32 (7,)            stars, BPM/200, CS/10, AR/10, OD/10, HP/10, slider multiplier/2

    ds = RhythmDataset("train")
    loader = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=True)
    for b in loader:
        audio = tick_audio(b["frames"].to(dev), b["frame_idx"].to(dev), b["audio_mask"].to(dev))
        # (batch, 163, 384, 17) float32, normalised

The per-tick windows overlap heavily, so the dataset sends each frame once
and tick_audio() expands them on the GPU. Features are memory-mapped, so a
batch loads in milliseconds without holding the 4 GB of features in memory.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .features import CH_MIX_MEL, CH_RMS, CH_VOC_MEL, CHANNELS, DB_FLOOR, frame_index
from .songs import FEATURES, PROCESSED

INDEX = PROCESSED / "v2_index.csv"
TICKS = PROCESSED / "ticks"
WINDOW = 384
OFFSETS_MS = np.arange(-50, 111, 10, dtype=np.float64)   # 17 frames
COND = ("stars", "bpm", "cs", "ar", "od", "hp", "slider_multiplier")
COND_SCALE = np.array([1.0, 200.0, 10.0, 10.0, 10.0, 10.0, 2.0], dtype=np.float32)
LABELS = ("sub", "beat_in_bar", "start", "end", "new_combo")
MAX_FRAMES = 4096   # 32 beats down to ~48 BPM; slower windows are cut short (masked)


def tick_audio(frames: torch.Tensor, frame_idx: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """(B, C, F) raw features + (B, W, K) indices -> (B, C, W, K) normalised:
    dB channels to about 0..1, frames outside the song zeroed."""
    B, C, _ = frames.shape
    W, K = frame_idx.shape[1:]
    x = torch.gather(frames.float(), 2, frame_idx.reshape(B, 1, W * K).expand(B, C, W * K))
    x = x.reshape(B, C, W, K)
    db = torch.zeros(C, dtype=torch.bool, device=x.device)
    db[CH_MIX_MEL] = True
    db[CH_VOC_MEL] = True
    db[CH_RMS] = True
    x = torch.where(db[None, :, None, None], (x - DB_FLOOR) / -DB_FLOOR, x)
    return x * mask[:, None].to(x.dtype)


class RhythmDataset(Dataset):
    def __init__(self, split: str, window: int = WINDOW, stride: Optional[int] = None,
                 jitter: Optional[bool] = None, offsets_ms: np.ndarray = OFFSETS_MS,
                 index: Optional[pd.DataFrame] = None, seed: int = 0):
        """split: train / val / test. Training windows overlap by half and are
        shifted by a random amount each epoch (jitter); val/test windows tile
        each map once."""
        df = pd.read_csv(INDEX) if index is None else index
        df = df[df.split == split].reset_index(drop=True)
        have = df.song_key.map(lambda k: (FEATURES / f"{k}.npy").exists())
        self.missing = int((~have).sum())
        self.df = df[have].reset_index(drop=True)
        self.window = window
        self.stride = stride or (window // 2 if split == "train" else window)
        self.jitter = (split == "train") if jitter is None else jitter
        self.offsets = np.asarray(offsets_ms, dtype=np.float64)
        self.rng = np.random.default_rng(seed)
        self._feat: dict[str, np.ndarray] = {}
        self.maps = []
        self.items: list[tuple[int, int]] = []
        for i, r in enumerate(self.df.itertuples()):
            with np.load(TICKS / f"{r.diff_key}.npz") as z:
                m = {k: z[k] for k in ("time_ms",) + LABELS}
            self.maps.append(m)
            n = len(m["time_ms"])
            for s in range(0, max(n - self.window // 4, 1), self.stride):
                self.items.append((i, s))
        self.cond = (self.df[list(COND)].to_numpy(np.float32) / COND_SCALE)

    def __len__(self) -> int:
        return len(self.items)

    def features(self, song_key: str) -> np.ndarray:
        f = self._feat.get(song_key)
        if f is None:
            f = np.load(FEATURES / f"{song_key}.npy", mmap_mode="r")
            self._feat[song_key] = f
        return f

    def __getitem__(self, k: int) -> dict:
        i, s = self.items[k]
        m = self.maps[i]
        n = len(m["time_ms"])
        if self.jitter and self.stride > 1:
            s = int(min(max(s + self.rng.integers(-self.stride // 2, self.stride // 2 + 1), 0),
                        max(n - self.window, 0)))
        return self.window_at(i, s)

    def window_at(self, i: int, s: int) -> dict:
        """The window of difficulty i starting at tick s (no jitter)."""
        out = window_item(self.maps[i], self.features(self.df.song_key[i]), self.cond[i], s,
                          self.window, self.offsets)
        out["diff"] = i
        out["first_tick"] = s
        return out


def window_item(m: dict, feats: np.ndarray, cond: np.ndarray, s: int, window: int = WINDOW,
                offsets: np.ndarray = OFFSETS_MS) -> dict:
    """One model input: ticks s..s+window of a tick map `m` (time_ms and the
    LABELS; labels may be all zero when generating), the song's raw features
    (CHANNELS, frames) and the scaled condition vector."""
    n = len(m["time_ms"])
    e = min(s + window, n)
    w = e - s
    idx, inside = frame_index(m["time_ms"][s:e], offsets, feats.shape[1])
    lo = int(idx.min())
    hi = min(int(idx.max()) + 1, lo + MAX_FRAMES)
    inside &= idx < hi
    frames = np.zeros((CHANNELS, MAX_FRAMES), np.float16)
    frames[:, :hi - lo] = feats[:, lo:hi]
    fidx = np.zeros((window, len(offsets)), np.int64)
    fidx[:w] = np.clip(idx - lo, 0, MAX_FRAMES - 1)
    mask = np.zeros((window, len(offsets)), bool)
    mask[:w] = inside
    out = {"frames": torch.from_numpy(frames), "frame_idx": torch.from_numpy(fidx),
           "audio_mask": torch.from_numpy(mask),
           "cond": torch.from_numpy(np.asarray(cond, dtype=np.float32))}
    for key in LABELS:
        v = np.zeros(window, np.int64)
        v[:w] = m[key][s:e]
        out[key] = torch.from_numpy(v)
    valid = np.zeros(window, bool)
    valid[:w] = True
    out["valid"] = torch.from_numpy(valid)
    return out


def collate(batch: list[dict]) -> dict:
    """Default collate, but `frames` cut to the longest span any item uses
    (windows usually cover ~1,100 of the 4,096 frames)."""
    out = torch.utils.data.default_collate(batch)
    used = int(out["frame_idx"].max()) + 1
    used = min(MAX_FRAMES, -(-used // 128) * 128)
    out["frames"] = out["frames"][:, :, :used].contiguous()
    return out


def worker_init(worker_id: int) -> None:
    """Different jitter per DataLoader worker."""
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(info.seed % 2**32)
