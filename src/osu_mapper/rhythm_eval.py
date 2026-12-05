"""Run the rhythm model over whole maps and score it (roadmap step 9).

predict_map: windows of 384 ticks every 192 ticks, each tick's probability a
blend of the windows that contain it (weighted towards the window's middle,
where the model sees context on both sides).

pick_starts: local maxima of the start probability, at least 2 ticks (1/6
beat) apart, either above a threshold or the N most likely (N = a density
target: the human map's object count when judging rhythm alone, as the
generator's star calibration would set it).

Scoring uses metrics.rhythm_f1 (+-20 ms against the human map's objects),
the same as the step 6 evaluation of v1.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import torch

from .dataset import WINDOW, RhythmDataset, collate
from .metrics import rhythm_f1


def predict_map(model, ds: RhythmDataset, i: int, device: str, batch_size: int = 16) -> dict:
    return predict_ticks(model, len(ds.maps[i]["time_ms"]), lambda s: ds.window_at(i, s),
                         device, ds.window, batch_size)


@torch.no_grad()
def predict_ticks(model, n: int, window_at: Callable[[int], dict], device: str,
                  window: int = WINDOW, batch_size: int = 16) -> dict:
    """Per-tick probabilities over a whole map of n ticks; window_at(s) gives
    the model input for ticks s..s+window."""
    W = window
    starts = list(range(0, max(n - W // 2, 1), W // 2))
    if starts[-1] + W < n:
        starts.append(max(n - W, 0))
    w = np.hanning(W + 2)[1:-1] + 1e-3
    acc = {k: np.zeros(n) for k in ("start", "end", "new_combo")}
    acc_kind = np.zeros((n, 3))
    wsum = np.zeros(n)
    model.eval()
    for j in range(0, len(starts), batch_size):
        chunk = starts[j:j + batch_size]
        b = collate([window_at(s) for s in chunk])
        b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
        out = model(b)
        p = {k: torch.sigmoid(out[k]).float().cpu().numpy() for k in ("start", "end", "new_combo")}
        pk = torch.softmax(out["kind"], -1).float().cpu().numpy()
        for r, s in enumerate(chunk):
            e = min(s + W, n)
            ww = w[:e - s]
            for k in acc:
                acc[k][s:e] += p[k][r, :e - s] * ww
            acc_kind[s:e] += pk[r, :e - s] * ww[:, None]
            wsum[s:e] += ww
    wsum = np.maximum(wsum, 1e-9)
    res = {k: v / wsum for k, v in acc.items()}
    res["kind"] = acc_kind / wsum[:, None]
    return res


def pick_starts(p: np.ndarray, threshold: Optional[float] = None, count: Optional[int] = None,
                min_gap: int = 2) -> np.ndarray:
    """Tick indices of chosen object starts (sorted)."""
    n = len(p)
    peak = np.ones(n, bool)
    for d in range(1, min_gap):
        peak[d:] &= p[d:] >= p[:-d]
        peak[:-d] &= p[:-d] > p[d:]
    cand = np.flatnonzero(peak)
    order = cand[np.argsort(-p[cand])]
    if threshold is not None:
        order = order[p[order] >= threshold]
    chosen = []
    taken = np.zeros(n, bool)
    for t in order:
        if count is not None and len(chosen) >= count:
            break
        lo, hi = max(t - min_gap + 1, 0), min(t + min_gap, n)
        if taken[lo:hi].any():
            continue
        taken[t] = True
        chosen.append(t)
    return np.sort(np.array(chosen, dtype=np.int64))


def evaluate(model, ds: RhythmDataset, device: str, limit: Optional[int] = None,
             thresholds=(0.5,)) -> dict:
    """Mean rhythm F1 over the dataset's difficulties: with the human map's
    object count (density), and at fixed thresholds. Also per-difficulty rows."""
    rows = []
    for i in range(len(ds.df) if limit is None else min(limit, len(ds.df))):
        m = ds.maps[i]
        pred = predict_map(model, ds, i, device)
        human = m["time_ms"][m["start"] > 0]
        row = {"diff_key": ds.df.diff_key[i], "stars": float(ds.df.stars[i]), "objects": len(human)}
        ticks = pick_starts(pred["start"], count=len(human))
        f = rhythm_f1(m["time_ms"][ticks], human, 20.0)
        row.update(f1=f.f1, precision=f.precision, recall=f.recall)
        f50 = rhythm_f1(m["time_ms"][ticks], human, 50.0)
        row["f1_50"] = f50.f1
        sub = m["sub"]
        for name, subs in (("1/1", (0,)), ("1/2", (6,)), ("1/4", (3, 9)), ("1/3", (4, 8))):
            hum = np.isin(sub, subs) & (m["start"] > 0)
            got = np.zeros(len(sub), bool)
            got[ticks] = True
            row[f"recall_{name}"] = float((hum & got).sum() / hum.sum()) if hum.sum() else np.nan
        for th in thresholds:
            t2 = pick_starts(pred["start"], threshold=th)
            row[f"f1_t{th:g}"] = rhythm_f1(m["time_ms"][t2], human, 20.0).f1
            row[f"density_ratio_t{th:g}"] = len(t2) / max(len(human), 1)
        # slider vs circle on the matched starts
        hit = (m["start"][ticks] > 0)
        if hit.any():
            pk = pred["kind"][ticks[hit]].argmax(-1) + 1
            row["kind_acc"] = float((pk == m["start"][ticks[hit]]).mean())
        rows.append(row)
    import pandas as pd
    df = pd.DataFrame(rows)
    summary = {"f1": float(df.f1.mean()), "f1_50": float(df.f1_50.mean()),
               "kind_acc": float(df.kind_acc.mean())}
    for th in thresholds:
        summary[f"f1_t{th:g}"] = float(df[f"f1_t{th:g}"].mean())
    for name in ("1/1", "1/2", "1/4", "1/3"):
        summary[f"recall_{name}"] = float(df[f"recall_{name}"].mean())
    return {"summary": summary, "rows": df}
