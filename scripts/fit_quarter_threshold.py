"""How many 1/4 notes the rhythm model picks vs the human map, by BPM (v1.4.2).

    python scripts/fit_quarter_threshold.py --model main

For the val difficulties and the train difficulties at 180+ BPM (val has
only 9 at 200+), predicts every tick with the human map's timing and picks
notes like the generator (p > 0.8, or p > T on the in-between 1/4 ticks)
for a range of T. Writes data/processed/quarter_threshold.csv: per
difficulty, the human's share of notes on in-between 1/4 ticks and the
model's share at each T.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from osu_mapper.dataset import RhythmDataset
from osu_mapper.rhythm_eval import pick_starts, predict_map
from eval_rhythm import load_model

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
THRESHOLDS = np.round(np.arange(0.50, 1.0, 0.05), 2)
DENSITY_THRESHOLD = 0.8


def quarter_share(ticks: np.ndarray, sub: np.ndarray) -> float:
    """Share of notes on the in-between 1/4 ticks (3 and 9 of 12)."""
    return float(np.isin(sub[ticks], (3, 9)).mean()) if len(ticks) else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="main")
    ap.add_argument("--min-train-bpm", type=float, default=180.0)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()
    model = load_model(args.model, args.device)
    index = pd.read_csv(PROCESSED / "v2_index.csv")
    rows = []
    for split, sel in (("val", index.split == "val"),
                       ("train", (index.split == "train") & (index.bpm >= args.min_train_bpm))):
        ds = RhythmDataset(split, index=index[sel].reset_index(drop=True), jitter=False)
        for i in range(len(ds.df)):
            m = ds.maps[i]
            p = predict_map(model, ds, i, args.device)["start"]
            sub = m["sub"]
            human = np.flatnonzero(m["start"] > 0)
            row = {"split": split, "diff_key": ds.df.diff_key[i], "stars": ds.df.stars[i],
                   "bpm": ds.df.bpm[i], "human_notes": len(human),
                   "human_q": quarter_share(human, sub)}
            grid = np.flatnonzero(sub % 3 == 0)            # the 1/4 grid
            odd = np.isin(sub[grid], (3, 9))
            for t in THRESHOLDS:
                thr = np.where(odd, t, DENSITY_THRESHOLD)
                picked = grid[pick_starts(p[grid] / thr, threshold=1.0, min_gap=1)]
                row[f"q_{t:.2f}"] = quarter_share(picked, sub)
                row[f"n_{t:.2f}"] = len(picked)
            rows.append(row)
            if len(rows) % 25 == 0:
                print(f"{len(rows)} difficulties", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(PROCESSED / "quarter_threshold.csv", index=False)
    print(f"wrote {len(df)} rows")


if __name__ == "__main__":
    main()
