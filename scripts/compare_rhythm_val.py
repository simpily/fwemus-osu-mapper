"""Compare rhythm models on the val difficulties, by BPM and star band (v1.5).

    python scripts/compare_rhythm_val.py main v1.5_film v1.5_plain

Every model is scored on the same val set (the current v2_index, which since
v1.5 includes val songs from the 200 fast sets), with the human map's timing:
    f1        rhythm F1 at +-20 ms with the human map's note count
    f1_t0.5   F1 at the model's own density (p > 0.5)
    density   notes at p > 0.5 / human notes
    rec_1/4   share of the human 1/4 notes the model finds
Writes data/processed/rhythm_val_<models>.csv and prints a table per band.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from osu_mapper.dataset import RhythmDataset
from osu_mapper.rhythm_eval import evaluate
from osu_mapper.rhythm_infer import load_rhythm_model
from osu_mapper.vocals import pick_device

ROOT = Path(__file__).resolve().parents[1]
BPM_BANDS = [(0, 160, "<160"), (160, 200, "160-200"), (200, 240, "200-240"), (240, 999, "240+")]
STAR_BANDS = [(0, 4, "<4★"), (4, 5.5, "4-5.5★"), (5.5, 7, "5.5-7★"), (7, 99, "7★+")]
COLS = {"f1": "f1", "f1_t0.5": "f1_t0.5", "density_ratio_t0.5": "density", "recall_1/4": "rec_1/4"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    device = args.device or pick_device()
    val = RhythmDataset("val")
    bpm = val.df["bpm"].to_numpy() if "bpm" in val.df else val.df["main_bpm"].to_numpy()
    frames = []
    for name in args.models:
        model = load_rhythm_model(name, device)
        rows = evaluate(model, val, device)["rows"]
        rows["model"], rows["bpm"] = name, bpm
        frames.append(rows)
        print(f"{name}: val F1 {rows.f1.mean():.3f} on {len(rows)} difficulties", flush=True)
    df = pd.concat(frames, ignore_index=True)
    out = ROOT / "data" / "processed" / f"rhythm_val_{'_'.join(args.models)}.csv"
    df.to_csv(out, index=False)

    for title, col, bands in (("BPM", "bpm", BPM_BANDS), ("stars", "stars", STAR_BANDS)):
        print(f"\nby {title} (mean; n = difficulties)")
        header = f"  {'band':9s} {'n':>4s}  " + "  ".join(f"{m[:14]:>14s}" for m in args.models)
        for c, label in COLS.items():
            print(f" {label}")
            print(header)
            for lo, hi, band in bands + [(-1e9, 1e9, "all")]:
                sel = (df[col] >= lo) & (df[col] < hi)
                n = int(sel.sum() / len(args.models))
                vals = [df[sel & (df.model == m)][c].mean() for m in args.models]
                print(f"  {band:9s} {n:4d}  " + "  ".join(f"{v:14.3f}" if not np.isnan(v) else f"{'-':>14s}"
                                                         for v in vals))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
