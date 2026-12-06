"""Training data from the placement model's own placements (v1.4.4).

    python scripts/build_rollouts.py --model main

Replays every training difficulty with a walk that takes the model's own
move half the time (placement_rollout.encode_rollout) and writes
data/processed/placement_rollout.npz in placement.npz's format (train
split only: val and test stay human). train_placement.py --extra adds it.
"""

from __future__ import annotations

import argparse
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from osu_mapper import Beatmap
from osu_mapper.placement import objects_from_beatmap
from osu_mapper.placement_infer import load_placement_model
from osu_mapper.placement_rollout import encode_rollout
from osu_mapper.progress import Progress

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="main", help="placement model that makes the moves")
    ap.add_argument("--p-model", type=float, default=0.5, help="share of moves the model makes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="placement_rollout.npz")
    args = ap.parse_args()
    torch.set_num_threads(1)
    model = load_placement_model(args.model)
    rng = np.random.default_rng(args.seed)
    idx = pd.read_csv(PROCESSED / "v2_index.csv")
    idx = idx[idx.split == "train"]
    Xs, Ys, keys, stars, offsets = [], [], [], [], [0]
    t0 = time.time()
    with Progress("build_rollouts", total=len(idx), note=f"model {args.model}, p {args.p_model}") as prog:
        for r in idx.itertuples():
            prog.start_item(r.diff_key)
            try:
                with zipfile.ZipFile(ROOT / "data" / "raw" / f"{r.set_id}.osz") as zf:
                    bm = Beatmap.parse(zf.read(r.file).decode("utf-8-sig", "replace"))
                objs = objects_from_beatmap(bm)
                X, Y = encode_rollout(objs, np.array([r.stars, r.cs, r.bpm, r.slider_multiplier]),
                                      model, rng, args.p_model)
            except Exception as e:  # noqa: BLE001  keep going, report
                prog.fail_item(f"{r.diff_key}: {e!r}")
                continue
            Xs.append(X); Ys.append(Y)
            keys.append(r.diff_key); stars.append(r.stars)
            offsets.append(offsets[-1] + len(X))
            prog.done_item()
    np.savez_compressed(PROCESSED / args.out, X=np.concatenate(Xs), Y=np.concatenate(Ys),
                        offsets=np.array(offsets), diff_key=np.array(keys),
                        split=np.array(["train"] * len(keys)), stars=np.array(stars))
    print(f"{len(keys)} difficulties, {offsets[-1]} objects, {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
