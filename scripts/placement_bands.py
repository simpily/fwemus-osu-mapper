"""Per star band: what a placement model expects vs what the human did (v1.4.1).

    python scripts/placement_bands.py main bands film

Each model reads the val (or --split test) maps with the human placement as
context (no sampling, no playfield rules), so this measures the model alone.
Per band: loss, the expected 1/2-beat move against the human's, and the
share of sharp turns (over 120 degrees) predicted vs human.
"""

from __future__ import annotations

import argparse
import math

import numpy as np
import torch

from osu_mapper.placement import BANDS, DIST_EDGES, N_ANGLE, angle_from_bin, dist_from_bin
from osu_mapper.placement_infer import load_placement_model
from osu_mapper.placement_model import placement_loss
from train_placement import DATA

CENTRES = torch.tensor([dist_from_bin(b, 0.5) for b in range(len(DIST_EDGES))], dtype=torch.float32)
SHARP = torch.tensor([abs(angle_from_bin(b, 0.5)) > math.radians(120) for b in range(N_ANGLE)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--split", default="val")
    args = ap.parse_args()
    z = np.load(DATA)
    X, Y, off = z["X"], z["Y"], z["offsets"]
    diffs = np.flatnonzero(z["split"] == args.split)
    rows = {}
    for name in args.models:
        model = load_placement_model(name)
        acc = {b: {"loss": [], "d_m": [], "d_h": [], "s_m": [], "s_h": []} for b in BANDS}
        for d in diffs:
            a, b = off[d], off[d + 1]
            stars = float(X[a, 13] * 10)
            band = next(bd for bd in BANDS if bd[0] <= stars < bd[1])
            m = model.for_stars(stars) if hasattr(model, "for_stars") else model
            x = torch.from_numpy(X[a:b])[None]
            y = torch.from_numpy(Y[a:b].astype(np.int64))[None]
            with torch.no_grad():
                out, _ = m(x)
                loss, _ = placement_loss(out, y, torch.ones(1, b - a, dtype=torch.bool), smoothing=0.0)
            r = acc[band]
            r["loss"].append(float(loss))
            half = np.isclose(X[a:b, 0], 0.5 / 4) & (X[a:b, 25] == 0) & (Y[a:b, 0] > 0)
            if half.any():
                p = torch.softmax(out["dist"][0, half], -1)
                p[:, 0] = 0
                p = p / p.sum(-1, keepdim=True)
                r["d_m"].append(float((p @ CENTRES).mean()))
                r["d_h"].append(float(CENTRES[Y[a:b, 0][half]].mean()))
            t = Y[a:b, 1] >= 0
            if t.any():
                r["s_m"].append(float(torch.softmax(out["turn"][0, t], -1)[:, SHARP].sum(-1).mean()))
                r["s_h"].append(float(SHARP[Y[a:b, 1][t]].float().mean()))
        rows[name] = acc
    print(f"{args.split}: model alone, human placement as context; median over difficulties")
    print(f"  {'stars':8s}{'n':>4s}" + "".join(f"{n:>26s}" for n in args.models))
    print(f"  {'':12s}" + "".join(f"{'loss  1/2-move  sharp':>26s}" for _ in args.models))
    for band in BANDS:
        first = rows[args.models[0]][band]
        line = f"  {f'{band[0]}-{band[1]}':8s}{len(first['loss']):4d}"
        for name in args.models:
            r = rows[name][band]
            line += f"{np.median(r['loss']):10.3f} {np.median(r['d_m']):5.0f}/{np.median(r['d_h']):<4.0f}" \
                    f"{np.median(r['s_m']):5.2f}/{np.median(r['s_h']):.2f}"
        print(line)
    print("  (1/2-move and sharp: model / human)")


if __name__ == "__main__":
    main()
