"""Train the placement model (roadmap step 11, v1.4).

    python scripts/build_placement.py      # once: data/processed/placement.npz
    python scripts/train_placement.py      # ~10-20 min
    python scripts/watch.py                # live progress

Sequences of 256 objects (every 128) from the training difficulties; the
validation loss picks the best epoch. Writes models/placement/<name>/best.pt
and history.csv.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from osu_mapper.placement import N_AUDIO
from osu_mapper.placement_model import PlacementConfig, build_model, count_params, placement_loss
from osu_mapper.progress import Progress

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "placement.npz"
MODELS = ROOT / "models" / "placement"


def sequences(z, split: str, length: int, stride: int, stars=(0.0, 99.0)):
    X, Y, off = z["X"], z["Y"], z["offsets"]
    xs, ys, ms = [], [], []
    keep = (z["split"] == split) & (z["stars"] >= stars[0]) & (z["stars"] < stars[1])
    for d in np.flatnonzero(keep):
        a, b = off[d], off[d + 1]
        for s in range(a, max(b - length // 4, a + 1), stride):
            e = min(s + length, b)
            x = np.zeros((length, X.shape[1]), np.float32); x[:e - s] = X[s:e]
            y = np.full((length, Y.shape[1]), -1, np.int64); y[:e - s] = Y[s:e]
            m = np.zeros(length, bool); m[:e - s] = True
            xs.append(x); ys.append(y); ms.append(m)
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys)), torch.from_numpy(np.stack(ms))


def val_score(v: dict) -> float:
    return v["dist"] + v["turn"] + 0.5 * v["slider"] + 0.5 * v.get("bend", 0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="main")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--length", type=int, default=256)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-film", dest="film", action="store_false",
                    help="v1.4's model: conditions only as inputs (v1.4.1 default: FiLM + start state)")
    ap.add_argument("--no-turn-on-dist", dest="turn_on_dist", action="store_false",
                    help="v1.4.2's turn head: turn drawn without knowing the distance")
    ap.add_argument("--no-bend", dest="bend", action="store_false",
                    help="no slider-bend head (v1.4.2)")
    ap.add_argument("--extra", nargs="+", default=[],
                    help="more training data in placement.npz's format, e.g. placement_rollout.npz "
                         "(v1.4.4: the model's own placements)")
    ap.add_argument("--init", help="start from models/placement/<init>/best.pt (fine-tune)")
    ap.add_argument("--stars", type=float, nargs=2, default=(0.0, 99.0), metavar=("LO", "HI"),
                    help="train and validate only on difficulties in [LO, HI) stars")
    ap.add_argument("--arch", default="gru", choices=("gru", "transformer"),
                    help="v1.6-beta: transformer = causal self-attention over the last --window objects")
    ap.add_argument("--hidden", type=int, default=0, help="transformer width (default 256)")
    ap.add_argument("--layers", type=int, default=0, help="transformer layers (default 4)")
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--audio", action="store_true", help="v1.6: also see the audio inputs (placement.audio_inputs)")
    ap.add_argument("--warmup", type=float, default=0.05, help="share of steps warming up the learning rate")
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    z = np.load(DATA)
    tr = sequences(z, "train", args.length, args.length // 2, args.stars)
    for extra in args.extra:
        e = sequences(np.load(DATA.parent / extra), "train", args.length, args.length // 2, args.stars)
        tr = tuple(torch.cat([a, b]) for a, b in zip(tr, e))
        print(f"+ {extra}: {len(e[0])} sequences", flush=True)
    va = sequences(z, "val", args.length, args.length, args.stars)
    if args.init:
        state = torch.load(MODELS / args.init / "best.pt", map_location="cpu")
        model = build_model(PlacementConfig(**state["config"]))
        model.load_state_dict(state["model"])
        model = model.to(args.device)
    else:
        cfg = PlacementConfig(film=args.film, turn_on_dist=args.turn_on_dist, bend=args.bend, arch=args.arch,
                              n_audio=N_AUDIO if args.audio else 0)
        if args.arch == "transformer":
            cfg.hidden, cfg.layers, cfg.heads, cfg.window = args.hidden or 256, args.layers or 4, args.heads, args.window
        model = build_model(cfg).to(args.device)
    out = MODELS / args.name
    out.mkdir(parents=True, exist_ok=True)

    steps_per_epoch = math.ceil(len(tr[0]) / args.batch)
    total = steps_per_epoch * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total, pct_start=args.warmup)
    print(f"{args.name}: {count_params(model) / 1e6:.2f}M params on {args.device}; "
          f"{len(tr[0])} train / {len(va[0])} val sequences of {args.length}", flush=True)

    def run_val():
        model.eval()
        tot = {}; n = 0
        with torch.no_grad():
            for i in range(0, len(va[0]), 128):
                x, y, m = (t[i:i + 128].to(args.device) for t in va)
                o, _ = model(x, dist_bin=y[..., 0])
                _, parts = placement_loss(o, y, m, smoothing=0.0)
                for k, v in parts.items():
                    tot[k] = tot.get(k, 0.0) + float(v) * len(x)
                n += len(x)
        model.train()
        return {k: v / n for k, v in tot.items()}

    history, best, bad, step = [], 9e9, 0, 0
    if args.init:   # the starting model on this band is the bar to beat
        v = run_val()
        best = val_score(v)
        torch.save({"model": model.state_dict(), "config": model.cfg.to_dict(), "epoch": 0,
                    "val": v}, out / "best.pt")
        print(f"start ({args.init}): val {best:.3f}", flush=True)
    t0 = time.time()
    with Progress(f"train_placement_{args.name.replace('/', '_')}", total=total,
                  note=f"placement {args.arch}, {count_params(model) / 1e6:.1f}M params") as prog:
        for epoch in range(1, args.epochs + 1):
            perm = torch.randperm(len(tr[0]))
            losses = []
            for i in range(0, len(perm), args.batch):
                j = perm[i:i + args.batch]
                x, y, m = (t[j].to(args.device) for t in tr)
                o, _ = model(x, dist_bin=y[..., 0])
                loss, parts = placement_loss(o, y, m)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); step += 1
                losses.append(float(loss))
                if step % 20 == 0:
                    prog.update(step, f"epoch {epoch}/{args.epochs}, loss {np.mean(losses[-50:]):.3f}"
                                + (f", best val {best:.3f}" if best < 9e9 else ""),
                                (time.time() - t0) / step)
            v = run_val()
            val = val_score(v)
            history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val": val,
                            **{f"val_{k}": x for k, x in v.items()}, "minutes": (time.time() - t0) / 60})
            pd.DataFrame(history).to_csv(out / "history.csv", index=False)
            improved = val < best
            if improved:
                best, bad = val, 0
                torch.save({"model": model.state_dict(), "config": model.cfg.to_dict(), "epoch": epoch,
                            "val": v}, out / "best.pt")
            else:
                bad += 1
            print(f"epoch {epoch}: train {np.mean(losses):.3f}, val {val:.3f} (dist {v['dist']:.3f}, "
                  f"turn {v['turn']:.3f}, slider {v['slider']:.3f}"
                  + (f", bend {v['bend']:.3f}" if "bend" in v else "") + f"){'  *best*' if improved else ''} "
                  f"[{(time.time() - t0) / 60:.1f} min]", flush=True)
            if bad >= args.patience:
                print("no improvement: stopping", flush=True)
                prog.update(total, f"stopped at epoch {epoch}; best val {best:.3f}")
                break
    print(f"best val {best:.3f}; saved {out / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
