"""Train the v1.2 rhythm model (roadmap step 9).

    python scripts/train_rhythm.py --name main                    # mix + vocals
    python scripts/train_rhythm.py --name no_vocals --no-vocals   # ablation
    python scripts/watch.py                                       # live progress

Each epoch ends with rhythm F1 on the validation songs; the best epoch is
kept (early stopping after --patience epochs without improvement).

Writes models/rhythm/<name>/: best.pt, last.pt, config.json, history.csv.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from osu_mapper.dataset import RhythmDataset, collate, worker_init
from osu_mapper.progress import Progress
from osu_mapper.rhythm_eval import evaluate
from osu_mapper.rhythm_model import RhythmConfig, RhythmModel, count_params, rhythm_loss

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models" / "rhythm"


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def to(b: dict, device: str) -> dict:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="main")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--steps-per-epoch", type=int, help="cap (for quick tests)")
    ap.add_argument("--val-limit", type=int, help="validate on the first N difficulties")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-vocals", action="store_true")
    ap.add_argument("--onset-only", action="store_true")
    ap.add_argument("--no-cond", action="store_true")
    ap.add_argument("--film", action="store_true", help="v1.5: FiLM conditioning (scale/shift per layer)")
    ap.add_argument("--layers", type=int, default=4, help="0 = no context across ticks")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    cfg = RhythmConfig(use_vocals=not args.no_vocals, onset_only=args.onset_only,
                       use_cond=not args.no_cond, layers=args.layers, film=args.film)
    model = RhythmModel(cfg).to(device)
    out_dir = MODELS / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(
        {"model": cfg.to_dict(), "args": vars(args)}, indent=2))

    train = RhythmDataset("train", seed=args.seed)
    val = RhythmDataset("val")
    loader = torch.utils.data.DataLoader(
        train, batch_size=args.batch, shuffle=True, num_workers=args.workers,
        collate_fn=collate, worker_init_fn=worker_init, persistent_workers=args.workers > 0,
        drop_last=True)
    steps = min(len(loader), args.steps_per_epoch or len(loader))
    total = steps * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warm = max(1, min(500, total // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s / total, 1.0))))
    print(f"{args.name}: {count_params(model) / 1e6:.2f}M params on {device}; "
          f"{len(train)} train windows ({len(train.df)} difficulties), {len(val.df)} val difficulties; "
          f"{steps} steps x {args.epochs} epochs", flush=True)

    history, best, bad = [], -1.0, 0
    note = f"rhythm model '{args.name}', {count_params(model) / 1e6:.1f}M params on {device}"
    with Progress(f"train_{args.name}", total=total, note=note) as prog:
        step, t0 = 0, time.time()
        for epoch in range(1, args.epochs + 1):
            model.train()
            losses = []
            for k, b in enumerate(loader):
                if k >= steps:
                    break
                b = to(b, device)
                loss, parts = rhythm_loss(model(b), b)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                step += 1
                losses.append(parts["start"])
                if step % 20 == 0:
                    spi = (time.time() - t0) / step
                    prog.update(step, f"epoch {epoch}/{args.epochs}, step {k + 1}/{steps}, "
                                f"start loss {np.mean(losses[-100:]):.3f}"
                                + (f", best val F1 {best:.3f}" if best >= 0 else ""), spi)
            prog.update(step, f"epoch {epoch}: validating on {len(val.df)} difficulties ...")
            ev = evaluate(model, val, device, limit=args.val_limit)
            s = ev["summary"]
            row = {"epoch": epoch, "step": step, "train_start_loss": float(np.mean(losses)),
                   "minutes": (time.time() - t0) / 60, **{f"val_{k}": v for k, v in s.items()}}
            history.append(row)
            pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
            state = {"model": model.state_dict(), "config": cfg.to_dict(), "epoch": epoch, "val": s}
            torch.save(state, out_dir / "last.pt")
            improved = s["f1"] > best
            if improved:
                best, bad = s["f1"], 0
                torch.save(state, out_dir / "best.pt")
            else:
                bad += 1
            print(f"epoch {epoch}: train start loss {row['train_start_loss']:.3f}, "
                  f"val F1 {s['f1']:.3f} (+-50 ms {s['f1_50']:.3f}, at p>0.5 {s['f1_t0.5']:.3f}), "
                  f"slider/circle acc {s['kind_acc']:.2f}{'  *best*' if improved else ''}  "
                  f"[{row['minutes']:.0f} min]", flush=True)
            if bad >= args.patience:
                print(f"no improvement for {bad} epochs: stopping", flush=True)
                prog.update(total, f"stopped early at epoch {epoch}; best val F1 {best:.3f}")
                break
        else:
            prog.update(step, f"done; best val F1 {best:.3f}")
    print(f"best val F1 {best:.3f}; saved {out_dir / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
