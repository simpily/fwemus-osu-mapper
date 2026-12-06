"""Live training tracker for the terminal.

    python scripts/watch_training.py                      # follows the newest job, switching as new ones start
    python scripts/watch_training.py train_placement_main

Redraws every 2 s: progress bar, time left, and a val-loss chart per epoch
(read from outputs/progress/<job>.json and <job>.log). Ctrl-C to quit.
"""
import json
import re
import sys
import time
from pathlib import Path

PROGRESS = Path(__file__).resolve().parents[1] / "outputs" / "progress"
EPOCH = re.compile(r"epoch (\d+): train ([\d.]+), val ([\d.]+)(.*)")


def newest_job() -> str:
    jobs = sorted(PROGRESS.glob("train_*.json"), key=lambda p: p.stat().st_mtime)
    if not jobs:
        sys.exit("no training jobs in outputs/progress")
    return jobs[-1].stem


def fmt(sec: float) -> str:
    sec = int(max(sec, 0))
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"


def render(job: str) -> str:
    p = json.loads((PROGRESS / f"{job}.json").read_text())
    log = PROGRESS / f"{job}.log"
    epochs = [EPOCH.match(l) for l in log.read_text().splitlines()] if log.exists() else []
    epochs = [(int(m[1]), float(m[2]), float(m[3]), m[4]) for m in epochs if m]
    done, total = p["done"], max(p["total"], 1)
    frac = done / total
    bar = "█" * int(40 * frac) + "░" * (40 - int(40 * frac))
    now = p["finished"] or time.time()
    elapsed = now - p["started"]
    left = (total - done) * (p.get("seconds_per_item") or 0)
    status = "finished" if p["finished"] else "running"
    if not p["finished"] and time.time() - p["updated"] > 120:
        status = "stalled? (no update for 2 min)"
    out = [f"  {job}  ·  {p.get('note', '')}", "",
           f"  [{bar}] {frac:6.1%}   {status}",
           f"  elapsed {fmt(elapsed)}   left ~{fmt(0 if p['finished'] else left)}",
           f"  {p.get('current') or ''}", ""]
    if epochs:
        vals = [e[2] for e in epochs]
        lo, hi = min(vals), max(vals)
        best = min(range(len(vals)), key=vals.__getitem__)
        out.append(f"  {'epoch':>5s} {'train':>7s} {'val':>7s}   val loss (lower is better)")
        for k, (ep, tr, va, rest) in enumerate(epochs[-20:], len(epochs) - min(20, len(epochs))):
            w = 1 + int(30 * (va - lo) / (hi - lo)) if hi > lo else 1
            mark = "  ★ best" if k == best else ""
            out.append(f"  {ep:5d} {tr:7.3f} {va:7.3f}   {'▇' * w}{mark}")
    return "\n".join(out)


def main() -> None:
    follow = len(sys.argv) < 2
    job = newest_job() if follow else sys.argv[1]
    try:
        while True:
            if follow:
                job = newest_job()
            text = render(job)
            print("\033[2J\033[H" + text + "\n\n  Ctrl-C to quit", flush=True)
            if not follow and "finished" in text.splitlines()[2]:
                break
            time.sleep(2)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
