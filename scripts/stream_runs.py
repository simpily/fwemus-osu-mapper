"""Stream shape of maps: how long the runs of 1/4 notes are (v1.4.3).

    python scripts/stream_runs.py map.osu [more.osu ...]
    python scripts/stream_runs.py --human 6.7 7.7 200 245   # ranked maps in a star / BPM range

Per map: objects per minute, the share of objects in runs of each length
(1 = not in a run, 2 = double, 3-4 = triple/burst, 5-8, 9-16, 17+), the
longest run, and the share of moves inside runs (3+) that are stacks.
"""

from __future__ import annotations

import argparse
import math
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from osu_mapper import Beatmap

ROOT = Path(__file__).resolve().parents[1]
BUCKETS = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 10_000)]


def run_lengths(bm: Beatmap) -> tuple[list[int], list]:
    objs = sorted((o for o in bm.hit_objects if o.type & 3), key=lambda o: o.time)
    idx = bm.timing()
    runs, cur = [], [objs[0]] if objs else []
    for a, b in zip(objs, objs[1:]):
        q = (idx.beat_length_at(a.time) or 500.0) / 4
        if abs(b.time - a.time - q) <= max(3.0, 0.1 * q):
            cur.append(b)
        else:
            runs.append(cur)
            cur = [b]
    if cur:
        runs.append(cur)
    return [len(r) for r in runs], runs


def stats(bm: Beatmap) -> dict:
    lens, runs = run_lengths(bm)
    n = sum(lens)
    objs = [o for r in runs for o in r]
    mins = max((objs[-1].time - objs[0].time) / 60000, 1e-9) if objs else 1
    row = {"objects": n, "per_min": n / mins, "longest": max(lens) if lens else 0}
    for lo, hi in BUCKETS:
        row[f"in_{lo}-{hi}" if hi < 10_000 else f"in_{lo}+"] = sum(l for l in lens if lo <= l <= hi) / max(n, 1)
    inner = [math.dist((a.x, a.y), (b.x, b.y)) < 8 for r in runs if len(r) >= 3 for a, b in zip(r, r[1:])
             if not a.type & 2]
    row["run_stacks"] = float(np.mean(inner)) if inner else float("nan")
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("maps", nargs="*", type=Path)
    ap.add_argument("--human", type=float, nargs=4, metavar=("STARS_LO", "STARS_HI", "BPM_LO", "BPM_HI"))
    args = ap.parse_args()
    rows = []
    if args.human:
        s0, s1, b0, b1 = args.human
        d = pd.read_csv(ROOT / "data" / "processed" / "difficulties.csv")
        d = d[(d.stars >= s0) & (d.stars <= s1) & (d.main_bpm >= b0) & (d.main_bpm <= b1)]
        for r in d.itertuples():
            with zipfile.ZipFile(ROOT / "data" / "raw" / f"{r.set_id}.osz") as zf:
                bm = Beatmap.parse(zf.read(r.file).decode("utf-8-sig", "replace"))
            rows.append({"map": f"{r.title} [{r.version}]", **stats(bm)})
    for p in args.maps:
        rows.append({"map": p.stem[-40:], **stats(Beatmap.parse(p.read_text(encoding="utf-8-sig")))})
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    if args.human:
        print(f"{len(df)} ranked maps, median:")
        print(df.drop(columns="map").median().round(3).to_string())
    else:
        print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
