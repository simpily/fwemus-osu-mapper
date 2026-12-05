"""Step 4: where do objects in ranked maps fall on the beat grid?

Reads every .osz in data/raw, rates each osu!standard difficulty with
rosu-pp, and for the selected ones (star band + single BPM by default)
classifies every object's start, and every slider's end, by snap.

Usage:
    python scripts/snap_stats.py
    python scripts/snap_stats.py --min-stars 0 --max-stars 99 --any-bpm

Output (data/processed/):
    difficulties.csv  one row per osu!standard difficulty (all of them),
                      with stars, BPM, object counts and snap shares
    objects.csv       one row per object in the selected difficulties
and a summary printed to the terminal.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import zipfile
from collections import Counter
from fractions import Fraction
from pathlib import Path

import rosu_pp_py as rosu

from osu_mapper import Beatmap
from osu_mapper.snaps import DIVISORS, TOLERANCE_MS, analyse, snap_label

ROOT = Path(__file__).resolve().parents[1]
LABELS = [snap_label(d) for d in DIVISORS] + ["off"]


def iter_std(raw: Path):
    for p in sorted(raw.glob("*.osz")):
        with zipfile.ZipFile(p) as zf:
            for n in zf.namelist():
                if n.lower().endswith(".osu"):
                    text = zf.read(n).decode("utf-8-sig", errors="replace")
                    bm = Beatmap.parse(text)
                    if bm.mode == 0 and bm.hit_objects:
                        yield p.stem, n, text, bm


def pct(c: Counter, total: int) -> dict[str, float]:
    return {k: 100.0 * c.get(k, 0) / total if total else 0.0 for k in LABELS}


def gap_label(beats: float) -> str:
    f = Fraction(beats).limit_denominator(16)
    return str(f) if abs(float(f) - beats) < 0.02 else "other"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--min-stars", type=float, default=3.0)
    ap.add_argument("--max-stars", type=float, default=5.5)
    ap.add_argument("--any-bpm", action="store_true", help="include multi-BPM maps")
    ap.add_argument("--tol", type=float, default=TOLERANCE_MS, help="snap tolerance, ms")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    diff_rows, obj_rows = [], []
    starts, ends = Counter(), Counter()
    gaps, rests = Counter(), Counter()
    per_map_off: list[float] = []
    uses = Counter()  # how many selected maps use each snap at all

    for set_id, name, text, bm in iter_std(args.raw):
        stars = rosu.Difficulty().calculate(rosu.Beatmap(content=text)).stars
        single = bm.is_single_bpm()
        selected = args.min_stars <= stars <= args.max_stars and (single or args.any_bpm)
        snaps = analyse(bm, args.tol)
        c = Counter(snap_label(s.snap) for s in snaps)
        e = Counter(snap_label(s.end_snap) for s in snaps if s.kind == "slider")
        kinds = Counter(s.kind for s in snaps)
        row = {
            "set_id": set_id, "file": name, "artist": bm.artist, "title": bm.title,
            "version": bm.version, "creator": bm.creator, "stars": round(stars, 3),
            "main_bpm": bm.main_bpm, "single_bpm": single, "selected": selected,
            "cs": bm.difficulty("CircleSize"), "ar": bm.difficulty("ApproachRate"),
            "od": bm.difficulty("OverallDifficulty"),
            "slider_multiplier": bm.difficulty("SliderMultiplier", 1.4),
            "objects": len(snaps), "circles": kinds["circle"], "sliders": kinds["slider"],
            "spinners": kinds["spinner"],
        }
        row.update({f"start_{k}": round(v, 2) for k, v in pct(c, len(snaps)).items()})
        row.update({f"end_{k}": round(v, 2) for k, v in pct(e, kinds["slider"]).items()})
        diff_rows.append(row)
        if not selected:
            continue

        starts.update(c)
        ends.update(e)
        per_map_off.append(100.0 * c["off"] / len(snaps))
        for k in c:
            uses[k] += 1
        for s in snaps:
            if s.gap_beats is not None:
                gaps[gap_label(s.gap_beats)] += 1
                rests[gap_label(s.rest_beats)] += 1
            obj_rows.append({
                "set_id": set_id, "version": bm.version, "stars": round(stars, 3),
                "bpm": round(60000.0 / s.beat_length, 3), "index": s.index, "time": s.time,
                "kind": s.kind, "new_combo": s.new_combo, "section": s.section,
                "beat": round(s.beat, 4), "snap": snap_label(s.snap),
                "end_time": round(s.end_time, 2),
                "end_snap": snap_label(s.end_snap) if s.kind == "slider" else "",
                "gap_beats": "" if s.gap_beats is None else round(s.gap_beats, 4),
                "rest_beats": "" if s.rest_beats is None else round(s.rest_beats, 4),
            })

    for fname, rows in (("difficulties.csv", diff_rows), ("objects.csv", obj_rows)):
        with (args.out / fname).open("w", newline="", encoding="utf-8") as f:
            if rows:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)

    # -- summary -------------------------------------------------------------
    n_sel = len(per_map_off)
    n_obj, n_end = sum(starts.values()), sum(ends.values())
    print(f"{len(diff_rows)} osu!standard difficulties, {n_sel} selected "
          f"({args.min_stars}-{args.max_stars} stars, "
          f"{'any BPM' if args.any_bpm else 'single BPM'}), {n_obj} objects, "
          f"tolerance {args.tol} ms\n")
    if not n_sel:
        return
    print(f"{'snap':>5} {'starts':>8} {'slider ends':>12} {'maps using':>11}")
    for k in LABELS:
        print(f"{k:>5} {100 * starts[k] / n_obj:7.2f}% {100 * ends[k] / max(n_end, 1):11.2f}% "
              f"{uses[k]:>6}/{n_sel}")

    def covered(allowed: set[str], c: Counter, n: int) -> float:
        return 100.0 * sum(c[k] for k in allowed) / max(n, 1)

    print("\nshare of object starts a grid can represent:")
    for name, allowed in (("1/1", {"1/1"}), ("1/2", {"1/1", "1/2"}),
                          ("1/4", {"1/1", "1/2", "1/4"}),
                          ("1/4 + 1/3", {"1/1", "1/2", "1/4", "1/3", "1/6", "1/12"}),
                          ("1/8 + 1/6", {"1/1", "1/2", "1/4", "1/8", "1/3", "1/6", "1/12"})):
        print(f"  {name:>10}: starts {covered(allowed, starts, n_obj):6.2f}%   "
              f"slider ends {covered(allowed, ends, n_end):6.2f}%")

    print(f"\noff-grid starts per map: median {statistics.median(per_map_off):.2f}%, "
          f"max {max(per_map_off):.2f}%")
    n_gap = sum(gaps.values())
    print("\nmost common gaps between object starts (beats):")
    for k, v in gaps.most_common(10):
        print(f"  {k:>6}: {100 * v / n_gap:5.1f}%")
    print("\nmost common rests from previous object's end (beats):")
    for k, v in rests.most_common(10):
        print(f"  {k:>6}: {100 * v / n_gap:5.1f}%")
    print(f"\nwrote {args.out / 'difficulties.csv'} and {args.out / 'objects.csv'}")


if __name__ == "__main__":
    main()
