"""Step 4: where do objects in ranked maps fall on the beat grid?

Reads every .osz in data/raw, rates each osu!standard difficulty with
rosu-pp, and classifies every object's start, and every slider's end, by snap.

Columns in difficulties.csv that later steps rely on:
    split      test (song in data/test_sets.tsv) or train
    selected   test split, 3-5.5 stars, single BPM: the frozen evaluation set
               (eval_timing.py, eval_v1.py)
    trainable  train split, 2-8 stars (2-7 before v1.5), any BPM: v1.2 training data (beat
               positions are measured per timing section, so BPM changes
               are fine for training; the generator stays single-BPM)

The summary and objects file cover the selected difficulties by default, or
the trainable ones with --on train.

Usage:
    python scripts/snap_stats.py              # summary of the test (selected) maps
    python scripts/snap_stats.py --on train   # summary of the training maps

Output (data/processed/):
    difficulties.csv  one row per osu!standard difficulty (all of them),
                      with stars, BPM, object counts and snap shares
    objects.csv       one row per object in the selected difficulties
    objects_train.csv the same for the trainable ones (with --on train)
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

TRAIN_STARS = (2.0, 8.0)   # v1.5: up to 8★ (was 7★)


def load_test_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {line.split("\t")[0] for line in path.read_text(encoding="utf-8").splitlines()
            if line and not line.startswith("#")}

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
    ap.add_argument("--on", choices=("test", "train"), default="test",
                    help="which maps the summary and objects file cover")
    args = ap.parse_args()
    test_ids = load_test_ids(ROOT / "data" / "test_sets.tsv")
    args.out.mkdir(parents=True, exist_ok=True)

    diff_rows, obj_rows = [], []
    starts, ends = Counter(), Counter()
    gaps, rests = Counter(), Counter()
    per_map_off: list[float] = []
    uses = Counter()  # how many selected maps use each snap at all

    for set_id, name, text, bm in iter_std(args.raw):
        stars = rosu.Difficulty().calculate(rosu.Beatmap(content=text)).stars
        single = bm.is_single_bpm()
        split = "test" if set_id in test_ids else "train"
        selected = (split == "test" and args.min_stars <= stars <= args.max_stars
                    and (single or args.any_bpm))
        trainable = split == "train" and TRAIN_STARS[0] <= stars <= TRAIN_STARS[1]
        summarise = selected if args.on == "test" else trainable
        snaps = analyse(bm, args.tol)
        c = Counter(snap_label(s.snap) for s in snaps)
        e = Counter(snap_label(s.end_snap) for s in snaps if s.kind == "slider")
        kinds = Counter(s.kind for s in snaps)
        row = {
            "set_id": set_id, "file": name, "artist": bm.artist, "title": bm.title,
            "version": bm.version, "creator": bm.creator, "stars": round(stars, 3),
            "main_bpm": bm.main_bpm, "single_bpm": single, "split": split,
            "selected": selected, "trainable": trainable,
            "cs": bm.difficulty("CircleSize"), "ar": bm.difficulty("ApproachRate"),
            "od": bm.difficulty("OverallDifficulty"),
            "slider_multiplier": bm.difficulty("SliderMultiplier", 1.4),
            "objects": len(snaps), "circles": kinds["circle"], "sliders": kinds["slider"],
            "spinners": kinds["spinner"],
        }
        row.update({f"start_{k}": round(v, 2) for k, v in pct(c, len(snaps)).items()})
        row.update({f"end_{k}": round(v, 2) for k, v in pct(e, kinds["slider"]).items()})
        diff_rows.append(row)
        if not summarise:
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

    obj_name = "objects.csv" if args.on == "test" else "objects_train.csv"
    for fname, rows in (("difficulties.csv", diff_rows), (obj_name, obj_rows)):
        with (args.out / fname).open("w", newline="", encoding="utf-8") as f:
            if rows:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)

    # -- summary -------------------------------------------------------------
    n_sel = len(per_map_off)
    n_obj, n_end = sum(starts.values()), sum(ends.values())
    print(f"{len(diff_rows)} osu!standard difficulties "
          f"({sum(r['split'] == 'train' for r in diff_rows)} train, "
          f"{sum(r['split'] == 'test' for r in diff_rows)} test); summary of {n_sel} "
          f"{'test (selected)' if args.on == 'test' else 'training (trainable)'} difficulties, "
          f"{len({r['set_id'] for r in diff_rows if (r['selected'] if args.on == 'test' else r['trainable'])})} songs, "
          f"{n_obj} objects, "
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
    print(f"\nwrote {args.out / 'difficulties.csv'} and {args.out / obj_name}")


if __name__ == "__main__":
    main()
