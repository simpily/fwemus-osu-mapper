"""Placement evaluation (roadmap step 11, v1.4).

Keeps each human map's rhythm (its objects' times, circle/slider, slider
lengths and new combos) and places those same notes again, so only the
positions differ:
    walk    v1.3's random walk (varied slider shapes)
    model   the placement model (v1.4), at --temperature
and compares cursor movement with the human map (metrics.placement_stats),
per star band. No star calibration (spacing scale 1).

Only maps whose timing fits one grid are used (v1.5.1), as the generator
makes: on maps with BPM changes or shifted sections the rhythm rebuilt on
one grid put 30% of notes on the wrong snap (val: 43 of 226 maps); --all
keeps them.

    python scripts/eval_placement.py --split val      # for tuning
    python scripts/eval_placement.py --split test     # the frozen test songs, once

Writes data/processed/eval_placement_<split>.csv and a summary
(outputs/eval_placement_<split>_summary.txt).
"""

from __future__ import annotations

import argparse
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from osu_mapper import Beatmap
from osu_mapper.audio import TimingEstimate
from osu_mapper.generate import Note, Settings, assign_combos_and_hitsounds, build_beatmap, place
from osu_mapper.metrics import map_stats
import osu_mapper.placement_infer as pinf
from osu_mapper.placement_infer import load_placement_model, place_with_model

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
KEYS = ("move_quarter", "move_half", "move_beat", "turn_sharp", "turn_straight", "turn_mean",
        "spacing_consistency", "slider_turn", "slider_bend", "after_slider_turn", "stream_spacing", "stream_turn_mean", "stream_turn_sharp", "out_of_field", "close_overlaps")


def human_notes(bm: Beatmap):
    """The human map's rhythm as generator notes on a 1/4 grid of its main
    timing section, and that timing."""
    idx = bm.timing()
    objs = [o for o in sorted(bm.hit_objects, key=lambda o: o.time) if not (o.is_spinner or o.is_hold)]
    tp = idx.timing_point_at(objs[len(objs) // 2].time)
    bl = idx.beat_length(tp)
    timing = TimingEstimate(bpm=60000 / bl, offset_ms=tp.time % bl, score=0.0)
    notes, last = [], -1
    for o in objs:
        tick = int(round((o.time - timing.offset_ms) / (bl / 4)))
        if tick <= last:
            continue
        n = Note(tick=tick, time=float(o.time), strength=1.0, new_combo=o.new_combo, nc_prob=0.5)
        if o.is_slider:
            n.slides = max(o.slides, 1)
            n.slider_beats = max(round(idx.slider_span_duration(o) / bl * 4) / 4, 0.25)
        notes.append(n)
        last = tick + int(n.slider_beats * n.slides * 4)
    return notes, timing


def one_grid(bm: Beatmap, tol_ms: float = 2.0) -> bool:
    """True if every timing section has the main section's beat length and
    starts on its 1/4 grid (within tol_ms), so one grid fits the whole map."""
    ti = bm.timing()
    objs = sorted(bm.hit_objects, key=lambda o: o.time)
    tp0 = ti.timing_point_at(objs[len(objs) // 2].time)
    bl0 = ti.beat_length(tp0)
    for tp in bm.uninherited_points:
        if abs(ti.beat_length(tp) - bl0) > 0.01:
            return False
        d = (tp.time - tp0.time) / (bl0 / 4)
        if abs(d - round(d)) * bl0 / 4 > tol_ms:
            return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--temperature", type=float, nargs="+", default=[1.0])
    ap.add_argument("--pull", type=float, nargs="+", default=None,
                    help="v1.4.2: SAME_PULL values to compare (default: the module's)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--model", nargs="+", default=["main"], help="one or more placement models")
    ap.add_argument("--all", action="store_true", help="also maps with several timing sections")
    args = ap.parse_args()
    idx = pd.read_csv(PROCESSED / "v2_index.csv")
    idx = idx[idx.split == args.split].reset_index(drop=True)
    if args.limit:
        idx = idx.head(args.limit)
    models = {m: load_placement_model(m) for m in args.model}
    pulls = args.pull or [pinf.SAME_PULL]
    tags = [(m, t, ("model" if len(models) == 1 else m.replace("/", "_")) + f"_t{t:g}"
             + (f"_p{pl:g}" if len(pulls) > 1 else ""), pl)
            for m in models for t in args.temperature for pl in pulls]
    rows, skipped = [], 0
    for k, r in enumerate(idx.itertuples(), 1):
        with zipfile.ZipFile(ROOT / "data" / "raw" / f"{r.set_id}.osz") as zf:
            bm = Beatmap.parse(zf.read(r.file).decode("utf-8-sig", "replace"))
        if not args.all and not one_grid(bm):
            skipped += 1
            continue
        notes, timing = human_notes(bm)
        st = replace(Settings.for_stars(r.stars, bpm=timing.bpm, sv_from_bpm=True), stars=r.stars,
                     cs=r.cs, slider_multiplier=r.slider_multiplier)
        row = {"diff_key": r.diff_key, "stars": r.stars, "objects": len(notes)}
        for name, v in map_stats(bm).items():
            if name in KEYS:
                row[f"human_{name}"] = v
        variants = [("walk", None, None, None)] + [(tag, t, m, pl) for m, t, tag, pl in tags]
        for name, temp, mname, pl in variants:
            ns = [replace(n, pos=(0.0, 0.0), curve=[], end_pos=(0.0, 0.0)) for n in notes]
            rng = np.random.default_rng(0)
            if temp is None:
                place(ns, st, timing, rng, 1.0, varied=True)
            else:
                pinf.TEMPERATURE = temp
                pinf.SAME_PULL = pl
                s = place_with_model(ns, st, rng, 1.0, models[mname], timing.bpm)
                row[f"{name}_fallback"] = s["fallback"] / max(len(ns), 1)
            gen = build_beatmap(ns, timing, st, audio_filename="audio", title="", artist="")
            for key, v in map_stats(gen).items():
                if key in KEYS:
                    row[f"{name}_{key}"] = v
        rows.append(row)
        if k % 10 == 0:
            print(f"{k}/{len(idx)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(PROCESSED / f"eval_placement_{args.split}.csv", index=False)
    names = ["human", "walk"] + [tag for _, _, tag, _ in tags]
    lines = [f"Placement on the {args.split} difficulties ({len(df)}"
             + (f"; {skipped} with several timing sections skipped" if skipped else "")
             + "), same rhythm as the human map; median",
             f"{'':22s}" + "".join(f"{n:>13s}" for n in names)]
    for key in KEYS:
        lines.append(f"  {key:20s}" + "".join(
            f"{df[f'{n}_{key}'].median():13.2f}" if key not in ("out_of_field", "close_overlaps")
            else f"{df[f'{n}_{key}'].sum():13.0f}" for n in names))
    for _, _, tag, _ in tags:
        lines.append(f"  fallback to rules ({tag}): {df[f'{tag}_fallback'].mean():.1%} of notes")
    lines += ["", "half-beat move (median px) by star band"]
    bands = pd.cut(df.stars, [0, 3, 4, 5, 6, 10])
    lines.append(f"  {'stars':10s}{'n':>4s}" + "".join(f"{n:>13s}" for n in names))
    for band, g in df.groupby(bands, observed=True):
        lines.append(f"  {str(band):10s}{len(g):4d}" + "".join(f"{g[f'{n}_move_half'].median():13.1f}" for n in names))
    lines += ["", "turns by star band (share over 120 degrees)"]
    for band, g in df.groupby(bands, observed=True):
        lines.append(f"  {str(band):10s}{len(g):4d}" + "".join(f"{g[f'{n}_turn_sharp'].median():13.2f}" for n in names))
    text = "\n".join(lines)
    (ROOT / "outputs" / f"eval_placement_{args.split}_summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
