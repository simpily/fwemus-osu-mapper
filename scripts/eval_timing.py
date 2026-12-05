"""Compare estimated BPM + offset with ranked maps' timing points.

For every set with a selected difficulty (data/processed/difficulties.csv),
extract its audio, estimate timing, and compare with the map's own timing at
25%, 50% and 75% of the song:
  - bpm: exact (within 0.05 BPM), or equal up to x2 / x1/2 ("octave")
  - offset error: estimated beat minus the nearest true beat, in ms, using
    the true timing section active at that moment (so mid-song resets count)

Usage:
    python scripts/eval_timing.py                 # all selected sets
    python scripts/eval_timing.py --limit 10 --bias -5
"""

from __future__ import annotations

import argparse
import math
import statistics
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

from osu_mapper import Beatmap
from osu_mapper.audio import estimate_timing, load
from osu_mapper.osz import extract_audio

ROOT = Path(__file__).resolve().parents[1]


def wrap(x: float, period: float) -> float:
    return (x + period / 2) % period - period / 2


def compare(bm: Beatmap, est, duration_ms: float) -> dict:
    idx = bm.timing()
    true_bpm = bm.main_bpm
    ratio = est.bpm / true_bpm
    octave = 2 ** round(math.log2(ratio))
    exact = abs(est.bpm - true_bpm) < 0.05
    octave_ok = abs(ratio / octave - 1) < 0.05 / true_bpm
    errs = []
    start = bm.hit_objects[0].time
    end = bm.last_end_time
    for frac in (0.25, 0.5, 0.75):
        t = start + frac * (end - start)
        tp = idx.timing_point_at(t)
        true_bl = idx.beat_length(tp)
        # estimated beat nearest to t
        k = round((t - est.offset_ms) / est.beat_length)
        t_est = est.offset_ms + k * est.beat_length
        # compare against the finer of the two grids (octave errors aside)
        period = min(true_bl, est.beat_length)
        errs.append(wrap(t_est - tp.time, period))
    return {"true_bpm": true_bpm, "est_bpm": round(est.bpm, 3), "exact": exact,
            "octave_ok": octave_ok, "err25": errs[0], "err50": errs[1], "err75": errs[2],
            "score": round(est.score, 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bias", type=float, default=None, help="override OFFSET_BIAS_MS")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "processed" / "timing_eval.csv")
    args = ap.parse_args()

    d = pd.read_csv(ROOT / "data" / "processed" / "difficulties.csv")
    sel = d[d.selected].sort_values("stars").drop_duplicates("set_id")
    if args.limit:
        sel = sel.head(args.limit)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, r in enumerate(sel.itertuples(), 1):
            osz = ROOT / "data" / "raw" / f"{r.set_id}.osz"
            with zipfile.ZipFile(osz) as zf:
                bm = Beatmap.parse(zf.read(r.file).decode("utf-8-sig", "replace"))
            audio_path = extract_audio(osz, bm.audio_filename,
                                       Path(tmp) / f"{r.set_id}{Path(bm.audio_filename).suffix}")
            audio = load(audio_path)
            est = (estimate_timing(audio) if args.bias is None
                   else estimate_timing(audio, offset_bias_ms=args.bias))
            row = {"set_id": r.set_id, "title": r.title, "ext": Path(bm.audio_filename).suffix.lower(),
                   **compare(bm, est, audio.duration_ms)}
            rows.append(row)
            print(f"[{i}/{len(sel)}] {r.set_id} true {row['true_bpm']:7.2f}  est {row['est_bpm']:7.2f}"
                  f"  {'exact ' if row['exact'] else 'octave' if row['octave_ok'] else 'WRONG '}"
                  f"  offset err {row['err25']:6.1f} {row['err50']:6.1f} {row['err75']:6.1f} ms")
    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    ok = df[df.exact | df.octave_ok]
    errs = pd.concat([ok.err25, ok.err50, ok.err75])
    print(f"\n{len(df)} songs: BPM exact {df.exact.sum()}, octave-equivalent "
          f"{(df.octave_ok & ~df.exact).sum()}, wrong {(~(df.exact | df.octave_ok)).sum()}")
    if len(errs):
        print(f"offset error where BPM is right ({len(ok)} songs, 3 points each): "
              f"median {errs.median():+.1f} ms (bias), median |err| {errs.abs().median():.1f} ms, "
              f"within 5 ms {100 * (errs.abs() <= 5).mean():.0f}%, "
              f"within 10 ms {100 * (errs.abs() <= 10).mean():.0f}%")
        good = ok[(ok[["err25", "err50", "err75"]].abs().max(axis=1) <= 10)]
        print(f"songs fully usable (BPM right, all three points within 10 ms): "
              f"{len(good)}/{len(df)}")
    if len(errs):
        by_ext = ok.assign(err=ok[["err25", "err50", "err75"]].median(axis=1)).groupby("ext").err
        print("median offset error by audio format:",
              {k: f"{v:+.1f} ms (n={n})" for (k, v), n in zip(by_ext.median().items(), by_ext.size())})
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
