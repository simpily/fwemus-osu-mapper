"""Step 6 (v1) and step 10 (v1.2): measure the generator against the ranked dataset.

For every selected human difficulty (osu!standard, 3-5.5 stars, single BPM)
generate a map for the same song at the same star rating, twice:
  - detected: timing from the audio (what a real user gets)
  - oracle:   the human map's own BPM + offset (isolates the rhythm,
              slider and placement rules from timing errors)
and compare with the human map. As a reference point, the human map is also
compared with the other human difficulty of the same set closest in stars
("human vs human": how much two human mappers' rhythms agree).

Usage:
    python scripts/eval_v1.py                 # all 94 (~15-20 min)
    python scripts/eval_v1.py --limit 5
    python scripts/eval_v1.py --rhythm model  # v1.2: the rhythm model (step 10)

Output: data/processed/eval_<v1|v1.2>.csv (one row per human difficulty) and a
summary in the terminal (also saved to outputs/eval_<v1|v1.2>_summary.txt; the
v1.2 one also shows v1's numbers on the same difficulties).
"""

from __future__ import annotations

import argparse
import io
import sys
import tempfile
import time
import zipfile
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

from osu_mapper import Beatmap
from osu_mapper.audio import TimingEstimate, estimate_timing, load
from osu_mapper.generate import Settings, generate
from osu_mapper.metrics import map_stats, rhythm_f1, wrap_ms
from osu_mapper.osz import extract_audio

ROOT = Path(__file__).resolve().parents[1]


def oracle_timing(bm: Beatmap) -> TimingEstimate:
    """The human map's timing as one BPM + offset: the section in play at
    mid-song (resets elsewhere can't be represented by one grid)."""
    idx = bm.timing()
    mid = bm.hit_objects[len(bm.hit_objects) // 2].time
    tp = idx.timing_point_at(mid)
    bl = idx.beat_length(tp)
    return TimingEstimate(bpm=60000.0 / bl, offset_ms=tp.time % bl, score=0.0)


def timing_error(bm: Beatmap, est: TimingEstimate) -> tuple[float, bool]:
    """Offset error at mid-song (ms) and whether the BPM matches up to x2."""
    idx = bm.timing()
    mid = bm.hit_objects[len(bm.hit_objects) // 2].time
    tp = idx.timing_point_at(mid)
    true_bl = idx.beat_length(tp)
    k = round((mid - est.offset_ms) / est.beat_length)
    err = wrap_ms(est.offset_ms + k * est.beat_length - tp.time, min(true_bl, est.beat_length))
    ratio = est.bpm / (60000.0 / true_bl)
    octave = 2 ** round(np.log2(ratio))
    return err, abs(ratio / octave - 1) < 3e-4


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only the first N sets")
    ap.add_argument("--rhythm", choices=("rules", "model"), default="rules")
    ap.add_argument("--model", default="main", help="rhythm model name")
    ap.add_argument("--placement", choices=("model", "rules"), default="model",
                    help="with --rhythm model: placement model (v1.4) or the random walk (v1.3)")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    ver = ("v1.4.5" if args.placement == "model" else "v1.3.1") if args.rhythm == "model" else "v1"
    args.out = args.out or ROOT / "data" / "processed" / f"eval_{ver}.csv"
    model = song_key = None
    if args.rhythm == "model":
        from osu_mapper.rhythm_infer import load_rhythm_model, predict_song
        from osu_mapper.songs import FEATURES

        model = load_rhythm_model(args.model)
        pmodel = None
        if args.placement == "model":
            from osu_mapper.placement_infer import load_placement_model

            pmodel = load_placement_model()
        song_key = pd.read_csv(ROOT / "data" / "processed" / "v2_index.csv").drop_duplicates(
            "set_id").set_index("set_id").song_key

    d = pd.read_csv(ROOT / "data" / "processed" / "difficulties.csv")
    sel = d[d.selected]
    sets = sel.set_id.drop_duplicates().tolist()
    if args.limit:
        sets = sets[:args.limit]
    rows = []
    t0 = time.time()
    tmp = Path(tempfile.mkdtemp())
    for si, sid in enumerate(sets, 1):
        osz = ROOT / "data" / "raw" / f"{sid}.osz"
        all_std = d[d.set_id == sid]
        with zipfile.ZipFile(osz) as zf:
            maps = {r.file: (r.stars, Beatmap.parse(zf.read(r.file).decode("utf-8-sig", "replace")))
                    for r in all_std.itertuples()}
        first = next(iter(maps.values()))[1]
        audio = load(extract_audio(osz, first.audio_filename,
                                   tmp / f"{sid}{Path(first.audio_filename).suffix.lower()}"))
        est = estimate_timing(audio)
        feats = np.load(FEATURES / f"{song_key[sid]}.npy", mmap_mode="r") if model else None
        for r in sel[sel.set_id == sid].itertuples():
            stars, human = maps[r.file]
            orc = oracle_timing(human)
            err, bpm_ok = timing_error(human, est)
            row = {"set_id": sid, "version": r.version, "target_stars": stars,
                   "human_bpm": round(orc.bpm, 3), "est_bpm": round(est.bpm, 3),
                   "bpm_ok": bpm_ok, "offset_err_ms": round(err, 1)}
            h_times = [o.time for o in human.hit_objects]
            for name, timing in (("det", est), ("orc", orc)):
                st = Settings.for_stars(stars, bpm=timing.bpm, sv_from_bpm=model is not None)
                probs = predict_song(model, feats, timing, audio.duration_ms, st) if model else None
                with redirect_stdout(io.StringIO()):
                    res = generate(audio, timing, st, audio_filename="audio", title="",
                                   artist="", probs=probs, placement=pmodel if model else None)
                g_times = [o.time for o in res.beatmap.hit_objects]
                for tol in (20, 50):
                    f = rhythm_f1(g_times, h_times, tol)
                    row[f"{name}_f1_{tol}"] = round(f.f1, 4)
                    if tol == 20:
                        row[f"{name}_precision"] = round(f.precision, 4)
                        row[f"{name}_recall"] = round(f.recall, 4)
                row[f"{name}_stars"] = round(res.stars, 3)
                for k, v in map_stats(res.beatmap).items():
                    row[f"{name}_{k}"] = v
            for k, v in map_stats(human).items():
                row[f"human_{k}"] = v
            # human vs the other human difficulty closest in stars
            others = [(abs(s - stars), f) for f, (s, _) in maps.items() if f != r.file]
            if others:
                _, of = min(others)
                o_stars, other = maps[of]
                f = rhythm_f1([o.time for o in other.hit_objects], h_times, 20)
                row["hh_f1_20"] = round(f.f1, 4)
                row["hh_other_stars"] = round(o_stars, 3)
            rows.append(row)
        el = time.time() - t0
        print(f"[{si}/{len(sets)}] {sid} {est.bpm:g} BPM  "
              f"det F1 {np.mean([x['det_f1_20'] for x in rows if x['set_id'] == sid]):.2f}  "
              f"orc F1 {np.mean([x['orc_f1_20'] for x in rows if x['set_id'] == sid]):.2f}  "
              f"({el / si * (len(sets) - si) / 60:.1f} min left)", flush=True)

    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    ref = ROOT / "data" / "processed" / "eval_v1.csv"
    summary = summarize(df, ver, pd.read_csv(ref) if ver != "v1" and ref.exists() else None)
    print(summary)
    out_txt = ROOT / "outputs" / f"eval_{ver}_summary.txt"
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text(summary)
    print(f"wrote {args.out} and {out_txt}")
    return 0


def summarize(df: pd.DataFrame, ver: str = "v1", ref: pd.DataFrame = None) -> str:
    on_beat = df.bpm_ok & (df.offset_err_ms.abs() <= 10)
    m = lambda c, s=df: f"{s[c].median():.2f}"  # noqa: E731
    if ref is not None:  # v1 on the same difficulties
        ref = df[["set_id", "version"]].merge(ref, on=["set_id", "version"], how="left")
        ref_on = ref[on_beat.to_numpy()]
    lines = [
        f"\n{ver} on {len(df)} human difficulties ({df.set_id.nunique()} songs)\n",
        "Timing (detected)",
        f"  BPM right (up to x2): {df.bpm_ok.mean():.0%}   on the beat within 10 ms: {on_beat.mean():.0%}",
        "",
        "Rhythm F1 vs the human map (median)      +-20 ms   +-50 ms   precision  recall",
        f"  {ver}, detected timing                    {m('det_f1_20')}      {m('det_f1_50')}      "
        f"{m('det_precision')}       {m('det_recall')}",
        f"  {ver}, detected timing, on-beat songs     {m('det_f1_20', df[on_beat])}      "
        f"{m('det_f1_50', df[on_beat])}",
        f"  {ver}, oracle timing                      {m('orc_f1_20')}      {m('orc_f1_50')}      "
        f"{m('orc_precision')}       {m('orc_recall')}",
        f"  human vs nearest other human diff      {m('hh_f1_20')}",
    ]
    if ref is not None:
        better = (df.det_f1_20.to_numpy() > ref.det_f1_20.to_numpy()).sum()
        lines += [
            f"  v1, detected timing                    {m('det_f1_20', ref)}      {m('det_f1_50', ref)}      "
            f"{m('det_precision', ref)}       {m('det_recall', ref)}",
            f"  v1, detected timing, on-beat songs     {m('det_f1_20', ref_on)}      {m('det_f1_50', ref_on)}",
            f"  v1, oracle timing                      {m('orc_f1_20', ref)}      {m('orc_f1_50', ref)}",
            f"  {ver} better than v1 (detected timing) on {better} of {len(df)} difficulties",
        ]
    lines += [
        "",
        "Star rating (detected timing)",
        f"  |generated - target|: median {(df.det_stars - df.target_stars).abs().median():.2f}, "
        f"within 0.15: {((df.det_stars - df.target_stars).abs() <= 0.15).mean():.0%}, "
        f"worst {(df.det_stars - df.target_stars).abs().max():.2f}",
        "",
        f"Map shape (median)            {ver}      human" + ("       v1" if ref is not None else ""),
    ]
    for k in ("obj_per_beat", "slider_share", "quarter_share", "new_combo_share", "half_beat_spacing"):
        lines.append(f"  {k:<26} {df['det_' + k].median():7.2f}  {df['human_' + k].median():7.2f}"
                     + (f"  {ref['det_' + k].median():7.2f}" if ref is not None else ""))
    lines += ["", f"Playability ({ver}, detected timing; totals over all maps / maps affected)",
              "  (close_overlaps also counts deliberate stacks, which human maps use a lot)"]
    for k in ("out_of_field", "time_overlaps", "off_grid", "close_overlaps"):
        lines.append(f"  {k:<16} {int(df['det_' + k].sum()):5d} / {int((df['det_' + k] > 0).sum())} maps"
                     f"    (human: {int(df['human_' + k].sum())} / {int((df['human_' + k] > 0).sum())})")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
