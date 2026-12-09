"""Pauses in steady rhythm (metrics.pause_stats), generated vs ranked, by population.

Generates each difficulty of a split at its star rating with the human map's
timing (so tempo detection doesn't get in the way), the rhythm model, the
placement model and the full star calibration, and compares its pauses per
minute with the human map's. Populations follow the play-test maps: slow
(<130 BPM), mid-high (130-170), fast (170-200), very fast (200+).

    python scripts/eval_pauses.py --split val
    python scripts/eval_pauses.py --split val --fast-train 30   # + 30 train difficulties at 200+ BPM, 6*+
    python scripts/eval_pauses.py --split test --tag v1.5-holes

Writes data/processed/pauses_<split>_<tag>.csv and prints a summary.
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from osu_mapper.audio import load  # noqa: E402
from osu_mapper.beatmap import Beatmap  # noqa: E402
from osu_mapper.generate import Settings, generate  # noqa: E402
from osu_mapper.metrics import swing_stats, map_stats, pause_stats  # noqa: E402
from osu_mapper.osz import extract_audio  # noqa: E402

from eval_v1 import oracle_timing  # noqa: E402

SHAPE = ("obj_per_beat", "quarter_share", "slider_share", "slider_quarter", "move_half", "move_beat", "turn_sharp", "turn_mean", "slider_turn", "spacing_consistency", "new_combo_share",
         "stream_turn_mean", "stream_turn_sharp", "stream_spacing", "after_slider_turn")
BANDS = [(0, 130, "slow <130"), (130, 170, "mid-high 130-170"), (170, 200, "fast 170-200"),
         (200, 400, "very fast 200+")]

_PMODEL = None


def aim_speed(bm) -> dict:
    """v1.6: rosu-pp's aim and speed stars (what the star rating is made of),
    and how evenly the difficulty is spread (metrics.swing_stats)."""
    import rosu_pp_py as rosu
    a = rosu.Difficulty().calculate(rosu.Beatmap(content=bm.write()))
    return {"aim": round(float(a.aim), 3), "speed": round(float(a.speed), 3),
            **{k: round(v, 4) for k, v in swing_stats(bm).items()}}


def _work(job):
    """Generate one map in a worker process (placement on the CPU)."""
    global _PMODEL
    import torch

    torch.set_num_threads(1)
    if _PMODEL is None:
        from osu_mapper.placement_infer import load_placement_model

        _PMODEL = load_placement_model()
    import osu_mapper.generate as G

    import osu_mapper.placement_infer as PI

    for name, value in job["overrides"].items():   # pi.NAME: placement_infer, else generate
        if name.startswith("pi."):
            setattr(PI, name[3:], value)
        else:
            setattr(G, name, value)
    timing, st, probs = job["timing"], job["settings"], job["probs"]
    with redirect_stdout(io.StringIO()):   # with the model's rhythm, generate doesn't use the audio
        res = generate(None, timing, st, audio_filename="audio", title="", artist="",
                       probs=probs, placement=_PMODEL)
    return {**job["row"], "gen_stars": round(res.stars, 3), "gen_objects": len(res.beatmap.hit_objects),
            "gen_scale": round(res.spacing_scale, 3), "gen_density_ratio": round(res.settings.density / st.density, 3),
            **{f"gen_{k}": v for k, v in aim_speed(res.beatmap).items()},
            **{f"gen_{k}": round(v, 3) for k, v in pause_stats(res.beatmap).items()},
            **{f"gen_{k}": round(v, 4) for k, v in map_stats(res.beatmap).items() if k in SHAPE},
            # v1.5.2: each note's tick and new-combo probability, to try combo cutoffs offline
            "gen_nc": ";".join(f"{n.tick}:{n.nc_prob:.3f}" for n in res.notes if n.nc_prob is not None)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=("val", "test"))
    ap.add_argument("--fast-train", type=int, default=0,
                    help="also this many train difficulties at 200+ BPM and 6*+ (few in val)")
    ap.add_argument("--min-stars", type=float, default=3.0)
    ap.add_argument("--max-stars", type=float, default=99.0)
    ap.add_argument("--model", default="main", help="rhythm model")
    ap.add_argument("--placement-model", help="models/placement/<name> (default: v1.6_tf_audio)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tag", default="now")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--every", type=int, default=1, help="only every n-th difficulty (quicker sweeps)")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                    help="override a generate.py constant, e.g. --set FILL_MIN=0.5 (None turns the fill off); pi.NAME for placement_infer")
    args = ap.parse_args()
    if args.placement_model:   # the workers read it (placement_infer.load_placement_model)
        os.environ["OSU_MAPPER_PLACEMENT"] = args.placement_model

    from osu_mapper.rhythm_infer import load_rhythm_model, predict_song
    from osu_mapper.songs import FEATURES

    d = pd.read_csv(ROOT / "data" / "processed" / "v2_index.csv")
    d = d[d.single_bpm]
    sel = d[(d.split == args.split) & (d.stars >= args.min_stars) & (d.stars < args.max_stars)]
    if args.fast_train:
        fast = d[(d.split == "train") & (d.bpm >= 200) & (d.stars >= 6)]
        sel = pd.concat([sel, fast.sample(min(args.fast_train, len(fast)), random_state=0)])
    if args.every > 1:
        sel = sel.iloc[::args.every]
    if args.limit:
        sel = sel.head(args.limit)
    overrides = {k: eval(v) for k, v in (x.split("=", 1) for x in args.set)}   # numbers, True/False, None
    model = load_rhythm_model(args.model)
    tmp = Path(tempfile.mkdtemp())
    jobs = []
    t0 = time.time()
    for r in sel.itertuples():
        osz = ROOT / "data" / "raw" / f"{r.set_id}.osz"
        with zipfile.ZipFile(osz) as zf:
            human = Beatmap.parse(zf.read(r.file).decode("utf-8-sig", "replace"))
        apath = tmp / f"{r.set_id}{Path(human.audio_filename).suffix.lower()}"
        if not apath.exists():
            extract_audio(osz, human.audio_filename, apath)
        timing = oracle_timing(human)
        st = Settings.for_stars(r.stars, bpm=timing.bpm, sv_from_bpm=True)
        feats = np.load(FEATURES / f"{r.song_key}.npy", mmap_mode="r")
        duration = (max(o.time for o in human.hit_objects) + 5000.0)
        try:
            duration = load(apath).duration_ms
        except Exception:
            pass
        probs = predict_song(model, feats, timing, duration, st)
        row = {"diff_key": r.diff_key, "split": r.split, "stars": r.stars, "bpm": round(timing.bpm, 2),
               "human_objects": len(human.hit_objects),
               **{f"human_{k}": v for k, v in aim_speed(human).items()},
               **{f"human_{k}": round(v, 3) for k, v in pause_stats(human).items()},
               **{f"human_{k}": round(v, 4) for k, v in map_stats(human).items() if k in SHAPE}}
        jobs.append({"overrides": overrides, "timing": timing, "settings": st, "probs": probs, "row": row})
    print(f"{len(jobs)} difficulties ready ({time.time() - t0:.0f} s); generating ...", flush=True)

    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        for i, row in enumerate(ex.map(_work, jobs), 1):
            rows.append(row)
            el = time.time() - t0
            print(f"[{i}/{len(jobs)}] {row['diff_key'][:60]:60s} {row['bpm']:6.1f} BPM {row['stars']:.2f}*  "
                  f"pauses/min human {row['human_pauses_per_min']:.1f} gen {row['gen_pauses_per_min']:.1f}",
                  flush=True)
    df = pd.DataFrame(rows)
    out = ROOT / "data" / "processed" / f"pauses_{args.split}_{args.tag}.csv"
    df.to_csv(out, index=False)
    print(summary(df))
    print(f"wrote {out} ({(time.time() - t0) / 60:.1f} min)")
    return 0


def summary(df: pd.DataFrame) -> str:
    lines = [f"{'population':18s} {'n':>4s}  {'human med':>9s} {'human p90':>9s}  {'gen med':>7s} {'gen mean':>8s}"
             f"  {'gen > human p90':>15s}  {'pockets h/g':>11s}  {'stars err':>9s}"]
    for lo, hi, name in BANDS + [(0, 400, "all")]:
        b = df[(df.bpm >= lo) & (df.bpm < hi)]
        if b.empty:
            continue
        p90 = b.human_pauses_per_min.quantile(0.9)
        lines.append(
            f"{name:18s} {len(b):4d}  {b.human_pauses_per_min.median():9.2f} {p90:9.2f}  "
            f"{b.gen_pauses_per_min.median():7.2f} {b.gen_pauses_per_min.mean():8.2f}  "
            f"{(b.gen_pauses_per_min > p90).mean():15.0%}  "
            f"{b.human_pockets_per_min.mean():5.2f}/{b.gen_pockets_per_min.mean():<5.2f}  "
            f"{(b.gen_stars - b.stars).abs().median():9.2f}")
    if "gen_quarter_share" in df:
        lines.append("")
        lines.append(f"{'population':18s} {'n':>4s}  {'objects gen/human':>17s}  {'1/4 share human':>15s} {'gen':>6s}"
                     f"  {'obj/beat human':>14s} {'gen':>6s}")
        for lo, hi, name in BANDS + [(0, 400, "all")]:
            b = df[(df.bpm >= lo) & (df.bpm < hi)]
            if b.empty:
                continue
            lines.append(f"{name:18s} {len(b):4d}  {(b.gen_objects / b.human_objects).median():17.2f}  "
                         f"{b.human_quarter_share.median():15.3f} {b.gen_quarter_share.median():6.3f}"
                         f"  {b.human_obj_per_beat.median():14.2f} {b.gen_obj_per_beat.median():6.2f}")
    return "\n".join(lines)


if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    raise SystemExit(main())
