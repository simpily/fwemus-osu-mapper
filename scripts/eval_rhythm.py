"""Evaluate trained rhythm models on the frozen test songs (roadmap step 9).

    python scripts/eval_rhythm.py main no_vocals

Uses the same 94 test difficulties and the same score as the step 6 v1
evaluation (rhythm F1 at +-20 ms against the human map, human map's timing).
The model's notes are picked three ways:
    human density   as many notes as the human map has (rhythm alone)
    v1 density      as many notes as v1 placed on that difficulty (a fair
                    head-to-head: same note count, only the choice differs)
    p > 0.5         the model's own density
Writes data/processed/eval_rhythm.csv and outputs/eval_rhythm_summary.txt.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from osu_mapper.dataset import RhythmDataset
from osu_mapper.metrics import rhythm_f1
from osu_mapper.rhythm_eval import pick_starts, predict_map
from osu_mapper.rhythm_model import RhythmConfig, RhythmModel

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


def load_model(name: str, device: str) -> RhythmModel:
    state = torch.load(ROOT / "models" / "rhythm" / name / "best.pt", map_location=device)
    model = RhythmModel(RhythmConfig(**state["config"])).to(device)
    model.load_state_dict(state["model"])
    return model.eval()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()

    index = pd.read_csv(PROCESSED / "v2_index.csv")
    diffs = pd.read_csv(PROCESSED / "difficulties.csv")[["set_id", "file", "version", "selected"]]
    test = index[index.split == "test"].merge(diffs, on=["set_id", "file"], how="left")
    v1 = pd.read_csv(PROCESSED / "eval_v1.csv")[["set_id", "version", "orc_f1_20", "orc_objects", "hh_f1_20"]]
    test = test.merge(v1, on=["set_id", "version"], how="left")
    ds = RhythmDataset("test", index=test.assign(split="test"))
    df = ds.df.copy()

    rows = [dict() for _ in range(len(df))]
    for i in range(len(df)):
        m = ds.maps[i]
        human = m["time_ms"][m["start"] > 0]
        span = (m["time_ms"] >= human[0] - 1) & (m["time_ms"] <= human[-1] + 1)
        for name, subs in (("every_beat", (0,)), ("every_half_beat", (0, 6))):
            t = m["time_ms"][span & np.isin(m["sub"], subs)]
            rows[i][f"{name}_f1"] = rhythm_f1(t, human, 20).f1
    for name in args.models:
        model = load_model(name, args.device)
        print(f"{name}: predicting {len(df)} test difficulties ...", flush=True)
        for i in range(len(df)):
            m = ds.maps[i]
            human = m["time_ms"][m["start"] > 0]
            p = predict_map(model, ds, i, args.device)["start"]
            r = rows[i]
            t = pick_starts(p, count=len(human))
            f = rhythm_f1(m["time_ms"][t], human, 20)
            r[f"{name}_f1"], r[f"{name}_precision"], r[f"{name}_recall"] = f.f1, f.precision, f.recall
            r[f"{name}_f1_50"] = rhythm_f1(m["time_ms"][t], human, 50).f1
            if not np.isnan(df.orc_objects[i]):
                t = pick_starts(p, count=int(df.orc_objects[i]))
                r[f"{name}_f1_v1count"] = rhythm_f1(m["time_ms"][t], human, 20).f1
            t = pick_starts(p, threshold=0.5)
            r[f"{name}_f1_p05"] = rhythm_f1(m["time_ms"][t], human, 20).f1
            r[f"{name}_density_p05"] = len(t) / len(human)
            got = np.zeros(len(p), bool)
            got[pick_starts(p, count=len(human))] = True
            for snap, subs in (("1/1", (0,)), ("1/2", (6,)), ("1/4", (3, 9)), ("1/3", (4, 8))):
                hum = np.isin(m["sub"], subs) & (m["start"] > 0)
                r[f"{name}_recall_{snap}"] = (hum & got).sum() / hum.sum() if hum.sum() else np.nan
    res = pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    res.to_csv(PROCESSED / "eval_rhythm.csv", index=False)

    sel = res[res.selected == True]  # noqa: E712  the 94 step-6 difficulties
    lines = [f"v1.2 rhythm models on the frozen test songs ({len(sel)} difficulties of 43 songs, "
             f"the step 6 set; human map's timing)", "",
             f"{'Rhythm F1 at +-20 ms':44s}{'median':>8s}{'mean':>8s}"]

    def line(label, col, data=sel):
        lines.append(f"  {label:42s}{data[col].median():8.3f}{data[col].mean():8.3f}")

    line("v1 (rules)", "orc_f1_20")
    line("note on every beat", "every_beat_f1")
    line("note on every half beat", "every_half_beat_f1")
    for name in args.models:
        line(f"{name}, human density", f"{name}_f1")
        line(f"{name}, v1's note count", f"{name}_f1_v1count")
        line(f"{name}, p > 0.5 (own density)", f"{name}_f1_p05")
    line("another human mapper (nearest diff)", "hh_f1_20")
    lines += ["", "Per snap recall (human density, mean)"]
    for name in args.models:
        lines.append(f"  {name:12s}" + "  ".join(
            f"{s} {sel[f'{name}_recall_{s}'].mean():.2f}" for s in ("1/1", "1/2", "1/4", "1/3")))
    lines += ["", "By star band (median F1, human density)"]
    bands = pd.cut(sel.stars, [0, 3.5, 4.5, 5.5, 10], labels=["<3.5", "3.5-4.5", "4.5-5.5", "5.5+"])
    hdr = f"  {'stars':10s}{'n':>4s}{'v1':>8s}" + "".join(f"{n[:12]:>14s}" for n in args.models)
    lines.append(hdr)
    for band, g in sel.groupby(bands, observed=True):
        lines.append(f"  {str(band):10s}{len(g):4d}{g.orc_f1_20.median():8.3f}" + "".join(
            f"{g[f'{n}_f1'].median():14.3f}" for n in args.models))
    if len(args.models) > 1:
        a, b = args.models[:2]
        d = sel[f"{a}_f1"] - sel[f"{b}_f1"]
        lines += ["", f"{a} vs {b}: {a} better on {(d > 0).sum()} of {len(d)} difficulties, "
                      f"mean difference {d.mean():+.3f}"]
    lines += ["", f"All {len(res)} test difficulties (2-7 stars), median F1 at human density: " + ", ".join(
        f"{n} {res[f'{n}_f1'].median():.3f}" for n in args.models)]
    text = "\n".join(lines)
    (ROOT / "outputs" / "eval_rhythm_summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
