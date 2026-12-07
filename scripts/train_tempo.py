"""Train the learned tempo and beat-phase choice (v1.5; osu_mapper.tempo).

Needs data/processed/tempo_index.csv and the envelopes from build_tempo.py.
Candidate features are computed once per song and cached in
data/processed/tempo_candidates.csv (--rebuild to redo).

    python scripts/train_tempo.py                 # train on train + val, report them
    python scripts/train_tempo.py --test          # also report the frozen test songs (once)

Settings were chosen by 5-fold cross-validation over train + val songs
(v1.5, 524 songs): tempo, gradient boosting with songs under 120 or over
240 BPM weighted 3x (rarer, and the 120-240 fold always gets them wrong):
92.0% right vs 85.1% for the v1 rule (weights 1/2/3/5: 91.2/91.4/91.8/92.0%);
beat phase, logistic regression: 96.9% vs 94.8% always on the beat.

Compares with the v1 rule (audio.estimate_timing: fold into 120-240 BPM, the
grid's best offset) and saves models/tempo/main.joblib.
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

from osu_mapper.audio import OFFSET_BIAS_MS  # noqa: E402
from osu_mapper.tempo import (FEATURES, MATCH, PHASE_FEATURES, Envelopes, TempoModel,  # noqa: E402
                              candidates, phase_features)

CACHE = ROOT / "data" / "processed" / "tempo_candidates.csv"
RARE_WEIGHT = 3.0   # songs under 120 or over 240 BPM


def wrap(x, period):
    return (x + period / 2) % period - period / 2


def song_rows(r) -> list[dict]:
    e = Envelopes.load(ROOT / "data" / "processed" / "tempo" / f"{r['set_id']}.npz")
    rows, raw = candidates(e)
    out = []
    for c in rows:
        bl = 60000.0 / c["bpm"]
        off_human = r["offset_ms"]
        d0 = wrap(off_human - (c["offset"] + OFFSET_BIAS_MS), bl)
        d1 = wrap(off_human - (c["offset"] + bl / 2 + OFFSET_BIAS_MS), bl)
        right = abs(c["bpm"] / r["bpm"] - 1) < MATCH
        row = {"set_id": r["set_id"], "split": r["split"], "human_bpm": r["bpm"], "raw_bpm": raw[1],
               "label": int(right), "exact": int(abs(c["bpm"] - r["bpm"]) < 0.05),
               "err_beat": d0, "err_half": d1, **c}
        if right:   # beat phase is only defined on the right tempo
            row.update({f"ph_{k}": v for k, v in phase_features(e, c["bpm"], c["offset"]).items()})
        out.append(row)
    return out


def build(index: pd.DataFrame, workers: int) -> pd.DataFrame:
    rows, t0 = [], time.time()
    recs = index.to_dict("records")
    with ProcessPoolExecutor(workers) as ex:
        for i, rs in enumerate(ex.map(song_rows, recs, chunksize=2), 1):
            rows += rs
            if i % 25 == 0 or i == len(recs):
                print(f"[{i}/{len(recs)}] candidates  ({(time.time() - t0) / i * (len(recs) - i) / 60:.1f} min left)",
                      flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(CACHE, index=False)
    return df


def v1_choice(g: pd.DataFrame) -> pd.Series:
    """audio.estimate_timing's rule: the raw grid folded into 120-240."""
    g = g[(g.bpm >= 120) & (g.bpm < 240) & (g.bpm_mult == 1.0)]
    return g.iloc[0] if len(g) else None


def report(df: pd.DataFrame, model: TempoModel, split: str) -> str:
    d = df[df.split == split]
    lines, n = [], d.set_id.nunique()
    res = {"v1": [0, 0, 0, 0], "learned": [0, 0, 0, 0]}   # bpm right, exact, on beat 10 ms, phase right
    for sid, g in d.groupby("set_id"):
        X = g[FEATURES].to_numpy(float)
        picks = {"v1": v1_choice(g), "learned": g.iloc[int(np.argmax(model.tempo_clf.predict_proba(X)[:, 1]))]}
        for name, c in picks.items():
            if c is None or not c.label:
                continue
            res[name][0] += 1
            res[name][1] += int(c.exact)
            half = False
            if name == "learned":
                f = np.array([[c[f"ph_{k}"] for k in PHASE_FEATURES]])
                half = model.phase_clf.predict_proba(f)[0, 1] > 0.5
            err = c.err_half if half else c.err_beat
            res[name][2] += int(abs(err) <= 10)
            res[name][3] += int(abs(err) <= abs(c.err_half if not half else c.err_beat))
    for name, (ok, ex, on, ph) in res.items():
        lines.append(f"  {name:8s} BPM right {ok}/{n} ({ok / n:.0%}), exact {ex}/{n}, "
                     f"beat within 10 ms {on}/{n} ({on / n:.0%}), phase right {ph}/{ok}")
    return f"{split} ({n} songs)\n" + "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--test", action="store_true", help="also report the test songs")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    index = pd.read_csv(ROOT / "data" / "processed" / "tempo_index.csv")
    index = index[index.single_bpm_folded]
    df = pd.read_csv(CACHE) if CACHE.exists() and not args.rebuild else build(index, args.workers)

    tr = df[df.split != "test"]
    covered = tr.groupby("set_id").label.max()
    print(f"train songs {tr.set_id.nunique()}, right tempo among the candidates: {covered.mean():.1%}")
    tempo = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                           l2_regularization=1.0, random_state=0)
    rare = ((tr.human_bpm <= 120) | (tr.human_bpm > 240)).to_numpy()
    tempo.fit(tr[FEATURES].to_numpy(float), tr.label.to_numpy(), sample_weight=np.where(rare, RARE_WEIGHT, 1.0))
    ph = tr[tr.label == 1].dropna(subset=[f"ph_{k}" for k in PHASE_FEATURES])
    y_half = (ph.err_half.abs() < ph.err_beat.abs()).astype(int)
    print(f"phase training songs {len(ph)}, half a beat out on the grid's best offset: {y_half.mean():.1%}")
    phase = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
    phase.fit(ph[[f"ph_{k}" for k in PHASE_FEATURES]].to_numpy(float), y_half.to_numpy())
    model = TempoModel(tempo, phase)
    print(report(df, model, "train"))
    print(report(df, model, "val"))
    print("(train and val are training data now: see the docstring for cross-validated numbers)")
    if args.test:
        print(report(df, model, "test"))
    model.save()
    print("saved models/tempo/main.joblib")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
