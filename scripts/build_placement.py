"""Build the placement training data (roadmap step 11, v1.4).

    python scripts/build_placement.py

Reads every difficulty in data/processed/v2_index.csv from its .osz and
writes data/processed/placement.npz:
    X        (objects, N_FEATURES) float32   rhythm + walk features per object, then
                                             (v1.6) audio_inputs from the song's cached features
    Y        (objects, 3) int64              distance bin, turn bin, slider-direction bin (-1: n/a)
    offsets  (difficulties + 1,)             object range of each difficulty
    diff_key, split, stars                   per difficulty
"""

from __future__ import annotations

import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from osu_mapper import Beatmap
from osu_mapper.placement import audio_inputs, encode_map, objects_from_beatmap
from osu_mapper.progress import Progress

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


def main() -> int:
    idx = pd.read_csv(PROCESSED / "v2_index.csv")
    Xs, Ys, keys, splits, stars, offsets = [], [], [], [], [], [0]
    no_audio = 0
    t0 = time.time()
    with Progress("build_placement", total=len(idx), note="moves per object, all difficulties") as prog:
        for r in idx.itertuples():
            prog.start_item(r.diff_key)
            try:
                with zipfile.ZipFile(ROOT / "data" / "raw" / f"{r.set_id}.osz") as zf:
                    bm = Beatmap.parse(zf.read(r.file).decode("utf-8-sig", "replace"))
                objs = objects_from_beatmap(bm)
                fpath = PROCESSED / "features" / f"{r.song_key}.npy"
                feats = np.load(fpath, mmap_mode="r") if fpath.exists() else None
                no_audio += feats is None
                audio = audio_inputs([o.time for o in objs], r.bpm, feats)
                X, Y = encode_map(objs, np.array([r.stars, r.cs, r.bpm, r.slider_multiplier]), audio)
            except Exception as e:  # noqa: BLE001  keep going, report
                prog.fail_item(f"{r.diff_key}: {e!r}")
                continue
            Xs.append(X); Ys.append(Y)
            keys.append(r.diff_key); splits.append(r.split); stars.append(r.stars)
            offsets.append(offsets[-1] + len(X))
            prog.done_item()
    X, Y = np.concatenate(Xs), np.concatenate(Ys)
    np.savez_compressed(PROCESSED / "placement.npz", X=X, Y=Y, offsets=np.array(offsets),
                        diff_key=np.array(keys), split=np.array(splits), stars=np.array(stars))
    sp = pd.Series(splits)
    print(f"{len(keys)} difficulties ({dict(sp.value_counts())}), {len(X)} objects, "
          f"{(Y[:, 1] >= 0).mean():.0%} with a turn, {(Y[:, 2] >= 0).mean():.0%} slider directions, "
          f"{no_audio} without cached audio, "
          f"{time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
