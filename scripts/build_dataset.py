"""Build the v1.2 training data (roadmap step 8).

    python scripts/build_dataset.py            # labels, then audio features for every
                                               # song whose vocals are separated
    python scripts/build_dataset.py --follow   # keep going while separate_vocals.py runs
    python scripts/watch.py                    # live progress

Writes:
    data/processed/ticks/<set_id>/<difficulty>.npz   1/12-beat ticks + labels per difficulty
    data/processed/features/<song>.npy               (163, frames) float16 per song
    data/processed/v2_index.csv                      one row per difficulty: song, split
                                                     (train / val / test), stars, BPM, CS/AR/OD/HP

Train / validation is split by song (90/10 of the non-test songs, fixed by
a hash of the set id, so it never changes as data is added). Already-built
files are skipped; delete them to rebuild.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import tempfile
import time
import traceback
from pathlib import Path

import librosa
import numpy as np
import pandas as pd

from osu_mapper import iter_beatmaps
from osu_mapper.features import SR, audio_features, map_ticks
from osu_mapper.progress import PROGRESS_DIR, Progress
from osu_mapper.songs import PROCESSED, RAW, audio_of, list_songs, load_audio, song_key

TICKS = PROCESSED / "ticks"
INDEX = PROCESSED / "v2_index.csv"
VAL_SHARE = 0.10


# v1.5.2: sets always in val (held out from training), e.g. songs over 240 BPM,
# which val had none of: data/val_extra_sets.tsv, set_id<TAB>note per line.
def val_extra_ids() -> set[int]:
    path = PROCESSED.parent / "val_extra_sets.tsv"
    if not path.exists():
        return set()
    return {int(line.split("\t")[0]) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")}


_VAL_EXTRA: set[int] | None = None


def split_of(set_id: int, base_split: str) -> str:
    global _VAL_EXTRA
    if base_split == "test":
        return "test"
    if _VAL_EXTRA is None:
        _VAL_EXTRA = val_extra_ids()
    if int(set_id) in _VAL_EXTRA:
        return "val"
    h = int(hashlib.sha1(str(set_id).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "val" if h < VAL_SHARE else "train"


def diff_key(set_id: int, file: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(file).stem).strip("_")[:120]
    return f"{set_id}/{stem}"


def build_labels() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED / "difficulties.csv")
    df = df[df.trainable | (df.split == "test")]
    rows = []
    todo = df.groupby("set_id")
    with Progress("build_labels", total=len(df), note="1/12 ticks + labels per difficulty") as prog:
        for set_id, group in todo:
            osz = RAW / f"{set_id}.osz"
            maps = dict(iter_beatmaps(osz))
            for r in group.itertuples():
                key = diff_key(set_id, r.file)
                prog.start_item(key)
                try:
                    bm = maps[r.file]
                    path = TICKS / f"{key}.npz"
                    if path.exists():
                        with np.load(path) as z:
                            n_ticks, n_obj = len(z["time_ms"]), len(z["objects"])
                            off = int(z["off_grid"])
                    else:
                        td = map_ticks(bm)
                        if td is None:
                            raise ValueError("no objects or timing")
                        path.parent.mkdir(parents=True, exist_ok=True)
                        np.savez(path, **td.as_dict())
                        n_ticks, n_obj, off = len(td.time_ms), len(td.objects), td.off_grid
                    rows.append({
                        "diff_key": key, "song_key": song_key(set_id, audio_of(osz, r.file)),
                        "set_id": set_id, "file": r.file, "split": split_of(set_id, r.split),
                        "stars": r.stars, "bpm": r.main_bpm, "single_bpm": r.single_bpm,
                        "cs": r.cs, "ar": r.ar, "od": r.od,
                        "hp": bm.difficulty("HPDrainRate"),
                        "slider_multiplier": r.slider_multiplier,
                        "ticks": n_ticks, "objects": n_obj, "off_grid": off})
                    prog.done_item()
                except Exception as e:
                    prog.fail_item(f"{key}: {e!r}")
    index = pd.DataFrame(rows)
    index.to_csv(INDEX, index=False)
    return index


def separation_running() -> bool:
    import json
    p = PROGRESS_DIR / "separate_vocals.json"
    if not p.exists():
        return False
    s = json.loads(p.read_text())
    if s.get("finished"):
        return False
    try:
        os.kill(s["pid"], 0)
        return True
    except (ProcessLookupError, KeyError):
        return False


def build_features(follow: bool) -> None:
    songs = list_songs()
    todo = [s for s in songs if not s.features_path.exists()]
    with Progress("build_features", total=len(todo), skipped=len(songs) - len(todo),
                  note="mel + onset of mix and vocals" + (", following separation" if follow else "")) as prog, \
            tempfile.TemporaryDirectory() as tmp:
        while todo:
            ready = [s for s in todo if s.vocals_path.exists()]
            if not ready:
                if follow and separation_running():
                    prog.start_item("waiting for vocals ...")
                    time.sleep(10)
                    continue
                for s in todo:
                    prog.fail_item(f"{s.key}: no vocals file (run separate_vocals.py)")
                break
            for s in ready:
                prog.start_item(s.key)
                try:
                    src = Path(tmp) / f"in{Path(s.audio).suffix.lower() or '.mp3'}"
                    src.write_bytes(s.read_audio_bytes())
                    mix, _ = load_audio(src, sr=SR, mono=True)
                    vocals, _ = librosa.load(str(s.vocals_path), sr=SR, mono=True)
                    feats = audio_features(mix, vocals)
                    s.features_path.parent.mkdir(parents=True, exist_ok=True)
                    part = s.features_path.with_name(s.features_path.name + ".part.npy")
                    np.save(part, feats)
                    os.replace(part, s.features_path)
                    prog.done_item()
                except Exception as e:
                    prog.fail_item(f"{s.key}: {e!r}")
                    traceback.print_exc(file=sys.stdout)
                todo.remove(s)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--follow", action="store_true",
                    help="wait for separate_vocals.py and process songs as their vocals appear")
    ap.add_argument("--labels-only", action="store_true")
    args = ap.parse_args()
    index = build_labels()
    print(f"labels: {len(index)} difficulties "
          f"({index.split.value_counts().to_dict()}), "
          f"{index.objects.sum()} objects, {index.off_grid.sum()} off the 1/12 grid "
          f"({index.off_grid.sum() / max(index.objects.sum(), 1):.2%})", flush=True)
    if not args.labels_only:
        build_features(args.follow)
        n = sum(1 for _ in (PROCESSED / "features").rglob("*.npy"))
        print(f"features: {n} songs", flush=True)


if __name__ == "__main__":
    main()
