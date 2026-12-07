"""Tempo dataset (v1.5): one row per ranked set with its human timing, plus
the onset envelopes the timing code works on, cached once per song.

For every .osz in data/raw: the osu!standard difficulty with the most objects
gives the label (main BPM, the beat at mid-song, and the timing points in
play); the audio is loaded once (audio.load) and its onset envelope, low
(kick/bass) envelope and loudness are saved to data/processed/tempo/<set_id>.npz.

Split by song: test = the frozen test sets (data/test_sets.tsv), val = the
rhythm model's val songs (v2_index.csv), train = the rest (including sets
downloaded after the v1.2 dataset, e.g. the v1.5 fast maps), minus any
re-upload of a test or val song.

    python scripts/build_tempo.py            # ~10 min with 8 workers
    python scripts/build_tempo.py --limit 20

Writes data/processed/tempo_index.csv.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from osu_mapper import Beatmap  # noqa: E402
from osu_mapper.audio import load  # noqa: E402
from osu_mapper.osz import extract_audio  # noqa: E402

OUT = ROOT / "data" / "processed" / "tempo"


def label(osz: Path) -> dict | None:
    best = None
    with zipfile.ZipFile(osz) as zf:
        for name in zf.namelist():
            if not name.lower().endswith(".osu"):
                continue
            try:
                bm = Beatmap.parse(zf.read(name).decode("utf-8-sig", "replace"))
            except Exception:
                continue
            if str(bm.kv.get("General", {}).get("Mode", "0")).strip() != "0" or len(bm.hit_objects) < 50:
                continue
            if best is None or len(bm.hit_objects) > len(best.hit_objects):
                best = bm
    if best is None:
        return None
    idx = best.timing()
    objs = sorted(best.hit_objects, key=lambda o: o.time)
    first, last = objs[0].time, best.last_end_time
    mid = objs[len(objs) // 2].time
    tp = idx.timing_point_at(mid)
    bl = idx.beat_length(tp)
    # uninherited points in play: their times and beat lengths (for drift)
    pts = [(p.time, idx.beat_length(p)) for p in idx.sections if p.time <= last]
    return {"artist": best.artist, "title": best.title, "audio": best.audio_filename,
            "bpm": round(best.main_bpm, 4), "mid_bpm": round(60000.0 / bl, 4),
            "offset_ms": round(tp.time % bl, 2), "single_bpm": best.is_single_bpm(fold_octaves=False),
            "single_bpm_folded": best.is_single_bpm(), "first_ms": first, "last_ms": last,
            "points": ";".join(f"{t:.1f}:{b:.4f}" for t, b in pts)}


def work(osz: str) -> dict | None:
    osz = Path(osz)
    sid = int(osz.stem)
    try:
        lab = label(osz)
        if lab is None:
            return None
        cache = OUT / f"{sid}.npz"
        if not cache.exists():
            with tempfile.TemporaryDirectory() as tmp:
                a = extract_audio(osz, lab["audio"], Path(tmp) / f"a{Path(lab['audio']).suffix.lower()}")
                audio = load(a)
            np.savez_compressed(cache, env=audio.onset_env.astype(np.float32),
                                low=audio.low_env.astype(np.float32),
                                rms=audio.rms_db.astype(np.float32),
                                duration_ms=np.float64(audio.duration_ms))
        return {"set_id": sid, **{k: v for k, v in lab.items() if k != "audio"}}
    except Exception as e:  # damaged audio etc.
        print(f"  {sid}: skipped ({type(e).__name__}: {e})", flush=True)
        return None


def song_key(artist: str, title: str) -> str:
    from download_maps import song_key as k
    return k(artist or "", title or "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(str(p) for p in (ROOT / "data" / "raw").glob("*.osz"))
    if args.limit:
        files = files[:args.limit]
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        for i, r in enumerate(ex.map(work, files, chunksize=2), 1):
            if r:
                rows.append(r)
            if i % 10 == 0 or i == len(files):
                el = time.time() - t0
                print(f"[{i}/{len(files)}] {len(rows)} songs  ({el / i * (len(files) - i) / 60:.1f} min left)",
                      flush=True)
    df = pd.DataFrame(rows)

    test_ids, val_ids = set(), set()
    for line in (ROOT / "data" / "test_sets.tsv").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            test_ids.add(int(line.split("\t")[0]))
    v2 = pd.read_csv(ROOT / "data" / "processed" / "v2_index.csv")
    val_ids = set(v2[v2.split == "val"].set_id)
    df["key"] = [song_key(a, t) for a, t in zip(df.artist, df.title)]
    df["split"] = np.where(df.set_id.isin(test_ids), "test", np.where(df.set_id.isin(val_ids), "val", "train"))
    held = set(df.key[df.split != "train"])
    dup = (df.split == "train") & df.key.isin(held)
    df = df[~dup]
    out = ROOT / "data" / "processed" / "tempo_index.csv"
    df.to_csv(out, index=False)
    print(df.split.value_counts().to_string())
    print(f"dropped {dup.sum()} train re-uploads of test/val songs; wrote {out} ({(time.time() - t0) / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
