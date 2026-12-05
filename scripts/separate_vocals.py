"""Separate the vocals of every v2 song with Demucs (roadmap step 8).

    python scripts/separate_vocals.py              # all songs; resumes where it stopped
    python scripts/separate_vocals.py --limit 3    # a quick test
    python scripts/watch.py                        # live progress, in another terminal

Writes data/processed/stems/<set_id>/<audio>.vocals.ogg (mono, 22050 Hz,
the sample rate the features use). Songs that already have a vocals file are
skipped, so the script can be stopped and restarted at any time.

Model: htdemucs (Demucs v4, hybrid transformer), run on the Apple GPU (MPS)
when available. The first run downloads its weights (~80 MB) once.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # CPU for any op MPS lacks

import librosa
import numpy as np
import soundfile as sf
import torch

from osu_mapper.progress import Progress
from osu_mapper.songs import list_songs, load_audio

OUT_SR = 22050


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def separate(model, path: Path, device: str) -> np.ndarray:
    """Vocals of an audio file, mono float32 at OUT_SR."""
    from demucs.apply import apply_model

    y, _ = load_audio(path, sr=model.samplerate, mono=False)
    if y.ndim == 1:
        y = np.stack([y, y])
    y = y[:model.audio_channels]
    wav = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    with torch.no_grad():
        out = apply_model(model, ((wav - mean) / std)[None], device=device,
                          split=True, overlap=0.25, shifts=0, progress=False)[0]
    vocals = out[model.sources.index("vocals")] * std + mean
    mono = vocals.mean(0).cpu().numpy()
    return librosa.resample(mono, orig_sr=model.samplerate, target_sr=OUT_SR).astype(np.float32)


def write_ogg(path: Path, y: np.ndarray) -> None:
    # In small blocks: libsndfile 1.2.2 segfaults writing a whole song of
    # Vorbis in one call
    with sf.SoundFile(path, "w", OUT_SR, 1, format="OGG", subtype="VORBIS") as f:
        for i in range(0, len(y), 4096):
            f.write(y[i:i + 4096])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="only the first N songs still to do")
    ap.add_argument("--device", default="auto", help="auto / mps / cuda / cpu")
    ap.add_argument("--model", default="htdemucs")
    args = ap.parse_args()

    from demucs.pretrained import get_model

    songs = list_songs()
    todo = [s for s in songs if not s.vocals_path.exists()]
    skipped = len(songs) - len(todo)
    if args.limit:
        todo = todo[:args.limit]
    device = pick_device(args.device)
    print(f"{len(songs)} songs, {skipped} already separated, {len(todo)} to do on {device}",
          flush=True)
    if not todo:
        return
    model = get_model(args.model).to(device).eval()

    with Progress("separate_vocals", total=len(todo), skipped=skipped,
                  note=f"Demucs {args.model} on {device}") as prog, \
            tempfile.TemporaryDirectory() as tmp:
        for s in todo:
            prog.start_item(s.key)
            t0 = time.time()
            try:
                src = Path(tmp) / f"in{Path(s.audio).suffix.lower() or '.mp3'}"
                src.write_bytes(s.read_audio_bytes())
                vocals = separate(model, src, device)
                s.vocals_path.parent.mkdir(parents=True, exist_ok=True)
                part = s.vocals_path.with_name(s.vocals_path.name + ".part")
                write_ogg(part, vocals)
                os.replace(part, s.vocals_path)
                prog.done_item()
                print(f"ok   {s.key}  {len(vocals) / OUT_SR:.0f} s audio in {time.time() - t0:.1f} s",
                      flush=True)
            except Exception as e:  # keep going; the song is retried on the next run
                prog.fail_item(f"{s.key}: {e!r}")
                print(f"FAIL {s.key}: {e!r}", flush=True)
                traceback.print_exc(file=sys.stdout)
    print("done", flush=True)


if __name__ == "__main__":
    main()
