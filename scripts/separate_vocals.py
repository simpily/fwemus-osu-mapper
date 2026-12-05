"""Separate the vocals of every v1.2 song with Demucs (roadmap step 8).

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

from osu_mapper.progress import Progress
from osu_mapper.songs import list_songs
from osu_mapper.vocals import OUT_SR, load_demucs, pick_device, separate, write_ogg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="only the first N songs still to do")
    ap.add_argument("--device", default="auto", help="auto / mps / cuda / cpu")
    ap.add_argument("--model", default="htdemucs")
    args = ap.parse_args()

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
    model = load_demucs(device, args.model)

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
