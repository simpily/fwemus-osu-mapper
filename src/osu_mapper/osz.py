"""Read and write .osz beatmapset archives (they are plain zip files)."""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Iterator, Union

from .beatmap import Beatmap


def iter_beatmaps(osz_path: Union[str, Path]) -> Iterator[tuple[str, Beatmap]]:
    """Yield (filename, Beatmap) for every .osu difficulty inside an .osz."""
    with zipfile.ZipFile(osz_path) as zf:
        for name in zf.namelist():
            if name.lower().endswith(".osu"):
                text = zf.read(name).decode("utf-8-sig", errors="replace")
                yield name, Beatmap.parse(text)


def extract_audio(osz_path: Union[str, Path], audio_filename: str, dest: Union[str, Path]) -> Path:
    """Extract the audio file a beatmap points to (case-insensitive match)."""
    dest = Path(dest)
    with zipfile.ZipFile(osz_path) as zf:
        for name in zf.namelist():
            if name.lower() == audio_filename.lower():
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(zf.read(name))
                return dest
    raise FileNotFoundError(f"{audio_filename} not in {osz_path}")


def write_osz(out_path: Union[str, Path], beatmaps: dict[str, Beatmap],
              extra_files: dict[str, Union[str, Path]]) -> Path:
    """Build an .osz: beatmaps maps archive name -> Beatmap, extra_files maps
    archive name -> local file (audio, background). Double-click to import."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, bm in beatmaps.items():
            zf.writestr(name, bm.write())
        for name, path in extra_files.items():
            zf.write(path, name)
    return out_path
