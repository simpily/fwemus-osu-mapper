"""The songs that v1.2 uses: one entry per distinct audio file.

A "song" is a (beatmapset, audio file) pair. Nearly every set has a single
audio file; a few use different audio per difficulty, and those count as
separate songs. Songs come from data/processed/difficulties.csv (built by
scripts/snap_stats.py): every set with a trainable difficulty or a test
difficulty, plus the baseline song in data/baseline/.
"""

from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
BASELINE = ROOT / "data" / "baseline"
STEMS = PROCESSED / "stems"
FEATURES = PROCESSED / "features"


@dataclass(frozen=True)
class Song:
    key: str                  # "<set_id>/<audio file stem>" or "baseline/<name>"
    set_id: Optional[int]     # None for the baseline song
    split: str                # train / test / baseline
    audio: str                # audio file name inside the .osz, or a local path
    osz: Optional[Path]

    @property
    def vocals_path(self) -> Path:
        return STEMS / f"{self.key}.vocals.ogg"

    @property
    def features_path(self) -> Path:
        return FEATURES / f"{self.key}.npy"

    def read_audio_bytes(self) -> bytes:
        if self.osz is None:
            return Path(self.audio).read_bytes()
        with zipfile.ZipFile(self.osz) as zf:
            for name in zf.namelist():
                if name.lower() == self.audio.lower():
                    return zf.read(name)
        raise FileNotFoundError(f"{self.audio} not in {self.osz}")


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).stem).strip("_") or "audio"


def audio_of(osz: Path, osu_file: str) -> str:
    with zipfile.ZipFile(osz) as zf:
        text = zf.read(osu_file).decode("utf-8-sig", errors="replace")
    m = re.search(r"^\s*AudioFilename\s*:\s*(.+?)\s*$", text, re.MULTILINE)
    return m.group(1) if m else ""


def song_key(set_id: int, audio: str) -> str:
    return f"{set_id}/{_safe(audio)}"


def list_songs(include_baseline: bool = True) -> list[Song]:
    """Songs of all trainable and test difficulties, test songs first."""
    import pandas as pd

    df = pd.read_csv(PROCESSED / "difficulties.csv")
    df = df[df.trainable | (df.split == "test")]
    seen: dict[str, Song] = {}
    for row in df.itertuples():
        osz = RAW / f"{row.set_id}.osz"
        audio = audio_of(osz, row.file)
        if not audio:
            continue
        key = song_key(row.set_id, audio)
        if key not in seen:
            seen[key] = Song(key, int(row.set_id), row.split, audio, osz)
    songs = sorted(seen.values(), key=lambda s: (s.split != "test", s.key))
    if include_baseline:
        for p in sorted(BASELINE.glob("*")):
            if p.suffix.lower() in (".mp3", ".ogg", ".wav", ".flac"):
                songs.insert(0, Song(f"baseline/{_safe(p.name)}", None, "baseline", str(p), None))
    return songs


def load_audio(path, sr: int, mono: bool = True):
    """librosa.load, falling back to ffmpeg for files libsndfile can't read
    (e.g. an mp3 with a damaged frame partway through). Returns (y, sr)."""
    import shutil
    import subprocess
    import tempfile

    import librosa

    try:
        return librosa.load(str(path), sr=sr, mono=mono)
    except Exception:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "decoded.wav"
            subprocess.run([ffmpeg, "-v", "error", "-err_detect", "ignore_err", "-i", str(path),
                            "-ar", str(sr), str(wav)], check=True, capture_output=True)
            return librosa.load(str(wav), sr=sr, mono=mono)
