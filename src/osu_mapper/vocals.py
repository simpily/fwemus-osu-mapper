"""Vocal separation with Demucs (htdemucs), shared by the step 8 dataset
script and the v1.2 generator."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # CPU for any op MPS lacks

import librosa
import numpy as np
import soundfile as sf
import torch

from .songs import load_audio

OUT_SR = 22050


def pick_device(name: str = "auto") -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_demucs(device: str, name: str = "htdemucs"):
    from demucs.pretrained import get_model

    return get_model(name).to(device).eval()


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
