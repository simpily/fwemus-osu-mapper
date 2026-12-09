"""Run a trained rhythm model on any song (roadmap step 10).

    model = load_rhythm_model("main")
    feats = song_features("song.mp3", use_vocals=model.cfg.use_vocals)
    probs = predict_song(model, feats, timing, duration_ms, settings)

The song gets the same audio features as the training data (mix + Demucs
vocals), and a 1/12-beat tick grid from the detected (or given) timing,
starting at the first beat after 0 ms, so that every third tick is a tick of
the v1 generator's 1/4 grid.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch

from .dataset import COND_SCALE, WINDOW, window_item
from .features import SR, TICKS_PER_BEAT, audio_features
from .rhythm_eval import predict_ticks
from .rhythm_model import RhythmConfig, RhythmModel
from .songs import load_audio
from .vocals import load_demucs, pick_device, separate

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models" / "rhythm"


@dataclass
class TickProbs:
    """Per 1/12-beat tick: time and the model's probabilities."""
    time_ms: np.ndarray
    start: np.ndarray
    kind: np.ndarray        # (n, 3) circle / slider / spinner
    end: np.ndarray
    new_combo: np.ndarray
    audio: Optional[np.ndarray] = None   # v1.6: the song's audio_features, for placement


def load_rhythm_model(name: str = "main", device: Optional[str] = None) -> RhythmModel:
    path = MODELS / name / "best.pt"
    if not path.exists():
        raise FileNotFoundError(
            f"no rhythm model at {path}: train one with scripts/train_rhythm.py --name {name}")
    device = device or pick_device()
    state = torch.load(path, map_location=device)
    model = RhythmModel(RhythmConfig(**state["config"])).to(device)
    model.load_state_dict(state["model"])
    return model.eval()


def song_features(audio_path: Union[str, Path], use_vocals: bool = True,
                  device: Optional[str] = None, verbose: bool = True) -> np.ndarray:
    """(CHANNELS, frames) features, as the training data has them."""
    mix, _ = load_audio(audio_path, sr=SR, mono=True)
    vocals = None
    if use_vocals:
        device = device or pick_device()
        if verbose:
            print(f"Separating vocals (Demucs on {device}) ...", flush=True)
        vocals = separate(load_demucs(device), Path(audio_path), device)
    return audio_features(mix, vocals)


def condition(settings, bpm: float) -> np.ndarray:
    raw = np.array([settings.stars, bpm, settings.cs, settings.ar, settings.od, settings.hp,
                    settings.slider_multiplier], dtype=np.float32)
    return raw / COND_SCALE


def tick_map(offset_ms: float, beat_length: float, duration_ms: float) -> dict:
    """1/12 ticks from the first beat at or after 0 ms to 500 ms before the end
    (the v1 generator's range), as the dataset's per-map dict."""
    first = offset_ms % beat_length
    n4 = len(np.arange(first, duration_ms - 500, beat_length / 4))
    k = np.arange(n4 * 3)
    m = {"time_ms": first + k * beat_length / TICKS_PER_BEAT,
         "sub": k % TICKS_PER_BEAT, "beat_in_bar": (k // TICKS_PER_BEAT) % 4}
    for key in ("start", "end", "new_combo"):
        m[key] = np.zeros(len(k), np.int64)
    return m


def predict_song(model: RhythmModel, feats: np.ndarray, timing, duration_ms: float,
                 settings, device: Optional[str] = None) -> TickProbs:
    device = device or next(model.parameters()).device.type
    m = tick_map(timing.offset_ms, timing.beat_length, duration_ms)
    cond = condition(settings, timing.bpm)
    p = predict_ticks(model, len(m["time_ms"]),
                      lambda s: window_item(m, feats, cond, s, WINDOW), device)
    return TickProbs(m["time_ms"], p["start"], p["kind"], p["end"], p["new_combo"], audio=feats)
