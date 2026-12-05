"""Audio analysis for the v1 generator: load audio, find BPM + offset, and
measure onset strength and loudness on a beat grid.

Timing works in three stages:
  1. A coarse search over 60-260 BPM finds the beat length whose grid lines
     up best with the onset envelope. The envelope is folded onto one beat
     (a phase histogram, 1 ms bins), so each candidate costs one pass over
     the audio frames. (Searching only around librosa's tempo missed the
     right tempo on 2/3 and 4/3 confusions.)
  2. A fine search around the best tempo, then a snap to a whole/half BPM
     when that fits almost as well.
  3. Fold into 120-240 BPM (the range that matched ranked maps best).

Known weakness: on ~1 song in 9 the grid lands on the off-beat (half a beat
out). Deciding beat vs off-beat from the bass was tried and made it worse
(kicks fall on off-beats too), so generate_v1.py has --offset-shift instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Union

import librosa
import numpy as np

SR = 22050
HOP = 128                    # ~5.8 ms frames: offsets need to be within a few ms
FRAME_MS = 1000.0 * HOP / SR
# Weight of each grid position when scoring a beat grid: beat, half, quarters
COMB = ((0.0, 1.0), (0.5, 0.6), (0.25, 0.3), (0.75, 0.3))
# Ranked maps put the beat ~52 ms before the onset envelope's peak; measured
# on 43 ranked songs (scripts/eval_timing.py), same for mp3 and ogg. Only
# ~16 ms of that is the envelope itself (it peaks ~16 ms after a synthetic
# click); the rest is how ranked maps are timed (mapping convention / osu!'s
# audio latency), which is what a generated map has to match.
OFFSET_BIAS_MS = -52.0


@dataclass
class Audio:
    y: np.ndarray
    sr: int
    duration_ms: float
    onset_env: np.ndarray    # onset strength per frame (superflux)
    low_env: np.ndarray      # onset strength below 200 Hz (kicks, bass; for hitsounds)
    rms_db: np.ndarray       # loudness per frame, dB relative to the loudest frame

    @property
    def frame_times_ms(self) -> np.ndarray:
        return np.arange(len(self.onset_env)) * FRAME_MS


def load(path: Union[str, Path]) -> Audio:
    y, sr = librosa.load(str(path), sr=SR, mono=True)
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP, lag=2, max_size=3)
    mel_low = librosa.feature.melspectrogram(y=y, sr=sr, hop_length=HOP, n_mels=32, fmax=200)
    low = librosa.onset.onset_strength(S=librosa.power_to_db(mel_low), sr=sr,
                                       hop_length=HOP, lag=2)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=HOP)[0]
    n = min(len(env), len(low), len(rms))
    rms_db = librosa.amplitude_to_db(rms[:n], ref=np.max)
    return Audio(y=y, sr=sr, duration_ms=1000.0 * len(y) / sr,
                 onset_env=env[:n], low_env=low[:n], rms_db=rms_db)


# --------------------------------------------------------------------------
# BPM + offset
# --------------------------------------------------------------------------

@dataclass
class TimingEstimate:
    bpm: float
    offset_ms: float     # time of a beat (the first one at or after 0)
    score: float         # grid sharpness: peak / mean of the folded envelope

    @property
    def beat_length(self) -> float:
        return 60000.0 / self.bpm


def _phase_hist(times: np.ndarray, weights: np.ndarray, beat_length: float) -> np.ndarray:
    """Envelope folded onto one beat: ~1 ms bins, circular gaussian (4 ms)."""
    n = max(int(round(beat_length)), 8)
    bins = ((times % beat_length) / beat_length * n).astype(int) % n
    hist = np.bincount(bins, weights=weights, minlength=n)
    k = np.exp(-0.5 * (np.arange(-12, 13) / 4.0) ** 2)
    return np.convolve(np.concatenate([hist[-12:], hist, hist[:12]]), k, "same")[12:-12]


def _grid_score(times: np.ndarray, weights: np.ndarray, beat_length: float) -> tuple[float, float]:
    """Best offset and its sharpness for one beat length."""
    hist = _phase_hist(times, weights, beat_length)
    n = len(hist)
    score = sum(w * np.roll(hist, -int(round(f * n))) for f, w in COMB)
    i = int(np.argmax(score))
    return float(score[i] / (score.mean() + 1e-9)), i * beat_length / n


def _search(times, weights, lo_bpm, hi_bpm, step, geometric=False) -> tuple[float, float, float]:
    best = (-1.0, 0.0, 0.0)
    grid = (np.exp(np.arange(np.log(lo_bpm), np.log(hi_bpm), np.log1p(step))) if geometric
            else np.arange(lo_bpm, hi_bpm + step / 2, step))
    for bpm in grid:
        s, off = _grid_score(times, weights, 60000.0 / bpm)
        if s > best[0]:
            best = (s, float(bpm), off)
    return best


def estimate_timing(audio: Audio, bpm_range: tuple[float, float] = (120.0, 240.0),
                    offset_bias_ms: float = OFFSET_BIAS_MS) -> TimingEstimate:
    """Estimate one BPM + offset for the whole song.

    bpm_range is where the result is folded to (by doubling/halving), since
    beat trackers often pick half or double the tempo mappers use.
    offset_bias_ms corrects a constant lag between the onset envelope and
    where mappers put the beat (measured on ranked maps).
    """
    env = audio.onset_env
    times = audio.frame_times_ms
    keep = env > np.percentile(env, 50)               # ignore the noise floor
    times, weights = times[keep], env[keep]

    _, bpm, _ = _search(times, weights, 60.0, 260.0, 3e-4, geometric=True)   # coarse
    s, bpm, off = _search(times, weights, bpm * 0.9996, bpm * 1.0004, 0.002)  # fine

    # Ranked maps mostly use round BPMs: prefer the nearest whole (or .5)
    # BPM when it fits almost as well
    for snapped in (round(bpm), round(bpm * 2) / 2):
        s2, off2 = _grid_score(times, weights, 60000.0 / snapped)
        if s2 >= 0.97 * s:
            s, bpm, off = s2, float(snapped), off2
            break

    # Fold to the range mappers usually use
    while bpm < bpm_range[0]:
        bpm *= 2
    while bpm >= bpm_range[1]:
        bpm /= 2
    bl = 60000.0 / bpm
    off %= bl

    off = (off + offset_bias_ms) % bl
    return TimingEstimate(bpm=bpm, offset_ms=off, score=s)


# --------------------------------------------------------------------------
# Features on a grid
# --------------------------------------------------------------------------

def sample_max(values: np.ndarray, times_ms: np.ndarray, window_ms: float) -> np.ndarray:
    """Max of a per-frame signal within +-window_ms of each time."""
    centre = np.round(times_ms / FRAME_MS).astype(int)
    half = max(1, int(round(window_ms / FRAME_MS)))
    out = np.full(len(times_ms), values.min(), dtype=float)
    for i, c in enumerate(centre):
        lo, hi = max(0, c - half), min(len(values), c + half + 1)
        if lo < hi:
            out[i] = values[lo:hi].max()
    return out


def sample_mean(values: np.ndarray, start_ms: np.ndarray, end_ms: np.ndarray) -> np.ndarray:
    """Mean of a per-frame signal over [start, end) for each pair."""
    out = np.empty(len(start_ms))
    for i, (a, b) in enumerate(zip(start_ms, end_ms)):
        lo = max(0, int(a / FRAME_MS))
        hi = min(len(values), max(lo + 1, int(b / FRAME_MS)))
        out[i] = values[lo:hi].mean() if lo < len(values) else values.min()
    return out
