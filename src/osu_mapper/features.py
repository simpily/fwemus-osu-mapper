"""v1.2 training data (roadmap step 8): audio features per song, and a 1/12-beat
tick grid with labels per difficulty.

Audio features (one float16 .npy per song, shape (CHANNELS, frames), ~10 ms
frames, memory-mapped by the dataset):
    0-79    log-mel of the full mix (80 bands, 30 Hz - 11 kHz), dB, 0 = loudest
    80      onset strength of the full mix (superflux, scaled to 0-1 per song)
    81-160  log-mel of the separated vocals (same scale as the mix, so quiet
            vocals stay quiet)
    161     onset strength of the vocals (scaled by the mix's maximum)
    162     loudness (RMS dB of the mix)

Ticks (one .npz per difficulty): every 1/12 beat of the map's own timing,
counted per timing section, from 2 beats before the first object to 2 beats
after the last one. 1/12 holds 1/1, 1/2, 1/3, 1/4 and 1/6 (99.7% of starts).
Per tick:
    time_ms, sub (0-11, position in the beat), beat_in_bar, section
    start      0 none, 1 circle, 2 slider, 3 spinner
    end        1 where a slider or spinner ends
    new_combo  1 on starts that begin a new combo
    kiai       1 inside kiai time (kept for later work on song structure)
Per object (for the placement model, step 11): time, x, y, kind, start
tick, end tick, slides, length, new_combo.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import librosa
import numpy as np

from .beatmap import Beatmap, TimingIndex

SR = 22050
HOP = 220                         # 9.98 ms frames
FRAME_MS = 1000.0 * HOP / SR
N_MELS = 80
FMIN, FMAX = 30.0, 11025.0
TICKS_PER_BEAT = 12
CHANNELS = 2 * N_MELS + 3
CH_MIX_MEL = slice(0, N_MELS)
CH_MIX_ONSET = N_MELS
CH_VOC_MEL = slice(N_MELS + 1, 2 * N_MELS + 1)
CH_VOC_ONSET = 2 * N_MELS + 1
CH_RMS = 2 * N_MELS + 2
DB_FLOOR = -80.0
KIND = {"circle": 1, "slider": 2, "spinner": 3}


# --------------------------------------------------------------------------
# Audio features
# --------------------------------------------------------------------------

def _mel_db(y: np.ndarray, ref: float) -> np.ndarray:
    S = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=2048, hop_length=HOP,
                                       n_mels=N_MELS, fmin=FMIN, fmax=FMAX)
    return librosa.power_to_db(S, ref=ref, top_db=None).clip(DB_FLOOR, 0.0)


def _onset(y: np.ndarray) -> np.ndarray:
    return librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP, lag=2, max_size=3)


def audio_features(mix: np.ndarray, vocals: Optional[np.ndarray]) -> np.ndarray:
    """(CHANNELS, frames) float16 from mono 22050 Hz audio. Without vocals the
    vocal channels are the floor (silent)."""
    ref = float(librosa.feature.melspectrogram(
        y=mix, sr=SR, n_fft=2048, hop_length=HOP, n_mels=N_MELS, fmin=FMIN, fmax=FMAX).max()) or 1.0
    mix_mel = _mel_db(mix, ref)
    T = mix_mel.shape[1]
    mix_on = _onset(mix)[:T]
    scale = float(mix_on.max()) or 1.0
    rms = librosa.feature.rms(y=mix, frame_length=2048, hop_length=HOP)[0][:T]
    rms_db = librosa.amplitude_to_db(rms, ref=float(rms.max()) or 1.0).clip(DB_FLOOR, 0.0)
    out = np.full((CHANNELS, T), DB_FLOOR, dtype=np.float32)
    out[CH_MIX_MEL] = mix_mel
    out[CH_MIX_ONSET] = 0.0
    out[CH_MIX_ONSET, :len(mix_on)] = mix_on / scale
    out[CH_VOC_ONSET] = 0.0
    if vocals is not None:
        n = min(len(vocals), len(mix))
        v = np.zeros_like(mix)
        v[:n] = vocals[:n]
        voc_mel = _mel_db(v, ref)[:, :T]
        voc_on = _onset(v)[:T]
        out[CH_VOC_MEL, :voc_mel.shape[1]] = voc_mel
        out[CH_VOC_ONSET, :len(voc_on)] = np.minimum(voc_on / scale, 4.0)
    out[CH_RMS, :len(rms_db)] = rms_db
    return out.astype(np.float16)


def normalise(x: np.ndarray) -> np.ndarray:
    """Features as the model sees them: dB channels to about 0..1."""
    x = x.astype(np.float32)
    y = x.copy()
    y[CH_MIX_MEL] = (x[CH_MIX_MEL] - DB_FLOOR) / -DB_FLOOR
    y[CH_VOC_MEL] = (x[CH_VOC_MEL] - DB_FLOOR) / -DB_FLOOR
    y[CH_RMS] = (x[CH_RMS] - DB_FLOOR) / -DB_FLOOR
    return y


# --------------------------------------------------------------------------
# Tick grid and labels
# --------------------------------------------------------------------------

@dataclass
class TickData:
    time_ms: np.ndarray      # float64 (n,)
    sub: np.ndarray          # int8, 0..11 position within the beat
    beat_in_bar: np.ndarray  # int8
    section: np.ndarray      # int16
    start: np.ndarray        # int8 0 none / 1 circle / 2 slider / 3 spinner
    end: np.ndarray          # int8
    new_combo: np.ndarray    # int8
    kiai: np.ndarray         # int8
    objects: np.ndarray      # float32 (m, 9): time x y kind start_tick end_tick slides length new_combo
    max_snap_error_ms: float # largest object-to-tick distance (starts)
    off_grid: int            # starts further than 3 ms from a tick

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in (
            "time_ms", "sub", "beat_in_bar", "section", "start", "end",
            "new_combo", "kiai", "objects")} | {
            "max_snap_error_ms": np.float32(self.max_snap_error_ms),
            "off_grid": np.int32(self.off_grid)}


def tick_grid(idx: TimingIndex, t0: float, t1: float):
    """1/12 ticks from t0 to t1, per timing section. Returns times, sub,
    beat_in_bar, section."""
    times, subs, bars, secs = [], [], [], []
    for i, tp in enumerate(idx.sections):
        bl = idx.beat_length(tp)
        tick = bl / TICKS_PER_BEAT
        lo = t0 if i == 0 else max(t0, tp.time)
        hi = t1 if i == len(idx.sections) - 1 else min(t1, idx.sections[i + 1].time)
        if hi <= lo and not (i == 0 and t0 < tp.time):
            continue
        k0 = math.ceil((lo - tp.time) / tick - 1e-6)
        k1 = math.ceil((hi - tp.time) / tick - 1e-6)  # exclusive: next section starts there
        if i == len(idx.sections) - 1:
            k1 = math.floor((hi - tp.time) / tick + 1e-6) + 1
        if k1 <= k0:
            continue
        k = np.arange(k0, k1)
        times.append(tp.time + k * tick)
        subs.append(np.mod(k, TICKS_PER_BEAT))
        meter = tp.meter if tp.meter and tp.meter > 0 else 4
        bars.append(np.mod(np.floor_divide(k, TICKS_PER_BEAT), meter))
        secs.append(np.full(len(k), i))
    if not times:
        return (np.zeros(0),) * 4
    return (np.concatenate(times), np.concatenate(subs).astype(np.int8),
            np.concatenate(bars).astype(np.int8), np.concatenate(secs).astype(np.int16))


def _kiai_mask(bm: Beatmap, times: np.ndarray) -> np.ndarray:
    pts = sorted(bm.timing_points, key=lambda tp: tp.time)
    if not pts:
        return np.zeros(len(times), np.int8)
    pt_times = np.array([tp.time for tp in pts])
    flags = np.array([tp.kiai for tp in pts], dtype=np.int8)
    i = np.searchsorted(pt_times, times, side="right") - 1
    return np.where(i >= 0, flags[np.clip(i, 0, None)], 0).astype(np.int8)


def map_ticks(bm: Beatmap, margin_beats: float = 2.0) -> Optional[TickData]:
    idx = bm.timing()
    objs = sorted(bm.hit_objects, key=lambda o: o.time)
    if not objs or not idx.sections:
        return None
    first = objs[0].time
    last = max(idx.end_time(o) for o in objs)
    t0 = first - margin_beats * idx.beat_length_at(first)
    t1 = last + margin_beats * idx.beat_length_at(last)
    times, sub, bar, sec = tick_grid(idx, t0, t1)
    n = len(times)
    start = np.zeros(n, np.int8)
    end = np.zeros(n, np.int8)
    nc = np.zeros(n, np.int8)

    def nearest(t: float) -> int:
        j = int(np.searchsorted(times, t))
        if j > 0 and (j == n or abs(times[j - 1] - t) <= abs(times[j] - t)):
            j -= 1
        return j

    rows, worst, off = [], 0.0, 0
    for o in objs:
        j = nearest(o.time)
        err = abs(times[j] - o.time)
        worst = max(worst, err)
        off += err > 3.0
        start[j] = KIND.get(o.kind, 1)
        nc[j] = max(nc[j], int(o.new_combo))
        e = j
        if o.is_slider or o.is_spinner:
            e = nearest(idx.end_time(o))
            end[e] = 1
        rows.append((o.time, o.x, o.y, KIND.get(o.kind, 1), j, e, o.slides,
                     o.length, int(o.new_combo)))
    return TickData(times, sub, bar, sec, start, end, nc, _kiai_mask(bm, times),
                    np.array(rows, dtype=np.float32), worst, off)


def frame_index(times_ms: np.ndarray, offsets_ms: np.ndarray, n_frames: int):
    """Frame indices (ticks, window) for feature lookups, and a mask of the
    ones inside the audio."""
    f = np.rint((times_ms[:, None] + offsets_ms[None, :]) / FRAME_MS).astype(np.int64)
    inside = (f >= 0) & (f < n_frames)
    return np.clip(f, 0, n_frames - 1), inside
