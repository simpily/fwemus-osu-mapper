"""Learned tempo choice (v1.5, part 1 and 2 of the plan).

audio.estimate_timing finds the beat grid that fits the onsets best, then
folds its BPM into 120-240. Ranked maps use that grid's tempo, half or
double it, and sometimes a 3:4 relation (the detector locks onto a triplet
feel), so the fold is right on 84% of test songs. Here the detector's raw
tempo B gives candidates B * 2^k * {1, 3/2, 4/3} between 55 and 340 BPM;
each is described by how the music sits on its grid (sharpness, where the
onsets and kicks fall, onsets per beat), and a classifier trained on ranked
maps picks the one mappers would use. A second classifier picks the beat
phase: the grid's best offset or half a beat later.

Train with scripts/train_tempo.py (models/tempo/).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .audio import (FRAME_MS, OFFSET_BIAS_MS, TimingEstimate, _grid_score, _phase_hist,
                    _search)

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models" / "tempo"
BPM_RANGE = (55.0, 340.0)
MULTIPLES = (1.0, 1.5, 4.0 / 3.0)
MATCH = 0.015   # a candidate matches the human BPM within 1.5%


@dataclass
class Envelopes:
    env: np.ndarray
    low: np.ndarray
    rms: np.ndarray
    duration_ms: float

    @classmethod
    def from_audio(cls, audio) -> "Envelopes":
        return cls(audio.onset_env, audio.low_env, audio.rms_db, audio.duration_ms)

    @classmethod
    def load(cls, path) -> "Envelopes":
        z = np.load(path)
        return cls(z["env"].astype(float), z["low"].astype(float), z["rms"].astype(float),
                   float(z["duration_ms"]))


def _keep(env: np.ndarray):
    times = np.arange(len(env)) * FRAME_MS
    keep = env > np.percentile(env, 50)
    return times[keep], env[keep]


def raw_tempo(e: Envelopes) -> tuple[float, float, float]:
    """The detector's best grid before folding: (sharpness, bpm, offset)."""
    times, w = _keep(e.env)
    _, bpm, _ = _search(times, w, 60.0, 260.0, 3e-4, geometric=True)
    return _search(times, w, bpm * 0.9996, bpm * 1.0004, 0.002)


def refine(times, w, bpm: float) -> tuple[float, float, float]:
    """Best grid near bpm (+-0.4%), snapped to a whole or half BPM when that
    fits almost as well (as audio.estimate_timing does)."""
    s, b, off = _search(times, w, bpm * 0.996, bpm * 1.004, 0.0005 * bpm)
    s, b, off = _search(times, w, b * 0.9997, b * 1.0003, 0.002)
    for snapped in (round(b), round(b * 2) / 2):
        s2, off2 = _grid_score(times, w, 60000.0 / snapped)
        if s2 >= 0.97 * s:
            return s2, float(snapped), off2
    return s, b, off


def candidate_bpms(raw_bpm: float) -> list[float]:
    out = []
    for m in MULTIPLES:
        for k in range(-3, 4):
            c = raw_bpm * m * 2.0 ** k
            if BPM_RANGE[0] <= c <= BPM_RANGE[1] and all(abs(c / x - 1) > 0.01 for x in out):
                out.append(c)
    return sorted(out)


def _onsets(env: np.ndarray) -> np.ndarray:
    """Onset times (ms): local peaks clearly above the running mean."""
    import librosa

    pk = librosa.util.peak_pick(env, pre_max=4, post_max=4, pre_avg=20, post_avg=20,
                                delta=0.5 * float(np.std(env)), wait=8)
    return pk * FRAME_MS


def _positions(times, w, bl: float, off: float) -> list[float]:
    """Share of the folded envelope at the beat, 1/2, 1/4 and 1/3 positions."""
    h = _phase_hist(times, w, bl)
    n = len(h)
    tot = h.sum() + 1e-9
    j = int(round(off / bl * n))

    def at(f):
        return float(h[(j + int(round(f * n))) % n] * n / tot)
    return [at(0.0), at(0.5), max(at(0.25), at(0.75)), max(at(1 / 3), at(2 / 3))]


FEATURES = ["log2_bpm", "bpm_mult", "sharp", "sharp_rel", "low_sharp", "low_sharp_rel",
            "onsets_per_beat", "pos_beat", "pos_half", "pos_quarter", "pos_third",
            "low_beat", "low_half", "round_bpm", "raw_sharp", "song_onset_rate",
            "octave", "acf_beat", "acf_half", "acf_double", "acf_bar", "low_onsets_per_beat",
            "low_acf_beat", "low_acf_double"]


def _acf(env: np.ndarray) -> np.ndarray:
    """Autocorrelation of the (mean-removed) envelope, normalised to 1 at lag 0."""
    x = env - env.mean()
    n = 1 << int(np.ceil(np.log2(2 * len(x))))
    f = np.fft.rfft(x, n)
    a = np.fft.irfft(f * np.conj(f), n)[:len(x)]
    return a / (a[0] + 1e-9)


def _acf_at(acf: np.ndarray, lag_ms: float) -> float:
    """Peak autocorrelation within +-2% of a lag."""
    c = lag_ms / FRAME_MS
    lo, hi = int(c * 0.98), int(np.ceil(c * 1.02)) + 1
    return float(acf[max(lo, 1):min(hi, len(acf))].max()) if lo < len(acf) else 0.0


def candidates(e: Envelopes) -> tuple[list[dict], tuple[float, float, float]]:
    """One feature row per candidate tempo, plus the raw detection."""
    times, w = _keep(e.env)
    ltimes, lw = _keep(e.low)
    raw = raw_tempo(e)
    ons = _onsets(e.env)
    lons = _onsets(e.low)
    acf, lacf = _acf(e.env), _acf(e.low)
    minutes = max(e.duration_ms / 60000.0, 1e-3)
    rows = []
    for c in candidate_bpms(raw[1]):
        s, b, off = refine(times, w, c)
        bl = 60000.0 / b
        ls, loff = _grid_score(ltimes, lw, bl)
        pos = _positions(times, w, bl, off)
        lpos = _positions(ltimes, lw, bl, off)
        ratio = b / raw[1]
        rows.append({"bpm": b, "offset": off, "log2_bpm": math.log2(b),
                     "bpm_mult": min(MULTIPLES, key=lambda m: abs(math.log2(ratio / m) - round(math.log2(ratio / m)))),
                     "sharp": s, "low_sharp": ls, "onsets_per_beat": len(ons) / minutes / b,
                     "pos_beat": pos[0], "pos_half": pos[1], "pos_quarter": pos[2], "pos_third": pos[3],
                     "low_beat": lpos[0], "low_half": lpos[1],
                     "round_bpm": float(abs(b - round(b)) < 1e-6), "raw_sharp": raw[0],
                     "song_onset_rate": len(ons) / minutes})
        m = rows[-1]["bpm_mult"]
        rows[-1].update({"octave": float(round(math.log2(ratio / m))),
                         "acf_beat": _acf_at(acf, bl), "acf_half": _acf_at(acf, bl / 2),
                         "acf_double": _acf_at(acf, 2 * bl), "acf_bar": _acf_at(acf, 4 * bl),
                         "low_onsets_per_beat": len(lons) / minutes / b,
                         "low_acf_beat": _acf_at(lacf, bl), "low_acf_double": _acf_at(lacf, 2 * bl)})
    smax = max(r["sharp"] for r in rows)
    lmax = max(r["low_sharp"] for r in rows)
    for r in rows:
        r["sharp_rel"] = r["sharp"] / smax
        r["low_sharp_rel"] = r["low_sharp"] / lmax
    return rows, raw


PHASE_FEATURES = ["env_diff", "low_diff", "rms_diff", "env_bar", "low_bar", "half_share",
                  "log2_bpm", "onsets_per_beat"]


def phase_features(e: Envelopes, bpm: float, off: float) -> dict:
    """Beat vs half a beat later, for a chosen tempo and its best offset:
    how much more of the envelope (all, low, loudness) falls on the beat
    than on the half beat, also folded over 4 beats (bars)."""
    bl = 60000.0 / bpm
    out = {"log2_bpm": math.log2(bpm)}
    for name, x in (("env", e.env), ("low", e.low)):
        times, w = _keep(x)
        h = _phase_hist(times, w, bl)
        n = len(h)
        a, b = h[int(round(off / bl * n)) % n], h[int(round((off / bl + 0.5) * n)) % n]
        out[f"{name}_diff"] = float((a - b) / (a + b + 1e-9))
        hb = _phase_hist(times, w, 4 * bl)    # over a bar: is one beat much stronger?
        m = len(hb)
        on = [hb[int(round((off / (4 * bl) + k / 4) * m)) % m] for k in range(4)]
        off_ = [hb[int(round((off / (4 * bl) + k / 4 + 1 / 8) * m)) % m] for k in range(4)]
        out[f"{name}_bar"] = float((max(on) - max(off_)) / (max(on) + max(off_) + 1e-9))
        if name == "env":
            out["half_share"] = float(b / (a + 1e-9))
    rt = np.arange(len(e.rms)) * FRAME_MS
    loud = e.rms - e.rms.min()
    hr = _phase_hist(rt, loud, bl)
    n = len(hr)
    a, b = hr[int(round(off / bl * n)) % n], hr[int(round((off / bl + 0.5) * n)) % n]
    out["rms_diff"] = float((a - b) / (a + b + 1e-9))
    ons = _onsets(e.env)
    out["onsets_per_beat"] = len(ons) / max(e.duration_ms / 60000.0, 1e-3) / bpm
    return out


class TempoModel:
    """The two classifiers (sklearn), saved with joblib."""

    def __init__(self, tempo_clf, phase_clf):
        self.tempo_clf, self.phase_clf = tempo_clf, phase_clf

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "TempoModel":
        import joblib

        d = joblib.load(path or MODELS / "main.joblib")
        return cls(d["tempo"], d["phase"])

    def save(self, path: Optional[Path] = None) -> None:
        import joblib

        path = path or MODELS / "main.joblib"
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"tempo": self.tempo_clf, "phase": self.phase_clf}, path)

    def choose(self, rows: list[dict]) -> dict:
        X = np.array([[r[f] for f in FEATURES] for r in rows])
        p = self.tempo_clf.predict_proba(X)[:, 1]
        return {**rows[int(np.argmax(p))], "p": float(p.max())}

    def phase(self, e: Envelopes, bpm: float, off: float) -> float:
        """The offset to use: off, or half a beat later."""
        f = phase_features(e, bpm, off)
        p_half = self.phase_clf.predict_proba(np.array([[f[k] for k in PHASE_FEATURES]]))[0, 1]
        return (off + 30000.0 / bpm) % (60000.0 / bpm) if p_half > 0.5 else off


def learned_timing(audio, model: Optional[TempoModel] = None,
                   offset_bias_ms: float = OFFSET_BIAS_MS) -> TimingEstimate:
    """estimate_timing with the learned tempo and beat phase."""
    model = model or TempoModel.load()
    e = Envelopes.from_audio(audio)
    rows, _ = candidates(e)
    c = model.choose(rows)
    off = model.phase(e, c["bpm"], c["offset"])
    bl = 60000.0 / c["bpm"]
    return TimingEstimate(bpm=c["bpm"], offset_ms=(off + offset_bias_ms) % bl, score=c["sharp"])

