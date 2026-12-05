"""Step 8: tick grid, labels, audio features, GPU-side gather, progress files."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from osu_mapper import Beatmap
from osu_mapper.dataset import MAX_FRAMES, tick_audio
from osu_mapper.features import (CHANNELS, CH_VOC_MEL, DB_FLOOR, FRAME_MS, SR, TICKS_PER_BEAT,
                                 audio_features, frame_index, map_ticks, normalise, tick_grid)

FIX = Path(__file__).parent / "fixtures"
RENATUS = FIX / "Soleily - Renatus (Gamu) [Insane].osu"


def two_section_map() -> Beatmap:
    text = """osu file format v14

[General]
AudioFilename: audio.mp3
Mode: 0

[Difficulty]
HPDrainRate:5
CircleSize:4
OverallDifficulty:7
ApproachRate:9
SliderMultiplier:1.4
SliderTickRate:1

[TimingPoints]
1000,500,4,2,0,100,1,0
5000,400,3,2,0,100,1,1

[HitObjects]
256,192,1000,5,0,0:0:0:0:
256,192,1250,1,0,0:0:0:0:
256,192,1500,2,0,L|356:192,1,140
256,192,5000,1,0,0:0:0:0:
256,192,5133,1,0,0:0:0:0:
"""
    return Beatmap.parse(text)


def test_tick_grid_follows_each_section():
    bm = two_section_map()
    times, sub, bar, sec = tick_grid(bm.timing(), 0, 6000)
    assert np.all(np.diff(times) > 0)
    first = times[sec == 0]
    assert np.allclose(np.diff(first), 500 / TICKS_PER_BEAT)
    second = times[sec == 1]
    assert second[0] == pytest.approx(5000)
    assert np.allclose(np.diff(second), 400 / TICKS_PER_BEAT)
    assert first[-1] < 5000                   # no tick of section 0 past the change
    assert sub[sec == 1][0] == 0 and bar[sec == 1][0] == 0
    assert bar[sec == 1].max() == 2           # 3/4 meter
    # times before the first point extend the first section backwards
    assert times[0] < 1000 and (times[0] - 1000) / (500 / 12) == pytest.approx(round((times[0] - 1000) / (500 / 12)))


def test_map_ticks_labels():
    td = map_ticks(two_section_map())
    kinds = td.start[td.start > 0].tolist()
    assert kinds == [1, 1, 2, 1, 1]
    starts = td.time_ms[td.start > 0]
    assert np.allclose(starts, [1000, 1250, 1500, 5000, 5000 + 400 / 3], atol=1)
    assert td.sub[td.start > 0].tolist() == [0, 6, 0, 0, 4]   # beat, half, beat, beat, 1/3
    # slider: 140 px at 1.4 * 100 px/beat = 1 beat -> ends at 2000
    assert td.time_ms[td.end > 0].tolist() == pytest.approx([2000])
    assert td.new_combo[td.start > 0].tolist() == [1, 0, 0, 0, 0]
    assert td.kiai[td.time_ms >= 5000].all() and not td.kiai[td.time_ms < 5000].any()
    assert td.off_grid == 0 and td.max_snap_error_ms < 1
    assert td.objects.shape == (5, 9)


def test_real_map_mostly_on_grid():
    td = map_ticks(Beatmap.load(RENATUS))
    assert len(td.objects) > 500
    assert td.off_grid / len(td.objects) < 0.01
    # every start label belongs to an object
    assert (td.start > 0).sum() == len(np.unique(td.objects[:, 4]))


def test_audio_features_shape_and_scale():
    t = np.arange(int(3 * SR)) / SR
    mix = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    mix[SR:SR + 200] += 0.8                    # a click at 1 s
    f = audio_features(mix, None)
    assert f.shape[0] == CHANNELS and f.dtype == np.float16
    assert abs(f.shape[1] * FRAME_MS - 3000) < 2 * FRAME_MS
    assert float(f[:80].max()) == pytest.approx(0.0, abs=0.01)    # loudest band = 0 dB
    assert np.all(f[CH_VOC_MEL] == DB_FLOOR)                     # no vocals -> silent
    onset = f[80].astype(np.float32)
    assert abs(onset.argmax() * FRAME_MS - 1000) < 40
    vf = audio_features(mix, 0.5 * mix)
    assert float(vf[CH_VOC_MEL].max()) < 0 and float(vf[CH_VOC_MEL].max()) > -10
    n = normalise(f)
    assert n[:80].min() >= 0 and n[:80].max() <= 1


def test_tick_audio_matches_direct_lookup():
    rng = np.random.default_rng(0)
    feats = rng.uniform(DB_FLOOR, 0, (CHANNELS, 500)).astype(np.float16)
    times = np.arange(20) * 37.0 + 40
    offsets = np.arange(-50, 111, 10, dtype=float)
    idx, inside = frame_index(times, offsets, feats.shape[1])
    ref = normalise(feats[:, idx.ravel()]).reshape(CHANNELS, 20, -1) * inside[None]
    lo = int(idx.min())
    frames = np.zeros((CHANNELS, MAX_FRAMES), np.float16)
    frames[:, :500 - lo] = feats[:, lo:]
    got = tick_audio(torch.from_numpy(frames)[None], torch.from_numpy(idx - lo)[None],
                     torch.from_numpy(inside)[None])[0].numpy()
    assert np.abs(got - ref).max() < 1e-6
    assert not inside[0, 0]  # 40 - 50 ms is before the song starts


def test_progress_file(tmp_path, monkeypatch):
    import osu_mapper.progress as pr
    monkeypatch.setattr(pr, "PROGRESS_DIR", tmp_path)
    with pr.Progress("job", total=3) as p:
        p.start_item("a"); p.done_item()
        p.start_item("b"); p.fail_item("boom")
    s = json.loads((tmp_path / "job.json").read_text())
    assert s["done"] == 1 and s["failed"] == 1 and s["finished"] and s["last_errors"] == ["boom"]
    assert pr.eta_seconds(s) is None
