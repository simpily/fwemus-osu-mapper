"""End-to-end checks of the v1 generator on a synthetic click track."""
import math

import numpy as np
import pytest
import soundfile as sf

from osu_mapper import Beatmap
from osu_mapper.audio import OFFSET_BIAS_MS, SR, estimate_timing, load
from osu_mapper.generate import Settings, _path_points, generate
from osu_mapper.snaps import analyse

BPM, FIRST_BEAT_MS = 150.0, 437.0


@pytest.fixture(scope="module")
def click_track(tmp_path_factory):
    """60 s at 150 BPM: kick on every beat, quieter hat on every half beat,
    a tone underneath so the track counts as loud throughout."""
    bl = 60.0 / BPM
    n = int(60 * SR)
    t = np.arange(n) / SR
    y = 0.05 * np.sin(2 * np.pi * 220 * t)
    rng = np.random.default_rng(0)

    def hit(at, amp, freq, dur):
        i = int(at * SR)
        m = min(n - i, int(dur * SR))
        env = np.exp(-np.arange(m) / (0.15 * dur * SR))
        y[i:i + m] += amp * env * (np.sin(2 * np.pi * freq * np.arange(m) / SR)
                                   + 0.3 * rng.standard_normal(m))

    k = 0
    while (start := FIRST_BEAT_MS / 1000 + k * bl / 2) < 59.5:
        if k % 2 == 0:
            hit(start, 0.8, 60, 0.12)
        else:
            hit(start, 0.3, 6000, 0.03)
        k += 1
    path = tmp_path_factory.mktemp("audio") / "clicks.ogg"
    sf.write(path, (y / np.abs(y).max() * 0.9).astype("float32"), SR)
    return load(path)


def test_timing_finds_bpm_and_offset(click_track):
    bl = 60000 / BPM
    raw = estimate_timing(click_track, offset_bias_ms=0.0)
    assert raw.bpm == pytest.approx(BPM, abs=0.01)
    # without the ranked-map correction the grid sits on the clicks
    # (the onset envelope peaks ~16 ms after a click)
    err = (raw.offset_ms - FIRST_BEAT_MS + bl / 2) % bl - bl / 2
    assert 0 <= err < 20
    # the default applies the correction measured on ranked maps
    est = estimate_timing(click_track)
    assert (est.offset_ms - raw.offset_ms - OFFSET_BIAS_MS) % bl == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("stars", [3.5, 5.0])
def test_generated_map_is_playable(click_track, stars):
    est = estimate_timing(click_track)
    res = generate(click_track, est, Settings.for_stars(stars, bpm=est.bpm),
                   audio_filename="audio.ogg", title="Clicks", artist="Test")
    bm = Beatmap.parse(res.beatmap.write())      # what osu! would read
    objs = bm.hit_objects
    idx = bm.timing()
    assert len(objs) > 50
    assert abs(res.stars - stars) < 0.3
    assert all(0 <= o.x <= 512 and 0 <= o.y <= 384 for o in objs)
    for n in res.notes:
        if n.slider_beats:
            assert all(0 <= x <= 512 and 0 <= y <= 384
                       for x, y in _path_points(n.pos, n.curve_type, n.curve))
    assert all(idx.end_time(a) < b.time for a, b in zip(objs, objs[1:]))
    assert all(s.snap is not None and s.snap <= 4 for s in analyse(bm))
    assert objs[0].new_combo
    assert bm.audio_filename == "audio.ogg" and bm.mode == 0
    radius = 54.4 - 4.48 * res.settings.cs
    for a, b in zip(res.notes, res.notes[1:]):   # consecutive circles never stack
        assert math.dist(a.end_pos, b.pos) > radius


def test_difficulty_names():
    from osu_mapper.generate import difficulty_name
    assert difficulty_name(1.5) == "fwemu's Easy"
    assert difficulty_name(3.5) == "fwemu's Hard"
    assert difficulty_name(4.6) == "fwemu's Insane"
    assert difficulty_name(5.5) == "fwemu's Expert"
    assert difficulty_name(4.6, mapper="") == "Insane"


def test_nc_cutoff_is_stricter_on_easy_maps():
    from osu_mapper.generate import nc_cutoff
    assert nc_cutoff(None) == 0.5
    assert nc_cutoff(1.5) == pytest.approx(0.65)   # flat below the first point
    assert nc_cutoff(3.5) == pytest.approx(0.5)
    assert nc_cutoff(5.0) == pytest.approx(0.4)
    assert nc_cutoff(8.0) == pytest.approx(0.45)   # flat above the last point
    assert nc_cutoff(2.5) > nc_cutoff(3.5) > nc_cutoff(4.5)


def test_quarter_threshold_drops_on_hard_maps():
    from osu_mapper.generate import QUARTER_THRESHOLD, quarter_threshold
    assert quarter_threshold(None) == QUARTER_THRESHOLD
    assert quarter_threshold(4.5) == QUARTER_THRESHOLD
    assert quarter_threshold(7.0) == 0.5
    assert 0.5 < quarter_threshold(5.75) < QUARTER_THRESHOLD


def test_density_floor_fills_empty_stretches_but_not_quiet_ones():
    import numpy as np
    import osu_mapper.generate as G
    from osu_mapper.features import CHANNELS, CH_RMS, DB_FLOOR, FRAME_MS
    from osu_mapper.rhythm_infer import TickProbs

    n = 12 * 4 * 40                                # 40 beats of 1/12 ticks at 120 BPM
    time_ms = np.arange(n) * 500.0 / 12
    start = np.full(n, 0.6)                        # every tick: 0.75 of the threshold
    feats = np.full((CHANNELS, int(time_ms[-1] / FRAME_MS) + 10), DB_FLOOR, np.float32)
    feats[CH_RMS] = 0.0
    probs = TickProbs(time_ms, start, np.zeros((n, 3)), np.zeros(n), np.zeros(n), audio=feats)
    q = lambda t: G.Note(tick=t, time=float(time_ms[3 * t]), strength=1.0)   # noqa: E731
    dense = [q(t) for t in range(0, 64, 2)] + [q(t) for t in range(112, 160, 2)]   # empty 64-112
    old = G.FLOOR_FRAC
    try:
        G.FLOOR_FRAC = None
        assert G.density_floor(dense, probs) == dense
        G.FLOOR_FRAC = 0.5
        out = G.density_floor(dense, probs)
        added = sorted(n.tick for n in out if n.tick not in {d.tick for d in dense})
        assert added and all(62 < t < 112 and t % 2 == 0 for t in added)
        assert G.density_floor(dense, probs, stars=G.FLOOR_MAX_STARS) == dense   # off on hard maps
        feats[CH_RMS, int(time_ms[3 * 60] / FRAME_MS): int(time_ms[3 * 116] / FRAME_MS)] = -40.0   # a quiet break
        assert G.density_floor(dense, probs) == dense
    finally:
        G.FLOOR_FRAC = old
