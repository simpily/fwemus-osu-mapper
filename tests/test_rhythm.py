"""Step 9: rhythm model shapes, loss, ablation masks, note picking."""
import numpy as np
import torch

from osu_mapper.dataset import MAX_FRAMES, WINDOW
from osu_mapper.features import CH_MIX_MEL, CH_MIX_ONSET, CH_VOC_MEL, CH_VOC_ONSET, CHANNELS
from osu_mapper.rhythm_eval import pick_starts
from osu_mapper.rhythm_model import RhythmConfig, RhythmModel, channel_mask, rhythm_loss


def fake_batch(B=2, W=WINDOW, F=600, K=17):
    g = torch.Generator().manual_seed(0)
    idx = torch.randint(0, F, (B, W, K), generator=g)
    start = torch.zeros(B, W, dtype=torch.long)
    start[:, ::12] = 1
    start[:, 6::24] = 2
    end = torch.zeros(B, W, dtype=torch.long)
    end[:, 18::24] = 1
    valid = torch.ones(B, W, dtype=torch.bool)
    valid[1, 300:] = False
    return {
        "frames": (torch.rand(B, CHANNELS, F, generator=g) * -80).half(),
        "frame_idx": idx, "audio_mask": torch.ones(B, W, K, dtype=torch.bool),
        "sub": torch.arange(W).remainder(12).expand(B, W), "beat_in_bar": (torch.arange(W) // 12 % 4).expand(B, W),
        "start": start, "end": end, "new_combo": (start > 0).long() * (torch.arange(W) % 48 == 0),
        "valid": valid, "cond": torch.rand(B, 7, generator=g),
    }


def test_forward_shapes_and_loss_backward():
    model = RhythmModel(RhythmConfig(layers=2))
    b = fake_batch()
    out = model(b)
    assert out["start"].shape == (2, WINDOW) and out["kind"].shape == (2, WINDOW, 3)
    loss, parts = rhythm_loss(out, b)
    assert torch.isfinite(loss) and set(parts) == {"start", "kind", "end", "new_combo"}
    loss.backward()
    assert model.head_start.weight.grad is not None


def test_padding_does_not_change_valid_outputs():
    """Ticks marked invalid must not leak into the others (attention mask)."""
    torch.manual_seed(0)
    model = RhythmModel(RhythmConfig(layers=2, dropout=0.0)).eval()
    b = fake_batch()
    with torch.no_grad():
        a = model(b)["start"][1, :300]
        b2 = dict(b)
        b2["sub"] = b["sub"].clone()
        b2["sub"][1, 300:] = 5   # change only padded ticks
        c = model(b2)["start"][1, :300]
    assert torch.allclose(a, c, atol=1e-5)


def test_channel_masks():
    keep = channel_mask(RhythmConfig(use_vocals=False))
    assert keep[CH_MIX_MEL].all() and not keep[CH_VOC_MEL].any() and not keep[CH_VOC_ONSET]
    keep = channel_mask(RhythmConfig(onset_only=True))
    assert keep[CH_MIX_ONSET] and keep[CH_VOC_ONSET] and not keep[CH_MIX_MEL].any()
    keep = channel_mask(RhythmConfig(onset_only=True, use_vocals=False))
    assert keep[CH_MIX_ONSET] and not keep[CH_VOC_ONSET]


def test_vocals_hidden_means_vocals_ignored():
    model = RhythmModel(RhythmConfig(layers=1, use_vocals=False, dropout=0.0)).eval()
    b = fake_batch()
    b2 = dict(b)
    f = b["frames"].clone()
    f[:, CH_VOC_MEL] = 0
    b2["frames"] = f
    with torch.no_grad():
        assert torch.allclose(model(b)["start"], model(b2)["start"])


def test_pick_starts():
    p = np.array([0.1, 0.9, 0.8, 0.2, 0.7, 0.1, 0.6, 0.65, 0.1])
    assert pick_starts(p, threshold=0.5).tolist() == [1, 4, 7]   # 2 and 6 lose to neighbours
    assert pick_starts(p, count=2).tolist() == [1, 4]
    assert pick_starts(p, count=10).tolist() == [1, 4, 7]
    assert pick_starts(np.zeros(5), threshold=0.5).tolist() == []
    flat = np.full(6, 0.9)
    got = pick_starts(flat, threshold=0.5)
    assert len(got) >= 1 and np.all(np.diff(got) >= 2)


# --- step 10: generator side ---------------------------------------------

from types import SimpleNamespace

from osu_mapper.generate import (DENSITY_THRESHOLD, MAX_COMBO, QUARTER_THRESHOLD, SLIDER_SHARE, Settings,
                                 assign_combos_and_hitsounds, model_rhythm, model_sliders,
                                 slider_multiplier_for)
from osu_mapper.rhythm_infer import tick_map


def fake_probs(n4=40):
    """1/12 grid with notes on beats (p 0.95), circles except on beat 0 and
    beat 4, whose best slider ends are half a beat and 2 beats later."""
    n = n4 * 3
    start = np.full(n, 0.05)
    start[::12] = 0.95
    start[6::12] = 0.6           # off-beats: under the density threshold
    kind = np.tile([0.9, 0.1, 0.0], (n, 1))
    end = np.full(n, 0.01)
    kind[0] = kind[48] = [0.1, 0.9, 0.0]
    end[12] = 0.9                # slider from beat 0 ends on beat 1 (= next note: no room)
    end[6] = 0.95                # ... but its best end is half a beat: fits
    end[48 + 24] = 0.9           # slider from beat 4 wants 2 beats: next note is 1 beat away
    return SimpleNamespace(time_ms=np.arange(n) * 25.0, start=start, kind=kind, end=end,
                           new_combo=np.where(np.arange(n) % 48 == 0, 0.9, 0.1))


def test_model_rhythm_density_and_grid():
    pr = fake_probs()
    notes = model_rhythm(pr)
    assert DENSITY_THRESHOLD > 0.6
    assert [n.tick for n in notes] == list(range(0, 40, 4))       # beats only, 1/4-grid ticks
    assert notes[1].time == pr.time_ms[12]
    more = model_rhythm(pr, count=15)
    assert len(more) == 15 and all(n.tick % 2 == 0 for n in more)  # then the off-beats


def test_model_sliders_fit_shorten_or_stay_circles():
    pr = fake_probs()
    notes = model_sliders(model_rhythm(pr), pr, Settings(), np.random.default_rng(0))
    assert notes[0].slider_beats == 0.5     # its most likely end, before the next note
    # beat 4 wants 2 beats, next note after 1: shortened to the best end that
    # fits, but that is a 1/4-beat slider with end p 0.01 < SHORT_END_MIN: circle
    assert notes[4].slider_beats == 0
    pr.end[48 + 6] = 0.5                    # a likely end 1/2 beat in: now it fits
    notes = model_sliders(model_rhythm(pr), pr, Settings(), np.random.default_rng(0))
    assert notes[4].slider_beats == 0.5


def test_slider_share_kept_in_ranked_range():
    pr = fake_probs()
    pr.end[:] = 0.5                         # every note could be a slider ...
    notes = model_sliders(model_rhythm(pr), pr, Settings(), np.random.default_rng(0))
    assert all(n.slider_beats != 0.25 for n in notes if n.tick not in (0, 16))   # ... but not as 1/4-beat fill
    pr.end[:] = 0.3
    pr.end[6::12] = 0.5                     # best end half a beat on
    notes = model_sliders(model_rhythm(pr), pr, Settings(), np.random.default_rng(0))
    share = np.mean([n.slider_beats > 0 for n in notes])
    assert SLIDER_SHARE[0] <= share <= SLIDER_SHARE[1] + 0.1   # model said 2 of 10: raised
    pr.kind[:] = [0.1, 0.9, 0.0]            # model says slider everywhere
    notes = model_sliders(model_rhythm(pr), pr, Settings(), np.random.default_rng(0))
    share = np.mean([n.slider_beats > 0 for n in notes])
    assert SLIDER_SHARE[0] <= share <= SLIDER_SHARE[1]          # lowered


def test_model_combos():
    pr = fake_probs(n4=4 * 80)
    notes = model_rhythm(pr)
    assign_combos_and_hitsounds(notes)
    assert notes[0].new_combo and notes[4].new_combo and not notes[1].new_combo
    run = longest = 0
    for n in notes:
        run = 1 if n.new_combo else run + 1
        longest = max(longest, run)
    assert longest <= MAX_COMBO


def test_tick_map_lines_up_with_v1_grid():
    m = tick_map(offset_ms=1030.0, beat_length=500.0, duration_ms=10_000)
    assert m["time_ms"][0] == 30.0 and m["sub"][0] == 0
    assert np.allclose(np.diff(m["time_ms"]), 500 / 12)
    assert len(m["time_ms"]) % 3 == 0 and m["time_ms"][-3] < 9500


# --- v1.2.1: play-test fixes -----------------------------------------------

def test_quarter_ticks_have_a_lower_threshold():
    pr = fake_probs()
    pr.start[3 * 5] = 0.7        # a 1/4 tick (quarter index 5) above QUARTER_THRESHOLD
    pr.start[3 * 6] = 0.7        # a 1/2 tick at the same p: under DENSITY_THRESHOLD
    assert QUARTER_THRESHOLD < 0.7 < DENSITY_THRESHOLD
    ticks = [n.tick for n in model_rhythm(pr)]
    assert 5 in ticks and 6 not in ticks


def test_long_slides_become_repeats():
    pr = fake_probs()
    pr.start[48 + 12] = 0.05     # no note on beat 5: the slider from beat 4 has room
    pr.end[48 + 18] = 0.95       # ... and wants 1.5 beats (6 quarter ticks)
    notes = model_sliders(model_rhythm(pr), pr, Settings(), np.random.default_rng(0))
    s = next(n for n in notes if n.tick == 16)
    assert s.slides == 1 and s.slider_beats == 1.0     # 1.5 beats: cut to one beat
    pr.start[48 + 24] = 0.05     # room for 2 beats
    pr.end[48 + 18], pr.end[48 + 24] = 0.01, 0.95
    notes = model_sliders(model_rhythm(pr), pr, Settings(), np.random.default_rng(0))
    s = next(n for n in notes if n.tick == 16)
    assert s.slides == 2 and s.slider_beats == 1.0     # 2 beats: two 1-beat slides
    assert all(n.slider_beats <= 1.0 for n in notes)


def test_slider_speed_follows_bpm():
    fast, slow = slider_multiplier_for(224, 4.5), slider_multiplier_for(112, 4.5)
    assert 1.3 < fast < 1.5 and 2.0 < slow < 2.3            # ranked medians: 1.40 / 2.08
    px = lambda sm, bpm: sm * 100 * bpm / 60  # noqa: E731
    assert px(fast, 224) > px(slow, 112)                    # faster songs still slide faster
    assert Settings.for_stars(4.5, bpm=224).slider_multiplier != fast   # v1 unchanged
    assert Settings.for_stars(4.5, bpm=224, sv_from_bpm=True).slider_multiplier == fast


# --- v1.3: slider shapes --------------------------------------------------

def test_s_curve_has_the_asked_length_and_stays_inside():
    import math
    from osu_mapper.generate import _bezier, _fit_slider, _path_points
    for length in (130.0, 220.0):
        ctype, pts, end, _ = _fit_slider((256.0, 192.0), 0.3, length, 0.8, "wave")
        assert ctype == "B" and len(pts) == 3 and end == pts[-1]
        path = _bezier((256.0, 192.0), *pts, steps=128)
        assert abs(sum(math.dist(a, b) for a, b in zip(path, path[1:])) - length) < 0.01 * length
        assert all(16 <= x <= 496 and 16 <= y <= 368 for x, y in _path_points((256.0, 192.0), ctype, pts))
    # near a corner it still fits (other angle, mirrored or straight)
    ctype, pts, _, _ = _fit_slider((30.0, 30.0), math.pi, 200.0, 1.0, "wave")
    assert all(16 <= x <= 496 and 16 <= y <= 368 for x, y in _path_points((30.0, 30.0), ctype, pts))


def test_slider_styles_mix_only_for_the_model():
    from osu_mapper.generate import _slider_style
    rng = np.random.default_rng(0)
    shapes = [_slider_style(200.0, rng, True) for _ in range(400)]
    kinds = {("wave" if s == "wave" else "straight" if b == 0 else "arc") for s, b in shapes}
    assert kinds == {"wave", "straight", "arc"}
    assert all(s == "arc" for s, _ in (_slider_style(200.0, rng, False) for _ in range(50)))
    assert _slider_style(50.0, rng, True) == ("arc", 0.0)


# --- v1.3.1: streams stay circles ------------------------------------------

def test_notes_inside_streams_stay_circles():
    pr = fake_probs()
    pr.start[:] = 0.05
    pr.start[0:36:3] = 0.95            # a 12-note stream of 1/4 notes (quarter ticks 0-11)
    pr.start[3 * 16] = 0.95            # then a note on beat 4
    pr.kind[:] = [0.1, 0.9, 0.0]       # the model wants sliders everywhere
    pr.end[:] = 0.9
    notes = model_sliders(model_rhythm(pr), pr, Settings(), np.random.default_rng(0))
    assert [n.tick for n in notes] == list(range(12)) + [16]
    assert all(n.slider_beats == 0 for n in notes[1:11])     # inside the stream: circles
    assert notes[11].slider_beats > 0                       # the stream's last note has room
