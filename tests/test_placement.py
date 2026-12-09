"""v1.4: slider paths, placement encoding, model shapes, placement rules."""
import math

import numpy as np
import torch

from osu_mapper.beatmap import CIRCLE as T_CIRCLE, SLIDER as T_SLIDER, HitObject
from osu_mapper.placement import (DIST_EDGES, N_ANGLE, N_DIST, N_FEATURES, Obj, Walk, angle_bin,
                                  angle_from_bin, dist_bin, dist_from_bin, encode_map, wrap)
from osu_mapper.placement_model import PlacementModel, placement_loss
from osu_mapper.slider_path import direction_along, slider_end, slider_path


def slider(x, y, ctype, pts, length, slides=1):
    return HitObject(x=x, y=y, time=0, type=T_SLIDER, curve_type=ctype, curve_points=pts,
                     slides=slides, length=length)


def test_linear_slider_cut_and_extended():
    p = slider_path(slider(0, 0, "L", [(100, 0)], 50))
    assert np.allclose(p[-1], (50, 0))
    p = slider_path(slider(0, 0, "L", [(100, 0)], 150))          # too short: extended
    assert np.allclose(p[-1], (150, 0))


def test_perfect_circle_half_turn():
    o = slider(0, 0, "P", [(50, 50), (100, 0)], math.pi * 50)   # half circle, radius 50
    p = slider_path(o, steps=256)
    assert np.allclose(p[-1], (100, 0), atol=0.5)
    # the arc bulges through (50, 50), so it leaves towards +y (downwards on screen)
    assert abs(math.degrees(direction_along(p, at=1.0)) - 90) < 5


def test_bezier_red_anchor_and_repeats():
    o = slider(0, 0, "B", [(50, 0), (50, 0), (50, 50)], 100)    # two straight pieces
    p = slider_path(o)
    assert np.allclose(p[-1], (50, 50), atol=0.5)
    assert slider_end(o, p) == (50.0, 50.0)
    o.slides = 2
    assert slider_end(o, p) == (0.0, 0.0)                       # even slides end at the head


def test_bins_round_trip():
    for d in (0.0, 5.0, 20.0, 100.0, 639.0, 900.0):
        b = dist_bin(d)
        assert 0 <= b < N_DIST
        lo = DIST_EDGES[b]
        assert lo <= max(d, 0.0) and (b == N_DIST - 1 or d < DIST_EDGES[b + 1])
    assert dist_from_bin(0, 0.7) == 0.0
    for a in np.linspace(-3.1, 3.1, 25):
        assert abs(wrap(angle_from_bin(angle_bin(a), 0.5) - a)) <= math.pi / N_ANGLE + 1e-9


def test_encode_map_moves_and_turns():
    objs = [Obj(time=0, kind=1, gap=99, gap_start=99, gap_next=1, first=True, x=100, y=100),
            Obj(time=500, kind=1, gap=1, gap_start=1, gap_next=1, x=200, y=100),
            Obj(time=1000, kind=1, gap=1, gap_start=1, gap_next=99, x=200, y=200)]
    for o in objs:
        o.ex, o.ey = o.x, o.y
    X, Y = encode_map(objs, np.array([4.5, 4.0, 180.0, 1.6]))
    assert X.shape == (3, N_FEATURES)
    assert Y[0, 1] == -1                                   # first object: no turn
    assert Y[1, 0] == dist_bin(100.0)
    assert Y[2, 1] == angle_bin(math.pi / 2)               # right, then down: +90 degrees
    assert X[2, 17] == 100.0 / 200                         # sees the previous move's distance


def test_model_shapes_and_loss():
    m = PlacementModel()
    x = torch.randn(2, 16, N_FEATURES)
    out, state = m(x)
    assert out["dist"].shape == (2, 16, N_DIST) and out["turn"].shape == (2, 16, N_ANGLE)
    y = torch.randint(0, N_ANGLE, (2, 16, 3))
    y[..., 1][:, 0] = -1
    loss, parts = placement_loss(out, y, torch.ones(2, 16, dtype=torch.bool))
    loss.backward()
    assert torch.isfinite(loss) and set(parts) == {"dist", "turn", "slider"}
    # one step at a time gives the same as the whole sequence (generation = training)
    m.eval()
    with torch.no_grad():
        full, _ = m(x[:1])
        s, steps = None, []
        for t in range(16):
            o, s = m(x[:1, t:t + 1], s)
            steps.append(o["turn"])
    assert torch.allclose(full["turn"], torch.cat(steps, 1), atol=1e-5)


def test_film_model_steps_match_and_conditions_matter():
    from osu_mapper.placement_model import PlacementConfig
    torch.manual_seed(0)
    m = PlacementModel(PlacementConfig(film=True))
    for p in m.cond[-1].parameters():          # leave the zero start: make FiLM do something
        torch.nn.init.normal_(p, std=0.1)
    m.eval()
    x = torch.randn(1, 12, N_FEATURES)
    with torch.no_grad():
        full, _ = m(x)
        s, steps = None, []
        for t in range(12):
            o, s = m(x[:, t:t + 1], s)
            steps.append(o["dist"])
        assert torch.allclose(full["dist"], torch.cat(steps, 1), atol=1e-5)
        x2 = x.clone()
        x2[..., 13] += 0.3                         # +3 stars
        assert not torch.allclose(m(x2)[0]["dist"], full["dist"])


def test_banded_placement_picks_by_stars():
    from osu_mapper.placement import BANDS
    from osu_mapper.placement_infer import BandedPlacement
    b = BandedPlacement(list(range(len(BANDS))))
    assert [b.for_stars(s) for s in (2.0, 4.0, 4.9, 5.5, 7.0, 12.0)] == [0, 1, 1, 2, 3, 3]


def test_same_rhythm_pull_leans_to_previous_distance():
    import osu_mapper.placement_infer as pinf
    from osu_mapper.placement import dist_bin
    logits = torch.zeros(N_DIST)                          # the model has no preference
    pulled = torch.softmax(pinf._pull(logits, 120.0) / pinf.TEMPERATURE, -1)
    assert int(pulled.argmax()) == dist_bin(120.0)
    assert float(pulled[0]) < 1.0 / N_DIST                # stacks are never pulled up
    far = torch.full((N_DIST,), -20.0)
    far[dist_bin(300.0)] = 0.0                            # a strong model choice still wins
    assert int(torch.softmax(pinf._pull(far, 120.0), -1).argmax()) == dist_bin(300.0)


def test_same_rhythm():
    from osu_mapper.placement_infer import same_rhythm
    objs = [Obj(time=0, kind=1, gap=99, gap_start=99, gap_next=0.5, first=True),
            Obj(time=1, kind=1, gap=0.5, gap_start=0.5, gap_next=0.5),
            Obj(time=2, kind=1, gap=0.5, gap_start=0.5, gap_next=1),
            Obj(time=3, kind=1, gap=1, gap_start=1, gap_next=0.25),
            Obj(time=4, kind=1, gap=0.25, gap_start=0.25, gap_next=0.25),
            Obj(time=5, kind=1, gap=0.25, gap_start=0.25, gap_next=99)]
    assert [same_rhythm(objs, i) for i in range(6)] == [False, False, True, False, False, False]


# v1.4.3 -------------------------------------------------------------------

def test_bend_target_for_curved_sliders():
    from osu_mapper.placement import move_targets, objects_from_beatmap  # noqa: F401
    arc = slider(0, 0, "P", [(50, 50), (100, 0)], math.pi * 50)       # half circle
    path = slider_path(arc, steps=256)
    bend = wrap(direction_along(path, from_end=True) - direction_along(path))
    assert abs(bend) > 2.5                   # about a half turn (end segments average a little)
    line = slider(0, 0, "L", [(100, 0)], 100)
    path = slider_path(line, steps=64)
    assert abs(wrap(direction_along(path, from_end=True) - direction_along(path))) < 1e-6


def test_turn_depends_on_distance_and_bend_head():
    from osu_mapper.placement_model import PlacementConfig
    torch.manual_seed(0)
    m = PlacementModel(PlacementConfig(film=True, turn_on_dist=True, bend=True))
    x = torch.randn(2, 10, N_FEATURES)
    out, _ = m(x)
    assert "turn" not in out and out["bend"].shape == (2, 10, N_ANGLE)
    y = torch.randint(0, N_ANGLE, (2, 10, 4))
    y[..., 3][:, :3] = -1
    out, _ = m(x, dist_bin=y[..., 0])
    loss, parts = placement_loss(out, y, torch.ones(2, 10, dtype=torch.bool))
    loss.backward()
    assert set(parts) == {"dist", "turn", "slider", "bend"}
    m.eval()
    with torch.no_grad():
        o, _ = m(x[:1, :1])
        near = m.turn_logits(o["hidden"], torch.tensor([[2]]))
        far = m.turn_logits(o["hidden"], torch.tensor([[30]]))
        assert near.shape == (1, 1, N_ANGLE) and not torch.allclose(near, far)
        pad = m.turn_logits(o["hidden"], torch.tensor([[-1]]))   # padding is safe
        assert torch.isfinite(pad).all()


def test_slider_shape_from_bend():
    from osu_mapper.placement_infer import MAX_BEND, slider_shape
    rng = np.random.default_rng(0)
    assert slider_shape(80, 0.05, rng) == ("arc", 0.0)              # short, no bend: straight
    shapes = {slider_shape(200, 0.05, rng)[0] for _ in range(50)}
    assert shapes == {"arc", "wave"}                                # long: straight or S-curve
    assert slider_shape(200, 1.2, rng) == ("arc", 1.2)
    assert slider_shape(200, -3.0, rng) == ("arc", -MAX_BEND)


def test_in_run():
    from osu_mapper.placement_infer import in_run
    gaps = [99, 1, 0.25, 1, 0.25, 0.25, 0.25, 1]      # a double, then a 4-note run
    objs = [Obj(time=k, kind=1, gap=g, gap_start=g, gap_next=1, first=k == 0)
            for k, g in enumerate(gaps)]
    assert [in_run(objs, i) for i in range(len(objs))] == \
        [False, False, False, False, True, True, True, False]


def test_thin_rhythm_halves_runs_without_holes():
    import osu_mapper.generate as G
    score = np.full(200, 2.0)
    singles = list(range(40, 200, 4))           # 40 single notes, under the run-share limit
    score[[192, 196]] = 1.5                     # the last two are weak (no hole: the map ends there)
    ticks = np.array(list(range(8, 16)) + singles)
    kept = G.thin_rhythm(ticks, score, len(ticks) - 2)
    assert 192 not in kept and 196 not in kept  # the weakest pattern goes first
    assert set(range(8, 16)) <= set(kept)
    score[8:16] = 1.0                           # now the stream is the weakest
    kept = G.thin_rhythm(ticks, score, len(ticks) - 2)
    # halved as a whole (a 1/2-beat run), never punched with holes
    assert [t for t in kept if t < 16] == [8, 10, 12, 14]


def test_thin_rhythm_avoids_holes():
    """v1.5: a weak note in the middle of steady 1-beat notes stays when
    dropping it would leave a 2-beat hole; a weaker-than-average note
    elsewhere goes instead."""
    import osu_mapper.generate as G
    score = np.full(200, 2.0)
    singles = list(range(0, 200, 4))
    score[100] = 1.0                             # weakest, but in the middle of steady play
    score[196] = 1.8                             # a bit weak, at the end
    kept = G.thin_rhythm(np.array(singles), score, len(singles) - 1)
    assert 100 in kept and 196 not in kept


def test_thin_rhythm_halves_half_beat_chains():
    """v1.5: a chain of 1/2-beat notes can become 1-beat notes as a whole."""
    import osu_mapper.generate as G
    score = np.full(100, 2.0)
    chain = list(range(0, 40, 2))                # 20 notes 1/2 beat apart
    score[chain[1::2]] = 1.2
    kept = G.thin_rhythm(np.array(chain), score, 10)
    assert list(kept) == chain[0::2]


def test_fill_holes_uses_near_misses():
    import osu_mapper.generate as G
    from osu_mapper.rhythm_infer import TickProbs
    n12 = 3 * 120
    start = np.zeros(n12)
    ticks = [t for t in range(0, 60, 2) if t not in (30, 32)]   # 1/2-beat chain, a 1.5-beat hole
    start[[3 * t for t in ticks]] = 0.95
    start[3 * 32] = 0.72                         # a near-miss inside the hole (0.9 of the 0.8 threshold)
    probs = TickProbs(np.arange(n12) * 10.0, start, np.zeros((n12, 2)), np.zeros(n12), np.zeros(n12))
    notes = [G.Note(tick=t, time=t * 30.0, strength=1.0) for t in ticks]
    out = G.fill_holes(notes, probs)
    assert [n.tick for n in out if 28 < n.tick < 34] == [32]
    assert G.fill_holes(notes, probs, skip=frozenset({32})) == sorted(notes, key=lambda n: n.tick)
    start[3 * 32] = 0.3                          # too unlikely: the hole stays
    assert len(G.fill_holes(notes, probs)) == len(notes)


def test_thin_rhythm_limits_run_share():
    import osu_mapper.generate as G
    score = np.full(200, 1.0)
    ticks = []
    for s in range(0, 160, 20):                 # eight 8-note streams
        ticks += list(range(s, s + 8))
        score[s:s + 8] = 3.0                    # streams look likelier than the singles
        ticks += [s + 12, s + 16]
    ticks = np.array(sorted(ticks))
    kept = G.thin_rhythm(ticks, score, 60)
    # streams look likelier, yet they are halved (past the share limit)
    # rather than every single note being dropped
    assert len(kept) == 60 and sum(t % 20 in (12, 16) for t in kept) == 16


def test_stream_stack_cap_follows_stars():
    from osu_mapper.placement_infer import stream_stack_max
    caps = [stream_stack_max(s) for s in (2.0, 4.0, 4.75, 6.0, 7.2, 9.0)]
    assert caps[0] == caps[1] == 1.0 and caps[-1] == 0.18
    assert all(a >= b for a, b in zip(caps, caps[1:]))


# v1.4.4 -------------------------------------------------------------------

def test_in_stream_move_includes_sliders():
    from osu_mapper.placement_infer import in_stream_move
    gaps = [99, 1, 0.25, 0.25, 1, 0.25]
    kinds = [1, 1, 2, 1, 1, 1]
    objs = [Obj(time=k, kind=kd, gap=g, gap_start=g, gap_next=1, first=k == 0)
            for k, (g, kd) in enumerate(zip(gaps, kinds))]
    assert [in_stream_move(objs, i) for i in range(len(objs))] == [False, False, False, True, False, False]


def test_stream_pull_patterns():
    from osu_mapper.placement import CIRCLE, SLIDER
    from osu_mapper.placement_infer import STREAM_PULL_BY_KINDS
    assert STREAM_PULL_BY_KINDS[(CIRCLE, CIRCLE, CIRCLE)] == 1.0
    assert (CIRCLE, SLIDER, CIRCLE) not in STREAM_PULL_BY_KINDS      # kicksliders stay uneven
    assert (SLIDER, CIRCLE, CIRCLE) not in STREAM_PULL_BY_KINDS


def test_max_scale_by_stars():
    from osu_mapper.generate import MAX_SCALE_BY_STARS
    f = lambda s: float(np.interp(s, *zip(*MAX_SCALE_BY_STARS)))
    assert f(3.0) == 1.35 and f(4.5) == 1.1 and f(6.0) == 1.35


def test_rollout_targets_are_human_and_p0_is_human_walk():
    from osu_mapper.placement_model import PlacementConfig
    from osu_mapper.placement_rollout import encode_rollout
    objs = [Obj(time=0, kind=1, gap=99, gap_start=99, gap_next=1, first=True, x=100, y=100),
            Obj(time=500, kind=1, gap=1, gap_start=1, gap_next=1, x=200, y=100),
            Obj(time=1000, kind=1, gap=1, gap_start=1, gap_next=1, x=200, y=200),
            Obj(time=1500, kind=1, gap=1, gap_start=1, gap_next=99, x=300, y=250)]
    for o in objs:
        o.ex, o.ey = o.x, o.y
    cond = np.array([4.5, 4.0, 180.0, 1.6])
    X0, Y0 = encode_map(objs, cond)
    torch.manual_seed(0)
    m = PlacementModel(PlacementConfig(film=True, turn_on_dist=True, bend=True)).eval()
    X, Y = encode_rollout(objs, cond, m, np.random.default_rng(0), p_model=0.0)
    assert (Y == Y0).all() and np.allclose(X, X0, atol=1e-5)
    X, Y = encode_rollout(objs, cond, m, np.random.default_rng(0), p_model=1.0)
    assert (Y == Y0).all() and not np.allclose(X, X0)
    assert (X[:, 21] >= 0).all() and (X[:, 21] <= 1).all()           # stays in the playfield


# v1.4.5 -------------------------------------------------------------------

def test_stream_scale_only_for_fast_songs():
    from osu_mapper.placement_infer import STREAM_SCALE, STREAM_SCALE_BPM
    f = lambda bpm: float(np.interp(bpm, STREAM_SCALE_BPM, STREAM_SCALE))
    assert f(120) == 1.0 and f(140) == 1.0          # slow songs: 1/4 notes are spaced rhythms
    assert f(160) == 0.7 and f(222) == 0.7
    assert 0.7 < f(150) < 1.0


def test_place_with_model_narrows_streams_at_high_bpm():
    import osu_mapper.placement_infer as P
    from osu_mapper.generate import Note, Settings

    class Stub(torch.nn.Module):     # always a 60 px move, turning 0.5 rad (stays on the field)
        def forward(self, x, state=None, dist_bin=None):
            dist = torch.full((1, 1, N_DIST), -30.0); dist[..., dist_bin_of(60.0)] = 30.0
            turn = torch.full((1, 1, N_ANGLE), -30.0); turn[..., angle_bin(0.5)] = 30.0
            return {"dist": dist, "turn": turn, "slider": torch.zeros(1, 1, N_ANGLE),
                    "hidden": torch.zeros(1, 1, 4)}, state

    dist_bin_of = dist_bin

    def stream_moves(bpm):
        notes = [Note(tick=t, time=t * 15000.0 / bpm, strength=1.0, new_combo=t == 0, nc_prob=0.5)
                 for t in range(3)]                  # two moves: clear of the walls
        floor, P.STREAM_STACK_FLOOR = P.STREAM_STACK_FLOOR, 0.0     # never stack: only distances
        try:
            stats = P.place_with_model(notes, Settings.for_stars(6.0, bpm=bpm), np.random.default_rng(0),
                                       1.0, Stub(), bpm)
        finally:
            P.STREAM_STACK_FLOOR = floor
        assert stats["fallback"] == 0
        return np.median([math.dist(a.pos, b.pos) for a, b in zip(notes, notes[1:])])

    assert 0.65 < stream_moves(200.0) / stream_moves(120.0) < 0.75      # x0.7 above 160 BPM


def test_calm_weight_fades_out_by_stars():
    from osu_mapper.placement_infer import CALM_STARS, calm_weight

    lo, hi = CALM_STARS
    assert calm_weight(lo - 1) == 1.0
    assert calm_weight(lo) == 1.0
    assert 0.0 < calm_weight((lo + hi) / 2) < 1.0
    assert calm_weight(hi) == 0.0
    assert calm_weight(7.0) == 0.0


def test_sharp_bins_are_turns_over_120_degrees():
    import math

    from osu_mapper.placement import angle_from_bin
    from osu_mapper.placement_infer import _SHARP_BINS

    for b, sharp in enumerate(_SHARP_BINS.tolist()):
        assert sharp == (abs(angle_from_bin(b, 0.5)) > math.radians(120))
    assert 0 < sum(_SHARP_BINS.tolist()) < 36


def test_phrases_split_on_plan_ticks_and_first_notes():
    import osu_mapper.placement_infer as P
    from osu_mapper.generate import Note

    ticks = [0, 8, 16, 30, 32, 40, 200, 204]          # 200: after a long gap, a first note
    notes = [Note(tick=t, time=t * 125.0, strength=1.0, new_combo=False, nc_prob=0.1) for t in ticks]
    objs = P.note_objects(notes)
    assert objs[6].first
    assert P._phrases(notes, objs) == [(0, 4), (4, 6), (6, 8)]


def test_phrase_planning_keeps_the_phrase_with_fewest_redraws():
    import osu_mapper.placement_infer as P
    from osu_mapper.generate import Note, Settings

    class Stub(torch.nn.Module):   # 80 or 400 px moves, even odds: long moves hit the walls
        def forward(self, x, state=None, db=None):
            dist = torch.full((1, 1, N_DIST), -30.0)
            dist[..., dist_bin(80.0)] = 0.0; dist[..., dist_bin(400.0)] = 0.0
            return {"dist": dist, "turn": torch.zeros(1, 1, N_ANGLE), "slider": torch.zeros(1, 1, N_ANGLE),
                    "hidden": torch.zeros(1, 1, 4)}, state

    def placed(k):
        notes = [Note(tick=t, time=t * 125.0, strength=1.0, new_combo=t == 0, nc_prob=0.1)
                 for t in range(0, 64, 4)]
        old = P.PLAN_K, P.PLAN_SCORE
        P.PLAN_K, P.PLAN_SCORE = k, "tries"
        trace = []
        try:
            stats = P.place_with_model(notes, Settings.for_stars(4.0, bpm=120.0), np.random.default_rng(1),
                                       1.0, Stub(), 120.0, trace)
        finally:
            P.PLAN_K, P.PLAN_SCORE = old
        assert stats["model"] + stats["fallback"] == len(notes)
        assert all(0 <= n.pos[0] <= 512 and 0 <= n.pos[1] <= 384 for n in notes)
        assert len(trace) == len(notes) - 1
        return sum(t["tries"] - 1 for t in trace)

    assert placed(8) < placed(1)    # the kept phrases fit with fewer redraws


def test_plan_settings_by_stars_and_override():
    import osu_mapper.placement_infer as P
    assert P.plan_settings(3.5) == (8, "tries")
    assert P.plan_settings(4.0) == (1, "lp")
    assert P.plan_settings(6.0) == (1, "lp")
    old = P.PLAN_K
    P.PLAN_K = 1
    try:
        assert P.plan_settings(6.0) == (1, "lp")
    finally:
        P.PLAN_K = old


def test_transformer_step_by_step_matches_full_sequence_past_the_window():
    from osu_mapper.placement_model import PlacementConfig, build_model
    torch.manual_seed(0)
    m = build_model(PlacementConfig(arch="transformer", hidden=32, layers=2, heads=2, window=6)).eval()
    x = torch.randn(1, 15, N_FEATURES)
    with torch.no_grad():
        full, _ = m(x, dist_bin=torch.zeros(1, 15, dtype=torch.long))
        state, steps = None, []
        for t in range(15):
            o, new = m(x[:, t:t + 1], state)
            assert new is not state and new["pos"] == t + 1   # a fresh state: planning can branch
            steps.append(o["dist"]); state = new
    assert torch.allclose(torch.cat(steps, 1), full["dist"], atol=1e-5)
    assert set(full) >= {"dist", "turn", "slider", "bend", "hidden"}


def test_audio_inputs_follow_loudness_and_density():
    from osu_mapper.features import CHANNELS, CH_RMS, DB_FLOOR, FRAME_MS
    from osu_mapper.placement import N_AUDIO, audio_inputs
    T = int(20000 / FRAME_MS)
    feats = np.full((CHANNELS, T), DB_FLOOR, np.float32)
    feats[CH_RMS, : T // 2] = -40.0          # quiet first half
    feats[CH_RMS, T // 2:] = 0.0             # loud second half
    times = np.r_[np.arange(0, 10000, 1000.0), np.arange(10000, 20000, 250.0)]   # sparse, then dense
    a = audio_inputs(times, 120.0, feats)
    assert a.shape == (len(times), N_AUDIO)
    quiet, loud = a[2], a[-10]
    assert loud[0] > quiet[0] and loud[2] > 0 > quiet[2]
    assert loud[5] > quiet[5] and loud[6] > 0 > quiet[6]
    assert not audio_inputs(times, 120.0)[:, :5].any()   # no audio: audio columns 0


def test_models_before_v16_ignore_the_audio_columns():
    from osu_mapper.placement import N_BASE
    from osu_mapper.placement_model import PlacementConfig, build_model
    torch.manual_seed(0)
    for cfg in (PlacementConfig(hidden=16, film=True, turn_on_dist=True, bend=True),
                PlacementConfig(arch="transformer", hidden=16, layers=1, heads=2, turn_on_dist=True, bend=True)):
        m = build_model(cfg).eval()
        x = torch.randn(1, 5, N_FEATURES)
        y = x.clone()
        y[..., N_BASE:] = 0
        with torch.no_grad():
            assert torch.allclose(m(x)[0]["dist"], m(y)[0]["dist"])
    m = build_model(PlacementConfig(arch="transformer", hidden=16, layers=1, heads=2, n_audio=7)).eval()
    with torch.no_grad():
        assert not torch.allclose(m(x)[0]["dist"], m(y)[0]["dist"])
