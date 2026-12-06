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
