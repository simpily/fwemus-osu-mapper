from pathlib import Path

import pytest

from osu_mapper import Beatmap
from osu_mapper.metrics import map_stats, rhythm_f1

FIX = Path(__file__).resolve().parent / "fixtures"


def test_rhythm_f1_matches_one_to_one():
    f = rhythm_f1([100, 200, 300, 400], [105, 190, 330, 400, 500], tol_ms=20)
    assert f.matched == 3                      # 100, 200, 400; 300 is 30 ms off
    assert f.precision == pytest.approx(3 / 4)
    assert f.recall == pytest.approx(3 / 5)
    assert rhythm_f1([100, 101], [100], 20).matched == 1   # no double counting
    assert rhythm_f1([], [100]).f1 == 0.0


def test_map_stats_on_ranked_map():
    s = map_stats(Beatmap.load(FIX / "Soleily - Renatus (Gamu) [Insane].osu"))
    assert s["objects"] > 500
    assert s["out_of_field"] == 0 and s["off_grid"] == 0 and s["time_overlaps"] == 0
    assert 0 < s["slider_share"] < 1 and s["half_beat_spacing"] > 0
