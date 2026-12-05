from pathlib import Path

from osu_mapper import Beatmap
from osu_mapper.snaps import analyse, snap_divisor

FIX = Path(__file__).resolve().parent / "fixtures"


def test_snap_divisor_picks_coarsest():
    bl = 500.0
    assert snap_divisor(3.0, bl) == 1
    assert snap_divisor(2.5, bl) == 2
    assert snap_divisor(2.25, bl) == 4
    assert snap_divisor(1 / 3, bl) == 3
    assert snap_divisor(1 / 6, bl) == 6
    assert snap_divisor(1 / 8, bl) == 8
    assert snap_divisor(0.5 + 1 / bl, bl) == 2       # 1 ms late: still 1/2
    assert snap_divisor(0.5 + 3 / bl, bl) is None    # 3 ms late: off grid
    assert snap_divisor(-0.5, bl) == 2               # before the timing point


def test_analyse_slider_end_and_gaps():
    bm = Beatmap.parse(
        "osu file format v14\n[Difficulty]\nSliderMultiplier:1.4\n"
        "[TimingPoints]\n0,500,4,2,0,100,1,0\n"
        "[HitObjects]\n100,100,1000,2,0,L|170:100,1,70\n300,300,1500,1,0,0:0:0:0:\n")
    a, b = analyse(bm)
    assert (a.snap, a.end_time, a.end_snap) == (1, 1250, 2)   # 70 px = 1/2 beat
    assert a.gap_beats is None
    assert (b.snap, b.gap_beats, b.rest_beats) == (1, 1.0, 0.5)


def test_ranked_map_is_on_grid():
    bm = Beatmap.load(FIX / "Kozato snow - Rengetsu Ouka (_Kiva) [Yuki YukI].osu")
    snaps = analyse(bm)
    assert len(snaps) == len(bm.hit_objects)
    assert all(s.snap is not None for s in snaps)
