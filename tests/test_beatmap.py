import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from osu_mapper.beatmap import Beatmap, HitObject, TimingPoint  # noqa: E402
from roundtrip_check import check, decode  # noqa: E402

FIXTURES = sorted((ROOT / "tests" / "fixtures").glob("*.osu"))


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.name)
def test_roundtrip(path):
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    problems, _warnings = check(path.name, text, None)
    assert problems == []


def test_circle():
    h = HitObject.parse("256,192,1000,5,2,0:0:0:0:")
    assert h.kind == "circle" and h.new_combo and h.hitsound == 2
    assert h.write() == "256,192,1000,5,2,0:0:0:0:"


def test_slider():
    line = "100,100,2000,2,0,B|200:200|250:200|250:200|300:150,2,310.123,2|0|0,0:0|0:0|0:2,0:0:0:0:"
    h = HitObject.parse(line)
    assert h.kind == "slider" and h.slides == 2 and h.curve_type == "B"
    assert h.curve_points[0] == (200, 200)
    assert h.write() == line


def test_spinner():
    h = HitObject.parse("256,192,5000,12,0,8000,0:0:0:0:")
    assert h.kind == "spinner" and h.end_time == 8000
    assert h.write() == "256,192,5000,12,0,8000,0:0:0:0:"


def test_timing_point():
    tp = TimingPoint.parse("1000,333.333333333333,4,2,1,60,1,0")
    assert abs(tp.bpm - 180) < 1e-6
    sv = TimingPoint.parse("2000,-50,4,2,1,60,0,1")
    assert sv.slider_velocity == 2.0 and sv.kiai and sv.bpm is None


# -- timing ----------------------------------------------------------------

FIX = ROOT / "tests" / "fixtures"
RENATUS = FIX / "Soleily - Renatus (Gamu) [Insane].osu"
RENGETSU = FIX / "Kozato snow - Rengetsu Ouka (_Kiva) [Yuki YukI].osu"
UNFORGIVING = FIX / "Within Temptation - The Unforgiving (Armin) [Marathon].osu"


def test_single_bpm_folds_half_time():
    bm = Beatmap.load(RENATUS)  # 182 <-> 91 BPM: same beat grid
    assert bm.is_single_bpm()
    assert not bm.is_single_bpm(fold_octaves=False)
    assert bm.main_bpm == 182.0
    assert not Beatmap.load(UNFORGIVING).is_single_bpm()


def test_beat_position_follows_offset_resets():
    # One BPM, but later timing points are re-placed up to ~13 ms off the
    # first point's grid. Per-section beat positions keep every object on a
    # 1/12 or 1/16 tick; a single BPM + offset would not.
    bm = Beatmap.load(RENGETSU)
    idx = bm.timing()
    first = idx.sections[0]

    def off_ms(beats, bl):
        return min(abs(beats * k - round(beats * k)) / k for k in (12, 16)) * bl

    per_section = [off_ms(idx.beat_position(o.time)[1], idx.beat_length_at(o.time))
                   for o in bm.hit_objects]
    one_offset = [off_ms((o.time - first.time) / first.beat_length, first.beat_length)
                  for o in bm.hit_objects]
    assert max(per_section) <= 2
    assert max(one_offset) > 5


def test_nan_timing_points():
    bm = Beatmap.load(FIX / "nan-control-points.osu")
    idx = bm.timing()
    assert len(idx.sections) == 1                 # NaN BPM point rejected
    assert idx.beat_length_at(0) == 500           # before first: use first
    assert idx.slider_velocity_at(2000) == 1.0    # NaN SV -> 1.0
    assert idx.slider_velocity_at(3000) == 1.0


def test_slider_velocity_values_and_clamp():
    idx = Beatmap.load(FIX / "controlpoint-difficulty-multiplier.osu").timing()
    assert idx.slider_velocity_at(1000) == 10.0
    assert idx.slider_velocity_at(2000) == pytest.approx(100 / 54)
    assert idx.slider_velocity_at(3000) == 0.5


def test_uninherited_point_resets_slider_velocity():
    idx = Beatmap.load(FIX / "timingpoint-speedmultiplier-reset.osu").timing()
    assert idx.slider_velocity_at(0) == 0.5
    assert idx.slider_velocity_at(2000) == 1.0


def test_slider_end_time():
    bm = Beatmap.parse(
        "osu file format v14\n[Difficulty]\nSliderMultiplier:1.4\n"
        "[TimingPoints]\n0,500,4,2,0,100,1,0\n1000,-50,4,2,0,100,0,0\n"
        "[HitObjects]\n100,100,1000,2,0,L|240:100,2,140\n300,300,3000,1,0,0:0:0:0:\n")
    slider, circle = bm.hit_objects
    # 140 px at 1.4 * 100 * 2.0 px/beat = 0.5 beat = 250 ms, two passes
    assert bm.end_time(slider) == 1500
    assert bm.end_time(circle) == 3000
    assert bm.last_end_time == 3000


def test_slider_end_time_clamped_sv():
    bm = Beatmap.load(FIX / "custom-slider-length.osu")
    # SV -10000 clamps to 0.1: 159.375 / (1.7 * 100 * 0.1) beats * 333.33 ms
    assert bm.end_time(bm.hit_objects[0]) == pytest.approx(29 + 3125)


def test_hold_with_float_end_time():
    h = HitObject.parse("64,192,1000,128,0,1500.5:0:0:0:0:")
    assert h.end_time == 1500


# -- round-trip checker ----------------------------------------------------

def test_checker_catches_events_change(monkeypatch):
    text = RENATUS.read_text(encoding="utf-8-sig")
    real_write = Beatmap.write

    def lossy_write(self):
        self.raw["Events"] = self.raw["Events"][:-1]
        return real_write(self)

    monkeypatch.setattr(Beatmap, "write", lossy_write)
    problems, _ = check("x.osu", text, None)
    assert any(p.startswith("[Events]") for p in problems)


def test_checker_catches_unstable_output(monkeypatch):
    text = RENATUS.read_text(encoding="utf-8-sig")
    real_write = Beatmap.write
    calls = []

    def drifting_write(self):
        calls.append(1)
        out = real_write(self)
        return out if len(calls) == 1 else out.replace("[Colours]", "[Colours]\r\nX: 1")

    monkeypatch.setattr(Beatmap, "write", drifting_write)
    problems, _ = check("x.osu", text, None)
    assert any(p.startswith("output not stable") for p in problems)


def test_checker_flags_non_utf8():
    text, lossy = decode("[Metadata]\nTitle:caf\xe9\n".encode("latin-1"))
    assert lossy
    problems, warnings = check("x.osu", text, None, lossy)
    assert any("UTF-8" in w for w in warnings)
