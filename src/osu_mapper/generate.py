"""Audio -> beatmap. v1 uses hand-written rules for everything; v1.2 (roadmap
step 10) takes steps 2-3 (rhythm, sliders) and the new combos from the
trained rhythm model instead (pass `probs` from rhythm_infer.predict_song).

Pipeline (v1):
  1. timing: one BPM + offset (audio.estimate_timing)
  2. rhythm: score every 1/4 tick by onset strength, pick 1/1 and 1/2 notes up
     to a target density, add 1/4 notes only between two picked notes
     (triples and short streams), fill long gaps while the music is loud
  3. types: a note followed by a gap of at least 1 beat can become a
     slider ending 1/2 beat before the next note; the most sustained ones
     (loudest between the two notes) become sliders, up to a target share
  4. placement: a walk across the 512x384 playfield; distance grows with the
     time gap, direction turns by a random amount, and candidates that leave
     the playfield or land on a recent object are rejected
  5. combos (new combo on the first object of each bar), simple hitsounds
  6. optional star calibration: rescale spacing until rosu-pp gives the
     target star rating

v1.2 differences: the notes are the model's most likely ticks on the 1/4 grid
(as many as it gives p > 0.8, scaled by the star calibration), a note
becomes a slider where the model says slider, ending at the tick the model
finds most likely for an end (before the next note, at most 2 beats), and
new combos follow the model (p > 0.5, at most 16 objects per combo).

Targets per star rating (density, CS/AR/OD/HP, slider velocity, spacing)
come from the ranked dataset (3-5.5 stars, step 4 of the roadmap; 5.5-8 stars added in v1.6).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

import numpy as np

from .audio import OFFSET_BIAS_MS, Audio, TimingEstimate, sample_max, sample_mean
from .beatmap import CIRCLE, NEW_COMBO, SLIDER, Beatmap, HitObject, HitSample, TimingPoint

PLAY_W, PLAY_H = 512, 384
CREATOR = "fwemu's osu! mapper"
MAPPER_NAME = "fwemu"

# Usual osu!standard difficulty names by star rating
_DIFF_NAMES = [(2.0, "Easy"), (2.7, "Normal"), (4.0, "Hard"), (5.3, "Insane"),
               (6.5, "Expert"), (float("inf"), "Expert+")]


def difficulty_name(stars: float, mapper: str = MAPPER_NAME) -> str:
    """e.g. 4.6 stars -> "fwemu's Insane"."""
    tier = next(name for limit, name in _DIFF_NAMES if stars < limit)
    return f"{mapper}'s {tier}" if mapper else tier
MARGIN = 16

# Medians of the ranked maps in each star band (data/processed, step 4)
#        stars, obj/beat,  cs,   ar,   od,  hp,   sv, px per 1/2-beat gap, slider share
_TABLE = [(3.25, 1.03, 3.6, 7.5, 6.0, 4.5, 1.30, 90, 0.52),
          (3.75, 0.99, 3.6, 8.0, 6.0, 4.0, 1.40, 89, 0.57),
          (4.25, 1.13, 3.8, 8.45, 7.6, 5.0, 1.60, 127, 0.47),
          (4.75, 1.30, 3.8, 9.0, 8.0, 5.0, 1.68, 136, 0.41),
          (5.25, 1.34, 4.0, 9.0, 8.45, 5.0, 1.66, 145, 0.42),
          # v1.6: 5.5-8 stars (single-BPM ranked maps; spacing and slider share from val)
          (5.75, 1.40, 4.0, 9.2, 8.6, 5.0, 1.80, 166, 0.44),
          (6.25, 1.45, 4.0, 9.4, 9.0, 5.0, 1.80, 160, 0.44),
          (6.75, 1.50, 4.0, 9.5, 9.0, 5.0, 1.80, 173, 0.37),
          (7.25, 1.50, 4.0, 9.6, 9.2, 5.0, 1.90, 183, 0.35),
          (7.75, 1.55, 4.0, 9.8, 9.5, 5.0, 1.80, 183, 0.31)]


@dataclass
class Settings:
    stars: float = 4.5
    density: float = 1.2           # objects per beat in loud sections
    cs: float = 3.8
    ar: float = 9.0
    od: float = 8.0
    hp: float = 5.0
    slider_multiplier: float = 1.6
    spacing: float = 130.0         # px between notes 1/2 beat apart
    slider_share: float = 0.45
    quarter_share: float = 0.10    # share of notes on 1/4 ticks
    repeat_share: float = 0.10     # share of sliders with a repeat
    loud_db: float = -32.0         # quieter than this (vs the loudest beat) = no notes
    seed: int = 0

    @classmethod
    def for_stars(cls, stars: float, bpm: Optional[float] = None, sv_from_bpm: bool = False,
                  **overrides) -> "Settings":
        """Settings for a star target. With bpm, density comes from a fit on
        the ranked maps (objects per beat = 1.669 + 0.256*stars - 0.0086*bpm,
        R^2 0.80): faster songs get fewer notes per beat.

        sv_from_bpm (v1.2.1): the slider multiplier gives the slider speed
        ranked maps use at this BPM and star rating (px/s = 20.2 + 1.066*bpm
        + 57.5*stars, 914 maps of 3-5.5 stars, R^2 0.49): fast songs get
        slower sliders per beat, slow songs faster ones. Without it the
        multiplier depends on stars only (v1), which made 224 BPM sliders
        612 px/s, faster than almost any ranked map."""
        xs = [r[0] for r in _TABLE]
        col = lambda i: float(np.interp(stars, xs, [r[i] for r in _TABLE]))  # noqa: E731
        s = cls(stars=stars, density=col(1), cs=round(col(2), 1), ar=round(col(3), 1),
                od=round(col(4), 1), hp=round(col(5), 1), slider_multiplier=round(col(6), 2),
                spacing=col(7), slider_share=col(8))
        if bpm:
            s.density = float(np.clip(1.669 + 0.256 * stars - 0.0086 * bpm, 0.6, 2.0))
        if bpm and sv_from_bpm:
            s.slider_multiplier = slider_multiplier_for(bpm, stars)
        return replace(s, **overrides)


def slider_multiplier_for(bpm: float, stars: float) -> float:
    px_per_s = 20.2 + 1.066 * bpm + 57.5 * stars
    return round(float(np.clip(px_per_s * 60 / (100 * bpm), 0.8, 2.6)), 2)


@dataclass
class Note:
    tick: int                      # index on the 1/4 grid
    time: float
    strength: float
    slider_beats: float = 0.0      # 0 = circle
    slides: int = 1
    new_combo: bool = False
    hitsound: int = 0
    pos: tuple[float, float] = (0.0, 0.0)
    curve: list = field(default_factory=list)
    curve_type: str = "L"
    end_pos: tuple[float, float] = (0.0, 0.0)
    nc_prob: Optional[float] = None   # v1.2: the model's new-combo probability


# --------------------------------------------------------------------------
# Rhythm
# --------------------------------------------------------------------------

def tick_times(timing: TimingEstimate, duration_ms: float) -> np.ndarray:
    step = timing.beat_length / 4
    first = timing.offset_ms % timing.beat_length
    return np.arange(first, duration_ms - 500, step)


def pick_rhythm(audio: Audio, timing: TimingEstimate, st: Settings) -> list[Note]:
    bl = timing.beat_length
    times = tick_times(timing, audio.duration_ms)
    n = len(times)
    k = np.arange(n)
    # Ticks are where ranked maps put notes, which is OFFSET_BIAS_MS before
    # the onset envelope registers the sound: read the audio features there.
    # (Reading them at the tick itself made note choice no better than
    # chance: AUC 0.32 vs 0.85 for predicting human notes.)
    at = times - OFFSET_BIAS_MS
    # Loudness over the surrounding beat decides where notes are allowed
    loud = sample_mean(audio.rms_db, at - bl / 2, at + bl / 2) > st.loud_db
    # Onset strength at each tick, normalised by the local level (+-4 beats)
    raw = sample_max(audio.onset_env, at, 15.0)
    local = np.array([np.percentile(raw[max(0, i - 16):i + 17], 90) for i in range(n)])
    strength = np.clip(raw / (local + 1e-9), 0, 2)
    strength[~loud] = 0

    on_beat, on_half, quarter = (k % 4 == 0), (k % 4 == 2), (k % 2 == 1)
    weight = np.where(on_beat, 1.0, np.where(on_half, 0.85, 0.0))
    score = strength * weight

    active_beats = loud.sum() / 4
    target = int(st.density * active_beats)
    n_quarter = int(st.quarter_share * target)
    chosen = np.zeros(n, bool)
    order = np.argsort(-score)
    chosen[order[:max(0, target - n_quarter)]] = True
    chosen &= score > 0

    # 1/4 notes only between two chosen notes 1/2 beat apart (makes triples;
    # neighbouring triples join into short streams)
    cand = [i for i in np.flatnonzero(quarter & loud)
            if 0 < i < n - 1 and chosen[i - 1] and chosen[i + 1]]
    cand.sort(key=lambda i: -strength[i])
    for i in cand[:n_quarter]:
        chosen[i] = True

    # Fill gaps over 2 beats inside loud parts with the strongest beat/half tick
    changed = True
    while changed:
        changed = False
        idx = np.flatnonzero(chosen)
        for a, b in zip(idx, idx[1:]):
            if b - a > 8 and loud[a:b].all():
                inner = [i for i in range(a + 2, b - 1) if i % 2 == 0]
                if inner:
                    best = max(inner, key=lambda i: (strength[i] + (0.1 if i % 4 == 0 else 0)))
                    chosen[best] = True
                    changed = True
    return [Note(tick=int(i), time=float(times[i]), strength=float(strength[i]))
            for i in np.flatnonzero(chosen)]


def assign_sliders(notes: list[Note], audio: Audio, timing: TimingEstimate,
                   st: Settings, rng: np.random.Generator) -> list[Note]:
    """Make sliders, up to st.slider_share of the objects. Returns the new
    note list (pairing removes notes).

    1. Notes with room after them (gap >= 3/4 beat) become sliders ending 1/2
       beat (or 1/4) before the next note; the most sustained go first.
    2. If that's not enough (dense maps have few long gaps), note pairs 1/2
       or 1 beat apart become one slider whose end is where the second note
       was; pairs whose second note is the weakest sound go first.
    """
    bl = timing.beat_length
    target = int(st.slider_share * len(notes))
    cands = []
    for a, b in zip(notes, notes[1:]):
        gap = (b.tick - a.tick) / 4
        if gap >= 0.75:
            length = 0.5 if gap < 1.0 else min(gap - 0.5, 1.0 if gap < 3 else 2.0)
            t0 = a.time - OFFSET_BIAS_MS
            sustain = float(sample_mean(audio.rms_db, np.array([t0]),
                                        np.array([t0 + length * bl]))[0])
            cands.append((sustain, a, length))
    cands.sort(key=lambda c: -c[0])
    made = 0
    for _, note, length in cands[:target]:
        note.slider_beats = length
        made += 1

    if made < target:
        drop = set()
        pairs = []
        for i in range(len(notes) - 2):
            a, b, c = notes[i], notes[i + 1], notes[i + 2]
            ab, bc = (b.tick - a.tick) / 4, (c.tick - b.tick) / 4
            if ab in (0.5, 1.0) and bc >= 0.5 and not a.slider_beats and not b.slider_beats \
                    and b.strength < a.strength:
                pairs.append((b.strength, i))
        pairs.sort()
        for _, i in pairs:
            if made >= target:
                break
            if i in drop or i + 1 in drop or (i - 1 in drop) or notes[i].slider_beats:
                continue  # each note in at most one pair
            notes[i].slider_beats = (notes[i + 1].tick - notes[i].tick) / 4
            drop.add(i + 1)
            made += 1
        notes = [n for j, n in enumerate(notes) if j not in drop]

    add_repeats(notes, st, rng)
    return notes


def add_repeats(notes: list[Note], st: Settings, rng: np.random.Generator) -> None:
    for n in notes:  # some long sliders get a repeat instead
        if n.slider_beats >= 1.0 and rng.random() < st.repeat_share * 2:
            n.slides = 2
            n.slider_beats /= 2


# --------------------------------------------------------------------------
# v1.2: rhythm and sliders from the model
# --------------------------------------------------------------------------

MAX_COMBO = 16
# v1.5.2: the new-combo cutoff on the model's probability, by stars
# (interpolated between NC_STARS). A fixed 0.5 gave combos too short on
# easy maps and too long on hard ones (val, step 12 in the roadmap).
NC_STARS = (2.5, 3.5, 4.5, 5.5, 6.5)   # fit on val new_combo_share by band
NC_CUTOFF = (0.65, 0.5, 0.4, 0.4, 0.45)


def nc_cutoff(stars: Optional[float]) -> float:
    if stars is None:
        return 0.5
    return float(np.interp(stars, NC_STARS, NC_CUTOFF))
# The start head was trained with positive weight 4, which moves its
# probabilities up: p > 0.8 (sigmoid(log 4)) is where a calibrated model
# would say 0.5. It matches human density: 0.96x on the validation songs,
# 0.99x on the test songs (p > 0.5 gives 1.5x).
DENSITY_THRESHOLD = 0.8
# The model is shy of 1/4 notes: at 0.8 it places 0.61x the human's 1/4
# notes (validation songs). 0.65 on 1/4 ticks gives about 1.0x with the same
# F1 (0.737 vs 0.736).
QUARTER_THRESHOLD = 0.65
# v1.6: on hard maps the model is shyer still. At 6* and above, 0.65 gave
# about half the ranked share of 1/4 notes (val 6*+: 3.2% vs 5.9%; 7*+
# speed stars 3.08 vs 3.39), so the stars came from jumps alone. 0.5 matches
# (5.3%; aim 3.54 vs 3.55, speed 2.87 vs 2.91); 0.4 overshoots (7.8%).
QUARTER_STARS = (5.5, 6.0)
QUARTER_BY_STARS = (QUARTER_THRESHOLD, 0.5)


def quarter_threshold(stars: Optional[float]) -> float:
    """Threshold on 1/4 ticks for a map of `stars` (QUARTER_THRESHOLD
    when stars is None)."""
    if stars is None:
        return QUARTER_THRESHOLD
    return float(np.interp(stars, QUARTER_STARS, QUARTER_BY_STARS))
# v1.5 rhythm holes: a gap of 1-2.5 beats inside steady play feels like a
# pause (metrics.pause_stats has the full rule)
HOLE_TICKS = (4, 10)    # start-to-start (cut) or end-to-start (fill) gap, in 1/4 beats
HOLE_AROUND = 4         # start gaps looked at on each side
HOLE_COST = 10.0        # the cut makes a hole only when every other choice would
FILL_MIN = 0.85         # a hole is filled with the best tick scoring at least this (1 = threshold;
                        # tuned on val: 0.5 / 0.7 / 0.8 / 0.85 gave 0.22 / 0.38 / 0.59 / 0.70 pauses a
                        # minute, ranked 0.60; 0.85 is closest in every BPM band)
CUT_CHAINS = True       # the cut may turn a 1/2-beat chain into 1-beat notes
MAX_SLIDE_BEATS = 1.0   # ranked 3.5-5.5 star maps: 1-3% of slides are longer
MAX_RUN_SHARE = 0.25    # v1.4.3: when notes are cut, runs of 3+ keep at most 25% of them
                        # (ranked 7* maps at 200-245 BPM: median 19%)
MAX_SCALE_BY_STARS = ((3.5, 1.35), (4.0, 1.1), (5.0, 1.1), (5.5, 1.35))   # v1.4.4: see generate()
MIN_SCALE_BY_STARS = ((6.5, 0.8), (7.0, 0.9))   # v1.6.1: see generate()
MIN_SCALE_KEEP = 0.6    # v1.6.1: ... unless the map then has under this share of ranked's notes per beat
QUARTER_FILL_MIN = 2     # 1/4 beats: shortest slider made only to reach SLIDER_SHARE
SHORT_END_MIN = 0.2     # end probability a 1/4-beat slider needs when shortened to fit
# Slider share per map: the 10th-90th percentile of ranked 3.5-5.5 star maps
# (958 maps, median 0.46). The model's own share swings past both ends on
# single songs (One Last Kiss 0.83, Fatal 0.17 in v1.3 tests).
SLIDER_SHARE = (0.32, 0.61)


def tick_scores(probs, stars: Optional[float] = None) -> np.ndarray:
    """The model's start probability on each 1/4-grid tick over its
    threshold (DENSITY_THRESHOLD, or quarter_threshold(stars) on 1/4 ticks)."""
    p4 = probs.start[::3]
    return p4 / np.where(np.arange(len(p4)) % 2 == 1, quarter_threshold(stars), DENSITY_THRESHOLD)


def model_rhythm(probs, count: Optional[int] = None, stars: Optional[float] = None) -> list[Note]:
    """Notes on the 1/4 grid (every third 1/12 tick): the `count` most likely
    ticks, or those above their threshold (DENSITY_THRESHOLD, or
    QUARTER_THRESHOLD on 1/4 ticks); with a count, ticks are ranked by
    probability over threshold. 1/3 and 1/6 ticks are skipped (the model
    picks them for under 2% of human triplets: step 9)."""
    from .rhythm_eval import pick_starts

    p4 = probs.start[::3]
    score = tick_scores(probs, stars)   # >= 1: a note; ranked by score when a count is set
    base = pick_starts(score, threshold=1.0, min_gap=1)
    if count is not None and count < len(base):
        ticks = thin_rhythm(base, score, count)
    else:
        ticks = pick_starts(score, threshold=None if count else 1.0, count=count, min_gap=1)
    return [Note(tick=int(q), time=float(probs.time_ms[3 * q]), strength=float(2 * p4[q]),
                 nc_prob=float(probs.new_combo[3 * q])) for q in ticks]


def thin_rhythm(ticks: np.ndarray, score: np.ndarray, count: int) -> np.ndarray:
    """Keep about `count` of the 1/4-grid ticks by simplifying whole patterns,
    the way mappers make an easier difficulty (v1.4.3):
      - a run of 3+ notes 1/4 beat apart is halved: its in-between notes
        go and the rest become 1/2-beat notes (or it stays whole)
      - a double (two notes 1/4 apart) loses its weaker note
      - a single note is dropped
    The pattern whose removed notes are least likely goes first, except that
    runs of 3+ may hold at most MAX_RUN_SHARE of the notes: past that the
    weakest run is halved. (At high BPM streams cost far more stars than
    single notes, so without the limit the cut drops single notes until
    little but streams is left.) Removing the least likely notes one by one
    (v1.4-v1.4.2) punched holes in streams: FREEDOM DiVE 7.2* had 31% of
    its notes in doubles and 25% in 3-4 note bursts (ranked 7* maps at
    200-245 BPM: 2% and 9%)."""
    alive = sorted(int(t) for t in ticks)
    while len(alive) > count:
        best = best_run = None
        in_runs = 0
        cands = []                     # (first index, last index, ticks to drop, run of 3+)
        i = 0
        while i < len(alive):          # walk the runs of consecutive ticks
            j = i
            while j + 1 < len(alive) and alive[j + 1] - alive[j] == 1:
                j += 1
            run = alive[i:j + 1]
            if len(run) == 1:
                drop = run
            elif len(run) == 2:
                drop = [min(run, key=lambda t: score[t])]
            else:
                drop = [t for t in run if t % 2 == 1] or run[1::2]
                in_runs += len(run)
            cands.append((i, j, drop, len(run) >= 3))
            i = j + 1
        i = 0
        while CUT_CHAINS and i < len(alive):   # v1.5: chains of 4+ notes 1/2 beat apart become 1-beat notes
            j = i
            while j + 1 < len(alive) and alive[j + 1] - alive[j] == 2:
                j += 1
            if j - i >= 3:
                cands.append((i, j, alive[i + 1:j + 1:2], False))
            i = j + 1
        for i, j, drop, is_run in cands:
            value = float(np.mean(score[drop]))
            if _leaves_hole(alive, i, j, set(drop)):
                value += HOLE_COST
            if best is None or value < best[0]:
                best = (value, drop)
            if is_run and (best_run is None or value < best_run[0]):
                best_run = (value, drop)
        if best_run is not None and in_runs > MAX_RUN_SHARE * len(alive):
            best = best_run
        gone = set(best[1])
        alive = [t for t in alive if t not in gone]
    return np.array(alive, dtype=np.int64)


def _is_hole(gap: float, around: np.ndarray) -> bool:
    """A gap of 1-2.5 beats (in 1/4 beats) among steady, shorter start gaps:
    their median at most half of it and the second longest at most 3/4."""
    return (HOLE_TICKS[0] <= gap <= HOLE_TICKS[1] and len(around) >= 2 * HOLE_AROUND
            and np.median(around) <= gap / 2 and np.sort(around)[-2] <= 0.75 * gap)


def _leaves_hole(alive: list[int], i: int, j: int, gone: set[int]) -> bool:
    """Would dropping `gone` (inside alive[i..j]) leave a hole in steady
    play? (v1.5: the cut made 49 of FREEDOM DiVE 7.2*'s 51 pauses, 12 a
    minute against 0.5 in ranked maps of its kind.) Looks only at the notes
    near the cut, so the cut stays fast."""
    k = HOLE_AROUND + 1
    win = [t for t in alive[max(0, i - k):j + k + 1] if t not in gone]
    for m in range(len(win) - 1):
        a, b = win[m], win[m + 1]
        if not any(a < t < b for t in gone):
            continue
        around = np.r_[np.diff(win[max(0, m - HOLE_AROUND):m + 1]),
                       np.diff(win[m + 1:m + 2 + HOLE_AROUND])]
        if _is_hole(b - a, around):
            return True
    return False


def fill_holes(notes: list[Note], probs, skip: frozenset = frozenset(),
               stars: Optional[float] = None) -> list[Note]:
    """Fill holes in steady play with the model's near-misses (v1.5). After
    sliders are made, a gap of 1-2.5 beats from one object's end to the next
    start, among steady shorter gaps, gets the best tick inside it that keeps
    the local spacing (counted from the end before or the start after) and
    scores at least FILL_MIN of its threshold, as a circle. Repeats until no
    hole can be filled. `skip`: ticks the star calibration cut on purpose.
    (Fatal 4.8*: 4.8 pauses a minute, ranked maps of its kind 0.7; the
    model's best score inside them was 0.91 of the threshold.)"""
    score = tick_scores(probs, stars)
    out = sorted(notes, key=lambda n: n.tick)
    k = HOLE_AROUND
    filled = True
    while filled:
        filled = False
        starts = np.diff([n.tick for n in out])
        for i in range(k, len(out) - k - 1):
            a, b = out[i], out[i + 1]
            end = a.tick + int(round(4 * a.slider_beats * a.slides))
            gap = b.tick - end
            if not _is_hole(gap, np.r_[starts[i - k:i], starts[i + 1:i + 1 + k]]):
                continue
            step = max(1, int(round(np.median(np.r_[starts[i - k:i], starts[i + 1:i + 1 + k]]))))
            cands = [t for t in range(end + 1, b.tick) if t < len(score) and t not in skip
                     and ((t - end) % step == 0 or (b.tick - t) % step == 0)]
            if not cands:
                continue
            t = max(cands, key=lambda t: score[t])
            if score[t] < FILL_MIN:
                continue
            out.insert(i + 1, Note(tick=t, time=float(probs.time_ms[3 * t]),
                                   strength=float(2 * probs.start[3 * t]),
                                   nc_prob=float(probs.new_combo[3 * t])))
            filled = True
            break
    return out



# v1.6 density floor (friends' play-test of v1.5.2: "some dead space and then
# suddenly a nightmare"). Where the rhythm model is unsure the map goes
# nearly empty while the music carries on. A 4-beat window (stepped by 2
# beats) between the first and last note with fewer than FLOOR_FRAC of the
# map's median window count gets the model's best 1/2-beat ticks scoring at
# least FLOOR_MIN of their threshold, unless its section is clearly quieter
# than the song (section loudness under FLOOR_LOUD, as audio_inputs) - those
# are the breaks ranked maps keep. None turns it off. From FLOOR_MAX_STARS up
# it stays off: on val it barely changed empty stretches there but cut the
# 1-beat jumps by ~17 px on average, and hard maps need their jumps.
FLOOR_FRAC: Optional[float] = 0.5
FLOOR_MAX_STARS = 6.0
FLOOR_MIN = 0.5
FLOOR_LOUD = -0.25
FLOOR_WINDOW = 16       # 1/4-beat ticks (4 beats)


def density_floor(notes: list[Note], probs, stars: Optional[float] = None) -> list[Note]:
    """Add notes to near-empty stretches that aren't breaks (see FLOOR_FRAC)."""
    if FLOOR_FRAC is None or len(notes) < 8:
        return notes
    if stars is not None and stars >= FLOOR_MAX_STARS:
        return notes
    from .placement import audio_inputs

    score = tick_scores(probs, stars)
    n_ticks = len(score)
    have = np.zeros(n_ticks, bool)
    for n in notes:
        if n.tick < n_ticks:
            have[n.tick] = True
    first, last = min(n.tick for n in notes), max(n.tick for n in notes)
    starts = list(range(first, max(first + 1, last - FLOOR_WINDOW + 2), FLOOR_WINDOW // 2))
    counts = [int(have[a:a + FLOOR_WINDOW].sum()) for a in starts]
    target = FLOOR_FRAC * float(np.median(counts))
    if target < 1:
        return notes
    loud = None
    audio = getattr(probs, "audio", None)
    if audio is not None:
        times = probs.time_ms[3 * np.arange(n_ticks)]
        beat_ms = float(probs.time_ms[12] - probs.time_ms[0])
        loud = audio_inputs(times, 60000.0 / beat_ms, audio)[:, 2]
    added = []
    for a in starts:
        win = range(a, min(a + FLOOR_WINDOW, last))
        if have[a:a + FLOOR_WINDOW].sum() >= target:
            continue
        if loud is not None and loud[min(a + FLOOR_WINDOW // 2, n_ticks - 1)] < FLOOR_LOUD:
            continue   # a quiet section: a break, as in ranked maps
        cands = sorted((t for t in win if t % 2 == 0 and not have[max(0, t - 1):t + 2].any()
                        and score[t] >= FLOOR_MIN), key=lambda t: -score[t])
        for t in cands:
            if have[a:a + FLOOR_WINDOW].sum() >= target:
                break
            if have[max(0, t - 1):t + 2].any():
                continue
            have[t] = True
            added.append(Note(tick=int(t), time=float(probs.time_ms[3 * t]),
                              strength=float(2 * probs.start[3 * t]),
                              nc_prob=float(probs.new_combo[3 * t])))
    return sorted(notes + added, key=lambda n: n.tick) if added else notes

def _in_stream(notes: list[Note], i: int) -> bool:
    """Note i is inside a stream: the previous note is 1/4 beat or less
    before it, and the next one 1/2 beat or less after it (so a slider could
    only be a 1/4-beat one with a 1/4 gap). Such notes stay circles
    (v1.3.1, play-test of an 81-note stream in FREEDOM DiVE: sliders in
    streams felt wrong; ranked 6-7 star maps have them on 2% of objects,
    v1.3 put them on 7%)."""
    return (0 < i < len(notes) - 1 and notes[i].tick - notes[i - 1].tick <= 1
            and notes[i + 1].tick - notes[i].tick <= 2)


def model_sliders(notes: list[Note], probs, st: Settings,
                  rng: np.random.Generator) -> list[Note]:
    """Sliders where the model prefers slider over circle (49% of notes, as
    in ranked maps). Each ends on its most likely end tick within 2 beats;
    when that end isn't at least 1/4 beat before the next note, the slider
    takes the most likely end that is (v1.3: v1.2 made those circles and
    kept only 25% sliders; this gives about 45%, with the human mix of
    lengths). A 1/4-beat slider made that way needs end probability >=
    SHORT_END_MIN, or it stays a circle (without that, One Last Kiss at
    112 BPM got a third of its notes as 1/4-beat sliders). Notes inside
    streams stay circles (_in_stream). The share of sliders is then kept
    inside SLIDER_SHARE.

    Ranked maps almost never slide over a beat at once: a 2-beat slider
    becomes two 1-beat slides, and 1.25-1.75 beats are cut to one beat.
    (Halving those gave 0.75-beat repeats, whose bounce lands off the
    music's grid; only 5% of ranked repeat sliders have them. Play-test.)"""
    end4, kind4 = probs.end[::3], probs.kind[::3]
    length = np.zeros(len(notes), int)     # slider length in 1/4 beats if made one (0: no fit)
    p_slider = np.zeros(len(notes))
    for i, a in enumerate(notes):
        q = a.tick
        p_slider[i] = kind4[q, 1] / max(kind4[q, 0] + kind4[q, 1], 1e-9)
        last = min(q + 8, len(end4) - 1)
        if last < q + 1 or _in_stream(notes, i):
            continue
        e = q + 1 + int(np.argmax(end4[q + 1:last + 1]))
        if i + 1 < len(notes) and e > notes[i + 1].tick - 1:
            fit = min(notes[i + 1].tick - 1, last)
            if fit < q + 1:
                continue
            e = q + 1 + int(np.argmax(end4[q + 1:fit + 1]))
            if e == q + 1 and end4[e] < SHORT_END_MIN:
                continue
        length[i] = e - q
    slider = (p_slider > 0.5) & (length > 0)
    # keep the map's slider share inside the ranked range: switch the notes
    # the model is least sure about
    lo = int(np.ceil(SLIDER_SHARE[0] * len(notes)))
    hi = int(np.floor(SLIDER_SHARE[1] * len(notes)))
    if slider.sum() < lo:
        # v1.6.1: not as 1/4-beat sliders. Those were all that was left on
        # FREEDOM DiVE 7.2* (a note 1/2 beat before the next), so filling to
        # the floor made 52% of its sliders 67 ms kicks (ranked 6.9-7.5*
        # at 200-245 BPM: 21%; play-test: "weird fast and short sliders")
        for i in sorted(np.flatnonzero(~slider & (length >= QUARTER_FILL_MIN)), key=lambda i: -p_slider[i]):
            if slider.sum() >= lo:
                break
            slider[i] = True
    elif slider.sum() > hi:
        for i in sorted(np.flatnonzero(slider), key=lambda i: p_slider[i]):
            if slider.sum() <= hi:
                break
            slider[i] = False
    for i in np.flatnonzero(slider):
        a, n = notes[i], int(length[i])            # quarter beats
        if n > 4 * MAX_SLIDE_BEATS:
            if n == 8 * MAX_SLIDE_BEATS:       # 2 beats: two 1-beat slides
                a.slides, a.slider_beats = 2, MAX_SLIDE_BEATS
            else:                              # 1.25-1.75 beats: cut to 1 beat
                a.slider_beats = MAX_SLIDE_BEATS
        else:
            a.slider_beats = n / 4
    return notes


def assign_combos_and_hitsounds(notes: list[Note], stars: Optional[float] = None) -> None:
    bar = None
    combo = 0
    cutoff = nc_cutoff(stars)
    for i, n in enumerate(notes):
        this_bar = n.tick // 16
        long_gap = i > 0 and n.tick - notes[i - 1].tick > 16
        if n.nc_prob is None:   # v1: a new combo every bar
            n.new_combo = i == 0 or this_bar != bar or long_gap
        else:                   # v1.2: where the model puts them
            n.new_combo = i == 0 or long_gap or n.nc_prob > cutoff or combo >= MAX_COMBO
        combo = 1 if n.new_combo else combo + 1
        bar = this_bar
        beat_in_bar = (n.tick % 16) // 4
        if n.tick % 4 == 0 and beat_in_bar in (1, 3):
            n.hitsound = 8      # clap on the backbeat
        elif n.new_combo and n.tick % 16 == 0 and n.strength > 1.2:
            n.hitsound = 4      # finish on strong bar starts


# --------------------------------------------------------------------------
# Placement
# --------------------------------------------------------------------------

def _inside(p) -> bool:
    return MARGIN <= p[0] <= PLAY_W - MARGIN and MARGIN <= p[1] <= PLAY_H - MARGIN


def _gap_factor(beats: float) -> float:
    """Spacing for a gap, relative to the 1/2-beat spacing."""
    return float(np.interp(beats, [0.25, 0.5, 0.75, 1.0, 1.5, 4.0],
                           [0.45, 1.0, 1.15, 1.25, 1.35, 1.0]))


def _rotate(start, heading, x, y):
    c, s = math.cos(heading), math.sin(heading)
    return (start[0] + x * c - y * s, start[1] + x * s + y * c)


def _bezier(p0, p1, p2, p3, steps=24):
    out = []
    for i in range(steps + 1):
        u = i / steps
        a, b, c, d = (1 - u) ** 3, 3 * u * (1 - u) ** 2, 3 * u * u * (1 - u), u ** 3
        out.append((a * p0[0] + b * p1[0] + c * p2[0] + d * p3[0],
                    a * p0[1] + b * p1[1] + c * p2[1] + d * p3[1]))
    return out


def _s_curve(start, heading, length, k):
    """Cubic Bezier S-curve (wave): control points k*chord to either side.
    Scaled so its path length is `length`. Negative k mirrors it."""
    pts = [(0.0, 0.0), (1 / 3, k), (2 / 3, -k), (1.0, 0.0)]
    unit = _bezier(*pts)
    arc = sum(math.dist(a, b) for a, b in zip(unit, unit[1:]))
    chord = length / arc
    ctrl = [_rotate(start, heading, x * chord, y * chord) for x, y in pts[1:]]
    out_heading = heading + math.atan2(k, 1 / 3)   # tangent from P2 to P3
    return "B", ctrl, ctrl[-1], out_heading


def _slider_path(start, heading, length, bend, shape="arc"):
    """Points for a slider of pixel `length` leaving `start` at `heading`.
    bend = total turn in radians (0 = straight line); for shape "wave"
    (an S-curve) it sets the sideways reach instead. Returns (type, points,
    end position, heading at the end)."""
    if shape == "wave" and abs(bend) >= 0.05 and length >= 100:
        return _s_curve(start, heading, length, 0.22 * bend)
    if abs(bend) < 0.05 or length < 60:
        end = (start[0] + length * math.cos(heading), start[1] + length * math.sin(heading))
        return "L", [end], end, heading
    radius = length / abs(bend)
    chord = 2 * radius * math.sin(abs(bend) / 2)
    sag = radius * (1 - math.cos(abs(bend) / 2))
    cdir = heading + bend / 2          # the chord points halfway through the turn
    end = (start[0] + chord * math.cos(cdir), start[1] + chord * math.sin(cdir))
    mid_c = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
    side = -1 if bend > 0 else 1
    normal = (math.cos(cdir + side * math.pi / 2), math.sin(cdir + side * math.pi / 2))
    mid = (mid_c[0] + sag * normal[0], mid_c[1] + sag * normal[1])
    return "P", [mid, end], end, heading + bend


def _path_points(start, ctype, pts, steps=12):
    if ctype == "B":
        return _bezier(start, *pts, steps=steps)
    if ctype == "L":
        (ex, ey), = pts
        return [(start[0] + (ex - start[0]) * t / steps, start[1] + (ey - start[1]) * t / steps)
                for t in range(steps + 1)]
    # circular arc through start, mid, end
    (ax, ay), (bx, by), (cx, cy) = start, pts[0], pts[1]
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-9:
        return [start, pts[0], pts[1]]
    ux = ((ax**2 + ay**2) * (by - cy) + (bx**2 + by**2) * (cy - ay) + (cx**2 + cy**2) * (ay - by)) / d
    uy = ((ax**2 + ay**2) * (cx - bx) + (bx**2 + by**2) * (ax - cx) + (cx**2 + cy**2) * (bx - ax)) / d
    r = math.dist((ux, uy), start)
    a0, a1, am = (math.atan2(p[1] - uy, p[0] - ux) for p in (start, pts[1], pts[0]))
    span = (a1 - a0) % (2 * math.pi)
    if (am - a0) % (2 * math.pi) > span:  # mid not between: go the other way
        span -= 2 * math.pi
    return [(ux + r * math.cos(a0 + span * t / steps), uy + r * math.sin(a0 + span * t / steps))
            for t in range(steps + 1)]


def _fit_slider(start, heading, length, bend, shape="arc"):
    """Slider leaving `start` near `heading` whose whole path stays inside
    the playfield: try the given bend, the mirrored bend and a straight line
    at angles moving away from the heading."""
    for d in [0] + [s * a for a in range(15, 181, 15) for s in (1, -1)]:
        h = heading + math.radians(d)
        for b in (bend, -bend, 0.0):
            ctype, pts, end, out = _slider_path(start, h, length, b, shape)
            if all(_inside(p) for p in _path_points(start, ctype, pts)):
                return ctype, pts, end, out
    h = math.atan2(PLAY_H / 2 - start[1], PLAY_W / 2 - start[0])  # straight at the centre
    return _slider_path(start, h, length, 0.0)


def _slider_style(length: float, rng: np.random.Generator, varied: bool) -> tuple[str, float]:
    """(shape, bend). v1: straight under 90 px, else a gentle arc (0.3-0.9
    rad). varied (v1.3): long sliders (120 px+) are an even mix of straight,
    gentle arc, strong arc (0.9-1.6 rad) and S-curve; 60-120 px straight or
    arc; shorter ones straight."""
    if not varied:   # exactly v1's random draws, so v1 maps don't change
        return "arc", 0.0 if length < 90 else rng.choice([-1, 1]) * rng.uniform(0.3, 0.9)
    if length < 60:
        return "arc", 0.0
    sign = rng.choice([-1, 1])
    if length < 120:
        return "arc", 0.0 if rng.random() < 0.4 else sign * rng.uniform(0.3, 1.0)
    r = rng.random()
    if r < 0.25:
        return "arc", 0.0
    if r < 0.5:
        return "arc", sign * rng.uniform(0.3, 0.9)
    if r < 0.75:
        return "arc", sign * rng.uniform(0.9, 1.6)
    return "wave", sign * rng.uniform(0.6, 1.0)


def place(notes: list[Note], st: Settings, timing: TimingEstimate,
          rng: np.random.Generator, spacing_scale: float = 1.0, varied: bool = False) -> None:
    radius = 54.4 - 4.48 * st.cs
    px_per_beat = 100.0 * st.slider_multiplier
    pos = (PLAY_W / 2, PLAY_H / 2)
    heading = rng.uniform(0, 2 * math.pi)
    turn_sign = 1.0
    recent: list[tuple[float, float, float]] = []  # (time, x, y)
    prev_end_tick = None
    for i, n in enumerate(notes):
        if i > 0:
            gap = (n.tick - prev_end_tick) / 4
            # never closer than a radius to the previous object (no accidental stacks)
            dist = max(st.spacing * spacing_scale * _gap_factor(gap), 1.1 * radius)
            if gap <= 0.25:
                turn = rng.normal(0, math.radians(15))
            else:
                if rng.random() > 0.6:
                    turn_sign = -turn_sign
                lo, hi = (50, 130) if gap <= 0.5 else (20, 100)
                turn = turn_sign * math.radians(rng.uniform(lo, hi))
            pos = _choose(pos, heading + turn, dist, n, recent, radius, px_per_beat, rng)
            heading = math.atan2(pos[1] - prev_pos[1], pos[0] - prev_pos[0])
        n.pos = pos
        if n.slider_beats:
            length = n.slider_beats * px_per_beat
            shape, bend = _slider_style(length, rng, varied)
            n.curve_type, n.curve, n.end_pos, out_heading = _fit_slider(pos, heading, length, bend, shape)
            if n.slides == 2:
                n.end_pos, out_heading = pos, heading + math.pi
            heading = out_heading
        else:
            n.end_pos = pos
        recent.append((n.time, *n.pos))
        if n.end_pos != n.pos:
            recent.append((n.time, *n.end_pos))
        prev_pos = n.end_pos
        pos = n.end_pos
        prev_end_tick = n.tick + int(round(n.slider_beats * n.slides * 4))


def _room_for(p, length) -> bool:
    """Some straight direction from p fits a slider of this length."""
    return any(_inside((p[0] + length * math.cos(math.radians(a)),
                        p[1] + length * math.sin(math.radians(a)))) for a in range(0, 360, 30))


def _choose(from_pos, heading, dist, note, recent, radius, px_per_beat, rng):
    """Nearest-to-heading angle whose position (and slider) stays inside the
    playfield and clear of recent objects; relax the overlap rule if needed."""
    slider_len = note.slider_beats * px_per_beat
    for strict in (True, False):
        for d in [0] + [s * a for a in range(15, 181, 15) for s in (1, -1)]:
            h = heading + math.radians(d)
            p = (from_pos[0] + dist * math.cos(h), from_pos[1] + dist * math.sin(h))
            if not _inside(p):
                continue
            if slider_len and not _room_for(p, slider_len):
                continue
            if strict and any(note.time - t < 2000 and math.dist(p, (x, y)) < 1.6 * radius
                              for t, x, y in recent[:-1]):
                continue
            return p
    # Last resort: aim at the centre, clamped to the playfield
    h = math.atan2(PLAY_H / 2 - from_pos[1], PLAY_W / 2 - from_pos[0])
    p = (from_pos[0] + dist * math.cos(h), from_pos[1] + dist * math.sin(h))
    return (min(max(p[0], MARGIN), PLAY_W - MARGIN), min(max(p[1], MARGIN), PLAY_H - MARGIN))


# --------------------------------------------------------------------------
# Beatmap
# --------------------------------------------------------------------------

def build_beatmap(notes: list[Note], timing: TimingEstimate, st: Settings, *,
                  audio_filename: str, title: str, artist: str,
                  version: Optional[str] = None, creator: str = CREATOR) -> Beatmap:
    bl = timing.beat_length
    first_note = notes[0].time if notes else 0.0
    # Timing point on a beat at or before the first note, whole ms
    tp_time = timing.offset_ms + math.floor((first_note - timing.offset_ms) / bl) * bl
    tp_time = int(round(tp_time))
    bm = Beatmap(format_version=14)
    bm.kv["General"] = {
        "AudioFilename": audio_filename, "AudioLeadIn": "0" if first_note > 1500 else "1500",
        "PreviewTime": str(int(notes[len(notes) // 3].time)) if notes else "-1",
        "Countdown": "0", "SampleSet": "Soft", "StackLeniency": "0.7", "Mode": "0",
        "LetterboxInBreaks": "0", "WidescreenStoryboard": "1"}
    bm.kv["Editor"] = {"DistanceSpacing": "1", "BeatDivisor": "4", "GridSize": "32",
                       "TimelineZoom": "1"}
    bm.kv["Metadata"] = {
        "Title": title, "TitleUnicode": title, "Artist": artist, "ArtistUnicode": artist,
        "Creator": creator, "Version": version or difficulty_name(st.stars), "Source": "",
        "Tags": "osu-mapper generated", "BeatmapID": "0", "BeatmapSetID": "-1"}
    bm.kv["Difficulty"] = {
        "HPDrainRate": f"{st.hp:g}", "CircleSize": f"{st.cs:g}",
        "OverallDifficulty": f"{st.od:g}", "ApproachRate": f"{st.ar:g}",
        "SliderMultiplier": f"{st.slider_multiplier:g}", "SliderTickRate": "1"}
    events = ["//Background and Video events", "//Break Periods"]
    for a, b in zip(notes, notes[1:]):
        a_end = a.time + a.slider_beats * a.slides * bl
        if b.time - a_end > 5000:
            events.append(f"2,{int(a_end + 500)},{int(b.time - 1500)}")
    events += ["//Storyboard Layer 0 (Background)", "//Storyboard Layer 1 (Fail)",
               "//Storyboard Layer 2 (Pass)", "//Storyboard Layer 3 (Foreground)",
               "//Storyboard Sound Samples"]
    bm.raw["Events"] = events
    bm.timing_points = [TimingPoint(time=tp_time, beat_length=bl, meter=4, sample_set=2,
                                    sample_index=0, volume=60, uninherited=True, effects=0)]
    grid0 = tp_time  # note times from the rounded timing point, so they stay snapped
    for n in notes:
        t = int(round(grid0 + round((n.time - grid0) / (bl / 4)) * bl / 4))
        x, y = int(round(n.pos[0])), int(round(n.pos[1]))
        if n.slider_beats:
            ho = HitObject(x=x, y=y, time=t, type=SLIDER | (NEW_COMBO if n.new_combo else 0),
                           hitsound=n.hitsound, curve_type=n.curve_type,
                           curve_points=[(int(round(px)), int(round(py))) for px, py in n.curve],
                           slides=n.slides,
                           length=round(n.slider_beats * 100.0 * st.slider_multiplier, 2),
                           edge_sounds=[n.hitsound] + [0] * n.slides,
                           edge_sets=["0:0"] * (n.slides + 1), hit_sample=HitSample())
        else:
            ho = HitObject(x=x, y=y, time=t, type=CIRCLE | (NEW_COMBO if n.new_combo else 0),
                           hitsound=n.hitsound, hit_sample=HitSample())
        bm.hit_objects.append(ho)
    bm.section_order = ["General", "Editor", "Metadata", "Difficulty", "Events",
                        "TimingPoints", "HitObjects"]
    return bm


def star_rating(bm: Beatmap) -> float:
    import rosu_pp_py as rosu
    return float(rosu.Difficulty().calculate(rosu.Beatmap(content=bm.write())).stars)


@dataclass
class Result:
    beatmap: Beatmap
    timing: TimingEstimate
    settings: Settings
    stars: float
    spacing_scale: float
    notes: list[Note]


def generate(audio: Audio, timing: TimingEstimate, st: Settings, *, audio_filename: str,
             title: str, artist: str, calibrate: bool = True, probs=None,
             placement=None) -> Result:
    """Build a map. With calibrate, search the spacing scale (and, when the
    spacing limits can't reach the target, the density) until rosu-pp gives
    the target star rating within 0.1.

    probs (rhythm_infer.TickProbs, v1.2): rhythm, sliders and combos from the
    model; density then scales the model's own note count (p > 0.8).
    placement (placement_model.PlacementModel, v1.4): note positions and
    slider directions from the placement model instead of the random walk."""
    radius = 54.4 - 4.48 * st.cs
    min_scale = max(0.5, 1.8 * radius / st.spacing)   # 1/2-beat notes never overlap
    # v1.2: spacing may grow only 35% past the ranked median before notes are
    # added, so a sparse rhythm isn't made hard by huge jumps (play-test:
    # One Last Kiss at 112 BPM reached 4.5 stars with x1.9 spacing, "boring")
    max_scale = 1.35 if probs is not None else 2.2
    # v1.4.4: at 4-5* the spacing may grow only 10%, so the calibration adds
    # notes before it stretches jumps (test maps at 4-5*: 1.15 objects per
    # beat, ranked 1.24; 1-beat moves 138 px, ranked 121; under 4* both match)
    if probs is not None and placement is not None:
        max_scale = float(np.interp(st.stars, *zip(*MAX_SCALE_BY_STARS)))
    # v1.4: the placement model picks its own distances; squeezing them
    # below x0.8 turned Freedom Dive 7.2* jumps into overlaps (x0.52), so
    # past that the density goes down instead
    # v1.6.1: from 7* jumps keep at least x0.9 and the density goes down
    # instead (play-test: FREEDOM DiVE 7.2* "should be even faster", the
    # user wants bigger, quicker jumps; it got x0.80 and 1/2-beat moves of
    # 146 px, at x0.9 199 px). Not on maps already far sparser than ranked:
    # on val two 7* maps with 0.6 objects per beat (ranked 1.35) lost 15% more
    # notes, so below MIN_SCALE_KEEP of ranked's density it falls back to x0.8.
    loose_min = min_scale
    if placement is not None:
        loose_min = max(min_scale, 0.8)
        min_scale = max(min_scale, float(np.interp(st.stars, *zip(*MIN_SCALE_BY_STARS))))

    base_ticks = {n.tick for n in model_rhythm(probs, stars=st.stars)} if probs is not None else set()
    base_count = len(base_ticks)

    def make(density: float, scale: float):
        cfg = replace(st, density=density)
        if probs is not None:
            notes = model_rhythm(probs, count=max(1, round(base_count * density / st.density)),
                                 stars=st.stars)
            notes = density_floor(notes, probs, st.stars)
            if not base_count:
                raise ValueError("the rhythm model found no notes (is the audio silent?)")
            notes = model_sliders(notes, probs, cfg, np.random.default_rng(st.seed + 1))
            if FILL_MIN is not None:
                notes = fill_holes(notes, probs, frozenset(base_ticks - {n.tick for n in notes}),
                                   stars=st.stars)
        else:
            notes = pick_rhythm(audio, timing, cfg)
            if not notes:
                raise ValueError("no notes found (is the audio silent?)")
            notes = assign_sliders(notes, audio, timing, cfg, np.random.default_rng(st.seed + 1))
        assign_combos_and_hitsounds(notes, cfg.stars)
        if placement is not None:
            from .placement_infer import place_with_model
            place_with_model(notes, cfg, np.random.default_rng(st.seed + 2), scale, placement,
                             timing.bpm, audio=getattr(probs, "audio", None))
        else:
            place(notes, cfg, timing, np.random.default_rng(st.seed + 2), scale,
                  varied=probs is not None)
        bm = build_beatmap(notes, timing, cfg, audio_filename=audio_filename,
                           title=title, artist=artist)
        return Result(beatmap=bm, timing=timing, settings=cfg, stars=star_rating(bm),
                      spacing_scale=scale, notes=notes)

    def search_spacing(density: float) -> Result:
        lo, hi, scale = min_scale, max_scale, min(max(1.0, min_scale), max_scale)
        res = best = make(density, scale)
        for _ in range(10):
            if abs(res.stars - st.stars) <= 0.1:
                break
            if res.stars < st.stars:
                lo = scale
            else:
                hi = scale
            scale = (lo + hi) / 2
            res = make(density, scale)
            if abs(res.stars - st.stars) < abs(best.stars - st.stars):
                best = res
        # v1.4.5: the closest try, not the last. Stars are noisy in the
        # spacing (each spacing changes which draws are rejected, so the
        # whole layout: Fatal's 403 notes gave 5.0-6.3* at x0.8-1.1), and
        # judging only the last try threw away a 343-note map at 4.67* and
        # cut Fatal to 291 notes
        return best

    if not calibrate:
        return make(st.density, 1.0)
    res = _calibrate(search_spacing, st)
    if min_scale > loose_min and probs is not None and timing.bpm:
        objs = sorted(o.time for o in res.beatmap.hit_objects)
        beats = max((objs[-1] - objs[0]) * timing.bpm / 60000.0, 1.0)
        typical = Settings.for_stars(st.stars, bpm=timing.bpm).density
        if len(objs) / beats < MIN_SCALE_KEEP * typical:
            min_scale = loose_min
            res = _calibrate(search_spacing, st)
    return res


def _calibrate(search_spacing, st: "Settings") -> "Result":
    """Spacing first, then density, until the stars are within 0.15."""
    density = st.density
    res = search_spacing(density)
    best = res
    for _ in range(12):  # spacing alone couldn't get there: change density
        if abs(res.stars - st.stars) <= 0.15:
            break
        density = float(np.clip(density * (0.85 if res.stars > st.stars else 1.15), 0.2, 3.0))
        res = search_spacing(density)
        if abs(res.stars - st.stars) < abs(best.stars - st.stars):
            best = res
    return res if abs(res.stars - st.stars) <= 0.15 else best
