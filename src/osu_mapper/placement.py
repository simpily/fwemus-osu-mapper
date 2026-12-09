"""Placement data and features (roadmap step 11, v1.4).

Every object is described by how the cursor gets to it: the *move* from the
previous object's end (distance, and turn relative to the direction the
cursor was going), and for sliders the direction the slider leaves its head
(relative to that move). The model predicts these from the rhythm around
the object and the moves before it, so the same code describes ranked maps
(training) and the map being generated.

Heading: the direction the cursor is travelling after an object. After a
slider with a body of 10 px or more it is the direction the slider arrives
at its tail; otherwise it is the direction of the last move longer than a
stack (8 px).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .beatmap import Beatmap
from .slider_path import direction_along, slider_path

STACK_PX = 8.0
DIST_EDGES = np.r_[0.0, STACK_PX, np.arange(16.0, 641.0, 16.0)]   # 0-8 = stack, ..., 624-640
N_DIST = len(DIST_EDGES)            # last bin: 640+
N_ANGLE = 36                        # 10 degree bins over -180..180
PLAY_W, PLAY_H = 512.0, 384.0
N_BASE = 26                         # rhythm + walk + conditions (v1.4-v1.6-beta)
# v1.6: what the music is doing at each object (audio_inputs), after the base
AUDIO_NAMES = ("loud_here", "loud_beat", "section_loud", "onset", "vocals", "density", "density_rel")
N_AUDIO = len(AUDIO_NAMES)
N_FEATURES = N_BASE + N_AUDIO
# v1.4.1: star bands for per-band models and per-band evaluation
BANDS = [(0.0, 4.0), (4.0, 5.0), (5.0, 6.0), (6.0, 99.0)]
CIRCLE, SLIDER = 1, 2


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def dist_bin(d: float) -> int:
    return int(min(np.searchsorted(DIST_EDGES, d, side="right") - 1, N_DIST - 1))


def dist_from_bin(b: int, u: float) -> float:
    """A distance inside bin b (u in 0..1 picks where)."""
    if b == 0:
        return 0.0
    lo = DIST_EDGES[b]
    hi = DIST_EDGES[b + 1] if b + 1 < N_DIST else lo + 64.0
    return float(lo + u * (hi - lo))


def angle_bin(a: float) -> int:
    return int((wrap(a) + math.pi) / (2 * math.pi) * N_ANGLE) % N_ANGLE


def angle_from_bin(b: int, u: float) -> float:
    return -math.pi + (b + u) * 2 * math.pi / N_ANGLE


@dataclass
class Obj:
    """One object as the placement model sees it. Rhythm fields are known
    before placing; x..tail_dir are filled in when it is placed."""
    time: float
    kind: int                    # 1 circle, 2 slider
    gap: float                   # beats from the previous object's end to this start
    gap_start: float             # beats from the previous object's start
    gap_next: float              # beats from this object's end to the next start (lookahead)
    slide_beats: float = 0.0     # per slide
    slides: int = 1
    new_combo: bool = False
    snap: int = 3                # 0 beat, 1 half, 2 quarter, 3 other
    first: bool = False          # first object, or first after a spinner / long break
    x: float = 0.0
    y: float = 0.0
    ex: float = 0.0              # end position
    ey: float = 0.0
    head_dir: float = 0.0        # direction the slider leaves its head
    tail_dir: float = 0.0        # direction it arrives at its end
    body: float = 0.0            # distance head -> end (px)
    bend: float = 0.0            # v1.4.3: direction change along the path (end tangent - head)


def snap_class(beats: float) -> int:
    f = beats % 1.0
    for k, (a, tol) in enumerate(((0.0, 0.02), (0.5, 0.02), (0.25, 0.02))):
        if min(abs(f - a), abs(f - 1 - a), abs(f - a - 0.5) if k == 2 else 9) < tol:
            return k
    return 3


def objects_from_beatmap(bm: Beatmap) -> list[Obj]:
    """Placement objects of a ranked map (spinners dropped: the next object
    starts a new sequence)."""
    idx = bm.timing()
    out: list[Obj] = []
    prev_end_t = prev_start_t = None
    reset = True
    hos = sorted(bm.hit_objects, key=lambda o: o.time)
    for k, o in enumerate(hos):
        if o.is_spinner or o.is_hold:
            reset, prev_end_t = True, idx.end_time(o)
            continue
        bl = idx.beat_length_at(o.time) or 500.0
        end_t = idx.end_time(o)
        gap = 99.0 if prev_end_t is None else (o.time - prev_end_t) / bl
        nxt = next((h for h in hos[k + 1:] if not (h.is_spinner or h.is_hold)), None)
        ob = Obj(time=float(o.time), kind=SLIDER if o.is_slider else CIRCLE, gap=gap,
                 gap_start=99.0 if prev_start_t is None else (o.time - prev_start_t) / bl,
                 gap_next=99.0 if nxt is None else (nxt.time - end_t) / bl,
                 new_combo=o.new_combo, first=reset or gap > 8,
                 x=float(o.x), y=float(o.y))
        pos = idx.beat_position(o.time)
        ob.snap = snap_class(pos[1]) if pos else 3
        ob.ex, ob.ey = ob.x, ob.y
        if o.is_slider:
            path = slider_path(o)
            ob.slides = max(o.slides, 1)
            ob.slide_beats = idx.slider_span_duration(o) / bl
            ob.head_dir = direction_along(path)
            tail = (float(path[-1, 0]), float(path[-1, 1]))
            ob.body = math.dist((ob.x, ob.y), tail)
            ob.bend = wrap(direction_along(path, from_end=True) - ob.head_dir)
            if ob.slides % 2:
                ob.ex, ob.ey = tail
                ob.tail_dir = direction_along(path, from_end=True)
            else:
                ob.tail_dir = wrap(ob.head_dir + math.pi)
        out.append(ob)
        prev_end_t, prev_start_t, reset = end_t, float(o.time), False
    return out


@dataclass
class Walk:
    """Cursor state while walking through a map's objects in order."""
    x: float = PLAY_W / 2
    y: float = PLAY_H / 2
    heading: float = 0.0
    last_dist: float = 0.0
    last_turn: float = 0.0
    last_stack: bool = True
    last_kind: int = CIRCLE
    last_body: float = 0.0
    history: list = field(default_factory=list)


def features(ob: Obj, w: Walk, cond: np.ndarray) -> np.ndarray:
    """Inputs for placing `ob` given the walk so far. cond = (stars, cs,
    bpm, slider multiplier)."""
    f = np.zeros(N_BASE, np.float32)
    f[0] = min(ob.gap, 4.0) / 4
    f[1] = float(ob.gap > 2)
    f[2] = min(ob.gap_start, 4.0) / 4
    f[3] = float(ob.kind == SLIDER)
    f[4] = min(ob.slide_beats, 2.0) / 2
    f[5] = float(ob.slides > 1)
    f[6] = float(ob.new_combo)
    f[7 + ob.snap] = 1.0
    f[11] = min(ob.gap_next, 4.0) / 4
    f[12] = float(w.last_kind == SLIDER)
    f[13], f[14], f[15], f[16] = cond[0] / 10, cond[1] / 10, cond[2] / 300, cond[3] / 3
    f[17] = min(w.last_dist, 640.0) / 200
    f[18], f[19] = math.cos(w.last_turn), math.sin(w.last_turn)
    f[20] = float(w.last_stack)
    f[21], f[22] = w.x / PLAY_W, w.y / PLAY_H
    f[23], f[24] = math.cos(w.heading), math.sin(w.heading)
    f[25] = float(ob.first)
    return f


def move_targets(ob: Obj, w: Walk) -> tuple[int, int, int, float, float, int]:
    """(distance bin, turn bin, slider-direction bin, move angle, distance,
    bend bin) for an object that has been placed; turn/slider/bend bins are
    -1 where they don't apply (stacks, first objects, circles)."""
    dx, dy = ob.x - w.x, ob.y - w.y
    d = math.hypot(dx, dy)
    stack = d < STACK_PX
    move_dir = w.heading if stack else math.atan2(dy, dx)
    turn = -1 if (stack or ob.first) else angle_bin(move_dir - w.heading)
    long = ob.kind == SLIDER and ob.body >= 10
    sl = angle_bin(ob.head_dir - move_dir) if long else -1
    bend = angle_bin(ob.bend) if long else -1
    return dist_bin(d), turn, sl, move_dir, d, bend


def advance(ob: Obj, w: Walk, move_dir: float, d: float) -> None:
    """Update the walk after `ob` is placed."""
    stack = d < STACK_PX
    w.last_turn = 0.0 if stack or ob.first else wrap(move_dir - w.heading)
    w.last_dist, w.last_stack = d, stack
    w.heading = ob.tail_dir if ob.kind == SLIDER and ob.body >= 10 else move_dir
    w.x, w.y = ob.ex, ob.ey
    w.last_kind, w.last_body = ob.kind, ob.body


def audio_inputs(times_ms, bpm: float, feats=None) -> np.ndarray:
    """(n, N_AUDIO) v1.6 inputs for objects starting at `times_ms` (sorted):
    loudness at the object, over its beat and over its section (8 beats each
    side), each against the song (-1..1), the onset strength at the object
    against the song's usual onset (0..2), vocals over its beat against the song (-1..1),
    and the map's own density (objects per beat over 4 beats each side, /2;
    and against the map's mean, -1..1). feats: the song's audio_features
    (CHANNELS, frames); without them the audio columns are 0."""
    from .features import CH_MIX_ONSET, CH_RMS, CH_VOC_MEL, DB_FLOOR, FRAME_MS

    t = np.asarray(times_ms, np.float64)
    out = np.zeros((len(t), N_AUDIO), np.float32)
    if not len(t):
        return out
    beat = 60000.0 / bpm
    lo = np.searchsorted(t, t - 4 * beat)
    hi = np.searchsorted(t, t + 4 * beat, side="right")
    dens = (hi - lo) / 8.0
    out[:, 5] = np.minimum(dens, 4.0) / 2
    out[:, 6] = np.clip(dens / max(float(dens.mean()), 1e-6) - 1.0, -1.0, 1.0)
    if feats is None:
        return out
    rms = (np.asarray(feats[CH_RMS], np.float32) - DB_FLOOR) / -DB_FLOOR
    onset = np.asarray(feats[CH_MIX_ONSET], np.float32)
    voc = (np.asarray(feats[CH_VOC_MEL], np.float32).mean(0) - DB_FLOOR) / -DB_FLOOR
    T = len(rms)
    f = np.clip(np.rint(t / FRAME_MS).astype(np.int64), 0, T - 1)
    bf = int(round(beat / FRAME_MS))

    def win_mean(a: np.ndarray, half: int) -> np.ndarray:
        c = np.r_[0.0, np.cumsum(a, dtype=np.float64)]
        a0, b0 = np.clip(f - half, 0, T), np.clip(f + half + 1, 0, T)
        return (c[b0] - c[a0]) / np.maximum(b0 - a0, 1)

    sound = rms > 0.05
    song = float(rms[sound].mean()) if sound.any() else float(rms.mean())
    # mastered songs sit near their loudest almost everywhere (0.94 +- 0.03
    # on the training maps), so loudness is taken against the song: x8 puts
    # one standard deviation near 0.3
    out[:, 0] = np.clip((win_mean(rms, 3) - song) * 8, -1.0, 1.0)
    out[:, 1] = np.clip((win_mean(rms, bf) - song) * 8, -1.0, 1.0)
    out[:, 2] = np.clip((win_mean(rms, 8 * bf) - song) * 8, -1.0, 1.0)
    pad = np.pad(onset, 3)
    peak = np.lib.stride_tricks.sliding_window_view(pad, 7).max(1)[f]
    out[:, 3] = np.minimum(peak / max(float(onset.mean()) * 4, 1e-6), 2.0)   # vs the song's usual onset
    out[:, 4] = np.clip((win_mean(voc, bf) - float(voc.mean())) * 4, -1.0, 1.0)
    return out


def encode_map(objs: list[Obj], cond: np.ndarray, audio: "np.ndarray | None" = None):
    """Features (n, N_FEATURES) and targets (n, 4: distance, turn, slider
    direction, slider bend) of a ranked map. audio: audio_inputs of the
    objects (v1.6; zeros when left out)."""
    w = Walk()
    X = np.zeros((len(objs), N_FEATURES), np.float32)
    if audio is not None:
        X[:, N_BASE:] = audio
    Y = np.zeros((len(objs), 4), np.int64)
    for i, ob in enumerate(objs):
        if ob.first:
            w = Walk(x=w.x, y=w.y, heading=w.heading)
        X[i, :N_BASE] = features(ob, w, cond)
        db, tb, sb, move_dir, d, bb = move_targets(ob, w)
        Y[i] = (db, tb, sb, bb)
        advance(ob, w, move_dir, d)
    return X, Y
