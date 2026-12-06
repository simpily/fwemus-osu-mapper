"""Slider paths as osu! draws them (for the placement data, roadmap step 11).

A slider is its head plus control points of a curve type:
    L  straight segments through the points
    P  arc through three points (perfect circle); falls back to Bezier when
       the points are not three or lie on a line
    B  Bezier; a point repeated twice in a row ends one segment and starts the
       next (a "red anchor")
    C  Catmull-Rom (old maps); drawn here as segments through the points
Lazer can switch type inside one slider (a str entry in curve_points).

The drawn path is then cut (or its last segment extended) to the slider's
pixel length, like osu! does.
"""

from __future__ import annotations

import math

import numpy as np

from .beatmap import HitObject


def _bezier(points: np.ndarray, steps: int) -> np.ndarray:
    u = np.linspace(0.0, 1.0, steps + 1)[:, None, None]
    p = np.broadcast_to(points, (len(u),) + points.shape).copy()
    while p.shape[1] > 1:   # de Casteljau
        p = p[:, :-1] * (1 - u) + p[:, 1:] * u
    return p[:, 0]


def _arc(a, b, c, steps: int):
    (ax, ay), (bx, by), (cx, cy) = a, b, c
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-6:
        return None
    ux = ((ax**2 + ay**2) * (by - cy) + (bx**2 + by**2) * (cy - ay) + (cx**2 + cy**2) * (ay - by)) / d
    uy = ((ax**2 + ay**2) * (cx - bx) + (bx**2 + by**2) * (ax - cx) + (cx**2 + cy**2) * (bx - ax)) / d
    r = math.hypot(ax - ux, ay - uy)
    a0 = math.atan2(ay - uy, ax - ux)
    a1 = math.atan2(cy - uy, cx - ux)
    am = math.atan2(by - uy, bx - ux)
    span = (a1 - a0) % (2 * math.pi)
    if (am - a0) % (2 * math.pi) > span:     # the middle point is on the other side
        span -= 2 * math.pi
    t = np.linspace(0.0, 1.0, steps + 1)
    return np.c_[ux + r * np.cos(a0 + span * t), uy + r * np.sin(a0 + span * t)]


def _segments(obj: HitObject):
    """(type, points) pieces of the control polygon, head included."""
    pts, kind, out = [(float(obj.x), float(obj.y))], obj.curve_type or "B", []
    for p in obj.curve_points:
        if isinstance(p, str):              # lazer: new segment type from the last point
            out.append((kind, pts))
            kind, pts = p, [pts[-1]]
            continue
        pts.append((float(p[0]), float(p[1])))
    out.append((kind, pts))
    return out


def path_points(obj: HitObject, steps: int = 32) -> np.ndarray:
    """The drawn path (n, 2), before cutting to the slider's length."""
    pieces = []
    for kind, pts in _segments(obj):
        if len(pts) < 2:
            continue
        if kind == "P" and len(pts) == 3:
            arc = _arc(*pts, steps)
            if arc is not None:
                pieces.append(arc)
                continue
            kind = "B"
        if kind in ("L", "C"):
            pieces.append(np.asarray(pts))
            continue
        # Bezier: split at repeated points (red anchors)
        seg = [pts[0]]
        for p in pts[1:]:
            if p == seg[-1]:
                if len(seg) > 1:
                    pieces.append(_bezier(np.asarray(seg), steps))
                seg = [p]
                continue
            seg.append(p)
        if len(seg) > 1:
            pieces.append(_bezier(np.asarray(seg), steps))
    if not pieces:
        return np.array([[float(obj.x), float(obj.y)]] * 2)
    return np.concatenate(pieces)


def cut_to_length(path: np.ndarray, length: float) -> np.ndarray:
    """Path cut at `length` px, or with its last segment extended to it."""
    d = np.r_[0.0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
    if length <= 0 or len(path) < 2:
        return path[:1].repeat(2, axis=0)
    if d[-1] >= length:
        k = int(np.searchsorted(d, length))
        k = max(k, 1)
        f = (length - d[k - 1]) / max(d[k] - d[k - 1], 1e-9)
        return np.r_[path[:k], [path[k - 1] + f * (path[k] - path[k - 1])]]
    # too short: extend in the direction of the last non-zero segment
    for j in range(len(path) - 1, 0, -1):
        v = path[j] - path[j - 1]
        n = math.hypot(*v)
        if n > 1e-6:
            return np.r_[path, [path[-1] + v / n * (length - d[-1])]]
    return path


def slider_path(obj: HitObject, steps: int = 32) -> np.ndarray:
    return cut_to_length(path_points(obj, steps), float(obj.length))


def slider_end(obj: HitObject, path: np.ndarray = None) -> tuple[float, float]:
    """Where the slider ends: the path's end after an odd number of slides,
    back at the head after an even number."""
    if not obj.is_slider:
        return float(obj.x), float(obj.y)
    if obj.slides % 2 == 0:
        return float(obj.x), float(obj.y)
    path = slider_path(obj) if path is None else path
    return float(path[-1, 0]), float(path[-1, 1])


def direction_along(path: np.ndarray, at: float = 20.0, from_end: bool = False) -> float:
    """Angle (radians) from the path's start (or end) to the point `at` px
    along it: the direction the slider leaves its head (or arrives at its
    tail)."""
    p = path[::-1] if from_end else path
    d = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    k = min(int(np.searchsorted(d, min(at, d[-1]))), len(p) - 1)
    v = p[k] - p[0]
    if from_end:
        v = -v
    return math.atan2(v[1], v[0])
