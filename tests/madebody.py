"""A made-up person for the tests: joints set out by hand, and a drawing round them. Where
everything is and how wide it is are known exactly, and no model is needed.

Lengths are in `U`, the width of the face, on a picture `W` by `H`.
"""
from __future__ import annotations

from typing import Any, Sequence

import cv2
import numpy as np

from pickapicka import pose

W, H, U = 1200, 1600, 100.0
WALL, FLOOR = (188, 182, 172), (120, 104, 88)
SKIN, SHIRT, JEANS, SHOES, HAIR = (214, 172, 146), (62, 92, 150), (52, 56, 72), (30, 28, 28), (44, 34, 30)

# From the middle of the face, for the side at the picture's right; the other is its mirror.
_SIDE = {"EYE": (0.22, -0.15), "EAR": (0.50, -0.05), "SHOULDER": (0.95, 1.40), "ELBOW": (1.50, 3.00),
         "WRIST": (1.90, 4.45), "HIP": (0.52, 4.60), "KNEE": (0.62, 6.60), "ANKLE": (0.66, 8.60)}
_WIDE = {"arm": ((0.32, 0.27), (0.26, 0.18)), "leg": ((0.44, 0.36), (0.34, 0.26))}      # either end of each bone


def joints(at: tuple[float, float] = (600.0, 300.0), u: float = U, **moved: tuple[float, float]) -> np.ndarray:
    """The 17 points of somebody with their face's middle `at`, as `pose.read` gives them.
    `moved` puts one elsewhere, by its name: ELBOW both, L_ELBOW the one at the right."""
    p = np.zeros((17, 3))
    p[:, 2] = 0.9
    p[pose.NOSE, :2] = (0.0, 0.10)
    for name, (x, y) in _SIDE.items():
        for side, turn in (("L_", 1.0), ("R_", -1.0)):
            mx, my = moved.get(side + name, moved.get(name, (x, y)))
            p[getattr(pose, side + name), :2] = (mx * turn, my)
    p[:, :2] = p[:, :2] * u + at
    return p


def box(at: tuple[float, float] = (600.0, 300.0), u: float = U, size: tuple[int, int] = (W, H)) -> list[float]:
    """The face's box, as fractions of the picture."""
    return [(at[0] - u / 2) / size[0], (at[1] - 0.65 * u) / size[1], u / size[0], 1.3 * u / size[1]]


def _tube(img: np.ndarray, a: np.ndarray, b: np.ndarray, wide: tuple[float, float], colour: Any) -> None:
    """A limb from `a` to `b`, `wide` to either side at its ends."""
    d = (b - a) / max(1e-6, float(np.hypot(*(b - a))))
    n = np.array([-d[1], d[0]])
    corners = np.array([a + n * wide[0], b + n * wide[1], b - n * wide[1], a - n * wide[0]])
    cv2.fillConvexPoly(img, np.rint(corners * 16).astype(np.int32), colour, cv2.LINE_AA, 4)
    for p, r in ((a, wide[0]), (b, wide[1])):
        cv2.circle(img, tuple(int(v) for v in np.rint(p * 16)), int(round(r * 16)), colour, -1, cv2.LINE_AA, 4)


def _round(img: np.ndarray, at: Sequence[float], radii: tuple[float, float], colour: Any) -> None:
    cv2.ellipse(img, tuple(int(v) for v in np.rint(np.asarray(at) * 16)), tuple(int(round(r * 16)) for r in radii),
                0, 0, 360, colour, -1, cv2.LINE_AA, 4)


def draw(people: Sequence[np.ndarray], u: float = U, size: tuple[int, int] = (W, H),
         ground: np.ndarray | None = None, all_one: Any = None) -> np.ndarray:
    """The people over `ground`, a wall and a floor when none is given; in one colour, to
    see them as a shape, with `all_one`."""
    if ground is None:
        ground = np.full((size[1], size[0], 3), WALL, np.uint8)
        ground[int(0.7 * size[1]):] = FLOOR
    img, c = ground.copy(), (lambda colour: colour if all_one is None else all_one)
    for p in people:
        at = lambda name: p[getattr(pose, name), :2]
        for s in ("L_", "R_"):
            for (a, b), wide in zip((("HIP", "KNEE"), ("KNEE", "ANKLE")), _WIDE["leg"]):
                _tube(img, at(s + a), at(s + b), tuple(w * u for w in wide), c(JEANS))
            _round(img, at(s + "ANKLE") + [0.0, 0.32 * u], (0.30 * u, 0.18 * u), c(SHOES))
        (lx, ly), (rx, ry) = at("L_SHOULDER"), at("R_SHOULDER")
        (hx, hy), (gx, gy) = at("L_HIP"), at("R_HIP")
        side = np.array([lx - rx, ly - ry]) / np.hypot(lx - rx, ly - ry)
        waist = [(1 - 0.55) * np.array([(lx + rx) / 2, (ly + ry) / 2]) + 0.55 * np.array([(hx + gx) / 2, (hy + gy) / 2])
                 + s * 0.86 * u * side for s in (1, -1)]
        trunk = np.array([(rx, ry) - 0.22 * u * side, (lx, ly) + 0.22 * u * side, waist[0],
                          (hx, hy) + 0.40 * u * side, (gx, gy) - 0.40 * u * side, waist[1]])
        cv2.fillPoly(img, [np.rint(trunk * 16).astype(np.int32)], c(SHIRT), cv2.LINE_AA, 4)
        for s in ("L_", "R_"):
            for (a, b), wide, colour in zip((("SHOULDER", "ELBOW"), ("ELBOW", "WRIST")), _WIDE["arm"], (SHIRT, SKIN)):
                _tube(img, at(s + a), at(s + b), tuple(w * u for w in wide), c(colour))
            hand = u * (at(s + "WRIST") - at(s + "ELBOW")) / np.hypot(*(at(s + "WRIST") - at(s + "ELBOW")))
            _tube(img, at(s + "WRIST") + 0.2 * hand, at(s + "WRIST") + 0.7 * hand, (0.22 * u, 0.18 * u), c(SKIN))
        face = p[pose.NOSE, :2] - [0.0, 0.10 * u]
        _tube(img, face + [0.0, 0.5 * u], (at("L_SHOULDER") + at("R_SHOULDER")) / 2, (0.30 * u, 0.30 * u),
              c(tuple(int(0.9 * v) for v in SKIN)))
        _round(img, face - [0.0, 0.15 * u], (0.58 * u, 0.80 * u), c(HAIR))
        _round(img, face, (0.50 * u, 0.66 * u), c(SKIN))
        if all_one is None:
            line = lambda a, b, colour, thick: cv2.line(img, *(tuple(int(v) for v in np.rint((face + np.array(q) * u) * 16))
                                                               for q in (a, b)), colour, max(1, round(thick * u)), cv2.LINE_AA, 4)
            for s in (-1, 1):
                _round(img, face + [0.22 * u * s, -0.15 * u], (0.09 * u, 0.05 * u), (250, 250, 250))
                _round(img, face + [0.22 * u * s, -0.15 * u], (0.04 * u, 0.04 * u), (40, 30, 24))
                line((0.12 * s, -0.30), (0.33 * s, -0.31), (60, 44, 36), 0.03)
            line((0.0, -0.10), (-0.04, 0.14), (170, 130, 108), 0.03)
            line((-0.15, 0.35), (0.15, 0.35), (150, 70, 70), 0.04)
    return img
