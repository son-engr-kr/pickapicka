"""A made-up head for the tests: the 478 points of a face mesh, set out by hand, and a
drawing of them. Nobody's face, and no model needed: where the head is and how it is
turned are known exactly.
"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from pickapicka import facemesh, openeyes, srgb

SKIN, WALL = np.array([0.42, 0.26, 0.19]), np.array([0.10, 0.11, 0.12])      # linear light
_BROW, _WHITE, _IRIS, _LASH = (0.07, 0.045, 0.03), (0.55, 0.55, 0.55), (0.10, 0.06, 0.03), (0.02, 0.015, 0.01)
_LIPS, _SHADE = (0.32, 0.10, 0.09), (0.30, 0.17, 0.12)
OPEN, SHUT = 0.32, 0.03            # the lids apart, of an eye's width
EYE = 0.44                         # an eye's width, of half the face's


def head(lid: float = OPEN) -> np.ndarray:
    """The points in the head's own units, half the face's width: x to the right of the
    picture, y down it, z away from the camera. The upper lids come down to the lower."""
    pts = np.random.default_rng(5).uniform(-0.7, 0.7, (478, 2)) * [1.0, 1.3]     # somewhere on the face
    a = np.linspace(0.0, 2 * np.pi, len(openeyes._OUTLINE), endpoint=False)
    pts[list(openeyes._OUTLINE)] = np.c_[np.sin(a), -1.35 * np.cos(a)]
    pts[4] = (0.0, 0.28)                                                         # the tip of the nose
    b = np.linspace(0.0, 2 * np.pi, 16, endpoint=False)
    t = np.linspace(-1.0, 1.0, 9)[1:-1]                                          # corner to corner
    arch = EYE * (1.0 - t ** 2) / (1.0 - t[2:5] ** 2).mean()                     # 1 for `_gap`
    for k, (eye, side) in enumerate(zip(facemesh.EYES, (-1.0, 1.0))):
        c = np.array([0.43 * side, -0.22])
        pts[eye["outer"]], pts[eye["inner"]] = c + [EYE / 2 * side, 0.0], c - [EYE / 2 * side, 0.0]
        pts[list(eye["upper"])] = c + np.c_[-side * EYE / 2 * t, (OPEN / 2 - lid) * arch]
        pts[list(eye["lower"])] = c + np.c_[-side * EYE / 2 * t, OPEN / 2 * arch]
        pts[list(openeyes._NEAR_RING[k])] = c + np.c_[0.245 * np.cos(b), 0.15 * np.sin(b)]
        s = np.linspace(-0.27, 0.27, 5)
        pts[list(openeyes._BROW[k])] = c + np.concatenate([np.c_[s, -0.36 + 0.5 * s ** 2], np.c_[s, -0.27 + 0.5 * s ** 2]])
    x, y = pts[:, 0], pts[:, 1] / 1.35
    z = 0.9 * (1.0 - np.sqrt(np.clip(1.0 - 0.9 * (x ** 2 + y ** 2), 0.0, 1.0)))
    z -= 0.35 * np.exp(-(x / 0.16) ** 2 - ((pts[:, 1] - 0.2) / 0.3) ** 2)        # the nose stands out
    return np.c_[pts, z]


def placed(points: np.ndarray, scale: float, at: tuple[float, float], turn: tuple[float, float, float] = (0.0, 0.0, 0.0),
           seen: float = 0.99) -> facemesh.Mesh:
    """The head in a picture, half its face `scale` px wide and its middle at `at`, turned
    by `turn`: to the side, up or down, and leaning over, in degrees."""
    yaw, pitch, roll = np.radians(turn)
    about_y = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
    about_x = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]])
    about_z = np.array([[np.cos(roll), -np.sin(roll), 0], [np.sin(roll), np.cos(roll), 0], [0, 0, 1]])
    p = scale * points @ (about_z @ about_x @ about_y).T
    xy = p[:, :2] + at
    gap = tuple(facemesh._gap(xy, e) for e in facemesh.EYES)
    blink = (0.05, 0.05) if min(gap) > facemesh.OPEN_GAP else (0.9, 0.9)
    return facemesh.Mesh(points=xy, depth=p[:, 2], seen=seen, blink=blink, gap=gap)


def box(mesh: facemesh.Mesh) -> list[float]:
    """Its face as a detector gives it: x, y, w, h in pixels."""
    lo, hi = mesh.points[list(openeyes._OUTLINE)].min(0), mesh.points[list(openeyes._OUTLINE)].max(0)
    return [*(float(v) for v in lo), *(float(v) for v in hi - lo)]


def draw(meshes: list[facemesh.Mesh], size: tuple[int, int], light: Any = 1.0, noise: float = 0.0,
         seed: int = 0, wall: Any = WALL) -> np.ndarray:
    """The heads in front of a wall, uint8, `size` being (w, h). `light` multiplies the
    linear light and `noise` is grain, in levels. A shut eye is a line of lashes, which
    reach past its corner and down on the cheek."""
    fine = 4
    img = np.empty((size[1] * fine, size[0] * fine, 3), np.float32)
    img[:] = wall

    def fill(pts: np.ndarray, colour: Any) -> None:
        cv2.fillPoly(img, [np.rint((pts + 0.5) * fine * 16).astype(np.int32)], [float(v) for v in colour], cv2.LINE_8, 4)

    def line(pts: np.ndarray, colour: Any, width: float) -> None:
        cv2.polylines(img, [np.rint((pts + 0.5) * fine * 16).astype(np.int32)], False, colour,
                      max(1, round(width * fine)), cv2.LINE_8, 4)

    for m in meshes:
        p = m.points
        fill(p[list(openeyes._OUTLINE)], SKIN)
        across, down = (p[454] - p[234]) / 2, (p[152] - p[10]) / 2.7
        nose, wide = p[4], float(np.linalg.norm(across))
        fill(nose + np.array([[-0.13, 0.0], [0.0, 0.07], [0.13, 0.0], [0.0, -0.03]]) @ [across, down], _SHADE)
        a = np.linspace(0.0, 2 * np.pi, 24, endpoint=False)
        fill(nose + np.c_[0.32 * np.cos(a), 0.42 + 0.09 * np.sin(a)] @ [across, down], _LIPS)
        for k, eye in enumerate(facemesh.EYES):
            fill(cv2.convexHull(p[list(openeyes._BROW[k])].astype(np.float32))[:, 0], _BROW)
            outer, inner = p[eye["outer"]], p[eye["inner"]]
            upper, lower = p[list(eye["upper"])], p[list(eye["lower"])]
            rim = np.concatenate([[outer], upper, [inner], lower[::-1]])
            fill(rim, _WHITE)
            inside = np.zeros(img.shape[:2], np.uint8)
            cv2.fillPoly(inside, [np.rint((rim + 0.5) * fine * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
            iris = np.zeros_like(inside)
            c = np.rint(((outer + inner) / 2 + 0.5) * fine).astype(int)
            cv2.circle(iris, [int(v) for v in c], round(0.2 * EYE * wide * fine), 1, -1)
            img[(inside & iris) > 0] = _IRIS
            lid = np.concatenate([[outer], upper, [inner]])
            line(lid, _LASH, 0.05 * EYE * wide)
            if m.shut:
                past, on = outer + 0.18 * (outer - inner), 0.1 * EYE * down
                for q in np.linspace(0.0, 1.0, 14):
                    root = past + q * (inner - past)
                    line(np.stack([root, root + on]), _LASH, 0.02 * EYE * wide)
    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA) * np.float32(light)
    levels = srgb.from_linear(np.clip(img, 0.0, 1.0)) * 255.0
    levels = levels + np.random.default_rng(seed).normal(0.0, 1.0, levels.shape[:2])[..., None] * noise
    return np.clip(np.rint(levels), 0, 255).astype(np.uint8)
