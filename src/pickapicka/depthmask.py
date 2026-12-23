"""How far away everything in a photo is, and the mask of what lies between two distances.

The model
---------
Depth Anything V2 Small (Yang and others, 2024; Apache-2.0), from `modelstore`'s pack
"depth". It answers with one over the distance, to a scale it does not know: nought is as
far as there is, and nearer is more. Half a second a photo.

The scale
---------
From 0, the nearest thing in the photo, to 100, the furthest. One over the distance packs
all that is past a few metres into its last few units, a landscape's whole middle ground or
the people behind somebody close to the lens, so its square root is counted: of the ways
tried on 34 photos' maps, the one that left the most room between people, trees and houses,
to the eye. It says which of two things is nearer, not by how many metres, and it is each
photo's own.

Its edges
---------
Between a person and the wall behind them the network draws a slope, a few of its pixels
wide, where there is nothing: a mask of the middle distance would trace everybody in it.
Each pixel of such a slope is given to the side it is closer to (toggle mapping, Kramer
and Bruckner, 1975), and the mask is then fitted to the photo's edges (`edges`).
"""
from __future__ import annotations

import cv2
import numpy as np

from . import modelstore, onnxopts

PACK = "depth"
_SHORT, _LONG, _PATCH = 518, 1540, 14      # the short side it was trained at, the longest one here, and its patches
_SLOPE = 5                 # how many pixels wide an edge's slope can be
_STEP = 6.0                # and from how much of a step, on the scale, it is an edge and not a floor
_FADE = 0.5                # how far a mask fades past its ends at feather 100, of the scale
_FADE_LEAST = 1.0

_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


def is_ready() -> bool:
    return modelstore.is_ready(PACK)


def _seen(h: int, w: int) -> tuple[int, int]:
    """The size (across, down) the network is shown an `h` by `w` photo at."""
    k = min(_SHORT / min(h, w), _LONG / max(h, w))
    return tuple(max(1, int(round(v * k / _PATCH))) * _PATCH for v in (w, h))


def read(rgb: np.ndarray) -> np.ndarray:
    """How far away each place of a photo is, 0 to 100, float32 on the network's grid."""
    assert rgb.dtype == np.uint8 and rgb.ndim == 3, f"expected 8-bit RGB, got {rgb.dtype} {rgb.shape}"
    pack = modelstore.PACKS[PACK]
    assert modelstore.is_ready(PACK), f"{pack.title}: the model is not downloaded"
    size = _seen(*rgb.shape[:2])
    small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    near = onnxopts.run_once(str(pack.folder / pack.files[0].name),
                             {"pixel_values": ((small - _MEAN) / _STD).transpose(2, 0, 1)[None]})[0][0]
    return scale(near)


def scale(near: np.ndarray) -> np.ndarray:
    """The network's answer on the scale of 0 to 100, its slopes taken out."""
    lo, hi = np.percentile(near, (0.5, 99.5))
    far = (100.0 * (1.0 - np.sqrt(np.clip((near - lo) / max(hi - lo, 1e-6), 0.0, 1.0)))).astype(np.float32)
    k = np.ones((_SLOPE, _SLOPE), np.uint8)
    least, most = cv2.erode(far, k), cv2.dilate(far, k)
    return np.where(most - least > _STEP, np.where(far - least < most - far, least, most), far)


def _smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def between(far: np.ndarray, start: float, end: float, feather: float) -> np.ndarray:
    """How much of each place lies from `start` to `end` on the scale: 1 there, fading to
    0 past either."""
    fade = max(_FADE_LEAST, feather * _FADE)
    return _smoothstep((far - start) / fade + 1.0) * _smoothstep((end - far) / fade + 1.0)


def alpha(far: np.ndarray, start: float, end: float, feather: float, size: tuple[int, int]) -> np.ndarray:
    """`between` on a grid of `size` (across, down), for `edges.fit`."""
    return cv2.resize(between(far, start, end, feather), size, interpolation=cv2.INTER_LINEAR)
