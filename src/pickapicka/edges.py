"""Fitting a mask to the edges of the photo it was found on.

A network draws a mask on a coarse grid, 256 pixels to the frame for one of them here, so
its edge runs beside the real one, in steps. The guided filter (He, Sun and Tang, 2010)
moves it over: within a few pixels of each place the mask is written as a straight line
through the photo's three colours, so where they turn, it does. Hair, spokes and leaves
come out that no grid that coarse could hold.

Everything it needs of the photo is worked out once (`guide`), on a grid of half the size
as in the authors' fast version (He and Sun, 2015); a mask is then fitted in some 25 ms,
which a slider can wait for. Each pixel goes by the line of the window round it alone. The
paper averages the lines of all the windows it lies in, and on a made picture, with masks
about as far off as the networks' are, that left the error round the rim a tenth to a third
higher.

Fitted once, a mask that sat beside the edge leaves a faint glow of what is behind, the more
the further off it was. Most masks are of a thing, which is in it or out of it, and those are
fitted twice, made steeper in between (`outline`): on the same picture their mean error went
from 0.08 as they came to 0.06 fitted once and 0.02 fitted twice, and for outlines out of
focus twice was never worse. A third time changed nothing to speak of on ten photos. The mask
of what lies between two distances is meant to fade, and is fitted once.
"""
from __future__ import annotations

import cv2
import numpy as np

_REACH = 0.004             # how far an edge may move, of the frame's long side: 8 px of the preview's 2048
_EPS = 1e-4                # in colour squared, from 0 to 1: a step of 0.01 is an edge
_SUB = 2
_STEEPER = 2.5             # how much steeper a ramp is made between the two fits of an outline


def _mean(a: np.ndarray, r: int) -> np.ndarray:
    return cv2.blur(a, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT_101)


def guide(rgb: np.ndarray) -> dict[str, np.ndarray]:
    """What `fit` needs of a photo: itself, and round each place of the smaller grid its
    mean colour and the inverse of how its colours vary together."""
    assert rgb.dtype == np.uint8 and rgb.ndim == 3, f"expected 8-bit RGB, got {rgb.dtype} {rgb.shape}"
    h, w = rgb.shape[:2]
    r = max(1, int(round(_REACH * max(h, w) / _SUB)))
    small = cv2.resize(rgb, (max(1, w // _SUB), max(1, h // _SUB)), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    mean = _mean(small, r)

    def varies(i: int, j: int) -> np.ndarray:
        return _mean(small[..., i] * small[..., j], r) - mean[..., i] * mean[..., j] + (_EPS if i == j else 0.0)
    a, b, c, d, e, f = (varies(*ij) for ij in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)))
    inv = np.dstack([d * f - e * e, c * e - b * f, b * e - c * d, a * f - c * c, b * c - a * e, a * d - b * b])
    inv /= (a * inv[..., 0] + b * inv[..., 1] + c * inv[..., 2])[..., None]
    return {"rgb": rgb, "small": small, "mean": mean, "inverse": inv, "reach": np.array(r)}


def grid(g: dict[str, np.ndarray]) -> tuple[int, int]:
    """The width and height a mask is handed to `fit` in."""
    return g["small"].shape[1], g["small"].shape[0]


def fit(g: dict[str, np.ndarray], mask: np.ndarray) -> np.ndarray:
    """`mask` (float32, 0 to 1, on `grid`) with its edges on the photo's, at the photo's
    own size, as bytes."""
    assert mask.shape == g["small"].shape[:2], f"a mask of {mask.shape} for a grid of {g['small'].shape[:2]}"
    r, mean, inv = int(g["reach"]), g["mean"], g["inverse"]
    at = _mean(mask, r)
    x, y, z = (_mean(g["small"][..., i] * mask, r) - mean[..., i] * at for i in range(3))
    line = np.dstack([inv[..., 0] * x + inv[..., 1] * y + inv[..., 2] * z,
                      inv[..., 1] * x + inv[..., 3] * y + inv[..., 4] * z,
                      inv[..., 2] * x + inv[..., 4] * y + inv[..., 5] * z])
    line = np.dstack([line, at - (line * mean).sum(axis=2)])
    h, w = g["rgb"].shape[:2]
    line = cv2.resize(line, (w, h), interpolation=cv2.INTER_LINEAR)
    # The line's value at each pixel, times 255: the photo's bytes are 255 times its colours.
    out = cv2.transform(cv2.multiply(line[..., :3], g["rgb"], dtype=cv2.CV_32F), np.ones((1, 3), np.float32))
    return cv2.addWeighted(out, 1.0, line[..., 3], 255.0, 0.0, dtype=cv2.CV_8U)


def outline(g: dict[str, np.ndarray], mask: np.ndarray) -> np.ndarray:
    """`fit` for the mask of a thing, at any size: fitted, made steeper about its middle, and
    fitted again."""
    small = lambda m: cv2.resize(m, grid(g), interpolation=cv2.INTER_AREA)
    near = small(fit(g, small(mask))).astype(np.float32) / 255.0
    return fit(g, np.clip((near - 0.5) * _STEEPER + 0.5, 0.0, 1.0))
