"""Clothes wrinkles: the creases taken out of what somebody wears, its shape left in.

What a crease is
----------------
Shading. The cloth is one colour across it and only the light on it changes, by a
tenth or a quarter, over a width between the weave and the body underneath. So it is
looked for in the logarithm of the brightness, where shading is a sum, as what lies
between two scales:

  - finer than 1% of the face's width is the weave, a seam's stitches, the grain. It
    stays as it is;
  - wider than about a third of the face is the shape of the shoulder and the sleeve.
    It stays too;
  - in between, He's guided filter (ECCV 2010) smooths what varies little and keeps
    what varies much, three times over, each time wider. A crease in a fold's shadow
    is judged against its own surroundings first, and the fold after it, which is
    how the fold keeps most of its depth and the crease does not.

What is not one
---------------
A print, a check, a badge: there the colour changes too. The filter is steered by the
colour as well as by the brightness, so an edge that both have is followed. White
letters on a black shirt have no colour to go by, nor has a zip or a button. What
gives those away is how steep they are, half as bright again within a few
millimetres, which cloth is only at its edges. They are left out of what the cloth
round them is judged by, and are given what it is given: a crease under a letter goes
for both, and the letter stands out as it did. Before that, letters came out a tenth
fainter. What such edges close off is judged by itself, too.

Low-contrast stripes in the cloth's own colour are the case this cannot tell from
creases: a tonal stripe or a wide rib fades with them.

Whose clothes
-------------
The segmenter's clothes class (see `segment`), from the head to the feet, in one look
at a crop whose shadows have been lifted: on the frame as shot it lost most of a
black shirt in the shade, and half of a dark coat. Of that, the pieces that lie under
the face, and in a group each place belongs to the face it is nearest below.

What is kept
------------
One field over that crop, how much too bright or too dark each place is. Taking the
creases out is dividing by it, so the colour does not move, and a thumbnail, a 1:1
window and an export are given the same ones without looking again.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import cv2
import numpy as np

from . import segment, srgb

# Every length is a fraction of the face's width.
_GRID = 220                # the face's width, at most, on the grid creases are found on
MIN_FACE = 20              # px of that grid; on a smaller one a crease is no wider than a pixel
_AROUND, _ABOVE, _BELOW = 2.4, 0.2, 9.5    # the crop: to either side, over the face's top and under it

_WEAVE = (0.010, 2.0)      # finer than this is the cloth's texture: of the face, and in grid pixels
_HUE = 0.015               # the colour that steers the filter, smoothed: chroma is noisy in the dark
_LEVELS = ((0.03, 0.05), (0.07, 0.08), (0.15, 0.11))   # the filter's reach, and its eps in log brightness
_HUE_EPS = 2e-4            # and in Lab's a and b over 100
_SUB = 4                   # how much reduced its coefficients are worked out
_DARK = 0.03               # added before the logarithm: below this the variation is noise
_STEEP = (0.4, 0.8)        # log brightness, from least to most within `_STEEP_OVER`, of no crease
_STEEP_OVER = 0.012
_ROUND_STEEP = 0.015       # left out round such a thing
_CARRY = 0.03              # from how far round its share of the creases is taken
_EDGE = 0.015              # the clothes' edge, over which it fades in from the inside
_PIECE = 0.1               # face widths squared: a smaller piece under the face is not looked at
_UNDER = (0.8, 0.8, 6.0)   # where it has to lie: to either side, and from and to below the face's top
_NEXT = 0.15               # over which one person's clothes pass into the next one's
_UNIT = 8192.0             # of the field as stored, to one in log brightness


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _disc(r: float) -> np.ndarray:
    n = max(1, int(round(r)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * n + 1, 2 * n + 1))


def _blur(a: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(a, (0, 0), max(0.3, sigma))


def body_crop(box: Sequence[float], w: int, h: int) -> tuple[int, int, int, int]:
    """The part of a `w` by `h` frame a face's clothes are looked for in, as pixels
    (x0, y0, x1, y1); `box` is the face's, in fractions of the frame."""
    x, y, bw, bh = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    return (max(0, int(x - _AROUND * bw)), max(0, int(y - _ABOVE * bh)),
            min(w, int(math.ceil(x + (1 + _AROUND) * bw))), min(h, int(math.ceil(y + _BELOW * bh))))


def _levelled(p: np.ndarray, guide: list[np.ndarray], held: np.ndarray, r: float, eps: list[float]) -> np.ndarray:
    """He's guided filter of `p` by several guides, over what is `held` and as if there
    were nothing else, its coefficients worked out on a reduced picture (He and Sun's
    fast version, 2015)."""
    h, w = p.shape
    size = (max(1, w // _SUB), max(1, h // _SUB))
    k = 2 * max(1, int(round(r / _SUB))) + 1
    share = cv2.resize(held, size, interpolation=cv2.INTER_AREA) + 1e-6
    over = cv2.blur(share, (k, k))

    def small(a: np.ndarray) -> np.ndarray:
        return cv2.resize(a * held, size, interpolation=cv2.INTER_AREA) / share

    def mean(a: np.ndarray) -> np.ndarray:
        return cv2.blur(a * share, (k, k)) / over
    P, G = small(p), [small(g) for g in guide]
    mp, mg = mean(P), [mean(g) for g in G]
    n = len(G)
    varies = np.empty((*P.shape, n, n), np.float32)
    for i in range(n):
        for j in range(i, n):
            varies[..., i, j] = varies[..., j, i] = mean(G[i] * G[j]) - mg[i] * mg[j]
        varies[..., i, i] += eps[i]
    with_p = np.stack([mean(g * P) - a * mp for g, a in zip(G, mg)], axis=-1)
    a = np.linalg.solve(varies, with_p[..., None])[..., 0]
    b = mp - sum(a[..., i] * mg[i] for i in range(n))

    def whole(v: np.ndarray) -> np.ndarray:
        return cv2.resize(mean(v), (w, h), interpolation=cv2.INTER_LINEAR)
    return sum(whole(a[..., i]) * guide[i] for i in range(n)) + whole(b)


def _worn(small: np.ndarray, face: tuple[float, float, float, float]) -> np.ndarray:
    """The clothes under `face` (x, y, w, h in `small`'s pixels), 0 to 1."""
    fx, fy, fw, fh = face
    h, w = small.shape[:2]
    seen = segment.lit(small, (max(0, int(fx)), max(0, int(fy)), int(fx + fw) + 1, int(fy + fh) + 1), shadows=True)
    worn = segment.probabilities(seen)[..., segment.CLASSES.index("clothes")]
    n, lab = cv2.connectedComponents((worn > 0.5).astype(np.uint8))
    beside, top, bottom = _UNDER
    under = lab[min(h, max(0, int(fy + top * fh))):max(0, int(fy + bottom * fh)),
                max(0, int(fx - beside * fw)):max(0, int(fx + (1 + beside) * fw))]
    ours = np.bincount(under.ravel(), minlength=n) > _PIECE * fw * fw
    ours[0] = False
    return worn * cv2.dilate(ours[lab].astype(np.uint8), _disc(0.05 * fw))


def _whose(shape: tuple[int, int], face: tuple[float, float, float, float],
           others: list[tuple[float, float, float, float]]) -> np.ndarray | float:
    """How much of each place is `face`'s to see to, of all the faces: what is nearest
    below it, by its own size. The shares of two people add up to one where they meet."""
    if not others:
        return 1.0
    y, x = np.mgrid[:shape[0], :shape[1]].astype(np.float32)

    def far(f: tuple[float, float, float, float]) -> np.ndarray:
        middle = f[1] + f[3] / 2
        return np.hypot(x - (f[0] + f[2] / 2), np.maximum(np.maximum(middle - y, y - middle - _BELOW * f[3]), 0.0)) / f[2]
    own, out = far(face), np.ones(shape, np.float32)
    for f in others:
        out *= _smoothstep(-_NEXT, _NEXT, far(f) - own)
    return out


def find(rgb: np.ndarray, box: Sequence[float], others: Sequence[Sequence[float]] = (),
         whole: np.ndarray | None = None) -> dict[str, Any] | None:
    """The creases in the clothes of the person whose face is `box` (fractions of the
    frame); `others` are the other faces'. None when no clothes are seen under it.

    `rgb` is the WHOLE uint8 preview frame. `whole` is the same frame to read the light
    from, for a photo edited from another than the plain one: a white shirt in the sun
    is all one white in the plain one, and shows its creases once Highlights is down.

    Returns {crop, shade}: `crop` is [x, y, w, h] in fractions of the frame, and
    `shade` over it is how much brighter each place is than the cloth without its
    creases, in log brightness times `_UNIT`, int16.
    """
    assert rgb.dtype == np.uint8 and rgb.ndim == 3, "find wants the uint8 frame"
    H, W = rgb.shape[:2]
    x0, y0, x1, y1 = body_crop(box, W, H)
    k = min(1.0, _GRID / max(1.0, box[2] * W))
    fw = box[2] * W * k
    if fw < MIN_FACE:
        return None

    def on_grid(frame: np.ndarray) -> np.ndarray:
        part = np.ascontiguousarray(frame[y0:y1, x0:x1])
        return part if k >= 1.0 else cv2.resize(part, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)

    def placed(b: Sequence[float]) -> tuple[float, float, float, float]:
        return (b[0] * W - x0) * k, (b[1] * H - y0) * k, b[2] * W * k, b[3] * H * k
    small = on_grid(rgb)
    worn = _worn(small, placed(box))
    if worn.max() <= 0.5:
        return None

    img = srgb.to_float(small if whole is None else on_grid(whole))
    light = np.log(img @ np.array([0.2126, 0.7152, 0.0722], np.float32) + _DARK)
    fine, near = _blur(light, 0.005 * fw), _disc(_STEEP_OVER * fw)
    steep = _smoothstep(*_STEEP, cv2.dilate(fine, near) - cv2.erode(fine, near))
    steep = cv2.dilate(steep, _disc(_ROUND_STEEP * fw))
    held = ((worn > 0.5) & (steep < 0.5)).astype(np.float32)
    # What steep edges close off, a badge or the shirt between two lapels, is a piece of
    # its own and is judged against its own tone: a light one would else be darkened
    # towards what is round it, all but its rim.
    n, piece = cv2.connectedComponents(held.astype(np.uint8), connectivity=4)
    tone = np.bincount(piece.ravel(), weights=light.ravel(), minlength=n) / np.maximum(np.bincount(piece.ravel(), minlength=n), 1)
    light -= tone[piece].astype(np.float32)

    def cloth(a: np.ndarray, sigma: float, everywhere: bool = False) -> np.ndarray:
        """`a` smoothed over the cloth alone, so that nothing beside it comes in: for the
        cloth, or for `everywhere` near it."""
        return np.where(everywhere | (held > 0), _blur(a * held, sigma) / np.maximum(_blur(held, sigma), 1e-4), 0.0)
    lab = cv2.cvtColor(np.clip(img, 0.0, 1.0), cv2.COLOR_RGB2LAB) / 100.0
    hue = [cloth(lab[..., c], _HUE * fw) for c in (1, 2)]
    shown = cloth(light, max(_WEAVE[0] * fw, _WEAVE[1]))
    ironed = shown
    for reach, eps in _LEVELS:
        ironed = _levelled(ironed, [ironed, *hue], held, reach * fw, [eps, _HUE_EPS, _HUE_EPS])
    shade = shown - ironed
    # Over what is steep, the cloth's round it: a crease runs on under a letter, and a
    # letter left as it was would stand in a patch of the old light.
    over = _smoothstep(0.0, 0.5, steep)
    shade = (1.0 - over) * shade + over * cloth(shade, _CARRY * fw, everywhere=True)
    inside = np.clip(2.0 * _blur(worn, _EDGE * fw) - 1.0, 0.0, 1.0)
    shade *= inside * _whose(worn.shape, placed(box), [placed(b) for b in others])
    return {"crop": [x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H],
            "shade": np.rint(np.clip(shade * _UNIT, -32767, 32767)).astype(np.int16)}


def remove(out: np.ndarray, found: dict[str, Any], amount: float,
           frame: tuple[float, float, float, float]) -> None:
    """Take `found`'s creases out of `out` (float32 RGB, white at 1), in place.

    `frame` is the whole photo's size in this array's pixels and where the array
    starts in it, (w, h, x, y). Nothing beyond the array is needed.
    """
    W, H, ox, oy = frame
    h, w = out.shape[:2]
    cx, cy, cw, ch = found["crop"]
    x0, y0 = max(0, int(math.floor(cx * W - ox))), max(0, int(math.floor(cy * H - oy)))
    x1, y1 = min(w, int(math.ceil((cx + cw) * W - ox))), min(h, int(math.ceil((cy + ch) * H - oy)))
    if x1 <= x0 or y1 <= y0:
        return
    shade = found["shade"].astype(np.float32) / _UNIT
    gh, gw = shade.shape
    if gw > cw * W:
        # A picture smaller than the grid: each of its pixels holds several of the grid's.
        gw, gh = max(1, int(round(cw * W))), max(1, int(round(ch * H)))
        shade = cv2.resize(shade, (gw, gh), interpolation=cv2.INTER_AREA)
    # Grid coordinates of the middle of this array's pixels.
    gx = (np.arange(x0, x1, dtype=np.float32) + 0.5 + ox - cx * W) * (gw / (cw * W)) - 0.5
    gy = (np.arange(y0, y1, dtype=np.float32) + 0.5 + oy - cy * H) * (gh / (ch * H)) - 0.5
    here = cv2.remap(shade, np.tile(gx, (len(gy), 1)), np.repeat(gy[:, None], len(gx), axis=1),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if here.any():
        out[y0:y1, x0:x1] *= np.exp(-amount * here)[..., None]
