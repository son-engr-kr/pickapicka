"""Fair skin: the sliders that make the faces in a photo fair, measured from the photo.

What the look is
----------------
Skin that is bright, without a yellow or green cast, soft, and still alive. Made by
paling alone (lightness up and chroma down, on the skin) it reads as a ghost, and by
cooling alone it reads as ill: Temperature takes red out as it puts blue in, so a face
under lamps comes out darker and greener. On one at CIELAB L* 39 and hue 64 degrees,
Temperature -55 on the skin gave 37 and 72.

So it is done in the order a person would, each step a slider the editor has:

  1. Exposure on the whole photo, until the face is lit. The room goes up with it, which
     is what keeps the face part of the picture.
  2. On a Skin layer, a little less Contrast and Saturation, for softness, and
     Temperature and Tint together, to the hue and chroma below.
  3. Exposure on that layer, for the last of the lightness.
  4. Smooth, lightly.

Where it aims
-------------
L* 64.5, hue 55 degrees and chroma about 26 or less, as the median over the faces' skin.
These were chosen by eye on one lamp-lit portrait, as halfway between two of a row of
stronger and weaker ones (61 and 68), and looked at on eight others. They are a starting point for the person to move, not a
measure of what skin should be: everybody in the photo is taken towards them, whatever
their own skin is.

Exposure only ever goes up, by no more than the limits below, and stops early where it
would burn out more of the frame. Light so coloured that the skin has lost its own hue
(a red stage, a blue screen) cannot be undone by Temperature and Tint: `Fit.coloured`
says when it was too much.
"""
from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from . import editing

LIGHT, HUE, CHROMA = 64.5, 55.0, 26.0
_PALE = 18.0                       # chroma under which skin looks grey
_LIT = 58.0                        # L* the whole photo's exposure brings the face to; the layer does the rest
_PHOTO_UP, _SKIN_UP = 2.0, 0.9     # stops, at most
_STEP = 0.05                       # of a stop: how finely exposures are tried
_BURNT, _BURN_MORE = 250, 0.02     # a level that is burnt out, and how much more of the frame may be

CONTRAST, SATURATION, SMOOTH = -28, -12, 45

_TEMPS, _TINTS = (-60, 0), (-30, 60)
_STAY = 0.02                       # what a point of Temperature or Tint costs, in units of colour
_SKIN_HUES = (15.0, 95.0)          # outside these it is the light's colour, not the skin's
_NEAR = 12.0                       # how far off in colour still counts as there

_SURE = 0.6                        # how much of a pixel is skin, to be measured
_ENOUGH = 60                       # pixels of it, on the small frame


@dataclass(frozen=True)
class Fit:
    edit: dict[str, Any]           # the edit it was given with the sliders set, normalized
    layer: int                     # which of its layers is the Skin one
    coloured: bool                 # the light's colour is too strong to take out


def _skin_colour(rgb: np.ndarray, skin: np.ndarray) -> tuple[float, float, float]:
    """L*, chroma and hue in degrees: the median of the pixels in `skin`."""
    px = rgb[skin][None].astype(np.float32) / 255.0
    light, a, b = np.median(cv2.cvtColor(px, cv2.COLOR_RGB2LAB)[0], axis=0)
    return float(light), float(np.hypot(a, b)), float(np.degrees(np.arctan2(b, a)))


def _off(chroma: float, hue: float) -> float:
    """How far a skin colour is from where this aims, in CIELAB units."""
    across = np.radians(hue - HUE) * chroma
    return float(np.hypot(across, max(0.0, chroma - CHROMA) + max(0.0, _PALE - chroma)))


def new_layer() -> dict[str, Any]:
    """A plain Skin layer, as the editor adds one, with the softness set."""
    layer = editing.normalize_mask({"type": "auto", "group": "skin", "feather": 0,
                                    "adj": {"contrast": CONTRAST, "saturation": SATURATION}})
    assert layer is not None
    return layer


def layer_of(e: dict[str, Any]) -> int | None:
    """Which of a normalized edit's layers is its plain Skin one."""
    return next((i for i, m in enumerate(e["masks"]) if m["type"] == "auto" and m["group"] == "skin"
                 and not m["parts"] and not m["invert"]), None)


def _lowest(ok: Callable[[float], bool], low: float, high: float) -> float:
    """The lowest exposure in low..high that is `ok`, to a twentieth of a stop; `high` when none is."""
    a, b = 0, round((high - low) / _STEP)
    while a < b:
        mid = (a + b) // 2
        a, b = (a, mid) if ok(low + _STEP * mid) else (mid + 1, b)
    return round(low + _STEP * a, 2)


def fit(edit: dict[str, Any] | None, skin: np.ndarray,
        render: Callable[[dict[str, Any]], np.ndarray]) -> Fit | None:
    """`edit` with the sliders of this look set for one photo; what else is in it stays.

    `render` gives the photo, small, under an edit, and `skin` (0..1, the same shape) is
    how much of each pixel is a face's skin. None when there is too little skin to
    measure. The edit is taken to be at the current process version."""
    on = skin > _SURE
    if int(on.sum()) < _ENOUGH:
        return None
    e = copy.deepcopy(editing.normalize(edit))
    at = layer_of(e)
    if at is None:
        at = len(e["masks"])
        e["masks"].append(new_layer())
    e["masks"][at].update(enabled=True, amount=100)
    adj = e["masks"][at]["adj"]
    adj.update(exposure=0.0, temp=0, tint=0, contrast=0, saturation=0)

    def burnt(out: np.ndarray) -> float:
        return float((out.max(axis=2) >= _BURNT).mean())

    # 1. the light, on the whole photo
    own = float(e["exposure"])
    before = render(e)
    room = burnt(before) + _BURN_MORE

    def lit(stops: float) -> bool:
        e["exposure"] = stops
        out = render(e)
        return _skin_colour(out, on)[0] >= _LIT or burnt(out) > room

    stops = _lowest(lit, own, own + _PHOTO_UP)
    e["exposure"] = stops
    if burnt(render(e)) > room:                 # that was the first step too far
        e["exposure"] = max(own, round(stops - _STEP, 2))

    # 2. the colour, on the skin
    adj.update(contrast=CONTRAST, saturation=SATURATION)
    _, _, hue = _skin_colour(before, on)
    its_own = _SKIN_HUES[0] <= hue <= _SKIN_HUES[1]

    def balance(step: int, around: tuple[int, int] | None = None) -> None:
        """The best Temperature and Tint `step` apart, over all of them or next to `around`."""
        def near(span: tuple[int, int], mid: int | None) -> list[int]:
            return [v for v in (range(span[0], span[1] + 1, step) if mid is None
                                else (mid - step, mid, mid + step)) if span[0] <= v <= span[1]]

        def cost(pair: tuple[int, int]) -> float:
            adj.update(temp=pair[0], tint=pair[1])
            _, chroma, turned = _skin_colour(render(e), on)
            return _off(chroma, turned) ** 2 + _STAY ** 2 * (pair[0] ** 2 + pair[1] ** 2)

        temps, tints = near(_TEMPS, around and around[0]), near(_TINTS, around and around[1])
        best = min(((t, i) for t in temps for i in tints), key=cost)
        adj.update(temp=best[0], tint=best[1])

    if its_own:
        balance(15)
        for step in (8, 4, 2):
            balance(step, (adj["temp"], adj["tint"]))

    # 3. the last of the lightness. It strengthens the colour, and taking that out again
    # darkens the skin a little, so each is settled once more after the other.
    def fair(stops: float) -> bool:
        adj["exposure"] = stops
        return _skin_colour(render(e), on)[0] >= LIGHT

    adj["exposure"] = _lowest(fair, 0.0, _SKIN_UP)
    if its_own:
        for step in (15, 8, 4, 2):
            balance(step, (adj["temp"], adj["tint"]))
        adj["exposure"] = _lowest(fair, 0.0, _SKIN_UP)
    _, chroma, hue = _skin_colour(render(e), on)

    # 4. smooth
    e["portrait"] = {**(e["portrait"] or {}), "smooth": max(SMOOTH, (e["portrait"] or {}).get("smooth", 0))}
    return Fit(editing.normalize(e), at, not its_own or _off(chroma, hue) > _NEAR)
