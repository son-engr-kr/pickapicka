"""The basic tone sliders, as process version 4 has them.

Up to version 3, Exposure, Contrast, Highlights, Shadows, Whites and Blacks were
one curve a channel over a picture that ended at white. Highlights at -100 took
white down to mid grey, Shadows at +100 took black up to it, and what a RAW holds
past white was gone before any of them ran. Here:

  - the light goes on past white until the last of them has had it, so
    Highlights, Whites and a lower Exposure bring back what the sensor recorded;
  - Highlights and Shadows change the light of whole areas, not of single
    pixels. How bright an area is comes from an edge-keeping blur of the picture
    (a guided filter), and every pixel of it is multiplied by the same amount, so
    a sky comes down with its clouds as contrasty as they were, black stays black
    and no colour turns;
  - what is still past white at the end is cut off the way a camera does it (see
    `cut`), which fades a blown colour to white instead of turning it cyan;
  - Contrast, Whites and Blacks bend towards black and white and end there.

The light is in units of white. Brightness is in stops of it: 0 is white, -1 half
of that, mid grey -2.5.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, Callable

import cv2
import numpy as np

from . import srgb

# ----- how bright each area is ----------------------------------------------

_GRID = 512            # the blur works on a picture about this long
_REACH = 0.02          # radius of its window, of the long edge
_EDGE = 0.25           # variance, in stops squared, that counts as an edge and is kept
_FLOOR = -12.0         # stops; what is darker counts as this dark


def _block(frame_long: float) -> tuple[int, int]:
    """Pixels to a side of one block of the working grid, and the blur's radius in
    blocks."""
    k = max(1, round(frame_long / _GRID))
    return k, max(1, round(_REACH * frame_long / k))


def padding(frame_long: float) -> float:
    """Pixels around a window that decide what Highlights and Shadows do in it:
    the blur runs twice, and the grid ends in part blocks."""
    k, r = _block(frame_long)
    return float((2 * r + 2) * k)


def _areas(stops: np.ndarray, frame_long: float, origin: tuple[float, float]) -> np.ndarray:
    """The brightness of the area around each pixel: `stops` smoothed, except
    across an edge (He et al., "Guided Image Filtering", with the picture as its
    own guide). The grid's blocks are the whole photo's, wherever `stops` is cut
    out of it, so a window gets what the whole frame gets."""
    k, r = _block(frame_long)
    h, w = stops.shape
    x0, y0 = (int(round(v)) % k for v in origin)
    grid = cv2.copyMakeBorder(stops, y0, -(h + y0) % k, x0, -(w + x0) % k, cv2.BORDER_REPLICATE)
    size = (grid.shape[1], grid.shape[0])
    small = cv2.resize(grid, (size[0] // k, size[1] // k), interpolation=cv2.INTER_AREA)
    win = (2 * r + 1, 2 * r + 1)
    mean = cv2.blur(small, win)
    var = cv2.max(cv2.blur(small * small, win) - mean * mean, 0.0)
    a = var / (var + _EDGE)
    b = cv2.blur(mean * (1.0 - a), win)
    a = cv2.blur(a, win)
    up = [cv2.resize(v, size, interpolation=cv2.INTER_LINEAR)[y0:y0 + h, x0:x0 + w] for v in (a, b)]
    return up[0] * stops + up[1]


# ----- what Highlights and Shadows do to an area ----------------------------

_KNEE = -2.5           # Highlights start here, mid grey
_HEADROOM = 0.75       # stops a RAW usually holds past white
_PULL = 0.75           # how far past the top the shoulder aims, which is what darkens the rest
_TOP = -0.12           # where the brightest light a file holds ends up at -100
_TAPER = 0.6           # stops under the top over which the shoulder lets go
_LIFT = 1.8            # stops Shadows adds at +100...
_LIFT_FROM, _LIFT_FULL = -1.5, -5.5   # ...rising between these


def _smooth(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _bend(x: np.ndarray, m: float) -> np.ndarray:
    """From 0 to 1, leaving 0 with slope `m` and reaching 1 with slope 1/m; past
    1, straight on."""
    return np.where(x <= 1.0, m * x / (1.0 + (m - 1.0) * np.minimum(x, 1.0)), 1.0 + (x - 1.0) / m)


def area_gain(areas: np.ndarray, highlights: float, shadows: float, top: float) -> np.ndarray:
    """Stops to add to areas of these brightnesses, for sliders from -1 to 1.
    `top` is the brightest light the frame can hold."""
    gain = np.zeros_like(areas)
    if highlights < 0:
        span, room = top + _PULL - _KNEE, _TOP - _KNEE

        def shoulder(x: np.ndarray) -> np.ndarray:
            return _KNEE + room * _bend(np.maximum(x - _KNEE, 0.0) / span, span / room)
        # Under the top it lets go of the tones it pulled down, along a line from
        # where they are to where the brightest light belongs.
        last = top - _TAPER
        slope = (_TOP - float(shoulder(np.float64(last)))) / _TAPER
        line = _TOP + slope * np.minimum(areas - top, 0.0) + 0.25 * np.maximum(areas - top, 0.0)
        pulled = shoulder(areas) + (line - shoulder(areas)) * _smooth((areas - last) / _TAPER)
        gain += -highlights * np.where(areas > _KNEE, pulled - areas, 0.0)
    elif highlights > 0:
        x = np.clip((areas - _KNEE) / -_KNEE, 0.0, 1.0)
        gain += highlights * 2.4 * x ** 1.5 * (1.0 - x)
    if shadows:
        gain += shadows * _LIFT * _smooth((areas - _LIFT_FROM) / (_LIFT_FULL - _LIFT_FROM))
    return gain


# ----- white ----------------------------------------------------------------

_BEND_FROM = 0.5       # Whites bends the picture above this level, Blacks below it
_WHITES_IN, _WHITES_OUT = 0.136, 0.30   # how far the white point moves at +100 and -100
_BLACKS_IN, _BLACKS_OUT = 0.136, 0.15   # and the black point at -100 and +100


def _whites(v: np.ndarray, whites: float) -> np.ndarray:
    """Encoded values, past white too, with the white point moved: in, so that
    lighter tones reach white, or out, so that light past white is in range."""
    if not whites:
        return v
    white = 1.0 - (_WHITES_IN if whites > 0 else _WHITES_OUT) * whites
    span, k = white - _BEND_FROM, _BEND_FROM
    return np.where(v > k, k + (1.0 - k) * _bend(np.maximum(v - k, 0.0) / span, span / (1.0 - k)), v)


def _white_light(whites: float) -> float:
    """The light that Whites makes white."""
    white = 1.0 - (_WHITES_IN if whites > 0 else _WHITES_OUT) * whites
    return float(srgb.to_linear(np.float32(white)))


def white_curve(v: np.ndarray, exposure: float, whites: float) -> np.ndarray:
    """Encoded values from 0 to 1 after Exposure and Whites, cut off at white:
    what those two do to a grey pixel."""
    light = srgb.to_linear(v) * np.float32(2.0 ** exposure)
    return np.minimum(_whites(srgb.from_linear(light), whites), 1.0)


def shape(v: np.ndarray, contrast: float, blacks: float) -> np.ndarray:
    """Contrast and Blacks on encoded values from 0 to 1."""
    if contrast:
        c = contrast if contrast > 0 else 0.7 * contrast
        d = v - 0.5
        v = 0.5 + d * (1.0 + c) / (1.0 + 2.0 * c * np.abs(d))
    if blacks:
        black = (_BLACKS_OUT if blacks > 0 else _BLACKS_IN) * -blacks
        k = _BEND_FROM
        v = np.where(v < k, k - k * _bend(np.maximum(k - v, 0.0) / (k - black), (k - black) / k), v)
    return np.clip(v, 0.0, 1.0)


# A camera cuts each colour off where its own sensor stops, before those colours
# are made into sRGB, and the matrix that does that spreads them apart: cut off in
# sRGB instead, a white slide on a screen comes out cyan. So light past white goes
# back to something like the sensor's colours, is cut there, and returns. One
# matrix does for every camera: the mean of 13 bodies' own from seven makers. On
# real photos its result was 6 levels from the camera's own way, where cutting in
# sRGB was 16.
_FROM_CAMERA = np.array([[1.561, -0.419, -0.142],
                         [-0.171, 1.546, -0.375],
                         [0.018, -0.468, 1.450]], dtype=np.float64)
_TO_CAMERA = np.linalg.inv(_FROM_CAMERA)


def cut(light: np.ndarray) -> np.ndarray:
    """Light with something past white (..., 3), brought to white at most."""
    cam = np.minimum(light @ _TO_CAMERA.T.astype(np.float32), 1.0)
    return np.clip(cam @ _FROM_CAMERA.T.astype(np.float32), 0.0, 1.0)


def _past_white(frame: np.ndarray, last: tuple[float, ...] = (srgb.WHITE,) * 3) -> np.ndarray:
    """The flat indices of the pixels with any channel over its `last`."""
    return np.flatnonzero(cv2.inRange(frame, (0, 0, 0), last) == 0)


def _at(img: np.ndarray, where: np.ndarray) -> np.ndarray:
    """The pixels at those indices, as a column (n, 1, 3) that OpenCV takes."""
    return np.take(img.reshape(-1, 3), where, axis=0)[:, None]


def _put(img: np.ndarray, where: np.ndarray, pixels: np.ndarray) -> None:
    img.reshape(-1, 3)[where] = pixels.reshape(-1, 3)


def _times_brighter(past: np.ndarray, left: np.ndarray, where: np.ndarray,
                    shape: tuple[int, ...]) -> np.ndarray:
    """How many times brighter each pixel's light was than what `cut` left of it."""
    over = np.ones(shape, np.float32)
    _put(over, where, past / np.maximum(left, 1e-3))
    return over


def split(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """A frame cut off at white, and what `join` puts back: how many times brighter
    than that each pixel was, or None when none was."""
    if not srgb.is_codes(frame.dtype):
        return frame, None
    where = _past_white(frame)
    if not len(where):
        return frame, None
    past = srgb.look_up(_at(frame, where), srgb.light_of(srgb.values(frame.dtype))[:, None])
    left = cut(past)
    out = frame.copy(order="C")
    _put(out, where, np.rint(srgb.from_linear(left) * srgb.WHITE).astype(np.uint16))
    return out, _times_brighter(past, left, where, frame.shape)


def join(img: np.ndarray, over: np.ndarray | None) -> np.ndarray:
    """Float RGB from 0 to 1 as codes, with the light `over` says it had."""
    out = srgb.from_float(img, np.uint16)
    if over is None:
        return out
    where = _past_white(over, (1.0, 1.0, 1.0))
    light = srgb.to_linear(_at(np.ascontiguousarray(img), where)) * _at(np.ascontiguousarray(over), where)
    _put(out, where, np.rint(np.where(light > 1.0, srgb.over_codes(light),
                                      srgb.from_linear(light) * srgb.WHITE)).astype(np.uint16))
    return out


def to_levels(frame: np.ndarray) -> np.ndarray:
    """A frame as 8-bit levels, cut off at white the way the app shows it."""
    return srgb.to_u8(split(frame)[0])


# ----- the whole stage ------------------------------------------------------

_STEP = 1024           # entries a stop in the table of area gains


def _light_table(dtype: Any, gains: tuple[float, float, float] | None, exposure: float) -> np.ndarray:
    """The light of every number a frame of this kind can hold, a column a
    channel, after white balance and Exposure. White balance multiplies the
    encoded value, as it did in every version; past white it does the same on the
    sRGB curve carried on."""
    light = srgb.light_of(srgb.values(dtype))
    encoded = srgb.from_linear(light)
    cols = [light if gains is None else srgb.to_linear(encoded * np.float32(g)) for g in gains or (1.0,) * 3]
    return np.stack(cols, axis=-1) * np.float32(2.0 ** exposure)


def _fine(light: np.ndarray, top: float) -> np.ndarray:
    """Light from 0 to `top` as a 16-bit index, finer in the dark."""
    return cv2.multiply(cv2.sqrt(light), (65535.0 / math.sqrt(top),) * 4, dtype=cv2.CV_16U)


def _fine_light(top: float) -> np.ndarray:
    return (np.arange(65536, dtype=np.float32) / 65535.0) ** 2 * np.float32(top)


@lru_cache(maxsize=1)
def _fine_values() -> np.ndarray:
    """What `_fine`'s indices are as encoded values up to white, a column a channel."""
    return np.repeat(srgb.from_linear(_fine_light(1.0))[:, None], 3, axis=1)


def apply(frame: np.ndarray, gains: tuple[float, float, float] | None, exposure: float,
          highlights: float, shadows: float, whites: float, finish: Callable[[np.ndarray], np.ndarray],
          frame_long: float, origin: tuple[float, float], headroom: bool,
          keep_over: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
    """The tone stage over a frame: float RGB from 0 to 1, and, when `keep_over`
    and there is any, what `join` needs to put back the light that was cut off at
    white, for a mask that brings it into range.

    `highlights`, `shadows` and `whites` run from -1 to 1. `finish` is every
    curve after white is settled, on encoded values with a column a channel.
    `headroom` says that the photo is one that has light past white, a RAW,
    whether or not this part of it does."""
    light = _light_table(frame.dtype, gains, exposure)
    white = _white_light(whites)
    if highlights or shadows:
        img = srgb.look_up(frame, light)
        r, g, b = cv2.split(img)
        most = cv2.max(cv2.max(r, g), b)
        stops = cv2.log(cv2.max(most, 2.0 ** _FLOOR)) * np.float32(1.0 / math.log(2.0))
        areas = _areas(stops, frame_long, origin)
        steps = np.arange(65536, dtype=np.float32) / _STEP + np.float32(_FLOOR)
        top = (_HEADROOM if headroom else 0.0) + max(exposure, 0.0)
        table = np.exp2(area_gain(steps, highlights, shadows, top)).astype(np.float32)
        gain = cv2.LUT(cv2.multiply(areas - np.float32(_FLOOR), float(_STEP), dtype=cv2.CV_16U), table[:, None])
        img = cv2.multiply(img, cv2.merge([gain] * 3))
        ends = finish(_fine_values() if not whites else np.repeat(
            _whites(srgb.from_linear(_fine_light(white)), whites)[:, None], 3, axis=1)).astype(np.float32)
        out = cv2.LUT(_fine(img, white), ends[:, None])
        where = _past_white(img, (white,) * 3)
        past = _at(img, where)
    else:
        out = srgb.look_up(frame, finish(np.minimum(_whites(srgb.from_linear(light), whites), 1.0)
                                         ).astype(np.float32))
        # The last number of each channel that is still no more than white.
        where = _past_white(frame, tuple(
            int(np.searchsorted(light[:, c], white * (1.0 + 1e-5), side="right")) - 1 for c in range(3)))
        past = srgb.look_up(_at(frame, where), light) if len(where) else None
    if not len(where):
        return out, None
    if whites:
        past = srgb.to_linear(_whites(srgb.from_linear(past), whites))
    left = cut(past)
    ends = finish(_fine_values()).astype(np.float32)
    _put(out, where, cv2.LUT(_fine(left, 1.0), ends[:, None]))
    return out, _times_brighter(past, left, where, out.shape) if keep_over else None
