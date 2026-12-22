"""The sRGB transfer curve (IEC 61966-2-1), shared by the grade and the film,
and the two kinds of frame the app keeps a photo in."""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


def to_linear(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return np.where(v <= 0.04045, v / 12.92,
                    ((np.maximum(v, 0.0) + 0.055) / 1.055) ** 2.4).astype(np.float32)


def from_linear(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return np.where(v <= 0.0031308, v * 12.92,
                    1.055 * np.maximum(v, 0.0) ** (1.0 / 2.4) - 0.055).astype(np.float32)


# ----- frames ---------------------------------------------------------------
#
# A photo is held as sRGB in one of two kinds of array:
#
#   uint8    levels, 0 to 255. What a JPEG is, and what every render gives.
#   uint16   codes, a quarter of a level each: 1020 is white, and codes go on
#            above it. What a RAW holds and 8 bits do not.
#
# Quarter levels, because a denoised frame has no noise left to hide the steps
# of whole ones. Three stops lifted out of the shadows of one left 13 levels
# where the data had 30, and showed them as bands; quarters gave all 30, and a
# sixty-fourth gave no more.
#
# Above white, because the sensor goes on for up to another stop and a half: red
# and blue, before the camera's white balance multiplies them past the level the
# frame calls white. A code there says how many stops past it the light is. The
# step is the sRGB curve's own slope at white, so the two halves meet without a
# corner and a code can be resized, blurred or healed like any other number.
#
# As floats both have white at 1 (`to_float`), and a stage that only knows levels
# is given `to_u8`.

STEPS = 4                                        # codes in one 8-bit level
WHITE = 255 * STEPS
STOP = WHITE * 1.055 / 2.4 * math.log(2.0)       # codes in a stop above white: 311
CODE_MAX = 4095                                  # 9.9 stops over white


def is_codes(dtype: Any) -> bool:
    assert dtype in (np.uint8, np.uint16), f"a frame is uint8 levels or uint16 codes, not {dtype}"
    return dtype == np.uint16


def values(dtype: Any) -> np.ndarray:
    """What each number a frame of this kind can hold is worth, white being 1."""
    if is_codes(dtype):
        return np.arange(CODE_MAX + 1, dtype=np.float32) / WHITE
    return np.linspace(0.0, 1.0, 256, dtype=np.float32)


def look_up(frame: np.ndarray, table: np.ndarray) -> np.ndarray:
    """`table`, one row for each of `values`, read at every pixel of `frame`: a
    column for all three channels, or one each."""
    if is_codes(frame.dtype):
        # OpenCV takes a 16-bit table whole or not at all.
        table = np.concatenate([table, np.broadcast_to(table[-1:], (65536 - len(table), *table.shape[1:]))])
    return cv2.LUT(frame, table.reshape(len(table), 1, -1))


def over_codes(light: np.ndarray) -> np.ndarray:
    """The codes of light above white (1 or more), as float."""
    return np.minimum(WHITE + STOP * np.log2(np.maximum(light, 1.0)), CODE_MAX)


def light_of(v: np.ndarray) -> np.ndarray:
    """The linear light of a frame's values as floats, white being 1, above it as
    well as below."""
    v = np.asarray(v, dtype=np.float32)
    return np.where(v <= 1.0, to_linear(v), np.exp2((v - 1.0) * np.float32(WHITE / STOP)))


def to_float(frame: np.ndarray) -> np.ndarray:
    return frame.astype(np.float32) / np.float32(WHITE if is_codes(frame.dtype) else 255)


def from_float(img: np.ndarray, dtype: Any) -> np.ndarray:
    """Floats back to a frame of the kind they came from, rounded; what is under
    black is black, and in 8 bits what is over white is white."""
    if is_codes(dtype):
        return cv2.multiply(img, (float(WHITE),) * 4, dtype=cv2.CV_16U)
    return cv2.convertScaleAbs(cv2.max(img, 0.0), alpha=255.0)


def to_codes(frame: np.ndarray) -> np.ndarray:
    return frame if is_codes(frame.dtype) else frame.astype(np.uint16) * STEPS


def to_u8(frame: np.ndarray) -> np.ndarray:
    """A frame as levels: itself, or its codes rounded and cut off at white."""
    return cv2.convertScaleAbs(frame, alpha=1.0 / STEPS) if is_codes(frame.dtype) else frame


def mix(layers: list[tuple[np.ndarray, float]]) -> np.ndarray:
    """Frames of one photo laid over each other by weight; the weights add to 1.
    A single one is itself, whichever kind it is."""
    assert abs(sum(w for _, w in layers) - 1.0) < 1e-6, f"weights {[w for _, w in layers]} do not add to 1"
    if len(layers) == 1:
        return layers[0][0]
    (a, wa), (b, wb) = layers
    return cv2.addWeighted(to_codes(a), wa, to_codes(b), wb, 0.0)
