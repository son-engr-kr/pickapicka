"""Matching a series to one finished photo: each photo's exposure and white
balance, set from its own light so that it comes out like the finished one.

An edit copied across a series as it stands suits only the frames that were
exposed and balanced as the finished one was. Between two frames a few seconds
apart the light on a face can differ by a stop, as people turn and clouds move,
and a camera on auto white balance settles somewhere else. The look itself, its
curve and colours, is the same for all of them; what differs is the light that
goes into it, and that is all this sets.

Exposure
--------
How much darker the photo is than the finished one, in stops, is read in two
places: on the face of a person who is in both, or towards the middle of the
frame where nobody is; and in the bright parts of the frame. The photo's
exposure is the finished one's moved by half of their mean.

Half, because a series is not meant to come out at one brightness. A frame that
faces the sun and one that faces away are both right a little apart, and setting
the whole difference overshoots about as far as copying the exposure falls
short. Against exposures set by hand across several shoots, in stops off on
average for pairs of photos within ten minutes that were each set by themselves:

    the finished photo's exposure, copied               0.59
    and the camera's shutter, aperture and ISO          1.05
    and all of the difference in light                  0.66
    and half of it, as here                             0.49

The camera's settings are no use here because the camera already used them to
make up for the light; what it left is what is in the picture.

White balance
-------------
Only what the camera changed between the two frames is taken back, never what is
in the picture: a face at sunset is warm, and so is a warm room. The two RAWs say
what white the camera took for each, so what this photo would be if developed at
the finished one's white balance is known (`_developed`), and the question is only
how much of the way to go. All of it when the light was the same and the camera
wandered; none of it when the light changed and the camera followed. The picture
says which: the step at which a person's skin, or with nobody in both the frame as
a whole, is nearest in colour to the finished photo's. Within a minute, on the same
camera, the light is taken to be the same.

Temp and Tint then stand in for that development, as the pair that comes nearest to
it on the colours in the photo. Against libraw developing the same RAW at the other
white balance, in a* and b* over the frame: a change of a quarter of a stop between
red and blue leaves 0.6 of the 2.4 it was off, one of a stop 1.1 of 6.0. Past what
the sliders reach (1.7 stops) more is left.

A JPEG does not say what its camera did, so its white balance is copied.

Skin is only ever compared between photos of one person. Two people's skin is
not meant to look alike, and a rule that drew every face to one tone would
lighten or darken someone.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import cv2
import numpy as np

from . import editing
from . import srgb as srgb_mod
from .raw import WhiteBalance

EDGE = 1280                        # long edge of the copy a photo's light is read from

_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
_LINEAR = srgb_mod.to_linear(np.arange(256, dtype=np.float32) / 255.0)
_DARK = 1e-3                       # light added to every reading, so black has a logarithm

_SHARE = 0.5                       # how much of a difference in light is made up
_LEAVE = 0.1                       # stops: a smaller change than this is left, so a burst stays even
_SAME_LIGHT_S = 60.0               # two frames of one camera this close are in the same light

# A face is read between its eyes and its mouth, inside its cheeks: the share of
# its box from the left, right, top and bottom.
_FACE = (0.28, 0.72, 0.35, 0.75)
_FACE_MIN = 6                      # pixels across, below which there is nothing to read
_FACE_TONES = (30, 90)             # percentiles: above the shadows and beard, below the shine
_BLOWN = 251                       # a level that says no more than that there was more light
_FACE_BLOWN = 0.3                  # share of a face at it, past which the face says nothing
_FACE_DARK = 2e-3                  # and light in any channel, below which there is no colour in it

_SMALL = 32                        # long edge of the copy whose colours Temp and Tint are fitted to
_STEPS = np.linspace(0.0, 1.0, 21)     # how much of a change of white balance is tried
_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750],
                 [0.0193339, 0.1191920, 0.9503041]])

@dataclass(frozen=True)
class Face:
    """One face's skin."""
    index: int                     # in the photo's own list of faces
    size: float                    # of the frame
    skin: np.ndarray               # linear RGB


@dataclass(frozen=True)
class Light:
    """What a photo shows of the light it was taken in, read from its plain
    decode: nothing here depends on its edit."""
    middle: float                  # stops: the mean towards the middle of the frame
    bright: float                  # stops: the level a tenth of the frame is above
    top: float                     # and the level 2% of it is above
    colour: np.ndarray             # the frame's mean colour, linear RGB
    colours: np.ndarray            # and its colours, those of a tiny copy, less any blown out
    faces: tuple[Face, ...]
    when: datetime | None = None
    camera: str = ""
    white: WhiteBalance | None = None


def measure(rgb: np.ndarray, boxes: Iterable[tuple[float, float, float, float]],
            when: datetime | None = None, camera: str = "",
            white: WhiteBalance | None = None) -> Light:
    """A photo's light, from a small copy of it as uint8 RGB. `boxes` are its
    faces as x, y, width and height, in fractions of the frame."""
    assert rgb.dtype == np.uint8 and rgb.ndim == 3, f"expected 8-bit RGB, got {rgb.dtype} {rgb.shape}"
    lin = _LINEAR[rgb[::2, ::2]]
    y = np.log2(lin @ _LUMA + _DARK)
    h, w = y.shape
    across, down = ((np.arange(n) / n - 0.5) / 0.25 for n in (w, h))
    towards = np.exp(-0.5 * down ** 2)[:, None] * np.exp(-0.5 * across ** 2)
    bright, top = np.percentile(y, [90, 98])
    return Light(middle=float((y * towards).sum() / towards.sum()), bright=float(bright), top=float(top),
                 colour=np.exp(np.log(lin.reshape(-1, 3) + _DARK).mean(axis=0, dtype=np.float64)),
                 colours=_colours(rgb),
                 faces=tuple(f for i, box in enumerate(boxes) if (f := _face(rgb, i, box)) is not None),
                 when=when, camera=camera, white=white)


def _colours(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    s = _SMALL / max(h, w)
    small = cv2.resize(rgb, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA).reshape(-1, 3)
    held = small[small.max(axis=1) < _BLOWN]
    return _LINEAR[held if len(held) else small].astype(np.float64)


def _face(rgb: np.ndarray, index: int, box: tuple[float, float, float, float]) -> Face | None:
    """The skin of the face in `box`; None when it is too small, blown or dark."""
    h, w = rgb.shape[:2]
    x, y, bw, bh = box
    x0, x1 = (max(0, round((x + s * bw) * w)) for s in _FACE[:2])
    y0, y1 = (max(0, round((y + s * bh) * h)) for s in _FACE[2:])
    patch = _LINEAR[rgb[y0:y1, x0:x1]]
    if min(patch.shape[:2]) < _FACE_MIN:
        return None
    px = patch.reshape(-1, 3)
    light = px @ _LUMA
    lo, hi = np.percentile(light, _FACE_TONES)
    px = px[(light >= lo) & (light <= hi)]
    skin = np.median(px, axis=0).astype(np.float64)
    if (px.max(axis=1) >= _LINEAR[_BLOWN]).mean() > _FACE_BLOWN or skin.min() < _FACE_DARK:
        return None
    return Face(index, bw * bh, skin)


def _in_both(finished: Light, photo: Light, same: Iterable[tuple[int, int]]) -> tuple[Face, Face] | None:
    """The person to read in two photos, of those in both: whoever's face is
    largest where it is smaller."""
    a, b = ({f.index: f for f in light.faces} for light in (finished, photo))
    pairs = [(a[i], b[j]) for i, j in same if i in a and j in b]
    return max(pairs, key=lambda p: min(p[0].size, p[1].size), default=None)


def _chroma(rgb: np.ndarray) -> np.ndarray:
    """The a* and b* of a linear colour brought to middle grey's lightness: what is
    left of it to compare when how bright it is does not count."""
    x, y, z = np.cbrt(_XYZ @ rgb / (_XYZ @ np.ones(3)) * 0.18 / (_XYZ[1] @ rgb))
    return np.array([500.0 * (x - y), 200.0 * (y - z)])


def _to_one_balance(finished: WhiteBalance, photo: WhiteBalance) -> np.ndarray:
    """The gains on the camera's channels, over green's, that take `photo` from its own
    white balance to the one `finished` was given.

    A white balance is the light the camera took for white. Through each camera's
    own matrix that light can be handed from one to another; for two photos of one
    camera the matrices cancel and leave the gains."""
    light = finished.matrix @ (finished.daylight / finished.gains)
    seen = np.linalg.solve(photo.matrix, light)
    assert (seen > 0).all(), f"a white balance no light gives: {finished.gains}"
    gains = photo.daylight / seen / photo.gains
    return gains / gains[1]


def _developed(colours: np.ndarray, white: WhiteBalance, gains: np.ndarray) -> np.ndarray:
    """Linear colours of a photo as they would be with `gains` on the camera's channels
    on top of its own white balance."""
    m = white.matrix @ np.diag(gains) @ np.linalg.inv(white.matrix)
    return np.maximum(colours @ m.T, _DARK)


def _wandered(gains: np.ndarray, finished: Light, photo: Light, pair: tuple[Face, Face] | None) -> float:
    """How much of `gains`, the camera's own change, there is to undo: 0 to 1."""
    if pair is None and finished.when is not None and photo.when is not None \
            and finished.camera == photo.camera \
            and abs((finished.when - photo.when).total_seconds()) < _SAME_LIGHT_S:
        return 1.0
    a, b = (finished.colour, photo.colour) if pair is None else (pair[0].skin, pair[1].skin)
    apart = [np.linalg.norm(_chroma(a) - _chroma(_developed(b, photo.white, gains ** s))) for s in _STEPS]
    return float(_STEPS[int(np.argmin(apart))])


def _balance(edit: dict[str, Any], colours: np.ndarray, wanted: np.ndarray) -> dict[str, float]:
    """The Temp and Tint that bring a photo's `colours` nearest to what `edit`'s make of
    `wanted`, the same colours as they should have been developed. As near as the
    sliders reach; how bright they leave it is for the exposure to make up."""
    was, want = (srgb_mod.from_linear(c).astype(np.float64) for c in (colours, wanted))
    r, g, b = (was * want).sum(axis=0) / (was ** 2).sum(axis=0) * np.array(editing.wb_gains(edit))
    kt = float(np.clip(4.0 * (r - b) / (r + b), -1.0, 1.0))
    level = np.sqrt((1.0 + 0.25 * kt) * (1.0 - 0.25 * kt))
    ki = float(np.clip(5.0 * (1.0 - level * g / np.sqrt(r * b)), -1.0, 1.0))
    return {"temp": round(kt * 100.0), "tint": round(ki * 100.0)}


def _brighter(colour: np.ndarray, edit: dict[str, Any]) -> float:
    """What an edit's white balance does to the brightness of `colour`, in stops."""
    lit = srgb_mod.to_linear(srgb_mod.from_linear(colour) * np.array(editing.wb_gains(edit), np.float32))
    return float(np.log2((lit @ _LUMA) / (colour @ _LUMA)))


def fit(edit: dict[str, Any] | None, finished: Light, photo: Light,
        same: Iterable[tuple[int, int]] = ()) -> dict[str, float]:
    """The exposure as `stops`, and the `temp` and `tint`, that `edit`, made on
    `finished`, takes on `photo`. `same` pairs the faces of people who are in both,
    as indexes into each photo's list.

    The photo is not raised above the exposure it would have been given by copying
    so far that its brightest parts blow out, unless they are in the finished one."""
    e = editing.normalize(edit)
    pair = _in_both(finished, photo, same)

    balance = {"temp": e["temp"], "tint": e["tint"]}
    if finished.white is not None and photo.white is not None:
        gains = _to_one_balance(finished.white, photo.white)
        undone = _wandered(gains, finished, photo, pair)
        if undone:
            balance = _balance(e, photo.colours, _developed(photo.colours, photo.white, gains ** undone))

    # Light as it goes into the rest of the edit, so after the white balance.
    shift = _brighter(finished.colour, e) - _brighter(photo.colour, balance)
    where = finished.middle - photo.middle if pair is None else \
        float(np.log2((pair[0].skin @ _LUMA) / (pair[1].skin @ _LUMA)))
    move = _SHARE * (0.5 * (where + finished.bright - photo.bright) + shift)
    move = float(np.sign(move)) * max(abs(move) - _LEAVE, 0.0)

    own = editing.exposure_stops(e)
    room = max(0.0, finished.top + own, photo.top + own) - photo.top
    return {**balance, "stops": round(min(own + move, max(room, own)), 2)}


def with_fit(edit: dict[str, Any] | None, fitted: dict[str, float]) -> dict[str, Any]:
    """An edit, normalized, at the exposure and white balance `fit` gives."""
    return editing.with_exposure({**editing.normalize(edit), "temp": fitted["temp"], "tint": fitted["tint"]},
                                 fitted["stops"])
