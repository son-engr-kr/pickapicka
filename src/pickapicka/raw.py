"""RAW decode helpers (rawpy / libraw).

Kept separate from `editing` so the pipeline stays import-light and testable
without rawpy installed. RAW files aren't browser- or PIL-readable, so every
place that needs pixels goes through here:
  - the editor's base and the export bake `decode_raw`;
  - the grid thumbnail, and scoring (blur/exposure/faces, all path +
    cv2.imread based), read a cached preview JPEG written once per RAW.

Both come out of the same libraw settings, which is the point. The cached
preview used to be the JPEG the camera embeds in the file — free to read, but
it is the *camera's* rendering: its picture style, its tone curve, its own
brightening. A grid built from it showed a photo nothing else in the app could
reproduce. Open the editor and the frame dropped by most of a stop, and an edit
graded against that base exported to something different again. A half-size
decode costs real time at scan, once, and buys "what you see is the JPEG you
get" everywhere after.

`decode_raw` output is already oriented by libraw — never `exif_transpose` it
(unlike the embedded JPEG, which does carry EXIF orientation, and which
`exifinfo` still reads for the metadata strings it holds).
"""
from __future__ import annotations

import hashlib
import os
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from . import fsutil
from . import srgb as srgb_mod
from . import tones as tones_mod

RAW_EXTS = {
    ".cr2", ".cr3", ".crw", ".nef", ".nrw", ".arw", ".sr2", ".srf",
    ".raf", ".rw2", ".orf", ".pef", ".srw", ".dng", ".raw", ".3fr",
    ".erf", ".kdc", ".mos", ".mrw", ".x3f",
}


def is_raw(path: Path) -> bool:
    return path.suffix.lower() in RAW_EXTS and not path.name.startswith("._")


def fit_within(arr: np.ndarray, max_edge: int) -> np.ndarray:
    """Downscale so the long edge is <= max_edge (no-op if already smaller)."""
    h, w = arr.shape[:2]
    if max(h, w) <= max_edge:
        return arr
    s = max_edge / max(h, w)
    return cv2.resize(arr, (max(1, round(w * s)), max(1, round(h * s))),
                      interpolation=cv2.INTER_AREA)


def decode_raw(path: Path, half_size: bool = False) -> np.ndarray:
    """Full (or half) oriented RGB uint8 from a RAW file: camera white balance,
    8-bit sRGB, no auto-brightness (deterministic base so preview == export).

    sRGB in its transfer curve as well as its primaries: libraw's gamma at
    (2.4, 12.92), which dcraw's curve solves to the sRGB formula to within
    0.002 of an 8-bit level. rawpy's default (2.222, 4.5) is BT.709's video
    curve, and the page shows these JPEGs as sRGB, so every RAW came out dark
    in the midtones: mid grey at 0.41 where sRGB puts it at 0.46. The editor's
    exposure works in sRGB's linear light, so its stops are now exact on a RAW.

    Fujifilm's X-Trans sensors (a 6x6 colour pattern) are demosaiced with
    Markesteijn's 1-pass method rather than libraw's default 3-pass: 0.5 s
    against 10.7 s on an X100V file and 2.0 s against 17.7 s on an X-T5,
    with no difference to see at 100% (mean 1-1.6 levels, at fine edges).
    darktable uses 1-pass by default for X-Trans too. libraw has no name for
    it: any quality below AHD selects it on an X-Trans sensor, and LINEAR is
    the one asked for here. Bayer sensors keep the default.
    """
    import rawpy
    stops, curve = dng_rendering(path) if path.suffix.lower() == ".dng" else (0.0, None)
    linear = bool(stops) or curve is not None
    with rawpy.imread(str(path)) as r:
        rgb = r.postprocess(
            output_color=rawpy.ColorSpace.sRGB, **_postprocess_options(r, half_size),
            **({"output_bps": 16, "gamma": (1, 1)} if linear
               else {"output_bps": 8, "gamma": SRGB_GAMMA}),
        )
    if linear:
        rgb = dng_tone_lut(stops, curve)[rgb]
    return np.ascontiguousarray(rgb)


def _postprocess_options(r: Any, half_size: bool) -> dict[str, Any]:
    """What every decode of a file asks of libraw, whatever colours it wants."""
    import rawpy
    xtrans = not half_size and r.raw_pattern is not None and r.raw_pattern.shape == (6, 6)
    return {"use_camera_wb": True, "no_auto_bright": True, "half_size": half_size,
            "demosaic_algorithm": rawpy.DemosaicAlgorithm.LINEAR if xtrans else None}


# ----- the rendering a DNG asks for -----------------------------------------
#
# A DNG carries two tags on how to render it that libraw reads past.
# BaselineExposure says how many stops to brighten the data by default: a DJI
# camera records 2 to 4 stops under and writes +2 to +4 here, a different value
# per shot, so libraw's rendering of those files came out 2 to 4 stops dark
# (median luma 0.01-0.08 where DJI's own rendering of the same frames is
# 0.28-0.46). ProfileToneCurve is the curve the camera's profile lays over the
# result, rolling off the highlights the brightening would otherwise clip.
#
# The order is Adobe's DNG SDK (dng_render.cpp): the exposure ramp, a linear
# gain clipped at white, then the profile's tone curve, both on linear values,
# then the output encoding. Here that encoding is libraw's own 8-bit sRGB curve,
# so a DNG and any other RAW come out of the same transfer function. Measured against
# the preview DJI embeds, on four files at +2 to +4: mean distance of the luma
# percentiles 0.334 before, 0.087 with the gain alone, 0.042 with the curve too.
# The SDK applies the curve hue-preservingly in ProPhoto; here it is per channel
# in the output space, which can differ a little in saturation.

_TIFF_BASELINE_EXPOSURE = 50730
_TIFF_BASELINE_EXPOSURE_OFFSET = 51109
_TIFF_PROFILE_TONE_CURVE = 50940
_TIFF_TYPES = {5: ("I", 8), 10: ("i", 8), 11: ("f", 4), 12: ("d", 8)}


def _tiff_ifd0(path: Path, wanted: set[int]) -> dict[int, tuple[float, ...]]:
    """The numeric values of the `wanted` tags in a TIFF file's first IFD,
    where a DNG keeps its camera profile. Rationals come back as floats."""
    with open(path, "rb") as f:
        head = f.read(8)
        assert head[:4] in (b"II*\x00", b"MM\x00*"), f"not a TIFF: {path}"
        bo = "<" if head[:2] == b"II" else ">"
        f.seek(struct.unpack_from(bo + "I", head, 4)[0])
        n = struct.unpack(bo + "H", f.read(2))[0]
        entries = f.read(12 * n)
        out: dict[int, tuple[float, ...]] = {}
        for i in range(n):
            tag, typ, count = struct.unpack_from(bo + "HHI", entries, 12 * i)
            if tag not in wanted:
                continue
            assert typ in _TIFF_TYPES, f"tag {tag} has TIFF type {typ}"
            code, size = _TIFF_TYPES[typ]
            nbytes = size * count
            if nbytes <= 4:
                raw = entries[12 * i + 8:12 * i + 8 + nbytes]
            else:
                f.seek(struct.unpack_from(bo + "I", entries, 12 * i + 8)[0])
                raw = f.read(nbytes)
            if typ in (5, 10):
                pairs = struct.unpack(f"{bo}{2 * count}{code}", raw)
                out[tag] = tuple(a / b for a, b in zip(pairs[::2], pairs[1::2]))
            else:
                out[tag] = struct.unpack(f"{bo}{count}{code}", raw)
        return out


def dng_rendering(path: Path) -> tuple[float, np.ndarray | None]:
    """BaselineExposure plus the profile's BaselineExposureOffset, in stops,
    and ProfileToneCurve as (input, output) rows; 0.0 and None when absent."""
    tags = _tiff_ifd0(path, {_TIFF_BASELINE_EXPOSURE, _TIFF_BASELINE_EXPOSURE_OFFSET,
                             _TIFF_PROFILE_TONE_CURVE})
    stops = (tags.get(_TIFF_BASELINE_EXPOSURE, (0.0,))[0]
             + tags.get(_TIFF_BASELINE_EXPOSURE_OFFSET, (0.0,))[0])
    curve = None
    if _TIFF_PROFILE_TONE_CURVE in tags:
        curve = np.asarray(tags[_TIFF_PROFILE_TONE_CURVE], dtype=np.float64).reshape(-1, 2)
        assert np.all(np.diff(curve[:, 0]) > 0), "ProfileToneCurve inputs must rise"
    return float(stops), curve


SRGB_GAMMA = (2.4, 12.92)


def libraw_gamma(linear: np.ndarray, pwr: float = 1 / SRGB_GAMMA[0],
                 ts: float = SRGB_GAMMA[1]) -> np.ndarray:
    """libraw's output curve for linear values in [0, 1]: dcraw's
    `gamma_curve`, forward, at the gamma `decode_raw` asks for. A power law
    with a linear toe, the two joined where value and slope agree."""
    lo, hi = 0.0, 1.0
    for _ in range(48):
        g2 = (lo + hi) / 2
        if (pow(g2 / ts, -pwr) - 1) / pwr - 1 / g2 > -1:
            hi = g2
        else:
            lo = g2
    g3, g4 = g2 / ts, g2 * (1 / pwr - 1)
    x = np.clip(linear, 0.0, 1.0)
    return np.where(x < g3, x * ts, np.power(x, pwr) * (1 + g4) - g4)


def dng_tone_lut(stops: float, curve: np.ndarray | None) -> np.ndarray:
    """16-bit linear libraw output to 8-bit: the gain, the profile curve and
    libraw's own encoding, as one 65536-entry table. Scaled and truncated as
    libraw does it (a 16-bit curve over 0x10000, shifted down by 8), so with no
    gain and no curve this is exactly libraw's 8-bit output."""
    x = np.minimum(np.arange(65536, dtype=np.float64) / 65536.0 * 2.0 ** stops, 1.0)
    if curve is not None:
        x = np.interp(x, curve[:, 0], curve[:, 1])
    curve16 = np.minimum(np.floor(libraw_gamma(x) * 65536.0), 65535).astype(np.uint32)
    return (curve16 >> 8).astype(np.uint8)


# ----- everything the sensor holds ------------------------------------------
#
# `decode_raw` is 8 bits, cut off at white. The file holds more on both counts.
# White balance multiplies red and blue by 1.4 to 2.7, so a frame cut off where
# green saturates throws away what those two still hold: of 249 picked Sony files
# 40 had more than 1% of the frame at white, and in nine tenths of that area the
# sensor still held one channel or more. And 14 bits of shadow do not fit in the
# bottom ten levels of an 8-bit frame. `decode_extended` keeps both, as the codes
# `srgb` describes, for the renders that can use them.
#
# It is libraw's own decode up to the colours: the same demosaic and white
# balance, in the camera's RGB and in its "unclipped" highlight mode, which
# leaves every channel to run to where it saturates and scales the frame so that
# the largest of the white balance's multipliers is 1 rather than the smallest.
# That scale is known exactly. What is left, a matrix and the tone curve, is done
# here. Checked against libraw's own sRGB output on 11 cameras of 7 makers, on
# pixels nothing clips: within 0.01% at the median and 0.25% at the 99th
# percentile.
#
# The one thing done before it is to put the saturated photosites right, in the
# mosaic (`rebuild_highlights`). Done to the picture afterwards it was as close
# inside a blown area, but the demosaic had already mixed the cut-off numbers
# into their neighbours: on photos cut off on purpose, where the truth is known,
# the 3 px round a blown area came out 0.047 stops green or magenta, against
# 0.021 this way and 0.027 with nothing done at all.

_XYZ_FROM_SRGB = np.array([[0.4124564, 0.3575761, 0.1804375],      # libraw's xyz_rgb
                           [0.2126729, 0.7151522, 0.0721750],
                           [0.0193339, 0.1191920, 0.9503041]])


@dataclass(frozen=True)
class CameraColour:
    """What takes a sensor's own numbers to the app's linear sRGB."""
    black: np.ndarray    # the sensor's black, per colour index of the mosaic (R, G, B, second G)
    full: float          # the number above black where a photosite saturates
    white: float         # and the one that the frame calls white
    gains: np.ndarray    # white balance over its smallest channel
    matrix: np.ndarray   # balanced camera RGB to linear sRGB, 3 x 3


def has_mosaic(r: Any) -> bool:
    """Whether an open RAW holds the sensor's colour mosaic. The small sizes some
    cameras record (sRAW, Sony's lossless M and S) and a linear DNG do not:
    their colours are already made and their white balance already in them."""
    return r.raw_pattern is not None and r.num_colors == 3


def mosaic_pattern(r: Any) -> np.ndarray:
    """Which colour each photosite of an open RAW's visible frame sees (0 red, 1 and
    3 green, 2 blue), as the smallest square that repeats.

    Not rawpy's `raw_pattern`, which counts from the corner of everything the sensor
    recorded: where more than six rows or columns of that are left out, as in the crop
    mode of a Fujifilm, it reads outside libraw's table and gives numbers that are no
    colours."""
    n = r.raw_pattern.shape[0]
    top, left = r.sizes.top_margin, r.sizes.left_margin
    return np.array([[r.raw_color(top + y, left + x) for x in range(n)] for y in range(n)], np.uint8)


def camera_colour(r: Any, path: Path) -> CameraColour:
    """The white balance and matrix libraw renders an open RAW with. A DNG's own
    matrix is used when it carries one, and libraw's table for the camera
    otherwise: libraw reads a matrix in any other format too, and does not use
    it (`identify`, use_camera_matrix at its default).

    White is libraw's as well. A photo whose brightest reading is over three
    quarters of the sensor's range but short of its top is stretched so that
    reading is white (`adjust_maximum`, at the threshold rawpy leaves it at)."""
    assert has_mosaic(r), f"no sensor mosaic to read colour from: {path}"
    wb = np.asarray(r.camera_whitebalance[:3], dtype=np.float64)
    assert (wb > 0).all(), f"no camera white balance in {path}: {wb}"
    gains = wb / wb.min()
    black = np.asarray(r.black_level_per_channel, dtype=np.float32)
    full = float(r.white_level) - float(black.min())
    pattern = mosaic_pattern(r)
    top = max(float(r.raw_image_visible[y::len(pattern), x::len(pattern)].max()) - float(black[c])
              for (y, x), c in np.ndenumerate(pattern))
    white = top if 0.75 * full < top < full else full
    matrix = _matrix_of(r, path)
    assert matrix is not None, f"libraw has no colour matrix for {path}"
    return CameraColour(black=black, full=full, white=white, gains=gains, matrix=matrix)


def _matrix_of(r: Any, path: Path) -> np.ndarray | None:
    """The matrix libraw renders an open RAW with (see `camera_colour`), None when it
    has none for the camera."""
    own = np.asarray(r.color_matrix, dtype=np.float64)[:, :3]
    if path.suffix.lower() == ".dng" and own[0, 0] > 0.125:
        return own
    cam_from_srgb = np.asarray(r.rgb_xyz_matrix, dtype=np.float64)[:3] @ _XYZ_FROM_SRGB
    if not np.abs(cam_from_srgb).sum() > 0:
        return None
    return np.linalg.inv(cam_from_srgb / cam_from_srgb.sum(axis=1, keepdims=True))


@dataclass(frozen=True)
class WhiteBalance:
    """What a camera took for white when it took a photo, and what its colours are."""
    gains: np.ndarray      # each channel's over green's, in the camera's own RGB
    daylight: np.ndarray   # those that make daylight white, by the matrix
    matrix: np.ndarray     # camera RGB balanced for daylight to linear sRGB, 3 x 3


def white_balance(path: Path) -> WhiteBalance | None:
    """The white balance a RAW was taken at, read without decoding it. None when the
    file does not say, or libraw does not know the camera's colours."""
    import rawpy
    with rawpy.imread(str(path)) as r:
        gains, daylight = (np.asarray(w[:3], dtype=np.float64)
                           for w in (r.camera_whitebalance, r.daylight_whitebalance))
        matrix = _matrix_of(r, path)
    if matrix is None or not (gains > 0).all() or not (daylight > 0).all():
        return None
    return WhiteBalance(gains / gains[1], daylight / daylight[1], matrix)


_SAT_FROM, _SAT_FULL = 0.94, 0.99     # of saturation: where a photosite starts to be doubted
_RIM_FROM, _RIM_FULL = 0.30, 0.80     # of saturation: how bright one is that speaks for the light beside it
_RIM_LEAST = 0.03                     # what the wider surroundings weigh against a cell full of such
_CELL = 8                             # photosites to a side of a cell of the map of those
_BLOCK, _MARGIN = 480, 12             # both whole periods of a 2 x 2 and of a 6 x 6 mosaic, and _BLOCK of cells


def _ramp(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


class _Piece:
    """A piece of mosaic, `light` as shares of saturation and `colours` which of
    R, G and B each photosite sees, and what is worked out from both."""

    def __init__(self, light: np.ndarray, colours: np.ndarray, gains: np.ndarray) -> None:
        self.gains = gains.astype(np.float32)
        self.gain = self.gains[colours]
        self.given = light * self.gain
        self.doubt = _ramp((light - _SAT_FROM) / (_SAT_FULL - _SAT_FROM))
        self.masks = [(colours == c).astype(np.float32) for c in range(3)]
        # A ninth where there is any; the piece's outermost photosites, all margin,
        # may have none of a colour of a 6 x 6 mosaic beside them.
        self.shares = [cv2.max(cv2.blur(m, (3, 3)), 0.1) for m in self.masks]

    def mean(self, v: np.ndarray, c: int) -> np.ndarray:
        """The mean of colour `c` in the 3 x 3 round every photosite."""
        return cv2.blur(v * self.masks[c], (3, 3)) / self.shares[c]

    def root(self, v: np.ndarray, c: int) -> np.ndarray:
        return cv2.pow(cv2.max(self.mean(v, c), 0.0), 1.0 / 3.0)


def _rims(piece: _Piece, inner: tuple[slice, slice]) -> tuple[np.ndarray, np.ndarray]:
    """What the light beside a saturated one says of its colour: how far each
    colour is from the mean of the other two, as a log, weighted, and the
    weights, by cells of the part of the piece that is `inner`. Bright photosites
    with nothing cut off round them count. Two away, not one: right at a hard edge
    the 3 x 3 means of the three colours are of slightly different places, and a
    grey patch came out with blue 0.06 stops over red.
    """
    means = [np.maximum(piece.mean(piece.given, c), 1e-4) for c in range(3)]
    doubt = np.maximum.reduce([piece.mean(piece.doubt, c) for c in range(3)])
    sure = cv2.dilate(doubt, np.ones((3, 3), np.uint8)) < 1e-3
    near = np.maximum.reduce([m / g for m, g in zip(means, piece.gains)])
    weight = _ramp((near - _RIM_FROM) / (_RIM_FULL - _RIM_FROM)) * sure
    roots = [cv2.pow(m, 1.0 / 3.0) for m in means]
    total = roots[0] + roots[1] + roots[2]
    lean = [3.0 * cv2.log(2.0 * v / (total - v)) * weight for v in roots]
    cells = cv2.merge([*lean, weight]).astype(np.float32)[inner]
    h, w = cells.shape[:2]
    cells = cv2.copyMakeBorder(cells, 0, -h % _CELL, 0, -w % _CELL, cv2.BORDER_CONSTANT)
    cells = cv2.resize(cells, (cells.shape[1] // _CELL, cells.shape[0] // _CELL), interpolation=cv2.INTER_AREA)
    return cells[..., :3], cells[..., 3]


def _spread(lean: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Weighted cells with the gaps filled from ever wider surroundings, and from
    no lean at all where there is nothing to go by."""
    up = 0.0
    if min(weight.shape) > 3:
        up = cv2.resize(_spread(cv2.pyrDown(lean), cv2.pyrDown(weight)), weight.shape[::-1],
                        interpolation=cv2.INTER_LINEAR)
    return (lean + _RIM_LEAST * up) / (weight + _RIM_LEAST)[..., None]


def _rebuilt(piece: _Piece, lean: np.ndarray) -> np.ndarray:
    """The piece's shares of saturation with its saturated photosites raised to
    what the others round them say; `lean` is `_spread`'s at each photosite. Good
    but for the outermost nine photosites."""
    out = piece.given.copy()
    # A light that saturates all three colours has a white core, whatever its rim.
    whole = np.minimum.reduce([piece.mean(piece.doubt, c) for c in range(3)])
    ratio = np.exp(lean * (1.0 - whole)[..., None])
    roots = [piece.root(out, c) for c in range(3)]
    # The colour that saturates first goes first, and each is judged by what the
    # other two have already been put to.
    for c in (*np.argsort(piece.gains),) * 3:
        mean = (roots[0] + roots[1] + roots[2] - roots[c]) / 2.0
        out = np.maximum(out, piece.given + piece.doubt * piece.masks[c]
                         * (mean * mean * mean * ratio[..., c] - piece.given))
        roots[c] = piece.root(out, c)
    return out / piece.gain


def rebuild_highlights(r: Any, colour: CameraColour) -> CameraColour:
    """Give every saturated photosite of an open RAW the light the ones round it
    say it had, in the mosaic itself, for whatever is made of it next. Returns
    the numbers to read it by.

    A photosite stops at the sensor's limit, and once the white balance is in
    green's is the lowest, so a bright cloud comes out magenta unless green is
    put back. The estimate is darktable's "inpaint opposed"
    (`src/iop/hlreconstruct/opposed.c`): the mean of the other two colours' cube
    roots over the 3 x 3 round the photosite, cubed. As there, a reading is only
    ever raised. Here it is raised by degrees as it nears saturation, so there is
    no edge where the estimate takes over, and all are gone over three times,
    since each is judged by the others: with one pass a light that saturates all
    three came out 0.15 stops magenta, with three 0.02.

    That takes green for the middle of red and blue, which holds for a white wall
    and turns a yellow lamp orange. darktable corrects it by one colour difference
    for the whole photo, taken just outside the clipped parts; next to a red roof
    that turned a white skylight pink. Here each light goes by its own rim (see
    `_rims`). Checked on photos cut off on purpose, where the truth is known: with
    coloured lights 0.065 stops from it, against 0.093 without the rim, and 0.082
    against 0.083 on ordinary ones.
    """
    mosaic, pattern = r.raw_image_visible, mosaic_pattern(r)
    h, w = mosaic.shape
    period = len(pattern)
    tiled = np.tile(pattern, [-(-(_BLOCK + 2 * _MARGIN) // period)] * 2)
    rgb = np.array([0, 1, 2, 1])
    doubted = float(colour.black.min()) + _SAT_FROM * colour.full

    def places(at: int, size: int) -> np.ndarray:
        """The rows or columns of a block and its margins. Past the frame's edge the
        last whole period is read again: mirrored, the edge of a 6 x 6 mosaic has
        photosites with no red or no blue beside them."""
        i = np.arange(at - _MARGIN, min(at + _BLOCK, size) + _MARGIN)
        over = np.maximum(i - size + 1, 0)
        return np.where(i < 0, i % period, i - -(-over // period) * period)

    def piece(y: int, x: int) -> tuple[tuple[slice, slice], np.ndarray, _Piece]:
        """The block at (y, x) with what is round it: where in that the block is,
        which colours it sees, and the piece."""
        part = mosaic[np.ix_(places(y, h), places(x, w))]
        sees = tiled[:part.shape[0], :part.shape[1]]
        light = (part.astype(np.float32) - colour.black[sees]) / np.float32(colour.full)
        inner = tuple(slice(_MARGIN, n - _MARGIN) for n in part.shape)
        return inner, sees, _Piece(light, rgb[sees], colour.gains)

    lean = np.zeros((-(-h // _CELL), -(-w // _CELL), 3), np.float32)
    weight = np.zeros(lean.shape[:2], np.float32)

    def look(at: tuple[int, int]) -> None:
        y, x = at[0] // _CELL, at[1] // _CELL
        inner, _, part = piece(*at)
        a, b = _rims(part, inner)
        lean[y:y + a.shape[0], x:x + a.shape[1]] = a
        weight[y:y + b.shape[0], x:x + b.shape[1]] = b

    def block(at: tuple[int, int]) -> tuple[tuple[slice, slice], np.ndarray]:
        y, x = at
        inner, sees, part = piece(y, x)
        # The cells' centres are where their values are; between them, a blend.
        place = (np.float32([[1, 0, x - _MARGIN + 0.5], [0, 1, y - _MARGIN + 0.5]]) / _CELL
                 - np.float32([[0, 0, 0.5], [0, 0, 0.5]]))
        here = cv2.warpAffine(spread, place, sees.shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)
        out = _rebuilt(part, here)
        to = (slice(y, min(y + _BLOCK, h)), slice(x, min(x + _BLOCK, w)))
        return to, out[inner] * np.float32(colour.full) + colour.black[sees][inner]

    todo = [(y, x) for y in range(0, h, _BLOCK) for x in range(0, w, _BLOCK)
            if mosaic[y:y + _BLOCK, x:x + _BLOCK].max() > doubted]
    if not todo:
        return colour
    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="highlights") as pool:
        for done in pool.map(look, todo):
            assert done is None
        spread = _spread(lean, weight)
        done = list(pool.map(block, todo))
    # A rebuilt photosite is at most as bright as the least amplified colour can
    # be once balanced. Where 16 bits do not reach that far over the sensor's own
    # white, every number is brought down, black to 0, to make the room.
    reach = colour.full * float(colour.gains.max())
    if float(colour.black.max()) + reach <= 65535.0:
        for at, new in done:
            mosaic[at] = cv2.multiply(new, 1.0, dtype=cv2.CV_16U)
        return colour
    k = 65535.0 / reach
    whole = mosaic.astype(np.float32)
    for at, new in done:
        whole[at] = new
    for (y, x), c in np.ndenumerate(pattern):
        whole[y::pattern.shape[0], x::pattern.shape[1]] -= colour.black[c]
    mosaic[:] = cv2.multiply(whole, k, dtype=cv2.CV_16U)
    return replace(colour, black=np.zeros_like(colour.black), full=colour.full * k, white=colour.white * k)


_TABLE_WHITE = 16384      # white's place in a table that runs to four times that


def code_table(path: Path, white: int = _TABLE_WHITE) -> np.ndarray:
    """Linear sRGB as a 16-bit number, `white` being white, to the code it has in
    this file's own rendering: the curve `decode_raw` gives it up to white, and
    `srgb.over_codes` past it."""
    stops, curve = dng_rendering(path) if path.suffix.lower() == ".dng" else (0.0, None)
    x = np.arange(65536, dtype=np.float64) / white * 2.0 ** stops
    under = np.minimum(x, 1.0)
    if curve is not None:
        under = np.interp(under, curve[:, 0], curve[:, 1])
    return np.rint(np.where(x > 1.0, srgb_mod.over_codes(x),
                            libraw_gamma(under) * srgb_mod.WHITE)).astype(np.uint16)


def encode(cam: np.ndarray, matrix: np.ndarray, table: np.ndarray, unit: float = 1.0) -> np.ndarray:
    """Balanced camera RGB (h, w, 3), `unit` of it being white, as codes: through
    a camera's matrix and a file's `code_table`."""
    scale = np.asarray(matrix, dtype=np.float64) * (_TABLE_WHITE * unit)
    linear = cv2.transform(cam, scale)
    if linear.dtype != np.uint16:
        linear = cv2.multiply(linear, (1.0,) * 4, dtype=cv2.CV_16U)     # rounded and held to 0..65535
    return cv2.LUT(linear, table.reshape(65536, 1))


def decode_extended(path: Path, half_size: bool = False) -> np.ndarray:
    """The frame `decode_raw` gives, as codes: in quarter levels, and with what
    lies above white. A file with no sensor mosaic has nothing above white."""
    import rawpy
    with rawpy.imread(str(path)) as r:
        options = {**_postprocess_options(r, half_size), "output_bps": 16, "gamma": (1, 1)}
        if not has_mosaic(r):
            rgb = r.postprocess(output_color=rawpy.ColorSpace.sRGB, **options)
            return cv2.LUT(rgb, code_table(path, white=65535).reshape(65536, 1))
        colour = rebuild_highlights(r, camera_colour(r, path))
        # White is said, not left to libraw: it would take the brightest number,
        # which may be a rebuilt one. It counts it from black.
        options |= {"user_sat": round(colour.white), "adjust_maximum_thr": 0.0}
        if not colour.black.any():
            options |= {"user_black": 0, "user_cblack": [0, 0, 0, 0]}
        cam = r.postprocess(output_color=rawpy.ColorSpace.raw,
                            highlight_mode=rawpy.HighlightMode.Ignore, **options)
    # libraw scaled the largest gain to 1; ours are over the smallest.
    return encode(cam, colour.matrix, code_table(path), float(colour.gains.max() / 65535.0))


def output_size(path: Path) -> tuple[int, int]:
    """(width, height) of what `decode_raw` gives for this RAW, from libraw's
    parse of the file and without decoding it: 13 ms for a 33 MP ARW, against
    a second for the decode.

    The cached preview is no measure of it. That is a half-size decode fitted
    into 2560 px, and the scan used to store its size as the photo's: a Sony
    a7C II frame of 4688 x 7028 was given as 1708 x 2560.
    """
    import rawpy
    with rawpy.imread(str(path)) as r:
        return sized_output(r.sizes)


def sized_output(sizes: Any) -> tuple[int, int]:
    """libraw's own arithmetic for the size of its output image
    (`get_mem_image_format`): the visible area, stretched to square pixels for
    a sensor whose pixels are not, then turned on its side by a quarter-turn
    orientation (flip 5 or 6). Fujifilm's SuperCCD bodies (S2 Pro to S5 Pro)
    are rotated by 45 degrees there as well, by a width rawpy does not expose,
    so their size is not this."""
    w, h = int(sizes.width), int(sizes.height)
    if sizes.pixel_aspect < 0.995:
        h = int(h / sizes.pixel_aspect + 0.5)
    elif sizes.pixel_aspect > 1.005:
        w = int(w * sizes.pixel_aspect + 0.5)
    return (h, w) if sizes.flip & 4 else (w, h)


def decode_preview(path: Path, max_edge: int, whole: bool = False) -> np.ndarray:
    """Preview-sized RGB from the same settings `decode_raw` uses, or, `whole`,
    from everything the file holds (`decode_extended`).

    Half-size, which bins each 2x2 sensor block instead of demosaicing it: a few
    times faster, and tone-for-tone identical, which is all that matters at a
    size no larger than `max_edge`. Half of any RAW worth shooting still clears
    the 1280 px thumbnails and the 1024 px the blur metric measures at.
    """
    return fit_within((decode_extended if whole else decode_raw)(path, half_size=True), max_edge)


# Bumped when the preview rendering changes, so caches written by an older
# build are rewritten rather than trusted. Compared against mtime, which keeps
# the filename stable: nothing that reads a cached preview by path (clustering,
# thumbnails) can find itself pointed at a file that was never written.
# 2026-08-09: the switch off the embedded JPEG. 2026-11-27: the sRGB curve for
# every RAW, and a DNG's BaselineExposure and ProfileToneCurve.
PREVIEW_EPOCH = 1795837373.0


def raw_cache_path(cache_root: Path, ident: str) -> Path:
    """Stable location of a RAW's cached preview JPEG (keyed by its identity)."""
    digest = hashlib.sha1(ident.encode("utf-8")).hexdigest()[:16]
    return cache_root / f"{digest}.jpg"


def cache_is_fresh(raw_path: Path, cache_root: Path, ident: str) -> bool:
    dst = raw_cache_path(cache_root, ident)
    return (dst.exists()
            and dst.stat().st_mtime >= max(raw_path.stat().st_mtime, PREVIEW_EPOCH))


def ensure_cache(raw_path: Path, cache_root: Path, ident: str, max_edge: int = 2560) -> Path:
    """Write a preview JPEG for a RAW (once, refreshed when the RAW is newer or
    the rendering has changed) so path-based code — thumbs, blur, exposure, face
    detection — can read it.

    Written to a temp file and renamed into place: the grid asks for a preview
    it does not have from several tiles at once, and a reader must never get a
    JPEG that is still being written.
    """
    dst = raw_cache_path(cache_root, ident)
    if cache_is_fresh(raw_path, cache_root, ident):
        return dst
    cache_root.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp.jpg")
    try:
        Image.fromarray(decode_preview(raw_path, max_edge)).save(tmp, "JPEG", quality=92)
        fsutil.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)
    return dst


# What rawpy builds from a stored 0: `datetime.fromtimestamp(0)`, local time.
_UNKNOWN_TIME = datetime.fromtimestamp(0)


def capture_time(rawpy_handle: Any) -> datetime | None:
    """Capture time off an open libraw handle, or None when the file omits it.

    This used to be read as DateTimeOriginal from the embedded JPEG's EXIF, and
    Sony writes a preview with no such tag: every ARW came back without a time,
    which left "group scenes by time gap" with nothing to group on and the
    watermark's {date} blank. libraw parses the maker's own record instead, for
    every format it supports.

    A file that does not say reports 0, which rawpy hands over as the Unix
    epoch — the one datetime here that means unknown rather than 1970.
    It is compared as a datetime: `stamp.timestamp()` raises OSError on
    Windows for the epoch in any timezone east of UTC, which failed the scan
    of every folder holding such a file.
    """
    stamp = rawpy_handle.other.timestamp
    return None if stamp <= _UNKNOWN_TIME else stamp


# Most RAW formats are TIFF underneath: ARW, NEF, CR2, DNG and others open with
# a TIFF header whose first IFD points at the Exif IFD, a few kilobytes in.
_TIFF_MAGIC = (b"II*\x00", b"MM\x00*")
_HEAD_BYTES = 512 * 1024
_DATETIME_ORIGINAL = 0x9003
# Fujifilm's RAF is not: a header of its own gives the offset and length of a
# JPEG preview, big-endian at bytes 84 and 88, and that JPEG's EXIF holds the
# capture time. Its APP1 segment is the first after SOI and at most 64 KB.
_RAF_MAGIC = b"FUJIFILMCCD-RAW "
_RAF_JPEG_AT = 84
_APP1_MAX = 64 * 1024


def head_capture_time(path: Path) -> datetime | None:
    """DateTimeOriginal read from the head of the file, or None when the
    format keeps it somewhere this does not look or the tag is absent.

    Two layouts are read: TIFF-based RAWs (the tag in the first 512 KB) and
    Fujifilm RAF (the tag in the EXIF of its embedded JPEG). libraw answers
    the same question only by unpacking the whole file: 478 ms an ARW and
    1.2 s a compressed RAF, against under 5 ms for this. Measured the same
    as libraw's time on 118 Sony ARW and on Fujifilm X-T5, X-H2, X-S10
    (compressed and lossless), X100V and X-A5 files. A caller getting None
    asks libraw instead (`read_capture_time` does), which knows every format
    it does (CR3 is neither of these).
    """
    import warnings
    with open(path, "rb") as fh:
        head = fh.read(_HEAD_BYTES)
        if head.startswith(_RAF_MAGIC):
            off, length = struct.unpack_from(">II", head, _RAF_JPEG_AT)
            fh.seek(off)
            jpeg = fh.read(min(length, _APP1_MAX + 4))
            head = _jpeg_exif_block(jpeg)
            if head is None:
                return None
        elif head[:4] not in _TIFF_MAGIC:
            return None
    exif = Image.Exif()
    # A head cut short of the Exif IFD reads as the tag being absent, with a
    # warning about the truncation; that is the None this returns anyway.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        exif.load(head)
        value = exif.get_ifd(0x8769).get(_DATETIME_ORIGINAL)
    if not isinstance(value, str):
        return None
    try:
        return datetime.strptime(value.strip("\x00 "), "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None      # a malformed stamp; libraw may still read the maker's own


def _jpeg_exif_block(jpeg: bytes) -> bytes | None:
    """The TIFF block of a JPEG's EXIF (APP1) segment, if it opens with one."""
    if jpeg[:2] != b"\xff\xd8":
        return None
    i = 2
    while i + 4 <= len(jpeg) and jpeg[i] == 0xFF:
        marker = jpeg[i + 1]
        size = struct.unpack_from(">H", jpeg, i + 2)[0]
        if marker == 0xE1 and jpeg[i + 4:i + 10] == b"Exif\x00\x00":
            return jpeg[i + 10:i + 2 + size]
        if marker == 0xDA:          # image data begins: no EXIF before it
            return None
        i += 2 + size
    return None


def read_capture_time(path: Path) -> datetime | None:
    """Capture time of a RAW file: from its head where the format allows
    (`head_capture_time`), else from libraw. libraw's metadata is only filled
    in by unpacking the file, so that path costs as much as decoding it."""
    t = head_capture_time(path)
    if t is not None:
        return t
    import rawpy
    with rawpy.imread(str(path)) as r:
        return capture_time(r)


# ----- light past white, for thumbnails -------------------------------------
#
# A thumbnail is made from the cached preview, which ends at white. What an edit
# can bring back from past it is kept beside that, small: how many stops brighter
# each channel of each pixel was, in 32nds round 128, as a PNG. Nearly all of it
# is 128 and it packs to a few kilobytes.

PAST_WHITE_EDGE = 1280
_PAST_STEPS = 32
_PAST_EPOCH = 1797897600.0      # 2026-12-22; bumped as PREVIEW_EPOCH is


def past_white_path(cache_root: Path, ident: str) -> Path:
    return raw_cache_path(cache_root, ident).with_suffix(".past.png")


def ensure_past_white(raw_path: Path, cache_root: Path, ident: str) -> Path:
    dst = past_white_path(cache_root, ident)
    if dst.is_file() and dst.stat().st_mtime >= max(raw_path.stat().st_mtime, _PAST_EPOCH):
        return dst
    frame = decode_preview(raw_path, PAST_WHITE_EDGE, whole=True)
    _, over = tones_mod.split(frame)
    steps = np.full(frame.shape, 128, np.uint8) if over is None else \
        np.clip(np.rint(np.log2(np.maximum(over, 1e-3)) * _PAST_STEPS) + 128, 0, 255).astype(np.uint8)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{threading.get_ident()}.tmp")
    Image.fromarray(steps).save(tmp, "PNG")
    fsutil.replace(tmp, dst)
    return dst


def read_past_white(path: Path, size: tuple[int, int]) -> np.ndarray | None:
    """What `tones.join` needs, at (width, height); None when nothing is past white."""
    with Image.open(path) as im:
        steps = np.asarray(im.convert("RGB"))
    if (steps == 128).all():
        return None
    over = np.exp2((steps.astype(np.float32) - 128.0) / _PAST_STEPS)
    return cv2.resize(over, size, interpolation=cv2.INTER_AREA)
