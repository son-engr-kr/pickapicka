"""What a RAW file says about the lens it was taken through.

A mirrorless or compact camera corrects its lens in software: the JPEG it writes,
and its own screen, are straightened and evened out, and lenses are designed
counting on that. The RAW is not touched, but the numbers the camera used are
written into it. This reads them. `lens.py` applies them.

Every maker writes them its own way. Here they become one form, a `LensData`:

  - `warp`: for a point at radius r of the corrected frame, where in the captured
    frame it is read from, as a multiple of r, for red, green and blue apart. That
    is distortion and colour fringing in one.
  - `gain`: what the light at radius r of the captured frame is multiplied by, to
    undo the darkening towards the corners.
  - `shade`: the same as a coarse map for each colour, for a file that has one.

Radii are fractions of half the frame's diagonal, so 1 is its corner.

Where the formulas come from, and how they were checked
-------------------------------------------------------
Sony, Fujifilm and Olympus are after darktable and RawTherapee, whose authors
worked them out. Nikon's (Z mount) and Panasonic's are after ExifTool's notes, and
the DNG ones are Adobe's specification. None of the makers publishes theirs, so
each was checked against the camera's own JPEG, which every RAW has inside it: a
few hundred patches of 32 files from 31 bodies were found in both the JPEG and
the plain decode, and where they had moved to compared with what the formula says.
See `docs/development.md` for the numbers. What came out of it that the sources do
not agree on, or do not say:

  - Sony's values are even steps from the middle of the frame to its corner, the
    first and the last being those two places; and the darkening its files describe
    has been undone in the RAW already.
  - Fujifilm's are even steps of the radius squared.
  - Panasonic's scale multiplies the whole sum, as ExifTool has it, not only the
    coefficients.
  - Nikon's polynomial is a function of the corrected radius, and its scale divides
    the whole of it.

Canon's numbers have not been worked out by anybody, so its files have none here,
nor do a camera's own JPEGs, which are corrected already.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from . import tiff
from .tiff import Tiff

# The tables run a little past the corner, as the optical centre need not be the
# frame's: a stabilised sensor is caught wherever it had moved to.
RADIUS_MAX = 1.1
_SAMPLES = 1101
RADII = np.linspace(0.0, RADIUS_MAX, _SAMPLES)

Radial = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True, eq=False)
class LensData:
    warp: np.ndarray                    # (samples, 3) at RADII of the corrected frame
    gain: np.ndarray | None             # (samples,) at RADII of the captured frame
    shade: np.ndarray | None            # (h, w, 3) over the captured frame
    centre: tuple[float, float]         # the optical centre from the frame's, x and y, in half diagonals

    @property
    def distortion(self) -> float:
        """How far the correction moves the corner against the middle, in percent of
        its radius; + for a lens that bows lines outwards."""
        return float(1.0 - np.interp(1.0, RADII, self.warp[:, 1]) / self.warp[0, 1]) * 100.0

    @property
    def stops(self) -> float:
        """How much light the corner is given back, in stops."""
        return 0.0 if self.gain is None else math.log2(float(np.interp(1.0, RADII, self.gain)))

    @property
    def fringing(self) -> float:
        """The most red or blue is moved against green, in percent of the radius."""
        apart = self.warp[:, [0, 2]] / self.warp[:, [1]] - 1.0
        return float(np.abs(apart[RADII <= 1.0]).max()) * 100.0


@dataclass(frozen=True)
class _Frame:
    """The picture area a maker's numbers are about, in the pixels of the decoded
    frame before it is turned upright."""
    width: int
    height: int
    left: int
    top: int
    crop_width: int
    crop_height: int
    flip: int

    @property
    def half(self) -> float:
        return math.hypot(self.width, self.height) / 2.0

    @property
    def crop_half(self) -> float:
        return math.hypot(self.crop_width, self.crop_height) / 2.0

    @property
    def short(self) -> float:
        return min(self.width, self.height) / 2.0


@dataclass(frozen=True)
class _Found:
    """A maker's correction in its own radius, `unit` pixels long."""
    warp: tuple[Radial, Radial, Radial]
    gain: Radial | None = None
    unit: float | None = None                                 # None: the crop's half diagonal
    centre: tuple[float, float] = (0.0, 0.0)                  # pixels from the crop's centre
    whole: bool = False                                       # about the whole frame, not the crop in it
    shade: np.ndarray | None = None


def _knots(r: "np.ndarray | list[float]", v: "np.ndarray | list[float]") -> Radial:
    """Straight lines between knots, level past the last ones."""
    xs, ys = np.asarray(r, np.float64), np.asarray(v, np.float64)
    assert xs.shape == ys.shape and np.all(np.diff(xs) > 0), "knots must rise"
    return lambda x: np.interp(x, xs, ys)


def _times(a: Radial, b: Radial) -> Radial:
    return lambda x: a(x) * b(x)


def _zoomed(f: Radial, zoom: float) -> Radial:
    """A correction followed by a zoom."""
    return lambda x: f(x / zoom) / zoom


def _filling(green: Radial, frame: _Frame, unit: float) -> float:
    """The zoom that keeps a corrected frame full with the least cut off: the
    largest multiple the correction reads at anywhere on the frame's edge, from the
    middle of a long side out to the corner, becomes 1. Sony's and Fujifilm's files
    leave the zoom out, and this is within 0.2% of what eleven of their bodies did in
    their own JPEGs."""
    return float(green(np.linspace(frame.short, frame.half, 200) / unit).max())


# ----- the makers -----------------------------------------------------------

def _sony(t: Tiff, frame: _Frame) -> _Found | None:
    """Two tables in the RAW's own directory, each a count and then its values, from
    the middle to the corner in even steps: 2^-14 of distortion, and 2^-21 of red and
    of blue against green. The counts differ between them (16 and 11 on a compact).
    darktable and RawTherapee put every value half a step further out. The JPEGs of
    12 photos with real distortion say otherwise, each one of them: read that way
    points were 0.036% of the half diagonal out, and read this way 0.026%.

    A third table (0x7032) is the darkening of the corners, and darktable and
    RawTherapee undo it. It is left out here because the camera already has: where
    the table asks for 0.74 stops in the corners, the RAW and the JPEG were equally
    bright there, within 0.08, and the RAW's photon noise grew towards the corners
    by what the table says, as it does when a number is multiplied. On every body
    looked at the RAW and the JPEG were just as even."""
    for d in t.subs(t.first()):
        if 0x7037 not in d or 0x7035 not in d:
            continue
        dist, ca = t.numbers(d[0x7037]), t.numbers(d[0x7035])
        n, m = int(dist[0]), int(ca[0]) // 2
        if not (2 <= n < len(dist) and 2 <= m and 2 * m < len(ca)):
            return None

        def at(count: int) -> np.ndarray:
            return np.linspace(0.0, 1.0, count)
        if not any(dist[1:n + 1]) and not any(ca[1:2 * m + 1]):
            return None         # a lens the camera knows nothing of
        green = _knots(at(n), 1.0 + np.array(dist[1:n + 1]) * 2.0 ** -14)
        red = _knots(at(m), 1.0 + np.array(ca[1:m + 1]) * 2.0 ** -21)
        blue = _knots(at(m), 1.0 + np.array(ca[m + 1:2 * m + 1]) * 2.0 ** -21)
        zoom = _filling(green, frame, frame.crop_half)
        green = _knots(at(n), (1.0 + np.array(dist[1:n + 1]) * 2.0 ** -14) / zoom)
        return _Found((_times(green, red), green, _times(green, blue)))
    return None


def _fujifilm(buf: Any, frame: _Frame) -> _Found | None:
    """Three tables in the TIFF beside the image of a RAF: a length, the knots'
    radii, then the values. Distortion is in percent and, like the others, given at
    the radius it was captured at, so it is turned round here. The length times the
    number of knots is the radius of knot 1 in pixels, which is more than the frame's
    corner for a RAW shot in a crop mode.

    Two things darktable and RawTherapee do otherwise bring the JPEGs of four bodies
    closer, each of them: the knots are even steps of the radius squared, and so are
    the lines between them; and the table is read before the picture is zoomed to
    fill the frame."""
    t = Tiff(buf, struct.unpack_from(">I", buf, 100)[0])
    for d in t.subs(t.first(), 0xF000):
        if not all(tag in d and d[tag].type == 10 for tag in (0xF00B, 0xF00F, 0xF010)):
            return None
        dist, ca, vig = (np.array(t.numbers(d[tag])) for tag in (0xF00B, 0xF00F, 0xF010))
        n, m, k = (len(dist) - 1) // 2, (len(ca) - 1) // 3, (len(vig) - 1) // 2
        radii = [dist[1:n + 1], ca[1:m + 1], vig[1:k + 1]]
        if min(n, m, k) < 2 or not all(np.all(np.diff(r) > 0) for r in radii):
            return None

        def table(r: np.ndarray, v: np.ndarray, middle: float) -> Radial:
            by_square = _knots(np.square(r), v) if r[0] <= 0 else _knots([0.0, *np.square(r)], [middle, *v])
            return lambda x: by_square(np.square(x))
        captured = np.linspace(0.0, 1.5, 1501)
        m_at = table(radii[0], 1.0 + dist[n + 1:2 * n + 1] / 100.0, 1.0)(captured)
        corrected = captured / m_at
        green = _knots(corrected, m_at)
        red, blue = (_knots(corrected, m_at * (
            1.0 + table(radii[1], ca[1 + j * m:1 + (j + 1) * m], 0.0)(captured))) for j in (1, 2))
        unit = float(dist[0]) * n
        zoom = 1.0
        for _ in range(20):         # what is read depends on the zoom, and the zoom on that
            zoom = _filling(_zoomed(green, zoom), frame, unit) * zoom
        gain = table(radii[2], 100.0 / vig[k + 1:2 * k + 1], 1.0)
        return _Found((_zoomed(red, zoom), _zoomed(green, zoom), _zoomed(blue, zoom)), gain, unit=unit)
    return None


def _maker_note(t: Tiff) -> tuple[bytes, int] | None:
    first = t.first()
    if tiff.EXIF_IFD not in first:
        return None
    exif = t.ifd(int(t.numbers(first[tiff.EXIF_IFD])[0]))
    note = exif.get(tiff.MAKER_NOTE)
    return None if note is None else (bytes(t.buf[note.at:note.at + 16]), note.at)


def _olympus(t: Tiff) -> _Found | None:
    """Two polynomials in the maker note. Distortion's fourth number is the zoom. The
    lens's darkening is not among them: the camera has already evened it out in the
    RAW when its shading compensation is on."""
    note = _maker_note(t)
    if note is None or not note[0].startswith((b"OLYMPUS\x00", b"OM SYSTEM\x00")):
        return None
    head, at = note
    own = Tiff(t.buf, at, "<" if b"II" in head else ">")
    top = own.ifd(16 if head.startswith(b"OM SYSTEM") else 12)
    if 0x2040 not in top or top[0x2040].count != 1:
        return None
    image = own.ifd(int(own.numbers(top[0x2040])[0]))
    dist = own.numbers(image[0x150A]) if 0x150A in image else ()
    ca = own.numbers(image[0x150C]) if 0x150C in image else ()
    if len(dist) != 4 or not dist[3]:
        dist = (0.0, 0.0, 0.0, 1.0)
    if len(ca) != 6:
        ca = (0.0,) * 6
    if not any(dist[:3]) and not any(ca):
        return None
    k2, k4, k6, zoom = dist

    def green(r: np.ndarray) -> np.ndarray:
        s = np.square(r * zoom)
        return zoom * (1.0 + s * (k2 + s * (k4 + s * k6)))

    def colour(c0: float, c2: float, c4: float) -> Radial:
        def f(r: np.ndarray) -> np.ndarray:
            g = green(r)
            s = np.square(r * g)            # the polynomial is of the captured radius
            return g * (1.0 + c0 + s * (c2 + s * c4))
        return f
    return _Found((colour(*ca[:3]), green, colour(*ca[3:])))


def _panasonic(t: Tiff) -> _Found | None:
    """32 bytes in the first directory: corrected = zoom * (r + a r^3 + b r^5 + c r^7)
    of the captured radius, turned round here. The radius is of the sensor's picture
    area (tags 4 to 7), which is wider than the crop of an aspect ratio picked on the
    camera."""
    first = t.first()
    if 0x0119 not in first or first[0x0119].count != 32 or not all(tag in first for tag in (4, 5, 6, 7)):
        return None
    top, left, bottom, right = (t.numbers(first[tag])[0] for tag in (4, 5, 6, 7))
    v = struct.unpack("<16h", t.raw(first[0x0119]))
    if v[7] & 0x0F != 1:            # corrects nothing: an adapted lens, or none needed
        return None
    zoom = 1.0 / (1.0 + v[5] / 32768.0)
    a, b, c = v[8] / 32768.0, v[4] / 32768.0, v[11] / 32768.0
    r = np.linspace(0.0, 1.5, 1501)
    s = np.square(r)
    f = zoom * (1.0 + s * (a + s * (b + s * c)))
    out = r * f
    rising = int(np.argmin(np.diff(out) > 0)) if not np.all(np.diff(out) > 0) else len(out) - 1
    if out[rising] < RADIUS_MAX:
        return None
    green = _knots(out[:rising + 1], 1.0 / f[:rising + 1])
    return _Found((green, green, green), unit=math.hypot(right - left, bottom - top) / 2.0)


def _nikon(t: Tiff) -> _Found | None:
    """Z mount: a TIFF of its own inside tag 0xC7D5. Polynomials of the corrected
    radius, the zoom apart, and how far the stabiliser had moved the sensor. The
    light comes with the share of it the camera gave its own JPEG, from its Vignette
    control: 0 when that is off, about a half at Normal. The same share is given
    here, so a RAW comes out as lit as the JPEG beside it."""
    for d in t.subs(t.first()):
        if 0xC7D5 not in d or t.raw(d[0xC7D5])[:6] != b"Nikon\x00":
            continue
        own = Tiff(t.buf, d[0xC7D5].at + 10)
        parts = {tag: own.raw(e) for tag, e in own.first().items()}
        if 5 not in parts or len(parts[5]) < 0x48 or parts[5][0x10] != 4:
            return None

        def number(tag: int, at: int) -> float:
            n, over = struct.unpack_from(own.order + "ii", parts[tag], at)
            return n / over if over else 0.0
        k4, k3, k2 = (number(5, at) for at in (0x14, 0x1C, 0x24))
        zoom = 1.0 / (1.0 + number(5, 0x40))

        def green(r: np.ndarray) -> np.ndarray:
            return zoom * (1.0 + r * r * (k2 + r * (k3 + r * k4)))

        def colour(at: tuple[int, int, int]) -> Radial:
            c3, c2, c0 = (number(7, x) for x in at)
            return lambda r: green(r) * (1.0 + c0 + r * r * (c2 + r * c3))
        red = blue = green
        if 7 in parts and len(parts[7]) >= 0x58 and parts[7][0x10] == 3:
            red, blue = colour((0x14, 0x1C, 0x2C)), colour((0x38, 0x40, 0x50))
        gain = None
        if 6 in parts and len(parts[6]) >= 0x68 and parts[6][0x10] == 8 and number(6, 0x60) > 0:
            share = number(6, 0x60)
            v2, v4, v6, v8 = (share * number(6, at) for at in (0x44, 0x34, 0x24, 0x14))
            gain = lambda r: 1.0 + r * r * (v2 + r * r * (v4 + r * r * (v6 + r * r * v8)))     # noqa: E731
        centre = (number(8, 0x04), number(8, 0x0C)) if 8 in parts and len(parts[8]) >= 0x14 else (0.0, 0.0)
        return _Found((red, green, blue), gain, centre=centre)
    return None


_WARP, _VIGNETTE, _GAIN_MAP = 1, 3, 9


def _opcodes(data: bytes) -> list[tuple[int, bytes]]:
    """A DNG's opcode list: its numbers are big-endian whatever the file is."""
    if len(data) < 4:
        return []
    out, at = [], 4
    for _ in range(struct.unpack_from(">I", data)[0]):
        if at + 16 > len(data):
            return []
        code, _, _, size = struct.unpack_from(">4I", data, at)
        if at + 16 + size > len(data):
            return []
        out.append((code, data[at + 16:at + 16 + size]))
        at += 16 + size
    return out


def _gain_map(p: bytes, frame: _Frame) -> tuple[tuple[int, int, int, int], np.ndarray] | None:
    """A GainMap opcode as ((top, left, plane, planes), its gains over the whole
    frame). None for one that covers only a part of the frame."""
    if len(p) < 76:
        return None
    top, left, bottom, right, plane, planes, _, _, rows, cols = struct.unpack_from(">10I", p)
    dy, dx, y0, x0 = struct.unpack_from(">4d", p, 40)
    depth = struct.unpack_from(">I", p, 72)[0]
    if len(p) != 76 + 4 * rows * cols * depth or min(rows, cols, depth) < 1 or depth > 4:
        return None
    if bottom - top < 0.98 * frame.height or right - left < 0.98 * frame.width:
        return None
    grid = np.frombuffer(p, ">f4", offset=76).reshape(rows, cols, depth).astype(np.float32)
    # Its points are at y0 + i dy of the area; read them where `shade`'s cells are.
    ys = ((np.arange(_SHADE_H) + 0.5) / _SHADE_H - y0) / dy if rows > 1 else np.zeros(_SHADE_H)
    xs = ((np.arange(_SHADE_W) + 0.5) / _SHADE_W - x0) / dx if cols > 1 else np.zeros(_SHADE_W)
    mx, my = np.meshgrid(xs.astype(np.float32), ys.astype(np.float32))
    even = cv2.remap(grid, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return (top, left, plane, planes), even.reshape(_SHADE_H, _SHADE_W, depth)


_SHADE_H, _SHADE_W = 96, 128


def _dng(t: Tiff, frame: _Frame) -> _Found | None:
    """Opcodes: WarpRectilinear and FixVignetteRadial in list 3, and GainMap in list 3
    for the finished colours or in list 2 for the sensor's own. The zoom is part of
    the warp. They are about the whole frame, before the crop the file asks for, and
    radius 1 is as far from the optical centre as its furthest corner. They are meant
    to be done in the order they are listed. The light is always done first here,
    which is another order for a file that lists its map after the warp (a DJI does),
    but on a map this smooth not another picture."""
    for d in [t.first(), *t.subs(t.first())]:
        if 0xC74E not in d and 0xC741 not in d:
            continue
        warp: tuple[Radial, Radial, Radial] | None = None
        gain: Radial | None = None
        shade: np.ndarray | None = None
        centre, lit = (0.0, 0.0), (0.0, 0.0)
        for code, p in _opcodes(t.raw(d[0xC74E])) if 0xC74E in d else []:
            if code == _WARP and warp is None and len(p) >= 4:
                planes = struct.unpack_from(">I", p)[0]
                if planes not in (1, 3) or len(p) != 4 + 8 * (6 * planes + 2):
                    return None
                v = np.array(struct.unpack_from(f">{6 * planes + 2}d", p, 4))
                k = v[:-2].reshape(planes, 6)[:, :4]        # the last two of the six are a tilt, 0 in every file seen
                polys = [_even(row) for row in (k if planes == 3 else np.repeat(k, 3, axis=0))]
                warp, centre = (polys[0], polys[1], polys[2]), (v[-2] - 0.5, v[-1] - 0.5)
            elif code == _VIGNETTE and gain is None and len(p) == 56:
                v = np.array(struct.unpack(">7d", p))
                gain, lit = _even(np.array([1.0, *v[:5]])), (v[5] - 0.5, v[6] - 0.5)
            elif code == _GAIN_MAP and shade is None:
                got = _gain_map(p, frame)
                if got is not None and got[0][2:] == (0, 3) and got[1].shape[2] in (1, 3):
                    shade = np.broadcast_to(got[1], (_SHADE_H, _SHADE_W, 3)).copy()
        maps = [_gain_map(p, frame) for code, p in (_opcodes(t.raw(d[0xC741])) if 0xC741 in d else [])
                if code == _GAIN_MAP]
        if shade is None and len(maps) == 4 and all(m is not None for m in maps):
            shade = _bayer_shade(t, d, maps)
        if warp is None and gain is None and shade is None:
            return None
        if lit != centre and gain is not None and warp is not None:
            return None         # two different centres: seen in no file, and one is all `LensData` has
        flat = _even(np.array([1.0]))
        x, y = centre if warp is not None else lit
        return _Found(warp or (flat, flat, flat), gain, shade=shade, whole=True,
                      unit=math.hypot((0.5 + abs(x)) * frame.width, (0.5 + abs(y)) * frame.height),
                      centre=(x * frame.width, y * frame.height))
    return None


def _even(k: np.ndarray) -> Radial:
    """k0 + k1 r^2 + k2 r^4 + ..."""
    return lambda r: np.polynomial.polynomial.polyval(np.square(r), k)


def _bayer_shade(t: Tiff, d: dict[int, tiff.Entry], maps: "list[Any]") -> np.ndarray | None:
    """Four maps, one for each photosite of the sensor's 2x2 pattern, as one for each
    colour."""
    pattern = tuple(int(v) for v in t.numbers(d[0x828E])) if 0x828E in d else ()
    if sorted(pattern) != [0, 1, 1, 2]:
        return None
    colours: list[list[np.ndarray]] = [[], [], []]
    for (top, left, _, _), grid in maps:
        if grid.shape[2] != 1 or top > 1 or left > 1:
            return None
        colours[pattern[2 * top + left]].append(grid[..., 0])
    if [len(c) for c in colours] != [1, 2, 1]:
        return None
    return np.stack([np.mean(c, axis=0) for c in colours], axis=-1)


# ----- one form for all -----------------------------------------------------

def _turned(found: _Found, frame: _Frame) -> LensData | None:
    """A maker's correction over the decoded frame, turned upright with it."""
    unit = (found.unit or frame.crop_half) / frame.half
    r = RADII / unit
    warp = np.stack([f(r) for f in found.warp], axis=-1)
    gain = None if found.gain is None else found.gain(r)
    if not (np.all(np.isfinite(warp)) and np.all((warp > 0.5) & (warp < 2.0))
            and (gain is None or (np.all(np.isfinite(gain)) and np.all((gain > 0.25) & (gain < 32.0))))):
        return None             # not a lens: a layout this does not know
    x, y = found.centre
    if not found.whole:
        x += frame.left + frame.crop_width / 2.0 - frame.width / 2.0
        y += frame.top + frame.crop_height / 2.0 - frame.height / 2.0
    x, y = x / frame.half, y / frame.half
    shade = found.shade
    # libraw's flip: 3 is half a turn, 5 a quarter anticlockwise, 6 a quarter clockwise.
    if frame.flip == 3:
        x, y = -x, -y
        shade = None if shade is None else np.rot90(shade, 2)
    elif frame.flip == 5:
        x, y = y, -x
        shade = None if shade is None else np.rot90(shade, 1)
    elif frame.flip == 6:
        x, y = -y, x
        shade = None if shade is None else np.rot90(shade, -1)
    if gain is not None and np.allclose(gain, 1.0, atol=1e-4):
        gain = None
    if gain is None and shade is None and np.allclose(warp, 1.0, atol=1e-5):
        return None
    return LensData(warp.astype(np.float32), None if gain is None else gain.astype(np.float32),
                    None if shade is None else np.ascontiguousarray(shade, np.float32), (x, y))


def _frame_of(sizes: Any) -> _Frame:
    """The decoded frame and the maker's picture area in it, from libraw's sizes."""
    w, h = int(sizes.width), int(sizes.height)
    left, top = int(sizes.crop_left_margin - sizes.left_margin), int(sizes.crop_top_margin - sizes.top_margin)
    cw, ch = int(sizes.crop_width), int(sizes.crop_height)
    if not (cw and ch and left >= 0 and top >= 0 and left + cw <= w and top + ch <= h):
        left, top, cw, ch = 0, 0, w, h
    return _Frame(w, h, left, top, cw, ch, int(sizes.flip))


def read(path: Path) -> LensData | None:
    """The correction a RAW file carries, or None when it has none this knows."""
    import rawpy
    with rawpy.imread(str(path)) as r:
        frame = _frame_of(r.sizes)
    with tiff.opened(path) as buf:
        if buf[:8] == b"FUJIFILM":
            found = _fujifilm(buf, frame)
        elif not tiff.is_tiff(buf):
            return None
        else:
            t = Tiff(buf)
            found = _dng(t, frame) if 0xC612 in t.first() else (
                _sony(t, frame) or _nikon(t) or _panasonic(t) or _olympus(t))
        return None if found is None else _turned(found, frame)


@lru_cache(maxsize=512)
def _kept(path: str, mtime: float, size: int) -> LensData | None:
    return read(Path(path))


def of(path: Path) -> LensData | None:
    """`read`, kept for as long as the file is the same."""
    st = path.stat()
    return _kept(str(path), st.st_mtime, st.st_size)
