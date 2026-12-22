"""What a RAW file says of its lens, from each maker's own way of writing it.

    uv run pytest tests/test_lensdata.py

The makers' tags are written out here by hand, from what is known of them, and
read back; how well the readings match what the cameras themselves did was
measured on real files and is in docs/development.md. A DNG is one libraw
decodes, of a scene the test itself has bent and darkened, so that the whole way
from the file to the corrected picture is checked against the scene.
"""
from __future__ import annotations

import math
import os
import struct
from types import SimpleNamespace

import numpy as np
import pytest
import rawfile
import rawpy

from pickapicka import lens, lensdata, raw, srgb
from pickapicka.lensdata import RADII

W, H = 6000, 4000
HALF = math.hypot(W, H) / 2
ON_EDGE = np.linspace(min(W, H) / 2 / HALF, 1.0, 400)       # radii along the frame's edge


def _read(tmp_path, monkeypatch, body: bytes, w: int = W, h: int = H, crop=None, flip: int = 0):
    """The correction in a file libraw would open as a RAW of this size, `crop` being
    the (left, top, width, height) of the picture in it."""
    left, top, cw, ch = crop or (0, 0, w, h)
    sizes = SimpleNamespace(width=w, height=h, left_margin=0, top_margin=0, crop_left_margin=left,
                            crop_top_margin=top, crop_width=cw, crop_height=ch, flip=flip)

    class Opened:
        def __enter__(self):
            return SimpleNamespace(sizes=sizes)

        def __exit__(self, *_):
            return None
    monkeypatch.setattr(rawpy, "imread", lambda path: Opened())
    path = tmp_path / "a.raw"
    path.write_bytes(body)
    return lensdata.read(path)


def _at(table: np.ndarray, r) -> np.ndarray:
    return np.interp(r, RADII, table)


def _fills_the_frame(data) -> None:
    """Nothing is read from outside, and no more is cut off than that takes."""
    most = _at(data.warp[:, 1], ON_EDGE)
    assert most.max() == pytest.approx(1.0, abs=1e-3)


# ----- Sony -----------------------------------------------------------------

def _sony(dist: list[int], ca: list[int], shading: list[int] | None = None) -> bytes:
    tags = {0x7037: (8, [len(dist), *dist] + [0] * (16 - len(dist))),
            0x7035: (8, [len(ca), *ca] + [0] * (32 - len(ca)))}
    if shading:
        tags[0x7032] = (8, [len(shading), *shading] + [0] * (16 - len(shading)))
    return rawfile.tiff({0x014A: (4, tags)})


BARREL = [0, -20, -80, -180, -320, -500, -720, -980, -1280, -1620, -2000]


def test_sonys_values_are_even_steps_from_the_middle_to_the_corner(tmp_path, monkeypatch) -> None:
    red, blue = [i * 200 for i in range(11)], [i * -300 for i in range(11)]
    data = _read(tmp_path, monkeypatch, _sony(BARREL, red + blue))
    steps = np.linspace(0, 1, 11)
    green = 1 + np.array(BARREL) / 2 ** 14
    got = _at(data.warp[:, 1], steps)
    assert np.allclose(got / got[0], green, atol=2e-6)
    assert np.allclose(_at(data.warp[:, 0], steps) / got, 1 + np.array(red) / 2 ** 21, atol=2e-6)
    assert np.allclose(_at(data.warp[:, 2], steps) / got, 1 + np.array(blue) / 2 ** 21, atol=2e-6)
    assert data.distortion == pytest.approx(2000 / 2 ** 14 * 100, abs=0.01), "a lens that bows lines outwards"
    assert data.fringing == pytest.approx(3000 / 2 ** 21 * 100, abs=1e-3)
    _fills_the_frame(data)


def test_a_sonys_tables_need_not_be_as_long_as_each_other(tmp_path, monkeypatch) -> None:
    data = _read(tmp_path, monkeypatch, _sony([-60 * i for i in range(16)], [100 * i for i in range(11)] + [0] * 11))
    assert _at(data.warp[:, 1], 1.0) / data.warp[0, 1] == pytest.approx(1 - 900 / 2 ** 14, abs=1e-5)
    assert data.fringing == pytest.approx(1000 / 2 ** 21 * 100, abs=1e-3)


def test_the_corners_a_sony_has_lit_already_are_left_alone(tmp_path, monkeypatch) -> None:
    data = _read(tmp_path, monkeypatch, _sony(BARREL, [0] * 22, shading=[i * 900 for i in range(11)]))
    assert data.gain is None and data.shade is None and data.stops == 0.0


def test_a_lens_a_sony_knows_nothing_of_has_no_correction(tmp_path, monkeypatch) -> None:
    assert _read(tmp_path, monkeypatch, _sony([0] * 11, [0] * 22)) is None
    assert _read(tmp_path, monkeypatch, rawfile.tiff({0x014A: (4, {5: (3, [1])})})) is None
    lying = rawfile.tiff({0x014A: (4, {0x7037: (8, [40, 1, 2, 3]), 0x7035: (8, [2, 1, 1, 0])})})
    assert _read(tmp_path, monkeypatch, lying) is None, "a count that runs past the table"


def test_a_picture_that_is_a_part_of_the_frame_is_corrected_about_its_own_middle(tmp_path, monkeypatch) -> None:
    crop = (400, 100, 4800, 3600)
    data = _read(tmp_path, monkeypatch, _sony(BARREL, [0] * 22), crop=crop)
    assert data.centre == pytest.approx(((400 + 2400 - 3000) / HALF, (100 + 1800 - 2000) / HALF))
    corner = math.hypot(4800, 3600) / 2 / HALF          # its corner is where the last value goes
    assert _at(data.warp[:, 1], corner) / data.warp[0, 1] == pytest.approx(1 - 2000 / 2 ** 14, abs=5e-5)


@pytest.mark.parametrize("flip, turn", [(3, (0.2, 0.1)), (5, (-0.1, 0.2)), (6, (0.1, -0.2))])
def test_the_middle_turns_with_the_photo(tmp_path, monkeypatch, flip, turn) -> None:
    """The middle is 0.2 left of the frame's and 0.1 above it, as the sensor lies:
    turned a quarter clockwise, that is 0.1 right of it and 0.2 above."""
    w, h = 2 * 3000, 2 * 4000                               # half diagonal 5000
    cw, ch = w - 2 * 1000, h - 2 * 500
    data = _read(tmp_path, monkeypatch, _sony(BARREL, [0] * 22), w, h, (0, 0, cw, ch), flip)
    assert data.centre == pytest.approx(turn)


# ----- Fujifilm -------------------------------------------------------------

def _raf(dist: list[float], ca: list[float], light: list[float]) -> bytes:
    inside = rawfile.tiff({0xF000: (4, {0xF00B: (10, dist), 0xF00F: (10, ca), 0xF010: (10, light)})})
    return b"FUJIFILMCCD-RAW 0201".ljust(100, b"\0") + struct.pack(">I", 160) + b"\0" * 56 + inside


def test_fujifilms_values_are_told_of_the_captured_radius(tmp_path, monkeypatch) -> None:
    n = 9
    knots = np.sqrt(np.arange(1, n + 1) / n)
    percent = -4.0 * knots ** 2 + 1.0 * knots ** 4             # barrel, easing off
    red, blue = 0.0006 * knots, -0.0004 * knots
    light = 100 - 40 * knots ** 2
    step = HALF / n                                            # so that the last knot is the corner
    data = _read(tmp_path, monkeypatch, _raf([step, *knots, *percent], [step, *knots, *red, *blue],
                                             [step, *knots, *light]))
    # Captured at `knots`, a point belongs at knots / m, times the zoom that fills
    # the frame. The zoom is read off one knot and has to hold at the others.
    m = 1 + percent / 100
    zoom = 1.0
    for _ in range(50):
        zoom = knots[-1] / (_at(data.warp[:, 1], zoom * knots[-1] / m[-1]) * knots[-1] / m[-1])
    corrected = zoom * knots / m
    inside = corrected <= lensdata.RADIUS_MAX
    assert inside.sum() >= n - 1
    assert np.allclose((_at(data.warp[:, 1], corrected) * corrected)[inside], knots[inside], atol=2e-4)
    assert np.allclose((_at(data.warp[:, 0], corrected) / _at(data.warp[:, 1], corrected))[inside], 1 + red[inside], atol=2e-5)
    assert np.allclose((_at(data.warp[:, 2], corrected) / _at(data.warp[:, 1], corrected))[inside], 1 + blue[inside], atol=2e-5)
    assert np.allclose(_at(data.gain, knots), 100 / light, rtol=1e-3)
    # Between two knots the line is straight in the radius squared.
    half_way = math.sqrt((knots[3] ** 2 + knots[4] ** 2) / 2)
    assert _at(data.gain, half_way) == pytest.approx((100 / light[3] + 100 / light[4]) / 2, rel=1e-3)
    _fills_the_frame(data)
    assert data.stops == pytest.approx(math.log2(100 / 60), abs=0.01)


def test_a_fujifilm_without_its_three_tables_has_no_correction(tmp_path, monkeypatch) -> None:
    two = rawfile.tiff({0xF000: (4, {0xF00B: (10, [100.0, 0.5, 1.0, -1.0, -2.0]), 0xF010: (10, [100.0, 0.5, 1.0, 90.0, 80.0])})})
    body = b"FUJIFILMCCD-RAW 0201".ljust(100, b"\0") + struct.pack(">I", 160) + b"\0" * 56 + two
    assert _read(tmp_path, monkeypatch, body) is None
    falling = _raf([100.0, 1.0, 0.5, -1.0, -2.0], [100.0, 0.5, 1.0, 0, 0, 0, 0], [100.0, 0.5, 1.0, 90.0, 80.0])
    assert _read(tmp_path, monkeypatch, falling) is None


# ----- Olympus and OM -------------------------------------------------------

@pytest.mark.parametrize("head, magic", [(b"OLYMPUS\0II\x03\0", b"IIRO"), (b"OM SYSTEM\0\0\0II\x04\0", b"II*\0")])
def test_olympuss_two_polynomials(tmp_path, monkeypatch, head, magic) -> None:
    k2, k4, k6, zoom = -0.08, 0.02, -0.003, 1.05
    c = [0.0004, -0.0011, 0.0003, -0.0002, 0.0009, -0.0001]
    note = head + rawfile.directory({0x2040: (13, {0x150A: (11, [k2, k4, k6, zoom]), 0x150C: (11, c)})}, len(head))
    data = _read(tmp_path, monkeypatch, rawfile.tiff({0x8769: (4, {0x927C: (7, note)})}, magic=magic))
    s = np.square(RADII * zoom)
    green = zoom * (1 + k2 * s + k4 * s ** 2 + k6 * s ** 3)
    assert np.allclose(data.warp[:, 1], green, atol=2e-6)
    s = np.square(RADII * green)                               # of the captured radius
    assert np.allclose(data.warp[:, 0], green * (1 + c[0] + c[1] * s + c[2] * s ** 2), atol=2e-6)
    assert np.allclose(data.warp[:, 2], green * (1 + c[3] + c[4] * s + c[5] * s ** 2), atol=2e-6)
    assert data.gain is None and data.distortion > 5


def test_another_makers_note_is_not_read_as_an_olympus(tmp_path, monkeypatch) -> None:
    note = b"Pickapicka\0\0" + rawfile.directory({0x2040: (13, {0x150A: (11, [0.1, 0.0, 0.0, 1.0])})}, 12)
    assert _read(tmp_path, monkeypatch, rawfile.tiff({0x8769: (4, {0x927C: (7, note)})})) is None
    empty = b"OLYMPUS\0II\x03\0" + rawfile.directory({0x2040: (13, {0x150A: (11, [0.0, 0.0, 0.0, 1.0])})}, 12)
    assert _read(tmp_path, monkeypatch, rawfile.tiff({0x8769: (4, {0x927C: (7, empty)})})) is None


# ----- Panasonic ------------------------------------------------------------

def _rw2(a: float, b: float, c: float, scale: float, on: int = 1, area=(0, 0, H, W)) -> bytes:
    v = [0] * 16
    v[7], v[5], v[8], v[4], v[11] = on, *(round(x * 32768) for x in (scale, a, b, c))
    top, left, bottom, right = area
    return rawfile.tiff({4: (3, [top]), 5: (3, [left]), 6: (3, [bottom]), 7: (3, [right]),
                         0x0119: (7, struct.pack("<16h", *v))}, magic=b"IIU\0")


def test_panasonics_polynomial_is_turned_round(tmp_path, monkeypatch) -> None:
    a, b, c, scale = 0.09, 0.03, -0.01, 0.12
    data = _read(tmp_path, monkeypatch, _rw2(a, b, c, scale))
    captured = np.linspace(0.05, 1.0, 60)
    corrected = (captured + a * captured ** 3 + b * captured ** 5 + c * captured ** 7) / (1 + scale)
    kept = corrected <= lensdata.RADIUS_MAX
    assert np.allclose((_at(data.warp[:, 1], corrected) * corrected)[kept], captured[kept], atol=2e-4)
    assert data.distortion > 0 and data.fringing == pytest.approx(0, abs=1e-6)


def test_a_panasonics_radius_is_the_sensors_not_the_crops(tmp_path, monkeypatch) -> None:
    whole = _read(tmp_path, monkeypatch, _rw2(0.09, 0.0, 0.0, 0.0))
    cut = _read(tmp_path, monkeypatch, _rw2(0.09, 0.0, 0.0, 0.0), w=4000, h=4000)
    small = math.hypot(4000, 4000) / 2 / HALF
    assert _at(cut.warp[:, 1], 1.0) == pytest.approx(_at(whole.warp[:, 1], small), abs=1e-4)


def test_a_panasonic_that_says_it_corrects_nothing(tmp_path, monkeypatch) -> None:
    assert _read(tmp_path, monkeypatch, _rw2(0.09, 0.03, 0.0, 0.1, on=0)) is None


# ----- Nikon ----------------------------------------------------------------

def _nef(blocks: dict[int, bytes]) -> bytes:
    own = rawfile.tiff({tag: (7, body) for tag, body in blocks.items()})
    return rawfile.tiff({0x014A: (4, {0xC7D5: (7, b"Nikon\0\x02\0\0\0" + own)})})


def _block(size: int, kind: int, numbers: dict[int, float]) -> bytes:
    body = bytearray(size)
    body[0x10] = kind
    for at, v in numbers.items():
        struct.pack_into("<ii", body, at, round(v * 2 ** 20), 2 ** 20)
    return bytes(body)


def test_nikons_polynomials_are_of_the_corrected_radius(tmp_path, monkeypatch) -> None:
    k4, k3, k2, scale = 0.01, 0.02, -0.09, -0.04
    bend = _block(0x48, 4, {0x14: k4, 0x1C: k3, 0x24: k2, 0x40: scale})
    fringe = _block(0x58, 3, {0x14: 0.0001, 0x1C: -0.0006, 0x2C: 0.0002, 0x38: -0.0002, 0x40: 0.0007, 0x50: 0.0})
    light = _block(0x68, 8, {0x44: 0.9, 0x34: -0.3, 0x24: 0.1, 0x14: 0.0, 0x60: 0.5})
    moved = bytearray(0x14)
    struct.pack_into("<iiii", moved, 0x04, 30, 1, -12, 1)
    data = _read(tmp_path, monkeypatch, _nef({5: bend, 6: light, 7: fringe, 8: bytes(moved)}))
    r = RADII
    green = (1 + k2 * r ** 2 + k3 * r ** 3 + k4 * r ** 4) / (1 + scale)
    assert np.allclose(data.warp[:, 1], green, atol=5e-6)
    assert np.allclose(data.warp[:, 0], green * (1 + 0.0002 - 0.0006 * r ** 2 + 0.0001 * r ** 3), atol=5e-6)
    assert np.allclose(data.warp[:, 2], green * (1 + 0.0007 * r ** 2 - 0.0002 * r ** 3), atol=5e-6)
    # Half of the light the lens lost, as the camera gave its own JPEG.
    assert np.allclose(data.gain, 1 + 0.5 * (0.9 * r ** 2 - 0.3 * r ** 4 + 0.1 * r ** 6), atol=1e-5)
    assert data.centre == pytest.approx((30 / HALF, -12 / HALF)), "where the stabiliser had the sensor"


def test_a_nikon_with_vignette_control_off_gets_no_light(tmp_path, monkeypatch) -> None:
    bend = _block(0x48, 4, {0x24: -0.05})
    light = _block(0x68, 8, {0x44: 0.9, 0x60: 0.0})
    data = _read(tmp_path, monkeypatch, _nef({5: bend, 6: light}))
    assert data.gain is None and data.distortion > 0
    assert _read(tmp_path, monkeypatch, _nef({5: _block(0x48, 9, {0x24: -0.05})})) is None, "a layout not known"


# ----- DNG ------------------------------------------------------------------

def opcodes(*ops: tuple[int, bytes]) -> list[int]:
    """An opcode list as a DNG's tag holds it."""
    out = struct.pack(">I", len(ops))
    for code, params in ops:
        out += struct.pack(">4I", code, 0x01030000, 0, len(params)) + params
    return list(out)


def warp_op(rows: list[list[float]], cx: float = 0.5, cy: float = 0.5) -> tuple[int, bytes]:
    v = [c for row in rows for c in (list(row) + [0.0] * 6)[:6]] + [cx, cy]
    return 1, struct.pack(f">I{len(v)}d", len(rows), *v)


def light_op(k: list[float], cx: float = 0.5, cy: float = 0.5) -> tuple[int, bytes]:
    return 3, struct.pack(">7d", *k, cx, cy)


def map_op(grid: np.ndarray, w: int, h: int, top: int = 0, left: int = 0, plane: int = 0,
           planes: int = 3, pitch: int = 1) -> tuple[int, bytes]:
    rows, cols, depth = grid.shape
    return 9, (struct.pack(">10I", top, left, h, w, plane, planes, pitch, pitch, rows, cols)
               + struct.pack(">4d", 1 / (rows - 1), 1 / (cols - 1), 0.0, 0.0) + struct.pack(">I", depth)
               + np.asarray(grid, ">f4").tobytes())


SW, SH = 540, 360


def _scene(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Light at a place in half diagonals from the middle: a pattern of soft colours,
    different everywhere, so that a place read from elsewhere shows."""
    return np.stack([0.30 + 0.16 * np.sin(17 * x + 5 * y) + 0.05 * x,
                     0.32 + 0.16 * np.cos(13 * y - 7 * x) - 0.04 * y,
                     0.28 + 0.14 * np.sin(11 * x - 15 * y)], axis=-1)


def _captured(warps: list[list[float]], cx: float = 0.5, cy: float = 0.5, gain=None,
              w: int = SW, h: int = SH) -> np.ndarray:
    """The scene as a lens that needs `warps` undone draws it on the sensor: at each
    place, what belongs where the correction would put it, found by turning the
    polynomial round; and darker by `gain`."""
    ox, oy = (cx - 0.5) * w, (cy - 0.5) * h                   # the optical centre, pixels off the middle
    unit = math.hypot(w / 2 + abs(ox), h / 2 + abs(oy))       # to its furthest corner
    half = math.hypot(w, h) / 2
    gx, gy = np.meshgrid(np.arange(w) + 0.5 - w / 2 - ox, np.arange(h) + 0.5 - h / 2 - oy)
    r = np.hypot(gx, gy) / unit
    out = np.empty((h, w, 3))
    corrected = np.linspace(0, 1.4, 4000)
    for c in range(3):
        k = warps[c if len(warps) == 3 else 0]
        read = corrected * np.polynomial.polynomial.polyval(corrected ** 2, k)
        assert np.all(np.diff(read) > 0)
        back = np.interp(r, read, corrected) / np.maximum(r, 1e-9)
        out[..., c] = _scene((gx * back + ox) / half, (gy * back + oy) / half)[..., c]
    if gain is not None:
        out /= np.polynomial.polynomial.polyval(r ** 2, gain)[..., None]
    return out


def _truth(orientation: int = 1, w: int = SW, h: int = SH) -> np.ndarray:
    half = math.hypot(w, h) / 2
    out = _scene(*np.meshgrid((np.arange(w) + 0.5 - w / 2) / half, (np.arange(h) + 0.5 - h / 2) / half))
    return np.rot90(out, {1: 0, 3: 2, 6: -1, 8: 1}[orientation])


def _light_of(frame: np.ndarray) -> np.ndarray:
    return srgb.light_of(srgb.to_float(frame))


def _off(frame: np.ndarray, truth: np.ndarray, cut: int = 12) -> np.ndarray:
    """How far a frame's light is from the scene's, away from the very edge."""
    return np.abs(_light_of(frame) - truth)[cut:-cut, cut:-cut]


BEND = [0.97, -0.055, 0.008, 0.0]            # barrel, and read from inside the frame everywhere


@pytest.mark.parametrize("orientation", [1, 3, 6, 8])
def test_a_dngs_bent_scene_comes_back_straight(tmp_path, orientation) -> None:
    """Off its middle too, which has to turn with the photo."""
    cx, cy = 0.53, 0.46
    shot = _captured([BEND], cx, cy)
    path = rawfile.bayer(tmp_path / "bent.dng", shot, orientation, extra=[(0xC74E, "B", opcodes(warp_op([BEND], cx, cy)))])
    data = lensdata.read(path)
    decoded = raw.decode_extended(path)
    truth = _truth(orientation)
    assert decoded.shape == truth.shape
    assert np.percentile(_off(decoded, truth), 99) > 0.08, "the lens did bend it"
    assert np.percentile(_off(lens.correct(decoded, data), truth), 99) < 0.012
    plain = lens.correct(raw.decode_raw(path), data)
    assert plain.dtype == np.uint8 and np.percentile(_off(plain, truth), 99) < 0.014


def test_a_dngs_three_colours_are_put_back_together(tmp_path) -> None:
    bends = [[0.968, -0.055, 0.008, 0.0], BEND, [0.973, -0.055, 0.008, 0.0]]
    path = rawfile.bayer(tmp_path / "fringed.dng", _captured(bends), extra=[(0xC74E, "B", opcodes(warp_op(bends)))])
    data = lensdata.read(path)
    assert data.fringing == pytest.approx(0.33, abs=0.02)
    assert np.percentile(_off(lens.correct(raw.decode_extended(path), data), _truth()), 99) < 0.012


def test_a_dngs_dark_corners_are_lit(tmp_path) -> None:
    dark = [0.7, 0.35, 0.1, 0.0, 0.0]
    gain = [1.0, *dark]
    path = rawfile.bayer(tmp_path / "dark.dng", _captured([BEND], gain=gain),
                         extra=[(0xC74E, "B", opcodes(light_op(dark), warp_op([BEND])))])
    data = lensdata.read(path)
    assert data.stops == pytest.approx(math.log2(sum(gain)), abs=0.01)
    decoded = raw.decode_extended(path)
    assert np.percentile(_off(lens.correct(decoded, data), _truth()), 99) < 0.012


def _smooth_gain(rows: int, cols: int) -> np.ndarray:
    y, x = np.meshgrid(np.linspace(0, 1, rows), np.linspace(0, 1, cols), indexing="ij")
    return 1.0 + 0.8 * (x - 0.3) ** 2 + 0.6 * (y - 0.7) ** 2         # not even about the middle


@pytest.mark.parametrize("orientation", [1, 6])
@pytest.mark.parametrize("where", ["colours", "sensor"])
def test_a_dngs_map_of_the_light_is_followed(tmp_path, orientation, where) -> None:
    x, y = (np.arange(SW) + 0.5) / SW, (np.arange(SH) + 0.5) / SH
    fine = 1.0 + 0.8 * (x[None] - 0.3) ** 2 + 0.6 * (y[:, None] - 0.7) ** 2
    grid = _smooth_gain(13, 17)[..., None]
    if where == "colours":
        extra = [(0xC74E, "B", opcodes(map_op(np.repeat(grid, 3, axis=2), SW, SH)))]
    else:
        extra = [(0xC741, "B", opcodes(*(map_op(grid, SW, SH, top, left, 0, 1, 2) for top in (0, 1) for left in (0, 1))))]
    shot = _captured([[1.0, 0.0, 0.0, 0.0]]) / fine[..., None]
    path = rawfile.bayer(tmp_path / "map.dng", shot, orientation, extra=extra)
    data = lensdata.read(path)
    assert data.shade is not None and data.distortion == pytest.approx(0, abs=1e-6)
    got = lens.correct(raw.decode_extended(path), data)
    assert np.percentile(_off(got, _truth(orientation)), 99) < 0.012


def test_the_sensors_four_maps_go_to_their_colours(tmp_path) -> None:
    flat = np.ones((3, 4, 1))
    by_site = {(0, 0): 1.1, (0, 1): 1.3, (1, 0): 1.5, (1, 1): 2.0}       # red, green, green, blue of RGGB
    ops = opcodes(*(map_op(flat * g, SW, SH, top, left, 0, 1, 2) for (top, left), g in by_site.items()))
    path = rawfile.bayer(tmp_path / "four.dng", np.full((SH, SW, 3), 0.2), extra=[(0xC741, "B", ops)])
    assert np.allclose(lensdata.read(path).shade, [1.1, 1.4, 2.0], atol=1e-4)


def test_a_dng_that_says_nothing_this_knows_is_left_alone(tmp_path) -> None:
    scene = np.full((64, 96, 3), 0.3)
    assert lensdata.read(rawfile.bayer(tmp_path / "plain.dng", scene)) is None
    cases = {
        "another opcode": opcodes((7, b"\0" * 12)),
        "a warp of two planes": opcodes(warp_op([BEND, BEND])),
        "a list cut short": opcodes(warp_op([BEND]))[:-9],
        "not a lens": opcodes(warp_op([[4.0, 0.0, 0.0, 0.0]])),
        "no change": opcodes(warp_op([[1.0, 0.0, 0.0, 0.0]])),
        "a map of a corner": opcodes(map_op(np.ones((2, 2, 3)) * 2, 20, 20)),
        "two middles": opcodes(light_op([0.5, 0, 0, 0, 0], 0.4, 0.5), warp_op([BEND], 0.5, 0.5)),
    }
    for i, (what, ops) in enumerate(cases.items()):
        path = rawfile.bayer(tmp_path / f"{i}.dng", scene, extra=[(0xC74E, "B", ops)])
        assert lensdata.read(path) is None, what


# ----- files with nothing ---------------------------------------------------

def test_a_file_that_is_no_tiff_has_no_correction(tmp_path, monkeypatch) -> None:
    assert _read(tmp_path, monkeypatch, b"\0\0\0\x18ftypcrx " + b"\0" * 200) is None       # a CR3
    assert _read(tmp_path, monkeypatch, rawfile.tiff({0x010F: (2, b"Canon\0")})) is None


def test_what_a_file_says_is_read_once_until_the_file_changes(tmp_path, monkeypatch) -> None:
    path = rawfile.bayer(tmp_path / "a.dng", np.full((64, 96, 3), 0.3), extra=[(0xC74E, "B", opcodes(warp_op([BEND])))])
    reads = []
    real = lensdata.read
    monkeypatch.setattr(lensdata, "read", lambda p: reads.append(p) or real(p))
    first = lensdata.of(path)
    assert lensdata.of(path) is first and len(reads) == 1
    rawfile.bayer(path, np.full((64, 96, 3), 0.3))
    os.utime(path, (1_700_000_000, 1_700_000_000))
    assert lensdata.of(path) is None and len(reads) == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
