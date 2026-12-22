"""Small RAW files that libraw really decodes, made from a scene whose light is
known, so a test can say what a decode of them should give.

A DNG: a TIFF whose one image is the sensor's mosaic, with the camera's matrix
and white balance beside it. The scene is given as linear sRGB, 1 being the
level the frame calls white; it is taken back through the matrix and the white
balance to what the sensor would have read, and cut off where the sensor stops.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

XYZ_FROM_SRGB = np.array([[0.4124564, 0.3575761, 0.1804375],
                          [0.2126729, 0.7151522, 0.0721750],
                          [0.0193339, 0.1191920, 0.9503041]])
CAM_FROM_XYZ = np.array([[0.7374, -0.2389, -0.0551],
                         [-0.5435, 1.3162, 0.2519],
                         [-0.1006, 0.1795, 0.6552]])
GAINS = np.array([2.2, 1.0, 1.6])          # white balance, over green
BLACK, WHITE = 512, 16383
RGGB = ((0, 1), (1, 2))
XTRANS = ((1, 2, 1, 1, 0, 1), (0, 1, 0, 2, 1, 2), (1, 2, 1, 1, 0, 1),       # Fujifilm's
          (1, 0, 1, 1, 2, 1), (2, 1, 2, 0, 1, 0), (1, 0, 1, 1, 2, 1))

_FROM_SRGB = CAM_FROM_XYZ @ XYZ_FROM_SRGB
CAM_FROM_SRGB = _FROM_SRGB / _FROM_SRGB.sum(axis=1, keepdims=True)     # white stays white


def sensor(scene: np.ndarray, noise: float = 0.0, seed: int = 0) -> np.ndarray:
    """What each photosite's colour reads of a scene, white being 1 and cut off
    there, with `noise` as a share of white added to it."""
    read = np.asarray(scene, np.float64) @ CAM_FROM_SRGB.T / GAINS
    if noise:
        read = read + np.random.default_rng(seed).normal(0.0, noise, read.shape)
    return np.clip(read, -BLACK / (WHITE - BLACK), 1.0)


_TYPES = {1: "B", 3: "H", 4: "I", 5: "I", 6: "b", 7: "B", 8: "h", 9: "i", 10: "i", 11: "f", 12: "d", 13: "I"}


def directory(ifd: dict[int, tuple[int, object]], at: int = 8, order: str = "<") -> bytes:
    """A TIFF directory that starts at `at`, with its values and the directories
    under it behind it. A tag is its type and its values: numbers, bytes, or a
    directory or a list of them, which become offsets."""
    after = at + 2 + 12 * len(ifd) + 4
    out, data = struct.pack(order + "H", len(ifd)), b""
    for tag in sorted(ifd):
        kind, value = ifd[tag]
        if isinstance(value, dict):
            value = [value]
        if isinstance(value, list) and value and isinstance(value[0], dict):
            offsets = []
            for sub in value:
                offsets.append(after + len(data))
                data += directory(sub, after + len(data), order)
            value = offsets
        if isinstance(value, bytes):
            body, count = value, len(value)
        elif kind in (5, 10):
            body = b"".join(struct.pack(f"{order}2{_TYPES[kind]}", int(round(v * 100000)), 100000) for v in value)
            count = len(value)
        else:
            body, count = struct.pack(f"{order}{len(value)}{_TYPES[kind]}", *value), len(value)
        if len(body) > 4:
            field = struct.pack(order + "I", after + len(data))
            data += body + b"\0" * (len(body) % 2)
        else:
            field = body.ljust(4, b"\0")
        out += struct.pack(order + "HHI", tag, kind, count) + field
    return out + b"\0" * 4 + data


def tiff(ifd: dict[int, tuple[int, object]], order: str = "<", magic: bytes = b"") -> bytes:
    """A TIFF's bytes, from its first directory."""
    return (magic or (b"II*\0" if order == "<" else b"MM\0*")) + struct.pack(order + "I", 8) + directory(ifd, 8, order)


def _tiff(entries: list[tuple[int, str, list | bytes]], pixels: bytes, path: Path) -> Path:
    codes = {"B": 1, "A": 2, "H": 3, "I": 4, "R": 5, "S": 10}
    entries = sorted(entries)
    at = 8 + 2 + 12 * len(entries) + 4
    ifd, data = b"", b""
    pixels_at_index = None
    for tag, kind, values in entries:
        if kind == "A":
            body, count = bytes(values) + b"\0", len(values) + 1
        elif kind in "RS":
            pairs = [(int(round(v * 100000)), 100000) for v in values]
            body = b"".join(struct.pack("<II" if kind == "R" else "<ii", *p) for p in pairs)
            count = len(values)
        else:
            body, count = struct.pack(f"<{len(values)}{kind}", *values), len(values)
        if tag == 273:
            pixels_at_index = len(ifd) + 8
        if len(body) > 4:
            field = struct.pack("<I", at + len(data))
            data += body + b"\0" * (len(body) % 2)
        else:
            field = body.ljust(4, b"\0")
        ifd += struct.pack("<HHI", tag, codes[kind], count) + field
    pixels_at = at + len(data)
    ifd = ifd[:pixels_at_index] + struct.pack("<I", pixels_at) + ifd[pixels_at_index + 4:]
    path.write_bytes(b"II*\0" + struct.pack("<IH", 8, len(entries)) + ifd + b"\0\0\0\0" + data + pixels)
    return path


def _common(h: int, w: int, orientation: int, stops: float,
            gains: np.ndarray = GAINS) -> list[tuple[int, str, list | bytes]]:
    out = [(254, "I", [0]), (256, "I", [w]), (257, "I", [h]), (259, "H", [1]),
           (271, "A", b"Pickapicka"), (272, "A", b"Test sensor"), (273, "I", [0]),
           (274, "H", [orientation]), (278, "I", [h]), (284, "H", [1]),
           (50706, "B", [1, 4, 0, 0]), (50707, "B", [1, 1, 0, 0]), (50708, "A", b"Pickapicka Test sensor"),
           (50721, "S", list(CAM_FROM_XYZ.ravel())), (50728, "R", list(1.0 / gains)), (50778, "H", [21])]
    if stops:
        out.append((50730, "S", [stops]))
    return out


def bayer(path: Path, scene: np.ndarray, orientation: int = 1, pattern: tuple = RGGB,
          noise: float = 0.0, stops: float = 0.0, margins: tuple[int, int] = (0, 0),
          extra: list[tuple[int, str, list | bytes]] = [], gains: np.ndarray = GAINS) -> Path:
    """A DNG of `scene`, (h, w, 3) linear sRGB as the sensor lies, through a colour
    mosaic. `margins` is how many rows and columns at the top and left of it the
    file says are not picture; `extra` is more tags for it. `gains` is the white
    balance it says it was taken at, where that is not the one of the scene's light."""
    read = sensor(scene, noise)
    h, w = read.shape[:2]
    n = len(pattern)
    mosaic = np.empty((h, w))
    for y in range(n):
        for x in range(n):
            mosaic[y::n, x::n] = read[y::n, x::n, pattern[y][x]]
    numbers = np.rint(BLACK + mosaic * (WHITE - BLACK)).astype("<u2")
    if any(margins):
        extra = [*extra, (50829, "I", [*margins, h, w])]
    return _tiff(_common(h, w, orientation, stops, gains) + [
        (258, "H", [16]), (262, "H", [32803]), (277, "H", [1]), (279, "I", [numbers.nbytes]),
        (33421, "H", [n, n]), (33422, "B", [c for row in pattern for c in row]),
        (50714, "I", [BLACK]), (50717, "I", [WHITE]), *extra], numbers.tobytes(), path)


def linear(path: Path, scene: np.ndarray, noise: float = 0.0) -> Path:
    """A DNG of the same with no mosaic in it: every pixel has all three colours."""
    numbers = np.rint(BLACK + sensor(scene, noise) * (WHITE - BLACK)).astype("<u2")
    h, w = numbers.shape[:2]
    return _tiff(_common(h, w, 1, 0.0) + [
        (258, "H", [16, 16, 16]), (262, "H", [34892]), (277, "H", [3]), (279, "I", [numbers.nbytes]),
        (50714, "I", [BLACK] * 3), (50717, "I", [WHITE] * 3)], numbers.tobytes(), path)
