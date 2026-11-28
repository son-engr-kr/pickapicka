"""A DNG's BaselineExposure and ProfileToneCurve, read and applied, and the sRGB
output curve every RAW gets (raw.py says why).

The files are built here: only the first IFD of a TIFF is read.
"""
from __future__ import annotations

import os
import struct
from pathlib import Path

import numpy as np
import pytest

from pickapicka import raw


def _dng(path: Path, bo: str, exposure: tuple[int, int] | None = None,
         offset: tuple[int, int] | None = None, curve: list[float] | None = None) -> Path:
    """A TIFF whose first IFD holds the given DNG tags, in byte order `bo`."""
    entries: list[tuple[int, int, int, bytes]] = [(256, 3, 1, struct.pack(bo + "H", 4) + b"\0\0")]
    if exposure:
        entries.append((50730, 10, 1, struct.pack(bo + "ii", *exposure)))
    if offset:
        entries.append((51109, 10, 1, struct.pack(bo + "ii", *offset)))
    if curve:
        entries.append((50940, 11, len(curve), struct.pack(f"{bo}{len(curve)}f", *curve)))
    entries.sort()
    ifd_at = 8
    data_at = ifd_at + 2 + 12 * len(entries) + 4
    ifd, data = b"", b""
    for tag, typ, count, value in entries:
        if len(value) <= 4:
            field = value.ljust(4, b"\0")
        else:
            field = struct.pack(bo + "I", data_at + len(data))
            data += value
        ifd += struct.pack(bo + "HHI", tag, typ, count) + field
    head = (b"II*\0" if bo == "<" else b"MM\0*") + struct.pack(bo + "I", ifd_at)
    path.write_bytes(head + struct.pack(bo + "H", len(entries)) + ifd + b"\0\0\0\0" + data)
    return path


@pytest.mark.parametrize("bo", ["<", ">"])
def test_the_tags_are_read_in_either_byte_order(tmp_path, bo) -> None:
    curve = [0.0, 0.0, 0.25, 0.42, 0.5, 0.75, 1.0, 1.0]
    f = _dng(tmp_path / "a.dng", bo, exposure=(401, 100), offset=(-50, 100), curve=curve)
    stops, got = raw.dng_rendering(f)
    assert stops == pytest.approx(3.51)
    assert got.shape == (4, 2) and np.allclose(got.ravel(), curve)


def test_a_dng_without_them_is_left_alone(tmp_path) -> None:
    assert raw.dng_rendering(_dng(tmp_path / "b.dng", "<")) == (0.0, None)


def test_the_output_curve_is_srgb() -> None:
    """dcraw's gamma_curve at (1/2.4, 12.92) is the sRGB formula, and BT.709
    is still what (1/2.222, 4.5) gives."""
    x = np.linspace(0.0, 1.0, 10001)
    srgb = np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
    assert np.abs(raw.libraw_gamma(x) - srgb).max() < 1e-4
    assert float(raw.libraw_gamma(np.array(0.18))) == pytest.approx(0.4614, abs=1e-3)
    assert float(raw.libraw_gamma(np.array(0.18), 1 / 2.222, 4.5)) == pytest.approx(0.409, abs=1e-3)


def test_the_gain_brightens_by_its_stops_and_clips_at_white() -> None:
    plain, lifted = raw.dng_tone_lut(0.0, None), raw.dng_tone_lut(2.0, None)
    assert lifted[4000] == plain[16000]
    assert lifted[16384] == lifted[65535] == plain[65535]


def test_the_profile_curve_goes_on_after_the_gain() -> None:
    darken = np.array([[0.0, 0.0], [1.0, 0.5]])
    assert raw.dng_tone_lut(1.0, darken)[20000] == raw.dng_tone_lut(0.0, None)[20000]


def test_previews_from_before_the_change_are_stale(tmp_path) -> None:
    cache = tmp_path / "raw"
    cache.mkdir()
    for name, at in (("old.ARW", raw.PREVIEW_EPOCH - 3600), ("old.DNG", raw.PREVIEW_EPOCH - 3600),
                     ("new.ARW", raw.PREVIEW_EPOCH + 60)):
        src = tmp_path / name
        src.write_bytes(b"x")
        os.utime(src, (raw.PREVIEW_EPOCH - 7200, raw.PREVIEW_EPOCH - 7200))
        dst = raw.raw_cache_path(cache, name)
        dst.write_bytes(b"jpeg")
        os.utime(dst, (at, at))
    assert not raw.cache_is_fresh(tmp_path / "old.ARW", cache, "old.ARW")
    assert not raw.cache_is_fresh(tmp_path / "old.DNG", cache, "old.DNG")
    assert raw.cache_is_fresh(tmp_path / "new.ARW", cache, "new.ARW")
