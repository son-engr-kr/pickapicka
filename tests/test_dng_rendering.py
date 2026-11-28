"""A DNG's BaselineExposure and ProfileToneCurve, read and applied (raw.py says why).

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


def test_libraws_curve_is_bt709_at_rawpys_default() -> None:
    """dcraw's gamma_curve at (1/2.222, 4.5) is BT.709: the toe meets the
    power law at 0.018, and mid grey goes to 0.409."""
    assert float(raw.libraw_gamma(np.array(0.018))) == pytest.approx(0.081, abs=1e-3)
    assert float(raw.libraw_gamma(np.array(0.18))) == pytest.approx(0.409, abs=1e-3)
    assert float(raw.libraw_gamma(np.array(1.0))) == pytest.approx(1.0, abs=1e-9)
    assert float(raw.libraw_gamma(np.array(0.005))) == pytest.approx(0.0225, abs=1e-9)


def test_the_gain_brightens_by_its_stops_and_clips_at_white() -> None:
    plain, lifted = raw.dng_tone_lut(0.0, None), raw.dng_tone_lut(2.0, None)
    assert lifted[4000] == plain[16000]
    assert lifted[16384] == lifted[65535] == plain[65535]


def test_the_profile_curve_goes_on_after_the_gain() -> None:
    darken = np.array([[0.0, 0.0], [1.0, 0.5]])
    assert raw.dng_tone_lut(1.0, darken)[20000] == raw.dng_tone_lut(0.0, None)[20000]


def test_only_dng_previews_from_before_the_change_are_stale(tmp_path) -> None:
    cache = tmp_path / "raw"
    cache.mkdir()
    old = raw.DNG_PREVIEW_EPOCH - 3600
    for name in ("a.DNG", "a.ARW"):
        src = tmp_path / name
        src.write_bytes(b"x")
        os.utime(src, (old - 60, old - 60))
        dst = raw.raw_cache_path(cache, name)
        dst.write_bytes(b"jpeg")
        os.utime(dst, (old, old))
    assert not raw.cache_is_fresh(tmp_path / "a.DNG", cache, "a.DNG")
    assert raw.cache_is_fresh(tmp_path / "a.ARW", cache, "a.ARW")
