"""Shooting metadata: what the watermark stamps and the viewer shows.

One dict per photo, read once at scoring time and cached in the db. RAW files
are not PIL-readable, but their embedded JPEG preview carries most of the same
EXIF; the capture time and the lens, which some bodies leave out of that preview,
come from libraw instead.

Values are stored both raw (numbers) and preformatted (`focal`, `aperture`, …)
so the watermark, the UI and any export all print them identically.
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Any

from PIL import ExifTags, Image

from . import cameras, raw

_EXIF_IFD = 0x8769
_TAG = {name: tag for tag, name in ExifTags.TAGS.items()}

EMPTY: dict[str, Any] = {
    "make": "", "model": "", "camera": "", "lens": "",
    "focal_mm": None, "fnumber": None, "iso": None, "exposure_s": None,
    "focal": "", "aperture": "", "shutter": "", "iso_text": "",
    "captured_at": "",
}


def _num(value: Any) -> float | None:
    """EXIF rationals arrive as Fraction/IFDRational/tuple depending on the tag."""
    if value is None:
        return None
    try:
        if isinstance(value, tuple) and len(value) == 2:
            return float(value[0]) / float(value[1] or 1)
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def format_focal(mm: float | None) -> str:
    if not mm:
        return ""
    return f"{mm:.0f}mm" if abs(mm - round(mm)) < 0.05 else f"{mm:.1f}mm"


def format_aperture(f: float | None) -> str:
    if not f:
        return ""
    # f/1.4 keeps the decimal, f/8 does not — the way lenses are actually named.
    return f"f/{f:.1f}".rstrip("0").rstrip(".") if f < 10 else f"f/{f:.0f}"


def format_shutter(seconds: float | None) -> str:
    if not seconds:
        return ""
    if seconds >= 1.0:
        return f"{seconds:.0f}s" if abs(seconds - round(seconds)) < 0.05 else f"{seconds:.1f}s"
    # Sub-second speeds are written as a fraction, the way a camera dial reads.
    return f"1/{round(1 / seconds)}s"


def format_iso(iso: int | None) -> str:
    return f"ISO {iso}" if iso else ""


def _text(value: Any) -> str:
    """An EXIF ASCII field as text. The field is NUL-terminated and some
    bodies pad it to a fixed width with NULs: Fujifilm's LensModel reads
    "XF18mmF2 R" followed by 43 of them."""
    return str(value or "").split("\x00", 1)[0].strip()


def _from_pil(img: Image.Image) -> dict[str, Any]:
    info = dict(EMPTY)
    exif = img.getexif()
    if not exif:
        return info
    ifd = exif.get_ifd(_EXIF_IFD) or {}

    make = _text(exif.get(_TAG["Make"]))
    model = _text(exif.get(_TAG["Model"]))
    lens = _text(ifd.get(_TAG.get("LensModel")))
    if not lens:
        lens = _text(exif.get(0xA434))  # LensModel in IFD0 on some bodies

    focal = _num(ifd.get(_TAG["FocalLength"]))
    fnum = _num(ifd.get(_TAG["FNumber"]))
    exposure = _num(ifd.get(_TAG["ExposureTime"]))
    iso_raw = ifd.get(_TAG["ISOSpeedRatings"]) or ifd.get(0x8833)
    if isinstance(iso_raw, (list, tuple)):
        iso_raw = iso_raw[0] if iso_raw else None
    try:
        iso = int(iso_raw) if iso_raw else None
    except (TypeError, ValueError):
        iso = None

    info.update(
        make=cameras.pretty_make(make),
        model=model,
        camera=cameras.pretty_model(model, make),
        lens=" ".join(lens.split()),
        focal_mm=focal, fnumber=fnum, iso=iso, exposure_s=exposure,
        focal=format_focal(focal),
        aperture=format_aperture(fnum),
        shutter=format_shutter(exposure),
        iso_text=format_iso(iso),
        captured_at=_text(ifd.get(_TAG["DateTimeOriginal"])),
    )
    return info


def read(path: Path) -> dict[str, Any]:
    """Shooting info for a JPEG/PNG. Missing or unreadable EXIF gives EMPTY."""
    try:
        with Image.open(path) as img:
            return _from_pil(img)
    except (OSError, ValueError, AttributeError, KeyError):
        return dict(EMPTY)


def _lens_of(handle: Any) -> str:
    return " ".join(_text(handle.lens.model).split())


def raw_lens(path: Path) -> str:
    """The lens a RAW was taken through, as libraw reads it from the maker's own
    tags; '' for one it cannot name. A few milliseconds: nothing is decoded."""
    import rawpy
    with rawpy.imread(str(path)) as r:
        return _lens_of(r)


def read_raw(path: Path) -> dict[str, Any]:
    """Shooting info for a RAW: two sources, each for what it actually holds.

    The embedded JPEG preview carries the strings — camera, lens, and the
    exposure triplet already formatted the way `read` produces them. Sony
    leaves DateTimeOriginal out of that preview though, so the capture time
    comes from libraw's own metadata, where every supported format has one. So
    does the lens, which of the makers only Fujifilm names in its preview.
    """
    import rawpy
    info = dict(EMPTY)
    with rawpy.imread(str(path)) as r:
        lens = _lens_of(r)
        # Not every RAW carries a preview; that is a fact about the file, not a
        # failure, and the capture time below does not depend on there being one.
        try:
            thumb = r.extract_thumb()
        except (rawpy.LibRawNoThumbnailError, rawpy.LibRawUnsupportedThumbnailError):
            thumb = None
    if thumb is not None and thumb.format == rawpy.ThumbFormat.JPEG:
        with Image.open(io.BytesIO(thumb.data)) as img:
            info = _from_pil(img)
    info["lens"] = info["lens"] or lens
    # Only when the preview did not say: libraw's time costs a full unpack
    # (1.2 s a compressed Fujifilm RAF), the preview's a few milliseconds.
    stamp = None if info["captured_at"] else raw.read_capture_time(path)
    if not info["captured_at"] and stamp is not None:
        # Written the way EXIF spells it, because that is the one shape the
        # watermark's {date}/{time} split expects from either kind of file.
        info["captured_at"] = stamp.strftime("%Y:%m:%d %H:%M:%S")
    return info


def read_any(path: Path, is_raw: bool = False) -> dict[str, Any]:
    return read_raw(path) if is_raw else read(path)


def is_empty(info: dict[str, Any] | None) -> bool:
    return not info or not any(
        info.get(k) for k in ("camera", "lens", "focal", "aperture", "shutter", "iso_text")
    )
