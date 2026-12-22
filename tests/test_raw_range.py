"""The 16-bit frames a RAW is held in, and the decode that fills them: what lies
above white and between two 8-bit levels.

    uv run pytest tests/test_raw_range.py

The RAWs are DNGs built from a scene whose light is known (rawfile.py), decoded
by libraw like any other.
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest
import rawfile
import rawpy

from pickapicka import editing, raw, srgb


def _ramp(h: int = 96, w: int = 144, low: float = 0.02, high: float = 0.45) -> np.ndarray:
    """Two colours, each getting brighter left to right, none of it near white."""
    scene = np.empty((h, w, 3))
    scene[:] = np.linspace(low, high, w)[None, :, None] * np.array([1.0, 0.8, 0.6])
    scene[: h // 2] = np.linspace(low, high, w)[None, :, None] * np.array([0.7, 0.9, 1.0])
    return scene


# ----- the numbers a frame holds --------------------------------------------

def test_a_code_is_a_quarter_level_and_goes_on_past_white() -> None:
    levels = np.arange(256, dtype=np.uint8).reshape(16, 16)
    codes = srgb.to_codes(levels)
    assert codes.dtype == np.uint16 and codes.max() == srgb.WHITE == 1020
    assert np.array_equal(srgb.to_u8(codes), levels)
    assert np.allclose(srgb.to_float(codes), srgb.to_float(levels))
    over = np.array([[srgb.WHITE + 200]], np.uint16)
    assert srgb.to_u8(over)[0, 0] == 255 and srgb.to_float(over)[0, 0] > 1.0


def test_light_above_white_survives_being_a_code() -> None:
    light = np.array([1.0, 1.2, 1.7, 2.6, 8.0])
    codes = np.rint(srgb.over_codes(light)).astype(np.uint16)
    assert np.allclose(srgb.light_of(srgb.to_float(codes)), light, rtol=0.002)
    # Below white it is the plain curve, and the two meet without a corner.
    assert np.allclose(srgb.light_of(np.array([0.2, 0.9])), srgb.to_linear(np.array([0.2, 0.9])))
    step = 1e-3
    under = (srgb.light_of(np.float32(1.0)) - srgb.light_of(np.float32(1.0 - step))) / step
    past = (srgb.light_of(np.float32(1.0 + step)) - srgb.light_of(np.float32(1.0))) / step
    assert past == pytest.approx(under, rel=0.01)


def test_a_float_frame_goes_back_to_the_kind_it_came_from() -> None:
    img = np.full((8, 8, 3), (-0.2, 0.5, 1.4), np.float32)
    assert srgb.from_float(img, np.uint8)[4, 4].tolist() == [0, 128, 255]
    assert srgb.from_float(img, np.uint16)[4, 4].tolist() == [0, 510, 1428]
    with pytest.raises(AssertionError):
        srgb.is_codes(np.float32)


def test_a_table_is_read_by_either_kind_of_frame() -> None:
    for dtype in (np.uint8, np.uint16):
        v = srgb.values(dtype)
        frame = np.array([[[0, 40, 200]]], dtype)
        assert np.allclose(srgb.look_up(frame, v[:, None] * 2.0)[0, 0], v[[0, 40, 200]] * 2.0)
        three = np.stack([v, v * 0.5, v * 0.0], axis=1)
        assert np.allclose(srgb.look_up(frame, three)[0, 0], [0.0, v[40] * 0.5, 0.0])
    # A code past the table's end reads its last row.
    assert srgb.look_up(np.array([[[60000] * 3]], np.uint16), srgb.values(np.uint16)[:, None])[0, 0, 0] == \
        pytest.approx(srgb.CODE_MAX / srgb.WHITE)


def test_mixing_two_frames_keeps_the_finer_kind() -> None:
    a = np.full((4, 4, 3), 100, np.uint8)
    b = np.full((4, 4, 3), 601, np.uint16)
    assert srgb.mix([(a, 1.0)]) is a and srgb.mix([(b, 1.0)]) is b
    got = srgb.mix([(a, 0.25), (b, 0.75)])
    assert got.dtype == np.uint16 and got[0, 0, 0] == round(400 * 0.25 + 601 * 0.75)
    with pytest.raises(AssertionError):
        srgb.mix([(a, 0.5), (b, 0.6)])


# ----- the decode -----------------------------------------------------------

def _patch(light: float) -> np.ndarray:
    """A grey patch on a darker one, its edge as soft as a lens draws one."""
    scene = np.full((96, 144, 3), 0.3)
    scene[24:72, 36:108] = light
    return cv2.GaussianBlur(scene, (0, 0), 0.8)


@pytest.mark.parametrize("half", [False, True])
def test_the_full_range_decode_is_the_plain_one_with_more_in_it(tmp_path, half) -> None:
    path = rawfile.bayer(tmp_path / "a.dng", _ramp(w=1500))
    plain, whole = raw.decode_raw(path, half), raw.decode_extended(path, half)
    assert plain.dtype == np.uint8 and whole.dtype == np.uint16 and plain.shape == whole.shape
    # libraw cuts its 16 bits down to 8, a code is rounded: up to a level apart.
    assert np.abs(srgb.to_u8(whole).astype(int) - plain).max() <= 1
    # What 8 bits run together is still apart: this many shades in the shadows.
    dark = plain[..., 1] < 60
    assert len(np.unique(whole[..., 1][dark])) > 2 * len(np.unique(plain[..., 1][dark]))


def test_light_over_white_is_kept_and_stays_neutral(tmp_path) -> None:
    """A grey patch at 1.7 times white: green has nothing left there, red and blue
    do, and the plain decode has none of it."""
    path = rawfile.bayer(tmp_path / "bright.dng", _patch(1.7))
    assert (raw.decode_raw(path)[48, 72] == 255).all()
    light = srgb.light_of(srgb.to_float(raw.decode_extended(path)))
    assert np.allclose(light[48, 72], 1.7, rtol=0.02)
    # Nor is there a coloured line round it, where the demosaic mixes the blown
    # photosites with their neighbours.
    edge = light[16:80, 28:116].reshape(-1, 3)
    assert np.abs(np.log2(edge / edge.mean(axis=1, keepdims=True))).max() < 0.15


def test_a_dngs_exposure_reaches_past_white_too(tmp_path) -> None:
    scene = np.full((64, 64, 3), 0.4)
    path = rawfile.bayer(tmp_path / "under.dng", scene, stops=2.0)
    assert (raw.decode_raw(path)[32, 32] == 255).all()
    light = srgb.light_of(srgb.to_float(raw.decode_extended(path)))
    assert np.allclose(light[32, 32], 1.6, rtol=0.02)


def test_a_file_with_no_mosaic_has_nothing_above_white(tmp_path) -> None:
    path = rawfile.linear(tmp_path / "linear.dng", _ramp())
    plain, whole = raw.decode_raw(path), raw.decode_extended(path)
    assert whole.dtype == np.uint16 and np.abs(srgb.to_u8(whole).astype(int) - plain).max() <= 1
    assert whole.max() <= srgb.WHITE


@pytest.mark.parametrize("orientation", [1, 3, 6, 8])
def test_both_decodes_turn_a_photo_the_same_way(tmp_path, orientation) -> None:
    path = rawfile.bayer(tmp_path / "turned.dng", _ramp(), orientation)
    plain, whole = raw.decode_raw(path), raw.decode_extended(path)
    assert plain.shape == whole.shape and np.abs(srgb.to_u8(whole).astype(int) - plain).max() <= 1


# ----- saturated photosites -------------------------------------------------

def _rebuild(path):
    """A file's mosaic before and after `rebuild_highlights`, above black."""
    with rawpy.imread(str(path)) as r:
        was = raw.camera_colour(r, path)
        before = r.raw_image_visible.astype(float) - was.black.min()
        now = raw.rebuild_highlights(r, was)
        return before, r.raw_image_visible.astype(float) - now.black.min(), was, now


def test_only_saturated_photosites_are_touched_and_only_raised(tmp_path) -> None:
    before, after, was, now = _rebuild(rawfile.bayer(tmp_path / "a.dng", _patch(1.7)))
    assert now is was                            # 14-bit numbers: there is room above
    blown = before > 0.995 * was.full
    assert blown.any() and (after[blown] >= before[blown]).all()
    green = blown.copy()
    green[0::2, 0::2] = green[1::2, 1::2] = False
    assert np.allclose(after[30:66, 44:100][green[30:66, 44:100]] / was.full, 1.7, rtol=0.02)
    clear = before < 0.94 * was.full
    assert np.array_equal(after[clear], before[clear])


def _lamp(peak, w=240, h=200, sigma=34.0):
    """A glow of one colour in the dark, `peak` in its middle."""
    yy, xx = np.mgrid[0:h, 0:w]
    glow = np.exp(-((yy - h / 2) ** 2 + (xx - w / 2) ** 2) / (2 * sigma ** 2))
    return 0.02 + glow[..., None] * np.array(peak)


def test_a_blown_lamp_takes_the_colour_of_its_own_glow(tmp_path) -> None:
    """Green stops first. Put half way between red and blue, a yellow lamp's
    comes out a third of a stop short of what it was: orange."""
    scene = _lamp([1.7, 1.45, 0.65])
    path = rawfile.bayer(tmp_path / "lamp.dng", scene)
    light = srgb.light_of(srgb.to_float(raw.decode_extended(path)))
    core = np.s_[88:112, 108:132]
    miss = np.log2(light[core] / scene[core]).mean(axis=(0, 1))
    assert np.abs(miss).max() < 0.1, miss.round(3)
    halfway = ((1.7 ** (1 / 3) + 0.65 ** (1 / 3)) / 2) ** 3
    assert np.log2(halfway / 1.45) < -0.3


def test_a_light_that_saturates_all_three_has_a_white_core(tmp_path) -> None:
    path = rawfile.bayer(tmp_path / "hot.dng", _lamp([9.0, 7.0, 4.0]))
    light = srgb.light_of(srgb.to_float(raw.decode_extended(path)))
    core = light[96:104, 116:124].mean(axis=(0, 1))
    assert core.min() > 1.2 and np.log2(core.max() / core.min()) < 0.35, core


def test_a_photo_with_nothing_blown_is_left_as_it_is(tmp_path) -> None:
    before, after, was, now = _rebuild(rawfile.bayer(tmp_path / "a.dng", _ramp()))
    assert now is was and np.array_equal(before, after)


def test_numbers_that_fill_16_bits_are_brought_down_to_make_room(tmp_path, monkeypatch) -> None:
    """Some DNGs keep saturation at 65535, where nothing brighter can be written."""
    monkeypatch.setattr(rawfile, "WHITE", 65535)
    monkeypatch.setattr(rawfile, "BLACK", 2048)
    path = rawfile.bayer(tmp_path / "full.dng", _patch(1.7))
    before, after, was, now = _rebuild(path)
    k = now.full / was.full
    assert k < 0.5 and now.white / was.white == pytest.approx(k) and not now.black.any()
    clear = before < 0.94 * was.full
    assert np.abs(after[clear] - before[clear] * k).max() <= 1.0
    light = srgb.light_of(srgb.to_float(raw.decode_extended(path)))
    assert np.allclose(light[48, 72], 1.7, rtol=0.02)
    assert np.abs(srgb.to_u8(raw.decode_extended(path)).astype(int) - raw.decode_raw(path))[:16].max() <= 1


@pytest.mark.parametrize("pattern", [rawfile.RGGB, rawfile.XTRANS], ids=["bayer", "xtrans"])
def test_a_blown_edge_of_the_frame_is_rebuilt_like_the_rest(tmp_path, pattern) -> None:
    """The mean of a colour beside the outermost photosites of a 6 x 6 mosaic was of
    none at all, which wrote a line of nothing along the edge."""
    scene = np.full((252, 252, 3), 0.4)
    scene[:, :120] = 1.6
    path = rawfile.bayer(tmp_path / "a.dng", scene, pattern=pattern)
    with rawpy.imread(str(path)) as r:
        raw.rebuild_highlights(r, raw.camera_colour(r, path))
        got = (r.raw_image_visible.astype(np.float64) - rawfile.BLACK) / (rawfile.WHITE - rawfile.BLACK)
        sees = np.tile(np.array([0, 1, 2, 1])[raw.mosaic_pattern(r)], (252 // len(pattern),) * 2)
    want = scene[..., 0] / rawfile.GAINS[sees]
    for part in (np.s_[:4, 8:100], np.s_[-4:, 8:100], np.s_[8:-8, :4]):
        assert np.abs(got[part] / want[part] - 1.0).max() < 0.03, part


def test_the_colours_of_a_mosaic_are_read_where_the_picture_starts(tmp_path) -> None:
    """Rows and columns of the sensor left out of the picture, as in a Fujifilm's
    crop mode: rawpy's own pattern then reads outside its table."""
    scene = np.random.default_rng(3).uniform(0.1, 0.5, (240, 240, 3))
    path = rawfile.bayer(tmp_path / "a.dng", scene, pattern=rawfile.XTRANS, margins=(24, 18))
    with rawpy.imread(str(path)) as r:
        assert (r.sizes.top_margin, r.sizes.left_margin) == (24, 18)
        assert np.array_equal(raw.mosaic_pattern(r), rawfile.XTRANS)
        assert raw.camera_colour(r, path).full == rawfile.WHITE - rawfile.BLACK


def test_blocks_leave_no_seam(tmp_path, monkeypatch) -> None:
    """The mosaic is mended in blocks; where they meet, it is as if it were one."""
    yy, xx = np.mgrid[0:240, 0:360]
    scene = (1.1 + 0.9 * np.sin(yy / 7.0) * np.cos(xx / 9.0))[..., None] * np.array([1.0, 0.95, 0.9])
    path = rawfile.bayer(tmp_path / "waves.dng", scene)
    whole = _rebuild(path)[1]
    monkeypatch.setattr(raw, "_BLOCK", 48)
    assert np.array_equal(_rebuild(path)[1], whole)


# ----- through the edit -----------------------------------------------------

EDITS = [
    {}, {"exposure": 0.8, "contrast": 20, "saturation": 15}, {"temp": 30, "tint": -10, "gamma": 12},
    {"curve": [[0, 0.05], [0.5, 0.6], [1, 0.95]], "vibrance": 30}, {"shadows": 50, "blacks": 10},
    {"clarity": 30, "texture": 20, "dehaze": 15}, {"sharpen": 40, "vignette": -30},
    {"film": {"enabled": True, "stock": "portra400"}}, {"lens": {"distortion": 20}},
    {"masks": [{"type": "radial", "cx": 0.5, "cy": 0.5, "rx": 0.3, "ry": 0.3, "adj": {"exposure": 1.0}}]},
    {"hsl": {"blue": {"sat": -40}}, "grading": {"shadows": {"hue": 220, "sat": 30, "lum": 0}}},
]


@pytest.mark.parametrize("edit", EDITS, ids=lambda e: "+".join(e) or "neutral")
def test_an_edit_does_the_same_to_levels_and_to_codes(edit) -> None:
    """The same picture held either way comes out the same: a code is only a finer
    way to write it. Not so for what reaches past white, which levels do not have:
    Highlights, and a lens correction that brightens the corners."""
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:160, 0:240]
    base = np.stack([xx, yy * 1.4, (xx + yy) * 0.6], axis=2) + rng.normal(0, 6, (160, 240, 3))
    levels = np.clip(base, 0, 255).astype(np.uint8)
    edit = {**edit, "pv": editing.PROCESS_VERSION}
    a, b = (editing.render(x, edit, faces=[]) for x in (levels, srgb.to_codes(levels)))
    assert a.dtype == b.dtype == np.uint8 and a.shape == b.shape
    assert np.abs(a.astype(int) - b).max() <= 1


def test_shadows_lifted_from_codes_do_not_band(tmp_path) -> None:
    path = rawfile.bayer(tmp_path / "dark.dng", _ramp(high=0.012, low=0.001))
    lift = {"exposure": 3.0, "pv": editing.PROCESS_VERSION}
    coarse = editing.render(raw.decode_raw(path), lift)
    fine = editing.render(raw.decode_extended(path), lift)
    assert len(np.unique(fine[..., 1])) > 1.8 * len(np.unique(coarse[..., 1]))
    assert np.abs(fine.astype(int) - coarse).mean() < 5


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
