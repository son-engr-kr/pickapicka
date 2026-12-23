"""Masks fitted to the photo's edges (edges.py).

    uv run pytest tests/test_edges.py

On a made picture what the mask should be is known at every pixel, so what the fit
brings it from and to can be counted.
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from pickapicka import edges

W, H = 1024, 680
REACH = 4                  # px, on a frame this size: 0.4 % of its long side
_FINE = 4                  # drawn this much larger and shrunk, for soft pixels at the rim


def _covered(w: int = W, h: int = H, whiskers: bool = False) -> np.ndarray:
    """How much of each pixel the thing covers, 0 to 1: a disc, with whiskers or without."""
    k = _FINE * w / W
    img = np.zeros((h * _FINE, w * _FINE), np.uint8)
    at, r = (int(500 * k), int(340 * k)), 200 * k
    cv2.circle(img, at, int(r), 255, -1, cv2.LINE_AA)
    if whiskers:
        for turn in np.radians(np.arange(0, 360, 12)):
            tip = r + 7 * k
            a, b = ((int(at[0] + q * np.cos(turn)), int(at[1] + q * np.sin(turn))) for q in (r - 4 * k, tip))
            cv2.line(img, a, b, 255, int(3 * k), cv2.LINE_AA)
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def _photo(covered: np.ndarray, noise: float = 1.5) -> np.ndarray:
    """The thing, light and warm, on a ground that gets lighter to the right."""
    h, w = covered.shape
    ground = np.linspace(40, 95, w)[None, :, None] * np.array([0.8, 1.0, 1.15])
    thing = np.linspace(210, 170, h)[:, None, None] * np.array([1.05, 0.95, 0.8])
    img = ground * (1 - covered[..., None]) + thing * covered[..., None]
    return np.clip(img + np.random.default_rng(3).normal(0, noise, img.shape), 0, 255).round().astype(np.uint8)


def _coarse(covered: np.ndarray, size: tuple[int, int], off: float = 0.0) -> np.ndarray:
    """What a network says of it on a grid of its own, scaled up: yes, no, and within a
    pixel or so of the edge something in between. `off` puts it that many of the grid's
    pixels to the right."""
    h, w = covered.shape
    m = cv2.resize(covered, (256, 256 * h // w), interpolation=cv2.INTER_AREA)
    m = cv2.warpAffine(m, np.float32([[1, 0, off], [0, 1, 0]]), m.shape[::-1], borderMode=cv2.BORDER_REPLICATE)
    m = (cv2.GaussianBlur(m, (0, 0), 1.0) - 0.5) * 6.0 + 0.5
    return np.clip(cv2.resize(m, size, interpolation=cv2.INTER_CUBIC), 0.0, 1.0)


def _rim(covered: np.ndarray, px: int) -> np.ndarray:
    """Within `px` of the thing's edge."""
    k = np.ones((2 * px + 1, 2 * px + 1), np.uint8)
    return cv2.dilate(covered, k) - cv2.erode(covered, k) > 0.5


def _wrong(m: np.ndarray, covered: np.ndarray, px: int = 6) -> float:
    m = m.astype(np.float32) / 255.0 if m.dtype == np.uint8 else m
    return float(np.abs(m - covered)[_rim(covered, px)].mean())


def test_a_mask_beside_an_edge_is_moved_onto_it() -> None:
    covered = _covered()
    g = edges.guide(_photo(covered))
    mask = _coarse(covered, edges.grid(g), off=0.6)
    before = _wrong(cv2.resize(mask, (W, H), interpolation=cv2.INTER_LINEAR), covered)
    once, twice = edges.fit(g, mask), edges.outline(g, mask)
    assert before > 0.09
    assert _wrong(once, covered) < 0.85 * before
    assert _wrong(twice, covered) < 0.35 * before
    # The change from ground to disc is made in a pixel or two, not in a slope.
    assert (np.abs(twice[340, 660:740].astype(int) - 128) < 100).sum() <= 3


def test_an_outline_out_of_focus_is_brought_closer_too() -> None:
    covered = cv2.GaussianBlur(_covered(), (0, 0), 5.0)
    g = edges.guide(_photo(covered))
    mask = _coarse(_covered(), edges.grid(g), off=0.4)
    before = _wrong(cv2.resize(mask, (W, H), interpolation=cv2.INTER_LINEAR), covered, 12)
    once, twice = _wrong(edges.fit(g, mask), covered, 12), _wrong(edges.outline(g, mask), covered, 12)
    assert once < 0.8 * before and twice < 1.05 * once


def test_what_stands_out_of_a_shape_is_taken_in() -> None:
    covered = _covered(whiskers=True)
    g = edges.guide(_photo(covered))
    mask = _coarse(_covered(), edges.grid(g))
    y, x = np.indices((H, W))
    out = np.hypot(x - 500, y - 340)
    ring = (out > 200 + 1) & (out < 200 + REACH)
    whisker, gap = ring & (covered > 0.9), ring & (covered < 0.1)
    plain = cv2.resize(mask, (W, H), interpolation=cv2.INTER_LINEAR)
    assert plain[whisker].mean() < 0.35
    for fitted in (edges.fit(g, mask), edges.outline(g, mask)):
        on, between = (fitted[at].mean() / 255.0 for at in (whisker, gap))
        assert on > 0.45 and between < 0.12


def test_an_outline_takes_a_mask_of_any_size() -> None:
    covered = _covered()
    g = edges.guide(_photo(covered))
    small, full = (edges.outline(g, cv2.resize(_coarse(covered, edges.grid(g)), size, interpolation=cv2.INTER_LINEAR))
                   for size in (edges.grid(g), (W, H)))
    assert np.abs(small.astype(int) - full.astype(int)).max() <= 24
    assert np.abs(small.astype(int) - full.astype(int)).mean() < 0.05


def test_far_from_an_edge_a_mask_is_left_as_it_is() -> None:
    covered = _covered()
    g = edges.guide(_photo(covered, noise=4.0))
    mask = _coarse(covered, edges.grid(g))
    away = ~_rim(covered, 6 + 3 * REACH)
    for fitted in (edges.fit(g, mask), edges.outline(g, mask)):
        assert np.abs(fitted.astype(np.float32) / 255.0 - covered)[away].max() < 0.02


@pytest.mark.parametrize("level", [0.0, 0.5, 1.0])
def test_a_mask_of_one_value_stays_one(level) -> None:
    g = edges.guide(_photo(_covered(), noise=6.0))
    mask = np.full(edges.grid(g)[::-1], level, np.float32)
    for out in (edges.fit(g, mask), edges.outline(g, mask)):
        assert out.dtype == np.uint8 and np.abs(out.astype(int) - round(255 * level)).max() <= 2


def test_the_reach_is_a_share_of_the_frame() -> None:
    """A thumbnail's mask and the preview's are the same mask."""
    fitted = []
    for k in (1, 2):
        covered = _covered(W * k, H * k)
        g = edges.guide(_photo(covered, noise=0.0))
        # Off by more than the edge can be moved, so that how far it was shows.
        fitted.append(edges.fit(g, _coarse(covered, edges.grid(g), off=1.6)))
    half = cv2.resize(fitted[1], (W, H), interpolation=cv2.INTER_AREA)
    off = np.abs(half.astype(int) - fitted[0].astype(int))[_rim(_covered(), 8)]
    assert off.mean() < 7.0, off.mean()


@pytest.mark.parametrize("size", [(301, 203), (64, 48), (5, 400), (1, 1)])
def test_any_size_of_photo(size) -> None:
    w, h = size
    rgb = np.random.default_rng(0).integers(0, 256, (h, w, 3), np.uint8)
    g = edges.guide(rgb)
    for out in (edges.fit, edges.outline):
        a = out(g, np.ones(edges.grid(g)[::-1], np.float32))
        assert a.shape == (h, w) and a.min() >= 254


def test_a_mask_on_another_grid_is_a_mistake() -> None:
    g = edges.guide(np.zeros((100, 200, 3), np.uint8))
    with pytest.raises(AssertionError, match="for a grid of"):
        edges.fit(g, np.zeros((100, 200), np.float32))
    with pytest.raises(AssertionError, match="8-bit RGB"):
        edges.guide(np.zeros((100, 200, 3), np.float32))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
