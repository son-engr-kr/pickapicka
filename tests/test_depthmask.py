"""The scale of distances and the mask of a range of it (depthmask.py).

    uv run pytest tests/test_depthmask.py
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from pickapicka import depthmask


def _near(metres: np.ndarray) -> np.ndarray:
    """What the network answers for things this far off: one over it, to no scale."""
    return (3.7 / metres + 0.2).astype(np.float32)


def test_the_scale_runs_from_the_nearest_to_the_furthest() -> None:
    metres = np.geomspace(1.0, 200.0, 400)[None].repeat(60, axis=0)
    far = depthmask.scale(_near(metres))
    assert far.dtype == np.float32 and far.min() == 0.0 and far.max() == 100.0
    assert (np.diff(far[30]) >= 0).all()
    # Whatever is a few metres off is not pressed into the last corner of the scale.
    at = lambda m: float(np.interp(m, metres[30], far[30]))
    assert at(4) < 60 and at(10) < 80 and at(40) < 95


def test_a_speck_does_not_set_the_scale() -> None:
    metres = np.geomspace(2.0, 50.0, 400)[None].repeat(100, axis=0)
    near = _near(metres)
    far = depthmask.scale(near)
    near[50, 50] = near.max() * 20
    assert np.abs(depthmask.scale(near) - far)[:40].max() < 0.5


def test_a_slope_between_two_things_goes_to_one_or_the_other() -> None:
    """The network draws a person's edge a few of its pixels wide. A mask of what is
    between them and the wall would trace them."""
    metres = np.full((80, 120), 8.0)
    metres[:, :60] = 1.5
    metres[:20] = 40.0                              # something further, so that the scale is wider
    soft = cv2.blur(_near(metres), (3, 3), borderType=cv2.BORDER_REPLICATE)
    far = depthmask.scale(soft)[30:]
    person, wall = far[0, 0], far[0, -1]
    assert wall - person > 30
    between = (far > person + 3) & (far < wall - 3)
    assert not between.any()
    assert abs(int((far[0] < (person + wall) / 2).sum()) - 60) <= 1, "and the edge stays where it was"


def test_a_floor_keeps_its_slope() -> None:
    metres = np.geomspace(30.0, 1.0, 300)[:, None].repeat(50, axis=1)
    near = _near(metres)
    lo, hi = np.percentile(near, (0.5, 99.5))
    plain = 100.0 * (1.0 - np.sqrt(np.clip((near - lo) / (hi - lo), 0.0, 1.0)))
    assert np.array_equal(depthmask.scale(near), plain.astype(np.float32))


def test_a_flat_picture_has_one_distance() -> None:
    far = depthmask.scale(np.full((40, 40), 1.3, np.float32))
    assert np.isfinite(far).all() and np.ptp(far) == 0.0


SCALE = np.linspace(0.0, 100.0, 1001, dtype=np.float32)[None]


def test_a_range_is_whole_inside_and_fades_past_its_ends() -> None:
    a = depthmask.between(SCALE, 30.0, 60.0, 20.0)[0]
    at = lambda v: float(a[round(v * 10)])
    assert at(30) == at(45) == at(60) == 1.0
    assert at(25) == pytest.approx(0.5, abs=0.01) and at(65) == pytest.approx(0.5, abs=0.01)
    assert at(19.9) == at(70.1) == 0.0
    wide = depthmask.between(SCALE, 30.0, 60.0, 100.0)[0]
    assert (wide >= a).all() and wide[0] > 0.0


def test_an_end_of_the_scale_does_not_fade() -> None:
    assert (depthmask.between(SCALE, 0.0, 40.0, 100.0)[0, :400] == 1.0).all()
    assert (depthmask.between(SCALE, 60.0, 100.0, 100.0)[0, 601:] == 1.0).all()


def test_no_feather_is_still_no_staircase() -> None:
    a = depthmask.between(SCALE, 30.0, 60.0, 0.0)[0]
    part = (a > 0.0) & (a < 1.0)
    assert part.any() and part.sum() <= 20


def test_the_mask_on_a_grid() -> None:
    far = np.zeros((37, 55), np.float32)
    far[:, 28:] = 80.0
    a = depthmask.alpha(far, 50.0, 100.0, 0.0, (550, 370))
    assert a.shape == (370, 550) and (a[:, :260] == 0).all() and (a[:, 300:] == 1).all()


@pytest.mark.parametrize("size, seen", [((2048, 1365), (784, 518)), ((1365, 2048), (518, 784)), ((2048, 2048), (518, 518)),
                                        ((4000, 500), (1540, 196))])
def test_the_size_the_network_is_shown_a_photo_at(size, seen) -> None:
    got = depthmask._seen(size[1], size[0])
    assert got == seen and all(v % 14 == 0 for v in got)


needs_model = pytest.mark.skipif(not depthmask.is_ready(), reason="the depth model is not downloaded")


@needs_model
def test_what_stands_on_the_floor_is_nearer_than_the_wall_behind_it() -> None:
    w, h = 900, 600
    img = np.zeros((h, w, 3), np.float32)
    img[:] = (170, 165, 155)
    img[330:] = np.linspace(95, 150, h - 330)[:, None, None] * np.array([1.0, 0.85, 0.65])
    for x in range(-900, 1900, 130):                    # boards running to a point behind the wall
        cv2.line(img, (450 + (x - 450) // 6, 330), (x, h), (70, 55, 40), 2, cv2.LINE_AA)
    y, x = np.indices((h, w))
    ball = np.hypot(x - 300, y - 430) < 110
    img[ball] = (np.array([215, 80, 60]) * (1.2 - np.hypot(x - 265, y - 385)[..., None] / 260))[ball]
    rgb = np.clip(img + np.random.default_rng(1).normal(0, 1.5, img.shape), 0, 255).astype(np.uint8)
    far = depthmask.read(rgb)
    assert far.dtype == np.float32 and far.shape == (518, 784) and np.isfinite(far).all()
    k = far.shape[0] / h
    at = lambda px, py: float(np.median(far[int(py * k) - 6:int(py * k) + 6, int(px * k) - 6:int(px * k) + 6]))
    assert at(300, 430) + 15 < at(300, 200) and at(700, 590) + 15 < at(700, 345)
    assert np.array_equal(depthmask.read(rgb), far)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
