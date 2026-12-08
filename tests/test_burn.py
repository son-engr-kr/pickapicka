"""The Burn effect: a light leak laid where a layer is, or placed on the whole photo.

    uv run pytest tests/test_burn.py

Light leaking onto film is recorded by the red-sensitive layer first, so a
faint leak is red, a stronger one orange, and its core burns towards a yellow
white. It saturates rather than clipping, and its haze carries past the stroke.
"""
from __future__ import annotations

import numpy as np
import pytest

from pickapicka import editing

GREY = 90


def _layer(burn: float, color: float = 0.0) -> dict:
    return {"type": "radial", "cx": 0.5, "cy": 0.5, "rx": 0.12, "ry": 0.12, "feather": 60,
            "adj": {"burn": burn, "burn_color": color}}


def _render(edit: dict, src: np.ndarray | None = None, whole: np.ndarray | None = None,
            **kw) -> np.ndarray:
    """`src` is the pixels to render; `whole` the whole ungraded photo they
    come from, which a Burn on the whole photo is placed from (`src` itself
    when it is the whole photo)."""
    img = src if src is not None else np.full((300, 400, 3), GREY, np.uint8)
    return editing.render(img, {"pv": editing.PROCESS_VERSION, **edit},
                          src=whole if whole is not None else img, **kw).astype(np.float32)


def test_a_burn_is_red_at_the_edge_and_burns_yellow_at_the_core() -> None:
    out = _render({"masks": [_layer(100)]})
    core = out[150, 200]
    edge = out[150, 200 + 60]          # past the feathered edge, in the haze
    assert core.min() > GREY and edge[0] > GREY + 3, (core, edge)
    hue = lambda px: (px[1] - GREY) / max(px[0] - GREY, 1e-6)   # green added per red
    assert hue(edge) < 0.35 < hue(core), (edge, core)
    assert out.max() < 255, "light added to light must saturate, not clip"


def test_the_colour_slider_keeps_it_red_or_runs_to_yellow() -> None:
    red = _render({"masks": [_layer(80, -100)]})[150, 200]
    yellow = _render({"masks": [_layer(80, 100)]})[150, 200]
    g = lambda px: (px[1] - GREY) / (px[0] - GREY)
    assert g(red) < g(yellow), (red, yellow)


def test_burn_needs_the_layer_and_does_nothing_at_zero() -> None:
    assert editing.is_neutral({"masks": [_layer(0, 50)]}), "the colour alone is a setting"
    assert not editing.is_neutral({"masks": [_layer(30)]})


def test_a_window_shows_the_full_render_of_a_burn() -> None:
    src = np.random.default_rng(9).integers(0, 256, (600, 800, 3)).astype(np.uint8)
    edit = {"masks": [_layer(90)]}
    full = _render(edit, src)
    px0, py0, pw, ph = 330, 210, 260, 180
    pad = int(round(editing.effect_padding(edit, 800))) + 2
    ax0, ay0 = max(0, px0 - pad), max(0, py0 - pad)
    ax1, ay1 = min(800, px0 + pw + pad), min(600, py0 + ph + pad)
    win = _render(edit, src[ay0:ay1, ax0:ax1],
                  roi=(ax0 / 800, ay0 / 600, (ax1 - ax0) / 800, (ay1 - ay0) / 600),
                  frame_size=None)
    got = win[py0 - ay0:py0 - ay0 + ph, px0 - ax0:px0 - ax0 + pw]
    d = np.abs(got - full[py0:py0 + ph, px0:px0 + pw])
    # The haze blurs at reduced resolution, as glow does: a level is the bound.
    assert d.max() <= 2 and d.mean() < 0.1, (d.max(), d.mean())


def _leak(shape: tuple[int, int], variant: int, bright: np.ndarray | None = None) -> np.ndarray:
    grid = bright if bright is not None else np.zeros((36, 48), np.float32)
    return editing._burn_leak(shape, (0.0, 0.0, 1.0, 1.0), 7, variant, grid)


def test_on_the_whole_photo_each_photo_has_its_own_leak() -> None:
    seen = set()
    for name in ("a.jpg", "b.jpg", "c.jpg", "d.jpg"):
        out = _render({"burn": 60}, meta={"file": name})
        assert out[..., 0].max() > GREY + 30, name
        seen.add(out.tobytes())
    assert len(seen) == 4, "two photos had the same leak"
    with pytest.raises(AssertionError):
        editing.render(np.full((30, 40, 3), GREY, np.uint8), {"pv": editing.PROCESS_VERSION, "burn": 60})
    assert editing.reads_src({"burn": 60}) and not editing.reads_src({"burn": 0})


@pytest.mark.parametrize("shape", [(300, 400), (400, 300)])
def test_a_leak_comes_in_from_a_short_edge_or_crosses_the_frame(shape: tuple[int, int]) -> None:
    """Light gets in at the gap between frames: in from a short edge, or as a
    band parallel to the short edges, from one long edge to the other."""
    kinds = set()
    for v in range(40):
        a = _leak(shape, v)
        if shape[0] > shape[1]:
            a = a.T                         # the film along the columns
        edge = max(a[:, :6].max(), a[:, -6:].max()) > 0.5
        band = a[0].max() > 0.2 and a[-1].max() > 0.2 and a.max() > 0.8   # it may tilt
        assert edge or band, v
        kinds.add((edge, band))
    assert {(True, False), (False, True)} <= kinds, kinds


def test_a_bright_part_draws_the_leak() -> None:
    bright = np.zeros((36, 48), np.float32)
    bright[:, 36:46] = 1.0                  # a lit window on the right
    near = far = 0.0
    for v in range(60):
        a = _leak((300, 400), v, bright)
        near, far = near + a[:, 260:].mean(), far + a[:, :140].mean()
    assert near > 1.5 * far, (near, far)


def test_the_shape_slider_picks_another_leak_and_a_layer_has_none() -> None:
    a = _render({"burn": 60, "burn_shape": 0}, meta={"file": "a.jpg"})
    assert np.array_equal(a, _render({"burn": 60, "burn_shape": 0}, meta={"file": "a.jpg"}))
    assert not np.array_equal(a, _render({"burn": 60, "burn_shape": 1}, meta={"file": "a.jpg"}))
    assert "burn_shape" not in editing.LOCAL_KEYS, "on a layer the brush says where"


def test_a_window_of_a_whole_photo_burn_is_that_part_of_it() -> None:
    src = np.random.default_rng(10).integers(0, 256, (600, 800, 3)).astype(np.uint8)
    edit = {"burn": 70}
    full = _render(edit, src)
    # A window where the leak is.
    pw, ph = 260, 200
    cy, cx = np.unravel_index(np.argmax(np.abs(full - src).sum(axis=2)), src.shape[:2])
    px0, py0 = int(np.clip(cx - pw // 2, 0, 800 - pw)), int(np.clip(cy - ph // 2, 0, 600 - ph))
    assert np.abs(full[py0:py0 + ph, px0:px0 + pw] - src[py0:py0 + ph, px0:px0 + pw]).max() > 30
    pad = int(round(editing.effect_padding(edit, 800))) + 2
    ax0, ay0 = max(0, px0 - pad), max(0, py0 - pad)
    ax1, ay1 = min(800, px0 + pw + pad), min(600, py0 + ph + pad)
    win = _render(edit, src[ay0:ay1, ax0:ax1], whole=src,
                  roi=(ax0 / 800, ay0 / 600, (ax1 - ax0) / 800, (ay1 - ay0) / 600),
                  frame_size=None)
    d = np.abs(win[py0 - ay0:py0 - ay0 + ph, px0 - ax0:px0 - ax0 + pw] - full[py0:py0 + ph, px0:px0 + pw])
    assert d.max() <= 2 and d.mean() < 0.1, (d.max(), d.mean())
