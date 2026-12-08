"""The Burn effect: a light leak laid where a layer is, or drawn on the whole photo by its sliders.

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


def _render(edit: dict, src: np.ndarray | None = None, **kw) -> np.ndarray:
    img = src if src is not None else np.full((300, 400, 3), GREY, np.uint8)
    return editing.render(img, {"pv": editing.PROCESS_VERSION, **edit}, **kw).astype(np.float32)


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


def _leak(**kw) -> np.ndarray:
    e = editing.normalize({"burn": 60, "burn_ragged": 0, **kw})
    return editing._burn_leak((300, 400), (0.0, 0.0, 1.0, 1.0), 7, e)


def test_the_default_leak_comes_down_the_right_side() -> None:
    out = _render({"burn": 60})
    assert out[150, 340, 0] > GREY + 30, "no leak where it is set"
    assert abs(out[150, 60] - GREY).max() <= 2, "the far side should stay clean"
    assert editing.normalize({"burn_x": 200})["burn_x"] == 100


def test_length_turns_an_island_into_a_streak_and_angle_turns_it() -> None:
    island = _leak(burn_x=50, burn_y=50, burn_size=30, burn_length=0)
    lit = island > 0.05
    rows, cols = np.nonzero(lit)
    assert island[150, 200] > 0.9 and not lit[0].any() and not lit[:, 0].any()
    assert abs(np.ptp(rows) - np.ptp(cols)) <= 4, "an island at no length is round"
    down = _leak(burn_x=50, burn_y=50, burn_size=10, burn_length=100, burn_angle=0)
    assert down[0, 200] > 0.3 and down[-1, 200] > 0.3 and down[150, 20] < 0.01
    side = _leak(burn_x=50, burn_y=50, burn_size=10, burn_length=100, burn_angle=90)
    assert side[150, 0] > 0.3 and side[150, -1] > 0.3 and side[10, 200] < 0.01


@pytest.mark.parametrize("size", [0, 40, 100])
def test_at_an_end_it_comes_in_from_that_edge(size: int) -> None:
    a = _leak(burn_x=0, burn_y=50, burn_length=40, burn_size=size)
    assert a[150, 0] > 0.1 and a[150, 0] == a[150].max() and a[150, 200:].max() < 0.01


def test_softness_spreads_it_and_ragged_tears_it() -> None:
    crisp, soft = (_leak(burn_x=50, burn_y=50, burn_size=30, burn_length=0, burn_soft=v)
                   for v in (0, 100))
    assert (crisp > 0.5).sum() > (soft > 0.5).sum(), "a crisp leak is solid to its edge"
    smooth = _leak(burn_x=50, burn_y=50, burn_size=30, burn_length=0)
    assert np.abs(smooth - smooth[::-1, ::-1]).max() < 0.02, "a smooth island is symmetric"
    torn = [_leak(burn_x=50, burn_y=50, burn_size=30, burn_length=0, burn_ragged=100,
                  burn_shape=v) for v in (0, 1)]
    assert np.abs(torn[0] - torn[0][::-1, ::-1]).max() > 0.1, "a ragged edge is torn"
    assert not np.array_equal(torn[0], torn[1]), "variation picks other tears"


def test_a_layer_has_none_of_the_leak_sliders() -> None:
    for k in ("burn_x", "burn_y", "burn_size", "burn_length", "burn_angle", "burn_soft",
              "burn_ragged", "burn_shape"):
        assert k not in editing.LOCAL_KEYS, k


def test_shuffle_draws_the_leak_towards_a_bright_part() -> None:
    src = np.full((300, 400, 3), 30, np.uint8)
    src[:, 300:360] = 250                   # a lit window on the right
    rng = np.random.default_rng(3)
    picks = [editing.suggest_leak(src, rng) for _ in range(200)]
    for leak in picks:
        e = editing.normalize({"burn": 60, **leak})
        assert all(e[k] == v for k, v in leak.items()), "a value out of its slider's range"
    right = sum(1 for l in picks if l["burn_x"] > 50)
    assert right > 0.65 * len(picks), right


@pytest.mark.parametrize("kw", [{}, {"burn_x": 30, "burn_y": 60, "burn_length": 0, "burn_size": 50,
                                    "burn_soft": 100, "burn_ragged": 80, "burn_shape": 4}])
def test_a_window_of_a_whole_photo_burn_is_that_part_of_it(kw: dict) -> None:
    src = np.random.default_rng(10).integers(0, 256, (600, 800, 3)).astype(np.uint8)
    edit = {"burn": 70, **kw}
    full = _render(edit, src)
    # A window where the leak is.
    pw, ph = 260, 200
    cy, cx = np.unravel_index(np.argmax(np.abs(full - src).sum(axis=2)), src.shape[:2])
    px0, py0 = int(np.clip(cx - pw // 2, 0, 800 - pw)), int(np.clip(cy - ph // 2, 0, 600 - ph))
    assert np.abs(full[py0:py0 + ph, px0:px0 + pw] - src[py0:py0 + ph, px0:px0 + pw]).max() > 30
    pad = int(round(editing.effect_padding(edit, 800))) + 2
    ax0, ay0 = max(0, px0 - pad), max(0, py0 - pad)
    ax1, ay1 = min(800, px0 + pw + pad), min(600, py0 + ph + pad)
    win = _render(edit, src[ay0:ay1, ax0:ax1],
                  roi=(ax0 / 800, ay0 / 600, (ax1 - ax0) / 800, (ay1 - ay0) / 600),
                  frame_size=None)
    d = np.abs(win[py0 - ay0:py0 - ay0 + ph, px0 - ax0:px0 - ax0 + pw] - full[py0:py0 + ph, px0:px0 + pw])
    assert d.max() <= 2 and d.mean() < 0.1, (d.max(), d.mean())
