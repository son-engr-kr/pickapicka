"""The Burn effect: a light leak laid where a layer is.

    uv run pytest tests/test_burn.py

Light leaking onto film is recorded by the red-sensitive layer first, so a
faint leak is red, a stronger one orange, and its core burns towards a yellow
white. It saturates rather than clipping, and its haze carries past the stroke.
"""
from __future__ import annotations

import numpy as np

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


def test_on_the_whole_photo_each_photo_has_its_own_leak_from_a_short_edge() -> None:
    seen = set()
    for name in ("a.jpg", "b.jpg", "c.jpg", "d.jpg"):
        out = _render({"burn": 60}, meta={"file": name})
        assert max(out[:, :4, 0].max(), out[:, -4:, 0].max()) > GREY + 30, name
        assert abs(out[150, 200] - GREY).max() <= 2, "the middle of the frame should stay clean"
        assert abs(out[:4, 170:230] - GREY).max() <= 2, "a long side is not where the film was open"
        seen.add(out.tobytes())
    assert len(seen) == 4, "two photos had the same leak"
    tall = _render({"burn": 60}, np.full((400, 300, 3), GREY, np.uint8), meta={"file": "a.jpg"})
    assert max(tall[:4, :, 0].max(), tall[-4:, :, 0].max()) > GREY + 30
    assert abs(tall[170:230, :4] - GREY).max() <= 2


def test_the_shape_slider_picks_another_leak_and_a_layer_has_none() -> None:
    a = _render({"burn": 60, "burn_shape": 0}, meta={"file": "a.jpg"})
    assert np.array_equal(a, _render({"burn": 60, "burn_shape": 0}, meta={"file": "a.jpg"}))
    assert not np.array_equal(a, _render({"burn": 60, "burn_shape": 1}, meta={"file": "a.jpg"}))
    assert "burn_shape" not in editing.LOCAL_KEYS, "on a layer the brush says where"


def test_a_window_of_a_whole_photo_burn_is_that_part_of_it() -> None:
    src = np.random.default_rng(10).integers(0, 256, (600, 800, 3)).astype(np.uint8)
    edit = {"burn": 70}
    full = _render(edit, src)
    assert np.abs(full[100:300, 520:780] - src[100:300, 520:780]).max() > 30, "no leak in the window"
    px0, py0, pw, ph = 520, 100, 260, 200
    pad = int(round(editing.effect_padding(edit, 800))) + 2
    ax0, ay0 = max(0, px0 - pad), max(0, py0 - pad)
    ax1, ay1 = min(800, px0 + pw + pad), min(600, py0 + ph + pad)
    win = _render(edit, src[ay0:ay1, ax0:ax1],
                  roi=(ax0 / 800, ay0 / 600, (ax1 - ax0) / 800, (ay1 - ay0) / 600),
                  frame_size=None)
    d = np.abs(win[py0 - ay0:py0 - ay0 + ph, px0 - ax0:px0 - ax0 + pw] - full[py0:py0 + ph, px0:px0 + pw])
    assert d.max() <= 2 and d.mean() < 0.1, (d.max(), d.mean())
