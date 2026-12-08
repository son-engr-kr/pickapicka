"""The datasheet film stocks (film.emulsions), as the app applies them.

    uv run pytest tests/test_film_stocks.py

Each is a Kodak negative computed from its published curves by
tools/film_stocks/bake.py, which checks every table against the model and the
datasheets before writing it. These tests check what the app does with them:
mid grey stays put, greys stay in order, a print is punchier than a scan, the
curve and colour sliders give way to the stock, and an edit without one is
untouched.
"""
from __future__ import annotations

import numpy as np
import pytest

from pickapicka import editing, film

GREY = 118                       # encoded 0.461: linear 0.18
_TRADEMARKS = ("kodak", "portra", "gold", "ektar", "endura", "fuji")


def _film(emulsion: str, **kw) -> dict:
    """A stock as the film panel picks it: the curve and colour sliders at zero."""
    return {**film.DEFAULT_FILM, "enabled": True, "emulsion": emulsion,
            "contrast": 0, "crosstalk": 0, "warmth": 0, "split": 0,
            "grain": 0, "halation": 0, **kw}


def _render(src: np.ndarray, f: dict, **kw) -> np.ndarray:
    return editing.render(src, {"pv": editing.PROCESS_VERSION, "film": f},
                          meta={"file": "s"}, faces=[], **kw).astype(np.float32)


def test_each_stock_ships_as_a_scan_and_a_print_under_a_neutral_name() -> None:
    em = film.emulsions()
    assert len(em) >= 10
    for i, e in em.items():
        assert not any(t in e["name"].lower() for t in _TRADEMARKS), e["name"]
        assert e["source"].startswith("From the published curves of"), e["source"]
        if not i.endswith("-print"):
            assert f"{i}-print" in em, f"{i} has no print"


@pytest.mark.parametrize("emulsion", list(film.emulsions()))
def test_mid_grey_stays_and_greys_stay_in_order(emulsion: str) -> None:
    flat = np.full((8, 8, 3), GREY, np.uint8)
    out = _render(flat, _film(emulsion))[0, 0]
    assert np.abs(out - GREY).max() <= 1, f"mid grey moved to {out}"
    ramp = np.repeat(np.linspace(0, 255, 256, dtype=np.uint8)[None, :, None], 3, axis=2)
    y = _render(ramp, _film(emulsion))[0] @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    assert np.all(np.diff(y) >= -0.6), "a darker grey came out lighter"


@pytest.mark.parametrize("base", [i for i in film.emulsions() if not i.endswith("-print")])
def test_a_print_is_punchier_than_its_scan(base: str) -> None:
    ramp = np.repeat(np.array([[40, GREY, 220]], np.uint8)[..., None], 3, axis=2)
    scan = _render(ramp, _film(base)).mean(axis=2)[0]
    prnt = _render(ramp, _film(f"{base}-print")).mean(axis=2)[0]
    assert prnt[0] < scan[0] and prnt[2] > scan[2] - 2, (scan, prnt)


def test_the_curve_and_colour_sliders_add_to_a_stock_from_zero() -> None:
    src = np.random.default_rng(3).integers(0, 256, (40, 60, 3)).astype(np.uint8)
    alone = _render(src, _film("natural-400"))
    table = film._apply_emulsion(src.astype(np.float32) / 255, "natural-400")
    assert np.abs(alone - np.round(table * 255)).max() <= 1, "zero sliders moved the stock"
    # Toe, shoulder and crossover only shape what Curve and Crosstalk do.
    assert np.array_equal(alone, _render(src, _film("natural-400", toe=90, shoulder=10, split=60)))
    flat = np.full((8, 8, 3), GREY, np.uint8)
    for kw in ({"contrast": 80}, {"crosstalk": 80, "split": 40}, {"warmth": 60}):
        assert not np.array_equal(alone, _render(src, _film("natural-400", **kw))), kw
    curved = _render(src, _film("natural-400", contrast=80))
    assert curved.std() > alone.std(), "Curve added no contrast"
    assert np.abs(_render(flat, _film("natural-400", contrast=80))[0, 0] - GREY).max() <= 1


def test_strength_blends_a_stock_with_the_photo() -> None:
    src = np.random.default_rng(4).integers(0, 256, (40, 60, 3)).astype(np.uint8)
    full = _render(src, _film("vivid-100-print"))
    half = _render(src, _film("vivid-100-print", strength=50))
    assert np.abs(half - (full + src) / 2).max() <= 1.5


def test_a_window_is_that_part_of_the_whole_render() -> None:
    src = np.random.default_rng(5).integers(0, 256, (300, 400, 3)).astype(np.uint8)
    f = _film("everyday-200", grain=60, halation=40)
    full = _render(src, f)
    x0, y0, w, h = 120, 80, 160, 120
    pad = int(round(editing.effect_padding({"film": f}, 400))) + 2
    ax0, ay0 = max(0, x0 - pad), max(0, y0 - pad)
    ax1, ay1 = min(400, x0 + w + pad), min(300, y0 + h + pad)
    win = _render(src[ay0:ay1, ax0:ax1], f,
                  roi=(ax0 / 400, ay0 / 300, (ax1 - ax0) / 400, (ay1 - ay0) / 300), frame_size=None)
    d = np.abs(win[y0 - ay0:y0 - ay0 + h, x0 - ax0:x0 - ax0 + w] - full[y0:y0 + h, x0:x0 + w])
    assert d.max() <= 2 and d.mean() < 0.1, (d.max(), d.mean())


def test_an_edit_without_a_stock_is_untouched_and_an_unknown_one_refused() -> None:
    assert film.normalize({"enabled": True, "grain": 30})["emulsion"] == ""
    assert not film.is_neutral({"enabled": True, "emulsion": "natural-160",
                                "contrast": 0, "crosstalk": 0, "warmth": 0, "split": 0,
                                "halation": 0, "grain": 0})
    with pytest.raises(AssertionError):
        film.normalize({"enabled": True, "emulsion": "no-such-film"})


def _grain_diff(emulsion: str, level: float, seed: int = 11, **kw) -> np.ndarray:
    """What grain adds to a flat grey, (n, 3) encoded, as a 1:1 view of a
    large frame sees it."""
    flat = np.full((256, 256, 3), level, np.float32)
    roi = (0.5, 0.5, 256 / 6000, 256 / 4000)
    f = _film(emulsion, **{"grain": 60, "grain_tone": 0, **kw})
    out = film.apply_film(flat, f, roi, seed=seed, pv=editing.PROCESS_VERSION)
    clean = film.apply_film(flat, {**f, "grain": 0}, roi, seed=seed, pv=editing.PROCESS_VERSION)
    return (out - clean).reshape(-1, 3)


def _grain_at(emulsion: str, level: float, **kw) -> np.ndarray:
    """Per-channel grain, x255."""
    return _grain_diff(emulsion, level, **kw).std(axis=0) * 255


def test_a_stock_grains_its_negative_by_layer_and_by_stock() -> None:
    # The blue record is the coarsest, as on every VISION3 sheet.
    r, g, b = _grain_at("natural-400", 0.46, grain_color=100)
    assert b > 1.8 * g and 0.6 * g < r < 1.2 * g, (r, g, b)
    # Finer stocks grain less: Print Grain Index 38 (Vivid 100) against 70 (Natural 800).
    assert _grain_at("vivid-100", 0.46)[1] < 0.6 * _grain_at("natural-800", 0.46)[1]


def test_scan_and_print_show_the_grain_through_their_own_slope() -> None:
    scan = [_grain_at("natural-400", v)[1] for v in (0.03, 0.46, 0.88)]
    prnt = [_grain_at("natural-400-print", v)[1] for v in (0.03, 0.46, 0.97)]
    assert scan[0] > 0.5, "a scan keeps some grain in the blacks"
    assert scan[2] > scan[1], "a scan's grain keeps on into the highlights"
    assert prnt[1] > 3 * prnt[2] and prnt[1] > 10 * prnt[0], \
        f"a print's grain fades towards paper white and black: {prnt}"


def test_each_stock_says_where_its_grain_comes_from() -> None:
    for i, e in film.emulsions().items():
        assert "as a stand-in" in e["source"] and "Print Grain Index" in e["source"], i


@pytest.mark.parametrize("emulsion", ["natural-400", "natural-800-print"])
def test_a_stocks_grain_adds_no_cast(emulsion: str) -> None:
    # Added whole, the curve's bend made strong grain a cast (a third of its
    # own spread in a print's blue at 100). What it adds now leans only as its
    # own pattern does, whatever the strength (the display's clip at black
    # and white is left out: it is not the grain's).
    flat = np.full((256, 256, 3), 0.3, np.float32)
    roi = (0.5, 0.5, 256 / 6000, 256 / 4000)
    clean = film._apply_emulsion(flat, emulsion)
    lean = []
    for g in (25, 90):
        f = _film(emulsion, grain=g, grain_tone=0)
        d = film._apply_density_grain(clean, flat, f, roi, 6000, 4000, 11, None) - clean
        lean.append(d.reshape(-1, 3).mean(axis=0) / d.reshape(-1, 3).std(axis=0))
    assert np.abs(lean[0] - lean[1]).max() < 0.005, lean
