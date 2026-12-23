"""The basic tone sliders of process version 4: what a RAW holds past white, and
Highlights and Shadows by area.

    uv run pytest tests/test_tones.py
"""
from __future__ import annotations

import gc
import io
import json
import threading
import time

import cv2
import numpy as np
import pytest
import rawfile
from fastapi.testclient import TestClient
from PIL import Image

from pickapicka import db, editing, raw, server, srgb, tones

PV = editing.PROCESS_VERSION


def _codes(light: np.ndarray) -> np.ndarray:
    """A frame of codes holding linear light, past white too."""
    light = np.asarray(light, np.float32)
    return np.rint(np.where(light > 1.0, srgb.over_codes(light), srgb.from_linear(light) * srgb.WHITE)).astype(np.uint16)


def _grey(level: int, h: int = 120, w: int = 180) -> np.ndarray:
    return np.full((h, w, 3), level, np.uint8)


def _render(frame: np.ndarray, **edit) -> np.ndarray:
    return editing.render(frame, {"pv": PV, **edit}, faces=[])


# ----- the sliders on their own ---------------------------------------------

def test_highlights_darkens_light_tones_and_leaves_white_white() -> None:
    mid, light, white = (int(_render(_grey(v), highlights=-100)[60, 90, 0]) for v in (117, 215, 255))
    assert mid == 117 and 180 < light < 200 and white >= 240
    old = int(editing.render(_grey(255), {"pv": 3, "highlights": -100})[60, 90, 0])
    assert old < 135       # what version 3 made of white


def test_shadows_lifts_dark_tones_and_leaves_black_black() -> None:
    black, dark, light = (int(_render(_grey(v), shadows=100)[60, 90, 0]) for v in (0, 40, 200))
    assert black == 0 and dark > 70 and light == 200
    assert _render(_grey(40), shadows=-100)[60, 90, 0] < 30


@pytest.mark.parametrize("highlights", [-1.0, -0.5, 0.5, 1.0])
@pytest.mark.parametrize("shadows", [-1.0, 0.0, 1.0])
@pytest.mark.parametrize("top", [0.0, 0.75, 1.75, 4.75])
def test_a_brighter_area_never_ends_up_darker(highlights, shadows, top) -> None:
    areas = np.linspace(-12.0, top, 4000)
    out = areas + tones.area_gain(areas, highlights, shadows, top)
    assert np.diff(out).min() > 0
    if highlights < 0:
        assert out[-1] <= 0 or highlights > -1.0       # at -100 all of it is in the picture


@pytest.mark.parametrize("edit", [{"whites": 100}, {"whites": -100}, {"blacks": 100}, {"blacks": -100},
                                  {"contrast": 100}, {"contrast": -100},
                                  {"whites": -100, "blacks": 100, "contrast": -100}],
                         ids=lambda e: "+".join(f"{k}{v}" for k, v in e.items()))
def test_no_slider_turns_the_tones_over(edit) -> None:
    lut = editing._tone_lut(editing.normalize({"pv": PV, **edit}))
    assert np.diff(lut).min() >= 0 and lut[0] >= 0 and lut[-1] <= 1
    assert abs(lut[len(lut) // 2] - 0.5) < 0.01        # mid grey is where they turn


def test_contrast_ends_at_black_and_white() -> None:
    for v in (100, 40, -100):
        out = _render(np.concatenate([_grey(0), _grey(255)]), contrast=v)
        assert out.min() == 0 and out.max() == 255
    ramp = np.linspace(0, 255, 256).astype(np.uint8)[None, :, None].repeat(8, 0).repeat(3, 2)
    out = _render(ramp, contrast=60)[0, :, 0].astype(int)
    assert out[64] < 64 - 12 and out[192] > 192 + 12
    assert (out[250:] == 255).sum() <= 2               # nothing cut off on the way there


# ----- areas ----------------------------------------------------------------

def test_detail_in_a_bright_area_keeps_its_contrast() -> None:
    """Fine cloud on a light sky: down with it, as contrasty as it was."""
    yy, xx = np.mgrid[0:400, 0:600]
    stops = -0.5 + 0.12 * np.sin(xx / 3.0) * np.sin(yy / 3.0)
    frame = _codes(np.repeat((2.0 ** stops)[..., None], 3, axis=2))
    out = np.log2(srgb.to_linear(_render(frame, highlights=-100)[100:300, 150:450, 1] / 255.0))
    was = stops[100:300, 150:450]
    assert (out - was).mean() < -0.3
    assert out.std() == pytest.approx(was.std(), rel=0.08)


def test_no_halo_where_a_dark_thing_meets_a_bright_sky() -> None:
    frame = np.full((400, 600, 3), 2.0 ** -4.0)
    frame[:200] = 2.0 ** -0.3
    out = np.log2(srgb.to_linear(_render(_codes(frame), highlights=-100, shadows=60)[:, 300, 1] / 255.0))
    assert np.ptp(out[4:196]) < 0.12 and np.ptp(out[204:396]) < 0.12


def _busy(h: int = 700, w: int = 1000) -> np.ndarray:
    rng = np.random.default_rng(5)
    stops = cv2.GaussianBlur(rng.normal(0, 1, (h, w, 3)).astype(np.float32), (0, 0), 25) * 45 - 2.5
    return _codes(2.0 ** np.clip(stops + rng.normal(0, 0.1, (h, w, 1)), -9, 1.2))


@pytest.mark.parametrize("edit", [{"highlights": -100}, {"shadows": 80, "highlights": -40},
                                  {"masks": [{"type": "radial", "cx": 0.5, "cy": 0.5, "rx": 0.4, "ry": 0.4,
                                              "adj": {"highlights": -100, "exposure": -0.5}}]}],
                         ids=["highlights", "both", "layer"])
def test_a_window_is_a_piece_of_the_whole(edit) -> None:
    """Wherever it is cut: the areas are the whole photo's."""
    frame = _busy()
    h, w = frame.shape[:2]
    edit = {"pv": PV, **edit}
    whole = editing.render(frame, edit)
    pad = int(np.ceil(editing.effect_padding(edit, max(h, w))))
    for y, x, wh, ww in ((301, 417, 90, 130), (0, 703, 80, 160), (560, 5, 140, 211)):
        y0, x0, y1, x1 = max(0, y - pad), max(0, x - pad), min(h, y + wh + pad), min(w, x + ww + pad)
        part = editing.render(frame[y0:y1, x0:x1], edit, roi=(x0 / w, y0 / h, (x1 - x0) / w, (y1 - y0) / h))
        a, b = part[y - y0:y - y0 + wh, x - x0:x - x0 + ww].astype(int), whole[y:y + wh, x:x + ww].astype(int)
        assert np.abs(a - b).max() <= 2 and np.abs(a - b).mean() < 0.2


def test_a_banded_export_is_the_whole_render() -> None:
    frame = cv2.resize(_busy(), (1800, 1260), interpolation=cv2.INTER_LINEAR)
    edit = {"pv": PV, "highlights": -80, "shadows": 40, "whites": -20}
    a, b = editing.render(frame, edit), editing.render_bands(frame, edit)
    assert np.abs(a.astype(int) - b).max() <= 1


def test_any_size_looks_the_same() -> None:
    frame = _busy()
    small = cv2.resize(frame, (500, 350), interpolation=cv2.INTER_AREA)
    edit = {"pv": PV, "highlights": -100, "shadows": 60}
    a = cv2.resize(editing.render(frame, edit), (500, 350), interpolation=cv2.INTER_AREA).astype(int)
    assert np.abs(a - editing.render(small, edit)).mean() < 2.0


# ----- past white -----------------------------------------------------------

def _two_whites() -> np.ndarray:
    """Two patches past white, a third of a stop apart, on mid grey."""
    light = np.full((200, 300, 3), 0.2)
    light[40:160, 40:130] = 1.2
    light[40:160, 170:260] = 1.5
    return _codes(light)


def _apart(out: np.ndarray) -> int:
    return int(out[100, 215, 1]) - int(out[100, 85, 1])


def test_what_is_past_white_shows_when_a_slider_brings_it_in() -> None:
    frame = _two_whites()
    for flat in ({}, {"exposure": 0.5}, {"contrast": 20, "saturation": 10}):
        assert _apart(_render(frame, **flat)) == 0
    assert _apart(_render(frame, highlights=-100)) >= 8
    assert _apart(_render(frame, exposure=-1.0)) >= 15
    assert _apart(_render(frame, whites=-100)) >= 8
    # Once it is all in, nothing is left at white.
    assert _render(frame, highlights=-100).max() < 255


def test_a_layer_brings_it_back_under_itself_only() -> None:
    frame = _two_whites()
    layer = lambda **adj: {"masks": [{"type": "radial", "cx": 0.5, "cy": 0.5, "rx": 2.0, "ry": 2.0,
                                      "feather": 0, "adj": adj}]}
    assert _apart(_render(frame, **layer(highlights=-100))) >= 8
    assert _apart(_render(frame, **layer(exposure=-1.0))) >= 15
    assert _apart(_render(frame, **layer(exposure=1.0))) == 0
    left = {"masks": [{"type": "radial", "cx": 0.28, "cy": 0.5, "rx": 0.15, "ry": 0.4, "feather": 10,
                       "adj": {"exposure": -1.0}}]}
    out = _render(frame, **left)
    assert out[100, 85, 1] < 235 and out[100, 215, 1] == 255


def test_two_layers_do_not_bring_back_the_same_light_twice() -> None:
    frame = _two_whites()
    one = {"type": "radial", "cx": 0.5, "cy": 0.5, "rx": 2.0, "ry": 2.0, "feather": 0, "adj": {"exposure": -0.5}}
    twice = _render(frame, masks=[one, one])
    once = _render(frame, masks=[{**one, "adj": {"exposure": -1.0}}])
    assert np.abs(twice.astype(int) - once).max() <= 2


def test_a_look_keeps_what_is_past_white() -> None:
    from pickapicka import lut
    corners = [f"{r} {0.97 * g} {0.9 * b}" for b in (0, 1) for g in (0, 1) for r in (0, 1)]
    params = lut.params_from_cube(lut.parse_cube("LUT_3D_SIZE 2\n" + "\n".join(corners)), name="warm")
    key = lut.table_key(params)
    edit = {"pv": PV, "highlights": -100, "lut": {"key": key, "name": "warm", "amount": 100}}
    out = editing.render(_two_whites(), edit, luts={key: params})
    assert _apart(out) >= 8 and out[100, 85, 0] > out[100, 85, 2] + 10


def test_an_older_edit_sees_none_of_it() -> None:
    frame = _two_whites()
    for old in ({}, {"pv": 2}, {"pv": 3}):
        edit = {**old, "highlights": -40, "exposure": -0.3}
        assert np.array_equal(editing.render(frame, edit), editing.render(tones.split(frame)[0], edit))
        assert _apart(editing.render(frame, edit)) == 0


def test_a_blown_colour_fades_to_white_as_a_cameras_does() -> None:
    """Cut off in sRGB, a bright bluish white comes out cyan."""
    light = np.array([[0.75, 1.25, 1.5]], np.float32)
    left = tones.cut(light)[0]
    assert left.max() <= 1.0 and left[0] > 0.75 + 0.1
    grey = tones.cut(np.array([[1.7, 1.7, 1.7], [0.4, 0.4, 0.4]], np.float32))
    assert np.allclose(grey, [[1.0] * 3, [0.4] * 3], atol=1e-5)
    assert (np.linalg.inv(tones._FROM_CAMERA) > 0).all()       # so nothing under white is touched


def test_split_and_join_undo_each_other() -> None:
    light = np.random.default_rng(1).uniform(0.02, 2.5, (40, 60, 3)).astype(np.float32)
    frame = _codes(light)
    flat, over = tones.split(frame)
    assert flat.max() <= srgb.WHITE and over is not None
    assert np.abs(tones.join(srgb.to_float(flat), over).astype(int) - frame).max() <= 2
    dull = np.minimum(frame, srgb.WHITE)
    assert tones.split(dull)[0] is dull and tones.split(dull)[1] is None


# ----- in the app -----------------------------------------------------------

@pytest.fixture
def shoot(tmp_path):
    """A project of one RAW with a blown sky that has a cloud in it."""
    scene = np.full((600, 900, 3), 0.12)
    scene[:300] = 1.15
    scene[100:200, 300:600] = 1.55
    rawfile.bayer(tmp_path / "a.dng", cv2.GaussianBlur(scene, (0, 0), 1.0))
    data = db.init_db(tmp_path, "")
    data["photos"] = [{"rel_path": "a.dng", "scene": "(none)", "type": "raw", "width": 900, "height": 600}]
    (tmp_path / "picks.json").write_text(json.dumps(data), encoding="utf-8")
    app = server.create_app()
    app.state.ctx.ahead = False
    app.state.ctx.load_db(tmp_path / "picks.json")
    with TestClient(app) as client:
        yield client, app.state.ctx


def _picture(res) -> np.ndarray:
    assert res.status_code == 200, res.text
    return np.asarray(Image.open(io.BytesIO(res.content)))


def test_every_view_shows_the_recovered_sky_alike(shoot) -> None:
    client, ctx = shoot
    edit = {"pv": PV, "highlights": -100}
    ask = lambda e, **k: _picture(client.post("/api/edit/preview", json={"rel_path": "a.dng", "edit": e, **k}))
    fit, window = ask(edit), ask(edit, roi=[0.25, 0.1, 0.5, 0.5], out_w=450)
    ctx.photo_index["a.dng"]["edit"] = editing.normalize(edit)
    buf = io.BytesIO()
    server._bake_rendered(ctx, ctx.photo_index["a.dng"], "a.dng", buf, server.ExportSettings())
    full = np.asarray(Image.open(io.BytesIO(buf.getvalue()))).astype(int)
    viewer, tile = _picture(client.get("/img/a.dng")), _picture(client.get("/thumb/a.dng"))
    cloud = int(full[150, 450, 1]) - int(full[50, 450, 1])
    assert cloud >= 8 and full[150, 450, 1] < 254
    for name, got, part in (("fit", fit, full), ("viewer", viewer, full), ("tile", tile, full),
                            ("1:1", window, full[60:360, 225:675])):
        part = cv2.resize(part.astype(np.float32), got.shape[1::-1], interpolation=cv2.INTER_AREA)
        assert np.abs(got - part).mean() < 1.5, (name, np.abs(got - part).mean())


def test_a_tile_reads_the_raw_only_for_an_edit_that_shows_what_is_past_white(shoot, monkeypatch) -> None:
    client, ctx = shoot
    client.get("/thumb/a.dng")
    reads = []
    real = raw.decode_extended
    monkeypatch.setattr(raw, "decode_extended", lambda *a, **k: reads.append(1) or real(*a, **k))
    photo = ctx.photo_index["a.dng"]
    for edit, count in (({"contrast": 20}, 0), ({"highlights": -50}, 1), ({"highlights": -80}, 1),
                        ({"masks": [{"type": "radial", "adj": {"exposure": -1}}]}, 1)):
        photo["edit"] = editing.normalize({"pv": PV, **edit})
        _picture(client.get("/thumb/a.dng"))
        assert len(reads) == count, edit


def test_no_file_made_on_the_way_to_another_waits_for_it(tmp_path) -> None:
    """A tile's lock is held while the light past white is made under its own."""
    names = [tmp_path / f"{i}.jpg" for i in range(300)]
    for held in names[:3]:
        with server._cache_lock(held):
            gc.collect()
            for other in names:
                lock = server._cache_lock(other)
                free = lock.acquire(blocking=False)
                assert free == (other != held), (held.name, other.name)
                if free:
                    lock.release()
    del lock
    gc.collect()
    assert not [k for k in server._CACHE_LOCKS if k.startswith(str(tmp_path))], "locks nobody holds are kept"


def test_a_file_asked_for_twice_at_once_is_made_once(tmp_path) -> None:
    """The second to ask waits for the first and finds the file there."""
    made, start = [], threading.Barrier(6)

    def build() -> None:
        start.wait()
        with server._cache_lock(tmp_path / "a.jpg"):
            if not (tmp_path / "a.jpg").exists():
                time.sleep(0.05)
                made.append(1)
                (tmp_path / "a.jpg").touch()
    threads = [threading.Thread(target=build) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert made == [1]


def test_the_editor_opens_on_one_decode(shoot, monkeypatch) -> None:
    """The frame a new edit is made from is the one it opens on."""
    client, ctx = shoot
    reads = []
    for name in ("decode_raw", "decode_extended"):
        real = getattr(raw, name)
        monkeypatch.setattr(raw, name, lambda *a, _r=real, _n=name, **k: reads.append(_n) or _r(*a, **k))
    ctx.warm("a.dng")
    for edit in ({"pv": PV}, {"pv": PV, "exposure": 0.2}, {"pv": PV, "highlights": -30}):
        _picture(client.post("/api/edit/preview", json={"rel_path": "a.dng", "edit": edit}))
    assert reads == ["decode_extended"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
