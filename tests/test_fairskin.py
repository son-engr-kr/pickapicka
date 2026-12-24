"""The fair skin guide's sliders, worked out from the photo.

    uv run pytest tests/test_fairskin.py

The photo is made up: a patch of skin on a dark wall, under a light whose colour and
strength are known. Stand-ins say where the skin is, so no model is needed.
"""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image
from fastapi import HTTPException

from pickapicka import db, editing, fairskin, portrait, segment, server, srgb
from pickapicka.scorer import run_scoring

H, W = 200, 300
FACE = np.s_[60:140, 110:190]
SKIN, WALL = np.array([0.42, 0.26, 0.19]), np.array([0.10, 0.11, 0.12])      # linear light
LAMP = np.array([1.0, 0.86, 0.50])


def _photo(light) -> np.ndarray:
    lit = np.broadcast_to(WALL, (H, W, 3)).copy()
    lit[FACE] = SKIN
    return np.round(srgb.from_linear(np.clip(lit * light, 0, 1).astype(np.float32)) * 255).astype(np.uint8)


def _skin() -> np.ndarray:
    on = np.zeros((H, W), np.float32)
    on[FACE] = 1.0
    return on


def _render(photo):
    return lambda e: editing.render(photo, e, auto={"skin": _skin()}, optics=False, faces=[])


def _colour(photo, edit) -> tuple[float, float, float]:
    e = {**editing.normalize(edit), "portrait": None}
    return fairskin._skin_colour(_render(photo)(e), _skin() > 0.5)


def _new(**values):
    return editing.normalize({"pv": editing.PROCESS_VERSION, **values})


def _fit(photo, edit=None):
    return fairskin.fit(edit or _new(), _skin(), _render(photo))


def test_a_dim_face_under_a_lamp_comes_out_bright_and_without_the_yellow():
    photo = _photo(LAMP * 0.35)
    light, chroma, hue = _colour(photo, _new())
    assert light < 42 and hue > 65                                    # dim, and yellow
    got = _fit(photo)
    adj = got.edit["masks"][got.layer]["adj"]
    light, chroma, hue = _colour(photo, got.edit)
    assert abs(light - fairskin.LIGHT) < 2.5 and abs(hue - fairskin.HUE) < 6 and 16 < chroma < 32
    assert got.edit["exposure"] > 0.5 and adj["temp"] < 0 < adj["tint"]
    assert (got.edit["temp"], got.edit["tint"]) == (0, 0)             # the room keeps its light
    assert got.edit["portrait"]["smooth"] == fairskin.SMOOTH and not got.coloured


def test_cooling_alone_is_what_makes_skin_green():
    """Why Tint is moved too: this was the guide's only advice."""
    photo = _photo(LAMP * 0.35)
    cooled = fairskin.new_layer()
    cooled["adj"].update(contrast=0, saturation=0, temp=-55)
    was, now = _colour(photo, _new()), _colour(photo, _new(masks=[cooled]))
    assert now[0] < was[0] and now[2] > was[2] + 3


def test_a_face_that_is_bright_already_is_not_brightened():
    photo = _photo(1.3)
    assert _colour(photo, _new())[0] > fairskin.LIGHT - 1
    got = _fit(photo, _new(exposure=0.1))
    assert got.edit["exposure"] == 0.1 and got.edit["masks"][got.layer]["adj"]["exposure"] <= 0.2


def test_the_rest_of_the_edit_stays_and_the_skin_layer_there_is_is_used():
    old = fairskin.new_layer()
    old["adj"].update(temp=-55, tint=2, clarity=-20)
    edit = _new(vibrance=12, masks=[{"type": "radial", "adj": {"exposure": 0.4}}, old],
                portrait={"smooth": 70, "eyes": 20})
    kept = editing.normalize(edit)
    got = _fit(_photo(LAMP * 0.35), edit)
    assert got.layer == 1 and len(got.edit["masks"]) == 2
    assert got.edit["masks"][0] == kept["masks"][0]
    assert got.edit["masks"][1]["adj"]["clarity"] == -20 and got.edit["masks"][1]["adj"]["tint"] > 2
    assert got.edit["vibrance"] == 12
    assert got.edit["portrait"]["smooth"] == 70 and got.edit["portrait"]["eyes"] == 20
    assert editing.normalize(edit) == kept                            # what was handed in is as it was


def test_exposure_stops_before_the_frame_burns_out():
    photo = _photo(LAMP * 0.2)
    photo[:, :60] = 190                                               # a window, a fifth of the frame
    got = _fit(photo)
    assert got.edit["exposure"] < _fit(_photo(LAMP * 0.2)).edit["exposure"]
    before, after = (_render(photo)({**editing.normalize(e), "portrait": None, "masks": []}).max(axis=2) >= 250
                     for e in (_new(), got.edit))
    assert after.mean() - before.mean() <= fairskin._BURN_MORE


@pytest.mark.parametrize("light, moved", [((0.05, 0.4, 0.9), False), ((1.0, 0.05, 0.03), None)])
def test_light_too_coloured_to_take_out_is_said(light, moved):
    got = _fit(_photo(np.array(light)))
    adj = got.edit["masks"][got.layer]["adj"]
    assert got.coloured
    if moved is False:
        assert (adj["temp"], adj["tint"]) == (0, 0)


def test_too_little_skin_to_measure():
    assert fairskin.fit(_new(), np.zeros((H, W), np.float32), _render(_photo(1.0))) is None


@pytest.fixture
def opened(tmp_path, monkeypatch):
    """A project of the dim photo, larger; whether there is a face in it."""
    photos, proj = tmp_path / "shoot", tmp_path / "proj"
    photos.mkdir()
    Image.fromarray(_photo(LAMP * 0.35)).resize((W * 4, H * 4)).save(photos / "a.png")
    (proj / ".cache").mkdir(parents=True)
    run_scoring(photos, "", proj / "picks.json", with_faces=False, progress_cb=lambda *a: None,
                project_dir=proj, subject_classes=[], detect_faces=False)
    seen = {"face": True}

    def on(shape) -> np.ndarray:
        out = np.zeros(shape[:2], np.float32)
        h, w = shape[:2]
        out[int(h * 0.3):int(h * 0.7), int(w * 0.37):int(w * 0.63)] = 1.0
        return out

    monkeypatch.setattr(portrait, "analyze", lambda rgb: [])
    monkeypatch.setattr(portrait, "skin_alpha", lambda faces, shape, *a: on(shape) if seen["face"] else None)
    monkeypatch.setattr(segment, "class_mask", lambda rgb, group, key=None: on(rgb.shape))
    app = server.create_app(proj / "picks.json")
    route = next(r.endpoint for r in app.routes if getattr(r, "path", None) == "/api/edit/guide")
    return route, db.load(proj / "picks.json")["photos"][0]["rel_path"], proj / "picks.json", seen


def _payload(rel, edit=None):
    return server.GuidePayload(guide="fair-skin", rel_path=rel, edit=edit or {})


def test_the_server_hands_back_an_edit_and_saves_nothing(opened):
    route, rel, saved, seen = opened
    was = saved.read_bytes()
    got = route(_payload(rel))
    [layer] = got["edit"]["masks"]
    assert layer["group"] == "skin" and layer["adj"]["tint"] > 0 and got["edit"]["exposure"] > 0.5
    assert got["notes"] == [] and editing.normalize(got["edit"]) == got["edit"]
    assert saved.read_bytes() == was


def test_the_server_says_when_there_is_no_face_or_no_room(opened):
    route, rel, _, seen = opened
    full = [{"type": "radial", "adj": {"exposure": 0.1}}] * editing.MASK_MAX
    with pytest.raises(HTTPException) as no_room:
        route(_payload(rel, _new(masks=full)))
    assert no_room.value.status_code == 422 and "no room" in no_room.value.detail
    seen["face"] = False
    with pytest.raises(HTTPException) as no_face:
        route(_payload(rel))
    assert no_face.value.status_code == 422 and "no face" in no_face.value.detail
