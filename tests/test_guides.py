"""What each editing guide sets, worked out from the photo.

    uv run pytest tests/test_guides.py

The photos are made up: areas of known colours under a known light. Stand-ins say where
the subject and the faces are, so no model is needed. `test_fairskin` has the guide that
came first.
"""
from __future__ import annotations

import copy
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from fastapi import HTTPException
from PIL import Image

from pickapicka import clickmask, db, editing, grading, guides, portrait, segment, server, srgb
from pickapicka.scorer import run_scoring
from pickapicka.scoring import objects

H, W = 200, 300
FACE, BODY = np.s_[40:90, 130:170], np.s_[40:200, 100:200]
CAR = np.s_[90:150, 90:210]
SKIN, CLOTH, WALL = (0.42, 0.26, 0.19), (0.03, 0.04, 0.06), (0.10, 0.11, 0.12)     # linear light
CAR_BOX = [0.3, 0.45, 0.7, 0.75]


def _area(where) -> np.ndarray:
    on = np.zeros((H, W), np.float32)
    on[where] = 1.0
    return on


def _codes(linear: np.ndarray) -> np.ndarray:
    return np.round(srgb.from_linear(np.clip(linear, 0, 1).astype(np.float32)) * 255).astype(np.uint8)


def _wall(light=1.0) -> np.ndarray:
    """A wall that is brighter towards the right: tones enough to be measured."""
    return np.array(WALL) * np.linspace(0.3, 2.5, W)[None, :, None] * np.ones((H, 1, 1)) * light


def _portrait(light=0.35, window=None) -> np.ndarray:
    lit = _wall()
    lit[BODY], lit[FACE] = CLOTH, SKIN
    lit = lit * light
    if window is not None:
        lit[:, 200:] = window
    return _codes(lit)


def _car(light=0.6) -> np.ndarray:
    lit = _wall()
    lit[CAR] = (0.30, 0.04, 0.04)
    return _codes(lit * light)


def _scene(light=1.0) -> np.ndarray:
    """Sky over a dark wood, with a strip of green."""
    lit = np.empty((H, W, 3))
    lit[:80] = np.array([0.30, 0.42, 0.62]) * np.linspace(0.8, 1.2, W)[None, :, None]
    lit[80:170] = np.array([0.05, 0.06, 0.04]) * np.linspace(0.4, 2.0, W)[None, :, None]
    lit[170:] = (0.06, 0.16, 0.04)
    return _codes(lit * light)


def _photo(pixels, person=False, car=False, blemishes=(), daylight=False) -> guides.Photo:
    fields = {"skin": _area(FACE), "face": _area(FACE), "subject": _area(BODY), "background": 1 - _area(BODY)}

    def every(edit):
        shapes = [s for m in edit["masks"] for s in editing.mask_shapes(m) if s["type"] == "object"]
        return {**fields, **{editing.field_key(s): _area(CAR) for s in shapes}}

    subject = guides.Subject(guides.auto_layer("subject"), guides.auto_layer("background"), True) if person \
        else guides.Subject(guides.object_layer(CAR_BOX, False), guides.object_layer(CAR_BOX, True), False) if car else None
    return guides.Photo(
        render=lambda e: editing.render(pixels, {**e, "portrait": None}, auto=every(e), optics=False, faces=[], src=pixels),
        skin=_area(FACE) if person else None,
        covers=lambda layer: editing.mask_alpha(layer, H, W, auto=every({"masks": [layer]}), src=pixels),
        subject=lambda: subject, blemishes=lambda: list(blemishes), daylight=daylight)


def _new(**values):
    return editing.normalize({"pv": editing.PROCESS_VERSION, **values})


def _lab(photo, edit, where) -> tuple[float, float, float]:
    on = where if isinstance(where, np.ndarray) else _area(where) > 0.5
    return tuple(guides._middle(photo.render(edit), on))


def _of(edit, kind, group=None, around=False) -> dict:
    """The adjustments of the one layer of a kind."""
    found = [m for m in edit["masks"] if m["type"] == kind and m["invert"] == around
             and (group is None or m["group"] == group)]
    assert len(found) == 1, [(m["type"], m.get("group"), m["invert"]) for m in edit["masks"]]
    return found[0]["adj"]


EVERYWHERE = np.ones((H, W), bool)
FITTING = {
    "fair-skin": lambda: _photo(_portrait(), person=True),
    "natural-portrait": lambda: _photo(_portrait(), person=True),
    "stand-out": lambda: _photo(_car(), car=True),
    "warm-subject": lambda: _photo(_portrait(), person=True),
    "landscape-eye": lambda: _photo(_scene(0.4)),
    "film-look": lambda: _photo(_scene()),
    "teal-orange": lambda: _photo(_scene()),
    "opposite-colours": lambda: _photo(_scene()),
    "black-white": lambda: _photo(_scene()),
    "dodge-burn": lambda: _photo(_scene()),
    "side-light": lambda: _photo(_scene()),
    "dusk": lambda: _photo(_scene()),
}


# ----- what all of them keep to -------------------------------------------

def test_every_guide_of_the_page_is_here_and_every_note_has_words():
    js = (Path(guides.__file__).parent / "web" / "app.js").read_text(encoding="utf-8")
    listed = js[js.index("const GUIDES = ["):js.index("const guideState = {")]
    assert sorted(re.findall(r'^    id: "([\w-]+)"', listed, re.M)) == sorted(guides.GUIDES) == sorted(FITTING)
    said = js[js.index("const GUIDE_NOTES = {"):]
    assert re.findall(r"^  (\w+): tr\(", said[:said.index("};")], re.M) == list(guides.NOTES)


@pytest.mark.parametrize("guide", guides.GUIDES)
def test_a_guide_changes_the_photo_and_a_second_time_adds_no_layer(guide):
    photo, edit = FITTING[guide](), _new(sharpen=12, masks=[{"type": "radial", "invert": True, "adj": {"tint": 5}}])
    was = copy.deepcopy(edit)
    got = guides.fit(guide, edit, photo).edit
    assert edit == was and got == editing.normalize(got) and got != was
    assert got["sharpen"] == 12 and got["masks"][0] == was["masks"][0]        # what is not its business stays
    again = guides.fit(guide, got, photo).edit
    assert [(m["type"], m["invert"]) for m in again["masks"]] == [(m["type"], m["invert"]) for m in got["masks"]]


@pytest.mark.parametrize("guide", ["film-look", "teal-orange", "opposite-colours", "dodge-burn"])
@pytest.mark.parametrize("person", [False, True])
def test_a_guide_about_colour_leaves_the_brightness(guide, person):
    photo = _photo(_portrait(0.8), person=True) if person else _photo(_scene())
    got = guides.fit(guide, _new(), photo).edit
    where = _area(FACE) > 0.5 if person else EVERYWHERE
    assert abs(_lab(photo, got, where)[0] - _lab(photo, _new(), where)[0]) < 1.5
    assert got["exposure"] == 0
    held = (got["portrait"] or {}).get("skin_tone", 0) == guides.SKIN_TONE
    assert held == (person and guide != "dodge-burn")       # which turns no colour


@pytest.mark.parametrize("guide", ["fair-skin", "natural-portrait", "stand-out", "warm-subject"])
def test_a_guide_with_nothing_to_work_on_says_so(guide):
    with pytest.raises(guides.NotHere):
        guides.fit(guide, _new(), _photo(_scene()))


@pytest.mark.parametrize("guide", ["fair-skin", "stand-out", "warm-subject"])
def test_a_guide_with_no_room_for_its_layer_says_so(guide):
    full = _new(masks=[{"type": "radial", "adj": {"exposure": 0.1}}] * editing.MASK_MAX)
    with pytest.raises(guides.NotHere, match="no room"):
        guides.fit(guide, full, FITTING[guide]())


# ----- people -------------------------------------------------------------

def test_a_natural_portrait_lights_the_face_and_no_further():
    photo = _photo(_portrait(), person=True)
    assert _lab(photo, _new(), FACE)[0] < 45
    got = guides.fit("natural-portrait", _new(portrait={"smooth": 60}), photo)
    assert abs(_lab(photo, got.edit, FACE)[0] - guides._NATURAL) < 2 and got.notes == []
    assert not got.edit["masks"] and got.edit["glow"] == 0
    assert got.edit["portrait"]["smooth"] == 60 and got.edit["portrait"]["eyes"] == guides._RETOUCH["eyes"]
    assert not {"face_width", "dark_circles"} & set(got.edit["portrait"])
    bright = _photo(_portrait(1.3), person=True)
    assert guides.fit("natural-portrait", _new(), bright).edit["exposure"] == 0


def test_a_backlit_face_is_lit_on_its_own_layer_and_the_window_kept():
    photo = _photo(_portrait(0.2, window=(0.80, 0.85, 0.90)), person=True)
    got = guides.fit("natural-portrait", _new(), photo)
    assert got.notes == ["backlit"] and got.edit["glow"] == guides.GLOW
    assert _of(got.edit, "auto", "face")["exposure"] > 0.3
    assert guides._burnt(photo.render(got.edit)) <= guides._burnt(photo.render(_new())) + guides._BURN_MORE


def test_blemishes_are_healed_once():
    spot = {"kind": "spot", "points": [[0.5, 0.3]], "radius": 0.005}
    photo = _photo(_portrait(), person=True, blemishes=[spot])
    got = guides.fit("natural-portrait", _new(), photo).edit
    assert len(got["healing"]["ops"]) == 1
    assert len(guides.fit("natural-portrait", got, photo).edit["healing"]["ops"]) == 1


# ----- a subject ----------------------------------------------------------

def test_a_car_stands_out_of_a_darker_greyer_photo():
    photo = _photo(_car(), car=True)
    got = guides.fit("stand-out", _new(), photo).edit
    around = _area(CAR) < 0.5
    assert _lab(photo, got, CAR)[0] > _lab(photo, _new(), CAR)[0] + 3
    assert _lab(photo, got, around)[0] < _lab(photo, _new(), around)[0] - 2
    lit, rest = _of(got, "object"), _of(got, "object", around=True)
    assert lit["contrast"] > 0 and lit["clarity"] > 0 and rest["saturation"] < 0 and rest["blur"] > 0
    assert rest["exposure"] >= guides._DARKER
    ground = next(m for m in got["masks"] if m["type"] == "linear")
    assert ground["y1"] == 1.0 and abs(ground["y2"] - 0.75) < 0.02 and ground["adj"]["exposure"] < 0


def test_a_person_is_lit_by_the_face_and_not_made_crisp():
    photo = _photo(_portrait(0.8), person=True)
    got = guides.fit("stand-out", _new(), photo).edit
    lit = _of(got, "auto", "subject")
    assert (lit["contrast"], lit["clarity"]) == (0, 0)
    assert lit["exposure"] < 0.3                                      # the face is light: dark clothes do not count
    assert not [m for m in got["masks"] if m["type"] == "linear"]     # they reach the bottom edge: no ground


def test_a_person_in_a_dim_room_is_lit_before_the_room_is_darkened():
    photo = _photo(_portrait(0.2), person=True)
    got = guides.fit("stand-out", _new(), photo).edit
    around = _area(BODY) < 0.5
    face, rest = _lab(photo, got, FACE)[0], _lab(photo, got, around)[0]
    assert abs(face - guides._NATURAL) < 1.5
    assert got["exposure"] > 0 and _of(got, "auto", "subject")["exposure"] > 0
    assert face - rest > _lab(photo, _new(exposure=got["exposure"]), FACE)[0] - _lab(photo, _new(exposure=got["exposure"]), around)[0]


def test_a_dark_car_does_not_brighten_the_whole_photo():
    assert guides.fit("stand-out", _new(), _photo(_car(0.15), car=True)).edit["exposure"] == 0


def test_the_subject_warms_and_the_rest_cools():
    photo = _photo(_portrait(0.6), person=True)
    before = {k: _lab(photo, _new(dehaze=guides.DEHAZE), v)[2] for k, v in (("face", FACE), ("rest", _area(BODY) < 0.5))}
    got = guides.fit("warm-subject", _new(), photo).edit
    assert _of(got, "auto", "subject")["temp"] >= 0 > _of(got, "auto", "background")["temp"]
    assert before["rest"] - _lab(photo, got, _area(BODY) < 0.5)[2] > 3
    assert _of(got, "radial")["exposure"] > 0 and got["dehaze"] == guides.DEHAZE


def test_skin_that_is_orange_already_is_not_warmed():
    pixels = _portrait(0.6)
    pixels[FACE] = (200, 120, 50)
    got = guides.fit("warm-subject", _new(), _photo(pixels, person=True)).edit
    assert _of(got, "auto", "subject")["temp"] == 0


def test_what_a_photo_is_of():
    def found(cls, x, y, w, h):
        return {"cls": cls, "score": 0.9, "bbox_xywh": [x, y, w, h]}
    car, person, bird = found("car", 80, 40, 120, 80), found("person", 0, 40, 60, 120), found("bird", 140, 90, 12, 10)
    assert guides.subject_of([], W, H) is guides.subject_of([bird], W, H) is None
    s = guides.subject_of([bird, person, car], W, H)
    assert not s.person and s.layer["box"] == [round(80 / W, 4), 0.2, round(200 / W, 4), 0.6]
    assert s.around == {**s.layer, "invert": True}
    s = guides.subject_of([bird, person], W, H)
    assert s.person and (s.layer["group"], s.around["group"]) == ("subject", "background")


# ----- light and colour ---------------------------------------------------

def test_a_dim_scene_is_brightened_and_a_night_is_not():
    dim = _photo(_scene(0.4), daylight=True)
    got = guides.fit("landscape-eye", _new(), dim)
    assert got.edit["exposure"] > 0.3 and got.notes == []
    assert _lab(dim, got.edit, EVERYWHERE)[0] > _lab(dim, _new(), EVERYWHERE)[0] + 5
    dark = _photo(_scene(0.12))
    got = guides.fit("landscape-eye", _new(), dark)
    assert (got.edit["exposure"], got.edit["shadows"], got.notes) == (0, 0, ["dark"])
    assert abs(_lab(dark, got.edit, EVERYWHERE)[0] - _lab(dark, _new(), EVERYWHERE)[0]) < 1.5
    # The same picture, shot at the settings of a sunny street: its shadows are deep, and not night.
    assert guides.fit("landscape-eye", _new(), replace(dark, daylight=True)).edit["exposure"] > 0.3


@pytest.mark.parametrize("fnumber, seconds, iso, day", [
    (8.0, 1 / 250, 100, True), (2.8, 1 / 60, 3200, False), (8.0, 1 / 250, None, False), (8.0, 0, 100, False)])
def test_daylight_is_told_from_the_cameras_settings(fnumber, seconds, iso, day):
    assert guides.daylight({"fnumber": fnumber, "exposure_s": seconds, "iso": iso}) is day


def test_halation_is_for_lights_and_the_greens_for_greens():
    plain = guides.fit("film-look", _new(), _photo(_portrait(0.8))).edit
    assert plain["film"]["enabled"] and plain["film"]["grain"] > 0 and plain["film"]["halation"] == 0
    assert plain["hsl"] is None
    lamps = _scene()
    lamps[10:20, 10:20] = 255
    got = guides.fit("film-look", _new(), _photo(lamps)).edit
    assert got["film"]["halation"] > 0 and got["hsl"]["green"]["sat"] < 0


def test_the_hues_of_the_two_grades():
    e = guides.fit("teal-orange", _new(), _photo(_scene())).edit["grading"]
    assert e["highlights"]["hue"] == 30 and e["shadows"]["hue"] == 200           # it leans to the sky's blue
    assert 0 < e["highlights"]["sat"] <= guides._AT_MOST["highlights"] and 0 < e["shadows"]["sat"]
    e = guides.fit("opposite-colours", _new(), _photo(_portrait(1.0), person=True)).edit["grading"]
    assert (e["highlights"]["hue"] + 180 - e["shadows"]["hue"]) % 360 == 0
    assert e["midtones"]["hue"] == (e["highlights"]["hue"] + 15) % 360 and e["midtones"]["sat"] > 0


def test_a_zone_is_turned_as_far_as_it_is_asked_to_be():
    photo, e = _photo(_scene()), _new()
    guides._tint(e, photo, "shadows", 190)
    was, now = (guides._lab(photo.render(x)) for x in (_new(), e))
    share = grading._zone_weights((photo.render(_new()) / np.float32(255)) @ guides._LUMA, 50, 0)[0]
    turned = np.median(np.hypot(*np.moveaxis((now - was)[..., 1:], -1, 0))[share > guides._MOST])
    assert abs(turned - guides._TURN["shadows"]) < 0.6


# ----- techniques ---------------------------------------------------------

SKY, WOOD = np.s_[:80, :], np.s_[80:170, :]


def test_black_and_white_keeps_a_blue_and_a_red_of_one_brightness_apart():
    halves = np.empty((H, W, 3))
    halves[:, :150], halves[:, 150:] = (0.10, 0.16, 0.42), (0.42, 0.10, 0.13)
    photo = _photo(_codes(halves))
    blue, red = np.s_[:, 10:140], np.s_[:, 160:290]
    plain = _new(saturation=-100)
    got = guides.fit("black-white", _new(), photo).edit
    before = _lab(photo, plain, red)[0] - _lab(photo, plain, blue)[0]
    assert _lab(photo, got, red)[0] - _lab(photo, got, blue)[0] > before + 10
    assert max(abs(v) for v in _lab(photo, got, EVERYWHERE)[1:]) < 0.5         # no colour is left


def test_contrast_is_only_added_to_a_black_and_white_that_lacks_it():
    flat = guides.fit("black-white", _new(), _photo(_codes(np.full((H, W, 3), 0.2) * np.linspace(0.6, 1.4, W)[None, :, None])))
    full = guides.fit("black-white", _new(), _photo(np.tile(np.linspace(0, 255, W).astype(np.uint8)[None, :, None], (H, 1, 3))))
    assert flat.edit["contrast"] > 0 == full.edit["contrast"]


def test_the_lights_are_dodged_and_the_darks_burned_on_layers_of_their_own():
    photo = _photo(_scene(0.7))
    got = guides.fit("dodge-burn", _new(), photo).edit
    lights, darks = ([m for m in got["masks"] if there(m)] for there in (guides._brights, guides._darks))
    assert len(got["masks"]) == 2 and len(lights) == len(darks) == 1
    assert lights[0]["adj"]["exposure"] > 0 > darks[0]["adj"]["exposure"]
    apart = [_lab(photo, e, SKY)[0] - _lab(photo, e, WOOD)[0] for e in (_new(), got)]
    assert apart[1] > apart[0] + 3


@pytest.mark.parametrize("right", [False, True])
def test_the_sun_comes_from_the_side_that_is_brighter_already(right):
    pixels = _wall(0.8)
    photo = _photo(_codes(pixels if right else pixels[:, ::-1]))
    got = guides.fit("side-light", _new(), photo).edit
    sun = next(m for m in got["masks"] if m["type"] == "radial")
    assert sun["cx"] == (1.0 if right else 0.0) and guides._from_side(sun)
    near, far = (np.s_[:100, 250:], np.s_[:, :50]) if right else (np.s_[:100, :50], np.s_[:, 250:])
    was, now = (_lab(photo, e, near) for e in (_new(), got))
    assert now[0] > was[0] + 3 and now[2] > was[2] + 5                         # brighter and warmer
    assert _lab(photo, got, far)[0] < _lab(photo, _new(), far)[0]


def test_the_sun_and_the_soft_light_do_not_take_each_others_layer():
    photo = _photo(_portrait(), person=True)
    soft = guides.fit("warm-subject", _new(), photo).edit
    both = guides.fit("side-light", soft, photo).edit
    assert [guides._from_side(m) for m in both["masks"] if m["type"] == "radial"] == [False, True]
    assert guides.fit("warm-subject", both, photo).edit["masks"][-2:] == both["masks"][-2:]


def test_dusk_is_dark_and_blue_with_a_lamp_on_the_face():
    lit = _wall(4.0)
    lit[BODY], lit[FACE] = CLOTH, SKIN
    photo = _photo(_codes(lit), person=True, daylight=True)
    got = guides.fit("dusk", _new(), photo).edit
    was, now = (_lab(photo, e, EVERYWHERE) for e in (_new(), got))
    assert now[0] < was[0] * 0.8 and now[2] < was[2] - 3
    assert _of(got, "auto", "face")["exposure"] > 0
    assert _lab(photo, got, FACE)[0] == pytest.approx(guides._DUSK_FACE, abs=2)
    again = guides.fit("dusk", got, photo).edit
    assert again["exposure"] == pytest.approx(got["exposure"], abs=0.3)        # twice is not twice as dark


def test_a_night_is_not_turned_into_dusk():
    with pytest.raises(guides.NotHere, match="dark already"):
        guides.fit("dusk", _new(), _photo(_scene(0.05)))



# ----- the server ---------------------------------------------------------

@pytest.fixture
def opened(tmp_path, monkeypatch):
    """A project of the car, larger; what the detector finds in it."""
    photos, proj = tmp_path / "shoot", tmp_path / "proj"
    photos.mkdir()
    Image.fromarray(_car()).resize((W * 4, H * 4)).save(photos / "a.png")
    (proj / ".cache").mkdir(parents=True)
    run_scoring(photos, "", proj / "picks.json", with_faces=False, progress_cb=lambda *a: None,
                project_dir=proj, subject_classes=[], detect_faces=False)
    seen = {"cls": "car"}

    def detect(img, classes, conf):
        h, w = img.shape[:2]
        return [{"cls": seen["cls"], "score": 0.9, "bbox_xywh": [0.3 * w, 0.45 * h, 0.4 * w, 0.3 * h]}] if seen["cls"] else []

    monkeypatch.setattr(portrait, "analyze", lambda rgb: [])
    monkeypatch.setattr(objects, "detect_in", detect)
    monkeypatch.setattr(segment, "class_mask", lambda rgb, group, key=None: np.ones(rgb.shape[:2], np.float32))
    app = server.create_app(proj / "picks.json")
    routes = {getattr(r, "path", ""): getattr(r, "endpoint", None) for r in app.routes}
    return routes, db.load(proj / "picks.json")["photos"][0]["rel_path"], proj / "picks.json", seen


def _ask(routes, guide, rel, edit=None):
    return routes["/api/edit/guide"](server.GuidePayload(guide=guide, rel_path=rel, edit=edit or {}))


def test_the_server_hands_back_an_edit_and_saves_nothing(opened):
    routes, rel, saved, _ = opened
    was = saved.read_bytes()
    got = _ask(routes, "landscape-eye", rel)
    assert got["edit"]["vibrance"] > 0 and editing.normalize(got["edit"]) == got["edit"] and got["notes"] == []
    assert saved.read_bytes() == was


def test_the_server_asks_for_the_object_model_only_for_an_object(opened, monkeypatch):
    routes, rel, _, seen = opened
    monkeypatch.setattr(clickmask, "is_ready", lambda: False)
    with pytest.raises(server.ModelMissing) as missing:
        _ask(routes, "stand-out", rel)
    assert missing.value.pack_id == clickmask.PACK
    seen["cls"] = None
    with pytest.raises(HTTPException) as nothing:
        _ask(routes, "stand-out", rel)
    assert nothing.value.status_code == 422 and "no person" in nothing.value.detail
    with pytest.raises(HTTPException) as unknown:
        _ask(routes, "nonsense", rel)
    assert unknown.value.status_code == 400


def test_blemishes_are_looked_for_on_a_raws_frame_too(opened, monkeypatch):
    """A RAW's frame holds light past white, in 16 bits: the search was refused it."""
    routes, rel, _, _ = opened
    looked_at = []
    monkeypatch.setattr(portrait, "analyze", lambda rgb: [{"box": [0, 0, 1, 1]}])
    monkeypatch.setattr(server.AppContext, "get_corrected_full",
                        lambda self, rel, edit: srgb.to_codes(np.full((8, 8, 3), 200, np.uint8)))
    monkeypatch.setattr(portrait, "find_blemishes", lambda rgb, faces: looked_at.append(rgb) or [])
    routes["/api/edit/blemishes"](server.FacesPayload(rel_path=rel, edit={}))
    assert looked_at[0].dtype == np.uint8 and (looked_at[0] == 200).all()
