"""A series matched to one finished photo: each photo's exposure and white balance
from its own light (matching.py), the finished one's look brought to the others
(presets.bring), and what "Apply to more" and the editor do with both.

    uv run pytest tests/test_matching.py
"""
from __future__ import annotations

import time
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import rawfile
from fastapi import HTTPException
from PIL import Image

from pickapicka import db, editing, matching, presets, raw, server, srgb
from pickapicka.scorer import embeddings_path, run_scoring

NOON = datetime(2026, 5, 1, 12, 0, 0)
FACE = (0.35, 0.3, 0.3, 0.4)                      # x, y, width, height, in fractions of the frame
SKIN = np.array([0.42, 0.26, 0.19])


def _frame(level: float = 0.18, skin: np.ndarray | None = SKIN, tint: np.ndarray = np.ones(3),
           bright: float | None = None) -> np.ndarray:
    """A small picture in linear light: a room at `level` with texture in it, a window
    along its top at `bright`, and a face. `tint` colours all of it."""
    rng = np.random.default_rng(3)
    light = np.full((240, 360, 3), level) * np.exp(rng.normal(0.0, 0.2, (240, 360, 1)))
    light[:36] = min(1.0, level * 4) if bright is None else bright
    if skin is not None:
        light[72:168, 126:234] = skin
    return np.clip(light * tint, 0.0, 1.0)


def _shot(light: np.ndarray, faces: bool = True, **facts) -> matching.Light:
    levels = np.rint(srgb.from_linear(light) * 255.0).astype(np.uint8)
    return matching.measure(levels, [FACE] if faces else [], **facts)


def _white(gains: np.ndarray) -> raw.WhiteBalance:
    """A camera's white balance, for the camera rawfile.py makes files of."""
    return raw.WhiteBalance(np.asarray(gains, float), 1.0 / (rawfile._FROM_SRGB.sum(axis=1)),
                            np.linalg.inv(rawfile.CAM_FROM_SRGB))


def _developed(light: np.ndarray, gains: np.ndarray) -> np.ndarray:
    """A scene as the camera develops it at `gains`, where rawfile.GAINS is right for it."""
    camera = light @ rawfile.CAM_FROM_SRGB.T * (np.asarray(gains) / rawfile.GAINS)
    return np.clip(camera @ np.linalg.inv(rawfile.CAM_FROM_SRGB).T, 0.0, 1.0)


# ----- exposure -------------------------------------------------------------

@pytest.mark.parametrize("stops", [1.0, 2.0, -1.0])
def test_a_photo_with_less_light_gets_half_of_it_back(stops: float) -> None:
    lit = _frame(0.12, SKIN * 0.6)
    fit = matching.fit({"pv": 4, "exposure": 0.3}, _shot(lit), _shot(lit * 2.0 ** -stops), [(0, 0)])
    want = 0.3 + np.sign(stops) * (abs(stops) * matching._SHARE - matching._LEAVE)
    assert fit["stops"] == pytest.approx(want, abs=0.04)


def test_a_burst_keeps_one_exposure() -> None:
    lit = _frame()
    for stops in (0.0, 0.05, -0.15):
        assert matching.fit({"exposure": 0.7, "pv": 4}, _shot(lit), _shot(lit * 2.0 ** stops))["stops"] == 0.7


def test_a_face_counts_only_against_the_same_persons() -> None:
    """Someone with darker skin than the person in the finished photo is not lightened."""
    finished, other = _shot(_frame()), _shot(_frame(skin=SKIN * 0.25))
    edit = {"pv": 4, "exposure": 0.0}
    assert matching.fit(edit, finished, other, [(0, 0)])["stops"] > 0.35       # one person, badly lit
    # Somebody else: only the room, which is as bright, and the face is part of it.
    apart = matching.fit(edit, finished, other, [])["stops"]
    assert apart == matching.fit(edit, _shot(_frame(), faces=False), _shot(_frame(skin=SKIN * 0.25), faces=False))["stops"]
    assert apart < 0.2


def test_the_largest_face_in_both_is_the_one_read() -> None:
    big, small = matching.Face(0, 0.10, SKIN), matching.Face(1, 0.02, SKIN)
    a = _shot(_frame())
    finished = replace(a, faces=(big, small))
    photo = replace(a, faces=(matching.Face(0, 0.03, SKIN), matching.Face(1, 0.001, SKIN)))
    assert [f.index for f in matching._in_both(finished, photo, [(0, 1), (1, 0)])] == [1, 0]
    assert matching._in_both(finished, photo, [(5, 5)]) is None


def test_a_face_that_cannot_be_read_is_not() -> None:
    assert _shot(_frame(skin=np.ones(3))).faces == ()                          # blown
    assert _shot(_frame(skin=np.full(3, 1e-4))).faces == ()                    # black
    levels = np.full((240, 360, 3), 128, np.uint8)
    assert matching.measure(levels, [(0.5, 0.5, 0.02, 0.02)]).faces == ()      # tiny
    assert len(matching.measure(levels, [(0.9, 0.7, 0.3, 0.5)]).faces) == 1    # hangs over the edge


def test_raising_a_photo_does_not_blow_out_what_the_finished_one_holds() -> None:
    finished, dim = _frame(0.2, None, bright=0.5), _frame(0.04, None, bright=0.8)
    edit = {"pv": 4, "exposure": 0.0}
    fit = matching.fit(edit, _shot(finished, False), _shot(dim, False))
    free = matching.fit(edit, _shot(finished, False), _shot(_frame(0.04, None, bright=0.1), False))
    assert free["stops"] > 1.0
    assert 0.8 * 2.0 ** fit["stops"] <= 1.02 and fit["stops"] > 0.2
    # A stop up, the finished photo's own window is blown out or is not.
    up = {"pv": 4, "exposure": 1.0}
    dim = _shot(_frame(0.04, None, bright=0.6), False)
    assert matching.fit(up, _shot(_frame(0.2, None, bright=1.0), False), dim)["stops"] > 1.4
    assert matching.fit(up, _shot(_frame(0.2, None, bright=0.5), False), dim)["stops"] == 1.0


# ----- white balance --------------------------------------------------------

WANDERED = rawfile.GAINS * [0.85, 1.0, 1.25]                 # a cooler rendering of the same light


def _apart(edit: dict, finished: np.ndarray, fitted: dict, photo: np.ndarray, where: np.ndarray) -> float:
    """How far apart in colour, in a* and b*, `where` is in two frames once each has
    its own white balance on it."""
    def seen(light: np.ndarray, e: dict) -> np.ndarray:
        lit = srgb.to_linear(srgb.from_linear(light) * np.array(editing.wb_gains(e), np.float32))
        return matching._chroma(np.median(lit[where].astype(float), axis=0))
    return float(np.linalg.norm(seen(finished, edit) - seen(photo, fitted)))


@pytest.mark.parametrize("edit", [{"temp": 0, "tint": 0}, {"temp": 25, "tint": -10}])
def test_what_the_camera_changed_is_undone_in_the_same_light(edit: dict) -> None:
    light = _frame()
    finished, photo = _developed(light, rawfile.GAINS), _developed(light, WANDERED)
    face = np.zeros(light.shape[:2], bool)
    face[90:150, 150:210] = True
    a, b = (_shot(f, white=_white(g)) for f, g in ((finished, rawfile.GAINS), (photo, WANDERED)))
    e = editing.normalize({"pv": 4, **edit})
    off = _apart(e, finished, e, photo, face)
    for same in ([(0, 0)], []):            # by the face, and with nobody in both by the frame
        fit = matching.fit(e, a, b, same)
        assert off > 10 and _apart(e, finished, fit, photo, face) < 2.0, (off, fit)
        assert _apart(e, finished, fit, photo, ~face) < 2.0


def test_a_change_the_light_made_is_left_alone() -> None:
    """The camera's white balance followed the light, so both photos look right."""
    looks = _frame()
    a = _shot(looks, white=_white(rawfile.GAINS), when=NOON, camera="A")
    b = _shot(looks, white=_white(WANDERED), when=NOON + timedelta(minutes=20), camera="A")
    for same in ([(0, 0)], []):
        fit = matching.fit({"temp": 12, "tint": 4}, a, b, same)
        assert (fit["temp"], fit["tint"]) == (12, 4)


def test_within_a_minute_the_light_is_taken_to_be_the_same() -> None:
    looks = _frame()
    a = _shot(looks, white=_white(rawfile.GAINS), when=NOON, camera="A")
    at = lambda s, camera="A": _shot(looks, white=_white(WANDERED), when=NOON + timedelta(seconds=s), camera=camera)
    assert matching.fit({}, a, at(20))["temp"] > 20
    assert matching.fit({}, a, at(200))["temp"] == 0
    assert matching.fit({}, a, at(20, "B"))["temp"] == 0           # two cameras' clocks need not agree
    assert matching.fit({}, a, at(20), [(0, 0)])["temp"] == 0      # and a face says it better than a clock


def test_a_photo_that_does_not_say_its_white_balance_takes_the_finished_ones() -> None:
    warm = _shot(_frame(tint=np.array([1.2, 1.0, 0.7])))
    for a, b in ((_shot(_frame()), warm), (_shot(_frame(), white=_white(rawfile.GAINS)), warm)):
        fit = matching.fit({"temp": 30, "tint": -8}, a, b, [(0, 0)])
        assert (fit["temp"], fit["tint"]) == (30, -8)


def test_one_light_through_two_cameras_is_no_change() -> None:
    other = np.diag([1.3, 1.0, 0.8]) @ rawfile._FROM_SRGB @ np.array([[1, .1, 0], [.05, 1, .05], [0, .1, 1]])
    reads = other @ np.ones(3)                                  # daylight, as this camera sees it
    second = raw.WhiteBalance(1.0 / reads, 1.0 / reads, np.linalg.inv(other / reads[:, None]))
    first = _white(1.0 / (rawfile._FROM_SRGB @ np.ones(3)))
    assert np.allclose(matching._to_one_balance(first, second), 1.0, atol=1e-6)
    # And a warm light, right on both.
    lamp = np.array([1.5, 1.0, 0.45])
    first, second = (raw.WhiteBalance(1.0 / (m @ lamp), w.daylight, w.matrix)
                     for m, w in ((rawfile._FROM_SRGB, first), (other, second)))
    assert np.allclose(matching._to_one_balance(first, second), 1.0, atol=1e-6)


def test_a_photo_developed_at_anothers_white_balance_is_as_libraw_has_it(tmp_path) -> None:
    """The same sensor readings in two files that say different white balances."""
    for colour in (np.full(3, 0.2), SKIN * 0.7, np.array([0.1, 0.25, 0.08]), np.array([0.08, 0.15, 0.4])):
        scene = np.tile(colour, (96, 96, 1))
        right = rawfile.bayer(tmp_path / "right.dng", scene)
        off = rawfile.bayer(tmp_path / "off.dng", scene, gains=WANDERED)
        a, b = (srgb.to_linear(raw.decode_raw(p)[40:56, 40:56].mean(axis=(0, 1)) / 255.0).astype(float) for p in (right, off))
        white = raw.white_balance(off)
        got = matching._developed(b[None], white, matching._to_one_balance(raw.white_balance(right), white))[0]
        assert np.linalg.norm(matching._chroma(b) - matching._chroma(a)) > 8
        assert np.linalg.norm(matching._chroma(got) - matching._chroma(a)) < 1.0, colour


def test_the_gains_are_read_in_whatever_unit_the_file_has_them(tmp_path, monkeypatch) -> None:
    """Sony writes 2413, 1024 and 1686 where a DNG has 2.36, 1 and 1.65."""
    import rawpy

    class Handle:
        color_matrix = np.zeros((3, 4))
        rgb_xyz_matrix = rawfile.CAM_FROM_XYZ
        daylight_whitebalance = [2.45, 0.93, 1.29, 0.0]

        def __init__(self, gains: list[float]) -> None:
            self.camera_whitebalance = gains

        def __enter__(self) -> "Handle":
            return self

        def __exit__(self, *_: object) -> None:
            pass

    for unit in (1.0, 1024.0):
        shots = []
        for gains in ([1.41, 1.0, 2.72, 1.0], [2.10, 1.0, 1.80, 1.0]):
            monkeypatch.setattr(rawpy, "imread", lambda _path, g=gains: Handle([v * unit for v in g]))
            shots.append(raw.white_balance(tmp_path / "a.arw"))
        assert np.allclose(matching._to_one_balance(*shots), [1.41 / 2.10, 1.0, 2.72 / 1.80])


def test_a_cast_past_the_sliders_goes_as_far_as_they_do() -> None:
    fit = matching.fit({"temp": 90}, _shot(_frame(), white=_white(rawfile.GAINS), when=NOON),
                       _shot(_frame(), white=_white(rawfile.GAINS * [0.5, 1, 2.0]), when=NOON))
    assert fit["temp"] == 100 and -100 <= fit["tint"] <= 100


# ----- the exposure of an older edit ----------------------------------------

def test_an_old_edits_exposure_is_said_its_own_way() -> None:
    for old in (-1.0, -0.3, 0.0, 0.4, 0.9):
        stops = editing.exposure_stops({"pv": 1, "exposure": old})
        assert editing.with_exposure({"pv": 1}, stops)["exposure"] == pytest.approx(old, abs=0.011)
    assert editing.exposure_stops({"pv": 3, "exposure": 1.25}) == 1.25
    assert editing.with_exposure({"pv": 3}, 9.0)["exposure"] == 5.0


# ----- a finished photo's look on another -----------------------------------

FINISHED = {"pv": 4, "exposure": 0.5, "contrast": 12, "temp": 8, "clarity": 20,
            "crop": {"x": 0.1, "y": 0.1, "w": 0.8, "h": 0.8},
            "masks": [{"type": "radial", "name": "Glow", "adj": {"exposure": 0.4}}],
            "points": [{"color": [90, 130, 60], "sat": 30}],
            "healing": {"ops": [{"kind": "spot", "points": [[0.2, 0.2]], "radius": 0.01}]},
            "portrait": {"smooth": 30, "faces": [{"at": [0.4, 0.4], "smooth": 80}]}}
OWN = {"pv": 4, "exposure": -0.4, "saturation": -30, "clarity": 5, "crop": {"x": 0, "y": 0, "w": 0.5, "h": 0.5},
       "masks": [{"type": "linear", "name": "Mine", "adj": {"exposure": -0.5}}],
       "healing": {"ops": [{"kind": "spot", "points": [[0.7, 0.7]], "radius": 0.01}]},
       "portrait": {"smooth": 5, "faces": [{"at": [0.6, 0.5], "smooth": 60}]}}
LOOK = ["light", "color", "detail", "mixer", "layers", "portrait"]


def test_bringing_sets_the_parts_and_keeps_the_rest() -> None:
    own, out = editing.normalize(OWN), presets.bring(OWN, FINISHED, ["light", "layers"])
    assert (out["exposure"], out["contrast"]) == (0.5, 12)
    assert [m["name"] for m in out["masks"]] == ["Mine", "Glow"]
    for key in ("saturation", "clarity", "temp", "crop", "healing", "portrait"):
        assert out[key] == own[key], key


def test_clearing_the_rest_leaves_what_is_the_photos_own() -> None:
    own, out = editing.normalize(OWN), presets.bring(OWN, FINISHED, LOOK, rest="clear")
    assert (out["exposure"], out["temp"], out["clarity"], out["saturation"]) == (0.5, 8, 20, 0)
    assert [m["name"] for m in out["masks"]] == ["Glow"]
    assert (out["crop"], out["healing"]) == (own["crop"], own["healing"])
    assert out["portrait"]["smooth"] == 30 and out["portrait"]["faces"] == own["portrait"]["faces"]
    assert presets.bring(OWN, {}, [], rest="clear")["portrait"]["smooth"] == 0


def test_bringing_again_replaces_what_was_brought() -> None:
    once = presets.bring(OWN, FINISHED, [*LOOK, "healing"])
    more = {**FINISHED, "masks": [{"type": "radial", "name": "Stronger", "adj": {"exposure": 0.9}}]}
    twice = presets.bring(once, more, [*LOOK, "healing"])
    assert [m["name"] for m in twice["masks"]] == ["Mine", "Stronger"]
    assert len(twice["points"]) == 1 and len(twice["healing"]["ops"]) == 2


def test_a_presets_layer_is_not_doubled_by_way_of_a_finished_photo() -> None:
    layer = {"type": "radial", "name": "Look", "adj": {"exposure": 0.2}, "preset": "p1"}
    out = presets.bring({"masks": [layer]}, {"masks": [{**layer, "adj": {"exposure": 0.6}}]}, ["layers"])
    assert [(m["preset"], m["adj"]["exposure"]) for m in out["masks"]] == [("p1", 0.6)]


def test_an_ai_fill_stays_with_the_photo_it_was_made_for() -> None:
    fill = {"kind": "spot", "points": [[0.4, 0.4]], "radius": 0.02, "method": "ai",
            "fill": {"id": "a" * 64, "box": [0.3, 0.3, 0.5, 0.5]}}
    finished = {"healing": {"ops": [*FINISHED["healing"]["ops"], fill]}}
    assert len(editing.normalize(finished)["healing"]["ops"]) == 2
    assert len(presets.bring({}, finished, ["healing"])["healing"]["ops"]) == 1


def test_the_look_comes_with_the_maths_it_was_made_with() -> None:
    old = {"pv": 1, "exposure": 0.5, "contrast": 10}
    assert editing.process_version(presets.bring({}, old, ["light"])) == 1
    assert editing.process_version(presets.bring(OWN, old, ["light"], rest="clear")) == 1
    kept = presets.bring(OWN, old, ["light"])
    assert editing.process_version(kept) == 4 and kept["exposure"] == editing.exposure_stops(old)


def test_heals_that_are_added_take_nothing() -> None:
    assert presets.replaced_parts(OWN, presets.bring(OWN, FINISHED, ["healing"])) == []
    assert "healing" in presets.replaced_parts(OWN, {})


# ----- the app --------------------------------------------------------------

def _route(app, path: str, method: str):
    return next(r.endpoint for r in app.routes if getattr(r, "path", None) == path and method in r.methods)


A, B, C = (str(Path("a", f"{n}.jpg")) for n in "abc")
LEVELS = {A: 0.2, B: 0.05, C: 0.2}


def _app(tmp_path: Path, edits: dict[str, dict], faces: dict[str, dict] | None = None):
    """A project of three frames of one room, B two stops down, with `edits` on them
    and a face in each where `faces` says whose."""
    photos, proj = tmp_path / "shoot", tmp_path / "proj"
    (photos / "a").mkdir(parents=True)
    for rel, level in LEVELS.items():
        light = _frame(level, SKIN * level / 0.2)
        Image.fromarray(np.rint(srgb.from_linear(light) * 255).astype(np.uint8)).save(photos / rel, quality=95)
    (proj / ".cache").mkdir(parents=True)
    run_scoring(photos, "", proj / "picks.json", with_faces=False, progress_cb=lambda *a: None,
                project_dir=proj, subject_classes=[], detect_faces=False)
    data = db.load(proj / "picks.json")
    for p in data["photos"]:
        if p["rel_path"] in edits:
            p["edit"] = editing.normalize(edits[p["rel_path"]])
        x, y, w, h = FACE
        if faces:
            p["faces"] = [{"bbox_xywh": [x * 360, y * 240, w * 360, h * 240], "ear": None, "det_score": 0.9,
                           "person_id": None, "embedding_idx": None, **faces[p["rel_path"]]}]
    db.save(proj / "picks.json", data)
    app = server.create_app()
    _route(app, "/api/project/open", "POST")(server.OpenProjectPayload(project_dir=str(proj)))
    deadline = time.monotonic() + 30
    while not _route(app, "/api/state", "GET")()["opening"]["ready"]:
        assert time.monotonic() < deadline
        time.sleep(0.02)
    return app, proj


def _stored(proj: Path) -> dict[str, dict]:
    return {p["rel_path"]: p for p in db.load(proj / "picks.json")["photos"]}


def test_apply_to_more_matches_each_photo_and_undo_puts_them_back(tmp_path) -> None:
    app, proj = _app(tmp_path, {A: FINISHED, C: {"pv": 4, "saturation": -20}})
    was = {rel: p.get("edit") for rel, p in _stored(proj).items()}
    done = _route(app, "/api/edit/bulk", "POST")(server.EditBulkPayload(
        rel_paths=[A, B, C], edit=FINISHED, parts=["light", "color"], match_to=A))
    now = _stored(proj)
    assert now[A]["edit"]["exposure"] == 0.5 == now[C]["edit"]["exposure"]      # itself, and the same light
    assert now[B]["edit"]["exposure"] > 1.0 and now[B]["edit"]["contrast"] == 12
    assert now[C]["edit"]["saturation"] == 0, "colour is a part, brought whole"
    assert now[B]["edit"]["crop"] is None and now[B]["edit"]["clarity"] == 0
    _route(app, "/api/edit/restore", "POST")(server.RestoreEditsPayload(photos=done["before"]))
    assert {rel: p.get("edit") for rel, p in _stored(proj).items()} == was


def test_matching_the_light_alone(tmp_path) -> None:
    app, proj = _app(tmp_path, {A: FINISHED, B: {"pv": 4, "clarity": 40, "exposure": -2.0}})
    _route(app, "/api/edit/bulk", "POST")(server.EditBulkPayload(
        rel_paths=[B], edit=FINISHED, parts=[], match_to=A))
    edit = _stored(proj)[B]["edit"]
    assert edit["clarity"] == 40 and edit["contrast"] == 0 and edit["exposure"] > 1.0


def test_the_whole_edit_can_be_matched_too(tmp_path) -> None:
    """The two older modes, which the command line has."""
    for mode in ("add", "replace"):
        app, proj = _app(tmp_path / mode, {A: FINISHED})
        _route(app, "/api/edit/bulk", "POST")(server.EditBulkPayload(
            rel_paths=[B], edit=FINISHED, mode=mode, match_to=A))
        assert _stored(proj)[B]["edit"]["exposure"] > 1.0 and _stored(proj)[B]["edit"]["clarity"] == 20


def test_a_match_into_a_version_leaves_the_photos_edit(tmp_path) -> None:
    app, proj = _app(tmp_path, {A: FINISHED})
    _route(app, "/api/edit/bulk", "POST")(server.EditBulkPayload(
        rel_paths=[B], edit=FINISHED, parts=["light"], match_to=A, slot=1, slot_name="same"))
    assert "edit" not in _stored(proj)[B] and _stored(proj)[B]["edit_slots"][1]["edit"]["exposure"] > 1.0


def test_the_check_says_what_goes_without_reading_a_photo(tmp_path, monkeypatch) -> None:
    app, _ = _app(tmp_path, {A: FINISHED, B: {"pv": 4, "exposure": 0.2, "temp": 5}, C: {"pv": 4, "clarity": 9}})
    monkeypatch.setattr(server.AppContext, "light_of", None)
    check = _route(app, "/api/edit/bulk/check", "POST")
    asked = {"rel_paths": [B, C], "edit": FINISHED, "match_to": A}
    assert check(server.EditBulkPayload(**asked, parts=[]))["edited"] == [
        {"rel_path": B, "replaces": ["light", "color"]}, {"rel_path": C, "replaces": []}]
    assert check(server.EditBulkPayload(**asked, parts=["detail"]))["edited"][1]["replaces"] == ["detail"]
    assert check(server.EditBulkPayload(**asked, parts=[], rest="clear"))["edited"][1]["replaces"] == ["detail"]


def test_what_cannot_be_asked_for_is_refused(tmp_path) -> None:
    app, proj = _app(tmp_path, {A: FINISHED})
    bulk = _route(app, "/api/edit/bulk", "POST")
    for bad, code in (({"parts": ["auto_light"]}, 400), ({"match_to": "a/none.jpg"}, 404),
                      ({"match_to": A, "preset_id": "soft-film"}, 400)):
        with pytest.raises(HTTPException) as err:
            bulk(server.EditBulkPayload(rel_paths=[B], edit=FINISHED, **bad))
        assert err.value.status_code == code
    assert "edit" not in _stored(proj)[B]


def test_people_are_told_apart_by_their_group_and_else_by_their_face(tmp_path, monkeypatch) -> None:
    seen: list[list[tuple[int, int]]] = []
    fit = matching.fit
    monkeypatch.setattr(matching, "fit", lambda e, a, b, same=(): seen.append(list(same)) or fit(e, a, b, same))

    def pairs(name: str, faces: dict[str, dict], rows: np.ndarray | None = None) -> list[list[tuple[int, int]]]:
        app, proj = _app(tmp_path / name, {A: FINISHED}, faces)
        if rows is not None:
            np.save(embeddings_path(proj / "picks.json"), rows)
        seen.clear()
        _route(app, "/api/edit/bulk", "POST")(server.EditBulkPayload(
            rel_paths=[B, C], edit=FINISHED, parts=[], match_to=A))
        return list(seen)
    grouped = {A: {"person_id": "p0"}, B: {"person_id": "p0"}, C: {"person_id": "p1"}}
    assert pairs("grouped", grouped) == [[(0, 0)], []]
    rows = np.random.default_rng(0).normal(size=(3, 512)).astype(np.float32)
    rows[1] = rows[0] + 0.4 * rows[1]                    # a face again, seen a little differently
    loose = {rel: {"embedding_idx": i} for i, rel in enumerate((A, B, C))}
    assert pairs("loose", loose, rows) == [[(0, 0)], []]


def test_the_editor_is_handed_the_look_and_nothing_is_saved(tmp_path) -> None:
    app, proj = _app(tmp_path, {A: FINISHED})
    bring = _route(app, "/api/edit/bring", "POST")
    got = bring(server.EditBringPayload(rel_path=B, edit={"pv": 4, "crop": OWN["crop"]}, source=A))
    assert got["edit"]["exposure"] > 1.0 and got["edit"]["clarity"] == 20
    assert got["edit"]["crop"] == editing.normalize(OWN)["crop"] and "crop" not in got["parts"]
    assert "edit" not in _stored(proj)[B]
    copied = bring(server.EditBringPayload(rel_path=B, source=A, match=False))
    assert copied["edit"]["exposure"] == 0.5


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
