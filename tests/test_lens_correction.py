"""A RAW corrected with what its file says of the lens, wherever it is shown.

    uv run pytest tests/test_lens_correction.py

The RAW is a DNG of a scene the test has bent the way a wide lens does, with the
numbers that undo it in the file, so what any route returns can be held against
the scene itself. Every one of them has to show the same picture, and an edit
from before the correction existed has to stay where it was made.
"""
from __future__ import annotations

import io
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
import rawfile
from PIL import Image
from test_lensdata import BEND, _captured, _truth, opcodes, warp_op

from pickapicka import db, editing, exifinfo, fsutil, server, srgb
from pickapicka.scorer import run_scoring

W, H = 1080, 720
BENT, PLAIN, JPEG = "bent.dng", "plain.dng", "camera.jpg"
OFF = {"pv": 4, "lens": {"profile": False}}
OLD = {"pv": 3, "exposure": 0.2}


def _route(app, path: str, method: str):
    return next(r.endpoint for r in app.routes
                if getattr(r, "path", None) == path and method in r.methods)


@pytest.fixture(scope="module")
def shoot(tmp_path_factory) -> Path:
    """A scored project of three photos: the bent RAW, one whose file says nothing
    of its lens, and a camera's JPEG."""
    root = tmp_path_factory.mktemp("lens")
    photos, proj = root / "shoot", root / "proj"
    photos.mkdir()
    rawfile.bayer(photos / BENT, _captured([BEND], w=W, h=H), extra=[(0xC74E, "B", opcodes(warp_op([BEND])))])
    rawfile.bayer(photos / PLAIN, _captured([BEND], w=W, h=H))
    Image.fromarray(_levels(_truth(w=W, h=H))).save(photos / JPEG, quality=97)
    (proj / ".cache").mkdir(parents=True)
    run_scoring(photos, "", proj / "picks.json", with_faces=False, progress_cb=lambda *a: None,
                project_dir=proj, subject_classes=[], detect_faces=False)
    return proj


@pytest.fixture
def opened(shoot, tmp_path):
    """The project afresh, with `edits` on its photos: opened(edits) gives the app."""
    def go(edits: dict[str, dict] | None = None, **more):
        data = db.load(shoot / "picks.json")
        for p in data["photos"]:
            p["decision"] = "pick"
            p.update(more.get("every", {}))
            if edits and p["rel_path"] in edits:
                p.update(edit=edits[p["rel_path"]], edited_at="2026-10-01T09:00:00")
        proj = tmp_path / "proj"
        shutil.copytree(shoot, proj, dirs_exist_ok=True)
        db.save(proj / "picks.json", data)
        app = server.create_app()
        _route(app, "/api/project/open", "POST")(server.OpenProjectPayload(project_dir=str(proj)))
        state, deadline = _route(app, "/api/state", "GET"), time.monotonic() + 30
        while state()["opening"]["running"]:
            assert time.monotonic() < deadline
            time.sleep(0.02)
        assert state()["opening"]["error"] is None, state()["opening"]["error"]
        return app
    return go


def _levels(light: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(srgb.from_linear(light.astype(np.float32)), 0, 1) * 255).astype(np.uint8)


def _picture(res) -> np.ndarray:
    if hasattr(res, "path"):
        with Image.open(res.path) as im:
            return np.asarray(im.convert("RGB"))
    with Image.open(io.BytesIO(res.body)) as im:
        return np.asarray(im.convert("RGB"))


def _apart(img: np.ndarray, of: np.ndarray) -> float:
    """How far apart two pictures are, in levels, all but the last hundredth of it
    and leaving out the very edge."""
    h, w = img.shape[:2]
    of = cv2.resize(of, (w, h), interpolation=cv2.INTER_AREA) if of.shape != img.shape else of
    m = max(4, w // 40)
    return float(np.percentile(np.abs(img.astype(int) - of)[m:-m, m:-m], 99))


STRAIGHT, CAPTURED = _levels(_truth(w=W, h=H)), _levels(_captured([BEND], w=W, h=H))
NEAR, FAR = 5.0, 15.0          # levels
assert _apart(CAPTURED, STRAIGHT) > 2 * FAR


def _is(img: np.ndarray, what: np.ndarray) -> None:
    other = CAPTURED if what is STRAIGHT else STRAIGHT
    assert _apart(img, what) < NEAR and _apart(img, other) > FAR, (_apart(img, what), _apart(img, other))


def _preview(app, edit: dict, rel: str = BENT, **kw) -> np.ndarray:
    return _picture(_route(app, "/api/edit/preview", "POST")(server.EditPreviewPayload(rel_path=rel, edit=edit, **kw)))


def _viewer(app, rel: str = BENT, **kw) -> np.ndarray:
    return _picture(_route(app, "/img/{rel_path:path}", "GET")(rel, **{"edge": None, "original": False, **kw}))


def _tile(app, rel: str = BENT) -> np.ndarray:
    return _picture(_route(app, "/thumb/{rel_path:path}", "GET")(rel))


def _export(app, out: Path) -> dict[str, np.ndarray]:
    _route(app, "/api/export/picks", "POST")(server.ExportPayload(target_dir=str(out), mode="flat"))
    deadline = time.monotonic() + 60
    status = _route(app, "/api/export/status", "GET")
    while status()["running"]:
        assert time.monotonic() < deadline
        time.sleep(0.02)
    assert status()["error"] is None, status()["error"]
    return {p.name: np.asarray(Image.open(p).convert("RGB")) for p in out.rglob("*.jpg")}


def _photo(app, rel: str = BENT) -> dict:
    return next(p for p in _route(app, "/api/db", "GET")()["photos"] if p["rel_path"] == rel)


# ----- one picture everywhere -----------------------------------------------

@pytest.mark.parametrize("edit, what", [(None, STRAIGHT), ({"pv": 4, "temp": 0.001}, STRAIGHT), (OFF, CAPTURED),
                                        ({"pv": 3, "temp": 0.001}, CAPTURED),
                                        ({"pv": 3, "lens": {"profile": True}}, STRAIGHT)],
                         ids=["unedited", "edited", "switched off", "from before", "from before, switched on"])
def test_every_way_of_seeing_it_shows_the_same_picture(opened, tmp_path, edit, what) -> None:
    app = opened({BENT: edit} if edit else None)
    _is(_viewer(app), what)
    _is(_tile(app), what)
    _is(_export(app, tmp_path / "out")["bent.jpg"], what)
    here = edit or {}
    fit = _preview(app, here)
    _is(fit, what)
    _is(_preview(app, here, fit_edge=600), what)
    _is(_preview(app, here, fit_edge=900, sharp=True), what)
    _is(_preview(app, here, max_edge=300), what)
    x0, y0, w, h = 0.05, 0.6, 0.3, 0.35                       # near a corner, where the lens bends most
    window = _preview(app, here, roi=[x0, y0, w, h], out_w=round(w * W))
    part = what[round(y0 * H):round(y0 * H) + window.shape[0], round(x0 * W):round(x0 * W) + window.shape[1]]
    assert _apart(window, part) < NEAR


def test_a_drag_of_the_switch_follows_it(opened) -> None:
    """A draft is corrected on the fly when the optics are what is being moved."""
    app = opened()
    _is(_preview(app, {"pv": 4}), STRAIGHT)
    _is(_preview(app, OFF, max_edge=300), CAPTURED)
    _is(_preview(app, {"pv": 4}, max_edge=300), STRAIGHT)


def test_a_photo_whose_file_says_nothing_is_as_it_was(opened, tmp_path) -> None:
    app = opened()
    _is(_viewer(app, PLAIN), CAPTURED)
    _is(_tile(app, PLAIN), CAPTURED)
    out = _export(app, tmp_path / "out")
    _is(out["plain.jpg"], CAPTURED)
    # A JPEG is the camera's own correction already, and is not even written anew.
    assert (tmp_path / "out" / JPEG).read_bytes() == (Path(db.load(tmp_path / "proj" / "picks.json")["photo_root"]) / JPEG).read_bytes()


def test_the_lens_and_what_it_does_are_told(opened) -> None:
    ask = _route(opened(), "/api/lens", "GET")
    said = ask(BENT)["data"]
    assert said == {"distortion": pytest.approx(4.85, abs=0.05), "stops": 0.0, "fringing": 0.0}
    assert ask(PLAIN)["data"] is None and ask(JPEG)["data"] is None


# ----- edits that were there before -----------------------------------------

def test_an_edit_from_before_is_brought_over_without_moving_it(opened) -> None:
    app = opened({BENT: OLD})
    up = _route(app, "/api/edit/upgrade", "POST")(server.EditSavePayload(rel_path=BENT, edit=OLD))["edit"]
    assert up["pv"] == editing.PROCESS_VERSION and not editing.uses_lens_data(up)
    assert _apart(_preview(app, up), _preview(app, OLD)) <= 3
    # On a photo with nothing to correct there is no switch to leave behind.
    plain = _route(app, "/api/edit/upgrade", "POST")(server.EditSavePayload(rel_path=PLAIN, edit=OLD))["edit"]
    assert plain["pv"] == editing.PROCESS_VERSION and plain["lens"] is None


def test_a_quick_edit_leaves_the_lens_as_it_was(opened) -> None:
    app = opened({BENT: OLD})
    quick = _route(app, "/api/edit/quick", "POST")
    got = quick(server.QuickEditPayload(rel_paths=[BENT, PLAIN], by={"shadows": 1.0}))["photos"]
    assert got[BENT]["edit"]["pv"] == 4 and not editing.uses_lens_data(got[BENT]["edit"])
    assert not editing.normalize(got[PLAIN]["edit"])["lens"]
    app = opened()
    got = quick_new = _route(app, "/api/edit/quick", "POST")(
        server.QuickEditPayload(rel_paths=[BENT], by={"exposure": 0.25}))["photos"][BENT]
    assert editing.uses_lens_data(got["edit"])
    back = _route(app, "/api/edit/quick", "POST")(server.QuickEditPayload(rel_paths=[BENT], by={"exposure": -0.25}))
    assert "edit" not in back["photos"][BENT], "stepped back to nothing, and corrected still"
    _is(_viewer(app), STRAIGHT)
    assert quick_new is got


@pytest.mark.parametrize("own, corrected", [(None, True), ({"pv": 4, "exposure": 0.1}, True), (OFF, False), (OLD, False)],
                         ids=["unedited", "edited", "switched off", "from before"])
def test_what_is_laid_on_a_photo_does_not_change_its_lens(opened, own, corrected) -> None:
    """A preset or an added edit, made before the correction or since."""
    for look in ({"pv": 2, "temp": 10}, {"pv": 4, "temp": 10}, {**OFF, "temp": 10}):
        app = opened({BENT: own} if own else None)
        pid = _route(app, "/api/presets", "POST")(server.PresetSavePayload(
            name="Warm", edit=look, parts=["color"]))["preset"]["id"]
        laid = _route(app, "/api/presets/apply", "POST")(server.PresetApplyPayload(
            rel_path=BENT, edit=own or {}, preset_id=pid))["edit"]
        assert editing.uses_lens_data(laid) == corrected, (look, "a preset")
        bulk = _route(app, "/api/edit/bulk", "POST")
        bulk(server.EditBulkPayload(rel_paths=[BENT], edit=look, mode="add"))
        assert editing.uses_lens_data(_photo(app)["edit"]) == corrected, (look, "an added edit")
        app = opened({BENT: own} if own else None)
        _route(app, "/api/edit/bulk", "POST")(server.EditBulkPayload(rel_paths=[BENT], preset_id=pid))
        assert editing.uses_lens_data(_photo(app)["edit"]) == corrected, (look, "a preset on many")


def test_a_preset_of_the_lens_is_what_the_lens_becomes(opened) -> None:
    app = opened()
    pid = _route(app, "/api/presets", "POST")(server.PresetSavePayload(
        name="Bent", edit={**OFF, "lens": {"profile": False, "distortion": 5}}, parts=["lens"]))["preset"]["id"]
    laid = _route(app, "/api/presets/apply", "POST")(server.PresetApplyPayload(
        rel_path=BENT, edit={}, preset_id=pid))["edit"]
    assert laid["lens"]["distortion"] == 5 and not editing.uses_lens_data(laid)


def test_a_whole_edit_is_copied_as_it_is(opened) -> None:
    app = opened()
    bulk = _route(app, "/api/edit/bulk", "POST")
    bulk(server.EditBulkPayload(rel_paths=[BENT, PLAIN], edit={**OFF, "temp": 10}))
    assert not editing.uses_lens_data(_photo(app)["edit"])
    assert _photo(app, PLAIN)["edit"].get("lens") is None, "a switch that says nothing there is not kept"
    bulk(server.EditBulkPayload(rel_paths=[BENT], edit={"pv": 4, "temp": 10}))
    assert editing.uses_lens_data(_photo(app)["edit"])


def test_saving_the_switch_alone_is_an_edit_and_its_undoing_is_not(opened) -> None:
    app = opened()
    save = _route(app, "/api/edit", "POST")
    save(server.EditSavePayload(rel_path=BENT, edit=OFF))
    assert _photo(app)["edit"]["lens"]["profile"] is False
    save(server.EditSavePayload(rel_path=BENT, edit={"pv": 4, "lens": {"profile": True}}))
    assert "edit" not in _photo(app)
    save(server.EditSavePayload(rel_path=PLAIN, edit=OFF))
    assert "edit" not in _photo(app, PLAIN)


# ----- what is measured on the frame ----------------------------------------

def test_the_original_to_compare_with_does_not_move(opened) -> None:
    app = opened({BENT: {"pv": 4, "saturation": -100, "crop": {"x": 0.2, "y": 0.2, "w": 0.5, "h": 0.5}}})
    _is(_viewer(app, original=True), STRAIGHT)
    app = opened({BENT: {"pv": 3, "saturation": -100}})
    _is(_viewer(app, original=True), CAPTURED)


@pytest.mark.parametrize("edit, what", [({}, STRAIGHT), ({"pv": 4}, STRAIGHT), (OFF, CAPTURED), ({"pv": 2}, CAPTURED)])
def test_a_colour_is_picked_off_the_picture_that_is_shown(opened, edit, what) -> None:
    app = opened()
    pick = _route(app, "/api/edit/sample", "POST")
    for x, y in ((0.06, 0.08), (0.93, 0.1), (0.9, 0.9)):
        got = pick(server.NeutralPickPayload(rel_path=BENT, x=x, y=y, edit=edit))["color"]
        shown, other = (np.array(editing.sample_color(img, x, y))
                        for img in (what, CAPTURED if what is STRAIGHT else STRAIGHT))
        assert np.abs(got - shown).sum() < 0.35 * np.abs(got - other).sum(), (got, shown, other)


def test_a_layer_by_colour_lies_where_the_colour_is(opened) -> None:
    app = opened()
    probe = {"type": "range", "enabled": True, "adj": {"exposure": 1}, "range_luma": {"lo": 62, "hi": 100, "feather_lo": 0}}
    show = _route(app, "/api/mask/preview", "POST")

    def tint(edit) -> np.ndarray:
        with Image.open(io.BytesIO(show(server.MaskPreviewPayload(rel_path=BENT, mask=probe, edit=edit)).body)) as im:
            return np.asarray(im)[..., 3]
    for edit, shown, other in (({"pv": 4}, STRAIGHT, CAPTURED), (OFF, CAPTURED, STRAIGHT)):
        cover = tint(edit) > 128
        assert 0.05 < cover.mean() < 0.6
        shared = []
        for img in (shown, other):           # with the brightest part of each picture, as large as what is covered
            light = cv2.cvtColor(cv2.resize(img, cover.shape[::-1], interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB)[..., 0]
            bright = light > np.percentile(light, 100 * (1 - cover.mean()))
            shared.append((cover & bright).sum() / (cover | bright).sum())
        assert shared[0] > 0.93 and shared[1] < 0.87, shared


# ----- tiles and copies -----------------------------------------------------

def test_a_tile_made_while_the_raw_was_away_is_made_again(opened, shoot, tmp_path) -> None:
    """Without the file its lens is not known, and the drive may be plugged in
    later; what was made with it is kept for when it is out."""
    raw_file = Path(db.load(shoot / "picks.json")["photo_root"]) / BENT
    aside = tmp_path / BENT
    fsutil.retry_busy(lambda: raw_file.rename(aside))
    try:
        app = opened()
        _is(_tile(app), CAPTURED)
    finally:
        fsutil.retry_busy(lambda: aside.rename(raw_file))
    _is(_tile(app), STRAIGHT)
    fsutil.retry_busy(lambda: raw_file.rename(aside))
    try:
        _is(_tile(app), STRAIGHT)
    finally:
        fsutil.retry_busy(lambda: aside.rename(raw_file))


def test_the_name_of_a_lens_is_filled_in_once(opened, monkeypatch) -> None:
    """A project scored before the RAW's own tags were read for it."""
    asked = []
    monkeypatch.setattr(exifinfo, "raw_lens", lambda path: asked.append(path.name) or ("Test 24mm" if path.name == BENT else ""))
    monkeypatch.setattr(server, "_warm_thumbs", lambda ctx: None)       # the tiles ask too, whenever they get to it
    app = opened(every={"exif": dict(exifinfo.EMPTY)})
    ask = _route(app, "/api/lens", "GET")
    assert [ask(BENT)["name"], ask(BENT)["name"], ask(PLAIN)["name"], ask(PLAIN)["name"], ask(JPEG)["name"]] \
        == ["Test 24mm", "Test 24mm", "", "", ""]
    assert asked == [BENT, PLAIN]
    assert _photo(app)["exif"]["lens"] == "Test 24mm"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
