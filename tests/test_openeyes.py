"""Open eyes: a face's eyes from another frame where they are open (openeyes.py), the
repair they become (healing.py), and what the editor asks the server for.

    uv run pytest tests/test_openeyes.py

The heads are made up (madeface.py), so where everything has to land is known exactly
and none of this needs the model.
"""
from __future__ import annotations

import base64
import dataclasses
import io
import time

import cv2
import madeface
import numpy as np
import pytest
from fastapi import HTTPException
from PIL import Image

from pickapicka import db, editing, facemesh, healing, openeyes, presets, server, srgb
from pickapicka.lensdata import RADII, LensData
from pickapicka.scorer import embeddings_path, run_scoring

W, H = 640, 480
FID = "ab" * 32


def _lit(strength: float, sideways: float, tint: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> np.ndarray:
    """Light that grows across the frame."""
    return strength * np.exp(sideways * np.linspace(-1.0, 1.0, W))[None, :, None] * np.array(tint)


HERE, THERE = _lit(0.7, 0.5), _lit(1.4, -0.3, (1.15, 1.0, 0.85))
_AT = dict(scale=120, at=(300, 250), turn=(0, 0, 3))
SHUT, TRUE = (madeface.placed(madeface.head(lid), **_AT) for lid in (madeface.SHUT, madeface.OPEN))
OTHER = madeface.placed(madeface.head(), 150, (330, 230), (6, -4, -5))


@pytest.fixture(scope="module")
def shot() -> np.ndarray:
    """Somebody blinked."""
    return madeface.draw([SHUT], (W, H), HERE, noise=3.0)


@pytest.fixture(scope="module")
def patch(shot) -> openeyes.Patch:
    """Their eyes from a frame closer up, turned and leaning another way, in other
    light and without the grain."""
    return openeyes.open_eyes(shot, SHUT, madeface.draw([OTHER], (W, H), THERE, noise=0.4, seed=1), OTHER)


def _on(img: np.ndarray, patch: openeyes.Patch) -> np.ndarray:
    """The photo with the repair on it, uint8."""
    out = healing.apply_healing(srgb.to_float(img), {"ops": [openeyes.op_for(patch, FID, "b.jpg")]},
                                fills={FID: patch.rgba})
    return srgb.from_float(out, np.uint8)


def _round_eyes(mesh: facemesh.Mesh, more: float) -> np.ndarray:
    """Pixels within `more` of an eye's width of either eye's middle."""
    yy, xx = np.mgrid[0:H, 0:W]
    out = np.zeros((H, W), bool)
    for eye in facemesh.EYES:
        a, b = mesh.points[eye["outer"]], mesh.points[eye["inner"]]
        out |= np.hypot(xx - (a + b)[0] / 2, yy - (a + b)[1] / 2) < more * np.linalg.norm(a - b)
    return out


# ----- lining up --------------------------------------------------------------

def _off(m: list[np.ndarray], theirs: facemesh.Mesh, mine: facemesh.Mesh) -> float:
    """How far off the eyes land, of an eye's width."""
    miss = [np.linalg.norm(openeyes._apply(k, theirs.points[[e["outer"], e["inner"]]]) - mine.points[[e["outer"], e["inner"]]],
                           axis=1).max() for k, e in zip(m, facemesh.EYES)]
    return max(miss) / openeyes._eye_width(mine)


@pytest.mark.parametrize("turn", [(0, 0, 0), (0, 0, 25), (10, 0, 0), (-6, 8, -12)])
def test_the_eyes_land_where_the_head_takes_them(turn) -> None:
    theirs = madeface.placed(madeface.head(), 170, (410, 190), turn)
    assert _off(openeyes.line_up(SHUT, theirs), theirs, SHUT) < 0.01


def test_a_shut_lid_does_not_move_them() -> None:
    """Shut eyes are placed as open ones are: no point an eyelid moves is gone by."""
    a, b = openeyes.line_up(SHUT, OTHER), openeyes.line_up(TRUE, OTHER)
    assert np.allclose(a, b, atol=1e-9)


def test_two_frames_are_compared_by_how_the_head_is_held() -> None:
    match = openeyes.compare(SHUT, madeface.placed(madeface.head(), 80, (200, 200), (8, 0, 40)))
    assert match.degrees == pytest.approx(8.0, abs=0.1), "leaning over does not count"
    assert match.grow == pytest.approx(1.5, abs=0.01) and match.misfit < 0.01
    assert match.why_not is None


def _somebody_else() -> facemesh.Mesh:
    points = madeface.head() * [1.0, 1.25, 1.6]
    points[:, 0] *= 1.0 + 0.25 * points[:, 1]
    return madeface.placed(points, 120, (300, 250))


@pytest.mark.parametrize("theirs, why", [
    (madeface.placed(madeface.head(), 120, (300, 250), (16, 0, 0)), "turned"),
    (madeface.placed(madeface.head(), 50, (300, 250)), "small"),
    (madeface.placed(madeface.head(madeface.SHUT), 120, (300, 250)), "not open"),
    (_somebody_else(), "line up"),
])
def test_a_frame_that_cannot_give_them_says_why(shot, theirs, why) -> None:
    with pytest.raises(openeyes.CannotOpen, match=why):
        openeyes.open_eyes(shot, SHUT, shot, theirs)


# ----- the patch ----------------------------------------------------------------

def test_the_photo_comes_out_as_if_they_had_not_blinked(shot, patch) -> None:
    truth = madeface.draw([TRUE], (W, H), HERE, noise=3.0)
    near = _round_eyes(SHUT, 0.75)
    apart = lambda img: float(np.abs(cv2.GaussianBlur(img, (0, 0), 1.0).astype(int)
                                     - cv2.GaussianBlur(truth, (0, 0), 1.0))[near].mean())
    assert apart(shot) > 8.0 and apart(_on(shot, patch)) < 2.0, (apart(shot), apart(_on(shot, patch)))


def test_the_lashes_of_the_shut_eye_are_gone(shot, patch) -> None:
    """Past the outer corner too, where they reach the furthest."""
    out, truth = _on(shot, patch), madeface.draw([TRUE], (W, H), HERE)
    for eye in facemesh.EYES:
        a, b = SHUT.points[eye["outer"]], SHUT.points[eye["inner"]]
        x, y = np.rint(a + 0.15 * (a - b) + [0.0, 0.05 * np.linalg.norm(a - b)]).astype(int)
        spot = np.s_[y - 3:y + 4, x - 2:x + 3]
        dark = lambda img: float(truth[spot].mean() - img[spot].mean())
        assert dark(shot) > 10 and dark(out) < 3, (dark(shot), dark(out))


def test_brows_and_background_keep_their_pixels(shot, patch) -> None:
    out = _on(shot, patch)
    for k in range(2):
        brow = openeyes._polygon((H, W), SHUT.points[list(openeyes._BROW[k])]) > 0
        assert np.array_equal(out[brow], shot[brow])
    face = openeyes._polygon((H, W), SHUT.points[list(openeyes._OUTLINE)])
    past = openeyes._inside(255 - face) > sum(openeyes._EDGE) * openeyes._eye_width(SHUT) + 2
    assert np.array_equal(out[past], shot[past])
    changed = np.abs(out.astype(int) - shot).max(axis=2) > 0
    assert not changed[~_round_eyes(SHUT, 1.3)].any()


@pytest.mark.parametrize("yaw", [40, -40])
def test_what_is_behind_a_turned_face_stays(yaw) -> None:
    """The far eye is right at the edge of the face, and past it is another room."""
    mine = madeface.placed(madeface.head(madeface.SHUT), 120, (300, 250), (yaw, 0, 0))
    theirs = madeface.placed(madeface.head(), 125, (320, 240), (yaw - 2, 2, 0))
    img = madeface.draw([mine], (W, H))
    out = _on(img, openeyes.open_eyes(img, mine, madeface.draw([theirs], (W, H), wall=(0.7, 0.7, 0.2)), theirs))
    outside = openeyes._inside(255 - openeyes._polygon((H, W), mine.points[list(openeyes._OUTLINE)]))
    past = outside > openeyes._EDGE[0] * openeyes._eye_width(mine) + 1.0
    assert np.array_equal(out[past], img[past])


def test_the_eyes_have_the_photos_grain(shot, patch) -> None:
    """On the skin just under an eye, all of it from the other frame."""
    out = _on(shot, patch)
    for eye in facemesh.EYES:
        a, b = SHUT.points[eye["outer"]], SHUT.points[eye["inner"]]
        x, y = np.rint((a + b) / 2 + [0.0, 0.42 * np.linalg.norm(a - b)]).astype(int)
        spot = np.s_[y - 5:y + 5, x - 14:x + 14]
        clean = lambda img: img[spot].mean(axis=2) - cv2.blur(img.mean(axis=2), (5, 5))[spot]
        assert clean(out).std() == pytest.approx(clean(shot).std(), rel=0.35)


def test_the_stroke_reaches_all_of_the_patch(patch) -> None:
    op = healing.normalize_op(openeyes.op_for(patch, FID, "b.jpg"))
    whole = healing.region_mask({**op, "feather": 0.0}, W, H)
    (x0, y0, x1, y1), hole = whole
    reached = np.zeros((H, W), bool)
    reached[y0:y1, x0:x1] = hole
    bx, by = round(patch.box[0] * W), round(patch.box[1] * H)
    h, w = patch.rgba.shape[:2]
    assert reached[by:by + h, bx:bx + w][patch.rgba[..., 3] > 0].all()
    assert not patch.rgba[[0, -1], :, 3].any() and not patch.rgba[:, [0, -1], 3].any(), "clear all round"


def test_other_sizes_and_windows_agree(shot, patch) -> None:
    op = {"ops": [openeyes.op_for(patch, FID, "b.jpg")]}
    whole = healing.apply_healing(srgb.to_float(shot), op, fills={FID: patch.rgba})
    x0, y0, x1, y1 = 200, 170, 420, 280
    window = healing.apply_healing(srgb.to_float(shot[y0:y1, x0:x1]), op, roi=(x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H),
                                   fills={FID: patch.rgba})
    assert np.abs(window - whole[y0:y1, x0:x1])[8:-8, 8:-8].max() < 1 / 255
    half = lambda img: cv2.resize(img, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    small = healing.apply_healing(half(srgb.to_float(shot)), op, fills={FID: patch.rgba})
    soft = lambda img: cv2.GaussianBlur(img, (0, 0), 1.0)         # the grain falls between the pixels
    apart = np.abs(soft(small) - soft(half(whole)))[np.abs(half(whole) - half(srgb.to_float(shot))).max(axis=2) > 0] * 255
    assert apart.mean() < 0.5 and np.percentile(apart, 99) < 5, "half a pixel out of place is 0.7 and 7.8"


# ----- the repair -----------------------------------------------------------------

def test_the_repair_keeps_the_photo_its_eyes_are_from(patch) -> None:
    ai = {"kind": "heal", "points": [[0.4, 0.4]], "radius": 0.02, "method": "ai",
          "fill": {"id": "cd" * 32, "box": [0.3, 0.3, 0.5, 0.5], "model": "aifill", "source": "x.jpg"}}
    edit = editing.normalize({"healing": {"ops": [openeyes.op_for(patch, FID, "b.jpg"), ai]}})
    eyes, fill = edit["healing"]["ops"]
    assert eyes["fill"] == {"id": FID, "box": patch.box, "model": "eyes", "source": "b.jpg"}
    assert "source" not in fill["fill"], "a model made that one"
    assert editing.normalize(edit) == edit
    assert healing.fill_ids(healing.opened_eyes(edit["healing"])) == [FID]
    assert healing.opened_eyes({"ops": [ai]}) is None and healing.opened_eyes(None) is None
    assert healing.opened_eyes({"ops": [{**eyes, "enabled": False}]}) is None
    assert presets.bring({}, edit, ["healing"])["healing"] is None, "they stay with their photo"


# ----- where a face was captured ------------------------------------------------

def _barrel() -> LensData:
    warp = np.repeat((0.97 + 0.04 * RADII ** 2)[:, None], 3, axis=1)
    return LensData(warp.astype(np.float32), None, None, (0.02, -0.01))


@pytest.mark.parametrize("edit", [
    {"pv": 4},
    {"pv": 4, "lens": {"profile": False, "distortion": 30}},
    {"pv": 4, "transform": {"vertical": 25, "rotate": 4, "scale": 110}},
    {"pv": 1, "lens": {"distortion": -20}, "transform": {"horizontal": -15}},
])
def test_places_go_back_to_where_they_were_captured(edit) -> None:
    """Each pixel of the frame says where it is, so a corrected one tells where it was
    read from."""
    yy, xx = np.mgrid[0:H, 0:W]
    frame = np.stack([4000.0 * xx / (W - 1), 4000.0 * yy / (H - 1), np.zeros((H, W))], axis=2).round().astype(np.uint16)
    out = editing.apply_optics(frame, edit, lens_data=_barrel())
    at = np.array([[x, y] for x in (150, 320, 500) for y in (120, 240, 370)])
    got = editing.captured_at((at + 0.5) / [W, H], frame, edit, _barrel()) * [W, H] - 0.5
    want = out[at[:, 1], at[:, 0], :2] / 4000.0 * [W - 1, H - 1]
    assert np.abs(got - want).max() < 0.6, np.abs(got - want).max(axis=0)
    assert np.abs(want - at).max() > 3, "the corrections do move them"


# ----- the server ------------------------------------------------------------------

BIG = (1200, 900)
BLINK, GOOD, TURNED, LOOKALIKE = "blink.jpg", "good.jpg", "turned.jpg", "two.jpg"
HEADS = {
    BLINK: [madeface.placed(madeface.head(madeface.SHUT), 180, (420, 430))],
    GOOD: [madeface.placed(madeface.head(), 190, (620, 450), (5, 0, 2))],
    TURNED: [madeface.placed(madeface.head(), 190, (800, 480), (25, 0, 0))],
    LOOKALIKE: [madeface.placed(madeface.head(), 170, (260, 520)), madeface.placed(madeface.head(), 170, (900, 380), (3, 0, 0))],
}


def _route(app, path: str, method: str):
    return next(r.endpoint for r in app.routes if getattr(r, "path", None) == path and method in r.methods)


@pytest.fixture
def opened(tmp_path, monkeypatch):
    """A project of the four photos, all of its faces put into one person, with a
    reader of faces that knows where they are."""
    photos, proj = tmp_path / "shoot", tmp_path / "proj"
    photos.mkdir()
    exif = Image.Exif()
    for k, (rel, meshes) in enumerate(HEADS.items()):
        exif.get_ifd(0x8769)[36867] = f"2026:10:03 10:00:0{k}"
        Image.fromarray(madeface.draw(meshes, BIG, 0.8 + 0.1 * k, noise=1.0, seed=k)).save(photos / rel, quality=95, exif=exif)
    (proj / ".cache").mkdir(parents=True)
    run_scoring(photos, "", proj / "picks.json", with_faces=False, progress_cb=lambda *a: None,
                project_dir=proj, subject_classes=[], detect_faces=False)
    data = db.load(proj / "picks.json")
    at = 0
    for p in sorted(data["photos"], key=lambda p: list(HEADS).index(p["rel_path"])):
        k = p["width"] / BIG[0]
        p["faces"] = []
        for mesh in HEADS[p["rel_path"]]:
            p["faces"].append({"bbox_xywh": [v * k for v in madeface.box(mesh)], "ear": None, "det_score": 0.9,
                               "person_id": "p0", "embedding_idx": at,
                               "eyes": {"shut": mesh.shut, "blink": list(mesh.blink), "gap": list(mesh.gap)}})
            at += 1
    db.save(proj / "picks.json", data)
    rows = np.random.default_rng(0).normal(size=(at, 512)).astype(np.float32)
    rows[1], rows[4] = rows[0] + 0.3 * rows[1], rows[0] + 0.3 * rows[4]        # the person of the blink again
    np.save(embeddings_path(proj / "picks.json"), rows)

    def read(rgb, box, roll=0.0, passes=3):
        k = rgb.shape[1] / BIG[0]
        middle = np.array([box[0] + box[2] / 2, box[1] + box[3] / 2]) / k
        every = [m for meshes in HEADS.values() for m in meshes]
        mesh = min(every, key=lambda m: np.linalg.norm(np.add(madeface.box(m)[:2], np.multiply(madeface.box(m)[2:], 0.5)) - middle))
        return dataclasses.replace(mesh, points=mesh.points * k, depth=mesh.depth * k)
    monkeypatch.setattr(facemesh, "read", read)
    monkeypatch.setattr(facemesh, "is_ready", lambda: True)
    x, y, w, h = madeface.box(HEADS[BLINK][0])
    frames: list[np.ndarray] = []
    monkeypatch.setattr(server.portrait_mod, "analyze", lambda frame: frames.append(frame) or [
        {"box": [x / BIG[0], y / BIG[1], w / BIG[0], h / BIG[1]]}])
    app = server.create_app()
    _route(app, "/api/project/open", "POST")(server.OpenProjectPayload(project_dir=str(proj)))
    deadline = time.monotonic() + 30
    while not _route(app, "/api/state", "GET")()["opening"]["ready"]:
        assert time.monotonic() < deadline
        time.sleep(0.02)
    return app, proj, frames


def _picture(url: str) -> np.ndarray:
    head, data = url.split(",", 1)
    assert head == "data:image/jpeg;base64"
    with Image.open(io.BytesIO(base64.b64decode(data))) as im:
        return np.asarray(im.convert("RGB"))


def test_the_frames_offered_are_the_ones_that_fit(opened) -> None:
    app, _, _ = opened
    got = _route(app, "/api/edit/eyes", "POST")(server.EyesPayload(rel_path=BLINK, edit={"pv": 4}, face=0))
    # Two people were taken for one: of the two in the last photo, only the one more like this face.
    assert {(p["rel_path"], p["face"]) for p in got["photos"]} == {(GOOD, 0), (LOOKALIKE, 1)}
    assert got["shut"] and got["looked"] == 3 and got["why"] is None
    assert {p["rel_path"]: p["seconds"] for p in got["photos"]} == {GOOD: 1.0, LOOKALIKE: 3.0}
    for url in [got["image"], *(p["image"] for p in got["photos"])]:
        assert _picture(url).shape == (*server._EYES_CROP[::-1], 3)


def test_there_being_none_is_explained(opened) -> None:
    app, _, _ = opened
    find = _route(app, "/api/edit/eyes", "POST")
    ask = server.EyesPayload(rel_path=BLINK, edit={"pv": 4}, face=0)
    photos = app.state.ctx.photo_index
    for rel in (GOOD, LOOKALIKE):
        for f in photos[rel]["faces"]:
            f["person_id"] = "p1"
    got = find(ask)
    assert got["photos"] == [] and "turned" in got["why"]
    photos[TURNED]["faces"][0]["eyes"] = {"shut": True, "blink": [0.9, 0.9], "gap": [0.03, 0.03]}
    assert "not open" in find(ask)["why"]
    photos[TURNED]["faces"][0]["person_id"] = "p1"
    assert "no other photo" in find(ask)["why"]
    photos[BLINK]["faces"] = []
    assert "does not have this face" in find(ask)["why"]
    with pytest.raises(HTTPException) as err:
        find(server.EyesPayload(rel_path=BLINK, edit={"pv": 4}, face=1))
    assert err.value.status_code == 404


def test_somebody_in_no_group_is_looked_for_by_their_face(opened) -> None:
    app, _, _ = opened
    for p in app.state.ctx.data["photos"]:
        for f in p["faces"]:
            f["person_id"] = None
    got = server._same_person(app.state.ctx, BLINK, 0)
    assert sorted(got) == [(GOOD, 0), (LOOKALIKE, 1)]


def test_opening_them_makes_a_repair_every_view_shows(opened) -> None:
    app, proj, frames = opened
    ctx = app.state.ctx
    op = _route(app, "/api/edit/eyes/open", "POST")(server.OpenEyesPayload(
        rel_path=BLINK, edit={"pv": 4}, face=0, source=GOOD, source_face=0))["op"]
    assert op["fill"]["source"] == GOOD and (ctx.fills_root / f"{op['fill']['id']}.png").is_file()
    assert "edit" not in ctx.photo_index[BLINK], "nothing is saved by asking"
    edit = editing.normalize({"pv": 4, "healing": {"ops": [op]}})
    truth = madeface.draw([madeface.placed(madeface.head(), 180, (420, 430))], BIG, 0.8)
    x0, y0, x1, y1 = 290, 340, 550, 430           # the eyes, in full-size pixels

    def off(img: np.ndarray) -> float:
        """How far a view of the whole photo is from their having been open, in levels."""
        k = img.shape[1] / BIG[0]
        spot = np.s_[int(y0 * k):int(y1 * k), int(x0 * k):int(x1 * k)]
        return float(np.abs(img.astype(int) - cv2.resize(truth, img.shape[1::-1], interpolation=cv2.INTER_AREA))[spot].mean())

    def shown(path: str, method: str, *args) -> np.ndarray:
        res = _route(app, path, method)(*args)
        with Image.open(res.path if hasattr(res, "path") else io.BytesIO(res.body)) as im:
            return np.asarray(im.convert("RGB"))
    preview = lambda e, **kw: shown("/api/edit/preview", "POST", server.EditPreviewPayload(rel_path=BLINK, edit=e, **kw))
    _route(app, "/api/edit", "POST")(server.EditSavePayload(rel_path=BLINK, edit=edit))
    views = {"preview": off(preview(edit)), "draft": off(preview(edit, max_edge=600)),
             "tile": off(shown("/thumb/{rel_path:path}", "GET", BLINK)),
             "export": off(shown("/api/export/one/{rel_path:path}", "GET", BLINK))}
    window = preview(edit, roi=[x0 / BIG[0], y0 / BIG[1], (x1 - x0) / BIG[0], (y1 - y0) / BIG[1]], out_w=x1 - x0)
    views["1:1"] = float(np.abs(window.astype(int) - truth[y0:y1, x0:x1]).mean())
    blinked = off(preview({"pv": 4}))
    assert max(views.values()) < 0.35 * blinked, (blinked, views)
    # Whitening the eyes needs them found open, so faces are looked for with the repair in place.
    frames.clear()
    ctx.faces_for(BLINK, edit)
    assert off(frames[-1]) < 0.35 * blinked


def test_a_frame_that_does_not_fit_is_refused_by_name(opened) -> None:
    app, _, _ = opened
    ask = _route(app, "/api/edit/eyes/open", "POST")
    for source, code in ((TURNED, 409), ("gone.jpg", 404)):
        with pytest.raises(HTTPException) as err:
            ask(server.OpenEyesPayload(rel_path=BLINK, edit={"pv": 4}, face=0, source=source, source_face=0))
        assert err.value.status_code == code
    assert not list(app.state.ctx.fills_root.glob("*.png"))


def test_without_the_model_it_is_asked_for(opened, monkeypatch) -> None:
    app, _, _ = opened
    monkeypatch.setattr(facemesh, "is_ready", lambda: False)
    with pytest.raises(server.ModelMissing):
        _route(app, "/api/edit/eyes", "POST")(server.EyesPayload(rel_path=BLINK, edit=None, face=0))


def test_the_panel_is_told_whose_eyes_are_shut(opened) -> None:
    app, _, _ = opened
    faces = _route(app, "/api/edit/faces", "POST")
    assert [f["shut"] for f in faces(server.FacesPayload(rel_path=BLINK, edit={"pv": 4}))["faces"]] == [True]
    app.state.ctx.photo_index[BLINK]["faces"][0]["eyes"] = None         # too small to tell
    assert [f["shut"] for f in faces(server.FacesPayload(rel_path=BLINK, edit={"pv": 4}))["faces"]] == [False]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
