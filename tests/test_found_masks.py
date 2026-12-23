"""Object, depth and automatic masks through the server: what is read of a photo and how
often, what the editor is shown, and what happens without the models.

    uv run pytest tests/test_found_masks.py

Stand-ins answer for the networks. The photo is made up: a light square on a dark
ground, so where its edge is is known.
"""
from __future__ import annotations

import base64
import io
import time

import cv2
import numpy as np
import pytest
from PIL import Image

from pickapicka import clickmask, db, depthmask, editing, modelstore, server
from pickapicka.scorer import run_scoring

W, H = 1200, 800
SQUARE = np.s_[200:601, 303:904]            # rows, columns
A, B = [0.5, 0.5, 1], [0.1, 0.1, 1]         # a click on the square, and one on the ground


def _photo() -> np.ndarray:
    img = np.full((H, W, 3), (50, 60, 70), np.float32)
    img[SQUARE] = (180, 170, 150)
    return np.clip(img + np.random.default_rng(0).normal(0, 1.0, img.shape), 0, 255).round().astype(np.uint8)


def _route(app, path: str, method: str = "POST"):
    for route in app.routes:
        if getattr(route, "path", None) == path and method in getattr(route, "methods", ()):
            return route.endpoint
    raise LookupError(f"{method} {path}")


@pytest.fixture
def opened(tmp_path, monkeypatch):
    """A project of that photo; whether the models are there, how often the photo was read
    for each, and every question asked."""
    photos, proj = tmp_path / "shoot", tmp_path / "proj"
    photos.mkdir()
    Image.fromarray(_photo()).save(photos / "a.png")
    (proj / ".cache").mkdir(parents=True)
    run_scoring(photos, "", proj / "picks.json", with_faces=False, progress_cb=lambda *a: None,
                project_dir=proj, subject_classes=[], detect_faces=False)
    assert len(db.load(proj / "picks.json")["photos"]) == 1
    seen = {"object": True, "depth": True, "read": [], "asked": []}

    def read(rgb):
        seen["read"].append(("object", rgb.shape))
        return {"image_embed": np.zeros((4, 4), np.float32)}

    def ask(features, clicks, box, last):
        """The square for a click on it, the rest for one on the ground, on the network's
        grid and half of its pixels too far to the right."""
        assert set(features) == {"image_embed"}
        seen["asked"].append((len(clicks), box, last is not None))
        square = np.zeros((H, W), bool)
        square[SQUARE[0], SQUARE[1].start + 2:SQUARE[1].stop + 2] = True
        on = square if box is not None and not clicks else np.zeros((H, W), bool)
        for x, y, want in clicks:
            where = square if square[int(y * (H - 1)), int(x * (W - 1))] else ~square
            on = on | where if want else on & ~where
        g = clickmask.GRID
        return (cv2.resize(on.astype(np.float32), (g, g), interpolation=cv2.INTER_AREA) - 0.5) * 12.0

    def far(rgb):
        seen["read"].append(("depth", rgb.shape))
        return np.linspace(0, 100, 90, dtype=np.float32)[None].repeat(60, axis=0)       # nearest on the left

    monkeypatch.setattr(clickmask, "is_ready", lambda: seen["object"])
    monkeypatch.setattr(depthmask, "is_ready", lambda: seen["depth"])
    monkeypatch.setattr(clickmask, "read", read)
    monkeypatch.setattr(clickmask, "ask", ask)
    monkeypatch.setattr(depthmask, "read", far)
    app = server.create_app()
    _route(app, "/api/project/open")(server.OpenProjectPayload(project_dir=str(proj)))
    deadline = time.monotonic() + 30
    while not _route(app, "/api/state", "GET")()["opening"]["ready"]:
        assert time.monotonic() < deadline
        time.sleep(0.02)
    return app, seen


def _object(*clicks, box=None, **kw) -> dict:
    return {"type": "object", "clicks": list(clicks), "box": box, "adj": {"exposure": 1.0}, **kw}


def _depth(near, far, feather=0, **kw) -> dict:
    return {"type": "depth", "near": near, "far": far, "feather": feather, "adj": {"exposure": 1.0}, **kw}


def _tint(app, mask, **edit) -> np.ndarray:
    """What the editor lays over the photo in red."""
    res = _route(app, "/api/mask/preview")(server.MaskPreviewPayload(rel_path="a.png", mask=mask, edit={"pv": 4, **edit}))
    img = np.asarray(Image.open(io.BytesIO(res.body)))
    assert img.shape == (H, W, 4) and (img[..., :3] == 255).all()
    return img[..., 3]


def _shown(app, *masks, **edit) -> np.ndarray:
    res = _route(app, "/api/edit/preview")(server.EditPreviewPayload(rel_path="a.png", edit={"pv": 4, "masks": list(masks), **edit}))
    return np.asarray(Image.open(io.BytesIO(res.body)).convert("RGB")).astype(int)


def test_the_photo_is_read_once_and_every_question_asked_once(opened) -> None:
    app, seen = opened
    ready = _route(app, "/api/mask/ready")
    assert ready(server.MaskReadyPayload(rel_path="a.png", kind="object", edit={"pv": 4})) == {}
    assert seen["read"] == [("object", (H, W, 3))] and not seen["asked"]
    _tint(app, _object(A))
    _shown(app, _object(A))
    _shown(app, _object(A), exposure=0.7)
    assert seen["asked"] == [(1, None, False)]
    _shown(app, _object(A, [0.1, 0.1, 0]))
    assert seen["asked"][1:] == [(2, None, True)], "one click more is one question more, with the answer before"
    _shown(app, _object(A, [0.1, 0.1, 0]), exposure=1.0)
    _tint(app, _object(A, feather=40))
    assert len(seen["asked"]) == 2 and len(seen["read"]) == 1
    box = [0.2, 0.2, 0.8, 0.8]
    _tint(app, _object([0.6, 0.6, 1], box=box))
    assert seen["asked"][2:] == [(0, box, False), (1, box, True)], "the box by itself first"


def test_the_photo_is_read_again_in_another_perspective(opened) -> None:
    app, seen = opened
    _tint(app, _object(A))
    turned = _tint(app, _object(A), transform={"vertical": 40})
    assert len(seen["read"]) == 2 and turned.shape == (H, W)
    _tint(app, _object(A), transform={"vertical": 40})
    _tint(app, _object(A))
    assert len(seen["read"]) == 2, "both are kept"


def test_the_edge_is_the_photos_and_the_tint_is_what_is_graded(opened) -> None:
    app, _ = opened
    truth = np.zeros((H, W), bool)
    truth[SQUARE] = True
    tint = _tint(app, _object(A))
    assert ((tint > 127) == truth).mean() > 0.9995
    assert np.abs(tint.astype(int) - 255 * truth)[190:611, 293:914].mean() < 0.4, "moved over, and sharp"
    moved = (_shown(app, _object(A)) - _shown(app)).mean(axis=2)
    away = cv2.dilate(tint, np.ones((41, 41), np.uint8)) < 3       # past the rings a JPEG has beside an edge
    assert moved[SQUARE].mean() > 25 and np.abs(moved[away]).max() < 6
    out = _shown(app, _object(A, invert=True)) - _shown(app)
    assert np.abs(out[260:540, 360:840]).max() < 6 < out[:150].mean()


def test_the_distances_the_panel_draws_are_the_ones_selected_by(opened) -> None:
    app, seen = opened
    got = _route(app, "/api/mask/ready")(server.MaskReadyPayload(rel_path="a.png", kind="depth", edit={"pv": 4}))
    far = np.frombuffer(base64.b64decode(got["far"]), np.uint8).reshape(got["h"], got["w"])
    assert far.shape == (60, 90) and far[0, 0] == 0 and far[0, -1] == 255 and seen["read"] == [("depth", (H, W, 3))]
    tint = _tint(app, _depth(0, 40))
    at = lambda v: round(v / 100 * W)
    assert tint[:, :at(36)].min() > 250 and tint[:, at(44):].max() < 5
    wide = _tint(app, _depth(0, 40, feather=100))
    row = depthmask.between(np.linspace(0, 100, W, dtype=np.float32)[None], 0, 40, 100)[0]
    assert np.abs(wide[100] / 255 - row).max() < 0.05 and 0.4 < row[at(65)] < 0.6, "a fade stays as wide as it was asked for"
    assert len(seen["read"]) == 1 and not seen["asked"]


def test_the_page_is_told_which_model_is_missing(opened) -> None:
    app, seen = opened
    ready = _route(app, "/api/mask/ready")
    both = (("object", _object(A), "click"), ("depth", _depth(0, 40), "depth"))
    seen["object"] = seen["depth"] = False
    for kind, mask, pack in both:
        for ask in (lambda: _shown(app, mask), lambda: _tint(app, mask),
                    lambda: ready(server.MaskReadyPayload(rel_path="a.png", kind=kind, edit={"pv": 4}))):
            with pytest.raises(server.ModelMissing) as missing:
                ask()
            assert missing.value.pack_id == pack
        assert "masks" in modelstore.PACKS[pack].title.lower()
    _shown(app, *({**mask, "enabled": False} for _, mask, _ in both))
    assert not seen["read"]
    seen["object"] = seen["depth"] = True
    _shown(app, *(mask for _, mask, _ in both))
    # What has been read of a photo is still good once the model is gone.
    seen["object"] = seen["depth"] = False
    _shown(app, *(mask for _, mask, _ in both), exposure=0.3)
    assert len(seen["read"]) == 2


def test_an_export_says_which_model_is_missing_before_it_writes_anything(opened, tmp_path) -> None:
    app, seen = opened
    photo, out = app.state.ctx.photo_index["a.png"], tmp_path / "out"
    start, status = _route(app, "/api/export/picks"), _route(app, "/api/export/status", "GET")

    def export(versions=False) -> list[str]:
        start(server.ExportPayload(target_dir=str(out), mode="flat", which="all", remember=False,
                                   settings=server.ExportSettings(versions=versions)))
        while status()["running"]:
            time.sleep(0.01)
        assert not status()["error"], status()["error"]
        return sorted(f.name for f in out.iterdir())

    slot = lambda edit: {"edit": edit, "saved_at": "2026-12-22T12:00:00", "name": "other"}
    for kind, mask, pack in (("object", _object(A), "click"), ("depth", _depth(0, 40), "depth")):
        seen[kind] = False
        photo.update(edit={"pv": 4, "masks": [mask]}, edit_slots=[])
        with pytest.raises(server.ModelMissing) as missing:
            export()
        assert missing.value.pack_id == pack and not out.exists()
        # A layer that is off needs nothing, and a version does only if it goes out too.
        photo.update(edit={"pv": 4, "exposure": 0.2, "masks": [{**mask, "enabled": False}]},
                     edit_slots=[slot({"pv": 4, "masks": [mask]})])
        assert export() == ["a.jpg"]
        (out / "a.jpg").unlink(), out.rmdir()
        with pytest.raises(server.ModelMissing):
            export(versions=True)
        assert not out.exists()
        seen[kind] = True
    assert export(versions=True) == ["a.jpg", "a_other.jpg"]


def test_a_tile_does_without_a_model_and_is_made_again_with_it(opened) -> None:
    app, seen = opened
    ctx = app.state.ctx
    photo, src = ctx.photo_index["a.png"], ctx.source_path("a.png")
    tile = lambda: server._thumb_of(ctx, photo, src)
    photo["edit"] = {"pv": 4, "saturation": -100, "masks": [_object(A), _depth(0, 40)]}
    full = tile()
    seen["object"] = False
    without = tile()
    assert without != full and tile() == without
    seen["object"] = True
    assert tile() == full
    a, b = (np.asarray(Image.open(p).convert("RGB")).astype(int) for p in (full, without))
    k = a.shape[1] / W
    middle, left = np.s_[round(400 * k), round(800 * k)], np.s_[round(400 * k), round(200 * k)]
    assert (a[middle] - b[middle]).mean() > 15 and np.abs(a[left] - b[left]).max() < 8, "only the object's layer is gone"
    assert np.abs(b[..., 0] - b[..., 1]).mean() < 3, "the rest of the edit is there"


def test_automatic_masks_take_the_photos_edge_from_process_4(opened, monkeypatch) -> None:
    app, _ = opened
    soft = np.zeros((H, W), np.float32)
    soft[SQUARE] = 1.0
    soft = cv2.GaussianBlur(soft, (0, 0), 7.0)           # as wide a ramp as the network's
    monkeypatch.setattr(server.segment_mod, "class_mask", lambda rgb, group, key=None: soft)
    layer = {"type": "auto", "group": "subject", "adj": {"exposure": 1.0}}
    fields = lambda pv, **kw: app.state.ctx.auto_fields("a.png", {"pv": pv, "masks": [layer], **kw})
    assert fields(3)["subject"] is soft
    fitted = fields(4)["subject"]
    truth = np.zeros((H, W), np.float32)
    truth[SQUARE] = 255
    wrong = lambda a: np.abs(a - truth)[180:220, 340:860].mean()
    assert fitted.dtype == np.uint8 and wrong(fitted.astype(np.float32)) < 0.15 * wrong(255 * soft)
    assert fields(4)["subject"] is fitted, "fitted once"
    # The skin the tone is held on is a weight, not a mask.
    both = fields(4, portrait={"skin_tone": 60}, temp=30)
    assert both["body"] is soft and both["subject"] is fitted


def test_a_deleted_model_is_let_go(opened, monkeypatch) -> None:
    app, _ = opened
    gone = []
    monkeypatch.setattr(modelstore, "delete", gone.append)
    monkeypatch.setattr(clickmask, "_decoder", object())
    _route(app, "/api/models/{pack_id}/delete")("click")
    assert gone == ["click"] and clickmask._decoder is None


def test_nothing_is_read_for_an_edit_without_them(opened) -> None:
    app, seen = opened
    _shown(app, {"type": "radial", "adj": {"exposure": 1.0}}, exposure=0.5)
    assert app.state.ctx.auto_fields("a.png", {"pv": 4, "masks": [_object([0.5, 0.5, 0])]}) is None
    assert not seen["read"] and not seen["asked"]
    assert editing.is_neutral({"pv": 4, "masks": [{**_object(A), "adj": {}}]})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
