"""Shut eyes: the rule and the reading of a face (facemesh.py), the pass over a
project's faces as it opens (server.py), and what the command line says of them.

    uv run pytest tests/test_facemesh.py

The heads are drawings (madeface.py). The model takes them for faces, so the checks
that need it need no picture of anyone; they skip themselves until it is downloaded.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import madeface
import numpy as np
import pytest
from click.testing import CliRunner
from PIL import Image

from pickapicka import cli, commands, db, facemesh, modelstore, server
from pickapicka.scorer import run_scoring

needs_model = pytest.mark.skipif(not facemesh.is_ready(), reason="eyes model not downloaded")

SIZE = (600, 450)
SHUT = {"shut": True, "blink": [0.7, 0.8], "gap": [0.05, 0.06]}
OPEN = {"shut": False, "blink": [0.1, 0.0], "gap": [0.3, 0.3]}


def _mesh(blink: tuple[float, float], gap: tuple[float, float], seen: float = 0.99) -> facemesh.Mesh:
    return facemesh.Mesh(points=np.zeros((478, 2)), depth=np.zeros(478), seen=seen, blink=blink, gap=gap)


# ----- the rule ---------------------------------------------------------------

@pytest.mark.parametrize("blink, gap, shut, is_open", [
    ((0.7, 0.6), (0.04, 0.08), True, False),
    ((0.7, 0.6), (0.30, 0.28), False, False),       # a blurred face: a blink with the lids wide apart
    ((0.2, 0.1), (0.10, 0.11), False, False),       # a smile: narrow, and no blink
    ((0.7, 0.1), (0.04, 0.30), False, False),       # a wink
    ((0.1, 0.0), (0.30, 0.25), False, True),
])
def test_shut_takes_a_blink_and_closed_lids_in_both_eyes(blink, gap, shut, is_open) -> None:
    m = _mesh(blink, gap)
    assert (m.shut, m.open) == (shut, is_open)
    assert facemesh.is_open({"shut": shut, "blink": list(blink), "gap": list(gap)}) is is_open
    assert not facemesh.is_open(None)


def test_only_faces_that_matter_are_read(monkeypatch) -> None:
    """Large enough to tell, not far behind the photo's largest, and a face at all."""
    asked: list[float] = []

    def read(rgb, box, *a):
        asked.append(box[2])
        return _mesh((0.7, 0.7), (0.05, 0.05), seen=0.2 if box[2] == 210 else 0.99)
    monkeypatch.setattr(facemesh, "read", read)
    frame = np.zeros((10, 10, 3), np.uint8)
    out = facemesh.look(frame, [[0, 0, w, w] for w in (400, 210, 201, 199)])
    assert asked == [400, 210, 201]
    assert [bool(e) for e in out] == [True, False, True, False] and out[0]["shut"]
    asked.clear()
    assert facemesh.look(frame, [[0, 0, 99, 99], [0, 0, 100, 100]])[0] is None and asked == [100]
    assert facemesh.look(frame, []) == []


# ----- the crop -----------------------------------------------------------------

@pytest.mark.parametrize("side, roll", [(200.0, 0.0), (180.0, 0.4), (620.0, -0.3)])
def test_the_crop_knows_where_its_pixels_are_from(side, roll) -> None:
    """Each pixel of the picture says where it is."""
    yy, xx = np.mgrid[0:900, 0:1200]
    picture = np.stack([xx * 0.2, yy * 0.25, np.zeros_like(xx, float)], axis=2).astype(np.float32)
    crop, m = facemesh._crop(picture, np.array([610.0, 440.0]), side, roll)
    assert crop.shape == (facemesh.SIZE, facemesh.SIZE, 3)
    at = np.array([[x, y] for x in (20, 128, 235) for y in (20, 128, 235)])
    want = at @ m[:, :2].T + m[:, 2]
    assert np.abs(crop[at[:, 1], at[:, 0], :2] / [0.2, 0.25] - want).max() < 1.0


# ----- the model ----------------------------------------------------------------

@needs_model
@pytest.mark.parametrize("scale, turn", [(130, (0, 0, 0)), (130, (8, -4, 25)), (260, (-10, 0, -8))])
def test_it_reads_open_and_shut_eyes(scale, turn) -> None:
    size = tuple(int(3.8 * scale) for _ in range(2))
    for lid in (madeface.OPEN, madeface.SHUT):
        mesh = madeface.placed(madeface.head(lid), scale, (size[0] / 2, size[1] / 2), turn)
        got = facemesh.read(madeface.draw([mesh], size, noise=1.0), madeface.box(mesh))
        assert got.seen > 0.9
        assert (got.shut, got.open) == (mesh.shut, not mesh.shut), (got.blink, got.gap)
        for e in facemesh.EYES:
            off = np.linalg.norm(got.points[[e["outer"], e["inner"]]] - mesh.points[[e["outer"], e["inner"]]], axis=1)
            assert off.max() < 0.25 * madeface.EYE * scale


@needs_model
def test_a_wall_is_not_a_face() -> None:
    wall = madeface.draw([], SIZE, noise=4.0)
    assert facemesh.look(wall, [[150, 100, 200, 250]]) == [None]


# ----- a project's faces ----------------------------------------------------------

def _wait(ready) -> None:
    deadline = time.monotonic() + 30
    while not ready():
        assert time.monotonic() < deadline
        time.sleep(0.02)


@pytest.fixture
def proj(tmp_path: Path) -> Path:
    """Four photos: somebody blinks in the second, the third has nobody in it, and the
    fourth is no longer where it was."""
    photos, proj = tmp_path / "shoot", tmp_path / "proj"
    photos.mkdir()
    heads = {n: madeface.placed(madeface.head(lid), 110, (300, 220))
             for n, lid in (("a.jpg", madeface.OPEN), ("b.jpg", madeface.SHUT), ("d.jpg", madeface.SHUT))}
    for n in ("a.jpg", "b.jpg", "c.jpg", "d.jpg"):
        Image.fromarray(madeface.draw([heads[n]] if n in heads else [], SIZE, noise=1.0)).save(photos / n, quality=95)
    (proj / ".cache").mkdir(parents=True)
    run_scoring(photos, "", proj / "picks.json", with_faces=False, progress_cb=lambda *a: None,
                project_dir=proj, subject_classes=[], detect_faces=False)
    data = db.load(proj / "picks.json")
    for p in data["photos"]:
        if p["rel_path"] in heads:
            p["faces"] = [{"bbox_xywh": madeface.box(heads[p["rel_path"]]), "ear": None, "det_score": 0.9,
                           "person_id": None, "embedding_idx": None}]
    db.save(proj / "picks.json", data)
    (photos / "d.jpg").unlink()
    return proj


def _stored(proj: Path) -> dict[str, list]:
    return {p["rel_path"]: [f.get("eyes", "unread") for f in p["faces"]] for p in db.load(proj / "picks.json")["photos"]}


def _watched(monkeypatch) -> list[float]:
    """The model stood in for: a face is shut where the white of its eye is not."""
    seen: list[float] = []

    def look(rgb, boxes):
        out = []
        for x, y, w, h in boxes:
            seen.append(w)
            out.append(OPEN if rgb[int(y + 0.4185 * h), int(x + 0.215 * w)].min() > 160 else SHUT)
        return out
    monkeypatch.setattr(facemesh, "look", look)
    monkeypatch.setattr(facemesh, "is_ready", lambda: True)
    return seen


def test_every_face_is_looked_at_once_as_a_project_opens(proj, monkeypatch) -> None:
    seen = _watched(monkeypatch)
    ctx = server.create_app().state.ctx
    ctx.reads_eyes = True
    ctx.load_project(proj)
    _wait(lambda: not ctx.eyes_state["running"])
    assert _stored(proj) == {"a.jpg": [OPEN], "b.jpg": [SHUT], "c.jpg": [], "d.jpg": ["unread"]}
    assert ctx.outside_rev == 1, "the window has something to show"
    assert len(seen) == 2
    again = server.create_app().state.ctx
    again.reads_eyes = True
    again.load_project(proj)
    _wait(lambda: not again.eyes_state["running"])
    assert len(seen) == 2 and again.outside_rev == 0, "the one that is not there waits for another time"


def test_it_is_over_only_once_what_was_seen_is_saved(proj, monkeypatch) -> None:
    _watched(monkeypatch)
    ctx = server.create_app().state.ctx
    ctx.reads_eyes = True
    save = db.save
    monkeypatch.setattr(server.db, "save", lambda *a: (time.sleep(0.3), save(*a)))
    ctx.load_project(proj)
    _wait(lambda: not ctx.eyes_state["running"])
    assert _stored(proj)["b.jpg"] == [SHUT] and ctx.outside_rev == 1


def test_nothing_shut_is_no_news(proj, monkeypatch) -> None:
    monkeypatch.setattr(facemesh, "is_ready", lambda: True)
    monkeypatch.setattr(facemesh, "look", lambda rgb, boxes: [None for _ in boxes])
    ctx = server.create_app().state.ctx
    ctx.reads_eyes = True
    ctx.load_project(proj)
    _wait(lambda: not ctx.eyes_state["running"])
    assert _stored(proj)["b.jpg"] == [None] and ctx.outside_rev == 0


def test_only_the_app_looks_and_downloads(proj, monkeypatch) -> None:
    """Not a test's app, nor the command line's own."""
    seen = _watched(monkeypatch)
    ctx = server.create_app().state.ctx
    ctx.load_project(proj)
    assert not ctx.reads_eyes and not ctx.eyes_state["running"] and not seen
    got: list[str] = []
    monkeypatch.setattr(facemesh, "is_ready", lambda: bool(got))
    monkeypatch.setattr(modelstore.Downloads, "run_now", lambda self, pack: got.append(pack))
    ctx.reads_eyes = True
    ctx.load_project(proj)
    _wait(lambda: not ctx.eyes_state["running"])
    assert got == ["eyes"] and _stored(proj)["b.jpg"] == [SHUT]


def test_a_download_that_fails_leaves_the_faces_unread(proj, monkeypatch) -> None:
    def fails(self, pack):
        raise OSError("no network")
    monkeypatch.setattr(facemesh, "is_ready", lambda: False)
    monkeypatch.setattr(modelstore.Downloads, "run_now", fails)
    ctx = server.create_app().state.ctx
    ctx.reads_eyes = True
    ctx.load_project(proj)
    _wait(lambda: not ctx.eyes_state["running"])
    assert _stored(proj)["b.jpg"] == ["unread"] and ctx.is_loaded()


# ----- the command line -------------------------------------------------------------

def test_shut_faces_are_counted_once_all_are_read() -> None:
    at = {"bbox_xywh": [100, 100, 80, 100]}
    count = lambda *eyes, **more: commands.shut_faces(
        {"width": 1000, "height": 500, "faces": [{**at, **e} for e in eyes], **more})
    assert count() == 0
    assert count({"eyes": SHUT}, {"eyes": None}, {"eyes": OPEN}, {"eyes": SHUT}) == 2
    assert count({"eyes": SHUT}, {}) is None


def test_eyes_that_were_opened_are_not_shut() -> None:
    p = {"width": 1000, "height": 500, "faces": [{"bbox_xywh": [x, 100, 80, 100], "eyes": SHUT} for x in (100, 700)]}
    op = {"kind": "heal", "fill": {"id": "ab" * 32, "box": [0.11, 0.24, 0.17, 0.30], "model": "eyes"}}
    opened = lambda **kw: commands.shut_faces({**p, "edit": {"healing": {"ops": [{**op, **kw}]}}})
    assert commands.shut_faces(p) == commands.shut_faces({**p, "edit": {"healing": None}}) == 2
    assert opened() == opened(enabled=True) == 1
    assert opened(enabled=False) == 2
    assert opened(fill={**op["fill"], "model": "aifill"}) == 2


def test_the_command_line_finds_them(proj) -> None:
    data = db.load(proj / "picks.json")
    for p in data["photos"]:
        for f in p["faces"]:
            if p["rel_path"] != "d.jpg":
                f["eyes"] = SHUT if p["rel_path"] == "b.jpg" else OPEN
    db.save(proj / "picks.json", data)

    def run(*args: str) -> dict:
        r = CliRunner().invoke(cli.main, ["photos", "-p", str(proj), *args])
        assert r.exit_code == 0, (r.output, r.exception)
        return {p["rel_path"]: p["eyes_shut"] for p in json.loads(r.stdout)["photos"]}
    assert run() == {"a.jpg": 0, "b.jpg": 1, "c.jpg": 0, "d.jpg": None}
    assert run("--eyes-shut") == {"b.jpg": 1}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
