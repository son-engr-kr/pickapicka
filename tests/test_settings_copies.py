"""The app's own settings, when they are lost: a file that cannot be read is set
aside and not written over, copies are kept, and the start screen offers the one
that has the projects.

    uv run pytest tests/test_settings_copies.py
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from pathlib import Path

import conftest
import pytest
from fastapi import HTTPException

from pickapicka import db, server, userstate


def _route(app, path: str, method: str):
    return next(r.endpoint for r in app.routes if getattr(r, "path", None) == path and method in r.methods)


def _offer(app) -> dict:
    return _route(app, "/api/settings/copy", "GET")()


def _restore(app, name: str) -> dict:
    return _route(app, "/api/settings/copy/restore", "POST")(server.SettingsCopyPayload(name=name))


def _copies() -> list[Path]:
    return sorted((userstate.STATE_FILE.parent / userstate.COPIES).glob("state-*.json"))


def _state() -> dict:
    return json.loads(userstate.STATE_FILE.read_text(encoding="utf-8"))


@pytest.fixture
def days(monkeypatch):
    """`days(3)`: three days later, for the copies."""
    at = [datetime(2026, 12, 1, 9)]

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            at[0] += timedelta(milliseconds=1)
            return at[0]
    monkeypatch.setattr(userstate, "datetime", Clock)

    def later(n: int) -> None:
        at[0] += timedelta(days=n)
    return later


@pytest.fixture
def shoot(tmp_path) -> Path:
    """A workspace with two projects in it, and a preset, as somebody has them."""
    ws = tmp_path / "ws"
    for name in ("one", "two"):
        (ws / name / ".cache").mkdir(parents=True)
        db.save(ws / name / "picks.json", db.init_db(tmp_path, ""))
    userstate.add_workspace(ws)
    userstate.remember_project(ws / "one")
    userstate.save_preset("mine", {"parts": ["light"], "edit": {"exposure": 1.0}})
    return ws


def _wipe() -> None:
    """What a test run once did to a real file: a list of its own in its place."""
    userstate._save({"recents": [], "last_db_path": None, "known_projects": ["/gone/proj"]})


# ----- a file that cannot be read -------------------------------------------------

@pytest.mark.parametrize("broken", [b"", b"\0\0\0\0", b'{"recents": [], "workspaces": ["/a"', b"\xff\xfe\x00", b"[]"])
def test_a_damaged_file_is_set_aside_and_never_written_over(broken) -> None:
    userstate.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    userstate.STATE_FILE.write_bytes(broken)
    assert userstate.get_workspaces() == []
    userstate.set_update_auto(False)
    kept = Path(userstate.damaged_file())
    assert kept.read_bytes() == broken and kept.parent == userstate.STATE_FILE.parent
    assert _state()["update_auto"] is False


def test_a_file_the_disk_will_not_give_up_is_an_error_and_is_left(shoot, monkeypatch) -> None:
    before = userstate.STATE_FILE.read_bytes()

    def refuses(path):
        raise PermissionError(13, "in use")
    monkeypatch.setattr(userstate.fsutil, "read_text", refuses)
    with pytest.raises(PermissionError):
        userstate.get_workspaces()
    with pytest.raises(PermissionError):
        userstate.set_update_auto(False)
    assert userstate.STATE_FILE.read_bytes() == before


# ----- the copies -------------------------------------------------------------------

def test_a_copy_a_day_for_the_last_ten(days, shoot) -> None:
    for n in range(14):
        days(1)
        for page in range(3):
            userstate.set_view("/p", {"page": 10 * n + page})
    kept = _copies()
    assert len(kept) == userstate.MAX_COPIES
    pages = [json.loads(p.read_text(encoding="utf-8"))["views"]["/p"]["page"] for p in kept]
    assert pages == [10 * n + 2 for n in range(3, 13)], "each as the day before left it"
    assert not list(kept[0].parent.glob("*.tmp"))


def test_an_emptied_list_does_not_push_out_the_copies(days, shoot) -> None:
    days(1)
    userstate._save({"recents": [], "last_db_path": None})
    for _ in range(30):
        days(1)
        userstate.set_update_auto(True)
    kept = [c["state"].get("workspaces") for c in userstate.copies()]
    assert kept and all(w == [str(shoot)] for w in kept)


# ----- what the start screen offers -------------------------------------------------

def test_nothing_is_offered_while_the_list_has_projects_or_is_new(days, shoot) -> None:
    days(1)
    userstate.set_update_auto(True)
    app = server.create_app()
    assert _copies() and _offer(app) == {"damaged": None, "copy": None}
    userstate.STATE_FILE.unlink()
    for p in _copies():
        p.unlink()
    assert _offer(app) == {"damaged": None, "copy": None}


def test_a_lost_list_comes_back_with_what_was_added_since(days, shoot, tmp_path) -> None:
    os.utime(userstate.STATE_FILE, (1_700_000_000, 1_700_000_000))
    days(1)
    _wipe()
    app = server.create_app()
    offer = _offer(app)["copy"]
    assert (offer["projects"], offer["presets"]) == (2, 1)
    assert offer["saved_at"] == datetime.fromtimestamp(1_700_000_000).isoformat(), "when it was last changed"
    since = tmp_path / "since"
    since.mkdir()
    userstate.add_workspace(since)
    userstate.save_preset("newer", {"parts": ["light"], "edit": {}})
    assert _restore(app, offer["name"]) == {"ok": True}
    assert userstate.get_workspaces() == [str(shoot), str(since)]
    assert userstate.get_current_workspace() == str(shoot)
    assert [p["name"] for p in userstate.list_presets()] == ["mine", "newer"]
    assert len(_route(app, "/api/projects/all", "GET")()["projects"]) == 2
    assert _offer(app)["copy"] is None
    assert any(str(since) in p.read_text(encoding="utf-8").replace("\\\\", "\\") for p in _copies()), \
        "and what was there before the restore is kept"


def test_a_copy_whose_projects_are_gone_is_not_offered(days, shoot) -> None:
    days(1)
    _wipe()
    for name in ("one", "two"):
        (shoot / name / "picks.json").unlink()
    assert _offer(server.create_app())["copy"] is None


def test_a_damaged_file_is_told_of_with_and_without_a_copy(days, shoot) -> None:
    app = server.create_app()
    userstate.STATE_FILE.write_text("{", encoding="utf-8")
    told = _offer(app)
    assert Path(told["damaged"]).read_text(encoding="utf-8") == "{" and told["copy"]["projects"] == 2
    for p in _copies():
        p.unlink()
    assert _offer(app) == {"damaged": told["damaged"], "copy": None}
    _route(app, "/api/settings/copy/dismiss", "POST")()
    assert _offer(app) == {"damaged": None, "copy": None}


def test_not_now_is_an_answer_until_there_is_a_newer_copy(days, shoot) -> None:
    days(1)
    _wipe()
    app = server.create_app()
    name = _offer(app)["copy"]["name"]
    _route(app, "/api/settings/copy/dismiss", "POST")()
    assert _offer(app)["copy"] is None
    with pytest.raises(HTTPException) as err:
        _restore(app, name)
    assert err.value.status_code == 404
    userstate.add_workspace(shoot)
    days(1)
    _wipe()
    assert _offer(app)["copy"]["projects"] == 2


# ----- the tests themselves -----------------------------------------------------------

def test_a_write_after_a_test_has_ended_is_not_to_the_real_file(monkeypatch) -> None:
    monkeypatch.undo()      # as a test's end does, with a thread still to write
    assert userstate.STATE_FILE.is_relative_to(conftest.ROOT) and userstate.CONFIG_DIR.is_relative_to(conftest.ROOT)
