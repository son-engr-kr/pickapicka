"""User-level state in `state.json`: recents, last db, and app-global edit
presets. Lives in the platform's application-data directory — see `paths`.

It is the one file of the app's that cannot be made again, and the list of where
the projects are is in it. So a file that cannot be read is never taken for an
empty one and written over: one that makes no sense is set aside, one the disk will
not give up is an error. And a copy is kept for each of the last days it changed on
(`copies`), which the start screen offers when the list has gone."""
from __future__ import annotations

import functools
import json
import shutil
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, TypeVar

from . import fsutil, paths

CONFIG_DIR = paths.DATA_DIR
STATE_FILE = CONFIG_DIR / "state.json"
MAX_RECENTS = 10


def _read(path: Path) -> dict[str, Any] | None:
    """What a state file says, or None when it is not one: cut short, or not JSON."""
    try:
        data = json.loads(fsutil.read_text(path))
    except ValueError:      # not JSON, or not even text
        return None
    return data if isinstance(data, dict) else None


def _load() -> dict[str, Any]:
    try:
        data = _read(STATE_FILE)
    except FileNotFoundError:
        return {"recents": [], "last_db_path": None}
    return data if data is not None else _set_aside()


def _save(data: dict[str, Any]) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    _keep_copy()
    fsutil.write_text(STATE_FILE, json.dumps(data, indent=2, ensure_ascii=False))


# Every change is a read of the whole file, a change, and a write of it back.
# The server makes them on many threads, and two read before either wrote
# kept only the second's change (a view saved as a project opened lost the
# project's id), so each change holds this from its read to its write.
_CHANGING = threading.RLock()
F = TypeVar("F", bound=Callable[..., Any])


def _changes(fn: F) -> F:
    @functools.wraps(fn)
    def held(*args: Any, **kwargs: Any) -> Any:
        with _CHANGING:
            return fn(*args, **kwargs)
    return held  # type: ignore[return-value]


# ----- when the file is lost -------------------------------------------------

COPIES = "settings-copies"      # a folder beside the file
MAX_COPIES = 10
_WORTH_KEEPING = ("workspaces", "known_projects", "recents", "presets")


def _set_aside() -> dict[str, Any]:
    """Move a state file that cannot be read out of the way, under a name that says
    so, and start a new one that remembers it."""
    with _CHANGING:
        try:
            data = _read(STATE_FILE)
        except FileNotFoundError:
            data = None
        if data is not None:        # another thread was here first
            return data
        kept = STATE_FILE.with_name(f"{STATE_FILE.name}.damaged-{datetime.now():%Y%m%d-%H%M%S}")
        if STATE_FILE.is_file():
            fsutil.replace(STATE_FILE, kept)
        fresh = {"recents": [], "last_db_path": None, "damaged": str(kept)}
        _save(fresh)
        return fresh


def _keep_copy(now: bool = False) -> None:
    """Keep the file as it is before it is written over: once a day, or `now`. One
    with nothing in it is not kept, so that an emptied list cannot push out, day
    by day, the copies from before it."""
    folder = STATE_FILE.parent / COPIES
    stamp = datetime.now()
    if not now and any(folder.glob(f"state-{stamp:%Y%m%d}-*.json")):
        return
    try:
        data = _read(STATE_FILE)
    except FileNotFoundError:
        return
    if data is None or not any(data.get(k) for k in _WORTH_KEEPING):
        return
    folder.mkdir(exist_ok=True)
    copy = folder / f"state-{stamp:%Y%m%d-%H%M%S-%f}.json"
    tmp = copy.with_suffix(".tmp")
    shutil.copy2(STATE_FILE, tmp)       # with its time: when it last changed
    fsutil.replace(tmp, copy)
    for old in sorted(folder.glob("state-*.json"))[:-MAX_COPIES]:
        old.unlink()


def copies() -> list[dict[str, Any]]:
    """The copies kept, the newest first, without those already turned down: each
    one's name, when it last changed, and what it says."""
    seen = _load().get("copies_seen", "")
    out = []
    for path in sorted((STATE_FILE.parent / COPIES).glob("state-*.json"), reverse=True):
        state = _read(path) if path.name > seen else None
        if state is not None:
            out.append({"name": path.name, "state": state,
                        "saved_at": datetime.fromtimestamp(path.stat().st_mtime).isoformat()})
    return out


def damaged_file() -> str | None:
    """Where a state file that could not be read was put, until that is dealt with."""
    return _load().get("damaged")


@_changes
def turn_down_copies() -> None:
    """Stop offering the copies there are now, and speaking of a damaged file."""
    data = _load()
    names = sorted(p.name for p in (STATE_FILE.parent / COPIES).glob("state-*.json"))
    if names:
        data["copies_seen"] = names[-1]
    data.pop("damaged", None)
    _save(data)


@_changes
def restore_copy(name: str) -> None:
    """Go back to a copy, keeping what was added since: a project made, a preset
    saved. What is there now is kept as a copy first."""
    was = next(c["state"] for c in copies() if c["name"] == name)
    now = _load()
    _keep_copy(now=True)

    def both(key: str, by: Callable[[Any], Any], newest_first: bool = False) -> list[Any]:
        found: dict[Any, Any] = {}
        first, then = (now, was) if newest_first else (was, now)
        for item in first.get(key, []) + then.get(key, []):
            found.setdefault(by(item), item)
        return list(found.values())
    data = {**now, **was}
    for key in ("workspaces", "known_projects"):
        data[key] = both(key, str)
    data["presets"] = both("presets", lambda p: p.get("id"))
    data["recents"] = both("recents", lambda r: r.get("project_dir") or r.get("db_path"), newest_first=True)[:MAX_RECENTS]
    for key in ("views", "project_ids", "models"):
        data[key] = {**was.get(key, {}), **now.get(key, {})}
    data.pop("damaged", None)
    data.pop("copies_seen", None)
    _save(data)


# ----- recents ----------------------------------------------------------------

def get_recents() -> list[dict[str, Any]]:
    return _load().get("recents", [])


def get_last_db_path() -> Path | None:
    p = _load().get("last_db_path")
    return Path(p) if p else None


@_changes
def remember_open(
    db_path: Path,
    photo_dir: Path,
    jpeg_subdir: str,
    *,
    kind: str = "legacy",
    project_dir: Path | None = None,
) -> None:
    data = _load()
    entry: dict[str, Any] = {
        "kind": kind,
        "db_path": str(db_path),
        "photo_dir": str(photo_dir),
        "jpeg_subdir": jpeg_subdir,
        "opened_at": datetime.now().isoformat(),
    }
    if project_dir is not None:
        entry["project_dir"] = str(project_dir)
        entry["name"] = project_dir.name
    else:
        entry["name"] = photo_dir.name

    def _key(r: dict[str, Any]) -> str:
        return r.get("project_dir") or r.get("db_path") or ""
    new_key = entry.get("project_dir") or entry["db_path"]
    recents = [r for r in data.get("recents", []) if _key(r) != new_key]
    recents.insert(0, entry)
    data["recents"] = recents[:MAX_RECENTS]
    data["last_db_path"] = str(db_path)
    _save(data)


@_changes
def forget(key: Path) -> None:
    """Remove a recent entry. `key` may be a db_path or project_dir."""
    data = _load()
    s = str(key)
    data["recents"] = [
        r for r in data.get("recents", [])
        if r.get("db_path") != s and r.get("project_dir") != s
    ]
    if data.get("last_db_path") == s:
        data["last_db_path"] = None
    data.get("views", {}).pop(s, None)   # nothing left to reopen it at
    _save(data)


# ----- edit presets (app-global) ------------------------------------------

def list_presets() -> list[dict[str, Any]]:
    return _load().get("presets", [])


@_changes
def save_preset(name: str, stored: dict[str, Any]) -> dict[str, Any]:
    """Create or update (by name) a global preset from `presets.make`'s
    {parts, edit}. Returns the stored one."""
    data = _load()
    presets = data.get("presets", [])
    name = name.strip()
    assert name, "a preset needs a name"
    existing = next((p for p in presets if p.get("name") == name), None)
    if existing is not None:
        existing.update(parts=stored["parts"], edit=stored["edit"])
        preset = existing
    else:
        preset = {"id": uuid.uuid4().hex[:8], "name": name,
                  "parts": stored["parts"], "edit": stored["edit"]}
        presets.append(preset)
    data["presets"] = presets
    _save(data)
    return preset


@_changes
def delete_preset(preset_id: str) -> None:
    data = _load()
    data["presets"] = [p for p in data.get("presets", []) if p.get("id") != preset_id]
    _save(data)


# ----- export settings (app-global) ---------------------------------------
# The last export's format, size, metadata and naming, so the dialog opens on
# what was used before. Global rather than per project: how someone delivers
# is a habit of theirs, not a property of one shoot. The target folder is not
# kept, since that one is per project.

def get_export_settings() -> dict[str, Any]:
    """The last export's settings, or {} before the first export."""
    return _load().get("export_settings", {})


@_changes
def set_export_settings(settings: dict[str, Any]) -> None:
    data = _load()
    data["export_settings"] = settings
    _save(data)


# ----- updates (app-global) --------------------------------------------------
# Whether the app looks for a new version by itself (updater.py). On unless
# turned off in Preferences; "Check now" works either way.

def get_update_auto() -> bool:
    return bool(_load().get("update_auto", True))


@_changes
def set_update_auto(on: bool) -> None:
    data = _load()
    data["update_auto"] = bool(on)
    _save(data)


def get_assistant_skill() -> bool:
    """Whether the app writes the Claude Code skill as it opens (skill.refresh)."""
    return bool(_load().get("assistant_skill", True))


@_changes
def set_assistant_skill(on: bool) -> None:
    data = _load()
    data["assistant_skill"] = bool(on)
    _save(data)


# ----- the interface's language (language.py) ---------------------------------

def get_language() -> dict[str, Any]:
    """{"choice": a language or "auto", "keep": the groups of terms left in English}."""
    return {"choice": "auto", "keep": [], **_load().get("language", {})}


@_changes
def set_language(choice: str, keep: list[str]) -> None:
    data = _load()
    data["language"] = {"choice": choice, "keep": keep}
    _save(data)


# ----- optional models (modelstore.py) --------------------------------------
# Per model pack: whether its feature is switched on, and when its licence's
# use restrictions were accepted (the download that carries them needs it).

def get_model_on(pack_id: str, default: bool) -> bool:
    return bool(_load().get("models", {}).get(pack_id, {}).get("on", default))


@_changes
def set_model_on(pack_id: str, on: bool) -> None:
    data = _load()
    data.setdefault("models", {}).setdefault(pack_id, {})["on"] = bool(on)
    _save(data)


def get_model_memory(pack_id: str) -> str:
    return str(_load().get("models", {}).get(pack_id, {}).get("memory", "auto"))


@_changes
def set_model_memory(pack_id: str, mode: str) -> None:
    data = _load()
    data.setdefault("models", {}).setdefault(pack_id, {})["memory"] = mode
    _save(data)


def get_model_terms(pack_id: str) -> str | None:
    return _load().get("models", {}).get(pack_id, {}).get("accepted")


@_changes
def set_model_terms(pack_id: str, when: str) -> None:
    data = _load()
    data.setdefault("models", {}).setdefault(pack_id, {})["accepted"] = when
    _save(data)


# ----- look library (app-global) -------------------------------------------
# Imported .cube files and fitted colour matches, one JSON file each, named by
# `lut.table_key`. Global like presets, so a look imported once is there in
# every project. A project also keeps its own copy of each look its edits use
# (the "luts" map in picks.json), so it still renders if this library is
# cleared or the project moves to another machine.

LUT_DIR = CONFIG_DIR / "luts"


def _lut_path(key: str) -> Path:
    assert len(key) == 16 and all(c in "0123456789abcdef" for c in key), \
        f"not a look key: {key!r}"
    return LUT_DIR / f"{key}.json"


def list_luts() -> list[dict[str, Any]]:
    """Every look in the library, by name, without its table."""
    if not LUT_DIR.is_dir():
        return []
    out = []
    for f in LUT_DIR.glob("*.json"):
        p = json.loads(f.read_text(encoding="utf-8"))
        out.append({"key": f.stem, "name": p.get("name", ""),
                    "dim": p.get("dim"), "size": p.get("size")})
    return sorted(out, key=lambda e: e["name"].lower())


def save_lut(key: str, params: dict[str, Any]) -> None:
    LUT_DIR.mkdir(parents=True, exist_ok=True)
    fsutil.write_text(_lut_path(key), json.dumps(params))


def load_lut(key: str) -> dict[str, Any] | None:
    path = _lut_path(key)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def delete_lut(key: str) -> None:
    _lut_path(key).unlink(missing_ok=True)


# ----- remembered view, per project ---------------------------------------
# Which filter, layout and page a project was last left on, so reopening it puts
# you back where you were instead of on page 1 of everything. A user preference
# rather than anything about the photos, so it lives here and not in the db.

MAX_VIEWS = 50


def view_key(db_path: Path, project_dir: Path | None = None) -> str:
    """Identify a project the way `remember_open` files it, so the two agree on
    what counts as the same project."""
    return str(project_dir if project_dir is not None else db_path)


def get_view(key: str) -> dict[str, Any]:
    """The saved view, or {} for a project opened for the first time."""
    return _load().get("views", {}).get(key, {})


@_changes
def set_view(key: str, view: dict[str, Any]) -> None:
    data = _load()
    views = data.setdefault("views", {})
    views[key] = {**view, "saved_at": datetime.now().isoformat()}
    if len(views) > MAX_VIEWS:
        # Drop the least recently left. A page number in a project untouched for
        # that long is not worth keeping the file big for.
        oldest = sorted(views, key=lambda k: views[k].get("saved_at") or "")
        for stale in oldest[: len(views) - MAX_VIEWS]:
            del views[stale]
    _save(data)


# ----- workspaces ---------------------------------------------------------
# A workspace is a folder that holds project subfolders (each a project dir with
# its own picks.json). DaVinci-Resolve-style: pick a workspace, create projects
# by name inside it, list projects per workspace.

DEFAULT_WORKSPACE = Path.home() / "Pickapicka-Projects"

# Deleting a project only renames its folder — the photos are never touched and
# the project data stays on disk. A folder carrying this marker is skipped when
# the workspace is listed, so "undo" is just renaming it back.
DELETED_MARKER = ".deleted-"


def is_deleted_project(name: str) -> bool:
    return DELETED_MARKER in name


def deleted_project_path(project_dir: Path, stamp: str) -> Path:
    """Free path to rename `project_dir` to when it is deleted at `stamp`."""
    target = project_dir.with_name(f"{project_dir.name}{DELETED_MARKER}{stamp}")
    n = 2
    while target.exists():
        target = project_dir.with_name(f"{project_dir.name}{DELETED_MARKER}{stamp}-{n}")
        n += 1
    return target


def get_workspaces() -> list[str]:
    return _load().get("workspaces", [])


def get_current_workspace() -> str | None:
    data = _load()
    cur = data.get("current_workspace")
    if cur:
        return cur
    ws = data.get("workspaces", [])
    return ws[0] if ws else None


@_changes
def add_workspace(path: Path) -> None:
    """Register (or bump) a workspace and make it current."""
    data = _load()
    p = str(path)
    ws = [w for w in data.get("workspaces", []) if w != p]
    ws.insert(0, p)
    data["workspaces"] = ws
    data["current_workspace"] = p
    _save(data)


@_changes
def include_workspace(path: Path) -> None:
    """List a workspace without making it current, as add_workspace would:
    one projects were just moved into, while the person stays where they are."""
    data = _load()
    p = str(path)
    ws = data.setdefault("workspaces", [])
    if p not in ws:
        ws.append(p)
        _save(data)


@_changes
def set_current_workspace(path: Path) -> None:
    data = _load()
    p = str(path)
    if p not in data.get("workspaces", []):
        data.setdefault("workspaces", []).insert(0, p)
    data["current_workspace"] = p
    _save(data)


@_changes
def relocate_workspace(old: Path, new: Path) -> None:
    """A workspace's folder moved: list it at `new` in `old`'s place, current
    if `old` was. The projects inside are refiled with `project_moved`."""
    data = _load()
    o, n = str(old), str(new)
    ws = [w for w in data.get("workspaces", []) if w != n]   # `new` may be listed already
    data["workspaces"] = [n if w == o else w for w in ws]
    if n not in data["workspaces"]:
        data["workspaces"].insert(0, n)
    if data.get("current_workspace") == o:
        data["current_workspace"] = n
    _save(data)


@_changes
def forget_workspace(path: Path) -> None:
    data = _load()
    p = str(path)
    data["workspaces"] = [w for w in data.get("workspaces", []) if w != p]
    if data.get("current_workspace") == p:
        data["current_workspace"] = data["workspaces"][0] if data["workspaces"] else None
    _save(data)


# ----- where projects live ---------------------------------------------------
# New projects go in the current workspace ("workspace") or inside their photo
# folder's `.pickapicka/` ("photos"); see `projects`. A project kept with its
# photos is in no workspace, so it is listed from `known_projects`, which every
# create and open adds to.

def get_project_location() -> str:
    return _load().get("project_location", "workspace")


@_changes
def set_project_location(location: str) -> None:
    assert location in ("workspace", "photos"), f"unknown project location: {location!r}"
    data = _load()
    data["project_location"] = location
    _save(data)


def known_projects() -> list[str]:
    return _load().get("known_projects", [])


@_changes
def remember_project(project_dir: Path) -> None:
    data = _load()
    p = str(project_dir)
    known = data.setdefault("known_projects", [])
    if p not in known:
        known.append(p)
        _save(data)


@_changes
def forget_project(project_dir: Path) -> None:
    data = _load()
    p = str(project_dir)
    data["known_projects"] = [k for k in data.get("known_projects", []) if k != p]
    data.get("project_ids", {}).pop(p, None)
    _save(data)


# Each project's id (projects.ensure_id) by the folder it was last seen in. A
# project's folder can vanish, moved along with its photos; its id is then the
# only way to tell it is the one found later somewhere else.

def project_ids() -> dict[str, str]:
    return _load().get("project_ids", {})


@_changes
def note_project_id(project_dir: Path, project_id: str) -> None:
    data = _load()
    ids = data.setdefault("project_ids", {})
    if ids.get(str(project_dir)) != project_id:
        ids[str(project_dir)] = project_id
        _save(data)


@_changes
def project_moved(old: Path, new: Path) -> None:
    """Refile everything keyed by a project's folder under its new one: the
    recents entry, the remembered view and the known-projects list. Without
    this a moved project reopens on page 1 and lingers in recents at a path
    that no longer exists."""
    data = _load()
    o, n = str(old), str(new)
    o_db, n_db = str(old / "picks.json"), str(new / "picks.json")
    for r in data.get("recents", []):
        if r.get("project_dir") == o:
            r["project_dir"] = n
            r["db_path"] = n_db
            r["name"] = new.name
    if data.get("last_db_path") == o_db:
        data["last_db_path"] = n_db
    views = data.get("views", {})
    if o in views:
        views[n] = views.pop(o)
    # The new path may be known already (opened from its new place first).
    known = [k for k in data.get("known_projects", []) if k not in (o, n)]
    data["known_projects"] = known + [n]
    ids = data.get("project_ids", {})
    if o in ids:
        ids[n] = ids.pop(o)
    _save(data)
