"""Atomic JSON-backed store for photo decisions and scores."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import fsutil

DB_VERSION = 1


def load(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data.get("version") == DB_VERSION, f"unsupported db version: {data.get('version')}"
    return data


def save(path: Path, data: dict[str, Any]) -> None:
    """The whole project, on every decision, mark and edit. Compact rather
    than indented: json only uses its C encoder without `indent`, and the pure
    Python one held the GIL long enough to stall every other request. On a
    large project (4.5 MB indented) a save took 55 ms and now takes 10, and the
    file is 2.6 MB."""
    fsutil.write_text(path, json.dumps(data, ensure_ascii=False, separators=(",", ":")))


def init_db(photo_root: Path, jpeg_subdir: str, raw_subdir: str = "") -> dict[str, Any]:
    return {
        "version": DB_VERSION,
        "photo_root": str(photo_root),
        "jpeg_subdir": jpeg_subdir,
        "raw_subdir": raw_subdir,
        "scored_at": None,
        "brackets": [],
        "photos": [],
    }
