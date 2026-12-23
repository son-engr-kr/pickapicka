"""Shared test setup.

Every test gets an application-data directory of its own. userstate takes its
paths at import time, and opening a project files it under them (recents,
known projects, their ids); without this, a test run filed its temporary
projects into the real state.json.

And a Claude Code folder of its own: the skill the app writes there (skill.py)
would otherwise land in the real ~/.claude, as it once did from a test. And a
folder for denoised frames, which are kept for the whole app and trimmed to a
ceiling: a test could otherwise push out the ones a photographer is working on.

What a test's own directory replaces is a temporary one as well, set below before
anything reads it, and never the real one. A project is "ready" a moment before it
is filed, so a test can end with the app's thread about to write: that write went to
whatever the paths had been put back to, and once replaced a real state.json, with
its list of projects and its presets, by a test's.
"""
from __future__ import annotations

import atexit
import os
import shutil
import tempfile
from pathlib import Path

import pytest

from pickapicka import paths

ROOT = Path(tempfile.mkdtemp(prefix="pickapicka-tests-"))
atexit.register(shutil.rmtree, ROOT, ignore_errors=True)
# The old installs' too: the command line moves what it finds there into DATA_DIR.
_OWN = {"DATA_DIR": ROOT / "data", "PREVIOUS_DATA_DIR": ROOT / "old-data",
        "PREVIOUS_CACHE_DIR": ROOT / "old-cache", "LEGACY_DIR": ROOT / "old-dotfile"}
for _name, _path in _OWN.items():
    setattr(paths, _name, _path)

from pickapicka import denoise, skill, userstate  # noqa: E402

assert userstate.STATE_FILE.is_relative_to(ROOT) and userstate.LUT_DIR.is_relative_to(ROOT)
denoise.FRAMES = ROOT / "denoised"
skill.CLAUDE_DIR = ROOT / ".claude"
skill.DEFAULT_DIR = ROOT / ".claude" / "skills" / "pickapicka"


@pytest.fixture(autouse=True)
def _own_app_data(tmp_path_factory, monkeypatch):
    home = tmp_path_factory.mktemp("app-data")
    for name in (*_OWN, "CACHE_DIR", "MODEL_DIR"):      # put back after a test that reloads `paths`
        monkeypatch.setattr(paths, name, getattr(paths, name))
    monkeypatch.setattr(userstate, "CONFIG_DIR", home)
    monkeypatch.setattr(userstate, "STATE_FILE", home / "state.json")
    monkeypatch.setattr(userstate, "LUT_DIR", home / "luts")
    monkeypatch.setattr(denoise, "FRAMES", home / "denoised")
    monkeypatch.setattr(skill, "CLAUDE_DIR", home / ".claude")
    monkeypatch.setattr(skill, "DEFAULT_DIR", home / ".claude" / "skills" / "pickapicka")


@pytest.fixture
def unplugged() -> tuple[Path, str]:
    """Where a drive that is not connected would be, and its name."""
    if os.name == "nt":
        letter = next(f"{c}:" for c in "ZYXWVUTS" if not Path(f"{c}:\\").exists())
        return Path(f"{letter}\\"), letter
    return Path("/Volumes/pickapicka-unplugged"), "pickapicka-unplugged"
