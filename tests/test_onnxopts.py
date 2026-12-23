"""Every ONNX Runtime session is made with KleidiAI off (onnxopts says why)."""
from __future__ import annotations

import gc
import re
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import insightface.app
import onnxruntime as ort
import pytest

from pickapicka import onnxopts

SRC = Path(onnxopts.__file__).parent


def test_the_options_turn_kleidiai_off() -> None:
    so = onnxopts.session_options(log_severity=3)
    assert so.get_session_config_entry(onnxopts.DISABLE_KLEIDIAI) == "1"
    assert so.log_severity_level == 3


def test_a_plain_session_leaves_the_graph_as_it_was_written() -> None:
    level = lambda **kw: onnxopts.session_options(**kw).graph_optimization_level
    assert level(plain=True) == ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    assert level() == ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    assert onnxopts.session_options(plain=True).get_session_config_entry(onnxopts.DISABLE_KLEIDIAI) == "1"


def test_big_networks_take_turns_and_are_let_go(monkeypatch) -> None:
    alive, most, made = weakref.WeakSet(), [], []

    class Session:
        def __init__(self, path):
            alive.add(self)

        def run(self, wanted, feed):
            most.append(len(alive))
            time.sleep(0.01)
            assert wanted is None and feed["x"] >= 0, "no such picture"
            return [feed["x"] * 2]

    def session(path, log_severity=None, plain=False):
        made.append((path, plain))
        return Session(path)

    monkeypatch.setattr(onnxopts, "session", session)
    with ThreadPoolExecutor(6) as many:
        got = list(many.map(lambda x: onnxopts.run_once("big.onnx", {"x": x}, plain=x % 2 == 0), range(6)))
    assert got == [[0], [2], [4], [6], [8], [10]] and most == [1] * 6
    assert sorted(made) == [("big.onnx", False)] * 3 + [("big.onnx", True)] * 3
    # One that fails does not keep the next from its turn.
    with pytest.raises(AssertionError):
        onnxopts.run_once("big.onnx", {"x": -1})
    assert onnxopts.run_once("big.onnx", {"x": 3}) == [6]
    gc.collect()
    assert not alive


def test_face_analysis_gives_every_model_a_session_of_ours(monkeypatch) -> None:
    models = {"detection": SimpleNamespace(model_file="det.onnx", session="theirs"),
              "landmark_2d_106": SimpleNamespace(model_file="lmk.onnx", session="theirs")}
    seen = {}

    def fake_app(allowed_modules, providers):
        seen["allowed"], seen["providers"] = allowed_modules, providers
        return SimpleNamespace(models=models)

    monkeypatch.setattr(insightface.app, "FaceAnalysis", fake_app)
    monkeypatch.setattr(onnxopts, "session", lambda path, log_severity=None: f"ours:{path}")
    app = onnxopts.face_analysis(["detection", "landmark_2d_106"])
    assert seen == {"allowed": ["detection", "landmark_2d_106"], "providers": onnxopts.PROVIDERS}
    assert {k: m.session for k, m in app.models.items()} == {
        "detection": "ours:det.onnx", "landmark_2d_106": "ours:lmk.onnx"}


def test_no_session_is_made_around_the_helper() -> None:
    """A session made straight from onnxruntime would bring the leak back.
    Generative fill is the one left as it was: its speed without KleidiAI is
    not measured yet."""
    makers = {p.relative_to(SRC).as_posix() for p in SRC.rglob("*.py")
              if re.search(r"InferenceSession\(|FaceAnalysis\(", p.read_text(encoding="utf-8"))}
    assert makers == {"onnxopts.py", "genfill.py"}
