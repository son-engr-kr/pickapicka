"""AI denoise: what the network is shown and what is made of its answer, the
frames kept on disk, and the renders that start from them.

    uv run pytest tests/test_denoise.py

The network is a stand-in that demosaics by copying each pixel's block and
smooths a little, so that none of this needs the model: what is checked is
everything round it. The RAWs are DNGs built from a known scene (rawfile.py).
"""
from __future__ import annotations

import io
import json
import os
import time

import cv2
import numpy as np
import pytest
import rawfile
from fastapi.testclient import TestClient
from PIL import Image

from pickapicka import db, denoise, editing, modelstore, raw, server, srgb


class _Input:
    name = "input"


class Network:
    """Answers as the models do: camera RGB at twice the planes' size, or the
    same three channels back, at the scale the real ones come out at."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.runs = 0
        self.brightest = 0.0
        self.answer = lambda out: out

    def get_inputs(self) -> list[_Input]:
        return [_Input()]

    def run(self, _outputs, given: dict[str, np.ndarray]) -> list[np.ndarray]:
        tile = given["input"]
        assert tile.dtype == np.float32 and tile.shape[2:] == (denoise.TILE, denoise.TILE)
        self.runs += 1
        self.brightest = max(self.brightest, float(tile.max()))
        x = tile[0]
        if self.name == denoise.BAYER:
            x = np.stack([x[0], (x[1] + x[2]) / 2.0, x[3]]).repeat(2, axis=1).repeat(2, axis=2)
        x = np.stack([cv2.blur(c, (3, 3)) for c in x])
        return [self.answer(x / np.float32(denoise._SCALE[self.name]))[None]]


@pytest.fixture
def nets(tmp_path, monkeypatch) -> dict[str, Network]:
    made = {n: Network(n) for n in (denoise.BAYER, denoise.LINEAR)}
    monkeypatch.setattr(denoise, "_session", made.__getitem__)
    return made


def _scene(h: int = 200, w: int = 300, top: float = 0.6) -> np.ndarray:
    """Smooth enough that a copied block and a demosaic agree about it."""
    yy, xx = np.mgrid[0:h, 0:w]
    v = 0.05 + (top - 0.05) * (0.5 + 0.5 * np.sin(yy / 40.0) * np.cos(xx / 50.0))
    return v[..., None] * np.array([1.0, 0.85, 0.7])


# ----- the frame it makes ---------------------------------------------------

@pytest.mark.parametrize("orientation", [1, 3, 6, 8])
@pytest.mark.parametrize("pattern", [((0, 1), (1, 2)), ((2, 1), (1, 0)), ((1, 0), (2, 1)), ((1, 2), (0, 1))],
                         ids=["RGGB", "BGGR", "GRBG", "GBRG"])
def test_it_is_the_plain_decode_without_the_noise(tmp_path, nets, orientation, pattern) -> None:
    """The same size, way up, brightness and colours, whichever corner of the
    mosaic is red."""
    path = rawfile.bayer(tmp_path / "a.dng", _scene(), orientation, pattern)
    got, plain = denoise.denoise(path), raw.decode_extended(path)
    assert got.dtype == np.uint16 and got.shape == plain.shape
    assert np.abs(got.astype(int) - plain)[8:-8, 8:-8].mean() < 1.5 * srgb.STEPS
    assert nets[denoise.LINEAR].runs == 0


def test_tiles_join_as_if_it_were_one_picture(tmp_path, nets, monkeypatch) -> None:
    path = rawfile.bayer(tmp_path / "big.dng", _scene(1000, 1500))
    done = []
    whole = denoise.denoise(path, lambda n, total: done.append((n, total)))
    assert done == [(i + 1, 4) for i in range(4)] and nets[denoise.BAYER].runs == 4
    # Cut anywhere else, it is the same frame.
    monkeypatch.setattr(denoise, "STEP", 320)
    monkeypatch.setattr(denoise, "EDGE", (denoise.TILE - 320) // 2)
    assert np.abs(denoise.denoise(path).astype(int) - whole).max() <= 1


def test_light_over_white_goes_through_it(tmp_path, nets) -> None:
    """The network is never shown a number over 1, and what the sensor held above
    white still comes out, grey staying grey."""
    scene = np.full((200, 300, 3), 0.3)
    scene[60:140, 80:220] = 1.7
    path = rawfile.bayer(tmp_path / "bright.dng", cv2.GaussianBlur(scene, (0, 0), 1.0))
    light = srgb.light_of(srgb.to_float(denoise.denoise(path)))
    assert np.allclose(light[100, 150], 1.7, rtol=0.03)
    assert np.allclose(light[20, 20], 0.3, rtol=0.03)
    assert nets[denoise.BAYER].brightest <= 1.0


def test_a_file_with_no_mosaic_goes_to_the_other_model(tmp_path, nets) -> None:
    path = rawfile.linear(tmp_path / "linear.dng", _scene())
    got, plain = denoise.denoise(path), raw.decode_extended(path)
    assert nets[denoise.BAYER].runs == 0 and nets[denoise.LINEAR].runs == 1
    assert got.shape == plain.shape and np.abs(got.astype(int) - plain)[4:-4, 4:-4].mean() < srgb.STEPS


@pytest.mark.parametrize("answer, words", [(lambda out: out * np.nan, "not a picture"),
                                           (lambda out: out * 0.5, "does not match the photo")])
def test_a_wrong_answer_stops_it(tmp_path, nets, answer, words) -> None:
    """A GPU that computes the model in half precision answers with NaN; nothing
    of that may reach a photo."""
    nets[denoise.BAYER].answer = answer
    path = rawfile.bayer(tmp_path / "a.dng", _scene())
    with pytest.raises(AssertionError, match=words):
        denoise.denoise(path)


# ----- kept on disk ---------------------------------------------------------

def _settle() -> None:
    denoise._saver.submit(lambda: None).result()


def test_a_frame_is_made_once_and_read_back_the_same(tmp_path, nets) -> None:
    path = rawfile.bayer(tmp_path / "a.dng", _scene(top=1.6))
    assert not denoise.is_kept(path)
    made = denoise.frame_for(path)
    _settle()
    assert denoise.is_kept(path) and denoise.kept_bytes() > 0 and not denoise._unsaved
    runs = nets[denoise.BAYER].runs
    again = denoise.frame_for(path)
    assert again.dtype == np.uint16 and np.array_equal(again, made) and made.max() > srgb.WHITE
    assert nets[denoise.BAYER].runs == runs


def test_a_file_that_changed_is_done_again(tmp_path, nets) -> None:
    path = rawfile.bayer(tmp_path / "a.dng", _scene())
    first = denoise.frame_for(path)
    _settle()
    rawfile.bayer(path, _scene(top=0.2))
    os.utime(path, (time.time() + 5, time.time() + 5))
    assert not denoise.is_kept(path)
    assert denoise.frame_for(path).mean() < first.mean()


def test_an_exports_frame_is_not_kept(tmp_path, nets) -> None:
    path = rawfile.bayer(tmp_path / "a.dng", _scene())
    denoise.frame_for(path, keep=False)
    _settle()
    assert not denoise.is_kept(path) and denoise.kept_bytes() == 0


def test_the_least_recently_used_frames_go_first(tmp_path, nets) -> None:
    paths = [rawfile.bayer(tmp_path / f"{i}.dng", _scene()) for i in range(3)]
    for i, p in enumerate(paths):
        denoise.frame_for(p)
        _settle()
        os.utime(denoise.frame_path(p), (1000 + i, 1000 + i))
    denoise.frame_for(paths[0])          # looked at again, so the newest now
    denoise.trim(2 * denoise.frame_path(paths[0]).stat().st_size + 10)
    assert [denoise.is_kept(p) for p in paths] == [True, False, True]
    denoise.trim(0)
    assert denoise.kept_bytes() == 0


# ----- in the app -----------------------------------------------------------

@pytest.fixture
def shoot(tmp_path, nets, monkeypatch):
    """A project of one noisy RAW and one JPEG, with the model here."""
    monkeypatch.setattr(modelstore, "is_ready", lambda pack: pack == "denoise")
    rawfile.bayer(tmp_path / "a.dng", _scene(600, 900), noise=0.02)
    Image.fromarray(np.full((60, 90, 3), 120, np.uint8)).save(tmp_path / "b.jpg")
    data = db.init_db(tmp_path, "")
    data["photos"] = [{"rel_path": "a.dng", "scene": "(none)", "type": "raw", "width": 900, "height": 600},
                      {"rel_path": "b.jpg", "scene": "(none)", "width": 90, "height": 60}]
    (tmp_path / "picks.json").write_text(json.dumps(data), encoding="utf-8")
    app = server.create_app()
    app.state.ctx.ahead = False
    app.state.ctx.load_db(tmp_path / "picks.json")
    with TestClient(app) as client:
        yield client, app.state.ctx


def _noise(img: np.ndarray) -> float:
    img = img.astype(np.float32)
    return float((img - cv2.GaussianBlur(img, (0, 0), 3)).std())


def _picture(res) -> np.ndarray:
    assert res.status_code == 200, res.text
    return np.asarray(Image.open(io.BytesIO(res.content)))


def test_every_view_of_a_photo_is_rendered_from_the_same_frame(shoot) -> None:
    client, ctx = shoot
    edit = {"pv": editing.PROCESS_VERSION, "ai_denoise": 100, "exposure": 0.5}
    ask = lambda e, **k: _picture(client.post("/api/edit/preview", json={"rel_path": "a.dng", "edit": e, **k}))
    noisy, fit = ask({**edit, "ai_denoise": 0}), ask(edit)
    assert _noise(fit) < 0.5 * _noise(noisy)
    half = ask({**edit, "ai_denoise": 50})
    assert _noise(fit) < _noise(half) < _noise(noisy)
    ctx.photo_index["a.dng"]["edit"] = editing.normalize(edit)
    buf = io.BytesIO()
    server._bake_rendered(ctx, ctx.photo_index["a.dng"], "a.dng", buf, server.ExportSettings())
    full = np.asarray(Image.open(io.BytesIO(buf.getvalue())))
    window = ask(edit, roi=[0.25, 0.25, 0.5, 0.5], out_w=450)
    viewer = _picture(client.get("/img/a.dng"))
    assert full.shape == viewer.shape == (600, 900, 3) and window.shape == (300, 450, 3)
    for name, got, part in (("fit", fit, full), ("viewer", viewer, full), ("1:1", window, full[150:450, 225:675])):
        part = cv2.resize(part, got.shape[1::-1], interpolation=cv2.INTER_AREA)
        # Softened, as each view's JPEG has its own way with what noise is left.
        a, b = (cv2.GaussianBlur(x.astype(np.float32), (0, 0), 3) for x in (got, part))
        assert np.abs(a - b).mean() < 1.0, name


def test_what_is_only_looked_at_does_not_move_with_it(shoot) -> None:
    """Faces, segments and tone ranges are found on the plain decode."""
    _, ctx = shoot
    edit = {"ai_denoise": 100}
    assert ctx.get_corrected_base("a.dng", edit) is ctx.get_decoded_base("a.dng")
    assert ctx.get_render_base("a.dng", edit).dtype == np.uint16


def test_a_jpeg_has_none_of_it(shoot, nets) -> None:
    client, ctx = shoot
    assert ctx.denoise_share("b.jpg", {"ai_denoise": 80}) == 0.0
    assert client.post("/api/edit/denoise", json={"rel_path": "b.jpg"}).status_code == 400
    res = client.post("/api/edit", json={"rel_path": "b.jpg", "edit": {"ai_denoise": 80, "exposure": 1}})
    assert res.status_code == 200
    assert ctx.photo_index["b.jpg"]["edit"]["ai_denoise"] == 0
    assert nets[denoise.BAYER].runs == 0


def test_without_the_model_the_page_is_told_which(shoot, monkeypatch) -> None:
    client, _ = shoot
    monkeypatch.setattr(modelstore, "is_ready", lambda pack: False)
    res = client.post("/api/edit/preview", json={"rel_path": "a.dng", "edit": {"ai_denoise": 60}})
    assert res.status_code == 409 and res.json()["model"] == "denoise"
    # Nothing else in the photo's edit needs it.
    assert client.post("/api/edit/preview", json={"rel_path": "a.dng", "edit": {"exposure": 1}}).status_code == 200


def test_a_frame_already_made_is_used_without_the_model(shoot, monkeypatch) -> None:
    client, _ = shoot
    assert client.post("/api/edit/denoise", json={"rel_path": "a.dng"}).json()["ready"]
    _settle()
    monkeypatch.setattr(modelstore, "is_ready", lambda pack: False)
    res = client.post("/api/edit/preview", json={"rel_path": "a.dng", "edit": {"ai_denoise": 60}})
    assert res.status_code == 200


def test_progress_is_reported_while_it_works(shoot, nets) -> None:
    client, ctx = shoot
    seen = []
    nets[denoise.BAYER].answer = lambda out: seen.append(
        client.get("/api/edit/denoise/progress?rel_path=a.dng").json()) or out
    client.post("/api/edit/denoise", json={"rel_path": "a.dng"})
    assert client.get("/api/edit/denoise/progress?rel_path=a.dng").json()["running"] is False
    assert ctx.denoising == {} and len(seen) == nets[denoise.BAYER].runs


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
