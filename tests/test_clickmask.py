"""What the object model is asked, and what is made of its answers (clickmask.py).

    uv run pytest tests/test_clickmask.py

A stand-in answers for the network, so what it is told is checked everywhere; the last
part runs where the model has been downloaded.
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from pickapicka import clickmask, edges

GRID = clickmask.GRID
SEEN = {"high_res_feats_0": np.zeros(1), "high_res_feats_1": np.zeros(1), "image_embed": np.zeros(1)}


def _square(share: float) -> np.ndarray:
    """An answer that takes in this share of the frame."""
    side = round(GRID * share ** 0.5)
    out = np.full((GRID, GRID), -5.0, np.float32)
    out[:side, :side] = 5.0
    return out


class _Network:
    """Three masks, how sure it is of each, and what it was asked."""

    def __init__(self, masks, sure):
        self.masks, self.sure, self.asked = np.stack(masks)[None], np.array([sure], np.float32), []

    def run(self, outputs, feed):
        self.asked.append(feed)
        return self.masks, self.sure


@pytest.fixture
def network(monkeypatch):
    def make(masks=(_square(0.5), _square(0.2), _square(0.1)), sure=(0.4, 0.9, 0.6)):
        net = _Network(masks, sure)
        monkeypatch.setattr(clickmask, "_answers", lambda: net)
        return net
    return make


def _points(feed) -> list[tuple]:
    assert feed["point_coords"].dtype == feed["point_labels"].dtype == np.float32
    return [(*map(float, at), float(kind)) for at, kind in zip(feed["point_coords"][0], feed["point_labels"][0])]


def test_a_click_is_asked_where_it_is_and_as_what(network) -> None:
    net = network()
    clickmask.ask(SEEN, [[0.25, 0.5, 1], [0.75, 1.0, 0]], None, _square(0.1))
    clickmask.ask(SEEN, [[0.5, 0.5, 0]], [0.125, 0.25, 0.5, 0.75], None)
    assert _points(net.asked[0]) == [(256, 512, 1), (768, 1024, 0), (0, 0, -1)]
    assert _points(net.asked[1]) == [(128, 256, 2), (512, 768, 3), (512, 512, 0), (0, 0, -1)]
    assert all(net.asked[0][k] is v for k, v in SEEN.items())


def test_the_answer_before_goes_with_the_next_question(network) -> None:
    net, last = network(), _square(0.3)
    clickmask.ask(SEEN, [[0.5, 0.5, 1]], None, None)
    clickmask.ask(SEEN, [[0.5, 0.5, 1], [0.1, 0.1, 1]], None, last)
    first, second = net.asked
    assert first["has_mask_input"] == [0.0] and not first["mask_input"].any()
    assert second["has_mask_input"] == [1.0] and np.array_equal(second["mask_input"], last[None, None])
    assert first["mask_input"].shape == second["mask_input"].shape == (1, 1, GRID, GRID)


def test_the_surest_answer_is_taken_unless_it_is_a_patch(network) -> None:
    whole, part, patch = _square(0.5), _square(0.2), _square(0.004)
    network((whole, part, patch), (0.4, 0.9, 0.6))
    assert np.array_equal(clickmask.ask(SEEN, [[0.1, 0.1, 1]], None, None), part)
    network((whole, part, patch), (0.4, 0.6, 0.9))
    one = [[0.1, 0.1, 1]]
    assert np.array_equal(clickmask.ask(SEEN, one, None, None), whole)
    # Something small in a box, or corrected down to that, is meant to be small.
    assert np.array_equal(clickmask.ask(SEEN, [], [0.0, 0.0, 0.1, 0.1], None), patch)
    assert np.array_equal(clickmask.ask(SEEN, [*one, [0.5, 0.5, 0]], None, whole), patch)


def test_the_questions_in_order() -> None:
    clicks = [[0.1, 0.1, 1], [0.2, 0.2, 0], [0.3, 0.3, 1]]
    assert clickmask.steps(clicks, None) == [1, 2, 3]
    assert clickmask.steps(clicks[:1], None) == [1]
    assert clickmask.steps([], [0, 0, 1, 1]) == [0]
    assert clickmask.steps(clicks, [0, 0, 1, 1]) == [0, 1, 2, 3], "the box by itself, then each click"
    with pytest.raises(AssertionError, match="nothing was clicked"):
        clickmask.ask(SEEN, [], None, None)


def test_the_mask_reaches_the_frames_rim() -> None:
    """The network calls the outermost row of a sky no sky."""
    logits = np.full((GRID, GRID), 6.0, np.float32)
    logits[GRID // 2:] = -6.0
    logits[0] = logits[:, 0] = logits[:, -1] = -6.0
    a = clickmask.alpha(logits, (600, 400))
    assert a.shape == (400, 600) and a.dtype == np.float32 and 0.0 <= a.min() and a.max() <= 1.0
    assert (a[:180] == 1.0).all() and (a[220:] == 0.0).all()
    # The change from one to the other takes a grid pixel or less.
    assert ((a[:, 300] > 0.0) & (a[:, 300] < 1.0)).sum() <= 400 / GRID + 1


# ----- the network itself -----------------------------------------------------

needs_model = pytest.mark.skipif(not clickmask.is_ready(), reason="the object model is not downloaded")

THINGS = {"ball": (0.27, 0.45), "box": (0.72, 0.55)}


@pytest.fixture(scope="module")
def scene():
    """A ball and a box on a table, and what the encoder makes of them."""
    w, h = 900, 600
    img = np.zeros((h, w, 3), np.float32)
    img[:] = np.linspace(150, 190, h)[:, None, None] * np.array([0.85, 0.95, 1.0])
    img[380:] = np.array([120, 90, 60]) + np.linspace(0, 30, h - 380)[:, None, None]
    y, x = np.indices((h, w))
    ball = np.hypot(x - 243, y - 270) < 130
    img[ball] = (np.array([200, 60, 50]) * (1.15 - np.hypot(x - 200, y - 220)[..., None] / 330))[ball]
    img[230:430, 540:756] = np.array([60, 110, 70])
    img = cv2.GaussianBlur(np.clip(img, 0, 255), (0, 0), 0.8) + np.random.default_rng(1).normal(0, 1.5, img.shape)
    rgb = np.clip(img, 0, 255).round().astype(np.uint8)
    square = np.zeros((h, w), bool)
    square[230:430, 540:756] = True
    return rgb, clickmask.read(rgb), {"ball": ball, "box": square}


def _overlap(scene, logits, thing) -> float:
    rgb, _, things = scene
    g = edges.guide(rgb)
    got = edges.fit(g, clickmask.alpha(logits, edges.grid(g))) > 127
    return (got & things[thing]).sum() / (got | things[thing]).sum()


@needs_model
@pytest.mark.parametrize("thing", THINGS)
def test_a_click_gives_the_thing_clicked_on(scene, thing) -> None:
    assert _overlap(scene, clickmask.ask(scene[1], [[*THINGS[thing], 1]], None, None), thing) > 0.97


@needs_model
def test_a_box_gives_what_is_in_it(scene) -> None:
    assert _overlap(scene, clickmask.ask(scene[1], [], [0.1, 0.2, 0.44, 0.7], None), "ball") > 0.97


@needs_model
def test_a_second_click_adds_the_other_and_taking_away_leaves_one(scene) -> None:
    ball, box = ([*THINGS[k], 1] for k in ("ball", "box"))
    one = clickmask.ask(scene[1], [ball], None, None)
    both = clickmask.ask(scene[1], [ball, box], None, one)
    assert (both > 0).mean() > 1.5 * (one > 0).mean()
    left = clickmask.ask(scene[1], [ball, box, [*THINGS["box"], 0]], None, both)
    assert _overlap(scene, left, "ball") > 0.9


@needs_model
def test_the_network_reads_a_photo_the_same_way_every_time(scene) -> None:
    again = clickmask.read(scene[0])
    assert all(np.array_equal(again[k], v) for k, v in scene[1].items())
    assert set(again) == {"high_res_feats_0", "high_res_feats_1", "image_embed"}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
