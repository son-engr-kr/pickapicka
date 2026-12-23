"""Body shape: how a body is found and moved (bodyshape.py), where its joints are (pose.py),
the Portrait sliders that do it and what the server keeps for them.

    uv run pytest tests/test_bodyshape.py

The person is drawn (madebody.py), so every joint and width is known. The segmenter is stood
in for by the drawing's own colours, and only the last tests need the model.
"""
from __future__ import annotations

import json
import math
import time

import cv2
import numpy as np
import pytest
from PIL import Image

import madebody as M
import test_reshape
from madebody import H, U, W
from pickapicka import bodyshape, db, editing, portrait, pose, reshape, segment, server
from pickapicka.bodyshape import KEYS
from pickapicka.scorer import run_scoring

AT = (600.0, 300.0)                 # the face's middle, where one person stands alone
LOW = (600.0, H - 9.35 * U)         # and where the shoes are a quarter of a face from the photo's edge
POSES = {
    "stands": {},
    "hands on hips": {"ELBOW": (1.75, 2.75), "WRIST": (0.95, 3.95)},
    "arms out": {"ELBOW": (2.4, 1.6), "WRIST": (3.9, 1.7)},
    "arms crossed": {"ELBOW": (1.25, 2.9), "WRIST": (-0.45, 2.7)},
    "sits": {"KNEE": (0.95, 5.0), "ANKLE": (0.95, 7.0)},
}


@pytest.fixture(autouse=True)
def segmenter(monkeypatch):
    """Whatever is not the colour of the wall or the floor is somebody."""
    def probabilities(rgb):
        off = np.min([np.sqrt(((rgb.astype(np.float32) - c) ** 2).sum(axis=2)) for c in (M.WALL, M.FLOOR)], axis=0)
        out = np.zeros((*rgb.shape[:2], len(segment.CLASSES)), np.float32)
        out[..., segment.CLASSES.index("clothes")] = np.clip((off - 8.0) / 20.0, 0.0, 1.0)
        out[..., segment.CLASSES.index("background")] = 1.0 - out[..., segment.CLASSES.index("clothes")]
        return out
    monkeypatch.setattr(segment, "lit", lambda rgb, face, shadows=False: rgb)
    monkeypatch.setattr(segment, "probabilities", probabilities)


def _found(p: np.ndarray, at=AT, u: float = U, others=(), img: np.ndarray | None = None) -> dict:
    """What is found of the person `p`, with `others` as (joints, where their face is)."""
    img = M.draw([p, *(o for o, _ in others)], u) if img is None else img
    found = bodyshape.find(img, M.box(at, u), p, [(M.box(a, u), o) for o, a in others])
    assert found is not None
    return found


def _field(params: dict, *found: dict, xs=None, ys=None) -> tuple[np.ndarray, np.ndarray]:
    """How far off each place's content is, in pixels of a `W` by `H` picture."""
    xs, ys = (np.arange(0, n, 5, np.float64) if v is None else np.asarray(v, np.float64) for v, n in ((xs, W), (ys, H)))
    warps = [w for w in (bodyshape.warp(f, params) for f in found) if w is not None]
    rows = bodyshape.rows_at(warps, ys, H)
    dx, dy = np.zeros((len(ys), len(xs))), np.zeros((len(ys), len(xs)))
    for w in warps:
        bodyshape.add_field(w, dx, dy, xs, ys + rows, W, H)
    return dx, dy + rows[:, None]


def _lands(params: dict, points, *found: dict) -> np.ndarray:
    """Where the content at each of `points` ends up."""
    out = []
    for p in np.atleast_2d(np.asarray(points, np.float64)):
        q = p.copy()
        for _ in range(40):
            dx, dy = _field(params, *found, xs=[q[0]], ys=[q[1]])
            q = p - [dx[0, 0], dy[0, 0]]
        out.append(q)
    return np.array(out)


def _keeps(params: dict, *found: dict) -> float:
    """The least of its area any place keeps; 0 or less is a fold."""
    dx, dy = _field(params, *found)
    return float(((1 + np.gradient(dx, 5, axis=1)) * (1 + np.gradient(dy, 5, axis=0))
                  - np.gradient(dx, 5, axis=0) * np.gradient(dy, 5, axis=1)).min())


def _across(a: str, b: str, t: float, half: float) -> list:
    """Either side of the limb at the picture's right, `t` of the way from joint `a` to `b`."""
    p, q = (np.array(M._SIDE[k]) for k in (a, b))
    n = np.array([-(q - p)[1], (q - p)[0]]) / np.hypot(*(q - p))
    mid = p + t * (q - p)
    return [AT + U * (mid + half * n), AT + U * (mid - half * n)]


_level = lambda x, y: [AT + U * np.array([x, y]), AT + U * np.array([-x, y])]
PARTS = {
    "shoulders": _level(0.95, 1.40), "waist": _level(0.86, 3.35), "hips": _level(0.92, 4.60),
    "arm": _across("SHOULDER", "ELBOW", 0.55, 0.29), "forearm": _across("ELBOW", "WRIST", 0.5, 0.22),
    "hand": _across("ELBOW", "WRIST", 1.4, 0.20), "thigh": _across("HIP", "KNEE", 0.6, 0.39),
    "calf": _across("KNEE", "ANKLE", 0.5, 0.30), "foot": [AT + U * np.array([0.36, 8.92]), AT + U * np.array([0.96, 8.92])],
    "head": _level(0.50, 0.0), "legs": [AT + U * np.array([0.52, 4.60]), AT + U * np.array([0.66, 8.60])],
}
# By how much of itself each part changes, with the slider at its end. Less than its
# strength where a limb leaves the trunk, which stays.
CHANGES = {
    "body_width": {"shoulders": 0.10, "waist": 0.10, "hips": 0.09, "arm": 0.075, "forearm": 0.06, "thigh": 0.08, "calf": 0.075},
    "shoulders": {"shoulders": 0.10}, "waist": {"waist": 0.155}, "arms": {"arm": 0.13, "forearm": 0.15},
    "legs": {"thigh": 0.09, "calf": 0.105, "foot": 0.07, "hips": 0.05}, "leg_length": {"legs": 0.085}, "head_size": {"head": 0.09},
}


def _sizes(params: dict, found: dict) -> dict[str, float]:
    return {k: float(np.hypot(*np.subtract(*_lands(params, ends, found))) / np.hypot(*np.subtract(*ends))) - 1.0
            for k, ends in PARTS.items()}


# ----- each slider -----------------------------------------------------------

@pytest.mark.parametrize("way", [-1, 1])
@pytest.mark.parametrize("key", KEYS)
def test_each_slider_changes_the_part_it_names_and_no_other(key, way) -> None:
    got = _sizes({key: 100 * way}, _found(M.joints()))
    for part, change in got.items():
        meant = CHANGES[key].get(part)
        assert abs(change) < 0.06 if meant is None else change == pytest.approx(way * meant, abs=0.02), (part, got)
    if key != "head_size":
        assert abs(got["head"]) < 0.005
    assert abs(got["hand"]) < (0.02 if key in ("arms", "body_width") else 0.05)


def test_half_the_slider_does_half() -> None:
    found = _found(M.joints())
    whole, half = (_sizes({"waist": v}, found)["waist"] for v in (-100, -50))
    assert half == pytest.approx(whole / 2, abs=0.01)
    assert bodyshape.warp(found, dict.fromkeys(KEYS, 0)) is None


def test_a_head_stays_on_its_neck() -> None:
    crown, chin, neck = AT + U * np.array([[0.0, -0.9], [0.0, 0.65], [0.0, 1.1]])
    for v in (-100, 100):
        moved = _lands({"head_size": v}, [crown, chin, neck], _found(M.joints()))[:, 1] - [crown[1], chin[1], neck[1]]
        assert np.sign(-v) * moved[0] > 0.15 * U and np.abs(moved[1:]).max() < 0.05 * U


def test_a_hanging_arm_stays_beside_a_slimmer_waist_and_a_hand_on_the_hip_goes_with_it() -> None:
    down, on = _found(M.joints()), _found(M.joints(**POSES["hands on hips"]))
    wrist = lambda p: p[pose.L_WRIST, :2]
    hangs, holds = M.joints(), M.joints(ELBOW=(1.75, 2.75), WRIST=(0.95, 3.6))
    assert np.abs(_lands({"waist": -100}, wrist(hangs), down) - wrist(hangs)).max() < 0.02 * U
    on = _found(holds)
    moved, side = _lands({"waist": -100}, [wrist(holds), AT + U * np.array([0.86, 3.6])], on) - [wrist(holds), AT + U * np.array([0.86, 3.6])]
    assert moved[0] < -0.08 * U and moved[0] == pytest.approx(side[0], abs=0.03 * U)


@pytest.mark.parametrize("name", POSES)
def test_nothing_folds_or_smears(name) -> None:
    found = _found(M.joints(**POSES[name]))
    for key in KEYS:
        for v in (-100, 100):
            assert _keeps({key: v}, found) > 0.45, (key, v)
    for v in (-100, 100):
        assert _keeps(dict.fromkeys(KEYS, v), found) > 0.35, v


def test_away_from_the_body_nothing_moves() -> None:
    p = M.joints()
    found = _found(p)
    body = M.draw([p], ground=np.zeros((H, W, 3), np.uint8), all_one=(255, 255, 255))[..., 0] > 127
    off = cv2.distanceTransform((~body).astype(np.uint8), cv2.DIST_L2, 5)[::5, ::5] / U
    dx, dy = _field({**dict.fromkeys(KEYS, -100), "leg_length": 0}, found)
    far = np.hypot(dx, dy) / U
    assert far[off > 2.6].max() < 1e-3 and far[off < 0.2].max() > 0.05


def test_the_move_ends_inside_what_was_looked_at() -> None:
    at = (600.0, 480.0)                                      # clear of the photo's own edges
    hidden = M.joints(at)
    hidden[[pose.L_ELBOW, pose.R_ELBOW, pose.L_WRIST, pose.R_WRIST], 2] = 0.1        # sleeves taken for the trunk
    for found in (_found(M.joints(at), at), _found(hidden, at)):
        assert min(found["crop"][:2]) > 0 and max(np.add(found["crop"][:2], found["crop"][2:])) < 1
        w = bodyshape.warp(found, dict.fromkeys(KEYS, -100))
        for move, size in ((w.dx, W), (w.dy, H)):
            rim = np.concatenate([move[0], move[-1], move[:, 0], move[:, -1]])
            assert np.abs(rim).max() * size < 0.002 * U < 0.05 * U < np.abs(move).max() * size


def test_level_lines_stay_level_behind_an_arm_and_upright_ones_behind_one_held_out() -> None:
    dx, dy = _field({"arms": -100}, _found(M.joints()))
    assert np.abs(dy).max() < 0.01 * U < 0.03 * U < np.abs(dx).max()
    dx, dy = _field({"arms": -100}, _found(M.joints(**POSES["arms out"])))
    assert np.abs(dx).max() < 0.01 * U < 0.03 * U < np.abs(dy).max()


def test_a_patch_of_the_wall_taken_for_somebody_does_not_move_as_an_arm_does() -> None:
    p = M.joints()
    img = M.draw([p])
    beside = img.copy()
    x, y = (int(v) for v in AT + U * np.array([2.22, 3.6]))             # in an arm's reach, off its outline
    cv2.rectangle(beside, (x, y), (x + 14, y + 40), M.SHIRT, -1)
    params = {"arms": -100, "waist": -100}
    a, b = (_field(params, _found(p, img=i)) for i in (img, beside))
    assert np.abs(np.subtract(a, b)).max() < 0.002 * U


# ----- the photo's edges -----------------------------------------------------

def test_nothing_is_read_from_outside_the_photo() -> None:
    for at in ((60.0, 300.0), (W - 60.0, 300.0), (600.0, 60.0)):         # cut off by either side, or the top
        found = _found(M.joints(at), at)
        for v in (-100, 100):
            dx, dy = _field({**dict.fromkeys(KEYS, v), "leg_length": 0}, found)
            x, y = np.arange(0, W, 5) + dx, np.arange(0, H, 5)[:, None] + dy
            assert x.min() > -0.02 * U and x.max() < W + 0.02 * U and y.min() > -0.02 * U and y.max() < H + 0.02 * U
            assert _keeps({**dict.fromkeys(KEYS, v), "leg_length": 0}, found) > 0.35


# ----- the length of the legs ------------------------------------------------

@pytest.mark.parametrize("v", [-100, 100])
def test_longer_legs_stretch_whole_rows(v) -> None:
    w = bodyshape.warp(_found(M.joints()), {"leg_length": v})
    assert not w.dx.any() and not w.dy.any(), "a line would bend"
    ys = np.arange(H, dtype=np.float64)
    reads = ys + bodyshape.rows_at([w], ys, H)
    assert np.diff(reads).min() > 0.6 and np.diff(reads).max() < 1.5
    assert abs(reads[0]) < 1.0 and abs(reads[-1] - (H - 1)) < 1.0, "the photo's own first and last rows"


def test_feet_near_the_edge_stay_in_the_picture() -> None:
    p = M.joints(LOW)
    found = _found(p, LOW)
    sole = np.array([p[pose.L_ANKLE, 0], p[pose.L_ANKLE, 1] + 0.5 * U])
    head = np.array([LOW[0], LOW[1] - 0.8 * U])
    foot, top = _lands({"leg_length": 100}, [sole, head], found)
    assert sole[1] < foot[1] < H - 0.1 * U and 0 < top[1] < head[1], "the rest comes from over the head"


def test_who_sits_or_shows_no_legs_has_none_to_lengthen() -> None:
    assert bodyshape.warp(_found(M.joints(**POSES["sits"])), {"leg_length": 100}).rows is None
    p = M.joints()
    p[[pose.L_KNEE, pose.R_KNEE, pose.L_ANKLE, pose.R_ANKLE], 2] = 0.05
    assert bodyshape.warp(_found(p), {"leg_length": 100}).rows is None


def test_legs_cut_off_by_the_photo_can_only_get_longer() -> None:
    p = M.joints()
    p[[pose.L_ANKLE, pose.R_ANKLE], 2] = 0.05
    found = _found(p)
    assert bodyshape.warp(found, {"leg_length": -100}).rows is None, "what is under the edge is not in the photo"
    hip, knee = (p[k, :2] for k in (pose.L_HIP, pose.L_KNEE))
    a, b = _lands({"leg_length": 100}, [hip, knee], found)
    assert (b - a)[1] == pytest.approx(1.09 * (knee - hip)[1], rel=0.02) and a[1] == pytest.approx(hip[1], abs=3.0)


# ----- somebody else ---------------------------------------------------------

def _pair(apart: float = 3.2) -> tuple[list, list]:
    """Two people whose arms cross, and what is found of each."""
    ats = [(440.0, 300.0), (440.0 + apart * U, 320.0)]
    ps = [M.joints(a) for a in ats]
    img = M.draw(ps)
    return ps, [_found(ps[i], ats[i], others=[(ps[1 - i], ats[1 - i])], img=img) for i in (0, 1)]


def test_a_neighbours_face_does_not_move() -> None:
    for apart in (1.6, 2.4, 3.2):
        ps, (mine, _) = _pair(apart)
        face = ps[1][pose.NOSE, :2] - [0.0, 0.1 * U]
        ring = face + U * np.array([[0.5 * math.cos(t), 0.66 * math.sin(t)] for t in np.linspace(0, 2 * np.pi, 17)])
        for v in (-100, 100):
            params = {**dict.fromkeys(KEYS, v), "leg_length": 0}
            assert np.abs(_lands(params, [face, *ring], mine) - [face, *ring]).max() < 0.012 * U, apart


def test_making_one_slimmer_leaves_the_other_as_they_were() -> None:
    ps, (mine, _) = _pair()
    waist = ps[1][pose.NOSE, :2] + U * np.array([[0.86, 3.25], [-0.86, 3.25]])
    own = ps[0][pose.NOSE, :2] + U * np.array([[0.86, 3.25], [-0.86, 3.25]])
    wide = lambda ends: float(np.subtract(*_lands({"body_width": -100, "waist": -100}, ends, mine))[0]) / (1.72 * U)
    assert wide(own) < 0.80 and wide(waist) == pytest.approx(1.0, abs=0.03)


def test_two_who_stand_are_lengthened_once() -> None:
    ps, both = _pair()
    hip, ankle = (ps[0][k, :2] for k in (pose.L_HIP, pose.L_ANKLE))
    legs = lambda *found: float(np.subtract(*_lands({"leg_length": 100}, [ankle, hip], *found))[1])
    assert legs(*both) == pytest.approx(legs(both[0]), rel=0.01) and legs(*both) == pytest.approx(1.09 * (ankle - hip)[1], rel=0.01)


# ----- whose body ------------------------------------------------------------

def test_a_body_that_cannot_be_seen_is_none() -> None:
    p, img = M.joints(), M.draw([M.joints()])
    assert bodyshape.find(img, M.box(), None) is None
    hidden = p.copy()
    hidden[pose.L_SHOULDER, 2] = 0.2
    assert bodyshape.find(img, M.box(), hidden) is None
    small = M.joints((60.0, 30.0), 12.0)
    assert bodyshape.find(img, M.box((60.0, 30.0), 12.0), small) is None


def test_the_segmenter_is_shown_the_shadows_lifted_by_the_face(monkeypatch) -> None:
    shown = {}
    monkeypatch.setattr(segment, "lit", lambda rgb, face, shadows=False: shown.update(rgb=rgb, face=face, shadows=shadows) or rgb)
    _found(M.joints())
    x0, y0, x1, y1 = shown["face"]
    face = shown["rgb"][y0:y1, x0:x1].reshape(-1, 3)
    assert shown["shadows"] and np.abs(np.median(face, axis=0) - M.SKIN).max() < 12 and 18 <= x1 - x0 <= 23


def test_who_is_near_enough_to_matter() -> None:
    assert bodyshape.near(M.box((200, 300)), M.box((900, 300)), W, H)
    assert not bodyshape.near(M.box((60, 300), 30.0), M.box((900, 300), 30.0), W, H)


def test_a_warp_is_worked_out_once_and_the_last_ones_are_kept(monkeypatch) -> None:
    monkeypatch.setattr(bodyshape, "_MADE_MAX", 3)
    found = _found(M.joints())
    first = bodyshape.warp(found, {"waist": -30})
    assert bodyshape.warp(found, {"waist": -30, "exposure": 1}) is first
    assert bodyshape.warp(_found(M.joints()), {"waist": -30}) is not first, "another body"
    for v in (1, 2, 3):
        bodyshape.warp(found, {"waist": v})
    assert len(bodyshape._made) == 3 and bodyshape.warp(found, {"waist": -30}) is not first


# ----- the picture -----------------------------------------------------------

def _wall(k: float = 1.0) -> np.ndarray:
    """A wall of soft blotches, so that a moved pixel shows, `k` of the size."""
    w, h = round(W * k), round(H * k)
    noise = np.random.default_rng(7).normal(0, 60, (H // 20, W // 20, 1)).astype(np.float32)
    blotches = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)[..., None]
    return np.clip(np.array(M.WALL, np.float32) + blotches, 0, 255).astype(np.uint8)


def _face(found: dict | None, at=AT, u: float = U) -> dict:
    """A face with its body, and landmarks where the reshape module looks for them."""
    made, box = test_reshape._face(), np.array(M.box(at, u))
    lm = (np.array(made["landmarks"]) - made["box"][:2]) / made["box"][2:] * box[2:] + box[:2]
    return {"box": box.tolist(), "landmarks": lm.tolist(), "body": found}


MIX = {"body_width": -40, "shoulders": 30, "waist": -80, "arms": -60, "legs": -50, "leg_length": 100, "head_size": -60}


@pytest.mark.parametrize("at, params, spots", [
    (AT, MIX, [[0.0, 0.0], [0.6, 3.3], [-1.6, 3.7], [0.6, 6.0], [2.6, 3.0], [0.0, 9.6]]),
    (LOW, {"head_size": -100, "leg_length": 100}, [[0.0, -0.8], [0.45, 0.0], [0.0, 0.6]]),    # what the legs need comes from over the head
])
def test_the_picture_moves_as_the_field_says(at, params, spots) -> None:
    face = _face(_found(M.joints(at), at), at)
    spots = np.rint(at + U * np.array(spots))
    img = np.zeros((H, W, 3), np.float32)
    for s in spots:
        cv2.circle(img, tuple(int(v) for v in s), 9, (1.0, 1.0, 1.0), -1, cv2.LINE_AA)
    out = reshape.apply_reshape(img, params, [face])
    yy, xx = np.mgrid[:H, :W]
    for s, q in zip(spots, _lands(params, spots, face["body"])):
        near = out[..., 0] * (np.hypot(xx - q[0], yy - q[1]) < 18)
        got = np.array([(near * xx).sum(), (near * yy).sum()]) / near.sum()
        assert np.hypot(*(got - q)) < 0.6, (s, q, got)


@pytest.mark.parametrize("k", [0.12, 0.3, 0.6, 1.7])
def test_another_size_shows_the_same(k) -> None:
    face, p = _face(_found(M.joints())), M.joints()
    whole = reshape.apply_reshape(M.draw([p], ground=_wall()).astype(np.float32) / 255, MIX, [face])
    size = (round(W * k), round(H * k))
    big = M.draw([p], ground=_wall()).astype(np.float32) / 255
    shrink = lambda a: cv2.resize(a, size, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    here = reshape.apply_reshape(shrink(big), MIX, [face])
    assert np.abs(here - shrink(whole)).mean() < 0.35 * np.abs(shrink(big) - shrink(whole)).mean()
    assert np.quantile(np.abs(here - shrink(whole)), 0.99) < 0.06


def test_a_window_of_the_render_is_a_piece_of_the_whole() -> None:
    img = M.draw([M.joints()], ground=_wall())
    face = _face(_found(M.joints()))
    edit = {"pv": 4, "exposure": 0.3, "portrait": {**MIX, "face_width": -100}}
    whole = editing.render(img, edit, faces=[face])
    pad = int(math.ceil(editing.effect_padding(edit, max(W, H), [face])))
    for x0, y0, x1, y1 in ((420, 180, 760, 520), (560, 700, 900, 1100), (0, 1300, 500, H)):
        a0, b0, a1, b1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
        got = editing.render(img[b0:b1, a0:a1], edit, faces=[face], roi=(a0 / W, b0 / H, (a1 - a0) / W, (b1 - b0) / H))
        got = got[y0 - b0:y1 - b0, x0 - a0:x1 - a0]
        assert np.abs(got.astype(int) - whole[y0:y1, x0:x1]).max() <= 2


def test_the_room_round_a_window_covers_the_furthest_read() -> None:
    face = _face(_found(M.joints()))
    for params in (MIX, dict.fromkeys(KEYS, 100), {"leg_length": 100}):
        assert np.hypot(*_field(params, face["body"])).max() + 4 <= reshape.padding(params, [face], max(W, H))


def test_the_faces_own_shape_goes_with_a_smaller_head() -> None:
    img = M.draw([M.joints()], ground=_wall()).astype(np.float32) / 255
    face = _face(_found(M.joints()))
    head, own = {"head_size": -100, "leg_length": 100}, {"face_width": -100}
    both = reshape.apply_reshape(img, {**head, **own}, [face])
    by_turns = reshape.apply_reshape(reshape.apply_reshape(img, own, [face]), head, [face])
    at = np.s_[150:480, 440:760]
    assert np.abs(both - by_turns)[at].mean() < 0.25 * np.abs(both - reshape.apply_reshape(img, head, [face]))[at].mean()


def test_a_face_without_a_body_is_left_and_one_not_looked_for_is_a_mistake() -> None:
    img = M.draw([M.joints()]).astype(np.float32) / 255
    assert np.array_equal(reshape.apply_reshape(img, {"waist": -100}, [_face(None)]), img)
    face = _face(None)
    del face["body"]
    with pytest.raises(AssertionError, match="bodyshape.find"):
        reshape.apply_reshape(img, {"waist": -100}, [face])


def test_each_has_their_own() -> None:
    ps, (a, b) = _pair(4.5)
    faces = [_face(a, (440.0, 300.0)), _face(b, (890.0, 320.0))]
    img = M.draw(ps, ground=_wall()).astype(np.float32) / 255
    x, y, w, h = faces[1]["box"]
    params = {"waist": -100, "faces": [{"at": [x + w / 2, y + h / 2], "waist": 0}]}
    moved = np.abs(reshape.apply_reshape(img, portrait.normalize(params), faces) - img).max(axis=2)
    assert moved[600:660, 340:540].max() > 0.1 and moved[600:660, 800:980].max() < 0.02


def test_where_a_moved_face_is_is_told() -> None:
    face = _face(_found(M.joints(LOW), LOW), LOW)
    x, y, w, h = face["box"]
    img = np.zeros((H, W, 3), np.float32)
    cv2.rectangle(img, (round(x * W), round(y * H)), (round((x + w) * W), round((y + h) * H)), (1.0, 1.0, 1.0), -1)
    params = {"head_size": -100, "leg_length": 100}
    shown = np.argwhere(reshape.apply_reshape(img, params, [face])[..., 0] > 0.5)
    (y0, x0), (y1, x1) = shown.min(axis=0), shown.max(axis=0)
    bx, by, bw, bh = reshape.boxes(params, [face], W, H)[0]
    assert np.abs(np.array([bx * W, by * H, (bx + bw) * W, (by + bh) * H]) - [x0, y0, x1, y1]).max() < 3.0
    assert bw < 0.95 * w and by + bh < y + h - 0.05 * U / H, "smaller, and up with the longer legs"
    assert reshape.boxes({"face_width": 50}, [face], W, H) is None


# ----- the panel -------------------------------------------------------------

def test_only_a_face_that_asks_has_its_body_looked_for() -> None:
    face, other = _face(None), _face(None, (900.0, 300.0))
    at = [M.box()[0] + M.box()[2] / 2, M.box()[1] + M.box()[3] / 2]
    asks = lambda params, f: "body" in portrait.finds(portrait.normalize(params), f, W, H)
    for key in KEYS:
        assert asks({key: -5}, face)
    assert not asks({"face_width": 40, "clothes": 10}, face)
    own = {"faces": [{"at": at, "waist": -20}]}
    assert asks(own, face) and not asks(own, other)
    assert not asks({"waist": -20, "faces": [{"at": at, "waist": 0}]}, face)


def test_an_edit_without_its_bodies() -> None:
    at = {"at": [0.5, 0.2]}
    full = portrait.normalize({"smooth": 30, "waist": -20, "faces": [{**at, "eyes": 40, "legs": 10}]})
    bare = portrait.without_body(full)
    assert portrait.shapes_body(full) and not portrait.shapes_body(bare)
    assert bare["smooth"] == 30 and bare["faces"][0]["eyes"] == 40
    assert portrait.shapes_body(portrait.normalize({"faces": [{**at, "legs": 10}]}))
    assert not portrait.shapes_body(portrait.without_body(portrait.normalize({"waist": -20}))) and not portrait.shapes_body(None)


# ----- the server ------------------------------------------------------------

def _route(app, path: str, method: str):
    for route in app.routes:
        if getattr(route, "path", None) == path and method in getattr(route, "methods", ()):
            return route.endpoint
    raise LookupError(f"{method} {path}")


PAIR_AT = [(440.0, 300.0), (760.0, 320.0)]


@pytest.fixture
def opened(tmp_path, monkeypatch):
    """A project of one photo of two people; whether the model is there, whose joints were
    read, and how often a body was looked for."""
    photos, proj = tmp_path / "shoot", tmp_path / "proj"
    photos.mkdir()
    ps = [M.joints(a) for a in PAIR_AT]
    Image.fromarray(M.draw(ps, ground=_wall())).save(photos / "a.png")
    (proj / ".cache").mkdir(parents=True)
    run_scoring(photos, "", proj / "picks.json", with_faces=False, progress_cb=lambda *a: None,
                project_dir=proj, subject_classes=[], detect_faces=False)
    assert len(db.load(proj / "picks.json")["photos"]) == 1
    nothing = np.zeros((8, 8), np.float32)
    bare = lambda face: {k: v for k, v in face.items() if k != "body"}
    monkeypatch.setattr(server.portrait_mod, "analyze", lambda frame: [
        {**bare(_face(None, a)), "crop": [0.3, 0.1, 0.4, 0.3], "skin": nothing, "neck": nothing, "ramps": {}} for a in PAIR_AT])
    seen = {"ready": True, "read": [], "looked": 0}

    def read(rgb, face):
        seen["read"].append(round(face[0]))
        k = rgb.shape[1] / W
        return ps[min((0, 1), key=lambda i: abs(face[0] + face[2] / 2 - PAIR_AT[i][0] * k))] * [k, k, 1.0]
    find = bodyshape.find
    monkeypatch.setattr(pose, "is_ready", lambda: seen["ready"])
    monkeypatch.setattr(pose, "read", read)
    monkeypatch.setattr(bodyshape, "find", lambda *a: seen.update(looked=seen["looked"] + 1) or find(*a))
    app = server.create_app()
    _route(app, "/api/project/open", "POST")(server.OpenProjectPayload(project_dir=str(proj)))
    deadline = time.monotonic() + 30
    while not _route(app, "/api/state", "GET")()["opening"]["ready"]:
        assert time.monotonic() < deadline
        time.sleep(0.02)
    return app, seen


def test_a_body_is_found_once_and_its_joints_read_once_for_everybody(opened) -> None:
    app, seen = opened
    faces = lambda edit: app.state.ctx.portrait_faces("a.png", {"pv": 4, **edit})
    assert "body" not in faces({"portrait": {"smooth": 40}})[0] and not seen["read"]
    one = faces({"portrait": {"waist": -40}})
    assert len(seen["read"]) == 2 == len(set(seen["read"])) and seen["looked"] == 2
    two = faces({"exposure": 1.0, "portrait": {"waist": -90, "legs": 20},
                 "healing": {"ops": [{"kind": "heal", "points": [[0.35, 0.4]], "radius": 0.02}]}})
    assert all(a is b for a, b in zip(one, two)) and seen["looked"] == 2, "a repair has it looked for again"
    assert [len(f["body"]["others"]) for f in one] == [1, 1] and one[0]["body"]["others"][0][1] is not None


def test_the_page_is_told_which_model_is_missing(opened) -> None:
    app, seen = opened
    preview = lambda portrait: _route(app, "/api/edit/preview", "POST")(
        server.EditPreviewPayload(rel_path="a.png", edit={"pv": 4, "portrait": portrait}))
    seen["ready"] = False
    with pytest.raises(server.ModelMissing) as missing:
        preview({"waist": -40})
    assert missing.value.pack_id == "body"
    assert "x-face-boxes" not in preview({"face_width": -40}).headers
    seen["ready"] = True
    boxes = json.loads(preview({"head_size": -100}).headers["x-face-boxes"])
    assert len(boxes) == 2 and all(b[2] < 0.95 * U / W for b in boxes)


def test_a_tile_does_without_the_model_and_is_made_again_with_it(opened) -> None:
    app, seen = opened
    ctx = app.state.ctx
    photo, src = ctx.photo_index["a.png"], ctx.source_path("a.png")
    tile = lambda: server._thumb_of(ctx, photo, src)
    photo["edit"] = {"pv": 4, "saturation": -100, "portrait": {"waist": -100, "body_width": -100}}
    seen["ready"] = False
    without = tile()
    seen["ready"] = True
    shaped = tile()
    assert shaped != without and tile() == shaped
    a, b = (np.asarray(Image.open(p).convert("RGB")).astype(int) for p in (without, shaped))
    assert np.abs(a - b).mean() > 0.5 and np.abs(a[..., 0] - a[..., 1]).mean() < 3, "the rest of the edit is there"


# ----- the model -------------------------------------------------------------

needs_model = pytest.mark.skipif(not pose.is_ready(), reason="the body model is not downloaded")
_in_px = lambda at, u=U: (at[0] - u / 2, at[1] - 0.65 * u, u, 1.3 * u)


@needs_model
@pytest.mark.parametrize("name", ["stands", "hands on hips", "arms out"])
def test_the_model_reads_where_the_joints_are(name) -> None:
    p = M.joints(**POSES[name])
    got = pose.read(M.draw([p]), _in_px(AT))
    assert np.hypot(*(got[:, :2] - p[:, :2]).T).max() < 0.4 * U and got[:, 2].min() > pose.SEEN


@needs_model
def test_the_model_reads_whose_face_it_is_given() -> None:
    ps = [M.joints(a) for a in PAIR_AT]
    img = M.draw(ps)
    for p, at in zip(ps, PAIR_AT):
        assert np.hypot(*(pose.read(img, _in_px(at))[:, :2] - p[:, :2]).T).max() < 0.6 * U


@needs_model
@pytest.mark.parametrize("k", [0.25, 2.5])
def test_the_model_reads_any_size(k) -> None:
    img = cv2.resize(M.draw([M.joints()]), None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    got = pose.read(img, tuple(v * k for v in _in_px(AT)))
    assert np.hypot(*(got[:, :2] / k - M.joints()[:, :2]).T).max() < 0.45 * U


@needs_model
def test_a_face_with_nobody_under_it_has_no_body() -> None:
    assert pose.read(np.full((H, W, 3), M.WALL, np.uint8), _in_px(AT)) is None
    assert pose.read(M.draw([M.joints()]), _in_px((600.0 + 2.2 * U, 330.0))) is None, "a poster's, beside somebody"


def test_a_large_photo_is_averaged_and_not_skipped_through() -> None:
    noise = np.random.default_rng(3).normal(128, 40, (2400, 1800, 3)).clip(0, 255).astype(np.uint8)
    crop, centre, k = pose._crop(noise, (300.0, 300.0, 1300.0, 2100.0))
    assert crop.shape == (256, 192, 3) and tuple(centre) == (800.0, 1200.0) and k > 8
    assert crop[40:-40, 40:-40].std() < 0.3 * noise.std()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
