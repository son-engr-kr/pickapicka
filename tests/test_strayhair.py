"""Stray hair: finding the single hairs round a head and putting the background back
(strayhair.py), the Portrait slider that does it, and what the server keeps for it.

    uv run pytest tests/test_strayhair.py

The head is drawn, so the background under every hair is known, and the segmenter is
stood in for by the drawing itself: none of this needs the model.
"""
from __future__ import annotations

import time

import cv2
import numpy as np
import pytest
from PIL import Image

from pickapicka import db, editing, portrait, segment, server, srgb, strayhair
from pickapicka.scorer import run_scoring

W, H = 900, 640
BOX = [350 / W, 250 / H, 200 / W, 240 / H]           # the face's
FACE = 200.0
HAIR, SKIN, CLOTHES = (34, 26, 24), (206, 160, 136), (60, 84, 120)
LAMP = ((330, 110), 34)


def _shape(*ellipses, body: bool = False) -> np.ndarray:
    m = np.zeros((H, W), np.uint8)
    for (cx, cy), (rx, ry) in ellipses:
        cv2.ellipse(m, (cx, cy), (rx, ry), 0, 0, 360, 255, -1, cv2.LINE_AA)
    if body:
        cv2.rectangle(m, (230, 560), (670, H), 255, -1)
    return cv2.GaussianBlur(m, (0, 0), 1.2).astype(np.float32) / 255.0


FACE_AT = _shape(((450, 370), (88, 118)))
HAIR_AT = _shape(((450, 330), (142, 165))) * (1.0 - FACE_AT)
BODY_AT = _shape(body=True) * (1.0 - FACE_AT) * (1.0 - HAIR_AT)


def _wall(kind: str) -> np.ndarray:
    """What is behind: a plain wall with a gradient, or one with a soft rail and a lamp."""
    x = np.linspace(0.0, 1.0, W)[None, :, None]
    if kind == "dark":
        return np.broadcast_to(np.array([26.0, 30.0, 38.0]) * (0.8 + 0.4 * x), (H, W, 3)).copy()
    img = np.broadcast_to(np.array([196.0, 190.0, 180.0]) * (0.85 + 0.2 * x), (H, W, 3)).copy()
    if kind == "busy":
        rail = np.zeros((H, W, 3), np.float64)
        rail[:, 505:545] = np.array([-90.0, -100.0, -110.0])
        img += cv2.GaussianBlur(rail, (0, 0), 7)
        lamp = np.zeros((H, W), np.uint8)
        cv2.circle(lamp, *LAMP, 255, -1, cv2.LINE_AA)
        a = (lamp / 255.0)[..., None]
        img = img * (1 - a) + np.array([255.0, 252.0, 240.0]) * a
    return img


def _strands(seed: int = 3, n: int = 26, over: tuple[float, float] = (-2.7, -0.45)) -> np.ndarray:
    """How much of each pixel a stray hair covers: arcs a pixel wide, off the top and
    the sides of the head, or off the part of it between two angles."""
    rng, k = np.random.default_rng(seed), 4
    big = np.zeros((H * k, W * k), np.uint8)
    for _ in range(n):
        t = rng.uniform(*over)
        start = np.array([450 + 138 * np.cos(t), 330 + 160 * np.sin(t)])
        out = np.array([np.cos(t), np.sin(t)])
        bend = np.array([-out[1], out[0]]) * rng.uniform(-45, 45)
        end = start + out * rng.uniform(40, 85) + bend
        mid = (start + end) / 2 + out * rng.uniform(5, 20)
        s = np.linspace(0, 1, 40)[:, None]
        line = (1 - s) ** 2 * start + 2 * s * (1 - s) * mid + s ** 2 * end
        cv2.polylines(big, [np.rint(line * k).astype(np.int32)], False, 255, 4, cv2.LINE_AA)
    return cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


STRANDS = _strands()


def _photo(kind: str = "plain", strands: np.ndarray | None = STRANDS, noise: float = 2.0,
           hair=HAIR, light: float = 1.0) -> np.ndarray:
    img = _wall(kind)
    if strands is not None:
        a = 0.85 * strands[..., None]
        img = img * (1 - a) + np.array(hair, np.float64) * a
    for at, colour in ((HAIR_AT, HAIR), (FACE_AT, SKIN), (BODY_AT, CLOTHES)):
        img = img * (1 - at[..., None]) + np.array(colour, np.float64) * at[..., None]
    img = img * light + np.random.default_rng(7).normal(0.0, noise, (H, W, 3))
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def _reads(monkeypatch, box=BOX) -> None:
    """The segmenter, answering with what was drawn. It is only ever shown the crop."""
    maps = {"hair": HAIR_AT, "face-skin": FACE_AT, "clothes": BODY_AT}
    maps["background"] = 1.0 - sum(maps.values())
    x0, y0, x1, y1 = strayhair.head_crop(box, W, H)

    def probabilities(rgb):
        assert rgb.dtype == np.float32
        out = np.zeros((*rgb.shape[:2], len(segment.CLASSES)), np.float32)
        for name, m in maps.items():
            out[..., segment.CLASSES.index(name)] = cv2.resize(m[y0:y1, x0:x1], rgb.shape[1::-1], interpolation=cv2.INTER_AREA)
        return out
    monkeypatch.setattr(segment, "probabilities", probabilities)


def _clear(img: np.ndarray, found, amount: float = 1.0) -> np.ndarray:
    out = srgb.to_float(img)
    strayhair.remove(out, found, amount, FACE * img.shape[1] / W, (img.shape[1], img.shape[0], 0, 0))
    return out


def _soft(img: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(srgb.to_float(img) if img.dtype != np.float32 else img, (0, 0), 1.0)


# Off the outline, over which the removal fades in, and clear of the clothes.
OFF = (cv2.distanceTransform((HAIR_AT + FACE_AT < 0.02).astype(np.uint8), cv2.DIST_L2, 5) > 0.05 * FACE) \
    & (np.arange(H)[:, None] < 500)
ON = (STRANDS > 0.4) & OFF


# ----- what goes, and what is there instead -------------------------------------

@pytest.mark.parametrize("kind, light", [("plain", 1.0), ("busy", 1.0), ("plain", 0.3)])
def test_the_hairs_go_and_the_wall_is_back(monkeypatch, kind, light) -> None:
    _reads(monkeypatch)
    img, bare = _photo(kind, light=light), _photo(kind, None, light=light)
    got = _clear(img, strayhair.find(img, BOX))
    before = np.abs(_soft(img) - _soft(bare)).max(axis=2)[ON].mean()
    after = np.abs(_soft(got) - _soft(bare)).max(axis=2)[ON].mean()
    assert before > 0.1 * light, "the drawing has no hairs to speak of"
    assert after < 0.12 * before, f"{after / before:.2f} of the hairs is still there"


RIGHT = (-1.45, -0.75)       # the side of the head the rail is on


def test_the_haze_between_crowded_hairs_goes_with_them(monkeypatch) -> None:
    """Where many stand together there are finer ones between, none of which is a line."""
    _reads(monkeypatch)
    for seed in (2, 3, 4):
        many, fine = _strands(seed, 30, RIGHT), 0.22 * _strands(seed + 10, 60, RIGHT)
        img, bare = _photo("plain", np.maximum(many, fine)), _soft(_photo("plain", None))
        got = _clear(img, strayhair.find(img, BOX))
        crowded = (cv2.GaussianBlur(many, (0, 0), 4) > 0.14) & OFF
        miss = [np.abs(_soft(a) - bare).max(axis=2) for a in (img, got)]
        between = crowded & (many < 0.01) & (fine > 0.1)
        assert between.sum() > 100
        assert miss[1][between].mean() < 0.15 * miss[0][between].mean(), "the haze between them is left"
        assert miss[1][crowded].mean() < 0.13 * miss[0][crowded].mean()


def test_a_rail_behind_crowded_hairs_keeps_its_shape(monkeypatch) -> None:
    """On a plain wall the pixels furthest from the hair's colour are the wall's. Here
    they are the bright side of the rail's edge, and made a blot on it."""
    _reads(monkeypatch)
    for seed in (3, 6):
        many = _strands(seed, 20, RIGHT)
        img, bare = _photo("busy", many), _soft(_photo("busy", None))
        got = _clear(img, strayhair.find(img, BOX))
        crowded = (cv2.GaussianBlur(many, (0, 0), 4) > 0.14) & OFF
        miss = [np.abs(_soft(a) - bare).max(axis=2)[crowded].mean() for a in (img, got)]
        assert miss[1] < 0.2 * miss[0], (seed, miss)


def test_a_background_that_cannot_be_seen_is_not_called_plain() -> None:
    """Hairs over a denim jacket, with none of it clear of them near by, were filled
    with its brightest thread."""
    wall, striped = np.full((200, 400, 3), 0.6, np.float32), np.full((200, 400, 3), 0.6, np.float32)
    striped[:, ::12] = striped[:, 1::12] = striped[:, 2::12] = 0.2
    left = np.zeros((200, 400), bool)
    left[:, :60] = True
    calm = strayhair._calm(wall, left, 100.0)
    assert calm[:, :60].min() > 0.99 and calm[:, 80:90].min() > 0.99, "a plain wall just past what is seen of it"
    assert calm[:, 200:].max() < 0.01, "nothing to go by"
    assert strayhair._calm(striped, left, 100.0)[:, :90].max() < 0.01
    assert strayhair._calm(wall, ~left & False, 100.0).max() == 0.0


def test_hairs_lit_from_behind_go_too(monkeypatch) -> None:
    _reads(monkeypatch)
    # The hair's own edge is lit as well, which is what says a bright line may be one.
    rim = cv2.GaussianBlur(HAIR_AT, (0, 0), 1) * (cv2.erode(HAIR_AT, np.ones((9, 9))) < 0.5)
    lit = lambda a: np.clip(a + rim[..., None] * np.array([150, 130, 100]), 0, 255).astype(np.uint8)
    img, bare = (lit(_photo("dark", s, hair=(170, 150, 120))) for s in (STRANDS, None))
    got = _clear(img, strayhair.find(img, BOX))
    miss = [np.abs(_soft(a) - _soft(bare)).max(axis=2)[ON].mean() for a in (img, got)]
    assert miss[1] < 0.15 * miss[0], miss


def test_everything_else_keeps_its_pixels(monkeypatch) -> None:
    _reads(monkeypatch)
    img = _photo("busy")
    got = _clear(img, strayhair.find(img, BOX))
    moved = np.abs(got - srgb.to_float(img)).max(axis=2) > 0
    head = HAIR_AT + FACE_AT + BODY_AT > 0.5
    assert not moved[head].any(), "the head itself changed"
    lamp = np.hypot(*(np.mgrid[:H, :W] - np.array(LAMP[0][::-1])[:, None, None])) < LAMP[1] + 4
    crowd = cv2.dilate((STRANDS > 0.02).astype(np.uint8), np.ones((25, 25))) > 0
    assert (lamp & ~crowd).sum() > 1500 and not moved[lamp & ~crowd].any(), "the lamp's rim was taken for a hair"
    assert not moved[~crowd].any(), "something moved where no hair is"


def test_a_photo_without_any_has_none(monkeypatch) -> None:
    _reads(monkeypatch)
    for kind in ("plain", "busy"):
        found = strayhair.find(_photo(kind, None), BOX)
        assert found is None or found["alpha"].max() == 0, kind


def test_what_hangs_from_the_hair_stays(monkeypatch) -> None:
    """A lock is hair to the segmenter, however thin it looks beside the head."""
    _reads(monkeypatch)
    lock = np.zeros((H, W), np.uint8)
    cv2.line(lock, (575, 300), (640, 250), 255, 5, cv2.LINE_AA)
    a = (lock / 255.0)[..., None]
    img = np.rint(_photo("plain") * (1 - a) + np.array(HAIR) * a).astype(np.uint8)
    monkeypatch.setitem(globals(), "HAIR_AT", np.maximum(HAIR_AT, lock / 255.0).astype(np.float32))
    _reads(monkeypatch)
    got = _clear(img, strayhair.find(img, BOX))
    core = cv2.erode(lock, np.ones((3, 3))) > 200
    assert np.abs(got - srgb.to_float(img)).max(axis=2)[core].max() < 0.02


def _with_line(img: np.ndarray, points, colour) -> tuple[np.ndarray, np.ndarray]:
    """`img` with a line as thin as a hair drawn over it, and where that is."""
    big = np.zeros((H * 4, W * 4), np.uint8)
    cv2.polylines(big, [np.array(points, np.int32) * 4], False, 255, 4, cv2.LINE_AA)
    line = cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA) / 255.0
    a = 0.85 * line[..., None]
    return np.rint(img * (1 - a) + np.array(colour) * a).astype(np.uint8), line > 0.4


@pytest.mark.parametrize("points, colour, what", [
    ([(585, 250), (650, 205)], (252, 250, 246), "brighter than this hair is anywhere"),
    ([(655, 170), (690, 130)], HAIR, "far from the hair, and from any that starts there"),
])
def test_a_thin_line_that_is_no_hair_stays(monkeypatch, points, colour, what) -> None:
    _reads(monkeypatch)
    img, line = _with_line(_photo("plain", None), points, colour)
    assert strayhair.find(img, BOX) is None, what
    # As dark as the hair and starting at it, the same line is one.
    img, line = _with_line(_photo("plain", None), [(585, 250), (650, 205)], HAIR)
    assert (np.abs(_clear(img, strayhair.find(img, BOX)) - srgb.to_float(img)).max(axis=2) > 0.1)[line].any()


def test_a_hair_over_the_clothes_is_left(monkeypatch) -> None:
    _reads(monkeypatch)
    img, line = _with_line(_photo("plain"), [(588, 380), (625, 470), (640, 600)], HAIR)
    moved = np.abs(_clear(img, strayhair.find(img, BOX)) - srgb.to_float(img)).max(axis=2) > 0
    assert (moved & line)[400:500].any(), "the part of it over the wall was not taken"
    assert not moved[BODY_AT > 0.5].any()


def test_the_removal_fades_in_from_the_outline(monkeypatch) -> None:
    """Hairs that ended at a line round the head would look cut with scissors."""
    _reads(monkeypatch)
    img, bare = _photo(noise=0.0), _photo("plain", None, noise=0.0)
    got = _clear(img, strayhair.find(img, BOX))
    out = cv2.distanceTransform((HAIR_AT < 0.5).astype(np.uint8), cv2.DIST_L2, 5) / FACE
    left = [np.abs(a - srgb.to_float(bare)).max(axis=2) for a in (got, srgb.to_float(img))]
    share = [left[0][at].mean() / left[1][at].mean() for at in
             ((STRANDS > 0.4) & (out > lo) & (out < hi) for lo, hi in ((0.004, 0.014), (0.02, 0.03), (0.05, 0.1)))]
    assert share[0] > 0.85 and share[0] > share[1] + 0.2 > share[2] + 0.4, share


def test_the_segmenter_is_shown_a_dark_head_brightened(monkeypatch) -> None:
    _reads(monkeypatch)
    answer, shown = segment.probabilities, []
    monkeypatch.setattr(segment, "probabilities", lambda rgb: shown.append(rgb) or answer(rgb))
    face = []
    for light in (0.2, 1.0):
        img = _photo(light=light)
        strayhair.find(img, BOX)
        x0, y0, _, _ = strayhair.head_crop(BOX, W, H)
        at = np.s_[330 - y0:410 - y0, 410 - x0:490 - x0]
        face.append(float(np.median(shown[-1][at].max(axis=2))))
    assert 0.4 < face[0] < 0.5, "a face two stops under is to be shown at mid-grey"
    assert abs(face[1] - SKIN[0] / 255) < 0.01, "a bright one is shown as it is"


def test_the_grain_goes_on_over_the_place(monkeypatch) -> None:
    _reads(monkeypatch)
    img = _photo("plain", noise=6.0)
    found = strayhair.find(img, BOX)
    got = _clear(img, found)
    grain = got - cv2.GaussianBlur(got, (0, 0), 2.0)
    crop = np.zeros((H, W), bool)
    x0, y0, x1, y1 = strayhair.head_crop(BOX, W, H)
    crop[y0:y1, x0:x1] = cv2.resize(found["alpha"], (x1 - x0, y1 - y0)) > 240
    placed, beside = grain[crop].std(), grain[OFF & ~crop].std()
    assert 0.8 < placed / beside < 1.25, (placed, beside)


# ----- every size and window agrees ---------------------------------------------

def test_a_window_is_a_piece_of_the_whole(monkeypatch) -> None:
    _reads(monkeypatch)
    img = _photo("busy")
    found = strayhair.find(img, BOX)
    whole = _clear(img, found)
    pad = int(np.ceil(strayhair.padding(found, FACE)))
    assert pad < 0.6 * FACE
    for x0, y0, w, h in ((300, 80, 160, 120), (520, 150, 130, 140), (610, 300, 90, 60)):
        a, b = max(0, x0 - pad), max(0, y0 - pad)
        part = srgb.to_float(img[b:y0 + h + pad, a:x0 + w + pad])
        strayhair.remove(part, found, 1.0, FACE, (W, H, a, b))
        inner = part[y0 - b:y0 - b + h, x0 - a:x0 - a + w]
        assert np.allclose(inner, whole[y0:y0 + h, x0:x0 + w], atol=1e-5)


@pytest.mark.parametrize("k", [0.25, 0.5, 2.0])
def test_another_size_shows_the_same(monkeypatch, k) -> None:
    _reads(monkeypatch)
    img = _photo("plain", noise=1.0)
    found = strayhair.find(img, BOX)
    size = (int(W * k), int(H * k))
    way = cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC
    there = _clear(cv2.resize(img, size, interpolation=way), found)
    here = cv2.resize(_clear(img, found), size, interpolation=way)
    at = cv2.resize(ON.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.3
    assert np.abs(_soft(there) - _soft(here.astype(np.float32))).max(axis=2)[at].mean() < 0.012


@pytest.mark.parametrize("k", [0.1, 0.125, 0.25])
def test_nothing_of_them_is_left_in_a_thumbnail(monkeypatch, k) -> None:
    """A pixel of one holds several of the photo's, some of them hair."""
    _reads(monkeypatch)
    img = _photo("plain", noise=0.0)
    found = strayhair.find(img, BOX)
    size = (int(W * k), int(H * k))
    small = lambda a: cv2.resize(a, size, interpolation=cv2.INTER_AREA)
    got, bare = _clear(small(img), found), srgb.to_float(small(_photo("plain", None, noise=0.0)))
    at = small(ON.astype(np.float32)) > 0.1
    before = np.abs(srgb.to_float(small(img)) - bare).max(axis=2)[at].mean()
    assert np.abs(got - bare).max(axis=2)[at].mean() < 0.06 * before


def test_the_slider_is_how_much_of_it_goes(monkeypatch) -> None:
    _reads(monkeypatch)
    img = _photo()
    found = strayhair.find(img, BOX)
    was, half, all_ = srgb.to_float(img), _clear(img, found, 0.5), _clear(img, found)
    assert np.allclose(half, (was + all_) / 2, atol=1e-6)
    assert np.array_equal(_clear(img, found, 0.0), was)


# ----- the frame it is taken from -----------------------------------------------

def test_a_background_past_white_stays_past_white(monkeypatch) -> None:
    """A RAW's sky may be brighter than its preview can say, and Highlights shows it."""
    _reads(monkeypatch)
    img = _photo("plain")
    codes = (srgb.to_float(img) * 1.6 * srgb.WHITE).astype(np.uint16)
    found = strayhair.find(np.minimum(img.astype(np.float32) * 1.6, 255).astype(np.uint8), BOX, codes)
    out = srgb.to_float(codes)
    strayhair.remove(out, found, 1.0, FACE, (W, H, 0, 0))
    bare = srgb.to_float(_photo("plain", None)) * 1.6
    where = ON & (bare.min(axis=2) > 1.05)
    assert where.sum() > 50
    assert np.abs(_soft(out) - _soft(bare.astype(np.float32))).max(axis=2)[where].mean() < 0.04
    assert srgb.to_float(found["fill"]).max() > 1.1, "the background came from the frame that stops at white"


def test_a_face_too_small_or_without_hair_has_none(monkeypatch) -> None:
    _reads(monkeypatch)
    img = _photo()
    small = cv2.resize(img, (W // 5, H // 5), interpolation=cv2.INTER_AREA)
    assert FACE / 5 < strayhair.MIN_FACE
    assert strayhair.find(small, BOX) is None
    monkeypatch.setitem(globals(), "HAIR_AT", np.zeros_like(HAIR_AT))
    _reads(monkeypatch)
    assert strayhair.find(img, BOX) is None


# ----- the portrait panel -------------------------------------------------------

def _face(found) -> dict:
    return {"box": BOX, "crop": [0.3, 0.2, 0.4, 0.6], "stray": found}


def test_the_panel_takes_it_out_of_the_faces_that_ask(monkeypatch) -> None:
    _reads(monkeypatch)
    img = _photo()
    found = strayhair.find(img, BOX)
    was = srgb.to_float(img)
    got = portrait.apply_portrait(was, {"stray_hair": 100}, [_face(found)])
    assert np.array_equal(got, _clear(img, found))
    assert np.array_equal(was, srgb.to_float(img)), "the caller's array was written to"
    own = {"stray_hair": 100, "faces": [{"at": [BOX[0] + BOX[2] / 2, BOX[1] + BOX[3] / 2], "stray_hair": 0}]}
    assert portrait.apply_portrait(was, own, [{k: v for k, v in _face(found).items() if k != "stray"}]) is was


def test_a_kept_render_is_not_given_for_other_hairs(monkeypatch) -> None:
    """The editor keeps the retouched frame while a tone slider moves."""
    _reads(monkeypatch)
    base, edit = _photo(), {"pv": 4, "portrait": {"stray_hair": 100}}
    face = _face(strayhair.find(base, BOX))
    draw = lambda faces, **more: editing.render(base, {**edit, **more}, faces=faces, cache_key="stray-hair-test")
    without, with_ = draw([_face(None)]), draw([face])
    assert np.array_equal(without, base) and not np.array_equal(with_, base)
    calls = []
    monkeypatch.setattr(strayhair, "remove", lambda *a: calls.append(a))
    draw([face], exposure=0.3)
    assert not calls, "the same face in a new list had its hairs taken out again"


def test_a_window_is_given_room_for_it(monkeypatch) -> None:
    _reads(monkeypatch)
    found = strayhair.find(_photo(), BOX)
    assert portrait.padding({"stray_hair": 40}, [_face(found)], W) >= strayhair.padding(found, FACE)
    assert portrait.padding({"stray_hair": 40}, [_face(None)], W) < 5


def test_only_a_face_that_asks_has_it_looked_for() -> None:
    a, b = _face(None), {**_face(None), "box": [0.05, 0.1, 0.1, 0.2]}
    params = portrait.normalize({"stray_hair": 30, "faces": [{"at": [0.1, 0.2], "smooth": 20}]})
    assert [portrait.finds(params, f, W, H) for f in (a, b)] == [("stray",), ()]
    assert portrait.finds(portrait.normalize({"smooth": 30}), a, W, H) == ()
    assert portrait.normalize({"stray_hair": 0}) is None


# ----- what the server keeps ----------------------------------------------------

def _route(app, path: str, method: str):
    return next(r.endpoint for r in app.routes if getattr(r, "path", None) == path and method in r.methods)


@pytest.fixture
def opened(tmp_path, monkeypatch):
    """A project of the one photo, and what the finder was shown each time."""
    photos, proj = tmp_path / "shoot", tmp_path / "proj"
    photos.mkdir()
    Image.fromarray(_photo("busy")).save(photos / "a.png")
    (proj / ".cache").mkdir(parents=True)
    run_scoring(photos, "", proj / "picks.json", with_faces=False, progress_cb=lambda *a: None,
                project_dir=proj, subject_classes=[], detect_faces=False)
    assert len(db.load(proj / "picks.json")["photos"]) == 1
    _reads(monkeypatch)
    alpha = np.zeros((8, 8), np.float32)
    monkeypatch.setattr(server.portrait_mod, "analyze", lambda frame: [
        {"box": BOX, "crop": [0.3, 0.2, 0.4, 0.6], "skin": alpha, "neck": alpha, "ramps": {}, "landmarks": np.zeros((106, 2)).tolist()}])
    seen: list[np.ndarray] = []
    find = strayhair.find
    monkeypatch.setattr(strayhair, "find", lambda rgb, *a: seen.append(rgb) or find(rgb, *a))
    app = server.create_app()
    _route(app, "/api/project/open", "POST")(server.OpenProjectPayload(project_dir=str(proj)))
    deadline = time.monotonic() + 30
    while not _route(app, "/api/state", "GET")()["opening"]["ready"]:
        assert time.monotonic() < deadline
        time.sleep(0.02)
    return app, seen


def _faces(app, edit):
    return app.state.ctx.portrait_faces("a.png", edit)


def _heal(x: float, y: float, radius: float) -> dict:
    return {"kind": "heal", "points": [[x, y]], "radius": radius}


def test_the_hairs_are_found_once(opened) -> None:
    app, seen = opened
    assert _faces(app, {"pv": 4, "portrait": {"smooth": 40}})[0].get("stray") is None and not seen
    one = _faces(app, {"pv": 4, "portrait": {"stray_hair": 40}})
    two = _faces(app, {"pv": 4, "exposure": 1.0, "portrait": {"stray_hair": 90, "smooth": 10}})
    assert len(seen) == 1 and one[0]["stray"]["alpha"].max() > 200
    assert one[0] is two[0], "the render's cache is told of a new face when it is the same"


def test_a_repair_by_the_head_has_them_looked_for_again(opened) -> None:
    app, seen = opened
    edit = {"pv": 4, "portrait": {"stray_hair": 100}}
    first = _faces(app, edit)[0]
    far = {**edit, "healing": {"ops": [_heal(0.97, 0.5, 0.01)]}}
    assert _faces(app, far)[0] is first and len(seen) == 1
    near = {**edit, "healing": {"ops": [_heal(LAMP[0][0] / W, LAMP[0][1] / H, 0.05)]}}
    again = _faces(app, near)[0]
    assert len(seen) == 2 and again is not first
    (cx, cy), r = LAMP
    at = np.s_[cy - 5:cy + 5, cx - 5:cx + 5]
    assert seen[0][at].mean() > 245 > seen[1][at].mean() + 10, "they were looked for on the photo unrepaired"


def test_the_picture_the_page_gets_is_without_them(opened) -> None:
    app, _ = opened
    ctx = app.state.ctx
    edit = {"pv": 4, "portrait": {"stray_hair": 100}}
    base = ctx.get_render_base("a.png", edit)
    out = server.editing.render(base, edit, optics=False, **server._render_inputs(ctx, "a.png", edit))
    bare = _soft(_photo("busy", None))
    assert np.abs(_soft(out) - bare).max(axis=2)[ON].mean() < 0.15 * np.abs(_soft(base) - bare).max(axis=2)[ON].mean()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
