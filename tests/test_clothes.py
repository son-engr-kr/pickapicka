"""Clothes wrinkles: finding the creases and taking them out (clothes.py), the Portrait
slider that does it, and what the server keeps for it.

    uv run pytest tests/test_clothes.py

The garment is drawn, so what it looks like ironed is known, and the segmenter is stood
in for by the drawing itself: none of this needs the model.
"""
from __future__ import annotations

import time

import cv2
import numpy as np
import pytest
from PIL import Image

from pickapicka import clothes, db, editing, portrait, segment, server, srgb
from pickapicka.scorer import run_scoring

W, H = 700, 900
FACE = 140.0
BOX = [280 / W, 90 / H, FACE / W, 180 / H]           # the face's
SKIN, WALL = (206, 160, 136), (150, 152, 156)
CLOTH = (74, 92, 120)
PRINT, BADGE, CHECK = (228, 226, 220), (150, 146, 134), (122, 66, 62)
_Y, _X = np.mgrid[:H, :W].astype(np.float32)


def _soft_edge(m: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(m, (0, 0), 0.8).astype(np.float32) / 255.0


def _drawn(draw) -> np.ndarray:
    m = np.zeros((H, W), np.uint8)
    draw(m)
    return _soft_edge(m)


FACE_AT = _drawn(lambda m: cv2.ellipse(m, (350, 180), (68, 92), 0, 0, 360, 255, -1, cv2.LINE_AA))
WORN_AT = _drawn(lambda m: cv2.fillPoly(m, [np.array([[262, 290], [438, 290], [570, 350], [600, H], [100, H], [130, 350]])], 255, cv2.LINE_AA))
LETTERS_AT = _drawn(lambda m: [cv2.putText(m, t, (x, 520), cv2.FONT_HERSHEY_DUPLEX, 2.2, 255, 7, cv2.LINE_AA) for t, x in (("AB", 215), ("CD", 370))])
BADGE_AT = _drawn(lambda m: cv2.rectangle(m, (410, 380), (480, 440), 255, -1))
IN = cv2.erode((WORN_AT > 0.99).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0     # clear of the outline
PLAIN = IN & (cv2.dilate((LETTERS_AT + BADGE_AT > 0.01).astype(np.uint8), np.ones((19, 19), np.uint8)) == 0)

# The body under the cloth, which has to stay, and the creases in it, which have to go:
# both are light, so both are in the logarithm.
SHAPE = 0.45 * np.cos((_X - 300) / 330 * np.pi / 2 * 1.3) - 0.25


def _creases(seed: int = 5, n: int = 48, deep: float = 0.2) -> np.ndarray:
    """Lines of light and shade across the cloth, between the weave and the body in width."""
    rng, out = np.random.default_rng(seed), np.zeros((H, W), np.float32)
    for _ in range(n):
        m = np.zeros((H, W), np.uint8)
        p, t, length = rng.uniform((140, 330), (560, 880)), rng.uniform(0, np.pi), rng.uniform(50, 150)
        d = 0.5 * length * np.array([np.cos(t), np.sin(t)])
        cv2.line(m, *(tuple(int(v) for v in e) for e in (p - d, p + d)), 255, 2)
        line = cv2.GaussianBlur(m.astype(np.float32), (0, 0), float(rng.uniform(2.5, 5.0)))
        out += line / line.max() * rng.choice([-1.0, 1.0]) * rng.uniform(0.6, 1.4) * deep
    return out


CREASES = _creases()
WEAVE = cv2.GaussianBlur(np.random.default_rng(1).normal(0.0, 1.0, (H, W)).astype(np.float32), (0, 0), 0.6) * 0.05


def _photo(creases: np.ndarray | None = CREASES, cloth=CLOTH, light: float = 1.0, check: bool = False,
           letters: bool = True, badge: bool = False) -> np.ndarray:
    """The person as float RGB, white at 1: `light` is how the whole of it is exposed."""
    worn = np.broadcast_to(np.array(cloth, np.float32), (H, W, 3)).copy()
    if check:
        # Another colour of the same brightness: only the hue says it is a pattern.
        dull = np.array(CHECK, np.float32)
        dull *= (np.array(cloth) @ [0.2126, 0.7152, 0.0722]) / (dull @ np.array([0.2126, 0.7152, 0.0722]))
        a = cv2.GaussianBlur((((_X // 24).astype(int) % 2) * 1.0).astype(np.float32), (0, 0), 1.2)[..., None]
        worn = worn * (1 - a) + dull * 1.25 * a
    for at, colour in ((LETTERS_AT, PRINT), (BADGE_AT, BADGE)):
        if letters if colour is PRINT else badge:
            worn = worn * (1 - at[..., None]) + np.array(colour, np.float32) * at[..., None]
    worn *= np.exp(SHAPE + WEAVE + (0.0 if creases is None else creases))[..., None]
    img = np.broadcast_to(np.array(WALL, np.float32), (H, W, 3)) * (1 - WORN_AT[..., None]) + worn * WORN_AT[..., None]
    img = img * (1 - FACE_AT[..., None]) + np.array(SKIN, np.float32) * FACE_AT[..., None]
    return img / 255.0 * light


def _u8(img: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)


def _reads(monkeypatch, box=BOX, worn: np.ndarray = WORN_AT) -> list[np.ndarray]:
    """The segmenter, answering with what was drawn; what it was shown, in turn."""
    shown: list[np.ndarray] = []
    x0, y0, x1, y1 = clothes.body_crop(box, W, H)

    def probabilities(rgb):
        shown.append(rgb)
        out = np.zeros((*rgb.shape[:2], len(segment.CLASSES)), np.float32)
        for name, m in (("clothes", worn), ("face-skin", FACE_AT)):
            out[..., segment.CLASSES.index(name)] = cv2.resize(m[y0:y1, x0:x1], rgb.shape[1::-1], interpolation=cv2.INTER_AREA)
        out[..., 0] = 1.0 - out.sum(axis=2)
        return out
    monkeypatch.setattr(segment, "probabilities", probabilities)
    return shown


def _ironed(img: np.ndarray, found, amount: float = 1.0) -> np.ndarray:
    out = (srgb.to_float(img) if img.dtype != np.float32 else img).copy()
    clothes.remove(out, found, amount, (img.shape[1], img.shape[0], 0, 0))
    return out


def _log(img: np.ndarray) -> np.ndarray:
    a = srgb.to_float(img) if img.dtype != np.float32 else img
    return np.log(a @ np.array([0.2126, 0.7152, 0.0722], np.float32) + 1e-3)


def _band(a: np.ndarray, fine: float, wide: float) -> np.ndarray:
    return cv2.GaussianBlur(a, (0, 0), fine) - cv2.GaussianBlur(a, (0, 0), wide)


# ----- what goes and what stays -------------------------------------------------

@pytest.mark.parametrize("light", [1.0, 0.35])
def test_the_creases_go(monkeypatch, light) -> None:
    _reads(monkeypatch)
    img, flat = _u8(_photo(light=light)), _u8(_photo(None, light=light))
    got = _ironed(img, clothes.find(img, BOX))
    wrong = lambda a: _band(_log(a) - _log(flat), 1.5, 20.0)[PLAIN].std()
    assert wrong(img) > 0.05, "the drawing has no creases to speak of"
    assert wrong(got) < 0.45 * wrong(img), f"{wrong(got) / wrong(img):.2f} of the creases is still there"


def test_the_shape_of_the_body_stays(monkeypatch) -> None:
    _reads(monkeypatch)
    img = _u8(_photo())
    got = _ironed(img, clothes.find(img, BOX))
    rows = np.s_[560:860, 180:520]
    before, after = (cv2.GaussianBlur(_log(a), (0, 0), 25)[rows].mean(axis=0) for a in (img, got))
    assert np.ptp(before) > 0.2
    assert np.ptp(after) > 0.85 * np.ptp(before), "the cloth was ironed flat"


def test_the_weave_stays(monkeypatch) -> None:
    _reads(monkeypatch)
    img = _u8(_photo())
    got = _ironed(img, clothes.find(img, BOX))
    fine = lambda a: (a - cv2.GaussianBlur(a, (0, 0), 1.0))[PLAIN]
    drawn = fine(WEAVE)
    share = lambda a: float((fine(_log(a)) * drawn).mean() / (drawn ** 2).mean())    # of the weave drawn, in the picture
    assert share(img) > 0.9
    assert 0.98 < share(got) / share(img) < 1.02


def test_only_the_light_changes(monkeypatch) -> None:
    """No colour moves, and nothing beside the clothes does."""
    _reads(monkeypatch)
    img = _u8(_photo())
    was, got = srgb.to_float(img), _ironed(img, clothes.find(img, BOX))
    ratio = got[IN] / was[IN]
    assert np.abs(ratio - ratio[:, :1]).max() < 1e-4
    assert np.array_equal(got[WORN_AT < 0.01], was[WORN_AT < 0.01])


def test_a_print_stands_out_as_it_did(monkeypatch) -> None:
    """Letters lie on the creases: what goes from the cloth round them goes from them."""
    _reads(monkeypatch)
    across = sum(d * np.exp(-((_Y - y) ** 2) / (2 * 4.0 ** 2)) for d, y in ((-0.25, 478), (0.2, 498), (-0.25, 514)))
    img, flat = _u8(_photo(across)), _u8(_photo(None))
    found = clothes.find(img, BOX)
    got = _ironed(img, found)
    letters, there = LETTERS_AT > 0.95, cv2.dilate(LETTERS_AT, np.ones((21, 21))) > 0.5
    drawn = _band(_log(flat) - _log(_u8(_photo(None, letters=False))), 1.0, 12.0)[there]
    over = lambda a: float((_band(_log(a), 1.0, 12.0)[there] * drawn).mean() / (drawn ** 2).mean())   # of the print, in the picture
    assert over(img) > 0.9
    assert 0.97 < over(got) / over(img) < 1.03, over(got) / over(img)
    # And no patch of the old light is left standing round them.
    seam = _band(_log(got) - _log(flat), 1.5, 20.0)
    was = _band(_log(img) - _log(flat), 1.5, 20.0)
    assert was[letters].std() > 0.05
    assert seam[letters].std() < 0.6 * was[letters].std()


def test_a_badge_keeps_its_tone(monkeypatch) -> None:
    """A light piece closed off by its edges is judged by itself, not levelled towards
    the cloth round it."""
    _reads(monkeypatch)
    img = _u8(_photo(None, cloth=(58, 56, 50), letters=False, badge=True))
    got = _ironed(img, clothes.find(img, BOX))
    inside = cv2.erode((BADGE_AT > 0.99).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    moved = _log(got)[inside] - _log(img)[inside]
    assert abs(float(moved.mean())) < 0.03 and float(np.ptp(cv2.GaussianBlur(moved, (0, 0), 1.0))) < 0.12


def test_a_check_in_another_colour_stays(monkeypatch) -> None:
    _reads(monkeypatch)
    img = _u8(_photo(None, check=True, letters=False))
    got = _ironed(img, clothes.find(img, BOX))
    rows = np.s_[560:860, 180:520]
    stripes = lambda a: _band(_log(a), 2.0, 16.0)[rows].std()
    assert stripes(img) > 0.04
    assert stripes(got) > 0.8 * stripes(img)


def test_flat_cloth_is_left_alone(monkeypatch) -> None:
    _reads(monkeypatch)
    img = _u8(_photo(None, letters=False))
    moved = _log(_ironed(img, clothes.find(img, BOX))) - _log(img)
    assert np.abs(moved[PLAIN]).mean() < 0.012


def test_a_shirt_blown_in_the_plain_frame_is_read_from_the_whole_one(monkeypatch) -> None:
    """A RAW's white shirt in the sun has its creases past white, where Highlights finds
    them, and the plain frame shows one white."""
    _reads(monkeypatch)
    bright = _photo(cloth=(150, 152, 156), light=2.2, letters=False)
    codes = np.clip(bright * srgb.WHITE, 0, srgb.CODE_MAX).astype(np.uint16)
    img, flat = _u8(np.minimum(bright, 1.0)), _photo(None, cloth=(150, 152, 156), light=2.2, letters=False)
    blown = PLAIN & (img.min(axis=2) >= 254) & (bright.max(axis=2) < 3.8)
    assert blown.sum() > 5000
    was = srgb.to_float(codes)
    wrong = lambda a: _band(_log(a.astype(np.float32)) - _log(flat), 1.5, 20.0)[blown].std()
    seen, unseen = (_ironed(was, clothes.find(img, BOX, whole=w)) for w in (codes, None))
    assert wrong(seen) < 0.55 * wrong(was) and wrong(unseen) > 0.8 * wrong(was)
    assert seen.max() > 1.2


# ----- whose clothes ------------------------------------------------------------

def test_the_segmenter_is_shown_the_shadows_lifted(monkeypatch) -> None:
    """A black shirt under a face in the sun: as shot, the model took it for the wall."""
    shown = _reads(monkeypatch)
    img = _u8(_photo(cloth=(9, 9, 10)))
    clothes.find(img, BOX)
    assert len(shown) == 1, "one look is enough"
    x0, y0, _, _ = clothes.body_crop(BOX, W, H)
    at = np.s_[600 - y0:800 - y0, 250 - x0:450 - x0]
    assert np.median(shown[0][at]) > 2.0 * np.median(srgb.to_float(img)[600:800, 250:450])
    face = np.median(shown[0][150 - y0:210 - y0, 320 - x0:380 - x0].max(axis=2))
    assert face > 0.45, "a face well exposed was darkened"


def test_clothes_that_hang_from_no_face_are_left(monkeypatch) -> None:
    """A coat on a chair beside, joined to nothing under this face."""
    beside = _drawn(lambda m: cv2.rectangle(m, (640, 500), (699, 880), 255, -1))
    _reads(monkeypatch, worn=np.maximum(WORN_AT, beside))
    img = _photo()
    img = img * (1 - beside[..., None]) + np.array(CLOTH, np.float32) / 255 * np.exp(CREASES)[..., None] * beside[..., None]
    found = clothes.find(_u8(img), BOX)
    got = _ironed(_u8(img), found)
    assert np.array_equal(got[beside > 0.5], srgb.to_float(_u8(img))[beside > 0.5])
    assert not np.array_equal(got[IN], srgb.to_float(_u8(img))[IN])


def test_two_people_share_what_they_wear(monkeypatch) -> None:
    """Side by side their clothes are one piece: each part goes with the nearer face, once."""
    a, b = [150 / W, 90 / H, FACE / W, 180 / H], [410 / W, 90 / H, FACE / W, 180 / H]
    img = _u8(_photo())
    parts = []
    for one, other in ((a, b), (b, a)):
        _reads(monkeypatch, box=one)
        shade = np.ones((H, W, 3), np.float32)
        clothes.remove(shade, clothes.find(img, one, [other]), 1.0, (W, H, 0, 0))
        parts.append(np.log(shade[..., 0]))
    _reads(monkeypatch, box=a)
    alone = np.ones((H, W, 3), np.float32)
    clothes.remove(alone, clothes.find(img, a), 1.0, (W, H, 0, 0))
    alone = np.log(alone[..., 0])
    left, right = np.s_[400:860, 150:290], np.s_[400:860, 410:550]
    assert np.abs(parts[0][right]).max() < 1e-3 and np.abs(parts[1][left]).max() < 1e-3
    assert np.abs(alone[left]).mean() > 0.02
    both = parts[0] + parts[1]
    for where in (np.s_[400:860, 150:550], np.s_[400:860, 340:360]):       # all of it, and where they meet
        assert np.abs(both - alone)[where].mean() < 0.15 * np.abs(alone[where]).mean()


def test_a_face_too_small_or_without_clothes_has_none(monkeypatch) -> None:
    _reads(monkeypatch)
    img = _u8(_photo())
    small = cv2.resize(img, (W // 8, H // 8), interpolation=cv2.INTER_AREA)
    assert FACE / 8 < clothes.MIN_FACE
    assert clothes.find(small, BOX) is None
    _reads(monkeypatch, worn=np.zeros_like(WORN_AT))
    assert clothes.find(img, BOX) is None


# ----- every size and window agrees ---------------------------------------------

def test_a_window_is_a_piece_of_the_whole(monkeypatch) -> None:
    """With nothing more of the photo than it shows."""
    _reads(monkeypatch)
    img = _u8(_photo())
    found = clothes.find(img, BOX)
    whole = _ironed(img, found)
    for x0, y0, w, h in ((200, 400, 160, 120), (0, 600, 300, 300), (520, 820, 180, 80), (10, 10, 40, 40)):
        part = srgb.to_float(img[y0:y0 + h, x0:x0 + w])
        clothes.remove(part, found, 1.0, (W, H, x0, y0))
        assert np.allclose(part, whole[y0:y0 + h, x0:x0 + w], atol=1e-5)
    # A window at 1:1 of a photo twice the preview's size starts between its pixels.
    big = srgb.to_float(cv2.resize(img, (2 * W, 2 * H), interpolation=cv2.INTER_CUBIC))
    all_, part = big.copy(), big[701:901, 555:795].copy()
    clothes.remove(all_, found, 1.0, (2 * W, 2 * H, 0, 0))
    clothes.remove(part, found, 1.0, (2 * W, 2 * H, 555, 701))
    assert np.allclose(part, all_[701:901, 555:795], atol=1e-5)


@pytest.mark.parametrize("k", [0.12, 0.25, 0.5, 2.0])
def test_another_size_shows_the_same(monkeypatch, k) -> None:
    _reads(monkeypatch)
    img = _u8(_photo())
    found = clothes.find(img, BOX)
    size = (int(W * k), int(H * k))
    way = cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC
    there = _ironed(cv2.resize(img, size, interpolation=way), found)
    here = cv2.resize(_ironed(img, found), size, interpolation=way).astype(np.float32)
    was = srgb.to_float(cv2.resize(img, size, interpolation=way))
    at = cv2.resize(IN.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.9
    assert np.abs(_log(there) - _log(here))[at].mean() < 0.2 * np.abs(_log(was) - _log(here))[at].mean()


def test_the_slider_is_how_much_of_it_goes(monkeypatch) -> None:
    _reads(monkeypatch)
    img = _u8(_photo())
    found = clothes.find(img, BOX)
    was, half, all_ = (_log(_ironed(img, found, a)) for a in (0.0, 0.5, 1.0))
    assert np.array_equal(_ironed(img, found, 0.0), srgb.to_float(img))
    assert np.abs((half - was) - (all_ - was) / 2)[IN].max() < 2e-3


# ----- the portrait panel -------------------------------------------------------

def _face(found, box=BOX) -> dict:
    return {"box": box, "crop": [0.3, 0.1, 0.4, 0.3], "creases": found}


def test_the_panel_takes_them_out_for_the_faces_that_ask(monkeypatch) -> None:
    _reads(monkeypatch)
    img = _u8(_photo())
    found = clothes.find(img, BOX)
    was = srgb.to_float(img)
    got = portrait.apply_portrait(was, {"clothes": 100}, [_face(found)])
    assert np.array_equal(got, _ironed(img, found))
    assert np.array_equal(was, srgb.to_float(img)), "the caller's array was written to"
    assert portrait.apply_portrait(was, {"clothes": 100}, [_face(None)]) is was
    own = {"clothes": 100, "faces": [{"at": [BOX[0] + BOX[2] / 2, BOX[1] + BOX[3] / 2], "clothes": 0}]}
    assert portrait.apply_portrait(was, own, [{k: v for k, v in _face(found).items() if k != "creases"}]) is was


def test_only_a_face_that_asks_has_them_looked_for() -> None:
    a, b = _face(None), _face(None, [0.05, 0.1, 0.1, 0.1])
    params = portrait.normalize({"clothes": 30, "faces": [{"at": [0.1, 0.15], "stray_hair": 20}]})
    assert [portrait.finds(params, f, W, H) for f in (a, b)] == [("creases",), ("stray",)]
    assert portrait.finds(portrait.normalize({"stray_hair": 5, "clothes": 5}), a, W, H) == ("stray", "creases")
    assert portrait.normalize({"clothes": 0}) is None
    assert portrait.normalize({"clothes": 140})["clothes"] == 100


def test_a_window_needs_no_room_for_it(monkeypatch) -> None:
    _reads(monkeypatch)
    found = clothes.find(_u8(_photo()), BOX)
    assert portrait.padding({"clothes": 100}, [_face(found)], H) < 5


def test_the_render_takes_them_out_before_the_colour(monkeypatch) -> None:
    _reads(monkeypatch)
    base = _u8(_photo())
    faces = [_face(clothes.find(base, BOX))]
    draw = lambda **more: editing.render(base, {"pv": 4, **more}, faces=faces)
    assert np.array_equal(draw(portrait={"clothes": 100}), srgb.from_float(_ironed(base, faces[0]["creases"]), np.uint8))
    ironed = _band(_log(draw(portrait={"clothes": 100}, contrast=40)), 1.5, 20.0)[PLAIN].std()
    assert ironed < 0.8 * _band(_log(draw(contrast=40)), 1.5, 20.0)[PLAIN].std()


# ----- what the server keeps ----------------------------------------------------

def _route(app, path: str, method: str):
    return next(r.endpoint for r in app.routes if getattr(r, "path", None) == path and method in r.methods)


OTHER = [0.02, 0.1, 0.1, 0.12]


@pytest.fixture
def opened(tmp_path, monkeypatch):
    """A project of the one photo with a second, small face in it, and what the finder
    was given each time."""
    photos, proj = tmp_path / "shoot", tmp_path / "proj"
    photos.mkdir()
    Image.fromarray(_u8(_photo())).save(photos / "a.png")
    (proj / ".cache").mkdir(parents=True)
    run_scoring(photos, "", proj / "picks.json", with_faces=False, progress_cb=lambda *a: None,
                project_dir=proj, subject_classes=[], detect_faces=False)
    assert len(db.load(proj / "picks.json")["photos"]) == 1
    _reads(monkeypatch)
    alpha = np.zeros((8, 8), np.float32)
    monkeypatch.setattr(server.portrait_mod, "analyze", lambda frame: [
        {"box": b, "crop": [0.3, 0.1, 0.4, 0.3], "skin": alpha, "neck": alpha, "ramps": {}, "landmarks": np.zeros((106, 2)).tolist()}
        for b in (BOX, OTHER)])
    asked: list[tuple] = []
    find = clothes.find
    monkeypatch.setattr(clothes, "find", lambda *a: asked.append(a) or (find(*a) if a[1] == BOX else None))
    app = server.create_app()
    _route(app, "/api/project/open", "POST")(server.OpenProjectPayload(project_dir=str(proj)))
    deadline = time.monotonic() + 30
    while not _route(app, "/api/state", "GET")()["opening"]["ready"]:
        assert time.monotonic() < deadline
        time.sleep(0.02)
    return app, asked


def _faces(app, edit):
    return app.state.ctx.portrait_faces("a.png", edit)


def test_the_creases_are_found_once_for_each(opened) -> None:
    app, asked = opened
    assert "creases" not in _faces(app, {"pv": 4, "portrait": {"smooth": 40}})[0] and not asked
    one = _faces(app, {"pv": 4, "portrait": {"clothes": 40}})
    two = _faces(app, {"pv": 4, "exposure": 1.0, "portrait": {"clothes": 90, "smooth": 10}})
    assert [(a[1], a[2]) for a in asked] == [(BOX, [OTHER]), (OTHER, [BOX])]
    assert one[0]["creases"] is not None and one[1]["creases"] is None
    assert all(a is b for a, b in zip(one, two)), "the render's cache is told of a new face when it is the same"


def test_a_repair_on_the_clothes_has_them_looked_for_again(opened) -> None:
    app, asked = opened
    own = {"faces": [{"at": [0.07, 0.16], "smooth": 5}]}       # only the first asks
    edit = {"pv": 4, "portrait": {"clothes": 100, **own}}
    heal = lambda x, y: {"healing": {"ops": [{"kind": "heal", "points": [[x, y]], "radius": 0.03}]}}
    first = _faces(app, edit)[0]
    assert _faces(app, {**edit, **heal(0.5, 0.01)})[0] is first and len(asked) == 1
    letter = (232 / W, 508 / H)
    assert _faces(app, {**edit, **heal(*letter)})[0] is not first
    at = np.s_[int(letter[1] * H) - 3:int(letter[1] * H) + 3, int(letter[0] * W) - 3:int(letter[0] * W) + 3]
    assert len(asked) == 2 and not np.array_equal(asked[0][0][at], asked[1][0][at]), "looked for on the photo unrepaired"


def test_the_picture_the_page_gets_is_ironed(opened) -> None:
    app, _ = opened
    ctx = app.state.ctx
    edit = {"pv": 4, "portrait": {"clothes": 100}}
    base = ctx.get_render_base("a.png", edit)
    out = server.editing.render(base, edit, optics=False, **server._render_inputs(ctx, "a.png", edit))
    flat = _u8(_photo(None))
    wrong = lambda a: _band(_log(a) - _log(flat), 1.5, 20.0)[PLAIN].std()
    assert wrong(out) < 0.5 * wrong(base)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
