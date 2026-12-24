"""What each editing guide sets when it is started, measured from the photo.

A guide in the editor is a method, step by step. Pressing Start sets every slider the
method uses for the photo that is open, as one change, and the steps then go through
them for the person to change. This module works out those settings. `fairskin` is one of
the guides and has a module of its own; it was the first, and the rest follow it.

What they have in common
------------------------
- Nothing is a fixed recipe: each aim is something measured on the rendered photo (how
  bright the face is, how far the shadows have turned teal), and the slider is whatever
  gets there on this photo.
- What is already in the edit stays, unless it is a slider the guide is about. A layer
  the guide needs is taken if there is one like it, and added if not.
- A guide about colour leaves the brightness alone, and one about light the colour.
- Where a photo has nothing for a guide to work on (`NotHere`) it says so, and sets
  nothing.

Where the numbers come from
---------------------------
The hue angles and the order of the steps are those of the lectures the guides are made
from (named where the guides are, in app.js). The amounts come from photos finished by
hand, portraits and scenes: the skin of their faces was at CIELAB L* 52 as they were
edited, or 58 as RAW files are rendered since 0.20, and the middle of the frame at L* 40; the usual hand-set Dehaze was -17, Glow 8, Skin tone 42
(all medians). The rest was set by eye on real photos of many kinds. All of them are a
place to start from.
"""
from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from . import editing, fairskin, grading, looks, presets

Edit = dict[str, Any]

EDGE = 640                 # long edge of the copy of the photo that is measured
_LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
_BURNT, _BURN_MORE = 250, 0.02     # a level that is burnt out, and how much more of the frame may be
_ENOUGH = 0.004            # of the frame: less of anything than this is not worth measuring
_MOST = 0.6                # how much of a pixel has to be the thing measured
_FEWEST = 60               # pixels of skin that can be measured

SKIN_TONE = 42             # Portrait > Skin tone, when a guide's colours could reach a face
DEHAZE, GLOW = -17, 8


class NotHere(Exception):
    """The photo has nothing for this guide to work on. The message says what is missing."""


@dataclass(frozen=True)
class Subject:
    layer: Edit            # a layer that selects it, as `editing.normalize_mask` leaves one
    around: Edit           # and one that selects everything else
    person: bool


@dataclass(frozen=True)
class Photo:
    """A photo as a guide sees it, all of it small and of one shape."""
    render: Callable[[Edit], np.ndarray]          # under an edit, 8-bit RGB
    skin: np.ndarray | None                       # how much of each pixel is a face's skin, 0..1
    covers: Callable[[Edit], np.ndarray]          # how much of each pixel a layer selects, 0..1
    subject: Callable[[], Subject | None]         # what the photo is of
    blemishes: Callable[[], list[Edit]]           # spot heals for the faces
    daylight: bool                                # shot at the settings of a scene in daylight


@dataclass(frozen=True)
class Set:
    edit: Edit                                    # with the sliders set, normalized
    notes: list[str] = field(default_factory=list)    # what the person should know: see NOTES


# What a guide may have to say about what it set, by name. The page has the words.
NOTES = ("coloured", "backlit", "dark")


_DAYLIGHT = 12.0           # EV at ISO 100: open shade and heavy overcast. Lit interiors are 5 to 9


def daylight(meta: dict[str, Any]) -> bool:
    """Whether a photo's aperture, shutter speed and ISO are those of a scene in daylight, by
    its exposure value: log2(N^2 / t) - log2(ISO / 100). Not known to be when one is missing."""
    n, t, iso = meta["fnumber"], meta["exposure_s"], meta["iso"]
    return bool(n and t and iso) and float(np.log2(n * n / t) - np.log2(iso / 100.0)) >= _DAYLIGHT


# ----- measuring ----------------------------------------------------------

def _lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def _middle(rgb: np.ndarray, where: np.ndarray) -> np.ndarray:
    """L*, a*, b*: the median over the pixels in `where`."""
    return np.median(_lab(rgb[where][None])[0], axis=0)


def _face(photo: Photo) -> np.ndarray | None:
    """The pixels that are a face's skin, or None with too few of them to measure."""
    if photo.skin is None:
        return None
    on = photo.skin > _MOST
    return on if int(on.sum()) >= _FEWEST else None


def _hold_light(reference: Edit, e: Edit, photo: Photo) -> Edit:
    """`presets.keep_light` for a guide that is about colour, on the faces where there are
    any: with a large wall of one colour behind somebody, the frame's own middle is the wall."""
    face = _face(photo)
    return presets.keep_light(reference, e, photo.render if face is None
                              else lambda trial: photo.render(trial)[face][None])


def _burnt(rgb: np.ndarray) -> float:
    return float((rgb.max(axis=2) >= _BURNT).mean())


def _first(ok: Callable[[float], bool], low: float, high: float, step: float) -> float:
    """The value nearest `low` on the way to `high` that is `ok`, or `high` when none is.
    Everything past the first one that is has to be too."""
    a, b = 0, round(abs(high - low) / step)
    way = step if high >= low else -step
    while a < b:
        mid = (a + b) // 2
        a, b = (a, mid) if ok(low + way * mid) else (mid + 1, b)
    return round(low + way * a, 2)


def _brighten(e: Edit, photo: Photo, on: np.ndarray, light: float, most: float) -> float:
    """Raises the whole photo's Exposure until the pixels in `on` are at L* `light`, by `most`
    stops at most, and less where more of the frame would burn out. What L* they are left at."""
    own = float(e["exposure"])
    room = _burnt(photo.render(e)) + _BURN_MORE

    def there(stops: float) -> bool:
        out = photo.render({**e, "exposure": stops})
        return float(_middle(out, on)[0]) >= light or _burnt(out) > room

    stops = _first(there, own, own + most, 0.05)
    if _burnt(photo.render({**e, "exposure": stops})) > room:        # that was the first step too far
        stops = max(own, round(stops - 0.05, 2))
    e["exposure"] = stops
    return float(_middle(photo.render(e), on)[0])


# ----- layers -------------------------------------------------------------

def _same(a: Edit, b: Edit) -> bool:
    """Whether two layers select the same thing: one automatic group, or one object. What a
    drawn shape or a range of brightness is for is not in it: see `_shape`."""
    if (a["type"], a["invert"], a["parts"]) != (b["type"], b["invert"], b["parts"]):
        return False
    key = {"auto": "group", "object": "box"}.get(a["type"])
    return key is not None and a[key] == b[key]


def _room(e: Edit) -> None:
    """Raises where the edit can hold no more layers."""
    if len(e["masks"]) >= editing.MASK_MAX:
        raise NotHere(f"no room for another layer ({editing.MASK_MAX} layers)")


def _layer(e: Edit, like: Edit) -> Edit:
    """The adjustments of the edit's layer that selects what `like` does, to be changed in
    place: the one there is, switched on, or `like` itself added to it."""
    m = next((m for m in e["masks"] if _same(m, like)), None)
    if m is None:
        _room(e)
        m = copy.deepcopy(like)
        e["masks"].append(m)
    m.update(enabled=True, amount=100)
    return m["adj"]


def _mask(kind: str, **shape: Any) -> Edit:
    m = editing.normalize_mask({"type": kind, **shape})
    assert m is not None
    return m


def auto_layer(group: str) -> Edit:
    return _mask("auto", group=group, feather=0)


def object_layer(box: list[float], around: bool) -> Edit:
    return _mask("object", box=box, clicks=[], invert=around, feather=0)


# ----- what a photo is of -------------------------------------------------

# What the detector knows that a photo may be of, and be told apart from the rest.
SUBJECTS = ("person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
            "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe")
SURE = 0.5                 # the least score: the subjects of the photos tried had 0.66 and more
_LEAST = 0.04              # of the frame: a smaller box is something in the background


def subject_of(objects: list[dict[str, Any]], w: int, h: int) -> Subject | None:
    """The largest thing in a w by h photo, as the detector found it, with one in the middle
    counting for up to twice one at the edge. People are selected together, as the automatic
    Subject layer has them; anything else by its box."""
    def weight(o: dict[str, Any]) -> float:
        x, y, bw, bh = o["bbox_xywh"]
        off = max(abs((x + bw / 2) / w - 0.5), abs((y + bh / 2) / h - 0.5)) * 2
        return bw * bh / (w * h) * (1.0 - off / 2)

    large = [o for o in objects if o["bbox_xywh"][2] * o["bbox_xywh"][3] >= _LEAST * w * h]
    if not large:
        return None
    it = max(large, key=weight)
    if it["cls"] == "person":
        return Subject(auto_layer("subject"), auto_layer("background"), True)
    x, y, bw, bh = it["bbox_xywh"]
    box = [round(v, 4) for v in (x / w, y / h, (x + bw) / w, (y + bh) / h)]
    return Subject(object_layer(box, False), object_layer(box, True), False)


# ----- the guides ---------------------------------------------------------

def fair_skin(e: Edit, photo: Photo) -> Set:
    if fairskin.layer_of(e) is None:
        _room(e)
    got = None if photo.skin is None else fairskin.fit(e, photo.skin, photo.render)
    if got is None:
        raise NotHere("no face large enough to measure in this photo")
    return Set(got.edit, ["coloured"] if got.coloured else [])


# A natural portrait. Its face is as bright as in the finished ones (between their L* 52 and
# 58, see above), not as fair as `fairskin` makes one.
_NATURAL, _FACE_UP = 55.0, 0.8
_BEHIND = 12.0             # L* the frame may be above the face before the light is behind them
_RETOUCH = {"smooth": 35, "wrinkles": 25, "neck": 30, "eyes": 15, "teeth": 15}


def natural_portrait(e: Edit, photo: Photo) -> Set:
    """Light on the face, blemishes out, and a light hand on the rest. The face's shape and
    the shading under the eyes are left: whether to change those is the person's own say."""
    on = _face(photo)
    if on is None:
        raise NotHere("no face large enough to measure in this photo")
    before = photo.render(e)
    face = float(_middle(before, on)[0])
    behind = float(np.percentile(_lab(before)[..., 0][~on], 75)) - face > _BEHIND
    if _brighten(e, photo, on, _NATURAL, 2.0) < _NATURAL - 1.0:
        # The frame has no more room, so the rest is the face's alone.
        adj = _layer(e, auto_layer("face"))
        adj["exposure"] = 0.0

        def lit(stops: float) -> bool:
            adj["exposure"] = stops
            return float(_middle(photo.render(e), on)[0]) >= _NATURAL

        adj["exposure"] = _first(lit, 0.0, _FACE_UP, 0.05)
    own = e["portrait"] or {}
    e["portrait"] = {**own, **{k: max(v, own.get(k, 0)) for k, v in _RETOUCH.items()}}
    if behind:
        e["glow"] = max(e["glow"], GLOW)
    found = photo.blemishes()
    if found:
        was = (e["healing"] or {}).get("ops", [])
        fresh = [op for op in found if not any(
            np.hypot(op["points"][0][0] - o["points"][0][0], op["points"][0][1] - o["points"][0][1])
            < max(op["radius"], o["radius"]) for o in was if o["kind"] == "spot")]
        e["healing"] = {**(e["healing"] or {}), "ops": was + fresh}
    return Set(e, ["backlit"] if behind else [])


# How far Colour grading turns the tones it is about, in CIELAB units. The shipped Cinematic
# look turns the shadows of the photos this was tried on by 7.6 and the highlights by 7.0
# (medians); the midtones, which tie the two together, get about half.
_TURN = {"shadows": 7.6, "highlights": 7.0, "midtones": 4.0}
_AT_MOST = {"shadows": 60, "highlights": 45, "midtones": 25}


def _tint(e: Edit, photo: Photo, zone: str, hue: float) -> None:
    """Sets a zone's hue, and its Strength by how far the photo's own tones turn."""
    wheels = copy.deepcopy(e["grading"] or grading.DEFAULT_GRADING)
    wheels.setdefault(zone, {"hue": 0, "sat": 0, "lum": 0})
    wheels[zone] = {"lum": 0, **wheels[zone], "hue": round(hue) % 360, "sat": 0}
    plain = photo.render({**e, "grading": wheels})
    y = (plain.astype(np.float32) / 255.0) @ _LUMA
    share = dict(zip(grading.ZONES, grading._zone_weights(y, wheels.get("blending", 50), wheels.get("balance", 0))))[zone]
    on = share > _MOST
    if on.mean() < _ENOUGH:           # hardly a tone of this kind: what there is gets half
        wheels[zone]["sat"] = _AT_MOST[zone] // 2
    else:
        was = _lab(plain[on][None])[0]

        def turned(sat: float) -> bool:
            wheels[zone]["sat"] = sat
            now = _lab(photo.render({**e, "grading": wheels})[on][None])[0]
            return float(np.median(np.hypot(*(now - was)[:, 1:].T))) >= _TURN[zone]

        wheels[zone]["sat"] = _first(turned, 0, _AT_MOST[zone], 1)
    e["grading"] = grading.normalize(wheels)


def _hues(rgb: np.ndarray, where: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Each pixel's hue on the wheel in degrees, and how much colour it has (0..1)."""
    px = (rgb if where is None else rgb[where][None]).astype(np.float32) / 255.0
    hue = cv2.cvtColor(px, cv2.COLOR_RGB2HSV)[..., 0]
    return hue, px.max(axis=2) - px.min(axis=2)


def _own_hue(rgb: np.ndarray, low: float, high: float) -> float | None:
    """The hue that the photo's colours between two hues gather at, or None with few of them."""
    hue, colour = _hues(rgb)
    on = (hue >= low) & (hue <= high) & (colour > 0.10)
    if on.mean() < 0.02:
        return None
    return float(np.average(hue[on], weights=colour[on]))


def _keep_faces(e: Edit, photo: Photo) -> None:
    if _face(photo) is not None:
        own = e["portrait"] or {}
        e["portrait"] = {**own, "skin_tone": max(SKIN_TONE, own.get("skin_tone", 0))}


_ORANGE, _TEAL = 30.0, 190.0
_TEALS = (185.0, 200.0)


def teal_orange(e: Edit, photo: Photo) -> Set:
    """Orange in the highlights and teal in the shadows, the teal leaning to the blues or
    greens the photo has."""
    before = photo.render(e)
    own = _own_hue(before, 140.0, 250.0)
    _tint(e, photo, "highlights", _ORANGE)
    _tint(e, photo, "shadows", _TEAL if own is None else float(np.clip(own, *_TEALS)))
    _keep_faces(e, photo)
    return Set(e)


_WARM = (15.0, 50.0)       # hues the first colour is taken from; else it is orange
_GREEN = 0.25              # of the frame: a scene full of green


def opposite_colours(e: Edit, photo: Photo) -> Set:
    """A warm hue the photo has, in the highlights; its opposite in the shadows; and a third
    between them where people or a lot of green would show the seam."""
    before = photo.render(e)
    y = (before.astype(np.float32) / 255.0) @ _LUMA
    own = _own_hue(np.where((y > 0.5)[..., None], before, 0), *_WARM)
    first = _ORANGE if own is None else own
    _tint(e, photo, "highlights", first)
    _tint(e, photo, "shadows", first + 180.0)
    hue, colour = _hues(before)
    green = float(((hue > 60) & (hue < 170) & (colour > 0.08)).mean())
    people = photo.skin is not None and (photo.skin > _MOST).mean() > _ENOUGH
    if people:
        _tint(e, photo, "midtones", first + 15.0)          # next to the highlights: kind to skin
    elif green > _GREEN:
        _tint(e, photo, "midtones", first + 90.0)          # halfway: neutral among greens
    _keep_faces(e, photo)
    return Set(e)


_FADE, _PAPER = 0.045, 0.965       # where black and white end up: the fades of hand-made film edits
_FILM_GREEN = 0.02
_PORTRAIT_FILM = next(lk for lk in looks.LOOKS if lk["id"] == "look-portra")["edit"]["hsl"]


def film_look(e: Edit, photo: Photo) -> Set:
    """The faded curve, green shadows, quieter greens and yellows, grain and halation. The
    curve bends where this photo's own shadows are, and the brightness stays. Halation is for
    a photo with lights in it, and the greens for one that has some."""
    reference = copy.deepcopy(e)
    before = photo.render(e)
    y = (before.astype(np.float32) / 255.0) @ _LUMA
    dark, mid = float(np.percentile(y, 15)), float(np.percentile(y, 50))
    dark, mid = float(np.clip(dark, 0.10, 0.30)), float(np.clip(mid, 0.38, 0.62))
    e["curve"] = [[0, _FADE], [dark, dark * 0.94], [mid, mid], [0.86, 0.86], [1, _PAPER]]
    e["curve_g"] = [[0, _FILM_GREEN], [dark, dark + _FILM_GREEN], [mid, mid], [1, 1]]
    hue, colour = _hues(before)
    if ((hue > 45) & (hue < 160) & (colour > 0.08)).mean() > 0.03:
        own = e["hsl"] or {}
        e["hsl"] = {**own, **{b: {**own.get(b, {}), **_PORTRAIT_FILM[b]} for b in ("yellow", "green")}}
    e["vibrance"], e["saturation"] = max(e["vibrance"], 15), min(e["saturation"], -10)
    e["texture"] = min(e["texture"], -10)
    lights = (before.min(axis=2) >= 235).mean() > 0.0005
    e["film"] = {**(e["film"] or {}), "enabled": True, "stock": "", "emulsion": "", "strength": 100,
                 "contrast": 0, "toe": 0, "shoulder": 30, "crosstalk": 25, "warmth": 0, "split": 0,
                 "grain": 35, "grain_size": 40, "grain_rough": 55, "halation": 30 if lights else 0,
                 "halation_radius": 35}
    _keep_faces(e, photo)
    return Set(_hold_light(reference, e, photo))


def _the_subject(photo: Photo) -> tuple[Subject, np.ndarray]:
    """What the photo is of, and its pixels."""
    found = photo.subject()
    on = None if found is None else photo.covers(found.layer) > _MOST
    if found is None or on is None or not _LEAST / 2 <= on.mean() <= 0.9:
        raise NotHere("no person, animal or vehicle to pick out in this photo")
    return found, on


_WARMER, _COOLER = 4.5, 6.5        # CIELAB b* the subject goes up by, and the rest down
_ORANGE_SKIN = 24.0                # b* a face is not made warmer than


def warm_subject(e: Edit, photo: Photo) -> Set:
    """The subject warmer and what is round it cooler, by an amount measured on each, a
    little haze, and a soft light on the subject."""
    subject, on = _the_subject(photo)
    warm, cool = _layer(e, subject.layer), _layer(e, subject.around)
    warm["temp"] = cool["temp"] = 0
    face = _face(photo)
    e["dehaze"] = min(e["dehaze"], DEHAZE)
    before = photo.render(e)
    seen = on if face is None or not subject.person else face
    b_on, b_off = float(_middle(before, seen)[2]), float(_middle(before, ~on)[2])
    # Skin that is orange already is left as warm as it is.
    room = _WARMER if seen is on else float(np.clip(_ORANGE_SKIN - b_on, 0.0, _WARMER))

    def set_to(adj: Edit, where: np.ndarray, ok: Callable[[float], bool], most: float) -> None:
        def there(v: float) -> bool:
            adj["temp"] = v
            return ok(float(_middle(photo.render(e), where)[2]))
        adj["temp"] = _first(there, 0, most, 1)

    if room > 0.5:
        set_to(warm, seen, lambda b: b >= b_on + room, 40)
    set_to(cool, ~on, lambda b: b <= b_off - _COOLER, -48)
    ys, xs = np.nonzero(seen)
    h, w = on.shape
    spot = _mask("radial", feather=80, cx=float(np.median(xs)) / w, cy=float(np.median(ys)) / h,
                 rx=float(np.clip((np.percentile(xs, 95) - np.percentile(xs, 5)) / w, 0.15, 0.6)),
                 ry=float(np.clip((np.percentile(ys, 95) - np.percentile(ys, 5)) / h, 0.15, 0.6)))
    old = next((m for m in e["masks"] if m["type"] == "radial" and not m["parts"] and not m["invert"]
                and not _from_side(m)), None)
    adj = _layer(e, spot) if old is None else old["adj"]
    adj.update(exposure=0.25, contrast=8)
    return Set(e)


_APART = 14.0              # L* the subject stands above the rest in finished photos
_DARKER = -0.6             # stops: past this a bright sky or a lamp turns a dull grey
_QUIET = -45               # Saturation of the rest. By hand it was -70 to -100: that is a look, this a start


def stand_out(e: Edit, photo: Photo) -> Set:
    """The subject lit, and everything round it darker, greyer and a little soft, with the
    ground in front of it darkest. What a face in a dim photo needs past the lift of its own
    layer goes on the whole photo: a room that was dark already does not need to be darker."""
    subject, on = _the_subject(photo)
    face = _face(photo) if subject.person else None
    seen = on if face is None else face          # what has to be light enough: dark clothes do not
    lit, rest = _layer(e, subject.layer), _layer(e, subject.around)
    lit["exposure"] = rest["exposure"] = 0.0
    if not subject.person:
        lit.update(contrast=20, clarity=12, vibrance=15)
    rest.update(saturation=_QUIET, blur=4)
    room = _burnt(photo.render(e)) + _BURN_MORE

    def up(stops: float) -> bool:
        lit["exposure"] = stops
        out = photo.render(e)
        return float(_middle(out, seen)[0]) >= _NATURAL or _burnt(out) > room

    lit["exposure"] = _first(up, 0.0, 0.7, 0.05)
    if face is not None:
        _brighten(e, photo, face, _NATURAL, 2.0)
    light = float(_middle(photo.render(e), seen)[0])

    def down(stops: float) -> bool:
        rest["exposure"] = stops
        return light - float(_middle(photo.render(e), ~on)[0]) >= _APART

    rest["exposure"] = _first(down, -0.2, _DARKER, 0.05)
    foot = float(np.percentile(np.nonzero(on)[0], 98)) / on.shape[0]
    if foot < 0.88:                    # ground in front of it
        ground = _mask("linear", feather=100, x1=0.5, y1=1.0, x2=0.5, y2=min(foot, 0.97))
        old = next((m for m in e["masks"] if m["type"] == "linear" and not m["parts"] and m["y1"] > m["y2"]), None)
        adj = _layer(e, ground) if old is None else old["adj"]
        adj.update(exposure=-0.8, contrast=20)
    return Set(e)


_SCENE = 42.0              # L* of the middle of a finished scene
_NIGHT = 18.0              # under this, and not shot in daylight, it is dark because it was, and stays so
_OPEN = 12.0               # L* the darkest tenth is opened to


def landscape(e: Edit, photo: Photo) -> Set:
    """The light first: exposure, then the brightest and darkest parts back, a curve that is
    steepest where most of the picture lies, and a little colour in its two ends."""
    before = photo.render(e)
    light = _lab(before)[..., 0]
    night = float(np.median(light)) < _NIGHT and not photo.daylight
    if not night:
        _brighten(e, photo, np.ones(light.shape, bool), _SCENE, 1.0)
    own = float(np.percentile(light, 97))

    def held(v: float) -> bool:
        return float(np.percentile(_lab(photo.render({**e, "highlights": v}))[..., 0], 97)) <= max(88.0, min(own, 93.0))

    e["highlights"] = _first(held, min(0, e["highlights"]), -70, 5)
    if not night:
        def opened(v: float) -> bool:
            return float(np.percentile(_lab(photo.render({**e, "shadows": v}))[..., 0], 10)) >= _OPEN
        e["shadows"] = _first(opened, max(0, e["shadows"]), 40, 5)
    reference = copy.deepcopy(e)
    y = (photo.render(e).astype(np.float32) / 255.0) @ _LUMA
    a, mid, b = (float(v) for v in np.percentile(y, [25, 50, 75]))
    mid = float(np.clip(mid, 0.10, 0.70))
    a, b = float(np.clip(a, mid * 0.35, mid * 0.8)), float(np.clip(b, mid + 0.12, 0.85))
    deep, high = min(0.025, a * 0.2), min(0.03, (b - mid) * 0.15)
    e["curve"] = [[0, 0], [a, a - deep], [mid, mid], [b, b + high], [1, 1]]
    e["curve_b"] = [[0, 0.02], [a, a + 0.012], [mid, mid], [1, 0.985]]
    e["vibrance"] = max(e["vibrance"], 18)
    return Set(_hold_light(reference, e, photo), ["dark"] if night else [])


# ----- techniques ---------------------------------------------------------

def _light(photo: Photo, e: Edit) -> np.ndarray:
    return _lab(photo.render(e))[..., 0]


def _shape(e: Edit, like: Edit, there: Callable[[Edit], bool]) -> Edit:
    """The adjustments of the first layer that is one shape of the kind `there` asks for, or of
    `like` added to the edit, which has to be one itself."""
    assert there(like), like
    old = next((m for m in e["masks"] if m["type"] == like["type"] and not m["parts"] and not m["invert"]
                and there(m)), None)
    if old is None:
        return _layer(e, like)
    old.update(enabled=True, amount=100)
    return old["adj"]


# As an orange filter on the lens has it: the hues of each colour, how far its CIELAB L* goes,
# and the bands of the mixer that take it there.
_FILTER = ((190.0, 260.0, -12.0, ("blue", "aqua"), -60), (60.0, 170.0, 5.0, ("green", "yellow"), 40),
           (-20.0, 45.0, 6.0, ("orange", "red"), 40))
_SPREAD, _HARDER = 72.0, 45        # L* from the darkest twentieth to the brightest, and Contrast at most


def black_white(e: Edit, photo: Photo) -> Set:
    """No colour, with what were different colours kept apart: blues go dark, greens and skin
    light, each by an amount measured on it. Then contrast up to the range of a full print."""
    before = photo.render(e)
    hue, colour = _hues(before)
    e["saturation"], e["vibrance"] = -100, 0
    for low, high, by, bands, most in _FILTER:
        on = ((hue - low) % 360 <= high - low) & (colour > 0.12)
        if on.mean() < 0.02:
            continue
        mixer = copy.deepcopy(e["hsl"] or {})
        was = float(np.median(_light(photo, {**e, "hsl": editing.normalize_hsl(
            {**mixer, **{b: {**mixer.get(b, {}), "lum": 0} for b in bands}})})[on]))

        def turned(v: float) -> bool:
            e["hsl"] = editing.normalize_hsl({**mixer, **{b: {**mixer.get(b, {}), "lum": round(v)} for b in bands}})
            return abs(float(np.median(_light(photo, e)[on])) - was) >= abs(by)

        turned(_first(turned, 0, most, 2))
    reference = copy.deepcopy(e)

    def spread(v: float) -> bool:
        dark, bright = np.percentile(_light(photo, {**e, "contrast": v}), [5, 95])
        return bool(bright - dark >= _SPREAD)

    e["contrast"] = _first(spread, max(0, e["contrast"]), _HARDER, 3)
    e["vignette"] = min(e["vignette"], -12)
    return Set(_hold_light(reference, e, photo))


_PART = 0.30               # of the frame: how much of it is the brights, and the darks
_DODGE, _BURN = 5.0, -4.0  # L* the two go up and down by


def _brights(m: Edit) -> bool:
    return bool(m["range_luma"]) and not m["range_color"] and m["range_luma"]["hi"] >= 100


def _darks(m: Edit) -> bool:
    return bool(m["range_luma"]) and not m["range_color"] and m["range_luma"]["lo"] <= 0


def dodge_burn(e: Edit, photo: Photo) -> Set:
    """Depth from light and shade: a layer on the bright third of the photo, lifted, and one on
    the dark third, lowered, each found by its brightness and fading into the rest. The middle,
    or the face, stays as bright as it was."""
    reference = copy.deepcopy(e)

    def band(lo: float, hi: float) -> Edit:
        return _mask("range", range_luma={"lo": lo, "hi": hi, "feather_lo": 25 if lo else 0, "feather_hi": 0 if lo else 25})

    def share(m: Edit) -> float:
        return float(photo.covers(m).mean())

    lo = _first(lambda v: share(band(v, 100)) >= _PART, 90, 20, 5)
    hi = _first(lambda v: share(band(0, v)) >= _PART, 5, 60, 5)
    for like, there, by, most in ((band(lo, 100), _brights, _DODGE, 0.8), (band(0, hi), _darks, _BURN, -0.8)):
        adj = _shape(e, like, there)
        adj["exposure"] = 0.0
        on = photo.covers(like) > _MOST
        if on.mean() < _ENOUGH:
            continue
        plain = photo.render(e)
        was, room = float(_middle(plain, on)[0]), _burnt(plain) + _BURN_MORE / 2

        def moved(stops: float) -> bool:
            adj["exposure"] = stops
            out = photo.render(e)
            return abs(float(_middle(out, on)[0]) - was) >= abs(by) or _burnt(out) > room

        adj["exposure"] = _first(moved, 0.0, most, 0.05)
    return Set(_hold_light(reference, e, photo))


_SUN = {"temp": 14.0, "exposure": 9.0}      # CIELAB b* and L* the lit side goes up by
_RIM = 0.12                # of the frame: a light this near its side, or past it, comes from there


def _from_side(m: Edit) -> bool:
    return not _RIM < m["cx"] < 1 - _RIM


def _far_side(m: Edit) -> bool:
    return abs(m["y1"] - m["y2"]) < 0.02


def side_light(e: Edit, photo: Photo) -> Set:
    """Low sun from the side of the photo that is the brighter one already, so that the shadows
    in it agree: warm, a little hazy, and with the other side falling off."""
    light = _light(photo, e)
    h, w = light.shape
    third, upper = w // 3, light[: h * 2 // 3]
    right = float(upper[:, -third:].mean()) > float(upper[:, :third].mean())
    rows = cv2.GaussianBlur((upper[:, -third:] if right else upper[:, :third]).mean(axis=1)[:, None], (1, 0), h / 12)
    side = 1.0 if right else 0.0
    sun = _mask("radial", feather=85, cx=side, cy=round(min(float(np.argmax(rows)) / h, 0.45), 3), rx=0.95,
                ry=round(0.95 * w / h, 3) if w < h else 1.0)
    adj = _shape(e, sun, _from_side)
    adj.update(temp=0, exposure=0.0, dehaze=-12)
    on = photo.covers(sun) > _MOST
    room = _burnt(photo.render(e)) + _BURN_MORE
    for key, axis, most, step in (("temp", 2, 75, 1), ("exposure", 0, 1.0, 0.05)):
        was = float(_middle(photo.render(e), on)[axis])

        def there(v: float) -> bool:
            adj[key] = v
            out = photo.render(e)
            return float(_middle(out, on)[axis]) >= was + _SUN[key] or (key == "exposure" and _burnt(out) > room)

        adj[key] = _first(there, 0, most, step)
    shade = _mask("linear", feather=100, x1=1.0 - side, y1=0.5, x2=0.5, y2=0.5)
    _shape(e, shade, _far_side).update(exposure=-0.5)
    e["glow"] = max(e["glow"], 10)
    return Set(e)


_DUSK, _DUSK_BLUE = 25.0, -10.0    # L* and b* of the middle of the frame at the end of the day
_DUSK_SKY, _DUSK_FACE = 62.0, 38.0


def dusk(e: Edit, photo: Photo) -> Set:
    """Day for night, as films shoot it: the light down, the brightest parts further, the whole
    of it blue, and a lamp's light on the faces."""
    e["exposure"], e["highlights"] = max(0.0, e["exposure"]), max(0, e["highlights"])    # so that twice is no darker
    everywhere = np.ones(_light(photo, e).shape, bool)
    own = float(_middle(photo.render({**e, "vignette": 0}), everywhere)[0])
    if own <= _DUSK + 5 and not photo.daylight:
        raise NotHere("this photo is dark already")
    aim = min(_DUSK, own * 0.7)        # hard sun leaves a photo's middle dark by day too

    def down(key: str, ok: Callable[[np.ndarray], bool], most: float, step: float) -> None:
        def there(v: float) -> bool:
            return ok(photo.render({**e, key: v}))
        e[key] = _first(there, e[key], most, step)

    down("exposure", lambda out: float(_middle(out, everywhere)[0]) <= aim, -3.0, 0.05)
    if e["highlights"] > -80:
        down("highlights", lambda out: float(np.percentile(_lab(out)[..., 0], 97)) <= _DUSK_SKY, -80, 5)
    if e["temp"] > -60:
        down("temp", lambda out: float(_middle(out, everywhere)[2]) <= _DUSK_BLUE, -60, 1)
    e["saturation"] = min(e["saturation"], -15)
    e["vignette"] = min(e["vignette"], -18)
    face = _face(photo)
    if face is not None:
        adj = _layer(e, auto_layer("face"))
        adj.update(exposure=0.0, temp=25)

        def lit(stops: float) -> bool:
            adj["exposure"] = stops
            return float(_middle(photo.render(e), face)[0]) >= _DUSK_FACE

        adj["exposure"] = _first(lit, 0.0, 1.5, 0.05)
    return Set(e)


GUIDES: dict[str, Callable[[Edit, Photo], Set]] = {
    "fair-skin": fair_skin,
    "natural-portrait": natural_portrait,
    "stand-out": stand_out,
    "warm-subject": warm_subject,
    "landscape-eye": landscape,
    "film-look": film_look,
    "teal-orange": teal_orange,
    "opposite-colours": opposite_colours,
    "black-white": black_white,
    "dodge-burn": dodge_burn,
    "side-light": side_light,
    "dusk": dusk,
}


def fit(guide: str, edit: Edit | None, photo: Photo) -> Set:
    """The edit with a guide's sliders set for a photo. The edit is taken to be at the
    current process version, and is not changed itself."""
    got = GUIDES[guide](copy.deepcopy(editing.normalize(edit)), photo)
    assert set(got.notes) <= set(NOTES), got.notes
    return Set(editing.normalize(got.edit), got.notes)
