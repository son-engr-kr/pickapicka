"""Body shape: width, shoulders, waist, arms, legs, leg length and head size, as one warp.

The face's own shape is the reshape module's, which also applies this one. Seven
sliders, -100 to 100 and neutral at 0, on the person under each face.

How a body moves
----------------
By its bones. The joints are RTMPose's (see `pose`), and every part moves as a piece:

  - the trunk is scaled across the line from the shoulders' middle to the hips', by an
    amount that differs along it: the waist most at the waist, the shoulders at the
    top, the width all the way;
  - an arm goes where its shoulder goes and is scaled across its bones, a leg the same
    from its hip. An arm that hangs beside a slimmer waist so stays as wide as it was, and
    the gap between the two grows. A hand on the hip goes with the hip;
  - the head is scaled about the neck, so that it stays on it.

Scaling a part evenly, and not only pulling its outline in, is what keeps a pattern on
a shirt believable: every stripe gets narrower by the same bit. Where parts meet, a
place goes with each by how near it is to its bones, limbs before the trunk they
cross. Across a part means along the picture's own axis nearest to that, so that a wall's
level lines stay level behind an arm held at a slant.

What is round the body
----------------------
Moves with the nearest part of it, less and less, down to nothing 1.7 face widths
away. Straight lines there bend a little. That is the price of a warp, and the
reason the strengths end where they do. Nothing is painted in. Between two people a
place belongs to whose bones are nearer, so that making one slimmer does not widen
the arm of the other.

Longer legs are another thing. Rows of the photo between the hips and the feet are
stretched, over its whole width, so that no line bends at all. The room comes from the
floor under the feet and the space over the head, at most a third of each, and the
legs get no longer than that allows: feet that were in the picture stay in it. Whoever
stands beside is stretched with them. Someone who sits has no rows to stretch.

What it is worked out on
------------------------
A grid of 20 points to a face's width, as fractions of the frame, so that a thumbnail, a
1:1 window and an export move alike. The strengths, at the end of each slider: a tenth
for the whole width, 15% at the waist, 16% for the arms, 13% for the legs, a tenth at the
shoulders, 9% for the head and for the length of the legs.
"""
from __future__ import annotations

import itertools
import math
import threading
from collections import OrderedDict
from typing import Any, NamedTuple, Sequence

import cv2
import numpy as np

from . import pose, segment

KEYS = ("body_width", "shoulders", "waist", "arms", "legs", "leg_length", "head_size")
RANGE = (-100, 100)

# Every length is in face widths, `u`: the box's width, or for a face turned aside, whose
# box is narrow, this much of its height.
_OF_HEIGHT = 0.77
_GRID = 20                 # points to `u`
MIN_FACE = 16              # px of the frame; a smaller face's body is not looked for
_MARGIN = 2.5              # of the crop round the joints
_NEIGHBOUR = 9.0           # a face further off than this has no body near this one's

_STRENGTH = {"body_width": 0.10, "shoulders": 0.10, "waist": 0.15, "arms": 0.16, "legs": 0.13,
             "leg_length": 0.09, "head_size": 0.09}
_LIMBS_SHARE = 0.8         # of the body's width that its arms and legs take
_TRUNK = 3.25              # from the shoulders to the hips, where the hips are out of the picture

# Along the trunk, from the shoulders (0) to the hips (1): (starts, is full, still is, ends).
_WIDTH_SPAN = (-0.35, -0.05, 1.2, 1.7)
_WAIST_SPAN = (0.15, 0.58, 0.66, 1.1)
_SHOULDER_SPAN = (-0.30, -0.04, 0.12, 0.62)
_HAND_SPAN = (1.0, 1.4)    # past the wrist or the ankle, of the bone's length: a hand keeps its width

# How far a part's hold on its surroundings goes, and how strong it is where two meet.
_HOLD = {"trunk": (0.3, 1.0), "arm": (0.32, 3.0), "leg": (0.5, 2.0), "head": (0.25, 3.0)}
_RESTS = (0.75, 1.3)       # an elbow or a wrist this near the trunk goes with it; past it, with its shoulder
_HEAD = (0.85, 0.10)       # the head's circle: of the face's height, and how far over its middle
_NECK = 0.6                # where the head is held: from the chin towards the shoulders
# How far from its bones a part can reach, clothes and all, and how much of that is part of
# it whatever the photo shows there.
_THICK, _CORE = {"trunk": 1.1, "arm": 0.6, "leg": 0.9, "head": 0.7}, 0.3
_BETWEEN = 0.5             # to either side of where two people touch: over this one's move passes to the other's
_REACH = 1.7               # how far the surroundings move
_RIM = (0.05, 0.25)        # from the outline: what moves with it as if it were the body
_OVER = (1.2, 0.5, 0.2)    # the reaches over which the surroundings take up the body's move, widest first
_SETTLE = 0.06             # a last smoothing, over the joins
_KEEPS = 0.45              # of its area, what any place keeps: past that the picture smears
_EASE = (0.1, 0.16, 0.25, 0.4, 0.6)     # what a place that would keep less is smoothed over, in turn
_TO_EDGE = 0.5             # of the way to the photo's edge, the furthest a place there reads from
_FADES = 0.6               # at the crop's own edges

_ROWS = 1024               # samples down the frame, of the rows' stretch
_UPRIGHT = (0.85, 1.5)     # of a thigh, how much of it goes down the picture, and how long it has to be
_FOOT = 0.6                # below the ankle
_HAIR = 0.6                # above the face
_GIVES = 0.33              # of the room under the feet and over the head
_ROW_SOFT = 0.25           # over which a row's stretch begins and ends

# The last warps worked out, of any body: one is asked for several times a render, and is
# some 400 KB, which would add up over the photos of an export if each body kept its own.
_MADE_MAX = 100
_made: "OrderedDict[tuple[int, tuple[float, ...]], Warp]" = OrderedDict()
_made_lock = threading.Lock()
_numbers = itertools.count()

_ARMS = ((pose.L_SHOULDER, pose.L_ELBOW, pose.L_WRIST), (pose.R_SHOULDER, pose.R_ELBOW, pose.R_WRIST))
_LEGS = ((pose.L_HIP, pose.L_KNEE, pose.L_ANKLE), (pose.R_HIP, pose.R_KNEE, pose.R_ANKLE))
_SHOULDERS, _HIPS = [pose.L_SHOULDER, pose.R_SHOULDER], [pose.L_HIP, pose.R_HIP]


class Warp(NamedTuple):
    """How far from each place its content comes: `dx`, `dy` over `crop`, as fractions of
    the frame's width and height, and `rows`, the same for whole rows down the frame."""
    crop: tuple[float, float, float, float]
    dx: np.ndarray
    dy: np.ndarray
    rows: np.ndarray | None


def _smoothstep(e0: float, e1: float, x: Any) -> Any:
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _span(t: Any, span: tuple[float, float, float, float]) -> Any:
    return _smoothstep(span[0], span[1], t) * (1.0 - _smoothstep(span[2], span[3], t))


def is_set(params: dict[str, Any] | None) -> bool:
    return any((params or {}).get(k) for k in KEYS)


# ----- finding ---------------------------------------------------------------

def _unit(box: Sequence[float], w: float, h: float) -> float:
    return max(box[2] * w, _OF_HEIGHT * box[3] * h)


def near(box: Sequence[float], other: Sequence[float], w: int, h: int) -> bool:
    """Whether `other`'s body can be close enough to `box`'s for `find` to need it."""
    return abs((box[0] + box[2] / 2 - other[0] - other[2] / 2) * w) < _NEIGHBOUR * max(_unit(box, w, h), _unit(other, w, h))


def find(rgb: np.ndarray, box: Sequence[float], points: np.ndarray | None,
         others: Sequence[tuple[Sequence[float], np.ndarray | None]] = ()) -> dict[str, Any] | None:
    """The body under the face `box` (fractions of the frame), with `points` its joints as
    `pose.read` gives them, and `others` the same two for the people near by. `rgb` is
    the WHOLE uint8 frame. None when there is no body to be seen.

    Returns {id, crop, person, joints, face, others, size}: `person` is how much of a person
    each place of `crop` is, 0 to 255, on the grid the warp is worked out on, and
    `joints` the points in fractions of the frame, with how sure each is.
    """
    assert rgb.dtype == np.uint8 and rgb.ndim == 3, "find wants the uint8 frame"
    H, W = rgb.shape[:2]
    u = _unit(box, W, H)
    if u < MIN_FACE or points is None or points[_SHOULDERS, 2].min() <= pose.SEEN:
        return None
    seen = points[points[:, 2] > pose.SEEN, :2]
    lo = np.minimum(seen.min(axis=0), [box[0] * W, box[1] * H]) - _MARGIN * u
    hi = np.maximum(seen.max(axis=0), [(box[0] + box[2]) * W, (box[1] + box[3]) * H]) + _MARGIN * u
    x0, y0 = (int(max(0.0, v)) for v in lo)
    x1, y1 = (int(min(float(n), math.ceil(v))) for v, n in zip(hi, (W, H)))
    size = (max(8, round((x1 - x0) / u * _GRID)), max(8, round((y1 - y0) / u * _GRID)))
    # What tells a person from what is behind works on 256 pixels, and wants no more here.
    small = cv2.resize(np.ascontiguousarray(rgb[y0:y1, x0:x1]), size, interpolation=cv2.INTER_AREA)
    kx, ky = size[0] / (x1 - x0), size[1] / (y1 - y0)
    face = (max(0, int((box[0] * W - x0) * kx)), max(0, int((box[1] * H - y0) * ky)),
            int(((box[0] + box[2]) * W - x0) * kx) + 1, int(((box[1] + box[3]) * H - y0) * ky) + 1)
    person = 1.0 - segment.probabilities(segment.lit(small, face, shadows=True))[..., segment.CLASSES.index("background")]
    in_frame = lambda p: None if p is None else p / [W, H, 1.0]
    return {"id": next(_numbers), "crop": (x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H),
            "person": np.clip(np.rint(person * 255.0), 0, 255).astype(np.uint8),
            "joints": in_frame(points), "face": tuple(box),
            "others": [(tuple(b), in_frame(p)) for b, p in others], "size": (W, H)}


# ----- a body on the grid ----------------------------------------------------

class _Body:
    """A person's joints and head in face widths of the body being moved, from the frame's
    corner."""

    def __init__(self, face: Sequence[float], joints: np.ndarray | None, w: float, h: float) -> None:
        self.middle = np.array([(face[0] + face[2] / 2) * w, (face[1] + face[3] / 2) * h])
        self.tall = face[3] * h
        self.unit = _unit(face, w, h)          # this person's own face width, in the other's
        self.at = np.zeros((17, 2)) if joints is None else joints[:, :2] * [w, h]
        self.sure = np.zeros(17, bool) if joints is None else joints[:, 2] > pose.SEEN
        self.stands = bool(self.sure[_SHOULDERS].all())      # there is a trunk to go by
        self.shoulders = self.at[_SHOULDERS]
        self.top = self.shoulders.mean(axis=0)
        self.hips = self.at[_HIPS]
        if self.stands and not self.sure[_HIPS].all():
            down = self.top - self.middle
            self.hips = self.top + _TRUNK * self.unit * down / max(1e-6, float(np.hypot(*down))) \
                + 0.6 * (self.shoulders - self.top)
        self.hull = cv2.convexHull(np.concatenate([self.shoulders, self.hips]).astype(np.float32))
        self.head = self.middle - [0.0, _HEAD[1] * self.tall]
        self.head_round = _HEAD[0] * self.tall

    def bones(self) -> list[tuple[str, int, int]]:
        """Each limb's bones that are to be seen, from the trunk outwards."""
        out = []
        for kind, sides in (("arm", _ARMS), ("leg", _LEGS)):
            for a, b, c in sides:
                if self.sure[a] and self.sure[b]:
                    out += [(kind, a, b)] + ([(kind, b, c)] if self.sure[c] else [])
        return out


def _to_bone(x: np.ndarray, y: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[Any, Any, Any, np.ndarray]:
    """For each place: its distance to the bone from `a` to `b`, how far along it is
    (0 to 1, and past either end) and how far across; and the step that takes a place one
    further across.

    That step goes along the picture's own axis nearest to straight across."""
    d = b - a
    length = max(1e-6, float(np.hypot(*d)))
    along, side = d / length, np.array([-d[1], d[0]]) / length
    t = ((x - a[0]) * along[0] + (y - a[1]) * along[1]) / length
    c = (x - a[0]) * side[0] + (y - a[1]) * side[1]
    past = (t - np.clip(t, 0.0, 1.0)) * length
    step = side ** 3
    return np.hypot(c, past), t, c, step / float(step @ side)


def _to_hull(x: np.ndarray, y: np.ndarray, hull: np.ndarray) -> np.ndarray:
    """Each place's distance to a trunk, 0 inside it."""
    pts = hull.reshape(-1, 2).astype(np.float64)
    if len(pts) < 3:
        return _to_bone(x, y, pts[0], pts[-1])[0]
    inside = np.ones(np.broadcast(x, y).shape, bool)
    far = np.full(inside.shape, np.inf, np.float32)
    turn = np.sign(cv2.contourArea(hull.astype(np.float32), oriented=True)) or 1.0
    for a, b in zip(pts, np.roll(pts, -1, axis=0)):
        d, _, c, _ = _to_bone(x, y, a, b)
        far = np.minimum(far, d)
        inside &= c * turn >= 0.0
    return np.where(inside, 0.0, far)


def _to_head(x: np.ndarray, y: np.ndarray, body: _Body) -> np.ndarray:
    """Each place's distance to a head's circle, less than 0 inside it."""
    return np.hypot(x - body.head[0], y - body.head[1]) - body.head_round


def _to_body(x: np.ndarray, y: np.ndarray, body: _Body) -> np.ndarray:
    """How far each place is from the nearest part of `body`: 0 at its bones, and 1 where that
    part can reach no further. Less than 0 in the head: whoever stands behind a face, the
    face is not theirs."""
    d = _to_head(x, y, body) / _THICK["head"]
    if body.stands:
        d = np.minimum(d, _to_hull(x, y, body.hull) / _THICK["trunk"])
    for kind, a, b in body.bones():
        d = np.minimum(d, _to_bone(x, y, body.at[a], body.at[b])[0] / _THICK[kind])
    return d / body.unit


def _outline(person: np.ndarray, mine: np.ndarray, theirs: np.ndarray) -> np.ndarray:
    """What of `person` is the body `mine` says how far everything is from (`_to_body`), and
    not the next one's: joined to its bones, or a patch of the wall that was taken for
    somebody would move as an arm does."""
    core = mine < _CORE
    body = (core | (person & (mine < 1.0))) & (mine <= theirs)
    _, piece = cv2.connectedComponents(body.astype(np.uint8), connectivity=4)
    return body & np.isin(piece, np.unique(piece[core & body]))


# ----- the warp --------------------------------------------------------------

def _eased(dx: np.ndarray, dy: np.ndarray, per: float) -> tuple[np.ndarray, np.ndarray]:
    """The move with its tightest places smoothed until each keeps `_KEEPS` of its area.

    A thinner arm beside a slimmer waist pulls the sliver of background between them
    apart, and with nothing between them the cloth itself. There the two give way to
    each other; everywhere else the move stays as it is."""
    for r in _EASE:
        keeps = (1.0 + np.gradient(dx, axis=1) * per) * (1.0 + np.gradient(dy, axis=0) * per) \
            - np.gradient(dx, axis=0) * np.gradient(dy, axis=1) * per * per
        tight = keeps < _KEEPS
        if not tight.any():
            break
        k = 2 * max(1, round(2.0 * r * per)) + 1
        near = cv2.dilate(tight.astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        near = cv2.GaussianBlur(near, (0, 0), r * per)
        dx, dy = (d + near * (cv2.GaussianBlur(d, (0, 0), r * per) - d) for d in (dx, dy))
    return dx, dy


def _inside(move: np.ndarray, at: np.ndarray, size: float) -> np.ndarray:
    """`move`, along an axis of the photo `size` long, kept from reading further than
    `_TO_EDGE` of the way to its end: what is stretched there is stretched evenly."""
    most = _TO_EDGE * np.maximum(np.where(move < 0.0, at, size - at), 1e-6)
    return move / (1.0 + (np.abs(move) / most) ** 4) ** 0.25


def _pull(scale: Any) -> Any:
    """How far off, per length from the line it is scaled about, a place's content is."""
    return 1.0 / (1.0 + scale) - 1.0


def warp(found: dict[str, Any], params: dict[str, Any]) -> Warp | None:
    """How the body moves for `params`' sliders. None when nothing does."""
    v = tuple(float(params.get(k) or 0.0) / 100.0 for k in KEYS)
    if not any(v):
        return None
    key = (found["id"], v)
    with _made_lock:
        if key in _made:
            _made.move_to_end(key)
            return _made[key]
    move = _warp(found, dict(zip(KEYS, v)))
    with _made_lock:
        _made[key] = move
        while len(_made) > _MADE_MAX:
            _made.popitem(last=False)
    return move


def _warp(found: dict[str, Any], v: dict[str, float]) -> Warp:
    W, H = found["size"]
    u = _unit(found["face"], W, H)
    s = {k: v[k] * _STRENGTH[k] for k in KEYS}
    w, h = W / u, H / u                      # the frame, in face widths; all of below is
    gh, gw = found["person"].shape
    cx, cy, cw, ch = found["crop"]
    x = ((cx + (np.arange(gw, dtype=np.float32) + 0.5) / gw * cw) * w)[None, :]
    y = ((cy + (np.arange(gh, dtype=np.float32) + 0.5) / gh * ch) * h)[:, None]
    per = gw / (cw * w)                      # the grid's points to one
    blur = lambda a, r: cv2.GaussianBlur(a.astype(np.float32), (0, 0), max(0.3, r * per))
    me = _Body(found["face"], found["joints"], w, h)

    def trunk(px: Any, py: Any) -> tuple[Any, Any]:
        _, t, c, step = _to_bone(px, py, me.top, me.hips.mean(axis=0))
        off = c * _pull(s["body_width"] * _span(t, _WIDTH_SPAN) + s["waist"] * _span(t, _WAIST_SPAN)
                        + s["shoulders"] * _span(t, _SHOULDER_SPAN))
        return off * step[0], off * step[1]

    # Each part's own move, and its hold on each place.
    parts: list[tuple[np.ndarray, Any, Any]] = []

    def add(kind: str, d: np.ndarray, mx: Any, my: Any) -> None:
        reach, hold = _HOLD[kind]
        parts.append((hold / (1.0 + (d / reach) ** 4), mx, my))
    add("trunk", _to_hull(x, y, me.hull), *trunk(x, y))
    # Where each joint goes.
    goes = {a: np.array(trunk(*me.at[a])) for a in (*_SHOULDERS, *_HIPS)}
    for a, *further in _ARMS:
        for b in further:
            off = -cv2.pointPolygonTest(me.hull, tuple(float(q) for q in me.at[b]), True) if me.sure[b] else np.inf
            goes[b] = goes[a] + (1.0 - _smoothstep(*_RESTS, off)) * (np.array(trunk(*me.at[b])) - goes[a])
    for a, b, c in _LEGS:
        goes[b] = goes[c] = goes[a]
    for kind, a, b in me.bones():
        d, t, c, step = _to_bone(x, y, me.at[a], me.at[b])
        thin = _pull(_LIMBS_SHARE * s["body_width"] + s[kind + "s"])
        if b in (pose.L_WRIST, pose.R_WRIST, pose.L_ANKLE, pose.R_ANKLE):
            thin = thin * (1.0 - _smoothstep(*_HAND_SPAN, t))
        along, c = np.clip(t, 0.0, 1.0), np.clip(c, -_THICK[kind], _THICK[kind])
        add(kind, d, *(goes[a][i] + along * (goes[b][i] - goes[a][i]) + c * thin * step[i] for i in (0, 1)))
    chin = me.middle + [0.0, me.tall / 2]
    neck = chin + _NECK * (me.top - chin)
    pull = _pull(s["head_size"])
    add("head", np.maximum(_to_head(x, y, me), 0.0), (x - neck[0]) * pull, (y - neck[1]) * pull)
    total = sum(p[0] for p in parts)
    dx, dy = (sum(p[0] * p[i] for p in parts) / total for i in (1, 2))

    # Round the body: what the body near by does, down to nothing.
    theirs, heads = (np.full((gh, gw), np.inf, np.float32) for _ in range(2))
    for face, joints in found["others"]:
        them = _Body(face, joints, w, h)
        theirs, heads = np.minimum(theirs, _to_body(x, y, them)), np.minimum(heads, _to_head(x, y, them))
    person, nearest = found["person"] > 127, _to_body(x, y, me)
    body = _outline(person, nearest, theirs)
    off = lambda mask: cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5) / per
    far = off(body)
    somebody = _outline(person, theirs, nearest) & ~body
    # Evenly over the gap to the next person, where the two moves pull it apart.
    mine = _smoothstep(0.0, _BETWEEN, heads)       # and nobody else's face moves at all
    if somebody.any():
        to_them = off(somebody)
        mine = mine * (0.5 + 0.5 * np.clip((to_them - far) / np.maximum(to_them + far, _BETWEEN), -1.0, 1.0))
    held = body.astype(np.float32)
    keeps = 1.0 - _smoothstep(*_RIM, far)
    ends = np.maximum(1.0 - (far / _REACH) ** 2, 0.0) ** 2
    shares = [blur(held, r) for r in _OVER]
    out = []
    for move in (dx, dy):
        spread = None
        for reach, share in zip(_OVER, shares):
            mean = blur(move * held, reach) / np.maximum(share, 1e-6)
            spread = mean if spread is None else spread + _smoothstep(0.02, 0.25, share) * (mean - spread)
        out.append(blur((keeps * move + (1.0 - keeps) * spread * ends) * mine, _SETTLE))
    dx, dy = _eased(*out, per)

    # Nothing comes in from outside the photo, though a body cut off at its edge can go out.
    dx, dy = _inside(dx, x, w), _inside(dy, y, h)
    for low, high, size, at in ((cx, cx + cw, w, x), (cy, cy + ch, h, y)):
        fades = (_smoothstep(0.0, _FADES, at - low * size) if low > 0.0 else 1.0) \
            * (_smoothstep(0.0, _FADES, high * size - at) if high < 1.0 - 1e-6 else 1.0)
        dx, dy = dx * fades, dy * fades
    return Warp(crop=found["crop"], dx=(dx / w).astype(np.float32), dy=(dy / h).astype(np.float32),
                rows=_rows(me, h, s["leg_length"]))


def _rows(me: _Body, height: float, longer: float) -> np.ndarray | None:
    """How far off each row's content is, as fractions of the frame's height, for legs
    `longer` by that much; None for somebody who does not stand, or shows no legs."""
    if not longer:
        return None
    stand = [h for h, k, _ in _LEGS if me.sure[h] and me.sure[k] and me.at[k][1] - me.at[h][1]
             >= max(_UPRIGHT[0] * float(np.hypot(*(me.at[k] - me.at[h]))), _UPRIGHT[1])]
    if not stand:
        return None
    hip = float(np.mean([me.at[h][1] for h in stand]))
    ankles = [float(me.at[a][1]) for a in (pose.L_ANKLE, pose.R_ANKLE) if me.sure[a]]
    y = (np.arange(_ROWS) + 0.5) / _ROWS * height
    rate = np.zeros(_ROWS)
    whole = bool(ankles) and max(ankles) + _FOOT < height
    if whole:
        ankle = max(ankles)
        foot, hair = ankle + _FOOT, max(0.0, float(me.middle[1]) - me.tall / 2 - _HAIR)
        under, over = _GIVES * (height - foot), _GIVES * hair
        more = longer * (ankle - hip)
        # What the floor cannot give the space over the head does. Shorter legs leave
        # room instead, which the floor takes up.
        from_floor = float(np.clip(more, -under, under))
        from_top = float(np.clip(more - from_floor, -over, over))
        rate[(y > hip) & (y < ankle)] = (from_floor + from_top) / (ankle - hip)
        rate[y > foot] = -from_floor / (height - foot)
        if hair > 0.0:
            rate[y < hair] = -from_top / hair
    elif longer > 0.0:
        rate[y > hip] = longer      # what is pushed out of the picture was cut off already
    else:
        return None                 # shorter ones would show what is not in the picture
    k = max(1, round(_ROW_SOFT / height * _ROWS))
    kernel = np.exp(-0.5 * (np.arange(-3 * k, 3 * k + 1) / k) ** 2)
    rate = np.convolve(np.pad(rate, 3 * k, mode="edge"), kernel / kernel.sum(), mode="valid")
    lands = np.concatenate([[0.0], np.cumsum(1.0 + rate)]) / _ROWS       # where each row goes, of the frame
    if whole:
        lands /= lands[-1]          # the last row stays the last
    at = (np.arange(_ROWS) + 0.5) / _ROWS
    return np.interp(at, lands, np.linspace(0.0, 1.0, _ROWS + 1)) - at


# ----- reading it ------------------------------------------------------------

def _between(grid: np.ndarray, at: np.ndarray, axis: int) -> np.ndarray:
    """`grid` at positions `at` along `axis`, straight between its points and level past
    the last."""
    n = grid.shape[axis]
    at = np.clip(at, 0.0, n - 1.0)
    lo = np.minimum(at.astype(np.int64), max(0, n - 2))
    shape = [1] * grid.ndim
    shape[axis] = len(at)
    t = (at - lo).reshape(shape)
    return np.take(grid, lo, axis=axis) * (1.0 - t) + np.take(grid, np.minimum(lo + 1, n - 1), axis=axis) * t


def add_field(w: Warp, dx: np.ndarray, dy: np.ndarray, xs: np.ndarray, ys: np.ndarray,
              frame_w: float, frame_h: float) -> None:
    """Add `w` to `dx`, `dy`, in pixels, over the grid of frame positions `xs` (columns) by
    `ys` (rows)."""
    cx, cy, cw, ch = w.crop
    gh, gw = w.dx.shape
    gx, gy = ((xs + 0.5) / frame_w - cx) / cw, ((ys + 0.5) / frame_h - cy) / ch
    c0, c1 = np.searchsorted(gx, 0.0), np.searchsorted(gx, 1.0, side="right")
    r0, r1 = np.searchsorted(gy, 0.0), np.searchsorted(gy, 1.0, side="right")
    if c1 <= c0 or r1 <= r0:
        return
    for out, grid, size in ((dx, w.dx, frame_w), (dy, w.dy, frame_h)):
        out[r0:r1, c0:c1] += _between(_between(grid, gy[r0:r1] * gh - 0.5, 0), gx[c0:c1] * gw - 0.5, 1) * size


def rows_at(warps: Sequence[Warp], ys: np.ndarray, frame_h: float) -> np.ndarray:
    """How far off the content of each row at `ys` is, in pixels. Rows are stretched over the
    whole photo, so for several people who stand it is the mean of theirs: one after
    the other would lengthen everybody's legs as many times."""
    rows = [w.rows for w in warps if w.rows is not None]
    if not rows:
        return np.zeros(len(ys))
    return _between(np.mean(rows, axis=0), (ys + 0.5) / frame_h * _ROWS - 0.5, 0) * frame_h


def reach(w: Warp) -> float:
    """The furthest any place reads from, as a fraction of the frame's longer side at most."""
    far = max(float(np.abs(w.dx).max()), float(np.abs(w.dy).max()))
    return far + (float(np.abs(w.rows).max()) if w.rows is not None else 0.0)
