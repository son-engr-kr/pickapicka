"""Open eyes: a face's eyes taken from another frame where they are open.

Nothing is made up here. Somebody blinked in the one photo where everyone else
looks right, and in the frame before it they did not: their own eyes are moved
across, lined up, given this photo's light and grain, and blended in under the
brow. What comes out is a repair like an AI fill, a patch with its place, so it is
kept beside the project, listed with the photo's repairs, and switched off or
deleted there (`healing`).

Lining up
---------
The two faces are placed on each other by the points of the face mesh (`facemesh`),
which come with a depth: the head of the one frame is turned, scaled and moved in
three dimensions onto the head of the other, and the eyes are where that takes them.
In two dimensions they are not, once the head has turned: they lie deeper than the
brows and the nose the faces are held by. Only points an eyelid does not move are
used, the nearer the more they count.

Measured on 306 pairs of frames of one person, their eyes open in both so that the
place to land is known, the eyes came out 1.1% of their width off for a head that
had hardly turned and 3.3% for one turned up to ten degrees; a fit in the plane gave
2.1% and 6.3%. Following it with an image registration (`cv2.findTransformECC` on the
brows, nose and cheeks) made both worse, 2.2% and 8.6%: hair and shadows move too.
That a shut eye does not pull the points down with its lid was checked on shut and
open frames a moment apart: 0.9% of an eye's width, give or take 1.0%.

Light and grain
---------------
The other frame was exposed and lit differently, a little or a lot. Its light is
brought to this photo's in linear light, by the ratio of the two on the skin around
each eye, spread smoothly inward: so a shadow falling across the face lands on both
eyes as it does on their surroundings. Then the finest detail is matched on the same
skin: a sharper source is softened to it, and a cleaner one (a larger face shrunk to
fit, a lower ISO) is given noise, since a patch without grain shows at 100%.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from . import facemesh, healing, srgb

# Rings of the mesh round each eye, left in the picture first, each a closed
# polygon: just outside the lids, with the fold above, and the edge of the socket.
# (The names are MediaPipe's: EyeUpper1 and EyeLower1, EyeUpper2 and EyeLower2.)
_NEAR_RING = ((130, 247, 30, 29, 27, 28, 56, 190, 243, 112, 26, 22, 23, 24, 110, 25),
              (359, 467, 260, 259, 257, 258, 286, 414, 463, 341, 256, 252, 253, 254, 339, 255))
_BROW = ((70, 63, 105, 66, 107, 55, 65, 52, 53, 46), (300, 293, 334, 296, 336, 285, 295, 282, 283, 276))
# What the faces are lined up by: brows, nose, forehead, temples and cheeks. Not the
# lids and what moves with them, and not the mouth or the jaw.
_HELD = np.array([
    156, 70, 63, 105, 66, 107, 55, 193, 35, 124, 46, 53, 52, 65,                             # brows
    383, 300, 293, 334, 296, 336, 285, 417, 265, 353, 276, 283, 282, 295,
    168, 6, 197, 195, 5, 4, 122, 351, 188, 412, 48, 278, 64, 294, 98, 327, 2, 1, 45, 275,    # nose
    10, 338, 297, 332, 284, 109, 67, 103, 54, 151, 337, 299, 333, 298, 108, 69, 104, 68, 9, 8,
    251, 389, 356, 454, 21, 162, 127, 234, 301, 368, 264, 447, 71, 139, 34, 227,             # temples
    50, 101, 36, 205, 280, 330, 266, 425, 123, 147, 187, 352, 376, 411,                      # cheeks
    143, 111, 117, 118, 119, 120, 121, 128, 245, 372, 340, 346, 347, 348, 349, 350, 357, 465])
_OUTLINE = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
            152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)

# Every length below is a fraction of the eye's width, corner to corner.
_NEAR = 2.0                # how far from an eye a point still counts for it, as a Gaussian's width
_LASHES = (0.20, 0.15)     # how far a shut eye's lashes reach past its outer corner and below its lid
_FADE = 0.24               # the patch's soft edge, outside what it has to cover
_CLEAR = 0.05              # kept clear of both frames' brows
# The mesh's outline runs inside the true edge of a turned face, by 0.1 on average
# at the far eye and 0.23 at most, and that eye's lashes reach past it.
_EDGE = (0.12, 0.08)       # how far past the outline the patch ends, and over how much it does
_LIGHT_REACH = 0.22        # how far round the patch the light is read, and
_LIGHT_SIGMA = 0.25        # how smoothly it is carried in
_LIGHT_MAX = 8.0           # three stops: beyond that there is nothing in the source to bring up
# Degrees the two faces may look apart. Past it the eyes land out of place, and a face
# turned further away has no skin past the corner of its far eye to cover the lashes
# there: of the pairs rendered to try this on, those up to ten degrees came out clean.
MAX_TURN = 11.0
# How far the points still are from each other once the heads are laid on each other,
# in eye widths. It tells how far off the eyes will land (rank correlation 0.95 on 168
# real pairs): typically by 1 to 4% of their width up to 0.1, by 6% up to 0.15, and
# past that by 11%, at worst 29%.
MAX_MISFIT = 0.15
MAX_GROW = 2.0             # how much a smaller face may be enlarged


class CannotOpen(ValueError):
    """The eyes cannot be taken from this frame; the message says why."""


@dataclass(frozen=True)
class Patch:
    """A pair of eyes: `rgba` (uint8, their own soft edge in the alpha) over `box`,
    [x0, y0, x1, y1] in fractions of the frame, and the heal stroke that reaches all
    of it: its points and radius, in the same fractions (the radius of the width)."""
    rgba: np.ndarray
    box: list[float]
    points: list[list[float]]
    radius: float


def _apply(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ m[:, :2].T + m[:, 2]


def _then(second: np.ndarray, first: np.ndarray) -> np.ndarray:
    return second @ np.vstack([first, [0.0, 0.0, 1.0]])


def _solid(mesh: facemesh.Mesh, which: Any) -> np.ndarray:
    return np.c_[mesh.points[which], mesh.depth[which]]


def _pose(face: facemesh.Mesh, theirs: facemesh.Mesh,
          weight: np.ndarray | None = None) -> tuple[np.ndarray, float, np.ndarray]:
    """The turn (3x3), scale and shift that best take the head `theirs` onto `face`,
    in three dimensions, by the points both are held by (Umeyama, 1991)."""
    a, b = _solid(theirs, _HELD), _solid(face, _HELD)
    w = np.full(len(a), 1 / len(a)) if weight is None else weight / weight.sum()
    ma, mb = w @ a, w @ b
    u, s, vt = np.linalg.svd(((a - ma) * w[:, None]).T @ (b - mb))
    flip = np.array([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))])
    r = vt.T @ np.diag(flip) @ u.T
    k = float((s * flip).sum() / (w @ ((a - ma) ** 2).sum(1)))
    return r, k, mb - k * r @ ma


def _eye_width(mesh: facemesh.Mesh) -> float:
    return float(np.mean([np.linalg.norm(mesh.points[e["outer"]] - mesh.points[e["inner"]]) for e in facemesh.EYES]))


@dataclass(frozen=True)
class Match:
    """How one frame of a face goes with another: the degrees between the ways the two
    look (not how far one leans to the side, which turning the picture undoes), what
    the points are still apart by once laid on each other (of an eye's width), and how
    much the other face is enlarged."""
    degrees: float
    misfit: float
    grow: float

    @property
    def why_not(self) -> str | None:
        """What keeps the one from giving its eyes to the other, for the person to read."""
        if self.grow > MAX_GROW:
            return "the face is too small in that photo"
        if self.degrees > MAX_TURN:
            return "the face is turned too differently in that photo"
        if self.misfit > MAX_MISFIT:
            return "the face does not line up with that photo well enough"
        return None

    @property
    def cost(self) -> float:
        """Lower goes better: how far off the eyes will land, and how soft they will be."""
        return self.misfit * max(1.0, self.grow)


def compare(face: facemesh.Mesh, theirs: facemesh.Mesh) -> Match:
    r, k, t = _pose(face, theirs)
    left = (_solid(theirs, _HELD) @ (k * r).T + t - _solid(face, _HELD))[:, :2]
    return Match(degrees=float(np.degrees(np.arccos(np.clip(r[2, 2], -1.0, 1.0)))),
                 misfit=float(np.sqrt((left ** 2).sum(1).mean())) / _eye_width(face), grow=k)


def line_up(face: facemesh.Mesh, theirs: facemesh.Mesh) -> list[np.ndarray]:
    """For each eye, left in the picture first, the 2x3 matrix from the pixels of the
    frame with `theirs` to those of the frame with `face`, about that eye."""
    out = []
    for eye, ring in zip(facemesh.EYES, _NEAR_RING):
        ends = face.points[[eye["outer"], eye["inner"]]]
        reach = _NEAR * float(np.linalg.norm(ends[1] - ends[0]))
        away = np.linalg.norm(face.points[_HELD] - ends.mean(0), axis=1)
        r, k, t = _pose(face, theirs, np.exp(-(away / reach) ** 2) + 0.02)
        round_it = [eye["outer"], eye["inner"], *ring]
        there, here = theirs.points[round_it], (_solid(theirs, round_it) @ (k * r).T + t)[:, :2]
        out.append(np.linalg.lstsq(np.c_[there, np.ones(len(there))], here, rcond=None)[0].T)
    return out


def resampled(img: np.ndarray, m: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """`img` on a grid of `size` (w, h), `m` taking grid pixels to its own. Shrunk
    by area first where the grid is coarser, so it does not alias."""
    k = float(np.sqrt(abs(np.linalg.det(m[:, :2]))))
    if k > 1.3:
        h, w = img.shape[:2]
        corners = _apply(m, np.array([[0, 0], [size[0], 0], [0, size[1]], [size[0], size[1]]], float))
        x0, y0 = np.clip(np.floor(corners.min(0)) - 4, 0, [w - 1, h - 1]).astype(int)
        x1, y1 = np.clip(np.ceil(corners.max(0)) + 4, [x0 + 1, y0 + 1], [w, h]).astype(int)
        small = (max(1, round((x1 - x0) / k)), max(1, round((y1 - y0) / k)))
        fx, fy = small[0] / (x1 - x0), small[1] / (y1 - y0)
        img = cv2.resize(img[y0:y1, x0:x1], small, interpolation=cv2.INTER_AREA)
        m = _then(np.array([[fx, 0, 0.5 * fx - 0.5 - x0 * fx], [0, fy, 0.5 * fy - 0.5 - y0 * fy]]), m)
    return cv2.warpAffine(img, m, size, flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def _polygon(shape: tuple[int, int], pts: np.ndarray, hull: bool = True) -> np.ndarray:
    out = np.zeros(shape, np.uint8)
    pts = pts.astype(np.float32)
    cv2.fillPoly(out, [np.rint((cv2.convexHull(pts) if hull else pts) * 16).astype(np.int32)], 255, cv2.LINE_8, 4)
    return out


def _with_lashes(face: facemesh.Mesh, eye: dict[str, Any]) -> np.ndarray:
    """The outline of a shut eye and of the lashes lying on the cheek under it, and
    out past its outer corner, where they reach the furthest."""
    a, b = face.points[eye["outer"]], face.points[eye["inner"]]
    along = b - a
    # Down the face, whichever way it is tilted: the side of the eyes its nose is on.
    down = np.array([-along[1], along[0]])
    down = down if down @ (face.points[4] - (a + b) / 2) > 0 else -down
    out, below = _LASHES
    lid = face.points[[eye["outer"], *eye["upper"], *eye["lower"], eye["inner"]]]
    return np.concatenate([lid, lid + below * down, [a - out * along, a - out * along + below * down]])


def _inside(mask: np.ndarray) -> np.ndarray:
    """How far each pixel of a mask (0 or 255) is from the nearest one outside it."""
    if (mask == 0).any():
        return cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    return np.full(mask.shape, 1e6, np.float32)     # nothing outside for the distance to run to


def _alpha(must: np.ndarray, from_brow: np.ndarray, from_edge: np.ndarray, width: float) -> np.ndarray:
    """How much of the patch shows: all of it over `must`, fading out round that, and
    nothing on a brow or off the face, given how far each pixel is from the brows and
    inside the face's outline (negative outside it).

    Where a brow is closer than the fade is long, the fade is squeezed between the
    two. The edge of the face only cuts it short: on a turned face it runs right past
    the corner of the far eye, and a fade would leave that corner's lashes showing."""
    past, over = (v * width for v in _EDGE)
    from_core = _inside(255 - must)
    clear = from_brow - _CLEAR * width
    out = np.clip(1.0 - from_core / max(2.0, _FADE * width), 0.0, 1.0)
    room = np.clip(clear / np.maximum(from_core + clear, 1e-6), 0.0, 1.0)
    return (_smooth(np.minimum(out, np.where(clear > 0, room, 0.0)))
            * _smooth(np.clip((from_edge + past) / max(2.0, over), 0.0, 1.0)))


def _smooth(t: np.ndarray) -> np.ndarray:
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _light(patch: np.ndarray, here: np.ndarray, skin: np.ndarray, width: float) -> np.ndarray:
    """`patch` in this photo's light: both in linear light, by the ratio of what
    each has on `skin`, summed under a wide blur so that it carries inward."""
    sigma = _LIGHT_SIGMA * width
    w = skin[..., None]
    over = cv2.GaussianBlur(here * w, (0, 0), sigma)
    under = cv2.GaussianBlur(patch * w, (0, 0), sigma)
    floor = 1e-4 * cv2.GaussianBlur(skin, (0, 0), sigma)[..., None] + 1e-9
    return patch * np.clip((over + floor) / (under + floor), 1 / _LIGHT_MAX, _LIGHT_MAX)


def _fine(rgb: np.ndarray) -> np.ndarray:
    """The finest detail of a picture's luma: what a pixel is over its neighbours."""
    luma = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    return luma - cv2.GaussianBlur(luma, (0, 0), 1.0)


def _spread(fine: np.ndarray, skin: np.ndarray) -> float:
    """Its size on the skin, by the median, which a lash or a wrinkle does not move."""
    return float(np.median(np.abs(fine[skin > 0.5])) / 0.6745)


def _grain(patch: np.ndarray, here: np.ndarray, skin: np.ndarray) -> np.ndarray:
    """`patch` with this photo's finest detail: softened where it has more, given
    noise where it has less. Both in sRGB values, 0 to 1."""
    want = _spread(_fine(here), skin)
    have = _spread(_fine(patch), skin)
    if have > want:
        lo, hi = 0.0, 3.0
        for _ in range(12):
            mid = (lo + hi) / 2
            soft = cv2.GaussianBlur(patch, (0, 0), max(mid, 1e-3))
            lo, hi = (mid, hi) if _spread(_fine(soft), skin) > want else (lo, mid)
        return cv2.GaussianBlur(patch, (0, 0), max(hi, 1e-3))
    noise = np.random.default_rng(0).normal(0.0, 1.0, patch.shape[:2]).astype(np.float32)
    return patch + (noise * (np.sqrt(max(want ** 2 - have ** 2, 0.0)) / _spread(_fine(noise[..., None].repeat(3, 2)), skin))
                    )[..., None]


def _one_eye(frame: np.ndarray, face: facemesh.Mesh, other: np.ndarray, moved: np.ndarray, k: int,
             m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One eye from `other` as it goes on `frame`: where its window starts there, in
    pixels, and the window, RGB and alpha. `m` takes that eye from the one frame to
    the other, and `moved` is the other face's points taken there."""
    fh, fw = frame.shape[:2]
    eye = facemesh.EYES[k]
    width = float(np.linalg.norm(moved[eye["outer"]] - moved[eye["inner"]]))
    reach = (_FADE + _LIGHT_REACH + 0.05) * width
    around = np.concatenate([_with_lashes(face, eye), moved[list(_NEAR_RING[k])]])
    lo = np.clip(np.floor(around.min(0) - reach), 0, [fw - 1, fh - 1]).astype(int)
    hi = np.clip(np.ceil(around.max(0) + reach), lo + 1, [fw, fh]).astype(int)
    size = tuple(int(v) for v in hi - lo)
    shape = size[::-1]
    here = frame[lo[1]:hi[1], lo[0]:hi[0]].astype(np.float32) / 255.0
    patch = resampled(other, _then(cv2.invertAffineTransform(m), np.array([[1.0, 0.0, lo[0]], [0.0, 1.0, lo[1]]])),
                      size).astype(np.float32) / 255.0

    off_brow, on_face = np.full(shape, 255, np.uint8), np.full(shape, 255, np.uint8)
    for p in (face.points, moved):
        off_brow &= 255 - _polygon(shape, p[list(_BROW[k])] - lo)
        on_face &= _polygon(shape, p[list(_OUTLINE)] - lo)
    from_brow, from_edge = _inside(off_brow), _inside(on_face) - _inside(255 - on_face)
    alpha = _alpha(_polygon(shape, around - lo), from_brow, from_edge, width)

    # The skin both are compared on: a ring round the patch, off the brows.
    wide = cv2.dilate((alpha > 0).astype(np.uint8), np.ones((2 * int(_LIGHT_REACH * width) + 1,) * 2, np.uint8))
    skin = ((wide > 0) & (alpha < 0.6) & (np.minimum(from_brow, from_edge) > _CLEAR * width)).astype(np.float32)
    if skin.sum() < width:
        raise CannotOpen("there is no skin round the eyes to match")
    lit = srgb.from_linear(_light(srgb.to_linear(patch), srgb.to_linear(here), skin, width))
    lit = np.where(alpha[..., None] > 0, _grain(lit, here, skin), here)
    return lo, np.dstack([np.clip(lit * 255.0 + 0.5, 0, 255), alpha * 255.0 + 0.5]).astype(np.uint8)


def open_eyes(frame: np.ndarray, face: facemesh.Mesh, other: np.ndarray, theirs: facemesh.Mesh) -> Patch:
    """What gives `face`, in the whole uint8 `frame`, the eyes it has in `other`, where
    it is `theirs`. Raises `CannotOpen` for a frame that cannot give them."""
    assert frame.dtype == np.uint8 and other.dtype == np.uint8, "open_eyes wants whole 8-bit frames"
    if not theirs.open:
        raise CannotOpen("the eyes are not open enough in that photo")
    why = compare(face, theirs).why_not
    if why:
        raise CannotOpen(why)
    ends, eyes = [], []
    for k, m in enumerate(line_up(face, theirs)):
        moved = _apply(m, theirs.points)
        ends.append(moved[facemesh.EYES[k]["outer"]])
        eyes.append(_one_eye(frame, face, other, moved, k, m))
    lo = np.min([at for at, _ in eyes], axis=0)
    hi = np.max([at + e.shape[1::-1] for at, e in eyes], axis=0)
    rgba = np.dstack([frame[lo[1]:hi[1], lo[0]:hi[0]], np.zeros((hi - lo)[::-1], np.uint8)])
    for at, e in eyes:
        x, y = at - lo
        window = rgba[y:y + e.shape[0], x:x + e.shape[1]]
        more = e[..., 3] > window[..., 3]
        window[more] = e[more]

    fh, fw = frame.shape[:2]
    ys, xs = np.nonzero(rgba[..., 3])
    # A clear pixel all round, for the edge that is carried on past the patch.
    x0, y0 = max(xs.min() - 1, 0), max(ys.min() - 1, 0)
    x1, y1 = min(xs.max() + 2, rgba.shape[1]), min(ys.max() + 2, rgba.shape[0])
    return Patch(rgba=np.ascontiguousarray(rgba[y0:y1, x0:x1]),
                 box=[float(v) for v in ((x0 + lo[0]) / fw, (y0 + lo[1]) / fh, (x1 + lo[0]) / fw, (y1 + lo[1]) / fh)],
                 points=(np.array(ends) / [fw, fh]).tolist(),
                 radius=_reach(np.c_[xs, ys] + lo, np.array(ends)) / fw)


def _reach(pts: np.ndarray, ends: np.ndarray) -> float:
    """How far the furthest of `pts` is from the segment between `ends`, and a pixel."""
    a, ab = ends[0], ends[1] - ends[0]
    t = np.clip((pts - a) @ ab / max(float(ab @ ab), 1e-9), 0.0, 1.0)
    return float(np.linalg.norm(pts - (a + t[:, None] * ab), axis=1).max()) + 1.0


def op_for(patch: Patch, fill_id: str, source: str) -> dict[str, Any]:
    """The heal operation that puts a kept patch on the photo. Its edge is the
    patch's own, so the stroke only has to reach it: no feather."""
    return {"kind": "heal", "points": patch.points, "radius": patch.radius, "feather": 0.0, "opacity": 100.0,
            "enabled": True, "method": healing.AI_METHOD,
            "fill": {"id": fill_id, "box": patch.box, "model": healing.EYES_FILL, "source": source}}
