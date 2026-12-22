"""Stray hair: the single hairs standing off a head, taken out of the background.

What counts as one
------------------
A hair in focus is a line about a pixel wide on the preview frame, whatever is
behind it, and what is behind a portrait is mostly out of focus. So a stray hair
is looked for as a line that a fine filter answers at least as well as a coarser
one does. The rail of a window, a branch and the edge of a cloud are soft, and
answer the coarser one better. Four more tests tell hair from the thin things a
background does have:

  - it stands out over both its sides. A line filter also answers the edge of a
    bright thing, and the rim of a lamp or of an out-of-focus light stands out over
    one side only;
  - it stands out from what the same filter gives on the background farther out
    in the same direction, so foliage and noise set their own floor;
  - it starts at the hair, or within reach of a line that does;
  - it is no brighter than that hair gets anywhere along its edge, and no darker.
    The rim of a lamp or of an out-of-focus light is a thin bright line, and dark
    hair is never as bright. Hair lit from behind is, and its own edge says so.

Where the hair itself ends is the segmenter's word (see `segment`), run on a crop
of the head brightened until the face sits at mid-grey. On the frame as shot,
often two or three stops under, it lost half of the hair of the darkest heads it
was tried on. Thick locks count as hair and stay, a band along the outline fades
the removal in so that the head does not look cut out, and hair lying over skin
or clothes is not touched: there is no telling there which was meant.

What goes in its place
----------------------
The background, from the pixels round the hair that show it. Where there is no
hair near, every pixel does. Among crowded hairs few pixels are quite free of
them, but all are pulled one way, towards the hair's own colour: darker on a
bright sky, lighter on a dark window. Which way it is at a place is read off the
hairs found there, and the pixels furthest the other way are taken for what is
behind. That needs a background that is plain round there. Where it has a shape
(a window rail, the edge of a wall) the far end is simply its brighter part, and
the first version put a blot on every rail a parting's hairs crossed. There the
gaps between the hairs are taken as they are, the nearest first. (Stretching the
background across each gap like a skin came no closer, over twelve drawn heads.)

Telea's inpainting (J. Graphics Tools, 2004) was tried and kept a shape as well,
but it carries the rim of each hole inwards, and the rim of a crowd of hairs is
hazy with those too fine to find: the haze came along.

It is worked out once, on the preview frame, and kept with the hairs: a 1:1
window, a thumbnail and an export then lay the same background over the same
hairs, and a window needs no more of the photo than it shows, but for the grain.

The grain is the photo's own. What a pixel near by has over the background there
(its noise, and any texture finer than the background's blur) is moved onto the
place filled, so the fill is no smoother than what is round it. Which pixel that
is, is settled with the hairs too. It is one of plain background with no line of
any kind beside it: a bit of a hair that was missed, moved as grain, came out as a
row of dashes.
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import cv2
import numpy as np

from . import segment, srgb

# Every length is a fraction of the face's width, but for the filters' own.
_THREADS = 4               # for the line filters, the bulk of the work
_GRID = 420                # the face's width, at most, on the grid hairs are found on
MIN_FACE = 48              # px of that grid; on a smaller face no hair is a line
_AROUND, _ABOVE, _BELOW = 1.3, 1.0, 0.9    # the crop round the face, in its sizes

_BODY_OPEN = 0.03          # what is thinner than twice this is a lock, not the head of hair
_BAND = (0.008, 0.045)     # the outline's band, over which the removal fades in
_REACH = (0.6, 0.8)        # how far out from the hair one is looked for
_SKIN_GAP = 0.03           # clear of skin and clothes
_LOCK = (0.1, 0.3)         # the hair probability of a lock that is left
_FADE = 0.06               # at the crop's edge
_ADRIFT = 0.03             # face widths squared: a smaller piece of hair, joined to none, is stray
_POCKET = 0.1              # face widths squared: a smaller gap in the hair is not background

_FINE = (0.8, 3.2)         # the line filter, across and along, in grid pixels
_WIDE = (1.9, 3.2)         # the coarser one a hair must not answer better
_THIN = (0.95, 0.8)        # fine over coarse: of a hair, and of the rest of it
_OVER = (2.6, 1.5)         # over the background's level: a hair, and the rest of it
_LEVEL_FROM = 0.3          # how far out the background's level is read
_LEVEL_AT = 80             # the percentile of it there: the lines a background has are few
_SECTORS = 24
_FLOOR = 0.12              # the level's floor, in the background's own noise
_START = 0.1               # a hair starts this near to the hair
_LINK = 0.08               # or this near to one that does
_SHORT = 0.025             # shorter than this is a speck
_SEEDS = 0.12              # the share of a hair that must be sure
_BESIDE = 2.5              # grid pixels from a hair to what is beside it
_ALONG = (-3.0, -1.5, 0.0, 1.5, 3.0)       # and along it, over which that is averaged
_TWO_SIDED = 0.2           # a hair stands out over its worse side by this much of the better
_RIM = (0.15, 24)          # a stretch that stands out over one side only, this long, is a rim: of the face, and in grid pixels
_SIDES_OVER = 3.0          # grid pixels: the way along it over which that is told
_AS_BRIGHT = 1.15          # over the brightest of the hair's edge, for a hair lighter than its background
_GAP = (0.25, 0.5)         # the crowding of hairs at which the gaps between them go too
_CROWD = 0.022
_CALM = (0.02, 0.06)       # how much a background may differ within reach and be plain
_CALM_OVER = (0.08, 0.2)   # that reach, and the one where the first holds too little to go by:
_CALM_FROM = (0.005, 0.05)     # this share of it

_REACHES = (0.008, 0.02, 0.05, 0.12)    # how far the background is taken from, nearest first
_ENOUGH = (0.02, 0.2)      # the share of what is round a place that must be background
_FURTHEST = 0.08           # the neighbourhood a plain background is picked from
_SOFT = 0.012              # how far from the pick a pixel may be and count, over the noise
_PULL_OVER = 0.03          # the neighbourhood in which hairs pull the same way
# Where a place's grain may be taken from, nearest first: (down, right). Each ring of
# eight is turned a little from the last, so that no two rows of it line up.
_GRAIN_FROM = tuple((r * math.sin(math.pi * i / 4 + 9.0 * r), r * math.cos(math.pi * i / 4 + 9.0 * r))
                    for r in (0.03, 0.05, 0.08, 0.13, 0.2) for i in range(8))
_GRAIN_MAX = 0.008         # past this and four times the usual, what is over the fill is no grain
_FACE_AT = 0.45            # the brightness the segmenter is shown a face at


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _disc(r: float) -> np.ndarray:
    n = max(1, int(round(r)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * n + 1, 2 * n + 1))


def _blur(a: np.ndarray, sigma: float) -> np.ndarray:
    """A Gaussian blur; a wide one on a reduced picture, which it cannot tell apart."""
    k = int(sigma / 2.5)
    if k <= 1:
        return cv2.GaussianBlur(a, (0, 0), max(0.3, sigma))
    h, w = a.shape[:2]
    small = cv2.resize(a, (max(1, w // k), max(1, h // k)), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), sigma / k), (w, h), interpolation=cv2.INTER_LINEAR)


def _within(mask: np.ndarray, r: float) -> np.ndarray:
    """Where `mask` (bool) is no further than `r` pixels."""
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5) <= r


def _filters(across: float, along: float, n: int) -> list[np.ndarray]:
    """The second derivative of a Gaussian across a line and a Gaussian along it, at
    `n` angles; each sums to nothing and its size to one."""
    r = int(math.ceil(2.5 * along))
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
    out = []
    for i in range(n):
        t = math.pi * i / n
        u, v = y * math.cos(t) - x * math.sin(t), x * math.cos(t) + y * math.sin(t)
        k = (1.0 - (u / across) ** 2) * np.exp(-u * u / (2 * across ** 2) - v * v / (2 * along ** 2))
        k -= k.mean()
        out.append((k / np.abs(k).sum()).astype(np.float32))
    return out


_FINE_BANK, _WIDE_BANK = _filters(*_FINE, 12), _filters(*_WIDE, 8)


def _strongest(d: np.ndarray, bank: list[np.ndarray]) -> np.ndarray:
    """The largest answer to any of `bank`, with its sign: over nothing for a line
    lighter than what is round it."""
    def some(part: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        light, dark = (np.zeros(d.shape, np.float32) for _ in range(2))
        for k in part:
            a = cv2.filter2D(d, cv2.CV_32F, k)
            np.maximum(light, a, out=light)
            np.minimum(dark, a, out=dark)
        return light, dark
    with ThreadPoolExecutor(_THREADS) as pool:
        found = list(pool.map(some, [bank[i::_THREADS] for i in range(_THREADS)]))
    light = np.maximum.reduce([f[0] for f in found])
    dark = np.minimum.reduce([f[1] for f in found])
    return np.where(light > -dark, light, dark)


def head_crop(box: list[float], w: int, h: int) -> tuple[int, int, int, int]:
    """The part of a `w` by `h` frame a face's hair is looked for in, as pixels
    (x0, y0, x1, y1); `box` is the face's, in fractions of the frame."""
    x, y, bw, bh = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    return (max(0, int(x - _AROUND * bw)), max(0, int(y - _ABOVE * bh)),
            min(w, int(math.ceil(x + (1 + _AROUND) * bw))),
            min(h, int(math.ceil(y + (1 + _BELOW) * bh))))


def _seen(rgb: np.ndarray, face: tuple[int, int, int, int]) -> np.ndarray:
    """The crop as the segmenter is shown it: float32, brightened until the face's
    brightest channel sits at `_FACE_AT`, never darkened."""
    img = rgb.astype(np.float32) / 255.0
    x0, y0, x1, y1 = face
    mid = float(np.median(img[y0:y1, x0:x1].max(axis=2)))
    return np.clip(img * max(1.0, _FACE_AT / max(mid, 1.0 / 255.0)), 0.0, 1.0)


def _levels(answer: np.ndarray, ring: np.ndarray, cx: float, cy: float) -> np.ndarray:
    """What the line filter gives on the background, for every pixel, read on `ring`
    in the pixel's own direction from the head. A neighbouring direction that gives
    more counts in part, so that one empty sector between two trees is no gap."""
    h, w = answer.shape
    y, x = np.mgrid[:h, :w].astype(np.float32)
    turn = (np.arctan2(y - cy, x - cx) / (2 * math.pi) + 1.0) % 1.0 * _SECTORS
    sector = turn.astype(np.int32) % _SECTORS
    overall = float(np.percentile(answer[ring], _LEVEL_AT))
    level = np.full(_SECTORS, overall)
    for i in range(_SECTORS):
        found = answer[ring & (sector == i)]
        if found.size > 60:
            level[i] = np.percentile(found, _LEVEL_AT)
    beside = 0.5 * (np.roll(level, 1) + np.roll(level, -1))
    level = np.maximum(level, beside)
    lo = np.floor(turn - 0.5).astype(np.int32)
    t = turn - 0.5 - lo
    return level[lo % _SECTORS] * (1.0 - t) + level[(lo + 1) % _SECTORS] * t


def _two_sides(lean: np.ndarray, maybe: np.ndarray, light: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each pixel of `maybe`, how far it stands out over either side of the line it
    would be on: over the side where that is less, and over the other. The edge of a
    lamp answers a line filter as a hair does, and stands out over one side only."""
    less, more = (np.zeros(lean.shape, np.float32) for _ in range(2))
    ys, xs = np.nonzero(maybe)
    if not len(ys):
        return less, more
    soft = _blur(lean, 1.5)
    xx, yy, xy = (cv2.Sobel(soft, cv2.CV_32F, *d, ksize=3)[ys, xs] for d in ((2, 0), (0, 2), (1, 1)))
    # The way across: along the larger of the two curvatures, whatever its sign.
    turn = 0.5 * np.arctan2(2.0 * xy, xx - yy) + np.where(xx + yy >= 0.0, 0.0, math.pi / 2)
    ax, ay = np.cos(turn), np.sin(turn)
    near = _blur(lean, 0.8)

    def level(across: float) -> np.ndarray:
        return sum(_sample(near, xs + across * ax - t * ay, ys + across * ay + t * ax)[:, 0]
                   for t in _ALONG) / len(_ALONG)
    mid, sign = level(0.0), np.where(light[ys, xs], 1.0, -1.0)
    a, b = sign * (mid - level(_BESIDE)), sign * (mid - level(-_BESIDE))
    less[ys, xs], more[ys, xs] = np.minimum(a, b), np.maximum(a, b)
    return less, more


def _rims(maybe: np.ndarray, less: np.ndarray, more: np.ndarray, fw: float) -> np.ndarray:
    """The long stretches of `maybe` that stand out over one side only (see
    `_two_sides`), told a short way along at a time. A line is judged as a whole, and a
    hair that crosses a lamp is one line with its rim, which has to be cut off first."""
    one = maybe & (_blur(less, _SIDES_OVER) < _TWO_SIDED * _blur(more, _SIDES_OVER))
    _, lab, stats, _ = cv2.connectedComponentsWithStats(one.astype(np.uint8), connectivity=8)
    long_ = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) >= max(_RIM[0] * fw, _RIM[1])
    long_[0] = False
    return long_[lab]


def _hairs(maybe: np.ndarray, sure: np.ndarray, light: np.ndarray, sides: tuple[np.ndarray, np.ndarray],
           far: np.ndarray, img: np.ndarray,
           darkest: np.ndarray, brightest: np.ndarray, fw: float) -> np.ndarray:
    """The lines among `maybe` that are hairs. `sure` marks the pixels that are one if
    anything is, `light` those of a line lighter than its background, `sides` is
    `_two_sides` of them, `far` the distance from the hair, and the last two are the
    least and the most of each channel this hair has along its edge.

    Light and dark lines are told apart first. Between two dark hairs the sky is a
    light line, and a tangle of both would be judged by its average, which is neither.
    """
    n, lab, stats, _ = cv2.connectedComponentsWithStats((maybe & ~light).astype(np.uint8), connectivity=8)
    m, lab2, stats2, _ = cv2.connectedComponentsWithStats((maybe & light).astype(np.uint8), connectivity=8)
    lab = np.where(lab2 > 0, lab2 + n - 1, lab)
    stats = np.concatenate([stats, stats2[1:]])
    lighter = np.arange(n + m - 1) >= n
    n += m - 1
    area = np.maximum(stats[:, cv2.CC_STAT_AREA], 1).astype(np.float64)

    def mean(a: np.ndarray) -> np.ndarray:
        return np.bincount(lab.ravel(), weights=a.ravel(), minlength=n) / area
    tone = np.stack([mean(img[..., c]) for c in range(3)], axis=1)
    like_hair = np.where(lighter, (tone <= brightest).all(axis=1), (tone >= darkest).all(axis=1))
    longest = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    good = ((mean(sure) * area >= np.maximum(3, _SEEDS * area)) & (longest >= _SHORT * fw) & like_hair
            & (mean(sides[0]) >= _TWO_SIDED * mean(sides[1])))
    good[0] = False
    # Those that start at the hair, then those within reach of one that does.
    near = np.zeros(n, bool)
    near[np.unique(lab[far < _START * fw])] = True
    taken = good & near
    for _ in range(3):
        more = np.zeros(n, bool)
        more[np.unique(lab[_within(taken[lab], _LINK * fw)])] = True
        taken = taken | (good & more)
    return taken[lab]


def _halved(a: np.ndarray) -> np.ndarray:
    h, w = a.shape[:2]
    return cv2.resize(a, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)


def _from_round(img: np.ndarray, weight: np.ndarray, fw: float) -> np.ndarray:
    """`img` at every pixel from the pixels round it, by their `weight`: over the
    shortest reach that finds enough of it, so that what is close by counts first.
    Half the size of `img`, and it holds nothing that needs more."""
    held, weight = _halved(img * weight[..., None]), _halved(weight)
    out: np.ndarray | None = None
    for reach in sorted(_REACHES, reverse=True):
        sigma = max(0.8, reach * fw / 2)
        share = _blur(weight, sigma)
        mean = _blur(held, sigma) / np.maximum(share, 1e-7)[..., None]
        out = mean if out is None else out + _smoothstep(*_ENOUGH, share)[..., None] * (mean - out)
    assert out is not None
    return out


def _behind(source: np.ndarray, open_: np.ndarray, calm: np.ndarray, head: np.ndarray, hairs: np.ndarray,
            beside: np.ndarray, fw: float) -> np.ndarray:
    """The background without the hairs, over the whole of `source` at half its size.

    `open_` is where there is background for certain, `calm` how plain it is, `head`
    where there is none, `hairs` the ones found and `beside` what is clear of them. Where
    it has a shape, what is between the hairs is taken for it as it is. Where it is
    plain, more can be told: a hair too fine to find still pulls its pixel one way,
    towards its own colour, and which way that is can be read off the hairs found near
    by. So of the pixels round a place, those furthest the other way are the
    background's, and count for the rest.
    """
    sure = open_.astype(np.float32)
    fine = source - _blur(source, 3.0)
    pull = _blur(fine * hairs.astype(np.float32)[..., None], _PULL_OVER * fw)
    away = -pull / np.maximum(np.sqrt((pull ** 2).sum(axis=2)), 1e-9)[..., None]
    along = (_blur(source, 0.6) * away).sum(axis=2)
    noise = 1.4826 * float(np.median(np.abs((fine * away).sum(axis=2)[open_])))
    soft = _SOFT + 3.0 * noise
    held = np.where(head, float(along.min()), along)
    # The furthest near by. It only sets what counts as enough, so a quarter of the size does.
    h, w = head.shape
    best = cv2.resize(cv2.dilate(cv2.resize(_blur(held, 1.0), (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA),
                                 _disc(_FURTHEST * fw / 4)), (w, h), interpolation=cv2.INTER_LINEAR)
    picked = np.exp(np.clip((along - best) / soft, -30.0, 0.0))
    weight = np.where(open_, 1.0, ~head * (calm * picked + (1.0 - calm) * beside))
    weight = weight.astype(np.float32)
    out = _from_round(source, weight, fw)
    # Picked for being far along, a noisy pixel is a little too far: by this much.
    return out - _halved(away * (noise * noise / soft * calm * (1.0 - _blur(sure, 0.02 * fw)))[..., None])


def _calm(img: np.ndarray, known: np.ndarray, fw: float) -> np.ndarray:
    """How plain `img` is round each pixel, 0 to 1: by how much its `known` pixels near
    by differ from each other. Where few are near, those farther out are asked, and
    where there are none to go by it is not known to be plain, so it is not."""
    weight = known.astype(np.float32)
    out = np.zeros(known.shape, np.float32)
    for reach in sorted(_CALM_OVER, reverse=True):
        share = _blur(weight, reach * fw)
        over = np.maximum(share, 1e-7)[..., None]
        mean, square = (_blur(a * weight[..., None], reach * fw) / over for a in (img, img * img))
        spread = np.sqrt(np.maximum(square - mean * mean, 0.0).max(axis=2))
        out += _smoothstep(*_CALM_FROM, share) * (1.0 - _smoothstep(*_CALM, spread) - out)
    return out


def _grain_sources(clear: np.ndarray, wanted: np.ndarray, fw: float) -> np.ndarray:
    """How far each pixel `wanted` is from the one whose grain it takes, as (down,
    right) in pixels, int16; nothing for one that takes none. All of one size, in
    which a face is `fw` wide.

    It takes the first of `_GRAIN_FROM` that is `clear`. Deep in a crowd of hairs none
    is, and it is the clear pixel as far behind the nearest one as that is from here,
    or the nearest one itself.
    """
    h, w = clear.shape
    out = np.zeros((h, w, 2), np.int16)
    left = wanted.copy()
    for down, right in _GRAIN_FROM:
        dy, dx = int(round(down * fw)), int(round(right * fw))
        y0, y1, x0, x1 = max(0, -dy), min(h, h - dy), max(0, -dx), min(w, w - dx)
        if y1 <= y0 or x1 <= x0:
            continue
        got = left[y0:y1, x0:x1] & clear[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        out[y0:y1, x0:x1][got] = (dy, dx)
        left[y0:y1, x0:x1][got] = False
    if left.any() and clear.any():
        _, lab = cv2.distanceTransformWithLabels((~clear).astype(np.uint8), cv2.DIST_L2, 5,
                                                 labelType=cv2.DIST_LABEL_PIXEL)
        cy, cx = np.nonzero(clear)
        where = np.zeros((int(lab.max()) + 1, 2), np.int64)
        where[lab[cy, cx]] = np.stack([cy, cx], axis=1)
        at = np.stack(np.nonzero(left), axis=1)
        step = where[lab[at[:, 0], at[:, 1]]] - at
        past = np.clip(at + 2 * step, 0, (h - 1, w - 1))
        twice = clear[past[:, 0], past[:, 1]]
        out[at[:, 0], at[:, 1]] = np.where(twice[:, None], past - at, step)
    return out


def find(rgb: np.ndarray, box: list[float], behind: np.ndarray | None = None) -> dict[str, Any] | None:
    """The stray hairs of the head whose face is `box` (fractions of the frame), and
    the background to put in their place. None when it has none.

    `rgb` is the WHOLE uint8 preview frame. `behind` is the same frame to take the
    background from, for a photo edited from another than the plain one (one that
    reaches past white), of either kind `srgb` describes.

    Returns {crop, alpha, fill, grain, reach}: `crop` is [x, y, w, h] in fractions of
    the frame, and over it `alpha` is where the hairs are, uint8, `fill` the background
    without them, a frame of codes (see `srgb`), and `grain` how far each place is
    from the one its grain comes from, (down, right) in `fill`'s pixels, int16. The
    furthest of those is `reach`, in face widths.
    """
    assert rgb.dtype == np.uint8 and rgb.ndim == 3, "find wants the uint8 frame"
    H, W = rgb.shape[:2]
    x0, y0, x1, y1 = head_crop(box, W, H)
    k = min(1.0, _GRID / max(1.0, box[2] * W))
    fw = box[2] * W * k
    if fw < MIN_FACE:
        return None

    def on_grid(frame: np.ndarray) -> np.ndarray:
        part = np.ascontiguousarray(frame[y0:y1, x0:x1])
        return part if k >= 1.0 else cv2.resize(part, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    small = on_grid(rgb)
    h, w = small.shape[:2]
    fx, fy, fh = (box[0] * W - x0) * k, (box[1] * H - y0) * k, box[3] * H * k
    probs = segment.probabilities(_seen(small, (max(0, int(fx)), max(0, int(fy)), int(fx + fw) + 1, int(fy + fh) + 1)))
    hair, bg = (probs[..., segment.CLASSES.index(c)] for c in ("hair", "background"))

    # This head's hair and not a neighbour's: the piece with the most of it about the face.
    solid = cv2.morphologyEx((hair > 0.5).astype(np.uint8), cv2.MORPH_OPEN, _disc(_BODY_OPEN * fw))
    n, lab = cv2.connectedComponents(solid)
    about = lab[max(0, int(fy - 0.7 * fh)):int(fy + 0.5 * fh), max(0, int(fx - 0.35 * fw)):int(fx + 1.35 * fw)]
    held = np.bincount(about.ravel(), minlength=n)
    held[0] = 0
    if not held.any():
        return None
    body = (lab == int(held.argmax())).astype(np.uint8)
    far = cv2.distanceTransform(1 - body, cv2.DIST_L2, 5)
    away = cv2.distanceTransform((1.0 - hair - bg < 0.4).astype(np.uint8), cv2.DIST_L2, 5)
    # A lock that hangs from the hair is left alone, and so is anyone else's hair. A
    # small piece of one adrift is not: it is what is left of a hair partly found.
    n, lab, stats, _ = cv2.connectedComponentsWithStats((hair > _LOCK[0]).astype(np.uint8))
    held = stats[:, cv2.CC_STAT_AREA] >= _ADRIFT * fw * fw
    held[np.unique(lab[body > 0])] = True
    adrift = ~held[lab]
    kept = np.where(adrift, 0.0, hair)
    n, lab, stats, _ = cv2.connectedComponentsWithStats((bg > 0.5).astype(np.uint8), connectivity=4)
    open_ = stats[:, cv2.CC_STAT_AREA] >= _POCKET * fw * fw
    open_[0] = False
    outside = _within(open_[lab], 0.02 * fw)
    zone = (_smoothstep(_BAND[0] * fw, _BAND[1] * fw, far) * (1.0 - _smoothstep(_REACH[0] * fw, _REACH[1] * fw, far))
            * _smoothstep(0.0, _SKIN_GAP * fw, away) * (1.0 - _smoothstep(*_LOCK, kept)) * outside)
    # And nothing at the crop's edge, which cuts through whatever is there; the frame's own is no cut.
    for i, (cut_, size) in enumerate(((x0 > 0, w), (x1 < W, w), (y0 > 0, h), (y1 < H, h))):
        if cut_:
            t = np.arange(size, dtype=np.float32) if i % 2 == 0 else np.arange(size, dtype=np.float32)[::-1]
            ramp = _smoothstep(0.0, _FADE * fw, t)
            zone *= ramp if i < 2 else ramp[:, None]
    ring = (far > _LEVEL_FROM * fw) & (far < 1.5 * _REACH[0] * fw) & (away > 0.05 * fw) & (hair < 0.05)
    edge = (body > 0) & _within(body == 0, 0.06 * fw)
    if ring.sum() < 200 or not (zone > 0).any():
        return None

    # Every channel in units of its own noise, so that none of them drowns the rest.
    img = small.astype(np.float32)
    fine = img - _blur(img, 3.0)
    noise = np.array([max(0.3, float(np.median(np.abs(fine[..., c][ring])))) for c in range(3)], np.float32)
    lean = (fine / noise).sum(axis=2) / math.sqrt(3.0)
    answer, coarse = _strongest(lean, _FINE_BANK), np.abs(_strongest(lean, _WIDE_BANK))
    light, answer = answer > 0, np.abs(answer)
    level = np.maximum(_levels(answer, ring, fx + fw / 2, fy + 0.4 * fh), _FLOOR)
    darkest, brightest = np.percentile(img[edge], (2, 98), axis=0)
    lines = answer > _OVER[1] * level
    thin = lines & (answer > _THIN[1] * coarse) & (zone > 0)
    sides = _two_sides(lean, thin, light)
    maybe = thin & ~_rims(thin, *sides, fw)
    hairs = _hairs(maybe, maybe & (answer > _OVER[0] * level) & (answer > _THIN[0] * coarse), light, sides, far, img,
                   darkest / _AS_BRIGHT - 4.0, brightest * _AS_BRIGHT + 4.0, fw)
    if not hairs.any():
        return None
    # (Label 0 is what is no hair at all, which `held` has as adrift.)
    loose = adrift & (hair > _LOCK[0]) & _within(hairs, _CROWD * fw)
    alpha, wide = (_blur(cv2.dilate((hairs | loose).astype(np.uint8), _disc(r)).astype(np.float32), 0.7) for r in (1, 2))
    head = _within((kept > 0.1) | (1.0 - hair - bg > 0.2), 0.012 * fw)
    source = img / 255.0 if behind is None else srgb.to_float(on_grid(behind))
    strands = alpha > 0.03
    crowd = _smoothstep(*_GAP, _blur(strands.astype(np.float32), _CROWD * fw))
    n, lab, stats, _ = cv2.connectedComponentsWithStats((~(strands | head) & (crowd < 0.5)).astype(np.uint8), connectivity=4)
    open_ = stats[:, cv2.CC_STAT_AREA] >= _POCKET * fw * fw
    open_[0] = False
    known = open_[lab]
    if not known.any():
        return None
    # How plain it is, told off the lines: finer hairs on a plain wall are not its shape.
    calm = _calm(_blur(source, 0.006 * fw), known & ~_within(lines, 1.5), fw)
    fill = _behind(source, known, calm, head, hairs | loose, alpha < 0.4, fw)
    # Two pixels out a hair is still a level or two off its background, which shows on a
    # plain one. Between hairs that crowd together there are more, too fine to find: over
    # a plain background they go too. Over a shaped one what they hide is anyone's guess.
    alpha = np.maximum(alpha, calm * np.maximum(wide, crowd * ~head)) * zone
    # Grain is what the photo has over the fill, so it is taken where that is grain and
    # nothing more: not off an edge the fill has blurred, and not beside a line of any
    # kind, hair or not, which would be seen again.
    over = np.abs(_blur(source - cv2.resize(fill, (w, h), interpolation=cv2.INTER_LINEAR), 1.5)).max(axis=2)
    clear = known & (over < _GRAIN_MAX + 4.0 * float(np.median(over[known]))) \
        & ~_within((alpha > 0.02) | lines, 0.008 * fw)
    size = (fill.shape[1], fill.shape[0])
    grain = _grain_sources(cv2.resize(clear.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.999,
                           cv2.resize(alpha, size, interpolation=cv2.INTER_AREA) > 0.0, fw * size[0] / w)
    return {"crop": [x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H],
            "alpha": np.rint(np.clip(alpha, 0.0, 1.0) * 255.0).astype(np.uint8),
            "fill": srgb.from_float(fill, np.uint16), "grain": grain,
            "reach": float(np.hypot(grain[..., 0], grain[..., 1], dtype=np.float32).max()) / (fw * size[0] / w)}


def padding(found: dict[str, Any], face_px: float) -> float:
    """How far from a hair its grain is taken, in pixels of a render in which the face
    is `face_px` wide: all that a window needs round it."""
    return found["reach"] * face_px + 2.0


def _sample(field: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """`field` at points given in its own pixels, linearly between them."""
    n = len(x)
    side = 1024        # remap wants a picture of points, no side past 32767
    rows = -(-n // side)
    mx, my = (np.zeros(rows * side, np.float32) for _ in range(2))
    mx[:n], my[:n] = x, y
    out = cv2.remap(field, mx.reshape(rows, side), my.reshape(rows, side), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE)
    return out.reshape(rows * side, -1)[:n]


def remove(out: np.ndarray, found: dict[str, Any], amount: float, face_px: float,
           frame: tuple[float, float, float, float]) -> None:
    """Take `found`'s hairs out of `out` (float32 RGB, white at 1), in place.

    `frame` is the whole photo's size in this array's pixels and where the array
    starts in it, (w, h, x, y).
    """
    W, H, ox, oy = frame
    h, w = out.shape[:2]
    cx, cy, cw, ch = found["crop"]
    x0, y0 = max(0, int(math.floor(cx * W - ox))), max(0, int(math.floor(cy * H - oy)))
    x1, y1 = min(w, int(math.ceil((cx + cw) * W - ox))), min(h, int(math.ceil((cy + ch) * H - oy)))
    if x1 <= x0 or y1 <= y0:
        return
    alpha = found["alpha"]
    gh, gw = alpha.shape
    if gw > cw * W:
        # A picture smaller than the grid, such as a thumbnail: a pixel that holds any
        # of a hair is background throughout once that is gone.
        n = int(math.ceil(gw / (cw * W)))
        alpha = cv2.dilate(alpha, np.ones((n, n), np.uint8))
    sx, sy = gw / (cw * W), gh / (ch * H)
    # Grid coordinates of the middle of this array's pixels.
    gx = (np.arange(x0, x1, dtype=np.float32) + 0.5 + ox - cx * W) * sx - 0.5
    gy = (np.arange(y0, y1, dtype=np.float32) + 0.5 + oy - cy * H) * sy - 0.5
    here = cv2.remap(alpha, np.tile(gx, (len(gy), 1)), np.repeat(gy[:, None], len(gx), axis=1),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ys, xs = np.nonzero(here > 1)
    if not len(ys):
        return
    a = here[ys, xs].astype(np.float32) / 255.0
    fill, grain = srgb.to_float(found["fill"]), found["grain"]
    fh, fw = grain.shape[:2]

    def across(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pixels of the crop's part of this array as points of `fill`."""
        return (((x + x0 + 0.5 + ox - cx * W) / (cw * W) * fw - 0.5).astype(np.float32),
                ((y + y0 + 0.5 + oy - cy * H) / (ch * H) * fh - 0.5).astype(np.float32))
    u, v = across(xs, ys)
    new = _sample(fill, u, v)
    step = grain[np.clip(np.rint(v).astype(np.int32), 0, fh - 1), np.clip(np.rint(u).astype(np.int32), 0, fw - 1)]
    ys_, xs_ = (ys + np.rint(step[:, 0] * (ch * H / fh)).astype(np.int32),
                xs + np.rint(step[:, 1] * (cw * W / fw)).astype(np.int32))
    at = np.flatnonzero(step.any(axis=1) & (ys_ + y0 >= 0) & (ys_ + y0 < h) & (xs_ + x0 >= 0) & (xs_ + x0 < w))
    if len(at):
        new[at] += out[ys_[at] + y0, xs_[at] + x0] - _sample(fill, *across(xs_[at], ys_[at]))
    was = out[ys + y0, xs + x0]
    out[ys + y0, xs + x0] = was + (amount * a)[:, None] * (new - was)
