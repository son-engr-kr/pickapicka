"""Where a face's eyes are, and whether they are open: MediaPipe's face mesh.

What it is for
--------------
Two things. In a group photo somebody blinks, and that is a face an inch high
that nobody notices until the photo is on a wall: every face large enough to
matter is looked at once, and the photo is marked when one has its eyes shut.
And when eyes are taken from another frame (`openeyes`), these are the points
the two faces are lined up by.

Why this model
--------------
The landmarks the app already had (InsightFace's 106 points, `portrait`) are
read from a 192 px crop and carry about 1% of the face's width of error, which
is as much as a narrow eye is open. A classifier of eye crops (PINTO0309's
OCEC, MIT) was tried on 3,741 faces first and called narrow open eyes shut. The
mesh is read from 256 px, follows the lids themselves, and comes with a second,
tiny network that turns its points into expressions, a blink among them.

Both are Google's, Apache-2.0, from the MediaPipe Face Landmarker bundle, in a
published ONNX conversion (`modelstore`, pack "eyes"). The conversion was run
against Google's own files: on twelve pictures the points agree within 0.0005
of a crop pixel, on forty sets of points the expressions within 0.000002.

A mark, not a score
-------------------
Shut is both eyes blinking at least `SHUT_BLINK` and both lid gaps at most
`SHUT_GAP` of the eye's width. Either alone is not enough. A noisy or blurred
face reads as a blink with its lids wide apart, and a smile narrows the lids
without a blink. On 1,659 prominent faces the two together picked 53, of which
two were open eyes out of focus and two could not be told; the rest were shut,
nearly shut in a laugh, or looking down, which from the front is the same
picture. So it is told as "shut or looking down", and it never touches a photo's
score or suggestion: a bride looking at her ring is not a reject.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Iterable

import cv2
import numpy as np

from . import modelstore, onnxopts

PACK = "eyes"
SIZE = 256                 # the mesh's input, a square crop
_MARGIN = 1.5              # the crop over the face: a quarter of it on each side (Google's model card)
PASSES = 3                 # each reading places the crop of the next: from a detector's box, three
                           # end within 0.4% of the face's width of where they settle

MIN_FACE = 100             # px across, on the frame it is read from: smaller, the lids are not there
NEAR = 0.5                 # and at least this much of the photo's widest face, so a crowd is left alone
READ_EDGE = 2560           # the frame's long edge, a RAW's cached preview's
SEEN = 0.5                 # MediaPipe's own cut-off for there being a face at all
SHUT_BLINK, SHUT_GAP = 0.45, 0.13
OPEN_BLINK, OPEN_GAP = 0.35, 0.16   # well clear of shut: eyes worth taking to another frame

# The mesh's point numbers, by the side of the picture an eye is on in a face
# the right way up (the subject's right eye is on the left).
EYES = (
    {"outer": 33, "inner": 133, "upper": (246, 161, 160, 159, 158, 157, 173), "lower": (7, 163, 144, 145, 153, 154, 155),
     "blink": 10},
    {"outer": 263, "inner": 362, "upper": (466, 388, 387, 386, 385, 384, 398), "lower": (249, 390, 373, 374, 380, 381, 382),
     "blink": 9},
)
_MID = slice(2, 5)         # of `upper` and `lower`: the three over the middle of the eye

# The points the expressions are read from (MediaPipe's face_blendshapes_graph.cc).
_EXPRESSION_POINTS = (
    0, 1, 4, 5, 6, 7, 8, 10, 13, 14, 17, 21, 33, 37, 39, 40, 46, 52, 53, 54, 55, 58, 61, 63, 65, 66, 67, 70, 78, 80,
    81, 82, 84, 87, 88, 91, 93, 95, 103, 105, 107, 109, 127, 132, 133, 136, 144, 145, 146, 148, 149, 150, 152, 153,
    154, 155, 157, 158, 159, 160, 161, 162, 163, 168, 172, 173, 176, 178, 181, 185, 191, 195, 197, 234, 246, 249,
    251, 263, 267, 269, 270, 276, 282, 283, 284, 285, 288, 291, 293, 295, 296, 297, 300, 308, 310, 311, 312, 314,
    317, 318, 321, 323, 324, 332, 334, 336, 338, 356, 361, 362, 365, 373, 374, 375, 377, 378, 379, 380, 381, 382,
    384, 385, 386, 387, 388, 389, 390, 397, 398, 400, 402, 405, 409, 415, 454, 466, 468, 469, 470, 471, 472, 473,
    474, 475, 476, 477)

_sessions: tuple[Any, Any] | None = None
_LOCK = threading.Lock()


def is_ready() -> bool:
    return modelstore.is_ready(PACK)


def _models() -> tuple[Any, Any]:
    """The mesh and the expressions, each on one thread: a reading is a few
    milliseconds, and several photos are read at a time."""
    global _sessions
    with _LOCK:
        if _sessions is None:
            pack = modelstore.PACKS[PACK]
            assert modelstore.is_ready(PACK), f"{pack.title}: the model is not downloaded"
            _sessions = tuple(onnxopts.session(str(pack.folder / f.name), log_severity=3, threads=1)
                              for f in pack.files)
    return _sessions


def release() -> None:
    """Drop the loaded sessions, e.g. before the files are deleted."""
    global _sessions
    with _LOCK:
        _sessions = None


@dataclass(frozen=True)
class Mesh:
    """One face as read: 478 points in the picture's pixels, their depth in the
    same unit (nearer is smaller), how sure the model is that a face is there,
    and for each eye, left in the picture first, how far it blinks (0 to 1) and
    its lid gap over its width."""
    points: np.ndarray
    depth: np.ndarray
    seen: float
    blink: tuple[float, float]
    gap: tuple[float, float]

    @property
    def shut(self) -> bool:
        return min(self.blink) >= SHUT_BLINK and max(self.gap) <= SHUT_GAP

    @property
    def open(self) -> bool:
        return max(self.blink) <= OPEN_BLINK and min(self.gap) >= OPEN_GAP


def _crop(rgb: np.ndarray, centre: np.ndarray, side: float, roll: float) -> tuple[np.ndarray, np.ndarray]:
    """The square of `side` px about `centre` turned by `roll`, at the model's
    size, and the matrix from its pixels to the picture's. A large face is
    shrunk by area first, or the resampling would alias its lashes."""
    k = side / SIZE
    c, s = np.cos(roll), np.sin(roll)
    m = np.array([[c * k, -s * k, 0.0], [s * k, c * k, 0.0]])
    m[:, 2] = centre - m[:, :2] @ np.full(2, (SIZE - 1) / 2)
    src, q = rgb, m
    if k > 1.5:
        h, w = rgb.shape[:2]
        reach = side * 0.75    # the turned square's corners
        x0, y0 = (int(np.clip(v - reach, 0, n - 1)) for v, n in zip(centre, (w, h)))
        x1, y1 = (int(np.clip(v + reach, 1, n)) for v, n in zip(centre, (w, h)))
        x1, y1 = max(x1, x0 + 1), max(y1, y0 + 1)
        small = (max(1, round((x1 - x0) / k)), max(1, round((y1 - y0) / k)))
        src = cv2.resize(rgb[y0:y1, x0:x1], small, interpolation=cv2.INTER_AREA)
        fx, fy = small[0] / (x1 - x0), small[1] / (y1 - y0)
        q = np.array([[fx, 0, 0.5 * fx - 0.5 - x0 * fx], [0, fy, 0.5 * fy - 0.5 - y0 * fy]]) @ np.vstack([m, [0, 0, 1]])
    return cv2.warpAffine(src, q, (SIZE, SIZE), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP), m


def read(rgb: np.ndarray, box: Iterable[float], roll: float = 0.0, passes: int = PASSES) -> Mesh:
    """The mesh of the face in `box` (x, y, w, h in pixels of `rgb`, uint8).

    `roll` is how far the line of the eyes is turned, in radians, when it is
    known; the readings after the first find it for themselves."""
    assert rgb.dtype == np.uint8 and rgb.ndim == 3, f"expected 8-bit RGB, got {rgb.dtype} {rgb.shape}"
    net, faces = _models()
    x, y, w, h = (float(v) for v in box)
    centre, side = np.array([x + w / 2, y + h / 2]), _MARGIN * max(w, h)
    for _ in range(passes):
        crop, m = _crop(rgb, centre, side, roll)
        flat, sure = net.run(None, {net.get_inputs()[0].name: crop[None].astype(np.float32) / 255.0})[:2]
        raw = np.asarray(flat, np.float64).reshape(-1, 3)
        pts = raw[:, :2] @ m[:, :2].T + m[:, 2]
        across = pts[EYES[1]["outer"]] - pts[EYES[0]["outer"]]
        roll = float(np.arctan2(across[1], across[0]))
        turn = np.array([[np.cos(roll), np.sin(roll)], [-np.sin(roll), np.cos(roll)]])
        level = pts[:468] @ turn.T
        lo, hi = level.min(0), level.max(0)
        centre, scale = turn.T @ ((lo + hi) / 2), side / SIZE
        side = _MARGIN * float((hi - lo).max())
    says = faces.run(None, {faces.get_inputs()[0].name:
                            pts[None, _EXPRESSION_POINTS].astype(np.float32)})[0].ravel()
    return Mesh(points=pts, depth=raw[:, 2] * scale, seen=float(1 / (1 + np.exp(-float(np.ravel(sure)[0])))),
                blink=tuple(float(says[e["blink"]]) for e in EYES), gap=tuple(_gap(pts, e) for e in EYES))


def _gap(pts: np.ndarray, eye: dict[str, Any]) -> float:
    """How far apart the lids are over the middle of the eye, of its width."""
    width = np.linalg.norm(pts[eye["outer"]] - pts[eye["inner"]])
    apart = np.linalg.norm(pts[list(eye["upper"][_MID])] - pts[list(eye["lower"][_MID])], axis=1).mean()
    return float(apart / max(width, 1e-6))


def look(rgb: np.ndarray, boxes: list[Iterable[float]]) -> list[dict[str, Any] | None]:
    """What a project keeps of each face's eyes: whether they are shut and what
    that went by. None for a face too small to tell, one well behind the
    photo's largest, and one the mesh does not see as a face."""
    widest = max((float(b[2]) for b in boxes), default=0.0)
    out: list[dict[str, Any] | None] = []
    for b in boxes:
        if b[2] < max(MIN_FACE, NEAR * widest):
            out.append(None)
            continue
        m = read(rgb, b)
        out.append(None if m.seen <= SEEN else {
            "shut": m.shut, "blink": [round(v, 3) for v in m.blink], "gap": [round(v, 3) for v in m.gap]})
    return out


def is_open(eyes: dict[str, Any] | None) -> bool:
    """`Mesh.open`, from what a project keeps."""
    return bool(eyes) and max(eyes["blink"]) <= OPEN_BLINK and min(eyes["gap"]) >= OPEN_GAP
