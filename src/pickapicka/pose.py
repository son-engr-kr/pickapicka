"""Where a body's joints are: RTMPose, looked for from the face down.

The model
---------
RTMPose-s (Jiang and others, 2023; OpenMMLab, Apache-2.0), in their own ONNX export
(`modelstore`, pack "body"): 17 points of the COCO kind, from a 192 by 256 crop round
one person. It answers with a line of values across the crop and one down it for
each point. The point is where they peak, two values to a pixel, and how sure it is,
the smaller of the two peaks (mmpose's `get_simcc_maximum`). All of the crop's
geometry is that of the export's own pipeline.json.

Whose body
----------
The model reads whoever the crop is round, and a crop needs a box. A person detector
gives one, but not whose it is: on 37 photos YOLOX's box led to the neighbour in three
of the four where two people stood together. The face says it better. The first crop
is what a body under that face could take up, and what is found there places the next,
as OpenMMLab follows a person through a video; the third reading has settled. The head's
own points have to land on the face, or it is somebody else's body, or nobody's.
"""
from __future__ import annotations

import threading
from typing import Any, Sequence

import cv2
import numpy as np

from . import modelstore, onnxopts

PACK = "body"
SIZE = (192, 256)          # the model's input, across and down
PASSES = 3
SEEN = 0.3                 # mmpose's own threshold for a point it shows

# The points, in the order the model gives them; left and right are the person's own.
NOSE, L_EYE, R_EYE, L_EAR, R_EAR, L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST, \
    L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = range(17)

_MEAN = np.array([123.675, 116.28, 103.53], np.float32)
_STD = np.array([58.395, 57.12, 57.375], np.float32)
_PER_PIXEL = 2.0           # simcc_split_ratio
_PADDING = 1.25            # of the crop over the box
_ROUND_POINTS = 1.25       # of the next box over the points it is placed by
_FIRST = (1.6, 0.4, 7.2)   # the first box over the face's: to either side, above, and down from its top
_ON_FACE = 0.35            # how far off the face's box its points may land, in its sizes

_session: Any = None
_LOCK = threading.Lock()


def is_ready() -> bool:
    return modelstore.is_ready(PACK)


def _model() -> Any:
    global _session
    with _LOCK:
        if _session is None:
            pack = modelstore.PACKS[PACK]
            assert modelstore.is_ready(PACK), f"{pack.title}: the model is not downloaded"
            _session = onnxopts.session(str(pack.folder / pack.files[0].name), log_severity=3, threads=4)
    return _session


def release() -> None:
    """Drop the loaded session, e.g. before the file is deleted."""
    global _session
    with _LOCK:
        _session = None


def _crop(rgb: np.ndarray, box: Sequence[float]) -> tuple[np.ndarray, np.ndarray, float]:
    """The model's view of `box` (x0, y0, x1, y1), where its middle is in `rgb`, and how
    many of `rgb`'s pixels one of its is. What is large is shrunk by area first, or
    the resampling would skip pixels."""
    x0, y0, x1, y1 = box
    centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    k = max((x1 - x0) * _PADDING / SIZE[0], (y1 - y0) * _PADDING / SIZE[1])
    src, at, step = rgb, centre, k
    if k > 1.5:
        half = np.array(SIZE) * k / 2 + 2 * k
        h, w = rgb.shape[:2]
        a, b = (np.clip(centre + s * half, 0, (w, h)).astype(int) for s in (-1, 1))
        b = np.maximum(b, a + 1)
        small = np.maximum(1, np.rint((b - a) / k)).astype(int)
        src = cv2.resize(np.ascontiguousarray(rgb[a[1]:b[1], a[0]:b[0]]), tuple(int(v) for v in small),
                         interpolation=cv2.INTER_AREA)
        at, step = (centre - a) * small / (b - a), 1.0
    m = np.array([[1 / step, 0, SIZE[0] / 2 - at[0] / step], [0, 1 / step, SIZE[1] / 2 - at[1] / step]])
    return cv2.warpAffine(src, m, SIZE, flags=cv2.INTER_LINEAR), centre, k


def read_box(rgb: np.ndarray, box: Sequence[float]) -> np.ndarray:
    """The 17 points of the person in `box` (x0, y0, x1, y1), rows of x, y in pixels of
    `rgb` (uint8) and how sure the model is of each."""
    crop, centre, k = _crop(rgb, box)
    net = _model()
    across, down = (np.asarray(v[0]) for v in net.run(None, {
        net.get_inputs()[0].name: ((crop.astype(np.float32) - _MEAN) / _STD).transpose(2, 0, 1)[None]}))
    at = np.stack([across.argmax(axis=1), down.argmax(axis=1)], axis=1) / _PER_PIXEL
    sure = np.minimum(across.max(axis=1), down.max(axis=1))
    return np.column_stack([(at - np.array(SIZE) / 2) * k + centre, sure]).astype(np.float64)


def read(rgb: np.ndarray, face: Sequence[float]) -> np.ndarray | None:
    """The 17 points (see `read_box`) of the body under `face` (x, y, w, h in pixels of
    `rgb`), or None when none is found that has its head there."""
    assert rgb.dtype == np.uint8 and rgb.ndim == 3, f"expected 8-bit RGB, got {rgb.dtype} {rgb.shape}"
    H, W = rgb.shape[:2]
    x, y, w, h = (float(v) for v in face)
    side, above, down = _FIRST
    box = (x - side * w, y - above * h, x + (1 + side) * w, y + down * h)
    points = None
    for _ in range(PASSES):
        points = read_box(rgb, (max(0.0, box[0]), max(0.0, box[1]), min(float(W), box[2]), min(float(H), box[3])))
        seen = points[points[:, 2] > SEEN, :2]
        if len(seen) < 3:
            return None
        lo, hi = seen.min(axis=0), seen.max(axis=0)
        mid, half = (lo + hi) / 2, np.maximum((hi - lo) / 2 * _ROUND_POINTS, w / 2)
        box = (*(mid - half), *(mid + half))
    head = points[[NOSE, L_EYE, R_EYE, L_EAR, R_EAR]]
    off = np.maximum(np.abs(head[:, :2] - [x + w / 2, y + h / 2]) / [w, h] - 0.5, 0.0).max(axis=1)
    return points if ((head[:, 2] > SEEN) & (off <= _ON_FACE)).sum() >= 2 else None
