"""The mask of whatever is clicked on: SAM 2.1.

The model
---------
SAM 2.1 Tiny (Ravi and others, 2024; Meta, Apache-2.0), from `modelstore`'s pack "click".
Its encoder reads the whole photo once, for about a second, and its decoder then answers
each click from that in some 15 ms. The photo goes in stretched to 1024 by 1024 and shrunk
with every pixel counted, as its authors do: on nine clicks its masks then overlap theirs
by 0.97 at worst, and by 0.59 when it is shrunk by picking pixels.

Which of its answers
--------------------
A click on a shirt may mean the shirt, the person or the button, so it gives three masks,
the whole thing first, with its guess of how good each one is. The surest is taken, unless
it covers less than a hundredth of the frame: that was a patch of the thing clicked on, and
the whole is taken then. On 36 clicks on 28 photos that gave what was meant 34 times, and the
surest alone 29 times.

Clicks after the first correct the last mask, which is handed back with them. Clicks put
where the mask was most wrong brought it to an overlap of 0.92 with the thing after two
and 0.95 after six; the same clicks asked all at once, to 0.78 and 0.88.
"""
from __future__ import annotations

import threading
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image

from . import modelstore, onnxopts

PACK = "click"
SIZE = 1024                # the encoder's input, both ways
GRID = 256                 # and the masks'
_SMALL = 0.01              # of the frame: less than this is a patch of what was clicked on
_WHOLE = 0                 # which of the three is the whole thing
# What the decoder calls a point; every question ends with an empty one, as its authors'.
_ADD, _TAKE, _CORNER, _FAR_CORNER, _NONE = 1.0, 0.0, 2.0, 3.0, -1.0

_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)

_decoder: Any = None
_LOCK = threading.Lock()

Click = Sequence[float]    # x, y in fractions of the frame, and 1 for what is wanted or 0 for what is not
Box = Sequence[float]      # x0, y0, x1, y1


def is_ready() -> bool:
    return modelstore.is_ready(PACK)


def _file(i: int) -> str:
    pack = modelstore.PACKS[PACK]
    assert modelstore.is_ready(PACK), f"{pack.title}: the model is not downloaded"
    return str(pack.folder / pack.files[i].name)


def _answers() -> Any:
    global _decoder
    with _LOCK:
        if _decoder is None:
            _decoder = onnxopts.session(_file(1), log_severity=3, threads=4)
    return _decoder


def release() -> None:
    """Drop the loaded session, e.g. before the files are deleted."""
    global _decoder
    with _LOCK:
        _decoder = None


def read(rgb: np.ndarray) -> dict[str, np.ndarray]:
    """What the decoder needs of a photo, whole and as shot."""
    assert rgb.dtype == np.uint8 and rgb.ndim == 3, f"expected 8-bit RGB, got {rgb.dtype} {rgb.shape}"
    seen = np.asarray(Image.fromarray(rgb).resize((SIZE, SIZE), Image.Resampling.BILINEAR), np.float32) / 255.0
    fine, middle, whole = onnxopts.run_once(
        _file(0), {"image": ((seen - _MEAN) / _STD).transpose(2, 0, 1)[None]}, plain=True)
    return {"high_res_feats_0": fine, "high_res_feats_1": middle, "image_embed": whole}


def steps(clicks: Sequence[Click], box: Box | None) -> list[int]:
    """How many of the clicks each question asks with, in the order they are asked: the
    box by itself, then one click more at a time."""
    return list(range(0 if box is not None else 1, len(clicks) + 1))


def ask(seen: dict[str, np.ndarray], clicks: Sequence[Click], box: Box | None,
        last: np.ndarray | None) -> np.ndarray:
    """The mask of what `clicks` and `box` say, as logits on `GRID`, stretched as the photo
    was; `last` is the answer to the question before, None for the first."""
    assert clicks or box is not None, "nothing was clicked on"
    corners = [] if box is None else [(box[0], box[1], _CORNER), (box[2], box[3], _FAR_CORNER)]
    p = np.array([*corners, *((x, y, _ADD if want else _TAKE) for x, y, want in clicks), (0.0, 0.0, _NONE)], np.float32)
    masks, sure = _answers().run(None, {
        **seen, "point_coords": p[None, :, :2] * SIZE, "point_labels": p[None, :, 2],
        "mask_input": np.zeros((1, 1, GRID, GRID), np.float32) if last is None else last[None, None],
        "has_mask_input": np.array([0.0 if last is None else 1.0], np.float32)})
    best = int(np.argmax(sure[0]))
    if last is None and box is None and (masks[0, best] > 0).mean() < _SMALL:
        best = _WHOLE
    return masks[0, best].copy()


def alpha(logits: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """The mask on a grid of `size` (across, down), 0 to 1, for `edges.fit`: its edge is
    half a grid pixel wide. The outermost pixel all round goes by the next one in: the
    network calls the last row of a sky no sky, which left a light rim to a darkened one."""
    logits = np.pad(logits[1:-1, 1:-1], 1, mode="edge")
    return np.clip(cv2.resize(logits, size, interpolation=cv2.INTER_CUBIC) * 2.0 + 0.5, 0.0, 1.0)
