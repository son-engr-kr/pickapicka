"""Non-destructive photo grading: a small Lightroom-style edit pipeline.

An `edit` is a plain dict of scalar sliders, a master tone curve, and a list of
local-adjustment masks. `render` applies it to an RGB uint8 array; every field is
a no-op at its neutral value, so a neutral edit returns the input unchanged (the
same contract as `hdr.grade`).

Only numpy + OpenCV are used (both already required) — no scipy, no new heavy
dependency for the math. RAW decode helpers (rawpy) live in `raw.py` so this
module stays import-light and unit-testable without rawpy installed.

Design notes:
  - Work in float32 [0,1] internally; clip once at the end (`np.rint`, not a
    truncating cast, to avoid a systematic downward bias).
  - White balance, exposure, the four tone regions, global contrast and the
    master curve are all pointwise and per-channel, so they collapse into ONE
    256-entry lookup applied with `cv2.LUT` to the 8-bit source. That is the
    difference between ~340 ms and ~1 ms on a 2048 px frame, and it is exact.
    A mask grading an already-graded crop converts it back to 8 bits to take
    the same path; the round trip costs at most a level or two out of 255.
  - White balance runs before the tone LUT (correct the light before making
    luminance decisions); colour (vibrance/saturation) after tone; sharpen then
    vignette last.
  - Masks run after the global pass, each blending a locally graded copy through
    its alpha. Only the mask's bounding box is graded, and the alpha itself is
    built at a capped resolution, so cost stays flat in megapixels.
"""
from __future__ import annotations

import hashlib
import json
import math
import threading
from collections import OrderedDict
from collections.abc import Callable, Collection
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import cv2
import numpy as np

from . import film as film_mod
from . import grading as grading_mod
from . import healing as healing_mod
from . import lens as lens_mod
from . import lut as lut_mod
from . import portrait as portrait_mod
from . import rangemask as rangemask_mod
from . import redeye as redeye_mod
from . import reshape as reshape_mod
from . import segment as segment_mod
from . import sharpening as sharpening_mod
from . import skintone as skintone_mod
from . import sliders as sliders_mod
from . import srgb as srgb_mod
from . import tones as tones_mod
from . import transform as transform_mod
from . import watermark as watermark_mod
from .lensdata import LensData

# ----- schema -------------------------------------------------------------

# Every slider is neutral at 0; the curve is neutral as the identity diagonal.
DEFAULT_EDIT: dict[str, Any] = {
    "exposure": 0.0,   # EV stops
    "contrast": 0,
    "highlights": 0,
    "shadows": 0,
    "whites": 0,
    "blacks": 0,
    # Levels: the ends clipped, in 8-bit levels, then the midtones' gamma.
    "black_point": 0,  # 0..100: this many levels at the bottom go to black
    "white_point": 0,  # 0..100: this many levels at the top go to white
    "gamma": 0,        # midtones; +100 is a gamma of 2.0, -100 of 0.5
    "temp": 0,         # warm (+) / cool (-)
    "tint": 0,         # magenta (+) / green (-)
    "vibrance": 0,
    "saturation": 0,
    "clean": 0,        # 0..100: takes each colour's opposite out of it; see _apply_clean
    "clarity": 0,
    "texture": 0,      # fine detail; - smooths skin, + finds pores and fabric
    "dehaze": 0,       # - puts atmosphere back, + cuts through it
    "denoise": 0,      # 0..100 (one-sided); the one stage judged at 1:1
    # 0..100: how much of a RAW's noise the network took out is left out. Not a
    # stage of the grade: it is which frame the grade starts from, so the caller
    # applies it (see the denoise module) and `render` is handed the result.
    "ai_denoise": 0,
    # Sharpening, four sliders. `sharpen` keeps its name and its 0..100 meaning
    # so an edit saved before the other three existed loads with its number in
    # the same place; see the note above _apply_sharpen about what did change.
    "sharpen": 0,           # amount, 0..100 (one-sided)
    "sharpen_radius": 50,   # 0.5..3.0 px of detail scale; neutral at the middle
    "sharpen_detail": 25,   # how much of the finest structure is admitted
    "sharpen_masking": 0,   # confine it to edges; 0 sharpens everything
    "blur": 0,         # defocus / bokeh, 0..100
    "motion": 0,       # directional blur amount, 0..100
    "motion_angle": 0, # its direction in degrees
    "glow": 0,         # highlight bloom, 0..100
    "burn": 0,         # a light leak where the layer is, 0..100; see _apply_burn
    "burn_color": 0,   # its colour: -100 stays red, +100 runs to yellow
    # The whole photo's leak, drawn by these (see _burn_leak); a layer has none.
    "burn_x": 85, "burn_y": 50, "burn_size": 40, "burn_length": 70,
    "burn_angle": 0, "burn_soft": 50, "burn_ragged": 40, "burn_shape": 0,
    "pixelate": 0,     # mosaic block size, 0..100
    "vignette": 0,
    "tilt": 0.0,       # straighten, degrees; + levels a horizon drooping right
    "crop": None,      # {x, y, w, h} of the straightened frame; see "geometry"
    # Optics, before everything else; see "optics" below.
    "lens": None,      # distortion, chromatic aberration, lens vignetting
    "transform": None, # perspective (keystone) and Upright
    "curve": [[0.0, 0.0], [1.0, 1.0]],
    # Per-channel point curves, applied after the master one. See CURVE_KEYS.
    "curve_r": [[0.0, 0.0], [1.0, 1.0]],
    "curve_g": [[0.0, 0.0], [1.0, 1.0]],
    "curve_b": [[0.0, 0.0], [1.0, 1.0]],
    "hsl": None,       # colour mixer; see the "colour mixer" section below
    "points": None,    # the mixer's own picked colours; see normalize_points
    "grading": None,   # three-way colour wheels; see the grading module
    # Repairs, applied before anything tonal. See `_repair`.
    "healing": None,   # heal / clone / spot; see the healing module
    "redeye": None,    # red-eye and pet-eye; see the redeye module
    # A colour look (a .cube or a fitted colour match) under the sliders; see
    # "looks" below. Stored as a reference, {key, name, amount}.
    "lut": None,
    # Retouching per face, skin and shape; see the portrait and reshape modules.
    "portrait": None,
    "masks": [],       # local adjustments; see the "masks" section below
    "film": None,      # film emulation chain; see the film module
    "watermark": None, # signature / shooting info; see the watermark module
}

# (min, max) clamp for each scalar. Exposure is in stops to a hundredth; the
# rest hold tenths (see `_tenth`). Exposure's slider shows +-4; a typed value
# may go to +-5, the range Lightroom gives a raw.
_RANGES: dict[str, tuple[float, float]] = {
    "exposure": (-5.0, 5.0),
    "contrast": (-100, 100),
    "highlights": (-100, 100),
    "shadows": (-100, 100),
    "whites": (-100, 100),
    "blacks": (-100, 100),
    "black_point": (0, 100),
    "white_point": (0, 100),
    "gamma": (-100, 100),
    "temp": (-100, 100),
    "tint": (-100, 100),
    "vibrance": (-100, 100),
    "saturation": (-100, 100),
    "clean": (0, 100),
    "clarity": (-100, 100),
    "texture": (-100, 100),
    "dehaze": (-100, 100),
    "denoise": (0, 100),
    "ai_denoise": (0, 100),
    "sharpen": (0, 100),
    "sharpen_radius": (0, 100),
    "sharpen_detail": (0, 100),
    "sharpen_masking": (0, 100),
    "blur": (0, 100),
    "motion": (0, 100),
    "motion_angle": (-180, 180),
    "glow": (0, 100),
    "burn": (0, 100),
    "burn_color": (-100, 100),
    "burn_x": (0, 100), "burn_y": (0, 100), "burn_size": (0, 100), "burn_length": (0, 100),
    "burn_angle": (-90, 90), "burn_soft": (0, 100), "burn_ragged": (0, 100),
    "burn_shape": (0, 100),
    "pixelate": (0, 100),
    "vignette": (-100, 100),
    "tilt": (-45.0, 45.0),
}

# Kept out of the rounding to tenths in `normalize`: a hundredth of a stop and
# of a degree are both still visible.
_FLOAT_KEYS = frozenset({"exposure", "tilt"})


_tenth = sliders_mod.tenth   # see the sliders module


# Process versions, as Lightroom has them: the maths an edit was made with.
# An edit saved before version 2 carries no `pv` and renders exactly as it was
# made; a new edit is made at PROCESS_VERSION, and `upgrade` moves an old one
# across. What version 2 changed:
#   - exposure is in stops of light (process 1 doubled the gamma-encoded value
#     per unit, about 2.2 stops at mid grey);
#   - colour-mixer luminance multiplies the light, weighted by chroma, where
#     process 1 pushed towards white or black by a fixed fraction and so moved
#     dark, nearly grey pixels most (see `_apply_hsl`).
# What version 3 changed, all in the film chain (see the film module):
#   - grain has three crystal sizes and a grain per dye layer, where it was one
#     size and grey; its strength peaks where `grain_tone` says, and it keeps
#     off a face's skin by `grain_skin` (the render needs the faces for that);
#   - halation takes a colour and a threshold, and its strength goes on past
#     the old ceiling to a burnt-in bleed.
# What version 4 changed, all in the basic tone sliders (see the tones module):
#   - a RAW is rendered from everything its file holds, not from an 8-bit decode
#     cut off at white, and what is past white is cut off after the tone, as a
#     camera would;
#   - Highlights and Shadows work on areas, where they were a curve;
#   - Contrast, Whites and Blacks end at white and black, where Contrast cut both
#     off, and Whites at -100 and Blacks at +100 turned the tones there over.
# And one before them:
#   - a RAW is corrected with what its file says of its lens, unless the edit says
#     not to (`uses_lens_data`), and lens corrections resample once, with a cubic
#     filter (`lens.correct`).
PROCESS_VERSION = 4


def process_version(e: dict[str, Any]) -> int:
    return e.get("pv", 1)


# sRGB's transfer function (IEC 61966-2-1), for the stages that work on light.
_srgb_to_linear = srgb_mod.to_linear
_linear_to_srgb = srgb_mod.from_linear

_EPS = 1e-4
_LUT_N = 1024  # tone-LUT sample count

# The master curve and the three per-channel ones. All four are the same shape —
# a list of monotone control points — and all four fold into the single
# per-channel lookup that `_wb_tone_lut` builds, so a channel curve costs nothing
# at render time beyond the table it is baked into. The master runs first: it
# says how bright a tone is, and the channel curves then say what colour it takes
# there, which is the order that makes a split-toned shadow behave.
CURVE_KEYS: tuple[str, ...] = ("curve", "curve_r", "curve_g", "curve_b")
_CHANNEL_CURVES: tuple[str, ...] = ("curve_r", "curve_g", "curve_b")

# (x0, y0, w, h) in normalized frame coordinates. Anything other than this means
# the array being graded is a window onto a larger photo — see `render`.
FULL_ROI = (0.0, 0.0, 1.0, 1.0)


# ----- geometry: straighten and crop --------------------------------------
#
# Two settings, applied in this order and before anything tonal:
#
#   tilt   degrees to turn the frame by. The result is cut back to the largest
#          rectangle of the original aspect that still lies inside the turned
#          image, so straightening never leaves blank corners and never has to
#          invent pixels at the edges.
#   crop   {x, y, w, h} in normalized coordinates *of the straightened frame*,
#          so a crop keeps meaning if the tilt is nudged afterwards.
#
# Everything downstream — masks, the vignette, frame-relative effects, the
# watermark — then treats the cropped result as the whole photo. That is what
# keeps one code path serving the thumbnail, the fit preview, a 1:1 window and
# the export: geometry decides what the frame *is*, and the rest of the pipeline
# only ever sees a frame.

MIN_CROP = 0.02   # keep a crop big enough to still be a picture


def normalize_crop(raw: Any) -> dict[str, float] | None:
    """Clamp a crop to the frame, or None when it selects everything (which is
    not a crop at all and must not make an edit look non-neutral)."""
    if not isinstance(raw, dict):
        return None
    try:
        x, y = float(raw.get("x", 0.0)), float(raw.get("y", 0.0))
        w, h = float(raw.get("w", 1.0)), float(raw.get("h", 1.0))
    except (TypeError, ValueError):
        return None
    w = min(1.0, max(MIN_CROP, w))
    h = min(1.0, max(MIN_CROP, h))
    x = min(1.0 - w, max(0.0, x))
    y = min(1.0 - h, max(0.0, y))
    if w > 1.0 - _EPS and h > 1.0 - _EPS:
        return None
    return {"x": x, "y": y, "w": w, "h": h}


def _tilt_scale(w: float, h: float, deg: float) -> float:
    """How much of a `w`x`h` frame survives a turn of `deg`, as a fraction of
    each side, if the result must keep the aspect and hold no blank corner.

    A `w*t` x `h*t` rectangle sits inside the turned frame when both of its
    half-extents, measured back in the frame's own axes, still fit:
        t*(w*cos + h*sin) <= w   and   t*(w*sin + h*cos) <= h
    """
    c, s = abs(math.cos(math.radians(deg))), abs(math.sin(math.radians(deg)))
    return min(w / (w * c + h * s), h / (w * s + h * c))


def geometry_is_neutral(edit: dict[str, Any] | None) -> bool:
    """True when the frame comes out the same shape and size it went in."""
    e = normalize(edit)
    return abs(e["tilt"]) < _EPS and e["crop"] is None


def geometry_matrix(w: int, h: int,
                    edit: dict[str, Any] | None) -> tuple[np.ndarray, tuple[int, int]]:
    """The 2x3 affine taking a pixel of the original frame to its place in the
    straightened, cropped one, plus that frame's size.

    Everything geometric is derived from this one function — the whole-frame
    path, the windowed path, and the transform the client is told about — so the
    three cannot drift apart.
    """
    e = normalize(edit)
    m = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    ow, oh = int(w), int(h)
    if abs(e["tilt"]) >= _EPS:
        m = np.asarray(cv2.getRotationMatrix2D((w / 2.0, h / 2.0), e["tilt"], 1.0))
        t = _tilt_scale(w, h, e["tilt"])
        ow, oh = max(1, int(round(w * t))), max(1, int(round(h * t)))
        m = m.copy()
        m[0, 2] -= (w - ow) // 2
        m[1, 2] -= (h - oh) // 2
    crop = e["crop"]
    if crop is not None:
        cw = max(1, int(round(ow * crop["w"])))
        ch = max(1, int(round(oh * crop["h"])))
        cx = min(int(round(ow * crop["x"])), ow - cw)
        cy = min(int(round(oh * crop["y"])), oh - ch)
        m = m.copy()
        m[0, 2] -= cx
        m[1, 2] -= cy
        ow, oh = cw, ch
    return m, (ow, oh)


def geometry_size(w: int, h: int, edit: dict[str, Any] | None) -> tuple[int, int]:
    """What the geometry stage will return for a `w`x`h` frame, without touching
    a pixel. The client lays the view out from this before the render lands."""
    return geometry_matrix(w, h, edit)[1]


def _is_translation(m: np.ndarray) -> bool:
    """True when the affine only shifts — a crop with no straightening, which can
    be taken as a slice instead of resampled."""
    return bool(np.allclose(m[:, :2], np.eye(2), atol=1e-9))


def apply_geometry(rgb: np.ndarray, edit: dict[str, Any] | None) -> np.ndarray:
    """Straighten and crop `rgb`, which must be a whole frame."""
    e = normalize(edit)
    if geometry_is_neutral(e):
        return rgb
    h, w = rgb.shape[:2]
    m, (ow, oh) = geometry_matrix(w, h, e)
    if _is_translation(m):
        x0, y0 = int(round(-m[0, 2])), int(round(-m[1, 2]))
        return np.ascontiguousarray(rgb[y0:y0 + oh, x0:x0 + ow])
    return cv2.warpAffine(rgb, m, (ow, oh), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def geometry_source_box(w: int, h: int, edit: dict[str, Any] | None,
                        window: tuple[int, int, int, int],
                        pad: int = 0) -> tuple[int, int, int, int]:
    """Which axis-aligned patch of the *original* frame is needed to fill
    `window` (x, y, w, h, in output pixels) of the geometry-applied frame.

    This is what lets the 1:1 view grade in original coordinates without grading
    the whole frame: only the pixels the window can see, plus `pad` for the
    effects that reach into their neighbourhood.
    """
    m, _ = geometry_matrix(w, h, edit)
    inv = np.asarray(cv2.invertAffineTransform(m))
    wx, wy, ww, wh = window
    corners = np.array([[wx, wy], [wx + ww, wy], [wx, wy + wh], [wx + ww, wy + wh]],
                       dtype=np.float64)
    src = corners @ inv[:, :2].T + inv[:, 2]
    x0 = max(0, int(np.floor(src[:, 0].min())) - pad)
    y0 = max(0, int(np.floor(src[:, 1].min())) - pad)
    x1 = min(w, int(np.ceil(src[:, 0].max())) + pad)
    y1 = min(h, int(np.ceil(src[:, 1].max())) + pad)
    return x0, y0, max(1, x1 - x0), max(1, y1 - y0)


def geometry_window(patch: np.ndarray, patch_box: tuple[int, int, int, int],
                    w: int, h: int, edit: dict[str, Any] | None,
                    window: tuple[int, int, int, int]) -> np.ndarray:
    """Place an already-graded patch of the original frame into `window` of the
    geometry-applied frame. The counterpart of `geometry_source_box`."""
    m, _ = geometry_matrix(w, h, edit)
    bx, by = patch_box[0], patch_box[1]
    wx, wy, ww, wh = window
    a = m[:, :2]
    t = m[:, 2] + a @ np.array([float(bx), float(by)]) - np.array([float(wx), float(wy)])
    mm = np.hstack([a, t.reshape(2, 1)])
    if _is_translation(mm):
        x0, y0 = int(round(-mm[0, 2])), int(round(-mm[1, 2]))
        return np.ascontiguousarray(patch[y0:y0 + wh, x0:x0 + ww])
    return cv2.warpAffine(patch, mm, (ww, wh), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def geometry_norm_matrix(w: int, h: int,
                         edit: dict[str, Any] | None) -> list[float]:
    """`geometry_matrix` expressed in normalized coordinates: it takes a point
    given as a fraction of the *original* frame to the same point as a fraction
    of the output frame. Six numbers, row-major.

    The editor draws mask guides with it. Masks are positioned against the
    original frame, so once a crop is on, a guide drawn straight onto the
    cropped preview would sit somewhere else entirely.
    """
    m, (ow, oh) = geometry_matrix(w, h, edit)
    return [m[0, 0] * w / ow, m[0, 1] * h / ow, m[0, 2] / ow,
            m[1, 0] * w / oh, m[1, 1] * h / oh, m[1, 2] / oh]


# ----- mask schema (local adjustments) ------------------------------------
#
# A mask is a shape plus its own slider set: `render` grades the whole frame
# with the global sliders, then blends a locally graded copy through the mask's
# alpha. Geometry is stored in normalized [0,1] image coordinates (x is a
# fraction of the width, y of the height) so one mask means the same framing on
# a thumbnail, on the editor preview and on the full-resolution export.
#
#   radial  ellipse: cx, cy, rx, ry, angle (degrees, applied in normalized space)
#   linear  gradient: full strength at (x1,y1), fading to nothing at (x2,y2)
#   brush   freehand strokes: [{radius, erase, points: [[x, y], ...]}, ...]
#
# Common to all three: `feather` softens the edge, `amount` scales the whole
# effect, `invert` flips inside/outside.
#
# A mask may also stack more shapes onto its own, Lightroom's mask components:
#
#   parts   [{op, type, invert, feather, ...that shape's geometry}, ...]
#
# `op` says how a part meets everything above it: "add" is the union (the
# larger alpha), "subtract" takes it out (a * (1 - b)), "intersect" keeps only
# the overlap (a * b). Each part has its own feather and its own invert, so
# "the subject, minus a brushed-out hand" and "a gradient, only over the sky"
# are one mask with one set of sliders. A part may be a range too, which is
# how the editor narrows a mask to some tones now: an intersected range part
# at the end of the stack does exactly what the mask-level refinement does,
# and that refinement is still read, for edits made before parts existed.
#
# The order of a mask's alpha, then: its own shape, inverted if asked; each part
# in turn, combined by its op; the range refinement; the amount.

MASK_TYPES = ("radial", "linear", "brush", "auto", "range", "object", "depth")
PART_TYPES = MASK_TYPES
FOUND_TYPES = ("object", "depth")   # drawn by a model and fitted to the photo's edges
PART_OPS = ("add", "subtract", "intersect")
PART_MAX = 8               # parts stacked onto one mask

# An "auto" mask is the odd one out and the difference is worth stating up front.
# The other three are pure functions of geometry, which is why their alpha can be
# cached on the numbers that describe them. An automatic mask is a function of
# the *pixels*, and of two specific sets of pixels: the WHOLE frame, because a
# segmenter shown only a 1:1 window would find a different subject than the fit
# preview found, and the ORIGINAL frame, because a mask derived from graded
# pixels would crawl every time a slider moved.
#
# Neither of those is available where alphas are built — a window render only
# ever holds a window, already graded. So the field arrives from outside:
# `segment` computes it from the original whole frame, the caller caches it per
# photo, and everything here does is crop the window out and scale it. That also
# keeps onnxruntime out of this module's import path and leaves it testable
# without the model present.
#
# An "object" mask (whatever was clicked on, or has a box round it) and a "depth"
# mask (whatever lies between two distances) are automatic in the same way, and
# come in the same dict, each under a name of its own (`field_key`).
#
# A field that comes as bytes has had its edges fitted to the photo's (edges.py), and
# they are as fine as the preview it was found on, so a mask that holds one is built on
# a finer grid. Objects and distances always do, and the groups from process 4 on;
# before that a group's field is the model's own probability, as floats.
#
# A "range" mask, and the range refinement any mask may carry, are the third
# kind of thing: also derived from the pixels, but cheaply and with pure numpy,
# so they are computed here from a whole-frame array the caller hands over as
# `src`. Two mechanisms rather than one, and the line between them is whether a
# model and a per-photo cache are involved.
#
# Both share one rule, and it is the important one: the selection is measured on
# the WHOLE frame at one fixed grid, never on the window being rendered. Measure
# a luminance range on a 1:1 window and it would select a different set of tones
# than the fit preview did, because the window's own histogram is not the
# frame's — and the slider was tuned against the preview.

# What a mask (a layer) may carry: every part of the grade, so a layer can do
# anything the whole photo can, only in its place. The sliders here; the
# curves, the colour mixer, the wheels, a look and film in LOCAL_STRUCT_KEYS.
# What stays with the photo has a reason to: the geometry (straighten, crop,
# lens, perspective) moves the whole frame, the repairs and the portrait
# retouching are already placed where they act, and the watermark is a stamp
# on the frame. The mixer and the curves used to be the photo's alone, as
# statements about a colour or a tone everywhere; that left no way to turn one
# colour or reshape one tonal range in one place.
LOCAL_KEYS: tuple[str, ...] = (
    "exposure", "contrast", "highlights", "shadows", "whites", "blacks",
    "black_point", "white_point", "gamma",
    "temp", "tint", "vibrance", "saturation", "clean", "clarity", "texture",
    "dehaze", "denoise", "sharpen", "sharpen_radius", "sharpen_detail",
    "sharpen_masking",
    "blur", "motion", "motion_angle", "glow", "burn", "burn_color", "pixelate", "vignette",
)
LOCAL_STRUCT_KEYS: tuple[str, ...] = CURVE_KEYS + ("hsl", "points", "grading", "lut", "film")

# Keys that describe *how* an effect looks rather than how much of it there is —
# on their own they change nothing, so they do not make a mask "active".
_MODIFIER_KEYS = frozenset({"motion_angle", "sharpen_radius", "sharpen_detail",
                            "sharpen_masking", "burn_color", "burn_x", "burn_y",
                            "burn_size", "burn_length", "burn_angle", "burn_soft",
                            "burn_ragged", "burn_shape"})

MASK_MAX = 16              # masks per photo
STROKE_MAX = 400           # brush strokes per mask
STROKE_POINTS_MAX = 4000   # points per stroke
_MASK_WORK_EDGE = 1024     # long edge the alpha map is built at, then upscaled
_FITTED_WORK_EDGE = 2048   # and of a mask with a fitted edge in it: as fine as those come
CLICKS_MAX = 64            # places clicked on per object
_BOX_LEAST = 0.004         # of the frame: a smaller box round something is a slip of the hand
_DEPTH_LEAST = 1.0         # a range of distances is no thinner
_BRUSH_RADIUS_RANGE = (0.002, 0.5)  # as a fraction of the image width


def _default_mask(kind: str) -> dict[str, Any]:
    """A neutral mask of `kind`, centred and sized for a sane first drag."""
    m: dict[str, Any] = {
        "type": kind,
        "name": "",
        "enabled": True,
        "invert": False,
        "feather": 50,
        "amount": 100,
        "adj": _neutral_adj(),
        "range_luma": None,
        "range_color": None,
        "parts": [],
    }
    m.update(_default_shape(kind))
    return m


def _default_shape(kind: str) -> dict[str, Any]:
    """A drawn or automatic shape's feather and geometry, centred and sized for a
    sane first drag. Shared by a mask's own shape and the parts stacked on it."""
    if kind == "radial":
        return dict(feather=50, cx=0.5, cy=0.5, rx=0.25, ry=0.25, angle=0.0)
    if kind == "linear":
        return dict(feather=100, x1=0.5, y1=0.15, x2=0.5, y2=0.55)
    if kind == "auto":
        # Feather starts at zero here, unlike the drawn kinds: the model's own
        # edge is already soft in the right places (half-covered hair comes out
        # near 0.5), and blurring that by default would throw the good edge away.
        return dict(feather=0, group="subject")
    if kind == "range":
        # Nothing but the range selection: "everything that looks like this",
        # with no shape at all. A mask of this kind keeps its range in the same
        # two fields every mask has for a refinement.
        return dict(feather=0, range_luma=None, range_color=None)
    if kind == "object":
        return dict(feather=0, clicks=[], box=None)
    if kind == "depth":
        # The feather is over distance here, not across the picture: how far past
        # its ends the range fades out.
        return dict(feather=20, near=0.0, far=50.0)
    assert kind == "brush", f"no shape for mask type {kind!r}"
    return dict(feather=50, strokes=[])


def _default_part(kind: str, op: str) -> dict[str, Any]:
    """A neutral part of `kind`, stacked onto a mask by `op`."""
    return {"op": op, "type": kind, "invert": False, **_default_shape(kind)}


def _fnum(raw: Any, lo: float, hi: float, fallback: float) -> float:
    try:
        return min(hi, max(lo, float(raw)))
    except (TypeError, ValueError):
        return fallback


def _neutral_adj() -> dict[str, Any]:
    """A mask's adjustments at their neutral values. Not all of those are zero
    (`sharpen_radius` is neutral at its midpoint, a curve is the diagonal), so
    this reads them off DEFAULT_EDIT rather than assuming."""
    out = {k: DEFAULT_EDIT[k] for k in LOCAL_KEYS}
    for key in LOCAL_STRUCT_KEYS:
        out[key] = [list(p) for p in DEFAULT_EDIT[key]] if key in CURVE_KEYS else None
    return out


# How each of a layer's structured adjustments is cleaned: as the photo's own.
_STRUCT_NORMALIZERS: dict[str, Callable[[Any], Any]] = {
    **{k: (lambda raw: _clean_curve(raw)) for k in CURVE_KEYS},
    "hsl": lambda raw: normalize_hsl(raw),
    "points": lambda raw: normalize_points(raw),
    "grading": lambda raw: grading_mod.normalize(raw),
    "lut": lambda raw: normalize_lut_ref(raw),
    "film": lambda raw: film_mod.normalize(raw),
}


def _normalize_adj(raw: Any) -> dict[str, Any]:
    """Clamp a mask's adjustments, the sliders to their ranges and the rest as
    the photo's are (missing keys stay neutral)."""
    out: dict[str, Any] = _neutral_adj()
    if not isinstance(raw, dict):
        return out
    for key in LOCAL_KEYS:
        if raw.get(key) is None:
            continue
        lo, hi = _RANGES[key]
        val = _fnum(raw[key], lo, hi, 0.0)
        out[key] = val if key == "exposure" else _tenth(val)
    for key in LOCAL_STRUCT_KEYS:
        if raw.get(key) is not None:
            out[key] = _STRUCT_NORMALIZERS[key](raw[key])
    return out


# Strokes already normalized, by the identity of the list they came from.
# Every draft of a brush stroke carries every point painted so far, and one
# preview request normalizes its edit a dozen times over (render, the optics
# key, the analyses, the frame headers): at 36 000 points that was 15 ms a
# time. The list is held by its entry, so its id cannot be reused while the
# entry lives, and a normalized list maps to itself, so normalizing a
# normalized edit is free. Both are shared: treat them as read-only. Each list
# takes two entries (what it came from, and itself), and a brush part has a
# list of its own, so this holds a dozen of them.
_STROKES_MEMO: "OrderedDict[int, tuple[Any, list[dict[str, Any]]]]" = OrderedDict()
_STROKES_MEMO_MAX = 24
_STROKES_LOCK = threading.Lock()


def _normalize_strokes(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, (list, tuple)):
        return []
    with _STROKES_LOCK:
        hit = _STROKES_MEMO.get(id(raw))
        if hit is not None and hit[0] is raw:
            _STROKES_MEMO.move_to_end(id(raw))
            return hit[1]
    out = _clean_strokes(raw)
    with _STROKES_LOCK:
        _STROKES_MEMO[id(raw)] = (raw, out)
        _STROKES_MEMO[id(out)] = (out, out)
        while len(_STROKES_MEMO) > _STROKES_MEMO_MAX:
            _STROKES_MEMO.popitem(last=False)
    return out


def _clean_strokes(raw: list[Any] | tuple[Any, ...]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in raw[:STROKE_MAX]:
        if not isinstance(item, dict):
            continue
        pts: list[list[float]] = []
        for p in (item.get("points") or [])[:STROKE_POINTS_MAX]:
            if isinstance(p, (list, tuple)) and len(p) == 2:
                pts.append([_fnum(p[0], -1.0, 2.0, 0.0), _fnum(p[1], -1.0, 2.0, 0.0)])
        if not pts:
            continue
        rlo, rhi = _BRUSH_RADIUS_RANGE
        out.append({
            "radius": _fnum(item.get("radius"), rlo, rhi, 0.05),
            "erase": bool(item.get("erase")),
            "points": pts,
        })
    return out


def normalize_mask(raw: Any) -> dict[str, Any] | None:
    """Coerce one mask dict into the canonical shape, or None when it is not a
    usable mask (unknown type, degenerate geometry, no brush strokes)."""
    if not isinstance(raw, dict):
        return None
    kind = raw.get("type")
    if kind not in MASK_TYPES:
        return None
    m = _default_mask(kind)
    name = raw.get("name")
    m["name"] = str(name)[:40] if isinstance(name, str) else ""
    # Which preset put the layer here (see presets.apply), so applying that
    # preset again replaces it. Present only when set: an untagged mask
    # normalizes, and hashes, as it did before tags existed.
    tag = raw.get("preset")
    if isinstance(tag, str) and 0 < len(tag) <= 32 and tag.replace("-", "").replace("_", "").isalnum():
        m["preset"] = tag
    m["enabled"] = bool(raw.get("enabled", True))
    m["invert"] = bool(raw.get("invert", False))
    m["feather"] = _tenth(_fnum(raw.get("feather"), 0, 100, m["feather"]))
    m["amount"] = _tenth(_fnum(raw.get("amount"), 0, 100, 100))
    m["adj"] = _normalize_adj(raw.get("adj"))
    # Available on every kind, including "auto": "the subject, but only its
    # highlights" is one mask, and it is the reason this is a refinement rather
    # than a mask type of its own.
    m["range_luma"] = rangemask_mod.normalize_luma(raw.get("range_luma"))
    m["range_color"] = rangemask_mod.normalize_color(raw.get("range_color"))
    # A part that is not usable is dropped and the mask kept: a brush part with
    # nothing painted yet is the normal state of one just added.
    raw_parts = raw.get("parts")
    if isinstance(raw_parts, (list, tuple)):
        parts = (_normalize_part(p) for p in raw_parts[:PART_MAX])
        m["parts"] = [p for p in parts if p is not None]

    return m if _normalize_shape(m, raw, kind) else None


def _normalize_part(raw: Any) -> dict[str, Any] | None:
    """Coerce one stacked part, or None when it is not usable (unknown type or
    op, or a shape that selects nothing)."""
    if not isinstance(raw, dict):
        return None
    kind, op = raw.get("type"), raw.get("op")
    if kind not in PART_TYPES or op not in PART_OPS:
        return None
    p = _default_part(kind, op)
    p["invert"] = bool(raw.get("invert", False))
    p["feather"] = _tenth(_fnum(raw.get("feather"), 0, 100, p["feather"]))
    return p if _normalize_shape(p, raw, kind) else None


def _normalize_shape(out: dict[str, Any], raw: dict[str, Any], kind: str) -> bool:
    """Read a shape's geometry from `raw` into `out`. False when the shape
    selects nothing, which makes the mask or the part holding it unusable."""
    if kind == "radial":
        # Centres may sit off-frame (a corner ellipse), radii must stay positive.
        out["cx"] = _fnum(raw.get("cx"), -1.0, 2.0, 0.5)
        out["cy"] = _fnum(raw.get("cy"), -1.0, 2.0, 0.5)
        out["rx"] = _fnum(raw.get("rx"), 0.005, 3.0, 0.25)
        out["ry"] = _fnum(raw.get("ry"), 0.005, 3.0, 0.25)
        out["angle"] = _fnum(raw.get("angle"), -180.0, 180.0, 0.0)
    elif kind == "linear":
        out["x1"] = _fnum(raw.get("x1"), -1.0, 2.0, 0.5)
        out["y1"] = _fnum(raw.get("y1"), -1.0, 2.0, 0.15)
        out["x2"] = _fnum(raw.get("x2"), -1.0, 2.0, 0.5)
        out["y2"] = _fnum(raw.get("y2"), -1.0, 2.0, 0.55)
        if abs(out["x2"] - out["x1"]) < 1e-4 and abs(out["y2"] - out["y1"]) < 1e-4:
            return False  # zero-length gradient has no direction
    elif kind == "auto":
        group = raw.get("group")
        if group not in segment_mod.CLASS_GROUPS:
            return False  # a group the model cannot produce selects nothing
        out["group"] = group
    elif kind == "brush":
        out["strokes"] = _normalize_strokes(raw.get("strokes"))
        if not out["strokes"]:
            return False
    elif kind == "range":
        out["range_luma"] = rangemask_mod.normalize_luma(raw.get("range_luma"))
        out["range_color"] = rangemask_mod.normalize_color(raw.get("range_color"))
        if out["range_luma"] is None and out["range_color"] is None:
            return False  # a range that selects every tone is no shape
    elif kind == "object":
        out["clicks"], out["box"] = _normalize_clicks(raw.get("clicks")), _normalize_box(raw.get("box"))
        if out["box"] is None:
            wanted = [c for c in out["clicks"] if c[2]]
            if not wanted:
                return False  # nothing says what the object is
            # The first question has to name it; what it is not corrects that.
            out["clicks"] = [wanted[0], *(c for c in out["clicks"] if c is not wanted[0])]
    elif kind == "depth":
        near, far = (_tenth(_fnum(raw.get(k), 0.0, 100.0, out[k])) for k in ("near", "far"))
        near, far = min(near, far), max(near, far)
        out["near"] = min(near, 100.0 - _DEPTH_LEAST)
        out["far"] = max(far, out["near"] + _DEPTH_LEAST)
        if out["near"] <= 0 and out["far"] >= 100:
            return False  # every distance is no selection
    else:
        raise AssertionError(f"unhandled mask type {kind!r}")
    return True


def _normalize_clicks(raw: Any) -> list[list[float]]:
    """Where an object was clicked, in the order it was: x and y as fractions of the
    frame, and 1 for what is wanted or 0 for what is not."""
    if not isinstance(raw, (list, tuple)):
        return []
    return [[_fnum(c[0], 0.0, 1.0, 0.5), _fnum(c[1], 0.0, 1.0, 0.5), 1 if c[2] else 0]
            for c in raw[:CLICKS_MAX] if isinstance(c, (list, tuple)) and len(c) == 3]


def _normalize_box(raw: Any) -> list[float] | None:
    """A box round an object, x0, y0, x1, y1 as fractions of the frame."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    x0, y0, x1, y1 = (_fnum(v, 0.0, 1.0, 0.0) for v in raw)
    x0, x1, y0, y1 = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
    return [x0, y0, x1, y1] if min(x1 - x0, y1 - y0) >= _BOX_LEAST else None


def mask_shapes(mask: dict[str, Any]) -> list[dict[str, Any]]:
    """A normalized mask's own shape followed by its parts, in stacking order."""
    return [mask, *mask["parts"]]


def mask_reads_ranges(mask: dict[str, Any]) -> bool:
    """Whether a normalized mask selects by tone anywhere: as its own shape, as
    a refinement or in a part. Each needs the whole ungraded frame (`src`)."""
    return any(s["range_luma"] is not None or s["range_color"] is not None
               for s in mask_shapes(mask) if s is mask or s["type"] == "range")


def auto_groups(edit: dict[str, Any] | None) -> set[str]:
    """Every segmentation group a render of `edit` reads from `auto`: its
    active masks', and the body skin when the portrait panel holds skin tones."""
    e = normalize(edit)
    groups = {g for m in e["masks"] if mask_is_active(m) for g in mask_groups(m)}
    if not portrait_mod.skin_tone_is_neutral(e["portrait"]) and not _colour_is_neutral(e):
        groups.add("body")
    return groups


def field_key(shape: dict[str, Any]) -> str:
    """The name in `auto` of the field a shape is read from: its group's, or one that says
    all there is to say about an object or a range of distances."""
    if shape["type"] == "auto":
        return shape["group"]
    if shape["type"] == "object":
        said = json.dumps([shape["clicks"], shape["box"]], separators=(",", ":"))
        return "object:" + hashlib.blake2b(said.encode(), digest_size=12).hexdigest()
    assert shape["type"] == "depth", f"a {shape['type']} shape is drawn, not found"
    return f"depth:{shape['near']:g}:{shape['far']:g}:{shape['feather']:g}"


def found_shapes(edit: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    """The objects and the ranges of distances a render of `edit` reads from `auto`, by
    `field_key`."""
    return {field_key(s): s for m in normalize(edit)["masks"] if mask_is_active(m)
            for s in mask_shapes(m) if s["type"] in FOUND_TYPES}


def without_found(edit: dict[str, Any], kinds: Collection[str]) -> dict[str, Any]:
    """`edit` without the layers that hold a shape of `kinds`: what can be shown of it
    where the model that finds them is not there."""
    masks = normalize(edit)["masks"]
    left = [m for m in masks if not (mask_is_active(m) and any(s["type"] in kinds for s in mask_shapes(m)))]
    return edit if len(left) == len(masks) else {**edit, "masks": left}


def _holds_skin(film: dict[str, Any] | None, pv: int) -> bool:
    return (pv >= 3 and not film_mod.is_neutral(film)
            and film["grain"] > 0 and film["grain_skin"] > 0)


def _film_holds_skin(e: dict[str, Any]) -> bool:
    """Whether a normalized edit's film, the photo's or a layer's, keeps its
    grain off skin, which needs the faces."""
    pv = process_version(e)
    return _holds_skin(e["film"], pv) or any(
        _holds_skin(m["adj"]["film"], pv) for m in e["masks"] if mask_is_active(m))


def reads_faces(edit: dict[str, Any] | None) -> bool:
    """Whether a render of `edit` needs the caller's `portrait.analyze` faces:
    for the portrait panel, or for film grain that keeps off skin."""
    e = normalize(edit)
    return e["portrait"] is not None or _film_holds_skin(e)


def mask_groups(mask: dict[str, Any]) -> set[str]:
    """The segmentation groups a normalized mask reads, from its own shape and
    its parts: what the caller has to supply as `auto` fields to render it."""
    return {s["group"] for s in mask_shapes(mask) if s["type"] == "auto"}


def _adj_is_neutral(adj: dict[str, Any]) -> bool:
    """True when a mask's sliders would leave its pixels alone.

    Measured against DEFAULT_EDIT rather than against zero: `sharpen_radius` is
    neutral at its midpoint, so a mask holding the default 50 there is doing
    nothing and must not count as active. The modifier keys are excluded anyway
    — they describe how an effect looks, not whether one was asked for — but
    reading the neutral off DEFAULT_EDIT is what keeps this correct the next time
    a slider arrives whose neutral is not zero.
    """
    if any(adj.get(k) is not None for k in ("hsl", "grading", "lut", "film")):
        return False    # each is None when it would change nothing
    if points_active(adj.get("points")):
        return False
    if not all(_curve_is_identity(adj.get(k) or DEFAULT_EDIT[k]) for k in CURVE_KEYS):
        return False
    return all(abs(float(adj.get(k, DEFAULT_EDIT[k]) or 0)
                   - float(DEFAULT_EDIT[k])) < _EPS
               for k in LOCAL_KEYS if k not in _MODIFIER_KEYS)


def mask_is_active(mask: dict[str, Any]) -> bool:
    """True when a normalized mask actually changes pixels."""
    return bool(mask["enabled"]) and mask["amount"] > 0 and not _adj_is_neutral(mask["adj"])


# ----- normalization ------------------------------------------------------

def _clean_curve(raw: Any) -> list[list[float]]:
    """Coerce a control-point list to sorted [x, y] floats in [0,1] with x=0 and
    x=1 endpoints present. Non-increasing x values are dropped (kept monotone)."""
    pts: list[tuple[float, float]] = []
    if isinstance(raw, (list, tuple)):
        for item in raw:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                try:
                    x = min(1.0, max(0.0, float(item[0])))
                    y = min(1.0, max(0.0, float(item[1])))
                except (TypeError, ValueError):
                    continue
                pts.append((x, y))
    pts.sort(key=lambda p: p[0])

    xs: list[float] = []
    ys: list[float] = []
    for x, y in pts:
        if xs and x <= xs[-1] + 1e-6:
            continue  # dedupe / enforce strictly increasing x
        xs.append(x)
        ys.append(y)
    if not xs:
        return [[0.0, 0.0], [1.0, 1.0]]
    if xs[0] > 0.0:
        xs.insert(0, 0.0)
        ys.insert(0, ys[0])
    if xs[-1] < 1.0:
        xs.append(1.0)
        ys.append(ys[-1])
    return [[x, y] for x, y in zip(xs, ys)]


def normalize(edit: dict[str, Any] | None) -> dict[str, Any]:
    """Merge `edit` over DEFAULT_EDIT, clamp every scalar to its range and repair
    the curve. Always returns a full dict with all keys present."""
    out = dict(DEFAULT_EDIT)
    for key in CURVE_KEYS:
        out[key] = [list(p) for p in DEFAULT_EDIT[key]]
    out["masks"] = []
    out["watermark"] = None
    out["crop"] = None
    out["film"] = None
    out["hsl"] = None
    out["points"] = None
    out["grading"] = None
    out["healing"] = None
    out["redeye"] = None
    out["lut"] = None
    out["lens"] = None
    out["transform"] = None
    out["portrait"] = None
    if not edit:
        return out
    pv = edit.get("pv", 1)
    assert pv in range(1, PROCESS_VERSION + 1), f"unknown process version: {pv!r}"
    if pv != 1:
        out["pv"] = pv   # absent means 1, so an old edit hashes as it always did
    if edit.get("portrait") is not None:
        out["portrait"] = portrait_mod.normalize(edit["portrait"])
    if edit.get("lens") is not None:
        out["lens"] = lens_mod.normalize(edit["lens"], profile=pv >= 4)
    if edit.get("transform") is not None:
        out["transform"] = transform_mod.normalize(edit["transform"])
    if edit.get("lut") is not None:
        out["lut"] = normalize_lut_ref(edit["lut"])
    if edit.get("healing") is not None:
        out["healing"] = healing_mod.normalize(edit["healing"])
    if edit.get("redeye") is not None:
        out["redeye"] = redeye_mod.normalize(edit["redeye"])
    if edit.get("hsl") is not None:
        out["hsl"] = normalize_hsl(edit["hsl"])
    if edit.get("points") is not None:
        out["points"] = normalize_points(edit["points"])
    if edit.get("grading") is not None:
        out["grading"] = grading_mod.normalize(edit["grading"])
    if edit.get("film") is not None:
        out["film"] = film_mod.normalize(edit["film"])
    if edit.get("crop") is not None:
        out["crop"] = normalize_crop(edit["crop"])
    for key, (lo, hi) in _RANGES.items():
        if key not in edit or edit[key] is None:
            continue
        try:
            val = float(edit[key])
        except (TypeError, ValueError):
            continue
        val = min(hi, max(lo, val))
        out[key] = val if key in _FLOAT_KEYS else _tenth(val)
    for key in CURVE_KEYS:
        if key in edit:
            out[key] = _clean_curve(edit[key])
    if isinstance(edit.get("masks"), (list, tuple)):
        masks = (normalize_mask(m) for m in edit["masks"][:MASK_MAX])
        out["masks"] = [m for m in masks if m is not None]
    if edit.get("watermark") is not None:
        wm = watermark_mod.normalize(edit["watermark"])
        # Only keep one that would actually print something, so a toggled-off
        # watermark never leaves an edit looking non-neutral.
        out["watermark"] = None if watermark_mod.is_neutral(wm) else wm
    return out


def _curve_is_identity(curve: list[list[float]]) -> bool:
    return all(abs(y - x) < _EPS for x, y in curve)


def merge_additive(base: dict[str, Any] | None,
                   overlay: dict[str, Any] | None) -> dict[str, Any]:
    """Lay `overlay` on top of `base` instead of replacing it.

    This is what makes local presets composable: a preset holding a "blur the
    background" mask can be dropped onto a photo that already has a grade and
    two masks of its own, and all of it survives. The rules:

      - a slider the overlay leaves at neutral keeps the base's value, so a
        mask-only preset never silently flattens someone's exposure;
      - masks are appended, not swapped, up to MASK_MAX;
      - the curve and the watermark come from the overlay only when it actually
        carries one.
    """
    out = normalize(base)
    over = normalize(overlay)
    # The maths is the photo's, unless there is nothing on it yet: then the
    # preset's own values say what they were made with (no `pv`: process 1).
    if is_neutral(base):
        out.pop("pv", None)
        if "pv" in over:
            out["pv"] = over["pv"]
    for key in _RANGES:
        if abs(float(over[key]) - float(DEFAULT_EDIT[key])) > _EPS:
            out[key] = over[key]
    for key in CURVE_KEYS:
        if not _curve_is_identity(over[key]):
            out[key] = [list(p) for p in over[key]]
    if over["watermark"] is not None:
        out["watermark"] = over["watermark"]
    if over["crop"] is not None:
        out["crop"] = dict(over["crop"])   # an aspect preset is worth carrying
    if over["film"] is not None:
        out["film"] = dict(over["film"])
    if over["lut"] is not None:
        out["lut"] = dict(over["lut"])
    # A lens correction belongs to a lens, not a frame, so a preset carrying one
    # is how it reaches every photo that lens took. Whether the RAW's own lens data
    # is used is no such thing: it says how one photo was made, and an edit brought
    # over from an older process says it without anyone having asked.
    if not lens_mod.is_neutral(over["lens"]):
        out["lens"] = dict(over["lens"])
    if over["portrait"] is not None:
        # The panel comes over; a face's own settings stay with the photo
        # they were made on (they are tied to where its faces are).
        own = (out["portrait"] or {}).get("faces")
        out["portrait"] = portrait_mod.normalize(
            {**(portrait_mod.without_faces(over["portrait"]) or {}), **({"faces": own} if own else {})})
    if over["transform"] is not None:
        out["transform"] = dict(over["transform"])
    # Band by band, for the same reason the sliders merge one at a time: a
    # preset that only cools the blues must not wipe someone's reds.
    if over["hsl"] is not None:
        merged = {b: dict(v) for b, v in (out["hsl"] or {}).items()}
        for band, vals in over["hsl"].items():
            merged.setdefault(band, {}).update(vals)
        out["hsl"] = merged or None
    # Picked colours are appended, like masks: a preset that cleans a sky must
    # not take away the colours someone picked on this photo.
    if over["points"] is not None:
        out["points"] = ((out["points"] or []) + over["points"])[:POINTS_MAX]
    if over["grading"] is not None:
        # Zone by zone and key by key, for the same reason the mixer merges that
        # way: a preset that only warms the highlights must not clear the rest.
        merged = {k: (dict(v) if isinstance(v, dict) else v)
                  for k, v in (out["grading"] or {}).items()}
        for key, val in over["grading"].items():
            if isinstance(val, dict):
                merged.setdefault(key, {}).update(val)
            else:
                merged[key] = val
        out["grading"] = grading_mod.normalize(merged)
    # Repairs are appended, like masks, and for a concrete reason: sensor dust
    # lands in the same place on every frame a body shoots, so "remove the dust
    # spots" is exactly the kind of thing a preset should carry across a shoot.
    # The two keep their lists under different names, "ops" and "corrections",
    # and red-eye also needs switching on; this read "ops" for both and raised
    # a KeyError for any preset carrying a red-eye fix.
    over_healing = healing_mod.without_fills(over["healing"])
    if over_healing is not None:
        ops = list((out["healing"] or {}).get("ops", [])) + list(over_healing["ops"])
        out["healing"] = healing_mod.normalize({"ops": ops})
    if over["redeye"] is not None:
        fixes = (list((out["redeye"] or {}).get("corrections", []))
                 + list(over["redeye"]["corrections"]))
        out["redeye"] = redeye_mod.normalize({"enabled": True, "corrections": fixes})
    out["masks"] = (out["masks"] + over["masks"])[:MASK_MAX]
    return out


def is_neutral(edit: dict[str, Any] | None) -> bool:
    """True when `edit` (normalized or not) leaves pixels unchanged."""
    e = normalize(edit)
    for key in _RANGES:
        # A modifier with its effect at zero (an angle with no motion) is a
        # setting, not a change to the pixels.
        if key in _MODIFIER_KEYS:
            continue
        if abs(float(e[key]) - float(DEFAULT_EDIT[key])) > _EPS:
            return False
    if any(mask_is_active(m) for m in e["masks"]):
        return False
    if e["watermark"] is not None:
        return False
    if e["crop"] is not None:
        return False   # a crop changes every pixel's place, if not its value
    if e["film"] is not None:
        return False
    if e["hsl"] is not None:
        return False   # normalize_hsl returns None unless a band is off neutral
    if points_active(e["points"]):
        return False   # normalize_points drops a colour nothing is done to
    if e["grading"] is not None:
        return False   # likewise: grading.normalize drops anything neutral
    if e["healing"] is not None or e["redeye"] is not None:
        return False   # both normalize to None unless they would change pixels
    if e["lut"] is not None:
        return False   # normalize_lut_ref drops a look at zero amount
    if e["lens"] is not None or e["transform"] is not None:
        return False   # both modules normalize to None when they change nothing
    if e["portrait"] is not None:
        return False   # portrait.normalize drops a panel at zero
    return all(_curve_is_identity(e[k]) for k in CURVE_KEYS)


# What an edit asks for that the tonal stages have no part in: with these at
# rest, a neutral edit leaves them nothing to do.
_NOT_TONE: dict[str, Any] = {"watermark": None, "crop": None, "tilt": 0.0,
                             "lens": None, "transform": None, "ai_denoise": 0}


def is_empty(edit: dict[str, Any] | None) -> bool:
    """True when `edit` holds nothing worth keeping: it leaves the pixels alone
    and has no masks either.

    Not the same as `is_neutral`. A mask whose shapes are drawn but whose
    sliders have not been moved yet changes no pixel, and nor does one switched
    off or at zero amount, but each is work someone did: drawing the shapes
    first and setting the sliders after is the usual order. Stored only when it
    was not neutral, such a mask on an otherwise untouched photo was thrown
    away on Save, while the editor showed it as saved.
    """
    return is_neutral(edit) and not normalize(edit)["masks"]


def edit_hash(edit: dict[str, Any] | None) -> str:
    """Stable short id of a non-neutral edit (used to key cached thumbnails).
    Neutral edits hash to '' so unedited photos keep their plain thumb name."""
    if is_neutral(edit):
        return ""
    payload = json.dumps(normalize(edit), sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


# ----- tone curve (monotone cubic, numpy-only) ----------------------------

def _pchip(xs: np.ndarray, ys: np.ndarray, xq: np.ndarray) -> np.ndarray:
    """Fritsch-Carlson monotone-cubic interpolation evaluated at `xq`. Guarantees
    no overshoot for monotone data; flattens slope at local extrema otherwise."""
    n = len(xs)
    if n == 1:
        return np.full_like(xq, ys[0])
    h = np.diff(xs)
    delta = np.diff(ys) / h
    m = np.empty(n)
    m[0] = delta[0]
    m[-1] = delta[-1]
    for i in range(1, n - 1):
        if delta[i - 1] * delta[i] <= 0:
            m[i] = 0.0
        else:
            w1 = 2 * h[i] + h[i - 1]
            w2 = h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i])
    idx = np.clip(np.searchsorted(xs, xq) - 1, 0, n - 2)
    t = (xq - xs[idx]) / h[idx]
    t2 = t * t
    t3 = t2 * t
    h00 = 2 * t3 - 3 * t2 + 1
    h10 = t3 - 2 * t2 + t
    h01 = -2 * t3 + 3 * t2
    h11 = t3 - t2
    yq = (h00 * ys[idx] + h10 * h[idx] * m[idx]
          + h01 * ys[idx + 1] + h11 * h[idx] * m[idx + 1])
    return np.clip(yq, 0.0, 1.0)


def _curve_lut(curve: list[list[float]], n: int = 256) -> np.ndarray:
    pts = np.asarray(curve, dtype=np.float64)
    return _pchip(pts[:, 0], pts[:, 1], np.linspace(0.0, 1.0, n))


# ----- tone LUT (exposure + regions + contrast + curve) -------------------

def _levels_and_curve(t: np.ndarray, e: dict[str, Any]) -> np.ndarray:
    """The Levels and the master curve on encoded values from 0 to 1.

    Levels as Photoshop's: the input range between the two points is stretched to
    the full range (what lay outside clips), then the midtones are raised to a
    power with both ends held. Before the curve, so a curve drawn on top shapes
    the levelled tones."""
    bp, wp = e["black_point"] / 255.0, e["white_point"] / 255.0
    if bp or wp:
        t = np.clip((t - bp) / (1.0 - wp - bp), 0.0, 1.0)
    if e["gamma"]:
        t = t ** (2.0 ** (-e["gamma"] / 100.0))
    if not _curve_is_identity(e["curve"]):
        t = np.interp(t, np.linspace(0.0, 1.0, 256), _curve_lut(e["curve"], 256))
    return t


def _after_white(e: dict[str, Any]) -> Callable[[np.ndarray], np.ndarray]:
    """Process 4's curves on what is left once white is settled (`tones.apply`),
    a column a channel."""
    channel = [None if _curve_is_identity(e[k]) else _curve_lut(e[k], 256) for k in _CHANNEL_CURVES]

    def run(v: np.ndarray) -> np.ndarray:
        v = _levels_and_curve(tones_mod.shape(v, e["contrast"] / 100.0, e["blacks"] / 100.0), e)
        if all(c is None for c in channel):
            return v
        xs = np.linspace(0.0, 1.0, 256)
        return np.stack([v[:, i] if c is None else np.interp(v[:, i], xs, c)
                         for i, c in enumerate(channel)], axis=-1)
    return run


def _tone_lut(e: dict[str, Any]) -> np.ndarray:
    """Fold exposure, the four tone regions, contrast and the master curve into a
    single float LUT sampled on [0,1]. Returns None-equivalent identity when all
    of them are neutral (caller can skip).

    From process 4 without Highlights and Shadows, which are no curve there."""
    x = np.linspace(0.0, 1.0, _LUT_N)
    if process_version(e) >= 4:
        v = tones_mod.white_curve(x, float(e["exposure"]), e["whites"] / 100.0)
        v = tones_mod.shape(v, e["contrast"] / 100.0, e["blacks"] / 100.0)
        return _levels_and_curve(v, e).astype(np.float32)
    if process_version(e) >= 2:
        # Stops of light: +1 doubles it, as the label says.
        t = _linear_to_srgb(_srgb_to_linear(x) * (2.0 ** float(e["exposure"]))).astype(np.float64)
    else:
        # Process 1 doubled the encoded value per unit: about 2.2 stops at mid grey.
        t = x * (2.0 ** float(e["exposure"]))

    # Additive tone regions, masked by where each acts on the tonal ramp.
    hi, sh = e["highlights"] / 100.0, e["shadows"] / 100.0
    wh, bl = e["whites"] / 100.0, e["blacks"] / 100.0
    if hi:
        t = t + hi * 0.5 * np.clip(t, 0, 1) ** 2
    if sh:
        t = t + sh * 0.5 * (1.0 - np.clip(t, 0, 1)) ** 2
    if wh:
        t = t + wh * 0.3 * np.clip((t - 0.75) / 0.25, 0, 1)
    if bl:
        t = t + bl * 0.3 * np.clip((0.25 - t) / 0.25, 0, 1)

    c = e["contrast"] / 100.0
    if c:
        t = (t - 0.5) * (1.0 + c) + 0.5

    t = np.clip(t, 0.0, 1.0)

    return np.clip(_levels_and_curve(t, e), 0.0, 1.0).astype(np.float32)


def wb_gains(e: dict[str, Any]) -> tuple[float, float, float]:
    """What Temp and Tint multiply each channel's encoded value by."""
    return _wb_gains(e) or (1.0, 1.0, 1.0)


def _wb_gains(e: dict[str, Any]) -> tuple[float, float, float] | None:
    kt, ki = e["temp"] / 100.0, e["tint"] / 100.0
    if not kt and not ki:
        return None
    return (1.0 + 0.25 * kt, 1.0 - 0.20 * ki, 1.0 - 0.25 * kt)


def _wb_tone_lut(e: dict[str, Any], dtype: Any = np.uint8) -> np.ndarray | None:
    """White balance and tone folded into one per-channel table over the values
    a frame of `dtype` holds (`srgb.values`), for `srgb.look_up`.

    Both stages are pointwise and per-channel — a gain followed by a monotone
    map — so their composition is just another per-channel function of the
    original value. Evaluating it as a lookup turns the single most
    expensive step in the pipeline (an interpolation over every float in the
    frame) into a table read: ~340 ms becomes ~1 ms at 2048 px, and the result
    is identical to float precision.

    Returns None when neither stage does anything.
    """
    gains = _wb_gains(e)
    tone_flat = _tone_is_neutral(e)
    channel = [None if _curve_is_identity(e[k]) else _curve_lut(e[k], 256)
               for k in _CHANNEL_CURVES]
    if gains is None and tone_flat and not any(c is not None for c in channel):
        return None
    x = np.minimum(srgb_mod.values(dtype), 1.0)     # `render` has cut a frame off there
    cols = []
    for c in range(3):
        v = np.clip(x * gains[c], 0.0, 1.0) if gains is not None else x
        if not tone_flat:
            v = np.interp(v, np.linspace(0.0, 1.0, _LUT_N), _tone_lut(e))
        if channel[c] is not None:
            v = np.interp(v, np.linspace(0.0, 1.0, 256), channel[c])
        cols.append(np.clip(v, 0.0, 1.0).astype(np.float32))
    return np.stack(cols, axis=-1)[:, None]


def _reaches_past_white(e: dict[str, Any]) -> bool:
    """Whether these sliders can bring light past white into the picture."""
    return e["exposure"] < 0 or e["highlights"] < 0 or e["whites"] < 0


def _layers_reach_past_white(e: dict[str, Any]) -> bool:
    return any(mask_is_active(m) and _reaches_past_white(m["adj"]) for m in e["masks"])


def reaches_past_white(edit: dict[str, Any] | None) -> bool:
    """Whether an edit shows any of what a RAW holds past white. One that does not
    looks the same made from a decode that ends there."""
    e = normalize(edit)
    return process_version(e) >= 4 and (_reaches_past_white(e) or _layers_reach_past_white(e))


def _sets_tone(e: dict[str, Any]) -> bool:
    """Whether anything is set that `_tone_stage` does."""
    return not (_wb_gains(e) is None and _tone_is_neutral(e)
                and all(_curve_is_identity(e[k]) for k in _CHANNEL_CURVES))


def _tone_stage(img: np.ndarray, e: dict[str, Any], roi: tuple[float, float, float, float],
                headroom: bool, keep_over: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
    """White balance and tone over a frame, or over floats (a layer's crop with
    nothing for process 4 to do, or an older process's). `headroom` and the second
    thing returned are as in `tones.apply`."""
    gains = _wb_gains(e)
    if process_version(e) >= 4:
        plain = not _sets_tone(e)
        if img.dtype == np.float32:
            if plain:
                return img, None
            img = srgb_mod.from_float(img, np.uint16)
        if plain and not srgb_mod.is_codes(img.dtype):
            return srgb_mod.to_float(img), None
        h, w = img.shape[:2]
        frame_w, frame_h = w / roi[2], h / roi[3]
        return tones_mod.apply(
            img, gains, float(e["exposure"]), e["highlights"] / 100.0, e["shadows"] / 100.0,
            e["whites"] / 100.0, _after_white(e), max(frame_w, frame_h),
            (roi[0] * frame_w, roi[1] * frame_h), headroom, keep_over)
    if img.dtype != np.float32:
        lut = _wb_tone_lut(e, img.dtype)
        return (srgb_mod.look_up(img, lut) if lut is not None else srgb_mod.to_float(img)), None
    if gains is not None:
        img = np.clip(img * np.array(gains, dtype=np.float32), 0.0, 1.0)
    if not _tone_is_neutral(e):
        xs = np.linspace(0.0, 1.0, _LUT_N).astype(np.float32)
        img = np.interp(np.clip(img, 0.0, 1.0), xs, _tone_lut(e)).astype(np.float32)
    # Same order as the lookup path: master tone, then the channel curves.
    cxs = np.linspace(0.0, 1.0, 256).astype(np.float32)
    for c, key in enumerate(_CHANNEL_CURVES):
        if not _curve_is_identity(e[key]):
            img[..., c] = np.interp(np.clip(img[..., c], 0.0, 1.0), cxs,
                                    _curve_lut(e[key], 256)).astype(np.float32)
    return img, None


def _tone_is_neutral(e: dict[str, Any]) -> bool:
    return (
        abs(float(e["exposure"])) < _EPS
        and not any(e[k] for k in ("contrast", "highlights", "shadows", "whites", "blacks",
                                   "black_point", "white_point", "gamma"))
        and _curve_is_identity(e["curve"])
    )


# ----- colour / detail stages ---------------------------------------------

_LUMA_ROW = np.array([[0.2126, 0.7152, 0.0722]], dtype=np.float32)


def _luma(rgb: np.ndarray) -> np.ndarray:
    """Rec. 709 luma of float RGB. cv2.transform rather than `rgb @ weights`:
    the same sums to within a float32 rounding, ten times quicker."""
    return cv2.transform(rgb, _LUMA_ROW)


def _to_u8(img: np.ndarray) -> np.ndarray:
    """Float RGB in [0,1] (clipped here) to uint8, rounded to nearest.

    Byte-identical to `np.rint(np.clip(img, 0, 1) * 255).astype(np.uint8)` and
    about four times quicker: convertScaleAbs rounds the same way and saturates
    at 255, so only the floor needs clipping first (it takes the absolute value,
    which would turn a small negative into a small positive). A scalar 0 is safe
    as the other operand of cv2.max on a 3-channel image, where a non-zero one
    would only apply to the first channel.
    """
    return cv2.convertScaleAbs(cv2.max(img, 0.0), alpha=255.0)


def _lowfreq(chan: np.ndarray, frame_long: float,
             work_edge: int = 512, sigma: float = 8.0) -> np.ndarray:
    """A resolution-independent low-frequency component: blur on a downscaled copy
    then upscale back. Keeps clarity looking the same on a preview and on the
    full-res export (and bounds cost regardless of megapixels).

    `frame_long` is the long edge of the *whole photo* in the current array's
    pixels, so a zoomed-in crop gets the same radius as the full-frame render.
    """
    h, w = chan.shape[:2]
    scale = work_edge / frame_long
    if scale < 1.0:
        small = cv2.resize(chan, (max(1, int(w * scale)), max(1, int(h * scale))),
                           interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), sigma)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(chan, (0, 0), sigma)


def _apply_clarity(rgb: np.ndarray, clarity: int, frame_long: float) -> np.ndarray:
    """Midtone local contrast via unsharp on luma; the delta is added back to each
    channel so hue is preserved. Midtone mask avoids halos in highlights/shadows."""
    amount = clarity / 100.0 * 0.8
    y = _luma(rgb)
    detail = y - _lowfreq(y, frame_long)
    mask = 1.0 - (2.0 * np.clip(y, 0, 1) - 1.0) ** 2
    delta = (amount * detail * mask)[..., None]
    return rgb + delta


# ----- colour mixer (HSL) -------------------------------------------------
#
# Eight hue bands, each with hue / saturation / luminance and clean (see
# "clean colour" below). Stored sparsely, only values that are actually off
# neutral, so a neutral mixer normalizes to None and never makes an edit look
# non-neutral, and the edit hash stays short. Beside the bands, the colours
# picked off the photo (see "picked colours"), which take the same four
# moves to one colour rather than to a slice of the hue circle.

HSL_BANDS: tuple[str, ...] = ("red", "orange", "yellow", "green",
                              "aqua", "blue", "purple", "magenta")
HSL_KEYS: tuple[str, ...] = ("hue", "sat", "lum", "clean")
# The three the mixer applies itself; clean is its own stage, `_apply_clean`.
_HSL_MOVES: tuple[str, ...] = ("hue", "sat", "lum")
# Clean only takes away (see `_apply_clean`); the rest go either way.
_HSL_RANGES: dict[str, tuple[float, float]] = {"clean": (0.0, 100.0)}

# Where each band sits on the hue circle, in degrees.
_HSL_CENTRES = (0.0, 30.0, 60.0, 120.0, 180.0, 240.0, 285.0, 320.0)
_HSL_HUE_SHIFT = 30.0    # degrees of hue rotation at +/-100
_HSL_LUM_MAX = 0.7       # process 1: how far towards white or black at +/-100
# Process 2: stops of light at +/-100 on a pixel of full chroma weight that sits
# on the band's centre. Solved for, against this function, so that a mid sky,
# sRGB (95, 145, 215), moves about 0.9 stops either way at Blue +/-100: what
# process 1's +100 did to it. Process 1 was lopsided (+0.91, -1.83), and the
# gentler side is the one kept, since +10 was already found to do a lot. That
# sky is only about 60% blue (its hue lies between Aqua and Blue) and its
# chroma weight is 0.54, hence a constant this size; the test pins the result.
_HSL_LUM_EV = 2.8
# Chroma (CIELAB C*) at which the luminance weight reaches 1. darktable's color
# zones fades its lightness and hue edits on low-chroma pixels by
# (1 - C/128)^2 (src/iop/colorzones.c); process 2 weights by its complement.
_HSL_CHROMA_FULL = 128.0
_HSL_GREY_GUARD = 0.12   # saturation below which the mixer lets go; see _move_colours


def normalize_hsl(raw: Any) -> dict[str, dict[str, int]] | None:
    """Clamp a colour-mixer dict, dropping neutral entries. Returns None when
    nothing is left, which is what keeps a switched-on-but-untouched mixer from
    counting as an edit."""
    if not isinstance(raw, dict):
        return None
    out: dict[str, dict[str, int]] = {}
    for band in HSL_BANDS:
        src = raw.get(band)
        if not isinstance(src, dict):
            continue
        vals = _hsl_values(src)
        if vals:
            out[band] = vals
    return out or None


def _hsl_values(src: dict[str, Any]) -> dict[str, int]:
    """A band's or a picked colour's four values, clamped, the neutral ones left
    out."""
    vals = {}
    for key in HSL_KEYS:
        if src.get(key) is None:
            continue
        lo, hi = _HSL_RANGES.get(key, (-100.0, 100.0))
        val = _tenth(_fnum(src[key], lo, hi, 0.0))
        if val:
            vals[key] = val
    return vals


def _hsl_sets(hsl: dict[str, dict[str, int]] | None, keys: tuple[str, ...]) -> bool:
    """Whether a normalized mixer sets any of `keys` in any band."""
    return hsl is not None and any(k in vals for vals in hsl.values() for k in keys)


def _hsl_luts(hsl: dict[str, dict[str, int]],
              keys: tuple[str, ...] = _HSL_MOVES) -> tuple[np.ndarray, ...]:
    """One 360-entry lookup per parameter in `keys`, indexed by hue in degrees.

    The eight band values are interpolated around the circle with a smoothstep
    between neighbours rather than a per-band window. Two things fall out of
    that: a hue sitting on a band centre gets exactly that band's value, and the
    weights are a partition of unity everywhere else — so no hue is skipped, no
    hue is counted twice, and there is no seam between orange and yellow to find
    later. Closing the circle is just a matter of repeating the centres either
    side of 0 and 360.
    """
    hue = np.arange(360, dtype=np.float32)
    centres = np.asarray(_HSL_CENTRES, dtype=np.float32)
    xs = np.concatenate([centres - 360.0, centres, centres + 360.0])
    luts = []
    for key in keys:
        vals = np.asarray([hsl.get(b, {}).get(key, 0) for b in HSL_BANDS],
                          dtype=np.float32)
        ys = np.concatenate([vals, vals, vals])
        idx = np.searchsorted(xs, hue, side="right") - 1
        span = np.maximum(xs[idx + 1] - xs[idx], 1e-6)
        t = _smoothstep(np.clip((hue - xs[idx]) / span, 0.0, 1.0))
        luts.append(ys[idx] * (1.0 - t) + ys[idx + 1] * t)
    return tuple(luts)


def _apply_hsl(rgb: np.ndarray, hsl: dict[str, dict[str, int]], pv: int = 1) -> np.ndarray:
    """Rotate, saturate and lighten each hue band (`_move_colours`)."""
    hue_lut, sat_lut, lum_lut = _hsl_luts(hsl)
    # H, L, S with H in degrees; the 1-degree quantization of the lookup is far
    # below anything visible.
    hls = cv2.cvtColor(np.clip(rgb, 0.0, 1.0), cv2.COLOR_RGB2HLS)
    at = np.clip(hls[..., 0], 0.0, 359.0).astype(np.int32)
    return _move_colours(rgb, hls, hue_lut[at], sat_lut[at], lum_lut[at], pv)


def _move_colours(rgb: np.ndarray, hls: np.ndarray, hue_v: np.ndarray, sat_v: np.ndarray,
                  lum_v: np.ndarray, pv: int) -> np.ndarray:
    """Rotate, saturate and lighten each pixel by its own amounts, in slider
    units: the mixer's maths, for its bands and its picked colours alike.
    `hls` is `rgb`, clipped, in OpenCV's HLS, and is consumed.

    Every change is scaled by the pixel's own saturation, and that guard is the
    difference between a usable mixer and a noisy one. The hue of a near-grey
    pixel is numerically meaningless — a rounding error decides whether a patch
    of grey concrete is "blue" or "purple" — so pushing those pixels would
    speckle a flat wall with two different corrections. Fading out below
    `_HSL_GREY_GUARD` means the mixer only ever moves colours that are there.
    """
    h, lum, sat = hls[..., 0], hls[..., 1], hls[..., 2]
    grip = _smoothstep(np.clip(sat / _HSL_GREY_GUARD, 0.0, 1.0))

    shift = hue_v / 100.0 * _HSL_HUE_SHIFT
    hls[..., 0] = np.mod(h + shift * grip, 360.0)
    gain = sat_v / 100.0
    hls[..., 2] = np.clip(sat * (1.0 + gain * grip), 0.0, 1.0)
    if pv < 2:
        k = lum_v / 100.0 * _HSL_LUM_MAX * grip
        # Towards white or towards black, never past either: a multiplier would
        # clip the brightest band members and flatten them into one another.
        hls[..., 1] = np.clip(np.where(k >= 0.0, lum + (1.0 - lum) * k,
                                       lum * (1.0 + k)), 0.0, 1.0)
        return cv2.cvtColor(hls, cv2.COLOR_HLS2RGB)
    # Process 2. Process 1 moved every pixel a fixed fraction of the way to
    # white, so the darkest moved furthest, and HLS saturation, which its grey
    # guard reads, inflates in the dark: a nearly grey bluish shadow counted as
    # fully blue. Blue +10 lifted such a shadow three times as far as the sky.
    # Now the light is multiplied, as an exposure change on that colour, and by
    # how much colour the pixel really has (CIELAB chroma), so a shadow keeps
    # its place and a grey is left alone.
    out = cv2.cvtColor(hls, cv2.COLOR_HLS2RGB)
    if not np.any(lum_v):
        return out
    lab = cv2.cvtColor(np.clip(rgb, 0.0, 1.0), cv2.COLOR_RGB2LAB)
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    weight = 1.0 - (1.0 - np.minimum(chroma / _HSL_CHROMA_FULL, 1.0)) ** 2
    gain = np.exp2(lum_v / 100.0 * _HSL_LUM_EV * weight).astype(np.float32)
    return np.clip(_linear_to_srgb(_srgb_to_linear(out) * gain[..., None]), 0.0, 1.0)


# ----- clean colour -------------------------------------------------------
#
# A colour goes muddy when its opposite is mixed into it: a sky with yellow in
# it (red and green light) turns grey-blue, water with red in it dull, leaves
# with magenta olive. The colourist's cure is to take the opposite out and leave
# the colour where it is: pull the red and green curves down under the sky.
# Done with curves it is done to the whole frame, and is then a white balance:
# on three hiking frames those curves moved the median 0.4 to 0.56 stops darker
# and turned grey granite lavender, and they turn a light-skin swatch 22 degrees
# towards magenta.
#
# Here the same move is made inside each pixel: every channel's ratio to the
# pixel's strongest channel goes through a power, c' = M (c / M) ** g, which is
# the curve pulled down at its middle. The strongest channel stays, so nothing
# can clip; a grey (every ratio 1) stays exactly; and every colour loses its own
# opposite whatever its hue, so the one operator serves the slider, the mixer's
# bands and its picked colours.
#
# Its cost, stated: taking light out of a colour darkens it, most where the
# opposite carries the luminance. A sky loses red and green, a yellow only
# blue. Holding the brightness would mean raising the strongest channel, which
# is what Saturation does, and is what clips a bright sky.
#
# The strength at 100 was set by eye on six frames (a clear and an overcast
# hiking sky, autumn leaves, an orchard with faces under a blue sky, fireworks,
# cars), sweeping g at full strength: at 1.5 it was already strong, at 2 the
# sky went deep and faces began to turn orange, at 3 it was broken. So 100 is
# g = 2, every ratio squared, and the useful range is the lower half. At 100 the
# frame's median moved 0.1 stops darker on the leaves and the cars, 0.43 on
# the orchard and 0.53 on the overcast sky.
_CLEAN_GAIN = 1.0   # g - 1 at 100


def _clean_prep(rgb: np.ndarray) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """`rgb`'s planes (clipped), its strongest channel, and the mixer's grey guard
    (see `_move_colours`): a near-grey's ratios are noise, and raising noise to a
    power is noise made worse. The guard reads OpenCV's HLS saturation, worked
    out from the planes rather than by a round trip through HLS."""
    planes = cv2.split(np.clip(rgb, 0.0, 1.0))
    top = cv2.max(cv2.max(planes[0], planes[1]), planes[2])
    low = cv2.min(cv2.min(planes[0], planes[1]), planes[2])
    both = top + low
    sat = (top - low) / np.maximum(np.where(both < 1.0, both, 2.0 - both), 1e-6)
    return planes, top, _smoothstep(np.clip(sat / _HSL_GREY_GUARD, 0.0, 1.0))


def _clean_power(planes: list[np.ndarray], top: np.ndarray, power: np.ndarray) -> np.ndarray:
    """Each channel's ratio to the pixel's strongest one, raised to `power`, as
    exp(power log ratio): a per-pixel power is several times slower."""
    inv = 1.0 / np.maximum(top, 1e-6)
    out = []
    for c in planes:
        lg = cv2.log(cv2.max(c * inv, 1e-6))
        lg *= power
        out.append(top * cv2.exp(lg))
    return cv2.merge(out)


def _apply_clean(rgb: np.ndarray, amount: float,
                 hsl: dict[str, dict[str, int]] | None) -> np.ndarray:
    """Clean every colour by `amount` (0..100) and each band by its own. The two
    are two passes of the same power, so they multiply."""
    planes, top, grip = _clean_prep(rgb)
    power = 1.0 + _CLEAN_GAIN * amount / 100.0 * grip
    if _hsl_sets(hsl, ("clean",)):
        (lut,) = _hsl_luts(hsl, ("clean",))
        hue = cv2.cvtColor(np.clip(rgb, 0.0, 1.0), cv2.COLOR_RGB2HLS)[..., 0]
        at = np.clip(hue, 0.0, 359.0).astype(np.int32)
        power = power * (1.0 + _CLEAN_GAIN * lut[at] / 100.0 * grip)
    return _clean_power(planes, top, power)


# ----- picked colours -----------------------------------------------------
#
# The mixer's bands are fixed slices of the hue circle. A picked colour is the
# colour itself, sampled off the photo with an eyedropper, and moves what is
# that colour by the band's four values. They stack: each is applied in turn to
# what the ones before it made.
#
# Which pixels are "that colour" is decided on the photo as shot (`sel`), not
# on the colours arriving at this stage. Otherwise a white balance or an
# earlier colour moved afterwards would quietly change what a later one
# catches, and the colour under the eyedropper (read off the ungraded frame,
# as the white balance one is) would not be the colour selected. The masks
# select on the ungraded frame for the same reason.
#
# "That colour" is the colour range's own measure (`rangemask.color_weight`):
# hue first, then saturation, lightness a little, which leaves a grey wall
# alone because its hue is noise. So a picked clear blue can take the sky and
# leave the grey-blue of an overcast one, which the Blue band cannot tell
# apart. Unlike the colour range it reads each pixel, not a smoothed grid: it
# is a statement about a colour, and a single twig against the sky is not the
# sky's colour, where a smoothed selection would bleed the sky's move onto it.
#
# Reading each pixel has a price the colour range pays its smoothing to avoid:
# a pixel's noise moves it along the ramp between selected and not, and with
# the colour range's ramp (a quarter of the range, at least 1 unit) a patch
# sitting on the ramp came out speckled. On a noisy sky and on leaves, a
# saturation of -100 there added 3 to 9 times the per-pixel noise that the
# Blue or Green band adds doing the same. So the ramp is never narrower than
# `_POINT_SOFTNESS`: swept from 1, the added noise fell until 32 and no
# further (1.2 to 1.3 times the band's), and a clear sky picked at range 40
# still took only 0.08 of an overcast grey-blue (0.26 at 64).

POINTS_MAX = 8
_POINT_FEATHER = rangemask_mod.COLOR_DEFAULT["feather"]
_POINT_SOFTNESS = 32.0   # the narrowest ramp, in the colour metric's units


def normalize_points(raw: Any) -> list[dict[str, Any]] | None:
    """Clamp the mixer's picked colours: an 8-bit RGB `color`, a `range` (the
    colour range's, 0..100), `enabled`, and the four values a band has, the
    neutral ones left out. A colour nothing is done to is not kept, as a layer
    with no shape is not, so None when no colour would move."""
    if not isinstance(raw, (list, tuple)):
        return None
    out: list[dict[str, Any]] = []
    for item in raw:
        if len(out) >= POINTS_MAX:
            break
        if not isinstance(item, dict):
            continue
        color = item.get("color")
        if not isinstance(color, (list, tuple)) or len(color) != 3:
            continue
        vals = _hsl_values(item)
        if not vals:
            continue
        point: dict[str, Any] = {
            "color": [int(round(_fnum(c, 0.0, 255.0, 0.0))) for c in color],
            "range": _tenth(_fnum(item.get("range"), 0.0, 100.0,
                                  rangemask_mod.COLOR_DEFAULT["range"])),
            "enabled": item.get("enabled", True) is not False,
            **vals,
        }
        tag = item.get("preset")
        if isinstance(tag, str) and tag:
            point["preset"] = tag   # which preset brought it (see presets.apply)
        out.append(point)
    return out or None


def points_active(points: list[dict[str, Any]] | None) -> bool:
    """Whether normalized picked colours would move any pixel."""
    return points is not None and any(p["enabled"] for p in points)


def _apply_points(rgb: np.ndarray, points: list[dict[str, Any]], sel: np.ndarray,
                  pv: int) -> np.ndarray:
    """Each picked colour moves the pixels that are that colour, in order.
    `sel` is the photo as shot, 8-bit and pixel for pixel where `rgb` is.

    Each colour grades only the pixels it reaches, gathered into a column and
    put back: every stage here is pointwise, so their neighbours do not matter,
    and a picked sky leaves the ground below it out of the sums."""
    assert sel.dtype == np.uint8 and sel.shape == rgb.shape, \
        f"picked colours select on the 8-bit photo as shot, aligned: got {sel.dtype} {sel.shape}"
    parts = rangemask_mod.color_parts(cv2.cvtColor(sel.astype(np.float32) / 255.0,
                                                   cv2.COLOR_RGB2Lab))
    shape = rgb.shape
    flat = np.array(rgb, dtype=np.float32).reshape(-1, 3)
    for p in points:
        if not p["enabled"]:
            continue
        w = rangemask_mod.color_weight(parts, [p["color"]], p["range"], _POINT_FEATHER,
                                       _POINT_SOFTNESS).reshape(-1)
        at = np.flatnonzero(w > 1.0 / 512.0)
        if not at.size:
            continue
        sub, w = flat[at].reshape(-1, 1, 3), w[at].reshape(-1, 1)
        if any(p.get(k) for k in _HSL_MOVES):
            hls = cv2.cvtColor(np.clip(sub, 0.0, 1.0), cv2.COLOR_RGB2HLS)
            sub = _move_colours(sub, hls, w * p.get("hue", 0), w * p.get("sat", 0),
                                w * p.get("lum", 0), pv)
        if p.get("clean"):
            planes, top, grip = _clean_prep(sub)
            sub = _clean_power(planes, top, 1.0 + _CLEAN_GAIN * p["clean"] / 100.0 * w * grip)
        flat[at] = sub.reshape(-1, 3)
    return flat.reshape(shape)


# ----- texture, dehaze and noise -----------------------------------------
#
# Three stages between tone and clarity, in the order a frame wants them: cut
# the haze first (it is a property of the light, not of the detail), then clean
# the noise, then decide how much detail to bring back. Amplifying detail before
# denoising only gives the denoiser more to chew on.

_TEXTURE_WORK_EDGE = 1024   # finer than clarity's 512 — texture is pores, not regions
_TEXTURE_SIGMA = 2.0
_TEXTURE_MAX = 0.9          # detail multiplier at +/-100


def _apply_texture(rgb: np.ndarray, texture: int, frame_long: float) -> np.ndarray:
    """High-frequency detail amplitude on luma.

    Texture and clarity are the same operation at two scales, and the scale is
    the whole point. Clarity's wide radius and midtone mask move *regional*
    contrast; texture's small radius moves the finest detail the frame holds.
    So negative texture smooths skin without the flat look a blur gives — the
    edges of a face live in the low frequencies and are left alone — and
    positive texture finds fabric and bark rather than darkening one side of
    the sky.
    """
    amount = texture / 100.0 * _TEXTURE_MAX
    y = _luma(rgb)
    detail = y - _lowfreq(y, frame_long, _TEXTURE_WORK_EDGE, _TEXTURE_SIGMA)
    return rgb + (amount * detail)[..., None]


_DEHAZE_WORK_EDGE = 512      # the transmission map is estimated on a copy this long
_DEHAZE_PATCH_FRAC = 0.015   # dark-channel window, as a fraction of the long edge
_DEHAZE_OMEGA = 0.92         # haze deliberately left in, so distance still reads
_DEHAZE_TMIN = 0.12          # floor on transmission; without it dense haze explodes


def _transmission(rgb: np.ndarray, frame_long: float) -> np.ndarray:
    """Dark-channel-prior transmission: how much of each pixel reached the lens
    directly rather than as scattered light.

    The prior is that in a haze-free patch of an outdoor photo at least one
    channel is nearly black, so whatever floor the darkest channel keeps over a
    small window measures the haze in front of it.

    Estimated on a downscaled copy and upscaled back, like `_lowfreq`, which
    bounds the cost regardless of megapixels.

    The low pass before the minimum is not cosmetic. A minimum filter does not
    commute with downsampling — one dark pixel between two leaves survives at
    full resolution and is averaged away in a preview — so reading the dark
    channel straight off the pixels makes the strength of the effect depend on
    the render size, which is exactly what this pipeline promises never to
    happen. Haze is a smooth veil, so estimating it from a low-passed copy at a
    frame-relative radius is both the physically right thing to measure and the
    thing that is the same at every resolution.
    """
    h, w = rgb.shape[:2]
    unit = min(float(_DEHAZE_WORK_EDGE), frame_long)
    scale = unit / frame_long
    if scale < 1.0:
        small = cv2.resize(rgb, (max(4, int(w * scale)), max(4, int(h * scale))),
                           interpolation=cv2.INTER_AREA)
    else:
        small = rgb
    patch = max(3, int(round(_DEHAZE_PATCH_FRAC * unit)))
    patch |= 1   # odd, so the window is centred
    small = cv2.GaussianBlur(np.clip(small, 0.0, 1.0), (0, 0), patch / 2.0)
    dark = small.min(axis=2)
    dark = cv2.erode(dark, np.ones((patch, patch), np.uint8))
    # The min filter leaves blocks; a blur of the same order turns them back
    # into the gradient that haze actually is.
    dark = cv2.GaussianBlur(dark, (0, 0), patch / 2.0)
    t = np.clip(1.0 - _DEHAZE_OMEGA * dark, _DEHAZE_TMIN, 1.0)
    if t.shape != (h, w):
        t = cv2.resize(t, (w, h), interpolation=cv2.INTER_LINEAR)
    return t


def _apply_dehaze(rgb: np.ndarray, dehaze: int, frame_long: float) -> np.ndarray:
    """Invert the haze model I = J*t + A*(1-t), or run it forwards for negative
    values, which puts atmosphere back into a frame that has none.

    The atmospheric light A is fixed at white rather than estimated from the
    frame. Estimating it is the textbook step and it is better on a single whole
    image — but A is a *global* statistic, so a 1:1 window would arrive at a
    different one than the full-frame preview and the two renders would not
    match. The contract here is that the preview is the export, so a slightly
    weaker dehaze identical at every zoom beats a better one that drifts. Fixing
    A also keeps the stage local, which is what lets `effect_padding` cover it.
    """
    amount = dehaze / 100.0
    t = _transmission(rgb, frame_long)[..., None]
    direct = (rgb - 1.0) / t + 1.0
    return rgb + amount * (direct - rgb)


_DENOISE_MAX_H = 12.0        # non-local-means strength at 100, in 8-bit levels
_DENOISE_CHROMA_SIGMA = 3.0  # chroma blur at 100, in pixels
_DENOISE_TEMPLATE = 5        # patch compared
_DENOISE_SEARCH = 11         # neighbourhood searched for similar patches


def _apply_denoise(rgb: np.ndarray, denoise: int) -> np.ndarray:
    """Luminance and chroma noise reduction, split because the two look nothing
    alike. Chroma noise is coloured blotches several pixels across, and the eye
    carries almost no chroma detail, so it can simply be blurred away. Luma
    noise has to go without the detail going with it — that part is non-local
    means, which averages a pixel with the pixels whose neighbourhoods resemble
    its own, so an edge is only ever averaged with other copies of that edge.

    This is the one stage deliberately *not* resolution-independent. Noise is a
    per-pixel quantity: a downscaled preview has already averaged most of it
    away and there is nothing left there to remove. The strength is in 8-bit
    levels at the array's own scale, so judge it at 1:1 — the same thing
    Lightroom asks of you, for the same reason.

    Non-local means needs 8-bit input, so luma makes a round trip through it.
    That costs at most a level out of 255, the tolerance the tone LUT already
    accepts.
    """
    amount = denoise / 100.0
    ycc = cv2.cvtColor(np.clip(rgb, 0.0, 1.0), cv2.COLOR_RGB2YCrCb)
    y8 = np.rint(ycc[..., 0] * 255.0).astype(np.uint8)
    y8 = cv2.fastNlMeansDenoising(y8, None, _DENOISE_MAX_H * amount,
                                  _DENOISE_TEMPLATE, _DENOISE_SEARCH)
    ycc[..., 0] = y8.astype(np.float32) / 255.0
    sigma = _DENOISE_CHROMA_SIGMA * amount
    if sigma > 0.1:
        ycc[..., 1:] = cv2.GaussianBlur(np.ascontiguousarray(ycc[..., 1:]),
                                        (0, 0), sigma)
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)


# ----- creative effects ---------------------------------------------------
#
# All four size themselves off `frame_long` — the long edge of the whole photo
# measured in the pixels of the array being graded — so a thumbnail, the editor
# preview, a 1:1 zoomed crop and the export all get the same *look*.

_BLUR_MAX_FRAC = 0.05    # lens blur radius at 100, as a fraction of the long edge
_MOTION_MAX_FRAC = 0.07  # motion blur length at 100
_GLOW_SIGMA_FRAC = 0.012
_PIXELATE_MAX_FRAC = 0.045
_KERNEL_CAP = 12         # kernels are built at most this big; the image is scaled instead


def _at_reduced(img: np.ndarray, radius: float, fn) -> np.ndarray:
    """Run a kernel op with the image downscaled so `radius` never exceeds
    _KERNEL_CAP. A 300 px bokeh on a 24 MP file costs the same as a 12 px one."""
    scale = min(1.0, _KERNEL_CAP / max(radius, 1e-6))
    h, w = img.shape[:2]
    if scale < 1.0:
        sw, sh = max(4, int(round(w * scale))), max(4, int(round(h * scale)))
        small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
        out = fn(small, radius * scale)
        return cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)
    return fn(img, radius)


def _disc_kernel(radius: float) -> np.ndarray:
    r = max(1, int(round(radius)))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    k = (xx * xx + yy * yy <= r * r).astype(np.float32)
    return k / float(k.sum())


def _apply_lens_blur(rgb: np.ndarray, blur: int, frame_long: float) -> np.ndarray:
    """Defocus with a disc kernel — the shape a real aperture makes, so out-of-
    focus highlights turn into circles instead of the mush a Gaussian gives.
    Filtering squared values lets highlights bloom the way clipped ones do."""
    radius = blur / 100.0 * _BLUR_MAX_FRAC * frame_long
    if radius < 0.6:
        return rgb

    def run(img: np.ndarray, r: float) -> np.ndarray:
        k = _disc_kernel(r)
        lit = cv2.filter2D(np.clip(img, 0.0, None) ** 2, -1, k, borderType=cv2.BORDER_REPLICATE)
        return np.sqrt(np.clip(lit, 0.0, None))

    return _at_reduced(rgb, radius, run)


def _apply_motion_blur(rgb: np.ndarray, motion: int, angle: float,
                       frame_long: float) -> np.ndarray:
    """Directional smear — a panned car, or speed added after the fact."""
    length = motion / 100.0 * _MOTION_MAX_FRAC * frame_long
    if length < 1.0:
        return rgb
    rad = np.radians(angle)
    dx, dy = float(np.cos(rad)), float(np.sin(rad))

    def run(img: np.ndarray, half: float) -> np.ndarray:
        n = max(1, int(round(half)))
        size = 2 * n + 1
        k = np.zeros((size, size), dtype=np.float32)
        p0 = (int(round(n - dx * n)), int(round(n - dy * n)))
        p1 = (int(round(n + dx * n)), int(round(n + dy * n)))
        cv2.line(k, p0, p1, 1.0, 1, lineType=cv2.LINE_AA)
        total = float(k.sum())
        if total <= 0:
            return img
        return cv2.filter2D(img, -1, k / total, borderType=cv2.BORDER_REPLICATE)

    return _at_reduced(rgb, length / 2.0, run)


def _apply_glow(rgb: np.ndarray, glow: int, frame_long: float) -> np.ndarray:
    """Bloom: isolate the highlights, spread them, screen them back on. Screen
    blending means it only ever lifts, never muddies the shadows."""
    amount = glow / 100.0
    if amount <= 0:
        return rgb
    thresh = 0.62
    y = _luma(np.clip(rgb, 0.0, 1.0))
    weight = np.clip((y - thresh) / (1.0 - thresh), 0.0, 1.0)[..., None]
    bright = np.clip(rgb, 0.0, 1.0) * weight
    sigma = max(1.0, _GLOW_SIGMA_FRAC * frame_long)
    spread = _at_reduced(bright, sigma, lambda im, s: cv2.GaussianBlur(im, (0, 0), max(0.6, s)))
    return 1.0 - (1.0 - rgb) * (1.0 - amount * np.clip(spread, 0.0, 1.0))


# A light leak: light reaching the film where it should not, through the back
# or past the gate. Where little of it arrives only the red-sensitive layer,
# nearest the base, records it; more reaches the green layer and turns it
# orange; where it is strong every layer is exposed and the core burns towards
# a yellow white. The stroke (the layer's alpha) says where the light came in,
# and a wide haze carries it past the stroke, as light scattering in the
# emulsion and the lens does.
_BURN_HAZE_FRAC = 0.04       # the haze's sigma, as a fraction of the long edge
_BURN_GAIN = 2.4             # light at full burn, as an exposure-like gain
_BURN_RAMP = np.array([[1.0, 0.10, 0.03],     # faint: the red layer alone
                       [1.0, 0.45, 0.10],     # orange
                       [1.0, 0.85, 0.55]],    # the core: every layer exposed
                      dtype=np.float32)


# A whole-photo leak is a shape the sliders draw: an ellipse, round at no
# length and a streak past the frame at full length, turned by the angle, with
# an edge the ragged slider tears and a falloff the softness slider widens.
# The ranges are a design judged by eye on real photos, not a measurement.
_LEAK_SIZE = (0.03, 0.40)     # half-width, as a share of the long edge, size 0..100
_LEAK_LENGTH = 1.6            # half-length added at full length, same units
_LEAK_OUTSIDE = 0.6           # at 0 or 100 the centre is past the edge by this share of the leak
_LEAK_POWER = (0.35, 1.6)     # the falloff's exponent, crisp to soft
_LEAK_HAZE = (0.5, 2.5)       # the haze's width against a layer's, crisp to soft
_LEAK_TEAR = 0.6              # how far a fully ragged edge moves the outline
_LEAK_WAVES = 6               # sinusoids in the ragged edge's noise
_BURN_DRAW = 4.0              # Shuffle: a bright place this many times as likely as a dark one
_BURN_GRID = 48               # the brightness map's long side, in cells


def reads_src(edit: dict[str, Any] | None) -> bool:
    """Whether a render of `edit` needs the whole ungraded frame (`src`): a
    layer selecting by tone."""
    return any(mask_reads_ranges(m) for m in normalize(edit)["masks"] if mask_is_active(m))


def _lerp(r: tuple[float, float], t: float) -> float:
    return r[0] + (r[1] - r[0]) * t


def _leak_haze(e: dict[str, Any]) -> float:
    return _lerp(_LEAK_HAZE, e["burn_soft"] / 100.0)


def _leak_noise(rng: np.random.Generator, p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Smooth noise in -1..1 over the leak's own coordinates (`p` along it,
    `q` across, each 1 at its edge), so the tears scale with the leak. A sum
    of sinusoids, evaluated per pixel, so any window is exactly its part."""
    total = np.zeros(np.broadcast_shapes(p.shape, q.shape), np.float32)
    weight = 0.0
    for _ in range(_LEAK_WAVES):
        f = rng.uniform(0.6, 2.6)
        a = rng.uniform(0.0, 2.0 * np.pi)
        total += (1.0 / f) * np.sin(2.0 * np.pi * f * (np.cos(a) * p + np.sin(a) * q)
                                    + rng.uniform(0.0, 2.0 * np.pi))
        weight += 1.0 / f
    return total / weight


def _leak_axes(e: dict[str, Any]) -> tuple[float, float, float]:
    """The leak's half-width and half-length, as shares of the long edge, and
    its angle in radians from running top to bottom."""
    half_w = _lerp(_LEAK_SIZE, e["burn_size"] / 100.0)
    return half_w, half_w + _LEAK_LENGTH * (e["burn_length"] / 100.0) ** 1.5, \
        float(np.radians(e["burn_angle"]))


def _leak_reach(half_w: float, half_l: float, th: float, axis: int) -> float:
    """How far the turned leak reaches from its centre across (axis 0) or down
    (axis 1)."""
    s, c = (np.sin(th), np.cos(th)) if axis == 0 else (np.cos(th), np.sin(th))
    return float(np.hypot(half_l * s, half_w * c))


def _leak_centre(t: float, side: float, reach: float) -> float:
    """A position slider, 0..1, to a centre along a side `side` long: from
    past one edge to past the other, by `_LEAK_OUTSIDE` of the leak's reach,
    so at either end part of it always comes in from there."""
    return -_LEAK_OUTSIDE * reach + (side + 2.0 * _LEAK_OUTSIDE * reach) * t


def _burn_leak(shape: tuple[int, int], roi: tuple[float, float, float, float],
               seed: int, e: dict[str, Any]) -> np.ndarray:
    """Where a leak on the whole photo comes in, 0..1, drawn by the leak
    sliders: centre (`burn_x`, `burn_y`, past the edges at either end so it can
    come in from one), `burn_size`, `burn_length` from a round island to a
    streak across the frame, `burn_angle` (0 runs top to bottom), `burn_soft`
    and `burn_ragged`. Which tears a ragged edge has comes from the photo's
    seed and `burn_shape`. In frame coordinates, measured in the long side so
    a round leak is round, and a window is the same part of it."""
    h, w = shape
    fw, fh = w / roi[2], h / roi[3]
    long_side = max(fw, fh)
    xs = (roi[0] + (np.arange(w, dtype=np.float32) + 0.5) * (roi[2] / w)) * (fw / long_side)
    ys = (roi[1] + (np.arange(h, dtype=np.float32) + 0.5) * (roi[3] / h)) * (fh / long_side)
    half_w, half_l, th = _leak_axes(e)
    cx = _leak_centre(e["burn_x"] / 100.0, fw / long_side, _leak_reach(half_w, half_l, th, 0))
    cy = _leak_centre(e["burn_y"] / 100.0, fh / long_side, _leak_reach(half_w, half_l, th, 1))
    dx, dy = xs[None, :] - cx, ys[:, None] - cy
    p = (dx * np.sin(th) + dy * np.cos(th)) / half_l
    q = (dx * np.cos(th) - dy * np.sin(th)) / half_w
    r = np.sqrt(p * p + q * q)
    rag = e["burn_ragged"] / 100.0
    rng = np.random.default_rng([seed, int(round(e["burn_shape"]))])
    edge_noise = _leak_noise(rng, p, q)
    glow_noise = _leak_noise(rng, 0.5 * p, 0.5 * q)
    r = r * (1.0 + _LEAK_TEAR * rag * edge_noise)
    alpha = np.clip(1.0 - r, 0.0, 1.0) ** _lerp(_LEAK_POWER, e["burn_soft"] / 100.0)
    # Light comes through a torn gap unevenly, so a ragged leak is patchy too.
    alpha = alpha * (1.0 - 0.5 * rag * (0.5 + 0.5 * glow_noise))
    return alpha.astype(np.float32)


def _burn_brightness(src: np.ndarray) -> np.ndarray:
    """Where the ungraded photo is bright, on a small grid over the whole frame:
    how far each cell's highlights reach above the midtones, 0..1."""
    h, w = src.shape[:2]
    k = 256.0 / max(h, w)
    small = cv2.resize(src, (max(1, round(w * k)), max(1, round(h * k))),
                       interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    hot = np.clip((cv2.transform(small, _LUMA_ROW) - 0.55) / 0.45, 0.0, 1.0)
    g = _BURN_GRID / max(h, w)
    return cv2.resize(hot, (max(1, round(w * g)), max(1, round(h * g))),
                      interpolation=cv2.INTER_AREA)


def suggest_leak(src: np.ndarray, rng: np.random.Generator) -> dict[str, float]:
    """Burn > Shuffle: a leak's sliders, at random but drawn towards where the
    ungraded photo `src` is bright, where a leak reads as part of the light.
    One of three kinds: an island, a streak across the frame, or light in from
    an edge. The client sets them on the sliders, so every render after is the
    sliders' and the leak can be tuned from there."""
    bright = _burn_brightness(src)
    gh, gw = bright.shape
    wgt = 1.0 + (_BURN_DRAW - 1.0) * (bright / bright.max() if bright.max() > 0 else bright)
    cell = int(rng.choice(gh * gw, p=(wgt / wgt.sum()).ravel()))
    x, y = (cell % gw + rng.random()) / gw, (cell // gw + rng.random()) / gh
    landscape = src.shape[1] >= src.shape[0]
    across = 0.0 if landscape else 90.0     # parallel to the short edges, as a frame gap
    kind = rng.random()
    if kind < 0.35:      # an island
        size, length, angle = rng.uniform(15, 45), rng.uniform(0, 25), rng.uniform(-90, 90)
    elif kind < 0.7:     # a streak across the frame
        size, length = rng.uniform(8, 35), rng.uniform(70, 100)
        angle = across + rng.uniform(-20, 20)
    else:                # in from a short edge, nearest the bright place
        size, length = rng.uniform(30, 60), rng.uniform(20, 60)
        angle = across + rng.uniform(-10, 10)
        if landscape:
            x = 0.0 if x < 0.5 else 1.0
        else:
            y = 0.0 if y < 0.5 else 1.0
    angle = (angle + 90.0) % 180.0 - 90.0
    leak = {"burn_size": round(size), "burn_length": round(length), "burn_angle": round(angle),
            "burn_soft": round(rng.uniform(25, 80)), "burn_ragged": round(rng.uniform(15, 80)),
            "burn_shape": int(rng.integers(0, 101))}
    # The sliders that put its centre on that place, through _leak_centre.
    half_w, half_l, th = _leak_axes(leak)
    long_side = max(src.shape[:2])
    for key, t, side, axis in (("burn_x", x, src.shape[1] / long_side, 0),
                               ("burn_y", y, src.shape[0] / long_side, 1)):
        reach = _leak_reach(half_w, half_l, th, axis)
        leak[key] = round(float(np.clip((t * side + _LEAK_OUTSIDE * reach)
                                        / (side + 2.0 * _LEAK_OUTSIDE * reach), 0.0, 1.0)) * 100)
    return leak


def _apply_burn(rgb: np.ndarray, alpha: np.ndarray, burn: float, color: float,
                frame_long: float, haze: float = 1.0) -> np.ndarray:
    """Add the leak's light over `rgb`. `alpha` is where it came in (this
    array's shape, 0..1). Light added to light saturates rather than clipping,
    1 - (1 - x) e^-g, so the core keeps its colour."""
    t = (alpha * (burn / 100.0)).astype(np.float32)
    sigma = max(1.0, _BURN_HAZE_FRAC * frame_long * haze)
    spread = _at_reduced(t, sigma, lambda im, s: cv2.GaussianBlur(im, (0, 0), max(0.6, s)))
    light = 0.7 * t + 0.9 * spread
    # How far along the ramp: the more light, the further from red; the colour
    # slider scales that, so -100 stays red even at the core.
    pos = np.clip(light * (2.0 * (1.0 + 0.8 * color / 100.0)), 0.0, 2.0)
    i = np.minimum(pos.astype(np.int32), 1)
    c = _BURN_RAMP[i] + (_BURN_RAMP[i + 1] - _BURN_RAMP[i]) * (pos - i)[..., None]
    return 1.0 - (1.0 - rgb) * np.exp(-_BURN_GAIN * light[..., None] * c)


def _apply_pixelate(rgb: np.ndarray, pixelate: int, frame_long: float,
                    origin_px: tuple[float, float]) -> np.ndarray:
    """Mosaic. `origin_px` is where this array starts inside the whole photo, so
    the block grid is anchored to the frame — a zoomed crop shows the same
    blocks in the same places as the full-frame render."""
    block = int(round(pixelate / 100.0 * _PIXELATE_MAX_FRAC * frame_long))
    if block < 2:
        return rgb
    h, w = rgb.shape[:2]
    ox = int(round(origin_px[0])) % block
    oy = int(round(origin_px[1])) % block
    padded = cv2.copyMakeBorder(rgb, oy, 0, ox, 0, cv2.BORDER_REPLICATE)
    ph, pw = padded.shape[:2]
    nh, nw = max(1, -(-ph // block)), max(1, -(-pw // block))
    small = cv2.resize(padded, (nw, nh), interpolation=cv2.INTER_AREA)
    big = cv2.resize(small, (nw * block, nh * block), interpolation=cv2.INTER_NEAREST)
    return np.ascontiguousarray(big[oy:oy + h, ox:ox + w])


def _apply_color(rgb: np.ndarray, vibrance: int, saturation: int) -> np.ndarray:
    """Saturate/desaturate by lerping each pixel toward its luma. Vibrance adds
    extra push weighted by (1 - current saturation), so already-vivid pixels
    (and skin) move less. No HSV round-trip, so no hue shift."""
    # Plane by plane with OpenCV: the channel max and min over an (h, w, 3)
    # array were two thirds of the basic panel's render time. In place on the
    # split planes, which are copies, so a 33 MP export holds one frame's worth
    # of temporaries here rather than three: the same operations in the same
    # order as y + factor * (c - y), so the same floats.
    y = _luma(rgb)
    r, g, b = cv2.split(rgb)
    factor = cv2.max(cv2.max(r, g), b)
    low = cv2.min(cv2.min(r, g), b)
    cv2.subtract(factor, low, dst=factor)
    del low
    np.clip(factor, 0.0, 1.0, out=factor)             # the saturation proxy
    np.subtract(1.0, factor, out=factor)
    factor *= vibrance / 100.0
    factor += 1.0 + saturation / 100.0
    for c in (r, g, b):
        c -= y
        c *= factor
        c += y
    return cv2.merge([r, g, b])


def _sharpen_params(e: dict[str, Any]) -> dict[str, int]:
    """The four sharpening sliders, in the shape the `sharpening` module wants."""
    return {"amount": e["sharpen"], "radius": e["sharpen_radius"],
            "detail": e["sharpen_detail"], "masking": e["sharpen_masking"]}


def _apply_sharpen(rgb: np.ndarray, e: dict[str, Any],
                   frame_long: float) -> np.ndarray:
    """Capture sharpening; the operator lives in `sharpening`.

    This replaced a bare unsharp mask — `rgb + amount * (rgb - blur(sigma=1))` —
    and the replacement is NOT the same picture. `sharpen` keeps its name and its
    scale so a saved edit loads unchanged, but at the same number the result now
    differs by about 6 levels on average and up to 40 on a hard edge, because the
    new operator clamps each pixel into the range of luma already present around
    it and the old one was free to overshoot. No setting of the other three
    reproduces the old look; the clamp is the point of it. That is a deliberate
    improvement to every edit that carries a sharpen value — halos it used to
    put there are gone — and it is recorded here because a non-destructive editor
    changing what a saved edit renders to is worth saying out loud.
    """
    return sharpening_mod.apply_sharpen(rgb, _sharpen_params(e), frame_long)


def _apply_vignette(rgb: np.ndarray, vignette: int, roi: tuple[float, float, float, float]) -> np.ndarray:
    """Radial corner darkening (-) or brightening (+); neutral at 0. The falloff
    is anchored to the whole frame, so a zoomed crop shows its true slice of the
    vignette rather than getting one of its own."""
    h, w = rgb.shape[:2]
    # Pixel centres, the same convention the masks use (`_grid`). linspace's
    # endpoint sampling put a crop's grid half a pixel off from the matching
    # slice of the full frame's, so the 1:1 view drifted from the export.
    gys, gxs = _grid(h, w, roi)
    ny, nx = 2.0 * gys - 1.0, 2.0 * gxs - 1.0
    d2 = (nx * nx + ny * ny) / 2.0  # 0 at centre, 1 at the corners
    factor = 1.0 + (vignette / 100.0) * d2
    return rgb * factor[..., None]


# ----- mask alpha ---------------------------------------------------------

def _smoothstep(t: np.ndarray) -> np.ndarray:
    """Hermite ease on an already-clipped [0,1] ramp — no hard edge on the falloff."""
    return t * t * (3.0 - 2.0 * t)


def _work_size(h: int, w: int, edge: int = _MASK_WORK_EDGE) -> tuple[int, int]:
    """Alpha-map resolution: the image size, capped at `edge`. Building
    the mask small and upscaling keeps cost flat in megapixels and makes the
    feather look identical on the preview and on the export."""
    scale = edge / max(h, w)
    if scale >= 1.0:
        return h, w
    return max(1, int(round(h * scale))), max(1, int(round(w * scale)))


def _mask_work_size(mask: dict[str, Any], h: int, w: int, fields: dict[str, np.ndarray] | None) -> tuple[int, int]:
    """`_work_size` for a mask: finer for one with an edge fitted to the photo's, which
    halved would be soft in an export and sharp at 1:1."""
    read = [(fields or {}).get(field_key(s)) for s in mask_shapes(mask) if s["type"] in ("auto", *FOUND_TYPES)]
    fine = any(f is not None and f.dtype == np.uint8 for f in read)
    return _work_size(h, w, _FITTED_WORK_EDGE if fine else _MASK_WORK_EDGE)


def _grid(sh: int, sw: int, roi: tuple[float, float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Normalized whole-frame coordinates of each pixel of an sh x sw array that
    covers `roi` of the frame. With the default roi this is just [0,1]."""
    x0, y0, rw, rh = roi
    ys = (y0 + (np.arange(sh, dtype=np.float32) + 0.5) / sh * rh)[:, None]
    xs = (x0 + (np.arange(sw, dtype=np.float32) + 0.5) / sw * rw)[None, :]
    return ys, xs


def _radial_alpha(m: dict[str, Any], sh: int, sw: int,
                  roi: tuple[float, float, float, float]) -> np.ndarray:
    gys, gxs = _grid(sh, sw, roi)
    ys = gys - m["cy"]
    xs = gxs - m["cx"]
    rad = np.radians(m["angle"])
    ca, sa = np.cos(rad, dtype=np.float32), np.sin(rad, dtype=np.float32)
    # Rotate in normalized space so the shape matches the ellipse the UI draws.
    u = (xs * ca + ys * sa) / m["rx"]
    v = (ys * ca - xs * sa) / m["ry"]
    dist = np.sqrt(u * u + v * v)
    f = max(m["feather"] / 100.0, 1e-3)
    return _smoothstep(np.clip((1.0 - dist) / f, 0.0, 1.0))


def _linear_alpha(m: dict[str, Any], sh: int, sw: int,
                  roi: tuple[float, float, float, float]) -> np.ndarray:
    vx, vy = m["x2"] - m["x1"], m["y2"] - m["y1"]
    denom = float(vx * vx + vy * vy)
    gys, gxs = _grid(sh, sw, roi)
    ys = gys - m["y1"]
    xs = gxs - m["x1"]
    t = np.clip((xs * vx + ys * vy) / denom, 0.0, 1.0)
    # Feather squeezes the ramp toward the midpoint: 100 = the full span, 0 = a line.
    f = max(m["feather"] / 100.0, 1e-3)
    return 1.0 - _smoothstep(np.clip((t - 0.5) / f + 0.5, 0.0, 1.0))


# Chained digests of a stroke list, by the identity of the (normalized, shared)
# list: entry k names strokes[:k + 1]. Worked out once a request rather than
# once for the alpha cache's key and again for the brush's own.
_DIGEST_MEMO: "OrderedDict[int, tuple[Any, list[bytes]]]" = OrderedDict()
_DIGEST_MEMO_MAX = 12      # a stroke list each, as _STROKES_MEMO holds


def _stroke_digests(strokes: list[dict[str, Any]]) -> list[bytes]:
    with _ALPHA_LOCK:
        hit = _DIGEST_MEMO.get(id(strokes))
        if hit is not None and hit[0] is strokes:
            return hit[1]
    h = hashlib.blake2b(digest_size=16)
    out = []
    for st in strokes:
        h.update(f"{st['radius']}|{st['erase']}".encode())
        h.update(np.asarray(st["points"], dtype=np.float64).tobytes())
        out.append(h.copy().digest())
    with _ALPHA_LOCK:
        _DIGEST_MEMO[id(strokes)] = (strokes, out)
        while len(_DIGEST_MEMO) > _DIGEST_MEMO_MAX:
            _DIGEST_MEMO.popitem(last=False)
    return out


# A brush's alpha after its first k strokes, for the k a later render starts
# from. While a stroke is painted, every draft carries the same finished strokes
# and one more point on the last; replaying all of them cost 12 ms a stroke on
# every draft, so painting got slower with every stroke laid down. Now a draft
# replays only the stroke under the pointer. Kept read-only; a render that
# continues from one works on a copy.
_BRUSH_PREFIX: "OrderedDict[bytes, np.ndarray]" = OrderedDict()
_BRUSH_PREFIX_MAX = 6


def _brush_alpha(m: dict[str, Any], sh: int, sw: int,
                 roi: tuple[float, float, float, float]) -> np.ndarray:
    """Replay the strokes in order: paint strokes union in, erase strokes take
    out, each softened by its own radius so feather scales with brush size."""
    strokes = m["strokes"]
    n = len(strokes)
    digests = _stroke_digests(strokes)
    head = f"{m['feather']}|{sh}x{sw}|{roi}|".encode()

    def after(k: int) -> bytes:
        return head + digests[k - 1]

    alpha, start = np.zeros((sh, sw), dtype=np.float32), 0
    with _ALPHA_LOCK:
        # All of them (nothing about the strokes changed), else all but the
        # last (the last is being painted).
        for k in (n, n - 1):
            hit = _BRUSH_PREFIX.get(after(k)) if k >= 1 else None
            if hit is not None:
                _BRUSH_PREFIX.move_to_end(after(k))
                alpha, start = hit.copy(), k
                break
    keep: list[tuple[bytes, np.ndarray]] = []
    f = m["feather"] / 100.0
    x0, y0, rw, rh = roi
    # Stroke coords are whole-frame fractions; map them into this window.
    for i in range(start, n):
        stroke = strokes[i]
        r_px = max(1.0, stroke["radius"] * sw / rw)
        layer = np.zeros((sh, sw), dtype=np.uint8)
        pts = np.array([[(p[0] - x0) / rw * sw, (p[1] - y0) / rh * sh]
                        for p in stroke["points"]], dtype=np.int32)
        cv2.polylines(layer, [pts], False, 255, thickness=int(round(2 * r_px)),
                      lineType=cv2.LINE_AA)
        # OpenCV thick lines have flat ends and mitre-free joins, so stamp a disc
        # at every sample: that is what gives the stroke round caps and corners.
        # Discs closer together than a third of the radius add nothing the
        # polyline has not already covered, and a wide brush over a long stroke
        # is thousands of them — skip those.
        step = max(1.0, r_px * 0.33)
        last = None
        for px, py in pts:
            if last is not None and abs(px - last[0]) + abs(py - last[1]) < step:
                continue
            last = (px, py)
            cv2.circle(layer, (int(px), int(py)), int(round(r_px)), 255, -1,
                       lineType=cv2.LINE_AA)
        # Always cap the far end, however the decimation fell.
        cv2.circle(layer, (int(pts[-1][0]), int(pts[-1][1])), int(round(r_px)), 255, -1,
                   lineType=cv2.LINE_AA)
        soft = layer.astype(np.float32) / 255.0
        if f > 0:
            # A wide brush means a wide feather, and a big-sigma Gaussian at
            # full size costs more than everything else in the mask put
            # together. Blur a downscaled copy instead — same result to within
            # a thousandth, and it is what the creative effects already do.
            sigma = max(0.6, f * r_px * 0.8)
            soft = _at_reduced(soft, sigma,
                               lambda im, s: cv2.GaussianBlur(im, (0, 0), max(0.3, s)))
        if stroke["erase"]:
            alpha *= 1.0 - soft
        else:
            alpha = np.maximum(alpha, soft)
        if i >= n - 2:   # after all but the last, and after all
            keep.append((after(i + 1), alpha.copy()))
    with _ALPHA_LOCK:
        for key, arr in keep:
            arr.flags.writeable = False
            _BRUSH_PREFIX[key] = arr
        while len(_BRUSH_PREFIX) > _BRUSH_PREFIX_MAX:
            _BRUSH_PREFIX.popitem(last=False)
    return alpha


# Alpha maps depend only on a mask's *shape*, never on its sliders — so moving
# an exposure slider re-uses them. That matters because a painted brush costs
# 20-400 ms to rasterize (every stroke point is a filled circle), and it was
# being rebuilt on every keystroke of a drag. Bounded: the work size caps the
# long edge at _MASK_WORK_EDGE, so an entry is at most a few MB.
_ALPHA_CACHE: "OrderedDict[bytes, np.ndarray]" = OrderedDict()
def _window_of(field: np.ndarray, sh: int, sw: int,
               roi: tuple[float, float, float, float]) -> np.ndarray:
    """Crop `roi` out of a whole-frame alpha and scale it to sh x sw.

    Shared by the pixel-derived mask sources. All compute their field over
    the whole photo, which is what makes them agree between the fit preview and
    a 1:1 window, so all need the same last step. A window starts where it starts,
    between two pixels of the field as a rule: cut at the nearest one, its edges sat up
    to half a field pixel from where the export has them, 3 px of a 33 MP frame.
    """
    fh, fw = field.shape[:2]
    if tuple(roi) == tuple(FULL_ROI):
        window = field if (fh, fw) == (sh, sw) else cv2.resize(field, (sw, sh), interpolation=cv2.INTER_LINEAR)
    else:
        sx, sy = roi[2] * fw / sw, roi[3] * fh / sh
        at = np.array([[sx, 0.0, roi[0] * fw + 0.5 * sx - 0.5], [0.0, sy, roi[1] * fh + 0.5 * sy - 0.5]])
        window = cv2.warpAffine(field, at, (sw, sh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                borderMode=cv2.BORDER_REPLICATE)
    return np.ascontiguousarray(window, dtype=np.float32)


def _range_alpha(mask: dict[str, Any], sh: int, sw: int,
                 roi: tuple[float, float, float, float],
                 src: np.ndarray | None) -> np.ndarray | None:
    """A mask's range refinement, or None when it carries none; for a range
    part, its selection.

    `src` is the whole photo, ungraded. Both of those matter. Whole, because the
    selection has to be the same one at every zoom. Ungraded, because a selection
    measured on graded pixels would move every time a slider did — and a
    luminance range in particular would then chase the exposure that is being
    set through it.
    """
    if mask["range_luma"] is None and mask["range_color"] is None:
        return None
    assert src is not None, (
        "a mask with a range refinement needs the whole ungraded frame: "
        "pass src= to render()")
    # The selector's own grid is the whole frame's mask grid, so the field is
    # identical whatever window is being rendered out of it.
    gh, gw = _work_size(*src.shape[:2])
    alpha = None
    if mask["range_luma"] is not None:
        alpha = rangemask_mod.luma_alpha(src, mask["range_luma"], (gh, gw))
    if mask["range_color"] is not None:
        col = rangemask_mod.color_alpha(src, mask["range_color"], (gh, gw))
        # Both present means both conditions: this tone AND this colour.
        alpha = col if alpha is None else alpha * col
    return _window_of(alpha, sh, sw, roi)


_AUTO_FEATHER_FRAC = 0.02   # blur radius at feather 100, as a fraction of the edge


def _auto_alpha(mask: dict[str, Any], sh: int, sw: int,
                roi: tuple[float, float, float, float],
                fields: dict[str, np.ndarray] | None) -> np.ndarray:
    """Crop and scale a whole-frame automatic mask, an object or a range of distances
    down to this render window.

    `fields` maps each one's `field_key` to its alpha over the whole photo, at whatever
    resolution the caller computed it, as floats from 0 to 1 or as bytes. See the note
    on MASK_TYPES for why it has to come from outside rather than be computed here.

    The feather is a share of the photo's long side, so at 1:1 it is as many of the
    window's pixels wider as the window is smaller than the photo.
    """
    key = field_key(mask)
    assert fields is not None and key in fields, (
        f"the {key!r} automatic mask needs its field supplied by the "
        f"caller: pass auto={{'{key}': alpha}} to render()"
    )
    field = fields[key]
    if field.dtype == np.uint8:
        field = cv2.multiply(field, 1.0 / 255.0, dtype=cv2.CV_32F)
    sigma = 0.0 if mask["type"] == "depth" else mask["feather"] / 100.0 * _AUTO_FEATHER_FRAC * max(field.shape)
    if sigma > 0.3:
        # On the whole of it, before the window is cut: what is just outside bleeds in.
        field = _at_reduced(field, sigma, lambda a, s: cv2.GaussianBlur(a, (0, 0), s))
    return np.clip(_window_of(field, sh, sw, roi), 0.0, 1.0)


# Entries are shapes, not masks, so a mask with parts holds one per shape.
_ALPHA_CACHE_MAX = 20
_ALPHA_LOCK = threading.Lock()


def _alpha_key(shape: dict[str, Any], sh: int, sw: int,
               roi: tuple[float, float, float, float]) -> bytes:
    """Everything that changes a shape's alpha, and nothing that doesn't. The
    mask's amount is not in it: that scales the whole stack, after the parts."""
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{shape['type']}|{shape['invert']}|{shape['feather']}"
             f"|{sh}x{sw}|{roi}".encode())
    if shape["type"] == "radial":
        h.update(np.asarray([shape[k] for k in ("cx", "cy", "rx", "ry", "angle")],
                            dtype=np.float64).tobytes())
    elif shape["type"] == "linear":
        h.update(np.asarray([shape[k] for k in ("x1", "y1", "x2", "y2")],
                            dtype=np.float64).tobytes())
    elif shape["type"] in ("auto", "range", *FOUND_TYPES):
        raise AssertionError(
            f"{shape['type']} masks depend on the pixels and are not cached here")
    else:
        h.update(_stroke_digests(shape["strokes"])[-1])
    return h.digest()


def _shape_alpha(shape: dict[str, Any], sh: int, sw: int,
                 roi: tuple[float, float, float, float],
                 auto: dict[str, np.ndarray] | None,
                 src: np.ndarray | None) -> np.ndarray:
    """One shape's alpha, a mask's own or one of its parts: its feather and its
    inversion, and nothing of the mask's (the parts, the range, the amount).

    A drawn shape is cached and shared, so treat the result as read-only. An
    automatic one is not cached at all: the cache is keyed on the numbers
    describing a shape, and those say nothing about which photo it is being
    applied to, so a hit would be plain wrong. It is a crop and a resize of a
    small field, which is cheaper than hashing the photo.
    """
    if shape["type"] in ("auto", "range", *FOUND_TYPES):
        alpha = (_range_alpha(shape, sh, sw, roi, src) if shape["type"] == "range"
                 else _auto_alpha(shape, sh, sw, roi, auto))
        return 1.0 - alpha if shape["invert"] else alpha

    key = _alpha_key(shape, sh, sw, roi)
    with _ALPHA_LOCK:
        hit = _ALPHA_CACHE.get(key)
        if hit is not None:
            _ALPHA_CACHE.move_to_end(key)
            return hit

    if shape["type"] == "radial":
        alpha = _radial_alpha(shape, sh, sw, roi)
    elif shape["type"] == "linear":
        alpha = _linear_alpha(shape, sh, sw, roi)
    else:
        alpha = _brush_alpha(shape, sh, sw, roi)
    if shape["invert"]:
        alpha = 1.0 - alpha
    alpha = alpha.astype(np.float32)
    alpha.flags.writeable = False   # it is shared; nobody may scribble on it

    with _ALPHA_LOCK:
        _ALPHA_CACHE[key] = alpha
        while len(_ALPHA_CACHE) > _ALPHA_CACHE_MAX:
            _ALPHA_CACHE.popitem(last=False)
    return alpha


def _combine(a: np.ndarray, b: np.ndarray, op: str) -> np.ndarray:
    """Stack part `b` onto the alpha `a` built so far. Always a new array, since
    either may be a shared cache entry."""
    if op == "add":
        return np.maximum(a, b)       # the union, as a brush's own strokes
    if op == "subtract":
        return a * (1.0 - b)
    assert op == "intersect", f"unknown part op {op!r}"
    return a * b


def _mask_alpha_at(mask: dict[str, Any], sh: int, sw: int,
                   roi: tuple[float, float, float, float] = FULL_ROI,
                   auto: dict[str, np.ndarray] | None = None,
                   src: np.ndarray | None = None) -> np.ndarray:
    """Build a mask's alpha at exactly sh x sw, covering `roi` of the frame.

    The result may be a shared cache entry (a lone drawn shape at full amount
    is returned as it is), so treat it as read-only.

    Inversion belongs to each shape and is applied before the range, for every
    kind: "outside this shape, but only these tones". Inverting the product
    instead would select the whole rest of the frame. An automatic mask once
    inverted after its range while the editor's tint inverted before it, so
    the two disagreed for that one combination; they now agree.
    """
    ranged = _range_alpha(mask, sh, sw, roi, src)
    if mask["type"] == "range":
        assert ranged is not None, "a range mask normalizes away without a range"
        # The range is this mask's shape here, not a refinement of one.
        alpha, ranged = (1.0 - ranged if mask["invert"] else ranged), None
    else:
        alpha = _shape_alpha(mask, sh, sw, roi, auto, src)
    for part in mask["parts"]:
        alpha = _combine(alpha, _shape_alpha(part, sh, sw, roi, auto, src), part["op"])
    if ranged is not None:
        alpha = alpha * ranged
    if mask["amount"] != 100:
        alpha = alpha * (mask["amount"] / 100.0)
    return alpha


def mask_alpha(mask: dict[str, Any], h: int, w: int,
               roi: tuple[float, float, float, float] = FULL_ROI,
               auto: dict[str, np.ndarray] | None = None,
               src: np.ndarray | None = None) -> np.ndarray:
    """Alpha map of a normalized mask for an h x w image: float32 in [0,1]."""
    sh, sw = _mask_work_size(mask, h, w, auto)
    alpha = _mask_alpha_at(mask, sh, sw, roi, auto, src)
    if (sh, sw) != (h, w):
        alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR)
    return alpha


def _full_edit_from_adj(adj: dict[str, Any], pv: int) -> dict[str, Any]:
    """Wrap a mask's local sliders in a full edit dict so `_grade` can run them,
    at the process version of the edit the mask belongs to."""
    e = dict(DEFAULT_EDIT)
    e["curve"] = [list(p) for p in DEFAULT_EDIT["curve"]]
    e.update(adj)
    if pv != 1:
        e["pv"] = pv
    return e


def _apply_masks(img: np.ndarray, masks: list[dict[str, Any]],
                 roi: tuple[float, float, float, float],
                 auto: dict[str, np.ndarray] | None = None,
                 src: np.ndarray | None = None,
                 frame_size: tuple[int, int] | None = None,
                 pv: int = 1,
                 luts: dict[str, dict[str, Any]] | None = None,
                 seed: int = 0, sel: np.ndarray | None = None,
                 hold: np.ndarray | None = None, over: np.ndarray | None = None,
                 headroom: bool = False) -> np.ndarray:
    """Blend a locally graded copy through each mask, in order. `img` is float32
    RGB clipped to [0,1] and is modified in place, as is `over`: the light past
    white that the photo's own tone stage left out of `img` (`tones.join`), which
    a layer that darkens brings back. A layer's look goes on its
    crop before the rest of its grade, as the photo's look does before the
    photo's (`luts` holds its table); its film grain is the photo's `seed`.
    `sel` is the photo as shot, where `img` is, for a layer's picked colours.

    `frame_size` (w, h) is the photo's own size, for a render of the whole
    frame at any scale: the mask grid is then the photo's, not this array's.
    Worked out from the array, a 1100 px draft got a grid a row shorter than
    the 2048 px preview it stands in for, so the cached masks of the one never
    served the other, and a brush was drawn again from nothing on every settle.
    """
    h, w = img.shape[:2]
    if frame_size is not None and roi == FULL_ROI:
        fw, fh = frame_size
        assert abs(fh / fw - h / w) < 0.01, \
            f"frame_size {frame_size} is not the shape of this {w}x{h} frame"
    else:
        fw, fh = w, h
    for m in masks:
        if not mask_is_active(m):
            continue
        sh, sw = _mask_work_size(m, fh, fw, auto)
        small = _mask_alpha_at(m, sh, sw, roi, auto, src)
        hit = small > 1.0 / 512.0
        rows, cols = np.flatnonzero(hit.any(axis=1)), np.flatnonzero(hit.any(axis=0))
        if not len(rows):
            continue
        # Grade only the mask's bounding box (padded by a work pixel, so the
        # upscaled falloff is fully covered) instead of the whole frame.
        sy0, sy1, sx0, sx1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
        y0, y1 = int(max(0, sy0 - 1) * h / sh), int(min(sh, sy1 + 1) * h / sh + 0.5)
        x0, x1 = int(max(0, sx0 - 1) * w / sw), int(min(sw, sx1 + 1) * w / sw + 0.5)
        y1, x1 = min(h, max(y1, y0 + 1)), min(w, max(x1, x0 + 1))

        if (sh, sw) == (h, w):
            alpha = small[y0:y1, x0:x1]
        else:
            alpha = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)[y0:y1, x0:x1]
        sub = img[y0:y1, x0:x1]
        # The sub-window's own place in the frame, so frame-relative effects
        # (vignette is global-only, but blur/mosaic sizing is not) stay honest.
        sub_roi = (roi[0] + x0 / w * roi[2], roi[1] + y0 / h * roi[3],
                   (x1 - x0) / w * roi[2], (y1 - y0) / h * roi[3])
        adj = _full_edit_from_adj(m["adj"], pv)
        # Hand the tone stage a frame, so that its white balance and curves are a
        # lookup instead of an interpolation over every float in the crop, about
        # five times faster: 8 bits up to process 3, codes with the light past
        # white put back from process 4. Only worth the conversion when that
        # stage has something to do. Not named `src`: that is the whole ungraded
        # frame every later mask's range refinement selects from.
        past = None if over is None else over[y0:y1, x0:x1]
        if adj["lut"] is None and not _sets_tone(adj):
            crop = sub.copy()
        elif pv >= 4:
            crop = tones_mod.join(sub, past)
        else:
            crop = cv2.convertScaleAbs(sub, alpha=255.0)
        if adj["lut"] is not None:
            crop = _apply_look(crop, adj["lut"], luts)
        crop, left = _tone_stage(crop, adj, sub_roi, headroom, keep_over=past is not None)
        graded = np.clip(_after_tone(crop, adj, sub_roi, seed,
                                     None if sel is None else sel[y0:y1, x0:x1],
                                     None if hold is None else hold[y0:y1, x0:x1]), 0.0, 1.0)
        img[y0:y1, x0:x1] = sub + (graded - sub) * alpha[..., None]
        if past is not None and _sets_tone(adj):
            past += ((1.0 if left is None else left) - past) * alpha[..., None]
        if adj["burn"]:
            # The haze reaches past the layer's box, so the leak is laid over
            # the whole array from the layer's whole alpha.
            whole = small if (sh, sw) == (h, w) else \
                cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
            frame_long = max(w / roi[2], h / roi[3])
            img[:] = np.clip(_apply_burn(img, whole, adj["burn"], adj["burn_color"],
                                         frame_long), 0.0, 1.0)
    return img


# ----- top-level render ---------------------------------------------------

# ----- optics (lens corrections and perspective) --------------------------
#
# Applied first, to the whole frame as it was decoded, before the repairs and
# the grade. Lightroom applies its lens and Transform panels at the same point,
# and for the same reasons. Lens vignetting is a falloff of the light the
# sensor received, so it is undone before any tone decision. Chromatic
# aberration is a misregistration of the channels, which sharpening would
# otherwise emphasise.
#
# The corrected frame is the frame. Masks, repairs, the white-balance picker
# and red-eye all store and read positions as fractions of it, which is what
# the editor shows, since it previews the corrected picture. So nothing
# downstream needs to know the optics exist, and the editor's
# original-to-display transform stays the affine one the tilt and crop make.
# Both corrections keep the frame's size, so a fraction means the same pixel
# before and after them.
#
# The cost is resampling: one pass for the lens (distortion and CA share a
# grid, see lens.apply_lens), one for a perspective, and the tilt's own
# afterwards. transform.py recommends folding its homography into the tilt's
# warp to save one. That would put masks in pre-transform coordinates, where
# the editor could not draw them with its affine transform, so it is not done.


#
# What the RAW's file says of its lens is a part of the same pass. It is not in the
# edit, which has only a switch for it: the caller, who knows which photo this is,
# hands it in as `lens_data`, None for a photo that has none.


def uses_lens_data(edit: dict[str, Any] | None) -> bool:
    """Whether an edit has its photo corrected with what the RAW says of its lens:
    since process 4 unless it says not to, before that only if it says so. A photo
    without such data is the same either way."""
    e = normalize(edit)
    return (e["lens"] or {}).get("profile", process_version(e) >= 4)


def with_lens_data(edit: dict[str, Any] | None, on: bool | None) -> dict[str, Any]:
    """`edit`, normalized, using the RAW's lens data or not, whichever its process
    would do by itself. None is for a photo that has no such data, and takes the
    setting out of the edit."""
    e = normalize(edit)
    since = process_version(e) >= 4
    e["lens"] = lens_mod.normalize({**(e["lens"] or {}), "profile": since if on is None else on}, since)
    return e


def optics_of(edit: dict[str, Any] | None) -> dict[str, Any]:
    """An edit with nothing in it but how its frame is corrected."""
    e = normalize(edit)
    return {"pv": process_version(e), "lens": e["lens"], "transform": e["transform"]}


def before(edit: dict[str, Any] | None) -> dict[str, Any]:
    """The edit that shows a photo before `edit`, to compare the two: nothing in it,
    but at the same process and with the RAW's lens data used or not as there, so
    that going from one to the other does not move the picture."""
    return with_lens_data({"pv": process_version(normalize(edit))}, uses_lens_data(edit))


def optics_is_neutral(e: dict[str, Any], lens_data: LensData | None = None) -> bool:
    """True when a normalized edit leaves the frame as it was taken: no lens
    correction, by hand or from the file, and no perspective."""
    return lens_mod.is_neutral(e["lens"]) and e["transform"] is None \
        and (lens_data is None or not uses_lens_data(e))


def optics_key(edit: dict[str, Any] | None, lens_data: LensData | None = None) -> str:
    """A short hash of the optics alone, or '' when there are none. What a
    caller keys a photo's corrected frames on: the grade changes on every
    slider drag and the optics almost never do."""
    e = normalize(edit)
    if optics_is_neutral(e, lens_data):
        return ""
    payload = json.dumps({"hand": None if lens_mod.is_neutral(e["lens"]) else e["lens"],
                          "file": lens_data is not None and uses_lens_data(e),
                          "transform": e["transform"], "since4": process_version(e) >= 4},
                         sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


def apply_optics(rgb: np.ndarray, edit: dict[str, Any] | None,
                 ca: tuple[float, float] | None = None,
                 lens_data: LensData | None = None) -> np.ndarray:
    """The lens corrections, then the perspective, on a WHOLE frame.

    `ca` is a precomputed automatic chromatic-aberration estimate; see
    `lens.apply_lens`.

    Back to the kind of frame it was after each, which keeps `_grade` on its
    lookup path. In 8 bits that also clips a lens-vignetting lift that pushes a
    bright corner past white; codes hold it.
    """
    e = normalize(edit)
    data = lens_data if uses_lens_data(e) else None
    out = rgb
    if process_version(e) >= 4 or data is not None:
        out = lens_mod.correct(out, data, e["lens"], ca)
    elif not lens_mod.is_neutral(e["lens"]):
        out = srgb_mod.from_float(lens_mod.apply_lens(srgb_mod.to_float(out), e["lens"], ca=ca), rgb.dtype)
    if e["transform"] is not None:
        out = transform_mod.apply_transform(out, e["transform"])
    return out


def captured_at(points: Any, frame: np.ndarray, edit: dict[str, Any] | None,
                lens_data: LensData | None = None) -> np.ndarray:
    """Where places in the frame `apply_optics` makes of the whole `frame` were in
    `frame` itself, both as fractions. A photo's faces and objects are kept where they
    were captured; everything in an edit is where the corrections put it."""
    e = normalize(edit)
    data = lens_data if uses_lens_data(e) else None
    h, w = frame.shape[:2]
    out = np.asarray(points, np.float64).reshape(-1, 2)
    if e["transform"] is not None:
        how = e["transform"]
        if how["upright"] != "off":      # asked for but not yet measured: a preset's
            how = transform_mod.resolve_upright(lens_mod.correct(frame, data, {**e["lens"], "ca_auto": False}), how)
        back = np.c_[out, np.ones(len(out))] @ np.linalg.inv(transform_mod.norm_matrix(how, w / h)).T
        out = back[:, :2] / back[:, 2:]
    return (lens_mod.read_at(out * [w, h] - 0.5, w, h, data, e["lens"]) + 0.5) / [w, h]


# ----- looks (colour LUTs) -------------------------------------------------
#
# A look sits under every slider, the way a profile sits under Lightroom's: the
# sliders then adjust the look rather than the look being laid over them. For a
# colour match that order is not a preference but a requirement. The match is
# fitted against this photo's ungraded pixels (`lut.fit_from_reference`), so it
# is only right when it is handed ungraded pixels.
#
# The edit holds a reference, not the table. A 33-point cube is 290 KB of
# base64, and one look applied across a shoot would put that in the db once per
# photo. The caller owns the tables, keyed by `lut.table_key`, and passes the
# ones an edit names to `render`.

_LUT_KEY_LEN = 16


def normalize_lut_ref(raw: Any) -> dict[str, Any] | None:
    """{key, name, amount}, or None when there is no look or it is at zero."""
    if not isinstance(raw, dict):
        return None
    key = raw.get("key")
    if not isinstance(key, str) or len(key) != _LUT_KEY_LEN \
            or any(c not in "0123456789abcdef" for c in key):
        return None
    try:
        amount = sliders_mod.tenth(min(100.0, max(0.0, float(raw.get("amount", 100)))))
    except (TypeError, ValueError):
        amount = 100
    if amount == 0:
        return None
    name = raw.get("name")
    return {"key": key, "amount": amount,
            "name": str(name)[:lut_mod.NAME_MAX] if isinstance(name, str) else ""}


def _apply_look(rgb: np.ndarray, ref: dict[str, Any],
                luts: dict[str, dict[str, Any]] | None) -> np.ndarray:
    """The look an edit names, on a frame, back to the same kind of frame.

    Back from floats for the reason `_repair` gives: `_grade`'s white balance and
    tone then stay one lookup. What the round trip costs is the look's own
    rounding, half a step.
    """
    assert luts is not None and ref["key"] in luts, (
        f"the edit names look {ref['key']} ({ref['name'] or 'unnamed'}) "
        "but the caller did not pass its table")
    params = {**luts[ref["key"]], "amount": ref["amount"]}
    # A table ends at white. What is past it is put back on what white became.
    rgb, over = tones_mod.split(rgb)
    out = lut_mod.apply_lut(srgb_mod.to_float(rgb), params)
    return srgb_mod.from_float(out, rgb.dtype) if over is None else tones_mod.join(out, over)


def _repair(rgb: np.ndarray, e: dict[str, Any],
            roi: tuple[float, float, float, float],
            fills: dict[str, np.ndarray] | None = None) -> np.ndarray:
    """Red-eye and healing, before anything tonal.

    These two repair the captured image; everything after them interprets it.
    Getting the order wrong is not cosmetic. A red pupil left in place is
    amplified by every stage that follows — vibrance finds it, the curve lifts
    it, a colour-range mask keys off it — and a heal applied after a grade
    diffuses from pixels a curve has already crushed, baking the grade into the
    repair so that changing the curve afterwards leaves a patch that no longer
    matches its surroundings.

    Both modules want float32, and the round trip back to the frame's own kind is
    on purpose: it lets `_grade`'s white-balance-and-tone step stay a lookup rather
    than an interpolation over every float in the frame, which is the difference
    between about 1 ms and 340 ms on a 2048 px frame. The cost is at most a level
    out of 255 — the same tolerance the module already documents for a mask
    grading an already-graded crop.
    """
    if e["redeye"] is None and e["healing"] is None:
        return rgb
    work = srgb_mod.to_float(rgb)
    # Fixed order so a render is reproducible. The two are independent in
    # practice: a heal over a corrected pupil would simply replace it.
    if e["redeye"] is not None:
        work = redeye_mod.apply_redeye(work, e["redeye"], roi)
    if e["healing"] is not None:
        work = healing_mod.apply_healing(work, e["healing"], roi, fills=fills)
    return srgb_mod.from_float(work, rgb.dtype)


# The frame as it enters the grade: repaired, retouched and with its look.
# None of that moves when a slider does, and on a 2048 px preview it is 60 ms
# for a look, 50 for skin smoothing, 15 for a few heals, paid on every frame of
# a drag. Kept for the caller's key (the photo and which of its arrays), plus
# everything else those stages read. A hit also needs the very same input array
# and faces, so a photo decoded afresh after a re-score cannot be answered with
# the old pixels.
_PREGRADE_CACHE: "OrderedDict[tuple, tuple[np.ndarray, Any, np.ndarray]]" = OrderedDict()
_PREGRADE_CACHE_MAX = 4
_PREGRADE_LOCK = threading.Lock()


def _same_faces(a: list[dict[str, Any]] | None, b: list[dict[str, Any]] | None) -> bool:
    return a is b or (a is not None and b is not None and len(a) == len(b)
                      and all(x is y for x, y in zip(a, b)))


def _pregrade_stages_active(e: dict[str, Any]) -> bool:
    return any(e[k] is not None for k in ("redeye", "healing", "lut")) \
        or not portrait_mod.tone_is_neutral(e["portrait"])


def _pregrade(rgb: np.ndarray, e: dict[str, Any], roi: tuple[float, float, float, float],
              faces: list[dict[str, Any]] | None,
              luts: dict[str, dict[str, Any]] | None,
              cache_key: str | None, given: np.ndarray,
              fills: dict[str, np.ndarray] | None = None) -> np.ndarray:
    """Repairs, then skin smoothing, then the look, on the frame.

    `given` is the array the caller handed `render`, before the optics made
    `rgb` out of it: the one a cached result is checked against. The optics
    are in the key, and are a function of it.
    """
    if not _pregrade_stages_active(e):
        return rgb
    key = None
    if cache_key is not None:
        # Only the part of the portrait panel this stage reads, so dragging a
        # shape slider (applied after the grade) keeps the smoothed skin.
        stages = json.dumps({**{k: e[k] for k in ("redeye", "healing", "lut")},
                             "portrait": portrait_mod.tone_params(e["portrait"])},
                            sort_keys=True, separators=(",", ":"))
        key = (cache_key, rgb.shape, tuple(roi), stages)
        with _PREGRADE_LOCK:
            hit = _PREGRADE_CACHE.get(key)
            if hit is not None and hit[0] is given and _same_faces(hit[1], faces):
                _PREGRADE_CACHE.move_to_end(key)
                return hit[2]
    img = _repair(rgb, e, roi, fills)
    # Retouching before the look and the grade, as a retoucher works on the
    # capture before any colour: and after the repairs, so a healed spot is
    # not smoothed into its surroundings before it has gone.
    if not portrait_mod.tone_is_neutral(e["portrait"]):
        assert faces is not None, "smoothing skin needs the caller's portrait.analyze faces"
        img = srgb_mod.from_float(portrait_mod.apply_portrait(srgb_mod.to_float(img), e["portrait"],
                                                              faces, roi), rgb.dtype)
    if e["lut"] is not None:
        img = _apply_look(img, e["lut"], luts)
    if key is not None:
        img.flags.writeable = False     # shared with later renders
        with _PREGRADE_LOCK:
            _PREGRADE_CACHE[key] = (given, faces, img)
            while len(_PREGRADE_CACHE) > _PREGRADE_CACHE_MAX:
                _PREGRADE_CACHE.popitem(last=False)
    return img


def _grade(img: np.ndarray, e: dict[str, Any],
           roi: tuple[float, float, float, float] = FULL_ROI,
           seed: int = 0, sel: np.ndarray | None = None,
           hold: np.ndarray | None = None) -> np.ndarray:
    """Run the adjustment stages of a normalized edit over float32 RGB in [0,1].
    Shared by the global pass and by every local mask (masks reuse the same maths
    on their own slider values, so a local +1 EV means what a global +1 EV means).
    The result may sit slightly outside [0,1]; the caller clips.

    `sel` is the photo as shot where `img` is, which the mixer's picked colours
    select on (see `_apply_points`); needed only when the edit has some.
    `hold` is where `img` is a face's skin (see `skin_hold`), for process 3
    grain that keeps off it."""
    img, _ = _tone_stage(img, e, roi, img.dtype == np.uint16)
    return _after_tone(img, e, roi, seed, sel, hold)


def _after_tone(img: np.ndarray, e: dict[str, Any],
                roi: tuple[float, float, float, float] = FULL_ROI,
                seed: int = 0, sel: np.ndarray | None = None,
                hold: np.ndarray | None = None) -> np.ndarray:
    """`_grade` from its colour and detail stages on."""
    h, w = img.shape[:2]
    # The whole photo's size in this array's pixels. Effects size themselves off
    # it so they look the same at any render resolution, and `origin` is where
    # this array starts inside that frame.
    frame_w, frame_h = w / roi[2], h / roi[3]
    frame_long = max(frame_w, frame_h)
    origin = (roi[0] * frame_w, roi[1] * frame_h)

    if e["dehaze"]:
        img = _apply_dehaze(img, e["dehaze"], frame_long)
    if e["denoise"]:
        img = _apply_denoise(img, e["denoise"])
    if e["texture"]:
        img = _apply_texture(img, e["texture"], frame_long)
    if e["clarity"]:
        img = _apply_clarity(img, e["clarity"], frame_long)
    # The mixer before vibrance and saturation: it decides what each colour is,
    # and those two then decide how much of all of them there is.
    if _hsl_sets(e["hsl"], _HSL_MOVES):
        img = _apply_hsl(img, e["hsl"], process_version(e))
    # Clean after the mixer's moves, so a band turned towards blue is cleaned as
    # the blue it became, and before the picked colours, which then stack on it.
    if e["clean"] or _hsl_sets(e["hsl"], ("clean",)):
        img = _apply_clean(img, e["clean"], e["hsl"])
    if points_active(e["points"]):
        assert sel is not None, "picked colours select on the photo as shot: pass `sel`"
        img = _apply_points(img, e["points"], sel, process_version(e))
    # The wheels after the mixer: the mixer says what a colour is, the wheels
    # then push a whole tonal region somewhere regardless of what was there.
    if e["grading"] is not None:
        img = grading_mod.apply_grading(img, e["grading"])
    if e["vibrance"] or e["saturation"]:
        img = _apply_color(img, e["vibrance"], e["saturation"])
    # Optical effects last, in the order a camera would produce them: defocus
    # and smear happen at the lens, bloom is light spilling, sharpen is capture,
    # vignette is falloff, and the mosaic is a deliberate post step on top.
    if e["blur"]:
        img = _apply_lens_blur(img, e["blur"], frame_long)
    if e["motion"]:
        img = _apply_motion_blur(img, e["motion"], e["motion_angle"], frame_long)
    if e["glow"]:
        img = _apply_glow(img, e["glow"], frame_long)
    if e["sharpen"]:
        img = _apply_sharpen(img, e, frame_long)
    if e["vignette"]:
        img = _apply_vignette(img, e["vignette"], roi)
    # The capture medium goes on after the frame-wide falloff and before the
    # mosaic, which is a deliberate post step rather than part of the photograph.
    if e["film"] is not None:
        img = film_mod.apply_film(np.clip(img, 0.0, 1.0), e["film"], roi, seed,
                                  pv=process_version(e), hold=hold)
    if e["pixelate"]:
        img = _apply_pixelate(img, e["pixelate"], frame_long, origin)
    return img


# ----- skin tone ----------------------------------------------------------
#
# The portrait panel's Skin tone holds each face's skin against the colour
# edits (see the skintone module). What it holds the skin to is the same render
# with those edits left out, and these are they: everything that decides what
# colour a pixel is rather than how bright, the look and film included. The
# master curve and every tonal slider stay, so the reference is lit as the
# render is and only its colour differs.

_COLOUR_SCALARS = ("temp", "tint", "vibrance", "saturation", "clean")
_IDENTITY_CURVE = [[0.0, 0.0], [1.0, 1.0]]


def colour_neutral(e: dict[str, Any]) -> dict[str, Any]:
    """A normalized edit with its colour edits left out."""
    out = {**e, **{k: 0 for k in _COLOUR_SCALARS}, "hsl": None, "points": None,
           "grading": None, "lut": None, "film": None}
    for k in _CHANNEL_CURVES:
        out[k] = [list(p) for p in _IDENTITY_CURVE]
    return out


def _colour_is_neutral(e: dict[str, Any]) -> bool:
    return (not any(e[k] for k in _COLOUR_SCALARS)
            and e["hsl"] is None and not points_active(e["points"]) and e["grading"] is None
            and e["lut"] is None and e["film"] is None
            and all(_curve_is_identity(e[k]) for k in _CHANNEL_CURVES))


def _hold_skin(img: np.ndarray, rgb: np.ndarray, e: dict[str, Any],
               roi: tuple[float, float, float, float], faces: list[dict[str, Any]],
               auto: dict[str, np.ndarray] | None, cache_key: str | None, given: np.ndarray,
               fills: dict[str, np.ndarray] | None, seed: int) -> np.ndarray:
    """`img`, the graded frame, with each face's skin held to the reference
    (in place: `img` is the render's own)."""
    assert auto is not None and "body" in auto, \
        "holding skin tones needs the caller's 'body' segmentation field: pass auto={'body': alpha}"
    h, w = img.shape[:2]
    held = portrait_mod.skin_weights(e["portrait"], faces, _window_of(auto["body"], h, w, roi), roi)
    if held is None:
        return img
    ref_e = colour_neutral(e)
    ref = _grade(_pregrade(rgb, ref_e, roi, faces, None, cache_key, given, fills), ref_e, roi, seed)
    box, weight = held
    return skintone_mod.protect(img, np.clip(ref, 0.0, 1.0), box, weight)


def effect_padding(edit: dict[str, Any] | None, frame_long: float,
                   faces: list[dict[str, Any]] | None = None) -> float:
    """How many pixels of neighbourhood a render of one window needs.

    Blur, smear and bloom pull in pixels from outside the window, so cutting a
    crop exactly to the viewport would leave a seam at its edge. Only the
    effects actually in use matter: a plain tone edit needs a handful of pixels
    for clarity, not the worst-case radius, and at 1:1 that difference is most
    of the work.
    """
    e = normalize(edit)

    film_need = film_mod.padding(e.get("film"), frame_long)
    by_area = process_version(e) >= 4

    def for_adj(a: dict[str, Any]) -> float:
        need = 0.0
        if by_area and (a["highlights"] or a["shadows"]):
            need = max(need, tones_mod.padding(frame_long))
        if a.get("blur"):
            need = max(need, a["blur"] / 100.0 * _BLUR_MAX_FRAC * frame_long)
        if a.get("motion"):
            need = max(need, a["motion"] / 100.0 * _MOTION_MAX_FRAC * frame_long / 2.0)
        if a.get("glow"):
            need = max(need, _GLOW_SIGMA_FRAC * frame_long * 3.0)
        if a.get("burn"):
            # The whole photo's leak has its own haze; a layer's is plain.
            haze = _leak_haze(a) if "burn_soft" in a else 1.0
            need = max(need, _BURN_HAZE_FRAC * frame_long * 3.0 * haze)
        if a.get("clarity"):
            # _lowfreq blurs at sigma 8 on a 512-long working copy.
            need = max(need, 8.0 * 3.0 * frame_long / 512.0)
        if a.get("texture"):
            need = max(need, _TEXTURE_SIGMA * 3.0 * frame_long / _TEXTURE_WORK_EDGE)
        if a.get("dehaze"):
            # The min filter's window, plus the blur that smooths it, at scale.
            patch = _DEHAZE_PATCH_FRAC * _DEHAZE_WORK_EDGE
            need = max(need, patch * 2.0 * frame_long / _DEHAZE_WORK_EDGE)
        if a.get("denoise"):
            # Fixed in pixels, not in frame fractions: see _apply_denoise.
            need = max(need, float(_DENOISE_SEARCH + _DENOISE_TEMPLATE))
        if a.get("sharpen"):
            need = max(need, sharpening_mod.padding(
                {"amount": a["sharpen"],
                 "radius": a.get("sharpen_radius", DEFAULT_EDIT["sharpen_radius"]),
                 "detail": a.get("sharpen_detail", DEFAULT_EDIT["sharpen_detail"]),
                 "masking": a.get("sharpen_masking", DEFAULT_EDIT["sharpen_masking"])},
                frame_long))
        return need

    # `w` and `h` are not both known here — callers pass only the long edge —
    # and a heal's radius is normalized against the width, so handing the long
    # edge in for both is the conservative bound. Overestimating costs a slightly
    # larger patch; underestimating would show a seam.
    repair_need = max(healing_mod.padding(e["healing"], int(frame_long), int(frame_long)),
                      redeye_mod.padding(e["redeye"], int(frame_long), int(frame_long)))
    # The long edge again stands in for the width: faces are sized against it.
    portrait_need = portrait_mod.padding(e["portrait"], faces, frame_long)
    pad = max(for_adj(e), film_need, repair_need, portrait_need)
    for m in e["masks"]:
        if mask_is_active(m):
            pad = max(pad, for_adj(m["adj"]), film_mod.padding(m["adj"]["film"], frame_long))
    # The warp reads pixels that every stage before it has finished, so its
    # reach adds to theirs rather than standing beside it.
    pad += reshape_mod.padding(e["portrait"], faces, frame_long)
    # A few pixels for rounding and for the resampling at a patch's edge. The
    # stages with a real reach — blur, smear, bloom, clarity, texture, dehaze,
    # denoise, sharpening — report theirs in `for_adj`, so this is only the slack
    # on top. Raising it is not free: it changes the patch size, which moves the
    # grid a mask's alpha is built on, which costs byte-exactness on a pure crop
    # (see test_a_window_matches_the_same_part_of_the_whole_render).
    return pad + 4.0


def render(rgb: np.ndarray, edit: dict[str, Any] | None,
           roi: tuple[float, float, float, float] = FULL_ROI,
           meta: dict[str, Any] | None = None,
           with_watermark: bool = True,
           geometry: bool = True,
           auto: dict[str, np.ndarray] | None = None,
           src: np.ndarray | None = None,
           luts: dict[str, dict[str, Any]] | None = None,
           optics: bool = True,
           faces: list[dict[str, Any]] | None = None,
           cache_key: str | None = None,
           ca: tuple[float, float] | None = None,
           frame_size: tuple[int, int] | None = None,
           fills: dict[str, np.ndarray] | None = None,
           lens_data: LensData | None = None) -> np.ndarray:
    """Apply `edit` to an RGB frame, of either kind `srgb` describes, and return
    a new uint8 one. A neutral edit returns a uint8 frame unchanged (no copy),
    unless there is a lens to undo.

    AI denoise is not done here: `rgb` is the frame it has been done to already
    (see `DEFAULT_EDIT`).

    `roi` is (x0, y0, w, h) in normalized coordinates saying where `rgb` sits
    inside the whole photo — pass it when grading a crop (the 1:1 editor view)
    so masks, the vignette and every frame-relative effect land where they would
    in the full-frame render. The default says `rgb` *is* the whole photo.

    `geometry` runs the straighten-and-crop stage, so `rgb` must then be a whole
    frame. Pass False when the caller is handing over a window and will place it
    itself — that is the ROI path, which grades a patch of the original and warps
    it. It defaults to True because a forgotten True crops something already
    cropped, which is obvious, while a forgotten False would quietly drop the crop
    out of an export.

    The order is grade, then geometry, then watermark, and it matters:

      - the grade (masks included) is measured against the *original* frame, so
        cropping later does not drag a mask off the thing it was drawn on;
      - the watermark goes on afterwards and is placed against the frame that
        comes out, because a signature belongs on the picture you end up with.

    `auto` supplies the fields any automatic mask needs: a dict from group name
    (see `segment.CLASS_GROUPS`) to that group's alpha over the WHOLE photo,
    computed from the ORIGINAL pixels. It is the caller's job because only the
    caller knows which photo this is and can cache per photo; see the note on
    MASK_TYPES for why neither constraint can be met from in here. An active
    automatic mask whose field is missing raises rather than quietly grading
    nothing.

    `src` is the whole photo, ungraded, for any mask carrying a range
    refinement. It must be the SAME array for every render of a photo — the
    caller's cached preview decode is the right choice, not the full-resolution
    frame for an export and the preview for a preview, because the selector is
    measured on a fixed grid derived from whatever it is handed and two different
    inputs would select two slightly different things.

    `luts` maps a look's key to its table (see "looks"), and must hold the one
    the edit names; an edit whose look is missing raises rather than rendering
    as if it had none.

    `faces` is `portrait.analyze` of the whole corrected frame, for the
    portrait panel's retouching and reshaping: the caller's to compute and
    cache, like `auto`, and required whenever that panel is set (an empty list
    says there are no faces).

    `fills` maps the name of each AI heal's patch to the patch (see
    `aifill`), for every one the edit's healing names: the caller's to load, as
    it keeps them beside the project.

    `frame_size` is the photo's (w, h), for a caller that renders the whole
    frame at several scales, as the editor does: masks are then built on the
    photo's own grid at every scale (see `_apply_masks`).

    `ca` hands the optics an automatic chromatic-aberration estimate the
    caller already has (see `lens.apply_lens`), rather than one made afresh
    from `rgb`.

    `lens_data` is what the photo's RAW says of its lens (`lensdata.of`), None for
    a photo with none. The caller's to pass wherever it has the optics applied: an
    edit does not know which photo it is on.

    `optics=False` is for a caller that has already applied the lens and
    perspective corrections (`apply_optics`) to the whole frame, which it must
    to render a window: those corrections move pixels across the frame, so they
    cannot be applied to a piece of it.

    `cache_key` names `rgb` (the photo, and which of the caller's arrays of it)
    for a caller that renders the same array over and over, as the live editor
    does: what comes before the grade (repairs, skin smoothing, the look) is
    then kept between renders. It is only a name; a hit also needs the same
    array object and the same faces.

    `meta` is the photo's shooting info (see `exifinfo`), used to fill the
    watermark's tokens. `with_watermark=False` grades without stamping, for
    callers that measure the result rather than show it — focus peaking would
    read a signature's crisp lettering as the sharpest thing in the frame.
    """
    e = normalize(edit)
    corrects = optics and not optics_is_neutral(e, lens_data)
    if is_neutral(e) and not corrects:
        return tones_mod.to_levels(rgb)
    given = rgb
    if corrects:
        assert roi == FULL_ROI, \
            "lens and perspective corrections need the whole frame; apply_optics " \
            "to it first and pass optics=False for a window"
        rgb = apply_optics(rgb, e, ca, lens_data)

    if process_version(e) < 4:
        rgb = tones_mod.split(rgb)[0]     # those know nothing past white
    headroom = srgb_mod.is_codes(rgb.dtype)

    do_geom = geometry and not geometry_is_neutral(e)
    if do_geom:
        assert roi == FULL_ROI, \
            "geometry needs the whole frame; pass geometry=False for a window"
    stamp = e["watermark"] if with_watermark else None
    assert not (stamp is not None and not geometry and not geometry_is_neutral(e)), \
        "a window cannot be stamped here: only its caller knows where it sits " \
        "in the cropped frame. Stamp it yourself with watermark.render()."
    # Geometry excluded: on its own it leaves nothing for the tonal stages to do.
    tone_neutral = is_neutral({**e, **_NOT_TONE})
    if tone_neutral and stamp is None and not do_geom:
        return tones_mod.to_levels(rgb)

    if tone_neutral:
        out = tones_mod.to_levels(rgb)
    else:
        # Hand `_grade` the frame itself so it can take the lookup path.
        # Grain must be the same grain every time this photo is rendered, so it
        # is seeded from the photo rather than from chance.
        seed = film_mod.seed_for(str((meta or {}).get("file") or ""))
        pkey = None if cache_key is None else f"{cache_key}|{optics_key(e, lens_data)}"
        hold = None
        if _film_holds_skin(e):
            assert faces is not None, \
                "process 3 grain keeps off skin: pass the caller's portrait.analyze faces"
            hold = portrait_mod.skin_alpha(faces, rgb.shape, roi)
        img = _pregrade(rgb, e, roi, faces, luts, pkey, given, fills)
        picks = points_active(e["points"]) or any(points_active(m["adj"]["points"]) for m in e["masks"])
        shot = tones_mod.to_levels(rgb) if picks else None
        img, over = _tone_stage(img, e, roi, headroom, keep_over=_layers_reach_past_white(e))
        img = _after_tone(img, e, roi, seed, sel=shot, hold=hold)
        if e["burn"]:
            frame_long = max(img.shape[1] / roi[2], img.shape[0] / roi[3])
            img = _apply_burn(img, _burn_leak(img.shape[:2], roi, seed, e), e["burn"],
                              e["burn_color"], frame_long, _leak_haze(e))
        img = np.clip(img, 0.0, 1.0)
        # Before the masks: what a mask does to a face is meant, and is left be.
        if not portrait_mod.skin_tone_is_neutral(e["portrait"]) and not _colour_is_neutral(e):
            assert faces is not None, "holding skin tones needs the caller's portrait.analyze faces"
            img = _hold_skin(img, rgb, e, roi, faces, auto, pkey, given, fills, seed)
        if e["masks"]:
            img = _apply_masks(img, e["masks"], roi, auto, src, frame_size, process_version(e),
                               luts, seed, sel=shot, hold=hold, over=over, headroom=headroom)
        # The face's shape last, so that everything placed on the face (its
        # retouching, heals and masks) moves with it; see the reshape module.
        if reshape_mod.is_active(e["portrait"]):
            assert faces is not None, "reshaping a face needs the caller's portrait.analyze faces"
            img = reshape_mod.apply_reshape(img, e["portrait"], faces, roi)
        out = _to_u8(img)
    if do_geom:
        out = apply_geometry(out, e)
    if stamp is not None:
        # FULL_ROI once cropped: `out` is now the whole of the frame that ships.
        out = watermark_mod.render(out, stamp, meta, FULL_ROI if do_geom else roi)
    return out


BAND_WORKERS = 4        # threads a banded render grades on
_BANDS_PER_WORKER = 2   # more bands than threads, so fewer bands' floats are alive at once
_BAND_ROWS_MIN = 256    # thinner than this a band is mostly its own padding
_BAND_PAD_SHARE = 0.5   # padding may add at most this share of the frame's rows


def _band_count(e: dict[str, Any], h: int, pad: int, workers: int) -> int:
    """How many bands a normalized edit is graded in; under 2 means whole.

    Whole when banding would not be close to the whole render, or not quicker:
      - dehaze, anywhere: its haze map is estimated on a reduced copy of what it
        is given, and a band's copy falls on a different grid than the frame's,
        which put a line of up to 6 levels along every band edge on a 33 MP
        photo (31 with clarity and a contrasty grade on top);
      - a brush: a band rasterizes its strokes on its own grid, and the soft
        edges moved by up to 21 levels;
      - denoise: OpenCV already runs it on every core, so bands only fought
        it for them (2.2 times slower with a glow and heals alongside);
      - a reach so wide that the padding would be most of what is graded (a
        strong glow or clarity on a small frame): the band count is cut until
        the padding adds at most `_BAND_PAD_SHARE` of the rows.
    """
    tone_neutral = is_neutral({**e, **_NOT_TONE})
    active = [m for m in e["masks"] if mask_is_active(m)]
    if tone_neutral or workers < 2 or e["dehaze"] or e["denoise"] \
            or any(m["adj"]["dehaze"] or m["adj"]["denoise"]
                   or any(s["type"] == "brush" for s in mask_shapes(m))
                   for m in active):
        return 1
    n = min(workers * _BANDS_PER_WORKER, h // _BAND_ROWS_MIN)
    if pad > 0:
        n = min(n, 1 + int(_BAND_PAD_SHARE * h / (2 * pad)))
    return n


def render_bands(rgb: np.ndarray, edit: dict[str, Any] | None,
                 meta: dict[str, Any] | None = None,
                 with_watermark: bool = True,
                 auto: dict[str, np.ndarray] | None = None,
                 src: np.ndarray | None = None,
                 luts: dict[str, dict[str, Any]] | None = None,
                 faces: list[dict[str, Any]] | None = None,
                 workers: int = BAND_WORKERS,
                 fills: dict[str, np.ndarray] | None = None,
                 ca: tuple[float, float] | None = None,
                 lens_data: LensData | None = None) -> np.ndarray:
    """`render` of a whole frame, graded in horizontal bands on `workers` threads.

    For a big render made once, the export: numpy runs a stage on one core, and
    a 33 MP frame spent one to two seconds on one core while the rest idled.
    Each band is graded as a window of the frame through the `roi` contract the
    1:1 view already relies on, padded by `effect_padding` so whatever a stage
    reaches for past the band's edge is there; NumPy and OpenCV let go of the
    GIL for the pixel work, so the bands run side by side. With more bands than
    threads, only a few bands' float temporaries exist at a time rather than
    the whole frame's. The optics go first and the geometry and the watermark
    last, on the whole frame, as in `render`.

    Pointwise stages come out byte-identical. Those that reach across pixels
    are resampled on each band's own grid, as a 1:1 window is, which moves an
    8-bit value by a few levels where a mask or a blur changes fastest:
    measured on 33 MP photos at most 3 levels, a mean under 0.025, for a grade
    with masks, clarity, texture and sharpening, a film look, lens and crop and
    a watermark, and skin smoothing. Edits that would move more, or gain
    nothing, are rendered whole (`_band_count`). Time: 3x for a basic grade and
    skin smoothing, 1.8x to 1.9x for masks, a heavy grade or a film look.
    """
    e = normalize(edit)
    if not optics_is_neutral(e, lens_data):
        rgb = apply_optics(rgb, e, ca, lens_data)
    if is_neutral(e):
        return tones_mod.to_levels(rgb)
    h, w = rgb.shape[:2]
    kw = dict(meta=meta, auto=auto, src=src, luts=luts, faces=faces, fills=fills)
    pad = int(math.ceil(effect_padding(e, float(max(h, w)), faces)))
    n = _band_count(e, h, pad, workers)
    if n < 2:
        return render(rgb, e, with_watermark=with_watermark, optics=False, **kw)
    cuts = np.linspace(0, h, n + 1).astype(int)
    out = np.empty((h, w, 3), dtype=np.uint8)

    def band(i: int) -> None:
        y0, y1 = int(cuts[i]), int(cuts[i + 1])
        py0, py1 = max(0, y0 - pad), min(h, y1 + pad)
        graded = render(rgb[py0:py1], e, roi=(0.0, py0 / h, 1.0, (py1 - py0) / h),
                        with_watermark=False, geometry=False, optics=False, **kw)
        out[y0:y1] = graded[y0 - py0:y1 - py0]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for done in pool.map(band, range(n)):
            assert done is None
    if not geometry_is_neutral(e):
        out = apply_geometry(out, e)
    if with_watermark and e["watermark"] is not None:
        out = watermark_mod.render(out, e["watermark"], meta, FULL_ROI)
    return out


# ----- auto tone ----------------------------------------------------------

def _tone_at(e: dict[str, Any], v: list[float]) -> np.ndarray:
    """Where the encoded values `v` land under `e`'s tone LUT."""
    return np.interp(v, np.linspace(0.0, 1.0, _LUT_N), _tone_lut(normalize(e)))


def _solve_slider(e: dict[str, Any], key: str, values: range, at: float,
                  target: float) -> int:
    """The value of `key` that takes the encoded value `at` closest to
    `target` with the rest of `e` as it is; the smallest on a tie, so a slider
    that cannot reach the value at all (Whites below its ramp) stays at 0."""
    got = [abs(float(_tone_at({**e, key: v}, [at])[0]) - target) for v in values]
    return values[int(np.argmin(got))]


def auto_tone(rgb: np.ndarray) -> dict[str, Any]:
    """Suggest a starting edit from the luma histogram: exposure so the median
    lands near a pleasant midtone, then the 99th and 1st percentiles to white
    and black. Returns an edit dict (never saved implicitly).

    Each step is measured on the photo as the steps before it leave it, and
    Whites and Blacks are solved against the tone curve itself. Reading all
    four from the original histogram, as this once did, counted the brightening
    twice: exposure lifted a dim photo's highlights, then Whites (taken as
    (1 - p99) * 300, which is not what the slider does) stretched them again as
    if they were still dark, so a dim photo came back at Whites 100 with its
    highlights clipped."""
    y = _luma(rgb.astype(np.float32) / 255.0)
    p1, p50, p99 = (float(v) for v in np.percentile(y, [1, 50, 99]))
    # The median goes to 0.45 encoded, or as far towards it as a factor of
    # 2^1.5 on the encoded value takes it (process 1's limit), said in stops.
    target = max(p50, 1e-3) * 2.0 ** float(np.clip(np.log2(0.45 / max(p50, 1e-3)), -1.5, 1.5))
    exposure = float(np.log2(_srgb_to_linear(min(target, 1.0))
                             / max(float(_srgb_to_linear(max(p50, 1e-3))), 1e-6)))
    # Exposure alone takes no more than the top 1% to white: the share the
    # Whites target below allows, so exposure never clips what Whites would not.
    room = float(-np.log2(max(float(_srgb_to_linear(p99)), 1e-6)))
    exposure = math.floor(min(exposure, room) * 100.0) / 100.0
    e: dict[str, Any] = {"pv": PROCESS_VERSION, "exposure": exposure}
    q1, q99 = (float(v) for v in _tone_at(e, [p1, p99]))
    e["contrast"] = 10 if (q99 - q1) < 0.6 else 0
    e["whites"] = _solve_slider(e, "whites", range(0, 101), p99, 1.0)
    e["blacks"] = _solve_slider(e, "blacks", range(0, -101, -1), p1, 0.0)
    return normalize(e)


def _exposure_in_stops(old: float) -> float:
    """A process-1 exposure as the process-2 one that puts mid grey in the same
    place. Exact at mid grey and near it elsewhere; a value that sent mid grey
    to white comes back as the stops that only just reach white."""
    grey = float(_linear_to_srgb(np.float32(0.18)))
    lifted = min(grey * 2.0 ** float(old), 1.0)
    stops = float(np.log2(float(_srgb_to_linear(np.float32(lifted))) / 0.18))
    lo, hi = _RANGES["exposure"]
    return round(min(hi, max(lo, stops)), 2)


def exposure_stops(edit: dict[str, Any] | None) -> float:
    """An edit's exposure in stops, whichever process it was made at."""
    e = normalize(edit)
    return _exposure_in_stops(e["exposure"]) if process_version(e) < 2 else float(e["exposure"])


def with_exposure(edit: dict[str, Any] | None, stops: float) -> dict[str, Any]:
    """`edit`, normalized, with its exposure at `stops`, said as its process says it:
    for process 1 as the value that takes mid grey to the same place."""
    e = normalize(edit)
    if process_version(e) < 2:
        grey = float(_linear_to_srgb(np.float32(0.18)))
        stops = float(np.log2(float(_linear_to_srgb(np.float32(min(0.18 * 2.0 ** stops, 1.0)))) / grey))
    lo, hi = _RANGES["exposure"]
    e["exposure"] = round(min(hi, max(lo, stops)), 2)
    return e


_TONE_KEYS = ("contrast", "highlights", "shadows", "whites", "blacks")   # what process 4 changed


def made_at(edit: dict[str, Any] | None, pv: int) -> dict[str, Any]:
    """An edit said to be of process `pv`, its values as they are and its lens treated
    as it was: what was cropped, masked and healed on a frame stays where it was put.
    One with nothing in it has nothing to keep in place."""
    e = normalize(edit)
    used = uses_lens_data(e)
    empty = is_empty(e)
    e["pv"] = pv
    return normalize(e) if empty else with_lens_data(e, used)


def moved_up(edit: dict[str, Any] | None) -> dict[str, Any]:
    """An edit at the newest process that changes nothing set in it: from 2 when
    it has no film, from 3 when it has none of the tone sliders. For before
    something is put on it, so that it starts at today's maths. A process 1 edit
    is left alone, as its exposure would have to be converted (`upgrade`)."""
    e = normalize(edit)
    parts = [e, *(m["adj"] for m in e["masks"])]
    if process_version(e) == 2 and all(a["film"] is None for a in parts):
        e["pv"] = 3
    if process_version(e) == 3 and not any(a[k] for a in parts for k in _TONE_KEYS):
        e = made_at(e, 4)
    return e


def upgrade(edit: dict[str, Any] | None) -> dict[str, Any]:
    """An edit at the current process version. Exposure is converted, for the
    whole frame and every mask, so mid grey stays where it was; the colour
    mixer's luminance has no equivalent number (process 1 treated a shadow and
    a sky differently at the same setting), so it keeps its values and its new
    meaning."""
    e = normalize(edit)
    if process_version(e) >= PROCESS_VERSION:
        return e
    if process_version(e) < 2:
        e["exposure"] = _exposure_in_stops(e["exposure"])
        for m in e["masks"]:
            m["adj"]["exposure"] = _exposure_in_stops(m["adj"]["exposure"])
    # Process 3 changes only what the film's numbers draw (see the note on
    # PROCESS_VERSION), so its film keeps its settings and takes the new ones
    # at their defaults, which `normalize` already filled in. Process 4's tone
    # sliders keep their numbers too: none of the old curves has an equivalent.
    return made_at(e, PROCESS_VERSION)


# ----- white-balance picker -----------------------------------------------
#
# The inverse of `_wb_gains`: click something that should be grey and get the
# temp/tint that make it grey. Solved in the same space the gains are applied
# in — the encoded 8-bit value, gamma and all — rather than in linear light.
# Linearizing first would answer a different question correctly: the sliders
# multiply the encoded value, so the pair that reads neutral there is the pair
# that reads neutral here.

_PICK_PATCH = 0.008   # sample half-width, as a fraction of the long edge
_PICK_FLOOR = 10 / 255.0   # below this a patch is noise wearing a colour
_PICK_CEIL = 250 / 255.0   # ...and above it, a clipped channel with no ratio left


def sample_color(rgb: np.ndarray, x: float, y: float) -> list[int]:
    """The colour of the patch at (`x`, `y`), fractions of `rgb`'s frame, as
    8-bit RGB: what the eyedroppers read. The median, not the mean: a dust
    speck or one hot pixel inside the patch would drag a mean somewhere the eye
    never agreed to."""
    assert rgb.ndim == 3 and rgb.shape[2] == 3, f"expected RGB, got {rgb.shape}"
    h, w = rgb.shape[:2]
    rad = max(1, int(round(_PICK_PATCH * max(h, w))))
    cx = int(round(min(max(x, 0.0), 1.0) * (w - 1)))
    cy = int(round(min(max(y, 0.0), 1.0) * (h - 1)))
    patch = rgb[max(0, cy - rad):cy + rad + 1, max(0, cx - rad):cx + rad + 1]
    return [int(round(float(v))) for v in np.median(patch.reshape(-1, 3), axis=0)]


def neutral_wb(rgb: np.ndarray, x: float, y: float) -> dict[str, Any] | None:
    """Solve for the temp/tint that turn the patch at (`x`, `y`) grey.

    Two gains, two constraints (R = G and G = B), one solution. Writing the
    slider values as kt, ki in [-1, 1], `_wb_gains` is (1 + kt/4, 1 - ki/5,
    1 - kt/4), so the red and blue constraint is

        r(1 + kt/4) = b(1 - kt/4)   =>   kt = 4(b - r)/(r + b)

    and both channels land on 2rb/(r + b), their harmonic mean; green is then
    whatever ki takes it to that same value.

    `x` and `y` are fractions of the *original* frame, which is the space masks
    are stored in and the space the editor's overlay reports — and the right
    one here, since white balance runs before geometry ever crops anything.

    Returns the pair plus `clamped`, which says the cast was further than the
    sliders reach: the gains stop at 1.25/0.75, about 1.7 stops between red and
    blue, and a deep tungsten frame wants more than that. Green is then aimed at
    the midpoint of the red and blue it could actually reach, so what is left is
    a smaller version of the same cast rather than a green one laid over it.

    Returns None when the patch cannot answer the question: near-black has no
    colour but the noise floor, and a clipped channel has no ratio left to read.
    """
    r, g, b = (v / 255.0 for v in sample_color(rgb, x, y))
    if min(r, g, b) < _PICK_FLOOR or max(r, g, b) > _PICK_CEIL:
        return None

    kt = 4.0 * (b - r) / (r + b)
    clamped = abs(kt) > 1.0
    kt = min(1.0, max(-1.0, kt))
    # Where red and blue actually ended up. Equal, and equal to the harmonic
    # mean, whenever kt was not clamped — so this is one path, not two.
    target = 0.5 * (r * (1.0 + 0.25 * kt) + b * (1.0 - 0.25 * kt))
    ki = 5.0 * (1.0 - target / g)
    clamped = clamped or abs(ki) > 1.0
    ki = min(1.0, max(-1.0, ki))
    return {"temp": int(round(kt * 100.0)), "tint": int(round(ki * 100.0)),
            "clamped": clamped}
