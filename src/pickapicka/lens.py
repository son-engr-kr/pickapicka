"""Lens corrections: distortion, lateral chromatic aberration, vignetting.

Lightroom's "Lens Corrections > Manual" tab, as three independent corrections of
the *optics*, not creative effects. They undo what the glass did:

  1. `distortion`        the radial polynomial. A lens does not project a
                         straight line to a straight line; this puts it back.
  2. chromatic aberration  the lens focuses red, green and blue at slightly
                         different magnifications, so an off-centre edge comes
                         out with a coloured fringe. The fix is a per-channel
                         radial scale about the optical centre — manual
                         (`ca_red_cyan`, `ca_blue_yellow`) or estimated from the
                         frame (`ca_auto`).
  3. lens vignetting     glass and the aperture pass less light towards the
                         corners. `vignette_amount` / `vignette_midpoint` add it
                         back, set by hand or read off the frame
                         (`estimate_vignetting`).

Beside these there is what a RAW file says about its own lens (`lensdata`), which
needs no hand at all. `correct` applies that and the three above in one pass.

Only numpy + OpenCV, like the rest of the pipeline.

Not the creative vignette
-------------------------
`editing._apply_vignette` is a different thing that happens to darken corners
too. That one is a *look*: it is applied last, after the crop, anchored to the
frame the viewer ends up with, and its whole point is to draw the eye inwards.
This one is a *correction*: it is applied first, to the frame as the sensor saw
it, and its whole point is to be invisible — a flat grey wall should come out
flat. The two are not redundant and are not interchangeable; corrected first,
then styled, is the same order Lightroom uses and the reason both exist.

Resolution independence
-----------------------
This is the contract the module lives or dies by: the same parameters must
produce the same *look* on a 1000 px preview and on a 6000 px export, because
the editor grades against the preview. So no coefficient here is ever in pixels.
Every one is expressed in normalized coordinates — a pixel's offset from the
optical centre divided by half the frame diagonal, so u = 1 at the frame's
corners whatever the sensor and whatever the render size. A pixel's normalized
position depends only on where it sits in the frame as a fraction (the
`(i + 0.5) / n` pixel-centre convention `editing._grid` uses, for the same
reason: endpoint sampling puts a window's grid half a pixel off from the matching
slice of the full frame's, and the 1:1 view then drifts from the export).

Cost
----
One resampling pass, never two. Distortion and CA are both radial scales about
the same centre, so they compose analytically into ONE sample grid per channel;
chaining two `cv2.remap` calls would cost a second pass over the megapixels and,
worse, interpolate twice — every warp softens, and softening a frame twice to
apply one correction is a real, visible loss. When CA is off, all three channels
share a grid and it is a single three-channel remap.
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import cv2
import numpy as np

from . import srgb as srgb_mod
from .lensdata import RADII, LensData
from .sliders import tenth

# ----- schema -------------------------------------------------------------

# Neutral everywhere. `vignette_midpoint` is the one field whose neutral is not
# zero: it says *where* the falloff sits and means nothing until an amount asks
# for one, so it never counts towards non-neutrality on its own.
DEFAULT_LENS: dict[str, Any] = {
    "distortion": 0,          # -100..100; + corrects barrel, - corrects pincushion
    "ca_red_cyan": 0,         # -100..100; red channel scaled out (+) or in (-)
    "ca_blue_yellow": 0,      # -100..100; blue channel scaled out (+) or in (-)
    "ca_auto": False,         # estimate the two above from the frame
    "vignette_amount": 0,     # -100..100; + brightens the corners
    "vignette_midpoint": 50,  # 0..100; how far in the falloff reaches
}

_RANGES: dict[str, tuple[float, float]] = {
    "distortion": (-100, 100),
    "ca_red_cyan": (-100, 100),
    "ca_blue_yellow": (-100, 100),
    "vignette_amount": (-100, 100),
    "vignette_midpoint": (0, 100),
}

FULL_ROI = (0.0, 0.0, 1.0, 1.0)

# How far the corner moves at +/-100, as a fraction of the half-diagonal. 25% is
# about a strong wide-angle zoom's barrel at the short end — past anything a
# rectilinear lens does, which is what the end of a slider is for. The cubic
# stays monotone as long as this is under 1/3.
_DISTORTION_K = 0.25

# Per-channel radial scale at +/-100. Lateral CA is small: a few pixels at the
# corner of a full-size frame, so a few tenths of a percent of the radius.
_CA_MAX_SCALE = 0.003

# Lens vignetting at +/-100, in stops at the corner, and how sharp the falloff
# is. The exponent is 2 at the neutral midpoint, matching the cos^4-ish shape of
# a real lens falloff (and the creative vignette's own quadratic).
_VIG_MAX_STOPS = 1.5
_VIG_EXP_MID = 2.0

# Automatic CA: the long edge the estimate is made at, and how many
# Gauss-Newton steps. See `estimate_ca`.
_CA_AUTO_EDGE = 768
_CA_AUTO_ITERS = 4
_CA_AUTO_LIMIT = 0.008   # nothing beyond this is lateral CA; refuse to "fix" it
_CA_AUTO_MIN_R = 0.25    # ignore the middle of the frame: no radius, no signal
_CA_AUTO_MARGIN = 0.02   # ...and the outermost band, which has no neighbours
_CA_AUTO_BAND = (1.5, 6.0)  # the scales the estimate is made at; see `_bandpass`

# Reading a vignette off the photo. See `estimate_vignetting` for each one.
_VIG_AUTO_EDGE = 512        # the working copy's long edge
_VIG_AUTO_BINS = 24         # annuli between the centre and the corner
_VIG_AUTO_DARK = 0.02       # below this luminance a gradient is quantization
_VIG_AUTO_CLIP = 0.98       # at or above this in any channel the value was clipped
_VIG_AUTO_MIN_PIXELS = 50   # fewer usable pixels in an annulus: no median
_VIG_AUTO_FOUND = 0.15      # stops at the corner below which there is nothing to remove

_EPS = 1e-5


def normalize(raw: Any, profile: bool = False) -> dict[str, Any] | None:
    """Clamp into a full parameter dict, or None when the result would change
    nothing — the same contract as `editing.normalize_hsl`, so a lens panel the
    user opened and did not touch never makes an edit look non-neutral.

    One more key may be there: `profile`, whether the photo is corrected with
    what its RAW says of its lens. The argument of that name is what an edit that
    does not say so means by it (`editing.uses_lens_data`), and the key is kept
    only where it says otherwise."""
    if not isinstance(raw, dict):
        return None
    out = dict(DEFAULT_LENS)
    out["ca_auto"] = bool(raw.get("ca_auto", False))
    if raw.get("profile") is not None and bool(raw["profile"]) != profile:
        out["profile"] = bool(raw["profile"])
    for key, (lo, hi) in _RANGES.items():
        if raw.get(key) is None:
            continue
        try:
            val = float(raw[key])
        except (TypeError, ValueError):
            continue
        out[key] = tenth(min(hi, max(lo, val)))
    return None if is_neutral(out) and "profile" not in out else out


def is_neutral(params: dict[str, Any] | None) -> bool:
    """True when the corrections made by hand would leave the pixels alone."""
    if not params:
        return True
    p = {**DEFAULT_LENS, **params}
    return (p["distortion"] == 0 and p["ca_red_cyan"] == 0
            and p["ca_blue_yellow"] == 0 and not p["ca_auto"]
            and p["vignette_amount"] == 0)


def is_geometric(params: dict[str, Any] | None) -> bool:
    """True when the corrections move pixels, rather than only changing their
    brightness.

    The caller needs this to know whether a window render is safe. A vignetting
    correction is pointwise: hand it a window plus the `roi` saying where that
    window sits and it lands exactly where it would in the full-frame render. A
    geometric correction is not: the pixels a window needs come from outside the
    window, and how far outside depends on the whole frame, so a window render
    has to go through the caller's own source-box machinery (`editing.
    geometry_source_box`) or not at all.
    """
    if not params:
        return False
    p = {**DEFAULT_LENS, **params}
    return bool(p["distortion"] != 0 or p["ca_red_cyan"] != 0
                or p["ca_blue_yellow"] != 0 or p["ca_auto"])


# ----- normalized geometry ------------------------------------------------
#
# The optical centre is the frame centre, and the unit of length is half the
# frame diagonal: a pixel at column j sits at X = (j - (w-1)/2) / (hypot(w,h)/2).
# Two things about that expression matter more than they look:
#
#   - the centre uses w-1 (the last pixel *index*) but the scale uses w (the
#     frame's extent). That is the `(j + 0.5) / w` pixel-centre convention
#     rearranged, and it is what makes X depend only on the aspect ratio, never
#     on the pixel count. Using hypot(w-1, h-1) instead would leave an O(1/w)
#     aspect-dependent term in every coefficient and quietly break the whole
#     resolution-independence contract for a half-pixel's worth of tidiness.
#   - u = 1 falls on the frame's geometric corner, so a corner *pixel centre* is
#     a hair inside it. Bounds below are taken at u = 1 regardless, which is
#     conservative by a fraction of a pixel and, again, independent of size.


def _centre(w: int, h: int) -> tuple[float, float, float]:
    """(cx, cy, R): the optical centre in pixel indices and the half-diagonal."""
    assert w > 0 and h > 0, "a frame needs a size"
    return (w - 1) / 2.0, (h - 1) / 2.0, math.hypot(w, h) / 2.0


def _fit_scale(k: float) -> float:
    """The uniform scale that keeps a distortion correction inside the frame.

    A sample grid r -> r * (1 + k r^2) with k > 0 reaches past the frame edge, so
    the corrected frame would have to invent pixels in its corners. Scaling the
    whole grid by s pulls it back: the binding constraint is the corner, u = 1,
    where s * (1 + k s^2) must not exceed 1. Newton from s = 1 on a cubic with
    one positive root.
    """
    if k <= 0.0:
        return 1.0
    s = 1.0
    for _ in range(40):
        s -= (k * s ** 3 + s - 1.0) / (3.0 * k * s * s + 1.0)
    assert abs(k * s ** 3 + s - 1.0) < 1e-12, "fit scale did not converge"
    return s


def _distortion_coeff(params: dict[str, Any] | None) -> tuple[float, float]:
    """(k, s) for a parameter dict: the cubic coefficient of the sample grid and
    the scale that keeps it in frame.

    Sign, stated once so the rest of the module can stop worrying about it. The
    slider follows Lightroom: **positive corrects barrel** (lines that bow away
    from the centre), **negative corrects pincushion** (lines that bow towards
    it). A barrel image is one whose magnification falls off with radius, so
    correcting it means magnifying the periphery, which means *sampling from a
    smaller* radius — k < 0. Hence the minus sign here.
    """
    p = {**DEFAULT_LENS, **(params or {})}
    k = -(p["distortion"] / 100.0) * _DISTORTION_K
    return k, _fit_scale(k)


def distortion_map(w: int, h: int,
                   params: dict[str, Any] | None) -> tuple[np.ndarray, np.ndarray]:
    """The `cv2.remap` sample grid for the distortion correction of a `w` x `h`
    frame: for each output pixel, where to read the input.

    Two float32 arrays (x then y), in input pixel coordinates. This is the grid
    the green channel takes; red and blue ride a per-channel radial scale on top
    of it (see `apply_lens`). Neutral parameters give the identity grid rather
    than None, so a caller can compose or cache unconditionally.
    """
    k, s = _distortion_coeff(params)
    cx, cy, r = _centre(w, h)
    return _radial_grid(w, h, cx, cy, r, k, s, 1.0)


def _radial_grid(w: int, h: int, cx: float, cy: float, r: float,
                 k: float, s: float, gain: float) -> tuple[np.ndarray, np.ndarray]:
    """The grid for one channel: source = dest * gain * s * (1 + k (s u)^2).

    `gain` is the channel's CA scale, folded in here rather than applied as a
    second warp — one interpolation per channel, which is the whole point.
    """
    px = (np.arange(w, dtype=np.float32) - np.float32(cx))
    py = (np.arange(h, dtype=np.float32) - np.float32(cy))
    # u^2 of every pixel, built by broadcasting two 1-D arrays: the only
    # full-frame temporary the grid needs besides the maps themselves.
    f = np.square(py / np.float32(r))[:, None] + np.square(px / np.float32(r))[None, :]
    f *= np.float32(k * s * s)
    f += np.float32(1.0)
    f *= np.float32(s * gain)
    map_x = f * px[None, :]
    map_x += np.float32(cx)
    map_y = f * py[:, None]
    map_y += np.float32(cy)
    return map_x, map_y


# ----- chromatic aberration -----------------------------------------------

def _ca_gains(params: dict[str, Any] | None,
              rgb: np.ndarray | None,
              ca: tuple[float, float] | None = None) -> tuple[float, float, float]:
    """(gain_r, gain_g, gain_b): the radial scale each channel is sampled at.

    Green is the reference and is never touched — it is the channel the lens is
    focused for, it carries most of the luminance, and moving all three would
    turn a fringe fix into a resize. Positive `ca_red_cyan` samples red from a
    larger radius, which pulls the red image inwards and kills a red fringe on
    the outward side of an off-centre edge; negative does the reverse and kills
    the cyan one. `ca_blue_yellow` says the same thing about blue against yellow.
    """
    p = {**DEFAULT_LENS, **(params or {})}
    a_r = (p["ca_red_cyan"] / 100.0) * _CA_MAX_SCALE
    a_b = (p["ca_blue_yellow"] / 100.0) * _CA_MAX_SCALE
    if p["ca_auto"]:
        if ca is None:
            assert rgb is not None, "automatic CA needs the frame to estimate from"
            ca = estimate_ca(rgb)
        auto_r, auto_b = ca
        a_r += auto_r
        a_b += auto_b
    return 1.0 + a_r, 1.0, 1.0 + a_b


def estimate_ca(rgb: np.ndarray) -> tuple[float, float]:
    """Estimate the radial scale that aligns red and blue to green.

    Returns the two *corrections* (the `a` in a sampling gain of 1 + a), so
    `_ca_gains` can add them to whatever the sliders say.

    The estimator. Lateral CA is, to first order, a pure magnification
    difference: the red image is the green one scaled about the optical centre.
    So there is exactly one unknown per channel, and one unknown is worth
    solving directly rather than searching for. Warping a channel C by a and
    linearising in a,

        C(p (1 + a)) ~= C(p) + a * (p - c) . grad C(p)

    and asking for that to equal green gives a weighted least squares with one
    parameter, w = (p - c) . grad C being the radial derivative times the radius:

        a = sum w (G - C) / sum w^2

    which is a Gauss-Newton step on the one-parameter radial-scale group -- a
    Lucas-Kanade tracker with the search space cut down to the only motion a
    lens can produce. It is iterated `_CA_AUTO_ITERS` times, re-warping the
    channel each round, because the linearisation is only good for shifts under
    about a pixel.

    Four details it does not work without:
      - both channels are band-passed first, and the band matters. Dropping the
        low frequencies is obvious enough: raw R and G differ by the *colour* of
        the scene far more than by CA, and a least squares fed that difference
        would chase the colour. Dropping the highest ones is the part that is
        easy to miss and was worth about a factor of two — detail near the
        sampling limit is where a resize aliases, where the two channels alias
        *differently* because one is scaled before it is sampled, and where a
        central-difference gradient is furthest from a real derivative. Aligning
        on it made the answer depend on the render size, which is the one thing
        this module is not allowed to do.
      - each band is divided by its own RMS, so a dim channel over a strong one
        does not read as a shift.
      - the middle of the frame is masked out. Lateral CA is zero at the centre
        by construction, so those pixels contribute noise to both sums and no
        signal to either.
      - so is a thin band around the outside. A channel scaled outwards reads
        from beyond the frame there and gets the edge pixel replicated instead;
        that strip is a couple of pixels wide and a full amplitude wrong, which
        is easily enough to bend the estimate.

    Cost is bounded: the estimate is made on a copy no longer than
    `_CA_AUTO_EDGE`, so it is a fixed handful of milliseconds plus one pass to
    reduce the frame (about 45 ms of it at 24 MP), and the answer is a
    normalized scale that then costs nothing to apply at full size. Being a scale rather than a pixel count is also what lets the estimate
    made on a preview be used on the export.

    The result is content-derived, and only approximately invariant to the size
    it was estimated at: a 6000 px frame reduced to 768 is not bit-identical to
    a 1000 px preview reduced to 768. The disagreement is small (see the tests)
    but it is not zero, so a caller who needs a preview and an export to match
    exactly should call this once and store the answer in the sliders.
    """
    assert rgb.ndim == 3 and rgb.shape[2] == 3, "estimate_ca wants an RGB frame"
    h, w = rgb.shape[:2]
    scale = _CA_AUTO_EDGE / max(h, w)
    if scale < 1.0:
        # Low-pass to the target rate before resampling, but only for a mild
        # reduction: INTER_AREA averages the source pixels a destination one
        # covers, which past 2x is already the right anti-aliasing filter, and
        # blurring a 24 MP frame to throw most of it away costs more than the
        # whole rest of the estimate. Under 2x its box is barely wider than a
        # pixel and detail near the sampling limit folds back, which is exactly
        # the band the aligner must not be shown.
        if scale > 0.5:
            small = cv2.GaussianBlur(rgb, (0, 0), 0.5 / scale)
        else:
            small = rgb
        small = cv2.resize(small, (max(8, int(round(w * scale))),
                                   max(8, int(round(h * scale)))),
                           interpolation=cv2.INTER_AREA)
    else:
        small = np.asarray(rgb, dtype=np.float32)
    sh, sw = small.shape[:2]
    cx, cy, r = _centre(sw, sh)

    px = (np.arange(sw, dtype=np.float32) - np.float32(cx))
    py = (np.arange(sh, dtype=np.float32) - np.float32(cy))
    u2 = np.square(py / np.float32(r))[:, None] + np.square(px / np.float32(r))[None, :]
    inset = np.zeros((sh, sw), dtype=bool)
    margin = max(2, int(round(_CA_AUTO_MARGIN * max(sh, sw))))
    inset[margin:sh - margin, margin:sw - margin] = True
    mask = ((u2 >= _CA_AUTO_MIN_R ** 2) & inset).astype(np.float32)

    green = _bandpass(small[..., 1])
    out = []
    for ch in (0, 2):
        a = 0.0
        for _ in range(_CA_AUTO_ITERS):
            gain = 1.0 + a
            chan = np.ascontiguousarray(small[..., ch])
            warped = _remap(chan, *_radial_grid(sw, sh, cx, cy, r, 0.0, 1.0, gain))
            band = _bandpass(warped)
            # w = (p - c) . grad C. Both in pixels of this working copy, which
            # is what leaves `a` dimensionless and therefore size-independent.
            # The gradient is taken before the mask, never after: differentiating
            # across a masked-off region reads its border as an edge steeper
            # than anything in the picture, and that one artefact outweighs the
            # whole frame.
            gy, gx = np.gradient(band)
            weight = (gx * px[None, :] + gy * py[:, None]) * mask
            denom = float(np.sum(weight * weight))
            if denom <= _EPS:
                break
            # Composing two scales is (1+a)(1+da); adding drops an a*da term
            # of order 1e-5 of a pixel, which is below what a remap can express.
            a += float(np.sum(weight * (green - band))) / denom
            a = float(np.clip(a, -_CA_AUTO_LIMIT, _CA_AUTO_LIMIT))
        out.append(a)
    return out[0], out[1]


def _bandpass(chan: np.ndarray) -> np.ndarray:
    """Structure at the scales the aligner can trust, normalized to unit RMS: a
    difference of Gaussians, so neither the scene's colour nor the sampling
    limit's aliasing gets a vote. See `estimate_ca`."""
    lo, hi = _CA_AUTO_BAND
    band = cv2.GaussianBlur(chan, (0, 0), lo) - cv2.GaussianBlur(chan, (0, 0), hi)
    rms = float(np.sqrt(np.mean(band * band)))
    return band / max(rms, _EPS)


# ----- vignetting ---------------------------------------------------------

def _vignette_gain(h: int, w: int, params: dict[str, Any],
                   roi: tuple[float, float, float, float]) -> np.ndarray:
    """The per-pixel multiplier that puts the lens's corner falloff back.

    gain = 2 ** (stops * u ** n): a symmetric correction *in stops*, so +100 adds
    `_VIG_MAX_STOPS` at the corner and -100 takes the same away. A linear
    multiplier would have driven the corners to literal zero at -100.

    `vignette_midpoint` sets n, from 1 (the falloff reaches most of the way to
    the centre) through 2 at the neutral 50 to 4 (it clings to the corners) —
    the same job as Lightroom's Midpoint: how far in the correction reaches.
    """
    x0, y0, rw, rh = roi
    # The full frame's aspect, recovered from the window's: a window is `rw` of
    # the frame wide and `w` pixels wide, so the frame is w / rw pixels wide.
    fw, fh = w / rw, h / rh
    r = math.hypot(fw, fh) / 2.0
    # Whole-frame pixel-centre coordinates, then offsets from the optical centre,
    # in half-diagonals. Same convention as `_centre`, expressed through `roi`.
    fx = (x0 + (np.arange(w, dtype=np.float32) + 0.5) / w * rw) * np.float32(fw)
    fy = (y0 + (np.arange(h, dtype=np.float32) + 0.5) / h * rh) * np.float32(fh)
    px = (fx - np.float32(fw / 2.0)) / np.float32(r)
    py = (fy - np.float32(fh / 2.0)) / np.float32(r)
    u2 = np.square(py)[:, None] + np.square(px)[None, :]

    n = _VIG_EXP_MID ** (1.0 + (params["vignette_midpoint"] - 50.0) / 50.0)
    stops = (params["vignette_amount"] / 100.0) * _VIG_MAX_STOPS
    return np.exp2(np.float32(stops) * np.power(u2, np.float32(n / 2.0)))


def estimate_vignetting(rgb: np.ndarray) -> dict[str, Any]:
    """Read the vignette a WHOLE uncorrected frame already has, as the two
    sliders that take it out.

    `rgb` is float32 RGB in [0,1], the encoded values `apply_lens` multiplies,
    of the frame as it was decoded. Returns `vignette_amount` and
    `vignette_midpoint` (0 and 50 when there is nothing to remove), `stops` and
    `n` as measured (`stops` before the slider's limit, so a caller can tell
    when the slider cannot reach it), and `found`.

    The method is Zheng, Yu, Kang, Lin and Kambhamettu, "Single-Image
    Vignetting Correction Using Radial Gradient Symmetry" (CVPR 2008). Their
    observation: in the log of an image, a vignette V(u) adds the same
    d ln V / du to the radial gradient of every pixel at radius u (their Eq.
    10), while in a photo without one the radial gradients are distributed
    symmetrically about zero. So the vignette is whatever shifts that
    distribution off zero. They measure the asymmetry with a weighted KL
    divergence whose weights the paper never gives; this keeps their premise
    and reads the shift directly instead. In each annulus the median radial
    gradient is the estimate of d ln V / du there: a median, because the tails
    are where the scene's own edges are and the paper puts its trust in the
    centre of the distribution for the same reason. Then the slider's own
    shape, ln V = -stops ln2 u^n, is fitted to those medians by weighted least
    squares, which for each n is closed form in `stops`; n is searched on the
    midpoint slider's steps. Each median is weighted by the inverse of its
    variance, N / sigma^2 up to a constant, with sigma from the annulus' MAD.

    Measured on 66 RAW files from one lens (a 35 mm f/1.8 wide open, indoors),
    against its lensfun profile applied in linear light:
      - with the vignette there (1.2 to 2.3 stops at the corner in encoded
        values, past the slider's 1.5 on half of them), it was found on all
        66. Against what the slider can reach, it came out short by 0.36 stops
        on average (median 0.23, the worst tenth 0.96 or more) and over by at
        most 0.09: it errs towards doing too little.
      - on the same frames once the profile had removed the vignette, 6 of 66
        still read as vignetted, at 0.31 to 0.45 stops.
      - a known vignette of 0.3, 0.6, 0.9 and 1.2 stops multiplied into those
        cleaned frames raised the reading by 0.36, 0.54, 1.05 and 1.39 (the
        medians): the method sees a vignette for what it is, and what limits
        it is the scene.
    That last point is the whole story. A room lit from its edges, or a
    subject brighter than its surroundings, has radial structure of its own,
    and on these photos it was as large as a 1-stop vignette's. Nothing in a
    single frame tells the two apart, so this is a starting point for the
    sliders rather than a measurement of the lens. The paper's KL measure
    (their Eq. 7, alone) was tried too: it found the vignette better (mean
    absolute error 0.21 stops) but also put 1.4 stops or more on a tenth of
    the cleaned frames and up to the slider's limit on ordinary in-camera
    JPEGs, which is the worse way to be wrong. The optical centre is taken to
    be the frame's centre, as the paper does; a photo cropped off-centre
    elsewhere breaks that.

    Costs a few tens of milliseconds whatever the input size: everything is
    done on a copy no longer than `_VIG_AUTO_EDGE`. That size is the paper's
    own (450 x 600); 256 to 1024 measured the same within noise on the frames
    above, and 1024 slightly worse.
    """
    assert rgb.ndim == 3 and rgb.shape[2] == 3, "estimate_vignetting wants an RGB frame"
    fit = _fit_vignette(rgb)
    # The threshold sits just above the cleaned frames' 90th percentile
    # (0.13 stops), so nine in ten photos without a vignette are left alone.
    if fit is None or fit[0] < _VIG_AUTO_FOUND:
        stops, n = fit if fit is not None else (0.0, _VIG_EXP_MID)
        return {"vignette_amount": 0, "vignette_midpoint": 50,
                "stops": stops, "n": n, "found": False}
    stops, n = fit
    return {"vignette_amount": tenth(min(stops, _VIG_MAX_STOPS) / _VIG_MAX_STOPS * 100.0),
            "vignette_midpoint": tenth(50.0 * math.log2(n)),
            "stops": stops, "n": n, "found": True}


def _fit_vignette(rgb: np.ndarray) -> tuple[float, float] | None:
    """(stops, n) of the slider shape fitted to the frame's radial gradients,
    or None when too little of the frame is usable. `stops` is signed: below
    zero, the frame gets brighter outwards. See `estimate_vignetting`."""
    h, w = rgb.shape[:2]
    scale = _VIG_AUTO_EDGE / max(h, w)
    if scale < 1.0:
        # INTER_AREA averages the source pixels each destination one covers,
        # which also averages the 8-bit steps of a smooth area into a slope.
        small = cv2.resize(rgb, (max(8, int(round(w * scale))), max(8, int(round(h * scale)))),
                           interpolation=cv2.INTER_AREA)
    else:
        small = rgb
    small = np.asarray(small, dtype=np.float32)
    sh, sw = small.shape[:2]

    # A vignette multiplies all three channels alike, so any fixed mix of them
    # carries it; luminance is the mix with the least noise.
    y = small[..., 0] * 0.2126 + small[..., 1] * 0.7152 + small[..., 2] * 0.0722
    # Near black, one 8-bit level is 20% or more of the value, so the log's
    # gradient there is quantization. A clipped value never saw the falloff.
    # Moving either limit (0.008 and 0.995 were tried) changed nothing measurable.
    usable = (y > _VIG_AUTO_DARK) & (small.max(axis=2) < _VIG_AUTO_CLIP)
    gy, gx = np.gradient(np.log(np.maximum(y, _VIG_AUTO_DARK)))
    # A central difference reads both neighbours, so both must be usable.
    usable = cv2.erode(usable.astype(np.uint8), np.ones((3, 3), np.uint8),
                       borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    cx, cy, r = _centre(sw, sh)
    px = np.broadcast_to(((np.arange(sw, dtype=np.float32) - np.float32(cx)) / np.float32(r))[None, :], (sh, sw))
    py = np.broadcast_to(((np.arange(sh, dtype=np.float32) - np.float32(cy)) / np.float32(r))[:, None], (sh, sw))
    u = np.sqrt(px * px + py * py)
    usable &= u > 0.0
    uu = u[usable]
    # d ln Y / du: the gradient along the outward direction, per half-diagonal
    # rather than per pixel, which is what makes it the same at any size.
    radial = (gx[usable] * px[usable] + gy[usable] * py[usable]) / uu * np.float32(r)

    # Annuli by u. 16 and 32 measured the same as 24.
    ring = np.minimum((uu * _VIG_AUTO_BINS).astype(np.int64), _VIG_AUTO_BINS - 1)
    order = np.argsort(ring, kind="stable")
    ring, radial = ring[order], radial[order].astype(np.float64)
    cuts = np.searchsorted(ring, np.arange(_VIG_AUTO_BINS + 1))
    centres, medians, weights = [], [], []
    for j in range(_VIG_AUTO_BINS):
        vals = radial[cuts[j]:cuts[j + 1]]
        # The last annuli are slivers of the corners; a median of a handful of
        # pixels would carry a weight it has not earned.
        if vals.size < _VIG_AUTO_MIN_PIXELS:
            continue
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        centres.append((j + 0.5) / _VIG_AUTO_BINS)
        medians.append(med)
        # var(median) = pi sigma^2 / (2 N) for a Gaussian core; the constant
        # cancels. A MAD of zero is a perfectly flat 8-bit area, whose median
        # is pinned at zero by its quantization, and it then rightly wins.
        weights.append(vals.size / max(mad, _EPS) ** 2)
    if len(centres) < 3:
        # Next to nothing usable: a night sky, a blown-out frame.
        return None
    uc, med, wt = np.array(centres), np.array(medians), np.array(weights)

    # n on the midpoint slider's steps: n = 2 ** (midpoint / 50).
    n_grid = _VIG_EXP_MID ** (np.arange(101) / 50.0)
    g = n_grid[:, None] * uc[None, :] ** (n_grid[:, None] - 1.0)     # -d lnV/du per unit k
    k = -np.sum(wt * med * g, axis=1) / np.sum(wt * g * g, axis=1)
    resid = np.sum(wt * np.square(med[None, :] + k[:, None] * g), axis=1)
    best = int(np.argmin(resid))
    return float(k[best]) / math.log(2.0), float(n_grid[best])


# ----- top level ----------------------------------------------------------

def _remap(img: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    # BORDER_REPLICATE, like `editing.apply_geometry`: the grid is kept inside
    # the frame by `_fit_scale`, so this only ever catches the last half pixel
    # at an edge (and the CA scale's fraction of one), where replicating is
    # invisible and a black border would not be.
    return cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def apply_lens(rgb: np.ndarray, params: dict[str, Any] | None,
               roi: tuple[float, float, float, float] = FULL_ROI,
               ca: tuple[float, float] | None = None) -> np.ndarray:
    """Apply the lens corrections to a float32 RGB frame in [0,1].

    `rgb` must be a whole frame unless `is_geometric(params)` is False, in which
    case it may be a window and `roi` (x0, y0, w, h, in normalized whole-frame
    coordinates) says where that window sits — the same `roi` contract as
    `editing.render`. Neutral parameters return the input array itself, so a
    neutral correction costs nothing and resamples nothing.

    The result is not clipped: brightening the corners of an already-bright frame
    goes over 1.0, and the pipeline clips once at the end rather than at every
    stage (`editing.render`).

    Order: vignetting, then the warp. The falloff is a property of the lens as
    it exposed the sensor, so it is radial in the frame the sensor recorded;
    undoing it before the geometry is straightened is the only order in which it
    lands on the pixels it actually dimmed.

    The frame comes out the size it went in, always fully covered, with no
    invented pixels. Correcting barrel magnifies the periphery and simply throws
    the outermost ring away; correcting pincushion would have to reach outside
    the frame, so the whole grid is scaled to fit instead (`_fit_scale`). The
    alternative — leave the true curved outline and hand back black corners — was
    rejected because it pushes the problem downstream onto a crop stage that
    cannot see it: `editing.geometry_matrix` cuts a tilt back to the largest
    inscribed rectangle for exactly this reason, and it does so from the tilt
    angle alone. It has no idea what shape a lens correction left behind, so
    black corners here would survive all the way into the export. A scale is
    also cheap to be honest about: it is one normalized number, so it costs the
    same fraction of the field of view at every render size.

    `ca` is an `estimate_ca` the caller already has, for `ca_auto`: a scale,
    so one made on a photo's preview serves every render of it, and a drag
    need not estimate it again on every frame. Without it the frame is asked.
    """
    assert rgb.dtype == np.float32, "lens corrections work in float32"
    assert rgb.ndim == 3 and rgb.shape[2] == 3, "apply_lens wants an RGB frame"
    if is_neutral(params):
        return rgb
    p = {**DEFAULT_LENS, **params}
    geometric = is_geometric(p)
    assert not (geometric and roi != FULL_ROI), \
        "a geometric lens correction needs the whole frame; check is_geometric()"

    out = rgb
    h, w = rgb.shape[:2]
    if p["vignette_amount"] != 0:
        out = out * _vignette_gain(h, w, p, roi)[..., None]
    if not geometric:
        return out

    k, s = _distortion_coeff(p)
    cx, cy, r = _centre(w, h)
    gains = _ca_gains(p, rgb, ca)
    if gains[0] == 1.0 and gains[2] == 1.0:
        # One grid for all three channels: a single three-channel remap, which
        # is what OpenCV is fastest at and what most edits will hit.
        return _remap(out, *_radial_grid(w, h, cx, cy, r, k, s, 1.0))
    warped = np.empty_like(out)
    for ch, gain in enumerate(gains):
        warped[..., ch] = _remap(np.ascontiguousarray(out[..., ch]),
                                 *_radial_grid(w, h, cx, cy, r, k, s, gain))
    return warped


# ----- one pass for everything ----------------------------------------------
#
# What `apply_lens` does and what the file says of the lens, on a frame of either
# kind (`srgb`), in bands on a few threads: at 33 MP a float copy of the frame
# alone would be 400 MB. It resamples with a cubic filter. The linear one of
# `apply_lens` took 18% of the finest detail out of a frame, this takes 2%, and
# Lanczos's 8x8 no less for three times as long. Edits from before process 4 keep
# `apply_lens`, so that they come out as they did.

_WORKERS = 4
_BAND_ROWS = 256
_TABLE = 65536
_U2_MAX = float(RADII[-1]) ** 2
_FRINGE_PX = 0.05           # colours closer together than this share one sample grid


def _radii() -> np.ndarray:
    """The radius each row of a table by its square stands for."""
    return np.sqrt(np.linspace(0.0, _U2_MAX, _TABLE))


def _reads_from(data: LensData | None, params: dict[str, Any] | None,
                ca: tuple[float, float] | None) -> np.ndarray:
    """(3, table): where red, green and blue of a corrected pixel are read, as a
    multiple of its radius. The hand's correction is on what the file's leaves."""
    k, s = _distortion_coeff(params)
    u = _radii()
    out = np.empty((3, _TABLE), np.float32)
    for c, gain in enumerate(_ca_gains(params, None, ca)):
        by_hand = gain * s * (1.0 + k * np.square(s * u))
        out[c] = by_hand if data is None else by_hand * np.interp(u * by_hand, RADII, data.warp[:, c])
    return out


def read_at(points: np.ndarray, w: int, h: int, data: LensData | None,
            params: dict[str, Any] | None) -> np.ndarray:
    """Where `correct` reads `points` of a corrected w x h frame, both in pixels: the
    green channel's place, which red and blue are within a few pixels of."""
    half = math.hypot(w, h) / 2.0
    at = data.centre if data is not None else (0.0, 0.0)
    centre = np.array([(w - 1) / 2.0 + at[0] * half, (h - 1) / 2.0 + at[1] * half])
    out = np.asarray(points, np.float64) - centre
    reads = _reads_from(data, {**DEFAULT_LENS, **(params or {})}, (0.0, 0.0))[1]
    return centre + out * np.interp(np.linalg.norm(out, axis=1) / half, _radii(), reads)[:, None]


def _shade_rows(shade: np.ndarray, h: int, w: int, y0: int, y1: int) -> np.ndarray:
    """Rows `y0` to `y1` of a coarse map drawn over an (h, w) frame."""
    n = shade.shape[0]
    y = np.clip((np.arange(y0, y1) + 0.5) / h * n - 0.5, 0.0, n - 1.0)
    i = np.minimum(y.astype(int), n - 2)
    f = (y - i).astype(np.float32)[:, None, None]
    return cv2.resize(shade[i] * (1.0 - f) + shade[i + 1] * f, (w, y1 - y0), interpolation=cv2.INTER_LINEAR)


def correct(frame: np.ndarray, data: LensData | None, params: dict[str, Any] | None = None,
            ca: tuple[float, float] | None = None) -> np.ndarray:
    """A whole frame with its lens undone, by `data` and by hand, as the same kind
    of frame. A frame there is nothing to do to is returned as it is.

    `data`'s gain is on light, so it is given to light; a RAW's frame holds what
    that lifts past white. The slider's is on the encoded values, as it always was.
    With `ca_auto`, `ca` is the estimate made on a frame `data` has already
    corrected; it is made here when the caller has none.
    """
    p = {**DEFAULT_LENS, **(params or {})}
    if data is None and is_neutral(p):
        return frame
    if p["ca_auto"] and ca is None:
        ca = estimate_ca(srgb_mod.to_float(correct(frame, data)))
    h, w = frame.shape[:2]
    half = math.hypot(w, h) / 2.0
    at = data.centre if data is not None else (0.0, 0.0)
    cx, cy = (w - 1) / 2.0 + at[0] * half, (h - 1) / 2.0 + at[1] * half
    reads = _reads_from(data, p, ca)
    moves = float(np.abs(reads - 1.0).max()) * half > 0.01
    apart = float(np.abs(reads[[0, 2]] - reads[1]).max()) * half > _FRINGE_PX

    lit = data is not None and (data.gain is not None or data.shade is not None)
    to_light = light_top = to_frame = gain_at = None
    if lit:
        to_light = np.repeat(srgb_mod.light_of(srgb_mod.values(frame.dtype))[:, None], 3, axis=1)
        light_top = float(to_light[-1, 0])
        # Back through the fourth root of light, which spends its steps as the eye does.
        light = np.linspace(0.0, 1.0, _TABLE, dtype=np.float32) ** 4 * light_top
        if srgb_mod.is_codes(frame.dtype):
            codes = np.where(light > 1.0, srgb_mod.over_codes(light), srgb_mod.from_linear(light) * srgb_mod.WHITE)
            to_frame = np.rint(codes).astype(np.uint16)
        else:
            to_frame = np.rint(srgb_mod.from_linear(light) * 255.0).astype(np.uint8)
        if data.gain is not None:
            gain_at = np.interp(_radii(), RADII, data.gain).astype(np.float32)

    px = (np.arange(w, dtype=np.float32) - np.float32(cx))
    to_index = np.float32((_TABLE - 1) / _U2_MAX / half ** 2)
    px2 = np.square(px) * to_index

    def index(py: np.ndarray) -> np.ndarray:
        """Each pixel's row in a table by the square of its radius."""
        return cv2.add(np.repeat(px2[None], len(py), axis=0),
                       np.repeat((np.square(py) * to_index)[:, None], w, axis=1), dtype=cv2.CV_16U)

    def light_of_rows(y0: int, y1: int) -> np.ndarray:
        """Rows of the captured frame with the light the lens lost given back."""
        rows = frame[y0:y1]
        if lit:
            light = srgb_mod.look_up(rows, to_light)
            if gain_at is not None:
                g = cv2.LUT(index(np.arange(y0, y1, dtype=np.float32) - np.float32(cy)), gain_at[:, None])
                light = cv2.multiply(light, cv2.merge([g, g, g]), scale=1.0 / light_top)
            else:
                light = cv2.multiply(light, (1.0 / light_top,) * 4)
            if data.shade is not None:
                light = cv2.multiply(light, _shade_rows(data.shade, h, w, y0, y1))
            root = cv2.sqrt(cv2.sqrt(light))
            rows = cv2.LUT(cv2.multiply(root, (float(_TABLE - 1),) * 4, dtype=cv2.CV_16U), to_frame[:, None])
        if p["vignette_amount"] != 0:
            by_hand = _vignette_gain(y1 - y0, w, p, (0.0, y0 / h, 1.0, (y1 - y0) / h))
            rows = srgb_mod.from_float(srgb_mod.to_float(rows) * by_hand[..., None], frame.dtype)
        return rows

    out = np.empty_like(frame)

    def band(y0: int) -> None:
        y1 = min(h, y0 + _BAND_ROWS)
        if not moves:
            out[y0:y1] = light_of_rows(y0, y1)
            return
        py = np.arange(y0, y1, dtype=np.float32) - np.float32(cy)
        u2 = index(py)
        grids = []
        for c in ((0, 1, 2) if apart else (1,)):
            f = cv2.LUT(u2, reads[c])
            grids.append((f * px[None] + np.float32(cx), f * py[:, None] + np.float32(cy)))
        top = max(0, int(min(float(g[1].min()) for g in grids)) - 2)
        end = min(h, int(max(float(g[1].max()) for g in grids)) + 4)
        rows = light_of_rows(min(top, h - 1), max(end, min(top, h - 1) + 1))
        off = np.float32(min(top, h - 1))
        done = [cv2.remap(cv2.extractChannel(rows, c) if apart else rows, x, y - off, cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE) for c, (x, y) in enumerate(grids)]
        out[y0:y1] = cv2.merge(done) if apart else done[0]

    starts = range(0, h, _BAND_ROWS)
    if len(starts) == 1:
        band(0)
        return out
    with ThreadPoolExecutor(max_workers=_WORKERS) as pool:
        for done in pool.map(band, starts):
            assert done is None
    return out
