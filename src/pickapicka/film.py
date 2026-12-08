"""Film emulation: the chain, not a filter.

A "film look" shipped as a colour LUT plus white noise reads as a filter because
that is what it is. Film is a sequence of physical effects and each one is
separately recognisable, so this builds them in the order the physics happens:

  1. `tone`      exposure onto the emulsion. The characteristic (Hurter-Driffield)
                 response is applied to *log* exposure, per channel, with a toe
                 and a shoulder — which is where film's highlight retention comes
                 from. Then a dye-density crosstalk matrix, in density space,
                 because each dye layer absorbs outside its own band. That matrix
                 is what produces the shadow/highlight colour crossover film is
                 recognised by, and it is the part a per-channel curve cannot do.
  2. `halation`  light that reaches the film base scatters and re-exposes the
                 emulsion from behind. That light is mostly red, and the
                 red-sensitive layer sits deepest, so the bleed is red: a warm
                 glow around a bright edge, strongest around a red light.
  3. `grain`     silver halide crystals are discrete and randomly placed. Not
                 additive gaussian noise: the variance depends on local density,
                 the structure is spatially correlated, and the grain must not
                 change size when the image is resized — otherwise the thumbnail,
                 the fit preview, the 1:1 view and the export each look different.

Everything is measured against the whole frame and takes a `roi`, so one window
of a photo renders identically to the same part of the full frame. That is the
same contract the rest of the pipeline keeps, and the reason a 1:1 view can be
trusted while grading.

References behind the choices:
  Newson, Delon, Galerne, "A Stochastic Film Grain Model for
    Resolution-Independent Rendering", Computer Graphics Forum 2017.
  Norkin, Birkbeck, "Film Grain Synthesis for AV1", DCC 2018, and AV1 spec
    section 7.18.3 — autoregressive template plus a scaling function of luma.
"""
from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from . import lut as lut_mod
from . import srgb as srgb_mod
from .sliders import tenth

# A stock is nothing but a named set of these numbers.
DEFAULT_FILM: dict[str, Any] = {
    "enabled": False,
    "stock": "",          # which preset these came from, for the UI only
    # A datasheet stock (see `emulsions`): its table takes the place of the
    # curve and colour below. "" draws them from the sliders.
    "emulsion": "",
    "strength": 100,      # blend the whole chain against the ungraded input
    # --- characteristic curve -------------------------------------------
    "contrast": 69,       # how far towards the film response to go
    "toe": 60,            # how pronounced the shadow roll-off is
    "shoulder": 45,       # how pronounced the highlight roll-off is
    # --- colour ---------------------------------------------------------
    "crosstalk": 61,      # strength of the dye-density matrix
    "warmth": 32,         # -100 cool .. +100 warm, as a density offset
    "split": -33,         # crossover: which way shadows and highlights part
    # --- halation -------------------------------------------------------
    "halation": 66,
    "halation_radius": 29,
    # Process 3 reads these two; before it the bleed was always 50 and 70.
    "halation_color": 50,      # 0 deep red .. 100 orange-yellow
    "halation_threshold": 70,  # how bright a pixel must be to bleed
    # --- grain ----------------------------------------------------------
    "grain": 86,
    "grain_size": 0,      # 0 is the finest grain that survives being looked at
    "grain_rough": 49,    # how correlated the structure is
    # Process 3 reads these three; before it the grain was mono, peaked at mid
    # grey and the same on skin as anywhere else.
    "grain_tone": -25,    # -100 strongest in the shadows .. +100 in the highlights
    "grain_color": 20,    # 0 one grain for all three dye layers .. 100 each its own
    "grain_skin": 50,     # how much less grain on a face's skin, in percent
}

_RANGES: dict[str, tuple[float, float]] = {
    "strength": (0, 100),
    "contrast": (0, 100),
    "toe": (0, 100),
    "shoulder": (0, 100),
    "crosstalk": (0, 100),
    "warmth": (-100, 100),
    "split": (-100, 100),
    "halation": (0, 100),
    "halation_radius": (0, 100),
    "halation_color": (0, 100),
    "halation_threshold": (0, 100),
    "grain": (0, 100),
    "grain_size": (0, 100),
    "grain_rough": (0, 100),
    "grain_tone": (-100, 100),
    "grain_color": (0, 100),
    "grain_skin": (0, 100),
}

_EPS = 1e-5
_LUMA_ROW = np.array([[0.2126, 0.7152, 0.0722]], dtype=np.float32)
_LUT_N = 256

# Film sees light in stops around a mid grey, not in code values. 18% grey and
# six stops either side is about the latitude of a colour negative.
_MID_GREY = 0.18
_LATITUDE = 6.0

# The preview size the grain lattice is calibrated against: at this width,
# size 0 is 2.5 px per crystal and size 100 is 8 px.
_GRAIN_FINE = 2400     # crystals across the frame at the fine end
_GRAIN_COARSE = 300    # ...and at the coarse, pushed end


def normalize(raw: Any) -> dict[str, Any] | None:
    """Clamp into a full dict, or None when the result would change nothing."""
    if not isinstance(raw, dict):
        return None
    out = dict(DEFAULT_FILM)
    out["enabled"] = bool(raw.get("enabled", False))
    stock = raw.get("stock")
    out["stock"] = str(stock)[:40] if isinstance(stock, str) else ""
    emulsion = raw.get("emulsion")
    if isinstance(emulsion, str) and emulsion:
        assert emulsion in emulsions(), f"unknown film emulsion {emulsion!r}"
        out["emulsion"] = emulsion
    for key, (lo, hi) in _RANGES.items():
        if raw.get(key) is None:
            continue
        try:
            val = float(raw[key])
        except (TypeError, ValueError):
            continue
        out[key] = tenth(min(hi, max(lo, val)))
    if is_neutral(out):
        return None
    return out


def is_neutral(film: dict[str, Any] | None) -> bool:
    """True when the chain would leave the pixels alone."""
    if not film or not film.get("enabled"):
        return True
    f = {**DEFAULT_FILM, **film}
    if f["strength"] <= 0:
        return True
    if f["emulsion"]:
        return False
    # Every stage at zero: no response shaping, no scatter, no crystals.
    return (f["contrast"] == 0 and f["crosstalk"] == 0 and f["warmth"] == 0
            and f["split"] == 0 and f["halation"] == 0 and f["grain"] == 0)


# ----- 1. characteristic curve and dye crosstalk ---------------------------

def _density_curve(f: dict[str, Any]) -> np.ndarray:
    """The response as a 256-entry table: input tone in, density out.

    A generalised logistic in log-exposure. The toe and shoulder exponents move
    the two ends independently, which is what a plain gamma or a symmetric
    sigmoid cannot do, and the whole thing stays monotone so no tone inverts.
    """
    x = np.linspace(0.0, 1.0, _LUT_N, dtype=np.float64)
    # Into log exposure, in stops around mid grey.
    lin = np.clip(x, _EPS, 1.0) ** 2.2
    stops = np.log2(lin / _MID_GREY)
    t = np.clip((stops + _LATITUDE) / (2.0 * _LATITUDE), 0.0, 1.0)
    # Where mid grey and diffuse white sit on that axis.
    t_grey = 0.5
    t_white = (np.log2(1.0 / _MID_GREY) + _LATITUDE) / (2.0 * _LATITUDE)

    # Toe below the pivot, shoulder above it, meeting at mid grey. One logistic
    # across the whole range cannot do this: it pivots wherever its own centre
    # falls, which was below mid grey, so it brightened the midtones and pushed
    # the upper ones past white — a sky came back as paper. Two segments pin
    # (0,0), mid grey and white, so nothing clips and nothing drifts.
    toe = 1.0 + (f["toe"] / 100.0) * 1.3
    sho = 1.0 + (f["shoulder"] / 100.0) * 1.3
    lower = t_grey * np.clip(t / t_grey, 0.0, 1.0) ** toe
    span = max(t_white - t_grey, _EPS)
    u = np.clip((t - t_grey) / span, 0.0, 1.0)
    upper = t_grey + span * (1.0 - (1.0 - u) ** sho)
    s = np.where(t <= t_grey, lower, upper)
    # Above diffuse white the response keeps rising, or specular highlights would
    # flatten into a solid patch.
    over = np.clip((t - t_white) / max(1.0 - t_white, _EPS), 0.0, 1.0)
    s = s + over * (1.0 - t_white)

    # Back out the same way, so exponents of one give exactly the identity.
    out_lin = _MID_GREY * np.exp2(s * 2.0 * _LATITUDE - _LATITUDE)
    resp = np.clip(out_lin, 0.0, 1.0) ** (1.0 / 2.2)
    # Contrast is how far towards that response to go. At zero the stage is the
    # identity, because a stock with no curve of its own must not touch the tone.
    k = f["contrast"] / 100.0
    return (resp * k + x * (1.0 - k)).astype(np.float32)


def _crosstalk_matrix(f: dict[str, Any]) -> np.ndarray:
    """The dye-density matrix. Off-diagonal terms are one layer absorbing light
    meant for another; `split` makes the leak asymmetric, which is what tips the
    shadows one way and the highlights the other."""
    c = (f["crosstalk"] / 100.0) * 0.22
    sp = f["split"] / 100.0 * 0.5
    m = np.array([
        [1.0,               c * (1.0 + sp),  c * (0.55 - sp)],
        [c * (0.75 - sp),   1.0,             c * (0.75 + sp)],
        [c * (0.5 + sp),    c * (1.0 - sp),  1.0],
    ], dtype=np.float32)
    # Keep the matrix neutral overall, or the whole image gains a cast that the
    # white balance then has to undo.
    return m / m.sum(axis=1, keepdims=True)


def _apply_tone(img: np.ndarray, f: dict[str, Any]) -> np.ndarray:
    """The curve and the matrix, both in density space. `img` is float [0,1].

    The curve is pointwise and per-channel, so it goes through a 256-entry
    cv2.LUT over an 8-bit copy rather than three np.interp passes over the
    floats: about 40x quicker on a 2048 px frame, for a rounding error of a level
    out of 255. Same trade the rest of the pipeline already makes.
    """
    curve = _density_curve(f)
    table = np.repeat((curve * 255.0).astype(np.uint8).reshape(256, 1), 3, axis=1)
    src8 = cv2.convertScaleAbs(img, alpha=255.0)
    dens = cv2.LUT(src8, table.reshape(256, 1, 3)).astype(np.float32) / 255.0
    m = _crosstalk_matrix(f)
    if not np.allclose(m, np.eye(3, dtype=np.float32), atol=1e-6):
        # Per pixel m . rgb, which is `dens @ m.T`: the same to a float32
        # rounding and thirty times quicker.
        dens = cv2.transform(dens, m)
    if f["warmth"]:
        # A density offset, so it acts like a filter over the lamp rather than a
        # gain on the code values: it moves the midtones and leaves the ends.
        w = f["warmth"] / 100.0 * 0.06
        dens = dens + np.array([w, w * 0.15, -w], dtype=np.float32)
    return np.clip(dens, 0.0, 1.0)


# ----- 2. halation ---------------------------------------------------------

# Red deepest, blue shallowest: the layer order is why the bleed is warm.
_HALATION_WEIGHT = np.array([1.0, 0.42, 0.16], dtype=np.float32)
# The widest blur run at the render's own size, in pixels. Wider, the mask is
# blurred at reduced size with the blur scaled to match: at full size a 27 px
# blur of a 2048 px preview cost 110 ms, and was most of the film look. Against
# the full-size blur the finished frame moves by at most 2 levels out of 255
# (halation at 100; a mean of 0.05), measured over the radius range on real
# photos. Above a 53 px blur this was already the path taken, the export's
# included.
_HALATION_BLUR_CAP = 20.0


# Process 3's bleed colour runs through three anchors: a deep red, where only
# the red-sensitive layer catches the scatter (a film with no anti-halation
# backing, the CineStill look), the orange of before at 50, and an orange-yellow
# where the scatter is strong enough to reach the green layer too.
_HALATION_COLORS = np.array([[1.0, 0.12, 0.04],
                             [1.0, 0.42, 0.16],
                             [1.0, 0.78, 0.40]], dtype=np.float32)


def _halation_weight(f: dict[str, Any], pv: int) -> np.ndarray:
    if pv < 3:
        return _HALATION_WEIGHT
    t = f["halation_color"] / 50.0          # 0..2 across the three anchors
    i = min(1, int(t))
    return _HALATION_COLORS[i] + (_HALATION_COLORS[i + 1] - _HALATION_COLORS[i]) * (t - i)


def _halation_knee(f: dict[str, Any], pv: int) -> float:
    # 70 is the 0.80 of before; 0 lets mid-light areas bleed, 100 only the
    # brightest few levels.
    return 0.80 if pv < 3 else 0.45 + 0.5 * f["halation_threshold"] / 100.0


def _halation_gain(amount: float, pv: int) -> float:
    # Before process 3 the gain stopped at 1.9, which on a thin bright line is a
    # faint warm rim at most. The first half of the slider keeps that response;
    # the second half goes on to a burnt-in bleed, 4.9 at the end: a lamp that
    # clipped has lost most of its light, and the bleed has to stand in for it.
    if pv < 3:
        return amount * 1.9
    return amount * 1.9 + 12.0 * max(0.0, amount - 0.5) ** 2


# Process 3's ring: its blur against the haze's, and its share of the light.
_HALATION_RING = 0.2
_HALATION_RING_SHARE = 0.5


def _halation_spread(hot: np.ndarray, radius: float) -> np.ndarray:
    """`hot` blurred by `radius`, at reduced resolution when wide: a wide
    gaussian over a soft mask does not need full resolution, and this is the
    expensive part."""
    scale = min(1.0, 320.0 / max(1.0, radius * 6.0), _HALATION_BLUR_CAP / radius)
    if scale < 1.0:
        small = cv2.resize(hot, None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), radius * scale)
        return cv2.resize(small, (hot.shape[1], hot.shape[0]),
                          interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(hot, (0, 0), radius)


def _apply_halation(img: np.ndarray, f: dict[str, Any],
                    frame_long: float, pv: int = 2) -> np.ndarray:
    amount = f["halation"] / 100.0
    if amount <= 0:
        return img
    # Radius against the frame, so the preview is the export.
    radius = max(1.0, (f["halation_radius"] / 100.0) * 0.035 * frame_long)
    # What reaches the base is the light the layers above let through: the
    # yellow filter stops the blue and the green layer takes most of the green,
    # so it is mostly red. Process 3 reads the source from the red channel,
    # which is why a red tail light bleeds and a blue sign does not; before it
    # read luma, and a saturated red light (luma near 0.4) never bled at all.
    lum = img[..., 0] if pv >= 3 else cv2.transform(img, _LUMA_ROW)
    # A soft knee, but a high one by default. Scatter comes off specular
    # highlights and bright edges, not off every light area: a knee at 0.55
    # catches a whole sky and washes it to paper white, which is the difference
    # between halation and a veiling glare. The square keeps the ramp near the
    # top end. Process 3 lets the threshold move, for a deliberate glare.
    knee = _halation_knee(f, pv)
    hot = np.clip((lum - knee) / (1.0 - knee), 0.0, 1.0) ** 2.0
    spread = _halation_spread(hot, radius)
    if pv >= 3:
        # Light reflected off the film base comes back close to where it went
        # in, as a tight ring, as well as scattering wide. One wide gaussian
        # spreads a lamp's light so thin that a small source shows none of it;
        # splitting the same light between a ring and the haze keeps a large
        # bright area's glow and gives a small light its red edge.
        ring = _halation_spread(hot, max(1.0, radius * _HALATION_RING))
        spread = (1.0 - _HALATION_RING_SHARE) * spread + _HALATION_RING_SHARE * ring
    glow = spread[..., None] * _halation_weight(f, pv) * _halation_gain(amount, pv)
    if pv < 3:
        return img + glow * (1.0 - img)      # screen, so it cannot clip past white
    # The gain now goes past 1, where a plain screen would overshoot white. Light
    # added to light saturates instead: 1 - (1 - x) e^-g is the screen for small
    # g and never reaches white, so the red of the bleed survives its core.
    # Added in linear light, as light adds: a glow of 1% of a lamp more than
    # doubles a night background, where added to the encoded value it was lost.
    lin = srgb_mod.to_linear(img)
    return srgb_mod.from_linear(1.0 - (1.0 - lin) * np.exp(-glow))


# ----- 3. grain ------------------------------------------------------------

# Grain fields last asked for. A field depends only on the grain settings, the
# window and the seed, and a slider drag over anything else asks for the same
# one on every render: 40 ms of noise and resampling each time on a 2048 px
# preview. Entries are read-only and shared.
_GRAIN_CACHE: "OrderedDict[tuple, np.ndarray]" = OrderedDict()
_GRAIN_CACHE_MAX = 4
_GRAIN_LOCK = threading.Lock()


def _grain_field(f: dict[str, Any], shape: tuple[int, int],
                 roi: tuple[float, float, float, float], frame_w: float,
                 frame_h: float, seed: int, pv: int = 2) -> np.ndarray:
    # Process 3's field also depends on the colour mix; the tone and the skin
    # only weight it, so they stay out of the key.
    model = (3, f["grain_color"]) if pv >= 3 else (2,)
    key = (model, f["grain_size"], f["grain_rough"], tuple(shape), tuple(roi),
           float(frame_w), float(frame_h), seed)
    with _GRAIN_LOCK:
        hit = _GRAIN_CACHE.get(key)
        if hit is not None:
            _GRAIN_CACHE.move_to_end(key)
            return hit
    build = _build_grain_field_v2 if pv >= 3 else _build_grain_field
    field = build(f, shape, roi, frame_w, frame_h, seed)
    field.flags.writeable = False
    with _GRAIN_LOCK:
        _GRAIN_CACHE[key] = field
        while len(_GRAIN_CACHE) > _GRAIN_CACHE_MAX:
            _GRAIN_CACHE.popitem(last=False)
    return field


def _build_grain_field(f: dict[str, Any], shape: tuple[int, int],
                       roi: tuple[float, float, float, float], frame_w: float,
                       frame_h: float, seed: int) -> np.ndarray:
    """A grain field for one window of the frame.

    Built on a lattice defined in *frame* coordinates, then sampled for the
    window being rendered. Two consequences, both required:

      - the grain is the same grain wherever it is asked for, so a 1:1 window
        shows what the export will have in that spot;
      - crystal size is fixed against the frame, not against the render, so it
        does not turn to fine sand in a thumbnail and boulders at 1:1.
    """
    h, w = shape
    # Crystal size belongs to the negative, so it is counted across the frame and
    # never in render pixels. The range spans a fine modern emulsion to a coarse
    # pushed one; at a 1280 px view the middle of it is about a pixel per crystal,
    # which is what a 35 mm scan at that size actually looks like. The previous
    # range started at 2.5 px per crystal, i.e. already coarser than anything
    # natural, which is why the finest setting was the only one that read right.
    cells = max(8, int(round(_GRAIN_FINE
                             - (f["grain_size"] / 100.0) * (_GRAIN_FINE - _GRAIN_COARSE))))
    if frame_w >= frame_h:
        gw, gh = cells, max(8, int(round(cells * frame_h / max(frame_w, _EPS))))
    else:
        gh, gw = cells, max(8, int(round(cells * frame_w / max(frame_h, _EPS))))
    rng = np.random.default_rng(seed)
    lattice = rng.standard_normal((gh, gw), dtype=np.float32)
    # Correlate it. White noise is sensor noise; grain has structure, and the
    # neighbour mixing is what gives it a clump size.
    rough = f["grain_rough"] / 100.0
    if rough > 0:
        k = cv2.GaussianBlur(lattice, (0, 0), 0.4 + rough * 1.1)
        k /= max(1e-6, float(k.std()))   # blurring alone would just be quieter
        lattice = k
    # The window, in lattice coordinates. Straight from the frame fractions, so
    # the same part of the photo always lands on the same crystals.
    x0, x1 = roi[0] * gw, (roi[0] + roi[2]) * gw
    y0, y1 = roi[1] * gh, (roi[1] + roi[3]) * gh

    # Crystals finer than the output pixels are averaged, not point-sampled.
    # Point-sampling aliases, which is what forced the range to stop at 2.5 px per
    # crystal; area-averaging is what downsampling the export would do, so the
    # preview keeps predicting the file at any grain size.
    # The factor comes from the *frame*, not from this window. Deriving it from
    # the window makes the supersample step differ between a full render and a
    # crop of it, so the averaging lands on different phases and the 1:1 view
    # stops matching the export — it drifted by three levels before this.
    k = max(1, int(np.ceil(gw / max(frame_w, 1.0))),
            int(np.ceil(gh / max(frame_h, 1.0))))
    if k > 1:
        fine = _sample_lattice(lattice, x0, y0, x1, y1, w * k, h * k)
        return cv2.resize(fine, (w, h), interpolation=cv2.INTER_AREA)
    return _sample_lattice(lattice, x0, y0, x1, y1, w, h)


def _sample_lattice(lattice: np.ndarray, x0: float, y0: float, x1: float,
                    y1: float, w: int, h: int) -> np.ndarray:
    map_x = np.linspace(x0, x1, w, endpoint=False, dtype=np.float32)
    map_y = np.linspace(y0, y1, h, endpoint=False, dtype=np.float32)
    grid_x = np.tile(map_x, (h, 1))
    grid_y = np.repeat(map_y[:, None], w, axis=1)
    return cv2.remap(lattice, grid_x, grid_y, interpolation=cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_REFLECT)


def _apply_grain(img: np.ndarray, f: dict[str, Any],
                 roi: tuple[float, float, float, float],
                 frame_w: float, frame_h: float, seed: int) -> np.ndarray:
    amount = f["grain"] / 100.0
    if amount <= 0:
        return img
    field = _grain_field(f, img.shape[:2], roi, frame_w, frame_h, seed)
    lum = cv2.transform(img, _LUMA_ROW)
    # Grain lives in the mid-densities: clear film has no crystals to see and
    # fully exposed film is packed solid. Peaks around the middle, and 4L(1-L)
    # is the cheapest curve with that shape.
    weight = (4.0 * lum * (1.0 - lum)).astype(np.float32)
    sigma = amount * 0.045
    return img + (field * weight)[..., None] * sigma


# ----- the chain -----------------------------------------------------------

# ----- 3b. grain, process 3 ------------------------------------------------
#
# The lattice above has one structure size: white noise blurred once, so every
# clump is the same size and shape, and the same clump goes on all three
# channels with a strength that only follows mid grey. Measured, it is neither
# periodic nor anisotropic; it reads as regular because it is one size, grey
# and even, which no emulsion is. A negative holds crystals of many sizes in
# three dye layers, each with its own grain.
#
# Process 3 keeps the lattice's guarantees and changes what is drawn:
#   - three size classes, half, once and twice the mean crystal radius, with
#     `grain_rough` moving variance from the middle class to the two ends;
#   - a field per channel, mixed from one shared field and one of the
#     channel's own by `grain_color`;
#   - the strength follows `grain_tone` (where it peaks, shadows to
#     highlights) and `grain_skin` (less on a face's skin).
#
# Each class is white noise blurred by a gaussian. Its variance is normalised
# for the continuous field, sqrt(4 pi) sigma, so a class finer than a pixel is
# averaged down in a small render, as a small print averages it, rather than
# scaled back up to full strength.
#
# Resolution independence is kept by drawing everything against the frame:
# noise comes in blocks anchored to the frame's pixel grid, and each class is
# computed per fixed tile of the frame (with a margin the blur can read). A
# window computes the same tiles a full render does, from the same numbers in
# the same arrays, so a 1:1 view is the export's own grain, exactly. A coarse
# class is drawn on a coarser grid (a power of two) and blurred there by 1.5-3
# of its cells, then scaled up: the cost stays flat however large the grain.

_G_TILE = 512                 # render px per tile, a multiple of every grid spacing
_G_BLOCK = 128                # noise is drawn in blocks of this many grid cells
_G_CLASSES = (0.5, 1.0, 2.0)  # class sizes, as multiples of the mean crystal radius
_G_SPAN = 1.5                 # a class is blurred by at least this many of its cells
_G_REACH = 4.0                # OpenCV's float gaussian reads four sigmas out
_G_SEED_OFF = 1 << 24         # block indices made non-negative for SeedSequence
# Amplitude at grain 100 and size 50 in the export, matched to the lattice's,
# so a number on the slider means about what it did (see test_film).
_G_SIGMA = 0.045


# The lattice's blur and cubic sampling made each of its crystals read larger
# than a cell. Measured as the lag where the autocorrelation falls to a half, at
# structure 50 in a 7028 px export, 1.9 times the half-cell radius gives the same
# grain size from size 0 to 100 (5, 6, 7-8 and 34-40 px), so the size slider
# means what it did.
_G_RADIUS = 1.9


def _grain_radius_px(f: dict[str, Any], frame_long: float) -> float:
    """Mean crystal radius in render pixels, on the lattice's crystal count, so
    the size slider keeps its range."""
    cells = max(8.0, _GRAIN_FINE - (f["grain_size"] / 100.0) * (_GRAIN_FINE - _GRAIN_COARSE))
    return _G_RADIUS * 0.5 * frame_long / cells


def _grain_classes(f: dict[str, Any], frame_long: float) -> list[tuple[float, float]]:
    """(sigma in render px, share of the variance) for each size class. The
    shares sum to one, so the field's variance does not depend on structure."""
    r = _grain_radius_px(f, frame_long)
    s = f["grain_rough"] / 100.0
    shares = (0.30, 0.55 - 0.35 * s, 0.15 + 0.35 * s)
    return [(r * m, sh) for m, sh in zip(_G_CLASSES, shares)]


def _grid_spacing(sigma: float) -> int:
    """The coarsest power-of-two grid, at most 64 px, on which `sigma` still
    spans `_G_SPAN` cells."""
    s = 1
    while s < 64 and sigma / (2 * s) >= _G_SPAN:
        s *= 2
    return s


def _noise(seed: int, key: tuple[int, ...], gx0: int, gy0: int, gw: int, gh: int,
           memo: dict[tuple, np.ndarray]) -> np.ndarray:
    """Standard normal noise over cells [gx0, gx0+gw) x [gy0, gy0+gh) of one
    grid, drawn in blocks anchored to the frame, so any region of the grid gets
    the same numbers. `key` names the grid: class, layer and spacing."""
    b = _G_BLOCK
    out = np.empty((gh, gw), np.float32)
    for by in range(gy0 // b, (gy0 + gh - 1) // b + 1):
        for bx in range(gx0 // b, (gx0 + gw - 1) // b + 1):
            mk = (key, bx, by)
            blk = memo.get(mk)
            if blk is None:
                ss = np.random.SeedSequence([seed, *key, bx + _G_SEED_OFF, by + _G_SEED_OFF])
                blk = np.random.default_rng(ss).standard_normal((b, b), dtype=np.float32)
                memo[mk] = blk
            x0, x1 = max(gx0, bx * b), min(gx0 + gw, (bx + 1) * b)
            y0, y1 = max(gy0, by * b), min(gy0 + gh, (by + 1) * b)
            out[y0 - gy0:y1 - gy0, x0 - gx0:x1 - gx0] = \
                blk[y0 - by * b:y1 - by * b, x0 - bx * b:x1 - bx * b]
    return out


def _grain_tile(f: dict[str, Any], classes: list[tuple[float, float]], seed: int,
                tx: int, ty: int, memo: dict[tuple, np.ndarray]) -> np.ndarray:
    """One tile of the field, (T, T, 3): the same numbers whichever window asks."""
    t = _G_TILE
    cc = f["grain_color"] / 100.0
    mono, own = np.float32(np.sqrt(1.0 - cc)), np.float32(np.sqrt(cc))
    out = np.zeros((t, t, 3), np.float32)
    for k, (sigma, share) in enumerate(classes):
        if share <= 0.0:
            continue
        s = _grid_spacing(sigma)
        sl = sigma / s                       # the class, in this grid's cells
        # Each cell is the average of the field over its area, and a box of one
        # cell adds 1/12 to a gaussian's variance on each axis. Blurring the
        # cell noise by the class's own sigma instead overstates a class finer
        # than a cell (at 0.3 cells, 2.5 times the variance), so fine grain grew
        # stronger in a small render rather than averaging away.
        sb = float(np.sqrt(sl * sl + 1.0 / 12.0))
        n = t // s                            # the tile, in cells
        m = int(np.ceil(_G_REACH * sb)) + 3   # what the blur and the cubic read beyond it
        gx0, gy0, size = tx * n - m, ty * n - m, n + 2 * m
        # sqrt(4 pi) sigma makes the continuous field's variance one; averaged
        # over a cell it then comes out sigma^2 / sb^2 of that, as it should.
        gain = np.float32(np.sqrt(share) * np.sqrt(4.0 * np.pi) * sl)
        shared = _noise(seed, (k, 0, s), gx0, gy0, size, size, memo)

        def draw(layer: np.ndarray) -> np.ndarray:
            g = cv2.GaussianBlur(layer, (0, 0), sb, borderType=cv2.BORDER_REFLECT)
            if s > 1:
                g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
            off = m * s
            return g[off:off + t, off:off + t]

        if cc <= 0.0:
            out += (gain * draw(shared))[..., None]
            continue
        for c in range(3):
            mixed = shared * mono + _noise(seed, (k, c + 1, s), gx0, gy0, size, size, memo) * own
            out[..., c] += gain * draw(mixed)
    return out


def _build_grain_field_v2(f: dict[str, Any], shape: tuple[int, int],
                          roi: tuple[float, float, float, float], frame_w: float,
                          frame_h: float, seed: int) -> np.ndarray:
    """The process 3 field for one window, (h, w, 3), cut from frame tiles."""
    h, w = shape
    classes = _grain_classes(f, max(frame_w, frame_h))
    ox, oy = int(round(roi[0] * frame_w)), int(round(roi[1] * frame_h))
    t = _G_TILE
    out = np.empty((h, w, 3), np.float32)
    memo: dict[tuple, np.ndarray] = {}
    for ty in range(oy // t, (oy + h - 1) // t + 1):
        for tx in range(ox // t, (ox + w - 1) // t + 1):
            tile = _grain_tile(f, classes, seed, tx, ty, memo)
            x0, x1 = max(ox, tx * t), min(ox + w, (tx + 1) * t)
            y0, y1 = max(oy, ty * t), min(oy + h, (ty + 1) * t)
            out[y0 - oy:y1 - oy, x0 - ox:x1 - ox] = \
                tile[y0 - ty * t:y1 - ty * t, x0 - tx * t:x1 - tx * t]
    return out


def _tone_weight(lum: np.ndarray, tone: float) -> np.ndarray:
    """Grain strength by brightness, peaking at 1. At tone 0 it is the old
    4L(1-L), peaking at mid grey; `tone` moves the peak from 0.2 (shadows) to
    0.8 (highlights), as (L/p)^2p ((1-L)/(1-p))^2(1-p) does."""
    p = 0.5 + 0.3 * tone / 100.0
    if abs(p - 0.5) < 1e-6:
        return (4.0 * lum * (1.0 - lum)).astype(np.float32)
    lo = np.power(np.clip(lum, 0.0, 1.0) / p, 2.0 * p)
    hi = np.power(np.clip(1.0 - lum, 0.0, 1.0) / (1.0 - p), 2.0 * (1.0 - p))
    return (lo * hi).astype(np.float32)


def _apply_grain_v2(img: np.ndarray, f: dict[str, Any],
                    roi: tuple[float, float, float, float], frame_w: float,
                    frame_h: float, seed: int, hold: np.ndarray | None) -> np.ndarray:
    amount = f["grain"] / 100.0
    if amount <= 0:
        return img
    field = _grain_field(f, img.shape[:2], roi, frame_w, frame_h, seed, pv=3)
    weight = _tone_weight(cv2.transform(img, _LUMA_ROW), f["grain_tone"])
    if hold is not None and f["grain_skin"] > 0:
        assert hold.shape == img.shape[:2], "the skin map is not this array's"
        weight = weight * (1.0 - (f["grain_skin"] / 100.0) * hold)
    return img + field * (weight * (amount * _G_SIGMA))[..., None]


def seed_for(key: str) -> int:
    """A stable seed per photo, so the grain does not crawl between renders."""
    return int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=4).digest(),
                          "little")


def apply_film(img: np.ndarray, film: dict[str, Any] | None,
               roi: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
               seed: int = 0, pv: int = 2,
               hold: np.ndarray | None = None) -> np.ndarray:
    """Run the chain over float32 RGB in [0,1]. Returns float32 in [0,1].

    `roi` says where `img` sits in the whole photo, so the halation radius and
    the grain lattice are measured against the frame rather than this array.
    `pv` is the edit's process version: before 3 the halation and the grain are
    exactly what they were. `hold` is how much of each pixel is a face's skin
    (0..1, this array's shape), for process 3's `grain_skin`; None when the
    window holds no face.
    """
    if is_neutral(film):
        return img
    f = {**DEFAULT_FILM, **(film or {})}
    h, w = img.shape[:2]
    frame_w, frame_h = w / max(roi[2], _EPS), h / max(roi[3], _EPS)
    frame_long = max(frame_w, frame_h)

    if f["emulsion"] and pv >= 3:
        # A stock in process 3 runs as the film does: halation is light inside
        # the emulsion, so it goes on before the negative; the grain is in each
        # layer's density; then the scan or the print.
        lit = _apply_halation(img, f, frame_long, pv)
        out = _apply_emulsion(lit, f["emulsion"])
        out = _apply_density_grain(out, lit, f, roi, frame_w, frame_h, seed, hold)
        # The curve and colour sliders go on top of a stock, from zero: at zero
        # Curve, Crosstalk and Warmth the stage is the identity (crossover only
        # tilts the crosstalk), so the stock alone skips it.
        if f["contrast"] or f["crosstalk"] or f["warmth"]:
            out = _apply_tone(out, f)
    else:
        if f["emulsion"]:
            out = _apply_emulsion(img, f["emulsion"])
            if f["contrast"] or f["crosstalk"] or f["warmth"]:
                out = _apply_tone(out, f)
        else:
            out = _apply_tone(img, f)
        out = _apply_halation(out, f, frame_long, pv)
        if pv >= 3:
            out = _apply_grain_v2(out, f, roi, frame_w, frame_h, seed, hold)
        else:
            out = _apply_grain(out, f, roi, frame_w, frame_h, seed)
    out = np.clip(out, 0.0, 1.0)

    s = f["strength"] / 100.0
    if s < 1.0:
        out = img * (1.0 - s) + out * s
    return out.astype(np.float32)


def padding(film: dict[str, Any] | None, frame_long: float) -> float:
    """Neighbourhood the chain reaches for, in pixels — halation is a blur, so a
    window cut exactly to size would show a seam at its edge."""
    if is_neutral(film):
        return 0.0
    f = {**DEFAULT_FILM, **(film or {})}
    if not f["halation"]:
        return 0.0
    return (f["halation_radius"] / 100.0) * 0.035 * frame_long * 3.0


# ----- stocks -------------------------------------------------------------
# Named sets of the numbers above. Deliberately not named after products: these
# are shapes that read like a class of film, not measured profiles of one.

STOCKS: dict[str, dict[str, Any]] = {
    "Neutral negative": {
        "contrast": 62, "toe": 52, "shoulder": 50, "crosstalk": 48,
        "warmth": 14, "split": -18, "halation": 52, "halation_radius": 30,
        "grain": 72, "grain_size": 14, "grain_rough": 50,
    },
    "Warm portrait": {
        "contrast": 56, "toe": 64, "shoulder": 60, "crosstalk": 58,
        "warmth": 38, "split": 26, "halation": 64, "halation_radius": 38,
        "grain": 62, "grain_size": 10, "grain_rough": 55,
    },
    "Cool consumer": {
        "contrast": 72, "toe": 44, "shoulder": 44, "crosstalk": 54,
        "warmth": -30, "split": -34, "halation": 56, "halation_radius": 26,
        "grain": 84, "grain_size": 22, "grain_rough": 48,
    },
    "Punchy slide": {
        "contrast": 86, "toe": 26, "shoulder": 30, "crosstalk": 34,
        "warmth": 12, "split": -12, "halation": 40, "halation_radius": 20,
        "grain": 46, "grain_size": 4, "grain_rough": 42,
    },
    "Push-processed": {
        "contrast": 80, "toe": 38, "shoulder": 38, "crosstalk": 66,
        "warmth": 22, "split": 40, "halation": 78, "halation_radius": 44,
        "grain": 96, "grain_size": 34, "grain_rough": 62,
    },
    # Overdone on purpose: a very long toe, halation at the stop and warmth well
    # up. Reads like a flared, hazy frame rather than a clean negative.
    "Heavy glow": {
        "contrast": 77, "toe": 86, "shoulder": 39, "crosstalk": 25,
        "warmth": 49, "split": 0, "halation": 100, "halation_radius": 35,
        "grain": 90, "grain_size": 13, "grain_rough": 67,
    },
    "Fine grain": {
        "contrast": 70, "toe": 46, "shoulder": 48, "crosstalk": 30,
        "warmth": 8, "split": -10, "halation": 44, "halation_radius": 22,
        "grain": 70, "grain_size": 0, "grain_rough": 45,
    },
}

# ----- datasheet emulsions --------------------------------------------------
#
# Kodak colour negatives computed from their published curves by
# tools/film_stocks/bake.py, each seen two ways: scanned (`<id>`, a neutral
# inversion, soft) and printed on Endura Premier paper (`<id>-print`, punchy).
# Each is two 33^3 tables, so the grain can go where film has it, in the
# negative: `stocks/negative/<id>.json` exposes encoded sRGB to the three layer
# densities (scaled into [0, 1]) and holds each layer's grain against its
# density; `stocks/<id>.json` develops those densities to encoded sRGB, as a
# scan or a print. Together they keep mid grey where it was.
# The data's source and licence: tools/film_stocks/NOTICE.md.

_EMULSION_DIR = Path(__file__).resolve().parent / "stocks"
_NEGATIVE_DIR = _EMULSION_DIR / "negative"


def _table_params(blob: str, size: int, name: str) -> dict[str, Any]:
    lut_mod.unpack_table(blob, size ** 3)      # checks the count
    return {"enabled": True, "name": name, "amount": 100, "dim": 3, "size": size,
            "domain_min": [0.0, 0.0, 0.0], "domain_max": [1.0, 1.0, 1.0], "table": blob}


@lru_cache(maxsize=1)
def emulsions() -> dict[str, dict[str, Any]]:
    """Every shipped emulsion by id, in display order: each stock's scan,
    then its print."""
    found = {}
    for path in sorted(_EMULSION_DIR.glob("*.json")):
        e = json.loads(path.read_text())
        assert e["id"] == path.stem, f"{path.name} holds {e['id']!r}"
        # base64 of size^3 entries of three uint16s
        assert len(e["develop"]) == 4 * -(-(e["size"] ** 3 * 6) // 3), f"{path.name}: wrong table length"
        assert (_NEGATIVE_DIR / f"{e['negative']}.json").is_file(), \
            f"{path.name}: no negative {e['negative']!r}"
        found[e["id"]] = e
    assert found, f"no film emulsions in {_EMULSION_DIR}"
    return dict(sorted(found.items(), key=lambda kv: kv[1]["order"]))


@lru_cache(maxsize=None)
def _negative(stock_id: str) -> dict[str, Any]:
    """A stock's negative: the exposure table, and each layer's grain as
    sigma_D against the table's own [0, 1] scale, at evenly spaced densities."""
    n = json.loads((_NEGATIVE_DIR / f"{stock_id}.json").read_text())
    assert n["id"] == stock_id, f"negative/{stock_id}.json holds {n['id']!r}"
    span = np.array([hi - lo for lo, hi in n["range"]], np.float32)
    assert span.shape == (3,) and (span > 0).all()
    grain = np.asarray(n["grain"], np.float32)
    assert grain.ndim == 2 and grain.shape[0] == 3 and grain.shape[1] >= 2 and (grain > 0).all()
    return {"expose": _table_params(n["expose"], n["size"], stock_id),
            "grain": grain / span[:, None], "source": n["grain_source"]}


@lru_cache(maxsize=None)
def _develop_lut(emulsion: str) -> dict[str, Any]:
    e = emulsions()[emulsion]
    return _table_params(e["develop"], e["size"], e["name"])


def compose_tables(expose: dict[str, Any], develop: dict[str, Any]) -> str:
    """One table that exposes and develops, sampled at the exposure table's
    nodes; the bake checks it against the model as it checks the pair."""
    n = expose["size"]
    assert develop["size"] == n
    nodes = lut_mod.identity_table(3, n).reshape(n * n, n, 3)    # remap wants under 32767 a side
    out = lut_mod.apply_lut(lut_mod.apply_lut(nodes, expose), develop)
    return lut_mod.pack_table(out.reshape(-1, 3))


@lru_cache(maxsize=None)
def _emulsion_lut(emulsion: str) -> dict[str, Any]:
    e = emulsions()[emulsion]
    neg = _negative(e["negative"])
    return _table_params(compose_tables(neg["expose"], _develop_lut(emulsion)), e["size"], e["name"])


def _apply_emulsion(img: np.ndarray, emulsion: str) -> np.ndarray:
    """The stock without grain, in one table."""
    return lut_mod.apply_lut(img.astype(np.float32, copy=False), _emulsion_lut(emulsion))


def _layer_grain(dens: np.ndarray, neg: dict[str, Any]) -> np.ndarray:
    """Each layer's grain at its density, in the table's density scale:
    linear between the samples, held at the ends (a remap, four times quicker
    than gathering)."""
    g = neg["grain"]
    out = np.empty_like(dens)
    rows = np.zeros(dens.shape[:2], np.float32)
    for k in range(3):
        cols = np.ascontiguousarray(dens[..., k]) * np.float32(g.shape[1] - 1)
        out[..., k] = cv2.remap(g[k][None, :], cols, rows, cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE)
    return out


# The stand-in granularity is relative (the reference stock's green is one at
# net density 1.0), and how grainy is a slider: no sheet gives a still stock's
# absolute rms granularity. The level is set so grain 100 on the reference
# stock, scanned, gives mid grey the luma grain the slider route gives it at
# its peak (`_G_SIGMA`), with the layers independent, as they are on film.
_G_REFERENCE = "natural-400"


@lru_cache(maxsize=1)
def _density_grain_level() -> float:
    neg = _negative(emulsions()[_G_REFERENCE]["negative"])
    dev = _develop_lut(_G_REFERENCE)
    grey = np.full((1, 1, 3), 0.461, np.float32)          # linear 0.18
    u = lut_mod.apply_lut(grey, neg["expose"])[0, 0]
    step = np.float32(0.02)
    luma = np.asarray(_LUMA_ROW, np.float32)[0]
    pts = np.stack([u + step * e for e in np.eye(3, dtype=np.float32)]
                   + [u - step * e for e in np.eye(3, dtype=np.float32)])[None]
    v = lut_mod.apply_lut(pts.astype(np.float32), dev)[0] @ luma
    slope = (v[:3] - v[3:]) / (2 * step)                  # luma per unit of each layer
    sig = _layer_grain(u[None, None], neg)[0, 0]
    per_unit = float(np.sqrt(np.sum((slope * sig) ** 2)))
    assert per_unit > 0
    return _G_SIGMA / per_unit


def _tone_tilt(lum: np.ndarray, tone: float) -> np.ndarray:
    """A look on top of a stock's own grain: `tone` leans it towards the shadows
    (-) or the highlights (+), up to four times at the ends, one at mid grey."""
    if tone == 0:
        return np.ones(lum.shape, np.float32)
    return np.power(np.float32(4.0), (tone / 100.0) * (2.0 * lum - 1.0)).astype(np.float32)


def _apply_density_grain(out: np.ndarray, lit: np.ndarray, f: dict[str, Any],
                         roi: tuple[float, float, float, float], frame_w: float,
                         frame_h: float, seed: int, hold: np.ndarray | None) -> np.ndarray:
    """Grain in the negative: each layer's density moved by its own field, as
    strong as that layer's granularity at its density. The scan or the print
    then shows it through its own slope, so grain falls toward paper white in
    a print and keeps on into the highlights of a scan, as each does.

    `out` is the stock without grain, of `lit`. The published curves are
    large-area averages, so grain only adds fluctuation about them: the odd
    part of the development's response, (F(d + g) - F(d - g)) / 2, which keeps
    every cross-channel term and averages to exactly nothing. Added whole, a
    curve's bend would turn the grain into a cast as its slider rose (eleven
    levels of blue in a print at 100)."""
    amount = f["grain"] / 100.0
    if amount <= 0:
        return out
    neg = _negative(emulsions()[f["emulsion"]]["negative"])
    dev = _develop_lut(f["emulsion"])
    dens = lut_mod.apply_lut(lit, neg["expose"])
    field = _grain_field(f, dens.shape[:2], roi, frame_w, frame_h, seed, pv=3)
    weight = _tone_tilt(cv2.transform(lit, _LUMA_ROW), f["grain_tone"])
    if hold is not None and f["grain_skin"] > 0:
        assert hold.shape == dens.shape[:2], "the skin map is not this array's"
        weight = weight * (1.0 - (f["grain_skin"] / 100.0) * hold)
    level = np.float32(amount * _density_grain_level())
    step = field * _layer_grain(dens, neg) * (weight * level)[..., None]
    up, down = lut_mod.apply_lut(dens + step, dev), lut_mod.apply_lut(dens - step, dev)
    return out + np.float32(0.5) * (up - down)


def stock(name: str) -> dict[str, Any] | None:
    """A stock as a full film dict, ready to store on an edit."""
    preset = STOCKS.get(name)
    if preset is None:
        return None
    return normalize({**DEFAULT_FILM, **preset, "enabled": True, "stock": name})
