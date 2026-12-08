"""Bake the datasheet film stocks into the 3D tables the app ships.

    uv run --with colour-science python tools/film_stocks/bake.py

Each stock is a Kodak colour negative, computed from the manufacturers'
published curves (tables in ./data, copied by extract.py from
spectral_film_lut; see NOTICE.md), seen two ways. Each stock is written as
two 33^3 tables, so the app can grain the negative itself between them:

- src/pickapicka/stocks/negative/<id>.json, the exposure: encoded sRGB in,
  the negative's three layer densities out (scaled into the develop table's
  range), with each layer's grain against its density;
- src/pickapicka/stocks/<id>.json and <id>-print.json, the development:
  those densities in, encoded sRGB out, as one of

- `<id>`, scanned: the negative inverted by each layer's own mid-scale
  gamma, with black at the film base. Lab scanners are proprietary, so this
  is a neutral inversion, not a model of one; it keeps the film's colour
  response and its toe and shoulder at a system contrast near one.
- `<id>-print`, printed on Kodak Endura Premier paper, every stage below.
  A print's system contrast is about 1.7, so it is punchy, and a photo darker
  than mid grey gets darker still.

The app runs halation on the light before the negative, then exposes, adds
grain to each layer's density, and develops.

Grain (no Kodak still-film sheet gives granularity against density): each
layer's rms granularity against net density is the curve of the VISION3
motion picture stock nearest the stock's speed, a labelled stand-in, and the
stocks are scaled against each other by their Print Grain Index through an
assumed 80 log10 law (see VISION3 and PGI_8X below). How strong grain is
overall stays a slider in the app.

The pipeline, stage by stage, with where each number comes from:

1. Lattice: 33^3 nodes uniform in encoded sRGB, decoded with the sRGB curve
   (IEC 61966-2-1, the app's own `editing._srgb_to_linear`).
2. Exposure: linear sRGB to a reflectance spectrum with Mallett and Yuksel's
   sRGB basis (2019; colour-science, BSD-3), lit by CIE D55 as the stand-in
   for the datasheets' daylight, weighted by each layer's published spectral
   sensitivity. Linear in RGB, so it is one 3x3 matrix per stock.
3. Exposure scale: a flat grey of linear value G0 exposes every layer at the
   datasheet's printed Log H Ref. The sheets plot all three curves against one
   daylight log H, so a daylight neutral has equal exposure by definition.
4. Negative: Status M densities from each layer's published characteristic
   curve. No dye crosstalk: Status M densities are taken as printing
   densities, the approximation ISO 5800 (clause 8, NOTE) states.
5. Printing: paper log exposure = log T_k - D_k, with the three printer
   timings T_k solved so G0 prints back to G0, neutral (step 8).
6. Paper: Status A densities from Endura Premier's published curves.
7. Paper dyes: the analytical amounts of the published cyan, magenta and
   yellow dyes whose Status A densities (ANSI/ISO 5-3) are those densities,
   solved exactly, on a flat base at the curves' common D-min.
8. Viewing: reflectance under CIE D50 to XYZ, paper white to display white
   (ICC media-relative), Bradford to D65, linear sRGB, encoded.

Parameters that are not in any datasheet, and the rule each follows:
- G0 = 0.18, the 18 % card in scene-linear terms (ISO 12232 NOTE 1); the
  app's auto tone aims its median at 0.45 encoded, linear 0.17.
- The print aim: G0 back to G0. The app's looks never move exposure.
- The paper's spectral D-min: flat at 0.091, where its three curves start.
- Paper white to display white (media-relative), as a print is seen on screen.

Every check below must pass before a table is written.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import colour
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pickapicka import editing, film, lut  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = ROOT / "src" / "pickapicka" / "stocks"

SIZE = 33
G0 = 0.18
WL = np.arange(380.0, 781.0, 1.0)

# id -> (data file, neutral name, datasheet, Log H Ref printed on it, the
# datasheet's grey-card red Status M density band, or None where it prints none)
STOCKS = {
    "natural-160": ("kodak_portra_160", "Natural 160", "Kodak Professional Portra 160 (E-4051)", -1.051, (0.79, 0.89)),
    "natural-400": ("kodak_portra_400", "Natural 400", "Kodak Professional Portra 400 (E-4050)", -1.44, (0.77, 0.87)),
    "natural-800": ("kodak_portra_800", "Natural 800", "Kodak Professional Portra 800 (E-4040)", -1.74, None),
    "everyday-200": ("kodak_gold_200", "Everyday 200", "Kodak Gold 200 (E-7022)", -1.14, (0.85, 1.05)),
    "vivid-100": ("kodak_ektar_100", "Vivid 100", "Kodak Professional Ektar 100 (E-4046)", -0.84, (0.77, 0.87)),
}
PAPER = "kodak_endura_premier"
PAPER_SOURCE = "Kodak Professional Endura Premier paper (E-4070)"

# Grain. No Kodak still-film sheet gives granularity against density, so each
# stock borrows the per-layer curve of the VISION3 motion picture stock nearest
# its speed (in log speed; Ektar 100 sits between 50D and 200T and takes 50D,
# the finer, as it has the finest Print Grain Index of the five): a stand-in,
# not the stock's own data. sigma_D x 1000 at a 48 um aperture against net
# density above D-min, read from the sheets' vector charts (about 5 %
# accurate), at fog, the toe peak, mid-scale (log E 3.0) and log E 5.0. Points
# between are interpolated; the shallow second rise some records show near
# log E 3.5 is left out.
VISION3 = {
    "50D": ("Kodak VISION3 50D (H-1-5203t)", (
        ((0.0, 2.0), (0.16, 6.3), (1.04, 4.6), (1.81, 2.5)),       # red
        ((0.0, 1.9), (0.13, 6.8), (1.14, 4.7), (2.00, 3.1)),       # green
        ((0.0, 3.5), (0.12, 12.0), (1.16, 8.8), (1.96, 4.7)))),    # blue
    "200T": ("Kodak VISION3 200T (H-1-5213t)", (
        ((0.0, 3.0), (0.11, 9.1), (0.92, 5.3), (1.84, 4.5)),
        ((0.0, 3.2), (0.12, 9.7), (1.02, 6.5), (2.04, 4.7)),
        ((0.0, 11.0), (0.18, 23.0), (1.04, 16.0), (2.04, 12.0)))),
    "500T": ("Kodak VISION3 500T (H-1-5219t)", (
        ((0.0, 5.6), (0.17, 10.7), (0.98, 6.5), (1.77, 5.8)),
        ((0.0, 7.5), (0.21, 14.0), (1.13, 7.7), (2.10, 5.8)),
        ((0.0, 27.0), (0.24, 31.0), (1.13, 20.0), (2.06, 10.5)))),
}
GRAIN_STANDIN = {"natural-160": "200T", "natural-400": "500T", "natural-800": "500T",
                 "everyday-200": "200T", "vivid-100": "50D"}
# How grainy each stock is against Portra 400: the Print Grain Index its sheet
# gives at 8.8X from 35 mm (8x10 in), through 10^(dPGI / 80), the 80 log10
# grain ruler Kodak's patent US 5,629,769 reports. Kodak says PGI cannot be
# compared with rms granularity and publishes no conversion, so this is an
# assumption, used only for the stocks' grain relative to each other.
PGI_8X = {"natural-160": 50, "natural-400": 59, "natural-800": 70, "everyday-200": 64,
          "vivid-100": 38}
PGI_REF = PGI_8X["natural-400"]
GRAIN_SAMPLES = 65
# How far the develop table reaches past the densities the negative itself
# makes, for grain to move into rather than clip at.
DENSITY_MARGIN = 0.15


# ----- data ----------------------------------------------------------------

def _load(name: str) -> dict:
    return json.loads((DATA / f"{name}.json").read_text())


def _on_grid(pairs: list, log: bool) -> np.ndarray:
    """A digitized curve on WL. Log sensitivities become linear and are zero
    outside what the sheet plots (they fall off steeply there); densities hold
    their end values."""
    a = np.array(sorted(pairs), dtype=np.float64)
    x, y = a[:, 0], a[:, 1]
    if log:
        v = np.interp(WL, x, y)
        return np.where((WL >= x[0]) & (WL <= x[-1]), 10.0 ** v, 0.0)
    return np.interp(WL, x, y)


def _status(which: str) -> np.ndarray:
    """(3, WL) Status A or M spectral products (ANSI/ISO 5-3), each summing to
    one, linear interpolation of the log values and zero outside them."""
    tabs = json.loads((DATA / "status_density.json").read_text())[which]
    out = np.stack([_on_grid(t, log=True) for t in tabs])
    return out / out.sum(axis=1, keepdims=True)


# How far a digitized curve may fall back before it is more than tracing error:
# the brief's acceptance for a datasheet round trip.
_DIGITIZING = 0.02


def _curve(pairs: list) -> tuple[np.ndarray, np.ndarray]:
    """A characteristic curve, made monotonic. Density never falls with more
    exposure on a real curve; the digitized ones dip by up to 0.017 D (the
    paper's red toe), tracing error, which would otherwise reverse the order
    of the darkest greys. Larger dips stop the bake."""
    a = np.array(sorted(pairs), dtype=np.float64)
    assert np.all(np.diff(a[:, 0]) > 0), "a characteristic curve must rise in log H"
    y = np.maximum.accumulate(a[:, 1])
    assert (y - a[:, 1]).max() < _DIGITIZING, \
        f"a curve falls back {(y - a[:, 1]).max():.3f} D, more than digitizing error"
    return a[:, 0], y


def _sd(sd: colour.SpectralDistribution | colour.MultiSpectralDistributions) -> np.ndarray:
    return np.asarray(sd.copy().align(colour.SpectralShape(380, 780, 1)).values, dtype=np.float64)


BASIS = _sd(colour.recovery.MSDS_BASIS_FUNCTIONS_sRGB_MALLETT2019).T      # (3, WL)
D55 = _sd(colour.SDS_ILLUMINANTS["D55"])
D50 = _sd(colour.SDS_ILLUMINANTS["D50"])
CMF = _sd(colour.MSDS_CMFS["CIE 1931 2 Degree Standard Observer"]).T       # (3, WL)
STATUS_A = _status("STATUS_A")
STATUS_M = _status("STATUS_M")
assert np.allclose(BASIS.sum(axis=0), 1.0, atol=1e-4), "the basis must sum to a flat 1"

XYZ_TO_SRGB = np.asarray(colour.RGB_COLOURSPACES["sRGB"].matrix_XYZ_to_RGB, dtype=np.float64)
D65_XYZ = colour.xy_to_XYZ(colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["D65"])


# ----- the model -----------------------------------------------------------

class Print:
    """One negative printed on the paper; `render` takes linear sRGB."""

    def __init__(self, stock_id: str) -> None:
        name, _, _, self.log_h_ref, _ = STOCKS[stock_id]
        neg, paper = _load(name), _load(PAPER)
        assert neg["density_measure"] == "status_m" and paper["density_measure"] == "status_a"
        sens = np.stack([_on_grid(s, log=True) for s in neg["log_sensitivity"]])   # (3, WL)
        self.m = (sens * D55) @ BASIS.T                                             # layer k, rgb c
        self.neg = [_curve(c) for c in neg["sensiometric_curve"]]
        self.paper = [_curve(c) for c in paper["sensiometric_curve"]]
        dyes = np.stack([_on_grid(s, log=False) for s in paper["spectral_density"]])
        self.dyes = dyes / dyes.max(axis=1, keepdims=True)                           # peak-normalized
        self.dmin = min(y.min() for _, y in self.paper)
        assert max(y.min() for _, y in self.paper) - self.dmin < 0.005, \
            "a flat paper base needs the three curves to start together"
        self.white = self._xyz(np.zeros((1, 3)))[0]
        self.log_t = self._solve_timing()
        self.d_grey = self.negative(np.full((1, 3), G0))[1][0]

    # stages 2-4
    def negative(self, lin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        e = lin @ self.m.T
        e_grey = G0 * self.m.sum(axis=1)
        log_e = self.log_h_ref + np.log10(np.maximum(e, 1e-12) / e_grey)
        for k, (x, _) in enumerate(self.neg):
            assert log_e[:, k].max() <= x[-1] + 1e-9, \
                f"layer {k} exposed past the end of its published curve"
        d = np.stack([np.interp(log_e[:, k], *self.neg[k]) for k in range(3)], axis=1)
        return log_e, d

    # stage 7: Status A integral density of a base plus dye amounts
    def _status_a(self, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dens = self.dmin + a @ self.dyes                                   # (n, WL)
        t = 10.0 ** -dens
        num = t @ STATUS_A.T                                               # (n, 3)
        d = -np.log10(num)
        w = (t[:, None, :] * STATUS_A[None]) / num[..., None]              # (n, 3, WL)
        jac = w @ self.dyes.T                                              # d d_k / d a_j
        return d, jac

    def dye_amounts(self, d_print: np.ndarray) -> np.ndarray:
        """Exact solve of Status A densities for dye amounts (Newton)."""
        a = np.zeros_like(d_print)
        for _ in range(30):
            d, jac = self._status_a(a)
            r = d_print - d
            if np.abs(r).max() < 1e-7:
                break
            a = a + np.linalg.solve(jac, r[..., None])[..., 0]
        d, _ = self._status_a(a)
        assert np.abs(d - d_print).max() < 1e-5, "the dye solve did not converge"
        return a

    def _xyz(self, a: np.ndarray) -> np.ndarray:
        refl = 10.0 ** -(self.dmin + a @ self.dyes)
        return (refl * D50) @ CMF.T / (D50 @ CMF[1])

    # stages 5-8 after the negative
    def _from_negative(self, d_neg: np.ndarray, log_t: np.ndarray) -> np.ndarray:
        log_ep = log_t[None] - d_neg
        d_print = np.stack([np.interp(log_ep[:, k], *self.paper[k]) for k in range(3)], axis=1)
        xyz = self._xyz(self.dye_amounts(d_print)) / self.white[1]
        cat = colour.adaptation.matrix_chromatic_adaptation_VonKries(
            self.white / self.white[1], D65_XYZ, transform="Bradford")
        return (xyz @ cat.T) @ XYZ_TO_SRGB.T

    def _solve_timing(self) -> np.ndarray:
        """Printer timings so the grey card prints back to itself, neutral."""
        _, d_grey = self.negative(np.full((1, 3), G0))
        # Start where each paper curve gives the density of an 18 % reflector.
        start = np.array([np.interp(0.745, y, x) for x, y in self.paper]) + d_grey[0]
        log_t = start.copy()
        for _ in range(40):
            out = self._from_negative(d_grey, log_t)[0]
            r = out - G0
            if np.abs(r).max() < 1e-7:
                break
            jac = np.empty((3, 3))
            for j in range(3):
                step = np.zeros(3)
                step[j] = 1e-5
                jac[:, j] = (self._from_negative(d_grey, log_t + step)[0] - out) / 1e-5
            log_t = log_t - np.linalg.solve(jac, r)
        assert np.abs(self._from_negative(d_grey, log_t)[0] - G0).max() < 1e-6, \
            "no printer timing prints the grey card back to itself"
        return log_t

    def print_from(self, d: np.ndarray) -> np.ndarray:
        """Negative densities to linear sRGB, printed."""
        return self._from_negative(d, self.log_t)

    def scan_from(self, d: np.ndarray) -> np.ndarray:
        """Negative densities to linear sRGB, inverted: each layer's density
        back to light by its gamma at Log H Ref (the slope over half a stop
        either side), grey to G0, and the film base to black, as an inversion
        sets it."""
        out = np.empty_like(d)
        for k, (x, y) in enumerate(self.neg):
            half = 0.15
            gamma = (np.interp(self.log_h_ref + half, x, y)
                     - np.interp(self.log_h_ref - half, x, y)) / (2 * half)
            assert gamma > 0.3, f"layer {k}: no straight line at Log H Ref (gamma {gamma:.2f})"
            base = 10.0 ** ((y.min() - self.d_grey[k]) / gamma)
            out[:, k] = G0 * (10.0 ** ((d[:, k] - self.d_grey[k]) / gamma) - base) / (1.0 - base)
        return out

    def render(self, lin: np.ndarray) -> np.ndarray:
        return self.print_from(self.negative(lin)[1])

    def scan(self, lin: np.ndarray) -> np.ndarray:
        return self.scan_from(self.negative(lin)[1])


# ----- checks --------------------------------------------------------------

def _encode(lin: np.ndarray) -> np.ndarray:
    return np.asarray(editing._linear_to_srgb(np.clip(lin, 0.0, 1.0).astype(np.float32)))


def _decode(enc: np.ndarray) -> np.ndarray:
    return np.asarray(editing._srgb_to_linear(enc.astype(np.float32)), dtype=np.float64)


def _lab(enc: np.ndarray) -> np.ndarray:
    xyz = colour.sRGB_to_XYZ(enc)
    return colour.XYZ_to_Lab(xyz, colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["D65"])


def check_speed(stock_id: str) -> str:
    """ISO 5800 clause 9: speed point at D-min + 0.15 on the green and the
    slowest layer, S = sqrt(2) / H_m. Table 2 rounds to the nominal third-stop
    step, so the computed speed must be within 1/6 stop (0.05 log) of the box."""
    name, _, _, _, _ = STOCKS[stock_id]
    neg = _load(name)
    h = []
    for c in neg["sensiometric_curve"]:
        x, y = _curve(c)
        target = y.min() + 0.15
        i = int(np.argmax(y >= target))               # the first crossing, up the toe
        assert i > 0, "the curve starts above its own speed point"
        h.append(x[i - 1] + (target - y[i - 1]) * (x[i] - x[i - 1]) / (y[i] - y[i - 1]))
    slowest = max(h)
    s = np.sqrt(2.0) / 10.0 ** ((h[1] + slowest) / 2.0)
    off = np.log10(s / neg["iso"])
    assert abs(off) <= 0.05, f"{stock_id}: the curves give ISO {s:.0f}, the box says {neg['iso']}"
    return f"ISO {s:.0f} (box {neg['iso']})"


def check_grey_card(stock_id: str, pr: Print) -> str:
    """The anchor against Kodak's field aim for a grey card ("Judging negative
    exposures": a red Status M density band). Log H Ref lands at or above the
    band's top on some sheets (Portra 400 0.886 against 0.77-0.87, Ektar 0.925);
    measured as exposure, it must be within a third of a stop of the band."""
    band = STOCKS[stock_id][4]
    _, d = pr.negative(np.full((1, 3), G0))
    red = d[0, 0]
    if band is None:
        return f"grey card red {red:.3f} (no band on the sheet)"
    x, y = pr.neg[0]
    edge = min(max(red, band[0]), band[1])          # the nearest point of the band
    gap = abs(pr.log_h_ref - np.interp(edge, y, x))  # in log H
    assert gap <= 0.1, f"{stock_id}: grey card red {red:.3f}, {gap / 0.301:.2f} stops off {band}"
    return f"grey card red {red:.3f} (band {band[0]}-{band[1]}, {gap / 0.301:.2f} stop off)"


def check_neutral_axis(render) -> str:
    g = np.linspace(0, 1, 256)
    out = _encode(render(np.repeat(_decode(g)[:, None], 3, axis=1)))
    lab = _lab(out)
    assert np.all(np.diff(lab[:, 0]) >= -1e-6), "greys must stay in order"
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    grey = _encode(render(np.full((1, 3), G0)))
    assert np.abs(grey - _encode(np.full((1, 3), G0))).max() < 1e-4, "the grey card moved"
    return f"greys max C*ab {chroma.max():.2f} at {g[np.argmax(chroma)]:.2f}"


def _apply(table: np.ndarray, x: np.ndarray) -> np.ndarray:
    params = lut._params("check", 100, 3, SIZE, [0.0] * 3, [1.0] * 3, table)
    return lut.apply_lut(x.astype(np.float32).reshape(1, -1, 3), params).reshape(-1, 3)


def check_bake(render, *tables: np.ndarray) -> str:
    """The tables as the app applies them, one after the other, against the
    model itself."""
    rng = np.random.default_rng(5)
    enc = np.concatenate([rng.random((10000, 3)), np.repeat(np.linspace(0, 1, 256)[:, None], 3, axis=1)])
    direct = _encode(render(_decode(enc)))
    applied = enc
    for table in tables:
        applied = _apply(table, applied)
    de = colour.delta_E(_lab(direct), _lab(applied.astype(np.float64)), method="CIE 2000")
    assert de.mean() < 0.5 and np.percentile(de, 99) < 1.5, \
        f"the table misses the model: mean dE00 {de.mean():.2f}, p99 {np.percentile(de, 99):.2f}"
    return f"table vs model dE00 mean {de.mean():.2f} p99 {np.percentile(de, 99):.2f}"


# ----- main ----------------------------------------------------------------

def _expose(pr: Print) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The exposure table, encoded sRGB to the layer densities scaled into
    [lo, hi]: from DENSITY_MARGIN under each layer's D-min to as far over the
    densest the negative makes."""
    nodes = lut.identity_table(3, SIZE).astype(np.float64)
    d = pr.negative(_decode(nodes))[1]
    lo = np.array([y.min() for _, y in pr.neg]) - DENSITY_MARGIN
    hi = d.max(axis=0) + DENSITY_MARGIN
    table = (d - lo) / (hi - lo)
    assert table.min() > 0.0 and table.max() < 1.0
    return table.astype(np.float32), lo, hi


def _develop(develop, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    nodes = lut.identity_table(3, SIZE).astype(np.float64)
    out = _encode(develop(lo + nodes * (hi - lo)))
    assert np.isfinite(out).all() and out.min() >= 0 and out.max() <= 1
    return out.astype(np.float32)


def _grain(stock_id: str, pr: Print, lo: np.ndarray, hi: np.ndarray) -> tuple[list, str]:
    """Each layer's grain at GRAIN_SAMPLES densities evenly over [lo, hi]: its
    stand-in's sigma_D against net density, relative to the stand-in's green
    at net 1.0 (the density rms granularity is quoted at), times the stock's
    PGI scale against Portra 400."""
    sheet, rows = VISION3[GRAIN_STANDIN[stock_id]]
    gx, gy = zip(*rows[1])
    scale = 10.0 ** ((PGI_8X[stock_id] - PGI_REF) / 80.0) / np.interp(1.0, gx, gy)
    u = np.linspace(0.0, 1.0, GRAIN_SAMPLES)
    out = []
    for k in range(3):
        x, y = zip(*rows[k])
        net = lo[k] + u * (hi[k] - lo[k]) - pr.neg[k][1].min()
        # np.interp holds the ends: fog's grain under D-min, log E 5.0's past it.
        out.append([round(float(v), 4) for v in np.interp(net, x, y) * scale])
    return out, (f"Grain: the per-layer curve of {sheet} as a stand-in, scaled by the "
                 f"Print Grain Index ({PGI_8X[stock_id]} at 8.8X).")


def bake(stock_id: str, place: int) -> tuple[dict, list[dict]]:
    _, label, source, _, _ = STOCKS[stock_id]
    common = [check_speed(stock_id)]
    pr = Print(stock_id)
    common.append(check_grey_card(stock_id, pr))
    print(f"{stock_id}: " + "; ".join(common))
    expose, lo, hi = _expose(pr)
    grain, grain_source = _grain(stock_id, pr, lo, hi)
    negative = {"id": stock_id, "size": SIZE, "expose": lut.pack_table(expose),
                "range": [[round(float(a), 5), round(float(b), 5)] for a, b in zip(lo, hi)],
                "grain": grain, "grain_source": grain_source}
    out = []
    for n, (suffix, render, develop, name, how) in enumerate((
            ("", pr.scan, pr.scan_from, label, "inverted as a scan"),
            ("-print", pr.render, pr.print_from, f"{label} print", f"printed on {PAPER_SOURCE}"))):
        table = _develop(develop, lo, hi)
        # The app renders a stock without grain from the two composed into one.
        params = [lut._params("check", 100, 3, SIZE, [0.0] * 3, [1.0] * 3, x) for x in (expose, table)]
        one = lut.unpack_table(film.compose_tables(*params), SIZE ** 3)
        report = [check_neutral_axis(render), check_bake(render, expose, table),
                  "composed " + check_bake(render, one)]
        print(f"  {stock_id + suffix}: " + "; ".join(report))
        out.append({
            "id": stock_id + suffix,
            "name": name,
            "order": 2 * place + n,         # the app lists them as STOCKS does
            "source": f"From the published curves of {source}, {how}. {grain_source}",
            "size": SIZE,
            "negative": stock_id,
            "develop": lut.pack_table(table),
        })
    return negative, out


def main() -> None:
    (OUT / "negative").mkdir(parents=True, exist_ok=True)
    for old in [*OUT.glob("*.json"), *(OUT / "negative").glob("*.json")]:
        old.unlink()
    for place, stock_id in enumerate(STOCKS):
        negative, entries = bake(stock_id, place)
        (OUT / "negative" / f"{stock_id}.json").write_text(json.dumps(negative) + "\n")
        for entry in entries:
            (OUT / f"{entry['id']}.json").write_text(json.dumps(entry) + "\n")


if __name__ == "__main__":
    main()
