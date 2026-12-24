"use strict";

// ---------- layouts ----------
// How many photos the grid shows at once, and the ways to lay each out. Which
// one is used depends on the photos and the window: see gridShape.
const LAYOUTS = {
  1: [{ cols: 1, rows: 1 }],
  2: [{ cols: 2, rows: 1 }, { cols: 1, rows: 2 }],
  4: [{ cols: 2, rows: 2 }, { cols: 4, rows: 1 }, { cols: 1, rows: 4 }],
  8: [{ cols: 4, rows: 2 }, { cols: 3, rows: 3 }, { cols: 2, rows: 4 }],
};

// ---------- state ----------
const state = {
  photos: [],
  byScene: new Map(),
  sceneOrder: [],
  selectedScene: null,
  filter: "all",
  // Photos whose original is gone from disk, by rel_path (checkChanges).
  missing: new Set(),
  // The photo whose edit was saved last in the editor, this session (rel_path).
  lastSaved: null,
  // Within a scene: "time" is shooting order; "people" puts photos of
  // higher-priority people first, which pulls a burst apart wherever its
  // frames see different people.
  sort: "time",
  personFilter: new Set(),  // person ids required (any-match)
  scenePhotos: [],          // the open scene, in the order the grid shows it
  sceneShapes: [],          // and the shapes its photos have (shapesOf)
  filteredPhotos: [],       // what the filters leave of it
  pageSize: 4,
  cursorIdx: 0,             // index into filteredPhotos (focused tile)
  // zoom: 0 is fit, otherwise the scale against the photo's own pixels (1 is
  // 100%). center: the point of the photo at the middle of the window, as a
  // fraction of it, kept from photo to photo so a burst is checked in one place.
  modal: { open: false, idx: 0, zoom: 0, center: { x: 0.5, y: 0.5 }, compare: false },
  people: [],
  peopleById: new Map(),
  subjects: { classes: [], counts: {}, vehicles: [], presets: {}, available: [] },
  subjectClassFilter: new Set(),  // COCO class names required (any-match)
  subjectGroupFilter: new Set(),  // vehicle group ids required (any-match)
  showBoxes: false,
  showPeak: false,                // focus-peaking overlay on tiles + viewer
  peakLevel: "normal",            // how strict the sharpness test is
  brackets: [],
  hdrLook: {},
  presets: [],
  selection: new Set(),   // rel_paths selected for batch actions
  minRating: 0,           // show photos with at least this many stars
  labelFilter: "",        // show photos with this colour label ("" = any)
};

// Mirror of hdr.DEFAULT_LOOK: the realtor-style starting point.
const LOOK_DEFAULT = { shadows: 0.22, brightness: 1.05, clarity: 1.6, saturation: 1.15, sharpen: 0.45 };

// Editor: the pro adjustment set, grouped. Drives slider render/reset/sync and
// must mirror editing.DEFAULT_EDIT on the server (all sliders neutral at 0).
const EDIT_SCHEMA = {
  light: { title: tr("Light"), fields: [
    { k: "exposure",   label: tr("Exposure"),    min: -4,   max: 4,   step: 0.05, fine: 0.01, fmt: 2,
      hardMin: -5, hardMax: 5 },
    { k: "contrast",   label: tr("Contrast"),    min: -100, max: 100, step: 1,    fmt: 0 },
    { k: "highlights", label: tr("Highlights"),  min: -100, max: 100, step: 1,    fmt: 0 },
    { k: "shadows",    label: tr("Shadows"),     min: -100, max: 100, step: 1,    fmt: 0 },
    { k: "whites",     label: tr("Whites"),      min: -100, max: 100, step: 1,    fmt: 0 },
    { k: "blacks",     label: tr("Blacks"),      min: -100, max: 100, step: 1,    fmt: 0 },
    { k: "black_point", label: tr("Black point"), min: 0,   max: 100, step: 1,    fmt: 0,
      hint: tr("Levels: this many of the darkest of 255 levels go to pure black, and the rest stretch down to fill the range. Unlike Blacks it clips.") },
    { k: "white_point", label: tr("White point"), min: 0,   max: 100, step: 1,    fmt: 0,
      hint: tr("Levels: this many of the brightest of 255 levels go to pure white, and the rest stretch up to fill the range. Unlike Whites it clips.") },
    { k: "gamma",      label: tr("Gamma"),       min: -100, max: 100, step: 1,    fmt: 0,
      hint: tr("Brightens (+) or darkens (\u2212) the midtones while black and white stay put. +100 is a gamma of 2.0, \u2212100 of 0.5.") },
  ]},
  color: { title: tr("Colour"), fields: [
    { k: "temp",       label: tr("Temperature"), min: -100, max: 100, step: 1, fmt: 0 },
    { k: "tint",       label: tr("Tint"),        min: -100, max: 100, step: 1, fmt: 0 },
    { k: "vibrance",   label: tr("Vibrance"),    min: -100, max: 100, step: 1, fmt: 0 },
    { k: "saturation", label: tr("Saturation"),  min: -100, max: 100, step: 1, fmt: 0 },
    { k: "clean",      label: tr("Clean"),       min: 0,    max: 100, step: 1, fmt: 0,
      hint: tr("Takes each colour's opposite out of it: the yellow from a muddy sky, the red from dull water, the magenta from olive leaves. The colour itself stays where it is, so nothing clips; it darkens a little, most in a blue sky. Greys are left alone.") },
  ]},
  detail: { title: tr("Detail & effects"), fields: [
    { k: "texture",    label: tr("Texture"),     min: -100, max: 100, step: 1, fmt: 0,
      hint: tr("The finest detail only. Negative smooths skin without flattening the face; positive finds fabric and bark.") },
    { k: "clarity",    label: tr("Clarity"),     min: -100, max: 100, step: 1, fmt: 0 },
    { k: "dehaze",     label: tr("Dehaze"),      min: -100, max: 100, step: 1, fmt: 0,
      hint: tr("Cuts through atmosphere, or puts it back when negative.") },
    // Which frame the edit starts from rather than a stage of it (denoise.py),
    // so it is the whole photo's; and only a RAW has the sensor's own noise.
    { k: "ai_denoise", label: tr("AI denoise"),  min: 0,    max: 100, step: 1, fmt: 0, photoOnly: true, rawOnly: true,
      hint: tr("Takes the noise out of the RAW itself, before anything else, and keeps the detail under it. 100 leaves none; around 80 keeps a little grain, so skin still looks like skin. Judge it at 1:1.") },
    { k: "denoise",    label: tr("Denoise"),     min: 0,    max: 100, step: 1, fmt: 0,
      hint: tr("Smooths the noise in the finished picture, for a JPEG or for one layer; on a RAW, AI denoise keeps far more. Judge it at 1:1.") },
    { k: "sharpen",    label: tr("Sharpen"),     min: 0,    max: 100, step: 1, fmt: 0,
      hint: tr("Amount. The other three do nothing until this is above zero.") },
    { k: "sharpen_radius",  label: tr("\u00b7 radius"),  min: 0, max: 100, step: 1, fmt: 0,
      hint: tr("The size of the edge being sharpened, 0.5 to 3 pixels. Neutral in the middle.") },
    { k: "sharpen_detail",  label: tr("\u00b7 detail"),  min: 0, max: 100, step: 1, fmt: 0,
      hint: tr("How much of the finest structure comes up with it. High also brings up noise.") },
    { k: "sharpen_masking", label: tr("\u00b7 masking"), min: 0, max: 100, step: 1, fmt: 0,
      hint: tr("Hold sharpening off flat areas such as skies and skin, whose noise is then not sharpened.") },
    { k: "vignette",   label: tr("Vignette"),    min: -100, max: 100, step: 1, fmt: 0,
      hint: tr("A look: \u2212 darkens the corners of the crop. To take out a vignette the photo already has, use Remove vignetting in Geometry, under Lens & perspective.") },
  ]},
  creative: { title: tr("Creative"), fields: [
    { k: "blur",         label: tr("Defocus"),   min: 0,    max: 100, step: 1, fmt: 0,
      hint: tr("Disc-shaped lens blur. Put it on an inverted radial mask for fake shallow depth of field.") },
    { k: "motion",       label: tr("Motion"),    min: 0,    max: 100, step: 1, fmt: 0,
      hint: tr("Directional smear. Mask the car out of it to fake a panned shot.") },
    { k: "motion_angle", label: tr("· angle"),   min: -180, max: 180, step: 1, fmt: 0,
      hint: tr("Direction of the motion blur, in degrees. 0 is horizontal.") },
    { k: "glow",         label: tr("Glow"),      min: 0,    max: 100, step: 1, fmt: 0,
      hint: tr("Bloom off the highlights: headlights, neon, low sun.") },
    { k: "burn",         label: tr("Burn"),      min: 0,    max: 100, step: 1, fmt: 0,
      hint: tr("A light leak, as on film that saw light. Paint it with a brush layer: red where it is faint, orange, then yellow white where it is strongest, with a haze past the stroke. On the whole photo it comes in from the two short edges, as film leaks between frames.") },
    { k: "burn_color",   label: tr("\u00b7 colour"), min: -100, max: 100, step: 1, fmt: 0,
      hint: tr("\u2212 keeps the leak red even at its core, + turns it yellow sooner.") },
    // The whole photo's leak, drawn by these; on a layer the brush says where.
    { k: "burn_x",       label: tr("\u00b7 across"), min: 0,  max: 100, step: 1, fmt: 0, photoOnly: true,
      hint: tr("Where the leak is, left to right. At 0 or 100 its centre is past the edge, so it comes in from there.") },
    { k: "burn_y",       label: tr("\u00b7 down"),   min: 0,  max: 100, step: 1, fmt: 0, photoOnly: true,
      hint: tr("Where the leak is, top to bottom. At 0 or 100 its centre is past the edge, so it comes in from there.") },
    { k: "burn_size",    label: tr("\u00b7 size"),   min: 0,  max: 100, step: 1, fmt: 0, photoOnly: true,
      hint: tr("How wide the leak is.") },
    { k: "burn_length",  label: tr("\u00b7 length"), min: 0,  max: 100, step: 1, fmt: 0, photoOnly: true,
      hint: tr("0 a round island, 100 a streak across the whole frame.") },
    { k: "burn_angle",   label: tr("\u00b7 angle"),  min: -90, max: 90, step: 1, fmt: 0, photoOnly: true,
      hint: tr("Which way a long leak runs: 0 top to bottom, \u00b190 side to side.") },
    { k: "burn_soft",    label: tr("\u00b7 softness"), min: 0, max: 100, step: 1, fmt: 0, photoOnly: true,
      hint: tr("A crisp edge at 0, a wide glow at 100.") },
    { k: "burn_ragged",  label: tr("\u00b7 ragged"), min: 0,  max: 100, step: 1, fmt: 0, photoOnly: true,
      hint: tr("A smooth outline at 0, torn and patchy at 100.") },
    { k: "burn_shape",   label: tr("\u00b7 variation"), min: 0, max: 100, step: 1, fmt: 0, photoOnly: true,
      hint: tr("Which tears a ragged leak has: every value is a different one, and every photo has its own.") },
    { k: "pixelate",     label: tr("Mosaic"),    min: 0,    max: 100, step: 1, fmt: 0,
      hint: tr("Censor blocks. Mask it over a number plate or a face.") },
  ]},
};
const EDIT_FIELDS = Object.values(EDIT_SCHEMA).flatMap((g) => g.fields);
const LEAK_SHAPE = /^burn_(?!color)/;   // the sliders that draw the whole photo's leak
// Mirrors editing.PROCESS_VERSION. An edit without `pv` was made with process 1
// and keeps rendering that way; a new edit is made at this version.
const PROCESS_VERSION = 4;
// Mirrors server.EDIT_SLOTS. Per-photo scratchpad: stash the working edit,
// try something else, bring the first one back.
const EDIT_SLOTS = 6;
const CURVE_IDENTITY = [[0, 0], [1, 1]];
// Mirrors editing.CURVE_KEYS. The master runs first (it says how bright a tone
// is) and the three channel curves then say what colour it takes there.
const CURVE_CHANNELS = [
  { k: "curve",   label: "RGB", tint: "#f2f2f2" },
  { k: "curve_r", label: "R",   tint: "#e35d5d" },
  { k: "curve_g", label: "G",   tint: "#5fbf6a" },
  { k: "curve_b", label: "B",   tint: "#5b8ee6" },
];

// Mirrors watermark.DEFAULT_WATERMARK on the server.
const WM_STYLES = { minimal: tr("minimal"), bar: tr("bar"), plate: tr("plate"), corner: tr("corner"),
                    filmstrip: tr("filmstrip") };
const WM_POSITIONS = {
  "top-left": tr("top-left"), "top-center": tr("top-center"), "top-right": tr("top-right"),
  "bottom-left": tr("bottom-left"), "bottom-center": tr("bottom-center"), "bottom-right": tr("bottom-right"),
};
const WM_TOKENS = ["name", "camera", "lens", "focal", "aperture", "shutter",
                   "iso", "date", "time", "file"];
const WM_DEFAULT = {
  enabled: false, style: "minimal", position: "bottom-right",
  name: "", camera: "",
  line1: "{name}", line2: "{camera} · {lens}",
  line3: "{focal} · {aperture} · {shutter} · {iso}",
  size: 100, opacity: 90, color: "#ffffff", margin: 100,
};
function cloneWatermark(w) { return w ? { ...WM_DEFAULT, ...w } : null; }
function watermarkIsNeutral(w) {
  if (!w || !w.enabled || w.opacity <= 0) return true;
  return !["line1", "line2", "line3"].some((k) => (w[k] || "").trim());
}
// Canonical form for dirty-tracking: the server stores null for anything that
// would not print, so an off watermark must compare equal to no watermark.
function canonWatermark(w) {
  if (watermarkIsNeutral(w)) return "null";
  const full = { ...WM_DEFAULT, ...w };
  return JSON.stringify(Object.keys(WM_DEFAULT).sort().map((k) => full[k]));
}

const EDIT_NEUTRAL = (() => {
  // tilt and crop sit outside EDIT_SCHEMA on purpose: they are frame geometry,
  // not a slider a mask could ever carry, and they are applied before anything
  // tonal. Mirrors editing.DEFAULT_EDIT.
  const e = { masks: [], watermark: null,
              film: null, hsl: null, points: null, grading: null, lut: null,
              healing: null, redeye: null, lens: null, transform: null, portrait: null,
              tilt: 0, crop: null };
  for (const c of CURVE_CHANNELS) e[c.k] = CURVE_IDENTITY.map((p) => p.slice());
  // Not every slider is neutral at zero: sharpen_radius sits in the middle,
  // mirroring editing.DEFAULT_EDIT. Anything else here would make a freshly
  // opened photo look dirty.
  const NEUTRAL_OVERRIDES = { sharpen_radius: 50, sharpen_detail: 25, burn_x: 85, burn_y: 50,
    burn_size: 40, burn_length: 70, burn_soft: 50, burn_ragged: 40 };
  for (const f of EDIT_FIELDS) e[f.k] = NEUTRAL_OVERRIDES[f.k] ?? 0;
  return e;
})();
// What a layer carries: every slider (mirrors editing.LOCAL_KEYS), and the
// curves, mixer, wheels, look and film (editing.LOCAL_STRUCT_KEYS). The
// geometry, repairs, portrait and watermark stay with the photo.
// A photo-only slider is about the whole frame (Burn's shape), so a layer has none.
const MASK_LOCAL_KEYS = new Set(EDIT_FIELDS.filter((f) => !f.photoOnly).map((f) => f.k));
const MASK_MAX = 16;

function fieldByKey(k) { return EDIT_FIELDS.find((f) => f.k === k); }
// A slider value as the server keeps it: tenths (sliders.py).
const r1 = (v) => Math.round((Number(v) || 0) * 10) / 10;
function mergeNeutralEdit(edit) {
  const e = { ...EDIT_NEUTRAL };
  for (const c of CURVE_CHANNELS) {
    const src = edit && edit[c.k];
    e[c.k] = (Array.isArray(src) && src.length)
      ? src.map((p) => p.slice()) : CURVE_IDENTITY.map((p) => p.slice());
  }
  e.masks = (edit && Array.isArray(edit.masks)) ? edit.masks.map(cloneMask) : [];
  e.watermark = (edit && edit.watermark) ? cloneWatermark(edit.watermark) : null;
  e.tilt = (edit && Number(edit.tilt)) || 0;
  e.crop = (edit && edit.crop) ? { ...edit.crop } : null;
  e.film = (edit && edit.film) ? { ...edit.film } : null;
  e.hsl = cloneHsl(edit && edit.hsl);
  e.points = clonePoints(edit && edit.points);
  e.grading = cloneGrading(edit && edit.grading);
  e.lut = (edit && edit.lut) ? { ...edit.lut } : null;
  // The repairs were not copied here at all, so opening a photo that had one
  // and pressing Save wrote the edit back without it.
  e.healing = (edit && edit.healing && (edit.healing.ops || []).length)
    ? { ops: edit.healing.ops.map((o) => JSON.parse(JSON.stringify(o))) } : null;
  e.redeye = (edit && edit.redeye && (edit.redeye.corrections || []).length)
    ? { enabled: true, corrections: edit.redeye.corrections.map((c) => ({ ...c })) } : null;
  e.lens = (edit && edit.lens) ? { ...edit.lens } : null;
  e.portrait = (edit && portraitSet(edit.portrait)) ? clonePortrait(edit.portrait) : null;
  e.transform = (edit && edit.transform) ? { ...edit.transform } : null;
  if (edit) for (const f of EDIT_FIELDS) if (edit[f.k] != null) e[f.k] = edit[f.k];
  // No edit yet: it will be made at the current process. An old edit keeps the
  // maths it was made with (no `pv` is process 1).
  e.pv = edit ? edit.pv : PROCESS_VERSION;
  return e;
}
function editsEqual(a, b) {
  for (const f of EDIT_FIELDS) if (Math.abs((a[f.k] || 0) - (b[f.k] || 0)) > 1e-4) return false;
  for (const c of CURVE_CHANNELS) {
    const ca = a[c.k] || CURVE_IDENTITY, cb = b[c.k] || CURVE_IDENTITY;
    if (ca.length !== cb.length) return false;
    for (let i = 0; i < ca.length; i++)
      if (Math.abs(ca[i][0] - cb[i][0]) > 1e-4 || Math.abs(ca[i][1] - cb[i][1]) > 1e-4) return false;
  }
  if (canonWatermark(a.watermark) !== canonWatermark(b.watermark)) return false;
  if (Math.abs((a.tilt || 0) - (b.tilt || 0)) > 1e-4) return false;
  if (canonCrop(a.crop) !== canonCrop(b.crop)) return false;
  if (canonFilm(a.film) !== canonFilm(b.film)) return false;
  if (canonHsl(a.hsl) !== canonHsl(b.hsl)) return false;
  if (canonPoints(a.points) !== canonPoints(b.points)) return false;
  if (canonGrading(a.grading) !== canonGrading(b.grading)) return false;
  if (canonLut(a.lut) !== canonLut(b.lut)) return false;
  if (JSON.stringify(a.healing || null) !== JSON.stringify(b.healing || null)) return false;
  if (JSON.stringify(a.redeye || null) !== JSON.stringify(b.redeye || null)) return false;
  if (canonOptic(a.lens, LENS_DEFAULT) !== canonOptic(b.lens, LENS_DEFAULT)) return false;
  if (lensSwitch(a) !== lensSwitch(b)) return false;
  if (canonPortrait(a.portrait) !== canonPortrait(b.portrait)) return false;
  if (canonOptic(a.transform, TRANSFORM_DEFAULT) !== canonOptic(b.transform, TRANSFORM_DEFAULT)) return false;
  return canonMasks(a.masks) === canonMasks(b.masks);
}
// Mirrors lens.normalize and transform.normalize: at its defaults a panel is no
// correction, whatever object is holding the numbers.
function canonOptic(o, defaults) {
  if (!o || opticIsNeutral(o, defaults)) return "";
  return JSON.stringify(Object.keys(defaults).sort().map((k) => o[k] ?? defaults[k]));
}
// Mirrors editing.normalize_lut_ref: a look at zero amount is no look.
function canonLut(l) {
  return l && l.key && l.amount > 0 ? `${l.key}:${l.amount}` : "";
}
function canonFilm(f) {
  if (!f || !f.enabled) return "";
  return JSON.stringify(Object.keys(FILM_DEFAULT).sort()
    .filter((k) => k !== "stock").map((k) => f[k]));
}
// Mirrors editing.normalize_hsl: values at neutral are dropped, an empty band
// is dropped, and an empty mixer is null, so a band the user opened and left
// alone never counts as an edit.
function canonHsl(h) {
  if (!h) return "";
  const out = [];
  for (const b of HSL_BANDS) {
    const src = h[b.k];
    if (!src) continue;
    const vals = HSL_FIELDS.filter((f) => r1(src[f.k]) !== 0)
      .map((f) => [f.k, r1(src[f.k])]);
    if (vals.length) out.push([b.k, vals]);
  }
  return out.length ? JSON.stringify(out) : "";
}
function cloneHsl(h) {
  if (!h) return null;
  const out = {};
  for (const key of Object.keys(h)) if (h[key]) out[key] = { ...h[key] };
  return Object.keys(out).length ? out : null;
}
// Mirrors editing.normalize_points: a picked colour nothing is done to is not
// kept, so one picked and left alone never counts as an edit.
function canonPoints(list) {
  const out = (list || []).map((p) => {
    const vals = HSL_FIELDS.filter((f) => r1(p[f.k]) !== 0).map((f) => [f.k, r1(p[f.k])]);
    return vals.length ? [(p.color || []).map(Math.round), r1(p.range ?? POINT_RANGE_NEW),
                          p.enabled !== false, vals] : null;
  }).filter(Boolean);
  return out.length ? JSON.stringify(out) : "";
}
function clonePoints(list) {
  return (list && list.length) ? list.map((p) => ({ ...p, color: (p.color || []).slice() })) : null;
}
// Mirrors grading.normalize: a zone with sat 0 and lum 0 contributes nothing
// whatever its hue, so hue alone must not read as an edit.
function canonGrading(g) {
  if (!g) return "";
  const out = [];
  for (const z of GRADE_ZONES) {
    const src = g[z.k];
    if (!src) continue;
    const sat = r1(src.sat), lum = r1(src.lum);
    if (!sat && !lum) continue;
    out.push([z.k, Math.round(src.hue || 0), sat, lum]);
  }
  const blending = r1(g.blending == null ? 50 : g.blending);
  const balance = r1(g.balance);
  if (!out.length) return "";
  return JSON.stringify([out, blending, balance]);
}
function cloneGrading(g) {
  if (!g) return null;
  const out = {};
  for (const k of Object.keys(g)) {
    out[k] = (g[k] && typeof g[k] === "object") ? { ...g[k] } : g[k];
  }
  return out;
}
function canonCrop(c) {
  return c ? JSON.stringify([rnd4(c.x), rnd4(c.y), rnd4(c.w), rnd4(c.h)]) : "";
}
function isNeutralEdit(edit) { return editsEqual(mergeNeutralEdit(edit), EDIT_NEUTRAL); }

// ---------- local-adjustment masks (model) ----------
// Mirrors editing._default_mask / normalize_mask on the server. Geometry is in
// normalized image coordinates (x = fraction of the width, y of the height), so
// the same numbers describe the shape on the preview and on the export.
const MASK_KINDS = {
  radial: { icon: "radial", label: tr("Radial") },
  linear: { icon: "gradient", label: tr("Gradient") },
  brush:  { icon: "brush", label: tr("Brush") },
  auto:   { icon: "wand", label: tr("Auto") },
  range:  { icon: "palette", label: tr("Range") },
  object: { icon: "object", label: tr("Object") },
  depth:  { icon: "depth", label: tr("Depth") },
};
// The kinds a model finds on the photo, and the model each needs.
const FOUND_MODEL = { object: "click", depth: "depth" };

// Mirrors rangemask.LUMA_DEFAULT. A refinement any mask may carry, which is what
// makes "the subject, but only its highlights" one mask instead of two.
const LUMA_RANGE_FIELDS = [
  { k: "lo", label: tr("From"), min: 0, max: 100,
    hint: tr("The darkest tone selected, in perceptual lightness.") },
  { k: "hi", label: tr("To"), min: 0, max: 100,
    hint: tr("The brightest tone selected.") },
  { k: "feather_lo", label: tr("\u00b7 soften low"), min: 0, max: 100,
    hint: tr("How gradually the selection fades in below From.") },
  { k: "feather_hi", label: tr("\u00b7 soften high"), min: 0, max: 100,
    hint: tr("How gradually it fades out above To.") },
];
// A new range mask must select something, or the server normalizes it away the
// moment it is saved. The darker half is a starting point you can see.
const LUMA_RANGE_NEW = { lo: 0, hi: 50, feather_lo: 10, feather_hi: 10 };
// Mirrors the range of a depth shape: 0 is the nearest thing in the photo, 100 the furthest.
const DEPTH_FIELDS = [
  { k: "near", label: tr("From"), min: 0, max: 100, hint: tr("The nearest distance selected: 0 is the nearest thing in the photo") },
  { k: "far", label: tr("To"), min: 0, max: 100, hint: tr("The furthest distance selected: 100 is the furthest thing in the photo") },
];
const DEPTH_ROUND = 8;    // how far to either side of a thing clicked on its range goes
const CLICKS_MAX = 64;    // mirrors editing.CLICKS_MAX

function lumaRangeIsAll(r) {
  return !r || (r1(r.lo) <= 0 && r1(r.hi) >= 100);
}

// Mirrors segment.CLASS_GROUPS. An automatic mask has no shape to drag: what it
// selects is a segmentation of the photo, so the only control is which group.
const AUTO_GROUPS = [
  { k: "subject",    label: tr("Subject") },
  { k: "background", label: tr("Background") },
  { k: "skin",       label: tr("Skin") },
  { k: "face",       label: tr("Face") },
  { k: "hair",       label: tr("Hair") },
  { k: "clothes",    label: tr("Clothes") },
];
function autoGroupLabel(k) {
  const g = AUTO_GROUPS.find((x) => x.k === k);
  return g ? g.label : k;
}

function neutralAdj() {
  const a = {};
  // Mirrors editing._neutral_adj: read the neutral off EDIT_NEUTRAL rather than
  // assuming zero, so a slider whose neutral is its midpoint does not make every
  // new mask look active.
  for (const k of MASK_LOCAL_KEYS) a[k] = EDIT_NEUTRAL[k] ?? 0;
  for (const c of CURVE_CHANNELS) a[c.k] = CURVE_IDENTITY.map((p) => p.slice());
  a.hsl = null;
  a.points = null;
  a.grading = null;
  a.lut = null;
  a.film = null;
  return a;
}

// A layer's adjustments, copied deep enough that editing the copy leaves the
// original alone (the curves and the mixer are nested).
function cloneAdj(adj) {
  const a = { ...neutralAdj(), ...(adj || {}) };
  for (const c of CURVE_CHANNELS) {
    a[c.k] = (Array.isArray(a[c.k]) && a[c.k].length)
      ? a[c.k].map((p) => p.slice()) : CURVE_IDENTITY.map((p) => p.slice());
  }
  a.hsl = cloneHsl(a.hsl);
  a.points = clonePoints(a.points);
  a.grading = cloneGrading(a.grading);
  a.lut = a.lut ? { ...a.lut } : null;
  a.film = a.film ? { ...a.film } : null;
  return a;
}

const canonCurve = (pts) => JSON.stringify((pts || CURVE_IDENTITY).map(([x, y]) => [rnd4(x), rnd4(y)]));
function curveIsIdentity(pts) {
  return !pts || pts.every(([x, y]) => Math.abs(y - x) < 1e-4);
}

// A layer's curves, mixer, wheels, look and film, compared as the photo's are.
function canonAdjStruct(adj) {
  return [...CURVE_CHANNELS.map((c) => (curveIsIdentity(adj[c.k]) ? "" : canonCurve(adj[c.k]))),
          canonHsl(adj.hsl), canonPoints(adj.points), canonGrading(adj.grading),
          canonLut(adj.lut), canonFilm(adj.film)];
}

// Mirrors editing.PART_OPS / PART_TYPES / PART_MAX. A mask stacks more shapes
// onto its own, each meeting what is above it by its op, so "the subject minus
// a brushed-out hand" is one mask with one set of sliders.
const PART_OPS = [
  { k: "add", label: tr("Add"), hint: tr("Also select this shape") },
  { k: "subtract", label: tr("Subtract"), hint: tr("Take this shape out") },
  { k: "intersect", label: tr("Intersect"), hint: tr("Keep only where this shape overlaps") },
];
const PART_MAX = 8;

// Mirrors editing._default_shape: a shape's feather and geometry, the same for
// a mask's own shape and for a part stacked on it.
function shapeDefaults(kind, aspect, group) {
  if (kind === "radial") return { feather: 50, cx: 0.5, cy: 0.5, rx: 0.25, ry: 0.25 * (aspect || 1), angle: 0 };
  if (kind === "linear") return { feather: 100, x1: 0.5, y1: 0.15, x2: 0.5, y2: 0.55 };
  if (kind === "auto") return { feather: 0, group: group || "subject" };
  if (kind === "range") return { feather: 0, range_luma: { ...LUMA_RANGE_NEW }, range_color: null };
  if (kind === "object") return { feather: 0, clicks: [], box: null };
  if (kind === "depth") return { feather: 20, near: 0, far: 50 };
  return { feather: 50, strokes: [] };
}

// A layer is made empty, and its shapes are added to it: what it is is what is
// in it. With no shape it selects nothing, so the server would drop it; it
// lives here until one is added (see persistableMasks).
function newLayer() {
  return {
    type: null, name: "", enabled: true, invert: false,
    feather: 50, amount: 100, adj: neutralAdj(),
    range_luma: null, range_color: null, parts: [],
  };
}

function newPart(kind, op, aspect, group) {
  return { op, type: kind, invert: false, ...shapeDefaults(kind, aspect, group) };
}

function cloneRange(s, c) {
  c.range_luma = s.range_luma ? { ...s.range_luma } : null;
  c.range_color = s.range_color
    ? { ...s.range_color, samples: (s.range_color.samples || []).map((v) => v.slice()) }
    : null;
}

// A shape's own fields, deep enough that dragging a copy leaves the original.
function cloneShape(s) {
  const c = { ...s };
  if (s.strokes) c.strokes = s.strokes.map((st) => ({ ...st, points: st.points.map((p) => p.slice()) }));
  if (s.clicks) c.clicks = s.clicks.map((p) => p.slice());
  if (s.box) c.box = s.box.slice();
  if ("range_luma" in s || "range_color" in s) cloneRange(s, c);
  return c;
}

function cloneMask(m) {
  const c = { ...cloneShape(m), adj: cloneAdj(m.adj) };
  cloneRange(m, c);
  c.parts = (m.parts || []).map(cloneShape);
  // An edit from before shapes could stack narrows a layer to some tones with
  // a range on the layer itself. That is the same selection as a Range shape
  // intersecting at the end of its stack (editing.py renders the two alike),
  // and the editor has only the one way to show and change it.
  if (c.type !== "range" && (c.range_luma || c.range_color)) {
    c.parts.push({ op: "intersect", type: "range", invert: false, feather: 0,
                   range_luma: c.range_luma, range_color: c.range_color });
    c.range_luma = null;
    c.range_color = null;
  }
  return c;
}

// A mask's own shape followed by its parts, in stacking order.
function maskShapes(m) { return [m, ...(m.parts || [])]; }

// A shape the server would drop on normalize: a brush with nothing painted yet, an
// object nobody has pointed at. What is still to be done to it, or "" when it selects something.
function shapeWants(s) {
  if (s.type === "brush" && !(s.strokes && s.strokes.length)) return tr("nothing painted");
  if (s.type === "object" && !s.box && !(s.clicks || []).some((c) => c[2])) return tr("nothing clicked");
  return "";
}

function opInfo(k) { return PART_OPS.find((o) => o.k === k) || PART_OPS[0]; }

const rnd4 = (v) => Math.round((Number(v) || 0) * 1e4) / 1e4;

// A stable string form used only to answer "is this dirty?"; the server may
// round values on the way back, so compare at the precision both sides keep.
function canonMasks(masks) {
  const list = persistableMasks(masks);
  if (!list.length) return "[]";
  return JSON.stringify(list.map((m) => {
    const o = { t: m.type, e: !!m.enabled, i: !!m.invert, f: r1(m.feather),
                a: r1(m.amount), n: m.name || "",
                adj: [...MASK_LOCAL_KEYS].sort().map((k) => rnd4(m.adj && m.adj[k])),
                st: canonAdjStruct(m.adj || {}) };
    // Without this, narrowing a mask's tonal range would not register as a
    // change and Save would stay disabled.
    o.rl = m.range_luma
      ? LUMA_RANGE_FIELDS.map((f) => r1(m.range_luma[f.k])) : null;
    o.rc = m.range_color
      ? [(m.range_color.samples || []).map((v) => v.map(Math.round)),
         r1(m.range_color.range), r1(m.range_color.feather)]
      : null;
    o.g = canonShape(m);
    // Its own feather and invert are already in `f` and `i` above.
    o.p = (m.parts || []).map((p) => [p.op, p.type, !!p.invert, r1(p.feather), canonShape(p)]);
    return o;
  }));
}

function canonRange(s) {
  return [s.range_luma ? LUMA_RANGE_FIELDS.map((f) => r1(s.range_luma[f.k])) : null,
          s.range_color ? [(s.range_color.samples || []).map((v) => v.map(Math.round)),
                           r1(s.range_color.range), r1(s.range_color.feather)] : null];
}

function canonShape(s) {
  if (s.type === "radial") return [s.cx, s.cy, s.rx, s.ry, s.angle].map(rnd4);
  if (s.type === "linear") return [s.x1, s.y1, s.x2, s.y2].map(rnd4);
  // The group is the whole of an automatic shape's geometry. Leave it out and
  // switching Subject to Hair would not register as a change.
  if (s.type === "auto") return s.group;
  if (s.type === "range") return canonRange(s);
  if (s.type === "object") return [(s.clicks || []).map((c) => [rnd4(c[0]), rnd4(c[1]), c[2] ? 1 : 0]), s.box ? s.box.map(rnd4) : null];
  if (s.type === "depth") return [r1(s.near), r1(s.far)];
  return (s.strokes || []).map((st) => [rnd4(st.radius), !!st.erase,
                                        st.points.map((p) => [rnd4(p[0]), rnd4(p[1])])]);
}

function maskAdjNeutral(m) {
  // Against EDIT_NEUTRAL, not against zero: mirrors editing._adj_is_neutral,
  // and the reason is the same: sharpen_radius is neutral at its midpoint.
  return [...MASK_LOCAL_KEYS].every(
    (k) => Math.abs((Number(m.adj[k]) || 0) - (EDIT_NEUTRAL[k] ?? 0)) < 1e-4)
    && canonAdjStruct(m.adj).every((v) => !v);
}

// A layer is named for its place, not for its first shape: with shapes stacked
// in it, "Radial 1" would describe only one of them. Its Shapes list says what
// is in it.
function maskLabel(m, idx) {
  return m.name || tr`Layer ${idx + 1}`;
}

// ---------- icons ----------
// One stroked set, drawn in currentColor at a fixed weight, so an icon takes the
// colour and size of the text beside it and looks the same on every platform.
// This replaces the emoji and the assorted arrows and geometric glyphs that used
// to stand in for icons: those rendered differently per OS, could not be sized or
// coloured with the rest of the interface, and several of them were carrying real
// navigational weight.
//
// 24x24 viewBox, 1.75 stroke, round caps. Static markup asks for one with
// `data-icon="name"`; generated markup calls `icon("name")`.
const ICONS = {
  crop: "M6 2v14a2 2 0 0 0 2 2h14M2 6h14a2 2 0 0 1 2 2v14",
  settings: "M12 15.5A3.5 3.5 0 1 0 12 8.5a3.5 3.5 0 0 0 0 7z"
    + "M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06"
    + "a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09"
    + "a1.65 1.65 0 0 0-1.08-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06"
    + "a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3"
    + "a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 8.17a1.65 1.65 0 0 0-.33-1.82l-.06-.06"
    + "a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3"
    + "a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06"
    + "a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V10a1.65 1.65 0 0 0 1.51 1H21"
    + "a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z",
  refresh: "M21 12a9 9 0 1 1-2.64-6.36M21 3v6h-6",
  close: "M18 6 6 18M6 6l12 12",
  download: "M12 3v12m0 0 4-4m-4 4-4-4M4 19h16",
  save: "M15.2 3a2 2 0 0 1 1.4.6l3.8 3.8a2 2 0 0 1 .6 1.4V19a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2zM17 21v-7a1 1 0 0 0-1-1H8a1 1 0 0 0-1 1v7M7 3v4a1 1 0 0 0 1 1h7",
  pencil: "M12 20h9M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4z",
  plus: "M12 5v14M5 12h14",
  undo: "M3 10h11a5 5 0 0 1 0 10H8M3 10l4-4M3 10l4 4",
  power: "M12 2v10M18.36 6.64a9 9 0 1 1-12.73 0",
  trash: "M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6M10 11v5M14 11v5",
  more: "M12 6.5h.01M12 12h.01M12 17.5h.01",
  info: "M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18zM12 11v5.5M12 7.5h.01",
  help: "M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18zM9.5 9.6a2.6 2.6 0 1 1 3.7 2.4c-.8.4-1.2.9-1.2 1.8M12 16.7h.01",
  panel: "M4 5h16v14H4zM15 5v14",
  compare: "M4 5h7v14H4zM13 5h7v14h-7z",
  maybe: "M8.6 9a3.5 3.5 0 1 1 4.9 3.2c-1 .5-1.5 1.2-1.5 2.4M12 18.2h.01",
  level: "M3 16.5 21 7.5M3 12h3.5M17.5 12H21",
  left: "M15 18 9 12l6-6",
  right: "M9 6l6 6-6 6",
  person: "M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2M12 11a4 4 0 1 0 0-8 4 4 0 0 0 0 8z",
  folder: "M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z",
  open: "M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2H3zM3 9h18l-2 9H5z",
  focus: "M12 16a4 4 0 1 0 0-8 4 4 0 0 0 0 8zM12 2v3m0 14v3M2 12h3m14 0h3",
  boxes: "M4 5h7v6H4zM13 5h7v6h-7zM4 13h7v6H4zM13 13h7v6h-7z",
  hdr: "M3 17h18M6 13a6 6 0 0 1 12 0M12 3v3M5 6l2 2m12-2-2 2",
  wand: "M5 19 17 7M15 3l1 3 3 1-3 1-1 3-1-3-3-1 3-1zM4 13l.7 2 2 .7-2 .7L4 19l-.7-2-2-.7 2-.7z",
  loupe: "M11 18a7 7 0 1 0 0-14 7 7 0 0 0 0 14zM16 16l5 5",
  pipette: "M2 22l1-1h3l9-9M3 21v-3l9-9M15 6l3.4-3.4a2.1 2.1 0 1 1 3 3L18 9l.4.4a2.1 2.1 0 1 1-3 3l-3.8-3.8a2.1 2.1 0 1 1 3-3z",
  palette: "M12 21a9 9 0 1 1 9-9c0 2-1.5 3-3 3h-2a2 2 0 0 0-1 3.7A2 2 0 0 1 12 21zM7.5 11h.01M11 7.5h.01M15.5 9h.01",
  swap: "M4 8h13l-3-3M20 16H7l3 3",
  radial: "M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18zM12 16a4 4 0 1 0 0-8 4 4 0 0 0 0 8z",
  gradient: "M4 4h16v16H4zM4 11h16M4 15h16M4 18h16",
  brush: "M17 3a3 3 0 0 1 4 4l-9 9-4 1 1-4zM7 14c-2 1-3 3-3 6 3 0 5-1 6-3z",
  object: "M9 9l4.2 11 2-4.8L20 13.2zM4 4h3M4 4v3M14 4h2M4 14v2M20 4h-3M20 4v3M4 20h3M4 20v-3",
  depth: "M2.5 19.5h19M5.5 15h13M8.2 11.2h7.6M10.2 8h3.6M11.4 5.4h1.2",
  warning: "M12 3 2 20h20zM12 9v5M12 17.5h.01",
  check: "M20 6 9 17l-5-5",
  layers: "M12 3 3 7.5l9 4.5 9-4.5L12 3zM3 12l9 4.5 9-4.5M3 16.5l9 4.5 9-4.5",
  filter: "M4 5h16l-6.3 7.4V18l-3.4 2v-7.6z",
  sliders: "M4 6h9M17 6h3M4 12h3M11 12h9M4 18h11M19 18h1"
    + "M15 4v4M9 10v4M17 16v4",
  heal: "M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18M12 8v8M8 12h8",
  look: "M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18M12 3v18M12 7.5h4.5M12 12h6M12 16.5h4.5",
  eyeOpen: "M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7-10-7-10-7z"
    + "M12 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6z",
  eyeShut: "M3 3l18 18M10.6 5.2A10.9 10.9 0 0 1 12 5c6.5 0 10 7 10 7a17 17 0 0 1-2.4 3.2M6.4 6.4A17 17 0 0 0 2 12s3.5 7 10 7c1.6 0 3-.4 4.2-1",
  // A shut lid with its lashes: a crossed-out eye already means a hidden layer.
  blink: "M3 9.5c2.3 3.4 5.4 5 9 5s6.7-1.6 9-5M5.6 12.6 3.8 15M9.4 14.2l-.8 3M14.6 14.2l.8 3M18.4 12.6l1.8 2.4",
  book: "M2 4h6a4 4 0 0 1 4 4v13a3 3 0 0 0-3-3H2zM22 4h-6a4 4 0 0 0-4 4v13a3 3 0 0 1 3-3h7z",
};

function icon(name, cls) {
  const d = ICONS[name];
  if (!d) return "";
  return `<svg class="icon${cls ? " " + cls : ""}" viewBox="0 0 24 24" `
    + `fill="none" stroke="currentColor" stroke-width="1.75" `
    + `stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">`
    + `<path d="${d}"/></svg>`;
}

// Static markup carries `data-icon` and gets the svg put in front of its text, so
// index.html stays readable instead of holding thirty path definitions.
// Replace a button's words without disturbing its icon. The first call absorbs
// whatever text the markup started with, so the label is not printed twice.
function setBtnLabel(btn, text) {
  let span = btn.querySelector(".btn-label");
  if (!span) {
    [...btn.childNodes].forEach((n) => {
      if (n.nodeType === Node.TEXT_NODE) n.remove();
    });
    span = document.createElement("span");
    span.className = "btn-label";
    btn.appendChild(span);
  }
  span.textContent = text;
}

function hydrateIcons(root) {
  (root || document).querySelectorAll("[data-icon]").forEach((el) => {
    if (el.dataset.iconDone) return;
    el.dataset.iconDone = "1";
    // The label goes in a span and an icon-only control is marked as such,
    // because CSS cannot tell the two apart on its own: :only-child counts
    // elements and not text, so a button holding an icon and a bare text node
    // matched "icon only" and got squashed to a square with its words cut off.
    const text = el.textContent.trim();
    if (text) {
      el.textContent = "";
      const span = document.createElement("span");
      span.className = "btn-label";
      span.textContent = text;
      el.appendChild(span);
    } else {
      el.classList.add("icon-only");
    }
    el.insertAdjacentHTML("afterbegin", icon(el.dataset.icon));
  });
}

// ---------- tooltips with keyboard shortcuts ----------
// Native `title` is slow to appear and can't show a keycap, and the shortcuts
// were previously only discoverable from the one help strip at the bottom of
// the viewer. One floating element serves every control: no per-button markup,
// and nothing gets clipped by a scrolling panel the way a CSS ::after would.
// Shortcut labels follow the platform: ⌘ on a Mac, Ctrl everywhere else.
const IS_MAC = /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);
const MOD_KEY = IS_MAC ? "⌘" : "Ctrl+";

const SHORTCUT_TIPS = {
  // grid + header
  "#prev-page": [tr("Previous page"), "["],
  "#next-page": [tr("Next page"), "]"],
  "#peak-btn": [tr("Highlight what is actually in focus"), "K"],
  "#boxes-btn": [tr("Show detected subject boxes"), "B"],
  "#compare-btn": [tr("Compare the selected photos, or this one and the next, side by side"), "C"],
  "#inspector-btn": [tr("Photo info"), "I"],
  "#more-btn": [tr("Brackets, folders, re-scoring, and actions on the whole scene"), null],
  "#tour-main-btn": [tr("Keyboard shortcuts and the guided tour"), "?"],
  "#prefs-btn": [tr("Preferences"), null],
  ".quit-btn": [tr("Quit Pickapicka"), null],
  "#hdr-btn": [tr("Review and fix auto-detected HDR brackets"), null],
  "#rescore-btn": [tr("Choose what to detect and re-score. Keeps decisions"), null],
  "#folders-btn": [tr("Which folders of the shoot belong to the project"), null],
  "#people-cluster-btn": [tr("Group faces into people and subjects into groups"), null],
  "#cluster-settings-btn": [tr("How strictly to group faces and subjects"), null],
  "#people-manage-btn": [tr("Rename people, set priority, exclude clusters"), null],
  "#reject-undecided-btn": [tr("Mark every undecided photo in this scene as reject"), null],
  "#export-picks-btn": [tr("Copy all PICK photos to a folder"), null],
  "#selection-apply": [tr("Apply a finished photo's edit or a preset to the selection"), null],
  "#selection-download": [tr("Save the selected photos to your Downloads folder"), "D"],
  "#selection-all": [tr("Select every photo shown"), `${MOD_KEY}A`],
  "#select-all-btn": [tr("Select every photo shown"), `${MOD_KEY}A`],
  "#selection-delete": [tr("Delete the originals of the selected photos from disk"), null],
  // viewer
  "#modal-close": [tr("Close"), "Esc"],
  "#modal-edit": [tr("Edit this photo"), "E"],
  "#modal-compare": [tr("The original: an HDR merge's 0 EV frame, or the photo before its edit. Hold the key to look, or tap it to stay"), "C"],
  "#modal-loupe": [tr("Magnify under the cursor to check detail"), "L"],
  "#modal-level": [tr("Straighten: drag along a line that should be level or upright"), "S"],
  // editor
  "#edit-modal-close": [tr("Close the editor"), "Esc"],
  "#edit-prev": [tr("Previous photo"), "←"],
  "#edit-next": [tr("Next photo"), "→"],
  "#edit-compare": [tr("Hold to see the original"), "C"],
  "#edit-save": [tr("Save this edit"), "Enter"],
  "#edit-auto": [tr("Auto-tone from the histogram"), null],
  "#edit-undo": [tr("Undo"), `${MOD_KEY}Z`],
  "#edit-redo": [tr("Redo"), IS_MAC ? "⇧⌘Z" : "Ctrl+Y"],
  "#edit-apply-more": [tr("Apply this edit to more photos"), null],
  "#guide-open": [tr("Step-by-step editing guides"), null],
  "#preset-open": [tr("Presets: apply one, or save this edit as one"), null],
  "#edit-like-last": [tr("The edit of the last photo you saved, matched to this one's light"), "L"],
  "#wb-pick": [tr("White balance: click something that should be grey"), null],
  "#point-pick": [tr("Pick a colour off the photo to move it, and only it"), null],
  "#wb-reset": [tr("Zero Temperature and Tint"), null],
  "#crop-tool": [tr("Crop: drag a box on the photo"), null],
  "#crop-reset": [tr("Back to the whole frame, level"), null],
  "#crop-tilt": [tr("Straighten. Positive levels a horizon drooping to the right"), null],
  "#mask-new": [tr("A new layer; add its shapes below"), "N"],
  '[data-add-part="object"]': [tr("Whatever you click on, or draw a box round"), "O"],
  '[data-add-part="depth"]': [tr("What is near, or what is far away"), "D"],
  '[data-add-part="radial"]': [tr("An ellipse: drag it on the photo"), "R"],
  '[data-add-part="linear"]': [tr("A gradient: drag its direction on the photo"), "G"],
  '[data-add-part="brush"]': [tr("Paint it on the photo"), "B"],
  "#mask-delete": [tr("Remove this layer and every shape in it"), null],
  "#mask-duplicate": [tr("Copy this layer"), null],
  "#mask-brush-undo": [tr("Remove the last stroke"), null],
  '.edit-zoom[data-zoom="0"]': [tr("Fit the whole photo"), "F"],
  '.edit-zoom[data-zoom="1"]': [tr("Original pixels, 1:1"), "F"],
};

function initTooltips() {
  const tip = document.createElement("div");
  tip.id = "tooltip";
  tip.className = "hidden";
  document.body.appendChild(tip);

  for (const [sel, [text, key]] of Object.entries(SHORTCUT_TIPS)) {
    document.querySelectorAll(sel).forEach((el) => {
      el.dataset.tip = text;
      if (key) el.dataset.key = key;
      // Drop the native tooltip so the two don't both appear.
      el.removeAttribute("title");
      el.setAttribute("aria-label", key ? `${text} (${key})` : text);
    });
  }
  // A button that is only an icon has to say what it is at once, so its title
  // becomes a hint of the same kind. The key is in brackets at its end.
  document.querySelectorAll("button.icon-only[title]").forEach((el) => {
    const [, text, key] = el.title.match(/^(.*?)(?: \((\S+)\))?$/);
    if (text === "Esc") { el.dataset.tip = tr("Close"); el.dataset.key = "Esc"; }
    else { el.dataset.tip = text; if (key) el.dataset.key = key; }
    el.removeAttribute("title");
  });

  const show = (el) => {
    tip.innerHTML = escapeHtml(el.dataset.tip) +
      (el.dataset.key ? ` <kbd>${escapeHtml(el.dataset.key)}</kbd>` : "");
    tip.classList.remove("hidden");
    const r = el.getBoundingClientRect();
    const t = tip.getBoundingClientRect();
    // Below by default, above when that would run off the bottom.
    const below = r.bottom + 6 + t.height < window.innerHeight;
    tip.style.top = `${below ? r.bottom + 6 : r.top - t.height - 6}px`;
    tip.style.left =
      `${Math.max(6, Math.min(window.innerWidth - t.width - 6, r.left + r.width / 2 - t.width / 2))}px`;
  };
  const hide = () => tip.classList.add("hidden");

  document.addEventListener("pointerover", (e) => {
    const el = e.target.closest("[data-tip]");
    if (el) show(el); else hide();
  });
  document.addEventListener("pointerdown", hide);
  window.addEventListener("scroll", hide, true);
}

// ---------- helpers ----------
// Why a request failed, from its JSON body. The app's own errors carry a
// string; FastAPI's validation errors a list of {loc, msg}, which read as
// "[object Object]" when shown as they were. One of those after an update
// usually means the page is newer than the server still running.
function errText(err, res) {
  const d = err && err.detail;
  if (typeof d === "string") return trs(d);
  if (Array.isArray(d)) {
    return d.map((e) => `${(e.loc || []).slice(1).join(".")}: ${e.msg}`).join("; ")
      + (res.status === 422 ? tr(". If the app was updated while running, restart it.") : "");
  }
  if (d && typeof d === "object") return trs(d.message) || JSON.stringify(d);
  return String(res.status);
}

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);
const enc = (p) => p.split("/").map(encodeURIComponent).join("/");
// Thumb URL with an edit-version cache-buster so edited photos refresh in the grid.
const thumbUrl = (p) => "/thumb/" + enc(p.rel_path) + (p.edited_at ? `?v=${encodeURIComponent(p.edited_at)}` : "");
// The faces in a photo with their eyes shut, or looking down, which from the front
// is the same picture: read by the server for the larger faces (facemesh.py) as a
// project opens. A mark to look by, never part of a photo's score.
function shutFaces(p) {
  return (p.faces || []).filter((f) => eyesShut(p, f)
    && !(f.person_id && state.peopleById.get(f.person_id)?.excluded));
}
// The photo was read as it was shot: eyes opened since, by a repair whose middle is
// about on the face, are not shut any more.
function eyesShut(p, f) {
  if (!f.eyes || !f.eyes.shut) return false;
  const [x, y, w, h] = f.bbox_xywh;
  return !((p.edit && p.edit.healing && p.edit.healing.ops) || []).some((op) => {
    if (op.enabled === false || !op.fill || op.fill.model !== "eyes") return false;
    const [x0, y0, x1, y1] = op.fill.box;
    return Math.abs((x0 + x1) / 2 * p.width - x - w / 2) < 0.75 * w
      && Math.abs((y0 + y1) / 2 * p.height - y - h / 2) < 0.75 * h;
  });
}
function shutWords(p) {
  const faces = shutFaces(p);
  if (!faces.length) return "";
  const names = faces.map((f) => trs(state.peopleById.get(f.person_id)?.label)).filter(Boolean);
  const rest = faces.length - names.length;
  const more = !rest ? [] : [names.length ? tr`${rest} more` : plural(rest, "face")];
  return tr`Eyes shut or looking down: ${[...names, ...more].join(tr(", "))}`;
}

function matchesDecisionFilter(p) {
  if (state.filter === "all") return true;
  if (state.filter === "undecided") return p.decision == null;
  // Not a decision, but it sits in the same row because it answers the same
  // question: which of these still want my attention. A neutral edit is dropped
  // from the db, so the field being there means the photo really was changed.
  if (state.filter === "edited") return !!p.edit;
  if (state.filter === "missing") return state.missing.has(p.rel_path);
  if (state.filter === "shut") return shutFaces(p).length > 0;
  return p.decision === state.filter;
}
function matchesPersonFilter(p) {
  if (state.personFilter.size === 0) return true;
  for (const f of (p.faces || [])) {
    if (f.person_id && state.personFilter.has(f.person_id)) return true;
  }
  return false;
}
function matchesSubjectFilter(p) {
  const byClass = state.subjectClassFilter.size === 0;
  const byGroup = state.subjectGroupFilter.size === 0;
  if (byClass && byGroup) return true;
  let classHit = byClass, groupHit = byGroup;
  for (const o of (p.objects || [])) {
    if (!classHit && state.subjectClassFilter.has(o.cls)) classHit = true;
    if (!groupHit && o.vehicle_id && state.subjectGroupFilter.has(o.vehicle_id)) groupHit = true;
  }
  return classHit && groupHit;
}
function matchesFilter(p) {
  return matchesDecisionFilter(p) && matchesPersonFilter(p) && matchesSubjectFilter(p)
    && (p.rating || 0) >= state.minRating && (!state.labelFilter || p.label === state.labelFilter);
}

// ---------- stars and colour labels ----------
// Set by the photographer, apart from the decision, and written into exports
// (metadata.build_xmp). The keys are Lightroom's: 1-5 stars, 0 none, 6-9 red,
// yellow, green, blue. Neither moves the cursor on, as they do not there.
const LABEL_KEYS = { 6: "red", 7: "yellow", 8: "green", 9: "blue" };
const LABEL_NAMES = { red: tr("Red"), yellow: tr("Yellow"), green: tr("Green"), blue: tr("Blue"), purple: tr("Purple") };

function starsHtml(rating, cls = "stars") {
  const r = rating || 0;
  return `<span class="${cls}" aria-label="${r ? plural(r, "star") : tr("no stars")}">`
    + [1, 2, 3, 4, 5].map((n) => `<i data-star="${n}" class="${n <= r ? "on" : ""}">★</i>`).join("") + "</span>";
}

function applyMarks(photo, marks) {
  if (marks.rating !== undefined) {
    if (marks.rating) photo.rating = marks.rating; else delete photo.rating;
  }
  if (marks.label !== undefined) {
    if (marks.label) photo.label = marks.label; else delete photo.label;
  }
  saveMarks(photo, marks);
}

function markAt(absIdx, marks) {
  const photo = state.filteredPhotos[absIdx];
  if (!photo) return;
  applyMarks(photo, marks);
  recomputeFilter();
  const at = state.filteredPhotos.indexOf(photo);
  // A filter on stars or a label can drop the photo; the next one is then in
  // its place, as with a decision.
  state.cursorIdx = at >= 0 ? at : Math.max(0, Math.min(absIdx, state.filteredPhotos.length - 1));
  showCursor();
  if (state.modal.open) {
    if (!state.filteredPhotos.length) { closeModal(); return; }
    state.modal.idx = state.cursorIdx;
    renderModal();
  }
}

function saveMarks(photo, marks) {
  decisionSaves = decisionSaves.then(async () => {
    const res = await fetch("/api/mark", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ rel_paths: [photo.rel_path], ...marks }),
    });
    if (!res.ok) throw new Error(`mark failed: ${res.status}`);
  }).catch((err) => saveFailed(tr("The star or label was not saved"), err));
}

// The mark a key stands for, or undefined for any other key.
function markForKey(k, photo) {
  if (/^[0-5]$/.test(k)) return { rating: Number(k) };
  if (LABEL_KEYS[k]) return { label: photo && photo.label === LABEL_KEYS[k] ? "" : LABEL_KEYS[k] };
  return undefined;
}

// Focus peaking rides on the same aspect-ratio trick as the boxes: the overlay
// is generated at thumbnail size, so scaling it to the drawn image rect lines
// it up exactly.
const peakUrl = (p) =>
  `/peak/${enc(p.rel_path)}?level=${state.peakLevel}` +
  (p.edited_at ? `&v=${encodeURIComponent(p.edited_at)}` : "");

function peakLayerHtml(p) {
  if (!state.showPeak || !p.width || !p.height) return "";
  return `<img class="peak-layer" loading="lazy" alt="" src="${peakUrl(p)}" ` +
    `style="aspect-ratio:${p.width}/${p.height}" />`;
}

// Boxes are drawn as percentages of the photo, inside a layer that reproduces
// the object-fit: contain rect via aspect-ratio: no measuring, and it stays
// aligned through every resize.
// A detection box is stored against the original frame, because that is the
// frame the detector saw. Once a photo is cropped or straightened the thumbnail
// is a different frame, so each box is mapped through the photo's geometry
// (supplied by the server as `geom`) before it is drawn. Boxes the crop excludes
// are dropped; the rest land on the car they were found on.
function boxToView(o, p) {
  const [x, y, w, h] = o.bbox_xywh;
  let l = x / p.width, t = y / p.height;
  let r = (x + w) / p.width, b = (y + h) / p.height;
  const g = p.geom;
  if (g) {
    const m = g.xform;
    const at = (u, v) => [m[0] * u + m[1] * v + m[2], m[3] * u + m[4] * v + m[5]];
    // All four corners, because a straighten turns the box: the axis-aligned
    // bounds of the turned box are what can be drawn as a plain rectangle.
    const pts = [at(l, t), at(r, t), at(l, b), at(r, b)];
    l = Math.min(...pts.map((q) => q[0])); r = Math.max(...pts.map((q) => q[0]));
    t = Math.min(...pts.map((q) => q[1])); b = Math.max(...pts.map((q) => q[1]));
    if (r <= 0 || l >= 1 || b <= 0 || t >= 1) return null;   // cropped away
    l = Math.max(0, l); t = Math.max(0, t);
    r = Math.min(1, r); b = Math.min(1, b);
  }
  return { l, t, w: r - l, h: b - t };
}

function boxLayerHtml(p) {
  if (!state.showBoxes || !p.width || !p.height) return "";
  const objs = p.objects || [];
  if (!objs.length) return "";
  const boxes = objs.map((o) => {
    const v = boxToView(o, p);
    if (!v) return "";
    const grouped = o.vehicle_id ? ` grouped` : "";
    const label = o.vehicle_id
      ? (state.subjects.vehicles.find((x) => x.id === o.vehicle_id)?.label || o.cls)
      : o.cls;
    return `<span class="det-box${grouped}" style="left:${v.l * 100}%;` +
      `top:${v.t * 100}%;width:${v.w * 100}%;height:${v.h * 100}%">` +
      `<span class="det-label">${escapeHtml(trs(label))} ${Math.round(o.score * 100)}</span></span>`;
  }).join("");
  if (!boxes) return "";
  // The layer reproduces the object-fit: contain rect via aspect-ratio, so it
  // has to be the aspect of what is *shown* (the cropped frame, when there is
  // one) rather than the original's.
  const ar = p.geom ? `${p.geom.w}/${p.geom.h}` : `${p.width}/${p.height}`;
  return `<span class="box-layer" style="aspect-ratio:${ar}">${boxes}</span>`;
}

function bestPriority(photo) {
  let best = Infinity;
  for (const f of (photo.faces || [])) {
    if (!f.person_id) continue;
    const person = state.peopleById.get(f.person_id);
    if (!person || person.excluded) continue;
    if (person.priority < best) best = person.priority;
  }
  return best;
}

function prunePersonFilter() {
  for (const id of [...state.personFilter]) {
    const person = state.peopleById.get(id);
    if (!person || person.excluded) state.personFilter.delete(id);
  }
}
// The grid scrolls by row, and a "page" is a screenful: gridShape's rows of its
// columns. These read where the grid is scrolled to.
const GRID_PAD = 10, GRID_GAP = 10;
const TILE_FOOT = 37;   // what stands under a photo: the decision line and the name

// The layout that shows this scene's photos largest in this window. A wide
// window full of landscapes wants 3 by 3 where one of portraits wants 4 by 2.
// The whole scene counts, not what a filter leaves, so filtering never moves
// the photos about. A later layout has to be clearly better to be taken.
function gridShape(count = state.pageSize) {
  const all = LAYOUTS[count], grid = $("#grid");
  const w = grid.clientWidth - 2 * GRID_PAD, h = grid.clientHeight - 2 * GRID_PAD;
  const area = (L) => {
    const cw = (w - GRID_GAP * (L.cols - 1)) / L.cols;
    const ch = (h - GRID_GAP * (L.rows - 1)) / L.rows - TILE_FOOT;
    let sum = 0;
    for (const [ar, n] of state.sceneShapes) {
      const pw = Math.min(cw, ch * ar);
      sum += n * pw * pw / ar;
    }
    return sum;
  };
  let best = all[0], most = area(best);
  for (const L of all.slice(1)) {
    const a = area(L);
    if (a > most * 1.08) { best = L; most = a; }
  }
  return best;
}

// Width over height of the photos in the scene, to the nearest tenth, and how
// many have each: [[1.5, 40], [0.7, 12]].
function shapesOf(photos) {
  const by = new Map();
  for (const p of photos) {
    const w = p.geom ? p.geom.w : p.width, h = p.geom ? p.geom.h : p.height;
    if (!w || !h) continue;
    const ar = Math.max(0.1, Math.round(10 * w / h) / 10);
    by.set(ar, (by.get(ar) || 0) + 1);
  }
  return [...by];
}

function gridGeom() {
  const L = gridShape();
  const h = $("#grid").clientHeight;
  const rowH = Math.max(120, (h - 2 * GRID_PAD - GRID_GAP * (L.rows - 1)) / L.rows);
  const totalRows = Math.ceil(state.filteredPhotos.length / L.cols);
  return { cols: L.cols, rows: L.rows, rowH, step: rowH + GRID_GAP, totalRows,
           maxTop: Math.max(0, totalRows - L.rows) };
}

// The row at the top of the screen.
function topRow() {
  const g = gridGeom();
  return Math.min(g.maxTop, Math.max(0, Math.round($("#grid").scrollTop / g.step)));
}

const pageIdx = () => Math.floor(topRow() / gridGeom().rows);
const pageCount = () => Math.max(1, Math.ceil(gridGeom().totalRows / gridGeom().rows));
const visiblePhotos = () => {
  const g = gridGeom(), start = topRow() * g.cols;
  return state.filteredPhotos.slice(start, start + g.rows * g.cols);
};

// Scroll just enough to have photo `i` wholly on screen.
function ensureVisible(i) {
  const grid = $("#grid"), g = gridGeom();
  const row = Math.floor(i / g.cols);
  const y0 = row * g.step;
  if (y0 < grid.scrollTop) grid.scrollTop = y0;
  else if (y0 + g.rowH + 2 * GRID_PAD > grid.scrollTop + grid.clientHeight) {
    grid.scrollTop = (row - g.rows + 1) * g.step;
  }
}

// After the list or the layout changes: lay the grid out, bring the cursor
// into view, and draw.
function showCursor() {
  renderGrid();
  if (state.filteredPhotos.length) ensureVisible(state.cursorIdx);
  renderMain();
}

// ---------- API ----------
async function loadDb() {
  const res = await fetch("/api/db");
  if (!res.ok) throw new Error(`db load failed: ${res.status}`);
  const data = await res.json();
  if (state.projectDir !== data.project_dir) state.lastSaved = null;
  state.projectDir = data.project_dir;
  $("#project-name").textContent = data.project_name || "";
  $("#project-name").title = data.project_name || "";
  state.photos = data.photos;
  state.byScene = new Map();
  state.sceneOrder = [];
  for (const p of state.photos) {
    if (!state.byScene.has(p.scene)) {
      state.byScene.set(p.scene, []);
      state.sceneOrder.push(p.scene);
    }
    state.byScene.get(p.scene).push(p);
  }
  // In name order, numbers read as numbers, so time-gap scenes run Scene 01,
  // 02, 03 (they came in the order their first photo was filed, which put 02
  // first). Photos in no scene of their own go last.
  const loose = (name) => name.startsWith("(");
  state.sceneOrder.sort((a, b) => (loose(a) - loose(b))
    || a.localeCompare(b, undefined, { numeric: true, sensitivity: "base" }));
  state.people = data.people || [];
  state.peopleById = new Map(state.people.map((p) => [p.id, p]));
  state.brackets = data.brackets || [];
  state.hdrLook = data.hdr_look || { ...LOOK_DEFAULT };
  state.sceneGrouping = data.scene_grouping || { mode: "folder", gap_minutes: 30 };
  prunePersonFilter();
}

async function postDecision(rel_path, decision) {
  const res = await fetch("/api/decide", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ rel_path, decision }),
  });
  if (!res.ok) throw new Error(`decide failed: ${res.status}`);
  return res.json();
}

// ---------- decision strips ----------
// The app's one picture of progress: photos in order, a tick each, in the colour
// of what was decided. Neighbours decided alike are drawn as one shape, so a
// strip of thousands of photos is a few hundred at most; where there is room, a
// pixel between them keeps each one countable.
const STRIP_LETTER = { pick: "p", review: "v", reject: "r" };
const stripLetters = (photos) => photos.map((p) => STRIP_LETTER[p.decision] || "u").join("");

// `width` is about how wide it will be drawn. A capital letter is a photo that
// is not shown now, and is drawn faint.
function stripSvg(letters, width) {
  const n = letters.length, each = width / n;
  const gap = each >= 4 ? 1 / each : 0;
  const paths = {};
  for (let i = 0, j; i < n; i = j) {
    j = i + 1;
    if (!gap) while (j < n && letters[j] === letters[i]) j += 1;
    paths[letters[i]] = (paths[letters[i]] || "") + `M${i} 0H${(j - gap).toFixed(3)}V1H${i}z`;
  }
  return `<svg class="strip" viewBox="0 0 ${Math.max(1, n)} 1" preserveAspectRatio="none" aria-hidden="true">`
    + Object.entries(paths).map(([c, d]) =>
      `<path class="${c.toLowerCase()}${c === c.toLowerCase() ? "" : " out"}" d="${d}"/>`).join("") + "</svg>";
}

// ---------- rendering: sidebar ----------
// What a folded section holds: how many it is narrowed to, else how many there are.
const foldNow = (chosen, all) => (chosen ? tr`${chosen} chosen` : all || "");

// The folding sections beside the photos stay as they were left.
function bindFolds() {
  $$("#sidebar details[id], #inspector details[id]").forEach((d) => {
    const key = `pcls.fold.${d.id}`;
    let was = null;
    try { was = localStorage.getItem(key); } catch { /* private window */ }
    if (was !== null) d.open = was === "1";
    d.addEventListener("toggle", () => {
      try { localStorage.setItem(key, d.open ? "1" : "0"); } catch { /* private window */ }
    });
  });
}

function renderPeopleChips() {
  const wrap = $("#people-chips");
  wrap.innerHTML = "";
  $("#people-now").textContent = foldNow(state.personFilter.size, state.people.filter((p) => !p.excluded).length);
  $("#people-cluster-btn").textContent = state.people.length ? tr("Group again") : tr("Group faces");
  $("#people-manage-btn").classList.toggle("hidden", !state.people.length);
  if (!state.people.length) {
    const empty = document.createElement("div");
    empty.id = "people-empty";
    // Saying "click group" to a project that is not looking for faces would send
    // someone round a loop that cannot produce anything.
    empty.textContent = state.subjects.detect_faces === false
      ? tr("Not looking for faces in this project. Re-score… in the More menu changes that.")
      : tr("Nobody yet. Grouping puts one person's faces together, over every scene.");
    wrap.appendChild(empty);
    return;
  }
  const visible = state.people.filter((p) => !p.excluded);
  if (!visible.length) {
    const empty = document.createElement("div");
    empty.id = "people-empty";
    empty.textContent = tr("Everybody is excluded. Names and order… brings them back.");
    wrap.appendChild(empty);
    return;
  }
  // sort by priority asc for display
  const sorted = visible.slice().sort((a, b) => a.priority - b.priority);
  for (const person of sorted) {
    const chip = document.createElement("button");
    chip.className = "person-chip" + (state.personFilter.has(person.id) ? " active" : "");
    chip.title = tr`Only photos with ${trs(person.label)}`;
    chip.innerHTML = `
      <img src="/face/${enc(person.ref.rel_path)}?idx=${person.ref.face_idx}" alt="" />
      <span class="lbl">${escapeHtml(trs(person.label))}</span>
      <span class="cnt">${person.count}</span>`;
    chip.addEventListener("click", () => {
      if (state.personFilter.has(person.id)) state.personFilter.delete(person.id);
      else state.personFilter.add(person.id);
      renderPeopleChips();
      state.cursorIdx = 0;
      recomputeFilter();
      renderMain();
    });
    wrap.appendChild(chip);
  }
}

// ---------- subjects (detected objects) ----------
async function loadSubjects() {
  try {
    const res = await fetch("/api/subjects", { cache: "no-store" });
    if (res.ok) state.subjects = await res.json();
  } catch { /* keep whatever we have */ }
  renderSubjectPanel();
}

function renderSubjectPanel() {
  const section = $("#subject-section");
  const s = state.subjects;
  const on = (s.classes || []).length > 0;
  // The panel stays put even with detection off, because its cog is the only
  // way to turn detection on: hiding the section hid the switch along with it,
  // so a project created as "just photos" (the wizard's default) had no way
  // to ever start detecting anything. The boxes button does go, having nothing
  // to draw.
  section.classList.remove("hidden");
  $("#boxes-btn").classList.toggle("hidden", !on);
  $("#subject-settings-btn").classList.toggle("hidden", !(s.vehicles || []).length);
  $("#subject-now").textContent = on
    ? foldNow(state.subjectClassFilter.size + state.subjectGroupFilter.size, (s.classes || []).filter((c) => (s.counts || {})[c]).length)
    : tr("off");
  if (!on) {
    $("#subject-classes").innerHTML =
      `<div class="subject-empty">${tr`To find cars, pets or anything else, use <b>Re-score…</b> in the More
        menu.`}</div>`;
    $("#subject-groups").innerHTML = "";
    return;
  }

  const classWrap = $("#subject-classes");
  const found = (s.classes || []).filter((c) => (s.counts || {})[c]);
  classWrap.innerHTML = found.length
    ? found.map((c) =>
        `<button class="subject-chip${state.subjectClassFilter.has(c) ? " active" : ""}" ` +
        `data-cls="${escapeHtml(c)}" title="${tr`Only photos containing a ${escapeHtml(trs(c))}`}">` +
        `${escapeHtml(trs(c))}<span class="cnt">${s.counts[c]}</span></button>`).join("")
    : `<div class="subject-empty">${tr("None found in this project.")}</div>`;
  classWrap.querySelectorAll("[data-cls]").forEach((b) =>
    b.addEventListener("click", () => toggleSubjectFilter(state.subjectClassFilter, b.dataset.cls)));

  const groupWrap = $("#subject-groups");
  const groups = (s.vehicles || []).filter((v) => !v.excluded);
  groupWrap.innerHTML = groups.length
    ? groups.map((v) =>
        `<button class="subject-group${state.subjectGroupFilter.has(v.id) ? " active" : ""}" ` +
        `data-group="${v.id}" title="${tr("Only photos containing this subject")}">` +
        `<img loading="lazy" src="/subject/${enc(v.ref.rel_path)}?idx=${v.ref.obj_idx}" alt="" />` +
        `<span class="lbl">${escapeHtml(trs(v.label))}</span>` +
        `<span class="cnt">${v.count}</span></button>`).join("")
    : `<div class="subject-empty">${tr("No look-alike groups. Group again, under People, makes them.")}</div>`;
  groupWrap.querySelectorAll("[data-group]").forEach((b) =>
    b.addEventListener("click", () => toggleSubjectFilter(state.subjectGroupFilter, b.dataset.group)));
}

function toggleSubjectFilter(set, key) {
  if (set.has(key)) set.delete(key); else set.add(key);
  renderSubjectPanel();
  state.cursorIdx = 0;
  recomputeFilter();
  renderMain();
}

function toggleBoxes() {
  state.showBoxes = !state.showBoxes;
  $("#boxes-btn").classList.toggle("active", state.showBoxes);
  renderGrid();
  syncModalBoxes();
}

function togglePeak() {
  state.showPeak = !state.showPeak;
  $("#peak-btn").classList.toggle("active", state.showPeak);
  $("#peak-level").classList.toggle("hidden", !state.showPeak);
  renderGrid();
  syncModalPeak();
}

// How strict the "is this actually in focus?" test is. Lenses and subjects
// differ enough that one threshold cannot serve every shoot.
function setPeakLevel(level) {
  state.peakLevel = level;
  $$("#peak-level [data-peak-level]").forEach((b) =>
    b.classList.toggle("active", b.dataset.peakLevel === level));
  if (state.showPeak) { renderGrid(); syncModalPeak(); }
}

// ---------- viewer loupe ----------
// Culling is mostly "is this one actually sharp?", and the viewer shows the
// photo fitted, i.e. downscaled past the point where that is answerable. The
// loupe samples the loaded image at its own resolution, so you get real pixels
// without leaving the frame or waiting for a round trip.
const LOUPE_SIZE = 300;              // css px of the magnified panel
const LOUPE_SCALES = [1, 2, 4];      // device pixels shown per source pixel
const loupe = { on: true, scale: 1, at: null };

function loupeInit() {
  try { loupe.on = localStorage.getItem("pcls.loupe") !== "0"; } catch { /* default */ }
  const wrap = $("#modal-image-wrap");
  wrap.addEventListener("pointermove", (e) => {
    loupe.at = { x: e.clientX, y: e.clientY };
    drawLoupe();
  });
  wrap.addEventListener("pointerleave", () => { loupe.at = null; drawLoupe(); });
  // Magnification lives in the toolbar, not on the panel: the panel dodges the
  // cursor by design, so it could never be clicked.
  $("#loupe-scale").addEventListener("click", (e) => {
    const b = e.target.closest("[data-loupe-scale]");
    if (b) setLoupeScale(parseInt(b.dataset.loupeScale, 10));
  });
  $("#modal-loupe").addEventListener("click", toggleLoupe);
  syncLoupeButton();
}

function syncLoupeButton() {
  $("#modal-loupe").classList.toggle("active", loupe.on);
  $("#loupe-scale").classList.toggle("hidden", !loupe.on);
  $$("#loupe-scale [data-loupe-scale]").forEach((b) =>
    b.classList.toggle("active", parseInt(b.dataset.loupeScale, 10) === loupe.scale));
}

function setLoupeScale(scale) {
  loupe.scale = scale;
  syncLoupeButton();
  drawLoupe();
}

function toggleLoupe() {
  loupe.on = !loupe.on;
  try { localStorage.setItem("pcls.loupe", loupe.on ? "1" : "0"); } catch { /* private */ }
  syncLoupeButton();
  drawLoupe();
}

function hideLoupe() {
  $("#loupe-box").classList.add("hidden");
  $("#loupe-panel").classList.add("hidden");
}

// Where the panel goes, and how big. A fitted photo usually leaves a letterbox
// band; using it, sized to fit, keeps the loupe entirely off the picture,
// which is the whole point of parking it instead of following the cursor.
// Only when there is no usable band does it overlay a corner, and then it
// dodges to the opposite side rather than sit under the pointer.
const LOUPE_MIN = 150;
const LOUPE_LABEL_H = 20;

function loupeGeometry(wrapRect, imgRect, cursor) {
  const pad = 10;
  const fits = (gap) => gap - pad * 2 - LOUPE_LABEL_H >= LOUPE_MIN;
  const bottomGap = wrapRect.bottom - imgRect.bottom;
  const rightGap = wrapRect.right - imgRect.right;

  if (fits(bottomGap)) {
    const size = Math.min(LOUPE_SIZE, bottomGap - pad * 2 - LOUPE_LABEL_H);
    return { size, left: wrapRect.width - size - pad,
             top: wrapRect.height - size - LOUPE_LABEL_H - pad };
  }
  if (fits(rightGap)) {
    const size = Math.min(LOUPE_SIZE, rightGap - pad * 2);
    return { size, left: wrapRect.width - size - pad,
             top: wrapRect.height - size - LOUPE_LABEL_H - pad };
  }
  const size = LOUPE_SIZE;
  let left = wrapRect.width - size - pad;
  const top = wrapRect.height - size - LOUPE_LABEL_H - pad;
  const cx = cursor.x - wrapRect.left, cy = cursor.y - wrapRect.top;
  if (cx > left - 60 && cy > top - 60) left = pad;   // get out from under it
  return { size, left, top };
}

function drawLoupe() {
  const img = $("#modal-image");
  // A zoomed photo is already magnified; the loupe is for the fitted one.
  if (!loupe.on || !state.modal.open || state.modal.zoom || !loupe.at || !img.naturalWidth) {
    hideLoupe();
    return;
  }
  const imgRect = img.getBoundingClientRect();
  const { x, y } = loupe.at;
  if (x < imgRect.left || x > imgRect.right || y < imgRect.top || y > imgRect.bottom) {
    hideLoupe();
    return;
  }
  const wrapRect = $("#modal-image-wrap").getBoundingClientRect();
  const geom = loupeGeometry(wrapRect, imgRect, loupe.at);
  const canvas = $("#loupe-canvas");
  const dpr = window.devicePixelRatio || 1;
  const dev = Math.round(geom.size * dpr);
  if (canvas.width !== dev) {
    canvas.width = canvas.height = dev;
    canvas.style.width = canvas.style.height = `${geom.size}px`;
  }
  // How many source pixels fill the panel at the current magnification.
  const sample = dev / loupe.scale;
  const nx = (x - imgRect.left) / imgRect.width * img.naturalWidth;
  const ny = (y - imgRect.top) / imgRect.height * img.naturalHeight;
  const sx = Math.max(0, Math.min(img.naturalWidth - sample, nx - sample / 2));
  const sy = Math.max(0, Math.min(img.naturalHeight - sample, ny - sample / 2));

  const ctx = canvas.getContext("2d");
  // Nearest-neighbour when magnifying: smoothing would hide the very softness
  // the loupe exists to reveal.
  ctx.imageSmoothingEnabled = loupe.scale < 1;
  ctx.clearRect(0, 0, dev, dev);
  ctx.drawImage(img, sx, sy, sample, sample, 0, 0, dev, dev);

  const panel = $("#loupe-panel");
  panel.style.left = `${Math.max(0, geom.left)}px`;
  panel.style.top = `${Math.max(0, geom.top)}px`;
  $("#loupe-label").textContent = tr`${loupe.scale}:1 · ${Math.round(sample)}px wide`;
  panel.classList.remove("hidden");

  // The sample box on the photo, so it is obvious what is being magnified.
  const boxW = sample / img.naturalWidth * imgRect.width;
  const boxH = sample / img.naturalHeight * imgRect.height;
  const box = $("#loupe-box");
  box.style.left = `${sx / img.naturalWidth * imgRect.width + imgRect.left - wrapRect.left}px`;
  box.style.top = `${sy / img.naturalHeight * imgRect.height + imgRect.top - wrapRect.top}px`;
  box.style.width = `${boxW}px`;
  box.style.height = `${boxH}px`;
  box.classList.remove("hidden");
}

// The viewer's peaking layer tracks the image element the same way the boxes do.
function syncModalPeak() {
  const layer = $("#modal-peak"), img = $("#modal-image");
  if (!layer) return;
  const photo = state.modal.open ? state.filteredPhotos[state.modal.idx] : null;
  const on = photo && state.showPeak && !state.modal.compare;
  layer.classList.toggle("hidden", !on);
  if (!on) { layer.removeAttribute("src"); return; }
  const url = peakUrl(photo);
  if (layer.getAttribute("src") !== url) layer.setAttribute("src", url);
  layer.style.left = `${img.offsetLeft}px`;
  layer.style.top = `${img.offsetTop}px`;
  layer.style.width = `${img.offsetWidth}px`;
  layer.style.height = `${img.offsetHeight}px`;
}

// ---------- viewer zoom ----------
// Fit, or a scale against the photo's own pixels. A click zooms to 100% where
// it lands and a second one goes back, as in Compare; the wheel or a pinch
// zooms about the pointer; a drag pans. The place is kept from photo to photo,
// so the next frame of a burst opens on the same eyes. The loupe is for the
// fitted photo and steps aside while zoomed.
const MODAL_ZOOM_MAX = 4;
const MODAL_ZOOM_STEP = 1.5;       // + and -
const WHEEL_ZOOM_RATE = 0.002;     // per wheel pixel; a notch is about 100
const PINCH_ZOOM_RATE = 0.01;      // a pinch arrives as ctrl+wheel, in small deltas

// The size the photo is at 100%. The thumbnail goes up first and the full image
// replaces it, so until then the size is the thumbnail's shape at the original's
// long edge; the full image's own size once it is in.
function modalRefSize() {
  const img = $("#modal-image");
  const nw = img.naturalWidth, nh = img.naturalHeight;
  if (!nw || !nh) return null;
  const photo = state.filteredPhotos[state.modal.idx];
  // A rendered photo comes at screen size first, so only a file sent as is
  // knows its own 100%.
  if (img.src.endsWith(img.dataset.full || "\0") && !(photo && isRendered(photo))) return { w: nw, h: nh };
  // A crop keeps that share of the frame's pixels.
  const c = photo?.edit?.crop || { w: 1, h: 1 };
  const px = photo && pixelSize(photo);
  const long = px ? Math.max(px.w * c.w, px.h * c.h) : 0;
  const k = long ? long / Math.max(nw, nh) : 1;
  return { w: nw * k, h: nh * k };
}

function modalFitScale(ref) {
  const wrap = $("#modal-image-wrap");
  return Math.min(1, wrap.clientWidth / ref.w, wrap.clientHeight / ref.h);
}

// The point of the photo at the middle of the window, as fractions of it.
function readModalCenter() {
  const wrap = $("#modal-image-wrap"), img = $("#modal-image");
  if (!img.offsetWidth || !img.offsetHeight) return;
  const clamp = (v) => Math.min(1, Math.max(0, v));
  state.modal.center = {
    x: clamp((wrap.scrollLeft + wrap.clientWidth / 2 - img.offsetLeft) / img.offsetWidth),
    y: clamp((wrap.scrollTop + wrap.clientHeight / 2 - img.offsetTop) / img.offsetHeight),
  };
}

// Lay the photo out for state.modal.zoom. `pin` holds a point of the photo
// (fractions) under a point of the window (px from its corner); without one
// the remembered centre goes to the middle.
function applyModalZoom(pin) {
  const wrap = $("#modal-image-wrap"), img = $("#modal-image");
  const z = state.modal.zoom;
  const ref = z ? modalRefSize() : null;
  if (!z || !ref) {
    wrap.classList.remove("zoomed");
    img.className = "fit";
    img.style.width = img.style.height = "";
  } else {
    wrap.classList.add("zoomed");
    img.className = "zoomed";
    img.style.width = `${ref.w * z}px`;
    img.style.height = `${ref.h * z}px`;
    const p = pin || { fx: state.modal.center.x, fy: state.modal.center.y,
                       ax: wrap.clientWidth / 2, ay: wrap.clientHeight / 2 };
    wrap.scrollLeft = img.offsetLeft + p.fx * img.offsetWidth - p.ax;
    wrap.scrollTop = img.offsetTop + p.fy * img.offsetHeight - p.ay;
    readModalCenter();
  }
  syncModalBoxes();
  syncModalPeak();
  syncModalOriginal();
  drawLoupe();
  syncModalZoomUi();
}

// Zoom to z (0 is fit), about a point on screen, or about the middle.
function setModalZoom(z, at) {
  const ref = modalRefSize();
  if (!ref) return;
  const fit = modalFitScale(ref);
  const next = z <= fit * 1.001 ? 0 : Math.min(MODAL_ZOOM_MAX, z);
  let pin = null;
  if (next && at) {
    const r = $("#modal-image").getBoundingClientRect(), w = $("#modal-image-wrap").getBoundingClientRect();
    const clamp = (v) => Math.min(1, Math.max(0, v));
    pin = { fx: clamp((at.x - r.left) / r.width), fy: clamp((at.y - r.top) / r.height),
            ax: at.x - w.left, ay: at.y - w.top };
  } else if (next && !state.modal.zoom) {
    state.modal.center = { x: 0.5, y: 0.5 };
  }
  state.modal.zoom = next;
  applyModalZoom(pin);
  upgradeModalImage();
  showModalHud(next ? `${Math.round(next * 100)}%` : tr("Fit"));
}

function modalScale() {
  const ref = modalRefSize();
  return ref ? $("#modal-image").offsetWidth / ref.w : 0;
}

function zoomModalBy(factor, at) {
  setModalZoom((state.modal.zoom || modalScale()) * factor, at);
}

function toggleModalZoom(at) {
  setModalZoom(state.modal.zoom ? 0 : 1, at);
}

function syncModalZoomUi() {
  const z = state.modal.zoom;
  $$("#modal-zoom [data-mzoom]").forEach((b) => {
    const v = parseFloat(b.dataset.mzoom);
    b.classList.toggle("active", v === 0 ? !z : Math.abs(z - v) < 0.005);
  });
  const s = modalScale();
  $("#modal-zoom-val").textContent = s ? `${Math.round(s * 100)}%` : "";
}

let modalHudTimer = 0;
function showModalHud(text, ms = 900) {
  const hud = $("#modal-hud");
  hud.textContent = text;
  hud.classList.remove("hidden");
  clearTimeout(modalHudTimer);
  modalHudTimer = setTimeout(() => hud.classList.add("hidden"), ms);
}

// Tab: the photo alone, without the bars around it. Keys still work.
function toggleViewerBars() {
  const bare = document.body.classList.toggle("viewer-bare");
  requestAnimationFrame(() => applyModalZoom());
  if (bare) showModalHud(tr("Tab brings the bars back"), 1800);
}

function bindModalZoom() {
  const wrap = $("#modal-image-wrap");
  wrap.addEventListener("wheel", (e) => {
    if (!state.modal.open) return;
    e.preventDefault();
    const px = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY;
    zoomModalBy(Math.exp(-px * (e.ctrlKey ? PINCH_ZOOM_RATE : WHEEL_ZOOM_RATE)),
                { x: e.clientX, y: e.clientY });
  }, { passive: false });
  let drag = null;
  wrap.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    wrap.setPointerCapture(e.pointerId);
    if (levelTool.on) { levelDown(e); return; }
    drag = { x: e.clientX, y: e.clientY, left: wrap.scrollLeft, top: wrap.scrollTop, moved: false };
  });
  wrap.addEventListener("pointermove", (e) => {
    if (levelTool.drag) { levelMove(e); return; }
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true;
    if (!drag.moved || !state.modal.zoom) return;
    wrap.classList.add("panning");
    wrap.scrollLeft = drag.left - dx;
    wrap.scrollTop = drag.top - dy;
  });
  const end = (e) => {
    if (levelTool.drag) { levelUp(e); return; }
    const was = drag;
    drag = null;
    wrap.classList.remove("panning");
    if (!was || was.moved || e.type === "pointercancel") return;
    // Fitted, the band around a portrait frame is not the photo: only a click
    // on it zooms. Zoomed, a click anywhere goes back.
    const r = $("#modal-image").getBoundingClientRect();
    const onPhoto = e.clientX >= r.left && e.clientX <= r.right && e.clientY >= r.top && e.clientY <= r.bottom;
    if (state.modal.zoom || onPhoto) toggleModalZoom({ x: e.clientX, y: e.clientY });
  };
  wrap.addEventListener("pointerup", end);
  wrap.addEventListener("pointercancel", end);
  wrap.addEventListener("scroll", () => {
    if (state.modal.zoom) readModalCenter();
    if (state.modal.compare) syncModalOriginal();
  });
  $("#modal-zoom").addEventListener("click", (e) => {
    const b = e.target.closest("[data-mzoom]");
    if (b) setModalZoom(parseFloat(b.dataset.mzoom));
  });
  window.addEventListener("resize", () => { if (state.modal.open) syncModalZoomUi(); });
}

// ---------- subject settings ----------
const subjectEdit = { classes: new Set(), search: "" };

// The re-score dialog owns *what to detect*, because changing it means
// re-scoring anyway. It used to live in a settings panel that was itself hidden
// on projects which had never detected anything, so a car shoot created as
// "just photos" had no way in at all.
function openRescoreModal() {
  subjectEdit.classes = new Set(state.subjects.classes || []);
  subjectEdit.search = "";
  $("#subject-search").value = "";
  $("#rescore-status").textContent = "";
  $("#subject-model-note").textContent = state.subjects.model_ready
    ? tr("Detection model ready.")
    : tr("First run downloads a ~20 MB detection model (YOLOX-tiny, Apache-2.0).");
  $("#rescore-go").textContent = tr`Re-score ${state.photos.length} photos`;
  $("#rescore-faces").checked = state.subjects.detect_faces !== false;
  renderSubjectPresets();
  renderSubjectClassPicker();
  $("#rescore-modal").classList.remove("hidden");
}

function closeRescoreModal() { $("#rescore-modal").classList.add("hidden"); }

// Groups are curation of a finished result, so this never re-scores: doing so
// would discard the groups and undo the renaming along with them.
function openSubjectModal() {
  $("#subject-status").textContent = "";
  renderSubjectGroupEditor();
  $("#subject-modal").classList.remove("hidden");
}

function closeSubjectModal() { $("#subject-modal").classList.add("hidden"); }

function renderSubjectPresets() {
  const wrap = $("#subject-presets");
  const presets = state.subjects.presets || {};
  wrap.innerHTML = Object.entries(presets).map(([name, classes]) => {
    const active = classes.every((c) => subjectEdit.classes.has(c));
    return `<button class="subject-preset${active ? " active" : ""}" data-preset="${name}">` +
      `${escapeHtml(trs(name))}<span class="sub">${classes.map(trs).join(tr(", "))}</span></button>`;
  }).join("") + `<button class="subject-preset" data-preset="__none__">${tr("off")}<span class="sub">${tr("no subject detection")}</span></button>`;
  wrap.querySelectorAll("[data-preset]").forEach((b) =>
    b.addEventListener("click", () => {
      if (b.dataset.preset === "__none__") subjectEdit.classes = new Set();
      else {
        const classes = presets[b.dataset.preset] || [];
        const allOn = classes.every((c) => subjectEdit.classes.has(c));
        for (const c of classes) {
          if (allOn) subjectEdit.classes.delete(c); else subjectEdit.classes.add(c);
        }
      }
      renderSubjectPresets();
      renderSubjectClassPicker();
    }));
}

function renderSubjectClassPicker() {
  const wrap = $("#subject-class-picker");
  const q = subjectEdit.search.trim().toLowerCase();
  // Selected classes stay pinned at the top so a search never hides them.
  const all = state.subjects.available || [];
  const shown = all.filter((c) => subjectEdit.classes.has(c) || (q && (c.includes(q) || trs(c).toLowerCase().includes(q))));
  const list = q ? shown : [...subjectEdit.classes, ...all.filter((c) => !subjectEdit.classes.has(c)).slice(0, 12)];
  wrap.innerHTML = list.map((c) =>
    `<label class="subject-class${subjectEdit.classes.has(c) ? " on" : ""}">` +
    `<input type="checkbox" data-class="${escapeHtml(c)}"${subjectEdit.classes.has(c) ? " checked" : ""} />` +
    `${escapeHtml(trs(c))}</label>`).join("")
    || `<div class="subject-empty">${tr`No class matches "${escapeHtml(q)}".`}</div>`;
  wrap.querySelectorAll("[data-class]").forEach((cb) =>
    cb.addEventListener("change", () => {
      if (cb.checked) subjectEdit.classes.add(cb.dataset.class);
      else subjectEdit.classes.delete(cb.dataset.class);
      renderSubjectPresets();
      renderSubjectClassPicker();
    }));
}

function renderSubjectGroupEditor() {
  const groups = state.subjects.vehicles || [];
  $("#subject-group-editor").classList.toggle("hidden", !groups.length);
  $("#subject-group-rows").innerHTML = groups.map((v) =>
    `<div class="subject-group-row" data-id="${v.id}">` +
    `<img src="/subject/${enc(v.ref.rel_path)}?idx=${v.ref.obj_idx}" alt="" />` +
    `<input type="text" class="subject-group-label" data-was="${escapeHtml(v.label)}" value="${escapeHtml(trs(v.label))}" />` +
    `<span class="cnt">${plural(v.count, "photo")}</span>` +
    `<label class="subject-group-hide"><input type="checkbox"${v.excluded ? " checked" : ""} /> ${tr("hide")}</label>` +
    `</div>`).join("");
}

// A name the app gave, "Person 3", is shown in the interface's language, and kept as
// it is in the project unless it was typed over.
function nameTyped(input) {
  const name = input.value.trim();
  return name === trs(input.dataset.was) ? input.dataset.was : name;
}

async function saveSubjectGroups() {
  const rows = [...$$("#subject-group-rows .subject-group-row")];
  if (!rows.length) return true;
  const groups = rows.map((r) => ({
    id: r.dataset.id,
    label: nameTyped(r.querySelector(".subject-group-label")) || "Subject",
    excluded: r.querySelector(".subject-group-hide input").checked,
  }));
  const res = await fetch("/api/subjects/groups", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ groups }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    $("#subject-status").textContent = tr`group save failed: ${errText(err, res)}`;
    return false;
  }
  state.subjects.vehicles = (await res.json()).vehicles || [];
  return true;
}

async function applySubjectSettings() {
  if (!await saveSubjectGroups()) return;
  renderSubjectPanel();
  renderGrid();
  closeSubjectModal();
}

// Always re-scores, even when the classes were left alone: this dialog *is* the
// re-score button, so pressing go has to do what the button says.
async function runRescore() {
  const next = [...subjectEdit.classes];
  const res = await fetch("/api/score", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      with_faces: false,
      subject_classes: next,
      detect_faces: $("#rescore-faces").checked,
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    $("#rescore-status").textContent = tr`re-score failed: ${errText(err, res)}`;
    return;
  }
  closeRescoreModal();
  startScoreProgress("rescore");
  $("#score-bar-fill").style.width = "0%";
  $("#score-progress-text").textContent = tr("starting…");
  $("#score-current").textContent = "";
  pollScoreStatus();
}

// ---------- folders ----------
// Which top-level folders under the photo folder the project takes in. The
// server reports each against the project; ticking one out drops its photos
// at once, and anything new or gone waits for a re-score the user starts.
const foldersEdit = { report: null, include: new Map() };   // folder name -> taken in

async function openFoldersModal(changed) {
  $("#folders-changed").classList.toggle("hidden", !changed);
  $("#folders-status").textContent = "";
  const res = await fetch("/api/folders");
  if (!res.ok) throw new Error(`folders failed: ${res.status}`);
  showFolders(await res.json());
  $("#folders-modal").classList.remove("hidden");
}

function closeFoldersModal() { $("#folders-modal").classList.add("hidden"); }

function showFolders(report) {
  foldersEdit.report = report;
  foldersEdit.include = new Map(report.folders.filter((r) => r.name !== null).map((r) => [r.name, !r.ignored]));
  renderFolders();
}

// Folders ticked differently from how the project has them.
function folderChanges() {
  const out = [], back = [];
  for (const r of foldersEdit.report.folders) {
    if (r.name === null) continue;
    const inc = foldersEdit.include.get(r.name);
    if (inc && r.ignored) back.push(r);
    if (!inc && !r.ignored) out.push(r);
  }
  return { out, back };
}

function renderFolders() {
  const report = foldersEdit.report;
  $("#folders-list").innerHTML = report.folders.map((r) => {
    const loose = r.name === null;
    const inc = loose || foldersEdit.include.get(r.name);
    const tags = [];
    if (r.ignored) tags.push(`<span class="folder-tag">${tr("left out")}</span>`);
    else {
      if (r.new) tags.push(`<span class="folder-tag new">${tr`+${r.new} new`}</span>`);
      if (r.missing) tags.push(`<span class="folder-tag warn">${tr`${r.missing} gone from disk`}</span>`);
    }
    if (!inc && r.marked) tags.push(`<span class="folder-tag warn">${tr`${plural(r.marked, "photo")} you
      marked`}</span>`);
    return `<label class="folder-row${inc ? "" : " out"}${loose ? " fixed" : ""}">
      <input type="checkbox" ${inc ? "checked" : ""} ${loose ? "disabled" : `data-folder="${escapeAttr(r.name)}"`} />
      <span class="folder-name">${loose ? tr("Loose files (top level)") : escapeHtml(r.name)}</span>
      <span class="folder-count">${plural(r.on_disk, "image")}</span>
      <span class="folder-tags">${tags.join("")}</span>
    </label>`;
  }).join("");
  $$("#folders-list [data-folder]").forEach((cb) => cb.addEventListener("change", () => {
    foldersEdit.include.set(cb.dataset.folder, cb.checked);
    renderFolders();
  }));
  const { out, back } = folderChanges();
  const go = $("#folders-go");
  const note = $("#folders-note");
  if (out.length || back.length) {
    const leaving = out.reduce((n, r) => n + r.photos, 0);
    go.textContent = tr("Apply");
    note.textContent = [
      leaving ? tr`${plural(leaving, "photo")} will leave the project.` : "",
      back.length ? tr("A folder taken back in is added by the next re-score.") : "",
    ].filter(Boolean).join(" ");
  } else if (report.added || report.missing) {
    const add = plural(report.added, "new image");
    go.textContent = report.added && report.missing ? tr`Add ${add} and remove ${report.missing} gone from disk`
      : report.added ? tr`Add ${add}` : tr`Remove ${report.missing} gone from disk`;
    note.textContent = tr("Only the new photos are scored; they join the people already "
      + "here, so names are kept. Photos removed take their marks with them.");
  } else {
    go.textContent = tr("Done");
    note.textContent = tr("The project matches the photo folder.");
  }
}

async function foldersGo() {
  const { out, back } = folderChanges();
  if (out.length || back.length) {
    const marked = out.reduce((n, r) => n + r.marked, 0);
    if (marked && !(await sure(tr`Leave out ${plural(marked, "photo")} you worked on?`,
        tr("They are marked or edited. They leave the project, and their marks and edits with them."),
        tr("Leave them out"), { danger: true }))) return;
    const ignored = [...foldersEdit.include].filter(([, inc]) => !inc).map(([name]) => name);
    const res = await fetch("/api/folders", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ignored }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      $("#folders-status").textContent = tr`Failed: ${errText(err, res)}`;
      return;
    }
    showFolders(await res.json());
    await reloadAfterFolders();
    return;
  }
  closeFoldersModal();
  const { added, missing } = foldersEdit.report;
  if (missing) {
    await checkChanges({ force: true });
    if (state.missing.size && !(await dropMissing())) return;
  }
  if (added) await addNewPhotos();
}

// The project's photos changed under the grid: keep the scene if it is still
// there, else land on the first.
async function reloadAfterFolders() {
  const prev = state.selectedScene;
  await loadDb();
  prunePersonFilter();
  syncSortControls();
  if (prev && state.byScene.has(prev)) {
    recomputeFilter();
    renderSidebar();
  } else if (state.sceneOrder.length) {
    selectScene(state.sceneOrder[0]);
  }
  renderPeopleChips();
  renderMain();
}

// A re-score with the project's settings as they are.
async function rescoreAsIs() {
  const res = await fetch("/api/score", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ with_faces: false }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    tell(tr("The re-score did not start"), errText(err, res));
    return;
  }
  startScoreProgress("rescore");
  $("#score-bar-fill").style.width = "0%";
  $("#score-progress-text").textContent = tr("starting…");
  $("#score-current").textContent = "";
  pollScoreStatus();
}

// ---------- the folder changing under an open project ----------
// Photos added to the folder, or gone from it, while the project is open. Asked
// after an open and whenever the window comes back into focus (switching to
// Finder to copy a card in is when it happens), shown as a bar over the photos.
// Adding scores only the new ones; the gone ones are marked on their tiles and
// can be taken out.
const CHANGES_EVERY_MS = 10000;
// followed: photos found moved within the folder and followed, since the bar
// was last dismissed.
const changes = { added: 0, withExisting: 0, missingMarked: 0, followed: 0, at: 0, dismissed: "" };

async function fetchOk(url) {
  const res = await fetch(url, { cache: "no-store" });
  if (!res.ok) throw new Error(`${url} failed: ${res.status}`);
  return res;
}

async function checkChanges({ force = false } = {}) {
  if (document.body.classList.contains("landing-mode") || !state.photos.length) return;
  if (scorePollTimer) return;       // a re-score or an add is under way
  if (originals.step === "run") return;   // files are going; it reloads after
  if (!force && Date.now() - changes.at < CHANGES_EVERY_MS) return;
  changes.at = Date.now();
  let d = await (await fetchOk("/api/changes")).json();
  // Photos moved within the folder are followed at once: nothing of theirs is
  // lost, so there is nothing to ask. Not under an open photo, whose path it
  // would change; the next check does it.
  if (d.moved && !state.modal.open && !editSession.relPath) {
    const out = await postJSON("/api/photos/follow", {});
    changes.followed += out.followed;
    await reloadAfterFolders();
    d = await (await fetchOk("/api/changes")).json();
  }
  const before = [...state.missing].sort().join("\n");
  state.missing = new Set(d.missing);
  Object.assign(changes, { added: d.added, withExisting: d.with_existing, missingMarked: d.missing_marked });
  if (state.filter === "missing" && !state.missing.size) setFilter("all");
  renderChangesBar();
  if ([...state.missing].sort().join("\n") !== before) {
    recomputeFilter();
    renderMain();
  }
}

function renderChangesBar() {
  const bar = $("#changes-bar");
  const n = state.missing.size;
  // What needs doing shows until dismissed, and again once it is different;
  // the note of photos followed shows until dismissed.
  const sig = `${changes.added}/${changes.withExisting}/${n}`;
  const fresh = Boolean(changes.added || changes.withExisting || n) && changes.dismissed !== sig;
  const show = fresh || changes.followed > 0;
  const was = !bar.classList.contains("hidden");
  bar.classList.toggle("hidden", !show);
  if (was !== show) window.dispatchEvent(new Event("resize"));   // the grid's height changed
  if (!show) return;
  const parts = [];
  if (changes.followed) {
    parts.push(`<span class="chg">${icon("check")}${tr`${plural(changes.followed, "photo")} moved within the
      folder; followed, with ${changes.followed === 1 ? "its" : "their"} marks and edits.`}</span>`);
  }
  if (fresh && changes.added) {
    parts.push(`<span class="chg">${icon("plus")}${tr`${plural(changes.added, "new photo")} in the folder.`}
      <button type="button" class="primary" data-act="add">${changes.added === 1 ? tr("Add it") : tr("Add them")}</button></span>`);
  }
  if (fresh && changes.withExisting) {
    parts.push(`<span class="chg">${tr`${plural(changes.withExisting, "RAW")} arrived for photos already here;
      only a re-score brings ${changes.withExisting === 1 ? "it" : "them"} in.`}</span>`);
  }
  if (fresh && n) {
    parts.push(`<span class="chg warn">${icon("warning")}${n === 1 ? tr("The original of 1 photo is gone from disk.") : tr`The originals of ${n} photos are gone from disk.`}
      <button type="button" data-act="show">${tr("Show")}</button>
      <button type="button" data-act="drop">${tr("Remove from project")}</button></span>`);
  }
  parts.push(`<span class="chg-end"><button type="button" data-act="folders">${tr("Folders…")}</button>
    <button type="button" data-act="dismiss" title="${tr("Hide until something else changes")}" aria-label="${tr("Hide")}">${icon("close")}</button></span>`);
  bar.innerHTML = parts.join("");
  const on = (act, fn) => bar.querySelector(`[data-act="${act}"]`)?.addEventListener("click", fn);
  on("add", addNewPhotos);
  on("drop", dropMissing);
  on("folders", () => openFoldersModal(false));
  on("dismiss", () => { changes.dismissed = sig; changes.followed = 0; renderChangesBar(); });
  on("show", () => {
    // To a scene with some, if this one has none.
    const has = (sc) => (state.byScene.get(sc) || []).some((p) => state.missing.has(p.rel_path));
    if (!has(state.selectedScene)) {
      const scene = state.sceneOrder.find(has);
      if (scene) selectScene(scene);
    }
    setFilter("missing");
  });
}

async function addNewPhotos() {
  const res = await fetch("/api/photos/add", { method: "POST" });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    tell(tr("The new photos were not added"), errText(err, res));
    return;
  }
  startScoreProgress("rescore");
  $("#score-bar-fill").style.width = "0%";
  $("#score-progress-text").textContent = tr("starting…");
  $("#score-current").textContent = "";
  pollScoreStatus("add");
}

// True when they were taken out (or there was nothing to take).
async function dropMissing() {
  const n = state.missing.size;
  if (!n) return true;
  const marked = changes.missingMarked;
  if (!(await sure(tr`Take ${plural(n, "photo")} out of the project?`,
      tr`${(n === 1 ? tr("The original is gone from disk.") : tr("The originals are gone from disk."))
      + (marked ? tr` ${marked} of them ${marked === 1 ? "has" : "have"} marks or edits, which go
        with ${marked === 1 ? "it" : "them"}.` : "")}\n\nNothing on disk is
        touched.`, tr("Take out"), { danger: true }))) return false;
  const out = await postJSON("/api/photos/drop", { rel_paths: [...state.missing] });
  await reloadAfterFolders();
  await checkChanges({ force: true });
  if (out.kept) tell(tr`${pluralPhrase(out.kept, "photo was", "photos were")} kept`, tr("Back on disk meanwhile."));
  return true;
}

function bindChanges() {
  window.addEventListener("focus", () => checkChanges());
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") checkChanges();
  });
}

function renderSidebar() {
  const list = $("#scene-list");
  // Emptying the list scrolls it to the top; it is put back where it was.
  const scrolled = list.scrollTop;
  list.innerHTML = "";
  const previews = scenePreviewsOn();
  let totalPick = 0, totalUndecided = 0, shoot = "";
  for (const scene of state.sceneOrder) {
    const photos = state.byScene.get(scene);
    const counts = { pick: 0, review: 0, reject: 0, undecided: 0 };
    for (const p of photos) counts[p.decision || "undecided"]++;
    totalPick += counts.pick; totalUndecided += counts.undecided;

    const li = document.createElement("li");
    li.className = "scene-item" + (state.selectedScene === scene ? " active" : "");
    const left = counts.undecided;
    const letters = stripLetters(photos.slice().sort(byCaptureTime));
    shoot += letters;
    li.title = tr`${sceneLabel(scene)}: ${plural(photos.length, "photo")}. ${plural(counts.pick, "pick")}, ${counts.review} to review, ${plural(counts.reject, "reject")}, ${left} undecided`;
    li.innerHTML = `
      <span class="name">${escapeHtml(sceneLabel(scene))}</span>
      <span class="scene-line">${stripSvg(letters, 180)}
        <span class="stats${left ? " left" : ""}">${left ? tr`${left} left` : plural(counts.pick, "pick")}</span></span>`;
    if (previews) li.querySelector(".name").after(scenePreviewEl(scene, photos));
    li.addEventListener("click", () => selectScene(scene));
    list.appendChild(li);
  }
  list.scrollTop = scrolled;
  const total = state.photos.length;
  const decided = total - totalUndecided;
  $("#overall-progress").innerHTML = `<span>${tr`${decided} of ${total} decided`}</span><span>${plural(totalPick, "pick")}</span>`;
  $("#project-strip").innerHTML = stripSvg(shoot, 232);
}

// ---------- scene previews ----------
// A few small photos under each scene in the list, so a scene is known by what
// is in it rather than by its number: its picks, and until there are enough,
// the best-looking photo of each stretch of its time.
const SCENE_PREVIEWS = 4;
// scene -> { key, el }. The list is rebuilt on every decision; a scene whose
// previews did not change keeps its element, so its images are not reloaded.
const scenePreviewCache = new Map();

function scenePreviewsOn() {
  try { return localStorage.getItem("pcls.scenePreviews") !== "0"; } catch { return true; }
}

// `n` of `pool` (in shooting order), one from each stretch of the time it
// covers: the one with the lowest badness. A scene that is a few bursts has
// fewer stretches with photos in them than `n`; it is then cut into `n` runs
// of equal length instead.
function spreadOverTime(pool, n) {
  if (pool.length <= n) return pool;
  const t = pool.map((p) => (p.captured_at ? Date.parse(p.captured_at) : NaN));
  let parts = [];
  if (t.every(Number.isFinite) && t[t.length - 1] > t[0]) {
    const lo = t[0], span = t[t.length - 1] - lo;
    parts = Array.from({ length: n }, () => []);
    pool.forEach((p, i) => parts[Math.min(n - 1, Math.floor((t[i] - lo) / span * n))].push(p));
    parts = parts.filter((part) => part.length);
  }
  if (parts.length < n) {
    parts = Array.from({ length: n }, (_, k) =>
      pool.slice(Math.floor(k * pool.length / n), Math.floor((k + 1) * pool.length / n)));
  }
  const bad = (p) => p.scores?.badness ?? Infinity;
  return parts.map((part) => part.reduce((best, p) => (bad(p) < bad(best) ? p : best)));
}

// Its picks first; while there are fewer than fit, the rest of the row is
// filled from what is not rejected, as before there were any. Shown in
// shooting order.
function scenePreviewPhotos(photos) {
  const ordered = photos.slice().sort(byCaptureTime);
  const picks = ordered.filter((p) => p.decision === "pick");
  if (picks.length >= SCENE_PREVIEWS) return spreadOverTime(picks, SCENE_PREVIEWS);
  const rest = ordered.filter((p) => p.decision !== "pick" && p.decision !== "reject");
  const fill = rest.length ? rest : ordered.filter((p) => p.decision !== "pick");
  return picks.concat(spreadOverTime(fill, SCENE_PREVIEWS - picks.length)).sort(byCaptureTime);
}

function scenePreviewEl(scene, photos) {
  const shown = scenePreviewPhotos(photos);
  const key = shown.map((p) => `${thumbUrl(p)}|${p.decision}|${state.missing.has(p.rel_path)}`).join("\n");
  const cached = scenePreviewCache.get(scene);
  if (cached && cached.key === key) return cached.el;
  const el = document.createElement("span");
  el.className = "scene-previews";
  el.innerHTML = shown.map((p) => `<img loading="lazy" alt="" src="${thumbUrl(p)}"
      data-rel="${escapeAttr(p.rel_path)}" title="${escapeAttr(basename(p.rel_path))}"
      class="${p.decision === "pick" ? "pick" : ""}${state.missing.has(p.rel_path) ? " missing" : ""}" />`).join("");
  // A preview of the scene already open puts the cursor on that photo. One of
  // a scene not open yet opens it, as a click anywhere else on its row does,
  // on its first photo: the previews fill most of the row, and are the best
  // of each part of the scene, so the first photo is seldom one of them, and
  // opening a scene by them started it part way through.
  el.addEventListener("click", (e) => {
    const rel = e.target.dataset && e.target.dataset.rel;
    if (!rel || scene !== state.selectedScene) return;
    e.stopPropagation();
    const i = state.filteredPhotos.findIndex((p) => p.rel_path === rel);
    if (i >= 0) {
      state.cursorIdx = i;
      showCursor();
    }
  });
  scenePreviewCache.set(scene, { key, el });
  return el;
}

// ---------- rendering: main ----------
// Photos straight in the project's folder are in the scene "(none)".
function sceneLabel(scene) {
  return scene !== "(none)" ? scene : state.sceneOrder.length > 1 ? tr("Loose photos") : tr("All photos");
}

function selectScene(scene) {
  state.selectedScene = scene;
  state.cursorIdx = 0;
  state.selection.clear();
  lastSelIdx = null;
  recomputeFilter();
  renderSidebar();
  $("#grid").scrollTop = 0;
  showCursor();
}

function setFilter(f) {
  $$(".filter").forEach((x) => x.classList.toggle("active", x.dataset.filter === f));
  state.filter = f;
  state.cursorIdx = 0;
  recomputeFilter();
  $("#grid").scrollTop = 0;
  showCursor();
}

// Shooting order: by capture time, those without one last, by name.
function byCaptureTime(a, b) {
  const ta = a.captured_at || "\uffff", tb = b.captured_at || "\uffff";
  if (ta !== tb) return ta < tb ? -1 : 1;
  return a.rel_path < b.rel_path ? -1 : a.rel_path > b.rel_path ? 1 : 0;
}

function recomputeFilter() {
  if (!state.selectedScene) {
    state.scenePhotos = []; state.sceneShapes = []; state.filteredPhotos = [];
    return;
  }
  const photos = state.byScene.get(state.selectedScene) || [];
  const people = state.sort === "people" && state.peopleById.size > 0;
  // Photos are stored in file name order, which is not shooting order once a
  // counter rolls over or two cameras share a scene. They run by capture time
  // (within a person's priority, when sorting by people); those without one go
  // last, by name.
  state.scenePhotos = photos.slice().sort((a, b) => {
    if (people) {
      const pa = bestPriority(a), pb = bestPriority(b);
      if (pa !== pb) return pa - pb;
    }
    return byCaptureTime(a, b);
  });
  state.sceneShapes = shapesOf(state.scenePhotos);
  state.filteredPhotos = state.scenePhotos.filter(matchesFilter);
  if (state.cursorIdx >= state.filteredPhotos.length) {
    state.cursorIdx = Math.max(0, state.filteredPhotos.length - 1);
  }
}

function renderMain() {
  applyLayoutCSS();
  renderHeader();
  renderGrid();
  renderNextPreview();
  renderSelectionBar();
  // Hooked here rather than onto each control, so paging with the keyboard and
  // any future way of moving around are remembered without being wired up
  // individually. Debounced, so a burst of arrow keys still writes once.
  scheduleViewSave();
  syncTopbar();   // Edit needs a photo to open
  renderInspector();
}

function applyLayoutCSS() {
  $("#grid").dataset.per = state.pageSize;   // for styles that depend on tile size
}

function renderHeader() {
  const total = state.filteredPhotos.length;
  const scenePhotos = state.selectedScene
    ? (state.byScene.get(state.selectedScene) || []) : [];
  const sceneTotal = scenePhotos.length;
  const sceneUndecided = scenePhotos.reduce((n, p) => n + (p.decision == null ? 1 : 0), 0);
  $("#scene-title").textContent = state.selectedScene ? sceneLabel(state.selectedScene) : tr("Select a scene");
  // Progress through the scene first; how much of it the filter shows only
  // when it hides some.
  $("#scene-stats").textContent = !state.selectedScene ? ""
    : tr`${sceneTotal - sceneUndecided} of ${sceneTotal} decided`
      + (total < sceneTotal ? tr`, ${total} shown` : "");
  const g = gridGeom(), top = topRow();
  $("#page-indicator").textContent = total
    ? tr`${top * g.cols + 1}–${Math.min(total, (top + g.rows) * g.cols)} of ${total}` : "";
  const most = gridShape(8);   // nine, when three rows of three show them larger
  $('#cols-toggle [data-cols="8"]').textContent = most.cols * most.rows;
  renderSceneStrip();
  // How many each filter would show in this scene, so an empty one is not a
  // click away from finding out.
  const n = { all: sceneTotal, undecided: sceneUndecided, pick: 0, review: 0, reject: 0, edited: 0, missing: 0, shut: 0 };
  for (const p of scenePhotos) {
    if (p.decision) n[p.decision] += 1;
    if (p.edit) n.edited += 1;
    if (state.missing.has(p.rel_path)) n.missing += 1;
    if (shutFaces(p).length) n.shut += 1;
  }
  $('#filter-row [data-filter="missing"]').classList.toggle("hidden", !state.missing.size);
  $('#filter-row [data-filter="shut"]').classList.toggle("hidden",
    state.filter !== "shut" && !state.photos.some((p) => shutFaces(p).length));
  $$("#filter-row .filter").forEach((b) => {
    const count = n[b.dataset.filter];
    b.querySelector(".n").textContent = state.selectedScene ? count : "";
    b.classList.toggle("none", !count);
  });
  $("#rating-filter").classList.toggle("set", state.minRating > 0);
  $("#label-filter").classList.toggle("set", !!state.labelFilter);
  $("#prev-page").disabled = top === 0 || total === 0;
  $("#next-page").disabled = top >= g.maxTop || total === 0;
  // These three carry both an icon and a changing count. Writing to textContent
  // would delete the injected svg, so the label lives in its own span.
  const rejectBtn = $("#reject-undecided-btn");
  rejectBtn.disabled = sceneUndecided === 0;
  setBtnLabel(rejectBtn, sceneUndecided > 0
    ? tr`Reject ${sceneUndecided} undecided`
    : tr("Reject undecided"));
  const totalPicks = state.photos.reduce((n, p) => n + (p.decision === "pick" ? 1 : 0), 0);
  const exportBtn = $("#export-picks-btn");
  exportBtn.disabled = totalPicks === 0;
  setBtnLabel(exportBtn, totalPicks > 0
    ? tr`Export ${plural(totalPicks, "pick")}`
    : tr("Export picks"));
  setBtnLabel($("#hdr-btn"), state.brackets.length ? tr`HDR brackets (${state.brackets.length})` : tr("HDR brackets"));
}

// The whole scene in the order the grid shows it, whatever the filter leaves
// of it: what a filter hides is faint. Under it, the stretch on screen; across
// it, the cursor.
function renderSceneStrip() {
  const box = $("#scene-strip"), list = state.scenePhotos, n = list.length;
  const shown = new Set(state.filteredPhotos);
  const letters = list.map((p) => {
    const c = STRIP_LETTER[p.decision] || "u";
    return shown.has(p) ? c : c.toUpperCase();
  }).join("");
  const width = box.clientWidth, key = `${letters}|${width}`;
  if (box.dataset.key !== key) {
    box.dataset.key = key;
    box.innerHTML = n ? stripSvg(letters, width) + `<span class="strip-view"></span><span class="strip-at"></span>` : "";
  }
  const at = list.indexOf(state.filteredPhotos[state.cursorIdx]);
  if (at < 0) {
    box.querySelectorAll(".strip-view, .strip-at").forEach((el) => el.classList.add("hidden"));
    return;
  }
  const seen = visiblePhotos().map((p) => list.indexOf(p));
  const from = Math.min(...seen), to = Math.max(...seen) + 1;
  const view = box.querySelector(".strip-view"), mark = box.querySelector(".strip-at");
  view.classList.remove("hidden");
  mark.classList.remove("hidden");
  view.style.left = `${100 * from / n}%`;
  view.style.width = `${100 * (to - from) / n}%`;
  mark.style.left = `${100 * (at + 0.5) / n}%`;
}

// Pressed or dragged along, the strip moves the cursor to the photo there, or
// the nearest one the filter shows.
function bindSceneStrip() {
  const box = $("#scene-strip");
  const go = (e) => {
    const r = box.getBoundingClientRect();
    if (!state.filteredPhotos.length) return;
    const at = new Map(state.scenePhotos.map((p, i) => [p, i]));
    const want = Math.floor((e.clientX - r.left) / r.width * at.size);
    let best = 0, off = Infinity;
    state.filteredPhotos.forEach((p, i) => {
      const d = Math.abs(at.get(p) - want);
      if (d < off) { best = i; off = d; }
    });
    focusAt(best);
  };
  box.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    box.setPointerCapture(e.pointerId);
    go(e);
    box.addEventListener("pointermove", go);
    box.addEventListener("lostpointercapture", () => box.removeEventListener("pointermove", go), { once: true });
  });
}

// Faces shown on a tile before the rest are counted as "+n".
const TILE_FACES = 4;
const AUTO_LABEL = { pick: tr("Pick"), review: tr("Review"), reject: tr("Reject") };

const FILTER_EMPTY = {
  undecided: tr("Every photo in this scene is decided."),
  pick: tr("No picks in this scene yet."),
  review: tr("Nothing marked for review in this scene."),
  reject: tr("Nothing rejected in this scene."),
  edited: tr("No edited photos in this scene."),
  shut: tr("Nobody has their eyes shut in this scene."),
};

// What a tile shows. A tile whose signature is unchanged is kept as it is, so
// moving the cursor or scrolling does not rebuild it or reload its thumbnail.
function tileSig(p, i) {
  const faces = (p.faces || []).map((f) => {
    const person = f.person_id ? state.peopleById.get(f.person_id) : null;
    return person && person.excluded ? "x" : (f.person_id || "-") + (eyesShut(p, f) ? "s" : "");
  }).join(",");
  return [i, p.rel_path, p.decision, p.rating, p.label, p.edited_at, p.auto_suggestion,
    state.selection.has(p.rel_path), state.missing.has(p.rel_path), state.showBoxes, state.showPeak,
    state.peakLevel, faces].join("|");
}

// The rows on screen and one either side are built, the rest of the list is
// rows of empty grid, so a scene of thousands of photos costs what a
// screenful does.
function renderGrid() {
  const grid = $("#grid");
  // A filter that matches nothing used to leave a blank grid, which reads as
  // the app having lost the photos.
  if (!state.filteredPhotos.length) {
    if (!state.selectedScene) { grid.innerHTML = ""; return; }
    const narrowed = state.filter !== "all" || state.personFilter.size
      || state.subjectClassFilter.size || state.subjectGroupFilter.size
      || state.minRating || state.labelFilter;
    grid.innerHTML = `<div id="grid-inner" class="empty"><div class="grid-empty">
      <p>${narrowed ? escapeHtml(FILTER_EMPTY[state.filter] || tr("No photos match these filters.")) : tr("This scene has no photos.")}</p>
      ${narrowed ? `<button type="button" class="primary" id="grid-show-all">${tr("Show all photos in the scene")}</button>` : ""}
    </div></div>`;
    $("#grid-show-all")?.addEventListener("click", () => {
      state.personFilter.clear(); state.subjectClassFilter.clear(); state.subjectGroupFilter.clear();
      state.minRating = 0; state.labelFilter = "";
      $("#rating-filter").value = "0"; $("#label-filter").value = "";
      $$(".filter").forEach((x) => x.classList.toggle("active", x.dataset.filter === "all"));
      state.filter = "all";
      state.cursorIdx = 0;
      recomputeFilter();
      renderSidebar();
      renderPeopleChips();
      renderSubjectPanel();
      renderMain();
    });
    return;
  }
  let inner = $("#grid-inner");
  if (!inner || inner.classList.contains("empty")) {
    grid.innerHTML = `<div id="grid-inner"></div>`;
    inner = $("#grid-inner");
  }
  const list = state.filteredPhotos;
  const g = gridGeom();
  inner.style.gridTemplateColumns = `repeat(${g.cols}, minmax(0, 1fr))`;
  inner.style.gridTemplateRows = `repeat(${Math.max(1, g.totalRows)}, ${g.rowH}px)`;
  const r0 = Math.max(0, Math.floor(grid.scrollTop / g.step) - 1);
  const r1 = Math.min(g.totalRows, Math.ceil((grid.scrollTop + grid.clientHeight) / g.step) + 1);
  const from = r0 * g.cols, to = Math.min(list.length, r1 * g.cols);
  const kept = new Map();
  for (const el of [...inner.children]) {
    const i = Number(el.dataset.idx);
    if (i >= from && i < to && el.dataset.sig === tileSig(list[i], i)) kept.set(i, el);
    else el.remove();
  }
  for (let i = from; i < to; i++) {
    let el = kept.get(i);
    if (!el) {
      el = makeTile(list[i], i);
      el.dataset.sig = tileSig(list[i], i);
      inner.appendChild(el);
    }
    el.style.gridRow = String(Math.floor(i / g.cols) + 1);
    el.style.gridColumn = String((i % g.cols) + 1);
    el.classList.toggle("focused", i === state.cursorIdx);
  }
}

function makeTile(p, absIdx) {
  const tile = document.createElement("div");
  const orientation = (p.width && p.height && p.height > p.width) ? "portrait" : "landscape";
  tile.className = "tile " + orientation
    + (p.decision ? " decision-" + p.decision : "")
    + (absIdx === state.cursorIdx ? " focused" : "")
    + (state.selection.has(p.rel_path) ? " selected" : "")
    + (state.missing.has(p.rel_path) ? " missing" : "");
  const [, stem, ext] = basename(p.rel_path).match(/^(.*?)(\.[^.]*)?$/);
  const visibleFaces = (p.faces || [])
    .map((f, fi) => ({ f, fi, person: f.person_id ? state.peopleById.get(f.person_id) : null }))
    .filter(({ person }) => !(person && person.excluded))
    .sort((a, b) => {
      const pa = a.person ? a.person.priority : Infinity;
      const pb = b.person ? b.person.priority : Infinity;
      return pa - pb;
    });
  const faceCount = visibleFaces.length;
  // Faces sit along the bottom of the photo rather than in a strip of their
  // own, which made tiles with faces shorter than their neighbours and
  // threw every row out of line.
  const shownFaces = visibleFaces.slice(0, TILE_FACES);
  const facesHtml = faceCount
    ? `<span class="tile-faces">${
        shownFaces.map(({ f, fi }) =>
          `<span class="face-thumb${eyesShut(p, f) ? " shut" : ""}"><img loading="lazy" src="/face/${enc(p.rel_path)}?idx=${fi}" alt="" /></span>`
        ).join("")
      }${faceCount > TILE_FACES ? `<span class="face-more">+${faceCount - TILE_FACES}</span>` : ""}</span>`
    : "";
  // The frame is the photo's own rectangle inside the letterboxed cell (the
  // same aspect-ratio trick the box layer uses), so what is drawn on the photo
  // stays on it whatever its shape.
  const ar = p.geom ? `${p.geom.w}/${p.geom.h}` : (p.width && p.height ? `${p.width}/${p.height}` : "3/2");
  // What the app suggests, while nothing is decided: a word in its colour, whose
  // place the three buttons take on the tile the cursor is on.
  const hint = p.decision ? "" : p.auto_suggestion || "";
  tile.innerHTML = `
    <div class="tile-img" data-action="open">
      <img loading="lazy" src="${thumbUrl(p)}" alt="" />
      ${peakLayerHtml(p)}
      ${boxLayerHtml(p)}
      <span class="tile-frame" style="aspect-ratio:${ar}">
        ${shutFaces(p).length ? `<span class="tile-marks"><span class="eyes-badge" title="${escapeAttr(shutWords(p))}">${icon("blink")}</span></span>` : ""}
        ${p.type === "hdr" ? `<span class="hdr-tile-badge">HDR ${(p.members || []).length}</span>` : ""}
        ${facesHtml}
      </span>
      ${state.missing.has(p.rel_path) ? `<span class="missing-badge" title="${tr("Gone from disk: shown from its thumbnail")}">${tr("Original missing")}</span>` : ""}
      <input type="checkbox" class="tile-select"${state.selection.has(p.rel_path) ? " checked" : ""} title="${tr("Select (X)")}" aria-label="${tr("Select")}" />
    </div>
    <div class="tile-line"></div>
    <div class="tile-foot">
      <span class="tile-name" title="${escapeAttr(stem + (ext || ""))}">${escapeHtml(stem)}<i>${escapeHtml(ext || "")}</i></span>
      ${p.rating ? starsHtml(p.rating, "stars tile-stars") : ""}
      ${p.label ? `<span class="label-dot ${p.label}" title="${tr`${LABEL_NAMES[p.label]} label`}"></span>` : ""}
      <button class="tile-edit-btn${p.edit ? " edited" : ""}" data-action="edit" title="${p.edit ? tr("Edited. Open the edit (E)") : tr("Edit (E)")}" aria-label="${tr("Edit")}">${icon("pencil")}</button>
      ${hint ? `<span class="tile-hint ${hint}" title="${escapeAttr([tr`Suggested: ${AUTO_LABEL[hint].toLowerCase()}`, ...explainScores(p)].join(tr(". ")))}">${AUTO_LABEL[hint]}?</span>` : ""}
      <span class="tile-action-bar">${[["reject", tr("Reject"), "R", "close"], ["review", tr("Review"), "V", "maybe"], ["pick", tr("Pick"), "P", "check"]].map(([d, word, key, pic]) =>
        `<button class="btn-decision${p.decision === d ? " active" : hint === d ? " suggested" : ""}" data-decision="${d}" title="${word} (${key})" aria-label="${word}">${icon(pic)}<span class="word">${word}</span></button>`).join("")}</span>
    </div>`;
  tile.querySelector(".tile-img").addEventListener("click", () => openModal(absIdx));
  tile.querySelector(".tile-edit-btn").addEventListener("click", (e) => {
    e.stopPropagation();
    openEditModal(absIdx);
  });
  tile.querySelector(".tile-select").addEventListener("click", (e) => {
    e.stopPropagation();
    toggleSelect(absIdx, e.shiftKey);
  });
  tile.querySelectorAll(".btn-decision").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const wantDecision = btn.dataset.decision;
      const newDecision = p.decision === wantDecision ? null : wantDecision;
      decideAt(absIdx, newDecision);
    });
  });
  tile.dataset.idx = absIdx;
  return tile;
}

// Hovering a tile focuses it, but only when the pointer really moves. A page
// turn re-renders the tiles under a resting pointer and the browser reports it
// entering whichever tile landed there, which pulled the cursor off the photo
// the arrow key had just moved to (the 5th photo became the 6th). Closing the
// viewer or compare over a resting pointer does the same, so the position is
// the last one seen anywhere, not only over the grid.
let pointerBefore = null, pointerNow = null;

function bindGridHover() {
  const grid = $("#grid");
  document.addEventListener("pointermove", (e) => {
    pointerBefore = pointerNow;
    pointerNow = { x: e.clientX, y: e.clientY };
  }, true);
  grid.addEventListener("pointermove", (e) => {
    if (pointerBefore && pointerBefore.x === e.clientX && pointerBefore.y === e.clientY) return;
    const tile = e.target.closest(".tile");
    if (tile && tile.dataset.idx !== undefined) focusAt(Number(tile.dataset.idx), false);
  });
  // Scrolling builds the rows coming into view, once a frame.
  let frame = 0;
  grid.addEventListener("scroll", () => {
    if (frame) return;
    frame = requestAnimationFrame(() => { frame = 0; renderGrid(); renderHeader(); });
  });
  // A resized window resizes the rows; the cursor stays in view.
  new ResizeObserver(() => {
    if (!state.filteredPhotos.length) return;
    renderGrid();
    ensureVisible(state.cursorIdx);
    renderGrid();
    renderHeader();
  }).observe(grid);
}

function renderNextPreview() {
  const preview = $("#next-preview");
  if (state.pageSize !== 1 || state.filteredPhotos.length === 0) {
    preview.classList.add("hidden");
    return;
  }
  const next = state.filteredPhotos[state.cursorIdx + 1];
  if (!next) {
    preview.classList.add("hidden");
    return;
  }
  preview.classList.remove("hidden");
  $("#next-preview-img").src = thumbUrl(next);
  $("#next-preview-name").textContent = basename(next.rel_path);
}

// ---------- focus & paging ----------
// `scroll` is false for the mouse: hovering a tile half off the screen should
// not scroll the grid out from under it.
function focusAt(absIdx, scroll = true) {
  if (absIdx < 0 || absIdx >= state.filteredPhotos.length) return;
  state.cursorIdx = absIdx;
  if (scroll) ensureVisible(absIdx);
  renderMain();
}

// ---------- remembered view ----------
// A project reopens on the filter, layout and photo it was left on, in the
// viewer if that is where it was. Saved on the server per project: it is where
// you are in the work, so it should follow the project rather than the browser
// profile that happened to open it. The photo is kept as well as the page: with
// the Undecided filter every decision takes a photo out of the list, so the
// same page number soon points at different photos.
let viewRestored = false;
let viewSaveTimer = null;

function scheduleViewSave() {
  // Nothing is written until the saved view has been read and applied: the
  // renders that happen on the way there would otherwise file the defaults
  // over the very thing they are about to restore.
  if (!viewRestored) return;
  if (viewSaveTimer) clearTimeout(viewSaveTimer);
  viewSaveTimer = setTimeout(saveView, 500);
}

function viewPayload() {
  return {
    filter: state.filter,
    sort: state.sort,
    page_size: state.pageSize,
    page: pageIdx(),
    scene: state.selectedScene,
    photo: state.filteredPhotos[state.cursorIdx]?.rel_path ?? null,
    viewer: state.modal.open,
  };
}

async function saveView() {
  viewSaveTimer = null;
  const res = await fetch("/api/view", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(viewPayload()),
  });
  if (!res.ok) throw new Error(`view save failed: ${res.status}`);
}

// The save waits for a pause in the arrow keys, and leaving the project, or
// quitting, straight after the last one used to drop it.
async function flushViewSave() {
  if (!viewSaveTimer) return;
  clearTimeout(viewSaveTimer);
  await saveView();
}

// Closing the tab or the browser gives no time for a fetch to finish; a beacon
// is sent anyway.
window.addEventListener("pagehide", () => {
  if (!viewSaveTimer) return;
  clearTimeout(viewSaveTimer);
  viewSaveTimer = null;
  navigator.sendBeacon("/api/view", new Blob([JSON.stringify(viewPayload())], { type: "application/json" }));
});

// Applies what can be applied before the scene list is built, and hands the
// rest back for the caller to use once it is.
async function restoreView() {
  const res = await fetch("/api/view");
  if (!res.ok) throw new Error(`view load failed: ${res.status}`);
  const v = await res.json();
  if (v.filter) state.filter = v.filter;
  if (v.sort) state.sort = v.sort;
  if (v.page_size) state.pageSize = v.page_size;
  return v;
}

function syncViewControls() {
  $$(".filter").forEach((b) =>
    b.classList.toggle("active", b.dataset.filter === state.filter));
  $$("#cols-toggle .cols").forEach((b) =>
    b.classList.toggle("active", parseInt(b.dataset.cols, 10) === state.pageSize));
  syncSortControls();
}

// Sorting by people needs people: until faces are grouped it would be time
// order under another name.
function syncSortControls() {
  const people = state.peopleById.size > 0;
  $$("#sort-toggle .cols").forEach((b) => {
    b.classList.toggle("active", b.dataset.sort === state.sort);
    if (b.dataset.sort === "people") {
      b.disabled = !people;
      b.title = people ? tr("Photos of higher-priority people first, set in People")
        : tr("Group faces into people first");
    }
  });
}

// Land on a page directly, rather than stepping to it as gotoPage does.
function gotoPageIndex(page) {
  renderGrid();   // the rows must exist before they can be scrolled to
  const g = gridGeom();
  const top = Math.min(g.maxTop, Math.max(0, page * g.rows));
  $("#grid").scrollTop = top * g.step;
  state.cursorIdx = Math.min(state.filteredPhotos.length - 1, top * g.cols);
  renderMain();
}

// A screen on or back: the cursor lands on the first photo of the next
// screen, or the last of the previous one.
function gotoPage(delta) {
  const g = gridGeom(), now = topRow();
  const top = Math.min(g.maxTop, Math.max(0, now + delta * g.rows));
  if (top === now) return;
  $("#grid").scrollTop = top * g.step;
  const n = state.filteredPhotos.length;
  state.cursorIdx = delta > 0 ? Math.min(n - 1, top * g.cols) : Math.min(n - 1, (top + g.rows) * g.cols - 1);
  renderMain();
}

function tryAutoAdvance() {
  // Every photo on screen decided by mouse: on to the next screen.
  const visible = visiblePhotos();
  if (!visible.length || !visible.every((p) => p.decision != null)) return;
  if (topRow() < gridGeom().maxTop) gotoPage(+1);
}

// ---------- decisions ----------
// A decision shows at once and is saved behind, in the order made. Waiting
// for each save before moving on let a key pressed during it act on where the
// cursor had been: P, R, V typed quickly in the viewer left one decision, the
// last, on the first photo, with the cursor three photos on.
let decisionSaves = Promise.resolve();

function saveDecision(photo, decision) {
  decisionSaves = decisionSaves.then(async () => {
    const saved = await postDecision(photo.rel_path, decision);
    // A later decision on the same photo may already be showing; only the
    // time stamp of this one is the server's to set.
    if (photo.decision === saved.decision) photo.decided_at = saved.decided_at;
  }).catch(decisionSaveFailed);
  return decisionSaves;
}

// The screen and the project no longer agree about some photo: say so, and
// reload the project's own record rather than carry on over it.
async function saveFailed(what, err) {
  await tell(what, tr`${err.message}. The project is loaded again, to show what is saved.`);
  location.reload();
}
const decisionSaveFailed = (err) => saveFailed(tr("The decision was not saved"), err);

// `advance` is for the keyboard: the key acts on the highlighted photo and
// the cursor moves on to the next. A click on a tile's own button decides that
// tile and leaves the cursor alone.
function applyDecision(photo, decision) {
  photo.decision = decision;
  photo.decided_at = decision ? new Date().toISOString() : null;
  saveDecision(photo, decision);
}

function decideAt(absIdx, decision, { advance = false } = {}) {
  const photo = state.filteredPhotos[absIdx];
  if (!photo) return;
  applyDecision(photo, decision);
  recomputeFilter();
  renderSidebar();
  const n = state.filteredPhotos.length;
  const at = state.filteredPhotos.indexOf(photo);
  if (at === -1) {
    // It left the filter (Undecided, or Picks after a reject), so the photo
    // after it has moved up into its place: stay put, and that one is next.
    // Stepping on as well skipped a photo on every decision.
    state.cursorIdx = Math.max(0, Math.min(absIdx, n - 1));
  } else if (advance && decision !== null) {
    state.cursorIdx = Math.min(at + 1, n - 1);
  }
  showCursor();
  if (state.modal.open) {
    if (!n) { closeModal(); return; }
    state.modal.idx = state.cursorIdx;
    state.modal.compare = false;
    renderModal();
    scheduleViewSave();
  } else if (!advance) {
    tryAutoAdvance();
  }
}

// ---------- export picks ----------
// Tokens a file-name template can use, with what each turns into. The server
// checks the template too; this list is only what the chips offer.
const EXPORT_TOKENS = [
  ["name", tr("original name")], ["seq", "001, 002…"], ["date", tr("capture date")],
  ["time", tr("capture time")], ["scene", tr("scene")], ["project", tr("project")],
];
// Mirrors ExportSettings.max_mb's default: the size limit a first export gets.
const EXPORT_LIMIT_MB = 12;
const EXPORT_EXT = { jpeg: ".jpg", tiff: ".tif" };
const exportUi = { pollTimer: null, nameTimer: null };

// What goes out: from which scenes (all, the one open, or those ticked), and
// which of their photos. The target folder follows the choice until it is
// typed into or browsed to, then it is left alone.
const exportPick = { scope: "all", which: "picks", chosen: new Set(), targetTouched: false,
                     count: 0, versions: 0, dest: null, targets: null };

function exportScenes() {
  if (exportPick.scope === "this") return state.selectedScene ? [state.selectedScene] : [];
  if (exportPick.scope === "pick") return state.sceneOrder.filter((s) => exportPick.chosen.has(s));
  return null;
}

const exportKeeps = {
  picks: (p) => p.decision === "pick",
  kept: (p) => p.decision !== "reject",
  all: () => true,
};

function renderExportScope() {
  $$("#export-scope button").forEach((b) => b.classList.toggle("active", b.dataset.scope === exportPick.scope));
  $$("#export-which button").forEach((b) => b.classList.toggle("active", b.dataset.which === exportPick.which));
  $("#export-scope-this").textContent = state.selectedScene ? tr`This scene
    · ${sceneLabel(state.selectedScene)}` : tr("This scene");
  $("#export-scope-this").disabled = !state.selectedScene;
  const box = $("#export-scenes");
  box.classList.toggle("hidden", exportPick.scope !== "pick");
  if (exportPick.scope === "pick") {
    const keep = exportKeeps[exportPick.which];
    box.innerHTML = state.sceneOrder.map((s) => {
      const n = (state.byScene.get(s) || []).filter(keep).length;
      return `<label><input type="checkbox" data-scene="${escapeAttr(s)}"${exportPick.chosen.has(s) ? " checked" : ""} />`
        + `<span title="${escapeAttr(sceneLabel(s))}">${escapeHtml(sceneLabel(s))}</span><small>${n}</small></label>`;
    }).join("");
    box.querySelectorAll("[data-scene]").forEach((cb) => cb.addEventListener("change", () => {
      if (cb.checked) exportPick.chosen.add(cb.dataset.scene); else exportPick.chosen.delete(cb.dataset.scene);
      refreshExportPreview();
    }));
  }
}

async function refreshExportPreview() {
  const q = new URLSearchParams({ which: exportPick.which });
  const scenes = exportScenes();
  if (scenes) {
    if (!scenes.length) {
      $("#export-count").textContent = tr("no scenes chosen");
      $("#export-confirm").disabled = true;
      return null;
    }
    for (const s of scenes) q.append("scenes", s);
  }
  const res = await fetch("/api/export/picks/preview?" + q);
  if (!res.ok) throw new Error(`export preview failed: ${res.status}`);
  const info = await res.json();
  exportPick.count = info.count;
  exportPick.versions = info.versions;
  exportPick.targets = info.targets;
  showExportCount();
  // On opening the dialog the destination is not set yet: the saved settings
  // set it, and with it the field.
  if (!exportPick.targetTouched && exportPick.dest) $("#export-target").value = info.targets[exportPick.dest];
  $("#export-confirm").disabled = info.count === 0;
  return info;
}

async function openExportModal() {
  exportPick.targetTouched = false;
  exportPick.dest = null;
  if (exportPick.scope === "this" && !state.selectedScene) exportPick.scope = "all";
  renderExportScope();
  const info = await refreshExportPreview();
  setOptionCardValue("#export-mode-cards", "folder");
  if (info) applyExportSettings(info.settings);
  $("#export-status").textContent = "";
  $("#export-progress").classList.add("hidden");
  setBtnLabel($("#export-cancel"), tr("Cancel"));
  $("#export-modal").classList.remove("hidden");
  // An export started earlier may still be running, if the dialog was closed
  // on it; show that rather than a fresh form.
  const st = await (await fetch("/api/export/status")).json();
  if (st.running) followExport();
}

// How many files go out: the photos, and with Versions ticked their saved
// slots (only those that differ from the photo's own edit and from each other).
function showExportCount() {
  const n = exportPick.count, v = exportPick.versions;
  const on = $("#export-versions").checked;
  $("#export-count").textContent = plural(n, "photo") + (on && v ? tr` and ${plural(v, "version")}` : "");
  $("#export-versions-note").textContent = !v ? tr("None of these photos has a saved slot.")
    : tr`${plural(v, "slot")} saved in these photos. Each is named after its photo and the slot's name, as
      a0_bw.jpg, or its number, as a0_slot2.jpg.`;
}

function closeExportModal() {
  $("#export-modal").classList.add("hidden");
}

function applyExportSettings(st) {
  setExportDest(st.destination);
  $$("#export-format button").forEach((b) =>
    b.classList.toggle("active", b.dataset.format === st.format));
  $("#export-quality").value = st.quality;
  $("#export-limit-on").checked = st.max_mb != null;
  $("#export-limit").value = st.max_mb ?? EXPORT_LIMIT_MB;
  const size = st.long_edge == null ? "" : String(st.long_edge);
  const preset = [...$("#export-size").options].some((o) => o.value === size);
  $("#export-size").value = preset ? size : "custom";
  $("#export-size-custom").value = preset ? "" : size;
  $("#export-name").value = st.name_template;
  $("#export-metadata").value = st.metadata;
  $("#export-versions").checked = !!st.versions;
  showExportCount();
  syncExportForm();
  previewExportName();
  paintSliders($("#export-modal"));
}

function exportFormat() {
  return $("#export-format button.active")?.dataset.format || "jpeg";
}

// Downloads, or the photo folder's Exports/. Choosing one puts its dated
// folder in the field; a folder typed or browsed to instead is used as it is.
function setExportDest(dest) {
  exportPick.dest = dest;
  exportPick.targetTouched = false;
  $$("#export-dest button").forEach((b) => b.classList.toggle("active", b.dataset.dest === dest));
  if (exportPick.targets) $("#export-target").value = exportPick.targets[dest];
  $("#export-dest-note").textContent = dest === "photos"
    ? tr("In Exports inside the photo folder. Projects leave an export there out when they scan, so it never comes back in as photos.")
    : "";
}

function syncExportForm() {
  const fmt = exportFormat();
  $("#export-quality-row").classList.toggle("hidden", fmt !== "jpeg");
  $("#export-quality-val").textContent = $("#export-quality").value;
  // A TIFF is uncompressed: its size is its pixels', with no quality to give.
  $("#export-limit-row").classList.toggle("hidden", fmt !== "jpeg");
  $("#export-limit").disabled = !$("#export-limit-on").checked;
  $("#export-format-note").textContent = fmt === "tiff"
    ? tr("Lossless and uncompressed, for printing and further editing: about 70 MB for 24 megapixels.")
    : "";
  $("#export-size-custom").classList.toggle("hidden", $("#export-size").value !== "custom");
}

// The settings as the server wants them, or a string saying what is wrong.
function readExportSettings() {
  let longEdge = null;
  const size = $("#export-size").value;
  if (size === "custom") {
    longEdge = parseInt($("#export-size-custom").value, 10);
    if (!(longEdge >= 64 && longEdge <= 20000)) return tr("Enter a long edge between 64 and 20000 px.");
  } else if (size) {
    longEdge = parseInt(size, 10);
  }
  let maxMb = null;
  if ($("#export-limit-on").checked) {
    maxMb = parseFloat($("#export-limit").value);
    if (!(maxMb > 0)) return tr("Enter a file size above 0 MB, or untick it.");
  }
  return {
    format: exportFormat(),
    quality: parseInt($("#export-quality").value, 10),
    max_mb: maxMb,
    long_edge: longEdge,
    metadata: $("#export-metadata").value,
    name_template: $("#export-name").value,
    versions: $("#export-versions").checked,
    destination: exportPick.dest || "downloads",
  };
}

// Show what the template names the first pick, after a pause in typing.
function previewExportName() {
  clearTimeout(exportUi.nameTimer);
  exportUi.nameTimer = setTimeout(async () => {
    const out = $("#export-name-example");
    const res = await fetch("/api/export/name-preview", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ template: $("#export-name").value }),
    });
    const d = await res.json();
    out.classList.toggle("error", !res.ok);
    if (!res.ok) { out.textContent = trs(d.detail) || tr("Invalid file name."); return; }
    out.textContent = d.example ? tr`e.g. ${d.example}${EXPORT_EXT[exportFormat()]}` : "";
  }, 250);
}

function insertExportToken(token) {
  const input = $("#export-name");
  const at = input.selectionStart ?? input.value.length;
  const end = input.selectionEnd ?? at;
  const text = `{${token}}`;
  input.value = input.value.slice(0, at) + text + input.value.slice(end);
  input.focus();
  input.setSelectionRange(at + text.length, at + text.length);
  previewExportName();
}

function bindExportForm() {
  $("#export-tokens").innerHTML = EXPORT_TOKENS.map(([t, what]) =>
    `<button type="button" data-token="${t}" title="${escapeHtml(what)}">{${t}}</button>`).join("");
  $$("#export-tokens button").forEach((b) =>
    b.addEventListener("click", () => insertExportToken(b.dataset.token)));
  $$("#export-format button").forEach((b) => b.addEventListener("click", () => {
    $$("#export-format button").forEach((o) => o.classList.toggle("active", o === b));
    syncExportForm();
    previewExportName();
  }));
  $("#export-quality").addEventListener("input", syncExportForm);
  $("#export-limit-on").addEventListener("change", () => {
    syncExportForm();
    if ($("#export-limit-on").checked) $("#export-limit").focus();
  });
  $("#export-size").addEventListener("change", () => {
    syncExportForm();
    if ($("#export-size").value === "custom") $("#export-size-custom").focus();
  });
  $("#export-name").addEventListener("input", previewExportName);
  $("#export-versions").addEventListener("change", showExportCount);
  $$("#export-dest button").forEach((b) => b.addEventListener("click", () => setExportDest(b.dataset.dest)));
}

async function confirmExport() {
  const target = $("#export-target").value.trim();
  if (!target) { $("#export-status").textContent = tr("Choose a target folder."); return; }
  const settings = readExportSettings();
  if (typeof settings === "string") { $("#export-status").textContent = settings; return; }
  const mode = getOptionCardValue("#export-mode-cards") || "folder";
  $("#export-confirm").disabled = true;
  const res = await fetch("/api/export/picks", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ target_dir: target, mode, settings, scenes: exportScenes(), which: exportPick.which }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    $("#export-confirm").disabled = false;
    // A photo's edit needs a model that is not here: with it, the export goes on.
    if (err.model && (await needModel(err.model))) return confirmExport();
    $("#export-status").textContent = tr`Failed: ${errText(err, res)}`;
    return;
  }
  followExport();
}

// The Cancel button stops a running export, and closes the dialog otherwise.
async function exportCancelOrClose() {
  const st = await (await fetch("/api/export/status")).json();
  if (!st.running) { closeExportModal(); return; }
  setBtnLabel($("#export-cancel"), tr("Stopping…"));
  await fetch("/api/export/cancel", { method: "POST" });
}

// Poll a running export into the progress bar. Closing the dialog does not
// stop it; the toast says when it is done.
function followExport() {
  $("#export-progress").classList.remove("hidden");
  $("#export-status").textContent = "";
  $("#export-confirm").disabled = true;
  setBtnLabel($("#export-cancel"), tr("Stop"));
  clearInterval(exportUi.pollTimer);
  const tick = async () => {
    const st = await (await fetch("/api/export/status")).json();
    const pct = st.total ? (100 * st.idx) / st.total : 0;
    $("#export-bar-fill").style.width = pct.toFixed(1) + "%";
    $("#export-progress-text").textContent =
      tr`${st.idx} of ${st.total}` + (st.current ? ` · ${basename(st.current)}` : "");
    if (st.running) return;
    clearInterval(exportUi.pollTimer);
    exportUi.pollTimer = null;
    finishExport(st);
  };
  tick();
  exportUi.pollTimer = setInterval(tick, 400);
}

function finishExport(st) {
  $("#export-progress").classList.add("hidden");
  $("#export-confirm").disabled = false;
  setBtnLabel($("#export-cancel"), tr("Close"));
  const status = $("#export-status");
  if (st.error) {
    status.textContent = tr`Export failed: ${trs(st.error)}`;
    return;
  }
  const r = st.result;
  const photos = plural(r.copied, "photo");
  const all = `<b>${photos}</b>` + (r.versions ? tr` and <b>${plural(r.versions, "version")}</b>` : "");
  let html = `${icon("check")} ${r.cancelled ? tr`Stopped after ${all}, exported to:` : tr`Exported ${all} to:`}<br>`
    + `<code>${escapeHtml(r.target_dir)}</code>`;
  if (r.skipped) html += tr`<br>Skipped ${r.skipped} (missing source).`;
  if (r.lowered) {
    html += tr`<br>${plural(r.lowered, "file")} at a lower quality to stay under ${r.max_mb} MB (the
      lowest ${r.lowest_quality}).`;
  }
  if (r.too_large.length) {
    html += tr`<br><b>Not exported</b>, over ${r.max_mb} MB even at the lowest
      quality: ${escapeHtml(r.too_large.map(basename).join(tr(", ")))}. A smaller Size lets them fit.`;
  }
  if (r.per_combo && Object.keys(r.per_combo).length) {
    const sorted = Object.entries(r.per_combo).sort((a, b) => b[1] - a[1]);
    html += `<br><span class="combo-summary">${sorted.map(([k, v]) => `${escapeHtml(k)}: ${v}`).join(" · ")}</span>`;
  }
  status.innerHTML = html;
  if ($("#export-modal").classList.contains("hidden")) {
    showDownloadToast(r.cancelled ? tr`Stopped after ${photos}` : tr`Exported ${photos}`, r.target_dir);
  }
}

// ---------- bulk actions ----------
// Many photos decided in one go: shown at once, saved in turn with the single
// decisions so that neither lands over the other, and offered back in the
// undo toast as each photo was, not all as one.
function decideMany(photos, decision, msg) {
  const before = photos.map((p) => ({ rel_path: p.rel_path, decision: p.decision ?? null,
                                      decided_at: p.decided_at ?? null }));
  const stamp = decision ? new Date().toISOString() : null;
  for (const p of photos) {
    p.decision = decision;
    p.decided_at = stamp;
  }
  const relPaths = photos.map((p) => p.rel_path);
  decisionSaves = decisionSaves.then(async () => {
    const saved = await postJSON("/api/decide/bulk", { rel_paths: relPaths, decision });
    for (const p of photos) if (p.decision === decision) p.decided_at = saved.decided_at;
  }).catch(decisionSaveFailed);
  recomputeFilter();
  renderSidebar();
  renderMain();
  showUndoToast(msg, () => restoreDecisions(before));
}

const DECIDED_AS = {
  pick: (n) => tr`Picked ${n}.`,
  review: (n) => tr`Marked ${n} for review.`,
  reject: (n) => tr`Rejected ${n}.`,
};

// With photos selected, a decision key decides all of them, as in Lightroom:
// with Rejects shown, select all and U takes every reject back. Photos the
// filter has since hidden are decided too; the selection bar counts them.
function decideSelection(decision) {
  const photos = state.photos.filter((p) => state.selection.has(p.rel_path));
  if (!photos.length) return;
  const n = plural(photos.length, "photo");
  decideMany(photos, decision, decision ? DECIDED_AS[decision](n) : tr`Cleared the decision of ${n}.`);
}

async function rejectUndecidedInScene() {
  if (!state.selectedScene) return;
  const photos = state.byScene.get(state.selectedScene) || [];
  const targets = photos.filter((p) => p.decision == null);
  if (!targets.length) return;
  const scene = sceneLabel(state.selectedScene);
  if (!(await sure(tr`Reject ${plural(targets.length, "undecided photo")}?`,
      tr`Everything still undecided in ${scene}. ${MOD_KEY}Z takes it back.`, tr("Reject")))) return;
  decideMany(targets, "reject", tr`Rejected ${plural(targets.length, "undecided photo")} in ${scene}.`);
}

// ---------- undo toast ----------
// `undo`: what puts the last bulk change back, each photo as it was.
const undoToast = { undo: null, timer: null };

function showUndoToast(msg, undo) {
  if (undoToast.timer) clearTimeout(undoToast.timer);
  undoToast.undo = undo;
  $("#undo-toast-btn").classList.toggle("hidden", !undo);
  $("#undo-toast-msg").textContent = msg;
  $("#undo-toast").classList.remove("hidden");
  undoToast.timer = setTimeout(hideUndoToast, 12000);
}

function hideUndoToast() {
  $("#undo-toast").classList.add("hidden");
  undoToast.undo = null;
  if (undoToast.timer) {
    clearTimeout(undoToast.timer);
    undoToast.timer = null;
  }
}

function performUndo() {
  const undo = undoToast.undo;
  if (!undo) return;
  hideUndoToast();
  undo();
}

// `before`: each photo's decision and its time stamp before the change.
function restoreDecisions(before) {
  const byRel = new Map(state.photos.map((p) => [p.rel_path, p]));
  for (const b of before) {
    const photo = byRel.get(b.rel_path);
    photo.decision = b.decision;
    photo.decided_at = b.decided_at;
  }
  decisionSaves = decisionSaves.then(() => postJSON("/api/decide/restore", { decisions: before }))
    .catch(decisionSaveFailed);
  recomputeFilter();
  renderSidebar();
  renderMain();
}

// ---------- HDR brackets modal ----------
const hdrEdit = { groups: [], selected: new Set(), sceneOf: new Map(), origKey: "" };

function hdrGroupsKey(groups) {
  return groups.map((g) => g.slice().sort().join("|")).sort().join("¶");
}

function openHdrModal() {
  // Working copy of the current grouping; edits apply on "Apply".
  hdrEdit.groups = state.brackets.map((b) => b.members.slice());
  hdrEdit.selected = new Set();
  hdrEdit.origKey = hdrGroupsKey(hdrEdit.groups);
  // Scene of every source frame: standalone photos + bracket members.
  hdrEdit.sceneOf = new Map();
  for (const p of state.photos) {
    if (p.type !== "hdr") hdrEdit.sceneOf.set(p.rel_path, p.scene);
  }
  for (const b of state.brackets) {
    for (const m of b.members) hdrEdit.sceneOf.set(m, b.scene);
  }
  $("#hdr-modal").classList.remove("hidden");
  renderHdrModal();
}

function closeHdrModal() {
  $("#hdr-modal").classList.add("hidden");
}

function updateHdrToolbar() {
  const sel = hdrEdit.selected;
  $("#hdr-selcount").textContent = tr`${sel.size} selected`;
  $("#hdr-group").disabled = sel.size < 3 || sel.size > 9;
  const anyGrouped = [...sel].some(
    (m) => hdrEdit.groups.some((g) => g.includes(m)));
  $("#hdr-ungroup").disabled = !anyGrouped;
  const changed = hdrGroupsKey(hdrEdit.groups) !== hdrEdit.origKey;
  $("#hdr-apply").disabled = !changed;
  $("#hdr-status").textContent = changed ? tr("Changes not applied yet.") : "";
}

function hdrToggleSelect(relPath) {
  if (hdrEdit.selected.has(relPath)) hdrEdit.selected.delete(relPath);
  else hdrEdit.selected.add(relPath);
  // Light update: re-rendering would collapse expanded scene sections.
  const on = hdrEdit.selected.has(relPath);
  $$(`.hdr-thumb`).forEach((d) => {
    if (d.dataset.rel === relPath) d.classList.toggle("selected", on);
  });
  updateHdrToolbar();
}

function hdrGroupSelected() {
  const picked = [...hdrEdit.selected];
  if (picked.length < 3 || picked.length > 9) return;
  // Pull the picked frames out of any existing group, drop groups now < 3.
  hdrEdit.groups = hdrEdit.groups
    .map((g) => g.filter((m) => !hdrEdit.selected.has(m)))
    .filter((g) => g.length >= 3);
  hdrEdit.groups.push(picked);
  hdrEdit.selected.clear();
  renderHdrModal();
}

function hdrUngroupSelected() {
  if (!hdrEdit.selected.size) return;
  hdrEdit.groups = hdrEdit.groups
    .map((g) => g.filter((m) => !hdrEdit.selected.has(m)))
    .filter((g) => g.length >= 3);
  hdrEdit.selected.clear();
  renderHdrModal();
}

function hdrDissolve(idx) {
  hdrEdit.groups.splice(idx, 1);
  renderHdrModal();
}

function buildHdrThumb(relPath) {
  const div = document.createElement("div");
  div.className = "hdr-thumb" + (hdrEdit.selected.has(relPath) ? " selected" : "");
  div.dataset.rel = relPath;
  div.innerHTML =
    `<img loading="lazy" src="/thumb/${enc(relPath)}" alt="" />` +
    `<span class="hdr-thumb-name">${escapeHtml(basename(relPath))}</span>`;
  div.addEventListener("click", () => hdrToggleSelect(relPath));
  return div;
}

function buildBracketCard(members, idx) {
  const card = document.createElement("div");
  card.className = "bracket-card";

  const head = document.createElement("div");
  head.className = "bracket-head";
  head.innerHTML = `<span class="bracket-title">${tr`Bracket · ${members.length} frames`}</span>`;
  const dissolve = document.createElement("button");
  dissolve.type = "button";
  dissolve.className = "bracket-dissolve";
  dissolve.textContent = tr("Dissolve");
  dissolve.addEventListener("click", () => hdrDissolve(idx));
  head.appendChild(dissolve);
  card.appendChild(head);

  const row = document.createElement("div");
  row.className = "hdr-thumbs";
  // A group identical to a saved bracket already has a merged result to show.
  const key = members.slice().sort().join("|");
  const saved = state.brackets.find(
    (b) => b.members.slice().sort().join("|") === key);
  const result = document.createElement("div");
  if (saved) {
    result.className = "hdr-thumb merged";
    result.innerHTML =
      `<img loading="lazy" src="/thumb/${enc(saved.merged)}" alt="" />` +
      `<span class="hdr-thumb-name">${tr("merged result")}</span>`;
  } else {
    result.className = "hdr-thumb pending";
    result.innerHTML = `<span>${tr("merges<br>on Apply")}</span>`;
  }
  row.appendChild(result);
  members.forEach((m) => row.appendChild(buildHdrThumb(m)));
  card.appendChild(row);
  return card;
}

function renderHdrModal() {
  const content = $("#hdr-content");
  content.innerHTML = "";

  const grouped = new Set();
  hdrEdit.groups.forEach((g) => g.forEach((m) => grouped.add(m)));

  if (hdrEdit.groups.length) {
    const sec = document.createElement("div");
    sec.className = "hdr-section";
    sec.innerHTML = `<h3>${tr`Brackets · ${hdrEdit.groups.length}`}</h3>`;
    hdrEdit.groups.forEach((g, idx) => sec.appendChild(buildBracketCard(g, idx)));
    content.appendChild(sec);
  }

  const ungrouped = [...hdrEdit.sceneOf.keys()].filter((m) => !grouped.has(m));
  const byScene = new Map();
  for (const m of ungrouped.sort()) {
    const s = hdrEdit.sceneOf.get(m) || "(none)";
    if (!byScene.has(s)) byScene.set(s, []);
    byScene.get(s).push(m);
  }
  const sec = document.createElement("div");
  sec.className = "hdr-section";
  sec.innerHTML = `<h3>${tr`Ungrouped photos · ${ungrouped.length}`}</h3>`;
  if (!ungrouped.length) {
    const empty = document.createElement("div");
    empty.className = "hdr-empty";
    empty.textContent = tr("Every photo is in a bracket.");
    sec.appendChild(empty);
  }
  for (const [scene, members] of byScene) {
    const det = document.createElement("details");
    det.className = "hdr-scene";
    const sum = document.createElement("summary");
    sum.textContent = `${sceneLabel(scene)} · ${members.length}`;
    det.appendChild(sum);
    const body = document.createElement("div");
    body.className = "hdr-thumbs";
    det.appendChild(body);
    // Populate lazily on first expand so a big library stays responsive.
    det.addEventListener("toggle", () => {
      if (det.open && !body.childElementCount) {
        members.forEach((m) => body.appendChild(buildHdrThumb(m)));
      }
    });
    sec.appendChild(det);
  }
  content.appendChild(sec);
  updateHdrToolbar();
}

async function applyHdr() {
  const frames = hdrEdit.groups.reduce((n, g) => n + g.length, 0);
  const what = hdrEdit.groups.length
    ? tr`${plural(hdrEdit.groups.length, "bracket")} from ${plural(frames, "frame")}. Every photo is scored again.`
    : tr("No brackets: every frame is a photo of its own. Every photo is scored again.");
  if (!(await sure(tr("Merge these brackets?"), what, tr("Apply and re-score")))) return;
  const res = await fetch("/api/score", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ with_faces: false, bracket_groups: hdrEdit.groups }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    $("#hdr-status").textContent = tr`Failed: ${errText(err, res)}`;
    return;
  }
  closeHdrModal();
  $("#score-title").textContent = tr("Merging & re-scoring…");
  $("#score-progress").classList.remove("hidden");
  $("#score-bar-fill").style.width = "0%";
  $("#score-progress-text").textContent = tr("starting…");
  $("#score-current").textContent = "";
  pollScoreStatus();
}

// ---------- HDR look tuner ----------
const lookEdit = { look: {}, bracketIdx: 0, objUrl: null, timer: null };

function openLookModal() {
  if (!state.brackets.length) {
    tell(tr("No HDR brackets yet"), tr("Re-score the photos first: brackets are found and merged then."));
    return;
  }
  lookEdit.look = { ...LOOK_DEFAULT, ...(state.hdrLook || {}) };
  lookEdit.bracketIdx = 0;
  $$("#hdr-look-modal input[type=range]").forEach((sl) => {
    sl.value = lookEdit.look[sl.dataset.look];
  });
  syncLookValues();
  paintSliders($("#hdr-look-modal"));
  $("#hdr-look-status").textContent = "";
  $("#hdr-look-modal").classList.remove("hidden");
  fetchLookPreview(true);
}

function closeLookModal() {
  $("#hdr-look-modal").classList.add("hidden");
  if (lookEdit.objUrl) { URL.revokeObjectURL(lookEdit.objUrl); lookEdit.objUrl = null; }
  if (lookEdit.timer) { clearTimeout(lookEdit.timer); lookEdit.timer = null; }
}

function syncLookValues() {
  $$("#hdr-look-modal .look-val").forEach((el) => {
    el.textContent = Number(lookEdit.look[el.dataset.val]).toFixed(2);
  });
}

function lookBracketNav(delta) {
  const n = state.brackets.length;
  if (!n) return;
  lookEdit.bracketIdx = (lookEdit.bracketIdx + delta + n) % n;
  fetchLookPreview(true);
}

function fetchLookPreview(immediate) {
  if (lookEdit.timer) { clearTimeout(lookEdit.timer); lookEdit.timer = null; }
  const go = async () => {
    const b = state.brackets[lookEdit.bracketIdx];
    if (!b) return;
    $("#hdr-look-which").textContent =
      tr`bracket ${lookEdit.bracketIdx + 1} / ${state.brackets.length}`;
    $("#hdr-look-status").textContent = tr("rendering…");
    try {
      const res = await fetch("/api/hdr/preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ members: b.members, look: lookEdit.look }),
      });
      if (!res.ok) { $("#hdr-look-status").textContent = tr("preview failed"); return; }
      const blob = await res.blob();
      if (lookEdit.objUrl) URL.revokeObjectURL(lookEdit.objUrl);
      lookEdit.objUrl = URL.createObjectURL(blob);
      $("#hdr-look-img").src = lookEdit.objUrl;
      $("#hdr-look-status").textContent = "";
    } catch {
      $("#hdr-look-status").textContent = tr("preview error");
    }
  };
  if (immediate) go();
  else lookEdit.timer = setTimeout(go, 130);
}

function resetLook() {
  lookEdit.look = { ...LOOK_DEFAULT };
  $$("#hdr-look-modal input[type=range]").forEach((sl) => {
    sl.value = lookEdit.look[sl.dataset.look];
  });
  syncLookValues();
  fetchLookPreview(true);
}

async function applyLook() {
  if (!(await sure(tr("Use this look for every HDR photo?"), tr("The brackets are merged again and every photo is scored again."),
      tr("Apply and re-score")))) return;
  const res = await fetch("/api/score", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ with_faces: false, hdr_look: lookEdit.look }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    $("#hdr-look-status").textContent = tr`Failed: ${errText(err, res)}`;
    return;
  }
  closeLookModal();
  closeHdrModal();
  $("#score-title").textContent = tr("Applying look & re-scoring…");
  $("#score-progress").classList.remove("hidden");
  $("#score-bar-fill").style.width = "0%";
  $("#score-progress-text").textContent = tr("starting…");
  $("#score-current").textContent = "";
  pollScoreStatus();
}

// ---------- editor ----------
const editSession = {
  idx: 0, relPath: null, edit: null, baseline: null,
  objUrl: null, origUrl: null, timer: null, comparing: false, built: false,
  // Local adjustments: which mask the sliders drive (-1 = global), which of
  // its shapes the handles and the brush act on (-1 = its own, else a part),
  // which create tool is armed, the brush settings, and the in-flight drag.
  activeMask: -1, activePart: -1, tool: null, tab: "adjust", showMask: false, tintLent: false, showRepairs: true, showFaces: true, drag: null, hover: null,
  brush: { size: 60, erase: false },
  objectTake: false,         // what a click on an object says: this belongs, or this does not
  // Zoom: 0 = fit the whole frame (rendered from the cached preview), anything
  // else = that many CSS pixels per original image pixel, rendered from the
  // full-resolution original through the server's ROI path.
  view: { zoom: 0, cx: 0.5, cy: 0.5 },
  natural: { w: 0, h: 0 },   // the photo's real pixel size, from the db
  // The frame *after* straightening and cropping: what every overlay and the
  // 1:1 view measure against. Starts at the photo's own size (correct whenever
  // the geometry is neutral) and is corrected by each render's X-Frame-Size.
  frame: { w: 0, h: 0 },
  // The straightened frame *before* cropping. A crop box's coordinates are
  // fractions of this, so it stays the reference whether the tool is armed (when
  // it is also what is on screen) or not (when `frame` is the cropped result).
  cropFrame: { w: 0, h: 0 },
  cropAspect: "free",
  // This photo's stashes, as the server stores them: EDIT_SLOTS entries, each
  // either null or {edit, saved_at, name}. `slotEdits` is the same list in
  // working form, and `slotMark` is the one the working edit matches right now.
  slots: [], slotEdits: [], slotMark: -1, slotTouch: -1,
  // Original frame -> displayed frame, as six numbers from the server. Identity
  // until a crop or a straighten makes the two differ.
  maskXform: null,
};

// ---------- tone curve ----------
// One widget, drawn in the editor's Tone curve panel and in Quick edit. The
// master curve is drawn as it lands: after the levels (Black point, White
// point, Gamma), as editing._tone_lut applies them, so the line is the
// response of the three and the curve together. Its points sit where they act
// on that line. The levels are handles of the same curve: the end points slide
// sideways to the black and white points, and the triangles under the plot
// are the three, as in Levels; each moves its slider, and a slider moves them.
const CURVE_MAX = 6;         // max control points (keeps it approachable)
const CURVE_PAD = 8;
const CURVE_STRIP = 14;      // under the plot, for the levels triangles
const LEVELS_KEYS = ["black_point", "white_point", "gamma"];
const LEVELS_NONE = { bp: 0, wp: 0, g: 1 };
const curveState = { channel: "curve" };

// The levels of an edit, in the curve's [0, 1]: the two points as fractions of
// 255 levels, and the power the midtones are raised to.
function levelsOf(e) {
  return { bp: (Number(e.black_point) || 0) / 255, wp: (Number(e.white_point) || 0) / 255,
           g: 2 ** (-(Number(e.gamma) || 0) / 100) };
}
function levelsAt(L, x) {
  const t = Math.min(1, Math.max(0, (x - L.bp) / (1 - L.wp - L.bp)));
  return t ** L.g;
}
function levelsFrom(L, u) { return L.bp + (1 - L.wp - L.bp) * Math.max(0, u) ** (1 / L.g); }
const clampLevel = (v) => Math.min(100, Math.max(0, Math.round(v)));

// opts: edit() the object holding the curves and the levels; channel() the
// curve key shown; faint() the other curves drawn thin, as [{pts, colour}];
// colour() the active curve's; change(live, levels) after the user moved
// something (live while dragging; levels when a levels value moved).
function makeCurve(cv, opts) {
  const w = { cv, cssW: 0, cssH: 0, drag: null };
  const master = () => opts.channel() === "curve";
  const levels = () => (master() ? levelsOf(opts.edit()) : LEVELS_NONE);
  const pts = () => opts.edit()[opts.channel()];
  const plotH = () => w.cssH - 2 * CURVE_PAD - CURVE_STRIP;
  const plotW = () => w.cssW - 2 * CURVE_PAD;
  const toPx = (x, y) => [CURVE_PAD + x * plotW(), CURVE_PAD + (1 - y) * plotH()];
  function fit() {
    const cw = cv.clientWidth, ch = cv.clientHeight;
    if (!cw || !ch || (cw === w.cssW && ch === w.cssH)) return !!cw;
    const dpr = window.devicePixelRatio || 1;
    w.cssW = cw; w.cssH = ch;
    cv.width = Math.round(cw * dpr); cv.height = Math.round(ch * dpr);
    cv.getContext("2d").setTransform(dpr, 0, 0, dpr, 0, 0);
    return true;
  }
  function at(e) {
    const rect = cv.getBoundingClientRect();
    const px = (e.clientX - rect.left) / rect.width * w.cssW, py = (e.clientY - rect.top) / rect.height * w.cssH;
    return { px, py, x: Math.min(1, Math.max(0, (px - CURVE_PAD) / plotW())),
             y: Math.min(1, Math.max(0, 1 - (py - CURVE_PAD) / plotH())) };
  }
  // Where each point is drawn: its input after the levels.
  const shown = (L) => pts().map(([u, v]) => [levelsFrom(L, u), v]);
  const handles = (L) => [["bp", L.bp], ["gamma", levelsFrom(L, 0.5)], ["wp", 1 - L.wp]];
  function hit(px, py) {
    const L = levels();
    if (master() && py > CURVE_PAD + plotH() + 2) {
      let best = null, bd = 9;
      for (const [kind, x] of handles(L)) {
        const d = Math.abs(px - toPx(x, 0)[0]);
        if (d <= bd) { best = { kind }; bd = d; }
      }
      return best;
    }
    const s = shown(L);
    for (let i = 0; i < s.length; i++) {
      const [hx, hy] = toPx(s[i][0], s[i][1]);
      if (Math.hypot(px - hx, py - hy) <= 10) return { kind: "point", i };
    }
    return null;
  }
  function draw() {
    if (!fit() || !opts.edit()) return;
    const ctx = cv.getContext("2d"), W = w.cssW, H = w.cssH, pw = plotW(), ph = plotH();
    ctx.clearRect(0, 0, W, H);
    ctx.strokeStyle = "rgba(255,255,255,0.08)"; ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const gx = CURVE_PAD + pw * i / 4, gy = CURVE_PAD + ph * i / 4;
      ctx.beginPath(); ctx.moveTo(gx, CURVE_PAD); ctx.lineTo(gx, CURVE_PAD + ph); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(CURVE_PAD, gy); ctx.lineTo(CURVE_PAD + pw, gy); ctx.stroke();
    }
    ctx.strokeStyle = "rgba(255,255,255,0.16)";
    ctx.beginPath(); ctx.moveTo(...toPx(0, 0)); ctx.lineTo(...toPx(1, 1)); ctx.stroke();
    const N = 128, xs = [];
    for (let i = 0; i <= N; i++) xs.push(i / N);
    const trace = (p, L, colour, width, alpha) => {
      const ys = pchipEval(p, xs.map((x) => levelsAt(L, x)));
      ctx.save();
      ctx.globalAlpha = alpha; ctx.strokeStyle = colour; ctx.lineWidth = width; ctx.beginPath();
      xs.forEach((x, i) => { const [qx, qy] = toPx(x, ys[i]); i ? ctx.lineTo(qx, qy) : ctx.moveTo(qx, qy); });
      ctx.stroke(); ctx.restore();
    };
    // The other channels stay on screen, thin and faint. Four curves that each
    // hide the other three would make a split tone impossible to reason about.
    for (const f of opts.faint()) trace(f.pts, LEVELS_NONE, f.colour, 1, 0.4);
    const L = levels(), colour = opts.colour();
    trace(pts(), L, colour, 2, 1);
    ctx.fillStyle = colour;
    for (const [x, y] of shown(L)) { const [qx, qy] = toPx(x, y); ctx.beginPath(); ctx.arc(qx, qy, 4, 0, 7); ctx.fill(); }
    if (!master()) return;
    // The levels strip: a ramp, and the three triangles on it.
    const y0 = CURVE_PAD + ph + 4;
    const ramp = ctx.createLinearGradient(CURVE_PAD, 0, CURVE_PAD + pw, 0);
    ramp.addColorStop(0, "#000"); ramp.addColorStop(1, "#fff");
    ctx.save(); ctx.globalAlpha = 0.35; ctx.fillStyle = ramp;
    ctx.fillRect(CURVE_PAD, y0, pw, 2); ctx.restore();
    const fills = { bp: "#000", gamma: "#808080", wp: "#fff" };
    for (const [kind, x] of handles(L)) {
      const [qx] = toPx(x, 0);
      ctx.beginPath(); ctx.moveTo(qx, y0); ctx.lineTo(qx - 5, y0 + 8); ctx.lineTo(qx + 5, y0 + 8); ctx.closePath();
      ctx.fillStyle = fills[kind]; ctx.fill();
      ctx.strokeStyle = w.drag && w.drag.kind === kind ? colour : "rgba(255,255,255,0.7)";
      ctx.lineWidth = 1; ctx.stroke();
    }
  }
  // A move of `kind` to (x, y): which values it sets. True when a level moved.
  function move(kind, i, x, y) {
    const e = opts.edit(), p = pts(), L = levels();
    if (kind === "bp") { e.black_point = clampLevel(x * 255); return true; }
    if (kind === "wp") { e.white_point = clampLevel((1 - x) * 255); return true; }
    if (kind === "gamma") {
      // Where 0.5 comes from, as a fraction of the levelled range, is 0.5^(1/g);
      // the ends of the slider (g of 2 and 0.5) bound it.
      const r = Math.min(0.5 ** 0.5, Math.max(0.25, (x - L.bp) / (1 - L.wp - L.bp)));
      e.gamma = Math.max(-100, Math.min(100, Math.round(-100 * Math.log2(Math.log(0.5) / Math.log(r)))));
      return true;
    }
    if (i === 0 || i === p.length - 1) {
      // The ends: up and down is the curve's, sideways the levels' (master).
      p[i] = [i ? 1 : 0, y];
      if (!master()) return false;
      if (i) e.white_point = clampLevel((1 - x) * 255);
      else e.black_point = clampLevel(x * 255);
      return true;
    }
    const u = levelsAt(L, x), lo = p[i - 1][0] + 0.01, hi = p[i + 1][0] - 0.01;
    p[i] = [Math.min(hi, Math.max(lo, u)), y];
    return false;
  }
  cv.addEventListener("pointerdown", (e) => {
    if (!opts.edit()) return;
    const a = at(e);
    let h = hit(a.px, a.py);
    if (!h) {
      if (a.py > CURVE_PAD + plotH()) return;
      const p = pts(), u = levelsAt(levels(), a.x);
      if (p.length >= CURVE_MAX || u <= 0.01 || u >= 0.99) return;   // only interior points added
      const np = [u, a.y];
      p.push(np); p.sort((q, r) => q[0] - r[0]);
      if (p.some((q, j) => j && q[0] - p[j - 1][0] < 0.01)) { p.splice(p.indexOf(np), 1); return; }
      h = { kind: "point", i: p.indexOf(np) };
    }
    w.drag = h;
    cv.setPointerCapture(e.pointerId);
    draw(); opts.change(true, false);
  });
  cv.addEventListener("pointermove", (e) => {
    if (!w.drag) return;
    const a = at(e);
    const lv = move(w.drag.kind, w.drag.i, a.x, a.y);
    draw(); opts.change(true, lv);
  });
  const up = () => {
    if (!w.drag) return;
    w.drag = null;
    draw(); opts.change(false, true);
  };
  cv.addEventListener("pointerup", up);
  cv.addEventListener("pointercancel", up);
  cv.addEventListener("dblclick", (e) => {
    const a = at(e), h = hit(a.px, a.py), p = pts();
    if (h && h.kind === "point" && h.i > 0 && h.i < p.length - 1) {   // can't remove endpoints
      p.splice(h.i, 1);
      draw(); opts.change(false, false);
    } else if (h && h.kind !== "point") {     // a triangle back to where it starts
      opts.edit()[{ bp: "black_point", wp: "white_point", gamma: "gamma" }[h.kind]] = 0;
      draw(); opts.change(false, true);
    }
  });
  return { draw, dragging: () => !!w.drag };
}

function curveChannel() {
  return CURVE_CHANNELS.find((c) => c.k === curveState.channel) || CURVE_CHANNELS[0];
}
function curveTouched(key) {
  const pts = adjTarget()[key];
  return !!pts && pts.some(([x, y]) => Math.abs(y - x) > 1e-4);
}
function renderCurveChannels() {
  const wrap = $("#curve-channels");
  if (!wrap || !editSession.edit) return;
  $("#curve-summary-state").textContent =
    CURVE_CHANNELS.filter((c) => curveTouched(c.k)).map((c) => c.label).join(tr(", "));
  wrap.innerHTML = CURVE_CHANNELS.map((c) =>
    `<button type="button" class="curve-chan${c.k === curveState.channel ? " active" : ""}` +
    `${curveTouched(c.k) ? " touched" : ""}" data-curve-chan="${c.k}" ` +
    `style="--chan: ${c.tint}">${c.label}</button>`).join("");
  $$("#curve-channels .curve-chan").forEach((b) => {
    b.addEventListener("click", () => {
      curveState.channel = b.dataset.curveChan;
      renderCurveChannels();
      drawCurve();
    });
  });
}

let editCurve = null;
function curveInit() {
  const cv = $("#edit-curve");
  if (!cv) return;
  editCurve = makeCurve(cv, {
    edit: () => (editSession.edit ? adjTarget() : null),
    channel: () => curveState.channel,
    colour: () => curveChannel().tint,
    faint: () => CURVE_CHANNELS.filter((c) => c.k !== curveState.channel && curveTouched(c.k))
      .map((c) => ({ pts: adjTarget()[c.k], colour: c.tint })),
    change(live, levels) {
      if (levels) syncEditSliders();
      if (editSession.activeMask >= 0) renderMaskList();
      setEditDirty();
      if (live) previewDuringDrag();
      else settleDrag();
    },
  });
  drawCurve();
}
function drawCurve() { if (editCurve) editCurve.draw(); }

// Monotone-cubic (Fritsch-Carlson) sampler; mirrors editing._pchip so the drawn
// curve matches what the server applies. The server LUT stays the source of truth.
function pchipEval(pts, xs) {
  const n = pts.length;
  const px = pts.map((p) => p[0]), py = pts.map((p) => p[1]);
  if (n === 1) return xs.map(() => py[0]);
  const h = [], d = [];
  for (let i = 0; i < n - 1; i++) { h[i] = px[i + 1] - px[i]; d[i] = (py[i + 1] - py[i]) / h[i]; }
  const m = new Array(n);
  m[0] = d[0]; m[n - 1] = d[n - 2];
  for (let i = 1; i < n - 1; i++) {
    if (d[i - 1] * d[i] <= 0) m[i] = 0;
    else { const w1 = 2 * h[i] + h[i - 1], w2 = h[i] + 2 * h[i - 1]; m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i]); }
  }
  return xs.map((x) => {
    let i = 0; while (i < n - 2 && x > px[i + 1]) i++;
    const t = (x - px[i]) / h[i], t2 = t * t, t3 = t2 * t;
    const a = 2 * t3 - 3 * t2 + 1, b = t3 - 2 * t2 + t, c = -2 * t3 + 3 * t2, e = t3 - t2;
    return Math.min(1, Math.max(0, a * py[i] + b * h[i] * m[i] + c * py[i + 1] + e * h[i] * m[i + 1]));
  });
}

function resetCurve() {
  // The active channel only: wiping a red curve nobody asked about because they
  // clicked reset while looking at RGB would be a surprise.
  adjTarget()[curveState.channel] = CURVE_IDENTITY.map((p) => p.slice());
  renderCurveChannels();
  drawCurve(); setEditDirty(); fetchEditPreview(true);
}

function openEditModal(absIdx) {
  const photo = state.filteredPhotos[absIdx];
  if (!photo) return;
  if (state.missing.has(photo.rel_path)) {
    tell(tr`${basename(photo.rel_path)} cannot be edited`, tr("Its original is gone from disk. "
      + "Put it back, or take the photo out of the project from the bar above the photos."));
    return;
  }
  renderEditControls();
  // A guide is a recipe for each photo in turn: moving to another photo starts
  // the running one again from its first step, on the new photo's own layers.
  const carriedGuide = guideState.guide ? guideState.guide.id : null;
  stopGuide();
  openGuidePanel(false);
  editSession.idx = absIdx;
  editSession.relPath = photo.rel_path;
  editSession.edit = mergeNeutralEdit(photo.edit);
  editSession.baseline = mergeNeutralEdit(photo.edit);
  editSession.comparing = false;
  if (editSession.objUrl) { URL.revokeObjectURL(editSession.objUrl); editSession.objUrl = null; }
  if (editSession.origUrl) { URL.revokeObjectURL(editSession.origUrl); editSession.origUrl = null; }
  $("#edit-which").innerHTML =
    `<b>${escapeHtml(basename(photo.rel_path))}</b> ${tr`${absIdx + 1} of ${state.filteredPhotos.length}`}`;
  $("#edit-prev").disabled = absIdx === 0;
  $("#edit-next").disabled = absIdx === state.filteredPhotos.length - 1;
  // Its tile stands in until the first render is there: not the photo before it,
  // and not a hole when the render has to wait for a model.
  $("#edit-img").src = thumbUrl(photo);
  $("#edit-img").alt = basename(photo.rel_path);
  $("#edit-compare").classList.remove("holding");
  $("#edit-status").textContent = "";
  editSession.livePreset = null;     // a preset is live on the photo it was applied to
  syncLikeLast();
  // Every photo opens fitted; the zoom is a per-photo inspection, not a mode.
  editSession.view = { zoom: 0, cx: 0.5, cy: 0.5 };
  // Until the first render says (X-Frame-Size), the scored frame stands in for
  // a RAW whose size is not known yet: it has the photo's shape.
  editSession.natural = pixelSize(photo) || { w: photo.width || 0, h: photo.height || 0 };
  editSession.frame = { ...editSession.natural };
  editSession.cropFrame = { ...editSession.natural };
  editSession.cropAspect = "free";
  editSession.maskXform = null;
  editSession.slotTouch = -1;
  setSlots(photo.edit_slots);
  renderSlots();
  $$("#edit-modal .edit-zoom").forEach((b) =>
    b.classList.toggle("active", b.dataset.zoom === "0"));
  $("#edit-zoom-hint").classList.add("hidden");
  layoutPreviewImage();
  renderWatermarkPanel();
  renderFilmPanel();
  renderHslPanel();
  renderGradePanel();
  renderCurveChannels();
  lookState.matching = false;
  repairState.cloneSrc = null;
  portraitState.faces = null;
  portraitState.key = "";
  portraitState.selected = null;
  closeOpenEyes();
  $("#portrait-faces").textContent = "";
  if (portraitShown()) setTimeout(loadPortraitFaces, 0);
  renderLookPanel();
  renderRepairPanel();
  renderOpticsPanel();
  renderPortraitPanel();
  loadWatermarkInfo(photo.rel_path);
  loadLensInfo(photo.rel_path);
  editSession.settledOptics = null;
  selectMask(-1, { silent: true });
  setEditTool(null);
  setEditTab(editSession.tab);     // the tab it was left on, with this photo's badges
  syncEditSliders();
  drawCurve();
  resetEditHistory();
  setEditDirty();
  $("#edit-modal").classList.remove("hidden");
  resizeOverlay();
  if (carriedGuide) startGuide(carriedGuide);
  fetchEditPreview(true);
  fetchOriginalPreview();
  renderFilmstrip($("#edit-filmstrip"), absIdx, (i) => editGoTo(i));
  // After layout, so the controls it points at have their places.
  if (!tourSeen("editor")) setTimeout(() => { if (editSession.relPath) maybeStartTour("editor"); }, 400);
}

function closeEditModal() {
  stopGuide();
  openGuidePanel(false);
  $("#edit-modal").classList.add("hidden");
  if (editSession.timer) { clearTimeout(editSession.timer); editSession.timer = null; }
  if (editSession.objUrl) { URL.revokeObjectURL(editSession.objUrl); editSession.objUrl = null; }
  if (editSession.origUrl) { URL.revokeObjectURL(editSession.origUrl); editSession.origUrl = null; }
  editSession.relPath = null;
  editSession.comparing = false;
  editSession.drag = null;
  setEditTool(null);
}

function renderEditControls() {
  if (editSession.built) return;
  for (const [g, def] of Object.entries(EDIT_SCHEMA)) {
    const body = $(`#edit-modal .edit-group-body[data-group="${g}"]`);
    if (!body) continue;
    body.innerHTML = def.fields.map((f) =>
      `<label class="look-row${LEAK_SHAPE.test(f.k) ? " leak-row" : ""}" data-field="${f.k}"` +
      `${f.hint ? ` title="${escapeHtml(f.hint)}"` : ""}>` +
      `${sliderName(f)}` +
      `<input type="range" data-edit="${f.k}" ${sliderAttrs(f)} />` +
      `<span class="look-val" data-val="${f.k}"></span></label>`
    ).join("");
  }
  // Under the leak's sliders, a leak picked for you: it fills them, so it can
  // be tuned from there. A layer has none, as it has none of the sliders.
  const last = $('#edit-modal .look-row[data-field="burn_shape"]');
  if (last) {
    last.insertAdjacentHTML("afterend",
      `<div class="look-row leak-row leak-shuffle" data-field="burn_shape">` +
      `<button type="button" id="burn-shuffle" title="${tr("A leak at random, more often near the bright parts of the photo")}">${tr("Shuffle leak")}</button></div>`);
    $("#burn-shuffle").addEventListener("click", shuffleLeak);
  }
  editSession.built = true;
}

async function shuffleLeak() {
  if (!editSession.relPath) return;
  const res = await fetch("/api/edit/burn-shuffle", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ rel_path: editSession.relPath, edit: opticsPayload() }),
  });
  if (!res.ok) { $("#edit-status").textContent = tr("shuffle failed"); return; }
  const { leak } = await res.json();
  Object.assign(editSession.edit, leak);
  if (!(editSession.edit.burn > 0)) editSession.edit.burn = 60;
  syncEditSliders();
  setEditDirty();
  fetchEditPreview(true);
}

// The slider panel drives either the global edit or the selected mask's own
// sliders; everything else about it (layout, ranges, formatting) is identical.
// What the sliders drive: the layer picked at the top of Adjust, else the whole
// photo. Layers are where, the sliders what: one target, chosen first.
function editingLayer() {
  return editSession.tab === "adjust" ? activeMask() : null;
}

function adjTarget() {
  const m = editingLayer();
  return m ? m.adj : editSession.edit;
}

function bindEditControls() {
  const controls = $(".edit-controls");
  controls.addEventListener("input", (e) => {
    const sl = e.target.closest('input[type=range][data-edit]');
    if (!sl) return;
    const k = sl.dataset.edit;
    const target = adjTarget();
    if (TONE_KEYS.includes(k)) moveUpProcess(editSession.edit);
    target[k] = parseFloat(sl.value);
    const f = fieldByKey(k);
    $(`#edit-modal .look-val[data-val="${k}"]`).textContent = fmtSlider(sl, target[k], f.fmt);
    if (k === "burn") syncEditValues();      // the leak's sliders come and go with it
    if (editSession.activeMask >= 0) renderMaskList();
    if (LEVELS_KEYS.includes(k)) drawCurve();   // the levels are on the curve too
    setEditDirty();
    previewDuringDrag();     // live drafts while the slider moves
  });
}

// The divider between the photo and the adjustments. Dragged, it gives the
// width to one or the other; the width is kept for next time. Only the drag is
// clamped against the window: a width saved on a wide screen is not cut down
// on opening, the photo simply gets what is left.
const EDIT_SIDE_DEFAULT = 420;   // the panel and the rail of icons beside it
const EDIT_SIDE_MIN = 400;
const EDIT_SIDE_MAX = 760;
const EDIT_PREVIEW_MIN = 360;   // what the drag leaves the photo at the least
const EDIT_SIDE_KEY_STEP = 24;

function savedEditSideWidth() {
  try {
    const v = Number(localStorage.getItem("pcls.editPanelW"));
    return v >= EDIT_SIDE_MIN && v <= EDIT_SIDE_MAX ? v : EDIT_SIDE_DEFAULT;
  } catch { return EDIT_SIDE_DEFAULT; }
}

function setEditSideWidth(w, save) {
  const body = $(".edit-body");
  const rail = $("#guide-rail");
  const railW = rail && !rail.classList.contains("hidden") ? rail.offsetWidth + 12 : 0;
  const room = body.clientWidth - EDIT_PREVIEW_MIN - $("#edit-splitter").offsetWidth - railW;
  const v = Math.round(Math.max(EDIT_SIDE_MIN, Math.min(EDIT_SIDE_MAX, room, w)));
  $("#edit-modal").style.setProperty("--edit-side-w", `${v}px`);
  if (save) {
    try { localStorage.setItem("pcls.editPanelW", String(v)); } catch { /* private */ }
  }
  // A drag fires faster than the photo can be laid out; once per frame.
  if (!editSideFrame) {
    editSideFrame = requestAnimationFrame(() => {
      editSideFrame = 0;
      layoutPreviewImage();
      resizeOverlay();
    });
  }
}
let editSideFrame = 0;

function bindEditSplitter() {
  $("#edit-modal").style.setProperty("--edit-side-w", `${savedEditSideWidth()}px`);
  const bar = $("#edit-splitter");
  const sideWidth = () => $(".edit-side").getBoundingClientRect().width;
  // The render is made at the size the photo is shown at, so a new size wants
  // a new render; once, when the width settles, not on every pixel of a drag.
  const settle = () => fetchEditPreview(true);
  let drag = null;
  bar.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    bar.setPointerCapture(e.pointerId);
    drag = { x: e.clientX, w: sideWidth() };
    bar.classList.add("dragging");
    document.body.classList.add("resizing-edit");
  });
  bar.addEventListener("pointermove", (e) => {
    if (drag) setEditSideWidth(drag.w - (e.clientX - drag.x), false);
  });
  const end = () => {
    if (!drag) return;
    drag = null;
    bar.classList.remove("dragging");
    document.body.classList.remove("resizing-edit");
    setEditSideWidth(sideWidth(), true);
    settle();
  };
  bar.addEventListener("pointerup", end);
  bar.addEventListener("pointercancel", end);
  bar.addEventListener("dblclick", () => { setEditSideWidth(EDIT_SIDE_DEFAULT, true); settle(); });
  bar.addEventListener("keydown", (e) => {
    // The arrows are the editor's previous and next photo everywhere else.
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    e.preventDefault();
    e.stopPropagation();
    setEditSideWidth(sideWidth() + (e.key === "ArrowLeft" ? 1 : -1) * EDIT_SIDE_KEY_STEP, true);
    settle();
  });
}

function syncEditSliders() {
  const target = adjTarget();
  $$("#edit-modal input[type=range][data-edit]").forEach((sl) => {
    sl.value = target[sl.dataset.edit] || 0;
  });
  syncEditValues();
  // Geometry is global, so it is not part of the per-mask slider set, but it
  // still has to come back looking right when a photo opens with one saved.
  syncCropControls();
}
// ---------- sliders ----------
// Every editor slider holds tenths (sliders.py) and steps by its whole unit
// when dragged plainly or nudged with the arrows; Option(Alt)-drag and
// Option-arrows reach the tenths. Shift-arrows step ten units, as in
// Lightroom, Capture One and darktable.
//
// A slider running -100..100 takes RawTherapee's logarithmic mapping, base 2,
// anchored at the middle (Adjuster::setLogScale(2, 0, true) in
// rtgui/widgets/basic/adjuster.cc, which its brightness, contrast and
// saturation use): a fraction x of the way from the middle to an end reads
// (2^x - 1) of the end's value. Near zero it is 0.69 times as sensitive as a
// straight slider, at the ends 1.39 times. Only the hand moves differently;
// the values, and what they do, are the same.
//
// Such a slider's `value` is overridden on the element, so every panel keeps
// reading and writing real values and only the thumb's position is mapped.
const NATIVE_VALUE = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value");
const LOG_BASE = 2;
const FINE_DRAG = 10;   // Option-drag speed divisor

function sliderAttrs(f) {
  const coarse = f.step ?? 1;
  const fine = f.fine ?? Number((coarse / 10).toFixed(4));
  const log = f.min === -100 && f.max === 100;
  return `min="${f.min}" max="${f.max}" step="${log ? "any" : fine}"`
    + ` data-coarse="${coarse}" data-fine="${fine}"` + (log ? ` data-curve="log2"` : "")
    + (f.hardMin != null ? ` data-hard-min="${f.hardMin}" data-hard-max="${f.hardMax}"`
        + ` data-soft-min="${f.min}" data-soft-max="${f.max}"` : "")
    + (f.wrap ? ` data-wrap="${f.wrap}"` : "") + (f.zero ? ` data-zero value="0"` : "");
}

const curveToValue = (p, max) =>
  Math.sign(p) * (LOG_BASE ** Math.min(1, Math.abs(p) / max) - 1) / (LOG_BASE - 1) * max;
const curveToPos = (v, max) =>
  Math.sign(v) * Math.log1p(Math.min(1, Math.abs(v) / max) * (LOG_BASE - 1)) / Math.log(LOG_BASE) * max;
const sliderFine = (sl) => Number(sl.dataset.fine || sl.step) || 1;
const roundTo = (v, step) => Number((Math.round(v / step) * step).toFixed(stepDecimals(step)));

// Where the thumb is, in the slider's own min..max: what the fill is painted
// from and what a fine drag moves.
const sliderPos = (sl) => Number(NATIVE_VALUE.get.call(sl));

function enhanceSlider(sl) {
  if (sl.dataset.enhanced) return;
  sl.dataset.enhanced = "1";
  const log = sl.dataset.curve === "log2";
  const hard = sl.dataset.hardMin != null;
  if (!log && !hard) return;
  // Whatever was written before this ran was a value, not a position.
  const before = NATIVE_VALUE.get.call(sl);
  Object.defineProperty(sl, "value", {
    configurable: true,
    get() {
      const p = Number(NATIVE_VALUE.get.call(this));
      return String(roundTo(log ? curveToValue(p, Number(this.max)) : p, sliderFine(this)));
    },
    set(raw) {
      let v = Number(raw);
      if (hard) {
        // darktable's soft and hard limits: the slider shows the soft range,
        // a typed value may go to the hard one and widens the slider to fit;
        // back inside, it shrinks again.
        v = Math.min(Number(this.dataset.hardMax), Math.max(Number(this.dataset.hardMin), v));
        this.min = String(Math.min(Number(this.dataset.softMin), v));
        this.max = String(Math.max(Number(this.dataset.softMax), v));
      }
      NATIVE_VALUE.set.call(this, String(log ? curveToPos(v, Number(this.max)) : v));
    },
  });
  sl.value = before;
}

function enhanceSliders(root) {
  root.querySelectorAll?.("input[type=range][data-coarse]").forEach(enhanceSlider);
}

// A slider fills from its zero: from the middle for one that goes both ways,
// from the left for one that only goes up, and not at all at zero, so a moved
// slider is told from an untouched one at a glance. The fill was the browser's,
// from the left edge on every slider, which made all of them look set. Painted
// from the thumb's position, which on a mapped slider is not its value.
function paintSlider(sl) {
  const min = Number(sl.min), max = Number(sl.max), v = sliderPos(sl);
  if (!(max > min)) return;
  const zero = min < 0 && max > 0 ? 0 : min;
  const at = (x) => ((x - min) / (max - min)) * 100;
  sl.style.setProperty("--fill-a", `${Math.min(at(zero), at(v))}%`);
  sl.style.setProperty("--fill-b", `${Math.max(at(zero), at(v))}%`);
  const row = sl.closest(".look-row"), rest = sliderRest(sl);
  row?.classList.toggle("moved", rest !== null && Number(sl.value) !== rest);
  row?.classList.toggle("plain", rest === null);
}

// Where an adjustment stands when it does nothing: 0 for nearly all of them, and
// for every slider that goes both ways. One that sets a size or a shape has no
// such place, and gives null.
function sliderRest(sl) {
  const k = sl.dataset.edit;
  if (k) return EDIT_NEUTRAL[k] ?? 0;
  return sl.matches("[data-zero]") || (Number(sl.min) < 0 && Number(sl.max) > 0) ? 0 : null;
}

// "\u00b7 radius" names a slider that shapes the one above it: set in, without the dot.
const sliderName = (f) => f.label.startsWith("\u00b7 ")
  ? `<span class="look-name sub">${f.label.slice(2)}</span>`
  : `<span class="look-name">${f.label}</span>`;

function paintSliders(root = $("#edit-modal")) {
  root.querySelectorAll("input[type=range]").forEach(paintSlider);
}

// The number beside a slider: its own decimals (`fmt`), and a tenth when it
// holds one, so 12 stays "12" and 12.3 is not shown as 12.
function fmtSlider(sl, v, fmt = 0) {
  const r = roundTo(Number(v) || 0, sliderFine(sl));
  return r.toFixed(Math.max(fmt, stepDecimals(r)));
}

function bindSliderLooks() {
  enhanceSliders(document);
  new MutationObserver((records) => {
    for (const r of records) for (const n of r.addedNodes) if (n.nodeType === 1) {
      if (n.matches("input[type=range][data-coarse]")) enhanceSlider(n);
      else enhanceSliders(n);
    }
  }).observe(document.body, { childList: true, subtree: true });
  document.addEventListener("input", (e) => {
    const sl = e.target;
    if (!sl.matches?.("input[type=range]")) return;
    // A plain drag is the browser's own (a trusted event): it lands on whole
    // units. Everything this file does dispatches its own, untrusted, events.
    if (e.isTrusted && sl.dataset.coarse) sl.value = roundTo(Number(sl.value), Number(sl.dataset.coarse));
    paintSlider(sl);
  }, true);
  // Double-click puts an adjustment back to where it does nothing, as in
  // Lightroom.
  document.addEventListener("dblclick", (e) => {
    const sl = e.target.closest?.("#edit-modal input[type=range]");
    const rest = sl ? sliderRest(sl) : null;
    if (rest === null || Number(sl.value) === rest) return;
    sl.value = rest;
    sl.dispatchEvent(new Event("input", { bubbles: true }));
    sl.dispatchEvent(new Event("change", { bubbles: true }));
  });
  bindSliderKeys();
  bindTypedValues();
  bindFineDrag();
}

// The step a key moves a slider by: its whole unit, ten with Shift, a tenth
// with Option.
function keyStep(sl, e) {
  const coarse = Number(sl.dataset.coarse || sl.step) || 1;
  return e.altKey ? sliderFine(sl) : coarse * (e.shiftKey ? 10 : 1);
}

function bindSliderKeys() {
  document.addEventListener("keydown", (e) => {
    const sl = e.target;
    if (!sl.matches?.("input[type=range][data-coarse]") || sl.disabled) return;
    const dir = { ArrowUp: 1, ArrowRight: 1, ArrowDown: -1, ArrowLeft: -1 }[e.key];
    if (!dir || e.metaKey || e.ctrlKey) return;
    // Focused, the slider owns its arrows: the editor's own shortcuts do not
    // also fire on them.
    e.preventDefault();
    e.stopPropagation();
    setSliderTo(sl, roundTo(Number(sl.value) + dir * keyStep(sl, e), sliderFine(sl)));
  }, true);
}

// Option(Alt) held when a slider is grabbed drags it at a tenth of the speed,
// from where it was rather than jumping to the pointer, down to its tenths.
// Lightroom's colour wheels call the same modifier "Fine Adjust".
function bindFineDrag() {
  document.addEventListener("pointerdown", (e) => {
    const sl = e.target.closest?.("#edit-modal input[type=range]");
    if (!sl || !e.altKey || e.button !== 0 || sl.disabled) return;
    e.preventDefault();
    sl.focus();
    sl.setPointerCapture(e.pointerId);
    const x0 = e.clientX, p0 = sliderPos(sl);
    const perPx = (Number(sl.max) - Number(sl.min)) / Math.max(1, sl.getBoundingClientRect().width) / FINE_DRAG;
    const move = (ev) => {
      const before = sl.value;
      NATIVE_VALUE.set.call(sl, String(p0 + (ev.clientX - x0) * perPx));   // clamped by the browser
      if (sl.value !== before) sl.dispatchEvent(new Event("input", { bubbles: true }));
    };
    const up = () => {
      sl.removeEventListener("pointermove", move);
      sl.removeEventListener("pointerup", up);
      sl.removeEventListener("pointercancel", up);
      sl.dispatchEvent(new Event("change", { bubbles: true }));
    };
    sl.addEventListener("pointermove", move);
    sl.addEventListener("pointerup", up);
    sl.addEventListener("pointercancel", up);
  }, true);
}

// Clicking a slider's number turns it into a field: type a value and Enter (or
// click away) sets it, Esc leaves it, the arrow keys step it. The value goes
// back through the slider, as if it had been dragged there, so every panel's
// own handler, its clamping to the range and its snapping to the step apply
// unchanged, and nothing about a panel has to know this exists.
const TYPED_SLIDER_SCOPE = "#edit-modal, #hdr-look-modal";

function sliderOfValue(el) {
  if (!el.matches?.(".look-val") || !el.closest(TYPED_SLIDER_SCOPE)) return null;
  const sl = el.closest(".look-row")?.querySelector("input[type=range]");
  return sl && !sl.disabled ? sl : null;
}

function stepDecimals(step) {
  const s = String(step);
  return s.includes(".") ? s.length - s.indexOf(".") - 1 : 0;
}

function setSliderTo(sl, v) {
  // An angle goes round: 190 + 180 typed as 370 is 10, not the end of the slider.
  const turn = Number(sl.dataset.wrap);
  if (turn) v = ((v % turn) + turn) % turn;
  sl.value = String(v);   // the browser clamps it to min..max and snaps it to step
  sl.dispatchEvent(new Event("input", { bubbles: true }));
  sl.dispatchEvent(new Event("change", { bubbles: true }));
}

function editSliderValue(span, sl) {
  const field = document.createElement("input");
  field.type = "text";
  field.inputMode = "decimal";
  field.className = "look-val-input";
  const name = span.closest(".look-row").querySelector(".look-name");
  field.setAttribute("aria-label", tr`${name ? name.textContent.trim() : tr("Slider")} value`);
  const decimals = stepDecimals(sl.dataset.fine || sl.step || 1);
  const show = () => { field.value = sl.dataset.coarse ? fmtSlider(sl, sl.value)
    : Number(sl.value).toFixed(decimals); };
  show();
  span.hidden = true;
  span.after(field);
  field.focus();
  field.select();
  let done = false;
  const finish = (commit) => {
    if (done) return;
    done = true;
    if (commit) {
      const raw = parseFloat(field.value.trim().replace(",", "."));
      const v = sl.dataset.coarse && Number.isFinite(raw) ? roundTo(raw, sliderFine(sl)) : raw;
      if (Number.isFinite(v) && v !== Number(sl.value)) setSliderTo(sl, v);
    }
    field.remove();
    span.hidden = false;
  };
  field.addEventListener("keydown", (e) => {
    // The editor's shortcuts (C, F, arrows, Enter to save) are not for a field.
    e.stopPropagation();
    if (e.key === "Enter") { e.preventDefault(); finish(true); }
    else if (e.key === "Escape") { e.preventDefault(); finish(false); }
    else if (e.key === "ArrowUp" || e.key === "ArrowDown") {
      e.preventDefault();
      const step = sl.dataset.coarse ? keyStep(sl, e) : Number(sl.step || 1) * (e.shiftKey ? 10 : 1);
      const next = Number(sl.value) + (e.key === "ArrowUp" ? step : -step);
      setSliderTo(sl, sl.dataset.coarse ? roundTo(next, sliderFine(sl)) : next);
      show();
      field.select();
    }
  });
  field.addEventListener("keyup", (e) => e.stopPropagation());
  field.addEventListener("blur", () => finish(true));
}

function bindTypedValues() {
  document.addEventListener("click", (e) => {
    const span = e.target.closest?.(".look-val");
    const sl = span && sliderOfValue(span);
    if (!sl) return;
    // The number sits inside the slider's <label>, which would otherwise hand
    // the click on to the slider.
    e.preventDefault();
    editSliderValue(span, sl);
  });
  document.addEventListener("pointerover", (e) => {
    const span = e.target.closest?.(".look-val");
    if (span && !span.title && sliderOfValue(span)) span.title = tr("Click to type a value");
  });
}

function syncEditValues() {
  paintSliders();
  const target = adjTarget();
  // The leak's own sliders show once there is a leak on the whole photo.
  const leakOff = !!editingLayer() || !(editSession.edit && editSession.edit.burn > 0);
  $$("#edit-modal .look-row.leak-row").forEach((r) => r.classList.toggle("leak-off", leakOff));
  // AI denoise is the photo's, and a RAW's: gone from a layer, off on a JPEG.
  const row = $('#edit-modal .look-row[data-field="ai_denoise"]');
  if (row) {
    const raw = editingRaw();
    row.classList.toggle("hidden", !!editingLayer());
    row.classList.toggle("off", !raw);
    row.title = raw ? fieldByKey("ai_denoise").hint
      : tr("AI denoise works on a RAW file's own data. This photo is not a RAW; use Denoise below.");
    row.querySelector("input").disabled = !raw;
  }
  $$("#edit-modal .look-val[data-val]").forEach((el) => {
    const f = fieldByKey(el.dataset.val);
    const sl = $(`#edit-modal input[data-edit="${el.dataset.val}"]`);
    el.textContent = fmtSlider(sl, target[el.dataset.val] || 0, f ? f.fmt : 0);
  });
}

function setEditDirty() {
  // Every change funnels through here, which makes it the one place the slot
  // marker can be kept true without a render per slider frame: markSlot only
  // touches the DOM when the answer actually changes. It is the one place the
  // undo history can see every change for the same reason.
  recordEditHistory();
  markSlot();
  syncTabBadges();
  renderLivePreset();
  const dirty = !editsEqual(editSession.edit, editSession.baseline)
    || (editSession.edit.pv || 1) !== (editSession.baseline.pv || 1);
  syncProcessBadge();
  $("#edit-save").disabled = !dirty;
  $("#edit-dirty").textContent = dirty ? tr("Unsaved") : "";
  syncGuideStep();
}

let previewSeq = 0;

// The body for a preview request: whole frame when fitting, the visible window
// at device resolution when zoomed.
// Draft renders trade resolution for latency while something is being dragged.
const DRAFT_EDGE = 1100;
// A settled render is made at the size it is shown at, in device pixels, up to
// the server's preview edge: grading cost follows the pixel count, and on a
// 1x screen the 2048 px render was two to three times what the canvas shows.
// In steps, so resizing the window does not make a new size on every pixel,
// and never below a draft.
const PREVIEW_EDGE = 2048;   // server.EDIT_PREVIEW_EDGE
const FIT_STEP = 256;

function fitEdge() {
  const wrap = $(".edit-canvas-wrap");
  if (!wrap || !wrap.clientWidth || !wrap.clientHeight) return null;   // not laid out yet
  const need = Math.max(wrap.clientWidth, wrap.clientHeight) * (window.devicePixelRatio || 1);
  const steps = Math.max(Math.ceil(DRAFT_EDGE / FIT_STEP), Math.ceil(need / FIT_STEP));
  return Math.min(PREVIEW_EDGE, steps * FIT_STEP);
}

// The tools that place something on the photo. A repair or a layer is stored where the
// photo has it, and nobody's new shape is part of that: while one of these is out,
// the photo is shown with everybody as they were, so that a stroke lands where it
// is drawn.
function placingTool(tool) { return isRepairTool(tool) || ["radial", "linear", "brush", "object", "depth"].includes(tool); }
function reshapeKeys() { return [...FACE_SHAPE_KEYS, ...BODY_SHAPE_KEYS]; }
function shownEdit(edit) {
  return placingTool(editSession.tool) && portraitHas(edit.portrait, reshapeKeys())
    ? { ...edit, portrait: portraitWithout(edit.portrait, reshapeKeys()) } : edit;
}

function previewBody(edit, draft) {
  const body = { rel_path: editSession.relPath, edit: shownEdit(edit) };
  if (draft) body.max_edge = DRAFT_EDGE;
  else {
    const edge = fitEdge();
    if (edge && edge < PREVIEW_EDGE) body.fit_edge = edge;
  }
  // While the crop tool is armed the frame is shown whole, so the box has
  // something to be dragged over.
  if (editSession.tool === "crop") body.skip_crop = true;
  if (isZoomed()) {
    const roi = viewRoi();
    const dpr = window.devicePixelRatio || 1;
    body.roi = [roi.x0, roi.y0, roi.rw, roi.rh];
    body.out_w = Math.round(viewportSize().w * dpr);
  }
  return body;
}

let previewInFlight = false;
let previewQueued;

function editingRaw() {
  const p = state.filteredPhotos[editSession.idx];
  return !!p && p.type === "raw";
}

// The first render with AI denoise on makes the denoised frame, which is a few
// seconds on Apple silicon and up to a minute on a slow processor. The render
// waits for it; this says how far along it is until the returned function is
// called.
const DENOISE_POLL_MS = 250;
// What a render says in the status line while it is on its way; the next one
// that lands takes it down, and leaves anything else that is there.
function renderWords(text) {
  const line = $("#edit-status");
  line.textContent = line.dataset.render = text;
}
function watchDenoise(edit, rel) {
  if (!(edit.ai_denoise > 0) || !editingRaw()) return () => {};
  let on = true;
  (async () => {
    while (on) {
      await new Promise((r) => setTimeout(r, DENOISE_POLL_MS));
      if (!on || rel !== editSession.relPath) return;
      const res = await fetch(`/api/edit/denoise/progress?rel_path=${encodeURIComponent(rel)}`, { cache: "no-store" });
      const p = await res.json();
      if (on && p.running && rel === editSession.relPath) {
        // No number while the file is read and the model loads.
        renderWords(tr`removing noise…${p.done ? ` ${Math.round((100 * p.done) / p.total)}%` : ""}`);
      }
    }
  })();
  return () => { on = false; };
}

// A render the server refused because a model it needs is not here. Offers the
// download; turned down, the photo goes on without what needed it.
let askingForModel = false;
async function askForRenderModel(id) {
  if (askingForModel) return;
  askingForModel = true;
  const got = await needModel(id);
  askingForModel = false;
  if (!got && id === "denoise") {
    editSession.edit.ai_denoise = 0;
    syncEditSliders();
    setEditDirty();
  }
  if (!got && id === "body") {
    editSession.edit.portrait = portraitWithout(editSession.edit.portrait, BODY_SHAPE_KEYS);
    renderPortraitPanel();
    setEditDirty();
  }
  const kind = Object.keys(FOUND_MODEL).find((k) => FOUND_MODEL[k] === id);
  if (!got && kind) {
    // The layers stay as they are and are switched off: the photo shows without them.
    for (const m of editSession.edit.masks) if (maskShapes(m).some((s) => s.type === kind)) m.enabled = false;
    renderMaskList();
    renderMaskDetail();
    setEditDirty();
  }
  fetchEditPreview(true);
}

// Once the editor has been still for a moment, the fit view is rendered again
// from the full-resolution decode at the canvas's own device size: the settled
// render is a quick decode capped at PREVIEW_EDGE, soft on a large or high-DPI
// canvas. Anything newer cancels it, and it never holds up the render queue.
const SHARP_IDLE_MS = 700;
let sharpTimer = null;
let sharpAbort = null;

function cancelSharp() {
  if (sharpTimer) { clearTimeout(sharpTimer); sharpTimer = null; }
  if (sharpAbort) { sharpAbort.abort(); sharpAbort = null; }
}

function scheduleSharp() {
  cancelSharp();
  if (isZoomed() || editSession.tool === "crop") return;   // 1:1 is already full resolution
  sharpTimer = setTimeout(async () => {
    sharpTimer = null;
    const wrap = $(".edit-canvas-wrap");
    if (!editSession.relPath || !wrap || !wrap.clientWidth) return;
    const need = Math.max(wrap.clientWidth, wrap.clientHeight) * (window.devicePixelRatio || 1);
    const body = { rel_path: editSession.relPath, edit: shownEdit(editSession.edit),
                   fit_edge: Math.ceil(need / FIT_STEP) * FIT_STEP, sharp: true };
    const seq = previewSeq, rel = editSession.relPath;
    const ctl = sharpAbort = new AbortController();
    let blob;
    try {
      const res = await fetch("/api/edit/preview", {
        method: "POST", signal: ctl.signal,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!res.ok) throw new Error(`sharp preview failed: ${res.status}`);
      blob = await res.blob();
    } catch (e) {
      if (e.name === "AbortError") return;
      throw e;
    } finally {
      if (sharpAbort === ctl) sharpAbort = null;
    }
    if (seq !== previewSeq || rel !== editSession.relPath || previewInFlight
        || isZoomed() || editSession.tool === "crop") return;
    if (editSession.objUrl) URL.revokeObjectURL(editSession.objUrl);
    editSession.objUrl = URL.createObjectURL(blob);
    if (!editSession.comparing) $("#edit-img").src = editSession.objUrl;
  }, SHARP_IDLE_MS);
}

function fetchEditPreview(immediate, draft) {
  if (editSession.timer) { clearTimeout(editSession.timer); editSession.timer = null; }
  cancelSharp();
  const go = async () => {
    if (!editSession.relPath) return;
    // One render at a time. Firing a fresh request every 110 ms at a server
    // that needs 300 ms just piles work onto the same CPU and makes every
    // frame slower; the newest request waits, and anything it superseded is
    // simply dropped.
    if (previewInFlight) { previewQueued = { draft }; return; }
    previewInFlight = true;
    // Dragging a mask handle fires these back to back; only the newest response
    // may reach the <img>, otherwise a slow render lands on top of a fresh one.
    const seq = ++previewSeq;
    const rel = editSession.relPath;
    renderWords(tr("rendering…"));
    const denoised = watchDenoise(editSession.edit, rel);
    try {
      const body = previewBody(editSession.edit, draft);
      const res = await fetch("/api/edit/preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (res.status === 409) {
        $("#edit-status").textContent = "";
        askForRenderModel((await res.json()).model);
        return;
      }
      if (!res.ok) { $("#edit-status").textContent = tr("preview failed"); return; }
      const ms = res.headers.get("X-Render-Ms");
      // What the frame is after straightening and cropping. The overlay and the
      // 1:1 view measure against it, and the server is the one that knows:
      // better one copy of that arithmetic than a second one here that can drift.
      const frame = res.headers.get("X-Frame-Size");
      const blob = await res.blob();
      // Newest only, and of this photo: stepping to the next photo mid-render
      // queues its request behind this one, so this one is still the newest
      // when it lands, and would show the last photo in the frame of the next.
      if (seq !== previewSeq || rel !== editSession.relPath) return;
      const fullFrame = res.headers.get("X-Frame-Full");
      if (frame) {
        const [fw, fh] = frame.split("x").map(Number);
        if (fw && fh) {
          const moved = fw !== editSession.frame.w || fh !== editSession.frame.h;
          editSession.frame = { w: fw, h: fh };
          if (moved) layoutPreviewImage();
        }
      }
      if (fullFrame) {
        const [cw, ch] = fullFrame.split("x").map(Number);
        if (cw && ch) editSession.cropFrame = { w: cw, h: ch };
      }
      const boxes = res.headers.get("X-Face-Boxes");
      editSession.faceBoxes = boxes ? JSON.parse(boxes) : null;
      const xf = res.headers.get("X-Mask-Xform");
      if (xf) {
        const v = xf.split(",").map(Number);
        editSession.maskXform = (v.length === 6 && v.every(Number.isFinite)) ? v : null;
      }
      syncCropControls();
      scheduleOverlay();   // guides move with the frame they are drawn on
      if (editSession.objUrl) URL.revokeObjectURL(editSession.objUrl);
      editSession.objUrl = URL.createObjectURL(blob);
      rememberRoi(editSession.objUrl, body.roi);
      if (!editSession.comparing) $("#edit-img").src = editSession.objUrl;
      // The render time is for whoever is measuring (the tooltip); on screen
      // it read as a number to worry about. The line is for messages.
      $("#edit-status").title = ms ? tr`last render ${ms} ms${draft ? tr(" (draft)") : ""}` : "";
      // Its own words go once the render is up: "rendering…", or a failure the
      // next render recovered from. Anything else is a message for the user.
      const line = $("#edit-status");
      if (line.textContent === line.dataset.render) line.textContent = "";
      if (!draft) {
        if (editSession.origKey !== beforeKey(editSession.edit)) fetchOriginalPreview();
        editSession.settledOptics = body.edit ? { pv: body.edit.pv, lens: body.edit.lens, transform: body.edit.transform } : null;
        prefetchNeighbours(rel);
        if (!previewQueued) scheduleSharp();
      }
    } catch {
      renderWords(tr("preview error"));
    } finally {
      denoised();
      previewInFlight = false;
      if (previewQueued) {
        const next = previewQueued;
        previewQueued = null;
        fetchEditPreview(true, next.draft);
      }
    }
  };
  if (immediate) go();
  else editSession.timer = setTimeout(go, 130);
}

// Once a photo is on screen, have the photos either side decoded in the
// background, once per photo, so stepping to one does not start with a decode.
let prefetchedFor = null;
function prefetchNeighbours(rel) {
  if (prefetchedFor === rel) return;
  prefetchedFor = rel;
  const rels = [editSession.idx - 1, editSession.idx + 1]
    .map((i) => state.filteredPhotos[i]).filter(Boolean).map((p) => p.rel_path);
  if (!rels.length) return;
  fetch("/api/edit/prefetch", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ rel_paths: rels }),
  }).then((res) => { if (!res.ok) throw new Error(`prefetch failed: ${res.status}`); });
}

// The photo before an edit: nothing in it, but developed the same way, so that
// going from one to the other does not move the picture. Mirrors editing.before.
function beforeEdit(edit) {
  const e = { ...EDIT_NEUTRAL, pv: edit.pv || 1 };
  setLensSwitch(e, usesLensData(edit));
  return e;
}
const beforeKey = (edit) => `${edit.pv || 1}:${usesLensData(edit)}`;

async function fetchOriginalPreview() {
  // The neutral render kept aside for hold-to-compare, of the same window the
  // editor is showing, so comparing works zoomed in too.
  const rel = editSession.relPath;
  editSession.origKey = beforeKey(editSession.edit);
  try {
    const body = previewBody(beforeEdit(editSession.edit));
    const res = await fetch("/api/edit/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok || rel !== editSession.relPath) return;
    const blob = await res.blob();
    if (editSession.origUrl) URL.revokeObjectURL(editSession.origUrl);
    editSession.origUrl = URL.createObjectURL(blob);
    rememberRoi(editSession.origUrl, body.roi);
  } catch { /* compare just won't be available */ }
}

function editCompareOn() {
  if (!editSession.origUrl || editSession.comparing || editSession.drag) return;
  editSession.comparing = true;
  $("#edit-img").src = editSession.origUrl;
  $("#edit-compare").classList.add("holding");
  $("#edit-status").textContent = tr("showing original");
  drawOverlay();  // mask guides hide while the original is up
  guideMarkCompared();
}
function editCompareOff() {
  if (!editSession.comparing) return;
  editSession.comparing = false;
  if (editSession.objUrl) $("#edit-img").src = editSession.objUrl;
  $("#edit-compare").classList.remove("holding");
  $("#edit-status").textContent = "";
  drawOverlay();
}

// Reset is context-aware: it clears the selected mask's sliders, or, with no
// mask selected, the whole edit including every mask.
// ---------- edit history (undo / redo) ----------
// Snapshots of the whole edit, as JSON. A change starts an entry and the entry
// is closed once the edit has been still for HISTORY_SETTLE_MS, so one slider
// drag or one mask drag is one step, not sixty. `committed` is the state the
// last closed entry left, which is what the next change is undone back to.
const HISTORY_MAX = 100;
const HISTORY_SETTLE_MS = 400;
const editHistory = { undo: [], redo: [], committed: null, timer: null, restoring: false };

function resetEditHistory() {
  clearTimeout(editHistory.timer);
  editHistory.timer = null;
  editHistory.undo = [];
  editHistory.redo = [];
  editHistory.committed = JSON.stringify(editSession.edit);
  syncHistoryButtons();
}

function recordEditHistory() {
  if (editHistory.restoring || editHistory.committed == null) return;
  if (!editHistory.timer) {
    if (JSON.stringify(editSession.edit) === editHistory.committed) return;
    editHistory.undo.push(editHistory.committed);
    if (editHistory.undo.length > HISTORY_MAX) editHistory.undo.shift();
    editHistory.redo = [];
  }
  clearTimeout(editHistory.timer);
  editHistory.timer = setTimeout(settleEditHistory, HISTORY_SETTLE_MS);
  syncHistoryButtons();
}

function settleEditHistory() {
  clearTimeout(editHistory.timer);
  editHistory.timer = null;
  editHistory.committed = JSON.stringify(editSession.edit);
}

function editUndo() { stepEditHistory(editHistory.undo, editHistory.redo); }
function editRedo() { stepEditHistory(editHistory.redo, editHistory.undo); }

function stepEditHistory(from, to) {
  if (!editSession.relPath) return;
  // A change still settling is closed first, so undo takes back all of it.
  if (editHistory.timer) settleEditHistory();
  if (!from.length) return;
  to.push(editHistory.committed);
  editHistory.committed = from.pop();
  editHistory.restoring = true;
  editSession.edit = JSON.parse(editHistory.committed);
  refreshEditUi();
  editHistory.restoring = false;
  syncHistoryButtons();
}

function syncHistoryButtons() {
  $("#edit-undo").disabled = !editHistory.undo.length && !editHistory.timer;
  $("#edit-redo").disabled = !editHistory.redo.length;
}

// Put every panel back in step with editSession.edit after it was replaced
// wholesale, by an undo, a reset or a loaded slot.
function refreshEditUi() {
  const masks = editSession.edit.masks || [];
  selectMask(editSession.activeMask < masks.length ? editSession.activeMask : -1,
             { silent: true });
  renderWatermarkPanel();
  renderFilmPanel();
  renderHslPanel();
  renderGradePanel();
  renderCurveChannels();
  renderLookPanel();
  renderRepairPanel();
  renderOpticsPanel();
  renderPortraitPanel();
  syncEditSliders();
  drawCurve();
  drawOverlay();
  setEditDirty();
  fetchEditPreview(true);
}

function resetEdit() {
  const m = editingLayer();
  if (m) {
    m.adj = neutralAdj();
    renderMaskList();
    renderTargetPanels();
  } else {
    editSession.edit = mergeNeutralEdit(null);
    selectMask(-1, { silent: true });
    setEditTool(null);
    editSession.livePreset = null;
    renderWatermarkPanel();
    renderFilmPanel();
    renderHslPanel();
    renderGradePanel();
    renderCurveChannels();
    renderLookPanel();
    renderRepairPanel();
    renderOpticsPanel();
    renderPortraitPanel();
  }
  syncEditSliders();
  drawCurve();
  drawOverlay();
  setEditDirty();
  fetchEditPreview(true);
}

// The white-balance picker. The pair it returns is absolute (it replaces
// temp/tint rather than nudging them) and it always lands on the *global*
// sliders, mask or no mask: white balance is a statement about the light the
// photo was taken in, and the light does not stop at a mask edge.
async function pickNeutral(f) {
  if (!editSession.relPath) return;
  setEditTool(null);
  $("#edit-status").textContent = tr("reading white balance\u2026");
  try {
    const res = await fetch("/api/edit/neutral", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ rel_path: editSession.relPath, x: f.x, y: f.y, edit: opticsPayload() }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      $("#edit-status").textContent = trs(err.detail) || tr`white balance failed: ${res.status}`;
      return;
    }
    const { wb } = await res.json();
    editSession.edit.temp = wb.temp;
    editSession.edit.tint = wb.tint;
    // Show the sliders it just wrote: with a mask selected the Colour panel is
    // the mask's own, and the move would have been invisible.
    selectMask(-1, { silent: true });
    syncEditSliders();
    setEditDirty();
    drawOverlay();
    fetchEditPreview(true);
    // Say when the answer was pinned. The gains stop at 1.25/0.75, so a deep
    // tungsten frame gets as far as the sliders go and keeps a little cast.
    $("#edit-status").textContent = wb.clamped
      ? tr("as far as the sliders reach; finish it on the blue curve")
      : "";
  } catch { $("#edit-status").textContent = tr("white balance error"); }
}

// ---------- process version ----------
// An edit made before process 2 keeps its maths (editing.PROCESS_VERSION) and
// says so in the header, with a button to move it across.
async function upgradedEdit(edit) {
  const res = await fetch("/api/edit/upgrade", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ rel_path: editSession.relPath, edit }),
  });
  if (!res.ok) throw new Error(`upgrade failed: ${res.status}`);
  return mergeNeutralEdit((await res.json()).edit);
}

// Process 3 changed only the film, and process 4 the five tone sliders, so an
// edit without them would look the same after an Update: no badge for it.
const TONE_KEYS = ["contrast", "highlights", "shadows", "whites", "blacks"];

function usesFilm(edit) {
  return !!(edit.film && edit.film.enabled)
    || (edit.masks || []).some((m) => m.adj && m.adj.film && m.adj.film.enabled);
}

function usesTone(edit) {
  return [edit, ...(edit.masks || []).map((m) => m.adj || {})]
    .some((a) => TONE_KEYS.some((k) => a[k]));
}

// Mirrors editing.moved_up: before film or a tone slider is put on an older
// edit, the edit goes to the newest process that changes nothing already on it.
function moveUpProcess(e) {
  if (!e) return;
  if (e.pv === 2 && !usesFilm(e)) e.pv = 3;
  if (e.pv !== 3 || usesTone(e)) return;
  // What was placed on the frame stays where it is, so its lens stays as it was.
  const used = usesLensData(e), empty = isNeutralEdit(e) && !e.masks.length;
  e.pv = PROCESS_VERSION;
  if (!empty && editingRaw() && !(lensInfo && !lensInfo.data)) setLensSwitch(e, used);
}

function syncProcessBadge() {
  const e = editSession.edit;
  const pv = (e && e.pv) || 1;
  const why = [];
  if (e && !isNeutralEdit(e)) {
    if (pv < 2) why.push(tr("Exposure is about 2.2 times as strong per unit, and the colour mixer's luminance moves shadows too. Update converts the exposure so mid grey stays put."));
    if (pv < 3 && usesFilm(e)) why.push(tr("The film has grain of one size and no colour, and a halation of a fixed colour. Update gives it grain in three sizes that can keep off faces, and a halation that can burn red."));
    if (pv < 4 && usesTone(e)) why.push(tr("Highlights turns white grey, Shadows turns black grey, and a RAW ends at white. Update for Highlights and Shadows that keep both, and bring back what a RAW holds past white."));
  }
  const btn = $("#edit-process");
  btn.classList.toggle("hidden", !why.length);
  if (why.length) btn.title = tr`Made with older maths, and still looks as it was made. ${why.join(" ")} The
    numbers stay as they are, so check the photo afterwards.`;
}

async function upgradeProcess() {
  editSession.edit = await upgradedEdit(editSession.edit);
  refreshEditUi();
  fetchEditPreview(true);
}

// What Auto sets. Mirrors presets.AUTO_KEYS.
const AUTO_KEYS = ["exposure", "contrast", "whites", "blacks"];

async function autoEdit() {
  if (!editSession.relPath) return;
  $("#edit-status").textContent = tr("auto…");
  try {
    const res = await fetch("/api/edit/auto", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ rel_path: editSession.relPath, edit: opticsPayload() }),
    });
    if (!res.ok) { $("#edit-status").textContent = tr("auto failed"); return; }
    const { edit } = await res.json();
    // It is made at the current process, so an older edit is brought there first,
    // as an Update would. The rest of the edit stays: Auto is about the light.
    const next = (editSession.edit.pv || 1) < PROCESS_VERSION
      ? await upgradedEdit(editSession.edit) : editSession.edit;
    for (const k of AUTO_KEYS) next[k] = edit[k];
    editSession.edit = next;
    selectMask(-1, { silent: true });
    refreshEditUi();
    $("#edit-status").textContent = "";
  } catch { $("#edit-status").textContent = tr("auto error"); }
}

// The edit dict to persist: {} when neutral so the server drops it. Masks the
// server would discard anyway (an unpainted brush) are stripped here.
function editPayload() {
  if (isNeutralEdit(editSession.edit)) return {};
  return { ...editSession.edit, masks: persistableMasks(editSession.edit.masks) };
}

function editIsDirty() {
  return !!editSession.relPath && !editsEqual(editSession.edit, editSession.baseline);
}

// Writes the edit on screen to the project. True when it was saved; on a
// refusal the reason is shown and the edit stays on screen, unsaved.
async function persistEdit() {
  const rel = editSession.relPath;
  const res = await fetch("/api/edit", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ rel_path: rel, edit: editPayload() }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    $("#edit-status").textContent = tr`save failed: ${errText(err, res)}`;
    return false;
  }
  const updated = await res.json();
  const photo = state.photos.find((p) => p.rel_path === rel);
  if (photo) {
    if (updated.edit) { photo.edit = updated.edit; photo.edited_at = updated.edited_at; state.lastSaved = rel; }
    else { delete photo.edit; delete photo.edited_at; }
  }
  // What the server kept is what was saved. Layers it dropped (a layer with no
  // effect yet once was, and a server older than this page drops shapes it
  // does not know) must not show as saved: the editor would say so, ask
  // nothing on leaving, and the work would be gone when the photo was opened
  // again. The rest is compared already by the canon each part has.
  const kept = mergeNeutralEdit(updated.edit || null);
  if (canonMasks(kept.masks) !== canonMasks(editSession.edit.masks)) {
    editSession.baseline = kept;
    setEditDirty();
    $("#edit-status").textContent = tr("not every layer was saved: the server left part of it out. "
      + "If the app was updated while it ran, restart it and save again");
    return false;
  }
  editSession.baseline = mergeNeutralEdit(editSession.edit);
  setEditDirty();
  return true;
}

async function saveEdit() {
  if (!editSession.relPath) return;
  if (!(await persistEdit())) return;
  closeEditModal();
  renderMain();
}

// Moving to another photo with changes asks first. It used to drop them without
// a word; then it saved them without one, as Lightroom does, which was no
// better when the arrow was pressed by mistake: the photo was rewritten and its
// undo history gone. Enter answers Save, so going on after an edit is still
// one key.
async function editNav(delta) {
  if (!state.filteredPhotos.length) return;
  await editGoTo(Math.max(0, Math.min(state.filteredPhotos.length - 1, editSession.idx + delta)));
}

async function editGoTo(i) {
  if (i === editSession.idx) return;
  let kept = null;
  if (editIsDirty()) {
    const rel = editSession.relPath;
    const name = basename(rel);
    const answer = await askChoice(tr`Save your changes to ${name}?`,
      tr("You are moving to another photo. Keep editing to stay on this one."), [
        { id: "discard", label: tr("Discard"), danger: true }, { id: "keep", label: tr("Keep editing") },
        { id: "save", label: tr("Save"), primary: true }]);
    if (answer === "keep") return;
    if (answer === "save") {
      if (!(await persistEdit())) return;
      kept = name;
    } else {
      dropFillsFor(rel);       // a fill still on its way is one of the changes
    }
  }
  openEditModal(i);
  if (kept) {
    renderMain();
    // Beside Save, where "Unsaved" shows: the status line under the
    // photo is rewritten by every render.
    $("#edit-dirty").textContent = tr`Saved ${kept.replace(/\.[^.]+$/, "")}`;
  }
}

// Leaving the editor asks first when there is something unsaved. `how` is what
// the button said: Cancel means discard, so only that is confirmed; closing
// offers to save.
async function leaveEditor(how) {
  if (!editIsDirty()) {
    if (how === "cancel") dropFillsFor(editSession.relPath);
    closeEditModal();
    return true;
  }
  const name = basename(editSession.relPath);
  const answer = how === "cancel"
    ? await askChoice(tr("Discard your changes?"), tr`The edit to ${name} has not been saved.`, [
        { id: "discard", label: tr("Discard"), danger: true }, { id: "keep", label: tr("Keep editing"), primary: true }])
    : await askChoice(tr`Save your changes to ${name}?`, tr("They are lost if you close without saving."), [
        { id: "discard", label: tr("Discard"), danger: true }, { id: "keep", label: tr("Keep editing") },
        { id: "save", label: tr("Save"), primary: true }]);
  if (answer === "save") await saveEdit();
  else if (answer === "discard") { dropFillsFor(editSession.relPath); closeEditModal(); }
  return $("#edit-modal").classList.contains("hidden");
}

// ---------- the app's own dialog ----------
// In place of the browser's alert, confirm and prompt, which name the server's
// address and look like no part of the app. Resolves with the id of the button
// pressed. Esc answers with the choice that changes nothing (the
// non-destructive, non-primary one if there is one). `stack` lays a list of
// destinations out one per row.
const choiceState = { resolve: null, openedAt: 0, back: null, last: Promise.resolve() };

// One question at a time: a second waits for the first to be answered.
function askChoice(title, body, choices, opts = {}) {
  const asked = choiceState.last.then(() => showChoice(title, body, choices, opts));
  choiceState.last = asked;
  return asked;
}

// `value`: the dialog also asks for a name, which starts as this; the answer
// is read from #choice-input.
function showChoice(title, body, choices, { stack = false, value } = {}) {
  $("#choice-title").textContent = title;
  $("#choice-body").textContent = body;
  $("#choice-body").classList.toggle("hidden", !body);
  $("#choice-name").classList.toggle("hidden", value === undefined);
  $("#choice-input").value = value ?? "";
  const wrap = $("#choice-modal .choice-buttons");
  wrap.innerHTML = "";
  wrap.classList.toggle("stack", stack);
  for (const c of choices) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = c.label;
    b.dataset.choice = c.id;
    if (c.primary) b.classList.add("primary");
    if (c.danger) b.classList.add("danger");
    b.addEventListener("click", () => answerChoice(c.id));
    wrap.appendChild(b);
  }
  const safe = choices.find((c) => !c.danger && !c.primary) || choices.find((c) => !c.danger) || choices[0];
  const primary = choices.find((c) => c.primary) || safe;
  $("#choice-modal").dataset.escape = safe.id;
  $("#choice-modal").dataset.enter = primary.id;
  $("#choice-modal").classList.remove("hidden");
  choiceState.back = document.activeElement;
  choiceState.openedAt = performance.now();
  if (value === undefined) wrap.querySelector(`[data-choice="${primary.id}"]`).focus();
  else $("#choice-input").select();
  return new Promise((resolve) => { choiceState.resolve = resolve; });
}

// Something the person has to know, with nothing to choose.
function tell(title, body = "") {
  return askChoice(title, body, [{ id: "ok", label: tr("OK"), primary: true }]);
}

// Whether to go on. `yes` names what is done; one that cannot be taken back
// (`danger`) is never what Enter does.
async function sure(title, body, yes, { danger = false, no = "Cancel" } = {}) {
  return await askChoice(title, body, [
    { id: "no", label: no }, { id: "yes", label: yes, primary: !danger, danger },
  ]) === "yes";
}

// A name for something, or null when it is not given.
async function askName(title, body, value, yes) {
  const answer = await askChoice(title, body, [
    { id: "no", label: tr("Cancel") }, { id: "yes", label: yes, primary: true },
  ], { value });
  return answer === "yes" ? $("#choice-input").value.trim() : null;
}

function answerChoice(id) {
  $("#choice-modal").classList.add("hidden");
  const { resolve, back } = choiceState;
  choiceState.resolve = null;
  if (back?.isConnected) back.focus({ preventScroll: true });
  resolve(id);
}

// The keys while a question is up: Esc is the answer that changes nothing,
// Enter the button in focus, or the primary one from the name; Tab and the
// arrows go from button to button. No other key gets past it.
function choiceKey(e) {
  const dlg = $("#choice-modal"), typing = e.target === $("#choice-input");
  // The key that brought the question up does not answer it too.
  if (e.timeStamp <= choiceState.openedAt || (e.repeat && !typing)) { e.preventDefault(); return; }
  const stops = [...dlg.querySelectorAll("#choice-name:not(.hidden) input, .choice-buttons button")];
  const at = stops.indexOf(document.activeElement);
  const step = e.key === "Tab" ? (e.shiftKey ? -1 : 1)
    : typing ? 0 : { ArrowLeft: -1, ArrowUp: -1, ArrowRight: 1, ArrowDown: 1 }[e.key] || 0;
  if (e.key === "Escape") answerChoice(dlg.dataset.escape);
  else if (e.key === "Enter" || (e.key === " " && !typing)) answerChoice(stops[at]?.dataset.choice || dlg.dataset.enter);
  else if (step) stops[(at + step + stops.length) % stops.length].focus();
  else if (typing) return;
  e.preventDefault();
}

// A reload or a closed tab would drop an unsaved edit the same way.
window.addEventListener("beforeunload", (e) => {
  if (editIsDirty()) { e.preventDefault(); e.returnValue = ""; }
});

// ---------- colour grading ----------
// Mirrors grading.ZONES. A zone is a hue plus a strength, set with two sliders:
// a slider can be typed into, nudged with an arrow key and read at a glance, and
// a dial cannot. The wheel over them shows what sliders cannot: which colour an
// angle is, and how the three hues stand to each other.
const GRADE_ZONES = [
  { k: "shadows",    label: tr("Shadows") },
  { k: "midtones",   label: tr("Midtones") },
  { k: "highlights", label: tr("Highlights") },
];
const GRADE_FIELDS = [
  { k: "hue", label: tr("Hue"), min: 0, max: 359, fine: 1, wrap: 360,   // whole degrees, as grading.normalize keeps them
    hint: tr("The colour to push this region towards, as an angle on the wheel. Click the number to type one. Does nothing until Strength is raised.") },
  { k: "sat", label: tr("Strength"), min: 0, max: 100, zero: true,
    hint: tr("How far to push it. Brightness is untouched at any setting. Not on the scale of Lightroom's Saturation, so go by eye rather than by a number from there.") },
  { k: "lum", label: tr("Luminance"), min: -100, max: 100,
    hint: tr("Lift or drop this region, towards white or black and never past either.") },
];
const GRADE_GLOBALS = [
  { k: "blending", label: tr("Blending"), min: 0, max: 100, dflt: 50,
    hint: tr("How far the three regions reach into each other. Low keeps them apart.") },
  { k: "balance", label: tr("Balance"), min: -100, max: 100, dflt: 0,
    hint: tr("Slides the split between shadows and highlights.") },
];
const gradeState = { zone: "shadows" };

// The wheel has red at the top and runs clockwise, 60 degrees a colour. Its disc
// reaches WHEEL_R in a box 200 across (.grade-disc paints it to the same size).
const WHEEL_R = 70;
const WHEEL_RIM = 0.86;   // grabbed from here out, a drag turns the hue and leaves Strength be
const WHEEL_ANCHORS = [
  [0, tr("Red")], [60, tr("Yellow")], [120, tr("Green")], [180, tr("Cyan")], [240, tr("Blue")], [300, tr("Magenta")],
];
// What a hue is called, below each angle.
const HUE_NAMES = [
  [15, tr("Red")], [38, tr("Orange")], [53, tr("Amber")], [75, tr("Yellow")], [105, tr("Lime")], [135, tr("Green")],
  [160, tr("Mint")], [185, tr("Cyan")], [203, tr("Teal")], [226, tr("Sky blue")], [255, tr("Blue")],
  [285, tr("Violet")], [315, tr("Magenta")], [345, tr("Pink")], [360, tr("Red")],
];
const hueName = (h) => HUE_NAMES.find(([end]) => h < end)[1];
const hueCss = (h) => `hsl(${h} 100% 50%)`;
const wrapHue = (h) => ((Math.round(h) % 360) + 360) % 360;
// The short way round from one hue to another: -179 to 180 degrees.
function hueTurn(from, to) {
  const d = wrapHue(to - from);
  return d > 180 ? d - 360 : d;
}

function currentGrading() { return adjTarget().grading || {}; }
function gradeZoneVals(zone) { return currentGrading()[zone] || {}; }
function gradeZoneTouched(zone) {
  const v = gradeZoneVals(zone);
  return !!(r1(v.sat) || r1(v.lum));
}
function gradeGlobal(k, dflt) {
  const v = currentGrading()[k];
  return v == null ? dflt : r1(v);
}

// A zone's hue, or null while it has none: at 0 with no strength nobody has set it.
function gradeHue(zone) {
  const v = gradeZoneVals(zone);
  return r1(v.hue) || r1(v.sat) ? wrapHue(r1(v.hue)) : null;
}

// The hues a zone can take from the others, worked out rather than found by eye.
// Opposites are 180 degrees apart, and their tints cancel where the two zones
// meet (grading._tint_vector). A midtone goes on the arc between the two
// ends: halfway, or beside one of them, since colours within 60 degrees go
// together. The steps of 15 and 40 are a colour lecture's: orange at 30 with
// sky blue at 210 takes amber at 45, green at 120 or cyan at 170.
function gradeRelations(zone) {
  const hi = gradeHue("highlights"), sh = gradeHue("shadows");
  if (zone !== "midtones") {
    const [label, h] = zone === "shadows" ? [tr("Opposite highlights"), hi] : [tr("Opposite shadows"), sh];
    return [{ label, hue: h === null ? null : wrapHue(h + 180) }];
  }
  let beside = () => null, mid = null;
  if (hi !== null && sh !== null) {
    // Two exact opposites have a middle on either side: the mean of the two
    // numbers is the one taken.
    mid = wrapHue((hi + sh) / 2 + (Math.abs(hi - sh) > 180 ? 180 : 0));
    beside = (h, step) => {
      const turn = hueTurn(h, mid);
      return wrapHue(h + Math.sign(turn) * Math.min(step, Math.abs(turn)));
    };
  }
  return [
    { label: tr("Next to highlights"), hue: beside(hi, 15) },
    { label: tr("Halfway"), hue: mid },
    { label: tr("Next to shadows"), hue: beside(sh, 40) },
  ];
}

function bindGradePanel() {
  const row = (f, attr) =>
    `<label class="look-row" data-${attr}-row="${f.k}" title="${escapeHtml(f.hint)}">` +
    `${sliderName(f)}` +
    `<input type="range" data-${attr}="${f.k}" ${sliderAttrs(f)} />` +
    `<span class="look-val" data-${attr}-val="${f.k}"></span></label>`;
  // The buttons are made once and only relabelled: rebuilt on every change, one
  // pressed while a typed hue was still open went away under the pointer (the
  // press closes the field, which sets the hue) and the click with it.
  $("#grade-zones").innerHTML = GRADE_ZONES.map((z) =>
    `<button type="button" class="grade-zone" data-grade-zone="${z.k}">${z.label}</button>`).join("");
  $("#grade-zones").addEventListener("click", (e) => {
    const b = e.target.closest("[data-grade-zone]");
    if (b) setGradeZone(b.dataset.gradeZone);
  });
  $("#grade-relations").innerHTML = (`<button type="button" class="grade-rel"><span class="hsl-swatch"></span>` +
    `<span class="grade-rel-label"></span><span class="grade-rel-deg"></span></button>`).repeat(3);   // a midtone's
  $("#grade-relations").addEventListener("click", (e) => {
    const b = e.target.closest(".grade-rel");
    if (b) updateGradeZone({ hue: Number(b.dataset.hue) });
  });
  bindGradeWheel();
  const zoneWrap = $("#grade-fields");
  zoneWrap.innerHTML = GRADE_FIELDS.map((f) => row(f, "grade")).join("");
  zoneWrap.addEventListener("input", (e) => {
    const sl = e.target.closest("input[type=range][data-grade]");
    if (sl) updateGradeZone({ [sl.dataset.grade]: parseFloat(sl.value) });
  });
  const globalWrap = $("#grade-globals");
  globalWrap.innerHTML = GRADE_GLOBALS.map((f) => row(f, "gradeg")).join("");
  globalWrap.addEventListener("input", (e) => {
    const sl = e.target.closest("input[type=range][data-gradeg]");
    if (sl) updateGrading({ [sl.dataset.gradeg]: parseFloat(sl.value) });
  });
}

const wheelAt = (deg, r) => {
  const a = deg * Math.PI / 180;
  return [Math.sin(a) * r, -Math.cos(a) * r].map((v) => Number(v.toFixed(2)));
};

function bindGradeWheel() {
  const wheel = $("#grade-wheel");
  wheel.innerHTML = `<div class="grade-disc"></div>` +
    `<svg viewBox="-100 -100 200 200" role="img">` +
    WHEEL_ANCHORS.map(([h, name]) => {
      // Clear of the knob a hand on this very angle has, which would cover it.
      const [sx, sy] = wheelAt(h, 1), side = Math.sign(sx);
      return `<text class="grade-anchor" x="${side * 73}" y="${sy * 90}" data-wheel-hue="${h}"` +
        ` style="text-anchor:${["end", "middle", "start"][side + 1]}">` +
        `<title>${tr`${name}. Click to use ${h}\u00b0`}</title>${h}\u00b0</text>`;
    }).join("") + `<g id="grade-hands"></g></svg>`;
  const at = (e) => {
    const box = wheel.getBoundingClientRect();
    const x = (e.clientX - box.left) / box.width * 200 - 100;
    const y = (e.clientY - box.top) / box.height * 200 - 100;
    return { hue: wrapHue(Math.atan2(x, -y) * 180 / Math.PI), out: Math.hypot(x, y) / WHEEL_R };
  };
  wheel.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    // A typed hue still open is set as its field closes. Close it first, or the
    // old number would land after the wheel's and take it back.
    document.activeElement.blur();
    const anchor = e.target.closest("[data-wheel-hue]");
    if (anchor) { updateGradeZone({ hue: Number(anchor.dataset.wheelHue) }); return; }
    const hand = e.target.closest("[data-hand]");
    if (hand) setGradeZone(hand.dataset.hand);
    wheel.setPointerCapture(e.pointerId);
    // Inside the disc, how far out is the Strength, as on Lightroom's wheels.
    const rimOnly = at(e).out >= WHEEL_RIM;
    const move = (ev) => {
      const { hue, out } = at(ev);
      updateGradeZone(rimOnly ? { hue } : { hue, sat: Math.round(Math.min(1, out) * 100) });
    };
    const up = () => {
      wheel.removeEventListener("pointermove", move);
      wheel.removeEventListener("pointerup", up);
      wheel.removeEventListener("pointercancel", up);
      settleDrag();
    };
    wheel.addEventListener("pointermove", move);
    wheel.addEventListener("pointerup", up);
    wheel.addEventListener("pointercancel", up);
    if (!hand) move(e);   // a hand is picked up where it is
  });
}

// Each zone is a hand on the wheel: where it points is the hue, how far it
// reaches the strength. Two opposites make one straight line.
function renderGradeWheel() {
  const hands = GRADE_ZONES
    .map((z) => ({ ...z, hue: gradeHue(z.k), sat: r1(gradeZoneVals(z.k).sat), on: z.k === gradeState.zone }))
    .filter((z) => z.hue !== null)
    .sort((a, b) => a.on - b.on);   // the one being set is drawn over the others
  const says = (z) => `${z.label}: ${z.hue}\u00b0 ${hueName(z.hue)}, strength ${z.sat}`;
  $("#grade-hands").innerHTML = hands.map((z) => {
    const [x, y] = wheelAt(z.hue, z.sat / 100 * WHEEL_R), [mx, my] = wheelAt(z.hue, WHEEL_R);
    return `<g class="grade-hand${z.on ? " on" : ""}" data-hand="${z.k}"><title>${says(z)}</title>` +
      (z.sat ? `<line x1="0" y1="0" x2="${x}" y2="${y}"/><circle class="tip" cx="${x}" cy="${y}" r="3.5"/>` : "") +
      `<circle class="knob" cx="${mx}" cy="${my}" r="9" style="--hue:${hueCss(z.hue)}"/>` +
      `<text x="${mx}" y="${my}">${z.label[0]}</text></g>`;
  }).join("");
  $("#grade-wheel svg").setAttribute("aria-label",
    tr`Hue wheel. ${hands.length ? hands.map(says).join(tr(". ")) : tr("No colours yet")}`);

  const hue = gradeHue(gradeState.zone), sat = r1(gradeZoneVals(gradeState.zone).sat);
  $("#grade-now").innerHTML = hue === null ? `<span class="grade-now-note">${tr("No colour yet")}</span>`
    : `<span class="hsl-swatch" style="background:${hueCss(hue)}"></span>` +
      `<b>${hue}\u00b0</b> ${hueName(hue)}` +
      // A hue with no strength behind it is a setting, not a change: say so.
      (sat ? "" : `<span class="grade-now-note">${tr("Raise Strength to see it")}</span>`);
  const rels = gradeRelations(gradeState.zone);
  $$("#grade-relations .grade-rel").forEach((b, i) => {
    const rel = rels[i];
    b.classList.toggle("hidden", !rel);
    if (!rel) return;
    b.disabled = rel.hue === null;
    b.classList.toggle("on", rel.hue !== null && rel.hue === hue);
    b.dataset.hue = rel.hue ?? "";
    b.querySelector(".hsl-swatch").style.background = rel.hue === null ? "" : hueCss(rel.hue);
    b.querySelector(".grade-rel-label").textContent = rel.label;
    b.querySelector(".grade-rel-deg").textContent = rel.hue === null ? "" : `${rel.hue}\u00b0`;
    b.title = rel.hue !== null ? tr`Use ${hueName(rel.hue)}, ${rel.hue}\u00b0`
      : gradeState.zone === "midtones" ? tr("Give the shadows and the highlights a hue first")
        : (gradeState.zone === "shadows" ? tr("Give the highlights a hue first") : tr("Give the shadows a hue first"));
  });
}

function setGradeZone(zone) {
  gradeState.zone = zone;
  renderGradePanel();
  syncGuideStep();
}

function renderGradePanel() {
  const touched = GRADE_ZONES.filter((z) => gradeZoneTouched(z.k)).length;
  $("#grade-summary-state").textContent =
    touched ? plural(touched, "zone") : "";
  $$("#grade-zones .grade-zone").forEach((b) => {
    b.classList.toggle("active", b.dataset.gradeZone === gradeState.zone);
    b.classList.toggle("touched", gradeZoneTouched(b.dataset.gradeZone));
  });
  renderGradeWheel();
  const vals = gradeZoneVals(gradeState.zone);
  for (const f of GRADE_FIELDS) {
    const v = r1(vals[f.k]);
    const sl = $(`#grade-fields input[data-grade="${f.k}"]`);
    sl.value = v;
    paintSlider(sl);   // set here, not dragged: the fill is not redrawn on its own
    $(`#grade-fields [data-grade-val="${f.k}"]`).textContent = fmtSlider(sl, v) + (f.k === "hue" ? "\u00b0" : "");
  }
  for (const f of GRADE_GLOBALS) {
    const v = gradeGlobal(f.k, f.dflt);
    const sl = $(`#grade-globals input[data-gradeg="${f.k}"]`);
    sl.value = v;
    paintSlider(sl);
    $(`#grade-globals [data-gradeg-val="${f.k}"]`).textContent = fmtSlider(sl, v);
  }
  $("#grade-reset").disabled = gradeHue(gradeState.zone) === null && !gradeZoneTouched(gradeState.zone);
}

// What is held while editing is more than what counts as an edit. A hue typed
// before its Strength, or Blending set before any colour, changes nothing yet
// (canonGrading says so, and the server drops it on save), but it has to stay:
// it used to go back to 0 at once, and raising Strength next tinted the photo red.
function heldGrading(g) {
  const set = GRADE_ZONES.some((z) => GRADE_FIELDS.some((f) => r1((g[z.k] || {})[f.k])))
    || GRADE_GLOBALS.some((f) => g[f.k] != null && r1(g[f.k]) !== f.dflt);
  return set ? g : null;
}

function updateGrading(patch) {
  adjTarget().grading = heldGrading({ ...currentGrading(), ...patch });
  renderGradePanel();
  setEditDirty();
  previewDuringDrag();
}

function updateGradeZone(patch) {
  const next = cloneGrading(currentGrading()) || {};
  next[gradeState.zone] = { ...gradeZoneVals(gradeState.zone), ...patch };
  adjTarget().grading = heldGrading(next);
  renderGradePanel();
  setEditDirty();
  previewDuringDrag();
}

// ---------- colour mixer ----------
// Mirrors editing.HSL_BANDS and its centres. The swatch is only a label: the
// server interpolates between the centres, so a hue halfway between two bands
// is moved by a mix of both rather than by whichever button is highlighted.
const HSL_BANDS = [
  { k: "red",     label: tr("Red"),     swatch: "#e04a4a" },
  { k: "orange",  label: tr("Orange"),  swatch: "#e0903a" },
  { k: "yellow",  label: tr("Yellow"),  swatch: "#d4c33a" },
  { k: "green",   label: tr("Green"),   swatch: "#4aba5a" },
  { k: "aqua",    label: tr("Aqua"),    swatch: "#3ec0c0" },
  { k: "blue",    label: tr("Blue"),    swatch: "#4a7ade" },
  { k: "purple",  label: tr("Purple"),  swatch: "#9a5ade" },
  { k: "magenta", label: tr("Magenta"), swatch: "#d94aa8" },
];
const HSL_FIELDS = [
  { k: "hue", label: tr("Hue"),
    hint: tr("Rotates this band around the colour circle, up to 30 degrees.") },
  { k: "sat", label: tr("Saturation"),
    hint: tr("How much of this colour there is. At -100 the band goes grey.") },
  { k: "lum", label: tr("Luminance"),
    hint: tr("Brighter or darker, as an exposure change on this colour. Greys and near-greys are left alone.") },
  { k: "clean", label: tr("Clean"), min: 0,
    hint: tr("Takes this colour's opposite out of it, as Clean in the Colour panel does to every colour.") },
];
const hslState = { band: "red", built: false };

function currentHsl() { return adjTarget().hsl || {}; }
function hslBandVals(band) { return currentHsl()[band] || {}; }
function hslBandTouched(band) {
  const v = hslBandVals(band);
  return HSL_FIELDS.some((f) => r1(v[f.k]) !== 0);
}

function buildHslFields() {
  if (hslState.built) return;
  const wrap = $("#hsl-fields");
  if (!wrap) return;
  wrap.innerHTML = HSL_FIELDS.map((f) =>
    `<label class="look-row" title="${escapeHtml(f.hint)}">` +
    `${sliderName(f)}` +
    `<input type="range" data-hsl="${f.k}" ${sliderAttrs({ min: f.min ?? -100, max: 100, zero: true })} />` +
    `<span class="look-val" data-hsl-val="${f.k}"></span></label>`).join("");
  wrap.addEventListener("input", (e) => {
    const sl = e.target.closest("input[type=range][data-hsl]");
    if (!sl) return;
    updateHsl({ [sl.dataset.hsl]: parseFloat(sl.value) });
  });
  hslState.built = true;
}

function renderHslPanel() {
  if (!$("#hsl-fields")) return;
  buildHslFields();
  const touched = HSL_BANDS.filter((b) => hslBandTouched(b.k)).length;
  // Only the colours something is done to, as the server keeps them.
  const picked = currentPoints().filter((q) => HSL_FIELDS.some((f) => r1(q[f.k]) !== 0)).length;
  $("#hsl-summary-state").textContent = [
    touched ? plural(touched, "band") : "",
    picked ? plural(picked, "colour") : "",
  ].filter(Boolean).join(tr(", "));
  $("#hsl-bands").innerHTML = HSL_BANDS.map((b) =>
    `<button type="button" class="hsl-band${b.k === hslState.band ? " active" : ""}` +
    `${hslBandTouched(b.k) ? " touched" : ""}" data-band="${b.k}" title="${b.label}">` +
    `<span class="hsl-swatch" style="background:${b.swatch}"></span>` +
    `<span class="hsl-band-label">${b.label}</span></button>`).join("");
  $$("#hsl-bands .hsl-band").forEach((btn) => {
    btn.addEventListener("click", () => {
      hslState.band = btn.dataset.band;
      renderHslPanel();
    });
  });
  const vals = hslBandVals(hslState.band);
  for (const f of HSL_FIELDS) {
    const v = r1(vals[f.k]);
    const sl = $(`#hsl-fields input[data-hsl="${f.k}"]`);
    sl.value = v;
    paintSlider(sl);   // set here, not dragged: the fill is not redrawn on its own
    $(`#hsl-fields [data-hsl-val="${f.k}"]`).textContent = fmtSlider(sl, v);
  }
  $("#hsl-reset").disabled = !hslBandTouched(hslState.band);
  renderPointsPanel();
}

function updateHsl(patch) {
  const next = cloneHsl(currentHsl()) || {};
  const band = { ...hslBandVals(hslState.band), ...patch };
  // Drop what is back at neutral, so the edit returns to genuinely neutral
  // instead of carrying a band full of zeroes around.
  for (const f of HSL_FIELDS) if (!Math.round(band[f.k] || 0)) delete band[f.k];
  if (Object.keys(band).length) next[hslState.band] = band;
  else delete next[hslState.band];
  adjTarget().hsl = Object.keys(next).length ? next : null;
  renderHslPanel();
  setEditDirty();
  previewDuringDrag();
}

// ---------- picked colours ----------
// Mirrors editing.POINTS_MAX and the colour range's default (rangemask
// COLOR_DEFAULT). A picked colour is the colour under the eyedropper, read off
// the photo as shot, and moves what is that colour by a band's four values.
const POINTS_MAX = 8;
const POINT_RANGE_NEW = 40;
const POINT_FIELDS = [
  { k: "range", label: tr("Range"), min: 0,
    hint: tr("How near a colour has to be to the picked one to move with it. Low takes that exact colour; high takes its whole family.") },
  ...HSL_FIELDS,
];
const pointState = { sel: -1, built: false };

function currentPoints() { return adjTarget().points || []; }

function buildPointFields() {
  if (pointState.built) return;
  const wrap = $("#point-fields");
  if (!wrap) return;
  wrap.innerHTML = POINT_FIELDS.map((f) =>
    `<label class="look-row" title="${escapeHtml(f.hint)}">` +
    `${sliderName(f)}` +
    `<input type="range" data-point="${f.k}" ${sliderAttrs({ min: f.min ?? -100, max: 100, zero: f.k !== "range" })} />` +
    `<span class="look-val" data-point-val="${f.k}"></span></label>`).join("") +
    `<label class="point-on"><input type="checkbox" id="point-enabled" /> ${tr("On")}</label>`;
  wrap.addEventListener("input", (e) => {
    const sl = e.target.closest("input[type=range][data-point]");
    if (sl) updatePoint({ [sl.dataset.point]: parseFloat(sl.value) });
  });
  $("#point-enabled").addEventListener("change", (e) => updatePoint({ enabled: e.target.checked }));
  pointState.built = true;
}

function renderPointsPanel() {
  if (!$("#point-list")) return;
  buildPointFields();
  const list = currentPoints();
  if (pointState.sel >= list.length) pointState.sel = list.length - 1;
  $("#point-list").innerHTML = list.map((p, i) => {
    const [r, g, b] = p.color;
    return `<button type="button" class="hsl-band${i === pointState.sel ? " active" : ""}` +
      `${p.enabled === false ? " off" : ""}" data-point-idx="${i}" ` +
      `title="${tr`Colour ${i + 1}, as shot (before any edit): rgb ${r}, ${g}, ${b}`}">` +
      `<span class="hsl-swatch" style="background:rgb(${r},${g},${b})"></span>` +
      `<span class="hsl-band-label">${i + 1}</span></button>`;
  }).join("");
  $$("#point-list .hsl-band").forEach((btn) => {
    btn.addEventListener("click", () => {
      pointState.sel = Number(btn.dataset.pointIdx);
      renderPointsPanel();
    });
  });
  $("#point-pick").disabled = list.length >= POINTS_MAX;
  const p = list[pointState.sel];
  $("#point-fields").classList.toggle("hidden", !p);
  $("#point-remove").classList.toggle("hidden", !p);
  if (!p) return;
  for (const f of POINT_FIELDS) {
    const v = r1(f.k === "range" ? (p.range ?? POINT_RANGE_NEW) : p[f.k]);
    const sl = $(`#point-fields input[data-point="${f.k}"]`);
    sl.value = v;
    paintSlider(sl);
    $(`#point-fields [data-point-val="${f.k}"]`).textContent = fmtSlider(sl, v);
  }
  $("#point-enabled").checked = p.enabled !== false;
}

function updatePoint(patch) {
  const list = currentPoints().map((q) => ({ ...q }));
  if (!list[pointState.sel]) return;
  Object.assign(list[pointState.sel], patch);
  adjTarget().points = list;
  renderHslPanel();
  setEditDirty();
  previewDuringDrag();
}

function removePoint() {
  const list = currentPoints().filter((_, i) => i !== pointState.sel);
  adjTarget().points = list.length ? list : null;
  pointState.sel = Math.min(pointState.sel, list.length - 1);
  renderHslPanel();
  setEditDirty();
  fetchEditPreview(true);
}

async function pickPoint(f) {
  if (!editSession.relPath) return;
  setEditTool(null);
  $("#edit-status").textContent = tr("reading the colour\u2026");
  try {
    // Read off the photo as shot, as the white balance is: that is what a
    // picked colour selects on, so a later white balance cannot move it.
    const res = await fetch("/api/edit/sample", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ rel_path: editSession.relPath, x: f.x, y: f.y, edit: opticsPayload() }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      $("#edit-status").textContent = trs(err.detail) || tr`colour pick failed: ${res.status}`;
      return;
    }
    const { color } = await res.json();
    const list = currentPoints().slice(0, POINTS_MAX - 1);
    list.push({ color, range: POINT_RANGE_NEW, enabled: true });
    adjTarget().points = list;
    pointState.sel = list.length - 1;
    $("#edit-hsl-group").open = true;
    renderPointsPanel();
    $("#edit-status").textContent = "";
  } catch { $("#edit-status").textContent = tr("colour pick error"); }
}

// ---------- film emulation ----------
// The panel is deliberately a short list: pick a stock, then the four things
// worth pushing per photo. The rest of the chain's parameters live in the stock
// definitions on the server, where they belong.
const FILM_DEFAULT = {
  enabled: false, stock: "", emulsion: "", strength: 100,
  contrast: 45, toe: 40, shoulder: 45,
  crosstalk: 25, warmth: 0, split: 0,
  halation: 30, halation_radius: 35, halation_color: 50, halation_threshold: 70,
  grain: 35, grain_size: 40, grain_rough: 55, grain_tone: -25, grain_color: 20, grain_skin: 50,
};

const FILM_FIELDS = [
  { k: "strength",        label: tr("Strength"),   min: 0,    max: 100, hint: tr("How far towards the film response to go.") },
  { k: "contrast",        label: tr("Curve"),      min: 0,    max: 100, hint: tr("How much of the characteristic response to apply. At zero the tone is untouched.") },
  { k: "toe",             label: tr("· toe"),      min: 0,    max: 100, hint: tr("How pronounced the shadow roll-off is. Zero leaves the curve straight.") },
  { k: "shoulder",        label: tr("· shoulder"), min: 0,    max: 100, hint: tr("How pronounced the highlight roll-off is: film's highlight retention. Zero leaves the curve straight.") },
  { k: "crosstalk",       label: tr("Crosstalk"),  min: 0,    max: 100, hint: tr("Dye layers absorbing outside their own band, in density space. Half of what people call film colour.") },
  { k: "split",           label: tr("· crossover"), min: -100, max: 100, hint: tr("Which way the shadows and the highlights part company.") },
  { k: "warmth",          label: tr("· warmth"),   min: -100, max: 100, hint: tr("A density offset, so it acts like a filter over the lamp.") },
  { k: "halation",        label: tr("Halation"),   min: 0,    max: 100, hint: tr("Light scattering off the film base and re-exposing from behind. Strongest in red because that layer sits deepest.") },
  { k: "halation_radius", label: tr("· radius"),   min: 0,    max: 100, hint: tr("Relative to the frame, so the preview is the export.") },
  { k: "halation_color",  label: tr("· colour"),   min: 0,    max: 100, pv: 3, hint: tr("From deep red at 0, through the usual orange at 50, to yellow at 100.") },
  { k: "halation_threshold", label: tr("· threshold"), min: 0, max: 100, pv: 3, hint: tr("How bright a light has to be before it bleeds. Lower lets more of the frame glow, towards a haze over everything bright.") },
  { k: "grain",           label: tr("Grain"),      min: 0,    max: 100, hint: tr("How grainy. On a datasheet stock the grain is in each layer of the negative, and the scan or the print shows it through its own curve.") },
  { k: "grain_size",      label: tr("· size"),     min: 0,    max: 100, hint: tr("Crystal size, fixed against the frame, so it will not turn to sand in a thumbnail.") },
  { k: "grain_rough",     label: tr("· structure"), min: 0,   max: 100, hint: tr("How much the grain clumps. At zero it is closer to sensor noise.") },
  { k: "grain_tone",      label: tr("· tone"),     min: -100, max: 100, pv: 3, hint: tr("Where the grain is strongest: \u2212 in the shadows, + in the highlights. Faces and skies sit bright, so \u2212 keeps them cleaner. On a datasheet stock it tilts the stock's own grain.") },
  { k: "grain_color",     label: tr("· colour"),   min: 0,    max: 100, pv: 3, hint: tr("How much of each dye layer's grain is its own. At zero the grain is grey; all its own looks like colour noise.") },
  { k: "grain_skin",      label: tr("Protect skin"), min: 0,  max: 100, pv: 3, hint: tr("Less grain on faces and necks, found by the face model. At 100 skin keeps none.") },
];

const filmState = { stocks: [], emulsions: [], defaults: null };

async function loadFilmStocks() {
  const res = await fetch("/api/film/stocks", { cache: "no-store" });
  if (!res.ok) return;
  const info = await res.json();
  filmState.stocks = info.stocks || [];
  filmState.emulsions = info.emulsions || [];
  filmState.defaults = info.defaults || null;
  renderFilmPanel();
}

function currentFilm() {
  // The stock list loads at boot, before any photo is open, so this has to cope
  // with there being no edit yet.
  const e = adjTarget();
  return { ...FILM_DEFAULT, ...((e && e.film) || {}) };
}

function buildFilmFields() {
  const wrap = $("#film-fields");
  if (wrap.dataset.built) return;
  wrap.dataset.built = "1";
  wrap.innerHTML = FILM_FIELDS.map((f) =>
    `<label class="look-row" data-film-row="${f.k}" title="${escapeHtml(f.hint)}">` +
    `${sliderName(f)}` +
    `<input type="range" data-film="${f.k}" ${sliderAttrs(f)} />` +
    `<span class="look-val" data-film-val="${f.k}"></span></label>`).join("");
  wrap.addEventListener("input", (e) => {
    const sl = e.target.closest("input[type=range][data-film]");
    if (!sl) return;
    // Touching a slider means this is no longer that stock, it is yours.
    updateFilm({ [sl.dataset.film]: parseFloat(sl.value), stock: "" });
  });
}

// ---------- portrait (skin, eyes and teeth, face and body shape) ----------
// The faces come from the server (portrait.analyze on the corrected frame) and
// are only fetched once the panel is opened, so a photo nobody retouches never
// runs the face model.
// `selected` is the index of the face whose own settings the sliders show,
// or null for the panel's (every face without its own).
const portraitState = { faces: null, rel: null, key: "", selected: null };
// Mirrors portrait.DEFAULT_PORTRAIT, every one neutral at 0: the skin, eyes and
// teeth are 0..100, the face's shape and the body's -100..100 (reshape.SHAPE_KEYS,
// bodyshape.KEYS).
const FACE_SHAPE_KEYS = ["eye_size", "face_width", "jaw_width", "chin_length", "nose_width", "mouth_width"];
const BODY_SHAPE_KEYS = ["body_width", "shoulders", "waist", "arms", "legs", "leg_length", "head_size"];
const PORTRAIT_KEYS = ["skin_tone", "smooth", "wrinkles", "dark_circles", "neck", "teeth", "eyes", "stray_hair", "clothes",
                       ...FACE_SHAPE_KEYS, ...BODY_SHAPE_KEYS];
// What the panel's summary calls each, when it is set.
const PORTRAIT_SHORT = { skin_tone: tr("skin tone"), smooth: tr("smooth"), wrinkles: tr("wrinkles"), dark_circles: tr("circles"),
                         neck: tr("neck"), teeth: tr("teeth"), eyes: tr("eyes"), stray_hair: tr("stray hair"),
                         clothes: tr("clothes"), eye_size: tr("eye size"),
                         face_width: tr("face"), jaw_width: tr("jaw"), chin_length: tr("chin"),
                         nose_width: tr("nose"), mouth_width: tr("mouth"),
                         body_width: tr("body"), shoulders: tr("shoulders"), waist: tr("waist"), arms: tr("arms"),
                         legs: tr("legs"), leg_length: tr("leg length"), head_size: tr("head") };

async function loadPortraitFaces() {
  const key = `${editSession.relPath}#${JSON.stringify(opticsPayload())}`;
  if (portraitState.key === key && portraitState.faces) return;
  portraitState.key = key;
  portraitState.faces = null;
  closeOpenEyes();
  $("#portrait-faces").textContent = tr("finding faces…");
  const res = await fetch("/api/edit/faces", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ rel_path: editSession.relPath, edit: opticsPayload() }),
  });
  if (!res.ok) { $("#portrait-faces").textContent = tr`face search failed: ${res.status}`; return; }
  if (portraitState.key !== key) return;        // moved on to another photo meanwhile
  portraitState.faces = (await res.json()).faces;
  renderPortraitPanel();
  drawOverlay();
}

// A face's own settings (portrait.py, faceparams.py): entries under
// portrait.faces, each the centre of the face's box ("at") and its values,
// all of them, in place of the panel's. Found by place, as the server finds
// them: within half the face's width, the nearest.
function portraitSet(p) {
  return !!p && (PORTRAIT_KEYS.some((k) => p[k]) || (p.faces || []).length > 0);
}
// The panel, and every face's own settings, without the values of `keys`.
function portraitWithout(p, keys) {
  const drop = (o) => Object.fromEntries(Object.entries(o).filter(([k]) => !keys.includes(k)));
  const out = drop(clonePortrait(p));
  if (out.faces) out.faces = out.faces.map(drop);
  return portraitSet(out) ? out : null;
}
function portraitHas(p, keys) {
  return !!p && [p, ...(p.faces || [])].some((o) => keys.some((k) => o[k]));
}
function clonePortrait(p) {
  const out = { ...p };
  if (p.faces) out.faces = p.faces.map((f) => ({ ...f, at: f.at.slice() }));
  return out;
}
function canonPortrait(p) {
  if (!portraitSet(p)) return "";
  const vals = (o) => PORTRAIT_KEYS.map((k) => o[k] || 0);
  return JSON.stringify([vals(p), (p.faces || []).map((f) => [f.at, vals(f)])]);
}
function faceCentre(f) { return [f.box[0] + f.box[2] / 2, f.box[1] + f.box[3] / 2]; }
function faceEntry(p, face) {
  const W = editSession.natural.w || 1, H = editSession.natural.h || 1;
  const [cx, cy] = faceCentre(face);
  let best = null, bestD = Infinity;
  for (const f of (p && p.faces) || []) {
    const d = Math.hypot((f.at[0] - cx) * W, (f.at[1] - cy) * H);
    if (d <= 0.5 * face.box[2] * W && d < bestD) { best = f; bestD = d; }
  }
  return best;
}
// What the sliders show and change: the selected face's own entry, or the
// panel (also for a selected face that has none yet; changing a slider then
// gives it one, starting from the panel's values).
function portraitTarget() {
  const p = editSession.edit.portrait || {};
  const face = portraitState.selected != null && portraitState.faces
    ? portraitState.faces[portraitState.selected] : null;
  return { p, face, entry: face ? faceEntry(p, face) : null };
}

function portraitSummary() {
  const p = editSession.edit.portrait;
  const on = PORTRAIT_KEYS.filter((k) => p && p[k]).map((k) => PORTRAIT_SHORT[k]);
  const own = (p && p.faces && p.faces.length) || 0;
  const parts = [...(on.length ? [on.join(tr(", "))] : []),
                 ...(own ? [tr`${plural(own, "face")} on their own`] : [])];
  return parts.join(tr(", "));
}

function renderPortraitTarget() {
  const faces = portraitState.faces || [];
  if (portraitState.selected != null && portraitState.selected >= faces.length) portraitState.selected = null;
  const { face, entry } = portraitTarget();
  const sel = portraitState.selected;
  $("#portrait-target").innerHTML = faces.length < 1 ? "" :
    `<button type="button" data-face="all" class="${sel == null ? "active" : ""}">${tr("All faces")}</button>`
    + faces.map((f, i) => {
      const own = faceEntry(editSession.edit.portrait, f) ? " own" : "";
      return `<button type="button" data-face="${i}" class="${sel === i ? "active" : ""}${own}"`
        + ` title="${own ? tr("Has its own settings") : tr("Follows All faces")}">${i + 1}</button>`;
    }).join("");
  const note = $("#portrait-target-note");
  if (face == null) {
    note.textContent = faces.length > 1
      ? tr("For every face without its own settings. Click a face on the photo, or a number, to set it apart.") : "";
    $("#portrait-target-reset").classList.add("hidden");
  } else if (entry) {
    note.textContent = tr`Face ${sel + 1} has its own settings; All faces leaves it alone.`;
    $("#portrait-target-reset").classList.remove("hidden");
  } else {
    note.textContent = tr`Face ${sel + 1} follows All faces. Moving a slider gives it its own settings.`;
    $("#portrait-target-reset").classList.add("hidden");
  }
}

function selectPortraitFace(i) {
  portraitState.selected = i;
  if (openEyesState.face !== i) closeOpenEyes();
  renderPortraitPanel();
  drawOverlay();
}

// A click on a face's box while the panel is open selects that face. Faces
// overlap rarely; the smallest box under the click wins.
// A smaller head or longer legs move a face from where it was found; the last render
// says where to.
function shownFaceBox(i) {
  const at = editSession.faceBoxes;
  return at && at.length === portraitState.faces.length ? at[i] : portraitState.faces[i].box;
}
function portraitFaceAt(f) {
  // A box that is not drawn is not a target either: clicks go to the photo.
  if (!portraitShown() || !portraitState.faces || !editSession.showFaces) return -1;
  let hit = -1, area = Infinity;
  portraitState.faces.forEach((face, i) => {
    const [x, y, w, h] = shownFaceBox(i);
    if (f.x >= x && f.x <= x + w && f.y >= y && f.y <= y + h && w * h < area) { hit = i; area = w * h; }
  });
  return hit;
}

function renderPortraitPanel() {
  if (!$("#portrait-smooth") || !editSession.edit) return;
  renderPortraitTarget();
  const { p, entry } = portraitTarget();
  const src = entry || p;
  for (const k of PORTRAIT_KEYS) {
    const v = src[k] || 0;
    $(`#portrait-${k}`).value = v;
    $(`#portrait-${k}-val`).textContent = fmtSlider($(`#portrait-${k}`), v);
  }
  $("#portrait-summary-state").textContent = portraitSummary();
  const faces = portraitState.faces;
  if (faces) {
    $("#portrait-faces").textContent = faces.length
      ? tr`${plural(faces.length, "face")} found`
      : tr("No faces found. Faces have to be at least a few percent of the frame.");
    for (const k of PORTRAIT_KEYS) $(`#portrait-${k}`).disabled = !faces.length;
  }
  renderOpenEyes();
}

async function removeBlemishes() {
  const status = $("#portrait-faces");
  status.textContent = tr("looking for blemishes at full resolution…");
  const res = await fetch("/api/edit/blemishes", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ rel_path: editSession.relPath, edit: opticsPayload() }),
  });
  if (!res.ok) { status.textContent = tr`blemish search failed: ${res.status}`; return; }
  const { ops, faces } = await res.json();
  // Skip any already covered by a spot, so pressing it twice does not stack.
  const have = healOps();
  let fresh = ops.filter((o) => !have.some((h) => h.kind === "spot"
    && Math.hypot(h.points[0][0] - o.points[0][0], h.points[0][1] - o.points[0][1]) < Math.max(h.radius, o.radius)));
  if (fresh.length && $("#portrait-blemish-ai").checked) {
    if (!(await needModel("aifill"))) { status.textContent = ""; return; }
    status.textContent = tr`filling ${pluralPhrase(fresh.length, "blemish", "blemishes")} with AI fill…`;
    const made = await fetch("/api/edit/fill", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ rel_path: editSession.relPath, ops: fresh, edit: framePayload(), model: "aifill" }),
    });
    if (!made.ok) { status.textContent = tr`AI fill failed: ${made.status} ${await made.text()}`; return; }
    fresh = (await made.json()).ops;
  }
  if (fresh.length) {
    setHealOps([...have, ...fresh]);
    repairChanged();
    // Open the list they went into, so each one can be seen and taken out.
    $("#edit-repair-group").open = true;
  }
  status.textContent = !faces ? tr("No faces found.")
    : fresh.length === 1 ? tr("removed 1 blemish; it is a spot in Heal & red eye")
    : fresh.length ? tr`removed ${fresh.length} blemishes; they are spots in Heal & red eye`
    : ops.length ? tr("those are already removed") : tr("No blemishes found.");
  guideMarkBlemishes();
}

function drawPortraitFaces(ctx, mr) {
  if (!portraitShown() || !portraitState.faces || !editSession.showFaces) return;
  const many = portraitState.faces.length > 1;
  ctx.save();
  ctx.font = "600 12px system-ui, sans-serif";
  portraitState.faces.forEach((f, i) => {
    const [x, y, w, h] = shownFaceBox(i);
    const px = fx2px(mr, x), py = fy2px(mr, y);
    const selected = portraitState.selected === i;
    const own = !!faceEntry(editSession.edit.portrait, f);
    // Dashed: like the rest. Solid: has settings of its own. Heavy: the one being set.
    ctx.setLineDash(selected || own ? [] : [6, 5]);
    ctx.lineWidth = selected ? 2.5 : 1.2;
    ctx.strokeStyle = selected ? "#fff" : "rgba(255,255,255,0.75)";
    ctx.shadowColor = "rgba(0,0,0,0.6)";
    ctx.shadowBlur = 2;
    ctx.strokeRect(px, py, w * mr.w, h * mr.h);
    ctx.shadowBlur = 0;
    if (many || own || selected) {
      const label = own ? tr`${i + 1}, its own` : `${i + 1}`;
      const tw = ctx.measureText(label).width + 10;
      ctx.fillStyle = selected ? "#fff" : "rgba(0,0,0,0.6)";
      ctx.fillRect(px, py - 18, tw, 18);
      ctx.fillStyle = selected ? "#141414" : "#fff";
      ctx.fillText(label, px + 5, py - 5);
    }
  });
  ctx.restore();
}

// ----- open eyes -----
//
// A person's own eyes from another photo where they are open (openeyes.py). The
// strip shows the face as shot and the photos that fit it, best first; picking one
// puts a repair on the photo, which the repairs list can switch off or remove like
// any other, and picking the face as shot takes it off again.
const openEyesState = { key: "", face: null, found: null, busy: null, note: "" };

// The repair that opened a face's eyes: the one that lies on the face.
function eyesOpOf(face) {
  const [x, y, w, h] = face.box;
  return healOps().find((op) => {
    if (!op.fill || op.fill.model !== "eyes") return false;
    const [x0, y0, x1, y1] = op.fill.box;
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    return cx > x && cx < x + w && cy > y && cy < y + h;
  });
}

// The face the button is about: the one picked, the only one, or else the first
// whose eyes are still shut, or then the first whose eyes were opened.
function openEyesFace() {
  const faces = portraitState.faces || [];
  if (portraitState.selected != null) return portraitState.selected;
  if (faces.length === 1) return 0;
  const shut = faces.findIndex((f) => f.shut && !eyesOpOf(f));
  const face = shut < 0 ? faces.findIndex(eyesOpOf) : shut;
  return face < 0 ? null : face;
}

function openEyesNote() {
  const faces = portraitState.faces || [], { note, found, face } = openEyesState;
  if (note) return note;
  if (found) return eyesOpOf(faces[face]) ? tr("Listed as a repair under Heal & red eye.") : tr`Pick the eyes
    for ${openEyesWho()}.`;
  const shut = faces.flatMap((f, i) => (f.shut && !eyesOpOf(f) ? [i + 1] : []));
  if (!shut.length) return "";
  return faces.length === 1 ? tr("The eyes look shut here.")
    : shut.length === 1 ? tr`Face ${shut[0]}'s eyes look shut here.`
      : tr`The eyes of faces ${shut.join(tr(", "))} look shut here.`;
}

function openEyesWho() {
  return portraitState.faces.length > 1 ? tr`face ${openEyesState.face + 1}` : tr("this person");
}

function closeOpenEyes() {
  Object.assign(openEyesState, { key: "", face: null, found: null, busy: null, note: "" });
}

function renderOpenEyes() {
  const faces = portraitState.faces || [];
  $("#open-eyes").disabled = !faces.length;
  $("#open-eyes-note").textContent = openEyesNote();
  const strip = $("#open-eyes-strip");
  const { found, face, busy } = openEyesState;
  strip.classList.toggle("hidden", !found);
  if (!found) { strip.innerHTML = ""; return; }
  const op = eyesOpOf(faces[face]);
  const tile = (k, image, label, title, active) =>
    `<button type="button" data-eyes="${k}" class="${active ? "active" : ""}${busy === k ? " busy" : ""}"`
    + ` aria-pressed="${active}" title="${escapeHtml(title)}"><img src="${image}" alt="" /><span>${escapeHtml(label)}</span></button>`;
  strip.innerHTML = tile(-1, found.image, tr("As shot"), tr("The eyes as they are in this photo"), !op)
    + found.photos.map((q, k) => tile(k, q.image, `${q.rel_path.split("/").pop()}${eyesApart(q.seconds)}`,
      tr`Use the eyes from ${q.rel_path}`, !!op && op.fill.source === q.rel_path)).join("");
}

function eyesApart(seconds) {
  if (seconds == null) return "";
  const apart = seconds < 90 ? tr`${Math.round(seconds)} s` : seconds < 5400 ? tr`${Math.round(seconds / 60)} min`
    : seconds < 129600 ? tr`${Math.round(seconds / 3600)} h` : tr`${Math.round(seconds / 86400)} days`;
  return ` · ${tr`${apart} apart`}`;
}

async function findOpenEyes() {
  const face = openEyesFace();
  if (face == null) {
    openEyesState.note = tr("Click a face on the photo, then Open eyes.");
    renderOpenEyes();
    return;
  }
  if (openEyesState.found && openEyesState.face === face) { closeOpenEyes(); renderOpenEyes(); return; }
  if (!(await needModel("eyes"))) return;
  const rel = editSession.relPath, key = `${rel}#${face}#${JSON.stringify(opticsPayload())}`;
  Object.assign(openEyesState, { key, face, found: null, busy: null });
  openEyesState.note = tr`Looking for ${openEyesWho()} in the other photos…`;
  renderOpenEyes();
  const res = await fetch("/api/edit/eyes", {
    ...JSON_POST, body: JSON.stringify({ rel_path: rel, edit: opticsPayload(), face }),
  });
  if (openEyesState.key !== key) return;        // another face or photo meanwhile
  if (!res.ok) {
    openEyesState.note = tr`That did not work: ${trs((await res.json()).detail)}`;
    renderOpenEyes();
    return;
  }
  const found = await res.json();
  openEyesState.found = found.photos.length ? found : null;
  openEyesState.note = found.photos.length ? "" : found.why;
  renderOpenEyes();
}

async function useEyes(k) {
  const { found, face, key } = openEyesState;
  const target = portraitState.faces[face], old = eyesOpOf(target);
  const without = (ops) => ops.filter((op) => !old || !op.fill || op.fill.id !== old.fill.id);
  openEyesState.note = "";
  if (k < 0) {
    if (old) { setHealOps(without(healOps())); repairChanged(); }
    renderOpenEyes();
    return;
  }
  const rel = editSession.relPath, from = found.photos[k];
  Object.assign(openEyesState, { busy: k, note: tr("Opening the eyes…") });
  renderOpenEyes();
  const res = await fetch("/api/edit/eyes/open", {
    ...JSON_POST, body: JSON.stringify({ rel_path: rel, edit: framePayload(), face,
                                         source: from.rel_path, source_face: from.face }),
  });
  const said = await res.json();
  if (editSession.relPath !== rel) {
    if (res.ok) await storeFillElsewhere(rel, (ops) => [...without(ops), said.op]);
    return;
  }
  if (openEyesState.key === key) {
    openEyesState.busy = null;
    openEyesState.note = res.ok ? "" : tr`Not from that photo: ${trs(said.detail)}.`;
  }
  if (res.ok) { setHealOps([...without(healOps()), said.op]); repairChanged(); }
  renderOpenEyes();
}

function bindPortraitPanel() {
  $("#open-eyes").addEventListener("click", findOpenEyes);
  $("#open-eyes-strip").addEventListener("click", (e) => {
    const b = e.target.closest("[data-eyes]");
    if (b && openEyesState.busy == null) useEyes(Number(b.dataset.eyes));
  });
  $("#edit-portrait-group").addEventListener("toggle", () => {
    if (portraitShown() && editSession.relPath) loadPortraitFaces();
    drawOverlay();
  });
  $("#portrait-blemishes").addEventListener("click", removeBlemishes);
  $("#portrait-target").addEventListener("click", (e) => {
    const b = e.target.closest("[data-face]");
    if (b) selectPortraitFace(b.dataset.face === "all" ? null : Number(b.dataset.face));
  });
  $("#portrait-target-reset").addEventListener("click", () => {
    const { p, entry } = portraitTarget();
    if (!entry) return;
    const next = clonePortrait(p);
    next.faces = next.faces.filter((f) => !(f.at[0] === entry.at[0] && f.at[1] === entry.at[1]));
    if (!next.faces.length) delete next.faces;
    editSession.edit.portrait = portraitSet(next) ? next : null;
    renderPortraitPanel();
    drawOverlay();
    setEditDirty();
    fetchEditPreview(true);
  });
  for (const k of PORTRAIT_KEYS) {
    $(`#portrait-${k}`).addEventListener("input", (e) => {
      const v = parseFloat(e.target.value);
      const next = editSession.edit.portrait ? clonePortrait(editSession.edit.portrait) : {};
      const face = portraitState.selected != null && portraitState.faces
        ? portraitState.faces[portraitState.selected] : null;
      if (face) {
        let entry = faceEntry(next, face);
        if (!entry) {
          // Its own settings start from what it had: the panel's.
          entry = { at: faceCentre(face) };
          for (const x of PORTRAIT_KEYS) if (next[x]) entry[x] = next[x];
          next.faces = [...(next.faces || []), entry];
          renderPortraitTarget();
        }
        entry[k] = v;
      } else {
        next[k] = v;
      }
      editSession.edit.portrait = portraitSet(next) ? next : null;
      if (face) { renderPortraitTarget(); drawOverlay(); }
      $(`#portrait-${k}-val`).textContent = fmtSlider(e.target, v);
      $("#portrait-summary-state").textContent = portraitSummary();
      setEditDirty();
      previewDuringDrag();
    });
  }
}

// ---------- optional models (modelstore.py) ----------
// A feature whose model is not downloaded, or is switched off, stays in the
// editor; using it opens this dialog, which states the size and the licence,
// asks for a licence's use restrictions to be accepted where it has them, and
// downloads with progress, a cancel and a retry that resumes.
const modelState = { id: null, resolve: null, poll: null };
const JSON_POST = { method: "POST", headers: { "Content-Type": "application/json" } };

function fmtBytes(b) {
  return b >= 1e9 ? `${(b / 1e9).toFixed(2)} GB` : b >= 1e6 ? `${Math.round(b / 1e6)} MB`
    : `${Math.round(b / 1e3)} KB`;
}
// Memory as the system states it (binary gigabytes, called GB), so a 24 GB
// machine reads as 24 GB.
function fmtMemory(b) { return `${Math.round(b / 2 ** 30)} GB`; }

async function modelStatus(id) {
  return (await fetch(`/api/models/${id}`, { cache: "no-store" })).json();
}

// True once the model is here and its feature is on, asking for both first if
// need be; false if the person backs out.
// The model a photo with this edit cannot be made without and that is not here, or null.
async function missingModel(edit) {
  const holds = (kind) => (edit.masks || []).some((m) =>
    m.enabled !== false && maskShapes(m).some((s) => s.type === kind));
  const uses = {
    denoise: edit.ai_denoise > 0,
    body: portraitHas(edit.portrait, BODY_SHAPE_KEYS),
    click: holds("object"),
    depth: holds("depth"),
  };
  for (const id of Object.keys(uses).filter((k) => uses[k])) {
    const st = await modelStatus(id);
    if (!(st.ready && st.on)) return st;
  }
  return null;
}

async function needModel(id) {
  const st = await modelStatus(id);
  if (st.ready && st.on) return true;
  return openModelModal(st);
}

async function openModelModal(st) {
  modelState.id = st.id;
  const off = st.ready && !st.on;
  $("#model-title").textContent = off ? tr`${trs(st.title)} is switched off` : tr`Download ${trs(st.title)}?`;
  $("#model-detail").textContent = off ? tr`${trs(st.detail)} It was switched off in Preferences.` : trs(st.detail);
  $("#model-facts").textContent = tr`${fmtBytes(st.size)} · licence: ${trs(st.licence)}`
    + (st.memory ? tr` · uses about ${fmtMemory(st.memory)} of memory while it works; this computer
      has ${fmtMemory(st.ram)}` : "");
  $("#model-warn").textContent = st.tight
    ? tr("That is close to all of this computer's memory: a fill may be very slow, and other apps may slow down while it runs.")
    : "";
  $("#model-warn").classList.toggle("hidden", !st.tight);
  const terms = !off && st.terms.length > 0 && !st.accepted;
  $("#model-terms").classList.toggle("hidden", !terms);
  if (terms) await loadModelTerms(st.terms);
  $("#model-accept").checked = false;
  $("#model-error").classList.add("hidden");
  $("#model-progress").classList.add("hidden");
  $("#model-go").textContent = off ? tr("Switch on") : tr("Download");
  $("#model-go").disabled = terms;
  $("#model-cancel").textContent = tr("Cancel");
  $("#model-modal").classList.remove("hidden");
  if (st.state === "downloading") watchModelDownload();
  return new Promise((resolve) => { modelState.resolve = resolve; });
}

async function loadModelTerms(paths) {
  const texts = await Promise.all(paths.map(async (p) => (await fetch(`/static/${p}`)).text()));
  // The attachment itself, not the paragraph that refers to it.
  const first = texts[0], at = first.lastIndexOf("Attachment A");
  $("#model-restrictions").textContent = at >= 0 ? first.slice(at).trim() : first;
  $("#model-licence-text").textContent = texts.join(`\n\n${"-".repeat(48)}\n\n`);
}

function closeModelModal(ok) {
  clearInterval(modelState.poll);
  modelState.poll = null;
  $("#model-modal").classList.add("hidden");
  const resolve = modelState.resolve;
  modelState.resolve = null;
  if (resolve) resolve(ok);
  if (prefsOpen()) renderPrefModels();
}

async function modelGo() {
  const id = modelState.id;
  const st = await modelStatus(id);
  if (st.ready) {
    await fetch(`/api/models/${id}/on`, { ...JSON_POST, body: JSON.stringify({ on: true }) });
    closeModelModal(true);
    return;
  }
  const res = await fetch(`/api/models/${id}/download`,
                          { ...JSON_POST, body: JSON.stringify({ accept_terms: $("#model-accept").checked }) });
  if (!res.ok) { showModelError(trs((await res.json()).detail) || res.statusText); return; }
  watchModelDownload();
}

function watchModelDownload() {
  $("#model-progress").classList.remove("hidden");
  $("#model-error").classList.add("hidden");
  $("#model-go").disabled = true;
  $("#model-cancel").textContent = tr("Cancel download");
  clearInterval(modelState.poll);
  modelState.poll = setInterval(async () => {
    const st = await modelStatus(modelState.id);
    const pct = st.total ? Math.min(100, (100 * st.done) / st.total) : 0;
    $("#model-bar-fill").style.width = `${pct}%`;
    $("#model-progress-text").textContent = tr`${fmtBytes(st.done)} of ${fmtBytes(st.total)}`;
    if (st.state === "error") {
      clearInterval(modelState.poll);
      showModelError(trs(st.error));
    } else if (st.state !== "downloading" && st.ready) {
      closeModelModal(true);
    }
  }, 500);
}

function showModelError(msg) {
  $("#model-error").textContent = tr`The download stopped: ${msg}. Trying again picks up where it stopped.`;
  $("#model-error").classList.remove("hidden");
  $("#model-go").disabled = false;
  $("#model-go").textContent = tr("Try again");
  $("#model-cancel").textContent = tr("Cancel");
}

async function modelCancel() {
  const st = await modelStatus(modelState.id);
  if (st.state === "downloading") await fetch(`/api/models/${modelState.id}/cancel`, JSON_POST);
  closeModelModal(false);
}

async function renderPrefModels() {
  const { models } = await (await fetch("/api/models", { cache: "no-store" })).json();
  $("#pref-models").innerHTML = models.map((m) => {
    const busy = m.state === "downloading";
    const pct = m.total ? Math.round((100 * m.done) / m.total) : 0;
    const state = busy ? tr`Downloading… ${pct}% of ${fmtBytes(m.total)}`
      : m.state === "error" ? tr`The download stopped: ${trs(m.error)}`
      : m.ready ? tr`Downloaded · ${fmtBytes(m.size)}` : tr`Not downloaded · ${fmtBytes(m.size)}`;
    const action = busy ? `<button type="button" data-model-cancel="${m.id}">${tr("Cancel")}</button>`
      : m.ready ? `<button type="button" data-model-delete="${m.id}">${tr("Delete")}</button>`
      : `<button type="button" data-model-get="${m.id}">${m.state === "error" ? tr("Try again") : tr("Download")}</button>`;
    const memory = m.memory
      ? `<label class="pm-memory" title="${tr`Kept loaded, the next fill starts at once; freed, each fill takes
        about five seconds more and the memory goes back to other apps`}">`
        + `${tr("Between fills")} <select data-model-memory="${m.id}">`
        + [["auto", tr`Automatic (${m.keep_loaded && m.memory_mode === "auto" ? tr("keep loaded") : m.memory_mode === "auto" ? tr("free memory") : "…"})`],
           ["keep", tr("Keep loaded")], ["release", tr("Free memory")]]
          .map(([v, label]) => `<option value="${v}"${m.memory_mode === v ? " selected" : ""}>${label}</option>`).join("")
        + `</select></label>` : "";
    const toggle = m.switchable
      ? `<label title="${tr("Off keeps the feature in the editor, asking to be switched on when used")}">`
        + `<input type="checkbox" data-model-on="${m.id}"${m.on ? " checked" : ""} /> ${tr("On")}</label>` : "";
    return `<li><span><b>${escapeHtml(trs(m.title))}</b><small>${escapeHtml(trs(m.detail))}</small>`
      + `<small>${tr("Licence:")} ${escapeHtml(trs(m.licence))}</small>`
      + `<span class="pm-state${m.state === "error" ? " error" : ""}">${escapeHtml(state)}</span>${memory}</span>`
      + `<span class="pm-actions">${toggle}${action}</span></li>`;
  }).join("");
  if (models.some((m) => m.state === "downloading")) {
    setTimeout(() => { if (prefsOpen() && !$("#pref-models").closest("section").hidden) renderPrefModels(); }, 700);
  }
}

function bindModels() {
  $("#model-go").addEventListener("click", modelGo);
  $("#model-cancel").addEventListener("click", modelCancel);
  $("#model-accept").addEventListener("change", (e) => { $("#model-go").disabled = !e.target.checked; });
  $("#pref-models").addEventListener("click", async (e) => {
    const get = e.target.closest("[data-model-get]");
    const del = e.target.closest("[data-model-delete]");
    const cancel = e.target.closest("[data-model-cancel]");
    if (get) {
      // The dialog, so a licence that asks for acceptance gets it.
      openModelModal(await modelStatus(get.dataset.modelGet));
    } else if (cancel) {
      await fetch(`/api/models/${cancel.dataset.modelCancel}/cancel`, JSON_POST);
      renderPrefModels();
    } else if (del) {
      const st = await modelStatus(del.dataset.modelDelete);
      const ok = await askChoice(tr`Delete ${trs(st.title)}?`,
        tr`Frees ${fmtBytes(st.size)}. The feature stays, and asks to download it again when it is next used.
          What it has already made in your photos stays as it is.`,
        [{ id: "cancel", label: tr("Cancel") }, { id: "delete", label: tr("Delete"), danger: true }]);
      if (ok !== "delete") return;
      const res = await fetch(`/api/models/${st.id}/delete`, JSON_POST);
      if (!res.ok) await askChoice(tr("Could not delete it"), trs((await res.json()).detail), [{ id: "ok", label: tr("OK"), primary: true }]);
      renderPrefModels();
    }
  });
  $("#pref-models").addEventListener("change", async (e) => {
    const mem = e.target.closest("[data-model-memory]");
    if (mem) {
      await fetch(`/api/models/${mem.dataset.modelMemory}/memory`, { ...JSON_POST, body: JSON.stringify({ mode: mem.value }) });
      renderPrefModels();
      return;
    }
    const on = e.target.closest("[data-model-on]");
    if (!on) return;
    await fetch(`/api/models/${on.dataset.modelOn}/on`, { ...JSON_POST, body: JSON.stringify({ on: on.checked }) });
    renderPrefModels();
  });
}

// ---------- lens & perspective ----------
// Mirrors lens.DEFAULT_LENS and transform.DEFAULT_TRANSFORM. Both are applied
// before anything else, and every position in the edit is a fraction of the
// frame they produce, which is the frame on screen.
const LENS_DEFAULT = { distortion: 0, ca_red_cyan: 0, ca_blue_yellow: 0, ca_auto: false,
                       vignette_amount: 0, vignette_midpoint: 50 };
const LENS_VIGNETTE_MAX_STOPS = 1.5;   // lens._VIG_MAX_STOPS: Vignetting at 100
const TRANSFORM_DEFAULT = { vertical: 0, horizontal: 0, rotate: 0, aspect: 0, scale: 100,
                            offset_x: 0, offset_y: 0, upright: "off" };
const LENS_FIELDS = [
  { k: "distortion", label: tr("Distortion"), min: -100, max: 100, step: 1, fmt: 0,
    hint: tr("+ straightens barrel distortion, − straightens pincushion") },
  { k: "ca_red_cyan", label: tr("Red / cyan"), min: -100, max: 100, step: 1, fmt: 0,
    hint: tr("Removes red or cyan fringes along edges towards the corners") },
  { k: "ca_blue_yellow", label: tr("Blue / yellow"), min: -100, max: 100, step: 1, fmt: 0,
    hint: tr("Removes blue or yellow fringes along edges towards the corners") },
  { k: "vignette_amount", label: tr("Vignetting"), min: -100, max: 100, step: 1, fmt: 0,
    hint: tr("+ brightens corners the lens left dark") },
  { k: "vignette_midpoint", label: tr("Midpoint"), min: 0, max: 100, step: 1, fmt: 0,
    hint: tr("How far in from the corners the falloff reaches") },
];
const TRANSFORM_FIELDS = [
  { k: "vertical", label: tr("Vertical"), min: -100, max: 100, step: 0.5, fmt: 1,
    hint: tr("Keystone: + widens the top, for buildings that lean back") },
  { k: "horizontal", label: tr("Horizontal"), min: -100, max: 100, step: 0.5, fmt: 1,
    hint: tr("Keystone: + widens the left") },
  { k: "rotate", label: tr("Rotate"), min: -45, max: 45, step: 0.1, fmt: 1,
    hint: tr("Rotation inside the perspective. To straighten a horizon, use Straighten") },
  { k: "aspect", label: tr("Aspect"), min: -100, max: 100, step: 1, fmt: 0,
    hint: tr("Undoes the stretch a keystone leaves: + wider, − taller") },
  { k: "scale", label: tr("Scale"), min: 10, max: 200, step: 1, fmt: 0,
    hint: tr("Zoom, to push the blank edges a perspective leaves out of the frame") },
  { k: "offset_x", label: tr("Offset X"), min: -100, max: 100, step: 1, fmt: 0 },
  { k: "offset_y", label: tr("Offset Y"), min: -100, max: 100, step: 1, fmt: 0 },
];
const opticsState = { built: false };

// Whether an edit has a RAW corrected with what its file says of the lens: since
// process 4 unless it says not to. Mirrors editing.uses_lens_data.
function usesLensData(e) {
  return (e.lens && e.lens.profile) ?? (e.pv || 1) >= 4;
}
// The switch, where it says other than the edit's process does; null where not.
function lensSwitch(e) {
  return usesLensData(e) === ((e.pv || 1) >= 4) ? null : usesLensData(e);
}
// Mirrors editing.with_lens_data.
function setLensSwitch(e, on) {
  const lens = { ...LENS_DEFAULT, ...(e.lens || {}) };
  delete lens.profile;
  if (on !== ((e.pv || 1) >= 4)) lens.profile = on;
  e.lens = opticIsNeutral(lens, LENS_DEFAULT) && lens.profile == null ? null : lens;
}

// The open photo's lens and what its file says of it (/api/lens): null until
// asked, `data` null for a photo whose file says nothing.
let lensInfo = null;

async function loadLensInfo(rel) {
  lensInfo = null;
  renderOpticsPanel();
  const res = await fetch(`/api/lens?rel_path=${encodeURIComponent(rel)}`);
  if (!res.ok) throw new Error(`lens info failed: ${res.status}`);
  const info = await res.json();
  if (rel !== editSession.relPath) return;
  lensInfo = info;
  renderOpticsPanel();
}

// "bends lines outwards 2.1%, darkens the corners 0.8 stops": what is undone.
function lensDoes(d) {
  return [
    Math.abs(d.distortion) >= 0.05 && (d.distortion > 0 ? tr`${d.distortion.toFixed(1)}% barrel distortion`
      : tr`${(-d.distortion).toFixed(1)}% pincushion distortion`),
    d.stops >= 0.05 && tr`corners ${d.stops.toFixed(1)} stops dark`,
    d.fringing >= 0.005 && tr("colour fringes"),
  ].filter(Boolean).join(tr(", "));
}

function opticIsNeutral(o, defaults) {
  return Object.keys(defaults).every((k) => k === "vignette_midpoint" || k === "upright"
    || (o[k] ?? defaults[k]) === defaults[k]) && (!o.upright || o.upright === "off");
}

function opticsPayload() {
  const { pv, lens, transform } = editSession.edit;
  return { pv, lens, transform };
}
// For a request that makes pixels (a fill, opened eyes): the frame the photo is
// rendered from, so that they are made as clean or as grainy as it is.
function framePayload() {
  return { ...opticsPayload(), ai_denoise: editSession.edit.ai_denoise };
}

function buildOpticsFields() {
  if (opticsState.built) return;
  const row = (group, f) => `<label class="look-row"${f.hint ? ` title="${escapeHtml(f.hint)}"` : ""}>`
    + `${sliderName(f)}`
    + `<input type="range" data-optic="${group}:${f.k}" ${sliderAttrs(f)} />`
    + `<span class="look-val" data-optic-val="${group}:${f.k}"></span></label>`;
  $("#optics-lens-fields").innerHTML = LENS_FIELDS.map((f) => row("lens", f)).join("");
  $("#optics-transform-fields").innerHTML = TRANSFORM_FIELDS.map((f) => row("transform", f)).join("");
  opticsState.built = true;
}

function renderOpticsPanel() {
  if (!$("#optics-lens-fields") || !editSession.edit) return;
  buildOpticsFields();
  const lens = { ...LENS_DEFAULT, ...(editSession.edit.lens || {}) };
  const tf = { ...TRANSFORM_DEFAULT, ...(editSession.edit.transform || {}) };
  for (const [group, fields, vals] of [["lens", LENS_FIELDS, lens], ["transform", TRANSFORM_FIELDS, tf]]) {
    for (const f of fields) {
      const sl = $(`[data-optic="${group}:${f.k}"]`);
      sl.value = vals[f.k];
      $(`[data-optic-val="${group}:${f.k}"]`).textContent = fmtSlider(sl, vals[f.k], f.fmt);
    }
  }
  $("#lens-ca-auto").checked = !!lens.ca_auto;
  const says = lensInfo && lensInfo.data;
  $("#lens-profile-row").classList.toggle("hidden", !says);
  if (says) {
    $("#lens-profile").checked = usesLensData(editSession.edit);
    $("#lens-profile-does").textContent = [lensInfo.name, lensDoes(says)].filter(Boolean).join(": ");
  }
  const on = [canonOptic(editSession.edit.lens, LENS_DEFAULT) && tr("lens"), editSession.edit.transform && tr("perspective"),
              says && !usesLensData(editSession.edit) && tr("camera correction off")].filter(Boolean);
  $("#optics-summary-state").textContent = on.length ? on.join(tr(", ")) : "";
}

// Write one value, and drop the whole block back to null once it is at its
// defaults, so an untouched panel never makes a photo count as edited.
function setOptic(group, key, value) {
  const defaults = group === "lens" ? LENS_DEFAULT : TRANSFORM_DEFAULT;
  const next = { ...defaults, ...(editSession.edit[group] || {}), [key]: value };
  editSession.edit[group] = opticIsNeutral(next, defaults) && next.profile == null ? null : next;
}

async function applyUpright(mode) {
  const status = $("#optics-status");
  status.textContent = tr("reading the lines in the photo…");
  const res = await fetch("/api/edit/upright", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ rel_path: editSession.relPath, mode, edit: opticsPayload() }),
  });
  if (!res.ok) { status.textContent = tr`upright failed: ${res.status}`; return; }
  const d = await res.json();
  if (!d.found) {
    status.textContent = tr("No lines strong enough to straighten by. Set it by hand below.");
    return;
  }
  // The modes replace one another, as Lightroom's do. Each one measures the
  // roll afresh from the uncorrected lines, so keeping the last mode's rotation
  // (or a Level's tilt) alongside a new one would turn the photo twice.
  if (d.tilt !== null) {
    // Level is a straighten, which crops to the largest level rectangle
    // instead of needing a zoom (see transform.py).
    editSession.edit.tilt = d.tilt;
    editSession.edit.transform = null;
    status.textContent = tr`levelled by ${d.tilt.toFixed(1)}° with Straighten`;
  } else {
    editSession.edit.transform = d.transform;
    editSession.edit.tilt = 0;
    status.textContent = tr("applied; the sliders below show what it did");
  }
  syncCropControls();
  renderOpticsPanel();
  setEditDirty();
  drawOverlay();
  fetchEditPreview(true);
}

// Measured once, from the photo as the sensor saw it, and put on the two
// sliders it is made of, so it can be checked and nudged like any other.
async function removeVignetting() {
  const status = $("#optics-status");
  status.textContent = tr("measuring the corners…");
  const res = await fetch("/api/edit/vignette", {
    ...JSON_POST, body: JSON.stringify({ rel_path: editSession.relPath, edit: opticsPayload() }) });
  if (!res.ok) { status.textContent = tr`measuring failed: ${res.status}`; return; }
  const d = await res.json();
  if (!d.found) {
    status.textContent = tr("The corners are not darker than the photo explains; nothing to remove. Set Vignetting by hand to brighten them anyway.");
    return;
  }
  setOptic("lens", "vignette_amount", d.vignette_amount);
  setOptic("lens", "vignette_midpoint", d.vignette_midpoint);
  // lens.estimate_vignetting errs towards too little: a scene can be darker
  // towards its edges on its own, and it is not told which is which.
  status.textContent = d.stops > LENS_VIGNETTE_MAX_STOPS
    ? tr`The corners read about ${d.stops.toFixed(1)} stops darker, more than Vignetting takes out at its most.`
    : tr`The corners read about ${d.stops.toFixed(1)} stops darker. If they still look dark, raise Vignetting.`;
  renderOpticsPanel();
  setEditDirty();
  fetchEditPreview(true);
}

function bindOpticsPanel() {
  const body = $("#edit-optics-group");
  body.addEventListener("input", (e) => {
    const sl = e.target.closest("[data-optic]");
    if (!sl) return;
    const [group, key] = sl.dataset.optic.split(":");
    setOptic(group, key, parseFloat(sl.value));
    const f = (group === "lens" ? LENS_FIELDS : TRANSFORM_FIELDS).find((x) => x.k === key);
    $(`[data-optic-val="${group}:${key}"]`).textContent = fmtSlider(sl, sl.value, f.fmt);
    setEditDirty();
    previewDuringDrag();
  });
  $("#lens-profile").addEventListener("change", (e) => {
    setLensSwitch(editSession.edit, e.target.checked);
    renderOpticsPanel();
    setEditDirty();
    fetchEditPreview(true);
  });
  $("#lens-ca-auto").addEventListener("change", (e) => {
    setOptic("lens", "ca_auto", e.target.checked);
    renderOpticsPanel();
    setEditDirty();
    fetchEditPreview(true);
  });
  $$("#optics-upright [data-upright]").forEach((b) =>
    b.addEventListener("click", () => applyUpright(b.dataset.upright)));
  $("#lens-vignette-auto").addEventListener("click", removeVignetting);
  $("#optics-reset").addEventListener("click", () => {
    editSession.edit.lens = null;
    editSession.edit.transform = null;
    $("#optics-status").textContent = "";
    renderOpticsPanel();
    setEditDirty();
    drawOverlay();
    fetchEditPreview(true);
  });
}

// ---------- repairs: spot, heal, clone, red eye ----------
// Stored as the server normalizes them, in original-frame fractions: healing
// is {ops: [...]} and red-eye {enabled, corrections: [...]}, each null when
// empty. A radius is a fraction of the frame WIDTH, as a brush stroke's is.
const REPAIR_TOOLS = ["spot", "heal", "fill", "gen", "clone", "redeye", "peteye"];
// The model each AI tool fills with (modelstore.PACKS).
const FILL_TOOL_MODEL = { fill: "aifill", gen: "genfill" };
const REPAIR_LABELS = { spot: tr("Spot"), heal: tr("Heal"), clone: tr("Clone") };
const repairState = { size: 20, cloneSrc: null };   // size in 1/1000 of the width
const EYE_CLICK_RADIUS = 0.02;   // a click with no drag: an eye in a portrait

function isRepairTool(t) { return REPAIR_TOOLS.includes(t); }
function isRepairBrush(t) { return t === "spot" || t === "heal" || t === "fill" || t === "gen" || t === "clone"; }
// AI fill strokes waiting for their patch: drawn, not yet part of the edit.
// Each knows the photo it was drawn on, so leaving for another photo does not
// carry the stroke over onto it.
const pendingFills = [];          // { op, rel }
function healOps() { return (editSession.edit.healing && editSession.edit.healing.ops) || []; }
function eyeFixes() { return (editSession.edit.redeye && editSession.edit.redeye.corrections) || []; }
function setHealOps(ops) { editSession.edit.healing = ops.length ? { ops } : null; }
function setEyeFixes(list) {
  editSession.edit.redeye = list.length ? { enabled: true, corrections: list } : null;
}
// The face boxes are up while Portrait is open on the tab showing it.
function portraitShown() {
  return editSession.tab === "retouch" && $("#edit-portrait-group").open;
}

function repairsShown() {
  return isRepairTool(editSession.tool)
    || (editSession.tab === "retouch" && $("#edit-repair-group").open);
}

// The healing brush: a heal or a spot copies real grain from a source near it
// (healing.find_source), asked for once it is placed and stored as its offset,
// as a clone's is. Until the answer lands it shows as a diffusion fill, so a
// click answers at once. One gone or changed meanwhile is left as it is.
async function placeHealSource(op) {
  const rel = editSession.relPath;
  const before = healOps().slice(0, healOps().indexOf(op));
  const res = await fetch("/api/edit/heal-source", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ rel_path: rel, op,
                           edit: { ...editSession.edit, healing: before.length ? { ops: before } : null } }),
  });
  if (editSession.relPath !== rel || !healOps().includes(op)) return;
  if (!res.ok) {
    // 422: no source fits in the frame (a spot near a corner as big as the
    // frame allows); it stays a diffusion fill, which is still a repair.
    const err = await res.json().catch(() => ({}));
    $("#edit-status").textContent = trs(err.detail) || tr`finding a source failed: ${res.status}`;
    return;
  }
  const { dx, dy } = await res.json();
  Object.assign(op, { method: "patch", dx, dy });
  repairChanged();
}

function repairChanged() {
  renderRepairPanel();
  renderOpenEyes();
  setEditDirty();
  drawOverlay();
  fetchEditPreview(true);
}

const FILL_LABELS = { genfill: tr("Generative"), eyes: tr("Eyes") };
function repairLabel(op) {
  if (op.method !== "ai") return REPAIR_LABELS[op.kind] || op.kind;
  return (op.fill && FILL_LABELS[op.fill.model]) || tr("AI fill");
}

function renderRepairPanel() {
  if (!$("#repair-list") || !editSession.edit) return;
  $("#repair-size").value = repairState.size;
  $("#repair-size-val").textContent = repairState.size;
  const ops = healOps(), fixes = eyeFixes();
  $("#repair-list").innerHTML = ops.map((op, i) =>
    `<div class="repair-item"><label${op.fill && op.fill.source ? ` title="${tr`From ${escapeHtml(op.fill.source)}`}"` : ""}>`
    + `<input type="checkbox" data-heal-on="${i}"${op.enabled === false ? "" : " checked"} /> ${repairLabel(op)} ${i + 1}</label>`
    + (op.method === "ai" && op.fill && op.fill.model === "genfill"
       ? `<button type="button" class="quiet" data-heal-again="${i}" title="${tr("Draw it again, differently")}">${tr("Again")}</button>` : "")
    + `<button type="button" class="quiet" data-heal-del="${i}" aria-label="${tr("Remove")}">×</button></div>`).join("");
  $("#redeye-list").innerHTML = fixes.map((c, i) =>
    `<div class="repair-item"><span>${c.kind === "pet" ? tr("Pet eye") : tr("Red eye")} ${i + 1}</span>`
    + `<button type="button" class="quiet" data-eye-del="${i}" aria-label="${tr("Remove")}">×</button></div>`).join("");
  const n = ops.length + fixes.length;
  $("#repair-summary-state").textContent = n ? String(n) : "";
}

function repairDown(e, f) {
  const tool = editSession.tool;
  const radius = repairState.size / 1000;
  const base = { radius, feather: 50, opacity: 100, method: "ns", enabled: true };
  e.preventDefault();
  if (tool === "spot") {
    const op = { ...base, kind: "spot", points: [[f.x, f.y]] };
    setHealOps([...healOps(), op]);
    repairChanged();
    placeHealSource(op);
    return;
  }
  if (tool === "clone" && (e.altKey || !repairState.cloneSrc)) {
    repairState.cloneSrc = { x: f.x, y: f.y };
    setEditTool("clone");            // refreshes the hint for the next step
    drawOverlay();
    return;
  }
  if (tool === "fill" || tool === "gen") {
    // Painted like a heal; the pixels come from the model once it is let go.
    editSession.drag = { kind: "repair-fill", model: FILL_TOOL_MODEL[tool],
                         op: { ...base, kind: "heal", points: [[f.x, f.y]] } };
    $("#edit-overlay").setPointerCapture(e.pointerId);
    drawOverlay();
    return;
  }
  if (tool === "heal" || tool === "clone") {
    const op = { ...base, kind: tool, points: [[f.x, f.y]] };
    // Non-aligned, as Photoshop's clone is by default: every stroke reads from
    // the same source point, however far from the last one it starts.
    if (tool === "clone") {
      op.dx = repairState.cloneSrc.x - f.x;
      op.dy = repairState.cloneSrc.y - f.y;
    }
    setHealOps([...healOps(), op]);
    editSession.drag = { kind: "repair-paint", op };
  } else {
    editSession.drag = { kind: "eye", start: f, r: 0, eyeKind: tool === "peteye" ? "pet" : "red" };
  }
  $("#edit-overlay").setPointerCapture(e.pointerId);
  drawOverlay();
}

// A drag's length as a fraction of the frame width, which is what a radius is.
function widthFraction(a, b) {
  const aspect = (editSession.natural.h || 1) / (editSession.natural.w || 1);
  return Math.hypot(b.x - a.x, (b.y - a.y) * aspect);
}

function repairMove(e, f, d) {
  if (d.kind === "eye") {
    d.r = widthFraction(d.start, f);
    scheduleOverlay();
    return;
  }
  const pts = d.op.points;
  const step = Math.max(0.002, d.op.radius * 0.33);
  for (const q of pointerPath(e, f)) {
    const last = pts[pts.length - 1];
    if (Math.hypot(q.x - last[0], q.y - last[1]) >= step) pts.push([q.x, q.y]);
  }
  scheduleOverlay();
  if (d.kind === "repair-fill") return;     // nothing to preview until it is filled
  setEditDirty();
  previewDuringDrag();
}

// ---------- fill progress ----------
// A generative fill takes 15 to 22 seconds, and a dashed stroke that just sits
// there, with a line of text at the foot of a panel that may be folded away,
// read as nothing happening. Every fill in flight is a job the server reports
// on; the chip over the photo says what it is doing and how long it has been.
const fillJobs = new Map();       // job name -> { rel, model, stage, fraction, until, t0, at }
const droppedFills = new Set();   // jobs whose result is no longer wanted
let fillPollTimer = null;
const FILL_POLL_MS = 500;

function startFillJob(rel, model, stage) {
  const id = crypto.randomUUID();
  const now = performance.now();
  fillJobs.set(id, { rel, model, stage, fraction: 0, until: 0, t0: now, at: now });
  renderFillProgress();
  if (!fillPollTimer) fillPollTimer = setTimeout(pollFillJobs, FILL_POLL_MS);
  return id;
}

function endFillJob(id) {
  fillJobs.delete(id);
  droppedFills.delete(id);
  renderFillProgress();
}

// Only a generative fill has stages to report; AI fill is done in a fifth of a
// second. The chip is redrawn either way, so the seconds keep counting.
async function pollFillJobs() {
  fillPollTimer = null;
  if (!fillJobs.size) return;
  await Promise.all([...fillJobs].filter(([, j]) => j.model === "genfill").map(async ([id, j]) => {
    const res = await fetch(`/api/edit/fill/progress?job=${encodeURIComponent(id)}`, { cache: "no-store" });
    const p = await res.json();
    if (!p.running) return;
    if (p.stage !== j.stage || p.fraction !== j.fraction) j.at = performance.now();
    Object.assign(j, { stage: p.stage, fraction: p.fraction, until: p.until });
  }));
  renderFillProgress();
  if (fillJobs.size && !fillPollTimer) fillPollTimer = setTimeout(pollFillJobs, FILL_POLL_MS);
}

function renderFillProgress() {
  const el = $("#fill-progress");
  const jobs = [...fillJobs.values()];
  if (!jobs.length || $("#edit-modal").classList.contains("hidden")) { el.classList.add("hidden"); return; }
  const here = jobs.filter((j) => j.rel === editSession.relPath);
  const j = here[0] || jobs[0];
  const secs = Math.floor((performance.now() - j.t0) / 1000);
  const what = j.model === "genfill" ? tr("Generative fill") : tr("AI fill");
  const where = here.length ? "" : tr` on ${basename(j.rel)}`;
  const more = jobs.length > 1 ? tr` · ${jobs.length - 1} more after it` : "";
  $("#fill-progress-text").textContent = `${what}${where}: ${trs(j.stage)} · ${tr`${secs} s`}${more}`;
  const bar = $("#fill-progress-bar");
  // AI fill's stages are not reported, so its bar only says "working".
  bar.classList.toggle("indeterminate", j.model !== "genfill");
  bar.style.width = j.model === "genfill" ? `${Math.max(3, fillShown(j) * 100).toFixed(1)}%` : "";
  el.classList.remove("hidden");
}

// Within a stage the bar eases toward where the stage ends, never past it, so
// it keeps moving through the decoder's five seconds and stops short if this
// machine is slower. The pace is the measured one: 15 s a fill on an M5 Pro
// (genfill's notes), the stage's share of that its expected length.
const FILL_SECONDS = 15;

function fillShown(j) {
  const span = j.until - j.fraction;
  if (span <= 0) return j.fraction;
  const t = (performance.now() - j.at) / 1000;
  return j.fraction + span * (1 - Math.exp(-t / (span * FILL_SECONDS / 2)));
}

// Cancel means the photo's changes are not wanted, and a fill still on its
// way is one of them.
function dropFillsFor(rel) {
  for (const [id, j] of fillJobs) if (j.rel === rel) droppedFills.add(id);
}

// A fill that comes back after the editor moved to another photo belongs to
// the photo it was drawn on. Leaving a photo saves its edit, so the saved edit
// is the one it goes into, as it would have gone into the one on screen.
async function storeFillElsewhere(rel, change) {
  const photo = state.photos.find((p) => p.rel_path === rel);
  if (!photo) return;
  const edit = mergeNeutralEdit(photo.edit);
  const ops = change(edit.healing ? edit.healing.ops : []);
  if (!ops) return;
  edit.healing = { ops };
  const res = await fetch("/api/edit", {
    ...JSON_POST, body: JSON.stringify({ rel_path: rel, edit: { ...edit, masks: persistableMasks(edit.masks) } }),
  });
  if (!res.ok) {
    $("#edit-status").textContent = tr`the fill for ${basename(rel)} was made but could not be saved to
      it: ${res.status}`;
    return;
  }
  const updated = await res.json();
  if (updated.edit) { photo.edit = updated.edit; photo.edited_at = updated.edited_at; }
  $("#edit-status").textContent = tr`the fill for ${basename(rel)} finished and was added to it`;
  renderMain();
}

// One stroke at a time goes to the model; the stroke stays on the overlay
// meanwhile so it is clear what is being filled.
async function fillStroke(op, model) {
  const rel = editSession.relPath;
  const pending = { op, rel };
  pendingFills.push(pending);
  drawOverlay();
  const status = $("#repair-status");
  let job = null;
  try {
    if (!(await needModel(model))) return;
    job = startFillJob(rel, model, model === "genfill" ? tr("starting") : tr("filling"));
    status.textContent = "";
    const res = await fetch("/api/edit/fill", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ rel_path: rel, ops: [op], edit: framePayload(), model, job }),
    });
    if (!res.ok) { status.textContent = tr`AI fill failed: ${res.status} ${await res.text()}`; return; }
    const made = (await res.json()).ops;
    if (droppedFills.has(job)) return;
    if (editSession.relPath !== rel) {
      await storeFillElsewhere(rel, (ops) => [...ops, ...made]);
      return;
    }
    setHealOps([...healOps(), ...made]);
    repairChanged();
  } finally {
    pendingFills.splice(pendingFills.indexOf(pending), 1);
    if (job) endFillJob(job);
    drawOverlay();
  }
}

// A generative fill drawn again from other noise, in its place in the list.
async function fillAgain(i) {
  const old = healOps()[i];
  if (!old || !(await needModel("genfill"))) return;
  const rel = editSession.relPath;
  const status = $("#repair-status");
  const op = { ...old, method: "ns", fill: null };
  const pending = { op, rel };
  pendingFills.push(pending);
  drawOverlay();
  status.textContent = "";
  const job = startFillJob(rel, "genfill", tr("starting"));
  try {
    const res = await fetch("/api/edit/fill", {
      ...JSON_POST, body: JSON.stringify({ rel_path: rel, ops: [op], edit: framePayload(), model: "genfill",
                                           seed: Math.floor(Math.random() * 2 ** 31), job }),
    });
    if (!res.ok) { status.textContent = tr`Generative fill failed: ${res.status} ${await res.text()}`; return; }
    const [made] = (await res.json()).ops;
    if (droppedFills.has(job)) return;
    // The one it replaces, found by its patch: the list may have moved meanwhile.
    const swap = (ops) => {
      const at = ops.findIndex((o) => o.fill && old.fill && o.fill.id === old.fill.id);
      if (at < 0) return null;                  // removed meanwhile
      const next = ops.slice();
      next[at] = { ...made, enabled: ops[at].enabled };
      return next;
    };
    if (editSession.relPath !== rel) { await storeFillElsewhere(rel, swap); return; }
    const ops = swap(healOps());
    if (!ops) return;
    setHealOps(ops);
    repairChanged();
  } finally {
    pendingFills.splice(pendingFills.indexOf(pending), 1);
    endFillJob(job);
    drawOverlay();
  }
}

async function repairUp(d) {
  if (d.kind === "repair-paint") {
    repairChanged();
    if (d.op.kind === "heal") placeHealSource(d.op);
    return;
  }
  if (d.kind === "repair-fill") { fillStroke(d.op, d.model); return; }
  const status = $("#repair-status");
  const r = d.r < 0.004 ? EYE_CLICK_RADIUS : d.r;
  status.textContent = tr("checking the eye…");
  const res = await fetch("/api/edit/redeye/region", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ rel_path: editSession.relPath, cx: d.start.x, cy: d.start.y, r,
                           kind: d.eyeKind, edit: opticsPayload() }),
  });
  const { correction } = await res.json();
  if (!correction) {
    status.textContent = d.eyeKind === "pet"
      ? tr("No eye glow found there. Drag from the centre of the eye to the edge of the glow.")
      : tr("No red pupil found there. Drag from the pupil's centre to the edge of the iris; "
        + "a circle much larger than the eye is refused, and so is anything red that is not an eye.");
    drawOverlay();
    return;
  }
  status.textContent = "";
  setEyeFixes([...eyeFixes(), correction]);
  repairChanged();
}

async function findRedEyes() {
  const status = $("#repair-status");
  status.textContent = tr("looking for eyes…");
  const res = await fetch("/api/edit/redeye/detect", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ rel_path: editSession.relPath, edit: opticsPayload() }),
  });
  if (!res.ok) { status.textContent = tr`red-eye search failed: ${res.status}`; return; }
  const { corrections } = await res.json();
  // Skip what is already fixed, so pressing it twice does not double up.
  const have = eyeFixes();
  const fresh = corrections.filter((c) =>
    !have.some((h) => Math.hypot(h.cx - c.cx, h.cy - c.cy) < Math.max(h.r, c.r)));
  status.textContent = fresh.length
    ? tr`fixed ${plural(fresh.length, "red eye")}`
    : corrections.length ? tr("those eyes are already fixed")
    : tr("No red eyes found. Faces need to be fairly large and facing the camera; "
      + "you can still fix an eye by hand.");
  if (fresh.length) { setEyeFixes([...have, ...fresh]); repairChanged(); }
}

function drawRepairs(ctx, mr) {
  const px = (x) => fx2px(mr, x), py = (y) => fy2px(mr, y);
  const path = (pts, ox = 0, oy = 0) => {
    ctx.beginPath();
    pts.forEach(([x, y], i) => (i ? ctx.lineTo(px(x + ox), py(y + oy)) : ctx.moveTo(px(x + ox), py(y + oy))));
    if (pts.length === 1) ctx.lineTo(px(pts[0][0] + ox) + 0.01, py(pts[0][1] + oy));
  };
  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  // With the marks switched off only the stroke being drawn stays up, so the
  // repair can be judged on the photo without its own outlines in the way.
  const d = editSession.drag;
  const live = d && d.kind === "repair-paint" ? d.op : null;
  // Opened eyes are left bare: an outline over them hides what it is there to show.
  const shown = (editSession.showRepairs ? healOps() : healOps().filter((op) => op === live))
    .filter((op) => !(op.fill && op.fill.model === "eyes"));
  for (const op of shown) {
    const on = op.enabled !== false;
    const rad = op.radius * mr.w;
    // A translucent band as wide as the brush, then a thin line down its middle.
    ctx.lineWidth = rad * 2;
    ctx.strokeStyle = on ? "rgba(255,255,255,0.16)" : "rgba(255,255,255,0.06)";
    path(op.points);
    ctx.stroke();
    ctx.lineWidth = 1.2;
    ctx.strokeStyle = on ? "rgba(255,255,255,0.85)" : "rgba(255,255,255,0.35)";
    if (op.kind === "spot") {
      ctx.beginPath();
      ctx.arc(px(op.points[0][0]), py(op.points[0][1]), rad, 0, Math.PI * 2);
    } else {
      path(op.points);
    }
    ctx.stroke();
    if (op.kind === "clone" || op.method === "patch") {
      // Where it copies from: the same path, dashed, and a line joining the two.
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = on ? "rgba(255,255,255,0.85)" : "rgba(255,255,255,0.35)";
      if (op.kind === "spot") {
        ctx.beginPath();
        ctx.arc(px(op.points[0][0] + op.dx), py(op.points[0][1] + op.dy), rad, 0, Math.PI * 2);
      } else {
        path(op.points, op.dx, op.dy);
      }
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(px(op.points[0][0] + op.dx), py(op.points[0][1] + op.dy));
      ctx.lineTo(px(op.points[0][0]), py(op.points[0][1]));
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }
  for (const c of editSession.showRepairs ? eyeFixes() : []) {
    ctx.lineWidth = 1.4;
    ctx.strokeStyle = c.kind === "pet" ? "rgba(255,209,102,0.9)" : "rgba(255,120,120,0.9)";
    ctx.beginPath();
    ctx.arc(px(c.cx), py(c.cy), c.r * mr.w, 0, Math.PI * 2);
    ctx.stroke();
  }
  const filling = [...pendingFills.filter((p) => p.rel === editSession.relPath).map((p) => p.op),
                   ...(d && d.kind === "repair-fill" ? [d.op] : [])];
  for (const op of filling) {
    ctx.lineWidth = op.radius * mr.w * 2;
    ctx.strokeStyle = "rgba(167,139,250,0.35)";
    path(op.points);
    ctx.stroke();
    ctx.lineWidth = 1.2;
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = "rgba(196,181,253,0.95)";
    path(op.points);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  if (d && d.kind === "eye") {
    ctx.lineWidth = 1.4;
    ctx.strokeStyle = "#ffffff";
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.arc(px(d.start.x), py(d.start.y), Math.max(d.r, 0.002) * mr.w, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  if (editSession.tool === "clone" && repairState.cloneSrc) {
    const x = px(repairState.cloneSrc.x), y = py(repairState.cloneSrc.y);
    for (const [width, colour] of [[4, "rgba(0,0,0,0.55)"], [1.6, "#fff"]]) {
      ctx.lineWidth = width;
      ctx.strokeStyle = colour;
      ctx.beginPath();
      ctx.moveTo(x - 8, y); ctx.lineTo(x + 8, y); ctx.moveTo(x, y - 8); ctx.lineTo(x, y + 8);
      ctx.stroke();
    }
  }
  // The brush ring is the cursor for the three painting tools, as for masks.
  if (isRepairBrush(editSession.tool) && editSession.hover) {
    const x = px(editSession.hover.x), y = py(editSession.hover.y);
    const rad = repairState.size / 1000 * mr.w;
    ctx.lineWidth = 3;
    ctx.strokeStyle = "rgba(0,0,0,0.55)";
    ctx.beginPath(); ctx.arc(x, y, rad, 0, Math.PI * 2); ctx.stroke();
    ctx.lineWidth = 1.4;
    ctx.strokeStyle = "#ffffff";
    ctx.beginPath(); ctx.arc(x, y, rad, 0, Math.PI * 2); ctx.stroke();
  }
  ctx.restore();
}

function bindRepairPanel() {
  $$("#edit-repair-group [data-repair-tool]").forEach((b) => b.addEventListener("click", async () => {
    const tool = b.dataset.repairTool;
    // A tool whose model is not here, or is switched off, asks for it now
    // rather than after a stroke has been painted for nothing.
    if (FILL_TOOL_MODEL[tool] && editSession.tool !== tool && !(await needModel(FILL_TOOL_MODEL[tool]))) return;
    // A mask selected under a repair tool would draw its handles over the work.
    if (editSession.tool !== tool) selectMask(-1, { silent: true });
    setEditTool(editSession.tool === tool ? null : tool);
    drawOverlay();
  }));
  $("#repair-size").addEventListener("input", (e) => {
    repairState.size = parseInt(e.target.value, 10);
    $("#repair-size-val").textContent = repairState.size;
    drawOverlay();
  });
  $("#redeye-auto").addEventListener("click", findRedEyes);
  $("#repair-list").addEventListener("click", (e) => {
    const again = e.target.closest("[data-heal-again]");
    if (again) { fillAgain(Number(again.dataset.healAgain)); return; }
    const del = e.target.closest("[data-heal-del]");
    if (del) { setHealOps(healOps().filter((_, i) => i !== Number(del.dataset.healDel))); repairChanged(); }
  });
  $("#repair-list").addEventListener("change", (e) => {
    const on = e.target.closest("[data-heal-on]");
    if (on) { healOps()[Number(on.dataset.healOn)].enabled = on.checked; repairChanged(); }
  });
  $("#redeye-list").addEventListener("click", (e) => {
    const del = e.target.closest("[data-eye-del]");
    if (del) { setEyeFixes(eyeFixes().filter((_, i) => i !== Number(del.dataset.eyeDel))); repairChanged(); }
  });
  // Opening or closing the panel shows or hides the markers on the photo.
  $("#edit-repair-group").addEventListener("toggle", drawOverlay);
}

// ---------- looks (colour LUTs) ----------
// The library is app-global and lists name and key only; the table stays on
// the server. The edit stores {key, name, amount}.
const lookState = { luts: [], matching: false };

async function loadLooks() {
  const res = await fetch("/api/luts", { cache: "no-store" });
  lookState.luts = res.ok ? (await res.json()).luts : [];
  renderLookPanel();
  renderRepairPanel();
}

function renderLookPanel() {
  const sel = $("#look-select");
  if (!sel || !editSession.edit) return;
  const cur = adjTarget().lut;
  const known = lookState.luts.some((l) => cur && l.key === cur.key);
  // A look the edit uses but the library no longer has (deleted, or another
  // machine) still renders from the project's copy, so it stays selectable.
  const extra = cur && !known ? [{ key: cur.key, name: cur.name || tr("(this photo's look)") }] : [];
  sel.innerHTML = `<option value="">${tr("None")}</option>` + [...lookState.luts, ...extra]
    .map((l) => `<option value="${l.key}">${escapeHtml(l.name || l.key)}</option>`).join("");
  sel.value = cur ? cur.key : "";
  $("#look-amount").value = cur ? cur.amount : 100;
  $("#look-amount-val").textContent = cur ? fmtSlider($("#look-amount"), cur.amount) : "";
  $("#look-amount").disabled = !cur;
  $("#look-delete").disabled = !(cur && known);
  $("#look-summary-state").textContent = cur ? cur.name || tr("on") : "";
  $("#look-match-picker").classList.toggle("hidden", !lookState.matching);
}

function setLook(entry, amount) {
  adjTarget().lut = entry
    ? { key: entry.key, name: entry.name || "", amount: amount ?? (adjTarget().lut?.amount || 100) }
    : null;
  renderLookPanel();
  setEditDirty();
  fetchEditPreview(true);
}

async function importLook(file) {
  const status = $("#look-status");
  status.textContent = tr`reading ${file.name}…`;
  const res = await fetch("/api/luts/import", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name: file.name, text: await file.text() }),
  });
  const d = await res.json();
  if (!res.ok) { status.textContent = trs(d.detail) || tr`import failed: ${res.status}`; return; }
  status.textContent = tr`imported ${d.name} (${d.dim === 3 ? tr`${d.size}³ cube` : tr`1D, ${d.size} points`})`;
  await loadLooks();
  setLook(d, 100);
}

// The reference comes from the same scene: matching is meant for one moment
// shot on two bodies, and the scene is where those frames sit together.
function renderMatchPicker() {
  const photo = state.filteredPhotos[editSession.idx];
  const scene = photo ? photo.scene : null;
  const pool = (state.byScene.get(scene) || []).filter((p) => p.rel_path !== editSession.relPath);
  $("#look-match-thumbs").innerHTML = pool.length
    ? pool.map((p) => `<button type="button" class="look-match-thumb" data-rel="${escapeAttr(p.rel_path)}" `
        + `title="${escapeHtml(basename(p.rel_path))}"><img loading="lazy" src="${thumbUrl(p)}" alt="" /></button>`).join("")
    : `<p class="note">${tr("No other photos in this scene.")}</p>`;
  $$("#look-match-thumbs .look-match-thumb").forEach((b) =>
    b.addEventListener("click", () => matchLookTo(b.dataset.rel)));
}

async function matchLookTo(reference) {
  const status = $("#look-status");
  status.textContent = tr`matching colours to ${basename(reference)}…`;
  const res = await fetch("/api/luts/match", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ rel_path: editSession.relPath, reference, edit: opticsPayload() }),
  });
  const d = await res.json();
  if (!res.ok) { status.textContent = trs(d.detail) || tr`match failed: ${res.status}`; return; }
  status.textContent = "";
  lookState.matching = false;
  await loadLooks();
  setLook(d, 100);
}

async function deleteLook() {
  const cur = adjTarget().lut;
  if (!cur || !(await sure(tr`Remove "${cur.name}" from the looks?`,
      tr("Photos that use it keep it; it is only no longer offered."), tr("Remove"), { danger: true }))) return;
  await fetch("/api/luts/delete", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ key: cur.key }),
  });
  await loadLooks();
}

function bindLookPanel() {
  $("#look-select").addEventListener("change", (e) => {
    const key = e.target.value;
    const entry = lookState.luts.find((l) => l.key === key)
      || (adjTarget().lut && adjTarget().lut.key === key ? adjTarget().lut : null);
    setLook(key ? entry : null);
  });
  $("#look-amount").addEventListener("input", (e) => {
    if (!adjTarget().lut) return;
    adjTarget().lut.amount = parseFloat(e.target.value);
    $("#look-amount-val").textContent = fmtSlider(e.target, e.target.value);
    setEditDirty();
    previewDuringDrag();
  });
  $("#look-import").addEventListener("click", () => $("#look-file").click());
  $("#look-file").addEventListener("change", (e) => {
    const f = e.target.files[0];
    e.target.value = "";          // picking the same file again still fires
    if (f) importLook(f);
  });
  $("#look-match").addEventListener("click", () => {
    lookState.matching = !lookState.matching;
    if (lookState.matching) renderMatchPicker();
    renderLookPanel();
  });
  $("#look-delete").addEventListener("click", deleteLook);
}

function renderFilmPanel() {
  if (!$("#film-fields")) return;
  buildFilmFields();
  const f = currentFilm();
  const on = !!f.enabled;
  $("#film-enabled").checked = on;
  const em = filmState.emulsions.find((x) => x.id === f.emulsion);
  const label = em ? em.name : f.stock;
  $("#film-summary-state").textContent = on ? trs(label) || tr("on") : "";
  $("#edit-film-group").classList.toggle("film-on", on);
  // "Default" is a chip like the stocks, because getting back to the starting
  // point is the same kind of action as picking one.
  $("#film-stocks").innerHTML =
    `<button class="film-stock film-default" data-stock="">${tr("Default")}</button>` +
    filmState.stocks.map((st) =>
      `<button class="film-stock${st.name === f.stock ? " active" : ""}" ` +
      `data-stock="${escapeHtml(st.name)}">${escapeHtml(trs(st.name))}</button>`).join("");
  $$("#film-stocks .film-stock").forEach((b) => {
    b.addEventListener("click", () => {
      if (!b.dataset.stock) {
        const d = filmState.defaults || FILM_DEFAULT;
        const { enabled, stock, ...params } = d;
        updateFilm({ ...params, enabled: true, stock: "" });
        return;
      }
      const st = filmState.stocks.find((x) => x.name === b.dataset.stock);
      if (!st) return;
      const { name, ...params } = st;
      updateFilm({ ...params, enabled: true, stock: name });
    });
  });
  // A datasheet stock brings its own curve and colour, so the curve and
  // colour sliders start again at zero and add to it; grain, halation and
  // strength stay as they are.
  $("#film-emulsions").innerHTML = filmState.emulsions.map((em) =>
    `<button class="film-stock${em.id === f.emulsion ? " active" : ""}" ` +
    `data-emulsion="${escapeHtml(em.id)}" title="${escapeHtml(trs(em.source))}">${escapeHtml(trs(em.name))}</button>`).join("");
  $$("#film-emulsions .film-stock").forEach((b) => {
    b.addEventListener("click", () => updateFilm({ emulsion: b.dataset.emulsion, enabled: true,
      stock: "", contrast: 0, crosstalk: 0, warmth: 0, split: 0 }));
  });
  // A setting newer than the edit's process does nothing until it is updated.
  const pv = (editSession.edit && editSession.edit.pv) || 1;
  for (const fld of FILM_FIELDS) {
    const sl = $(`#film-fields input[data-film="${fld.k}"]`);
    sl.value = f[fld.k];
    $(`#film-fields [data-film-val="${fld.k}"]`).textContent = fmtSlider(sl, f[fld.k]);
    if (fld.pv) $(`#film-fields [data-film-row="${fld.k}"]`).classList.toggle("hidden", pv < fld.pv);
  }
  $$("#film-fields input").forEach((i) => { i.disabled = !on; });
}

function updateFilm(patch) {
  moveUpProcess(editSession.edit);
  adjTarget().film = { ...currentFilm(), ...patch };
  syncProcessBadge();
  renderFilmPanel();
  setEditDirty();
  previewDuringDrag();
}

// ---------- watermark ----------
const wmState = { cameras: [], meta: null, built: false };

async function loadWatermarkInfo(relPath) {
  try {
    const q = relPath ? `?rel_path=${encodeURIComponent(relPath)}` : "";
    const res = await fetch("/api/watermark/info" + q, { cache: "no-store" });
    if (!res.ok) return;
    const info = await res.json();
    wmState.cameras = info.cameras || [];
    wmState.meta = info.meta || null;
  } catch { /* the panel still works, just without the catalogue */ }
  renderWatermarkPanel();
}

function buildWatermarkControls() {
  if (wmState.built) return;
  $("#wm-style").innerHTML = Object.entries(WM_STYLES).map(([s, name]) =>
    `<button type="button" data-wm-style="${s}">${name}</button>`).join("");
  $("#wm-position").innerHTML = Object.entries(WM_POSITIONS).map(([p, name]) =>
    `<button type="button" data-wm-pos="${p}" title="${name}">` +
    `<span class="wm-dot"></span></button>`).join("");
  $("#wm-tokens").innerHTML =
    `<span class="wm-token-label">${tr("Insert")}</span>` +
    WM_TOKENS.map((t) => `<button type="button" data-wm-token="${t}">{${t}}</button>`).join("");
  wmState.built = true;
}

// The watermark only exists on the edit once it is switched on; until then the
// photo carries no watermark at all and stays byte-identical on export.
function ensureWatermark() {
  if (!editSession.edit.watermark) {
    editSession.edit.watermark = { ...WM_DEFAULT, enabled: true, name: lastWatermarkName() };
  }
  return editSession.edit.watermark;
}

// Reuse the last name typed anywhere: nobody wants to retype it per photo.
function lastWatermarkName() {
  try { return localStorage.getItem("pcls.wm.name") || ""; } catch { return ""; }
}
function rememberWatermarkName(name) {
  try { localStorage.setItem("pcls.wm.name", name); } catch { /* private mode */ }
}

function renderWatermarkPanel() {
  buildWatermarkControls();
  const w = editSession.edit ? editSession.edit.watermark : null;
  const on = !!(w && w.enabled);
  const v = w || WM_DEFAULT;
  $("#wm-enabled").checked = on;
  $("#wm-summary-state").textContent = on ? tr("on") : "";
  $("#edit-wm-group").classList.toggle("wm-on", on);
  $$("#wm-style [data-wm-style]").forEach((b) =>
    b.classList.toggle("active", b.dataset.wmStyle === v.style));
  $$("#wm-position [data-wm-pos]").forEach((b) =>
    b.classList.toggle("active", b.dataset.wmPos === v.position));
  $("#wm-name").value = v.name;
  $("#wm-camera").value = v.camera;
  for (const k of ["line1", "line2", "line3"]) $(`#wm-${k}`).value = v[k];
  for (const k of ["size", "opacity", "margin"]) {
    $(`#wm-${k}`).value = v[k];
    $(`#wm-${k}-val`).textContent = v[k];
  }
  $("#wm-color").value = v.color;
  $("#wm-camera-list").innerHTML = wmState.cameras
    .map((c) => `<option value="${escapeHtml(c.name)}"></option>`).join("");
  const m = wmState.meta;
  $("#wm-detected").textContent = m && m.camera
    ? `EXIF: ${m.camera}${m.lens ? " · " + m.lens : ""}` +
      `${m.focal ? " · " + [m.focal, m.aperture, m.shutter, m.iso_text].filter(Boolean).join(" · ") : ""}`
    : tr("This photo has no camera details. Fill the fields in by hand.");
}

// `immediate` renders now; `dragging` is for a slider, which gets the drafts
// a drag does. Neither waits for a pause, which is right for typing.
function updateWatermark(patch, immediate, dragging) {
  const w = ensureWatermark();
  Object.assign(w, patch);
  if (patch.name != null) rememberWatermarkName(patch.name);
  renderWatermarkPanel();
  setEditDirty();
  if (dragging) previewDuringDrag();
  else fetchEditPreview(!!immediate);
}

function bindWatermarkUi() {
  buildWatermarkControls();
  $("#wm-enabled").addEventListener("change", (e) => {
    if (e.target.checked) ensureWatermark().enabled = true;
    else if (editSession.edit.watermark) editSession.edit.watermark.enabled = false;
    renderWatermarkPanel();
    setEditDirty();
    fetchEditPreview(true);
  });
  $("#wm-style").addEventListener("click", (e) => {
    const b = e.target.closest("[data-wm-style]");
    if (b) updateWatermark({ style: b.dataset.wmStyle, enabled: true }, true);
  });
  $("#wm-position").addEventListener("click", (e) => {
    const b = e.target.closest("[data-wm-pos]");
    if (b) updateWatermark({ position: b.dataset.wmPos, enabled: true }, true);
  });
  $("#wm-name").addEventListener("input", (e) => updateWatermark({ name: e.target.value }));
  $("#wm-camera").addEventListener("input", (e) => updateWatermark({ camera: e.target.value }));
  for (const k of ["line1", "line2", "line3"]) {
    $(`#wm-${k}`).addEventListener("input", (e) => updateWatermark({ [k]: e.target.value }));
  }
  for (const k of ["size", "opacity", "margin"]) {
    $(`#wm-${k}`).addEventListener("input", (e) =>
      updateWatermark({ [k]: parseInt(e.target.value, 10) }, false, true));
  }
  $("#wm-color").addEventListener("input", (e) => updateWatermark({ color: e.target.value }, true));
  $("#wm-white").addEventListener("click", () => updateWatermark({ color: "#ffffff" }, true));
  $("#wm-black").addEventListener("click", () => updateWatermark({ color: "#000000" }, true));
  // Token chips type into whichever line was last focused.
  $("#wm-tokens").addEventListener("click", (e) => {
    const b = e.target.closest("[data-wm-token]");
    if (!b) return;
    const target = $(`#wm-${wmState.lastLine || "line1"}`);
    const token = `{${b.dataset.wmToken}}`;
    const at = target.selectionStart ?? target.value.length;
    target.value = target.value.slice(0, at) + token + target.value.slice(at);
    target.focus();
    target.setSelectionRange(at + token.length, at + token.length);
    updateWatermark({ [target.id.replace("wm-", "")]: target.value }, true);
  });
  $$("[data-wm-line]").forEach((el) =>
    el.addEventListener("focus", () => { wmState.lastLine = el.id.replace("wm-", ""); }));
}

// ---------- local adjustments: panel ----------
// A mask that the server would drop on normalize (a brush with nothing painted)
// is invisible to save/dirty-tracking, so it never counts as an unsaved change.
// The same goes for a part with nothing painted yet, which the server drops
// from its mask.
function persistableMasks(masks) {
  return (masks || [])
    .filter((m) => m.type && !shapeWants(m))
    .map((m) => ((m.parts || []).some(shapeWants)
      ? { ...m, parts: m.parts.filter((p) => !shapeWants(p)) } : m));
}

function activeMask() {
  const i = editSession.activeMask;
  return (editSession.edit && i >= 0) ? (editSession.edit.masks[i] || null) : null;
}

// The shape the handles, the brush, feather and invert act on: the selected
// mask's own, or the part of it that is selected.
function activeShape() {
  const m = activeMask();
  if (!m) return null;
  const i = editSession.activePart;
  return (i >= 0 && m.parts && m.parts[i]) || m;
}

// Picking a brush or an object re-arms its tool, so painting or clicking goes on
// at once; any other drops a mask tool that no longer fits what is selected.
// Backing out with Esc only drops: it must not arm what it lands on.
function armForShape(arm = true) {
  const s = activeShape();
  if (arm && s && (s.type === "brush" || s.type === "object")) setEditTool(s.type);
  else if (editSession.tool && (!s || s.type !== editSession.tool)) setEditTool(null);
}

// The tint shows what a shape covers while it is being made, and goes as soon as
// one of the layer's adjustments is touched, as those are judged on the photo, or
// the layer is left. It ticks and clears its own box, so that the box always says
// what is seen. Once the box is clicked, or its key pressed, it is the person's:
// it stays as they left it until the next tool is picked up or the next shape made.
const TINTED_TOOLS = ["brush", "object", "depth"];

function showTint(on) {
  editSession.showMask = on;
  $("#mask-show").checked = on;
  drawOverlay();
}

function lendTint(on) {
  if (on === editSession.showMask || (!on && !editSession.tintLent)) return;
  if (on) editSession.tintLent = true;
  showTint(on);
}

function returnTint() {
  lendTint(false);
  editSession.tintLent = false;
}

function selectMask(idx, opts) {
  const masks = (editSession.edit && editSession.edit.masks) || [];
  const next = (idx >= 0 && idx < masks.length) ? idx : -1;
  const other = next !== editSession.activeMask;
  // Re-selecting the same mask (an undo, a slot) keeps the part it was on.
  if (other) { editSession.activePart = -1; returnTint(); }
  editSession.activeMask = next;
  const m = activeMask();
  if (!m || editSession.activePart >= (m.parts || []).length) editSession.activePart = -1;
  armForShape();
  // From one painted layer to another the tool stays in hand.
  if (other && TINTED_TOOLS.includes(editSession.tool)) lendTint(true);
  renderMaskList();
  renderMaskDetail();
  if (!(opts && opts.silent)) { syncEditSliders(); drawOverlay(); }
  syncGuideStep();
}

function selectPart(i, opts) {
  const m = activeMask();
  if (!m) return;
  editSession.activePart = (i >= 0 && i < (m.parts || []).length) ? i : -1;
  armForShape(!(opts && opts.backOut));
  renderMaskDetail();
  drawOverlay();
}

function setEditTool(tool) {
  const was = editSession.tool;
  editSession.tool = tool;
  // Painting blind is never what you want, nor is clicking on things.
  if (tool !== was && TINTED_TOOLS.includes(tool)) lendTint(true);
  // The button lit is the kind the tool is drawing.
  $$("#edit-modal [data-add-part]").forEach((b) =>
    b.classList.toggle("armed", b.dataset.addPart === tool));
  $("#wb-pick").classList.toggle("armed", tool === "wb");
  $("#point-pick").classList.toggle("armed", tool === "point");
  $$("#edit-repair-group [data-repair-tool]").forEach((b) =>
    b.classList.toggle("armed", b.dataset.repairTool === tool));
  const wrap = $(".edit-canvas-wrap");
  wrap.classList.toggle("tool-place", tool === "radial" || tool === "linear" || tool === "object" || tool === "depth"
    || tool === "redeye" || tool === "peteye");
  wrap.classList.toggle("tool-brush", tool === "brush" || isRepairBrush(tool));
  wrap.classList.toggle("tool-crop", tool === "crop");
  wrap.classList.toggle("tool-wb", tool === "wb" || tool === "point");
  const text = tool === "radial" ? tr("Drag on the photo to place the ellipse")
    : tool === "linear" ? tr("Drag on the photo to set the gradient direction")
    : tool === "brush" ? tr("Paint over the area · Alt = erase · [ ] = brush size")
    : tool === "object" ? tr("Click what you want, or drag a box round it · Alt-click what does not belong · click a mark to remove it")
    : tool === "depth" ? tr("Click something: the range goes round its distance")
    : tool === "crop" ? tr("Drag the box or its corners · press Crop again when done")
    : tool === "wb" ? tr("Click something that should be grey: a white wall, a grey card, a white shirt")
    : tool === "point" ? tr("Click the colour to move: a muddy sky, dull water, olive leaves")
    : tool === "spot" ? tr("Click a dust spot or blemish · [ ] = size")
    : tool === "heal" ? tr("Paint over what should go; it fills from around it · [ ] = size")
    : tool === "fill" ? tr("Paint over what should go; a model draws skin, hair or whatever is around it · [ ] = size")
    : tool === "gen" ? tr("Paint over a larger area; a diffusion model redraws it in about 20 seconds · [ ] = size")
    : tool === "clone" ? (repairState.cloneSrc ? tr("Paint where the copy goes · Alt-click to pick a new source")
                                               : tr("Alt-click (or click) where to copy from"))
    : tool === "redeye" ? tr("Drag from the centre of the pupil out to the edge of the iris")
    : tool === "peteye" ? tr("Drag from the centre of the eye out to the edge of the glow")
    : "";
  const reshaped = !!editSession.edit && portraitHas(editSession.edit.portrait, reshapeKeys());
  const hint = $("#edit-tool-hint");
  const says = text && placingTool(tool) && reshaped ? tr`${text} · shape changes show again when the tool is
    put down` : text;
  hint.textContent = says;
  hint.classList.toggle("hidden", !text);
  if (FOUND_MODEL[tool] && editSession.relPath) {
    // Read as soon as the tool is out, so the first click has less to wait for, or nothing.
    const rel = editSession.relPath;
    hint.textContent = tr`Reading the photo… · ${says}`;
    photoRead(tool).then(() => {
      if (editSession.tool === tool && editSession.relPath === rel) hint.textContent = says;
    });
  }
  // Arming or dropping the crop tool changes whether the frame is shown cropped,
  // and a tool that places something whether anybody is shown reshaped, so the
  // preview has to be asked for again.
  if (was === "crop" || tool === "crop") {
    syncCropControls();
    fetchEditPreview(true);
  } else if (reshaped && placingTool(was) !== placingTool(tool)) {
    fetchEditPreview(true);
  }
  drawOverlay();
}

function addLayer() {
  if (editSession.tab !== "adjust") setEditTab("adjust");
  if (!editSession.relPath) return null;
  if (editSession.edit.masks.length >= MASK_MAX) {
    $("#edit-status").textContent = tr`layer limit reached (${MASK_MAX})`;
    return null;
  }
  editSession.edit.masks.push(newLayer());
  selectMask(editSession.edit.masks.length - 1);
  return activeMask();
}

// Add a shape to the selected layer, or to a new one when the whole photo is
// selected. An empty layer's first shape becomes its own and `op` does not
// matter, as there is nothing above it; later ones stack by `op`. The shape
// lands selected, with its tool armed: a radial or a gradient lands centred so
// it shows at once, and the next drag puts it where it belongs.
async function addShape(kind, op, group) {
  if (activeMask() && (activeMask().parts || []).length >= PART_MAX) {
    $("#edit-status").textContent = tr`shape limit reached (${PART_MAX + 1} in one layer)`;
    return;
  }
  // The model is fetched on the first automatic shape, not at startup: a shoot
  // with no people in it should never pay for it. And before a layer is made for
  // the shape, so that turning it down leaves nothing behind.
  if (kind === "auto" && !(await ensureSegmentModel())) return;
  if (FOUND_MODEL[kind] && !(await needModel(FOUND_MODEL[kind]))) return;
  const m = activeMask() || addLayer();
  if (!m) return;
  const r = overlayRect();
  const aspect = r.h ? r.w / r.h : 1;
  if (!m.type) {
    Object.assign(m, { type: kind, invert: false, ...shapeDefaults(kind, aspect, group) });
    editSession.activePart = -1;
  } else {
    m.parts = m.parts || [];
    m.parts.push(newPart(kind, op, aspect, group));
    editSession.activePart = m.parts.length - 1;
  }
  // Nothing to drag for a selection the photo makes.
  setEditTool(kind === "auto" || kind === "range" ? null : kind);
  lendTint(true);
  maskChanged(!shapeWants(activeShape()));
}

// What a shape is, beyond its type, feather and invert: removing a layer's first
// shape takes these off it before the next shape's are put on.
const SHAPE_KEYS = ["cx", "cy", "rx", "ry", "angle", "x1", "y1", "x2", "y2", "strokes", "group", "clicks", "box", "near", "far"];

// Remove one of the selected layer's shapes. The first goes like any other:
// the next takes its place, and how that one was stacked stops mattering, as
// there is nothing above it any more. Removing the last leaves the layer
// empty, sliders and all, for another shape; Del on an empty layer removes it.
function deleteShape(i) {
  const m = activeMask();
  if (!m) return;
  if (i >= 0) { deletePart(i); return; }
  if (!m.type) { deleteMask(editSession.activeMask); return; }
  for (const k of SHAPE_KEYS) delete m[k];
  // The layer's range is a shape's (cloneMask moved any refinement into one).
  m.range_luma = null;
  m.range_color = null;
  if ((m.parts || []).length) {
    const { op, ...next } = m.parts.shift();
    Object.assign(m, cloneShape(next));
  } else {
    Object.assign(m, { type: null, invert: false, feather: 50 });
  }
  editSession.activePart = -1;
  armForShape();
  maskChanged(true);
}

function deletePart(i) {
  const m = activeMask();
  if (!m || !m.parts || !m.parts[i]) return;
  m.parts.splice(i, 1);
  editSession.activePart = -1;
  armForShape();
  maskChanged(true);
}

// ---------- range refinement ----------

function buildMaskRangeFields() {
  const wrap = $("#mask-range-fields");
  if (!wrap || wrap.dataset.built) return;
  wrap.innerHTML = LUMA_RANGE_FIELDS.map((f) =>
    `<label class="look-row" title="${escapeHtml(f.hint)}">` +
    `${sliderName(f)}` +
    `<input type="range" data-luma="${f.k}" ${sliderAttrs(f)} />` +
    `<span class="look-val" data-luma-val="${f.k}"></span></label>`).join("");
  wrap.addEventListener("input", (e) => {
    const sl = e.target.closest("input[type=range][data-luma]");
    if (!sl) return;
    const s = activeShape();
    if (!s || s.type !== "range" || !s.range_luma) return;
    s.range_luma[sl.dataset.luma] = parseFloat(sl.value);
    // Keep the window the right way round rather than letting it invert
    // silently, which would select nothing and look like a broken slider.
    if (s.range_luma.lo > s.range_luma.hi) {
      if (sl.dataset.luma === "lo") s.range_luma.hi = s.range_luma.lo;
      else s.range_luma.lo = s.range_luma.hi;
    }
    maskChanged(false);
  });
  wrap.dataset.built = "1";
}

// The tones a Range shape selects. A layer is narrowed to some tones by a Range
// that intersects it, so these sliders are a shape's, like its handles.
function renderShapeRange(s) {
  const tools = $("#mask-range-tools");
  buildMaskRangeFields();
  const on = s.type === "range" && !!s.range_luma;
  tools.classList.toggle("hidden", !on);
  $("#mask-range-fields").classList.toggle("hidden", !on);
  if (!on) return;
  for (const f of LUMA_RANGE_FIELDS) {
    const v = r1(s.range_luma[f.k] ?? 0);
    const sl = $(`#mask-range-fields input[data-luma="${f.k}"]`);
    sl.value = v;
    $(`#mask-range-fields [data-luma-val="${f.k}"]`).textContent = fmtSlider(sl, v);
  }
  // Say when the range is doing nothing rather than leaving it a mystery.
  $("#mask-range-note").classList.toggle("warn", lumaRangeIsAll(s.range_luma));
}

// ---------- automatic mask previews ----------
// The editor rasterizes a radial or a brush itself, from the same numbers the
// server has. It cannot do that for a segmentation, so the alpha is fetched as
// an image (white with the coverage in its alpha channel, which is exactly what
// the tint pipeline wants) and cached per photo and group.
//
// All are found on the corrected frame, so the key carries the optics: those
// of the last settled render, which a drag of them does not change on every step.
//
// Each shape has one request out at a time, and of those asked for meanwhile only the
// newest is sent after it. What landed last stays up until then: a range or a depth
// being dragged asks for another on every step, and showed none of them.
const TINTS_MAX = 8;                 // pictures the size of the preview, 11 MB each
const fetchedTints = new Map();      // key -> ImageBitmap, the least recently used first
const shapeTints = new WeakMap();    // shape -> { rel, key, img, busy, next }

function fetchedTint(shape, probe) {
  const rel = editSession.relPath, optics = editSession.settledOptics || opticsPayload();
  const key = `${rel}|${JSON.stringify([probe, optics])}`;
  let at = shapeTints.get(shape);
  if (!at || at.rel !== rel) shapeTints.set(shape, at = { rel, key: "", img: null, busy: false, next: null });
  if (at.key === key) { at.next = null; return at.img; }
  const kept = fetchedTints.get(key);
  if (kept) {
    fetchedTints.delete(key);
    fetchedTints.set(key, kept);
    Object.assign(at, { key, img: kept, next: null });
    return kept;
  }
  const ask = { key, body: JSON.stringify({ rel_path: rel, mask: probe, edit: optics }) };
  if (at.busy) at.next = ask; else askForTint(at, ask);
  return at.img;
}

async function askForTint(at, ask) {
  at.busy = true;
  const res = await fetch("/api/mask/preview", { ...JSON_POST, body: ask.body });
  if (res.ok) {
    const img = await createImageBitmap(await res.blob());
    fetchedTints.set(ask.key, img);
    if (fetchedTints.size > TINTS_MAX) fetchedTints.delete(fetchedTints.keys().next().value);
    Object.assign(at, { key: ask.key, img });
  }
  at.busy = false;
  const next = at.next;
  at.next = null;
  if (next && next.key !== ask.key) askForTint(at, next);
  // Without this what has landed would wait for the next pointer move to show.
  if (res.ok) drawOverlay();
}

const TINT_PROBE = { enabled: true, invert: false, feather: 0, amount: 100, adj: { exposure: 1 } };

// An automatic shape, an object or a depth. The feather is drawn here, except a depth's,
// which is over distance.
function foundTintImage(s) {
  return fetchedTint(s, s.type === "auto" ? { ...TINT_PROBE, type: "auto", group: s.group }
    : s.type === "object" ? { ...TINT_PROBE, type: "object", clicks: s.clicks, box: s.box }
    : { ...TINT_PROBE, type: "depth", near: s.near, far: s.far, feather: s.feather });
}

// A range selection is measured on a fixed grid over the whole ungraded frame,
// so reproducing it here from a displayed preview would give a different answer
// than the one being graded. Fetch it instead, keyed on the parameters that
// decide it; the mask's identity does not, since two masks with the same range
// select the same pixels.
function rangeTintImage(mask) {
  // A bare range over the whole frame: the shape, if any, is painted separately
  // and the two are multiplied by the canvas, exactly as the server multiplies
  // them when it grades.
  return fetchedTint(mask.range_luma || mask.range_color,
                     { ...TINT_PROBE, type: "range", range_luma: mask.range_luma, range_color: mask.range_color });
}

// ---------- objects and depth ----------
// What the server has to read of a photo before it can answer: a second for its
// objects, half a one for its distances, then kept there. The distances come back too,
// for the scale in the panel. `null` while the model is missing or the photo is.
const photoReads = new Map();

function photoRead(kind) {
  const body = JSON.stringify({ rel_path: editSession.relPath, kind, edit: editSession.settledOptics || opticsPayload() });
  if (!photoReads.has(body)) {
    const read = fetch("/api/mask/ready", { ...JSON_POST, body }).then(async (res) => {
      if (!res.ok) { photoReads.delete(body); return null; }
      const got = await res.json();
      return got.far ? { w: got.w, h: got.h, far: Uint8Array.from(atob(got.far), (c) => c.charCodeAt(0)) } : got;
    });
    photoReads.set(body, read);
    if (photoReads.size > 6) photoReads.delete(photoReads.keys().next().value);
  }
  return photoReads.get(body);
}

const OBJECT_DRAG = 5;       // px the pointer moves before a click is a box
const CLICK_MARK = 7;        // px radius of a click's mark

// Which of an object's marks is under `f`, or -1.
function clickMarkAt(s, r, f) {
  return (s.clicks || []).findIndex(([x, y]) =>
    Math.hypot(fx2px(r, x) - fx2px(r, f.x), fy2px(r, y) - fy2px(r, f.y)) <= CLICK_MARK + 2);
}

// A click says what the object is, or what it is not. A box round it starts over.
function objectClicked(d) {
  const s = activeShape();
  if (d.box) {
    s.box = d.box;
    s.clicks = [];
  } else if (d.mark >= 0) {
    s.clicks.splice(d.mark, 1);
  } else if (d.take && shapeWants(s)) {
    $("#edit-status").textContent = tr("click what you want first, then what does not belong");
    drawOverlay();
    return;
  } else if (s.clicks.length >= CLICKS_MAX) {
    $("#edit-status").textContent = tr`that is all the clicks one object takes (${CLICKS_MAX})`;
    drawOverlay();
    return;
  } else {
    s.clicks.push([d.start.x, d.start.y, d.take ? 0 : 1]);
  }
  maskChanged(true);
}

function drawObjectMarks(ctx, s, r) {
  if (editSession.tool !== "object") return;
  const d = editSession.drag && editSession.drag.kind === "object" ? editSession.drag : null;
  const box = d && d.box ? d.box : s.box;
  ctx.save();
  ctx.lineWidth = 1.5;
  if (box) {
    const x = fx2px(r, box[0]), y = fy2px(r, box[1]), w = fx2px(r, box[2]) - x, h = fy2px(r, box[3]) - y;
    ctx.setLineDash(d && d.box ? [] : [5, 4]);
    ctx.strokeStyle = "rgba(0,0,0,0.6)";
    ctx.strokeRect(x + 1, y + 1, w, h);
    ctx.strokeStyle = "rgba(255,255,255,0.95)";
    ctx.strokeRect(x, y, w, h);
    ctx.setLineDash([]);
  }
  for (const [fx, fy, want] of (d && d.box ? [] : s.clicks)) {
    const x = fx2px(r, fx), y = fy2px(r, fy);
    ctx.beginPath();
    ctx.arc(x, y, CLICK_MARK, 0, Math.PI * 2);
    ctx.fillStyle = want ? "#fff" : "#16161a";
    ctx.fill();
    ctx.strokeStyle = want ? "rgba(0,0,0,0.65)" : "rgba(255,255,255,0.9)";
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x - 3.5, y);
    ctx.lineTo(x + 3.5, y);
    if (want) { ctx.moveTo(x, y - 3.5); ctx.lineTo(x, y + 3.5); }
    ctx.strokeStyle = want ? "#16161a" : "#fff";
    ctx.stroke();
  }
  ctx.restore();
}

// The distance at `f`, 0 to 100, or null off the photo.
function distanceAt(map, f) {
  if (!map || f.x < 0 || f.x > 1 || f.y < 0 || f.y > 1) return null;
  const x = Math.min(map.w - 1, Math.floor(f.x * map.w)), y = Math.min(map.h - 1, Math.floor(f.y * map.h));
  return map.far[y * map.w + x] / 2.55;
}

async function pickDistance(f) {
  const s = activeShape(), at = distanceAt(await photoRead("depth"), f);
  if (at === null || activeShape() !== s) return;
  s.near = Math.round(Math.max(0, at - DEPTH_ROUND));
  s.far = Math.round(Math.min(100, at + DEPTH_ROUND));
  setEditTool(null);
  maskChanged(true);
}

function buildDepthFields() {
  const wrap = $("#mask-depth-fields");
  if (wrap.dataset.built) return;
  wrap.dataset.built = "1";
  wrap.innerHTML = DEPTH_FIELDS.map((f) =>
    `<label class="look-row" title="${escapeHtml(f.hint)}">` +
    `${sliderName(f)}` +
    `<input type="range" data-depth="${f.k}" ${sliderAttrs(f)} />` +
    `<span class="look-val" data-depth-val="${f.k}"></span></label>`).join("");
  wrap.addEventListener("input", (e) => {
    if (e.target.dataset.depth) setDepthEnd(e.target.dataset.depth, parseFloat(e.target.value));
  });
  $("#mask-depth-pick").addEventListener("click", () => setEditTool(editSession.tool === "depth" ? null : "depth"));
  // The ends of the range are handles on the scale as well.
  const strip = $("#mask-depth-strip");
  const at = (e) => { const b = strip.getBoundingClientRect(); return Math.round(Math.min(100, Math.max(0, (e.clientX - b.left) / b.width * 100))); };
  let end = null;
  strip.addEventListener("pointerdown", (e) => {
    const s = activeShape(), v = at(e);
    end = Math.abs(v - s.near) <= Math.abs(v - s.far) ? "near" : "far";
    strip.setPointerCapture(e.pointerId);
    setDepthEnd(end, v);
  });
  strip.addEventListener("pointermove", (e) => { if (end) setDepthEnd(end, at(e)); });
  for (const over of ["pointerup", "pointercancel"]) strip.addEventListener(over, () => { end = null; });
}

// One end of the range moved; the other gives way rather than let it turn inside out.
function setDepthEnd(k, v) {
  const s = activeShape();
  if (!s || s.type !== "depth") return;
  if (editSession.tintLent) lendTint(true);
  s[k] = v;
  if (s.near > s.far) s[k === "near" ? "far" : "near"] = v;
  renderDepthTools(s);
  renderMaskParts(activeMask());
  drawOverlay();
  setEditDirty();
  previewDuringDrag();
}

function renderDepthTools(s) {
  const on = s.type === "depth";
  $("#mask-depth-tools").classList.toggle("hidden", !on);
  if (!on) return;
  buildDepthFields();
  for (const f of DEPTH_FIELDS) {
    const sl = $(`#mask-depth-fields input[data-depth="${f.k}"]`), v = r1(s[f.k]);
    sl.value = v;
    $(`#mask-depth-fields [data-depth-val="${f.k}"]`).textContent = fmtSlider(sl, v);
    paintSlider(sl);
  }
  $("#mask-depth-pick").classList.toggle("active", editSession.tool === "depth");
  drawDepthStrip(s);
}

// How much of the photo lies at each distance, the range over it, and where the thing
// under the pointer is.
async function drawDepthStrip(s, under = null) {
  const map = await photoRead("depth");
  if (activeShape() !== s) return;
  const cv = $("#mask-depth-strip"), dpr = window.devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
  if (!W) return;
  cv.width = Math.round(W * dpr);
  cv.height = Math.round(H * dpr);
  const ctx = cv.getContext("2d"), ink = getComputedStyle(cv);
  ctx.scale(dpr, dpr);
  const x = (v) => v / 100 * W, fade = Math.max(1, s.feather / 2);
  if (map) {
    if (!map.bars) {
      const bars = new Float32Array(64);
      for (const v of map.far) bars[Math.min(63, v >> 2)] += 1;
      const top = [...bars].sort((a, b) => b - a)[3] || 1;       // a few tall bars, a sky's, must not flatten the rest
      map.bars = bars.map((b) => Math.min(1, b / top));
    }
    map.bars.forEach((b, i) => {
      const v = (i + 0.5) / 64 * 100;
      const inside = v >= s.near && v <= s.far;
      ctx.fillStyle = inside ? ink.getPropertyValue("--lit") : ink.getPropertyValue("--ink-3");
      ctx.globalAlpha = inside ? 0.95 : 0.55;
      ctx.fillRect(x(i / 64 * 100), H - 1 - b * (H - 5), W / 64 - 1, 1 + b * (H - 5));
    });
    ctx.globalAlpha = 1;
  }
  ctx.fillStyle = ink.getPropertyValue("--lit");
  ctx.globalAlpha = 0.16;
  ctx.beginPath();
  ctx.moveTo(s.near > 0 ? x(Math.max(0, s.near - fade)) : 0, H);
  ctx.lineTo(x(s.near), 0);
  ctx.lineTo(x(s.far), 0);
  ctx.lineTo(s.far < 100 ? x(Math.min(100, s.far + fade)) : W, H);
  ctx.fill();
  ctx.globalAlpha = 1;
  for (const v of [s.near, s.far]) ctx.fillRect(Math.min(W - 2, Math.max(0, x(v) - 1)), 0, 2, H);
  if (under !== null) {
    ctx.fillStyle = "#fff";
    ctx.fillRect(x(under) - 0.5, 0, 1, H);
  }
}

// The scale follows the pointer over the photo, so it can be read there too.
async function showDistanceUnder(f) {
  const s = activeShape();
  if (s && s.type === "depth") drawDepthStrip(s, distanceAt(await photoRead("depth"), f));
}

async function ensureSegmentModel() {
  const res = await fetch("/api/segment/status", { cache: "no-store" });
  const info = await res.json();
  if (info.model_ready) return true;
  const mb = Math.round((info.size || 0) / 1e6);
  $("#edit-status").textContent = tr`fetching the segmentation model (${mb} MB)…`;
  const got = await fetch("/api/segment/download", { method: "POST" });
  const done = await got.json();
  $("#edit-status").textContent = done.model_ready ? "" : tr("model download failed");
  return !!done.model_ready;
}

function deleteMask(idx) {
  if (!editSession.edit.masks[idx]) return;
  editSession.edit.masks.splice(idx, 1);
  editSession.activePart = -1;    // the index now names another mask
  selectMask(Math.min(idx, editSession.edit.masks.length - 1));
  setEditDirty();
  fetchEditPreview(true);
}

function duplicateActiveMask() {
  const m = activeMask();
  if (!m || editSession.edit.masks.length >= MASK_MAX) return;
  const copy = cloneMask(m);
  copy.name = "";
  if (copy.type === "radial") { copy.cx += 0.04; copy.cy += 0.04; }
  editSession.edit.masks.splice(editSession.activeMask + 1, 0, copy);
  selectMask(editSession.activeMask + 1);
  setEditDirty();
  fetchEditPreview(true);
}

// ---------- editor tabs ----------
// Six, one open at a time. Which one was last open is a per-viewer convenience
// and kept in the browser; what each tab holds is in index.html.
const EDIT_TABS = ["adjust", "retouch", "geometry", "output"];
const EDIT_TAB_KEY = "pcls.editTab";
// The tools each tab arms. Leaving a tab puts its tool down: a brush still
// armed on Adjust would paint a layer nobody can see.
const TAB_TOOLS = {
  adjust: ["wb", "radial", "linear", "brush", "object", "depth"],
  retouch: [...REPAIR_TOOLS], geometry: ["crop"], output: [],
};

function savedEditTab() {
  let t = null;   // a tab this version no longer has (layers, looks) falls back to Adjust
  try { t = localStorage.getItem(EDIT_TAB_KEY); } catch { t = null; }
  return EDIT_TABS.includes(t) ? t : "adjust";
}

function setEditTab(tab) {
  if (!EDIT_TABS.includes(tab)) throw new Error(`unknown editor tab ${tab}`);
  openPresetPanel(false);
  openGuidePanel(false);
  const was = editSession.tab;
  editSession.tab = tab;
  for (const k of EDIT_TABS) {
    $(`#edit-tab-${k}`).hidden = k !== tab;
    const b = $(`#edit-tabbtn-${k}`);
    b.classList.toggle("active", k === tab);
    b.setAttribute("aria-selected", String(k === tab));
  }
  try { localStorage.setItem(EDIT_TAB_KEY, tab); } catch { /* private */ }
  if (editSession.tool && !TAB_TOOLS[tab].includes(editSession.tool)) setEditTool(null);
  if (tab === "adjust") armForShape();
  syncSliderTarget();
  if (was !== tab) {
    syncEditSliders();
    $(".edit-controls").scrollTop = 0;
  }
  if (portraitShown() && editSession.relPath) loadPortraitFaces();
  drawOverlay();
}

// A tab says when it holds something, so a crop or a heal is not forgotten
// behind a tab nobody opened: the number of layers, or a dot.
function syncTabBadges() {
  const e = editSession.edit;
  if (!e) return;
  const n = (e.masks || []).length;
  const held = {
    adjust: n > 0 || !isNeutralEdit({ ...e, masks: [], crop: null, tilt: 0, lens: null,
                                      transform: null, healing: null, redeye: null,
                                      portrait: null, watermark: null }),
    retouch: !!(e.healing || e.redeye || portraitSet(e.portrait)),
    geometry: !!(e.crop || Math.abs(e.tilt || 0) > 1e-4
                 || canonOptic(e.lens, LENS_DEFAULT) || canonOptic(e.transform, TRANSFORM_DEFAULT)),
    output: !watermarkIsNeutral(e.watermark),
  };
  // Adjust counts its layers when it has any, as they are what is easy to lose
  // sight of with the whole photo picked.
  for (const k of EDIT_TABS) {
    const badge = $(`[data-tab-badge="${k}"]`);
    const count = k === "adjust" && n > 0;
    badge.textContent = count ? String(n) : "";
    badge.classList.toggle("dot", held[k] && !count);
    badge.classList.toggle("count", count);
  }
}

function syncMaskGroup() {
  syncTabBadges();
}

// Which editor sections were left open, kept across photos and sessions.
const EDIT_GROUPS_KEY = "pcls.editGroups";

function restoreEditGroups() {
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem(EDIT_GROUPS_KEY) || "{}"); } catch { saved = {}; }
  $$("#edit-modal :is(details.edit-group, details.edit-sub)[id]").forEach((d) => {
    if (d.id in saved) d.open = saved[d.id];
    d.addEventListener("toggle", () => {
      let now = {};
      try { now = JSON.parse(localStorage.getItem(EDIT_GROUPS_KEY) || "{}"); } catch { now = {}; }
      now[d.id] = d.open;
      try { localStorage.setItem(EDIT_GROUPS_KEY, JSON.stringify(now)); } catch { /* private */ }
    });
  });
}

function renderMaskList() {
  syncMaskGroup();
  const list = $("#mask-list");
  if (!list) return;
  const masks = (editSession.edit && editSession.edit.masks) || [];
  const rows = [
    `<div class="mask-row${editSession.activeMask < 0 ? " active" : ""}" data-mask="-1">` +
    `<span class="mask-eye-spacer"></span>` +
    `<span class="mask-icon">${icon("sliders")}</span>` +
    `<span class="mask-name">${tr("Whole photo")}</span></div>`,
  ];
  masks.forEach((m, i) => {
    const n = (m.parts || []).length;
    const hint = !m.type ? tr("no shape yet")
      : maskAdjNeutral(m) ? tr("no effect yet")
      : shapeWants(m) ? shapeWants(m)
      : n ? tr`${n + 1} shapes` : "";
    rows.push(
      `<div class="mask-row${i === editSession.activeMask ? " active" : ""}` +
      `${m.enabled ? "" : " off"}" data-mask="${i}">` +
      `<button class="mask-eye" data-mask-toggle="${i}" title="${m.enabled ? tr("Turn this layer off") : tr("Turn this layer on")}">` +
      `${icon(m.enabled ? "eyeOpen" : "eyeShut")}</button>` +
      `<span class="mask-icon">${icon("layers")}</span>` +
      `<span class="mask-name">${escapeHtml(maskLabel(m, i))}</span>` +
      `<span class="mask-hint">${hint}</span>` +
      `<button class="mask-del" data-mask-del="${i}" title="${tr("Delete this layer")}">×</button></div>`
    );
  });
  list.innerHTML = rows.join("");
}

// The panels whose values are not plain sliders, redrawn when the target
// changes: a layer carries all of them, as the photo does.
function renderTargetPanels() {
  renderCurveChannels();
  drawCurve();
  renderHslPanel();
  renderGradePanel();
  renderLookPanel();
  renderFilmPanel();
}

// Everything that says whose sliders they are: which sections and rows show,
// the heading over them, and what Auto, the white-balance picker and Reset act
// on.
function syncSliderTarget() {
  const m = editingLayer();
  if (editSession.edit && syncSliderTarget.last !== m) {
    syncSliderTarget.last = m;
    renderTargetPanels();
  }
  $("#mask-context").textContent = m ? tr`${maskLabel(m, editSession.activeMask)} sliders` : "";
  $("#mask-context").classList.toggle("hidden", !m);
  // Auto-tone and the white-balance picker write the whole photo's values.
  $("#edit-auto").disabled = !!m;
  $("#wb-pick").disabled = !!m;
  // "Reset mask" read as if it might delete the mask or undo its shape. Say
  // exactly what it zeroes.
  const reset = $("#edit-reset");
  reset.textContent = m ? tr("Reset sliders") : tr("Reset all");
  reset.dataset.tip = m
    ? tr("Zero this layer's sliders; its shapes stay")
    : tr("Clear every adjustment, layer and watermark on this photo");
  $$("#edit-modal .look-row[data-field]").forEach((row) => {
    row.classList.toggle("hidden", !!m && !MASK_LOCAL_KEYS.has(row.dataset.field));
  });
}

function renderMaskDetail() {
  const m = activeMask();
  const detail = $("#mask-detail");
  detail.classList.toggle("hidden", !m);
  syncSliderTarget();
  if (!m) return;
  const nameEl = $("#mask-name");
  // Don't fight the user mid-word if the panel re-renders while typing.
  if (document.activeElement !== nameEl) nameEl.value = m.name || "";
  nameEl.placeholder = maskLabel({ ...m, name: "" }, editSession.activeMask);
  renderMaskParts(m);
  // Invert, feather, the range, the group and the brush belong to the selected
  // shape, and an empty layer has none; the amount is the whole layer's.
  const s = activeShape();
  const shaped = !!s.type;
  $("#mask-invert").classList.toggle("hidden", !shaped);
  $("#mask-handles-note").classList.toggle("hidden", s.type !== "radial" && s.type !== "linear");
  $("#mask-feather-row").classList.toggle("hidden", !shaped || s.type === "range");
  $("#mask-invert").textContent = s.invert ? tr("Affect: outside") : tr("Affect: inside");
  $("#mask-invert").classList.toggle("active", !!s.invert);
  $("#mask-feather").value = s.feather;
  $("#mask-feather-val").textContent = fmtSlider($("#mask-feather"), s.feather);
  $("#mask-amount").value = m.amount;
  $("#mask-amount-val").textContent = fmtSlider($("#mask-amount"), m.amount);
  renderShapeRange(s);
  renderDepthTools(s);
  $("#mask-object-tools").classList.toggle("hidden", s.type !== "object");
  if (s.type === "object") {
    $("#mask-object-add").classList.toggle("active", !editSession.objectTake);
    $("#mask-object-take").classList.toggle("active", editSession.objectTake);
    $("#mask-object-clear").disabled = !s.box && !s.clicks.length;
  }
  const auto = s.type === "auto";
  $("#mask-auto-tools").classList.toggle("hidden", !auto);
  if (auto) {
    $("#mask-auto-groups").innerHTML = AUTO_GROUPS.map((g) =>
      `<button type="button" class="mask-auto-group${g.k === s.group ? " active" : ""}" ` +
      `data-auto-group="${g.k}">${g.label}</button>`).join("");
    $$("#mask-auto-groups .mask-auto-group").forEach((b) => {
      b.addEventListener("click", () => {
        if (b.dataset.autoGroup === s.group) return;
        s.group = b.dataset.autoGroup;
        maskChanged(true);
      });
    });
  }
  const brush = s.type === "brush";
  $("#mask-brush-tools").classList.toggle("hidden", !brush);
  if (brush) {
    $("#mask-brush-size").value = editSession.brush.size;
    $("#mask-brush-size-val").textContent = editSession.brush.size;
    $("#mask-brush-paint").classList.toggle("active", !editSession.brush.erase);
    $("#mask-brush-erase").classList.toggle("active", editSession.brush.erase);
    $("#mask-brush-undo").disabled = !s.strokes.length;
  }
  $$("#mask-detail input[type=range]").forEach(paintSlider);
}

function shapeLabel(s) {
  if (s.type === "auto") return autoGroupLabel(s.group);
  if (s.type === "range" && s.range_luma) return tr`Range ${r1(s.range_luma.lo)}–${r1(s.range_luma.hi)}`;
  if (s.type === "depth") return tr`Depth ${r1(s.near)}–${r1(s.far)}`;
  return MASK_KINDS[s.type].label;
}

// The mask's shapes, its own first: click one to put the handles on it.
function renderMaskParts(m) {
  const list = $("#mask-parts");
  const parts = m.parts || [];
  $("#mask-part-op").classList.toggle("hidden", !m.type);
  $("#mask-part-add-label").textContent = m.type ? tr("Add another shape") : tr("What it covers");
  // Open while there is nothing yet, out of the way once there is; after that
  // it is left as it was put.
  const add = $("#mask-part-add"), had = add.dataset.layer === `${editSession.relPath}|${m.type ? "shaped" : "empty"}|${editSession.activeMask}`;
  if (!had) add.open = !m.type;
  add.dataset.layer = `${editSession.relPath}|${m.type ? "shaped" : "empty"}|${editSession.activeMask}`;
  if (!m.type) {
    list.innerHTML = "";
    $$("#mask-part-add [data-add-part]").forEach((b) => { b.disabled = false; });
    return;
  }
  const rows = [
    `<div class="mask-part-row${editSession.activePart < 0 ? " active" : ""}" data-part="-1">` +
    `<span class="mask-icon">${icon(MASK_KINDS[m.type].icon)}</span>` +
    `<span class="mask-part-name">${escapeHtml(shapeLabel(m))}${m.invert ? " (outside)" : ""}</span>` +
    `<span class="mask-hint">${shapeWants(m)}</span>` +
    `<button class="mask-del" data-part-del="-1" title="${parts.length
      ? tr("Remove this shape; the next one takes its place")
      : tr("Remove this shape; the layer stays, with its sliders")}">×</button></div>`,
  ];
  parts.forEach((p, i) => {
    const op = opInfo(p.op);
    rows.push(
      `<div class="mask-part-row${i === editSession.activePart ? " active" : ""}" data-part="${i}">` +
      `<select class="mask-part-op" data-part-op="${i}" title="${escapeHtml(op.hint)}" ` +
      `aria-label="${tr("How this shape meets the ones above it")}">` +
      PART_OPS.map((o) => `<option value="${o.k}"${o.k === p.op ? " selected" : ""}>` +
                          `${o.label}</option>`).join("") +
      `</select>` +
      `<span class="mask-icon">${icon(MASK_KINDS[p.type].icon)}</span>` +
      `<span class="mask-part-name">${escapeHtml(shapeLabel(p))}${p.invert ? " (outside)" : ""}</span>` +
      `<span class="mask-hint">${shapeWants(p)}</span>` +
      `<button class="mask-del" data-part-del="${i}" title="${tr("Remove this shape")}">×</button></div>`);
  });
  list.innerHTML = rows.join("");
  const full = parts.length >= PART_MAX;
  $$("#mask-part-add [data-add-part]").forEach((b) => { b.disabled = full; });
}

// Any change to the selected mask's shape or strength: repaint and re-render.
function maskChanged(immediate) {
  if (editSession.tintLent) lendTint(true);
  renderMaskDetail();
  renderMaskList();
  drawOverlay();
  setEditDirty();
  fetchEditPreview(!!immediate);
}

// ---------- local adjustments: overlay canvas ----------
const OVERLAY_HIT = 11;              // px grab radius for a handle

// The editor zooms continuously, as the viewer does: a pinch as far as the
// fingers move (its ctrl+wheel delta is a log scale at PINCH_ZOOM_RATE), a
// wheel notch about a fifth. Each zoom is a fresh render of the window, so
// while one is under way the picture on screen is stretched to where it
// belongs (see layoutPreviewImage) and the render waits for it to settle.
const EDIT_ZOOM_MAX = 8;            // 800%
const EDIT_ZOOM_SETTLE_MS = 140;
const FULL_VIEW = { x0: 0, y0: 0, rw: 1, rh: 1 };
let zoomSettle = null;

// The frame's scale on screen now: its zoom, or at fit what fitting gave it.
function editScale() {
  if (isZoomed()) return editSession.view.zoom;
  return overlayRect().w / (editSession.frame.w || 1);
}

// Zoom to `z` keeping the point at (sx, sy), in viewport pixels, where it is.
// At or below the fit scale it is fit; past EDIT_ZOOM_MAX it stops there.
function zoomViewAt(z, sx, sy) {
  const r = overlayRect();
  const f = { x: (sx - r.x) / r.w, y: (sy - r.y) / r.h };   // the displayed frame's fraction there
  const fit = isZoomed() ? null : r.w / (editSession.frame.w || 1);
  const fitNow = fit ?? fitScaleAt();
  z = Math.min(EDIT_ZOOM_MAX, z);
  if (z <= fitNow * 1.0001) z = 0;
  if (z === editSession.view.zoom) return;
  editSession.view.zoom = z;
  if (z > 0) {
    const { w: vw, h: vh } = viewportSize();
    const fullW = (editSession.frame.w || 1) * z, fullH = (editSession.frame.h || 1) * z;
    const rw = Math.min(1, vw / fullW), rh = Math.min(1, vh / fullH);
    const padX = rw >= 1 ? (vw - fullW) / 2 : 0, padY = rh >= 1 ? (vh - fullH) / 2 : 0;
    editSession.view.cx = clamp01(f.x + (padX - sx) / fullW, rw) + rw / 2;
    editSession.view.cy = clamp01(f.y + (padY - sy) / fullH, rh) + rh / 2;
  }
  syncZoomUi();
  layoutPreviewImage();
  resizeOverlay();
  clearTimeout(zoomSettle);
  zoomSettle = setTimeout(() => { fetchEditPreview(true); fetchOriginalPreview(); }, EDIT_ZOOM_SETTLE_MS);
}

// The scale fit gives the frame in the viewport, without having to be at fit.
function fitScaleAt() {
  const { w: vw, h: vh } = viewportSize();
  return Math.min(vw / (editSession.frame.w || 1), vh / (editSession.frame.h || 1));
}

function syncZoomUi() {
  const z = editSession.view.zoom;
  $$("#edit-modal .edit-zoom").forEach((b) =>
    b.classList.toggle("active", Math.abs(parseFloat(b.dataset.zoom) - z) < 1e-6));
  $("#edit-zoom-val").textContent = z ? `${Math.round(z * 100)}%` : "";
  $("#edit-zoom-hint").classList.toggle("hidden", !isZoomed());
}

// Which part of the frame each preview shows (object URL -> roi), so whatever
// is on screen can be laid out where that part sits in the current view.
const previewRoi = new Map();
function rememberRoi(url, roi) {
  previewRoi.set(url, roi ? { x0: roi[0], y0: roi[1], rw: roi[2], rh: roi[3] } : FULL_VIEW);
  while (previewRoi.size > 32) previewRoi.delete(previewRoi.keys().next().value);
}
const MASK_TINT = "#ff4d4f";
const MIN_RADIUS = 0.005;
let tintCanvas = null;

const smoothstep = (t) => t * t * (3 - 2 * t);
const fx2px = (r, x) => r.x + x * r.w;
const fy2px = (r, y) => r.y + y * r.h;

// Masks are positioned against the *original* frame, because that is where they
// are graded: crop later and a mask stays on the thing it was drawn on. The
// overlay, though, sits on the cropped preview. maskRect answers "where would
// the whole original frame be, given that the crop occupies `r`", so every
// existing guide that measures against a rect keeps working unchanged.
//
// The server supplies the transform (see geometry_norm_matrix) rather than the
// arithmetic being repeated here. Its off-diagonal terms are the straighten;
// those are handled by rotating the canvas, since a rect cannot express a turn.
function maskRect(r) {
  const x = editSession.maskXform;
  if (!x) return r;
  return { x: r.x + r.w * x[2], y: r.y + r.h * x[5],
           w: r.w * x[0], h: r.h * x[4] };
}

// Degrees the guides must be turned by to sit on straightened content.
function maskTurn() {
  const x = editSession.maskXform;
  if (!x) return 0;
  return Math.atan2(x[3], x[0]) * 180 / Math.PI;
}

// Original-frame fraction -> the same point as a fraction of what is displayed.
function maskFwd(u, v) {
  const x = editSession.maskXform;
  if (!x) return { x: u, y: v };
  return { x: x[0] * u + x[1] * v + x[2], y: x[3] * u + x[4] * v + x[5] };
}

// ...and back, which is what a pointer position has to go through before it can
// be compared against a mask or used to drag one.
function maskInv(u, v) {
  const x = editSession.maskXform;
  if (!x) return { x: u, y: v };
  const det = x[0] * x[4] - x[1] * x[3];
  if (!det) return { x: u, y: v };
  const p = u - x[2], q = v - x[5];
  return { x: (x[4] * p - x[1] * q) / det, y: (x[0] * q - x[3] * p) / det };
}

// The straighten cannot be folded into a rect, so it goes on the canvas. Written
// relative to maskRect, which already carries the scale, this leaves a matrix
// with a unit diagonal: line widths and handle sizes come out unchanged, which a
// plain scaling transform would have wrecked.
function applyMaskXform(ctx, r, mr) {
  const x = editSession.maskXform;
  const p = 1, s = 1;
  const q = mr.h ? (r.w * x[1]) / mr.h : 0;
  const u = mr.w ? (r.h * x[3]) / mr.w : 0;
  const tx = (r.x + r.w * x[2]) - (p * mr.x + q * mr.y);
  const ty = (r.y + r.h * x[5]) - (u * mr.x + s * mr.y);
  ctx.transform(p, u, q, s, tx, ty);
}

const MASK_XFORM_ID = [1, 0, 0, 0, 1, 0];
function maskXformIsIdentity() {
  const x = editSession.maskXform;
  return !x || x.every((v, i) => Math.abs(v - MASK_XFORM_ID[i]) < 1e-9);
}

const isZoomed = () => editSession.view.zoom > 0;
const clamp01 = (v, span) => Math.min(Math.max(v, 0), Math.max(0, 1 - span));

// The viewport the preview is drawn into. It keeps the size the fit view gave
// it, so switching to 1:1 never makes the dialog jump.
function viewportSize() {
  const wrap = $(".edit-canvas-wrap");
  return { w: wrap.clientWidth || 1, h: wrap.clientHeight || 1 };
}

// Which window of the photo the 1:1 view is showing, in normalized coords.
function viewRoi() {
  const { w: vw, h: vh } = viewportSize();
  const z = editSession.view.zoom;
  const nw = editSession.frame.w || 1, nh = editSession.frame.h || 1;
  const rw = Math.min(1, vw / z / nw), rh = Math.min(1, vh / z / nh);
  return {
    x0: clamp01(editSession.view.cx - rw / 2, rw),
    y0: clamp01(editSession.view.cy - rh / 2, rh),
    rw, rh,
  };
}

// Where the *whole* photo would sit in viewport pixels at the current view.
// Mask geometry is normalized, so every overlay coordinate keeps working when
// zoomed; the parts outside the viewport simply fall off the canvas.
function overlayRect() {
  const img = $("#edit-img");
  if (!isZoomed()) {
    // The overlay canvas covers the whole viewport while the photo is centred
    // inside it, so measure the image against the canvas rather than assuming
    // the two share an origin.
    const ir = img.getBoundingClientRect();
    const wr = $(".edit-canvas-wrap").getBoundingClientRect();
    // Shape the letterbox from the photo's own dimensions, never from whatever
    // bitmap the element is holding. Assigning .src blanks naturalWidth until
    // the new frame decodes, and painting swaps in a draft render several times
    // a second: for those frames this measured 0, fell through to the whole
    // wrap below, and every coordinate mapped through it landed hundreds of
    // pixels sideways. That was the brush jumping mid-stroke.
    const nw = editSession.frame.w || img.naturalWidth;
    const nh = editSession.frame.h || img.naturalHeight;
    if (!nw || !nh || !ir.width || !ir.height) {
      return { x: 0, y: 0, w: wr.width || 1, h: wr.height || 1 };
    }
    const s = Math.min(ir.width / nw, ir.height / nh);
    return {
      x: ir.left - wr.left + (ir.width - nw * s) / 2,
      y: ir.top - wr.top + (ir.height - nh * s) / 2,
      w: nw * s, h: nh * s,
    };
  }
  const { w: vw, h: vh } = viewportSize();
  const z = editSession.view.zoom;
  const nw = editSession.frame.w || 1, nh = editSession.frame.h || 1;
  const roi = viewRoi();
  const fullW = nw * z, fullH = nh * z;
  // Centre the frame in the viewport on any axis it no longer fills.
  const padX = roi.rw >= 1 ? (vw - fullW) / 2 : 0;
  const padY = roi.rh >= 1 ? (vh - fullH) / 2 : 0;
  return { x: padX - roi.x0 * fullW, y: padY - roi.y0 * fullH, w: fullW, h: fullH };
}

// Size the picture on screen into place. In fit mode CSS handles it; zoomed,
// it is laid where the part of the frame it shows (editSession.shownRoi) sits
// in the current view. For a render of this view that is the viewport; while
// a zoom or a pan waits for its render, it is the last picture stretched or
// moved to where it now belongs, instead of held still until the pixels come.
function layoutPreviewImage() {
  const img = $("#edit-img");
  if (!isZoomed()) {
    img.classList.remove("zoomed");
    img.style.left = img.style.top = img.style.width = img.style.height = "";
    return;
  }
  // No need to freeze the wrap's height any more: it is a flex child that
  // fills the dialog, so it keeps its size when the image goes absolute.
  const shown = editSession.shownRoi || viewRoi();
  const r = overlayRect();
  img.classList.add("zoomed");
  img.style.left = `${r.x + shown.x0 * r.w}px`;
  img.style.top = `${r.y + shown.y0 * r.h}px`;
  img.style.width = `${shown.rw * r.w}px`;
  img.style.height = `${shown.rh * r.h}px`;
}

// A zoom button or a key: straight to `z`, centred on `focus` when given.
function setZoom(z, focus) {
  clearTimeout(zoomSettle);
  if (focus) { editSession.view.cx = focus.x; editSession.view.cy = focus.y; }
  editSession.view.zoom = z;
  syncZoomUi();
  layoutPreviewImage();
  resizeOverlay();
  fetchEditPreview(true);
  fetchOriginalPreview();
}

function panBy(dxFrac, dyFrac) {
  const roi = viewRoi();
  editSession.view.cx = clamp01(editSession.view.cx - dxFrac - roi.rw / 2, roi.rw) + roi.rw / 2;
  editSession.view.cy = clamp01(editSession.view.cy - dyFrac - roi.rh / 2, roi.rh) + roi.rh / 2;
  layoutPreviewImage();
  scheduleOverlay();
  previewDuringDrag();
}

function resizeOverlay() {
  const cv = $("#edit-overlay"), img = $("#edit-img");
  if (!cv || !img) return;
  // Cover the whole viewport, not just the image: when zoomed the photo can be
  // letterboxed inside it and the guides still need somewhere to draw.
  const { w, h } = viewportSize();
  if (!w || !h) return;
  const dpr = window.devicePixelRatio || 1;
  cv.style.width = `${w}px`;
  cv.style.height = `${h}px`;
  cv.width = Math.round(w * dpr);
  cv.height = Math.round(h * dpr);
  cv.getContext("2d").setTransform(dpr, 0, 0, dpr, 0, 0);
  drawOverlay();
}

// A pointer position as a fraction of the *displayed* frame. What the crop tool
// works in, since a crop box is measured against what you can see.
function evFracView(e) {
  const b = $("#edit-overlay").getBoundingClientRect(), r = overlayRect();
  return { x: (e.clientX - b.left - r.x) / r.w, y: (e.clientY - b.top - r.y) / r.h };
}

// ...and as a fraction of the original frame, which is the space masks live in.
function evFrac(e) {
  const v = evFracView(e);
  return maskInv(v.x, v.y);
}

// Every position a pointermove stands for, oldest first, as frame fractions.
// Usually that is just where the pointer is now; under load the browser packs
// the positions it skipped into the same event, and a brush has to honour them
// or it cuts the corner. `now` is the caller's already-computed evFrac(e), so
// the common one-position case costs nothing extra.
function pointerPath(e, now) {
  const packed = e.getCoalescedEvents ? e.getCoalescedEvents() : [];
  return packed.length > 1 ? packed.map(evFrac) : [now];
}

// Unit-circle coordinates of a radial mask -> canvas pixels. Mirrors the
// server: rotate in normalized space, then scale to the displayed rect.
function radialPoint(m, r, ux, uy) {
  const a = m.angle * Math.PI / 180, ca = Math.cos(a), sa = Math.sin(a);
  const px = ux * m.rx, py = uy * m.ry;
  return [fx2px(r, m.cx + px * ca - py * sa), fy2px(r, m.cy + px * sa + py * ca)];
}

// Normalized offset from the centre, expressed in the mask's own axes.
function radialLocal(m, f) {
  const a = m.angle * Math.PI / 180, ca = Math.cos(a), sa = Math.sin(a);
  const dx = f.x - m.cx, dy = f.y - m.cy;
  return { u: (dx * ca + dy * sa) / m.rx, v: (dy * ca - dx * sa) / m.ry };
}

// Painting fires pointermove far faster than the overlay can be redrawn, and a
// synchronous redraw per event saturated the main thread: events then arrived
// in bursts and the stroke appeared to leap sideways. Coalesce to one redraw
// per animation frame, so the browser never has more work queued than it can do.
let overlayFrame = 0;
function scheduleOverlay() {
  if (overlayFrame) return;
  overlayFrame = requestAnimationFrame(() => {
    overlayFrame = 0;
    drawOverlay();
  });
}

function drawOverlay() {
  const cv = $("#edit-overlay");
  if (!cv || !cv.width) return;
  const ctx = cv.getContext("2d");
  const W = cv.clientWidth, H = cv.clientHeight;
  ctx.clearRect(0, 0, W, H);
  if ($("#edit-modal").classList.contains("hidden") || editSession.comparing) return;
  const r = overlayRect();
  // Cropping shows the frame uncropped, so mask guides drawn against it would
  // sit in the wrong place. One job at a time.
  if (editSession.tool === "crop") { drawCropOverlay(ctx, r, W, H); return; }
  // Layers are drawn on Adjust only; elsewhere the photo is for the tool of
  // the tab showing.
  const onLayers = editSession.tab === "adjust";
  const m = onLayers ? activeMask() : null;

  // "show mask" with no mask selected used to do nothing at all, which read as
  // a broken checkbox. With Global selected it now tints every enabled mask, so
  // you can see the whole local-adjustment layout at a glance. Outlines go on
  // too: a red wash alone is invisible over a red car.
  // Guides are drawn against where the *original* frame would be, because that
  // is the space masks are stored and graded in.
  const mr = maskRect(r);
  const turned = !maskXformIsIdentity();
  if (repairsShown()) {
    if (turned) { ctx.save(); applyMaskXform(ctx, r, mr); }
    drawRepairs(ctx, mr);
    if (turned) ctx.restore();
  }
  if (turned) { ctx.save(); applyMaskXform(ctx, r, mr); }
  drawPortraitFaces(ctx, mr);
  if (turned) ctx.restore();
  if (onLayers && editSession.showMask && !m) {
    for (const other of (editSession.edit.masks || [])) {
      if (!other.enabled) continue;
      drawMaskTint(ctx, other, r, W, H);
      if (turned) { ctx.save(); applyMaskXform(ctx, r, mr); }
      for (const shape of maskShapes(other)) drawMaskOutline(ctx, shape, mr);
      if (turned) ctx.restore();
    }
  }
  if (!m || !m.enabled) return;

  // The checkbox is the only thing that decides this. It used to be overridden
  // while dragging or brushing, which made the control look dead: the red was
  // there whether it was ticked or not. A shape being made ticks it instead (see
  // lendTint), so what you see always matches what the box says.
  const s = activeShape();
  const painting = s.type === "brush" && editSession.tool === "brush";
  if (editSession.showMask) {
    const stroking = !!editSession.drag && editSession.drag.kind === "paint";
    drawMaskTint(ctx, m, r, W, H, painting ? 0.28 : 0.34, stroking);
  }
  if (turned) { ctx.save(); applyMaskXform(ctx, r, mr); }
  // The mask's other shapes stay outlined while one of them is being edited,
  // so the stack can be seen and their handles grabbed.
  for (const other of maskShapes(m)) if (other !== s) drawMaskOutline(ctx, other, mr);
  drawMaskHandles(ctx, s, mr);
  // The wrap hides the system cursor for the brush, so this ring *is* the
  // cursor; it has to stay up mid-stroke, which is exactly when you need it.
  if (painting && editSession.hover) drawBrushCursor(ctx, mr);
  if (turned) ctx.restore();
}

// ---------- crop & straighten ----------
// The crop box lives in normalized coordinates of the *straightened* frame,
// which is exactly what the canvas shows while the tool is armed (the preview is
// asked for with skip_crop, so the box can be dragged over everything the tilt
// left available). No conversion, and nudging the tilt afterwards keeps the box
// where it was rather than sliding it around.

const CROP_ASPECTS = {
  "1:1": 1, "4:5": 4 / 5, "5:4": 5 / 4,
  "2:3": 2 / 3, "3:2": 3 / 2, "16:9": 16 / 9,
};
const CROP_MIN = 0.02;          // matches editing.MIN_CROP on the server
const CROP_HANDLE = 11;         // grab radius in CSS px

function cropRect() {
  return editSession.edit.crop || { x: 0, y: 0, w: 1, h: 1 };
}

// Aspect of the straightened, uncropped frame: the space a crop box lives in.
// Deliberately not the displayed frame: with the tool off that is already
// cropped, and every ratio computed from it would be wrong by the crop.
function frameAspect() {
  const f = editSession.cropFrame;
  return (f && f.w && f.h) ? f.w / f.h : 1;
}

// Which aspect the buttons should offer. "orig" follows the photo, so it stays
// right for a portrait and a landscape alike.
function cropTargetAspect() {
  const a = editSession.cropAspect;
  if (a === "free") return null;
  if (a === "orig") return frameAspect();
  return CROP_ASPECTS[a] || null;
}

// Largest box of `ratio` (w/h in *frame* terms) centred on what is there now.
function cropForAspect(ratio) {
  if (ratio === null) return null;
  const fa = frameAspect();
  // A ratio is about the picture; the box is in fractions of the frame, so it
  // has to be divided through by the frame's own aspect.
  let w = 1, h = fa / ratio;
  if (h > 1) { h = 1; w = ratio / fa; }
  const c = cropRect();
  const cx = c.x + c.w / 2, cy = c.y + c.h / 2;
  return {
    x: Math.min(1 - w, Math.max(0, cx - w / 2)),
    y: Math.min(1 - h, Math.max(0, cy - h / 2)),
    w, h,
  };
}

function setCrop(box, opts) {
  const full = !box || (box.w >= 1 - 1e-4 && box.h >= 1 - 1e-4);
  editSession.edit.crop = full ? null : {
    x: +box.x.toFixed(5), y: +box.y.toFixed(5),
    w: +box.w.toFixed(5), h: +box.h.toFixed(5),
  };
  syncCropControls();
  setEditDirty();
  if (!opts || !opts.silent) fetchEditPreview(true, !!(opts && opts.draft));
}

function syncCropControls() {
  const c = editSession.edit.crop;
  $("#crop-tool").classList.toggle("armed", editSession.tool === "crop");
  $("#crop-reset").disabled = !c && Math.abs(editSession.edit.tilt || 0) < 1e-4;
  $("#crop-tilt").value = editSession.edit.tilt || 0;
  $("#crop-tilt-val").textContent = `${(editSession.edit.tilt || 0).toFixed(1)}°`;
  $$("#crop-aspects button").forEach((b) =>
    b.classList.toggle("active", b.dataset.aspect === editSession.cropAspect));
  // Pixel size of what will come out, so a crop can be judged against what it
  // is for rather than as a fraction.
  const f = editSession.cropFrame;
  const out = $("#crop-size");
  if (f && f.w) {
    const box = cropRect();
    const w = Math.round(f.w * box.w), h = Math.round(f.h * box.h);
    out.textContent = c ? `${w} × ${h} px` : tr`${f.w} × ${f.h} px · full frame`;
  } else {
    out.textContent = "";
  }
}

// Corner and edge grips, in canvas px, keyed by what they move.
function cropHandles(r) {
  const c = cropRect();
  const x0 = fx2px(r, c.x), x1 = fx2px(r, c.x + c.w);
  const y0 = fy2px(r, c.y), y1 = fy2px(r, c.y + c.h);
  const mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
  return {
    nw: [x0, y0], ne: [x1, y0], sw: [x0, y1], se: [x1, y1],
    n: [mx, y0], s: [mx, y1], w: [x0, my], e: [x1, my],
  };
}

const CROP_CURSORS = {
  nw: "nwse-resize", se: "nwse-resize", ne: "nesw-resize", sw: "nesw-resize",
  n: "ns-resize", s: "ns-resize", w: "ew-resize", e: "ew-resize",
  move: "move",
};

function cropHit(r, f) {
  const px = fx2px(r, f.x), py = fy2px(r, f.y);
  const hs = cropHandles(r);
  let best = null, bestD = CROP_HANDLE;
  for (const [k, [hx, hy]] of Object.entries(hs)) {
    const d = Math.hypot(px - hx, py - hy);
    if (d <= bestD) { best = k; bestD = d; }
  }
  if (best) return best;
  const c = cropRect();
  const inside = f.x > c.x && f.x < c.x + c.w && f.y > c.y && f.y < c.y + c.h;
  return inside ? "move" : null;
}

function drawCropOverlay(ctx, r, W, H) {
  const c = cropRect();
  const x0 = fx2px(r, c.x), y0 = fy2px(r, c.y);
  const x1 = fx2px(r, c.x + c.w), y1 = fy2px(r, c.y + c.h);
  ctx.save();
  // Everything outside goes dark, so the eye reads the crop and not the frame.
  ctx.fillStyle = "rgba(0,0,0,0.55)";
  ctx.beginPath();
  ctx.rect(0, 0, W, H);
  ctx.rect(x0, y0, x1 - x0, y1 - y0);
  ctx.fill("evenodd");

  // Thirds, the reason anyone reaches for a crop tool.
  ctx.strokeStyle = "rgba(255,255,255,0.32)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let i = 1; i < 3; i++) {
    const gx = x0 + (x1 - x0) * i / 3, gy = y0 + (y1 - y0) * i / 3;
    ctx.moveTo(gx, y0); ctx.lineTo(gx, y1);
    ctx.moveTo(x0, gy); ctx.lineTo(x1, gy);
  }
  ctx.stroke();

  ctx.strokeStyle = "rgba(255,255,255,0.95)";
  ctx.lineWidth = 1.5;
  ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);

  // Corner brackets read as grabbable in a way a plain square does not.
  const L = Math.min(26, (x1 - x0) / 3, (y1 - y0) / 3);
  ctx.lineWidth = 3.5;
  ctx.beginPath();
  for (const [cx, cy, sx, sy] of [[x0, y0, 1, 1], [x1, y0, -1, 1],
                                  [x0, y1, 1, -1], [x1, y1, -1, -1]]) {
    ctx.moveTo(cx, cy + sy * L); ctx.lineTo(cx, cy); ctx.lineTo(cx + sx * L, cy);
  }
  ctx.stroke();
  // Edge grips.
  ctx.fillStyle = "rgba(255,255,255,0.95)";
  for (const k of ["n", "s", "w", "e"]) {
    const [hx, hy] = cropHandles(r)[k];
    ctx.beginPath();
    ctx.arc(hx, hy, 3.5, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

// Resize from a handle, honouring the locked aspect and never inverting.
function cropResize(kind, orig, f, ratio) {
  let { x, y, w, h } = orig;
  const right = orig.x + orig.w, bottom = orig.y + orig.h;
  if (kind.includes("w")) { x = Math.min(f.x, right - CROP_MIN); w = right - x; }
  if (kind.includes("e")) { w = Math.max(CROP_MIN, Math.min(1, f.x) - x); }
  if (kind.includes("n")) { y = Math.min(f.y, bottom - CROP_MIN); h = bottom - y; }
  if (kind.includes("s")) { h = Math.max(CROP_MIN, Math.min(1, f.y) - y); }
  if (ratio !== null) {
    const fa = frameAspect();
    // Drive the free axis from the one being dragged, so a locked crop follows
    // the pointer on the edge under it instead of fighting it.
    if (kind === "n" || kind === "s") { w = Math.min(1, h * ratio / fa); }
    else if (kind === "w" || kind === "e") { h = Math.min(1, w * fa / ratio); }
    else { h = Math.min(1, w * fa / ratio); }
    if (kind.includes("w")) x = right - w;
    if (kind.includes("n")) y = bottom - h;
  }
  x = Math.min(1 - w, Math.max(0, x));
  y = Math.min(1 - h, Math.max(0, y));
  return { x, y, w: Math.min(w, 1 - x), h: Math.min(h, 1 - y) };
}

function drawBrushCursor(ctx, r) {
  const x = fx2px(r, editSession.hover.x), y = fy2px(r, editSession.hover.y);
  const rad = editSession.brush.size / 1000 * r.w;
  ctx.save();
  // Two rings, dark under light, so the cursor reads on a white car and a
  // black tyre alike.
  ctx.lineWidth = 3;
  ctx.strokeStyle = "rgba(0,0,0,0.55)";
  ctx.beginPath();
  ctx.arc(x, y, rad, 0, Math.PI * 2);
  ctx.stroke();
  ctx.lineWidth = 1.4;
  ctx.strokeStyle = "#ffffff";
  ctx.setLineDash(editSession.brush.erase ? [5, 4] : []);
  ctx.beginPath();
  ctx.arc(x, y, rad, 0, Math.PI * 2);
  ctx.stroke();
  ctx.setLineDash([]);
  // A centre dot keeps the aim obvious when the brush is large.
  ctx.fillStyle = "rgba(255,255,255,0.9)";
  ctx.beginPath();
  ctx.arc(x, y, 1.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

// Translucent red wash over the affected area, with the same falloff the server
// applies, approximated with canvas gradients.
// A hard edge around the affected area, so the mask is readable whatever the
// photo underneath is doing. For a brush this traces the painted strokes.
function drawMaskOutline(ctx, m, r) {
  // Neither what a model finds nor a tonal selection has an outline to trace.
  if (["auto", "range", "object", "depth"].includes(m.type)) return;
  ctx.save();
  ctx.lineWidth = 1.2;
  ctx.setLineDash([6, 4]);
  ctx.strokeStyle = "rgba(255,255,255,0.85)";
  ctx.shadowColor = "rgba(0,0,0,0.8)";
  ctx.shadowBlur = 2;
  if (m.type === "radial") {
    ctx.save();
    ctx.translate(fx2px(r, m.cx), fy2px(r, m.cy));
    ctx.scale(r.w, r.h);
    ctx.rotate(m.angle * Math.PI / 180);
    ctx.scale(m.rx, m.ry);
    ctx.beginPath();
    ctx.arc(0, 0, 1, 0, Math.PI * 2);
    ctx.restore();
    ctx.stroke();
  } else if (m.type === "linear") {
    const p1 = [fx2px(r, m.x1), fy2px(r, m.y1)], p2 = [fx2px(r, m.x2), fy2px(r, m.y2)];
    const dx = p2[0] - p1[0], dy = p2[1] - p1[1];
    const len = Math.hypot(dx, dy) || 1;
    const nx = -dy / len, ny = dx / len, span = r.w + r.h;
    for (const p of [p1, p2]) {
      ctx.beginPath();
      ctx.moveTo(p[0] - nx * span, p[1] - ny * span);
      ctx.lineTo(p[0] + nx * span, p[1] + ny * span);
      ctx.stroke();
    }
  }
  // No brush case on purpose. A brush has no boundary to trace cheaply, and
  // re-drawing its strokes here meant the painted area was rendered twice:
  // once as the red tint and once in white on top of it. Worse, that second
  // pass replayed only the paint strokes, so erasing removed the red but left
  // a white ghost behind. The tint already shows the painted area, honouring
  // erase, feather and amount, so it is the single source of truth.
  ctx.setLineDash([]);
  ctx.restore();
}

// Canvas compositing does each op exactly, bar "add": source-over gives
// a + b - ab where the server takes the larger, the same at 0 and at 1 and
// close on a feather. A brush's own strokes are drawn the same way.
const PART_COMPOSITE = { add: "source-over", subtract: "destination-out", intersect: "destination-in" };
let tintLayer = null;

function drawMaskTint(ctx, m, r, W, H, alpha = 0.34, cheap = false) {
  if (!m.type) return;              // an empty layer selects nothing
  if (!tintCanvas) tintCanvas = document.createElement("canvas");
  // Built in CSS pixels, not device pixels. On a Retina display that is four
  // times less area to rasterize and, the part that actually hurt, four
  // times less for the feather's blur filter to chew through. It is a soft
  // wash sitting under the photo; nobody can tell it is half resolution.
  tintCanvas.width = Math.max(1, Math.round(W));
  tintCanvas.height = Math.max(1, Math.round(H));
  const o = tintCanvas.getContext("2d");
  o.setTransform(1, 0, 0, 1, 0, 0);
  o.clearRect(0, 0, W, H);
  paintShapeLayer(o, m, r, cheap);
  // Each part on a layer of its own, since its invert and feather are its own,
  // then onto the stack by its op, as the server combines them.
  const parts = m.parts || [];
  if (parts.length) {
    if (!tintLayer) tintLayer = document.createElement("canvas");
    tintLayer.width = tintCanvas.width;
    tintLayer.height = tintCanvas.height;
    const l = tintLayer.getContext("2d");
    for (const p of parts) {
      l.setTransform(1, 0, 0, 1, 0, 0);
      l.clearRect(0, 0, W, H);
      paintShapeLayer(l, p, r, cheap);
      o.globalCompositeOperation = PART_COMPOSITE[p.op] || "source-over";
      o.drawImage(tintLayer, 0, 0);
    }
    o.globalCompositeOperation = "source-over";
  }
  // A range refinement narrows the whole stack, which is what the server
  // grades. destination-in multiplies the alphas, so this is the same product,
  // not an approximation of it.
  if (m.type !== "range" && (m.range_luma || m.range_color)) {
    const img = rangeTintImage(m);
    if (img) {
      const mr = maskRect(r);
      o.save();
      if (!maskXformIsIdentity()) applyMaskXform(o, r, mr);
      o.globalCompositeOperation = "destination-in";
      o.drawImage(img, mr.x, mr.y, mr.w, mr.h);
      o.restore();
    }
  }
  o.globalCompositeOperation = "source-in";
  o.fillStyle = MASK_TINT;
  o.fillRect(0, 0, W, H);
  ctx.save();
  // On the photo alone: a crop cuts the frame that the mask was made in.
  ctx.beginPath();
  ctx.rect(r.x, r.y, r.w, r.h);
  ctx.clip();
  // Light enough to judge the photo through it; lighter still while painting,
  // where you need to see what you are covering.
  ctx.globalAlpha = alpha * (m.amount / 100);
  ctx.drawImage(tintCanvas, 0, 0, W, H);
  ctx.restore();
}

// One shape's alpha, a mask's own or a part's, inverted if it asks to be, on a
// clear canvas.
function paintShapeLayer(o, s, r, cheap) {
  o.save();
  if (s.invert) {
    o.fillStyle = "#fff";
    // The display rect, not the original frame's: inverted means everything the
    // shape does not cover, and all of that is what you can see.
    o.fillRect(r.x, r.y, r.w, r.h);
    o.globalCompositeOperation = "destination-out";
  }
  const mr = maskRect(r);
  if (!maskXformIsIdentity()) applyMaskXform(o, r, mr);
  paintMaskShape(o, s, mr, !!s.invert, cheap);
  o.restore();
}

function paintMaskShape(o, m, r, inverted, cheap = false) {
  // `cheap` drops the feather while a stroke is in progress: blurring every
  // stroke on every frame was the bulk of the redraw, and the soft edge is
  // only an indicator; the rendered photo shows the real falloff, and the
  // feathered tint comes back the moment the pointer lifts.
  const f = cheap ? 0 : Math.max(m.feather / 100, 0.001);
  if (m.type === "radial") {
    o.save();
    o.translate(fx2px(r, m.cx), fy2px(r, m.cy));
    o.scale(r.w, r.h);
    o.rotate(m.angle * Math.PI / 180);
    o.scale(m.rx, m.ry);
    const g = o.createRadialGradient(0, 0, Math.max(0, 1 - f), 0, 0, 1);
    for (let i = 0; i <= 4; i++) {
      const u = i / 4;
      g.addColorStop(u, `rgba(255,255,255,${smoothstep(1 - u).toFixed(3)})`);
    }
    o.fillStyle = g;
    o.beginPath();
    o.arc(0, 0, 1, 0, Math.PI * 2);
    o.fill();
    o.restore();
  } else if (m.type === "linear") {
    const g = o.createLinearGradient(fx2px(r, m.x1), fy2px(r, m.y1),
                                     fx2px(r, m.x2), fy2px(r, m.y2));
    for (let i = 0; i <= 8; i++) {
      const t = i / 8;
      const a = 1 - smoothstep(Math.min(1, Math.max(0, (t - 0.5) / f + 0.5)));
      g.addColorStop(t, `rgba(255,255,255,${a.toFixed(3)})`);
    }
    o.fillStyle = g;
    o.fillRect(r.x, r.y, r.w, r.h);
  } else if (m.type === "range") {
    const img = rangeTintImage(m);
    if (img) {
      o.save();
      if (inverted) o.globalCompositeOperation = "destination-out";
      o.drawImage(img, r.x, r.y, r.w, r.h);
      o.restore();
    }
  } else if (m.type === "auto" || m.type === "object" || m.type === "depth") {
    // The alpha arrives as an image because a segmentation cannot be redrawn
    // from a handful of numbers. Until it lands there is nothing to paint, and
    // then drawOverlay is called again.
    const img = shapeWants(m) ? null : foundTintImage(m);
    if (img) {
      o.save();
      if (inverted) o.globalCompositeOperation = "destination-out";
      o.filter = m.feather > 0 && m.type !== "depth" ? `blur(${Math.max(0.5, f * Math.max(r.w, r.h) * 0.02).toFixed(2)}px)` : "none";
      o.drawImage(img, r.x, r.y, r.w, r.h);
      o.filter = "none";
      o.restore();
    }
  } else {
    o.save();
    o.lineCap = "round";
    o.lineJoin = "round";
    o.strokeStyle = "#fff";
    o.fillStyle = "#fff";
    for (const s of m.strokes) {
      const rpx = Math.max(1, s.radius * r.w);
      // Inverted masks start from a filled canvas, so paint/erase swap roles.
      o.globalCompositeOperation =
        (!!s.erase !== !!inverted) ? "destination-out" : "source-over";
      o.filter = f > 0 ? `blur(${Math.max(0.5, f * rpx * 0.8).toFixed(2)}px)` : "none";
      o.beginPath();
      if (s.points.length === 1) {
        // One click = one disc of the brush radius (see drawMaskOutline).
        o.arc(fx2px(r, s.points[0][0]), fy2px(r, s.points[0][1]), rpx, 0, Math.PI * 2);
        o.fill();
      } else {
        o.lineWidth = 2 * rpx;
        s.points.forEach((p, i) => {
          const x = fx2px(r, p[0]), y = fy2px(r, p[1]);
          if (i) o.lineTo(x, y); else o.moveTo(x, y);
        });
        o.stroke();
      }
    }
    o.filter = "none";
    o.restore();
  }
}

function strokeHandle(ctx, p, kind) {
  ctx.beginPath();
  ctx.arc(p[0], p[1], kind === "small" ? 3.5 : 5, 0, Math.PI * 2);
  ctx.fillStyle = "#fff";
  ctx.fill();
  ctx.lineWidth = 1.5;
  ctx.strokeStyle = "rgba(0,0,0,0.6)";
  ctx.stroke();
}

function drawMaskHandles(ctx, m, r) {
  if (m.type === "object") { drawObjectMarks(ctx, m, r); return; }
  if (m.type !== "radial" && m.type !== "linear") return;
  ctx.save();
  ctx.shadowColor = "rgba(0,0,0,0.75)";
  ctx.shadowBlur = 3;
  ctx.strokeStyle = "rgba(255,255,255,0.95)";
  ctx.lineWidth = 1.5;
  if (m.type === "radial") {
    const ellipse = (scale, dash) => {
      ctx.save();
      ctx.translate(fx2px(r, m.cx), fy2px(r, m.cy));
      ctx.scale(r.w, r.h);
      ctx.rotate(m.angle * Math.PI / 180);
      ctx.scale(m.rx, m.ry);
      ctx.beginPath();
      ctx.arc(0, 0, scale, 0, Math.PI * 2);
      ctx.restore();          // path is already in device space; keep 1.5px stroke
      ctx.setLineDash(dash);
      ctx.stroke();
      ctx.setLineDash([]);
    };
    ellipse(1, []);
    const inner = 1 - Math.max(m.feather / 100, 0);
    if (inner > 0.02) ellipse(inner, [4, 4]);
    const rot = radialPoint(m, r, 0, -1.3);
    const top = radialPoint(m, r, 0, -1);
    ctx.beginPath();
    ctx.moveTo(top[0], top[1]);
    ctx.lineTo(rot[0], rot[1]);
    ctx.stroke();
    ctx.shadowBlur = 0;
    for (const [ux, uy] of [[1, 0], [-1, 0], [0, 1], [0, -1]])
      strokeHandle(ctx, radialPoint(m, r, ux, uy), "small");
    strokeHandle(ctx, rot);
    strokeHandle(ctx, radialPoint(m, r, 0, 0));
  } else {
    const p1 = [fx2px(r, m.x1), fy2px(r, m.y1)], p2 = [fx2px(r, m.x2), fy2px(r, m.y2)];
    const dx = p2[0] - p1[0], dy = p2[1] - p1[1];
    const len = Math.hypot(dx, dy) || 1;
    const nx = -dy / len, ny = dx / len, span = r.w + r.h;
    const edge = (p, dash) => {
      ctx.setLineDash(dash);
      ctx.beginPath();
      ctx.moveTo(p[0] - nx * span, p[1] - ny * span);
      ctx.lineTo(p[0] + nx * span, p[1] + ny * span);
      ctx.stroke();
      ctx.setLineDash([]);
    };
    edge(p1, []);
    edge(p2, [4, 4]);
    ctx.beginPath();
    ctx.moveTo(p1[0], p1[1]);
    ctx.lineTo(p2[0], p2[1]);
    ctx.stroke();
    ctx.shadowBlur = 0;
    strokeHandle(ctx, p1);
    strokeHandle(ctx, p2);
  }
  ctx.restore();
}

// ---------- local adjustments: pointer interaction ----------
function overlayHit(m, r, f) {
  const px = fx2px(r, f.x), py = fy2px(r, f.y);
  const near = (p) => Math.hypot(px - p[0], py - p[1]) <= OVERLAY_HIT;
  if (m.type === "radial") {
    if (near(radialPoint(m, r, 0, -1.3))) return "rotate";
    if (near(radialPoint(m, r, 1, 0)) || near(radialPoint(m, r, -1, 0))) return "rx";
    if (near(radialPoint(m, r, 0, 1)) || near(radialPoint(m, r, 0, -1))) return "ry";
    const { u, v } = radialLocal(m, f);
    if (Math.hypot(u, v) <= 1) return "move";
  } else if (m.type === "linear") {
    const p1 = [fx2px(r, m.x1), fy2px(r, m.y1)], p2 = [fx2px(r, m.x2), fy2px(r, m.y2)];
    if (near(p1)) return "p1";
    if (near(p2)) return "p2";
    // Anywhere on the axis between the handles drags the whole gradient.
    const dx = p2[0] - p1[0], dy = p2[1] - p1[1], l2 = dx * dx + dy * dy;
    const t = l2 ? Math.min(1, Math.max(0, ((px - p1[0]) * dx + (py - p1[1]) * dy) / l2)) : 0;
    if (Math.hypot(px - (p1[0] + t * dx), py - (p1[1] + t * dy)) <= OVERLAY_HIT) return "line";
  }
  return null;
}

const CURSORS = { move: "move", line: "move", rotate: "grab", rx: "ew-resize",
                  ry: "ns-resize", p1: "grab", p2: "grab" };

// Which of the selected mask's shapes is under the pointer, and which grip of
// it: the selected shape first, then the others from the top of the stack
// down, so grabbing another shape's handle switches to it. -1 is the mask's
// own shape, as in editSession.activePart.
function shapeHit(m, r, f) {
  const order = [editSession.activePart];
  for (let i = (m.parts || []).length - 1; i >= -1; i--) if (i !== editSession.activePart) order.push(i);
  for (const i of order) {
    const s = i < 0 ? m : m.parts[i];
    const hit = s.type !== "brush" ? overlayHit(s, r, f) : null;
    if (hit) return { part: i, hit };
  }
  return null;
}

function overlayDown(e) {
  if (!editSession.relPath) return;
  const panButton = e.button === 1 || editSession.spaceHeld;   // middle / space-drag
  if (e.button !== 0 && !panButton) return;
  const m = editingLayer();
  const r0 = overlayRect(), f0 = evFrac(e);
  if (editSession.tool === "wb" && !panButton) {
    // One click, no drag: sample and disarm. The coordinates are already
    // fractions of the original frame, which is what the server samples.
    pickNeutral(f0);
    e.preventDefault();
    return;
  }
  if (editSession.tool === "point" && !panButton) {
    // Beside the photo there is no colour to pick; the server would clamp the
    // point to the frame's edge and pick that. The tool stays armed.
    if (f0.x >= 0 && f0.x <= 1 && f0.y >= 0 && f0.y <= 1) pickPoint(f0);
    e.preventDefault();
    return;
  }
  if (isRepairTool(editSession.tool) && !panButton) {
    repairDown(e, f0);
    return;
  }
  if (!editSession.tool && !panButton) {
    const face = portraitFaceAt(f0);
    if (face >= 0) {
      selectPortraitFace(face);
      e.preventDefault();
      return;
    }
  }
  if (editSession.tool === "crop" && !panButton) {
    // A crop box is measured against what is on screen, not against the original
    // frame the masks use, so this branch has its own coordinates.
    const fv = evFracView(e);
    // Outside the box starts a fresh one, which is what dragging on a photo
    // means everywhere else. Inside, the grips and the box itself take over,
    // except before there is a crop at all, when the box *is* the whole frame
    // and "move" would be a no-op drag over the entire photo. Then a drag
    // anywhere draws a new box; the corner grips still resize the frame edges.
    let hit = cropHit(r0, fv);
    if (hit === "move" && !editSession.edit.crop) hit = null;
    editSession.drag = hit
      ? { kind: "crop-" + hit, start: fv, orig: { ...cropRect() } }
      : { kind: "crop-new", start: fv };
    if (!hit) setCrop({ x: fv.x, y: fv.y, w: CROP_MIN, h: CROP_MIN }, { silent: true });
    $("#edit-overlay").setPointerCapture(e.pointerId);
    e.preventDefault();
    drawOverlay();
    return;
  }
  // Zoomed with nothing to grab? Then the drag pans the view. Space or the
  // middle button force a pan even when a mask is sitting under the cursor.
  const wantsMask = !panButton && m && m.enabled && !!m.type &&
    (editSession.tool === activeShape().type || shapeHit(m, r0, f0));
  if (isZoomed() && !wantsMask) {
    editSession.drag = { kind: "pan", last: f0 };
    $("#edit-overlay").setPointerCapture(e.pointerId);
    $("#edit-overlay").style.cursor = "grabbing";
    e.preventDefault();
    return;
  }
  if (!m || !m.enabled || !m.type) return;
  const r = r0, f = f0;
  let s = activeShape();
  const armed = editSession.tool === s.type ? s.type : null;
  let drag = null;
  // An armed tool owns the drag: a brand-new shape sits in the middle of the
  // frame, so its own handles must not steal the drag that places it.
  if (armed === "radial") {
    Object.assign(s, { cx: f.x, cy: f.y, rx: MIN_RADIUS, ry: MIN_RADIUS, angle: 0 });
    drag = { kind: "place-radial", start: f };
  } else if (armed === "linear") {
    Object.assign(s, { x1: f.x, y1: f.y, x2: f.x, y2: f.y });
    drag = { kind: "place-linear", start: f };
  } else if (armed === "brush") {
    const stroke = {
      radius: editSession.brush.size / 1000,
      erase: editSession.brush.erase !== e.altKey,   // Alt inverts the mode
      points: [[f.x, f.y]],
    };
    s.strokes.push(stroke);
    drag = { kind: "paint", stroke };
  } else if (armed === "object" || armed === "depth") {
    // Beside the photo there is nothing to point at.
    if (f.x < 0 || f.x > 1 || f.y < 0 || f.y > 1) return;
    if (armed === "depth") { pickDistance(f); e.preventDefault(); return; }
    drag = { kind: "object", start: f, take: editSession.objectTake !== e.altKey, mark: clickMarkAt(s, r, f), box: null };
  } else {
    const at = shapeHit(m, r, f);
    if (at) {
      if (at.part !== editSession.activePart) {
        selectPart(at.part);
        s = activeShape();
      }
      drag = { kind: at.hit, start: f, orig: cloneShape(s) };
    }
  }
  if (!drag) return;
  editSession.drag = drag;
  if (editSession.tintLent) lendTint(true);
  $("#edit-overlay").setPointerCapture(e.pointerId);
  e.preventDefault();
  drawOverlay();
}

function overlayMove(e) {
  if (!editSession.relPath) return;
  const r = overlayRect(), f = evFrac(e);
  editSession.hover = f;
  const d = editSession.drag, m = editingLayer();
  if (editSession.tool === "crop") {
    const cv = $("#edit-overlay");
    const f = evFracView(e);          // view space, as in overlayDown
    if (!d) {
      const hit = cropHit(r, f);
      cv.style.cursor = hit ? CROP_CURSORS[hit] : "crosshair";
      return;
    }
    const ratio = cropTargetAspect();
    if (d.kind === "crop-move") {
      const c = d.orig;
      setCrop({
        x: Math.min(1 - c.w, Math.max(0, c.x + (f.x - d.start.x))),
        y: Math.min(1 - c.h, Math.max(0, c.y + (f.y - d.start.y))),
        w: c.w, h: c.h,
      }, { silent: true, draft: true });
    } else if (d.kind === "crop-new") {
      const x = Math.min(d.start.x, f.x), y = Math.min(d.start.y, f.y);
      let w = Math.max(CROP_MIN, Math.abs(f.x - d.start.x));
      let h = Math.max(CROP_MIN, Math.abs(f.y - d.start.y));
      if (ratio !== null) h = Math.min(1 - y, w * frameAspect() / ratio);
      setCrop({ x, y, w: Math.min(w, 1 - x), h: Math.min(h, 1 - y) },
              { silent: true, draft: true });
    } else {
      setCrop(cropResize(d.kind.slice(5), d.orig, f, ratio),
              { silent: true, draft: true });
    }
    scheduleOverlay();
    return;
  }
  if (!d) {
    const cv = $("#edit-overlay");
    if ((m && activeShape().type === "brush" && editSession.tool === "brush")
        || isRepairBrush(editSession.tool)) {
      cv.style.cursor = "none";
      scheduleOverlay();           // the brush ring follows the pointer
    } else if (editSession.tool) {
      cv.style.cursor = editSession.tool === "object" && m && clickMarkAt(activeShape(), r, f) >= 0 ? "pointer" : "crosshair";
    } else {
      const at = m && m.enabled ? shapeHit(m, r, f) : null;
      cv.style.cursor = at ? CURSORS[at.hit] : (isZoomed() ? "grab" : "default");
    }
    if (m && activeShape().type === "depth") showDistanceUnder(f);
    return;
  }
  if (d.kind === "object") {
    const far = Math.hypot(fx2px(r, f.x) - fx2px(r, d.start.x), fy2px(r, f.y) - fy2px(r, d.start.y)) >= OBJECT_DRAG;
    const inside = (v) => Math.min(1, Math.max(0, v));
    if (far || d.box) {
      d.box = [Math.min(d.start.x, inside(f.x)), Math.min(d.start.y, inside(f.y)),
               Math.max(d.start.x, inside(f.x)), Math.max(d.start.y, inside(f.y))];
    }
    scheduleOverlay();
    return;     // nothing is asked until the pointer is let go
  }
  if (d.kind === "pan") {
    panBy(f.x - d.last.x, f.y - d.last.y);
    return;   // `last` stays put: the delta is measured against the grab point
  }
  if (d.kind === "repair-paint" || d.kind === "repair-fill" || d.kind === "eye") {
    repairMove(e, f, d);
    return;
  }
  if (!m) return;
  const s = activeShape();          // the shape being dragged, not the mask
  const aspect = r.h ? r.w / r.h : 1;
  if (d.kind === "move") {
    s.cx = d.orig.cx + (f.x - d.start.x);
    s.cy = d.orig.cy + (f.y - d.start.y);
  } else if (d.kind === "rx" || d.kind === "ry") {
    const { u, v } = radialLocal(d.orig, f);
    if (d.kind === "rx") s.rx = Math.max(MIN_RADIUS, Math.abs(u) * d.orig.rx);
    else s.ry = Math.max(MIN_RADIUS, Math.abs(v) * d.orig.ry);
    if (e.shiftKey) {  // keep the on-screen shape circular
      if (d.kind === "rx") s.ry = s.rx * aspect; else s.rx = s.ry / aspect;
    }
  } else if (d.kind === "rotate") {
    let deg = Math.atan2(f.y - s.cy, f.x - s.cx) * 180 / Math.PI + 90;
    if (e.shiftKey) deg = Math.round(deg / 15) * 15;
    s.angle = ((deg + 180) % 360 + 360) % 360 - 180;
  } else if (d.kind === "p1" || d.kind === "p2") {
    const other = d.kind === "p1" ? [s.x2, s.y2] : [s.x1, s.y1];
    let [x, y] = [f.x, f.y];
    if (e.shiftKey) {
      if (Math.abs(x - other[0]) > Math.abs(y - other[1])) y = other[1]; else x = other[0];
    }
    if (d.kind === "p1") { s.x1 = x; s.y1 = y; } else { s.x2 = x; s.y2 = y; }
  } else if (d.kind === "line") {
    const dx = f.x - d.start.x, dy = f.y - d.start.y;
    s.x1 = d.orig.x1 + dx; s.y1 = d.orig.y1 + dy;
    s.x2 = d.orig.x2 + dx; s.y2 = d.orig.y2 + dy;
  } else if (d.kind === "place-radial") {
    s.rx = Math.max(MIN_RADIUS, Math.abs(f.x - d.start.x));
    s.ry = e.shiftKey ? s.rx * aspect : Math.max(MIN_RADIUS, Math.abs(f.y - d.start.y));
  } else if (d.kind === "place-linear") {
    let [x, y] = [f.x, f.y];
    if (e.shiftKey) {
      if (Math.abs(x - s.x1) > Math.abs(y - s.y1)) y = s.y1; else x = s.x1;
    }
    s.x2 = x; s.y2 = y;
  } else if (d.kind === "paint") {
    // A pointermove can stand for several positions: when a frame runs long the
    // browser reports only the newest and folds the rest into it. Painting just
    // that one skips everything the pointer crossed in between, which is why a
    // fast stroke over a slow render used to jump sideways instead of following
    // the hand. getCoalescedEvents() hands back the positions that were folded
    // in, in order, so the stroke is drawn through all of them.
    const pts = d.stroke.points;
    // Decimate: one point per ~a third of the brush radius keeps strokes small.
    const step = Math.max(0.002, d.stroke.radius * 0.33);
    for (const q of pointerPath(e, f)) {
      const last = pts[pts.length - 1];
      if (Math.hypot(q.x - last[0], q.y - last[1]) >= step) pts.push([q.x, q.y]);
    }
  }
  scheduleOverlay();
  setEditDirty();
  previewDuringDrag();
}

// Keeping up with a drag: fire cheap draft renders as it moves, then one
// full-resolution render once it stops. Without the drafts the debounce meant
// nothing repainted at all until the pointer settled.
let lastDraftAt = 0;
let settleTimer = null;
function previewDuringDrag() {
  const now = Date.now();
  if (now - lastDraftAt > 110) {
    lastDraftAt = now;
    fetchEditPreview(true, true);
  }
  if (settleTimer) clearTimeout(settleTimer);
  settleTimer = setTimeout(() => { settleTimer = null; fetchEditPreview(true, false); }, 240);
}

// The drag is over: the full render now, not when the pause timer fires.
function settleDrag() {
  if (settleTimer) { clearTimeout(settleTimer); settleTimer = null; }
  fetchEditPreview(true, false);
}

function overlayUp(e) {
  const d = editSession.drag;
  if (!d) return;
  editSession.drag = null;
  if (d.kind.startsWith("crop-")) {
    if (e && e.pointerId != null) {
      try { $("#edit-overlay").releasePointerCapture(e.pointerId); } catch { /* gone */ }
    }
    // A tap with no drag is a miss, not a request for a 2%-of-the-frame crop.
    if (d.kind === "crop-new" && cropRect().w <= CROP_MIN * 1.5
        && cropRect().h <= CROP_MIN * 1.5) {
      setCrop(null);
    } else {
      syncCropControls();
      fetchEditPreview(true);
    }
    drawOverlay();
    return;
  }
  if (d.kind === "pan") {
    $("#edit-overlay").style.cursor = "grab";
    if (e && e.pointerId != null) {
      try { $("#edit-overlay").releasePointerCapture(e.pointerId); } catch { /* gone */ }
    }
    fetchEditPreview(true);
    fetchOriginalPreview();
    return;
  }
  if (d.kind === "repair-paint" || d.kind === "repair-fill" || d.kind === "eye") {
    if (e && e.pointerId != null) {
      try { $("#edit-overlay").releasePointerCapture(e.pointerId); } catch { /* gone */ }
    }
    repairUp(d);
    return;
  }
  const s = activeShape();
  if (!s) return;
  if (d.kind === "object") {
    if (e && e.pointerId != null) {
      try { $("#edit-overlay").releasePointerCapture(e.pointerId); } catch { /* gone */ }
    }
    objectClicked(d);
    return;
  }
  const r = overlayRect(), aspect = r.h ? r.w / r.h : 1;
  // A click without a drag still deserves a usable shape.
  if (d.kind === "place-radial" && s.rx <= 0.02 && s.ry <= 0.02) {
    s.rx = 0.22; s.ry = 0.22 * aspect;
  }
  if (d.kind === "place-linear" && Math.hypot(s.x2 - s.x1, s.y2 - s.y1) < 0.02) {
    s.x2 = s.x1; s.y2 = s.y1 + 0.35;
  }
  if (d.kind === "place-radial" || d.kind === "place-linear") setEditTool(null);
  if (e && e.pointerId != null) {
    try { $("#edit-overlay").releasePointerCapture(e.pointerId); } catch { /* already gone */ }
  }
  maskChanged(true);
}

function undoLastStroke() {
  const s = activeShape();
  if (!s || s.type !== "brush" || !s.strokes.length) return;
  s.strokes.pop();
  maskChanged(true);
}

function bindMaskUi() {
  $("#mask-new").addEventListener("click", addLayer);

  $("#mask-list").addEventListener("click", (e) => {
    const del = e.target.closest("[data-mask-del]");
    if (del) { deleteMask(Number(del.dataset.maskDel)); return; }
    const eye = e.target.closest("[data-mask-toggle]");
    if (eye) {
      const m = editSession.edit.masks[Number(eye.dataset.maskToggle)];
      m.enabled = !m.enabled;
      maskChanged(true);
      return;
    }
    const row = e.target.closest("[data-mask]");
    if (!row) return;
    selectMask(Number(row.dataset.mask));
    // A double click goes on to the layer's name. Counted here, as choosing a
    // layer rebuilds the list and a browser then sends no dblclick.
    if (e.detail === 2 && activeMask()) $("#mask-name").select();
  });

  $("#mask-invert").addEventListener("click", () => {
    const s = activeShape();
    if (!s) return;
    s.invert = !s.invert;
    maskChanged(true);
  });
  // The mask's shapes: pick one, change how it stacks, or take it out.
  $("#mask-parts").addEventListener("click", (e) => {
    if (e.target.closest("select")) return;
    const del = e.target.closest("[data-part-del]");
    if (del) { deleteShape(Number(del.dataset.partDel)); return; }
    const row = e.target.closest("[data-part]");
    if (row) selectPart(Number(row.dataset.part));
  });
  $("#mask-parts").addEventListener("change", (e) => {
    const sel = e.target.closest("[data-part-op]");
    const m = activeMask();
    if (!sel || !m) return;
    const i = Number(sel.dataset.partOp);
    m.parts[i].op = sel.value;
    editSession.activePart = i;
    armForShape();
    maskChanged(true);
  });
  $$("#mask-part-add [data-add-part]").forEach((b) =>
    b.addEventListener("click", () =>
      addShape(b.dataset.addPart, $("#mask-part-op").value, b.dataset.group)));
  $("#mask-name").addEventListener("input", (e) => {
    const m = activeMask();
    if (!m) return;
    m.name = e.target.value.slice(0, 40);
    renderMaskList();          // not renderMaskDetail: that would fight the caret
    syncSliderTarget();        // the heading over the sliders names the layer
    setEditDirty();
  });
  $("#mask-delete").addEventListener("click", () => deleteMask(editSession.activeMask));
  $("#mask-duplicate").addEventListener("click", duplicateActiveMask);
  // Feather is the selected shape's own; the amount scales the whole mask.
  for (const key of ["feather", "amount"]) {
    $(`#mask-${key}`).addEventListener("input", (e) => {
      const target = key === "feather" ? activeShape() : activeMask();
      if (!target) return;
      target[key] = parseFloat(e.target.value);
      $(`#mask-${key}-val`).textContent = fmtSlider(e.target, target[key]);
      // Feather changes what is covered; the amount, how strong the layer is.
      if (editSession.tintLent) lendTint(key === "feather");
      drawOverlay();
      setEditDirty();
      previewDuringDrag();
    });
  }
  $("#mask-brush-size").addEventListener("input", (e) => {
    editSession.brush.size = parseInt(e.target.value, 10);
    $("#mask-brush-size-val").textContent = editSession.brush.size;
    drawOverlay();
  });
  $("#mask-brush-paint").addEventListener("click", () => setBrushErase(false));
  $("#mask-brush-erase").addEventListener("click", () => setBrushErase(true));
  $("#mask-brush-undo").addEventListener("click", undoLastStroke);
  $("#mask-object-add").addEventListener("click", () => setObjectTake(false));
  $("#mask-object-take").addEventListener("click", () => setObjectTake(true));
  $("#mask-object-clear").addEventListener("click", () => {
    Object.assign(activeShape(), { clicks: [], box: null });
    setObjectTake(false);
    setEditTool("object");
    maskChanged(true);
  });
  // Crop & straighten
  $("#film-enabled").addEventListener("change", (e) =>
    updateFilm({ enabled: e.target.checked }));
  $("#hsl-reset").addEventListener("click", () =>
    updateHsl(Object.fromEntries(HSL_FIELDS.map((f) => [f.k, 0]))));
  $("#grade-reset").addEventListener("click", () =>
    updateGradeZone(Object.fromEntries(GRADE_FIELDS.map((f) => [f.k, 0]))));
  $("#wb-pick").addEventListener("click", () =>
    setEditTool(editSession.tool === "wb" ? null : "wb"));
  $("#point-pick").addEventListener("click", () =>
    setEditTool(editSession.tool === "point" ? null : "point"));
  $("#point-remove").addEventListener("click", removePoint);
  $("#wb-reset").addEventListener("click", () => {
    // Zeroes whatever the Colour panel is showing, which is the mask's own pair
    // while one is selected and the global one otherwise.
    const target = adjTarget();
    target.temp = 0;
    target.tint = 0;
    syncEditSliders();
    setEditDirty();
    fetchEditPreview(true);
  });
  $("#crop-tool").addEventListener("click", () =>
    setEditTool(editSession.tool === "crop" ? null : "crop"));
  $("#crop-reset").addEventListener("click", () => {
    editSession.edit.tilt = 0;
    editSession.cropAspect = "free";
    setCrop(null);
  });
  $$("#crop-aspects button").forEach((b) => {
    b.addEventListener("click", () => {
      editSession.cropAspect = b.dataset.aspect;
      // Choosing a shape is a request to see it, so arm the tool if it is not.
      if (editSession.tool !== "crop") setEditTool("crop");
      setCrop(cropForAspect(cropTargetAspect()));
    });
  });
  $("#crop-tilt").addEventListener("input", (e) => {
    editSession.edit.tilt = parseFloat(e.target.value) || 0;
    syncCropControls();
    setEditDirty();
    previewDuringDrag();
  });
  $("#crop-tilt").addEventListener("change", () => fetchEditPreview(true));
  $("#portrait-show").addEventListener("change", (e) => {
    editSession.showFaces = e.target.checked;
    drawOverlay();
  });
  $("#repair-show").addEventListener("change", (e) => {
    editSession.showRepairs = e.target.checked;
    drawOverlay();
  });
  $("#mask-show").addEventListener("change", (e) => {
    editSession.tintLent = false;
    showTint(e.target.checked);
  });
  for (const touch of ["pointerdown", "input"]) {
    $("#edit-tab-adjust").addEventListener(touch, (e) => {
      if (e.target.closest("details.edit-group") && !e.target.closest("summary")) lendTint(false);
    }, true);
  }

  $$("#edit-modal .edit-zoom").forEach((b) =>
    b.addEventListener("click", () => setZoom(parseFloat(b.dataset.zoom))));

  const cv = $("#edit-overlay");
  cv.addEventListener("pointerdown", overlayDown);
  cv.addEventListener("pointermove", overlayMove);
  cv.addEventListener("pointerup", overlayUp);
  cv.addEventListener("pointercancel", overlayUp);
  cv.addEventListener("wheel", (e) => {
    if (!editSession.relPath) return;
    e.preventDefault();
    const px = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY;
    const b = cv.getBoundingClientRect();
    // About the pointer, so the detail under it stays under it.
    zoomViewAt(editScale() * Math.exp(-px * (e.ctrlKey ? PINCH_ZOOM_RATE : WHEEL_ZOOM_RATE)),
               e.clientX - b.left, e.clientY - b.top);
  }, { passive: false });
  cv.addEventListener("pointerleave", () => {
    if (!editSession.drag) { editSession.hover = null; drawOverlay(); }
  });
  cv.addEventListener("contextmenu", (e) => e.preventDefault());
  cv.addEventListener("auxclick", (e) => { if (e.button === 1) e.preventDefault(); });
  // Laid out when its pixels are on screen, not when it was asked for: until
  // then the element still shows the last picture, in its own place.
  $("#edit-img").addEventListener("load", () => {
    const img = $("#edit-img");
    editSession.shownRoi = previewRoi.get(img.src) || (isZoomed() ? viewRoi() : FULL_VIEW);
    layoutPreviewImage();
    resizeOverlay();
  });
  window.addEventListener("resize", () => { layoutPreviewImage(); resizeOverlay(); });

  // Space is the usual "grab the canvas" modifier; hold it to pan past a mask.
  document.addEventListener("keydown", (e) => {
    if (e.code !== "Space" || $("#edit-modal").classList.contains("hidden")) return;
    const tag = (e.target.tagName || "").toLowerCase();
    if (tag === "input" || tag === "textarea" || tag === "select") return;
    editSession.spaceHeld = true;
    if (isZoomed()) cv.style.cursor = "grab";
    e.preventDefault();
  });
  document.addEventListener("keyup", (e) => {
    if (e.code === "Space") editSession.spaceHeld = false;
  });
}

function setObjectTake(on) {
  editSession.objectTake = on;
  if (editSession.tool !== "object") setEditTool("object");
  renderMaskDetail();
}

function setBrushErase(on) {
  editSession.brush.erase = on;
  renderMaskDetail();
}

function nudgeBrushSize(delta) {
  if (isRepairBrush(editSession.tool)) {
    repairState.size = Math.max(1, Math.min(150, repairState.size + Math.sign(delta) * 2));
    renderRepairPanel();
    drawOverlay();
    return;
  }
  const sl = $("#mask-brush-size");
  editSession.brush.size = Math.max(5, Math.min(300, editSession.brush.size + delta));
  sl.value = editSession.brush.size;
  $("#mask-brush-size-val").textContent = editSession.brush.size;
  drawOverlay();
}

// ---------- edit slots (per photo) ----------
//
// Deliberately not presets: a preset is a look you carry between photos, a slot
// is a variant of *this* photo you are not ready to throw away. They are stored
// on the photo and written the moment you fill one, so closing the editor with
// Cancel keeps them and loses only the working edit.
//
// Shaped as a list rather than a row of numbered chips, and that was a
// correction: with chips, one click meant "save" on an empty slot and "load" on
// a full one, and overwriting was a modifier nobody can see. Which of the three
// you were about to get depended on state the chip did not show. A row per slot
// says what it holds, when it was put there, and carries its own save and clear
// buttons, so every action is visible and none of them is a mode.

// What is in a stash, for the row's label. Names the groups that are off
// neutral rather than listing sliders: "light · colour · 2 masks" is what tells
// two stashes apart at a glance.
function slotSummary(e) {
  const parts = [];
  const any = (keys) => keys.some((k) => Math.abs(Number(e[k]) || 0) > 1e-6);
  if (any(["exposure", "contrast", "highlights", "shadows", "whites", "blacks",
           "black_point", "white_point", "gamma"])) parts.push(tr("light"));
  if (any(["temp", "tint", "vibrance", "saturation", "clean"])) parts.push(tr("colour"));
  if (e.hsl || canonPoints(e.points)) parts.push(tr("mixer"));
  if (canonGrading(e.grading)) parts.push(tr("grading"));
  if (CURVE_CHANNELS.some((c) => !curveIsIdentity(e[c.k]))) parts.push(tr("curves"));
  if (any(["clarity", "texture", "dehaze", "denoise", "ai_denoise", "sharpen", "vignette",
           "blur", "motion", "glow", "burn", "pixelate"])) parts.push(tr("detail"));
  if (e.film && e.film.enabled) parts.push(tr("film"));
  if (e.watermark) parts.push(tr("watermark"));
  if (e.crop || Math.abs(Number(e.tilt) || 0) > 1e-4) parts.push(tr("crop"));
  const n = (e.masks || []).length;
  if (n) parts.push(plural(n, "mask"));
  return parts.length ? parts.join(" · ") : tr("no adjustments");
}

// "3m ago" beats a timestamp here: what you want to know about a stash is
// whether it is the one you made just now or the one from this morning.
function slotAge(iso) {
  const t = Date.parse(iso || "");
  if (!t) return "";
  const mins = Math.floor((Date.now() - t) / 60000);
  if (mins < 1) return tr("just now");
  if (mins < 60) return tr`${mins}m ago`;
  const hrs = Math.floor(mins / 60);
  if (hrs < 24) return tr`${hrs}h ago`;
  return new Date(t).toLocaleDateString(UI_LOCALE);
}

// The rack as the server sends it, plus the two derived things the panel needs:
// each slot's edit in working form (so the comparison below allocates nothing)
// and which slot the working edit currently matches.
function setSlots(list) {
  editSession.slots = Array.isArray(list) ? list : [];
  editSession.slotEdits = editSession.slots.map(
    (sl) => (sl ? mergeNeutralEdit(sl.edit) : null));
  editSession.slotMark = -1;
  markSlot();
}

// Which slot the working edit is currently equal to, if any. Derived from the
// values every time rather than remembered from the last load: nudge one slider
// and the marker goes away by itself, which is the honest answer and costs a
// comparison the editor is already doing for the dirty flag.
//
// `slotTouch` breaks the tie when two slots hold the same thing: stash a
// variant twice and both match, and the one you last acted on is the one you
// mean. It is only a preference: the moment it stops matching, the scan decides.
function markSlot() {
  const eq = (i) => {
    const se = editSession.slotEdits[i];
    return !!se && editsEqual(se, editSession.edit);
  };
  let now = -1;
  if (editSession.slotTouch >= 0 && eq(editSession.slotTouch)) {
    now = editSession.slotTouch;
  } else for (let i = 0; i < editSession.slotEdits.length; i++) {
    if (eq(i)) { now = i; break; }
  }
  const changed = now !== editSession.slotMark;
  editSession.slotMark = now;
  if (changed) renderSlots();
}

function renderSlots() {
  const list = $("#edit-slots");
  if (!list) return;
  const used = editSession.slots.filter(Boolean).length;
  $("#slot-summary-state").textContent = used ? tr`${used} of ${EDIT_SLOTS}` : "";
  list.innerHTML = Array.from({ length: EDIT_SLOTS }, (_, i) => {
    const sl = editSession.slots[i];
    const here = i === editSession.slotMark;
    // A slot you loaded or saved and have since edited away from. Nothing is
    // written behind your back; this is the row saying so, and its save button
    // is how you fold the change back in.
    const stale = !here && sl && i === editSession.slotTouch;
    const cls = sl ? `filled${here ? " current" : stale ? " stale" : ""}` : "empty";
    const what = sl ? slotSummary(editSession.slotEdits[i]) : tr("Empty");
    const when = here ? tr("on screen")
      : stale ? tr("edited, not saved") : (sl ? slotAge(sl.saved_at) : "");
    const save = `<button class="slot-btn" data-slot-save="${i}" title="${
      sl ? tr`Overwrite slot ${i + 1} with what is on screen`
         : tr`Save what is on screen into slot ${i + 1}`}">${icon("save")}</button>`;
    const name = sl
      ? `<button class="slot-btn" data-slot-name="${i}" title="${tr`Name slot ${i + 1}: an export with its
        versions ends the file's name with it`}">${icon("pencil")}</button>`
      : `<span class="slot-btn" style="visibility:hidden">${icon("pencil")}</span>`;
    const del = sl
      ? `<button class="slot-btn" data-slot-del="${i}" title="${tr`Clear slot ${i + 1}`}">×</button>`
      : `<span class="slot-btn">&nbsp;</span>`;
    return `<div class="slot-row ${cls}" data-slot="${i}"${
      sl ? ` title="${tr`Click to load slot ${i + 1}`}"` : ""}>`
      + `<span class="slot-num">${i + 1}</span>`
      + `<span class="slot-what">${sl?.name ? `<b>${escapeHtml(sl.name)}</b> · ` : ""}${escapeHtml(what)}</span>`
      + `<span class="slot-when">${escapeHtml(when)}</span>${save}${name}${del}</div>`;
  }).join("");
}

// Write one slot through to the db. `edit` of null clears it. The server owns
// the rack, so its answer replaces ours rather than being merged into it. A
// slot keeps its name when it is overwritten. A rename leaves alone which slot
// the working edit came from.
async function slotWrite(i, edit, name = editSession.slots[i]?.name || "", rename = false) {
  if (!editSession.relPath) return;
  const rel = editSession.relPath;
  const res = await fetch("/api/edit/slot", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ rel_path: rel, slot: i, edit, name }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    $("#edit-status").textContent = tr`slot failed: ${errText(err, res)}`;
    return;
  }
  const { slots } = await res.json();
  if (!rename) editSession.slotTouch = edit ? i : -1;
  setSlots(slots);
  renderSlots();
  // The grid's copy has to agree, or reopening the editor shows the old rack.
  const photo = state.photos.find((p) => p.rel_path === rel);
  if (photo) {
    if (editSession.slots.some(Boolean)) photo.edit_slots = editSession.slots;
    else delete photo.edit_slots;
  }
  $("#edit-status").textContent = rename ? (name ? tr`slot ${i + 1} named ${name}` : tr`slot ${i + 1} unnamed`)
    : edit ? tr`saved into slot ${i + 1}` : tr`slot ${i + 1} cleared`;
}

// Bring a stash back. Replaces the working edit outright (that is what a slot
// is for) and leaves it unsaved, so Cancel still backs out to the photo as it
// is on disk.
function slotLoad(i) {
  if (!editSession.slotEdits[i]) return;
  editSession.slotTouch = i;
  editSession.edit = mergeNeutralEdit(editSession.slots[i].edit);
  selectMask(-1, { silent: true });
  setEditTool(null);
  renderWatermarkPanel();
  renderFilmPanel();
  renderHslPanel();
  renderGradePanel();
  renderCurveChannels();
  renderLookPanel();
  renderRepairPanel();
  renderOpticsPanel();
  renderPortraitPanel();
  syncEditSliders();
  drawCurve();
  drawOverlay();
  setEditDirty();
  renderSlots();
  fetchEditPreview(true);
  $("#edit-status").textContent = tr`Slot ${i + 1} loaded. Save keeps it on the photo.`;
}

function bindSlots() {
  $("#edit-slots").addEventListener("click", async (e) => {
    const save = e.target.closest("[data-slot-save]");
    if (save) { slotWrite(Number(save.dataset.slotSave), editPayload()); return; }
    const del = e.target.closest("[data-slot-del]");
    if (del) { slotWrite(Number(del.dataset.slotDel), null); return; }
    const named = e.target.closest("[data-slot-name]");
    if (named) {
      const i = Number(named.dataset.slotName), sl = editSession.slots[i];
      const name = await askName(tr`Name slot ${i + 1}`, tr`An export with its versions names this one's file
        after the photo and the slot, as in IMG_0001_${sl.name || "bw"}.jpg.`, sl.name || "", tr("Name it"));
      if (name !== null) slotWrite(i, sl.edit, name, true);
      return;
    }
    // The row itself only ever loads. Saving is the button, always, full slot
    // or empty: one action per control.
    const row = e.target.closest("[data-slot]");
    if (row) slotLoad(Number(row.dataset.slot));
  });
}

// ---------- presets (app-global) ----------
// ---------- presets ----------
// What a preset is, and what applying one does, is the server's (presets.py):
// it carries the parts ticked when it was saved, and applying it sets those,
// a zero included, and leaves the rest of the photo's edit as it was. The
// editor asks the server for the result rather than repeating the rules, so
// the panel, the hover preview, the thumbnails and Apply to more all agree.

const PRESET_PART_LABELS = {
  light: tr("Light"), color: tr("Colour"), detail: tr("Detail & effects"), ai_denoise: tr("AI denoise"), creative: tr("Creative"),
  curve: tr("Tone curve"), mixer: tr("Colour mixer"), grading: tr("Colour grading"), look: tr("Look"),
  film: tr("Film"), layers: tr("Layers"), portrait: tr("Portrait (all faces)"), crop: tr("Crop & straighten"),
  lens: tr("Lens & perspective"), watermark: tr("Watermark"), auto_light: tr("Auto light"),
  keep_light: tr("Keep brightness"),
};
// The save dialog's sections, in the editor's own order.
const PRESET_PART_GROUPS = [
  [tr("Adjust"), ["light", "color", "curve", "mixer", "grading", "detail", "ai_denoise", "creative", "look", "film", "layers"]],
  [tr("Retouch"), ["portrait"]],
  [tr("Geometry"), ["crop", "lens"]],
  [tr("Output"), ["watermark"]],
  [tr("From each photo"), ["auto_light", "keep_light"]],
];
// Parts with no values, worked out from each photo on apply; "All" leaves them.
const PRESET_FROM_PHOTO = ["auto_light", "keep_light"];
const PRESET_THUMB_EDGE = 360;
const PRESET_HOVER_MS = 220;

// The app's own looks are named in the server; a preset of the user's has their name.
function namedPresets(list) {
  return (list || []).map((p) => (!p.builtin ? p
    : { ...p, name: trs(p.name), group: trs(p.group), hint: trs(p.hint) }));
}

async function loadPresets() {
  const res = await fetch("/api/presets", { cache: "no-store" });
  if (!res.ok) throw new Error(`presets load failed: ${res.status}`);
  state.presets = namedPresets((await res.json()).presets);
  renderPresetOptions();
  renderPresetList();
}

function renderPresetOptions(selectId) {
  const opts = (list) => list.map((p) => {
    // Flag the ones that carry local adjustments: those are the presets the
    // add/replace choice actually matters for.
    const n = ((p.edit && p.edit.masks) || []).length;
    const suffix = n ? `  ·  ${plural(n, "mask")}` : "";
    return `<option value="${p.id}"${p.hint ? ` title="${escapeHtml(p.hint)}"` : ""}>` +
      `${escapeHtml(p.name)}${suffix}</option>`;
  }).join("");
  for (const sel of [$("#bulk-preset-select")]) {
    if (!sel) continue;
    const keep = selectId != null ? selectId : sel.value;
    const placeholder = sel.id === "bulk-preset-select" ? tr("Choose a preset…") : tr("Presets…");
    sel.innerHTML = `<option value="">${placeholder}</option>` + presetSections()
      .filter((sec) => sec.items.length)
      .map((sec) => `<optgroup label="${escapeAttr(sec.name)}">${opts(sec.items)}</optgroup>`).join("");
    if (keep && state.presets.some((p) => p.id === keep)) sel.value = keep;
  }
}

// An edit as a request carries it: {} when neutral, and without what the
// server would drop anyway (see editPayload).
function editBody(edit) {
  return isNeutralEdit(edit) ? {} : { ...edit, masks: persistableMasks(edit.masks) };
}

function presetHasAuto(p) {
  return ((p.edit && p.edit.masks) || []).some((m) => maskShapes(m).some((s) => s.type === "auto"));
}

// What a preset holds, for its row: one chip per part, saying a little more
// where a name alone would not.
function presetChips(p) {
  const e = p.edit || {};
  return (p.parts || []).map((k) => {
    if (k === "layers") { const n = (e.masks || []).length; return plural(n, "layer"); }
    if (k === "mixer") {
      const n = Object.keys(e.hsl || {}).length;
      return n ? tr`Mixer · ${plural(n, "band")}` : tr("Mixer");
    }
    if (k === "look" && e.lut) return tr`Look · ${e.lut.name || tr("custom")}`;
    if (k === "film" && e.film && e.film.stock) return tr`Film · ${trs(e.film.stock)}`;
    return PRESET_PART_LABELS[k];
  });
}

async function presetApplied(id, base, amount) {
  const res = await fetch("/api/presets/apply", {
    ...JSON_POST, body: JSON.stringify({ rel_path: editSession.relPath, edit: editBody(base),
                                         preset_id: id, amount }),
  });
  if (!res.ok) throw new Error(`preset apply failed: ${res.status} ${await res.text()}`);
  return res.json();
}

// ----- the preset just applied -----
// While the edit is exactly as the preset left it, the preset is "live": its
// chip takes an Amount and a Remove, and clicking another preset replaces it
// (Capture One's default). Any other change makes it part of the edit, and
// the chip goes. Undo back to it makes it live again, as the edit is equal.
function livePreset() {
  const l = editSession.livePreset;
  return l && JSON.stringify(editSession.edit) === l.after ? l : null;
}

function renderLivePreset() {
  const l = editSession.livePreset ? livePreset() : null;
  $("#preset-live").classList.toggle("hidden", !l);
  $("#preset-note").classList.toggle("hidden", !(l && l.skipped.length));
  if (!l) return;
  $("#preset-live-name").textContent = l.name;
  // Another photo's edit has no strength to set: its light is worked out for this one.
  for (const id of ["#preset-amount", "#preset-amount-val"]) $(id).classList.toggle("hidden", l.amount === null);
  $("#preset-amount").value = l.amount ?? 100;
  $("#preset-amount-val").textContent = l.amount ?? "";
  $("#preset-note").textContent = l.skipped.length
    ? (l.skipped.length === 1 ? tr`Nothing in this photo for ${l.skipped[0]}, so that layer was left out.`
      : tr`Nothing in this photo for ${l.skipped.join(tr(", "))}, so those layers were left out.`)
    : "";
}

function setLivePreset(preset, before, result, amount) {
  editSession.edit = mergeNeutralEdit(result.edit);
  editSession.livePreset = { id: preset.id, name: preset.name, amount, before,
                             skipped: result.skipped, after: JSON.stringify(editSession.edit) };
  refreshEditUi();
  renderPresetList();
}

async function applyPreset(id, { stack = false } = {}) {
  const preset = state.presets.find((p) => p.id === id);
  if (!preset) throw new Error(`no preset ${id}`);
  // A preset can carry an automatic layer, and the server checks what it
  // selects on this photo: the model has to be here first.
  if (presetHasAuto(preset) && !(await ensureSegmentModel())) return;
  const live = livePreset();
  const before = mergeNeutralEdit(!stack && live ? live.before : editSession.edit);
  setLivePreset(preset, before, await presetApplied(id, before, 100), 100);
}

// Dragging Amount asks for the preset again at each value, laid on the edit
// from before it; one request at a time, the newest value next.
const presetAmount = { busy: false, want: null };

async function setPresetAmount(v) {
  presetAmount.want = v;
  $("#preset-amount-val").textContent = v;
  if (presetAmount.busy) return;
  presetAmount.busy = true;
  while (presetAmount.want !== null) {
    const want = presetAmount.want;
    presetAmount.want = null;
    const l = livePreset();
    if (!l) break;               // something else changed the edit meanwhile
    const result = await presetApplied(l.id, l.before, want);
    if (livePreset() !== l) break;
    editSession.edit = mergeNeutralEdit(result.edit);
    Object.assign(l, { amount: want, skipped: result.skipped, after: JSON.stringify(editSession.edit) });
    syncEditSliders();
    drawCurve();
    renderHslPanel();
    renderGradePanel();
    renderLookPanel();
    renderFilmPanel();
    renderMaskList();
    setEditDirty();
    previewDuringDrag();
  }
  presetAmount.busy = false;
}

// ----- the look of the last photo -----
// What a series needs on every photo after the first: the edit of the one saved
// last, matched to this photo's light (the server's `bring`, as "Apply to more"
// does it). It takes the place of the look this photo had and is live as a
// preset is, so Remove, another preset or Undo takes it back.
function lastSavedPhoto() {
  const others = state.photos.filter((p) => p.edit && p.rel_path !== editSession.relPath);
  return others.find((p) => p.rel_path === state.lastSaved)
    || others.reduce((a, b) => (!a || (b.edited_at || "") > (a.edited_at || "") ? b : a), null);
}

async function likeLastPhoto() {
  const from = lastSavedPhoto();
  const rel = editSession.relPath;
  if (!from || !rel) return;
  if (presetHasAuto(from) && !(await ensureSegmentModel())) return;
  $("#edit-status").textContent = tr`matching to ${basename(from.rel_path)}…`;
  const live = livePreset();
  const before = mergeNeutralEdit(live ? live.before : editSession.edit);
  const res = await fetch("/api/edit/bring", {
    ...JSON_POST, body: JSON.stringify({ rel_path: rel, edit: editBody(before), source: from.rel_path, rest: "clear" }),
  });
  const data = await res.json().catch(() => ({}));
  if (editSession.relPath !== rel) return;          // on to another photo meanwhile
  if (!res.ok) { $("#edit-status").textContent = tr`could not match: ${errText(data, res)}`; return; }
  setLivePreset({ id: null, name: tr`Like ${basename(from.rel_path)}` }, before, data, null);
}

function syncLikeLast() {
  const from = lastSavedPhoto(), btn = $("#edit-like-last");
  btn.disabled = !from;
  btn.dataset.tip = from ? tr`The edit of ${basename(from.rel_path)}, the last you saved, matched to this photo's light`
    : tr("The edit of the last photo you saved, matched to this one's light. No other photo has one yet");
}

function removeLivePreset() {
  const l = livePreset();
  if (!l) return;
  editSession.edit = mergeNeutralEdit(l.before);
  editSession.livePreset = null;
  refreshEditUi();
  renderPresetList();
}

// ----- the list: thumbnails, hover preview -----
function presetPanelOpen() { return !$("#preset-panel").classList.contains("hidden"); }

function openPresetPanel(open) {
  if (open) { openGuidePanel(false); lendTint(false); }
  $("#preset-panel").classList.toggle("hidden", !open);
  $("#preset-open").setAttribute("aria-expanded", String(open));
  $("#preset-open").classList.toggle("active", open);
  if (open) renderPresetList(); else presetHoverEnd();
}

// The user's own presets, then the looks that come with the app, by group,
// in the order the server lists them.
function presetSections() {
  const sections = [{ name: tr("Your presets"), items: [] }];
  for (const p of state.presets) {
    const name = p.builtin ? p.group : tr("Your presets");
    let sec = sections.find((x) => x.name === name);
    if (!sec) sections.push(sec = { name, items: [] });
    sec.items.push(p);
  }
  return sections;
}

function renderPresetList() {
  const list = $("#preset-list");
  if (!list) return;
  const live = editSession.livePreset ? livePreset() : null;
  // The picture is what a preset is chosen by; what it sets is in the hint.
  const row = (p) =>
    `<div class="preset-item${live && live.id === p.id ? " active" : ""}" data-preset="${p.id}" role="button" tabindex="0" ` +
    `title="${escapeAttr([p.hint, tr`Sets: ${presetChips(p).join(tr(", "))}`].filter(Boolean).join("\n"))}">` +
    `<img class="preset-thumb" data-preset-thumb="${p.id}" alt="" />` +
    `<span class="preset-name">${escapeHtml(p.name)}</span>` +
    (p.builtin ? "" : `<button class="mask-del" data-preset-del="${p.id}" title="${tr("Delete this preset")}">×</button>`) +
    `</div>`;
  list.innerHTML = presetSections().map((sec) =>
    `<div class="preset-group">${escapeHtml(sec.name)}</div>` +
    (sec.items.length ? sec.items.map(row).join("")
      : `<div class="preset-none">${tr("None yet. Save an edit you like with the button above.")}</div>`),
  ).join("");
  // The rows are new elements; their pictures come back from the cache.
  if (presetPanelOpen()) renderPresetThumbs();
}

function hashString(str) {
  let h = 0x811c9dc5;              // FNV-1a, enough to tell two edits apart in a cache key
  for (let i = 0; i < str.length; i++) { h ^= str.charCodeAt(i); h = Math.imul(h, 0x01000193); }
  return (h >>> 0).toString(16);
}

// Each preset as it would land on this photo, small. Rendered one at a time,
// and kept for as long as the edit underneath is the same.
const presetThumbs = new Map();     // `${rel}|${preset id}|${base}` -> object URL
let presetThumbGen = 0;             // a newer pass stops an older one

async function renderPresetThumbs() {
  const gen = ++presetThumbGen;
  const rel = editSession.relPath;
  if (!rel || !state.presets.length) return;
  const live = livePreset();
  const base = mergeNeutralEdit(live ? live.before : editSession.edit);
  const baseKey = hashString(JSON.stringify(editBody(base)));
  for (const [key, url] of presetThumbs) {
    if (!key.endsWith(`|${baseKey}`) || !key.startsWith(`${rel}|`)) {
      URL.revokeObjectURL(url);
      presetThumbs.delete(key);
    }
  }
  const segReady = state.presets.some(presetHasAuto) ? await segmentModelReady() : true;
  for (const p of state.presets) {
    if (gen !== presetThumbGen || !presetPanelOpen() || editSession.relPath !== rel) return;
    // Not drawn without the segmentation model: only applying asks for it.
    if (presetHasAuto(p) && !segReady) continue;
    const key = `${rel}|${p.id}|${baseKey}`;
    let url = presetThumbs.get(key);
    if (!url) {
      const { edit } = await presetApplied(p.id, base, 100);
      const res = await fetch("/api/edit/preview", {
        ...JSON_POST, body: JSON.stringify({ rel_path: rel, edit, max_edge: PRESET_THUMB_EDGE }),
      });
      if (!res.ok) throw new Error(`preset thumbnail failed: ${res.status}`);
      url = URL.createObjectURL(await res.blob());
      presetThumbs.set(key, url);
    }
    const img = $(`#preset-list [data-preset-thumb="${p.id}"]`);
    if (img) {
      img.onload = () => $("#preset-list").classList.toggle("tall", img.naturalHeight > img.naturalWidth);
      img.src = url;
    }
  }
}

async function segmentModelReady() {
  const res = await fetch("/api/segment/status", { cache: "no-store" });
  return !!(await res.json()).model_ready;
}

// Hovering a row shows the photo as clicking it would leave it, until the
// pointer moves off. The saved preview comes back as it was.
const presetHover = { timer: null, token: 0, url: null };

function presetHoverStart(id) {
  clearTimeout(presetHover.timer);
  presetHover.timer = setTimeout(async () => {
    const token = ++presetHover.token;
    const preset = state.presets.find((p) => p.id === id);
    if (!preset || (presetHasAuto(preset) && !(await segmentModelReady()))) return;
    const live = livePreset();
    const base = mergeNeutralEdit(live ? live.before : editSession.edit);
    const { edit } = await presetApplied(id, base, 100);
    if (token !== presetHover.token) return;
    const res = await fetch("/api/edit/preview", { ...JSON_POST, body: JSON.stringify(previewBody(edit, true)) });
    if (!res.ok) throw new Error(`preset preview failed: ${res.status}`);
    const url = URL.createObjectURL(await res.blob());
    if (token !== presetHover.token) { URL.revokeObjectURL(url); return; }
    if (presetHover.url) URL.revokeObjectURL(presetHover.url);
    presetHover.url = url;
    $("#edit-img").src = url;
  }, PRESET_HOVER_MS);
}

function presetHoverEnd() {
  clearTimeout(presetHover.timer);
  presetHover.token++;
  if (!presetHover.url) return;
  URL.revokeObjectURL(presetHover.url);
  presetHover.url = null;
  if (editSession.objUrl) $("#edit-img").src = editSession.objUrl;
}

async function deletePreset(id) {
  const preset = state.presets.find((p) => p.id === id);
  if (!preset || !(await sure(tr`Delete the preset "${preset.name}"?`, tr("Photos edited with it keep their edits."),
      tr("Delete"), { danger: true }))) return;
  const res = await fetch(`/api/presets/${encodeURIComponent(id)}`, { method: "DELETE" });
  if (!res.ok) throw new Error(`preset delete failed: ${res.status}`);
  state.presets = namedPresets((await res.json()).presets);
  renderPresetOptions();
  renderPresetList();
}

// ----- saving one -----
const presetSave = { modified: [], parts: new Set() };

async function openPresetSave() {
  const res = await fetch("/api/presets/inspect", {
    ...JSON_POST, body: JSON.stringify({ edit: editBody(editSession.edit) }),
  });
  if (!res.ok) throw new Error(`preset inspect failed: ${res.status}`);
  const info = await res.json();
  presetSave.modified = info.modified;
  presetSave.photoOwn = info.photo_own;
  presetSave.parts = new Set(info.modified);
  $("#preset-save-name").value = "";
  $("#preset-save-status").textContent = "";
  renderPresetSaveParts();
  $("#preset-save-modal").classList.remove("hidden");
  $("#preset-save-name").focus();
}

function renderPresetSaveParts() {
  const modified = new Set(presetSave.modified);
  $("#preset-parts-grid").innerHTML = PRESET_PART_GROUPS.map(([title, parts]) =>
    `<div class="preset-parts-group"><span class="mask-add-label">${title}</span>` +
    parts.map((k) =>
      `<label class="preset-part${modified.has(k) ? " set" : ""}">` +
      `<input type="checkbox" data-part="${k}"${presetSave.parts.has(k) ? " checked" : ""} />` +
      `<span>${PRESET_PART_LABELS[k]}</span>` +
      (modified.has(k) && presetSave.photoOwn.includes(k)
        ? `<span class="preset-part-hint">${tr("set · often photo-specific")}</span>`
        : modified.has(k) ? `<span class="preset-part-hint">${tr("set")}</span>`
        : k === "auto_light" ? `<span class="preset-part-hint">${tr("each photo's own tone")}</span>`
        : k === "keep_light" ? `<span class="preset-part-hint">${tr("the photo's own brightness stays")}</span>` : "") +
      `</label>`).join("") + `</div>`).join("");
  const n = presetSave.parts.size;
  $("#preset-save-summary").textContent = n ? plural(n, "part") : tr("nothing ticked");
  $("#preset-save-confirm").disabled = !n;
  for (const b of $$("[data-parts-quick]")) {
    const all = PRESET_PART_GROUPS.flatMap(([, ps]) => ps).filter((k) => !PRESET_FROM_PHOTO.includes(k));
    const sets = { modified: presetSave.modified, all, none: [] };
    const want = new Set(sets[b.dataset.partsQuick]);
    b.classList.toggle("active", want.size === presetSave.parts.size
      && [...want].every((k) => presetSave.parts.has(k)));
  }
}

async function confirmPresetSave() {
  const name = $("#preset-save-name").value.trim();
  if (!name) { $("#preset-save-status").textContent = tr("Give it a name."); $("#preset-save-name").focus(); return; }
  if (state.presets.some((p) => p.name === name)
      && !(await sure(tr`Replace "${name}"?`, tr("There is a preset with this name already."), tr("Replace"), { danger: true }))) return;
  const res = await fetch("/api/presets", {
    ...JSON_POST, body: JSON.stringify({ name, edit: editBody(editSession.edit), parts: [...presetSave.parts] }),
  });
  if (!res.ok) { $("#preset-save-status").textContent = tr`Save failed: ${res.status} ${await res.text()}`; return; }
  state.presets = namedPresets((await res.json()).presets);
  renderPresetOptions();
  $("#preset-save-modal").classList.add("hidden");
  renderPresetList();
}

function bindPresets() {
  $("#preset-open").addEventListener("click", () => openPresetPanel(!presetPanelOpen()));
  const list = $("#preset-list");
  list.addEventListener("click", (e) => {
    const del = e.target.closest("[data-preset-del]");
    if (del) { deletePreset(del.dataset.presetDel); return; }
    const row = e.target.closest("[data-preset]");
    if (!row) return;
    presetHoverEnd();
    applyPreset(row.dataset.preset, { stack: e.shiftKey });
  });
  list.addEventListener("pointerover", (e) => {
    const row = e.target.closest("[data-preset]");
    if (row && !row.contains(e.relatedTarget)) presetHoverStart(row.dataset.preset);
  });
  list.addEventListener("pointerout", (e) => {
    const row = e.target.closest("[data-preset]");
    if (row && !row.contains(e.relatedTarget)) presetHoverEnd();
  });
  $("#preset-new").addEventListener("click", () => { openPresetPanel(false); openPresetSave(); });
  $("#preset-amount").addEventListener("input", (e) => setPresetAmount(Number(e.target.value)));
  $("#preset-remove").addEventListener("click", removeLivePreset);
  $("#edit-like-last").addEventListener("click", likeLastPhoto);
  $("#preset-save-cancel").addEventListener("click", () => $("#preset-save-modal").classList.add("hidden"));
  $("#preset-save-close").addEventListener("click", () => $("#preset-save-modal").classList.add("hidden"));
  $("#preset-save-confirm").addEventListener("click", confirmPresetSave);
  $("#preset-save-name").addEventListener("keydown", (e) => { if (e.key === "Enter") confirmPresetSave(); });
  $("#preset-parts-grid").addEventListener("change", (e) => {
    const cb = e.target.closest("[data-part]");
    if (!cb) return;
    if (cb.checked) presetSave.parts.add(cb.dataset.part); else presetSave.parts.delete(cb.dataset.part);
    renderPresetSaveParts();
  });
  $$("[data-parts-quick]").forEach((b) => b.addEventListener("click", () => {
    const all = PRESET_PART_GROUPS.flatMap(([, ps]) => ps).filter((k) => !PRESET_FROM_PHOTO.includes(k));
    presetSave.parts = new Set({ modified: presetSave.modified, all, none: [] }[b.dataset.partsQuick]);
    renderPresetSaveParts();
  }));
}

// ---------- download the selection ----------
async function downloadSelection() {
  const rels = [...state.selection];
  if (!rels.length) return;
  const btn = $("#selection-download");
  const label = btn.textContent.trim();
  btn.disabled = true;
  // RAW and edited photos are rendered at full size, which is not instant.
  setBtnLabel(btn, tr`saving ${rels.length}…`);
  try {
    const res = await fetch("/api/download", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ rel_paths: rels }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      tell(tr("The photos were not saved"), errText(err, res));
      return;
    }
    const info = await res.json();
    const missing = info.missing.length ? tr` · ${info.missing.length} missing` : "";
    const big = info.too_large.length
      ? tr` · ${info.too_large.length} left out, over ${info.max_mb} MB even at the lowest quality` : "";
    showDownloadToast(
      tr`Saved ${plural(info.saved, "photo")} to ${info.target_dir}${missing}${big}`,
      info.target_dir);
  } finally {
    btn.disabled = false;
    setBtnLabel(btn, label);
  }
}

// Says where the files went and offers to open it; a path in a toast you
// cannot act on is just trivia.
function showDownloadToast(text, dir) {
  const el = $("#download-toast");
  el.innerHTML = `<span></span><button type="button" id="download-reveal">${tr("Open folder")}</button>`;
  el.querySelector("span").textContent = text;
  el.querySelector("#download-reveal").addEventListener("click", () => {
    fetch("/api/reveal", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: dir }),
    });
  });
  el.classList.remove("hidden");
  clearTimeout(showDownloadToast.timer);
  showDownloadToast.timer = setTimeout(() => el.classList.add("hidden"), 10000);
}

// ---------- deleting originals ----------
// The selection's, or every reject of the project's (More). The photos are
// shown checked so the ones to keep can be clicked out, then a second step says
// what goes, in files and bytes, and wants "delete" typed before anything does.
// The server does the work in the background (originals.py).
const originals = { rels: [], off: new Set(), per: {}, step: "pick", timer: 0 };
const TRASH_NAME = IS_MAC ? tr("Trash") : tr("Recycle Bin");
const DECISION_WORDS = { pick: tr("Pick"), review: tr("Review"), reject: tr("Reject") };

async function openOriginalsModal(rels, title) {
  if (!rels.length) return;
  originals.rels = rels;
  originals.off = new Set();
  originals.per = {};
  $("#originals-title").textContent = title;
  $("#originals-trash-sub").textContent =
    tr`The files go to the ${TRASH_NAME}, and the photos leave the project.`;
  setOptionCardValue("#originals-mode-cards", "trash");
  $("#originals-modal").classList.remove("hidden");
  setOriginalsStep("pick");
  $("#originals-cancel").textContent = tr("Cancel");
  $("#originals-next").classList.remove("hidden");
  $("#originals-summary").textContent = tr("Finding the files…");
  $("#originals-next").disabled = true;
  renderOriginalsGrid();
  const res = await fetch("/api/originals/plan", { ...JSON_POST, body: JSON.stringify({ rel_paths: rels }) });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    $("#originals-summary").textContent = tr`Could not read the files: ${errText(err, res)}`;
    return;
  }
  originals.per = (await res.json()).per;
  // A photo whose original is gone already has nothing to delete.
  for (const rel of rels) if (!originals.per[rel] || !originals.per[rel].files) originals.off.add(rel);
  renderOriginalsGrid();
  renderOriginalsSummary();
}

function closeOriginalsModal() {
  if (originals.step === "run") return;   // it says when it is done
  $("#originals-modal").classList.add("hidden");
}

function setOriginalsStep(step) {
  originals.step = step;
  $("#originals-pick").classList.toggle("hidden", step !== "pick");
  $("#originals-check").classList.toggle("hidden", step !== "check");
  $("#originals-run").classList.toggle("hidden", step !== "run" && step !== "done");
  $("#originals-close").classList.toggle("hidden", step === "run");
}

function originalsChecked() {
  return originals.rels.filter((r) => !originals.off.has(r));
}

function originalsTotals() {
  const t = { photos: 0, files: 0, bytes: 0, raw: 0, noTrash: 0, notRejects: 0 };
  const byRel = new Map(state.photos.map((p) => [p.rel_path, p]));
  for (const rel of originalsChecked()) {
    const d = originals.per[rel];
    if (!d || !d.files) continue;
    t.photos++; t.files += d.files; t.bytes += d.bytes; t.raw += d.raw; t.noTrash += d.no_trash;
    const p = byRel.get(rel);
    if (p && p.decision !== "reject") t.notRejects++;
  }
  return t;
}

function renderOriginalsGrid() {
  const byRel = new Map(state.photos.map((p) => [p.rel_path, p]));
  $("#originals-grid").innerHTML = originals.rels.map((rel) => {
    const p = byRel.get(rel);
    const d = originals.per[rel];
    const gone = d && !d.files;
    const badge = gone ? tr("not on disk")
      : (p && p.decision !== "reject" ? (DECISION_WORDS[p.decision] || tr("Undecided")) : "");
    return `<button type="button" class="orig-tile${originals.off.has(rel) ? " off" : ""}${gone ? " gone" : ""}"
        data-rel="${escapeAttr(rel)}" title="${escapeAttr(basename(rel))}"${gone ? " disabled" : ""}>
      <img loading="lazy" alt="" src="${p ? thumbUrl(p) : ""}" />
      <span class="orig-check">✓</span>
      ${badge ? `<span class="orig-badge ${p ? p.decision || "" : ""}">${escapeHtml(badge)}</span>` : ""}
    </button>`;
  }).join("");
}

function renderOriginalsSummary() {
  const t = originalsTotals();
  const small = getOriginalsMode() === "small";
  $("#originals-size-row").classList.toggle("hidden", !small);
  $("#originals-count").textContent = tr`${t.photos} of ${plural(originals.rels.length, "photo")} checked${t.notRejects ? tr` · ${t.notRejects} not rejected` : ""}`;
  $("#originals-summary").textContent = t.photos
    ? `${plural(t.files, "file")}, ${fmtBytes(t.bytes)}` : tr("Nothing checked");
  $("#originals-next").disabled = t.photos === 0;
  $("#originals-next").textContent = tr("Continue…");
}

function getOriginalsMode() { return getOptionCardValue("#originals-mode-cards"); }

// The second step: everything that is about to happen, in plain numbers, and
// the warnings that matter most first.
function showOriginalsCheck() {
  const t = originalsTotals();
  const small = getOriginalsMode() === "small";
  const kinds = t.raw && t.raw < t.files ? tr` (${t.raw} RAW, ${t.files - t.raw} JPEG)`
    : t.raw ? " (RAW)" : "";
  $("#originals-what").textContent = small
    ? tr`${plural(t.files, "original file")}${kinds}, ${fmtBytes(t.bytes)} in all, go to
      the ${TRASH_NAME}.\nEach of the ${plural(t.photos, "photo")} is replaced by a
      JPEG ${$("#originals-size").value} px on the long edge, and stays in the project with its decision, stars
      and label.`
    : tr`${plural(t.files, "original file")}${kinds}, ${fmtBytes(t.bytes)} in all, go to
      the ${TRASH_NAME}.\nThe ${plural(t.photos, "photo")} leave this project, with their decisions and edits.
      Until the ${TRASH_NAME} is emptied they can still be taken back out of it.`;
  const warn = [];
  if (t.noTrash) warn.push(tr`${pluralPhrase(t.noTrash, "file is", "files are")} on a drive with
    no ${TRASH_NAME}, so they are deleted for good.`);
  if (t.notRejects) warn.push(tr`${pluralPhrase(t.notRejects, "photo has", "photos have")} not been rejected.`);
  $("#originals-warnings").innerHTML = warn.map((w) => `<li>${escapeHtml(w)}</li>`).join("");
  $("#originals-typed").value = "";
  setOriginalsStep("check");
  $("#originals-next").textContent = tr`Delete ${plural(t.files, "file")}`;
  $("#originals-next").disabled = true;
  $("#originals-cancel").textContent = tr("Back");
  $("#originals-typed").focus();
}

async function startOriginalsDelete() {
  const t = originalsTotals();
  const body = { rel_paths: originalsChecked().filter((r) => originals.per[r] && originals.per[r].files),
                 mode: getOriginalsMode(), long_edge: Number($("#originals-size").value),
                 permanent_ok: t.noTrash > 0 };
  const res = await fetch("/api/originals/delete", { ...JSON_POST, body: JSON.stringify(body) });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    tell(tr("The delete did not start"), errText(err, res));
    return;
  }
  setOriginalsStep("run");
  $("#originals-failed").innerHTML = "";
  $("#originals-cancel").textContent = tr("Stop");
  $("#originals-next").classList.add("hidden");
  pollOriginals();
}

async function pollOriginals() {
  const st = await (await fetchOk("/api/originals/status")).json();
  if (st.running) {
    $("#originals-progress").textContent = tr`Deleting… ${st.idx} of ${st.total}`;
    $("#originals-summary").textContent = st.current ? basename(st.current) : "";
    originals.timer = setTimeout(pollOriginals, 500);
    return;
  }
  setOriginalsStep("done");
  $("#originals-cancel").textContent = tr("Close");
  $("#originals-summary").textContent = "";
  if (st.error) {
    $("#originals-progress").textContent = tr`Stopped by an error: ${trs(st.error)}`;
  } else {
    const r = st.result;
    const freed = r.mode === "trash" ? tr`${fmtBytes(r.freed)} free once the ${TRASH_NAME} is emptied`
      : tr`${fmtBytes(r.freed)} smaller, once the ${TRASH_NAME} is emptied`;
    $("#originals-progress").textContent = `${r.cancelled ? tr("Stopped. ") : ""}`
      + `${plural(r.done, "photo")} done, ${freed}.`
      + (r.failed.length ? tr`\n${pluralPhrase(r.failed.length, "photo was", "photos were")} left as they were:` : "");
    $("#originals-failed").innerHTML = r.failed.slice(0, 20).map((f) =>
      `<li>${escapeHtml(basename(f.rel))}: ${escapeHtml(trs(f.error))}</li>`).join("")
      + (r.failed.length > 20 ? tr`<li>and ${r.failed.length - 20} more</li>` : "");
  }
  clearSelection();
  await reloadAfterFolders();
}

function bindOriginals() {
  $("#selection-delete").addEventListener("click", () => {
    const rels = [...state.selection];
    openOriginalsModal(rels, tr`Delete the originals of ${plural(rels.length, "photo")}`);
  });
  $("#delete-rejects-btn").addEventListener("click", () => {
    closeMenus();
    const rels = state.photos.filter((p) => p.decision === "reject").map((p) => p.rel_path);
    if (!rels.length) { tell(tr("Nothing to delete"), tr("No photo in this project is rejected.")); return; }
    openOriginalsModal(rels, tr`Delete the originals of ${plural(rels.length, "rejected photo")}`);
  });
  $("#originals-grid").addEventListener("click", (e) => {
    const tile = e.target.closest(".orig-tile");
    if (!tile || tile.disabled) return;
    const rel = tile.dataset.rel;
    if (originals.off.has(rel)) originals.off.delete(rel); else originals.off.add(rel);
    tile.classList.toggle("off", originals.off.has(rel));
    renderOriginalsSummary();
  });
  $("#originals-all").addEventListener("click", () => {
    originals.off = new Set(originals.rels.filter((r) => originals.per[r] && !originals.per[r].files));
    renderOriginalsGrid(); renderOriginalsSummary();
  });
  $("#originals-none").addEventListener("click", () => {
    originals.off = new Set(originals.rels);
    renderOriginalsGrid(); renderOriginalsSummary();
  });
  $$("#originals-mode-cards .option-card").forEach((c) => c.addEventListener("click", () => {
    setOptionCardValue("#originals-mode-cards", c.dataset.value);
    renderOriginalsSummary();
  }));
  $("#originals-typed").addEventListener("input", (e) => {
    $("#originals-next").disabled = e.target.value.trim().toLowerCase() !== "delete";
  });
  $("#originals-typed").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !$("#originals-next").disabled) startOriginalsDelete();
  });
  $("#originals-next").addEventListener("click", () => {
    if (originals.step === "pick") showOriginalsCheck();
    else if (originals.step === "check") startOriginalsDelete();
  });
  $("#originals-cancel").addEventListener("click", async () => {
    if (originals.step === "check") {
      setOriginalsStep("pick");
      $("#originals-cancel").textContent = tr("Cancel");
      renderOriginalsSummary();
    } else if (originals.step === "run") {
      await fetch("/api/originals/cancel", { method: "POST" });
      $("#originals-progress").textContent = tr("Stopping after this photo…");
    } else {
      $("#originals-next").classList.remove("hidden");
      $("#originals-cancel").textContent = tr("Cancel");
      closeOriginalsModal();
    }
  });
  $("#originals-close").addEventListener("click", () => $("#originals-cancel").click());
}

// ---------- selection + batch apply ----------
let lastSelIdx = null;
// What the key handler calls ⌘A / Ctrl+A: a name no key of its own has, so no
// shortcut but select-all can answer it.
const SELECT_ALL_KEY = "SelectAll";

function toggleSelect(absIdx, shift) {
  const photo = state.filteredPhotos[absIdx];
  if (!photo) return;
  if (shift && lastSelIdx != null) {
    const a = Math.min(lastSelIdx, absIdx), b = Math.max(lastSelIdx, absIdx);
    for (let i = a; i <= b; i++) {
      const p = state.filteredPhotos[i];
      if (p) state.selection.add(p.rel_path);
    }
  } else if (state.selection.has(photo.rel_path)) {
    state.selection.delete(photo.rel_path);
  } else {
    state.selection.add(photo.rel_path);
  }
  lastSelIdx = absIdx;
  renderGrid();
  renderSelectionBar();
}

function clearSelection() {
  state.selection.clear();
  lastSelIdx = null;
  renderGrid();
  renderSelectionBar();
}

// ⌘A, as in a file manager: every photo the grid shows, which is this scene
// through the filter. What the filter hides is not selected behind your back,
// so Rejects then ⌘A is every reject of the scene and nothing else.
function selectAllShown() {
  for (const p of state.filteredPhotos) state.selection.add(p.rel_path);
  lastSelIdx = null;
  renderGrid();
  renderSelectionBar();
}

function renderSelectionBar() {
  const bar = $("#selection-bar");
  const n = state.selection.size;
  if (!n) { bar.classList.add("hidden"); renderQuickEdit(); return; }
  const shown = state.filteredPhotos.filter((p) => state.selection.has(p.rel_path)).length;
  // Selected under one filter and then another: say so, since what the bar's
  // buttons act on is then more than the grid shows.
  $("#selection-count").textContent = shown < n ? tr`${n} selected (${n - shown} not shown)` : tr`${n} selected`;
  $("#selection-all").classList.toggle("hidden", shown === state.filteredPhotos.length);
  bar.classList.remove("hidden");
  renderQuickEdit();
}

// Where an edit can be taken from (`finished`: a photo's path and its edit), and of
// the one chosen (`from`) the parts its edit sets, those usually a photo's own, and
// the ones ticked. `scene`: the one "The whole scene" means. `pending`: what Apply
// sends and to which photos, from the check until it is sent; `running` while it is.
const bulkState = { finished: [], from: null, sets: [], own: [], parts: new Set(), scene: null,
                    pending: null, running: false };
const BULK_FINISHED_MAX = 40;       // photos to choose the finished one from

function openBulkModal(opts) {
  opts = opts || {};
  const open = opts.fromEditor ? state.photos.find((p) => p.rel_path === editSession.relPath) : null;
  bulkState.scene = open ? open.scene : state.selectedScene;
  bulkState.finished = open
    ? [{ rel: open.rel_path, edit: mergeNeutralEdit(editSession.edit), src: editSession.objUrl }]
    : editedPhotos().map((p) => ({ rel: p.rel_path, edit: mergeNeutralEdit(p.edit), src: thumbUrl(p) }));
  $("#bulk-photo-sub").textContent = open ? tr("This one, as it is in the editor.")
    : bulkState.finished.length ? tr("Taken from a photo you have edited.") : tr("No photo has been edited yet.");
  $('#bulk-source-cards [data-value="photo"]').disabled = !bulkState.finished.length;
  setOptionCardValue("#bulk-scope-cards", opts.scope || (state.selection.size ? "selected" : "scene"));
  setOptionCardValue("#bulk-source-cards", bulkState.finished.length ? "photo" : "preset");
  renderPresetOptions();
  setBulkRest("keep");
  $("#bulk-into").value = "";
  $("#bulk-slot-name").value = "";
  $("#bulk-status").textContent = "";
  $("#bulk-finished").innerHTML = bulkState.finished.map(({ rel, src }) =>
    `<button type="button" role="option" data-finished="${escapeAttr(rel)}" title="${escapeAttr(rel)}">`
    + `<img data-src="${escapeAttr(src || "")}" alt="${escapeAttr(basename(rel))}" /></button>`).join("");
  $$("#bulk-finished img").forEach((img) => bulkPictures.observe(img));
  hideBulkWarning();
  if (bulkState.finished.length) chooseFinished(bulkState.finished[0].rel);
  updateBulkUi();
  $("#bulk-modal").classList.remove("hidden");
}

// The strip's pictures are asked for as they come into view: a RAW's can take a second
// to make, and forty at once would keep Apply waiting behind them (see `confirmBulkApply`).
const bulkPictures = new IntersectionObserver((seen) => {
  for (const { target, isIntersecting } of seen) {
    if (!isIntersecting) continue;
    bulkPictures.unobserve(target);
    if (target.dataset.src) target.src = target.dataset.src;
  }
});

// The photos an edit can be taken from: those selected, then those of the scene on
// screen, then the rest, each the last edited first.
function editedPhotos() {
  const rank = (p) => (state.selection.has(p.rel_path) ? 0 : p.scene === state.selectedScene ? 1 : 2);
  return state.photos.filter((p) => p.edit)
    .sort((a, b) => rank(a) - rank(b) || (b.edited_at || "").localeCompare(a.edited_at || ""))
    .slice(0, BULK_FINISHED_MAX);
}

// The finished photo: every part of its edit is ticked but those usually a photo's
// own and its heals, and the light is matched when it sets any.
async function chooseFinished(rel) {
  const { edit } = bulkState.finished.find((f) => f.rel === rel);
  Object.assign(bulkState, { from: rel, sets: [], own: [], parts: new Set() });
  const res = await fetch("/api/presets/inspect", { ...JSON_POST, body: JSON.stringify({ edit: editBody(edit) }) });
  if (!res.ok) throw new Error(`edit inspect failed: ${res.status}`);
  const info = await res.json();
  if (bulkState.from !== rel) return;               // another was chosen meanwhile
  bulkState.sets = [...info.modified, ...(edit.healing ? ["healing"] : [])];
  bulkState.own = [...info.photo_own, "healing"];
  bulkState.parts = new Set(info.modified.filter((k) => !info.photo_own.includes(k)));
  $("#bulk-match").checked = !!(edit.exposure || edit.temp || edit.tint || !bulkState.sets.length);
  updateBulkUi();
}

function closeBulkModal() {
  if (bulkState.running) return;           // it finishes, then Undo can take it back
  $("#bulk-modal").classList.add("hidden");
}

function bulkRest() { return $("#bulk-rest .active").dataset.bulkRest; }

function setBulkRest(rest) {
  $$("#bulk-rest [data-bulk-rest]").forEach((b) => b.classList.toggle("active", b.dataset.bulkRest === rest));
}

function updateBulkUi() {
  const source = getOptionCardValue("#bulk-source-cards");
  const show = (id, on) => $(id).classList.toggle("hidden", !on);
  for (const id of ["#bulk-finished-row", "#bulk-match-row", "#bulk-parts-row", "#bulk-rest-row"]) show(id, source === "photo");
  show("#bulk-preset-row", source === "preset");
  if (source === "photo") renderBulkFinished();
  for (const [id, scope] of [["#bulk-n-selected", "selected"], ["#bulk-n-scene", "scene"], ["#bulk-n-picks", "picks"]]) {
    $(id).textContent = plural(bulkTargets(scope).length, "photo");
  }
  const rels = bulkTargets(getOptionCardValue("#bulk-scope-cards"));
  const n = rels.length, slot = bulkSlot();
  $("#bulk-slot-name").classList.toggle("hidden", slot === null || source === "clear");
  // With no part ticked and nothing matched there is nothing to give a photo.
  const nothing = source === "photo" && !bulkState.parts.size && !$("#bulk-match").checked && bulkRest() === "keep";
  let summary = !n ? tr("No photos to apply it to.") : nothing ? tr("Tick a part to copy, or match the light.")
    : tr`${pluralPhrase(n, "photo changes", "photos change")}. The originals are never touched.`;
  if (n && !nothing && slot !== null) {
    // Their own edits stay as they are; what a slot held before is the one
    // thing this replaces, so say how many hold something there.
    const held = rels.filter((r) => state.photos.find((p) => p.rel_path === r)?.edit_slots?.[slot]).length;
    summary = source === "clear"
      ? tr`Slot ${slot + 1} is cleared on the ${plural(held, "photo")} that ${held === 1 ? "has" : "have"} one.`
      : tr`A version in slot ${slot + 1} of ${plural(n, "photo")}; their own edits
        stay.${held ? tr` ${pluralPhrase(held, "photo has", "photos have")} one there already, which this
        replaces.` : ""}`;
  }
  $("#bulk-summary").textContent = summary;
  $("#bulk-confirm").disabled = n === 0 || nothing;
}

function renderBulkFinished() {
  $$("#bulk-finished [data-finished]").forEach((b) => {
    const on = b.dataset.finished === bulkState.from;
    b.classList.toggle("active", on);
    b.setAttribute("aria-selected", String(on));
  });
  $("#bulk-finished-name").textContent = basename(bulkState.from);
  const hints = { healing: tr("at the same place on every photo, as for dust on the sensor") };
  $("#bulk-parts").innerHTML = bulkState.sets.length
    ? bulkState.sets.map((k) =>
      `<label class="cb"><input type="checkbox" data-part="${k}"${bulkState.parts.has(k) ? " checked" : ""} /> `
      + `${BULK_TAKES[k]}${bulkState.own.includes(k) ? ` <span class="bulk-note">${hints[k] || tr("often this photo's own")}</span>` : ""}</label>`).join("")
    : `<span class="bulk-note">${tr("This photo has no edit, so there is nothing to copy but its light.")}</span>`;
  $("#bulk-rest-note").textContent = bulkRest() === "keep"
    ? tr("What is not ticked stays as each photo has it.")
    : tr("What is not ticked goes back to nothing, but for each photo's crop, lens and heals.");
}

// The slot "Save as" puts the result in, or null for each photo's own edit.
function bulkSlot() {
  const v = $("#bulk-into").value;
  return v === "" ? null : Number(v);
}

// The photos a scope means, but for the finished one: its edit is where it is from.
function bulkTargets(scope) {
  const rels = scope === "selected" ? [...state.selection]
    : scope === "scene" ? (state.byScene.get(bulkState.scene) || []).map((p) => p.rel_path)
    : state.photos.filter((p) => p.decision === "pick").map((p) => p.rel_path);
  const from = getOptionCardValue("#bulk-source-cards") === "photo" ? bulkState.from : null;
  return rels.filter((r) => r !== from);
}

// The request Apply sends, without the photos, and what to say it did (`done`, of
// how many photos); null when it cannot be sent yet, with the reason in the status line.
async function bulkRequest() {
  const source = getOptionCardValue("#bulk-source-cards");
  let body, done;
  if (source === "preset") {
    const preset = state.presets.find((p) => p.id === $("#bulk-preset-select").value);
    if (!preset) { $("#bulk-status").textContent = tr("Pick a preset first."); return null; }
    if (presetHasAuto(preset) && !(await ensureSegmentModel())) return null;
    body = { preset_id: preset.id, amount: 100 };
    done = (photos) => tr`Applied “${preset.name}” to ${photos}`;
  } else if (source === "photo") {
    const { rel, edit } = bulkState.finished.find((f) => f.rel === bulkState.from);
    const parts = [...bulkState.parts], match = $("#bulk-match").checked;
    if (parts.includes("layers") && presetHasAuto({ edit }) && !(await ensureSegmentModel())) return null;
    body = { edit: editBody(edit), parts, rest: bulkRest(), match_to: match ? rel : null };
    done = (photos) => (parts.length ? tr`Gave ${photos} the edit
      of ${basename(rel)}${match ? tr(", matched to its light") : ""}`
      : match ? tr`Matched the light of ${photos} to ${basename(rel)}` : tr`Cleared the look of ${photos}`);
  } else {
    body = { edit: {}, mode: "replace" };
    done = (photos) => tr`Cleared the edits of ${photos}`;
  }
  const slot = bulkSlot();
  if (slot !== null) {
    Object.assign(body, { slot, slot_name: $("#bulk-slot-name").value.trim() });
    done = (photos) => (source === "clear" ? tr`Cleared slot ${slot + 1} of ${photos}`
      : tr`Saved a version in slot ${slot + 1} of ${photos}`);
  }
  return { body, source, slot, done };
}

async function bulkPost(url, body) {
  const res = await fetch(url, { ...JSON_POST, body: JSON.stringify(body) });
  const data = await res.json().catch(() => ({}));
  return res.ok ? { data } : { error: errText(data, res) };
}

// Apply, or on the warning, Apply to all. Photos that already have an edit
// (or a version in the slot) are shown first, with what this takes from each,
// and can be left out; when none has, it goes straight ahead.
async function confirmBulkApply() {
  if (bulkState.pending) { runBulkApply(bulkState.pending.rels); return; }
  const rels = bulkTargets(getOptionCardValue("#bulk-scope-cards"));
  if (!rels.length) return;
  const req = await bulkRequest();
  if (!req) return;
  $("#bulk-confirm").disabled = true;
  $("#bulk-status").textContent = tr("Checking…");
  // A browser holds six connections to a server: pictures still on their way give theirs up.
  for (const img of $$("#bulk-finished img")) if (img.src && !img.complete) img.src = "";
  const { data, error } = await bulkPost("/api/edit/bulk/check", { ...req.body, rel_paths: rels });
  if (error) {
    $("#bulk-status").textContent = tr`Failed: ${error}`;
    $("#bulk-confirm").disabled = false;
    return;
  }
  $("#bulk-status").textContent = "";
  bulkState.pending = { ...req, rels };
  if (data.edited.length) showBulkWarning(data.edited);
  else runBulkApply(rels);
}

// What a change takes from a photo, by the names the editor gives them.
const BULK_TAKES = { ...PRESET_PART_LABELS, healing: tr("Heals"), redeye: tr("Red eye") };

function showBulkWarning(edited) {
  const { rels, source, slot } = bulkState.pending;
  bulkState.pending.edited = edited.map((e) => e.rel_path);
  const n = rels.length, k = edited.length;
  const clear = source === "clear";
  let msg;
  if (slot !== null) {
    const which = pluralPhrase(k, "photo already has", "photos already have");
    msg = clear ? tr`${which} a version in slot ${slot + 1}, which this clears. Their own edits stay as they are.`
      : tr`${which} a version in slot ${slot + 1}, which this replaces. Their own edits stay as they are.`;
  } else if (clear) {
    msg = tr`This clears the edits of ${plural(k, "photo")}:`;
  } else {
    msg = (k < n ? tr`${k} of ${n} already have an edit.`
      : k === 1 ? tr("It already has an edit.") : tr`All ${n} already have an edit.`)
      + (bulkState.pending.body.rest === "clear"
        ? tr(" The settings listed are replaced or cleared; crop, lens and heals stay.")
        : tr(" The settings listed are replaced; the rest of each edit stays."));
  }
  $("#bulk-warn-msg").textContent = msg;
  $("#bulk-warn-list").innerHTML = edited.map(({ rel_path, replaces }) => {
    const name = rel_path.split("/").pop();
    let what, cls = "replaces";
    if (slot !== null) what = clear ? tr("its version goes") : tr("replaces its version");
    else if (replaces.length) {
      const list = replaces.map((r) => BULK_TAKES[r]).join(tr(", "));
      what = clear ? list : tr`replaces ${list}`;
    }
    else { what = clear ? tr("keeps what is its own") : tr("on top of its edit"); cls = ""; }
    return `<li><span class="bulk-warn-name" title="${escapeAttr(rel_path)}">${escapeHtml(name)}</span>`
      + `<span class="bulk-warn-what ${cls}">${escapeHtml(what)}</span></li>`;
  }).join("");
  $("#bulk-options").classList.add("hidden");
  $("#bulk-warn").classList.remove("hidden");
  // Leaving them out leaves nothing to do when it is all of them, or a clear.
  const skip = $("#bulk-skip");
  skip.classList.toggle("hidden", clear || k === n);
  skip.textContent = tr`Only the other ${n - k}`;
  $("#bulk-cancel").textContent = tr("Back");
  $("#bulk-confirm").textContent = clear ? tr`Clear ${k}` : tr`Apply to all ${n}`;
  $("#bulk-confirm").disabled = false;
  $("#bulk-summary").textContent = "";
}

function hideBulkWarning() {
  bulkState.pending = null;
  $("#bulk-warn").classList.add("hidden");
  $("#bulk-options").classList.remove("hidden");
  $("#bulk-skip").classList.add("hidden");
  $("#bulk-cancel").textContent = tr("Cancel");
  $("#bulk-confirm").textContent = tr("Apply");
}

function bulkBack() {
  if (bulkState.running) return;
  if (!bulkState.pending) { closeBulkModal(); return; }
  hideBulkWarning();
  updateBulkUi();
}

function bulkSkipEdited() {
  const skip = new Set(bulkState.pending.edited);
  runBulkApply(bulkState.pending.rels.filter((r) => !skip.has(r)));
}

// A few photos a request, so the status can count them: a look that keeps the
// photo's brightness takes about half a second each.
const BULK_BATCH = 8;

async function runBulkApply(rels) {
  const { body, done } = bulkState.pending;
  bulkState.running = true;
  for (const id of ["#bulk-confirm", "#bulk-skip", "#bulk-cancel", "#bulk-modal-close"]) $(id).disabled = true;
  const before = [], skipped = {};
  let error = null;
  for (let i = 0; i < rels.length; i += BULK_BATCH) {
    $("#bulk-status").textContent = tr`Applying… ${i} of ${rels.length}`;
    const got = await bulkPost("/api/edit/bulk", { ...body, rel_paths: rels.slice(i, i + BULK_BATCH) });
    if (got.error) { error = got.error; break; }
    before.push(...got.data.before);
    Object.assign(skipped, got.data.skipped);
    takeEdits(got.data.photos);
  }
  bulkState.running = false;
  for (const id of ["#bulk-confirm", "#bulk-skip", "#bulk-cancel", "#bulk-modal-close"]) $(id).disabled = false;
  const n = before.length;
  if (error) {
    // What did go through stays, and Undo can take it back.
    $("#bulk-status").textContent = tr`Failed after ${n} of ${rels.length}: ${error}`;
    $("#bulk-confirm").disabled = true;
    if (n) showUndoToast(tr`${done(tr`${n} of ${plural(rels.length, "photo")}`)} before it failed.`,
                         () => restoreEdits(before));
    renderMain();
    return;
  }
  const left = Object.keys(skipped).length;
  closeBulkModal();
  clearSelection();
  recomputeFilter();
  renderMain();
  showUndoToast(`${done(plural(n, "photo"))}.`, () => restoreEdits(before));
  if (left) tell(tr("Some layers were left out"), tr`${pluralPhrase(left, "photo has", "photos have")} nothing
    for some of the automatic layers, so those layers are not on them.`);
}

// Photos as the server now has them, into the grid's copy (`edited_at` moves
// the thumbnail's cache-buster, `geom` its shape), and into the editor's slot
// list when it is open on one of them.
function takeEdits(wire) {
  const byRel = new Map(state.photos.map((p) => [p.rel_path, p]));
  for (const [rel, now] of Object.entries(wire)) {
    const ph = byRel.get(rel);
    if (!ph) continue;
    for (const key of ["edit", "edited_at", "edit_slots", "geom"]) {
      if (now[key]) ph[key] = now[key]; else delete ph[key];
    }
  }
  const open = !$("#edit-modal").classList.contains("hidden") && wire[editSession.relPath];
  if (open) {
    setSlots(open.edit_slots);
    renderSlots();
  }
}

// Undo for Apply to many: each photo's edit, its time stamp and its slots as
// the server handed them over before the change.
async function restoreEdits(before) {
  const got = await bulkPost("/api/edit/restore", { photos: before });
  if (got.error) { tell(tr("The undo failed"), got.error); return; }
  takeEdits(got.data.photos);
  recomputeFilter();
  renderMain();
}

// ---------- modal ----------
function openModal(absIdx) {
  state.modal.open = true;
  state.modal.idx = absIdx;
  state.modal.zoom = 0;
  state.modal.center = { x: 0.5, y: 0.5 };
  state.modal.compare = false;
  state.cursorIdx = absIdx;
  $("#modal").classList.remove("hidden");
  renderModal();
  scheduleViewSave();
}

function closeModal() {
  setLevelTool(false);
  state.modal.open = false;
  modalLoadSeq++;
  delete $("#modal-image").dataset.full;
  delete $("#modal-image").dataset.max;
  loupe.at = null;
  hideLoupe();
  modalComparePressed = null;
  dropModalOriginal();
  // The bars come back with the next photo opened, not a surprise later.
  document.body.classList.remove("viewer-bare");
  $("#modal").classList.add("hidden");
  renderMain();
}

// The viewer image is free to be letterboxed (fit) or larger than its scroll
// container (100%), so the box layer is measured off the <img> rather than
// derived from CSS the way the grid tiles can.
function syncModalBoxes() {
  const layer = $("#modal-boxes"), img = $("#modal-image");
  if (!layer) return;
  const photo = state.modal.open ? state.filteredPhotos[state.modal.idx] : null;
  const objs = (photo && !state.modal.compare && state.showBoxes)
    ? (photo.objects || []) : [];
  layer.classList.toggle("hidden", !objs.length);
  if (!objs.length) { layer.innerHTML = ""; return; }
  layer.style.left = `${img.offsetLeft}px`;
  layer.style.top = `${img.offsetTop}px`;
  layer.style.width = `${img.offsetWidth}px`;
  layer.style.height = `${img.offsetHeight}px`;
  layer.innerHTML = objs.map((o) => {
    // Same mapping the grid uses: the viewer shows the cropped frame too.
    const v = boxToView(o, photo);
    if (!v) return "";
    const label = o.vehicle_id
      ? (state.subjects.vehicles.find((x) => x.id === o.vehicle_id)?.label || o.cls)
      : o.cls;
    return `<span class="det-box${o.vehicle_id ? " grouped" : ""}" style="left:${v.l * 100}%;` +
      `top:${v.t * 100}%;width:${v.w * 100}%;height:${v.h * 100}%">` +
      `<span class="det-label">${escapeHtml(trs(label))} ${Math.round(o.score * 100)}</span></span>`;
  }).join("");
}

// What the app suggests and why, in a line.
function suggestionHtml(photo) {
  const s = photo.auto_suggestion;
  return [s ? `${tr("Suggested:")} <b class="${s}">${AUTO_LABEL[s].toLowerCase()}</b>` : "",
    escapeHtml(explainScores(photo).join(tr(". ")))].filter(Boolean).join(tr(". "));
}

function renderModal() {
  const photo = state.filteredPhotos[state.modal.idx];
  if (!photo) { closeModal(); return; }
  const kind = compareKind(photo);
  const comparing = !!kind && state.modal.compare;
  const shownRel = comparing && kind === "hdr" ? photo.base : photo.rel_path;
  const img = $("#modal-image");
  showModalImage(photo, shownRel);
  syncModalOriginal();
  $("#modal-title").textContent = basename(shownRel);
  $("#modal-title").title = shownRel;
  $("#modal-meta").textContent = tr`${state.modal.idx + 1} of ${state.filteredPhotos.length}, ${sceneLabel(photo.scene)}`;
  $("#modal-line").className = `decision-line ${photo.decision || ""}`;
  const cmp = $("#modal-compare");
  cmp.classList.toggle("hidden", !kind);
  cmp.classList.toggle("active", comparing);
  cmp.setAttribute("aria-pressed", comparing);
  cmp.textContent = kind === "hdr" ? tr("0 EV frame") : tr("Original");   // lit while it is what shows
  if (kind === "hdr") {
    // Preload the other version so the toggle is instant.
    new Image().src = "/img/" + enc(comparing ? photo.rel_path : photo.base) + `?edge=${screenEdge()}`;
  }
  markDecision("#modal-decide", photo);
  $("#modal-marks").innerHTML = starsHtml(photo.rating, "stars clickable")
    + (photo.label ? `<span class="label-dot ${photo.label}" title="${tr`${LABEL_NAMES[photo.label]} label`}"></span>` : "");
  const ex = photo.exif || {};
  nameLens(photo, () => { if (state.modal.open && state.filteredPhotos[state.modal.idx] === photo) renderModal(); });
  $("#modal-exif").textContent = [
    ex.camera, ex.lens, ex.focal, ex.aperture, ex.shutter, ex.iso_text,
  ].filter(Boolean).join("  ·  ");
  const s = photo.scores || {};
  const eye = s.eye_open != null ? s.eye_open.toFixed(3) : tr("not read");
  $("#modal-scores").innerHTML = suggestionHtml(photo);
  // The numbers the words come from, for whoever wants them.
  $("#modal-scores").title =
    tr`blur ${(s.blur ?? 0).toFixed(0)} (rank ${(s.blur_pct ?? 0).toFixed(2)}) · exposure
      |z| ${(s.exposure_zscore ?? 0).toFixed(2)} · eye ${eye} · badness ${(s.badness ?? 0).toFixed(2)}`;
  // The thumbnail and then the full image each land at the zoom and place in
  // use, and the layers over the photo follow them.
  img.onload = () => applyModalZoom();
  applyModalZoom();
  renderFilmstrip($("#modal-filmstrip"), state.modal.idx, (i) => {
    if (i === state.modal.idx) return;
    state.modal.idx = i;
    state.cursorIdx = i;
    state.modal.compare = false;
    renderModal();
    scheduleViewSave();
  });
}

// What the scores say, in words. The sharpness rank and exposure distance are
// within the photo's scene, which is what they are computed against
// (scorer.compute_scene_badness); the eye cutoff is scorer.EYE_CLOSED_THRESHOLD.
const EYE_CLOSED_THRESHOLD = 0.18;

function explainScores(photo) {
  const s = photo.scores || {};
  const out = [];
  if (s.blur_pct != null) {
    const pct = Math.round(s.blur_pct * 100);
    out.push(pct >= 100 ? tr("Sharpest in the scene") : pct <= 0 ? tr("Softest in the scene")
      : tr`Sharper than ${pct}% of the scene`);
  }
  if (s.exposure_zscore != null) {
    const scene = state.byScene.get(photo.scene) || [];
    const b = scene.map((p) => p.scores?.brightness).filter((v) => v != null);
    const mean = b.length ? b.reduce((x, y) => x + y, 0) / b.length : null;
    const darker = mean != null && s.brightness != null && s.brightness < mean;
    out.push(s.exposure_zscore < 1 ? tr("Exposure like the rest")
      : s.exposure_zscore < 2 ? (darker ? tr("A little darker than the rest") : tr("A little brighter than the rest"))
        : darker ? tr("Much darker than the rest") : tr("Much brighter than the rest"));
  }
  const eyes = shutWords(photo);
  if (eyes) out.push(eyes);
  else if (s.eye_open != null && s.eye_open < EYE_CLOSED_THRESHOLD) out.push(tr("Eyes look closed"));
  if (s.subject_area != null) {
    out.push(s.subject_area <= 0 ? tr("No subject found") : tr`Subject
      fills ${Math.max(1, Math.round(s.subject_area * 100))}%`);
  }
  return out;
}

// The grid's thumbnail is already in the browser, so it goes up at once and
// the full image replaces it when it arrives: a RAW used to show black for
// seconds. A load that fails says so instead of staying black, and only the
// newest request may put its image up.
let modalLoadSeq = 0;

// A RAW or edited photo is rendered for the viewer, at the screen's size first
// and at full resolution once it is zoomed into; any other file is sent as is.
function screenEdge() {
  return Math.round(Math.max(screen.width, screen.height) * (window.devicePixelRatio || 1));
}

function isRendered(photo) {
  return photo.type === "raw" || !!photo.edited_at;
}

// A photo's size as it exports, {w, h}, or null when not known. `width` and
// `height` are the frame it was scored on, which its face and subject boxes
// are in: a RAW's is its cached preview, so its own size is `full_size`.
function pixelSize(p) {
  if (p.type === "raw") return p.full_size ? { w: p.full_size[0], h: p.full_size[1] } : null;
  return p.width && p.height ? { w: p.width, h: p.height } : null;
}

// Zoomed in on a rendered photo: swap in its full-resolution render, once.
function upgradeModalImage() {
  const photo = state.filteredPhotos[state.modal.idx];
  const img = $("#modal-image");
  if (!photo || !state.modal.zoom || !img.dataset.full || !isRendered(photo)) return;
  const max = img.dataset.full.replace(/edge=\d+$/, "edge=0");
  if (img.dataset.max === max) return;
  img.dataset.max = max;
  const seq = modalLoadSeq;
  const loader = new Image();
  loader.onload = () => {
    if (seq !== modalLoadSeq || !img.src.endsWith(img.dataset.full)) return;
    img.dataset.full = max;
    img.src = max;
  };
  loader.src = max;
}

function showModalImage(photo, rel) {
  const img = $("#modal-image");
  const seq = ++modalLoadSeq;
  // When it was edited is in the address, so a quick edit to the photo shown
  // loads it again.
  const v = rel === photo.rel_path && photo.edited_at ? `v=${encodeURIComponent(photo.edited_at)}&` : "";
  const full = "/img/" + enc(rel) + `?${v}edge=${screenEdge()}`;
  const note = $("#modal-loading");
  if (img.dataset.full === full || img.dataset.max === full.replace(/edge=\d+$/, "edge=0")) return;
  // The same photo again, after an edit: it stays on screen until the new
  // render is in, rather than going soft to the thumbnail in between.
  const again = !!img.dataset.full && img.dataset.full.split("?")[0] === full.split("?")[0];
  img.dataset.full = full;
  delete img.dataset.max;
  if (!again) {
    img.src = rel === photo.rel_path ? thumbUrl(photo) : full;
    note.textContent = tr("Loading full size…");
    note.classList.remove("hidden", "error");
  }
  const loader = new Image();
  loader.onload = () => {
    if (seq !== modalLoadSeq) return;
    img.src = full;
    note.classList.add("hidden");
    upgradeModalImage();
    // Fetched behind the photo rather than alongside it, so C is instant
    // without slowing the photo down.
    if (compareKind(photo) === "edit") loadModalOriginal(photo);
  };
  loader.onerror = async () => {
    if (seq !== modalLoadSeq) return;
    let why = state.missing.has(photo.rel_path) ? tr("The original is gone from disk")
      : tr("The full-size photo could not be loaded");
    const st = photo.edit ? await missingModel(photo.edit) : null;
    if (seq !== modalLoadSeq) return;
    if (st) why = tr`This edit needs ${trs(st.title)}, which
      is ${st.ready ? tr("switched off") : tr("not downloaded")} (Preferences, AI models)`;
    note.textContent = tr`${why}; this is its thumbnail.`;
    note.classList.remove("hidden");
    note.classList.add("error");
  };
  loader.src = full;
}

function modalNav(delta) {
  if (!state.filteredPhotos.length) return;
  const i = Math.max(0, Math.min(state.filteredPhotos.length - 1, state.modal.idx + delta));
  if (i === state.modal.idx) return;
  state.modal.idx = i;
  state.cursorIdx = i;
  state.modal.compare = false;
  renderModal();
  scheduleViewSave();
}

// What C compares a photo with in the viewer: an HDR merge with its 0 EV
// frame, an edited photo with itself before the edit. null when there is
// nothing to compare, the photo on screen being the original.
function compareKind(photo) {
  if (photo.type === "hdr" && photo.base) return "hdr";
  return photo.edited_at ? "edit" : null;
}

function toggleCompare() {
  const photo = state.filteredPhotos[state.modal.idx];
  if (!photo || !compareKind(photo)) return;
  state.modal.compare = !state.modal.compare;
  renderModal();
}

// C as the editor has it, held to look; a tap leaves the original up until
// the next press, which is how the HDR toggle has always worked.
const MODAL_COMPARE_HOLD_MS = 300;
let modalComparePressed = null;

function modalComparePress() {
  const photo = state.filteredPhotos[state.modal.idx];
  if (!photo) return;
  if (!compareKind(photo)) { showModalHud(tr("Not edited: this is the original"), 1400); return; }
  if (state.modal.compare) { modalComparePressed = null; toggleCompare(); return; }
  modalComparePressed = performance.now();
  toggleCompare();
}

function modalCompareRelease() {
  if (modalComparePressed === null) return;
  const held = performance.now() - modalComparePressed;
  modalComparePressed = null;
  if (!state.modal.compare) return;   // moved to another photo meanwhile
  if (held >= MODAL_COMPARE_HOLD_MS) toggleCompare();
  else showModalHud(tr("Original: C again to go back"), 1600);
}

// The photo before its edit, fetched once per photo as a blob: the edited
// render is sent no-store, so swapping the <img> back and forth would render
// it again each time. It is laid over the wrap instead, leaving the edited
// photo, its zoom and its scroll where they were.
const modalOrig = { rel: null, edge: null, url: null, urlRel: null, seq: 0 };

// A RAW is rendered for the original too, at the screen's size until it is
// zoomed into; any other file comes whole, at whatever edge is asked for.
function modalOriginalEdge(photo) {
  return photo.type === "raw" && state.modal.zoom ? 0 : screenEdge();
}

async function loadModalOriginal(photo) {
  const rel = photo.rel_path, edge = modalOriginalEdge(photo);
  if (modalOrig.rel === rel && (modalOrig.edge === edge || modalOrig.edge === 0)) return;
  const seq = ++modalOrig.seq;
  modalOrig.rel = rel;
  modalOrig.edge = edge;
  const res = await fetch("/img/" + enc(rel) + `?original=1&edge=${edge}`);
  if (seq !== modalOrig.seq) return;
  if (!res.ok) {
    modalOrig.rel = null;
    showModalHud(tr`The original could not be loaded: ${res.status}`, 2400);
    return;
  }
  const blob = await res.blob();
  if (seq !== modalOrig.seq) return;
  if (modalOrig.url) URL.revokeObjectURL(modalOrig.url);
  modalOrig.url = URL.createObjectURL(blob);
  modalOrig.urlRel = rel;
  syncModalOriginal();
}

function dropModalOriginal() {
  modalOrig.seq++;
  if (modalOrig.url) URL.revokeObjectURL(modalOrig.url);
  Object.assign(modalOrig, { rel: null, edge: null, url: null, urlRel: null });
  $("#modal-original img").removeAttribute("src");
  $("#modal-original").classList.add("hidden");
}

// Fitted, the original fills the window whole, as the editor shows it. Zoomed,
// it is drawn at the edited photo's scale with the crop lined up on the edited
// frame, so the same detail is under the same spot. The crop is of the
// straightened frame, so a tilt, lens or perspective edit makes that only
// close.
const LOADING_ORIGINAL = tr("Loading the original…");

function syncModalOriginal() {
  const view = $("#modal-original"), oimg = view.firstElementChild;
  const photo = state.modal.open ? state.filteredPhotos[state.modal.idx] : null;
  const on = !!photo && state.modal.compare && compareKind(photo) === "edit";
  if (on) loadModalOriginal(photo);
  const ready = on && modalOrig.urlRel === photo.rel_path;
  const note = $("#modal-loading");
  if (on && !ready) {
    note.textContent = LOADING_ORIGINAL;
    note.classList.remove("hidden", "error");
  } else if (note.textContent === LOADING_ORIGINAL) {
    note.classList.add("hidden");
  }
  view.classList.toggle("hidden", !ready);
  if (!ready) return;
  if (oimg.getAttribute("src") !== modalOrig.url) {
    oimg.onload = syncModalOriginal;
    oimg.src = modalOrig.url;
  }
  const z = state.modal.zoom;
  view.classList.toggle("zoomed", !!z);
  if (!z) { oimg.style.cssText = ""; return; }
  const img = $("#modal-image"), wrap = $("#modal-image-wrap");
  if (!oimg.naturalWidth || !img.offsetWidth) return;
  const c = photo.edit?.crop || { x: 0, y: 0, w: 1, h: 1 };
  const w = img.offsetWidth / c.w, h = w * oimg.naturalHeight / oimg.naturalWidth;
  oimg.style.width = `${w}px`;
  oimg.style.height = `${h}px`;
  oimg.style.left = `${img.offsetLeft - wrap.scrollLeft - c.x * w}px`;
  oimg.style.top = `${img.offsetTop - wrap.scrollTop - c.y * h}px`;
}

// ---------- keyboard ----------
// The decision a key stands for: null clears it, undefined is not a decision key.
function decisionForKey(k) {
  if (k === "r" || k === "R") return "reject";
  if (k === "v" || k === "V") return "review";
  if (k === "p" || k === "P" || k === "a" || k === "A") return "pick";
  if (k === "u" || k === "U") return null;
  return undefined;
}

// Tab goes round inside the dialog on top. Without this the focus walks on
// through the page behind it, where nothing shows that it has it.
const FOCUSABLE = "a[href], button, input, select, textarea, summary, [tabindex]:not([tabindex='-1'])";

function tabInDialog(e) {
  const height = (d) => Number(getComputedStyle(d).zIndex) || 0;
  const top = [...$$(".scrim:not(.hidden)")].reduce((a, b) => (a && height(a) > height(b) ? a : b), null);
  if (!top) return false;
  const stops = [...top.querySelectorAll(FOCUSABLE)].filter((el) => !el.disabled && el.getClientRects().length);
  const at = stops.indexOf(document.activeElement);
  const leaving = e.shiftKey ? at <= 0 : at < 0 || at === stops.length - 1;
  if (leaving && stops.length) {
    e.preventDefault();
    stops[e.shiftKey ? stops.length - 1 : 0].focus();
  }
  return true;
}

function bindKeys() {
  document.addEventListener("keydown", async (e) => {
    // A tour owns the keyboard while it is up: arrows and Enter walk it, Esc
    // leaves, and nothing reaches the photos underneath.
    if (tourState.name) {
      if (e.key === "Escape") endTour();
      else if (e.key === "ArrowRight" || e.key === "Enter") tourStep(1);
      else if (e.key === "ArrowLeft") tourStep(-1);
      e.preventDefault();
      return;
    }
    // A question on screen comes first, as it sits above everything,
    // Preferences included: one asked from there was left unanswered while Esc
    // closed Preferences behind it.
    if (!$("#choice-modal").classList.contains("hidden")) { choiceKey(e); return; }
    if (e.key === "Tab" && !e.metaKey && !e.ctrlKey && !e.altKey && tabInDialog(e)) return;
    // Saving a preset: Esc backs out; typing its name must not reach the editor.
    if (!$("#preset-save-modal").classList.contains("hidden")) {
      if (e.key === "Escape") { $("#preset-save-modal").classList.add("hidden"); e.preventDefault(); }
      return;
    }
    // The preset or guide list closes on Esc before anything behind it backs out.
    if (e.key === "Escape" && presetPanelOpen()) { openPresetPanel(false); e.preventDefault(); return; }
    if (e.key === "Escape" && guidePanelOpen()) { openGuidePanel(false); e.preventDefault(); return; }
    // Version and updates: Esc closes it, and no key reaches the photos behind.
    if (aboutOpen()) {
      if (e.key === "Escape") { closeAbout(); e.preventDefault(); }
      return;
    }
    // A model's download dialog: Esc backs out (and stops a download).
    if (!$("#model-modal").classList.contains("hidden")) {
      if (e.key === "Escape") { modelCancel(); e.preventDefault(); }
      return;
    }
    // Preferences: ⌘, or Ctrl+, as everywhere; Esc closes; nothing else gets
    // through to the photos behind.
    if ((e.metaKey || e.ctrlKey) && e.key === ",") { e.preventDefault(); openPrefs(); return; }
    if (prefsOpen()) {
      if (e.key === "Escape") { closePrefs(); e.preventDefault(); }
      return;
    }
    // The shortcut sheet: ? opens it where you are and ? or Esc closes it;
    // nothing reaches the photos underneath while it is up.
    if (!$("#keys-sheet").classList.contains("hidden")) {
      if (e.key === "Escape" || e.key === "?") closeKeysSheet();
      e.preventDefault();
      return;
    }
    if (e.key === "?" && !(e.target && /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName))
        && document.body.classList.contains("landing-mode") === false) {
      e.preventDefault();
      openKeysSheet(keyContext());
      return;
    }
    // In the editor, ⌘Z / Ctrl+Z steps back through the edit and ⇧⌘Z or Ctrl+Y
    // forward. A text field keeps the keys for its own undo.
    if ((e.metaKey || e.ctrlKey) && !e.altKey
        && !$("#edit-modal").classList.contains("hidden")) {
      const t = e.target || {};
      const tag = (t.tagName || "").toLowerCase();
      const typing = tag === "textarea" || t.isContentEditable || (tag === "input"
        && !["checkbox", "radio", "range", "button", "submit", "color"].includes((t.type || "").toLowerCase()));
      const key = (e.key || "").toLowerCase();
      if (!typing && (key === "z" || key === "y")) {
        e.preventDefault();
        if (key === "y" || e.shiftKey) editRedo(); else editUndo();
        return;
      }
    }
    // ⌘Z (or Ctrl+Z) undoes the last bulk change, a decision or an edit.
    if ((e.metaKey || e.ctrlKey) && !e.altKey && !e.shiftKey
        && (e.key === "z" || e.key === "Z")) {
      if (undoToast.undo) {
        e.preventDefault();
        performUndo();
        return;
      }
    }
    // ⌘A / Ctrl+A goes on, as a key of its own that only the grid answers;
    // as a plain "a" it would pick the photo in the viewer.
    const selectAll = (e.metaKey || e.ctrlKey) && !e.altKey && !e.shiftKey
      && (e.key === "a" || e.key === "A");
    if ((e.metaKey || e.ctrlKey || e.altKey) && !selectAll) return;
    const k = selectAll ? SELECT_ALL_KEY : e.key;

    // A text field owns its letters. Without this a filter box cannot be typed
    // into at all, because "a" is pick and "r" is reject, which is exactly what
    // happened to the class filter in the re-score dialog. Checkboxes, radios and
    // sliders are deliberately not counted: clicking one should not swallow the
    // grid shortcuts afterwards. Escape always gets through, so a dialog can
    // still be dismissed from inside its own input.
    const el = e.target || {};
    const tag = (el.tagName || "").toLowerCase();
    const type = (el.type || "").toLowerCase();
    const textEntry = el.isContentEditable || tag === "textarea"
      || (tag === "input"
          && !["checkbox", "radio", "range", "button", "submit", "color"].includes(type));
    if (textEntry && k !== "Escape") return;
    if (k === "Escape" && closeMenus()) { e.preventDefault(); return; }

    // The projects explainer; Esc only.
    if (!$("#explainer-modal").classList.contains("hidden")) {
      if (k === "Escape") { closeExplainer(); e.preventDefault(); }
      return;
    }

    // Export picks; Esc only, or R/V/A would decide photos behind the dialog.
    if (!$("#export-modal").classList.contains("hidden")) {
      if (k === "Escape") { closeExportModal(); e.preventDefault(); }
      return;
    }

    // The relink dialog (landing): Esc only.
    if (!$("#relink-modal").classList.contains("hidden")) {
      if (k === "Escape") { closeRelinkModal(); e.preventDefault(); }
      return;
    }

    // Deleting originals: Esc backs out a step, never stops a run.
    if (!$("#originals-modal").classList.contains("hidden")) {
      if (k === "Escape" && originals.step !== "run") { $("#originals-cancel").click(); e.preventDefault(); }
      return;
    }

    // The batch-apply dialog sits on top of everything; Esc only, which backs
    // out of the warning first and does nothing while it runs.
    if (!$("#bulk-modal").classList.contains("hidden")) {
      if (k === "Escape") { bulkBack(); e.preventDefault(); }
      return;
    }

    // Subject groups; Esc only.
    if (!$("#subject-modal").classList.contains("hidden")) {
      if (k === "Escape") { closeSubjectModal(); e.preventDefault(); }
      return;
    }

    // Folders; Esc only.
    if (!$("#folders-modal").classList.contains("hidden")) {
      if (k === "Escape") { closeFoldersModal(); e.preventDefault(); }
      return;
    }

    // The re-score dialog owns its class filter; Esc only.
    if (!$("#rescore-modal").classList.contains("hidden")) {
      if (k === "Escape") { closeRescoreModal(); e.preventDefault(); }
      return;
    }

    // Clustering settings; Esc only.
    if (!$("#cluster-modal").classList.contains("hidden")) {
      if (k === "Escape") { closeClusterModal(); e.preventDefault(); }
      return;
    }

    // The editor swallows grid/decision shortcuts while open (its sliders and
    // preset input own their own keys); only a few navigation keys pass through.
    if (!$("#edit-modal").classList.contains("hidden")) {
      const tag = (e.target.tagName || "").toLowerCase();
      const typing = tag === "input" || tag === "select" || tag === "textarea";
      if (k === "Escape") {
        // Esc backs out one level: armed tool, then a part back to its mask's
        // own shape, then mask selection, then modal.
        if (editSession.tool) setEditTool(null);
        else if (editingLayer() && editSession.activePart >= 0) selectPart(-1, { backOut: true });
        else if (editingLayer()) selectMask(-1);
        else leaveEditor("close");
        e.preventDefault(); return;
      }
      if (typing) return;  // let focused sliders / preset picker keep arrows etc.
      if (k === "ArrowLeft") { editNav(-1); e.preventDefault(); return; }
      if (k === "ArrowRight") { editNav(+1); e.preventDefault(); return; }
      if ((k === "c" || k === "C") && !e.repeat) { editCompareOn(); e.preventDefault(); return; }
      if (k === "Enter") { saveEdit(); e.preventDefault(); return; }
      // Layers: O, D, R, G and B add a shape to the selected one, as the buttons do
      // (and to a new layer while the whole photo is selected).
      if (k === "n" || k === "N") { addLayer(); e.preventDefault(); return; }
      if (k === "l" || k === "L") { likeLastPhoto(); e.preventDefault(); return; }
      const kind = { o: "object", d: "depth", r: "radial", g: "linear", b: "brush" }[k.toLowerCase()];
      if (kind) {
        if (editSession.tab !== "adjust") setEditTab("adjust");
        addShape(kind, $("#mask-part-op").value);
        e.preventDefault(); return;
      }
      if (k === "\\") {
        editSession.tintLent = false;
        showTint(!editSession.showMask);
        e.preventDefault(); return;
      }
      if (k === "|") {
        // One key for every mark on the photo: any up hides them all.
        const show = !(editSession.showRepairs || editSession.showFaces);
        $("#repair-show").checked = editSession.showRepairs = show;
        $("#portrait-show").checked = editSession.showFaces = show;
        drawOverlay(); e.preventDefault(); return;
      }
      if ((k === "Delete" || k === "Backspace") && editingLayer()) {
        // The selected shape; the layer goes with its last one.
        deleteShape(editSession.activePart);
        e.preventDefault(); return;
      }
      if (k === "[" || k === "]") { nudgeBrushSize(k === "[" ? -8 : 8); e.preventDefault(); return; }
      if (k === "f" || k === "F") {
        setZoom(isZoomed() ? 0 : 1, isZoomed() ? null : { x: 0.5, y: 0.5 });
        e.preventDefault(); return;
      }
      return;
    }

    // The HDR look tuner swallows shortcuts (its sliders use arrows); Esc only.
    if (!$("#hdr-look-modal").classList.contains("hidden")) {
      if (k === "Escape") { closeLookModal(); e.preventDefault(); }
      return;
    }
    // The HDR modal swallows grid/photo shortcuts; only Esc closes it.
    if (!$("#hdr-modal").classList.contains("hidden")) {
      if (k === "Escape") { closeHdrModal(); e.preventDefault(); }
      return;
    }

    if (compareOpen()) {
      const n = compare.photos.length;
      if (k === "Escape") { closeCompare(); e.preventDefault(); return; }
      if (k === "Tab") { setCompareActive((compare.active + (e.shiftKey ? n - 1 : 1)) % n); e.preventDefault(); return; }
      if (k === "ArrowRight" || k === "ArrowLeft") { compareStep(k === "ArrowRight" ? 1 : -1); e.preventDefault(); return; }
      if (k === "z" || k === "Z" || k === "f" || k === "F") { compareToggleZoom(); e.preventDefault(); return; }
      if (k === "e" || k === "E") {
        const at = state.filteredPhotos.indexOf(compare.photos[compare.active]);
        if (at >= 0) { closeCompare(); openEditModal(at); }
        e.preventDefault(); return;
      }
      const mark = markForKey(k, compare.photos[compare.active]);
      if (mark) { compareMark(mark); e.preventDefault(); return; }
      const decision = decisionForKey(k);
      if (decision !== undefined) { compareDecide(decision); e.preventDefault(); }
      return;
    }

    if (state.modal.open) {
      if (k === "Escape") { if (levelTool.on) setLevelTool(false); else closeModal(); e.preventDefault(); return; }
      if (k === "s" || k === "S") { setLevelTool(!levelTool.on); e.preventDefault(); return; }
      if (k === "ArrowRight" || k === " ") { modalNav(+1); e.preventDefault(); return; }
      if (k === "ArrowLeft") { modalNav(-1); e.preventDefault(); return; }
      if (k === "f" || k === "F" || k === "z" || k === "Z") { toggleModalZoom(); e.preventDefault(); return; }
      if (k === "+" || k === "=") { zoomModalBy(MODAL_ZOOM_STEP); e.preventDefault(); return; }
      if (k === "-" || k === "_") { zoomModalBy(1 / MODAL_ZOOM_STEP); e.preventDefault(); return; }
      if (k === "Tab") { toggleViewerBars(); e.preventDefault(); return; }
      if (k === "c" || k === "C") { if (!e.repeat) modalComparePress(); e.preventDefault(); return; }
      if (k === "b" || k === "B") { toggleBoxes(); e.preventDefault(); return; }
      if (k === "k" || k === "K") { togglePeak(); e.preventDefault(); return; }
      if (k === "l" || k === "L") { toggleLoupe(); e.preventDefault(); return; }
      if (k === "e" || k === "E") {
        const i = state.modal.idx; closeModal(); openEditModal(i); e.preventDefault(); return;
      }
      if (quickKey(k)) { e.preventDefault(); return; }
      const mark = markForKey(k, state.filteredPhotos[state.modal.idx]);
      if (mark) { e.preventDefault(); markAt(state.modal.idx, mark); return; }
      const decision = decisionForKey(k);
      if (decision === undefined) return;
      e.preventDefault();
      decideAt(state.modal.idx, decision, { advance: true });
      return;
    }

    // grid mode
    if (!state.filteredPhotos.length) return;
    const layout = gridShape();
    const cols = layout.cols;
    const i = state.cursorIdx;

    const total = state.filteredPhotos.length;

    if (k === "ArrowRight") {
      if (i + 1 < total) focusAt(i + 1);
      e.preventDefault(); return;
    }
    if (k === "ArrowLeft") {
      if (i - 1 >= 0) focusAt(i - 1);
      e.preventDefault(); return;
    }
    if (k === "ArrowDown") { focusAt(Math.min(total - 1, i + cols)); e.preventDefault(); return; }
    if (k === "ArrowUp") { focusAt(Math.max(0, i - cols)); e.preventDefault(); return; }
    if (k === "PageDown" || k === "]") { gotoPage(+1); e.preventDefault(); return; }
    if (k === "PageUp" || k === "[") { gotoPage(-1); e.preventDefault(); return; }
    if (k === "Enter") { openModal(i); e.preventDefault(); return; }
    if (k === "e" || k === "E") { openEditModal(state.cursorIdx); e.preventDefault(); return; }
    if (k === "b" || k === "B") { toggleBoxes(); e.preventDefault(); return; }
    if (k === "k" || k === "K") { togglePeak(); e.preventDefault(); return; }
    if (k === "i" || k === "I") { toggleInspector(); e.preventDefault(); return; }
    if (k === "c" || k === "C") { openCompare(); e.preventDefault(); return; }
    if (k === "x" || k === "X") { toggleSelect(state.cursorIdx, e.shiftKey); e.preventDefault(); return; }
    if (quickKey(k)) { e.preventDefault(); return; }
    if (k === SELECT_ALL_KEY) { selectAllShown(); e.preventDefault(); return; }
    if ((k === "d" || k === "D") && state.selection.size) {
      downloadSelection(); e.preventDefault(); return;
    }
    if (k === "Escape") { if (state.selection.size) { clearSelection(); e.preventDefault(); } return; }

    const mark = markForKey(k, state.filteredPhotos[i]);
    if (mark) { e.preventDefault(); markAt(i, mark); return; }
    const decision = decisionForKey(k);
    if (decision !== undefined) {
      e.preventDefault();
      if (state.selection.size) decideSelection(decision);
      else decideAt(i, decision, { advance: true });
    }
  });

  // Release hold-to-compare in the editor and the viewer.
  document.addEventListener("keyup", (e) => {
    if (e.key !== "c" && e.key !== "C") return;
    if (!$("#edit-modal").classList.contains("hidden")) editCompareOff();
    else if (state.modal.open) modalCompareRelease();
  });
}

// Back to the projects, or on to another one (`next`, a project folder). The
// page reloads between the two, so nothing of this project is carried into
// the next; the one to open is handed over in sessionStorage.
async function leaveProject(next) {
  if (document.body.classList.contains("landing-mode")) {
    if (next) openProjectByDir(next);
    return;
  }
  if (!$("#edit-modal").classList.contains("hidden") && !(await leaveEditor("close"))) return;
  await decisionSaves;
  await flushViewSave();
  const res = await fetch("/api/close", { method: "POST" });
  if (res.status === 409) {
    const err = await res.json();
    const said = trs(err.detail), what = said.charAt(0).toUpperCase() + said.slice(1);
    tell(tr("This project is still busy"), tr`${what}. Let it finish, or stop it, before leaving.`);
    return;
  }
  if (!res.ok) { tell(tr("The project did not close"), tr`The app answered with an error (${res.status}).`); return; }
  if (next) sessionStorage.setItem("pcls.openNext", next);
  location.reload();
}

// ---------- inspector ----------
// The highlighted photo in detail, beside the grid. The histogram is worked
// out here from the thumbnail the grid already loaded: a 256-bin count of the
// three channels, drawn as three overlapping areas.
const histCache = new Map();   // thumb URL -> {r, g, b} bins

function inspectorOn() {
  try { return localStorage.getItem("pcls.inspector") !== "0"; } catch { return true; }
}

function toggleInspector() {
  const on = !inspectorOn();
  try { localStorage.setItem("pcls.inspector", on ? "1" : "0"); } catch { /* private */ }
  document.body.classList.toggle("inspector-off", !on);
  $("#inspector-btn").classList.toggle("active", on);
  renderInspector();
}

function histogramOf(url) {
  if (histCache.has(url)) return Promise.resolve(histCache.get(url));
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      const w = 256, h = Math.max(1, Math.round(256 * img.naturalHeight / img.naturalWidth));
      const c = document.createElement("canvas");
      c.width = w; c.height = h;
      const g = c.getContext("2d", { willReadFrequently: true });
      g.drawImage(img, 0, 0, w, h);
      const px = g.getImageData(0, 0, w, h).data;
      const bins = { r: new Uint32Array(256), g: new Uint32Array(256), b: new Uint32Array(256) };
      for (let i = 0; i < px.length; i += 4) { bins.r[px[i]]++; bins.g[px[i + 1]]++; bins.b[px[i + 2]]++; }
      if (histCache.size > 400) histCache.clear();
      histCache.set(url, bins);
      resolve(bins);
    };
    img.onerror = () => resolve(null);
    img.src = url;
  });
}

function drawHistogram(bins) {
  const cv = $("#insp-histogram"), g = cv.getContext("2d"), dx = cv.width / 255;
  g.clearRect(0, 0, cv.width, cv.height);
  if (!bins) return;
  // Scaled to the tallest bin short of the extremes, so a clipped white sky
  // does not flatten everything else into the floor.
  let top = 1;
  for (const ch of ["r", "g", "b"]) for (let i = 1; i < 255; i++) top = Math.max(top, bins[ch][i]);
  g.globalCompositeOperation = "lighter";
  // Together the three add up to a grey, so only a cast has a colour.
  for (const [ch, col] of [["r", "rgb(150,50,46)"], ["g", "rgb(36,118,56)"], ["b", "rgb(44,62,128)"]]) {
    g.fillStyle = col;
    g.beginPath();
    g.moveTo(0, cv.height);
    for (let i = 0; i < 256; i++) g.lineTo(i * dx, cv.height - Math.min(1, bins[ch][i] / top) * cv.height);
    g.lineTo(cv.width, cv.height);
    g.closePath();
    g.fill();
  }
  g.globalCompositeOperation = "source-over";
}

// A RAW scored before the app read its lens from the maker's own tags has none in
// its shooting info: asked for once, when the photo is first shown.
const lensAsked = new Set();
async function nameLens(photo, shown) {
  if (photo.type !== "raw" || !photo.exif || photo.exif.lens || lensAsked.has(photo.rel_path)
      || state.missing.has(photo.rel_path)) return;
  lensAsked.add(photo.rel_path);
  const res = await fetch(`/api/lens?rel_path=${encodeURIComponent(photo.rel_path)}`);
  if (!res.ok) throw new Error(`lens info failed: ${res.status}`);
  const { name } = await res.json();
  if (!name) return;
  photo.exif.lens = name;
  shown();
}

// Reject, Review and Pick for one photo: what was decided is filled, and while
// nothing is, what the app suggests has its colour.
function markDecision(sel, p) {
  $$(`${sel} .btn-decision`).forEach((b) => {
    b.classList.toggle("active", b.dataset.decision === p.decision);
    b.classList.toggle("suggested", !p.decision && b.dataset.decision === p.auto_suggestion);
  });
}

function renderInspector() {
  if (!inspectorOn() || !$("#inspector").offsetParent) return;
  const p = state.filteredPhotos[state.cursorIdx];
  $("#inspector").classList.toggle("empty", !p);
  if (!p) return;
  const url = thumbUrl(p);
  histogramOf(url).then((bins) => {
    if (state.filteredPhotos[state.cursorIdx] === p) drawHistogram(bins);
  });
  $("#insp-name").textContent = basename(p.rel_path);
  $("#insp-name").title = p.rel_path;
  const ex = p.exif || {};
  $("#insp-when").textContent = [ex.captured_at ? ex.captured_at.replace(/^(\d{4}):(\d\d):(\d\d)/, "$1-$2-$3") : "",
    p.edit ? tr("Edited") : ""].filter(Boolean).join("  ·  ");
  $("#insp-exposure").innerHTML = [ex.shutter, ex.aperture, ex.iso_text, ex.focal].filter(Boolean)
    .map((v) => `<span>${escapeHtml(v)}</span>`).join("");
  const hint = $("#insp-suggestion");
  hint.closest(".insp-section").classList.toggle("hidden", !p.auto_suggestion);
  hint.className = p.auto_suggestion || "";
  hint.textContent = p.auto_suggestion ? AUTO_LABEL[p.auto_suggestion].toLowerCase() : "";
  // The number the suggestion comes from goes last, for whoever wants it.
  $("#insp-reasons").innerHTML = [...explainScores(p),
    p.scores?.badness != null ? tr`Badness ${p.scores.badness.toFixed(2)}, lower is better` : ""]
    .filter(Boolean).map((r) => `<li>${escapeHtml(r)}</li>`).join("");
  markDecision("#insp-decide", p);
  $("#insp-edit").textContent = p.edit ? tr("Open the edit") : tr("Edit");
  $("#insp-stars").innerHTML = starsHtml(p.rating, "stars clickable");
  $$("#insp-marks .label-chip").forEach((c) => c.classList.toggle("active", c.dataset.label === p.label));
  const faces = (p.faces || []).map((f, fi) => ({ f, fi, person: f.person_id ? state.peopleById.get(f.person_id) : null }))
    .filter(({ person }) => !(person && person.excluded));
  $("#insp-faces-section").classList.toggle("hidden", !faces.length);
  // One or two to a row is wider than the usual crop is.
  const detail = uiSize("inspFaces") === "s" ? "" : "&detail=1";
  $("#insp-faces").innerHTML = faces.map(({ f, fi, person }) => {
    const shut = eyesShut(p, f);
    return `<figure class="${shut ? "shut" : ""}"${shut ? ` title="${tr("Eyes shut, or looking down")}"` : ""}>`
      + `<img loading="lazy" alt="" src="/face/${enc(p.rel_path)}?idx=${fi}${detail}" />`
      + `<figcaption>${[person ? escapeHtml(trs(person.label)) : "", shut ? tr("eyes shut?") : ""].filter(Boolean).join(" · ")}</figcaption></figure>`;
  }).join("");
  const px = pixelSize(p);
  const rows = [[tr("Camera"), ex.camera], [tr("Lens"), ex.lens], [tr("Focal"), ex.focal], [tr("Aperture"), ex.aperture],
    [tr("Shutter"), ex.shutter], ["ISO", ex.iso_text], [tr("Size"), px ? `${px.w} × ${px.h}` : ""]];
  $("#insp-exif").innerHTML = rows.filter(([, v]) => v).map(([k, v]) => `<dt>${k}</dt><dd>${escapeHtml(v)}</dd>`).join("");
  renderQuickEdit();
}

function bindInspector() {
  document.body.classList.toggle("inspector-off", !inspectorOn());
  $("#inspector-btn").classList.toggle("active", inspectorOn());
  $("#inspector-btn").addEventListener("click", toggleInspector);
  $$("#insp-decide .btn-decision").forEach((b) => b.addEventListener("click", () => {
    const p = state.filteredPhotos[state.cursorIdx];
    if (p) decideAt(state.cursorIdx, p.decision === b.dataset.decision ? null : b.dataset.decision);
  }));
  $("#insp-edit").addEventListener("click", () => openEditModal(state.cursorIdx));
  bindQuickEdit();
  $$("#insp-marks .label-chip").forEach((c) => c.addEventListener("click", () => {
    const p = state.filteredPhotos[state.cursorIdx];
    if (p) markAt(state.cursorIdx, { label: p.label === c.dataset.label ? "" : c.dataset.label });
  }));
  // A star clicked sets that many; the star already set clears them.
  const starClicks = (el, idx) => el.addEventListener("click", (e) => {
    const star = e.target.closest("[data-star]");
    const i = idx();
    const p = state.filteredPhotos[i];
    if (!star || !p) return;
    const n = Number(star.dataset.star);
    markAt(i, { rating: (p.rating || 0) === n ? 0 : n });
  });
  starClicks($("#insp-stars"), () => state.cursorIdx);
  starClicks($("#modal-marks"), () => state.modal.idx);
  // Filters on stars and labels
  for (const [sel, key, parse] of [["#rating-filter", "minRating", Number], ["#label-filter", "labelFilter", String]]) {
    $(sel).addEventListener("change", (e) => {
      state[key] = parse(e.target.value);
      state.cursorIdx = 0;
      recomputeFilter();
      $("#grid").scrollTop = 0;
      showCursor();
      e.target.blur();   // so the next key goes to the photos, not the menu
    });
  }
}

// ---------- quick edit ----------
// Lightroom's Quick Develop, beside the grid: a step moves each photo's own
// value, on the selection when there is one (as the decision keys do), else on
// the highlighted photo; in the viewer, on the photo shown. Its steps are
// Lightroom's: a third of a stop and a stop for Exposure, 5 and 20 for the
// rest. Clicking a name sets it back to 0. Steps in a row on the same photos
// are one change for Undo, which puts back the edits from before the first.
const QUICK_ROWS = [
  { k: "exposure", label: tr("Exposure"), small: 1 / 3, big: 1, says: [tr("a third of a stop"), tr("a stop")] },
  { k: "contrast", label: tr("Contrast") },
  { k: "highlights", label: tr("Highlights") },
  { k: "shadows", label: tr("Shadows") },
  { k: "whites", label: tr("Whites") },
  { k: "blacks", label: tr("Blacks") },
  // Levels. A clip is in 8-bit levels, so its steps are smaller: 2 and 10.
  { k: "black_point", label: tr("Black point"), small: 2, big: 10 },
  { k: "white_point", label: tr("White point"), small: 2, big: 10 },
  { k: "gamma", label: tr("Gamma") },
  { k: "temp", label: tr("Temperature") },
  { k: "tint", label: tr("Tint") },
  { k: "clarity", label: tr("Clarity") },
  { k: "vibrance", label: tr("Vibrance") },
  { k: "saturation", label: tr("Saturation") },
  { k: "clean", label: tr("Clean") },
  // The editor's own steps for its Straighten slider: 0.1 a key, 1 with Shift.
  { k: "tilt", label: tr("Straighten"), small: 0.1, big: 1, says: ["0.1°", "1°"] },
].map((r) => ({ small: 5, big: 20, says: [String(r.small || 5), String(r.big || 20)], ...r }));
const QUICK_BY_KEY = Object.fromEntries(QUICK_ROWS.map((r) => [r.k, r]));

function quickFormat(k, v) {
  const sign = v > 0 ? "+" : "";
  if (k === "exposure") return `${sign}${v.toFixed(2)}`;
  if (k === "tilt") return `${sign}${v.toFixed(1)}°`;
  return `${sign}${Math.round(v)}`;
}

// What a step acts on: in the viewer the photo shown, else the selection, else
// the highlighted photo.
function quickTargets() {
  if (state.modal.open) {
    const p = state.filteredPhotos[state.modal.idx];
    return p ? [p] : [];
  }
  if (state.selection.size) return state.photos.filter((p) => state.selection.has(p.rel_path));
  const p = state.filteredPhotos[state.cursorIdx];
  return p ? [p] : [];
}

// The curve in Quick edit: the first target's master curve and levels, drawn
// as the editor draws them. A drag sets them, the same on every target, as it
// goes (the queue sends what it has each time the last one lands); only what
// was moved is sent, so moving a triangle leaves each photo's own curve.
const quickCurve = { widget: null, edit: null, loaded: null };

function quickCurveOf(p) {
  const e = p.edit || {};
  return { curve: (e.curve || CURVE_IDENTITY).map((q) => q.slice()),
           black_point: e.black_point || 0, white_point: e.white_point || 0, gamma: e.gamma || 0 };
}

function quickCurveInit() {
  const cv = $("#insp-quick-curve");
  quickCurve.widget = makeCurve(cv, {
    edit: () => quickCurve.edit,
    channel: () => "curve",
    colour: () => CURVE_CHANNELS[0].tint,
    faint: () => [],
    change() {
      const now = quickCurve.edit, was = quickCurve.loaded, to = {};
      for (const k of LEVELS_KEYS) {
        if (now[k] !== was[k]) to[k] = now[k];
        const el = $(`#insp-quick-rows [data-quick="${k}"] .quick-val`);
        if (el) { el.textContent = quickFormat(k, now[k]); el.classList.toggle("zero", now[k] === 0); }
      }
      const change = { to };
      if (canonCurve(now.curve) !== canonCurve(was.curve)) change.curve = now.curve.map((q) => q.slice());
      if (Object.keys(to).length || change.curve) quickEdit(change);
    },
  });
}

function renderQuickCurve(photos) {
  const cv = $("#insp-quick-curve");
  cv.classList.toggle("hidden", !photos.length);
  if (!photos.length) return;
  if (!quickCurve.widget) quickCurveInit();
  // Not while it is being dragged, or answers still on their way would pull
  // it back to a step behind the hand.
  if (!quickCurve.widget.dragging() && !quickQueue.busy) {
    quickCurve.edit = quickCurveOf(photos[0]);
    quickCurve.loaded = quickCurveOf(photos[0]);
  }
  quickCurve.widget.draw();
}

function renderQuickEdit() {
  const rows = $("#insp-quick-rows");
  if (!rows) return;
  if (!rows.childElementCount) {
    rows.innerHTML = QUICK_ROWS.map((r) => {
      const [small, big] = r.says;
      return `<div class="quick-row" data-quick="${r.k}">`
        + `<button type="button" class="quick-name" data-quick-reset title="${tr`${r.label} back to
          0`}">${r.label}</button>`
        + `<button type="button" data-quick-step="${-r.big}" title="${tr`Down ${big}`}">«</button>`
        + `<button type="button" data-quick-step="${-r.small}" title="${tr`Down ${small}`}">‹</button>`
        + `<span class="quick-val"></span>`
        + `<button type="button" data-quick-step="${r.small}" title="${tr`Up ${small}`}">›</button>`
        + `<button type="button" data-quick-step="${r.big}" title="${tr`Up ${big}`}">»</button></div>`;
    }).join("");
  }
  const photos = quickTargets();
  $("#insp-quick-on").textContent = state.selection.size ? tr`on ${plural(photos.length, "selected photo")}` : tr("on this photo");
  for (const r of QUICK_ROWS) {
    const vals = photos.map((p) => (p.edit && p.edit[r.k]) || 0);
    const one = vals.every((v) => v === vals[0]);
    const el = rows.querySelector(`[data-quick="${r.k}"] .quick-val`);
    el.textContent = !vals.length ? "" : one ? quickFormat(r.k, vals[0]) : "mixed";
    el.classList.toggle("zero", one && vals[0] === 0);
  }
  renderQuickCurve(photos);
}

// Sent one at a time, in order. Steps pressed while one is on its way are
// added up into the next, so holding a key does not queue a request a repeat.
const quickQueue = { items: [], busy: false, run: null };

function quickEdit(change) {
  const photos = quickTargets();
  if (!photos.length) return;
  const rels = photos.map((p) => p.rel_path);
  const key = rels.join("\n");
  const last = quickQueue.items[quickQueue.items.length - 1];
  const steps = (c) => !c.auto && !c.level && !Object.keys(c.to || {}).length && !c.curve;
  // Values set outright (the curve's drag): the later one wins.
  const sets = (c) => !c.auto && !c.level && !Object.keys(c.by || {}).length;
  if (last && last.key === key && steps(change) && steps(last.change)) {
    for (const [k, d] of Object.entries(change.by)) last.change.by[k] = (last.change.by[k] || 0) + d;
  } else if (last && last.key === key && sets(change) && sets(last.change)) {
    Object.assign(last.change.to, change.to || {});
    if (change.curve) last.change.curve = change.curve;
  } else {
    quickQueue.items.push({ key, rels, focus: photos.length === 1 ? photos[0] : null,
                            change: { by: { ...(change.by || {}) }, to: { ...(change.to || {}) },
                                      auto: !!change.auto, level: !!change.level,
                                      ...(change.curve ? { curve: change.curve } : {}) } });
  }
  if (!quickQueue.busy) quickPump();
}

async function quickPump() {
  quickQueue.busy = true;
  while (quickQueue.items.length) {
    const item = quickQueue.items.shift();
    const { by, to, auto, level, curve } = item.change;
    // Steps that cancelled out while waiting: nothing to send.
    if (!auto && !level && !curve && !Object.keys(to).length
        && Object.values(by).every((d) => Math.abs(d) < 1e-9)) continue;
    // Auto and Level read each photo, half a second a RAW: say so meanwhile.
    if ((auto || level) && item.rels.length > 1) {
      const on = plural(item.rels.length, "photo");
      showUndoToast(auto ? tr`Auto tone on ${on}…` : tr`Levelling ${on}…`, null);
    }
    const got = await bulkPost("/api/edit/quick", { rel_paths: item.rels, ...item.change });
    if (got.error) {
      quickQueue.items = [];
      tell(tr("The quick edit failed"), got.error);
      break;
    }
    takeEdits(got.data.photos);
    quickNoteRun(item, got.data.before, got.data.levelled);
    afterQuickEdit(item.focus);
  }
  quickQueue.busy = false;
  renderQuickEdit();   // the curve takes what landed, now nothing is on its way
}

// The steps in a row on the same photos, for the message and its Undo.
function quickNoteRun(item, before, levelled) {
  let run = quickQueue.run;
  if (!run || run.key !== item.key || undoToast.undo !== run.undo) {
    run = { key: item.key, n: item.rels.length, before: new Map(), sums: {}, said: new Map() };
    run.undo = () => { quickQueue.run = null; restoreEdits([...run.before.values()]); };
    quickQueue.run = run;
  }
  for (const b of before) if (!run.before.has(b.rel_path)) run.before.set(b.rel_path, b);
  const { by, to, auto, level } = item.change;
  // One thing said about each: the last of it, put last.
  const say = (what, words) => { run.said.delete(what); run.said.set(what, words); };
  if (auto && !run.said.has("auto")) say("auto", tr("Auto tone"));
  if (level) {
    // Each level replaces the last one's word: it measures afresh.
    const got = Object.values(levelled).filter((t) => t !== null);
    const none = item.rels.length - got.length;
    say("level", item.rels.length === 1
      ? (got.length ? tr`Levelled ${quickFormat("tilt", got[0])}` : tr("Level found no lines to go by"))
      : tr`Levelled ${got.length} of ${item.rels.length}${none ? tr` (${none} with no lines to go by)` : ""}`);
  }
  for (const k of Object.keys(to)) {
    delete run.sums[k];
    // A drag sets it many times on the way: the last is what it is at.
    say(k, tr`${QUICK_BY_KEY[k].label} to ${quickFormat(k, to[k])}`);
  }
  if (item.change.curve && !run.said.has("curve")) say("curve", tr("Curve"));
  for (const [k, d] of Object.entries(by)) run.sums[k] = (run.sums[k] || 0) + d;
  const sums = Object.entries(run.sums).filter(([, d]) => Math.abs(d) > 1e-9)
    .map(([k, d]) => `${QUICK_BY_KEY[k].label} ${quickFormat(k, d)}`);
  const what = [...run.said.values(), ...sums].join(tr(", ")) || tr("No change");
  const on = run.n === 1 ? basename(item.rels[0]) : plural(run.n, "photo");
  showUndoToast(`${what} · ${on}`, run.undo);
}

// The grid, the panel and the viewer after a quick edit. The highlighted photo
// stays highlighted unless the filter has let it go (Edited, stepped back to
// nothing), as after a decision.
function afterQuickEdit(focus) {
  recomputeFilter();
  const at = focus ? state.filteredPhotos.indexOf(focus) : -1;
  if (at !== -1) state.cursorIdx = at;
  renderSidebar();
  renderMain();
  renderInspector();
  if (state.modal.open) {
    if (!state.filteredPhotos.length) { closeModal(); return; }
    state.modal.idx = state.cursorIdx;
    renderModal();
  }
}

function quickKey(k) {
  const step = { ".": 1 / 3, ",": -1 / 3, ">": 1, "<": -1 }[k];
  if (step === undefined) return false;
  quickEdit({ by: { exposure: step } });
  return true;
}

function bindQuickEdit() {
  renderQuickEdit();
  $("#insp-quick-rows").addEventListener("click", (e) => {
    const row = e.target.closest("[data-quick]");
    if (!row) return;
    const k = row.dataset.quick;
    const step = e.target.closest("[data-quick-step]");
    if (step) quickEdit({ by: { [k]: Number(step.dataset.quickStep) } });
    else if (e.target.closest("[data-quick-reset]")) quickEdit({ to: { [k]: 0 } });
  });
  $("#insp-quick-auto").addEventListener("click", () => quickEdit({ auto: true }));
  $("#insp-quick-level").addEventListener("click", () => quickEdit({ level: true }));
}

// ---------- straighten in the viewer ----------
// S, or Straighten in the bar: drag along a line in the photo that should be
// level or upright, and the photo turns by what it is off, as Lightroom's
// Straighten tool does. The angle is read on screen, where the photo is drawn
// at one scale both ways, so it is the photo's own at any zoom; and the photo
// shown is already straightened, so what is measured is what is left, and it
// is added to the Straighten it has. A line nearer upright than level is
// made upright. It stays on, for the next photo, until S or Esc.
const levelTool = { on: false, drag: null };

function setLevelTool(on) {
  levelTool.on = on;
  levelTool.drag = null;
  $("#modal-image-wrap").classList.toggle("levelling", on);
  $("#modal-level").classList.toggle("active", on);
  $("#level-line").classList.add("hidden");
  if (on) showModalHud(tr("Drag along a line that should be level or upright. S or Esc to stop"), 2600);
}

// The turn that levels a line drawn from (x0, y0) to (x1, y1), in degrees,
// positive clockwise as Straighten's is; null for a line too short to read.
function levelTurn(d) {
  const dx = d.x1 - d.x0, dy = d.y1 - d.y0;
  if (Math.hypot(dx, dy) < 12) return null;
  let a = Math.atan2(dy, dx) * 180 / Math.PI;
  if (a > 90) a -= 180; else if (a <= -90) a += 180;
  return Math.abs(a) <= 45 ? a : (a > 0 ? a - 90 : a + 90);
}

// Whether the photo on screen is the one with its edit as it now is: a line
// drawn on a render the last turn has not reached yet would be counted twice.
function viewerShowsItsEdit() {
  const img = $("#modal-image"), p = state.filteredPhotos[state.modal.idx];
  return !!p && !quickQueue.busy && !state.modal.compare
    && (img.src.endsWith(img.dataset.full) || img.src.endsWith(thumbUrl(p)));
}

function levelDown(e) {
  if (!viewerShowsItsEdit()) { showModalHud(tr("A moment: the photo is still turning"), 1200); return; }
  levelTool.drag = { x0: e.clientX, y0: e.clientY, x1: e.clientX, y1: e.clientY };
}

function levelMove(e) {
  const d = levelTool.drag;
  d.x1 = e.clientX;
  d.y1 = e.clientY;
  const svg = $("#level-line"), line = svg.querySelector("line"), text = svg.querySelector("text");
  for (const [k, v] of Object.entries({ x1: d.x0, y1: d.y0, x2: d.x1, y2: d.y1 })) line.setAttribute(k, v);
  const turn = levelTurn(d);
  text.textContent = turn === null ? "" : `${Math.abs(turn).toFixed(1)}°`;
  text.setAttribute("x", d.x1 + 10);
  text.setAttribute("y", d.y1 - 10);
  svg.classList.remove("hidden");
}

function levelUp(e) {
  const d = levelTool.drag;
  levelTool.drag = null;
  $("#level-line").classList.add("hidden");
  if (e.type === "pointercancel") return;
  const turn = levelTurn(d);
  if (turn !== null && Math.abs(turn) >= 0.05) quickEdit({ by: { tilt: turn } });
}

// ---------- compare ----------
// Two to four photos side by side, to choose between frames of a burst: the
// selection if two or more are selected, else the highlighted photo and the
// next. One pane is active; the arrows swap its photo for the one before or
// after it (skipping those already up), and the decision, star and label keys
// act on it. Z zooms every pane to 100% at the same place and panning one
// pans them all, since sharpness is what a burst differs in.
const COMPARE_MAX = 4;
const compare = { photos: [], list: [], active: 0, zoom: false, syncing: false };

function compareOpen() { return !$("#compare").classList.contains("hidden"); }

function openCompare() {
  const list = state.filteredPhotos;
  if (list.length < 2) return;
  const picked = list.filter((p) => state.selection.has(p.rel_path));
  const i = state.cursorIdx;
  compare.photos = picked.length >= 2 ? picked.slice(0, COMPARE_MAX)
    : [list[i], list[i + 1] || list[i - 1]];
  compare.list = list.slice();   // the order to step through, fixed while comparing
  compare.active = 0;
  compare.zoom = false;
  $("#compare-hint").textContent = picked.length > COMPARE_MAX
    ? tr`The first ${COMPARE_MAX} of the ${picked.length} selected` : "";
  $("#compare").classList.remove("hidden");
  buildComparePanes();
}

function closeCompare() {
  const photo = compare.photos[compare.active];
  $("#compare").classList.add("hidden");
  const at = state.filteredPhotos.indexOf(photo);
  if (at >= 0) state.cursorIdx = at;
  showCursor();
}

function buildComparePanes() {
  const wrap = $("#compare-panes");
  wrap.dataset.n = compare.photos.length;
  wrap.classList.toggle("zoomed", compare.zoom);
  wrap.innerHTML = compare.photos.map((_, i) => `<section class="cmp-pane" data-i="${i}">
      <div class="cmp-view"><img alt="" draggable="false" /></div>
      <div class="cmp-line"></div>
      <footer><span class="cmp-name"></span><span class="cmp-marks"></span><span class="cmp-why"></span><span class="cmp-decision"></span></footer>
    </section>`).join("");
  wrap.querySelectorAll(".cmp-pane").forEach((pane, i) => {
    pane.addEventListener("pointerdown", () => setCompareActive(i));
    const view = pane.querySelector(".cmp-view");
    view.addEventListener("scroll", () => syncCompareScroll(view));
    bindComparePan(view);
    loadComparePhoto(i);
  });
  renderCompare();
}

// The thumbnail at once, the full image when it arrives, as in the viewer.
function loadComparePhoto(i) {
  const pane = $(`#compare-panes .cmp-pane[data-i="${i}"]`);
  const photo = compare.photos[i];
  const img = pane.querySelector("img");
  pane.dataset.rel = photo.rel_path;
  img.src = thumbUrl(photo);
  const full = new Image();
  // Late, and the pane has moved on to another photo: not this one's to show.
  full.onload = () => { if (pane.dataset.rel === photo.rel_path) img.src = full.src; };
  full.src = "/img/" + enc(photo.rel_path) + `?edge=${screenEdge()}`;
}

function renderCompare() {
  $$("#compare-panes .cmp-pane").forEach((pane, i) => {
    const p = compare.photos[i];
    pane.classList.toggle("active", i === compare.active);
    pane.querySelector(".cmp-name").textContent = basename(p.rel_path);
    pane.querySelector(".cmp-name").title = p.rel_path;
    pane.querySelector(".cmp-marks").innerHTML = (p.rating ? starsHtml(p.rating) : "")
      + (p.label ? `<span class="label-dot ${p.label}"></span>` : "");
    pane.querySelector(".cmp-line").className = `cmp-line ${p.decision || ""}`;
    const d = pane.querySelector(".cmp-decision");
    d.className = "cmp-decision" + (p.decision ? ` ${p.decision}` : "");
    d.textContent = p.decision ? AUTO_LABEL[p.decision] : tr("Undecided");
    pane.querySelector(".cmp-why").innerHTML = suggestionHtml(p);
  });
  $("#compare-title").textContent = tr`Comparing ${compare.photos.length} photos`;
  setBtnLabel($("#compare-zoom"), compare.zoom ? tr("Fit") : "100%");
}

function setCompareActive(i) {
  if (i === compare.active) return;
  compare.active = i;
  renderCompare();
}

function compareStep(delta) {
  const list = compare.list, shown = new Set(compare.photos);
  let j = list.indexOf(compare.photos[compare.active]) + delta;
  while (j >= 0 && j < list.length && shown.has(list[j])) j += delta;
  if (j < 0 || j >= list.length) return;
  compare.photos[compare.active] = list[j];
  loadComparePhoto(compare.active);
  renderCompare();
}

// Zoom every pane to 100% around the same point, given as a fraction of the
// photo, or back to fit.
function compareToggleZoom(fx = 0.5, fy = 0.5) {
  compare.zoom = !compare.zoom;
  $("#compare-panes").classList.toggle("zoomed", compare.zoom);
  renderCompare();
  if (!compare.zoom) return;
  requestAnimationFrame(() => {
    compare.syncing = true;
    $$("#compare-panes .cmp-view").forEach((v) => {
      v.scrollLeft = fx * v.scrollWidth - v.clientWidth / 2;
      v.scrollTop = fy * v.scrollHeight - v.clientHeight / 2;
    });
    requestAnimationFrame(() => { compare.syncing = false; });
  });
}

// Panning one pane pans the others to the same place, as a fraction of each
// photo, so frames of different sizes still line up.
function syncCompareScroll(src) {
  if (compare.syncing || !compare.zoom) return;
  compare.syncing = true;
  const fx = (src.scrollLeft + src.clientWidth / 2) / src.scrollWidth;
  const fy = (src.scrollTop + src.clientHeight / 2) / src.scrollHeight;
  $$("#compare-panes .cmp-view").forEach((v) => {
    if (v === src) return;
    v.scrollLeft = fx * v.scrollWidth - v.clientWidth / 2;
    v.scrollTop = fy * v.scrollHeight - v.clientHeight / 2;
  });
  requestAnimationFrame(() => { compare.syncing = false; });
}

// A click on a fitted photo zooms in there; on a zoomed one, a drag pans.
function bindComparePan(view) {
  let drag = null;
  view.addEventListener("pointerdown", (e) => {
    if (!compare.zoom) return;
    drag = { x: e.clientX, y: e.clientY, left: view.scrollLeft, top: view.scrollTop, moved: false };
    view.setPointerCapture(e.pointerId);
  });
  view.addEventListener("pointermove", (e) => {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true;
    view.scrollLeft = drag.left - dx;
    view.scrollTop = drag.top - dy;
  });
  view.addEventListener("pointerup", (e) => {
    const was = drag;
    drag = null;
    if (was && was.moved) return;
    const img = view.querySelector("img").getBoundingClientRect();
    const fx = Math.min(1, Math.max(0, (e.clientX - img.left) / img.width));
    const fy = Math.min(1, Math.max(0, (e.clientY - img.top) / img.height));
    compareToggleZoom(fx, fy);
  });
}

function compareDecide(decision) {
  applyDecision(compare.photos[compare.active], decision);
  afterCompareChange();
}

function compareMark(marks) {
  applyMarks(compare.photos[compare.active], marks);
  afterCompareChange();
}

// The grid behind is kept current, so closing lands on what was decided.
function afterCompareChange() {
  recomputeFilter();
  renderSidebar();
  renderMain();
  renderCompare();
}

function bindCompare() {
  $("#compare-btn").addEventListener("click", openCompare);
  $("#compare-close").addEventListener("click", closeCompare);
  $("#compare-zoom").addEventListener("click", () => compareToggleZoom());
}

// ---------- filmstrip ----------
// The photos of the list you are working through, along the bottom of the
// viewer and the editor. Built once per list and only re-marked as you move,
// so a scene of a thousand photos costs one render, not one per keypress.
function renderFilmstrip(el, current, onPick) {
  const list = state.filteredPhotos;
  const sig = `${state.selectedScene}|${state.filter}|${list.length}|${list[0]?.rel_path || ""}|${list[list.length - 1]?.rel_path || ""}`;
  if (el.dataset.sig !== sig) {
    el.dataset.sig = sig;
    el.innerHTML = list.map((p, i) =>
      `<button type="button" class="film-cell" data-i="${i}" title="${escapeAttr(basename(p.rel_path))}">`
      + `<img loading="lazy" alt="" src="${thumbUrl(p)}" /></button>`).join("");
  }
  el.onclick = (e) => {
    const cell = e.target.closest(".film-cell");
    if (cell) onPick(Number(cell.dataset.i));
  };
  el.querySelectorAll(".film-cell").forEach((cell, i) => {
    const p = list[i];
    cell.className = "film-cell" + (i === current ? " current" : "") + (p.decision ? ` d-${p.decision}` : "")
      + (p.label ? ` l-${p.label}` : "");
    const img = cell.firstElementChild, src = thumbUrl(p);
    if (!img.src.endsWith(src)) img.src = src;   // an edit saved since
  });
  el.querySelector(".film-cell.current")?.scrollIntoView({ block: "nearest", inline: "center" });
}

// ---------- the top bar ----------
// Which tab is lit follows what is on screen, watched rather than set from
// every place that opens or closes a view.
function currentModule() {
  if (document.body.classList.contains("landing-mode")) return "projects";
  return $("#edit-modal").classList.contains("hidden") ? "cull" : "edit";
}

function syncTopbar() {
  const mod = currentModule();
  const open = mod !== "projects";
  $$("#topbar .tb-tabs button").forEach((b) => {
    b.classList.toggle("active", b.dataset.module === mod);
    b.setAttribute("aria-selected", b.dataset.module === mod ? "true" : "false");
  });
  $("#tab-cull").disabled = !open;
  $("#tab-edit").disabled = !open || !state.filteredPhotos.length;
  $("#project-switcher").classList.toggle("hidden", !open);
  $("#export-picks-btn").classList.toggle("hidden", !open);
  $("#tour-main-btn").classList.toggle("hidden", !open);
}

async function goToModule(mod) {
  const now = currentModule();
  if (mod === now) return;
  if (mod === "projects") { leaveProject(null); return; }
  if (mod === "cull") {
    if (now === "edit") await leaveEditor("close");
    return;
  }
  // Edit: the photo in the viewer or the active compare pane, else the
  // highlighted one in the grid.
  if (compareOpen()) {
    const at = state.filteredPhotos.indexOf(compare.photos[compare.active]);
    if (at < 0) return;
    closeCompare();
    openEditModal(at);
    return;
  }
  const i = state.modal.open ? state.modal.idx : state.cursorIdx;
  if (state.modal.open) closeModal();
  openEditModal(i);
}

async function renderProjectMenu() {
  const menu = $("#project-menu");
  const res = await fetch("/api/recents");
  const recents = res.ok ? (await res.json()).recents || [] : [];
  const here = state.projectDir;
  const others = recents.filter((r) => r.project_dir && r.project_dir !== here).slice(0, 8);
  menu.innerHTML = (others.length ? `<div class="menu-label">${tr("Recent projects")}</div>` : "")
    + others.map((r) => `<button type="button" role="menuitem" data-dir="${escapeAttr(r.project_dir)}" title="${escapeAttr(r.project_dir)}">${icon("folder")}<span>${escapeHtml(r.name || basename(r.project_dir))}</span></button>`).join("")
    + (others.length ? "<hr />" : "")
    + `<button type="button" role="menuitem" data-all="1">${icon("left")}<span>${tr("All projects")}</span></button>`;
  menu.querySelectorAll("button[data-dir]").forEach((b) =>
    b.addEventListener("click", () => leaveProject(b.dataset.dir)));
  menu.querySelector("button[data-all]").addEventListener("click", () => leaveProject(null));
}

// Background work, said in the bar: an export, a re-score or face grouping.
const TASK_WORDS = { export: tr("Exporting"), scoring: tr("Scoring"), grouping: tr("Grouping faces"),
                     originals: tr("Deleting originals"), eyes: tr("Looking for shut eyes") };
let activityTimer = null;
// How many changes have been made outside the window, by the command line (an
// assistant working the shoot from a terminal; see link.py) or by the server
// having found shut eyes, as the window last loaded them.
let outsideRev = null;

async function pollActivity() {
  if (document.body.classList.contains("landing-mode")) { $("#activity").classList.add("hidden"); return; }
  const res = await fetch("/api/state", { cache: "no-store" }).catch(() => null);
  if (!res || !res.ok) return;
  const st = await res.json();
  const tasks = st.tasks || {};
  const running = Object.entries(tasks).filter(([, t]) => t && t.running);
  $("#activity").classList.toggle("hidden", !running.length);
  $("#activity-text").textContent = running.map(([name, t]) =>
    `${TASK_WORDS[name] || name}${t.total ? ` ${t.idx}/${t.total}` : "…"}`).join(" · ");
  if (outsideRev === null) outsideRev = st.outside_rev;
  // Not under the editor, whose save would put back the photo it loaded, nor
  // under a re-score, which reloads when it ends: the next poll after them.
  if (st.outside_rev !== outsideRev && !editSession.relPath && !scorePollTimer) {
    outsideRev = st.outside_rev;
    await reloadFromOutside();
  }
}

// The command line changed the photos: decisions, stars, edits. The window
// shows them as they now are, on the photo it was on.
async function reloadFromOutside() {
  const on = state.filteredPhotos[state.modal.open ? state.modal.idx : state.cursorIdx]?.rel_path;
  await loadDb();
  if (!state.byScene.has(state.selectedScene)) {
    if (state.modal.open) closeModal();
    if (state.sceneOrder.length) selectScene(state.sceneOrder[0]);
    return;
  }
  recomputeFilter();
  const at = state.filteredPhotos.findIndex((p) => p.rel_path === on);
  if (at >= 0) state.cursorIdx = at;
  renderSidebar();
  renderPeopleChips();
  if (state.modal.open) {
    if (at >= 0) { state.modal.idx = at; renderModal(); } else closeModal();
  }
  renderMain();
}

function bindTopbar() {
  $("#tab-cull").addEventListener("click", () => goToModule("cull"));
  $("#tab-edit").addEventListener("click", () => goToModule("edit"));
  bindMenu("#project-btn", "#project-menu");
  $("#project-btn").addEventListener("click", renderProjectMenu);
  const watch = new MutationObserver(syncTopbar);
  for (const el of [document.body, $("#edit-modal"), $("#modal")]) {
    watch.observe(el, { attributes: true, attributeFilter: ["class"] });
  }
  syncTopbar();
  activityTimer = setInterval(pollActivity, 2000);
}

// ---------- preferences ----------
const PHOTO_BGS = ["black", "dark", "grey"];

function photoBg() {
  try { return localStorage.getItem("pcls.photoBg") || "dark"; } catch { return "dark"; }
}

function applyPhotoBg(bg) {
  document.body.dataset.photoBg = bg;
  $$("#pref-photo-bg button").forEach((b) => b.classList.toggle("active", b.dataset.bg === bg));
}

// The language, in Preferences and on the first screen there is. Everything on the
// page is written in it already, so another one loads the page again; `then` is
// what to come back to.
const LANGUAGE_THEN = "pcls.languageThen";

function renderLanguage() {
  const auto = tr("Same as this computer") + (LANG.choice === "auto" ? ` (${LANG.languages[LANG.tag]})` : "");
  const names = [["auto", auto], ...Object.entries(LANG.languages)];
  for (const el of [$("#pref-language"), $("#onboard-language")]) {
    el.innerHTML = names.map(([tag, name]) => `<option value="${tag}">${escapeHtml(name)}</option>`).join("");
    el.value = LANG.choice;
  }
  $("#pref-keep").classList.toggle("hidden", LANG.tag === "en");
  $$("#pref-keep [data-keep]").forEach((cb) => { cb.checked = LANG.keep.includes(cb.dataset.keep); });
}

async function setLanguage(choice, keep, then) {
  if (editIsDirty() && !(await leaveEditor("close"))) { renderLanguage(); return; }
  await postJSON("/api/language", { choice, keep });
  sessionStorage.setItem(LANGUAGE_THEN, then);
  location.reload();
}

function bindLanguage() {
  renderLanguage();
  $("#pref-language").addEventListener("change", (e) => setLanguage(e.target.value, LANG.keep, "prefs"));
  $("#onboard-language").addEventListener("change", (e) => setLanguage(e.target.value, LANG.keep, ""));
  $$("#pref-keep [data-keep]").forEach((cb) => cb.addEventListener("change", () =>
    setLanguage(LANG.choice, [...$$("#pref-keep [data-keep]:checked")].map((c) => c.dataset.keep), "prefs")));
  const then = sessionStorage.getItem(LANGUAGE_THEN);
  sessionStorage.setItem(LANGUAGE_THEN, "");
  if (then === "prefs") openPrefs();
}

function prefsOpen() { return !$("#prefs-modal").classList.contains("hidden"); }

async function openPrefs(pane = "general") {
  await loadWorkspaces();
  const open = currentModule() !== "projects";
  $("#pref-project").classList.toggle("hidden", !open);
  $("#pref-project-none").classList.toggle("hidden", open);
  if (open) {
    const sg = state.sceneGrouping || { mode: "folder", gap_minutes: 30 };
    $("#pref-grouping-now").textContent = sceneGroupingLabel(sg, true);
  }
  $("#pref-keybar").checked = !keybarCollapsed();
  $("#pref-filmstrip").checked = filmstripOn();
  $("#pref-scene-previews").checked = scenePreviewsOn();
  $("#pref-inspector").checked = inspectorOn();
  $("#pref-loupe").checked = loupe.on;
  $("#pref-launch-sound").checked = launchSoundOn();
  applyPhotoBg(photoBg());
  await loadAssistant();
  renderPrefWorkspaces();
  $$("#pref-project-location button").forEach((b) =>
    b.classList.toggle("active", b.dataset.loc === workspaceState.location));
  showPrefsPane(pane);
  $("#prefs-modal").classList.remove("hidden");
}

function closePrefs() { $("#prefs-modal").classList.add("hidden"); }

function showPrefsPane(pane) {
  $$("#prefs-modal .prefs-nav button").forEach((b) => b.classList.toggle("active", b.dataset.pane === pane));
  $$("#prefs-modal .prefs-panes > section").forEach((sec) => { sec.hidden = sec.dataset.pane !== pane; });
  if (pane === "models") renderPrefModels();
}

function renderPrefWorkspaces() {
  const ul = $("#pref-workspaces");
  ul.innerHTML = workspaceState.list.map((w) => {
    const missing = workspaceState.missing.includes(w);
    return `<li class="${w === workspaceState.current ? "current" : ""}">
      <span class="pref-ws-name">${icon("folder")}<span title="${escapeAttr(w)}">${escapeHtml(basename(w) || w)}</span></span>
      <span class="pref-ws-path${missing ? " pref-ws-missing" : ""}">${missing ? tr("Folder not found: ") : ""}${escapeHtml(w)}</span>
      ${missing ? `<button type="button" data-locate="${escapeAttr(w)}" title="${tr("Point to where its folder is now")}">${tr("Locate…")}</button>`
        : w === workspaceState.current ? `<span class="pref-ws-now">${tr("Current")}</span>`
        : `<button type="button" data-use="${escapeAttr(w)}">${tr("Use")}</button>`}
      ${missing ? "" : `<button type="button" data-merge="${escapeAttr(w)}" title="${tr("Move its projects into another workspace")}">${tr("Merge into…")}</button>`}
      ${workspaceState.list.length > 1 ? `<button type="button" data-forget="${escapeAttr(w)}" title="${tr("Remove from the list (deletes nothing)")}" aria-label="${tr("Remove from the list")}">${icon("close")}</button>` : ""}
    </li>`;
  }).join("");
  ul.querySelectorAll("[data-locate]").forEach((b) => b.addEventListener("click", () =>
    locateWorkspace(b.dataset.locate)));
  ul.querySelectorAll("[data-use]").forEach((b) => b.addEventListener("click", async () => {
    await switchWorkspace(b.dataset.use);
    renderWorkspaceSelect();
    renderPrefWorkspaces();
  }));
  ul.querySelectorAll("[data-merge]").forEach((b) => b.addEventListener("click", async () => {
    const source = b.dataset.merge;
    const target = await pickWorkspace(tr`Merge ${basename(source)} into…`,
      tr("Its projects move into the workspace you choose. Photos are not touched."), [source]);
    if (target) await mergeWorkspace(source, target);
  }));
  ul.querySelectorAll("[data-forget]").forEach((b) => b.addEventListener("click", async () => {
    const res = await fetch("/api/workspaces/forget", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dir: b.dataset.forget }),
    });
    if (!res.ok) throw new Error(`forget failed: ${res.status}`);
    const d = await res.json();
    workspaceState.list = d.workspaces || [];
    workspaceState.current = d.current;
    renderWorkspaceSelect();
    renderPrefWorkspaces();
    if (currentModule() === "projects") loadWorkspaceProjects();
  }));
}

// Move every project of one workspace into another. Asked first with what will
// happen: renames for names already taken, the open project staying, and
// whether the old folder goes (only when nothing else of yours is in it).
async function mergeWorkspace(source, target) {
  let pre;
  try {
    pre = await postJSON("/api/workspaces/merge/preview", { source, target });
  } catch (e) { tell(tr("These workspaces cannot be merged"), e.message); return; }
  const from = basename(source), into = basename(target);
  const n = pre.projects + pre.deleted;
  const lines = [
    n ? tr`Move ${plural(pre.projects, "project")} from ${from} into ${into}?${pre.deleted ? tr` The ${plural(pre.deleted, "deleted project")} go too, so they can still be restored.` : ""} Photos are not touched.`
      : tr`${from} has no projects to move.`,
  ];
  if (pre.renamed.length) {
    lines.push(tr`${into} already has a project of the same name, so these are
      renamed: ${pre.renamed.map(([a, b]) => `${a} → ${b}`).join(tr(", "))}.`);
  }
  if (pre.open) lines.push(tr`${pre.open} is open, so it stays in ${from}; close it and merge again.`);
  lines.push(pre.open ? tr`${from} stays in the list until then.`
    : pre.others.length
      ? tr`${from} is then taken off the list. Its folder stays, since it also
        holds ${pre.others.slice(0, 3).join(tr(", "))}${pre.others.length > 3 ? "…" : ""}.`
      : tr`${from} is then taken off the list and its empty folder deleted.`);
  const go = await askChoice(tr("Merge workspaces"), lines.join("\n\n"), [
    { id: "cancel", label: tr("Cancel") },
    { id: "merge", label: n ? tr`Move ${plural(n, "project")}` : tr("Remove from list"), primary: true },
  ]);
  if (go !== "merge") return;
  let out;
  try {
    out = await postJSON("/api/workspaces/merge", { source, target });
  } catch (e) { tell(tr("The workspaces were not merged"), e.message); return; }
  const failed = out.results.filter((r) => r.error);
  if (failed.length) {
    tell(tr`${from} stays in the list`, tr`Not
      moved:\n\n${failed.map((r) => `${r.name}: ${trs(r.error)}`).join("\n")}`);
  }
  workspaceState.list = out.workspaces || [];
  workspaceState.current = out.current;
  renderWorkspaceSelect();
  renderPrefWorkspaces();
  await loadWorkspaceProjects();
  await renderRecents();
}

function filmstripOn() {
  try { return localStorage.getItem("pcls.filmstrip") !== "0"; } catch { return true; }
}

// How big parts of the screen are, each Small, Medium or Large ("s", "m",
// "l"), kept per browser. Small is the size they always were. Each lands on
// <body> as a data attribute that the stylesheet sizes from.
const UI_SIZES = {
  inspWidth: { key: "pcls.inspWidth", seg: "#pref-insp-width" },
  inspFaces: { key: "pcls.inspFaces", seg: "#pref-insp-faces" },
  filmSize: { key: "pcls.filmSize", seg: "#pref-film-size" },
};

function uiSize(name) {
  let v = null;
  try { v = localStorage.getItem(UI_SIZES[name].key); } catch { /* private */ }
  return ["s", "m", "l"].includes(v) ? v : "s";
}

function applyUiSize(name, size) {
  document.body.dataset[name] = size;
  $$(`${UI_SIZES[name].seg} button`).forEach((b) => b.classList.toggle("active", b.dataset.size === size));
}

function setUiSize(name, size) {
  try { localStorage.setItem(UI_SIZES[name].key, size); } catch { /* private */ }
  applyUiSize(name, size);
  // The grid, the viewer and the editor lay out to the room they have, which
  // the panel's width and the filmstrip's height just changed.
  window.dispatchEvent(new Event("resize"));
  if (name === "filmSize" && editSession.relPath) fetchEditPreview(true);
  if (name === "inspFaces") renderInspector();   // larger faces ask for larger crops
}

// The viewer and the editor lay the photo out on resize; this is one.
function applyFilmstrip(on) {
  document.body.classList.toggle("filmstrip-off", !on);
  window.dispatchEvent(new Event("resize"));
}

function bindPrefs() {
  applyPhotoBg(photoBg());
  applyFilmstrip(filmstripOn());
  for (const name of Object.keys(UI_SIZES)) {
    applyUiSize(name, uiSize(name));
    $$(`${UI_SIZES[name].seg} button`).forEach((b) =>
      b.addEventListener("click", () => setUiSize(name, b.dataset.size)));
  }
  $("#prefs-btn").addEventListener("click", () => openPrefs());
  $("#prefs-close").addEventListener("click", closePrefs);
  $("#prefs-modal").addEventListener("click", (e) => { if (e.target.id === "prefs-modal") closePrefs(); });
  $$("#prefs-modal .prefs-nav button").forEach((b) => b.addEventListener("click", () => showPrefsPane(b.dataset.pane)));
  $("#pref-keybar").addEventListener("change", (e) => {
    try { localStorage.setItem("pcls.keybar", e.target.checked ? "1" : "0"); } catch { /* private */ }
    renderKeybars();
  });
  $("#pref-filmstrip").addEventListener("change", (e) => {
    try { localStorage.setItem("pcls.filmstrip", e.target.checked ? "1" : "0"); } catch { /* private */ }
    applyFilmstrip(e.target.checked);
    // The editor's render is sized to the photo, which just changed height.
    if (editSession.relPath) fetchEditPreview(true);
  });
  $("#pref-scene-previews").addEventListener("change", (e) => {
    try { localStorage.setItem("pcls.scenePreviews", e.target.checked ? "1" : "0"); } catch { /* private */ }
    renderSidebar();
  });
  $("#pref-inspector").addEventListener("change", (e) => { if (e.target.checked !== inspectorOn()) toggleInspector(); });
  $("#pref-loupe").addEventListener("change", (e) => { if (e.target.checked !== loupe.on) toggleLoupe(); });
  $("#pref-launch-sound").addEventListener("change", (e) => {
    try { localStorage.setItem("pcls.launchSound", e.target.checked ? "1" : "0"); } catch { /* private */ }
  });
  $$("#pref-photo-bg button").forEach((b) => b.addEventListener("click", () => {
    try { localStorage.setItem("pcls.photoBg", b.dataset.bg); } catch { /* private */ }
    applyPhotoBg(b.dataset.bg);
  }));
  $("#pref-tours").addEventListener("click", () => {
    for (const name of Object.keys(TOURS)) {
      try { localStorage.removeItem(`pcls.tour.${name}.seen`); } catch { /* private */ }
    }
    setBtnLabel($("#pref-tours"), tr("They will show again"));
    $("#pref-tours").disabled = true;
  });
  $("#pref-ws-add").addEventListener("click", async () => { await addWorkspace(); renderPrefWorkspaces(); });
  $("#pref-grouping").addEventListener("click", () => {
    closePrefs();
    $("#scene-grouping-section").open = true;
    $("#scene-grouping-section").scrollIntoView({ block: "nearest" });
  });
  $("#pref-rescore").addEventListener("click", () => { closePrefs(); openRescoreModal(); });
  $("#pref-cluster").addEventListener("click", () => { closePrefs(); openClusterModal(); });
  $("#pref-hdr").addEventListener("click", () => { closePrefs(); openLookModal(); });
  $("#pref-keys").addEventListener("click", () => { closePrefs(); openKeysSheet(keyContext()); });
  bindLanguage();
}

// ---------- menus ----------
// A button that drops a list of actions. Opens on click, closes on a choice,
// a click elsewhere or Esc.
function bindMenu(btnSel, menuSel) {
  const btn = $(btnSel), menu = $(menuSel);
  const close = () => { menu.classList.add("hidden"); btn.setAttribute("aria-expanded", "false"); };
  btn.addEventListener("click", (e) => {
    e.stopPropagation();
    const open = menu.classList.contains("hidden");
    $$(".menu").forEach((m) => m.classList.add("hidden"));
    menu.classList.toggle("hidden", !open);
    btn.setAttribute("aria-expanded", open ? "true" : "false");
  });
  menu.addEventListener("click", (e) => { if (e.target.closest("button")) close(); });
  document.addEventListener("click", (e) => { if (!menu.contains(e.target)) close(); });
}

function closeMenus() {
  const open = $$(".menu:not(.hidden)");
  open.forEach((m) => m.classList.add("hidden"));
  return open.length > 0;
}

// ---------- UI bindings ----------
function bindUi() {
  bindPrefs();
  bindUpdates();
  bindAssistant();
  bindScoreProgress();
  bindCompare();
  bindInspector();
  bindTopbar();
  bindMenu("#workspace-btn", "#workspace-menu");
  bindMenu("#view-btn", "#view-menu");
  $("#landing-new-project").addEventListener("click", () => openWizard());
  $("#projects-sort").addEventListener("change", () => {
    try { localStorage.setItem("pcls.projectsSort", $("#projects-sort").value); } catch { /* private */ }
    renderProjectGrid(lastProjects);
  });
  try { $("#projects-sort").value = localStorage.getItem("pcls.projectsSort") || "opened"; } catch { /* private */ }
  $("#projects-select").addEventListener("click", () => setProjectSelecting(true));
  $("#projects-find").addEventListener("click", findProjects);
  $("#projects-select-done").addEventListener("click", () => setProjectSelecting(false));
  $("#projects-merge").addEventListener("click", mergeSelectedProjects);
  $("#projects-to-photos").addEventListener("click", () => moveSelectedProjects("photos"));
  $("#projects-to-workspace").addEventListener("click", () => moveSelectedProjects("workspace"));
  $$("#pref-project-location button").forEach((b) =>
    b.addEventListener("click", () => setProjectLocation(b.dataset.loc)));
  restoreEditGroups();
  editSession.tab = savedEditTab();
  $$("#edit-modal [data-edit-tab]").forEach((b) =>
    b.addEventListener("click", () => setEditTab(b.dataset.editTab)));
  bindSliderLooks();
  bindMenu("#more-btn", "#more-menu");
  bindGridHover();
  bindSceneStrip();
  bindFolds();
  bindKeysSheet();
  bindChanges();
  $$(".filter").forEach((b) => b.addEventListener("click", () => setFilter(b.dataset.filter)));
  $$("#sort-toggle .cols").forEach((b) => {
    b.addEventListener("click", () => {
      if (state.sort === b.dataset.sort) return;
      // The focused photo stays focused: re-sorting only moves it.
      const focused = state.filteredPhotos[state.cursorIdx];
      state.sort = b.dataset.sort;
      syncSortControls();
      recomputeFilter();
      state.cursorIdx = Math.max(0, state.filteredPhotos.indexOf(focused));
      showCursor();
    });
  });
  $$("#cols-toggle .cols").forEach((b) => {
    b.addEventListener("click", () => {
      $$("#cols-toggle .cols").forEach((x) => x.classList.toggle("active", x === b));
      state.pageSize = parseInt(b.dataset.cols, 10);
      showCursor();
    });
  });
  $("#prev-page").addEventListener("click", () => gotoPage(-1));
  $("#next-page").addEventListener("click", () => gotoPage(+1));
  $("#modal-close").addEventListener("click", closeModal);
  $("#modal-compare").addEventListener("click", toggleCompare);
  $$("#modal-decide .btn-decision").forEach((b) => b.addEventListener("click", () => {
    const photo = state.filteredPhotos[state.modal.idx];
    if (!photo) return;
    // Pressing the decision it already has clears it, as on a tile.
    decideAt(state.modal.idx, photo.decision === b.dataset.decision ? null : b.dataset.decision, { advance: true });
  }));
  $("#rescore-btn").addEventListener("click", openRescoreModal);
  $("#folders-btn").addEventListener("click", () => openFoldersModal(false));
  $("#folders-modal-close").addEventListener("click", closeFoldersModal);
  $("#folders-cancel").addEventListener("click", closeFoldersModal);
  $("#folders-go").addEventListener("click", foldersGo);
  // Subjects
  $("#subject-settings-btn").addEventListener("click", openSubjectModal);
  $("#rescore-modal-close").addEventListener("click", closeRescoreModal);
  $("#rescore-cancel").addEventListener("click", closeRescoreModal);
  $("#rescore-go").addEventListener("click", runRescore);
  $("#subject-modal-close").addEventListener("click", closeSubjectModal);
  $("#subject-cancel").addEventListener("click", closeSubjectModal);
  $("#subject-apply").addEventListener("click", applySubjectSettings);
  $("#subject-search").addEventListener("input", (e) => {
    subjectEdit.search = e.target.value;
    renderSubjectClassPicker();
  });
  $("#boxes-btn").addEventListener("click", toggleBoxes);
  $("#peak-btn").addEventListener("click", togglePeak);
  $("#peak-level").addEventListener("click", (e) => {
    const b = e.target.closest("[data-peak-level]");
    if (b) setPeakLevel(b.dataset.peakLevel);
  });
  window.addEventListener("resize", () => { syncModalBoxes(); syncModalPeak(); });
  $("#reject-undecided-btn").addEventListener("click", rejectUndecidedInScene);
  $("#export-picks-btn").addEventListener("click", openExportModal);
  $$("#export-scope button").forEach((b) => b.addEventListener("click", () => {
    exportPick.scope = b.dataset.scope;
    if (exportPick.scope === "pick" && !exportPick.chosen.size && state.selectedScene) {
      exportPick.chosen.add(state.selectedScene);
    }
    renderExportScope();
    refreshExportPreview();
  }));
  $$("#export-which button").forEach((b) => b.addEventListener("click", () => {
    exportPick.which = b.dataset.which;
    renderExportScope();
    refreshExportPreview();
  }));
  $("#export-target").addEventListener("input", () => { exportPick.targetTouched = true; });
  $("#export-modal-close").addEventListener("click", closeExportModal);
  $("#export-cancel").addEventListener("click", exportCancelOrClose);
  $("#export-confirm").addEventListener("click", confirmExport);
  bindExportForm();
  $$("#export-mode-cards .option-card").forEach((card) => {
    card.addEventListener("click", () => {
      setOptionCardValue("#export-mode-cards", card.dataset.value);
    });
  });
  $("#hdr-btn").addEventListener("click", openHdrModal);
  $("#hdr-modal-close").addEventListener("click", closeHdrModal);
  $("#hdr-cancel").addEventListener("click", closeHdrModal);
  $("#hdr-apply").addEventListener("click", applyHdr);
  $("#hdr-group").addEventListener("click", hdrGroupSelected);
  $("#hdr-ungroup").addEventListener("click", hdrUngroupSelected);
  $("#hdr-look-btn").addEventListener("click", openLookModal);
  $("#hdr-look-close").addEventListener("click", closeLookModal);
  $("#hdr-look-cancel").addEventListener("click", closeLookModal);
  $("#hdr-look-apply").addEventListener("click", applyLook);
  $("#hdr-look-reset").addEventListener("click", resetLook);
  $("#hdr-look-prev").addEventListener("click", () => lookBracketNav(-1));
  $("#hdr-look-next").addEventListener("click", () => lookBracketNav(+1));
  $$("#hdr-look-modal input[type=range]").forEach((sl) => {
    sl.addEventListener("input", () => {
      const k = sl.dataset.look;
      lookEdit.look[k] = parseFloat(sl.value);
      $(`#hdr-look-modal .look-val[data-val="${k}"]`).textContent =
        parseFloat(sl.value).toFixed(2);
      fetchLookPreview(false);
    });
  });
  // Editor
  renderEditControls();
  bindEditControls();
  bindEditSplitter();
  bindLookPanel();
  bindRepairPanel();
  bindModels();
  bindOpticsPanel();
  bindPortraitPanel();
  bindTour();
  bindGradePanel();
  bindGuides();
  bindExplainer();
  bindMaskUi();
  bindSlots();
  bindWatermarkUi();
  curveInit();
  $("#edit-modal-close").addEventListener("click", () => leaveEditor("close"));
  $("#edit-process").addEventListener("click", upgradeProcess);
  $("#edit-cancel").addEventListener("click", () => leaveEditor("cancel"));
  $("#edit-save").addEventListener("click", saveEdit);
  $("#edit-auto").addEventListener("click", autoEdit);
  $("#edit-undo").addEventListener("click", editUndo);
  $("#edit-redo").addEventListener("click", editRedo);
  $("#edit-reset").addEventListener("click", resetEdit);
  $("#edit-prev").addEventListener("click", () => editNav(-1));
  $("#edit-next").addEventListener("click", () => editNav(+1));
  $("#edit-curve-reset").addEventListener("click", resetCurve);
  // Folded, the curve has no size to draw at: it draws when opened.
  $("#edit-curve-group").addEventListener("toggle", drawCurve);
  $("#modal-level").addEventListener("click", () => setLevelTool(!levelTool.on));
  $("#modal-edit").addEventListener("click", () => {
    const i = state.modal.idx;
    closeModal();
    openEditModal(i);
  });
  const editCmp = $("#edit-compare");
  editCmp.addEventListener("pointerdown", (e) => { e.preventDefault(); editCompareOn(); });
  editCmp.addEventListener("pointerup", editCompareOff);
  editCmp.addEventListener("pointerleave", editCompareOff);
  bindPresets();
  $("#edit-apply-more").addEventListener("click", () => openBulkModal({ fromEditor: true }));
  // Batch apply
  $("#selection-apply").addEventListener("click", () => openBulkModal({ scope: "selected" }));
  $("#selection-download").addEventListener("click", downloadSelection);
  $("#selection-clear").addEventListener("click", clearSelection);
  $("#selection-all").addEventListener("click", selectAllShown);
  bindOriginals();
  $("#select-all-btn").addEventListener("click", selectAllShown);
  $("#bulk-modal-close").addEventListener("click", closeBulkModal);
  $("#bulk-cancel").addEventListener("click", bulkBack);
  $("#bulk-skip").addEventListener("click", bulkSkipEdited);
  $("#bulk-confirm").addEventListener("click", confirmBulkApply);
  $("#bulk-rest").addEventListener("click", (e) => {
    const b = e.target.closest("[data-bulk-rest]");
    if (!b) return;
    setBulkRest(b.dataset.bulkRest);
    updateBulkUi();
  });
  $("#bulk-finished").addEventListener("click", (e) => {
    const b = e.target.closest("[data-finished]");
    if (b) chooseFinished(b.dataset.finished);
  });
  $("#bulk-parts").addEventListener("change", (e) => {
    const cb = e.target.closest("[data-part]");
    if (!cb) return;
    if (cb.checked) bulkState.parts.add(cb.dataset.part); else bulkState.parts.delete(cb.dataset.part);
    updateBulkUi();
  });
  $("#bulk-match").addEventListener("change", updateBulkUi);
  $$("#bulk-scope-cards .option-card").forEach((c) =>
    c.addEventListener("click", () => { setOptionCardValue("#bulk-scope-cards", c.dataset.value); updateBulkUi(); }));
  $$("#bulk-source-cards .option-card").forEach((c) =>
    c.addEventListener("click", () => {
      setOptionCardValue("#bulk-source-cards", c.dataset.value);
      updateBulkUi();
    }));
  $("#bulk-preset-select").addEventListener("change", updateBulkUi);
  $("#bulk-into").insertAdjacentHTML("beforeend", Array.from({ length: EDIT_SLOTS }, (_, i) =>
    `<option value="${i}">${tr`A version, in slot ${i + 1}`}</option>`).join(""));
  $("#bulk-into").addEventListener("change", updateBulkUi);
  $("#people-cluster-btn").addEventListener("click", () => startCluster(null));
  bindClusterModal();
  $("#people-manage-btn").addEventListener("click", openPeopleModal);
  $("#people-modal-close").addEventListener("click", closePeopleModal);
  $("#people-save").addEventListener("click", savePeople);
  // No "are you sure": every decision is saved the moment it is made, so going
  // back to the projects loses nothing. What can stop it is a task still
  // running, and then it says which.
  $("#switch-project-btn").addEventListener("click", () => leaveProject(null));
  $$("#scene-mode-cards .option-card").forEach((card) => {
    card.addEventListener("click", () => {
      setOptionCardValue("#scene-mode-cards", card.dataset.value);
      $("#scene-gap-row").classList.toggle("hidden", !sceneModeTimed(card.dataset.value));
      applySceneGrouping();
    });
  });
  $("#scene-gap").addEventListener("change", () => applySceneGrouping());
  $("#start-open").addEventListener("click", pickAndOpenProject);
  // Workspaces
  $("#workspace-select").addEventListener("change", (e) => switchWorkspace(e.target.value));
  $("#workspace-add").addEventListener("click", addWorkspace);
  $("#workspace-forget").addEventListener("click", forgetWorkspace);
  // Relink
  $("#relink-close").addEventListener("click", closeRelinkModal);
  $("#relink-cancel").addEventListener("click", closeRelinkModal);
  $("#relink-browse").addEventListener("click", () =>
    nativeBrowse($("#relink-new"), $("#relink-status"), "relink"));
  $("#export-browse").addEventListener("click", () =>
    nativeBrowse($("#export-target"), $("#export-status"), "export"));
  // Onboarding
  $("#onboard-use-default").addEventListener("click", () =>
    onboardChoose(workspaceState.defaultDir));
  $("#onboard-choose").addEventListener("click", onboardBrowse);
  $("#onboard-choose-again").addEventListener("click", onboardBrowse);
  $("#onboard-use-anyway").addEventListener("click", () => {
    if (onboardState.pending) commitOnboardWorkspace(onboardState.pending);
  });
  $("#relink-confirm").addEventListener("click", confirmRelink);
  $("#relink-project").addEventListener("change", (e) => relinkShow(relinkState.choices[+e.target.value]));
  $("#wizard-close").addEventListener("click", async () => {
    // Nothing is lost while no folder is chosen.
    if (!$("#wiz-photo-dir").value.trim()
        || await sure(tr("Stop setting up this project?"), tr("Nothing has been made yet."), tr("Stop"), { no: tr("Keep going") })) closeWizard();
  });
  $("#wizard-back").addEventListener("click", () => {
    if (wizardState.step > 1) showWizardStep(wizardState.step - 1);
  });
  $("#wizard-next").addEventListener("click", async () => {
    if (wizardState.step === 1) {
      // The folder check is shown inline, where the path is, not in an alert.
      clearTimeout(wizardState.inspectTimer);
      if (!$("#wiz-photo-dir").value.trim()) {
        showWizPhotoInfo("error", tr("Choose the folder with your photos first."));
        return;
      }
      if (!wizardState.photoInfo) await inspectWizardPhotoDir();
      if (!wizardState.photoInfo?.usable) return;
    }
    const ok = validateWizardStep(wizardState.step);
    if (ok !== true) { tell(ok); return; }
    if (wizardState.step < 3) showWizardStep(wizardState.step + 1);
  });
  $("#wizard-create").addEventListener("click", createProject);
  $("#wiz-photo-browse").addEventListener("click", () => {
    $("#wiz-photo-info").className = "folder-info";
    nativeBrowse($("#wiz-photo-dir"), $("#wiz-photo-info"), "photos");
  });
  $("#wiz-photo-dir").addEventListener("input", () => {
    wizardState.photoInfo = null;
    clearTimeout(wizardState.inspectTimer);
    // Typing a path fires this per keystroke; wait for a pause.
    wizardState.inspectTimer = setTimeout(inspectWizardPhotoDir, 450);
  });
  $("#wiz-project-name").addEventListener("input", syncWizardTargetHint);
  // The slider and the box are one setting; either moves the other.
  $("#wiz-gap-range").addEventListener("input", (e) => {
    $("#wiz-gap").value = e.target.value;
    renderScenePreview();
  });
  $("#wiz-gap").addEventListener("input", (e) => {
    const v = parseInt(e.target.value, 10);
    if (v >= 1) {
      $("#wiz-gap-range").value = Math.min(180, v);
      paintSlider($("#wiz-gap-range"));
    }
    renderScenePreview();
  });
  $$("#wiz-scene-cards .option-card").forEach((card) => {
    card.addEventListener("click", () => {
      wizardState.sceneTouched = true;
      setWizardSceneMode(card.dataset.value);
    });
  });
  $$("#wiz-subject-cards .option-card").forEach((card) => {
    card.addEventListener("click", () => {
      wizardState.subjectPreset = card.dataset.value;
      $$("#wiz-subject-cards .option-card").forEach((c) =>
        c.classList.toggle("active", c === card));
    });
  });
  $("#undo-toast-btn").addEventListener("click", performUndo);
  $("#undo-toast-close").addEventListener("click", hideUndoToast);
}

// ---------- People modal ----------
function openPeopleModal() {
  if (!state.people.length) {
    tell(tr("No people yet"), tr("Group faces, under People, finds who is in the photos."));
    return;
  }
  const list = $("#people-list");
  list.innerHTML = "";

  const activeSection = document.createElement("div");
  activeSection.className = "people-section";
  activeSection.innerHTML = `<h3 class="people-section-head">${tr("Active")} <span class="count-pill" id="active-count"></span><span class="hint">${tr("drag to reorder · top = highest priority")}</span></h3>`;
  const activeWrap = document.createElement("div");
  activeWrap.className = "people-active";
  activeSection.appendChild(activeWrap);
  list.appendChild(activeSection);

  const excludedSection = document.createElement("div");
  excludedSection.className = "people-section";
  excludedSection.innerHTML = `<h3 class="people-section-head">${tr("Excluded")} <span class="count-pill" id="excluded-count"></span><span class="hint">${tr("not used for sorting or filtering")}</span></h3>`;
  const excludedWrap = document.createElement("div");
  excludedWrap.className = "people-excluded";
  excludedSection.appendChild(excludedWrap);
  list.appendChild(excludedSection);

  const active = state.people.filter((p) => !p.excluded).sort((a, b) => a.priority - b.priority);
  const excluded = state.people.filter((p) => p.excluded).sort((a, b) => a.priority - b.priority);
  for (const p of active) activeWrap.appendChild(buildPersonCard(p, false));
  for (const p of excluded) excludedWrap.appendChild(buildPersonCard(p, true));

  bindPeopleDrag(activeWrap);
  refreshPeopleSections();
  $("#people-modal").classList.remove("hidden");
}

function buildPersonCard(person, isExcluded) {
  const card = document.createElement("div");
  card.className = "person-card" + (isExcluded ? " excluded" : "");
  card.dataset.id = person.id;
  card.dataset.excluded = isExcluded ? "1" : "0";
  card.draggable = !isExcluded;
  card.innerHTML = `
    <span class="drag-handle" title="${tr("Drag to reorder")}" aria-hidden="true"></span>
    <span class="priority-badge"></span>
    <img src="/face/${enc(person.ref.rel_path)}?idx=${person.ref.face_idx}" alt="" />
    <div class="fields">
      <input type="text" data-field="label" data-was="${escapeAttr(person.label)}" value="${escapeAttr(trs(person.label))}" placeholder="${tr("Label")}" />
      <span class="count">${plural(person.count, "face")}</span>
    </div>
    <button class="exclude-toggle" type="button">${isExcluded ? tr("Restore") : tr("Exclude")}</button>`;
  card.querySelector(".exclude-toggle").addEventListener("click", () => toggleExclude(card));
  return card;
}

function toggleExclude(card) {
  const activeWrap = $(".people-active");
  const excludedWrap = $(".people-excluded");
  const becomingExcluded = card.dataset.excluded === "0";
  card.dataset.excluded = becomingExcluded ? "1" : "0";
  card.classList.toggle("excluded", becomingExcluded);
  card.draggable = !becomingExcluded;
  card.querySelector(".exclude-toggle").textContent = becomingExcluded ? tr("Restore") : tr("Exclude");
  if (becomingExcluded) excludedWrap.appendChild(card);
  else activeWrap.appendChild(card);
  refreshPeopleSections();
}

function refreshPeopleSections() {
  const activeWrap = $(".people-active");
  const excludedWrap = $(".people-excluded");
  activeWrap.querySelectorAll(".person-card").forEach((card, i) => {
    card.querySelector(".priority-badge").textContent = `#${i + 1}`;
  });
  excludedWrap.querySelectorAll(".person-card").forEach((card) => {
    card.querySelector(".priority-badge").textContent = "";
  });
  $("#active-count").textContent = activeWrap.children.length;
  $("#excluded-count").textContent = excludedWrap.children.length;
  // Empty-state placeholders so drop targets remain usable.
  setEmptyPlaceholder(activeWrap, tr("All clusters are excluded."));
  setEmptyPlaceholder(excludedWrap, tr("Nothing excluded."));
}

function setEmptyPlaceholder(wrap, text) {
  const hasCards = wrap.querySelector(".person-card");
  let ph = wrap.querySelector(".empty-placeholder");
  if (hasCards) { if (ph) ph.remove(); return; }
  if (!ph) {
    ph = document.createElement("div");
    ph.className = "empty-placeholder";
    wrap.appendChild(ph);
  }
  ph.textContent = text;
}

function bindPeopleDrag(container) {
  let dragSrc = null;
  container.addEventListener("dragstart", (e) => {
    const card = e.target.closest(".person-card");
    if (!card || card.dataset.excluded === "1") return;
    dragSrc = card;
    card.classList.add("dragging");
    e.dataTransfer.effectAllowed = "move";
    // Required by Firefox to actually start the drag.
    e.dataTransfer.setData("text/plain", card.dataset.id);
  });
  container.addEventListener("dragend", () => {
    if (dragSrc) dragSrc.classList.remove("dragging");
    dragSrc = null;
    refreshPeopleSections();
  });
  container.addEventListener("dragover", (e) => {
    if (!dragSrc) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = "move";
    const target = e.target.closest(".person-card");
    if (!target || target === dragSrc) {
      // Allow dropping into empty container.
      if (e.target === container && !container.querySelector(".person-card")) {
        container.appendChild(dragSrc);
      }
      return;
    }
    const rect = target.getBoundingClientRect();
    const after = (e.clientY - rect.top) > rect.height / 2;
    if (after) target.after(dragSrc);
    else target.before(dragSrc);
    refreshPeopleSections();
  });
  container.addEventListener("drop", (e) => { e.preventDefault(); });
}

function closePeopleModal() {
  $("#people-modal").classList.add("hidden");
}

function escapeAttr(s) {
  return String(s).replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;");
}

async function savePeople() {
  const payload = { people: [] };
  const activeCards = $$(".people-active .person-card");
  const excludedCards = $$(".people-excluded .person-card");
  activeCards.forEach((card, i) => {
    const id = card.dataset.id;
    const label = nameTyped(card.querySelector('input[data-field="label"]')) || "(unnamed)";
    payload.people.push({ id, label, priority: i + 1, excluded: false });
  });
  excludedCards.forEach((card, i) => {
    const id = card.dataset.id;
    const label = nameTyped(card.querySelector('input[data-field="label"]')) || "(unnamed)";
    payload.people.push({ id, label, priority: 1000 + i, excluded: true });
  });
  const res = await fetch("/api/people", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    tell(tr("The names were not saved"), errText(err, res));
    return;
  }
  const result = await res.json();
  state.people = result.people;
  state.peopleById = new Map(state.people.map((p) => [p.id, p]));
  prunePersonFilter();
  syncSortControls();
  closePeopleModal();
  renderPeopleChips();
  recomputeFilter();
  renderMain();
}

// ---------- Cluster trigger ----------
// ---------- clustering ----------
// One run, two passes: faces into people, then detected subjects into look-alike
// groups. Both are configured from the same dialog and stored on the project, so
// re-grouping after a tweak does not mean re-scoring every photo.
const clusterEdit = { settings: null, defaults: null, available: false, classes: [] };

const CLUSTER_FIELDS = [
  ["cl-face-eps", "face_eps", 2],
  ["cl-face-min", "face_min_samples", 0],
  ["cl-subject-eps", "subject_eps", 2],
  ["cl-subject-min", "subject_min_samples", 0],
  ["cl-subject-area", "subject_min_area", 3],
  ["cl-subject-score", "subject_min_score", 2],
];

async function openClusterModal() {
  const res = await fetch("/api/cluster/settings", { cache: "no-store" });
  if (!res.ok) { tell(tr("The grouping settings could not be read"), tr`The app answered with an error
    (${res.status}).`); return; }
  const info = await res.json();
  clusterEdit.settings = { ...info.settings };
  clusterEdit.defaults = info.defaults;
  clusterEdit.available = !!info.subjects_available;
  clusterEdit.classes = info.subject_classes || [];
  renderClusterModal();
  $("#cluster-modal").classList.remove("hidden");
}

function closeClusterModal() { $("#cluster-modal").classList.add("hidden"); }

function renderClusterModal() {
  const v = clusterEdit.settings;
  for (const [id, key, dp] of CLUSTER_FIELDS) {
    $(`#${id}`).value = v[key];
    $(`#${id}-val`).textContent = key === "subject_min_area"
      ? `${(v[key] * 100).toFixed(1)}%`
      : Number(v[key]).toFixed(dp);
  }
  const on = clusterEdit.available && v.group_subjects;
  $("#cl-subject-on").checked = !!v.group_subjects;
  $("#cl-subject-on").disabled = !clusterEdit.available;
  $("#cl-subject-fields").classList.toggle("disabled", !on);
  $$("#cl-subject-fields input").forEach((i) => { i.disabled = !on; });
  paintSliders($("#cluster-modal"));
  $("#cl-subject-note").textContent = clusterEdit.available
    ? tr`Detected: ${clusterEdit.classes.join(tr(", "))}. Appearance-based, so two
       same-colour, same-shape subjects will land together: rename or hide a
       group from the Subjects panel.`.replace(/\s+/g, " ")
    : tr("This project has no subject detection turned on, so there is nothing "
      + "detected to group. Turn it on from the Subjects panel (it re-scores).");
}

function bindClusterModal() {
  $("#cluster-settings-btn").addEventListener("click", openClusterModal);
  $("#cluster-modal-close").addEventListener("click", closeClusterModal);
  $("#cluster-cancel").addEventListener("click", closeClusterModal);
  $("#cluster-defaults").addEventListener("click", () => {
    clusterEdit.settings = { ...clusterEdit.defaults };
    renderClusterModal();
  });
  $("#cl-subject-on").addEventListener("change", (e) => {
    clusterEdit.settings.group_subjects = e.target.checked;
    renderClusterModal();
  });
  for (const [id, key] of CLUSTER_FIELDS) {
    $(`#${id}`).addEventListener("input", (e) => {
      clusterEdit.settings[key] = parseFloat(e.target.value);
      renderClusterModal();
    });
  }
  $("#cluster-run").addEventListener("click", () => {
    closeClusterModal();
    startCluster(clusterEdit.settings);
  });
}

async function startCluster(settings) {
  const res = await fetch("/api/cluster", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(settings || {}),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    tell(tr("The grouping did not start"), errText(err, res));
    return;
  }
  $("#score-title").textContent = tr("Grouping…");
  $("#score-progress").classList.remove("hidden");
  $("#score-bar-fill").style.width = "0%";
  $("#score-progress-text").textContent = tr("starting…");
  $("#score-current").textContent = "";
  pollClusterStatus();
}

function pollClusterStatus() {
  if (scorePollTimer) clearInterval(scorePollTimer);
  let finished = false;
  const tick = async () => {
    if (finished) return;
    const res = await fetch("/api/cluster/status", { cache: "no-store" });
    if (!res.ok) { console.warn("cluster status fetch failed", res.status); return; }
    const s = await res.json();
    console.log("cluster status:", s);
    const pct = s.total ? Math.min(100, 100 * s.idx / s.total) : 0;
    $("#score-bar-fill").style.width = pct.toFixed(1) + "%";
    $("#score-progress-text").textContent = (trs(s.phase) || tr("running")) +
      (s.total ? ` · ${s.idx}/${s.total}` : "");
    $("#score-current").textContent = "";
    if (!s.running) {
      finished = true;
      clearInterval(scorePollTimer);
      scorePollTimer = null;
      if (s.error) {
        $("#score-progress").classList.add("hidden");
        $("#score-title").textContent = tr("Scoring photos…");
        tell(tr("The grouping failed"), trs(s.error));
        return;
      }
      const prevScene = state.selectedScene;
      await loadDb();
      // Refreshed here rather than when the panel is dismissed: the groups are
      // what was just asked for, and waiting for a click (or the 4-second
      // timeout) left the sidebar showing the previous run's answer.
      renderSidebar();
      renderPeopleChips();
      loadSubjects();
      $("#score-title").textContent = tr`Done · ${state.people.length} groups`;
      $("#score-bar-fill").style.width = "100%";
      $("#score-progress-text").textContent =
        tr`Total faces grouped: ${state.people.reduce((s, p) => s + p.count, 0)}`;
      $("#score-current").textContent = tr("Click anywhere to dismiss");
      const dismiss = () => {
        $("#score-progress").classList.add("hidden");
        $("#score-progress").removeEventListener("click", dismiss);
        $("#score-title").textContent = tr("Scoring photos…");
        renderSidebar();
        renderPeopleChips();
        loadSubjects();
        if (prevScene && state.byScene.has(prevScene)) selectScene(prevScene);
        else if (state.sceneOrder.length) selectScene(state.sceneOrder[0]);
        else renderMain();
      };
      $("#score-progress").addEventListener("click", dismiss);
      setTimeout(dismiss, 4000);
    }
  };
  tick();
  scorePollTimer = setInterval(tick, 200);
}

// ---------- Scoring trigger ----------
let scorePollTimer = null;

// The progress screen for opening a project and for re-scoring one: where in
// the run it is, how far, how long is left, and a way to stop. Other tasks use
// the same screen without steps or a Stop (they cannot be stopped midway);
// `data-kind` says which it is, and goes when the screen is hidden.
// The time left is the pace since this step began, so a slow start (models
// loading) does not stretch the estimate for the rest.
const scoreEta = { step: null, t0: 0, i0: 0 };

function showScoreProgress({ step, title, idx, total, current, message }) {
  // Before the photos are counted the scorer reports what it is doing in the
  // file's place ("Preparing RAW previews… (3/6)"): that is the status line.
  if (!total && current) { message = current; current = null; }
  const steps = ["scanning", "scoring", "clustering", "loading"];
  const at = steps.indexOf(step);
  $$("#score-progress .score-steps li").forEach((li, i) => {
    li.classList.toggle("done", at > i);
    li.classList.toggle("now", at === i);
  });
  $("#score-title").textContent = title;
  const pct = total ? Math.min(100, 100 * idx / total) : 0;
  $("#score-bar-fill").style.width = pct.toFixed(1) + "%";
  $("#score-bar-fill").parentElement.classList.toggle("busy", !total);
  $("#score-progress-text").textContent = total
    ? tr`${idx.toLocaleString()} of ${total.toLocaleString()}` : (trs(message) || tr("Starting…"));
  const now = performance.now();
  if (scoreEta.step !== step || idx < scoreEta.i0) Object.assign(scoreEta, { step, t0: now, i0: idx });
  const done = idx - scoreEta.i0, secs = (now - scoreEta.t0) / 1000;
  let eta = "";
  if (total && done >= 3 && secs > 2) {
    const left = (total - idx) * secs / done;
    eta = left < 60 ? tr("under a minute left") : tr`about ${Math.round(left / 60)} min left`;
  }
  $("#score-eta").textContent = eta;
  $("#score-current").textContent = current ? basename(current) : "";
}

function startScoreProgress(kind) {
  $("#score-progress").dataset.kind = kind;
  $("#score-stop").disabled = false;
  setBtnLabel($("#score-stop"), tr("Stop"));
  $("#score-eta").textContent = "";
  scoreEta.step = null;
  $("#score-progress").classList.remove("hidden");
}

function bindScoreProgress() {
  $("#score-stop").addEventListener("click", async () => {
    const url = $("#score-progress").dataset.kind === "rescore" ? "/api/score/cancel" : "/api/open/cancel";
    $("#score-stop").disabled = true;
    setBtnLabel($("#score-stop"), tr("Stopping…"));
    const res = await fetch(url, { method: "POST" });
    if (!res.ok) throw new Error(`stop failed: ${res.status}`);
  });
  new MutationObserver(() => {
    const box = $("#score-progress");
    if (box.classList.contains("hidden")) { delete box.dataset.kind; $("#score-eta").textContent = ""; }
  }).observe($("#score-progress"), { attributes: true, attributeFilter: ["class"] });
}


// `mode` "add": the new photos being added (/api/photos/add), which shares the
// re-score's progress and Stop.
function pollScoreStatus(mode = "rescore") {
  if (scorePollTimer) clearInterval(scorePollTimer);
  let finished = false;
  const tick = async () => {
    if (finished) return;
    const res = await fetch("/api/score/status", { cache: "no-store" });
    if (!res.ok) { console.warn("score status fetch failed", res.status); return; }
    const s = await res.json();
    const grouping = s.phase === "grouping";
    showScoreProgress({
      step: grouping ? "clustering" : "scoring",
      title: grouping ? tr("Grouping faces and subjects…")
        : mode === "add" ? tr`Adding ${s.total ? plural(s.total, "new photo") : tr("new photos")}…`
        : tr`Re-scoring ${plural(state.photos.length, "photo")}…`,
      idx: s.idx, total: s.total, current: grouping ? null : s.current,
      message: grouping ? s.current : null,
    });
    if (!s.running) {
      finished = true;
      clearInterval(scorePollTimer);
      scorePollTimer = null;
      if (s.cancelled) {
        // Stopped while scoring: the project is as it was. While grouping:
        // scored, with the groups still to make (the People panel's group).
        $("#score-progress").classList.add("hidden");
        await loadDb();
        renderSidebar();
        renderPeopleChips();
        renderMain();
        return;
      }
      if (s.error) {
        $("#score-progress").classList.add("hidden");
        tell(tr("The scoring failed"), trs(s.error));
        return;
      }
      const prevScene = state.selectedScene;
      await loadDb();
      const totalFaces = state.photos.reduce((s, p) => s + (p.faces?.length || 0), 0);
      const groups = state.subjects.vehicles.length;
      $("#score-title").textContent = mode === "add"
        ? tr`Added ${plural(s.added || 0, "photo")}` : tr`Scored ${plural(state.photos.length, "photo")}`;
      $("#score-bar-fill").style.width = "100%";
      // Scoring throws the groups away and rebuilds them in the same run, so the
      // summary reports both rather than telling anyone to press another button.
      $("#score-progress-text").textContent =
        tr`${totalFaces} faces · ${state.people.length} people`
        + (groups ? tr` · ${groups} subject groups` : "");
      $("#score-current").textContent = tr("Click anywhere to dismiss");
      $("#score-eta").textContent = "";
      delete $("#score-progress").dataset.kind;   // done: no steps, no Stop
      const dismiss = () => {
        $("#score-progress").classList.add("hidden");
        $("#score-progress").removeEventListener("click", dismiss);
        $("#score-title").textContent = tr("Scoring photos…");
        renderSidebar();
        renderPeopleChips();
        loadSubjects();          // the grouping pass rewrote these
        if (prevScene && state.byScene.has(prevScene)) selectScene(prevScene);
        else if (state.sceneOrder.length) selectScene(state.sceneOrder[0]);
        else renderMain();
        checkChanges({ force: true });
      };
      $("#score-progress").addEventListener("click", dismiss);
      setTimeout(dismiss, 4000);
    }
  };
  tick();
  scorePollTimer = setInterval(tick, 250);
}

// ---------- landing / project switching ----------
async function fetchState() {
  const res = await fetch("/api/state", { cache: "no-store" });
  if (!res.ok) throw new Error("state fetch failed: " + res.status);
  return res.json();
}

// ---------- workspaces ----------
// `firstRun` is the server saying no workspace has ever been chosen; the list
// then holds only the default it suggests, which does not exist on disk yet.
// location: where new projects go, "workspace" or "photos" (Preferences).
// missing: listed workspaces whose folder is not there (moved, or unplugged).
const workspaceState = { current: null, list: [], firstRun: false, defaultDir: null, sep: "/",
  location: "workspace", missing: [] };

async function loadWorkspaces() {
  let read = false;
  try {
    const res = await fetch("/api/workspaces", { cache: "no-store" });
    read = res.ok;
    if (res.ok) {
      const d = await res.json();
      workspaceState.list = d.workspaces || [];
      workspaceState.current = d.current || (workspaceState.list[0] || null);
      workspaceState.firstRun = !!d.first_run;
      workspaceState.defaultDir = d.default || null;
      workspaceState.sep = d.sep || "/";
      workspaceState.location = d.project_location || "workspace";
      workspaceState.missing = d.missing || [];
    }
  } catch {}
  renderOnboarding();
  renderWorkspaceSelect();
  loadWorkspaceProjects();
  renderSettingsLost(read);
}

// The app's settings, where the project list is, were lost: say so, and offer the
// copy that has it. `read` is whether the settings could be read just now.
async function renderSettingsLost(read) {
  const el = $("#settings-lost");
  let text = "", acts = [], copy = null;
  if (!read) {
    text = tr("The app's settings could not be read, so the project list is not shown. Nothing was changed. "
      + "Close other programs that may be using them and try again.");
    acts = [["retry", tr("Try again")]];
  } else {
    const res = await fetch("/api/settings/copy", { cache: "no-store" });
    if (!res.ok) throw new Error("settings copy: " + res.status);
    const d = await res.json();
    copy = d.copy;
    const aside = d.damaged && tr`The app's settings could not be read, so that file was set aside
      as ${basename(d.damaged)}. `;
    if (copy) {
      const has = [copy.projects && plural(copy.projects, "project"), copy.presets && plural(copy.presets, "preset")]
        .filter(Boolean).join(tr(" and "));
      const when = new Date(copy.saved_at).toLocaleDateString(UI_LOCALE, { day: "numeric", month: "long", year: "numeric" });
      text = tr`${aside || tr("Your project list is empty. ")}There is a copy of it
        from ${when}${has ? tr` with ${has}` : ""}.`;
      acts = [["dismiss", tr("Not now")], ["restore", tr("Restore")]];
    } else if (aside) {
      text = tr`${aside}Your projects are safe in their own folders: choose the folder that holds them as the
        workspace, or look for those kept with their photos.`;
      acts = [["find", tr("Find projects…")], ["dismiss", tr("OK")]];
    }
  }
  el.classList.toggle("hidden", !text);
  el.innerHTML = text && `<div>${icon("warning")}<span>${escapeHtml(text)}</span>${acts.map(([act, label]) =>
    `<button type="button" data-act="${act}"${act === "restore" ? ' class="primary"' : ""}>${label}</button>`).join("")}</div>`;
  const on = (act, fn) => el.querySelector(`[data-act="${act}"]`)?.addEventListener("click", fn);
  on("retry", loadWorkspaces);
  on("find", findProjects);
  on("dismiss", async () => { await postJSON("/api/settings/copy/dismiss", {}); loadWorkspaces(); });
  on("restore", async () => {
    try {
      await postJSON("/api/settings/copy/restore", { name: copy.name });
    } catch (e) { tell(tr("The copy was not restored"), e.message); return; }
    showLanding();
    showLandingToast(tr("Your project list and presets are back, with what was added since."));
  });
}

async function inspectFolder(path, workspace = null) {
  const res = await fetch("/api/folder/inspect", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path, workspace }),
  });
  if (!res.ok) throw new Error("folder inspect failed: " + res.status);
  return res.json();
}

function plural(n, word) {
  return pluralPhrase(n, word, `${word}s`);
}

// For a phrase whose verb agrees too: pluralPhrase(2, "file is", "files are").
function pluralPhrase(n, one, many) {
  // Another language is given the phrase for many, and says what it needs with it.
  return trOf(`{0} ${many}`, [n.toLocaleString()]) ?? `${n.toLocaleString()} ${n === 1 ? one : many}`;
}

// Why a folder makes a poor workspace, or null if it is fine. The mistake this
// is for is choosing the photo folder itself, which would put every project
// among the photos.
function workspaceProblem(info) {
  if (info.is_project) {
    return tr("This is a single project's folder. Choose the folder that holds "
      + "your projects instead, such as the one it sits in.");
  }
  const n = info.photos + info.raws;
  if (n > 0 && info.projects === 0) {
    return tr`This folder already holds ${info.truncated ? tr("at least ") : ""}${plural(n, "photo")}. The
      projects folder should be separate from your photos, since the app writes its own files into it. An empty
      or new folder is best.`;
  }
  return null;
}

// ---------- how projects work: an animated explainer ----------
// Workspaces and projects are the one idea a new user has to get before the app
// is usable, and a paragraph did not carry it. This plays it out as a small
// animated scene: the photo folder, the workspace beside it, a project pointing
// back at the photos, the work flowing into the project, and what deleting and
// exporting do. Each element carries the scenes it is shown in (data-from,
// data-until); CSS transitions do the moving.
const EXPLAINER_SCENES = [
  { title: tr("Your photos stay where they are"),
    text: tr("In a folder on your computer, a memory card or an external drive. The app reads them and never moves, renames or changes them.") },
  { title: tr("A workspace is a folder for projects"),
    text: tr("One folder the app writes its own files into, kept apart from your photos. By default it is Pickapicka-Projects in your home folder.") },
  { title: tr("Each shoot is a project"),
    text: tr("A project points at the folder of one shoot. Nothing is copied: it only remembers where the photos are.") },
  { title: tr("The project keeps your work"),
    text: tr("Your picks, edits, thumbnails and the people it found are saved inside the project, so the photo folder stays exactly as it was.") },
  { title: tr("More shoots, more projects"),
    text: tr("Every project goes into the same workspace, so the start screen lists all of them. Open one and carry on where you left off.") },
  { title: tr("Deleting a project is safe"),
    text: tr("Only the project's folder is set aside (renamed, so it can be brought back). The photos it pointed at are not touched.") },
  { title: tr("When you are done, export"),
    text: tr("Export picks copies the photos you chose, with your edits applied, into a folder of your choice. The originals stay as they were.") },
];
const EXPLAINER_STEP_MS = 5200;

const EXPLAINER_HTML = `
<div class="explainer" data-scene="0">
  <div class="ex-stage">
    <div class="ex-label ex-label-drive" data-from="0">${tr("On your drive")}</div>
    <div class="ex-label ex-label-ws" data-from="1">${tr("Workspace")}</div>

    <div class="ex-folder ex-photos ex-photos-a" data-from="0">
      <div class="ex-name">${icon("folder")}<span>2026-05-wedding</span></div>
      <div class="ex-thumbs">${"<i></i>".repeat(6)}</div>
      <div class="ex-badge ex-lock" data-from="3">${icon("check")}${tr("never changed")}</div>
    </div>
    <div class="ex-folder ex-photos ex-photos-b" data-from="4" data-until="5">
      <div class="ex-name">${icon("folder")}<span>2026-06-trip</span></div>
      <div class="ex-thumbs">${"<i></i>".repeat(4)}</div>
      <div class="ex-badge ex-lock" data-from="5" data-until="5">${icon("check")}${tr("untouched")}</div>
    </div>
    <div class="ex-folder ex-exports" data-from="6">
      <div class="ex-name">${icon("download")}<span>${tr("Exports")}</span></div>
      <div class="ex-thumbs">${"<i></i>".repeat(3)}</div>
    </div>

    <div class="ex-ws" data-from="1">
      <div class="ex-name">${icon("folder")}<span>Pickapicka-Projects</span></div>
      <div class="ex-project ex-project-a" data-from="2">
        <div class="ex-name">${icon("open")}<span>2026-05-wedding</span></div>
        <div class="ex-chips">
          <span data-from="3">${icon("check")}${tr("picks")}</span>
          <span data-from="3">${icon("pencil")}${tr("edits")}</span>
          <span data-from="3">${icon("boxes")}${tr("thumbnails")}</span>
          <span data-from="3">${icon("person")}${tr("people")}</span>
        </div>
      </div>
      <div class="ex-project ex-project-b" data-from="4" data-until="5">
        <div class="ex-name">${icon("open")}<span class="ex-live">2026-06-trip</span><span class="ex-gone">2026-06-trip.deleted</span></div>
      </div>
    </div>

    <svg class="ex-links" viewBox="0 0 600 300" preserveAspectRatio="none" aria-hidden="true">
      <defs><marker id="ex-arrow-@" class="ex-mark" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
        <path d="M0,0 L8,4 L0,8 z" /></marker>
        <marker id="ex-arrow-out-@" class="ex-mark-out" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
        <path d="M0,0 L8,4 L0,8 z" /></marker></defs>
      <path class="ex-link ex-link-a" data-from="2" d="M352,86 C300,86 290,78 244,78" marker-end="url(#ex-arrow-@)" />
      <path class="ex-link ex-link-b" data-from="4" data-until="4" d="M352,208 C300,208 290,214 244,214" marker-end="url(#ex-arrow-@)" />
      <path class="ex-link ex-link-out" data-from="6" d="M352,112 C300,150 290,200 244,214" marker-end="url(#ex-arrow-out-@)" />
    </svg>
    <div class="ex-tag ex-tag-a" data-from="2" data-until="3">${tr("points to")}</div>
    <div class="ex-tag ex-tag-out" data-from="6">${tr("copies picks")}</div>
  </div>
  <div class="ex-caption">
    <div class="ex-step"></div>
    <h4 class="ex-title"></h4>
    <p class="ex-text"></p>
  </div>
  <div class="ex-controls">
    <button type="button" class="ex-back" aria-label="${tr("Previous")}">${icon("left")}</button>
    <span class="ex-dots"></span>
    <button type="button" class="ex-next" aria-label="${tr("Next")}">${icon("right")}</button>
    <span class="spacer"></span>
    <button type="button" class="ex-play quiet"></button>
  </div>
</div>`;

let explainerCount = 0;

function mountExplainer(host, { autoplay = true } = {}) {
  // Marker ids per instance: the landing and the dialog can both hold one, and
  // a url(#id) that resolves into the hidden one draws no arrowhead at all.
  host.innerHTML = EXPLAINER_HTML.replaceAll("-@", `-${++explainerCount}`);
  const root = host.querySelector(".explainer");
  const items = [...root.querySelectorAll("[data-from]")];
  const last = EXPLAINER_SCENES.length - 1;
  const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  let scene = 0, timer = null;
  root.querySelector(".ex-dots").innerHTML = EXPLAINER_SCENES.map((_, i) =>
    `<button type="button" data-scene="${i}" aria-label="${tr`Scene ${i + 1}`}"></button>`).join("");

  const show = (n) => {
    scene = Math.max(0, Math.min(last, n));
    root.dataset.scene = scene;
    for (const el of items) {
      const from = Number(el.dataset.from), until = el.dataset.until == null ? last : Number(el.dataset.until);
      el.classList.toggle("on", scene >= from && scene <= until);
    }
    root.classList.toggle("deleted", scene === 5);
    const sc = EXPLAINER_SCENES[scene];
    root.querySelector(".ex-step").textContent = `${scene + 1} / ${last + 1}`;
    root.querySelector(".ex-title").textContent = sc.title;
    root.querySelector(".ex-text").textContent = sc.text;
    root.querySelectorAll(".ex-dots button").forEach((b, i) => b.classList.toggle("on", i === scene));
    root.querySelector(".ex-back").disabled = scene === 0;
    root.querySelector(".ex-next").disabled = scene === last;
  };
  const stop = () => {
    clearInterval(timer);
    timer = null;
    root.querySelector(".ex-play").textContent = scene === last ? tr("Replay") : tr("Play");
  };
  const play = () => {
    if (scene === last) show(0);
    clearInterval(timer);
    timer = setInterval(() => { if (scene >= last) stop(); else show(scene + 1); }, EXPLAINER_STEP_MS);
    root.querySelector(".ex-play").textContent = tr("Pause");
  };
  root.querySelector(".ex-back").addEventListener("click", () => { stop(); show(scene - 1); });
  root.querySelector(".ex-next").addEventListener("click", () => { stop(); show(scene + 1); });
  root.querySelector(".ex-dots").addEventListener("click", (e) => {
    const b = e.target.closest("[data-scene]");
    if (b) { stop(); show(Number(b.dataset.scene)); }
  });
  root.querySelector(".ex-play").addEventListener("click", () => (timer ? stop() : play()));
  show(0);
  // The first frame is drawn with nothing on, then the first scene switches
  // on, so even scene 1 animates in rather than appearing.
  items.forEach((el) => el.classList.remove("on"));
  requestAnimationFrame(() => requestAnimationFrame(() => show(0)));
  if (autoplay && !still) play(); else stop();
  return { stop, play, show };
}

let modalExplainer = null;

function openExplainer() {
  $("#explainer-modal").classList.remove("hidden");
  modalExplainer = mountExplainer($("#modal-explainer"));
}

function closeExplainer() {
  if (modalExplainer) modalExplainer.stop();
  modalExplainer = null;
  $("#explainer-modal").classList.add("hidden");
}

function bindExplainer() {
  $$(".explainer-open").forEach((b) => b.addEventListener("click", (e) => {
    e.preventDefault();
    openExplainer();
  }));
  $("#explainer-close").addEventListener("click", closeExplainer);
  $("#explainer-modal").addEventListener("click", (e) => {
    if (e.target.id === "explainer-modal") closeExplainer();
  });
}

// ---------- first-launch onboarding ----------
const onboardState = { pending: null };

let onboardExplainer = null;

function renderOnboarding() {
  const first = workspaceState.firstRun;
  $("#onboard").classList.toggle("hidden", !first);
  $("#workspace-card").classList.toggle("hidden", first);
  $("#projects-card").classList.toggle("hidden", first);
  $("#landing-new-project").classList.toggle("hidden", first);
  if (!first) {
    if (onboardExplainer) { onboardExplainer.stop(); onboardExplainer = null; }
    return;
  }
  if (!onboardExplainer) onboardExplainer = mountExplainer($("#onboard-explainer"));
  $("#onboard-default").textContent = workspaceState.defaultDir || "";
  $("#onboard-warning").classList.add("hidden");
  $("#onboard-choice").classList.remove("hidden");
  $("#onboard-status").textContent = "";
}

async function onboardBrowse() {
  const status = $("#onboard-status");
  status.textContent = BROWSE_WAITING;
  const res = await fetch("/api/browse-folder", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ initial: dirname(workspaceState.defaultDir) || null, purpose: "workspace" }),
  });
  const result = res.ok ? await res.json() : {};
  status.textContent = result.error ? tr`Browse failed: ${trs(result.error)}` : "";
  if (result.path) await onboardChoose(result.path);
}

async function onboardChoose(dir) {
  if (!dir) return;
  const info = await inspectFolder(dir);
  const problem = workspaceProblem(info);
  if (problem) {
    onboardState.pending = dir;
    $("#onboard-warning-text").textContent = problem;
    $("#onboard-warning-path").textContent = info.path;
    $("#onboard-warning").classList.remove("hidden");
    $("#onboard-choice").classList.add("hidden");
    return;
  }
  await commitOnboardWorkspace(dir, info.projects);
}

async function commitOnboardWorkspace(dir, existingProjects = 0) {
  const status = $("#onboard-status");
  const res = await fetch("/api/workspaces", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ dir }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    status.textContent = tr`Could not use that folder: ${errText(err, res)}`;
    return;
  }
  onboardState.pending = null;
  await loadWorkspaces();
  // A folder that already has projects was chosen to get back to them, so the
  // list is the next step; otherwise it is making the first one.
  if (!existingProjects) openWizard({ first: true });
}

function renderWorkspaceSelect() {
  const sel = $("#workspace-select");
  sel.innerHTML = workspaceState.list
    .map((w) => `<option value="${escapeAttr(w)}">${escapeHtml(basename(w) || w)}</option>`)
    .join("");
  if (workspaceState.current) sel.value = workspaceState.current;
  $("#workspace-path").textContent = workspaceState.current || "";
  setBtnLabel($("#workspace-btn"), workspaceState.current ? basename(workspaceState.current) : tr("Workspace"));
  $("#workspace-btn").title = tr`Workspace: ${workspaceState.current || tr("none")}`;
  $("#workspace-forget").style.display = workspaceState.list.length > 1 ? "" : "none";
}

async function switchWorkspace(dir) {
  if (!dir) return;
  await fetch("/api/workspaces/current", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ dir }),
  }).catch(() => {});
  workspaceState.current = dir;
  $("#workspace-path").textContent = dir;
  setBtnLabel($("#workspace-btn"), basename(dir));
  $("#workspace-btn").title = tr`Workspace: ${dir}`;
  loadWorkspaceProjects();
}

// A folder chosen to be a workspace, checked as one (not a photo folder, not
// a single project); null when nothing was chosen or the warning declined.
async function browseWorkspaceFolder() {
  const res = await fetch("/api/browse-folder", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ initial: workspaceState.current || null, purpose: "workspace" }),
  });
  const result = res.ok ? await res.json() : {};
  if (!result.path) return null;
  const problem = workspaceProblem(await inspectFolder(result.path));
  if (problem && !(await sure(tr("Use this folder as a workspace?"), `${problem}\n\n${result.path}`, tr("Use it anyway"),
      { danger: true }))) return null;
  return result.path;
}

// Ask which workspace something goes to: one of the list (but `exclude`), or
// another folder. The workspace's folder name labels it, with its parent's
// when two are named alike. Null on Cancel.
async function pickWorkspace(title, body, exclude = []) {
  const options = workspaceState.list.filter((w) => !exclude.includes(w));
  const names = options.map((w) => basename(w));
  const label = (w, i) => {
    const name = names.filter((n) => n === names[i]).length > 1
      ? `${basename(w.replace(/[\\/][^\\/]*$/, ""))}/${names[i]}` : names[i];
    return w === workspaceState.current ? tr`${name} (current)` : name;
  };
  const go = await askChoice(title, body, [{ id: "cancel", label: tr("Cancel") }]
    .concat(options.map((w, i) => ({ id: `ws${i}`, label: label(w, i) })))
    .concat([{ id: "other", label: tr("Other folder…") }]), { stack: true });
  if (go === "cancel") return null;
  if (go === "other") return browseWorkspaceFolder();
  return options[Number(go.slice(2))];
}

async function addWorkspace() {
  const status = $("#landing-status");
  status.textContent = BROWSE_WAITING;
  try {
    const dir = await browseWorkspaceFolder();
    status.textContent = "";
    if (!dir) return;
    const add = await fetch("/api/workspaces", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dir }),
    });
    if (!add.ok) { status.textContent = tr("Could not add workspace."); return; }
    const d = await add.json();
    workspaceState.list = d.workspaces || [];
    workspaceState.current = d.current;
    status.textContent = "";
    renderWorkspaceSelect();
    loadWorkspaceProjects();
  } catch (e) { status.textContent = tr`Error: ${e.message}`; }
}

async function forgetWorkspace() {
  if (!workspaceState.current) return;
  if (!(await sure(tr`Take ${basename(workspaceState.current)} off the list?`,
      tr`${workspaceState.current}\n\nThe folder and its projects stay as they are.`, tr("Take off the list")))) return;
  const res = await fetch("/api/workspaces/forget", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ dir: workspaceState.current }),
  });
  if (!res.ok) return;
  const d = await res.json();
  workspaceState.list = d.workspaces || [];
  workspaceState.current = d.current;
  renderWorkspaceSelect();
  loadWorkspaceProjects();
}

async function loadWorkspaceProjects() {
  const wrap = $("#workspace-projects");
  wrap.innerHTML = `<div class="recents-empty">${tr("Loading…")}</div>`;
  let projects = [];
  try {
    const q = workspaceState.current ? `?workspace=${encodeURIComponent(workspaceState.current)}` : "";
    const res = await fetch("/api/workspaces/projects" + q, { cache: "no-store" });
    if (res.ok) {
      const d = await res.json();
      // Projects kept with their photos belong to no workspace, so every
      // workspace lists them.
      projects = (d.projects || []).concat(d.with_photos || []);
    }
  } catch {}
  renderProjectGrid(projects);
}

// "3 days ago", for when a project was last opened.
function sinceText(iso) {
  if (!iso) return tr("Not opened yet");
  const s = (Date.now() - new Date(iso).getTime()) / 1000;
  if (s < 90) return tr("Opened just now");
  const m = s / 60, h = m / 60, d = h / 24;
  if (m < 60) return tr`Opened ${Math.round(m)} min ago`;
  if (h < 24) return tr`Opened ${plural(Math.round(h), "hour")} ago`;
  if (d < 2) return tr("Opened yesterday");
  if (d < 30) return tr`Opened ${Math.round(d)} days ago`;
  return tr`Opened ${new Date(iso).toLocaleDateString(UI_LOCALE)}`;
}

let lastProjects = [];

// Selecting projects, to merge or move them: a set of project_dirs.
const projectSel = { on: false, dirs: new Set() };

function renderProjectGrid(projects) {
  lastProjects = projects;
  const wrap = $("#workspace-projects");
  wrap.innerHTML = "";
  wrap.classList.toggle("selecting", projectSel.on);
  const present = new Set(projects.map((p) => p.project_dir));
  for (const d of [...projectSel.dirs]) if (!present.has(d)) projectSel.dirs.delete(d);
  syncProjectSelbar();
  renderProjectsBanner(projects);
  $("#workspace-proj-count").textContent = projects.length || "";
  if (!projects.length) {
    wrap.innerHTML = `<div class="project-empty">
      <p>${tr`No projects here yet. Make one per shoot: choose the folder its photos
      are in, and scoring starts straight away.`}</p>
      <button type="button" class="primary" id="project-empty-new">${icon("plus")} ${tr("New project")}</button>
    </div>`;
    $("#project-empty-new").addEventListener("click", () => openWizard());
    return;
  }
  const by = $("#projects-sort").value;
  const sorted = projects.slice().sort((a, b) =>
    by === "name" ? a.name.localeCompare(b.name)
    : by === "photos" ? b.photos - a.photos
    : (b.opened_at || "").localeCompare(a.opened_at || "") || a.name.localeCompare(b.name));

  wrap.classList.toggle("few", sorted.length <= 3);
  for (const [i, p] of sorted.entries()) {
    // The one last worked on is the one most likely wanted, so it is shown large.
    const lead = i === 0 && by === "opened" && sorted.length > 3 && p.opened_at && p.photos_exist;
    const card = document.createElement("div");
    card.className = "project-card" + (lead ? " lead" : "") + (p.photos_exist ? "" : " missing")
      + (projectSel.dirs.has(p.project_dir) ? " selected" : "");
    card.title = [p.photo_dir, p.location === "photos" ? tr("The project is kept with its photos") : "",
                  p.scored_at && !p.project_missing ? tr`${p.decided} of ${p.photos} decided` : ""]
      .filter(Boolean).join("\n");
    const left = p.photos - p.decided;
    const facts = p.project_missing ? tr("Not found")
      : !p.scored_at ? tr("Not scored yet")
      : [plural(p.photos, "photo"), p.picks ? plural(p.picks, "pick") : "",
         !p.photos ? "" : left === 0 ? tr("all decided") : left === p.photos ? "" : tr`${left} left`].filter(Boolean).join(tr(", "));
    const cover = p.cover
      ? `<img loading="lazy" alt="" src="/api/projects/cover?project_dir=${encodeURIComponent(p.project_dir)}&rel=${encodeURIComponent(p.cover)}" />`
      : `<span class="project-cover-empty">${icon("folder")}</span>`;
    const lost = p.project_missing || !p.photos_exist;
    card.innerHTML = `
      <span class="project-cover">${cover}</span>
      ${p.strip ? stripSvg(p.strip, lead ? 480 : 220) : ""}
      <span class="project-body">
        <button type="button" class="project-name">${escapeHtml(p.name)}</button>
        <span class="project-meta">${facts}</span>
        ${lost ? `<span class="project-missing"${p.drive_missing
            ? ` title="${tr`On ${escapeHtml(p.drive_missing)}, which is not
              connected`}"` : ""}>${icon("warning")} <span>${p.drive_missing
            ? tr("Drive not connected.") : p.project_missing ? tr("Photo folder moved.") : tr("Photos not found.")} `
            + `${p.project_missing ? tr("Click to find it.") : tr("Click to re-link.")}</span></span>`
          : `<span class="project-foot"><span>${sinceText(p.opened_at)}</span>${
              p.location === "photos" ? `<span>${tr("With its photos")}</span>` : ""}</span>`}
      </span>
      <button class="project-del" type="button" aria-label="${tr("Delete this project")}"
        title="${tr("Delete this project (photos are kept)")}">${icon("trash")}</button>`;
    // The name is the button, for the keyboard; the whole card takes the click.
    card.addEventListener("click", () => {
      if (projectSel.on) {
        if (projectSel.dirs.has(p.project_dir)) projectSel.dirs.delete(p.project_dir);
        else projectSel.dirs.add(p.project_dir);
        card.classList.toggle("selected", projectSel.dirs.has(p.project_dir));
        syncProjectSelbar();
      } else if (p.project_missing) {
        openRelinkModal({ project_dir: p.project_dir, photo_dir: p.photo_dir, drive_missing: p.drive_missing });
      } else {
        openProjectByDir(p.project_dir);
      }
    });
    card.querySelector(".project-del").addEventListener("click", (e) => {
      e.stopPropagation();   // don't open the project we're deleting
      deleteProject(p);
    });
    wrap.appendChild(card);
  }
}

function syncProjectSelbar() {
  $("#projects-selbar").classList.toggle("hidden", !projectSel.on);
  $("#projects-select").classList.toggle("hidden", projectSel.on);
  const sel = lastProjects.filter((p) => projectSel.dirs.has(p.project_dir));
  const n = sel.length;
  $("#projects-selcount").textContent = n ? tr`${plural(n, "project")} selected` : tr("Click projects to select them.");
  $("#projects-merge").disabled = n < 2 || sel.some((p) => !p.photos_exist);
  $("#projects-to-photos").disabled = !sel.some((p) => p.location !== "photos" && p.photos_exist);
  $("#projects-to-workspace").disabled = !sel.some((p) => !p.project_missing);
}

function setProjectSelecting(on) {
  projectSel.on = on;
  projectSel.dirs.clear();
  renderProjectGrid(lastProjects);
}

async function postJSON(url, body) {
  const res = await fetch(url, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const d = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(errText(d, res));
  return d;
}

// Move projects to "photos" or "workspace" and say what happened to each; a
// read-only photo folder fails on its own without stopping the rest.
async function moveProjects(dirs, location, workspace = workspaceState.current) {
  const out = await postJSON("/api/projects/move", {
    project_dirs: dirs, location, workspace_dir: workspace,
  });
  const moved = out.results.filter((r) => r.moved_to).length;
  const failed = out.results.filter((r) => r.error);
  if (failed.length) {
    tell(tr`${pluralPhrase(failed.length, "project was", "projects were")} not moved`,
      (moved ? tr`${plural(moved, "project")} moved. These did not:\n\n` : "")
      + failed.map((r) => `${r.name}: ${trs(r.error)}`).join("\n"));
  } else if (moved) {
    const n = plural(moved, "project");
    showLandingToast(location === "photos" ? tr`Moved ${n} into their photo
      folders` : tr`Moved ${n} to ${basename(workspace)}`);
  }
  workspaceState.list = out.workspaces || workspaceState.list;
  renderWorkspaceSelect();
  await loadWorkspaceProjects();
  await renderRecents();
  return moved;
}

async function moveSelectedProjects(location) {
  // Into a workspace, any project can go, one already in a workspace too;
  // the server skips one that is already there.
  const dirs = lastProjects
    .filter((p) => projectSel.dirs.has(p.project_dir) && !p.project_missing
      && (location === "workspace" || (p.location !== "photos" && p.photos_exist)))
    .map((p) => p.project_dir);
  if (!dirs.length) return;
  let workspace = workspaceState.current;
  if (location === "workspace") {
    workspace = await pickWorkspace(tr("Move to workspace"),
      tr`${plural(dirs.length, "project")} ${dirs.length === 1 ? "moves" : "move"} into the workspace you
        choose. Photos are not touched.`);
    if (!workspace) return;
  }
  await moveProjects(dirs, location, workspace);
  setProjectSelecting(false);
}

async function mergeSelectedProjects() {
  const dirs = [...projectSel.dirs];
  let plan;
  try {
    plan = await postJSON("/api/projects/merge/preview", { project_dirs: dirs });
  } catch (e) { tell(tr("These projects cannot be merged"), e.message); return; }
  const lines = [
    tr`A new project over ${plan.root}, with ${plural(plan.photos, "photo")} (the projects
      have ${plan.source_photos.toLocaleString()} together), scored afresh.`,
    tr`Decisions, stars, labels and edits on ${plural(plan.carried, "photo")} are carried across.`,
  ];
  if (plan.conflicts) lines.push(tr`${plural(plan.conflicts, "photo")} marked in more than one project keep the
    most recent call.`);
  if (plan.ignored_dirs.length) lines.push(tr`Left out: ${plan.ignored_dirs.join(tr(", "))}.`);
  if (plan.still_scanned.length) lines.push(tr`Left out of a project but scanned in the merged
    one: ${plan.still_scanned.join(tr(", "))}. Leave them out again with More → Folders.`);
  for (const n of plan.notes.map(trs)) lines.push(n.charAt(0).toUpperCase() + n.slice(1) + ".");
  lines.push(tr("People names are made again. The original projects are kept."));
  const name = await askName(tr("Merge projects"), lines.join("\n\n"), plan.names.join(" + "), tr("Merge"));
  if (name === null) return;
  try {
    await postJSON("/api/projects/merge", {
      project_dirs: dirs, name, workspace_dir: workspaceState.current,
    });
  } catch (e) { tell(tr("The projects were not merged"), e.message); return; }
  setProjectSelecting(false);
  showOpenProgress(tr("Merging projects…"));
}

// The preference for where new projects go, and the offer to move the ones
// already kept the other way so they do not end up split across both. Asked
// before anything is saved, so Cancel leaves the setting as it was.
async function setProjectLocation(location) {
  if (location === workspaceState.location) return;
  const all = await (await fetch("/api/projects/all", { cache: "no-store" })).json();
  // Moving in needs the photo folder to be there; one on an unplugged drive waits.
  const others = all.projects.filter((p) => p.location !== location && !p.project_missing
    && p.project_dir !== all.open && (location !== "photos" || p.photos_exist));
  let move = false;
  if (others.length) {
    const them = others.length === 1 ? "it" : "them";
    const go = await askChoice(tr("Move existing projects?"),
      tr`${plural(others.length, "project")} ${others.length === 1 ? "is" : "are"} kept the other
        way. ${location === "photos" ? tr`Move ${them} into their photo folders too?`
        : tr`Move ${them} to the workspace ${basename(workspaceState.current || "")} too?`} Photos are not
          touched.${all.open && all.projects.some((p) => p.project_dir === all.open && p.location !== location)
        ? tr("\n\nThe open project stays where it is; move it from the project list after closing it.") : ""}`,
      [{ id: "cancel", label: tr("Cancel") },
       { id: "keep", label: tr("Only new projects") },
       { id: "move", label: tr`Move ${plural(others.length, "project")}`, primary: true }]);
    if (go === "cancel") return;
    move = go === "move";
  }
  await postJSON("/api/projects/location", { location });
  workspaceState.location = location;
  $$("#pref-project-location button").forEach((b) => b.classList.toggle("active", b.dataset.loc === location));
  if (move) await moveProjects(others.map((p) => p.project_dir), location);
}

async function deleteProject(p) {
  if (p.project_missing) {
    // Nothing on disk to rename: its photo folder, project inside, moved away.
    if (!(await sure(tr`Take "${p.name}" off the list?`, tr`Its photo folder is no longer
      at\n${p.photo_dir}\n\nNothing is deleted. If the folder turns up, open the project from it
      again.`, tr("Take off the list")))) return;
    await postJSON("/api/projects/delete", { project_dir: p.project_dir });
    await loadWorkspaceProjects();
    await renderRecents();
    return;
  }
  if (!(await sure(tr`Delete the project "${p.name}"?`,
      tr`Your photos are not touched: nothing under\n${p.photo_dir}\nis changed or removed.\n\nThe project's
        folder is renamed to "${p.name}.deleted-…" and leaves this list. Decisions and edits stay inside it, so
        renaming the folder back restores the project.`, tr("Delete project"), { danger: true }))) return;
  const res = await fetch("/api/projects/delete", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ project_dir: p.project_dir }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    tell(tr("The project was not deleted"), errText(err, res));
    return;
  }
  const { name } = await res.json();
  await loadWorkspaceProjects();
  await renderRecents();
  toastProjectDeleted(p.name, name);
}

// A quiet confirmation that says where the folder went: the undo is a rename,
// so the new name is the only thing the user needs.
function toastProjectDeleted(oldName, newName) {
  showLandingToast(tr`Deleted "${oldName}". Its folder is now called ${newName}.`);
}

function showLandingToast(text) {
  const el = $("#landing-toast");
  el.textContent = text;
  el.classList.remove("hidden");
  clearTimeout(showLandingToast.timer);
  showLandingToast.timer = setTimeout(() => el.classList.add("hidden"), 8000);
}

// ---------- relink ----------
// openAfter: open the project once re-linked (false from the banner on the list).
// choices: the projects the banner offers, any of which can be the one re-linked.
const relinkState = { projectDir: null, dbPath: null, openAfter: true, choices: [] };

function openRelinkModal(info, { openAfter = true, choices = [] } = {}) {
  relinkState.openAfter = openAfter;
  relinkState.choices = choices;
  const many = choices.length > 1;
  $("#relink-project-row").classList.toggle("hidden", !many);
  if (many) {
    $("#relink-project").innerHTML = choices.map((p, i) => `<option value="${i}">${escapeHtml(p.name)}`
      + (p.drive_missing ? tr` (on ${escapeHtml(p.drive_missing)}, not connected)` : "") + "</option>").join("");
    $("#relink-project").value = String(choices.indexOf(info));
  }
  $("#relink-hint").textContent = many
    ? tr`${plural(choices.length, "project")} cannot find their photos. Choose one whose photos you know the new
      place of. Once it is re-linked, the others whose photos moved with it are offered too.`
    : tr("This project's photo folder isn't where it used to be (moved, renamed, or on a drive that's "
      + "disconnected). Pick the new location and I'll re-link the photos, matching by folder structure "
      + "first, then by file name for anything that moved around.");
  $("#relink-confirm").textContent = openAfter ? tr("Re-link & open") : tr("Re-link");
  $("#relink-new").value = "";
  $("#relink-status").textContent = "";
  relinkShow(info);
  $("#relink-modal").classList.remove("hidden");
}

// The project the dialog re-links: where its photos were, and whether they
// may only be on a drive that is not plugged in.
function relinkShow(info) {
  relinkState.projectDir = info.project_dir || null;
  relinkState.dbPath = info.db_path || null;
  $("#relink-old").textContent =
    (info.photo_dir || "") + (info.jpeg_subdir ? " / " + info.jpeg_subdir : "");
  const drive = info.drive_missing;
  $("#relink-drive").classList.toggle("hidden", !drive);
  if (drive) $("#relink-drive").textContent = tr`${drive} is not connected. If the photos are still on it, plug
    it in and open the project: nothing needs re-linking.`;
}

function closeRelinkModal() { $("#relink-modal").classList.add("hidden"); }

async function confirmRelink() {
  const newDir = $("#relink-new").value.trim();
  if (!newDir) { $("#relink-status").textContent = tr("Pick the new photo folder."); return; }
  $("#relink-confirm").disabled = true;
  $("#relink-status").textContent = tr("Re-linking…");
  const post = (partialOk) => fetch("/api/project/relink", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      project_dir: relinkState.projectDir,
      db_path: relinkState.dbPath,
      new_photo_dir: newDir,
      partial_ok: partialOk,
    }),
  });
  let res = await post(false);
  let rep = res.ok ? await res.json() : null;
  // Only some of the photos are there: nothing is saved until the person says so.
  if (rep && rep.saved === false) {
    const found = rep.resolved + rep.rematched;
    const names = rep.unmatched_names.join(tr(", ")) + (rep.unmatched > rep.unmatched_names.length ? ", …" : "");
    const go = await askChoice(tr("Only some photos are there"),
      tr`${found} of ${plural(rep.total, "photo")} are in ${newDir}. ${rep.unmatched} cannot be found there and
        will stay missing${rep.ambiguous ? tr` (${rep.ambiguous} because more than one file there has the
        name)` : ""}:\n\n${names}`,
      [{ id: "cancel", label: tr("Choose another folder") },
       { id: "go", label: tr`Re-link ${found}`, primary: true }]);
    if (go !== "go") {
      $("#relink-confirm").disabled = false;
      $("#relink-status").textContent = tr("Not re-linked.");
      return;
    }
    res = await post(true);
    rep = res.ok ? await res.json() : null;
  }
  $("#relink-confirm").disabled = false;
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    $("#relink-status").textContent = tr`Failed: ${errText(err, res)}`;
    return;
  }
  closeRelinkModal();
  // Before opening: the others are re-linked while nothing else is running.
  if (rep.others && rep.others.length) await relinkOthers(rep);
  if (!relinkState.openAfter) {
    await loadWorkspaceProjects();
    return;
  }
  // A project kept with its photos is found in the new folder, at a new path.
  if (rep.located) openProjectByDir(rep.project_dir);
  else if (relinkState.projectDir) openProjectByDir(relinkState.projectDir);
  else if (relinkState.dbPath) openLegacyDb({ db_path: relinkState.dbPath, photo_dir: newDir, jpeg_subdir: "" });
}

// One re-link says where a folder of shoots went; offer the other projects
// whose photos were in it and are found in the same place now.
async function relinkOthers(rep) {
  const [was, now] = rep.moved;
  const list = rep.others.map((o) => `• ${o.name}` + (o.found < o.checked
    ? tr` (${o.found} of ${o.checked} photos checked are there)` : "")).join("\n");
  const go = await askChoice(tr("Re-link the others too?"),
    tr`Photos that were in ${was} are in ${now} now. ${plural(rep.others.length, "other project")} had ${rep.others.length === 1 ? "its" : "their"} photos there too:\n\n${list}`,
    [{ id: "cancel", label: tr("Just this one") },
     { id: "all", label: tr`Re-link ${plural(rep.others.length, "project")}`, primary: true }]);
  if (go !== "all") return;
  const out = await postJSON("/api/projects/relink-many", {
    items: rep.others.map((o) => ({ project_dir: o.project_dir, new_photo_dir: o.new_photo_dir })),
  });
  const failed = out.results.filter((r) => r.error);
  if (failed.length) tell(tr`${pluralPhrase(failed.length, "project was", "projects were")} not re-linked`,
    failed.map((r) => `${r.name}: ${trs(r.error)}`).join("\n"));
  else showLandingToast(tr`Re-linked ${plural(out.results.length + 1, "project")}`);
}

// The workspace's folder moved: point to its new place.
async function locateWorkspace(old) {
  const dir = await browseWorkspaceFolder();
  if (!dir) return;
  let out;
  try {
    out = await postJSON("/api/workspaces/relocate", { old, new: dir });
  } catch (e) { tell(tr("That folder cannot be used"), e.message); return; }
  workspaceState.list = out.workspaces || [];
  workspaceState.current = out.current;
  workspaceState.missing = workspaceState.missing.filter((w) => w !== old);
  renderWorkspaceSelect();
  if (prefsOpen()) renderPrefWorkspaces();
  showLandingToast(tr`Found ${plural(out.projects, "project")} in ${basename(dir)}${out.photos_missing ? tr`; ${out.photos_missing} cannot find their photos` : ""}`);
  await loadWorkspaceProjects();
  await renderRecents();
}

// Look under a folder or drive for projects kept with their photos.
async function findProjects() {
  const status = $("#landing-status");
  status.textContent = BROWSE_WAITING;
  const res = await fetch("/api/browse-folder", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ initial: null, purpose: "find" }),
  });
  const picked = res.ok ? await res.json() : {};
  if (!picked.path) { status.textContent = ""; return; }
  status.textContent = tr`Looking for projects in ${picked.path}…`;
  let out;
  try {
    out = await postJSON("/api/projects/find", { root: picked.path });
  } catch (e) { status.textContent = tr`Could not look there: ${e.message}`; return; }
  status.textContent = "";
  const n = (s) => out.results.filter((r) => r.status === s).length;
  const parts = [n("new") && tr`${n("new")} new`, n("moved") && tr`${n("moved")} found again`,
                 n("listed") && tr`${n("listed")} already listed`].filter(Boolean);
  showLandingToast(out.results.length
    ? tr`Found ${plural(out.results.length, "project")}: ${parts.join(tr(", "))}${out.truncated ? tr(". Stopped early; choose a smaller folder to look further.") : ""}`
    : tr`No projects kept with their photos
      in ${basename(out.root)}${out.truncated ? tr(" (stopped early; choose a smaller folder)") : ""}`);
  await loadWorkspaceProjects();
  await renderRecents();
}

// Above the project list, what needs finding again after something moved.
function renderProjectsBanner(projects) {
  const el = $("#projects-banner");
  const rows = [];
  if (workspaceState.current && workspaceState.missing.includes(workspaceState.current)) {
    rows.push([tr`This workspace's folder is not at ${workspaceState.current}. Moved it, or is its drive unplugged?`,
               "locate", tr("Locate…")]);
  }
  const unlinked = projects.filter((p) => !p.project_missing && !p.photos_exist);
  if (unlinked.length) {
    rows.push([tr`${plural(unlinked.length, "project")} cannot
      find ${unlinked.length === 1 ? "its" : "their"} photos.${unpluggedNote(unlinked)} Re-link one, and the
      others that moved with it are found too.`,
               "relink", tr("Re-link…")]);
  }
  const lost = projects.filter((p) => p.project_missing);
  if (lost.length) {
    rows.push([tr`${plural(lost.length, "project")} kept
      with ${lost.length === 1 ? "its" : "their"} photos ${lost.length === 1 ? "is" : "are"} not
      where ${lost.length === 1 ? tr("it was") : tr("they were")}.${unpluggedNote(lost)} Look
      for ${lost.length === 1 ? "it" : "them"} where the photos went.`,
               "find", tr("Find projects…")]);
  }
  el.classList.toggle("hidden", !rows.length);
  el.innerHTML = rows.map(([text, act, label]) =>
    `<div>${icon("warning")}<span>${escapeHtml(text)}</span><button type="button" data-act="${act}">${label}</button></div>`).join("");
  el.querySelector('[data-act="locate"]')?.addEventListener("click", () => locateWorkspace(workspaceState.current));
  el.querySelector('[data-act="find"]')?.addEventListener("click", findProjects);
  el.querySelector('[data-act="relink"]')?.addEventListener("click", () => {
    // Any can be the one re-linked. Offered first, the one opened last, the
    // likeliest to be remembered by where it went, unless its drive is only
    // unplugged.
    const byOpened = unlinked.slice().sort((a, b) => (b.opened_at || "").localeCompare(a.opened_at || ""));
    openRelinkModal(byOpened.find((p) => !p.drive_missing) || byOpened[0],
                    { openAfter: false, choices: byOpened });
  });
}

// Which of `projects` are on a drive that is not plugged in, as a sentence
// for the banner: their photos may not have moved at all.
function unpluggedNote(projects) {
  const off = projects.filter((p) => p.drive_missing);
  if (!off.length) return "";
  const drives = [...new Set(off.map((p) => p.drive_missing))];
  const where = drives.join(tr(", "));
  if (off.length < projects.length) {
    return tr` ${off.length} of them ${off.length === 1 ? "is" : "are"} on a drive that is not connected now
      (${where}).`;
  }
  return off.length === 1 ? tr` It is on a drive that is not connected now (${where}).`
    : tr` All are on a drive that is not connected now (${where}).`;
}

function showLanding() {
  document.body.classList.add("landing-mode");
  $("#landing").classList.remove("hidden");
  loadWorkspaces();
  renderRecents();
}

function hideLanding() {
  document.body.classList.remove("landing-mode");
  $("#landing").classList.add("hidden");
}

async function renderRecents() {
  const wrap = $("#landing-recents");
  wrap.innerHTML = "";
  let recents = [];
  try {
    const res = await fetch("/api/recents", { cache: "no-store" });
    if (res.ok) recents = (await res.json()).recents || [];
  } catch {}
  if (!recents.length) {
    wrap.innerHTML = `<div class="recents-empty">${tr("No recent projects yet.")}</div>`;
    return;
  }
  for (const r of recents) {
    const item = document.createElement("div");
    item.className = "recent-item";
    const opened = r.opened_at ? new Date(r.opened_at).toLocaleString(UI_LOCALE) : "";
    const isProject = r.kind === "project" && r.project_dir;
    const name = r.name || basename(r.photo_dir || r.project_dir || "");
    const pathLine = isProject
      ? `<div class="recent-path">${icon("open")} ${escapeHtml(r.project_dir)}</div>
         <div class="recent-path dim">${tr("photos:")} ${escapeHtml(r.photo_dir || "")}${r.jpeg_subdir ? ` / ${escapeHtml(r.jpeg_subdir)}` : ""}</div>`
      : `<div class="recent-path">${escapeHtml(r.photo_dir || "")}${r.jpeg_subdir ? ` <span class="dim">/ ${escapeHtml(r.jpeg_subdir)}</span>` : ""}</div>`;
    item.innerHTML = `
      <button class="recent-open" type="button">
        <div class="recent-name">${isProject ? "" : `<span class='legacy-tag'>${tr("legacy")}</span> `}${escapeHtml(name)}</div>
        ${pathLine}
        <div class="recent-meta">${opened}</div>
      </button>
      <button class="recent-forget" type="button" title="${tr("Remove from recents")}">×</button>`;
    item.querySelector(".recent-open").addEventListener("click", () => {
      if (isProject) openProjectByDir(r.project_dir);
      else openLegacyDb(r);
    });
    item.querySelector(".recent-forget").addEventListener("click", async () => {
      await fetch("/api/recents/forget", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          project_dir: isProject ? r.project_dir : null,
          db_path: r.db_path || null,
        }),
      });
      renderRecents();
    });
    wrap.appendChild(item);
  }
}

// Paths arrive in the server's own form, so on Windows they use backslashes;
// anything that takes one apart has to accept either separator. Splitting on
// "/" alone turned a Windows photo folder into a project named after its whole
// path, "C__Users_…".
function basename(p) {
  if (!p) return "";
  const s = String(p).replace(/[\\/]+$/, "");
  const i = Math.max(s.lastIndexOf("/"), s.lastIndexOf("\\"));
  return i >= 0 ? s.slice(i + 1) : s;
}
function dirname(p) {
  const s = String(p || "").replace(/[\\/]+$/, "");
  const i = Math.max(s.lastIndexOf("/"), s.lastIndexOf("\\"));
  return i > 0 ? s.slice(0, i) : s;
}
function joinPath(dir, name) {
  const sep = workspaceState.sep || "/";
  return String(dir).replace(/[\\/]+$/, "") + sep + name;
}
function escapeHtml(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

// The dialog belongs to the server process, not the browser, and on Windows it
// can open behind the browser window. Saying so while it is open is what keeps
// "nothing happened" from being the first impression.
const BROWSE_WAITING = tr("A folder window is open. If you can't see it, it may be "
  + "behind this browser window; check the taskbar or Dock.");

async function nativeBrowse(targetInput, status, purpose = "photos") {
  const initial = targetInput.value.trim() || null;
  if (status) status.textContent = BROWSE_WAITING;
  try {
    const res = await fetch("/api/browse-folder", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ initial, purpose }),
    });
    if (!res.ok) {
      if (status) status.textContent = tr`Browse endpoint failed (${res.status}).`;
      return;
    }
    const result = await res.json();
    if (result.path) {
      targetInput.value = result.path;
      targetInput.dispatchEvent(new Event("input", { bubbles: true }));
    }
    if (status) {
      if (result.error) status.textContent = tr`Browse failed: ${trs(result.error)}`;
      else status.textContent = "";
    }
  } catch (err) {
    if (status) status.textContent = tr`Browse network error: ${err.message}`;
  }
}

function showOpenProgress(title) {
  hideLanding();
  $("#landing-status").textContent = "";
  closeWizard();
  $("#score-title").textContent = title;
  startScoreProgress("open");
  $("#score-bar-fill").style.width = "0%";
  $("#score-progress-text").textContent = tr("starting…");
  $("#score-current").textContent = "";
  pollOpenStatus();
}

async function openProjectByDir(projectDir) {
  $("#landing-status").textContent = tr("Opening project…");
  const res = await fetch("/api/project/open", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ project_dir: projectDir }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    if (err.detail && err.detail.missing) {
      // Kept with its photos, and the photo folder moved: ask where to.
      $("#landing-status").textContent = "";
      openRelinkModal(err.detail);
      return;
    }
    $("#landing-status").textContent = "";
    tell(tr("The project did not open"), errText(err, res));
    return;
  }
  showOpenProgress(tr("Opening project…"));
}

async function openLegacyDb(entry) {
  $("#landing-status").textContent = tr("Opening project…");
  const res = await fetch("/api/open", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      photo_dir: entry.photo_dir,
      jpeg_subdir: entry.jpeg_subdir || "",
      db_path: entry.db_path || null,
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    $("#landing-status").textContent = "";
    tell(tr("The project did not open"), errText(err, res));
    return;
  }
  showOpenProgress(tr("Opening project…"));
}

// ---------- inline help ----------
const HELP_CONTENT = {
  "suggestions": tr`
    <h3>How suggestions are made</h3>
    <p>Each photo is compared with the others in its scene: how sharp it is, how
    far its brightness is from the rest, and whether somebody's eyes are shut.
    With subject detection on, a missing, small or off-centre subject counts
    against it too.</p>
    <p>The best 30% are suggested as Pick, the worst 30% as Reject, the rest as
    Review. The photo info panel lists what counted for each one. Nothing is
    decided until you decide it.</p>
    <p class="note">In numbers, badness = (1 − sharpness rank) + 0.3 × how many
    standard deviations its brightness is off + 1 if eyes are shut.</p>`,
  "scene-grouping": tr`
    <h3>How scenes are grouped</h3>
    <p><b>By folder</b>: each folder inside your photo folder is a scene. For
    shoots you have already sorted.</p>
    <p><b>By time gap</b>: a new scene starts wherever you stopped shooting for
    longer than the gap. For an unsorted memory card.</p>
    <p><b>Folder, then time</b>: each folder, split wherever you paused
    (<i>reception · 1</i>, <i>reception · 2</i>). For folders that still run for
    hours.</p>
    <p>Switch whenever you like. Your decisions stay, and only the suggestions
    are worked out again, since they compare photos within a scene.</p>`,
  "people": tr`
    <h3>Put people in order, or leave them out</h3>
    <p>With the grid sorted by <b>People</b>, photos of whoever is higher in the
    <b>Active</b> list come first in each scene. Sorted by <b>Time</b>, the grid
    keeps shooting order.</p>
    <p><b>Exclude</b> takes somebody out of sorting and filtering and hides their
    face in the grid. Their photos still show.</p>
    <p>Grouping the faces again clears the names and the order. Decisions are
    kept.</p>`,
  "hdr": tr`
    <h3>HDR brackets</h3>
    <p>Frames of the same view, shot close together at different exposures, are
    found from the camera's data and merged into one photo.</p>
    <p>The merged photo is scored and culled like any other. Its source frames
    stay on disk and are not shown in the grid.</p>
    <p>If something was put together wrongly, select the frames, <b>Group</b> or
    <b>Ungroup</b> them, then <b>Apply</b> to merge and score again. A bracket
    has 3 to 9 frames.</p>`,
  "layers": tr`
    <h3>Layers</h3>
    <p>A layer is a part of the photo with sliders of its own. Choose what the
    sliders act on at the top: the whole photo, or one layer.</p>
    <p>A layer can be made of several shapes. Each one <b>adds</b> to it, is
    <b>subtracted</b> from it, or <b>intersects</b> it, which keeps only where
    both are. A tonal range that intersects an object selects just its bright
    or its dark parts.</p>
    <p>What a shape covers is tinted red while you make it, until you touch one
    of the layer's sliders. <b>Show mask</b> keeps the tint on.</p>
    <p>Ranges and distances are measured on the ungraded photo, so a selection
    does not move as you change the exposure through it.</p>`,
  "mixer": tr`
    <h3>Colour mixer</h3>
    <p>Eight ranges of hue, blended into each other, so there is no seam between
    orange and yellow. Near-greys are left alone: their hue is noise, and moving
    it would speckle a plain wall.</p>`,
  "picked": tr`
    <h3>Picked colours</h3>
    <p>One colour taken off the photo rather than a slice of the circle: a clear
    blue can take the sky and leave a grey-blue cloud.</p>
    <p>What it catches is read off the photo as shot, so changing the white
    balance later leaves it be. Each one works on what the ones before it
    made.</p>`,
  "grading": tr`
    <h3>Colour grading</h3>
    <p>A hue and a strength for the shadows, the midtones and the highlights.
    The hue is an angle on the wheel, so it can be typed: click its number.
    Adding colour never moves brightness.</p>`,
  "look": tr`
    <h3>Looks</h3>
    <p>A colour table under every slider, as a profile sits under Lightroom's.
    Import a .cube file, or match this photo's colours to another frame of the
    same scene, such as one from a second camera. For the whole photo only.</p>`,
  "film": tr`
    <h3>Film</h3>
    <p>The film's response curve, the way its dyes tint each other, light that
    bleeds warm around bright points, and grain in three crystal sizes. All of
    it is sized to the frame, so the thumbnail and the export look alike, and
    the grain can keep off skin.</p>
    <p>The stocks <b>from film datasheets</b> come as a soft scan or as a print
    on paper, which is punchier and makes dark photos darker. The curve and
    colour sliders start at zero on these and add to the stock.</p>`,
  "heal": tr`
    <h3>Which tool to use</h3>
    <p><b>Spot</b> and <b>Heal</b> borrow grain from a matching place nearby (the
    dashed mark) and blend it in. Right for dust, spots, a stray hair, a wire
    against the sky.</p>
    <p><b>AI fill</b> draws what belongs there: skin, fabric, grass, hair. It is
    a 28 MB download on first use.</p>
    <p><b>Generative</b> redraws larger areas with a diffusion model. It is slow,
    and a 1.9 GB download you choose to make.</p>
    <p><b>Clone</b> copies from a place you choose.</p>
    <p>All of it runs before every other adjustment.</p>`,
  "portrait": tr`
    <h3>Portrait</h3>
    <p>The sliders act on every face found, sized to each, so a headshot and a
    group photo get the same look. A face can also have settings of its own:
    choose it above the sliders, or click it on the photo.</p>`,
  "face-shape": tr`
    <h3>Face shape</h3>
    <p>Moves the points of the face itself. Nothing is painted in, and the
    background beside a moved jaw stretches with it.</p>`,
  "body-shape": tr`
    <h3>Body shape</h3>
    <p>Moves the body under each face by its joints. What is close behind it
    stretches too, so a straight line there can bend.</p>`,
  "lens": tr`
    <h3>Lens and perspective</h3>
    <p>Undoes what the lens and the camera's angle did, before everything else.
    Masks and repairs are placed on the corrected picture, so set these
    first.</p>`,
  "slots": tr`
    <h3>Slots</h3>
    <p>Versions of this photo, kept on disk. Saving into a slot changes nothing
    about the photo, and loading one only changes what is on screen until you
    press Save.</p>
    <p>An export with <b>Versions</b> ticked writes each slot as a file of its
    own, with the slot's name or number after the photo's.</p>`,
};

function openHelp(key, anchor) {
  const popover = $("#help-popover");
  const body = $("#help-popover-body");
  body.innerHTML = HELP_CONTENT[key] || `<p>${tr`No help written for "${key}".`}</p>`;
  popover.classList.remove("hidden");
  // Position near the anchor; clamp into viewport.
  const rect = anchor.getBoundingClientRect();
  const padding = 12;
  popover.style.left = "auto";
  popover.style.right = "auto";
  popover.style.top = (rect.bottom + 6) + "px";
  popover.style.left = Math.max(padding, rect.left - 80) + "px";
  popover.style.maxWidth = "min(360px, calc(100vw - 24px))";
  // If overflowing on the right, nudge back.
  const popRect = popover.getBoundingClientRect();
  if (popRect.right > window.innerWidth - padding) {
    popover.style.left = (window.innerWidth - popRect.width - padding) + "px";
  }
  // And off the bottom: flip above the anchor, or pin to the top if neither fits.
  if (popRect.bottom > window.innerHeight - padding) {
    const above = rect.top - 6 - popRect.height;
    popover.style.top = Math.max(padding, above) + "px";
  }
}

function closeHelp() {
  $("#help-popover").classList.add("hidden");
}

function bindHelp() {
  document.addEventListener("click", (e) => {
    const btn = e.target.closest(".help-btn");
    if (btn) {
      e.preventDefault();
      e.stopPropagation();
      openHelp(btn.dataset.help, btn);
      return;
    }
    if (!e.target.closest("#help-popover")) closeHelp();
  });
  $("#help-popover-close").addEventListener("click", closeHelp);
}

// ---------- quit ----------
async function quitApp() {
  if (!(await sure(tr("Quit Pickapicka?"), tr("Your decisions and saved edits are kept."), tr("Quit")))) return;
  await decisionSaves;
  await flushViewSave();
  const post = (force) => fetch("/api/quit", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ force }),
  });
  let res = await post(false);
  if (res.status === 409) {
    const err = await res.json();
    const said = trs(err.detail), what = said.charAt(0).toUpperCase() + said.slice(1);
    if (!(await sure(tr("Quit anyway?"), tr`${what}. It stops where it
      is.`, tr("Quit anyway"), { danger: true }))) return;
    res = await post(true);
  }
  if (!res.ok) { tell(tr("Pickapicka did not quit"), tr`The app answered with an error (${res.status}).`); return; }
  $("#quit-screen").classList.remove("hidden");
}

// ---------- this tab ----------
// The installed app quits a little after its last tab closes (tabs.py), so a
// tab keeps a socket open to the server for as long as it is open. The tab the
// app opens as it launches, or when it is opened again while it runs (?launch,
// ?show: launch.py), takes over from the tabs already open: they save and
// close, which leaves one tab, in front.
const TAB_RETRY_MS = 1000;
const TAB_SHOW_QUERY = "show";   // launch.SHOW_QUERY
const tabLink = {
  claim: ["launch", TAB_SHOW_QUERY].some((k) => new URLSearchParams(location.search).has(k)),
  over: false,   // handed over to a newer tab, or the app has gone
};

function connectTab() {
  const claim = tabLink.claim;
  tabLink.claim = false;   // once: a reload of this tab is not a launch
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${scheme}://${location.host}/api/tabs${claim ? "?claim=true" : ""}`);
  ws.addEventListener("message", (e) => {
    if (JSON.parse(e.data).type === "superseded") handOverTab();
  });
  ws.addEventListener("close", () => {
    if (!tabLink.over) setTimeout(checkTabLink, TAB_RETRY_MS);
  });
}

// The socket closed while the page is open. The server has stopped (Quit in
// the Dock, an update started from another tab), or the connection dropped
// with the server still running, and only then does the tab connect again.
async function checkTabLink() {
  if (!$("#update-screen").classList.contains("hidden")) return;   // waitForRestart reloads
  if (!$("#quit-screen").classList.contains("hidden")) return;
  const res = await fetch("/api/state", { cache: "no-store" }).catch(() => null);
  if (res && res.ok) { connectTab(); return; }
  tabLink.over = true;
  $("#quit-screen").classList.remove("hidden");
}

// A newer tab has the app now. An unsaved edit keeps this tab as it is, as
// closing would lose it. Otherwise it saves and closes; a browser lets a page
// close a tab only when the tab has nothing to go back to, so one that was
// browsed in before says where the app went instead.
async function handOverTab() {
  if (editIsDirty()) return;
  tabLink.over = true;
  await decisionSaves;
  await flushViewSave();
  window.close();
  $("#moved-screen").classList.remove("hidden");
}

// ---------- updates ----------
// The server looks for a new release and fetches its installer (updater.py);
// the page says what it found and starts the install when asked. "Later" puts
// the button away until the app is next opened.
const update = { state: null, timer: 0, later: null };
const UPDATE_POLL_BUSY = 2000;       // while checking or downloading
const UPDATE_POLL_IDLE = 60000;
const UPDATE_WAIT_MS = 10 * 60 * 1000;   // then the restart screen says to open the app by hand
const UPDATE_FAILURES_SHOWN = 3;          // updater.FAILURES_SHOWN
const UPDATE_RELEASES_URL = "https://github.com/son-engr-kr/pickapicka/releases";

async function refreshUpdate() {
  clearTimeout(update.timer);
  const res = await fetch("/api/update");
  if (!res.ok) throw new Error(`update state failed: ${res.status}`);
  update.state = await res.json();
  renderUpdate();
  // "idle" with checks on is the first check still to come, seconds away.
  const st = update.state.status;
  const busy = st === "checking" || st === "downloading" || (st === "idle" && update.state.auto);
  update.timer = setTimeout(pollUpdate, busy ? UPDATE_POLL_BUSY : UPDATE_POLL_IDLE);
}

// Not once the server has gone on purpose: the app quit, or is being updated.
function pollUpdate() {
  if (!$("#quit-screen").classList.contains("hidden")) return;
  if (!$("#update-screen").classList.contains("hidden")) return;
  refreshUpdate();
}

function updateStatusText(s) {
  const v = s.latest?.version;
  switch (s.status) {
    case "checking": return tr("Checking…");
    case "current": return tr("Up to date.");
    case "downloading": {
      const p = s.progress;
      return tr`Downloading ${v}… ${p && p.total ? Math.round((p.done / p.total) * 100) : 0}%`;
    }
    case "ready": return tr`${v} is downloaded. Update to ${v}, in the top bar, installs it.`;
    case "available": return s.command ? tr`${v} is out. Update with: ${s.command}` : tr`${v} is out.`;
    case "installing": return tr`Installing ${v}…`;
    case "error": return s.auto ? tr`${s.error} Tries again in a quarter of an hour.` : s.error;
    default: return s.auto ? tr("Checks a little after the app opens, and every few hours.") : tr("Automatic checks are off.");
  }
}

// A failure is shown once it means something: a newer version the download
// of failed, or checks failing for half an hour (updater.FAILURES_SHOWN). One
// failed check is a moment offline, and the server tries again shortly.
function updateFailed(s) {
  return s.status === "error" && (s.newer || s.failures >= UPDATE_FAILURES_SHOWN);
}

function renderUpdate() {
  const s = update.state;
  const v = s.latest?.version;
  const failed = updateFailed(s);
  const offer = (s.status === "ready" || s.status === "available" || failed)
    && (failed ? "failed" : v) !== update.later;
  const btn = $("#update-btn");
  btn.classList.toggle("hidden", !offer);
  btn.classList.toggle("ready", s.status === "ready");
  btn.classList.toggle("failed", failed);
  if (offer && failed) {
    btn.textContent = s.newer ? tr`${v}: download failed` : tr("Update check failed");
    btn.title = s.error;
  } else if (offer) {
    btn.textContent = s.status === "ready" ? tr`Update to ${v}` : tr`${v} is out`;
    btn.title = s.status === "ready" ? tr("Downloaded and checked. Restart Pickapicka to install it.")
      : (s.command ? tr`Update with: ${s.command}` : tr("A new version is out"));
  }
  $("#pref-update-auto").checked = !!s.auto;
  $("#pref-update-version").textContent = tr`Version ${s.current}`;
  $("#pref-update-status").textContent = updateStatusText(s);
  $("#pref-update-check").disabled = ["checking", "downloading", "installing"].includes(s.status);
  renderAbout();
}

async function onUpdateClick() {
  const s = update.state;
  if (updateFailed(s)) {
    const what = s.newer ? tr`Pickapicka ${s.latest.version} is out, but downloading it failed.`
      : tr("Pickapicka has not been able to check for updates.");
    const pick = await askChoice(s.newer ? tr("The update did not download") : tr("Updates could not be checked"),
      tr`${what}\n\n${s.error}\n\nIt tries again by itself every quarter of an hour. The Releases page has every
        version to download by hand.`, [
        { id: "later", label: tr("Later") },
        { id: "releases", label: tr("Open the Releases page") },
        { id: "retry", label: tr("Try again"), primary: true },
      ]);
    if (pick === "retry") await checkUpdateNow();
    else if (pick === "releases") window.open(s.latest?.url || UPDATE_RELEASES_URL, "_blank", "noopener");
    else { update.later = "failed"; renderUpdate(); }
    return;
  }
  const v = s.latest.version;
  if (s.status === "ready") {
    const consent = s.kind === "macos-app"
      ? tr("macOS asks for your password to install it.")
      : tr("Windows asks you to allow the installer to make changes.");
    const pick = await askChoice(tr`Update to Pickapicka ${v}?`,
      tr`Pickapicka restarts to install it and comes back to this project. Your decisions and saved edits are
        kept.\n\n${consent}`, [
        { id: "later", label: tr("Later") },
        { id: "notes", label: tr("What's new") },
        { id: "install", label: tr("Restart and update"), primary: true },
      ]);
    if (pick === "install") await installUpdate();
    else if (pick === "notes") window.open(s.latest.url, "_blank", "noopener");
    else { update.later = v; renderUpdate(); }
    return;
  }
  const how = s.command
    ? tr`This copy was installed with uv, which updates it:\n\n${s.command}\n\nThen start Pickapicka again.`
    : tr("Download it from the Releases page.");
  const pick = await askChoice(tr`Pickapicka ${v} is out`, how, [
    { id: "later", label: tr("Later") },
    { id: "notes", label: s.command ? tr("What's new") : tr("Open the Releases page"), primary: true },
  ]);
  if (pick === "notes") window.open(s.latest.url, "_blank", "noopener");
  else { update.later = v; renderUpdate(); }
}

async function installUpdate() {
  const s = update.state;
  await decisionSaves;
  await flushViewSave();
  const post = (force) => fetch("/api/update/install", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ force }),
  });
  let res = await post(false);
  if (res.status === 409) {
    const err = await res.json();
    const said = trs(err.detail), what = said.charAt(0).toUpperCase() + said.slice(1);
    if (!(await sure(tr("Update anyway?"), tr`${what}. It stops where it
      is.`, tr("Update anyway"), { danger: true }))) return;
    res = await post(true);
  }
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    tell(tr("The update did not start"), errText(err, res));
    return;
  }
  // Back into this project afterwards, the way switching projects comes back.
  if (state.projectDir && currentModule() !== "projects") sessionStorage.setItem("pcls.openNext", state.projectDir);
  $("#update-screen-title").textContent = tr`Updating to Pickapicka ${s.latest.version}`;
  $("#update-screen-text").textContent = tr`${s.kind === "macos-app"
    ? tr("macOS asks for your password to install it. ")
    : tr("Windows asks you to allow the installer to make changes. ")}Pickapicka then opens again by itself, and
      this page reloads with it.`;
  $("#update-screen").classList.remove("hidden");
  waitForRestart(s.boot, Date.now());
}

// The old server answers for a moment after the install starts, so only a
// different boot id means the app has come back.
async function waitForRestart(oldBoot, since) {
  let res = null;
  try { res = await fetch("/api/update", { cache: "no-store" }); } catch { /* not back yet */ }
  if (res && res.ok) {
    const s = await res.json();
    if (s.boot !== oldBoot) { location.replace(location.pathname); return; }
  }
  if (Date.now() - since > UPDATE_WAIT_MS) {
    $("#update-screen-text").textContent = tr("Pickapicka has not come back yet. Once the installer has finished, "
      + "open Pickapicka again; this page reloads as soon as it is running.");
  }
  setTimeout(() => waitForRestart(oldBoot, since), 1500);
}

// How the last update went, once, as the version after it opens.
function showUpdateResult(s) {
  const r = s.result;
  if (!r) return;
  try {
    if (localStorage.getItem("pcls.updateSeen") === r.at) return;
    localStorage.setItem("pcls.updateSeen", r.at);
  } catch { /* private */ }
  if (r.ok) { showNotice(tr`Updated to Pickapicka ${r.to}.`, { href: r.url, label: tr("What's new") }, false); return; }
  // Declining the password dialog or the UAC prompt: the old version reopened.
  if (/cancel/i.test(r.message || "")) {
    showNotice(tr`The update to ${r.to} was cancelled. Update to ${r.to}, in the top bar, tries again.`, null, false);
    return;
  }
  showNotice(tr`The update to ${r.to} did not install${r.code != null ? tr` (installer exit
    code ${r.code})` : ""}${r.message ? `: ${r.message}` : "."}`, null, true);
}

function showNotice(text, link, error) {
  const el = $("#notice-toast");
  $("#notice-text").textContent = text;
  const a = $("#notice-link");
  a.classList.toggle("hidden", !link);
  if (link) { a.href = link.href; a.textContent = link.label; }
  el.classList.toggle("error", !!error);
  el.classList.remove("hidden");
  clearTimeout(showNotice.timer);
  // A failure stays until it is read and dismissed.
  if (!error) showNotice.timer = setTimeout(() => el.classList.add("hidden"), 12000);
}

// ---------- AI assistants ----------
// Whether Claude Code is told of Pickapicka's command line as the app opens
// (skill.py), and what the app found when it did, under the switch.
function assistantText(s) {
  if (!s.on) return tr("Off. Claude Code is not told how to work with Pickapicka.");
  return {
    written: tr("Claude Code can work with Pickapicka: ask it to look through a shoot, cull, edit or export. It sees what you have open."),
    current: tr("Claude Code can work with Pickapicka: ask it to look through a shoot, cull, edit or export. It sees what you have open."),
    theirs: tr`Your own skill is at ${s.path}, and is left as it is.`,
    no_claude: tr("Claude Code is not on this computer. Once it is, Pickapicka tells it how to work with your photos when it next opens."),
    unusable: s.unusable,
    failed: tr`Could not tell Claude Code: ${s.error}`,
    not_checked: tr("Told as Pickapicka opens."),
  }[s.found];
}

function renderAssistant(s) {
  $("#pref-assistant").checked = s.on;
  $("#pref-assistant-status").textContent = assistantText(s);
  $("#pref-assistant-status").title = s.on && ["written", "current"].includes(s.found) ? s.path : "";
}

async function loadAssistant() {
  const res = await fetch("/api/assistant", { cache: "no-store" });
  if (!res.ok) throw new Error(`assistant state failed: ${res.status}`);
  renderAssistant(await res.json());
}

function bindAssistant() {
  $("#pref-assistant").addEventListener("change", async (e) => {
    const res = await fetch("/api/assistant", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ on: e.target.checked }),
    });
    if (!res.ok) throw new Error(`assistant setting failed: ${res.status}`);
    renderAssistant(await res.json());
  });
}

function bindUpdates() {
  $("#update-btn").addEventListener("click", onUpdateClick);
  $("#notice-close").addEventListener("click", () => $("#notice-toast").classList.add("hidden"));
  $("#pref-update-auto").addEventListener("change", async (e) => {
    const res = await fetch("/api/update/auto", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ auto: e.target.checked }),
    });
    if (!res.ok) throw new Error(`update setting failed: ${res.status}`);
    await refreshUpdate();
  });
  $("#pref-update-check").addEventListener("click", checkUpdateNow);
  $("#about-btn").addEventListener("click", openAbout);
  $("#about-close").addEventListener("click", closeAbout);
  $("#about-modal").addEventListener("click", (e) => { if (e.target.id === "about-modal") closeAbout(); });
  $("#about-check").addEventListener("click", aboutCheck);
  $("#about-install").addEventListener("click", () => { closeAbout(); installUpdate(); });
  $("#about-download").href = DOWNLOAD_PAGE_URL;
}

async function checkUpdateNow() {
  const res = await fetch("/api/update/check", { method: "POST" });
  if (!res.ok) throw new Error(`update check failed: ${res.status}`);
  $("#pref-update-status").textContent = tr("Checking…");
  $("#pref-update-check").disabled = true;
  clearTimeout(update.timer);
  update.timer = setTimeout(pollUpdate, 800);
}

// ---------- version and updates ----------
// What other apps keep under About: this copy's version, the newest release,
// and the page to download it from. Opening it checks, as Check for Updates
// does elsewhere, unless a check or a download is already under way.
const DOWNLOAD_PAGE_URL = "https://son-engr-kr.github.io/pickapicka/#download";
const INSTALL_KIND_LABEL = {   // updater.install_kind
  "macos-app": tr("macOS app"), "windows-app": tr("Windows app"),
  "uv-tool": tr("uv tool"), other: tr("Python package"),
};
const UPDATE_BUSY = ["checking", "downloading", "installing"];

function aboutOpen() {
  return !$("#about-modal").classList.contains("hidden");
}

async function openAbout() {
  $("#about-modal").classList.remove("hidden");
  $("#about-close").focus();
  renderAbout();
  if (!update.state || ![...UPDATE_BUSY, "ready"].includes(update.state.status)) await aboutCheck();
}

function closeAbout() {
  $("#about-modal").classList.add("hidden");
}

async function aboutCheck() {
  await checkUpdateNow();
  $("#about-status").textContent = tr("Checking GitHub for a newer version…");
  $("#about-status").classList.remove("error");
  $("#about-check").disabled = true;
}

function aboutStatusText(s) {
  const v = s.latest?.version;
  const at = s.checked_at
    ? tr` Checked at ${new Date(s.checked_at).toLocaleTimeString(UI_LOCALE, { hour: "2-digit", minute: "2-digit" })}.` : "";
  switch (s.status) {
    // Not newer and not the same: a copy built ahead of the release.
    case "current": return v && v !== s.current
      ? tr`This copy is newer than the latest release.${at}` : tr`You have the latest version.${at}`;
    case "available": return s.command
      ? tr`${v} is out. This copy updates with:\n${s.command}`
      : tr`${v} is out. The download page has it.${at}`;
    case "ready": return tr`${v} is downloaded and checked. Restart and update installs it and comes back
      here; ${s.kind === "macos-app" ? tr("macOS asks for your password.") : tr("Windows asks you to allow the installer.")}`;
    case "error": return tr`${s.error}\nThe download page has the latest version to install by hand.`;
    case "idle": return tr("Not checked yet.");
    default: return updateStatusText(s);
  }
}

function renderAbout() {
  if (!aboutOpen() || !update.state) return;
  const s = update.state;
  const l = s.latest;
  $("#about-current").innerHTML = `${escapeHtml(s.current)}<small>${escapeHtml(INSTALL_KIND_LABEL[s.kind] || s.kind)}</small>`;
  $("#about-latest").innerHTML = l
    ? escapeHtml(l.version)
      + (l.published ? `<small>${escapeHtml(new Date(l.published).toLocaleDateString(UI_LOCALE, { dateStyle: "medium" }))}</small>` : "")
      + `<a href="${escapeHtml(l.url)}" target="_blank" rel="noopener">${tr("What's new")}</a>`
    : (s.status === "checking" ? tr("Checking…") : tr("Not known yet"));
  $("#about-status").textContent = aboutStatusText(s);
  $("#about-status").classList.toggle("error", s.status === "error");
  $("#about-check").disabled = UPDATE_BUSY.includes(s.status);
  // With the new version downloaded there is nothing left to check for.
  $("#about-check").classList.toggle("hidden", s.status === "ready" || s.status === "installing");
  $("#about-install").classList.toggle("hidden", s.status !== "ready");
  // The way to the new version is the button to press, unless it is already here.
  $("#about-download").classList.toggle("primary", s.newer && s.status !== "ready");
}


// ---------- keyboard shortcuts ----------
// One list of every key, by where it works. The sheet (?) shows all of it; the
// bar along the bottom of each screen shows the entries marked `bar`, so the
// keys for what you are doing are always in sight.
const MOD = IS_MAC ? "⌘" : "Ctrl";
const KEYMAP = {
  grid: [
    { group: tr("Decide"), note: tr("Acts on the highlighted photo, then moves to the next. With photos selected, on all of them."), keys: [
      { k: ["P"], alt: "A", label: tr("Pick"), bar: true },
      { k: ["R"], label: tr("Reject"), bar: true },
      { k: ["V"], label: tr("Review"), bar: true },
      { k: ["U"], label: tr("Clear the decision"), bar: tr("Clear") },
      { k: [MOD, "Z"], label: tr("Undo a decision made on many photos at once") },
    ]},
    { group: tr("Rate and label"), note: tr("Kept apart from the decision, and written into exports."), keys: [
      { k: ["1", "–", "5"], label: tr("Stars"), bar: tr("Stars") },
      { k: ["0"], label: tr("No stars") },
      { k: ["6", "7", "8", "9"], label: tr("Red, yellow, green, blue label (again to remove)") },
    ]},
    { group: tr("Quick edit"), note: tr("With photos selected, on all of them: each photo's own exposure moves. The rest is in the photo info panel."), keys: [
      { k: [",", "."], label: tr("Exposure down / up a third of a stop"), bar: tr("Exposure") },
      { k: ["<", ">"], label: tr("Exposure down / up a stop") },
    ]},
    { group: tr("Move"), keys: [
      { k: ["←", "→"], label: tr("Previous / next photo"), bar: tr("Move") },
      { k: ["↑", "↓"], label: tr("Row up / down") },
      { k: ["[", "]"], alt: "PgUp PgDn", label: tr("Previous / next page"), bar: tr("Page") },
    ]},
    { group: tr("Open"), keys: [
      { k: ["Enter"], label: tr("View full screen"), bar: tr("View") },
      { k: ["C"], label: tr("Compare the selection, or this photo and the next") },
      { k: ["E"], label: tr("Edit"), bar: tr("Edit") },
    ]},
    { group: tr("Select"), keys: [
      { k: ["X"], label: tr("Select or unselect") },
      { k: ["⇧", "X"], label: tr("Select a range") },
      { k: [MOD, "A"], label: tr("Select every photo shown") },
      { k: ["D"], label: tr("Download the selection") },
      { k: ["Esc"], label: tr("Clear the selection") },
    ]},
    { group: tr("Show"), keys: [
      { k: ["I"], label: tr("Photo info panel") },
      { k: ["K"], label: tr("Focus peaking") },
      { k: ["B"], label: tr("Subject boxes") },
    ]},
  ],
  viewer: [
    { group: tr("Decide"), note: tr("Acts on the photo shown, then moves to the next."), keys: [
      { k: ["P"], alt: "A", label: tr("Pick"), bar: true },
      { k: ["R"], label: tr("Reject"), bar: true },
      { k: ["V"], label: tr("Review"), bar: true },
      { k: ["U"], label: tr("Clear the decision"), bar: tr("Clear") },
    ]},
    { group: tr("Rate and label"), note: tr("Kept apart from the decision, and written into exports."), keys: [
      { k: ["1", "–", "5"], label: tr("Stars"), bar: tr("Stars") },
      { k: ["0"], label: tr("No stars") },
      { k: ["6", "7", "8", "9"], label: tr("Red, yellow, green, blue label (again to remove)") },
    ]},
    { group: tr("Quick edit"), note: tr("On the photo shown."), keys: [
      { k: [",", "."], label: tr("Exposure down / up a third of a stop"), bar: tr("Exposure") },
      { k: ["<", ">"], label: tr("Exposure down / up a stop") },
      { k: ["S"], label: tr("Straighten: drag along a line that should be level or upright, until S or Esc"), bar: tr("Straighten") },
    ]},
    { group: tr("Move"), keys: [
      { k: ["←", "→"], alt: "Space", label: tr("Previous / next photo"), bar: tr("Move") },
    ]},
    { group: tr("Look closer"), keys: [
      { k: ["F"], alt: tr("Z or a click"), label: tr("Fit or 100%"), bar: "100%" },
      { k: ["+", "-"], alt: tr("scroll or pinch"), label: tr("Zoom in or out, at the pointer for a scroll"), bar: tr("Zoom") },
      { k: ["drag"], label: tr("Pan a zoomed photo") },
      { k: ["Tab"], label: tr("Hide or show the bars"), bar: tr("Bars") },
      { k: ["L"], label: tr("Loupe"), bar: tr("Loupe") },
      { k: ["K"], label: tr("Focus peaking") },
      { k: ["B"], label: tr("Subject boxes") },
      { k: ["C"], label: tr("The original while held, or until pressed again after a tap") },
    ]},
    { group: tr("Leave"), keys: [
      { k: ["E"], label: tr("Edit this photo"), bar: tr("Edit") },
      { k: ["Esc"], label: tr("Back to the grid"), bar: tr("Close") },
    ]},
  ],
  compare: [
    { group: tr("Choose"), note: tr("Acts on the active pane, the one framed in white."), keys: [
      { k: ["Tab"], alt: tr("a click"), label: tr("Next pane"), bar: tr("Pane") },
      { k: ["←", "→"], label: tr("The photo before or after, in the active pane"), bar: tr("Swap") },
      { k: ["P"], label: tr("Pick"), bar: true },
      { k: ["R"], label: tr("Reject"), bar: true },
      { k: ["V"], label: tr("Review"), bar: true },
      { k: ["U"], label: tr("Clear the decision") },
      { k: ["1", "–", "5"], label: tr("Stars"), bar: tr("Stars") },
      { k: ["6", "7", "8", "9"], label: tr("Colour label") },
    ]},
    { group: tr("Look closer"), keys: [
      { k: ["Z"], alt: tr("F or a click"), label: tr("Every pane to 100% at the same place, or back to fit"), bar: "100%" },
      { k: ["drag"], label: tr("Pan, all panes together") },
    ]},
    { group: tr("Leave"), keys: [
      { k: ["E"], label: tr("Edit the active photo") },
      { k: ["Esc"], label: tr("Back to the grid, on the active photo"), bar: tr("Close") },
    ]},
  ],
  editor: [
    { group: tr("Photo"), keys: [
      { k: ["←", "→"], label: tr("Previous / next photo"), bar: tr("Photo") },
      { k: ["C"], label: tr("Hold to see the original"), bar: tr("Original") },
      { k: ["F"], label: tr("Fit or 100%"), bar: tr("Zoom") },
      { k: ["L"], label: tr("The edit of the last photo you saved, matched to this one's light"), bar: tr("Like last") },
      { k: ["Enter"], label: tr("Save"), bar: tr("Save") },
      { k: ["Esc"], label: tr("Back out: tool, then shape, then mask, then the editor"), bar: tr("Close") },
    ]},
    { group: tr("Undo"), keys: [
      { k: [MOD, "Z"], label: tr("Undo"), bar: tr("Undo") },
      { k: IS_MAC ? ["⇧", "⌘", "Z"] : ["Ctrl", "Y"], label: tr("Redo") },
    ]},
    { group: tr("Layers"), keys: [
      { k: ["N"], label: tr("New layer") },
      { k: ["O"], label: tr("Add an object to the layer: click it, or draw a box round it"), bar: tr("Object") },
      { k: ["D"], label: tr("Add a range of distances to the layer") },
      { k: ["R"], label: tr("Add an ellipse to the layer") },
      { k: ["G"], label: tr("Add a gradient to the layer") },
      { k: ["B"], label: tr("Add a brush to the layer"), bar: tr("Brush") },
      { k: ["[", "]"], label: tr("Brush size") },
      { k: ["\\"], label: tr("Show the mask") },
      { k: ["⇧", "\\"], label: tr("Show the heal and face marks") },
      { k: ["Delete"], label: tr("Delete the selected shape, or an empty layer") },
    ]},
  ],
};
const KEY_CONTEXT_NAMES = { grid: tr("Culling"), viewer: tr("Viewer"), compare: tr("Compare"), editor: tr("Editor") };

function keyContext() {
  if (!$("#edit-modal").classList.contains("hidden")) return "editor";
  if (compareOpen()) return "compare";
  return state.modal.open ? "viewer" : "grid";
}

function keyCaps(keys) {
  return keys.map((k) => `<kbd>${escapeHtml(k)}</kbd>`).join("");
}

// The bar's entries run in the sheet's order. Decisions are the core of
// culling, so their labels stay; the rest shorten to fit one line.
function renderKeybars() {
  const collapsed = keybarCollapsed();
  $$(".keybar").forEach((bar) => {
    const ctx = bar.dataset.context;
    const items = KEYMAP[ctx].flatMap((g) => g.keys).filter((e) => e.bar);
    bar.classList.toggle("collapsed", collapsed);
    bar.innerHTML = `<span class="kb-items">` + (collapsed ? "" : items.map((e) =>
      `<span class="kb-item">${keyCaps(e.k)}<span>${escapeHtml(e.bar === true ? e.label : e.bar)}</span></span>`).join(""))
      + `</span>`
      + `<button type="button" class="kb-all" title="${tr("Every shortcut (?)")}">${keyCaps(["?"])}<span>${tr("All shortcuts")}</span></button>`
      + `<button type="button" class="kb-toggle" title="${collapsed ? tr("Show the key bar") : tr("Hide the key bar")}">${collapsed ? tr("Show keys") : tr("Hide")}</button>`;
    bar.querySelector(".kb-all").addEventListener("click", () => openKeysSheet(ctx));
    bar.querySelector(".kb-toggle").addEventListener("click", () => {
      try { localStorage.setItem("pcls.keybar", collapsed ? "1" : "0"); } catch { /* private */ }
      renderKeybars();
    });
  });
}

function keybarCollapsed() {
  try { return localStorage.getItem("pcls.keybar") === "0"; } catch { return false; }
}

function openKeysSheet(ctx) {
  $("#keys-sheet").dataset.ctx = ctx;
  renderKeysSheet(ctx);
  $("#keys-sheet").classList.remove("hidden");
}

function closeKeysSheet() {
  $("#keys-sheet").classList.add("hidden");
}

function renderKeysSheet(ctx) {
  $$("#keys-sheet .keys-tabs button").forEach((b) => {
    b.classList.toggle("active", b.dataset.ctx === ctx);
    b.setAttribute("aria-selected", b.dataset.ctx === ctx ? "true" : "false");
  });
  $("#keys-body").innerHTML = KEYMAP[ctx].map((g) => `
    <section class="keys-group">
      <h3>${escapeHtml(g.group)}</h3>
      ${g.note ? `<p class="keys-note">${escapeHtml(g.note)}</p>` : ""}
      <dl>${g.keys.map((e) => `
        <dt>${keyCaps(e.k)}${e.alt ? `<span class="keys-alt">${tr("or")} ${escapeHtml(e.alt)}</span>` : ""}</dt>
        <dd>${escapeHtml(e.label)}</dd>`).join("")}
      </dl>
    </section>`).join("");
  setBtnLabel($("#keys-tour"), ctx === "editor" ? tr("Replay the editor tour") : tr("Replay the culling tour"));
}

function bindKeysSheet() {
  renderKeybars();
  $$("#keys-sheet .keys-tabs button").forEach((b) =>
    b.addEventListener("click", () => { $("#keys-sheet").dataset.ctx = b.dataset.ctx; renderKeysSheet(b.dataset.ctx); }));
  $("#keys-close").addEventListener("click", closeKeysSheet);
  $("#keys-sheet").addEventListener("click", (e) => { if (e.target.id === "keys-sheet") closeKeysSheet(); });
  $("#keys-tour").addEventListener("click", async () => {
    const tour = $("#keys-sheet").dataset.ctx === "editor" ? "editor" : "main";
    closeKeysSheet();
    // A tour points at its own screen's controls, so that screen comes up first.
    const screen = tour === "editor" ? "edit" : "cull";
    await goToModule(screen);
    if (currentModule() !== screen) return;      // stayed with the edit
    if (tour === "main" && state.modal.open) closeModal();
    if (tour === "main" && compareOpen()) closeCompare();
    startTour(tour);
  });
}

// ---------- guided tour ----------
// A walk-through, game-tutorial style: everything but one control is dimmed,
// and a card beside it says what it is for. It starts by itself the first time
// each screen is seen, and the ? button or the ? key replays it. A step whose
// control is not on screen (no photos yet, a panel not in this build) is
// skipped rather than pointing at nothing.
const TOURS = {
  main: [
    { title: tr("Welcome to Pickapicka"),
      body: tr("A one-minute tour of the culling screen. The <kbd>?</kbd> key brings it back at any time, with every shortcut.") },
    { target: "#scene-list", title: tr("Scenes"),
      body: tr("Your photos, grouped by folder or by the pauses in your shooting. The strip under each has a tick for every photo: green for a pick, amber for review, red for a reject, grey while it is undecided.") },
    { target: () => $(".tile:not(.focused) .tile-hint")?.closest(".tile") || $(".tile"), title: tr("Every photo has a suggestion"),
      body: tr("Until you decide, a word under the photo says what the app would do, going by sharpness, exposure and closed eyes. The photo info panel says why. Click a photo, or press <kbd>Enter</kbd>, to see it large.") },
    { target: () => $(".tile.focused .tile-action-bar"), title: tr("Decide"),
      body: tr("<b>Reject</b> <kbd>R</kbd>, <b>Review</b> <kbd>V</kbd> or <b>Pick</b> <kbd>P</kbd>. The buttons are on the photo you are on or point at. A key also moves on to the next photo; the arrow keys move without deciding, and <kbd>U</kbd> clears a decision. The line along the bottom always shows the keys for where you are.") },
    { target: () => $(".tile.focused .tile-edit-btn"), title: tr("Edit"),
      body: tr("Opens the editor (<kbd>E</kbd>): light and colour, layers, lens and perspective, looks, healing, and portrait retouching.") },
    { target: "#filter-row", title: tr("Filters"),
      body: tr("Show only what is left to decide, or only your picks, to check a scene before you leave it.") },
    { target: "#cols-toggle", title: tr("How many at once"),
      body: tr("One photo to judge focus, eight to compare a burst. <kbd>[</kbd> and <kbd>]</kbd> turn the page.") },
    { target: "#people-section", title: tr("People"),
      body: tr("Faces grouped by person. Click one to see only the photos they are in.") },
    { target: "#export-picks-btn", title: tr("Export your picks"),
      body: tr("Writes every photo marked Pick to a folder, edits applied and camera details kept.") },
    { target: "#topbar .tb-tabs", title: tr("Projects, Cull and Edit"),
      body: tr("<b>Projects</b> goes back to the start screen (everything you decided is already saved), <b>Cull</b> is this screen, and <b>Edit</b> opens the photo you are on in the editor. The project's name, top left, switches to another project; the power button, top right, quits the app.") },
    { target: "#tour-main-btn", title: tr("That's it"),
      body: tr("Every keyboard shortcut is here, and this tour. The editor has its own tour the first time you open it.") },
  ],
  editor: [
    { title: tr("The editor"),
      body: tr("Your original file is never changed: an edit is a list of settings kept beside it. A short tour of what is where.") },
    { target: ".edit-canvas-wrap", title: tr("The photo"),
      body: tr("Shown as it will export. Scroll to zoom, drag to pan, hold <kbd>C</kbd> to see the original, and <kbd>F</kbd> switches between fit and 100%.") },
    { target: ".edit-actionbar", title: tr("A quick start"),
      body: tr("<b>Auto</b> sets a starting tone. <b>Like last photo</b> gives this one the edit you saved last, matched to its light. <b>Reset</b> clears the chosen layer, or the whole edit when none is chosen. <kbd>⌘Z</kbd> or <kbd>Ctrl+Z</kbd> takes back any step.") },
    { target: "#preset-open", title: tr("Presets"),
      body: tr("A preset carries the parts you ticked when you saved it. Applying one sets those and leaves the rest of the edit alone. Hover one to see it on the photo; once applied, <b>Amount</b> sets how much of it.") },
    { target: "#edit-tabbtn-adjust", title: tr("Adjust"),
      body: tr("Choose what the sliders act on first: the whole photo, or a layer, which is a part of it. A layer can be an object you click on, a distance, a range of tones, an ellipse, a gradient, a brush stroke, or the subject, background or skin found for you.") },
    { target: "#edit-tabbtn-retouch", title: tr("Retouch"),
      body: tr("Heal dust and small things, fix red eyes, and the portrait tools: smooth skin, soften lines, open shut eyes, tidy hair and clothes, shape a face or a body.") },
    { target: "#edit-tabbtn-geometry", title: tr("Geometry"),
      body: tr("Crop and straighten, correct the lens, and stand leaning buildings up with <b>Upright</b>.") },
    { target: "#edit-tabbtn-output", title: tr("Output"),
      body: tr("Saved versions of this photo's edit, and the watermark. A dot on a tab says it holds something; Adjust counts its layers.") },
    { target: "#guide-open", title: tr("Guides"),
      body: tr("Methods to follow on your own photo, one step at a time.") },
    { target: "#edit-save", title: tr("Save"),
      body: tr("Keeps the edit on this photo. <b>Cancel</b> throws the changes away. <b>Apply to more…</b> gives other photos this edit, each matched to this one's light.") },
  ],
};
const tourState = { name: null, steps: [], i: 0 };

function tourSeen(name) {
  try { return localStorage.getItem(`pcls.tour.${name}.seen`) === "1"; } catch { return false; }
}

function maybeStartTour(name) {
  if (!tourSeen(name) && tourState.name !== name) startTour(name);
}

function tourTarget(step) {
  if (!step.target) return null;
  const el = typeof step.target === "function" ? step.target() : $(step.target);
  if (!el) return null;
  const r = el.getBoundingClientRect();
  return r.width > 0 && r.height > 0 ? el : null;
}

function startTour(name) {
  if (name === "editor") stopGuide();
  // Only the steps whose control exists right now.
  tourState.name = name;
  tourState.steps = TOURS[name].filter((st) => !st.target || tourTarget(st));
  tourState.i = 0;
  $("#tour").classList.remove("hidden");
  showTourStep();
}

function endTour() {
  $("#tour").classList.add("hidden");
  try { localStorage.setItem(`pcls.tour.${tourState.name}.seen`, "1"); } catch { /* private */ }
  tourState.name = null;
}

function tourStep(delta) {
  const next = tourState.i + delta;
  if (next < 0) return;
  if (next >= tourState.steps.length) { endTour(); return; }
  tourState.i = next;
  showTourStep();
}

function showTourStep() {
  const step = tourState.steps[tourState.i];
  const n = tourState.steps.length;
  $("#tour-title").textContent = step.title;
  $("#tour-body").innerHTML = step.body;
  $("#tour-count").textContent = `${tourState.i + 1} / ${n}`;
  $("#tour-dots").innerHTML = tourState.steps.map((_, k) =>
    `<span class="${k === tourState.i ? "on" : k < tourState.i ? "done" : ""}"></span>`).join("");
  $("#tour-back").disabled = tourState.i === 0;
  setBtnLabel($("#tour-next"), tourState.i === n - 1 ? tr("Done") : tr("Next"));
  const el = tourTarget(step);
  // A control inside a scrolling panel (the editor's) is brought into view first.
  if (el) el.scrollIntoView({ block: "nearest", inline: "nearest" });
  placeTour(el);
  $("#tour-next").focus();
}

// The cutout sits over the control and dims everything else with one huge
// shadow; the card goes on whichever side has room, and never off screen.
function placeTour(el) {
  const spot = $("#tour-spot"), card = $("#tour-card");
  const vw = window.innerWidth, vh = window.innerHeight, pad = 6, gap = 14, m = 12;
  if (!el) {
    spot.classList.add("none");
    card.style.left = `${Math.max(m, (vw - card.offsetWidth) / 2)}px`;
    card.style.top = `${Math.max(m, (vh - card.offsetHeight) / 2)}px`;
    return;
  }
  spot.classList.remove("none");
  const r = el.getBoundingClientRect();
  const box = { x: Math.max(2, r.left - pad), y: Math.max(2, r.top - pad) };
  box.w = Math.min(vw - 4, r.right + pad) - box.x;
  box.h = Math.min(vh - 4, r.bottom + pad) - box.y;
  Object.assign(spot.style, { left: `${box.x}px`, top: `${box.y}px`,
                              width: `${box.w}px`, height: `${box.h}px` });
  const cw = card.offsetWidth, ch = card.offsetHeight;
  const room = { right: vw - (box.x + box.w), left: box.x, bottom: vh - (box.y + box.h), top: box.y };
  let x, y;
  if (room.right >= cw + gap + m) { x = box.x + box.w + gap; y = box.y; }
  else if (room.left >= cw + gap + m) { x = box.x - gap - cw; y = box.y; }
  else if (room.bottom >= ch + gap + m) { x = box.x; y = box.y + box.h + gap; }
  else if (room.top >= ch + gap + m) { x = box.x; y = box.y - gap - ch; }
  else { x = (vw - cw) / 2; y = vh - ch - m; }     // no side has room: over the bottom
  card.style.left = `${Math.min(vw - cw - m, Math.max(m, x))}px`;
  card.style.top = `${Math.min(vh - ch - m, Math.max(m, y))}px`;
}

function bindTour() {
  $("#tour-next").addEventListener("click", () => tourStep(1));
  $("#tour-back").addEventListener("click", () => tourStep(-1));
  $("#tour-skip").addEventListener("click", endTour);
  $("#tour-main-btn").addEventListener("click", () => openKeysSheet(keyContext()));
  window.addEventListener("resize", () => {
    if (tourState.name) placeTour(tourTarget(tourState.steps[tourState.i]));
  });
}

// ---------- step-by-step editing guides ----------
// Non-modal walk-throughs of retouching and grading recipes. Unlike TOURS, a
// guide never dims the photo, blocks clicks or captures the keyboard. Start sets
// every slider the guide is about for the photo that is open, measured on it by
// the server (guides.py), as one change; the steps then go through them, with
// what each was set to, for the user to change while the highlighted control is
// under their hand. A guide also works by hand from a photo it could not measure:
// a step about a layer or a hue has a "Do it" button that makes or sets one.

// What a step's layer has to be, by role: one automatic group, a hand-placed
// shape, or the photo's subject and what is round it, which are an automatic
// group for people and an object, or all but it, for a car or a dog.
// How a shape with no group of its own is told to be a step's, and where Do it
// puts one: the same tests as in guides.py, which looks for them too.
const GUIDE_RIM = 0.12;
const fromSide = (m) => !(m.cx > GUIDE_RIM && m.cx < 1 - GUIDE_RIM);
const farSide = (m) => Math.abs(m.y1 - m.y2) < 0.02;
const byBrightness = (m) => !!m.range_luma && !m.range_color;
const GUIDE_SHAPES = {
  linear: { type: "linear", is: (m) => !farSide(m) },
  radial: { type: "radial", is: (m) => !fromSide(m) },
  sun: { type: "radial", is: fromSide, at: { feather: 85, cx: 1, cy: 0.15, rx: 0.95, ry: 1 } },
  shade: { type: "linear", is: farSide, at: { x1: 0, y1: 0.5, x2: 0.5, y2: 0.5 } },
  brights: { type: "range", is: (m) => byBrightness(m) && m.range_luma.hi >= 100,
             at: { range_luma: { lo: 60, hi: 100, feather_lo: 25, feather_hi: 0 } } },
  darks: { type: "range", is: (m) => byBrightness(m) && m.range_luma.lo <= 0,
           at: { range_luma: { lo: 0, hi: 30, feather_lo: 0, feather_hi: 25 } } },
};

function isGuideLayer(m, role) {
  if (!m || !m.type || (m.parts && m.parts.length)) return false;
  if (GUIDE_SHAPES[role]) return m.type === GUIDE_SHAPES[role].type && !m.invert && GUIDE_SHAPES[role].is(m);
  if (m.type === "object") return (role === "subject" && !m.invert) || (role === "background" && m.invert);
  return m.type === "auto" && m.group === role && !m.invert;
}

function isGuideLayerActive(role) { return isGuideLayer(activeMask(), role); }

function findGuideLayer(edit, role) {
  return ((edit && edit.masks) || []).findIndex((m) => isGuideLayer(m, role));
}

function selectExistingGuideLayer(role) {
  const idx = findGuideLayer(editSession.edit, role);
  if (idx < 0 || isGuideLayerActive(role)) return;
  selectMask(idx);
  // An object's layer comes with its tool in hand and its mask in red. A step is
  // about how the photo looks, so both are put away.
  if (activeMask().type === "object") { setEditTool(null); returnTint(); }
}

async function guideAddLayer(role) {
  const idx = findGuideLayer(editSession.edit, role);
  if (idx >= 0) {
    const m = editSession.edit.masks[idx];
    if (!m.enabled) {
      m.enabled = true;
      maskChanged(true);
    }
    selectMask(idx);
    return;
  }
  selectMask(-1, { silent: true });
  const shape = GUIDE_SHAPES[role];
  await (shape ? addShape(shape.type, "add") : addShape("auto", "add", role));
  const created = activeMask();
  if (shape && shape.at && created && created.type) {
    Object.assign(created, structuredClone(shape.at));
    maskChanged(true);
  }
  if (created && !created.type) deleteMask(editSession.activeMask);
}

// The running guide's sliders, worked out by the server from this photo: one
// change, so that one undo takes it all back.
async function guideSet() {
  const rel = editSession.relPath, id = guideState.guide.id;
  const problem = (text) => { guideState.auto = { rel, id, problem: text }; };
  guideState.auto = null;
  if (!(await ensureSegmentModel())) { problem(tr("Not set: the model could not be downloaded.")); return; }
  const before = JSON.stringify(editSession.edit);
  const res = await fetch("/api/edit/guide", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ guide: id, rel_path: rel, edit: editSession.edit }),
  });
  const got = await res.json();
  if (editSession.relPath !== rel) return;     // another photo is open by now
  if (got.model) {
    if (await needModel(got.model)) return guideSet();
    problem(tr("Not set: this photo needs that download. The steps still work by hand."));
    return;
  }
  if (!res.ok) { problem(tr`Not set: ${trs(got.detail)}. The steps still work by hand.`); return; }
  if (JSON.stringify(editSession.edit) !== before) {
    problem(tr("Not set: the edit changed while the photo was measured. Press it again."));
    return;
  }
  editSession.edit = got.edit;
  for (const { layer, layerName } of guideState.steps.filter((st) => st.layerName)) {
    const m = got.edit.masks[findGuideLayer(got.edit, layer)];
    if (m && !m.name) m.name = layerName;
  }
  guideState.auto = { rel, id, before, after: JSON.stringify(got.edit), notes: got.notes };
  selectMask(-1, { silent: true });
  refreshEditUi();
}

// What guideSet did to the photo that is open, or null: also once an undo has
// taken it back, which brings the button back with it.
function guideWasSet() {
  const a = guideState.auto;
  return a && a.after && a.rel === editSession.relPath && guideState.guide && a.id === guideState.guide.id
    && JSON.stringify(editSession.edit) !== a.before ? a : null;
}

const GUIDE_NOTES = {
  coloured: tr("Set, but this light is strongly coloured, so the skin keeps some of its cast. Undo takes it all back."),
  backlit: tr("Set. The light is behind them, so there is a little Glow too. Undo takes it all back."),
  dark: tr("Set, and left dark, since it was dark there. Undo takes it all back."),
};

// The first step of every guide: the button that sets it all, and a list of what
// that came to. Start presses it.
function openingStep(step) {
  return {
    ...step,
    body: `${tr("Start measures this photo and sets every slider in this guide for it. Go through the steps to change what you want different.")}<br><br>${step.body}`,
    opening: true,
    action: {
      label: () => tr("Set automatically"),
      note: () => {
        const a = guideState.auto;
        return guideState.busy ? tr("Measuring the photo\u2026")
          : (a && a.rel === editSession.relPath && a.id === guideState.guide.id && a.problem)
            || tr("Measures this photo and sets the sliders.");
      },
      doneNote: () => GUIDE_NOTES[guideWasSet().notes[0]] || tr("Set for this photo. Undo takes it all back."),
      done: () => !!guideWasSet(),
      run: guideSet,
    },
  };
}

// ----- what was set, in words -----
// A step's `sets` reads what it is about off an edit, as [name, value, digits,
// whose] rows, or with "" for digits a [name, anything] that has no number to show.
// The line under the step is the rows that setting the guide changed.
function photoSets(...keys) {
  return (e) => keys.map((k) => {
    const f = EDIT_FIELDS.find((x) => x.k === k);
    return [f.label, e[k], f];
  });
}

function layerSets(role, label, keys) {
  return (e) => {
    const m = e.masks[findGuideLayer(e, role)];
    return keys.map((k) => {
      const f = EDIT_FIELDS.find((x) => x.k === k);
      return [f.label, m ? m.adj[k] : EDIT_NEUTRAL[k], f, label];
    });
  };
}

function portraitSets(...keys) {
  return (e) => keys.map((k) => [$(`#portrait-${k}`).closest(".look-row").querySelector(".look-name").textContent,
                                 (e.portrait || {})[k] || 0, { min: 0 }]);
}

function filmSets(...keys) {
  return (e) => keys.map((k) => [FILM_FIELDS.find((x) => x.k === k).label, (e.film || {})[k] || 0, { min: 0 }]);
}

function gradeSets(zone) {
  const name = GRADE_ZONES.find((z) => z.k === zone).label;
  return (e) => {
    const v = (e.grading || {})[zone] || {};
    return [[tr("Hue"), v.sat ? v.hue : null, { min: 0, unit: "\u00b0" }, name], [tr("Strength"), v.sat || 0, { min: 0 }, name]];
  };
}

function curveSets(...channels) {
  return (e) => channels.map((k) => [tr`${CURVE_CHANNELS.find((c) => c.k === k).label} curve`, JSON.stringify(e[k]), null]);
}

function bandSets(...bands) {
  return (e) => bands.map((k) => [HSL_BANDS.find((b) => b.k === k).label, canonHsl({ [k]: (e.hsl || {})[k] }), null]);
}

function spotSets() {
  return (e) => [[tr("Spots"), ((e.healing || {}).ops || []).length, { min: 0 }]];
}

function guideSetRows(step) {
  const a = guideWasSet();
  if (!step.sets || !a) return [];
  const was = step.sets(JSON.parse(a.before)), now = step.sets(JSON.parse(a.after));
  return now.filter((row, k) => row[1] !== was[k][1]);
}

function guideRowText([name, value, field]) {
  if (!field) return escapeHtml(name);
  const text = Math.abs(value).toFixed(field.fmt || 0) + (field.unit || "");
  return `${escapeHtml(name)} <b>${value < 0 ? "\u2212" : field.min < 0 && value > 0 ? "+" : ""}${text}</b>`;
}

function renderGuideSet(step) {
  const el = $("#guide-set");
  el.classList.toggle("hidden", !guideWasSet() || !(step.sets || step.opening));
  if (el.classList.contains("hidden")) return;
  if (!step.opening) {
    const rows = guideSetRows(step);
    el.innerHTML = rows.length ? tr`Set for this photo: ${rows.map(guideRowText).join(", ")}`
      : tr("Nothing was needed here on this photo.");
    return;
  }
  const by = new Map();        // whose sliders, "" for the whole photo's, in the order of the steps
  for (const row of guideState.guide.steps.flatMap(guideSetRows)) {
    const whose = row[3] || "";
    by.set(whose, [...(by.get(whose) || []), guideRowText(row)]);
  }
  el.innerHTML = [...by].map(([whose, rows]) =>
    `<p>${whose ? `${escapeHtml(whose)}: ` : ""}${rows.join(", ")}</p>`).join("");
}

// A step that acts on one layer. Until that layer is the selected one it points
// at the layer list and offers Do it, rather than at its slider: the slider would
// otherwise be the whole photo's, or an earlier step's layer's, and "cool the
// background" would undo "warm the subject". The slider targets are kept as
// `slider` so the startup check can confirm they exist whichever branch is
// showing. `fields` are the sliders the step is about, more than one where they
// only work together.
function layerStep(role, label, fields, step) {
  const sliders = fields.map((f) => `[data-field="${f}"]`);
  return {
    ...step,
    layer: role,
    layerName: label,
    slider: sliders,
    target: () => (isGuideLayerActive(role) ? sliders : ["#mask-list", "#mask-new"]),
    watchFields: fields,
    sets: layerSets(role, label, fields),
    action: {
      note: tr`No ${label} layer is selected yet. Do it adds one, or selects the one there is.`,
      doneNote: tr`${label} layer selected`,
      done: () => isGuideLayerActive(role),
      run: () => guideAddLayer(role),
    },
  };
}

// A step on one zone of Colour grading. `hue` works its hue out, for the button
// that sets it (nothing shows until Strength is up), or is left out where the
// choice is the user's. While another zone is picked the step points at the zone
// buttons, for the reason layerStep points at the layers.
function gradeStep(zone, hue, step) {
  const rows = ['[data-grade-row="hue"]', '[data-grade-row="sat"]'];
  const at = zone === "midtones" ? [".grade-tool", ...rows] : rows;   // its choices are by the wheel
  return {
    ...step,
    layer: "photo",
    zone,
    sets: gradeSets(zone),
    slider: at,
    target: () => (gradeState.zone === zone ? at : "#grade-zones"),
    ...(hue && { action: {
      label: () => (hue() === null ? tr("Set the hue") : tr`Set ${hue()}\u00b0`),
      note: tr`Sets the hue of the ${GRADE_ZONES.find((z) => z.k === zone).label.toLowerCase()}. It shows as
        Strength goes up.`,
      doneNote: tr("Hue set. The Strength is yours to judge."),
      blocked: () => (hue() === null ? tr("The highlights have no hue yet. Go back a step and set one.") : ""),
      done: () => hue() !== null && gradeHue(zone) === hue(),
      run: () => {
        if (activeMask()) selectMask(-1);
        setGradeZone(zone);
        updateGradeZone({ hue: hue() });
      },
    } }),
  };
}

// The hue guideSet gave a zone on this photo, else the one the lecture names.
function guideHue(zone, lecture) {
  const a = guideWasSet(), v = a && (JSON.parse(a.after).grading || {})[zone];
  return v && v.sat ? r1(v.hue) : lecture;
}

function portraitRows(...keys) {
  return () => keys.map((k) => {
    const el = $(`#portrait-${k}`);
    if (!el) throw new Error(`guide: no portrait control #portrait-${k}`);
    return el.closest(".look-row");
  });
}

const COMPARE_STEP = { title: tr("Compare with the original"), target: "#edit-compare" };

// Two steps of the colour guides, whose hues can reach a face.
const PEOPLE_STEP = {
  title: tr("If there are people"),
  body: tr("Skin lies in the midtones, at around 30\u00b0, so a green or blue there shows on faces first. Raise <b>Skin tone</b> to hold faces and hands near their own colour whatever the grade does."),
  layer: "photo",
  target: portraitRows("skin_tone"),
  sets: portraitSets("skin_tone"),
};
const SMOOTH_STEP = {
  title: tr("Smooth, lightly"),
  body: tr("<b>Smooth skin</b> should fade the blotches and leave the pores."),
  target: portraitRows("smooth"),
  sets: portraitSets("smooth"),
};

// What each one sets, and from what, is in guides.py under the same id.
const GUIDES = [
  // Cooling skin on a layer is a video's (youtu.be/b8b7b5mhQTM), which shows it on
  // a photo taken outdoors and bright. On a dim one under lamps it leaves skin darker
  // and green, so here the light comes first, and Tint moves with Temperature.
  // fairskin.py has the measurements, and sets the sliders in this order.
  {
    id: "fair-skin",
    name: tr("Fair skin (bright and clear)"),
    desc: tr("Lights the faces, then clears yellow and red from the skin."),
    steps: [
      openingStep({ title: tr("Set for you, starting with the light"),
        body: tr("<b>Exposure</b> comes first, on the whole photo: fair skin is bright skin, and a pale face in a dark room looks ghostly. Lower it if something bright behind them burns out."),
        layer: "photo",
        target: '[data-field="exposure"]',
        sets: photoSets("exposure") }),
      layerStep("skin", tr("Skin"), ["exposure"], { title: tr("How fair"),
        body: tr("This is the one to play with. <b>Exposure</b> on the Skin layer makes the face fairer, or less so. If it starts to look cut out of the photo, take some back here and brighten the whole photo instead.") }),
      layerStep("skin", tr("Skin"), ["temp", "tint"], { title: tr("Yellow and pink"),
        body: tr("<b>Temperature</b> down takes yellow out, and <b>Tint</b> up takes out the green that leaves behind, so move them together.<ul><li><b>Looks green or ill</b>: more Tint.</li><li><b>Looks grey</b>: Temperature back up.</li><li><b>Too pink</b>: less Tint.</li></ul>") }),
      layerStep("skin", tr("Skin"), ["contrast", "saturation"], { title: tr("Softness"),
        body: tr("Lower <b>Contrast</b> softens the shadows on the face. <b>Saturation</b> down takes out what orange is left, but too little is what makes a face look lifeless.") }),
      SMOOTH_STEP,
      { ...COMPARE_STEP,
        body: tr("Hold <kbd>C</kbd> (or press and hold this button) to check against the original. The skin should look better lit, not painted: the lips still red, the hair still black.") },
    ],
  },
  {
    id: "natural-portrait",
    name: tr("Natural portrait"),
    desc: tr("Lights the face, heals blemishes and retouches lightly."),
    steps: [
      openingStep({ title: tr("Set for you, starting with the light"),
        body: tr("<b>Exposure</b> comes first, on the whole photo: as much as the face needs, and no more than the brightest parts can take."),
        layer: "photo",
        target: '[data-field="exposure"]',
        sets: photoSets("exposure") }),
      layerStep("face", tr("Face"), ["exposure"], { title: tr("Lift the face"),
        body: tr("Where the rest of the photo is bright already, <b>Exposure</b> on a Face layer goes the rest of the way. Keep it believable for the light behind them.") }),
      { title: tr("Remove blemishes"),
        body: tr("The spots found on the face are healed. <b>Heal &amp; red eye</b> above lists them, to take any back, and its <b>Spot</b> clears what is left."),
        target: ".portrait-blemish-row",
        sets: spotSets() },
      SMOOTH_STEP,
      { title: tr("Soften smile lines, keep the person"),
        body: tr("Raise <b>Wrinkles</b> lightly to soften smile lines and creases. Do not erase them, or the face looks like a different person."),
        target: portraitRows("wrinkles"),
        sets: portraitSets("wrinkles") },
      { title: tr("Soften neck lines"),
        body: tr("Bring up <b>Neck lines</b> slightly so the neck matches the face while keeping the natural jaw shadow."),
        target: portraitRows("neck"),
        sets: portraitSets("neck") },
      { title: tr("Eyes and teeth, sparingly"),
        body: tr("<b>Whiten eyes</b> clears redness and <b>Whiten teeth</b> takes the yellow out. Very white ones look wrong immediately."),
        target: portraitRows("teeth", "eyes"),
        sets: portraitSets("teeth", "eyes") },
      { title: tr("Soft highlight bloom"),
        body: tr("With the light behind them, a little <b>Glow</b> on the whole photo makes the bright parts bloom softly."),
        layer: "photo",
        target: '[data-field="glow"]',
        sets: photoSets("glow") },
      { title: tr("Yours: under the eyes"),
        body: tr("The guide leaves <b>Dark circles</b> alone. It lifts the shadow under the eyes, and with it the aegyo-sal shading many women draw on deliberately. Raise it only where there is none."),
        target: portraitRows("dark_circles") },
      { title: tr("Yours: the face's shape"),
        body: tr("The guide leaves <b>Face shape</b> alone too. Go in small amounts, and hold <kbd>C</kbd> to compare with the original so the face keeps its character."),
        target: portraitRows(...FACE_SHAPE_KEYS) },
    ],
  },
  {
    id: "stand-out",
    name: tr("Make the subject stand out"),
    desc: tr("Lights a person, car or animal, and quietens the rest."),
    steps: [
      openingStep({ title: tr("Set for you, starting with the subject"),
        body: tr("The largest person, animal or vehicle in the photo is taken for the subject and selected on a layer of its own, and everything else on another.") + " " + tr("In a dim photo of a person, the whole photo's <b>Exposure</b> goes up as well, until the face is lit."),
        target: ["#mask-list", "#mask-new"] }),
      layerStep("subject", tr("Subject"), ["exposure"], { title: tr("Light on the subject"),
        body: tr("<b>Exposure</b> on the subject's own layer. Stop before it looks cut out and pasted in.") }),
      layerStep("subject", tr("Subject"), ["contrast", "vibrance", "clarity"], { title: tr("Bring out the detail"),
        body: tr("<b>Contrast</b>, <b>Vibrance</b> and <b>Clarity</b> bring out paint, metal and fur. On people they are left alone, because they roughen skin.") }),
      layerStep("background", tr("Background"), ["exposure", "saturation"], { title: tr("Quieten the rest"),
        body: tr("Lower <b>Exposure</b> and <b>Saturation</b> until the eye goes to the subject first. At \u2212100 Saturation, the subject is the only colour in the photo.") }),
      layerStep("background", tr("Background"), ["blur"], { title: tr("Soften the rest"),
        body: tr("A little <b>Defocus</b> looks like a wider aperture. With too much, the outline of the subject gives it away.") }),
      layerStep("linear", tr("Ground"), ["exposure", "contrast"], { title: tr("Darken the ground"),
        body: tr("Where there is ground in front of the subject, a <b>Gradient</b> darkens it from the bottom edge up. Drag its line on the photo to where the dark should end.") }),
      { ...COMPARE_STEP,
        body: tr("Hold <kbd>C</kbd> (or press and hold this button) to check against the original. If you notice the dark before you notice the subject, bring the background's Exposure back up.") },
    ],
  },
  {
    id: "warm-subject",
    name: tr("Warm subject, cool surroundings"),
    desc: tr("Warms the subject and cools everything round it."),
    steps: [
      openingStep({ title: tr("Set for you, starting with the subject"),
        body: tr("The largest person, animal or vehicle in the photo is taken for the subject and selected on a layer of its own, and everything else on another."),
        target: ["#mask-list", "#mask-new"] }),
      layerStep("subject", tr("Subject"), ["temp"], { title: tr("Warm the subject"),
        body: tr("Raise <b>Temperature</b> on the Subject layer until the subject feels warm and lit.") }),
      layerStep("background", tr("Background"), ["temp"], { title: tr("Cool the surroundings"),
        body: tr("Lower <b>Temperature</b> on the Background layer so the cool surroundings set off the warm subject.") }),
      { title: tr("Dreamy haze"),
        body: tr("Back on the whole photo, lower <b>Dehaze</b> below zero for a soft, dreamy atmosphere."),
        layer: "photo",
        target: '[data-field="dehaze"]',
        sets: photoSets("dehaze") },
      layerStep("radial", tr("Soft light"), ["exposure", "contrast"], { title: tr("A soft light on them"),
        body: tr("A <b>Radial</b> layer over the face, or over the subject, with a touch of <b>Exposure</b> and <b>Contrast</b> to draw the eye. Drag it on the photo to move the light.") }),
    ],
  },
  {
    id: "landscape-eye",
    name: tr("Landscape that leads the eye"),
    desc: tr("Balances the light, then shapes depth with curves."),
    steps: [
      openingStep({ title: tr("Set for you, then decide what comes first"),
        body: tr("The rest is judgement. Look at the frame and decide what should be seen <b>first</b>, <b>second</b> and <b>third</b>. Every change you make from here serves that order."),
        target: null }),
      { title: tr("Yours: white balance"),
        body: tr("The mood is your choice, so the guide leaves it alone. Set <b>Temperature</b> and <b>Tint</b> before the rest, so every brightness choice is judged in the final colour."),
        layer: "photo",
        target: ['[data-field="temp"]', '[data-field="tint"]'] },
      { title: tr("Exposure"),
        body: tr("<b>Exposure</b> brings the middle of the frame up to where a finished photo has it, and leaves a night alone. Lower it a little if the brightest thing, such as light on water, should stand out more."),
        layer: "photo",
        target: '[data-field="exposure"]',
        sets: photoSets("exposure") },
      { title: tr("Recover dynamic range"),
        body: tr("Use <b>Highlights</b> and <b>Shadows</b> to bring back bright sky or water detail and open dark areas without flattening the scene."),
        layer: "photo",
        target: ['[data-field="highlights"]', '[data-field="shadows"]'],
        sets: photoSets("highlights", "shadows") },
      { title: tr("Shape contrast on the curve"),
        body: tr("The <b>RGB</b> curve is steepest across the tones most of this photo is made of. Move the steep part to the tones that separate your main subjects."),
        layer: "photo",
        channel: "curve",
        target: ".edit-curve-wrap",
        sets: curveSets("curve") },
      { title: tr("Tint with R, G and B curves"),
        body: tr("The <b>B</b> curve puts a little blue in the darkest tones and takes some out of the brightest. For another mood use the <b>R</b>, <b>G</b> and <b>B</b> curves rather than the Colour mixer, which bands skies and water more easily."),
        layer: "photo",
        channel: "curve_b",
        channels: ["curve_r", "curve_g", "curve_b"],
        target: ["#curve-channels", ".edit-curve-wrap"],
        sets: curveSets("curve_r", "curve_g", "curve_b") },
      { title: tr("A little more colour"),
        body: tr("<b>Vibrance</b> lifts the quiet colours and leaves the loud ones as they are."),
        layer: "photo",
        target: '[data-field="vibrance"]',
        sets: photoSets("vibrance") },
    ],
  },
  {
    id: "film-look",
    name: tr("Film look"),
    desc: tr("Faded curve, green shadows, film hues and grain."),
    steps: [
      openingStep({ title: tr("Set for you, starting with the fade"),
        body: tr("On the <b>RGB</b> curve the black corner is lifted, the shadows just above it are pulled down and white stops short of the top, as on a print. The photo stays as bright as it was."),
        layer: "photo",
        channel: "curve",
        target: ".edit-curve-wrap",
        sets: curveSets("curve") }),
      { title: tr("Add green to the shadows"),
        body: tr("On the <b>G</b> channel curve, lift the shadow end slightly while keeping midtones and highlights near the diagonal, so only the shadows take on a film green."),
        layer: "photo",
        channel: "curve_g",
        target: ".edit-curve-wrap",
        sets: curveSets("curve_g") },
      { title: tr("Shift yellows and greens"),
        body: tr("Yellows and greens are the key film colours. Shift their <b>Hue</b> and <b>Saturation</b> in the <b>Colour mixer</b> to mute digital greens and warm the yellows."),
        layer: "photo",
        band: "yellow",
        target: ["#hsl-bands", "#hsl-fields"],
        sets: bandSets("yellow", "green") },
      { title: tr("Vibrance up, Saturation down"),
        body: tr("Raise <b>Vibrance</b> and lower overall <b>Saturation</b> a little so subtle tones stay rich while loud colours calm down."),
        layer: "photo",
        target: ['[data-field="vibrance"]', '[data-field="saturation"]'],
        sets: photoSets("vibrance", "saturation") },
      { title: tr("Soften Texture"),
        body: tr("Lower <b>Texture</b> slightly to take the sharp digital edge off fine detail."),
        layer: "photo",
        target: '[data-field="texture"]',
        sets: photoSets("texture") },
      { title: tr("Grain and halation"),
        body: tr("With <b>Emulate film</b> on, set <b>Grain</b> to taste. <b>Halation</b> is the red glow film has round bright lights, so it is only set for a photo with lights in it."),
        layer: "photo",
        target: () => ($("#film-enabled").checked
          ? ['[data-film-row="grain"]', '[data-film-row="halation"]']
          : [".film-enable", "#film-stocks", "#film-emulsions"]),
        sets: filmSets("grain", "halation") },
      PEOPLE_STEP,
    ],
  },
  // The next two are a lecture's way of grading by hue angle
  // (youtu.be/y5BZH9uR7HE). The angles are the lecture's; the Strengths are worked
  // out on the photo.
  {
    id: "teal-orange",
    name: tr("Teal and orange, by hue angle"),
    desc: tr("The cinema look from two numbers, 30\u00b0 and 190\u00b0."),
    steps: [
      openingStep({ title: tr("A colour is an angle"),
        body: tr("On the hue wheel every colour is a number: <b>red 0\u00b0</b>, <b>yellow 60\u00b0</b>, <b>green 120\u00b0</b>, <b>cyan 180\u00b0</b>, <b>blue 240\u00b0</b>, <b>magenta 300\u00b0</b>. Orange is halfway from red to yellow, so 30\u00b0. Teal is just past cyan, about 190\u00b0."),
        layer: "photo",
        target: "#grade-wheel" }),
      gradeStep("highlights", () => guideHue("highlights", 30), { title: tr("Orange in the highlights"),
        body: tr("Orange, 30\u00b0, with <b>Strength</b> as far up as the bright areas of this photo need to turn warm. Lower it if white walls and clouds look painted.") }),
      gradeStep("shadows", () => guideHue("shadows", 190), { title: tr("Teal in the shadows"),
        body: tr("Teal runs from 185 (greener) to 200 (bluer), and leans the way the photo's own blues and greens do. Raise <b>Strength</b> until the dark areas set off the orange. Go by eye: a saturation number from a Lightroom video does not carry over.") }),
      PEOPLE_STEP,
      { ...COMPARE_STEP,
        body: tr("Hold <kbd>C</kbd> (or press and hold this button) to check against the original. If the colours are the first thing you notice, lower both Strengths.") },
    ],
  },
  {
    id: "opposite-colours",
    name: tr("Opposite colours, with a midtone"),
    desc: tr("Two hues 180\u00b0 apart, and a third between."),
    steps: [
      openingStep({ title: tr("Set for you, from the photo's own colour"),
        body: tr("The guide looks for a warm colour in the bright areas and builds on it: its opposite in the shadows, and a third between the two where it is needed. Any colour on the wheel will do to start from."),
        layer: "photo",
        target: "#grade-wheel" }),
      gradeStep("highlights", () => guideHue("highlights", 30), { title: tr("Start from one colour"),
        body: tr("The other hues are worked out from this one: the photo's own, or orange at 30\u00b0 where it has none. If you change it, set the shadows again in the next step.") }),
      gradeStep("shadows", () => gradeRelations("shadows")[0].hue, { title: tr("Its opposite in the shadows"),
        body: tr("Opposites face each other on the wheel, so add or take away 180: orange at 30\u00b0 is answered by sky blue at 210\u00b0. This is colder than teal, and a harder contrast. To soften it, lower this <b>Strength</b> first.") }),
      gradeStep("midtones", null, { title: tr("Settle the midtones"),
        body: tr("Both colours reach into the midtones. If it looks muddy there, or the blue stands out, a third colour ties them together.<ul><li><b>Next to highlights</b>: warm and kind to skin. Set where there are people.</li><li><b>Halfway</b>: neutral. Set for scenes full of green.</li><li><b>Next to shadows</b>: teal all over and uneasy, like cross-processed film.</li></ul>") }),
      PEOPLE_STEP,
      { ...COMPARE_STEP,
        body: tr("Hold <kbd>C</kbd> (or press and hold this button) to check against the original. If the colours are the first thing you notice, lower both Strengths.") },
    ],
  },
  // Techniques: each is one idea carried through, and changes the whole photo.
  {
    id: "black-white",
    name: tr("Black and white, by colour"),
    desc: tr("Dark skies and light skin, as with a colour filter."),
    steps: [
      openingStep({ title: tr("Set for you, starting with the colour out"),
        body: tr("With <b>Saturation</b> at \u2212100, red and green of the same brightness turn into the same grey. The next step keeps them apart."),
        layer: "photo",
        target: '[data-field="saturation"]',
        sets: photoSets("saturation") }),
      { title: tr("Choose how dark each colour is"),
        body: tr("The <b>Colour mixer</b> still sees the colours. <b>Luminance</b> down on blue darkens a sky, and up on orange lights skin, as an orange filter does on black and white film. If a sky turns blotchy, bring blue back up."),
        layer: "photo",
        band: "blue",
        target: ["#hsl-bands", "#hsl-fields"],
        sets: bandSets("red", "orange", "yellow", "green", "aqua", "blue") },
      { title: tr("Black, white and all between"),
        body: tr("<b>Contrast</b> goes up until the photo runs from nearly black to nearly white, and stays where it was if it does already. Take it back for fog or soft light."),
        layer: "photo",
        target: '[data-field="contrast"]',
        sets: photoSets("contrast") },
      { title: tr("Hold the edges in"),
        body: tr("A slightly dark <b>Vignette</b> keeps the eye inside the frame, which matters more without colour to hold it."),
        layer: "photo",
        target: '[data-field="vignette"]',
        sets: photoSets("vignette") },
      { ...COMPARE_STEP,
        body: tr("Hold <kbd>C</kbd> (or press and hold this button) to check against the original. What stood out by its colour should now stand out by its brightness.") },
    ],
  },
  {
    id: "dodge-burn",
    name: tr("Dodge and burn, by brightness"),
    desc: tr("Lifts the lights and deepens the darks for depth."),
    steps: [
      openingStep({ title: tr("Set for you, on two layers"),
        body: tr("Darkroom printers held light back from some parts and gave others more. Here one layer selects the bright third of the photo and another the dark third, by brightness, so there is nothing to paint and no edge to see."),
        target: ["#mask-list", "#mask-new"] }),
      layerStep("brights", tr("Brights"), ["exposure"], { title: tr("Dodge: lift the lights"),
        body: tr("<b>Exposure</b> up on the bright parts makes light look like it lands there. Stop before white things lose their detail.") }),
      layerStep("darks", tr("Darks"), ["exposure"], { title: tr("Burn: deepen the darks"),
        body: tr("<b>Exposure</b> down on the dark parts gives the photo weight. If hair or dark clothes turn into one black shape, bring it back up.") }),
      layerStep("brights", tr("Brights"), ["temp"], { title: tr("Yours: warm light"),
        body: tr("The guide leaves the colour alone. A little <b>Temperature</b> on the bright parts only looks like late sun, and the shadows stay cool.") }),
      { ...COMPARE_STEP,
        body: tr("Hold <kbd>C</kbd> (or press and hold this button) to check against the original. It should look deeper, not brighter or darker.") },
    ],
  },
  {
    id: "side-light",
    name: tr("Sunlight from the side"),
    desc: tr("Low, warm sun from the brighter side of the photo."),
    steps: [
      openingStep({ title: tr("Set for you, starting with where it comes from"),
        body: tr("The guide puts the sun on the side that is the brighter one already, so the shadows in the photo agree with it. To move it, drag its <b>Radial</b> layer along the edge."),
        target: ["#mask-list", "#mask-new"] }),
      layerStep("sun", tr("Sun"), ["temp", "exposure"], { title: tr("Warm and bright"),
        body: tr("<b>Temperature</b> is how low the sun is, and <b>Exposure</b> how strong. Sunlight that is warm but not bright looks like a stain, so move them together.") }),
      layerStep("sun", tr("Sun"), ["dehaze"], { title: tr("Light in the air"),
        body: tr("<b>Dehaze</b> below zero on the same layer lets the light hang in the air, as it does when you shoot towards the sun.") }),
      layerStep("shade", tr("Far side"), ["exposure"], { title: tr("Let the far side fall off"),
        body: tr("Light from one side leaves the other darker. A <b>Gradient</b> from the far edge does that, and makes the sun look stronger without raising it.") }),
      { title: tr("A soft bloom"),
        body: tr("A little <b>Glow</b> on the whole photo spreads the brightest parts."),
        layer: "photo",
        target: '[data-field="glow"]',
        sets: photoSets("glow") },
      { ...COMPARE_STEP,
        body: tr("Hold <kbd>C</kbd> (or press and hold this button) to check against the original. If a shadow in the photo points towards the sun, move the sun to the other side.") },
    ],
  },
  {
    id: "dusk",
    name: tr("Day to dusk"),
    desc: tr("Turns daylight into blue evening, as films do."),
    steps: [
      openingStep({ title: tr("Set for you, starting with the light down"),
        body: tr("Films shoot evenings by day and darken them. <b>Exposure</b> goes down until the photo is as dark as one taken after sunset. It works best without hard sun and shadows."),
        layer: "photo",
        target: '[data-field="exposure"]',
        sets: photoSets("exposure") }),
      { title: tr("Put the sky out"),
        body: tr("A bright sky gives the day away, so <b>Highlights</b> come down further than the rest."),
        layer: "photo",
        target: '[data-field="highlights"]',
        sets: photoSets("highlights") },
      { title: tr("Blue, with less colour"),
        body: tr("After sunset the light is blue and colours are hard to see: <b>Temperature</b> and <b>Saturation</b> down."),
        layer: "photo",
        target: ['[data-field="temp"]', '[data-field="saturation"]'],
        sets: photoSets("temp", "saturation") },
      layerStep("face", tr("Face"), ["exposure", "temp"], { title: tr("A lamp on the faces"),
        body: tr("Where there are faces, a <b>Face</b> layer lights and warms them, as a street lamp or a window would. Keep it dimmer than you would by day.") }),
      { title: tr("Darker corners"),
        body: tr("A dark <b>Vignette</b> closes the evening in."),
        layer: "photo",
        target: '[data-field="vignette"]',
        sets: photoSets("vignette") },
      { ...COMPARE_STEP,
        body: tr("Hold <kbd>C</kbd> (or press and hold this button) to check against the original. If it only looks underexposed, make it bluer before you make it brighter.") },
    ],
  },
];

const guideState = {
  guide: null,
  steps: [],
  i: 0,
  initialSig: [],
  done: [],
  compared: new Set(),
  blemishes: new Set(),
  targetKey: "",
  busy: false,
  auto: null,          // what setting a guide did, and on which photo (guideSet)
  scrollTimer: null,
};

function guidePanelOpen() {
  const panel = $("#guide-panel");
  return !!panel && !panel.classList.contains("hidden");
}

function openGuidePanel(open) {
  if (open) openPresetPanel(false);
  $("#guide-panel").classList.toggle("hidden", !open);
  $("#guide-open").setAttribute("aria-expanded", String(open));
  $("#guide-open").classList.toggle("active", open);
  if (open) renderGuideList();
}

function renderGuideList() {
  const list = $("#guide-list");
  if (!list) return;
  const activeId = guideState.guide ? guideState.guide.id : "";
  list.innerHTML = GUIDES.map((g) =>
    `<div class="guide-item${g.id === activeId ? " active" : ""}" data-guide-item="${g.id}">` +
    `<div class="guide-item-text">` +
    `<span class="guide-item-name">${escapeHtml(g.name)}</span>` +
    `<span class="guide-item-desc">${escapeHtml(g.desc)}</span></div>` +
    `<button type="button" data-guide-start="${g.id}">${tr("Start")}</button>` +
    `</div>`).join("");
}

function resolveGuideTarget(spec) {
  if (!spec) return [];
  if (typeof spec === "function") return resolveGuideTarget(spec());
  if (Array.isArray(spec)) return spec.flatMap(resolveGuideTarget);
  if (spec instanceof Element) return [spec];
  const root = $("#edit-modal");
  const el = (root && root.querySelector(spec)) || $(spec);
  return el ? [el] : [];
}

function rawGuideEls(step) {
  return step && step.target ? resolveGuideTarget(step.target) : [];
}

function visibleGuideEls(step) {
  return rawGuideEls(step).filter((el) => {
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0;
  });
}

function unionRect(els) {
  let left = Infinity, top = Infinity, right = -Infinity, bottom = -Infinity;
  for (const el of els) {
    const r = el.getBoundingClientRect();
    if (r.left < left) left = r.left;
    if (r.top < top) top = r.top;
    if (r.right > right) right = r.right;
    if (r.bottom > bottom) bottom = r.bottom;
  }
  return { left, top, right, bottom };
}

function guideElementKey(els) {
  return els.map((e) => e.id || e.dataset.field || e.dataset.filmRow || e.className).join("|");
}

function guideStepSignature(step) {
  if (!editSession.edit || !step) return "";
  const parts = [];
  const seen = new Set();
  const add = (tag, val) => {
    if (!seen.has(tag)) { seen.add(tag); parts.push(`${tag}=${val}`); }
  };
  if (step.watchFields) {
    const src = step.action ? ((activeMask() && activeMask().adj) || EDIT_NEUTRAL) : adjTarget();
    for (const k of step.watchFields) add(`edit:${k}`, r1(src[k]));
  }
  if (step.zone) {
    const v = gradeZoneVals(step.zone);
    add(`grade:${step.zone}`, `${r1(v.hue)},${r1(v.sat)}`);
  }
  for (const el of rawGuideEls(step)) {
    const query = (sel) => [
      ...(el.matches(sel) ? [el] : []),
      ...el.querySelectorAll(sel),
    ];
    for (const sl of query("input[data-edit]")) {
      const k = sl.dataset.edit;
      add(`edit:${k}`, r1(adjTarget()[k]));
    }
    for (const sl of query('input[id^="portrait-"]')) {
      const k = sl.id.slice("portrait-".length);
      if (PORTRAIT_KEYS.includes(k)) {
        const { p, entry } = portraitTarget();
        add(`portrait:${k}`, r1((entry || p)[k]));
      }
    }
    if (query("input[data-hsl], #hsl-bands, #hsl-fields").length) {
      add("hsl", canonHsl(adjTarget().hsl));
    }
    if (query("input[data-film], #film-enabled, #film-stocks, #film-emulsions").length) {
      add("film", canonFilm(adjTarget().film));
    }
    if (query("#edit-curve").length) {
      const chans = step.channels || [step.channel || curveState.channel];
      for (const ck of chans) add(`curve:${ck}`, canonCurve(adjTarget()[ck]));
      if (chans.includes("curve")) {
        add("levels", [adjTarget().black_point, adjTarget().white_point, adjTarget().gamma].map(r1).join(","));
      }
    }
    if (query("#portrait-blemishes").length) {
      add("healing", JSON.stringify(editSession.edit.healing || null));
    }
  }
  return parts.join("|");
}

function isGuideStepDone(step, idx) {
  if (!step || !editSession.edit) return false;
  if (step.target === "#edit-compare") return guideState.compared.has(idx);
  const sig = guideStepSignature(step);
  const init = guideState.initialSig[idx];
  const changed = init !== undefined && sig !== "" && sig !== init;
  // A hue alone shows nothing, so the step is not done with it.
  if (step.zone) return changed && !!r1(gradeZoneVals(step.zone).sat);
  if (rawGuideEls(step).some((el) => el.id === "portrait-blemishes" || el.querySelector("#portrait-blemishes"))) {
    if (guideState.blemishes.has(idx)) return true;
  }
  if (step.action && !step.watchFields) return !!step.action.done();
  if (step.action && step.watchFields) return !!step.action.done() && changed;
  return changed;
}

function syncGuideLayout() {
  if (!editSession.relPath) return;
  const side = $(".edit-side");
  if (side) setEditSideWidth(savedEditSideWidth(), false);
  requestAnimationFrame(() => {
    layoutPreviewImage();
    resizeOverlay();
    if (guideState.guide) placeGuide(visibleGuideEls(guideState.steps[guideState.i]));
  });
}

function startGuide(id) {
  const guide = GUIDES.find((g) => g.id === id);
  if (!guide) throw new Error(`unknown guide ${id}`);
  openGuidePanel(false);
  // Only drop steps whose control does not exist in the editor DOM at all;
  // controls inside closed sections or other tabs are revealed per step.
  const steps = guide.steps.filter((st) => !st.target || rawGuideEls(st).length > 0);
  if (!steps.length) return;
  guideState.guide = guide;
  guideState.steps = steps;
  guideState.i = 0;
  guideState.initialSig = new Array(steps.length);
  guideState.done = new Array(steps.length).fill(false);
  guideState.compared.clear();
  guideState.blemishes.clear();
  guideState.targetKey = "";
  $("#guide-rail").classList.remove("hidden");
  $("#guide-open").classList.add("running");
  syncGuideLayout();
  showGuideStep(1);
}

function stopGuide() {
  if (!guideState.guide) {
    $("#guide-rail").classList.add("hidden");
    $("#guide-spot").classList.add("hidden");
    $("#guide-open").classList.remove("running");
    return;
  }
  guideState.guide = null;
  guideState.steps = [];
  guideState.targetKey = "";
  $("#guide-rail").classList.add("hidden");
  $("#guide-spot").classList.add("hidden");
  $("#guide-open").classList.remove("running");
  syncGuideLayout();
}

function guideStep(delta) {
  if (!guideState.guide) return;
  if (editHistory.timer) settleEditHistory();
  const next = guideState.i + delta;
  if (next < 0) return;
  if (next >= guideState.steps.length) { stopGuide(); return; }
  guideState.i = next;
  showGuideStep(delta);
}

// Switch to the tab, open the accordion and pick the sub-view a step's control
// lives in, the same way the user would reach it by hand.
function revealGuideStep(step) {
  // activeMask, not editingLayer: from the Retouch tab no layer is "being
  // edited", but the one still selected becomes the sliders' target the moment
  // the Adjust tab opens below, and Glow would land on the Face layer.
  if (step.layer === "photo" && activeMask()) selectMask(-1);
  else if (step.layer && step.layer !== "photo" && step.layer !== "keep") {
    selectExistingGuideLayer(step.layer);
  }
  if (step.channel && curveState.channel !== step.channel) {
    curveState.channel = step.channel;
    renderCurveChannels();
    drawCurve();
  }
  if (step.band && hslState.band !== step.band) {
    hslState.band = step.band;
    renderHslPanel();
  }
  if (step.zone && gradeState.zone !== step.zone) {
    gradeState.zone = step.zone;
    renderGradePanel();
  }
  const els = rawGuideEls(step);
  if (!els.length) return;
  const tabEl = els[0].closest(".edit-tab[data-tab]");
  if (tabEl && editSession.tab !== tabEl.dataset.tab) setEditTab(tabEl.dataset.tab);
  for (const el of els) {
    for (let d = el.closest("details"); d; d = d.parentElement.closest("details")) {
      if (d.open) continue;
      d.open = true;
      if (d.id === "edit-curve-group") drawCurve();
    }
  }
}

function scrollGuideElsIntoView(els) {
  if (!els.length) return;
  if (els.length > 1) els[els.length - 1].scrollIntoView({ block: "nearest", inline: "nearest" });
  els[0].scrollIntoView({ block: "nearest", inline: "nearest" });
}

function showGuideStep(dir = 1) {
  if (!guideState.guide) return;
  const step = guideState.steps[guideState.i];
  revealGuideStep(step);
  const els = visibleGuideEls(step);
  // Skip a step only when its control genuinely cannot be shown even after
  // opening its tab and section.
  if (step.target && !els.length) {
    const next = guideState.i + (dir >= 0 ? 1 : -1);
    if (next >= 0 && next < guideState.steps.length) {
      guideState.i = next;
      showGuideStep(dir);
    } else if (dir >= 0) {
      stopGuide();
    }
    return;
  }
  if (guideState.initialSig[guideState.i] === undefined) {
    guideState.initialSig[guideState.i] = guideStepSignature(step);
  }
  guideState.done[guideState.i] = isGuideStepDone(step, guideState.i);
  guideState.targetKey = guideElementKey(els);

  const n = guideState.steps.length;
  $("#guide-name").textContent = guideState.guide.name;
  $("#guide-count").textContent = `${guideState.i + 1} / ${n}`;
  $("#guide-title").textContent = step.title;
  $("#guide-body").innerHTML = step.body;
  renderGuideSet(step);
  $("#guide-back").disabled = guideState.i === 0;
  setBtnLabel($("#guide-next"), guideState.i === n - 1 ? tr("Done") : tr("Next"));
  syncGuideAction(step);
  renderGuideProgress();
  scrollGuideElsIntoView(els);
  placeGuide(els);
}

function syncGuideAction(step) {
  const wrap = $("#guide-setup");
  if (!step.action) {
    wrap.classList.add("hidden");
    return;
  }
  wrap.classList.remove("hidden");
  const { label, note, doneNote, blocked } = step.action;
  const say = (words) => (typeof words === "function" ? words() : words);
  const done = !!step.action.done();
  const first = blocked ? blocked() : "";   // what has to be done before it can run
  const btn = $("#guide-do");
  btn.disabled = guideState.busy || done || !!first;
  setBtnLabel(btn, label ? label() : tr("Do it"));
  $("#guide-setup-note").textContent = done ? say(doneNote) : first || say(note);
}

function renderGuideProgress() {
  if (!guideState.guide) return;
  const checked = !!guideState.done[guideState.i];
  $("#guide-check").classList.toggle("hidden", !checked);
  $("#guide-dots").innerHTML = guideState.steps.map((_, k) => {
    const cls = [k === guideState.i ? "on" : "", guideState.done[k] ? "done" : ""]
      .filter(Boolean).join(" ");
    return `<span class="${cls}"></span>`;
  }).join("");
}

function placeGuide(els) {
  placeGuideSpot(els);
  placeGuideCard(els);
}

function placeGuideSpot(els) {
  const spot = $("#guide-spot");
  if (!guideState.guide || !els || !els.length) {
    spot.classList.add("hidden");
    return;
  }
  const pad = 5;
  const box = unionRect(els);
  const left = box.left - pad;
  const right = box.right + pad;
  let top = box.top - pad;
  let bottom = box.bottom + pad;
  // Clip to the scrolling controls column so a scrolled-away slider never
  // leaves its ring floating over the tabs above or Save below.
  const scroller = els[0].closest(".edit-controls");
  if (scroller) {
    const sr = scroller.getBoundingClientRect();
    top = Math.max(top, sr.top);
    bottom = Math.min(bottom, sr.bottom);
  }
  if (bottom - top < 8 || right - left < 8) {
    spot.classList.add("hidden");
    return;
  }
  spot.classList.remove("hidden");
  Object.assign(spot.style, {
    left: `${Math.round(left)}px`,
    top: `${Math.round(top)}px`,
    width: `${Math.round(right - left)}px`,
    height: `${Math.round(bottom - top)}px`,
  });
}

function placeGuideCard(els) {
  const rail = $("#guide-rail"), card = $("#guide-card");
  if (!guideState.guide || !rail || rail.classList.contains("hidden")) return;
  const rr = rail.getBoundingClientRect();
  if (!rr.height) return;
  const maxTop = Math.max(0, rr.height - card.offsetHeight);
  if (!els || !els.length) {
    card.style.top = `${Math.min(maxTop, 36)}px`;
    return;
  }
  const box = unionRect(els);
  const ideal = (box.top + box.bottom) / 2 - rr.top - Math.min(56, card.offsetHeight * 0.3);
  card.style.top = `${Math.round(Math.min(maxTop, Math.max(0, ideal)))}px`;
}

function syncGuideStep() {
  if (!guideState.guide) return;
  const i = guideState.i;
  const step = guideState.steps[i];
  if (!step) return;
  const done = isGuideStepDone(step, i);
  if (done !== guideState.done[i]) {
    guideState.done[i] = done;
    renderGuideProgress();
  }
  if (step.action) syncGuideAction(step);
  renderGuideSet(step);
  if (typeof step.target === "function") {
    const els = visibleGuideEls(step);
    const key = guideElementKey(els);
    if (key !== guideState.targetKey) {
      guideState.targetKey = key;
      scrollGuideElsIntoView(els);
      placeGuide(els);
    }
  }
}

function guideMarkCompared() {
  if (!guideState.guide) return;
  const step = guideState.steps[guideState.i];
  if (step && step.target === "#edit-compare") {
    guideState.compared.add(guideState.i);
    syncGuideStep();
  }
}

function guideMarkBlemishes() {
  if (!guideState.guide) return;
  const step = guideState.steps[guideState.i];
  if (step && rawGuideEls(step).some((el) => el.id === "portrait-blemishes" || el.querySelector("#portrait-blemishes"))) {
    guideState.blemishes.add(guideState.i);
    syncGuideStep();
  }
}

async function runGuideAction() {
  if (!guideState.guide || guideState.busy) return;
  const i = guideState.i;
  const step = guideState.steps[i];
  assertGuideAction(step);
  if (editHistory.timer) settleEditHistory();
  guideState.busy = true;
  syncGuideAction(step);
  await step.action.run();
  if (editHistory.timer) settleEditHistory();
  guideState.busy = false;
  if (!guideState.guide) return;
  // The step's values are now the new layer's, not whatever was selected
  // before: measure "changed" from here, or a fresh layer's 0 against an
  // earlier layer's +30 would tick the step before the user moved anything.
  // Setting a zone's hue makes no layer: the zone is the one it was.
  if (guideState.steps[i] === step && !step.zone) guideState.initialSig[i] = guideStepSignature(step);
  syncGuideStep();
}

function assertGuideAction(step) {
  if (!step || !step.action) throw new Error("guide step has no setup action");
}

// Every control a guide names must exist. A renamed id would otherwise make its
// step drop out of the guide unnoticed (startGuide skips steps with no control,
// which is meant for state, not for typos). Function targets are checked in the
// branch the empty editor shows, plus a layer step's slider.
function assertGuideTargets() {
  const check = (spec, where) => {
    if (!spec) return;
    if (typeof spec === "function") { check(spec(), where); return; }
    if (Array.isArray(spec)) { spec.forEach((s) => check(s, where)); return; }
    if (spec instanceof Element) return;
    if (!$(spec)) throw new Error(`guide ${where}: nothing matches ${spec}`);
  };
  for (const g of GUIDES) {
    g.steps.forEach((st, k) => {
      check(st.target, `${g.id} step ${k + 1}`);
      check(st.slider, `${g.id} step ${k + 1}`);
    });
  }
}

function bindGuides() {
  assertGuideTargets();
  $("#guide-open").addEventListener("click", () => openGuidePanel(!guidePanelOpen()));
  $("#guide-list").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-guide-start]");
    if (!btn) return;
    startGuide(btn.dataset.guideStart);
    // Only when Start is pressed: a guide carried to the next photo offers it on a
    // button, so that looking through photos never changes them.
    runGuideAction();
  });
  $("#guide-next").addEventListener("click", () => guideStep(1));
  $("#guide-back").addEventListener("click", () => guideStep(-1));
  $("#guide-stop").addEventListener("click", stopGuide);
  $("#guide-do").addEventListener("click", runGuideAction);

  const controls = $("#edit-modal .edit-controls");
  controls.addEventListener("scroll", () => {
    if (!guideState.guide) return;
    const modal = $("#edit-modal");
    modal.classList.add("guide-scrolling");
    clearTimeout(guideState.scrollTimer);
    guideState.scrollTimer = setTimeout(() => modal.classList.remove("guide-scrolling"), 120);
    placeGuideSpot(visibleGuideEls(guideState.steps[guideState.i]));
  }, { passive: true });

  $("#edit-modal").addEventListener("toggle", () => {
    if (guideState.guide) placeGuide(visibleGuideEls(guideState.steps[guideState.i]));
  }, true);

  // When a section inside a tab grows or shrinks (adding a layer opens its
  // detail form, face analysis adds the face chips), keep the ring on target.
  const ro = new ResizeObserver(() => {
    if (guideState.guide) placeGuideSpot(visibleGuideEls(guideState.steps[guideState.i]));
  });
  $$("#edit-modal .edit-tab").forEach((tab) => ro.observe(tab));
  // The card grows once there is something to say it set: its buttons stay in view.
  new ResizeObserver(() => {
    if (guideState.guide) placeGuideCard(visibleGuideEls(guideState.steps[guideState.i]));
  }).observe($("#guide-card"));

  window.addEventListener("resize", () => {
    if (guideState.guide) placeGuide(visibleGuideEls(guideState.steps[guideState.i]));
  });
}

// ---------- new-project wizard ----------
// `photoInfo` is the folder check for what is in the photo-folder field now,
// or null while it is stale; `sceneTouched` stops the suggestion from undoing
// a grouping the user picked by hand. `shots` is the capture-time read the
// grouping preview draws from, for the folders named by `shotsKey`.
const wizardState = {
  step: 1, sceneMode: "folder", subjectPreset: "",
  photoInfo: null, inspectTimer: null, sceneTouched: false,
  shots: null, shotsKey: "",
};

function openWizard({ first = false } = {}) {
  if (!workspaceState.current) {
    tell(tr("Add a workspace first"), tr("A workspace is the folder your projects are kept in."));
    return;
  }
  wizardState.step = 1;
  wizardState.sceneMode = "folder";
  wizardState.subjectPreset = "";
  wizardState.photoInfo = null;
  wizardState.sceneTouched = false;
  $("#wizard-title").textContent = first ? tr("Your first project") : tr("New project");
  $("#wiz-photo-dir").placeholder = examplePhotoDir();
  $("#wiz-photo-info").textContent = "";
  $("#wiz-photo-info").className = "folder-info";
  $("#wiz-scene-note").textContent = "";
  $("#wiz-photo-dir").value = "";
  $("#wiz-jpeg-subdir").value = "";
  $("#wiz-raw-subdir").value = "";
  $("#wiz-project-name").value = "";
  $("#wiz-gap").value = 30;
  $("#wiz-gap-range").value = 30;
  paintSlider($("#wiz-gap-range"));
  $("#wiz-gap-row").style.display = "none";
  wizardState.shots = null;
  wizardState.shotsKey = "";
  $$("#wiz-scene-cards .option-card").forEach((c) =>
    c.classList.toggle("active", c.dataset.value === "folder"),
  );
  $$("#wiz-subject-cards .option-card").forEach((c) =>
    c.classList.toggle("active", c.dataset.value === ""),
  );
  syncWizardTargetHint();
  showWizardStep(1);
  $("#wizard").classList.remove("hidden");
}

function closeWizard() {
  $("#wizard").classList.add("hidden");
}

function showWizardStep(n) {
  wizardState.step = n;
  $$(".wizard-step").forEach((s) =>
    s.classList.toggle("hidden", parseInt(s.dataset.step, 10) !== n),
  );
  $("#wizard-step-indicator").textContent = tr`Step ${n} of 3`;
  $("#wizard-back").disabled = n === 1;
  const onLast = n === 3;
  $("#wizard-next").classList.toggle("hidden", onLast);
  $("#wizard-create").classList.toggle("hidden", !onLast);
  if (n === 2 && !$("#wiz-project-name").value.trim()) {
    // Suggest a name from the photo folder.
    const bn = basename($("#wiz-photo-dir").value.trim());
    if (bn) { $("#wiz-project-name").value = bn; }
  }
  syncWizardTargetHint();
  if (n === 2) loadWizardShots();
  if (onLast) renderWizardSummary();
}

// Where the new project's folder will be made.
function wizardTargetDir() {
  const name = $("#wiz-project-name").value.trim() || "<name>";
  if (workspaceState.location === "photos") {
    const photos = $("#wiz-photo-dir").value.trim() || "<photos>";
    return joinPath(joinPath(photos, ".pickapicka"), name);
  }
  return joinPath(workspaceState.current || "<workspace>", name);
}

function syncWizardTargetHint() {
  $("#wiz-target-hint").textContent = wizardTargetDir() + (workspaceState.sep || "/");
}

// A believable path for this machine, built from the home folder the default
// workspace sits in, so the placeholder shows which way the slashes go.
function examplePhotoPath() {
  const home = workspaceState.defaultDir ? dirname(workspaceState.defaultDir) : "";
  return home ? joinPath(joinPath(home, "Pictures"), "2026-05-wedding") : "/path/to/photos";
}
function examplePhotoDir() {
  return workspaceState.defaultDir ? tr`e.g. ${examplePhotoPath()}` : examplePhotoPath();
}

function setWizardSceneMode(mode) {
  wizardState.sceneMode = mode;
  setOptionCardValue("#wiz-scene-cards", mode);
  $("#wiz-gap-row").style.display = sceneModeTimed(mode) ? "" : "none";
  renderScenePreview();
}

// ---------- the grouping preview, on the folder's own photos ----------
// The server reads every shot's capture time once (folderinfo.shots, the way
// scoring pairs RAW and JPEG); the split for any gap is then worked out here,
// on every slider move, with the same rule as scenes.group_by_time_gap: sort by
// time, and start a new scene where the pause is longer than the gap.

async function loadWizardShots() {
  const path = $("#wiz-photo-dir").value.trim();
  const sub = $("#wiz-jpeg-subdir").value.trim();
  const rawSub = $("#wiz-raw-subdir").value.trim();
  const key = `${path}|${sub}|${rawSub}`;
  if (wizardState.shotsKey === key && wizardState.shots) { renderScenePreview(); return; }
  wizardState.shotsKey = key;
  wizardState.shots = null;
  renderScenePreview();
  const res = await fetch("/api/folder/shots", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path, jpeg_subdir: sub, raw_subdir: rawSub }),
  });
  if (wizardState.shotsKey !== key) return;          // the folder changed meanwhile
  wizardState.shots = res.ok ? await res.json() : { error: tr`Could not read the folder (${res.status}).` };
  suggestSceneMode(wizardState.shots);
  renderScenePreview();
}

function timeGapScenes(times, gapMin) {
  const out = [];
  let cur = null;
  for (const t of times) {
    if (!cur || t - cur.end > gapMin * 60) { cur = { start: t, end: t, times: [] }; out.push(cur); }
    cur.times.push(t);
    cur.end = t;
  }
  return out;
}

function fmtDuration(sec) {
  const m = Math.round(sec / 60);
  if (m < 60) return tr`${m} min`;
  const h = Math.floor(m / 60), r = m % 60;
  return r ? tr`${h} h ${r} min` : tr`${h} h`;
}

// Capture times come as the camera's wall clock counted as if it were UTC
// (folderinfo._wall_seconds), so they are formatted back in UTC to show it.
function fmtClock(sec) {
  return new Date(sec * 1000).toLocaleTimeString(UI_LOCALE, { hour: "2-digit", minute: "2-digit", timeZone: "UTC" });
}

function renderScenePreview() {
  const box = $("#wiz-scene-preview");
  if (!box) return;
  const shots = wizardState.shots;
  if (!shots) { box.innerHTML = `<p class="sp-wait">${tr("Looking at your photos…")}</p>`; return; }
  if (shots.error) { box.innerHTML = `<p class="sp-wait">${escapeHtml(shots.error)}</p>`; return; }
  const preview = { folder: folderPreview, time_gap: timeGapPreview, folder_time: folderTimePreview };
  box.innerHTML = preview[wizardState.sceneMode](shots)
    + (shots.truncated ? `<p class="sp-note">${tr`Only the first ${shots.shots.toLocaleString()} photos were
      read.`}</p>` : "");
}

function folderPreview(shots) {
  const folders = shots.folders;
  if (folders.length === 1 && folders[0].name === "(none)") {
    return `<p class="sp-head">${tr`All ${plural(shots.shots, "photo")} are directly in this folder, so this
      would be <b>one scene</b>.`}</p>`
      + `<p class="sp-note">${tr("By time gap would split them where you paused.")}</p>`;
  }
  const max = Math.max(...folders.map((f) => f.count));
  const rows = folders.slice(0, 10).map((f) =>
    `<div class="sp-row"><span class="sp-name">${escapeHtml(f.name === "(none)" ? tr("Loose photos") : f.name)}</span>`
    + `<span class="sp-bar"><i style="width:${(100 * f.count / max).toFixed(1)}%"></i></span>`
    + `<span class="sp-count">${f.count}</span></div>`).join("");
  const more = folders.length > 10 ? `<p class="sp-note">${tr`and ${folders.length - 10} more`}</p>` : "";
  return `<p class="sp-head">${tr`Your photos would make <b>${plural(folders.length, "scene")}</b>, one per
    folder:`}</p>`
    + rows + more;
}

// Each folder as a row, cut into its scenes at the gap: a segment per scene,
// as wide as its share of the folder's photos.
function folderTimePreview(shots) {
  const gap = parseInt($("#wiz-gap").value, 10) || 30;
  const folders = shots.by_folder || [];
  const rows = folders.map((f) => {
    const runs = timeGapScenes(f.times, gap).map((g) => g.times.length);
    if (f.untimed) runs.push(f.untimed);
    return { name: f.name, runs, total: f.times.length + f.untimed };
  });
  const total = rows.reduce((n, r) => n + r.runs.length, 0);
  const split = rows.filter((r) => r.runs.length > 1).length;
  const list = rows.slice(0, 10).map((r) =>
    `<div class="sp-row"><span class="sp-name">${escapeHtml(r.name === "(none)" ? tr("Loose photos") : r.name)}</span>`
    + `<span class="sp-bar sp-runs">${r.runs.map((n) =>
      `<i style="flex:${n} 1 0"></i>`).join("")}</span>`
    + `<span class="sp-count" title="${plural(r.runs.length, "scene")}">${r.total}</span></div>`).join("");
  const more = rows.length > 10 ? `<p class="sp-note">${tr`and ${rows.length - 10} more folders`}</p>` : "";
  return `<p class="sp-head">${tr`At a ${gap}-minute gap your photos make
    <b>${plural(total, "scene")}</b>${split ? tr`: ${plural(split, "folder")} split where you paused.` : tr`,
    one per folder: none of them has a pause that long.`}`}`
    + `</p>${list}${more}`;
}

function timeGapPreview(shots) {
  const gap = parseInt($("#wiz-gap").value, 10) || 30;
  const times = shots.times;
  if (!times.length) {
    return `<p class="sp-head">${tr("None of these photos has a capture time, so a time gap cannot split them.")}</p>`
      + `<p class="sp-note">${tr("Group by folder instead.")}</p>`;
  }
  const groups = timeGapScenes(times, gap);
  const sizes = groups.map((g) => g.times.length);
  const pauses = groups.slice(1).map((g, i) => g.start - groups[i].end);
  // A timeline with the long pauses cut out: each scene is as wide as it was
  // long (with a floor, so a burst is not a sliver), and a fixed break stands
  // for every pause that started a new scene.
  const W = 1000, H = 44, BREAK = groups.length > 1 ? Math.min(14, 300 / (groups.length - 1)) : 0;
  const span = groups.reduce((a, g) => a + (g.end - g.start), 0);
  const floor = Math.max(span / Math.max(groups.length, 1) * 0.25, 1);
  const weights = groups.map((g) => Math.max(g.end - g.start, floor));
  const unit = (W - BREAK * (groups.length - 1)) / weights.reduce((a, b) => a + b, 0);
  let x = 0, svg = "";
  groups.forEach((g, i) => {
    const w = weights[i] * unit;
    svg += `<g><rect x="${x.toFixed(1)}" y="8" width="${Math.max(w, 1).toFixed(1)}" height="28" />`;
    const dur = Math.max(g.end - g.start, 1);
    for (const t of g.times) {
      const cx = x + (g.end === g.start ? w / 2 : ((t - g.start) / dur) * w);
      svg += `<circle cx="${cx.toFixed(1)}" cy="22" r="3"/>`;
    }
    svg += "</g>";
    x += w;
    if (i < groups.length - 1) {
      svg += `<line x1="${(x + BREAK / 2).toFixed(1)}" y1="4" x2="${(x + BREAK / 2).toFixed(1)}" y2="40" stroke-dasharray="3 3"/>`;
      x += BREAK;
    }
  });
  const untimed = shots.untimed
    ? `<p class="sp-note">${tr`${plural(shots.untimed, "photo")} with no capture time go together into a scene
      of their own.`}</p>` : "";
  const detail = groups.length > 1
    ? tr`Largest ${sizes.length ? Math.max(...sizes) : 0} photos, smallest ${Math.min(...sizes)}. The shortest
      pause that split them was ${fmtDuration(Math.min(...pauses))}.`
    : tr`Nowhere did you pause for longer than ${fmtDuration(gap * 60)}${times.length > 1
        ? tr`; your longest pause was ${fmtDuration(Math.max(...times.slice(1).map((t, i) => t - times[i])))}.`
        : "."}`;
  return `<p class="sp-head">${tr`At a ${gap}-minute gap your photos make
    <b>${plural(groups.length, "scene")}</b>.`}</p>`
    + `<svg class="sp-timeline" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" aria-hidden="true">${svg}</svg>`
    + `<div class="sp-axis"><span>${fmtClock(times[0])}</span>`
    + `<span>${tr("each block is one scene; dashed lines are pauses, cut out")}</span>`
    + `<span>${fmtClock(times[times.length - 1])}</span></div>`
    + `<p class="sp-note">${detail}</p>${untimed}`;
}

// Check the photo folder as soon as one is chosen, and say what is in it, so
// a wrong folder is obvious here rather than after a failed create.
function showWizPhotoInfo(kind, html) {
  const box = $("#wiz-photo-info");
  box.className = "folder-info " + kind;
  box.innerHTML = (kind === "ok" ? icon("check") : kind ? icon("warning") : "")
    + `<span>${html}</span>`;
}

async function inspectWizardPhotoDir() {
  const path = $("#wiz-photo-dir").value.trim();
  const box = $("#wiz-photo-info");
  const show = showWizPhotoInfo;
  if (!path) { box.textContent = ""; box.className = "folder-info"; wizardState.photoInfo = null; return; }
  show("", tr("Looking in the folder…"));
  const info = await inspectFolder(path, workspaceState.current);
  if ($("#wiz-photo-dir").value.trim() !== path) return;   // typed on since
  const n = info.photos + info.raws;
  let usable = false;
  if (!info.absolute) {
    show("error", tr`Enter the full path of the folder, for example
      <code>${escapeHtml(examplePhotoPath())}</code>, or use Browse.`);
  } else if (!info.exists) {
    show("error", tr("That folder does not exist."));
  } else if (info.is_project) {
    show("error", tr("That is a project folder, not a photo folder. Choose the folder the photos are in."));
  } else if (info.contains_workspace) {
    show("error", tr("Your projects folder is inside this folder, so the project would end "
      + "up among your photos. Choose the folder of one shoot instead."));
  } else if (n === 0) {
    show("error", tr("No photos found in this folder or its subfolders (JPEG, PNG or RAW)."));
  } else {
    usable = true;
    const kinds = [info.photos && `${plural(info.photos, "JPEG/PNG file")}`,
                   info.raws && `${plural(info.raws, "RAW file")}`].filter(Boolean).join(tr(" and "));
    const where = info.subfolders
      ? tr`in ${plural(info.subfolders, "subfolder")}${info.loose ? tr`,
        plus ${info.loose.toLocaleString()} directly in the folder` : ""}`
      : tr("directly in this folder");
    if (info.truncated) {
      show("warn", tr`At least ${kinds} ${where}; counting stopped there. A folder this big takes a long time to
        score. The folder of a single shoot is usually what you want.`);
    } else {
      show("ok", tr`Found <b>${kinds}</b> ${where}.`);
    }
  }
  wizardState.photoInfo = { ...info, usable };
}

// Grouping by folder only makes scenes out of subfolders. With none, every photo
// would land in one scene, so time gaps are the better default there, as long
// as the photos carry capture times to split on.
function suggestSceneMode(shots) {
  const note = $("#wiz-scene-note");
  if (!shots || shots.error || !shots.shots) { note.textContent = ""; return; }
  const loose = shots.folders.length === 1 && shots.folders[0].name === "(none)";
  if (loose && shots.times.length > 1) {
    if (!wizardState.sceneTouched) setWizardSceneMode("time_gap");
    note.textContent = tr("Suggested for this folder: By time gap. The photos are not in "
      + "subfolders, so By folder would put them all in one scene.");
  } else if (!loose) {
    const long = (shots.by_folder || []).filter((f) => timeGapScenes(f.times, 30).length > 1);
    if (long.length) {
      if (!wizardState.sceneTouched) setWizardSceneMode("folder_time");
      note.textContent = long.length === 1
        ? tr`Suggested for this folder: Folder, then time. The photos are in subfolders, but ${long[0].name} has
          long pauses in it.`
        : tr`Suggested for this folder: Folder, then time. The photos are in subfolders, but ${long.length} of
          them have long pauses in them.`;
    } else {
      if (!wizardState.sceneTouched) setWizardSceneMode("folder");
      note.textContent = tr("Suggested for this folder: By folder. The photos are already "
        + "sorted into subfolders.");
    }
  } else {
    note.textContent = "";
  }
}

function renderWizardSummary() {
  const items = [
    [tr("Project name"), $("#wiz-project-name").value],
    [tr("Saved in"), wizardTargetDir()],
    [tr("Photos"), $("#wiz-photo-dir").value],
    [tr("JPEG subfolder"), $("#wiz-jpeg-subdir").value],
    [tr("RAW subfolder"), $("#wiz-raw-subdir").value],
    [tr("Scene grouping"), sceneGroupingLabel(
      { mode: wizardState.sceneMode, gap_minutes: parseInt($("#wiz-gap").value, 10) || 30 }, true)],
    [tr("Subject detection"), wizardState.subjectPreset ? trs(wizardState.subjectPreset) : tr("off")],
  ];
  $("#wiz-summary").innerHTML = items.filter(([, v]) => v)
    .map(([k, v]) => `<dt>${escapeHtml(k)}</dt><dd>${escapeHtml(v)}</dd>`)
    .join("");
}

function validateWizardStep(n) {
  if (n === 1) {
    return $("#wiz-photo-dir").value.trim() !== "" || tr("Choose a photo folder first");
  }
  if (n === 2) {
    if (!$("#wiz-project-name").value.trim()) return tr("Give the project a name");
    return true;
  }
  return true;
}

async function createProject() {
  const payload = {
    name: $("#wiz-project-name").value.trim(),
    workspace_dir: workspaceState.current,
    photo_dir: $("#wiz-photo-dir").value.trim(),
    jpeg_subdir: $("#wiz-jpeg-subdir").value.trim(),
    raw_subdir: $("#wiz-raw-subdir").value.trim(),
    scene_grouping_mode: wizardState.sceneMode,
    scene_grouping_gap_minutes: parseInt($("#wiz-gap").value, 10) || 30,
    // The server resolves a preset name into its COCO classes.
    subject_classes: wizardState.subjectPreset ? [wizardState.subjectPreset] : [],
  };
  $("#wizard-create").disabled = true;
  $("#wizard-create").textContent = tr("Creating…");
  const res = await fetch("/api/project/create", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  $("#wizard-create").disabled = false;
  $("#wizard-create").textContent = tr("Create project");
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    tell(tr("The project was not made"), errText(err, res));
    return;
  }
  showOpenProgress(tr("Creating project…"));
}

async function pickAndOpenProject() {
  const status = $("#landing-status");
  status.textContent = BROWSE_WAITING;
  try {
    const res = await fetch("/api/browse-folder", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ initial: null, purpose: "project" }),
    });
    if (!res.ok) {
      status.textContent = tr`Browse failed (${res.status}).`;
      return;
    }
    const result = await res.json();
    if (!result.path) { status.textContent = ""; return; }
    await openProjectByDir(result.path);
  } catch (err) {
    status.textContent = tr`Browse network error: ${err.message}`;
  }
}

function pollOpenStatus() {
  if (scorePollTimer) clearInterval(scorePollTimer);
  let finished = false;
  const tick = async () => {
    if (finished) return;
    let s;
    try {
      const stateRes = await fetch("/api/state", { cache: "no-store" });
      if (!stateRes.ok) return;
      s = (await stateRes.json()).opening || {};
    } catch { return; }
    showScoreProgress({
      // Reading RAW sizes happens once, for a project scored before they were
      // kept: part of loading it.
      step: s.phase === "done" || s.phase === "sizes" ? "loading" : s.phase,
      title: (s.phase === "scoring") ? (s.total ? tr`Scoring ${plural(s.total, "photo")}…` : tr("Getting ready to score…"))
        : (s.phase === "clustering") ? tr("Grouping faces…")
        : (s.phase === "scanning") ? tr("Finding photos…")
        : (s.phase === "sizes") ? tr("Reading the size of each RAW, once…")
        : tr("Opening the project…"),
      idx: s.idx, total: s.total, current: s.current, message: s.message,
    });
    if (!s.running) {
      finished = true;
      clearInterval(scorePollTimer);
      scorePollTimer = null;
      if (s.cancelled) {
        $("#score-progress").classList.add("hidden");
        showLanding();
        return;
      }
      if (s.error) {
        $("#score-progress").classList.add("hidden");
        showLanding();
        if (s.needs_relink) {
          openRelinkModal(s.needs_relink);   // photos moved → offer to re-link
        } else {
          tell(tr("The project did not open"), trs(s.error));
        }
        return;
      }
      $("#score-progress").classList.add("hidden");
      $("#score-title").textContent = tr("Scoring photos…");
      await bootMain();
      // The folder changed since the last score: say so, in the bar over the
      // photos, rather than the open re-scoring on its own as it used to.
      await checkChanges({ force: true });
    }
  };
  tick();
  scorePollTimer = setInterval(tick, 250);
}

async function bootMain() {
  await loadDb();
  const view = await restoreView();
  loadPresets();
  loadSubjects();
  loadFilmStocks();
  loadLooks();
  syncViewControls();
  renderSidebar();
  renderPeopleChips();
  syncSceneGroupingControls();
  // A remembered scene can be gone (rescored, regrouped or renamed), so fall
  // back to the first one. The page is only restored within the scene it was
  // counted in; anywhere else the number would point at unrelated photos.
  const scene = state.byScene.has(view.scene) ? view.scene : state.sceneOrder[0];
  if (scene) {
    selectScene(scene);
    const at = scene === view.scene && view.photo
      ? state.filteredPhotos.findIndex((p) => p.rel_path === view.photo) : -1;
    if (at >= 0) {
      state.cursorIdx = at;
      showCursor();
      if (view.viewer) openModal(at);
    } else if (scene === view.scene && view.page) {
      // The photo is gone from this filter (decided, or removed): its page.
      gotoPageIndex(view.page);
    }
  } else {
    renderMain();
  }
  viewRestored = true;
  maybeStartTour("main");
}

function setOptionCardValue(containerSelector, value) {
  $$(`${containerSelector} .option-card`).forEach((c) => {
    c.classList.toggle("active", c.dataset.value === value);
  });
}

function getOptionCardValue(containerSelector) {
  const active = document.querySelector(`${containerSelector} .option-card.active`);
  return active ? active.dataset.value : null;
}

// Every mode but by folder splits at pauses, and has a gap to set.
const sceneModeTimed = (mode) => mode === "time_gap" || mode === "folder_time";

function sceneGroupingLabel(sg, long = false) {
  if (sg.mode === "time_gap") {
    return long ? tr`By time gap: a new scene after ${sg.gap_minutes} minutes without a photo.`
      : tr`by ${sg.gap_minutes}-min gaps`;
  }
  if (sg.mode === "folder_time") {
    return long ? tr`By folder, then time: each subfolder split after ${sg.gap_minutes} minutes without a photo.`
      : tr`by folder + ${sg.gap_minutes}-min gaps`;
  }
  return long ? tr("By folder: each subfolder is a scene.") : tr("by folder");
}

function syncSceneGroupingControls() {
  const sg = state.sceneGrouping || { mode: "folder", gap_minutes: 30 };
  $("#scene-grouping-now").textContent = sceneGroupingLabel(sg);
  setOptionCardValue("#scene-mode-cards", sg.mode);
  $("#scene-gap").value = sg.gap_minutes;
  $("#scene-gap-row").classList.toggle("hidden", !sceneModeTimed(sg.mode));
}

async function applySceneGrouping() {
  const mode = getOptionCardValue("#scene-mode-cards") || "folder";
  const gap = parseInt($("#scene-gap").value, 10) || 30;
  $("#score-title").textContent = tr("Regrouping scenes…");
  $("#score-progress").classList.remove("hidden");
  $("#score-bar-fill").style.width = "60%";
  $("#score-progress-text").textContent = sceneGroupingLabel({ mode, gap_minutes: gap });
  $("#score-current").textContent = "";
  const res = await fetch("/api/scene-grouping", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ mode, gap_minutes: gap }),
  });
  $("#score-progress").classList.add("hidden");
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    tell(tr("The scenes were not regrouped"), errText(err, res));
    return;
  }
  await bootMain();
}

// ---------- launch intro ----------
// Plays when the app opens the browser at /?launch (launch.py), over whatever
// the boot below puts up, then fades to show it. Any click or key skips it.
const INTRO_HOLD_MS = 1500;   // start to fade, a little inside the chime
const INTRO_FADE_MS = 420;    // #intro.leaving in style.css

function launchSoundOn() {
  try { return localStorage.getItem("pcls.launchSound") !== "0"; } catch { return true; }
}

function playIntro() {
  // A reload is not a launch.
  history.replaceState(null, "", location.pathname);
  const intro = $("#intro");
  // Not awaited: the round trip is a few milliseconds, and a failed request
  // should cost the sound, not leave the page covered.
  if (launchSoundOn()) {
    fetch("/api/launch-sound", { method: "POST" }).then((res) => {
      if (!res.ok) throw new Error(`launch sound failed: ${res.status}`);
    });
  }
  intro.classList.add("play");
  let done = false;
  function onKey(e) { e.preventDefault(); e.stopPropagation(); leave(); }
  function leave() {
    if (done) return;
    done = true;
    window.removeEventListener("keydown", onKey, true);
    intro.classList.add("leaving");
    setTimeout(() => document.documentElement.classList.remove("launching"), INTRO_FADE_MS);
  }
  setTimeout(leave, INTRO_HOLD_MS);
  intro.addEventListener("pointerdown", leave, { once: true });
  window.addEventListener("keydown", onKey, true);
}

// ---------- boot ----------
(async () => {
  // First, so a reload is away from the app for as short a time as it can be.
  if (tabLink.claim) history.replaceState(null, "", location.pathname);
  connectTab();
  if (document.documentElement.classList.contains("launching")) playIntro();
  bindUi();
  bindKeys();
  bindHelp();
  hydrateIcons();
  initTooltips();
  loupeInit();
  bindModalZoom();
  $$(".quit-btn").forEach((b) => b.addEventListener("click", quitApp));
  $("#moved-here").addEventListener("click", () => location.replace(`${location.pathname}?${TAB_SHOW_QUERY}`));
  refreshUpdate().then(() => showUpdateResult(update.state));
  $("#undo-toast-btn .kbd").textContent = `${MOD_KEY}Z`;
  let s;
  try { s = await fetchState(); } catch { showLanding(); return; }
  if (s.opening && s.opening.running) {
    hideLanding();
    $("#score-title").textContent = tr("Opening project…");
    $("#score-progress").classList.remove("hidden");
    pollOpenStatus();
    return;
  }
  if (!s.ready) {
    showLanding();
    // Switching projects from the top bar closes this one, reloads, and
    // lands here with the next one to open.
    const next = sessionStorage.getItem("pcls.openNext");
    if (next) { sessionStorage.removeItem("pcls.openNext"); openProjectByDir(next); }
    return;
  }
  await bootMain();
  // If a long task is already running on the server, attach to it.
  const sr = await fetch("/api/score/status").catch(() => null);
  if (sr && sr.ok) {
    const sc = await sr.json();
    if (sc.running) {
      $("#score-title").textContent = tr("Scoring photos…");
      $("#score-progress").classList.remove("hidden");
      pollScoreStatus();
      return;
    }
  }
  const cr = await fetch("/api/cluster/status").catch(() => null);
  if (cr && cr.ok) {
    const c = await cr.json();
    if (c.running) {
      $("#score-title").textContent = tr("Clustering faces…");
      $("#score-progress").classList.remove("hidden");
      pollClusterStatus();
    }
  }
})();
