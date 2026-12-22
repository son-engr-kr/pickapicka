"""AI denoise: a RAW's noise taken out by a network, before anything else is done
to the photo.

What it is for
--------------
The Denoise slider in the grade (`editing._apply_denoise`) compares patches of
the finished 8-bit picture. By then the demosaic has turned each pixel's own
noise into blotches several pixels wide, coloured ones in the shadows, and those
look like detail to it. On ISO 8000 to 12800 frames it left purple and green
patches at full strength while it was already smearing hair. This works on the
sensor's own numbers instead, where the noise is still one independent error a
pixel, and it demosaics and denoises in the one step.

The model
---------
UtNet2 from RawNIND (Brummer and De Vleeschouwer, "Learning Joint Denoising,
Demosaicing, and Compression from the Raw Natural Image Noise Dataset", 2025,
arXiv 2501.08924), trained on pairs of noisy and clean RAWs from many cameras.
The weights are dual licensed GPL-3.0 and CC BY 4.0 by their authors and used
here under the latter; the ONNX files are darktable's export of them. Two of
them, for the two things a file can hold:

  bayer    in: the mosaic as four planes [R, G1, G2, B] at half size, black taken
           off, the sensor's white at 1, clipped to 0..1, no white balance.
           out: camera RGB at full size.
  linear   in and out: linear Rec. 2020 at full size, already demosaiced and
           white balanced. For Fujifilm's X-Trans sensors, which the first cannot
           read, and for files with no mosaic in them.

Both come out at a scale of the network's own that has to be taken off. The
reference code matches each photo's mean to its input's, but the input is cut
off at zero, which lifts a dark noisy frame's mean and brightened those photos
by up to a tenth. The scale turns out to be one constant per model, so it is
simply that: measured on blocks bright enough for the cut not to matter, 0.996
to 1.009 millionths over ten clean frames from seven makers, and 0.98 to 1.00 on
ISO 2000 to 12800 ones.

Tiles
-----
The graphs take exactly 512 x 512. Tiles step by 384, and only the middle of
each is used: where two meet, the two disagree by 0.02 to 0.15 of an 8-bit level
at the 99th percentile, so nothing is blended.

Where it runs
-------------
On the GPU through Core ML on Apple silicon, else on the CPU. Core ML has to be
given the MLProgram format: the network's values pass what a 16-bit float can
hold, the older format computes in those on a GPU and returns NaN, and so
darktable keeps this model off Apple's GPU. An MLProgram keeps the graph's 32
bits, and its output there matched the CPU's to 7 parts in ten million. Every
tile is checked all the same (`_check`), so a machine where that does not hold
stops with an error rather than writing a wrong picture. A 33 MP frame takes
about 2 s on an M5 Pro's GPU and 16 s on its CPU.
"""
from __future__ import annotations

import hashlib
import os
import platform
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import fsutil
from . import imfile
from . import onnxopts
from . import paths
from . import raw as raw_mod
from . import srgb as srgb_mod

FOLDER = paths.MODEL_DIR / "rawnind"
BAYER = "model_bayer.onnx"
LINEAR = "model_linear.onnx"

TILE = 512                         # what the graphs take
STEP = 384                         # how far apart tiles start: the part of each that is kept
EDGE = (TILE - STEP) // 2          # and what is left out on every side of it

_SCALE = {BAYER: 1.0e-6, LINEAR: -3.19e-10}
_CHECK_FROM = 0.02                 # a tile darker than this on average cannot be checked: the cut at zero shifts it
_CHECK_WITHIN = 1.25               # how far a tile's own scale may be from the constant

_SRGB_FROM_REC2020 = np.linalg.inv(np.array([[0.627452, 0.329249, 0.043299],    # libraw's rec2020_rgb
                                             [0.069109, 0.919531, 0.011360],
                                             [0.016398, 0.088030, 0.895572]]))

# Told how many tiles are done and how many there are. May raise, to stop.
Progress = Callable[[int, int], None]

_sessions: dict[str, Any] = {}
_LOCK = threading.Lock()
# One photo at a time: each run keeps the whole GPU, or every core, busy.
_RUN = threading.Lock()


def on_gpu() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def _session(name: str) -> Any:
    with _LOCK:
        if name not in _sessions:
            _sessions[name] = onnxopts.session(str(FOLDER / name), log_severity=3, gpu=on_gpu())
        return _sessions[name]


def release() -> None:
    """Drop the loaded models, e.g. before their files are deleted."""
    with _LOCK:
        _sessions.clear()


def _check(name: str, given: np.ndarray, got: np.ndarray) -> None:
    mean = float(got.mean())
    assert np.isfinite(mean), "AI denoise returned something that is not a picture (NaN or infinity)"
    given_mean = float(given.mean())
    if given_mean > _CHECK_FROM:
        off = given_mean / (mean * _SCALE[name])
        assert 1.0 / _CHECK_WITHIN < off < _CHECK_WITHIN, \
            f"AI denoise's output does not match the photo: {off:.2f} times too dark"


def _tiles(name: str, frame: np.ndarray, progress: Progress,
           use: Callable[[np.ndarray, int, int, int, int], None]) -> None:
    """Run a model over (channels, h, w), calling `use(out, y, x, h, w)` with the
    kept middle of each tile and the part of `frame` it covers. The calls are
    made on other threads while the next tile runs, each for its own part."""
    session = _session(name)
    given = session.get_inputs()[0].name
    channels, h, w = frame.shape
    rows, cols = -(-h // STEP), -(-w // STEP)
    # Mirrored about the outermost pixel, which on a mosaic's planes leaves every
    # colour where the network expects it.
    padded = np.pad(frame, ((0, 0), (EDGE, rows * STEP + EDGE - h), (EDGE, cols * STEP + EDGE - w)),
                    mode="reflect")
    done = 0
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="denoise") as pool:
        waiting = []
        for y in range(0, h, STEP):
            for x in range(0, w, STEP):
                tile = np.ascontiguousarray(padded[None, :, y:y + TILE, x:x + TILE])
                out = session.run(None, {given: tile})[0][0]
                _check(name, tile, out)
                up = out.shape[-1] // TILE
                th, tw = min(STEP, h - y), min(STEP, w - x)
                middle = out[:, EDGE * up:(EDGE + th) * up, EDGE * up:(EDGE + tw) * up]
                waiting.append(pool.submit(use, middle * np.float32(_SCALE[name]), y, x, th, tw))
                done += 1
                progress(done, rows * cols)
        for part in waiting:
            part.result()


def _planes(mosaic: np.ndarray, pattern: np.ndarray, colour: raw_mod.CameraColour
            ) -> tuple[np.ndarray, tuple[int, int]]:
    """A Bayer mosaic as [R, G1, G2, B] planes at half size, black at 0 and where
    the sensor saturates at 1, and how far the red pixel had to be moved to put
    it first."""
    h, w = mosaic.shape
    dy, dx = (int(v) for v in np.argwhere(pattern == 0)[0])
    padded = np.pad(mosaic, ((dy, (h + dy) % 2), (dx, (w + dx) % 2)), mode="reflect")
    out = np.empty((4, padded.shape[0] // 2, padded.shape[1] // 2), np.float32)
    for k, (y, x) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        black = float(colour.black[pattern[(y + dy) % 2, (x + dx) % 2]])
        out[k] = np.maximum((padded[y::2, x::2].astype(np.float32) - black) / colour.full, 0.0)
    return out, (dy, dx)


def _bayer(r: Any, path: Path, progress: Progress) -> np.ndarray:
    colour = raw_mod.rebuild_highlights(r, raw_mod.camera_colour(r, path))
    h, w = r.raw_image_visible.shape
    planes, (dy, dx) = _planes(r.raw_image_visible, raw_mod.mosaic_pattern(r), colour)
    # A rebuilt highlight is over 1, which the network has never seen, so a frame
    # with any is brought down until all of it fits, and its output back up. The
    # network does not mind: over five frames, ISO 800 to 12800, given 2.2 times
    # darker, what came out moved by 0.1 to 0.2 of an 8-bit level on average.
    reach = max(float(planes.max()), 1.0)
    if reach > 1.0:
        planes /= np.float32(reach)
    back = np.diag(colour.gains * (reach * colour.full / colour.white))
    matrix, table = colour.matrix @ back, raw_mod.code_table(path)
    out = np.empty((planes.shape[1] * 2, planes.shape[2] * 2, 3), np.uint16)

    def use(got: np.ndarray, y: int, x: int, th: int, tw: int) -> None:
        out[y * 2:(y + th) * 2, x * 2:(x + tw) * 2] = raw_mod.encode(
            np.ascontiguousarray(np.moveaxis(got, 0, -1)), matrix, table)

    _tiles(BAYER, planes, progress, use)
    return np.ascontiguousarray(np.rot90(out[dy:dy + h, dx:dx + w], _QUARTERS[r.sizes.flip]))


# libraw's orientation codes as counter-clockwise quarter turns.
_QUARTERS = {0: 0, 3: 2, 5: 1, 6: 3}


def _demosaiced(r: Any, path: Path, progress: Progress) -> np.ndarray:
    """The other model, on libraw's own demosaic. It is shown nothing above
    white, so what a file holds there is taken from `decode_extended`: light
    that bright has the least noise in it."""
    import rawpy
    rgb = r.postprocess(output_color=rawpy.ColorSpace.Rec2020, output_bps=16, gamma=(1, 1),
                        **raw_mod._postprocess_options(r, False))
    table = raw_mod.code_table(path)
    out = np.empty(rgb.shape, np.uint16)

    def use(got: np.ndarray, y: int, x: int, th: int, tw: int) -> None:
        out[y:y + th, x:x + tw] = raw_mod.encode(
            np.ascontiguousarray(np.moveaxis(got, 0, -1)), _SRGB_FROM_REC2020, table)

    _tiles(LINEAR, np.moveaxis(rgb, -1, 0).astype(np.float32) / 65535.0, progress, use)
    whole = raw_mod.decode_extended(path)
    hot = (whole > srgb_mod.WHITE).any(axis=-1)
    out[hot] = whole[hot]
    return out


def denoise(path: Path, progress: Progress = lambda done, total: None) -> np.ndarray:
    """A RAW decoded with its noise taken out: the frame `raw.decode_extended`
    gives, the same size, way up, brightness and colours."""
    import rawpy
    with rawpy.imread(str(path)) as r:
        # Of the sensors with a plain Bayer mosaic, a few have pixels that are
        # not square; libraw evens those out as it demosaics.
        bayer = (raw_mod.has_mosaic(r) and r.raw_pattern.shape == (2, 2)
                 and abs(r.sizes.pixel_aspect - 1.0) < 0.005 and r.sizes.flip in _QUARTERS)
        out = (_bayer if bayer else _demosaiced)(r, path, progress)
        assert out.shape[1::-1] == raw_mod.sized_output(r.sizes), \
            f"AI denoise made {out.shape[1::-1]} of a photo that is {raw_mod.sized_output(r.sizes)}"
    return out


# ----- kept on disk ---------------------------------------------------------
#
# The denoised frame is the same for every edit of a photo, and it is asked for
# each time the photo is opened, so it is kept: a 16-bit PNG of its codes, 25 to
# 60 MB for 33 MP, read in half a second. One folder for the whole app, with a
# ceiling, rather than one in each project: a shoot denoised a year ago should
# not still be holding gigabytes. What is over the ceiling goes least recently
# used first, and is made again when it is next asked for.

FRAMES = paths.CACHE_DIR / "denoised"
FRAMES_MAX_BYTES = 4 * 10 ** 9
# Raised when the frame changes, so an older build's are not read as this one's.
_EPOCH = 1

# Frames on their way to disk, so that one is not made twice in that second.
_unsaved: dict[Path, np.ndarray] = {}
_saver = ThreadPoolExecutor(max_workers=1, thread_name_prefix="denoised")


def frame_path(path: Path) -> Path:
    """Where a RAW's denoised frame is kept: by the file's place, size and time,
    so one that was replaced is made again."""
    st = path.stat()
    ident = f"{_EPOCH}|{path.resolve()}|{st.st_size}|{st.st_mtime_ns}"
    return FRAMES / f"{hashlib.sha1(ident.encode('utf-8')).hexdigest()[:24]}.png"


def _kept(dst: Path) -> np.ndarray | None:
    frame = _unsaved.get(dst)
    if frame is None and dst.is_file():
        frame = imfile.imread(dst, cv2.IMREAD_UNCHANGED)
        assert frame is not None and frame.dtype == np.uint16, f"not a denoised frame: {dst}"
        os.utime(dst)           # used now, so it is the last to go
    return frame


def is_kept(path: Path) -> bool:
    dst = frame_path(path)
    return dst in _unsaved or dst.is_file()


def frame_for(path: Path, progress: Progress = lambda done, total: None, keep: bool = True) -> np.ndarray:
    """`denoise`, from the frame kept on disk if there is one. `keep=False`
    leaves a frame it had to make off the disk: an export goes through hundreds
    once, and would push out the ones being worked on."""
    dst = frame_path(path)
    frame = _kept(dst)
    if frame is not None:
        return frame
    with _RUN:
        frame = _kept(dst)      # another request may have made it while this one waited
        if frame is not None:
            return frame
        frame = denoise(path, progress)
        frame.flags.writeable = False
        if keep:
            _unsaved[dst] = frame
            _saver.submit(_save, dst, frame).add_done_callback(lambda f: f.result())
        return frame


def _save(dst: Path, frame: np.ndarray) -> None:
    # As RGB, which OpenCV takes for BGR: only `_kept` reads it back.
    tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp.png")
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        imfile.imwrite(tmp, frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        fsutil.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)
        del _unsaved[dst]
    trim(FRAMES_MAX_BYTES)


def trim(limit: int) -> None:
    """Delete the least recently used frames until what is left is within
    `limit` bytes; 0 clears them all."""
    kept = sorted(FRAMES.glob("*.png"), key=lambda p: p.stat().st_mtime, reverse=True)
    total = 0
    for p in kept:
        total += p.stat().st_size
        if total > limit:
            p.unlink(missing_ok=True)


def kept_bytes() -> int:
    return sum(p.stat().st_size for p in FRAMES.glob("*.png"))
