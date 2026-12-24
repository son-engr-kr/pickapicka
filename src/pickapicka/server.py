"""FastAPI app: landing page, web viewer, full-size images, on-demand thumbs,
face crops, and persistence of decisions/clusters/scene-grouping."""
from __future__ import annotations

import base64
import dataclasses
import hashlib
import io
import json
import math
import os
import platform
import shutil
import subprocess
import threading
import time
import traceback
import weakref
from collections import OrderedDict
from collections.abc import AsyncIterator, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime
from email.utils import formatdate
from pathlib import Path
from typing import Any, BinaryIO, Callable, Literal

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from . import (
    aifill as aifill_mod, bodyshape, cameras, clickmask, clothes, db, denoise as denoise_mod, depthmask, edges,
    editing, genfill as genfill_mod, facemesh, healing as healing_mod,
    modelstore, exifinfo, exporting, film as film_mod, folderinfo, fsutil, guides as guides_mod, hdr, imfile,
    launch, link, looks as looks_mod, lut as lut_mod, matching, metadata as metadata_mod, openeyes,
    originals as originals_mod,
    portrait as portrait_mod, pose,
    presets as presets_mod, projects as projects_mod,
    redeye as redeye_mod, reshape as reshape_mod, transform as transform_mod, raw, relink, scenes, segment as segment_mod,
    skill as skill_mod, srgb as srgb_mod, strayhair, tabs as tabs_mod, tones as tones_mod,
    updater as updater_mod, userstate, watermark as watermark_mod,
)
from .scoring import objects as objects_mod
from . import cluster, language, lens as lens_mod, lensdata as lensdata_mod
from .scorer import (
    SUPPORTED_EXTS,
    _is_supported,
    apply_scene_suggestions,
    drop_folders,
    drop_photos,
    embeddings_path,
    excluded_scan_dirs,
    fill_full_sizes,
    find_changes,
    fold_in,
    follow_moves,
    ignored_scan_dirs,
    is_folder_name,
    photo_folder,
    pixel_size,
    shot_files,
    source_folders,
    top_folder,
    walk_files,
)

THUMB_LONG_EDGE = 1280
THUMB_QUALITY = 90
# Bump when the *way* a thumb is baked changes rather than its size. The edit
# hash in the filename cannot notice that the same edit now renders differently,
# so without this a cached thumb would outlive the change.
THUMB_VERSION = "v2"
FACE_LONG_EDGE = 360
# The info panel's faces at their larger sizes: one or two to a row of a wide
# panel is 300 to 400 CSS px, which a 360 px crop would only be stretched to.
FACE_DETAIL_EDGE = 720
FACE_QUALITY = 90
FACE_PADDING = 0.85  # crop half-side = max(w, h) * FACE_PADDING (about 70% padding around face)
WEB_DIR = Path(__file__).parent / "web"

EDIT_PREVIEW_EDGE = 2048   # long edge the live editor previews at (cached, re-graded on drag)
EDIT_VIEW_EDGE = 2560      # long edge the full-size viewer renders edited/RAW photos at
EDIT_BASE_CACHE_MAX = 4    # photos whose preview arrays are kept (RAW A/B benefits from >1)
EDIT_VARIANTS_PER_PHOTO = 10  # the decodes, the denoised copy, those corrected, and a draft, fit and sharp size
PORTRAIT_CACHE_MAX = 64    # photos whose faces are kept analysed
FINDS_CACHE_BYTES = 160 << 20   # what was found beside those faces, and of a photo for its object and depth masks
MASKS_CACHE_BYTES = 48 << 20    # and those masks, 3 MB each: one for every step of a depth slider
FILL_CACHE_MAX = 64        # AI fill patches kept decoded
MEASURE_CACHE_MAX = 48     # small copies Keep brightness measures, kept decoded
MATCH_WORKERS = 4          # photos read at once when a series is matched, about 50 ms each
PREFETCH_MAX = 2           # neighbours decoded ahead: under EDIT_BASE_CACHE_MAX with the current one
FULL_BASE_CACHE_MAX = 2    # full-res decode LRU: big arrays, so keep very few
FULL_BASE_ARRAYS_MAX = 3   # ...in all: a photo's decode, the corrected one, and that denoised
# Viewer decodes kept, at screen size. A RAW takes a second to demosaic and
# under 10 ms to grade, so a quick edit in the viewer, or going back a photo,
# would otherwise wait on the decode every time. Four is the photo shown, the
# one before and after it (the viewer loads the next ahead), and one more.
VIEW_CACHE_MAX = 4
EDIT_ZOOM_MAX_OUT = 3200   # cap on the pixels a 1:1 request may return
# Per-photo edit slots: a scratchpad for "try this, keep that". Six fits one
# row of chips in the editor and is more variants than anyone compares at once,
# and the cap is what keeps picks.json sane — every slot is a whole edit dict,
# masks and all.
EDIT_SLOTS = 6

Decision = Literal["pick", "review", "reject"]


# ----- payload models -----------------------------------------------------

class DecidePayload(BaseModel):
    rel_path: str
    decision: Decision | None


class BulkDecidePayload(BaseModel):
    rel_paths: list[str]
    decision: Decision | None


class DecisionEntry(BaseModel):
    rel_path: str
    decision: Decision | None
    decided_at: str | None


class RestoreDecisionsPayload(BaseModel):
    """Each photo's decision and its time stamp as they were before a bulk
    change: what undoing one puts back."""
    decisions: list[DecisionEntry]


class MarkPayload(BaseModel):
    """Stars and a colour label for one or more photos. A field left out is
    left alone; rating 0 and label "" clear."""
    rel_paths: list[str]
    rating: int | None = Field(default=None, ge=0, le=5)
    label: Literal["", "red", "yellow", "green", "blue", "purple"] | None = None


class ScorePayload(BaseModel):
    with_faces: bool = False
    # Explicit HDR bracket grouping (HDR-tab edit); None re-detects from EXIF.
    bracket_groups: list[list[str]] | None = None
    # Real-estate "look" for merged results; None keeps the project's setting.
    hdr_look: dict[str, float] | None = None
    # COCO classes to detect as the subject; None keeps the project's setting,
    # [] turns subject detection off.
    subject_classes: list[str] | None = None
    # Whether to look for faces at all; None keeps the project's setting. A car
    # shoot does not want the bystanders clustered into People.
    detect_faces: bool | None = None


class HdrPreviewPayload(BaseModel):
    members: list[str]
    look: dict[str, float] = {}


class MaskPreviewPayload(BaseModel):
    rel_path: str
    mask: dict[str, Any]
    edit: dict[str, Any] | None = None   # only its optics are read


class MaskReadyPayload(BaseModel):
    rel_path: str
    kind: Literal["object", "depth"]
    edit: dict[str, Any] | None = None   # only its optics are read


class PrefetchPayload(BaseModel):
    rel_paths: list[str]


class GuidePayload(BaseModel):
    guide: str
    rel_path: str
    edit: dict[str, Any] = {}


class EditPreviewPayload(BaseModel):
    rel_path: str
    edit: dict[str, Any] = {}
    # 1:1 view: [x0, y0, w, h] normalized window of the photo, and how wide the
    # answer should come back. None means "the whole frame, preview sized".
    roi: list[float] | None = None
    out_w: int | None = None
    # Draft renders during a drag: grade a smaller copy so the frame keeps up,
    # then the client asks again at full size once the pointer settles.
    max_edge: int | None = None
    # A settled render no bigger than the editor shows it: the canvas's long
    # edge in device pixels. Unlike a draft it is analysed at its own optics.
    fit_edge: int | None = None
    # The crop tool shows the straightened frame *uncropped*, so the box can be
    # dragged over everything still available. The tilt is honoured either way.
    skip_crop: bool = False
    # The settled fit render redone once input goes idle: scaled from the
    # full-resolution decode to `fit_edge` (which may then exceed
    # EDIT_PREVIEW_EDGE), so a large or high-DPI canvas ends up sharp.
    sharp: bool = False


class EditSavePayload(BaseModel):
    rel_path: str
    edit: dict[str, Any] = {}


class EditBulkPayload(BaseModel):
    rel_paths: list[str]
    edit: dict[str, Any] = {}
    # "add" lays the edit over whatever each photo already has (masks append);
    # "replace" overwrites, which is what this endpoint has always done.
    mode: Literal["replace", "add"] = "replace"
    # Instead of the whole edit in either mode, these parts of it (presets.BRINGABLE,
    # and none of them is a choice too): `presets.bring`, which reads `rest` and not
    # `mode`.
    parts: list[str] | None = None
    rest: Literal["keep", "clear"] = "keep"
    # The finished photo `edit` was made on. Every other photo's exposure and white
    # balance are then set from its own light, so it comes out lit like that one
    # (`matching`), whatever else of the edit it is given.
    match_to: str | None = None
    # A preset instead of an edit: laid on each photo's own by presets.apply,
    # which has no modes; everything above is then not read.
    preset_id: str | None = None
    amount: float = Field(default=100, ge=0, le=200)
    # Into this edit slot (0-based) instead: the result is saved as a version
    # beside each photo's own edit, which stays as it is. With an empty `edit`
    # in "replace" mode, the slot is cleared.
    slot: int | None = None
    slot_name: str = ""


class EditBringPayload(BaseModel):
    """The look of the finished photo `source` on another, whose edit in the editor is
    `edit`: worked out and handed back, not saved."""
    rel_path: str
    edit: dict[str, Any] = {}
    source: str
    parts: list[str] | None = None      # as in EditBulkPayload; None for all that belong to a look
    rest: Literal["keep", "clear"] = "keep"
    match: bool = True


class EditEntry(BaseModel):
    """A photo's edit as stored, with its time stamp and its slots: what a
    bulk change hands back, and what undoing it puts back."""
    rel_path: str
    edit: dict[str, Any] | None
    edited_at: str | None
    edit_slots: list[Any] | None


class RestoreEditsPayload(BaseModel):
    photos: list[EditEntry]


class QuickEditPayload(BaseModel):
    """Quick edit, from the culling screen: sliders moved by an amount on each
    photo (`by`), set to a value (`to`), and the photo's own auto tone
    (`auto`), and its horizon levelled from its own lines (`level`), on every
    photo named. `curve` sets the master tone curve, as the panel's curve is
    dragged. Each photo keeps the rest of its edit."""
    rel_paths: list[str]
    by: dict[str, float] = {}
    to: dict[str, float] = {}
    curve: list[list[float]] | None = None
    auto: bool = False
    level: bool = False


class AutoTonePayload(BaseModel):
    rel_path: str
    edit: dict[str, Any] | None = None   # only its optics are read


# Where the white-balance picker was clicked, as a fraction of the original
# frame — the space the editor's overlay already reports for masks.
class NeutralPickPayload(BaseModel):
    rel_path: str
    x: float
    y: float
    edit: dict[str, Any] | None = None   # only its optics are read


# A heal or a spot just placed, and the edit it goes into (its optics and the
# repairs before it are read), for where it should copy from.
class HealSourcePayload(BaseModel):
    rel_path: str
    op: dict[str, Any]
    edit: dict[str, Any] | None = None


# One of a photo's edit slots. `edit: None` clears the slot; anything else
# replaces what is in it.
class EditSlotPayload(BaseModel):
    rel_path: str
    slot: int
    edit: dict[str, Any] | None = None
    name: str | None = None


# Where the grid was left. `scene` is remembered too because a page number only
# means anything inside the scene it was counted in.
class ViewPayload(BaseModel):
    filter: Literal["all", "undecided", "pick", "review", "reject", "edited", "missing", "shut"]
    sort: Literal["time", "people"] = "time"
    page_size: Literal[1, 2, 4, 8]
    page: int
    scene: str | None = None
    photo: str | None = None     # the focused photo, which a page number drifts off
    viewer: bool = False         # whether it was open full-screen


class PresetSavePayload(BaseModel):
    name: str
    edit: dict[str, Any] = {}
    parts: list[str]                     # which parts of `edit` it carries


class PresetApplyPayload(BaseModel):
    rel_path: str
    edit: dict[str, Any] | None = None   # the edit to lay it on
    preset_id: str
    amount: float = Field(default=100, ge=0, le=200)


class PresetInspectPayload(BaseModel):
    edit: dict[str, Any] | None = None


# Every field optional: what is not sent falls back to the project's saved
# settings, and what has never been set falls back to cluster.DEFAULT_SETTINGS.
class ClusterPayload(BaseModel):
    face_eps: float | None = None
    face_min_samples: int | None = None
    group_subjects: bool | None = None
    subject_eps: float | None = None
    subject_min_samples: int | None = None
    subject_min_area: float | None = None
    subject_min_score: float | None = None


class PersonUpdate(BaseModel):
    id: str
    label: str
    priority: int
    excluded: bool = False


class PeoplePayload(BaseModel):
    people: list[PersonUpdate]


class SubjectGroupUpdate(BaseModel):
    id: str
    label: str
    excluded: bool = False


class SubjectGroupsPayload(BaseModel):
    groups: list[SubjectGroupUpdate]


class ExportSettings(BaseModel):
    """What an export writes. The defaults are what an export always was
    (full-size JPEG at 95), now with its metadata kept."""
    format: exporting.Format = "jpeg"
    quality: int = 95
    # The most a JPEG may weigh, in megabytes (exporting.MB), or None for no
    # limit: the quality comes down where a photo would be over it
    # (exporting.write_within). A TIFF is uncompressed, so its size is its
    # pixels' and this does not apply.
    max_mb: float | None = Field(default=12.0, gt=0)
    long_edge: int | None = None          # None: full size
    metadata: metadata_mod.MetadataMode = "all"
    name_template: str = "{name}"
    # Each photo's saved edit slots too, a file each beside the photo's own
    # (`_export_versions`).
    versions: bool = False
    # Where the dialog offers to put the next one: a dated folder in Downloads,
    # or in the photo folder's Exports/ (`projects.EXPORTS_DIR`).
    destination: Literal["downloads", "photos"] = "downloads"


ExportWhich = Literal["picks", "kept", "all"]


class ExportPayload(BaseModel):
    target_dir: str | None = None
    mode: Literal["folder", "flat", "by_person"] = "folder"
    settings: ExportSettings = ExportSettings()
    # What goes out: every scene's photos or these scenes' only, and of them
    # the picks, everything not rejected, or all.
    scenes: list[str] | None = None
    which: ExportWhich = "picks"
    # Kept as what the export dialog offers next time. The command line sends
    # False: an assistant's small proofs are not the person's next export.
    remember: bool = True


class NamePreviewPayload(BaseModel):
    template: str


class LutImportPayload(BaseModel):
    name: str = ""     # the file name; the .cube's TITLE wins when it has one
    text: str


class LutMatchPayload(BaseModel):
    rel_path: str      # the photo whose colours move
    reference: str     # the photo they move towards
    edit: dict[str, Any] | None = None   # of the first; only its optics are read


class LutKeyPayload(BaseModel):
    key: str


class RedeyeFindPayload(BaseModel):
    rel_path: str
    edit: dict[str, Any] | None = None   # only its optics are read


class RedeyeRegionPayload(BaseModel):
    rel_path: str
    cx: float          # fractions of the (corrected) frame
    cy: float
    r: float           # a fraction of the frame width
    kind: Literal["red", "pet"] = "red"
    edit: dict[str, Any] | None = None


class FacesPayload(BaseModel):
    rel_path: str
    edit: dict[str, Any] | None = None   # only its optics are read


class FillPayload(BaseModel):
    rel_path: str
    ops: list[dict[str, Any]]            # heals and spots, as the editor drew them
    edit: dict[str, Any] | None = None   # only its optics are read
    model: Literal["aifill", "genfill"] = "aifill"
    # A variation: generative fill's noise from this seed instead of the
    # stroke's own. AI fill has no noise and ignores it.
    seed: int | None = None
    # A name the editor picks, to ask /api/edit/fill/progress how far along
    # this request is while it waits for the answer.
    job: str | None = Field(default=None, max_length=64)


class EyesPayload(FacesPayload):
    face: int = Field(ge=0)              # which of the faces /api/edit/faces gave


class OpenEyesPayload(EyesPayload):
    source: str                          # the photo to take the eyes from, and
    source_face: int = Field(ge=0)       # which of its faces in the project


class DenoisePayload(BaseModel):
    rel_path: str


class ModelDownloadPayload(BaseModel):
    accept_terms: bool = False


class ModelOnPayload(BaseModel):
    on: bool


class ModelMemoryPayload(BaseModel):
    mode: Literal["auto", "keep", "release"]


class UprightPayload(BaseModel):
    rel_path: str
    mode: Literal["level", "vertical", "full", "auto"]
    edit: dict[str, Any] | None = None   # its lens correction is applied first


class VignettePayload(BaseModel):
    rel_path: str
    edit: dict[str, Any] | None = None   # whether the RAW's lens data is used is read


class QuitPayload(BaseModel):
    force: bool = False   # quit even with a task still running


class AssistantPayload(BaseModel):
    on: bool


class LanguagePayload(BaseModel):
    choice: str
    keep: list[str] = []


class UpdateAutoPayload(BaseModel):
    auto: bool


class OpenPayload(BaseModel):
    photo_dir: str
    jpeg_subdir: str = ""
    db_path: str | None = None


class OpenProjectPayload(BaseModel):
    project_dir: str


class CreateProjectPayload(BaseModel):
    name: str
    workspace_dir: str
    photo_dir: str
    jpeg_subdir: str = ""
    raw_subdir: str = ""
    scene_grouping_mode: Literal["folder", "time_gap", "folder_time"] = "folder"
    scene_grouping_gap_minutes: int = 30
    subject_classes: list[str] = []
    # None: wherever Preferences says new projects go.
    location: Literal["workspace", "photos"] | None = None


class DeleteProjectPayload(BaseModel):
    project_dir: str


class LocationPayload(BaseModel):
    location: Literal["workspace", "photos"]


class MoveProjectsPayload(BaseModel):
    project_dirs: list[str]
    location: Literal["workspace", "photos"]
    workspace_dir: str | None = None   # None: the current workspace


class RelocateWorkspacePayload(BaseModel):
    old: str
    new: str


class RelinkItem(BaseModel):
    project_dir: str
    new_photo_dir: str


class RelinkManyPayload(BaseModel):
    items: list[RelinkItem]


class FindProjectsPayload(BaseModel):
    root: str


class MergeWorkspacesPayload(BaseModel):
    source: str
    target: str


class MergePayload(BaseModel):
    project_dirs: list[str]
    name: str = ""
    location: Literal["workspace", "photos"] | None = None
    workspace_dir: str | None = None


class DownloadPayload(BaseModel):
    rel_paths: list[str]


class RevealPayload(BaseModel):
    path: str


class BrowsePayload(BaseModel):
    initial: str | None = None
    # What the folder is for, which picks the dialog's title. A fixed set rather
    # than free text: the title is spliced into an AppleScript on macOS.
    purpose: Literal["photos", "workspace", "project", "relink", "export", "find"] = "photos"


class InspectPayload(BaseModel):
    path: str
    workspace: str | None = None


class ShotsPayload(BaseModel):
    path: str
    jpeg_subdir: str = ""
    raw_subdir: str = ""


class ForgetPayload(BaseModel):
    db_path: str | None = None
    project_dir: str | None = None


class DropPhotosPayload(BaseModel):
    rel_paths: list[str]


class OriginalsPayload(BaseModel):
    rel_paths: list[str]


class DeleteOriginalsPayload(BaseModel):
    rel_paths: list[str] = Field(min_length=1)
    # "trash": the originals go, and the photos leave the project. "small":
    # each is replaced by a small JPEG of itself, and the photos stay.
    mode: Literal["trash", "small"]
    long_edge: Literal[originals_mod.SMALL_EDGES] = 2048
    # Agreed to in the confirmation: files on a drive with no Trash
    # (originals.has_trash) are deleted for good. Without it they are left.
    permanent_ok: bool = False


class FoldersPayload(BaseModel):
    ignored: list[str]          # top-level folder names the project leaves out


class SceneGroupingPayload(BaseModel):
    mode: Literal["folder", "time_gap", "folder_time"]
    gap_minutes: int = 30


class SettingsCopyPayload(BaseModel):
    name: str


class WorkspacePayload(BaseModel):
    dir: str


class RelinkPayload(BaseModel):
    new_photo_dir: str
    db_path: str | None = None
    project_dir: str | None = None
    partial_ok: bool = False   # the person saw only some are there and went ahead


# ----- app context --------------------------------------------------------

class Kept:
    """Things worked out on a photo, by name. Each is made once however many ask for
    it at the same moment, and the least recently used go when together they hold
    more than `max_bytes` of arrays."""

    def __init__(self, max_bytes: int) -> None:
        self._max = max_bytes
        self._held: "OrderedDict[str, tuple[Any, int]]" = OrderedDict()
        self._making: dict[str, Future] = {}
        self._generation = 0      # bumped by clear(), so that what straddles it is not kept
        self._lock = threading.Lock()

    @staticmethod
    def _size(value: Any) -> int:
        """The bytes of a dict's own arrays; those of a dict inside it are counted there."""
        return sum(v.nbytes for v in value.values() if isinstance(v, np.ndarray)) if isinstance(value, dict) else 0

    def get(self, key: str, make: Callable[[], Any]) -> Any:
        with self._lock:
            if key in self._held:
                self._held.move_to_end(key)
                return self._held[key][0]
            waiting = self._making.get(key)
            if waiting is None:
                future: Future = Future()
                self._making[key] = future
                generation = self._generation
        if waiting is not None:
            return waiting.result()
        try:
            value = make()
        except BaseException as exc:
            with self._lock:
                del self._making[key]
            future.set_exception(exc)       # a waiter must not hang on what failed
            raise
        with self._lock:
            del self._making[key]
            if generation == self._generation:
                self._held[key] = (value, self._size(value))
                while len(self._held) > 1 and sum(n for _, n in self._held.values()) > self._max:
                    self._held.popitem(last=False)
        future.set_result(value)
        return value

    def clear(self) -> None:
        with self._lock:
            self._held.clear()
            self._generation += 1


class PhotoArrays:
    """Decoded arrays of recently edited photos, one entry per photo.

    An entry holds every variant of its photo the editor has asked for (the
    decode itself, the drag's draft, the lens-corrected frame), so they are kept
    and dropped together. Keyed one variant at a time, a lens drag's corrected
    copies pushed out the decode they came from, and going back one photo
    decoded it again: 1.4 s for a RAW. Photos go least recently used first.
    Within a photo the oldest derived variant goes once there are more than
    `per_photo`, so a lens drag does not grow one entry without bound, and
    `max_arrays` caps the whole cache for the full-resolution one, where each
    array is a hundred megabytes.

    A variant is built once. A second caller asking for one that is still being
    built waits for that result: the editor opens a photo with two requests at
    once (the preview, and the original for hold-to-compare), and each used to
    decode it.
    """

    # What every other variant is derived from, kept longest: the plain decode, a
    # RAW's with all its light, and its denoised copy.
    BASE, WHOLE, CLEAN = "base", "whole", "clean"

    def __init__(self, photos: int, per_photo: int, max_arrays: int | None = None) -> None:
        assert photos >= 1 and per_photo >= 1 and (max_arrays is None or max_arrays >= 1)
        self._photos = photos
        self._per_photo = per_photo
        self._max_arrays = max_arrays
        self._entries: "OrderedDict[str, OrderedDict[str, np.ndarray]]" = OrderedDict()
        self._building: dict[tuple[str, str], Future] = {}
        self._generation = 0      # bumped by clear(), so a build that straddles it is not kept
        self._lock = threading.Lock()

    def get(self, rel_path: str, variant: str, build: Callable[[], np.ndarray]) -> np.ndarray:
        key = (rel_path, variant)
        with self._lock:
            entry = self._entries.get(rel_path)
            if entry is not None and variant in entry:
                self._entries.move_to_end(rel_path)
                entry.move_to_end(variant)
                return entry[variant]
            waiting = self._building.get(key)
            if waiting is None:
                future: Future = Future()
                self._building[key] = future
                generation = self._generation
        if waiting is not None:
            return waiting.result()
        try:
            arr = build()
        except BaseException as exc:
            # Handed on to anyone waiting, then raised here as well: a waiter
            # must not hang on a decode that failed.
            with self._lock:
                del self._building[key]
            future.set_exception(exc)
            raise
        with self._lock:
            del self._building[key]
            if generation == self._generation:
                entry = self._entries.setdefault(rel_path, OrderedDict())
                entry[variant] = arr
                self._entries.move_to_end(rel_path)
                self._trim(entry)
        future.set_result(arr)
        return arr

    def _derived(self, entry: "OrderedDict[str, np.ndarray]") -> list[str]:
        return [v for v in entry if v not in (self.BASE, self.WHOLE, self.CLEAN)]

    def _trim(self, newest: "OrderedDict[str, np.ndarray]") -> None:
        while len(newest) > self._per_photo and self._derived(newest):
            del newest[self._derived(newest)[0]]
        while len(self._entries) > self._photos:
            self._entries.popitem(last=False)
        if self._max_arrays is None:
            return
        while sum(len(e) for e in self._entries.values()) > self._max_arrays:
            rel, oldest = next(iter(self._entries.items()))
            derived = self._derived(oldest)
            if derived:
                del oldest[derived[0]]
            else:
                del self._entries[rel]

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._generation += 1


def _known_edits(data: dict[str, Any]) -> None:
    """Refuse a project that a newer version of the app has edited: its edits
    have a process this one has no maths for. It opened as an empty grid, for
    its photos could not be listed, and nothing said why."""
    edits = [e for p in data.get("photos", [])
             for e in (p.get("edit"), *((s or {}).get("edit") for s in p.get("edit_slots") or []))]
    newest = max((editing.process_version(e) for e in edits if e), default=1)
    assert newest <= editing.PROCESS_VERSION, (
        "This project was edited in a newer version of Pickapicka, which this one cannot read. "
        "Its photos and edits are safe: update the app and open it again.")


class AppContext:
    """Holds all per-project mutable state. Swapped on /api/open."""

    def __init__(self) -> None:
        self.db_path: Path | None = None
        self.project_dir: Path | None = None  # set when running in project layout
        self.data: dict[str, Any] = {}
        self.photo_root: Path | None = None
        self.jpeg_root: Path | None = None
        self.thumbs_root: Path | None = None
        self.faces_root: Path | None = None
        self.peaks_root: Path | None = None  # focus-peaking overlays
        self.hdr_root: Path | None = None
        # AI fill patches (see `aifill`), named by the hash of their pixels.
        self.fills_root: Path | None = None
        self.raw_root: Path | None = None        # split-layout RAW tree (optional)
        self.raw_cache_root: Path | None = None  # cached RAW preview JPEGs
        self.photo_index: dict[str, dict[str, Any]] = {}
        # Single-entry cache of the last previewed bracket's fused array, so
        # dragging the look sliders re-grades instead of re-fusing.
        self.hdr_fuse_cache: tuple[tuple[str, ...], Any] | None = None
        # Decoded, downscaled *original* RGB arrays per photo, so dragging the
        # editor sliders re-grades instead of re-decoding (RAW decode is
        # expensive). Holds originals — survives edit saves.
        self.edit_base_cache = PhotoArrays(EDIT_BASE_CACHE_MAX, EDIT_VARIANTS_PER_PHOTO)
        # Full-resolution originals for the 1:1 zoom view (see get_full_base).
        self.full_base_cache = PhotoArrays(FULL_BASE_CACHE_MAX, FULL_BASE_ARRAYS_MAX,
                                           max_arrays=FULL_BASE_ARRAYS_MAX)
        # The viewer's screen-sized decodes (see decode_view).
        self.view_cache = PhotoArrays(VIEW_CACHE_MAX, 2)

        self.save_lock = threading.Lock()
        self.score_lock = threading.Lock()
        self.scoring_state: dict[str, Any] = self._fresh_scoring_state()
        self.cluster_state: dict[str, Any] = self._fresh_cluster_state()
        self.opening_state: dict[str, Any] = self._fresh_opening_state()
        self.export_state: dict[str, Any] = self._fresh_export_state()
        self.originals_state: dict[str, Any] = self._fresh_export_state()
        # Faces for the portrait panel, per photo and optics. One lock, because the
        # face model is one session and a grid full of thumbnails would
        # otherwise analyse the same photo several times at once.
        self.portrait_cache: "OrderedDict[str, list[dict[str, Any]]]" = OrderedDict()
        self.portrait_lock = threading.Lock()
        self.finds = Kept(FINDS_CACHE_BYTES)
        self.masks = Kept(MASKS_CACHE_BYTES)
        self.fill_cache: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self.fill_lock = threading.Lock()
        # Keep brightness's small copies, apart from the editor's decodes so
        # that applying a preset to a few hundred photos pushes none of those out.
        self.measure_cache: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self.measure_lock = threading.Lock()
        # Each photo's light as read for matching a series: a few numbers each.
        self.lights: dict[str, matching.Light] = {}
        # Per photo: the automatic chromatic-aberration estimate made on its
        # preview decode, and the optics of its last settled editor render,
        # whose analysis (faces, segmentation, range source) a drag reuses.
        self.ca_cache: "OrderedDict[str, tuple[float, float]]" = OrderedDict()
        # One worker decoding the photos the editor may step to next, so a
        # prefetch never takes more than a core from the photo being edited.
        self.prefetch_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="prefetch")
        self.settled_optics: dict[str, dict[str, Any]] = {}
        # RAWs whose lens was looked up this session, so that one libraw cannot
        # name is not opened again each time (see photo_meta).
        self.lens_asked: set[str] = set()
        self.analysis_lock = threading.Lock()
        # Tiles done and in all, per photo AI denoise is working on.
        self.denoising: dict[str, tuple[int, int]] = {}
        # Thumbnails made ahead of the grid asking: every one as a project
        # opens, and an edited photo's as it is saved. The command line's own
        # app has no grid, and would wait on its way out for the pool to finish.
        self.ahead = True
        # Changes made from outside the window, by the command line (see `link`)
        # or by `_read_eyes`: it reloads the photos when this moves. Not reset by
        # close(), so a project opened again does not count back to a number the
        # window has already seen.
        self.outside_rev = 0
        # Whether faces are looked at for shut eyes as projects open (`_read_eyes`).
        # serve() says so: it downloads a model the first time, and an app built
        # anywhere else (the tests, the command line's own) stays off the network.
        self.reads_eyes = False
        self.eyes_state: dict[str, Any] = self._fresh_eyes_state()
        self.downloads = modelstore.Downloads()

    @staticmethod
    def _fresh_scoring_state() -> dict[str, Any]:
        # `phase` is "scoring" or "grouping": one run does both, because scoring
        # discards the groups and stopping in between leaves the project with
        # faces nobody has been grouped into.
        return {"running": False, "phase": None, "idx": 0, "total": 0,
                "current": None, "started_at": None, "ended_at": None,
                "error": None, "cancel": False, "cancelled": False}

    @staticmethod
    def _fresh_cluster_state() -> dict[str, Any]:
        return {"running": False, "phase": None, "idx": 0, "total": 0,
                "started_at": None, "ended_at": None, "error": None}

    @staticmethod
    def _fresh_export_state() -> dict[str, Any]:
        # `result` is filled when a run finishes, cancelled or not, so the dialog
        # can say what was written either way.
        return {"running": False, "idx": 0, "total": 0, "current": None,
                "cancel": False, "error": None, "result": None,
                "started_at": None, "ended_at": None}

    @staticmethod
    def _fresh_eyes_state() -> dict[str, Any]:
        return {"running": False, "phase": None, "idx": 0, "total": 0}

    @staticmethod
    def _fresh_opening_state() -> dict[str, Any]:
        return {"running": False, "phase": None, "message": None,
                "idx": 0, "total": 0, "current": None,
                "started_at": None, "ended_at": None, "error": None,
                "ready": False, "needs_relink": None, "cancel": False, "cancelled": False,
                # The photo folder no longer matches the project: the client
                # asks what to do rather than the open re-scoring on its own.
                "files_changed": False}

    def is_loaded(self) -> bool:
        return self.db_path is not None

    def close(self) -> None:
        """Drop the current project so the landing page is shown again.
        Caches on disk are kept (cheap to invalidate via mtime checks)."""
        self.db_path = None
        self.project_dir = None
        self.data = {}
        self.photo_root = None
        self.jpeg_root = None
        self.thumbs_root = None
        self.faces_root = None
        self.peaks_root = None
        self.hdr_root = None
        self.fills_root = None
        self.raw_root = None
        self.raw_cache_root = None
        self.photo_index = {}
        self.hdr_fuse_cache = None
        self.fill_cache.clear()
        self.edit_base_cache.clear()
        self.full_base_cache.clear()
        self.view_cache.clear()
        self.portrait_cache.clear()
        self.finds.clear()
        self.masks.clear()
        self.ca_cache.clear()
        self.settled_optics.clear()
        self.measure_cache.clear()
        self.lights.clear()
        self.lens_asked.clear()
        self.opening_state = self._fresh_opening_state()

    def load_db(self, db_path: Path) -> None:
        """Legacy: adopt a `picks.json` that lives next to the photos."""
        db_path = db_path.resolve()
        data = db.load(db_path)
        _known_edits(data)
        photo_root = Path(data["photo_root"])
        jpeg_subdir = data.get("jpeg_subdir", "")
        jpeg_root = photo_root / jpeg_subdir if jpeg_subdir else photo_root

        self.db_path = db_path
        self.project_dir = None
        self.data = data
        self.photo_root = photo_root
        self.jpeg_root = jpeg_root
        self.thumbs_root = db_path.with_suffix(db_path.suffix + ".thumbs")
        self.faces_root = db_path.with_suffix(db_path.suffix + ".faces")
        self.peaks_root = db_path.with_suffix(db_path.suffix + ".peaks")
        self.hdr_root = db_path.with_suffix(db_path.suffix + ".hdr")
        self.fills_root = db_path.with_suffix(db_path.suffix + ".fills")
        raw_subdir = data.get("raw_subdir", "")
        self.raw_root = photo_root / raw_subdir if raw_subdir else jpeg_root
        self.raw_cache_root = db_path.with_suffix(db_path.suffix + ".rawcache")
        self.thumbs_root.mkdir(exist_ok=True)
        self.faces_root.mkdir(exist_ok=True)
        self.peaks_root.mkdir(exist_ok=True)
        self.hdr_root.mkdir(exist_ok=True)
        self.raw_cache_root.mkdir(exist_ok=True)
        self._rebuild_index()
        self.opening_state["ready"] = True
        _read_eyes(self)

    def load_project(self, project_dir: Path) -> None:
        """New: adopt a project directory containing picks.json + .cache/."""
        project_dir = project_dir.resolve()
        db_path = project_dir / "picks.json"
        assert db_path.is_file(), f"not a project directory (no picks.json): {project_dir}"
        data = db.load(db_path)
        _known_edits(data)
        photo_root = Path(data["photo_root"])
        jpeg_subdir = data.get("jpeg_subdir", "")
        jpeg_root = photo_root / jpeg_subdir if jpeg_subdir else photo_root

        self.db_path = db_path
        self.project_dir = project_dir
        self.data = data
        self.photo_root = photo_root
        self.jpeg_root = jpeg_root
        cache_root = project_dir / ".cache"
        self.thumbs_root = cache_root / "thumbs"
        self.faces_root = cache_root / "faces"
        self.peaks_root = cache_root / "peaks"
        self.hdr_root = project_dir / "hdr"
        self.fills_root = project_dir / projects_mod.FILLS_DIR
        raw_subdir = data.get("raw_subdir", "")
        self.raw_root = photo_root / raw_subdir if raw_subdir else jpeg_root
        self.raw_cache_root = cache_root / "raw"
        self.thumbs_root.mkdir(parents=True, exist_ok=True)
        self.faces_root.mkdir(parents=True, exist_ok=True)
        self.peaks_root.mkdir(parents=True, exist_ok=True)
        self.hdr_root.mkdir(parents=True, exist_ok=True)
        self.raw_cache_root.mkdir(parents=True, exist_ok=True)
        self._rebuild_index()
        self.opening_state["ready"] = True
        if self.ahead:
            _warm_thumbs(self)
        _read_eyes(self)

    def reload_data(self) -> None:
        assert self.db_path is not None
        new_data = db.load(self.db_path)
        self.data = new_data
        self._rebuild_index()
        # A re-score may have re-merged HDR results (pixels changed); drop the
        # decoded-base cache so previews decode the fresh files.
        self.edit_base_cache.clear()
        self.full_base_cache.clear()
        self.view_cache.clear()
        self.portrait_cache.clear()
        self.finds.clear()
        self.masks.clear()
        self.ca_cache.clear()
        self.settled_optics.clear()
        self.measure_cache.clear()
        self.lights.clear()
        self.lens_asked.clear()
        _read_eyes(self)

    def _rebuild_index(self) -> None:
        self.photo_index = {p["rel_path"]: p for p in self.data.get("photos", [])}

    def wipe_face_cache(self) -> None:
        if self.faces_root and self.faces_root.exists():
            shutil.rmtree(self.faces_root, ignore_errors=True)
            self.faces_root.mkdir(exist_ok=True)

    def source_path(self, rel_path: str) -> Path:
        """Absolute path of a photo's image file. A merged HDR result lives in
        the HDR output directory; a RAW under the photo root (its `src`); every
        other photo under the JPEG root."""
        if hdr.is_hdr_rel(rel_path):
            assert self.hdr_root is not None
            return self.hdr_root / rel_path[len(hdr.HDR_PREFIX) + 1:]
        photo = self.photo_index.get(rel_path)
        if photo is not None and photo.get("type") == "raw":
            assert self.photo_root is not None
            return self.photo_root / photo.get("src", rel_path)
        assert self.jpeg_root is not None
        return self.jpeg_root / rel_path

    def _decode_scaled(self, rel_path: str, max_edge: int | None,
                       quick: bool = False, whole: bool = False) -> np.ndarray:
        """Oriented RGB uint8 for a photo, optionally downscaled so its long edge
        is <= max_edge. Handles JPEG/PNG and merged HDR results; RAW is decoded
        via rawpy (already oriented by libraw — no exif_transpose). `whole` gives
        a RAW as `raw.decode_extended`'s codes, for as long a decode.

        `quick` is for the editor's preview base, which is shown at screen size
        and re-graded on every drag: a JPEG is then decoded at the largest DCT
        scale (1/2, 1/4, 1/8) that still covers `max_edge` before it is resized,
        and a RAW is binned at half size, (`raw.decode_preview`) rather than
        demosaiced: 0.1 s instead of 0.2 for a JPEG and 0.37 s instead of 0.95
        for a RAW, on 33 MP Sony files. Against the full decode the preview moves by about
        a level on average and by up to 5 on 99% of pixels; what is left is on
        fine detail, where the two resamplings alias differently. The 1:1 view
        and the export still decode in full.
        """
        if not self.source_path(rel_path).is_file():
            raise OriginalMissing(str(self.source_path(rel_path)))
        photo = self.photo_index.get(rel_path)
        if photo is not None and photo.get("type") == "raw":
            if quick and max_edge:
                # A sensor whose half is shorter than max_edge gives a base that
                # long; everything reads the base as fractions of the frame.
                return np.ascontiguousarray(raw.decode_preview(self.source_path(rel_path), max_edge, whole))
            arr = (raw.decode_extended if whole else raw.decode_raw)(self.source_path(rel_path))
            if max_edge and max(arr.shape[:2]) > max_edge:
                arr = raw.fit_within(arr, max_edge)
            return np.ascontiguousarray(arr)
        src = self.source_path(rel_path)
        with Image.open(src) as im:
            if quick and max_edge:
                im.draft("RGB", (max_edge, max_edge))   # a no-op for anything but JPEG
            im = ImageOps.exif_transpose(im).convert("RGB")
            if max_edge and max(im.size) > max_edge:
                im.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
            return np.ascontiguousarray(np.asarray(im))

    def pixel_size(self, rel_path: str) -> tuple[int, int] | None:
        """`scorer.pixel_size`, read from the RAW itself for one the db has no
        size for yet: a RAW that was not on disk when its project was opened.
        Kept on the photo, so it is saved with the project's next save."""
        photo = self.photo_index[rel_path]
        if photo.get("type") == "raw" and not photo.get("full_size"):
            photo["full_size"] = list(raw.output_size(self.source_path(rel_path)))
        return pixel_size(photo)

    def measure_base(self, rel_path: str, edit: dict[str, Any] | None = None) -> np.ndarray:
        """The photo at presets.KEEP_EDGE with `edit`'s optics applied, for Keep
        brightness to measure. From the file its thumbnail comes from, a RAW's
        cached preview or the photo's own JPEG, decoded at a reduced size: a RAW
        decode is a third of a second or more, and Apply to more measures every
        photo it touches."""
        key = f"{rel_path}#{self.optics_key(rel_path, edit)}"
        with self.measure_lock:
            if key in self.measure_cache:
                self.measure_cache.move_to_end(key)
                return self.measure_cache[key]
        src = _thumb_source(self, rel_path, self.photo_index.get(rel_path))
        if not src.is_file():
            raise OriginalMissing(str(src))
        edge = presets_mod.KEEP_EDGE
        with Image.open(src) as im:
            im.draft("RGB", (edge * 2, edge * 2))   # a no-op for anything but JPEG
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((edge, edge), Image.Resampling.LANCZOS)
            arr = self.apply_optics(rel_path, np.array(im), edit)
        arr.flags.writeable = False
        with self.measure_lock:
            self.measure_cache[key] = arr
            while len(self.measure_cache) > MEASURE_CACHE_MAX:
                self.measure_cache.popitem(last=False)
        return arr

    # ----- a series matched to one finished photo -----

    def light_of(self, rel_path: str) -> matching.Light:
        """What a photo shows of the light it was taken in, read once: from the file its
        thumbnail comes from, as `measure_base` does. A RAW on a drive that is away has
        its cached preview, and only its white balance goes unread."""
        found = self.lights.get(rel_path)
        if found is not None:
            return found
        photo = self.photo_index[rel_path]
        src, original = _thumb_source(self, rel_path, photo), self.source_path(rel_path)
        if not src.is_file():
            raise OriginalMissing(str(src))
        with Image.open(src) as im:
            im.draft("RGB", (matching.EDGE, matching.EDGE))   # a no-op for anything but JPEG
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((matching.EDGE, matching.EDGE), Image.Resampling.LANCZOS)
            small = np.asarray(im)
        w, h = photo["width"], photo["height"]
        found = matching.measure(
            small, [(x / w, y / h, bw / w, bh / h) for x, y, bw, bh in
                    (f["bbox_xywh"] for f in photo.get("faces") or [])],
            when=datetime.fromisoformat(photo["captured_at"]) if photo.get("captured_at") else None,
            camera=str(self.photo_meta(rel_path).get("model") or ""),
            white=raw.white_balance(original) if photo.get("type") == "raw" and original.is_file() else None)
        self.lights[rel_path] = found
        return found

    def matched(self, finished: str, edit: dict[str, Any] | None,
                rel_paths: list[str]) -> dict[str, dict[str, float]]:
        """`matching.fit` of `edit`, made on `finished`, for each of the others."""
        rels = [r for r in dict.fromkeys(rel_paths) if r != finished]
        with ThreadPoolExecutor(MATCH_WORKERS) as pool:
            lights = dict(zip([finished, *rels], pool.map(self.light_of, [finished, *rels])))
        # Faces in no group are told apart by themselves, for which the rows are read.
        loose = any(not f.get("person_id") and f.get("embedding_idx") is not None
                    for r in (finished, *rels) for f in self.photo_index[r].get("faces") or [])
        rows = np.load(embeddings_path(self.db_path)) if loose else None
        return {r: matching.fit(edit, lights[finished], lights[r], self._in_both(finished, r, rows))
                for r in rels}

    def _in_both(self, a: str, b: str, rows: np.ndarray | None) -> list[tuple[int, int]]:
        """The faces of two photos that are one person's, as pairs of their indexes: by
        the people they were grouped into, and by the faces themselves (`rows`, the
        embeddings) for one that is in no group."""
        def one_person(x: dict[str, Any], y: dict[str, Any]) -> bool:
            if x.get("person_id") and y.get("person_id"):
                return x["person_id"] == y["person_id"]
            at = [f.get("embedding_idx") for f in (x, y)]
            return rows is not None and all(i is not None and i < len(rows) for i in at) \
                and cluster.alike(rows[at[0]], rows[at[1]])
        faces = [self.photo_index[r].get("faces") or [] for r in (a, b)]
        return [(i, j) for i, x in enumerate(faces[0]) for j, y in enumerate(faces[1]) if one_person(x, y)]

    # ----- the lens a photo was taken through -----
    #
    # A RAW says how its camera would correct its lens (`lensdata`), and from
    # process 4 that is done unless the edit says not to. An edit does not know
    # which photo it is on, so everything that corrects a frame, or names one that
    # has been corrected, comes through here.

    def lens_data(self, rel_path: str) -> lensdata_mod.LensData | None:
        """What a photo's file says of its lens: None for one that is no RAW, one
        that says nothing, and one that is not there to be read."""
        photo = self.photo_index.get(rel_path)
        if photo is None or photo.get("type") != "raw":
            return None
        src = self.source_path(rel_path)
        return lensdata_mod.of(src) if src.is_file() else None

    def developed(self, rel_path: str, edit: dict[str, Any] | None) -> dict[str, Any] | None:
        """The edit a photo is rendered with: its own, or for a RAW with none an
        empty one of today's process, which is how a RAW is developed."""
        photo = self.photo_index.get(rel_path)
        if edit or photo is None or photo.get("type") != "raw":
            return edit
        return {"pv": editing.PROCESS_VERSION}

    def optics_key(self, rel_path: str, edit: dict[str, Any] | None) -> str:
        """`editing.optics_key` for this photo."""
        return editing.optics_key(self.developed(rel_path, edit), self.lens_data(rel_path))

    def apply_optics(self, rel_path: str, frame: np.ndarray, edit: dict[str, Any] | None) -> np.ndarray:
        """A whole frame of this photo with `edit`'s optics applied."""
        return editing.apply_optics(frame, self.developed(rel_path, edit), self.ca_for(rel_path, edit),
                                    self.lens_data(rel_path))

    def fitted(self, rel_path: str, edit: dict[str, Any] | None) -> dict[str, Any]:
        """An edit, normalized, without a setting for lens data that says nothing on
        this photo: one it has no data for, which an old edit brought up to date or
        an old preset may carry, or one that by itself asks for what an unedited RAW
        gets anyway."""
        e = editing.normalize(edit)
        photo = self.photo_index[rel_path]
        away = photo.get("type") == "raw" and not self.source_path(rel_path).is_file()
        if not away and self.lens_data(rel_path) is None:
            return editing.with_lens_data(e, None)
        if editing.uses_lens_data(e) and editing.is_empty(editing.with_lens_data(e, None)):
            return editing.normalize({"pv": editing.PROCESS_VERSION})
        return e

    def lens_held(self, rel_path: str, own: dict[str, Any] | None, edit: dict[str, Any],
                  brings: dict[str, Any] | None) -> dict[str, Any]:
        """`edit`, made by laying something on a photo whose edit was `own`, with the
        RAW's lens data used as it was before. An unedited RAW is corrected with it,
        and a preset from before process 4 would take that away and move the picture.
        `brings` is what was laid on it when that sets the lens itself: then it says."""
        used = editing.uses_lens_data(brings if brings is not None else self.developed(rel_path, own))
        return self.fitted(rel_path, editing.with_lens_data(edit, used))

    # ----- the frame an edit is made from -----
    #
    # Two things in an edit say which frame it is rendered from rather than what
    # is done to it, so they are dealt with here, and every getter a render takes
    # its pixels from is given the edit. From process 4 a RAW's is everything the
    # file holds instead of the 8-bit decode (see editing.PROCESS_VERSION), and
    # AI denoise mixes the photo's denoised frame in. What is only looked at
    # (faces, segmentation, tone ranges) keeps reading the plain decode, so none
    # of it moves with either. Thumbnails take no denoised frame: at their size a
    # pixel is the mean of a few hundred.

    def whole_range(self, rel_path: str, edit: dict[str, Any] | None) -> bool:
        """Whether an edit is made from all that a RAW holds."""
        photo = self.photo_index.get(rel_path)
        return photo is not None and photo.get("type") == "raw" \
            and editing.process_version(self.developed(rel_path, edit) or {}) >= 4

    def thumb_frame(self, rel_path: str, edit: dict[str, Any] | None, small: np.ndarray) -> np.ndarray:
        """A photo's cached preview, shrunk to a thumbnail, as the frame its edit
        is made from: itself, or for a RAW with the light past white that the
        preview, a JPEG, does not hold. That is kept beside the preview and made
        once, from the RAW, for an edit that shows any of it."""
        if not self.whole_range(rel_path, edit):
            return small
        src = self.source_path(rel_path)
        if not editing.reaches_past_white(edit) or self.raw_cache_root is None or not src.is_file():
            return srgb_mod.to_codes(small)
        cached = raw.past_white_path(self.raw_cache_root, rel_path)
        with _cache_lock(cached):
            raw.ensure_past_white(src, self.raw_cache_root, rel_path)
        return tones_mod.join(srgb_mod.to_float(small),
                              raw.read_past_white(cached, (small.shape[1], small.shape[0])))

    def denoise_share(self, rel_path: str, edit: dict[str, Any] | None) -> float:
        """How much of the denoised frame an edit asks for, 0 to 1. Always 0 off
        a RAW: the network knows a sensor's noise, not what a JPEG made of it."""
        photo = self.photo_index.get(rel_path)
        if photo is None or photo.get("type") != "raw":
            return 0.0
        return editing.normalize(edit)["ai_denoise"] / 100.0

    def denoise_ready(self, rel_path: str) -> bool:
        """Whether a photo's denoised frame is there or can be made."""
        return denoise_mod.is_kept(self.source_path(rel_path)) or modelstore.usable("denoise")

    def clean_frame(self, rel_path: str, keep: bool = True) -> np.ndarray:
        """A RAW at full size with its noise taken out; see denoise.frame_for."""
        src = self.source_path(rel_path)
        if not src.is_file():
            raise OriginalMissing(str(src))
        if not self.denoise_ready(rel_path):
            raise ModelMissing("denoise")

        def report(done: int, total: int) -> None:
            self.denoising[rel_path] = (done, total)
        if not denoise_mod.is_kept(src):
            report(0, 1)            # decoding, and the model loading, come before the first tile
        try:
            return denoise_mod.frame_for(src, report, keep)
        finally:
            self.denoising.pop(rel_path, None)

    def _mixed(self, share: float, plain: Callable[[], np.ndarray],
               clean: Callable[[], np.ndarray]) -> np.ndarray:
        return srgb_mod.mix(([(plain(), 1.0 - share)] if share < 1.0 else [])
                            + ([(clean(), share)] if share > 0.0 else []))

    def decode_full(self, rel_path: str, edit: dict[str, Any] | None = None,
                    keep: bool = False) -> np.ndarray:
        """The full-resolution oriented frame `edit` is rendered from, for a
        render made once: an export. `keep` as for denoise.frame_for."""
        return self._mixed(self.denoise_share(rel_path, edit),
                           lambda: self._decode_scaled(rel_path, None, whole=self.whole_range(rel_path, edit)),
                           lambda: self.clean_frame(rel_path, keep))

    def decode_view(self, rel_path: str, max_edge: int | None = EDIT_VIEW_EDGE,
                    edit: dict[str, Any] | None = None) -> np.ndarray:
        """The same capped at `max_edge` (None: full size), for rendering the
        viewer image of an edited or RAW photo. Screen-sized decodes are kept
        (VIEW_CACHE_MAX); a full-size one is a hundred megabytes, and is not."""
        share = self.denoise_share(rel_path, edit)
        if max_edge is None:
            return self.decode_full(rel_path, edit, keep=True)
        key = f"view{max_edge}{self._source_key(rel_path, edit)}"
        if not share:
            return self.view_cache.get(rel_path, key, lambda: self._decode_scaled(
                rel_path, max_edge, whole=self.whole_range(rel_path, edit)))
        return self.view_cache.get(
            rel_path, key, lambda: raw.fit_within(self.decode_full(rel_path, edit, keep=True), max_edge))

    def get_decoded_base(self, rel_path: str) -> np.ndarray:
        """Cached downscaled (~EDIT_PREVIEW_EDGE) original RGB — the array the
        live editor re-grades on each slider drag (decode happens once)."""
        return self.edit_base_cache.get(
            rel_path, PhotoArrays.BASE,
            lambda: self._decode_scaled(rel_path, EDIT_PREVIEW_EDGE, quick=True))

    def auto_fields(self, rel_path: str,
                    edit: dict[str, Any] | None) -> dict[str, np.ndarray] | None:
        """Fields for whatever automatic masks, objects and ranges of distances
        `edit` actually uses, by `editing.field_key`, and the body skin when its
        portrait panel holds skin tones.

        This exists here rather than in `editing` because of two constraints that
        module cannot satisfy from the inside (see its note on MASK_TYPES). The
        segmenter has to see the whole frame — shown only a 1:1 window it would
        find a different subject than the fit preview found — and it has to see
        the *original* pixels, or the mask would crawl every time a slider moved.
        The cached preview decode is both of those things.

        Returns None when nothing reads a field, so a photo without one never
        pays for the model, not even to check whether it is downloaded.
        """
        groups, found = editing.auto_groups(edit), editing.found_shapes(edit)
        if not groups and not found:
            return None
        # The corrected frame, since that is the frame the masks sit on; the
        # cache key carries the optics so a new correction segments afresh.
        base = self.get_corrected_base(rel_path, edit)
        key = f"{rel_path}#{self.optics_key(rel_path, edit)}"
        # Before process 4 a group's mask is the network's own, which glows at its edges. The
        # body skin is no mask but a weight, and stays as soft as the skin tone was tuned with.
        soft = groups if editing.process_version(edit) < 4 else groups & {"body"}
        fitted = {**{g: {"type": "auto", "group": g} for g in groups - soft}, **found}
        return {**{g: segment_mod.class_mask(base, g, key=key) for g in soft},
                **{name: self.masks.get(f"{key}#{name}", lambda: {"mask": self._on_edges(key, base, shape)})["mask"]
                   for name, shape in fitted.items()}}

    def _on_edges(self, key: str, base: np.ndarray, shape: dict[str, Any]) -> np.ndarray:
        """What a shape selects on `base`, a photo's corrected frame, which `key` names,
        with its edges on the photo's."""
        guide = self.finds.get(f"{key}#edges", lambda: edges.guide(base))
        if shape["type"] == "auto":
            return edges.outline(guide, segment_mod.class_mask(base, shape["group"], key=key))
        size = edges.grid(guide)
        if shape["type"] == "object":
            return edges.outline(guide, clickmask.alpha(self._object(key, base, shape["clicks"], shape["box"]), size))
        return edges.fit(guide, depthmask.alpha(
            self.distances(key, base), shape["near"], shape["far"], shape["feather"], size))

    def _object(self, key: str, base: np.ndarray, clicks: list[list[float]],
                box: list[float] | None) -> np.ndarray:
        """What was clicked on, as `clickmask` answers, each question after the last. Every
        answer is kept, so one more click is one more question."""
        answer = None
        for k in clickmask.steps(clicks, box):
            answer = self.masks.get(f"{key}#answer#{json.dumps([clicks[:k], box])}", lambda: {
                "logits": clickmask.ask(self.objects_read(key, base), clicks[:k], box, answer)})["logits"]
        return answer

    def objects_read(self, key: str, base: np.ndarray) -> dict[str, np.ndarray]:
        """A photo as `clickmask` needs it, read once: a second."""
        def read() -> dict[str, np.ndarray]:
            if not clickmask.is_ready():
                raise ModelMissing(clickmask.PACK)
            return clickmask.read(base)
        return self.finds.get(f"{key}#objects", read)

    def distances(self, key: str, base: np.ndarray) -> np.ndarray:
        """How far away everything in a photo is (`depthmask.read`), worked out once."""
        def read() -> dict[str, np.ndarray]:
            if not depthmask.is_ready():
                raise ModelMissing(depthmask.PACK)
            return {"far": depthmask.read(base)}
        return self.finds.get(f"{key}#distances", read)["far"]

    def model_missing(self, rel_path: str, edit: dict[str, Any] | None) -> str | None:
        """The pack of a model a full render of `edit` needs and that is not here, if any."""
        e = editing.normalize(edit)
        kinds = {shape["type"] for shape in editing.found_shapes(e).values()}
        if self.denoise_share(rel_path, e) > 0.0 and not self.denoise_ready(rel_path):
            return "denoise"
        for pack, wanted, there in ((pose.PACK, portrait_mod.shapes_body(e["portrait"]), pose.is_ready),
                                    (clickmask.PACK, "object" in kinds, clickmask.is_ready),
                                    (depthmask.PACK, "depth" in kinds, depthmask.is_ready)):
            if wanted and not there():
                return pack
        return None

    def without_missing(self, edit: dict[str, Any] | None) -> dict[str, Any] | None:
        """`edit` without what a model that is not here would make of it: new shapes for
        bodies, layers over an object or a range of distances. Itself if nothing is missing."""
        if not edit:
            return edit
        if portrait_mod.shapes_body(edit.get("portrait")) and not pose.is_ready():
            edit = {**edit, "portrait": portrait_mod.without_body(edit["portrait"])}
        gone = [kind for kind, there in (("object", clickmask.is_ready), ("depth", depthmask.is_ready)) if not there()]
        return editing.without_found(edit, gone) if gone else edit

    def fills_for(self, edit: dict[str, Any] | None) -> dict[str, np.ndarray] | None:
        """The patches an edit's AI heals composite, read from the project's
        fills folder and kept decoded. None when it has none. A patch the edit
        names and the folder lacks is an error: there is nothing to fall back
        on that would not quietly show a different photo."""
        ids = healing_mod.fill_ids(editing.normalize(edit)["healing"])
        if not ids:
            return None
        assert self.fills_root is not None, "no project is open"
        out: dict[str, np.ndarray] = {}
        with self.fill_lock:
            for fid in ids:
                patch = self.fill_cache.get(fid)
                if patch is None:
                    path = self.fills_root / f"{fid}.png"
                    assert path.is_file(), f"AI fill {fid[:12]} is missing from {self.fills_root}"
                    patch = imfile.imread(path, cv2.IMREAD_UNCHANGED)
                    patch = cv2.cvtColor(patch, cv2.COLOR_BGRA2RGBA if patch.shape[2] == 4 else cv2.COLOR_BGR2RGB)
                    patch.flags.writeable = False
                    self.fill_cache[fid] = patch
                    while len(self.fill_cache) > FILL_CACHE_MAX:
                        self.fill_cache.popitem(last=False)
                self.fill_cache.move_to_end(fid)
                out[fid] = patch
        return out

    def keep_fill(self, patch: np.ndarray, box: list[float]) -> str:
        """Put a patch (RGB, or RGB and alpha) beside the project, for the heal that
        will name it, and return its name."""
        assert self.fills_root is not None, "no project is open"
        fid = aifill_mod.fill_id(patch, box)
        dst = self.fills_root / f"{fid}.png"
        if not dst.is_file():
            with _atomic_write(dst) as tmp:
                imfile.imwrite(tmp, cv2.cvtColor(
                    patch, cv2.COLOR_RGBA2BGRA if patch.shape[2] == 4 else cv2.COLOR_RGB2BGR))
        return fid

    def portrait_faces(self, rel_path: str,
                       edit: dict[str, Any] | None) -> list[dict[str, Any]] | None:
        """The faces an edit's portrait panel works on, or its film grain keeps
        off, found on the corrected preview frame and cached per photo and
        optics, each with what its settings need found beside it (see
        portrait.finds). None when nothing in the edit reads them, so no other
        photo pays for a face model."""
        if not editing.reads_faces(edit):
            return None
        faces = self.faces_for(rel_path, edit)
        e = editing.normalize(edit)
        if e["portrait"] is None or not faces:
            return faces
        h, w = self.get_corrected_base(rel_path, e).shape[:2]
        return [self._with_finds(rel_path, e, faces, i, portrait_mod.finds(e["portrait"], face, w, h))
                for i, face in enumerate(faces)]

    def _with_finds(self, rel_path: str, e: dict[str, Any], faces: list[dict[str, Any]], i: int,
                    names: tuple[str, ...]) -> dict[str, Any]:
        """Face `i` of `faces` with each of `names` found on the photo and added to it. The
        same object every time for the same finds: the render's cache goes by that."""
        if not names:
            return faces[i]
        key = f"{self._faces_key(rel_path, e)}#{i}"
        finders = {"stray": self._find_stray, "creases": self._find_creases, "body": self._find_body}
        found = {name: finders[name](rel_path, e, key, faces, i) for name in names}
        return self.finds.get(f"{key}#face#" + "#".join(k for k, _ in found.values()),
                              lambda: {**faces[i], **{name: value for name, (_, value) in found.items()}})

    def _find_stray(self, rel_path: str, e: dict[str, Any], key: str, faces: list[dict[str, Any]],
                    i: int) -> tuple[str, dict[str, Any] | None]:
        """A face's stray hairs (`strayhair.find`) and the name they are kept under."""
        box = faces[i]["box"]
        return self._find_beside("stray", strayhair.head_crop, rel_path, e, key, faces[i],
                                 lambda frame, whole: strayhair.find(frame, box, whole))

    def _find_creases(self, rel_path: str, e: dict[str, Any], key: str, faces: list[dict[str, Any]],
                      i: int) -> tuple[str, dict[str, Any] | None]:
        """The creases in a face's clothes (`clothes.find`) and the name they are kept
        under."""
        box, others = faces[i]["box"], [f["box"] for j, f in enumerate(faces) if j != i]
        return self._find_beside("creases", clothes.body_crop, rel_path, e, key, faces[i],
                                 lambda frame, whole: clothes.find(frame, box, others, whole))

    def _find_body(self, rel_path: str, e: dict[str, Any], key: str, faces: list[dict[str, Any]],
                   i: int) -> tuple[str, dict[str, Any] | None]:
        """The body under a face (`bodyshape.find`) and the name it is kept under. Looked
        for on the photo without its repairs: a spot healed on a sleeve leaves the body
        where it is."""
        if not pose.is_ready():
            raise ModelMissing(pose.PACK)
        frame = self.get_corrected_base(rel_path, e)
        h, w = frame.shape[:2]
        box, stem = faces[i]["box"], self._faces_key(rel_path, e)

        def joints(j: int) -> np.ndarray | None:       # kept by themselves: a neighbour asks for them too
            x, y, fw, fh = faces[j]["box"]
            return self.finds.get(f"{stem}#{j}#joints", lambda: {
                "points": pose.read(frame, (x * w, y * h, fw * w, fh * h))})["points"]

        def find() -> dict[str, Any] | None:
            others = [(f["box"], joints(j)) for j, f in enumerate(faces)
                      if j != i and bodyshape.near(box, f["box"], w, h)]
            return bodyshape.find(frame, box, joints(i), others)
        name = f"{key}#body"
        return name, self.finds.get(name, find)

    def _find_beside(self, what: str, crop: Callable[..., tuple[int, int, int, int]], rel_path: str,
                     e: dict[str, Any], key: str, face: dict[str, Any],
                     look: Callable[[np.ndarray, np.ndarray | None], dict[str, Any] | None]
                     ) -> tuple[str, dict[str, Any] | None]:
        """What `look` finds in the `crop` round a face, and the name it is kept under.

        Looked for on the photo as repaired: a pole healed out of the background would
        come back wherever a hair crossed it, and a hair painted out already is not
        there to find. Only the repairs that reach the crop are in the name, so a spot
        healed elsewhere does not have it looked for again. `look` is given that frame,
        and the frame the edit is made from when that is another, which for a RAW may go
        on past white; not its denoised copy, whose light is the same."""
        frame = self.get_corrected_base(rel_path, e)
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = crop(face["box"], w, h)

        def reaches(op: dict[str, Any]) -> bool:
            a0, b0, a1, b1 = healing_mod.region_bbox(op, w, h)
            return healing_mod.op_is_active(op) and a0 < x1 and a1 > x0 and b0 < y1 and b1 > y0
        repairs = {"ops": [op for op in (e["healing"] or {"ops": []})["ops"] if reaches(op)]}
        whole = self.whole_range(rel_path, e)
        name = f"{key}#{what}{'+' if whole else ''}#" + (hashlib.sha256(
            json.dumps(repairs, sort_keys=True).encode()).hexdigest() if repairs["ops"] else "")

        def find() -> dict[str, Any] | None:
            frames = [frame] + ([self.get_render_base(rel_path, {**e, "ai_denoise": 0})] if whole else [])
            if repairs["ops"]:
                fills = self.fills_for({"healing": repairs})
                frames = [srgb_mod.from_float(healing_mod.apply_healing(
                    srgb_mod.to_float(f), repairs, inplace=True, fills=fills), f.dtype) for f in frames]
            return look(frames[0], frames[1] if whole else None)
        return name, self.finds.get(name, find)

    def _faces_key(self, rel_path: str, edit: dict[str, Any] | None) -> str:
        opened = healing_mod.opened_eyes((edit or {}).get("healing"))
        return f"{rel_path}#{self.optics_key(rel_path, edit)}" \
            + "".join(f"#{fid}" for fid in healing_mod.fill_ids(opened))

    def faces_for(self, rel_path: str, edit: dict[str, Any] | None) -> list[dict[str, Any]]:
        """`portrait.analyze` of the corrected preview frame, with the eyes the edit has
        opened already open."""
        opened = healing_mod.opened_eyes((edit or {}).get("healing"))
        key = self._faces_key(rel_path, edit)
        with self.portrait_lock:
            faces = self.portrait_cache.get(key)
            if faces is None:
                frame = self.get_corrected_base(rel_path, edit)
                if opened is not None:
                    frame = srgb_mod.from_float(healing_mod.apply_healing(
                        srgb_mod.to_float(frame), opened, inplace=True,
                        fills=self.fills_for({"healing": opened})), frame.dtype)
                faces = portrait_mod.analyze(frame)
                self.portrait_cache[key] = faces
                while len(self.portrait_cache) > PORTRAIT_CACHE_MAX:
                    self.portrait_cache.popitem(last=False)
            self.portrait_cache.move_to_end(key)
            return faces

    def range_src(self, rel_path: str,
                  edit: dict[str, Any] | None) -> np.ndarray | None:
        """The whole ungraded frame, for any mask carrying a range refinement.

        `editing.render` needs the SAME array for every render of a photo, or the
        selector's fixed grid would be derived from a different input for an
        export than for a preview and the two would select slightly different
        things. The cached preview decode is that array — deliberately not
        `decode_full`, which would be a different one.

        None when no mask asks for it, so a photo without a range refinement
        never pays for a decode it does not need.
        """
        return self.get_corrected_base(rel_path, edit) if editing.reads_src(edit) else None

    def photo_meta(self, rel_path: str) -> dict[str, Any]:
        """Shooting info for the watermark and the info panel. Normally cached
        in the db by the scorer; projects scored before that existed get it read
        (and remembered) on first use, so nothing needs a re-score."""
        photo = self.photo_index.get(rel_path)
        if photo is None:
            return dict(exifinfo.EMPTY)
        info = photo.get("exif")
        if info is None:
            # A RAW is read for its own EXIF, never through _thumb_source: that
            # would decode a preview this does not want in order to reach a file
            # whose metadata is the camera's, not the shot's.
            is_raw = photo.get("type") == "raw"
            src = self.source_path(rel_path) if is_raw else _thumb_source(self, rel_path, photo)
            if not src.is_file():
                # Photo volume detached. Report nothing for now, and do not
                # remember it: caching EMPTY would outlive the drive coming back.
                return {**exifinfo.EMPTY, "file": Path(rel_path).stem}
            info = exifinfo.read_any(src, is_raw=is_raw)
            photo["exif"] = info
            self.lens_asked.add(rel_path)
        if photo.get("type") == "raw" and not info["lens"] and rel_path not in self.lens_asked:
            # Scored before the lens was read from the RAW's own tags, when it was
            # only known for the makers that name it in the preview.
            src = self.source_path(rel_path)
            if src.is_file():
                info["lens"] = exifinfo.raw_lens(src)
                self.lens_asked.add(rel_path)
        return {**info, "file": Path(rel_path).stem}

    def get_source_base(self, rel_path: str, edit: dict[str, Any] | None) -> np.ndarray:
        """The preview frame an edit is rendered from, before its optics: the
        decode (see "the frame an edit is made from"), with AI denoise mixed with
        its denoised copy."""
        share = self.denoise_share(rel_path, edit)
        plain = self.get_decoded_base(rel_path) if not self.whole_range(rel_path, edit) else \
            self.edit_base_cache.get(rel_path, PhotoArrays.WHOLE, lambda: self._decode_scaled(
                rel_path, EDIT_PREVIEW_EDGE, quick=True, whole=True))
        if not share:
            return plain

        def clean() -> np.ndarray:
            h, w = plain.shape[:2]
            return self.edit_base_cache.get(rel_path, PhotoArrays.CLEAN, lambda: cv2.resize(
                self.clean_frame(rel_path), (w, h), interpolation=cv2.INTER_AREA))
        return self.edit_base_cache.get(rel_path, f"source{self._source_key(rel_path, edit)}",
                                        lambda: self._mixed(share, lambda: plain, clean))

    def _source_key(self, rel_path: str, edit: dict[str, Any] | None) -> str:
        """What names the frame `get_source_base` gives, in the key of anything
        made from it; '' for the plain decode."""
        share = self.denoise_share(rel_path, edit)
        return ("+" if self.whole_range(rel_path, edit) else "") + (f"~{share:.3f}" if share else "")

    def warm(self, rel_path: str) -> None:
        """Have the frame the editor opens a photo on ready in the cache: its
        saved edit's, or the one a new edit is made from."""
        edit = self.photo_index[rel_path].get("edit") or {"pv": editing.PROCESS_VERSION}
        if not self.denoise_ready(rel_path):
            edit = {**edit, "ai_denoise": 0}
        self.get_render_base(rel_path, edit)

    def get_draft_base(self, rel_path: str, edit: dict[str, Any] | None, max_edge: int) -> np.ndarray:
        """A downscaled copy of the source frame, cached alongside it, for a drag
        of the optics: they are applied to it on every step (`optics_held` says when
        there is a corrected one to use instead)."""
        return self.edit_base_cache.get(
            rel_path, f"draft@{max_edge}{self._source_key(rel_path, edit)}",
            lambda: _scaled_to(self.get_source_base(rel_path, edit), max_edge))

    def ca_for(self, rel_path: str, edit: dict[str, Any] | None) -> tuple[float, float] | None:
        """The automatic chromatic-aberration estimate for a photo whose edit
        asks for one, made once on its preview decode, after what the RAW's file
        takes out by itself; None otherwise.

        It is a scale, so the one estimate serves the preview, a drag's smaller
        draft and every lens setting: estimating afresh cost 50 ms on each
        frame of a lens drag, and made the draft disagree with the preview it
        stands in for.
        """
        e = editing.normalize(edit)
        if e["lens"] is None or not e["lens"].get("ca_auto"):
            return None
        file_only = editing.before(e)
        key = f"{rel_path}#{self.optics_key(rel_path, file_only)}"
        with self.analysis_lock:
            hit = self.ca_cache.get(key)
            if hit is not None:
                self.ca_cache.move_to_end(key)
                return hit
        base = self.get_corrected_base(rel_path, file_only)
        est = lens_mod.estimate_ca(base.astype(np.float32) / 255.0)
        with self.analysis_lock:
            self.ca_cache[key] = est
            while len(self.ca_cache) > PORTRAIT_CACHE_MAX:
                self.ca_cache.popitem(last=False)
        return est

    def analysis_edit(self, rel_path: str, edit: dict[str, Any] | None,
                      draft: bool) -> dict[str, Any]:
        """The edit to find faces, segment and select ranges for.

        A settled render uses its own optics and remembers them. A draft keeps
        the last settled optics instead: those analyses are made on the whole
        corrected preview, and redoing them for every frame of a lens or
        perspective drag cost a face detection a frame (250 ms with skin
        smoothing on). The draft is then off by what the drag has moved so far,
        and the settled render that follows it is exact.
        """
        e = editing.normalize(edit)
        optics = editing.optics_of(e)
        with self.analysis_lock:
            if not draft:
                self.settled_optics[rel_path] = optics
                return e
            settled = self.settled_optics.setdefault(rel_path, optics)
        return {**e, **settled}

    def optics_held(self, rel_path: str, edit: dict[str, Any] | None) -> bool:
        """Whether an edit's optics are those of the last settled render, so that
        what is being dragged is something else and the frame they made will do."""
        with self.analysis_lock:
            return self.settled_optics.get(rel_path) == editing.optics_of(edit)

    def get_corrected_base(self, rel_path: str, edit: dict[str, Any] | None) -> np.ndarray:
        """The plain preview decode with the edit's lens and perspective
        corrections applied: the frame every position in an edit is a fraction
        of, and the one faces, segments and tone ranges are found on. Cached by
        the optics alone, which a slider drag does not change."""
        okey = self.optics_key(rel_path, edit)
        if not okey:
            return self.get_decoded_base(rel_path)
        return self.edit_base_cache.get(
            rel_path, f"optics:{okey}",
            lambda: self.apply_optics(rel_path, self.get_decoded_base(rel_path), edit))

    def get_render_base(self, rel_path: str, edit: dict[str, Any] | None) -> np.ndarray:
        """The source frame with the edit's optics applied: what a settled
        preview is rendered from."""
        okey, source = self.optics_key(rel_path, edit), self._source_key(rel_path, edit)
        if not source:
            return self.get_corrected_base(rel_path, edit)
        if not okey:
            return self.get_source_base(rel_path, edit)
        return self.edit_base_cache.get(
            rel_path, f"optics:{okey}{source}",
            lambda: self.apply_optics(rel_path, self.get_source_base(rel_path, edit), edit))

    def get_fit_base(self, rel_path: str, edit: dict[str, Any] | None,
                     edge: int) -> np.ndarray:
        """The render base scaled down to `edge`: for a settled render the size the
        editor shows it at, and for a drag's drafts while the optics are held.
        Scaled after the optics, so it is the corrected frame itself, which a drag
        of the optics only approximates."""
        key = self.optics_key(rel_path, edit) + self._source_key(rel_path, edit)
        return self.edit_base_cache.get(
            rel_path, f"fit@{edge}:{key}",
            lambda: _scaled_to(self.get_render_base(rel_path, edit), edge))

    def get_sharp_base(self, rel_path: str, edit: dict[str, Any] | None,
                       edge: int) -> np.ndarray:
        """The corrected full-resolution frame scaled down to `edge`: the fit
        view's idle refinement, free of the quick decode and the preview cap."""
        key = self.optics_key(rel_path, edit) + self._source_key(rel_path, edit)
        return self.edit_base_cache.get(
            rel_path, f"sharp@{edge}:{key}",
            lambda: srgb_mod.mix([(_scaled_to(a, edge), w) for a, w in self.full_layers(rel_path, edit)]))

    def get_corrected_full(self, rel_path: str, edit: dict[str, Any] | None) -> np.ndarray:
        """`get_full_base` with the optics applied, for the 1:1 view: a window
        can only be cut from a frame that is already corrected."""
        okey = self.optics_key(rel_path, edit)
        if not okey:
            return self.get_full_base(rel_path, edit)
        whole = self.whole_range(rel_path, edit)

        def build() -> np.ndarray:
            # What the file says of the lens does not change, so a frame corrected
            # with that alone is made from a decode that is not kept as well.
            by_hand = not editing.optics_is_neutral(editing.normalize(edit))
            decode = self.get_full_base(rel_path, edit) if by_hand else \
                self._decode_scaled(rel_path, None, whole=whole)
            return self.apply_optics(rel_path, decode, edit)
        return self.full_base_cache.get(rel_path, f"optics:{okey}{'+' if whole else ''}", build)

    def get_full_base(self, rel_path: str, edit: dict[str, Any] | None = None) -> np.ndarray:
        """LRU-cached *full-resolution* original, as `edit` is made from it: what
        the 1:1 editor view grades. Kept to a couple of entries because a 24 MP
        frame is ~70 MB, and twice that with all of a RAW's light, but one entry
        is what makes panning around at 100% feel instant."""
        whole = self.whole_range(rel_path, edit)
        return self.full_base_cache.get(
            rel_path, PhotoArrays.WHOLE if whole else PhotoArrays.BASE,
            lambda: self._decode_scaled(rel_path, None, whole=whole))

    def blemishes(self, rel_path: str, edit: dict[str, Any] | None) -> list[dict[str, Any]]:
        """Spot heals for the blemishes on every face, looked for on the plain 8-bit
        photo at full size, which for a RAW is the light up to white."""
        faces = self.faces_for(rel_path, edit)
        if not faces:
            return []
        return portrait_mod.find_blemishes(srgb_mod.to_u8(self.get_corrected_full(rel_path, edit)), faces)

    def full_layers(self, rel_path: str, edit: dict[str, Any] | None) -> list[tuple[np.ndarray, float]]:
        """The corrected full-resolution frames an edit is rendered from and how
        much of each, for `srgb.mix`. Left unmixed so that a 1:1 window can mix
        its own part: mixing 33 MP takes 0.1 s, on every step of the slider."""
        share = self.denoise_share(rel_path, edit)
        layers = [] if share == 1.0 else [(self.get_corrected_full(rel_path, edit), 1.0 - share)]
        if share:
            layers.append((self.full_base_cache.get(
                rel_path, f"clean:{self.optics_key(rel_path, edit)}",
                lambda: self.apply_optics(rel_path, self.clean_frame(rel_path), edit)), share))
        return layers


# ----- helpers ------------------------------------------------------------

def _render_inputs(ctx: "AppContext", rel_path: str, edit: dict[str, Any] | None,
                   analysis: dict[str, Any] | None = None) -> dict[str, Any]:
    """What `editing.render` has to be given about a photo beside its pixels, the
    same for its thumbnail, the viewer, the editor and an export. `analysis` is the
    edit to find faces, segments and ranges for when that is another one
    (`AppContext.analysis_edit`)."""
    looked_at = edit if analysis is None else analysis
    return {"meta": ctx.photo_meta(rel_path),
            "auto": ctx.auto_fields(rel_path, looked_at),
            "src": ctx.range_src(rel_path, looked_at),
            "luts": _lut_tables(ctx, edit),
            "faces": ctx.portrait_faces(rel_path, looked_at),
            "fills": ctx.fills_for(edit),
            "ca": ctx.ca_for(rel_path, edit),
            "lens_data": ctx.lens_data(rel_path)}


def _scaled_to(frame: np.ndarray, edge: int) -> np.ndarray:
    """`frame` with its long edge brought down to `edge`; itself if it is no longer."""
    h, w = frame.shape[:2]
    scale = edge / max(h, w)
    return frame if scale >= 1.0 else cv2.resize(
        frame, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)



def _guide_photo(ctx: "AppContext", rel_path: str, edit: dict[str, Any]) -> guides_mod.Photo:
    """A photo as the guides measure it: small, with its lens corrected as `edit` has it."""
    small = ctx.get_fit_base(rel_path, edit, guides_mod.EDGE)
    h, w = small.shape[:2]

    def render(trial: dict[str, Any]) -> np.ndarray:
        return editing.render(small, trial, optics=False, geometry=False, with_watermark=False,
                              **_render_inputs(ctx, rel_path, trial))

    def covers(layer: dict[str, Any]) -> np.ndarray:
        # A layer that changes nothing is not looked for, so it is asked for as if it did.
        one = {**edit, "masks": [{**layer, "adj": {**layer["adj"], "exposure": 1.0}}]}
        return editing.mask_alpha(layer, h, w, auto=ctx.auto_fields(rel_path, one), src=ctx.range_src(rel_path, one))

    def subject() -> guides_mod.Subject | None:
        plain = render({**edit, "masks": [], "portrait": None})
        return guides_mod.subject_of(objects_mod.detect_in(plain[..., ::-1], guides_mod.SUBJECTS, guides_mod.SURE), w, h)

    def blemishes() -> list[dict[str, Any]]:
        return ctx.blemishes(rel_path, edit)

    return guides_mod.Photo(render, portrait_mod.skin_alpha(ctx.faces_for(rel_path, edit), small.shape),
                            covers, subject, blemishes, guides_mod.daylight(ctx.photo_meta(rel_path)))


def _project_cover(project_dir: Path, photos: list[dict[str, Any]]) -> str | None:
    """A project card's picture: the thumbnail of its first pick, else of its
    first photo, as a path under the project's thumbnail cache. None until a
    thumbnail has been made (the grid makes them as it shows photos)."""
    thumbs = project_dir / ".cache" / "thumbs"
    ordered = [p for p in photos if p.get("decision") == "pick"] + photos[:1]
    for p in ordered:
        rel = p.get("rel_path")
        for name in (_thumb_name({**p, "edit": None}), rel) if rel else ():
            if (thumbs / name).is_file():
                return name
    return None


def _decision_strip(photos: list[dict[str, Any]]) -> str:
    """A project's decisions in shooting order, a letter a photo: p(ick),
    v (review), r(eject), u(ndecided). The page draws it as a strip."""
    order = sorted(photos, key=lambda p: (not p.get("captured_at"), p.get("captured_at") or "", p["rel_path"]))
    letter = {"pick": "p", "review": "v", "reject": "r"}
    return "".join(letter.get(p.get("decision"), "u") for p in order)


class ModelMissing(RuntimeError):
    """An edit needs a model that is not downloaded here, or is switched off.
    Answered as a 409 that names it, for the page to offer the download."""

    def __init__(self, pack_id: str) -> None:
        super().__init__(f"{modelstore.PACKS[pack_id].title} is not downloaded or is switched off")
        self.pack_id = pack_id


class OriginalMissing(FileNotFoundError):
    """A photo's original is not on disk (deleted, moved, or on a drive not
    plugged in). Answered as a 404 that says so, not a server error: the
    project still knows the photo, and the client shows it as missing."""


class Stopped(Exception):
    """Raised from a progress callback when the task was asked to stop."""


def _stop_if_asked(task: dict[str, Any]) -> None:
    if task.get("cancel"):
        raise Stopped()


def _lexical(path: Path) -> Path:
    """`path` made absolute with `..` and `.` taken out, symlinks left alone."""
    return Path(os.path.normpath(path.absolute()))


def _within_roots(ctx: "AppContext", path: Path) -> bool:
    """True when `path` lies inside the JPEG root, the photo root, the HDR
    output or the RAW preview cache: guards the image routes against a
    rel_path that climbs out with `..`.

    Checked on the path as written, not with its symlinks followed. A photo
    folder holding links to files kept elsewhere scores (the scan follows
    them) but then could not be shown: resolved, every such photo lay outside
    the folder and got a 403, a black viewer and broken tiles. `..` is still
    taken out first, so it cannot climb out. The roots are compared both ways,
    since a project may store them resolved (/private/tmp) or not (/tmp).
    """
    roots = [ctx.jpeg_root]
    if ctx.hdr_root is not None:
        roots.append(ctx.hdr_root)
    if ctx.photo_root is not None:
        roots.append(ctx.photo_root)  # RAW sources live under the photo root
    if ctx.raw_cache_root is not None:
        roots.append(ctx.raw_cache_root)  # RAW preview JPEGs (project .cache/raw)
    p = _lexical(path)
    return any(p == r or r in p.parents
               for root in roots for r in (_lexical(root), root.resolve()))


# Focus peaking sensitivity: (sharpness ratio threshold, gradient floor).
# The ratio is scale-free, the floor is on a 0-255 gradient magnitude.
PEAK_LEVELS: dict[str, tuple[float, float]] = {
    "tight": (0.60, 45.0),
    "normal": (0.45, 35.0),
    "loose": (0.30, 25.0),
}
_PEAK_PROBE = 1.0     # sigma of the test blur used to measure edge steepness
_PEAK_K5 = np.ones((5, 5), np.uint8)
_PEAK_K3 = np.ones((3, 3), np.uint8)
# Widening the ridges is what lets the marks survive the browser scaling the
# overlay down to tile size. A plus rather than a full square: it covers a bit
# over half the pixels, which reads as fine dots instead of blobs.
_PEAK_WIDEN = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
# Bump when the detector changes: cached overlays are only invalidated by the
# thumbnail's mtime, so without this an upgrade would keep serving old ones.
_PEAK_VERSION = "v3"


def _grad_mag(img: np.ndarray) -> np.ndarray:
    return cv2.magnitude(cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3),
                         cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3))


def _ensure_peak(thumb: Path, peaks_root: Path, rel_path: str, ehash: str,
                 level: str = "normal") -> Path:
    """Build (and cache) the focus-peaking overlay for a thumbnail.

    Sharpness is "how much does a small extra blur change this edge". Blur an
    already-soft edge and little changes; blur a crisp one and its gradient
    collapses. The ratio of the two gradient peaks is therefore a measure of
    *transition steepness* — and, crucially, it is independent of how much
    contrast the edge has, so a hard-lit but out-of-focus boundary no longer
    passes as sharp the way a plain Laplacian threshold let it.

    Two gates keep the result honest:
      - an absolute gradient floor, because a ratio computed on noise or on a
        flat wall is meaningless (and enormous);
      - non-maximum suppression, so only the ridge of an edge lights up. That
        is what makes the overlay read as fine contours rather than a wash.

    Nothing here is relative to the frame's own statistics: a photo where
    nothing is in focus now gets an empty overlay instead of its least-blurry
    region being promoted.
    """
    ratio_min, grad_floor = PEAK_LEVELS.get(level, PEAK_LEVELS["normal"])
    tag = f"{('.' + ehash) if ehash else ''}.{level}.{_PEAK_VERSION}"
    dst = peaks_root / f"{rel_path}{tag}.peak.png"

    def fresh() -> bool:
        return dst.exists() and dst.stat().st_mtime >= thumb.stat().st_mtime

    if fresh():
        return dst
    lock = _cache_lock(dst)
    lock.acquire()
    try:
        if fresh():
            return dst
        return _build_peak(thumb, dst, ratio_min, grad_floor)
    finally:
        lock.release()


def _peak_fields(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What the peaking levels threshold: the gradient, edge steepness, and
    where the gradient is a ridge."""
    # A touch of smoothing first: single-pixel sensor noise would otherwise ace
    # the sharpness test, since blurring wipes it out completely.
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 0.5)
    raw = _grad_mag(g)
    probed = _grad_mag(cv2.GaussianBlur(g, (0, 0), _PEAK_PROBE))
    # Compare peaks, not averages: an edge's total gradient energy is the same
    # however blurred it is, so averaging first would erase the signal.
    sharpness = cv2.dilate(raw, _PEAK_K5) / (cv2.dilate(probed, _PEAK_K5) + 1e-3) - 1.0
    ridge = raw >= cv2.dilate(raw, _PEAK_K3) - 1e-6
    return raw, sharpness, ridge


def _peak_alpha(fields: tuple[np.ndarray, np.ndarray, np.ndarray],
                ratio_min: float, grad_floor: float) -> np.ndarray:
    """The overlay's alpha for one level's thresholds."""
    raw, sharpness, ridge = fields
    hit = (sharpness > ratio_min) & (raw > grad_floor) & ridge
    strength = np.clip((sharpness - ratio_min) / max(ratio_min * 0.8, 1e-3), 0.0, 1.0)
    alpha = np.where(hit, 150 + strength * 105, 0).astype(np.uint8)
    # Widen the ridges: a one-pixel contour vanishes when the browser scales the
    # overlay down to grid-tile size, which is where peaking is most useful.
    return cv2.dilate(alpha, _PEAK_WIDEN)


def _build_peak(thumb: Path, dst: Path, ratio_min: float, grad_floor: float) -> Path:
    gray = imfile.imread(str(thumb), cv2.IMREAD_GRAYSCALE)
    assert gray is not None, f"failed to read {thumb}"
    alpha = _peak_alpha(_peak_fields(gray), ratio_min, grad_floor)
    rgba = np.zeros((*gray.shape, 4), dtype=np.uint8)
    rgba[..., 0] = 255   # a saturated red-orange reads on paint and asphalt
    rgba[..., 1] = 90
    rgba[..., 2] = 20
    rgba[..., 3] = alpha
    with _atomic_write(dst) as tmp:
        imfile.imwrite(str(tmp), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    return dst


def _check_export_settings(settings: ExportSettings) -> None:
    """Refuse settings the writer would otherwise have to guess about."""
    if not 50 <= settings.quality <= 100:
        raise HTTPException(status_code=400, detail="JPEG quality must be 50 to 100")
    if settings.long_edge is not None and not (
            exporting.LONG_EDGE_MIN <= settings.long_edge <= exporting.LONG_EDGE_MAX):
        raise HTTPException(
            status_code=400,
            detail=f"long edge must be {exporting.LONG_EDGE_MIN} to {exporting.LONG_EDGE_MAX} px")
    try:
        exporting.check_template(settings.name_template)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _copies_as_is(ctx: "AppContext", photo: dict[str, Any], rel: str,
                  settings: ExportSettings) -> bool:
    # A merged HDR result is an OpenCV-written JPEG with no metadata of its own,
    # so it is always written fresh, carrying its 0 EV frame's.
    needs = _needs_render(photo) or photo.get("type") == "hdr"
    return exporting.can_copy(ctx.source_path(rel), needs_render=needs, settings=settings)


def _baked_name(ctx: "AppContext", photo: dict[str, Any], rel: str,
                settings: ExportSettings, stem: str | None = None) -> str:
    """Output file name. A copied original keeps its own extension; anything
    written fresh takes the export format's."""
    stem = Path(rel).stem if stem is None else stem
    if _copies_as_is(ctx, photo, rel, settings):
        return stem + Path(rel).suffix
    return stem + exporting.EXTENSIONS[settings.format]


def _templated_stem(ctx: "AppContext", photo: dict[str, Any], rel: str,
                    settings: ExportSettings, seq: int, width: int) -> str:
    project = ctx.project_dir.name if ctx.project_dir else ctx.db_path.stem
    stem = exporting.render_name(
        settings.name_template, name=Path(rel).stem, seq=seq, width=width,
        captured_at=ctx.photo_meta(rel).get("captured_at") or "",
        scene=photo.get("scene") or "", project=project)
    return _sanitize_segment(stem)


def _metadata_source(ctx: "AppContext", photo: dict[str, Any], rel: str) -> tuple[Path, bool]:
    """The file whose EXIF and colour profile an export carries, and whether
    it is a RAW."""
    if photo.get("type") == "hdr" and photo.get("base"):
        assert ctx.jpeg_root is not None
        return ctx.jpeg_root / photo["base"], False
    return ctx.source_path(rel), photo.get("type") == "raw"


def _needs_render(photo: dict[str, Any]) -> bool:
    """RAW isn't shippable as-is, and an edit has to be baked in. Everything
    else is byte-copied — faster and lossless."""
    edit = photo.get("edit")
    return photo.get("type") == "raw" or bool(edit and not editing.is_neutral(edit))


def _export_versions(photo: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """The versions of a photo an export writes beside it: each saved edit slot
    as (what its file name ends in, its edit), in slot order. The ending is the
    slot's name, or `slot` and its number. A slot that would come out the same
    as the photo's own edit, or as a slot before it, is left out: it would only
    be the same picture twice."""
    seen = {editing.edit_hash(photo.get("edit"))}
    taken: set[str] = set()
    out: list[tuple[str, dict[str, Any]]] = []
    for i, entry in enumerate(photo.get("edit_slots") or []):
        if entry is None:
            continue
        h = editing.edit_hash(entry["edit"])
        if h in seen:
            continue
        seen.add(h)
        tail = _sanitize_segment(entry.get("name") or f"slot{i + 1}")
        if tail in taken:
            tail = f"{tail}{i + 1}"
        taken.add(tail)
        out.append((tail, entry["edit"]))
    return out


def _unique_name(parent: Path, base: str, seen: set[str]) -> str:
    """A name free in `parent` and not already claimed in this run."""
    stem, suffix = Path(base).stem, Path(base).suffix
    name, n = base, 1
    while name in seen or (parent / name).exists():
        name = f"{stem}_{n}{suffix}"
        n += 1
    seen.add(name)
    return name


def _one_click_settings() -> ExportSettings:
    """What a download with no dialog writes: a full-size JPEG at 95 with all
    its metadata, under the file size limit Export was last given, since that
    limit is about where the files are going, whichever button sent them."""
    return ExportSettings(max_mb=ExportSettings(**userstate.get_export_settings()).max_mb)


def _bake_photo(ctx: "AppContext", photo: dict[str, Any], rel: str, dst: Path,
                settings: ExportSettings) -> int | None:
    """Write one photo to `dst`: the original copied when it already is the
    export, otherwise rendered, resized and written with its metadata. The
    JPEG quality it was written at, None for a copy or a TIFF; raises
    exporting.TooLarge, nothing written, for a JPEG its size limit cannot
    hold."""
    if _copies_as_is(ctx, photo, rel, settings):
        shutil.copy2(ctx.source_path(rel), dst)
        # Stars and a colour label go into the copy's XMP; only a copy with
        # every tag kept is made at all, so they are kept too.
        if photo.get("rating") or photo.get("label"):
            metadata_mod.mark_jpeg(dst, photo.get("rating") or 0, photo.get("label"))
        return None
    return _bake_rendered(ctx, photo, rel, dst, settings)


def _bake_rendered(ctx: "AppContext", photo: dict[str, Any], rel: str,
                   dst: Path | BinaryIO, settings: ExportSettings) -> int | None:
    """Render one photo and write it to `dst`, a path or an open buffer, and
    return the JPEG quality it went out at (None for a TIFF)."""
    edit = ctx.developed(rel, photo.get("edit"))
    out = editing.render_bands(ctx.decode_full(rel, edit), edit, **_render_inputs(ctx, rel, edit))
    out = exporting.resize(out, settings.long_edge)
    src_path, is_raw = _metadata_source(ctx, photo, rel)
    src_exif, icc = metadata_mod.read_source(src_path, is_raw)
    keep = settings.metadata != "none"
    rating, label = (photo.get("rating") or 0, photo.get("label")) if keep else (0, None)
    exif = metadata_mod.build_exif(
        src_exif, size=(out.shape[1], out.shape[0]),
        captured_at=ctx.photo_meta(rel).get("captured_at") or "",
        mode=settings.metadata, srgb=is_raw, rating=rating, lens=ctx.photo_meta(rel)["lens"])
    xmp = metadata_mod.build_xmp(rating, label)
    if settings.format == "jpeg" and settings.max_mb is not None:
        return exporting.write_within(out, dst, quality=settings.quality,
                                      max_bytes=int(settings.max_mb * exporting.MB),
                                      exif=exif, icc=icc, xmp=xmp)
    exporting.write(out, dst, fmt=settings.format, quality=settings.quality,
                    exif=exif, icc=icc, xmp=xmp)
    return settings.quality if settings.format == "jpeg" else None


def _export_picks_to(ctx: "AppContext", picks: list[dict[str, Any]], target: Path,
                     mode: str, settings: ExportSettings) -> dict[str, Any]:
    """Write `picks` under `target` in one of the three layouts. Runs on the
    export thread; progress and cancellation go through ctx.export_state."""
    state = ctx.export_state
    people = ctx.data.get("people", []) or []
    people_by_id = {p["id"]: p for p in people}
    excluded_ids = {p["id"] for p in people if p.get("excluded")}
    # Per-target-dir filename uniquifier (used in flat & by_person modes).
    used_names: dict[Path, set[str]] = {}

    def unique_in(parent: Path, base: str) -> str:
        return _unique_name(parent, base, used_names.setdefault(parent, set()))

    width = exporting.seq_width(len(picks))
    copied: list[str] = []
    skipped: list[str] = []
    versions = 0
    per_combo: dict[str, int] = {}
    # The size limit's work: files it brought below the chosen quality (and
    # the lowest it went to), and the ones it could not hold at any quality,
    # left out and named, as Lightroom does, for a smaller long edge to fit.
    lowered: list[int] = []
    too_large: list[str] = []

    def bake(item: dict[str, Any], to: Path, name: str) -> bool:
        try:
            q = _bake_photo(ctx, item, rel, to, settings)
        except exporting.TooLarge:
            too_large.append(name)
            return False
        if q is not None and q < settings.quality:
            lowered.append(q)
        return True

    for seq, photo in enumerate(picks, start=1):
        if state["cancel"]:
            break
        rel = photo["rel_path"]
        state["idx"], state["current"] = seq - 1, rel
        src = ctx.source_path(rel)
        if not src.is_file():
            skipped.append(rel)
            continue
        stem = _templated_stem(ctx, photo, rel, settings, seq, width)
        out_name = _baked_name(ctx, photo, rel, settings, stem)
        if mode == "by_person":
            relevant_pids: list[str] = []
            seen: set[str] = set()
            for face in photo.get("faces") or []:
                pid = face.get("person_id")
                if not pid or pid in excluded_ids or pid in seen:
                    continue
                if pid not in people_by_id:
                    continue
                seen.add(pid)
                relevant_pids.append(pid)
            if not relevant_pids:
                combo_label = "Others"
            else:
                relevant_pids.sort(key=lambda pid: (
                    people_by_id[pid].get("priority", 999), pid
                ))
                combo_label = " & ".join(
                    _sanitize_segment(people_by_id[pid].get("label", pid))
                    for pid in relevant_pids
                )
            combo_dir = target / _sanitize_segment(combo_label)
            combo_dir.mkdir(parents=True, exist_ok=True)
            dst = combo_dir / unique_in(combo_dir, out_name)
        elif mode == "flat":
            dst = target / unique_in(target, out_name)
        else:  # "folder"
            dst = (target / rel).parent / out_name
            dst.parent.mkdir(parents=True, exist_ok=True)
            used_names.setdefault(dst.parent, set()).add(out_name)
        if not bake(photo, dst, rel):
            state["idx"] = seq
            continue
        if mode == "by_person":
            per_combo[combo_label] = per_combo.get(combo_label, 0) + 1
        # The versions go beside the photo, whichever folder it went to, and
        # never over a file: a slot's name is the user's to choose.
        for tail, edit in _export_versions(photo) if settings.versions else []:
            version = {**photo, "edit": edit}
            name = _baked_name(ctx, version, rel, settings, f"{stem}_{tail}")
            if bake(version, dst.parent / unique_in(dst.parent, name), f"{rel} ({tail})"):
                versions += 1
        copied.append(rel)
        state["idx"] = seq
    return {
        "target_dir": str(target),
        "copied": len(copied),
        "versions": versions,
        "skipped": len(skipped),
        "missing": skipped,
        "cancelled": bool(state["cancel"]),
        "mode": mode,
        "per_combo": per_combo,
        "max_mb": settings.max_mb if settings.format == "jpeg" else None,
        "lowered": len(lowered),
        "lowest_quality": min(lowered) if lowered else None,
        "too_large": too_large,
    }


def _small_copy(ctx: "AppContext", photo: dict[str, Any], rel: str, files: list[Path],
                long_edge: int, permanent: bool) -> dict[str, Any]:
    """Replace one photo's originals with a small JPEG of it (originals.py).

    A JPEG photo's copy takes the JPEG's name, so the photo stays where it is;
    a RAW photo's takes its camera JPEG's name, or the RAW's own with .jpg in
    the JPEG folder, and the photo is then that JPEG (returned for the caller
    to move it to). An HDR result keeps its merged file, the project's own,
    and each frame of its bracket is made small. Returns the copies written;
    the copy's size, for `originals.scale_geometry` (None for an HDR result,
    whose stored frame is the merged one); and for a RAW photo the JPEG it now
    is."""
    assert ctx.jpeg_root is not None
    if photo.get("type") == "hdr":
        for f in files:
            rgb, exif, icc = originals_mod.read_small(f, long_edge)
            originals_mod.write_small(rgb, originals_mod.staged(f), src_exif=exif, icc=icc,
                                      captured_at="", from_raw=False)
            originals_mod.put_in_place(originals_mod.staged(f), [f], f, permanent=permanent)
        return {"copies": files, "size": None, "moved_to": None}
    captured = ctx.photo_meta(rel).get("captured_at") or ""
    if photo.get("type") == "raw":
        raw_file = ctx.source_path(rel)
        partner = next((f for f in files if f != raw_file), None)
        dst = partner or ctx.jpeg_root / Path(rel).with_suffix(".jpg")
        if partner is None and dst.exists():
            raise FileExistsError(f"{dst} is there already and is not this photo's")
        # As the app shows it, its lens undone unless its edit says not to: a JPEG has
        # no lens data, and an edit's crop, masks and heals are places on that frame.
        rgb = ctx.apply_optics(rel, ctx._decode_scaled(rel, long_edge, quick=True),
                               editing.before(ctx.developed(rel, photo.get("edit"))))
        src_exif, icc = metadata_mod.read_source(raw_file, True)
        from_raw = True
    else:
        dst = ctx.source_path(rel)
        rgb, src_exif, icc = originals_mod.read_small(dst, long_edge)
        from_raw = False
    size = (rgb.shape[1], rgb.shape[0])
    # Checked before anything goes: a copy that is not the scored frame would
    # leave the photo's face boxes nowhere near the faces.
    originals_mod.check_shape(photo, size)
    staged = originals_mod.staged(dst)
    originals_mod.write_small(rgb, staged, src_exif=src_exif, icc=icc,
                              captured_at=captured, from_raw=from_raw, lens=ctx.photo_meta(rel)["lens"])
    originals_mod.put_in_place(staged, files, dst, permanent=permanent)
    return {"copies": [dst], "size": size, "moved_to": dst if photo.get("type") == "raw" else None}


def _delete_originals(ctx: "AppContext", payload: DeleteOriginalsPayload) -> dict[str, Any]:
    """Delete the originals of `payload.rel_paths`, then bring the project in
    line: the photos dropped, or pointed at their small copies. Runs on its own
    thread; progress and cancellation go through ctx.originals_state, and a
    photo that fails is left as it is and reported, the rest carry on."""
    state = ctx.originals_state
    assert ctx.db_path is not None and ctx.jpeg_root is not None
    photos = [ctx.photo_index[r] for r in payload.rel_paths if r in ctx.photo_index]
    files = shot_files(ctx.data, ctx.db_path, ctx.project_dir, photos)
    done: list[str] = []
    failed: list[dict[str, str]] = []
    sizes: dict[str, tuple[int, int]] = {}
    moves: list[dict[str, str]] = []
    freed = 0
    for i, photo in enumerate(photos):
        if state["cancel"]:
            break
        rel = photo["rel_path"]
        state["idx"], state["current"] = i, rel
        fs = files[rel]
        if not fs:
            failed.append({"rel": rel, "error": "its original is not on disk"})
            continue
        permanent = not all(originals_mod.has_trash(f) for f in fs)
        if permanent and not payload.permanent_ok:
            failed.append({"rel": rel, "error": "it is on a drive with no Trash"})
            continue
        before = sum(f.stat().st_size for f in fs)
        try:
            if payload.mode == "trash":
                for f in fs:
                    originals_mod.discard(f, permanent=permanent)
                freed += before
            else:
                made = _small_copy(ctx, photo, rel, fs, payload.long_edge, permanent)
                if made["size"] is not None:
                    sizes[rel] = made["size"]
                if made["moved_to"] is not None:
                    moves.append({"rel": rel, "new_rel": str(made["moved_to"].relative_to(ctx.jpeg_root))})
                freed += before - sum(f.stat().st_size for f in made["copies"])
        except OSError as exc:
            # One photo's files: a share that refused the move, a file another
            # program holds open. The others go on.
            failed.append({"rel": rel, "error": f"{type(exc).__name__}: {exc}"})
            continue
        done.append(rel)
    state["idx"] = len(done) + len(failed)

    with ctx.save_lock:
        if payload.mode == "trash":
            drop_photos(ctx.data, set(done))
        else:
            by_rel = {p["rel_path"]: p for p in ctx.data["photos"]}
            for rel, size in sizes.items():
                originals_mod.scale_geometry(by_rel[rel], size)
            if moves:
                follow_moves(ctx.data, moves, {}, ctx.db_path, ctx.project_dir)
                for mv in moves:
                    p = next(q for q in ctx.data["photos"] if q["rel_path"] == mv["new_rel"])
                    # A JPEG photo has none of these: it is read from the JPEG
                    # root, and is the size of its file.
                    p.pop("type", None)
                    p.pop("src", None)
                    p.pop("full_size", None)
        db.save(ctx.db_path, ctx.data)
        ctx.reload_data()
    return {"done": len(done), "failed": failed, "freed": freed, "mode": payload.mode,
            "cancelled": bool(state["cancel"])}


def _render_roi(ctx: "AppContext", payload: EditPreviewPayload) -> np.ndarray:
    """Grade one window of a photo at full resolution — the editor's 1:1 view.

    The grade happens in the *original* frame's coordinates, because that is
    where masks live: the window is mapped back through the geometry to find
    which original pixels can reach it, that patch is graded, and only then is it
    straightened and cropped into place. Grading the cropped frame instead would
    put every mask somewhere else the moment a crop was set.

    The patch is taken with a margin that is dropped on the way out, because blur
    and bloom pull in neighbouring pixels and the tilt needs somewhere to sample
    from; without it every pan step would show a seam at its edge.
    """
    edit = payload.edit
    if payload.skip_crop:                    # the crop tool shows the frame whole
        edit = {**editing.normalize(edit), "crop": None}

    layers = ctx.full_layers(payload.rel_path, edit)
    fh, fw = layers[0][0].shape[:2]
    _, (ow, oh) = editing.geometry_matrix(fw, fh, edit)

    x0, y0, rw, rh = (float(v) for v in payload.roi)
    rw = min(max(rw, 1e-3), 1.0)
    rh = min(max(rh, 1e-3), 1.0)
    x0 = min(max(x0, 0.0), 1.0 - rw)
    y0 = min(max(y0, 0.0), 1.0 - rh)
    window = (int(round(x0 * ow)), int(round(y0 * oh)),
              max(1, int(round(rw * ow))), max(1, int(round(rh * oh))))

    # As much surrounding pixel data as this edit reaches for, plus a couple of
    # pixels for the straighten to interpolate against.
    inputs = _render_inputs(ctx, payload.rel_path, edit)
    pad = int(round(editing.effect_padding(edit, max(fw, fh), inputs["faces"]))) + 2
    box = editing.geometry_source_box(fw, fh, edit, window, pad)
    bx, by, bw, bh = box
    graded = editing.render(
        srgb_mod.mix([(a[by:by + bh, bx:bx + bw], w) for a, w in layers]), edit,
        roi=(bx / fw, by / fh, bw / fw, bh / fh),
        with_watermark=False,     # placed below, against the cropped frame
        geometry=False,           # this is a patch of the original, not a frame
        optics=False,             # ...already corrected, as a whole, above
        **inputs)
    out = editing.geometry_window(graded, box, fw, fh, edit, window)

    stamp = editing.normalize(edit)["watermark"]
    if stamp is not None:
        out = watermark_mod.render(
            out, stamp, ctx.photo_meta(payload.rel_path),
            (window[0] / ow, window[1] / oh, window[2] / ow, window[3] / oh))

    # Only ever downscale: upscaling would defeat the point of a 1:1 view.
    target = min(payload.out_w or out.shape[1], EDIT_ZOOM_MAX_OUT, out.shape[1])
    if payload.max_edge:                     # draft frame during a drag
        target = min(target, payload.max_edge)
    if target < out.shape[1]:
        scale = target / out.shape[1]
        out = cv2.resize(out, (target, max(1, int(round(out.shape[0] * scale)))),
                         interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(out)


def _photo_wire(photo: dict[str, Any]) -> dict[str, Any]:
    """A photo as the client needs it, plus `geom` when the frame has been
    straightened or cropped: the output size and where a point of the *original*
    frame lands in it.

    Detection boxes are stored against the original frame, because that is what
    the detector saw. Without this the client could only either draw them in the
    wrong place on a cropped thumbnail or not draw them at all — and a car that
    is plainly in the picture but has no box looks like the detector missed it.
    """
    edit = photo.get("edit")
    if not edit or editing.geometry_is_neutral(edit):
        return photo
    w, h = int(photo.get("width") or 0), int(photo.get("height") or 0)
    if not (w and h):
        return photo
    ow, oh = editing.geometry_size(w, h, edit)
    return {**photo, "geom": {"w": ow, "h": oh,
                              "xform": editing.geometry_norm_matrix(w, h, edit)}}


def _lut_tables(ctx: "AppContext", edit: dict[str, Any] | None) -> dict[str, Any] | None:
    """The tables an edit's looks name, the photo's and its layers', for
    `editing.render`: the project's own copy first, then the look library.
    None when the edit has no look."""
    e = edit or {}
    refs = [editing.normalize_lut_ref(e.get("lut"))]
    refs += [editing.normalize_lut_ref((m.get("adj") or {}).get("lut")) for m in e.get("masks") or []]
    out: dict[str, Any] = {}
    for ref in refs:
        if ref is None or ref["key"] in out:
            continue
        table = (ctx.data.get("luts") or {}).get(ref["key"]) or userstate.load_lut(ref["key"])
        if table is None:
            raise HTTPException(
                status_code=400,
                detail=f"the look '{ref['name'] or ref['key']}' is in neither this project nor the look library")
        out[ref["key"]] = table
    return out or None


def _keep_lut(ctx: "AppContext", edit: dict[str, Any] | None) -> None:
    """Copy the look an edit names into the project, so the project renders
    without the library: after it is cleared, or on another machine."""
    tables = _lut_tables(ctx, edit)
    if tables:
        ctx.data.setdefault("luts", {}).update(tables)


def _keep_own(edit: dict[str, Any], own: dict[str, Any] | None) -> dict[str, Any]:
    """`edit` (normalized) going onto a photo whose edit is `own`, with what
    belongs to the photo it came from taken out and the target's own kept:
    its AI heals (a fill is one photo's pixels; on another it would paste a
    piece of the wrong picture) and its faces' own portrait settings (tied to
    where that photo's faces are). Replacing a photo's grade should not throw
    away work made for that photo."""
    mine = editing.normalize(own)
    ops = list((healing_mod.without_fills(edit["healing"]) or {}).get("ops", []))
    ops += [op for op in (healing_mod.normalize(mine["healing"]) or {"ops": []})["ops"]
            if op["method"] == healing_mod.AI_METHOD]
    panel = portrait_mod.without_faces(edit["portrait"]) or {}
    faces = (mine["portrait"] or {}).get("faces")
    return {**edit, "healing": healing_mod.normalize({"ops": ops}),
            "portrait": portrait_mod.normalize({**panel, **({"faces": faces} if faces else {})})}


def _apply_edit_to_photo(photo: dict[str, Any], edit: dict[str, Any] | None) -> None:
    """Store a normalized edit on a photo dict, or drop it when there is nothing
    in it, so unedited photos stay small in the db. A mask with no effect yet is
    kept (see `editing.is_empty`); its thumbnail stays the plain one all the
    same, since `edit_hash` goes by the pixels."""
    norm = editing.normalize(edit)
    if photo.get("type") != "raw":
        norm["ai_denoise"] = 0      # a preset or a paste brings it; there is no RAW for it to work on
    if editing.is_empty(norm):
        photo.pop("edit", None)
        photo.pop("edited_at", None)
    else:
        photo["edit"] = norm
        photo["edited_at"] = datetime.now().isoformat()


def _write_slot(photo: dict[str, Any], slot: int,
                entry: dict[str, Any] | None) -> list[Any]:
    """Set one of a photo's edit slots and return the rack, storing it on the
    photo (or dropping the key when nothing is left in it).

    Two details the endpoint should not have to think about. The rack is padded
    and cut to `EDIT_SLOTS`, so a photo stashed under a different cap loads
    instead of raising and keeps whatever still fits. And an all-empty rack is
    removed rather than written as six nulls, which keeps an untouched photo
    exactly as small in `picks.json` as it was before slots existed.
    """
    assert 0 <= slot < EDIT_SLOTS, f"slot out of range: {slot}"
    rack = (list(photo.get("edit_slots") or []) + [None] * EDIT_SLOTS)[:EDIT_SLOTS]
    rack[slot] = entry
    if any(e is not None for e in rack):
        photo["edit_slots"] = rack
    else:
        photo.pop("edit_slots", None)
    return photo.get("edit_slots") or []


def _thumb_source(ctx: "AppContext", rel_path: str, photo: dict[str, Any] | None) -> Path:
    """The file a thumbnail is generated from. A RAW photo uses its cached
    preview JPEG (PIL can't open a RAW); everything else uses its source file.
    The cache is keyed by rel_path — the exact identity scorer.ensure_cache used.

    Normally the scan has already written it. Building it here as well covers a
    project scored by an older build, whose cached previews are the camera's
    rendering rather than this one's, and means a RAW never falls through to a
    file PIL would refuse to open. The lock is because the grid asks for a
    dozen tiles at once and a RAW decode is not something to do twelve times."""
    if photo is not None and photo.get("type") == "raw" and ctx.raw_cache_root is not None:
        cached = raw.raw_cache_path(ctx.raw_cache_root, rel_path)
        src = ctx.source_path(rel_path)
        # The photo volume being absent is a state this app expects — it is what
        # relinking exists for — and a project on a detached drive stays
        # browsable off its cached previews alone. Only rebuild when the RAW is
        # actually there to be read.
        if not src.is_file() or raw.cache_is_fresh(src, ctx.raw_cache_root, rel_path):
            return cached
        with _cache_lock(cached):
            return raw.ensure_cache(src, ctx.raw_cache_root, rel_path)
    return ctx.source_path(rel_path)


# Derived-image caches (thumbs, face crops, peaking overlays) are written by
# whichever request needs them first, and several requests for the same photo
# arrive together — the grid asks for /thumb and /peak at the same moment, and
# both build the thumbnail. Writing straight to the served path meant a reader
# could be streaming a file that a writer had just truncated, which surfaced as
# "Response content shorter than Content-Length" and a broken tile.
#
# Two guards: build into a temp file and rename it into place (readers only ever
# see a complete file), and serialize builders for the same path so the work is
# not done twice.
#
# Every file has a lock of its own. A tile's builder holds the tile's while it has
# the light past white of the RAW made, under another: with a few locks shared by
# all files, now and then the two were the same one, and the builder waited for
# itself for good. A lock is kept as long as somebody holds it or waits for it.
_CACHE_LOCKS: "weakref.WeakValueDictionary[str, threading.Lock]" = weakref.WeakValueDictionary()
_CACHE_LOCKS_GUARD = threading.Lock()


def _cache_lock(key: Path) -> threading.Lock:
    with _CACHE_LOCKS_GUARD:
        return _CACHE_LOCKS.setdefault(str(key), threading.Lock())


def _cached_image(path: Path, media_type: str) -> Response:
    """A file from the app's own caches (thumbnail, focus peaks, face and
    subject crops), read whole and sent.

    FileResponse keeps the file open while it streams, and on Windows a file
    that is open cannot be replaced, nor opened while it is being replaced:
    the grid asks for a thumbnail and its focus peaks at the same instant, one
    request rebuilds what the other is sending, and either side failed with
    PermissionError. Reading it in one go with `fsutil`'s retry takes the file
    out of that race; these files are tens of kilobytes. Last-Modified and ETag
    are kept as FileResponse sent them, since the browser's caching of grid
    tiles relies on them.
    """
    data, mtime = fsutil.read_stamped(path)
    etag = hashlib.md5(f"{mtime}-{len(data)}".encode(), usedforsecurity=False).hexdigest()
    return Response(content=data, media_type=media_type, headers={
        "last-modified": formatdate(mtime, usegmt=True), "etag": f'"{etag}"'})


@contextmanager
def _atomic_write(dst: Path) -> "Iterator[Path]":
    """Yield a temp path next to `dst`; rename it over `dst` on clean exit."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{threading.get_ident()}.tmp{dst.suffix}"
    try:
        yield tmp
        fsutil.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def _thumb_name(photo: dict[str, Any], watermark: bool = True) -> str:
    """What a photo's thumbnail is filed under: its path, and what was done to it.

    A non-neutral edit gets its own cache file (…​.<hash>.<ver>.jpg) so changing an
    edit invalidates automatically. An unedited photo keeps the plain name and
    needs no version, having nothing baked into it, except a RAW, which has its
    lens undone all the same.

    `watermark=False` is for focus peaking, which reads a thumb: the text of a
    signature has edges as crisp as anything in the frame and would be reported as
    in focus. A photo with one gets a second cache entry for that."""
    edit = photo.get("edit")
    done = editing.edit_hash(edit) or ("raw" if photo.get("type") == "raw" else "")
    if not done:
        return photo["rel_path"]
    bare = not watermark and editing.normalize(edit)["watermark"] is not None
    return f"{photo['rel_path']}.{done}.{THUMB_VERSION}{'-nw' if bare else ''}.jpg"


# In the name of a thumbnail made while its RAW was not there: from the cached
# preview alone, without the lens correction and the light past white that are in
# the RAW. Its proper one is made once the RAW is back.
_AWAY = ".away.jpg"
# And of one made while a model its edit needs was not: without what that would have
# made (`AppContext.without_missing`).
_WITHOUT = ".without.jpg"


def _thumb_of(ctx: "AppContext", photo: dict[str, Any], src: Path, watermark: bool = True) -> Path:
    """A photo's thumbnail as its edit leaves it, made from `src` (`_thumb_source`)
    if it is not there."""
    assert ctx.thumbs_root is not None
    rel, name = photo["rel_path"], _thumb_name(photo, watermark)
    is_raw = photo.get("type") == "raw"
    if name == rel:
        return _ensure_thumb(src, ctx.thumbs_root, name)
    if is_raw and not ctx.source_path(rel).is_file():
        if (ctx.thumbs_root / name).is_file():
            return ctx.thumbs_root / name
        name += _AWAY
    asked = ctx.developed(rel, photo.get("edit"))
    edit = ctx.without_missing(asked)
    if edit is not asked:
        name += _WITHOUT

    def render(small: np.ndarray) -> np.ndarray:
        # Watermark included: it is part of how the photo will look, and the grid
        # is where you decide whether it works. It scales with the frame, so a tile
        # shows it at the proportion it will print.
        return editing.render(ctx.thumb_frame(rel, edit, small), edit, with_watermark=watermark,
                              **_render_inputs(ctx, rel, edit))
    out = _ensure_thumb(src, ctx.thumbs_root, name, render)
    if is_raw:
        # The one from before RAWs had their lens undone, now in nobody's way but the disk's.
        fsutil.retry_busy(lambda: (ctx.thumbs_root / rel).unlink(missing_ok=True))
    return out


def _ensure_thumb(src: Path, thumbs_root: Path, name: str,
                  render: Callable[[np.ndarray], np.ndarray] | None = None) -> Path:
    """The cached thumbnail `name`, made from `src` if there is none newer: shrunk,
    and then what `render` makes of that. `render` is called only then, as most calls
    here return a cached file, and segmenting a photo to build a thumbnail that
    already exists would be pure waste."""
    dst = thumbs_root / name

    def fresh() -> bool:
        if not (dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime):
            return False
        # Invalidate cached thumbs whose long edge is smaller than the current
        # target (picks up THUMB_LONG_EDGE bumps without manual cache wipe).
        try:
            with Image.open(dst) as old:
                return max(old.width, old.height) >= THUMB_LONG_EDGE - 4
        except Exception:
            return False

    if fresh():
        return dst
    with _cache_lock(dst):
        if fresh():
            return dst    # another request built it while we waited
        with Image.open(src) as img:
            # A JPEG is decoded at the smallest DCT scale that still covers the
            # thumbnail (1/4 of a 33 MP frame), asked for in the thumbnail's own
            # shape: a square box lets the short side cap it at 1/2. 190 -> 125
            # ms; the rest is entropy decoding, which no scale avoids. Within 1
            # level of a full decode on average, 5 on the 99th percentile.
            w, h = img.size
            img.draft("RGB", (THUMB_LONG_EDGE, max(1, round(THUMB_LONG_EDGE * h / w))) if w >= h
                      else (max(1, round(THUMB_LONG_EDGE * w / h)), THUMB_LONG_EDGE))
            img = ImageOps.exif_transpose(img)
            img.thumbnail((THUMB_LONG_EDGE, THUMB_LONG_EDGE), Image.Resampling.LANCZOS)
            img = img.convert("RGB")
            if render:  # grade the downscaled thumb (cheap) so the grid shows the edit
                img = Image.fromarray(render(np.asarray(img)))
            with _atomic_write(dst) as tmp:
                img.save(tmp, "JPEG", quality=THUMB_QUALITY, optimize=True)
    return dst


# Saving an edit is followed, almost always, by the grid asking for that tile.
# Building it here means the tile is already on disk under the project's thumbs
# directory by the time the request lands, instead of the old thumbnail sitting
# there through a render. One worker, so a bulk edit over 500 photos queues
# instead of putting 500 decodes in flight; `_ensure_thumb`'s own lock means a
# request that overtakes the prebuild waits for it rather than repeating it.
_PREBUILD = ThreadPoolExecutor(max_workers=1, thread_name_prefix="thumb-prebuild")


def _build_thumb_for(ctx: "AppContext", rel_path: str, photo: dict[str, Any]) -> None:
    _thumb_of(ctx, photo, _thumb_source(ctx, rel_path, photo))


def _report(fut: "Future[None]") -> None:
    # An executor keeps a worker's exception inside the Future, where it
    # would be lost. Nothing here can be recovered from, so print the trace
    # and let the request path hit the same failure out loud.
    exc = fut.exception()
    if exc is not None:
        traceback.print_exception(type(exc), exc, exc.__traceback__)


def _prebuild_thumbs(ctx: "AppContext", rel_paths: "list[str]") -> None:
    if not ctx.ahead:
        return

    def build() -> None:
        for rel_path in rel_paths:
            photo = ctx.photo_index.get(rel_path)
            if photo is None or ctx.thumbs_root is None:
                continue
            _build_thumb_for(ctx, rel_path, photo)

    _PREBUILD.submit(build).add_done_callback(_report)


# A project just opened has its thumbnails made ahead of the grid asking, in
# scene order: a fresh 33 MP shoot showed black tiles while each one took an
# eighth of a second. Three workers; a request for a tile they are building
# waits on `_ensure_thumb`'s lock instead of repeating it, and one they have
# not reached is simply built by the request. Opening another project ends
# the round: every queued photo checks it is still the project's.
_WARM = ThreadPoolExecutor(max_workers=3, thread_name_prefix="thumb-warm")
_warm_round = [0]


def _warm_thumbs(ctx: "AppContext") -> None:
    _warm_round[0] += 1
    round_, thumbs_root = _warm_round[0], ctx.thumbs_root
    photos = sorted(ctx.data["photos"], key=lambda p: (str(p.get("scene") or ""), p["rel_path"]))

    def one(photo: dict[str, Any]) -> None:
        if _warm_round[0] != round_ or ctx.thumbs_root != thumbs_root:
            return
        _build_thumb_for(ctx, photo["rel_path"], photo)

    for photo in photos:
        _WARM.submit(one, photo).add_done_callback(_report)


def _faces_frame(ctx: "AppContext", photo: dict[str, Any]) -> tuple[np.ndarray, float]:
    """A photo as its faces' boxes were found on it, a RAW's cached preview or the
    photo's own JPEG read small, and what to multiply a box by to be in its pixels."""
    edge = facemesh.READ_EDGE
    with Image.open(_thumb_source(ctx, photo["rel_path"], photo)) as im:
        im.draft("RGB", (edge, edge))    # a no-op for anything but JPEG
        frame = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    return frame, frame.shape[1] / photo["width"]


def _eyes_of(ctx: "AppContext", photo: dict[str, Any]) -> list[dict[str, Any] | None]:
    """What `facemesh.look` says of each face in a photo."""
    frame, k = _faces_frame(ctx, photo)
    return facemesh.look(frame, [[v * k for v in f["bbox_xywh"]] for f in photo["faces"]])


# Photos between saves while the eyes are read, so that a project closed half way
# keeps most of it.
_EYES_SAVE_EVERY = 200


def _read_eyes(ctx: "AppContext") -> None:
    """Look at the eyes of every face that has not been looked at (`face["eyes"]`),
    on the workers that make a project's tiles, behind them: about 20 ms a photo.

    It is called whenever the photos are loaded, so it covers a project scored
    before this was here, a re-score and new photos the same way. It ends by itself
    when the photos it was reading are no longer the project's. A photo whose file
    is not there is left for another time."""
    if not ctx.reads_eyes or not ctx.is_loaded():
        return
    data, state = ctx.data, ctx._fresh_eyes_state()

    def unread(photo: dict[str, Any]) -> bool:
        return any("eyes" not in f for f in photo.get("faces") or [])

    todo = [p for p in data["photos"] if unread(p)]
    ctx.eyes_state = state
    if not todo:
        return
    state.update(running=True, total=len(todo))
    shut = [False]

    def one(photo: dict[str, Any]) -> None:
        if ctx.data is not data or not unread(photo) or not _thumb_source(ctx, photo["rel_path"], photo).is_file():
            return
        found = _eyes_of(ctx, photo)
        with ctx.save_lock:
            for face, eyes in zip(photo["faces"], found, strict=True):
                face["eyes"] = eyes
        shut[0] = shut[0] or any(e and e["shut"] for e in found)

    def done(fut: "Future[None]") -> None:
        _report(fut)
        with ctx.save_lock:
            state["idx"] += 1
            last = state["idx"] == state["total"]
            try:
                if ctx.data is data and (last or state["idx"] % _EYES_SAVE_EVERY == 0):
                    db.save(ctx.db_path, data)
                if last and ctx.data is data and shut[0]:
                    ctx.outside_rev += 1      # there is something for the window to show
            finally:
                state["running"] = not last and ctx.data is data     # over once it is saved

    def begin() -> None:
        if not facemesh.is_ready():
            ctx.downloads.run_now(facemesh.PACK)
        for photo in todo:
            _WARM.submit(one, photo).add_done_callback(done)

    def begun(fut: "Future[None]") -> None:
        _report(fut)
        if fut.exception() is not None:
            state["running"] = False

    _WARM.submit(begin).add_done_callback(begun)


# ----- eyes from another frame --------------------------------------------
#
# `openeyes` does the work; here are the photos it could be given. The same person
# in another photo is looked for by the project's people, nearest in time first, a
# batch at a time until there are enough to choose from.

_EYES_BATCH = 32          # photos read at once: about half a second
_EYES_ENOUGH = 8          # frames that fit, to stop looking at
_EYES_LOOKED = 256        # photos of one person to look at, at the most
_EYES_CROP = (440, 176)   # px of the pictures to choose by


def _same_person(ctx: "AppContext", rel_path: str, idx: int) -> list[tuple[str, int]]:
    """Every other photo with the person of one face in it, and which face that is
    there: by the people the project's faces were put into, and by the faces
    themselves for one that is in no group.

    Nobody is in a photo twice. Where a group of lookalikes was taken for one person,
    the faces of the two photos are paired off, the most alike first, and the one left
    for this face is the one."""
    faces = ctx.photo_index[rel_path]["faces"]
    pid, at = faces[idx].get("person_id"), faces[idx].get("embedding_idx")
    others = {p["rel_path"]: p.get("faces") or [] for p in ctx.data["photos"] if p["rel_path"] != rel_path}
    if pid:
        mine = [i for i, f in enumerate(faces) if f.get("person_id") == pid]
        theirs = {rel: [j for j, f in enumerate(ff) if f.get("person_id") == pid] for rel, ff in others.items()}
        if len(mine) == 1 and all(len(js) < 2 for js in theirs.values()):
            return [(rel, js[0]) for rel, js in theirs.items() if js]
    rows = np.load(embeddings_path(ctx.db_path))
    if not pid:
        if at is None or at >= len(rows):
            return []
        mine = [idx]
        theirs = {rel: [j for j, f in enumerate(ff) if f.get("embedding_idx") is not None and f["embedding_idx"] < len(rows)
                        and cluster.alike(rows[at], rows[f["embedding_idx"]])] for rel, ff in others.items()}
    out = []
    for rel, js in theirs.items():
        pairs = sorted((cluster.distance(rows[faces[i]["embedding_idx"]], rows[others[rel][j]["embedding_idx"]]), i, j)
                       for i in mine for j in js)
        left, right = set(mine), set(js)
        for _, i, j in pairs:
            if i in left and j in right:
                left.discard(i)
                right.discard(j)
                if i == idx:
                    out.append((rel, j))
    return out


def _project_face(ctx: "AppContext", rel_path: str, edit: dict[str, Any] | None,
                  box: list[float]) -> int | None:
    """Which of the project's faces one found on the corrected frame is, by its box
    there (x, y, w, h in fractions): the one it lies over where it was captured. None
    for a face the project does not have."""
    photo = ctx.photo_index[rel_path]
    centre = editing.captured_at([[box[0] + box[2] / 2, box[1] + box[3] / 2]], ctx.get_decoded_base(rel_path),
                                 ctx.developed(rel_path, edit), ctx.lens_data(rel_path))[0]
    x, y = centre * [photo["width"], photo["height"]]
    over = []
    for j, f in enumerate(photo.get("faces") or []):
        bx, by, bw, bh = f["bbox_xywh"]
        off = max(abs(x - bx - bw / 2) / bw, abs(y - by - bh / 2) / bh)
        if off < 0.5:
            over.append((off, j))
    return min(over)[1] if over else None


def _full_width(photo: dict[str, Any]) -> int:
    """Pixels across a photo's full-resolution frame."""
    return (photo.get("full_size") or [photo["width"]])[0]


def _eyes_picture(frame: np.ndarray, mesh: facemesh.Mesh) -> str:
    """A small level picture of a face's eyes, to choose by, as a data URL."""
    w, h = _EYES_CROP
    a, b = (mesh.points[e["outer"]] for e in facemesh.EYES)
    k = np.linalg.norm(b - a) * 1.5 / w
    c, s = (b - a) / np.linalg.norm(b - a) * k
    m = np.array([[c, -s, 0.0], [s, c, 0.0]])
    m[:, 2] = (a + b) / 2 - m[:, :2] @ [(w - 1) / 2, (h - 1) / 2]
    ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(openeyes.resampled(frame, m, (w, h)), cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 88])
    assert ok, "could not encode the picture of the eyes"
    return "data:image/jpeg;base64," + base64.b64encode(jpeg.tobytes()).decode("ascii")


def _in_full_pixels(mesh: facemesh.Mesh, frame: np.ndarray, photo: dict[str, Any]) -> facemesh.Mesh:
    """A mesh read on a photo's preview, in the pixels of its full-resolution frame,
    so that a face's size in one photo can be held against that in another."""
    k = _full_width(photo) / frame.shape[1]
    return dataclasses.replace(mesh, points=mesh.points * k, depth=mesh.depth * k)


def _frames_with_eyes(ctx: "AppContext", rel_path: str, edit: dict[str, Any] | None, face: int) -> dict[str, Any]:
    """The other photos a face could take its eyes from, best first, each with a
    picture of them, and why there are none when there are none."""
    faces = ctx.faces_for(rel_path, edit)
    if face >= len(faces):
        raise HTTPException(status_code=404, detail="face not found")
    base, photo = ctx.get_corrected_base(rel_path, edit), ctx.photo_index[rel_path]
    fh, fw = base.shape[:2]
    mine = facemesh.read(base, np.multiply(faces[face]["box"], [fw, fh, fw, fh]))
    out = {"image": _eyes_picture(base, mine), "shut": mine.shut, "photos": [], "looked": 0, "why": None}
    known = _project_face(ctx, rel_path, edit, faces[face]["box"])
    if known is None:
        return {**out, "why": "The project does not have this face, so it cannot be looked for in other photos."}
    others = _same_person(ctx, rel_path, known)
    if not others:
        return {**out, "why": "There is no other photo of this person here."}
    here = _in_full_pixels(mine, base, photo)

    def moment(rel: str) -> float:
        when = [ctx.photo_index[r].get("captured_at") for r in (rel_path, rel)]
        if not all(when):
            return math.inf
        return abs((datetime.fromisoformat(when[0]) - datetime.fromisoformat(when[1])).total_seconds())

    def one(other: tuple[str, int]) -> tuple[openeyes.Match | None, dict[str, Any] | None]:
        rel, j = other
        theirs_in = ctx.photo_index[rel]
        eyes = theirs_in["faces"][j].get("eyes")
        # Kept from when the project was read: what is known to be shut is not read again.
        if (eyes and not facemesh.is_open(eyes)) or not _thumb_source(ctx, rel, theirs_in).is_file():
            return None, None
        frame, k = _faces_frame(ctx, theirs_in)
        theirs = facemesh.read(frame, [v * k for v in theirs_in["faces"][j]["bbox_xywh"]])
        if theirs.seen <= facemesh.SEEN or not theirs.open:
            return None, None
        match = openeyes.compare(here, _in_full_pixels(theirs, frame, theirs_in))
        if match.why_not:
            return match, None
        return match, {"rel_path": rel, "face": j, "image": _eyes_picture(frame, theirs),
                       "seconds": None if math.isinf(moment(rel)) else round(moment(rel), 1)}

    others.sort(key=lambda o: (moment(o[0]), o[0]))
    fits: list[tuple[float, dict[str, Any]]] = []
    refused: list[str] = []
    with ThreadPoolExecutor(MATCH_WORKERS) as pool:
        for at in range(0, min(len(others), _EYES_LOOKED), _EYES_BATCH):
            for match, found in pool.map(one, others[at:at + _EYES_BATCH]):
                out["looked"] += 1
                if found is not None:
                    fits.append((match.cost, found))
                elif match is not None:
                    refused.append(match.why_not)
            if len(fits) >= _EYES_ENOUGH:
                break
    fits.sort(key=lambda f: f[0])
    out["photos"] = [f for _, f in fits[:_EYES_ENOUGH * 2]]
    if not fits:
        n = out["looked"]
        out["why"] = (f"None of the {n} other photos of this person fits" if n > 1 else "The other photo of this person does not fit") \
            + (f": {max(set(refused), key=refused.count)}." if refused else ": the eyes are not open enough there.")
    return out


def _open_eyes(ctx: "AppContext", payload: OpenEyesPayload) -> dict[str, Any]:
    """The heal that gives a face the eyes it has in another photo, its patch kept
    beside the project. Made at full resolution, both photos as they are shown."""
    rel, src = payload.rel_path, payload.source
    faces = ctx.faces_for(rel, payload.edit)
    theirs_in = ctx.photo_index[src]
    if payload.face >= len(faces) or payload.source_face >= len(theirs_in.get("faces") or []):
        raise HTTPException(status_code=404, detail="face not found")
    frame = srgb_mod.to_u8(srgb_mod.mix(ctx.full_layers(rel, payload.edit)))
    # The other photo where its faces were found, so without its lens corrections, and
    # denoised as far as this one is.
    plain = {"pv": editing.PROCESS_VERSION, "lens": {"profile": False}}
    if theirs_in.get("type") == "raw":
        plain["ai_denoise"] = editing.normalize(payload.edit)["ai_denoise"]
    other = srgb_mod.to_u8(srgb_mod.mix(ctx.full_layers(src, plain)))
    fh, fw = frame.shape[:2]
    mine = facemesh.read(frame, np.multiply(faces[payload.face]["box"], [fw, fh, fw, fh]))
    k = other.shape[1] / theirs_in["width"]
    theirs = facemesh.read(other, [v * k for v in theirs_in["faces"][payload.source_face]["bbox_xywh"]])
    try:
        patch = openeyes.open_eyes(frame, mine, other, theirs)
    except openeyes.CannotOpen as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    return openeyes.op_for(patch, ctx.keep_fill(patch.rgba, patch.box), src)


def _ensure_face_crop(
    src: Path,
    faces_root: Path,
    rel_path: str,
    bbox_xywh: list[int],
    face_idx: int | str,
    db_path: Path,
    padding: float = FACE_PADDING,
    square: bool = True,
    long_edge: int = FACE_LONG_EDGE,
) -> Path:
    """Cached crop around one bbox. Faces get a square crop (a head is roughly
    square and the padding reads as breathing room); detected objects keep their
    own aspect, since squaring a wide car box would be mostly asphalt. A crop
    at a larger `long_edge` is cached apart from the usual one."""
    tag = "" if long_edge == FACE_LONG_EDGE else f".{long_edge}"
    dst = faces_root / f"{rel_path}.f{face_idx}{tag}.jpg"
    db_mtime = db_path.stat().st_mtime if db_path.exists() else 0
    src_mtime = src.stat().st_mtime

    def fresh() -> bool:
        return dst.exists() and dst.stat().st_mtime >= max(src_mtime, db_mtime)

    if fresh():
        return dst
    x, y, w, h = bbox_xywh
    cx, cy = x + w / 2, y + h / 2
    if square:
        half_w = half_h = max(w, h) * padding
    else:
        half_w, half_h = w / 2 * (1 + padding), h / 2 * (1 + padding)
    with Image.open(src) as img:
        img = ImageOps.exif_transpose(img)
        crop_box = (
            max(0, int(cx - half_w)),
            max(0, int(cy - half_h)),
            min(img.width, int(cx + half_w)),
            min(img.height, int(cy + half_h)),
        )
        crop = img.crop(crop_box)
        crop.thumbnail((long_edge, long_edge), Image.Resampling.LANCZOS)
        crop = crop.convert("RGB")
    with _cache_lock(dst):
        if fresh():
            return dst
        with _atomic_write(dst) as tmp:
            crop.save(tmp, "JPEG", quality=FACE_QUALITY, optimize=True)
    return dst


def _scan_sources(
    jpeg_root: Path,
    raw_root: Path,
    photo_root: Path,
    exclude_dirs: set[Path] | None = None,
) -> dict[str, str | None]:
    """Identities of all on-disk sources (for change detection), each mapped to
    its top-level folder: supported images under jpeg_root by their
    jpeg-relative path, plus RAW files under raw_root tagged
    `raw::<photo-root-relative path>`. Matches scorer.source_folders."""
    excl = exclude_dirs or ()
    found: dict[str, str | None] = {}
    for img in walk_files(jpeg_root, excl):
        if _is_supported(img):
            rel = str(img.relative_to(jpeg_root))
            found[rel] = top_folder(rel)
    if raw_root.is_dir():
        for f in walk_files(raw_root, excl):
            if raw.is_raw(f):
                found["raw::" + str(f.relative_to(photo_root))] = top_folder(str(f.relative_to(raw_root)))
    return found


def _summarize_other_files(
    jpeg_root: Path,
    exclude_dirs: set[Path] | None = None,
    limit: int = 4,
) -> str:
    """Sample non-image extensions found under jpeg_root for a helpful error msg."""
    counts: dict[str, int] = {}
    for p in walk_files(jpeg_root, exclude_dirs or ()):
        ext = p.suffix.lower()
        if ext in SUPPORTED_EXTS or p.name.startswith("._"):
            continue
        counts[ext or "(no-ext)"] = counts.get(ext or "(no-ext)", 0) + 1
    if not counts:
        return "folder is empty or contains only hidden files"
    top = sorted(counts.items(), key=lambda kv: -kv[1])[:limit]
    return "found only " + ", ".join(f"{n} {ext}" for ext, n in top)


_BROWSE_PROMPTS = {
    "photos": "Select the folder with your photos",
    "workspace": "Select a folder to keep your projects in",
    "project": "Select a project folder",
    "relink": "Select the new location of the photos",
    "export": "Select a folder to copy the picks into",
    "find": "Select a folder or drive to look for projects in",
}


def _native_pick_folder(initial: str | None = None, purpose: str = "photos") -> dict[str, Any]:
    """Open a native folder dialog. Returns {path, cancelled, error}.
    macOS uses AppleScript (`osascript`); other platforms fall back to Tk."""
    prompt = _BROWSE_PROMPTS[purpose]
    if platform.system() == "Darwin":
        # `Finder activate` brings the choose-folder dialog to the foreground
        # reliably without requiring Accessibility/Automation permissions.
        if initial and Path(initial).is_dir():
            choose = (
                f'choose folder with prompt "{prompt}" '
                f'default location POSIX file "{initial}"'
            )
        else:
            choose = f'choose folder with prompt "{prompt}"'
        script = (
            'tell application "Finder" to activate\n'
            f'set f to POSIX path of ({choose})\n'
            "return f"
        )
        try:
            r = subprocess.run(
                ["osascript", "-e", script],
                capture_output=True, text=True, timeout=600,
            )
        except FileNotFoundError:
            return {"path": None, "cancelled": False, "error": "osascript not found"}
        except subprocess.TimeoutExpired:
            return {"path": None, "cancelled": True, "error": None}
        if r.returncode != 0:
            stderr = (r.stderr or "").strip()
            cancelled = "User canceled" in stderr or "-128" in stderr
            return {"path": None, "cancelled": cancelled,
                    "error": None if cancelled else stderr or f"exit {r.returncode}"}
        out = r.stdout.strip().rstrip("/")
        return {"path": out or None, "cancelled": not out, "error": None}

    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        # Parented to the topmost root, or on Windows the dialog can open
        # behind the browser that asked for it.
        path = filedialog.askdirectory(
            parent=root, title=prompt, initialdir=initial or str(Path.home()),
        )
        root.destroy()
        return {"path": path or None, "cancelled": not path, "error": None}
    except Exception as exc:
        return {"path": None, "cancelled": False, "error": f"{type(exc).__name__}: {exc}"}


_PATH_BAD_CHARS = '/\\:*?"<>|\x00'


def _sanitize_segment(name: str) -> str:
    """Make `name` safe to use as a single path segment. Empty → 'unnamed'."""
    cleaned = "".join("_" if c in _PATH_BAD_CHARS else c for c in name).strip(" .")
    return cleaned or "unnamed"


def _downloads_folder(name: str) -> Path:
    """A dated folder in Downloads that does not exist yet, for a batch of
    photos to land in together: where both an export and a quick download put
    them unless told otherwise, so there is one place to look."""
    return _dated_folder(Path.home() / "Downloads", name)


def _dated_folder(parent: Path, name: str) -> Path:
    """`parent`/<name>_<stamp>, numbered on when that is taken."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    target = parent / f"{_sanitize_segment(name)}_{stamp}"
    n = 2
    while target.exists():
        target = parent / f"{_sanitize_segment(name)}_{stamp}-{n}"
        n += 1
    return target


def _check_export_target(ctx: "AppContext", target: Path) -> bool:
    """Whether `target` is inside the photo folder, where an export is marked
    to be left out of scans (`projects.mark_export_dir`). Refused there: the
    photo folder itself, whose scan the exports would join, and a folder that
    already holds photos and is not an earlier export, whose photos the mark
    would take out of the project."""
    assert ctx.photo_root is not None
    roots = {r.resolve() for r in (ctx.photo_root, ctx.jpeg_root, ctx.raw_root) if r is not None}
    if not any(target.is_relative_to(r) for r in roots):
        return False
    if target in roots:
        raise HTTPException(
            status_code=400,
            detail="not the photo folder itself: the exports would be scanned in as photos. "
                   "Choose a folder inside it, or Photo folder")
    if target.is_dir() and not projects_mod.is_export_dir(target):
        held = next((f for f in walk_files(target) if _is_supported(f) or raw.is_raw(f)), None)
        if held is not None:
            raise HTTPException(
                status_code=400,
                detail=f"{target.name} holds photos ({held.name}), which an export there "
                       "would take out of the project. Choose a new folder")
    return True


def _autodetect_jpeg_subdir(photo_dir: Path) -> str:
    """If `photo_dir` has no top-level supported images but a common subfolder
    does, return that subfolder's name. Otherwise return ''."""
    try:
        for entry in photo_dir.iterdir():
            if entry.is_file() and _is_supported(entry):
                return ""  # already has images at the root
    except OSError:
        return ""
    for candidate in ("JPEG", "jpeg", "JPG", "jpg", "JPEGS", "Photos", "photos"):
        if (photo_dir / candidate).is_dir():
            return candidate
    return ""


def _resolve_db_path(payload: OpenPayload) -> Path:
    if payload.db_path:
        return Path(payload.db_path).expanduser().resolve()
    return (Path(payload.photo_dir).expanduser() / "picks.json").resolve()


# ----- app construction ---------------------------------------------------

def create_app(initial_db_path: Path | None = None, lifespan: Any = None) -> FastAPI:
    ctx = AppContext()
    if initial_db_path is not None:
        ctx.load_db(initial_db_path)

    app = FastAPI(title="Pickapicka", lifespan=lifespan)
    # The command line builds an app of its own when the project is not open in
    # the window, and loads the project into it directly (link.connect).
    app.state.ctx = ctx

    @app.exception_handler(OriginalMissing)
    def original_missing(_request: Request, exc: OriginalMissing) -> JSONResponse:
        return JSONResponse(status_code=404, content={
            "detail": f"the original is not on disk: {exc}", "missing": True})

    @app.exception_handler(ModelMissing)
    def model_missing(_request: Request, exc: ModelMissing) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc), "model": exc.pack_id})

    # Written by serve() as the app opens; an app built anywhere else (the
    # tests, the command line's own) leaves the person's Claude folder alone.
    app.state.assistant = skill_mod.status("not_checked")
    # Checks only once serve() starts it, so building an app (the tests) stays offline.
    updater = updater_mod.Updater()
    app.state.updater = updater
    downloads = app.state.downloads = ctx.downloads
    # serve() says so when it runs as the installed app (cli serve --as-app).
    app.state.as_app = False

    @app.middleware("http")
    async def _no_cache_for_web_assets(request: Request, call_next):
        response = await call_next(request)
        path = request.url.path
        if path == "/" or path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store, must-revalidate"
        return response

    @app.middleware("http")
    async def _count_outside_changes(request: Request, call_next):
        response = await call_next(request)
        if request.headers.get(link.CHANGE_HEADER) and response.status_code < 400:
            ctx.outside_rev += 1
        return response

    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse((WEB_DIR / "index.html").read_text(encoding="utf-8"))

    # The page's words (language.py, i18n.js): a script, so that it is there before the page is drawn.
    @app.get("/lang.js")
    def lang_js(request: Request) -> Response:
        page = language.for_page(userstate.get_language(), request.headers.get("accept-language", ""))
        return Response(language.script(page), media_type="text/javascript",
                        headers={"Cache-Control": "no-store"})

    @app.post("/api/language")
    def set_language(payload: LanguagePayload) -> dict[str, Any]:
        if payload.choice != "auto" and payload.choice not in language.LANGUAGES:
            raise HTTPException(status_code=400, detail=f"unknown language: {payload.choice}")
        if set(payload.keep) - set(language.TERM_GROUPS):
            raise HTTPException(status_code=400, detail=f"unknown terms: {', '.join(payload.keep)}")
        userstate.set_language(payload.choice, payload.keep)
        return userstate.get_language()

    # ----- project state & open --------------------------------------

    @app.get("/api/state")
    def get_state() -> dict[str, Any]:
        return {
            "ready": ctx.is_loaded() and ctx.opening_state.get("ready", False),
            "db_path": str(ctx.db_path) if ctx.db_path else None,
            "photo_root": str(ctx.photo_root) if ctx.photo_root else None,
            "opening": ctx.opening_state,
            "outside_rev": ctx.outside_rev,
            # What is running in the background, for the top bar's indicator.
            "tasks": {name: {k: st.get(k) for k in ("running", "phase", "idx", "total")}
                      for name, st in (("export", ctx.export_state), ("scoring", ctx.scoring_state),
                                       ("grouping", ctx.cluster_state),
                                       ("originals", ctx.originals_state), ("eyes", ctx.eyes_state))},
        }

    def _view_key() -> str:
        assert ctx.db_path is not None, "a project must be loaded to key its view"
        return userstate.view_key(ctx.db_path, ctx.project_dir)

    @app.get("/api/view")
    def get_view() -> dict[str, Any]:
        """The filter, layout, page and photo this project was last left on.
        Empty the first time it is opened, which the client reads as "use the
        defaults"."""
        _require_loaded()
        return userstate.get_view(_view_key())

    @app.post("/api/view")
    def set_view(payload: ViewPayload) -> dict[str, Any]:
        _require_loaded()
        if payload.page < 0:
            raise HTTPException(status_code=400, detail="page must not be negative")
        view = {"filter": payload.filter, "sort": payload.sort,
                "page_size": payload.page_size,
                "page": payload.page, "scene": payload.scene,
                "photo": payload.photo, "viewer": payload.viewer}
        userstate.set_view(_view_key(), view)
        return view

    @app.post("/api/launch-sound")
    def launch_sound() -> dict[str, Any]:
        """The chime, for the page's intro: see launch.py for why the page
        cannot play it itself."""
        return {"played": launch.play_sound()}

    def _running_tasks() -> list[str]:
        return [what for what, st in (
            ("an export", ctx.export_state), ("scoring", ctx.scoring_state),
            ("grouping", ctx.cluster_state), ("opening a project", ctx.opening_state),
            ("deleting originals", ctx.originals_state),
        ) if st["running"]]

    def _stop_server() -> None:
        server = getattr(app.state, "server", None)
        assert server is not None, "stopping needs the uvicorn server that serve() started"
        # A beat later, so this response reaches the page before the socket goes.
        threading.Timer(0.3, lambda: setattr(server, "should_exit", True)).start()

    @app.post("/api/quit")
    def quit_app(payload: QuitPayload | None = None) -> dict[str, Any]:
        """Stop the server, which is the whole app: the page is only a view of
        it. Without this, closing the tab left it running in the background,
        and on Windows there was no console to close either."""
        busy = _running_tasks()
        if busy and not (payload and payload.force):
            raise HTTPException(status_code=409, detail=" and ".join(busy) + " is still running")
        _stop_server()
        return {"quitting": True}

    # ----- open tabs (tabs.py) ---------------------------------------------

    tabs = tabs_mod.Tabs()
    app.state.tabs = tabs
    tab_sockets: set[WebSocket] = set()

    @app.websocket("/api/tabs")
    async def tab_socket(ws: WebSocket, claim: bool = False) -> None:
        """Held open by each page for as long as it is open (app.js,
        connectTab), which is how the installed app knows its last tab has
        closed. A page the app opened for a launch claims the app: the tabs
        already open are told they have been superseded, and save and close,
        so opening the app again leaves one tab, in front."""
        await ws.accept()
        if claim:
            for other in list(tab_sockets):
                try:
                    await other.send_json({"type": "superseded"})
                except WebSocketDisconnect:
                    pass   # closed while this one connected; nothing to tell it
        tab_sockets.add(ws)
        tabs.opened()
        try:
            # The page sends nothing; this waits for it to go.
            while (await ws.receive())["type"] != "websocket.disconnect":
                pass
        finally:
            tab_sockets.discard(ws)
            tabs.closed()

    # Started by serve() for the installed app.
    app.state.watch_tabs = lambda: tabs_mod.watch(
        tabs, busy=lambda: bool(_running_tasks()), stop=_stop_server)

    # ----- updates (updater.py) ------------------------------------------

    def _update_state() -> dict[str, Any]:
        return {**updater.snapshot(), "auto": userstate.get_update_auto(), "boot": updater.boot}

    @app.get("/api/update")
    def get_update() -> dict[str, Any]:
        return _update_state()

    @app.post("/api/update/check")
    def check_update() -> dict[str, Any]:
        threading.Thread(target=updater.check, daemon=True, name="update-check").start()
        return _update_state()

    @app.post("/api/update/auto")
    def set_update_auto(payload: UpdateAutoPayload) -> dict[str, Any]:
        userstate.set_update_auto(payload.auto)
        if payload.auto:
            threading.Thread(target=updater.check, daemon=True, name="update-check").start()
        return _update_state()

    # ----- AI assistants (skill.py) -----------------------------------

    @app.get("/api/assistant")
    def get_assistant() -> dict[str, Any]:
        """Whether Claude Code is told of the command line, and what the app
        found as it opened (written, already current, no Claude Code...)."""
        return app.state.assistant

    @app.post("/api/assistant")
    def set_assistant(payload: AssistantPayload) -> dict[str, Any]:
        userstate.set_assistant_skill(payload.on)
        app.state.assistant = skill_mod.refresh() if payload.on else skill_mod.remove()
        return app.state.assistant

    @app.post("/api/update/install")
    def install_update(payload: QuitPayload | None = None) -> dict[str, Any]:
        """Quit into the installer. The script updater.py starts waits for
        this process to exit, installs, and opens the app again on this port,
        where the page finds it."""
        busy = _running_tasks()
        if busy and not (payload and payload.force):
            raise HTTPException(status_code=409, detail=" and ".join(busy) + " is still running")
        if updater.snapshot()["status"] != "ready":
            raise HTTPException(status_code=400, detail="there is no downloaded update to install")
        server = getattr(app.state, "server", None)
        assert server is not None, "an update needs the uvicorn server that serve() started"
        updater.start_install(port=server.config.port, as_app=app.state.as_app)
        _stop_server()
        return {"restarting": True}

    @app.post("/api/close")
    def close_project() -> dict[str, Any]:
        busy = [what for what, st in (
            ("an export", ctx.export_state), ("scoring", ctx.scoring_state),
            ("grouping", ctx.cluster_state), ("opening a project", ctx.opening_state),
            ("deleting originals", ctx.originals_state),
        ) if st["running"]]
        if busy:
            raise HTTPException(status_code=409, detail=" and ".join(busy) + " is still running")
        ctx.close()
        return {"ready": False}

    @app.post("/api/browse-folder")
    def browse_folder(payload: BrowsePayload | None = None) -> dict[str, Any]:
        payload = payload or BrowsePayload()
        return _native_pick_folder(payload.initial, payload.purpose)

    @app.post("/api/folder/inspect")
    def inspect_folder(payload: InspectPayload) -> dict[str, Any]:
        """Describe a folder before it is used as photos or as a workspace."""
        if not payload.path.strip():
            raise HTTPException(status_code=400, detail="path is required")
        workspace = Path(payload.workspace) if payload.workspace else None
        return folderinfo.inspect(Path(payload.path.strip()), workspace=workspace)

    @app.post("/api/folder/shots")
    def folder_shots(payload: ShotsPayload) -> dict[str, Any]:
        """Capture times of the shots in a photo folder, for the wizard to show
        how its scenes would split before anything is scored."""
        photo_dir = Path(payload.path.strip()).expanduser()
        root = photo_dir / payload.jpeg_subdir.strip() if payload.jpeg_subdir.strip() else photo_dir
        if not root.is_absolute() or not root.is_dir():
            raise HTTPException(status_code=400, detail=f"not a folder: {root}")
        # Where scoring looks for RAWs: their own subfolder, else among the JPEGs.
        raw_root = photo_dir / payload.raw_subdir.strip() if payload.raw_subdir.strip() else None
        return folderinfo.shots(root, raw_root)

    @app.get("/api/recents")
    def get_recents() -> dict[str, Any]:
        return {"recents": userstate.get_recents()}

    @app.post("/api/recents/forget")
    def forget_recent(payload: ForgetPayload) -> dict[str, Any]:
        key = payload.project_dir or payload.db_path
        if key:
            userstate.forget(Path(key))
        return {"recents": userstate.get_recents()}

    def _do_open(
        *,
        photo_dir: Path,
        jpeg_subdir: str,
        db_path: Path,
        project_dir: Path | None,
        allow_autodetect_subdir: bool,
        initial_scene_grouping: dict[str, Any] | None = None,
        raw_subdir_override: str = "",
        subject_classes: list[str] | None = None,
    ) -> None:
        """Shared open worker. If `project_dir` is set we load via project layout
        (caches under project_dir/.cache/), otherwise legacy load_db is used."""
        try:
            existing_data: dict[str, Any] | None = None
            if db_path.exists():
                try:
                    existing_data = db.load(db_path)
                except Exception:
                    existing_data = None

            # Effective jpeg_subdir resolution priority:
            #   caller value > existing db > autodetect (legacy only)
            if not jpeg_subdir and existing_data:
                jpeg_subdir = existing_data.get("jpeg_subdir", "") or ""
            if not jpeg_subdir and allow_autodetect_subdir:
                jpeg_subdir = _autodetect_jpeg_subdir(photo_dir)
            jpeg_root = photo_dir / jpeg_subdir if jpeg_subdir else photo_dir
            raw_subdir = raw_subdir_override or (
                existing_data.get("raw_subdir", "") if existing_data else "")
            raw_root = photo_dir / raw_subdir if raw_subdir else jpeg_root

            ctx.opening_state["phase"] = "scanning"
            ctx.opening_state["message"] = (
                f"Scanning {jpeg_root}"
                + (f" (subfolder: {jpeg_subdir})" if jpeg_subdir else "")
                + "…"
            )
            if not jpeg_root.is_dir():
                # An existing project whose photos moved → let the UI offer relink.
                if existing_data is not None:
                    ctx.opening_state["needs_relink"] = {
                        "project_dir": str(project_dir) if project_dir else None,
                        "db_path": str(db_path),
                        "photo_dir": str(photo_dir),
                        "jpeg_subdir": jpeg_subdir,
                        "drive_missing": projects_mod.missing_drive(photo_dir),
                    }
                raise RuntimeError(f"photo folder not found: {jpeg_root}")
            ignored = (existing_data or {}).get("ignored_dirs") or []
            scan_excludes = (excluded_scan_dirs(db_path, project_dir)
                             | ignored_scan_dirs(jpeg_root, raw_root, ignored))
            current_files = set(_scan_sources(jpeg_root, raw_root, photo_dir, scan_excludes))
            if not current_files:
                hint = _summarize_other_files(jpeg_root, scan_excludes)
                raise RuntimeError(
                    f"no .jpg/.jpeg/.png or RAW images found under {jpeg_root} ({hint}); "
                    f"pick a different folder or set the JPEG subfolder"
                )

            # Only a project never scored is scored here. One whose folder has
            # changed since opens as it was, and the client asks: a re-score
            # also regroups faces, and a folder of video stills made inside
            # the shoot was being scored into it and given its own scenes.
            # Compared on the *source* files (standalone photos + bracket
            # members), since merged HDR results carry synthetic rel_paths
            # that never appear in a folder scan.
            needs_score = existing_data is None or existing_data.get("scored_at") is None
            if not needs_score:
                ctx.opening_state["files_changed"] = current_files != set(source_folders(existing_data))
                # Scored before a RAW's own size was kept: read once, then saved.
                if any(p.get("type") == "raw" and not p.get("full_size")
                       for p in existing_data.get("photos", [])):
                    ctx.opening_state["phase"] = "sizes"
                    ctx.opening_state["message"] = "Reading the size of each RAW…"

                    def size_cb(i: int, total: int) -> None:
                        _stop_if_asked(ctx.opening_state)
                        ctx.opening_state["idx"] = i
                        ctx.opening_state["total"] = total

                    if fill_full_sizes(existing_data, photo_dir, size_cb):
                        db.save(db_path, existing_data)

            if needs_score:
                ctx.opening_state["phase"] = "scoring"
                ctx.opening_state["message"] = "Scoring photos with face detection…"
                from .scorer import run_scoring

                def score_cb(i: int, total: int, current: str | None) -> None:
                    _stop_if_asked(ctx.opening_state)
                    ctx.opening_state["idx"] = i
                    ctx.opening_state["total"] = total
                    ctx.opening_state["current"] = current

                run_scoring(
                    photo_dir, jpeg_subdir, db_path,
                    with_faces=False, progress_cb=score_cb,
                    project_dir=project_dir, raw_subdir=raw_subdir,
                    subject_classes=subject_classes,
                    scene_grouping=initial_scene_grouping,
                )

                ctx.opening_state["phase"] = "clustering"
                ctx.opening_state["message"] = "Clustering faces…"
                ctx.opening_state["idx"] = 0
                ctx.opening_state["total"] = 0
                from .cluster import run_clustering

                def cluster_cb(phase: str, idx: int, total: int) -> None:
                    _stop_if_asked(ctx.opening_state)
                    ctx.opening_state["message"] = f"Clustering: {phase}"
                    ctx.opening_state["idx"] = idx
                    ctx.opening_state["total"] = total

                run_clustering(db_path, progress_cb=cluster_cb)

            ctx.opening_state["phase"] = "loading"
            ctx.opening_state["message"] = "Loading project…"
            if project_dir is not None:
                # Before loading, so the id is in what the app saves back.
                userstate.note_project_id(project_dir, projects_mod.ensure_id(project_dir))
                ctx.load_project(project_dir)
                userstate.remember_project(project_dir)
                userstate.remember_open(
                    db_path, photo_dir, jpeg_subdir,
                    kind="project", project_dir=project_dir,
                )
            else:
                ctx.load_db(db_path)
                userstate.remember_open(db_path, photo_dir, jpeg_subdir)

            ctx.opening_state["phase"] = "done"
            ctx.opening_state["message"] = None
        except Stopped:
            # Asked for, so not an error: the landing is shown again, and a
            # project that was being created has no picks.json and is not listed.
            ctx.opening_state["cancelled"] = True
        except Exception as exc:
            ctx.opening_state["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            ctx.opening_state["running"] = False
            ctx.opening_state["ended_at"] = datetime.now().isoformat()

    def _claim_open_lock() -> None:
        with ctx.score_lock:
            if (ctx.opening_state["running"] or ctx.scoring_state["running"]
                    or ctx.cluster_state["running"] or ctx.export_state["running"]
                    or ctx.originals_state["running"]):
                raise HTTPException(status_code=409, detail="another task is running")
            ctx.opening_state.update(
                ctx._fresh_opening_state(),
                running=True,
                started_at=datetime.now().isoformat(),
            )

    @app.post("/api/open")
    def open_legacy(payload: OpenPayload) -> dict[str, Any]:
        """Legacy: picks.json lives next to (or inside) the photo folder."""
        _claim_open_lock()
        photo_dir = Path(payload.photo_dir).expanduser().resolve()
        db_path = _resolve_db_path(payload)
        threading.Thread(
            target=_do_open,
            kwargs=dict(
                photo_dir=photo_dir,
                jpeg_subdir=payload.jpeg_subdir or "",
                db_path=db_path,
                project_dir=None,
                allow_autodetect_subdir=True,
            ),
            daemon=True,
        ).start()
        return {"started": True, "db_path": str(db_path)}

    @app.post("/api/project/open")
    def open_project(payload: OpenProjectPayload) -> dict[str, Any]:
        """Open an existing project directory (created via the wizard)."""
        _claim_open_lock()
        project_dir = Path(payload.project_dir).expanduser().resolve()
        kept = project_dir / projects_mod.PHOTOS_SUBDIR
        if not (project_dir / "picks.json").is_file() and kept.is_dir():
            # A photo folder was picked: open the project kept in it, if just one.
            inside = [c for c in kept.iterdir() if (c / "picks.json").is_file()
                      and not userstate.is_deleted_project(c.name)]
            if len(inside) == 1:
                project_dir = inside[0]
        db_path = project_dir / "picks.json"
        if not project_dir.exists() and projects_mod.is_with_photos(project_dir):
            # Kept with its photos, and the photo folder has moved: the client
            # asks where it went (relink, which then finds the project in it).
            ctx.opening_state["running"] = False
            raise HTTPException(status_code=404, detail={
                "missing": True, "project_dir": str(project_dir),
                "photo_dir": str(project_dir.parent.parent),
                "drive_missing": projects_mod.missing_drive(project_dir),
                "message": f"photo folder not found: {project_dir.parent.parent}",
            })
        if not db_path.is_file():
            ctx.opening_state["running"] = False
            ctx.opening_state["error"] = (
                f"not a project directory (no picks.json found): {project_dir}"
            )
            raise HTTPException(
                status_code=400,
                detail=f"not a project directory (no picks.json found): {project_dir}",
            )
        # photo_dir/jpeg_subdir come from the picks.json itself, except that a
        # project kept with its photos is wherever its photo folder now is.
        try:
            projects_mod.heal_photo_root(project_dir)
            data = db.load(db_path)
            _known_edits(data)
            photo_dir = projects_mod.photo_root_of(project_dir, data).resolve()
            jpeg_subdir = data.get("jpeg_subdir", "") or ""
        except Exception as exc:
            ctx.opening_state["running"] = False
            ctx.opening_state["error"] = f"{type(exc).__name__}: {exc}"
            raise HTTPException(status_code=400, detail=str(exc))
        threading.Thread(
            target=_do_open,
            kwargs=dict(
                photo_dir=photo_dir,
                jpeg_subdir=jpeg_subdir,
                db_path=db_path,
                project_dir=project_dir,
                allow_autodetect_subdir=False,
            ),
            daemon=True,
        ).start()
        return {"started": True, "project_dir": str(project_dir)}

    @app.post("/api/project/create")
    def create_project(payload: CreateProjectPayload) -> dict[str, Any]:
        """Create a project *by name* and trigger the initial score+cluster. The
        project folder is <workspace>/<name>/, or <photos>/.pickapicka/<name>/
        when projects are kept with their photos."""
        _claim_open_lock()
        name = _sanitize_segment(payload.name)
        workspace_dir = Path(payload.workspace_dir).expanduser().resolve()
        photo_dir = Path(payload.photo_dir).expanduser().resolve()
        location = payload.location or userstate.get_project_location()
        project_dir = projects_mod.target_dir(name, photo_dir, location, workspace_dir).resolve()
        if not payload.name.strip():
            ctx.opening_state["running"] = False
            ctx.opening_state["error"] = "project name is required"
            raise HTTPException(status_code=400, detail=ctx.opening_state["error"])
        if not photo_dir.is_dir():
            ctx.opening_state["running"] = False
            ctx.opening_state["error"] = f"photo folder does not exist: {photo_dir}"
            raise HTTPException(status_code=400, detail=ctx.opening_state["error"])
        if (project_dir / "picks.json").exists():
            ctx.opening_state["running"] = False
            ctx.opening_state["error"] = (
                f"a project named '{name}' already exists in this "
                + ("photo folder" if location == "photos" else "workspace"))
            raise HTTPException(status_code=400, detail=ctx.opening_state["error"])
        jpeg_root = (
            (photo_dir / payload.jpeg_subdir).resolve()
            if payload.jpeg_subdir else photo_dir
        )
        # Inside the photos is fine in `.pickapicka/`, which scanning skips.
        if location == "workspace" and (
            project_dir == jpeg_root
            or project_dir.is_relative_to(jpeg_root)
            or jpeg_root.is_relative_to(project_dir)
        ):
            ctx.opening_state["running"] = False
            ctx.opening_state["error"] = (
                "project folder must not live inside the photo folder (or vice "
                f"versa); cache files would be re-scored as photos. "
                f"project={project_dir}, photos={jpeg_root}"
            )
            raise HTTPException(status_code=400, detail=ctx.opening_state["error"])
        try:
            project_dir.mkdir(parents=True, exist_ok=True)
            (project_dir / ".cache").mkdir(exist_ok=True)
        except OSError as exc:
            ctx.opening_state["running"] = False
            ctx.opening_state["error"] = f"could not create project directory: {exc}"
            raise HTTPException(status_code=400, detail=ctx.opening_state["error"])
        if location == "workspace":
            userstate.add_workspace(workspace_dir)  # remember + make current
        userstate.remember_project(project_dir)
        threading.Thread(
            target=_do_open,
            kwargs=dict(
                photo_dir=photo_dir,
                jpeg_subdir=payload.jpeg_subdir or "",
                db_path=project_dir / "picks.json",
                project_dir=project_dir,
                allow_autodetect_subdir=False,
                raw_subdir_override=payload.raw_subdir or "",
                initial_scene_grouping={
                    "mode": payload.scene_grouping_mode,
                    "gap_minutes": payload.scene_grouping_gap_minutes,
                },
                subject_classes=objects_mod.resolve_classes(payload.subject_classes),
            ),
            daemon=True,
        ).start()
        return {"started": True, "project_dir": str(project_dir)}

    # ----- workspaces ------------------------------------------------

    @app.get("/api/workspaces")
    def get_workspaces() -> dict[str, Any]:
        ws = userstate.get_workspaces()
        cur = userstate.get_current_workspace()
        # Nothing chosen yet: the landing walks through choosing one rather
        # than quietly using the default.
        first_run = not ws
        if first_run:  # seed a sensible default (not persisted until used)
            cur = str(userstate.DEFAULT_WORKSPACE)
            ws = [cur]
        return {"workspaces": ws, "current": cur, "first_run": first_run,
                "default": str(userstate.DEFAULT_WORKSPACE), "sep": os.sep,
                "project_location": userstate.get_project_location(),
                # Listed but not there: moved, or on a drive not plugged in.
                "missing": [w for w in ws if not first_run and not Path(w).is_dir()]}

    @app.post("/api/workspaces")
    def add_workspace(payload: WorkspacePayload) -> dict[str, Any]:
        wdir = Path(payload.dir).expanduser().resolve()
        try:
            wdir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise HTTPException(status_code=400, detail=f"could not create workspace: {exc}")
        userstate.add_workspace(wdir)
        return {"workspaces": userstate.get_workspaces(), "current": str(wdir)}

    @app.post("/api/workspaces/current")
    def set_workspace(payload: WorkspacePayload) -> dict[str, Any]:
        wdir = Path(payload.dir).expanduser().resolve()
        userstate.set_current_workspace(wdir)
        return {"workspaces": userstate.get_workspaces(), "current": str(wdir)}

    @app.post("/api/workspaces/relocate")
    def relocate_workspace(payload: RelocateWorkspacePayload) -> dict[str, Any]:
        """A workspace's folder was moved: list it at its new place, and refile
        the recents, views and known projects of everything in it there. Its
        projects' photos may have moved too; how many cannot find theirs is
        returned, for the client to offer re-linking."""
        old = Path(payload.old).expanduser()
        new = Path(payload.new).expanduser().resolve()
        if str(old) not in userstate.get_workspaces():
            raise HTTPException(status_code=400, detail=f"not a listed workspace: {old}")
        if not new.is_dir():
            raise HTTPException(status_code=400, detail=f"folder not found: {new}")
        found = [c for c in _workspace_children(new) if (c / "picks.json").is_file()]
        for c in found:
            userstate.project_moved(old / c.name, c)
        userstate.relocate_workspace(old, new)
        photos_missing = sum(
            1 for c in found
            if not Path(db.load(c / "picks.json")["photo_root"]).is_dir())
        return {"projects": len(found), "photos_missing": photos_missing,
                "workspaces": userstate.get_workspaces(),
                "current": userstate.get_current_workspace()}

    @app.post("/api/workspaces/forget")
    def forget_workspace(payload: WorkspacePayload) -> dict[str, Any]:
        userstate.forget_workspace(Path(payload.dir).expanduser().resolve())
        return {"workspaces": userstate.get_workspaces(),
                "current": userstate.get_current_workspace()}

    def _project_card(pdir: Path, opened: dict[str, Any]) -> dict[str, Any] | None:
        """A project as the project list shows it; None when `pdir` is not one.
        A known project whose folder is gone (kept with photos that moved) is
        still listed, as missing, so it can be found again."""
        pj = pdir / "picks.json"
        if not pj.is_file():
            if pdir.exists() or not projects_mod.is_with_photos(pdir):
                return None
            return {"name": pdir.name, "project_dir": str(pdir),
                    "photo_dir": str(pdir.parent.parent), "location": "photos",
                    "project_missing": True, "photos_exist": False,
                    "drive_missing": projects_mod.missing_drive(pdir),
                    "photos": 0, "decided": 0, "picks": 0, "scored_at": None,
                    "opened_at": opened.get(str(pdir)), "cover": None, "strip": ""}
        try:
            data = db.load(pj)
        except Exception:
            return None
        photo_root = str(projects_mod.photo_root_of(pdir, data))
        photos = data.get("photos", [])
        if data.get("project_id"):
            # Read, never written here: a listing must not race a scoring
            # run that is writing this same file.
            userstate.note_project_id(pdir, data["project_id"])
        return {
            "name": pdir.name,
            "project_dir": str(pdir),
            "photo_dir": photo_root,
            "jpeg_subdir": data.get("jpeg_subdir", ""),
            "location": projects_mod.location_of(pdir),
            "photos": len(photos),
            "decided": sum(1 for p in photos if p.get("decision")),
            "picks": sum(1 for p in photos if p.get("decision") == "pick"),
            "scored_at": data.get("scored_at"),
            "opened_at": opened.get(str(pdir)),
            "cover": _project_cover(pdir, photos),
            "strip": _decision_strip(photos),
            "photos_exist": Path(photo_root).is_dir(),
            "drive_missing": projects_mod.missing_drive(Path(photo_root)),
            "project_missing": False,
        }

    def _workspace_children(wdir: Path) -> list[Path]:
        if not wdir.is_dir():
            return []
        return [c for c in sorted(wdir.iterdir(), key=lambda c: c.name.lower())
                if not userstate.is_deleted_project(c.name)]  # renamed away by a delete

    @app.get("/api/workspaces/projects")
    def list_workspace_projects(workspace: str | None = None) -> dict[str, Any]:
        """The projects in a workspace (subfolders with a picks.json), and the
        projects kept with their photos, which belong to no workspace."""
        target = workspace or userstate.get_current_workspace() or str(userstate.DEFAULT_WORKSPACE)
        wdir = Path(target).expanduser()
        opened = {r.get("project_dir"): r.get("opened_at") for r in userstate.get_recents()}
        cards = [_project_card(c, opened) for c in _workspace_children(wdir)]
        with_photos = [_project_card(Path(k), opened) for k in userstate.known_projects()
                       if projects_mod.is_with_photos(Path(k))]
        return {"workspace": str(wdir),
                "projects": [c for c in cards if c],
                "with_photos": [c for c in with_photos if c]}

    def _project_dirs_of(workspaces: list[str], known: list[str]) -> list[Path]:
        dirs = [c for w in workspaces for c in _workspace_children(Path(w))]
        dirs += [Path(k) for k in known]
        return list(dict.fromkeys(dirs))

    def _all_project_dirs() -> list[Path]:
        """Every folder that is or was a project the app knows of: each
        workspace's subfolders, and the known list. Unique, in that order."""
        return _project_dirs_of(userstate.get_workspaces(), userstate.known_projects())

    @app.get("/api/settings/copy")
    def settings_copy() -> dict[str, Any]:
        """What the start screen offers when the app's own settings were lost: the
        newest copy with projects in it that are still there, once the list has none
        or the file could not be read. A list with projects in it is left alone."""
        def there(dirs: list[Path]) -> int:
            return sum((d / "picks.json").is_file() for d in dirs)

        damaged = userstate.damaged_file()
        if damaged is None and there(_all_project_dirs()):
            return {"damaged": None, "copy": None}
        kept = [{"name": c["name"], "saved_at": c["saved_at"], "presets": len(c["state"].get("presets", [])),
                 "projects": there(_project_dirs_of(c["state"].get("workspaces", []),
                                                    c["state"].get("known_projects", [])))}
                for c in userstate.copies()]
        best = next((c for c in kept if c["projects"]), kept[0] if damaged and kept else None)
        return {"damaged": damaged, "copy": best}

    @app.post("/api/settings/copy/restore")
    def restore_settings_copy(payload: SettingsCopyPayload) -> dict[str, Any]:
        if payload.name not in {c["name"] for c in userstate.copies()}:
            raise HTTPException(status_code=404, detail="that copy of the settings is no longer there")
        userstate.restore_copy(payload.name)
        return {"ok": True}

    @app.post("/api/settings/copy/dismiss")
    def dismiss_settings_copy() -> dict[str, Any]:
        userstate.turn_down_copies()
        return {"ok": True}

    @app.get("/api/projects/all")
    def list_all_projects() -> dict[str, Any]:
        """Every project the app knows of: each workspace's, and the known list."""
        opened = {r.get("project_dir"): r.get("opened_at") for r in userstate.get_recents()}
        out: list[dict[str, Any]] = []
        for d in _all_project_dirs():
            card = _project_card(d, opened)
            if card:
                card["workspace"] = (str(d.parent) if card["location"] == "workspace" else None)
                out.append(card)
        return {"projects": out, "location": userstate.get_project_location(),
                "current_workspace": userstate.get_current_workspace()
                or str(userstate.DEFAULT_WORKSPACE),
                "open": str(ctx.project_dir) if ctx.project_dir else None}

    @app.get("/api/projects/location")
    def get_project_location() -> dict[str, Any]:
        return {"location": userstate.get_project_location()}

    @app.post("/api/projects/location")
    def set_project_location(payload: LocationPayload) -> dict[str, Any]:
        userstate.set_project_location(payload.location)
        return {"location": payload.location}

    def _refuse_while_busy() -> None:
        """Project folders are not moved while a task may be writing into one."""
        with ctx.score_lock:
            if (ctx.opening_state["running"] or ctx.scoring_state["running"]
                    or ctx.cluster_state["running"] or ctx.export_state["running"]
                    or ctx.originals_state["running"]):
                raise HTTPException(status_code=409, detail="another task is running")

    def _workspace_pair(payload: MergeWorkspacesPayload) -> tuple[Path, Path]:
        source = Path(payload.source).expanduser().resolve()
        target = Path(payload.target).expanduser().resolve()
        if source == target:
            raise HTTPException(status_code=400, detail="a workspace cannot be merged into itself")
        if not source.is_dir():
            raise HTTPException(status_code=400, detail=f"workspace folder not found: {source}")
        return source, target

    @app.post("/api/workspaces/merge/preview")
    def merge_workspaces_preview(payload: MergeWorkspacesPayload) -> dict[str, Any]:
        source, target = _workspace_pair(payload)
        plan = projects_mod.workspace_merge_plan(source, target, ctx.project_dir)
        moves = plan["moves"]
        return {
            "source": str(source), "target": str(target),
            "projects": sum(1 for m in moves if not m["deleted"]),
            "deleted": sum(1 for m in moves if m["deleted"]),
            "renamed": [[m["src"].name, m["dst"].name] for m in moves
                        if m["src"].name != m["dst"].name and not m["deleted"]],
            "open": next((m["src"].name for m in moves if m["open"]), None),
            "others": plan["others"],
        }

    @app.post("/api/workspaces/merge")
    def merge_workspaces(payload: MergeWorkspacesPayload) -> dict[str, Any]:
        """Move every project folder of one workspace into another, then drop
        the old one from the list, and delete its folder if nothing else of
        the person's is in it. Each project reports on its own, and one that
        could not move keeps the old workspace listed."""
        _refuse_while_busy()
        source, target = _workspace_pair(payload)
        target.mkdir(parents=True, exist_ok=True)
        plan = projects_mod.workspace_merge_plan(source, target, ctx.project_dir)
        results: list[dict[str, Any]] = []
        for m in plan["moves"]:
            r: dict[str, Any] = {"name": m["src"].name, "to": m["dst"].name, "deleted": m["deleted"]}
            results.append(r)
            if m["open"]:
                r["error"] = "open: close it first"
                continue
            if not m["deleted"]:
                userstate.note_project_id(m["src"], projects_mod.ensure_id(m["src"]))
            try:
                projects_mod.move_project(m["src"], m["dst"])
            except OSError as exc:
                r["error"] = str(exc)
                continue
            r["moved"] = True
            if not m["deleted"]:   # a deleted one is in no list to refile
                userstate.project_moved(m["src"].resolve(), m["dst"].resolve())
        was_current = userstate.get_current_workspace() == str(source)
        stuck = any("error" in r for r in results)
        removed = not stuck and projects_mod.remove_if_empty(source)
        if not stuck:
            userstate.forget_workspace(source)
        if was_current:
            userstate.set_current_workspace(target)
        else:
            userstate.include_workspace(target)
        return {"results": results, "removed": removed, "kept_others": plan["others"],
                "workspaces": userstate.get_workspaces(),
                "current": userstate.get_current_workspace()}

    @app.post("/api/projects/move")
    def move_projects(payload: MoveProjectsPayload) -> dict[str, Any]:
        """Move projects to `location`: into their photo folder's .pickapicka/,
        or into a workspace. Each is reported on its own, since one photo
        folder being read-only says nothing about the next. The open project
        is not moved under its own feet."""
        _refuse_while_busy()
        workspace = Path(payload.workspace_dir or userstate.get_current_workspace()
                         or str(userstate.DEFAULT_WORKSPACE)).expanduser().resolve()
        results: list[dict[str, Any]] = []
        for raw_dir in payload.project_dirs:
            src = Path(raw_dir).expanduser().resolve()
            r: dict[str, Any] = {"project_dir": str(src), "name": src.name}
            results.append(r)
            if not (src / "picks.json").is_file():
                r["error"] = "project folder not found"
                continue
            if ctx.project_dir is not None and ctx.project_dir == src:
                r["error"] = "open: close it first"
                continue
            data = db.load(src / "picks.json")
            photo_root = projects_mod.photo_root_of(src, data)
            if payload.location == "photos" and not photo_root.is_dir():
                # Moving in would make the folder up at its old path.
                r["error"] = f"photo folder not found: {photo_root}"
                continue
            dst = projects_mod.target_dir(
                src.name, photo_root.resolve(), payload.location, workspace).resolve()
            userstate.note_project_id(src, projects_mod.ensure_id(src))
            if dst == src:
                r["skipped"] = "already there"
                continue
            if dst.exists():
                r["error"] = f"already exists: {dst}"
                continue
            try:
                projects_mod.move_project(src, dst)
            except OSError as exc:
                r["error"] = str(exc)
                continue
            userstate.project_moved(src, dst)
            r["moved_to"] = str(dst)
        if payload.location == "workspace" and any("moved_to" in r for r in results):
            userstate.include_workspace(workspace)
        return {"results": results, "workspaces": userstate.get_workspaces(),
                "current": userstate.get_current_workspace()}

    def _merge_plan(raw_dirs: list[str]) -> dict[str, Any]:
        dirs = list(dict.fromkeys(Path(d).expanduser().resolve() for d in raw_dirs))
        for d in dirs:
            if not (d / "picks.json").is_file():
                raise HTTPException(status_code=400, detail=f"not a project: {d}")
        try:
            return projects_mod.merge_plan(dirs)
        except projects_mod.MergeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/projects/merge/preview")
    def merge_preview(payload: MergePayload) -> dict[str, Any]:
        plan = _merge_plan(payload.project_dirs)
        return {"root": str(plan["root"]), "ignored_dirs": plan["ignored_dirs"],
                "still_scanned": plan["still_scanned"], "notes": plan["notes"],
                "carried": len(plan["marks"]), "conflicts": plan["conflicts"],
                "photos": plan["photos"], "source_photos": plan["source_photos"],
                "names": plan["names"]}

    @app.post("/api/projects/merge")
    def merge_projects(payload: MergePayload) -> dict[str, Any]:
        """Merge projects into a new one over their common photo folder, then
        open it, which scores it. The source projects are left as they were."""
        plan = _merge_plan(payload.project_dirs)
        name = _sanitize_segment(payload.name or " + ".join(plan["names"]))
        location = payload.location or userstate.get_project_location()
        workspace = Path(payload.workspace_dir or userstate.get_current_workspace()
                         or str(userstate.DEFAULT_WORKSPACE)).expanduser().resolve()
        project_dir = projects_mod.target_dir(name, plan["root"], location, workspace).resolve()
        if project_dir.exists():
            raise HTTPException(status_code=400, detail=f"already exists: {project_dir}")
        _claim_open_lock()
        try:
            (project_dir / ".cache").mkdir(parents=True)
            projects_mod.carry_fills([Path(d).expanduser().resolve() for d in payload.project_dirs],
                                     plan["marks"], project_dir)
            db.save(project_dir / "picks.json", projects_mod.merge_seed(plan))
        except OSError as exc:
            ctx.opening_state["running"] = False
            ctx.opening_state["error"] = f"could not create project directory: {exc}"
            raise HTTPException(status_code=400, detail=ctx.opening_state["error"])
        if location == "workspace":
            userstate.add_workspace(workspace)
        userstate.remember_project(project_dir)
        threading.Thread(
            target=_do_open,
            kwargs=dict(
                photo_dir=plan["root"], jpeg_subdir="", db_path=project_dir / "picks.json",
                project_dir=project_dir, allow_autodetect_subdir=False,
            ),
            daemon=True,
        ).start()
        return {"started": True, "project_dir": str(project_dir)}

    @app.get("/api/projects/cover")
    def project_cover(project_dir: str, rel: str) -> Response:
        """The thumbnail a project card shows. Only from a project folder in a
        workspace this app knows, and only from that project's thumbnail cache."""
        pdir = _lexical(Path(project_dir).expanduser())
        known = [_lexical(Path(w)) for w in userstate.get_workspaces()]
        listed = {_lexical(Path(k)) for k in userstate.known_projects()}
        if (pdir.parent not in known and pdir not in listed) or not (pdir / "picks.json").is_file():
            raise HTTPException(status_code=403, detail="not a project in a known workspace")
        thumbs = pdir / ".cache" / "thumbs"
        f = _lexical(thumbs / rel)
        if thumbs not in f.parents or not f.is_file():
            raise HTTPException(status_code=404, detail="no cover")
        return _cached_image(f, "image/jpeg")

    @app.post("/api/projects/delete")
    def delete_project(payload: DeleteProjectPayload) -> dict[str, Any]:
        """Remove a project from the list without touching a single photo.

        The project folder is renamed to `<name>.deleted-<stamp>` and dropped
        from recents. Everything — picks.json, caches, merged HDR results — stays
        on disk under the new name, so renaming it back restores the project.
        """
        pdir = Path(payload.project_dir).expanduser().resolve()
        if not pdir.exists() and str(pdir) in userstate.known_projects():
            # Kept with photos that moved and were not found again: there is
            # nothing on disk here to rename, only the list entry to drop.
            userstate.forget(pdir)
            userstate.forget_project(pdir)
            return {"deleted": True, "forgotten": True, "name": pdir.name}
        if not (pdir / "picks.json").is_file():
            raise HTTPException(
                status_code=400,
                detail=f"not a project directory (no picks.json): {pdir}",
            )
        if ctx.project_dir is not None and ctx.project_dir == pdir:
            raise HTTPException(
                status_code=409,
                detail="this project is open; switch project first, then delete it",
            )
        target = userstate.deleted_project_path(pdir, datetime.now().strftime("%Y%m%d-%H%M"))
        try:
            pdir.rename(target)
        except OSError as exc:
            raise HTTPException(status_code=400, detail=f"could not rename: {exc}") from exc
        userstate.forget(pdir)
        userstate.forget(pdir / "picks.json")
        userstate.forget_project(pdir)
        return {"deleted": True, "renamed_to": str(target), "name": target.name}

    @app.post("/api/project/relink")
    def relink_project(payload: RelinkPayload) -> dict[str, Any]:
        """Re-resolve a project's photos to a new folder (move/rename recovery).

        A project kept with its photos moved along with them, so it is found
        again rather than re-linked: it is <new folder>/.pickapicka/<name>."""
        if payload.project_dir and projects_mod.is_with_photos(
                Path(payload.project_dir).expanduser()):
            old = Path(payload.project_dir).expanduser().resolve()
            new_photo = Path(payload.new_photo_dir).expanduser().resolve()
            found = new_photo / projects_mod.PHOTOS_SUBDIR / old.name
            if not (found / "picks.json").is_file():
                raise HTTPException(
                    status_code=400,
                    detail=f"no project named '{old.name}' in {new_photo / projects_mod.PHOTOS_SUBDIR}")
            projects_mod.heal_photo_root(found)
            userstate.project_moved(old, found)
            return {"located": True, "project_dir": str(found)}
        if payload.project_dir:
            db_path = (Path(payload.project_dir).expanduser() / "picks.json").resolve()
        elif payload.db_path:
            db_path = Path(payload.db_path).expanduser().resolve()
        else:
            raise HTTPException(status_code=400, detail="project_dir or db_path required")
        if not db_path.is_file():
            raise HTTPException(status_code=404, detail=f"project not found: {db_path}")
        new_photo = Path(payload.new_photo_dir).expanduser().resolve()
        if not new_photo.is_dir():
            raise HTTPException(status_code=400, detail=f"folder not found: {new_photo}")
        was_root = Path(db.load(db_path)["photo_root"])
        report = relink.relink_project(db_path, new_photo, partial_ok=payload.partial_ok)
        if report["resolved"] + report["rematched"] == 0 and report["total"]:
            # A folder above the shoot can hold the names many times over.
            why = (f"; {report['ambiguous']} have more than one file of their name there,"
                   " so choose the shoot's own folder" if report["ambiguous"] else "")
            raise HTTPException(
                status_code=400,
                detail=f"none of the {report['total']} photos were found in {new_photo}{why}; nothing changed")
        if not report["saved"]:
            return report   # only some found: the UI asks before saving
        if payload.project_dir:
            # Photos are moved by the folderful: whatever else lived where
            # these did is offered too, for one re-link to bring back all.
            was, now = projects_mod.moved_prefix(was_root, new_photo)
            others = [d for d in _all_project_dirs()
                      if d.resolve() != db_path.parent and d.resolve() != ctx.project_dir]
            report["moved"] = [str(was), str(now)]
            report["others"] = projects_mod.relink_candidates(others, was, now)
        return report

    @app.post("/api/projects/relink-many")
    def relink_many(payload: RelinkManyPayload) -> dict[str, Any]:
        """Re-link several projects, each to its own new photo folder: the
        others a re-link found (see relink_project). Each reports on its own."""
        _refuse_while_busy()
        results: list[dict[str, Any]] = []
        for item in payload.items:
            pdir = Path(item.project_dir).expanduser().resolve()
            new_photo = Path(item.new_photo_dir).expanduser().resolve()
            r: dict[str, Any] = {"project_dir": str(pdir), "name": pdir.name}
            results.append(r)
            if ctx.project_dir is not None and ctx.project_dir == pdir:
                r["error"] = "open: close it first"
            elif not (pdir / "picks.json").is_file():
                r["error"] = "project folder not found"
            elif projects_mod.is_with_photos(pdir):
                r["error"] = "kept with its photos: find it in their folder instead"
            elif not new_photo.is_dir():
                r["error"] = f"folder not found: {new_photo}"
            else:
                # The person chose these off a list that showed how many are there.
                rep = relink.relink_project(pdir / "picks.json", new_photo, partial_ok=True)
                if rep["saved"]:
                    r.update(rep)
                else:
                    r["error"] = "none of its photos are there"
        return {"results": results}

    @app.post("/api/projects/find")
    def find_projects(payload: FindProjectsPayload) -> dict[str, Any]:
        """List every project kept with its photos under a folder or drive.
        One the app knew at another path, gone from there, is recognised by
        its id and refiled rather than listed twice; one never seen is added."""
        _refuse_while_busy()   # ids are written into projects found
        root = Path(payload.root).expanduser().resolve()
        if not root.is_dir():
            raise HTTPException(status_code=400, detail=f"folder not found: {root}")
        found, truncated = projects_mod.find_kept_projects(root)
        known = set(userstate.known_projects())
        gone = {pid: Path(p) for p, pid in userstate.project_ids().items() if not Path(p).exists()}
        results: list[dict[str, Any]] = []
        for d in found:
            pid = projects_mod.ensure_id(d)
            projects_mod.heal_photo_root(d)
            r: dict[str, Any] = {"project_dir": str(d), "name": d.name}
            if str(d) in known:
                r["status"] = "listed"
            elif pid in gone:
                userstate.project_moved(gone.pop(pid), d)
                r["status"] = "moved"
            else:
                userstate.remember_project(d)
                r["status"] = "new"
            userstate.note_project_id(d, pid)
            results.append(r)
        return {"root": str(root), "results": results, "truncated": truncated}

    # ----- viewer data -----------------------------------------------

    def _require_loaded() -> None:
        if not ctx.is_loaded():
            raise HTTPException(status_code=409, detail="no project loaded")

    @app.get("/api/db")
    def get_db() -> dict[str, Any]:
        _require_loaded()
        return {
            # What the top bar calls this project: its folder's name, or the
            # photo folder's for a legacy picks.json beside the photos.
            "project_name": (ctx.project_dir.name if ctx.project_dir
                             else Path(ctx.data["photo_root"]).name),
            "project_dir": str(ctx.project_dir) if ctx.project_dir else None,
            "scored_at": ctx.data["scored_at"],
            "clustered_at": ctx.data.get("clustered_at"),
            "photo_root": ctx.data["photo_root"],
            "jpeg_subdir": ctx.data["jpeg_subdir"],
            "scene_grouping": ctx.data.get("scene_grouping", {"mode": "folder", "gap_minutes": 30}),
            "people": ctx.data.get("people", []),
            "brackets": ctx.data.get("brackets", []),
            "hdr_look": ctx.data.get("hdr_look") or hdr.DEFAULT_LOOK,
            "photos": [_photo_wire(p) for p in ctx.data["photos"]],
        }

    @app.post("/api/decide")
    def decide(payload: DecidePayload) -> dict[str, Any]:
        _require_loaded()
        if ctx.scoring_state["running"]:
            raise HTTPException(status_code=409, detail="scoring in progress; decisions disabled")
        photo = ctx.photo_index.get(payload.rel_path)
        if photo is None:
            raise HTTPException(status_code=404, detail="photo not found")
        photo["decision"] = payload.decision
        photo["decided_at"] = datetime.now().isoformat() if payload.decision else None
        with ctx.save_lock:
            db.save(ctx.db_path, ctx.data)
        return photo

    @app.post("/api/mark")
    def mark(payload: MarkPayload) -> dict[str, Any]:
        """Set stars and/or a colour label, independent of the decision."""
        _require_loaded()
        if ctx.scoring_state["running"]:
            raise HTTPException(status_code=409, detail="scoring in progress; marks disabled")
        photos = []
        for rp in payload.rel_paths:
            photo = ctx.photo_index.get(rp)
            if photo is None:
                raise HTTPException(status_code=404, detail=f"photo not found: {rp}")
            photos.append(photo)
        for photo in photos:
            if payload.rating is not None:
                if payload.rating:
                    photo["rating"] = payload.rating
                else:
                    photo.pop("rating", None)
            if payload.label is not None:
                if payload.label:
                    photo["label"] = payload.label
                else:
                    photo.pop("label", None)
        with ctx.save_lock:
            db.save(ctx.db_path, ctx.data)
        return {"photos": [{"rel_path": p["rel_path"], "rating": p.get("rating", 0),
                            "label": p.get("label")} for p in photos]}

    @app.post("/api/decide/bulk")
    def decide_bulk(payload: BulkDecidePayload) -> dict[str, Any]:
        _require_loaded()
        if ctx.scoring_state["running"]:
            raise HTTPException(status_code=409, detail="scoring in progress; decisions disabled")
        now = datetime.now().isoformat() if payload.decision else None
        for rp in payload.rel_paths:
            photo = ctx.photo_index.get(rp)
            if photo is None:
                raise HTTPException(status_code=404, detail=f"photo not found: {rp}")
            photo["decision"] = payload.decision
            photo["decided_at"] = now
        with ctx.save_lock:
            db.save(ctx.db_path, ctx.data)
        return {"updated": len(payload.rel_paths), "decided_at": now}

    @app.post("/api/decide/restore")
    def restore_decisions(payload: RestoreDecisionsPayload) -> dict[str, Any]:
        """Undo a bulk decision: every photo back to the decision it had, with
        the time it was made, rather than all of them to one."""
        _require_loaded()
        if ctx.scoring_state["running"]:
            raise HTTPException(status_code=409, detail="scoring in progress; decisions disabled")
        for entry in payload.decisions:
            photo = ctx.photo_index.get(entry.rel_path)
            if photo is None:
                raise HTTPException(status_code=404, detail=f"photo not found: {entry.rel_path}")
        for entry in payload.decisions:
            photo = ctx.photo_index[entry.rel_path]
            photo["decision"] = entry.decision
            photo["decided_at"] = entry.decided_at
        with ctx.save_lock:
            db.save(ctx.db_path, ctx.data)
        return {"updated": len(payload.decisions)}

    # ----- scoring ---------------------------------------------------

    @app.post("/api/score")
    def start_score(payload: ScorePayload | None = None) -> dict[str, Any]:
        _require_loaded()
        with ctx.score_lock:
            if ctx.scoring_state["running"]:
                raise HTTPException(status_code=409, detail="scoring already running")
            ctx.scoring_state.update(
                running=True, phase="scoring", idx=0, total=0, current=None,
                started_at=datetime.now().isoformat(), ended_at=None, error=None,
                cancel=False, cancelled=False,
            )

        with ctx.save_lock:
            db.save(ctx.db_path, ctx.data)

        with_faces = payload.with_faces if payload else False
        bracket_groups = payload.bracket_groups if payload else None
        hdr_look = payload.hdr_look if payload else None
        subject_classes = payload.subject_classes if payload else None
        if subject_classes is not None:
            subject_classes = objects_mod.resolve_classes(subject_classes)

        def progress_cb(i: int, total: int, current: str | None) -> None:
            _stop_if_asked(ctx.scoring_state)
            ctx.scoring_state["idx"] = i
            ctx.scoring_state["total"] = total
            ctx.scoring_state["current"] = current

        def runner() -> None:
            try:
                from .scorer import run_scoring
                run_scoring(
                    ctx.photo_root,
                    ctx.data["jpeg_subdir"],
                    ctx.db_path,
                    with_faces=with_faces,
                    progress_cb=progress_cb,
                    project_dir=ctx.project_dir,
                    bracket_groups=bracket_groups,
                    hdr_look=hdr_look,
                    raw_subdir=ctx.data.get("raw_subdir", ""),
                    subject_classes=subject_classes,
                    detect_faces=payload.detect_faces if payload else None,
                )
                ctx.reload_data()
                ctx.wipe_face_cache()
                # Scoring resets people[] and vehicles[] and puts every
                # person_id back to None, so a run that stopped here would hand
                # back a project whose groups had silently vanished. Grouping is
                # the cheap half; do it now rather than making it a second button
                # someone has to know to press.
                ctx.scoring_state["phase"] = "grouping"
                ctx.scoring_state.update(idx=0, total=0, current=None)

                def cluster_cb(phase: str, idx: int, total: int) -> None:
                    _stop_if_asked(ctx.scoring_state)
                    ctx.scoring_state["current"] = phase
                    ctx.scoring_state["idx"] = idx
                    ctx.scoring_state["total"] = total

                _run_clustering(_cluster_settings(), cluster_cb)
                ctx.reload_data()
                ctx.wipe_face_cache()
            except Stopped:
                # Scoring writes picks.json only at its end, so a stop there
                # leaves the project as it was; one during grouping leaves the
                # new scores with their groups to be made again.
                ctx.scoring_state["cancelled"] = True
                ctx.reload_data()
            except Exception as exc:
                ctx.scoring_state["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                ctx.scoring_state["running"] = False
                ctx.scoring_state["phase"] = None
                ctx.scoring_state["ended_at"] = datetime.now().isoformat()

        threading.Thread(target=runner, daemon=True).start()
        return {"started": True}

    @app.get("/api/score/status")
    def score_status() -> dict[str, Any]:
        return ctx.scoring_state

    @app.post("/api/score/cancel")
    def score_cancel() -> dict[str, Any]:
        """Stop a re-score at the next photo."""
        if ctx.scoring_state["running"]:
            ctx.scoring_state["cancel"] = True
        return {"stopping": ctx.scoring_state["running"]}

    @app.post("/api/open/cancel")
    def open_cancel() -> dict[str, Any]:
        """Stop opening a project, scoring included, at the next photo."""
        if ctx.opening_state["running"]:
            ctx.opening_state["cancel"] = True
        return {"stopping": ctx.opening_state["running"]}

    @app.post("/api/hdr/preview")
    def hdr_preview(payload: HdrPreviewPayload) -> Response:
        """Fuse a bracket and apply the given look — drives the live look-tuner.
        The fused array is cached (single entry) so dragging the sliders only
        re-grades instead of re-fusing."""
        _require_loaded()
        if len(payload.members) < 2:
            raise HTTPException(status_code=400, detail="need at least 2 frames")
        member_paths = [ctx.jpeg_root / m for m in payload.members]
        for p in member_paths:
            if not p.is_file():
                raise HTTPException(status_code=404, detail=f"missing frame: {p.name}")
        key = tuple(sorted(payload.members))
        if ctx.hdr_fuse_cache is None or ctx.hdr_fuse_cache[0] != key:
            ctx.hdr_fuse_cache = (key, hdr.fuse(member_paths, max_edge=1400))
        graded = hdr.grade(ctx.hdr_fuse_cache[1], payload.look)
        buf = io.BytesIO()
        Image.fromarray(graded).save(buf, "JPEG", quality=86)
        return Response(content=buf.getvalue(), media_type="image/jpeg",
                        headers={"Cache-Control": "no-store"})

    # ----- editing ---------------------------------------------------

    @app.post("/api/edit/prefetch")
    def edit_prefetch(payload: PrefetchPayload) -> dict[str, Any]:
        """Decode the preview base of the photos either side of the one being
        edited, in the background, while it is looked at. Stepping to one then
        finds its decode done, or waits for the one under way, instead of
        starting it: 0.1 s of a JPEG's open and 0.4 of a RAW's."""
        _require_loaded()
        rels = payload.rel_paths[:PREFETCH_MAX]
        for rel in rels:
            if ctx.photo_index.get(rel) is None:
                raise HTTPException(status_code=404, detail=f"photo not found: {rel}")
        for rel in rels:
            if not ctx.source_path(rel).is_file():
                continue    # nothing to decode; opening it says why
            # A decode that fails here is logged with its traceback, then
            # raised again when the photo is opened.
            ctx.prefetch_pool.submit(ctx.warm, rel).add_done_callback(
                lambda f: f.result())
        return {"queued": rels}

    @app.post("/api/edit/preview")
    def edit_preview(payload: EditPreviewPayload) -> Response:
        """Render the given edit onto a cached copy of the photo and return a
        JPEG — drives the live editor. The decoded base is LRU-cached so slider
        drags only re-grade (mirrors /api/hdr/preview).

        With no `roi` this is the fit view: the whole frame at EDIT_PREVIEW_EDGE.
        With one, it is the 1:1 view: the requested window cut from the
        full-resolution original, so zooming in shows real detail instead of an
        upscaled preview.
        """
        _require_loaded()
        if ctx.photo_index.get(payload.rel_path) is None:
            raise HTTPException(status_code=404, detail="photo not found")
        started = time.perf_counter()
        payload = payload.model_copy(update={"edit": ctx.developed(payload.rel_path, payload.edit) or {}})
        fit_edit = payload.edit
        if payload.skip_crop:   # the crop tool drags its box over the whole frame
            fit_edit = {**editing.normalize(payload.edit), "crop": None}
        if payload.roi is None:
            # Graded whole, then cropped — the same order `render` uses for an
            # export, so the fit view is what the file will be.
            # A settled render reuses the cached corrected frame, and so do the
            # drafts of a drag that leaves the optics as they were. The drafts of
            # one that moves them are small enough to correct on the fly. The
            # optics keep the frame's size, so the decode says which this is
            # without building a corrected frame the draft would not use.
            rel = payload.rel_path
            edge = max(ctx.get_source_base(rel, fit_edit).shape[:2])
            draft = bool(payload.max_edge) and payload.max_edge < edge
            moving = draft and not ctx.optics_held(rel, fit_edit)
            fit = not draft and bool(payload.fit_edge) and payload.fit_edge < edge
            if payload.sharp:
                assert not payload.max_edge and payload.fit_edge, "a sharp render is a settled one, sized"
                sharp_edge = min(payload.fit_edge, EDIT_ZOOM_MAX_OUT)
                base, which = ctx.get_sharp_base(rel, fit_edit, sharp_edge), f"sharp@{sharp_edge}"
            elif moving:
                base, which = ctx.get_draft_base(rel, fit_edit, payload.max_edge), f"draft@{payload.max_edge}"
            elif draft:
                base, which = ctx.get_fit_base(rel, fit_edit, payload.max_edge), f"fit@{payload.max_edge}"
            elif fit:
                base, which = ctx.get_fit_base(rel, fit_edit, payload.fit_edge), f"fit@{payload.fit_edge}"
            else:
                base, which = ctx.get_render_base(rel, fit_edit), "corrected"
            analysis = ctx.analysis_edit(rel, fit_edit, draft)
            frame = ctx.pixel_size(rel)
            out = editing.render(base, fit_edit, optics=moving, frame_size=frame,
                                 cache_key=f"{rel}|{which}",
                                 **_render_inputs(ctx, rel, fit_edit, analysis))
        else:
            out = _render_roi(ctx, payload)
        buf = io.BytesIO()
        Image.fromarray(out).save(buf, "JPEG", quality=88)
        # What the frame is now, at full resolution. Straightening and cropping
        # change it, and the client lays the overlay and the 1:1 view out against
        # it — reported rather than recomputed in JS so there is one copy of the
        # arithmetic.
        # The photo's own size, not the frame it was scored on: a RAW's is its
        # preview, and the crop's pixels and the 1:1 view were read off that.
        src_w, src_h = ctx.pixel_size(payload.rel_path) or (out.shape[1], out.shape[0])
        uncropped = {**editing.normalize(payload.edit), "crop": None}
        shown = uncropped if payload.skip_crop else payload.edit
        fw, fh = editing.geometry_size(src_w, src_h, shown)
        # How to get from a point on the original frame to the same point on what
        # is displayed. Masks are positioned against the original, so the editor
        # needs this to draw their guides on the right piece of the photo.
        xform = editing.geometry_norm_matrix(src_w, src_h, shown)
        # Two sizes, because they answer different questions: X-Frame-Size is what
        # is on screen right now (the overlay and the 1:1 view measure against it),
        # X-Frame-Full is the straightened frame before cropping, which is what a
        # crop box's own coordinates are fractions of.
        cw, ch = editing.geometry_size(src_w, src_h, uncropped)
        # Where the faces are in this render, when a body's new shape has moved them.
        portrait, boxes = editing.normalize(payload.edit)["portrait"], None
        if portrait_mod.shapes_body(portrait):
            boxes = reshape_mod.boxes(portrait, ctx.portrait_faces(payload.rel_path, payload.edit), src_w, src_h)
        return Response(content=buf.getvalue(), media_type="image/jpeg",
                        headers={"Cache-Control": "no-store",
                                 "X-Frame-Size": f"{fw}x{fh}",
                                 "X-Frame-Full": f"{cw}x{ch}",
                                 "X-Mask-Xform": ",".join(f"{v:.8f}" for v in xform),
                                 **({"X-Face-Boxes": json.dumps([[round(v, 5) for v in b] for b in boxes])}
                                    if boxes else {}),
                                 "X-Render-Ms": f"{(time.perf_counter() - started) * 1000:.0f}"})

    # ----- looks (colour LUTs) --------------------------------------

    def _store_look(params: dict[str, Any]) -> dict[str, Any]:
        norm = lut_mod.normalize(params)
        if norm is None:
            raise HTTPException(status_code=400,
                                detail="this look changes nothing (an identity table)")
        key = lut_mod.table_key(norm)
        userstate.save_lut(key, norm)
        return {"key": key, "name": norm["name"], "dim": norm["dim"], "size": norm["size"]}

    @app.get("/api/luts")
    def list_looks() -> dict[str, Any]:
        return {"luts": userstate.list_luts()}

    @app.post("/api/luts/import")
    def import_look(payload: LutImportPayload) -> dict[str, Any]:
        """Add a .cube to the look library. The file is parsed strictly: one
        that is not a LUT is refused with the line that is wrong."""
        # The parser validates with asserts, which name the offending line. A
        # file someone picked is input, not a bug, so those reach them as a 400.
        try:
            cube = lut_mod.parse_cube(payload.text)
        except (AssertionError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"not a usable .cube: {exc}") from exc
        name = cube["title"] or Path(payload.name).stem or "Imported look"
        return _store_look(lut_mod.params_from_cube(cube, name=name))

    @app.post("/api/luts/match")
    def match_look(payload: LutMatchPayload) -> dict[str, Any]:
        """Fit a look that moves one photo's colours towards another's.

        The source is taken ungraded, because the look is applied under the
        sliders, before any grading, on the frame its edit corrects. The reference
        is taken as it is edited, cropped and all, since matching to how it looks
        is the point.
        """
        _require_loaded()
        for rel in (payload.rel_path, payload.reference):
            if ctx.photo_index.get(rel) is None:
                raise HTTPException(status_code=404, detail=f"photo not found: {rel}")
        if payload.rel_path == payload.reference:
            raise HTTPException(status_code=400, detail="pick a different photo to match to")
        ref_edit = ctx.developed(payload.reference, ctx.photo_index[payload.reference].get("edit"))
        reference = editing.render(
            ctx.get_render_base(payload.reference, ref_edit), ref_edit, optics=False,
            with_watermark=False, **_render_inputs(ctx, payload.reference, ref_edit))
        source = ctx.get_corrected_base(payload.rel_path, payload.edit)
        params = lut_mod.fit_from_reference(
            source.astype(np.float32) / 255.0, reference.astype(np.float32) / 255.0,
            name=f"Match to {Path(payload.reference).stem}"[:lut_mod.NAME_MAX])
        return _store_look(params)

    @app.post("/api/luts/delete")
    def delete_look(payload: LutKeyPayload) -> dict[str, Any]:
        """Remove a look from the library. Projects that use it keep their own
        copy, so nothing already edited changes."""
        userstate.delete_lut(payload.key)
        return {"luts": userstate.list_luts()}

    # ----- red eye ----------------------------------------------------
    # Both measure the photo as shot: red-eye is a repair to the capture and
    # runs before any grading, so the grade must not be what it looks at.

    def _eye_frame(rel: str, edit: dict[str, Any] | None) -> np.ndarray:
        if ctx.photo_index.get(rel) is None:
            raise HTTPException(status_code=404, detail="photo not found")
        return ctx.get_corrected_base(rel, edit).astype(np.float32) / 255.0

    @app.post("/api/edit/redeye/detect")
    def redeye_detect(payload: RedeyeFindPayload) -> dict[str, Any]:
        """Human red-eye, found automatically. Eyes are located geometrically
        first, so a red jumper or a brake light is never looked at."""
        _require_loaded()
        return {"corrections": redeye_mod.detect(_eye_frame(payload.rel_path, payload.edit))}

    @app.post("/api/edit/redeye/region")
    def redeye_region(payload: RedeyeRegionPayload) -> dict[str, Any]:
        """Verify and tighten a circle drawn over one eye, or say there is
        nothing there to fix. The only way in for pet eye."""
        _require_loaded()
        found = redeye_mod.detect_in_region(_eye_frame(payload.rel_path, payload.edit), payload.cx,
                                            payload.cy, payload.r, payload.kind)
        return {"correction": found}

    @app.post("/api/edit/faces")
    def portrait_face_boxes(payload: FacesPayload) -> dict[str, Any]:
        """The faces the portrait panel would work on, as boxes on the corrected
        frame, so the panel can say how many and show where, and whether the project
        has their eyes down as shut."""
        _require_loaded()
        photo = ctx.photo_index.get(payload.rel_path)
        if photo is None:
            raise HTTPException(status_code=404, detail="photo not found")
        out = []
        for f in ctx.faces_for(payload.rel_path, payload.edit):
            known = _project_face(ctx, payload.rel_path, payload.edit, f["box"])
            eyes = None if known is None else photo["faces"][known].get("eyes")
            out.append({"box": f["box"], "shut": bool(eyes and eyes["shut"])})
        return {"faces": out}

    @app.post("/api/edit/blemishes")
    def portrait_blemishes(payload: FacesPayload) -> dict[str, Any]:
        """Spot heals for the blemishes on every face, found at full resolution
        (on the preview a blemish is a pixel or two). Returned, not applied: the
        editor adds them to the healing list, where each can be removed."""
        _require_loaded()
        if ctx.photo_index.get(payload.rel_path) is None:
            raise HTTPException(status_code=404, detail="photo not found")
        return {"ops": ctx.blemishes(payload.rel_path, payload.edit),
                "faces": len(ctx.faces_for(payload.rel_path, payload.edit))}

    def _for_eyes(payload: EyesPayload) -> None:
        _require_loaded()
        if ctx.photo_index.get(payload.rel_path) is None:
            raise HTTPException(status_code=404, detail="photo not found")
        if not facemesh.is_ready():
            raise ModelMissing(facemesh.PACK)

    @app.post("/api/edit/eyes")
    def eyes_elsewhere(payload: EyesPayload) -> dict[str, Any]:
        """The photos a face could take its eyes from: the same person with the eyes
        open, near enough the same pose. Best first, each with a picture to choose by."""
        _for_eyes(payload)
        return _frames_with_eyes(ctx, payload.rel_path, payload.edit, payload.face)

    @app.post("/api/edit/eyes/open")
    def open_eyes(payload: OpenEyesPayload) -> dict[str, Any]:
        """The heal that gives a face the eyes it has in another photo, for the editor
        to add to the photo's own like any other. Nothing is saved to the edit here."""
        _for_eyes(payload)
        if ctx.photo_index.get(payload.source) is None:
            raise HTTPException(status_code=404, detail="photo not found")
        return {"op": _open_eyes(ctx, payload)}

    # ----- optional models -------------------------------------------

    def _pack(pack_id: str) -> modelstore.Pack:
        if pack_id not in modelstore.PACKS:
            raise HTTPException(status_code=404, detail=f"no such model: {pack_id}")
        return modelstore.PACKS[pack_id]

    @app.get("/api/models")
    def list_models() -> dict[str, Any]:
        return {"models": [downloads.status(k) for k in modelstore.PACKS]}

    @app.get("/api/models/{pack_id}")
    def model_status(pack_id: str) -> dict[str, Any]:
        _pack(pack_id)
        return downloads.status(pack_id)

    @app.post("/api/models/{pack_id}/download")
    def download_model(pack_id: str, payload: ModelDownloadPayload) -> dict[str, Any]:
        """Start (or resume) a pack's download in the background; poll its
        status for progress. A pack whose licence carries use restrictions is
        only downloaded once they have been accepted, and the acceptance is
        recorded. Asking for a download is asking for the feature, so it is
        switched on too."""
        pack = _pack(pack_id)
        if pack.terms and not userstate.get_model_terms(pack_id):
            if not payload.accept_terms:
                raise HTTPException(status_code=400, detail="the licence's use restrictions must be accepted first")
            modelstore.accept_terms(pack_id)
        if pack.switchable:
            userstate.set_model_on(pack_id, True)
        downloads.start(pack_id)
        return downloads.status(pack_id)

    @app.post("/api/models/{pack_id}/cancel")
    def cancel_model(pack_id: str) -> dict[str, Any]:
        _pack(pack_id)
        downloads.cancel(pack_id)
        return downloads.status(pack_id)

    @app.post("/api/models/{pack_id}/delete")
    def delete_model(pack_id: str) -> dict[str, Any]:
        """Delete a pack's files (a partial download too). The feature stays
        where it is in the editor and asks for the download again."""
        _pack(pack_id)
        if downloads.status(pack_id)["state"] == "downloading":
            raise HTTPException(status_code=409, detail="cancel the download first")
        aifill_mod.release()
        genfill_mod.release()
        denoise_mod.release()
        facemesh.release()
        pose.release()
        clickmask.release()
        modelstore.delete(pack_id)
        return downloads.status(pack_id)

    @app.post("/api/models/{pack_id}/memory")
    def model_memory(pack_id: str, payload: ModelMemoryPayload) -> dict[str, Any]:
        """Whether a model stays loaded between uses: automatic by this
        machine's memory, always, or freed after each use."""
        _pack(pack_id)
        userstate.set_model_memory(pack_id, payload.mode)
        if not modelstore.keep_loaded(pack_id):
            genfill_mod.release()
        return downloads.status(pack_id)

    @app.post("/api/models/{pack_id}/on")
    def switch_model(pack_id: str, payload: ModelOnPayload) -> dict[str, Any]:
        pack = _pack(pack_id)
        if not pack.switchable:
            raise HTTPException(status_code=400, detail=f"{pack.title} cannot be switched off")
        userstate.set_model_on(pack_id, payload.on)
        if not payload.on:
            {"genfill": genfill_mod, "aifill": aifill_mod, "denoise": denoise_mod}[pack_id].release()
        return downloads.status(pack_id)

    # ----- AI denoise ------------------------------------------------

    @app.post("/api/edit/denoise")
    def edit_denoise(payload: DenoisePayload) -> dict[str, Any]:
        """Have a RAW's denoised frame ready, so that the renders after this
        find it: from disk, or made now, which is seconds on Apple silicon and
        the better part of a minute on a slow processor. Answers once it is."""
        _require_loaded()
        photo = ctx.photo_index.get(payload.rel_path)
        if photo is None:
            raise HTTPException(status_code=404, detail="photo not found")
        if photo.get("type") != "raw":
            raise HTTPException(status_code=400, detail="AI denoise works on a RAW's own data, and this is not one")
        started = time.perf_counter()
        ctx.get_source_base(payload.rel_path, {"ai_denoise": 100})
        return {"ready": True, "seconds": round(time.perf_counter() - started, 1)}

    @app.get("/api/edit/denoise/progress")
    def edit_denoise_progress(rel_path: str) -> dict[str, Any]:
        """How far along a photo's denoised frame is, still at the start while it
        waits for another photo's to be done. Not running once it is there."""
        done, total = ctx.denoising.get(rel_path, (0, 0))
        return {"running": total > 0, "done": done, "total": total}

    # What each running fill with a job name is doing, for the progress bar.
    # A generative fill takes 15 to 22 seconds, and a stroke on the photo that
    # just sits there reads as nothing happening.
    fill_jobs: dict[str, dict[str, Any]] = {}
    fill_jobs_lock = threading.Lock()

    @app.get("/api/edit/fill/progress")
    def fill_progress(job: str) -> dict[str, Any]:
        """How far along a named fill is: its stage, the fraction done and the
        fraction done once that stage ends. `running` is false once it has
        answered, or for a name never seen."""
        with fill_jobs_lock:
            got = fill_jobs.get(job)
            if got is None:
                return {"running": False}
            return {"running": True, **got}

    @app.post("/api/edit/fill")
    def ai_fill(payload: FillPayload) -> dict[str, Any]:
        """Make the patches for AI heals and keep them beside the project.

        Each stroke comes in as a heal or a spot; its patch is made on the
        full-resolution frame with the edit's lens corrections, and the
        operations go back with their names and places, for the editor to add
        to the photo's heals like any other. Nothing is saved to the edit here."""
        _require_loaded()
        if ctx.photo_index.get(payload.rel_path) is None:
            raise HTTPException(status_code=404, detail="photo not found")
        if not modelstore.usable(payload.model):
            raise HTTPException(status_code=409, detail=f"{modelstore.PACKS[payload.model].title} "
                                                        "is not downloaded or is switched off")
        ops = [healing_mod.normalize_op({**raw, "method": "ns", "fill": None}) for raw in payload.ops]
        if not ops or any(op is None or op["kind"] not in ("heal", "spot") for op in ops):
            raise HTTPException(status_code=400, detail="an AI fill is a heal or a spot")
        job = payload.job
        if job is not None:
            with fill_jobs_lock:
                assert job not in fill_jobs, f"fill job {job!r} is already running"
                fill_jobs[job] = {"stage": "preparing the photo", "fraction": 0.0, "until": 0.0}

        def report(k: int):
            """Progress for the k-th of the request's strokes, as a share of all of them."""
            def on(stage: str, done: float, until: float) -> None:
                if job is None:
                    return
                with fill_jobs_lock:
                    fill_jobs[job].update(stage=stage, fraction=(k + done) / len(ops),
                                          until=(k + until) / len(ops))
            return on

        try:
            # As the photo is shown: a patch drawn to match the noise of the
            # plain decode would stand out from a denoised one.
            full = srgb_mod.to_u8(srgb_mod.mix(ctx.full_layers(payload.rel_path, payload.edit)))
            made = []
            for k, op in enumerate(ops):
                if payload.model == "aifill":
                    patch, box = aifill_mod.make_fill(full, op)
                else:
                    patch, box = genfill_mod.make_fill(full, op, seed=payload.seed, progress=report(k))
                made.append({**op, "method": healing_mod.AI_METHOD,
                             "fill": {"id": ctx.keep_fill(patch, box), "box": box, "model": payload.model}})
            if payload.model == "genfill" and not modelstore.keep_loaded("genfill"):
                genfill_mod.release()       # give its gigabytes back until the next one
            return {"ops": made}
        finally:
            if job is not None:
                with fill_jobs_lock:
                    fill_jobs.pop(job, None)

    @app.get("/api/lens")
    def lens_info(rel_path: str) -> dict[str, Any]:
        """The lens a photo was taken through, and what its file says of it: how far
        it bends lines, how much light the corners lack and how far colours part, or
        None for a photo whose file says nothing."""
        _require_loaded()
        if ctx.photo_index.get(rel_path) is None:
            raise HTTPException(status_code=404, detail="photo not found")
        data = ctx.lens_data(rel_path)
        return {"name": ctx.photo_meta(rel_path)["lens"],
                "data": None if data is None else {
                    "distortion": round(data.distortion, 2), "stops": round(data.stops, 2),
                    "fringing": round(data.fringing, 3)}}

    @app.post("/api/edit/upright")
    def upright(payload: UprightPayload) -> dict[str, Any]:
        """Estimate a perspective from the photo's own lines, once.

        Returned as manual values with `upright` off, so the editor puts them on
        the sliders and the edit stores numbers: resolving the request at every
        render would re-measure on each size of the frame, and the preview and
        the export could then disagree. Measured after the lens correction, since
        distortion bends the lines this reads.

        "level" is returned as a tilt, not a perspective rotate, as transform.py
        advises: tilt crops back to the largest level rectangle rather than
        needing a zoom.
        """
        _require_loaded()
        if ctx.photo_index.get(payload.rel_path) is None:
            raise HTTPException(status_code=404, detail="photo not found")
        lens_only = {**editing.optics_of(payload.edit), "transform": None}
        base = ctx.get_corrected_base(payload.rel_path, lens_only)
        est = transform_mod.estimate_upright(base, payload.mode)
        if payload.mode == "level":
            return {"tilt": round(float(est["rotate"]), 2), "transform": None,
                    "found": abs(est["rotate"]) > 1e-3}
        found = not transform_mod.is_neutral({**est, "scale": 100.0})
        return {"tilt": None, "transform": transform_mod.normalize(est), "found": found}

    @app.post("/api/edit/vignette")
    def estimate_vignette(payload: VignettePayload) -> dict[str, Any]:
        """Measure the vignette the photo already has (lens.estimate_vignetting),
        once, and return the Vignetting and Midpoint that undo it.

        Read off the preview decode with only what the RAW's file takes out done
        to it, the frame the sliders are applied to: a vignette is a falloff of the
        light that reached the sensor, and this is what is left of it. As with
        Upright, the editor puts the numbers on the sliders and the edit stores
        them, so every render agrees.
        """
        _require_loaded()
        if ctx.photo_index.get(payload.rel_path) is None:
            raise HTTPException(status_code=404, detail="photo not found")
        base = ctx.get_corrected_base(payload.rel_path, editing.before(payload.edit))
        return lens_mod.estimate_vignetting(base.astype(np.float32) / 255.0)

    @app.post("/api/edit")
    def save_edit(payload: EditSavePayload) -> dict[str, Any]:
        _require_loaded()
        if ctx.scoring_state["running"]:
            raise HTTPException(status_code=409, detail="scoring in progress; edits disabled")
        photo = ctx.photo_index.get(payload.rel_path)
        if photo is None:
            raise HTTPException(status_code=404, detail="photo not found")
        _keep_lut(ctx, payload.edit)
        _apply_edit_to_photo(photo, ctx.fitted(payload.rel_path, payload.edit))
        with ctx.save_lock:
            db.save(ctx.db_path, ctx.data)
        _prebuild_thumbs(ctx, [payload.rel_path])
        return _photo_wire(photo)

    def _bulk_photos(payload: EditBulkPayload) -> list[dict[str, Any]]:
        """The photos a bulk change names, every one checked before any is
        touched."""
        _require_loaded()
        if ctx.scoring_state["running"]:
            raise HTTPException(status_code=409, detail="scoring in progress; edits disabled")
        for rp in payload.rel_paths:
            if ctx.photo_index.get(rp) is None:
                raise HTTPException(status_code=404, detail=f"photo not found: {rp}")
        if payload.slot is not None and not 0 <= payload.slot < EDIT_SLOTS:
            raise HTTPException(
                status_code=400,
                detail=f"slot must be 0..{EDIT_SLOTS - 1}, got {payload.slot}")
        _bringable(payload.parts or [])
        if payload.match_to is not None:
            if payload.preset_id is not None:
                raise HTTPException(status_code=400, detail="a preset has no photo to match to")
            if ctx.photo_index.get(payload.match_to) is None:
                raise HTTPException(status_code=404, detail=f"photo not found: {payload.match_to}")
        return [ctx.photo_index[rp] for rp in payload.rel_paths]

    def _edit_entry(photo: dict[str, Any]) -> dict[str, Any]:
        return {"rel_path": photo["rel_path"], "edit": photo.get("edit"),
                "edited_at": photo.get("edited_at"), "edit_slots": photo.get("edit_slots")}

    @app.post("/api/edit/bulk/check")
    def check_bulk_edit(payload: EditBulkPayload) -> dict[str, Any]:
        """Which of the photos a bulk change names already have work it would
        land on, and what it takes from each, so the dialog can say so before
        anything is saved. Into each photo's own edit: every photo with one,
        and the parts the change replaces (`presets.replaced_parts`), none when
        it is laid on top. Into a slot, where the photos' own edits are not
        touched: every photo whose slot already holds a version, as "version".

        A preset is worked out without the photo (`presets.replaced_by`): its
        Auto light and Keep brightness take a decode and a dozen renders each,
        and the check is for before Apply, not as long as it."""
        photos = _bulk_photos(payload)
        preset = _preset(payload.preset_id) if payload.preset_id else None
        landed: list[dict[str, Any]] = []
        for photo in photos:
            if payload.slot is not None:
                rack = list(photo.get("edit_slots") or []) + [None] * EDIT_SLOTS
                if rack[payload.slot] is not None:
                    landed.append({"rel_path": photo["rel_path"], "replaces": ["version"]})
                continue
            own = photo.get("edit")
            if editing.is_empty(own):
                continue
            if preset is not None:
                replaces = presets_mod.replaced_by(own, preset, payload.amount)
            elif payload.parts is not None:
                replaces = presets_mod.replaced_parts(
                    own, presets_mod.bring(own, payload.edit, payload.parts, payload.rest))
            elif payload.mode == "add":
                replaces = presets_mod.replaced_parts(own, editing.merge_additive(own, payload.edit))
            else:
                replaces = presets_mod.replaced_parts(
                    own, _keep_own(editing.normalize(payload.edit), own))
            if payload.match_to not in (None, photo["rel_path"]):
                # Taken as changed without being worked out: that reads the photo.
                e = editing.normalize(own)
                moved = {part for part, keys in (("light", ("exposure",)), ("color", ("temp", "tint")))
                         if any(e[k] for k in keys)}
                replaces = [p for p in (*presets_mod.PARTS, *presets_mod.REPAIRS) if p in moved or p in replaces]
            landed.append({"rel_path": photo["rel_path"], "replaces": replaces})
        return {"edited": landed}

    @app.post("/api/edit/bulk")
    def bulk_edit(payload: EditBulkPayload) -> dict[str, Any]:
        photos = _bulk_photos(payload)
        clear_slot = (payload.slot is not None and payload.preset_id is None and payload.parts is None
                      and payload.mode == "replace" and not payload.edit)
        preset = _preset(payload.preset_id) if payload.preset_id else None
        matched = ctx.matched(payload.match_to, payload.edit, payload.rel_paths) if payload.match_to else {}
        # Each photo as it was, for the Undo that follows.
        before = [_edit_entry(photo) for photo in photos]
        skipped: dict[str, list[str]] = {}
        for photo in photos:
            rp = photo["rel_path"]
            if clear_slot:
                _write_slot(photo, payload.slot, None)
                continue
            if preset is not None:
                edit, left_out = _apply_preset(rp, photo.get("edit"), preset, payload.amount)
                if left_out:
                    skipped[rp] = left_out
            elif payload.parts is not None:
                edit, left_out = _bring(rp, photo.get("edit"), payload.edit, payload.parts, payload.rest)
                if left_out:
                    skipped[rp] = left_out
            elif payload.mode == "add":
                edit = ctx.lens_held(rp, photo.get("edit"),
                                     editing.merge_additive(photo.get("edit"), payload.edit),
                                     None if lens_mod.is_neutral((payload.edit or {}).get("lens")) else payload.edit)
            else:
                edit = ctx.fitted(rp, _keep_own(editing.normalize(payload.edit), photo.get("edit")))
            if rp in matched:
                edit = matching.with_fit(edit, matched[rp])
            _keep_lut(ctx, edit)
            if payload.slot is None:
                _apply_edit_to_photo(photo, edit)
            else:
                # As the editor's own slot save has it; the photo renders as before.
                _write_slot(photo, payload.slot, {
                    "edit": editing.normalize(edit), "saved_at": datetime.now().isoformat(),
                    "name": payload.slot_name[:40]})
        with ctx.save_lock:
            db.save(ctx.db_path, ctx.data)
        if payload.slot is None:
            _prebuild_thumbs(ctx, list(payload.rel_paths))
        # Each photo as it now is: a preset lands differently on each (its own
        # auto tone, the layers it has nothing for), so the grid is told rather
        # than left to work it out.
        return {"updated": len(payload.rel_paths), "skipped": skipped, "before": before,
                "photos": {rp: _photo_wire(ctx.photo_index[rp]) for rp in payload.rel_paths}}

    @app.post("/api/edit/bring")
    def bring_edit(payload: EditBringPayload) -> dict[str, Any]:
        """The look of a finished photo on the one in the editor, matched to its light:
        what "Apply to more" does to each photo, for one, and nothing saved."""
        _require_loaded()
        for rp in (payload.rel_path, payload.source):
            if ctx.photo_index.get(rp) is None:
                raise HTTPException(status_code=404, detail=f"photo not found: {rp}")
        finished = ctx.photo_index[payload.source].get("edit")
        parts = _bringable(payload.parts) if payload.parts is not None else \
            [p for p in presets_mod.modified_parts(finished) if p not in presets_mod.PHOTO_OWN]
        edit, skipped = _bring(payload.rel_path, payload.edit, finished or {}, parts, payload.rest)
        if payload.match and payload.source != payload.rel_path:
            fit = ctx.matched(payload.source, finished, [payload.rel_path])[payload.rel_path]
            edit = matching.with_fit(edit, fit)
        return {"edit": edit, "skipped": skipped, "parts": parts}

    @app.post("/api/edit/restore")
    def restore_edits(payload: RestoreEditsPayload) -> dict[str, Any]:
        """Undo a bulk change: each photo's edit, its time stamp and its slots
        put back exactly as `/api/edit/bulk` handed them over. Not renormalized,
        so an edit stored in an older shape comes back in it, as it was."""
        _require_loaded()
        if ctx.scoring_state["running"]:
            raise HTTPException(status_code=409, detail="scoring in progress; edits disabled")
        for entry in payload.photos:
            if ctx.photo_index.get(entry.rel_path) is None:
                raise HTTPException(status_code=404, detail=f"photo not found: {entry.rel_path}")
        for entry in payload.photos:
            photo = ctx.photo_index[entry.rel_path]
            for key in ("edit", "edited_at", "edit_slots"):
                value = getattr(entry, key)
                if value is None:
                    photo.pop(key, None)
                else:
                    photo[key] = value
        with ctx.save_lock:
            db.save(ctx.db_path, ctx.data)
        rels = [entry.rel_path for entry in payload.photos]
        _prebuild_thumbs(ctx, rels)
        return {"photos": {rp: _photo_wire(ctx.photo_index[rp]) for rp in rels}}

    @app.post("/api/edit/quick")
    def quick_edit(payload: QuickEditPayload) -> dict[str, Any]:
        """Lightroom's Quick Develop, for the culling screen: a step on many
        photos at once is relative, so +1/3 EV adds a third of a stop to each
        photo's own exposure, whatever it was at, and no photo's other settings
        move. `to` sets a slider outright (the culling panel's reset of one).
        Auto is `presets.AUTO_LIGHT`'s: exposure, contrast, whites and blacks
        from each photo's own auto tone, the rest left; an edit made at an
        older process is updated first, as auto tone speaks today's.

        A photo with nothing on it starts at today's process, as the editor
        starts one; one stepped back to nothing is unedited again. What each
        photo was is handed back, for Undo (`/api/edit/restore`).

        Level is the editor's Upright Level, per photo: the roll measured from
        its lines (after its lens correction) becomes its Straighten, and a
        perspective it had goes, as each measures the roll afresh and the two
        together would turn it twice. A photo with no lines to go by is left as
        it was; `levelled` says which, with the angle each was given."""
        _require_loaded()
        if ctx.scoring_state["running"]:
            raise HTTPException(status_code=409, detail="scoring in progress; edits disabled")
        keys = set(payload.by) | set(payload.to)
        unknown = keys - (set(editing._RANGES) - editing._MODIFIER_KEYS)
        if unknown:
            raise HTTPException(status_code=400, detail=f"not a slider: {sorted(unknown)}")
        if not (keys or payload.auto or payload.level or payload.curve is not None):
            raise HTTPException(status_code=400, detail="nothing to change")
        for rp in payload.rel_paths:
            if ctx.photo_index.get(rp) is None:
                raise HTTPException(status_code=404, detail=f"photo not found: {rp}")
        photos = [ctx.photo_index[rp] for rp in payload.rel_paths]
        before = [_edit_entry(photo) for photo in photos]
        levelled: dict[str, float | None] = {}
        for photo in photos:
            own = photo.get("edit")
            e = {"pv": editing.PROCESS_VERSION} if editing.is_empty(own) else own
            e = editing.moved_up(e) if keys else editing.normalize(e)
            if payload.auto:
                e = editing.upgrade(e)
                auto = editing.auto_tone(ctx.get_corrected_base(photo["rel_path"], e))
                for k in presets_mod.AUTO_KEYS:
                    e[k] = auto[k]
            if payload.level:
                base = ctx.get_corrected_base(photo["rel_path"], {**editing.optics_of(e), "transform": None})
                roll = float(transform_mod.estimate_upright(base, "level")["rotate"])
                found = abs(roll) > 1e-3
                levelled[photo["rel_path"]] = round(roll, 2) if found else None
                if found:
                    e["tilt"], e["transform"] = round(roll, 2), None
            for k, v in payload.to.items():
                e[k] = v
            if payload.curve is not None:
                e["curve"] = editing._clean_curve(payload.curve)
            for k, d in payload.by.items():
                e[k] = e[k] + d
            for k in keys:
                lo, hi = editing._RANGES[k]
                e[k] = min(max(e[k], lo), hi)
            _apply_edit_to_photo(photo, ctx.fitted(photo["rel_path"], e))
        with ctx.save_lock:
            db.save(ctx.db_path, ctx.data)
        _prebuild_thumbs(ctx, list(payload.rel_paths))
        return {"before": before, "levelled": levelled,
                "photos": {rp: _photo_wire(ctx.photo_index[rp]) for rp in payload.rel_paths}}

    @app.post("/api/edit/upgrade")
    def upgrade_edit(payload: EditPreviewPayload) -> dict[str, Any]:
        """The given edit at the current process version (no save): the editor
        shows it, and it is saved like any other change."""
        _require_loaded()
        if ctx.photo_index.get(payload.rel_path) is None:
            raise HTTPException(status_code=404, detail="photo not found")
        return {"edit": ctx.fitted(payload.rel_path, editing.upgrade(payload.edit))}

    @app.post("/api/edit/auto")
    def auto_edit(payload: AutoTonePayload) -> dict[str, Any]:
        """Compute an auto-tone edit from the histogram; returns it (no save) so
        the client can preview and let the user tweak before applying."""
        _require_loaded()
        if ctx.photo_index.get(payload.rel_path) is None:
            raise HTTPException(status_code=404, detail="photo not found")
        return {"edit": editing.auto_tone(ctx.get_corrected_base(payload.rel_path, payload.edit))}

    @app.post("/api/edit/guide")
    def set_guide(payload: GuidePayload) -> dict[str, Any]:
        """The edit with a guide's sliders set for this photo, measured on it (see
        `guides`). Returned, not saved: the guide goes through them. `notes` name what the
        person should know of it, for the page to say."""
        _require_loaded()
        rel = payload.rel_path
        if ctx.photo_index.get(rel) is None:
            raise HTTPException(status_code=404, detail="photo not found")
        if payload.guide not in guides_mod.GUIDES:
            raise HTTPException(status_code=400, detail=f"no such guide: {payload.guide}")
        e = editing.upgrade(payload.edit)
        try:
            got = guides_mod.fit(payload.guide, e, _guide_photo(ctx, rel, e))
        except guides_mod.NotHere as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        return {"edit": ctx.fitted(rel, got.edit), "notes": got.notes}

    @app.post("/api/edit/burn-shuffle")
    def burn_shuffle(payload: AutoTonePayload) -> dict[str, Any]:
        """Burn > Shuffle: a light leak's sliders, at random, drawn towards the
        bright parts of the photo. Returned, not saved: the client sets them."""
        _require_loaded()
        if ctx.photo_index.get(payload.rel_path) is None:
            raise HTTPException(status_code=404, detail="photo not found")
        return {"leak": editing.suggest_leak(ctx.get_corrected_base(payload.rel_path, payload.edit),
                                             np.random.default_rng())}

    @app.post("/api/edit/slot")
    def save_edit_slot(payload: EditSlotPayload) -> dict[str, Any]:
        """Stash the working edit in one of the photo's slots, or clear one.

        A slot is a scratchpad, not a second edit: nothing here changes what the
        photo renders as, and `edited_at` does not move. That is exactly what
        makes slots safe to fill while trying things — the cost of a wrong turn
        becomes one click instead of the whole grade. They are written to
        `picks.json` immediately, so backing out of the editor with Cancel
        keeps them.
        """
        _require_loaded()
        if ctx.scoring_state["running"]:
            raise HTTPException(status_code=409, detail="scoring in progress; edits disabled")
        photo = ctx.photo_index.get(payload.rel_path)
        if photo is None:
            raise HTTPException(status_code=404, detail="photo not found")
        if not 0 <= payload.slot < EDIT_SLOTS:
            raise HTTPException(
                status_code=400,
                detail=f"slot must be 0..{EDIT_SLOTS - 1}, got {payload.slot}")
        rack = photo.get("edit_slots") or []
        old = rack[payload.slot] if payload.slot < len(rack) else None
        edit = None if payload.edit is None else editing.normalize(payload.edit)
        entry = None if edit is None else {
            "edit": edit,
            # Naming a slot is not saving into it: it keeps when it was filled.
            "saved_at": old["saved_at"] if old and old["edit"] == edit else datetime.now().isoformat(),
            "name": (payload.name or "")[:40],
        }
        slots = _write_slot(photo, payload.slot, entry)
        with ctx.save_lock:
            db.save(ctx.db_path, ctx.data)
        return {"rel_path": payload.rel_path, "slots": slots}

    @app.post("/api/edit/neutral")
    def neutral_pick(payload: NeutralPickPayload) -> dict[str, Any]:
        """The temp/tint that turn the clicked patch grey.

        Sampled from the ungraded base rather than from the preview the user
        clicked, which is the only way the answer can be absolute: white balance
        is the first stage of the grade, so solving on pixels that already carry
        a grade would fold the current sliders into their own replacement.
        """
        _require_loaded()
        if ctx.photo_index.get(payload.rel_path) is None:
            raise HTTPException(status_code=404, detail="photo not found")
        # Corrected, because (x, y) are fractions of the corrected frame; the
        # lens and perspective move pixels, the grade is still left out.
        base = ctx.get_corrected_base(payload.rel_path, payload.edit)
        wb = editing.neutral_wb(base, payload.x, payload.y)
        if wb is None:
            raise HTTPException(
                status_code=400,
                detail="that spot is too dark or too bright to read a white "
                       "balance from; pick something mid-grey",
            )
        return {"wb": wb}

    @app.post("/api/edit/sample")
    def colour_sample(payload: NeutralPickPayload) -> dict[str, Any]:
        """The colour at a point, for the mixer's picked colours: read off the
        ungraded base, as the white balance is, since that is what a picked
        colour selects on (see editing._apply_points)."""
        _require_loaded()
        if ctx.photo_index.get(payload.rel_path) is None:
            raise HTTPException(status_code=404, detail="photo not found")
        base = ctx.get_corrected_base(payload.rel_path, payload.edit)
        return {"color": editing.sample_color(base, payload.x, payload.y)}

    @app.post("/api/edit/heal-source")
    def heal_source(payload: HealSourcePayload) -> dict[str, Any]:
        """Where a heal or a spot copies from (`healing.find_source`), chosen
        once as it is placed, on the frame it repairs: the lens-corrected base
        with the repairs before it done. A repair the model filled is left out
        of that, as its patch is not loaded here; it is rarely under a speck of
        dust. 422 when no source fits in the frame."""
        _require_loaded()
        if ctx.photo_index.get(payload.rel_path) is None:
            raise HTTPException(status_code=404, detail="photo not found")
        img = ctx.get_corrected_base(payload.rel_path, payload.edit).astype(np.float32) / 255.0
        before = editing.normalize(payload.edit)["healing"]
        if before is not None:
            ops = [op for op in before["ops"] if op["method"] != healing_mod.AI_METHOD]
            img = healing_mod.apply_healing(img, {"ops": ops}, inplace=True)
        got = healing_mod.find_source(img, payload.op)
        if got is None:
            raise HTTPException(status_code=422, detail="no room in the frame for a source this size")
        return {"dx": got[0], "dy": got[1]}

    # ----- presets (app-global) --------------------------------------

    @app.get("/api/watermark/info")
    def watermark_info(rel_path: str | None = None) -> dict[str, Any]:
        """Everything the watermark panel needs: the styles and tokens it can
        use, the camera name catalogue, and (optionally) one photo's shooting
        info so the editor can preview real values instead of placeholders."""
        _require_loaded()
        return {
            "styles": list(watermark_mod.STYLES),
            "positions": list(watermark_mod.POSITIONS),
            "tokens": list(watermark_mod.TOKENS),
            "defaults": watermark_mod.DEFAULT_WATERMARK,
            "cameras": cameras.preset_list(),
            "meta": ctx.photo_meta(rel_path) if rel_path else None,
        }

    def _all_presets() -> list[dict[str, Any]]:
        """The user's own presets, each in today's shape (presets.upgrade), then
        the looks that ship with the app (looks.py), which are read-only."""
        return [presets_mod.upgrade(p) for p in userstate.list_presets()] + looks_mod.LOOKS

    def _preset(preset_id: str) -> dict[str, Any]:
        found = next((p for p in _all_presets() if p["id"] == preset_id), None)
        if found is None:
            raise HTTPException(status_code=404, detail=f"no preset {preset_id}")
        return found

    def _apply_preset(rel_path: str, base: dict[str, Any] | None, preset: dict[str, Any],
                      amount: float) -> tuple[dict[str, Any], list[str]]:
        """`preset` laid on `base` for this photo, and the names of the layers
        left out because the photo has nothing for them to select.

        Two things depend on the photo itself. Auto light is its own auto
        tone, from the same decode the editor's Auto reads. And an automatic
        layer the preset brings selects whatever the photo has of its group: a
        Skin layer on a photo with nobody in it would be an empty layer the
        photographer then has to find and delete (Lightroom ships a command
        for exactly that). A group counts as absent when no pixel of its field
        is above 0.5, the model's own line between more likely than not.
        Measured on three photos: with people, every group had 4 to 43 % of
        the frame above it; without (two of a chinchilla), the highest pixel
        of any person group was 0.40.
        """
        auto = (editing.auto_tone(ctx.get_corrected_base(rel_path, ctx.developed(rel_path, base)))
                if presets_mod.AUTO_LIGHT in preset["parts"] else None)

        def lay(what: dict[str, Any]) -> dict[str, Any]:
            sets_lens = "lens" in what["parts"] and amount > 0
            return ctx.lens_held(rel_path, base, presets_mod.apply(base, what, amount, auto=auto),
                                 what["edit"] if sets_lens else None)
        out = lay(preset)
        skipped = _leave_out_empty(rel_path, out, [m for m in out["masks"] if m.get("preset") == preset["id"]])
        if presets_mod.KEEP_LIGHT in preset["parts"]:
            # The brightness kept is the photo's before this preset, with
            # Auto light when the preset brings that too.
            reference = ctx.developed(rel_path, base) if auto is None else \
                lay({**preset, "parts": [presets_mod.AUTO_LIGHT]})
            out = presets_mod.keep_light(reference, out, lambda e: _measure_render(rel_path, e))
        return editing.normalize(out), skipped

    def _leave_out_empty(rel_path: str, edit: dict[str, Any], brought: list[dict[str, Any]]) -> list[str]:
        """Take the automatic layers this photo has nothing for out of `edit`, of those
        just brought to it, and name them (see `_apply_preset`)."""
        automatic = [m for m in brought if all(s["type"] == "auto" for s in editing.mask_shapes(m))]
        if not automatic:
            return []
        fields = ctx.auto_fields(rel_path, {**edit, "masks": [
            {**m, "adj": {**m["adj"], "exposure": 1.0}} for m in automatic]})
        empty = [m for m in automatic
                 if all(float(fields[g].max()) <= 0.5 for g in editing.mask_groups(m))]
        for m in empty:
            edit["masks"].remove(m)
        return [m["name"] or ", ".join(sorted(editing.mask_groups(m))) for m in empty]

    def _bring(rel_path: str, own: dict[str, Any] | None, edit: dict[str, Any], parts: list[str],
               rest: str) -> tuple[dict[str, Any], list[str]]:
        """`presets.bring` for this photo, and the layers left out as `_apply_preset` does."""
        out = ctx.lens_held(rel_path, own, presets_mod.bring(own, edit, parts, rest),
                            edit if "lens" in parts else None)
        before = editing.normalize(own)["masks"]
        return out, _leave_out_empty(rel_path, out, [m for m in out["masks"] if m not in before])

    def _bringable(parts: list[str]) -> list[str]:
        unknown = set(parts) - set(presets_mod.BRINGABLE)
        if unknown:
            raise HTTPException(status_code=400, detail=f"bad parts: {sorted(unknown)}")
        return parts

    def _measure_render(rel_path: str, edit: dict[str, Any] | None) -> np.ndarray:
        """The photo small, under its global grade: what Keep brightness
        measures. Layers, repairs, portrait work and the watermark are left out;
        a preset that keeps the brightness changes none of them."""
        e = editing.normalize(edit)
        e = {**e, "masks": [], "healing": None, "redeye": None, "portrait": None, "watermark": None}
        if e["film"] is not None:
            # Grain is zero-mean, so where it is kept off skin moves no median:
            # measured without, the brightness needs no face model.
            e["film"] = {**e["film"], "grain_skin": 0}
        base = ctx.measure_base(rel_path, e)
        # A RAW's Highlights reach further than a JPEG's; as codes it is read as one.
        base = srgb_mod.to_codes(base) if ctx.whole_range(rel_path, e) else base
        return editing.render(base, e, optics=False, with_watermark=False,
                              **_render_inputs(ctx, rel_path, e))

    @app.get("/api/film/stocks")
    def film_stocks() -> dict[str, Any]:
        """The named parameter sets, and the neutral one to reset to."""
        # Each stock whole: a setting it does not name is the default, not
        # whatever the photo's film had before.
        return {"stocks": [{"name": n, **film_mod.stock(n)} for n in film_mod.STOCKS],
                "emulsions": [{"id": i, "name": e["name"], "source": e["source"]}
                              for i, e in film_mod.emulsions().items()],
                "defaults": film_mod.DEFAULT_FILM}

    @app.get("/api/presets")
    def get_presets() -> dict[str, Any]:
        return {"presets": _all_presets()}

    @app.post("/api/presets/inspect")
    def inspect_preset(payload: PresetInspectPayload) -> dict[str, Any]:
        """For the save dialog: every part a preset can carry, the ones the
        edit sets ("Modified"), and the ones usually the photo's own."""
        return {"parts": list(presets_mod.PART_NAMES),
                "modified": presets_mod.modified_parts(payload.edit),
                "photo_own": list(presets_mod.PHOTO_OWN)}

    @app.post("/api/presets")
    def save_preset(payload: PresetSavePayload) -> dict[str, Any]:
        name = payload.name.strip()
        if not name:
            raise HTTPException(status_code=400, detail="preset name is required")
        unknown = set(payload.parts) - set(presets_mod.PART_NAMES)
        if unknown or not payload.parts:
            raise HTTPException(status_code=400, detail=f"bad parts: {sorted(unknown) or 'none'}")
        preset = userstate.save_preset(name, presets_mod.make(payload.edit, payload.parts))
        return {"preset": preset, "presets": _all_presets()}

    @app.post("/api/presets/apply")
    def apply_preset(payload: PresetApplyPayload) -> dict[str, Any]:
        """A preset laid on an edit for one photo (nothing saved): the editor
        shows it, and keeps the edit it was laid on for Amount and Remove."""
        _require_loaded()
        if ctx.photo_index.get(payload.rel_path) is None:
            raise HTTPException(status_code=404, detail="photo not found")
        edit, skipped = _apply_preset(payload.rel_path, payload.edit,
                                      _preset(payload.preset_id), payload.amount)
        return {"edit": edit, "skipped": skipped}

    @app.delete("/api/presets/{preset_id}")
    def delete_preset(preset_id: str) -> dict[str, Any]:
        if any(lk["id"] == preset_id for lk in looks_mod.LOOKS):
            raise HTTPException(status_code=400, detail="a look that comes with the app cannot be deleted")
        userstate.delete_preset(preset_id)
        return {"presets": _all_presets()}

    # ----- clustering ------------------------------------------------

    def _cluster_settings(patch: ClusterPayload | None = None) -> dict[str, Any]:
        """The project's clustering settings, with anything sent laid over them."""
        # Imported here, not at the top: cluster pulls in sklearn, which is half a
        # second nobody launching the app should wait for.
        from . import cluster as cluster_mod
        stored = cluster_mod.normalize_settings(ctx.data.get("cluster_settings"))
        if patch is None:
            return stored
        sent = {k: v for k, v in patch.model_dump().items() if v is not None}
        return cluster_mod.normalize_settings({**stored, **sent})

    @app.get("/api/cluster/settings")
    def get_cluster_settings() -> dict[str, Any]:
        """What the settings panel shows. `subjects_available` says whether the
        subject pass can run at all: with no target classes there is nothing
        detected to group, and the controls say so rather than doing nothing."""
        _require_loaded()
        from . import cluster as cluster_mod
        return {
            "settings": _cluster_settings(),
            "defaults": cluster_mod.DEFAULT_SETTINGS,
            "subjects_available": bool(ctx.data.get("subject_classes")),
            "subject_classes": ctx.data.get("subject_classes") or [],
        }

    def _run_clustering(settings: dict[str, Any],
                        progress_cb: Callable[[str, int, int], None]) -> None:
        """Both passes, in the order the results depend on. Shared by the cluster
        button and by the tail of a rescore, so the two cannot drift."""
        from functools import partial
        from .cluster import (clear_vehicle_groups, run_clustering,
                              run_vehicle_clustering)
        from .scorer import pixel_path
        run_clustering(ctx.db_path, eps=settings["face_eps"],
                       min_samples=settings["face_min_samples"],
                       progress_cb=progress_cb)
        # Nothing detected means nothing to group, so a project with no target
        # classes never pays for the extra pass.
        if not (settings["group_subjects"] and ctx.data.get("subject_classes")):
            clear_vehicle_groups(ctx.db_path)
        else:
            run_vehicle_clustering(
                ctx.db_path,
                partial(pixel_path, ctx.data, ctx.db_path, ctx.project_dir),
                eps=settings["subject_eps"],
                min_samples=settings["subject_min_samples"],
                min_area=settings["subject_min_area"],
                min_score=settings["subject_min_score"],
                progress_cb=progress_cb,
            )

    @app.post("/api/cluster")
    def start_cluster(payload: ClusterPayload | None = None) -> dict[str, Any]:
        _require_loaded()
        with ctx.score_lock:
            if ctx.scoring_state["running"] or ctx.cluster_state["running"] or ctx.originals_state["running"]:
                raise HTTPException(status_code=409, detail="another task is already running")
            ctx.cluster_state.update(
                running=True, phase="starting", idx=0, total=0,
                started_at=datetime.now().isoformat(), ended_at=None, error=None,
            )

        settings = _cluster_settings(payload)
        # Remembered on the project, so the next run and the next session start
        # from what was chosen here.
        ctx.data["cluster_settings"] = settings
        db.save(ctx.db_path, ctx.data)

        def progress_cb(phase: str, idx: int, total: int) -> None:
            ctx.cluster_state["phase"] = phase
            ctx.cluster_state["idx"] = idx
            ctx.cluster_state["total"] = total

        def runner() -> None:
            try:
                _run_clustering(settings, progress_cb)
                ctx.reload_data()
                ctx.wipe_face_cache()
            except Exception as exc:
                ctx.cluster_state["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                ctx.cluster_state["running"] = False
                ctx.cluster_state["ended_at"] = datetime.now().isoformat()

        threading.Thread(target=runner, daemon=True).start()
        return {"started": True}

    @app.get("/api/cluster/status")
    def cluster_status() -> dict[str, Any]:
        return ctx.cluster_state

    # ----- people ----------------------------------------------------

    @app.post("/api/people")
    def update_people(payload: PeoplePayload) -> dict[str, Any]:
        _require_loaded()
        if ctx.scoring_state["running"] or ctx.cluster_state["running"]:
            raise HTTPException(status_code=409, detail="another task is running")
        existing = {p["id"]: p for p in ctx.data.get("people", [])}
        if not existing:
            raise HTTPException(status_code=400, detail="no clusters yet; run /api/cluster first")
        for upd in payload.people:
            cur = existing.get(upd.id)
            if cur is None:
                raise HTTPException(status_code=400, detail=f"unknown person id: {upd.id}")
            cur["label"] = upd.label
            cur["priority"] = upd.priority
            cur["excluded"] = upd.excluded
        ctx.data["people"] = sorted(existing.values(), key=lambda p: p["priority"])
        with ctx.save_lock:
            db.save(ctx.db_path, ctx.data)
        return {"people": ctx.data["people"]}

    # ----- subjects (detected objects) -------------------------------

    @app.get("/api/subjects")
    def get_subjects() -> dict[str, Any]:
        """Everything the subject UI needs: which classes this project detects,
        which were actually found, and the appearance groups."""
        _require_loaded()
        counts: dict[str, int] = {}
        for photo in ctx.data.get("photos", []):
            for obj in photo.get("objects", []) or []:
                counts[obj["cls"]] = counts.get(obj["cls"], 0) + 1
        return {
            "classes": ctx.data.get("subject_classes", []),
            "available": objects_mod.COCO_CLASSES,
            "presets": {k: list(v) for k, v in objects_mod.CLASS_PRESETS.items()},
            "counts": counts,
            "vehicles": ctx.data.get("vehicles", []),
            "model_ready": objects_mod.is_model_ready(),
            # The re-score dialog offers this alongside the subject classes.
            "detect_faces": ctx.data.get("detect_faces", True),
        }

    @app.post("/api/subjects/groups")
    def update_subject_groups(payload: SubjectGroupsPayload) -> dict[str, Any]:
        """Rename / hide subject groups. Grouping is appearance-based, so fixing
        up a mis-grouped label by hand is expected rather than exceptional."""
        _require_loaded()
        if ctx.scoring_state["running"] or ctx.cluster_state["running"]:
            raise HTTPException(status_code=409, detail="another task is running")
        existing = {v["id"]: v for v in ctx.data.get("vehicles", [])}
        for upd in payload.groups:
            cur = existing.get(upd.id)
            if cur is None:
                raise HTTPException(status_code=400, detail=f"unknown group id: {upd.id}")
            cur["label"] = upd.label
            cur["excluded"] = upd.excluded
        with ctx.save_lock:
            db.save(ctx.db_path, ctx.data)
        return {"vehicles": ctx.data.get("vehicles", [])}

    @app.get("/subject/{rel_path:path}")
    def get_subject_crop(rel_path: str, idx: int = 0) -> Response:
        """Cropped thumbnail of one detected object — the subject equivalent of
        /face, reusing the same on-disk crop cache."""
        _require_loaded()
        photo = ctx.photo_index.get(rel_path)
        if photo is None:
            raise HTTPException(status_code=404, detail="photo not found")
        obj_list = photo.get("objects") or []
        if idx < 0 or idx >= len(obj_list):
            raise HTTPException(status_code=404, detail="object not found")
        crop_src = _thumb_source(ctx, rel_path, photo)
        crop_path = _ensure_face_crop(
            crop_src, ctx.faces_root, rel_path, obj_list[idx]["bbox_xywh"],
            f"obj{idx}", ctx.db_path, padding=0.12, square=False)
        return _cached_image(crop_path, "image/jpeg")

    # ----- scene grouping --------------------------------------------

    # ----- folders ---------------------------------------------------

    def _folder_report() -> dict[str, Any]:
        """Each top-level folder of the photo folder against the project: how
        many images it has on disk, how many of them are new to the project or
        gone from disk, how many of its photos carry the photographer's marks,
        and whether the project leaves it out. Loose files are the folder named
        None. `added` and `missing` are what a re-score would change."""
        on_disk = _scan_sources(ctx.jpeg_root, ctx.raw_root, ctx.photo_root,
                                excluded_scan_dirs(ctx.db_path, ctx.project_dir))
        in_project = source_folders(ctx.data)
        ignored = set(ctx.data.get("ignored_dirs") or [])
        rows: dict[str | None, dict[str, Any]] = {}

        def row(name: str | None) -> dict[str, Any]:
            return rows.setdefault(name, {"name": name, "on_disk": 0, "new": 0, "missing": 0,
                                          "photos": 0, "marked": 0, "ignored": name in ignored})
        for ident, folder in on_disk.items():
            r = row(folder)
            r["on_disk"] += 1
            r["new"] += ident not in in_project
        for ident, folder in in_project.items():
            row(folder)["missing"] += ident not in on_disk
        for p in ctx.data["photos"]:
            r = row(photo_folder(p))
            r["photos"] += 1
            r["marked"] += any(p.get(k) for k in ("decision", "rating", "label", "edit"))
        for name in ignored:
            row(name)
        return {
            "folders": sorted(rows.values(), key=lambda r: (r["name"] is not None, (r["name"] or "").lower())),
            "added": sum(r["new"] for r in rows.values() if not r["ignored"]),
            "missing": sum(r["missing"] for r in rows.values()),
        }

    @app.get("/api/changes")
    def get_changes() -> dict[str, Any]:
        """What changed in the photo folder since the project last looked: new
        shots it can add on their own, ones only a re-score brings in, and
        photos whose originals are gone. Asked when the window comes back
        into focus, so it is a scan of names only."""
        _require_loaded()
        ch = find_changes(ctx.data, ctx.db_path, ctx.project_dir)
        marked = {p["rel_path"] for p in ctx.data["photos"]
                  if any(p.get(k) for k in ("decision", "rating", "label", "edit"))}
        return {"added": len(ch["shots"]), "with_existing": ch["with_existing"],
                "missing": ch["missing"], "missing_marked": len(marked.intersection(ch["missing"])),
                "moved": len(ch["moved"]) + len(ch["member_moves"])}

    @app.post("/api/photos/follow")
    def follow_moved_photos() -> dict[str, Any]:
        """Point photos moved within the photo folder (a subfolder renamed,
        files moved between subfolders) at where they are now, with all that
        is theirs. The client does this as soon as it finds them, so changing
        the folder's structure loses nothing."""
        _require_loaded()
        if ctx.scoring_state["running"] or ctx.cluster_state["running"] or ctx.originals_state["running"]:
            raise HTTPException(status_code=409, detail="another task is running")
        ch = find_changes(ctx.data, ctx.db_path, ctx.project_dir)
        with ctx.save_lock:
            followed = follow_moves(ctx.data, ch["moved"], ch["member_moves"],
                                    ctx.db_path, ctx.project_dir)
            db.save(ctx.db_path, ctx.data)
            # Reloaded rather than reindexed: the decode caches are keyed by
            # the paths that just changed.
            ctx.reload_data()
        return {"followed": followed}

    @app.post("/api/photos/add")
    def add_new_photos() -> dict[str, Any]:
        """Score the photos new in the folder and add them to the project, in
        the background (progress as a re-score's). Faces and subjects join the
        groups there, so people keep their names; nothing else is re-scored."""
        _require_loaded()
        with ctx.score_lock:
            if ctx.scoring_state["running"] or ctx.cluster_state["running"] or ctx.originals_state["running"]:
                raise HTTPException(status_code=409, detail="another task is running")
            ctx.scoring_state.update(
                running=True, phase="adding", idx=0, total=0, current=None,
                started_at=datetime.now().isoformat(), ended_at=None, error=None,
                cancel=False, cancelled=False, added=0)

        def progress_cb(i: int, total: int, current: str | None) -> None:
            _stop_if_asked(ctx.scoring_state)
            ctx.scoring_state.update(idx=i, total=total, current=current)

        def runner() -> None:
            from functools import partial

            from . import cluster as cluster_mod
            from .scorer import pixel_path, score_new
            try:
                new = score_new(ctx.data, ctx.db_path, ctx.project_dir, progress_cb)
                settings = _cluster_settings()
                # Folded in under the save lock: marks made while it scored
                # are in ctx.data, and are saved with the new photos.
                with ctx.save_lock:
                    refs = fold_in(ctx.data, new, ctx.db_path)
                    if refs["faces"]:
                        cluster_mod.add_faces(
                            ctx.data, np.load(embeddings_path(ctx.db_path)), refs["faces"],
                            settings["face_eps"], settings["face_min_samples"])
                    if refs["objects"] and ctx.data.get("subject_classes"):
                        cluster_mod.add_subjects(
                            ctx.data, partial(pixel_path, ctx.data, ctx.db_path, ctx.project_dir),
                            refs["objects"], settings)
                    db.save(ctx.db_path, ctx.data)
                    ctx._rebuild_index()
                _read_eyes(ctx)
                ctx.scoring_state["added"] = len(new["photos"])
            except Stopped:
                ctx.scoring_state["cancelled"] = True   # nothing was added
            except Exception as exc:
                ctx.scoring_state["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                ctx.scoring_state["running"] = False
                ctx.scoring_state["phase"] = None
                ctx.scoring_state["ended_at"] = datetime.now().isoformat()

        threading.Thread(target=runner, daemon=True).start()
        return {"started": True}

    @app.post("/api/photos/drop")
    def drop_missing_photos(payload: DropPhotosPayload) -> dict[str, Any]:
        """Take photos whose originals are gone out of the project, with their
        marks and edits. One whose original is back on disk is kept."""
        _require_loaded()
        if ctx.scoring_state["running"] or ctx.cluster_state["running"] or ctx.originals_state["running"]:
            raise HTTPException(status_code=409, detail="another task is running")
        gone = {r for r in payload.rel_paths
                if r in ctx.photo_index and not ctx.source_path(r).is_file()}
        with ctx.save_lock:
            dropped = drop_photos(ctx.data, gone)
            db.save(ctx.db_path, ctx.data)
            ctx._rebuild_index()
        return {"dropped": dropped, "kept": len(payload.rel_paths) - len(gone)}

    @app.post("/api/originals/plan")
    def plan_originals(payload: OriginalsPayload) -> dict[str, Any]:
        """What deleting these photos' originals would take off the disk, for
        the confirmation to say before anything happens: how many files and
        bytes, how many are RAW, and how many are on a drive with no Trash,
        where they would be deleted for good. A photo with no files has its
        original gone already."""
        _require_loaded()
        assert ctx.db_path is not None
        photos = [ctx.photo_index[r] for r in payload.rel_paths if r in ctx.photo_index]
        files = shot_files(ctx.data, ctx.db_path, ctx.project_dir, photos)
        # Per photo, so the dialog can total whichever ones stay checked.
        return {"per": {rel: {"files": len(fs), "bytes": sum(f.stat().st_size for f in fs),
                              "raw": sum(1 for f in fs if f.suffix.lower() in raw.RAW_EXTS),
                              "no_trash": sum(1 for f in fs if not originals_mod.has_trash(f))}
                        for rel, fs in files.items()}}

    @app.post("/api/originals/delete")
    def delete_originals(payload: DeleteOriginalsPayload) -> dict[str, Any]:
        _require_loaded()
        with ctx.score_lock:
            if (ctx.originals_state["running"] or ctx.export_state["running"]
                    or ctx.scoring_state["running"] or ctx.cluster_state["running"]
                    or ctx.opening_state["running"]):
                raise HTTPException(status_code=409, detail="another task is running")
            ctx.originals_state.update(ctx._fresh_export_state(), running=True,
                                       total=len(payload.rel_paths),
                                       started_at=datetime.now().isoformat())

        def runner() -> None:
            try:
                ctx.originals_state["result"] = _delete_originals(ctx, payload)
            except Exception as exc:
                traceback.print_exception(type(exc), exc, exc.__traceback__)
                ctx.originals_state["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                ctx.originals_state["running"] = False
                ctx.originals_state["current"] = None
                ctx.originals_state["ended_at"] = datetime.now().isoformat()

        threading.Thread(target=runner, daemon=True, name="originals").start()
        return {"started": True}

    @app.get("/api/originals/status")
    def originals_status() -> dict[str, Any]:
        return ctx.originals_state

    @app.post("/api/originals/cancel")
    def originals_cancel() -> dict[str, Any]:
        """Stop after the photo being done now; what is done stays done."""
        ctx.originals_state["cancel"] = True
        return ctx.originals_state

    @app.get("/api/folders")
    def get_folders() -> dict[str, Any]:
        _require_loaded()
        return _folder_report()

    @app.post("/api/folders")
    def set_folders(payload: FoldersPayload) -> dict[str, Any]:
        """Set which top-level folders the project leaves out. The photos of a
        folder newly left out leave the project now, marks and all; one taken
        back in comes in with the next re-score. Nothing on disk is touched."""
        _require_loaded()
        if ctx.scoring_state["running"] or ctx.cluster_state["running"] or ctx.originals_state["running"]:
            raise HTTPException(status_code=409, detail="another task is running")
        bad = [n for n in payload.ignored if not is_folder_name(n)]
        if bad:
            raise HTTPException(status_code=400, detail=f"not a top-level folder name: {bad[0]!r}")
        ignored = sorted(set(payload.ignored))
        newly = set(ignored) - set(ctx.data.get("ignored_dirs") or [])
        with ctx.save_lock:
            if newly:
                drop_folders(ctx.data, newly)
            if ignored:
                ctx.data["ignored_dirs"] = ignored
            else:
                ctx.data.pop("ignored_dirs", None)
            db.save(ctx.db_path, ctx.data)
            ctx._rebuild_index()
        return _folder_report()

    @app.post("/api/scene-grouping")
    def set_scene_grouping(payload: SceneGroupingPayload) -> dict[str, Any]:
        _require_loaded()
        if ctx.scoring_state["running"] or ctx.cluster_state["running"] or ctx.originals_state["running"]:
            raise HTTPException(status_code=409, detail="another task is running")
        photos = ctx.data["photos"]
        scenes.regroup(photos, ctx.jpeg_root, payload.mode, payload.gap_minutes)
        # Recompute per-scene auto-suggestions because the groups changed.
        by_scene: dict[str, list[dict[str, Any]]] = {}
        for p in photos:
            by_scene.setdefault(p["scene"], []).append(p)
        for items in by_scene.values():
            apply_scene_suggestions(items)
        ctx.data["scene_grouping"] = {"mode": payload.mode, "gap_minutes": payload.gap_minutes}
        with ctx.save_lock:
            db.save(ctx.db_path, ctx.data)
        return {"scene_grouping": ctx.data["scene_grouping"], "photos": photos}

    # ----- export ----------------------------------------------------

    def _export_selection(scenes: list[str] | None, which: str) -> list[dict[str, Any]]:
        """The photos an export writes: of `scenes` (None: all of them), the
        picks, everything not rejected, or every photo."""
        keep = {"picks": lambda p: p.get("decision") == "pick",
                "kept": lambda p: p.get("decision") != "reject",
                "all": lambda p: True}[which]
        wanted = None if scenes is None else set(scenes)
        return [p for p in ctx.data["photos"]
                if (wanted is None or p.get("scene") in wanted) and keep(p)]

    def _export_folder_name(scenes: list[str] | None, destination: str = "downloads") -> Path:
        """<project>[_<scene>]_<stamp>, the scene's name when it is one, in
        Downloads or in the photo folder's Exports/."""
        name = ctx.project_dir.name if ctx.project_dir else ctx.db_path.stem
        if scenes is not None and len(scenes) == 1:
            name = f"{name}_{scenes[0]}"
        if destination == "photos":
            assert ctx.photo_root is not None
            return _dated_folder(ctx.photo_root / projects_mod.EXPORTS_DIR, name)
        return _downloads_folder(name)

    @app.get("/api/export/picks/preview")
    def export_picks_preview(which: ExportWhich = "picks",
                             scenes: list[str] | None = Query(None)) -> dict[str, Any]:
        _require_loaded()
        chosen = _export_selection(scenes, which)
        settings = ExportSettings(**userstate.get_export_settings())
        targets = {d: str(_export_folder_name(scenes, d)) for d in ("downloads", "photos")}
        return {"count": len(chosen),
                "versions": sum(len(_export_versions(p)) for p in chosen),
                "targets": targets,
                "default_target": targets[settings.destination],
                "settings": settings.model_dump()}

    @app.post("/api/export/name-preview")
    def export_name_preview(payload: NamePreviewPayload) -> dict[str, Any]:
        """What the template names the first pick, so the dialog can show an
        example while it is being typed."""
        _require_loaded()
        settings = ExportSettings(name_template=payload.template)
        try:
            exporting.check_template(settings.name_template)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        picks = [p for p in ctx.data["photos"] if p.get("decision") == "pick"]
        photo = (picks or ctx.data["photos"] or [None])[0]
        if photo is None:
            return {"example": None}
        width = exporting.seq_width(len(picks))
        stem = _templated_stem(ctx, photo, photo["rel_path"], settings, 1, width)
        return {"example": stem}

    @app.post("/api/export/picks")
    def export_picks(payload: ExportPayload | None = None) -> dict[str, Any]:
        """Start writing the chosen photos (every pick, unless the payload says
        which scenes and which photos) to a folder. Rendering a few hundred
        full-size frames takes minutes, so it runs in the background and
        reports through /api/export/status."""
        _require_loaded()
        payload = payload or ExportPayload()
        settings = payload.settings
        _check_export_settings(settings)
        target = (
            Path(payload.target_dir).expanduser()
            if payload.target_dir
            else _export_folder_name(payload.scenes, settings.destination)
        )
        if not target.is_absolute():
            raise HTTPException(status_code=400, detail="the target folder must be a full path")
        target = target.resolve()
        among_photos = _check_export_target(ctx, target)
        # Before the first photo is written, not when the one that needs it comes up.
        for photo in _export_selection(payload.scenes, payload.which):
            for edit in (photo.get("edit"), *(e for _, e in (_export_versions(photo) if settings.versions else []))):
                missing = ctx.model_missing(photo["rel_path"], edit)
                if missing:
                    raise ModelMissing(missing)
        try:
            target.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise HTTPException(status_code=400, detail=f"cannot use that folder: {exc}") from exc
        if among_photos:
            # Before the first photo, so an export stopped half way is left
            # out of the next scan as well.
            projects_mod.mark_export_dir(target)
        if payload.remember:
            userstate.set_export_settings(settings.model_dump())
        # Nothing between claiming the run and starting its thread may fail, or
        # the run would stay marked as running with nothing behind it.
        with ctx.score_lock:
            if (ctx.export_state["running"] or ctx.scoring_state["running"]
                    or ctx.cluster_state["running"] or ctx.opening_state["running"]
                    or ctx.originals_state["running"]):
                raise HTTPException(status_code=409, detail="another task is running")
            picks = _export_selection(payload.scenes, payload.which)
            ctx.export_state.update(ctx._fresh_export_state(), running=True,
                                    total=len(picks), started_at=datetime.now().isoformat())

        def runner() -> None:
            try:
                ctx.export_state["result"] = _export_picks_to(
                    ctx, picks, target, payload.mode, settings)
            except Exception as exc:
                traceback.print_exception(type(exc), exc, exc.__traceback__)
                ctx.export_state["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                ctx.export_state["running"] = False
                ctx.export_state["current"] = None
                ctx.export_state["ended_at"] = datetime.now().isoformat()

        threading.Thread(target=runner, daemon=True).start()
        return {"started": True, "total": len(picks), "target_dir": str(target)}

    @app.get("/api/export/status")
    def export_status() -> dict[str, Any]:
        return ctx.export_state

    @app.post("/api/export/cancel")
    def export_cancel() -> dict[str, Any]:
        """Stop after the photo being written now; what is done stays done."""
        ctx.export_state["cancel"] = True
        return ctx.export_state

    @app.post("/api/download")
    def download_selection(payload: DownloadPayload) -> dict[str, Any]:
        """Put the selected photos in the user's Downloads folder.

        The point is that it takes one click: no folder picker, no dialog. Edits
        are baked and RAW is rendered, same as an export, because what lands in
        Downloads should be the photo as you graded it.

        A single photo goes straight into Downloads; several go into a dated
        subfolder, so a batch stays together and cannot quietly overwrite
        anything already there.
        """
        _require_loaded()
        if not payload.rel_paths:
            raise HTTPException(status_code=400, detail="nothing selected")

        downloads = Path.home() / "Downloads"
        try:
            downloads.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise HTTPException(
                status_code=400, detail=f"cannot use the Downloads folder: {exc}") from exc

        if len(payload.rel_paths) == 1:
            target = downloads
        else:
            target = _downloads_folder(ctx.project_dir.name if ctx.project_dir else ctx.db_path.stem)
            target.mkdir(parents=True)

        # One click, so no choices: full size and all metadata, as a JPEG,
        # under the file size limit Export was last given.
        settings = _one_click_settings()
        used: set[str] = set()
        saved: list[str] = []
        missing: list[str] = []
        too_large: list[str] = []
        for rel in payload.rel_paths:
            photo = ctx.photo_index.get(rel)
            if photo is None or not ctx.source_path(rel).is_file():
                missing.append(rel)
                continue
            dst = target / _unique_name(target, _baked_name(ctx, photo, rel, settings), used)
            try:
                _bake_photo(ctx, photo, rel, dst, settings)
            except exporting.TooLarge:
                too_large.append(rel)
                continue
            saved.append(dst.name)

        return {"target_dir": str(target), "saved": len(saved), "missing": missing,
                "too_large": too_large, "max_mb": settings.max_mb, "names": saved[:12]}

    @app.post("/api/reveal")
    def reveal_path(payload: RevealPayload) -> dict[str, Any]:
        """Show a folder in the OS file manager — the natural follow-up to a
        download, and the app already shells out for the folder picker."""
        path = Path(payload.path).expanduser()
        if not path.exists():
            raise HTTPException(status_code=404, detail="path not found")
        try:
            if platform.system() == "Darwin":
                subprocess.Popen(["open", str(path)])
            elif platform.system() == "Windows":
                subprocess.Popen(["explorer", str(path)])
            else:
                subprocess.Popen(["xdg-open", str(path)])
        except OSError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"revealed": str(path)}

    @app.get("/api/export/one/{rel_path:path}")
    def export_one(rel_path: str) -> Response:
        """Render one photo (RAW and/or edited) at full resolution and return it
        as a downloadable JPEG — the quick way to get a JPEG out of a RAW."""
        _require_loaded()
        photo = ctx.photo_index.get(rel_path)
        if photo is None:
            raise HTTPException(status_code=404, detail="photo not found")
        settings = _one_click_settings()
        buf = io.BytesIO()
        try:
            _bake_rendered(ctx, photo, rel_path, buf, settings)
        except exporting.TooLarge as exc:
            raise HTTPException(status_code=400, detail=f"{Path(rel_path).name} is {exc}; "
                                "raise the file size limit in Export, or export it smaller") from exc
        fname = Path(rel_path).stem + ".jpg"
        return Response(
            content=buf.getvalue(), media_type="image/jpeg",
            headers={"Content-Disposition": f'attachment; filename="{fname}"',
                     "Cache-Control": "no-store"})

    # ----- image serving ---------------------------------------------

    @app.get("/img/{rel_path:path}")
    def get_image(rel_path: str, edge: int | None = None, original: bool = False) -> Response:
        """The viewer's full image. A RAW or edited photo is rendered: at
        `edge` (the screen's long edge in device pixels) when given, 0 meaning
        full resolution for zooming in, else at EDIT_VIEW_EDGE. `original`
        leaves the edit out, for the viewer's C: the photo as it was shot."""
        _require_loaded()
        path = _lexical(ctx.source_path(rel_path))
        if not _within_roots(ctx, path):
            raise HTTPException(status_code=403, detail="forbidden")
        if not path.is_file():
            raise HTTPException(status_code=404, detail="not found")
        photo = ctx.photo_index.get(rel_path)
        edit = ctx.developed(rel_path, photo.get("edit") if photo else None)
        if original:
            edit = editing.before(edit)
        is_raw = bool(photo and photo.get("type") == "raw")
        if is_raw or (edit and not editing.is_neutral(edit)):
            # RAW isn't browser-viewable, and edits must show — render a JPEG.
            cap = EDIT_VIEW_EDGE if edge is None else (edge or None)
            out = editing.render(ctx.decode_view(rel_path, cap, edit), edit,
                                 **_render_inputs(ctx, rel_path, edit))
            buf = io.BytesIO()
            Image.fromarray(out).save(buf, "JPEG", quality=90)
            return Response(content=buf.getvalue(), media_type="image/jpeg",
                            headers={"Cache-Control": "no-store"})
        media = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        return FileResponse(path, media_type=media)

    @app.get("/thumb/{rel_path:path}")
    def get_thumb(rel_path: str) -> Response:
        _require_loaded()
        photo = ctx.photo_index.get(rel_path)
        src = _lexical(_thumb_source(ctx, rel_path, photo))
        if not _within_roots(ctx, src):
            raise HTTPException(status_code=403, detail="forbidden")
        asked = photo or {"rel_path": rel_path}
        if not src.is_file():
            # The original is gone: the thumbnail made of it still shows what
            # the photo was, the edited one if there is one.
            named = [_thumb_name(asked), _thumb_name({**asked, "edit": None})]
            kept = [ctx.thumbs_root / n for n in (named[0], named[0] + _AWAY, named[1], named[1] + _AWAY, rel_path)]
            for k in map(_lexical, kept):
                if k.is_file() and ctx.thumbs_root in k.parents:
                    return _cached_image(k, "image/jpeg")
            raise HTTPException(status_code=404, detail="not found")
        return _cached_image(_thumb_of(ctx, asked, src), "image/jpeg")

    @app.get("/peak/{rel_path:path}")
    def get_focus_peak(rel_path: str, level: str = "normal") -> Response:
        """Focus-peaking overlay: a transparent PNG with the in-focus edges
        picked out, sized to the thumbnail so it lays straight over one.

        Culling by the badness number tells you which frame is sharpest overall;
        this tells you *what* is sharp, which is the actual question when one
        shot nailed the headlight and the next nailed the badge.
        """
        _require_loaded()
        photo = ctx.photo_index.get(rel_path)
        src = _lexical(_thumb_source(ctx, rel_path, photo))
        if not _within_roots(ctx, src):
            raise HTTPException(status_code=403, detail="forbidden")
        if not src.is_file():
            raise HTTPException(status_code=404, detail="not found")
        if level not in PEAK_LEVELS:
            raise HTTPException(status_code=400, detail=f"unknown level: {level}")
        asked = photo or {"rel_path": rel_path}
        thumb = _thumb_of(ctx, asked, src, watermark=False)
        out = _ensure_peak(thumb, ctx.peaks_root, rel_path,
                           editing.edit_hash(asked.get("edit")), level)
        return _cached_image(out, "image/png")

    # ----- automatic masks -------------------------------------------

    @app.get("/api/segment/status")
    def segment_status() -> dict[str, Any]:
        return {
            "model_ready": segment_mod.is_model_ready(),
            "groups": sorted(segment_mod.CLASS_GROUPS),
            "size": segment_mod.MODEL_SIZE,
        }

    @app.post("/api/segment/download")
    def segment_download() -> dict[str, Any]:
        """Fetch the segmentation model. Blocking on purpose: it is 16 MB, it
        happens once ever, and a progress stream for a download that takes a
        couple of seconds would be more machinery than the problem deserves."""
        segment_mod.ensure_model()
        return {"model_ready": segment_mod.is_model_ready()}

    @app.post("/api/mask/ready")
    def mask_ready(payload: MaskReadyPayload) -> dict[str, Any]:
        """Read a photo for its object or its depth masks, as the tool that makes them is
        picked up, so that the first click has nothing to wait for. For depth, how far away
        everything is as well, a byte a place from the nearest to the furthest: what the
        panel draws its scale from, and reads under the pointer."""
        _require_loaded()
        if payload.rel_path not in ctx.photo_index:
            raise HTTPException(status_code=404, detail="photo not found")
        base = ctx.get_corrected_base(payload.rel_path, payload.edit)
        key = f"{payload.rel_path}#{ctx.optics_key(payload.rel_path, payload.edit)}"
        if payload.kind == "object":
            ctx.objects_read(key, base)
            return {}
        far = np.rint(ctx.distances(key, base) * 2.55).astype(np.uint8)
        return {"w": far.shape[1], "h": far.shape[0], "far": base64.b64encode(far.tobytes()).decode("ascii")}

    @app.post("/api/mask/preview")
    def mask_preview(payload: MaskPreviewPayload) -> Response:
        """The alpha of one mask as an RGBA PNG — white, with the coverage in the
        alpha channel so it drops straight into the editor's tint pipeline.

        The editor rasterizes a radial, a gradient and a brush itself, from the
        same numbers the server has. It cannot do that for the kinds derived
        from the pixels: a segmentation, an object or a depth is not a shape, and a
        range selection is measured on a fixed grid over the whole ungraded frame,
        which is not something to reproduce in JS from a displayed preview. So those
        come back from here, and what the user sees is what will be graded.
        """
        _require_loaded()
        if payload.rel_path not in ctx.photo_index:
            raise HTTPException(status_code=404, detail="photo not found")
        mask = editing.normalize_mask(payload.mask)
        if mask is None:
            raise HTTPException(status_code=400, detail="not a usable mask")
        base = ctx.get_corrected_base(payload.rel_path, payload.edit)
        h, w = base.shape[:2]
        one = {**editing.optics_of(payload.edit), "masks": [mask]}
        alpha = editing.mask_alpha(
            mask, h, w,
            auto=ctx.auto_fields(payload.rel_path, one),
            src=ctx.range_src(payload.rel_path, one))
        a8 = np.rint(np.clip(alpha, 0.0, 1.0) * 255.0).astype(np.uint8)
        white = np.full_like(a8, 255)
        ok, buf = cv2.imencode(".png", cv2.merge([white, white, white, a8]), [cv2.IMWRITE_PNG_COMPRESSION, 1])
        assert ok, "failed to encode the mask preview"
        return Response(content=buf.tobytes(), media_type="image/png",
                        headers={"Cache-Control": "no-store"})

    @app.get("/face/{rel_path:path}")
    def get_face(rel_path: str, idx: int = 0, detail: bool = False) -> Response:
        """One face, cut out of the frame it was found on. `detail` asks for it
        at FACE_DETAIL_EDGE, for the info panel's larger faces; a face smaller
        than that in the frame comes at its own size either way."""
        _require_loaded()
        photo = ctx.photo_index.get(rel_path)
        if photo is None:
            raise HTTPException(status_code=404, detail="photo not found")
        face_list = photo.get("faces") or []
        if idx < 0 or idx >= len(face_list):
            raise HTTPException(status_code=404, detail="face not found")
        face = face_list[idx]
        bbox = face["bbox_xywh"]
        # For RAW the bbox is in the cached-preview coordinate space (faces were
        # detected on it), so the crop must come from that same JPEG, not the RAW.
        crop_src = _thumb_source(ctx, rel_path, photo)
        if not crop_src.is_file():
            names = ([f"{rel_path}.f{idx}.{FACE_DETAIL_EDGE}.jpg"] if detail else []) + [f"{rel_path}.f{idx}.jpg"]
            for name in names:
                kept = _lexical(ctx.faces_root / name)
                if kept.is_file() and ctx.faces_root in kept.parents:
                    return _cached_image(kept, "image/jpeg")
            raise HTTPException(status_code=404, detail="the original is not on disk")
        crop_path = _ensure_face_crop(
            crop_src, ctx.faces_root, rel_path, bbox, idx, ctx.db_path,
            long_edge=FACE_DETAIL_EDGE if detail else FACE_LONG_EDGE)
        return _cached_image(crop_path, "image/jpeg")

    return app


def _is_pickapicka_running(host: str, port: int) -> bool:
    """Best-effort check: is *our* app already serving on this port?"""
    import json
    import urllib.error
    import urllib.request
    try:
        with urllib.request.urlopen(
            f"http://{host}:{port}/api/state", timeout=1
        ) as r:
            payload = json.loads(r.read().decode("utf-8", errors="replace"))
        # `/api/state` is unique to our server's API surface.
        return isinstance(payload, dict) and "ready" in payload and "opening" in payload
    except (urllib.error.URLError, OSError, ValueError):
        return False


def _pick_free_port(host: str, preferred: int, attempts: int = 20) -> int:
    """Try sequential ports starting at `preferred`; fall back to an OS-assigned one.

    Probed the way uvicorn will bind it: with SO_REUSEADDR on macOS and Linux
    (asyncio's default there). Without it, the connections a just-quit app
    leaves in TIME_WAIT made its own port look taken for a minute, so the app
    reopened after an update came up on another port, where the page waiting
    for it never looked. Not on Windows, where the flag means sharing a port
    that is really in use."""
    import socket
    for candidate in range(preferred, preferred + attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if os.name == "posix":
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, candidate))
                return candidate
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return s.getsockname()[1]


def serve(db_path: Path | None, host: str, port: int, open_browser: bool = False,
          as_app: bool = False) -> None:
    """Run the server until it is stopped. `as_app` is the installed app
    (app_entry.py): it quits once its last tab has closed (tabs.py), and on
    macOS it runs AppKit's event loop so that macOS can reach it (macapp.py)."""
    import sys
    import webbrowser

    import uvicorn

    # If our app is already serving on the requested port, just point the
    # browser at it instead of failing with EADDRINUSE. The tab that opens
    # takes over from the ones already open (/api/tabs).
    if _is_pickapicka_running(host, port):
        url = f"http://{host}:{port}"
        print(f"\n  Pickapicka is already running — opening {url}\n")
        if open_browser:
            webbrowser.open(launch.show_url(url))
        return

    actual_port = _pick_free_port(host, port)
    if actual_port != port:
        print(f"  Port {port} is in use; using {actual_port} instead.")

    # Where the command line finds this app (link.find_running): noted while
    # it serves, on this machine's own address when it is bound to every one.
    # A lifespan rather than a `finally` around server.run(), because uvicorn
    # re-raises a SIGTERM once it has shut down and that ends the process first.
    near = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host

    @asynccontextmanager
    async def noted(_app: FastAPI) -> "AsyncIterator[None]":
        link.note_running(f"http://{near}:{actual_port}")
        try:
            yield
        finally:
            link.forget_running()

    app = create_app(db_path, lifespan=noted)
    # Claude Code, if it is here, is told of the command line as the app opens,
    # and of this version's, so an assistant needs nothing set up to use it.
    app.state.assistant = skill_mod.refresh()
    app.state.as_app = as_app
    url = f"http://{host}:{actual_port}"
    print(f"\n  Pickapicka — open {url}\n")
    if open_browser:
        def _open() -> None:
            time.sleep(1.0)
            webbrowser.open(launch.intro_url(url))

        threading.Thread(target=_open, daemon=True).start()
    # A Server object rather than uvicorn.run, so /api/quit has something to stop.
    server = uvicorn.Server(uvicorn.Config(app, host=host, port=actual_port, log_level="warning"))
    app.state.server = server
    app.state.updater.start_background(userstate.get_update_auto)
    app.state.ctx.reads_eyes = True
    _read_eyes(app.state.ctx)        # the project named on the command line
    if as_app:
        threading.Thread(target=app.state.watch_tabs, name="tabs", daemon=True).start()
    if as_app and sys.platform == "darwin":
        from . import macapp
        macapp.run(server, reopen=lambda: webbrowser.open(launch.show_url(url)),
                   quit=lambda: setattr(server, "should_exit", True))
    else:
        server.run()
