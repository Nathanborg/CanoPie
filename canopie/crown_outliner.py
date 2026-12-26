"""Outline tree crowns with Claude: the model finds the trees, Smart Canopy draws the edges.

An area of an image is cut into pictures in which an ordinary crown is ~200 px wide (8-13 m crowns:
5.3 cm per pixel, up to about 0.6 ha a picture), with a margin around the area. Claude looks at
each picture once -- with an example picture of crowns the user outlined, when the image has
some -- and answers with points for every tree whose centre is inside the magenta line:

* ``clicks``: 16-28 clicks inside each crown. Smart Canopy (canopy_tracer) finds the edge
  from them, with the clicks of the trees around it erased and the crowns found before it
  kept out.
* ``outline``: the outline itself, drawn by Claude.

A tree marked in two neighbouring pictures is kept once (merge_seams).

The refine pass (Options.refine; Options.only_refine for crowns made before) is a second look: every
crown in a close-up of its own, where Claude draws its border again and Smart Canopy lays the line on
the leaves; then a search for trees without an outline, in pictures twice as fine; then close-ups of
those.

Measured with claude-opus-5-6, at a high effort, on 129 hand-drawn crowns of closed tropical
forest: 79 % found (IoU >= 0.5), mean IoU 0.68; the same clicks without Smart Canopy (a plain
shape round them) 0.65. Outlines drawn by Claude itself scored about the same as clicks (39 crowns, one run).
In a dry-season image, 10 of 11 leafless crowns were found once the instructions said that
bare branches are a crown too. What fails most is one tree split in two, or two neighbours
that look alike taken for one.

The refine pass was tuned with claude-sonnet-5-6 at low effort on one half of a plot. On the other
half (111 hand-drawn crowns, asked once) it raised the crowns found from 54 to 78 and the mean IoU
from 0.44 to 0.63. In the crowns matched before and after, the part of the outline outside the crown
fell from 28 to 12 %; the part of the crown left out stayed the same (12 and 13 %). The first pictures
were coarse there (8.1 cm per pixel); at 5.3 cm the first pass alone found 69, mean IoU 0.55.

No Qt here: crown_outliner_dialog.py is the window. The pictures leave the computer, so it
asks before a run. The connection to Claude (API key, or Claude Code on the user's own login)
is crown_annotator's.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import math
import os
import queue
import re
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field

import cv2
import numpy as np
import shapely
from shapely.geometry import MultiPoint, Point, Polygon, box as _box
from shapely.ops import polylabel, unary_union

from . import crown_annotator as ca
from .canopy_tracer import CanopyParams, select_canopy

MODEL = "claude-opus-5-6"
MODELS = ["claude-opus-5-6", "claude-sonnet-5-6", "claude-haiku-5-5"]
#: dollars per million tokens (input, output), December 2026 -- for the estimate and the log
PRICES = {"claude-opus-5-6": (4.0, 20.0), "claude-opus-5-5": (4.0, 20.0),
          "claude-sonnet-5-6": (2.0, 10.0), "claude-sonnet-5-5": (2.0, 10.0),
          "claude-haiku-5-5": (0.1, 0.5), "claude-fable-5-2": (8.0, 40.0)}
EFFORTS = ["low", "medium", "high", "xhigh", "max"]

MODE_CLICKS = "clicks"
MODE_OUTLINE = "outline"

# --- the pictures ---------------------------------------------------------------
CROWN_PX = 197            # an ordinary crown is this wide in them: 8-13 m crowns at 5.3 cm per pixel
MARGIN_PX = 225           # shown around the area, so that crowns on its border are whole (12 m at that scale)
PATCH, MAX_PATCHES, MAX_SIDE = 28, 4784, 2000    # Claude shrinks a larger picture, and its pixels with it
MAX_JPEG = 3_700_000      # bytes
EXAMPLE_PX = 924
MIN_FOR_EXAMPLE = 6       # hand-drawn crowns an example picture needs
MIN_FOR_SIZES = 20        # hand-drawn crowns from which their own sizes are what Claude is told
MAX_CROWN_M = 60.0        # a polygon wider than this is a plot, not a crown ...
PLOT_TREES = 5            # ... and so is one with this many small trees inside if it is a rectangle: if it fills this
PLOT_FILLS = 0.88         # share of its bounding one (1,985 crowns: 0.72, at most 0.86). Any shape with twice as many is
#: where the darkest and the brightest 0.5 % of each channel go (0-255)
_S0, _S1 = np.array([5.0, 8.0, 6.0], np.float32), np.array([244.0, 248.0, 238.0], np.float32)
YELLOW, MAGENTA, CYAN, BLACK = (255, 255, 0), (255, 0, 255), (0, 255, 255), (0, 0, 0)

# --- the refine pass ---------------------------------------------------------------
CLOSE_PX = 840            # a close-up of one crown is this wide (560: mean IoU 0.03 lower) ...
CLOSE_ROOM = 2.0          # ... and shows this many times the longer side of its outline
CLOSE_GROUP = 8           # close-ups in one question
SEARCH_ZOOM = 2.0         # missed trees are looked for in pictures this much finer than the first ones,
SEARCH_PX, SEARCH_MARGIN = 900, 170      # which are this wide, with this margin around

# --- Smart Canopy ----------------------------------------------------------------
TRACE = 1.447             # it works on pixels this much finer than the picture's
BRUSH = 0.6               # x the brush of a user (~1/4.5 of the crown's radius): 40 % smaller, more clicks
WORK_PX, CONTOUR_SIGMA, GROW = 200, 0.012, 4.0

# --- the calls -------------------------------------------------------------------
API_VERSION = "2026-10-21"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
RETRIES = 5
CLI_TIMEOUT = 1800        # s; a full picture takes Opus 3-7 minutes
FOUND_IOU = 0.5           # a hand-drawn crown counts as found from this overlap (compare)

# --- what a question takes ----------------------------------------------------------
KIND_CLOSE, KIND_SEARCH = "close-ups", "search"      # the refine pass's; the first one's are its modes
USAGE_FILE = "usage.jsonl"                           # in the answers' folder: what every question took
#: output tokens (low, high) per unit of one question when Claude answers without thinking first, from 130 answers of
#: Opus and Sonnet in December 2026. The unit: a million picture px of the area (_mpx), or one close-up.
TOKENS = {MODE_CLICKS: (1700, 3900), MODE_OUTLINE: (2000, 4300), KIND_CLOSE: (150, 230), KIND_SEARCH: (150, 700)}
#: times that with the thinking of each effort. Up to medium (which is the default) from those answers, "high" from
#: eight of them; the last two are guesses.
THINKING = {"opus": {"low": (1.0, 1.2), "": (1.1, 1.5), "high": (3.0, 9.0), "xhigh": (4.0, 16.0), "max": (5.0, 30.0)},
            "sonnet": {"low": (0.9, 1.1), "": (0.9, 1.3), "high": (3.0, 9.0), "xhigh": (4.0, 16.0), "max": (5.0, 30.0)},
            "haiku": {"low": (1.0, 8.0), "": (2.0, 27.0), "high": (3.0, 30.0), "xhigh": (4.0, 40.0), "max": (5.0, 50.0)}}
SPEED = {"opus": (80, 130), "sonnet": (100, 160), "haiku": (160, 280)}            # tokens per second
#: close-ups of a refine pass: per crown that it takes to fill the area (_fill; 1.16 and 1.01 on two halves of a plot),
#: and, when the number of crowns is known, how many more than those (0.83 and 0.96)
CLOSE_UPS, MISSED = (0.8, 1.3), (0.3, 1.0)

_PALM = re.compile(r"(?<![a-z])palm(s|a|as|era|eira)?(?![a-z])|arecaceae|oenocarpus|socratea|attalea|astrocaryum|iriartea|euterpe|"
                   r"elaeis|bactris|cryosophila|mauritia|geonoma|sabal|cocos", re.I)


def is_palm(text):
    """Whether a crown's name or species is a palm's (mostly neotropical genera)."""
    return bool(_PALM.search(text or ""))


class Stopped(Exception):
    """The run was stopped."""


class Stopper:
    """Stops a run from another thread. ``stop()``: no more calls to Claude, what has been
    answered is still drawn; ``stop(now=True)``: that neither."""

    def __init__(self):
        self.now = False
        self._event, self._lock, self._cut = threading.Event(), threading.Lock(), []

    def __call__(self):
        return self._event.is_set()

    def check(self):
        if self._event.is_set():
            raise Stopped()

    def sleep(self, seconds):
        if self._event.wait(seconds):
            raise Stopped()

    def stop(self, now=False):
        self.now = self.now or now
        with self._lock:
            self._event.set()
            cut = list(self._cut)
        for fn in cut:
            fn()

    @contextmanager
    def cutting(self, fn):
        """``fn`` is called when the run is stopped inside this block."""
        with self._lock:
            self._cut.append(fn)
            late = self._event.is_set()
        if late:
            fn()
        try:
            yield
        finally:
            with self._lock:
                self._cut.remove(fn)


@dataclass
class Options:
    scale: float                         # raw image px per picture px
    ground: float = 0.0                  # m per raw px; 0 = unknown
    margin: float = MARGIN_PX            # shown around the area, picture px
    model: str = MODEL
    mode: str = MODE_CLICKS
    effort: str = ""                     # "" = the model's own default
    scene: str = "tropical forest"
    typical: tuple = ()                  # (from, to) picture px: an ordinary crown's width, when the image
    #                                      has too few hand-drawn crowns to measure
    note: str = ""                       # anything else to tell Claude
    skip_palms: bool = True
    example: bool = True                 # show Claude some of the user's own crowns
    skip_existing: bool = True           # leave out trees that are outlined already
    refine: bool = False                 # draw every crown again from close by, then look for missed trees
    only_refine: bool = False            # that, for the crowns made here before; no first pass
    parallel: int = 3                    # pictures asked at the same time
    cache_dir: str = ""                  # answers are kept here: the same picture is not paid for twice ...
    ask_again: bool = False              # ... unless this is set

    @property
    def widest(self):
        """The width (raw px) from which a polygon is a plot, not a crown."""
        return MAX_CROWN_M / self.ground if self.ground else 5 * CROWN_PX * self.scale


@dataclass
class Known:
    """A crown outlined already (raw px)."""
    shape: object                        # its polygon; a coarse one will do
    by_hand: bool = True                 # not made by this tool: an example of a crown, and the measure of a run
    palm: bool = False
    name: str = ""
    made_areas: tuple = ()               # of the outlines this tool gave it (raw px); none = unknown
    read: object = None                  # () -> (polygon in full detail, palm), called when that is needed

    def load(self):
        """This crown in full detail. One made here that has none of its areas any more was corrected by the
        user, and counts as theirs."""
        if self.read is not None:
            (shape, self.palm), self.read = self.read(), None
            self.shape = shape or self.shape
        if self.made_areas and all(abs(self.shape.area - a) > 0.005 * a for a in self.made_areas):
            self.by_hand = True
        return self


@dataclass
class Picture:
    """One picture for Claude (raw px). ``core``: the part of the area it has to outline."""
    index: int
    core: object
    cell: tuple                          # its cell of the grid over the area
    box: tuple                           # what it shows
    size: tuple                          # (w, h) in its own px
    affine: tuple = ()                   # (x0, y0, sx, sy): px (x, y) is raw (x0 + x*sx, y0 + y*sy)


@dataclass
class Tree:
    """One tree of an answer: its clicks, or its outline (raw px)."""
    points: np.ndarray
    picture: int
    shape: object                        # the area they take up


@dataclass
class Answer:
    text: str = ""
    usage: dict = field(default_factory=dict)
    cost: float = 0.0                    # dollars (on a Claude login: what the API would have charged)
    seconds: float = 0.0
    stop_reason: str = ""
    model: str = ""                      # the one that answered
    cached: bool = False


@dataclass
class Plan:
    """What a run sends: made by prepare(), shown by the dialog before anything leaves the computer."""
    pictures: list
    look: tuple
    example: bytes = b""                 # JPEG
    example_crowns: list = field(default_factory=list)      # indices into ``known``
    example_note: str = ""               # "another part" / "a part" of the forest
    sizes: str = ""                      # what Claude is told about crown widths


@dataclass
class Outlook:
    """What a run is expected to take. (low, high) each."""
    pictures: int
    dollars: tuple = None                # None: no price known for this model
    minutes: tuple = (0.0, 0.0)
    close_ups: tuple = (0, 0)            # crowns the refine pass looks at
    searched: int = 0                    # pictures it searches for missed trees
    refine: tuple = None                 # its share of the dollars
    basis: str = "tests"                 # "own": from this project's answers; "guess": an effort never measured


@dataclass
class Result:
    crowns: list = field(default_factory=list)      # Nx2 arrays, raw px, in reading order
    names: list = field(default_factory=list)       # of each: the Known it is a new outline of, "" = a new crown
    pictures: int = 0
    answered: int = 0
    marked: int = 0                      # trees in the answers
    failed: list = field(default_factory=list)      # (name of the question, reason)
    cost: float = 0.0
    seconds: float = 0.0
    stopped: bool = False
    score: dict = None                   # compare() with the user's own crowns
    redrawn: int = 0                     # crowns the refine pass drew again
    missed: int = 0                      # trees it added
    same: list = field(default_factory=list)        # names of crowns that turned out to be a part of another one
    problem: str = ""                    # why the refine pass ended early, when the user can put it right


def _largest(g):
    return max(g.geoms, key=lambda q: q.area) if hasattr(g, "geoms") and len(g.geoms) else g


def polygon(pts):
    """The valid polygon of a ring, or None when it encloses nothing."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    if len(pts) < 3:
        return None
    g = _largest(Polygon(pts).buffer(0))
    return g if g.geom_type == "Polygon" and g.area > 0 else None


def width_of(g):
    """A crown's width: that of the circle of its area."""
    return 2.0 * math.sqrt(g.area / math.pi)


def _share(a, b):
    """How much of the smaller of two shapes the other one covers (0-1)."""
    return a.intersection(b).area / max(min(a.area, b.area), 1e-9)


def crowns_among(known, marks, widest):
    """The indices of the ``known`` polygons that are crowns. Not a crown but a plot: one wider than
    ``widest``, or with the centres of PLOT_TREES or more of ``marks`` (shapes of trees) inside that are
    each smaller than a third of it. Claude can cut a big crown in six, so a polygon that is no rectangle
    needs twice as many."""
    rest = [i for i, k in enumerate(known) if width_of(k.shape) <= widest]
    if not rest or not marks:
        return rest
    index = shapely.STRtree([m.centroid for m in marks])

    def plot(g):
        n = sum(marks[int(j)].area < g.area / 3.0 for j in index.query(g, predicate="contains"))
        return n >= PLOT_TREES and (n >= 2 * PLOT_TREES or g.area > PLOT_FILLS * g.minimum_rotated_rectangle.area)
    return [i for i in rest if not plot(known[i].shape)]


# --------------------------------------------------------------------------------
# Cutting the area into pictures
# --------------------------------------------------------------------------------
def _fits(w, h):
    return max(w, h) <= MAX_SIDE and math.ceil(w / PATCH) * math.ceil(h / PATCH) <= MAX_PATCHES


def _grid(w, h, margin):
    """(columns, rows): the fewest pictures over ``w`` x ``h`` picture px, each with its margin."""
    best = None
    for nx in range(1, int(math.ceil(w / (0.4 * MAX_SIDE))) + 2):
        pw = w / nx + 2 * margin
        if pw > MAX_SIDE:
            continue
        ph = min(MAX_SIDE, MAX_PATCHES // math.ceil(pw / PATCH) * PATCH)
        ny = max(1, int(math.ceil(h / (ph - 2 * margin) - 1e-9)))
        key = (nx * ny, abs(pw - (h / ny + 2 * margin)))
        if best is None or key < best[0]:
            best = (key, nx, ny)
    return best[1], best[2]


def plan_pictures(area, scale, raster_wh, margin=MARGIN_PX, side=0):
    """The Pictures over ``area`` (shapely polygon, raw px) at ``scale`` raw px per picture px: as few as
    possible, or about ``side`` px wide without their margins."""
    W, H = raster_wh
    area = area.intersection(_box(0, 0, W, H))
    if area.is_empty or area.area <= 0:
        return []
    margin = min(float(margin), 0.25 * MAX_SIDE)
    x0, y0, x1, y1 = area.bounds
    w, h = (x1 - x0) / scale, (y1 - y0) / scale
    nx, ny = (max(1, math.ceil(v / side - 0.15)) for v in (w, h)) if side else _grid(w, h, margin)
    out, m = [], margin * scale
    for r in range(ny):
        for c in range(nx):
            cell = (x0 + (x1 - x0) * c / nx, y0 + (y1 - y0) * r / ny,
                    x0 + (x1 - x0) * (c + 1) / nx, y0 + (y1 - y0) * (r + 1) / ny)
            core = area.intersection(_box(*cell))
            if nx * ny > 1 and core.area < (30 * scale) ** 2:
                continue                              # a corner of the area with no room for a tree's centre
            a, b, d, e = core.bounds
            box = (max(0, int(a - m)), max(0, int(b - m)),
                   min(W, int(math.ceil(d + m))), min(H, int(math.ceil(e + m))))
            w, h = (max(1, int(round((box[i + 2] - box[i]) / scale))) for i in (0, 1))
            while not _fits(w, h):                    # rounding outwards can add a pixel or two
                w, h = w - 1, h - 1
            out.append(Picture(len(out), core, cell, box, (w, h)))
    return out


def raster_size(reader):
    lv = reader._levels[0]
    return int(lv["width"]), int(lv["height"])


def read_rgb(reader, window, size):
    """(h x w x 3 array, (x0, y0, sx, sy)): the image inside ``window`` (raw px) at ``size`` =
    (w, h) pixels, averaged from the pyramid level just finer. Pixel (x, y) covers raw
    x0 + x*sx ... x0 + (x+1)*sx: the window is rounded out to whole pixels of that level."""
    W, H = raster_size(reader)
    want = min((window[2] - window[0]) / size[0], (window[3] - window[1]) / size[1])
    level, f = 0, 1.0
    for i, lv in enumerate(reader._levels):
        fi = W / float(lv["width"])
        if f < fi <= want * 1.001:
            level, f = i, fi
    lw, lh = int(reader._levels[level]["width"]), int(reader._levels[level]["height"])
    fx, fy = W / float(lw), H / float(lh)
    step = max(1, int(want / f / 2.0))                # no such level: at least two samples per pixel
    x0, y0 = max(0, int(window[0] / fx)), max(0, int(window[1] / fy))
    x1, y1 = min(lw, int(math.ceil(window[2] / fx))), min(lh, int(math.ceil(window[3] / fy)))
    bands = [b for b in (0, 1, 2) if b < int(reader._levels[0].get("count") or 3)]
    a = np.asarray(reader.read_window(x0, y0, x1, y1, bands=bands, level=level, step=step))
    if a.size == 0:
        raise ValueError("no pixels could be read at %d, %d" % (window[0], window[1]))
    if a.shape[2] < 3:
        a = np.repeat(a[..., :1], 3, axis=2)
    if a.dtype != np.uint8:                           # NaN and negative NoData count as empty (0)
        a = np.maximum(np.nan_to_num(a.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    rw, rh = a.shape[1] * step * fx, a.shape[0] * step * fy
    if (a.shape[1], a.shape[0]) != tuple(size):
        shrink = a.shape[1] >= size[0] and a.shape[0] >= size[1]
        a = cv2.resize(np.ascontiguousarray(a), tuple(size),
                       interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)
    return np.ascontiguousarray(a), (x0 * fx, y0 * fy, rw / size[0], rh / size[1])


def _shown(a):
    """Where an image holds data: not black, nor (8-bit) white."""
    hi = a.max(-1)
    return (hi > 3) & (a.min(-1) < 252) if a.dtype == np.uint8 else hi > 0


def _drop_empty(reader, area, pictures):
    """Without the pictures of nothing: an orthomosaic is often empty towards its corners."""
    x0, y0, x1, y1 = (max(0, area.bounds[0]), max(0, area.bounds[1]), *area.bounds[2:])
    k = max(1.0, max(x1 - x0, y1 - y0) / 1000.0)
    a, (ox, oy, sx, sy) = read_rgb(reader, (x0, y0, x1, y1), (max(1, int((x1 - x0) / k)), max(1, int((y1 - y0) / k))))
    data, out = _shown(a), []
    for p in pictures:
        c0, r0, c1, r1 = p.core.bounds
        d = data[int((r0 - oy) / sy):int((r1 - oy) / sy) + 1, int((c0 - ox) / sx):int((c1 - ox) / sx) + 1]
        if d.any() and d.mean() > 0.02:
            p.index = len(out)
            out.append(p)
    return out


def look_of(reader, pictures):
    """(low, high) of each channel over the pictures (0.5 and 99.5 percentiles), the same for all."""
    seen = []
    for p in pictures[::max(1, math.ceil(len(pictures) / 8))]:
        a, _ = read_rgb(reader, p.box, (max(1, p.size[0] // 2), max(1, p.size[1] // 2)))
        q = a[_shown(a)]
        seen.append(q[::max(1, len(q) // 200_000)].astype(np.float32))
    lo, hi = np.percentile(np.concatenate(seen), (0.5, 99.5), axis=0).astype(np.float32)
    return lo, np.maximum(hi, lo + 1e-6)


def make_photo(rgb, look):
    """The picture Claude sees: haze off (``look``), then the light evened over ~1.2 m, so that
    crowns in the shade can be told apart as well."""
    lo, hi = look
    f = np.clip((rgb.astype(np.float32) - lo) / (hi - lo) * (_S1 - _S0) + _S0, 0, 255) / 255.0
    half = (max(1, f.shape[1] // 2), max(1, f.shape[0] // 2))
    light = cv2.GaussianBlur(cv2.resize(f.mean(2), half, interpolation=cv2.INTER_AREA), (0, 0), 11)
    light = cv2.resize(light, (f.shape[1], f.shape[0]))
    return (np.clip(f * np.clip(0.42 / np.maximum(light, 0.12), 0.8, 2.0)[..., None], 0, 1) * 255).astype(np.uint8)


def _ring(im, pts, colour, width):
    cv2.polylines(im, [np.round(np.asarray(pts, float) * 16).astype(np.int32).reshape(-1, 1, 2)], True, colour,
                  width, cv2.LINE_AA, 4)


def _label_edges(im):
    """Pixel coordinates along the top and left edges, every 100 px."""
    def text(t, x, y):
        for c, w in ((BLACK, 4), (YELLOW, 1)):
            cv2.putText(im, t, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, w, cv2.LINE_AA)
    for g in range(100, im.shape[1], 100):
        cv2.line(im, (g, 0), (g, 9), YELLOW, 1)
        text(str(g), g + 3, 14)
    for g in range(100, im.shape[0], 100):
        cv2.line(im, (0, g), (9, g), YELLOW, 1)
        text(str(g), 2, g - 3)
    return im


def picture_image(reader, pic, look):
    """``pic`` as Claude gets it (h x w x 3): the magenta line round its part of the area, and
    pixel labels along two edges. Sets ``pic.affine``."""
    a, pic.affine = read_rgb(reader, pic.box, pic.size)
    im = make_photo(a, look)
    x0, y0, sx, sy = pic.affine
    for g in getattr(pic.core, "geoms", [pic.core]):
        if g.geom_type == "Polygon":
            _ring(im, (np.array(g.exterior.coords) - (x0, y0)) / (sx, sy), MAGENTA, 2)
    return _label_edges(im)


def picture_jpeg(im):
    """The best JPEG that stays under the size a request may have."""
    for quality in (92, 85, 75, 60):
        data = ca.jpeg_bytes(im, quality)
        if len(data) <= MAX_JPEG:
            break
    return data


# --------------------------------------------------------------------------------
# What Claude is told
# --------------------------------------------------------------------------------
def pick_example(shapes, area, scale, raster_wh):
    """(window, indices) of the square of EXAMPLE_PX that ``shapes`` (crowns, raw px) fill best,
    away from ``area`` if it can be. None when no square holds MIN_FOR_EXAMPLE of them."""
    W, H = raster_wh
    side = min(EXAMPLE_PX * scale, W, H)
    if len(shapes) < MIN_FOR_EXAMPLE:
        return None
    arr = np.array(shapes, dtype=object)
    size, index, best = shapely.area(arr), shapely.STRtree(arr), None
    centres = shapely.get_coordinates(shapely.centroid(arr))
    for x, y in centres[::max(1, len(centres) // 300)]:
        x0, y0 = min(max(x - side / 2, 0), W - side), min(max(y - side / 2, 0), H - side)
        w = _box(x0, y0, x0 + side, y0 + side)
        ix = index.query(w, predicate="intersects")
        shown = shapely.area(shapely.intersection(arr[ix], w))
        if (shown > 0.5 * size[ix]).sum() < MIN_FOR_EXAMPLE:
            continue
        key = (not w.intersects(area), min(1.0, shown.sum() / w.area))
        if best is None or key > best[0]:
            best = (key, (x0, y0, x0 + side, y0 + side), ix)
    return (best[1], [int(i) for i in best[2]]) if best else None


def example_image(reader, window, shapes, look):
    """The example picture: ``shapes`` outlined in cyan."""
    a, (x0, y0, sx, sy) = read_rgb(reader, window, (EXAMPLE_PX, EXAMPLE_PX))
    im = make_photo(a, look)
    for g in shapes:
        ring = (np.array(g.exterior.coords) - (x0, y0)) / (sx, sy)
        _ring(im, ring, BLACK, 4)
        _ring(im, ring, CYAN, 2)
    return im


def size_text(widths, typical=()):
    """What Claude is told about how wide crowns are (picture px)."""
    def r(v):
        return int(round(v, -1))
    if len(widths) >= MIN_FOR_SIZES:
        a, b, c, d = np.percentile(widths, (25, 75, 90, 99.5))
        t = "Half of the crowns in this forest are %d to %d px across in this photo, and one in ten is wider " \
            "than %d px" % (r(a), r(b), r(c))
        return t + (", up to about %d px." % r(d) if d > 1.3 * c else ".")
    if typical:
        return "Most crowns in this forest are %d to %d px across in this photo." % (r(typical[0]), r(typical[1]))
    return ""


def instructions(pic, plan, opt):
    """The text that goes with a picture. Its wording was tested against hand-drawn crowns: "all of the
    same leaf size, colour and texture" and the bare branches of leafless trees made a difference;
    colour indices and longer explanations did not."""
    clicks = opt.mode != MODE_OUTLINE
    cm = opt.scale * opt.ground * 100.0
    mark = "Mark" if clicks else "Draw"
    out = []
    if clicks:
        out.append("Mark the tree crowns in an aerial photo for Smart Canopy, a tool that finds the edge of a crown "
                   "from clicks inside it. You decide by eye what is one tree and where to click; the tool draws the "
                   "edges later, without you.")
    else:
        out.append("Draw the outlines of the tree crowns in an aerial photo. You decide by eye what is one tree and "
                   "where the edge of its crown runs.")
    out.append("Look once, answer once. Decide quickly, and don't describe the trees or reason about them one by one.")
    t = ("photo.jpg: %s seen straight from above, %d x %d px%s. The small yellow labels along the top and left edges "
         "are pixel coordinates of the whole picture: (0, 0) is the top left, x goes right, y goes down."
         % (opt.scene.strip() or "forest", pic.size[0], pic.size[1], ", %.1f cm per pixel" % cm if cm else ""))
    if plan.example:
        t += ("\nexample.jpg: %s of the same forest at the same scale, with finished outlines in cyan, to show what "
              "counts as one crown. A few small trees were left out in it; don't leave them out in yours."
              % plan.example_note)
    out.append(t)
    out.append('Answer with compact JSON without spaces, and nothing else: {"1":[[x,y],[x,y],...],"2":[[x,y],...],...}. '
               "Each list holds the %s, in pixels of the whole picture."
               % ("clicks of one tree" if clicks else
                  "outline of one tree: points in order along the edge of its crown, all the way round"))
    rules = [
        "Which trees: every tree whose centre is inside the magenta line. " +
        ("Click on its whole crown, also on the parts outside the line." if clicks else
         "Draw its whole crown, also the parts outside the line."),
        "- A crown is everything of one tree seen from above: its foliage, all of the same leaf size, colour and "
        "texture, or its bare branches when it has lost its leaves. A big crown is a group of lobes with small gaps "
        "and shadows between them. It is one tree, with %s, never one tree per lobe."
        % ("clicks on all its lobes" if clicks else "one outline around all its lobes"),
        "- Some trees may have no leaves. Such a crown is a net of pale grey, white or brownish branches that spread "
        "from its middle, with lower green plants showing through. It is a tree like the others: %s it out to the "
        "tips of its branches, as one tree. The green between its branches is not another tree." % mark.lower(),
        "- The edge of a crown is where leaf size, colour or texture changes to a neighbour's, where leaves change to "
        "bare branches, or where a dark gap separates two trees. Foliage that differs in leaf size, colour or texture "
        "belongs to different trees.",
        "- %s%s small ones too, down to about 60 px, if they reach the top of the canopy."
        % (plan.sizes + " " if plan.sizes else "", mark),
        "- Leave out %sdark gaps and low shaded plants." % ("palms, " if opt.skip_palms else "")]
    if opt.note.strip():
        rules.append("- From the person who knows this forest: " + " ".join(opt.note.split()))
    out.append("\n".join(rules))
    if clicks:
        out.append("How to click: 16 to 28 clicks per tree, about 16 on a small crown and 28 on a big one. Put 10 to 16 "
                   "of them in a ring all the way round, a little inside the edge (about a fifth of the way from the "
                   "edge to the middle), and spread the rest evenly over the inside, on every lobe. The tool's brush is "
                   "small: it leaves out foliage that has no click near it, so leave no part of the crown empty. On a "
                   "tree without leaves, spread them over the whole crown in the same way, on branches and between them. "
                   "Follow the real shape of each crown, not a fixed pattern. Never click on a neighbour or on a gap at "
                   "the edge.")
    else:
        out.append("How to draw: 16 to 28 points per tree, about 16 on a small crown and 28 on a big one, right on the "
                   "edge of the crown, closer together where the edge bends. Follow the real shape of each crown with "
                   "its dents, not a circle or a fixed pattern. The outlines of neighbours may touch but not overlap.")
    return "\n\n".join(out)


def prepare(reader, area, opt, known=()):
    """The Plan of a run over ``area`` (shapely polygon, raw px): reads the image, asks nobody."""
    wh = raster_size(reader)
    pictures = plan_pictures(area, opt.scale, wh, opt.margin)
    if not pictures:
        raise ValueError("The area lies outside the image.")
    pictures = _drop_empty(reader, area, pictures)
    if not pictures:
        raise ValueError("The image is empty in this area.")
    plan = Plan(pictures, look_of(reader, pictures))
    if opt.only_refine:
        return plan
    own = [i for i in crowns_among(known, [k.shape for k in known], opt.widest) if known[i].by_hand]
    plan.sizes = size_text([width_of(known[i].shape) / opt.scale for i in own], opt.typical)
    hit = pick_example([known[i].shape for i in own], area, opt.scale, wh) if opt.example else None
    if hit:
        window, ix = hit
        plan.example_crowns = [own[i] for i in ix if not (known[own[i]].load().palm and opt.skip_palms)]
        plan.example_note = "a part" if _box(*window).intersects(area) else "another part"
        plan.example = picture_jpeg(example_image(reader, window, [known[i].shape for i in plan.example_crowns],
                                                  plan.look))
    return plan


# --------------------------------------------------------------------------------
# Asking Claude
# --------------------------------------------------------------------------------
def cost_of(model, usage):
    """Dollars for the tokens of ``usage``; 0.0 for a model whose price is not listed."""
    p = PRICES.get(model, (0.0, 0.0))
    return (int(usage.get("input_tokens") or 0) * p[0] + int(usage.get("output_tokens") or 0) * p[1]) / 1e6


def _mpx(core, scale):
    """The size of a question about an area: millions of picture px, with a rim for the crowns that reach
    over its edge."""
    return (math.sqrt(core.area / scale ** 2 / 1e6) + 0.15) ** 2


def past_usage(cache_dir):
    """What the questions of this project have taken so far (the lines _note_usage wrote)."""
    out = []
    try:
        with open(os.path.join(cache_dir, USAGE_FILE), "r", encoding="utf-8") as fh:
            for line in fh:
                try:
                    out.append(json.loads(line))
                except ValueError:                    # half a line, from a computer that went down
                    pass
    except OSError:
        pass
    return [d for d in out if isinstance(d, dict) and d.get("size") and d.get("out")]


def _level(effort):
    """An effort as the tables have it: medium is what the models do by themselves."""
    return "" if effort in (None, "medium") else effort


def _own(opt, kind, past, cli=None):
    """The last answers of this kind in ``past`` that say what the next ones will be like; fewer than three say
    nothing."""
    own = [d for d in past if d.get("kind") == kind and d.get("model") == opt.model
           and _level(d.get("effort")) == _level(opt.effort) and (cli is None or (d.get("via") == "cli") == cli)][-60:]
    return own if len(own) >= 3 else []


def _spread(own, key):
    """(low, high) of ``key`` per unit of size."""
    return np.percentile([(d.get(key) or 0) / d["size"] for d in own], (15, 85)) * (0.9, 1.1)


def _rates(opt, kind, past, cli):
    """((tokens low, high), seconds(tokens, size) -> (low, high), "own" / "tests" / "guess"): what a question
    of this kind takes per unit of its size."""
    own = _own(opt, kind, past, cli)
    if own:
        sec = _spread(own, "s")
        return _spread(own, "out"), lambda tokens, size: (sec[0] * size, sec[1] * size), "own"
    family = next((f for f in SPEED if f in opt.model), "opus")
    think, speed = THINKING[family][_level(opt.effort)], SPEED[family]
    wait = (15.0, 40.0) if cli else (2.0, 6.0)        # Claude Code starts up and opens the pictures one by one
    return ((TOKENS[kind][0] * think[0], TOKENS[kind][1] * think[1]),
            lambda tokens, size: (tokens[0] / speed[1] + wait[0], tokens[1] / speed[0] + wait[1]),
            "tests" if _level(opt.effort) in ("", "low") else "guess")


def _fill(size, opt):
    """How many crowns it takes to fill an area (picture px^2) when their widths are spread evenly, on a log scale,
    from the smallest to the largest of "most crowns"."""
    lo, hi = opt.typical or (0.76 * CROWN_PX, 1.24 * CROWN_PX)       # 8-13 m
    lo = max(lo, hi / 50.0)
    square = (hi ** 2 - lo ** 2) / (2.0 * math.log(hi / lo)) if hi > 1.01 * lo else hi ** 2       # the mean of width^2
    return size / (math.pi / 4.0 * square)


def _fine(opt):
    """Raw px per px of the pictures that are searched for missed trees: never finer than the image."""
    return max(opt.scale / SEARCH_ZOOM, min(1.0, opt.scale))


def estimate(plan, opt, past=(), cli=False, crowns=None):
    """The Outlook of a run. ``past``: past_usage() of the project, which is better than the figures from the tests
    once it holds three answers of the same model and effort. ``crowns``: how many there are to refine
    (Options.only_refine). ``cli``: through Claude Code."""
    price, basis = PRICES.get(opt.model), []

    def stage(kind, sizes, tokens_in):
        """((dollars low, high), (minutes low, high)) of questions of these sizes."""
        if not len(sizes):
            return np.zeros(2), np.zeros(2)
        rate, seconds, came_from = _rates(opt, kind, past, cli)
        basis.append(came_from)
        mid = math.sqrt(rate[0] * rate[1])            # many questions vary less than one
        rate = [mid * (r / mid) ** max(0.5, len(sizes) ** -0.25) for r in rate]
        out = np.array([[r * v for r in rate] for v in sizes])
        dollars = (out.sum(0) * price[1] + sum(tokens_in) * price[0]) / 1e6 if price else np.zeros(2)
        took, k = np.array([seconds(o, v) for o, v in zip(out, sizes)]) / 60.0, min(max(1, opt.parallel), len(sizes))
        # at best the work is shared evenly, at worst the longest question is the last one to start
        return dollars, np.array([max(took[:, 0].sum() / k, took[:, 0].max()),
                                  took[:, 1].sum() / k + (1.0 - 1.0 / k) * took[:, 1].max()])

    def patches(w, h):
        return math.ceil(w / PATCH) * math.ceil(h / PATCH)

    look = Outlook(0 if opt.only_refine else len(plan.pictures))
    dollars, minutes = np.zeros(2), np.zeros(2)
    if not opt.only_refine:
        shown = patches(EXAMPLE_PX, EXAMPLE_PX) if plan.example else 0
        dollars, minutes = stage(opt.mode, [_mpx(p.core, opt.scale) for p in plan.pictures],
                                 [1200 + patches(*p.size) + shown for p in plan.pictures])
    if opt.refine or opt.only_refine:
        area = sum(p.core.area for p in plan.pictures)
        own, new = _own(opt, opt.mode, past), _own(opt, KIND_SEARCH, past)
        if crowns is None and not own:
            shown = [n * _fill(area / opt.scale ** 2, opt) for n in CLOSE_UPS]
        else:
            there = [n * area / opt.scale ** 2 / 1e6 for n in _spread(own, "trees")] if crowns is None else [crowns] * 2
            shown = [n + m for n, m in zip(there, _spread(new, "trees") * area / _fine(opt) ** 2 / 1e6)] if new else \
                [n * (1 + m) for n, m in zip(there, MISSED)]
        look.close_ups = tuple(int(math.ceil(n)) for n in shown)
        cell = (SEARCH_PX * _fine(opt)) ** 2
        look.searched = max(1, int(math.ceil(1.1 * area / cell)))
        more = stage(KIND_SEARCH, [(math.sqrt(min(cell, area) / _fine(opt) ** 2 / 1e6) + 0.15) ** 2] * look.searched,
                     [700 + patches(*[SEARCH_PX + 2 * SEARCH_MARGIN] * 2)] * look.searched)
        for i, n in enumerate(look.close_ups):
            a, b = stage(KIND_CLOSE, [CLOSE_GROUP] * math.ceil(n / CLOSE_GROUP), [])
            more[0][i] += a[i] * n / (CLOSE_GROUP * math.ceil(n / CLOSE_GROUP)) if n else 0.0
            more[0][i] += n * (patches(CLOSE_PX, CLOSE_PX) + 110) * (price[0] if price else 0.0) / 1e6
            more[1][i] += b[i]
        look.refine, dollars, minutes = tuple(more[0]) if price else None, dollars + more[0], minutes + more[1]
    look.dollars, look.minutes = tuple(dollars) if price else None, tuple(minutes)
    look.basis = "guess" if "guess" in basis else "tests" if "tests" in basis else "own"
    return look


_PAIR = r"\[\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*\]"
_LIST = re.compile(r"\[\s*%s(?:\s*,\s*%s)*\s*\]" % (_PAIR, _PAIR))
_KEYED = re.compile(r'"[^"\d]{0,12}(\d{1,6})[^"\d]{0,8}"\s*:\s*\[?\s*(%s)' % _LIST.pattern)


def parse_answer(text):
    """[Nx2 array, one per tree] (picture px), or None when the text holds no answer at all.
    Words around the JSON don't matter, and of an answer that was cut off the complete trees count."""
    trees = [np.array(json.loads(m.group(0)), float) for m in _LIST.finditer(text or "")]
    if not trees and not re.search(r"\{\s*\}", text or ""):       # {} = no trees in this picture
        return None
    return trees


def parse_keyed(text):
    """{number: Nx2 array} of an answer like {"1":[[x,y],...],...}; "crown_1.jpg" is 1 as well."""
    return {int(m.group(1)): np.array(json.loads(m.group(2)), float) for m in _KEYED.finditer(text or "")}


def _cache_key(text, images, opt):
    h = hashlib.sha256(("%s|%s|" % (opt.model, opt.effort)).encode())
    h.update(text.encode())
    for name, jpg in images:
        h.update(name.encode() + hashlib.sha256(jpg).digest())
    return h.hexdigest()


_BOOK = threading.Lock()


def _note_usage(client, answer, opt, kind, size, trees):
    """One line for the estimates of later runs."""
    u = answer.usage
    line = {"at": int(time.time()), "model": answer.model or opt.model, "effort": opt.effort, "kind": kind,
            "via": "cli" if isinstance(client, ca.CliClient) else "api", "size": round(size, 4), "trees": trees,
            "in": int(u.get("input_tokens") or 0), "out": int(u.get("output_tokens") or 0),
            "s": round(answer.seconds, 1), "usd": round(answer.cost, 5)}
    try:
        os.makedirs(opt.cache_dir, exist_ok=True)
        with _BOOK, open(os.path.join(opt.cache_dir, USAGE_FILE), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(line) + "\n")
    except OSError:
        logging.warning("[crown outliner] could not write %s", USAGE_FILE, exc_info=True)


def ask_claude(client, text, images, opt, stopper, kind="", size=0.0, read=None):
    """The Answer to one question. ``images``: [(name, JPEG bytes)], the photo last. ``kind`` and ``size`` (see
    TOKENS) are for the estimates of later runs. ``read``: what makes something of the text, None when it holds no
    answer (parse_answer)."""
    path = os.path.join(opt.cache_dir, _cache_key(text, images, opt) + ".json") if opt.cache_dir else ""
    if path and not opt.ask_again and os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return Answer(**{**json.load(fh), "cached": True})
        except (OSError, ValueError, TypeError):
            logging.warning("[crown outliner] unreadable answer kept in %s: asking again", path)
    t0 = time.perf_counter()
    ask = _ask_cli if isinstance(client, ca.CliClient) else _ask_api
    answer = ask(client, text, images, opt, stopper)
    answer.seconds = time.perf_counter() - t0
    if answer.stop_reason == "refusal":
        raise RuntimeError("Claude declined to answer for this picture")
    trees = (read or parse_answer)(answer.text)
    if trees is None:
        raise RuntimeError("the answer held no list of trees: %s" % (" ".join(answer.text.split())[:120] or "empty"))
    if opt.cache_dir and kind and size:
        _note_usage(client, answer, opt, kind, size, len(trees))
    if path and answer.stop_reason in ("", "end_turn"):
        os.makedirs(opt.cache_dir, exist_ok=True)
        part = "%s.%d.part" % (path, threading.get_ident())
        with open(part, "w", encoding="utf-8") as fh:
            json.dump({k: v for k, v in answer.__dict__.items() if k != "cached"}, fh)
        os.replace(part, path)
    return answer


class _Again(RuntimeError):
    """A failure worth another try: rate limit, overload, a dropped connection."""

    def __init__(self, text, after=0.0):
        super().__init__(text)
        self.after = after


def _ask_api(session, text, images, opt, stopper):
    """One streamed request, tried again when the API is busy or the connection drops."""
    import requests
    content = []
    for name, jpg in images:
        content += [{"type": "text", "text": name + ":"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                 "data": base64.b64encode(jpg).decode()}}]
    content.append({"type": "text", "text": text})
    # thinking counts as output: a crowded picture took Opus 54,000 tokens
    body = {"model": opt.model, "max_tokens": 64000 if "haiku-4" in opt.model else 128000, "stream": True,
            "messages": [{"role": "user", "content": content}]}
    if opt.effort:
        body["output_config"] = {"effort": opt.effort}
    headers = {"x-api-key": session.api_key, "anthropic-version": API_VERSION, "content-type": "application/json"}
    if "haiku" not in opt.model:             # a picture that a safety check stops by mistake goes to another model
        body["fallbacks"] = "default"
        headers["anthropic-beta"] = FALLBACK_BETA
    last = None
    for attempt in range(RETRIES):
        stopper.check()
        try:
            with session.post(ca.API_URL, headers=headers, json=body, stream=True, timeout=(30, 300)) as resp:
                if resp.status_code == 400 and "fallbacks" in body:      # a model without one
                    last = _error_text(resp)
                    del body["fallbacks"], headers["anthropic-beta"]
                    continue
                if resp.status_code != 200:
                    _raise_http(resp, opt.model)
                return _read_stream(resp, opt.model, stopper)
        except (_Again, requests.RequestException) as exc:
            last = exc
            stopper.sleep(max(getattr(exc, "after", 0.0), min(60.0, 5.0 * 2 ** attempt)))
    raise RuntimeError("no answer after %d tries: %s" % (RETRIES, last))


def _error_text(resp):
    try:
        return str(resp.json()["error"]["message"])[:300]
    except (ValueError, KeyError, TypeError):
        return (resp.text or "")[:300]


def _raise_http(resp, model):
    """SystemExit for what only the user can put right, _Again for what passes."""
    code, why = resp.status_code, _error_text(resp)
    if code in (401, 403):
        raise SystemExit("The API rejected the key (HTTP %d: %s). Check the key, or use your Claude login instead."
                         % (code, why))
    if code == 404:
        raise SystemExit("Unknown model '%s' (HTTP 404)." % model)
    if code == 429 or code >= 500:
        try:
            after = min(120.0, float(resp.headers.get("retry-after") or 0))
        except (TypeError, ValueError):
            after = 0.0
        raise _Again("HTTP %d: %s" % (code, why), after)
    raise SystemExit("The API refused the request (HTTP %d): %s" % (code, why))      # it would refuse every picture


def _read_stream(resp, model, stopper):
    out, a = [], Answer(model=model)
    for line in resp.iter_lines():
        stopper.check()
        if not line.startswith(b"data:"):
            continue
        ev = json.loads(line[5:])
        kind = ev.get("type")
        if kind == "message_start":
            m = ev.get("message") or {}
            a.model = m.get("model") or model
            a.usage.update({k: v for k, v in (m.get("usage") or {}).items() if isinstance(v, int)})
        elif kind == "content_block_start" and (ev.get("content_block") or {}).get("type") == "fallback":
            a.model = (ev["content_block"].get("to") or {}).get("model") or a.model
        elif kind == "content_block_delta" and (ev.get("delta") or {}).get("type") == "text_delta":
            out.append(ev["delta"]["text"])
        elif kind == "message_delta":
            a.stop_reason = (ev.get("delta") or {}).get("stop_reason") or a.stop_reason
            a.usage.update({k: v for k, v in (ev.get("usage") or {}).items() if isinstance(v, int)})
        elif kind == "error":
            raise _Again(str((ev.get("error") or {}).get("message")))
        elif kind == "message_stop":
            a.text = "".join(out)
            a.cost = cost_of(a.model, a.usage)
            return a
    raise _Again("the connection ended in the middle of the answer")


def _ask_cli(client, text, images, opt, stopper):
    """One run of Claude Code (``claude -p``) on the user's own login."""
    with tempfile.TemporaryDirectory(prefix="canopie_outline_") as td:
        for name, jpg in images:
            with open(os.path.join(td, name), "wb") as fh:
                fh.write(jpg)
        prompt = "Look at %s with the Read tool first, once, then answer. Use no other tool.\n\n%s" % (
            " and ".join(os.path.join(td, name) for name, _ in images), text)
        cmd = [client.cli_path, "-p", "--output-format", "json", "--tools", "Read", "--allowedTools", "Read",
               "--add-dir", td, "--no-session-persistence", "--strict-mcp-config", "--model", opt.model,
               "--system-prompt", "You mark tree crowns in aerial photos."]
        if opt.effort:
            cmd += ["--effort", opt.effort]
        env = dict(os.environ)
        env.setdefault("CLAUDE_CODE_MAX_OUTPUT_TOKENS", "128000")      # a crowded picture needs more than the default
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                encoding="utf-8", errors="replace", cwd=td, env=env,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        with stopper.cutting(proc.kill):
            try:
                stdout, stderr = proc.communicate(prompt, timeout=CLI_TIMEOUT)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                raise RuntimeError("no answer from Claude Code after %d minutes" % (CLI_TIMEOUT // 60))
        stopper.check()
    if not stdout.strip():
        raise RuntimeError("Claude Code stopped with an error (exit %d): %s" % (proc.returncode, stderr.strip()[:300]))
    stats = {}
    ca._CLI_PATH_HINT[0] = client.cli_path
    data = ca.read_cli_output(stdout, stats)
    return Answer(text=str(data.get("result") or ""), cost=float(stats.get("cost_usd") or 0.0), model=opt.model,
                  usage={"input_tokens": stats.get("input_tokens_total", 0),
                         "output_tokens": stats.get("output_tokens", 0)},
                  stop_reason=str(data.get("stop_reason") or ""))


# --------------------------------------------------------------------------------
# From the answers to crowns
# --------------------------------------------------------------------------------
def to_trees(answer, pic, opt):
    """The Trees of an answer, in raw px. Points far outside the picture are dropped."""
    x0, y0, sx, sy = pic.affine
    w, h = pic.size
    out = []
    for p in parse_answer(answer.text) or []:
        ok = (p[:, 0] >= -0.03 * w) & (p[:, 0] <= 1.03 * w) & (p[:, 1] >= -0.03 * h) & (p[:, 1] <= 1.03 * h)
        p = np.clip(p[ok], 0, (w, h))
        if not len(p):
            continue
        raw = p * (sx, sy) + (x0, y0)
        g = polygon(raw) if opt.mode == MODE_OUTLINE else MultiPoint(raw).convex_hull.buffer(4 * opt.scale)
        if g is not None:
            out.append(Tree(raw, pic.index, g))
    return out


def merge_seams(trees, pictures):
    """(trees with each tree once, how many were dropped). Trees of different pictures that share
    more than half of the smaller one are the same tree: of such a group stays what the picture
    says in whose cell the group's centre lies."""
    if len(trees) < 2:
        return list(trees), 0
    index = shapely.STRtree([t.shape for t in trees])
    link = {i: set() for i in range(len(trees))}
    for i, t in enumerate(trees):
        for j in index.query(t.shape, predicate="intersects"):
            j = int(j)
            if j > i and trees[j].picture != t.picture and _share(t.shape, trees[j].shape) > 0.5:
                link[i].add(j)
                link[j].add(i)
    cells = {p.index: _box(*p.cell) for p in pictures}
    seen, drop = set(), set()
    for i in link:
        if i in seen or not link[i]:
            continue
        group, todo = set(), [i]
        while todo:
            j = todo.pop()
            if j not in group:
                group.add(j)
                todo += link[j]
        seen |= group
        centre = unary_union([trees[j].shape for j in group]).centroid
        keep = min({trees[j].picture for j in group}, key=lambda q: (cells[q].distance(centre), q))
        drop |= {j for j in group if trees[j].picture != keep}
    return [t for i, t in enumerate(trees) if i not in drop], len(drop)


def leave_out(trees, known):
    """(trees that are not outlined yet, how many are): those that share more than half of the
    smaller one with a crown of ``known``."""
    if not trees or not known:
        return list(trees), 0
    index = shapely.STRtree([k.shape for k in known])
    new = [t for t in trees
           if not any(_share(t.shape, known[int(j)].shape) > 0.5 for j in index.query(t.shape, predicate="intersects"))]
    return new, len(trees) - len(new)


def _neighbours(trees, known):
    """The outlines of ``known`` crowns, in full detail, that a new crown could run into."""
    if not trees or not known:
        return []
    room = [t.shape.buffer(0.5 * width_of(t.shape)) for t in trees]
    hit = shapely.STRtree([k.shape for k in known]).query(room, predicate="intersects")[1]
    return [known[int(i)].load().shape for i in np.unique(hit)]


def _u8(a, look):
    """Pixels for Smart Canopy: an 8-bit image's own, others stretched."""
    return a if a.dtype == np.uint8 else np.clip((a - look[0]) / (look[1] - look[0]) * 255.0, 0, 255).astype(np.uint8)


def trace_clicks(reader, trees, look, opt, blocked=(), stopper=None, progress=None):
    """{index: Nx2 outline (raw px)}: Smart Canopy on each tree's clicks. The clicks of the trees
    around it are erased, and crowns found before it (small ones first) or ``blocked`` (outlined
    already) are not crossed. Trees too far apart to touch are traced at the same time."""
    if not trees:
        return {}
    F = max(opt.scale / TRACE, 1.0)                   # raw px per px Smart Canopy sees; never finer than the image
    u = opt.scale / F / TRACE                         # 1, or less in a coarse image: the sizes below are px at F
    W, H = raster_size(reader)
    hull = [MultiPoint(t.points).convex_hull for t in trees]
    rad = [float(np.clip(math.sqrt(g.buffer(6 * u * F).area / math.pi) / F / 4.5 * BRUSH, 5 * BRUSH * u, 30 * u))
           for g in hull]
    index, widest = shapely.STRtree(hull), max(rad)
    fixed = shapely.STRtree(list(blocked)) if len(blocked) else None

    def around(g, d):
        x0, y0, x1, y1 = g.bounds
        return [int(j) for j in index.query(_box(x0 - d, y0 - d, x1 + d, y1 + d))]

    order = sorted(range(len(trees)), key=lambda i: hull[i].area)
    rank, wave = {i: n for n, i in enumerate(order)}, {}
    for i in order:
        wave[i] = 1 + max((wave[j] for j in around(hull[i], 5.5 * F * (rad[i] + widest)) if rank[j] < rank[i]
                           and hull[j].distance(hull[i]) < 5.5 * F * (rad[i] + rad[j])), default=0)
    found = {}

    def one(i):
        if stopper is not None and stopper.now:
            raise Stopped()
        p, r = trees[i].points, rad[i]
        pad = (6 * r + 10) * F
        lo, hi = np.maximum(p.min(0) - pad, 0), np.minimum(p.max(0) + pad, (W, H))
        size = tuple(int(round(v)) for v in (hi - lo) / F)
        if min(size) < 10:
            return i, None
        a, (x0, y0, sx, sy) = read_rgb(reader, (*lo, *hi), size)
        window = _box(*lo, *hi)

        def px(q):
            return (np.asarray(q, float) - (x0, y0)) / (sx, sy) - 0.5
        strokes = [(q[None], r, False) for q in px(p)]
        for j in index.query(window):
            if j != i:
                q = trees[j].points
                q = q[((q > lo) & (q < hi)).all(1)]
                strokes += [(v[None], min(r, rad[j]) * 0.8, True) for v in px(q)]
        rings = [found[j] for j in around(window, 5.5 * F * widest) if j in found]
        if fixed is not None:
            rings += [np.array(blocked[int(j)].exterior.coords) for j in fixed.query(window)]
        stop = np.zeros(a.shape[:2], np.uint8)
        for q in rings:
            cv2.fillPoly(stop, [np.round(px(q) * 16).astype(np.int32).reshape(-1, 1, 2)], 1, cv2.LINE_8, 4)
        cv2.setRNGSeed(1)                             # this thread's: the same clicks give the same crown
        res = select_canopy(_u8(a, look), strokes, CanopyParams(grow=GROW, work_px=WORK_PX, contour_sigma=CONTOUR_SIGMA),
                            stop if stop.any() else None)
        ring = (res.polygon + 0.5) * (sx, sy) + (x0, y0) if len(res.polygon) >= 4 else None
        g = polygon(ring) if ring is not None else None
        # less than that is a leftover between the crowns around it, not a tree
        return i, ring if g is not None and g.area >= 0.3 * hull[i].area else None

    done = 0
    with ThreadPoolExecutor(max(1, min(4, (os.cpu_count() or 2) // 2))) as pool:
        for w in range(1, max(wave.values()) + 1):
            for i, p in list(pool.map(one, [i for i in order if wave[i] == w])):
                done += 1
                if p is not None:
                    found[i] = p
            if progress is not None:
                progress(done, len(trees))
    return found


def tidy_outlines(trees, blocked=()):
    """{index: Nx2 outline (raw px)} of trees Claude outlined itself, without overlaps: the smaller
    tree is on top, and crowns outlined already (``blocked``) are above both. A tree with less than
    30 % left is dropped."""
    if not trees:
        return {}
    shapes = [t.shape for t in trees]
    index = shapely.STRtree(shapes)
    fixed = shapely.STRtree(list(blocked)) if len(blocked) else None
    done = {}
    for i in sorted(range(len(shapes)), key=lambda i: shapes[i].area):
        g = shapes[i]
        above = [done[int(j)] for j in index.query(g, predicate="intersects") if int(j) in done]
        if fixed is not None:
            above += [blocked[int(j)] for j in fixed.query(g, predicate="intersects")]
        rest = _largest(g.difference(unary_union(above))) if above else g
        if rest.geom_type == "Polygon" and rest.area >= 0.3 * g.area:
            done[i] = rest
    return {i: np.array(g.exterior.coords[:-1]) for i, g in done.items()}


def compare(found, reference):
    """``reference`` crowns matched one to one with ``found`` ones by overlap: {"n", "found" (IoU of
    FOUND_IOU or more), "iou" (mean; 0 for a crown without a match)}. None without a reference."""
    if not reference:
        return None
    pairs = []
    if found:
        index = shapely.STRtree(found)
        for i, r in enumerate(reference):
            for j in index.query(r, predicate="intersects"):
                both = r.intersection(found[int(j)]).area
                pairs.append((both / max(r.area + found[int(j)].area - both, 1e-9), i, int(j)))
    best, used = {}, set()
    for iou, i, j in sorted(pairs, reverse=True):
        if i not in best and j not in used:
            best[i] = iou
            used.add(j)
    v = [best.get(i, 0.0) for i in range(len(reference))]
    return {"n": len(v), "found": sum(x >= FOUND_IOU for x in v), "iou": float(np.mean(v))}


# --------------------------------------------------------------------------------
# The refine pass
# --------------------------------------------------------------------------------
def _refine_rules(opt):
    """What a crown is, for the questions of the refine pass."""
    out = ["- A crown is everything of one tree seen from above: its foliage, all of the same leaf size, colour and "
           "texture, or its bare branches when it has lost its leaves. A big crown is a group of lobes with small gaps "
           "and shadows between them: one tree, with one outline around all its lobes.",
           "- A tree without leaves is a net of pale grey, white or brownish branches that spread from its middle, with "
           "lower green plants showing through. Draw it out to the tips of its branches. The green between its branches "
           "is not another tree.",
           "- Foliage that differs in leaf size, colour or texture belongs to different trees.",
           "- Dark gaps, shadows and low shaded plants around a crown stay outside its outline."]
    if opt.note.strip():
        out.append("- From the person who knows this forest: " + " ".join(opt.note.split()))
    return out


def close_up_text(opt):
    """The text that goes with close-ups. The outline a crown has so far is not mentioned, nor drawn in the picture:
    asked to correct a line it could see, Claude kept to it (mean IoU 0.65 before, 0.72 with the line, 0.78 without,
    on the same 65 crowns)."""
    return "\n\n".join((
        "Draw the outlines of tree crowns in an aerial photo.",
        "Every picture is a close-up of %s seen straight from above, %d x %d px. A small yellow cross stands on one tree: "
        "draw the outline of the whole crown of that tree. It takes up very roughly half of the picture's width, but it "
        "can be much smaller or larger." % (opt.scene.strip() or "forest", CLOSE_PX, CLOSE_PX),
        "\n".join(["- Start at the cross and go outwards in every direction as long as the foliage stays the same. The edge "
                   "is where leaf size, colour or texture changes to a neighbour's, where leaves change to bare branches, "
                   "or where a dark gap separates two trees."] + _refine_rules(opt)),
        'Answer with compact JSON without spaces, and nothing else: {"1":[[x,y],[x,y],...],"2":[[x,y],...],...}. For each '
        'picture (crown_1.jpg is "1") one outline: 24 to 36 points in order along the edge of the crown, all the way '
        "round, closer together where the edge bends. The points are in pixels of that picture: the small yellow labels "
        "along the top and left edges show them, (0, 0) is the top left, x goes right, y goes down.",
        "Look at each picture once, decide quickly, and don't describe the trees."))


def search_text(pic, opt):
    """The text that goes with a picture that is searched for missed trees."""
    cm = pic.affine[2] * opt.ground * 100.0
    return "\n\n".join((
        "Find the tree crowns that were missed in an aerial photo, and draw their outlines.",
        "The picture shows %s seen straight from above, %d x %d px%s. The cyan lines are the crowns that are outlined "
        "already: leave them as they are. Look at the canopy between the lines, all over the picture: every tree there that "
        "has no line yet is one that was missed. Draw it, small ones too if they reach the top of the canopy. Some pictures "
        "have many of them, some have none."
        % (opt.scene.strip() or "forest", *pic.size, ", %.1f cm per pixel" % cm if cm else ""),
        "\n".join(_refine_rules(opt) + [
            "- Leave out what is not a crown of its own: %slow shaded plants, gaps, and strips at the edge of a crown that "
            "has its line already." % ("palms, " if opt.skip_palms else "")]),
        'Answer with compact JSON without spaces, and nothing else: {"a":[[x,y],[x,y],...],"b":[[x,y],...],...}, one '
        "outline for every missed tree whose centre is inside the magenta line, or {} if there is none. An outline is "
        "20 to 32 points in order along the edge of the crown, all the way round, closer together where the edge bends. "
        "The points are in pixels of the whole picture: the small yellow labels along the top and left edges show them, "
        "(0, 0) is the top left, x goes right, y goes down.",
        "Look at the picture once, decide quickly, and don't describe the trees."))


def middle_of(g):
    """The middle of the widest spot of a crown (raw px): where its cross goes."""
    try:
        c = polylabel(g, max(width_of(g) / 50.0, 0.5))
    except Exception:                                 # GEOS, on an outline that is hardly one
        c = g.representative_point()
    return c.x, c.y


def close_up(reader, shape, cross, look):
    """(h x w x 3, affine as in Picture): a crown from close by, a yellow cross on it."""
    W, H = raster_size(reader)
    x0, y0, x1, y1 = shape.bounds
    side = min(max(CLOSE_ROOM * max(x1 - x0, y1 - y0), CLOSE_PX / 8.0), W, H)
    a, b = (min(max((lo + hi) / 2.0 - side / 2.0, 0.0), full - side) for lo, hi, full in ((x0, x1, W), (y0, y1, H)))
    rgb, aff = read_rgb(reader, (a, b, a + side, b + side), (CLOSE_PX, CLOSE_PX))
    im = make_photo(rgb, look)
    x, y = (int(round(v)) for v in (np.array(cross) - aff[:2]) / aff[2:])
    for colour, width in ((BLACK, 6), (YELLOW, 2)):
        cv2.line(im, (x - 14, y), (x + 14, y), colour, width, cv2.LINE_AA)
        cv2.line(im, (x, y - 14), (x, y + 14), colour, width, cv2.LINE_AA)
    return _label_edges(im), aff


def search_image(reader, pic, look, shapes):
    """``pic`` with the crowns outlined so far in cyan."""
    im = picture_image(reader, pic, look)
    x0, y0, sx, sy = pic.affine
    for colour, width in ((BLACK, 3), (CYAN, 1)):
        for g in shapes:
            _ring(im, (np.array(g.exterior.coords) - (x0, y0)) / (sx, sy), colour, width)
    return im


def snap_to_edge(reader, g, look):
    """An outline drawn by Claude (raw px) with its edge laid on the leaves by Smart Canopy: clicks on a ring inside
    it and eraser clicks on a ring outside it leave a band of 15 % of its radius on either side to look in."""
    W, H = raster_size(reader)
    w = width_of(g)
    F = max(1.0, w / 260.0)                           # raw px per px Smart Canopy sees

    def ring(h, n):
        return [h.exterior.interpolate(t / n, normalized=True).coords[0] for t in range(n)] \
            if h.geom_type == "Polygon" and not h.is_empty else []
    inner = ring(_largest(g.buffer(-0.08 * w)), 26)
    if not inner:
        return g
    keep = np.array(inner + ring(_largest(g.buffer(-0.25 * w)), 10) + [g.representative_point().coords[0]])
    drop = np.array(ring(_largest(g.buffer(0.07 * w)), 34))
    r, pad = float(np.clip(w / 2.0 / F / 4.5 * BRUSH, 3, 30)), 0.35 * w + 10
    x0, y0, x1, y1 = g.bounds
    lo, hi = np.maximum((x0 - pad, y0 - pad), 0), np.minimum((x1 + pad, y1 + pad), (W, H))
    size = tuple(int(round(v)) for v in (hi - lo) / F)
    if min(size) < 10:
        return g
    a, (ox, oy, sx, sy) = read_rgb(reader, (*lo, *hi), size)

    def px(q):
        return (q - (ox, oy)) / (sx, sy) - 0.5
    cv2.setRNGSeed(1)
    res = select_canopy(_u8(a, look), [(q[None], r, False) for q in px(keep)] + [(q[None], 0.8 * r, True) for q in px(drop)],
                        CanopyParams(grow=GROW, work_px=WORK_PX, contour_sigma=CONTOUR_SIGMA), None)
    h = polygon((res.polygon + 0.5) * (sx, sy) + (ox, oy)) if len(res.polygon) >= 4 else None
    return h if h is not None and _iou(g, h) >= 0.7 else g


def _iou(a, b):
    both = a.intersection(b).area
    return both / max(a.area + b.area - both, 1e-9)


def one_each(shapes):
    """The indices that stay when two outlines of the same tree (IoU of 0.5 or more) become one, the bigger."""
    index, stay = shapely.STRtree(shapes) if shapes else None, set()
    for i in sorted(range(len(shapes)), key=lambda i: -shapes[i].area):
        if not any(int(j) in stay and _iou(shapes[i], shapes[int(j)]) >= 0.5
                   for j in index.query(shapes[i], predicate="intersects")):
            stay.add(i)
    return sorted(stay)


def _look_closer(reader, shapes, look, opt, asker):
    """``shapes`` (crowns, raw px) as Claude draws them from close by. One that it gives no answer for, draws
    somewhere else than at its cross, or wider than a crown can be, stays as it was. One that reaches the edge of
    its picture is asked for once more, from further away."""
    W, H = raster_size(reader)
    out, cross = list(shapes), [middle_of(g) for g in shapes]

    def ask(ids, name):
        """Asks for the crowns ``ids``; returns those that reach the edge of their picture."""
        where, cut = {}, []

        def question(n):
            mine = ids[n:n + CLOSE_GROUP]

            def make():
                images = []
                for k, i in enumerate(mine):
                    im, where[i] = close_up(reader, out[i], cross[i], look)
                    images.append(("crown_%d.jpg" % (k + 1), picture_jpeg(im)))
                return close_up_text(opt), images

            def take(answer):
                drawn, new = parse_keyed(answer.text), 0
                for k, i in enumerate(mine):
                    p = np.clip(drawn.get(k + 1, np.zeros((0, 2))), 0, CLOSE_PX)
                    x0, y0, sx, sy = where[i]
                    g = polygon(p * (sx, sy) + (x0, y0))
                    if g is None or not 0.05 * CLOSE_PX * sx <= width_of(g) <= opt.widest \
                            or g.distance(Point(cross[i])) > 0.1 * width_of(g):
                        continue
                    out[i], new = g, new + 1
                    more = x0 > 1, y0 > 1, x0 + CLOSE_PX * sx < W - 1, y0 + CLOSE_PX * sy < H - 1    # image beyond it
                    if any(m and at for m, at in zip(more, (*(p.min(0) <= 4), *(p.max(0) >= CLOSE_PX - 4)))):
                        cut.append(i)
                return "%d crown%s drawn" % (new, "s" * (new != 1))
            title = "%s %d-%d of %d" % (name, n + 1, n + len(mine), len(ids)) if len(mine) > 1 else \
                "%s %d of %d" % (name[:-1], n + 1, len(ids))
            return Question(title, KIND_CLOSE, len(mine), make, take, len(mine))
        asker.ask("close", [question(n) for n in range(0, len(ids), CLOSE_GROUP)])
        return sorted(cut)

    cut = ask(list(range(len(shapes))), "Close-ups")
    if cut and not asker.over():
        ask(cut, "Wider close-ups")

    def snap(i):
        if asker.stopper.now:
            raise Stopped()
        return snap_to_edge(reader, out[i], look)
    if opt.mode == MODE_CLICKS:
        todo = [i for i in range(len(out)) if out[i] is not shapes[i]]
        with ThreadPoolExecutor(max(1, min(4, (os.cpu_count() or 2) // 2))) as pool:
            for n, (i, g) in enumerate(zip(todo, list(pool.map(snap, todo)))):
                out[i] = g
                asker.progress("draw", n + 1, len(todo))
    return out


def _search(reader, area, there, look, opt, asker):
    """Outlines of the trees between the outlines ``there`` (all raw px): Claude draws what has none yet."""
    fine = _fine(opt)
    index, found = shapely.STRtree(there) if there else None, {}
    questions = []
    pictures = _drop_empty(reader, area, plan_pictures(area, fine, raster_size(reader), SEARCH_MARGIN, SEARCH_PX))
    for pic in pictures:
        near = [there[int(j)] for j in index.query(_box(*pic.box), predicate="intersects")] if there else []
        if near and pic.core.difference(unary_union(near)).area < (60 * fine) ** 2:
            continue                                  # no room for a tree between them

        def make(pic=pic, near=near):
            jpg = picture_jpeg(search_image(reader, pic, look, near))
            return search_text(pic, opt), [("photo.jpg", jpg)]

        def take(answer, pic=pic):
            x0, y0, sx, sy = pic.affine
            new = [polygon(p * (sx, sy) + (x0, y0)) for p in parse_answer(answer.text) or []]
            found[pic.index] = [g for g in new if g is not None and width_of(g) >= 20 * fine
                                and pic.core.buffer(5 * fine).contains(g.centroid)]
            return "%d missed tree%s" % (len(found[pic.index]), "s" * (len(found[pic.index]) != 1))
        questions.append(Question("Search %d of %d" % (pic.index + 1, len(pictures)), KIND_SEARCH, _mpx(pic.core, fine),
                                  make, take))
    if questions:
        asker.ask("search", questions)
    trees = [Tree(None, 0, g) for i in sorted(found) for g in found[i]]
    trees, _ = leave_out(trees, [Known(g) for g in there])
    fresh = [t.shape for t in trees]
    return [fresh[i] for i in one_each(fresh)]


def refine(reader, area, crowns, others, look, opt, asker):
    """[(outline, index of the crown it is a new outline of, or None)]: every one of ``crowns`` (raw px) drawn again
    from close by, and the trees that were missed between them. ``others`` (Known) stay as they are."""
    log = asker.log
    if crowns:
        log("Refine pass: Claude looks at %d crown%s again, each from close by." % (len(crowns), "s" * (len(crowns) != 1)))
    done, fresh = _look_closer(reader, crowns, look, opt, asker), []
    asker.res.redrawn = sum(g is not old for g, old in zip(done, crowns))
    if not asker.over():
        around = area.buffer(1.5 * SEARCH_MARGIN * _fine(opt))
        there = done + [k.load().shape for k in others if k.shape.intersects(around)]
        fresh = _search(reader, area, there, look, opt, asker)
    if fresh and not asker.over():
        log("%d tree%s missed the first time: now from close by." % (len(fresh), " was" if len(fresh) == 1 else "s were"))
        fresh = _look_closer(reader, fresh, look, opt, asker)
    shapes, origin = done + fresh, list(range(len(done))) + [None] * len(fresh)
    stay = one_each(shapes)
    trees = [Tree(None, 0, shapes[i]) for i in stay]
    near = _neighbours(trees, others)
    taken = shapely.STRtree(near) if near else None
    if taken is not None:                             # drawn anew, it is a tree that had its outline before
        same = [any(_iou(t.shape, near[int(j)]) >= 0.5 for j in taken.query(t.shape, predicate="intersects")) for t in trees]
        stay, trees = ([v for v, gone in zip(vs, same) if not gone] for vs in (stay, trees))
    rings, out = tidy_outlines(trees, near), []
    for n in sorted(rings):
        g = polygon(rings[n])
        g = _largest(g.simplify(min(0.9 * opt.scale, 0.004 * width_of(g)))) if g is not None else None
        if g is not None and g.area > 0:
            out.append((g, origin[stay[n]]))
    asker.res.missed = sum(i is None for _, i in out)
    return out


# --------------------------------------------------------------------------------
# A run
# --------------------------------------------------------------------------------
@dataclass
class Question:
    name: str                            # for the log
    kind: str                            # see TOKENS
    size: float
    make: object                         # () -> (text, images), called on a worker thread
    take: object                         # (answer) -> what the log says of it
    weight: int = 1                      # of the progress bar


class _Asker:
    """Asks the questions of a run, ``opt.parallel`` at a time, and keeps its ``res`` up to date."""

    def __init__(self, client, opt, stopper, log, progress, res):
        self.client, self.opt, self.stopper, self.log, self.progress, self.res = client, opt, stopper, log, progress, res
        self.ended = False               # the refine pass cannot go on

    def over(self):
        return self.ended or self.stopper()

    def ask(self, stage, questions, first=False):
        """``first``: the first pass, without which there is nothing: what the user has to put right is raised, and so
        is the third failure in a row. In the refine pass both end the pass, and the crowns keep the outlines they have."""
        opt, res, total = self.opt, self.res, sum(q.weight for q in questions)
        state = {"done": 0, "good": 0, "bad": 0}
        self.progress(stage, 0, total)

        def end(why):
            if first:
                self.stopper.stop()
            elif not self.ended:
                self.ended, res.problem = True, why
                self.log("The refine pass ends here (%s). Crowns it had not drawn yet keep their outlines." % why)

        def done(q, answer, error):
            if isinstance(error, SystemExit):
                end(str(error))
                if first:
                    raise error
                return
            if isinstance(error, Stopped):
                return
            if error is not None:
                logging.warning("[crown outliner] %s: %s", q.name, error)
                state["bad"] += 1
                res.failed.append((q.name, str(error)))
                self.log("%s: no answer (%s)." % (q.name, error))
                if state["bad"] >= 3 and not state["good"]:
                    end(str(error))
                    if first:
                        raise RuntimeError("Three pictures got no answer, the last one because: %s" % error)
            else:
                state["good"] += 1
                res.cost += 0.0 if answer.cached else answer.cost
                self.log("%s: %s (%s)%s%s." % (
                    q.name, q.take(answer), "answer kept from an earlier run" if answer.cached else "%d min %02d s%s" % (
                        *divmod(int(round(answer.seconds)), 60), ", $%.2f" % answer.cost if answer.cost else ""),
                    ", answered by %s" % answer.model if answer.model and answer.model != opt.model else "",
                    "; the answer was cut off, the last trees are missing" if answer.stop_reason == "max_tokens" else ""))
            state["done"] += q.weight
            self.progress(stage, state["done"], total)

        def ask(q):
            text, images = q.make()
            return ask_claude(self.client, text, images, opt, self.stopper, q.kind, q.size)
        _ask_all(questions, ask, opt.parallel, self.over, done)


def _ask_all(pictures, ask, parallel, stopper, done):
    """``ask(picture)`` for all of them, ``parallel`` at a time; ``done(picture, answer, error)`` in
    this thread as they come in. After a stop, calls under way end by themselves on their own
    threads: nobody waits for them."""
    todo, back = queue.SimpleQueue(), queue.SimpleQueue()
    for p in pictures:
        todo.put(p)

    def work():
        while not stopper():
            try:
                p = todo.get_nowait()
            except queue.Empty:
                return
            try:
                back.put((p, ask(p), None))
            except BaseException as exc:              # SystemExit too: it is for the caller's thread
                back.put((p, None, exc))

    for _ in range(max(1, min(int(parallel), len(pictures)))):
        threading.Thread(target=work, daemon=True, name="crown-outliner").start()
    left = len(pictures)
    while left and not stopper():
        try:
            item = back.get(timeout=0.2)
        except queue.Empty:
            continue
        left -= 1
        done(*item)


def _first_pass(reader, area, plan, known, opt, asker):
    """(the crowns Claude finds in the pictures of ``plan``, those of ``known`` that were outlined before)."""
    res, log, stopper = asker.res, asker.log, asker.stopper
    n, trees = len(plan.pictures), []
    log("%d picture%s%s%s." % (
        n, "s" * (n != 1), " of %.1f cm per pixel" % (opt.scale * opt.ground * 100) if opt.ground else "",
        ", with an example picture of %d of your crowns" % len(plan.example_crowns) if plan.example else
        ", without an example picture (it needs %d hand-drawn crowns close together)" % MIN_FOR_EXAMPLE
        if opt.example else ""))

    def question(pic):
        def make():
            jpg = picture_jpeg(picture_image(reader, pic, plan.look))
            return instructions(pic, plan, opt), \
                ([("example.jpg", plan.example)] if plan.example else []) + [("photo.jpg", jpg)]

        def take(answer):
            new = to_trees(answer, pic, opt)
            trees.extend(new)
            res.answered += 1
            return "%d trees" % len(new)
        return Question("Picture %d of %d" % (pic.index + 1, n), opt.mode, _mpx(pic.core, opt.scale), make, take)

    asker.ask("ask", [question(p) for p in plan.pictures], first=True)
    res.marked = len(trees)
    trees, twice = merge_seams(trees, plan.pictures)
    if twice:
        log("%d trees were marked in two pictures: each is kept once." % twice)
    crowns_there, blocked = [known[i] for i in crowns_among(known, [t.shape for t in trees], opt.widest)], []
    if opt.skip_existing:
        trees, there = leave_out(trees, crowns_there)
        blocked = _neighbours(trees, crowns_there)
        if there:
            log("%d trees are outlined already: left out." % there)
    if opt.mode == MODE_OUTLINE:
        rings = tidy_outlines(trees, blocked)
    else:
        rings = trace_clicks(reader, trees, plan.look, opt, blocked, stopper, lambda i, m: asker.progress("draw", i, m))
    crowns = []
    for i in sorted(rings):
        g = polygon(rings[i])
        g = _largest(g.simplify(0.9 * opt.scale)) if g is not None else None
        if g is not None and g.area > 0 and area.contains(g.centroid):
            crowns.append(g)
    return crowns, crowns_there


def _reading_order(crowns, scale):
    """Indices, numbered like text: rows of ~13 m, left to right."""
    row = 240 * scale
    return sorted(range(len(crowns)), key=lambda i: (round(crowns[i].centroid.y / row), crowns[i].centroid.x))


def run(reader, area, opt, client, known=(), plan=None, log=print, progress=None, stopper=None):
    """Outline the crowns whose centre is inside ``area`` (shapely polygon, raw px). ``known``: the
    crowns on the image already (Known). ``progress(stage, done, total)``: stage "ask" or "draw", and in the
    refine pass "close" or "search". Returns a Result; raises SystemExit for what the user has to put right
    (key, credits, login)."""
    t0, stopper, res = time.perf_counter(), stopper or Stopper(), Result()
    asker = _Asker(client, opt, stopper, log, progress or (lambda *a: None), res)
    plan = plan or prepare(reader, area, opt, known)
    if opt.only_refine:
        mine = [k.load() for k in known if not k.by_hand and area.contains(k.shape.centroid)]
        mine = [k for k in mine if not k.by_hand]
        if not mine:
            raise ValueError("There are no crowns made here in this area.")
        crowns, names = [k.shape for k in mine], [k.name for k in mine]
        ids, rest = {id(k) for k in mine}, [known[i] for i in crowns_among(known, crowns, opt.widest)]
        there = others = [k for k in rest if id(k) not in ids]
    else:
        res.pictures = len(plan.pictures)
        crowns, there = _first_pass(reader, area, plan, known, opt, asker)
        names, others = [""] * len(crowns), there if opt.skip_existing else []
    if (opt.refine or opt.only_refine) and not stopper():
        order = _reading_order(crowns, opt.scale)
        crowns, names = [crowns[i] for i in order], [names[i] for i in order]
        new = refine(reader, area, crowns, others, plan.look, opt, asker)
        kept = {i for _, i in new}
        res.same = [name for i, name in enumerate(names) if name and i not in kept]
        if opt.only_refine:                                      # what stayed as it was needs no new polygon
            new = [(g, i) for g, i in new if i is None or _iou(g, crowns[i]) < 0.99]
        crowns, names = [g for g, _ in new], [names[i] if i is not None else "" for _, i in new]
    order = _reading_order(crowns, opt.scale)
    res.crowns, res.names = [np.array(crowns[i].exterior.coords[:-1]) for i in order], [names[i] for i in order]
    if not opt.skip_existing and not opt.only_refine:
        shown = {id(known[i]) for i in plan.example_crowns}      # Claude has seen these
        own = [k.load() for k in there
               if k.by_hand and id(k) not in shown and area.contains(k.shape.centroid)]
        res.score = compare(crowns, [k.shape for k in own if not (k.palm and opt.skip_palms)])
    res.stopped, res.seconds = stopper(), time.perf_counter() - t0
    return res
