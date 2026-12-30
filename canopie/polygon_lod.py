"""
Polygon pyramids -- the COG overview idea applied to vector geometry.

WHY THIS EXISTS
---------------
Measured on a real project (2333 tree crowns traced at full raster
resolution):

    1,010,806 vertices   mean 433/polygon, max 2312
    90.9 MB of polygon JSON
    ~5 s just to parse it at project open

Almost none of that detail is visible. At an overview zoom a 433-vertex crown
covers a handful of screen pixels, so the painter is handed roughly 400
vertices it cannot draw distinguishably. A COG solves the identical problem for
rasters by storing decimated overviews alongside the full-resolution data and
reading only the level that matches the current zoom. This module does that for
polygons.

Measured pyramid on that same project:

    level  tol(px)      vertices   % of full   size    parse
        3        8       241,642      23.9%   5.25 MB  0.100 s
        4       16       137,565      13.6%   2.99 MB  0.057 s
        5       32        74,429       7.4%   1.62 MB  0.026 s

So a single overview file holding a coarse level for EVERY polygon parses in
57 ms instead of ~5 s -- and that is enough to draw the whole-mosaic view.

THE INVARIANT
-------------
Levels are DISPLAY-ONLY. Statistics, CSV export, ML extraction, shapefile
export and hit-testing must always use the full coordinates. `LazyPolygonRecord`
enforces this by construction: it holds only the coarse level until something
asks for 'points', at which moment it loads the real file. Nothing that needs
exact geometry can accidentally get a decimated answer.
"""
import copy
import json
import logging
import math
import os
import pickle
import shutil
import threading
from collections import OrderedDict

import numpy as np

#: Consolidated coarse-geometry file, written next to the per-polygon files.
OVERVIEW_NAME = "_overview.json"

#: Level written into OVERVIEW_NAME. 16 px is the sweet spot from the table
#: above: 14% of the vertices, 3 MB, and still smooth at whole-mosaic zoom.
OVERVIEW_LEVEL = 4

#: Levels are tolerance = 2**level raster pixels, exactly like COG overviews
#: halve the resolution each step.
MAX_LEVEL = 8

#: Below this a polygon is already cheap; a pyramid would cost more than it saves.
MIN_POINTS_FOR_LOD = 64

#: Never decimate a ring below this -- fewer points stops being a polygon.
MIN_RING_POINTS = 4

#: A ring is never simplified on a grid coarser than its own longest side /
#: SHAPE_CELLS. A level's tolerance is in RASTER pixels, and on a coarse raster
#: a whole crown is smaller than it: on 3.4 m hyperspectral scenes (crowns
#: 3-10 px across) the 16 px overview level left 4,280 of 5,724 crowns as their
#: first four vertices -- slivers and triangles on the first view.
SHAPE_CELLS = 16

#: The same cap for the zoomed-out tiles (image_viewer.PolygonTileItem), whose
#: tolerance is already under one device pixel: a crown smaller than that
#: tolerance is a few pixels on screen, and a rough ring of its own vertices
#: (about 8) is all it needs. SHAPE_CELLS there would keep ~60 vertices per
#: crown at every zoom -- 1.9 M per frame for 30,000 crowns.
TILE_SHAPE_CELLS = 3

#: `display_level` of a ring stored whole (only rounded to COORD_DECIMALS):
#: 2**-7 px, under the rounding. The viewer never needs to read its file to
#: draw it.
FULL_LEVEL = -7

#: _overview.json format. 2: each entry may carry 'l', the level ITS ring is
#: good for (the ring-size cap above makes it finer than the file's level).
#: Version 1 files are still read; their collapsed rings are re-read from the
#: sidecars (entry_is_degenerate).
OVERVIEW_VERSION = 2

#: Coordinates are rounded to this many decimals when stored. On a 0.07 m/px
#: raster, 2 decimals is sub-millimetre -- far below anything the geometry
#: means -- while `25369.88464643981` (the current full repr) costs 3x the
#: bytes for noise.
COORD_DECIMALS = 2


def effective_tolerance(points, tol, cells=SHAPE_CELLS):
    """`tol`, capped at the ring's longest side / `cells` (see SHAPE_CELLS)."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 2:
        return float(tol)
    side = float((pts.max(axis=0) - pts.min(axis=0)).max())
    return min(float(tol), side / float(cells))


def decimate(points, tol, cells=SHAPE_CELLS):
    """Drop vertices that land within `tol` of the previous kept vertex.

    Grid-quantisation rather than Douglas-Peucker: fully vectorised, O(n), and
    visually equivalent at the scale it is used (a vertex moved by <1 device
    pixel cannot be seen). Douglas-Peucker gives slightly better shapes for the
    same vertex count but is far slower, and this runs over a million vertices.

    `tol` is capped by the ring's own size (effective_tolerance), so a ring
    smaller than the tolerance keeps its shape instead of collapsing.

    Always keeps the first and last vertex so the ring stays closed.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 8 or tol <= 0:
        return pts
    tol = effective_tolerance(pts, tol, cells)
    if tol <= 0:
        return pts
    q = np.floor(pts / float(tol))
    keep = np.empty(len(q), dtype=bool)
    keep[0] = True
    keep[1:] = (q[1:] != q[:-1]).any(axis=1)
    keep[-1] = True
    out = pts[keep]
    # (never the first MIN_RING_POINTS vertices: consecutive vertices are a
    # sliver of the outline, not a simplified ring)
    return out if len(out) >= MIN_RING_POINTS else pts


def decimate_many(rings, tol, cells=SHAPE_CELLS):
    """decimate() over many rings in ONE numpy pass: a list of (N, 2) arrays
    in, the list of their decimated arrays out (the same result ring by ring).

    For the zoomed-out tiles (image_viewer.PolygonTileItem), which simplify
    every crown of a tile the first time a zoom level is painted: one call per
    crown was ~25 us each, on the GUI thread -- 0.14 s for the 5,600 crowns of
    four viewers, at each new zoom level."""
    out = [np.asarray(r, dtype=np.float64) for r in rings]
    if not out or tol <= 0:
        return out
    lens = np.fromiter((r.shape[0] if r.ndim == 2 else 0 for r in out),
                       dtype=np.int64, count=len(out))
    idx = np.flatnonzero(lens >= 8)
    if not len(idx):
        return out
    n = lens[idx]
    cat = np.concatenate([out[i] for i in idx])
    starts = np.zeros(len(n), dtype=np.int64)
    starts[1:] = np.cumsum(n)[:-1]
    ends = starts + n - 1
    side = (np.maximum.reduceat(cat, starts, axis=0)
            - np.minimum.reduceat(cat, starts, axis=0)).max(axis=1)
    eff = np.minimum(float(tol), side / float(cells))
    flat = eff <= 0                         # a ring with no extent: kept whole
    q = np.floor(cat / np.repeat(np.where(flat, 1.0, eff), n)[:, None])
    keep = np.empty(len(cat), dtype=bool)
    keep[0] = True
    keep[1:] = (q[1:] != q[:-1]).any(axis=1)
    keep[starts] = True
    keep[ends] = True
    kept = np.add.reduceat(keep.astype(np.int64), starts)
    whole = flat | (kept < MIN_RING_POINTS)
    if whole.any():
        keep |= np.repeat(whole, n)
        kept = np.where(whole, n, kept)
    parts = np.split(cat[keep], np.cumsum(kept)[:-1])
    for i, part in zip(idx, parts):
        out[i] = part
    return out


def overview_ring(points, kind="polygon", level=None):
    """(ring, level): what `_overview.json` stores and the viewers draw first,
    and the pyramid level that ring is good for (its real tolerance is at most
    2**level raster px).

    A ring under MIN_POINTS_FOR_LOD vertices, and a point, is kept whole
    (FULL_LEVEL); a larger one is decimated at `level` (OVERVIEW_LEVEL), on a
    grid no coarser than its own size allows."""
    level = OVERVIEW_LEVEL if level is None else int(level)
    if points is None or not len(points):
        return [], FULL_LEVEL
    a = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if str(kind or "polygon").lower() == "point" or len(a) < MIN_POINTS_FOR_LOD:
        return np.round(a, COORD_DECIMALS).tolist(), FULL_LEVEL
    tol = 2.0 ** level
    eff = effective_tolerance(a, tol)
    red = decimate(a, tol)
    if len(red) >= len(a):
        lvl = FULL_LEVEL
    elif 0 < eff < tol:
        # the level whose tolerance COVERS the one used (never a finer one:
        # the zoom refine reads this as the ring's worst error)
        lvl = max(FULL_LEVEL, min(level, int(math.ceil(math.log2(eff) - 1e-9))))
    else:
        lvl = level
    return np.round(red, COORD_DECIMALS).tolist(), lvl


def entry_is_degenerate(entry, version):
    """An overview entry written before the ring-size cap whose ring collapsed
    (a polygon of 8+ vertices left with fewer than 8: the triangles). Its
    sidecar is read instead."""
    if version is not None and int(version) >= 2:
        return False
    if str(entry.get('t') or 'polygon').lower() == 'point':
        return False
    try:
        return int(entry.get('np') or 0) >= 8 and 0 < len(entry.get('p') or []) < 8
    except (TypeError, ValueError):
        return False


def build_pyramid(points, max_level=MAX_LEVEL):
    """Return ``{level: [[x, y], ...]}`` for a polygon's vertex list.

    Level L uses a tolerance of ``2**L`` raster pixels. Levels are emitted only
    while they actually shrink the ring; once decimation stops helping (or the
    ring hits MIN_RING_POINTS) further levels would be identical, so they are
    dropped rather than stored redundantly.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or len(pts) < MIN_POINTS_FOR_LOD:
        return {}

    pyramid = {}
    prev_n = len(pts)
    for level in range(max_level + 1):
        red = decimate(pts, 2.0 ** level)
        n = len(red)
        if n >= prev_n:
            continue                     # this level buys nothing
        pyramid[str(level)] = np.round(red, COORD_DECIMALS).tolist()
        prev_n = n
        if n <= MIN_RING_POINTS:
            break                        # cannot get coarser
    return pyramid


def level_for_scale(scale, available_levels):
    """Pick the coarsest stored level whose tolerance is still under a device
    pixel at `scale`, or None to use the full geometry.

    `scale` is scene-units -> device-pixels. A level's tolerance of ``2**L``
    scene units spans ``2**L * scale`` device pixels; anything at or below 1 is
    invisible, so the best level is the largest L with ``2**L * scale <= 1``.
    """
    if not available_levels or scale <= 0:
        return None
    best = None
    for lv in available_levels:
        try:
            l = int(lv)
        except (TypeError, ValueError):
            continue
        if (2.0 ** l) * scale <= 1.0:
            if best is None or l > best:
                best = l
    return best


# ---------------------------------------------------------------------------
# Per-polygon sidecar files
# ---------------------------------------------------------------------------
def dump_sidecar(path, data, remember=False, if_changed=False):
    """Write one polygon sidecar (`<group>_<image>_polygons.json`).

    remember=True keeps the written text in the write-through cache (see
    _remember_text) -- for bulk writers whose files this process reads back.
    if_changed=True leaves a file that says exactly this already alone. Returns
    whether it was written.

    Every sidecar writer goes through here. They used
    ``json.dump(data, f, indent=...)``, and that combination can never use
    CPython's C encoder: ``json.dump`` streams through ``iterencode`` (the
    pure-Python encoder), and any ``indent`` disables the C one besides.
    Importing 2,801 BCI crowns (14 M coordinate floats) spent 88 of 93 GUI
    seconds in ``encoder.py``. ``json.dumps`` with compact separators takes
    the C encoder in one shot -- same JSON, read back identically by
    ``json.load`` -- at a fraction of the time and about a third of the bytes.

    A polygon without an outline never takes the place of a file: it comes from
    a record whose file could not be read (LazyPolygonRecord.unread), OSError.

    Written to a temporary file and moved over the target, so a crash or a
    full disk mid-write can no longer leave a truncated sidecar (the old
    writers opened the real file with "w" and streamed into it).
    """
    points = data.get('points')
    if (points is None or not len(points)) and os.path.exists(path):
        raise OSError("%s holds a polygon and was not replaced by one without an outline" % path)
    text = json.dumps(data, separators=(',', ':'))
    if if_changed:
        try:
            old = cached_text(path)
            if old is None:
                with open(path, encoding='utf-8') as f:
                    old = f.read()
            if old == text:
                return False
        except (OSError, ValueError):
            pass
    tmp = path + ".tmp"
    with open(tmp, 'w', encoding='utf-8') as f:
        f.write(text)
    for attempt in range(4):
        try:
            os.replace(tmp, path)
            if remember:
                _remember_text(path, text)
            return True
        except PermissionError:
            # Windows: the target is briefly held open (indexer, antivirus,
            # a reader thread). Back off a little and retry.
            if attempt == 3:
                break
            import time as _time
            _time.sleep(0.05 * (attempt + 1))
    # Last resort: write in place rather than lose the save -- after unlinking,
    # so a sidecar shared by hard link (a replicated crown) is never changed
    # under its other name.
    try:
        os.remove(path)
    except OSError:
        pass
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text)
    try:
        os.remove(tmp)
    except OSError:
        pass
    return True


def read_sidecar(path):
    """Parse one sidecar; None (logged) when unreadable. Safe off the GUI thread:
    it touches nothing but the file (and the write-through cache below)."""
    hit = _recall_written(path)
    if hit is not None:
        return hit
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        logging.error("[polygon_lod] could not load full geometry from %s: %s", path, e)
        return None


# ---------------------------------------------------------------------------
# Write-through cache of sidecars this session wrote in bulk
# ---------------------------------------------------------------------------
# Windows' real-time scanner reads every freshly written file on its first
# open: 500 just-rewritten BCI sidecars took 9.7 s to read back, 0.1 s twenty
# seconds later. After re-projecting 2,802 crowns for a new crop, the next
# Reset (its backup zip included), CSV export or zoom refine paid that again --
# 90 s for one Reset -- to read back what this process itself had just written.
# So bulk writers keep the exact text they wrote, keyed on the file's
# (mtime, size) right after the write; any other change to the file makes the
# entry miss and the file is read as usual.
_WRITTEN_BUDGET_BYTES = 256 * 1024 * 1024
_WRITTEN = OrderedDict()
_WRITTEN_LOCK = threading.Lock()
_WRITTEN_TOTAL = [0]          # bytes of text held, kept as a running sum


def _written_key(path):
    return os.path.normcase(os.path.abspath(str(path)))


def _remember_text(path, text):
    try:
        st = os.stat(path)
    except OSError:
        return
    key = _written_key(path)
    with _WRITTEN_LOCK:
        old = _WRITTEN.pop(key, None)
        if old is not None:
            _WRITTEN_TOTAL[0] -= len(old[2])
        _WRITTEN[key] = (st.st_mtime_ns, st.st_size, text)
        _WRITTEN_TOTAL[0] += len(text)
        while _WRITTEN_TOTAL[0] > _WRITTEN_BUDGET_BYTES and len(_WRITTEN) > 1:
            _, old = _WRITTEN.popitem(last=False)
            _WRITTEN_TOTAL[0] -= len(old[2])


def cached_text(path):
    """The text this process last wrote to `path` with remember=True, if the
    file is still exactly that (same mtime and size); else None."""
    key = _written_key(path)
    with _WRITTEN_LOCK:
        hit = _WRITTEN.get(key)
    if hit is None:
        return None
    mtime_ns, size, text = hit
    try:
        st = os.stat(path)
    except OSError:
        return None
    if st.st_mtime_ns != mtime_ns or st.st_size != size:
        with _WRITTEN_LOCK:
            old = _WRITTEN.pop(key, None)
            if old is not None:
                _WRITTEN_TOTAL[0] -= len(old[2])
        return None
    return text


def _recall_written(path):
    text = cached_text(path)
    if text is None:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return None


def forget_written():
    with _WRITTEN_LOCK:
        _WRITTEN.clear()
        _WRITTEN_TOTAL[0] = 0


# ---------------------------------------------------------------------------
# The consolidated overview file
# ---------------------------------------------------------------------------
_OVERVIEW_LOCK = threading.Lock()


def overview_path(polygons_dir):
    return os.path.join(polygons_dir, OVERVIEW_NAME)


def folder_time(polygons_dir):
    """The time it is for the files written here now (on a network drive: by the clock of its server)."""
    path = overview_path(polygons_dir) + ".now"
    with open(path, 'w'):
        pass
    now = os.path.getmtime(path)
    os.remove(path)
    return now


def write_overview(polygons_dir, records, level=OVERVIEW_LEVEL, taken=None):
    """Write the coarse-geometry index every project open reads.

    A sidecar newer than this file is read itself when the project is opened.
    ``taken`` (folder_time): when the records were as given here, for a thread
    that writes it a little later; it becomes the time of the file, so that a
    polygon changed meanwhile is newer.

    `records` is an iterable of ``(group, filepath, polygon_data)``. Only the
    handful of fields the VIEWER needs are stored -- never the full
    coordinates, never `properties`, which is what keeps this file ~3 MB where
    the polygon dir is 91 MB.
    """
    entries = []
    for group, filepath, data in records:
        if not isinstance(data, dict):
            continue
        pts = data.get('points')
        pts = [] if pts is None else pts
        kept = dict.get(data, '_overview')
        if kept is not None:
            # a record still lazy: its ring as it was read, with its own level
            coarse, lvl = kept
        elif len(pts) and pts[0] is not None:
            # from the exact points -- cheap, and a stored `lod` pyramid (older
            # sidecars) may predate the ring-size cap
            coarse, lvl = overview_ring(pts, data.get('type', 'polygon'), level)
        else:
            coarse, lvl = None, level
            lod = data.get('lod') or {}
            if lod:
                try:
                    best = str(level) if str(level) in lod else str(max(int(k) for k in lod))
                    coarse, lvl = lod[best], int(best)
                except ValueError:
                    coarse = None
        entry = {
            'g': group,
            'f': filepath,
            'n': data.get('name', group),
            't': data.get('type', 'polygon'),
            'r': data.get('root', ''),
            'cs': data.get('coord_space', 'image'),
            'rs': data.get('image_ref_size') or {},
            'p': coarse or [],
            'np': len(pts),
        }
        if lvl is not None and int(lvl) != int(level):
            entry['l'] = int(lvl)
        pin = dict.get(data, '_pin') or getattr(data, 'pinned', None)
        if pin:
            entry['pin'] = list(pin)
        entries.append(entry)

    tmp = overview_path(polygons_dir) + ".tmp"
    # json.dumps (C encoder), not json.dump (always pure Python) -- see dump_sidecar.
    # In slices: the C encoder holds the GIL for the whole call, and this runs
    # on a background thread after bulk copies -- one 6 MB dumps froze the
    # window for ~0.4 s. Slices of 200 entries let the GUI thread in between;
    # the text is identical.
    parts = []
    for i in range(0, len(entries), 200):
        parts.append(json.dumps(entries[i:i + 200], separators=(',', ':'))[1:-1])
    text = ('{"version":%d,"level":%d,"entries":[' % (OVERVIEW_VERSION, int(level))
            + ",".join(p for p in parts if p) + ']}')
    with _OVERVIEW_LOCK:               # (a save of the project and the background can come to it at one time)
        if taken is not None and os.path.exists(overview_path(polygons_dir)) \
                and os.path.getmtime(overview_path(polygons_dir)) > taken:
            return len(entries)        # a later one is there already
        with open(tmp, 'w', encoding='utf-8') as f:
            f.write(text)
        if taken is not None:
            os.utime(tmp, (taken, taken))
        os.replace(tmp, overview_path(polygons_dir))
    logging.info("[polygon_lod] overview: %d entries, %.2f MB, level %d",
                 len(entries),
                 os.path.getsize(overview_path(polygons_dir)) / 1e6, level)
    return len(entries)


def read_overview(polygons_dir, with_version=False):
    """Return ``(level, entries)`` or ``(None, None)`` when absent/unusable;
    with_version=True: ``(level, entries, version)``."""
    path = overview_path(polygons_dir)
    none = (None, None, None) if with_version else (None, None)
    if not os.path.exists(path):
        return none
    try:
        with open(path, 'r', encoding='utf-8') as f:
            blob = json.load(f)
        if not isinstance(blob, dict) or blob.get('version') not in (1, OVERVIEW_VERSION):
            return none
        level, entries = blob.get('level', OVERVIEW_LEVEL), blob.get('entries') or []
        return (level, entries, blob.get('version')) if with_version else (level, entries)
    except Exception as e:
        logging.warning("[polygon_lod] unreadable overview %s: %s", path, e)
        return none


# ---------------------------------------------------------------------------
# Lazy record
# ---------------------------------------------------------------------------
#: What a polygon file holds beside the outline and the properties, when the record has it: the Annotator's patches, when it
#: was last changed, and "Find canopy" for an outline the user did not draw. One list for the three writers
#: (ProjectTab.save_polygons_to_json and _sidecar_payload, polygon_bulk.sidecar_payload): a key one of them leaves out is lost.
KEPT_KEYS = ('annotator_patches', 'last_modified', 'found_by')


def kept(rec):
    """The KEPT_KEYS a record has, for its file."""
    return {k: rec[k] for k in KEPT_KEYS if rec.get(k)} if isinstance(rec, dict) else {}


class LazyPolygonRecord(dict):
    """A polygon whose FULL coordinates are read from disk on first real use.

    Behaves as an ordinary dict carrying the viewer-facing metadata plus
    `display_points` (the coarse level). The moment anything asks for a key
    that implies exact geometry -- 'points' above all -- the backing file is
    read and merged in.

    That indirection is the safety mechanism for the whole feature: statistics,
    CSV export and ML extraction all reach geometry through `['points']`, so
    they cannot be served decimated data by accident. There is no list of call
    sites to keep in sync.
    """

    #: Keys that must never be answered from the coarse overview.
    _EXACT_KEYS = frozenset({'points', 'coordinates', 'properties', 'lod', *KEPT_KEYS})
    #: About the outline on screen, which is not the file's: older versions wrote them there, for another outline maybe.
    _SCREEN_KEYS = frozenset({'display_points', 'display_level', 'full_point_count'})
    _unread = False
    _points_read = None
    _as_read = None

    def __init__(self, meta, source_path, pinned=()):
        super().__init__(meta)
        self._source_path = source_path
        self._materialised = False
        # Meta keys the file must not override when it is read: a crown
        # replicated by HARD LINK (polygon_bulk) shares its source's file, whose
        # 'root' is the source image's root.
        self._pinned = tuple(pinned or ())

    @property
    def pinned(self):
        return self._pinned

    def pin(self, key):
        """The file must not override `key` when it is read."""
        if key not in self._pinned:
            self._pinned += (key,)

    @property
    def is_materialised(self):
        return self._materialised

    @property
    def unread(self):
        """Its file could not be read: it holds the coarse outline only, and must not be saved (need_outline)."""
        return self._unread

    @property
    def source_path(self):
        return self._source_path

    @property
    def unchanged(self):
        """Its file says what it says: it was never read, or neither of the two was changed since."""
        return not self._materialised or self._as_read == self._says()

    def _says(self):
        """What it says and which file that is from, in short. (Without its root's number, which no file is trusted for.)"""
        try:
            st = os.stat(self._source_path)
            what = [(k, v) for k, v in dict.items(self) if k != 'root' and not k.startswith('display_')]
            return st.st_mtime_ns, st.st_size, hash(pickle.dumps(what, -1))
        except Exception:
            return object()                # (its file is gone, for example: like nothing else)

    def is_from(self, path):
        """Is this its file?"""
        return self._source_path == path or _written_key(self._source_path) == _written_key(path)

    def copy_to(self, path):
        """A copy of its file, in another folder (a project saved under another name): that is its file then."""
        from PyQt5.QtCore import QFile
        if not QFile.copy(self._source_path, path):      # (Windows' own copy, a third of the time; never over a file)
            shutil.copyfile(self._source_path, path + ".tmp")
            os.replace(path + ".tmp", path)
        self._source_path = path

    @property
    def display_holds(self):
        """True while `display_points` is the coarse level of its outline: until its points are others than its file's."""
        return not self._materialised or dict.get(self, 'points') is self._points_read

    def _materialise(self):
        if self._materialised:
            return
        self._materialised = True          # set first: a failed read must not loop
        self._merge_full(read_sidecar(self._source_path))

    def materialise_from(self, full):
        """Materialise from an already-parsed sidecar (read off the GUI thread
        by the LOD refiner) -- no IO here. A no-op if anything materialised the
        record in the meantime: the first full read wins, and the record may
        have been edited since."""
        if self._materialised and not self._unread:
            return
        self._materialised = True
        self._merge_full(full)

    def _merge_full(self, full):
        if not isinstance(full, dict):
            self._unread = True
            return
        late = self._unread
        keep = {k: dict.get(self, k) for k in self._pinned if dict.get(self, k) is not None}
        if late:                           # read at last: what was changed in the meantime stays
            self._unread = False
            since = {k: dict.get(self, k) for k in self._EXACT_KEYS}
            keep.update({k: v for k, v in since.items() if v is not None and len(v)})
            if 'properties' in keep:
                keep['properties'] = {**(full.get('properties') or {}), **keep['properties']}
        dict.update(self, {k: v for k, v in full.items() if k not in self._SCREEN_KEYS})
        self._points_read = full.get('points')
        for k, v in keep.items():
            dict.__setitem__(self, k, v)
        self._as_read = None if late else self._says()

    def __getitem__(self, key):
        if key in self._EXACT_KEYS and not self._materialised:
            self._materialise()
        return dict.__getitem__(self, key)

    def get(self, key, default=None):
        if key in self._EXACT_KEYS and not self._materialised:
            self._materialise()
        return dict.get(self, key, default)

    def __contains__(self, key):
        if key in self._EXACT_KEYS and not self._materialised:
            self._materialise()
        return dict.__contains__(self, key)

    # Any wholesale read of the record (iteration, json.dump, copy, **kwargs)
    # must see the real thing, or a save would persist the coarse geometry
    # over the full one.
    def _full(self):
        self._materialise()
        return self

    def keys(self):
        return dict.keys(self._full())

    def values(self):
        return dict.values(self._full())

    def items(self):
        return dict.items(self._full())

    def __iter__(self):
        return dict.__iter__(self._full())

    def copy(self):
        return dict(self._full())


def materialise_many(records, threads=8):
    """Read the files of the lazy ones of these records, several at a time: one after the other 2,802 of them took 55 s.
    Those that could not be read before are tried again."""
    from concurrent.futures import ThreadPoolExecutor
    todo = [r for r in records if isinstance(r, LazyPolygonRecord) and (r.unread or not r.is_materialised)]
    if todo:
        with ThreadPoolExecutor(threads) as pool:
            for rec, full in zip(todo, pool.map(read_sidecar, [r.source_path for r in todo])):
                rec.materialise_from(full)


def need_outline(rec):
    """For who saves a polygon: OSError when its file could not be read and cannot be now. Saved, the record would replace
    it by a polygon without an outline. A file held by another program can be read a moment later."""
    if getattr(rec, 'unread', False):
        rec.materialise_from(read_sidecar(rec.source_path))
        if rec.unread:
            raise OSError("%s could not be read, so its polygon was not saved" % rec.source_path)


def point_count(rec):
    """Vertex count of a polygon record WITHOUT reading a lazy record's file.

    Listing names (the editor's mask-polygon menu) used `len(rec.get('points'))`,
    which materialises every LazyPolygonRecord: 2,802 sidecar opens, 55 s of the
    60 s it took to open the image editor on the BCI project. The overview
    already stores the count ('np' -> 'full_point_count').
    """
    if isinstance(rec, LazyPolygonRecord) and not rec.is_materialised:
        n = dict.get(rec, 'full_point_count')
        if n is not None:
            try:
                return int(n)
            except (TypeError, ValueError):
                pass
    pts = rec.get('points') if isinstance(rec, dict) else None
    return len(pts) if pts else 0
