import sys
import os
import re
import json
import math
import time
import glob
import csv
import shutil
import tempfile
import subprocess
import logging
import webbrowser
import threading
import pickle
import concurrent.futures
import copy
import itertools

from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from functools import partial

import numpy as np
import cv2
import exifread
import folium
from shapely import geometry
from shapely.geometry import MultiPolygon
from geopy.distance import geodesic
from scipy.spatial import KDTree

# --- Qt (PyQt5)
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt, QSize, QObject, pyqtSignal, pyqtSlot, QSettings, QTimer
from PyQt5.QtGui import QIcon, QKeySequence
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget,
    QDialog, QFileDialog, QMessageBox,
    QToolBar, QAction, QTabWidget,
    QVBoxLayout, QHBoxLayout, QLineEdit, QSlider,
    QLabel, QPushButton, QListWidget, QInputDialog,
    QSizePolicy, QStyle, QShortcut, QAbstractSlider
)

import sip

# Prevent logging from writing to files by removing filename and file handlers
_original_basicConfig = logging.basicConfig

def _no_file_basicConfig(*args, **kwargs):
    kwargs.pop('filename', None)
    handlers = kwargs.get('handlers')
    if handlers:
        # filter out FileHandler instances
        kwargs['handlers'] = [h for h in handlers if not isinstance(h, logging.FileHandler)]
    return _original_basicConfig(*args, **kwargs)
logging.basicConfig = _no_file_basicConfig

from .utils import *
from .utils import (
    collect_polygon_property_keys, iter_polygons_by_group,
    polygon_property_column, polygon_property_values,
)
# The single canonical answer to "which array index is b1?" -- see the
# "CANONICAL BAND ORDER" block in utils.py. Imported explicitly (the star
# import above already provides them) so grep for the helper lands here too.
from .utils import (
    to_rgb_band_order as _to_rgb_band_order,
    is_bgr_channel_order as _is_bgr_channel_order,
    channel_order_attr as _chan_attr,
)
from .loaders import ImageProcessor, ImageLoaderWorker
from .image_data import ImageData
from . import ml_augmentation

#: Above this, an 8-bit whole-frame preview is refused rather than attempted.
#: The BCI COG's frame is 4.48 GiB PER BAND on a 15.7 GiB machine.
_WHOLE_FRAME_VIS_MAX_BYTES = 256 * 1024 * 1024

#: Budget for the sampled read that fixes thumbnail contrast (see
#: MachineLearningManager._lazy_bgr_scale).
_VIS_SCALE_SAMPLE_BYTES = 64 * 1024 * 1024

#: OpenCV refuses to encode images past CV_IO_MAX_IMAGE_PIXELS (default 2**30).
#: The BCI COG's mask is 2.41 Gpx -- 2.24x over -- so cv2.imwrite CANNOT write
#: it as PNG at any memory budget. Masks past this are written as tiled,
#: Deflate-compressed BigTIFF instead, built one strip at a time.
try:
    _MASK_PNG_MAX_PIXELS = int(os.environ.get("CV_IO_MAX_IMAGE_PIXELS", 1 << 30))
except Exception:
    _MASK_PNG_MAX_PIXELS = 1 << 30

#: Row height of the strip a large mask is rasterised through, and the tile
#: size it is stored with. 512 rows x 48031 px x uint16 = 49 MB resident.
_MASK_TILE = 512

#: The values generate_thumbnails hardcoded before ThumbnailOptionsDialog
#: existed. Defined there (next to the spin boxes that default to them) and
#: re-exported here so the render path and the dialog cannot drift apart.
from .thumbnail_options_dialog import (LEGACY_THUMBNAIL_SIZE,
                                       LEGACY_ZOOM_FACTOR,
                                       LEGACY_OUTLINE_THICKNESS)



# ---------------------------------------------------------------------------
# Vectorized pixel-gather helpers for export_csv_data / _CsvExportWorker
# ---------------------------------------------------------------------------
# These replace a per-pixel Python loop over paired (row, col) coordinate
# arrays that called a bounds-checking function once PER PIXEL PER CHANNEL
# and allocated one dict per pixel. On a large polygon/export that is tens of
# millions of Python-level calls; on this machine, 2M pixels x 4 bands
# measured ~14 s that way versus ~0.3 s through the helpers below (see
# test_ml_manager_csv_export_perf.py).
#
# The loop count these helpers pay for is O(channels) or O(channels x k^2)
# for a window -- independent of pixel count -- not O(pixels). What remains
# per-pixel is the unavoidable "hand a precomputed row to csv.writer" step in
# _CsvExportWorker itself, exactly as project_tab.py's own ExportWorker does
# one `writer.writerow()` per output row; the expensive per-pixel work (dict
# allocation, bounds-checked scalar extraction, whole-row hashing) is what
# moved out of any per-pixel loop, not the act of writing a CSV row.
#
# Must work for TWO band representations, both real in this codebase:
#   * a plain dense 2D ndarray (small/eager files), and
#   * a raster_reader.OffsetBand (large files routed through the lazy/
#     windowed read path -- see LazyChannels.read_window_offset). An
#     OffsetBand reports the FULL image .shape but only holds a small
#     windowed sub-array; it supports [y, x] tuple/scalar indexing but NOT a
#     single boolean-array key (`ch[mask]` raises TypeError). The PRE-existing
#     "Average Pixel Value" mode's `chans[i][valid_mask]` already hit this on
#     a lazily-read file with a multi-point polygon -- the helpers below fix
#     that too, since they replace that call site as well.

def _csvexp_is_offset_band(ch):
    """Duck-typed OffsetBand check -- avoids importing raster_reader just for
    isinstance, matching this module's existing hasattr-based lazy-channel
    detection (see export_csv_data's read_window_offset guard)."""
    return hasattr(ch, "origin") and hasattr(ch, "local")


def _csvexp_gather_paired(ch, ys, xs):
    """Vectorized ch[ys[i], xs[i]] for every i, for ONE channel.

    ys/xs are FULL-IMAGE-frame integer coordinate arrays (same length,
    paired -- NOT an outer product). Returns float32, NaN nowhere (callers
    are expected to have already bounds-checked/masked; OffsetBand indices
    are defensively clipped into its local window rather than raising, to be
    at least as safe as the scalar `ch[yi, xi]` path it replaces).
    """
    ys = np.asarray(ys)
    xs = np.asarray(xs)
    if _csvexp_is_offset_band(ch):
        ox, oy = ch.origin
        local = ch.local
        ly = np.clip(ys - oy, 0, local.shape[0] - 1)
        lx = np.clip(xs - ox, 0, local.shape[1] - 1)
        return np.asarray(local)[ly, lx].astype(np.float32, copy=False)
    if hasattr(ch, "pixels"):                                # (raster_reader.PixelBand)
        return ch.pixels(ys, xs).astype(np.float32, copy=False)
    return np.asarray(ch)[ys, xs].astype(np.float32, copy=False)


def _csvexp_gather_all_channels(any_rgb, max_extras, max_small, chans, ys, xs):
    """Vectorized replacement for repeated `_align_point_values` calls.

    Returns a list of 1D float32 arrays, one per output column, each of
    length len(ys) == len(xs) -- same column order _align_point_values used
    to produce (RGB first when any_rgb, then extras/small channels,
    NaN-padded out to max_extras/max_small for files with fewer bands than
    the widest selected file).
    """
    n = len(ys)

    def _col(ch):
        return (_csvexp_gather_paired(ch, ys, xs) if ch is not None
                else np.full(n, np.nan, dtype=np.float32))

    cols = []
    if any_rgb:
        for i in range(3):
            cols.append(_col(chans[i] if i < len(chans) else None))
        actual_extras = max(0, len(chans) - 3)
        for i in range(max_extras):
            cols.append(_col(chans[3 + i] if i < actual_extras else None))
    else:
        for i in range(max_small):
            cols.append(_col(chans[i] if i < len(chans) else None))
    return cols


def _csvexp_reflect_index_vec(i, n):
    """Vectorized OpenCV BORDER_REFLECT: fedcba|abcdefgh|hgfedcb (index -1 -> 0)."""
    i = np.asarray(i)
    if n <= 1:
        return np.zeros_like(i)
    period = 2 * n
    m = np.mod(i, period)
    return np.where(m < n, m, period - 1 - m)


def _csvexp_gather_window_all_channels(any_rgb, max_extras, max_small, chans, ys, xs, k, H, W):
    """Vectorized replacement for repeated `_align_window_values` calls.

    For each of the k*k window cells, computes ONE reflected row/col index
    array covering every requested point at once, then gathers per channel --
    O(channels * k^2) numpy calls total, independent of len(ys). Column order
    matches `_align_window_values`: channel-major, row-major within each
    channel's k x k window.
    """
    n = len(ys)
    ys = np.asarray(ys)
    xs = np.asarray(xs)
    pad = k // 2
    offsets = [(dy, dx) for dy in range(-pad, pad + 1) for dx in range(-pad, pad + 1)]
    row_idx = [_csvexp_reflect_index_vec(ys + dy, H) for dy, _dx in offsets]
    col_idx = [_csvexp_reflect_index_vec(xs + dx, W) for _dy, dx in offsets]

    def _channel_windows(ch):
        if ch is None:
            return [np.full(n, np.nan, dtype=np.float32) for _ in offsets]
        return [_csvexp_gather_paired(ch, row_idx[i], col_idx[i]) for i in range(len(offsets))]

    cols = []
    if any_rgb:
        for i in range(3):
            cols.extend(_channel_windows(chans[i] if i < len(chans) else None))
        actual_extras = max(0, len(chans) - 3)
        for i in range(max_extras):
            cols.extend(_channel_windows(chans[3 + i] if i < actual_extras else None))
    else:
        for i in range(max_small):
            cols.extend(_channel_windows(chans[i] if i < len(chans) else None))
    return cols


def _csvexp_dedupe_points_locally(yi_arr, xi_arr, W):
    """Indices (into the ORIGINAL arrays, in original-order) that survive a
    first-occurrence dedup on (yi, xi) pairs.

    Vectorized equivalent of "iterate in order, keep a pixel's row only the
    first time (group, filepath, x, y) is seen" -- restricted to (x, y),
    since within one (group, filepath) processing pass the group/filepath
    are constant, so they add nothing to the key (see the dedup design note
    in _CsvExportWorker). Encodes each (yi, xi) pair as one int64 so
    np.unique can find first-occurrence indices in one vectorized pass
    instead of a per-point Python loop building a set of tuples.
    """
    if len(yi_arr) == 0:
        return np.empty(0, dtype=np.int64)
    key = yi_arr.astype(np.int64) * np.int64(W) + xi_arr.astype(np.int64)
    _, first_idx = np.unique(key, return_index=True)
    return np.sort(first_idx)


def _thumbnail_sidecar_rows(prop_keys, records):
    """One row per output IMAGE FILE (not per polygon) -- tiling can turn one
    polygon into 0..N files; every file maps back to exactly one polygon, so
    that polygon's property values repeat across its tiles.

    Pure/testable on purpose: generate_thumbnails() itself is dialog-driven
    and can't be exercised headlessly, so the row-shaping logic lives here,
    separate from the QDialog-heavy method that calls it.
    """
    header = ['thumbnail_file', 'group_name', 'image_file', 'polygon_index'] \
        + [polygon_property_column(k) for k in prop_keys]
    rows = [[fname, group, fp, idx] + list(vals)
            for (fname, group, fp, idx, vals) in records]
    return header, rows


def _write_thumbnail_sidecar_csv(path, prop_keys, records):
    """Write the thumbnail properties sidecar. Always called unconditionally
    from generate_thumbnails (matching segmentation's existing unconditional
    sidecar), wrapped in try/except by the caller so a failed sidecar write
    never makes an otherwise-successful thumbnail run look failed."""
    import csv
    header, rows = _thumbnail_sidecar_rows(prop_keys, records)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


class _ThumbSource:
    """Per-polygon 8-bit BGR crops, without ever holding the whole frame.

    generate_thumbnails used to build one whole-image 8-bit BGR preview
    (`_as_8bit_bgr`) and slice small crops out of it. For an ordinary image
    that is cheap. For a lazily-read COG it materialises the entire raster --
    the reported crash, `Unable to allocate 4.48 GiB for an array with shape
    (1, 50101, 48031)` -- purely to throw all but a few 200x200 crops away.

    Eager arrays keep the old path EXACTLY: the same _as_8bit_bgr output,
    sliced the same way, so thumbnails for every image that works today are
    unchanged byte for byte. Only a lazily-read raster takes the windowed
    path, and there the old code produced nothing at all.
    """

    def __init__(self, mlm, img):
        self._img = img
        self._vis = None
        self._scale = None
        self._lazy = hasattr(img, "read_window") and hasattr(img, "width")
        if not self._lazy:
            self._vis = mlm._as_8bit_bgr(img)
        else:
            try:
                self._scale = mlm._lazy_bgr_scale(img)
            except Exception as e:
                logging.warning("[_ThumbSource] contrast sample failed: %s", e)
                self._scale = None

    @property
    def ok(self):
        return self._vis is not None or self._lazy

    def crop(self, x0, y0, w, h):
        """8-bit BGR crop of [y0:y0+h, x0:x0+w], read on demand when lazy."""
        import numpy as np
        if not self._lazy:
            if self._vis is None:
                return None
            return self._vis[y0:y0 + h, x0:x0 + w].copy()
        chans = self._img.read_window(x0, y0, x0 + w, y0 + h)
        if not chans:
            return None
        return _bgr_from_channels([np.asarray(c) for c in chans], self._scale)


def _bgr_from_channels(chans, scale=None):
    """List of 2D bands -> 8-bit BGR image, for cv2 drawing/writing.

    Only ever called from _ThumbSource.crop, whose `chans` come from
    LazyChannels.read_window -- and a LazyChannels only ever wraps
    raster_reader's own tiled reader, never cv2 (see
    ProjectTab._try_lazy_export_channels: "this path only ever reads TIFFs
    via raster_reader's own tiled reader, never cv2, so it is never BGR").
    So `chans` here are ALWAYS in native (R,G,B,...) file order -- there is no
    provenance to branch on, unlike _as_8bit_bgr's eager callers.

    Both dtype branches therefore reverse the first three channels to BGR.
    The uint8 branch used to pass them through unreversed on the theory that
    "uint8 == already BGR" (mirroring _as_8bit_bgr's old, same-flawed
    assumption) -- but dtype says nothing about channel order, and doing that
    swapped Red and Blue for every 8-bit lazily-read (large TIFF/COG) source.

    `scale` supplies per-channel (lo, hi) so a crop is stretched against the
    whole frame instead of against itself. The arithmetic reproduces
    cv2.normalize(NORM_MINMAX) followed by astype(uint8), truncation included.
    """
    import numpy as np, cv2
    if not chans:
        return None

    # --- uint8 fast path -----------------------------------------------
    if all(getattr(c, "dtype", None) == np.uint8 for c in chans):
        if len(chans) == 1:
            return cv2.cvtColor(chans[0], cv2.COLOR_GRAY2BGR)
        if len(chans) >= 3:
            idx = [2, 1, 0] + list(range(3, len(chans)))
            return np.dstack([chans[i] for i in idx])
        return np.dstack(chans)

    out = []
    for i, ch in enumerate(chans):
        f = ch.astype(np.float32)
        if scale and i < len(scale):
            lo, hi = scale[i]
        else:
            lo, hi = float(np.nanmin(f)), float(np.nanmax(f))
        if hi > lo:
            f = (f - lo) * (255.0 / (hi - lo))
        else:
            f = np.zeros_like(f)
        out.append(np.clip(f, 0, 255).astype(np.uint8))

    if len(out) == 1:
        return cv2.cvtColor(out[0], cv2.COLOR_GRAY2BGR)
    # Export order is R,G,B,(extras) -- OpenCV draws/writes BGR.
    vis = cv2.merge([out[2], out[1], out[0]]) if len(out) >= 3 else cv2.merge(out)
    if vis.ndim == 2:
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
    elif vis.shape[2] == 1:
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
    return vis


def _grow_to_tile_grid(x0, y0, w, h, tile, W, H):
    """Expand a crop window to a whole number of `tile`-sized cells.

    Returns (x0, y0, grid_w, grid_h), re-centred on the original window and
    clamped to the image.

    WHY GROW RATHER THAN DROP THE REMAINDER. Tiles are cut from a polygon's
    zoomed bounding box, not from the whole image, and those boxes are rarely a
    multiple of the tile size. Measured over the 3504 real BCI crowns the
    zoomed bbox max-dimension is p25=324, p50=424, p75=571 px, so simply
    discarding partial tiles would write NOTHING AT ALL for 7.8% of crowns at
    tile=256 -- and for 66.9% at tile=512 -- silently. Rounding the window up
    instead means every polygon yields at least one tile, and because the extra
    pixels are read from the raster rather than invented, every tile is real
    imagery.

    Where the image itself is too small to hold a whole grid, the grid falls
    back to the largest whole-tile size that fits; only then does the caller
    have to pad, and only against the image edge.
    """
    tile = max(1, int(tile))

    def _axis(start, size, extent):
        grid = -(-max(1, int(size)) // tile) * tile          # ceil to tiles
        if grid > extent:
            grid = max(tile, (int(extent) // tile) * tile)
        centre = start + size / 2.0
        pos = int(round(centre - grid / 2.0))
        pos = max(0, min(pos, max(0, int(extent) - grid)))
        return pos, grid

    nx, gw = _axis(x0, w, W)
    ny, gh = _axis(y0, h, H)
    return nx, ny, gw, gh


def _tile_grid(crop, tile):
    """Slice an already-read crop into non-overlapping `tile`-square tiles.

    Yields (row, col, tile_array) in row-major order. A short right/bottom edge
    -- only possible when the image boundary stopped _grow_to_tile_grid from
    expanding -- is zero-padded so every emitted tile has the same shape, which
    is what a training loader expects.

    Takes an ARRAY, not a reader: the caller must have fetched the whole grown
    window with a single _ThumbSource.crop(). Slicing in memory here is what
    keeps the tiled path from re-reading the raster once per tile.
    """
    import numpy as np
    tile = max(1, int(tile))
    if crop is None or getattr(crop, "size", 0) == 0:
        return
    ch, cw = crop.shape[:2]
    for r, ty in enumerate(range(0, ch, tile)):
        for c, tx in enumerate(range(0, cw, tile)):
            sub = crop[ty:ty + tile, tx:tx + tile]
            if sub.shape[0] != tile or sub.shape[1] != tile:
                shape = (tile, tile) + crop.shape[2:]
                pad = np.zeros(shape, dtype=crop.dtype)
                pad[:sub.shape[0], :sub.shape[1]] = sub
                sub = pad
            yield r, c, sub


def _tiles_fully_inside(pts_img, gx, gy, gw, gh, tile):
    """Boolean (rows, cols) grid: is each tile square wholly inside the polygon?

    A tile counts only when EVERY pixel of it is interior -- corner tests are
    not enough for the concave, lobed outlines real tree crowns have, where a
    square can have all four corners inside and still straddle a notch.

    The polygon is rasterised once into the grid's own frame and reduced with a
    reshape, so the cost is one fill plus one pass over the crop regardless of
    how many tiles there are.
    """
    import numpy as np, cv2
    tile = max(1, int(tile))
    rows, cols = int(gh) // tile, int(gw) // tile
    if rows <= 0 or cols <= 0 or not pts_img:
        return np.zeros((max(0, rows), max(0, cols)), dtype=bool)

    mask = np.zeros((int(gh), int(gw)), dtype=np.uint8)
    ring = np.array([[[int(round(px - gx)), int(round(py - gy))]
                      for px, py in pts_img]], dtype=np.int32)
    cv2.fillPoly(mask, ring, 1)
    block = mask[:rows * tile, :cols * tile].reshape(rows, tile, cols, tile)
    return block.all(axis=(1, 3))


def _tile_na_coverage(pts_img, gx, gy, gw, gh, tile):
    """Per-tile 'any overlap' grid + the raster mask backing it (Allow NA).

    Unlike _tiles_fully_inside (every pixel must be interior), a tile is kept
    here as soon as ANY pixel of it is -- the point of Allow NA is to keep
    partially-covered tiles instead of dropping them, masking the outside
    part instead. Tiles with NO overlap at all are still dropped: an all-NA
    tile carries no training signal.

    Returns (keep, raster): `keep` is a (rows, cols) bool grid; `raster` is
    the full (gh, gw) uint8 polygon fill (0/255) that _render_thumbnail_outputs
    slices tile-by-tile into the companion mask files -- one fillPoly for the
    whole grid, not one per tile, same idiom as _tiles_fully_inside. The fill
    value is 255 so `raster` doubles as the mask pixel values directly.
    """
    import numpy as np, cv2
    tile = max(1, int(tile))
    rows, cols = int(gh) // tile, int(gw) // tile
    raster = np.zeros((int(gh), int(gw)), dtype=np.uint8)
    if pts_img and rows > 0 and cols > 0:
        ring = np.array([[[int(round(px - gx)), int(round(py - gy))]
                          for px, py in pts_img]], dtype=np.int32)
        cv2.fillPoly(raster, ring, 255)
    if rows <= 0 or cols <= 0:
        return np.zeros((max(0, rows), max(0, cols)), dtype=bool), raster
    block = (raster[:rows * tile, :cols * tile] > 0).reshape(rows, tile, cols, tile)
    return block.any(axis=(1, 3)), raster


def _polygon_tile_yield(pts_img, tile, zoom, W, H, inside_only, allow_na=False):
    """(kept, grid_total) tiles a single polygon would produce.

    Mirrors what _render_thumbnail_outputs actually does -- same bounding rect,
    same zoom, same grown grid -- so the dialog's estimate cannot promise a
    number the run does not deliver.
    """
    import numpy as np, cv2
    if not pts_img:
        return 0, 0
    pts_np = np.array(pts_img, dtype=np.int32)
    if len(pts_img) == 1:
        x, y, w, h = int(pts_np[0][0]), int(pts_np[0][1]), 1, 1
    else:
        x, y, w, h = cv2.boundingRect(pts_np)

    new_w = max(16, int(round(w * zoom)))
    new_h = max(16, int(round(h * zoom)))
    x0 = max(0, min(int(round(x + w / 2.0 - new_w / 2.0)), max(0, W - new_w)))
    y0 = max(0, min(int(round(y + h / 2.0 - new_h / 2.0)), max(0, H - new_h)))

    gx, gy, gw, gh = _grow_to_tile_grid(x0, y0, new_w, new_h, tile, W, H)
    total = (gh // max(1, int(tile))) * (gw // max(1, int(tile)))
    if inside_only:
        return int(_tiles_fully_inside(pts_img, gx, gy, gw, gh, tile).sum()), total
    if allow_na:
        keep, _ = _tile_na_coverage(pts_img, gx, gy, gw, gh, tile)
        return int(keep.sum()), total
    return total, total


def estimate_tile_yield(polys, tile, zoom, inside_only, allow_na=False, sample_cap=200):
    """Estimate the tile count for a whole run, for the dialog's live readout.

    `polys` is [(points, W, H), ...]. Only the first `sample_cap` are measured
    and the result is scaled up -- rasterising 3504 crowns on every spin-box
    tick would make the dialog unusable, and this is labelled an estimate.

    Returns {'sampled', 'total', 'tiles', 'grid', 'empty'}, where `empty`
    counts polygons that yield NO tile at all. That number is the one worth
    looking at: with "inside only" on, any polygon narrower than the tile
    produces nothing, and at tile=512 that was 66.9% of the real BCI crowns.
    """
    polys = list(polys or [])
    total = len(polys)
    if not total:
        return {'sampled': 0, 'total': 0, 'tiles': 0, 'grid': 0, 'empty': 0}

    step = max(1, total // sample_cap) if sample_cap else 1
    sample = polys[::step][:sample_cap] if sample_cap else polys

    kept = grid = empty = 0
    for pts, W, H in sample:
        k, g = _polygon_tile_yield(pts, tile, zoom,
                                   W or 10 ** 7, H or 10 ** 7, inside_only,
                                   allow_na)
        kept += k
        grid += g
        if k == 0:
            empty += 1

    n = len(sample) or 1
    scale = total / float(n)
    return {
        'sampled': n,
        'total': total,
        'tiles': int(round(kept * scale)),
        'grid': int(round(grid * scale)),
        'empty': int(round(empty * scale)),
    }


def _own_name(name, filepath, taken):
    """`name`, or, when another file of this run has it, one with the folder of its image before it: images in two folders
    can have the same name, and the picture of the second would replace that of the first."""
    folder, new, n = os.path.basename(os.path.dirname(filepath)), name, 1
    while new.lower() in taken:
        new, n = f"{folder}_{n}_{name}" if n > 1 else f"{folder}_{name}", n + 1
    taken.add(new.lower())
    return new


def _fill_mask_shape(canvas, pts_img, label, H, W):
    """Draw one labelled shape into a full-size mask canvas.

    Verbatim the original single-canvas code, including the np.int32
    truncation, so the small-image PNG path is unchanged. `_stamp_mask_shape`
    is the strip-wise equivalent and is asserted to agree with this.
    """
    import numpy as np, cv2
    if not pts_img:
        return
    if len(pts_img) == 1:
        x, y = pts_img[0]
        if 0 <= y < H and 0 <= x < W:
            canvas[int(y), int(x)] = label
    else:
        arr = np.array([pts_img], dtype=np.int32)
        cv2.fillPoly(canvas, arr, int(label))


def _stamp_mask_shape(strip, pts_img, label, ty, H, W):
    """Composite one shape into mask rows [ty, ty + strip.shape[0]).

    The polygon is rasterised into its OWN bounding box and the overlapping
    rows are copied out, rather than being handed to cv2.fillPoly with the
    strip as canvas.

    That distinction is the whole correctness of the strip path. fillPoly
    CLIPS its polygon to the canvas, and clipping against a strip edge is not
    the same as clipping against the image edge: the cut adds boundary pixels
    the full-canvas fill never produces. Measured on 120 test polygons, letting
    it clip per strip filled 4 702 872 pixels where a single-allocation build
    filled 4 699 770 -- 3102 wrong pixels, silently, in training data.

    Filling a bbox instead is an exact integer translation of the full-canvas
    result (fillPoly is translation-invariant), and the bbox is clipped to the
    IMAGE, so any genuine out-of-frame clipping still happens exactly where the
    dense build would do it. A crown's bbox is a few hundred pixels, so this is
    also cheaper than rasterising against the full width.
    """
    import numpy as np, cv2
    if not pts_img:
        return
    sh = strip.shape[0]
    if len(pts_img) == 1:
        x, y = pts_img[0]
        if 0 <= y < H and 0 <= x < W:
            yy = int(y) - ty
            if 0 <= yy < sh:
                strip[yy, int(x)] = label
        return

    arr = np.array([pts_img], dtype=np.int32)
    xs, ys = arr[0, :, 0], arr[0, :, 1]
    bx0 = max(0, int(xs.min())); bx1 = min(W, int(xs.max()) + 1)
    by0 = max(0, int(ys.min())); by1 = min(H, int(ys.max()) + 1)
    if bx1 <= bx0 or by1 <= by0:
        return

    ry0 = max(by0, ty); ry1 = min(by1, ty + sh)
    if ry1 <= ry0:
        return

    sub = np.zeros((by1 - by0, bx1 - bx0), dtype=strip.dtype)
    a = arr.copy()
    a[..., 0] -= bx0
    a[..., 1] -= by0
    cv2.fillPoly(sub, a, int(label))

    src = sub[ry0 - by0: ry1 - by0, :]
    dst = strip[ry0 - ty: ry1 - ty, bx0:bx1]
    # Later labels overwrite earlier ones only where they actually paint --
    # the same result as successive fillPoly calls on one canvas.
    np.copyto(dst, src, where=(src != 0))


def _write_mask_tiled(path, H, W, shapes, tile=_MASK_TILE):
    """Write a full-resolution uint16 mask as a tiled, Deflate BigTIFF.

    Rasterises one `tile`-row strip at a time and streams tiles to tifffile, so
    peak memory is one strip (512 x 48031 x uint16 = 49 MB) rather than the
    whole 4.48 GiB mask. Masks are mostly zeros, so Deflate makes the file
    small -- a 40 MB test mask compressed to 64 KB.
    """
    import numpy as np
    import tifffile

    # Pre-compute each shape's row span once; a strip only redraws the shapes
    # that actually reach it (3504 crowns x 98 strips otherwise).
    spans = []
    for lbl, pts in shapes:
        if not pts:
            continue
        ys = [int(p[1]) for p in pts]
        spans.append((lbl, pts, min(ys), max(ys)))

    def _tiles():
        for ty in range(0, H, tile):
            sh = min(tile, H - ty)
            strip = np.zeros((sh, W), dtype=np.uint16)
            for lbl, pts, ymin, ymax in spans:
                if ymax < ty or ymin >= ty + sh:
                    continue
                _stamp_mask_shape(strip, pts, lbl, ty, H, W)
            for tx in range(0, W, tile):
                sub = strip[:, tx:tx + tile]
                if sub.shape == (tile, tile):
                    yield sub
                else:
                    pad = np.zeros((tile, tile), dtype=np.uint16)
                    pad[:sub.shape[0], :sub.shape[1]] = sub
                    yield pad

    with tifffile.TiffWriter(path, bigtiff=True) as tw:
        tw.write(_tiles(), shape=(H, W), dtype=np.uint16,
                 tile=(tile, tile), compression="deflate")


def _csvexp_gather_by_map(colmap, chans, ys, xs):
    """One column per header band: `colmap[i]` is THIS file's band index for
    header column i, or None when the file has no such band (empty column)."""
    n = len(ys)
    return [(_csvexp_gather_paired(chans[j], ys, xs) if (j is not None and j < len(chans))
             else np.full(n, np.nan, dtype=np.float32)) for j in colmap]


def _csvexp_gather_window_by_map(colmap, chans, ys, xs, k, H, W):
    """`_csvexp_gather_window_all_channels` with a header column map."""
    n = len(ys)
    ys = np.asarray(ys)
    xs = np.asarray(xs)
    pad = k // 2
    offsets = [(dy, dx) for dy in range(-pad, pad + 1) for dx in range(-pad, pad + 1)]
    row_idx = [_csvexp_reflect_index_vec(ys + dy, H) for dy, _dx in offsets]
    col_idx = [_csvexp_reflect_index_vec(xs + dx, W) for _dy, dx in offsets]
    cols = []
    for j in colmap:
        if j is None or j >= len(chans):
            cols.extend(np.full(n, np.nan, dtype=np.float32) for _ in offsets)
        else:
            cols.extend(_csvexp_gather_paired(chans[j], row_idx[i], col_idx[i]) for i in range(len(offsets)))
    return cols


def _csvexp_rows(cols, drop_all_nodata=True):
    """Columns -> csv rows. NoData (NaN) is written as an EMPTY cell (one rule
    for every export: canopie.nodata); a pixel with no data in any band is not
    written. Returns (rows, kept_mask)."""
    if not cols:
        return [], np.zeros(0, dtype=bool)
    stack = np.stack(cols, axis=1)
    bad = ~np.isfinite(stack)
    keep = ~bad.all(axis=1) if drop_all_nodata else np.ones(stack.shape[0], dtype=bool)
    obj = stack.astype(object)
    obj[bad] = None
    return obj[keep].tolist(), keep


def _csvexp_apply_nodata_rule(chans, rules):
    """Raw-valued (lazily read) bands: NaN wherever the per-band NoData rule
    (canopie.nodata) says so -- the same rule the analysis image encodes."""
    from .nodata import band_mask
    out = []
    for k, ch in enumerate(chans):
        if hasattr(ch, "local"):
            loc = np.array(ch.local, dtype=np.float32, copy=True)
            loc[band_mask(loc, k, rules)] = np.nan
            out.append(ch.like(loc))
        else:
            a = np.array(ch, dtype=np.float32, copy=True)
            a[band_mask(a, k, rules)] = np.nan
            out.append(a)
    return out


class _CsvExportWorker(QtCore.QThread):
    """Background worker for MachineLearningManager.export_csv_data.

    Root cause of the freeze this replaces: the extraction loop called a
    bounds-checking function ONCE PER PIXEL PER CHANNEL and allocated one
    dict per pixel (one `dict(zip(header, row))` call per pixel), then hashed
    every column of every row to deduplicate. For a large polygon that is
    tens of millions of Python-level operations on the GUI thread.

    This worker fixes that in two independent ways:
      1. The per-pixel loop is gone -- see the `_csvexp_gather_*` module
         functions above, which do O(channels) or O(channels * k^2) numpy
         calls per file instead of O(pixels).
      2. What remains runs on a Qt worker thread, not the GUI thread, so a
         file that is still slow (a great many files, or genuinely enormous
         polygons) does not freeze repaints/Cancel/the progress dialog.

    Streams rows directly to the destination CSV as each file finishes --
    never holds more than one file's pixel columns in memory, unlike the
    original `all_rows` list which held a dict per pixel for EVERY file for
    the whole export.

    Thread safety: only ever calls plain data-processing methods on `mgr`
    (image I/O + array math), never touches a QWidget. The one method that
    could -- `_map_points_scene_to_image`'s legacy live-viewer fallback --
    guards itself against being called off the GUI thread; see its
    docstring. This mirrors project_tab.py's ExportWorker, whose own
    docstring states the same rule: "Never consult a live viewer during
    export, even on the GUI thread."

    Deduplication design note: the original whole-row hash-and-set pass
    only ever does useful work in ONE situation -- a point-SHAPE entry where
    two distinct scene-space points round to the same integer pixel (e.g. a
    tightly packed "generate random points" batch). It is a structural
    no-op for polygon-shape entries (`np.where()` on a boolean mask cannot
    produce a duplicate coordinate pair) and for cross-FILE duplicates
    (`all_entries` is built from a dict's keys per group, so a given
    (group, filepath) pair is processed exactly once -- see
    export_csv_data). So dedup here is local to one point-shape entry
    (`_csvexp_dedupe_points_locally`), vectorized, and never accumulates
    across the export -- cheaper than even the plan's own suggestion of a
    small persistent (group, filepath, x, y) set, and exactly as correct.
    """

    progress = QtCore.pyqtSignal(int, int, str)          # done, total, message
    finished_export = QtCore.pyqtSignal(bool, str, int)  # success, message, rows_written

    def __init__(self, mgr, output_path, all_entries, polygons_by_group,
                 extraction_mode, window_size, header, any_rgb, max_extras, max_small,
                 prop_keys=(), parent=None, band_names=None, layers=None):
        super().__init__(parent)
        #: the layers over the images, whose values end each row (layer_values.Beside), or None
        self.layers = layers
        self.mgr = mgr
        self.output_path = output_path
        self.all_entries = all_entries
        self.polygons_by_group = polygons_by_group
        self.extraction_mode = extraction_mode
        self.window_size = window_size
        self.header = header
        self.any_rgb = any_rgb
        self.max_extras = max_extras
        self.max_small = max_small
        #: header band columns, by NAME (canopie.band_layout); each file's own
        #: bands are mapped onto them, so a column never means two bands
        self.band_names = list(band_names) if band_names else None
        # Ordered property-column keys (already reflected in `header`, see
        # export_csv_data's pre-pass); () means no polygon in this export had
        # any properties, and every per-row splice below becomes a no-op.
        self.prop_keys = list(prop_keys or [])
        #: the polygons without values, told at the end; _lose(group, file, record, why) adds one
        from .project_tab import _note_no_rows
        self.lost = {"_no_rows": {}}
        self._lose = partial(_note_no_rows, self.lost)
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        import os, csv, gc, logging, traceback

        # Same thread-oversubscription guards ExportWorker/process_polygon
        # use in project_tab.py -- nested OpenCV/BLAS threading inside a
        # QThread is a documented Windows crash risk in this codebase.
        try:
            os.environ.setdefault("OMP_NUM_THREADS", "1")
            os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
            os.environ.setdefault("MKL_NUM_THREADS", "1")
            os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
            os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
            os.environ.setdefault("BLIS_NUM_THREADS", "1")
        except Exception:
            pass
        try:
            cv2.setNumThreads(0)
        except Exception:
            pass

        total = len(self.all_entries)
        rows_written = 0

        try:
            with open(self.output_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(self.header)

                entries = self.mgr._remote_prefetched(self.all_entries, self.polygons_by_group)
                for idx, (group_name, filepath) in enumerate(entries, start=1):
                    if self._cancelled:
                        break
                    self.progress.emit(idx, total, os.path.basename(filepath))
                    record = self.polygons_by_group[group_name][filepath]
                    try:
                        n = self._process_one_file(group_name, filepath, writer)
                        rows_written += n or 0
                        if n == 0:
                            self._lose(group_name, filepath, record, "no pixel with data lies in it")
                    except Exception as e:
                        logging.error(f"[CSV export] Error processing {filepath}: {e}", exc_info=True)
                        self._lose(group_name, filepath, record, e)
                    if idx % 5 == 0:
                        gc.collect()

            if self._cancelled:
                self.lost = {}                    # (a part of a file lacks others too)
                self.finished_export.emit(
                    True, f"Cancelled -- partial export saved ({rows_written} row(s)) to:\n{self.output_path}",
                    rows_written)
            else:
                self.finished_export.emit(
                    True, f"CSV exported to:\n{self.output_path}\n\n{rows_written} row(s) written.",
                    rows_written)
        except Exception as e:
            logging.exception("[CSV export] Fatal error")
            self.finished_export.emit(
                False, f"{type(e).__name__}: {e}\n\n{traceback.format_exc()}", rows_written)

    # ---- per-file extraction (fully vectorized pixel gathering) ----------

    def _process_one_file(self, group_name, filepath, writer):
        """How many rows it wrote; None when there are none by right, or that has been told."""
        import logging
        import numpy as np

        mgr = self.mgr
        polydata = self.polygons_by_group.get(group_name, {}).get(filepath, {})
        raw_pts = polydata.get("points", [])
        poly_type = str(polydata.get("type", "")).lower()

        # A mask polygon is not data: the CSV export skips it (and its pixels
        # are NoData in every band of the analysis image).
        ax = {}
        try:
            ax = mgr._load_ax_mods(filepath) or {}
        except Exception:
            ax = {}
        mp = ax.get("mask_polygon") or {}
        if isinstance(mp, dict) and mp.get("enabled", False):
            mp_names = set(mp.get("names") or ([mp["name"]] if mp.get("name") else []))
            if group_name in mp_names or polydata.get("name") in mp_names:
                return None

        # Fixed-order property values for THIS file's polygon, computed once
        # here and reused for every row/sub-polygon it produces below --
        # never re-derived per row, which is what keeps this off the
        # per-pixel hot path (see _emit_points/_emit_polygon).
        prop_vals = polygon_property_values(polydata, self.prop_keys) if self.prop_keys else []

        img, _C = mgr._get_export_image(filepath)
        if img is None:
            logging.warning(f"Could not load/export image for {filepath}")
            why = mgr._why_no_image(filepath)
            if why:
                self._lose(group_name, filepath, polydata, why)
            return None
        info = mgr._export_info(filepath)
        H, W = img.shape[:2]
        chans = mgr._channels_for_analysis(img, info)
        layout = info.get("layout")
        names = layout.names() if layout is not None else [f"band_{j + 1}" for j in range(len(chans))]
        colmap = ([names.index(nm) if nm in names else None for nm in self.band_names]
                  if self.band_names else list(range(len(chans))))

        # ---- the CSV export's own pixel mapping (floor, no clamp) ----------
        if poly_type == "point":
            pts_raw = self._parse_point_list(mgr, raw_pts, filepath)
            if not pts_raw:
                logging.warning(f"No valid points found for {filepath}")
                return 0
            shapes = [mgr._point_pixels(filepath, pts_raw, img.shape, polydata)]
        else:
            polys = mgr._normalize_to_polygons(raw_pts)
            if not polys:
                logging.warning(f"Unable to parse points/polygons for file {filepath}")
                return 0
            shapes = [mgr._polygon_pixels(filepath, poly, img.shape, polydata) for poly in polys]
        shapes = [sh for sh in shapes if sh]
        if not shapes:
            return 0

        chans = self._around(filepath, ax, info, chans, [p[0] for sh in shapes for p in sh],
                             [p[1] for sh in shapes for p in sh], H, W,
                             int(self.window_size or 1) // 2 if poly_type == "point" else None)

        if poly_type == "point":
            return self._emit_points(group_name, filepath, shapes[0], chans, H, W, colmap,
                                     writer, prop_vals)
        return sum(self._emit_polygon(group_name, filepath, chans, H, W, sh, writer, colmap, prop_vals)
                   for sh in shapes)

    def _around(self, filepath, ax, info, chans, xs0, ys0, H, W, half=None):
        """The bands of an analysis image, ready for the box around these pixels of it; with `half` only for the pixels
        themselves and so many to each side, which may lie far apart."""
        mgr = self.mgr
        # Lazily-read cubes: read the bounding box of the MAPPED pixels once.
        # It used to be built from the RAW stored points -- a different frame
        # whenever image_ref_size is not the export frame -- so edge-of-window
        # pixels were read in place of the right ones (M1).
        if hasattr(chans, "read_window_offset"):
            try:
                pad = max(1, int(self.window_size or 1) // 2) + 1
                x0 = max(0, min(xs0) - pad); y0 = max(0, min(ys0) - pad)
                x1 = min(W, max(xs0) + pad + 1); y1 = min(H, max(ys0) + pad + 1)
                if half is not None:
                    chans = chans.read_around(xs0, ys0, half)
                elif x1 > x0 and y1 > y0:
                    chans = chans.read_window_offset(x0, y0, x1, y1)
            except Exception as e:
                logging.warning("[export_csv_data] windowed read failed for %s: %s",
                                os.path.basename(filepath), e)
                from .remote_raster import RemoteError
                if isinstance(e, RemoteError):
                    try:
                        chans[0]                         # (the whole bands are read next)
                    except MemoryError:                  # (they are too large: what the server said is the reason)
                        raise e
        # Raw values (lazy path): apply the one per-band NoData rule here; the
        # analysis image already holds NoData as NaN.
        if info.get("nodata") == "rules" and not isinstance(chans, np.ndarray):
            from .nodata import rules_from_values
            pt = getattr(mgr, "parent_tab", None)
            vals = (pt.effective_nodata_values(filepath, ax) if pt is not None and
                    hasattr(pt, "effective_nodata_values") else
                    (list(ax.get("nodata_values") or []) if ax.get("nodata_enabled", True) else []))
            chans = _csvexp_apply_nodata_rule(list(chans), rules_from_values(vals))
        return chans

    # ---- the layers over an image (layer_values.Beside) ------------------
    def _beside(self, group_name, filepath, ys=None, xs=None, H=0, W=0, apart=False):
        """The cells of the layers over this image: a list of them for each of these pixels of it (`apart`: points, which
        may lie far from one another), or (no pixels) one list with the means of the polygon."""
        parts, n = [], 1 if ys is None else len(ys)
        for number, names, spot in self.layers.over(filepath):
            wide = len(names) * (self.window_size ** 2 if self.window_size else 1)
            cells = [[None] * wide] * n
            if spot is not None and names and n:
                try:
                    if ys is None:
                        cells = [self._mean_on(spot, self.layers.polygon(filepath, number, group_name), names)]
                    else:
                        cells = self._pixels_on(spot, names, np.asarray(ys), np.asarray(xs), H, W, apart)
                except Exception as e:
                    logging.error(f"[CSV export] layer {spot.path} over {filepath}: {e}", exc_info=True)
                    self._lose(group_name, spot.path, {"_layer": {"main": filepath}}, e)
            parts.append([[spot.name if spot is not None else ""] + c for c in cells])
        return [sum(row, []) for row in zip(*parts)] if parts else [[] for _ in range(n)]

    def _bands_on(self, spot, names, ys, xs, half=None):
        """(which band of a layer's file each of these names is, its bands ready for these pixels, see _around)."""
        img, _C = self.mgr._get_export_image(spot.path)
        if img is None:
            raise ValueError("it could not be read")
        info = self.mgr._export_info(spot.path)
        chans, lay = self.mgr._channels_for_analysis(img, info), info.get("layout")
        own = lay.names() if lay is not None else [f"band_{j + 1}" for j in range(len(chans))]
        chans = self._around(spot.path, spot.layer_ax, info, chans, xs, ys, *img.shape[:2], half)
        return [own.index(nm) if nm in own else None for nm in names], chans

    def _mean_on(self, spot, record, names):
        """The mean of each band over the layer's own pixels under a polygon."""
        if record is None:                           # (it lies outside of the layer)
            return [None] * len(names)
        size = record["image_ref_size"]
        ys, xs = self._inside(np.floor(record["points"]).astype(np.int64), size["w"], size["h"],
                              [np.round(m).astype(np.int64) for m in record["_layer"].get("masks", ())])
        if not ys.size:
            return [None] * len(names)
        colmap, chans = self._bands_on(spot, names, [ys.min(), ys.max()], [xs.min(), xs.max()])
        return self._means(_csvexp_gather_by_map(colmap, chans, ys, xs))

    def _pixels_on(self, spot, names, ys, xs, H, W, apart=False):
        """The layer's own pixel under the middle of each of these pixels, or of each in the window around it."""
        r, n = (self.window_size or 1) // 2, len(ys)
        around = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)]
        yy = np.concatenate([_csvexp_reflect_index_vec(ys + dy, H) for dy, _dx in around])
        xx = np.concatenate([_csvexp_reflect_index_vec(xs + dx, W) for _dy, dx in around])
        ly, lx, on = self.layers.pixels(spot, yy, xx)
        out = np.full((len(names), len(yy)), np.nan, np.float32)
        if on.any():
            ly, lx = ly[on], lx[on]
            box = (ly, lx, 0) if apart else ([ly.min(), ly.max()], [lx.min(), lx.max()])
            colmap, chans = self._bands_on(spot, names, *box)
            out[:, on] = np.stack(_csvexp_gather_by_map(colmap, chans, ly, lx))
        return _csvexp_rows([band[k * n:(k + 1) * n] for band in out for k in range(len(around))],
                            drop_all_nodata=False)[0]

    @staticmethod
    def _means(cols):
        """Each band's mean over ITS valid pixels (NoData is NaN per band); a band with none is an empty cell."""
        with np.errstate(all="ignore"):
            return [float(np.nanmean(c)) if np.isfinite(c).any() else None for c in cols]

    @staticmethod
    def _inside(pts, W, H, holes=()):
        """(rows, columns) of the pixels inside an outline. Rasterised inside its bounding box only (like the CSV); a
        full-frame mask per polygon was 2.4 GB on a 48k x 50k raster."""
        a = np.asarray(pts, dtype=np.int64).reshape(-1, 2)
        x0 = max(0, int(a[:, 0].min())); y0 = max(0, int(a[:, 1].min()))
        x1 = min(W, int(a[:, 0].max()) + 1); y1 = min(H, int(a[:, 1].max()) + 1)
        if x1 <= x0 or y1 <= y0:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
        roi = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        if len(a) >= 3:
            cv2.fillPoly(roi, [(a - (x0, y0)).astype(np.int32).reshape(-1, 1, 2)], 255)
        for hole in holes:
            cv2.fillPoly(roi, [(hole - (x0, y0)).astype(np.int32).reshape(-1, 1, 2)], 0)
        ry, rx = np.nonzero(roi)
        return ry + y0, rx + x0

    @staticmethod
    def _parse_point_list(mgr, raw_pts, filepath):
        import logging
        try:
            if isinstance(raw_pts, dict) and 'x' in raw_pts and 'y' in raw_pts:
                return [(raw_pts['x'], raw_pts['y'])]
            if isinstance(raw_pts, (list, tuple)):
                if len(raw_pts) > 0 and isinstance(raw_pts[0], dict) and 'x' in raw_pts[0] and 'y' in raw_pts[0]:
                    return [(p['x'], p['y']) for p in raw_pts]
                if len(raw_pts) > 0 and isinstance(raw_pts[0], (list, tuple)) and len(raw_pts[0]) == 2 \
                        and not isinstance(raw_pts[0][0], (list, tuple)):
                    return [(p[0], p[1]) for p in raw_pts]
                parsed = mgr.parse_polygon_points(raw_pts)
                if parsed:
                    return [(x, y) for (x, y) in parsed]
        except Exception as e:
            logging.warning(f"Could not parse point list for {filepath}: {e}")
        return []

    def _emit_points(self, group_name, filepath, pts_img_list, chans, H, W, colmap,
                     writer, prop_vals=()):
        """Point-SHAPE entries: a "point set" can hold anywhere from one to
        thousands of independently-drawn points (e.g. Random Shapes' "Point"
        mode), each becoming its own row -- vectorized like the polygon path.
        `pts_img_list` is already mapped with the CSV's rule (_point_pixels)."""
        import numpy as np

        xi_arr = np.array([p[0] for p in pts_img_list], dtype=np.int64)
        yi_arr = np.array([p[1] for p in pts_img_list], dtype=np.int64)
        in_bounds = (xi_arr >= 0) & (xi_arr < W) & (yi_arr >= 0) & (yi_arr < H)
        xi_arr, yi_arr = xi_arr[in_bounds], yi_arr[in_bounds]
        if xi_arr.size == 0:
            return 0

        # Dedup: two distinct scene points can legitimately round to the
        # same integer pixel. The polygon path never needs this -- see the
        # class docstring's dedup design note.
        keep = _csvexp_dedupe_points_locally(yi_arr, xi_arr, W)
        xi_arr, yi_arr = xi_arr[keep], yi_arr[keep]

        mode = self.extraction_mode
        if mode == "All Pixels with Surrounding Window":
            cols = _csvexp_gather_window_by_map(colmap, chans, yi_arr, xi_arr, self.window_size, H, W)
        else:
            cols = _csvexp_gather_by_map(colmap, chans, yi_arr, xi_arr)
        value_rows, kept = _csvexp_rows(cols)
        if self.layers is not None:
            value_rows = [v + more for v, more in zip(
                value_rows, self._beside(group_name, filepath, yi_arr[kept], xi_arr[kept], H, W, apart=True))]
        pv = list(prop_vals or [])
        if mode == "Average Pixel Value":
            # "Average" for a POINT is the value AT that pixel (no x/y columns).
            writer.writerows([group_name, filepath] + vals + pv for vals in value_rows)
            return len(value_rows)
        xs_list, ys_list = xi_arr[kept].tolist(), yi_arr[kept].tolist()
        writer.writerows([group_name, filepath, x, y] + vals + pv
                         for x, y, vals in zip(xs_list, ys_list, value_rows))
        return len(value_rows)

    def _emit_polygon(self, group_name, filepath, chans, H, W, pts_img, writer, colmap,
                      prop_vals=()):
        import numpy as np
        import cv2

        mode = self.extraction_mode
        pv = list(prop_vals or [])
        if len(pts_img) == 1:
            xi, yi = pts_img[0]
            if not (0 <= xi < W and 0 <= yi < H):
                return 0
            ys, xs = np.array([yi]), np.array([xi])
        else:
            ys, xs = self._inside(pts_img, W, H)

        if mode == "Average Pixel Value":
            # One row per polygon
            if ys.size:
                means = self._means(_csvexp_gather_by_map(colmap, chans, ys, xs))
            else:
                means = [None] * len(colmap)
            if self.layers is not None:
                means += self._beside(group_name, filepath)[0]
            writer.writerow([group_name, filepath] + means + pv)
            return 1

        if ys.size == 0:
            return 0
        if mode == "All Pixel Values":
            cols = _csvexp_gather_by_map(colmap, chans, ys, xs)
        else:  # window
            cols = _csvexp_gather_window_by_map(colmap, chans, ys, xs, self.window_size, H, W)
        value_rows, kept = _csvexp_rows(cols)
        if self.layers is not None:
            value_rows = [v + more for v, more in zip(
                value_rows, self._beside(group_name, filepath, ys[kept], xs[kept], H, W))]
        xs_list = xs[kept].astype(np.int64).tolist()
        ys_list = ys[kept].astype(np.int64).tolist()
        writer.writerows([group_name, filepath, x, y] + vals + pv
                         for x, y, vals in zip(xs_list, ys_list, value_rows))
        return len(value_rows)

    @staticmethod
    def _scalar_channel_values(chans, xi, yi, any_rgb, max_extras, max_small):
        """O(1) scalar extraction for a single pixel. `ch[yi, xi]` with plain
        scalars is a safe, already-correct access pattern on BOTH a dense
        ndarray and an OffsetBand (see OffsetBand.__getitem__'s tuple-of-
        scalars branch) -- only the ARRAY-key access pattern (`ch[mask]`)
        needed the gather helpers above, so this single-pixel case is left
        as direct indexing rather than routed through them."""
        if any_rgb:
            vals = [float(chans[i][yi, xi]) if i < len(chans) else float('nan') for i in range(3)]
            vals += [float(chans[3 + i][yi, xi]) if 3 + i < len(chans) else float('nan')
                     for i in range(max_extras)]
        else:
            vals = [float(chans[i][yi, xi]) if i < len(chans) else float('nan') for i in range(max_small)]
        return vals

    @staticmethod
    def _poly_mask_np(pts, H, W):
        mask = np.zeros((H, W), dtype=np.uint8)
        if len(pts) == 1:
            xi, yi = pts[0]
            if 0 <= yi < H and 0 <= xi < W:
                mask[yi, xi] = 255
        elif len(pts) >= 3:
            arr = np.array([pts], dtype=np.int32)
            cv2.fillPoly(mask, arr, 255)
        return mask

    @staticmethod
    def _build_nodata_mask_2d(ch, nd_vals):
        """Boolean mask (True = NoData) in FULL-image coordinates.

        `ch` may be an OffsetBand, which reports the full image size as
        `.shape` but only holds the points' bounding-box window. Handing it
        straight to build_nodata_mask -- which starts with
        `np.asarray(img, np.float32)` -- hits OffsetBand.__array__ and raises
        TypeError, aborting the whole file with
        "[CSV export] Error processing ...". That is why NoData-carrying
        exports failed only on the lazy/windowed path (big or stacked images,
        where the reader does not materialize the full band) while the same
        polygons exported fine from a small image.

        Mask the window that actually exists, then place it back at the
        window's origin. Pixels outside the window stay False, which is
        correct here: the window IS the bounding box of every point this
        export will sample.
        """
        from .utils import build_nodata_mask as _shared_build_nodata_mask
        H, W = (getattr(ch, "shape", None) or (0, 0))[:2]

        if not _csvexp_is_offset_band(ch):
            m = _shared_build_nodata_mask(ch, nd_vals, bgr_input=True)
            return m if m is not None else np.zeros((H, W), dtype=bool)

        full = np.zeros((H, W), dtype=bool)
        win = _shared_build_nodata_mask(ch.local, nd_vals, bgr_input=True)
        if win is not None:
            x0, y0 = ch.origin
            h, w = win.shape[:2]
            full[y0:y0 + h, x0:x0 + w] = win
        return full


class MachineLearningManager(QtWidgets.QDialog):
    """
    Viewer-independent CSV/mask exporter:
      • Re-applies .ax (crop → resize → band_expression) on RAW every time.
      • No histogram / CLAHE for export (display-only).
      • Pixel values are the real magnitudes (no 0–255 re-scaling).
      • Coordinates map via ProjectTab.scene_to_image_coords if viewer exists;
        else uses stored pixmap_size; else assumed already in image coords.
    """
    def __init__(self, parent=None):
        super(MachineLearningManager, self).__init__(parent)
        self.setWindowTitle("MachineLearning Manager")
        self.resize(600, 400)

        self.project_folder = getattr(parent, "project_folder", None)
        self.parent_tab = parent

        # Layout + toolbar
        self.main_layout = QVBoxLayout()
        self.setLayout(self.main_layout)

        self.toolbar = QToolBar("MachineLearning Manager Toolbar")
        self.toolbar.setIconSize(QtCore.QSize(16, 16))
        self.main_layout.addWidget(self.toolbar)
        
        self.trainAct = QAction("Train Model(s)", self)
        self.trainAct.setIcon(QIcon.fromTheme("system-run"))
        self.trainAct.setStatusTip("Train scikit-learn model(s) from selected groups")
        self.trainAct.triggered.connect(self.train_models)
        
        self.exportCsvAct = QAction("Export CSV Data", self)
        self.exportCsvAct.setIcon(QIcon.fromTheme("document-save"))
        self.exportCsvAct.setStatusTip("Export polygon data to CSV for ML training")
        self.exportCsvAct.triggered.connect(self.export_csv_data)

        self.thumbnailsAct = QAction("Generate Thumbnails", self)
        self.thumbnailsAct.setIcon(QIcon.fromTheme("insert-image"))
        self.thumbnailsAct.setStatusTip("Generate cropped thumbnails of each polygon")
        self.thumbnailsAct.triggered.connect(self.generate_thumbnails)

        self.segmentationAct = QAction("Generate Segmentation Masks", self)
        self.segmentationAct.setIcon(QIcon.fromTheme("view-list-icons"))
        self.segmentationAct.setStatusTip("Generate grayscale segmentation masks for polygons")
        self.segmentationAct.triggered.connect(self.generate_segmentation_images)

        self.closeAct = QAction("Close", self)
        self.closeAct.setIcon(QIcon.fromTheme("window-close"))
        self.closeAct.setStatusTip("Close this dialog")
        self.closeAct.triggered.connect(self.close)

        self.toolbar.addAction(self.exportCsvAct)
        self.toolbar.addAction(self.thumbnailsAct)
        self.toolbar.addAction(self.segmentationAct)
        self.toolbar.addAction(self.trainAct)         

        self.toolbar.addSeparator()
        self.toolbar.addAction(self.closeAct)

        self.info_label = QLabel("Select polygon groups from the list:")
        self.main_layout.addWidget(self.info_label)

        # The rows, the clicks and the right-click menu of the Polygon Manager's list
        from .polygon_list import PolygonList
        self.polygons = PolygonList(self.parent(), self)
        self.list_widget = self.polygons.list_widget
        self.main_layout.addWidget(self.polygons)

        self.populate_polygon_groups()

    def _select_bands_and_expressions(self, img, chans, selected_band_indices, selected_expressions,
                                      order=None, nodata_rules=None, n_file_bands=None, written=None):
        """Extract the selected bands (in order, None for a band index
        beyond what `chans` has) and evaluate every custom band expression,
        from ONE source image array.

        Factored out of train_models' pixel-sampling loop so the PRISTINE
        pass and each AUGMENTED image variant's pass (see
        train_models -> ml_augmentation.augment_image_for_training) share
        identical band-selection/expression-evaluation logic instead of two
        independently-maintained copies that could silently drift apart.
        `img`/`chans` must correspond to the SAME source array (chans =
        self._channels_in_export_order(img)) -- expression evaluation reads
        `img` directly (an expression can reference a band beyond the
        selected set), never `chans`.

        CANONICAL BAND ORDER: because expressions read `img` and band features
        read `chans`, the two have to agree about what `b1` is. `chans` is
        provenance-aware (_channels_in_export_order yields R,G,B,4..N);
        `img` was fed to eval_band_expression RAW, with no remap at all. So on
        any cv2-loaded (BGR) image, training built feature column
        "red_channel" from Red while the custom expression in the SAME feature
        row computed `b1` from Blue -- an inconsistency inside a single
        training run, and one that then disagreed with inference. Both sides
        now go through the same order.

        `order`: the channel order of `img` / `chans` ("rgb" = file band order,
        the analysis image's). None falls back to _current_channel_order().

        NoData (canopie.nodata, one rule): the analysis image already holds it
        as NaN per band. `nodata_rules` is given only for a lazy RAW read
        (export info "rules"); it is applied here to the FILE bands (the first
        `n_file_bands`), never to a derived band. A custom expression is NaN
        wherever a band it reads is, so a row is eligible exactly when the
        model could classify that pixel (no non-finite feature).

        `written`: {an expression: what is computed in its place}, for a window
        of a large image (LazyAnalysis.of_image).

        Returns (selected_chans: list[np.ndarray|None],
        expr_images: list[np.ndarray|None]).
        """
        from .nodata import band_mask as _nd_band_mask, expression_source_bands as _nd_sources
        n_file = len(chans) if n_file_bands is None else int(n_file_bands)

        def _with_rules(arr, band_idx):
            if not nodata_rules or band_idx >= n_file:
                return arr
            m = _nd_band_mask(arr, band_idx, nodata_rules)
            if m.any():
                arr = np.array(arr, dtype=np.float32, copy=True)
                arr[m] = np.nan
            return arr

        selected_chans = []
        for band_idx in selected_band_indices:
            if band_idx < len(chans):
                selected_chans.append(_with_rules(chans[band_idx].astype(np.float32, copy=False), band_idx))
            else:
                selected_chans.append(None)

        expr_images = []
        if selected_expressions:
            try:
                from .utils import eval_band_expression
            except ImportError:
                eval_band_expression = None

            # Same first-3 reordering _channels_in_export_order applies to the
            # band features, so `b1` in an expression and "red_channel" in the
            # feature list name the same physical band. Bands 4+ untouched.
            if isinstance(img, np.ndarray):
                img_for_expr = img.astype(np.float32, copy=False)
            else:
                # A lazy raw read (LazyChannels) has no .astype -- training with
                # a custom expression on a large image raised AttributeError.
                # Stack the file bands up to the highest one an expression reads.
                need = 1
                for _nm, _ex in selected_expressions:
                    need = max(need, max(_nd_sources(_ex), default=-1) + 1)
                need = min(need, len(chans))
                img_for_expr = np.stack([np.asarray(chans[k], dtype=np.float32)
                                         for k in range(need)], axis=2)
            if isinstance(img_for_expr, np.ndarray):
                img_for_expr = _to_rgb_band_order(
                    img_for_expr, order if order is not None else self._current_channel_order())
                if nodata_rules:
                    a3 = img_for_expr if img_for_expr.ndim == 3 else img_for_expr[..., None]
                    a3 = np.array(a3, dtype=np.float32, copy=True)
                    for k in range(min(n_file, a3.shape[2])):
                        m = _nd_band_mask(a3[..., k], k, nodata_rules)
                        if m.any():
                            a3[..., k][m] = np.nan
                    img_for_expr = a3

            for expr_name, expr_str in selected_expressions:
                try:
                    if eval_band_expression is not None:
                        result = eval_band_expression(img_for_expr, (written or {}).get(expr_str, expr_str))
                    else:
                        fn = getattr(self, "_eval_band_expression", None)
                        result = fn(img_for_expr, expr_str) if fn else None

                    if result is not None:
                        if result.ndim == 3:
                            result = result[:, :, -1]
                        result = result.astype(np.float32, copy=False)
                        # NoData wherever a band the expression reads is NoData
                        # (b1>150 on a NaN b1 is not "false")
                        if isinstance(img_for_expr, np.ndarray):
                            a3 = img_for_expr if img_for_expr.ndim == 3 else img_for_expr[..., None]
                            bad = None
                            for sb in _nd_sources(expr_str):
                                if 0 <= sb < a3.shape[2]:
                                    m = ~np.isfinite(a3[..., sb])
                                    bad = m if bad is None else (bad | m)
                            if bad is not None and bad.any() and bad.shape == result.shape:
                                result = np.array(result, copy=True)
                                result[bad] = np.nan
                        expr_images.append(result)
                    else:
                        expr_images.append(None)
                        logging.warning(f"[train] Expression '{expr_name}' returned None")
                except Exception as e:
                    logging.warning(f"[train] Failed to compute expression '{expr_name}': {e}")
                    expr_images.append(None)

        return selected_chans, expr_images

    @staticmethod
    def _build_training_row(chans, expr_images, yy, xx, window_size, nodata_values, num_features):
        """Build ONE pixel's feature row from a window of band + expression
        values around (yy, xx). This is the exact per-pixel logic
        train_models used to run inline, extracted unchanged so it can be
        unit-tested directly (see qc/test_ml_manager_build_training_row.py)
        and so it can be reused, verbatim, against an AUGMENTED image
        variant's chans/expr_images -- both the pristine pass and every
        augmented-variant pass call this SAME method, never a separate copy.

        Order: iterate window offsets row-major (dr outer, dc inner), then
        bands then expressions at each offset -- this order defines
        generate_window_feature_names' column order and must never change
        independently of it.

        chans: list of 2D band arrays (or None -- an unusable/out-of-range
            band, counted as a missing-band drop).
        expr_images: list of 2D expression-result arrays (or None, same
            convention).
        nodata_values: declared NoData literals for this image (numeric only
            here -- expression-based NoData is a whole-pixel/polygon concept
            handled by the caller's mask, not per band here).
        num_features: unused by the row-building logic itself (callers check
            `len(row) == num_features` themselves) -- kept as a parameter for
            symmetry with the call site, not read internally.

        Returns (row: list[float], ok: bool, n_dropped_nan: int,
        n_dropped_missing_band: int) -- the two counts are each 0 or 1 (a row
        stops at its first failure); the caller accumulates them into its own
        running totals.
        """
        half = window_size // 2
        row = []
        ok_row = True
        n_dropped_nan = 0
        n_dropped_missing_band = 0

        for dr in range(-half, half + 1):
            for dc in range(-half, half + 1):
                py, px = yy + dr, xx + dc

                for ch in chans:
                    if ch is None:
                        ok_row = False
                        n_dropped_missing_band += 1
                        break
                    val = float(ch[py, px])
                    if not np.isfinite(val):
                        ok_row = False
                        n_dropped_nan += 1
                        break
                    if nodata_values:
                        is_nodata = False
                        for nd in nodata_values:
                            try:
                                nd_val = float(nd)
                                abs_nd = abs(nd_val)
                                if abs_nd > 1e+30:
                                    tol = abs_nd * 0.01
                                elif abs_nd > 1e+10:
                                    tol = abs_nd * 0.001
                                elif abs_nd > 100:
                                    tol = abs_nd * 0.001
                                else:
                                    tol = 0.01
                                if abs(val - nd_val) < tol:
                                    is_nodata = True
                                    break
                            except Exception:
                                pass
                        if is_nodata:
                            ok_row = False
                            n_dropped_nan += 1
                            break
                    row.append(val)

                if not ok_row:
                    break

                if expr_images:
                    for expr_img in expr_images:
                        if expr_img is None:
                            ok_row = False
                            n_dropped_missing_band += 1
                            break
                        val = float(expr_img[py, px])
                        if not np.isfinite(val):
                            ok_row = False
                            n_dropped_nan += 1
                            break
                        row.append(val)

                if not ok_row:
                    break
            if not ok_row:
                break

        return row, ok_row, n_dropped_nan, n_dropped_missing_band

    def _remote_prefetched(self, entries, polygons_by_group):
        """``entries`` ((group, filepath) pairs) unchanged and in order, with the
        tiles under the coming shapes on remote images downloaded in batches
        ahead of use (ProjectTab.iter_with_remote_prefetch). Without a parent
        tab, or for local images, the plain sequence."""
        pt = getattr(self, "parent_tab", None)
        it = getattr(pt, "iter_with_remote_prefetch", None)
        if not callable(it):
            return iter(entries)
        return it(entries, lambda e: (e[1], (polygons_by_group or {}).get(e[0], {}).get(e[1])))

    def _sample_training_file(self, group_name, filepath, img, polygons_by_group, *,
                              selected_band_indices, selected_expressions, window_size,
                              samples_per_poly, num_features, augmentation_cfg,
                              augmentation_enabled, n_variants, rng):
        """train_models' pixel sampling for ONE (class, image) pair.

        Moved here verbatim from train_models' per-file loop so it can be
        tested on its own (qc/test_ml_training_rows.py). `img` is the image's
        analysis image (ProjectTab._get_export_image via _get_export_image):
        file band order, NoData as NaN per band (or a lazy raw read whose
        export info says "rules").

        Returns (X_report, y_report, X_train, y_train, dropped_nan,
        dropped_missing_band). With augmentation off, X_train / y_train ARE
        the report lists (same objects), exactly as train_models aliases them.
        """
        X_rows_report, y_rows_report = [], []
        if augmentation_enabled:
            X_rows_train, y_rows_train = [], []
        else:
            X_rows_train, y_rows_train = X_rows_report, y_rows_report
        dropped_nan = 0
        dropped_missing_band = 0

        def _done():
            return (X_rows_report, y_rows_report, X_rows_train, y_rows_train,
                    dropped_nan, dropped_missing_band)

        H, W = img.shape[:2]

        # This image's own export info (M2): its channel order and how its
        # NoData is encoded -- never the shared _last_export_channel_order.
        _info = self._export_info(filepath)
        _order = "rgb" if _info.get("channel_order") == "rgb" else None
        _n_file = (_info["layout"].n_file if getattr(_info.get("layout"), "n_file", None) is not None
                   else None)
        _rules = None
        if _info.get("nodata") == "rules":
            from .nodata import rules_from_values as _nd_rules_from
            _pt = getattr(self, "parent_tab", None)
            _ax_l = self._load_ax_mods(filepath) or {}
            _vals = (_pt.effective_nodata_values(filepath, _ax_l)
                     if _pt is not None and hasattr(_pt, "effective_nodata_values")
                     else (list(_ax_l.get("nodata_values") or []) if _ax_l.get("nodata_enabled", True) else []))
            _rules = _nd_rules_from(_vals) or None

        # NoData/mask-polygon loading is hoisted to run BEFORE chans is
        # computed (it used to run after) -- it depends only on
        # filepath/H/W/all_polygons, never on chans/img pixel data, and
        # augmentation (below) needs these same exclusions to avoid
        # perturbing NoData/masked pixels, so they must be known first.
        # Load NoData values from .ax file for this image
        nodata_values = []
        mask_polygon_enabled = False
        mask_polygon_names = []
        mask_polygon_points_list = []
        try:
            import json
            base = os.path.splitext(os.path.basename(filepath))[0] + ".ax"
            pf = getattr(self, "project_folder", None)
            ax_candidates = []
            if pf:
                ax_candidates.append(os.path.join(os.fspath(pf), base))
                ax_candidates.append(os.path.join(os.fspath(pf), "global.ax"))  # Also check global.ax
            ax_candidates.append(os.path.join(os.path.dirname(filepath), base))
            ax_candidates.append(os.path.join(os.path.dirname(filepath), "global.ax"))
            for axp in ax_candidates:
                if os.path.exists(axp):
                    with open(axp, "r", encoding="utf-8") as f:
                        ax = json.load(f) or {}
                    # Check if nodata is enabled (default True)
                    if ax.get("nodata_enabled", True):
                        nodata_values = list(ax.get("nodata_values", []) or [])
                        if nodata_values:
                            logging.info(f"[train] Loaded nodata_values={nodata_values} from {axp}")
                    # Load mask_polygon (names-based)
                    mp_cfg = ax.get("mask_polygon", {}) or {}
                    if isinstance(mp_cfg, dict):
                        mask_polygon_enabled = bool(mp_cfg.get("enabled", False))
                        mask_polygon_names = mp_cfg.get("names", []) or []
                        # Legacy: support old single-name format
                        if not mask_polygon_names and mp_cfg.get("name"):
                            mask_polygon_names = [mp_cfg.get("name")]
                        # Legacy: support old points format
                        legacy_points = mp_cfg.get("points", []) or []
                        if legacy_points and len(legacy_points) >= 3:
                            mask_polygon_points_list.append(legacy_points)
                        if mask_polygon_enabled and (mask_polygon_names or mask_polygon_points_list):
                            logging.debug(f"[train] Loaded mask_polygon from {axp}")
                    break
        except Exception as e:
            logging.debug(f"[train] Could not load .ax for {filepath}: {e}")

        # Look up polygon points by name from all_polygons
        if mask_polygon_enabled and mask_polygon_names:
            all_polygons = getattr(self, "all_polygons", None) or getattr(self.parent(), "all_polygons", None) if hasattr(self, "parent") and callable(self.parent) else None
            if all_polygons:
                fp_norm = os.path.normpath(filepath).lower()
                # NOT `group_name`: that is the OUTER loop's class label
                # (`for idx, (group_name, filepath) in enumerate(entries)`).
                # Rebinding it here made every training polygon of an image
                # with a mask polygon be read -- and labelled -- as the last
                # group of all_polygons.
                for mask_group, file_map in all_polygons.items():
                    for stored_fp, poly_data in file_map.items():
                        stored_fp_norm = os.path.normpath(stored_fp).lower() if stored_fp else ""
                        if stored_fp_norm == fp_norm:
                            if isinstance(poly_data, dict):
                                poly_name = poly_data.get('name', mask_group)
                                # the editor lists either spelling (see load_polygons)
                                if poly_name in mask_polygon_names or mask_group in mask_polygon_names:
                                    points = poly_data.get('points', [])
                                    if points and len(points) >= 3:
                                        # Scale points if stored at different resolution
                                        ref_size = poly_data.get('image_ref_size', {}) or {}
                                        ref_w = ref_size.get('w', 0) or 0
                                        ref_h = ref_size.get('h', 0) or 0
                                        if ref_w > 0 and ref_h > 0 and (ref_w != W or ref_h != H):
                                            scale_x = W / float(ref_w)
                                            scale_y = H / float(ref_h)
                                            scaled_points = [(x * scale_x, y * scale_y) for (x, y) in points]
                                            mask_polygon_points_list.append(scaled_points)
                                            logging.debug(f"[train] Scaled mask polygon '{poly_name}' from {ref_w}x{ref_h} to {W}x{H}")
                                        else:
                                            mask_polygon_points_list.append(points)

        # Build combined polygon mask for this image -- only for a raw lazy read:
        # the analysis image ("nodata": "nan") already holds the mask polygons
        # as NaN, and a full-frame mask is gigabytes on a large raster.
        poly_mask = None
        _lazy_img = not isinstance(img, np.ndarray)
        if mask_polygon_enabled and mask_polygon_points_list and _info.get("nodata") != "nan":
            poly_mask = np.zeros((H, W), dtype=bool)
            for poly_pts in mask_polygon_points_list:
                if poly_pts and len(poly_pts) >= 3:
                    pts = np.array([[int(round(x)), int(round(y))] for x, y in poly_pts], dtype=np.int32)
                    pts = pts.reshape((-1, 1, 2))
                    mask_temp = np.zeros((H, W), dtype=np.uint8)
                    cv2.fillPoly(mask_temp, [pts], 255)
                    poly_mask |= (mask_temp > 0)
            if poly_mask.any():
                logging.debug(f"[train] Built combined polygon mask with {poly_mask.sum()} masked pixels")
            else:
                poly_mask = None

        # ---- Per-image augmentation (once per loaded image, BEFORE the
        # per-polygon pixel-sampling loop below runs against it -- see
        # ml_augmentation.py's module docstring for why patch-level
        # brightness is deliberately computed once per whole image, not
        # once per polygon: multiple polygons often sample the same
        # physical image, and per-polygon-independent perturbation would
        # give the same physical tile two different random brightnesses
        # depending on which polygon happened to sample it) ----
        variant_chans_expr = []  # list of (selected_chans, expr_images), one per augmented variant
        if augmentation_enabled and _lazy_img:
            logging.warning("[train] %s is read window by window (large raster): augmentation "
                            "needs the whole image and is skipped for it", os.path.basename(filepath))
        if augmentation_enabled and not _lazy_img:
            # Pixels augmentation must not perturb: NoData in any band
            # (NaN in the analysis image) and the mask polygons.
            if isinstance(img, np.ndarray):
                _a3 = img if img.ndim == 3 else img[..., None]
                aug_nodata_mask = ~np.isfinite(_a3).all(axis=2)
            else:
                aug_nodata_mask = np.zeros((H, W), dtype=bool)
            if poly_mask is not None:
                aug_nodata_mask = aug_nodata_mask | poly_mask
            for _variant_idx in range(n_variants):
                img_aug = ml_augmentation.augment_image_for_training(
                    img, augmentation_cfg, rng, nodata_mask=aug_nodata_mask)
                chans_aug = self._channels_for_analysis(img_aug, _info)
                sel_chans_aug, expr_aug = self._select_bands_and_expressions(
                    img_aug, chans_aug, selected_band_indices, selected_expressions,
                    order=_order, nodata_rules=_rules, n_file_bands=_n_file)
                variant_chans_expr.append((sel_chans_aug, expr_aug))

        # PRISTINE bands/expressions -- computed from the unmodified img,
        # unconditionally, regardless of whether augmentation ran.
        chans = self._channels_for_analysis(img, _info)

        # Check if this image has all required bands
        max_required_band = max(selected_band_indices) if selected_band_indices else -1
        if max_required_band >= 0 and len(chans) <= max_required_band:
            logging.warning(f"[train] Image {filepath} has only {len(chans)} bands, "
                           f"but band index {max_required_band} is required. Skipping.")
            self._lose(group_name, filepath, polygons_by_group.get(group_name, {}).get(filepath),
                       f"the image has only {len(chans)} band{'s' if len(chans) > 1 else ''}")
            return _done()

        if _lazy_img:
            selected_chans = expr_images = None     # read per polygon window, below
        else:
            selected_chans, expr_images = self._select_bands_and_expressions(
                img, chans, selected_band_indices, selected_expressions,
                order=_order, nodata_rules=_rules, n_file_bands=_n_file)
        _half = window_size // 2

        # iterate polygons/points inside this file
        file_polys = polygons_by_group.get(group_name, {}).get(filepath, {})
        raw_pts = file_polys.get("points", [])
        if not raw_pts:
            return _done()

        # Check if this is point data vs polygon data
        extraction_type = (file_polys.get("type") or "polygon").lower()
        is_point_extraction = (extraction_type == "point")

        polys = self._normalize_to_polygons(raw_pts)
        if not polys:
            return _done()

        # For each polygon: sample pixels and collect selected bands + expressions
        for poly in polys:
            if is_point_extraction:
                # Same pixel as CSV export and the viewer's point marker,
                # and out-of-frame points dropped, not clamped to the edge.
                pts_img = self._point_pixels(filepath, poly, img.shape, file_polys)
            else:
                # The CSV's own vertex rule (floor, fillPoly clips): a
                # polygon crossing the frame edge keeps its shape (M3).
                pts_img = self._polygon_pixels(filepath, poly, img.shape, polygon_data=file_polys)
            if not pts_img:
                continue

            # The shape's own bounding box (clipped to the frame), not an H x W
            # mask: identical pixels in identical (row-major) order.
            _v = np.asarray([[int(round(x)), int(round(y))] for (x, y) in pts_img], dtype=np.int64)
            mx0 = max(0, int(_v[:, 0].min())); my0 = max(0, int(_v[:, 1].min()))
            mx1 = min(W, int(_v[:, 0].max()) + 1); my1 = min(H, int(_v[:, 1].max()) + 1)
            if mx1 <= mx0 or my1 <= my0:
                continue

            # Handle based on extraction type and number of points
            is_point_data = is_point_extraction or len(pts_img) <= 2
            if is_point_data:
                # Point mode (or a 1-2 vertex shape): each coordinate is a pixel,
                # row by row and each once. No mask: points can lie far apart.
                _v = _v[(_v[:, 0] >= 0) & (_v[:, 0] < W) & (_v[:, 1] >= 0) & (_v[:, 1] < H)]
                ys, xs = np.divmod(np.unique(_v[:, 1] * W + _v[:, 0]), W)
                n_pix = len(ys)
            else:
                # Polygon - fill (vertices shifted into the box; fillPoly clips
                # at the box edge exactly where it clipped at the frame edge)
                mask = np.zeros((my1 - my0, mx1 - mx0), dtype=np.uint8)
                arr = np.array([_v - (mx0, my0)], dtype=np.int32)
                cv2.fillPoly(mask, arr, 255)
                mask_bool = mask.astype(bool)
                n_pix = int(mask_bool.sum())
                ys, xs = np.where(mask_bool)
                ys = ys + my0
                xs = xs + mx0
            if n_pix == 0:
                continue

            if _lazy_img:
                # this shape's pixels (+ the feature window's halo), only
                try:
                    _written = {e: img.of_image(e) for _n, e in selected_expressions or ()}
                    _read = (img.read_around(xs, ys, _half) if is_point_data else
                             img.read_window_offset(mx0 - _half, my0 - _half, mx1 + _half, my1 + _half))
                    _win = [c.local for c in _read]
                except Exception as e:
                    # a window too large to hold (the lazy image refuses > 1 GB),
                    # or one that a server refuses: the training goes on without it
                    self._lose(group_name, filepath, file_polys, e)
                    continue
                _stack = np.dstack(_win) if len(_win) > 1 else _win[0][..., None]
                _sel, _ex = self._select_bands_and_expressions(
                    _stack, _win, selected_band_indices, selected_expressions,
                    order=_order, nodata_rules=_rules, n_file_bands=_n_file, written=_written)
                selected_chans = [_read[0].like(c) if c is not None else None for c in _sel]
                expr_images = [_read[0].like(e) if e is not None else None for e in _ex]
            # Only subsample if this is a true polygon with many pixels
            # For points, use all pixels (no subsampling)
            if not is_point_data and n_pix > samples_per_poly:
                sel = rng.choice(n_pix, size=samples_per_poly, replace=False)
                ys = ys[sel]; xs = xs[sel]

            for (yy, xx) in zip(ys, xs):
                # Skip pixels inside the mask polygon
                if poly_mask is not None and poly_mask[yy, xx]:
                    dropped_nan += 1  # Count as dropped (masked)
                    continue

                # For window-based extraction, skip edge pixels where window would go out of bounds
                half = window_size // 2
                if yy - half < 0 or yy + half >= H or xx - half < 0 or xx + half >= W:
                    if window_size > 1:
                        dropped_nan += 1  # Can't use edge pixels with windows
                        continue

                # nodata_values=None: NoData is NaN in the features (one
                # rule, canopie.nodata); a literal must never be matched
                # against a derived feature.
                row, ok_row, n_nan, n_missing = self._build_training_row(
                    selected_chans, expr_images, yy, xx, window_size, None, num_features)
                dropped_nan += n_nan
                dropped_missing_band += n_missing

                if ok_row and len(row) == num_features:
                    # Report/holdout collection: pristine, always, unconditionally.
                    X_rows_report.append(row)
                    y_rows_report.append(group_name)

                    if augmentation_enabled:
                        # Run this SAME pixel through every augmented
                        # image variant's own chans/expr_images (built
                        # once per image, above) -- augmented-row
                        # failures are not counted into dropped_nan/
                        # dropped_missing_band, since they're not a
                        # genuine data-quality signal about the source
                        # imagery (assemble_pixel_rows falls back to the
                        # pristine row rather than dropping the pixel).
                        augmented_results = []
                        for (chans_aug, expr_aug) in variant_chans_expr:
                            r_aug, ok_aug, _n1, _n2 = self._build_training_row(
                                chans_aug, expr_aug, yy, xx, window_size, None, num_features)
                            augmented_results.append(
                                (ok_aug and len(r_aug) == num_features, r_aug))
                        for train_row in ml_augmentation.assemble_pixel_rows(
                                True, row, augmented_results, augmentation_cfg.get("row_policy", "add")):
                            X_rows_train.append(train_row)
                            y_rows_train.append(group_name)
                    # else: X_rows_train IS X_rows_report (aliased above)
                    # -- already updated by the append two lines up.

        return _done()

    def train_models(self):
        """
        Train one or more sklearn classifiers from the currently selected groups.
        Each group name becomes a class label. Samples pixels inside polygons/points.
        Saves .pkl bundles into <project_folder>/Machine_learning_models/.

        Features used (ORDER EXACTLY):
          - 'red_channel', 'green_channel', 'blue_channel'
          - 'band_4','band_5',... (only if the stack has >3 bands; appended in order)
        """
        import os, pickle, logging, numpy as np
        from datetime import datetime
        from PyQt5 import QtWidgets, QtCore

        # ---- 0) sanity: groups ----
        selected_groups = self.get_selected_groups()
        if len(selected_groups) < 2:
            QtWidgets.QMessageBox.warning(self, "Need ≥ 2 Classes",
                                          "Select at least two groups to serve as class labels.")
            return

        # Pre-import sklearn in background while user interacts with dialogs
        # This hides the ~1-3 second sklearn import time
        def _preload_sklearn():
            try:
                from sklearn.ensemble import RandomForestClassifier
                from sklearn.model_selection import train_test_split
                from sklearn.preprocessing import StandardScaler
            except Exception:
                pass
        
        import threading
        _sklearn_thread = threading.Thread(target=_preload_sklearn, daemon=True)
        _sklearn_thread.start()

        # Stable snapshot (avoids races with UI changes)
        polygons_by_group = self._snapshot_polygons_by_group(selected_groups)

        # Collate (group, filepath) pairs
        entries = []
        for g in selected_groups:
            for fp in polygons_by_group.get(g, {}).keys():
                entries.append((g, fp))
        if not entries:
            QtWidgets.QMessageBox.warning(self, "No Data", "No files in the selected groups.")
            return

        # ---- 0.5) Detect available bands across all files (with caching) ----
        max_bands = 0
        _image_cache = {}  # Cache: filepath -> (img, C) to avoid loading twice
        self._new_run()
        
        # Show progress during band detection (this can be slow for many large images)
        band_progress = QtWidgets.QProgressDialog("Detecting image bands...", "Cancel", 0, len(entries), self)
        band_progress.setWindowModality(QtCore.Qt.WindowModal)
        band_progress.setMinimumDuration(100)
        
        for idx, (_g, fp) in enumerate(entries):
            if band_progress.wasCanceled():
                band_progress.close()
                return
            band_progress.setValue(idx)
            
            img, _C = self._get_export_image(fp)
            if img is None:
                continue
            # _get_export_image already returns the correct band count as _C for
            # BOTH plain arrays and lazy raster_reader.LazyChannels objects (which
            # have no .ndim) -- use it directly instead of touching img.ndim.
            C = int(_C)
            max_bands = max(max_bands, C)
            
            # Cache the loaded image for reuse during training (avoid loading twice)
            _image_cache[fp] = (img, C)
        
        band_progress.close()

        if max_bands < 1:
            QtWidgets.QMessageBox.warning(self, "No Valid Images",
                                          "Could not detect any valid image bands.")
            return

        # Build default band names (RGB first, then band_4, band_5, etc.)
        all_band_names = []
        if max_bands >= 1:
            all_band_names.append("Red (b1)")
        if max_bands >= 2:
            all_band_names.append("Green (b2)")
        if max_bands >= 3:
            all_band_names.append("Blue (b3)")
        for i in range(3, max_bands):
            all_band_names.append(f"Band {i+1} (b{i+1})")

        # ---- 0.6) Band Selection Dialog ----
        class _BandSelector(QtWidgets.QDialog):
            """Dialog to select and reorder bands for ML training, with custom band expressions."""
            
            # Default band expressions (vegetation indices and custom math)
            DEFAULT_EXPRESSIONS = '''{
    "boolean1": "b1 > 150",
    "boolean2": "(b1 > 150) & (b2 > 165)",
    "boolean3": "(b2 / (b1 + b2 + b3)) > 0.41",
    "sum": "b1 + b2 + b3",
    "GCC": "b2 / (b1 + b2 + b3)",
    "EXG": "2*b2 - (b1 + b3)",
    "RCC": "b3 / (b1 + b2 + b3)",
    "BCC": "b1 / (b1 + b2 + b3)",
    "WDX_2": "(2*b1) + b3 - (2*b2)",
    "WDX": "b1 + 2*b1 - b2",
    "WDX_3": "b1 + 2*b3 - 2*b2"
}'''
            
            def __init__(self, band_names, parent=None):
                super().__init__(parent)
                self.setWindowTitle("Select Training Bands")
                self.resize(550, 650)
                self.band_names = list(band_names)
                self.selected_order = []
                self.custom_expressions = {}  # name -> expression

                layout = QtWidgets.QVBoxLayout(self)

                # Instructions
                info = QtWidgets.QLabel(
                    "Select bands to use for training and their order.\n"
                    "Use checkboxes to include/exclude bands.\n"
                    "Use ↑/↓ buttons to change the order of selected bands."
                )
                info.setWordWrap(True)
                layout.addWidget(info)

                # Horizontal layout for list and buttons
                h_layout = QtWidgets.QHBoxLayout()

                # Band list with checkboxes
                self.band_list = QtWidgets.QListWidget()
                self.band_list.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
                self.band_list.setDragDropMode(QtWidgets.QAbstractItemView.InternalMove)

                for i, name in enumerate(self.band_names):
                    item = QtWidgets.QListWidgetItem(name)
                    item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
                    # Default: select first 3 bands (RGB) if available
                    if i < 3:
                        item.setCheckState(QtCore.Qt.Checked)
                    else:
                        item.setCheckState(QtCore.Qt.Unchecked)
                    item.setData(QtCore.Qt.UserRole, i)  # Store original band index
                    item.setData(QtCore.Qt.UserRole + 1, "band")  # Mark as regular band
                    self.band_list.addItem(item)

                h_layout.addWidget(self.band_list, stretch=1)

                # Move buttons
                btn_layout = QtWidgets.QVBoxLayout()
                btn_layout.addStretch()

                self.up_btn = QtWidgets.QPushButton("↑ Move Up")
                self.up_btn.clicked.connect(self._move_up)
                btn_layout.addWidget(self.up_btn)

                self.down_btn = QtWidgets.QPushButton("↓ Move Down")
                self.down_btn.clicked.connect(self._move_down)
                btn_layout.addWidget(self.down_btn)

                btn_layout.addSpacing(20)

                self.select_all_btn = QtWidgets.QPushButton("Select All")
                self.select_all_btn.clicked.connect(self._select_all)
                btn_layout.addWidget(self.select_all_btn)

                self.select_none_btn = QtWidgets.QPushButton("Select None")
                self.select_none_btn.clicked.connect(self._select_none)
                btn_layout.addWidget(self.select_none_btn)

                self.reset_btn = QtWidgets.QPushButton("Reset Order")
                self.reset_btn.clicked.connect(self._reset_order)
                btn_layout.addWidget(self.reset_btn)

                btn_layout.addStretch()
                h_layout.addLayout(btn_layout)

                layout.addLayout(h_layout)

                # Preview of selected bands in order
                self.preview_label = QtWidgets.QLabel("Selected bands (in order): ")
                self.preview_label.setWordWrap(True)
                layout.addWidget(self.preview_label)

                # ---- Custom Band Expressions Section ----
                layout.addSpacing(10)
                expr_group = QtWidgets.QGroupBox("Custom Band Expressions (Vegetation Indices)")
                expr_layout = QtWidgets.QVBoxLayout(expr_group)

                # Checkbox to enable custom expressions
                self.expr_checkbox = QtWidgets.QCheckBox("Enable custom band expressions for training")
                self.expr_checkbox.setChecked(False)
                self.expr_checkbox.stateChanged.connect(self._on_expr_checkbox_changed)
                expr_layout.addWidget(self.expr_checkbox)

                # Help text
                expr_help = QtWidgets.QLabel(
                    "JSON format: {\"name\": \"expression\", ...}\n"
                    "Use b1, b2, b3, ... for band references. Supports +, -, *, /, (), &, |, >, <, comparisons."
                )
                expr_help.setStyleSheet("color: gray; font-size: 10px;")
                expr_help.setWordWrap(True)
                expr_layout.addWidget(expr_help)

                # Text edit for expressions
                self.expr_edit = QtWidgets.QPlainTextEdit()
                self.expr_edit.setPlainText(self.DEFAULT_EXPRESSIONS)
                self.expr_edit.setMinimumHeight(120)
                self.expr_edit.setEnabled(False)  # Disabled until checkbox is checked
                expr_layout.addWidget(self.expr_edit)

                # Add expressions button
                self.add_expr_btn = QtWidgets.QPushButton("Add Expressions to Band List")
                self.add_expr_btn.setEnabled(False)
                self.add_expr_btn.clicked.connect(self._add_expressions_to_list)
                expr_layout.addWidget(self.add_expr_btn)

                layout.addWidget(expr_group)

                # ---- Spatial Context (Window) Section ----
                layout.addSpacing(10)
                window_group = QtWidgets.QGroupBox("Spatial Context (Neighborhood Window)")
                window_layout = QtWidgets.QVBoxLayout(window_group)

                window_help = QtWidgets.QLabel(
                    "Use surrounding pixels as additional features.\n"
                    "• 1×1: Center pixel only (default, fastest)\n"
                    "• 3×3: 9 pixels × bands = more features\n"
                    "• 5×5: 25 pixels × bands = most context (slower training)"
                )
                window_help.setStyleSheet("color: gray; font-size: 10px;")
                window_help.setWordWrap(True)
                window_layout.addWidget(window_help)

                window_row = QtWidgets.QHBoxLayout()
                window_row.addWidget(QtWidgets.QLabel("Window size:"))
                
                self.window_combo = QtWidgets.QComboBox()
                self.window_combo.addItem("1×1 (center pixel only)", 1)
                self.window_combo.addItem("3×3 (9 pixels)", 3)
                self.window_combo.addItem("5×5 (25 pixels)", 5)
                self.window_combo.setCurrentIndex(0)  # Default: 1×1
                self.window_combo.currentIndexChanged.connect(self._on_window_changed)
                window_row.addWidget(self.window_combo)
                window_row.addStretch()
                
                window_layout.addLayout(window_row)

                # Feature count estimate label
                self.window_feature_label = QtWidgets.QLabel("")
                self.window_feature_label.setStyleSheet("font-style: italic;")
                window_layout.addWidget(self.window_feature_label)

                layout.addWidget(window_group)

                # Dialog buttons
                bb = QtWidgets.QDialogButtonBox(
                    QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
                )
                bb.accepted.connect(self.accept)
                bb.rejected.connect(self.reject)
                layout.addWidget(bb)

                # Connect item changes to preview update
                self.band_list.model().dataChanged.connect(self._update_preview)
                self.band_list.model().rowsMoved.connect(self._update_preview)
                self._update_preview()

            def _on_expr_checkbox_changed(self, state):
                enabled = (state == QtCore.Qt.Checked)
                self.expr_edit.setEnabled(enabled)
                self.add_expr_btn.setEnabled(enabled)
                if enabled:
                    # Auto-add expressions when checkbox is enabled
                    self._add_expressions_to_list()
                else:
                    # Remove expression items when unchecked
                    self._remove_expression_items()

            def _remove_expression_items(self):
                """Remove all expression items from the list."""
                items_to_remove = []
                for i in range(self.band_list.count()):
                    item = self.band_list.item(i)
                    if item.data(QtCore.Qt.UserRole + 1) == "expression":
                        items_to_remove.append(i)
                
                for i in reversed(items_to_remove):
                    self.band_list.takeItem(i)
                
                self.custom_expressions.clear()
                self._update_preview()

            def _add_expressions_to_list(self):
                """Parse JSON and add expressions to the band list."""
                import json
                
                # Remove existing expression items first
                self._remove_expression_items()
                
                if not self.expr_checkbox.isChecked():
                    return
                
                try:
                    text = self.expr_edit.toPlainText().strip()
                    if not text:
                        return
                    
                    expressions = json.loads(text)
                    if not isinstance(expressions, dict):
                        QtWidgets.QMessageBox.warning(self, "Invalid Format",
                            "Expressions must be a JSON object: {\"name\": \"expression\", ...}")
                        return
                    
                    # Add each expression as a new band
                    for name, expr in expressions.items():
                        if not isinstance(name, str) or not isinstance(expr, str):
                            continue
                        
                        # Create list item for this expression
                        display_name = f"[EXPR] {name}: {expr[:25]}{'...' if len(expr) > 25 else ''}"
                        item = QtWidgets.QListWidgetItem(display_name)
                        item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
                        item.setCheckState(QtCore.Qt.Checked)  # Auto-select new expressions
                        item.setData(QtCore.Qt.UserRole, name)  # Store expression name
                        item.setData(QtCore.Qt.UserRole + 1, "expression")  # Mark as expression
                        item.setData(QtCore.Qt.UserRole + 2, expr)  # Store the actual expression
                        item.setBackground(QtGui.QColor(230, 255, 230))  # Light green background
                        self.band_list.addItem(item)
                        
                        self.custom_expressions[name] = expr
                    
                    logging.info(f"[train] Added {len(self.custom_expressions)} custom band expressions")
                    
                except json.JSONDecodeError as e:
                    QtWidgets.QMessageBox.warning(self, "Invalid JSON",
                        f"Could not parse expressions:\n{e}")
                except Exception as e:
                    QtWidgets.QMessageBox.warning(self, "Error",
                        f"Failed to add expressions:\n{e}")
                
                self._update_preview()

            def _move_up(self):
                row = self.band_list.currentRow()
                if row > 0:
                    item = self.band_list.takeItem(row)
                    self.band_list.insertItem(row - 1, item)
                    self.band_list.setCurrentRow(row - 1)
                    self._update_preview()

            def _move_down(self):
                row = self.band_list.currentRow()
                if row < self.band_list.count() - 1:
                    item = self.band_list.takeItem(row)
                    self.band_list.insertItem(row + 1, item)
                    self.band_list.setCurrentRow(row + 1)
                    self._update_preview()

            def _select_all(self):
                for i in range(self.band_list.count()):
                    self.band_list.item(i).setCheckState(QtCore.Qt.Checked)
                self._update_preview()

            def _select_none(self):
                for i in range(self.band_list.count()):
                    self.band_list.item(i).setCheckState(QtCore.Qt.Unchecked)
                self._update_preview()

            def _reset_order(self):
                # Re-sort: regular bands by original index, then expressions
                band_items = []
                expr_items = []
                for i in range(self.band_list.count()):
                    item = self.band_list.item(i)
                    item_type = item.data(QtCore.Qt.UserRole + 1)
                    if item_type == "expression":
                        expr_items.append((
                            item.data(QtCore.Qt.UserRole),  # name
                            item.text(),
                            item.checkState(),
                            item.data(QtCore.Qt.UserRole + 2)  # expression
                        ))
                    else:
                        band_items.append((
                            item.data(QtCore.Qt.UserRole),  # original index
                            item.text(),
                            item.checkState()
                        ))
                
                # Sort bands by original index
                band_items.sort(key=lambda x: x[0])
                
                self.band_list.clear()
                
                # Add regular bands first
                for orig_idx, name, check_state in band_items:
                    item = QtWidgets.QListWidgetItem(name)
                    item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
                    item.setCheckState(check_state)
                    item.setData(QtCore.Qt.UserRole, orig_idx)
                    item.setData(QtCore.Qt.UserRole + 1, "band")
                    self.band_list.addItem(item)
                
                # Add expressions after
                for name, display_text, check_state, expr in expr_items:
                    item = QtWidgets.QListWidgetItem(display_text)
                    item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
                    item.setCheckState(check_state)
                    item.setData(QtCore.Qt.UserRole, name)
                    item.setData(QtCore.Qt.UserRole + 1, "expression")
                    item.setData(QtCore.Qt.UserRole + 2, expr)
                    item.setBackground(QtGui.QColor(230, 255, 230))
                    self.band_list.addItem(item)
                
                self._update_preview()

            def _update_preview(self):
                selected = []
                for i in range(self.band_list.count()):
                    item = self.band_list.item(i)
                    if item.checkState() == QtCore.Qt.Checked:
                        item_type = item.data(QtCore.Qt.UserRole + 1)
                        if item_type == "expression":
                            selected.append(f"[{item.data(QtCore.Qt.UserRole)}]")
                        else:
                            selected.append(item.text())
                if selected:
                    self.preview_label.setText(f"Selected features ({len(selected)}): {', '.join(selected)}")
                else:
                    self.preview_label.setText("Selected features (in order): (none)")
                
                # Also update window feature count
                if hasattr(self, 'window_feature_label'):
                    self._update_window_feature_count()

            def get_selected_band_indices(self):
                """Return list of original band indices for regular bands (in order)."""
                result = []
                for i in range(self.band_list.count()):
                    item = self.band_list.item(i)
                    if item.checkState() == QtCore.Qt.Checked:
                        item_type = item.data(QtCore.Qt.UserRole + 1)
                        if item_type == "band":
                            orig_idx = item.data(QtCore.Qt.UserRole)
                            result.append(orig_idx)
                return result

            def get_selected_band_names(self):
                """Return list of band names for regular bands (in order)."""
                result = []
                for i in range(self.band_list.count()):
                    item = self.band_list.item(i)
                    if item.checkState() == QtCore.Qt.Checked:
                        item_type = item.data(QtCore.Qt.UserRole + 1)
                        if item_type == "band":
                            result.append(item.text())
                return result

            def get_selected_expressions(self):
                """Return list of (name, expression) tuples for custom expressions (in order)."""
                result = []
                for i in range(self.band_list.count()):
                    item = self.band_list.item(i)
                    if item.checkState() == QtCore.Qt.Checked:
                        item_type = item.data(QtCore.Qt.UserRole + 1)
                        if item_type == "expression":
                            name = item.data(QtCore.Qt.UserRole)
                            expr = item.data(QtCore.Qt.UserRole + 2)
                            result.append((name, expr))
                return result

            def get_all_feature_names(self):
                """Return list of all feature names in order (bands + expressions)."""
                result = []
                for i in range(self.band_list.count()):
                    item = self.band_list.item(i)
                    if item.checkState() == QtCore.Qt.Checked:
                        item_type = item.data(QtCore.Qt.UserRole + 1)
                        if item_type == "expression":
                            result.append(item.data(QtCore.Qt.UserRole))  # expression name
                        else:
                            result.append(item.text())  # band name
                return result

            def get_window_size(self):
                """Return the selected spatial window size (1, 3, or 5)."""
                return self.window_combo.currentData()

            def _on_window_changed(self, index):
                """Update feature count estimate when window size changes."""
                self._update_window_feature_count()

            def _update_window_feature_count(self):
                """Update the estimated feature count label based on selections and window."""
                n_base_features = len(self.get_all_feature_names())
                window_size = self.get_window_size()
                n_pixels = window_size * window_size
                total_features = n_base_features * n_pixels
                
                if window_size == 1:
                    self.window_feature_label.setText(
                        f"Total features per pixel: {total_features}")
                else:
                    self.window_feature_label.setText(
                        f"Total features per pixel: {n_base_features} bands × {n_pixels} pixels = {total_features}")

            def _update_preview_and_window(self):
                """Update both preview and window feature count."""
                self._update_preview_internal()
                self._update_window_feature_count()

        # Show band selector dialog
        band_selector = _BandSelector(all_band_names, self)
        if band_selector.exec_() != QtWidgets.QDialog.Accepted:
            return

        selected_band_indices = band_selector.get_selected_band_indices()
        selected_band_names = band_selector.get_selected_band_names()
        selected_expressions = band_selector.get_selected_expressions()  # [(name, expr), ...]
        all_feature_names = band_selector.get_all_feature_names()  # Combined ordered list (base names)
        window_size = band_selector.get_window_size()  # 1, 3, or 5

        if not selected_band_indices and not selected_expressions:
            QtWidgets.QMessageBox.warning(self, "No Features Selected",
                                          "You must select at least one band or expression for training.")
            return

        logging.info(f"[train] Selected {len(selected_band_indices)} bands + {len(selected_expressions)} expressions")
        logging.info(f"[train] Band indices: {selected_band_indices}")
        logging.info(f"[train] Window size: {window_size}×{window_size}")
        if selected_expressions:
            logging.info(f"[train] Expressions: {[name for name, _ in selected_expressions]}")

        # ---- Helper function for window feature names ----
        def generate_window_feature_names(base_names, win_size):
            """
            Generate feature names for spatial window.
            For win_size=1: returns base_names unchanged
            For win_size=3: base_name_r-1c-1, base_name_r-1c0, ... base_name_r+1c+1
            Order: row-major (top-left to bottom-right), then by band
            """
            if win_size == 1:
                return list(base_names)
            
            half = win_size // 2
            result = []
            # Iterate positions in row-major order
            for dr in range(-half, half + 1):
                for dc in range(-half, half + 1):
                    suffix = f"_r{dr:+d}c{dc:+d}"  # e.g., _r-1c+1
                    for base_name in base_names:
                        result.append(f"{base_name}{suffix}")
            return result

        # Generate full feature names including window positions
        feature_names_with_window = generate_window_feature_names(all_feature_names, window_size)
        num_features = len(feature_names_with_window)
        
        logging.info(f"[train] Total features: {num_features} ({len(all_feature_names)} base × {window_size*window_size} positions)")

        logging.info(f"[train] Selected bands for training: {selected_band_names} (indices: {selected_band_indices})")

        # ---- 1) sampling: pixels per polygon (per group/file) ----
        samples_ok = False
        while not samples_ok:
            n, ok = QtWidgets.QInputDialog.getInt(
                self, "Sampling", "Pixels per polygon (per file):", 1000, 10, 200000, 100
            )
            if not ok:
                return
            samples_per_poly = int(n)
            samples_ok = samples_per_poly > 0

        # ---- 2) choose models ----
        # detect optional libs
        xgb_avail = False
        lgbm_avail = False
        try:
            from xgboost import XGBClassifier  # type: ignore
            xgb_avail = True
        except Exception:
            XGBClassifier = None  # type: ignore
        try:
            from lightgbm import LGBMClassifier  # type: ignore
            lgbm_avail = True
        except Exception:
            LGBMClassifier = None  # type: ignore

        class _ModelChooser(QtWidgets.QDialog):
            def __init__(self, parent=None):
                super().__init__(parent)
                self.setWindowTitle("Select Models to Train")
                self.resize(360, 360)
                v = QtWidgets.QVBoxLayout(self)
                self.list = QtWidgets.QListWidget()
                self.list.setSelectionMode(QtWidgets.QAbstractItemView.MultiSelection)
                base_names = [
                    "RandomForest", "ExtraTrees", "GradientBoosting",
                    "LogisticRegression", "SVM", "GaussianNB"
                ]
                if xgb_avail: base_names.append("XGBoost")
                if lgbm_avail: base_names.append("LightGBM")
                for name in base_names:
                    self.list.addItem(QtWidgets.QListWidgetItem(name))
                v.addWidget(self.list)
                bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
                v.addWidget(bb)
                bb.accepted.connect(self.accept)
                bb.rejected.connect(self.reject)
            def selected(self):
                return [i.text() for i in self.list.selectedItems()]

        chooser = _ModelChooser(self)
        if chooser.exec_() != QtWidgets.QDialog.Accepted:
            return
        model_names = chooser.selected()
        if not model_names:
            QtWidgets.QMessageBox.information(self, "Cancelled", "No models selected.")
            return

        # n_estimators (default for tree ensembles when no tuning)
        n_estimators, ok = QtWidgets.QInputDialog.getInt(
            self, "Trees", "n_estimators (RF/ExtraTrees/GB, default when no tuning):", 200, 10, 2000, 10
        )
        if not ok:
            return
        n_estimators = int(n_estimators)

        # ---- 3) Ask about hyperparameter optimization ----
        opt_mode, ok = QtWidgets.QInputDialog.getItem(
            self, "Hyperparameter optimization",
            "Optimize model parameters?",
            ["None (fit defaults)", "Faster (RandomizedSearchCV)", "Slower (GridSearchCV)"],
            0, False
        )
        if not ok:
            return
        use_grid = (opt_mode == "Slower (GridSearchCV)")
        use_rand = (opt_mode == "Faster (RandomizedSearchCV)")
        # fixed, sensible defaults (no extra dialogs)
        cv_folds = 5
        rand_iter = 30

        # ---- 3b) Augmentation + normalization options (with live preview) ----
        # Every prior wizard step (bands/expressions/window_size, sampling
        # cap, model choice, n_estimators, optimization) is already committed
        # by this point, so this is the last configuration step before actual
        # sampling begins. Sets self._pending_augmentation_cfg/
        # self._pending_normalization_method, which the dataset-building
        # section below reads (defaulting to "disabled"/"none" if this
        # dialog is ever skipped/unavailable).
        from .ml_augmentation_options_dialog import MLAugmentationOptionsDialog
        aug_dlg = MLAugmentationOptionsDialog(
            entries, self._get_export_image, self._channels_in_export_order, self)
        if aug_dlg.exec_() != QtWidgets.QDialog.Accepted:
            return
        aug_options = aug_dlg.get_options()
        self._pending_augmentation_cfg = aug_options["augmentation"]
        self._pending_normalization_method = aug_options["normalization"]

        # ---- 4) Build feature names from selected bands ----
        # Map band indices to feature names
        def _band_idx_to_feature_name(idx):
            if idx == 0:
                return "red_channel"
            elif idx == 1:
                return "green_channel"
            elif idx == 2:
                return "blue_channel"
            else:
                return f"band_{idx + 1}"

        # Build base feature names list: first bands, then expressions
        # These are the "base" feature names before window expansion
        base_feature_names = [_band_idx_to_feature_name(i) for i in selected_band_indices]
        base_feature_names.extend([name for name, _ in selected_expressions])
        
        # feature_names_with_window was already computed above when window_size was obtained
        # It includes window position suffixes if window_size > 1
        feature_names = feature_names_with_window
        # num_features was already set above
        
        logging.info(f"[train] Base feature names: {base_feature_names}")
        logging.info(f"[train] Feature names for model ({num_features} total, window={window_size}×{window_size})")
        if window_size > 1:
            logging.info(f"[train] First 10 feature names: {feature_names[:10]}...")

        # ---- 5) Build dataset (X,y) by sampling pixels using SELECTED bands ----
        # TWO parallel row collections, not one array + an is_augmented mask:
        # X_rows_report/y_rows_report are PRISTINE -- exactly what this method
        # has always built -- and are the ONLY thing the holdout-metrics
        # train_test_split calls below ever see, in both Add and Replace
        # mode, unconditionally. X_rows_train/y_rows_train are what actually
        # gets .fit()'d; when augmentation is disabled they are literally the
        # SAME list objects as the report collection (aliased just below), so
        # the common case has zero extra memory/CPU cost. A single boolean
        # is_augmented column was considered and rejected: in Replace mode
        # every sampled pixel can legitimately be overwritten, so excluding
        # is_augmented==True rows from the holdout-eligible pool could shrink
        # or exhaust it -- keeping the report collection entirely separate
        # sidesteps that failure mode by construction. See
        # qc/test_ml_augmentation_holdout_purity.py.
        X_rows_report, y_rows_report = [], []
        augmentation_cfg = getattr(self, "_pending_augmentation_cfg", None) or {
            "enabled": False,
            "brightness": {"mode": "none", "tile_size": 64, "mu_jitter": 0.15, "sd_jitter": 0.25},
            "shadow": {"enabled": False, "smoothness": 75},
            "row_policy": "add",
            "n_variants": 1,
        }
        normalization_method = getattr(self, "_pending_normalization_method", None) or "none"
        augmentation_enabled = bool(augmentation_cfg.get("enabled"))
        # Replace mode always emits exactly one row per pixel (see
        # ml_augmentation.assemble_pixel_rows) -- generating more than one
        # candidate variant would just be wasted work, since only the first
        # successful one is ever used.
        n_variants = (max(1, int(augmentation_cfg.get("n_variants", 1)))
                      if augmentation_cfg.get("row_policy") == "add" else 1)

        if augmentation_enabled:
            X_rows_train, y_rows_train = [], []
        else:
            X_rows_train, y_rows_train = X_rows_report, y_rows_report  # same list objects

        dropped_nan = 0
        dropped_missing_band = 0

        progress = QtWidgets.QProgressDialog("Sampling training pixels…", "Cancel", 0, len(entries), self)
        progress.setWindowModality(QtCore.Qt.WindowModal)
        progress.setMinimumDuration(0)

        rng = np.random.default_rng(12345)

        for idx, (group_name, filepath) in enumerate(
                self._remote_prefetched(entries, polygons_by_group), start=1):
            if progress.wasCanceled():
                progress.close()
                return
            progress.setValue(idx)

            # Use cached image if available (from band detection), otherwise load
            if filepath in _image_cache:
                img, _ = _image_cache[filepath]
            else:
                img, _ = self._get_export_image(filepath)

            polydata = polygons_by_group[group_name][filepath]
            if img is None:
                logging.warning(f"[train] Could not load {filepath}")
                self._lose(group_name, filepath, polydata, self._why_no_image(filepath))
                continue
            try:
                _xr, _yr, _xt, _yt, _dn, _dm = self._sample_training_file(
                    group_name, filepath, img, polygons_by_group,
                    selected_band_indices=selected_band_indices,
                    selected_expressions=selected_expressions,
                    window_size=window_size, samples_per_poly=samples_per_poly,
                    num_features=num_features, augmentation_cfg=augmentation_cfg,
                    augmentation_enabled=augmentation_enabled, n_variants=n_variants, rng=rng)
            except Exception as e:
                logging.error("[train] %s of %s", group_name, filepath, exc_info=True)
                self._lose(group_name, filepath, polydata, e)
                continue
            if not _xr:
                self._lose(group_name, filepath, polydata,
                           "an expression cannot be computed from its bands" if _dm else
                           "no pixel with data lies in it" if window_size == 1 else
                           f"no pixel in it has data all around ({window_size} x {window_size})")
            X_rows_report.extend(_xr)
            y_rows_report.extend(_yr)
            if augmentation_enabled:
                # (off: X_rows_train IS X_rows_report -- already extended)
                X_rows_train.extend(_xt)
                y_rows_train.extend(_yt)
            dropped_nan += _dn
            dropped_missing_band += _dm

        progress.reset()
        progress.hide()
        progress.close()
        progress.deleteLater()
        QtWidgets.QApplication.processEvents()

        # Free memory from image cache (no longer needed)
        _image_cache.clear()

        # What it goes on without. A class that lost all its pixels would be missing in the model.
        lost, classes = self._left_out("pixels in the training"), set(y_rows_report)
        if len(classes) < 2:
            QtWidgets.QMessageBox.warning(self, "No Samples", (
                f"Only the class {y_rows_report[0]} has pixels: a model needs two." if classes else
                "No valid training pixels could be collected.") + lost)
            return
        gone = [g for g in selected_groups if g not in classes]
        if gone:
            if QtWidgets.QMessageBox.question(
                    self, "Classes Without Pixels", "No pixels for " + ", ".join(gone[:5])
                    + (f" and {len(gone) - 5} more" if len(gone) > 5 else "") + f".{lost}\n\n"
                    f"Train a model of the other {len(classes)} classes?",
                    QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                    QtWidgets.QMessageBox.No) != QtWidgets.QMessageBox.Yes:
                return
            selected_groups = [g for g in selected_groups if g in classes]

        X_report = np.asarray(X_rows_report, dtype=np.float32)
        y_report = np.asarray(y_rows_report, dtype=object)
        X_train = np.asarray(X_rows_train, dtype=np.float32)
        y_train = np.asarray(y_rows_train, dtype=object)

        # ---- 6b) Feature normalization -- fit on X_train (what's actually
        # .fit()'d, i.e. including Add-mode's augmented rows), apply to both
        # X_train and X_report so holdout metrics reflect the same transform
        # the model actually trains under. Recorded in the bundle so every
        # later predict() call site applies the identical transform (see
        # utils.apply_normalization and its ~6 call sites across
        # project_tab.py/image_editor_dialog.py/this file). ----
        normalization_cfg = fit_normalization(X_train, normalization_method)
        X_train = apply_normalization(X_train, normalization_cfg)
        X_report = apply_normalization(X_report, normalization_cfg)

        # ---- 7) Fit models (+ optional tuning) + write reports ----
        saved = []
        last_saved_bundle = None
        last_saved_path = None
        try:
            from sklearn.ensemble import (
                RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, StackingClassifier
            )
            from sklearn.pipeline import Pipeline
            from sklearn.preprocessing import StandardScaler
            from sklearn.svm import SVC
            from sklearn.linear_model import LogisticRegression
            from sklearn.naive_bayes import GaussianNB
            from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
            from sklearn.metrics import classification_report, confusion_matrix, balanced_accuracy_score
            from sklearn.base import clone
            import sklearn
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Missing scikit-learn",
                                           f"scikit-learn is required:\n{e}")
            return

        # builder for estimators (returns estimator object and a flag whether it's a pipeline)
        def _build_estimator(name: str, skip_internal_scaler: bool = False):
            """skip_internal_scaler: when a bundle-level normalization is
            selected (normalization_method != "none"), LogisticRegression/SVM
            must NOT also apply their own private StandardScaler -- that
            would silently double-standardize those two model types only,
            while every other model type (RandomForest, ExtraTrees, etc.)
            gets exactly the bundle-level transform and nothing else. Bare
            estimator + is_pipeline=False makes _spaces() stop prefixing
            hyperparameter keys with "clf__", which is the only other place
            that flag is consumed."""
            if name == "RandomForest":
                return RandomForestClassifier(n_estimators=n_estimators, n_jobs=-1, random_state=42), False
            if name == "ExtraTrees":
                return ExtraTreesClassifier(n_estimators=n_estimators, n_jobs=-1, random_state=42), False
            if name == "GradientBoosting":
                return GradientBoostingClassifier(n_estimators=n_estimators, random_state=42), False
            if name == "LogisticRegression":
                if skip_internal_scaler:
                    return LogisticRegression(max_iter=1000, n_jobs=None, solver="lbfgs"), False
                est = Pipeline([("scaler", StandardScaler()),
                                ("clf", LogisticRegression(max_iter=1000, n_jobs=None, solver="lbfgs"))])
                return est, True
            if name == "SVM":
                if skip_internal_scaler:
                    return SVC(probability=True), False
                est = Pipeline([("scaler", StandardScaler()),
                                ("clf", SVC(probability=True))])
                return est, True
            if name == "GaussianNB":
                return GaussianNB(), False
            if name == "XGBoost" and xgb_avail:
                # sensible defaults; label-wise mlogloss
                est = XGBClassifier(
                    objective="multi:softprob", eval_metric="mlogloss",
                    tree_method="hist", n_estimators=n_estimators, random_state=42, verbosity=0
                )
                return est, False
            if name == "LightGBM" and lgbm_avail:
                est = LGBMClassifier(
                    n_estimators=n_estimators, random_state=42
                )
                return est, False
            raise ValueError(name)

        # search spaces (grid + distributions)
        from scipy.stats import loguniform
        def _spaces(name: str, is_pipeline: bool):
            p = "clf__" if is_pipeline else ""
            grid, dist = {}, {}
            if name in ("RandomForest", "ExtraTrees"):
                grid = {
                    f"{p}n_estimators": [100, 200, 400],
                    f"{p}max_depth": [None, 10, 20, 40],
                    f"{p}min_samples_split": [2, 5, 10],
                    f"{p}min_samples_leaf": [1, 2, 4],
                    f"{p}max_features": ["sqrt", "log2", None],
                }
                dist = {
                    f"{p}n_estimators": [100, 150, 200, 300, 400, 600],
                    f"{p}max_depth": [None, 8, 12, 20, 32, 48],
                    f"{p}min_samples_split": [2, 3, 5, 7, 10],
                    f"{p}min_samples_leaf": [1, 2, 3, 4],
                    f"{p}max_features": ["sqrt", "log2", None],
                }
            elif name == "GradientBoosting":
                grid = {
                    f"{p}n_estimators": [100, 200, 400],
                    f"{p}learning_rate": [0.05, 0.1, 0.2],
                    f"{p}max_depth": [2, 3, 5],
                    f"{p}subsample": [0.8, 1.0],
                    f"{p}max_features": ["sqrt", "log2", None],
                }
                dist = {
                    f"{p}n_estimators": [100, 150, 200, 300, 400, 600],
                    f"{p}learning_rate": loguniform(1e-3, 3e-1),
                    f"{p}max_depth": [2, 3, 4, 5, 6],
                    f"{p}subsample": [0.7, 0.8, 0.9, 1.0],
                    f"{p}max_features": ["sqrt", "log2", None],
                }
            elif name == "LogisticRegression":
                grid = {
                    f"{p}C": [0.1, 1.0, 3.0, 10.0],
                    f"{p}penalty": ["l2"],
                    f"{p}solver": ["lbfgs"],
                }
                dist = {
                    f"{p}C": loguniform(1e-2, 1e2),
                }
            elif name == "SVM":
                grid = {
                    f"{p}kernel": ["rbf", "linear"],
                    f"{p}C": [0.5, 1.0, 3.0, 10.0],
                    f"{p}gamma": ["scale", "auto"],
                }
                dist = {
                    f"{p}kernel": ["rbf", "linear"],
                    f"{p}C": loguniform(1e-2, 1e2),
                    f"{p}gamma": ["scale", "auto"],
                }
            elif name == "GaussianNB":
                grid = {f"{p}var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6]}
                dist = {f"{p}var_smoothing": loguniform(1e-10, 1e-6)}
            elif name == "XGBoost" and xgb_avail:
                grid = {
                    f"{p}n_estimators": [200, 400, 800],
                    f"{p}max_depth": [3, 5, 7],
                    f"{p}learning_rate": [0.05, 0.1, 0.2],
                    f"{p}subsample": [0.7, 0.9, 1.0],
                    f"{p}colsample_bytree": [0.7, 0.9, 1.0],
                }
                dist = {
                    f"{p}n_estimators": [200, 300, 400, 600, 800],
                    f"{p}max_depth": [2, 3, 4, 5, 6, 7, 8],
                    f"{p}learning_rate": loguniform(1e-3, 3e-1),
                    f"{p}subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
                    f"{p}colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
                }
            elif name == "LightGBM" and lgbm_avail:
                grid = {
                    f"{p}n_estimators": [200, 400, 800],
                    f"{p}num_leaves": [31, 63, 127],
                    f"{p}max_depth": [-1, 10, 20, 40],
                    f"{p}learning_rate": [0.05, 0.1, 0.2],
                    f"{p}subsample": [0.7, 0.9, 1.0],
                    f"{p}colsample_bytree": [0.7, 0.9, 1.0],
                }
                dist = {
                    f"{p}n_estimators": [200, 300, 400, 600, 800],
                    f"{p}num_leaves": [31, 63, 127, 255],
                    f"{p}max_depth": [-1, 8, 12, 20, 32, 48],
                    f"{p}learning_rate": loguniform(1e-3, 3e-1),
                    f"{p}subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
                    f"{p}colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
                }
            return grid, dist

        out_dir = os.path.join(self.project_folder or "", "Machine_learning_models")
        try:
            os.makedirs(out_dir, exist_ok=True)
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Cannot Create Folder",
                                           f"Failed to create:\n{out_dir}\n\n{e}")
            return

        # optional: channel friendly names
        def _try_get_channel_names():
            try:
                get_names = getattr(self.parent_tab, "channel_names_for_filepath", None)
                if callable(get_names) and entries:
                    return get_names(entries[0][1])
            except Exception:
                pass
            return None

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        # Class identity/stratification feasibility is judged from the
        # REPORT set (y_report), not y_train -- augmentation can inflate a
        # class's row count without changing which classes exist or whether
        # the ORIGINAL sampling gave each of them enough distinct pixels to
        # stratify a holdout split from.
        labels_sorted = sorted(list(set(map(str, y_report))))

        # can we stratify? (>=2 samples per class)
        can_holdout = True
        try:
            _, counts = np.unique(y_report, return_counts=True)
            if np.any(counts < 2) or len(labels_sorted) < 2:
                can_holdout = False
        except Exception:
            can_holdout = False

        # storage to potentially build a stack later
        tuned_models_for_stack = []   # list of (safe_name, tuned_estimator)
        tuned_meta_info = {}          # name -> dict(meta about tuning for txt/stack)

        # Add dedicated Model Training Progress Dialog during fitting
        train_progress = QtWidgets.QProgressDialog("Training models…", "Cancel", 0, max(1, len(model_names)), self)
        train_progress.setWindowModality(QtCore.Qt.WindowModal)
        train_progress.setAutoClose(False)
        train_progress.setAutoReset(False)

        # ==== loop over selected models ====
        for m_idx, name in enumerate(model_names):
            if train_progress.wasCanceled():
                break
            train_progress.setValue(m_idx)
            train_progress.setLabelText(f"Training {name} ({m_idx + 1}/{len(model_names)})...")
            QtWidgets.QApplication.processEvents()
            try:
                est, is_pipe = _build_estimator(name, skip_internal_scaler=(normalization_method != "none"))
                grid, dist = _spaces(name, is_pipe)

                optimization = "None"
                best_params = {}
                best_cv_score = None
                tried = 0

                estimator_for_eval = est

                if use_grid and grid:
                    try:
                        search = GridSearchCV(
                            est, param_grid=grid, cv=cv_folds, n_jobs=-1,
                            scoring="balanced_accuracy", refit=True, verbose=0
                        )
                        search.fit(X_train, y_train)
                        estimator_for_eval = search.best_estimator_
                        best_params = dict(search.best_params_)
                        best_cv_score = float(search.best_score_)
                        tried = len(search.cv_results_.get("params", []))
                        optimization = "GridSearchCV"
                    except Exception as e:
                        logging.warning(f"[train] GridSearchCV failed for {name}: {e}")

                elif use_rand and dist:
                    try:
                        search = RandomizedSearchCV(
                            est, param_distributions=dist, n_iter=rand_iter, cv=cv_folds, n_jobs=-1,
                            scoring="balanced_accuracy", random_state=42, refit=True, verbose=0
                        )
                        search.fit(X_train, y_train)
                        estimator_for_eval = search.best_estimator_
                        best_params = dict(search.best_params_)
                        best_cv_score = float(search.best_score_)
                        tried = len(search.cv_results_.get("params", []))
                        optimization = "RandomizedSearchCV"
                    except Exception as e:
                        logging.warning(f"[train] RandomizedSearchCV failed for {name}: {e}")

                # If no tuning happened (or failed), just fit defaults for evaluation and saving
                if optimization == "None":
                    estimator_for_eval.fit(X_train, y_train)

                # ---- holdout metrics for the report -- ALWAYS the pristine
                # report split, never touched by augmentation, regardless of
                # what final_model below is actually trained on ----
                acc = None; bacc = None; report = "N/A"; cm = None
                if can_holdout:
                    try:
                        X_tr, X_te, y_tr, y_te = train_test_split(
                            X_report, y_report, test_size=0.20, random_state=42, stratify=y_report
                        )
                        clf_eval = clone(estimator_for_eval)
                        clf_eval.fit(X_tr, y_tr)
                        y_pred = clf_eval.predict(X_te)
                        cm = confusion_matrix(y_te, y_pred, labels=labels_sorted)
                        acc = float((y_pred == y_te).mean())
                        bacc = float(balanced_accuracy_score(y_te, y_pred))
                        report = classification_report(
                            y_te, y_pred, labels=labels_sorted, zero_division=0
                        )
                    except Exception as e:
                        logging.warning(f"[train] Holdout metrics skipped for {name}: {e}")

                # ---- final model on ALL (training-partition) data, already
                # tuned if optimization ran -- includes Add-mode's augmented
                # rows, since X_train/y_train is what's actually shipped ----
                final_model = estimator_for_eval
                final_model.fit(X_train, y_train)

                bundle = {
                    "model": final_model,
                    "feature_names": list(feature_names),
                    "label_names": labels_sorted,
                    "band_indices": list(selected_band_indices),  # Store which bands were used (in order)
                    "expressions": [(name, expr) for name, expr in selected_expressions],  # Store custom expressions
                    "window_size": window_size,  # Spatial context window (1, 3, or 5)
                    "base_feature_names": list(base_feature_names),  # Feature names without window suffix
                    "normalization": normalization_cfg,  # {"method": "none"|"l2"|"zscore", "mean", "scale"} --
                                                          # see utils.fit_normalization/apply_normalization;
                                                          # every predict() call site must apply this same transform.
                    "meta": {
                        "created": ts,
                        "notes": f"Trained in CanoPie ML Manager from groups: {', '.join(selected_groups)}",
                        "sklearn_version": getattr(sklearn, "__version__", "unknown"),
                        "n_samples": int(X_train.shape[0]),
                        "n_features": int(len(feature_names)),
                        "optimization": optimization,
                        "best_cv_score": best_cv_score,
                        "best_params": best_params,
                        "cv_folds": cv_folds if optimization != "None" else None,
                        "tried_candidates": tried if optimization != "None" else None,
                        "band_selection": list(selected_band_indices),  # Also in meta for reports
                        "n_expressions": len(selected_expressions),  # Number of custom expressions
                        "window_size": window_size,  # Also in meta for reports
                        "augmentation": {
                            "enabled": augmentation_enabled,
                            "brightness": dict(augmentation_cfg.get("brightness") or {}),
                            "shadow": dict(augmentation_cfg.get("shadow") or {}),
                            "row_policy": augmentation_cfg.get("row_policy", "add"),
                            "n_variants": n_variants,
                            "n_original_rows": int(X_report.shape[0]),
                            "n_augmented_rows": int(X_train.shape[0]) - int(X_report.shape[0]),
                        },
                    }
                }

                fname = f"{name}_{ts}_classes{len(labels_sorted)}_feat{len(feature_names)}.pkl"
                fpath = os.path.join(out_dir, fname)
                with open(fpath, "wb") as f:
                    pickle.dump(bundle, f)
                saved.append(fpath)
                last_saved_bundle = bundle
                last_saved_path = fpath

                # record for potential stacking
                safe_name = name.lower().replace(" ", "")
                tuned_models_for_stack.append((safe_name, clone(final_model)))  # clone => clean fit inside Stacking
                tuned_meta_info[name] = {
                    "optimization": optimization,
                    "best_cv_score": best_cv_score,
                    "best_params": best_params,
                }

                # ---- sidecar TXT ----
                channel_names = _try_get_channel_names()
                # y_train (not y_report) so the reported distribution matches
                # what the saved model was actually fit on, including any
                # Add-mode augmented rows.
                _, cls_counts = np.unique(y_train, return_counts=True)
                dist_lines = [f"  {lab}: {cnt}" for lab, cnt in zip(labels_sorted, cls_counts)]
                txt_path = os.path.splitext(fpath)[0] + ".txt"
                with open(txt_path, "w", encoding="utf-8") as rf:
                    rf.write(f"Model: {name}\n")
                    rf.write(f"Saved: {fpath}\n")
                    rf.write(f"Created: {ts}\n")
                    rf.write(f"scikit-learn: {getattr(sklearn, '__version__', 'unknown')}\n\n")

                    rf.write(f"Classes (order used below): {labels_sorted}\n")
                    rf.write("Class distribution (all samples):\n")
                    rf.write("\n".join(dist_lines) + "\n\n")

                    rf.write("Selected bands for training (in order):\n")
                    for i, (bi, fnm) in enumerate(zip(selected_band_indices, feature_names[:len(selected_band_indices)]), 1):
                        rf.write(f"  {i:02d}. Band index {bi} -> {fnm}\n")
                    rf.write("\n")

                    # Write expression info if any
                    if selected_expressions:
                        rf.write("Custom band expressions used:\n")
                        for expr_name, expr_str in selected_expressions:
                            rf.write(f"  {expr_name}: {expr_str}\n")
                        rf.write("\n")

                    # Write spatial window info
                    rf.write(f"Spatial window: {window_size}×{window_size}")
                    if window_size > 1:
                        rf.write(f" ({window_size * window_size} pixels per sample)")
                    rf.write("\n\n")

                    rf.write("Feature names in order:\n")
                    for i, fnm in enumerate(feature_names, 1):
                        rf.write(f"  {i:02d}. {fnm}\n")
                    if channel_names:
                        rf.write("\nDetected channel names for example file:\n")
                        for i, nm in enumerate(channel_names, 1):
                            rf.write(f"  ch{i}: {nm}\n")
                    rf.write("\n")

                    # tuning info
                    rf.write(f"Optimization: {optimization}\n")
                    if optimization != "None":
                        rf.write(f"  CV folds: {cv_folds}\n")
                        rf.write(f"  Candidates tried: {tried}\n")
                        if best_cv_score is not None:
                            rf.write(f"  Best CV balanced accuracy: {best_cv_score:.6f}\n")
                        rf.write("  Best params:\n")
                        for k, v in (best_params or {}).items():
                            rf.write(f"    {k}: {v}\n")
                        rf.write("\n")

                    if acc is not None:
                        rf.write("Holdout (20%) evaluation:\n")
                        rf.write(f"  Accuracy: {acc:.4f}\n")
                        rf.write(f"  Balanced Accuracy: {bacc:.4f}\n\n")
                        rf.write("Classification report:\n")
                        rf.write(report + "\n")
                        if cm is not None:
                            rf.write("Confusion matrix (rows=true, cols=pred; label order shown above):\n")
                            for row in cm:
                                rf.write("  " + " ".join(f"{int(x):5d}" for x in row) + "\n")
                    else:
                        rf.write("Holdout evaluation: not computed (insufficient per-class samples).\n")

                    # feature importances when available
                    try:
                        importances = getattr(final_model, "feature_importances_", None)
                        if importances is not None:
                            rf.write("\nFeature importances:\n")
                            for fn, im in sorted(zip(feature_names, importances), key=lambda t: -t[1]):
                                rf.write(f"  {fn:>12s} : {im:.6f}\n")
                    except Exception:
                        pass

            except Exception as e:
                logging.exception(f"Training {name} failed")
                QtWidgets.QMessageBox.critical(self, "Training Failed",
                                               f"{name} failed:\n{e}")
                # keep going for other models

        train_progress.reset()
        train_progress.hide()
        train_progress.close()
        train_progress.deleteLater()
        QtWidgets.QApplication.processEvents()

        # ==== Optional: Stacking ====
        stacked_saved = None
        if len(tuned_models_for_stack) >= 2:
            reply = QtWidgets.QMessageBox.question(
                self, "Stack selected models?",
                "You selected multiple models.\n\n"
                "Do you want to build a stacked ensemble (StackingClassifier) that combines them and save it as one model?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No
            )
            if reply == QtWidgets.QMessageBox.Yes:
                try:
                    # meta-learner
                    meta = LogisticRegression(max_iter=1000, solver="lbfgs")
                    # StackingClassifier clones incoming estimators => tuned params preserved, refit inside stack
                    stack = StackingClassifier(
                        estimators=tuned_models_for_stack,
                        final_estimator=meta,
                        stack_method="auto",
                        passthrough=False,
                        cv=cv_folds,
                    )

                    # evaluate (optional holdout)
                    acc = None; bacc = None; report = "N/A"; cm = None
                    if can_holdout:
                        try:
                            from sklearn.model_selection import train_test_split
                            X_tr, X_te, y_tr, y_te = train_test_split(
                                X_report, y_report, test_size=0.20, random_state=42, stratify=y_report
                            )
                            stack_eval = clone(stack)
                            stack_eval.fit(X_tr, y_tr)
                            y_pred = stack_eval.predict(X_te)
                            from sklearn.metrics import classification_report, confusion_matrix, balanced_accuracy_score
                            cm = confusion_matrix(y_te, y_pred, labels=labels_sorted)
                            acc = float((y_pred == y_te).mean())
                            bacc = float(balanced_accuracy_score(y_te, y_pred))
                            report = classification_report(
                                y_te, y_pred, labels=labels_sorted, zero_division=0
                            )
                        except Exception as e:
                            logging.warning(f"[train] Holdout metrics skipped for Stacked: {e}")

                    # fit on the training partition (includes Add-mode's augmented rows)
                    stack.fit(X_train, y_train)

                    # save stacked bundle
                    base_list = [{"name": name, **tuned_meta_info.get(name, {})} for name, _ in
                                 [(n.upper() if n.islower() else n, est) for (n, est) in tuned_models_for_stack]]

                    stack_bundle = {
                        "model": stack,
                        "feature_names": list(feature_names),
                        "label_names": labels_sorted,
                        "band_indices": list(selected_band_indices),  # Store which bands were used (in order)
                        "expressions": [(name, expr) for name, expr in selected_expressions],  # Store custom expressions
                        "window_size": window_size,  # Spatial context window (1, 3, or 5)
                        "base_feature_names": list(base_feature_names),  # Feature names without window suffix
                        "normalization": normalization_cfg,  # same fitted transform as the per-model bundles above --
                                                              # reuses X_train/X_report, so it applies verbatim here too.
                        "meta": {
                            "created": ts,
                            "notes": f"STACKED model from: {', '.join([n for (n, _) in tuned_models_for_stack])}",
                            "sklearn_version": getattr(sklearn, "__version__", "unknown"),
                            "n_samples": int(X_train.shape[0]),
                            "n_features": int(len(feature_names)),
                            "stacking": True,
                            "cv_folds": cv_folds,
                            "base_models": base_list,
                            "final_estimator": "LogisticRegression(max_iter=1000, solver='lbfgs')",
                            "band_selection": list(selected_band_indices),  # Also in meta for reports
                            "n_expressions": len(selected_expressions),  # Number of custom expressions
                            "window_size": window_size,  # Also in meta for reports
                            "augmentation": {
                                "enabled": augmentation_enabled,
                                "brightness": dict(augmentation_cfg.get("brightness") or {}),
                                "shadow": dict(augmentation_cfg.get("shadow") or {}),
                                "row_policy": augmentation_cfg.get("row_policy", "add"),
                                "n_variants": n_variants,
                                "n_original_rows": int(X_report.shape[0]),
                                "n_augmented_rows": int(X_train.shape[0]) - int(X_report.shape[0]),
                            },
                        }
                    }

                    fname = f"Stacked_{'+'.join([n for (n, _) in tuned_models_for_stack])}_{ts}_classes{len(labels_sorted)}_feat{len(feature_names)}.pkl"
                    # sanitize filename (avoid overly long/special chars)
                    fname = fname.replace('/', '-').replace('\\', '-')
                    fpath = os.path.join(out_dir, fname)
                    with open(fpath, "wb") as f:
                        pickle.dump(stack_bundle, f)
                    stacked_saved = fpath
                    saved.append(fpath)
                    last_saved_bundle = stack_bundle
                    last_saved_path = fpath

                    # sidecar TXT for stacked
                    channel_names = _try_get_channel_names()
                    _, cls_counts = np.unique(y_train, return_counts=True)
                    dist_lines = [f"  {lab}: {cnt}" for lab, cnt in zip(labels_sorted, cls_counts)]
                    txt_path = os.path.splitext(fpath)[0] + ".txt"
                    with open(txt_path, "w", encoding="utf-8") as rf:
                        rf.write("Model: STACKED (StackingClassifier)\n")
                        rf.write(f"Saved: {fpath}\n")
                        rf.write(f"Created: {ts}\n")
                        rf.write(f"scikit-learn: {getattr(sklearn, '__version__', 'unknown')}\n\n")

                        rf.write("Base models (with tuning summary):\n")
                        for (safe_name, _) in tuned_models_for_stack:
                            disp = safe_name  # already safe lower-case name
                            meta_i = tuned_meta_info.get(disp.capitalize(), None) or tuned_meta_info.get(disp, {})
                            rf.write(f"  - {disp}\n")
                            opt = meta_i.get("optimization", "None")
                            rf.write(f"      optimization: {opt}\n")
                            if meta_i.get("best_cv_score") is not None:
                                rf.write(f"      best_cv_bal_acc: {meta_i['best_cv_score']:.6f}\n")
                            bp = meta_i.get("best_params") or {}
                            if bp:
                                rf.write("      best_params:\n")
                                for k, v in bp.items():
                                    rf.write(f"        {k}: {v}\n")
                        rf.write(f"\nFinal estimator: LogisticRegression(max_iter=1000, solver='lbfgs')\n\n")

                        rf.write(f"Classes (order used below): {labels_sorted}\n")
                        rf.write("Class distribution (all samples):\n")
                        rf.write("\n".join(dist_lines) + "\n\n")

                        # Write expression info if any
                        if selected_expressions:
                            rf.write("Custom band expressions used:\n")
                            for expr_name, expr_str in selected_expressions:
                                rf.write(f"  {expr_name}: {expr_str}\n")
                            rf.write("\n")

                        # Write spatial window info
                        rf.write(f"Spatial window: {window_size}×{window_size}")
                        if window_size > 1:
                            rf.write(f" ({window_size * window_size} pixels per sample)")
                        rf.write("\n\n")

                        rf.write("Feature names in order:\n")
                        for i, fnm in enumerate(feature_names, 1):
                            rf.write(f"  {i:02d}. {fnm}\n")
                        if channel_names:
                            rf.write("\nDetected channel names for example file:\n")
                            for i, nm in enumerate(channel_names, 1):
                                rf.write(f"  ch{i}: {nm}\n")
                        rf.write("\n")

                        if acc is not None:
                            rf.write("Holdout (20%) evaluation:\n")
                            rf.write(f"  Accuracy: {acc:.4f}\n")
                            rf.write(f"  Balanced Accuracy: {bacc:.4f}\n\n")
                            rf.write("Classification report:\n")
                            rf.write(report + "\n")
                            if cm is not None:
                                rf.write("Confusion matrix (rows=true, cols=pred; label order shown above):\n")
                                for row in cm:
                                    rf.write("  " + " ".join(f"{int(x):5d}" for x in row) + "\n")
                        else:
                            rf.write("Holdout evaluation: not computed (insufficient per-class samples).\n")

                except Exception as e:
                    logging.exception("Stacked model training failed")
                    QtWidgets.QMessageBox.critical(self, "Stacking Failed", f"Could not build stacked model:\n{e}")

        if not saved:
            QtWidgets.QMessageBox.warning(self, "No Models Saved",
                                          "Training did not produce any saved models.")
            return

        # ---- 7.99) Make the newly trained model immediately available program-wide ----
        # This ensures ImageEditorDialog/ProjectTab/ML exports can append the sklearn label band
        # and produce pixel values consistent with what the user sees after classification.
        try:
            if isinstance(last_saved_bundle, dict) and 'model' in last_saved_bundle:
                # cache in ML manager too (handy for debugging / future UI)
                try:
                    self.last_trained_model_bundle = last_saved_bundle
                    self.last_trained_model_path = last_saved_path
                except Exception:
                    pass
                pt = getattr(self, 'parent_tab', None)
                if pt is not None:
                    try:
                        setattr(pt, 'random_forest_model', last_saved_bundle)
                    except Exception:
                        pass
                    try:
                        setattr(type(pt), 'shared_random_forest_model', last_saved_bundle)
                    except Exception:
                        pass
        except Exception:
            pass

        msg = "Saved model bundle(s):\n\n" + "\n".join(saved)
        if stacked_saved:
            msg += "\n\n(Stacked ensemble included.)"
        if dropped_nan or dropped_missing_band:
            skip_total = dropped_nan + dropped_missing_band
            msg += f"\n\nNote: {skip_total} sampled pixels were skipped"
            details = []
            if dropped_nan:
                details.append(f"{dropped_nan} NaN/Inf")
            if dropped_missing_band:
                details.append(f"{dropped_missing_band} missing bands")
            if details:
                msg += f" ({', '.join(details)})."
        self._tell("Training Complete", msg, lost)

    def _rotate_any_channels(self, img, rot):
        """Rotate 2D or HxWxC arrays; supports C > 4 using NumPy."""
        import numpy as np, cv2
        if rot not in (90, 180, 270):
            return img
        if img.ndim == 2 or (img.ndim == 3 and img.shape[2] <= 4):
            if rot == 90:  return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            if rot == 180: return cv2.rotate(img, cv2.ROTATE_180)
            return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        # C > 4 → per-channel via rot90 (CCW): 90° CW == 3×CCW
        k = {90: 3, 180: 2, 270: 1}[rot]
        return np.stack([np.rot90(img[:, :, i], k=k) for i in range(img.shape[2])], axis=2)

    def _resize_any_channels(self, img, new_w, new_h, interpolation):
        """Resize 2D or HxWxC arrays; supports C > 4 via per-channel loop."""
        import numpy as np, cv2
        if img.ndim == 2:
            return cv2.resize(img, (new_w, new_h), interpolation=interpolation)
        C = img.shape[2]
        if C <= 4:
            return cv2.resize(img, (new_w, new_h), interpolation=interpolation)
        chans = [cv2.resize(img[:, :, i], (new_w, new_h), interpolation=interpolation) for i in range(C)]
        return np.stack(chans, axis=2)

    def _ensure_hwc(self, arr, axes=None):
        """Return 2D or HxWxC. Accepts (bands,H,W) and (pages,H,W[,samples]) stacks.

        Delegates to raster_reader.ensure_hwc so ML export and CSV export cannot
        disagree about band order. Pass `axes` for TIFF-sourced arrays.
        """
        import numpy as np
        from .raster_reader import ensure_hwc

        if arr is None:
            return None
        a = np.asarray(arr)
        if a.ndim == 2:
            return a
        return ensure_hwc(a, axes=axes)


    def _ax_candidates(self, filepath):
        import os, re

        cand = []

        # 1) Prefer ProjectTab's own resolver (exactly what the viewer uses)
        pt = getattr(self, "parent_tab", None)
        _ax_path_for = getattr(pt, "_ax_path_for", None)
        if callable(_ax_path_for):
            try:
                p = _ax_path_for(filepath)
                if p:
                    cand.append(p)
            except Exception:
                pass

        # 2) Robust fallbacks (mirror viewer's naming and simple base.ax)
        base_ax_regex = re.sub(
            r"\.(tif|tiff|bmp|png|jpg|jpeg)($|\.|_)",
            r".ax\2",
            os.path.basename(str(filepath)),
            flags=re.I,
        )
        if self.project_folder:
            cand.append(os.path.join(self.project_folder, base_ax_regex))
            cand.append(os.path.join(self.project_folder, os.path.splitext(os.path.basename(filepath))[0] + ".ax"))
        cand.append(os.path.join(os.path.dirname(filepath), base_ax_regex))
        cand.append(os.path.join(os.path.dirname(filepath), os.path.splitext(os.path.basename(filepath))[0] + ".ax"))

        # Keep order; _load_ax_mods will check existence
        return cand

    def _load_ax_mods(self, filepath):
        """Load first .ax found (viewer path first, then project folder, then alongside image)."""
        import os, json, logging
        for mf in self._ax_candidates(filepath):
            try:
                if mf and os.path.exists(mf):
                    with open(mf, "r", encoding="utf-8") as f:
                        return json.load(f) or {}
            except Exception as e:
                logging.error(f"Failed to read AX {mf}: {e}")
        return {}


        def _load_ax_mods(self, filepath):
            """Load first .ax found (viewer path first, then project folder, then alongside image)."""
            import os, json, logging
            for mf in self._ax_candidates(filepath):
                try:
                    if mf and os.path.exists(mf):
                        with open(mf, "r", encoding="utf-8") as f:
                            return json.load(f) or {}
                except Exception as e:
                    logging.error(f"Failed to read AX {mf}: {e}")
            return {}


    def _eval_band_expression(self, img_float, expr):
        """
        Tolerant eval for export:
          - If expr references unknown names or bands > available, return None (caller skips appending).
          - Silences numpy warnings; returns float32 2D when ok.
          - PRESERVES NaNs/Infs so downstream stats/CSV can reflect missing data.
        """
        import numpy as np, logging, re
        if not expr:
            return None

        x = img_float.astype(np.float32, copy=False)  # keep NaNs; no nan_to_num here
        C = 1 if x.ndim == 2 else (x.shape[2] if x.ndim == 3 else 0)
        if C == 0:
            return None

        mapping = {'b1': x} if x.ndim == 2 else {f"b{i+1}": x[:, :, i] for i in range(C)}

        code = compile(expr, "<expr>", "eval")
        for name in code.co_names:
            if name not in mapping:
                logging.warning("Illegal name '%s' in band expr '%s' (export); skipping index.", name, expr)
                return None

        req = sorted({int(b) for b in re.findall(r'b(\d+)', expr)})
        if any(b > C for b in req):
            logging.warning("Expr '%s' requests b%d but only %d band(s) available; skipping index.",
                            expr, max(req), C)
            return None

        with np.errstate(divide='ignore', invalid='ignore', over='ignore', under='ignore'):
            res = eval(code, {"__builtins__": {}}, mapping)

        if not isinstance(res, np.ndarray):
            try:
                r = float(res)
            except Exception:
                r = float('nan')
            return np.full(x.shape[:2], r, dtype=np.float32)

        if res.ndim == 3:
            res = np.mean(res.astype(np.float32, copy=False), axis=2)
        return res.astype(np.float32, copy=False)  # keep NaNs; no nan_to_num

    def _apply_ax_to_raw(self, raw_img, ax, force_hist=True, src_channel_order=None):
        """
        Order-agnostic, stack-safe replay of scientific steps:

          • Honors optional ax["op_order"] = ["crop","rotate","resize","band_expression"] (any permutation)
          • Inserts (or repositions) a single 'hist' stage *after crop* when ax has 'hist_match'.
          • Supports BOTH percent resize (scale/width/height) and absolute-pixel resize (px_w/px_h)
          • If the crop rect was saved in a different basis than the order user runs now,
            the rect is remapped so pixels/coords stay consistent.
          • For >4ch stacks, resize/rotate are applied per-channel where needed.

        `src_channel_order` ("bgr"/"rgb") is the order `raw_img`'s first three
        channels are actually in; it is the SINGLE authority for what `b1`
        means in the band expression and the NoData expressions replayed here.
        When omitted it falls back to `_current_channel_order()`, which reads
        the provenance `_load_raw_image` / ProjectTab._get_export_image
        recorded.

        Returns (float32 image in HxWxC, C)
        """
        import numpy as np, cv2, logging

        if raw_img is None:
            return None, 0

        # Channel-order provenance for this replay. Everything below that has
        # to decide "which array index is b1" reads THIS, never the channel
        # count (see the "CANONICAL BAND ORDER" block in utils.py).
        _src_order = str(src_channel_order or self._current_channel_order() or "bgr").lower()
        _src_is_bgr = _is_bgr_channel_order(_src_order)

        # ---- helpers ----
        def _dims_after_rot(w, h, deg):
            return (h, w) if (deg % 360) in (90, 270) else (w, h)

        def _rect_after_rot(rect, src_w, src_h, deg):
            x = int(rect.get("x", 0)); y = int(rect.get("y", 0))
            w = int(rect.get("width", 0)); h = int(rect.get("height", 0))
            d = int(deg) % 360
            if d == 0:
                return {"x": x, "y": y, "width": w, "height": h}
            if d == 90:   # CW
                nx = src_h - (y + h); ny = x
                return {"x": nx, "y": ny, "width": h, "height": w}
            if d == 180:
                nx = src_w - (x + w); ny = src_h - (y + h)
                return {"x": nx, "y": ny, "width": w, "height": h}
            if d == 270:  # CW
                nx = y; ny = src_w - (x + w)
                return {"x": nx, "y": ny, "width": h, "height": w}
            return {"x": x, "y": y, "width": w, "height": h}

        def _scale_rect(rect, ref_w, ref_h, to_w, to_h):
            sx = float(to_w) / float(max(1, ref_w))
            sy = float(to_h) / float(max(1, ref_h))
            x = int(round(int(rect.get("x", 0)) * sx))
            y = int(round(int(rect.get("y", 0)) * sy))
            w = int(round(int(rect.get("width", 0)) * sx))
            h = int(round(int(rect.get("height", 0)) * sy))
            x = max(0, min(x, max(0, to_w - 1)))
            y = max(0, min(y, max(0, to_h - 1)))
            if x + w > to_w: w = max(0, to_w - x)
            if y + h > to_h: h = max(0, to_h - y)
            return {"x": x, "y": y, "width": w, "height": h}

        def _infer_crop_basis(ax_dict, raw_w, raw_h, rot_deg):
            ref = (ax_dict or {}).get("crop_rect_ref_size") or {}
            try:
                rw = int(ref.get("w") or 0); rh = int(ref.get("h") or 0)
            except Exception:
                rw = rh = 0
            aw, ah = _dims_after_rot(raw_w, raw_h, rot_deg)
            return "after_rotate" if (rw and rh and (rw, rh) == (aw, ah)) else "pre_rotate"

        def _rotate_any_channels(img, rot):
            if rot not in (90, 180, 270):
                return img
            if img.ndim == 2 or (img.ndim == 3 and img.shape[2] <= 4):
                if rot == 90:  return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
                if rot == 180: return cv2.rotate(img, cv2.ROTATE_180)
                return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
            k = {90: 3, 180: 2, 270: 1}[rot]  # rot90 is CCW: 90° CW == 3×CCW
            return np.stack([np.rot90(img[:, :, i], k=k) for i in range(img.shape[2])], axis=2)

        def _resize_any_channels(img, new_w, new_h, interpolation):
            if img.ndim == 2 or (img.ndim == 3 and img.shape[2] <= 4):
                return cv2.resize(img, (new_w, new_h), interpolation=interpolation)
            chans = [cv2.resize(img[:, :, i], (new_w, new_h), interpolation=interpolation) for i in range(img.shape[2])]
            return np.stack(chans, axis=2)

        # Prefer the local scientific matcher (float-preserving); fallback to parent if needed
        def _apply_hist_local(img, mods, nodata_vals=None, poly_points_list=None, poly_enabled=False):
            """
            Apply histogram matching using the ONE canonical implementation.

            This used to try `self._apply_hist_match(img, mods, FAST, MAX_SAMPLES, ...)`
            first. That signature never existed — the local method only took
            (img, mods) — so every attempt raised TypeError and the chain bottomed out
            at a two-argument call that SILENTLY DISCARDED nodata_values and the mask
            polygon, and ran a different (argsort-rank) CDF algorithm than the rest of
            the app. Any time this path executed, NoData pixels were folded into the
            statistics and overwritten.

            Now we call ProjectTab._apply_hist_match — the same function used by the
            viewer, the editor and the CSV export — with the full argument set.
            """
            parent = getattr(self, "parent_tab", None) or getattr(self, "parent", lambda: None)()
            fn = getattr(parent, "_apply_hist_match", None) if parent is not None else None
            if fn is None:
                try:
                    from .project_tab import ProjectTab as _PT
                    fn = _PT._apply_hist_match
                except Exception:
                    fn = None
            if fn is None:
                logging.warning("Histogram matching not applied (canonical implementation unavailable).")
                return img
            # Histogram matching pairs reference bands POSITIONALLY, so the
            # canonical routine needs to know which order THESE pixels are in.
            # Without it, a reference measured on cv2-loaded BGR pixels applied
            # to an RGB-ordered stack trains the model on Red/Blue-transposed
            # features -- silently, and differently from what the CSV export and
            # the viewer would show for the same .ax.
            _src_order = str(_chan_attr(_chan_attr(self, "parent_tab"),
                                        "_last_export_channel_order") or "").lower()
            try:
                return fn(img, mods,
                          nodata_values=nodata_vals,
                          mask_polygon_points=poly_points_list,
                          mask_polygon_enabled=poly_enabled,
                          src_channel_order=(_src_order or None))
            except TypeError:
                # Older signature without src_channel_order.
                return fn(img, mods,
                          nodata_values=nodata_vals,
                          mask_polygon_points=poly_points_list,
                          mask_polygon_enabled=poly_enabled)
            except Exception as e:
                logging.warning(f"Histogram matching failed: {e}")
                return img


        # ---- start from HWC ----
        img = self._ensure_hwc(raw_img)

        # AX params
        try: rot = int(ax.get("rotate", 0)) % 360
        except Exception: rot = 0
        crop_rect = ax.get("crop_rect") or None
        crop_ref  = ax.get("crop_rect_ref_size") or None
        resize    = ax.get("resize") or None
        expr      = (ax.get("band_expression") or "").strip()
        hist_cfg  = (ax.get("hist_match") or None)
        nodata_values = []
        if ax.get("nodata_enabled", True):
            nodata_values = list(ax.get("nodata_values", []) or [])
            if nodata_values:
                logging.info(f"[_apply_ax_modifications] Using nodata_values={nodata_values}")

        # Mask polygon - names-based lookup
        mask_polygon_cfg = ax.get("mask_polygon", {}) or {}
        mask_polygon_enabled = bool(mask_polygon_cfg.get("enabled", False)) if isinstance(mask_polygon_cfg, dict) else False
        mask_polygon_names = mask_polygon_cfg.get("names", []) if isinstance(mask_polygon_cfg, dict) else []
        # Legacy: support old single-name format
        if not mask_polygon_names and mask_polygon_cfg.get("name"):
            mask_polygon_names = [mask_polygon_cfg.get("name")]
        # Legacy: support old points format
        mask_polygon_points_list = []
        legacy_points = mask_polygon_cfg.get("points", []) if isinstance(mask_polygon_cfg, dict) else []
        if legacy_points and len(legacy_points) >= 3:
            mask_polygon_points_list.append(legacy_points)

        # ---- parse enabled flags (default True for backward compatibility) ----
        rotate_enabled = ax.get("rotate_enabled", True)
        crop_enabled = ax.get("crop_enabled", True)
        hist_enabled = ax.get("hist_enabled", True)
        resize_enabled = ax.get("resize_enabled", True)
        band_enabled = ax.get("band_enabled", True)
        
        # --- REGISTRATION ---
        def _do_registration():
            nonlocal img
            reg_cfg = ax.get("registration") or {}
            if isinstance(reg_cfg, dict) and reg_cfg.get("enabled") and reg_cfg.get("matrix") is not None:
                try:
                    import pystackreg
                    mat_list = reg_cfg["matrix"]
                    tmat = np.array(mat_list, dtype=np.float64)
                    
                    # Determine mode from string or infer
                    mode_str = str(reg_cfg.get("mode", "")).lower()
                    
                    was_uint8 = (img.dtype == np.uint8)
                    was_int = np.issubdtype(img.dtype, np.integer)
                    
                    # OPTIMIZATION: Use OpenCV for applying the transform
                    try:
                        import cv2
                        h, w = img.shape[:2]
                        
                        if tmat.shape == (4, 4):
                             tmat_3x3 = np.zeros((3, 3), dtype=np.float64)
                             tmat_3x3[0:2, 0:2] = tmat[0:2, 0:2]
                             tmat_3x3[0:2, 2] = tmat[0:2, 3]
                             tmat_3x3[2, :] = [0, 0, 1]
                             tmat = tmat_3x3
                        elif tmat.shape != (3, 3):
                             raise ValueError(f"Matrix shape {tmat.shape} not supported by OpenCV warp")
                        
                        is_perspective = "bilinear" in mode_str or not np.allclose(tmat[2, :2], 0)
                        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
                        
                        # Scale Invariance: Maps normalized StackReg matrix to native runtime bounds
                        # This is ONLY triggered if the rendering pipeline (e.g., Export) is executing 
                        # at a different literal pixel resolution than the Editor Preview where it was calculated.
                        # It does NOT trigger simply because Target Crop Box != Reference Crop Box.
                        calc_shape = reg_cfg.get("calc_shape")
                        if calc_shape is not None and len(calc_shape) == 2:
                             calc_w, calc_h = calc_shape
                             if (h, w) != (calc_h, calc_w) and w > 0 and h > 0:
                                  S_x = calc_w / float(w)
                                  S_y = calc_h / float(h)
                                  S = np.array([[S_x, 0, 0], [0, S_y, 0], [0, 0, 1]], dtype=np.float64)
                                  S_inv = np.array([[1/S_x, 0, 0], [0, 1/S_y, 0], [0, 0, 1]], dtype=np.float64)
                                  tmat = S_inv @ tmat @ S
                        
                        C_out = 1 if img.ndim == 2 else img.shape[2]
                        
                        def _warp_block_viewer(block):
                            if is_perspective:
                                return cv2.warpPerspective(block, tmat, (w, h), flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                            else:
                                return cv2.warpAffine(block, tmat[:2, :], (w, h), flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                        
                        if C_out <= 4:
                            img = _warp_block_viewer(img)
                            if C_out == 1 and img.ndim == 2:
                                img = img[..., None]
                        else:
                            warped_bands = []
                            for c in range(C_out):
                                warped_bands.append(_warp_block_viewer(img[..., c]))
                            img = np.stack(warped_bands, axis=2)
                            
                    except Exception as cv_e:
                        logging.warning(f"OpenCV warp failed in ML pipeline, falling back to pystackreg: {cv_e}")
                        import pystackreg
                        sr_mode = pystackreg.StackReg.RIGID_BODY # default
                        if "translation" in mode_str: sr_mode = pystackreg.StackReg.TRANSLATION
                        elif "scaled" in mode_str: sr_mode = pystackreg.StackReg.SCALED_ROTATION
                        elif "affine" in mode_str: sr_mode = pystackreg.StackReg.AFFINE
                        elif "bilinear" in mode_str: sr_mode = pystackreg.StackReg.BILINEAR
                        
                        sr = pystackreg.StackReg(sr_mode)
                        
                        def _apply_reg_2d(plane):
                            f_plane = plane.astype(np.float32)
                            return sr.transform(f_plane, tmat=tmat)
    
                        if img.ndim == 2:
                            img = _apply_reg_2d(img)
                        elif img.ndim == 3:
                             bands = []
                             for c in range(img.shape[2]):
                                 bands.append(_apply_reg_2d(img[..., c]))
                             img = np.stack(bands, axis=2)
    
                    # Restore dtype if needed
                    if was_int:
                        if was_uint8:
                            img = np.clip(img, 0, 255).astype(np.uint8)
                        else:
                            info = np.iinfo(raw_img.dtype)
                            img = np.clip(img, info.min, info.max).astype(raw_img.dtype)
                            
                except ImportError:
                    logging.warning("Skipping registration: pystackreg not installed.")
                except Exception as e:
                    logging.warning(f"Registration application failed in ML pipeline: {e}")

        # ---------- Determine crop/rotate order based on crop_rect_ref_size ----------
        # crop_rect_ref_size tells us which reference frame the crop was drawn in:
        # - If matches ORIGINAL dims → user cropped BEFORE rotating → do CROP first
        # - If matches ROTATED dims → user rotated BEFORE cropping → do ROTATE first
        raw_h, raw_w = img.shape[:2]
        rotated_w, rotated_h = (raw_h, raw_w) if rot in (90, 270) else (raw_w, raw_h)
        
        do_rotate_first = True  # Default: rotate first
        if crop_rect and rot in (90, 180, 270):
            if isinstance(crop_ref, dict) and "w" in crop_ref and "h" in crop_ref:
                ref_w = int(crop_ref.get("w", 0)) or 0
                ref_h = int(crop_ref.get("h", 0)) or 0
                if ref_w > 0 and ref_h > 0:
                    # If ref matches original dims → crop was drawn BEFORE rotate
                    if (ref_w, ref_h) == (raw_w, raw_h):
                        do_rotate_first = False
                    # If ref matches rotated dims → crop was drawn AFTER rotate
                    elif (ref_w, ref_h) == (rotated_w, rotated_h):
                        do_rotate_first = True

        # ---- ops ----
        def _do_rotate():
            nonlocal img
            if not rotate_enabled:
                return
            if rot in (90, 180, 270):
                try:
                    img = _rotate_any_channels(img, rot)
                except Exception as e:
                    logging.warning(f"Rotation failed ({rot} deg): {e}")

        def _do_crop():
            nonlocal img
            if not crop_enabled:
                return
            if not crop_rect:
                return
            H, W = img.shape[:2]
            if H <= 0 or W <= 0:
                return

            # Get reference size for scaling
            if isinstance(crop_ref, dict) and "w" in crop_ref and "h" in crop_ref:
                ref_w = int(crop_ref.get("w") or W)
                ref_h = int(crop_ref.get("h") or H)
            else:
                ref_w, ref_h = W, H

            x = int(crop_rect.get("x", 0))
            y = int(crop_rect.get("y", 0))
            w = int(crop_rect.get("width", W))
            h = int(crop_rect.get("height", H))

            # Scale if reference size differs from current size
            if ref_w != W or ref_h != H:
                sx = W / float(max(1, ref_w))
                sy = H / float(max(1, ref_h))
                x = int(round(x * sx))
                y = int(round(y * sy))
                w = int(round(w * sx))
                h = int(round(h * sy))

            x0 = max(0, min(x, W))
            y0 = max(0, min(y, H))
            x1 = max(0, min(x + w, W))
            y1 = max(0, min(y + h, H))
            
            if x1 > x0 and y1 > y0:
                img = img[y0:y1, x0:x1]
            else:
                logging.warning("Crop rect empty/out of bounds; skipping crop.")

        # Uses shared utility supporting expressions
        def _build_nodata_mask(arr, nd_vals):
            """Build boolean mask where True = NoData pixel. Supports both numeric literals and threshold expressions.

            bgr_input is PROVENANCE (_src_is_bgr), not a constant: a NoData
            expression "b1<123" lives in the same b1=Red namespace as the band
            expression replayed a few lines below, so both must resolve b1
            through the order the array is really in.
            """
            from .utils import build_nodata_mask as _shared_build_nodata_mask
            return _shared_build_nodata_mask(arr, nd_vals, bgr_input=_src_is_bgr)

        def _do_hist():
            """Apply histogram matching now (explicit stage)."""
            nonlocal img
            if not hist_enabled:
                return
            if not hist_cfg:
                return
            try:
                img = _apply_hist_local(img, {"hist_match": hist_cfg}, nodata_values,
                                       mask_polygon_points_list, mask_polygon_enabled)
            except Exception as e:
                logging.warning(f"Histogram matching failed: {e}")

        def _do_resize():
            nonlocal img
            if not resize_enabled:
                return
            if not isinstance(resize, dict) or not resize:
                return
            h0, w0 = img.shape[:2]
            if h0 <= 0 or w0 <= 0:
                return

            # Absolute pixels
            if ("px_w" in resize) or ("px_h" in resize):
                tw = int(resize.get("px_w", 0) or 0)
                th = int(resize.get("px_h", 0) or 0)
                if tw > 0 and th > 0:
                    new_w, new_h = tw, th
                elif tw > 0:
                    s = tw / float(w0); new_w = tw; new_h = max(1, int(round(h0 * s)))
                elif th > 0:
                    s = th / float(h0); new_h = th; new_w = max(1, int(round(w0 * s)))
                else:
                    new_w, new_h = w0, h0
            # Percent scale
            elif "scale" in resize:
                s = float(resize.get("scale", 100.0)) / 100.0
                new_w = max(1, int(round(w0 * s)))
                new_h = max(1, int(round(h0 * s)))
            # Percent width/height (legacy)
            else:
                pw = float(resize.get("width", 100.0)) / 100.0
                ph = float(resize.get("height", 100.0)) / 100.0
                new_w = max(1, int(round(w0 * pw)))
                new_h = max(1, int(round(h0 * ph)))

            if new_w == w0 and new_h == h0:
                return

            sw = new_w / float(w0); sh = new_h / float(h0)
            if sw < 1.0 or sh < 1.0:
                interp = cv2.INTER_AREA
            elif max(sw, sh) < 2.0:
                interp = cv2.INTER_LINEAR
            else:
                interp = cv2.INTER_CUBIC

            try:
                # Handle NoData during resize using NaN propagation
                # IMPORTANT: Only use numeric NoData values for restoration (not expression strings)
                nd_restore_val = None
                for nv in (nodata_values or []):
                    if not isinstance(nv, str):  # Skip expression strings
                        try:
                            nd_restore_val = float(nv)
                            break
                        except (ValueError, TypeError):
                            pass
                
                if nodata_values and nd_restore_val is not None:
                    nd_mask = _build_nodata_mask(img, nodata_values)
                    if nd_mask is not None and nd_mask.any():
                        # Convert to float32 and replace NoData with NaN
                        work = img.astype(np.float32, copy=True)
                        if work.ndim == 2:
                            work[nd_mask] = np.nan
                        else:
                            for c in range(work.shape[2]):
                                work[..., c][nd_mask] = np.nan
                        
                        # Resize - NaN propagates through interpolation
                        work = _resize_any_channels(work, new_w, new_h, interp)
                        
                        # Replace NaN with NoData value
                        nan_mask = np.isnan(work)
                        if nan_mask.any():
                            work[nan_mask] = nd_restore_val
                        
                        img = work
                    else:
                        img = _resize_any_channels(img, new_w, new_h, interp)
                elif nodata_values:
                    # Expression-only NoData - still apply mask but use 0.0 for restore
                    nd_mask = _build_nodata_mask(img, nodata_values)
                    if nd_mask is not None and nd_mask.any():
                        work = img.astype(np.float32, copy=True)
                        if work.ndim == 2:
                            work[nd_mask] = np.nan
                        else:
                            for c in range(work.shape[2]):
                                work[..., c][nd_mask] = np.nan
                        work = _resize_any_channels(work, new_w, new_h, interp)
                        nan_mask = np.isnan(work)
                        if nan_mask.any():
                            work[nan_mask] = 0.0  # Use 0 as fallback NoData value
                        img = work
                    else:
                        img = _resize_any_channels(img, new_w, new_h, interp)
                else:
                    img = _resize_any_channels(img, new_w, new_h, interp)
            except Exception as e:
                logging.warning(f"Resize failed to {new_w}x{new_h}: {e}")

        def _do_band_expr():
            nonlocal img
            if not band_enabled:
                return
            if not expr:
                return
            x = img.astype(np.float32, copy=False)

            # CANONICAL BAND ORDER: b1 = Red. Reorder the ARRAY (first three
            # channels only), driven by the loader's real channel order.
            #
            # Was: rewrite the EXPRESSION STRING (b1<->b3) whenever `C == 3` --
            # a shape guess, and doubly wrong:
            #   * it fired for tifffile-loaded (already native/RGB) stacks,
            #     making the same .ax expression mean Blue here and Red in the
            #     viewer;
            #   * it only ever handled b1/b3, so `b4`+ on a wider stack was
            #     never remapped, and a genuinely-BGR 4-band image kept b1=Blue.
            # The appended expression band lands at index 3+ and is never
            # reordered, so `x` (not the reordered view) is what we stack onto.
            base_expr = _to_rgb_band_order(x, _src_order)
            idx = self._eval_band_expression(base_expr, expr)
            img = np.dstack([x, idx.astype(np.float32, copy=False)]) if idx is not None else x

        # Execute crop/rotate in the correct order based on crop_rect_ref_size
        if do_rotate_first:
            _do_rotate()
            _do_crop()
        else:
            _do_crop()
            _do_rotate()
        
        # Check if resize is a shrink - if so, defer histogram to AFTER resize
        # This matches the editor's HIST_MATCH_AFTER_RESIZE_IF_SHRINK = True behavior
        defer_hist = False
        if hist_enabled and hist_cfg and resize_enabled and isinstance(resize, dict) and resize:
            h0, w0 = img.shape[:2]
            if h0 > 0 and w0 > 0:
                if ("px_w" in resize) or ("px_h" in resize):
                    tw = int(resize.get("px_w", 0) or 0)
                    th = int(resize.get("px_h", 0) or 0)
                    if tw > 0 and th > 0:
                        new_w, new_h = tw, th
                    elif tw > 0:
                        s = tw / float(w0)
                        new_w, new_h = tw, max(1, int(round(h0 * s)))
                    elif th > 0:
                        s = th / float(h0)
                        new_h, new_w = th, max(1, int(round(w0 * s)))
                    else:
                        new_w, new_h = w0, h0
                elif "scale" in resize:
                    s = float(resize.get("scale", 100.0)) / 100.0
                    new_w, new_h = max(1, int(round(w0 * s))), max(1, int(round(h0 * s)))
                else:
                    pw = float(resize.get("width", 100.0)) / 100.0
                    ph = float(resize.get("height", 100.0)) / 100.0
                    new_w, new_h = max(1, int(round(w0 * pw))), max(1, int(round(h0 * ph)))
                # If shrinking, defer histogram to after resize
                if new_w < w0 or new_h < h0:
                    defer_hist = True
        
        # Apply histogram BEFORE resize (unless deferred for shrink)
        if not defer_hist:
            _do_hist()
        
        _do_resize()
        
        # Execute Registration AFTER Crop and Resize so multi-sensor normalized dimensions align perfectly.
        # The stored matrix was computed natively on the post-resized coordinate space.
        _do_registration()
        
        # Apply deferred histogram AFTER resize (for shrink case)
        if defer_hist:
            _do_hist()
        
        _do_band_expr()

        # --- classification band unchanged (safe no-op if not configured) ---
        try:
            cblock = (ax.get("classification") or {})
            enabled = (
                isinstance(cblock, dict)
                and str(cblock.get("mode", "")).lower() == "sklearn"
                and bool(cblock.get("enabled", False))
            )
            if enabled and img is not None:
                bundle = None
                pt = getattr(self, "parent_tab", None)
                if pt is not None:
                    getb = getattr(pt, "_get_sklearn_bundle", None)
                    if callable(getb):
                        try: bundle = getb()
                        except Exception: bundle = None
                    if not (isinstance(bundle, dict) and "model" in bundle):
                        for attr in ("shared_model_bundle","model_bundle","random_forest_model","shared_random_forest_model"):
                            b = getattr(pt, attr, None)
                            if isinstance(b, dict) and "model" in b:
                                bundle = b; break
                if isinstance(bundle, dict) and "model" in bundle:
                    chans = self._channels_in_export_order(img)
                    cls_idx = self._predict_class_map_from_bundle(chans, bundle)
                    if cls_idx is not None and cls_idx.shape[:2] == img.shape[:2]:
                        if img.ndim == 2: img = img[..., None]
                        cls_band = cls_idx.astype(np.float32, copy=False)[..., None]
                        img = np.concatenate([img, cls_band], axis=2)
        except Exception:
            pass

        img = img.astype(np.float32, copy=False)
        C = img.shape[2] if img.ndim == 3 else 1
        return img, C

    def _load_raw_image(self, filepath):
        """
        Load raw image with full band support (stack-safe):
        - For .tif/.tiff: try tifffile first (full stack), then ImageData, then Pillow page stack, last OpenCV.
        - For everything else: try ImageData, then OpenCV.
        Always return 2D or HxWxC (channels last).

        Also records `self._last_ml_raw_channel_order` -- "rgb" when
        tifffile/Pillow produced the pixels (native file band order) and "bgr"
        when ImageData/cv2 did. This method picks the WINNING candidate by band
        count, so the order has to be tracked per candidate rather than inferred
        afterwards from the extension. `_current_channel_order()` reads it, and
        every b1-resolving decision downstream reads that.
        """
        import os, logging, numpy as np

        def _count_channels(a):
            if a is None:
                return 0
            a = np.asarray(a)
            if a.ndim == 2:
                return 1
            if a.ndim == 3:
                return a.shape[2]        # HWC
            if a.ndim == 4:
                return a.shape[0] * a.shape[3]  # pages*samples
            return 1

        ext = os.path.splitext(filepath)[1].lower()

        # --- TIFF path: tifffile FIRST (full stacks), then ImageData, then Pillow, then OpenCV
        if ext in (".tif", ".tiff"):
            best = None; best_c = 0
            best_order = "bgr"

            # 1) tifffile
            try:
                import tifffile as tiff
                with tiff.TiffFile(filepath) as _tf:
                    # Use the file's own axis labels; guessing from shape misreads
                    # band-first cubes with many bands.
                    _axes = (_tf.series[0].axes or "").upper()
                    arr_tt = _tf.asarray()
                arr_tt = self._ensure_hwc(arr_tt, axes=_axes)
                c_tt = _count_channels(arr_tt)
                if c_tt > best_c:
                    best, best_c, best_order = arr_tt, c_tt, "rgb"  # tifffile = native order
            except Exception as e:
                logging.warning(f"tifffile failed on {filepath}: {e}")

            # 2) ImageData
            try:
                mode = getattr(self.parent_tab, "mode", None)
                data = ImageData(filepath, mode=mode) if mode else ImageData(filepath)
                arr_id = self._ensure_hwc(data.image)
                c_id = _count_channels(arr_id)
                if c_id > best_c:
                    # ImageData reads through cv2.imread/imdecode -> BGR.
                    best, best_c, best_order = arr_id, c_id, str(
                        getattr(data, "channel_order", "bgr") or "bgr")
            except Exception:
                pass

            # 3) Pillow page stack
            if best is None or best_c <= 1:
                try:
                    from PIL import Image
                    frames = []
                    with Image.open(filepath) as im:
                        while True:
                            frames.append(np.array(im))
                            try:
                                im.seek(im.tell() + 1)
                            except EOFError:
                                break
                    if frames:
                        arr_pil = np.stack(frames, axis=0)  # (pages,H,W) or (pages,H,W,C)
                        arr_pil = self._ensure_hwc(arr_pil)
                        c_pil = _count_channels(arr_pil)
                        if c_pil > best_c:
                            best, best_c, best_order = arr_pil, c_pil, "rgb"  # PIL = RGB
                except Exception as ee:
                    logging.warning(f"Pillow fallback failed on {filepath}: {ee}")

            # 4) OpenCV (last-resort; won’t read >4ch TIFFs)
            if best is None:
                arr_cv = cv2.imread(filepath, cv2.IMREAD_UNCHANGED)
                best = self._ensure_hwc(arr_cv)
                best_order = "bgr"  # cv2 always decodes colour to BGR

            self._record_raw_channel_order(best_order)
            try:
                logging.info(f"[ML TIFF] {os.path.basename(filepath)} -> shape={np.asarray(best).shape}")
            except Exception:
                pass
            return best

        # --- Non-TIFF path: ImageData then OpenCV
        try:
            mode = getattr(self.parent_tab, "mode", None)
            data = ImageData(filepath, mode=mode) if mode else ImageData(filepath)
            self._record_raw_channel_order(getattr(data, "channel_order", "bgr"))
            return self._ensure_hwc(data.image)
        except Exception:
            pass

        arr = cv2.imread(filepath, cv2.IMREAD_UNCHANGED)
        self._record_raw_channel_order("bgr")  # cv2 always decodes to BGR
        return self._ensure_hwc(arr)

    def _apply_hist_match(self, img, mods):
        """
        Apply histogram normalization described by mods['hist_match'] to img.

        Thin delegation to ProjectTab._apply_hist_match — the single canonical
        implementation shared by the viewer, the image editor and the CSV export.

        This used to be an independent copy that (a) implemented a DIFFERENT CDF
        algorithm (argsort/rank-based rather than the histogram-bin LUT used
        everywhere else, which dithers flat regions and breaks tie-handling),
        (b) accepted no nodata/mask arguments so NoData pixels were folded into the
        statistics and overwritten, and (c) never cast back to the source dtype.
        Keeping a second algorithm alive for a fallback path meant exported numbers
        could silently depend on which code path happened to run.
        """
        try:
            from .project_tab import ProjectTab as _PT
            return _PT._apply_hist_match(img, mods)
        except Exception as e:
            logging.warning(f"_apply_hist_match delegation failed: {e}")
            return img

    def _take_export_refusals(self):
        """Images ProjectTab._get_export_image refused since the last call (a
        whole-image .ax step that does not fit in memory: no pixels, no
        exception) -- {filepath: reason}, and forget them."""
        pt = getattr(self, "parent_tab", None)
        errs = dict(getattr(pt, "_export_errors", None) or {}) if pt is not None else {}
        if pt is not None and errs:
            try:
                pt._export_errors = {}
            except Exception:
                pass
        return errs

    @staticmethod
    def _refusals_note(errs):
        if not errs:
            return ""
        lines = list(errs.values())
        more = f"\n... and {len(lines) - 3} more" if len(lines) > 3 else ""
        return (f"\n\nWARNING: {len(lines)} image(s) skipped (not enough memory for a whole-image "
                f"step):\n" + "\n".join(lines[:3]) + more)

    # ---- what a training, the thumbnails and the masks go on without ----
    def _new_run(self):
        """One of them begins: nothing is lost yet, and no image was refused."""
        self.lost = {"_no_rows": {}}
        self._take_export_refusals()

    def _lose(self, group_name, filepath, polydata, why):
        """A polygon this run goes on without, and why: an exception, or words ("" for one that is told already)."""
        from .project_tab import _note_no_rows
        if why:
            _note_no_rows(self.__dict__.setdefault("lost", {"_no_rows": {}}), group_name, filepath, polydata, why)

    def _why_no_image(self, filepath):
        """Why an image gives no pixels, for _lose: "" when _refusals_note tells it."""
        if os.path.normcase(os.path.abspath(filepath)) in (getattr(self.parent_tab, "_export_errors", None) or {}):
            return ""
        return "the image " + ("could not be read" if os.path.exists(filepath) else "was not found")

    def _left_out(self, what):
        """For the box at the end: the images that were refused, and the polygons without `what`. "" for none."""
        from .project_tab import _no_rows_text
        lost = _no_rows_text(self.lost, what)
        return self._refusals_note(self._take_export_refusals()) + (f"\n\n{lost}" if lost else "")

    def _tell(self, title, text, lost):
        """The box at the end, a warning if anything is missing."""
        (QtWidgets.QMessageBox.warning if lost else QtWidgets.QMessageBox.information)(self, title, text + lost)

    @staticmethod
    def _lies_outside(points, polydata, w, h):
        """Does a shape lie wholly outside of its image (w x h)? _map_points_scene_to_image would put it on the edge."""
        ref = polydata.get("image_ref_size") or {}
        rw, rh = int(ref.get("w") or 0) or w, int(ref.get("h") or 0) or h
        if str(polydata.get("coord_space") or "").lower() not in ("image", "pixel"):
            return False                     # (of an old record that is not known)
        xs, ys = zip(*points)
        return max(xs) < 0 or max(ys) < 0 or min(xs) >= rw or min(ys) >= rh

    def _export_info(self, filepath):
        """What ProjectTab._get_export_image said about `filepath` (layout,
        NoData mode, channel order) -- {} when unknown."""
        d = getattr(self, "_export_info_by_fp", None) or {}
        return d.get(os.path.normcase(os.path.abspath(os.fspath(filepath))), {}) or {}

    def _channels_for_analysis(self, img, info):
        """Per-band 2-D views of an analysis image (file band order already; a
        LazyChannels passes through). Never consults the shared, racy
        `_last_export_channel_order`."""
        import numpy as np
        if isinstance(info, dict) and info.get("channel_order") == "rgb":
            if not isinstance(img, np.ndarray):
                return img
            a = img if img.ndim == 3 else img[..., None]
            return [a[..., k] for k in range(a.shape[2])]
        return self._channels_in_export_order(img)

    def _polygon_pixels(self, filepath, points, img_shape, polygon_data=None):
        """Polygon vertices in export-frame pixels with the CSV's rule
        (ProjectTab._points_to_export_frame, floor, NO clamping -- cv2.fillPoly
        clips). This used to truncate and clamp every vertex, so a polygon
        crossing the crop edge was rasterised with a different shape (M3)."""
        import numpy as np
        pt = getattr(self, "parent_tab", None)
        if pt is not None and hasattr(pt, "_points_to_export_frame") and points:
            try:
                f = pt._points_to_export_frame(filepath, points, polygon_data or {}, img_shape)
                if f:
                    a = np.floor(np.asarray(f, dtype=np.float64).reshape(-1, 2)).astype(np.int64)
                    return [tuple(v) for v in a.tolist()]
            except Exception as e:
                logging.debug("[ML] _points_to_export_frame failed for %s: %s", filepath, e)
        return self._map_points_scene_to_image(filepath, points, img_shape, polygon_data=polygon_data)

    def _get_export_image(self, filepath):
        """
        Deterministically produce the export image used by ML Manager (export_csv + training).

        **Critical for consistency across CanoPie:**
        If the parent ProjectTab provides `_get_export_image()`, delegate to it so ML Manager uses
        the exact same RAW + .ax replay path as `process_polygon` (crop/rotate/hist_match/resize/band_expr
        and optional sklearn classification label band).

        Fallback: use ML Manager's local RAW+.ax replay.
        """
        # Prefer the ProjectTab export pipeline (keeps ML exports identical to process_polygon)
        pt = getattr(self, "parent_tab", None)
        get_pt = getattr(pt, "_get_export_image", None) if pt is not None else None
        if callable(get_pt):
            try:
                out = get_pt(filepath)
                # ProjectTab returns (img, meta) where meta is a dict with 'C'
                if isinstance(out, tuple) and len(out) == 2:
                    img, meta = out
                    if isinstance(meta, dict):
                        if not hasattr(self, "_export_info_by_fp"):
                            self._export_info_by_fp = {}
                        self._export_info_by_fp[os.path.normcase(os.path.abspath(os.fspath(filepath)))] = meta
                        try:
                            C = int(meta.get("C", (img.shape[2] if getattr(img, "ndim", 0) == 3 else 1)))
                        except Exception:
                            C = (img.shape[2] if getattr(img, "ndim", 0) == 3 else 1)
                        return img, C
                    # Some older variants returned (img, C)
                    try:
                        return img, int(meta)
                    except Exception:
                        return img, (img.shape[2] if getattr(img, "ndim", 0) == 3 else 1)
                # Unexpected shape: fall back
            except Exception as e:
                # NOT the local replay below: it is a second, different .ax
                # implementation, so a failure here used to produce silently
                # different pixels. Report it and skip the file instead.
                logging.error("[ML] export image failed for %s: %s", filepath, e, exc_info=True)
                return None, 0

        # Fallback: local RAW + .ax replay.
        # _load_raw_image just recorded which loader produced these pixels;
        # pass that explicitly rather than letting _apply_ax_to_raw fall back to
        # _current_channel_order(), whose first choice is the parent tab's
        # _last_export_channel_order -- which, on this branch, is whatever the
        # delegate above left behind before it failed.
        raw = self._load_raw_image(filepath)
        ax  = self._load_ax_mods(filepath)
        img, C = self._apply_ax_to_raw(
            raw, ax, force_hist=True,
            src_channel_order=self._last_raw_order_or_none())
        return img, C

    def _get_geometry_only_image(self, filepath):
        """
        Produce export image with ONLY geometric operations (crop, rotate, resize).
        
        This is used for segmentation masks where we need the final image dimensions
        to match where polygons were drawn, but we don't want histogram matching,
        band expressions, or classification bands that would alter the mask alignment.
        
        Returns (float32 image in HxWxC, C) - same as _get_export_image but geometry-only.
        """
        raw = self._load_raw_image(filepath)
        ax  = self._load_ax_mods(filepath)
        img, C = self._apply_ax_geometry_only(raw, ax)
        return img, C

    def _geometry_shape_after_ax(self, shape_hwc, ax):
        """(H, W, C) that _apply_ax_geometry_only would produce, as arithmetic.

        Mirrors that function's rotate/crop/resize shape maths exactly, without
        touching a pixel. Kept adjacent to it deliberately: if one changes the
        other must, and test_ml_manager_cog_windowed asserts they agree.
        """
        h, w, c = int(shape_hwc[0]), int(shape_hwc[1]), int(shape_hwc[2])
        ax = ax or {}

        try:
            rot = int(ax.get("rotate", 0)) % 360
        except Exception:
            rot = 0
        crop_rect = ax.get("crop_rect") or None
        crop_ref = ax.get("crop_rect_ref_size") or None
        resize = ax.get("resize") or None
        rotate_enabled = ax.get("rotate_enabled", True)
        crop_enabled = ax.get("crop_enabled", True)
        resize_enabled = ax.get("resize_enabled", True)

        raw_h, raw_w = h, w
        rotated_w, rotated_h = (raw_h, raw_w) if rot in (90, 270) else (raw_w, raw_h)

        do_rotate_first = True
        if crop_rect and rot in (90, 180, 270):
            if isinstance(crop_ref, dict) and "w" in crop_ref and "h" in crop_ref:
                ref_w = int(crop_ref.get("w", 0)) or 0
                ref_h = int(crop_ref.get("h", 0)) or 0
                if ref_w > 0 and ref_h > 0:
                    if (ref_w, ref_h) == (raw_w, raw_h):
                        do_rotate_first = False
                    elif (ref_w, ref_h) == (rotated_w, rotated_h):
                        do_rotate_first = True

        def _rotate():
            nonlocal h, w
            if rotate_enabled and rot in (90, 270):
                h, w = w, h

        def _crop():
            nonlocal h, w
            if not crop_enabled or not crop_rect or h <= 0 or w <= 0:
                return
            if isinstance(crop_ref, dict) and "w" in crop_ref and "h" in crop_ref:
                ref_w = int(crop_ref.get("w") or w)
                ref_h = int(crop_ref.get("h") or h)
            else:
                ref_w, ref_h = w, h
            x = int(crop_rect.get("x", 0))
            y = int(crop_rect.get("y", 0))
            cw = int(crop_rect.get("width", w))
            ch = int(crop_rect.get("height", h))
            if ref_w != w or ref_h != h:
                sx = w / float(max(1, ref_w))
                sy = h / float(max(1, ref_h))
                x = int(round(x * sx)); y = int(round(y * sy))
                cw = int(round(cw * sx)); ch = int(round(ch * sy))
            x0 = max(0, min(x, w));      y0 = max(0, min(y, h))
            x1 = max(0, min(x + cw, w)); y1 = max(0, min(y + ch, h))
            if x1 > x0 and y1 > y0:
                h, w = y1 - y0, x1 - x0

        if do_rotate_first:
            _rotate(); _crop()
        else:
            _crop(); _rotate()

        # resize (always last)
        if resize_enabled and isinstance(resize, dict) and resize and h > 0 and w > 0:
            h0, w0 = h, w
            if ("px_w" in resize) or ("px_h" in resize):
                tw = int(resize.get("px_w", 0) or 0)
                th = int(resize.get("px_h", 0) or 0)
                if tw > 0 and th > 0:
                    new_w, new_h = tw, th
                elif tw > 0:
                    s = tw / float(w0); new_w = tw; new_h = max(1, int(round(h0 * s)))
                elif th > 0:
                    s = th / float(h0); new_h = th; new_w = max(1, int(round(w0 * s)))
                else:
                    new_w, new_h = w0, h0
            elif "scale" in resize:
                s = float(resize.get("scale", 100.0)) / 100.0
                new_w = max(1, int(round(w0 * s)))
                new_h = max(1, int(round(h0 * s)))
            else:
                pw = float(resize.get("width", 100.0)) / 100.0
                ph = float(resize.get("height", 100.0)) / 100.0
                new_w = max(1, int(round(w0 * pw)))
                new_h = max(1, int(round(h0 * ph)))
            h, w = new_h, new_w

        return (h, w, c)

    def _geometry_only_shape(self, filepath):
        """(H, W, C) of the geometry-only export frame WITHOUT decoding pixels.

        generate_segmentation_images needs this shape and nothing else -- it
        never reads a single pixel of the image, it only allocates a mask of
        that size and maps polygon coordinates into it. Going through
        _get_geometry_only_image to learn it called _load_raw_image, i.e.
        tifffile.asarray() over the WHOLE file: 17.93 GiB for the BCI COG on a
        15.7 GiB machine, then float32 conversion on top. It could never
        succeed, and every byte of it was thrown away.

        Falls back to the old full read only when the header cannot be probed
        (non-TIFF, or a format raster_reader does not handle).
        """
        try:
            from .raster_reader import probe
            p = probe(filepath)
        except Exception:
            p = None

        if p is not None and p.width and p.height:
            try:
                ax = self._load_ax_mods(filepath) or {}
            except Exception:
                ax = {}
            try:
                return self._geometry_shape_after_ax(
                    (int(p.height), int(p.width), int(p.count)), ax)
            except Exception as e:
                logging.warning("[_geometry_only_shape] shape maths failed for %s: %s",
                                filepath, e)

        img, C = self._get_geometry_only_image(filepath)
        if img is None:
            return None
        h, w = img.shape[:2]
        return (int(h), int(w), int(C))

    def _apply_ax_geometry_only(self, raw_img, ax):
        """
        Apply ONLY geometric operations from .ax: crop, rotate, resize.
        
        Skips: histogram matching, band expressions, classification.
        This ensures the output image has the same dimensions as when polygons were drawn
        but without any operations that could misalign the mask.
        
        Returns (float32 image in HxWxC, C)
        """
        import numpy as np, cv2, logging

        if raw_img is None:
            return None, 0

        # ---- helpers (same as _apply_ax_to_raw) ----
        def _dims_after_rot(w, h, deg):
            return (h, w) if (deg % 360) in (90, 270) else (w, h)

        def _rect_after_rot(rect, src_w, src_h, deg):
            x = int(rect.get("x", 0)); y = int(rect.get("y", 0))
            w = int(rect.get("width", 0)); h = int(rect.get("height", 0))
            d = int(deg) % 360
            if d == 0:
                return {"x": x, "y": y, "width": w, "height": h}
            if d == 90:   # CW
                nx = src_h - (y + h); ny = x
                return {"x": nx, "y": ny, "width": h, "height": w}
            if d == 180:
                nx = src_w - (x + w); ny = src_h - (y + h)
                return {"x": nx, "y": ny, "width": w, "height": h}
            if d == 270:  # CW
                nx = y; ny = src_w - (x + w)
                return {"x": nx, "y": ny, "width": h, "height": w}
            return {"x": x, "y": y, "width": w, "height": h}

        def _scale_rect(rect, ref_w, ref_h, to_w, to_h):
            sx = float(to_w) / float(max(1, ref_w))
            sy = float(to_h) / float(max(1, ref_h))
            x = int(round(int(rect.get("x", 0)) * sx))
            y = int(round(int(rect.get("y", 0)) * sy))
            w = int(round(int(rect.get("width", 0)) * sx))
            h = int(round(int(rect.get("height", 0)) * sy))
            x = max(0, min(x, max(0, to_w - 1)))
            y = max(0, min(y, max(0, to_h - 1)))
            if x + w > to_w: w = max(0, to_w - x)
            if y + h > to_h: h = max(0, to_h - y)
            return {"x": x, "y": y, "width": w, "height": h}

        def _infer_crop_basis(ax_dict, raw_w, raw_h, rot_deg):
            ref = (ax_dict or {}).get("crop_rect_ref_size") or {}
            try:
                rw = int(ref.get("w") or 0); rh = int(ref.get("h") or 0)
            except Exception:
                rw = rh = 0
            aw, ah = _dims_after_rot(raw_w, raw_h, rot_deg)
            return "after_rotate" if (rw and rh and (rw, rh) == (aw, ah)) else "pre_rotate"

        def _rotate_any_channels(img, rot):
            if rot not in (90, 180, 270):
                return img
            if img.ndim == 2 or (img.ndim == 3 and img.shape[2] <= 4):
                if rot == 90:  return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
                if rot == 180: return cv2.rotate(img, cv2.ROTATE_180)
                return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
            k = {90: 3, 180: 2, 270: 1}[rot]  # rot90 is CCW: 90° CW == 3×CCW
            return np.stack([np.rot90(img[:, :, i], k=k) for i in range(img.shape[2])], axis=2)

        def _resize_any_channels(img, new_w, new_h, interpolation):
            if img.ndim == 2 or (img.ndim == 3 and img.shape[2] <= 4):
                return cv2.resize(img, (new_w, new_h), interpolation=interpolation)
            chans = [cv2.resize(img[:, :, i], (new_w, new_h), interpolation=interpolation) for i in range(img.shape[2])]
            return np.stack(chans, axis=2)

        # ---- start from HWC ----
        img = self._ensure_hwc(raw_img)

        # AX params - ONLY geometric ones
        try: rot = int(ax.get("rotate", 0)) % 360
        except Exception: rot = 0
        crop_rect = ax.get("crop_rect") or None
        crop_ref  = ax.get("crop_rect_ref_size") or None
        resize    = ax.get("resize") or None
        nodata_values = []
        if ax.get("nodata_enabled", True):
            nodata_values = list(ax.get("nodata_values", []) or [])
            if nodata_values:
                logging.info(f"[_apply_ax_geometry_only] Using nodata_values={nodata_values}")

        # ---- parse enabled flags (default True for backward compatibility) ----
        rotate_enabled = ax.get("rotate_enabled", True)
        crop_enabled = ax.get("crop_enabled", True)
        resize_enabled = ax.get("resize_enabled", True)

        # Uses shared utility supporting expressions
        _geom_is_bgr = _is_bgr_channel_order(self._current_channel_order())

        def _build_nodata_mask(arr, nd_vals):
            """Build boolean mask where True = NoData pixel. Supports both numeric literals and threshold expressions.

            bgr_input is PROVENANCE, not a constant -- "b1<123" must name the
            same physical band here that it does in band math and CSV export.
            """
            from .utils import build_nodata_mask as _shared_build_nodata_mask
            return _shared_build_nodata_mask(arr, nd_vals, bgr_input=_geom_is_bgr)

        # op order from ax - ONLY geometric operations
        # Use dynamic order detection based on crop_rect_ref_size
        raw_h, raw_w = img.shape[:2]
        rotated_w, rotated_h = (raw_h, raw_w) if rot in (90, 270) else (raw_w, raw_h)
        
        do_rotate_first = True  # Default: rotate first
        if crop_rect and rot in (90, 180, 270):
            if isinstance(crop_ref, dict) and "w" in crop_ref and "h" in crop_ref:
                ref_w = int(crop_ref.get("w", 0)) or 0
                ref_h = int(crop_ref.get("h", 0)) or 0
                if ref_w > 0 and ref_h > 0:
                    # If ref matches original dims → crop was drawn BEFORE rotate
                    if (ref_w, ref_h) == (raw_w, raw_h):
                        do_rotate_first = False
                    # If ref matches rotated dims → crop was drawn AFTER rotate
                    elif (ref_w, ref_h) == (rotated_w, rotated_h):
                        do_rotate_first = True

        # ---- ops ----
        def _do_rotate():
            nonlocal img
            if not rotate_enabled:
                return
            if rot in (90, 180, 270):
                try:
                    img = _rotate_any_channels(img, rot)
                except Exception as e:
                    logging.warning(f"Rotation failed ({rot} deg): {e}")

        def _do_crop():
            nonlocal img
            if not crop_enabled:
                return
            if not crop_rect:
                return
            H, W = img.shape[:2]
            if H <= 0 or W <= 0:
                return

            # Get reference size for scaling
            if isinstance(crop_ref, dict) and "w" in crop_ref and "h" in crop_ref:
                ref_w = int(crop_ref.get("w") or W)
                ref_h = int(crop_ref.get("h") or H)
            else:
                ref_w, ref_h = W, H

            x = int(crop_rect.get("x", 0))
            y = int(crop_rect.get("y", 0))
            w = int(crop_rect.get("width", W))
            h = int(crop_rect.get("height", H))

            # Scale if reference size differs from current size
            if ref_w != W or ref_h != H:
                sx = W / float(max(1, ref_w))
                sy = H / float(max(1, ref_h))
                x = int(round(x * sx))
                y = int(round(y * sy))
                w = int(round(w * sx))
                h = int(round(h * sy))

            x0 = max(0, min(x, W))
            y0 = max(0, min(y, H))
            x1 = max(0, min(x + w, W))
            y1 = max(0, min(y + h, H))
            
            if x1 > x0 and y1 > y0:
                img = img[y0:y1, x0:x1]
            else:
                logging.warning("Crop rect empty/out of bounds; skipping crop.")

        def _do_resize():
            nonlocal img
            if not resize_enabled:
                return
            if not isinstance(resize, dict) or not resize:
                return
            h0, w0 = img.shape[:2]
            if h0 <= 0 or w0 <= 0:
                return

            # Absolute pixels
            if ("px_w" in resize) or ("px_h" in resize):
                tw = int(resize.get("px_w", 0) or 0)
                th = int(resize.get("px_h", 0) or 0)
                if tw > 0 and th > 0:
                    new_w, new_h = tw, th
                elif tw > 0:
                    s = tw / float(w0); new_w = tw; new_h = max(1, int(round(h0 * s)))
                elif th > 0:
                    s = th / float(h0); new_h = th; new_w = max(1, int(round(w0 * s)))
                else:
                    new_w, new_h = w0, h0
            # Percent scale
            elif "scale" in resize:
                s = float(resize.get("scale", 100.0)) / 100.0
                new_w = max(1, int(round(w0 * s)))
                new_h = max(1, int(round(h0 * s)))
            # Percent width/height (legacy)
            else:
                pw = float(resize.get("width", 100.0)) / 100.0
                ph = float(resize.get("height", 100.0)) / 100.0
                new_w = max(1, int(round(w0 * pw)))
                new_h = max(1, int(round(h0 * ph)))

            if new_w == w0 and new_h == h0:
                return

            sw = new_w / float(w0); sh = new_h / float(h0)
            if sw < 1.0 or sh < 1.0:
                interp = cv2.INTER_AREA
            elif max(sw, sh) < 2.0:
                interp = cv2.INTER_LINEAR
            else:
                interp = cv2.INTER_CUBIC

            try:
                # Handle NoData during resize using NaN propagation
                # IMPORTANT: Only use numeric NoData values for restoration (not expression strings)
                nd_restore_val = None
                for nv in (nodata_values or []):
                    if not isinstance(nv, str):  # Skip expression strings
                        try:
                            nd_restore_val = float(nv)
                            break
                        except (ValueError, TypeError):
                            pass
                
                if nodata_values and nd_restore_val is not None:
                    nd_mask = _build_nodata_mask(img, nodata_values)
                    if nd_mask is not None and nd_mask.any():
                        # Convert to float32 and replace NoData with NaN
                        work = img.astype(np.float32, copy=True)
                        if work.ndim == 2:
                            work[nd_mask] = np.nan
                        else:
                            for c in range(work.shape[2]):
                                work[..., c][nd_mask] = np.nan
                        
                        # Resize - NaN propagates through interpolation
                        work = _resize_any_channels(work, new_w, new_h, interp)
                        
                        # Replace NaN with NoData value
                        nan_mask = np.isnan(work)
                        if nan_mask.any():
                            work[nan_mask] = nd_restore_val
                        
                        img = work
                    else:
                        img = _resize_any_channels(img, new_w, new_h, interp)
                elif nodata_values:
                    # Expression-only NoData - still apply mask but use 0.0 for restore
                    nd_mask = _build_nodata_mask(img, nodata_values)
                    if nd_mask is not None and nd_mask.any():
                        work = img.astype(np.float32, copy=True)
                        if work.ndim == 2:
                            work[nd_mask] = np.nan
                        else:
                            for c in range(work.shape[2]):
                                work[..., c][nd_mask] = np.nan
                        work = _resize_any_channels(work, new_w, new_h, interp)
                        nan_mask = np.isnan(work)
                        if nan_mask.any():
                            work[nan_mask] = 0.0  # Use 0 as fallback NoData value
                        img = work
                    else:
                        img = _resize_any_channels(img, new_w, new_h, interp)
                else:
                    img = _resize_any_channels(img, new_w, new_h, interp)
            except Exception as e:
                logging.warning(f"Resize failed to {new_w}x{new_h}: {e}")

        # Execute crop/rotate in the correct order based on crop_rect_ref_size
        if do_rotate_first:
            _do_rotate()
            _do_crop()
        else:
            _do_crop()
            _do_rotate()
        
        # Always do resize after crop/rotate
        _do_resize()

        img = img.astype(np.float32, copy=False)
        C = img.shape[2] if img.ndim == 3 else 1
        return img, C




    def _compute_bandmath_layers(self, chans, formulas):
        """
        chans: list of 2D float32 arrays in export order (R,G,B,band_4..)
        formulas: dict name->expr using b1..bN
        Returns (names, layers[list of 2D float32 arrays])
        """
        import numpy as np, re
        names, layers = [], []
        if not formulas:
            return names, layers

        # Build HxWxC float stack for eval (preserve NaNs)
        if len(chans) == 1:
            x = chans[0].astype(np.float32, copy=False)
        else:
            x = np.dstack([c.astype(np.float32, copy=False) for c in chans])

        C = 1 if x.ndim == 2 else x.shape[2]
        for nm, expr in formulas.items():
            try:
                # reuse your evaluator semantics
                if x.ndim == 2:
                    # b1 only
                    res = self._eval_band_expression(x, expr.replace("b2", "b9999").replace("b3","b9999"))
                else:
                    res = self._eval_band_expression(x, expr)
                if res is None:
                    continue
                # if boolean, cast → {0.0,1.0}
                if res.dtype == np.bool_:
                    res = res.astype(np.float32, copy=False)
                else:
                    res = res.astype(np.float32, copy=False)
                names.append(str(nm))
                layers.append(res)
            except Exception:
                # skip bad formulas instead of crashing export
                continue
        return names, layers


    def _predict_class_map_from_bundle(self, chans, bundle, nodata_values=None, mask_polygon_mask=None):
        """
        chans: list of 2D float32 in export order (R,G,B,band_4..)
        bundle: dict saved by your train_models() with keys 'model','feature_names','label_names'
        nodata_values: list of values to treat as NoData (these pixels are not classified)
        mask_polygon_mask: optional boolean mask (H, W) where True = masked (not classified)
        
        Returns 2D float32 array of class ids (0..K-1), with NoData pixels set to the first
        nodata_value (or NaN if no nodata_values provided but pixel has NaN/Inf).
        Returns None on failure.
        """
        import numpy as np, pickle

        if not bundle or ("model" not in bundle) or ("feature_names" not in bundle):
            return None

        H, W = chans[0].shape
        feat_names = list(bundle.get("feature_names") or [])
        model = bundle["model"]
        label_names = list(bundle.get("label_names") or [])

        # Map feature name -> channel matrix
        def _feat_to_mat(fn):
            fn = str(fn)
            if fn == "red_channel"   and len(chans) >= 1: return chans[0]
            if fn == "green_channel" and len(chans) >= 2: return chans[1]
            if fn == "blue_channel"  and len(chans) >= 3: return chans[2]
            if fn.startswith("band_"):
                try:
                    bi = int(fn.split("_", 1)[1])  # band_4 -> 4
                    idx = bi - 1                   # 1-based -> 0-based
                    if 0 <= idx < len(chans):
                        return chans[idx]
                except Exception:
                    return None
            return None

        mats = []
        for fn in feat_names:
            m = _feat_to_mat(fn)
            if m is None:
                return None
            mats.append(m.astype(np.float32, copy=False))

        # Build combined mask (NoData + polygon) using shared utility
        combined_mask = np.zeros((H, W), dtype=bool)
        
        # Add NoData mask using shared function (supports expressions like b1<123)
        if nodata_values and len(chans) > 0:
            from .utils import build_nodata_mask as _shared_build_nodata_mask
            # Build full image from channels to pass to shared function
            full_img = np.stack([chans[i].astype(np.float32) for i in range(len(chans))], axis=-1) if len(chans) > 1 else chans[0][..., None]
            # CANONICAL BAND ORDER: `chans` came out of
            # _channels_in_export_order, i.e. it is ALREADY R,G,B,(4..N) --
            # b1 is index 0 here by construction. bgr_input=True (the old
            # value) re-applied the swap on top of that, so a NoData
            # expression "b1<123" read BLUE while the feature matrix built
            # from the very same `chans` two lines below used RED.
            nodata_mask = _shared_build_nodata_mask(full_img, nodata_values, bgr_input=False)
            if nodata_mask is not None:
                combined_mask |= nodata_mask
        
        # Add polygon mask
        if mask_polygon_mask is not None:
            combined_mask |= mask_polygon_mask

        X = np.stack([m.reshape(-1) for m in mats], axis=1)  # (H*W, F)

        # Rows TRAINING would have dropped (non-finite, or a numeric NoData
        # literal in any feature) must not be predicted. Two reasons: it keeps
        # this preview describing the same pixel population as
        # process_polygon's CSV class percentages, and it stops ONE NaN pixel
        # from making model.predict raise and this whole function return None
        # -- which previously produced no class map at all rather than a class
        # map with a hole in it.
        from .utils import classification_invalid_rows as _invalid_rows
        combined_mask |= _invalid_rows(
            X, H, W, 1, nodata_values).reshape(H, W)

        normalization_cfg = bundle.get("normalization")
        if normalization_cfg is not None:
            X = apply_normalization(X, normalization_cfg)
        valid = ~combined_mask.reshape(-1)  # Use combined mask

        if not np.any(valid):
            return None

        # Use float32 to allow NoData values
        # Initialize with first nodata value (or 0 if none)
        nodata_fill = float(nodata_values[0]) if nodata_values else np.nan
        y_all = np.full((H * W,), nodata_fill, dtype=np.float32)
        
        try:
            y_pred = model.predict(X[valid])
        except Exception:
            return None

        # Convert strings -> numeric ids if needed
        # FIX: Use label_names from bundle, or fallback to model.classes_ (like project_tab.py)
        if y_pred.dtype.kind in ("U", "S", "O"):
            # Build idx_map: prefer label_names, fallback to model.classes_
            if label_names:
                idx_map = {lbl: i for i, lbl in enumerate(label_names)}
            else:
                # Fallback to model.classes_ (this is what project_tab.py does)
                classes = list(getattr(model, "classes_", []))
                idx_map = {lbl: i for i, lbl in enumerate(classes)}
            y_num = np.array([idx_map.get(val, 0) for val in y_pred], dtype=np.float32)
        else:
            y_num = y_pred.astype(np.float32, copy=False)

        # Only set valid pixels - NoData pixels keep their nodata_fill value
        y_all[valid] = y_num
        return y_all.reshape(H, W)

    def _current_channel_order(self):
        """Which order the pixels this manager is currently working on are in.

        THE one provenance lookup for this class -- every place in here that
        has to decide "which array index is b1" must call this instead of
        testing `C == 3` (see the "CANONICAL BAND ORDER" block in utils.py).

        Priority:
          1. `parent_tab._last_export_channel_order` -- set by
             ProjectTab._get_export_image on EVERY call, and this manager's own
             `_get_export_image` delegates there whenever a parent_tab exists,
             so it always describes the array just handed back.
          2. `self._last_ml_raw_channel_order` -- recorded by this class's own
             `_load_raw_image` fallback (tifffile/PIL -> "rgb", ImageData/cv2 ->
             "bgr"), used when there is no parent_tab to delegate to.
          3. "bgr" -- the historical assumption, kept explicit here rather than
             scattered across a dozen `or "bgr"` defaults.

        Every lookup is wrapped: this class is a QDialog subclass, and reading
        ANY missing attribute on an instance built with
        `MachineLearningManager.__new__(...)` (which several QC tests and
        headless helpers do, since the real __init__ builds a whole UI) raises
        RuntimeError "super-class __init__() was never called" from sip -- not
        AttributeError, so a plain `getattr(..., default)` does NOT absorb it.
        An unavailable attribute simply means "provenance unknown", which is
        precisely what the fallback chain is for.
        """
        pt = _chan_attr(self, "parent_tab") or None
        return (str(_chan_attr(pt, "_last_export_channel_order") or "").strip().lower()
                or str(_chan_attr(self, "_last_ml_raw_channel_order") or "").strip().lower()
                or "bgr")

    def _last_raw_order_or_none(self):
        """What `_load_raw_image` recorded for the array it last returned, or
        None if it has not run. Deliberately does NOT consult parent_tab: the
        caller (this class's `_get_export_image` fallback) is holding pixels
        THIS class just loaded, and parent_tab's flag describes whatever file
        the ProjectTab export path last touched. Attribute access is wrapped
        for the same sip/QDialog reason as _current_channel_order."""
        v = str(_chan_attr(self, "_last_ml_raw_channel_order") or "").strip().lower()
        return v or None

    def _record_raw_channel_order(self, order):
        """Store `_load_raw_image`'s provenance, tolerating a QDialog instance
        that never ran __init__ (see _current_channel_order)."""
        try:
            self._last_ml_raw_channel_order = str(order or "bgr").strip().lower()
        except Exception:
            pass

    def _channels_in_export_order(self, img):
        """
        Return a list of 2D float32 arrays (each C-contiguous) in export order.
        If exactly 3 channels, map OpenCV BGR->RGB; if >3, swap first 3 BGR->RGB
        and keep remaining bands as-is. Ensures dtype=float32 and C-contiguous memory.

        Delegates to ProjectTab's own (already lazy-aware) implementation when a
        parent_tab is available. A raster_reader.LazyChannels object -- returned
        by ProjectTab._get_export_image for large rasters routed through the
        windowed/lazy path -- has no .ndim attribute, which used to crash this
        method's own `img.ndim == 3` check outright (AttributeError, surfaced as
        an "Export Failed" dialog from export_csv_data and as a raw unhandled
        crash from train_models' band-detection pre-pass). ProjectTab's version
        already guards this via _is_lazy_channels and passes LazyChannels through
        untouched (it already carries the export band order), so reuse it rather
        than maintaining a second, drifted copy of the same logic.

        The local fallback body below only runs when there's no parent_tab to
        delegate to -- in that situation img can only ever be a plain ndarray,
        since a LazyChannels can only be produced by ProjectTab._get_export_image,
        which this class's own _get_export_image (see above) only reaches via
        parent_tab in the first place.
        """
        import numpy as np

        pt = getattr(self, "parent_tab", None)
        if pt is not None and hasattr(pt, "_channels_in_export_order"):
            return pt._channels_in_export_order(img)

        # CANONICAL BAND ORDER: b1 = Red. Whether channels 0 and 2 must be
        # exchanged is PROVENANCE (who loaded the array), never the channel
        # count -- see _current_channel_order and utils.to_rgb_band_order.
        # The old body swapped unconditionally for every C >= 3, so on this
        # no-parent_tab fallback a tifffile-loaded (already native/RGB) stack
        # came back with R and B transposed, disagreeing with the identical
        # ProjectTab method this normally delegates to.
        _is_bgr = _is_bgr_channel_order(self._current_channel_order())
        if img.ndim == 3:
            C = img.shape[2]
            if C >= 3 and _is_bgr:
                # First three channels are B,G,R -> emit R,G,B; bands 4..N keep
                # their own index (their index IS their identity).
                chans = [img[:, :, 2], img[:, :, 1], img[:, :, 0]]
                for i in range(3, C):
                    chans.append(img[:, :, i])
            else:
                chans = [img[:, :, i] for i in range(C)]
        else:
            chans = [img]  # single-band

        out = []
        for ch in chans:
            a = ch
            # dtype -> float32
            if a.dtype != np.float32:
                a = a.astype(np.float32, copy=False)
            # guarantee C-contiguous (NumPy 2.x: avoid order='C',copy=False combo)
            if not a.flags.c_contiguous:
                a = np.ascontiguousarray(a)
            out.append(a)
        return out


    def _point_pixels(self, filepath, points, img_shape, polygon_data=None):
        """Pixel (col, row) for each POINT -- the rule ProjectTab.process_polygon
        (CSV) uses and the viewer's point marker shows: floor of the point
        scaled from its image_ref_size to the exported frame, NOT clamped
        (a point outside the current crop must be dropped by the caller's
        bounds check, never turned into the nearest edge pixel). Records
        without an image_ref_size fall back to _map_points_scene_to_image."""
        import numpy as np
        cs = str((polygon_data or {}).get('coord_space') or '').lower()
        ref = (polygon_data or {}).get('image_ref_size') or {}
        rw = int(ref.get('w') or 0) if isinstance(ref, dict) else 0
        rh = int(ref.get('h') or 0) if isinstance(ref, dict) else 0
        if cs in ('image', 'pixel') and rw > 0 and rh > 0 and points:
            H, W = int(img_shape[0]), int(img_shape[1])
            a = np.asarray(points, dtype=np.float64).reshape(-1, 2)
            xs = np.floor(a[:, 0] * (W / float(rw))).astype(np.int64)
            ys = np.floor(a[:, 1] * (H / float(rh))).astype(np.int64)
            return list(zip(xs.tolist(), ys.tolist()))
        return self._map_points_scene_to_image(filepath, points, img_shape, polygon_data=polygon_data)

    def _map_points_scene_to_image(self, filepath, points, img_shape, polygon_data=None):
        """
        Map polygon coords -> image pixel coords for the given export image shape.
        
        Priority:
          0) NEW: If polygon_data has coord_space='image' with image_ref_size, scale from ref to target.
             This is the primary path for modern polygons stored after geometric operations.
          1) If viewer exists and coords are scene-based: map scene->item (pixmap) and scale to image size.
          2) Else if polygon_data has 'pixmap_size' (legacy): scale by (img_w/pixmap_w, img_h/pixmap_h).
          3) Else: assume points are already in target image coords (floor+clamp).
        """
        from PyQt5 import QtCore

        if not points or img_shape is None:
            return []

        H = int(img_shape[0])
        W = int(img_shape[1])

        # 0) NEW: Handle coord_space='image' with image_ref_size (modern polygon format)
        # Polygons are now stored in image coordinates with a reference size that represents
        # the effective image size after .ax geometric operations. We just need to scale
        # from that reference size to the actual export image size.
        if polygon_data:
            coord_space = (polygon_data.get('coord_space') or '').lower()
            if coord_space == 'pixel':
                coord_space = 'image'   # legacy shapefile-import alias
            if coord_space == 'image':
                ref = polygon_data.get('image_ref_size') or {}
                ref_w = int(ref.get('w') or 0)
                ref_h = int(ref.get('h') or 0)
                
                if ref_w > 0 and ref_h > 0:
                    # Scale from reference size to export image size
                    sx = float(W) / float(ref_w)
                    sy = float(H) / float(ref_h)
                    
                    out = []
                    for (x, y) in points:
                        xi = int(float(x) * sx)
                        yi = int(float(y) * sy)
                        # Clamp to valid range
                        xi = max(0, min(xi, W - 1))
                        yi = max(0, min(yi, H - 1))
                        out.append((xi, yi))
                    return out
                else:
                    # Reference size not set but coord_space is 'image' - assume already correct
                    out = []
                    for (x, y) in points:
                        xi = int(float(x))
                        yi = int(float(y))
                        xi = max(0, min(xi, W - 1))
                        yi = max(0, min(yi, H - 1))
                        out.append((xi, yi))
                    return out

        # 1) Try live viewer mapping (scene -> item pixmap -> image pixels)
        # This path is used when coord_space is 'scene' or not specified
        #
        # THREAD SAFETY: viewer/_image below are live QGraphicsView/
        # QGraphicsPixmapItem objects. Touching them off the GUI thread is
        # unsafe -- Qt widgets are not thread-safe, and export_csv_data's
        # background worker (_CsvExportWorker) calls this method from a
        # QThread precisely so bulk pixel extraction doesn't block the UI.
        # Skip straight to the offline fallbacks (2/3 below) when not on the
        # GUI thread; every polygon stored in the modern format (coord_space
        # == 'image', branch 0 above) never reaches here at all, so this only
        # affects legacy scene-space polygons exported off-thread, and those
        # still get a coordinate -- just via the pixmap_size/raw-coords path
        # instead of consulting the live viewer.
        app = QtWidgets.QApplication.instance()
        on_gui_thread = app is not None and QtCore.QThread.currentThread() is app.thread()
        viewer = (getattr(self.parent_tab, "get_viewer_by_filepath", lambda _p: None)(filepath)
                  if on_gui_thread else None)
        if not on_gui_thread and points:
            logging.debug(
                "[_map_points_scene_to_image] off GUI thread for %s with legacy "
                "(non-'image') coord_space -- using offline fallback, not the live viewer",
                os.path.basename(filepath))
        if viewer is not None and getattr(viewer, "_image", None) is not None:
            pm = viewer._image.pixmap()
            pw = float(max(1, pm.width()))
            ph = float(max(1, pm.height()))
            sx = W / pw
            sy = H / ph

            out = []
            for (sx_scene, sy_scene) in points:
                p_item = viewer._image.mapFromScene(QtCore.QPointF(float(sx_scene), float(sy_scene)))
                xi = int(p_item.x() * sx)  # floor (no rounding)
                yi = int(p_item.y() * sy)
                if xi < 0: xi = 0
                if yi < 0: yi = 0
                if xi >= W: xi = W - 1
                if yi >= H: yi = H - 1
                out.append((xi, yi))
            return out

        # If a viewer exists but no _image item, fall back to its helper but still floor+clamp.
        if viewer is not None:
            out = []
            for (x, y) in points:
                q = self.parent_tab.scene_to_image_coords(viewer, QtCore.QPointF(float(x), float(y)))
                xi = int(q.x())
                yi = int(q.y())
                if xi < 0: xi = 0
                if yi < 0: yi = 0
                if xi >= W: xi = W - 1
                if yi >= H: yi = H - 1
                out.append((xi, yi))
            return out

        # 2) Offline mapping using stored pixmap size in polygon payload (legacy support)
        if polygon_data:
            pm = polygon_data.get("pixmap_size") or polygon_data.get("pixmap")  # support either key
            if isinstance(pm, (list, tuple)) and len(pm) == 2:
                pix_w = float(pm[0]) if pm[0] else 1.0
                pix_h = float(pm[1]) if pm[1] else 1.0
                sx = W / pix_w
                sy = H / pix_h
                out = []
                for (x, y) in points:
                    xi = int(float(x) * sx)  # floor (no rounding)
                    yi = int(float(y) * sy)
                    if xi < 0: xi = 0
                    if yi < 0: yi = 0
                    if xi >= W: xi = W - 1
                    if yi >= H: yi = H - 1
                    out.append((xi, yi))
                return out

        # 3) Fallback: treat as already in image coords (floor+clamp)
        out = []
        for (x, y) in points:
            xi = int(float(x))
            yi = int(float(y))
            if xi < 0: xi = 0
            if yi < 0: yi = 0
            if xi >= W: xi = W - 1
            if yi >= H: yi = H - 1
            out.append((xi, yi))
        return out


    def populate_polygon_groups(self):
        """The groups of the project, minus those an applied Polygon Manager
        filter left out (the two lists show the same polygons). The selection
        stays."""
        if not hasattr(self.parent(), 'all_polygons'):
            logging.warning("Parent does not have 'all_polygons'. Cannot populate polygon groups.")
            return
        groups = list(self.parent().all_polygons or {})
        pm = getattr(self.parent(), "polygon_manager", None)
        dropped = pm.list_filter_dropped() if pm is not None and hasattr(pm, "list_filter_dropped") else set()
        listed = [g for g in groups if g not in dropped]
        self.polygons.set_rows(listed, left_out=len(groups) - len(listed))

    def get_selected_groups(self):
        return self.polygons.selected()

    def highlight_group(self, group, additive=False, on=True, chosen=None):
        """A polygon was clicked in a viewer, or several taken in a box: select their rows."""
        return self.polygons.highlight(group, additive, on, chosen)

    def refresh_polygon_groups(self):
        """Re-list the groups (the window stays open, so polygons can be added
        or deleted meanwhile), keeping the current selection."""
        self.populate_polygon_groups()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QtCore.QEvent.ActivationChange and self.isActiveWindow():
            try:
                self.refresh_polygon_groups()
            except Exception:
                logging.debug("[ML manager] group refresh failed", exc_info=True)
 
    def _snapshot_polygons_by_group(self, groups):
        """
        Take a deep copy of parent's all_polygons for just the requested groups.
        This makes ML exports immune to any UI clears/deletes that happen later.
        """
        src = getattr(self.parent_tab, "all_polygons", {}) or {}
        # An applied Polygon Manager filter: only the polygons it kept are
        # trained on and exported (their pixels with them).
        from .polygon_manager import polygon_filter
        flt = polygon_filter(self.parent_tab)
        if flt is not None:
            src = flt.keep_polygons({g: src[g] for g in groups if g in src})
        snap = {}
        for g in groups:
            if g in src:
                try:
                    snap[g] = copy.deepcopy(src[g])
                except Exception as e:
                    logging.warning(f"Snapshot failed for group '{g}': {e}; using shallow copy.")
                    # copy each record too: Annotator values are added below
                    snap[g] = {fp: (dict(rec) if isinstance(rec, dict) else rec)
                               for fp, rec in src[g].items()}
            else:
                logging.debug(f"Group '{g}' not present at snapshot time.")
        # Annotator values -> annot_* columns in every CSV built from this
        # snapshot (the records here are copies; all_polygons is untouched).
        if getattr(self.parent_tab, "annotator_store", None) is not None:
            try:
                from .annotator import attach_export_values
                for g, fm in snap.items():
                    for fp, rec in fm.items():
                        attach_export_values(self.parent_tab, g, fp, rec)
            except Exception:
                logging.warning("Annotator values not added to the ML export", exc_info=True)
        return snap
        
    def export_csv_data(self):
        """
        Export REAL pixel values after RAW + .ax (crop/resize/expr) re-application.
        Snapshot polygons up front to avoid races with UI deletes/clears.

        The actual per-pixel extraction runs on a background QThread
        (_CsvExportWorker) so a large export does not freeze the UI -- see
        that class's docstring for why (vectorized gathering + off the GUI
        thread). This method itself stays entirely on the GUI thread for
        every dialog, and BLOCKS until the worker's `finished_export` signal
        fires -- via a local QEventLoop, not a tight Python loop -- so this
        remains a synchronous call from the caller's point of view (the CSV
        is fully written and closed by the time this method returns, exactly
        as before). Qt's event loop keeps running while parked in
        `loop.exec_()`: repaints, the progress dialog's animation, and
        Cancel all keep working. That is the actual freeze fix; blocking the
        CALLER is fine and preserves the existing calling convention
        (test_ml_manager_csv_and_training.py calls this and reads the output
        CSV immediately after it returns).
        """
        try:
            # ---- 1) Pick groups ----------------------------------------------------
            selected_groups = self.get_selected_groups()
            if not selected_groups:
                QtWidgets.QMessageBox.warning(self, "No Groups Selected",
                                              "Please select one or more polygon groups.")
                return

            # Take a stable snapshot BEFORE any dialogs or long work
            polygons_by_group = self._snapshot_polygons_by_group(selected_groups)

            # ---- 2) Extraction mode ------------------------------------------------
            items = ["Average Pixel Value", "All Pixel Values", "All Pixels with Surrounding Window"]
            extraction_mode, ok = QInputDialog.getItem(
                self, "Pixel Extraction Mode", "Select the pixel extraction mode:",
                items, 0, False
            )
            if not ok:
                return

            window_size = None
            if extraction_mode == "All Pixels with Surrounding Window":
                w_items = ["3x3", "5x5"]
                w_choice, ok = QInputDialog.getItem(
                    self, "Window Size Selection", "Select the window size:",
                    w_items, 0, False
                )
                if not ok:
                    return
                window_size = int(w_choice.split("x")[0])

            # The layers over these images: further columns, if they are wanted
            from . import layer_values
            layers, layers_note, n_layers = None, "", 0
            if self.parent_tab is not None and hasattr(self.parent_tab, "_has_layers"):
                n_layers = layer_values.count(self.parent_tab, [fp for by in polygons_by_group.values() for fp in by])
            if n_layers:
                some = f"{n_layers} added layers lie" if n_layers > 1 else "An added layer lies"
                if QtWidgets.QMessageBox.question(
                        self, "Added layers", f"{some} over these images. Export the values of the added layers too?\n\n"
                        "They go into further columns of the same rows: L1_… for the layer on top of an image, L2_… for "
                        "the one below it, and so on.") != QtWidgets.QMessageBox.Yes:
                    n_layers = 0

            # ---- 3) Destination file ----------------------------------------------
            save_path, _ = QFileDialog.getSaveFileName(
                self, "Export CSV Data", "", "CSV Files (*.csv)"
            )
            if not save_path:
                return

            # ---- 4) Collect all (group, filepath) entries from the SNAPSHOT -------
            all_entries = []
            for g in selected_groups:
                for fp in polygons_by_group.get(g, {}).keys():
                    all_entries.append((g, fp))
            if not all_entries:
                QtWidgets.QMessageBox.warning(self, "No Files",
                                              "No files found in the selected groups.")
                return

            import logging

            # Detect export channel layout across files.
            # This only needs the band COUNT, so read it from the TIFF header
            # instead of decoding every file. The previous version called
            # _get_export_image() on each entry purely to look at C, which fully
            # decoded (and cached) every image before extraction had even begun --
            # 3.88 GB per file on hyperspectral scenes.
            def _channel_count_cheap(fp):
                """Band count without decoding pixels, or None if it can't be trusted."""
                try:
                    from .raster_reader import probe
                except Exception:
                    return None
                try:
                    ax = self._load_ax_mods(fp) or {}
                    # These .ax ops append bands, so the header count would be wrong.
                    if (ax.get("band_expression") or ax.get("classification")
                            or ax.get("appended_bands")):
                        return None
                    profile = probe(fp)
                    return profile.count if profile is not None else None
                except Exception:
                    return None

            any_rgb = False
            max_extras = 0
            max_small = 0
            # Band columns by NAME (canopie.band_layout): the union over every
            # file, in order of first appearance. Positional columns
            # ("R, G, B, band_4 ...") made one column mean different bands in
            # different files -- an RGBA file's alpha and another file's
            # expression both landed in band_4.
            from .band_layout import file_band_names
            band_names = []

            def _add_names(nms):
                for nm in nms:
                    if nm not in band_names:
                        band_names.append(nm)

            def _names_of(fp):
                """The bands of a file, () when it cannot be read."""
                C = _channel_count_cheap(fp)
                if C is not None and C > 0:
                    return file_band_names(C)
                img, C = self._get_export_image(fp)
                if img is None or C <= 0:
                    return ()
                lay = self._export_info(fp).get("layout")
                return lay.names() if lay is not None else [f"band_{j + 1}" for j in range(C)]

            for _g, fp in all_entries:
                names = _names_of(fp)
                C = len(names)
                if not C:
                    continue
                _add_names(names)
                if C >= 3:
                    any_rgb = True
                    max_extras = max(max_extras, C - 3)
                else:
                    max_small = max(max_small, C)

            # Headers (kept identical to the original logic)
            if extraction_mode == "Average Pixel Value":
                prefix = ["group_name", "image_file"]
            else:
                prefix = ["group_name", "image_file", "x", "y"]

            channel_names = list(band_names)

            if extraction_mode == "All Pixels with Surrounding Window":
                header = list(prefix)
                for nm in channel_names:
                    for w in range(window_size * window_size):
                        header.append(f"{nm}_w{w}")
            elif extraction_mode == "Average Pixel Value":
                header = list(prefix) + [f"mean_{nm}" for nm in channel_names]
            else:
                header = list(prefix) + channel_names

            # The added layers: L1_<band> ... after the bands of the image
            if n_layers:
                busy = QtWidgets.QProgressDialog("Finding the added layers…", "Cancel", 0, 0, self)
                busy.setWindowModality(QtCore.Qt.WindowModal)
                busy.setMinimumDuration(300)
                got = layer_values.beside(self.parent_tab, [(g, fp, polygons_by_group[g][fp]) for g, fp in all_entries],
                                          busy)
                busy.close()
                if got is None:
                    return
                layers, layers_note = got
            if layers is not None:
                from .canopy_finder import file_band_count
                for number, fp, ax in layers.files():
                    have = layers.bands[number]
                    have += [nm for nm in (_names_of(fp) if ax else file_band_names(file_band_count(fp)))
                             if nm not in have]
                if extraction_mode == "All Pixels with Surrounding Window":
                    header += layers.columns(lambda nm: [f"{nm}_w{w}" for w in range(window_size * window_size)])
                else:
                    header += layers.columns(
                        "mean_{}".format if extraction_mode == "Average Pixel Value" else str)

            # Per-polygon `properties` -> extra trailing columns. The header
            # is a plain list decided BEFORE the worker starts and written
            # verbatim as run()'s first line, so the union has to be taken up
            # front rather than discovered as rows stream out; appended AFTER
            # the existing fixed columns so no existing reader shifts.
            #
            # On a LazyPolygonRecord, .get('properties') triggers
            # _materialise() -- but every one of these polygons is about to
            # have .get("points") read by _process_one_file below, which
            # materialises it anyway, so this front-loads existing I/O rather
            # than adding any.
            prop_keys = collect_polygon_property_keys(iter_polygons_by_group(polygons_by_group))
            header = header + [polygon_property_column(k) for k in prop_keys]

            # ---- 5) Extract + write, on a background thread ------------------------
            progress = QtWidgets.QProgressDialog("Extracting pixels…", "Cancel", 0, len(all_entries), self)
            progress.setWindowModality(QtCore.Qt.WindowModal)
            progress.setMinimumDuration(0)

            self._take_export_refusals()        # this export's refusals only
            worker = _CsvExportWorker(
                self, save_path, all_entries, polygons_by_group,
                extraction_mode, window_size, header, any_rgb, max_extras, max_small,
                prop_keys, band_names=channel_names, layers=layers,
            )

            loop = QtCore.QEventLoop(self)
            result = {}

            def _on_progress(done, total, message):
                progress.setMaximum(max(1, total))
                progress.setValue(done)
                progress.setLabelText(message)

            def _on_finished(success, message, rows_written):
                result["success"] = success
                result["message"] = message
                result["rows_written"] = rows_written
                loop.quit()

            worker.progress.connect(_on_progress)
            worker.finished_export.connect(_on_finished)
            progress.canceled.connect(worker.cancel)

            worker.start()
            loop.exec_()
            progress.close()

            # The worker's own event (finished_export) fires when run() is
            # about to return, but this ensures the QThread has fully
            # stopped (not merely signaled) before its Python object can be
            # garbage-collected -- required by Qt.
            worker.wait()

            if result.get("success"):
                _refused = self._take_export_refusals()
                _msg = result.get("message", "") + self._refusals_note(_refused)
                from .project_tab import _no_rows_text
                _lost = _no_rows_text(worker.lost, "values")
                if _lost:
                    _msg += "\n\n" + _lost
                if layers_note:
                    _msg += "\n\n" + layers_note.replace("; ", "\n")
                if _refused or _lost:
                    QtWidgets.QMessageBox.warning(self, "Export Complete", _msg)
                else:
                    QtWidgets.QMessageBox.information(self, "Export Complete", _msg)
            else:
                QtWidgets.QMessageBox.critical(self, "Export Failed", result.get("message", "Unknown error"))

        except Exception as e:
            import traceback, logging
            logging.exception("CSV export failed")
            QtWidgets.QMessageBox.critical(self, "Export Failed", f"{type(e).__name__}: {e}\n\n{traceback.format_exc()}")


    def _image_type_for(self, filepath, img):
        """
        Try to match ProjectTab's is_rgb / is_thermal flags when can,
        else infer from channel count.
        """
        img_type = "multispectral"
        try:
            viewer = getattr(self.parent_tab, "get_viewer_by_filepath", lambda _p: None)(filepath)
            if viewer and getattr(viewer, "image_data", None):
                if getattr(viewer.image_data, "is_thermal", False):
                    return "thermal"
                if getattr(viewer.image_data, "is_rgb", False):
                    return "rgb"
        except Exception:
            pass
        # Heuristic fallback. Use len(img.shape) rather than img.ndim -- img may
        # be a raster_reader.LazyChannels (large lazily-loaded raster), which
        # defines .shape as a plain (H, W, C) tuple but has no .ndim attribute.
        if img is not None and len(img.shape) == 3 and img.shape[2] >= 3:
            img_type = "rgb"
        return img_type


    def _as_8bit_bgr(self, arr):
        """
        Convert any 2D/3D array (possibly uint16/float) to an 8-bit BGR image safe for JPEG.

        WHOLE-FRAME ONLY. On a lazily-read raster this materialises the entire
        image, so it now refuses rather than trying: for the BCI COG the read
        below asked for 1 band x 50101 x 48031 = 4.48 GiB (and the
        `except` branch's np.asarray fallback asks for exactly the same thing,
        so it cannot rescue itself). Callers that only need crops must use
        _ThumbSource, which reads one polygon's window at a time.

        CHANNEL ORDER: whether the first 3 channels need reversing to become
        BGR depends on how `arr` was actually loaded -- the cv2.imread
        fallback in ProjectTab._get_export_image's _read_raw_any is genuinely
        BGR, but tifffile/raster_reader (the common case -- TIFFs are the
        overwhelming majority of files this app handles) hand back native
        (R,G,B,...) file order. That provenance is tracked on the owning
        ProjectTab as `_last_export_channel_order`, exactly what
        _channels_in_export_order already keys off for every other export
        path. This function used to instead branch on dtype (uint8 -> pass
        through untouched, else -> unconditionally reverse), which has no
        relationship to channel order: it swapped Red and Blue for every
        plain JPEG/PNG thumbnail source (cv2-loaded, genuinely BGR, then
        wrongly left alone) while getting TIFFs right only by the accident of
        them usually being read as float first (see _apply_ax_to_raw's
        unconditional float32 upcast) and hitting the reversing branch.

        Default when provenance is unavailable (no parent_tab, e.g. this
        function called directly in isolation): assume NATIVE order, not BGR.
        This matches _bgr_from_channels' lazy sibling, which is always native
        by construction with no provenance to check -- keeping the two in
        agreement is what test_lazy_thumbnail_crops_match_the_eager_whole_frame_crop
        pins. In real usage this default never actually applies: the sole
        caller (_ThumbSource, from generate_thumbnails) always runs right
        after _get_export_image, which always sets the flag first.
        """
        import numpy as np, cv2
        _order = str(_chan_attr(_chan_attr(self, "parent_tab"),
                                "_last_export_channel_order", "rgb") or "rgb").lower()
        is_bgr = _order == "bgr"
        if arr is None:
            return None
        if hasattr(arr, "read_window"):
            try:
                need = (int(getattr(arr, "width", 0)) * int(getattr(arr, "height", 0))
                        * max(1, len(arr)) * np.dtype(arr.dtype).itemsize)
                if need > _WHOLE_FRAME_VIS_MAX_BYTES:
                    logging.error(
                        "[_as_8bit_bgr] refusing a %.2f GiB whole-frame read for %s; "
                        "use _ThumbSource for per-polygon crops",
                        need / 2**30, getattr(arr, "shape", "?"))
                    return None
            except Exception:
                pass
            try:
                chans = arr.read_window(0, 0, arr.width, arr.height)
                if isinstance(chans, list) and len(chans) > 0:
                    if len(chans) == 1:
                        v = np.asarray(chans[0])
                    else:
                        v = np.dstack([np.asarray(c) for c in chans])
                else:
                    v = np.asarray(arr)
            except Exception as e:
                # NOTE: no `import logging` here. The module already imports it,
                # and a function-local import bound the name for the WHOLE
                # function -- so the size guard above, which logs before this
                # point, died with UnboundLocalError into its own `except` and
                # silently let the 4.48 GiB read proceed anyway.
                logging.warning(f"[_as_8bit_bgr] Failed to materialize LazyChannels: {e}")
                v = np.asarray(arr)
        else:
            v = np.asarray(arr)

        if not hasattr(v, "dtype") or getattr(v, "size", 0) == 0:
            return None

        if v.dtype == np.uint8:
            if v.ndim == 2:
                # 2D has no channel order to get wrong -- promote to BGR for drawing.
                return cv2.cvtColor(v, cv2.COLOR_GRAY2BGR)
            if is_bgr or v.shape[2] < 3:
                return v
            # Native R,G,B(,extras) -> B,G,R for OpenCV; extra bands beyond 3
            # are carried through unchanged, same as _channels_in_export_order.
            idx = [2, 1, 0] + list(range(3, v.shape[2]))
            return np.ascontiguousarray(v[:, :, idx])

        if v.ndim == 2:
            v = cv2.normalize(v.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            return cv2.cvtColor(v, cv2.COLOR_GRAY2BGR)
        else:
            chans = []
            for c in range(v.shape[2]):
                ch = v[:, :, c]
                ch8 = cv2.normalize(ch.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                chans.append(ch8)
            if len(chans) >= 3:
                # Native R,G,B -> B,G,R for OpenCV; already-BGR input (is_bgr)
                # needs no reorder -- just keep the first 3 as given.
                vis = cv2.merge(chans[:3]) if is_bgr else cv2.merge([chans[2], chans[1], chans[0]])
            else:
                vis = cv2.merge(chans)
            # If <3 channels, OpenCV still handles 1/2 channels poorly for color; ensure 3 ch
            if vis.ndim == 2:
                vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
            elif vis.shape[2] == 1:
                vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
            return vis

    def _lazy_bgr_scale(self, arr):
        """Per-channel (lo, hi) for 8-bit conversion of a lazily-read raster.

        _as_8bit_bgr normalises each channel with cv2.NORM_MINMAX, i.e. against
        the WHOLE frame's min/max. Reading crops instead would normalise each
        thumbnail against its own extremes, so every thumbnail would come out
        differently stretched. Fixing the scale once here keeps them mutually
        comparable and keeps the drawn outline colours meaningful.

        The extremes come from LazyChannels.sample_bands -- the same sampler
        the scene-statistics path uses, which prefers a coarse pyramid level
        and otherwise reads a few scattered tile-aligned windows. That is an
        APPROXIMATION of the true frame min/max; the exact value would cost the
        19 GB read this whole change exists to avoid, and this path currently
        produces no thumbnails at all. Eager (small) images keep using
        _as_8bit_bgr and are unaffected.
        """
        import numpy as np
        bands = list(getattr(arr, "_order", None) or range(len(arr)))
        samp = np.asarray(arr.sample_bands(bands, max_bytes=_VIS_SCALE_SAMPLE_BYTES))
        if samp.ndim == 2:
            samp = samp[..., None]
        out = []
        for i in range(samp.shape[2]):
            ch = samp[..., i]
            lo = float(np.nanmin(ch)) if ch.size else 0.0
            hi = float(np.nanmax(ch)) if ch.size else 0.0
            out.append((lo, hi))
        return out


    def _polygons_for_estimate(self, selected_groups, polygons_by_group):
        """[(points, W, H), ...] for ThumbnailOptionsDialog's live estimate.

        Read straight from the snapshot, so the dialog can be shown without
        decoding a single image. The frame comes from each record's own
        `image_ref_size` -- the basis its points are stored in -- rather than
        from the export image, which is not loaded until after the dialog
        closes. On the projects this matters for the two are the same full
        raster anyway, and the readout is labelled an estimate.
        """
        out = []
        for group_name in selected_groups:
            for _fp, pdata in (polygons_by_group.get(group_name, {}) or {}).items():
                raw_pts = (pdata or {}).get("points") or []
                if not raw_pts:
                    continue
                ref = (pdata.get("image_ref_size") or {}) if isinstance(pdata, dict) else {}
                try:
                    W = int(ref.get("w") or 0)
                    H = int(ref.get("h") or 0)
                except Exception:
                    W = H = 0

                # Same normalisation the generation loop below uses.
                first = raw_pts[0]
                if isinstance(first, (list, tuple)) and len(first) == 2 \
                        and not isinstance(first[0], (list, tuple)):
                    rings = [raw_pts]
                elif isinstance(first, (list, tuple)) and len(first) == 2 \
                        and isinstance(first[0], (list, tuple)):
                    rings = raw_pts
                else:
                    parsed = self.parse_polygon_points(raw_pts)
                    rings = [parsed] if parsed else []

                for ring in rings:
                    pts = self.parse_polygon_points(ring)
                    if pts:
                        out.append(([(float(p[0]), float(p[1])) for p in pts],
                                    W or 10 ** 7, H or 10 ** 7))
        return out

    def _render_thumbnail_outputs(self, src, pts_img, x0, y0, new_w, new_h,
                                  W, H, color, opts, base_name):
        """Render one polygon's output image(s). Returns [(filename, array), ...].

        Deliberately does no I/O and shows no dialogs, so the whole feature --
        the legacy single-thumbnail path, the outline toggle, and the tiling
        grid -- is testable headlessly. generate_thumbnails just writes what
        this returns.

        Two paths:

        * tiling OFF -- exactly what generate_thumbnails did before the options
          dialog existed: crop, draw the outline, resize to thumbnail_size. The
          only change is that the drawing step is now skippable. With default
          options this is byte-identical to the old output.
        * tiling ON  -- the crop window is first grown to a whole number of
          tiles (see _grow_to_tile_grid), read in ONE _ThumbSource.crop call,
          optionally outlined, then sliced in memory. Tiles are written at
          their native size; thumbnail_size does not apply to them, which is
          why the dialog disables those spin boxes.

        Tile files are named `{base}_r{row:02d}c{col:02d}{ext}` -- zero-padded
        so a plain lexical sort is row-major order even past 10 rows or columns,
        which matters when these feed a training pipeline that globs the folder.
        """
        import os, numpy as np, cv2

        thickness = LEGACY_OUTLINE_THICKNESS
        draw_outline = bool(opts.get("draw_outline", True))
        tile_enabled = bool(opts.get("tile_enabled", False))
        tile_size = int(opts.get("tile_size", 256) or 256)
        tiles_inside_only = bool(opts.get("tiles_inside_only", False))
        # A fully-inside tile has nothing to mask; if both flags are somehow
        # set (the dialog itself keeps them mutually exclusive, but this is
        # also called directly by tests/scripts), the stricter guarantee wins
        # and no mask is written.
        allow_na = bool(opts.get("allow_na", False)) and not tiles_inside_only

        def _draw(canvas, ox, oy):
            if not draw_outline:
                return
            adj = [[int(round(px - ox)), int(round(py - oy))] for (px, py) in pts_img]
            adj_np = np.array([adj], dtype=np.int32)
            if len(adj) >= 3:
                cv2.polylines(canvas, [adj_np], isClosed=True, color=color,
                              thickness=thickness)
            else:
                (px, py) = adj[0]
                cv2.rectangle(canvas, (px - 2, py - 2), (px + 2, py + 2), color,
                              thickness=thickness)

        root, ext = os.path.splitext(base_name)

        if not tile_enabled:
            crop = src.crop(x0, y0, new_w, new_h)
            if crop is None or crop.size == 0:
                return []
            _draw(crop, x0, y0)
            thumb = cv2.resize(crop, tuple(opts.get("thumbnail_size",
                                                    LEGACY_THUMBNAIL_SIZE)),
                               interpolation=cv2.INTER_AREA)
            return [(base_name, thumb)]

        # --- tiled path -------------------------------------------------
        gx, gy, gw, gh = _grow_to_tile_grid(x0, y0, new_w, new_h, tile_size, W, H)
        crop = src.crop(gx, gy, gw, gh)          # ONE read for the whole grid
        if crop is None or crop.size == 0:
            return []
        _draw(crop, gx, gy)

        # "Only tiles fully inside the polygon" is a FILTER over the same grid,
        # not a different grid: a kept tile keeps its (row, col), so the names
        # stay positionally meaningful and simply have gaps where a square
        # crossed the outline. A polygon narrower than one tile keeps nothing,
        # which is the point of the option -- the dialog's estimate says how
        # many polygons that silences before the run starts.
        keep = None
        if tiles_inside_only:
            keep = _tiles_fully_inside(pts_img, gx, gy, gw, gh, tile_size)

        # Allow NA is the opposite answer to the same question: keep a tile as
        # soon as it touches the polygon at all (dropping only the tiles with
        # ZERO overlap), and instead of dropping the rest, ship a same-named
        # `_mask.png` next to it (255 = inside the polygon, 0 = NA) so a
        # training loader can mask the loss / ignore those pixels. The tile
        # IMAGE itself is left byte-for-byte as read -- there is no way to
        # represent NA in an 8-bit BGR JPEG pixel, and baking a sentinel color
        # in would get smeared by JPEG's own lossy compression right at the
        # polygon boundary, which is exactly where it would need to be exact.
        na_keep = na_raster = None
        if allow_na:
            na_keep, na_raster = _tile_na_coverage(pts_img, gx, gy, gw, gh, tile_size)

        crop_tiles = _tile_grid(crop, tile_size)
        # na_raster is built at exactly (gh, gw) -- the same source _tile_grid
        # slices `crop` from -- so tiling it with the identical tile_size
        # yields tiles in the same row-major (r, c) order and count; zip keeps
        # the two in lockstep without re-deriving _tile_grid's own padding.
        mask_tiles = (_tile_grid(na_raster, tile_size) if na_raster is not None
                      else itertools.repeat((None, None, None)))

        out = []
        for (r, c, tile), (mr, mc, mtile) in zip(crop_tiles, mask_tiles):
            if keep is not None:
                if r >= keep.shape[0] or c >= keep.shape[1] or not keep[r, c]:
                    continue
            if na_keep is not None:
                if r >= na_keep.shape[0] or c >= na_keep.shape[1] or not na_keep[r, c]:
                    continue
            tile_root = f"{root}_r{r:02d}c{c:02d}"
            out.append((f"{tile_root}{ext}", tile))
            if mtile is not None:
                out.append((f"{tile_root}_mask.png", mtile))
        return out

    def generate_thumbnails(self):
        """
        Thumbnails from the same export image (RAW + .ax scientific steps),
        cropped around each polygon with the same zoom-out parameters used in ProjectTab.
        Uses a snapshot of polygons to avoid concurrent wipes.

        Output size, outline and tiling come from ThumbnailOptionsDialog, whose
        defaults reproduce the previous hardcoded behaviour exactly.
        """
        selected_groups = self.get_selected_groups()
        if not selected_groups:
            QtWidgets.QMessageBox.warning(self, "No Groups Selected", "Please select one or more polygon groups.")
            return

        # Snapshot BEFORE dialogs/IO
        polygons_by_group = self._snapshot_polygons_by_group(selected_groups)

        save_dir = QtWidgets.QFileDialog.getExistingDirectory(self, "Select Folder for Thumbnails")
        if not save_dir:
            return

        from .thumbnail_options_dialog import ThumbnailOptionsDialog
        dlg = ThumbnailOptionsDialog(
            self._polygons_for_estimate(selected_groups, polygons_by_group), self)
        if dlg.exec_() != QtWidgets.QDialog.Accepted:
            return
        opts = dlg.get_options()
        zoom_factor = float(opts.get("zoom_factor", LEGACY_ZOOM_FACTOR))

        import os, numpy as np, cv2, logging

        # Helper to get name builder
        build_name = getattr(self.parent_tab, "construct_thumbnail_name", None)

        # Polygon `properties` -> thumbnail_properties.csv sidecar. Always
        # written (see _write_thumbnail_sidecar_csv's docstring) -- keys are
        # fixed up front, one value-list build per polygon (not per tile),
        # so this never touches the per-tile render path below.
        prop_keys = collect_polygon_property_keys(iter_polygons_by_group(polygons_by_group))
        thumb_records, names = [], set()
        self._new_run()

        for group_name in selected_groups:
            file_polygons = polygons_by_group.get(group_name, {})
            for filepath, pdata in file_polygons.items():
                raw_pts = pdata.get("points", [])
                if not raw_pts:
                    continue

                # Make a list of polygons: [[(x,y),...], [(x,y),...], ...]
                if isinstance(raw_pts[0], (list, tuple)) and len(raw_pts[0]) == 2 and not isinstance(raw_pts[0][0], (list, tuple)):
                    polys = [raw_pts]  # single polygon/point
                elif isinstance(raw_pts[0], (list, tuple)) and len(raw_pts[0]) == 2 and isinstance(raw_pts[0][0], (list, tuple)):
                    polys = raw_pts     # already list of polygons
                else:
                    parsed = self.parse_polygon_points(raw_pts)
                    polys = [parsed] if parsed else []
                if not polys:
                    self._lose(group_name, filepath, pdata, "its points are not valid")
                    continue

                # Export image (includes rotate/crop/resize/expr)
                img, _ = self._get_export_image(filepath)
                if img is None:
                    logging.warning(f"Could not load image at {filepath}")
                    self._lose(group_name, filepath, pdata, self._why_no_image(filepath))
                    continue
                H, W = img.shape[:2]

                # Determine image type for color
                image_type = self._image_type_for(filepath, img)
                if image_type == "rgb":
                    color = (255, 0, 0)     # red
                elif image_type == "thermal":
                    color = (0, 255, 255)   # yellow
                else:
                    color = (0, 255, 0)     # green

                # Per-polygon 8-bit BGR crop source. For an eager array this is
                # the same whole-frame preview as before; for a lazily-read
                # raster it reads one polygon's window at a time instead of
                # materialising 4.48 GiB per band. See _ThumbSource.
                try:
                    src, why = _ThumbSource(self, img), "no picture can be made of its image"
                except Exception as e:
                    src, why = None, e
                if src is None or not src.ok:
                    logging.warning("Could not build a preview for %s", filepath)
                    self._lose(group_name, filepath, pdata, why)
                    continue

                # Loop over polygons in this file
                for idx, poly in enumerate(polys, start=1):
                    parsed = self.parse_polygon_points(poly)
                    if not parsed:
                        self._lose(group_name, filepath, pdata, "its points are not valid")
                        continue
                    if self._lies_outside(parsed, pdata, W, H):
                        self._lose(group_name, filepath, pdata, "it lies outside the image")
                        continue

                    # Map to export-image pixel coords (viewer-independent)
                    pts_img = self._map_points_scene_to_image(filepath, parsed, img.shape, polygon_data=pdata)
                    if not pts_img:
                        continue

                    # Handle the single-point case by giving it a tiny bbox first
                    if len(pts_img) == 1:
                        xi, yi = pts_img[0]
                        xi = max(0, min(W-1, int(round(xi))))
                        yi = max(0, min(H-1, int(round(yi))))
                        x, y, w, h = xi, yi, 1, 1
                    else:
                        pts_np = np.array(pts_img, dtype=np.int32)
                        x, y, w, h = cv2.boundingRect(pts_np)

                    # Zoom-out bbox
                    cx = x + w / 2.0
                    cy = y + h / 2.0
                    new_w = int(round(w * zoom_factor))
                    new_h = int(round(h * zoom_factor))
                    new_w = max(16, new_w)
                    new_h = max(16, new_h)

                    x0 = int(round(cx - new_w / 2.0))
                    y0 = int(round(cy - new_h / 2.0))
                    x0 = max(0, min(x0, W - new_w))
                    y0 = max(0, min(y0, H - new_h))

                    # Build output filename. construct_thumbnail_name is called
                    # exactly as before -- neither of its two near-identical
                    # definitions in project_tab is touched; any tile suffix is
                    # appended here instead.
                    if callable(build_name):
                        base_name = build_name(group_name, filepath, image_type=image_type)
                        if len(polys) > 1:
                            root, ext = os.path.splitext(base_name)
                            out_name = f"{root}_p{idx}{ext}"
                        else:
                            out_name = base_name
                    else:
                        stem = os.path.splitext(os.path.basename(filepath))[0]
                        suffix = f"_p{idx}" if len(polys) > 1 else ""
                        out_name = f"{group_name}_{stem}{suffix}.jpg"
                    out_name = _own_name(out_name, filepath, names)

                    # Fetched once per polygon, not per tile -- never touches
                    # the per-tile render loop just below.
                    prop_vals = polygon_property_values(pdata, prop_keys) if prop_keys else []

                    try:
                        for fname, image in self._render_thumbnail_outputs(
                                src, pts_img, x0, y0, new_w, new_h, W, H,
                                color, opts, out_name):
                            out_path = os.path.join(save_dir, fname)
                            if not cv2.imwrite(out_path, image):
                                logging.error(f"Failed to write thumbnail: {out_path}")
                                self._lose(group_name, filepath, pdata, f"{fname} could not be written")
                            else:
                                thumb_records.append((fname, group_name, filepath, idx, prop_vals))
                    except Exception as e:                 # (its part of the image cannot be read)
                        self._lose(group_name, filepath, pdata, e)

        lost = self._left_out("thumbnail")
        try:
            sidecar_path = os.path.join(save_dir, "thumbnail_properties.csv")
            _write_thumbnail_sidecar_csv(sidecar_path, prop_keys, thumb_records)
        except Exception as e:
            logging.exception("[thumbnails] failed to write thumbnail_properties.csv sidecar")
            lost += f"\n\nthumbnail_properties.csv could not be written: {e}"
        self._tell("Thumbnails Generated", f"Saved in {save_dir}", lost)

    def _normalize_to_polygons(self, raw_pts):
        """
        Return a list of polygons (each polygon = list[(x,y)]).
        Accepts:
          - single polygon as list[(x,y)] or list[{'x','y'}]
          - list of polygons [[(x,y)...], [(x,y)...], ...]
          - single point [(x,y)] or {'x':...,'y':...}
          - list of individual points [[x1,y1], [x2,y2], ...] - each becomes a 1-point polygon
        """
        def _looks_like_polygon(seq):
            """Check if seq looks like a polygon (list of (x,y) pairs where each pair is a list/tuple)"""
            return isinstance(seq, (list, tuple)) and len(seq) > 0 and \
                   all(isinstance(p, (list, tuple)) and len(p) == 2 for p in seq)
        
        def _looks_like_dict_points(seq):
            """Check if seq is a list of dict points [{'x':..,'y':..}, ...]"""
            return isinstance(seq, (list, tuple)) and len(seq) > 0 and \
                   all(isinstance(p, dict) and 'x' in p and 'y' in p for p in seq)

        if not raw_pts:
            return []

        # Case 1: list of polygons [[(x,y)...], [(x,y)...], ...]
        # Check if first element looks like a polygon (list of coordinate pairs)
        if isinstance(raw_pts, (list, tuple)) and len(raw_pts) > 0 and _looks_like_polygon(raw_pts[0]):
            polys = []
            for p in raw_pts:
                parsed = self.parse_polygon_points(p)
                if parsed:
                    polys.append(parsed)
            return polys

        # Case 2: list of dict points [{'x':..,'y':..}, ...] - treat each as individual point
        if _looks_like_dict_points(raw_pts):
            # Each dict is a single point -> each becomes a 1-point "polygon"
            polys = []
            for pt in raw_pts:
                polys.append([[pt['x'], pt['y']]])
            return polys

        # Case 3: list of coordinate pairs [[x1,y1], [x2,y2], ...]
        # This is ambiguous - could be one polygon OR multiple individual points
        # Heuristic: if there are many "vertices" that are far apart, treat as individual points
        if _looks_like_polygon(raw_pts):
            # Check if this looks like individual points (scattered) vs a polygon (connected)
            # If only 1-2 points, definitely individual points
            if len(raw_pts) <= 2:
                return [[[p[0], p[1]]] for p in raw_pts]  # Each point becomes its own polygon
            
            # For 3+ points: try to detect if it's meant to be a polygon or individual points
            # A true polygon typically has vertices close together forming a connected shape
            # Individual points are typically scattered (training data points)
            # 
            # Heuristic: Use the point structure stored in the JSON
            # If it came from polygon drawing, it's likely a polygon
            # If it came from point clicking, each point should be separate
            #
            # For now, treat as a single polygon (original behavior for backward compatibility)
            # The caller should use a different structure for individual points
            parsed = self.parse_polygon_points(raw_pts)
            return [parsed] if parsed else []

        # Case 4: single dict point {'x':..,'y':..}
        if isinstance(raw_pts, dict) and 'x' in raw_pts and 'y' in raw_pts:
            return [[[raw_pts['x'], raw_pts['y']]]]

        # Fallback: try to parse as single polygon
        parsed = self.parse_polygon_points(raw_pts)
        return [parsed] if parsed else []

    def generate_segmentation_images(self):
        """
        Segmentation masks (16-bit) using ONLY geometric .ax operations (rotate/crop/resize).
        
        Uses geometry-only export to ensure mask dimensions match where polygons were drawn,
        without histogram matching or band expressions that could cause misalignment.
        Uses a snapshot of polygons to avoid concurrent wipes.
        """
        selected_groups = self.get_selected_groups()
        if not selected_groups:
            QtWidgets.QMessageBox.warning(self, "No Groups Selected", "Please select one or more polygon groups.")
            return

        # Snapshot BEFORE dialogs/IO
        polygons_by_group = self._snapshot_polygons_by_group(selected_groups)

        save_dir = QtWidgets.QFileDialog.getExistingDirectory(self, "Select Folder for Segmentation Masks and CSV")
        if not save_dir:
            return

        import os, numpy as np, cv2, logging, csv

        self._new_run()
        names = set()
        filepath_to_polygons = {}
        for g in selected_groups:
            for fp, pdata in polygons_by_group.get(g, {}).items():
                if fp not in filepath_to_polygons:
                    filepath_to_polygons[fp] = []
                pts = pdata.get('points', [])
                if not pts:
                    continue
                # normalize to list-of-polygons
                if isinstance(pts[0], (list, tuple)) and isinstance(pts[0][0], list):
                    for poly in pts:
                        filepath_to_polygons[fp].append((g, poly))
                else:
                    filepath_to_polygons[fp].append((g, pts))

        # Header must be finalized before the first polygon is written below,
        # so the property-key union across every polygon in this export has
        # to be taken up front -- same constraint as export_csv_data's own
        # header pre-pass. Polygons with no 'properties' key (every
        # hand-drawn one) or a different key set than their neighbors are
        # handled the same way there: gaps come back as ''.
        prop_keys = collect_polygon_property_keys(iter_polygons_by_group(polygons_by_group))
        prop_cols = [polygon_property_column(k) for k in prop_keys]

        csv_path = os.path.join(save_dir, "segmentation_labels.csv")
        try:
            with open(csv_path, 'w', newline='', encoding='utf-8') as csvfile:
                W = csv.writer(csvfile)
                W.writerow(['object_id', 'group_name', 'image_file', 'polygon_index'] + prop_cols)

                for filepath, polys in filepath_to_polygons.items():
                    # Geometry-only dimensions, so the mask matches the frame
                    # polygons were drawn in (no histogram matching or band
                    # expressions, which could misalign it).
                    #
                    # ONLY THE SHAPE IS NEEDED -- not one pixel of this image is
                    # ever read below. Obtaining it via _get_geometry_only_image
                    # called _load_raw_image, i.e. tifffile.asarray() over the
                    # whole file: 17.93 GiB for the BCI COG on a 15.7 GiB
                    # machine, then float32 on top of that. It could not
                    # succeed, and all of it was discarded.
                    try:
                        shape, why = self._geometry_only_shape(filepath), None
                    except Exception as e:
                        shape, why = None, e
                    if shape is None:
                        logging.warning(f"Could not open image at {filepath}")
                        for g, _pts in polys:
                            self._lose(g, filepath, polygons_by_group[g][filepath], why or self._why_no_image(filepath))
                        continue
                    H, Wimg, Cimg = shape

                    # --- pass 1: map every polygon and emit its CSV row -------
                    # Separated from rasterising so a mask too large to hold in
                    # memory can be drawn strip by strip below without mapping
                    # the polygons again per strip.
                    shapes = []          # (label, pts_img)
                    label = 1
                    poly_idx = 1
                    for group_name, poly_points in polys:
                        # map without viewer, using SNAPSHOT payload
                        pdata = polygons_by_group.get(group_name, {}).get(filepath, {})
                        parsed, at = self.parse_polygon_points(poly_points), []
                        if parsed and str(pdata.get("type", "")).lower() == "point":     # (each point of a set is a pixel)
                            at = [[(x, y)] for x, y in self._point_pixels(
                                filepath, parsed, (H, Wimg, Cimg), polygon_data=pdata) if 0 <= x < Wimg and 0 <= y < H]
                        elif parsed and not self._lies_outside(parsed, pdata, Wimg, H):
                            at = [self._map_points_scene_to_image(
                                filepath, parsed, (H, Wimg, Cimg), polygon_data=pdata)]
                        if not at:
                            self._lose(group_name, filepath, pdata,
                                       "it lies outside the image" if parsed else "its points are not valid")
                            continue
                        shapes += [(label, pts) for pts in at]
                        W.writerow([label, group_name, filepath, poly_idx]
                                   + polygon_property_values(pdata, prop_keys))
                        label += 1
                        poly_idx += 1

                    # --- pass 2: rasterise ------------------------------------
                    stem, why = os.path.splitext(os.path.basename(filepath))[0], ""
                    if H * Wimg <= _MASK_PNG_MAX_PIXELS:
                        mask = np.zeros((H, Wimg), dtype=np.uint16)
                        for lbl, pts_img in shapes:
                            _fill_mask_shape(mask, pts_img, lbl, H, Wimg)
                        out = os.path.join(save_dir, _own_name(f"{stem}_mask.png", filepath, names))
                        if not cv2.imwrite(out, mask):
                            why = f"{os.path.basename(out)} could not be written"
                    else:
                        # Past OpenCV's CV_IO_MAX_IMAGE_PIXELS cv2.imwrite
                        # cannot encode a PNG at all, whatever the memory
                        # budget -- the BCI COG's mask is 2.41 Gpx, 2.24x the
                        # cap. Full resolution still matters (a segmentation
                        # mask has to align pixel-for-pixel with the source),
                        # so it is written as a tiled BigTIFF instead.
                        out = os.path.join(save_dir, _own_name(f"{stem}_mask.tif", filepath, names))
                        try:
                            _write_mask_tiled(out, H, Wimg, shapes)
                            logging.info("[segmentation] %s: %d x %d exceeds the PNG "
                                         "pixel cap; wrote tiled TIFF %s",
                                         stem, Wimg, H, os.path.basename(out))
                        except Exception as e:
                            why = e
                    if why:
                        logging.error(f"Failed to write mask {out}: {why}")
                        for g, _pts in polys:
                            self._lose(g, filepath, polygons_by_group[g][filepath], why)
        except Exception as e:
            logging.critical(f"Failed to write segmentation CSV/masks: {e}")
            QMessageBox.critical(self, "Export Failed", f"Error exporting segmentation:\n{e}")
            return

        self._tell("Done", f"Masks + CSV saved to:\n{save_dir}", self._left_out("mask"))


    def parse_polygon_points(self, poly_points):
        """Parse polygon points into a list of [x, y] lists."""
        parsed_points = []
        try:
            if isinstance(poly_points, list):
                if all(isinstance(p, (list, tuple)) and len(p) == 2 for p in poly_points):
                    parsed_points = [list(p) for p in poly_points]
                elif all(isinstance(p, dict) and 'x' in p and 'y' in p for p in poly_points):
                    parsed_points = [[p['x'], p['y']] for p in poly_points]
                else:
                    return None
            elif isinstance(poly_points, dict):
                if 'x' in poly_points and 'y' in poly_points:
                    parsed_points = [[poly_points['x'], poly_points['y']]]
                else:
                    return None
            else:
                return None
            return parsed_points
        except Exception as e:
            logging.error(f"Error parsing polygon points: {e}")
            return None

    def get_group_name(self, filepath, selected_groups):
        for group_name in selected_groups:
            if filepath in self.parent_tab.all_polygons.get(group_name, {}):
                return group_name
        return "Unknown"
       


class RootOffsetDialog(QDialog):
    # Define a custom signal that emits the new offset value
    offset_changed = pyqtSignal(int)

    def __init__(self, current_offset, parent=None):
        super(RootOffsetDialog, self).__init__(parent)
        self.setWindowTitle("Set Root Offset")
        self.resize(400, 150)

        # Ensure the dialog is non-modal
        self.setModal(False)

        # Main Layout
        main_layout = QVBoxLayout()
        self.setLayout(main_layout)

        # Instruction Label
        instruction_label = QLabel("Adjust root offset using the slider or the buttons below:")
        main_layout.addWidget(instruction_label)

        # Horizontal Layout for Slider and Buttons
        slider_layout = QHBoxLayout()
        main_layout.addLayout(slider_layout)

        # Previous Button
        self.prev_button = QPushButton("Previous")
        self.prev_button.setToolTip("Decrease offset by 1")
        self.prev_button.clicked.connect(self.decrement_offset)
        slider_layout.addWidget(self.prev_button)

        # Slider Configuration
        self.offset_slider = QSlider(Qt.Horizontal)
        self.offset_slider.setRange(-1000, 1000)
        self.offset_slider.setValue(current_offset)
        self.offset_slider.setTickInterval(20)
        self.offset_slider.setTickPosition(QSlider.TicksBelow)
        self.offset_slider.setSingleStep(1)
        slider_layout.addWidget(self.offset_slider)

        # Next Button
        self.next_button = QPushButton("Next")
        self.next_button.setToolTip("Increase offset by 1")
        self.next_button.clicked.connect(self.increment_offset)
        slider_layout.addWidget(self.next_button)

        # Display Current Value
        self.value_label = QLabel(f"Current Offset: {current_offset}")
        main_layout.addWidget(self.value_label)

        # Connect the slider's valueChanged signal to update the label and button states
        self.offset_slider.valueChanged.connect(self.on_slider_value_changed)

        # Connect the slider's sliderReleased signal to emit the offset_changed signal
        self.offset_slider.sliderReleased.connect(self.on_slider_released)

        # Initialize button states based on current_offset
        self.update_button_states(current_offset)

        # Initialize Debounce Timer for Button Clicks Only
        self.debounce_timer = QTimer()
        self.debounce_timer.setInterval(300)  # 300 ms debounce interval
        self.debounce_timer.setSingleShot(True)
        self.debounce_timer.timeout.connect(self.emit_offset_changed)

        # Store the latest offset value to emit after debounce
        self.latest_offset = current_offset

        # Click Counter for Button Clicks
        self.click_count = 0
        self.max_clicks = 3  # Maximum allowed rapid clicks

    def on_slider_value_changed(self, value):
        self.value_label.setText(f"Current Offset: {value}")
        self.update_button_states(value)
        self.latest_offset = value

    def on_slider_released(self):
        value = self.offset_slider.value()
        self.latest_offset = value
        self.offset_changed.emit(value)
        self.click_count = 0

    def emit_offset_changed(self):
        self.offset_changed.emit(self.latest_offset)
        self.click_count = 0

    def increment_offset(self):
        current_value = self.offset_slider.value()
        if current_value < self.offset_slider.maximum():
            new_value = current_value + 1
            self.offset_slider.setValue(new_value)
            self.latest_offset = new_value
            self.handle_button_click()

    def decrement_offset(self):
        current_value = self.offset_slider.value()
        if current_value > self.offset_slider.minimum():
            new_value = current_value - 1
            self.offset_slider.setValue(new_value)
            self.latest_offset = new_value
            self.handle_button_click()

    def handle_button_click(self):
        self.click_count += 1
        if self.click_count > self.max_clicks:
            return
        self.debounce_timer.start()

    def update_button_states(self, current_value):
        self.prev_button.setEnabled(current_value > self.offset_slider.minimum())
        self.next_button.setEnabled(current_value < self.offset_slider.maximum())


class CollapsibleBox(QtWidgets.QWidget):
    def __init__(self, title="", parent=None):
        super(CollapsibleBox, self).__init__(parent)
        
        self.toggle_button = QtWidgets.QToolButton(text=title, checkable=True, checked=False)
        self.toggle_button.setStyleSheet("QToolButton { border: none; font-weight: bold; }")
        self.toggle_button.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.toggle_button.setArrowType(QtCore.Qt.RightArrow)
        self.toggle_button.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        self.toggle_button.toggled.connect(self._on_toggled)

        self.content_area = QtWidgets.QWidget()
        self.content_area.setVisible(False)
        
        self.main_layout = QtWidgets.QVBoxLayout(self)
        self.main_layout.setSpacing(0)
        self.main_layout.setContentsMargins(0, 0, 0, 0)
        self.main_layout.addWidget(self.toggle_button)
        self.main_layout.addWidget(self.content_area)
        
        self.content_layout = QtWidgets.QVBoxLayout(self.content_area)

    def _on_toggled(self, checked):
        self.toggle_button.setArrowType(QtCore.Qt.DownArrow if checked else QtCore.Qt.RightArrow)
        self.content_area.setVisible(checked)

class AnalysisOptionsDialog(QtWidgets.QDialog):
    """
    Export / Analysis options dialog.

    Adds a Band-math section where users can define indices with expressions
    using b1..bN (b1=Red, b2=Green, b3=Blue, extras continue as b4...).
    Parses either JSON or simple lines like:  GCC=b2/(b1+b2+b3)
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Export / Analysis Options")
        self.resize(560, 600)

        # Apply custom styling for "Dark Green" ticks/arrows and "Gold" highlights
        # Note: "Gold tick" logic applied to checkboxes.
        # "Arrows dark green" applied to ToolButtons via color.
        self.setStyleSheet("""
            QDialog {
                background-color: #f0f0f0;
            }
            QCheckBox::indicator:checked {
                background-color: #FFD700; 
                border: 1px solid #006400;
            }
            QCheckBox::indicator:unchecked {
                background-color: white; 
                border: 1px solid gray;
            }
            QToolButton {
                color: #006400; /* Dark Green text/arrow */
                font-weight: bold;
                font-size: 11pt;
            }
            QGroupBox {
                font-weight: bold;
                color: #006400;
            }
        """)

        # Main layout: Scroll area to handle expanded groups
        main_layout = QtWidgets.QVBoxLayout(self)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        container = QtWidgets.QWidget()
        vbox = QtWidgets.QVBoxLayout(container)
        vbox.setContentsMargins(5, 5, 5, 5)
        
        scroll.setWidget(container)
        main_layout.addWidget(scroll)

        # --- Statistics (Collapsible) ---
        stats_group = CollapsibleBox("Statistics to compute")
        st_layout   = stats_group.content_layout

        self.chk_mean   = QtWidgets.QCheckBox("Mean")
        self.chk_median = QtWidgets.QCheckBox("Median")
        self.chk_std    = QtWidgets.QCheckBox("Standard deviation")
        self.chk_quant  = QtWidgets.QCheckBox("Quantiles (comma list)")
        self.le_quant   = QtWidgets.QLineEdit("5,25,50,75,95")          
        
        self.chk_count01 = QtWidgets.QCheckBox("Count 0/1 (if array is binary or classification masks 0,1,2,3 and so on)")
        self.chk_count01.setChecked(False)

        # NEW: Scene-wide statistics checkboxes
        self.chk_scene_mean   = QtWidgets.QCheckBox("Scene Mean (Full Image)")
        self.chk_scene_median = QtWidgets.QCheckBox("Scene Median (Full Image)")
        self.chk_scene_std    = QtWidgets.QCheckBox("Scene Std Dev (Full Image)")
        
        self.chk_scene_mean.setChecked(True)
        self.chk_scene_median.setChecked(True)
        self.chk_scene_std.setChecked(True)

        # Defaults
        self.chk_mean.setChecked(True)
        self.chk_median.setChecked(True)
        self.chk_std.setChecked(True)
        self.chk_quant.setChecked(True)
        self.le_quant.setEnabled(True)
        self.chk_quant.toggled.connect(self.le_quant.setEnabled)

        for w in (self.chk_mean, self.chk_median, self.chk_std, self.chk_quant, self.le_quant, self.chk_count01,
                  self.chk_scene_mean, self.chk_scene_median, self.chk_scene_std):
            st_layout.addWidget(w)
            
        # By default, expand stats
        stats_group.toggle_button.setChecked(True)
        vbox.addWidget(stats_group)

        # --- Polygon Options (Collapsible) ---
        extra_group  = CollapsibleBox("Polygon Options")
        extra_layout = QtWidgets.QGridLayout()
        extra_group.content_layout.addLayout(extra_layout)

        self.chk_shrink = QtWidgets.QCheckBox("Shrink / Swell polygons")
        self.sp_factor  = QtWidgets.QDoubleSpinBox()
        self.sp_factor.setRange(0.0, 1.0)
        self.sp_factor.setSingleStep(0.01)
        self.sp_factor.setValue(0.07)
        self.cmb_dir    = QtWidgets.QComboBox()
        self.cmb_dir.addItems(["Shrink", "Swell"])

        self.chk_shrink.setChecked(False)
        self.sp_factor.setEnabled(True)
        self.cmb_dir.setEnabled(True)
        self.chk_shrink.toggled.connect(lambda b: (self.sp_factor.setEnabled(b), self.cmb_dir.setEnabled(b)))

        self.chk_export_mod_polys = QtWidgets.QCheckBox("Export modified polygons JSON")
        self.chk_export_mod_polys.setChecked(False)

        self.chk_exif = QtWidgets.QCheckBox("Include EXIF metadata")
        self.chk_exif.setChecked(False)

        extra_layout.addWidget(self.chk_shrink, 0, 0, 1, 2)
        extra_layout.addWidget(QtWidgets.QLabel("Factor:"), 1, 0)
        extra_layout.addWidget(self.sp_factor, 1, 1)
        extra_layout.addWidget(self.cmb_dir,   2, 0, 1, 2)
        extra_layout.addWidget(self.chk_export_mod_polys, 3, 0, 1, 2)
        extra_layout.addWidget(self.chk_exif,  4, 0, 1, 2)

        vbox.addWidget(extra_group)

        # --- Image Options (Collapsible) ---
        # Was: Channel-math indices
        # Merged NoData UI + RF Checkbox + BandMath here
        img_opts_group  = CollapsibleBox("Image Options")
        img_opts_layout = img_opts_group.content_layout

        # The layers added over the images (layer_values.py)
        n_layers = 0
        try:
            from . import layer_values
            n_layers = layer_values.count(parent) if hasattr(parent, "_has_layers") else 0
        except Exception:
            logging.warning("[AnalysisOptionsDialog] the added layers were not counted", exc_info=True)
        self.chk_layers = QtWidgets.QCheckBox(
            "Also the values of the added layer, in rows of its own" if n_layers == 1 else
            f"Also the values of the {n_layers} added layers, in rows of their own")
        self.chk_layers.setToolTip("Each polygon is carried to every layer over its image, shown or hidden, and measured "
                                   "there on the layer's own pixels.\nThe column \"Layer\" says which one a row is of; "
                                   "it is empty for the image itself.")
        self.chk_layers.setChecked(True)
        self.chk_layers.setVisible(n_layers > 0)
        img_opts_layout.addWidget(self.chk_layers)

        # 1. NoData UI (Moved here)
        nodata_frame = QtWidgets.QGroupBox("NoData masking")
        nodata_layout = QtWidgets.QGridLayout(nodata_frame)
        
        self.chk_nodata = QtWidgets.QCheckBox("Also mask these NoData values (this export)")
        self.chk_nodata.setChecked(False)

        self.le_nodata = QtWidgets.QLineEdit()
        self.le_nodata.setPlaceholderText("{-9999, -32768}  or  -9999, -32768")
        self.le_nodata.setEnabled(False)
        self.chk_nodata.toggled.connect(self.le_nodata.setEnabled)
        
        # No prefill: each image's own NoData is always applied (below). The
        # field used to be prefilled from the FIRST .ax in the project folder
        # and then REPLACED every image's own NoData with that one image's list.

        nodata_layout.addWidget(self.chk_nodata, 0, 0, 1, 2)
        nodata_layout.addWidget(QtWidgets.QLabel("Values:"), 1, 0)
        nodata_layout.addWidget(self.le_nodata,             1, 1)
        hint_label = QtWidgets.QLabel("Each image's own NoData (its .ax values and the file's NoData tag) "
                                      "is always masked, band by band. Values here are masked in addition.")
        hint_label.setWordWrap(True)
        hint_label.setStyleSheet("color: gray; font-size: 10px;")
        nodata_layout.addWidget(hint_label, 2, 0, 1, 2)
        
        img_opts_layout.addWidget(nodata_frame)

        # 2. sklearn classification Checkbox (Positioned ABOVE sklearn as requested "put what is under No makisng group aboce sklearn classication")
        # Wait, user said: "put what is under No makisng group aboce sklearn classication"
        # I interpret this as: NoData > Sklearn > BandMath
        
        self.chk_rf = QtWidgets.QCheckBox("use_scikit-learn pkl model classification")
        self.chk_rf.setChecked(False)
        img_opts_layout.addWidget(self.chk_rf)
        
        # 3. Band Math UI
        DEFAULT_BANDMATH_TEXT = (
            '{\n'
            '  "boolean1": "b1 >150",\n'
            '  "boolean2": "(b1 >150) & (b2>165)",\n'
            '  "boolean3": "(b2 / (b1 + b2 + b3))>0.41",\n'
            '  "boolean4": "b1==7",\n'
            '  "boolean5": "(b1==7) | (b2==2)",\n'
            '  "sum": "b1 + b2 + b3",\n'
            '  "GCC": "b2 / (b1 + b2 + b3)",\n'
            '  "EXG": "2*b2 - (b1 + b3)",\n'
            '  "RCC": "b3 / (b1 + b2 + b3)",\n'
            '  "BCC": "b1 / (b1 + b2 + b3)",\n'
            '  "WDX_2": "(2*b1) + b3 - (2*b2)",\n'
            '  "WDX": "b1 + 2*b1 - b2",\n'
            '  "WDX_3": "b1 + 2*b3 - 2*b2"\n'
            '}'
        )
        
        bm_frame = QtWidgets.QGroupBox("Channel-math indices")
        bm_layout = QtWidgets.QVBoxLayout(bm_frame)
        
        self.chk_bandmath = QtWidgets.QCheckBox("Compute these indices")
        self.chk_bandmath.setChecked(False)

        self.te_bandmath = QtWidgets.QPlainTextEdit()
        self.te_bandmath.setPlaceholderText(
            'JSON or lines like:  GCC=b2/(b1+b2+b3), EXG=2*b2-(b1+b3), flush=b1==7\n'
            'b1..bN refer to export-order channels (RGB -> b1,b2,b3, then extras).\n'
            'Comparisons use == (e.g. b1==7); a single = names the expression.'
        )
        self.te_bandmath.setMinimumHeight(120)
        self.te_bandmath.setPlainText(DEFAULT_BANDMATH_TEXT)

        bm_layout.addWidget(self.chk_bandmath)
        bm_layout.addWidget(self.te_bandmath)
        
        img_opts_layout.addWidget(bm_frame)
        
        # Expand Image Options group by default
        img_opts_group.toggle_button.setChecked(True)
        vbox.addWidget(img_opts_group)

        # --- Saving Options (Collapsible) ---
        save_group = CollapsibleBox("Saving Options")
        save_layout = QtWidgets.QGridLayout()
        save_group.content_layout.addLayout(save_layout)
        
        self.chk_custom_save = QtWidgets.QCheckBox("Use Custom Export Path")
        self.chk_custom_save.setToolTip("If checked, all CSVs will be saved to the specified folder instead of the project default.")
        self.chk_custom_save.setChecked(False)
        
        self.le_save_path = QtWidgets.QLineEdit()
        self.le_save_path.setPlaceholderText("Select folder...")
        self.le_save_path.setEnabled(False)
        
        self.btn_browse_save = QtWidgets.QPushButton("Browse...")
        self.btn_browse_save.setEnabled(False)
        self.btn_browse_save.clicked.connect(self._on_browse_save_path)
        
        self.chk_custom_save.toggled.connect(self.le_save_path.setEnabled)
        self.chk_custom_save.toggled.connect(self.btn_browse_save.setEnabled)
        
        self.chk_shapefile = QtWidgets.QCheckBox("Also export as Shapefile (.shp)")
        self.chk_shapefile.setToolTip(
            "Export polygons as an ESRI Shapefile alongside the CSV.\n"
            "GeoTIFF images → exact georeferencing from raster transform.\n"
            "EXIF GPS images → approximate georeferencing from flight metadata.\n"
            "Plain images → pixel coordinates (no .prj file)."
        )
        self.chk_shapefile.setChecked(False)

        save_layout.addWidget(self.chk_shapefile, 0, 0, 1, 2)
        save_layout.addWidget(self.chk_custom_save, 1, 0, 1, 2)
        save_layout.addWidget(QtWidgets.QLabel("Save Path:"), 2, 0)
        save_layout.addWidget(self.le_save_path, 2, 1)
        save_layout.addWidget(self.btn_browse_save, 2, 2)
        
        vbox.addWidget(save_group)

        # Spacer to push everything up
        vbox.addStretch()

        # --- OK / Cancel ---
        btns = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        
        # Add buttons to main_layout (outside scroll)
        main_layout.addWidget(btns)

    def _on_browse_save_path(self):
        options = QtWidgets.QFileDialog.Options()
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Select Export Folder", "", options=options)
        if folder:
            self.le_save_path.setText(folder)

    @staticmethod
    def _parse_bandmath(text: str) -> dict:
        """Parse JSON or simple 'name=expr' / 'name:expr' lines into a dict.

        A bare expression with no name (e.g. `b7==0`) is allowed and becomes
        its own column name.

        The naive "split on the first '='" this used to do silently mangled
        every comparison expression, which is exactly what a categorical band
        needs. `b7==0` (a legitimate ask: "fraction of pixels of class 0" on a
        0-3 leaf-age raster) parsed as name=`b7`, expr=`=0`; `=0` then raised
        inside process_polygon's band-math eval, which swallows failures into a
        logging.warning, so the expected row just never appeared in the CSV
        with no visible error. `name: b7==0` was equally broken, since the '='
        branch was tested before the ':' branch and matched the '=' inside the
        expression.

        The split point must therefore be a separator that is NOT part of a
        comparison operator: a '=' that is not preceded by [<>!=] and not
        followed by '='. Assignment binds looser than any comparison here, so
        the FIRST such '=' is the name/expression boundary.
        """
        import json, re
        text = (text or "").strip()
        if not text:
            return {}

        # --- 1) Strict JSON ------------------------------------------------
        try:
            d = json.loads(text)
            if isinstance(d, dict):
                return {str(k).strip(): str(v).strip() for k, v in d.items()}
        except Exception:
            pass

        # --- 2) JSON with a trailing comma ---------------------------------
        # `{"a": "b1>1", "b": "b7==2",}` is what people actually type (and what
        # most editors leave behind after deleting a line). Strict JSON rejects
        # it, and the old code fell straight through to the line parser, which
        # then produced garbage entries for the braces and kept the quotes on
        # every key/value -- so the "expression" became the Python STRING
        # LITERAL '"b1 >150"' rather than an expression, which blew up inside
        # process_polygon's band-math eval and was swallowed into a warning.
        # Retry once with trailing commas removed before giving up on JSON.
        try:
            repaired = re.sub(r',\s*([}\]])', r'\1', text)
            d = json.loads(repaired)
            if isinstance(d, dict):
                return {str(k).strip(): str(v).strip() for k, v in d.items()}
        except Exception:
            pass

        # --- 3) Line/comma separated `name=expr`, `name:expr`, or bare expr --
        # A '=' that is a genuine name/expr separator: not part of ==, <=, >=, !=
        # A single '=' therefore keeps its documented `name=expr` meaning --
        # equality must be written `==`, and `b7=0` is read as "a column named
        # b7 holding the constant 0", not as a comparison.
        _ASSIGN_RE = re.compile(r'(?<![<>!=])=(?!=)')

        def _split_entries(s):
            """Split on newlines, and on commas only at paren depth 0.

            Splitting on every comma would tear apart legitimate multi-argument
            calls -- `where(b1>50,1,0)` and `clip(b1,0,50)` are both documented
            band-math functions.
            """
            entries, buf, depth = [], [], 0
            for chunk in s.splitlines():
                for chpart in chunk:
                    if chpart in '([':
                        depth += 1
                    elif chpart in ')]':
                        depth = max(0, depth - 1)
                    if chpart == ',' and depth == 0:
                        entries.append(''.join(buf)); buf = []
                    else:
                        buf.append(chpart)
                entries.append(''.join(buf)); buf = []
            return entries

        def _clean(tok):
            """Strip whitespace, then one layer of matching quotes.

            Quote-stripping matters for the JSON-ish fallback: without it a
            key/value arrives as '"boolean1"' / '"b1 >150"', and the quoted
            expression evaluates to a plain Python string instead of a pixel
            array."""
            tok = (tok or "").strip()
            if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ("'", '"'):
                tok = tok[1:-1].strip()
            return tok

        out = {}
        for p in _split_entries(text):
            p = p.strip()
            # Drop stray JSON punctuation left over when the input was almost-
            # JSON: a lone '{' or '}' is not a formula.
            p = p.strip('{}').strip()
            if not p:
                continue

            k = v = None
            m = _ASSIGN_RE.search(p)
            if m:
                k, v = p[:m.start()], p[m.end():]
            elif ':' in p:
                k, v = p.split(':', 1)
            else:
                # Bare expression with no explicit name -- use it as its own
                # column name. Without this, typing just `b7==0` produced
                # nothing at all (the old code hit `continue`).
                k = v = p

            k, v = _clean(k), _clean(v)
            if k and v:
                out[k] = v
        return out

    def _try_prepopulate_nodata(self, parent):
        """
        Try to auto-detect nodata values from .ax files in the project.
        If found, pre-populate the nodata field and check the checkbox.
        """
        import os, json, logging
        try:
            project_folder = getattr(parent, 'project_folder', None) if parent else None
            if not project_folder or not os.path.isdir(project_folder):
                return
            
            # Look for any .ax file with nodata_values
            # PERFORMANCE FIX: Limit scan to first 50 files to prevent freezing on large datasets
            nodata_vals = None
            scanned_count = 0
            
            # Using scantir is faster than listdir for large directories
            with os.scandir(project_folder) as it:
                for entry in it:
                    if scanned_count > 50:
                        break
                    
                    if entry.is_file() and entry.name.lower().endswith('.ax'):
                        scanned_count += 1
                        try:
                            with open(entry.path, 'r', encoding='utf-8') as f:
                                ax = json.load(f) or {}
                            if ax.get('nodata_enabled', True):
                                nd = ax.get('nodata_values', [])
                                if nd:
                                    nodata_vals = nd
                                    logging.info(f"[AnalysisOptionsDialog] Auto-detected nodata_values={nd} from {entry.name}")
                                    break
                        except Exception:
                            continue
            
            if nodata_vals:
                # Pre-populate the field and check the checkbox
                self.le_nodata.setText(", ".join(str(v) for v in nodata_vals))
                self.chk_nodata.setChecked(True)
                self.le_nodata.setEnabled(True)
        except Exception as e:
            logging.debug(f"[AnalysisOptionsDialog] Failed to auto-detect nodata: {e}")

    @staticmethod
    def _parse_nodata_text(text: str):
        """
        Parse NoData values from text input.
        Supports numeric literals AND boolean expressions (b1<123, b2>189, etc.).
        """
        from .utils import parse_nodata_text
        return parse_nodata_text(text)

    def get_options(self):
        """Collect dialog options into a dict used by the export pipeline."""
        # Parse quantiles safely
        quantiles = []
        if self.chk_quant.isChecked():
            txt = (self.le_quant.text() or "").strip()
            if txt:
                for token in txt.split(","):
                    token = token.strip()
                    if not token:
                        continue
                    try:
                        quantiles.append(float(token))
                    except ValueError:
                        continue

        # NEW: NoData values (empty list when feature disabled)
        nodata_values = []
        if self.chk_nodata.isChecked():
            nodata_values = self._parse_nodata_text(self.le_nodata.text().strip())
            logging.info(f"[AnalysisOptionsDialog.get_options] NoData checkbox checked, parsed values: {nodata_values}")
        else:
            logging.info(f"[AnalysisOptionsDialog.get_options] NoData checkbox NOT checked - nodata_values will be empty (will fall back to .ax file)")

        # NEW: Custom Save Path
        custom_save_path = None
        if self.chk_custom_save.isChecked():
            path_cand = self.le_save_path.text().strip()
            if path_cand:
                custom_save_path = path_cand

        opts = {
            "stats": {
                "mean":      self.chk_mean.isChecked(),
                "median":    self.chk_median.isChecked(),
                "std":       self.chk_std.isChecked(),
                "quantiles": quantiles,
                "quantiles": quantiles,
                "count01":   self.chk_count01.isChecked(),
                "scene_mean":   self.chk_scene_mean.isChecked(),
                "scene_median": self.chk_scene_median.isChecked(),
                "scene_std":    self.chk_scene_std.isChecked(),
            },
            "band_expression": None,  # kept for compatibility with older code paths
            "shrink": {
                "enabled": self.chk_shrink.isChecked(),
                "factor":  self.sp_factor.value(),
                "swell":   (self.cmb_dir.currentIndex() == 1),
            },
            "use_random_forest":        self.chk_rf.isChecked(),
            "export_modified_polygons": self.chk_export_mod_polys.isChecked(),
            "include_exif":             self.chk_exif.isChecked(),

            # user-defined indices to compute during export
            "band_math": {
                "enabled":  self.chk_bandmath.isChecked(),
                "formulas": self._parse_bandmath(self.te_bandmath.toPlainText()),
            },

            # NEW: feed to processing (no overhead if empty)
            "nodata_values": nodata_values,
            
            # NEW: Custom Export Path
            "custom_save_path": custom_save_path,

            # Shapefile export option
            "export_shapefile": self.chk_shapefile.isChecked(),

            # the values of the added layers too (layer_values.py)
            "layers": self.chk_layers.isChecked(),
        }
        return opts