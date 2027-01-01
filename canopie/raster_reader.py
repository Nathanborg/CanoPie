"""
Lazy, tile-level raster reading for CanoPie.

Why this exists
---------------
Every raster read in CanoPie used to go through a single full-array call
(``tifffile.imread``) and then slice the result in RAM. For AVIRIS-class
hyperspectral mosaics (hundreds of float32 bands) that is not merely slow, it
is impossible: a 284-band 1778x1921 float32 scene needs 3.88 GB resident, and
the CHW->HWC conversion that follows needs another 3.61 GB.

This module reads **only the TIFF tiles that intersect the requested window**,
which is what makes QGIS fast on the same files. It is GDAL-free and adds no
new dependencies: ``tifffile`` and ``imagecodecs`` are already required by
CanoPie, and between them they handle Deflate, ZSTD, the TIFF floating-point
predictor, planar configuration and partial edge tiles.

Design notes
------------
* ``TiffPage.decode(raw, index)`` is used rather than a hand-rolled
  decompress+reshape. It is the only thing that gets predictor 3 and the
  various codecs right, and it was verified byte-identical to a manual
  zlib decode on the reference imagery.
* ``imagecodecs`` releases the GIL, so a plain ``ThreadPoolExecutor`` scales
  nearly linearly on tile decode. Worker count is *interleave-aware*: one tile
  of a band-interleaved (planar=1) 298-band file is 78 MB uncompressed, so
  running 12 of those concurrently is slower than running 2.
* The tile cache is bounded by **bytes**, not tile count. A count-bounded
  cache reached 2.68 GB and raised MemoryError on the reference file.

This module deliberately has no Qt dependency so it can be exercised headlessly
(see ``selftest_against_full``).
"""

from __future__ import annotations

import functools
import logging
import math
import os
import re
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

try:
    import tifffile
    _TIFFFILE_AVAILABLE = True
except Exception:  # pragma: no cover - tifffile is a hard requirement in practice
    tifffile = None
    _TIFFFILE_AVAILABLE = False

from .remote_raster import is_cogref, open_pointer

#: Extensions probe() plans for. ``.cogref`` is a pointer to a remote COG
#: (see remote_raster): the header and tiles come over HTTP Range requests.
_TIFF_EXTS = (".tif", ".tiff", ".cogref")

# The last reason probe() could not open a remote file, by path, so the
# loader can say why instead of falling through to a reader that cannot work.
_REMOTE_ERRORS = OrderedDict()


def last_probe_error(path):
    """Why the last probe() of this remote (.cogref) path failed, or None."""
    return _REMOTE_ERRORS.get(os.path.normcase(os.path.abspath(str(path))))


def _tiff_source(path):
    """What to hand tifffile.TiffFile: the path itself, or for a ``.cogref``
    a RangeFile on the remote COG (a fresh handle on the shared source)."""
    if is_cogref(path):
        return open_pointer(path)
    return path


__all__ = [
    "RasterProfile",
    "TiledRasterReader",
    "LazyChannels",
    "probe",
    "last_probe_error",
    "open_reader",
    "release_reader",
    "clear_reader_cache",
    "read_preview",
    "clear_preview_cache",
    "ensure_hwc",
    "axes_for",
    "selftest_against_full",
    "ByteBudgetedLRUDict",
    "estimate_cache_entry_bytes",
]


# Band-first axis labels as tifffile reports them in ``series.axes``.
_BAND_FIRST_AXES = ("S", "C", "I", "Z", "Q")


def axes_for(path):
    """``series[0].axes`` for a TIFF, or ``None``. Header-only, so it is cheap."""
    if not _TIFFFILE_AVAILABLE:
        return None
    try:
        if os.path.splitext(str(path))[1].lower() not in _TIFF_EXTS:
            return None
        with tifffile.TiffFile(_tiff_source(path)) as tf:
            return (tf.series[0].axes or "").upper() or None
    except Exception:
        return None


def ensure_hwc(arr, axes=None):
    """Normalise an array to H x W x C.

    CanoPie previously carried four different versions of this, with band-count
    ceilings of 32, 64, and "<= min(H, W)". A 284-band ``axes='SYX'`` scene
    failed the 32 and 64 tests, so the cube was left as (284, 1778, 1921) and
    then read as H=284, W=1778, C=1921 -- bands silently became rows, which
    corrupted CSV export on every file with more than 64 bands.

    Pass ``axes`` (from :func:`axes_for` or ``RasterProfile.axes``) whenever the
    array came from a TIFF; the shape heuristic is only a fallback for OpenCV /
    PIL arrays, which are always channel-last anyway.

    Returns a view where possible -- callers that need contiguity should say so,
    rather than paying for a copy of a multi-GB cube here.
    """
    if arr is None:
        return None
    a = np.asarray(arr)

    if a.ndim == 2:
        return a[..., None]

    if a.ndim == 3:
        if axes:
            ax = str(axes).upper()
            if len(ax) >= 3 and ax[0] in _BAND_FIRST_AXES:
                return np.moveaxis(a, 0, -1)
            return a
        d0, d1, d2 = a.shape
        # No axes metadata: only call it band-first when the leading axis is
        # smaller than *both* spatial axes. (H, W, 3) is unaffected because
        # H < 3 is false; (284, 1778, 1921) is correctly transposed.
        if d0 < d1 and d0 < d2:
            return np.moveaxis(a, 0, -1)
        return a

    if a.ndim == 4:
        # (pages, H, W, samples) -> fold pages into channels.
        pages = a.shape[0]
        if a.shape[-1] in (1, 3, 4):
            return np.concatenate([a[i] for i in range(pages)], axis=2)
        return np.moveaxis(a.reshape(pages, a.shape[-2], a.shape[-1]), 0, -1)

    return a


# Strategy names. 'full' means "fall back to the legacy whole-array read".
STRATEGY_MEMMAP = "memmap"
STRATEGY_TILES_BSQ = "tiles_bsq"
STRATEGY_TILES_BIP = "tiles_bip"
STRATEGY_STRIPS = "strips"

#: TIFF Compression tag values that mean "JPEG" in one of its variants:
#: 6 = old-style JPEG, 7 = JPEG (the one GDAL writes for COGs),
#: 34892 = lossy DNG JPEG, 33007 = Alias/JPEG. Segments in these files need
#: the page's shared jpegtables/jpegheader handed to decode() -- see
#: _level_geometry. Value set matches tifffile's own TiffPage.segments().
_JPEG_COMPRESSIONS = frozenset({6, 7, 34892, 33007})
STRATEGY_FULL = "full"

_WINDOWABLE_STRATEGIES = (
    STRATEGY_MEMMAP,
    STRATEGY_TILES_BSQ,
    STRATEGY_TILES_BIP,
    STRATEGY_STRIPS,
)

# Default ceiling for decoded tile bytes held in memory, across all readers.
# Sized so a whole polygon's worth of tiles across a few hundred bands fits and
# can be reused by the next polygon: 256x256 float32 tiles x 284 bands x 4 tiles
# is ~291 MB, and a budget below that turns every polygon into a full re-decode.
_DEFAULT_CACHE_BYTES = 640 * 1024 * 1024


def _cpu_workers(default=12):
    try:
        n = os.cpu_count() or default
    except Exception:
        n = default
    return max(1, min(default, n))


# How much decoded tile data may be in flight at once. Tiles are transient, but
# running 12 workers over 78 MB band-interleaved tiles thrashes: 4 workers on
# those was slower than 1 (8.4 s). Concurrency therefore follows tile size.
_INFLIGHT_TILE_BYTES = 192 * 1024 * 1024

# read_bands_full on a remote file fetches the whole level in one batch (one
# set of parallel requests) when its decoded tiles fit in this much memory.
_REMOTE_PREFETCH_BYTES = 128 * 1024 * 1024

# A remote file's whole-image preview (viewer, editor, band change, scene
# samples) downloads at most this much: about 6-10 s on a 5-8 MB/s link. It
# leaves the measured examples where they were -- Sentinel-2 TCI level 2 is
# 11 MB, a BCI-sized DEFLATE ortho's level 4 ~38 MB -- and moves a 298-band
# pixel-interleaved cube from a 299 MB level to a 19 MB one.
_REMOTE_PREVIEW_FETCH_BYTES = 48 * 1024 * 1024

# ...and is sized for a ~1,500 px view rather than the local 2,400 px: a viewer
# shows a whole orthomosaic in about a screen height, and the first preview of
# a remote file is the wait before anything appears.
_REMOTE_PREVIEW_TARGET_DIM = 1500

# Compressed tiles fetched ahead of use (prefetch_rects), per remote reader.
# Compressed bytes, so a 0.9 MB DEFLATE tile costs 0.9 MB here instead of the
# 2 MB it decodes to; a tile is dropped from here once it is decoded.
_REMOTE_RAW_CACHE_BYTES = 512 * 1024 * 1024


def workers_for_tile_bytes(tile_bytes, cap=None):
    """Thread count for decoding tiles of the given decoded size."""
    cap = cap or _cpu_workers()
    if not tile_bytes or tile_bytes <= 0:
        return cap
    return max(1, min(cap, _INFLIGHT_TILE_BYTES // int(tile_bytes) or 1))


# --------------------------------------------------------------------------
# Profile (header-only probe)
# --------------------------------------------------------------------------

class RasterProfile:
    """Everything we can learn about a raster without decoding a single pixel.

    Probing costs 0.02-0.08 s even on a file with 16,688 tile offsets, so this
    is cheap enough to call on every image in a folder.
    """

    __slots__ = (
        "path", "width", "height", "count", "dtype", "axes",
        "tiled", "tile_w", "tile_h", "planar", "compression", "predictor",
        "n_levels", "level_shapes", "band_names", "wavelengths", "nodata",
        "epsg", "transform", "strategy", "channel_origin",
        # remote: True for a .cogref (pixels come over HTTP); source: the
        # remote file's display name (never carries an API key).
        "remote", "source",
        # service: a remote_tiles.TileService for a tiled ArcGIS service
        # pointer (the reader is then a remote_tiles.TileServiceReader)
        "service",
    )

    def __init__(self, **kw):
        for name in self.__slots__:
            setattr(self, name, kw.get(name))

    @property
    def is_windowable(self):
        return self.strategy in _WINDOWABLE_STRATEGIES

    @property
    def is_band_interleaved(self):
        """True for planar=1 (BIP/contig): one tile holds every band."""
        return self.planar == 1

    @property
    def bytes_if_fully_loaded(self):
        try:
            return int(self.width) * int(self.height) * int(self.count) * np.dtype(self.dtype).itemsize
        except Exception:
            return 0

    def workers(self):
        """Tile-decode concurrency for level 0. Prefer TiledRasterReader.workers_for."""
        return workers_for_tile_bytes(self.tile_bytes(), _cpu_workers())

    def tile_bytes(self, level=0):
        """Decoded size of one tile at level 0 (see reader for other levels)."""
        try:
            tw = self.tile_w or self.width
            th = self.tile_h or self.height
            per_pixel = self.count if self.planar == 1 else 1
            return int(tw) * int(th) * int(per_pixel) * np.dtype(self.dtype).itemsize
        except Exception:
            return 0

    def describe(self):
        return (
            "{name}: {w}x{h}x{c} {dt} | strategy={s} planar={p} "
            "tiled={t} tile={tw}x{th} comp={comp} pred={pred} levels={lv}".format(
                name=os.path.basename(self.path or "?"),
                w=self.width, h=self.height, c=self.count, dt=self.dtype,
                s=self.strategy, p=self.planar, t=self.tiled,
                tw=self.tile_w, th=self.tile_h,
                comp=self.compression, pred=self.predictor, lv=self.n_levels,
            )
        )

    def __repr__(self):
        return "<RasterProfile {}>".format(self.describe())


_BAND_DESC_RE = re.compile(r'sample="(\d+)"[^>]*role="description">([^<]*)<')
_WAVELENGTH_RE = re.compile(r"(\d+(?:\.\d+)?)\s*nm", re.IGNORECASE)


def _parse_band_metadata(page, count):
    """Pull per-band names (and wavelengths, where present) from GDAL_METADATA.

    On the reference imagery this yields 284/284 band names, and on the COG
    variant 284 of 298 names carry an explicit wavelength (``RFL_388.17nm``).
    """
    names = [None] * count
    try:
        tag = page.tags.get("GDAL_METADATA")
        if tag is not None and tag.value:
            for idx_s, desc in _BAND_DESC_RE.findall(tag.value):
                i = int(idx_s)
                if 0 <= i < count:
                    names[i] = desc.strip()
    except Exception as exc:
        logging.debug("GDAL_METADATA parse failed: %s", exc)

    wavelengths = [None] * count
    for i, nm in enumerate(names):
        if not nm:
            continue
        m = _WAVELENGTH_RE.search(nm)
        if m:
            try:
                wavelengths[i] = float(m.group(1))
            except ValueError:
                pass
    return names, wavelengths


#: Numeric TIFF tag ID for GDAL_NODATA (GDALMetadata's sibling GDAL_NODATA
#: ASCII tag). Used as a fallback lookup below -- see _parse_nodata.
_GDAL_NODATA_TAG_ID = 42113


def _parse_nodata(page):
    """Extract the raster's declared NoData value from the GDAL_NODATA tag.

    tifffile normally decodes this ASCII tag to a clean Python ``str``, but
    on files where the tag was written (or re-tagged) with a mismatched TIFF
    field type -- BYTE or SHORT array instead of ASCII -- it comes back as
    ``bytes`` (often null-terminated, e.g. ``b'-9999\\x00'``) or a ``tuple``
    of character codes instead (reproduced here against real files such as
    the ones under ``C:\\New Folder201``). Feeding either straight through
    ``str(...)`` produces the Python *repr* of the bytes/tuple
    (``"b'-9999\\x00'"`` or ``"(45, 57, 57, 57, 57, 0)"``), which ``float()``
    cannot parse -- so the bare ``except Exception`` below swallowed the
    resulting ``ValueError`` and returned ``None``, silently disabling NoData
    masking for every one of those files.
    """
    try:
        tag = page.tags.get("GDAL_NODATA")
        if tag is None:
            # Some tifffile versions/paths do not register the tag under its
            # ASCII name; the numeric TIFF tag ID is the fallback of last
            # resort for the same tag.
            tag = page.tags.get(_GDAL_NODATA_TAG_ID)
        if tag is None or tag.value is None:
            return None

        value = tag.value
        if isinstance(value, bytes):
            raw = value.decode("utf-8", errors="ignore")
        elif isinstance(value, (tuple, list)):
            # A SHORT/LONG array of character codes -- rebuild the bytes it
            # was meant to represent before decoding.
            raw = bytes(int(v) & 0xFF for v in value).decode("utf-8", errors="ignore")
        else:
            raw = str(value)

        # Strip embedded/trailing NUL bytes (not just whitespace) -- a
        # null-terminated C string decodes to e.g. '-9999\x00', which
        # float() rejects just as it would the byte-repr.
        raw = raw.replace("\x00", "").strip()
        if not raw:
            return None
        if raw.lower() in ("nan", "-nan", "+nan"):
            return float("nan")
        return float(raw)
    except Exception:
        return None


def geo_keys(tags):
    """{number: value} of the GeoKeys of a TIFF page: numbers, the texts that GeoAsciiParams holds, and the decimals of
    GeoDoubleParams."""
    of = lambda code: getattr(tags.get(code), "value", None)
    d, texts, decimals, keys = of(34735) or (), of(34737) or "", of(34736) or (), {}
    if isinstance(texts, bytes):
        texts = texts.decode("latin-1")
    if not isinstance(decimals, (tuple, list)):             # (a single one)
        decimals = (decimals,)
    # Header is 4 shorts, then 4-short entries: id, location, count, value.
    for i in range(4, len(d) - 3, 4):
        key, where, n, value = (int(v) for v in d[i:i + 4])
        if where == 0:
            keys[key] = value
        elif where == 34737:
            keys[key] = texts[value:value + n].strip("|\0 ")
        elif where == 34736 and n == 1 and value < len(decimals):
            keys[key] = float(decimals[value])
    return keys


def geo_transform(tags, keys):
    """Where the corner of the first pixel of a GeoTIFF page lies, and the steps from it, or None:
    [x0, a, b, y0, d, e] with x = x0 + column * a + row * b and y = y0 + column * d + row * e (GDAL's order).

    From its pixel size and a tiepoint or, as a rotated image has it, from its matrix (ModelTransformation). A file that
    says its coordinates are those of the MIDDLE of a pixel (GTRasterTypeGeoKey 2, "PixelIsPoint") has them half a pixel
    from the corner."""
    of = lambda code: getattr(tags.get(code), "value", None)
    scale, tie, m = of(33550), of(33922), of(34264)
    if scale and tie and scale[0] and scale[1]:
        sx, sy = float(scale[0]), float(scale[1])
        t = [tie[3] - tie[0] * sx, sx, 0.0, tie[4] + tie[1] * sy, 0.0, -sy]
    elif m and len(m) >= 8:
        t = [float(m[i]) for i in (3, 0, 1, 7, 4, 5)]
    else:
        return None
    if keys.get(1025) == 2:
        t[0] -= (t[1] + t[2]) / 2.0
        t[3] -= (t[4] + t[5]) / 2.0
    return t if all(math.isfinite(v) for v in t) else None


def _parse_geo(page):
    """(EPSG code or None, transform or None) straight off the open page, as ``shapefile_io`` reads them: callers
    holding a profile do not have to reopen the file."""
    epsg = transform = None
    try:
        keys = geo_keys(page.tags)
        if keys:
            from .shapefile_io import geotiff_crs
            epsg = geotiff_crs(keys)[0]
    except Exception as exc:
        keys = {}
        logging.debug("GeoKeyDirectoryTag parse failed: %s", exc)
    try:
        transform = geo_transform(page.tags, keys)
    except Exception as exc:
        logging.debug("Model*Tag parse failed: %s", exc)
    return epsg, transform


def _choose_strategy(page, tiled, planar, remote=False):
    try:
        # A remote file has nothing to map; its tiles/strips are read instead.
        if not remote and page.is_memmappable:
            return STRATEGY_MEMMAP
    except Exception:
        pass
    if tiled:
        return STRATEGY_TILES_BIP if planar == 1 else STRATEGY_TILES_BSQ
    try:
        if page.rowsperstrip and len(page.dataoffsets) > 1:
            return STRATEGY_STRIPS
    except Exception:
        pass
    return STRATEGY_FULL


def probe(path):
    """Read headers only and decide how this file should be read.

    Returns ``None`` when the file is not a TIFF we can plan for; callers should
    then use their existing full-read path.
    """
    if not _TIFFFILE_AVAILABLE:
        return None
    ext = os.path.splitext(str(path))[1].lower()
    if ext not in _TIFF_EXTS:
        return None

    remote = is_cogref(path)
    err_key = os.path.normcase(os.path.abspath(str(path)))
    if remote:
        from .remote_tiles import is_tile_pointer
        if is_tile_pointer(path):
            # a tiled ArcGIS service: no TIFF header, the service describes it
            try:
                from .remote_tiles import probe as _tiles_probe
                prof = _tiles_probe(path)
                _REMOTE_ERRORS.pop(err_key, None)
                return prof
            except Exception as exc:
                _REMOTE_ERRORS[err_key] = str(exc)
                logging.warning("tile service probe failed for %s: %s", os.path.basename(str(path)), exc)
                return None
    try:
        source = _tiff_source(path)
        with tifffile.TiffFile(source) as tf:
            series = tf.series[0]
            page = tf.pages[0]

            axes = (series.axes or "").upper()
            shape = tuple(int(v) for v in series.shape)

            width = int(page.imagewidth)
            height = int(page.imagelength)
            count = int(page.samplesperpixel or 1)
            # A multi-page stack (one band per page) reports spp=1 per page.
            if count == 1 and len(tf.pages) > 1 and len(shape) == 3:
                count = len(tf.pages)

            planar = int(page.planarconfig) if page.planarconfig else 1
            tiled = bool(page.is_tiled)
            if tiled:
                tile_w = int(page.tilewidth)
                tile_h = int(page.tilelength)
            else:
                # Mirror _level_geometry's own strip handling below -- treat
                # each strip as a full-width tile. Leaving these at 0 (as a
                # bare `if tiled` would) makes tile_bytes() fall back to
                # `self.tile_w or self.width` and silently report the WHOLE
                # IMAGE as "one tile": measured on a real 28315x25548,
                # rowsperstrip=1 orthomosaic, a 25,548x overestimate
                # (2.89 GB reported vs the true 110.6 KB). No live caller
                # reads tile_bytes() today, but it is exactly the kind of
                # memory-budget primitive a future caller would trust.
                rps = int(page.rowsperstrip) or height
                tile_w = width
                tile_h = min(rps, height) if rps > 0 else height

            level_shapes = []
            try:
                level_shapes = [tuple(int(v) for v in lv.shape) for lv in series.levels]
            except Exception:
                level_shapes = [shape]

            band_names, wavelengths = _parse_band_metadata(page, count)
            nodata = _parse_nodata(page)
            epsg, transform = _parse_geo(page)

            strategy = _choose_strategy(page, tiled, planar, remote=remote)
            # Multi-page band stacks do not fit the single-page segment math below.
            if len(tf.pages) > 1 and count == len(tf.pages) and strategy != STRATEGY_MEMMAP:
                strategy = STRATEGY_FULL

            if remote:
                _REMOTE_ERRORS.pop(err_key, None)
            return RasterProfile(
                path=os.path.abspath(str(path)),
                width=width, height=height, count=count,
                dtype=np.dtype(page.dtype), axes=axes,
                tiled=tiled, tile_w=tile_w, tile_h=tile_h,
                planar=planar,
                compression=int(page.compression),
                predictor=int(page.predictor) if page.predictor else 1,
                n_levels=len(level_shapes), level_shapes=level_shapes,
                band_names=band_names, wavelengths=wavelengths, nodata=nodata,
                epsg=epsg, transform=transform,
                strategy=strategy,
                # tifffile hands back native band order; cv2 would hand back BGR.
                channel_origin="tifffile",
                remote=remote,
                source=getattr(source, "url", None) if remote else None,
            )
    except Exception as exc:
        if remote:
            # A network or pointer problem is the user's to fix: keep the
            # reason for the loader's error message, and log it.
            _REMOTE_ERRORS[err_key] = str(exc)
            while len(_REMOTE_ERRORS) > 64:
                _REMOTE_ERRORS.popitem(last=False)
            logging.warning("remote probe failed for %s: %s", os.path.basename(str(path)), exc)
        else:
            logging.debug("probe failed for %s: %s", path, exc)
        return None


# --------------------------------------------------------------------------
# Byte-budgeted tile cache
# --------------------------------------------------------------------------

class _TileCache:
    """LRU over decoded tiles, evicted on total bytes.

    Shared by all readers so that the budget is global rather than per-file.
    """

    def __init__(self, budget_bytes=_DEFAULT_CACHE_BYTES):
        self._budget = int(budget_bytes)
        self._data = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            arr = self._data.get(key)
            if arr is not None:
                self._data.move_to_end(key)
            return arr

    def put(self, key, arr):
        nbytes = int(getattr(arr, "nbytes", 0))
        # A single tile larger than the whole budget is never worth caching.
        if nbytes > self._budget:
            return
        with self._lock:
            if key in self._data:
                self._bytes -= int(self._data[key].nbytes)
            self._data[key] = arr
            self._data.move_to_end(key)
            self._bytes += nbytes
            while self._bytes > self._budget and self._data:
                _, evicted = self._data.popitem(last=False)
                self._bytes -= int(getattr(evicted, "nbytes", 0))

    def drop_path(self, path):
        with self._lock:
            for key in [k for k in self._data if k[0] == path]:
                self._bytes -= int(getattr(self._data.pop(key), "nbytes", 0))

    def clear(self):
        with self._lock:
            self._data.clear()
            self._bytes = 0

    @property
    def nbytes(self):
        with self._lock:
            return self._bytes

    @property
    def budget(self):
        return self._budget

    def set_budget(self, budget_bytes):
        with self._lock:
            self._budget = int(budget_bytes)


_TILE_CACHE = _TileCache()


# --------------------------------------------------------------------------
# Byte-budgeted LRU dict -- for callers OUTSIDE this module (ProjectTab's
# per-file array caches) that need the same "evict by cumulative bytes, not
# entry count" behavior as _TileCache above, but store heterogeneous value
# shapes (ImageData/_Lite objects, bare ndarrays, tuples) rather than one
# uniform tile shape, and are read/written through plain dict operations
# (cache.pop(k, None), del cache[k], cache.clear(), k in cache, len(cache),
# next(iter(cache))) scattered across many existing call sites.
# --------------------------------------------------------------------------

def estimate_cache_entry_bytes(value):
    """Best-effort byte size of a cache value that may be an ndarray, an
    object wrapping one or more ndarrays (e.g. ImageData/_Lite, via a
    `.image` attribute), or a tuple/list containing any mix of the above
    (e.g. ProjectTab._export_image_cache's ``(img, info, mask, ...)``
    entries). Falls back to `sys.getsizeof` when no array is found, so an
    entry is never silently counted as zero bytes.
    """
    import sys

    def _nbytes(obj):
        nb = getattr(obj, "nbytes", None)
        if isinstance(nb, int):
            return nb
        return None

    seen_bytes = 0
    found_array = False

    def _walk(obj, depth=0):
        nonlocal seen_bytes, found_array
        if depth > 4:
            return
        nb = _nbytes(obj)
        if nb is not None:
            seen_bytes += nb
            found_array = True
            return
        img = getattr(obj, "image", None)
        if img is not None:
            nb = _nbytes(img)
            if nb is not None:
                seen_bytes += nb
                found_array = True
        if isinstance(obj, (tuple, list)):
            for item in obj:
                _walk(item, depth + 1)

    _walk(value)
    if found_array:
        return seen_bytes
    try:
        return int(sys.getsizeof(value))
    except Exception:
        return 0


class ByteBudgetedLRUDict(OrderedDict):
    """dict-compatible LRU, evicted by cumulative bytes, not entry count.

    Subclasses OrderedDict (not collections.UserDict) so that
    `isinstance(cache, dict)` stays True -- OrderedDict IS a dict subclass,
    UserDict is NOT. Existing call sites all over the codebase (including
    QC test helpers, e.g. canopie/qc/test_lazy_eager_agreement.py's
    `_clear_export_cache`) gate a `.clear()` call behind exactly that
    isinstance check; a UserDict-based version silently made those calls
    into no-ops, which surfaced as a genuine test regression (a stale
    cached eager ndarray was returned where a freshly-computed LazyChannels
    was expected) even though every *direct* dict operation the class
    itself performs was correct.

    Every mutating method is overridden explicitly at the Python level
    (__setitem__, __delitem__, pop, popitem, clear, update, setdefault) --
    contrary to the common caution that "dict's C-level methods bypass
    Python overrides", that caution only applies to methods you do NOT
    override; an EXPLICITLY defined method on a dict/OrderedDict subclass
    is found first by normal attribute lookup and is always called for
    ordinary `instance.method(...)` use (verified directly: overriding
    __setitem__/pop/clear/__getitem__ on an OrderedDict subclass and calling
    them normally invokes the overrides every time, with isinstance(x, dict)
    still True). get_window()-style internal shortcuts that bypass Python
    attribute lookup entirely (rare C-API-level PyDict_* calls) are the only
    real exception, and none of this codebase's call sites do that -- they
    all use plain `cache[k] = v`, `cache[k]`, `cache.pop(k, None)`,
    `del cache[k]`, `cache.clear()`, `k in cache`, `next(iter(cache))`.

    Mirrors _TileCache's proven pattern above (OrderedDict + running byte
    total + evict-oldest-while-over-budget on every insert).
    """

    def __init__(self, budget_bytes, sizeof_fn=None):
        super().__init__()
        self._budget = int(budget_bytes)
        self._bytes = 0
        self._sizeof = sizeof_fn or estimate_cache_entry_bytes
        # Python 3.10's C OrderedDict.pop()/popitem() of a SUBCLASS call the
        # subclass's own __getitem__ and __delitem__: a byte total subtracted
        # twice, a KeyError on the second delete, and -- with a plain Lock --
        # a deadlock (the image editor froze on Apply; found by CI on 3.10,
        # 3.12 does not dispatch). So the mutators below never call
        # super().pop()/popitem(): they use _take(), the base class's own
        # __getitem__/__delitem__, which never re-dispatch. The lock is also
        # reentrant, so a nested call cannot deadlock either way.
        self._cache_lock = threading.RLock()

    def _take(self, key):
        """Remove `key` (lock held) through the base class only; its value."""
        value = OrderedDict.__getitem__(self, key)
        OrderedDict.__delitem__(self, key)
        self._bytes -= self._sizeof(value)
        return value

    def __setitem__(self, key, value):
        with self._cache_lock:
            if key in self:
                self._bytes -= self._sizeof(super().__getitem__(key))
            super().__setitem__(key, value)
            self.move_to_end(key)
            self._bytes += self._sizeof(value)
            while self._bytes > self._budget and len(self):
                self._take(next(iter(self)))

    def __delitem__(self, key):
        with self._cache_lock:
            self._take(key)

    def __getitem__(self, key):
        with self._cache_lock:
            val = super().__getitem__(key)
            self.move_to_end(key)   # true LRU, matches _TileCache.get()
            return val

    def pop(self, key, *default):
        with self._cache_lock:
            if key in self:
                return self._take(key)
            if default:
                return default[0]
            raise KeyError(key)

    def popitem(self, last=True):
        with self._cache_lock:
            if not len(self):
                raise KeyError("popitem(): dictionary is empty")
            key = next(reversed(self)) if last else next(iter(self))
            return key, self._take(key)

    def clear(self):
        with self._cache_lock:
            super().clear()
            self._bytes = 0

    def update(self, *args, **kwargs):
        # Route through __setitem__ (not the bulk dict.update) so every
        # inserted entry gets byte-tracked and LRU-touched individually.
        other = dict(*args, **kwargs)
        for k, v in other.items():
            self[k] = v

    def setdefault(self, key, default=None):
        if key in self:
            return self[key]
        self[key] = default
        return default

    def set_budget(self, budget_bytes):
        with self._cache_lock:
            self._budget = int(budget_bytes)
            while self._bytes > self._budget and len(self):
                self._take(next(iter(self)))

    @property
    def nbytes(self):
        with self._cache_lock:
            return self._bytes

    @property
    def budget(self):
        return self._budget


def set_cache_budget(budget_bytes):
    _TILE_CACHE.set_budget(budget_bytes)


# --------------------------------------------------------------------------
# Reader
# --------------------------------------------------------------------------

class TiledRasterReader:
    """Windowed reads against one TIFF, using its native tile/strip grid."""

    def __init__(self, profile):
        if not _TIFFFILE_AVAILABLE:
            raise RuntimeError("tifffile is required for TiledRasterReader")
        self.profile = profile
        self.path = profile.path
        # A .cogref is a pointer to a remote COG: the header parse and every
        # tile read go through one RangeFile (HTTP Range requests) instead of
        # open(path). self.path stays the pointer's path -- it is the image's
        # identity everywhere else in CanoPie (caches, sidecars, .ax files).
        self._remote = open_pointer(self.path) if is_cogref(self.path) else None
        self._raw = OrderedDict()            # (level, segment) -> compressed bytes
        self._raw_bytes = 0
        self._raw_lock = threading.Lock()
        self._tf = tifffile.TiffFile(self._remote.clone() if self._remote is not None else self.path)
        self._series = self._tf.series[0]
        self._local = threading.local()
        self._lock = threading.Lock()
        # reads under way, and a close waiting for them (see close)
        self._idle = threading.Condition(self._lock)
        self._inflight = 0
        self._close_pending = False
        self._closing = False
        self._closed = False
        self._tpool = None
        # Thread-local handles are unreachable from close(), so keep a registry.
        self._handles = []

        self._levels = []
        try:
            level_pages = [lv.pages[0] for lv in self._series.levels]
        except Exception:
            level_pages = [self._tf.pages[0]]
        for page in level_pages:
            self._levels.append(self._level_geometry(page))

        # Build each decoder once, up front: TiffPage.decode is a cached
        # property, and racing its construction across threads is not worth it.
        for lv in self._levels:
            _ = lv["page"].decode

        self._memmap = None
        self._open_memmap()

    def _open_memmap(self):
        self._memmap = None
        if self.profile.strategy == STRATEGY_MEMMAP and self._remote is None:
            try:
                self._memmap = tifffile.memmap(self.path)
            except Exception as exc:
                logging.debug("memmap failed for %s: %s", self.path, exc)
                self._memmap = None

    # -- geometry ---------------------------------------------------------

    @staticmethod
    def _level_geometry(page):
        width = int(page.imagewidth)
        height = int(page.imagelength)
        count = int(page.samplesperpixel or 1)
        planar = int(page.planarconfig) if page.planarconfig else 1
        if page.is_tiled:
            tw, th = int(page.tilewidth), int(page.tilelength)
        else:
            # Treat each strip as a full-width tile.
            tw = width
            th = int(page.rowsperstrip) or height
            th = min(th, height) if th > 0 else height
        across = max(1, math.ceil(width / tw))
        down = max(1, math.ceil(height / th))
        # Concurrency is per level: an overview's tiles are much smaller than
        # level 0's, so a band-interleaved file that wants 2 workers at full
        # resolution can use all of them one level down.
        tile_bytes = tw * th * (count if planar == 1 else 1) * np.dtype(page.dtype).itemsize

        # JPEG-in-TIFF keeps its quantization/Huffman tables ONCE in the
        # JPEGTables tag (and, for some encoders, a shared jpegheader) rather
        # than repeating them in every tile -- which is exactly what GDAL
        # writes for a JPEG-compressed COG. Passing the raw tile bytes to
        # decode() without those tables fails with
        # "Quantization table 0x00 was not defined", because the tile alone is
        # only entropy-coded scan data and genuinely cannot be decoded on its
        # own. Mirrors tifffile's own TiffPage.segments():
        #     if compression in {6, 7, 34892, 33007}:   # JPEG variants
        #         decodeargs['jpegtables'] = page.jpegtables
        #         decodeargs['jpegheader'] = page.jpegheader
        # Resolved once per level here (they are per-page constants) rather
        # than per tile. Note tifffile's own writer often stores the tables
        # inline instead, leaving page.jpegtables None -- so a locally-written
        # JPEG TIFF may decode fine while a real GDAL COG does not, which is
        # why this went unnoticed.
        decode_kwargs = {}
        try:
            compression = int(getattr(page, "compression", 0) or 0)
        except (TypeError, ValueError):
            compression = 0
        if compression in _JPEG_COMPRESSIONS:
            decode_kwargs["jpegtables"] = getattr(page, "jpegtables", None)
            decode_kwargs["jpegheader"] = getattr(page, "jpegheader", None)

        return {
            "page": page, "width": width, "height": height, "count": count,
            "planar": planar, "tw": tw, "th": th,
            "across": across, "down": down, "per_plane": across * down,
            "offsets": page.dataoffsets, "counts": page.databytecounts,
            "tile_bytes": tile_bytes,
            "workers": workers_for_tile_bytes(tile_bytes),
            "decode_kwargs": decode_kwargs,
        }

    def level_shape(self, level=0):
        lv = self._levels[level]
        return lv["height"], lv["width"], lv["count"]

    def overview_for(self, max_dim):
        """Smallest pyramid level whose longest side is still >= ``max_dim``."""
        best = 0
        for i, lv in enumerate(self._levels):
            if max(lv["width"], lv["height"]) >= max_dim:
                best = i
            else:
                break
        return best

    def level_fetch_bytes(self, level, n_bands):
        """Compressed bytes a whole-level read of ``n_bands`` bands has to
        fetch: every segment for a pixel-interleaved file (each tile holds all
        bands), the wanted bands' share of them for a band-interleaved one."""
        lv = self._levels[level]
        total = int(sum(int(c) for c in lv["counts"]))
        if lv["planar"] == 2 and lv["count"]:
            return int(total * min(1.0, n_bands / float(lv["count"])))
        return total

    def level_for_bytes(self, n_bands, max_bytes, decode_budget=None, target_dim=2400,
                        fetch_budget=None):
        """Highest-resolution level that satisfies both output and decode limits.

        Two separate costs have to be respected:

        * **output** - a 7-band 19499x17250 mosaic is only 3 bands on screen but
          that is still 4.04 GB at full resolution.
        * **decode** - on a band-interleaved (planar=1) file one tile carries
          *every* band, so asking for 3 of 298 bands still decompresses the whole
          cube. Reading a 298-band BIP COG at level 0 took 94 s for a 39 MB
          result; counting the decode cost picks a pyramid level instead.

        * **fetch** (remote files only) - what has to come over the network.
          A 298-band pixel-interleaved cube on Google Drive holds every band in
          each 256 px tile (15-19 MB compressed), so a 3-band preview of its
          level 1 is a 299 MB download. ``fetch_budget`` (default
          ``_REMOTE_PREVIEW_FETCH_BYTES`` for a remote file) picks a coarser
          level instead; the zoom tiles bring the detail where you look.

        Falls back to the smallest level; the caller can decimate from there.
        """
        itemsize = np.dtype(self.profile.dtype).itemsize
        if decode_budget is None:
            decode_budget = max_bytes * 2
        if fetch_budget is None and self._remote is not None:
            fetch_budget = _REMOTE_PREVIEW_FETCH_BYTES
        if self._remote is not None and target_dim == 2400:
            # the default screen size, for a remote file: one level coarser
            # where the pyramid allows (BCI: level 5, 8 MB, instead of level 4,
            # 33 MB / 14 s on Drive); the zoom tiles sharpen what you look at
            target_dim = _REMOTE_PREVIEW_TARGET_DIM

        fits = []
        for i, lv in enumerate(self._levels):
            pixels = lv["width"] * lv["height"]
            out_bytes = pixels * n_bands * itemsize
            # planar=1 decodes every band whether or not it is wanted.
            decode_bands = lv["count"] if lv["planar"] == 1 else n_bands
            decode_bytes = pixels * decode_bands * itemsize
            if fetch_budget is not None and self.level_fetch_bytes(i, n_bands) > fetch_budget:
                continue
            if out_bytes <= max_bytes and decode_bytes <= decode_budget:
                fits.append(i)
        if not fits:
            return len(self._levels) - 1

        # Among the levels that fit, take the SMALLEST one still larger than a
        # screen. Decoding a 4875 px pyramid level to show it on a ~2000 px
        # canvas is wasted work -- on the coarse mosaic that was 588 MB of
        # inflate versus 147 MB one level down, for no visible difference.
        if target_dim:
            for i in reversed(fits):        # levels run large -> small
                lv = self._levels[i]
                if max(lv["width"], lv["height"]) >= target_dim:
                    return i
        return fits[0]

    def step_for_bytes(self, n_bands, max_bytes, level):
        """Integer decimation factor needed at ``level`` to fit ``max_bytes``."""
        lv = self._levels[level]
        itemsize = np.dtype(self.profile.dtype).itemsize
        need = lv["width"] * lv["height"] * n_bands * itemsize
        if need <= max_bytes or max_bytes <= 0:
            return 1
        return int(math.ceil(math.sqrt(need / float(max_bytes))))

    def _segment_index(self, lv, band, trow, tcol):
        spatial = trow * lv["across"] + tcol
        if lv["planar"] == 2:
            return band * lv["per_plane"] + spatial
        return spatial

    def _spatial_tiles(self, lv, x0, y0, x1, y1):
        tc0, tc1 = x0 // lv["tw"], (x1 - 1) // lv["tw"]
        tr0, tr1 = y0 // lv["th"], (y1 - 1) // lv["th"]
        return [(tr, tc) for tr in range(tr0, tr1 + 1) for tc in range(tc0, tc1 + 1)]

    # -- I/O --------------------------------------------------------------

    def _pool(self):
        """One long-lived pool per reader.

        Creating a ThreadPoolExecutor per call is not free: band-major
        iteration over 284 bands spun up 284 pools and spent 2.1 s where the
        equivalent single window read took 0.19 s.
        """
        pool = getattr(self, "_tpool", None)
        if pool is None:
            with self._lock:
                pool = getattr(self, "_tpool", None)
                if pool is None:
                    # Sized for the widest level so every level can use its own
                    # concurrency; _decode_many caps the chunk count per call.
                    pool = ThreadPoolExecutor(
                        max_workers=max(lv["workers"] for lv in self._levels),
                        thread_name_prefix="canopie-tile")
                    self._tpool = pool
        return pool

    def _handle(self):
        """One file handle per thread; reused across tiles. For a remote file
        each thread gets its own RangeFile clone (own position, shared cache)."""
        fh = getattr(self._local, "fh", None)
        if fh is None or fh.closed:
            if self._remote is not None:
                fh = self._remote.clone()
            else:
                fh = open(self.path, "rb", buffering=0)
            self._local.fh = fh
            with self._lock:
                self._handles.append(fh)
        return fh

    def _decode_segment(self, level, seg_index):
        key = (self.path, level, seg_index)
        cached = _TILE_CACHE.get(key)
        if cached is not None:
            return cached

        arr = self._decode_uncached(level, seg_index)
        _TILE_CACHE.put(key, arr)
        return arr

    def _decode_uncached(self, level, seg_index, raw=None):
        """Decode one segment. ``raw`` is its compressed bytes when the caller
        already has them (a remote batch fetched by _decode_many)."""
        lv = self._levels[level]
        offset = lv["offsets"][seg_index]
        nbytes = lv["counts"][seg_index]
        if nbytes == 0:          # sparse tile: TIFF allows an empty segment
            shape = (lv["th"], lv["tw"]) if lv["planar"] == 2 else (lv["th"], lv["tw"], lv["count"])
            arr = np.zeros(shape, dtype=self.profile.dtype)
        else:
            if raw is None and self._remote is not None:
                raw = self._raw_take(level, seg_index)
            if raw is None:
                if self._remote is not None:
                    raw = self._remote.pread(offset, nbytes, cached=False)
                else:
                    fh = self._handle()
                    fh.seek(offset)
                    raw = fh.read(nbytes)
            if self._remote is not None and len(raw) != nbytes:
                raise IOError("{}: tile {} at level {}: got {} of {} bytes".format(
                    os.path.basename(self.path), seg_index, level, len(raw), nbytes))
            data = lv["page"].decode(raw, seg_index, **lv.get("decode_kwargs", {}))[0]
            arr = self._normalise_segment(np.asarray(data), lv)
        return arr

    @staticmethod
    def _normalise_segment(arr, lv):
        """Reshape one decoded segment to this module's tile convention:
        ``(h, w, samples)`` for planar=1 (contig) and ``(h, w)`` for planar=2
        (separate) -- matching the sparse-segment branch above.

        tifffile's ``TiffPage.decode`` always returns four axes,
        ``(depth, height, width, samples)``. This used to be normalised with a
        blind ``np.squeeze``, which drops EVERY length-1 axis -- including a
        geometry axis that is legitimately 1. A raster with
        ``rowsperstrip == 1`` therefore decoded ``(1, 1, W, S)`` down to
        ``(W, S)``, i.e. the WIDTH axis silently took the row axis's place;
        the follow-up ``arr[..., None]`` then made it ``(W, S, 1)``, so
        ``read_window`` sliced rows out of the width axis and raised
        ``could not broadcast input array from shape (1,S) into shape (1,w)``.
        Every windowed read of such a file failed, and callers fell back to
        full-resolution reads (slow) or lost the data entirely.

        That is not an exotic layout: GDAL/Earth-Engine GeoTIFF exports
        routinely use one row per strip. Reproduced on a real 2031x2350x20
        LZW export (``pca_scores_Panama_soil_terrain.tif``).

        Dropping only the LEADING depth axis, and the trailing sample axis
        only for planar=2 (where a segment is one plane by definition), keeps
        every axis whose length is data-dependent.
        """
        # Leading depth axis (always present, always 1 for the 2D pages here).
        while arr.ndim > 3 and arr.shape[0] == 1:
            arr = arr[0]
        if lv["planar"] == 2:
            # One sample per segment; the trailing axis is structurally 1.
            if arr.ndim == 3 and arr.shape[-1] == 1:
                arr = arr[..., 0]
        elif arr.ndim == 2:
            # Contig segment that arrived without its sample axis.
            arr = arr[..., None]
        return arr

    def _decode_many(self, level, seg_indices, workers):
        """Decode segments, sorted by file offset, across a thread pool.

        The returned dict is the caller's working set and holds strong
        references, so it is never at the mercy of cache eviction. Feeding the
        working set *through* the LRU instead made a 291 MB window thrash
        against a 256 MB budget and re-decode tiles serially (2.7 s vs 0.19 s).
        The shared cache is populated opportunistically on top of that.
        """
        lv = self._levels[level]
        wanted = list(dict.fromkeys(seg_indices))
        result = {}
        todo = []
        for i in wanted:
            hit = _TILE_CACHE.get((self.path, level, i))
            if hit is not None:
                result[i] = hit
            else:
                todo.append(i)
        if not todo:
            return result

        # Sequential file order keeps the OS/Drive readahead useful.
        todo.sort(key=lambda i: lv["offsets"][i])
        lock = threading.Lock()

        # Remote: fetch every compressed tile of this batch first, with
        # adjacent tiles merged into one Range request and separate requests
        # in parallel. One request per tile would pay a network round trip
        # each -- a 6x6-tile preview row by row is 36 of them.
        raws = {}
        if self._remote is not None:
            fetch = []
            for i in todo:
                if not lv["counts"][i]:
                    continue
                pre = self._raw_take(level, i)
                if pre is not None:
                    raws[i] = pre
                else:
                    fetch.append(i)
            if fetch:
                got = self._remote.read_ranges(
                    [(int(lv["offsets"][i]), int(lv["counts"][i])) for i in fetch])
                raws.update(zip(fetch, got))

        def run(chunk):
            local = [(i, self._decode_uncached(level, i, raws.get(i))) for i in chunk]
            with lock:
                result.update(local)

        if workers <= 1 or len(todo) == 1:
            run(todo)
        else:
            nw = min(workers, len(todo))
            chunks = [c for c in (todo[k::nw] for k in range(nw)) if c]
            list(self._pool().map(run, chunks))

        # Only cache a working set that can actually survive in the cache. A
        # window bigger than the budget evicts itself as it is inserted, so every
        # put runs the eviction loop and nothing is retained (0.76 s vs 0.37 s
        # for not caching at all). Anything that fits is worth keeping: one
        # 36-px polygon over 284 bands is ~291 MB of tiles, and the next polygon
        # nearby reuses them, so the threshold must not be stricter than this.
        fresh_bytes = sum(int(result[i].nbytes) for i in todo)
        if fresh_bytes <= _TILE_CACHE.budget:
            for i in todo:
                _TILE_CACHE.put((self.path, level, i), result[i])
        return result

    # -- remote prefetch --------------------------------------------------

    def _raw_take(self, level, seg):
        with self._raw_lock:
            data = self._raw.pop((level, seg), None)
            if data is not None:
                self._raw_bytes -= len(data)
            return data

    def _raw_put(self, level, seg, data):
        with self._raw_lock:
            old = self._raw.pop((level, seg), None)
            if old is not None:
                self._raw_bytes -= len(old)
            self._raw[(level, seg)] = data
            self._raw_bytes += len(data)
            while self._raw_bytes > _REMOTE_RAW_CACHE_BYTES and len(self._raw) > 1:
                _, old = self._raw.popitem(last=False)
                self._raw_bytes -= len(old)

    def segments_for_rects(self, rects, level=0, bands=None):
        """Segment indices under ``rects`` ((x0, y0, x1, y1) at ``level``),
        each once, for ``bands`` (all bands when None; planar=1 ignores it)."""
        lv = self._levels[level]
        if lv["planar"] == 2:
            bands = list(range(lv["count"])) if bands is None else [int(b) for b in bands]
        out = []
        for (x0, y0, x1, y1) in rects:
            x0 = max(0, int(x0)); y0 = max(0, int(y0))
            x1 = min(lv["width"], int(math.ceil(x1))); y1 = min(lv["height"], int(math.ceil(y1)))
            if x1 <= x0 or y1 <= y0:
                continue
            for (tr, tc) in self._spatial_tiles(lv, x0, y0, x1, y1):
                if lv["planar"] == 2:
                    out.extend(self._segment_index(lv, b, tr, tc) for b in bands)
                else:
                    out.append(self._segment_index(lv, 0, tr, tc))
        return list(dict.fromkeys(out))

    def fetch_bytes_for_rects(self, rects, level=0, bands=None):
        """Compressed bytes still to download for ``rects`` (0 when local)."""
        if self._remote is None:
            return 0
        lv = self._levels[level]
        with self._raw_lock:
            held = set(self._raw)
        return int(sum(int(lv["counts"][s]) for s in self.segments_for_rects(rects, level, bands)
                       if (level, s) not in held and _TILE_CACHE.get((self.path, level, s)) is None))

    def prefetch_rects(self, rects, level=0, bands=None):
        """Remote file: download, in one parallel round, every tile under
        ``rects`` that is not already decoded or fetched, so the reads that
        follow come from memory. This is what turns a CSV export of 2,000
        crowns from 2,000 network round trips into a few batches. Returns the
        bytes fetched; a local file returns 0 and reads as before."""
        if self._remote is None:
            return 0
        lv = self._levels[level]
        with self._raw_lock:
            held = set(self._raw)
        todo = [s for s in self.segments_for_rects(rects, level, bands)
                if lv["counts"][s] and (level, s) not in held
                and _TILE_CACHE.get((self.path, level, s)) is None]
        if not todo:
            return 0
        todo.sort(key=lambda s: lv["offsets"][s])
        got = self._remote.read_ranges(
            [(int(lv["offsets"][s]), int(lv["counts"][s])) for s in todo])
        for s, data in zip(todo, got):
            self._raw_put(level, s, data)
        return int(sum(len(d) for d in got))

    # -- public reads -----------------------------------------------------

    def read_window(self, x0, y0, x1, y1, bands=None, level=0, step=1):
        """Read ``[y0:y1:step, x0:x1:step]`` for ``bands``. Returns (h, w, C).

        ``step`` > 1 samples every step-th row and column, decoding only the
        tiles/strips that hold a sampled pixel. That is what lets a raster
        WITHOUT overviews (e.g. an uncompressed one-row-per-strip orthomosaic)
        serve a zoomed view at screen resolution: a 1/3-resolution window of the
        BCI mosaic decodes a third of the strips instead of every full-width row.
        """
        lv = self._levels[level]
        x0 = max(0, int(x0)); y0 = max(0, int(y0))
        x1 = min(lv["width"], int(x1)); y1 = min(lv["height"], int(y1))
        if x1 <= x0 or y1 <= y0:
            return np.empty((0, 0, 0), dtype=self.profile.dtype)

        if bands is None:
            bands = range(lv["count"])
        bands = [int(b) for b in bands]
        step = max(1, int(step or 1))

        if self._memmap is not None:
            if step > 1:
                return self._read_window_memmap_strided(x0, y0, x1, y1, bands, step)
            return self._read_window_memmap(x0, y0, x1, y1, bands)
        if step > 1:
            return self._read_window_strided(level, x0, y0, x1, y1, bands, step)

        h, w = y1 - y0, x1 - x0
        # Assemble band-major: out[bi] is a contiguous 2D block, so each blit is
        # a straight memcpy. Filling an (h, w, C) array through out[:, :, bi]
        # instead means a strided scatter with a C-element stride, which cost
        # 0.94 s versus 0.19 s for a 300x300x284 window.
        out = np.empty((len(bands), h, w), dtype=self.profile.dtype)
        tiles = self._spatial_tiles(lv, x0, y0, x1, y1)
        workers = lv["workers"]

        # The overlap geometry is identical for every band, so compute the slice
        # pairs once instead of per (band, tile). With 284 bands that removed
        # ~22k redundant bound calculations per 20 polygons.
        geom = []
        for (tr, tc) in tiles:
            ty0, tx0 = tr * lv["th"], tc * lv["tw"]
            sy0, sy1 = max(y0, ty0), min(y1, ty0 + lv["th"])
            sx0, sx1 = max(x0, tx0), min(x1, tx0 + lv["tw"])
            if sy1 <= sy0 or sx1 <= sx0:
                continue
            geom.append((tr, tc,
                         slice(sy0 - y0, sy1 - y0), slice(sx0 - x0, sx1 - x0),
                         slice(sy0 - ty0, sy1 - ty0), slice(sx0 - tx0, sx1 - tx0)))

        seg_index = self._segment_index
        if lv["planar"] == 2:
            seg = [seg_index(lv, b, tr, tc) for b in bands for (tr, tc) in tiles]
            decoded = self._decode_many(level, seg, workers)
            for bi, b in enumerate(bands):
                dst = out[bi]
                for (tr, tc, dy, dx, sy, sx) in geom:
                    dst[dy, dx] = decoded[seg_index(lv, b, tr, tc)][sy, sx]
        else:
            seg = [seg_index(lv, 0, tr, tc) for (tr, tc) in tiles]
            decoded = self._decode_many(level, seg, workers)
            for (tr, tc, dy, dx, sy, sx) in geom:
                arr = decoded[seg_index(lv, 0, tr, tc)]
                patch = arr[sy, sx]
                for bi, b in enumerate(bands):
                    out[bi][dy, dx] = patch[..., b] if patch.ndim == 3 else patch
        # A view, not a copy. Note that cube[:, :, i] on the result is still
        # contiguous, which is what the per-band consumers downstream want.
        return np.moveaxis(out, 0, -1)

    @staticmethod
    def _blit(dst, tile, lv, trow, tcol, x0, y0, x1, y1):
        """Copy the overlap of one (possibly padded edge) tile into ``dst``."""
        ty0, tx0 = trow * lv["th"], tcol * lv["tw"]
        sy0, sy1 = max(y0, ty0), min(y1, ty0 + lv["th"])
        sx0, sx1 = max(x0, tx0), min(x1, tx0 + lv["tw"])
        if sy1 <= sy0 or sx1 <= sx0:
            return
        dst[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = \
            tile[sy0 - ty0:sy1 - ty0, sx0 - tx0:sx1 - tx0]

    def _read_window_strided(self, level, x0, y0, x1, y1, bands, step):
        """``read_window`` with ``step`` > 1 on the tile/strip path.

        Walks the tile rows that contain a sampled row, a bounded batch at a
        time, and decodes only the tiles in those rows that hold a sampled
        column. Output is identical to ``read_window(...)[::step, ::step]``.
        """
        lv = self._levels[level]
        th, tw = lv["th"], lv["tw"]
        rows = np.arange(y0, y1, step)
        cols = np.arange(x0, x1, step)
        out = np.empty((len(bands), len(rows), len(cols)), dtype=self.profile.dtype)
        workers = lv["workers"]

        # Sampled columns grouped by tile column: (tc, local cols, out slice).
        col_groups = []
        tcs = cols // tw
        for tc in np.unique(tcs):
            sel = np.nonzero(tcs == tc)[0]
            col_groups.append((int(tc), cols[sel] - int(tc) * tw, slice(int(sel[0]), int(sel[-1]) + 1)))
        # Sampled rows grouped by tile row.
        row_groups = []
        trs = rows // th
        for tr in np.unique(trs):
            sel = np.nonzero(trs == tr)[0]
            row_groups.append((int(tr), rows[sel] - int(tr) * th, slice(int(sel[0]), int(sel[-1]) + 1)))

        # Bound the decoded working set (~64 MB) -- with one-row strips a big
        # window would otherwise hold every sampled full-width row at once.
        tile_bytes = max(1, th * tw * (lv["count"] if lv["planar"] == 1 else 1)
                         * np.dtype(self.profile.dtype).itemsize)
        per_row = tile_bytes * (len(col_groups) * (len(bands) if lv["planar"] == 2 else 1))
        batch = max(1, int((64 << 20) // max(1, per_row)))
        for b0 in range(0, len(row_groups), batch):
            chunk = row_groups[b0:b0 + batch]
            if lv["planar"] == 2:
                seg = [self._segment_index(lv, b, tr, tc)
                       for (tr, _, _) in chunk for b in bands for (tc, _, _) in col_groups]
            else:
                seg = [self._segment_index(lv, 0, tr, tc)
                       for (tr, _, _) in chunk for (tc, _, _) in col_groups]
            decoded = self._decode_many(level, seg, workers)
            for (tr, r_loc, r_out) in chunk:
                for (tc, c_loc, c_out) in col_groups:
                    for bi, b in enumerate(bands):
                        if lv["planar"] == 2:
                            tile = decoded[self._segment_index(lv, b, tr, tc)]
                        else:
                            t = decoded[self._segment_index(lv, 0, tr, tc)]
                            tile = t[..., b] if t.ndim == 3 else t
                        out[bi, r_out, c_out] = tile[np.ix_(r_loc, c_loc)]
        return np.moveaxis(out, 0, -1)

    def _read_window_memmap_strided(self, x0, y0, x1, y1, bands, step):
        mm = self._memmap
        axes = (self.profile.axes or "").upper()
        if mm.ndim == 2:
            return np.ascontiguousarray(mm[y0:y1:step, x0:x1:step])[..., None]
        if axes.startswith(("S", "C", "I", "Z")):        # (bands, H, W)
            sub = mm[:, y0:y1:step, x0:x1:step][bands, :, :]
            return np.ascontiguousarray(np.moveaxis(sub, 0, -1))
        return np.ascontiguousarray(mm[y0:y1:step, x0:x1:step, :][:, :, bands])

    def _read_window_memmap(self, x0, y0, x1, y1, bands):
        mm = self._memmap
        axes = (self.profile.axes or "").upper()
        if mm.ndim == 2:
            return np.asarray(mm[y0:y1, x0:x1])[..., None]
        if axes.startswith(("S", "C", "I", "Z")):        # (bands, H, W)
            sub = mm[:, y0:y1, x0:x1][bands, :, :]
            return np.ascontiguousarray(np.moveaxis(sub, 0, -1))
        return np.ascontiguousarray(mm[y0:y1, x0:x1, :][:, :, bands])

    def read_bands_full(self, bands, level=0, step=1):
        """Whole frame, selected bands. Used for viewer composites.

        ``step`` > 1 decimates while assembling, one tile at a time, so peak
        memory is the (small) output plus a single tile rather than the whole
        level. That is what makes a 19499x17250 scene displayable when it has
        no usable pyramid.
        """
        lv = self._levels[level]
        if step <= 1:
            return self.read_window(0, 0, lv["width"], lv["height"], bands=bands, level=level)

        bands = [int(b) for b in bands]
        step = int(step)
        out_h = (lv["height"] + step - 1) // step
        out_w = (lv["width"] + step - 1) // step
        out = np.empty((len(bands), out_h, out_w), dtype=self.profile.dtype)
        workers = lv["workers"]

        def _row_segs(tr):
            if lv["planar"] == 2:
                return [self._segment_index(lv, b, tr, tc)
                        for b in bands for tc in range(lv["across"])]
            return [self._segment_index(lv, 0, tr, tc) for tc in range(lv["across"])]

        # Remote: one batch for the whole level when it is small (a preview
        # level usually is), so every tile row is requested at once instead of
        # one round trip per row.
        prefetched = None
        if self._remote is not None:
            n_planes = len(bands) if lv["planar"] == 2 else 1
            if lv["tile_bytes"] * lv["across"] * lv["down"] * n_planes <= _REMOTE_PREFETCH_BYTES:
                prefetched = self._decode_many(
                    level, [s for tr in range(lv["down"]) for s in _row_segs(tr)], workers)

        # Walk tile rows so only one row of tiles is resident at a time.
        for tr in range(lv["down"]):
            ty0 = tr * lv["th"]
            ty1 = min(lv["height"], ty0 + lv["th"])
            # First sampled row at or after ty0.
            sy0 = ((ty0 + step - 1) // step) * step
            if sy0 >= ty1:
                continue
            # every step-th row and column from (sy0, sx0): a strided view, not
            # an np.ix_ gather (that copied every patch, per band, per tile)
            rsl = slice(sy0 - ty0, ty1 - ty0, step)
            decoded = prefetched if prefetched is not None \
                else self._decode_many(level, _row_segs(tr), workers)
            for tc in range(lv["across"]):
                tx0 = tc * lv["tw"]
                tx1 = min(lv["width"], tx0 + lv["tw"])
                sx0 = ((tx0 + step - 1) // step) * step
                if sx0 >= tx1:
                    continue
                csl = slice(sx0 - tx0, tx1 - tx0, step)
                for bi, b in enumerate(bands):
                    if lv["planar"] == 2:
                        tile = decoded[self._segment_index(lv, b, tr, tc)]
                    else:
                        t = decoded[self._segment_index(lv, 0, tr, tc)]
                        tile = t[..., b] if t.ndim == 3 else t
                    patch = tile[rsl, csl]
                    out[bi,
                        sy0 // step: sy0 // step + patch.shape[0],
                        sx0 // step: sx0 // step + patch.shape[1]] = patch
        return np.moveaxis(out, 0, -1)

    def iter_band_windows(self, bands, x0, y0, x1, y1, level=0):
        """Yield ``(band, (h, w) array)`` one band at a time.

        This is the bounded-memory path for whole-frame work (FullFrame
        polygons, scene statistics): peak usage is the tiles of a single band
        rather than the whole cube. Measured peak on the reference file was
        9 MB for 50 scattered polygons versus 3.88 GB for a full read.
        """
        for b in bands:
            win = self.read_window(x0, y0, x1, y1, bands=[b], level=level)
            yield b, win[:, :, 0]

    # -- in use / closed ---------------------------------------------------
    # The reader cache closes the reader it evicts (open_reader, past
    # _MAX_READERS files) and clear_reader_cache closes them all -- while
    # another thread may be reading from one: a Canopy browser tile, a
    # viewer, an export. The close shut the thread pool under a read under
    # way, "cannot schedule new futures after shutdown" (a browser tile of a
    # remote COG, 2026-12-22), or the file handle under it. Now a close asked
    # for during a read waits for the last read to end (_leave does it), and
    # a reader closed between being handed out and being read from opens
    # again what it needs (_enter).

    def _enter(self):
        with self._idle:
            while self._closing:
                self._idle.wait()
            self._inflight += 1
            if self._closed:
                self._closed = False
                if self._memmap is None:
                    self._open_memmap()

    def _leave(self):
        with self._idle:
            self._inflight -= 1
            now = self._inflight == 0 and self._close_pending
            if now:
                self._close_pending = False
                self._closing = True
        if now:
            self._close_now()

    def close(self):
        """Let go of the thread pool, the file handles and the memory map, at
        once -- or, while a read is under way, when the last one ends. A read
        after it opens what it needs again."""
        idle = getattr(self, "_idle", None)
        if idle is None:                 # (built only partly: __init__ raised)
            return
        with idle:
            if self._closing or self._closed:
                return
            if self._inflight:
                self._close_pending = True
                return
            self._closing = True
        self._close_now()

    def _close_now(self):
        try:
            pool, self._tpool = self._tpool, None
            if pool is not None:
                try:
                    pool.shutdown(wait=True)
                except Exception:
                    pass
            with self._lock:
                handles, self._handles = self._handles, []
            # (each thread's own handle is in that list: closed, it is opened
            # again by _handle on the next read)
            for fh in handles:
                try:
                    fh.close()
                except Exception:
                    pass
            try:
                self._tf.close()
            except Exception:
                pass
            if self._remote is not None:
                # this handle only (the shared source and its cache stay): a
                # fresh one on the same source for a read after the close
                old, self._remote = self._remote, self._remote.clone()
                old.close()
            with self._raw_lock:
                self._raw.clear()
                self._raw_bytes = 0
            self._memmap = None
            _TILE_CACHE.drop_path(self.path)
        finally:
            with self._idle:
                self._closing = False
                self._closed = True
                self._idle.notify_all()

    @property
    def is_remote(self):
        return self._remote is not None

    def remote_stats(self):
        """HTTP counters for a remote file (requests, bytes_fetched, ...), else None."""
        return self._remote.stats() if self._remote is not None else None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def _reading(fn):
    """A read of a TiledRasterReader: the reader is not closed under it (see
    TiledRasterReader.close)."""
    @functools.wraps(fn)
    def read(self, *args, **kwargs):
        if getattr(self, "_idle", None) is None:     # (a subclass built without it)
            return fn(self, *args, **kwargs)
        self._enter()
        try:
            return fn(self, *args, **kwargs)
        finally:
            self._leave()
    return read


for _name in ("prefetch_rects", "read_window", "read_bands_full"):
    setattr(TiledRasterReader, _name, _reading(getattr(TiledRasterReader, _name)))
del _name


# --------------------------------------------------------------------------
# Reader cache
# --------------------------------------------------------------------------

_READERS = OrderedDict()
_READERS_LOCK = threading.Lock()
_MAX_READERS = 8


def open_reader(path, profile=None):
    """Open (or reuse) a reader. Returns ``None`` if the file is not windowable."""
    if profile is None:
        profile = probe(path)
    if profile is None or not profile.is_windowable:
        return None

    abspath = os.path.abspath(str(path))
    try:
        mtime = os.path.getmtime(abspath)
    except Exception:
        mtime = 0.0
    key = (os.path.normcase(abspath), mtime)

    with _READERS_LOCK:
        reader = _READERS.get(key)
        if reader is not None:
            _READERS.move_to_end(key)
            return reader

    try:
        if getattr(profile, "service", None) is not None:
            from .remote_tiles import TileServiceReader
            reader = TileServiceReader(profile)
        else:
            reader = TiledRasterReader(profile)
    except Exception as exc:
        logging.debug("open_reader failed for %s: %s", path, exc)
        return None

    with _READERS_LOCK:
        existing = _READERS.get(key)
        if existing is not None:
            reader.close()
            return existing
        _READERS[key] = reader
        _READERS.move_to_end(key)
        while len(_READERS) > _MAX_READERS:
            _, old = _READERS.popitem(last=False)
            old.close()
    return reader


def release_reader(path):
    """Close the reader kept for a file, if there is one: on Windows a file that
    is held open can't be replaced or deleted. One still in use closes after its
    last read, and opens the file again when it is asked for more."""
    at = os.path.normcase(os.path.abspath(str(path)))
    with _READERS_LOCK:
        gone = [_READERS.pop(key) for key in list(_READERS) if key[0] == at]
    for reader in gone:
        reader.close()


def clear_reader_cache():
    with _READERS_LOCK:
        readers = list(_READERS.values())
        _READERS.clear()
    for r in readers:
        r.close()
    _TILE_CACHE.clear()
    clear_preview_cache()


# --------------------------------------------------------------------------
# Whole-image previews, remembered per SOURCE file
# --------------------------------------------------------------------------
# The viewer load, a band change in the stretch dialog and the image editor
# all read the same decimated preview (read_bands_full at the level/step their
# byte budget picks). On the 2.9 GB BCI strip TIFF that is all 8,516 strips,
# ~4 s -- paid again on every editor open, every refresh after Apply or Reset
# and every band change, although the file itself never changed. The key is
# the file's identity, never the .ax: a preview holds pre-.ax pixels.
_PREVIEW_CACHE_BUDGET_BYTES = 768 * 1024 * 1024
_PREVIEW_CACHE = OrderedDict()
_PREVIEW_CACHE_LOCK = threading.Lock()


def _preview_key(path, bands, level, step):
    st = os.stat(path)
    return (os.path.normcase(os.path.abspath(str(path))), int(st.st_size),
            int(st.st_mtime_ns), tuple(int(b) for b in bands), int(level), int(step))


def read_preview(reader, path, bands, level=0, step=1):
    """``reader.read_bands_full(bands, level=level, step=step)``, remembered.

    Always returns a private copy, so a caller may modify it in place
    (apply_aux_modifications, the editor) without touching the cached one.
    """
    try:
        key = _preview_key(path, bands, level, step)
    except (OSError, TypeError, ValueError):
        key = None
    if key is not None:
        with _PREVIEW_CACHE_LOCK:
            hit = _PREVIEW_CACHE.get(key)
            if hit is not None:
                _PREVIEW_CACHE.move_to_end(key)
        if hit is not None:
            return hit.copy()
    arr = reader.read_bands_full(list(bands), level=level, step=step)
    if (key is not None and isinstance(arr, np.ndarray)
            and 0 < arr.nbytes <= _PREVIEW_CACHE_BUDGET_BYTES):
        keep = arr.copy()
        with _PREVIEW_CACHE_LOCK:
            _PREVIEW_CACHE[key] = keep
            _PREVIEW_CACHE.move_to_end(key)
            total = sum(a.nbytes for a in _PREVIEW_CACHE.values())
            while total > _PREVIEW_CACHE_BUDGET_BYTES and len(_PREVIEW_CACHE) > 1:
                _, old = _PREVIEW_CACHE.popitem(last=False)
                total -= old.nbytes
    return arr


def clear_preview_cache():
    with _PREVIEW_CACHE_LOCK:
        _PREVIEW_CACHE.clear()


# --------------------------------------------------------------------------
# LazyChannels — drop-in for the `chans` list in ProjectTab.process_polygon
# --------------------------------------------------------------------------

class _LazyWindowList:
    """List of per-band 2D windows, decoded on access rather than up front.

    Only used for windows too large to hold as one cube. Keeps a small ring of
    recently touched bands so that ``roi_slices[0]``, ``[1]``, ``[2]`` in a row
    (the RGB triplet) does not re-decode.
    """

    _KEEP = 4

    def __init__(self, reader, order, x0, y0, x1, y1, level):
        self._reader = reader
        self._order = list(order)
        self._box = (x0, y0, x1, y1)
        self._level = level
        self._recent = OrderedDict()

    def __len__(self):
        return len(self._order)

    def __iter__(self):
        for i in range(len(self._order)):
            yield self[i]

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self._order)))]
        if index < 0:
            index += len(self._order)
        hit = self._recent.get(index)
        if hit is not None:
            self._recent.move_to_end(index)
            return hit
        x0, y0, x1, y1 = self._box
        arr = self._reader.read_window(
            x0, y0, x1, y1, bands=[self._order[index]], level=self._level)[:, :, 0]
        self._recent[index] = arr
        while len(self._recent) > self._KEEP:
            self._recent.popitem(last=False)
        return arr


class OffsetBand:
    """A window of one band that is still indexed in FULL-image coordinates.

    Point-sampling code (notably the ML manager) walks ``chans[b][yi, xi]`` with
    image coordinates for every point and every band. Against a LazyChannels
    that would decode a whole band per access. Reading the points' bounding box
    once and wrapping each band here keeps all that indexing code unchanged
    while touching only the tiles the points actually fall in.

    ``shape`` deliberately reports the full image size, because callers use it
    for bounds checks.
    """

    __slots__ = ("_a", "_x0", "_y0", "shape", "dtype")

    def __init__(self, arr, x0, y0, full_h, full_w):
        self._a = arr
        self._x0 = int(x0)
        self._y0 = int(y0)
        self.shape = (int(full_h), int(full_w))
        self.dtype = arr.dtype

    @property
    def local(self):
        """The underlying window array."""
        return self._a

    @property
    def origin(self):
        return (self._x0, self._y0)

    def take_yx(self, ys, xs):
        """Gather the outer product of row indices ``ys`` and column ``xs``."""
        ly = [int(y) - self._y0 for y in ys]
        lx = [int(x) - self._x0 for x in xs]
        return self._a[np.ix_(ly, lx)]

    def __getitem__(self, key):
        if isinstance(key, tuple) and len(key) == 2:
            ky, kx = key
            if isinstance(ky, slice) or isinstance(kx, slice):
                ys = slice((ky.start or 0) - self._y0,
                           None if ky.stop is None else ky.stop - self._y0,
                           ky.step) if isinstance(ky, slice) else ky - self._y0
                xs = slice((kx.start or 0) - self._x0,
                           None if kx.stop is None else kx.stop - self._x0,
                           kx.step) if isinstance(kx, slice) else kx - self._x0
                return self._a[ys, xs]
            return self._a[int(ky) - self._y0, int(kx) - self._x0]
        raise TypeError("OffsetBand supports [y, x] indexing only, got %r" % (key,))

    def __array__(self, dtype=None):
        # Guard: converting to an array would silently lose the offset, so make
        # that a loud failure rather than a wrong-coordinates bug.
        raise TypeError(
            "OffsetBand cannot be converted to an array; it holds a window at "
            "origin %r of a %r image. Use .local for the window itself."
            % (self.origin, self.shape))

    def pixels(self, ys, xs):
        """The values at these pixels (arrays of rows and of columns)."""
        return self._a[ys - self._y0, xs - self._x0]

    def like(self, local):
        """Other values of the same pixels."""
        return OffsetBand(local, self._x0, self._y0, *self.shape)


class PixelBand:
    """One band at single pixels that lie far apart, indexed in FULL-image coordinates like an OffsetBand (see
    :meth:`LazyChannels.read_around`). ``local`` has them one below the other, in one column, so it can be computed with
    like an image. A pixel that was not read is a KeyError, never the value of another one."""

    __slots__ = ("_at", "local", "shape", "dtype")

    def __init__(self, at, local, full_h, full_w):
        self._at, self.local = at, local                      # {(y, x): its row in local}
        self.shape, self.dtype = (int(full_h), int(full_w)), local.dtype

    def __getitem__(self, key):
        return self.local[self._at[key], 0]

    def pixels(self, ys, xs):
        return self.local[[self._at[p] for p in zip(np.asarray(ys).tolist(), np.asarray(xs).tolist())], 0]

    def like(self, local):
        return PixelBand(self._at, local, *self.shape)


#: The points of a set are read in windows of at most so many pixels a side, and so many bytes as float32: near ones
#: share a window. The box around all of them can be a whole mosaic.
_AROUND_SIDE, _AROUND_BYTES = 1024, 64 * 1024 * 1024


class LazyChannels:
    """Behaves like ``list[np.ndarray]`` of H x W bands, but reads on demand.

    ``ProjectTab.process_polygon`` does ``[ch[y0:y1, x0:x1] for ch in chans]``.
    That still works here (via ``__getitem__`` returning a real band), but the
    caller should prefer :meth:`read_window`, which fetches every band's tiles
    for the bbox in one threaded pass instead of one pass per band.

    ``order`` maps output channel index -> file band index, so the existing
    "first three channels are RGB" export convention can be expressed without
    reordering pixels after the fact.
    """

    def __init__(self, reader, order=None, level=0, origin=(0, 0), size=None):
        self._reader = reader
        self._level = level
        h, w, c = reader.level_shape(level)
        # `origin`/`size` express a crop in full-resolution pixels. Applying it
        # here rather than slicing afterwards means a cropped raster only ever
        # reads the tiles inside the crop.
        self._ox = max(0, int(origin[0]))
        self._oy = max(0, int(origin[1]))
        if size:
            self.width = max(1, min(int(size[0]), w - self._ox))
            self.height = max(1, min(int(size[1]), h - self._oy))
        else:
            self.width, self.height = w - self._ox, h - self._oy
        self._order = list(order) if order is not None else list(range(c))
        self.shape = (self.height, self.width, len(self._order))

    @property
    def dtype(self):
        return self._reader.profile.dtype

    @property
    def ndim(self):
        return 3

    def __array__(self, dtype=None):
        chans = self.read_window(0, 0, self.width, self.height)
        if not chans:
            return np.array([], dtype=dtype or self.dtype)
        if len(chans) == 1:
            arr = np.asarray(chans[0])[..., None]
        else:
            arr = np.dstack([np.asarray(c) for c in chans])
        if dtype is not None:
            arr = arr.astype(dtype, copy=False)
        return arr

    def __len__(self):
        return len(self._order)

    def __iter__(self):
        for i in range(len(self._order)):
            yield self[i]

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self._order)))]
        band = self._order[index]
        return self._reader.read_window(
            self._ox, self._oy, self._ox + self.width, self._oy + self.height,
            bands=[band], level=self._level)[:, :, 0]

    def read_window(self, x0, y0, x1, y1, max_materialize=_DEFAULT_CACHE_BYTES):
        """All channels for one bbox, as a list of 2D arrays.

        Normal polygons are small, so every band is fetched in a single
        threaded pass and returned as real arrays. A whole-frame window on a
        284-band cube would be 3.88 GB, so past ``max_materialize`` this returns
        a lazy list that decodes one band at a time instead -- consumers that
        loop band-by-band (scene stats, FullFrame polygons) then stay bounded.
        """
        x0 = max(0, x0); y0 = max(0, y0)
        x1 = min(self.width, x1); y1 = min(self.height, y1)
        h = max(0, y1 - y0)
        w = max(0, x1 - x0)
        # Shift into full-resolution coordinates for the reader.
        fx0, fy0 = x0 + self._ox, y0 + self._oy
        fx1, fy1 = x1 + self._ox, y1 + self._oy
        nbytes = h * w * len(self._order) * np.dtype(self._reader.profile.dtype).itemsize
        if nbytes <= max_materialize:
            cube = self._reader.read_window(
                fx0, fy0, fx1, fy1, bands=self._order, level=self._level)
            return [cube[:, :, i] for i in range(cube.shape[2])]
        return _LazyWindowList(self._reader, self._order, fx0, fy0, fx1, fy1, self._level)

    # -- remote prefetch (no-ops on a local file) -------------------------

    def _prefetch_plan(self, boxes):
        """(raw rects, level, bands) the reader would read for these windows."""
        rects = [(int(x0) + self._ox, int(y0) + self._oy, int(x1) + self._ox, int(y1) + self._oy)
                 for (x0, y0, x1, y1) in boxes]
        return rects, self._level, list(self._order)

    def prefetch(self, boxes):
        """Download, in one parallel round, the remote tiles under these
        windows (this object's frame), so reading them next costs no network
        round trip. Returns the bytes fetched (0 for a local file)."""
        if not getattr(self._reader, "is_remote", False) or not boxes:
            return 0
        rects, level, bands = self._prefetch_plan(boxes)
        return self._reader.prefetch_rects(rects, level=level, bands=bands)

    def fetch_bytes(self, boxes):
        """Compressed bytes that reading these windows would still download."""
        if not getattr(self._reader, "is_remote", False) or not boxes:
            return 0
        rects, level, bands = self._prefetch_plan(boxes)
        return self._reader.fetch_bytes_for_rects(rects, level=level, bands=bands)

    def read_window_offset(self, x0, y0, x1, y1):
        """Like :meth:`read_window`, but each band keeps full-image indexing.

        Returns a list of :class:`OffsetBand`, so existing ``ch[yi, xi]`` code
        works untouched while only the window is actually read.
        """
        x0 = max(0, int(x0)); y0 = max(0, int(y0))
        x1 = min(self.width, int(x1)); y1 = min(self.height, int(y1))
        cube = self._reader.read_window(
            x0 + self._ox, y0 + self._oy, x1 + self._ox, y1 + self._oy,
            bands=self._order, level=self._level)
        # Indices stay in this LazyChannels' (possibly cropped) frame.
        return [OffsetBand(cube[:, :, i], x0, y0, self.height, self.width)
                for i in range(cube.shape[2])]

    def windows_around(self, xs, ys, half=0):
        """The windows that hold these pixels and ``half`` more to each side, near ones in one:
        [(their xs, their ys, (x0, y0, x1, y1))]. For a pixel outside of the image it is the one at the edge."""
        xs, ys = (np.clip(np.asarray(v, np.int64), 0, n - 1) for v, n in ((xs, self.width), (ys, self.height)))
        side = max(1, min(_AROUND_SIDE, int((_AROUND_BYTES / (4 * max(1, len(self)))) ** 0.5)))
        cx = (xs - xs.min()) // side
        cell = (ys - ys.min()) // side * (cx.max() + 1) + cx
        order = np.argsort(cell, kind="stable")
        groups = ((xs[g], ys[g]) for g in np.split(order, np.flatnonzero(np.diff(cell[order])) + 1))
        return [(x, y, (int(x.min()) - half, int(y.min()) - half, int(x.max()) + half + 1, int(y.max()) + half + 1))
                for x, y in groups]

    def read_around(self, xs, ys, half=0):
        """The bands at these pixels and ``half`` more to each side, for ``ch[y, x]`` in the image's own coordinates.

        Pixels near one another are one window (a list of :class:`OffsetBand`). A set spread over a large image is read
        in the windows of its groups of near ones, downloaded in a few rounds, and only its pixels are kept (a list of
        :class:`PixelBand`)."""
        windows = self.windows_around(xs, ys, half)
        if len(windows) == 1:
            return self.read_window_offset(*windows[0][2])
        around, k = np.arange(-half, half + 1), 2 * half + 1
        at, values, count, ready = {}, [], 0, 0
        for n, (x, y, box) in enumerate(windows):
            if n == ready:                                    # the next round
                coming = 0
                while ready < len(windows) and coming < _AROUND_BYTES:
                    coming += self.fetch_bytes([windows[ready][2]])
                    ready += 1
                self.prefetch([b for _x, _y, b in windows[n:ready]])
            yy = np.repeat(y[:, None] + around, k, axis=1).ravel()
            xx = np.tile(x[:, None] + around, k).ravel()
            on = (yy >= 0) & (yy < self.height) & (xx >= 0) & (xx < self.width)
            yy, xx = yy[on], xx[on]
            at.update(zip(zip(yy.tolist(), xx.tolist()), range(count, count + len(yy))))
            count += len(yy)
            values.append(np.stack([b.pixels(yy, xx) for b in self.read_window_offset(*box)]))
        return [PixelBand(at, v[:, None], self.height, self.width) for v in np.concatenate(values, axis=1)]

    def iter_bands(self, x0=None, y0=None, x1=None, y1=None):
        """Bounded-memory band-major iteration over a window (default: full frame)."""
        x0 = 0 if x0 is None else x0
        y0 = 0 if y0 is None else y0
        x1 = self.width if x1 is None else x1
        y1 = self.height if y1 is None else y1
        return self._reader.iter_band_windows(
            self._order, x0 + self._ox, y0 + self._oy,
            x1 + self._ox, y1 + self._oy, level=self._level)

    def sample_bands(self, bands, max_bytes, decode_budget=None, target_dim=None):
        """A cheap, representative pixel SAMPLE of `bands`, for scene-wide
        statistics on a lazily-read cube -- NOT a substitute for read_window.

        Samples by reading a few TILE-ALIGNED WINDOWS scattered over the frame,
        rather than by decimating the whole frame.

        Why windows and not a stride: decimation does not reduce DECODE work.
        `read_bands_full(step=N)` still has to decompress every tile of every
        requested band -- the stride is applied while assembling, after the
        decode. That only pays off when a coarse pyramid level exists to read
        instead, and plenty of real files have no overviews at all. Measured on
        a 1928x1780 x284 float32 stack (3.90 GB, planar=2, 256x256 tiles, ONE
        level, so 56 tiles per band):

            full-frame decimation, all 284 bands   5.10 s   ->   7 128 px/band
            one 256x256 window,    all 284 bands   0.05 s   ->  65 536 px/band
            9 scattered windows,   all 284 bands   0.58 s   -> 589 824 px/band

        i.e. windows are ~100x faster AND give far more sample pixels, because
        a window only touches the tiles it overlaps (1 per band) instead of all
        56. Scattering several windows keeps the sample spatially
        representative, which one contiguous block would not be -- a scene mean
        taken from a single corner of a flight line is not a scene mean.

        The window count adapts to the band count via `max_bytes`: a 3-band
        index formula gets wide spatial coverage, a 284-band cube gets fewer
        windows (still far more pixels than the k=400 stride sampler used for
        the stretch dialog's percentiles). A coarse pyramid level is still
        preferred when one exists -- that genuinely is less decode work -- and
        when the whole (possibly cropped) region already fits the budget it is
        read in one pass, exactly as before.

        A CROP is honoured: the crop rect is scaled from `self._level`'s pixel
        grid into the chosen level's grid (the idea `_ax_crop_in_full_pixels`
        uses) and windows are placed inside it.

        Returns an `(h', w', len(bands))` array in the reader's native dtype
        (windows concatenated along axis 0 when more than one is read -- these
        are unordered samples for a statistic, so their spatial arrangement
        carries no meaning; every consumer is elementwise).
        """
        bands = [int(b) for b in bands]
        reader = self._reader
        itemsize = np.dtype(self.profile_dtype).itemsize
        ref_h, ref_w, _ = reader.level_shape(self._level)

        level = reader.level_for_bytes(len(bands), max_bytes, decode_budget,
                                       target_dim=target_dim)
        lv_h, lv_w, _ = reader.level_shape(level)

        # Region of interest at `level` (whole frame, or the crop scaled in).
        sx = lv_w / float(max(1, ref_w))
        sy = lv_h / float(max(1, ref_h))
        rx0 = max(0, int(round(self._ox * sx)))
        ry0 = max(0, int(round(self._oy * sy)))
        rx1 = min(lv_w, max(rx0 + 1, int(round((self._ox + self.width) * sx))))
        ry1 = min(lv_h, max(ry0 + 1, int(round((self._oy + self.height) * sy))))
        reg_w, reg_h = rx1 - rx0, ry1 - ry0

        # Whole region already cheap enough -> read it in one pass (exact).
        budget_px = max(1, int(max_bytes) // max(1, len(bands) * itemsize))
        if reg_w * reg_h <= budget_px:
            return reader.read_window(rx0, ry0, rx1, ry1, bands=bands, level=level)

        # Otherwise: scattered tile-aligned windows.
        lv = reader._levels[level]
        tw, th = int(lv["tw"]), int(lv["th"])
        win_w = min(tw, reg_w)
        win_h = min(th, reg_h)
        per_window = max(1, win_w * win_h)

        n_windows = int(budget_px // per_window)
        # At least a few windows so the sample is spatially spread, but never
        # more than would cover the region anyway.
        n_windows = max(1, min(n_windows, 16))
        max_possible = max(1, (reg_w // win_w) * (reg_h // win_h))
        n_windows = min(n_windows, max_possible)

        # Lay them out on as square a grid as the count allows, aligned to tile
        # boundaries so each window decodes whole tiles and wastes nothing.
        cols = max(1, int(math.ceil(math.sqrt(n_windows))))
        rows = max(1, int(math.ceil(n_windows / cols)))

        pieces = []
        placed = 0
        for r_i in range(rows):
            for c_i in range(cols):
                if placed >= n_windows:
                    break
                # Spread window origins evenly across the region, then snap to
                # the tile grid.
                fx = (c_i + 0.5) / cols
                fy = (r_i + 0.5) / rows
                cx = rx0 + int(fx * reg_w) - win_w // 2
                cy = ry0 + int(fy * reg_h) - win_h // 2
                cx = max(rx0, min(cx, rx1 - win_w))
                cy = max(ry0, min(cy, ry1 - win_h))
                ax0 = max(rx0, (cx // tw) * tw)
                ay0 = max(ry0, (cy // th) * th)
                ax1 = min(rx1, ax0 + win_w)
                ay1 = min(ry1, ay0 + win_h)
                if ax1 <= ax0 or ay1 <= ay0:
                    continue
                piece = reader.read_window(ax0, ay0, ax1, ay1, bands=bands, level=level)
                if piece.size:
                    pieces.append(piece)
                    placed += 1
            if placed >= n_windows:
                break

        if not pieces:
            return reader.read_window(rx0, ry0, min(rx1, rx0 + win_w),
                                      min(ry1, ry0 + win_h), bands=bands, level=level)
        if len(pieces) == 1:
            return pieces[0]
        # Windows can differ in width at the region edge; trim to the narrowest
        # so they concatenate. Only the VALUES matter here, not the layout.
        min_w = min(p.shape[1] for p in pieces)
        return np.concatenate([p[:, :min_w, :] for p in pieces], axis=0)

    @property
    def profile_dtype(self):
        return self._reader.profile.dtype


# --------------------------------------------------------------------------
# Headless self-test
# --------------------------------------------------------------------------

def selftest_against_full(path, verbose=True):
    """Assert windowed reads match a full ``tifffile.imread`` of the same file.

    Exercises an interior window, a partial edge tile (bottom-right corner) and
    the last band. Only usable on files small enough to load whole -- use the
    small ``_WV_AOT.tif`` / ``_MASK.tif`` variants for routine checks.
    """
    profile = probe(path)
    if profile is None:
        raise AssertionError("probe() returned None for %s" % path)
    if verbose:
        print(profile.describe())
    if not profile.is_windowable:
        print("  strategy=full -> nothing to verify")
        return True

    reader = open_reader(path, profile)
    if reader is None:
        raise AssertionError("open_reader() returned None for %s" % path)

    full = np.asarray(tifffile.imread(path))
    if full.ndim == 2:
        full = full[..., None]
    elif (profile.axes or "").startswith(("S", "C", "I", "Z")):
        full = np.moveaxis(full, 0, -1)

    H, W, C = profile.height, profile.width, profile.count
    checks = [
        ("interior", (W // 4, H // 4, W // 4 + 40, H // 4 + 40)),
        ("edge-corner", (max(0, W - 37), max(0, H - 29), W, H)),
        ("full-width row band", (0, H // 2, W, min(H, H // 2 + 3))),
    ]
    band_sets = [None, [C - 1], [0]] if C > 1 else [None]

    for label, (x0, y0, x1, y1) in checks:
        for bands in band_sets:
            got = reader.read_window(x0, y0, x1, y1, bands=bands)
            idx = range(C) if bands is None else bands
            want = full[y0:y1, x0:x1][:, :, list(idx)]
            if got.shape != want.shape:
                raise AssertionError(
                    "%s bands=%s shape %s != %s" % (label, bands, got.shape, want.shape))
            if not np.array_equal(np.nan_to_num(got, nan=-12345.0),
                                  np.nan_to_num(want, nan=-12345.0)):
                bad = int(np.sum(np.nan_to_num(got, nan=-12345.0) !=
                                 np.nan_to_num(want, nan=-12345.0)))
                raise AssertionError(
                    "%s bands=%s mismatch in %d of %d values"
                    % (label, bands, bad, want.size))
            if verbose:
                print("  ok  %-20s bands=%-8s %s" % (label, bands, got.shape))
    print("PASS %s" % os.path.basename(path))
    return True
