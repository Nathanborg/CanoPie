"""
Raw drone frames on a digital surface model (DSM): where a crown on an
orthomosaic appears in a raw frame, where a raw pixel lands on the ground, and a
raw frame resampled onto the grid of an orthomosaic (the overlay).

The flat model of canopy_finder (an EXIF frame is a nadir footprint at one
ground size, canopy_finder_meta.exif_transform) puts a crown at the right place
only when the canopy is flat and the camera points straight down. Tall crowns
seen off the centre of a frame are displaced radially (relief displacement), and
a tilted gimbal moves the whole footprint. With a DSM each frame becomes a
pinhole camera at its GPS position, and a ground point (X, Y, Z) is projected
into it -- the Find canopy search then starts from where the crown really is.

Approach after Overlay_drone_image (Paula Uzcátegui León and Nathan B.
Gonçalves, MIT License, https://github.com/pauzca/Overlay_drone_image,
https://doi.org/10.5281/zenodo.22943816), whose projection code was adapted from
traitlab/closeup-ortho (Étienne Laliberté). Reimplemented here without GDAL:
the DSM is read with CanoPie's own lazy TIFF reader (raster_reader, COG
overviews) and coordinates are converted with pyproj. Unlike that plugin the
projection is done per point (ray cast through the DSM / back-projection), not
as one planar footprint.

Conventions
  * ground points are (lat, lon, z): WGS84 degrees and the DSM's elevation (m);
  * the camera works in a local east / north / up frame around its GPS point,
    with the same metres-per-degree constants as canopy_finder_meta._transform;
  * camera axes: x = image right (columns), y = image down (rows), z = viewing
    direction. Yaw is the heading of the TOP of the frame (clockwise from north,
    as in the flat model); positive tilt looks forward, towards the top of the
    frame; positive roll looks towards the right of the frame. No lens
    distortion model: the registration absorbs it. Attitude (camera_attitude):
      - DJI XMP: tilt = GimbalPitchDegree + 90 (-90 is nadir), GimbalRollDegree;
        the heading is the flat model's (GimbalYawDegree);
      - Phase One XMP (Camera:Yaw / Camera:Pitch / Camera:Roll, rationals):
        heading = Camera:Yaw, tilt = +Camera:Pitch, roll = -Camera:Roll -- fitted
        on two palms of a P5 frame over Barro Colorado (2026-11-23): this
        reading put both within ~2 m of the crowns found on the January 2025
        orthomosaic, the flat model (GPS track, typed height) 9 and 19 m off;
      - FLIR Duo Pro R XMP (the same Camera: tags, FLIR namespace): -90 is
        nadir; the optical axis leans 90 + Camera:Pitch towards Camera:Yaw,
        set against the flat model's heading, measured on the flight line
        (flir_lean, lean_to_tilt_roll);
  * focal length: from the EXIF focal length and sensor size; a camera without
    a plausible sensor size (FLIR Duo Pro R) takes the median over its flight
    (flight_focal), else its height over the DSM / its own ground size;
  * camera elevation: GPS altitude + `dsm_z_offset` (the datum difference
    between the GPS altitude and the DSM), when that gives a plausible height
    over the DSM; else the DSM ground near the frame + the height above take-off
    (or a typed flying height); else the DSM under the frame + focal x ground size;
  * `dsm_surface_offset` is added to every elevation read: with a bare-ground
    model (DTM) it stands for the canopy height, so the rays stop at the crowns.

No Qt in this module.
"""
import collections
import functools
import logging
import math
import os
import re
import threading
import time

import cv2
import numpy as np

__all__ = ["DSM", "Camera", "open_dsm", "camera_for", "px_to_ground", "ground_to_px", "dsm_prior",
           "overlay_on", "camera_attitude", "raster_role", "partner", "frame_correction", "group_correction", "best_correction", "frame_neighbours", "flight_neighbours", "flight_correction", "flight_align_frames",
           "flight_keep", "flight_remember", "frame_overlay", "frame_shift_cfg", "flir_lean", "lean_to_tilt_roll",
           "flight_focal", "CREDIT"]

CREDIT = ("DSM projection after Overlay_drone_image (P. Uzcátegui León & N. B. Gonçalves, MIT License, "
          "doi:10.5281/zenodo.22943816), itself adapted from traitlab/closeup-ortho (É. Laliberté)")

M_PER_DEG_LAT = 110540.0          # the flat model's constants (canopy_finder_meta._transform)
M_PER_DEG_LON = 111320.0

#: The two whole-frame alignment engines must agree within this many metres for
#: the shift to be used. 1.5 m first: on the BCI Phase One flight it rejected 223
#: of 948 frames, 71 of them by less than 5 m (tree54: every frame 2.4-3.5 m apart,
#: its crown found 15-30 m from its GPS). A wrong match puts the engines tens of
#: metres apart (median 39 m), and the crown registration that follows searches
#: +-12 m around the aligned projection, so 5 m keeps the near-misses and still
#: refuses the wrong matches (2026-11-27).
FRAME_ALIGN_AGREE_M = 5.0
#: A frame that will not align on the orthomosaic is aligned on the frames of
#: its own flight that did (flight_align_frames). The canopy changes between a
#: mosaic and a flight (leaf drop, flowering, a tree dying): every frame
#: holding tree28 at BCI failed on the Nov 2024 mosaic (the engines 18-93 m
#: apart, Feb 2026 frames) and aligned on the same-day frames around it, the
#: engines 0.3-1.9 m apart; frames that also aligned on the mosaic came out
#: 0.2-1.3 m from their mosaic shift (2026-11-30).
#:
#: Reading a frame is what costs (a 52 MB Phase One JPEG took 6-8 s from a
#: cloud drive even when cached there, against 0.2 s for the two engines), so
#: nothing is read twice: the 0.5 m picture of every frame the search aligns
#: is kept (stash_overlay), the aligned ones around a failed frame are laid
#: from those pictures, and a frame aligned this way is itself an anchor for
#: the crown's next frames. New frames are read only when the kept ones do not
#: cover a frame, FLIGHT_ALIGN_TRY of them at most for one crown, the likeliest
#: first. A first version aligned up to 40 neighbours of every failed frame and
#: laid 8 of them again each time: 25-80 s a frame, minutes for the first.
#:
#: Trusted when the anchors cover FLIGHT_ALIGN_MIN_COVER of the frame, the two
#: engines agree (frame_align_agree_m) and score FLIGHT_ALIGN_MIN_SCORE: two
#: anchors covering little once put both engines on one wrong place 47 m off,
#: at a score of 0.08 (good ones scored 0.17-0.33).
FLIGHT_ALIGN_M = 70.0             # anchors: cameras within this of the frame (GPS)
FLIGHT_ALIGN_TRY = 16             # new frames read, at most, to find anchors for one crown
FLIGHT_ALIGN_MIN_COVER = 0.5
FLIGHT_ALIGN_MIN_SCORE = 0.15
FLIGHT_ALIGN_MARGIN_M = 40.0
FLIGHT_OVERLAY_BYTES = 96 * 1024 * 1024    # frame pictures kept (PNG, ~65 KB each)
#: A frame that aligned on the orthomosaic can still be in the wrong place: on
#: a mosaic of another year the two engines can agree on a second maximum. Of
#: 207 BCI frames that aligned (Feb 2026 frames, Nov 2024 mosaic) the flight
#: contradicts two: P0194077, placed 39 m away, which had put tree46 on another
#: crown (P0194075, two exposures before it on its flight line, has the shift
#: the flight gives; searched again with it, tree46 is found 3 m from where its
#: outline projects, on one crown of its shape), and P0192595, placed 13 m away
#: (the mosaic matched it at 0.25 where it was put and 0.24 where the flight
#: puts it). So every aligned frame is checked against the aligned frames of
#: its own flight (flight_check_frames) -- the same canopy, the same day -- and
#: the flight overrules the orthomosaic when it places the frame more than
#: FLIGHT_CHECK_M away and the halves of its anchors bear that out. Under that
#: distance the two are not told apart: the other 201 frames checked were
#: 0.9 m from their own alignment (median; 5.6 m at most), either one's error,
#: and the crown's own registration searches 12 m around an aligned
#: projection (2026-12-01).
FLIGHT_CHECK_M = 10.0
FLIGHT_CHECK_PART_COVER = 0.3     # a half of the anchors has a say when it covers this much of the frame
MAX_WIN = 2048                    # the DSM is read at most this many px across per window
_NODATA_FLOOR = -1.0e4            # -32767 / -9999 style fill without a NoData tag


# ════════════════════════════════════════════════════════════════════════
# Coordinate systems
# ════════════════════════════════════════════════════════════════════════
def _crs_key(g):
    """A hashable description of a GeoRef's CRS, or None when unknown."""
    if g is None:
        return None
    if g.epsg:
        return ("epsg", int(g.epsg))
    if g.crs_wkt:
        return ("wkt", str(g.crs_wkt))
    from . import canopy_finder as CF
    if g.kind == "exif" or CF._is_geographic(g):
        return ("epsg", 4326)
    return None


@functools.lru_cache(maxsize=64)
def _transformer(a, b):
    from pyproj import CRS, Transformer

    def crs(k):
        return CRS.from_epsg(k[1]) if k[0] == "epsg" else CRS.from_wkt(k[1])
    return Transformer.from_crs(crs(a), crs(b), always_xy=True)


_LL = ("epsg", 4326)


def _convert(a, b, x, y):
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    if a == b:
        return x, y
    if a is None or b is None:
        raise ValueError("unknown coordinate system")
    X, Y = _transformer(a, b).transform(x, y)
    return np.asarray(X, np.float64), np.asarray(Y, np.float64)


def _raw_geo(g):
    """The raw-file frame behind a (possibly .ax-composed) GeoRef."""
    return g.base if (getattr(g, "frame", "raw") == "export" and g.base is not None) else g


def _export_to_raw(g, pts):
    b = _raw_geo(g)
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    return pts if b is g else b.world_to_px(g.px_to_world(pts))


def _raw_to_export(g, pts):
    b = _raw_geo(g)
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    return pts if b is g else g.world_to_px(b.px_to_world(pts))


# ════════════════════════════════════════════════════════════════════════
# DSM
# ════════════════════════════════════════════════════════════════════════
_ELEV_WORDS = ("dsm", "dem", "dtm", "chm", "elev", "height", "surface", "lidar")


def raster_role(path):
    """("elevation" | "image" | None, info) of a GeoTIFF: one band of floats or
    16/32-bit integers is an elevation model; 8-bit data or several bands an
    image (an orthomosaic, a hillshade). info: bands, dtype, gsd_m, epsg, why."""
    from . import canopy_finder as CF
    name = os.path.basename(str(path))
    info = {"name": name}
    try:
        g = CF.georef(path)
    except Exception:
        g = None
    if g is None:
        info["why"] = f"{name} is not a GeoTIFF with a georeference"
        return None, info
    p = CF._probe(path)
    n = int(getattr(p, "count", 0) or 0) if p is not None else 0
    dt = np.dtype(getattr(p, "dtype", "uint8")) if p is not None else np.dtype("uint8")
    info.update(bands=n, dtype=str(dt), epsg=g.epsg, width=g.raw_w, height=g.raw_h)
    try:
        info["gsd_m"] = float(min(CF.gsd_m(g, g.raw_w / 2.0, g.raw_h / 2.0)))
    except Exception:
        info["gsd_m"] = None
    if n == 1 and (np.issubdtype(dt, np.floating) or dt in (np.int16, np.int32, np.uint16, np.uint32)):
        return "elevation", info
    info["why"] = (f"{name} is an image ({n} band{'s' if n != 1 else ''} of {dt}), not elevations"
                   + (" -- an orthomosaic?" if n >= 3 else ""))
    return "image", info


def partner(path, want, named=False):
    """The file next to `path` playing the other role (want = "elevation" or
    "image"), e.g. BCI_..._dsm.tif next to BCI_..._orthomosaic_rgb_render.tif:
    the one sharing the longest name prefix, an elevation word breaking ties.
    None when there is none. `named`: only files with an elevation word in their
    name are opened (the folder may hold hundreds of others)."""
    folder = os.path.dirname(os.path.abspath(str(path)))
    base = os.path.basename(str(path)).lower()
    best = None
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return None
    for nm in names:
        if not nm.lower().endswith((".tif", ".tiff", ".cogref")) or nm.lower() == base:
            continue
        if named and not any(w in nm.lower() for w in _ELEV_WORDS):
            continue
        fp = os.path.join(folder, nm)
        role, _i = raster_role(fp)
        if role != want:
            continue
        pre = len(os.path.commonprefix([base, nm.lower()]))
        word = any(w in nm.lower() for w in _ELEV_WORDS) == (want == "elevation")
        key = (pre, word)
        if best is None or key > best[0]:
            best = (key, fp)
    return best[1] if best else None


class DSM:
    """A single-band elevation GeoTIFF sampled bilinearly, one window at a time
    (at most MAX_WIN px across: a COG is read from the overview nearest that)."""

    def __init__(self, path, offset=0.0):
        from . import canopy_finder as CF
        self.offset = float(offset or 0.0)     # added to every sample (canopy over a DTM)
        role, info = raster_role(path)
        if role != "elevation":
            # an RGB orthomosaic taken for the DSM gave "elevations" of 0-255 and a
            # torn, mostly hidden overlay (C:\phase_one, 2026-11-24)
            raise ValueError(info.get("why") or f"{os.path.basename(path)} is not an elevation model")
        g = CF.georef(path)
        if g is None:
            raise ValueError(f"{os.path.basename(path)} is not a GeoTIFF with a georeference")
        self.path = str(path)
        self.geo = g
        self.crs = _crs_key(g)
        if self.crs is None:
            raise ValueError(f"the coordinate system of {os.path.basename(path)} is unknown")
        self.nodata = CF.file_nodata(path)
        self._win = None              # (ox, oy, sx, sy, z) -- z float32 with NaN for no data
        self._lock = threading.Lock()

    # -- windows --
    def _covers(self, w, x0, y0, x1, y1):
        ox, oy, sx, sy, z = w
        return ox <= x0 and oy <= y0 and ox + z.shape[1] * sx >= x1 and oy + z.shape[0] * sy >= y1

    def _load(self, x0, y0, x1, y1):
        from . import canopy_finder as CF
        g = self.geo
        mx, my = 0.25 * (x1 - x0) + 4, 0.25 * (y1 - y0) + 4
        x0, y0 = max(0.0, x0 - mx), max(0.0, y0 - my)
        x1, y1 = min(float(g.raw_w), x1 + mx), min(float(g.raw_h), y1 + my)
        if x1 <= x0 or y1 <= y0:
            return None
        fac = max(1.0, max(x1 - x0, y1 - y0) / float(MAX_WIN))
        if fac > 1.0:
            arr, real, (sx, sy), (ox, oy) = CF.read_raw_window(self.path, x0, y0, x1, y1, bands=[0], factor=fac)
            k = max(1, int(math.ceil(fac / max(sx, 1e-9) - 1e-6)))
            if k > 1:                                       # finish the reduction by striding
                arr, real = arr[::k, ::k], real[::k, ::k]
                sx, sy = sx * k, sy * k
        else:
            arr, real = CF.read_raw_window(self.path, x0, y0, x1, y1, bands=[0])
            sx = sy = 1.0
            ox, oy = math.floor(x0), math.floor(y0)
        z = np.asarray(arr)[:, :, 0].astype(np.float32)
        ok = real & np.isfinite(z) & (z > _NODATA_FLOOR)
        if self.nodata is not None:
            try:
                ok &= z != np.float32(self.nodata)
            except (TypeError, ValueError):
                pass
        z[~ok] = np.nan
        return (float(ox), float(oy), float(sx), float(sy), z)

    def sample_px(self, px, py):
        """Elevation at DSM pixel-edge coordinates (NaN outside / no data)."""
        px = np.asarray(px, np.float64).ravel()
        py = np.asarray(py, np.float64).ravel()
        out = np.full(px.shape, np.nan)
        fin = np.isfinite(px) & np.isfinite(py)
        if not fin.any():
            return out
        x0, x1 = float(px[fin].min()), float(px[fin].max()) + 1
        y0, y1 = float(py[fin].min()), float(py[fin].max()) + 1
        with self._lock:
            w = self._win
            if w is None or not self._covers(w, max(0.0, x0), max(0.0, y0),
                                             min(float(self.geo.raw_w), x1), min(float(self.geo.raw_h), y1)):
                w = self._load(x0, y0, x1, y1)
                if w is None:
                    return out
                self._win = w
        ox, oy, sx, sy, z = w
        h, wd = z.shape
        fx = (px[fin] - ox) / sx - 0.5                      # window pixel centres
        fy = (py[fin] - oy) / sy - 0.5
        inside = (fx >= -0.5) & (fy >= -0.5) & (fx <= wd - 0.5) & (fy <= h - 0.5)
        fx = np.clip(fx, 0, wd - 1)
        fy = np.clip(fy, 0, h - 1)
        i0 = np.minimum(np.floor(fx).astype(np.int64), max(0, wd - 2))
        j0 = np.minimum(np.floor(fy).astype(np.int64), max(0, h - 2))
        i1, j1 = np.minimum(i0 + 1, wd - 1), np.minimum(j0 + 1, h - 1)
        ax, ay = fx - i0, fy - j0
        v = ((z[j0, i0] * (1 - ax) + z[j0, i1] * ax) * (1 - ay)
             + (z[j1, i0] * (1 - ax) + z[j1, i1] * ax) * ay)
        v[~inside] = np.nan
        out[fin] = v + self.offset
        return out

    def sample_world(self, crs, x, y):
        X, Y = _convert(crs, self.crs, x, y)
        p = self.geo.world_to_px(np.column_stack((X.ravel(), Y.ravel())))
        return self.sample_px(p[:, 0], p[:, 1]).reshape(np.shape(x))

    def sample(self, lat, lon):
        return self.sample_world(_LL, lon, lat)

    def median_elevation(self):
        """Median elevation of the whole DSM (read at <= 512 px; cached)."""
        if getattr(self, "_median", None) is None:
            from . import canopy_finder as CF
            g = self.geo
            fac = max(1.0, max(g.raw_w, g.raw_h) / 512.0)
            r = CF.read_raw_window(self.path, 0, 0, g.raw_w, g.raw_h, bands=[0], factor=fac)
            z = np.asarray(r[0])[:, :, 0].astype(np.float32)
            ok = r[1] & np.isfinite(z) & (z > _NODATA_FLOOR)
            if self.nodata is not None:
                try:
                    ok &= z != np.float32(self.nodata)
                except (TypeError, ValueError):
                    pass
            self._median = float(np.median(z[ok])) + self.offset if ok.any() else float("nan")
        return self._median

    def range_around(self, lat, lon, radius_m, n=33):
        """(low, median, high) elevation within `radius_m` of a point (2nd /
        50th / 98th percentiles of an n x n grid), or None (no data there)."""
        r_lat = radius_m / M_PER_DEG_LAT
        r_lon = radius_m / (M_PER_DEG_LON * max(1e-6, math.cos(math.radians(lat))))
        gy, gx = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n), indexing="ij")
        z = self.sample(lat + gy.ravel() * r_lat, lon + gx.ravel() * r_lon)
        z = z[np.isfinite(z)]
        if not z.size:
            return None
        lo, med, hi = np.percentile(z, [2, 50, 98])
        return float(lo), float(med), float(hi)


def _mtime(path):
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0.0


@functools.lru_cache(maxsize=4)
def _dsm_cached(path, _mtime_key, offset):
    return DSM(path, offset)


def open_dsm(path, offset=0.0):
    """A cached DSM of `path`, `offset` m added to its elevations (ValueError
    when it is not a usable GeoTIFF)."""
    return _dsm_cached(os.path.abspath(str(path)), _mtime(path), float(offset or 0.0))


# ════════════════════════════════════════════════════════════════════════
# Camera
# ════════════════════════════════════════════════════════════════════════
def rotation(yaw_deg, tilt_deg=0.0, roll_deg=0.0):
    """3x3 matrix whose rows are the camera x / y / z axes in east-north-up."""
    y, t, r = (math.radians(float(v or 0.0)) for v in (yaw_deg, tilt_deg, roll_deg))
    x0 = np.array([math.cos(y), -math.sin(y), 0.0])       # image right
    up = np.array([math.sin(y), math.cos(y), 0.0])        # image top
    y0, z0 = -up, np.array([0.0, 0.0, -1.0])
    z1 = math.cos(t) * z0 + math.sin(t) * up               # tilt forward
    y1 = math.cos(t) * y0 + math.sin(t) * z0
    x2 = math.cos(r) * x0 - math.sin(r) * z1               # roll towards the right
    z2 = math.cos(r) * z1 + math.sin(r) * x0
    return np.vstack((x2, y1, z2))


class Camera:
    """A pinhole camera at (lat, lon, z) looking along R[2]; pixels are the raw
    file's pixel-edge coordinates."""

    def __init__(self, lat, lon, z, f_px, w, h, R, note=""):
        self.lat, self.lon, self.z = float(lat), float(lon), float(z)
        self.f = float(f_px)
        self.w, self.h = int(w), int(h)
        self.cx, self.cy = self.w / 2.0, self.h / 2.0
        self.R = np.asarray(R, np.float64)
        self.note = note
        self._kx = M_PER_DEG_LON * math.cos(math.radians(self.lat))

    def enu(self, lat, lon, z):
        return np.column_stack(((np.asarray(lon, np.float64).ravel() - self.lon) * self._kx,
                                (np.asarray(lat, np.float64).ravel() - self.lat) * M_PER_DEG_LAT,
                                np.asarray(z, np.float64).ravel() - self.z))

    def latlon(self, E, N):
        return self.lat + np.asarray(N, np.float64) / M_PER_DEG_LAT, self.lon + np.asarray(E, np.float64) / self._kx

    def project(self, lat, lon, z):
        """Ground points -> (N, 2) raw px and a mask (in front of the camera)."""
        c = self.enu(lat, lon, z) @ self.R.T
        ok = np.isfinite(c).all(axis=1) & (c[:, 2] > 1e-6)
        d = np.where(ok, c[:, 2], 1.0)
        uv = np.column_stack((self.cx + self.f * c[:, 0] / d, self.cy + self.f * c[:, 1] / d))
        uv[~ok] = np.nan
        return uv, ok

    def rays(self, pts):
        p = np.asarray(pts, np.float64).reshape(-1, 2)
        dc = np.column_stack(((p[:, 0] - self.cx) / self.f, (p[:, 1] - self.cy) / self.f, np.ones(len(p))))
        d = dc @ self.R
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def on_plane(self, pts, z):
        """Where the rays of raw px `pts` meet the level z: (lat, lon, ok)."""
        d = self.rays(pts)
        ok = d[:, 2] < -1e-6
        t = np.where(ok, (float(z) - self.z) / np.where(ok, d[:, 2], -1.0), np.nan)
        ok &= t > 0
        lat, lon = self.latlon(t * d[:, 0], t * d[:, 1])
        return lat, lon, ok


def _xmp_re(tag):
    # attribute (tag="v") or element (<tag>v</tag>) form; v may be a rational "a/b"
    return re.compile(rb'(?<![A-Za-z])' + tag.encode()
                      + rb'(?:\s*=\s*"|>)\s*([+\-0-9.eE]+(?:/[0-9.eE+\-]+)?)')


_XMP_TAGS = {k: _xmp_re(t) for k, t in (
    ("dji_pitch", "drone-dji:GimbalPitchDegree"), ("dji_roll", "drone-dji:GimbalRollDegree"),
    ("p1_pitch", "Camera:Pitch"), ("p1_roll", "Camera:Roll"), ("p1_yaw", "Camera:Yaw"))}


def _num(s):
    a, _, b = s.decode("ascii", "replace").partition("/")
    try:
        return float(a) / float(b) if b else float(a)
    except (ValueError, ZeroDivisionError):
        return None


@functools.lru_cache(maxsize=4096)
def _attitude_cached(path, _mtime_key):
    try:
        with open(path, "rb") as f:
            head = f.read(256 * 1024)
    except OSError:
        return {}
    out = {}
    for k, rx in _XMP_TAGS.items():
        m = rx.search(head)
        if m:
            v = _num(m.group(1))
            if v is not None:
                out[k] = v
    if b"ns.flir.com/xmp" in head:
        out["flir"] = True                    # its Camera: tags are the FLIR IMU's (flir_lean)
    return out


def camera_attitude(path, meta=None):
    """(tilt, roll, yaw or None, source) in degrees -- see the module doc for
    the conventions; yaw None keeps the flat model's heading. Read here rather
    than by canopy_finder_meta: only frames projected on a DSM need them, and
    the shared EXIF cache keeps its format."""
    meta = meta or {}
    if meta.get("pitch") is not None or meta.get("roll") is not None:      # DJI convention
        pitch = meta.get("pitch")
        return (float(pitch) + 90.0 if pitch is not None else 0.0), float(meta.get("roll") or 0.0), None, "EXIF"
    a = _attitude_cached(os.path.abspath(str(path)), _mtime(path))
    if "dji_pitch" in a or "dji_roll" in a:
        return a.get("dji_pitch", -90.0) + 90.0, a.get("dji_roll", 0.0), None, "DJI gimbal"
    if a.get("flir"):
        # FLIR Duo Pro R: the same Camera: tags, but -90 is nadir (Pitch -68..-90),
        # not the Phase One iXM's 0: read as one, every frame was "tilted -84° from
        # nadir" and got no DSM camera. Near nadir Yaw and Roll are one rotation
        # (the image heading is Yaw + Roll, within 10° of the flight-line
        # measurement for 78 % of 5,333 frames): the heading stays the flat
        # model's, and _camera_cached leans the camera (flir_lean)
        return 0.0, 0.0, None, ""
    if "p1_pitch" in a or "p1_yaw" in a:
        # Camera:Roll is positive towards the LEFT of the frame in this module's
        # convention: with the sign as written, frames with |roll| 2-4 deg were
        # 10-23 m off across their flight line; negated, all eastbound frames of
        # a P5 flight gave one ~4 m along-track GPS lag (Barro Colorado, 2026-11-24)
        return a.get("p1_pitch", 0.0), -a.get("p1_roll", 0.0), a.get("p1_yaw"), "Phase One IMU"
    return 0.0, 0.0, None, ""


def flir_lean(path):
    """(lean, azimuth) in degrees of a FLIR Duo Pro R frame's optical axis --
    90 + Camera:Pitch from nadir, towards Camera:Yaw -- or None.

    Its whole-frame alignments on an orthomosaic (attitude ignored), 4,003
    frames of 34 flights: the GPS "error" lies along Camera:Yaw (median +6.1 m;
    across it 0.0 m) and follows the camera height x tan(90 + Pitch) (r = 0.71;
    median 8.6 m), whichever way the flight line runs (2026-12-08)."""
    a = _attitude_cached(os.path.abspath(str(path)), _mtime(path))
    if not a.get("flir") or a.get("p1_pitch") is None or a.get("p1_yaw") is None:
        return None
    lean, az = 90.0 + float(a["p1_pitch"]), float(a["p1_yaw"])
    if lean < 0.0:                                    # past nadir: leaning the other way
        lean, az = -lean, az + 180.0
    if lean > 45.0:
        return None
    return lean, az % 360.0


def lean_to_tilt_roll(lean_deg, azimuth_deg, yaw_deg):
    """(tilt, roll) for rotation(yaw_deg, ...) whose optical axis leans
    `lean_deg` from nadir towards the azimuth `azimuth_deg` (exact, not the
    small-angle split)."""
    L, d = math.radians(lean_deg), math.radians(azimuth_deg - yaw_deg)
    roll = math.asin(max(-1.0, min(1.0, math.sin(L) * math.sin(d))))
    tilt = math.atan2(math.sin(L) * math.cos(d), math.cos(L))
    return math.degrees(tilt), math.degrees(roll)


#: Fewest frames of one flight with a measured ground size for flight_focal
FLIGHT_FOCAL_MIN_FRAMES = 8
_FF_CACHE = {}
_FF_LOCK = threading.Lock()


def flight_focal(path, dsm, z_offset=0.0):
    """(focal px, frames) of a camera with no usable sensor size, pooled over its
    flight -- the frames of the same folder and camera whose ground size was
    measured on the flight line (canopy_finder.calibrate_frame): the median of
    (GPS altitude + z_offset - median DSM within 20 m) / ground size. None with
    fewer than FLIGHT_FOCAL_MIN_FRAMES. Kept per process from the first call:
    the frames are located (and measured) before any search.

    Taken frame by frame, a FLIR Duo Pro R's focal length came out 3,300-5,200
    px (5th-95th percentile, 5,389 frames of 34 flights): each frame's ground
    size is measured on +-3 frames whose GPS lags the shutter, and the DSM is
    read under one point. The crown search allows +-8 % of scale
    (dsm_scale_range): 38 % of the matches stopped at a limit, following the
    frame's focal error (r = -0.49). Within a flight the focal length the
    matches imply varies +-3 % (IQR); between flights 3,600-4,280 px -- the
    GPS altitude's datum, which the pooled value absorbs (2026-12-08)."""
    from . import canopy_finder_meta as M
    key = (M.collection_key(path), dsm.path, dsm.offset, float(z_offset or 0.0))
    with _FF_LOCK:
        if key in _FF_CACHE:
            return _FF_CACHE[key]
    members = M.collection_members(path)
    vals = []
    for m in members:
        c = M.get_calibration("frame|" + os.path.normcase(os.path.abspath(m)))
        if not c or not c.get("gsd_m") or c.get("borrowed_from"):
            continue
        meta = M.get_meta(m, full=False) or {}
        if meta.get("lat") is None or meta.get("lon") is None or meta.get("alt_abs") is None:
            continue
        rng = dsm.range_around(float(meta["lat"]), float(meta["lon"]), 20.0)
        if rng is None:
            continue
        h = float(meta["alt_abs"]) + float(z_offset or 0.0) - rng[1]
        if 3.0 < h < 3000.0:
            vals.append(h / float(c["gsd_m"]))
    if len(vals) < FLIGHT_FOCAL_MIN_FRAMES:
        return None                           # not kept: more frames may be measured later
    out = (float(np.median(vals)), len(vals))
    with _FF_LOCK:
        _FF_CACHE[key] = out
    return out


def heading_measured(path):
    """True when a raw frame's heading is measured (an IMU / gimbal / EXIF yaw),
    False when it is only its GPS track (or unknown)."""
    from . import canopy_finder_meta as M
    try:
        meta = M.get_meta(path) or M.get_meta(path, full=False) or {}
        if meta.get("yaw") is not None:
            return True
        return camera_attitude(path, meta)[2] is not None
    except Exception:
        return False


def _flat_pose(g):
    """(lat, lon, yaw, ground size m/px) of the flat EXIF model of a raw frame."""
    t = g.transform
    lon0, lat0 = g.px_to_world([(g.raw_w / 2.0, g.raw_h / 2.0)])[0]
    e = t[1] * M_PER_DEG_LON * math.cos(math.radians(lat0))
    n = t[4] * M_PER_DEG_LAT
    yaw = math.degrees(math.atan2(-n, e)) % 360.0
    return float(lat0), float(lon0), yaw, math.hypot(e, n)


def camera_for(g, dsm, cfg=None):
    """(Camera, note) of a raw frame located by EXIF (`g`: its GeoRef, raw or
    .ax-composed), or (None, reason)."""
    cfg = cfg or {}
    b = _raw_geo(g)
    if b is None or b.kind != "exif":
        return None, "not a raw frame located by EXIF"
    sh = (cfg.get("camera_shift") or {}).get(os.path.normcase(os.path.abspath(b.path)))
    sh = (round(float(sh[0]), 3), round(float(sh[1]), 3)) if sh else (0.0, 0.0)
    return _camera_cached(b, dsm.path, dsm.offset, float(cfg.get("dsm_z_offset") or 0.0), _mtime(b.path),
                          _mtime(dsm.path), sh)


@functools.lru_cache(maxsize=1024)
def _camera_cached(b, dsm_path, surface_offset, z_offset, _mtime_key, _dsm_mtime_key, shift=(0.0, 0.0)):
    from . import canopy_finder_meta as M
    dsm = open_dsm(dsm_path, surface_offset)
    meta = M.get_meta(b.path) or M.get_meta(b.path, full=False) or {}
    lat, lon, yaw, gsd = _flat_pose(b)
    if shift and (shift[0] or shift[1]):
        # the frame aligned on an orthomosaic (frame_correction): its GPS error
        lat += shift[1] / M_PER_DEG_LAT
        lon += shift[0] / (M_PER_DEG_LON * math.cos(math.radians(lat)))
    tilt, roll, yaw_imu, att_src = camera_attitude(b.path, meta)
    if yaw_imu is not None:
        yaw = float(yaw_imu)
    if not att_src:
        lean = flir_lean(b.path)
        if lean is not None:                  # relative to the measured heading
            tilt, roll = lean_to_tilt_roll(lean[0], lean[1], yaw)
            att_src = "FLIR IMU"
    if abs(tilt) > 60.0:
        return None, f"camera tilted {tilt:.0f}° from nadir"
    R = rotation(yaw, tilt, roll)
    notes = []
    f_px = None
    focal, sw = meta.get("focal"), M.sensor_width_mm(meta, b.raw_w) if meta else None
    if focal and sw:
        f_px = float(focal) * b.raw_w / float(sw)
    # the DSM under the frame: straight below the camera, else nearby
    z_here = float(dsm.sample([lat], [lon])[0])
    agl = meta.get("alt_rel")
    if agl is None or agl <= 0:
        agl = M.typed_height(b.path)
    probe_r = max(10.0, 0.5 * float(agl or (f_px * gsd if f_px else 60.0)))
    rng = dsm.range_around(lat, lon, probe_r)
    if rng is None and not np.isfinite(z_here):
        return None, "the DSM has no data under this frame"
    if not np.isfinite(z_here):
        z_here = rng[1]
    z_cam = None
    z_gps = False
    alt = meta.get("alt_abs")
    if alt is not None:
        zc = float(alt) + z_offset
        if 3.0 < zc - z_here < 3000.0:
            z_cam, z_gps = zc, True
            notes.append(f"camera at GPS altitude{f' {z_offset:+g} m' if z_offset else ''}")
    if z_cam is None and agl and agl > 0:
        ground = (rng[0] if rng is not None else z_here) - dsm.offset     # the height is over the ground
        z_cam = ground + float(agl)
        notes.append(f"camera {float(agl):.0f} m over the DSM's lowest ground nearby")
    if z_cam is None and f_px:
        z_cam = z_here + f_px * gsd
        notes.append("camera height from the ground size")
    if z_cam is None or z_cam - z_here <= 1.0:
        return None, "no camera elevation (GPS altitude, height above ground or focal length)"
    if not f_px:
        pooled = flight_focal(b.path, dsm, z_offset) if z_gps else None
        if pooled:
            f_px = pooled[0]
            notes.append(f"focal length {f_px:.0f} px, pooled over {pooled[1]} frames of the flight")
        else:
            f_px = (z_cam - z_here) / max(gsd, 1e-6)
            notes.append("focal length from the ground size")
    if shift and (shift[0] or shift[1]):
        notes.append(f"frame aligned on the mosaic: camera moved {shift[0]:+.1f} m E, {shift[1]:+.1f} m N")
    if yaw_imu is not None or abs(tilt) > 0.5 or abs(roll) > 0.5:
        notes.append(f"{att_src}: {tilt:.1f}° tilt, {roll:.1f}° roll"
                     + (f", heading {yaw:.1f}°" if yaw_imu is not None else ""))
    return Camera(lat, lon, z_cam, f_px, b.raw_w, b.raw_h, R, "; ".join(notes)), ""


def _z_range(cam, dsm):
    """Elevations the rays of a frame can meet the DSM between."""
    corners = [(0, 0), (cam.w, 0), (cam.w, cam.h), (0, cam.h), (cam.cx, cam.cy)]
    z_ref = dsm.sample([cam.lat], [cam.lon])[0]
    if not np.isfinite(z_ref):
        r = dsm.range_around(cam.lat, cam.lon, 30.0)
        z_ref = r[1] if r else cam.z - 50.0
    lat, lon, ok = cam.on_plane(corners, z_ref)
    if ok.any():
        la, lo = lat[ok], lon[ok]
        gy, gx = np.meshgrid(np.linspace(la.min(), la.max(), 33), np.linspace(lo.min(), lo.max(), 33),
                             indexing="ij")
        z = dsm.sample(gy.ravel(), gx.ravel())
        z = z[np.isfinite(z)]
        if z.size:
            return float(z.min()) - 2.0, min(cam.z - 0.5, float(z.max()) + 15.0)
    return float(z_ref) - 30.0, min(cam.z - 0.5, float(z_ref) + 60.0)


def cast(cam, dsm, pts, z_range=None, step_m=0.5, max_levels=400):
    """First intersection of the rays of raw px `pts` with the DSM:
    (lat, lon, z, ok)."""
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    n = len(pts)
    d = cam.rays(pts)
    ok = d[:, 2] < -1e-6
    zlo, zhi = z_range or _z_range(cam, dsm)
    K = int(min(max_levels, max(8, math.ceil((zhi - zlo) / step_m) + 1)))
    levels = np.linspace(zhi, zlo, K)
    dz = np.where(ok, d[:, 2], -1.0)

    def at(zl):                                       # (n,) levels -> ground point of each ray
        t = (zl - cam.z) / dz
        return cam.latlon(t * d[:, 0], t * d[:, 1])

    # f = level - DSM: > 0 while the ray is above the surface
    T = ((levels[None, :] - cam.z) / dz[:, None])     # (n, K)
    lat, lon = cam.latlon(T * d[:, 0:1], T * d[:, 1:2])
    zs = dsm.sample(lat.ravel(), lon.ravel()).reshape(n, K)
    f = levels[None, :] - zs
    below = np.nan_to_num(f, nan=1.0) <= 0
    hit = below.any(axis=1) & ok
    k = np.argmax(below, axis=1)
    # f(a) > 0 >= f(b) on every ray that hit: bisection, all rays at once
    a, bz = levels[np.maximum(k - 1, 0)], levels[k]
    for _ in range(14):
        mz = 0.5 * (a + bz)
        la, lo = at(mz)
        zm = dsm.sample(la, lo)
        under = np.isfinite(zm) & (mz - zm <= 0)
        bz = np.where(under, mz, bz)
        a = np.where(under, a, mz)
    out_z = np.where(k == 0, levels[0], 0.5 * (a + bz))
    out_z[~hit] = np.nan
    la, lo = at(np.where(hit, out_z, zlo))
    la[~hit], lo[~hit] = np.nan, np.nan
    return la, lo, out_z, hit


# ════════════════════════════════════════════════════════════════════════
# Image <-> ground
# ════════════════════════════════════════════════════════════════════════
def px_to_ground(g, pts, dsm, cfg=None):
    """Frame px of `g` -> (lat, lon, z, ok, note). A raw frame casts its rays
    onto the DSM; a georeferenced image (orthomosaic) takes z from the DSM."""
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    if _raw_geo(g).kind == "exif":
        cam, why = camera_for(g, dsm, cfg)
        if cam is None:
            raise ValueError(why)
        la, lo, z, ok = cast(cam, dsm, _export_to_raw(g, pts))
        return la, lo, z, ok, cam.note
    if not g.located:
        raise ValueError("this image is not located")
    w = g.px_to_world(pts)
    lon, lat = _convert(_crs_key(g), _LL, w[:, 0], w[:, 1])
    z = dsm.sample(lat, lon)
    return lat, lon, z, np.isfinite(z), ""


def ground_to_px(g, lat, lon, z, dsm, cfg=None):
    """Ground points -> (frame px of `g`, ok, note)."""
    lat = np.asarray(lat, np.float64).ravel()
    lon = np.asarray(lon, np.float64).ravel()
    if _raw_geo(g).kind == "exif":
        cam, why = camera_for(g, dsm, cfg)
        if cam is None:
            raise ValueError(why)
        uv, ok = cam.project(lat, lon, z)
        out = _raw_to_export(g, np.nan_to_num(uv))
        out[~ok] = np.nan
        return out, ok, cam.note
    if not g.located:
        raise ValueError("this image is not located")
    X, Y = _convert(_LL, _crs_key(g), lon, lat)
    return g.world_to_px(np.column_stack((X, Y))), np.isfinite(X) & np.isfinite(Y), ""


def view_angle(g, pts, dsm, cfg=None):
    """The angle (deg) between the vertical and the ray from a raw frame's
    camera to the centre of `pts` (frame px): how obliquely the frame sees a
    crown, camera tilt and roll included -- which the distance to the frame
    centre misses: a Phase One frame banked 10.5 deg saw a crown near its centre
    16 deg off nadir, the frame beside it saw the same crown at 10 deg. None
    without a camera."""
    cam, _why = camera_for(g, dsm, cfg)
    if cam is None:
        return None
    c = np.asarray(pts, np.float64).reshape(-1, 2).mean(axis=0)
    d = cam.rays(_export_to_raw(g, c[None]))[0]
    return float(math.degrees(math.acos(max(-1.0, min(1.0, -float(d[2]))))))


def crown_height(g, pts, dsm, cfg=None, n=15):
    """The height of a crown's surface: the median of the DSM inside its outline
    (`pts`, frame px of `g` -- an orthomosaic samples the DSM there, a raw frame
    casts its rays onto it). None when the DSM has nothing there."""
    P = np.asarray(pts, np.float64).reshape(-1, 2)
    if len(P) < 3:
        return None
    x0, y0 = P.min(axis=0)
    x1, y1 = P.max(axis=0)
    gx, gy = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
    cand = np.column_stack((gx.ravel(), gy.ravel()))
    contour = P.astype(np.float32).reshape(-1, 1, 2)
    inside = np.array([cv2.pointPolygonTest(contour, (float(x), float(y)), False) >= 0 for x, y in cand])
    pts_in = cand[inside] if inside.sum() >= 5 else np.vstack((P, P.mean(axis=0)))
    try:
        _la, _lo, z, ok, _n = px_to_ground(g, pts_in, dsm, cfg)
    except Exception:
        return None
    z = np.asarray(z, np.float64)[np.asarray(ok, bool)]
    z = z[np.isfinite(z)]
    return float(np.median(z)) if z.size else None


def dsm_prior(src_geo, tg, src_pts, cfg=None):
    """The start of the Find canopy search through the DSM: (A0, geo_pts, note)
    -- A0 the 2x3 source px -> target px affine fitted around the crown, geo_pts
    the crown's vertices in the target -- or None when the DSM changes nothing
    (two orthomosaics) or can't be used here (note logged)."""
    cfg = cfg or {}
    path = cfg.get("dsm")
    if not path or "exif" not in (_raw_geo(src_geo).kind, _raw_geo(tg).kind):
        return None
    if not (src_geo.located and tg.located):
        return None
    try:
        dsm = open_dsm(path, cfg.get("dsm_surface_offset") or 0.0)
        P = np.asarray(src_pts, np.float64).reshape(-1, 2)
        x0, y0 = P.min(axis=0)
        x1, y1 = P.max(axis=0)
        m = 0.5 * max(x1 - x0, y1 - y0, 8.0)
        gx, gy = np.meshgrid(np.linspace(x0 - m, x1 + m, 7), np.linspace(y0 - m, y1 + m, 7))
        grid = np.column_stack((gx.ravel(), gy.ravel()))
        allp = np.vstack((grid, P))
        lat, lon, z, ok1, n1 = px_to_ground(src_geo, allp, dsm, cfg)
        zc = crown_height(src_geo, P, dsm, cfg) if cfg.get("dsm_rigid", True) else None
        if zc is not None:
            # The crown as ONE surface at its own height. Its outline is drawn
            # along the crown edge, where the DSM drops into the gaps between
            # crowns: each vertex projected at the DSM under it sat a median
            # 6.6 m below the crown top (heights spread 12.5 m round one
            # crown), so off nadir every vertex moved its own way and the
            # outline came out jagged and deformed (0.85 m RMS from the drawn
            # shape, up to 2.7 m; Phase One, Barro Colorado, 2026-11-26).
            if _raw_geo(src_geo).kind == "exif":
                cam, why = camera_for(src_geo, dsm, cfg)
                if cam is None:
                    raise ValueError(why)
                lat, lon, okp = cam.on_plane(_export_to_raw(src_geo, allp), zc)
                ok1 = np.asarray(okp, bool)
            z = np.full(len(allp), zc)
            ok1 = np.asarray(ok1, bool) & np.isfinite(lat) & np.isfinite(lon)
        q, ok2, n2 = ground_to_px(tg, lat, lon, z, dsm, cfg)
        ok = ok1 & ok2 & np.isfinite(q).all(axis=1)
        gok = ok[:len(grid)]
        if gok.sum() < 6:
            logging.info("[dsm] %s: the crown is not on the DSM", os.path.basename(tg.path))
            return None
        X = np.column_stack((grid[gok], np.ones(int(gok.sum()))))
        sol, *_ = np.linalg.lstsq(X, q[:len(grid)][gok], rcond=None)
        A0 = sol.T
        geo_pts = q[len(grid):].copy()
        bad = ~ok[len(grid):]
        if bad.any():                                    # a vertex off the DSM: the local fit there
            geo_pts[bad] = P[bad] @ A0[:, :2].T + A0[:, 2]
        note = "; ".join(x for x in ("DSM projection" + (f" at the crown's height ({zc:.1f} m)" if zc is not None
                                                          else ""), n1, n2) if x)
        return A0, geo_pts, note
    except Exception as e:
        logging.info("[dsm] %s: DSM not used (%s)", os.path.basename(getattr(tg, "path", "") or ""), e)
        return None


# ════════════════════════════════════════════════════════════════════════
# Whole-frame alignment: a frame's GPS error measured on an orthomosaic
# ════════════════════════════════════════════════════════════════════════
def frame_correction(frame_fp, ortho_fp, dsm, cfg=None):
    """The horizontal error of a raw frame's camera position, measured by
    registering the WHOLE frame -- orthorectified on the DSM -- on the
    orthomosaic: {"dE", "dN" (m to add to the camera), "rot_deg", "score",
    "agree_m", "ok", "why"}.

    One crown is too little to match a frame against a mosaic of another
    year (scores 0.10-0.16, wrong crowns); a whole frame -- some 75 x 95 m of
    canopy -- is not: on four Phase One P5 frames over Barro Colorado
    (Feb 2026 on the Nov 2024 mosaic, 2026-11-24) StackReg and the exhaustive
    search agreed within ~0.7 m on a 4-5 m GPS error per frame, and on
    P0194857 landed within 0.7 m of the error measured on its two palms.
    Both engines are run (CanoPie's own, colours matched first); the shift is
    used only when they agree within `frame_align_agree_m` (FRAME_ALIGN_AGREE_M, 5 m)."""
    from . import canopy_finder as CF
    cfg = cfg or {}
    key = _fc_key(frame_fp, ortho_fp, dsm, cfg)
    with _FC_LOCK:
        if key in _FC_CACHE:
            return dict(_FC_CACHE[key])
    out = _frame_correction(frame_fp, ortho_fp, dsm, cfg, CF)
    if not out.get("ok") and "reaches the search margin" in (out.get("why") or ""):
        # A shift at the edge of the window: a spurious maximum there, or a GPS
        # error larger than the margin -- a Phase One P5 flight over Barro
        # Colorado (Feb 2026) had its EXIF positions one or two exposures ahead
        # of the image, 12-26 m along track, both engines agreeing on frames the
        # 25 m margin turned down (2026-11-25). Searched once more with twice the
        # margin: a real shift stays put, inside the window, the engines agreeing.
        m2 = 2.0 * float(cfg.get("frame_align_margin_m", 25.0))
        wide = _frame_correction(frame_fp, ortho_fp, dsm, dict(cfg, frame_align_margin_m=m2), CF)
        if wide.get("ok"):
            out = dict(wide, margin_m=m2)
    if out.get("transient"):
        return out
    with _FC_LOCK:
        _FC_CACHE[key] = dict(out)
    return out


_FC_CACHE = {}
_FC_LOCK = threading.Lock()


def _fc_key(frame_fp, ortho_fp, dsm, cfg, mt=None, omt=None):
    """The cache key of a frame's own alignment on an orthomosaic (`mt`, `omt`:
    the two files' modification times when the caller already has them)."""
    return (os.path.normcase(os.path.abspath(str(frame_fp))), os.path.normcase(os.path.abspath(str(ortho_fp))),
            dsm.path, dsm.offset, float(cfg.get("dsm_z_offset") or 0.0),
            _mtime(frame_fp) if mt is None else mt, _mtime(ortho_fp) if omt is None else omt,
            float(cfg.get("frame_align_res_m", 0.5)), float(cfg.get("frame_align_margin_m", 25.0)),
            float(cfg.get("frame_align_agree_m", FRAME_ALIGN_AGREE_M)))


def remember_correction(frame_fp, ortho_fp, dsm, cfg, fc):
    """A frame's own alignment measured elsewhere (a search in a worker
    process) kept as if frame_correction had measured it here."""
    if not isinstance(fc, dict) or "ok" not in fc or fc.get("transient"):
        return
    key = _fc_key(frame_fp, ortho_fp, dsm, cfg or {})
    with _FC_LOCK:
        _FC_CACHE.setdefault(key, dict(fc))


# The small picture of a frame the alignment works on (the frame orthorectified
# on the DSM at its GPS position, on the orthomosaic's grid at frame_align_res_m),
# kept so that it is never made twice: making it reads and decodes the frame.
_OV_STASH = collections.OrderedDict()       # key -> (png bytes, x0, y0, step), oldest first
_OV_SIZE = [0]
_OV_LOCK = threading.Lock()


def _ov_key(frame_fp, ortho_fp, dsm, cfg, mt=None):
    return (os.path.normcase(os.path.abspath(str(frame_fp))), os.path.normcase(os.path.abspath(str(ortho_fp))),
            dsm.path, dsm.offset, float(cfg.get("dsm_z_offset") or 0.0), _mtime(frame_fp) if mt is None else mt,
            float(cfg.get("frame_align_res_m", 0.5)))


def stash_overlay(frame_fp, ortho_fp, dsm, cfg, rgba, xy, step):
    """Keep a frame's alignment picture (lossless, ~65 KB), newest last, within
    FLIGHT_OVERLAY_BYTES."""
    try:
        ok, buf = cv2.imencode(".png", np.ascontiguousarray(rgba))
    except Exception:
        ok = False
    if not ok:
        return
    _ov_put(_ov_key(frame_fp, ortho_fp, dsm, cfg or {}), (buf.tobytes(), float(xy[0]), float(xy[1]), float(step)))


def _ov_put(key, blob):
    with _OV_LOCK:
        old = _OV_STASH.pop(key, None)
        if old is not None:
            _OV_SIZE[0] -= len(old[0])
        _OV_STASH[key] = blob
        _OV_SIZE[0] += len(blob[0])
        while len(_OV_STASH) > 1 and _OV_SIZE[0] > FLIGHT_OVERLAY_BYTES:
            _k, gone = _OV_STASH.popitem(last=False)
            _OV_SIZE[0] -= len(gone[0])


def export_overlay(frame_fp, ortho_fp, dsm, cfg=None):
    """The kept picture as (png bytes, x0, y0, step) -- small enough to hand to
    another process -- or None."""
    with _OV_LOCK:
        return _OV_STASH.get(_ov_key(frame_fp, ortho_fp, dsm, cfg or {}))


def import_overlay(frame_fp, ortho_fp, dsm, cfg, blob):
    if blob and len(blob) == 4 and blob[0]:
        _ov_put(_ov_key(frame_fp, ortho_fp, dsm, cfg or {}), (bytes(blob[0]), float(blob[1]), float(blob[2]),
                                                               float(blob[3])))


def stashed_overlay(frame_fp, ortho_fp, dsm, cfg=None, key=None):
    """(rgba, (x0, y0), step) of a kept picture, or None."""
    key = key or _ov_key(frame_fp, ortho_fp, dsm, cfg or {})
    with _OV_LOCK:
        blob = _OV_STASH.get(key)
        if blob is not None:
            _OV_STASH.move_to_end(key)
    if blob is None:
        return None
    rgba = cv2.imdecode(np.frombuffer(blob[0], np.uint8), cv2.IMREAD_UNCHANGED)
    if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4:
        return None
    return rgba, (blob[1], blob[2]), blob[3]


def frame_overlay(frame_fp, ortho_fp, dsm, cfg=None):
    """A frame's alignment picture: the kept one, else made now (the frame is
    read) and kept. (rgba, (x0, y0) ortho px, step)."""
    from . import canopy_finder as CF
    cfg = cfg or {}
    got = stashed_overlay(frame_fp, ortho_fp, dsm, cfg)
    if got is not None:
        return got
    og = CF.frame_for(ortho_fp)
    ogsd = float(min(CF.gsd_m(og, og.raw_w / 2.0, og.raw_h / 2.0)))
    step = max(1.0, float(cfg.get("frame_align_res_m", 0.5)) / max(ogsd, 1e-9))
    base = {k: v for k, v in cfg.items() if k in ("dsm_z_offset", "dsm_surface_offset")}
    rgba, xy, st = overlay_on(og, frame_fp, dsm, base, step=step)
    stash_overlay(frame_fp, ortho_fp, dsm, cfg, rgba, xy, st)
    return rgba, xy, st


def _frame_correction(frame_fp, ortho_fp, dsm, cfg, CF):
    return _group_correction([frame_fp], ortho_fp, dsm, cfg, CF)


def _group_correction(frames, ortho_fp, dsm, cfg, CF):
    """Register the frames, orthorectified on the DSM on one grid and laid
    side by side (the first one on top), as ONE image on the orthomosaic."""
    res_m = float(cfg.get("frame_align_res_m", 0.5))
    margin_m = float(cfg.get("frame_align_margin_m", 25.0))
    agree = float(cfg.get("frame_align_agree_m", FRAME_ALIGN_AGREE_M))
    base = {k: v for k, v in cfg.items() if k in ("dsm_z_offset", "dsm_surface_offset")}
    out = {"dE": 0.0, "dN": 0.0, "rot_deg": 0.0, "score": None, "agree_m": None, "ok": False, "why": "",
           "frames": len(frames)}
    og = CF.frame_for(ortho_fp)                   # the file's own frame: metres do not depend on its .ax
    if og is None or og.kind != "geotiff":
        out["why"] = "the orthomosaic is not georeferenced"
        return out
    ogsd = float(min(CF.gsd_m(og, og.raw_w / 2.0, og.raw_h / 2.0)))
    step = max(1.0, res_m / max(ogsd, 1e-9))
    parts, errs, unread = [], [], False
    for fp in frames:
        kept = stashed_overlay(fp, ortho_fp, dsm, cfg) if len(frames) == 1 else None
        if kept is not None and abs(kept[2] - step) < 1e-6:
            parts.append(kept)                    # the same pixels (lossless), no read
            continue
        for attempt in (0, 1):
            try:
                parts.append(overlay_on(og, fp, dsm, base, step=step))
                if len(frames) == 1:
                    stash_overlay(fp, ortho_fp, dsm, cfg, *parts[-1])
                break
            except Exception as e:
                msg = str(e)
                geometric = any(s in msg for s in ("not a raw frame", "does not reach", "outside the orthomosaic",
                                                   "no camera", "tilted", "no data under"))
                if not geometric and attempt == 0:
                    # A frame streamed from a cloud drive can fail to read now and then
                    # ("cannot decode"): read once more before giving up. Reported as
                    # "no frame reaches the orthomosaic", six of twenty Phase One frames
                    # that had aligned in an earlier run came out unaligned (2026-11-26)
                    time.sleep(2.0)
                    continue
                unread |= not geometric
                errs.append(msg)
                logging.info("[dsm] %s left out of the alignment: %s", os.path.basename(str(fp)), e)
                break
    if not parts:
        out["why"] = (f"the frame could not be read ({errs[0]})" if unread and len(frames) == 1
                      else "no frame reaches the orthomosaic")
        out["transient"] = unread             # not cached: the next search reads it again
        return out
    x0 = min(p[1][0] for p in parts)
    y0 = min(p[1][1] for p in parts)
    x1 = max(p[1][0] + p[0].shape[1] * step for p in parts)
    y1 = max(p[1][1] + p[0].shape[0] * step for p in parts)
    w, h = int(round((x1 - x0) / step)), int(round((y1 - y0) / step))
    rgba = np.zeros((h, w, 4), np.uint8)
    for a_, (px, py), _st in reversed(parts):               # the first frame ends on top
        ox, oy = int(round((px - x0) / step)), int(round((py - y0) / step))
        hh, ww = a_.shape[:2]
        sub = rgba[oy:oy + hh, ox:ox + ww]
        m_ = a_[:sub.shape[0], :sub.shape[1], 3] > 0
        sub[m_] = a_[:sub.shape[0], :sub.shape[1]][m_]
    gsd = step * ogsd
    m = int(round(margin_m / gsd))
    r = CF.read_raw_window(ortho_fp, x0 - m * step, y0 - m * step, x0 + (w + m) * step, y0 + (h + m) * step,
                           bands=list(range(min(3, CF.file_band_count(ortho_fp)))),
                           factor=step if step > 1.5 else 1.0)
    T = cv2.resize(np.ascontiguousarray(r[0]), (w + 2 * m, h + 2 * m), interpolation=cv2.INTER_AREA)
    if T.ndim == 2:
        T = T[:, :, None]
    Treal = cv2.resize(r[1].astype(np.uint8), (w + 2 * m, h + 2 * m), interpolation=cv2.INTER_NEAREST) > 0
    T8 = CF.to_uint8(T, Treal)
    out.update(frames=len(parts))
    # a mosaic without blue (R, G, G) registers on green (canopy_finder.copies_green)
    return _align_on(og, rgba, T8, Treal, m, x0, y0, step, margin_m, agree, out, CF,
                     "the frame and the orthomosaic hardly overlap",
                     engine_cfg={"reg_band": 2} if CF.copies_green(T, Treal) else None)


def _align_on(og, rgba, T8, Treal, m, x0, y0, step, margin_m, agree, out, CF, no_overlap, engine_cfg=None,
              engines=None):
    """Register `rgba` (a frame on the orthomosaic's grid, `step` ortho px per
    px, its top-left at ortho px (x0, y0)) on the target T8 (the same grid, m
    px of margin around it) with both engines; fills `out` (dE, dN, rot_deg,
    score, agree_m, ok, why). Shared by the alignment on the orthomosaic and
    on the flight's own frames; `engine_cfg` adds to the engines' settings.
    With one engine in `engines` the shift is measured but never trusted (ok
    stays False): a screen (flight_check_frames)."""
    h, w = rgba.shape[:2]
    ref = np.ascontiguousarray(rgba[..., :3])
    rv = rgba[..., 3] > 0
    if T8.shape[2] != 3:
        T8 = np.repeat(T8[:, :, :1], 3, axis=2)
    if rv.sum() < 1000 or Treal[m:m + h, m:m + w].mean() < 0.3:
        out["why"] = no_overlap
        return out
    try:
        ref = CF.hist_match_cdf(ref, np.ascontiguousarray(T8[m:m + h, m:m + w]), rv, Treal[m:m + h, m:m + w])
    except Exception:
        pass
    ecfg = CF.merged_cfg(dict({"angle_range": 4.0, "angle_step": 0.5}, **(engine_cfg or {})))
    c = np.array([w / 2.0, h / 2.0])
    found = []
    engines = tuple(engines) if engines else (CF.stackreg_align, CF.exhaustive_align)
    for eng in engines:
        try:
            q2t, info = eng(np.ascontiguousarray(ref), rv, T8, Treal, rv.copy(), ecfg)
        except Exception as e:
            logging.info("[dsm] frame alignment engine failed: %s", e)
            continue
        moved = q2t[:, :2] @ c + q2t[:, 2] - (c + m)          # work px, in the ortho's raw grid orientation
        found.append((moved, math.degrees(math.atan2(q2t[1, 0], q2t[0, 0])), float(info.get("score") or -1)))
    if len(found) < len(engines):
        out["why"] = "registration failed"
        return out
    # work px -> ortho raw px -> world -> lat/lon -> metres east / north
    cx, cy = x0 + c[0] * step, y0 + c[1] * step
    oc = _crs_key(og)

    def en(moved):
        p_ = og.px_to_world([(cx, cy), (cx + moved[0] * step, cy + moved[1] * step)])
        lon, lat = _convert(oc, _LL, p_[:, 0], p_[:, 1])
        return np.array([(lon[1] - lon[0]) * M_PER_DEG_LON * math.cos(math.radians(lat[0])),
                         (lat[1] - lat[0]) * M_PER_DEG_LAT])
    v = [en(mv) for mv, _a, _s in found]
    mean = np.mean(v, axis=0)
    out.update(dE=float(mean[0]), dN=float(mean[1]), rot_deg=float(np.mean([a for _m, a, _s in found])),
               score=float(max(s_ for _m, _a, s_ in found)), agree_m=None)
    if len(v) < 2:
        out["why"] = "one engine only (a screen, not an alignment)"
        return out
    gap = float(np.hypot(*(v[0] - v[1])))
    out["agree_m"] = gap
    if gap > agree:
        out["why"] = f"StackReg and the exhaustive search disagree by {gap:.1f} m"
        if engines == (CF.stackreg_align, CF.exhaustive_align):
            # StackReg's own answer, kept: the frame's flight can confirm it
            # (flight_confirm_frames). Where the canopy changed between the mosaic
            # and the flight, StackReg is right about half the time and the
            # exhaustive search rarely (BCI run 2, 238 such frames: 53 % and 20 %
            # within 5 m of where their flight puts them)
            out["sr"] = {"dE": float(v[0][0]), "dN": float(v[0][1]), "score": float(found[0][2])}
    elif float(np.hypot(*mean)) > 0.95 * margin_m:
        out["why"] = f"the shift ({float(np.hypot(*mean)):.0f} m) reaches the search margin"
    else:
        out["ok"] = True
    return out


def frame_neighbours(frame_fp, k, max_turn_deg=45.0, max_gap=None):
    """Up to k frames taken just before / after `frame_fp` on the same flight
    line (same folder and camera, in name = time order, heading within
    max_turn_deg): nearest in the sequence first."""
    from . import canopy_finder_meta as M
    if k <= 0:
        return []
    members = M.collection_members(frame_fp)
    me = os.path.normcase(os.path.abspath(str(frame_fp)))
    idx = next((i for i, p in enumerate(members) if os.path.normcase(os.path.abspath(p)) == me), None)
    if idx is None:
        return []

    def heading(p):
        m = M.get_meta(p, full=False)
        if m is None:
            M.fetch([p], full=False)
            m = M.get_meta(p, full=False) or {}
        a = camera_attitude(p, m)[2]
        return a if a is not None else m.get("track")
    h0 = heading(frame_fp)
    out = []
    max_gap = max_gap or 3 * k
    for d in range(1, max_gap + 1):
        for j in (idx - d, idx + d):
            if 0 <= j < len(members) and len(out) < k:
                h = heading(members[j])
                if h0 is None or h is None or abs((h - h0 + 180.0) % 360.0 - 180.0) <= max_turn_deg:
                    out.append(members[j])
        if len(out) >= k:
            break
    return out


def group_correction(frames, ortho_fp, dsm, cfg=None):
    """frame_correction of several frames registered together (cached)."""
    from . import canopy_finder as CF
    cfg = cfg or {}
    key = (tuple(os.path.normcase(os.path.abspath(str(f))) for f in frames),
           os.path.normcase(os.path.abspath(str(ortho_fp))), dsm.path, dsm.offset,
           float(cfg.get("dsm_z_offset") or 0.0), _mtime(ortho_fp),
           float(cfg.get("frame_align_res_m", 0.5)), float(cfg.get("frame_align_margin_m", 25.0)),
           float(cfg.get("frame_align_agree_m", FRAME_ALIGN_AGREE_M)))
    with _FC_LOCK:
        if key in _FC_CACHE:
            return dict(_FC_CACHE[key])
    out = _group_correction(list(frames), ortho_fp, dsm, cfg, CF)
    with _FC_LOCK:
        _FC_CACHE[key] = dict(out)
    return out


def best_correction(frame_fp, ortho_fp, dsm, cfg=None):
    """The frame's own alignment and, with cfg["frame_align_neighbours"] = k,
    the frame registered together with its k neighbours on the flight line
    (they share its GPS error): the trusted one with the best score wins
    (the group only when the frame alone is not trusted or scores lower).
    Adds "source": "frame" | "group of N" (or keeps the one the alignment has:
    StackReg confirmed by the frame's flight, flight_confirm_frames)."""
    cfg = cfg or {}
    own = dict(frame_correction(frame_fp, ortho_fp, dsm, cfg))
    own.setdefault("source", "frame")
    k = int(cfg.get("frame_align_neighbours", 0) or 0)
    if k <= 0:
        return own
    try:
        nb = frame_neighbours(frame_fp, k)
    except Exception as e:
        logging.info("[dsm] neighbours of %s not found: %s", os.path.basename(str(frame_fp)), e)
        nb = []
    if not nb:
        return own
    grp = dict(group_correction([frame_fp] + nb, ortho_fp, dsm, cfg))
    grp["source"] = f"group of {grp.get('frames', len(nb) + 1)} frames"
    cands = [c for c in (own, grp) if c.get("ok")]
    if not cands:
        own["why"] = (own.get("why") or "") + f"; with {len(nb)} neighbours: {grp.get('why')}"
        return own
    return max(cands, key=lambda c: (c.get("score") or -1.0))


_FLIGHT_POS = {}                 # (folder, name pattern) -> (dir mtime, paths, E m, N m, lat0, lon0)
_FLIGHT_POS_LOCK = threading.Lock()
_FLIGHT_IDX = {}                 # id(paths) -> (paths, {normcase path: index})
_FLIGHT_SEEN = {}                # frame path -> (its flight's key, when it was last looked up)
FLIGHT_POS_TTL_S = 30.0


def _flight_positions(frame_fp):
    """The frames of `frame_fp`'s flight (folder, camera) and their GPS
    positions as metres east / north of the first one: (paths, E, N). Read once
    per folder (the EXIF headers are cached by canopy_finder_meta)."""
    from . import canopy_finder_meta as M
    me = os.path.normcase(os.path.abspath(str(frame_fp)))
    now = time.monotonic()
    with _FLIGHT_POS_LOCK:
        # asked for this frame a moment ago: the folder is not listed and stat'ed again
        # (once a canvas, 6 ms and more on a cloud drive)
        seen = _FLIGHT_SEEN.get(me)
        hit = _FLIGHT_POS.get(seen[0]) if seen is not None and now - seen[1] < FLIGHT_POS_TTL_S else None
    if hit is not None:
        return hit[1], hit[2], hit[3]
    d = os.path.dirname(os.path.abspath(str(frame_fp)))
    members = M.collection_members(frame_fp)
    try:
        stamp = (os.stat(d).st_mtime, len(members))
    except OSError:
        stamp = (None, len(members))
    key = (os.path.normcase(d), members[0] if members else "")
    with _FLIGHT_POS_LOCK:
        hit = _FLIGHT_POS.get(key)
        if len(_FLIGHT_SEEN) > 50000:
            _FLIGHT_SEEN.clear()
        _FLIGHT_SEEN[me] = (key, now)
    if hit is not None and hit[0] == stamp:
        return hit[1], hit[2], hit[3]
    missing = [p for p in members if M.get_meta(p, full=False) is None]
    if missing:
        M.fetch(missing, full=False)              # headers only (64-256 KB each), cached
    paths, lat, lon = [], [], []
    for p in members:
        m = M.get_meta(p, full=False) or {}
        if m.get("lat") is None or m.get("lon") is None:
            continue
        paths.append(p)
        lat.append(float(m["lat"]))
        lon.append(float(m["lon"]))
    lat, lon = np.asarray(lat, np.float64), np.asarray(lon, np.float64)
    if len(paths):
        E = (lon - lon[0]) * M_PER_DEG_LON * math.cos(math.radians(lat[0]))
        N = (lat - lat[0]) * M_PER_DEG_LAT
    else:
        E = N = np.zeros(0)
    with _FLIGHT_POS_LOCK:
        _FLIGHT_POS[key] = (stamp, paths, E, N)
    return paths, E, N


def _flight_near(frame_fp, max_m=FLIGHT_ALIGN_M):
    """[(distance m, dE, dN, path)] of the other frames of the flight whose
    GPS lies within max_m of `frame_fp`'s, nearest first."""
    paths, E, N = _flight_positions(frame_fp)
    me = os.path.normcase(os.path.abspath(str(frame_fp)))
    with _FLIGHT_POS_LOCK:
        hit = _FLIGHT_IDX.get(id(paths))
    if hit is None or hit[0] is not paths:
        # one pass over the flight's names (normcase + abspath of 778 paths took 12 ms a call)
        hit = (paths, {os.path.normcase(os.path.abspath(p)): i for i, p in enumerate(paths)})
        with _FLIGHT_POS_LOCK:
            if len(_FLIGHT_IDX) > 16:
                _FLIGHT_IDX.clear()
            _FLIGHT_IDX[id(paths)] = hit
    idx = hit[1].get(me)
    if idx is None:
        return []
    dE, dN = E - E[idx], N - N[idx]
    d = np.hypot(dE, dN)
    near = np.nonzero((d <= max_m) & (np.arange(len(paths)) != idx))[0]
    return [(float(d[i]), float(dE[i]), float(dN[i]), paths[i]) for i in near[np.argsort(d[near])]]


def flight_neighbours(frame_fp, max_m=FLIGHT_ALIGN_M, n=None):
    """The frames of the same flight (folder, camera) whose GPS lies within
    max_m of `frame_fp`'s, nearest first (at most n): its own flight line and
    the lines beside it (the sidelap)."""
    out = [p for _d, _e, _n, p in _flight_near(frame_fp, max_m)]
    return out if n is None else out[:int(n)]


def _fl_key(frame_fp, ortho_fp, dsm, cfg, mt=None):
    return ("flight", os.path.normcase(os.path.abspath(str(frame_fp))), os.path.normcase(os.path.abspath(str(ortho_fp))),
            dsm.path, dsm.offset, float(cfg.get("dsm_z_offset") or 0.0), _mtime(frame_fp) if mt is None else mt,
            float(cfg.get("frame_align_res_m", 0.5)),
            float(cfg.get("frame_align_flight_margin_m", FLIGHT_ALIGN_MARGIN_M)),
            float(cfg.get("frame_align_agree_m", FRAME_ALIGN_AGREE_M)))


def _flight_keys(fp, ortho_fp, dsm, cfg, memo=None):
    """(alignment key, flight-alignment key, picture key) of a frame. The keys
    hold the file's modification time -- a stat, slow on a cloud drive (56
    neighbours x 66 canvases of one crown: 10 of 12.7 s) -- so one call's
    `memo` keeps them, and the three keys of a frame share one stat (they
    took four: a third of the time of a check of 60 frames)."""
    k = os.path.normcase(os.path.abspath(str(fp)))
    if memo is not None and k in memo:
        return memo[k]
    mt = _mtime(fp)
    ko = ("#ortho mtime", str(ortho_fp))
    omt = memo.get(ko) if memo is not None else None
    if omt is None:
        omt = _mtime(ortho_fp)
        if memo is not None:
            memo[ko] = omt
    keys = (_fc_key(fp, ortho_fp, dsm, cfg, mt, omt), _fl_key(fp, ortho_fp, dsm, cfg, mt),
            _ov_key(fp, ortho_fp, dsm, cfg, mt))
    if memo is not None:
        memo[k] = keys
    return keys


def _flight_state(fp, ortho_fp, dsm, cfg, memo=None):
    """How a frame of the flight stands: ("ok", fc) aligned on the orthomosaic,
    ("flight", fc) aligned on its flight, ("bad", fc) neither, ("new", None)
    never measured (not read yet)."""
    kfc, kfl, _kov = _flight_keys(fp, ortho_fp, dsm, cfg, memo)
    with _FC_LOCK:
        own = _FC_CACHE.get(kfc)
        fl = _FC_CACHE.get(kfl)
    if own is not None and own.get("ok"):
        return "ok", own
    if fl is not None and fl.get("ok"):
        return "flight", fl
    if own is not None:
        return "bad", own
    return "new", None


def _m_per_px(og, cx, cy):
    """2 x 2: the metres east / north of one orthomosaic pixel right and one
    down at (cx, cy), as _align_on measures a shift."""
    oc = _crs_key(og)
    p_ = og.px_to_world([(cx, cy), (cx + 1.0, cy), (cx, cy + 1.0)])
    lon, lat = _convert(oc, _LL, p_[:, 0], p_[:, 1])
    kx = M_PER_DEG_LON * math.cos(math.radians(lat[0]))
    return np.array([[(lon[1] - lon[0]) * kx, (lon[2] - lon[0]) * kx],
                     [(lat[1] - lat[0]) * M_PER_DEG_LAT, (lat[2] - lat[0]) * M_PER_DEG_LAT]])


def _flight_canvas(frame_fp, ortho_fp, dsm, cfg, og, CF, memo=None, part=None, skip=()):
    """The frame's own picture at its GPS position, and around it the aligned
    frames of its flight, each picture moved by its own alignment (the ones
    aligned on the orthomosaic on top, best score first). Returns a dict:
    rgba, x0, y0, step, T (rgba, m px of margin around the frame), m, cover
    (share of the frame the anchors cover), used (their names), flight (how
    many of them were themselves aligned on the flight). `part` = (k, n) keeps
    every n-th anchor from the k-th (two halves that share no frame: the
    check's vote); the frames in `skip` (normcase paths) are left out."""
    max_m = float(cfg.get("frame_align_flight_m", FLIGHT_ALIGN_M))
    margin_m = float(cfg.get("frame_align_flight_margin_m", FLIGHT_ALIGN_MARGIN_M))
    memo = {} if memo is None else memo
    pics = memo.setdefault("#pictures", {})

    def picture(fp, read):
        """A frame's kept picture (decoded once a call), or made now if `read`."""
        kov = _flight_keys(fp, ortho_fp, dsm, cfg, memo)[2]
        got = pics.get(kov)
        if got is None:
            got = stashed_overlay(fp, ortho_fp, dsm, cfg, key=kov)
            if got is None and read:
                got = frame_overlay(fp, ortho_fp, dsm, cfg)
            if got is not None:
                pics[kov] = got
        return got
    rgba, (x0, y0), step = picture(frame_fp, True)
    h, w = rgba.shape[:2]
    ogsd = float(min(CF.gsd_m(og, og.raw_w / 2.0, og.raw_h / 2.0)))
    m = int(round(margin_m / (step * ogsd)))
    wx0, wy0 = x0 - m * step, y0 - m * step
    T = np.zeros((h + 2 * m, w + 2 * m, 4), np.uint8)
    jinv = np.linalg.inv(_m_per_px(og, x0 + w * step / 2.0, y0 + h * step / 2.0))
    anchors = []
    for d, _e, _n, fp in _flight_near(frame_fp, max_m):
        if skip and os.path.normcase(os.path.abspath(str(fp))) in skip:
            continue
        state, fc = _flight_state(fp, ortho_fp, dsm, cfg, memo)
        if state in ("ok", "flight"):
            anchors.append((0 if state == "ok" else 1, -(fc.get("score") or 0.0), d, fp, fc))
    # the anchors the check confirmed against their own flight go on top
    anchors.sort(key=lambda a: (0 if a[4].get("flight_check") == "confirmed" else 1,) + a[:3])
    rv = rgba[..., 3] > 0
    n_rv = max(1, int(rv.sum()))
    if part is not None:
        # dealt in turn from the anchor that covers most of the frame, so that each
        # part covers about as much (dealt by score, 7 anchors gave 0.65 and 0.38)
        def share(a):
            got = picture(a[3], False)
            if got is None:
                return 0.0
            a_, (ax0, ay0), _st = got
            dx, dy = jinv @ np.array([a[4]["dE"], a[4]["dN"]], np.float64)
            ox, oy = int(round((ax0 + dx - x0) / step)), int(round((ay0 + dy - y0) / step))
            yy0, xx0 = max(0, oy), max(0, ox)
            yy1, xx1 = min(h, oy + a_.shape[0]), min(w, ox + a_.shape[1])
            if yy1 <= yy0 or xx1 <= xx0:
                return 0.0
            return float(((a_[yy0 - oy:yy1 - oy, xx0 - ox:xx1 - ox, 3] > 0) & rv[yy0:yy1, xx0:xx1]).sum())
        ranked = sorted(anchors, key=lambda a: -share(a))
        mine = {id(a) for a in ranked[int(part[0])::max(1, int(part[1]))]}
        anchors = [a for a in anchors if id(a) in mine]
    used, n_flight, unread = [], 0, []

    def lay(fp, fc, got):
        a_, (ax0, ay0), _st = got
        dx, dy = jinv @ np.array([fc["dE"], fc["dN"]], np.float64)
        ox, oy = int(round((ax0 + dx - wx0) / step)), int(round((ay0 + dy - wy0) / step))
        yy0, xx0 = max(0, oy), max(0, ox)
        yy1, xx1 = min(T.shape[0], oy + a_.shape[0]), min(T.shape[1], ox + a_.shape[1])
        if yy1 <= yy0 or xx1 <= xx0:
            return False
        sub = T[yy0:yy1, xx0:xx1]
        src = a_[yy0 - oy:yy1 - oy, xx0 - ox:xx1 - ox]
        put = (src[..., 3] > 0) & (sub[..., 3] == 0)
        if not put.any():
            return False
        sub[put] = src[put]
        return True

    def cover():
        return float(((T[m:m + h, m:m + w, 3] > 0) & rv).sum()) / n_rv
    for gen, _s, d, fp, fc in anchors:
        got = picture(fp, False)
        if got is None:
            unread.append((gen, d, fp, fc))
            continue
        if lay(fp, fc, got):
            used.append(os.path.basename(str(fp)))
            n_flight += gen
    # an aligned frame whose picture was not kept (another session, or dropped
    # from the stash) is read again only while the frame is not covered
    min_cover = float(cfg.get("frame_align_flight_min_cover", FLIGHT_ALIGN_MIN_COVER))
    for gen, d, fp, fc in sorted(unread, key=lambda u: u[:2]):
        if cover() >= max(min_cover, 0.8) or not cfg.get("frame_align_flight_read", True):
            break
        try:
            got = picture(fp, True)
        except Exception as e:
            logging.info("[dsm] anchor %s left out: %s", os.path.basename(str(fp)), e)
            continue
        if lay(fp, fc, got):
            used.append(os.path.basename(str(fp)))
            n_flight += gen
    return {"rgba": rgba, "x0": x0, "y0": y0, "step": step, "T": T, "m": m, "cover": cover(), "used": used,
            "flight": n_flight}


def _flight_attempt(frame_fp, ortho_fp, dsm, cfg, og, CF, canvas=None, memo=None, engines=None):
    """One registration of a frame on the aligned frames of its flight that are
    known now (no new frame is read). The dict of frame_correction, plus
    "anchors", "cover" and "source"."""
    out = {"dE": 0.0, "dN": 0.0, "rot_deg": 0.0, "score": None, "agree_m": None, "ok": False, "why": "",
           "anchors": [], "cover": 0.0, "source": "frame"}
    try:
        c = canvas or _flight_canvas(frame_fp, ortho_fp, dsm, cfg, og, CF, memo)
    except Exception as e:
        out["why"] = f"the frame could not be read ({e})"
        out["transient"] = True
        return out
    margin_m = float(cfg.get("frame_align_flight_margin_m", FLIGHT_ALIGN_MARGIN_M))
    agree = float(cfg.get("frame_align_agree_m", FRAME_ALIGN_AGREE_M))
    out.update(anchors=list(c["used"]), cover=round(c["cover"], 3),
               source=f"on {len(c['used'])} frames of the same flight")
    if not c["used"] or c["cover"] < float(cfg.get("frame_align_flight_min_cover", FLIGHT_ALIGN_MIN_COVER)):
        out["why"] = f"the {len(c['used'])} aligned frame(s) of the flight around it cover {100 * c['cover']:.0f}% of it"
        return out
    T = c["T"]
    # the exhaustive search keeps only poses with min_canopy_frac of the frame's
    # BOX on real target pixels (0.5): an orthomosaic is real everywhere, but the
    # frames of a flight leave empty corners around a tilted frame, so the gate
    # is lowered here; the two engines must still agree
    out = _align_on(og, c["rgba"], np.ascontiguousarray(T[..., :3]), T[..., 3] > 0, c["m"], c["x0"], c["y0"],
                    c["step"], margin_m, agree, out, CF, "the aligned frames of the flight hardly cover it",
                    engine_cfg={"min_canopy_frac": float(cfg.get("frame_align_flight_min_frac", 0.25))},
                    engines=engines)
    floor = float(cfg.get("frame_align_flight_min_score", FLIGHT_ALIGN_MIN_SCORE))
    if out.get("ok") and (out.get("score") or 0.0) < floor:
        out["ok"] = False
        out["why"] = f"the engines agree but score only {out['score']:.2f} (under {floor:.2f})"
    return out


def _flight_trials(todo, ortho_fp, dsm, cfg, n, memo=None, exclude=()):
    """The frames of the flight worth reading to anchor `todo` (frames that
    failed on the orthomosaic), best first, at most n. First the ones known to
    be aligned whose picture is not kept (a sure anchor for one read); then the
    ones never read: those that overlap a frame of `todo` most (by GPS, the
    footprint taken from that frame's own picture), and less the more frames
    around them already failed -- they see the same changed canopy."""
    from . import canopy_finder as CF
    max_m = float(cfg.get("frame_align_flight_m", FLIGHT_ALIGN_M))
    bad_r = float(cfg.get("frame_align_flight_bad_m", 25.0))
    og = CF.frame_for(ortho_fp)
    ogsd = float(min(CF.gsd_m(og, og.raw_w / 2.0, og.raw_h / 2.0)))
    cand, sure, bad = {}, {}, {}
    for f in todo:
        kov = _flight_keys(f, ortho_fp, dsm, cfg, memo)[2]
        got = stashed_overlay(f, ortho_fp, dsm, cfg, key=kov)
        # the picture's box is that of a turned frame: about its footprint, in m
        wm, hm = (got[0].shape[1] * ogsd * got[2], got[0].shape[0] * ogsd * got[2]) if got is not None else (70.0, 90.0)
        paths, E, N = _flight_positions(f)
        me = os.path.normcase(os.path.abspath(str(f)))
        idx = next((i for i, p in enumerate(paths) if os.path.normcase(os.path.abspath(p)) == me), None)
        if idx is None:
            continue
        bad[me] = (float(E[idx]), float(N[idx]))
        for d, dE, dN, p in _flight_near(f, max_m):
            k = os.path.normcase(os.path.abspath(p))
            state, _fc = _flight_state(p, ortho_fp, dsm, cfg, memo)
            pos = (float(E[idx]) + dE, float(N[idx]) + dN)
            ov = max(0.0, 1.0 - abs(dE) / wm) * max(0.0, 1.0 - abs(dN) / hm)
            if state == "bad":
                bad[k] = pos
            elif state == "new":
                if ov > cand.get(k, (0.0,))[0]:
                    cand[k] = (ov, p, pos)
            elif ov > sure.get(k, (0.0,))[0]:
                with _OV_LOCK:
                    kept = _flight_keys(p, ortho_fp, dsm, cfg, memo)[2] in _OV_STASH
                if not kept:
                    sure[k] = (ov, p)
    out = [p for k, (ov, p) in sorted(sure.items(), key=lambda kv: -kv[1][0]) if k not in exclude and ov > 0.05]
    ranked = []
    for k, (ov, p, pos) in cand.items():
        if k in bad or k in exclude or ov <= 0.05:
            continue
        nb = sum(1 for q in bad.values() if math.hypot(q[0] - pos[0], q[1] - pos[1]) <= bad_r)
        ranked.append((ov / (1.0 + nb), p))
    ranked.sort(key=lambda r: -r[0])
    return (out + [p for _s, p in ranked])[:max(0, int(n))]


def flight_align_frames(frames, ortho_fp, dsm, cfg=None, workers=1, cancel=None, progress=None):
    """Align raw frames that would not align on the orthomosaic on the frames
    of their own flight: {frame path: the dict of frame_correction, plus
    "anchors", "cover", "source"}.

    The aligned frames of the flight around a frame are laid on the
    orthomosaic's grid from the pictures kept by the search (no frame is read
    for that) and the frame is registered on them with both engines. The
    best-covered frame goes first, and a frame aligned this way is an anchor
    for the next ones, so the alignment grows from the aligned frames into
    the patch of canopy that changed. Only when no frame is covered are new
    frames read, `workers` at a time, the likeliest anchors first
    (_flight_trials), frame_align_flight_try of them at most."""
    from . import canopy_finder as CF
    cfg = cfg or {}
    out, todo = {}, []
    for fp in dict.fromkeys(frames):
        with _FC_LOCK:
            hit = _FC_CACHE.get(_fl_key(fp, ortho_fp, dsm, cfg))
        if hit is not None and hit.get("ok"):
            out[fp] = dict(hit)
        else:
            todo.append(fp)
    og = CF.frame_for(ortho_fp)
    if og is None or og.kind != "geotiff":
        for fp in todo:
            out[fp] = {"ok": False, "why": "the orthomosaic is not georeferenced", "anchors": [], "cover": 0.0}
        return out
    budget = int(cfg.get("frame_align_flight_try", FLIGHT_ALIGN_TRY))
    # new frames are read a few at a time: around tree28, 4 to 8 were enough whatever
    # the batch (2 to 4 of them aligned), and 12 at once read 12
    batch = max(1, min(int(workers or 1), 6))
    stopped = (lambda: bool(cancel is not None and cancel()))
    last, read = {}, 0
    asked = set()                   # the new frames read in this call (one that cannot be read is not asked twice)
    memo = {}                       # this call's keys and decoded pictures
    quiet = dict(cfg, frame_align_flight_read=False)
    while todo and not stopped():
        # every frame the anchors known now cover, the best covered first
        failed_now, canvases = set(), {}
        while todo and not stopped():
            best = None
            for fp in todo:
                if fp in failed_now:
                    continue
                c = canvases.get(fp)
                if c is None:
                    try:
                        c = canvases[fp] = _flight_canvas(fp, ortho_fp, dsm, quiet, og, CF, memo)
                    except Exception as e:
                        last[fp] = {"ok": False, "why": f"the frame could not be read ({e})", "anchors": [],
                                    "cover": 0.0, "transient": True}
                        failed_now.add(fp)
                        continue
                if best is None or c["cover"] > best[1]["cover"]:
                    best = (fp, c)
            if best is None:
                break
            fp, c = best
            fc = _flight_attempt(fp, ortho_fp, dsm, cfg, og, CF, canvas=c, memo=memo)
            last[fp] = fc
            if fc.get("ok"):
                with _FC_LOCK:
                    _FC_CACHE[_flight_keys(fp, ortho_fp, dsm, cfg, memo)[1]] = dict(fc)
                out[fp] = fc
                todo.remove(fp)
                failed_now.clear()                # one more anchor: the others are tried again,
                canvases.clear()                  # on pictures laid again
                if progress is not None:
                    progress(f"{os.path.basename(str(fp))} aligned on {len(fc['anchors'])} frame(s) of its flight")
            else:
                failed_now.add(fp)
        if not todo or stopped() or read >= budget or not cfg.get("frame_align_flight_read", True):
            break
        new = _flight_trials(todo, ortho_fp, dsm, cfg, min(batch, budget - read), memo, asked)
        asked.update(os.path.normcase(os.path.abspath(str(p))) for p in new)
        if not new:
            break
        if progress is not None:
            progress(f"reading {len(new)} more frame(s) of the flight")
        read += len(new)

        def trial(p):
            try:
                if _flight_state(p, ortho_fp, dsm, cfg, memo)[0] in ("ok", "flight"):
                    frame_overlay(p, ortho_fp, dsm, cfg)        # known aligned: only its picture is missing
                else:
                    frame_correction(p, ortho_fp, dsm, cfg)     # read once; its picture and result are kept
            except Exception as e:
                logging.info("[dsm] %s not usable as an anchor: %s", os.path.basename(str(p)), e)
        if batch > 1 and len(new) > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=min(batch, len(new))) as ex:
                list(ex.map(trial, new))
        else:
            for p in new:
                trial(p)
    for fp in todo:
        fc = dict(last.get(fp) or {"ok": False, "why": "no aligned frame of the flight around it", "anchors": [],
                                   "cover": 0.0})
        fc["read"] = read
        if not fc.get("transient"):
            with _FC_LOCK:
                _FC_CACHE[_fl_key(fp, ortho_fp, dsm, cfg)] = dict(fc, final=True)
        out[fp] = fc
    return out


class _Pictures:
    """Decoded frame pictures, the least recently used dropped past `n`: the
    check of a whole run would otherwise hold every frame's (130 KB each)."""

    def __init__(self, n=200):
        self.n, self.d, self.lock = int(n), collections.OrderedDict(), threading.Lock()

    def get(self, key):
        with self.lock:
            v = self.d.get(key)
            if v is not None:
                self.d.move_to_end(key)
            return v

    def __setitem__(self, key, v):
        with self.lock:
            self.d[key] = v
            self.d.move_to_end(key)
            while len(self.d) > self.n:
                self.d.popitem(last=False)


def _half_canvas(c):
    """A flight canvas at half its resolution (1 m at the default 0.5 m): what
    the check's screen works on. StackReg costs 64 ms on the full one, and the
    screen only asks whether the frame lands within metres of where it was put.
    None when the frame would be too small."""
    rgba, T, m = c["rgba"], c["T"], int(c["m"])
    h, w = rgba.shape[:2]
    if m % 2 or min(h, w) < 120:
        return None
    hh, hw, mh = h // 2, w // 2, m // 2

    def half(a, size):
        a = np.ascontiguousarray(a[:2 * size[1], :2 * size[0]])
        out = cv2.resize(a, size, interpolation=cv2.INTER_AREA)
        whole = out[..., 3] >= 255                   # only cells whose four pixels were all real
        out[~whole] = 0
        out[whole, 3] = 255
        return out
    return dict(c, rgba=half(rgba, (hw, hh)), T=half(T[:2 * (hh + m), :2 * (hw + m)], (hw + 2 * mh, hh + 2 * mh)),
                m=mh, step=2.0 * float(c["step"]))


def flight_check_frames(frames, ortho_fp, dsm, cfg=None, workers=1, cancel=None, progress=None):
    """Check the frames that aligned on the orthomosaic against the aligned
    frames of their own flight: {frame path: {"state", "apart_m", "anchors",
    "cover"}} for the ones that did align, state being

      "confirmed"  the flight places the frame where the orthomosaic did;
      "overruled"  the flight places it more than frame_align_check_m
                   (FLIGHT_CHECK_M) away, and of two halves of its anchors,
                   each alone, at least one agrees and neither places it
                   somewhere else again (a half that does not register says
                   nothing): its alignment on the orthomosaic is set aside
                   and the flight's stands in its place (a search then
                   reports it as aligned on its flight);
      "doubted"    the flight places it that far away but the halves do not
                   bear it out: nothing changes;
      "unchecked"  too few aligned frames around it, or they do not register.

    No frame is read: the pictures are the ones the searches kept. Every frame
    is first screened with StackReg alone on its anchors, at half the
    resolution; only one whose screen lands more than frame_align_agree_m from
    its own alignment gets both engines, and only one they place elsewhere
    gets the vote, on anchors that leave out the other such frames."""
    from . import canopy_finder as CF
    cfg = cfg or {}
    out = {}
    og = CF.frame_for(ortho_fp)
    if og is None or og.kind != "geotiff":
        return out
    agree = float(cfg.get("frame_align_agree_m", FRAME_ALIGN_AGREE_M))
    limit = float(cfg.get("frame_align_check_m", FLIGHT_CHECK_M))
    min_cover = float(cfg.get("frame_align_flight_min_cover", FLIGHT_ALIGN_MIN_COVER))
    quiet = dict(cfg, frame_align_flight_read=False)
    # a half of the anchors is asked to agree with all of them, not to stand alone: it
    # may cover less of the frame (7 anchors dealt in two covered 0.70 and 0.45)
    part_cfg = dict(quiet, frame_align_flight_min_cover=min(min_cover, FLIGHT_CHECK_PART_COVER))
    memo = {"#pictures": _Pictures()}
    stopped = (lambda: bool(cancel is not None and cancel()))
    own_of, todo = {}, []
    for fp in sorted(dict.fromkeys(frames), key=lambda p: os.path.basename(str(p))):
        kfc, kfl, kov = _flight_keys(fp, ortho_fp, dsm, cfg, memo)
        with _FC_LOCK:
            own, fl = _FC_CACHE.get(kfc), _FC_CACHE.get(kfl)
        if own is None:
            continue
        if own.get("overruled"):
            if fl is not None and fl.get("ok"):           # set aside earlier in this session
                out[fp] = {"state": "overruled", "apart_m": own.get("apart_m"),
                           "anchors": len(fl.get("anchors") or []), "cover": fl.get("cover")}
            continue
        if not own.get("ok"):
            continue
        if own.get("flight_check") == "confirmed":
            out[fp] = {"state": "confirmed", "apart_m": own.get("apart_m"), "anchors": None, "cover": None}
            continue
        with _OV_LOCK:
            kept = kov in _OV_STASH
        if not kept:
            out[fp] = {"state": "unchecked", "apart_m": None, "anchors": 0, "cover": 0.0,
                       "why": "its picture was not kept"}
            continue
        own_of[fp] = dict(own)
        todo.append(fp)

    def apart(a, b):
        return float(math.hypot(a["dE"] - b["dE"], a["dN"] - b["dN"]))

    def failed(fp, e):
        logging.info("[dsm] check of %s on its flight failed: %s", os.path.basename(str(fp)), e)
        return {"state": "unchecked", "apart_m": None, "anchors": 0, "cover": 0.0, "why": str(e)}

    def screen(fp):
        if stopped():
            return fp, None
        try:
            c = _flight_canvas(fp, ortho_fp, dsm, quiet, og, CF, memo)
            v = {"anchors": len(c["used"]), "cover": round(c["cover"], 3), "apart_m": None}
            if not c["used"] or c["cover"] < min_cover:
                return fp, dict(v, state="unchecked", why="too few aligned frames of the flight around it")
            q = _flight_attempt(fp, ortho_fp, dsm, quiet, og, CF, canvas=_half_canvas(c) or c, memo=memo,
                                engines=(CF.stackreg_align,))
            if q.get("score") is not None and apart(q, own_of[fp]) <= agree:
                return fp, dict(v, state="confirmed", apart_m=apart(q, own_of[fp]))
            return fp, dict(v, state="suspect")
        except Exception as e:
            return fp, failed(fp, e)
    n_w = max(1, min(int(workers or 1), 4))
    if n_w > 1 and len(todo) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=n_w) as ex:
            got = list(ex.map(screen, todo))
    else:
        got = [screen(fp) for fp in todo]

    def norm(fp):
        return os.path.normcase(os.path.abspath(str(fp)))

    def confirm(fp, v):
        """Remembered at once: a confirmed frame goes on top of the canvases made next."""
        out[fp] = dict(v, state="confirmed")
        with _FC_LOCK:
            hit = _FC_CACHE.get(_flight_keys(fp, ortho_fp, dsm, cfg, memo)[0])
            if hit is not None and hit.get("ok"):
                hit["flight_check"], hit["apart_m"] = "confirmed", v.get("apart_m")

    def attempt(fp, skip=(), part=None, acfg=None):
        return _flight_attempt(fp, ortho_fp, dsm, acfg or quiet, og, CF, memo=memo,
                               canvas=_flight_canvas(fp, ortho_fp, dsm, quiet, og, CF, memo, part=part, skip=skip))

    def facts(fl, d=None):
        return {"anchors": len(fl.get("anchors") or []), "cover": fl.get("cover"), "apart_m": d}
    suspects = []
    for fp, v in got:
        if v is None:
            continue
        if v["state"] == "confirmed":
            confirm(fp, v)
        elif v["state"] == "suspect":
            suspects.append(fp)
        else:
            out[fp] = v
    # a frame whose screen landed elsewhere: both engines, the confirmed anchors on top
    far = {}
    for fp in suspects:
        if stopped():
            break
        try:
            fl = attempt(fp)
        except Exception as e:
            out[fp] = failed(fp, e)
            continue
        if not fl.get("ok"):
            out[fp] = dict(facts(fl), state="unchecked", why=fl.get("why"))
        elif apart(fl, own_of[fp]) <= limit:
            confirm(fp, facts(fl, apart(fl, own_of[fp])))
        else:
            far[fp] = fl
    # frames their flight places elsewhere. A wrong frame among the anchors of a right
    # one moves it: a frame that agrees with its flight once ONE other such frame is
    # left out was moved by that frame, and is confirmed (the anchors on top first)
    moved = True
    while moved and len(far) > 1 and not stopped():
        moved = False
        for fp in list(far):
            used = list(far[fp].get("anchors") or [])
            rest = sorted((x for x in far if x != fp and os.path.basename(str(x)) in used),
                          key=lambda x: used.index(os.path.basename(str(x))))
            for x in rest[:3]:
                try:
                    h = attempt(fp, skip={norm(x)})
                except Exception:
                    continue
                if h.get("ok") and apart(h, own_of[fp]) <= limit:
                    confirm(fp, facts(h, apart(h, own_of[fp])))
                    del far[fp]
                    moved = True
                    break
    # the ones left: without the other such frames among the anchors, and two halves
    # of the anchors, each alone
    for fp in list(far):
        if stopped():
            break
        own = own_of[fp]
        others = {norm(x) for x in far if x != fp}
        try:
            fl = attempt(fp, skip=others) if others else far[fp]
            n = len(fl.get("anchors") or [])
            if not fl.get("ok"):
                out[fp] = dict(facts(fl), state="unchecked", why=fl.get("why"))
                continue
            d = apart(fl, own)
            v = facts(fl, d)
            if d <= limit:
                confirm(fp, v)
                continue
            # a half that does not register alone (too little of the frame, the engines
            # apart) says nothing; one that registers elsewhere says no
            votes = []
            for k in (0, 1):
                h = attempt(fp, skip=others, part=(k, 2), acfg=part_cfg)
                votes.append((apart(h, fl) <= agree) if h.get("ok") else None)
            if True not in votes or False in votes:
                out[fp] = dict(v, state="doubted",
                               why=f"{n} frames of its flight place it {d:.0f} m away, but " +
                                   ("half of them place it somewhere else again" if False in votes else
                                    "neither half of them registers alone"))
                continue
        except Exception as e:
            out[fp] = failed(fp, e)
            continue
        kfc, kfl, _kov = _flight_keys(fp, ortho_fp, dsm, cfg, memo)
        with _FC_LOCK:
            _FC_CACHE[kfc] = dict(own, ok=False, overruled=True, apart_m=d,
                                  why=(f"its alignment there ({own['dE']:+.1f} m E, {own['dN']:+.1f} m N) was set "
                                       f"aside: {n} frames of its flight place it {d:.0f} m away"))
            _FC_CACHE[kfl] = dict(fl, source=f"{fl.get('source')}; its own alignment on the mosaic, "
                                             f"{d:.0f} m away, set aside")
        out[fp] = dict(v, state="overruled")
        logging.info("[dsm] %s: alignment on the mosaic (%+.1f, %+.1f) set aside, %d frames of its flight place "
                     "it %.0f m away (%+.1f, %+.1f)", os.path.basename(str(fp)), own["dE"], own["dN"], n, d,
                     fl["dE"], fl["dN"])
        if progress is not None:
            progress(f"{os.path.basename(str(fp))}: {n} frames of its flight place it {d:.0f} m from where "
                     f"the mosaic did; the flight's alignment is used")
    return out


def flight_confirm_frames(frames, ortho_fp, dsm, cfg=None, workers=1, cancel=None, progress=None):
    """Frames whose two engines disagreed on the mosaic, StackReg's own answer
    (kept by _align_on as fc["sr"]) confirmed by the frame's own flight: the
    frame is aligned on the aligned frames of its flight (flight_correction,
    on the pictures kept, no frame read) and where that lands within
    frame_align_agree_m (5 m) of StackReg, StackReg's shift becomes the
    frame's alignment on the mosaic -- the flight, not the exhaustive search,
    as the second opinion. Where the canopy changed between the mosaic and
    the flight the exhaustive search rarely finds the frame (BCI run 2: 20 %
    of 238 such frames within 5 m of where their flight puts them) and
    StackReg does about half the time (53 %); StackReg alone would put the
    other half 10-60 m off, and its score does not tell which.
    Returns {fp: {"state": confirmed | not confirmed | no flight | unchecked,
    "apart_m", "anchors", "why"}}. `frame_align_sr_flight: False` in cfg
    switches it off (every frame unchecked)."""
    cfg = dict(cfg or {})
    agree = float(cfg.get("frame_align_agree_m", FRAME_ALIGN_AGREE_M))
    quiet = dict(cfg, frame_align_flight_read=False)          # the flight's kept pictures only
    out, todo = {}, []
    for fp in frames:
        kfc = _fc_key(fp, ortho_fp, dsm, cfg)
        with _FC_LOCK:
            own = _FC_CACHE.get(kfc)
        sr = (own or {}).get("sr")
        if not cfg.get("frame_align_sr_flight", True) or own is None or own.get("ok") or not sr:
            out[fp] = {"state": "unchecked"}
            continue
        todo.append((fp, kfc, own, sr))

    def one(item):
        fp, kfc, own, sr = item
        if cancel is not None and cancel():
            return fp, {"state": "unchecked"}
        kfl = _fl_key(fp, ortho_fp, dsm, cfg)
        with _FC_LOCK:
            known = kfl in _FC_CACHE

        def forget():
            # the flight's answer was only a second opinion here: an unconfirmed frame
            # is not placed by it afterwards (the flight pass decides that, for a crown
            # none of whose frames aligned)
            if not known:
                with _FC_LOCK:
                    _FC_CACHE.pop(kfl, None)
        try:
            fl = flight_correction(fp, ortho_fp, dsm, quiet)
        except Exception as e:
            forget()
            return fp, {"state": "no flight", "why": str(e)}
        if not fl.get("ok"):
            forget()
            return fp, {"state": "no flight", "why": fl.get("why")}
        gap = float(math.hypot(fl["dE"] - sr["dE"], fl["dN"] - sr["dN"]))
        n = len(fl.get("anchors") or [])
        if gap > agree:
            forget()
            return fp, {"state": "not confirmed", "apart_m": gap, "anchors": n}
        with _FC_LOCK:
            _FC_CACHE[kfc] = dict(own, ok=True, dE=sr["dE"], dN=sr["dN"], score=sr["score"], agree_m=gap, why="",
                                  source=f"StackReg alone, its flight ({n} frames) {gap:.1f} m from it")
        logging.info("[dsm] %s: StackReg's alignment (%+.1f, %+.1f) confirmed by %d frames of its flight, %.1f m "
                     "apart", os.path.basename(str(fp)), sr["dE"], sr["dN"], n, gap)
        return fp, {"state": "confirmed", "apart_m": gap, "anchors": n}

    if progress is not None and todo:
        progress(f"checking StackReg on {len(todo)} frame(s) against their own flight")
    if todo:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=max(1, min(int(workers or 1), len(todo)))) as ex:
            for fp, v in ex.map(one, todo):
                out[fp] = v
    return out


def flight_correction(frame_fp, ortho_fp, dsm, cfg=None):
    """One frame that will not align on the orthomosaic, aligned on its own
    flight (flight_align_frames; what that found for it before is kept)."""
    cfg = cfg or {}
    with _FC_LOCK:
        hit = _FC_CACHE.get(_fl_key(frame_fp, ortho_fp, dsm, cfg))
    if hit is not None and (hit.get("ok") or hit.get("final")):
        return dict(hit)
    return flight_align_frames([frame_fp], ortho_fp, dsm, cfg, workers=int(cfg.get("workers") or 4))[frame_fp]


def flight_keep(cfg, frame_fp, ortho_fp):
    """What a search hands back about a frame for the flight alignment: its own
    alignment on the orthomosaic and its alignment picture -- {"fc", "overlay"}
    (plain data, a few tens of KB), or None."""
    cfg = cfg or {}
    if not cfg.get("dsm"):
        return None
    dsm = open_dsm(cfg["dsm"], cfg.get("dsm_surface_offset") or 0.0)
    with _FC_LOCK:
        fc = _FC_CACHE.get(_fc_key(frame_fp, ortho_fp, dsm, cfg))
    blob = export_overlay(frame_fp, ortho_fp, dsm, cfg)
    if fc is None and blob is None:
        return None
    return {"fc": dict(fc) if fc is not None else None, "overlay": blob}


def flight_remember(cfg, frame_fp, ortho_fp, keep):
    """Take in what flight_keep handed back (from a worker process)."""
    cfg = cfg or {}
    if not keep or not cfg.get("dsm"):
        return
    dsm = open_dsm(cfg["dsm"], cfg.get("dsm_surface_offset") or 0.0)
    if keep.get("fc") is not None:
        remember_correction(frame_fp, ortho_fp, dsm, cfg, keep["fc"])
    if keep.get("overlay") is not None:
        import_overlay(frame_fp, ortho_fp, dsm, cfg, keep["overlay"])


_OO_CACHE = {}
_OO_LOCK = threading.Lock()


def ortho_offset(from_fp, to_fp, lat, lon, cfg=None, half_m=40.0):
    """Where a ground feature of the orthomosaic `from_fp` lies on `to_fp`
    around (lat, lon): {"dE", "dN" (m to add to a position on `from_fp`),
    "agree_m", "score", "ok", "why"} -- a (2 half_m) m window of `from_fp`,
    resampled onto the grid of `to_fp`, registered on `to_fp` with both engines
    (as frame_correction). Mosaics of one place from different surveys are
    rarely on one another: the Feb 2025 orthophoto of the BCI 50 ha plot sat
    ~2.5 m from the Nov 2024 mosaic and its DSM."""
    from . import canopy_finder as CF
    cfg = cfg or {}
    res_m = float(cfg.get("frame_align_res_m", 0.5))
    margin_m = float(cfg.get("ortho_offset_margin_m", 12.0))
    agree = float(cfg.get("frame_align_agree_m", 1.5))
    # kept per ~100 m cell (3 decimals) unless the caller wants it at the point
    # itself (cfg["ortho_offset_round"]: 5 decimals ~ 1 m): a mosaic's shift drifts
    # by metres across a plot, more than a 5 m crown search can absorb
    nd = int(cfg.get("ortho_offset_round", 3))
    key = (os.path.normcase(os.path.abspath(str(from_fp))), os.path.normcase(os.path.abspath(str(to_fp))),
           round(float(lat), nd), round(float(lon), nd), _mtime(from_fp), _mtime(to_fp), res_m, half_m, margin_m, agree)
    with _OO_LOCK:
        if key in _OO_CACHE:
            return dict(_OO_CACHE[key])
    out = {"dE": 0.0, "dN": 0.0, "agree_m": None, "score": None, "ok": False, "why": ""}
    try:
        ga, gb = CF.frame_for(from_fp), CF.frame_for(to_fp)
        X, Y = _convert(_LL, _crs_key(gb), np.array([float(lon)]), np.array([float(lat)]))
        cx, cy = gb.world_to_px(np.column_stack((X, Y)))[0]
        step = max(1.0, res_m / float(min(CF.gsd_m(gb, cx, cy))))
        n, m = int(round(2 * half_m / res_m)), int(round(margin_m / res_m))
        bands_b = list(range(min(3, CF.file_band_count(to_fp))))
        x0, y0 = cx - (n / 2.0 + m) * step, cy - (n / 2.0 + m) * step
        r = CF.read_raw_window(to_fp, x0, y0, x0 + (n + 2 * m) * step, y0 + (n + 2 * m) * step, bands=bands_b,
                               factor=step if step > 1.5 else 1.0)
        T = cv2.resize(np.ascontiguousarray(r[0]), (n + 2 * m, n + 2 * m), interpolation=cv2.INTER_AREA)
        Treal = cv2.resize(r[1].astype(np.uint8), (n + 2 * m, n + 2 * m), interpolation=cv2.INTER_NEAREST) > 0
        if T.ndim == 2:
            T = T[:, :, None]
        # the `from` window, resampled onto the centre n x n of that grid
        jj, ii = np.meshgrid(np.arange(n), np.arange(n))
        bx, by = cx + (jj - n / 2.0 + 0.5) * step, cy + (ii - n / 2.0 + 0.5) * step
        wb = gb.px_to_world(np.column_stack((bx.ravel(), by.ravel())))
        lo_, la_ = _convert(_crs_key(gb), _LL, wb[:, 0], wb[:, 1])
        Xa, Ya = _convert(_LL, _crs_key(ga), lo_, la_)
        pa = ga.world_to_px(np.column_stack((Xa, Ya)))
        ax0, ay0 = pa.min(axis=0) - 2
        ax1, ay1 = pa.max(axis=0) + 2
        fa = res_m / float(min(CF.gsd_m(ga, (ax0 + ax1) / 2.0, (ay0 + ay1) / 2.0)))
        bands_a = list(range(min(3, CF.file_band_count(from_fp))))
        ra = CF.read_raw_window(from_fp, ax0, ay0, ax1, ay1, bands=bands_a, factor=fa if fa > 1.5 else 1.0)
        if len(ra) == 4:
            A, Areal, (afx, afy), (aox, aoy) = ra
        else:
            (A, Areal), (afx, afy), (aox, aoy) = ra, (1.0, 1.0), (math.floor(ax0), math.floor(ay0))
        u = ((pa[:, 0] - aox) / afx).reshape(n, n).astype(np.float32)
        v = ((pa[:, 1] - aoy) / afy).reshape(n, n).astype(np.float32)
        A = np.ascontiguousarray(A, np.float32)
        if A.ndim == 2:
            A = A[:, :, None]
        ref = np.stack([cv2.remap(A[:, :, b], u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                        for b in range(A.shape[2])], axis=2)
        rv = cv2.remap(Areal.astype(np.float32), u, v, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                       borderValue=0) > 0.5
        if rv.mean() < 0.5 or Treal[m:m + n, m:m + n].mean() < 0.5:
            out["why"] = "the two mosaics hardly overlap here"
        else:
            T8 = CF.to_uint8(T, Treal)
            R8 = CF.to_uint8(ref, rv)
            if T8.shape[2] != 3:
                T8 = np.repeat(T8[:, :, :1], 3, axis=2)
            if R8.shape[2] != 3:
                R8 = np.repeat(R8[:, :, :1], 3, axis=2)
            try:
                R8 = CF.hist_match_cdf(R8, np.ascontiguousarray(T8[m:m + n, m:m + n]), rv, Treal[m:m + n, m:m + n])
            except Exception:
                pass
            ecfg = CF.merged_cfg({"angle_range": 1.0, "angle_step": 0.5})
            c = np.array([n / 2.0, n / 2.0])
            found = []
            for eng in (CF.stackreg_align, CF.exhaustive_align):
                try:
                    q2t, info = eng(np.ascontiguousarray(R8), rv, T8, Treal, rv.copy(), ecfg)
                except Exception as e:
                    logging.info("[dsm] mosaic offset engine failed: %s", e)
                    continue
                found.append((q2t[:, :2] @ c + q2t[:, 2] - (c + m), float(info.get("score") or -1)))
            if len(found) < 2:
                out["why"] = "registration failed"
            else:
                def en(moved):
                    p_ = gb.px_to_world([(cx, cy), (cx + moved[0] * step, cy + moved[1] * step)])
                    lo2, la2 = _convert(_crs_key(gb), _LL, p_[:, 0], p_[:, 1])
                    return np.array([(lo2[1] - lo2[0]) * M_PER_DEG_LON * math.cos(math.radians(la2[0])),
                                     (la2[1] - la2[0]) * M_PER_DEG_LAT])
                vv = [en(mv) for mv, _s in found]
                gap = float(np.hypot(*(vv[0] - vv[1])))
                mean = (vv[0] + vv[1]) / 2.0
                out.update(dE=float(mean[0]), dN=float(mean[1]), agree_m=gap, score=max(s for _m, s in found))
                if gap > agree:
                    out["why"] = f"StackReg and the exhaustive search disagree by {gap:.1f} m"
                elif float(np.hypot(*mean)) > 0.95 * margin_m:
                    out["why"] = f"the offset ({float(np.hypot(*mean)):.0f} m) reaches the search margin"
                else:
                    out["ok"] = True
    except Exception as e:
        out["why"] = f"offset not measured ({e})"
        return out                                     # a read that failed: not cached
    with _OO_LOCK:
        _OO_CACHE[key] = dict(out)
    return out


def frame_shift_cfg(cfg, frame_fp, ortho_fp):
    """cfg with this frame's camera corrected on this orthomosaic (when
    cfg["frame_align"] and a DSM are set and the alignment is trusted), and
    the note to report. When the frame does not align on `ortho_fp` and
    cfg["frame_align_ortho2"] names another mosaic (the one the DSM came with),
    it is aligned there and moved by the offset between the two mosaics
    (ortho_offset): Phase One frames that would not align on a Feb 2025
    orthophoto aligned on the Nov 2024 mosaic of the DSM's own survey (three
    of four frames of one crown, 2026-11-26). Never raises."""
    cfg = dict(cfg or {})
    user = (cfg.get("camera_shift_user") or {}).get(os.path.normcase(os.path.abspath(str(frame_fp))))
    if user is not None and cfg.get("dsm"):
        # the user moved a crown in this frame: that fixes where the frame is
        shifts = dict(cfg.get("camera_shift") or {})
        shifts[os.path.normcase(os.path.abspath(str(frame_fp)))] = (float(user[0]), float(user[1]))
        cfg["camera_shift"] = shifts
        return cfg, (f"frame aligned on the mosaic ({user[0]:+.1f} m E, {user[1]:+.1f} m N; "
                     f"placed by the crown you moved)")
    if not cfg.get("dsm") or not cfg.get("frame_align", False):
        return cfg, ""
    by_crown = (cfg.get("camera_shift_result") or {}).get(os.path.normcase(os.path.abspath(str(frame_fp))))
    try:
        dsm = open_dsm(cfg["dsm"], cfg.get("dsm_surface_offset") or 0.0)
        fc = best_correction(frame_fp, ortho_fp, dsm, cfg)
        if not fc.get("ok"):
            # aligned on its own flight earlier in this session (the flight pass, or the
            # check that set its alignment on the mosaic aside): that places it, for an
            # overlay or a stitch as for the search
            with _FC_LOCK:
                known = _FC_CACHE.get(_fl_key(frame_fp, ortho_fp, dsm, cfg))
            if known is not None and known.get("ok"):
                fc = dict(known)
        if by_crown is not None and not fc.get("ok"):
            # the frame did not align on the mosaic, but a crown was matched in it:
            # the matched crown places the frame (an overlay otherwise kept the
            # full GPS error, ~15-30 m, while the crown sat right in the browser:
            # tree54, 2026-11-27)
            shifts = dict(cfg.get("camera_shift") or {})
            shifts[os.path.normcase(os.path.abspath(str(frame_fp)))] = (float(by_crown[0]), float(by_crown[1]))
            cfg["camera_shift"] = shifts
            return cfg, (f"frame placed by its matched crown ({by_crown[0]:+.1f} m E, {by_crown[1]:+.1f} m N; "
                         f"it did not align on the mosaic: {fc.get('why') or 'no alignment'})")
    except Exception as e:
        logging.info("[dsm] frame alignment of %s failed: %s", os.path.basename(str(frame_fp)), e)
        return cfg, ""
    o2 = cfg.get("frame_align_ortho2")
    if not fc.get("ok") and o2 and os.path.isfile(str(o2)) and \
            os.path.normcase(os.path.abspath(str(o2))) != os.path.normcase(os.path.abspath(str(ortho_fp))):
        try:
            fc2 = best_correction(frame_fp, o2, dsm, cfg)
            if fc2.get("ok"):
                from . import canopy_finder as CF
                cam, _why = camera_for(CF.frame_for(frame_fp), dsm, cfg)
                off = ortho_offset(o2, ortho_fp, cam.lat, cam.lon, cfg) if cam is not None else {"ok": False}
                if off.get("ok"):
                    fc = dict(fc2, dE=fc2["dE"] + off["dE"], dN=fc2["dN"] + off["dN"],
                              source=f"on {os.path.basename(str(o2))}, moved by the mosaics' offset "
                                     f"({off['dE']:+.1f} m E, {off['dN']:+.1f} m N)")
                else:
                    fc["why"] = (fc.get("why") or "") + f"; aligned on {os.path.basename(str(o2))}, " \
                                                         f"but the offset between the mosaics not measured ({off.get('why')})"
            else:
                fc["why"] = (fc.get("why") or "") + f"; on {os.path.basename(str(o2))} too ({fc2.get('why')})"
        except Exception as e:
            logging.info("[dsm] alignment of %s on the second mosaic failed: %s", os.path.basename(str(frame_fp)), e)
    if not fc.get("ok") and cfg.get("frame_align_flight", False):
        try:
            fl = flight_correction(frame_fp, ortho_fp, dsm, cfg)
            if fl.get("ok"):
                fc = fl
            else:
                fc["why"] = (fc.get("why") or "") + f"; on the flight's own frames: {fl.get('why')}"
        except Exception as e:
            logging.info("[dsm] alignment of %s on its flight failed: %s", os.path.basename(str(frame_fp)), e)
    if not fc.get("ok"):
        return cfg, f"frame not aligned on the mosaic ({fc.get('why')})"
    shifts = dict(cfg.get("camera_shift") or {})
    shifts[os.path.normcase(os.path.abspath(str(frame_fp)))] = (fc["dE"], fc["dN"])
    cfg["camera_shift"] = shifts
    src = "" if fc.get("source", "frame") == "frame" else f", {fc['source']}"
    return cfg, (f"frame aligned on the mosaic ({fc['dE']:+.1f} m E, {fc['dN']:+.1f} m N; "
                 f"two methods {fc['agree_m']:.1f} m apart, score {fc['score']:.2f}{src})")


# ════════════════════════════════════════════════════════════════════════
# Overlay: a raw frame resampled onto an orthomosaic's grid
# ════════════════════════════════════════════════════════════════════════
def footprint_on(frame_geo, ortho_geo, dsm, cfg=None, n=9):
    """The outline of a raw frame on the DSM, in ortho frame px ((M, 2), ok)."""
    b = _raw_geo(frame_geo)
    t = np.linspace(0, 1, n)
    W, H = b.raw_w, b.raw_h
    edge = np.vstack((np.column_stack((t * W, 0 * t)), np.column_stack((W + 0 * t, t * H)),
                      np.column_stack(((1 - t) * W, H + 0 * t)), np.column_stack((0 * t, (1 - t) * H))))
    lat, lon, z, ok, _n = px_to_ground(b, edge, dsm, cfg)
    if not ok.any():
        return None, ok
    q, ok2, _ = ground_to_px(ortho_geo, lat, lon, z, dsm, cfg)
    return q, ok & ok2


def _visible(cam, uv, ok, lat, lon, z, bin_px, tol_m):
    """Ground points the camera sees (a z-buffer over raw-pixel bins): of the
    points falling in one bin, the nearest to the camera and those within
    tol_m behind it. Ground behind a crown or a canopy edge is hidden."""
    vis = np.zeros(len(uv), bool)
    idx = np.nonzero(ok)[0]
    if not len(idx):
        return vis
    depth = np.linalg.norm(cam.enu(np.asarray(lat)[idx], np.asarray(lon)[idx], np.asarray(z)[idx]), axis=1)
    b = max(1.0, float(bin_px))
    bx = np.floor(uv[idx, 0] / b).astype(np.int64)
    by = np.floor(uv[idx, 1] / b).astype(np.int64)
    nx = int(math.ceil(cam.w / b)) + 2
    key = (by + 1) * nx + (bx + 1)
    uniq, inv = np.unique(key, return_inverse=True)
    near = np.full(len(uniq), np.inf)
    np.minimum.at(near, inv, depth)
    vis[idx] = depth <= near[inv] + tol_m
    return vis


def overlay_on(ortho_geo, frame_path, dsm, cfg=None, max_px=2600, bands=None, cancel=None, step=None,
               window=None, geom_px=1.0):
    """A raw frame orthorectified on the DSM into the pixel grid of an
    orthomosaic (`ortho_geo`: its GeoRef, as the viewer shows it).

    Every output pixel is a ground point of the orthomosaic (z from the DSM)
    projected into the frame's camera and sampled there (backward mapping:
    no holes; ground hidden from the camera -- behind a crown or a canopy
    edge -- is left transparent, _visible).
    `window` (x0, y0, x1, y1 ortho px) keeps only that part of the frame, and
    `step` may then be below 1: a crown at the frame's own resolution (a Phase
    One frame has 6 mm pixels, an orthomosaic 2-5 cm).
    `max_px` caps a whole frame (no step): 2,600 px keeps a Phase One frame at
    the orthomosaic's own pixel (its footprint is ~2,300 ortho px across; at
    1,600 px the overlay was 6-7 cm, coarser than the 4.75 cm mosaic under it).
    `geom_px` (ortho px): the spacing of the camera geometry when the output is
    finer (see below).
    Returns (rgba uint8 (h, w, 4), (x0, y0) ortho px of the top-left corner,
    step = ortho px per output px)."""
    from . import canopy_finder as CF
    cfg = cfg or {}
    fg = CF.frame_for(frame_path)
    if fg is None or fg.kind != "exif":
        raise ValueError(f"{os.path.basename(frame_path)} is not a raw frame located by its EXIF GPS")
    cam, why = camera_for(fg, dsm, cfg)
    if cam is None:
        raise ValueError(why)
    fp_q, ok = footprint_on(fg, ortho_geo, dsm, cfg)
    if fp_q is None or ok.sum() < 3:
        raise ValueError("the frame does not reach the DSM")
    q = fp_q[ok]
    x0, y0 = np.floor(np.maximum(q.min(axis=0), 0))
    x1 = min(float(ortho_geo.raw_w), math.ceil(q[:, 0].max()))
    y1 = min(float(ortho_geo.raw_h), math.ceil(q[:, 1].max()))
    if window is not None:
        x0, y0 = max(x0, float(window[0])), max(y0, float(window[1]))
        x1, y1 = min(x1, float(window[2])), min(y1, float(window[3]))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("the frame is outside the orthomosaic")
    if step is None:
        step = max(1.0, max(x1 - x0, y1 - y0) / float(max_px))
    else:
        # a fixed grid shared by several frames: origin on a multiple of the step
        step = float(step)
        x0, y0 = math.floor(x0 / step) * step, math.floor(y0 / step) * step
    ow, oh = max(1, int(math.ceil((x1 - x0) / step))), max(1, int(math.ceil((y1 - y0) / step)))
    # The camera geometry (DSM, projection, what the camera sees) is computed
    # on a grid no finer than the orthomosaic's pixel -- the DSM is coarser
    # still (19 cm at BCI) -- and only the resampling of the frame runs at the
    # output's own pixel: a crown at the frame's native 6 mm then costs the
    # geometry of a 5 cm grid (k^2 = 64x fewer points), not 50 million rays.
    k = max(1, int(math.floor(float(geom_px) / step))) if geom_px else 1
    cw, ch = (ow - 1) // k + 1 + (1 if (ow - 1) % k else 0), (oh - 1) // k + 1 + (1 if (oh - 1) % k else 0)
    gx, gy = np.meshgrid(x0 + (np.arange(cw) * k + 0.5) * step, y0 + (np.arange(ch) * k + 0.5) * step)
    w = ortho_geo.px_to_world(np.column_stack((gx.ravel(), gy.ravel())))
    oc = _crs_key(ortho_geo)
    z = dsm.sample_world(oc, w[:, 0], w[:, 1])
    lon, lat = _convert(oc, _LL, w[:, 0], w[:, 1])
    if cancel is not None and cancel():
        return None
    uv, okp = cam.project(lat, lon, z)
    okp &= np.isfinite(z)
    # raw frame read at about the output resolution
    probe = uv[okp]
    if not len(probe):
        raise ValueError("the orthomosaic and the frame do not overlap on the DSM")
    span = np.ptp(probe, axis=0).max() if len(probe) > 1 else cam.w
    fac = max(1.0, span / float(max(ow, oh)))
    okp &= _visible(cam, uv, okp, lat, lon, z, bin_px=1.5 * max(fac, span / float(max(cw, ch))),
                    tol_m=max(1.0, 3.0 * k * step * min(CF.gsd_m(ortho_geo, x0, y0))))
    bb = bands if bands is not None else list(range(min(3, CF.file_band_count(frame_path))))
    if fac >= 1.5:
        arr, real, (sx, sy), (ox, oy) = CF.read_raw_window(frame_path, 0, 0, cam.w, cam.h, bands=bb, factor=fac)
    else:
        # at the frame's own resolution only the part the output needs is read:
        # a whole 128 MP frame converted to float32 took 1.5 GB and the crown
        # detail silently failed for lack of memory
        pv = uv[okp]
        u0, v0 = np.floor(np.maximum(pv.min(axis=0) - 4 - 2 * k, 0))
        u1 = min(float(cam.w), math.ceil(pv[:, 0].max() + 4 + 2 * k))
        v1 = min(float(cam.h), math.ceil(pv[:, 1].max() + 4 + 2 * k))
        arr, real = CF.read_raw_window(frame_path, u0, v0, u1, v1, bands=bb)
        sx = sy = 1.0
        ox, oy = float(u0), float(v0)
    mxc = ((uv[:, 0] - ox) / sx - 0.5).reshape(ch, cw).astype(np.float32)
    myc = ((uv[:, 1] - oy) / sy - 0.5).reshape(ch, cw).astype(np.float32)
    mxc[~okp.reshape(ch, cw)] = -1e6          # an unseen point spoils every output pixel it touches
    myc[~okp.reshape(ch, cw)] = -1e6
    del gx, gy, w, z, lon, lat, uv
    arr = np.asarray(arr)
    real8 = np.ascontiguousarray(real, dtype=np.uint8)
    direct = arr.dtype == np.uint8 and 1 <= arr.shape[2] <= 4
    if direct:
        arr = np.ascontiguousarray(arr if arr.shape[2] != 2 else np.concatenate((arr, arr[:, :, :1]), axis=2))
    nb = arr.shape[2]
    out = np.zeros((oh, ow, nb), np.uint8 if direct else np.float32)
    valid = np.zeros((oh, ow), bool)
    strip = max(1, (1 << 22) // max(1, ow))     # ~4 M output px a strip: the fine maps stay small
    for r0 in range(0, oh, strip):
        r1 = min(oh, r0 + strip)
        if k == 1:
            mx, my = mxc[r0:r1], myc[r0:r1]
        else:
            # fine pixel (j, i) is coarse (j / k, i / k): bilinear maps
            M = np.float32([[1.0 / k, 0, 0], [0, 1.0 / k, r0 / float(k)]])
            mx = cv2.warpAffine(mxc, M, (ow, r1 - r0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                borderMode=cv2.BORDER_REPLICATE)
            my = cv2.warpAffine(myc, M, (ow, r1 - r0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                borderMode=cv2.BORDER_REPLICATE)
        if direct:
            o = cv2.remap(arr, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            out[r0:r1] = o.reshape(r1 - r0, ow, nb)
            fin = True
        else:
            o = np.stack([cv2.remap(arr[:, :, i].astype(np.float32), mx, my, cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=0) for i in range(nb)], axis=2)
            out[r0:r1] = o
            fin = np.isfinite(o).all(axis=2)
        inside = cv2.remap(real8, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
        valid[r0:r1] = inside & fin
    u8 = _stretch_u8(out, valid)
    del out
    if u8.shape[2] == 1:
        u8 = np.repeat(u8, 3, axis=2)
    elif u8.shape[2] == 2:
        u8 = np.concatenate((u8, u8[:, :, :1]), axis=2)
    rgba = np.dstack((u8[:, :, :3], np.where(valid, 255, 0).astype(np.uint8)))
    return rgba, (float(x0), float(y0)), float(step)


def _stretch_u8(arr, valid, lo=0.5, hi=99.5, max_samples=2_000_000):
    """canopy_finder.to_uint8 (per band percentile stretch over the valid
    pixels) for outputs of tens of millions of pixels: the percentiles from at
    most `max_samples` valid pixels, a uint8 band mapped through a table."""
    from . import canopy_finder as CF
    n = arr.shape[0] * arr.shape[1]
    if n <= 4 * max_samples:
        return CF.to_uint8(arr, valid)
    idx = np.flatnonzero(valid) if valid is not None and valid.any() else np.arange(n)
    if len(idx) > max_samples:
        idx = idx[:: int(math.ceil(len(idx) / float(max_samples)))]
    out = np.zeros(arr.shape, np.uint8)
    for b in range(arr.shape[2]):
        band = arr[:, :, b]
        vals = band.reshape(-1)[idx].astype(np.float32)
        vals = vals[np.isfinite(vals)]
        if not vals.size:
            continue
        p0, p1 = np.percentile(vals, [lo, hi])
        if p1 <= p0:
            p1 = p0 + 1.0
        if band.dtype == np.uint8:
            lut = np.clip((np.arange(256, dtype=np.float32) - p0) * (255.0 / (p1 - p0)), 0, 255).astype(np.uint8)
            out[:, :, b] = cv2.LUT(np.ascontiguousarray(band), lut)
        else:
            out[:, :, b] = np.clip((np.nan_to_num(band, nan=p0) - p0) * (255.0 / (p1 - p0)), 0, 255).astype(np.uint8)
    return out



# ════════════════════════════════════════════════════════════════════════
# A big crown stitched from several raw frames
# ════════════════════════════════════════════════════════════════════════
#: the stitched crown's pixel: None = the frames' own (a Phase One frame has
#: ~6 mm pixels on the BCI canopy, the orthomosaic 4.75 cm)
STITCH_RES_M = None
#: a frame is moved at most this far by StackReg against the frames already
#: laid: a larger shift is a mismatch (four big crowns, 2026-11-27: 0.2-2.5 m)
STITCH_MAX_SHIFT_M = 3.0
#: a stitch is at most this many px across (a 45 m window at 6 mm is ~7,500):
#: beyond, its pixel is made coarser
STITCH_MAX_PX = 8000
#: a crown with at least this share inside one frame is "whole": not stitched
STITCH_WHOLE = 0.995
#: StackReg between frames runs at about this pixel (m): enough texture, fast
STITCH_REG_M = 0.08
#: a frame placed only by its own matched crown (it did not align: its GPS is
#: 12-30 m off, and a crown found at score 0.2-0.4 is often a neighbour) is
#: laid only when at least this share of it overlaps the frames laid before
#: it, StackReg moves it at most STITCH_MAX_SHIFT_M onto them, and the canopy
#: there correlates with theirs at least STITCH_CHECK_NCC -- compared at
#: STITCH_CHECK_RES_M, without what is larger than STITCH_CHECK_BLUR_M (the
#: light of each frame): crowns, gaps and shadows, which two views of one
#: place share; leaves do not (two aligned frames of one crown correlate
#: 0.0-0.5 at 8 cm). Nine crowns annotated on BCI (2026-11-28 to 12-01): the
#: 6 such frames that fit the frames laid before them by eye correlated
#: 0.38-0.72 with them; the 3 that did not, -0.05 to 0.08 (at most 0.19
#: anywhere within 6 m of where their match put them). A crown with no
#: structure at that scale (one even mass of fine leaves) leaves such a frame
#: out even when it is right.
STITCH_CHECK_OVERLAP = 0.25
STITCH_CHECK_NCC = 0.25
STITCH_CHECK_RES_M = 0.32
STITCH_CHECK_BLUR_M = 5.0


def crown_camera_shift(frame_fp, tg, frame_pts, src_geo, src_pts, dsm, fcfg):
    """(dE, dN) m: the camera shift of raw frame `frame_fp` (GeoRef `tg`) that
    puts the crown outlined at `frame_pts` (tg px) on the crown drawn at
    `src_pts` (src_geo px, a georeferenced mosaic), from the shift `fcfg`
    already holds for the frame (frame_shift_cfg). None when not computable."""
    key = os.path.normcase(os.path.abspath(str(frame_fp)))
    now = (fcfg.get("camera_shift") or {}).get(key, (0.0, 0.0))
    cam, _why = camera_for(tg, dsm, fcfg)
    zc = crown_height(src_geo, src_pts, dsm, fcfg)
    if cam is None or zc is None:
        return None
    w = src_geo.px_to_world([np.asarray(src_pts, np.float64).reshape(-1, 2).mean(axis=0)])
    lon_c, lat_c = _convert(_crs_key(src_geo), _LL, w[:, 0], w[:, 1])
    c_raw = _export_to_raw(tg, np.asarray(frame_pts, np.float64).reshape(-1, 2).mean(axis=0)[None])
    lat_u, lon_u, ok = cam.on_plane(c_raw, zc)
    if not ok[0]:
        return None
    dE = float((lon_c[0] - lon_u[0]) * M_PER_DEG_LON * np.cos(np.radians(lat_c[0])))
    dN = float((lat_c[0] - lat_u[0]) * M_PER_DEG_LAT)
    return (float(now[0]) + dE, float(now[1]) + dN)


def crown_on_mosaic(geo, src_geo, src_pts):
    """The crown drawn on `src_geo` (px) in the pixels of mosaic `geo`."""
    w = src_geo.px_to_world(np.asarray(src_pts, np.float64).reshape(-1, 2))
    a, b = _crs_key(src_geo), _crs_key(geo)
    if a != b:
        X, Y = _convert(a, b, w[:, 0], w[:, 1])
        w = np.column_stack((X, Y))
    return geo.world_to_px(w)


def place_frames(frames, ortho_fp, src_geo, src_pts, dsm, dsm_fp, cfg, cancel=None, progress=None):
    """Each frame's camera placed for stitching a crown: by its alignment on
    the mosaic or its flight (frame_shift_cfg), then -- when its crown was
    matched -- by that crown (crown_camera_shift), so the crown in the frame
    lands on the crown drawn on the mosaic. `frames`: [{"fp", "tg" (its
    GeoRef), "pts" (its crown, tg px), "view_deg", "matched", "aligned" (its
    alignment is known: cfg["camera_shift"] holds it), "moved" (the user moved
    its crown)}].

    Each placed frame says how it is placed ("placed_by"): "user" (a crown the
    user moved), "alignment" (aligned on the mosaic or its flight; the search
    keeps a crown matched in such a frame only within 5 m of its projection,
    dsm_aligned_max_move_m) or "crown" (only its own matched crown places it:
    the frame did not align, its GPS is 12-30 m off on a Phase One flight, and
    a crown found at score 0.2-0.4 is often a neighbour -- 9 frames of 16
    crowns annotated on BCI, 2026-11-28 to 12-01, moved 13-47 m by such
    matches; stitch_crown lays them only where the frames placed otherwise
    confirm them). A frame only the GPS places is left out. Returns (placed
    [{"fp", "cfg", "view_deg", "placed_by"}], left_out [(fp, why)]), or None
    when cancelled. Shared by Find canopy's stitch and the Claude annotator's
    raw-frame date."""
    placed, left_out = [], []
    for f in frames:
        if cancel is not None and cancel():
            return None
        if progress is not None:
            progress(f"placing {os.path.basename(str(f['fp']))}")
        key = os.path.normcase(os.path.abspath(str(f["fp"])))
        fcfg, note = frame_shift_cfg(dict(cfg or {}, dsm=dsm_fp), f["fp"], ortho_fp)
        user = bool(f.get("moved")) or ("placed by the crown you moved" in note and not f.get("aligned"))
        aligned = not user and (note.startswith("frame aligned") or
                                (bool(f.get("aligned")) and key in (fcfg.get("camera_shift") or {})))
        by = "user" if user else "alignment" if aligned else "crown" if note.startswith("frame placed") else None
        sh = None
        if by is not None or f.get("matched"):
            sh = crown_camera_shift(f["fp"], f["tg"], f["pts"], src_geo, src_pts, dsm, fcfg)
        if sh is not None:
            shifts = dict(fcfg.get("camera_shift") or {})
            shifts[key] = sh
            fcfg["camera_shift"] = shifts
            by = by or "crown"
        if by is None:
            left_out.append((f["fp"], "not aligned on the mosaic and no crown matched in it"))
            continue
        placed.append({"fp": f["fp"], "cfg": fcfg, "view_deg": f.get("view_deg"), "placed_by": by})
    return placed, left_out


def native_res_m(frame_fp, ortho_geo, crown_px, dsm, cfg=None):
    """The frame's own pixel (m) on the crown: camera height above the crown
    over the focal length in pixels. None when not computable."""
    from . import canopy_finder as CF
    try:
        cam, _why = camera_for(CF.frame_for(frame_fp), dsm, cfg or {})
        zc = crown_height(ortho_geo, crown_px, dsm, cfg or {})
        if cam is None or zc is None or cam.z <= zc:
            return None
        return float((cam.z - zc) / cam.f)
    except Exception:
        logging.info("[dsm] native pixel of %s not measured", os.path.basename(str(frame_fp)), exc_info=True)
        return None


def _stackreg_shift(canvas, chip, ov, f=4):
    """(dx, dy) output px that moves `chip` onto `canvas` on their overlap
    `ov`: one pystackreg TRANSLATION on the grey at 1/f of the resolution
    (~8 cm: a whole crown registers in 0.2-0.8 s)."""
    from pystackreg import StackReg
    ys, xs = np.nonzero(ov[::f, ::f])
    if not len(ys):
        return 0.0, 0.0
    ya, yb, xa, xb = ys.min() * f, (ys.max() + 1) * f, xs.min() * f, (xs.max() + 1) * f
    if min(yb - ya, xb - xa) < 4 * f:
        f = 1
    def grey(img):
        g = cv2.cvtColor(np.ascontiguousarray(img[ya:yb, xa:xb, :3]), cv2.COLOR_RGB2GRAY)
        return cv2.resize(g, None, fx=1.0 / f, fy=1.0 / f, interpolation=cv2.INTER_AREA).astype(np.float32) \
            if f > 1 else g.astype(np.float32)
    a, b = grey(canvas), grey(chip)
    m = ov[ya:yb, xa:xb]
    if f > 1:
        m = cv2.resize(m.astype(np.uint8), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    if not m.any():
        return 0.0, 0.0
    a[~m] = a[m].mean()
    b[~m] = b[m].mean()
    M = StackReg(StackReg.TRANSLATION).register(a, b)
    return -float(M[0, 2]) * f, -float(M[1, 2]) * f


def _overlap_ncc(canvas, chip, ov, f=4, blur_px=None):
    """The correlation (-1..1) of `chip` and `canvas` on their overlap `ov`,
    at 1/f of the resolution: grey minus its blur over `blur_px` (output px),
    so each frame's own light does not count; ~0 for two different places of
    the canopy. None when they overlap too little to tell."""
    ys, xs = np.nonzero(ov[::f, ::f])
    if len(ys) < 50:
        return None
    ya, yb, xa, xb = ys.min() * f, (ys.max() + 1) * f, xs.min() * f, (xs.max() + 1) * f

    def grey(img):
        g = cv2.cvtColor(np.ascontiguousarray(img[ya:yb, xa:xb, :3]), cv2.COLOR_RGB2GRAY).astype(np.float32)
        return cv2.resize(g, (max(1, (xb - xa) // f), max(1, (yb - ya) // f)),
                          interpolation=cv2.INTER_AREA) if f > 1 else g
    a, b = grey(canvas), grey(chip)
    m = ov[ya:yb, xa:xb].astype(np.uint8)
    if f > 1:
        m = cv2.resize(m, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST)
    m = m > 0
    if m.sum() < 50:
        return None
    if blur_px:
        sg = max(0.5, float(blur_px) / f)
        for g in (a, b):
            g[~m] = g[m].mean()                       # no edge where the frame ends
            g -= cv2.GaussianBlur(g, (0, 0), sg)
    av = a[m] - a[m].mean()
    bv = b[m] - b[m].mean()
    den = math.sqrt(float((av * av).sum()) * float((bv * bv).sum()))
    return float((av * bv).sum() / den) if den > 0 else None


def _match_colours(canvas, chip, ov, max_samples=1_000_000):
    """chip's colours matched to the canvas on their overlap (per band gain and
    offset from the means and spreads, applied through a table). Every frame
    is stretched on its own (to_uint8) and the light changes between lines:
    without it the seams between frames show as brightness steps. Returns the
    per band gains."""
    idx = np.flatnonzero(ov)
    if len(idx) > max_samples:
        idx = idx[:: int(math.ceil(len(idx) / float(max_samples)))]
    gains = []
    for c in range(3):
        a = canvas[..., c].reshape(-1)[idx].astype(np.float64)
        b = chip[..., c].reshape(-1)[idx].astype(np.float64)
        sb = b.std()
        g = float(np.clip(a.std() / sb, 0.5, 2.0)) if sb > 1e-6 else 1.0
        o = a.mean() - g * b.mean()
        lut = np.clip(np.arange(256, dtype=np.float64) * g + o, 0, 255).astype(np.uint8)
        chip[..., c] = cv2.LUT(np.ascontiguousarray(chip[..., c]), lut)
        gains.append(round(g, 3))
    return gains


def stitch_crown(ortho_geo, crown_px, frames, dsm, res_m=STITCH_RES_M, refine=True, match_colours=True,
                 cancel=None, progress=None, on_frame=None, order="view", pad=0.12):
    """A crown no single raw frame holds whole, stitched from several frames on
    the orthomosaic's grid.

    `crown_px`: (N, 2) the crown on `ortho_geo` (px). `frames`: [{"fp": raw
    frame, "cfg": its overlay cfg with the camera already placed (by its
    alignment on the mosaic or its matched crown), "view_deg": the camera's
    view angle of the crown}]. `res_m`: the stitch's pixel, None = the most
    vertical frame's own pixel on the crown (native_res_m; at most
    STITCH_MAX_PX across). Each frame is orthorectified on the DSM over the
    crown's window only (overlay_on), the most vertical first: it is the
    reference and stays on top, each next frame filling only what is still
    empty, after one StackReg translation against what is laid (refine) and its
    colours matched there (match_colours). A frame placed only by its own
    matched crown (f["placed_by"] == "crown", place_frames) comes after the
    others and is laid only where they confirm it: enough of it overlaps them
    (STITCH_CHECK_OVERLAP), StackReg moves it at most STITCH_MAX_SHIFT_M onto
    them and the canopy there correlates with theirs (STITCH_CHECK_NCC) --
    else it is left out (blocks of a crown laid 5 m from where they belong:
    BCI tree2, 2026-12-01).
    Returns {"rgba", "xy" (ortho px of the top-left corner), "step" (ortho px
    per output px), "res_m", "native_m", "coverage" (share of the crown
    covered), "best_single" (the most any one frame covers), "used": [{"fp",
    "view_deg", "shift_m", "gains", "covers", "placed_by", "ncc" (the
    canopy's correlation with the frames before it, at STITCH_CHECK_RES_M)}],
    "skipped": [(fp, why)],
    "seconds"} or None when cancelled. `on_frame(fp, rgba, (x0, y0), step)`: each frame's own
    orthorectified crown, as made (before StackReg), e.g. to write it."""
    from . import canopy_finder as CF
    t_start = time.perf_counter()
    P = np.asarray(crown_px, np.float64).reshape(-1, 2)
    gsd = float(min(CF.gsd_m(ortho_geo, *P.mean(axis=0))))
    # "view": the most vertical frame on top; "given": the caller's order, best
    # match first (Find canopy's ranking: aligned, crown inside, found, vertical, score)
    order = list(frames) if order == "given" else         sorted(frames, key=lambda f: (f.get("view_deg") is None, f.get("view_deg") or 0.0))
    # a frame placed only by its own matched crown after the others: they check it
    order = ([f for f in order if f.get("placed_by", "alignment") != "crown"] +
             [f for f in order if f.get("placed_by", "alignment") == "crown"])
    native = None
    for f in order:
        native = native_res_m(f["fp"], ortho_geo, P, dsm, f.get("cfg"))
        if native:
            break
    # never finer than the frames' own pixel: that would only interpolate
    want = max(float(res_m), native or 0.0) if res_m else (native or 0.02)
    x0, y0 = P.min(axis=0)
    x1, y1 = P.max(axis=0)
    margin = float(pad) * max(x1 - x0, y1 - y0)       # around the crown's box (`pad` x its size)
    win = (x0 - margin, y0 - margin, x1 + margin, y1 + margin)
    step = max(want / gsd, (win[2] - win[0]) / STITCH_MAX_PX, (win[3] - win[1]) / STITCH_MAX_PX)
    gx0, gy0 = math.floor(win[0] / step) * step, math.floor(win[1] / step) * step
    W = int(math.ceil((win[2] - gx0) / step))
    H = int(math.ceil((win[3] - gy0) / step))
    px_m = step * gsd
    canvas = np.zeros((H, W, 4), np.uint8)
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [np.round((P - (gx0, gy0)) / step).astype(np.int32)], 1)
    mask = mask > 0
    n_mask = max(1, int(mask.sum()))
    pad_px = int(math.ceil(STITCH_MAX_SHIFT_M / px_m)) + 2        # room for StackReg to move a frame
    freg = max(1, int(round(STITCH_REG_M / px_m)))
    fchk = max(1, int(round(STITCH_CHECK_RES_M / px_m)))
    used, skipped, best = [], [], 0.0
    for k, f in enumerate(order):
        if cancel is not None and cancel():
            return None
        fp = f["fp"]
        if progress is not None:
            progress(f"orthorectifying {os.path.basename(str(fp))} over the crown ({k + 1} of {len(order)})")
        try:
            r = overlay_on(ortho_geo, fp, dsm, f.get("cfg") or {}, step=step, window=win, cancel=cancel)
        except Exception as e:
            skipped.append((fp, str(e) or e.__class__.__name__))
            continue
        if r is None:
            return None
        rgba, (ox, oy), _st = r
        if on_frame is not None:
            try:
                on_frame(fp, rgba, (ox, oy), step)
            except Exception:
                logging.info("[dsm] the frame's crown was not handed over", exc_info=True)
        ix, iy = int(round((ox - gx0) / step)), int(round((oy - gy0) / step))
        hh, ww = min(rgba.shape[0], H - iy), min(rgba.shape[1], W - ix)
        if hh <= 0 or ww <= 0 or ix < 0 or iy < 0:
            skipped.append((fp, "outside the crown's window"))
            continue
        # the frame's part of the canvas, with room around it for its shift
        ra, rb = max(0, iy - pad_px), min(H, iy + hh + pad_px)
        ca, cb = max(0, ix - pad_px), min(W, ix + ww + pad_px)
        chip = np.zeros((rb - ra, cb - ca, 4), np.uint8)
        chip[iy - ra:iy - ra + hh, ix - ca:ix - ca + ww] = rgba[:hh, :ww]
        del rgba, r
        if not (chip[..., 3] > 0).any():
            skipped.append((fp, "sees none of the crown"))
            continue
        cv_ = canvas[ra:rb, ca:cb]
        mk = mask[ra:rb, ca:cb]
        dx = dy = 0.0
        ov = (cv_[..., 3] > 0) & (chip[..., 3] > 0)
        by = f.get("placed_by", "alignment")
        check = by == "crown" and bool(used)               # only its own match places it: the others check it
        if check:
            share = float(ov.sum()) / max(1, int((chip[..., 3] > 0).sum()))
            if share < STITCH_CHECK_OVERLAP:
                skipped.append((fp, f"placed only by its own crown match, and {share * 100:.0f}% of it overlaps "
                                    f"the frames laid before it: too little to check that match"))
                continue
        if (refine or check) and used and ov.mean() > 0.02:
            try:
                dx, dy = _stackreg_shift(cv_, chip, ov, f=freg)
            except Exception:
                logging.info("[dsm] StackReg of %s on the stitch failed", os.path.basename(str(fp)), exc_info=True)
                dx = dy = 0.0
            if math.hypot(dx, dy) * px_m > STITCH_MAX_SHIFT_M:
                if check:
                    skipped.append((fp, f"placed only by its own crown match, which puts it "
                                        f"{math.hypot(dx, dy) * px_m:.1f} m from the frames laid before it"))
                    continue
                dx = dy = 0.0                               # implausible: the placement is kept
            if dx or dy:
                chip = cv2.warpAffine(chip, np.float32([[1, 0, dx], [0, 1, dy]]), (chip.shape[1], chip.shape[0]),
                                      flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                chip[..., 3] = np.where(chip[..., 3] > 127, 255, 0).astype(np.uint8)
                ov = (cv_[..., 3] > 0) & (chip[..., 3] > 0)
        ncc = None
        if used and ov.sum() > 200:
            try:
                ncc = _overlap_ncc(cv_, chip, ov, f=fchk, blur_px=STITCH_CHECK_BLUR_M / px_m)
            except Exception:
                logging.info("[dsm] canopy of %s not compared", os.path.basename(str(fp)), exc_info=True)
        if check and (ncc is None or ncc < STITCH_CHECK_NCC):
            skipped.append((fp, "placed only by its own crown match, which the frames laid before it do not "
                                "confirm (correlation " + ("n/a" if ncc is None else f"{ncc:.2f}") +
                                " of the canopy where they overlap)"))
            continue
        gains = None
        if match_colours and used and ov.sum() > 200:
            gains = _match_colours(cv_, chip, ov)
        covers = float(((chip[..., 3] > 0) & mk).sum() / n_mask)
        best = max(best, covers)
        fill = (chip[..., 3] > 0) & (cv_[..., 3] == 0)
        if not fill.any() and used:
            skipped.append((fp, "adds nothing to the frames before it"))
            continue
        cv_[fill] = chip[fill]
        used.append({"fp": fp, "view_deg": f.get("view_deg"), "shift_m": round(float(math.hypot(dx, dy) * px_m), 2),
                     "gains": gains, "covers": round(covers, 3), "placed_by": by,
                     "ncc": None if ncc is None else round(float(ncc), 3)})
        del chip, ov, fill
    coverage = float(((canvas[..., 3] > 0) & mask).sum() / n_mask)
    return {"rgba": canvas, "xy": (float(gx0), float(gy0)), "step": float(step), "res_m": float(px_m),
            "native_m": native, "coverage": coverage, "best_single": best, "used": used, "skipped": skipped,
            "crown_px": P, "seconds": time.perf_counter() - t_start}


def write_stitched(ortho_fp, ortho_geo, res, out_path):
    """The stitched crown (stitch_crown) as a GeoTIFF on the orthomosaic's
    grid at the stitch's resolution: RGB + transparency, the orthomosaic's
    CRS. `ortho_geo` must be the orthomosaic's raw-file frame (ax={})."""
    import dataclasses
    from . import canopy_finder as CF
    t = ortho_geo.transform
    x0, y0 = res["xy"]
    s = float(res["step"])
    X0 = t[0] + x0 * t[1] + y0 * t[2]
    Y0 = t[3] + x0 * t[4] + y0 * t[5]
    h, w = res["rgba"].shape[:2]
    g = dataclasses.replace(ortho_geo, transform=(X0, t[1] * s, t[2] * s, Y0, t[4] * s, t[5] * s),
                            raw_w=int(w), raw_h=int(h), ref_w=0, ref_h=0)
    return CF.write_geotiff_crop(ortho_fp, res["rgba"], 0, 0, out_path, geo=g, alpha=True)
