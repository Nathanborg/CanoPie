"""
Find one tree crown in other georeferenced images (orthomosaics).

A polygon drawn on one GeoTIFF is taken to the ORIGINAL raster (undoing its
.ax crop / rotate / resize, ax_geometry), to world coordinates (the GeoTIFF
transform), into every other GeoTIFF (pyproj when the CRS differs), and is then
refined there by image registration -- the exhaustive engine of
Raw_image_drone_aligniment_exhaustive.ipynb (brute-force rotation +
translation, gated masked NCC) or its StackReg variant -- because two mosaics
of the same forest are usually a few metres apart.

Frames used here (all continuous pixel-EDGE coordinates, pixel i = [i, i+1)):

  * raw      -- the file's own pixels at level 0 (what the georeference describes)
  * record   -- a polygon record: the post-.ax frame in units of image_ref_size
  * search   -- the SOURCE pixel grid around the crown; the target is resampled
                into it (so GSD, CRS and grid rotation differences vanish) and the
                registration only has to find the residual shift + rotation.

No Qt in this module: the dialog / worker / browser drive it.
"""
import contextlib
import functools
import logging
import math
import os
import sys
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import ax_geometry as G

__all__ = ["DEFAULTS", "GeoRef", "georef", "map_px", "local_affine", "gsd_m",
           "record_to_raw", "raw_to_record", "read_raw_window", "prepare_source",
           "find_in_target", "frame_for", "pair_kind", "write_geotiff_crop", "export_crowns", "SourceContext",
           "Result", "compute_polygon_bbox", "build_canopy_mask", "exhaustive_align",
           "stackreg_align"]

DEFAULTS = {
    "method": "stackreg",            # "stackreg" | "exhaustive" | "geo". StackReg: the same answers on the
                                     # real FLIR / mosaic tests, 2-4x faster; exhaustive is used anyway when
                                     # a frame's heading is unknown (a rotation search StackReg can't do)
    "search_radius_m": 15.0,         # translation searched around the geo-projected crown (GeoTIFF pairs)
    # Two orthomosaics: the image's own shift around the crown (dsm_geometry.ortho_offset,
    # two engines that must agree) is measured first, and the crown is searched only
    # within ortho_shift_radius_m of where that shift puts it. Mosaics of different
    # surveys sat 2.5 m apart (median, up to 11 m), and a free +-30 m search put 16 %
    # of the crowns more than 5 m off, on a look-alike neighbour, with a score no
    # lower than a good match; searched within 5 m of the shift, all 229 came back
    # (median 1.1 m) and good matches moved 0.3 m (BCI orthomosaics 2014-2025,
    # 2026-11-28). Off by default; Find canopy turns it on.
    "ortho_shift": False,
    "ortho_shift_radius_m": 5.0,
    # ... and where that shift cannot be measured: the crown is placed by the OTHER
    # crowns matched on the same pair of images (viewer alignment's local fit of
    # their outlines, mismatches rejected), then searched within the same radius.
    # neighbour_records = [{"src": record on the source, "dst": record on the
    # target, "weight": w}, ...] -- never the crown itself. On the BCI
    # orthomosaics this fallback put 4 % of the crowns more than 5 m off, as the
    # image shift did, against 22 % for the free search and 53 % for an automatic
    # viewer alignment of 12 picked spots (2026-11-29).
    "neighbour_records": None,
    # The shift is also the check on the crown's own match. A match is kept only when it is
    # "found" AND within ortho_shift_keep_m of where the shift puts the crown; otherwise the
    # outline is the source outline moved by the shift alone (status "geo", the match kept in
    # extra["registered_pts"]). On 93 BCI crowns x 31 orthomosaics, 2014-2025, a third of the
    # matches were low scores and a fifth of those sat more than 5 m from the shift, on a
    # look-alike neighbour; small crowns (8-12 m) were also "found" there, score 0.20-0.25,
    # 3-11 m off (2026-12-02). 0 = off.
    "ortho_shift_keep_m": 3.0,
    # ... and where the crown's own shift cannot be measured, the shift the OTHER crowns
    # measured on the same pair of images stands in for it: neighbour_shifts = [{"lat", "lon",
    # "dE", "dN"}, ...], the median of the 5 nearest (3 at least, within 250 m). Leaving each
    # crown out in turn, it gave the crown's own measured shift to 0.5 m (median; 95 % within
    # 2 m, 2,529 crown-dates, same data). Used before neighbour_records.
    "neighbour_shifts": None,
    "angle_range": 5.0,              # +/- degrees (exhaustive), GeoTIFF pairs
    "search_radius_exif_m": 40.0,    # an EXIF-estimated frame on either side (GPS error + camera tilt)
    "angle_range_exif": 20.0,        # (180 when a frame has no heading)
    "scale_min_exif": 0.7,           # relative scale searched for raw frames: a ground size 20 % too small
    "scale_max_exif": 1.4,           # was still found, 25 % too large broke the match (palm test, 2026-10-12);
                                     # the palm frames needed 1.15-1.2: margin above that
    "scale_step": 0.05,
    # the source crop is read at most this many px across ("auto"), or at
    # 1/source_factor: a Phase One P5 crown square was 11,250 px at 6.5 mm,
    # matched against a 7 cm orthomosaic -- the work grid shrinks it to the
    # target's resolution anyway, after a 34 s full-resolution read
    "source_factor": "auto",
    # the source crop's colours matched to the target where the crown is expected,
    # before registration (different dates / cameras). Off by default: on images
    # of one date it hurt (viewer alignment's small polygon spots); Find canopy
    # turns it on (its "Match colours first" box)
    "hist_match_source": False,
    "crown_max_px": 640,             # the crown square is registered at most this many px across
    "source_max_px": 2048,
    "search_radius_pct": 15.0,       # two non-located images (phenocam): % of the image size
    "angle_range_pixel": 2.0,
    "min_crown_px": 12,              # warn below this crown size at the work resolution
    "search_max_px": 1600,           # the search image is matched at most this big (coarser work grid)
    "angle_step": 1.0,
    "refine_step": 0.5,
    "topn": 5,
    "min_canopy_frac": 0.5,          # share of the crown that must land on real pixels
    "ncc_mask_weight": 0.2,          # notebook value: combined = w*mask + (1-w)*window
    "min_ncc": 0.2,                  # below: status "low_score" (outline still returned); correct
                                     # cross-season matches on pasta (10) scored 0.23-0.55
    "coarse_downscale": 2,
    "work_max_px": 900,              # search image larger than this is searched downscaled
    "reg_band": "all",               # "all" = B+2R-G (notebook), "mean", or a 1-based band
    "bands": None,                   # file bands (0-based) used for matching; None = first 3
    "zero_is_nodata": True,          # orthomosaic fill: all bands 0 = no data
    # crop context (notebook compute_polygon_bbox)
    "buffer_ratio": 0.3, "min_buffer": 30, "context_ring_ratio": 2.0,
    "min_context_ring": 0, "max_context_ring": 5300,
    # a digital surface model (GeoTIFF path): raw frames become cameras projected
    # onto it (canopie/dsm_geometry.py); None = the flat EXIF footprint
    "dsm": None,
    "dsm_z_offset": 0.0,             # m added to the GPS altitude to reach the DSM's vertical datum
    # with a DSM: register each WHOLE raw frame (orthorectified) on the orthomosaic
    # first and correct its camera position by the shift found (its GPS error)
    "frame_align": True,
    # A raw frame projected through its camera onto the DSM leaves less to search
    # than the flat EXIF footprint: its rotation is known from an IMU / gimbal
    # heading, its scale from the camera height over the DSM, and its position --
    # once the whole frame is aligned on the mosaic -- to a few metres. The EXIF
    # ranges above (+-20 deg, 0.7-1.4) then only let a similar crown nearby win:
    # a Phase One crown "found" 13 m away on a palm cluster at 15 deg and x0.85
    # (Barro Colorado, Feb 2026 flight on the Feb 2025 orthophoto, 2026-11-25)
    "dsm_angle_range": 3.0,          # +- deg when the frame's heading is measured (not its GPS track)
    "dsm_scale_range": 0.08,         # +- relative scale with a DSM camera
    "dsm_aligned_radius_m": 12.0,    # search radius once the whole frame is aligned on the mosaic
    #                                  (at most dsm_aligned_max_move_m: see _dsm_search)
    # A frame aligned on the mosaic: True = its DSM projection is the outline
    # (the registered crown kept as the alternative); False = the registered
    # crown, as before. Off: the comparison that once favoured the projection
    # judged both outlines by casting them back through a second aligned camera
    # onto the same DSM, which returns the projection to the drawn crown by
    # construction (its "error" was the 0.69 m between the two cameras, 0.21 m
    # once that is removed) -- no evidence either way (2026-11-26)
    "dsm_aligned_projection": False,
    # ... but on an aligned frame the registration may refine the crown, not
    # relocate it: moved further than this from the projection (m), it is
    # taken to be on another crown and the projection is kept. Aligned Phase
    # One frames: projection and registration 1.4 m apart (median, 90 % within
    # 3.4 m); the one registration 17 m away sat on a neighbour (2026-11-26)
    "dsm_aligned_max_move_m": 5.0,
    # the crown projected as one surface at its own height (median DSM inside
    # the outline) rather than each vertex at the DSM under it -- see
    # dsm_geometry.dsm_prior: the outline keeps its drawn shape
    "dsm_rigid": True,
    # Coarse to fine: the search (all scales, angles, the whole radius) on a grid
    # where the crown is ~coarse_crown_px across, then a narrow refinement
    # (fine_radius_m, fine_angle, +-fine_scale) with the crown up to
    # fine_crown_px across -- the final outline. A Phase One crown search was
    # 19.5 s of StackReg in 22 s at ~210 px (2026-11-24).
    "coarse_to_fine": False,
    "coarse_crown_px": 64,
    "fine_crown_px": 1024,
    "fine_radius_m": 2.0,
    "fine_angle": 2.0,
    "fine_scale": 0.03,
}


# ════════════════════════════════════════════════════════════════════════
# Georeference
# ════════════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class GeoRef:
    """Where an image's raw pixels lie. kind:
      "geotiff" -- its own georeference;
      "exif"    -- approximate, from the GPS / height / focal / heading of a raw
                   drone frame (canopy_finder_meta.exif_transform, EPSG:4326);
      "pixel"   -- not located (a phenocam): only its own pixel frame."""
    path: str
    transform: tuple          # GDAL order: X = t0 + c*t1 + r*t2 ; Y = t3 + c*t4 + r*t5
    epsg: object              # int or None
    crs_wkt: object
    raw_w: int                # size of the FRAME these coordinates are in (post-.ax when composed)
    raw_h: int
    kind: str = "geotiff"
    note: str = ""
    ref_w: int = 0            # raw file size = the basis polygon records are stamped with
    ref_h: int = 0
    frame: str = "raw"        # "raw" | "export" (the post-.ax frame the viewer / CSV use)
    base: object = None       # the raw-frame GeoRef an export frame was composed from

    @property
    def located(self):
        return self.kind != "pixel"

    @property
    def crs(self):
        """Its coordinate system, for pyproj: the EPSG code, else the WKT; None when the file does not say."""
        return int(self.epsg) if self.epsg else (self.crs_wkt or None)

    @property
    def basis(self):
        return (self.ref_w or self.raw_w), (self.ref_h or self.raw_h)

    def from_record(self, rec, points=None):
        """(N, 2) frame coordinates of a polygon record of this image. Records
        are fractions of the post-.ax frame in units of image_ref_size, so in
        the export frame this is a plain scale (no .ax replay needed)."""
        pts = points if points is not None else (rec.get("points") or [])
        a = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        if not len(a):
            raise ValueError("the polygon has no vertices")
        cs = str(rec.get("coord_space", "image") or "image").lower()
        if self.frame != "export":
            return record_to_raw(rec, {}, self.raw_w, self.raw_h, points=pts)
        if cs == "norm_pixmap":
            return a * (self.raw_w, self.raw_h)
        if cs in ("image", "pixel"):
            bw, bh = self.basis
            rw, rh = _ref_wh(rec, bw, bh)
            return a * (self.raw_w / rw, self.raw_h / rh)
        raise ValueError(f"polygons stored in '{cs}' space are not supported here")

    def to_record(self, pts):
        """Frame coordinates -> (record points, image_ref_size, centroid inside the frame)."""
        e = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        bw, bh = self.basis
        cx, cy = e.mean(axis=0)
        inside = bool(0 <= cx <= self.raw_w and 0 <= cy <= self.raw_h)
        rec = e * (bw / float(max(1, self.raw_w)), bh / float(max(1, self.raw_h)))
        return [(float(x), float(y)) for x, y in rec], {"w": int(bw), "h": int(bh)}, inside

    def px_to_world(self, pts):
        a = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        t = self.transform
        return np.column_stack((t[0] + a[:, 0] * t[1] + a[:, 1] * t[2],
                                t[3] + a[:, 0] * t[4] + a[:, 1] * t[5]))

    def world_to_px(self, pts):
        a = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        t = self.transform
        det = t[1] * t[5] - t[2] * t[4]
        dx, dy = a[:, 0] - t[0], a[:, 1] - t[3]
        return np.column_stack(((t[5] * dx - t[2] * dy) / det, (-t[4] * dx + t[1] * dy) / det))


def _mtime(path):
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0.0


#: frames whose calibration failed on an error in this session (_calibrate_frame)
_CALIB_UNREAD = set()


@functools.lru_cache(maxsize=512)
def _georef_cached(path, _mtime_key):
    """GeoRef, or None for a file that HAS no georeference. Raises when the
    file could not be read (an exception is not kept by the cache)."""
    from .shapefile_io import get_geotiff_transform, epsg_from_geotiff, _raw_image_dims
    if not str(path).lower().endswith((".tif", ".tiff", ".cogref")):
        return None
    tr, wkt = get_geotiff_transform(path, strict=True)
    if not tr or not (tr[1] * tr[5] - tr[2] * tr[4]):
        return None
    h, w = _raw_image_dims(path)
    if not (h and w):
        raise OSError(f"the size of {os.path.basename(str(path))} was not read")
    return GeoRef(path=path, transform=tuple(float(v) for v in tr), epsg=epsg_from_geotiff(path),
                  crs_wkt=wkt, raw_w=int(w), raw_h=int(h))


def georef_known(path):
    """(GeoRef or None, known). `known` is False when the file could not be
    read -- a network drive that stalled, a remote file that did not answer --
    which says nothing about its georeference: the answer is then neither kept
    for the session nor to be stored as "a plain TIFF". It was both: one
    failed read of a remote orthomosaic made it an image without a place,
    until the file changed (a .cogref never does)."""
    try:
        return _georef_cached(str(path), _mtime(path)), True
    except Exception as e:
        logging.info("[canopy_finder] the georeference of %s was not read: %s", os.path.basename(str(path)), e)
        return None, False


def georef(path):
    """GeoRef of a GeoTIFF, or None (not a TIFF / no georeference / not read:
    see georef_known)."""
    return georef_known(path)[0]


class NotLocated(ValueError):
    pass


#: (dsm path, GPS altitude offset, surface offset) of the search running in this
#: process: raw frames with a GPS altitude but no height above ground take it
#: from the DSM instead of measuring it from overlapping frames (set_dsm_hint)
_DSM_HINT = None


def set_dsm_hint(cfg):
    """Use cfg's DSM (if any) for raw frames' height above ground."""
    global _DSM_HINT
    p = (cfg or {}).get("dsm")
    _DSM_HINT = ((str(p), float((cfg or {}).get("dsm_z_offset") or 0.0),
                  float((cfg or {}).get("dsm_surface_offset") or 0.0)) if p else None)


def _geometry_active(ax, raw_w, raw_h):
    ops, _wh = G.frame_plan(ax or {}, raw_w, raw_h)
    return bool(ops)


def compose_ax(g, ax):
    """The frame of `g` after the image's .ax crop / rotate / resize: the frame the
    viewer shows and the CSV / ML read. Every step is affine, so the result is
    again a GeoRef, its transform composed with export -> raw."""
    if g is None:
        return None
    ops, (W, H) = G.frame_plan(ax or {}, g.raw_w, g.raw_h)
    if not ops:
        return GeoRef(path=g.path, transform=g.transform, epsg=g.epsg, crs_wkt=g.crs_wkt, raw_w=g.raw_w,
                      raw_h=g.raw_h, kind=g.kind, note=g.note, ref_w=g.raw_w, ref_h=g.raw_h, frame="export",
                      base=g)
    r = G.inverse_np(ops, [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)])
    L = np.column_stack((r[1] - r[0], r[2] - r[0]))            # export -> raw linear part
    c = r[0]
    t = g.transform
    T = np.array([[t[1], t[2]], [t[4], t[5]]], np.float64)
    TL = T @ L
    o = T @ c + (t[0], t[3])
    tr = (float(o[0]), float(TL[0, 0]), float(TL[0, 1]), float(o[1]), float(TL[1, 0]), float(TL[1, 1]))
    return GeoRef(path=g.path, transform=tr, epsg=g.epsg, crs_wkt=g.crs_wkt, raw_w=int(W), raw_h=int(H),
                  kind=g.kind, note=g.note, ref_w=g.raw_w, ref_h=g.raw_h, frame="export", base=g)


def frame_for(path, fetch_missing=True, ax=None, measure=True):
    """The frame of an image: its GeoTIFF georeference, else an EXIF camera-model
    estimate, else its plain pixel frame -- composed with its .ax when `ax` is
    given (None = the raw file frame). None only for an unreadable image.
    `measure` off: the ground size of a raw frame with no height above ground is
    not measured on the frames around it (up to seven files read), only taken
    from an earlier measurement."""
    g = _base_frame(path, fetch_missing, measure)
    return compose_ax(g, ax) if (g is not None and ax is not None) else g


def _base_frame(path, fetch_missing=True, measure=True):
    g = georef(path)
    if g is not None:
        return g
    from . import canopy_finder_meta as M
    wh = M.image_size(path)
    if not wh:
        return None
    w, h = wh
    meta = M.get_meta(path)
    if meta is None and fetch_missing:
        M.fetch([path])
        meta = M.get_meta(path)
    tr, info = M.exif_transform(meta, w, h) if meta else (None, "no EXIF")
    if tr is None and meta and meta.get("lat") is not None and meta.get("alt_rel") is None:
        # GPS but no height above ground: a flying height the user typed for
        # this folder (a single frame has no overlap to measure it from)
        typed = M.typed_height(path)
        if typed:
            tr2, info2 = M.exif_transform(dict(meta, alt_rel=typed), w, h)
            if tr2 is not None:
                tr, info = tr2, info2
                info["note"] = "; ".join(x for x in (M.typed_height_note(path), info.get("note")) if x)
    if tr is None and meta and meta.get("lat") is not None and meta.get("alt_abs") is not None and _DSM_HINT:
        # GPS altitude and a DSM: the height above the canopy is their difference.
        # Measuring it from the overlap instead downloads neighbouring frames
        # (a Phase One P5 frame is ~55 MB, streamed from Google Drive: 3 min
        # for the first frame of a folder, and the disk fills)
        try:
            from . import dsm_geometry as DG
            dsm = DG.open_dsm(_DSM_HINT[0], _DSM_HINT[2])
            z = float(dsm.sample([float(meta["lat"])], [float(meta["lon"])])[0])
            where = "over the DSM"
            if not np.isfinite(z):
                # the frame is beyond the DSM (it covered the 50 ha plot, the frames
                # the island): its median elevation stands for the ground here,
                # rather than downloading 7 overlapping frames to measure it
                z = dsm.median_elevation()
                where = "over the DSM's median elevation (frame outside the DSM: approximate)"
            agl = float(meta["alt_abs"]) + float(_DSM_HINT[1]) - z
            if np.isfinite(agl) and 5.0 < agl < 3000.0:
                tr2, info2 = M.exif_transform(dict(meta, alt_rel=agl), w, h)
                if tr2 is not None:
                    tr, info = tr2, info2
                    info["note"] = "; ".join(x for x in (f"height {agl:.0f} m {where}", info.get("note"))
                                             if x)
        except Exception as e:
            logging.debug("[canopy_finder] no height from the DSM for %s: %s", os.path.basename(str(path)), e)
    if tr is None and meta and meta.get("lat") is not None:
        # GPS but no height above ground / sensor: measure the collection itself
        if measure:
            calib = calibrate_frame(path) or _borrowed_calibration(path)
        else:
            calib = M.frame_calibration(path)
        if calib and calib.get("gsd_m"):
            tr, info = M.exif_transform(meta, w, h, calib=calib)
            if calib.get("borrowed_from"):
                info["note"] += f"; borrowed from {calib['borrowed_from']}"
    if tr is not None:
        return GeoRef(path=str(path), transform=tuple(float(v) for v in tr), epsg=4326, crs_wkt=None,
                      raw_w=int(w), raw_h=int(h), kind="exif", note=info.get("note", ""))
    # not located: its "world" is the fraction of its own raw frame, so two
    # phenocam frames relate by position in the image whatever their .ax does
    return GeoRef(path=str(path), transform=(0.0, 1.0 / w, 0.0, 0.0, 0.0, 1.0 / h), epsg=None, crs_wkt=None,
                  raw_w=int(w), raw_h=int(h), kind="pixel", note=str(info))


def _pair_shift(a_fp, b_fp, cancel=None):
    """Where the centre of frame a shows up in frame b (same camera, same
    scale): (shift px (dx, dy) at full resolution, score)."""
    A = _decode(a_fp)
    B = _decode(b_fp)
    H, W = A.shape[:2]
    k = max(1.0, max(W, H) / 900.0)
    sw, sh = max(8, int(round(W / k))), max(8, int(round(H / k)))
    nb = min(3, A.shape[2], B.shape[2])

    def small(X):
        x = cv2.resize(np.ascontiguousarray(X[:, :, :nb]).astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
        if x.ndim == 2:
            x = x[:, :, None]
        v = np.isfinite(x).all(axis=2) & (x != 0).any(axis=2)
        return to_uint8(x, v), v
    a8, av = small(A)
    b8, bv = small(B)
    x0, y0 = sw // 4, sh // 4
    crop, cv_ = a8[y0:y0 + sh // 2, x0:x0 + sw // 2], av[y0:y0 + sh // 2, x0:x0 + sw // 2]
    cm = np.ones(crop.shape[:2], bool)
    q2t, info = exhaustive_align(np.ascontiguousarray(crop), cv_, np.ascontiguousarray(b8), bv, cm,
                                 # consecutive frames of a flight line barely turn
                                 {"angle_range": 4.0, "angle_step": 2.0, "refine_step": 0.5, "topn": 3,
                                  "min_canopy_frac": 0.3, "ncc_mask_weight": 0.2, "coarse_downscale": 2,
                                  "work_max_px": 900, "reg_band": "all"}, cancel)
    c = np.array([crop.shape[1] / 2.0, crop.shape[0] / 2.0])
    cb = q2t[:, :2] @ c + q2t[:, 2]
    d = (cb - (c + (x0, y0))) * k
    return (float(d[0]), float(d[1])), float(info.get("score") or -1)


def _borrowed_calibration(path, reach=8, measure=True):
    """The calibration of the nearest measured frame of the same collection
    (its heading turned by the GPS-track difference), for a frame whose own
    stretch could not be measured (a turn, a weak overlap). `measure` off: only
    from what is measured already."""
    from . import canopy_finder_meta as M
    members = M.collection_members(path)
    norm = [os.path.normcase(m) for m in members]
    try:
        i = norm.index(os.path.normcase(os.path.abspath(path)))
    except ValueError:
        return None
    me = M.get_meta(path, full=False) or {}
    for d in range(1, reach + 1):
        for j in (i - d, i + d):
            if 0 <= j < len(members):
                c = M.frame_calibration(members[j])
                if c and c.get("gsd_m"):
                    out = dict(c, borrowed_from=os.path.basename(members[j]))
                    other = M.get_meta(members[j], full=False) or {}
                    if me.get("track") is not None and other.get("track") is not None and c.get("yaw_deg") is not None:
                        out["yaw_deg"] = (c["yaw_deg"] + me["track"] - other["track"]) % 360.0
                    return out
    # nothing measured nearby yet: measure a neighbour's stretch, then borrow it
    for j in (i + 4, i - 4) if measure else ():
        if 0 <= j < len(members) and calibrate_frame(members[j]) is not None:
            return _borrowed_calibration(path, reach, measure=False)
    return None


_CALIB_LOCKS = {}
_CALIB_LOCKS_LOCK = threading.Lock()
_PAIR_MAPPER = threading.local()


@contextlib.contextmanager
def pair_shifts_with(mapper):
    """Measurements of flight lines started in this thread register their frame
    pairs through mapper([(a, b), ...]) -> [((dx, dy), score) or an exception]
    (the worker processes) instead of one after another here."""
    old = getattr(_PAIR_MAPPER, "fn", None)
    _PAIR_MAPPER.fn = mapper
    try:
        yield
    finally:
        _PAIR_MAPPER.fn = old


def calibrate_frame(path, cancel=None, span=3):
    """See _calibrate_frame. One measurement per folder at a time: the frames
    nearest a crown share a flight stretch, so parallel searches would measure
    it once each; the later ones find it cached."""
    nd = os.path.normcase(os.path.dirname(os.path.abspath(path)))
    with _CALIB_LOCKS_LOCK:
        lk = _CALIB_LOCKS.setdefault(nd, threading.Lock())
    with lk:
        return _calibrate_frame(path, cancel, span)


def _calibrate_frame(path, cancel=None, span=3):
    """Ground size and heading of a raw frame whose EXIF has GPS but no height
    above ground (FLIR Duo Pro R, MicaSense: GPSAltitude is above sea level).

    The frames around it on the same flight line (same camera / band, within
    +-`span` in time, heading within 20 deg) are registered pair by pair. The
    cumulative pixel shifts u_k against the cumulative GPS displacements D_k
    give, by least squares, one similarity D = c u: |c| is m / px, arg c the
    heading. One GPS step is NOT enough: the FLIR GPS updates out of step with
    the shutter (consecutive frames even repeat a position), so single pairs gave
    0.0085 / 0.014 / 0.030 m / px for three frames of one cruise line; over a
    20-40 m baseline the noise averages out. Every frame of the stretch is
    cached with the result, and the other files of a shot (its bands) take it
    from there. None when the stretch can't be measured."""
    from . import canopy_finder_meta as M
    M.fetch([path], full=False)
    key = "frame|" + os.path.normcase(os.path.abspath(path))
    hit = M.frame_calibration(path)
    if hit is not None:
        return hit if hit.get("gsd_m") else hit.get("beside")
    if key in _CALIB_UNREAD:
        return None                     # (a frame could not be read: not tried again this session)
    members = M.collection_members(path)
    norm = [os.path.normcase(m) for m in members]
    try:
        i = norm.index(os.path.normcase(os.path.abspath(path)))
    except ValueError:
        i = 0
    lo, hi = max(0, i - span), min(len(members), i + span + 1)
    seg = members[lo:hi]
    pos = M.positions(seg)
    seg = [m for m in seg if m in pos]
    why = "no neighbour frames with GPS"
    if len(seg) >= 2:
        # keep the straight stretch around the frame (a turn breaks one similarity)
        ref = seg.index(members[i]) if members[i] in seg else 0

        def brg(a, b):
            return M.bearing_deg(pos[a][0], pos[a][1], pos[b][0], pos[b][1])
        if len(seg) >= 3:
            h0 = brg(seg[max(0, ref - 1)], seg[min(len(seg) - 1, ref + 1)])
            keep = [m for k, m in enumerate(seg)
                    if k == ref or abs((brg(seg[min(k, ref)], seg[max(k, ref)]) - h0 + 180) % 360 - 180) < 20
                    or pos[m] == pos[seg[ref]]]
            seg = keep
    best = None
    unread = False
    if len(seg) >= 2:
        # pair shifts along the stretch; a weak pair splits it into runs
        pairs = []
        todo = list(zip(seg, seg[1:]))
        mapper = getattr(_PAIR_MAPPER, "fn", None)
        shifts = mapper(todo) if (mapper is not None and len(todo) > 1) else None
        for k, (a, b) in enumerate(todo):
            if cancel is not None and cancel():
                break
            try:
                if shifts is None:
                    (sx, sy), score = _pair_shift(a, b, cancel)
                elif isinstance(shifts[k], BaseException):
                    raise shifts[k]
                else:
                    (sx, sy), score = shifts[k]
            except Exception as e:
                why = f"pair registration failed: {e}"
                unread = True                # an error, not a measurement (a frame not read)
                pairs.append(None)
                continue
            if score < 0.3:
                why = f"pair registration weak ({os.path.basename(a)} -> {os.path.basename(b)}: {score:.2f})"
                pairs.append(None)
                continue
            pairs.append((sx, sy, score))
        runs, cur = [], []
        for k, p in enumerate(pairs):
            if p is None:
                if cur:
                    runs.append(cur)
                cur = []
            else:
                cur.append(k)
        if cur:
            runs.append(cur)
        ref = seg.index(members[i]) if members[i] in seg else 0
        # the run touching the frame, else the longest
        run = next((r for r in runs if r[0] <= ref <= r[-1] + 1), None) or (max(runs, key=len) if runs else [])
        if run:
            u, D, scores = [0j], [0j], []
            cu = 0j
            la0, lo0 = pos[seg[run[0]]]
            for k in run:
                sx, sy, score = pairs[k]
                scores.append(score)
                # the ground moved (sx, sy) px between the frames: the camera moved
                # (-sx, -sy) px, i.e. (-sx, +sy) with y up
                cu += complex(-sx, sy)
                b = seg[k + 1]
                dx, dy = M._local_m(la0, lo0, pos[b][0], pos[b][1])
                u.append(cu)
                D.append(complex(float(dx), float(dy)))
            u, D = np.array(u), np.array(D)
            if len(u) >= 3 and np.abs(u).max() >= 30 and np.abs(D - D[0]).max() >= 5:
                # least squares D ~ c u + d (d absorbs the first frame's own GPS error)
                uc, Dc = u - u.mean(), D - D.mean()
                c = (Dc * np.conj(uc)).sum() / max(1e-9, (np.abs(uc) ** 2).sum())
                resid = np.abs(Dc - c * uc)
                rel = float(np.sqrt((resid ** 2).mean()) / max(1e-9, np.abs(Dc).max()))
                yaw = (-math.degrees(math.atan2(c.imag, c.real))) % 360.0
                if rel < 0.35:
                    best = {"gsd_m": float(abs(c)), "yaw_deg": yaw, "score": float(np.mean(scores)),
                            "frames": len(u), "baseline_m": float(np.abs(D - D[0]).max()), "fit_rel_err": rel}
                    seg = [seg[k] for k in run] + [seg[run[-1] + 1]]
                else:
                    why = f"GPS and image shifts disagree (relative misfit {rel:.2f})"
            else:
                why = "too short a stretch to measure"
    if cancel is not None and cancel():
        return None
    if best is not None:
        if path not in seg:
            # past a weak pair, only the stretch beside the frame was measured. Kept
            # for this frame alone, as a failure no other frame borrows: without it
            # the frame was measured again each time it was asked for
            M.put_calibration(key, {"failed": why, "beside": best})
        for m in seg:
            k = "frame|" + os.path.normcase(os.path.abspath(m))
            cur = M.get_calibration(k)
            if cur is None or not cur.get("gsd_m"):         # (a failure kept before gives way)
                M.put_calibration(k, dict(best, via=os.path.basename(path)))
    elif unread:
        # a pair raised (a frame of the stretch could not be read): kept as a
        # failure it stayed one for good -- the cache is on disk and nothing
        # overwrote it. Not tried again in this session, asked again in the next.
        _CALIB_UNREAD.add(key)
    else:
        M.put_calibration(key, {"failed": why})
    M.save()
    logging.info("[canopy_finder] %s: %s", os.path.basename(path), best or why)
    return best


@functools.lru_cache(maxsize=64)
def _transformer(src, dst):
    """From one coordinate system to another, each an EPSG code or a WKT (GeoRef.crs)."""
    from pyproj import Transformer
    return Transformer.from_crs(src, dst, always_xy=True)


def _same_crs(a, b):
    # unknown on one side: assume the same (logged by the caller)
    return a.crs is None or b.crs is None or a.crs == b.crs


def map_px(src, dst, pts):
    """Raw pixels of `src` -> raw pixels of `dst` through world coordinates
    (two pixel frames: the same fraction of each frame)."""
    if src.located != dst.located:
        raise NotLocated("a located and a non-located image can't be related")
    w = src.px_to_world(pts)
    if not src.located:
        return dst.world_to_px(w)
    if not _same_crs(src, dst):
        x, y = _transformer(src.crs, dst.crs).transform(w[:, 0], w[:, 1])
        w = np.column_stack((np.asarray(x, np.float64), np.asarray(y, np.float64)))
    return dst.world_to_px(w)


def crown_latlon(g, pt):
    """(lat, lon) of a raw pixel of a located frame, or None."""
    if not g.located:
        return None
    w = g.px_to_world([pt])[0]
    if g.crs not in (None, 4326):
        lon, lat = _transformer(g.crs, 4326).transform(float(w[0]), float(w[1]))
    elif g.epsg or _is_geographic(g):
        lon, lat = float(w[0]), float(w[1])
    else:
        return None
    return float(lat), float(lon)


def local_affine(src, dst, x0, y0, x1, y1):
    """2x3 affine A with dst_px ~= A @ [x, y, 1] over the source box -- exact for
    two grids in the same CRS, a least-squares fit over a 5x5 grid otherwise."""
    gx, gy = np.meshgrid(np.linspace(x0, x1, 5), np.linspace(y0, y1, 5))
    p = np.column_stack((gx.ravel(), gy.ravel()))
    q = map_px(src, dst, p)
    X = np.column_stack((p, np.ones(len(p))))
    sol, *_ = np.linalg.lstsq(X, q, rcond=None)
    return sol.T                                  # (2, 3)


def _is_geographic(g):
    if g.kind == "exif":
        return True
    try:
        from pyproj import CRS
        if g.epsg:
            return bool(CRS.from_epsg(int(g.epsg)).is_geographic)
        if g.crs_wkt:
            return bool(CRS.from_wkt(g.crs_wkt).is_geographic)
    except Exception:
        pass
    t = g.transform
    return abs(t[1]) < 1e-2 and -180 <= t[0] <= 360      # degrees-sized pixels


def gsd_m(g, x, y):
    """Ground size (m) of one raw pixel at (x, y): (along x, along y); a pixel
    frame has no ground size (1, 1)."""
    if not g.located:
        return 1.0, 1.0
    w = g.px_to_world([(x, y), (x + 1, y), (x, y + 1)])
    if _is_geographic(g):
        from pyproj import Geod
        geod = Geod(ellps="WGS84")
        _, _, dx = geod.inv(w[0, 0], w[0, 1], w[1, 0], w[1, 1])
        _, _, dy = geod.inv(w[0, 0], w[0, 1], w[2, 0], w[2, 1])
        return abs(dx), abs(dy)
    return float(np.hypot(*(w[1] - w[0]))), float(np.hypot(*(w[2] - w[0])))


# ════════════════════════════════════════════════════════════════════════
# Polygon records <-> raw pixels (the same maps load_polygons / the CSV use)
# ════════════════════════════════════════════════════════════════════════
def _ref_wh(rec, raw_w, raw_h):
    ref = rec.get("image_ref_size") or rec.get("image_size") or rec.get("pixmap_size")
    if isinstance(ref, dict) and ref.get("w") and ref.get("h"):
        return float(ref["w"]), float(ref["h"])
    if isinstance(ref, (list, tuple)) and len(ref) >= 2 and ref[0] and ref[1]:
        return float(ref[0]), float(ref[1])
    return float(raw_w), float(raw_h)


def record_to_raw(rec, ax, raw_w, raw_h, points=None):
    """(N, 2) raw-pixel vertices of a polygon record."""
    pts = points if points is not None else (rec.get("points") or [])
    a = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if not len(a):
        raise ValueError("the polygon has no vertices")
    ops, (W, H) = G.frame_plan(ax or {}, raw_w, raw_h)
    cs = str(rec.get("coord_space", "image") or "image").lower()
    if cs == "norm_pixmap":
        e = a * (W, H)
    elif cs in ("image", "pixel"):
        rw, rh = _ref_wh(rec, raw_w, raw_h)
        e = a * (W / rw, H / rh)
    else:
        raise ValueError(f"polygons stored in '{cs}' space are not supported here")
    return G.inverse_np(ops, e)


def raw_to_record(raw_pts, ax, raw_w, raw_h):
    """Raw-pixel vertices -> (record points, image_ref_size, inside_frame)."""
    ops, (W, H) = G.frame_plan(ax or {}, raw_w, raw_h)
    e = G.forward_np(ops, np.asarray(raw_pts, dtype=np.float64).reshape(-1, 2))
    cx, cy = e.mean(axis=0)
    inside = bool(0 <= cx <= W and 0 <= cy <= H)
    rec = e * (raw_w / float(max(1, W)), raw_h / float(max(1, H)))
    return [(float(x), float(y)) for x, y in rec], {"w": int(raw_w), "h": int(raw_h)}, inside


# ════════════════════════════════════════════════════════════════════════
# Pixels
# ════════════════════════════════════════════════════════════════════════
_FULL_CACHE = {}                # key -> array, oldest first
_FULL_BYTES = 1024 * 1024 * 1024  # decoded whole images kept (searches run in parallel)
_FULL_LOCK = threading.Lock()
_FULL_KEY_LOCKS = {}


def _is_tiff(path):
    # .cogref: a remote COG, read through raster_reader like any tiled TIFF
    return str(path).lower().endswith((".tif", ".tiff", ".cogref"))


def _decode_reduced(path, k):
    """A JPEG decoded at 1/k (k = 2, 4 or 8) by libjpeg's DCT scaling -- far
    faster than a full decode of a 128 MP frame. EXIF orientation ignored and
    RGB, like _decode. Cached with the full decodes."""
    key = (os.path.normcase(os.path.abspath(path)), _mtime(path), "reduced", int(k))
    with _FULL_LOCK:
        arr = _FULL_CACHE.get(key)
    if arr is not None:
        return arr
    flag = {2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4, 8: cv2.IMREAD_REDUCED_COLOR_8}[int(k)]
    buf = np.fromfile(path, dtype=np.uint8)
    arr = cv2.imdecode(buf, flag | cv2.IMREAD_IGNORE_ORIENTATION)
    if arr is None:
        raise ValueError(f"cannot decode {os.path.basename(path)}")
    arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB) if arr.ndim == 3 else arr[:, :, None]
    _full_put(key, arr)
    return arr


def _full_put(key, arr):
    """Keep a decoded image, the oldest ones dropped past _FULL_BYTES (the
    reduced decodes were never dropped: 6 MB a Phase One frame, every frame of
    a run)."""
    with _FULL_LOCK:
        _FULL_CACHE.pop(key, None)
        _FULL_CACHE[key] = arr
        total = sum(int(getattr(a, "nbytes", 0)) for a in _FULL_CACHE.values())
        while len(_FULL_CACHE) > 1 and total > _FULL_BYTES:
            old = _FULL_CACHE.pop(next(iter(_FULL_CACHE)))
            total -= int(getattr(old, "nbytes", 0))


def reduced_kept(path, max_bytes=16 * 1024 * 1024):
    """The reduced decodes of a JPEG this process holds ({k: array}; the small
    ones only), to hand to another process -- or None."""
    base = (os.path.normcase(os.path.abspath(path)), _mtime(path), "reduced")
    with _FULL_LOCK:
        out = {key[3]: a for key, a in _FULL_CACHE.items()
               if isinstance(key, tuple) and len(key) == 4 and key[:3] == base and a.nbytes <= max_bytes}
    return out or None


def remember_reduced(path, kept):
    """Take in reduced decodes another process made (reduced_kept): the file is
    then not read again here."""
    for k, a in (kept or {}).items():
        try:
            _full_put((os.path.normcase(os.path.abspath(path)), _mtime(path), "reduced", int(k)), np.asarray(a))
        except Exception:
            logging.debug("[canopy_finder] remember_reduced failed", exc_info=True)


def _is_jpeg(path):
    return str(path).lower().endswith((".jpg", ".jpeg"))


def _decode(path):
    """Whole image (h, w, C) of a non-windowable file -- a TIFF via tifffile
    (memmap when possible), anything else via cv2 (BGR -> RGB, EXIF orientation
    ignored like everywhere in CanoPie). A byte-budgeted LRU shared by the
    search threads; one decode per file even when several threads want it."""
    key = (os.path.normcase(os.path.abspath(path)), _mtime(path))
    with _FULL_LOCK:
        arr = _FULL_CACHE.get(key)
        if arr is not None:
            _FULL_CACHE[key] = _FULL_CACHE.pop(key)
            return arr
        klock = _FULL_KEY_LOCKS.setdefault(key, threading.Lock())
    with klock:
        with _FULL_LOCK:
            arr = _FULL_CACHE.get(key)
        if arr is not None:
            return arr
        if str(path).lower().endswith(".cogref"):
            # A remote image is only ever read window by window; a whole
            # decode here would download the file.
            from .remote_raster import not_supported_message
            raise ValueError(not_supported_message("Reading the whole image", path))
        if _is_tiff(path):
            import tifffile
            try:
                arr = tifffile.memmap(path)
            except Exception:
                arr = tifffile.imread(path)
            if arr.ndim == 3 and arr.shape[0] < min(arr.shape[1:]) and arr.shape[0] <= 64:
                arr = np.moveaxis(arr, 0, -1)
        else:
            buf = np.fromfile(path, dtype=np.uint8)
            arr = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
            if arr is None:
                raise ValueError(f"cannot decode {os.path.basename(path)}")
            if arr.ndim == 3 and arr.shape[2] == 3:
                arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
            elif arr.ndim == 3 and arr.shape[2] == 4:
                arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGBA)
        if arr.ndim == 2:
            arr = arr[:, :, None]
        with _FULL_LOCK:
            _FULL_CACHE[key] = arr
            total = sum(int(getattr(a, "nbytes", 0)) for a in _FULL_CACHE.values())
            while len(_FULL_CACHE) > 1 and total > _FULL_BYTES:
                old = _FULL_CACHE.pop(next(iter(_FULL_CACHE)))
                total -= int(getattr(old, "nbytes", 0))
            _FULL_KEY_LOCKS.pop(key, None)
    return arr


_full_array = _decode       # round-1 name


def _probe(path):
    if not _is_tiff(path):
        return None
    try:
        from .raster_reader import probe
        return probe(path)
    except Exception:
        return None


_BAND_COUNT = {}              # (path, mtime) -> bands of a non-TIFF file


def file_band_count(path):
    p = _probe(path)
    if p is not None and p.count:
        return int(p.count)
    if not _is_tiff(path):
        # asked four times a search: opening a 52 MB Phase One JPEG on a cloud
        # drive took 0.6 s each time (2.5 s of a 5.7 s search, 2026-11-30)
        key = (os.path.normcase(os.path.abspath(str(path))), _mtime(path))
        n = _BAND_COUNT.get(key)
        if n is not None:
            return n
        try:
            from PIL import Image
            with Image.open(path) as im:
                n = len(im.getbands())
                if im.format in ("PNG", "BMP", "JPEG") and im.mode in ("P", "PA", "LA", "CMYK"):
                    n = int(_decode(path).shape[2])          # (a palette, gray with alpha, inks: the colours it is read as)
        except Exception:
            n = None
        if n is not None:
            if len(_BAND_COUNT) > 20000:
                _BAND_COUNT.clear()
            _BAND_COUNT[key] = n
            return n
    return int(_decode(path).shape[2])


def file_nodata(path):
    p = _probe(path)
    return getattr(p, "nodata", None) if p is not None else None


def _reader(path):
    if not _is_tiff(path):
        return None
    try:
        from .raster_reader import open_reader
        return open_reader(path)
    except Exception:
        return None


#: the share of a crown that must lie on data for it to be IN a georeferenced
#: image (the search, and the check of which crowns are missing where)
CROWN_DATA_MIN = 0.25
#: pixels across the reduced "is there data here" picture of an image (data_mask)
DATA_MASK_PX = 1024
#: the decoded bytes that picture may cost; a file dearer than this has none
DATA_MASK_MAX_BYTES = 96 * 1024 * 1024
_DATA_MASK = {}               # (path, mtime) -> (mask, sx, sy), the last DATA_MASK_KEEP asked
DATA_MASK_KEEP = 24
_DATA_MASK_LOCK = threading.Lock()


def data_mask(path):
    """Where the FILE holds data, reduced: (mask (h, w) bool, sx, sy), raw pixel
    (x, y) being mask[int(y / sy), int(x / sx)]. A GeoTIFF's frame is not its
    data: a flight line turned in its raster leaves empty corners, a mosaic is
    empty around its plot -- a crown there is in the frame and in no pixel.

    A pixel holds data when ANY of up to three bands spread over the file is a
    number, not the file's nodata and not 0 (lenient: one empty band of a cube
    does not empty the picture). None when that is not cheap to know (not a
    tiled TIFF, a large raster without overviews) or the read fails -- which
    is not kept, and the caller then goes by the frame alone."""
    key = (os.path.normcase(os.path.abspath(str(path))), _mtime(path))
    with _DATA_MASK_LOCK:
        hit = _DATA_MASK.get(key)
        if hit is not None:
            return hit
    rd = _reader(path)
    if rd is None:
        return None
    try:
        ih, iw, n = (list(rd.level_shape(0)) + [1])[:3]
        level = 0
        for L in range(int(getattr(rd.profile, "n_levels", 1) or 1)):
            lh, lw = rd.level_shape(L)[:2]
            if max(lw, lh) >= DATA_MASK_PX:
                level = L                         # the coarsest level still that wide
        lh, lw = rd.level_shape(level)[:2]
        step = max(1, int(max(lw, lh) // DATA_MASK_PX))
        n = int(n or 1)
        bands = [0, 1, 2][:n] if n <= 4 else sorted({n // 6, n // 2, (5 * n) // 6})
        if getattr(rd, "_memmap", None) is None:
            lv = rd._levels[level]
            # every tile (or strip) that holds a sampled pixel is decoded whole
            rows = len({y // lv["th"] for y in range(0, lh, step)})
            cols = len({x // lv["tw"] for x in range(0, lw, step)})
            planes = len(bands) if lv.get("planar") == 2 else 1
            if rows * cols * planes * int(lv["tile_bytes"]) > DATA_MASK_MAX_BYTES:
                return None
        a = np.asarray(rd.read_window(0, 0, lw, lh, bands=bands, level=level, step=step))
        if a.ndim == 2:
            a = a[:, :, None]
        ok = np.ones(a.shape, bool)
        if np.issubdtype(a.dtype, np.floating):
            ok &= np.isfinite(a)
        nd = file_nodata(path)
        if nd is not None:
            try:
                ok &= a != np.asarray(nd, dtype=a.dtype)
            except Exception:
                pass
        ok &= a != 0
        mask = np.ascontiguousarray(ok.any(axis=2))
        out = (mask, iw / float(mask.shape[1]), ih / float(mask.shape[0]))
    except Exception:
        logging.debug("[canopy_finder] data mask of %s", path, exc_info=True)
        return None
    with _DATA_MASK_LOCK:
        while len(_DATA_MASK) >= DATA_MASK_KEEP:
            _DATA_MASK.pop(next(iter(_DATA_MASK)))
        _DATA_MASK[key] = out
    return out


def read_raw_window(path, x0, y0, x1, y1, bands=None, factor=1.0):
    """Raw window [y0:y1, x0:x1] (level-0 pixels), ZERO-PADDED where it leaves the
    raster, plus its real-pixel mask -- so the caller's origin is always (x0, y0).

    factor > 1 asks for about one output pixel per `factor` raw pixels: a COG
    is read from the overview level closest below it. Returns (arr, real,
    (fx, fy), (ox, oy)) then: raw pixels per returned pixel and the raw position
    of the returned top-left corner (the caller finishes the reduction). With
    factor == 1 it returns (arr, real) as before."""
    x0, y0, x1, y1 = int(math.floor(x0)), int(math.floor(y0)), int(math.ceil(x1)), int(math.ceil(y1))
    rd = _reader(path)
    level, sx, sy = 0, 1.0, 1.0
    if rd is not None:
        ih, iw = rd.level_shape(0)[:2]
        n = rd.level_shape(0)[2] if len(rd.level_shape(0)) > 2 else 1
        if factor > 1.0:
            for L in range(1, int(getattr(rd.profile, "n_levels", 1) or 1)):
                try:
                    lh, lw = rd.level_shape(L)[:2]
                except Exception:
                    break
                if iw / float(lw) <= factor * 1.01:
                    level, sx, sy = L, iw / float(lw), ih / float(lh)
                else:
                    break
        dtype = rd.profile.dtype
    elif factor >= 2.0 and _is_jpeg(path):
        # a reduced JPEG decode stands for an overview level
        k = 8 if factor >= 8 else (4 if factor >= 4 else 2)
        from . import canopy_finder_meta as _M
        wh = _M.image_size(path)
        full = _decode_reduced(path, k)
        n = full.shape[2]
        dtype = full.dtype
        iw, ih = (int(wh[0]), int(wh[1])) if wh else (full.shape[1] * k, full.shape[0] * k)
        level, sx, sy = 1, iw / float(full.shape[1]), ih / float(full.shape[0])
    else:
        full = _decode(path)
        ih, iw, n = full.shape
        dtype = full.dtype
    bands = list(range(min(n, 3))) if bands is None else [int(b) for b in bands if 0 <= int(b) < n]
    # the window at the chosen level (its own pixels)
    lx0, ly0 = int(math.floor(x0 / sx)), int(math.floor(y0 / sy))
    lx1, ly1 = int(math.ceil(x1 / sx)), int(math.ceil(y1 / sy))
    liw, lih = (int(round(iw / sx)), int(round(ih / sy))) if level else (iw, ih)
    h, w = max(0, ly1 - ly0), max(0, lx1 - lx0)
    out = np.zeros((h, w, len(bands)), dtype=dtype)
    real = np.zeros((h, w), dtype=bool)
    cx0, cy0, cx1, cy1 = max(0, lx0), max(0, ly0), min(liw, lx1), min(lih, ly1)
    if cx1 > cx0 and cy1 > cy0:
        if rd is not None:
            arr = rd.read_window(cx0, cy0, cx1, cy1, bands=bands, level=level)
        else:
            arr = np.asarray(full[cy0:cy1, cx0:cx1][:, :, bands])
        if arr.ndim == 2:
            arr = arr[:, :, None]
        hh, ww = arr.shape[:2]
        out[cy0 - ly0:cy0 - ly0 + hh, cx0 - lx0:cx0 - lx0 + ww] = arr
        real[cy0 - ly0:cy0 - ly0 + hh, cx0 - lx0:cx0 - lx0 + ww] = True
    if factor == 1.0:
        return out, real
    # (lx0, ly0) * s may differ from (x0, y0) by < one level pixel: report the true origin
    return out, real, (sx, sy), (lx0 * sx, ly0 * sy)


def _pixel_steps(ax):
    """The .ax changes pixel VALUES (not only geometry / which bands are shown)."""
    ax = ax or {}
    from .lazy_analysis import _band_expression_of
    if ax.get("band_enabled", True) and _band_expression_of(ax):
        return True
    for k in ("hist_match", "registration", "classification", "appended_bands", "nodata_values",
              "nodata_expression", "nodata_expressions", "mask_polygon"):
        v = ax.get(k)
        if isinstance(v, dict) and not v.get("enabled", True):
            continue
        if v:
            return True
    return False


class Frames:
    """Pixels of an image in its post-.ax frame -- what the viewer shows and the
    CSV / ML read -- by window:

      * no .ax step at all: the raw file, by window (COG: from an overview);
      * local steps (crop, rotation, down-size, NoData, mask polygons, band
        math): canopie.lazy_analysis.LazyAnalysis windows (windowable TIFFs);
      * otherwise (histogram matching, band registration, classification, a JPG
        with an .ax): the app's own whole-image replay (ProjectTab._get_export_image).

    `pt` (a ProjectTab) supplies NoData rules, mask polygons and the full replay;
    without it only the first two kinds apply. Values: float32 with NaN for
    NoData on the .ax paths, native dtype on the raw path."""

    def __init__(self, pt=None):
        self.pt = pt
        self._lazy = {}
        self._lazy_lock = threading.Lock()
        self._read_locks = {}            # one window reader per image at a time (its caches)

    def mode(self, fp, ax):
        if not ax:
            return "raw"
        wh = _file_wh(fp)
        if wh and not _geometry_active(ax, *wh) and not _pixel_steps(ax):
            return "raw"
        rd = _reader(fp)
        if rd is not None:
            from .lazy_analysis import supported
            if supported(ax, rd.level_shape(0)[1], rd.level_shape(0)[0]):
                return "lazy"
        return "full" if self.pt is not None else "raw"

    def _lazy_for(self, fp, ax):
        key = (os.path.normcase(os.path.abspath(fp)), _mtime(fp), repr(sorted((ax or {}).items(), key=str)))
        with self._lazy_lock:
            return self._lazy_locked(key, fp, ax)

    def _lazy_locked(self, key, fp, ax):
        lz = self._lazy.get(key)
        rd = _reader(fp)
        if lz is not None and rd is not None and getattr(lz, "_reader", rd) is not rd:
            # the reader cache (8 files) closed the reader this one reads
            # through: a remote file then failed with "I/O operation on closed file"
            lz = None
        if lz is None:
            from .lazy_analysis import LazyAnalysis
            vals, masks = [], []
            if self.pt is not None:
                try:
                    vals = self.pt.effective_nodata_values(fp, ax) if ax.get("nodata_enabled", True) else []
                except Exception:
                    vals = []
                try:
                    from .analysis_replay import _mask_polygon_records
                    masks = _mask_polygon_records(self.pt, ax, fp, getattr(self.pt, "all_polygons", None))
                except Exception:
                    masks = []
            else:
                vals = [v for v in (ax.get("nodata_values") or []) if v is not None] \
                    if ax.get("nodata_enabled", True) else []
                nd = file_nodata(fp)
                if nd is not None and nd not in vals:
                    vals.append(nd)
            own = {k: v for k, v in ax.items() if k not in ("band_expression", "appended_bands")}     # (the file's bands)
            lz = LazyAnalysis(rd, rd.profile, own, pt=self.pt, filepath=fp, values=vals, mask_records=masks)
            if len(self._lazy) > 8:
                self._lazy.clear()
            self._lazy[key] = lz
        return lz

    def size(self, fp, ax):
        g = frame_for(fp, fetch_missing=False, ax=ax or {})
        return (g.raw_w, g.raw_h) if g is not None else None

    def read(self, fp, ax, x0, y0, x1, y1, bands=None, factor=1.0, zero_is_nodata=True):
        """(arr (h, w, C), valid (h, w), (fx, fy), (ox, oy)) of frame window
        [x0, x1) x [y0, y1): zero-padded / invalid where it leaves the frame;
        (fx, fy) frame pixels per returned pixel, (ox, oy) its top-left."""
        m = self.mode(fp, ax)
        if m == "raw":
            if factor > 1.0:
                arr, real, f, o = read_raw_window(fp, x0, y0, x1, y1, bands, factor=factor)
            else:
                arr, real = read_raw_window(fp, x0, y0, x1, y1, bands)
                f, o = (1.0, 1.0), (float(math.floor(x0)), float(math.floor(y0)))
            nd = file_nodata(fp)
            if ax and ax.get("nodata_enabled", True):
                extra = [v for v in (ax.get("nodata_values") or []) if v is not None]
            else:
                extra = []
            v = valid_mask(arr, real, nd, zero_is_nodata)
            for val in extra:
                try:
                    v &= ~(arr == np.asarray(val, dtype=arr.dtype)).all(axis=2)
                except Exception:
                    pass
            return arr, v, f, o
        x0, y0, x1, y1 = int(math.floor(x0)), int(math.floor(y0)), int(math.ceil(x1)), int(math.ceil(y1))
        h, w = max(0, y1 - y0), max(0, x1 - x0)
        with self._lazy_lock:
            rlock = self._read_locks.setdefault(os.path.normcase(os.path.abspath(fp)), threading.Lock())
        if m == "lazy":
            src = self._lazy_for(fp, ax)
            W, H = src.width, src.height
            nfile = src.n_file
        else:
            with rlock:
                img, info = self.pt._get_export_image(fp)
            if img is None:
                err = (info or {}).get("error")
                wh = _file_wh(fp)
                if wh and _geometry_active(ax, *wh):
                    # the window is in the frame the .ax makes (cropped, rotated,
                    # resized): the raw file holds another place at these pixels.
                    # It was read all the same, and the crown matched there.
                    raise IOError(f"the edits (.ax) of {os.path.basename(fp)} could not be replayed"
                                  + (f" ({err})" if err else ""))
                logging.warning("[canopy_finder] %s: the .ax replay failed (%s) -- raw pixels used",
                                os.path.basename(fp), err)
                return self.read(fp, {}, x0, y0, x1, y1, bands, factor, zero_is_nodata)
            src = img
            H, W = (img.height, img.width) if hasattr(img, "read_window") else img.shape[:2]
            nfile = file_band_count(fp)
        bands = list(range(min(3, nfile))) if bands is None else [int(b) for b in bands if 0 <= int(b) < nfile]
        k = int(factor) if factor >= 2.0 else 1
        if k >= 2 and h > 0 and w > 0 and bands:
            return self._read_reduced(src, rlock, bands, x0, y0, x1, y1, W, H, k, zero_is_nodata)
        out = np.zeros((h, w, len(bands)), np.float32)
        real = np.zeros((h, w), bool)
        cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if cx1 > cx0 and cy1 > cy0:
            if hasattr(src, "read_window"):
                with rlock:
                    win = src.read_window(cx0, cy0, cx1, cy1)
                block = np.dstack([np.asarray(win[b], np.float32) for b in bands])
            else:
                a = np.asarray(src[cy0:cy1, cx0:cx1])
                if a.ndim == 2:
                    a = a[:, :, None]
                block = a[:, :, bands].astype(np.float32)
            out[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0] = block
            real[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0] = True
        v = real & np.isfinite(out).all(axis=2)
        if zero_is_nodata:
            v &= (np.nan_to_num(out) != 0).any(axis=2)
        return np.nan_to_num(out, nan=0.0), v, (1.0, 1.0), (float(x0), float(y0))

    #: bytes one strip of a reduced read may hold at full resolution
    REDUCED_STRIP_BYTES = 64 * 1024 * 1024

    def _read_reduced(self, src, rlock, bands, x0, y0, x1, y1, W, H, k, zero_is_nodata):
        """read() of an image with edits (.ax), one returned pixel per k x k
        frame pixels: their mean, invalid where any of them is. `factor` was
        ignored for these images -- the window came back whole at full
        resolution, so a reduced look at a large edited image (the stretch of
        a browser tile, the wide window of a search) allocated all of it. It
        is read in strips of bounded size, each reduced as it is read."""
        hh, ww = -(-(y1 - y0) // k), -(-(x1 - x0) // k)
        nb = len(bands)
        out = np.zeros((hh, ww, nb), np.float32)
        valid = np.zeros((hh, ww), bool)
        cx0, cx1 = max(0, x0), min(W, x0 + ww * k)
        if cx1 > cx0:
            lazy = hasattr(src, "read_window")
            try:
                n_all = int(src.shape[2]) if lazy else nb       # a window reader returns every band
            except Exception:
                n_all = nb
            per_row = 4 * max(nb, n_all) * max(cx1 - cx0, ww * k) * k
            rows = max(1, int(self.REDUCED_STRIP_BYTES // max(1, per_row)))
            for j0 in range(0, hh, rows):
                j1 = min(hh, j0 + rows)
                fy0, fy1 = y0 + j0 * k, y0 + j1 * k              # the frame rows of this strip
                cy0, cy1 = max(0, fy0), min(H, fy1)
                if cy1 <= cy0:
                    continue
                if lazy:
                    with rlock:
                        win = src.read_window(cx0, cy0, cx1, cy1)
                    block = np.dstack([np.asarray(win[b], np.float32) for b in bands])
                    del win
                else:
                    a = np.asarray(src[cy0:cy1, cx0:cx1])
                    if a.ndim == 2:
                        a = a[:, :, None]
                    block = a[:, :, bands].astype(np.float32)
                ok = np.isfinite(block).all(axis=2)
                if zero_is_nodata:
                    ok &= (np.nan_to_num(block) != 0).any(axis=2)
                buf = np.zeros(((j1 - j0) * k, ww * k, nb), np.float32)
                okb = np.zeros(buf.shape[:2], bool)
                buf[cy0 - fy0:cy1 - fy0, cx0 - x0:cx1 - x0] = np.nan_to_num(block, nan=0.0)
                okb[cy0 - fy0:cy1 - fy0, cx0 - x0:cx1 - x0] = ok
                out[j0:j1] = buf.reshape(j1 - j0, k, ww, k, nb).mean(axis=(1, 3))
                valid[j0:j1] = okb.reshape(j1 - j0, k, ww, k).all(axis=(1, 3))
        return out, valid, (float(k), float(k)), (float(x0), float(y0))


def _file_wh(fp):
    from . import canopy_finder_meta as M
    return M.image_size(fp)


def valid_mask(arr, real, nodata=None, zero_is_nodata=True):
    v = real.copy()
    a = arr
    if np.issubdtype(a.dtype, np.floating):
        v &= ~np.isnan(a).any(axis=2)
    if nodata is not None:
        try:
            v &= ~(a == np.asarray(nodata, dtype=a.dtype)).all(axis=2)
        except Exception:
            pass
    if zero_is_nodata:
        v &= (a != 0).any(axis=2)
    return v


def to_uint8(arr, valid, lo=0.5, hi=99.5):
    """Per-band percentile stretch to uint8 over the valid pixels."""
    a = arr.astype(np.float32)
    out = np.zeros(a.shape, np.uint8)
    for b in range(a.shape[2]):
        band = a[:, :, b]
        vals = band[valid] if valid is not None and valid.any() else band.ravel()
        vals = vals[np.isfinite(vals)]
        if not vals.size:
            continue
        p0, p1 = np.percentile(vals, [lo, hi])
        if p1 <= p0:
            p1 = p0 + 1.0
        out[:, :, b] = np.clip((np.nan_to_num(band, nan=p0) - p0) * (255.0 / (p1 - p0)), 0, 255).astype(np.uint8)
    return out


def to_uint8_limits(arr, lo, hi):
    """`arr` (h, w, C) mapped band by band from lo..hi to 0..255, clipped and
    rounded as the grid viewer does: fixed limits (those the viewer draws the
    image with), not this array's own percentiles. `lo` / `hi`: one value for
    every band, or one per band."""
    a = np.asarray(arr)
    if a.ndim == 2:
        a = a[:, :, None]
    C = a.shape[2]
    lo = np.asarray(lo, np.float32).ravel()
    hi = np.asarray(hi, np.float32).ravel()
    if lo.size == 1:
        lo = np.repeat(lo, C)
    if hi.size == 1:
        hi = np.repeat(hi, C)
    if lo.size != C or hi.size != C:
        raise ValueError(f"{lo.size} / {hi.size} limits for {C} band(s)")
    lo = np.nan_to_num(lo, nan=0.0, posinf=0.0, neginf=0.0)
    hi = np.nan_to_num(hi, nan=1.0, posinf=1.0, neginf=1.0)
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    den = np.maximum(hi - lo, 1e-12)
    y = (np.nan_to_num(a.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0) - lo) / den
    return (np.clip(y, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


# ════════════════════════════════════════════════════════════════════════
# Registration helpers (ported from the notebook, cell 0)
# ════════════════════════════════════════════════════════════════════════
def compute_polygon_bbox(points, img_h, img_w, cfg):
    """Notebook crop box with its adaptive context ring: (r0, c0, r1, c1),
    r1/c1 EXCLUSIVE. Not clipped to the image here (the window read pads)."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.size == 0:
        return None
    c0, c1 = int(math.floor(pts[:, 0].min())), int(math.ceil(pts[:, 0].max()))
    r0, r1 = int(math.floor(pts[:, 1].min())), int(math.ceil(pts[:, 1].max()))
    span = max(r1 - r0 + 1, c1 - c0 + 1)
    base_r = int(np.ceil(span / 2.0))
    ring = max(cfg.get("min_context_ring", 60),
               min(int(round(base_r * cfg.get("context_ring_ratio", 1.0))),
                   cfg.get("max_context_ring", 200)))
    min_crop = 2 * base_r + 2 * ring
    base_buf = max(cfg.get("min_buffer", 30), int(round(base_r * cfg.get("buffer_ratio", 0.3))))
    buf = max(base_buf, max(0, (min_crop - 2 * base_r + 1) // 2))
    return (r0 - buf, c0 - buf, r1 + buf, c1 + buf)


def build_canopy_mask(points, bbox):
    r0, c0, r1, c1 = bbox
    local = np.asarray(points, dtype=np.float64) - (c0, r0)
    mask = np.zeros((r1 - r0, c1 - c0), np.uint8)
    cv2.fillPoly(mask, [np.round(local).astype(np.int32).reshape(-1, 1, 2)], 1)
    return mask.astype(bool)


def to_reg_gray(img, band="all"):
    """Registration grey of a uint8 (h, w, C) image: (B + 2R - G) / 2 for colour
    (the notebook's wood index, halved so it fits 0-255), the band itself for
    one band.

    Not halved, B + 2R - G was cut at 255 on 15-66 % of the pixels around a
    crown, depending on the orthomosaic (66 % on a bright one), which left
    StackReg and the search a nearly white window. Halved, the crown matches
    kept on that orthomosaic went from 14 to 54 of 93 (BCI, 2026-12-02)."""
    if img.ndim == 2:
        return img
    if isinstance(band, int) and 1 <= band <= img.shape[2]:
        return img[:, :, band - 1]
    if img.shape[2] < 3 or band == "mean":
        return img.mean(axis=2).astype(np.uint8)
    R = img[:, :, 0].astype(np.float32)
    Gc = img[:, :, 1].astype(np.float32)
    B = img[:, :, 2].astype(np.float32)
    return np.clip((B + 2.0 * R - Gc) * 0.5, 0, 255).astype(np.uint8)


def copies_green(arr, valid=None):
    """True when the third band of an image is a copy of its second (an
    orthomosaic written as R, G, G (+ thermal) for want of a blue band). Its
    colour grey (to_reg_gray, B + 2R - G) is then 2R, against B + 2R - G on a
    frame: such a source registers on green, the band both really have -- on
    FLIR Duo Pro R pilot pairs, 37 of 40 crowns found against 35, median score
    0.36 against 0.27 (2026-12-07)."""
    a = np.asarray(arr)
    if a.ndim != 3 or a.shape[2] < 3:
        return False
    m = np.ones(a.shape[:2], bool) if valid is None else np.asarray(valid, bool)
    if m.sum() < 16:
        return False
    return bool(np.array_equal(a[:, :, 1][m], a[:, :, 2][m]))


def _source_reg_cfg(src, cfg):
    """cfg with the registration band the source forces (SourceContext.reg_band)
    when the user kept the default colour grey."""
    rb = getattr(src, "reg_band", None)
    if rb and merged_cfg(cfg).get("reg_band", "all") == "all":
        return dict(cfg or {}, reg_band=rb)
    return cfg


def hist_match_cdf(source, reference, src_valid=None, ref_valid=None):
    """Per-channel CDF matching (notebook), computed on valid pixels only."""
    if source.dtype == np.uint8 and reference.dtype == np.uint8:
        return _hist_match_cdf_u8(source, reference, src_valid, ref_valid)
    src = source.astype(np.float64)
    out = np.zeros_like(src)
    for ch in range(source.shape[2]):
        s = src[:, :, ch]
        r = reference[:, :, ch].astype(np.float64)
        sv_all = s[src_valid] if src_valid is not None and src_valid.any() else s.ravel()
        rv_all = r[ref_valid] if ref_valid is not None and ref_valid.any() else r.ravel()
        if not sv_all.size or not rv_all.size:
            out[:, :, ch] = s
            continue
        rv, rc = np.unique(rv_all, return_counts=True)
        rcdf = np.cumsum(rc).astype(np.float64); rcdf /= rcdf[-1]
        sv, sc = np.unique(sv_all, return_counts=True)
        scdf = np.cumsum(sc).astype(np.float64); scdf /= scdf[-1]
        out[:, :, ch] = np.interp(s, sv, np.interp(scdf, rcdf, rv))
    return np.clip(out, 0, 255).astype(np.uint8)


_LEVELS = np.arange(256, dtype=np.float64)


def _hist_match_cdf_u8(source, reference, src_valid=None, ref_valid=None):
    """hist_match_cdf for uint8 images, identical output: the same CDFs from
    256-bin counts and the same interpolation, evaluated once per grey level and
    applied as a lookup table (np.unique + interp per pixel was two thirds of a
    registration's time)."""
    out = np.empty(source.shape, np.uint8)
    for ch in range(source.shape[2]):
        s = source[:, :, ch]
        r = reference[:, :, ch]
        sv_all = s[src_valid] if src_valid is not None and src_valid.any() else s.ravel()
        rv_all = r[ref_valid] if ref_valid is not None and ref_valid.any() else r.ravel()
        if not sv_all.size or not rv_all.size:
            out[:, :, ch] = s
            continue
        rc = np.bincount(rv_all, minlength=256)
        sc = np.bincount(sv_all, minlength=256)
        rv = np.nonzero(rc)[0].astype(np.float64)
        sv = np.nonzero(sc)[0].astype(np.float64)
        rcdf = np.cumsum(rc[rc > 0]).astype(np.float64); rcdf /= rcdf[-1]
        scdf = np.cumsum(sc[sc > 0]).astype(np.float64); scdf /= scdf[-1]
        lut = np.interp(_LEVELS, sv, np.interp(scdf, rcdf, rv))
        out[:, :, ch] = np.clip(lut, 0, 255).astype(np.uint8)[s]
    return out


def _ncc_local(a, b):
    if len(a) < 10:
        return -1.0
    sa, sb = a.std(), b.std()
    if sa < 1e-8 or sb < 1e-8:
        return -1.0
    return float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))


def _combine(nw, nm, w):
    if nw < 0 and nm < 0:
        return -1.0
    if nm < 0:
        return nw
    if nw < 0:
        return nm
    return w * nm + (1 - w) * nw


def _gated_match(refA, S, R, ch, cw, gy0, gx0, minfrac):
    """matchTemplate where >= minfrac of the canopy box lands on real pixels."""
    th, tw = refA.shape
    if S.shape[0] < th or S.shape[1] < tw:
        return None
    res = cv2.matchTemplate(S, refA, cv2.TM_CCOEFF_NORMED)
    frac = cv2.boxFilter((R > 0.999).astype(np.float32), -1, (max(1, cw), max(1, ch)),
                         anchor=(0, 0), normalize=True, borderType=cv2.BORDER_CONSTANT)
    g = frac[gy0:gy0 + res.shape[0], gx0:gx0 + res.shape[1]]
    if g.shape != res.shape:
        return None
    keep = g >= minfrac
    if not keep.any():
        return None
    return np.where(keep, np.nan_to_num(res, nan=-1.0), -1.0).astype(np.float32)


def _affine_inv(M):
    A = np.vstack([M, [0.0, 0.0, 1.0]])
    return np.linalg.inv(A)[:2]


def _score_pose(ref_u8, ref_valid, tgt_u8, tgt_real, q2t, cmask, band, w):
    """Warp the target onto the crop through q2t (crop -> target coords) and
    score it like the notebook: masked NCC over real pixels / over the canopy."""
    rh, rw = ref_u8.shape[:2]
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    al = cv2.warpAffine(tgt_u8, q2t, (rw, rh), flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if al.ndim == 2:
        al = al[:, :, None]
    realm = cv2.warpAffine(tgt_real.astype(np.float32), q2t, (rw, rh), flags=flags,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0.999
    realm &= ref_valid
    try:
        al = hist_match_cdf(al, ref_u8, realm, ref_valid)
    except Exception:
        pass
    ag = to_reg_gray(al, band).astype(np.float64)
    rg = to_reg_gray(ref_u8, band).astype(np.float64)
    cm = cmask & realm
    cf = cm.sum() / float(max(1, cmask.sum()))
    nw = _ncc_local(ag[realm], rg[realm]) if realm.sum() >= 10 else -1.0
    nm = _ncc_local(ag[cm], rg[cm]) if cm.sum() >= 10 else -1.0
    return _combine(nw, nm, w), nw, nm, cf, al


def _rot_q2t(TW, TH, ang, FX, FY):
    """Crop -> target map of the notebook's pose: the target rotated by `ang`
    about its centre, then cut at (FX, FY): t = M^-1 (q + F)."""
    M = cv2.getRotationMatrix2D((TW / 2.0, TH / 2.0), float(ang), 1.0)
    Mi = _affine_inv(M)
    q2t = Mi.copy()
    q2t[:, 2] = Mi[:, :2] @ np.array([FX, FY], np.float64) + Mi[:, 2]
    return q2t


def exhaustive_align(ref_u8, ref_valid, tgt_u8, tgt_real, cmask, cfg, cancel=None):
    """The notebook's brute-force engine on a search image: coarse (downscaled)
    gated matchTemplate over a rotation grid, top-N peaks refined at full
    resolution in finer angle steps, winner = best combined masked NCC among
    poses keeping >= min_canopy_frac of the crown on real pixels.
    Returns (q2t 2x3, info)."""
    band = cfg.get("reg_band", "all")
    AR = float(cfg.get("angle_range", 5.0))
    AS = max(0.05, float(cfg.get("angle_step", 1.0)))
    RS = max(0.05, float(cfg.get("refine_step", 0.5)))
    topn = max(1, int(cfg.get("topn", 5)))
    minfrac = float(cfg.get("min_canopy_frac", 0.5))
    w = float(cfg.get("ncc_mask_weight", 0.2))
    cds = max(1, int(cfg.get("coarse_downscale", 2)))
    TH, TW = tgt_u8.shape[:2]
    big = max(TH, TW)
    WS = max(1, int(math.ceil(big / float(max(64, int(cfg.get("work_max_px", 900)))))))
    cds_eff = cds * WS
    rh, rw = ref_u8.shape[:2]
    ref_g = to_reg_gray(ref_u8, band).astype(np.float32)
    rgm = float(ref_g[ref_valid].mean()) if ref_valid.any() else float(ref_g.mean())
    ref_g = np.where(ref_valid, ref_g, rgm).astype(np.float32)
    tg = to_reg_gray(tgt_u8, band).astype(np.float32)
    real = tgt_real.astype(np.float32)
    tmean = float(tg[tgt_real].mean()) if tgt_real.any() else 0.0
    tg = np.where(tgt_real, tg, tmean).astype(np.float32)
    ys, xs = np.where(cmask)
    if len(ys):
        cy0, cy1, cx0, cx1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    else:
        cy0, cy1, cx0, cx1 = 0, rh, 0, rw

    def _topk(res, k, mind):
        out, r = [], res.copy()
        for _ in range(k):
            _, mv, _, ml = cv2.minMaxLoc(r)
            if mv <= -1.0:
                break
            out.append((float(mv), ml[0], ml[1]))
            x, y = ml
            r[max(0, y - mind):y + mind + 1, max(0, x - mind):x + mind + 1] = -2.0
        return out

    # ---- coarse ----
    ref_c = cv2.resize(ref_g, (max(1, rw // cds_eff), max(1, rh // cds_eff)), interpolation=cv2.INTER_AREA) \
        if cds_eff > 1 else ref_g
    rch, rcw = ref_c.shape
    P = max(rch, rcw)
    ccy0, ccx0 = cy0 // cds_eff, cx0 // cds_eff
    cch, ccw = max(1, (cy1 - cy0) // cds_eff), max(1, (cx1 - cx0) // cds_eff)
    a0 = float(cfg.get("angle_center", 0.0))
    angles = (np.arange(-AR, AR + 1e-6, AS) if AR > 0 else np.array([0.0])) + a0
    cand = []
    # coarse: rotate the DOWNSCALED image (about the same centre, scaled)
    if cds_eff > 1:
        TWc, THc = max(1, TW // cds_eff), max(1, TH // cds_eff)
        tg_c = cv2.resize(tg, (TWc, THc), interpolation=cv2.INTER_AREA)
        real_c = cv2.resize(real, (TWc, THc), interpolation=cv2.INTER_AREA)
    else:
        TWc, THc, tg_c, real_c = TW, TH, tg, real
    ctr_c = (TW / 2.0 / cds_eff, TH / 2.0 / cds_eff)
    for a in angles:
        if cancel is not None and cancel():
            raise _Cancelled()
        Mc = cv2.getRotationMatrix2D(ctr_c, float(a), 1.0)
        S = cv2.warpAffine(tg_c, Mc, (TWc, THc), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                           borderValue=tmean)
        R = cv2.warpAffine(real_c, Mc, (TWc, THc), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                           borderValue=0)
        Sp = cv2.copyMakeBorder(S, P, P, P, P, cv2.BORDER_CONSTANT, value=float(tmean))
        Rp = cv2.copyMakeBorder(R, P, P, P, P, cv2.BORDER_CONSTANT, value=0)
        res = _gated_match(ref_c, Sp, Rp, cch, ccw, ccy0, ccx0, minfrac)
        if res is None:
            continue
        for corr, xx, yy in _topk(res, topn, max(rch, rcw) // 2):
            cand.append((corr, float(a), (xx - P) * cds_eff, (yy - P) * cds_eff))
    cand.sort(reverse=True)

    # ---- fine (full resolution, around each candidate) ----
    Pf = max(rh, rw) + 2
    best = fallback = None
    half = max(AS, RS) if AR > 0 else 0.0
    for corr0, a, FXc, FYc in (cand[:topn] or [(0.0, a0, (TW - rw) // 2, (TH - rh) // 2)]):
        for ang in (np.arange(a - half, a + half + 1e-6, RS) if half > 0 else [a]):
            if cancel is not None and cancel():
                raise _Cancelled()
            # only the window around the candidate, rotated directly (same pixels as
            # cutting it out of the padded, rotated image -- at O(window) cost)
            m = cds_eff * 2
            wx, wy = FXc + Pf, FYc + Pf
            x0, y0 = max(0, wx - m), max(0, wy - m)
            x1, y1 = min(TW + 2 * Pf, wx + rw + m), min(TH + 2 * Pf, wy + rh + m)
            if x1 <= x0 or y1 <= y0:
                continue
            Ms = cv2.getRotationMatrix2D((TW / 2.0, TH / 2.0), float(ang), 1.0)
            Ms[0, 2] -= (x0 - Pf)
            Ms[1, 2] -= (y0 - Pf)
            sub = cv2.warpAffine(tg, Ms, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=tmean)
            subr = cv2.warpAffine(real, Ms, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            res = _gated_match(ref_g, sub, subr, cy1 - cy0, cx1 - cx0, cy0, cx0, minfrac)
            if res is None:
                continue
            _, mv, _, ml = cv2.minMaxLoc(res)
            FX, FY = (x0 + ml[0]) - Pf, (y0 + ml[1]) - Pf
            q2t = _rot_q2t(TW, TH, ang, FX, FY)
            comb, nw, nm, cf, _al = _score_pose(ref_u8, ref_valid, tgt_u8, tgt_real, q2t, cmask, band, w)
            entry = (comb, q2t, nw, nm, cf, float(ang), float(mv))
            if cf >= minfrac and (best is None or comb > best[0]):
                best = entry
            if fallback is None or cf > fallback[4]:
                fallback = entry
    pick = best or fallback
    if pick is None:
        raise RuntimeError("no admissible position: the crown never lands on real target pixels")
    comb, q2t, nw, nm, cf, ang, mv = pick
    return q2t, {"angle": ang, "ncc_window": nw, "ncc_mask": nm, "score": comb,
                 "canopy_frac": cf, "match_corr": mv, "accepted": best is not None}


def _stackreg_seeds(cfg):
    """Start angles for StackReg (it refines from a small rotation only): the
    given `angle_seeds`, else every ~8 deg across +-angle_range, 0 first."""
    seeds = cfg.get("angle_seeds")
    if seeds:
        return [float(a) for a in seeds]
    AR = float(cfg.get("angle_range", 0.0) or 0.0)
    if AR < 6.0:
        return [0.0]
    n = int(math.ceil(AR / 8.0))
    step = AR / float(n)
    return sorted({round(k * step, 3) for k in range(-n, n + 1)}, key=abs)


def stackreg_align(ref_u8, ref_valid, tgt_u8, tgt_real, cmask, cfg, cancel=None):
    """StackReg from one or more start angles (_stackreg_seeds): the source crop
    is turned by the seed, registered, and the pose composed back. The best
    (accepted, score) wins. A heading taken from the GPS track can be ~10 deg
    off (aircraft crab): StackReg from 0 then settled on a wrong pose."""
    best = None
    rh, rw = ref_u8.shape[:2]
    c = ((rw - 1) / 2.0, (rh - 1) / 2.0)
    band = cfg.get("reg_band", "all")
    w = float(cfg.get("ncc_mask_weight", 0.2))
    minfrac = float(cfg.get("min_canopy_frac", 0.5))
    for a in _stackreg_seeds(cfg):
        if cancel is not None and cancel():
            raise _Cancelled()
        if abs(a) < 1e-9:
            q2t, info = _stackreg_once(ref_u8, ref_valid, tgt_u8, tgt_real, cmask, cfg, cancel)
        else:
            Rs = cv2.getRotationMatrix2D(c, a, 1.0)                     # crop q -> turned crop q'
            ru = cv2.warpAffine(ref_u8, Rs, (rw, rh), flags=cv2.INTER_LINEAR, borderValue=0)
            if ru.ndim == 2:
                ru = ru[:, :, None]
            rv = cv2.warpAffine(ref_valid.astype(np.uint8), Rs, (rw, rh), flags=cv2.INTER_NEAREST) > 0
            rm = cv2.warpAffine(cmask.astype(np.uint8), Rs, (rw, rh), flags=cv2.INTER_NEAREST) > 0
            qs, _i = _stackreg_once(ru, rv, tgt_u8, tgt_real, rm, cfg, cancel)
            q2t = np.empty((2, 3))
            q2t[:, :2] = qs[:, :2] @ Rs[:, :2]
            q2t[:, 2] = qs[:, :2] @ Rs[:, 2] + qs[:, 2]
            comb, nw, nm, cf, _ = _score_pose(ref_u8, ref_valid, tgt_u8, tgt_real, q2t, cmask, band, w)
            info = {"angle": math.degrees(math.atan2(q2t[1, 0], q2t[0, 0])), "ncc_window": nw, "ncc_mask": nm,
                    "score": comb, "canopy_frac": cf, "match_corr": _i.get("match_corr"),
                    "accepted": cf >= minfrac}
        info["seed_deg"] = a
        key = (bool(info.get("accepted", True)), info.get("score") if info.get("score") is not None else -2)
        if best is None or key > best[0]:
            best = (key, q2t, info)
    return best[1], best[2]


def _stackreg_once(ref_u8, ref_valid, tgt_u8, tgt_real, cmask, cfg, cancel=None):
    """Notebook use_stackreg path: coarse gated matchTemplate (no rotation)
    recentres the crop, then pystackreg RIGID_BODY on the registration grey."""
    from pystackreg import StackReg
    band = cfg.get("reg_band", "all")
    minfrac = float(cfg.get("min_canopy_frac", 0.5))
    w = float(cfg.get("ncc_mask_weight", 0.2))
    cds = max(1, int(cfg.get("coarse_downscale", 2)))
    TH, TW = tgt_u8.shape[:2]
    rh, rw = ref_u8.shape[:2]
    ref_g = to_reg_gray(ref_u8, band).astype(np.float32)
    rgm = float(ref_g[ref_valid].mean()) if ref_valid.any() else float(ref_g.mean())
    ref_g = np.where(ref_valid, ref_g, rgm).astype(np.float32)
    tg = to_reg_gray(tgt_u8, band).astype(np.float32)
    tmean = float(tg[tgt_real].mean()) if tgt_real.any() else 0.0
    tg = np.where(tgt_real, tg, tmean).astype(np.float32)
    ys, xs = np.where(cmask)
    cy0, cy1, cx0, cx1 = (int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1) \
        if len(ys) else (0, rh, 0, rw)
    rc = cv2.resize(ref_g, (max(1, rw // cds), max(1, rh // cds)), interpolation=cv2.INTER_AREA)
    Sc = cv2.resize(tg, (max(1, TW // cds), max(1, TH // cds)), interpolation=cv2.INTER_AREA)
    Rc = cv2.resize(tgt_real.astype(np.float32), (Sc.shape[1], Sc.shape[0]), interpolation=cv2.INTER_AREA)
    res = _gated_match(rc, Sc, Rc, max(1, (cy1 - cy0) // cds), max(1, (cx1 - cx0) // cds),
                       cy0 // cds, cx0 // cds, minfrac)
    if res is None:
        FX, FY, mv = (TW - rw) // 2, (TH - rh) // 2, 0.0
    else:
        _, mv, _, ml = cv2.minMaxLoc(res)
        FX, FY = ml[0] * cds, ml[1] * cds
    FX = int(min(max(0, FX), max(0, TW - rw)))
    FY = int(min(max(0, FY), max(0, TH - rh)))
    if cancel is not None and cancel():
        raise _Cancelled()
    center = tg[FY:FY + rh, FX:FX + rw].astype(np.float64) + 1.0
    if center.shape != ref_g.shape:
        pad = np.full(ref_g.shape, tmean + 1.0)
        pad[:center.shape[0], :center.shape[1]] = center
        center = pad
    sr = StackReg(StackReg.RIGID_BODY)
    tmat = sr.register(ref_g.astype(np.float64) + 1.0, center)     # crop q -> center-crop tmat.q
    q2t = np.asarray(tmat, np.float64)[:2].copy()
    q2t[:, 2] += (FX, FY)
    comb, nw, nm, cf, _ = _score_pose(ref_u8, ref_valid, tgt_u8, tgt_real, q2t, cmask, band, w)
    return q2t, {"angle": math.degrees(math.atan2(q2t[1, 0], q2t[0, 0])), "ncc_window": nw, "ncc_mask": nm, "score": comb,
                 "canopy_frac": cf, "match_corr": float(mv), "accepted": cf >= minfrac}


class _Cancelled(Exception):
    pass


# ════════════════════════════════════════════════════════════════════════
# Driver
# ════════════════════════════════════════════════════════════════════════
@dataclass
class SourceContext:
    fp: str
    group: str
    geo: GeoRef
    raw_pts: np.ndarray          # (N, 2) source raw px
    bbox: tuple                  # (r0, c0, r1, c1) source raw px, exclusive
    crop_u8: np.ndarray
    crop_valid: np.ndarray
    cmask: np.ndarray
    bands: list
    gsd: tuple                   # (m, m) per source pixel
    shape_type: str = "polygon"
    ax: dict = None              # the source's .ax (its frame is the post-.ax frame)
    reg_band: object = None      # registration band forced by the source (copies_green), or None


@dataclass
class Result:
    target_fp: str
    status: str                  # found | low_score | geo | outside_footprint | outside_frame | no_georef | error
    message: str = ""
    raw_pts: object = None       # (N, 2) target raw px
    geo_pts: object = None       # (N, 2) target raw px of the plain geo projection
    record_points: object = None
    image_ref_size: object = None
    square: object = None        # (x0, y0, x1, y1) registration square, target raw px
    offset_px: tuple = (0.0, 0.0)
    offset_m: float = 0.0
    angle: float = 0.0
    score: object = None
    ncc_window: object = None
    ncc_mask: object = None
    method: str = ""
    seconds: float = 0.0
    q2raw: object = None         # 2x3: source-crop coords -> target raw px
    extra: dict = field(default_factory=dict)

    @property
    def has_polygon(self):
        return self.raw_pts is not None and self.status in ("found", "low_score", "geo")


def merged_cfg(cfg=None):
    out = dict(DEFAULTS)
    out.update({k: v for k, v in (cfg or {}).items() if v is not None or k == "bands"})
    return out


def _match_bands(n, cfg):
    b = cfg.get("bands")
    if b:
        return [int(x) for x in b if 0 <= int(x) < n]
    return list(range(min(3, n)))


def target_bands(target_fp, src_bands):
    """The bands of `target_fp` that stand for the source's `src_bands`: the
    same indices when the target has every one of them, otherwise its own
    first three (an RGB orthomosaic searched from a 284-band scene shown as
    bands 54, 34, 18 has none of them). Never empty for a readable image:
    whoever reads a target for display or matching asks here, not the source."""
    n = file_band_count(target_fp)
    src_bands = [int(b) for b in (src_bands or [])]
    tb = _match_bands(n, {"bands": src_bands})
    if not tb or len(tb) != len(src_bands):
        tb = _match_bands(n, {"bands": None})
    return tb


_DEFAULT_FRAMES = Frames()


def frames_of(cfg):
    return (cfg or {}).get("frames") or _DEFAULT_FRAMES


def prepare_source(fp, rec, ax, cfg=None, group=""):
    """Everything about the source crown the targets need (read once). All
    coordinates are in the source's post-.ax frame (what its viewer shows)."""
    cfg = merged_cfg(cfg)
    set_dsm_hint(cfg)
    ax = ax or {}
    geo = frame_for(fp, ax=ax)
    if geo is None:
        raise ValueError(f"{os.path.basename(fp)} cannot be read")
    raw_pts = geo.from_record(rec)
    bbox = compute_polygon_bbox(raw_pts, geo.raw_h, geo.raw_w, cfg)
    r0, c0, r1, c1 = bbox
    bands = _match_bands(file_band_count(fp), cfg)
    fac = source_factor(cfg, c1 - c0, r1 - r0)
    cw_r, ch_r = max(8, int(round((c1 - c0) / fac))), max(8, int(round((r1 - r0) / fac)))
    if fac > 1.0:
        # read reduced (a COG overview, a JPEG decoded at 1/k) and finish the
        # reduction to exactly the crown square at 1/fac
        arr, valid, _f, _o = frames_of(cfg).read(fp, ax, c0, r0, c1, r1, bands, factor=fac,
                                                 zero_is_nodata=cfg.get("zero_is_nodata", True))
        arr = np.asarray(arr)
        arr = np.stack([cv2.resize(arr[:, :, b].astype(np.float32), (cw_r, ch_r), interpolation=cv2.INTER_AREA)
                        for b in range(arr.shape[2])], axis=2)
        valid = cv2.resize(valid.astype(np.float32), (cw_r, ch_r), interpolation=cv2.INTER_AREA) > 0.999
    else:
        arr, valid, _f, _o = frames_of(cfg).read(fp, ax, c0, r0, c1, r1, bands,
                                                 zero_is_nodata=cfg.get("zero_is_nodata", True))
    # the crown on the crop as it was read (crop px = (raw - origin) / scale)
    sc = ((c1 - c0) / float(arr.shape[1]), (r1 - r0) / float(arr.shape[0]))
    cmask = build_canopy_mask((raw_pts - (c0, r0)) / sc, (0, 0, arr.shape[0], arr.shape[1]))
    if cmask.any() and (valid & cmask).sum() < 0.5 * cmask.sum():
        raise ValueError(f"the crown lies on no-data pixels of {os.path.basename(fp)}")
    cx, cy = raw_pts.mean(axis=0)
    return SourceContext(fp=fp, group=group, geo=geo, raw_pts=raw_pts, bbox=bbox,
                         crop_u8=to_uint8(arr, valid), crop_valid=valid,
                         cmask=cmask, bands=bands,
                         gsd=gsd_m(geo, cx, cy),
                         shape_type=str(rec.get("type", "polygon") or "polygon"), ax=ax,
                         reg_band=2 if len(bands) >= 3 and copies_green(arr, valid) else None)


def source_factor(cfg, w, h):
    """Source px per crop px for a crown square of w x h source px: 1 (full),
    a typed factor, or "auto" (at most `source_max_px` across)."""
    f = (cfg or {}).get("source_factor", "auto")
    if f in (None, "", "auto"):
        cap = float((cfg or {}).get("source_max_px", 2048) or 2048)
        return max(1.0, max(w, h) / cap)
    try:
        return max(1.0, float(f))
    except (TypeError, ValueError):
        return 1.0


def pair_kind(a, b):
    """'pixel' (two non-located frames), 'exif' (an EXIF estimate on either
    side) or 'geotiff'; None when one is located and the other is not."""
    if a.located != b.located:
        return None
    if not a.located:
        return "pixel"
    return "exif" if "exif" in (a.kind, b.kind) else "geotiff"


def _affine_scaled(A, sigma, c):
    """A applied after scaling about source point c by sigma."""
    out = A.copy()
    out[:, :2] = A[:, :2] * sigma
    out[:, 2] = A[:, :2] @ ((1.0 - sigma) * np.asarray(c, np.float64)) + A[:, 2]
    return out


def _src_to_target_affine(src, res):
    """2x3 source raw px -> target frame px of a result (from its q2raw)."""
    r0, c0, r1, c1 = src.bbox
    sxw, syw = res.extra.get("work_scale") or (1.0, 1.0)
    q = np.asarray(res.q2raw, np.float64)
    A = np.empty((2, 3))
    A[:, 0] = q[:, 0] / sxw
    A[:, 1] = q[:, 1] / syw
    A[:, 2] = q[:, 2] - A[:, :2] @ np.array([c0, r0], np.float64)
    return A


def _dsm_search(cfg, AR, SR, Rsrc, gsd, raw_fps, aligned):
    """The EXIF search ranges narrowed for a crown projected through a DSM
    camera (see DEFAULTS["dsm_angle_range"]): (AR, SR, Rsrc, note). The angle
    only when every raw frame of the pair has a measured heading (IMU / gimbal /
    EXIF yaw -- a heading taken from the GPS track misses the aircraft's crab);
    the radius only when the frame was aligned on the mosaic."""
    from . import dsm_geometry as DG
    out = []
    a2 = float(cfg.get("dsm_angle_range", 3.0) or 0.0)
    if a2 > 0 and AR > a2 and raw_fps and all(DG.heading_measured(p) for p in raw_fps):
        AR = a2
        out.append(f"±{a2:g}°")
    k = float(cfg.get("dsm_scale_range", 0.08) or 0.0)
    if SR is not None and k > 0:
        lo, hi = max(SR[0], 1.0 - k), min(SR[1], 1.0 + k)
        if lo < hi and (lo, hi) != tuple(SR):
            SR = (lo, hi)
            out.append(f"scale ±{k * 100:g} %")
    r2 = float(cfg.get("dsm_aligned_radius_m", 12.0) or 0.0)
    lim = float(cfg.get("dsm_aligned_max_move_m", 5.0) or 0.0)
    if r2 > 0 and lim > 0:
        # no further than a match can move and be kept (_aligned_projection):
        # searched to 12 m, a neighbour 5-18 m away outscored the crown, was
        # refused as "too far" and left the projection -- 33 of 315 crown x
        # date answers over 15 FLIR Duo Pro R dates on one mosaic (2026-12-08)
        r2 = min(r2, lim)
    if aligned and r2 > 0 and Rsrc > r2 / max(gsd, 1e-9):
        Rsrc = r2 / max(gsd, 1e-9)
        out.append(f"±{r2:g} m (frame aligned)")
    return AR, SR, Rsrc, ", ".join(out)


def find_in_target(src, target_fp, target_ax=None, cfg=None, cancel=None):
    """Locate the source crown in one target image (see _find_once). With
    cfg["coarse_to_fine"]: found at a low resolution first, then refined at a
    high one around that answer -- the final outline is the refined one; when
    the refinement is not confident the coarse answer stays (noted). With a
    DSM, both outlines stay on the result: the registered crown
    (extra["registered_pts"]) and the DSM projection (geo_pts), so the user can
    switch between them; cfg["dsm_aligned_projection"] makes the projection
    the outline on a frame aligned on the mosaic (see _aligned_projection)."""
    res = _find_in_target(src, target_fp, target_ax, cfg, cancel)
    mcfg = merged_cfg(cfg)
    if (res.raw_pts is not None and res.geo_pts is not None and res.extra.get("dsm")
            and not res.extra.get("dsm_kept") and str(mcfg.get("method", "")).lower() != "geo"):
        res.extra.setdefault("registered_pts", np.asarray(res.raw_pts, np.float64).reshape(-1, 2).copy())
        res.extra.setdefault("registered_status", res.status)
    keep = res.extra.get("flight_keep")
    if (isinstance(keep, dict) and res.raw_pts is not None and not str(res.status).startswith("outside")
            and str(res.extra.get("frame_align") or "").startswith("frame not aligned")):
        # a frame that holds the crown but did not align: if the crown turns out
        # to have no aligned frame it is searched again in this one, aligned on
        # its flight -- with the decode made here, not read a second time (6-8 s
        # from a cloud drive)
        try:
            keep["reduced"] = reduced_kept(target_fp)
        except Exception:
            logging.debug("[canopy_finder] reduced_kept failed", exc_info=True)
    try:
        return _aligned_projection(src, res, mcfg)
    except Exception:
        logging.exception("[canopy_finder] keeping the DSM projection failed")
        return res


def _aligned_projection(src, res, cfg):
    """On a frame whose camera was aligned on the mosaic (whole-frame
    registration, dsm_geometry.frame_correction) the DSM projection is trusted:
    when the registration was not confident (its outline already the
    projection), the result counts as placed (extra["aligned_projection"]);
    when the registration moved the crown more than
    cfg["dsm_aligned_max_move_m"] from it -- the camera is right to ~0.7 m, so
    a longer move is onto another crown -- or always with
    cfg["dsm_aligned_projection"], the projection becomes the outline: the
    registered one moves to extra["registered_pts"] (its score stays the
    result's score, its shift extra["registered_offset_m"]) and the result
    becomes status "geo" with extra["aligned_projection"]."""
    if cfg.get("prior_affine") is not None:
        return res
    if str(cfg.get("method", "")).lower() == "geo" or res.raw_pts is None or res.geo_pts is None:
        return res
    if not res.extra.get("dsm") or not str(res.extra.get("frame_align") or "").startswith("frame aligned"):
        return res
    geo = np.asarray(res.geo_pts, np.float64).reshape(-1, 2)
    tg = res.extra.get("frame")
    if res.extra.get("dsm_kept"):                     # low score: the projection is already the outline
        # a leafless or changed crown that registration could not match, on a
        # frame whose camera the whole canopy around it placed: the projection
        # is the answer, not a fallback (a bare Phase One crown on BCI was
        # suggested last, behind other frames' matches, 2026-11-26)
        res.extra["aligned_projection"] = True
        return res
    if tg is None:
        return res
    rec_pts, rec_ref, inside = tg.to_record(geo)
    if not inside:                                    # the projection leaves this image's crop (.ax)
        return res
    reg = np.asarray(res.raw_pts, np.float64).reshape(-1, 2)
    d = reg.mean(axis=0) - geo.mean(axis=0)
    try:
        g = gsd_m(tg, *geo.mean(axis=0))
        moved = float(math.hypot(d[0] * g[0], d[1] * g[1]))
    except Exception:
        moved = float("nan")
    limit = float(cfg.get("dsm_aligned_max_move_m", 5.0) or 0.0)
    too_far = bool(limit > 0 and np.isfinite(moved) and moved > limit)
    if not cfg.get("dsm_aligned_projection", False) and not too_far:
        return res
    res.extra["registration_too_far"] = too_far
    res.extra.update(registered_pts=reg, registered_status=res.status, registered_offset_m=moved,
                     registered_angle=res.angle, dsm_kept=True, aligned_projection=True)
    # the work crop -> target map of the projection: the source -> target affine
    # fitted on the crown's vertices (the DSM projection is near-affine over a crown)
    P = np.asarray(src.raw_pts, np.float64).reshape(-1, 2)
    if len(P) >= 3 and res.q2raw is not None:
        X = np.column_stack((P, np.ones(len(P))))
        sol, *_ = np.linalg.lstsq(X, geo, rcond=None)
        A = sol.T
        r0, c0, r1, c1 = src.bbox
        sxw, syw = res.extra.get("work_scale") or (1.0, 1.0)
        q2raw = np.empty((2, 3))
        q2raw[:, :2] = A[:, :2] @ np.diag([sxw, syw])
        q2raw[:, 2] = A[:, :2] @ np.array([c0, r0], np.float64) + A[:, 2]
        res.q2raw = q2raw
        cw_w, ch_w = (c1 - c0) / sxw, (r1 - r0) / syw
        qc = np.array([[0, 0], [cw_w, 0], [cw_w, ch_w], [0, ch_w]], np.float64)
        sq = qc @ q2raw[:, :2].T + q2raw[:, 2]
        res.square = (int(max(0, math.floor(sq[:, 0].min()))), int(max(0, math.floor(sq[:, 1].min()))),
                      int(min(tg.raw_w, math.ceil(sq[:, 0].max()))), int(min(tg.raw_h, math.ceil(sq[:, 1].max()))))
    res.raw_pts = geo.copy()
    res.record_points, res.image_ref_size = rec_pts, rec_ref
    res.offset_px, res.offset_m, res.angle = (0.0, 0.0), 0.0, 0.0
    res.status = "geo"
    sc = "-" if res.score is None else f"{res.score:.2f}"
    res.message = (res.message + "; " if res.message else "") + (
        f"registration moved the crown {moved:.1f} m on a frame aligned on the mosaic (score {sc}): "
        f"the DSM projection kept" if too_far else
        f"frame aligned on the mosaic: the DSM projection kept (registration score {sc} would move it {moved:.1f} m)")
    return res


def _ortho_shift(src, tg, target_fp, geo_pts, cfg):
    """The target orthomosaic's own shift against the source around the crown
    (dsm_geometry.ortho_offset, measured at the crown itself): {"ok", "dE",
    "dN" (m), "px" (the shift in target raw px), "agree_m", "why"}."""
    out = {"ok": False, "why": ""}
    try:
        from . import dsm_geometry as DG
        ll = crown_latlon(src.geo, np.asarray(src.raw_pts, np.float64).mean(axis=0))
        if ll is None:
            out["why"] = "the source has no geographic position"
            return out
        oo = DG.ortho_offset(src.fp, target_fp, ll[0], ll[1], dict(cfg or {}, ortho_offset_round=5))
        out.update({k: oo.get(k) for k in ("dE", "dN", "agree_m", "score", "why")}, ok=bool(oo.get("ok")))
        if out["ok"]:
            out["px"] = _shift_px(tg, geo_pts, oo["dE"], oo["dN"])
    except Exception as exc:
        logging.info("[canopy_finder] image shift failed: %s", exc)
        out["why"] = type(exc).__name__
    return out


def _shift_px(tg, geo_pts, dE, dN):
    """A shift in metres east / north as target raw px at the crown, through
    lat/lon (any CRS, any crop or rotation of the target)."""
    c = np.asarray(geo_pts, np.float64).mean(axis=0)
    ll_t = crown_latlon(tg, c)
    lat2 = ll_t[0] + dN / 110574.0
    lon2 = ll_t[1] + dE / (111320.0 * math.cos(math.radians(ll_t[0])))
    if tg.crs not in (None, 4326):
        x, y = _transformer(4326, tg.crs).transform(lon2, lat2)
    else:
        x, y = lon2, lat2
    q = np.asarray(tg.world_to_px([(float(x), float(y))]), np.float64)[0]
    return [float(q[0] - c[0]), float(q[1] - c[1])]


def neighbour_shift(lat, lon, shifts, k=5, min_n=3, max_m=250.0):
    """The image shift at (lat, lon) from the shifts other crowns measured on the
    same pair of images: the median of the `k` nearest within `max_m`.
    shifts = [{"lat", "lon", "dE", "dN"}, ...]. {"dE", "dN", "n", "spread_m"}, or
    None with fewer than `min_n`."""
    cand = []
    for it in shifts or []:
        try:
            d = math.hypot((float(it["lon"]) - lon) * 111320.0 * math.cos(math.radians(lat)),
                           (float(it["lat"]) - lat) * 110574.0)
            e, n = float(it["dE"]), float(it["dN"])
        except (KeyError, TypeError, ValueError):
            continue
        if d <= max_m and math.isfinite(e) and math.isfinite(n):
            cand.append((d, e, n))
    cand.sort()
    cand = cand[:k]
    if len(cand) < min_n:
        return None
    a = np.array([[c[1], c[2]] for c in cand])
    med = np.median(a, axis=0)
    return {"dE": float(med[0]), "dN": float(med[1]), "n": len(cand),
            "spread_m": float(np.median(np.hypot(*(a - med).T)))}


#: Crowns the neighbour fallback is fitted from: the nearest to the crown being
#: placed. The fit (view_alignment.fit_alignment, local) is made for tens of
#: spots -- its leave-one-out tests grow with the square and the cube of their
#: number -- and it is a transform AROUND the crown anyway. A project with every
#: crown outlined on both images handed it 1,600 of them: one crown had not
#: finished after 100 s, and the search looked frozen (gigante, 2026-12-19).
NEIGHBOUR_MAX = 40


def _neighbour_prior(src, tg, records, min_pairs=3):
    """Source raw px -> target raw px around this crown, from other crowns
    outlined on both images (view_alignment.fit_alignment, local, mismatched
    pairs rejected) -- the NEIGHBOUR_MAX nearest to the crown: {"A" (2x3),
    "used", "given"}, or None with fewer than `min_pairs` usable pairs."""
    if not records:
        return None
    from . import view_alignment as VA
    c0 = np.asarray(src.raw_pts, np.float64).reshape(-1, 2).mean(axis=0)
    cand = []
    for k, item in enumerate(records):
        try:
            a = np.asarray(src.geo.from_record(item["src"]), np.float64).reshape(-1, 2)
        except Exception:
            continue
        if len(a) < 3 or not np.isfinite(a).all():
            continue
        cand.append((float(np.hypot(*(a.mean(axis=0) - c0))), k, a, item))
    cand.sort(key=lambda x: x[:2])
    pairs = []
    for _d, k, a, item in cand:
        if len(pairs) >= NEIGHBOUR_MAX:
            break
        try:
            b = np.asarray(tg.from_record(item["dst"]), np.float64).reshape(-1, 2)
        except Exception:
            continue
        if len(a) != len(b) or not np.isfinite(b).all():
            continue
        pairs.append({"group": str(item.get("group", k)), "src": a, "dst": b, "status": "found",
                      "weight": float(item.get("weight", 1.0) or 1.0)})
    if len(pairs) < min_pairs:
        return None
    side = float(np.median([np.ptp(p["src"], axis=0).max() for p in pairs]))
    try:
        fit = VA.fit_alignment(pairs, mode="local", min_spots=2, side_px=side)
    except Exception:
        logging.info("[canopy_finder] neighbour fit failed", exc_info=True)
        return None
    if fit is None:
        return None
    c = np.asarray(src.raw_pts, np.float64).mean(axis=0)
    d = max(8.0, side)
    P = np.array([c, c + (d, 0.0), c + (0.0, d)])
    Q = np.asarray(VA.warp_forward(fit["warp"], P), np.float64)
    A = np.linalg.solve(np.column_stack((P, np.ones(3))), Q).T
    return {"A": A, "used": int(fit.get("n_used") or len(pairs)), "given": len(pairs)}


def _find_in_target(src, target_fp, target_ax=None, cfg=None, cancel=None):
    mcfg = merged_cfg(cfg)
    if not mcfg.get("coarse_to_fine") or mcfg.get("prior_affine") is not None or \
            str(mcfg.get("method", "")).lower() == "geo":
        return _find_once(src, target_fp, target_ax, cfg, cancel)
    t0 = time.perf_counter()
    ccfg = dict(cfg or {}, coarse_to_fine=False,
                crown_max_px=float(mcfg.get("coarse_crown_px", 64)),
                search_max_px=min(float(mcfg.get("search_max_px", 1600)), 640.0))
    coarse = _find_once(src, target_fp, target_ax, ccfg, cancel)
    coarse.extra["coarse_seconds"] = round(time.perf_counter() - t0, 2)
    if coarse.status != "found" or coarse.q2raw is None:
        if not coarse.extra.get("shift_kept"):          # placed by the image shift: it says so itself
            coarse.message = (coarse.message + "; " if coarse.message else "") + "coarse search only (not found)"
        coarse.seconds = time.perf_counter() - t0
        return coarse
    fr, fa, fs = (float(mcfg.get("fine_radius_m", 2.0)), float(mcfg.get("fine_angle", 2.0)),
                  float(mcfg.get("fine_scale", 0.03)))
    fcfg = dict(cfg or {}, coarse_to_fine=False, prior_affine=_src_to_target_affine(src, coarse).tolist(),
                crown_max_px=float(mcfg.get("fine_crown_px", 1024)), search_max_px=4096,
                search_radius_m=fr, search_radius_exif_m=fr, angle_range=fa, angle_range_exif=fa,
                scale_min_exif=1.0 - fs, scale_max_exif=1.0 + fs, scale_step=fs,
                dsm_keep_projection=False)
    fine = _find_once(src, target_fp, target_ax, fcfg, cancel)
    if fine.status != "found" or fine.raw_pts is None:
        coarse.message = (coarse.message + "; " if coarse.message else "") + \
            f"high-resolution refinement not confident ({fine.status}, score " \
            f"{'-' if fine.score is None else f'{fine.score:.2f}'}): the coarse match kept"
        coarse.seconds = time.perf_counter() - t0
        return coarse
    # the refined outline, reported against the coarse search's start (the DSM
    # projection / georeference): offsets, anchoring and the best-frame choice
    # keep working on it
    fine.geo_pts = coarse.geo_pts
    # view_deg too: without it _frame_rank took the refined result for the most
    # vertical view of all (its "vertical" term 0)
    for k in ("dsm", "frame_align", "pair", "frame", "ax", "ortho_shift", "neighbours", "view_deg"):
        if k in coarse.extra:
            fine.extra[k] = coarse.extra[k]
    d = np.asarray(fine.raw_pts).mean(axis=0) - np.asarray(coarse.geo_pts).mean(axis=0)
    fine.offset_px = (float(d[0]), float(d[1]))
    try:
        tg = coarse.extra.get("frame")
        g = gsd_m(tg, *np.asarray(fine.raw_pts).mean(axis=0))
        fine.offset_m = float(math.hypot(d[0] * g[0], d[1] * g[1]))
    except Exception:
        pass
    moved = float(np.linalg.norm(np.asarray(fine.raw_pts).mean(axis=0) - np.asarray(coarse.raw_pts).mean(axis=0)))
    fine.extra["coarse_score"] = coarse.score
    fine.extra["coarse_work_gsd_m"] = coarse.extra.get("work_gsd_m")
    fine.extra["coarse_seconds"] = coarse.extra.get("coarse_seconds")
    fine.message = "; ".join(x for x in (coarse.message,
                                          f"refined at high resolution (score {coarse.score:.2f} -> {fine.score:.2f}, "
                                          f"moved {moved:.0f} px)") if x)
    fine.method = coarse.method
    fine.seconds = time.perf_counter() - t0
    return fine


def _find_once(src, target_fp, target_ax=None, cfg=None, cancel=None):
    """Locate the source crown in one target image. Never raises: problems come
    back as a Result status.

    Matching happens on a WORK grid: the source grid, made coarser when the
    target is coarser (both images then meet at the coarser resolution -- an
    orthomosaic is never upsampled to a 2 cm raw frame, a raw frame is reduced to
    the mosaic's 15 cm). The target is read (COG: from the overview level
    nearest that resolution) and resampled into the work grid through the geo
    prior, so only a residual shift + rotation (+ scale, for EXIF frames) is
    left to the registration."""
    cfg = _source_reg_cfg(src, cfg)
    t0 = time.perf_counter()
    cfg = merged_cfg(cfg)
    method = str(cfg.get("method", "exhaustive")).lower()
    res = Result(target_fp=target_fp, status="error", method=method)
    try:
        target_ax = target_ax or {}
        frames = frames_of(cfg)
        set_dsm_hint(cfg)
        tg = frame_for(target_fp, ax=target_ax)
        if tg is None:
            res.status, res.message = "no_georef", "cannot read this image"
            return res
        kind = pair_kind(src.geo, tg)
        if kind is None and cfg.get("prior_affine") is not None:
            kind = "pixel"               # one of them has no place in the world, but where to look is given
        res.extra["pair"] = kind
        if kind is None:
            res.status = "no_georef"
            res.message = ("the source is located but this image is not" if src.geo.located
                           else "this image is located but the source is not")
            return res
        if (src.geo.crs is None) != (tg.crs is None) and kind != "pixel":
            logging.warning("[canopy_finder] CRS unknown on one side (%s / %s): assumed equal",
                            src.geo.epsg, tg.epsg)
        r0, c0, r1, c1 = src.bbox
        ch, cw = r1 - r0, c1 - c0
        if kind == "pixel":
            Rsrc = float(cfg.get("search_radius_pct", 15.0)) / 100.0 * max(src.geo.raw_w, src.geo.raw_h)
            AR, SR = float(cfg.get("angle_range_pixel", 2.0)), None
        elif kind == "exif":
            Rsrc = float(cfg.get("search_radius_exif_m", 40.0)) / max(1e-6, min(src.gsd))
            AR = float(cfg.get("angle_range_exif", 20.0))
            # a frame with no heading at all: the whole circle. One whose heading
            # is its GPS track ("no heading in EXIF (GPS track used)": a Phase One
            # P5 -- aircraft crab of ~10 deg) keeps +-angle_range_exif around
            # it, so StackReg runs: the whole circle was 15 scales x 360 deg of
            # exhaustive search, 450 s for one crown
            for note in (src.geo.note or "", tg.note or ""):
                if "no heading" in note and "GPS track used" not in note:
                    AR = 180.0
            SR = (float(cfg.get("scale_min_exif", 0.7)), float(cfg.get("scale_max_exif", 1.4)))
        else:
            Rsrc = float(cfg.get("search_radius_m", 15.0)) / max(1e-6, min(src.gsd))
            AR, SR = float(cfg.get("angle_range", 5.0)), None
        for note in (src.geo.note, tg.note):
            if note and kind == "exif":
                res.message = (res.message + "; " if res.message else "") + note
        prior = cfg.get("prior_affine")
        if prior is not None:
            # A known map source frame -> target frame (viewer alignment's
            # current fit): the search starts there instead of the georeference
            A0 = np.asarray(prior, np.float64).reshape(2, 3)
            geo_pts = src.raw_pts @ A0[:, :2].T + A0[:, 2]
        else:
            dp = None
            if cfg.get("dsm") and kind == "exif":
                # a raw frame on either side and a DSM: the crown is projected through
                # the camera onto the surface (relief displacement, gimbal tilt) instead
                # of the flat footprint (canopie/dsm_geometry.py)
                from . import dsm_geometry as DG
                dcfg = cfg
                if tg.kind == "exif" and src.geo.kind == "geotiff":
                    # Before the frame's pixels are read (a Phase One frame: 55 MB
                    # streamed from a cloud drive, the slowest step of a search): by
                    # its GPS and attitude alone, is the crown anywhere near this
                    # frame? Further outside than any GPS error seen (2 x the
                    # alignment margin, 50 m), the frame is skipped unread.
                    try:
                        dp0 = DG.dsm_prior(src.geo, tg, src.raw_pts, cfg)
                        if dp0 is not None:
                            q0 = np.asarray(dp0[1], np.float64)
                            gx, gy = gsd_m(tg, tg.raw_w / 2.0, tg.raw_h / 2.0)
                            out_m = max(float((-q0[:, 0]).min() * gx), float((q0[:, 0] - tg.raw_w).min() * gx),
                                        float((-q0[:, 1]).min() * gy), float((q0[:, 1] - tg.raw_h).min() * gy))
                            if out_m > 2.0 * float(cfg.get("frame_align_margin_m", 25.0)):
                                res.geo_pts = q0
                                res.extra["skipped_unread"] = True
                                res.status = "outside_footprint"
                                res.message = (f"the crown is {out_m:.0f} m outside this frame by its GPS "
                                               f"(frame not read)")
                                return res
                    except Exception:
                        pass
                if cfg.get("frame_align"):
                    # the raw frame's GPS error measured by registering the whole
                    # frame on the orthomosaic of this pair (dsm_geometry.frame_correction)
                    fr = (src.fp if src.geo.kind == "exif" and tg.kind == "geotiff" else
                          target_fp if tg.kind == "exif" and src.geo.kind == "geotiff" else None)
                    if fr is not None:
                        mo = target_fp if fr == src.fp else src.fp
                        dcfg, fnote = DG.frame_shift_cfg(cfg, fr, mo)
                        if fnote:
                            res.extra["frame_align"] = fnote
                            res.message = (res.message + "; " if res.message else "") + fnote
                        if cfg.get("flight_keep"):
                            # for the flight pass (a crown none of whose frames aligned):
                            # this frame's alignment and its 0.5 m picture, so that no
                            # frame is read again there (a few tens of KB)
                            try:
                                keep = DG.flight_keep(cfg, fr, mo)
                                if keep:
                                    res.extra["flight_keep"] = keep
                            except Exception:
                                logging.debug("[canopy_finder] flight_keep failed", exc_info=True)
                dp = DG.dsm_prior(src.geo, tg, src.raw_pts, dcfg)
                if dp is not None and tg.kind == "exif":
                    # how obliquely this frame sees the crown (camera tilt and roll
                    # included): the best-frame choice prefers the most vertical view
                    try:
                        res.extra["view_deg"] = DG.view_angle(
                            tg, dp[1], DG.open_dsm(cfg["dsm"], cfg.get("dsm_surface_offset") or 0.0), dcfg)
                    except Exception:
                        pass
            if dp is not None:
                A0, geo_pts, dnote = dp
                res.extra["dsm"] = dnote
                res.message = (res.message + "; " if res.message else "") + dnote
                if kind == "exif":
                    AR, SR, Rsrc, tight = _dsm_search(cfg, AR, SR, Rsrc, min(src.gsd),
                                                      [p for p, gg in ((src.fp, src.geo), (target_fp, tg))
                                                       if gg.kind == "exif"],
                                                      bool(res.extra.get("frame_align", "").startswith("frame aligned")))
                    if tight:
                        res.extra["dsm_search"] = tight
                        res.message += "; search narrowed by the DSM camera: " + tight
            else:
                A0 = local_affine(src.geo, tg, c0 - Rsrc, r0 - Rsrc, c1 + Rsrc, r1 + Rsrc)
                geo_pts = map_px(src.geo, tg, src.raw_pts)
                if cfg.get("dsm") and kind == "exif":
                    res.message = (res.message + "; " if res.message else "") + "DSM not used here (flat model)"
                if kind == "geotiff" and cfg.get("ortho_shift"):
                    sh = _ortho_shift(src, tg, target_fp, geo_pts, cfg)
                    res.extra["ortho_shift"] = sh
                    ns = None
                    if not sh.get("ok") and cfg.get("neighbour_shifts"):
                        ll = crown_latlon(src.geo, np.asarray(src.raw_pts, np.float64).mean(axis=0))
                        ns = neighbour_shift(ll[0], ll[1], cfg.get("neighbour_shifts")) if ll is not None else None
                    if sh.get("ok"):
                        A0 = A0.copy()
                        A0[:, 2] += sh["px"]
                        geo_pts = geo_pts + np.asarray(sh["px"], np.float64)
                        Rsrc = min(Rsrc, float(cfg.get("ortho_shift_radius_m", 5.0)) / max(1e-6, min(src.gsd)))
                        res.extra["shift_base"] = "the image shift"
                        note = (f"image shift {math.hypot(sh['dE'], sh['dN']):.1f} m: searched within "
                                f"{float(cfg.get('ortho_shift_radius_m', 5.0)):g} m of it")
                    elif ns is not None:
                        px = _shift_px(tg, geo_pts, ns["dE"], ns["dN"])
                        A0 = A0.copy()
                        A0[:, 2] += px
                        geo_pts = geo_pts + np.asarray(px, np.float64)
                        Rsrc = min(Rsrc, float(cfg.get("ortho_shift_radius_m", 5.0)) / max(1e-6, min(src.gsd)))
                        sh["neighbours"] = dict(ns, px=px)
                        res.extra["shift_base"] = "the neighbouring crowns' shift"
                        note = (f"image shift not measured ({sh.get('why') or 'no agreement'}): the shift of "
                                f"{ns['n']} neighbouring crowns used ({math.hypot(ns['dE'], ns['dN']):.1f} m), "
                                f"searched within {float(cfg.get('ortho_shift_radius_m', 5.0)):g} m of it")
                    else:
                        note = f"image shift not measured ({sh.get('why') or 'no agreement'})"
                        nb = _neighbour_prior(src, tg, cfg.get("neighbour_records"))
                        if nb is not None:
                            A0 = nb["A"]
                            geo_pts = src.raw_pts @ A0[:, :2].T + A0[:, 2]
                            Rsrc = min(Rsrc, float(cfg.get("ortho_shift_radius_m", 5.0)) / max(1e-6, min(src.gsd)))
                            res.extra["neighbours"] = {"used": nb["used"], "given": nb["given"]}
                            note += (f": placed by {nb['used']} other crowns, searched within "
                                     f"{float(cfg.get('ortho_shift_radius_m', 5.0)):g} m")
                        else:
                            note += ": free search"
                    res.message = (res.message + "; " if res.message else "") + note
        res.geo_pts = geo_pts
        res.extra["ax"], res.extra["frame"] = target_ax, tg
        gcx, gcy = geo_pts.mean(axis=0)
        if not (0 <= gcx <= tg.raw_w and 0 <= gcy <= tg.raw_h):
            b = tg.base
            bx, by = map_px(src.geo, b, [src.raw_pts.mean(axis=0)])[0] if b is not None else (-1, -1)
            if b is not None and 0 <= bx <= b.raw_w and 0 <= by <= b.raw_h:
                res.status, res.message = "outside_frame", "in the file, but outside this image's crop (.ax)"
            else:
                res.status, res.message = "outside_footprint", "the crown is outside this image"
            return res

        # ---- the work grid ----
        f = math.sqrt(abs(np.linalg.det(A0[:, :2])))           # target px per source px
        s = max(1.0, 1.0 / max(f, 1e-9))                        # source px per work px
        # two fine images (raw <-> raw, ~2.6 cm) searched +-40 m made a 4500 px search
        # image matched at full detail for every scale (5 min / frame): cap the search
        # image, but keep >= ~24 work px across the crown
        crown_src = float(np.ptp(src.raw_pts, axis=0).max())
        cap = (max(cw, ch) + 2.0 * Rsrc) / float(cfg.get("search_max_px", 1600))
        # the crown square itself at most work_max_px across: registration cost
        # grows with its area (a 26 m crown square at 3.9 cm was ~1,200 px,
        # 0.4 s per StackReg run x ~35 runs); 640 px still gives ~8 cm pixels
        cap = max(cap, max(cw, ch) / float(cfg.get("crown_max_px", 640) or 1e9))
        s = max(s, min(cap, crown_src / 24.0))
        cw_w, ch_w = max(8, int(round(cw / s))), max(8, int(round(ch / s)))
        sxw, syw = cw / float(cw_w), ch / float(ch_w)
        q_pts = (src.raw_pts - (c0, r0)) / (sxw, syw)            # crown in work-crop coords
        if s > 1.0 + 1e-6 or src.crop_u8.shape[:2] != (ch_w, cw_w):
            crop_w = cv2.resize(src.crop_u8, (cw_w, ch_w), interpolation=cv2.INTER_AREA)
            if crop_w.ndim == 2:
                crop_w = crop_w[:, :, None]
            valid_w = cv2.resize(src.crop_valid.astype(np.float32), (cw_w, ch_w),
                                 interpolation=cv2.INTER_AREA) > 0.999
            cmask_w = build_canopy_mask(q_pts, (0, 0, ch_w, cw_w))
        else:
            crop_w, valid_w, cmask_w = src.crop_u8, src.crop_valid, src.cmask
        crown_px = float(np.ptp(q_pts, axis=0).max())
        res.extra["work_gsd_m"] = float(min(src.gsd)) * s if kind != "pixel" else None
        res.extra["crown_work_px"] = crown_px
        if crown_px < float(cfg.get("min_crown_px", 12)):
            res.message = (res.message + "; " if res.message else "") + \
                f"the crown is only {crown_px:.0f} px at this resolution"
        Dg = np.diag([sxw, syw])
        Rw = int(math.ceil(Rsrc / s))
        o = np.array([c0 - Rw * sxw, r0 - Rw * syw], np.float64)   # source raw of work u = 0
        SW, SH = cw_w + 2 * Rw, ch_w + 2 * Rw
        centre = src.raw_pts.mean(axis=0)

        if method == "geo":
            raw_t = geo_pts
            q2raw = np.empty((2, 3))
            q2raw[:, :2] = A0[:, :2] @ Dg
            q2raw[:, 2] = A0[:, :2] @ np.array([c0, r0], np.float64) + A0[:, 2]
            info = {"angle": 0.0, "score": None, "ncc_window": None, "ncc_mask": None}
            status = "geo"
        else:
            sigmas = [1.0]
            if SR is not None:
                step = max(0.01, float(cfg.get("scale_step", 0.05)))
                lo, hi = min(SR), max(SR)
                ks = range(int(math.floor((lo - 1.0) / step + 1e-9)), int(math.ceil((hi - 1.0) / step - 1e-9)) + 1)
                sigmas = sorted({round(1.0 + k * step, 6) for k in ks if lo - 1e-9 <= 1.0 + k * step <= hi + 1e-9}
                                | {1.0}, key=lambda v: abs(v - 1.0))
            # one target window covering every scale tried
            corners_u = np.array([[0, 0], [SW, 0], [SW, SH], [0, SH]], np.float64)
            corners_raw = corners_u @ Dg.T + o
            tcs = []
            for sg in (min(sigmas), max(sigmas)):
                Asg = _affine_scaled(A0, sg, centre)
                tcs.append(corners_raw @ Asg[:, :2].T + Asg[:, 2])
            tc = np.vstack(tcs)
            wx0, wy0 = np.floor(tc.min(axis=0)) - 2
            wx1, wy1 = np.ceil(tc.max(axis=0)) + 2
            tb = target_bands(target_fp, src.bands)
            f_t = f * s                                          # target px per work px (>= ~1)
            win, wvalid, (fx, fy), (ox, oy) = frames.read(target_fp, target_ax, wx0, wy0, wx1, wy1, tb,
                                                          factor=f_t if f_t > 1.5 else 1.0,
                                                          zero_is_nodata=cfg.get("zero_is_nodata", True))
            k = f_t / fx
            if k > 1.25 and win.shape[0] > 2 and win.shape[1] > 2:
                nw_, nh_ = max(2, int(round(win.shape[1] / k))), max(2, int(round(win.shape[0] / k)))
                kx, ky = win.shape[1] / float(nw_), win.shape[0] / float(nh_)
                win = np.stack([cv2.resize(win[:, :, b].astype(np.float32), (nw_, nh_),
                                           interpolation=cv2.INTER_AREA) for b in range(win.shape[2])], axis=2)
                wvalid = cv2.resize(wvalid.astype(np.float32), (nw_, nh_), interpolation=cv2.INTER_AREA) > 0.999
                fx, fy = fx * kx, fy * ky
            Fi = np.diag([1.0 / fx, 1.0 / fy])
            flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
            # StackReg converges from a small rotation only: with no heading, search the circle
            use_sr = method == "stackreg" and AR <= 45.0
            if method == "stackreg" and not use_sr:
                res.message = (res.message + "; " if res.message else "") + \
                    "heading unknown: exhaustive rotation search used"
            engine = stackreg_align if use_sr else exhaustive_align
            ecfg = dict(cfg, angle_range=AR)
            best = None
            # Coarse to fine over the scales: every other scale first, then the
            # neighbours of the best (15 scales -> ~9 registrations; each one is
            # 7 start angles' worth of StackReg at scale 1)
            step_sc = max(0.01, float(cfg.get("scale_step", 0.05)))
            queue = list(sigmas)
            if len(sigmas) > 5 and cfg.get("scale_coarse_to_fine", True):
                queue = [sg for sg in sigmas if abs(round((sg - 1.0) / step_sc)) % 2 == 0]
            tried = set()
            refined = False
            while True:
                if not queue:
                    if refined or best is None:
                        break
                    refined = True              # the coarse pass is done: its best's neighbours
                    queue = [v for v in sigmas if abs(v - best[1]) <= step_sc + 1e-9 and v not in tried]
                    if not queue:
                        break
                sg = queue.pop(0)
                if sg in tried:
                    continue
                tried.add(sg)
                if cancel is not None and cancel():
                    raise _Cancelled()
                Asg = _affine_scaled(A0, sg, centre)
                # work u -> window px:  Fi (Asg (Dg u + o) - win origin)
                Aw = np.empty((2, 3))
                Aw[:, :2] = Fi @ Asg[:, :2] @ Dg
                Aw[:, 2] = Fi @ (Asg[:, :2] @ o + Asg[:, 2] - (ox, oy))
                T = np.stack([cv2.warpAffine(win[:, :, b].astype(np.float32), Aw, (SW, SH), flags=flags,
                                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                              for b in range(win.shape[2])], axis=2)
                Treal = cv2.warpAffine(wvalid.astype(np.float32), Aw, (SW, SH), flags=flags,
                                       borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0.999
                if not Treal.any():
                    continue
                if sg == 1.0 and kind == "geotiff":
                    # a mosaic with no data where the crown projects (its edge, a
                    # gap): not in this image. The engines otherwise reported a
                    # meaningless -1 (StackReg) or "found" a patch tens of metres
                    # away (exhaustive) -- and that outline was saved.
                    under = Treal[Rw:Rw + ch_w, Rw:Rw + cw_w]
                    cm = cmask_w[:under.shape[0], :under.shape[1]]
                    if cm.any() and float(under[cm].mean()) < CROWN_DATA_MIN:
                        res.status = "outside_footprint"
                        res.message = (f"no data under the crown in this image ({100 * float(under[cm].mean()):.0f} % "
                                       f"valid: mosaic edge or gap)")
                        return res
                T8 = to_uint8(T, Treal)
                src_u8 = crop_w
                if src_u8.shape[2] != T8.shape[2]:
                    kk = min(src_u8.shape[2], T8.shape[2])
                    src_u8, T8 = src_u8[:, :, :kk], T8[:, :, :kk]
                src_plain = src_u8
                if cfg.get("hist_match_source", False) and Treal.any() and valid_w.any():
                    # the source crop's colours matched to this target window,
                    # per band, BEFORE registration (the notebook did; here it
                    # was only in the score afterwards): two cameras / dates
                    # differ non-linearly per band, which neither StackReg nor
                    # the NCC search absorbs
                    try:
                        # the reference is the target where the crown is expected
                        # (the crown square at the window's centre), not the whole
                        # search window: its other content skewed the match
                        Tc = T8[Rw:Rw + ch_w, Rw:Rw + cw_w]
                        Rc = Treal[Rw:Rw + ch_w, Rw:Rw + cw_w]
                        if Rc.sum() < 0.25 * Rc.size:
                            Tc, Rc = T8, Treal
                        src_u8 = hist_match_cdf(np.ascontiguousarray(src_u8), np.ascontiguousarray(Tc),
                                                valid_w, Rc)
                    except Exception as e:
                        logging.debug("[canopy_finder] histogram matching skipped: %s", e)
                try:
                    q2t, inf = engine(np.ascontiguousarray(src_u8), valid_w, np.ascontiguousarray(T8),
                                      Treal, cmask_w, ecfg, cancel)
                except RuntimeError:
                    continue
                if src_u8 is not src_plain:
                    # registered on the matched colours, SCORED on the source as it
                    # is: a matched source differs per target window (per scale),
                    # and scores against different references picked a wrong scale
                    comb, nw, nm, cf, _al = _score_pose(np.ascontiguousarray(src_plain), valid_w, T8, Treal, q2t,
                                                        cmask_w, ecfg.get("reg_band", "all"),
                                                        float(ecfg.get("ncc_mask_weight", 0.2)))
                    inf = dict(inf, score=comb, ncc_window=nw, ncc_mask=nm, canopy_frac=cf,
                               accepted=cf >= float(ecfg.get("min_canopy_frac", 0.5)))
                    src_u8 = src_plain
                if sg == 1.0 and len(sigmas) > 1 and method != "stackreg":
                    # the other scales only refine around the rotation found at scale 1
                    ecfg = dict(ecfg, angle_center=float(inf.get("angle") or 0.0),
                                angle_range=max(float(cfg.get("angle_step", 1.0)), 1.0))
                elif sg == 1.0 and len(sigmas) > 1 and use_sr:
                    # StackReg: the other scales start from 0 and from the seed
                    # that won at scale 1. Not that seed alone: at a wrong scale
                    # (a ground size 20 % off) a turned start can score best and
                    # the right scale was then never tried from 0
                    won = float(inf.get("seed_deg", 0.0))
                    ecfg = dict(ecfg, angle_seeds=[0.0] if abs(won) < 1e-9 else [0.0, won])
                key = (bool(inf.get("accepted", True)), inf.get("score") if inf.get("score") is not None else -2)
                if best is None or key > best[0]:
                    best = (key, sg, Asg, q2t, inf, T8, src_u8)
            if best is None:
                res.status, res.message = "outside_footprint", "no valid target pixels around the crown"
                return res
            _key_, sg, Asg, q2t, info, T8, src_u8 = best
            # one sign convention for both engines: the crown's rotation in the
            # target relative to the source, in the work grid (y down)
            info["angle"] = math.degrees(math.atan2(q2t[1, 0], q2t[0, 0]))
            info["scale"] = sg
            # work crop q -> search u -> source raw -> target raw:  Asg (Dg (q2t q) + o)
            q2raw = np.empty((2, 3))
            q2raw[:, :2] = Asg[:, :2] @ Dg @ q2t[:, :2]
            q2raw[:, 2] = Asg[:, :2] @ (Dg @ q2t[:, 2] + o) + Asg[:, 2]
            raw_t = q_pts @ q2raw[:, :2].T + q2raw[:, 2]
            score = info.get("score")
            status = "found" if (score is not None and score >= float(cfg.get("min_ncc", 0.3))
                                 and info.get("accepted", True)) else "low_score"
            res.extra["aligned_u8"] = cv2.warpAffine(T8, q2t, (cw_w, ch_w), flags=flags,
                                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            res.extra["source_u8"] = src_u8
            res.extra["scale"] = sg
            keep_m = float(cfg.get("ortho_shift_keep_m", 0.0) or 0.0)
            base = res.extra.get("shift_base")
            if base and keep_m > 0:
                # Two orthomosaics: the match is checked against the image shift (see
                # DEFAULTS["ortho_shift_keep_m"]); the shifted outline is kept otherwise.
                dm = raw_t.mean(axis=0) - geo_pts.mean(axis=0)
                tg_gsd = gsd_m(tg, *geo_pts.mean(axis=0))
                moved_m = float(math.hypot(dm[0] * tg_gsd[0], dm[1] * tg_gsd[1]))
                if status == "low_score" or moved_m > keep_m:
                    why = ("low score" + (f" ({score:.2f})" if score is not None else "") if status == "low_score" else
                           f"the match ({score:.2f}) lay {moved_m:.1f} m from {base}, more than {keep_m:g} m")
                    res.extra["registered_pts"] = raw_t
                    res.extra["shift_kept"] = {"moved_m": moved_m, "match_status": status, "base": base}
                    raw_t = geo_pts.copy()
                    q2raw = np.empty((2, 3))
                    q2raw[:, :2] = A0[:, :2] @ Dg
                    q2raw[:, 2] = A0[:, :2] @ np.array([c0, r0], np.float64) + A0[:, 2]
                    info = dict(info, angle=0.0)
                    q2t = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
                    status = "geo"
                    res.message = (res.message + "; " if res.message else "") + \
                        f"{why}: the outline placed by {base} alone"
            if status == "low_score" and res.extra.get("dsm") and cfg.get("dsm_keep_projection", True):
                # Registration was not confident. Between a Phase One frame of
                # Feb 2026 and the Nov 2024 orthomosaic it then moved crowns
                # 5-45 m onto other crowns, while the DSM projection was ~4 m
                # off (Barro Colorado, 2026-11-24): keep the projection. The
                # registered outline stays in extra["registered_pts"].
                res.extra["registered_pts"] = raw_t
                res.extra["dsm_kept"] = True
                dm = raw_t.mean(axis=0) - geo_pts.mean(axis=0)
                tg_gsd = gsd_m(tg, *geo_pts.mean(axis=0))
                moved_m = float(math.hypot(dm[0] * tg_gsd[0], dm[1] * tg_gsd[1]))
                raw_t = geo_pts.copy()
                q2raw = np.empty((2, 3))
                q2raw[:, :2] = A0[:, :2] @ Dg
                q2raw[:, 2] = A0[:, :2] @ np.array([c0, r0], np.float64) + A0[:, 2]
                info = dict(info, angle=0.0)
                q2t = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
                status = "geo"
                res.message = (res.message + "; " if res.message else "") + \
                    (f"low score ({score:.2f}): the DSM projection kept (registration had moved it "
                     f"{moved_m:.1f} m)" if score is not None else "the DSM projection kept")

        res.raw_pts = raw_t
        res.q2raw = q2raw
        res.extra["work_scale"] = (sxw, syw)
        qc = np.array([[0, 0], [cw_w, 0], [cw_w, ch_w], [0, ch_w]], np.float64)
        sq = qc @ q2raw[:, :2].T + q2raw[:, 2]
        res.square = (int(max(0, math.floor(sq[:, 0].min()))), int(max(0, math.floor(sq[:, 1].min()))),
                      int(min(tg.raw_w, math.ceil(sq[:, 0].max()))), int(min(tg.raw_h, math.ceil(sq[:, 1].max()))))
        d = raw_t.mean(axis=0) - geo_pts.mean(axis=0)
        res.offset_px = (float(d[0]), float(d[1]))
        tgsd = gsd_m(tg, *raw_t.mean(axis=0))
        res.offset_m = float(math.hypot(d[0] * tgsd[0], d[1] * tgsd[1])) if tg.located else 0.0
        res.angle = float(info.get("angle") or 0.0)
        res.score = info.get("score")
        res.ncc_window, res.ncc_mask = info.get("ncc_window"), info.get("ncc_mask")
        pts, ref, inside = tg.to_record(raw_t)
        res.record_points, res.image_ref_size = pts, ref
        res.status = status if inside else "outside_frame"
        if not inside:
            if _geometry_active(target_ax, tg.ref_w or tg.raw_w, tg.ref_h or tg.raw_h):
                res.message = "found, but outside this image's crop (.ax)"
            else:
                # no .ax crop: the crown simply falls outside this frame (a raw
                # frame at the edge of the k nearest)
                res.status, res.message = "outside_footprint", "the crown is outside this image"
        return res
    except _Cancelled:
        res.status, res.message = "error", "cancelled"
        return res
    except NotLocated as e:
        res.status, res.message = "no_georef", str(e)
        return res
    except Exception as e:
        logging.exception("[canopy_finder] %s failed", target_fp)
        res.status, res.message = "error", str(e)
        return res
    finally:
        res.seconds = time.perf_counter() - t0


# ════════════════════════════════════════════════════════════════════════
# Searches in worker processes
# ════════════════════════════════════════════════════════════════════════
# A search holds Python's GIL for much of its time (pystackreg's C code does not
# release it; the percentile stretch of every scale is numpy glue), so threads
# reach ~2x however many cores there are. Separate processes do not share a
# GIL. Each worker process loads only the finder modules -- not the app, not
# Qt (~0.7 s, ~60 MB) -- runs at below-normal priority with OpenCV
# single-threaded, and reads the EXIF / ground-size cache the parent saved
# (frames are located in the parent first: one measurement per flight).
def processes_available():
    """Worker processes are used when CanoPie runs from its sources. A frozen /
    Nuitka build would start its own .exe as each worker (a second app unless
    the build supports multiprocessing): it searches in threads."""
    main = sys.modules.get("__main__")
    return not (getattr(sys, "frozen", False) or "__compiled__" in globals()
                or "__compiled__" in getattr(main, "__dict__", {}))


def search_in_process_ok(frames, fp, ax):
    """A target a worker process can search: its pixels come straight from the
    file (no .ax replay that needs the open project)."""
    try:
        return frames.mode(fp, ax or {}) == "raw"
    except Exception:
        return False


def _process_boot(cache_dir):
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    pkg = __name__.rsplit(".", 1)[0]
    lines = ["import os, sys, types",
             "for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):",
             "    os.environ.setdefault(_v, '1')"]
    if os.path.isfile(os.path.join(pkg_dir, "canopy_finder.py")):
        # the package without its __init__ (which imports the whole app)
        lines += [f"if {pkg!r} not in sys.modules:",
                  f"    _p = types.ModuleType({pkg!r}); _p.__path__ = [{pkg_dir!r}]; sys.modules[{pkg!r}] = _p"]
    lines += [f"from {pkg} import canopy_finder as _cf", f"_cf._process_init({cache_dir!r})"]
    return "\n".join(lines) + "\n"


_K32 = None


def _kernel32():
    """kernel32 with HANDLE-typed calls -- a private instance: ctypes' default int
    return truncates the pseudo handles of GetCurrentProcess / GetCurrentThread
    on 64-bit, and the shared windll functions must not be retyped for others."""
    global _K32
    if _K32 is None:
        import ctypes
        from ctypes import wintypes
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.GetCurrentProcess.restype = wintypes.HANDLE
        k.GetCurrentThread.restype = wintypes.HANDLE
        k.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k.GetPriorityClass.argtypes = [wintypes.HANDLE]
        k.GetPriorityClass.restype = wintypes.DWORD
        k.SetThreadPriority.argtypes = [wintypes.HANDLE, ctypes.c_int]
        k.GetThreadPriority.argtypes = [wintypes.HANDLE]
        _K32 = k
    return _K32


def lower_priority(process=False):
    """Below-normal priority for the calling thread (or, process=True, the whole
    process) on Windows, so a long run never makes the computer sluggish."""
    if os.name != "nt":
        return False
    try:
        k = _kernel32()
        if process:
            return bool(k.SetPriorityClass(k.GetCurrentProcess(), 0x4000))    # BELOW_NORMAL_PRIORITY_CLASS
        return bool(k.SetThreadPriority(k.GetCurrentThread(), -1))            # THREAD_PRIORITY_BELOW_NORMAL
    except Exception:
        return False


def _exit_with_parent():
    """End this worker process when the application that started it is gone.
    A worker waits for its next search on a queue that never closes: after the
    application had crashed (or been killed) its workers stayed, idle, for as
    long as the computer was on (three of them, six hours after the crash of
    2026-12-19)."""
    import multiprocessing as mp
    parent = mp.parent_process()
    if parent is None:
        return False

    def watch():
        try:
            parent.join()                 # returns when the parent has ended
        except Exception:
            return
        os._exit(0)
    threading.Thread(target=watch, name="canopie-parent-watch", daemon=True).start()
    return True


def _process_init(cache_dir):
    global _FULL_BYTES
    _exit_with_parent()
    lower_priority(process=True)
    cv2.setNumThreads(1)
    from . import canopy_finder_meta as M
    M.set_shared_cache_dir(cache_dir)
    _FULL_BYTES = 384 * 1024 * 1024


def _process_search(ctx, fp, ax, cfg):
    return find_in_target(ctx, fp, ax, cfg)


def _process_pair_shift(a_fp, b_fp):
    return _pair_shift(a_fp, b_fp)


def _process_probe():
    """What a worker process looks like (tests)."""
    from . import canopy_finder_meta as M
    pri = None
    if os.name == "nt":
        try:
            pri = int(_kernel32().GetPriorityClass(_kernel32().GetCurrentProcess()))
        except Exception:
            pass
    return {"pid": os.getpid(), "qt": any(m.startswith("PyQt5") for m in sys.modules),
            "app": any(m.endswith(("project_tab", "main_window")) for m in sys.modules),
            "cv_threads": cv2.getNumThreads(), "cache": M.shared_cache_dir(), "priority": pri}


_MAIN_LOCK = threading.Lock()


@contextlib.contextmanager
def _main_not_reimported():
    """A spawned process re-imports the parent's __main__ (main.py -> the whole
    app, ~2 s and ~160 MB each); hide it while the workers start. Frozen /
    compiled builds start their workers their own way: left alone."""
    main = sys.modules.get("__main__")
    d = getattr(main, "__dict__", None)
    if d is None or getattr(sys, "frozen", False) or "__compiled__" in d:
        yield
        return
    with _MAIN_LOCK:                             # several threads submit at once
        saved = {k: d[k] for k in ("__file__", "__spec__") if k in d}
        d.pop("__file__", None)
        d["__spec__"] = None
        try:
            yield
        finally:
            d.pop("__spec__", None)
            d.update(saved)


class ProcessSearch:
    """find_in_target in `workers` processes. submit() -> Future of a Result."""

    def __init__(self, workers):
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        from . import canopy_finder_meta as M
        if not processes_available():
            raise RuntimeError("worker processes are not used in a frozen build")
        M.save()                                 # the workers read what the parent knows
        self.ex = ProcessPoolExecutor(max_workers=max(1, int(workers)), mp_context=mp.get_context("spawn"),
                                      initializer=functools.partial(exec, _process_boot(M.shared_cache_dir()), {}))

    def submit(self, fn, *args):
        with _main_not_reimported():
            return self.ex.submit(fn, *args)

    def pair_shifts(self, pairs):
        """The pair registrations of a flight-line measurement, in the workers
        (see pair_shifts_with). A pair the pool could not run is registered here
        -- a broken pool must not be cached as a failed measurement."""
        from concurrent.futures import BrokenExecutor
        futs = []
        for a, b in pairs:
            try:
                futs.append(self.submit(_process_pair_shift, a, b))
            except Exception as e:
                futs.append(e)
        out = []
        for (a, b), f in zip(pairs, futs):
            try:
                if isinstance(f, BaseException):
                    raise f
                out.append(f.result())
            except (BrokenExecutor, RuntimeError):
                try:
                    out.append(_pair_shift(a, b))
                except Exception as e:
                    out.append(e)
            except Exception as e:
                out.append(e)
        return out

    def search(self, ctx, fp, ax, cfg):
        cfg = {k: v for k, v in (cfg or {}).items() if k != "frames" and not callable(v)}
        return self.submit(_process_search, ctx, fp, ax or {}, cfg)

    def close(self, cancel=False):
        if cancel:
            for p in list((getattr(self.ex, "_processes", None) or {}).values()):
                try:
                    p.terminate()
                except Exception:
                    pass
        try:
            self.ex.shutdown(wait=not cancel, cancel_futures=cancel)
        except Exception:
            pass


# ════════════════════════════════════════════════════════════════════════
# Export
# ════════════════════════════════════════════════════════════════════════
def write_geotiff_crop(src_fp, arr, x0, y0, out_path, geo=None, alpha=False):
    """Write `arr` (h, w, C), cut at (x0, y0) of the frame `geo` (default: the
    file's own GeoTIFF frame), as a GeoTIFF (see _geo_extratags). alpha=True:
    an 8-bit RGBA array, written as RGB + an alpha band (viewers then draw it
    as a colour image with transparency, not four grey bands)."""
    import tifffile
    a = np.asarray(arr)
    if a.ndim == 2:
        a = a[:, :, None]
    photometric = "rgb" if (a.shape[2] == 3 and a.dtype == np.uint8) else "minisblack"
    data = a[:, :, 0] if a.shape[2] == 1 else a
    kw = {} if a.shape[2] == 1 else {"planarconfig": "contig"}
    if alpha and a.shape[2] == 4 and a.dtype == np.uint8:
        photometric = "rgb"
        kw["extrasamples"] = ["unassalpha"]
    tifffile.imwrite(out_path, data, photometric=photometric, compression="deflate",
                     extratags=_geo_extratags(src_fp, x0, y0, geo), **kw)
    return out_path


def _geo_extratags(src_fp, x0, y0, geo=None):
    """GeoTIFF tags of a window cut at (x0, y0) of the frame `geo`: the source's
    GeoKeys (EPSG:4326 for an EXIF-located frame) and the frame's transform
    shifted to the window -- a ModelTransformation when the .ax rotated it. A
    not-located frame gets none."""
    import tifffile
    own = georef(src_fp)
    geo = geo if geo is not None else own
    extratags = []
    if geo is not None and geo.kind == "exif":
        keys = [1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326]
        extratags.append((34735, "H", len(keys), tuple(keys), True))
    elif geo is not None and geo.kind == "geotiff" and own is not None:
        try:
            with tifffile.TiffFile(src_fp) as tif:
                tags = tif.pages[0].tags
                for code, dtype in ((34735, "H"), (34736, "d"), (34737, "s"), (42113, "s"), (42112, "s")):
                    t = tags.get(code)
                    if t is not None:
                        v = t.value
                        if code == 34737 and isinstance(v, bytes):
                            v = v.decode("ascii", "replace")
                        extratags.append((code, dtype, 0 if dtype == "s" else len(v), v, True))
        except Exception:
            # not a local TIFF (a .cogref pointer to a remote COG / ArcGIS tile
            # service): GeoKeys from its EPSG code
            if geo.epsg:
                e = int(geo.epsg)
                if _is_geographic(geo):
                    keys = [1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, e]
                else:
                    keys = [1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, e]
                extratags.append((34735, "H", len(keys), tuple(keys), True))
    if geo is not None and geo.located:
        t = geo.transform
        X0 = t[0] + x0 * t[1] + y0 * t[2]
        Y0 = t[3] + x0 * t[4] + y0 * t[5]
        if abs(t[2]) > 1e-15 or abs(t[4]) > 1e-15 or t[1] < 0 or t[5] > 0:
            M = (t[1], t[2], 0.0, X0, t[4], t[5], 0.0, Y0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
            extratags.append((34264, "d", 16, M, True))
        else:
            extratags.append((33550, "d", 3, (abs(t[1]), abs(t[5]), 0.0), True))
            extratags.append((33922, "d", 6, (0.0, 0.0, 0.0, X0, Y0, 0.0), True))
    return extratags


# ════════════════════════════════════════════════════════════════════════
# Aligned crown stack
# ════════════════════════════════════════════════════════════════════════
#: an aligned crop at a target's own resolution is capped at this many pixels
NATIVE_CROP_MAX_PX = 64_000_000


def native_scale(src, r):
    """Target pixels per source-crop pixel at the found pose (its own
    resolution relative to the source's), capped by NATIVE_CROP_MAX_PX."""
    r0, c0, r1, c1 = src.bbox
    sx, sy = r.extra.get("work_scale", (1.0, 1.0))
    A = r.q2raw[:, :2] @ np.diag([1.0 / sx, 1.0 / sy])
    f = math.sqrt(abs(np.linalg.det(A))) or 1.0
    cap = math.sqrt(NATIVE_CROP_MAX_PX / max(1.0, float((r1 - r0) * (c1 - c0))))
    return min(f, cap)


def aligned_crown(src, r, frames=None, native=False):
    """The target's crown window resampled onto the SOURCE crown window (same
    ground extent and orientation), every file band of the target, through its
    post-.ax frame. float32, NaN outside the target. The found pose maps
    source-crop pixels to target frame pixels.

    native=False: on the source crop's own pixel grid (same size: they stack).
    native=True: at the TARGET's own resolution -- the source crop's extent
    divided into pixels of the target's size, so a 2 cm raw frame matched from
    a 15 cm mosaic keeps its 2 cm (the grid is native_scale(src, r) times the
    source crop's). Returns the array (native=False) or (array, scale)."""
    frames = frames or _DEFAULT_FRAMES
    r0, c0, r1, c1 = src.bbox
    ch, cw = r1 - r0, c1 - c0
    sx, sy = r.extra.get("work_scale", (1.0, 1.0))
    M = np.empty((2, 3))
    M[:, :2] = r.q2raw[:, :2] @ np.diag([1.0 / sx, 1.0 / sy])
    M[:, 2] = r.q2raw[:, 2]
    if native:
        g = native_scale(src, r)
        ow, oh = max(1, int(round(cw * g))), max(1, int(round(ch * g)))
        Mn = np.empty((2, 3))
        Mn[:, :2] = M[:, :2] @ np.diag([cw / float(ow), ch / float(oh)])        # output px -> source px -> target
        Mn[:, 2] = M[:, 2]
        corners = np.array([[0, 0], [ow, 0], [ow, oh], [0, oh]], np.float64) @ Mn[:, :2].T + Mn[:, 2]
        x0, y0 = np.floor(corners.min(axis=0)) - 2
        x1, y1 = np.ceil(corners.max(axis=0)) + 2
        n = file_band_count(r.target_fp)
        arr, valid, (fx, fy), (ox, oy) = frames.read(r.target_fp, r.extra.get("ax") or {}, x0, y0, x1, y1,
                                                     list(range(n)), factor=1.0, zero_is_nodata=False)
        arr = arr.astype(np.float32)
        Mw = np.empty((2, 3))
        Fi = np.diag([1.0 / fx, 1.0 / fy])
        Mw[:, :2] = Fi @ Mn[:, :2]
        Mw[:, 2] = Fi @ (Mn[:, 2] - (ox, oy))
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        out = np.stack([cv2.warpAffine(arr[:, :, b], Mw, (ow, oh), flags=flags, borderMode=cv2.BORDER_CONSTANT,
                                       borderValue=0) for b in range(arr.shape[2])], axis=2)
        ok = cv2.warpAffine(valid.astype(np.float32), Mw, (ow, oh), flags=flags, borderMode=cv2.BORDER_CONSTANT,
                            borderValue=0) > 0.999
        out[~ok] = np.nan
        return out, (ow / float(cw), oh / float(ch))
    corners = np.array([[0, 0], [cw, 0], [cw, ch], [0, ch]], np.float64) @ M[:, :2].T + M[:, 2]
    x0, y0 = np.floor(corners.min(axis=0)) - 2
    x1, y1 = np.ceil(corners.max(axis=0)) + 2
    f = math.sqrt(abs(np.linalg.det(M[:, :2])))                # target px per source px
    n = file_band_count(r.target_fp)
    arr, valid, (fx, fy), (ox, oy) = frames.read(r.target_fp, r.extra.get("ax") or {}, x0, y0, x1, y1,
                                                 list(range(n)), factor=f if f > 1.5 else 1.0,
                                                 zero_is_nodata=False)
    arr = arr.astype(np.float32)
    k = f / fx
    if k > 1.25 and arr.shape[0] > 2 and arr.shape[1] > 2:          # area-reduce a much finer target first
        nw_, nh_ = max(2, int(round(arr.shape[1] / k))), max(2, int(round(arr.shape[0] / k)))
        kx, ky = arr.shape[1] / float(nw_), arr.shape[0] / float(nh_)
        arr = np.stack([cv2.resize(arr[:, :, b], (nw_, nh_), interpolation=cv2.INTER_AREA)
                        for b in range(arr.shape[2])], axis=2)
        valid = cv2.resize(valid.astype(np.float32), (nw_, nh_), interpolation=cv2.INTER_AREA) > 0.999
        fx, fy = fx * kx, fy * ky
    Mw = np.empty((2, 3))
    Fi = np.diag([1.0 / fx, 1.0 / fy])
    Mw[:, :2] = Fi @ M[:, :2]
    Mw[:, 2] = Fi @ (M[:, 2] - (ox, oy))
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    out = np.stack([cv2.warpAffine(arr[:, :, b], Mw, (cw, ch), flags=flags, borderMode=cv2.BORDER_CONSTANT,
                                   borderValue=0) for b in range(arr.shape[2])], axis=2)
    ok = cv2.warpAffine(valid.astype(np.float32), Mw, (cw, ch), flags=flags, borderMode=cv2.BORDER_CONSTANT,
                        borderValue=0) > 0.999
    out[~ok] = np.nan
    return out


def _date_of(path):
    import re
    m = re.search(r"(20\d{2})[-_]?(\d{2})[-_]?(\d{2})", os.path.basename(path))
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else ""


EXPORT_FORMATS = {"tif": "GeoTIFF (all bands)", "jpg": "JPEG (compressed)"}
_META_NAME = "{group}_metadata.csv"


def _safe(name):
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(name)).strip("_") or "crown"


def _jpeg_u8(arr, bands, keep_u8):
    """(h, w, 1 or 3) uint8 of the shown bands for a JPEG: 8-bit data as it is,
    anything else stretched (0.5-99.5 %) over its valid pixels; outside = 0."""
    a = np.asarray(arr)
    b = [k for k in bands if k < a.shape[2]] or [0]
    a = a[:, :, b[:3]]
    valid = np.isfinite(a).all(axis=2) if np.issubdtype(a.dtype, np.floating) else np.ones(a.shape[:2], bool)
    if keep_u8:
        out = np.where(valid[:, :, None], np.nan_to_num(a), 0)
        out = np.clip(out, 0, 255).astype(np.uint8)
    else:
        out = to_uint8(np.nan_to_num(a.astype(np.float32)), valid)
        out[~valid] = 0
    if out.shape[2] == 2:
        out = out[:, :, :1]
    return out


def _crop_geo(src, scale=(1.0, 1.0)):
    """(GeoRef of a crop over the source crown window with pixels `scale`
    times finer than the source's, GDAL geotransform) -- the crop's own grid."""
    import dataclasses
    r0, c0, r1, c1 = src.bbox
    geo = src.geo
    if geo is None or not geo.located:
        return None, ("",) * 6
    t = geo.transform
    kx, ky = scale
    gt = (t[0] + c0 * t[1] + r0 * t[2], t[1] / kx, t[2] / ky, t[3] + c0 * t[4] + r0 * t[5], t[4] / kx, t[5] / ky)
    g = dataclasses.replace(geo, transform=gt, raw_w=int(round((c1 - c0) * kx)), raw_h=int(round((r1 - r0) * ky)),
                            base=None)
    return g, gt


def _write_crop(src, arr, path, fmt, keep_u8, scale=(1.0, 1.0), bands=None):
    """One crop over the source crown window, at `scale` x the source crop's
    resolution: a GeoTIFF with that grid's georeference (all bands), or a JPEG
    of the shown bands -- `bands` (of the image the crop is from), by default
    the source's."""
    r0, c0, _r1, _c1 = src.bbox
    if fmt == "jpg":
        q = _jpeg_u8(arr, src.bands if bands is None else bands, keep_u8)
        img = q[:, :, 0] if q.shape[2] == 1 else cv2.cvtColor(q, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise ValueError(f"cannot encode {os.path.basename(path)}")
        buf.tofile(path)
        return path
    if tuple(scale) != (1.0, 1.0):
        g, _gt = _crop_geo(src, scale)
        return write_geotiff_crop(src.fp, arr, 0, 0, path, geo=g)
    return write_geotiff_crop(src.fp, arr, c0, r0, path, geo=src.geo)


def _previous_export(meta_path):
    """Files listed by an earlier export's metadata CSV (they are ours), plus
    the project files the export writes beside them."""
    import csv
    out = ["project.json"]
    try:
        with open(meta_path, encoding="utf-8", newline="") as f:
            out += [v for row in csv.DictReader(f) for v in (row.get("file"), row.get("polygon_json")) if v]
    except Exception:
        pass
    return out


def _write_polygon_json(path, crown, shape_type, crop_pts, crop_wh, properties):
    """The crown on one exported crop as a CanoPie polygon record -- the same
    format as a project's polygons/<group>_<image>_polygons.json -- in that
    crop's own pixels, so the exported folder opens in CanoPie with the crown
    drawn on every crop. `properties` (CanoPie's per-polygon properties) keep
    the match and the polygon in the ORIGINAL image's frame."""
    import json
    rec = {"name": crown, "type": shape_type or "polygon", "coord_space": "image", "root": "1",
           "points": [[round(float(x), 3), round(float(y), 3)] for x, y in crop_pts],
           "image_ref_size": {"w": int(crop_wh[0]), "h": int(crop_wh[1])},
           "properties": properties}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    return path, rec


IMAGE_COORDS_DIR = "image_coordinates"


def _crs_wkt_of(geo):
    """The .prj WKT of a located frame (its own WKT, else from its EPSG)."""
    if geo is None or not geo.located:
        return None
    if geo.crs_wkt:
        return geo.crs_wkt
    if geo.epsg:
        try:
            from .shapefile_io import wkt_for_epsg
            return wkt_for_epsg(int(geo.epsg))
        except Exception:
            return None
    return None


def export_image_coordinates(src, results, folder):
    """The crown on each WHOLE image it was matched in, plus the source, in
    that image's own coordinates, so it can be imported onto the original
    image (an orthomosaic) rather than onto an exported crop:

      <crown>_<image>_polygons.json  CanoPie polygon record in the image's
                                      full-frame pixels (its post-.ax frame in
                                      units of the raw size, like a project's
                                      polygons/ sidecars)
      <crown>_<image>.shp (+ .dbf .shx .prj)
                                      the crown in the image's map CRS (located
                                      images only: a GeoTIFF's own CRS, an EXIF
                                      frame's WGS 84)

    The match's raw points are used (they follow outlines dragged in the
    browser). Returns the written paths."""
    import json
    from .shapefile_io import write_shapefile
    os.makedirs(folder, exist_ok=True)
    written = []
    entries = [("source", src.fp, src.geo, src.raw_pts,
                {"status": "source"})]
    for r in results:
        if not r.has_polygon:
            continue
        tg = r.extra.get("frame") or frame_for(r.target_fp, ax=r.extra.get("ax") or {})
        entries.append(("target", r.target_fp, tg, r.raw_pts,
                        {"status": r.status,
                         "score": None if r.score is None else round(float(r.score), 4),
                         "offset_m": round(float(r.offset_m), 3) if r.offset_m is not None else None,
                         "rotation_deg": round(float(r.angle), 3) if r.angle is not None else None,
                         "method": r.method}))
    crown = src.group or "crown"
    for role, fp, geo, pts, info in entries:
        if geo is None or pts is None:
            continue
        stem = os.path.splitext(os.path.basename(fp))[0]
        e = np.asarray(pts, np.float64).reshape(-1, 2)
        rec_pts, ref, _inside = geo.to_record(e)
        props = dict({"role": role, "image": fp, "source_image": src.fp}, **info)
        rec = {"name": crown, "type": src.shape_type or "polygon", "coord_space": "image", "root": "1",
               "points": [[round(float(x), 3), round(float(y), 3)] for x, y in rec_pts],
               "image_ref_size": ref, "properties": props}
        jp = os.path.join(folder, f"{_safe(crown)}_{_safe(stem)}_polygons.json")
        with open(jp, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1)
        written.append(jp)
        if not geo.located:
            continue                    # no map coordinates for an image that is not located
        world = geo.px_to_world(e)
        ring = [(float(x), float(y)) for x, y in world]
        if ring and ring[0] != ring[-1]:
            ring.append(ring[0])
        fprops = {"crown": str(crown), "role": role, "image": os.path.basename(fp),
                  "status": str(info.get("status") or ""),
                  "score": "" if info.get("score") is None else info["score"],
                  "offset_m": "" if info.get("offset_m") is None else info["offset_m"],
                  "rot_deg": "" if info.get("rotation_deg") is None else info["rotation_deg"],
                  "method": str(info.get("method") or "")}
        stem_out = os.path.join(folder, f"{_safe(crown)}_{_safe(stem)}")
        is_point = (src.shape_type == "point") or len(ring) < 3
        write_shapefile([{"geometry": ring[:1] if is_point else ring, "properties": fprops}], stem_out,
                        crs_wkt=_crs_wkt_of(geo), shape_type=1 if is_point else 5)
        for ext in (".shp", ".shx", ".dbf", ".prj"):
            if os.path.exists(stem_out + ext):
                written.append(stem_out + ext)
    return written


def export_crowns(src, results, out_dir, fmt="tif", frames=None, saved=None, bands_of=None):
    """The crown of `src` in every image it was found in, as crops ALIGNED on
    the source crown crop -- same ground extent and orientation -- each at its
    own image's resolution (a finer target gives a larger crop: nothing is
    downsampled), into <out_dir>/<crown>_<source>/:

      <crown>_00_SOURCE_<image>.<tif|jpg>   the source crop
      <crown>_01_<image>.<tif|jpg> ...      each target, by date then name
      polygons/<crown>_<crop>_polygons.json the crown on each crop (CanoPie format)
      project.json                          a CanoPie project: File > Load Project
      <crown>_metadata.csv                  one row per image
      image_coordinates/                    the crown on each WHOLE image (source and
                                            matches): CanoPie polygon JSON in the image's
                                            pixels and a shapefile in its map CRS, to
                                            import onto the original orthomosaic

    fmt "tif": GeoTIFF, every band, georeferenced on the crop's own grid (the
    targets are float32, NaN outside the image); "jpg": the shown bands,
    compressed (8-bit data as it is, else stretched per image). The metadata
    holds each crop's size, pixel size and geotransform, so JPEGs are located
    too, and the polygon JSON holds the crown in each crop's pixels.
    `results`: the Results to write (the caller leaves rejected ones out);
    `saved`: optional {target path: saved state} for the metadata. Files of an
    earlier export of this crown into the same folder are replaced. Returns
    (folder, written paths)."""
    import csv
    fmt = "jpg" if str(fmt).lower() in ("jpg", "jpeg") else "tif"
    frames = frames or _DEFAULT_FRAMES
    group = _safe(src.group or "crown")
    sstem = os.path.splitext(os.path.basename(src.fp))[0]
    d = os.path.join(out_dir, f"{group}_{_safe(sstem)}")
    os.makedirs(d, exist_ok=True)
    meta_path = os.path.join(d, _META_NAME.format(group=group))
    for name in _previous_export(meta_path):
        p = os.path.normpath(os.path.join(d, name))
        if os.path.dirname(os.path.relpath(p, d)) not in ("", "polygons", IMAGE_COORDS_DIR):
            continue                                   # only what an export writes
        if os.path.isfile(p):
            try:
                os.remove(p)
            except OSError as e:
                logging.warning("[canopy_finder] could not replace %s: %s", p, e)
    r0, c0, r1, c1 = src.bbox
    n = file_band_count(src.fp)
    s_arr, s_valid, _f, _o = frames.read(src.fp, src.ax or {}, c0, r0, c1, r1, list(range(n)), zero_is_nodata=False)
    keep_u8 = np.asarray(s_arr).dtype == np.uint8
    geo = src.geo

    def grid(scale, shape):
        _g, gt = _crop_geo(src, scale)
        return {"width": int(shape[1]), "height": int(shape[0]),
                "pixel_size_m": round(float(min(src.gsd)) / max(scale), 6) if src.gsd and geo.located else "",
                "gt0_x": gt[0], "gt1_dx": gt[1], "gt2_rx": gt[2], "gt3_y": gt[3], "gt4_ry": gt[4], "gt5_dy": gt[5]}
    common = {"crown": src.group, "source_image": src.fp,
              "epsg": (geo.epsg or "") if geo is not None and geo.located else ""}
    ext = ".jpg" if fmt == "jpg" else ".tif"
    rows, written = [], []
    name = f"{group}_00_SOURCE_{_safe(sstem)}{ext}"
    written.append(_write_crop(src, s_arr, os.path.join(d, name), fmt, keep_u8))
    crop_pts = np.asarray(src.raw_pts, np.float64) - (c0, r0)           # in source-crop pixels
    s_pts, s_ref, _in = geo.to_record(src.raw_pts)
    pdir = os.path.join(d, "polygons")
    os.makedirs(pdir, exist_ok=True)
    project_polys, crop_files = {}, []

    def polygon_file(crop_name, pts, wh, props):
        stem = os.path.splitext(crop_name)[0]
        rel = f"polygons/{src.group}_{stem}_polygons.json"
        pth, rec = _write_polygon_json(os.path.join(d, rel), src.group, src.shape_type, pts, wh, props)
        written.append(pth)
        crop_fp = os.path.join(d, crop_name).replace("\\", "/")
        project_polys[crop_fp] = rec
        crop_files.append(crop_fp)
        return rel
    jname = polygon_file(name, crop_pts, (np.asarray(s_arr).shape[1], np.asarray(s_arr).shape[0]),
                         {"role": "source", "image": src.fp, "image_points": [list(p) for p in s_pts],
                          "image_ref_size": s_ref})
    cm = build_canopy_mask(src.raw_pts, src.bbox)        # src.cmask may be on a reduced crop
    rows.append(dict(common, **grid((1.0, 1.0), np.asarray(s_arr).shape), file=name, polygon_json=jname,
                     role="source", image=os.path.basename(src.fp), image_path=src.fp,
                     date=_date_of(src.fp), status="source", score="", offset_m="", rotation_deg="", scale="",
                     method="", saved="", bands=int(np.asarray(s_arr).shape[2]),
                     crown_valid_frac=round(float((s_valid & cm).sum()) / max(1, int(cm.sum())), 4)))
    found = [r for r in results if r.has_polygon]
    found.sort(key=lambda r: (_date_of(r.target_fp) or "9999", os.path.basename(r.target_fp).lower()))
    for k, r in enumerate(found, start=1):
        try:
            a, sc = aligned_crown(src, r, frames, native=True)
        except Exception as e:
            logging.warning("[canopy_finder] aligned crown of %s: %s", r.target_fp, e)
            continue
        tstem = os.path.splitext(os.path.basename(r.target_fp))[0]
        name = f"{group}_{k:02d}_{_safe(tstem)}{ext}"
        t_u8 = keep_u8 and file_dtype_is_u8(r.target_fp)
        # a JPEG shows the bands of the image the crop is FROM (`bands_of`: the
        # bands it is displayed with), not the source's indices in it: a
        # 284-band scene found from an RGB orthomosaic was written with its
        # bands 1-3
        tb = None
        try:
            tb = list(bands_of(r.target_fp) or []) if bands_of is not None else None
        except Exception:
            logging.debug("[canopy_finder] display bands of %s not told", r.target_fp, exc_info=True)
        if not tb:
            tb = target_bands(r.target_fp, src.bands)
        written.append(_write_crop(src, a, os.path.join(d, name), fmt, t_u8, scale=sc, bands=tb))
        jname = polygon_file(
            name, crop_pts * np.asarray(sc), (a.shape[1], a.shape[0]),
            {"role": "target", "image": r.target_fp, "status": r.status,
             "score": None if r.score is None else round(float(r.score), 4), "offset_m": round(r.offset_m, 3),
             "rotation_deg": round(r.angle, 3), "method": r.method,
             "image_points": [[float(x), float(y)] for x, y in (r.record_points or [])],
             "image_ref_size": r.image_ref_size})
        ok = np.isfinite(a).all(axis=2)
        cm_t = cv2.resize(cm.astype(np.uint8), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        rows.append(dict(common, **grid(sc, a.shape), file=name, polygon_json=jname, role="target",
                         image=os.path.basename(r.target_fp),
                         image_path=r.target_fp, date=_date_of(r.target_fp), status=r.status,
                         score="" if r.score is None else round(float(r.score), 4),
                         offset_m=round(r.offset_m, 3), rotation_deg=round(r.angle, 3),
                         scale=r.extra.get("scale", ""), method=r.method,
                         saved=(saved or {}).get(r.target_fp, ""), bands=int(a.shape[2]),
                         crown_valid_frac=round(float((ok & cm_t).sum()) / max(1, int(cm_t.sum())), 4)))
    try:
        written.extend(export_image_coordinates(src, results, os.path.join(d, IMAGE_COORDS_DIR)))
    except Exception as e:
        logging.warning("[canopy_finder] crown in image coordinates not exported: %s", e)
    cols = ["file", "polygon_json", "role", "crown", "image", "date", "status", "score", "offset_m", "rotation_deg", "scale",
            "method", "saved", "bands", "width", "height", "crown_valid_frac", "pixel_size_m", "epsg",
            "gt0_x", "gt1_dx", "gt2_rx", "gt3_y", "gt4_ry", "gt5_dy", "image_path", "source_image"]
    with open(meta_path, "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for row in rows:
            wr.writerow(row)
    written.append(meta_path)
    # the folder is a CanoPie project: one root with every crop, the crown on each
    import json
    proj = {"project_name": f"{src.group} -- {sstem}", "mode": "rgb_only", "root_offset": 0,
            "current_root_index": 0, "root_coordinates": {}, "rgb_folder_path": d.replace("\\", "/"),
            "batch_size": max(1, len(crop_files)), "multispectral_root_names": [str(src.group)],
            "multispectral_image_data_groups": {str(src.group): crop_files},
            "all_polygons": {str(src.group): project_polys}}
    pj = os.path.join(d, "project.json")
    with open(pj, "w", encoding="utf-8") as f:
        json.dump(proj, f, indent=1)
    written.append(pj)
    return d, written


def file_dtype_is_u8(fp):
    """The file's samples are 8-bit (a JPEG / 8-bit TIFF): kept as they are in a JPEG export."""
    if not str(fp).lower().endswith((".tif", ".tiff", ".cogref")):
        return True
    try:
        rd = _reader(fp)
        if rd is not None:
            return np.dtype(rd.profile.dtype) == np.uint8
        import tifffile
        with tifffile.TiffFile(fp) as tif:
            return tif.pages[0].dtype == np.uint8
    except Exception:
        return False
