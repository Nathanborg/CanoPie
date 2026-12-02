"""
"Find canopy in other images…" -- the dialog, its worker, and how results are
applied to the project (saved records, zoom, temporary outlines).

The search itself is canopie/canopy_finder.py (no Qt). This module only:
  * collects the targets (this root's viewers, every root of the project, or
    the GeoTIFFs of another project / folder),
  * runs canopy_finder.find_in_target on a QThread (one target after another;
    no nested pools -- see ExportWorker in project_tab.py for why),
  * saves found crowns as records of the SAME group on current-project images
    (an existing record of that group is only replaced when asked, after a zip
    backup), zooms the live viewers onto them, exports registration squares,
  * opens the canopy browser (canopie/canopy_browser.py).
Images of another project or folder are never written to.
"""
import json
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from . import canopy_finder as CF


def search_workers(requested=None):
    """Images searched at once. Default: a third of the logical cores, at most
    6 -- the rest stay free for the app and the system. Each search is CPU and
    memory bound: on a 12-thread laptop (i5-1335U: 2 fast + 8 efficiency cores,
    15 W) 4 at once gave 3.4x the speed of one and 6 at once only 3.1x."""
    n = os.cpu_count() or 2
    if requested:
        return max(1, min(int(requested), n))
    return max(1, min(6, n // 3))


def _low_priority():
    """Below-normal priority for the calling search thread (Windows)."""
    CF.lower_priority()

STATUS_TEXT = {
    "found": "found", "low_score": "low score", "geo": "geo only",
    "outside_footprint": "not in this image", "outside_frame": "outside the .ax crop",
    "no_georef": "not georeferenced", "error": "error",
}
SAVABLE = ("found", "geo")          # saved automatically; "low score" only from the table / browser
# the best-frame order compares view angles in steps this wide (0-4.9 deg one step):
# inside a step the registration score decides (see CanopyFinderDialog._frame_rank)
FRAME_VIEW_STEP_DEG = 5.0
#: what "another project or folder" lists (raw drone frames are JPG / TIFF, phenocams JPG)
IMAGE_EXTS = (".tif", ".tiff", ".jpg", ".jpeg", ".png")

#: the image editor's look (image_editor_dialog.init_ui): compact, yellow checks with a dark-green
#: border, dark-green headings and primary button
STYLE = """
    QWidget { font-size: 11px; }
    QLabel { font-size: 12px; }
    QComboBox { padding: 0px 4px; min-height: 18px; font-size: 12px; }
    QPushButton { padding: 1px 6px; min-height: 18px; }
    QPushButton#primary { font-weight: bold; background-color: #006400; color: white; }
    QPushButton#primary:disabled { background-color: #9bb59b; color: #eeeeee; }
    QCheckBox, QRadioButton { font-size: 12px; }
    QCheckBox::indicator:checked, QListView::indicator:checked, QTableView::indicator:checked {
        background-color: #FFD700; border: 1px solid #006400; }
    QCheckBox::indicator:unchecked, QListView::indicator:unchecked, QTableView::indicator:unchecked {
        background-color: white; border: 1px solid gray; }
    QRadioButton::indicator:checked { background-color: #FFD700; border: 1px solid #006400; border-radius: 6px; }
    QRadioButton::indicator:unchecked { background-color: white; border: 1px solid gray; border-radius: 6px; }
    QGroupBox { border: 1px solid #006400; border-radius: 4px; margin-top: 8px; padding-top: 2px; }
    QGroupBox::indicator { width: 0px; height: 0px; }
    QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 3px; color: #006400;
                       font-weight: bold; font-size: 12px; }
    QProgressBar { border: 1px solid #006400; border-radius: 3px; text-align: center; }
    QProgressBar::chunk { background-color: #006400; }
    QHeaderView::section { background-color: #e3eee3; color: #006400; font-weight: bold;
                           border: 0px; border-right: 1px solid #b8d3b8; padding: 2px 4px; }
    QListWidget::item:selected, QTableWidget::item:selected { background-color: #c5dcc5; color: black; }
"""


# ════════════════════════════════════════════════════════════════════════
# Project helpers
# ════════════════════════════════════════════════════════════════════════
def _norm(fp):
    return os.path.normcase(os.path.normpath(str(fp))) if fp else ""


def _plain_record(rec):
    """A polygon record as a plain dict (a lazy record pages its points in on .get)."""
    return {k: rec.get(k) for k in ("points", "coord_space", "image_ref_size", "type", "name")
            if rec.get(k) is not None}


def existing_record(pt, group, fp):
    """(stored key, record) of `group` on image `fp` (either path spelling)."""
    gmap = (getattr(pt, "all_polygons", {}) or {}).get(group) or {}
    if fp in gmap:
        return fp, gmap[fp]
    try:
        for g, key in pt._poly_index_lookup(fp):
            if g == group and key in gmap:
                return key, gmap[key]
    except Exception:
        pass
    n = _norm(fp)
    for key, rec in gmap.items():
        if _norm(key) == n:
            return key, rec
    return None, None


def project_files(pt):
    """[(filepath, root_name)] of every image of the project, root order."""
    out, seen = [], set()
    for attr in ("multispectral_image_data_groups", "thermal_rgb_image_data_groups"):
        groups = getattr(pt, attr, None) or {}
        names = list(getattr(pt, "multispectral_root_names", None) or []) if attr.startswith("multi") \
            else list(getattr(pt, "thermal_rgb_root_names", None) or [])
        for rn in names + [k for k in groups if k not in names]:
            for fp in groups.get(rn, []) or []:
                if fp and _norm(fp) not in seen:
                    seen.add(_norm(fp))
                    out.append((fp, rn))
    return out


def current_root_files(pt):
    out = []
    for w in getattr(pt, "viewer_widgets", []) or []:
        idata = w.get("image_data") if isinstance(w, dict) else None
        fp = getattr(idata, "filepath", None)
        if fp:
            out.append(fp)
    return out


def live_viewer_for(pt, fp):
    n = _norm(fp)
    for w in getattr(pt, "viewer_widgets", []) or []:
        v = w.get("viewer") if isinstance(w, dict) else None
        idata = getattr(v, "image_data", None) if v is not None else None
        if v is not None and _norm(getattr(idata, "filepath", None)) == n:
            return v
    return None


def image_folders_under(parent, max_depth=4):
    """Every folder under `parent` (itself included) that holds images."""
    out = []
    base = os.path.normpath(parent)
    for root, dirs, files in os.walk(base):
        depth = os.path.relpath(root, base).count(os.sep)
        if depth >= max_depth:
            dirs[:] = []
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        if any(f.lower().endswith(IMAGE_EXTS) for f in files):
            out.append(root)
    return sorted(out)


def external_files(path):
    """[(filepath, label, project_folder or None)] of a project folder (its
    project.json file lists) or of a plain folder (its TIFF / JPG / PNG images)."""
    import json
    pj = os.path.join(path, "project.json")
    if os.path.isfile(pj):
        try:
            d = json.load(open(pj, encoding="utf-8"))
        except Exception:
            d = {}
        out, seen = [], set()
        for key in ("multispectral_image_data_groups", "thermal_rgb_image_data_groups"):
            for rn, fps in (d.get(key) or {}).items():
                for fp in fps or []:
                    if fp and str(fp).lower().endswith(IMAGE_EXTS) and _norm(fp) not in seen \
                            and os.path.exists(fp):
                        seen.add(_norm(fp))
                        out.append((fp, f"{os.path.basename(path)} / {rn}", path))
        return out
    out = []
    try:
        for name in sorted(os.listdir(path)):
            if name.lower().endswith(IMAGE_EXTS):
                out.append((os.path.join(path, name), os.path.basename(path), None))
    except OSError:
        pass
    return out


def ax_for(pt, fp, ext_project=None):
    """The .ax of a target: the current project's lookup, or the other
    project's <folder>/<stem>.ax, or none for a plain folder."""
    import json
    if ext_project:
        p = os.path.join(ext_project, os.path.splitext(os.path.basename(fp))[0] + ".ax")
        try:
            return json.load(open(p, encoding="utf-8")) if os.path.isfile(p) else {}
        except Exception:
            return {}
    try:
        return pt._load_ax_mods(fp) or {}
    except Exception:
        return {}


def match_bands(ax, n_bands):
    """The bands the viewer displays (file-band numbers, 0-based), else the first 3."""
    b = (ax or {}).get("display_bands")
    if isinstance(b, (list, tuple)) and b:
        try:
            bb = [int(x) for x in b if 0 <= int(x) < n_bands]
            if bb:
                return bb[:3]
        except (TypeError, ValueError):
            pass
    return list(range(min(3, n_bands)))


def record_scene_polygon(viewer, points, ref):
    """Record-space vertices -> scene QPolygonF, the same map load_polygons
    draws with (fraction of image_ref_size of the displayed pixmap)."""
    pixitem = getattr(viewer, "_image", None)
    if pixitem is None:
        return None
    cached = getattr(viewer, "_cached_pixmap_size", None)
    if cached and cached[0] and cached[1]:
        pw, ph = cached
    else:
        pm = pixitem.pixmap()
        if pm is None or pm.isNull():
            return None
        pw, ph = pm.width(), pm.height()
    rw, rh = float(ref.get("w") or 0), float(ref.get("h") or 0)
    if not (rw and rh):
        return None
    return QtGui.QPolygonF([pixitem.mapToScene(QtCore.QPointF(float(x) / rw * pw, float(y) / rh * ph))
                            for x, y in points])


def zoom_viewer_to(pt, viewer, points, ref):
    poly = record_scene_polygon(viewer, points, ref)
    if poly is None or poly.isEmpty():
        return False
    rect = poly.boundingRect()
    try:
        native = pt.polygon_basis_hw(viewer)
    except Exception:
        native = None
    if rect.width() < 1.0 and rect.height() < 1.0:
        viewer.smart_zoom_to_scene_rect(rect)
    else:
        viewer.smart_fit_to_scene_rect(rect, native)
    return True


def drop_viewer_group(pt, fp, group):
    """Take `group`'s outline off the live viewer of `fp`, so the redraw draws
    its new record. ProjectTab.load_polygons skips a group the viewer already
    shows (its guard against duplicates), so a replaced or edited crown kept
    its OLD outline on screen until the root was reloaded. The group also
    leaves the viewer's load record: an item missing from it must not read as
    "the user deleted this" (update_all_polygons) before the redraw."""
    v = live_viewer_for(pt, fp)
    if v is None:
        return 0
    try:
        gone = [it for it in v.get_all_polygons() if (getattr(it, "name", "") or "") == group]
    except Exception:
        return 0
    if not gone:
        return 0
    if getattr(v, "_vertex_editing_item", None) in gone:
        try:
            v.stop_vertex_editing()
        except Exception:
            pass
    for it in gone:
        try:
            v._remove_polygon_item_safely(it, defer_repaint=True)
        except Exception:
            pass
    try:
        v.prune_detached_polygon_records()           # its records and the zoomed-out tiles
    except Exception:
        pass
    loaded = getattr(v, "_loaded_polygon_names", None)
    if isinstance(loaded, set):
        loaded.discard(group)
    try:
        v.viewport().update()
    except Exception:
        pass
    return len(gone)


def save_found_record(pt, group, fp, points, ref, shape_type="polygon", replace=False):
    """Write a found crown as `group` on image `fp`. Returns "saved",
    "replaced" or "exists" (kept, replace not asked)."""
    key, old = existing_record(pt, group, fp)
    if old is not None and not replace:
        return "exists"
    if old is not None:
        # zip backup of the sidecar being replaced (polygons/.reproject_backup)
        try:
            pt._backup_sidecars_before_reproject(key, [(group, old)])
        except Exception as e:
            logging.error("[canopy_finder] backup failed for %s: %s -- not replaced", fp, e)
            return "exists"
    store_key = key if key is not None else fp
    rec = {
        "points": [(float(x), float(y)) for x, y in points],
        "coord_space": "image",
        "image_ref_size": {"w": int(ref["w"]), "h": int(ref["h"])},
        "name": group,
        "root": pt._sidecar_root_id(store_key) if hasattr(pt, "_sidecar_root_id") else "0",
        "type": shape_type or "polygon",
    }
    if old is not None:
        try:
            props = old.get("properties")
            if props:
                rec["properties"] = dict(props)
        except Exception:
            pass
    pt.all_polygons.setdefault(group, {})[store_key] = rec
    try:
        pt._add_to_polygon_index(group, store_key)
    except Exception:
        pass
    pt._mark_polygon_dirty(group, store_key)
    if old is not None:
        drop_viewer_group(pt, fp, group)
    return "replaced" if old is not None else "saved"


def update_record_points(pt, group, fp, points, ref):
    """An outline edited in the browser: update the stored record in place."""
    key, old = existing_record(pt, group, fp)
    if old is None:
        return False
    old["points"] = [(float(x), float(y)) for x, y in points]
    old["image_ref_size"] = {"w": int(ref["w"]), "h": int(ref["h"])}
    old["coord_space"] = "image"
    try:
        dict.pop(old, "display_points", None)
        dict.pop(old, "lod", None)
    except Exception:
        pass
    pt._mark_polygon_dirty(group, key)
    drop_viewer_group(pt, fp, group)
    return True


def refresh_after_save(pt, fps):
    try:
        pt._flush_dirty_polygons()
    except Exception:
        logging.debug("[canopy_finder] flush failed", exc_info=True)
    try:
        pt._write_polygon_overview()
    except Exception:
        logging.debug("[canopy_finder] overview rewrite failed", exc_info=True)
    try:
        pt.update_polygon_manager()
    except Exception:
        pass
    for fp in fps:
        v = live_viewer_for(pt, fp)
        if v is not None and getattr(v, "image_data", None) is not None:
            try:
                pt._schedule_polygons_for_viewer(v, v.image_data, delay_ms=0)
            except Exception:
                logging.debug("[canopy_finder] redraw failed", exc_info=True)


# ════════════════════════════════════════════════════════════════════════
# Which images to search (no Qt)
# ════════════════════════════════════════════════════════════════════════
MAX_LISTED_UNTICKED = 300


def classify_targets(src_fp, src_rec, src_ax, targets, opts, project_folder=None, gps_exif_cache=None,
                     progress=None, cancel=None):
    """[(target, state text, tick)], summary, source kind.

    * GeoTIFFs: ticked when the crown falls inside them.
    * Images with GPS in EXIF (raw drone frames): the k nearest to the CROWN by
      KD-tree, ticked; the others are only counted. Their footprint is checked
      during the search, not here: measuring each frame's ground size decodes its
      flight line, which made this list take minutes.
    * Images without any location: ticked when the source has none either
      (phenocam: matched in image coordinates)."""
    from concurrent.futures import ThreadPoolExecutor
    from . import canopy_finder_meta as M
    cancel = cancel or (lambda: False)
    ax_of = opts.get("ax_of") or (lambda t: t.get("ax") or {})
    if progress is not None:
        progress(0, 1, "locating the source crown")
    sgeo = CF.frame_for(src_fp, ax=src_ax or {})
    if sgeo is None:
        return [], "the source image cannot be read", None
    raw_pts = sgeo.from_record(src_rec)
    centre = raw_pts.mean(axis=0)
    latlon = CF.crown_latlon(sgeo, centre) if sgeo.located else None
    n = len(targets)
    out, geo_t, rest = [], [], []

    def georef_of(t):
        fp = t["fp"]
        if not str(fp).lower().endswith((".tif", ".tiff", ".cogref")):
            return t, None
        if M.georef_flag(fp) is False:              # known (cache, file unchanged): a plain TIFF
            return t, None
        g = CF.georef(fp)
        M.put_georef_flag(fp, g is not None)
        return t, (CF.compose_ax(g, ax_of(t)) if g is not None else None)
    # TIFF headers in threads: a raw-frame folder on Google Drive holds ~1,000 IR TIFFs
    with ThreadPoolExecutor(max_workers=16) as ex:
        for i, (t, g) in enumerate(ex.map(georef_of, targets)):
            if cancel():
                return [], "", sgeo.kind
            if progress is not None and i % 100 == 0:
                progress(i, n, "checking georeference")
            (geo_t if g is not None else rest).append((t, g))
    from . import dsm_geometry as DG
    for t, g in geo_t:
        try:
            # a DSM next to the orthomosaic (Nova pasta (8)) is not an image to
            # register crowns on: listed, never searched -- this list is also
            # what the worker searches for a second ticked crown
            if DG.raster_role(t["fp"])[0] == "elevation":
                out.append((t, "GeoTIFF · elevation model (DSM), not an image: not searched", False))
                continue
        except Exception:
            pass
        if not sgeo.located:
            out.append((t, "georeferenced (the source is not located)", False))
            continue
        try:
            cx, cy = CF.map_px(sgeo, g, [centre])[0]
            ok = 0 <= cx <= g.raw_w and 0 <= cy <= g.raw_h
            out.append((t, "GeoTIFF · covers the crown" if ok else "GeoTIFF · crown outside", ok))
        except Exception as e:
            out.append((t, f"GeoTIFF · ? ({e})", True))
    summary = []
    if rest:
        pos = M.positions([t["fp"] for t, _g in rest], project_folder, gps_exif_cache,
                          progress=(lambda i, m: progress(i, m, "reading GPS")) if progress else None,
                          cancel=cancel)
        gps_t = [t for t, _g in rest if t["fp"] in pos]
        nolo = [t for t, _g in rest if t["fp"] not in pos]
        if gps_t and sgeo.located and latlon is not None:
            # each folder is one flight (or one station / date): its own k nearest
            by_dir = {}
            for t in gps_t:
                by_dir.setdefault(os.path.normcase(os.path.dirname(os.path.abspath(t["fp"]))), []).append(t)
            listed, empty = 0, 0
            for nd, ts in by_dir.items():
                sub = {t["fp"]: pos[t["fp"]] for t in ts}
                near = M.nearest(sub, latlon[0], latlon[1], k=int(opts.get("k", 10)),
                                 max_dist_m=opts.get("max_dist_m", 300.0))
                by_fp = {t["fp"]: t for t in ts}
                tag = f"[{os.path.basename(nd)}] " if len(by_dir) > 1 else ""
                for k, (p, d) in enumerate(near):
                    out.append((by_fp[p], f"{tag}raw frame, GPS {d:.0f} m from the crown (nearest #{k + 1})", True))
                listed += len(near)
                empty += 0 if near else 1
            others = len(gps_t) - listed
            if len(by_dir) > 1:
                summary.append(f"{len(by_dir)} folders" + (f" ({empty} without a frame near the crown)" if empty
                                                          else ""))
            if others > 0:
                summary.append(f"{others} other image(s) with GPS, farther from the crown (not listed)")
        elif gps_t:
            summary.append(f"{len(gps_t)} image(s) with GPS not listed (the source is not located)")
        for k, t in enumerate(nolo):
            if not sgeo.located:
                out.append((t, "no location · same camera frame", True))
            elif k < MAX_LISTED_UNTICKED:
                out.append((t, "no location (the source is located)", False))
        if sgeo.located and len(nolo) > MAX_LISTED_UNTICKED:
            summary.append(f"{len(nolo) - MAX_LISTED_UNTICKED} more image(s) without location not listed")
    M.save()
    if progress is not None:
        progress(n, n, "done")
    return out, " · ".join(summary), sgeo.kind


class TargetScanWorker(QtCore.QThread):
    progress = QtCore.pyqtSignal(int, int, str)
    done = QtCore.pyqtSignal(object, str, object)

    def __init__(self, src_fp, src_rec, src_ax, targets, opts, project_folder, gps_exif_cache, parent=None):
        super().__init__(parent)
        self.args = (src_fp, src_rec, src_ax, targets, opts, project_folder, gps_exif_cache)
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        try:
            items, summary, kind = classify_targets(*self.args, progress=self.progress.emit,
                                                    cancel=lambda: self._cancelled)
        except Exception as e:
            logging.exception("[canopy_finder] target scan failed")
            items, summary, kind = [], f"checking failed: {e}", None
        if not self._cancelled:
            self.done.emit(items, summary, kind)


# ════════════════════════════════════════════════════════════════════════
# Worker
# ════════════════════════════════════════════════════════════════════════
class CanopyFindWorker(QtCore.QThread):
    """One or several crowns of one source image. The first crown's targets are
    the ticked list; another crown elsewhere in the image gets its OWN nearest
    raw frames / covering GeoTIFFs (the same check, `scan`, run here)."""
    progress = QtCore.pyqtSignal(int, int, str)
    source_ready = QtCore.pyqtSignal(object)
    result = QtCore.pyqtSignal(object, object)       # (Result, target dict incl. "group")
    failed = QtCore.pyqtSignal(str)

    def __init__(self, source_fp, jobs, source_ax, cfg, scan=None, parent=None):
        super().__init__(parent)
        self.source_fp, self.jobs, self.source_ax = source_fp, jobs, source_ax
        self.cfg, self.scan = dict(cfg), scan
        self._cancelled = False
        #: fp -> [{"group", "src", "dst"}]: crowns of the project outlined on the
        #: source and on that image (set by the dialog), for the neighbour fallback
        self.neighbours_of = None

    def cancel(self):
        self._cancelled = True

    def _neighbour_records(self, t, results, group_recs):
        """Other crowns on the source and on t's image: this run's matches there
        (found or low score) and the project's own outlines (set by the dialog)."""
        out, seen = [], set()
        for (r, tt) in results:
            g = tt["group"]
            if g == t["group"] or g in seen or _norm(tt["fp"]) != _norm(t["fp"]) or g not in group_recs:
                continue
            if r.status not in ("found", "low_score") or r.record_points is None:
                continue
            ref = r.image_ref_size
            ref = dict(ref) if isinstance(ref, dict) else {"w": float(ref[0]), "h": float(ref[1])}
            out.append({"group": g, "src": group_recs[g], "weight": 1.0 if r.status == "found" else 0.3,
                        "dst": {"points": np.asarray(r.record_points, float).tolist(), "coord_space": "image",
                                "image_ref_size": ref}})
            seen.add(g)
        if self.neighbours_of is not None:
            try:
                for item in self.neighbours_of(t["fp"]) or []:
                    if item["group"] != t["group"] and item["group"] not in seen:
                        out.append(dict(item, weight=item.get("weight", 1.0)))
                        seen.add(item["group"])
            except Exception:
                logging.debug("[canopy_finder] project neighbours failed", exc_info=True)
        return out

    def _neighbour_shifts(self, t, results, ctx_by_group):
        """The image shifts the other crowns measured on t's image in this run:
        [{"lat", "lon", "dE", "dN"}] (CF.DEFAULTS["neighbour_shifts"])."""
        out, seen = [], set()
        for (r, tt) in results:
            g = tt["group"]
            sh = (r.extra or {}).get("ortho_shift")
            if g == t["group"] or g in seen or _norm(tt["fp"]) != _norm(t["fp"]) or g not in ctx_by_group:
                continue
            if not (isinstance(sh, dict) and sh.get("ok")):
                continue
            c = ctx_by_group[g]
            try:
                ll = CF.crown_latlon(c.geo, np.asarray(c.raw_pts, np.float64).mean(axis=0))
            except Exception:
                ll = None
            if ll is None:
                continue
            out.append({"lat": float(ll[0]), "lon": float(ll[1]), "dE": float(sh["dE"]), "dN": float(sh["dN"])})
            seen.add(g)
        return out

    def _held(self, r, t):
        """Hold a result back for the neighbour fallback? (two georeferenced
        images, the image shift asked for and not measured)"""
        sh = (r.extra or {}).get("ortho_shift")
        return (bool(self.cfg.get("ortho_shift")) and (r.extra or {}).get("pair") == "geotiff"
                and isinstance(sh, dict) and not sh.get("ok") and not (r.extra or {}).get("neighbours")
                and not (t.get("cfg") or {}).get("prior_affine"))

    def _flight_on(self):
        return bool(self.cfg.get("dsm") and self.cfg.get("frame_align") and self.cfg.get("flight_pass", True))

    def _check_on(self):
        return bool(self.cfg.get("dsm") and self.cfg.get("frame_align") and self.cfg.get("flight_check", True))

    def _confirm_on(self):
        return bool(self.cfg.get("dsm") and self.cfg.get("frame_align")
                    and self.cfg.get("frame_align_sr_flight", True))

    @staticmethod
    def _holds_crown(r):
        return r.raw_pts is not None and not str(r.status).startswith("outside")

    def _unaligned(self, r):
        """A raw frame that holds the crown but did not align on the mosaic
        (held back: the crown may need the flight pass)."""
        if not (self._flight_on() or self._confirm_on()) or not self._holds_crown(r):
            return False
        return str((r.extra or {}).get("frame_align") or "").startswith("frame not aligned")

    @staticmethod
    def _aligned(r):
        note = str((r.extra or {}).get("frame_align") or "")
        return note.startswith(("frame aligned", "frame placed"))

    def run(self):
        work = []
        group_recs = {}
        for job in self.jobs:
            if not job.get("source_fp") or _norm(job.get("source_fp")) == _norm(self.source_fp):
                group_recs[job["group"]] = job["rec"]
        for job in self.jobs:
            if self._cancelled:
                break
            g = job["group"]
            sfp = job.get("source_fp") or self.source_fp
            sax = job.get("source_ax") if job.get("source_fp") else self.source_ax
            try:
                ctx = CF.prepare_source(sfp, job["rec"], sax, dict(self.cfg, bands=job.get("bands",
                                                                                          self.cfg.get("bands"))), g)
            except Exception as e:
                self.failed.emit(f"Crown '{g}': {e}")
                continue
            self.source_ready.emit(ctx)
            targets = job.get("targets")
            if targets is None and self.scan is not None:
                self.progress.emit(0, 1, f"'{g}': choosing images")
                scan = dict(self.scan)
                if _norm(sfp) != _norm(self.source_fp):
                    # a crown on another image: the dialog's images, plus the dialog's
                    # source image, minus its own
                    extra = [{"fp": self.source_fp, "root": scan.get("source_root", ""), "project": None,
                              "external": False}]
                    scan["targets"] = [t for t in list(scan.get("targets") or []) + extra
                                       if _norm(t["fp"]) != _norm(sfp)]
                scan.pop("source_root", None)
                try:
                    items, _summary, _kind = classify_targets(
                        sfp, job["rec"], sax, cancel=lambda: self._cancelled, **scan)
                except Exception as e:
                    self.failed.emit(f"Crown '{g}': {e}")
                    continue
                targets = []
                for t, _state, ok in items:
                    if ok:
                        t = dict(t)
                        t["ax"] = self.scan["opts"]["ax_of"](t)
                        targets.append(t)
            for t in targets or []:
                work.append((ctx, dict(t, group=g)))
        n = len(work)
        workers = search_workers(self.cfg.get("workers"))
        done = [0]
        lock = threading.Lock()
        self.used_processes = 0
        # the image each crown was drawn on (the orthomosaic of its raw frames)
        src_of = {job["group"]: (job.get("source_fp") or self.source_fp) for job in self.jobs}
        if self._flight_on() or self._check_on() or self._confirm_on():
            self.cfg["flight_keep"] = True       # each search hands back its frame's alignment and picture

        results, held, unaligned = [], [], []
        has_aligned = set()      # crowns with a frame aligned on the mosaic that holds them

        def report(r, t, how):
            keep = (r.extra or {}).pop("flight_keep", None) if getattr(r, "extra", None) else None
            if keep:
                try:
                    from . import dsm_geometry as DG
                    DG.flight_remember(self.cfg, t["fp"], src_of.get(t["group"], self.source_fp), keep)
                    CF.remember_reduced(t["fp"], keep.get("reduced"))
                except Exception:
                    logging.debug("[canopy_finder] flight_remember failed", exc_info=True)
            flush = []
            with lock:
                done[0] += 1
                k = done[0]
                results.append((r, t))
                g = t["group"]
                hold = self._held(r, t)
                if hold:
                    held.append((r, t))
                elif self._unaligned(r) and (g not in has_aligned or self._confirm_on()):
                    # held back: StackReg's answer may be confirmed by the frame's flight
                    # (_confirm_pass); and if no frame of this crown aligns, the frame is
                    # aligned on its flight and the crown searched again in it (_flight_pass)
                    unaligned.append((r, t))
                    hold = True
                if g not in has_aligned and self._aligned(r) and self._holds_crown(r):
                    # this crown has an aligned frame: no flight pass for it
                    has_aligned.add(g)
                    if not self._confirm_on():
                        flush = [x for x in unaligned if x[1]["group"] == g]
                        unaligned[:] = [x for x in unaligned if x[1]["group"] != g]
            self.progress.emit(k, n, f"{t['group']} · {os.path.basename(t['fp'])} · {workers} {how}")
            if not hold:
                self.result.emit(r, t)
            for r_, t_ in flush:
                self.result.emit(r_, t_)

        def one(item):
            ctx, t = item
            _low_priority()
            if self._cancelled:
                return None
            r = CF.find_in_target(ctx, t["fp"], t.get("ax"), dict(self.cfg, **(t.get("cfg") or {})),
                                  cancel=lambda: self._cancelled)
            report(r, t, "in parallel")
            return r
        # `workers` searches at once, each single-threaded inside (OpenCV's own pool
        # off), at below-normal priority: the other cores stay free for the app.
        # Images read straight from their file go to worker processes (no shared
        # GIL); the ones that need the project's .ax replay run in threads here.
        frames = CF.frames_of(self.cfg)
        procs = workers > 1 and self.cfg.get("processes", True) and CF.processes_available()
        in_proc = [bool(procs) and CF.search_in_process_ok(frames, t["fp"], t.get("ax")) for _c, t in work]
        to_proc = [w for w, k in zip(work, in_proc) if k]
        rest = [w for w, k in zip(work, in_proc) if not k]
        old_cv = cv2.getNumThreads()
        cv2.setNumThreads(1)
        pool = None
        if len(to_proc) > 1:
            try:
                pool = CF.ProcessSearch(workers)
            except Exception as e:
                logging.warning("[canopy_finder] worker processes unavailable (%s): threads used", e)
        try:
            # flight lines are measured with their pair registrations in the processes
            self._locate(work, workers, pool.pair_shifts if pool is not None else None)
            if self._cancelled:
                return
            if pool is not None:
                from . import canopy_finder_meta as _M
                _M.save()                        # what the searches read in the workers
                rest += self._run_in_processes(pool, to_proc, workers, report)
            else:
                rest += to_proc
            if rest and not self._cancelled:
                self.progress.emit(done[0], n, f"searching {len(rest)} image(s), {workers} in parallel")
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    list(ex.map(one, rest))
            if held and not self._cancelled:
                self._neighbour_pass(held, results, group_recs, work, workers)
            if self._check_on() and not self._cancelled:
                # before the flight pass: a frame the check sets right is an anchor for it
                self._check_pass(results, work, workers, src_of)
            # the crowns none of whose frames aligned on the mosaic get the flight pass,
            # whatever the StackReg check then aligns for them (tree28: 3 of its frames
            # by StackReg, all 8 on their flight)
            need = {t["group"] for _r, t in unaligned} - {t["group"] for r, t in results
                                                          if self._aligned(r) and self._holds_crown(r)}
            if unaligned and self._confirm_on() and not self._cancelled:
                unaligned = self._confirm_pass(unaligned, results, work, workers, src_of)
            if unaligned and self._flight_on():
                self._flight_pass(unaligned, results, work, workers, src_of, need=need)
            else:
                for r_, t_ in unaligned:
                    self.result.emit(r_, t_)          # as the first search left them
        finally:
            if pool is not None:
                pool.close(cancel=self._cancelled)
            cv2.setNumThreads(old_cv)
            from . import canopy_finder_meta as _M
            _M.save()
        self.progress.emit(n, n, "")

    def _check_pass(self, results, work, workers, src_of=None):
        """Every raw frame that aligned on the mosaic is checked against the
        aligned frames of its own flight (dsm_geometry.flight_check_frames,
        on the pictures the searches handed back: no frame is read). Two
        engines can agree on a wrong place on a mosaic of another year --
        P0194077 at BCI, 39 m off, put tree46 on another crown -- and the
        frames taken around it the same day tell. Where the flight overrules
        the mosaic, the crowns searched in that frame are searched in it
        again (one read each), and each new result takes the place of the
        first one: its target carries "replaces": True. `flight_check: False`
        in the settings switches it off."""
        from . import dsm_geometry as DG

        def note(r):
            return str((getattr(r, "extra", None) or {}).get("frame_align") or "")
        by_src = {}
        for i, (r, t) in enumerate(results):
            if note(r).startswith("frame aligned on the mosaic") and "you moved" not in note(r):
                by_src.setdefault((src_of or {}).get(t["group"], self.source_fp), []).append(i)
        n = len({_norm(results[i][1]["fp"]) for idx in by_src.values() for i in idx})
        if not n:
            return
        self.progress.emit(0, n, f"checking {n} aligned frame(s) against their own flight")
        try:
            dsm = DG.open_dsm(self.cfg["dsm"], self.cfg.get("dsm_surface_offset") or 0.0)
        except Exception as e:
            logging.warning("[canopy_finder] flight check: %s", e)
            return
        redo = []
        for src, idx in by_src.items():
            if self._cancelled:
                return
            try:
                got = DG.flight_check_frames([results[i][1]["fp"] for i in idx], src, dsm, self.cfg,
                                             workers=workers, cancel=lambda: self._cancelled,
                                             progress=lambda m: self.progress.emit(0, n, m))
            except Exception as e:
                logging.warning("[canopy_finder] flight check failed: %s", e)
                continue
            redo += [i for i in idx if (got.get(results[i][1]["fp"]) or {}).get("state") == "overruled"
                     and "of the same flight" not in note(results[i][0])]
        if not redo or self._cancelled:
            return
        ctx_by_group = {t["group"]: c for c, t in work}

        def again(i):
            r, t = results[i]
            _low_priority()
            ctx = ctx_by_group.get(t["group"])
            if self._cancelled or ctx is None:
                return
            try:
                r2 = CF.find_in_target(ctx, t["fp"], t.get("ax"),
                                       dict(self.cfg, **dict(t.get("cfg") or {}, frame_align_flight=True,
                                                             flight_keep=False)),
                                       cancel=lambda: self._cancelled)
            except Exception as e:
                logging.warning("[canopy_finder] search after the flight check failed: %s", e)
                return
            if r2 is None or self._cancelled:
                return
            results[i] = (r2, t)
            self.progress.emit(0, n, f"{t['group']} · {os.path.basename(t['fp'])} · placed by its flight, "
                                     f"searched again")
            self.result.emit(r2, dict(t, replaces=True))
        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(redo)))) as ex:
            list(ex.map(again, redo))

    def _confirm_pass(self, unaligned, results, work, workers, src_of=None):
        """The frames that hold a crown but did not align on the mosaic because
        StackReg and the exhaustive search disagreed: StackReg's own answer is
        checked against the frame's own flight (dsm_geometry.flight_confirm_frames,
        on the pictures the searches handed back: no frame read), and where the
        flight lands within 5 m of it the frame is aligned by StackReg and the
        crown searched in it again (from the decode its first search made).
        Where the canopy changed between the mosaic and the flight, StackReg is
        right about half the time and the exhaustive search rarely (BCI run 2).
        Returns the frames still unaligned (for the flight pass).
        `frame_align_sr_flight: False` in the settings switches it off."""
        from . import dsm_geometry as DG
        by_src = {}
        for r, t in unaligned:
            by_src.setdefault((src_of or {}).get(t["group"], self.source_fp), set()).add(t["fp"])
        n = sum(len(v) for v in by_src.values())
        if not n:
            return unaligned
        try:
            dsm = DG.open_dsm(self.cfg["dsm"], self.cfg.get("dsm_surface_offset") or 0.0)
        except Exception as e:
            logging.warning("[canopy_finder] StackReg check: %s", e)
            return unaligned
        self.progress.emit(0, n, f"checking StackReg on {n} unaligned frame(s) against their own flight")
        ok = set()
        for src, fps in by_src.items():
            if self._cancelled:
                return unaligned
            try:
                got = DG.flight_confirm_frames(sorted(fps), src, dsm, self.cfg, workers=workers,
                                               cancel=lambda: self._cancelled,
                                               progress=lambda m: self.progress.emit(0, n, m))
            except Exception as e:
                logging.warning("[canopy_finder] StackReg check failed: %s", e)
                continue
            ok |= {(_norm(src), _norm(fp)) for fp, v in got.items() if (v or {}).get("state") == "confirmed"}
        redo = [(r, t) for r, t in unaligned
                if (_norm((src_of or {}).get(t["group"], self.source_fp)), _norm(t["fp"])) in ok]
        if not redo or self._cancelled:
            return unaligned
        ctx_by_group = {t["group"]: c for c, t in work}

        def again(item):
            r, t = item
            _low_priority()
            ctx = ctx_by_group.get(t["group"])
            if self._cancelled or ctx is None:
                return item, None
            try:
                return item, CF.find_in_target(ctx, t["fp"], t.get("ax"),
                                               dict(self.cfg, **dict(t.get("cfg") or {}, flight_keep=False)),
                                               cancel=lambda: self._cancelled)
            except Exception as e:
                logging.warning("[canopy_finder] search after the StackReg check failed: %s", e)
                return item, None
        done = set()
        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(redo)))) as ex:
            for (r, t), r2 in ex.map(again, redo):
                r_ = r2 if r2 is not None else r
                for k, (rr, _tt) in enumerate(results):
                    if rr is r:
                        results[k] = (r_, t)
                        break
                done.add(id(r))
                self.progress.emit(0, n, f"{t['group']} · {os.path.basename(t['fp'])} · StackReg confirmed by "
                                         f"its flight, searched again")
                self.result.emit(r_, t)
        return [(r, t) for r, t in unaligned if id(r) not in done]

    def _flight_pass(self, unaligned, results, work, workers, src_of=None, need=None):
        """A crown none of whose raw frames aligned on the mosaic (the canopy
        changed between the mosaic and the flight: tree28 at BCI) has those
        frames aligned on the frames of their own flight
        (dsm_geometry.flight_align_frames: from the pictures the searches
        handed back, no frame read for it), and the crown searched again in the
        ones that aligned -- one read each, as a first search. A crown with an
        aligned frame keeps its results as they are, at no cost. `need`: the
        crowns to align anyway (no frame aligned before the StackReg check)."""
        from . import dsm_geometry as DG
        ok_groups = {t["group"] for r, t in results if self._aligned(r) and self._holds_crown(r)} - set(need or ())
        by_group = {}
        for r, t in unaligned:
            if t["group"] in ok_groups or self._cancelled:
                self.result.emit(r, t)
            else:
                by_group.setdefault(t["group"], []).append((r, t))
        if not by_group:
            return
        ctx_by_group = {t["group"]: c for c, t in work}
        n = sum(len(v) for v in by_group.values())
        self.progress.emit(0, n, f"aligning {n} frame(s) on their own flight "
                                 f"({len(by_group)} crown(s) with no aligned frame)")
        redo = []
        try:
            dsm = DG.open_dsm(self.cfg["dsm"], self.cfg.get("dsm_surface_offset") or 0.0)
        except Exception as e:
            logging.warning("[canopy_finder] flight pass: %s", e)
            dsm = None
        for g, items in by_group.items():
            got = {}
            if dsm is not None and not self._cancelled:
                try:
                    got = DG.flight_align_frames(
                        [t["fp"] for _r, t in items], (src_of or {}).get(g, self.source_fp), dsm, self.cfg,
                        workers=workers, cancel=lambda: self._cancelled,
                        progress=lambda m, g=g: self.progress.emit(0, n, f"{g}: {m}"))
                except Exception as e:
                    logging.warning("[canopy_finder] flight alignment of '%s' failed: %s", g, e)
            for r, t in items:
                if (got.get(t["fp"]) or {}).get("ok"):
                    redo.append((r, t))
                else:
                    self.result.emit(r, t)        # as the first search left it
        done = [0]
        lock = threading.Lock()

        def again(item):
            r, t = item
            _low_priority()
            ctx = ctx_by_group.get(t["group"])
            if not self._cancelled and ctx is not None:
                try:
                    r2 = CF.find_in_target(ctx, t["fp"], t.get("ax"),
                                           dict(self.cfg, **dict(t.get("cfg") or {}, frame_align_flight=True,
                                                                 flight_keep=False)),
                                           cancel=lambda: self._cancelled)
                    if r2 is not None:
                        r = r2
                except Exception as e:
                    logging.warning("[canopy_finder] flight alignment search failed: %s", e)
            with lock:
                done[0] += 1
                k = done[0]
            self.progress.emit(k, len(redo), f"{t['group']} · {os.path.basename(t['fp'])} · aligned on its flight")
            self.result.emit(r, t)
        if redo:
            with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
                list(ex.map(again, redo))

    def _neighbour_pass(self, held, results, group_recs, work, workers):
        """The crowns whose image shift could not be measured, searched again
        from the shift the OTHER crowns measured on that image (CF.neighbour_shift)
        or, without three of those, from where their outlines put them
        (CF._neighbour_prior); with neither the first (free) result stands."""
        ctx_of = {(id(t), t["group"]): c for c, t in work}
        ctx_by_group = {t["group"]: c for c, t in work}
        n = len(held)
        self.progress.emit(0, n, f"placing {n} crown(s) by the other crowns")

        def again(item):
            r, t = item
            _low_priority()
            if self._cancelled:
                return
            neigh = self._neighbour_records(t, results, group_recs)
            shifts = self._neighbour_shifts(t, results, ctx_by_group)
            ctx = ctx_of.get((id(t), t["group"])) or ctx_by_group.get(t["group"])
            if (len(neigh) >= 3 or len(shifts) >= 3) and ctx is not None:
                try:
                    r2 = CF.find_in_target(ctx, t["fp"], t.get("ax"),
                                           dict(self.cfg, **dict(t.get("cfg") or {}, neighbour_records=neigh,
                                                                 neighbour_shifts=shifts)),
                                           cancel=lambda: self._cancelled)
                    if r2 is not None:
                        r = r2
                except Exception as e:
                    logging.warning("[canopy_finder] neighbour search failed: %s", e)
            self.result.emit(r, t)
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            list(ex.map(again, held))

    def _locate(self, work, workers, pair_shifts=None):
        """Locate every target before any search. A GPS-only frame borrows the
        ground size of the first frame of its flight line that was measured, so
        the frames of one folder are located one after another in list order
        (nearest first) -- the same answer with 1 or 12 workers -- and folders in
        parallel. The measurements are cached (the worker processes read them)."""
        by_dir = {}
        for _c, t in work:
            by_dir.setdefault(os.path.normcase(os.path.dirname(os.path.abspath(t["fp"]))), []).append(t)
        n, done = len(work), [0]
        lock = threading.Lock()
        self.progress.emit(0, n, f"locating {n} image(s)")

        def folder(ts):
            _low_priority()
            for t in ts:
                if self._cancelled:
                    return
                try:
                    with CF.pair_shifts_with(pair_shifts):
                        CF.frame_for(t["fp"], ax=t.get("ax") or {})
                except Exception:
                    pass                         # the search reports it
                with lock:
                    done[0] += 1
                    k = done[0]
                self.progress.emit(k, n, f"locating {os.path.basename(t['fp'])}")
        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(by_dir)))) as ex:
            list(ex.map(folder, by_dir.values()))

    def _run_in_processes(self, pool, items, workers, report):
        """Search `items` in the worker processes; returns what is left to run
        here (a pool that broke)."""
        from concurrent.futures import FIRST_COMPLETED, wait
        n = len(items)
        futs, left = {}, []
        for item in items:
            ctx, t = item
            try:
                futs[pool.search(ctx, t["fp"], t.get("ax"), dict(self.cfg, **(t.get("cfg") or {})))] = item
            except Exception as e:
                logging.warning("[canopy_finder] worker processes failed (%s): threads used", e)
                left.append(item)
        self.used_processes = min(workers, n)
        self.progress.emit(0, n, f"searching {n} image(s), {self.used_processes} processes")
        pending = set(futs)
        while pending:
            if self._cancelled:
                return []
            fin, pending = wait(pending, timeout=0.25, return_when=FIRST_COMPLETED)
            for fut in fin:
                try:
                    r = fut.result()
                except Exception as e:               # a broken pool: the rest run here
                    logging.warning("[canopy_finder] worker process failed (%s): run here", e)
                    left.append(futs[fut])
                    continue
                report(r, futs[fut][1], "processes")
        return left


#: a crown's native detail over the orthomosaic is at most this many px across
DETAIL_MAX_PX = 8000


class RenderCache:
    """The overlays already made for the Annotator's crowns (a stitched crown,
    a frame laid over the mosaic), kept in memory so going back to a crown
    shows them at once: least recently used dropped beyond `budget` bytes. A
    key holds the crown's placements, so a crown moved since is made again."""

    def __init__(self, budget):
        from collections import OrderedDict
        self.budget = int(budget)
        self.items = OrderedDict()             # key -> (d, nbytes)
        self.nbytes = 0
        self.lock = threading.Lock()

    @staticmethod
    def size(d):
        n = 0
        for v in (d or {}).values():
            if isinstance(v, np.ndarray):
                n += v.nbytes
            elif isinstance(v, dict):
                n += RenderCache.size(v)
            elif isinstance(v, (list, tuple)):
                for x in v:
                    if isinstance(x, np.ndarray):
                        n += x.nbytes
                    elif isinstance(x, (list, tuple)):
                        n += sum(y.nbytes for y in x if isinstance(y, np.ndarray))
        return n

    def get(self, key):
        with self.lock:
            hit = self.items.get(key)
            if hit is None:
                return None
            self.items.move_to_end(key)
            return hit[0]

    def put(self, key, d):
        n = self.size(d)
        if n > self.budget:
            return
        with self.lock:
            old = self.items.pop(key, None)
            if old is not None:
                self.nbytes -= old[1]
            self.items[key] = (d, n)
            self.nbytes += n
            while self.nbytes > self.budget and len(self.items) > 1:
                _k, (_d, m) = self.items.popitem(last=False)
                self.nbytes -= m

    def clear(self):
        with self.lock:
            self.items.clear()
            self.nbytes = 0


#: ~4 crowns stitched at a Phase One frame's own 6 mm (~250 MB each), ~50 at 2 cm
RENDER_CACHE = RenderCache(1_200_000_000)


class OverlayWorker(QtCore.QThread):
    """Raw frames orthorectified on the DSM into an orthomosaic's grid
    (dsm_geometry.overlay_on), one after another, off the GUI thread. Each
    frame's polygons (its own pixels) are projected through the DSM onto the
    orthomosaic too. One `done` per frame: a dict (see run)."""
    done = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)
    progress = QtCore.pyqtSignal(str)

    def __init__(self, ortho_fp, ortho_ax, frames, dsm_fp, cfg, parent=None):
        super().__init__(parent)
        # frames: [(frame_fp, frame_ax, [(label, (N, 2) frame px), ...]), ...]
        if isinstance(frames, str):                  # one frame, no polygons
            frames = [(frames, {}, [])]
        self.args = (ortho_fp, ortho_ax, list(frames), dsm_fp, cfg)
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        from . import dsm_geometry as DG
        ortho, ax, frames, dsm_fp, cfg = self.args
        try:
            geo = CF.frame_for(ortho, ax=ax or {})
            if geo is None or not geo.located or geo.kind != "geotiff":
                raise ValueError(f"{os.path.basename(ortho)} is not a georeferenced GeoTIFF")
            dsm = DG.open_dsm(dsm_fp, (cfg or {}).get("dsm_surface_offset") or 0.0)
        except Exception as e:
            logging.info("[canopy_finder] overlay failed", exc_info=True)
            self.failed.emit(str(e) or e.__class__.__name__)
            return
        errors = []
        for k, (frame, frame_ax, polys) in enumerate(frames):
            if self._cancel:
                return
            self.progress.emit(f"orthorectifying {os.path.basename(frame)} on the DSM "
                               f"({k + 1} of {len(frames)})…")
            try:
                fcfg, fnote = DG.frame_shift_cfg(dict(cfg or {}, dsm=dsm_fp), frame, ortho)
                if fnote:
                    self.progress.emit(f"{os.path.basename(frame)}: {fnote}")
                rgba, xy, step = DG.overlay_on(geo, frame, dsm, fcfg)
                base = self._base(ortho, rgba, xy, step)
                fg = CF.frame_for(frame, ax=frame_ax or {})
                projected = []
                for label, pts in polys or []:
                    try:
                        la, lo, z, ok, _n = DG.px_to_ground(fg, pts, dsm, fcfg)
                        q, ok2, _n2 = DG.ground_to_px(geo, la, lo, z, dsm, fcfg)
                        good = ok & ok2 & np.isfinite(q).all(axis=1)
                        if good.sum() >= 3:
                            projected.append((label, q[good]))
                    except Exception:
                        logging.info("[canopy_finder] polygon %s not projected", label, exc_info=True)
                # each crown again at the frame's own resolution (the whole frame at
                # native detail would be ~13,000 px across: 500 MB)
                detail, detail_labels = [], []
                for label, q in projected:
                    try:
                        bx0, by0 = q.min(axis=0)
                        bx1, by1 = q.max(axis=0)
                        pad = 0.15 * max(bx1 - bx0, by1 - by0)
                        win = (bx0 - pad, by0 - pad, bx1 + pad, by1 + pad)
                        cam, _why = DG.camera_for(fg, dsm, fcfg)
                        zc = DG.crown_height(geo, q, dsm, fcfg)
                        ogsd = float(min(CF.gsd_m(geo, (bx0 + bx1) / 2.0, (by0 + by1) / 2.0)))
                        native = ((cam.z - zc) / cam.f) / ogsd if (cam is not None and zc is not None) else 1.0
                        # up to DETAIL_MAX_PX across: a 35 m crown keeps the frame's 6 mm
                        # (at 6,000 px and a wider margin tree9's detail was 1.06 cm)
                        dstep = max(native, (win[2] - win[0]) / DETAIL_MAX_PX, (win[3] - win[1]) / DETAIL_MAX_PX,
                                    float((cfg or {}).get("detail_res_m") or 0.0) / ogsd)
                        if dstep < 0.8 * step:
                            r2 = DG.overlay_on(geo, frame, dsm, fcfg, step=dstep, window=win)
                            if r2 is not None:
                                detail.append(r2)
                                detail_labels.append(label)
                    except Exception:
                        logging.info("[canopy_finder] native detail of %s not made", label, exc_info=True)
                self.done.emit({"ortho": ortho, "frame": frame, "geo": geo, "rgba": rgba, "xy": xy,
                                "step": step, "base": base, "dsm_polys": projected, "frame_align": fnote,
                                "detail": detail, "detail_labels": detail_labels})
            except Exception as e:
                logging.info("[canopy_finder] overlay of %s failed", frame, exc_info=True)
                errors.append(f"{os.path.basename(frame)}: {e}")
        if errors:
            self.failed.emit("\n".join(errors))

    @staticmethod
    def _base(ortho, rgba, xy, step):
        """The orthomosaic under the overlay, on its grid (for the preview)."""
        try:
            h, w = rgba.shape[:2]
            x0, y0 = xy
            nb = CF.file_band_count(ortho)
            r = CF.read_raw_window(ortho, x0, y0, x0 + w * step, y0 + h * step, bands=list(range(min(3, nb))),
                                   factor=step if step > 1.5 else 1.0)
            arr, real = r[0], r[1]
            arr = cv2.resize(np.ascontiguousarray(arr), (w, h), interpolation=cv2.INTER_AREA)
            real = cv2.resize(real.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            if arr.ndim == 2:
                arr = arr[:, :, None]
            base = arr if arr.dtype == np.uint8 else CF.to_uint8(arr, real)
            if base.shape[2] < 3:
                base = np.repeat(base[:, :, :1], 3, axis=2)
            return base
        except Exception:
            logging.info("[canopy_finder] the orthomosaic under the overlay was not read", exc_info=True)
            return None


class StitchWorker(QtCore.QThread):
    """Big crowns stitched from their raw frames (dsm_geometry.stitch_crown),
    one after another, off the GUI thread. Each frame is placed by its matched
    crown (or its alignment on the mosaic); a frame only the GPS places (15-30 m
    off on a Phase One flight) is left out. One `done` per crown: a dict with
    the stitch, the GeoTIFF written and the orthomosaic under it."""
    done = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)
    progress = QtCore.pyqtSignal(str)

    def __init__(self, ortho_fp, jobs, dsm_fp, cfg, out_dir, parent=None, res_m=None, write=True,
                 write_frames=False):
        super().__init__(parent)
        self.args = (ortho_fp, list(jobs), dsm_fp, dict(cfg or {}), out_dir)
        self.res_m = res_m                  # None: the frames' own pixel
        self.write = write                  # False: kept in memory only (the Annotator; a full disk)
        self.write_frames = write_frames    # also each frame's own crown, <crown>_<frame>.tif
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        import re
        from . import dsm_geometry as DG
        ortho, jobs, dsm_fp, cfg, out_dir = self.args
        try:
            geo = CF.frame_for(ortho, ax={})
            if geo is None or not geo.located or geo.kind != "geotiff":
                raise ValueError(f"{os.path.basename(ortho)} is not a georeferenced GeoTIFF")
            dsm = DG.open_dsm(dsm_fp, cfg.get("dsm_surface_offset") or 0.0)
        except Exception as e:
            logging.info("[canopy_finder] stitching failed", exc_info=True)
            self.failed.emit(str(e) or e.__class__.__name__)
            return
        errors = []
        for job in jobs:
            if self._cancel:
                return
            g = job["group"]
            try:
                src_geo, src_pts = job["src_geo"], np.asarray(job["src_pts"], np.float64)
                crown_px = DG.crown_on_mosaic(geo, src_geo, src_pts)
                got = DG.place_frames(job["frames"], ortho, src_geo, src_pts, dsm, dsm_fp, cfg,
                                      cancel=lambda: self._cancel,
                                      progress=lambda m, g=g: self.progress.emit(f"{g}: {m}…"))
                if got is None:
                    return
                frames, left_out = got
                if not frames:
                    errors.append(f"{g}: no frame could be placed on the mosaic")
                    continue
                name = re.sub(r"[^\w.-]+", "_", str(g)) + (f"_{job['tag']}" if job.get("tag") else "")
                on_frame = None
                if self.write and self.write_frames:
                    os.makedirs(out_dir, exist_ok=True)

                    def on_frame(fp, rgba, xy, step, name=name):
                        DG.write_stitched(ortho, geo, {"rgba": rgba, "xy": xy, "step": step}, os.path.join(
                            out_dir, f"{name}_{os.path.splitext(os.path.basename(str(fp)))[0]}.tif"))
                res = DG.stitch_crown(geo, crown_px, frames, dsm, res_m=self.res_m, cancel=lambda: self._cancel,
                                      progress=lambda m, g=g: self.progress.emit(f"{g}: {m}…"), on_frame=on_frame,
                                      order="given")
                if res is None:
                    return
                if not res["used"]:
                    errors.append(f"{g}: " + "; ".join(f"{os.path.basename(str(fp))} {why}"
                                                       for fp, why in res["skipped"]))
                    continue
                res["skipped"] = left_out + res["skipped"]
                out_fp = os.path.join(out_dir or "", f"{name}_stitched.tif")
                if self.write:
                    os.makedirs(out_dir, exist_ok=True)
                    DG.write_stitched(ortho, geo, res, out_fp)
                base = OverlayWorker._base(ortho, res["rgba"], res["xy"], res["step"])
                self.done.emit({"group": g, "ortho": ortho, "geo": geo, "out_fp": out_fp, "res": res,
                                "base": base, "best": job.get("best"), "written": bool(self.write),
                                "cache_key": job.get("cache_key")})
            except Exception as e:
                logging.info("[canopy_finder] stitching %s failed", g, exc_info=True)
                errors.append(f"{g}: {e}")
        if errors:
            self.failed.emit("\n".join(errors))


#: outline colours in the preview, by what the outline is
OUTLINE_STYLE = {
    "dsm": ("#ffd600", QtCore.Qt.DashLine, "the frame's polygon projected through the DSM"),
    "found": ("#00e676", QtCore.Qt.SolidLine, "found by registration"),
    "anchored": ("#e040fb", QtCore.Qt.SolidLine, "anchored on a found crown of the same frame"),
    "geo": ("#40c4ff", QtCore.Qt.SolidLine, "DSM projection kept (low score) / geo only"),
    "low_score": ("#ff9100", QtCore.Qt.SolidLine, "low score"),
}


class OverlayPreview(QtWidgets.QDialog):
    """Raw frames on the DSM over the orthomosaic under them, in the
    orthomosaic's pixel coordinates: one layer per frame (tick to show), the
    frames' polygons projected through the DSM (dashed) and the outlines Find
    canopy put on the orthomosaic (solid), an opacity slider, and more frames
    one click away. For an orthomosaic not open in this project."""

    def __init__(self, ortho, opacity=70, parent=None, add_frames=None):
        super().__init__(parent)
        self.ortho = ortho
        self.setWindowTitle(f"Frames on {os.path.basename(ortho)}")
        self.setWindowFlags(self.windowFlags() & ~QtCore.Qt.WindowContextHelpButtonHint)
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        self.resize(1100, 820)
        self.layers = {}            # normcase frame -> {"items": [...], "outlines": [...], "out_fp", "list_item"}
        self.out_fp = None
        lay = QtWidgets.QVBoxLayout(self)
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.scene = QtWidgets.QGraphicsScene(self)
        self.scene.setBackgroundBrush(QtGui.QColor(30, 30, 30))
        self.view = QtWidgets.QGraphicsView(self.scene)
        self.view.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        self.view.setRenderHint(QtGui.QPainter.Antialiasing)
        self.view.setDragMode(QtWidgets.QGraphicsView.ScrollHandDrag)
        self.view.setTransformationAnchor(QtWidgets.QGraphicsView.AnchorUnderMouse)
        self.view.wheelEvent = self._wheel
        split.addWidget(self.view)
        side = QtWidgets.QWidget()
        sl = QtWidgets.QVBoxLayout(side)
        sl.setContentsMargins(4, 0, 0, 0)
        sl.addWidget(QtWidgets.QLabel("<b>Frames</b> (tick to show)"))
        self.layer_list = QtWidgets.QListWidget()
        self.layer_list.itemChanged.connect(self._layer_toggled)
        self.layer_list.itemDoubleClicked.connect(self._zoom_layer)
        self.layer_list.setToolTip("Double-click: zoom to that frame")
        sl.addWidget(self.layer_list, 1)
        self.cb_outlines = QtWidgets.QCheckBox("Polygon outlines")
        self.cb_outlines.setChecked(True)
        self.cb_outlines.toggled.connect(self._outlines_toggled)
        sl.addWidget(self.cb_outlines)
        legend = "<br>".join(f"<span style='color:{c}'>{'┄┄' if st == QtCore.Qt.DashLine else '━━'}</span> {txt}"
                             for c, st, txt in OUTLINE_STYLE.values())
        lg = QtWidgets.QLabel(f"<span style='font-size:8pt'>{legend}</span>")
        lg.setWordWrap(True)
        sl.addWidget(lg)
        self.btn_add = QtWidgets.QPushButton("Add frames…")
        self.btn_add.setToolTip("Lay more raw frames over this orthomosaic (their EXIF GPS + the DSM)")
        self.btn_add.setEnabled(add_frames is not None)
        if add_frames is not None:
            self.btn_add.clicked.connect(lambda: add_frames(self))
        sl.addWidget(self.btn_add)
        split.addWidget(side)
        split.setStretchFactor(0, 1)
        split.setSizes([860, 240])
        lay.addWidget(split, 1)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Frame opacity"))
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setRange(0, 100)
        self.slider.setValue(int(opacity))
        self.slider.valueChanged.connect(self._set_opacity)
        row.addWidget(self.slider, 1)
        row.addWidget(QtWidgets.QLabel("<span style='color:gray'>wheel: zoom · drag: pan</span>"))
        self.b_dir = QtWidgets.QPushButton("Open folder")
        self.b_dir.setEnabled(False)
        self.b_dir.clicked.connect(lambda: self.out_fp and QtGui.QDesktopServices.openUrl(
            QtCore.QUrl.fromLocalFile(os.path.dirname(self.out_fp))))
        b_close = QtWidgets.QPushButton("Close")
        b_close.clicked.connect(self.close)
        row.addWidget(self.b_dir)
        row.addWidget(b_close)
        lay.addLayout(row)
        self.info = QtWidgets.QLabel()
        self.info.setStyleSheet("color: gray")
        self.info.setWordWrap(True)
        lay.addWidget(self.info)

    # the overlay of the first frame (tests / callers that know one frame)
    @property
    def item(self):
        for L in self.layers.values():
            return L["overlay"]
        return None

    @staticmethod
    def _pix(a, fmt, ch):
        a = np.ascontiguousarray(a)
        return QtGui.QPixmap.fromImage(QtGui.QImage(a.data, a.shape[1], a.shape[0], ch * a.shape[1], fmt).copy())

    def add_layer(self, d, outlines=(), out_fp=None):
        """d: an OverlayWorker result; outlines: [(label, (N, 2) ortho px,
        kind)] -- kind a key of OUTLINE_STYLE. The same frame again replaces
        its layer."""
        key = os.path.normcase(os.path.abspath(d["frame"]))
        if key in self.layers:
            self._drop_layer(key)
        x0, y0 = d["xy"]
        step = float(d["step"])
        items = []
        tr = QtGui.QTransform.fromScale(step, step)
        if d.get("base") is not None:
            b = self.scene.addPixmap(self._pix(d["base"][:, :, :3], QtGui.QImage.Format_RGB888, 3))
            b.setPos(x0, y0); b.setTransform(tr); b.setZValue(0)
            b.setTransformationMode(QtCore.Qt.SmoothTransformation)
            items.append(b)
        ov = self.scene.addPixmap(self._pix(d["rgba"], QtGui.QImage.Format_RGBA8888, 4))
        ov.setPos(x0, y0); ov.setTransform(tr); ov.setZValue(1)
        ov.setTransformationMode(QtCore.Qt.SmoothTransformation)
        ov.setOpacity(self.slider.value() / 100.0)
        ov.setToolTip(os.path.basename(d["frame"]))
        outl = []
        allo = [(lab, pts, "dsm") for lab, pts in d.get("dsm_polys") or []] + list(outlines or [])
        for lab, pts, kind in allo:
            col, style, _t = OUTLINE_STYLE.get(kind, OUTLINE_STYLE["found"])
            pts = np.asarray(pts, np.float64).reshape(-1, 2)
            if len(pts) < 3:
                continue
            pen = QtGui.QPen(QtGui.QColor(col), 2.0 if kind == "dsm" else 2.5, style)
            pen.setCosmetic(True)
            poly = self.scene.addPolygon(QtGui.QPolygonF([QtCore.QPointF(float(x), float(y)) for x, y in pts]), pen)
            poly.setZValue(3 if kind == "dsm" else 4)
            poly.setToolTip(f"{lab}: {OUTLINE_STYLE.get(kind, ('', '', kind))[2]}")
            outl.append(poly)
            if kind != "dsm":
                txt = self.scene.addSimpleText(str(lab))
                txt.setBrush(QtGui.QBrush(QtGui.QColor(col)))
                txt.setFlag(QtWidgets.QGraphicsItem.ItemIgnoresTransformations)
                txt.setPos(float(pts[:, 0].min()), float(pts[:, 1].min()))
                txt.setZValue(5)
                outl.append(txt)
        for it in outl:
            it.setVisible(self.cb_outlines.isChecked())
        h, w = d["rgba"].shape[:2]
        try:
            px_m = step * min(CF.gsd_m(d["geo"], x0, y0))
        except Exception:
            px_m = 0.0
        li = QtWidgets.QListWidgetItem(f"{os.path.basename(d['frame'])}"
                                       + (f"  ({w * px_m:.0f} × {h * px_m:.0f} m)" if px_m else ""))
        li.setFlags(li.flags() | QtCore.Qt.ItemIsUserCheckable)
        li.setCheckState(QtCore.Qt.Checked)
        li.setData(QtCore.Qt.UserRole, key)
        li.setToolTip("\n".join(x for x in (out_fp or d["frame"], d.get("frame_align") or "") if x))
        if d.get("frame_align"):
            li.setText(li.text() + ("  ✔ aligned" if str(d["frame_align"]).startswith("frame aligned")
                                    else "  ✘ not aligned"))
        self.layer_list.blockSignals(True)
        self.layer_list.addItem(li)
        self.layer_list.blockSignals(False)
        self.layers[key] = {"items": items, "overlay": ov, "outlines": outl, "out_fp": out_fp, "list_item": li,
                            "rect": QtCore.QRectF(x0, y0, w * step, h * step)}
        if out_fp:
            self.out_fp = out_fp
            self.b_dir.setEnabled(True)
            self.info.setText(f"GeoTIFFs (RGB + transparency, the orthomosaic's coordinates) in "
                              f"{os.path.dirname(out_fp)}")
        QtCore.QTimer.singleShot(0, self.fit_all)
        return self.layers[key]

    def _drop_layer(self, key):
        L = self.layers.pop(key, None)
        if not L:
            return
        for it in L["items"] + [L["overlay"]] + L["outlines"]:
            self.scene.removeItem(it)
        row = self.layer_list.row(L["list_item"])
        if row >= 0:
            self.layer_list.takeItem(row)

    def fit_all(self):
        r = QtCore.QRectF()
        for L in self.layers.values():
            r = r.united(L["rect"])
        if not r.isEmpty():
            self.view.fitInView(r.adjusted(-r.width() * 0.03, -r.height() * 0.03, r.width() * 0.03,
                                           r.height() * 0.03), QtCore.Qt.KeepAspectRatio)

    def _zoom_layer(self, li):
        L = self.layers.get(li.data(QtCore.Qt.UserRole))
        if L:
            self.view.fitInView(L["rect"], QtCore.Qt.KeepAspectRatio)

    def _layer_toggled(self, li):
        L = self.layers.get(li.data(QtCore.Qt.UserRole))
        if not L:
            return
        on = li.checkState() == QtCore.Qt.Checked
        L["overlay"].setVisible(on)
        for it in L["outlines"]:
            it.setVisible(on and self.cb_outlines.isChecked())

    def _outlines_toggled(self, on):
        for L in self.layers.values():
            vis = L["list_item"].checkState() == QtCore.Qt.Checked
            for it in L["outlines"]:
                it.setVisible(on and vis)

    def _set_opacity(self, v):
        for L in self.layers.values():
            L["overlay"].setOpacity(v / 100.0)

    def _wheel(self, ev):
        f = 1.25 if ev.angleDelta().y() > 0 else 0.8
        self.view.scale(f, f)


class TempOutline(QtWidgets.QGraphicsPolygonItem):
    """A found crown not saved yet, drawn dashed in a grid viewer. Drag it to
    move it; right-click to save it."""

    def __init__(self, poly, dialog, viewer, row, status):
        super().__init__(poly)
        self.dialog, self.viewer, self.row = dialog, viewer, row
        self._canopy_temp = True
        col = QtGui.QColor("#ffeb3b" if status in ("found", "geo") else "#ff9800")
        pen = QtGui.QPen(col, 0, QtCore.Qt.DashLine)
        pen.setCosmetic(True); pen.setWidthF(2.0)
        self.setPen(pen)
        self.setBrush(QtGui.QBrush(QtGui.QColor(255, 235, 59, 25)))
        self.setZValue(1e6)
        self.setFlags(QtWidgets.QGraphicsItem.ItemIsMovable | QtWidgets.QGraphicsItem.ItemIsSelectable)
        self.setCursor(QtCore.Qt.SizeAllCursor)
        self.setToolTip(f"Found crown ({STATUS_TEXT.get(status, status)}) — not saved.\n"
                        "Drag to move it; right-click to save it.")

    def mouseReleaseEvent(self, ev):
        super().mouseReleaseEvent(ev)
        try:
            self.dialog.temp_outline_moved(self)
        except RuntimeError:
            pass

    def contextMenuEvent(self, ev):
        m = QtWidgets.QMenu()
        a_save = m.addAction("Save this outline")
        a_repl = m.addAction("Save, replacing the existing one")
        ch = m.exec_(ev.screenPos())
        if ch in (a_save, a_repl) and self.row is not None:
            self.dialog.temp_outline_moved(self)
            st = self.dialog.save_row(self.row, replace=(ch == a_repl))
            if st == "exists":
                g = self.dialog.results[self.row][1].get("group", self.dialog.group)
                QtWidgets.QMessageBox.information(None, "Find canopy", f"'{g}' already exists on that image (kept).")
        ev.accept()


# ════════════════════════════════════════════════════════════════════════
# Dialog
# ════════════════════════════════════════════════════════════════════════
#: where the folded state of the sections is kept (tests use their own)
SETTINGS_ID = ("CanoPie", "CanoPie")


class Section(QtWidgets.QGroupBox):
    """A dialog section that folds to its title: click "▾ Title" / "▸ Title".
    Its controls live in `body`; the folded state is remembered."""

    def __init__(self, title, key=None, parent=None):
        super().__init__(parent)
        self._title = title
        self._key = f"canopy_finder/folded/{key or title}"
        self.body = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(4, 2, 4, 2)
        lay.addWidget(self.body)
        self.setCheckable(True)
        try:
            folded = QtCore.QSettings(*SETTINGS_ID).value(self._key, False, type=bool)
        except Exception:
            folded = False
        self.setChecked(not folded)
        self._fold(not folded, save=False)
        self.toggled.connect(self._fold)
        self.setToolTip("Click the title to fold / unfold this section")

    def _fold(self, open_, save=True):
        self.body.setVisible(bool(open_))
        self.setTitle(("▾ " if open_ else "▸ ") + self._title)
        self.setSizePolicy(QtWidgets.QSizePolicy.Preferred,
                           QtWidgets.QSizePolicy.Preferred if open_ else QtWidgets.QSizePolicy.Maximum)
        if save:
            try:
                QtCore.QSettings(*SETTINGS_ID).setValue(self._key, not open_)
            except Exception:
                pass

    def is_open(self):
        return self.isChecked()

    def set_open(self, on):
        self.setChecked(bool(on))


class CanopyFinderDialog(QtWidgets.QDialog):
    """Non-modal; one per ProjectTab (ProjectTab.open_canopy_finder). Also
    driven from code, hidden, by the Annotator's raw frames (raw_frames.py):
    configure(), run_when_ready(), placements() / load_placements()."""

    #: quiet mode: what a message box would have said
    problem = QtCore.pyqtSignal(str)
    #: a crown's results changed (search ended, placements loaded, crown moved): its group
    placements_changed = QtCore.pyqtSignal(str)
    #: what is being done now, for a progress bar elsewhere: (step, of steps -- 0, 0 when
    #: not counted --, what)
    activity = QtCore.pyqtSignal(int, int, str)

    COLS = ("Polygon", "Image", "Root / source", "Status", "Score", "Offset (m)", "Rotation (°)", "Saved",
            "Time (s)")

    def __init__(self, project_tab, group, source_fp):
        super().__init__(project_tab)
        self.pt = project_tab
        self.setWindowTitle("Find canopy in other images")
        self.setWindowFlags(self.windowFlags() & ~QtCore.Qt.WindowContextHelpButtonHint)
        self.setModal(False)
        self.resize(920, 640)
        self.setStyleSheet(STYLE)
        self.worker = None
        self.ctx = None
        self.ctxs = {}
        self.results = []            # [(Result, target dict, saved_state)]
        self._temp_items = []        # (viewer, item) dashed outlines of unsaved results
        self.browser = None
        self._crown_src = {}             # crowns on OTHER images than the source (polygon manager)
        self._ext_path = None            # (one folder; kept for callers -- see _ext_paths)
        self._ext_paths = []
        self._src_rec = None
        self._saved_fps = []
        self.scan_worker = None
        self._scan_cache = {}
        self.frames = CF.Frames(project_tab)
        self.src_kind = None
        from . import canopy_finder_meta as M
        M.set_cache_folder(getattr(project_tab, "project_folder", None))
        M.set_exiftool(getattr(project_tab, "exiftool_path", None))
        self._build_ui()
        self.set_source(group, source_fp)

    # ---------------- UI ----------------
    def _build_ui(self):
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 4)
        lay.setSpacing(4)
        src_box = self.sec_crowns = Section("Crowns")
        sf = QtWidgets.QGridLayout(src_box.body)
        self.source_combo = QtWidgets.QComboBox()
        self.source_combo.currentIndexChanged.connect(lambda _i: self._source_changed())
        sf.addWidget(QtWidgets.QLabel("Source image:"), 0, 0)
        sf.addWidget(self.source_combo, 0, 1, 1, 3)
        self.group_filter = QtWidgets.QLineEdit()
        self.group_filter.setPlaceholderText("filter polygons…")
        self.group_filter.textChanged.connect(self._filter_groups)
        b_gall = QtWidgets.QPushButton("All"); b_gnone = QtWidgets.QPushButton("None")
        b_gall.clicked.connect(lambda: self._tick_groups(True))
        b_gnone.clicked.connect(lambda: self._tick_groups(False))
        self.group_list = QtWidgets.QListWidget()
        self.group_list.setMaximumHeight(84)
        self.group_list.setToolTip("Tick one or several crowns of the source image: each is searched for. "
                                   "The highlighted one drives the image list below.")
        self.group_list.itemChanged.connect(lambda _it: self._groups_changed())
        self.group_list.currentItemChanged.connect(lambda cur, _prev: self._current_group_changed(cur))
        sf.addWidget(QtWidgets.QLabel("Polygons:"), 1, 0, QtCore.Qt.AlignTop)
        sf.addWidget(self.group_list, 1, 1, 2, 1)
        sf.addWidget(self.group_filter, 1, 2, 1, 2)
        sf.addWidget(b_gall, 2, 2); sf.addWidget(b_gnone, 2, 3)
        sf.setColumnStretch(1, 1)
        lay.addWidget(src_box)

        tgt_box = self.sec_targets = Section("Search in")
        tl = QtWidgets.QVBoxLayout(tgt_box.body)
        row = QtWidgets.QHBoxLayout()
        self.rb_root = QtWidgets.QRadioButton("Viewers of this root")
        self.rb_project = QtWidgets.QRadioButton("All roots of this project")
        self.rb_ext = QtWidgets.QRadioButton("Other folders / projects:")
        self.rb_root.setChecked(True)
        self.ext_btn = QtWidgets.QPushButton("Add folders…")
        self.ext_btn.setToolTip("Adds a folder of images (or a project folder) to the list; click again to add "
                                "more. Each folder is one flight: its nearest frames are searched")
        self.ext_sub_btn = QtWidgets.QPushButton("Add subfolders of…")
        self.ext_sub_btn.setToolTip("Every folder holding images under a parent folder (e.g. one per flight)")
        self.ext_rm_btn = QtWidgets.QPushButton("Remove")
        for w in (self.rb_root, self.rb_project, self.rb_ext, self.ext_btn, self.ext_sub_btn, self.ext_rm_btn):
            row.addWidget(w)
        row.addStretch(1)
        tl.addLayout(row)
        self.ext_list = QtWidgets.QListWidget()
        self.ext_list.setMaximumHeight(50)
        self.ext_list.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.ext_list.setVisible(False)
        tl.addWidget(self.ext_list)
        for rb in (self.rb_root, self.rb_project, self.rb_ext):
            rb.toggled.connect(lambda on: on and self._refresh_targets())
        self.rb_ext.toggled.connect(lambda on: self.ext_list.setVisible(on or bool(self._ext_paths)))
        self.ext_btn.clicked.connect(self._browse_external)
        self.ext_sub_btn.clicked.connect(self._browse_subfolders)
        self.ext_rm_btn.clicked.connect(self._remove_folders)
        self.target_list = QtWidgets.QListWidget()
        self.target_list.setMaximumHeight(120)
        tl.addWidget(self.target_list)
        sel = QtWidgets.QHBoxLayout()
        b_all = QtWidgets.QPushButton("Tick all covering")
        b_none = QtWidgets.QPushButton("Untick all")
        b_all.clicked.connect(lambda: self._tick_all(True))
        b_none.clicked.connect(lambda: self._tick_all(False))
        sel.addWidget(b_all); sel.addWidget(b_none); sel.addStretch(1)
        tl.addLayout(sel)
        lay.addWidget(tgt_box)

        # A digital surface model makes every raw frame a camera over the canopy
        # surface (canopie/dsm_geometry.py): the search starts where a crown
        # really appears in the frame, and a frame can be laid over the mosaic.
        dsm_box = self.sec_dsm = Section("Surface model (DSM)")
        dg = QtWidgets.QGridLayout(dsm_box.body)
        self.dsm_path = QtWidgets.QLineEdit()
        self.dsm_path.setPlaceholderText("none: raw frames are flat footprints")
        self.dsm_path.setToolTip("A DSM GeoTIFF (canopy surface elevations) covering the raw frames. Raw "
                                 "frames are then projected onto it as cameras: tall crowns away from the "
                                 "frame centre and tilted gimbals land where they really are.")
        b_dsm = QtWidgets.QPushButton("…"); b_dsm.setFixedWidth(28)
        b_dsm.clicked.connect(lambda: self._browse_tif(self.dsm_path, "Digital surface model (GeoTIFF)"))
        self.dsm_offset = QtWidgets.QDoubleSpinBox()
        self.dsm_offset.setRange(-500, 500); self.dsm_offset.setDecimals(1); self.dsm_offset.setSuffix(" m")
        self.dsm_offset.setMaximumWidth(90)
        self.dsm_offset.setToolTip("Added to the frames' GPS altitude to reach the DSM's vertical datum "
                                   "(e.g. ellipsoid vs. geoid). When the result is not a plausible height "
                                   "over the DSM, the height above take-off (or a typed flying height) is "
                                   "used over the DSM's lowest ground near the frame instead.")
        self.dsm_canopy = QtWidgets.QDoubleSpinBox()
        self.dsm_canopy.setRange(0, 100); self.dsm_canopy.setDecimals(1); self.dsm_canopy.setSuffix(" m")
        self.dsm_canopy.setMaximumWidth(90)
        self.dsm_canopy.setToolTip("Added to every elevation of the model. 0 for a surface model (DSM); the "
                                   "canopy height when the model is bare ground (a LiDAR DTM): the crowns "
                                   "are that high above it, and rays stop there.")
        self.cb_frame_align = QtWidgets.QCheckBox("Align each frame on the orthomosaic first")
        self.cb_frame_align.setChecked(True)
        self.cb_frame_align.setToolTip(
            "Register each WHOLE raw frame, orthorectified on the DSM, on the orthomosaic (StackReg and the "
            "exhaustive search; used when both agree within 5 m) and correct its camera position by the "
            "shift found -- its GPS error. One crown is too little to match a frame of another year; a whole "
            "frame is not. Every polygon of that frame then starts in the right place.")
        self.ortho_path = QtWidgets.QLineEdit()
        self.ortho_path.setPlaceholderText("the source, when it is a GeoTIFF")
        self.ortho_path.setToolTip("The orthomosaic raw frames are laid over (Overlay frame). Shown on its "
                                   "viewer when it is open in this project, else written as a GeoTIFF.")
        b_ortho = QtWidgets.QPushButton("…"); b_ortho.setFixedWidth(28)
        b_ortho.clicked.connect(lambda: self._browse_tif(self.ortho_path, "Orthomosaic (GeoTIFF)"))
        self.btn_overlay = QtWidgets.QPushButton("Overlay frame")
        self.btn_overlay.setToolTip("Orthorectify the raw frames of the selected results (Ctrl/Shift-click "
                                    "for several; none selected: the source frame) on the DSM and lay them "
                                    "over the orthomosaic, with their polygons; ground hidden from the camera "
                                    "stays transparent")
        self.btn_overlay.clicked.connect(self.overlay_selected)
        self.overlay_opacity = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.overlay_opacity.setRange(0, 100); self.overlay_opacity.setValue(70)
        self.overlay_opacity.setMaximumWidth(120)
        self.overlay_opacity.setToolTip("Opacity of the frames laid over the orthomosaic")
        self.overlay_opacity.valueChanged.connect(self._set_overlay_opacity)
        self.btn_overlay_clear = QtWidgets.QPushButton("Clear")
        self.btn_overlay_clear.setToolTip("Remove the frames laid over the orthomosaic")
        self.btn_overlay_clear.clicked.connect(self.clear_overlays)
        dg.addWidget(QtWidgets.QLabel("DSM:"), 0, 0); dg.addWidget(self.dsm_path, 0, 1); dg.addWidget(b_dsm, 0, 2)
        dg.addWidget(QtWidgets.QLabel("GPS altitude offset:"), 0, 3); dg.addWidget(self.dsm_offset, 0, 4)
        dg.addWidget(QtWidgets.QLabel("Canopy over the model:"), 0, 5); dg.addWidget(self.dsm_canopy, 0, 6)
        dg.addWidget(QtWidgets.QLabel("Orthomosaic:"), 1, 0); dg.addWidget(self.ortho_path, 1, 1)
        dg.addWidget(b_ortho, 1, 2)
        ov = QtWidgets.QHBoxLayout()
        ov.addWidget(self.btn_overlay); ov.addWidget(QtWidgets.QLabel("opacity")); ov.addWidget(self.overlay_opacity)
        ov.addWidget(self.btn_overlay_clear)
        dg.addLayout(ov, 1, 3, 1, 4)
        dg.addWidget(self.cb_frame_align, 2, 1, 1, 6)
        credit = QtWidgets.QLabel('<span style="color:gray"><i>Projection after '
                                  '<a href="https://github.com/pauzca/Overlay_drone_image">Overlay_drone_image</a> '
                                  '(Uzcátegui León &amp; Gonçalves, MIT)</i></span>')
        credit.setOpenExternalLinks(True)
        self.dsm_status = QtWidgets.QLabel()
        self.dsm_status.setWordWrap(True)
        self.dsm_status.setTextFormat(QtCore.Qt.RichText)
        dg.addWidget(self.dsm_status, 3, 0, 1, 7)
        dg.addWidget(credit, 4, 0, 1, 7)
        dg.setColumnStretch(1, 1)
        self._overlays = []          # (viewer, QGraphicsPixmapItem)
        self._user_shift = {}        # raw frame -> (dE, dN) m: where a crown the user moved puts its camera
        self._overlaid_frames = []   # the frames of the last overlay (redone when a crown is moved)
        self._overlay_redo = False
        self.overlay_worker = None
        self.stitch_worker = None
        self.quiet = False            # problems -> the `problem` signal, no message box
        self.annotator_mode = False   # every crown stitched (not only those no frame holds whole)
        self.render_only = False      # stitches made for the RenderCache only (crowns prepared ahead)
        self._stitch_waiting = False  # a stitch waits for the previous one
        self._stitch_gen = 0          # +1 when a crown is left: its waiting stitch is dropped
        self.detail_res_m = None      # the crown detail's pixel over the mosaic (None: the frame's own)
        self._start_after_scan = False
        self._skip_post = False
        self._overlay_keys = {}       # frame being laid over -> its RenderCache key
        self._stitched = {}          # (crown, folder) -> the last stitch's summary
        self._load_dsm_settings()
        self.dsm_path.editingFinished.connect(lambda: self._fields_changed(self.dsm_path))
        self.ortho_path.editingFinished.connect(lambda: self._fields_changed(self.ortho_path))
        QtCore.QTimer.singleShot(0, self._update_dsm_status)
        self.dsm_offset.valueChanged.connect(lambda _v: self._save_dsm_settings())
        self.dsm_canopy.valueChanged.connect(lambda _v: self._save_dsm_settings())
        self.cb_frame_align.toggled.connect(lambda _on: self._save_dsm_settings())
        lay.addWidget(dsm_box)

        opt = QtWidgets.QHBoxLayout()
        set_box = self.sec_reg = Section("Registration")
        f = QtWidgets.QFormLayout(set_box.body)
        self.method = QtWidgets.QComboBox()
        self.method.addItem("StackReg rigid (fast)", "stackreg")
        self.method.addItem("Exhaustive (rotation + shift search)", "exhaustive")
        self.method.addItem("Geo only (no registration)", "geo")
        def _dspin(lo, hi, val, dec=1, prefix="", suffix="", step=None):
            sp = QtWidgets.QDoubleSpinBox(); sp.setRange(lo, hi); sp.setDecimals(dec); sp.setValue(val)
            if prefix:
                sp.setPrefix(prefix)
            if suffix:
                sp.setSuffix(suffix)
            if step:
                sp.setSingleStep(step)
            return sp
        D = CF.DEFAULTS
        # per kind of image pair: GeoTIFF <-> GeoTIFF / a raw frame located by EXIF / no location
        self.radius = _dspin(0, 500, D["search_radius_m"], suffix=" m")
        self.angle = _dspin(0, 180, D["angle_range"], prefix="± ", suffix="°")
        self.radius_exif = _dspin(0, 1000, D["search_radius_exif_m"], suffix=" m")
        self.angle_exif = _dspin(0, 180, D["angle_range_exif"], prefix="± ", suffix="°")
        self.scale_lo = _dspin(0.3, 1.0, D["scale_min_exif"], dec=2, step=0.05)
        self.scale_hi = _dspin(1.0, 3.0, D["scale_max_exif"], dec=2, step=0.05)
        self.scale_exif = QtWidgets.QWidget()
        _sl = QtWidgets.QHBoxLayout(self.scale_exif); _sl.setContentsMargins(0, 0, 0, 0)
        _sl.addWidget(self.scale_lo); _sl.addWidget(QtWidgets.QLabel("–")); _sl.addWidget(self.scale_hi)
        self.radius_pct = _dspin(0, 100, D["search_radius_pct"], suffix=" % of the image")
        self.angle_pixel = _dspin(0, 180, D["angle_range_pixel"], prefix="± ", suffix="°")
        grid = QtWidgets.QGridLayout()
        for c, h in enumerate(("", "search radius", "rotation", "scale")):
            grid.addWidget(QtWidgets.QLabel(f"<i>{h}</i>"), 0, c)
        grid.addWidget(QtWidgets.QLabel("GeoTIFF ↔ GeoTIFF"), 1, 0)
        grid.addWidget(self.radius, 1, 1); grid.addWidget(self.angle, 1, 2)
        grid.addWidget(QtWidgets.QLabel("raw frames (EXIF GPS)"), 2, 0)
        grid.addWidget(self.radius_exif, 2, 1); grid.addWidget(self.angle_exif, 2, 2)
        grid.addWidget(self.scale_exif, 2, 3)
        grid.addWidget(QtWidgets.QLabel("no location (phenocam)"), 3, 0)
        grid.addWidget(self.radius_pct, 3, 1); grid.addWidget(self.angle_pixel, 3, 2)
        self.step = _dspin(0.1, 30, D["angle_step"], suffix="°")
        self.min_score = _dspin(-1, 1, D["min_ncc"], dec=2, step=0.05)
        # 10: the GPS of a Phase One flight ran ~15 m (about one exposure) ahead of its
        # frames, so the frame really over a crown was often the 6th-10th nearest by GPS
        self.k_near = QtWidgets.QSpinBox(); self.k_near.setRange(1, 50); self.k_near.setValue(10)
        kn = QtWidgets.QHBoxLayout(); kn.addWidget(self.k_near); kn.addWidget(QtWidgets.QLabel("per folder"))
        self.cb_best_frame = QtWidgets.QCheckBox("keep the best")
        self.cb_best_frame.setChecked(True)
        self.cb_best_frame.setToolTip(
            "A crown searched in several raw frames of one folder (the k nearest): keep the best one -- a frame "
            "aligned on the mosaic first, then the share of the crown inside the frame, then found (or the DSM "
            "projection of an aligned frame) over a low score, then the most vertical view of the crown, then "
            "the higher score. The others are marked "
            "'alternative' (left out of Save all and the export; right-click to restore).")
        kn.addWidget(self.cb_best_frame)
        self.cb_review = QtWidgets.QCheckBox("let me check first")
        self.cb_review.setChecked(True)
        self.cb_review.setToolTip(
            "Nothing is chosen or saved after the search: every frame matched stays, ranked, the best one "
            "suggested, and the canopy browser opens on them. Pick one with \"Use this frame\" (browser or "
            "right-click in the table): it is kept (and saved), the others are set aside. Untick to choose "
            "the best automatically.")
        self.cb_best_frame.toggled.connect(self.cb_review.setEnabled)
        kn.addWidget(self.cb_review)
        kn.addStretch(1)
        self.workers = QtWidgets.QSpinBox(); self.workers.setRange(1, max(1, os.cpu_count() or 1))
        self.workers.setValue(search_workers())
        self.workers.setToolTip(f"Images searched at once, in separate worker processes "
                                f"({os.cpu_count()} logical cores here). The default leaves most cores to "
                                f"the app and the system; the searches run at below-normal priority.")
        f.addRow("Method:", self.method)
        f.addRow(grid)
        for w in (self.step, self.min_score, self.workers):
            w.setMaximumWidth(90)
        self.k_near.setMaximumWidth(60)
        for w in (self.radius, self.angle, self.radius_exif, self.angle_exif, self.radius_pct, self.angle_pixel):
            w.setMaximumWidth(150)
        g2 = QtWidgets.QGridLayout()
        g2.setHorizontalSpacing(6); g2.setVerticalSpacing(2)
        g2.addWidget(QtWidgets.QLabel("Rotation step:"), 0, 0); g2.addWidget(self.step, 0, 1)
        g2.addWidget(QtWidgets.QLabel("Min score (NCC):"), 0, 2); g2.addWidget(self.min_score, 0, 3)
        lk = QtWidgets.QLabel("Nearest raw frames:")
        lk.setToolTip("KD-tree on the GPS of the frames: the k nearest the crown in each folder. Only their "
                      "headers are read to find them; each of the k frames is then read whole (a Phase One "
                      "P5 frame is ~55 MB -- from Google Drive it lands in Drive's local cache)")
        g2.addWidget(lk, 1, 0); g2.addLayout(kn, 1, 1)
        g2.addWidget(QtWidgets.QLabel("Parallel searches:"), 1, 2); g2.addWidget(self.workers, 1, 3)
        # Source resolution: a huge source (a Phase One P5 crown square was
        # 11,250 px at 6.5 mm) is read reduced; the match is mapped back to the
        # full-resolution coordinates
        self.src_res = QtWidgets.QComboBox()
        self.src_res.addItem("Auto (≤ 2048 px)", "auto")
        for lab, v in (("Full", 1), ("½", 2), ("¼", 4), ("⅛", 8), ("1/16", 16)):
            self.src_res.addItem(lab, v)
        self.src_res.setToolTip("Resolution the source crown is read and matched at. Lower is much faster "
                                "for very large frames (Phase One); the polygon found is still in each "
                                "image's full-resolution coordinates. The match itself runs at about the "
                                "coarser image's resolution anyway.")
        self.src_res.setMaximumWidth(130)
        g2.addWidget(QtWidgets.QLabel("Source resolution:"), 2, 0); g2.addWidget(self.src_res, 2, 1)
        self.cb_hist = QtWidgets.QCheckBox("Match colours first")
        self.cb_hist.setChecked(True)
        self.cb_hist.setToolTip("Match the source crown's colours (per band) to the target where it is "
                                "expected, before registering: images of different dates / cameras "
                                "(a dry-season Phase One frame against a wet-season orthomosaic). "
                                "The result is still scored on the source as it is.")
        g2.addWidget(self.cb_hist, 2, 2, 1, 2)
        # Coarse to fine: the search is made on a low-resolution grid (crown
        # ~64 px across), then refined around that answer at high resolution
        # (crown up to 1,024 px): the outline kept is the refined one
        self.cb_fast = QtWidgets.QCheckBox("Fast: find at low resolution, refine at high")
        self.cb_fast.setChecked(True)
        self.cb_fast.setToolTip(
            "Search the crown on a coarse grid first (all scales, rotations and the whole search radius, the "
            "crown ~64 px across: several times faster on large frames such as Phase One), then refine that "
            "answer at high resolution (±2 m, ±2°, ±3 % scale, the crown up to 1,024 px across). The outline "
            "saved is the high-resolution one; if the refinement is not confident the coarse match is kept "
            "and the result says so. Untick for the single full-resolution search.")
        g2.addWidget(self.cb_fast, 3, 0, 1, 4)
        # Two orthomosaics: search near the image's own shift (see CF.DEFAULTS["ortho_shift"])
        self.cb_ortho_shift = QtWidgets.QCheckBox("Between orthomosaics: search only within")
        self.cb_ortho_shift.setChecked(True)
        self.ortho_shift_radius = _dspin(1, 50, D["ortho_shift_radius_m"], suffix=" m")
        self.ortho_shift_radius.setMaximumWidth(90)
        _tip = ("When the source and the target are both orthomosaics (or other georeferenced images), the "
                "target's own shift against the source is measured around the crown first (a wide window, two "
                "methods that must agree), and the crown is searched only this close to where that shift puts "
                "it. Orthomosaics of different surveys often sit metres apart, and a wide free search can land "
                "on a neighbouring crown that looks alike, with a good score. A match with a low score, or more "
                "than 3 m from where the shift puts the crown, is not kept: the outline is then placed by the "
                "shift alone (shown as geo only, and the result says so). If the shift cannot be measured at a "
                "crown, the shift the other crowns measured on that image is used. Raw frames are not affected.")
        self.cb_ortho_shift.setToolTip(_tip); self.ortho_shift_radius.setToolTip(_tip)
        _os = QtWidgets.QHBoxLayout(); _os.setContentsMargins(0, 0, 0, 0)
        _os.addWidget(self.cb_ortho_shift); _os.addWidget(self.ortho_shift_radius)
        _os.addWidget(QtWidgets.QLabel("of the image's own shift")); _os.addStretch(1)
        g2.addLayout(_os, 4, 0, 1, 5)
        self.cb_ortho_shift.toggled.connect(self.ortho_shift_radius.setEnabled)
        g2.setColumnStretch(4, 1)
        f.addRow(g2)
        self.method.currentIndexChanged.connect(self._method_changed)
        self.k_near.valueChanged.connect(lambda _v: self._refresh_targets())
        opt.addWidget(set_box)

        act_box = self.sec_found = Section("When found")
        al = QtWidgets.QVBoxLayout(act_box.body)
        self.cb_save = QtWidgets.QCheckBox("Save found polygons to this project's images (same group)")
        self.cb_replace = QtWidgets.QCheckBox("Replace an existing polygon of this group (zip backup first)")
        self.cb_zoom = QtWidgets.QCheckBox("Zoom the viewers to the crown")
        self.cb_browser = QtWidgets.QCheckBox("Open the canopy browser")
        self.cb_save.setChecked(True); self.cb_zoom.setChecked(True); self.cb_browser.setChecked(True)
        self.cb_overlay_after = QtWidgets.QCheckBox("Overlay the matched frames on the orthomosaic (DSM)")
        self.cb_overlay_after.setChecked(False)
        self.cb_overlay_after.setToolTip(
            "When the search ends, lay every matched raw frame over the orthomosaic through the DSM (the same "
            "as Overlay frame on all of them): on its viewer when it is open here, else in the preview window. "
            "Needs the DSM and the orthomosaic of the Surface model section. Off by default: it reads each "
            "frame again (a Phase One frame is ~55 MB).")
        try:
            self.cb_overlay_after.setChecked(
                str(QtCore.QSettings(*SETTINGS_ID).value("canopy_finder/overlay_after", "false")).lower() == "true")
        except Exception:
            pass
        self.cb_overlay_after.toggled.connect(self._save_overlay_after)
        self.cb_stitch = QtWidgets.QCheckBox("Stitch a big crown no single frame holds whole (GeoTIFF)")
        self.cb_stitch.setChecked(True)
        self.cb_stitch.setToolTip(
            "When the search ends, a crown that no raw frame shows whole is stitched from the frames it was "
            "found in: each frame orthorectified on the DSM over the crown only, placed by its matched crown, "
            "moved by one StackReg against the frames already laid and its colours matched to them, the most "
            "vertical on top. Written as <crown>_stitched.tif (RGB + transparency, on the orthomosaic's grid "
            "and in its CRS, at the pixel chosen beside: the frames' own ~6 mm, or coarser) in the export "
            "folder, and laid over the orthomosaic's viewer (or the preview). Runs while the frames are still "
            "cached: a 35 m crown from five frames ~20 s at 2 cm, ~50 s at its native 6 mm. Needs the DSM and "
            "the orthomosaic of the Surface model section.")
        try:
            self.cb_stitch.setChecked(
                str(QtCore.QSettings(*SETTINGS_ID).value("canopy_finder/stitch_after", "true")).lower() == "true")
        except Exception:
            pass
        self.cb_stitch.toggled.connect(self._save_stitch_after)
        self.stitch_res = QtWidgets.QComboBox()
        for txt, val in (("frames' own pixel", None), ("1 cm", 0.01), ("2 cm", 0.02)):
            self.stitch_res.addItem(txt, val)
        self.stitch_res.setToolTip("The stitched crown's pixel. The frames' own (~6 mm on a Phase One frame at "
                                   "BCI) keeps every leaf: ~190 MB and ~50 s for a 35 m crown; 2 cm: ~20 MB, "
                                   "~20 s. A stitch is at most 8,000 px across.")
        try:
            self.stitch_res.setCurrentIndex(int(QtCore.QSettings(*SETTINGS_ID).value("canopy_finder/stitch_res", 0)))
        except Exception:
            pass
        self.stitch_res.currentIndexChanged.connect(
            lambda i: QtCore.QSettings(*SETTINGS_ID).setValue("canopy_finder/stitch_res", int(i)))
        stitch_row = QtWidgets.QHBoxLayout()
        stitch_row.setContentsMargins(0, 0, 0, 0)
        stitch_row.addWidget(self.cb_stitch)
        stitch_row.addWidget(self.stitch_res)
        stitch_row.addStretch(1)
        for w in (self.cb_save, self.cb_replace, self.cb_zoom, self.cb_browser, self.cb_overlay_after):
            al.addWidget(w)
        al.addLayout(stitch_row)
        al.addWidget(QtWidgets.QLabel("<i>Images of another project / folder are never written to.</i>"))
        al.addStretch(1)
        opt.addWidget(act_box, 1)
        opt.setAlignment(set_box, QtCore.Qt.AlignTop)
        opt.setAlignment(act_box, QtCore.Qt.AlignTop)
        lay.addLayout(opt)

        run = QtWidgets.QHBoxLayout()
        self.btn_find = QtWidgets.QPushButton("Find")
        self.btn_find.setObjectName("primary")
        self.btn_find.setDefault(True)
        self.btn_stop = QtWidgets.QPushButton("Stop"); self.btn_stop.setEnabled(False)
        self.progress = QtWidgets.QProgressBar(); self.progress.setTextVisible(True)
        self.btn_find.clicked.connect(self.start)
        self.btn_stop.clicked.connect(self.stop)
        run.addWidget(self.btn_find); run.addWidget(self.btn_stop); run.addWidget(self.progress, 1)
        # A frame whose EXIF has GPS but no height above ground (Phase One P5:
        # altitude above the ellipsoid only) and no neighbour frame to measure
        # its ground size from cannot be located without it.
        self.btn_height = QtWidgets.QPushButton("Height above ground…")
        self.btn_height.setToolTip("Height of the camera above the ground for the frames in the source "
                                   "image's folder: needed when their EXIF has GPS but no height above "
                                   "ground and there is no overlapping frame to measure it from")
        self.btn_height.clicked.connect(self._set_flying_height)
        run.addWidget(self.btn_height)
        lay.addLayout(run)

        self.table = QtWidgets.QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.cellDoubleClicked.connect(lambda r, _c: self.show_result(r))
        self.table.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._table_menu)
        self.table.setMinimumHeight(140)
        self.table.verticalHeader().setDefaultSectionSize(20)
        lay.addWidget(self.table, 1)

        bottom = QtWidgets.QHBoxLayout()
        self.ex_format = QtWidgets.QComboBox()
        for key, label in CF.EXPORT_FORMATS.items():
            self.ex_format.addItem(label, key)
        self.ex_format.setToolTip("The crop of the crown in the source and in every image it was found in, "
                                  "all aligned on the source crop (same grid: they stack), plus one metadata CSV")
        self.ex_dir = QtWidgets.QLineEdit(self.default_export_dir())
        self.ex_dir.setPlaceholderText("export folder")
        self.ex_dir.setToolTip("Default: canopy_exports inside this project. One sub-folder per crown.")
        self.ex_dir_btn = QtWidgets.QPushButton("…")
        self.ex_dir_btn.setFixedWidth(28)
        self.ex_dir_btn.setToolTip("Choose another folder")
        self.ex_dir_btn.clicked.connect(self._browse_export_dir)
        self.btn_export = QtWidgets.QPushButton("Export crowns")
        self.btn_export.setToolTip("Aligned crops of the source and targets + metadata CSV; rejected results "
                                   "are left out")
        self.btn_export.clicked.connect(lambda: self.export())
        self.btn_save_all = QtWidgets.QPushButton("Save all")
        self.btn_save_all.setToolTip("Save every outline not saved yet (found, low score, geo) "
                                     "on this project's images")
        self.btn_save_all.clicked.connect(lambda: self.save_all())
        self.btn_browser = QtWidgets.QPushButton("Canopy browser")
        self.btn_browser.clicked.connect(self.open_browser)
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(self.close)
        bottom.addWidget(QtWidgets.QLabel("Export:"))
        bottom.addWidget(self.ex_format)
        bottom.addWidget(self.ex_dir, 1)
        bottom.addWidget(self.ex_dir_btn)
        bottom.addWidget(self.btn_export)
        bottom.addStretch(1)
        bottom.addWidget(self.btn_save_all); bottom.addWidget(self.btn_browser); bottom.addWidget(close)
        lay.addLayout(bottom)
        for sec in (self.sec_crowns, self.sec_targets, self.sec_dsm, self.sec_reg, self.sec_found):
            bl = sec.body.layout()
            bl.setContentsMargins(4, 2, 4, 2)
            if isinstance(bl, QtWidgets.QFormLayout):
                bl.setVerticalSpacing(2)
            elif isinstance(bl, QtWidgets.QGridLayout):
                bl.setVerticalSpacing(3)
            else:
                bl.setSpacing(3)
        grid.setVerticalSpacing(2)
        self._set_result_buttons()

    def _method_changed(self):
        exh = self.method.currentData() == "exhaustive"
        geo = self.method.currentData() == "geo"
        for w in (self.angle, self.angle_exif, self.angle_pixel, self.step):
            w.setEnabled(exh)
        for w in (self.radius, self.radius_exif, self.radius_pct, self.scale_lo, self.scale_hi, self.min_score):
            w.setEnabled(not geo)

    def default_export_dir(self):
        pf = getattr(self.pt, "project_folder", None)
        return os.path.join(pf, "canopy_exports") if pf else ""

    def _browse_export_dir(self):
        start = self.ex_dir.text().strip() or self.default_export_dir()
        while start and not os.path.isdir(start):
            start = os.path.dirname(start) if os.path.dirname(start) != start else ""
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Export the crowns into…", start)
        if d:
            self.ex_dir.setText(os.path.normpath(d))

    # ---------------- DSM / overlay ----------------
    def _browse_tif(self, edit, title):
        start = edit.text().strip() or getattr(self.pt, "project_folder", "") or ""
        fp, _f = QtWidgets.QFileDialog.getOpenFileName(self, title, start,
                                                       "GeoTIFF (*.tif *.tiff *.cogref);;All files (*)")
        if fp:
            edit.setText(os.path.normpath(fp))
            self._fields_changed(edit)

    def _fields_changed(self, edit=None):
        """A file was chosen / typed: an orthomosaic put in the DSM field (or the
        reverse) moves to its own field, and the other field is filled with the
        file next to it playing the other role (..._dsm.tif next to
        ..._orthomosaic.tif) when it is empty or holds the wrong kind of file."""
        from . import dsm_geometry as DG
        moved = ""
        try:
            if edit is not None:
                fp = edit.text().strip()
                role = DG.raster_role(fp)[0] if fp and os.path.exists(fp) else None
                if edit is self.dsm_path and role == "image":
                    self.ortho_path.setText(fp)
                    self.dsm_path.setText("")
                    moved = f"{os.path.basename(fp)} is an image: put in Orthomosaic."
                elif edit is self.ortho_path and role == "elevation":
                    self.dsm_path.setText(fp)
                    self.ortho_path.setText("")
                    moved = f"{os.path.basename(fp)} holds elevations: put in DSM."
            for have, other, want in ((self.ortho_path, self.dsm_path, "elevation"),
                                      (self.dsm_path, self.ortho_path, "image")):
                fp = have.text().strip()
                cur = other.text().strip()
                cur_ok = bool(cur) and os.path.exists(cur) and DG.raster_role(cur)[0] == want
                if fp and os.path.exists(fp) and not cur_ok:
                    mate = DG.partner(fp, want)
                    if mate:
                        other.setText(os.path.normpath(mate))
                        moved = (moved + " " if moved else "") + \
                            f"{os.path.basename(mate)} found next to it."
        except Exception:
            logging.debug("[canopy_finder] DSM field check failed", exc_info=True)
        self._save_dsm_settings()
        self._update_dsm_status(moved)

    def dsm_problem(self):
        """Why the DSM field can't be used ("" when it is empty or fine)."""
        from . import dsm_geometry as DG
        p = self.dsm_path.text().strip()
        if not p:
            return ""
        if not os.path.exists(p):
            return f"{os.path.basename(p)} does not exist"
        role, info = DG.raster_role(p)
        return "" if role == "elevation" else (info.get("why") or "not an elevation model")

    def _update_dsm_status(self, note=""):
        """One line saying what each field holds -- the DSM / orthomosaic mix-up
        that gave a torn overlay was invisible before."""
        from . import dsm_geometry as DG
        parts = []
        try:
            p = self.dsm_path.text().strip()
            if p:
                role, info = DG.raster_role(p) if os.path.exists(p) else (None, {"why": "file not found"})
                if role == "elevation":
                    g = info.get("gsd_m")
                    parts.append(f"<span style='color:#2e7d32'>✔ DSM</span>: {info['dtype']}, 1 band"
                                 + (f", {g * 100:.0f} cm" if g else ""))
                else:
                    parts.append(f"<span style='color:#c62828'>✘ DSM</span>: {info.get('why')}")
            else:
                parts.append("<span style='color:gray'>no DSM: raw frames are flat footprints</span>")
            o = self.ortho_file()
            if o:
                role, info = DG.raster_role(o)
                if role == "image":
                    live = live_viewer_for(self.pt, o) is not None
                    parts.append(f"<span style='color:#2e7d32'>✔ Orthomosaic</span>: {info.get('bands')} bands"
                                 + (" — open here: Overlay frame draws on its viewer" if live
                                    else " — not open in this project: Overlay frame opens a preview window "
                                         "and writes a GeoTIFF"))
                else:
                    parts.append(f"<span style='color:#c62828'>✘ Orthomosaic</span>: "
                                 f"{os.path.basename(o)} holds elevations, not an image")
        except Exception:
            logging.debug("[canopy_finder] DSM status failed", exc_info=True)
        self.dsm_status.setText(" · ".join(parts) + (f"<br><i>{note}</i>" if note else ""))

    def _dsm_key(self):
        pf = getattr(self.pt, "project_folder", None) or "_no_project"
        return "canopy_finder/dsm/" + os.path.normcase(os.path.abspath(pf)).replace("\\", "/")

    def _load_dsm_settings(self):
        try:
            s = QtCore.QSettings(*SETTINGS_ID)
            k = self._dsm_key()
            self.dsm_path.setText(str(s.value(k + "/path", "") or ""))
            self.ortho_path.setText(str(s.value(k + "/ortho", "") or ""))
            self.dsm_offset.setValue(float(s.value(k + "/z_offset", 0.0) or 0.0))
            self.dsm_canopy.setValue(float(s.value(k + "/canopy", 0.0) or 0.0))
            self.cb_frame_align.setChecked(str(s.value(k + "/frame_align", "true")).lower() != "false")
        except Exception:
            logging.debug("[canopy_finder] DSM settings not read", exc_info=True)
        self._apply_dsm_hint()

    def _save_dsm_settings(self):
        try:
            s = QtCore.QSettings(*SETTINGS_ID)
            k = self._dsm_key()
            s.setValue(k + "/path", self.dsm_path.text().strip())
            s.setValue(k + "/ortho", self.ortho_path.text().strip())
            s.setValue(k + "/z_offset", float(self.dsm_offset.value()))
            s.setValue(k + "/canopy", float(self.dsm_canopy.value()))
            s.setValue(k + "/frame_align", "true" if self.cb_frame_align.isChecked() else "false")
        except Exception:
            logging.debug("[canopy_finder] DSM settings not saved", exc_info=True)
        self._apply_dsm_hint()

    def _apply_dsm_hint(self):
        """Raw frames with a GPS altitude but no height above ground take it from
        the DSM (canopy_finder.set_dsm_hint) instead of measuring it from
        overlapping frames -- which downloads neighbouring ~55 MB Phase One
        frames from Google Drive."""
        try:
            CF.set_dsm_hint({"dsm": self.dsm_file() if not self.dsm_problem() else None,
                             "dsm_z_offset": self.dsm_offset.value(), "dsm_surface_offset": self.dsm_canopy.value()})
        except Exception:
            logging.debug("[canopy_finder] DSM hint not set", exc_info=True)

    def dsm_file(self):
        p = self.dsm_path.text().strip()
        return p if p and os.path.isfile(p) else None

    def ortho_file(self):
        p = self.ortho_path.text().strip()
        if p and os.path.isfile(p):
            return p
        sfp = self.source_fp()
        return sfp if sfp and CF.georef(sfp) is not None else None

    def _frame_polygons(self, frame, max_n=200):
        """[(label, (N, 2) frame px)] of every polygon of this project on a
        raw frame (its own pixels, through its .ax)."""
        out = []
        try:
            fax = ax_for(self.pt, frame)
            g = CF.frame_for(frame, ax=fax, fetch_missing=False)
            if g is None:
                return []
            for grp in list((getattr(self.pt, "all_polygons", None) or {}).keys()):
                _k, rec = existing_record(self.pt, grp, frame)
                if rec is None:
                    continue
                if str(rec.get("type", "polygon") or "polygon").lower() == "point":
                    continue
                try:
                    pts = g.from_record(rec)
                except Exception:
                    continue
                if len(pts) >= 3:
                    out.append((str(grp), pts))
                if len(out) >= max_n:
                    break
        except Exception:
            logging.debug("[canopy_finder] frame polygons not read", exc_info=True)
        return out

    def _result_outlines(self, frame, ortho):
        """[(label, (N, 2) ortho px, kind)]: what Find canopy put on this
        orthomosaic for crowns drawn on this frame."""
        out = []
        for i, (r, t, _s) in enumerate(self.results):
            if t.get("rejected") or r.raw_pts is None or not r.has_polygon:
                continue
            if _norm(r.target_fp) != _norm(ortho) or _norm(getattr(self.ctx_of(i), "fp", "") or "") != _norm(frame):
                continue
            kind = ("anchored" if r.extra.get("anchored") else
                    "geo" if r.status == "geo" else r.status)
            out.append((str(self.group_of(i)), np.asarray(r.raw_pts), kind))
        return out

    def _matched_on(self, frame):
        """[(label, (N, 2) frame px)]: the crowns Find canopy matched in this
        raw frame, as the results (and the canopy browser) hold them now."""
        out, seen = [], set()
        for i, (r, t, _s) in enumerate(self.results):
            if t.get("rejected") or r.raw_pts is None or not r.has_polygon:
                continue
            lab = str(self.group_of(i))
            if _norm(r.target_fp) != _norm(frame) or lab in seen:
                continue
            seen.add(lab)
            out.append((lab, np.asarray(r.raw_pts, np.float64)))
        return out

    def _overlay_polygons(self, frame):
        """The crowns laid over the orthomosaic with a raw frame: the current
        results first, then polygons saved on the frame for crowns with no
        result here. A saved polygon used to win over the result, so a bad
        registration saved by an earlier run was drawn while the browser
        showed the good match (tree18, 2026-11-27)."""
        matched = self._matched_on(frame)
        have = {lab for lab, _p in matched}
        return matched + [(lab, p) for lab, p in self._frame_polygons(frame) if lab not in have]

    def _frames_for_rows(self, rows):
        """The raw frames to lay over for these table rows: each row's target
        when it is a raw frame, else its source frame; none -> the source."""
        frames = []
        for row in rows:
            if not (0 <= row < len(self.results)):
                continue
            for fp in (self.results[row][0].target_fp, getattr(self.ctx_of(row), "fp", None)):
                g = CF.frame_for(fp, fetch_missing=False) if fp else None
                if g is not None and g.kind == "exif":
                    if _norm(fp) not in [_norm(f) for f in frames]:
                        frames.append(fp)
                    break
        if not frames:
            sfp = self.source_fp()
            sg = CF.frame_for(sfp, fetch_missing=False) if sfp else None
            if sg is not None and sg.kind == "exif":
                frames.append(sfp)
        return frames

    def overlay_selected(self):
        rows = sorted({ix.row() for ix in self.table.selectionModel().selectedRows()}) if self.results else []
        if not rows and self.table.currentRow() >= 0:
            rows = [self.table.currentRow()]
        self.overlay_frames(self._frames_for_rows(rows))

    def overlay_row(self, row):
        """Lay the raw frame of a result (row < 0: the source frame) over the
        orthomosaic, on the DSM."""
        self.overlay_frames(self._frames_for_rows([row] if row is not None and row >= 0 else []))

    def overlay_frames(self, frames, preview=None):
        """Lay raw frames over the orthomosaic, on the DSM: on its viewer when
        it is open in this project, else in a preview window (one per
        orthomosaic; more frames are added to it) + a GeoTIFF each."""
        dsm, ortho = self.dsm_file(), self.ortho_file()
        bad = self.dsm_problem()
        if bad:
            self._say("Overlay frame", f"The DSM can't be used: {bad}.\n\nChoose the elevation file (…_dsm.tif).",
                      warn=True)
            return
        if not dsm or not ortho:
            self._say("Overlay frame", "Choose a DSM and an orthomosaic first.")
            return
        if not frames:
            self._say("Overlay frame", "Select results whose image is a raw frame located by its EXIF "
                                       "GPS (or use a raw frame as the source).")
            return
        if self.overlay_worker is not None and self.overlay_worker.isRunning():
            if self.quiet:
                QtCore.QTimer.singleShot(400, lambda: self.overlay_frames(frames, preview=preview))
            else:
                QtWidgets.QMessageBox.information(self, "Overlay frame", "Still laying the previous frames over.")
            return
        ortho_ax = ax_for(self.pt, ortho) if live_viewer_for(self.pt, ortho) is not None else {}
        self._overlay_target = preview
        self._overlaid_frames = list(frames)
        if self.annotator_mode:
            # a crown seen before: its frames as they were laid then (RenderCache)
            todo = []
            for f in frames:
                key = self._render_key("frame", f)
                d = RENDER_CACHE.get(key)
                if d is not None:
                    QtCore.QTimer.singleShot(0, lambda d=d: self._on_overlay(d))
                else:
                    self._overlay_keys[_norm(f)] = key
                    todo.append(f)
            frames = todo
            if not frames:
                return
        jobs = [(f, ax_for(self.pt, f), self._overlay_polygons(f)) for f in frames]
        self.overlay_worker = OverlayWorker(ortho, ortho_ax, jobs, dsm,
                                            {"dsm_z_offset": self.dsm_offset.value(),
                                             "dsm_surface_offset": self.dsm_canopy.value(),
                                             "frame_align": self.cb_frame_align.isChecked(),
                                             "camera_shift_user": dict(self._user_shift),
                                             "camera_shift_result": self._result_shifts(frames),
                                             "detail_res_m": self.detail_res_m}, self)
        self.overlay_worker.finished.connect(self._overlay_again)
        self.overlay_worker.done.connect(self._on_overlay)
        self.overlay_worker.progress.connect(self.progress.setFormat)
        self.overlay_worker.progress.connect(self._activity)
        self.overlay_worker.failed.connect(lambda msg: self._say("Overlay frame", msg, warn=True))
        self.overlay_worker.finished.connect(lambda: self.btn_overlay.setEnabled(True))
        self.btn_overlay.setEnabled(False)
        self.overlay_worker.start()

    def _add_frames_to(self, preview):
        """The preview's "Add frames…": raw frames chosen on disk."""
        start = os.path.dirname(self.source_fp() or "") or getattr(self.pt, "project_folder", "") or ""
        fps, _f = QtWidgets.QFileDialog.getOpenFileNames(self, "Raw frames to lay over", start,
                                                         "Images (*.jpg *.jpeg *.tif *.tiff);;All files (*)")
        frames = []
        for fp in fps:
            g = CF.frame_for(fp)
            if g is not None and g.kind == "exif":
                frames.append(fp)
        if fps and not frames:
            QtWidgets.QMessageBox.information(self, "Add frames",
                                              "None of these is a raw frame located by its EXIF GPS.")
            return
        if frames:
            self.overlay_frames(frames, preview=preview)

    def _preview_for(self, ortho):
        target = getattr(self, "_overlay_target", None)
        for w in self._live_previews():
            if w is target or _norm(w.ortho) == _norm(ortho):
                return w
        prev = OverlayPreview(ortho, self.overlay_opacity.value(), self, add_frames=self._add_frames_to)
        self._previews = self._live_previews() + [prev]
        prev.show()
        return prev

    def _on_overlay(self, d):
        ortho, frame, geo, rgba = d["ortho"], d["frame"], d["geo"], d["rgba"]
        key = self._overlay_keys.pop(_norm(frame), None)
        if key is not None:
            RENDER_CACHE.put(key, d)
        (x0, y0), step = d["xy"], d["step"]
        self.progress.setFormat(f"{os.path.basename(frame)} laid over {os.path.basename(ortho)}")
        v = live_viewer_for(self.pt, ortho)
        pix = getattr(v, "_image", None) if v is not None else None
        if pix is not None:
            pm = pix.pixmap()
            pw, ph = (pm.width(), pm.height()) if pm is not None and not pm.isNull() else (0, 0)
            if pw and ph:
                h, w = rgba.shape[:2]
                buf = np.ascontiguousarray(rgba)
                img = QtGui.QImage(buf.data, w, h, 4 * w, QtGui.QImage.Format_RGBA8888).copy()
                # A scene item of its own, above the viewer's sharpened viewport
                # tile (image_viewer.HIGHRES_TILE_Z = 0.5, a top-level item drawn
                # over the image and all its children when zooming in: as a child
                # of the image the overlay vanished under it) and below the
                # annotations (POLYGON_Z = 1.0)
                item = QtWidgets.QGraphicsPixmapItem(QtGui.QPixmap.fromImage(img))
                kx, ky = pw / float(geo.raw_w), ph / float(geo.raw_h)
                to_scene = pix.sceneTransform()
                item.setTransform(QtGui.QTransform().translate(x0 * kx, y0 * ky).scale(step * kx, step * ky) * to_scene)
                item.setTransformationMode(QtCore.Qt.SmoothTransformation)
                item.setOpacity(self.overlay_opacity.value() / 100.0)
                item.setZValue(0.75)
                item.setAcceptedMouseButtons(QtCore.Qt.NoButton)      # drawing / selecting goes through it
                item.setToolTip(f"{os.path.basename(frame)} on the DSM"
                                + (f" ({d['frame_align']})" if d.get("frame_align") else ""))
                item.setData(0, frame)
                pix.scene().addItem(item)
                self._overlays.append((v, item))
                for rgba2, (dx0, dy0), dstep in d.get("detail") or []:      # the crown at native resolution
                    h2, w2 = rgba2.shape[:2]
                    buf2 = np.ascontiguousarray(rgba2)
                    img2 = QtGui.QImage(buf2.data, w2, h2, 4 * w2, QtGui.QImage.Format_RGBA8888).copy()
                    it2 = QtWidgets.QGraphicsPixmapItem(QtGui.QPixmap.fromImage(img2))
                    it2.setTransform(QtGui.QTransform().translate(dx0 * kx, dy0 * ky).scale(dstep * kx, dstep * ky)
                                     * to_scene)
                    it2.setTransformationMode(QtCore.Qt.SmoothTransformation)
                    it2.setOpacity(self.overlay_opacity.value() / 100.0)
                    it2.setZValue(0.76)
                    it2.setAcceptedMouseButtons(QtCore.Qt.NoButton)
                    it2.setToolTip(f"{os.path.basename(frame)}: the crown at the frame's own resolution")
                    it2.setData(0, frame)
                    pix.scene().addItem(it2)
                    self._overlays.append((v, it2))
                # the crowns of that frame (matched or saved), projected through the DSM
                for lab, pts in d.get("dsm_polys") or []:
                    pts = np.asarray(pts, np.float64).reshape(-1, 2)
                    if len(pts) < 3:
                        continue
                    pen = QtGui.QPen(QtGui.QColor(OUTLINE_STYLE["found"][0]), 2.5)
                    pen.setCosmetic(True)
                    poly = QtWidgets.QGraphicsPolygonItem(
                        QtGui.QPolygonF([QtCore.QPointF(float(x) * kx, float(y) * ky) for x, y in pts]))
                    poly.setPen(pen)
                    poly.setTransform(to_scene)
                    poly.setZValue(0.8)
                    poly.setAcceptedMouseButtons(QtCore.Qt.NoButton)
                    poly.setToolTip(f"{lab}: matched in {os.path.basename(frame)}, projected through the DSM")
                    poly.setData(0, frame)
                    pix.scene().addItem(poly)
                    self._overlays.append((v, poly))
                self._overlay_ticks(v)
                return
        # the orthomosaic is not open here: a GeoTIFF + the preview window
        import dataclasses
        t = geo.transform
        gt = (t[0] + x0 * t[1] + y0 * t[2], t[1] * step, t[2] * step,
              t[3] + x0 * t[4] + y0 * t[5], t[4] * step, t[5] * step)
        og = dataclasses.replace(geo, transform=gt, raw_w=rgba.shape[1], raw_h=rgba.shape[0], base=None)
        folder = os.path.join(self.ex_dir.text().strip() or self.default_export_dir() or
                              os.path.dirname(ortho), "overlays")
        out_fp = None
        try:
            os.makedirs(folder, exist_ok=True)
            out_fp = os.path.join(folder, f"{os.path.splitext(os.path.basename(frame))[0]}_on_"
                                          f"{os.path.splitext(os.path.basename(ortho))[0]}.tif")
            CF.write_geotiff_crop(ortho, rgba, 0, 0, out_fp, geo=og, alpha=True)
            # the whole frame is written at the orthomosaic's pixel; each crown
            # again at the frame's own (~6 mm on a Phase One frame)
            labels = d.get("detail_labels") or []
            for i, (rgba2, (dx0, dy0), dstep) in enumerate(d.get("detail") or []):
                lab = labels[i] if i < len(labels) else f"crown{i + 1}"
                gt2 = (t[0] + dx0 * t[1] + dy0 * t[2], t[1] * dstep, t[2] * dstep,
                       t[3] + dx0 * t[4] + dy0 * t[5], t[4] * dstep, t[5] * dstep)
                og2 = dataclasses.replace(geo, transform=gt2, raw_w=rgba2.shape[1], raw_h=rgba2.shape[0], base=None)
                safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(lab))
                CF.write_geotiff_crop(ortho, rgba2, 0, 0, out_fp[:-4] + f"_{safe}_native.tif", geo=og2, alpha=True)
        except Exception as e:
            logging.warning("[canopy_finder] overlay GeoTIFF not written: %s", e)
            out_fp = None
        prev = self._preview_for(ortho)
        prev.add_layer(d, self._result_outlines(frame, ortho), out_fp)
        prev.raise_()

    def _live_previews(self):
        """Preview windows still open (a closed one deletes itself: asking it
        anything raised "wrapped C/C++ object has been deleted", 2026-11-24)."""
        import sip
        keep = []
        for w in getattr(self, "_previews", []):
            try:
                if not sip.isdeleted(w) and w.isVisible():
                    keep.append(w)
            except RuntimeError:
                pass
        return keep

    def _live_overlays(self):
        import sip
        keep = []
        for v, it in self._overlays:
            try:
                if not sip.isdeleted(it) and it.scene() is not None:
                    keep.append((v, it))
            except RuntimeError:
                pass
        self._overlays = keep
        return keep

    def _overlay_ticks(self, v):
        """Ticks at the top of the viewer while it has overlays: one per raw
        frame laid over it (each frame and its crowns on / off) and one for
        the matched crowns of all of them."""
        import sip
        box = getattr(v, "_cf_overlay_box", None)
        if box is None or sip.isdeleted(box):
            box = QtWidgets.QFrame(v)
            box.setStyleSheet("QFrame { background: rgba(255,255,255,215); border: 1px solid #9e9e9e; "
                              "border-radius: 3px; } QCheckBox { font-size: 11px; padding: 1px 4px; border: none; }")
            lay = QtWidgets.QHBoxLayout(box)
            lay.setContentsMargins(4, 2, 4, 2)
            lay.setSpacing(6)
            box.cb_crown = QtWidgets.QCheckBox("Matched crowns")
            box.cb_crown.setChecked(True)
            box.cb_crown.setToolTip("Show / hide the crowns matched in these frames, projected through the DSM")
            box.cb_crown.toggled.connect(lambda _on, v=v: self._apply_overlay_visibility(v))
            lay.addWidget(box.cb_crown)
            box.frame_cbs = {}
            box.move(8, 8)
            v._cf_overlay_box = box
        frames = []
        for vv, it in self._live_overlays():
            f = it.data(0)
            if vv is v and f and f not in frames:
                frames.append(f)
        for f, cb in list(box.frame_cbs.items()):          # frames cleared since
            if f not in frames:
                box.layout().removeWidget(cb)
                cb.deleteLater()
                del box.frame_cbs[f]
        for f in frames:
            if f not in box.frame_cbs:
                cb = QtWidgets.QCheckBox(os.path.splitext(os.path.basename(str(f)))[0])
                cb.setChecked(True)
                cb.setToolTip(f"Show / hide {os.path.basename(str(f))} and its crowns")
                cb.toggled.connect(lambda _on, v=v: self._apply_overlay_visibility(v))
                box.layout().addWidget(cb)
                box.frame_cbs[f] = cb
        box.cb_crown.setVisible(any(vv is v and isinstance(it, QtWidgets.QGraphicsPolygonItem)
                                    for vv, it in self._live_overlays()))
        self._apply_overlay_visibility(v)                      # a new layer follows its ticks
        box.adjustSize()
        box.show()
        box.raise_()
        return box

    def _apply_overlay_visibility(self, v):
        box = getattr(v, "_cf_overlay_box", None)
        if box is None:
            return
        crowns_on = box.cb_crown.isChecked()
        for vv, it in self._live_overlays():
            if vv is not v:
                continue
            cb = box.frame_cbs.get(it.data(0))
            on = cb.isChecked() if cb is not None else True
            if isinstance(it, QtWidgets.QGraphicsPolygonItem):
                on = on and crowns_on
            it.setVisible(bool(on))

    def _show_overlay_kind(self, v, kind, on):
        for vv, it in self._live_overlays():
            if vv is v and isinstance(it, kind):
                it.setVisible(bool(on))

    def _set_overlay_opacity(self, value):
        for _v, it in self._live_overlays():
            if isinstance(it, QtWidgets.QGraphicsPixmapItem):         # the outlines stay solid
                it.setOpacity(value / 100.0)

    def clear_overlays(self):
        for _v, it in self._live_overlays():
            try:
                it.scene().removeItem(it)
            except Exception:
                pass
        import sip
        for v in {v for v, _it in self._overlays}:
            box = getattr(v, "_cf_overlay_box", None)
            try:
                if box is not None and not sip.isdeleted(box):
                    box.hide()
            except RuntimeError:
                pass
        self._overlays = []

    # ---------------- reject ----------------
    def is_rejected(self, row):
        return bool(self.results[row][1].get("rejected"))

    def set_rejected(self, row, on=True):
        """Leave a result out of Save all, the export and the browser (or take it
        back). A polygon already saved stays saved."""
        self.results[row][1]["rejected"] = bool(on)
        self._update_row(row)
        if on:
            self._drop_temp_outline(row)
        if self.browser is not None and self.browser.isVisible():
            self.browser.result_changed(row)
        self.frames_changed(row)

    def frames_changed(self, row):
        """A frame rejected, restored or chosen (table / canopy browser): its
        overlay leaves or comes back, the crown is stitched again without /
        with it, and (Annotator) the placements keep the choice. After a
        pre-processed crown a rejected frame stayed laid over (2026-11-27)."""
        try:
            r, t, _s = self.results[row]
            g = str(self.group_of(row))
            fp = r.target_fp
            if t.get("rejected"):
                self._drop_overlays_of(fp)
                self._overlaid_frames = [f for f in self._overlaid_frames if _norm(f) != _norm(fp)]
            elif (self.cb_overlay_after.isChecked() and r.has_polygon and self._is_raw_frame_result(r)
                  and not any(_norm(f) == _norm(fp) for f in self._overlaid_frames)
                  and (self._live_overlays() or self.annotator_mode)):
                self._overlay_add(fp)
            if self.annotator_mode and self.cb_stitch.isChecked():
                QtCore.QTimer.singleShot(0, lambda g=g: self._stitch_again(g))
            self.placements_changed.emit(g)
        except Exception:
            logging.exception("[canopy_finder] the overlays did not follow the frame's change")

    def _overlay_add(self, fp):
        """Lay one more frame over the mosaic, keeping the ones laid already."""
        if self.overlay_worker is not None and self.overlay_worker.isRunning():
            QtCore.QTimer.singleShot(400, lambda: self._overlay_add(fp))
            return
        keep = list(self._overlaid_frames)
        self.overlay_frames([fp])
        self._overlaid_frames = keep + [fp]

    def _drop_temp_outline(self, row):
        keep = []
        for v, it in self._temp_items:
            if getattr(it, "row", None) == row:
                try:
                    v.scene().removeItem(it)
                except Exception:
                    pass
            else:
                keep.append((v, it))
        self._temp_items = keep

    def _set_result_buttons(self):
        has = any(r.has_polygon and not t.get("rejected") for r, t, _s in self.results)
        self.btn_export.setEnabled(has)
        self.btn_save_all.setEnabled(any(r.has_polygon and not t.get("external") and not t.get("rejected")
                                         and s not in ("saved", "replaced") for r, t, s in self.results))
        self.btn_browser.setEnabled(bool(self.results) and self.ctx is not None)

    # ---------------- source / targets ----------------
    def set_source(self, group, source_fp):
        """(Re)aim the dialog at a crown: the source combo lists the images holding
        its group, the polygon list the crowns of the chosen image (this one ticked)."""
        self.group = group
        self._wanted_groups = {group}
        self._crown_src = {}
        files = []
        gmap = (self.pt.all_polygons or {}).get(group) or {}
        seen = set()
        for key in gmap:
            if _norm(key) not in seen:
                seen.add(_norm(key))
                files.append(key)
        self.source_combo.blockSignals(True)
        self.source_combo.clear()
        for fp in files:          # (how each is located is reported once chosen, off the UI thread)
            self.source_combo.addItem(os.path.basename(fp), fp)
        idx = next((i for i, fp in enumerate(files) if _norm(fp) == _norm(source_fp)), 0)
        self.source_combo.setCurrentIndex(idx)
        self.source_combo.blockSignals(False)
        self._fill_groups()
        self._refresh_targets()

    def source_fp(self):
        return self.source_combo.currentData()

    def set_crowns(self, crowns):
        """Several crowns, each on its own image (any root): the first one's image
        is the source; the others are listed as "crown  [image]" and each is
        searched from its own image. The search covers every root."""
        crowns = [(g, fp) for g, fp in crowns if g is not None and fp]
        if not crowns:
            return
        self.set_source(crowns[0][0], crowns[0][1])
        sfp = self.source_fp()
        self._wanted_groups = {g for g, _fp in crowns}
        self._crown_src = {g: fp for g, fp in crowns if _norm(fp) != _norm(sfp)}
        self._fill_groups()
        if self._crown_src and not self.rb_ext.isChecked():
            self.rb_project.setChecked(True)
        self._refresh_targets()

    def crown_source(self, group):
        """The image a crown is searched from."""
        return self._crown_src.get(group) or self.source_fp()

    # ---------------- the polygon list ----------------
    def _groups_on(self, fp):
        try:
            gs = {g for g, _k in self.pt._poly_index_lookup(fp)}
        except Exception:
            gs = {g for g, m in (self.pt.all_polygons or {}).items() if isinstance(m, dict)
                  and any(_norm(k) == _norm(fp) for k in m)}
        return sorted(gs, key=lambda g: (g != self.group, str(g).lower()))

    def _fill_groups(self):
        sfp = self.source_fp()
        self.group_list.blockSignals(True)
        self.group_list.clear()
        cur = None
        here = self._groups_on(sfp) if sfp else []
        for g in here + [g for g in self._crown_src if g not in here]:
            elsewhere = g in self._crown_src and g not in here
            it = QtWidgets.QListWidgetItem(f"{g}  [{os.path.basename(self._crown_src[g])}]" if elsewhere else str(g))
            it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.Checked if g in self._wanted_groups else QtCore.Qt.Unchecked)
            it.setData(QtCore.Qt.UserRole, g)
            if elsewhere:
                it.setToolTip(f"On {self._crown_src[g]}: searched from that image")
            self.group_list.addItem(it)
            if g == self.group:
                cur = it
        if cur is not None:
            self.group_list.setCurrentItem(cur)
        self.group_list.blockSignals(False)
        self._filter_groups(self.group_filter.text())

    def _filter_groups(self, text):
        t = (text or "").lower()
        for i in range(self.group_list.count()):
            it = self.group_list.item(i)
            it.setHidden(bool(t) and t not in it.text().lower())

    def _tick_groups(self, on):
        self.group_list.blockSignals(True)
        for i in range(self.group_list.count()):
            it = self.group_list.item(i)
            if not it.isHidden():
                it.setCheckState(QtCore.Qt.Checked if on else QtCore.Qt.Unchecked)
        self.group_list.blockSignals(False)
        self._groups_changed()

    def selected_groups(self):
        out = []
        for i in range(self.group_list.count()):
            it = self.group_list.item(i)
            if it.checkState() == QtCore.Qt.Checked:
                out.append(it.data(QtCore.Qt.UserRole))
        return out

    def _groups_changed(self):
        sel = self.selected_groups()
        self._wanted_groups = set(sel)
        if sel and self.group not in sel:
            self._set_current_group(sel[0])
        self.btn_find.setEnabled(bool(sel) and self.src_kind is not None)

    def _current_group_changed(self, item):
        if item is not None and item.data(QtCore.Qt.UserRole) != self.group:
            self._set_current_group(item.data(QtCore.Qt.UserRole))

    def _set_current_group(self, g):
        self.group = g
        self._refresh_targets()

    def _source_changed(self):
        self._fill_groups()
        if self.group not in self._groups_on(self.source_fp()):
            sel = self.selected_groups()
            if sel:
                self.group = sel[0]
        self._refresh_targets()

    def _browse_external(self):
        """Add a folder with the normal Windows folder picker (the Qt-drawn one
        allowed several at once but looked like an old Windows dialog). Each
        click adds one folder to the list; "Add subfolders of…" adds many."""
        start = os.path.dirname(self._ext_paths[-1]) if self._ext_paths else ""
        d = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Folder of images (GeoTIFFs, raw frames, phenocam) or a project folder", start)
        if d:
            self.add_folders([os.path.normpath(d)])

    def _browse_subfolders(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Parent folder (its image folders are added)",
                                                       os.path.dirname(self._ext_paths[-1]) if self._ext_paths else "")
        if d:
            self.add_folders(image_folders_under(d))

    def _remove_folders(self):
        rm = {it.text() for it in self.ext_list.selectedItems()} or set(self._ext_paths[-1:])
        self.add_folders([], remove=rm)

    def add_folders(self, folders, remove=()):
        """Set the folder list (scope 'Other folders / projects') and rescan."""
        paths = [p for p in self._ext_paths if p not in set(remove)]
        for f in folders:
            f = os.path.normpath(f)
            if os.path.isdir(f) and f not in paths:
                paths.append(f)
        self._ext_paths = paths
        self._ext_path = paths[0] if paths else None
        self.ext_list.clear()
        self.ext_list.addItems(paths)
        self.ext_list.setVisible(bool(paths))
        if self.rb_ext.isChecked():
            self._refresh_targets()
        else:
            self.rb_ext.setChecked(True)

    def _candidate_targets(self):
        sfp = self.source_fp()
        out = []
        if self.rb_ext.isChecked():
            paths = self._ext_paths or ([self._ext_path] if self._ext_path else [])
            seen = set()
            for folder in paths:
                for fp, label, proj in external_files(folder):
                    if _norm(fp) != _norm(sfp) and _norm(fp) not in seen:
                        seen.add(_norm(fp))
                        out.append({"fp": fp, "root": label, "project": proj, "external": True})
            return out
        roots = {_norm(fp): rn for fp, rn in project_files(self.pt)}
        if self.rb_project.isChecked():
            files = [fp for fp, _rn in project_files(self.pt)]
        else:
            files = current_root_files(self.pt)
        for fp in files:
            if _norm(fp) != _norm(sfp):
                out.append({"fp": fp, "root": roots.get(_norm(fp), ""), "project": None, "external": False})
        return out

    def _scope_key(self):
        scope = "ext" if self.rb_ext.isChecked() else ("project" if self.rb_project.isChecked() else "root")
        _k, rec = existing_record(self.pt, self.group, self.source_fp()) if self.source_fp() else (None, None)
        pts = tuple(map(tuple, (rec or {}).get("points") or [])) if rec is not None else ()
        ext = tuple(self._ext_paths or ([self._ext_path] if self._ext_path else []))
        return (scope, ext if scope == "ext" else None, _norm(self.source_fp()), self.group,
                hash(pts), self.k_near.value(),
                tuple(_norm(f) for f in current_root_files(self.pt)) if scope == "root" else None)

    def _refresh_targets(self):
        """Classify the targets OFF the UI thread (a project with many roots means
        thousands of files): GeoTIFF footprints, GPS positions + KD-tree for raw
        frames, plain frames for phenocams. Cached per scope."""
        sfp = self.source_fp()
        if not sfp:
            self.target_list.clear()
            return
        key = self._scope_key()
        cache = getattr(self, "_scan_cache", None)
        if cache is None:
            cache = self._scan_cache = {}
        if key in cache:
            self._fill_targets(*cache[key])
            return
        _k, src_rec = existing_record(self.pt, self.group, sfp)
        if src_rec is None:
            self.target_list.clear()
            self.btn_find.setEnabled(False)
            return
        old = getattr(self, "scan_worker", None)
        if old is not None and old.isRunning():
            old.cancel()
        self.target_list.clear()
        self.target_list.addItem("checking the images…")
        self.btn_find.setEnabled(False)
        rec = {k: src_rec.get(k) for k in ("points", "coord_space", "image_ref_size", "type")
               if src_rec.get(k) is not None}
        w = TargetScanWorker(sfp, rec, ax_for(self.pt, sfp), self._candidate_targets(), self._scan_opts(),
                             getattr(self.pt, "project_folder", None),
                             getattr(self.pt, "_gps_exif_cache", None), self)
        w.progress.connect(lambda i, n, msg: self.activity.emit(int(i), int(n), f"finding the nearest frames: {msg}"))
        w.progress.connect(lambda i, n, msg: (self.progress.setRange(0, max(1, n)), self.progress.setValue(i),
                                              self.progress.setFormat(f"{msg} {i} / {n}")))
        w.done.connect(lambda items, summary, src_kind, k=key, ww=w: self._on_scan_done(k, ww, items, summary,
                                                                                       src_kind))
        self.scan_worker = w
        w.start()

    def _scan_opts(self):
        return {"k": self.k_near.value(),
                "ax_of": lambda t, pt=self.pt: ax_for(pt, t["fp"], t.get("project"))}

    def _on_scan_done(self, key, worker, items, summary, src_kind):
        if worker is not getattr(self, "scan_worker", None):
            return                       # a newer scan replaced it
        self._scan_cache[key] = (items, summary, src_kind)
        self._fill_targets(items, summary, src_kind)

    def _fill_targets(self, items, summary, src_kind):
        self.target_list.setUpdatesEnabled(False)
        self.target_list.clear()
        for t, state, ok in items:
            if not t["external"]:
                _k, ex = existing_record(self.pt, self.group, t["fp"])
                if ex is not None:
                    state += f" · has '{self.group}'"
            it = QtWidgets.QListWidgetItem(f"{os.path.basename(t['fp'])}   [{t['root']}]   — {state}")
            it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.Checked if ok else QtCore.Qt.Unchecked)
            it.setData(QtCore.Qt.UserRole, t)
            it.setData(QtCore.Qt.UserRole + 1, ok)
            self.target_list.addItem(it)
        if summary:
            it = QtWidgets.QListWidgetItem(summary)
            it.setFlags(QtCore.Qt.NoItemFlags)
            self.target_list.addItem(it)
        self.target_list.setUpdatesEnabled(True)
        self.src_kind = src_kind
        self.btn_find.setEnabled(src_kind is not None and bool(self.selected_groups() or [self.group]))
        if self._start_after_scan:
            self._start_after_scan = False
            if self.btn_find.isEnabled():
                self._start_pending = True        # busy() until it starts
                QtCore.QTimer.singleShot(0, self.start)
            else:
                self._say("Find canopy", "the crown's image cannot be read or located")
        self.progress.setRange(0, 1); self.progress.setValue(0)
        self.progress.setFormat({"geotiff": "source: GeoTIFF", "exif": "source: raw frame located by EXIF",
                                 "pixel": "source: not located (matched in image coordinates) -- "
                                          "GPS but no height above ground? set its Height above ground"}.get(
            src_kind, "the source image cannot be read"))
        self.btn_height.setStyleSheet("QPushButton { border: 1px solid #e0a020; }" if src_kind == "pixel" else "")

    def _height_folders(self):
        """Folders of raw frames the height can be set for: the source's, then
        every target folder of non-GeoTIFF images (ortho -> Phase One: the
        frames are the TARGETS)."""
        out = []
        sfp = self.source_fp()
        if sfp:
            out.append(os.path.dirname(os.path.abspath(sfp)))
        try:
            for t in self._candidate_targets():
                fp = t.get("fp") if isinstance(t, dict) else None
                if fp and not str(fp).lower().endswith((".tif", ".tiff", ".cogref")):
                    d = os.path.dirname(os.path.abspath(fp))
                    if d not in out:
                        out.append(d)
        except Exception:
            pass
        return out

    def _set_flying_height(self):
        from . import canopy_finder_meta as M
        folders = self._height_folders()
        if not folders:
            return
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Height above the ground")
        lay = QtWidgets.QVBoxLayout(dlg)
        lay.addWidget(QtWidgets.QLabel("For frames whose EXIF has GPS but no height above the ground "
                                       "(Phase One: altitude above the ellipsoid only)."))
        folder = QtWidgets.QComboBox()
        for d in folders:
            folder.addItem(d, d)
        alts = QtWidgets.QLabel()
        alts.setWordWrap(True)
        rb_ground = QtWidgets.QRadioButton("Ground elevation (m): each frame's height = its GPS altitude - this")
        rb_agl = QtWidgets.QRadioButton("One flying height above the ground (m) for every frame")
        rb_ground.setChecked(True)
        val = QtWidgets.QDoubleSpinBox()
        val.setRange(-500.0, 10000.0); val.setDecimals(1); val.setSuffix(" m")
        form = QtWidgets.QFormLayout()
        form.addRow("Folder:", folder)
        lay.addLayout(form)
        lay.addWidget(alts)
        lay.addWidget(rb_ground); lay.addWidget(rb_agl)
        lay.addWidget(val)
        lay.addWidget(QtWidgets.QLabel("<i>Clear: choose the flying height and type 0.</i>"))
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept); bb.rejected.connect(dlg.reject)
        lay.addWidget(bb)

        def _folder_changed():
            d = folder.currentData()
            frames = []
            try:
                frames = [t["fp"] for t in self._candidate_targets()
                          if os.path.dirname(os.path.abspath(t["fp"])) == d]
            except Exception:
                frames = []
            sfp = self.source_fp()
            if sfp and os.path.dirname(os.path.abspath(sfp)) == d:
                frames.insert(0, sfp)
            vals = []
            for fp in frames[:12]:
                m = M.get_meta(fp, full=False) or {}
                if m.get("alt_abs") is not None:
                    vals.append(float(m["alt_abs"]))
            alts.setText(("GPS altitude of the frames here: " +
                          (f"{min(vals):.0f}-{max(vals):.0f} m" if len(vals) > 1 else f"{vals[0]:.0f} m"))
                         if vals else "No GPS altitude read for the frames here yet.")
            mode, v = M.typed_setting(d)
            if mode == "agl":
                rb_agl.setChecked(True); val.setValue(v)
            elif mode == "ground":
                rb_ground.setChecked(True); val.setValue(v)
            else:
                rb_ground.setChecked(True)
                val.setValue(round(min(vals) - 150.0) if vals else 0.0)
        folder.currentIndexChanged.connect(lambda _i: _folder_changed())
        _folder_changed()
        if dlg.exec_() != QtWidgets.QDialog.Accepted:
            return
        d = folder.currentData()
        if rb_ground.isChecked():
            M.put_ground_elevation(d, val.value())
        else:
            M.put_typed_height(d, max(0.0, val.value()))
        self._scan_cache = {}               # the source and the targets are located anew
        self._refresh_targets()

    def _tick_all(self, on):
        for i in range(self.target_list.count()):
            it = self.target_list.item(i)
            if not it.data(QtCore.Qt.UserRole):
                continue
            it.setCheckState(QtCore.Qt.Checked if (on and it.data(QtCore.Qt.UserRole + 1)) else QtCore.Qt.Unchecked)

    def cfg(self):
        return {"method": self.method.currentData(), "search_radius_m": self.radius.value(),
                "angle_range": self.angle.value(), "angle_step": self.step.value(),
                "search_radius_exif_m": self.radius_exif.value(), "angle_range_exif": self.angle_exif.value(),
                "scale_min_exif": self.scale_lo.value(), "scale_max_exif": self.scale_hi.value(),
                "search_radius_pct": self.radius_pct.value(),
                "angle_range_pixel": self.angle_pixel.value(),
                "refine_step": min(CF.DEFAULTS["refine_step"], self.step.value()),
                "min_ncc": self.min_score.value(), "frames": self.frames, "workers": self.workers.value(),
                "source_factor": self.src_res.currentData(), "hist_match_source": self.cb_hist.isChecked(),
                "coarse_to_fine": self.cb_fast.isChecked(),
                "ortho_shift": self.cb_ortho_shift.isChecked(),
                "ortho_shift_radius_m": self.ortho_shift_radius.value(),
                "dsm": self.dsm_file(), "dsm_z_offset": self.dsm_offset.value(),
                "dsm_surface_offset": self.dsm_canopy.value(), "frame_align": self.cb_frame_align.isChecked(),
                # a frame that will not align on the image the crown was drawn on is
                # aligned on the DSM's own orthomosaic, moved by the two mosaics' offset
                "frame_align_ortho2": self.ortho_file() if self.dsm_file() else None}

    # ---------------- run ----------------
    def start(self):
        self._start_pending = False
        if self.worker is not None and self.worker.isRunning():
            if self.quiet and getattr(self, "_skip_post", False):
                self._start_pending = True
                QtCore.QTimer.singleShot(250, self.start)   # the abandoned search is still stopping
            return
        bad = self.dsm_problem()
        if bad:
            self._say("Find canopy", f"The DSM can't be used: {bad}.\n\n"
                                     "Choose the elevation file (…_dsm.tif) or clear the DSM field.", warn=True)
            return
        sfp = self.source_fp()
        _k, src_rec = existing_record(self.pt, self.group, sfp)
        if src_rec is None:
            self._say("Find canopy", "The source polygon was not found.", warn=True)
            return
        targets = []
        for i in range(self.target_list.count()):
            it = self.target_list.item(i)
            if it.checkState() == QtCore.Qt.Checked and it.data(QtCore.Qt.UserRole):
                t = dict(it.data(QtCore.Qt.UserRole))
                t["ax"] = ax_for(self.pt, t["fp"], t.get("project"))
                targets.append(t)
        if not targets:
            self._say("Find canopy", "No image to search: no raw frame of the folder is near this crown."
                      if self.quiet else "Tick at least one image to search.")
            return
        src_ax = ax_for(self.pt, sfp)
        cfg = self.cfg()
        CF.set_dsm_hint(cfg)          # raw frames' height from the DSM: no neighbour frames downloaded
        cfg["bands"] = match_bands(src_ax, CF.file_band_count(sfp))

        def _plain(rec):            # a lazy record pages its points in on .get
            return {k: rec.get(k) for k in ("points", "coord_space", "image_ref_size", "type", "name")
                    if rec.get(k) is not None}
        groups = self.selected_groups() or [self.group]
        if self.group not in groups:
            self.group = groups[0]
        jobs = [{"group": self.group, "rec": _plain(src_rec), "targets": targets}]
        for g in groups:
            if g == self.group:
                continue
            gfp = self.crown_source(g)
            _k, r_ = existing_record(self.pt, g, gfp)
            if r_ is None:
                continue
            job = {"group": g, "rec": _plain(r_), "targets": None}
            if _norm(gfp) != _norm(sfp):
                gax = ax_for(self.pt, gfp)
                job.update(source_fp=gfp, source_ax=gax, bands=match_bands(gax, CF.file_band_count(gfp)))
            jobs.append(job)
        try:
            src_root = self.pt.get_root_by_filepath(sfp) or ""
        except Exception:
            src_root = ""
        scan = {"targets": self._candidate_targets(), "opts": self._scan_opts(),
                "project_folder": getattr(self.pt, "project_folder", None),
                "gps_exif_cache": getattr(self.pt, "_gps_exif_cache", None), "source_root": src_root}
        self._clear_temp_items()
        if self.browser is not None:
            # its tiles index the rows about to be replaced
            self.browser.hide()
            self.browser.entries, self.browser.visible = [], []
        self.results = []
        self.table.setRowCount(0)
        self._saved_fps = []
        self.ctxs = {}
        self.ctx = None
        self._src_rec = jobs[0]["rec"]
        self._src_recs = {j["group"]: j["rec"] for j in jobs}
        self.worker = CanopyFindWorker(sfp, jobs, src_ax, cfg, scan, self)
        if cfg.get("ortho_shift"):
            self.worker.neighbours_of = self._project_neighbours(sfp)
        self.worker.progress.connect(self._on_progress)
        self.worker.source_ready.connect(self._on_source)
        self.worker.result.connect(self._on_result)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished.connect(self._on_finished)
        self.btn_find.setEnabled(False); self.btn_stop.setEnabled(True)
        self.progress.setRange(0, len(targets)); self.progress.setValue(0)
        self._t0 = time.perf_counter()
        self.worker.start()

    def stop(self):
        if self.worker is not None:
            self.worker.cancel()

    def _project_neighbours(self, sfp):
        """fp -> the project's crowns outlined on the source `sfp` and on that
        image (point and mask polygons left out): read here, on the GUI thread,
        and handed to the worker as plain records."""
        allp = getattr(self.pt, "all_polygons", {}) or {}
        on_src = {}
        for g in list(allp):
            _k, r = existing_record(self.pt, g, sfp)
            if isinstance(r, dict) and (r.get("type") or "polygon") == "polygon" and len(r.get("points") or []) >= 3                     and not dict.get(r, "is_mask_polygon", False):
                on_src[g] = _plain_record(r)
        cache = {}

        def of(fp):
            key = _norm(fp)
            if key not in cache:
                out = []
                for g, srec in on_src.items():
                    gmap = allp.get(g) or {}
                    rec = next((v for k, v in gmap.items() if _norm(k) == key), None)
                    if isinstance(rec, dict) and len(rec.get("points") or []) >= 3:
                        out.append({"group": g, "src": srec, "dst": _plain_record(rec), "weight": 1.0})
                cache[key] = out
            return cache[key]
        # the records are read now, not from the worker's thread
        for t in self._candidate_targets():
            try:
                of(t["fp"])
            except Exception:
                pass
        return lambda fp: cache.get(_norm(fp), [])

    def _activity(self, text):
        """A worker's progress text -> `activity`, its "(k of n)" as the count."""
        m = re.search(r"\((\d+) of (\d+)\)", str(text))
        if m:
            self.activity.emit(int(m.group(1)) - 1, int(m.group(2)), str(text))
        else:
            self.activity.emit(0, 0, str(text))

    def _on_progress(self, i, n, name):
        self.activity.emit(int(i), int(n), f"searching the frames: {name}" if name else "searching the frames")
        self.progress.setRange(0, max(1, n))
        self.progress.setValue(i)
        self.progress.setFormat(f"{i} / {n}  {name}" if name else f"{i} / {n}")

    def _on_source(self, ctx):
        self.ctxs[ctx.group] = ctx
        if self.ctx is None or ctx.group == self.group:
            self.ctx = ctx

    def ctx_of(self, row):
        g = self.results[row][1].get("group", self.group)
        return self.ctxs.get(g, self.ctx)

    def group_of(self, row):
        return self.results[row][1].get("group", self.group)

    def _say(self, title, msg, warn=False):
        """A message box, or in quiet mode the `problem` signal."""
        if self.quiet:
            logging.info("[canopy_finder] %s: %s", title, msg)
            self.problem.emit(f"{title}: {msg}")
        elif warn:
            QtWidgets.QMessageBox.warning(self, title, msg)
        else:
            QtWidgets.QMessageBox.information(self, title, msg)

    def _on_failed(self, msg):
        self._say("Find canopy", msg, warn=True)

    def _on_result(self, r, t):
        saved = ""
        g = t.get("group", self.group)
        if t.get("replaces"):
            # a frame whose alignment on the mosaic its flight set aside, searched again
            # (CanopyFindWorker._check_pass): this result takes the place of the first
            t = {k: v for k, v in t.items() if k != "replaces"}
            for i, (_r0, t0, _s0) in enumerate(self.results):
                if str(t0.get("group", self.group)) == str(g) and _norm(t0["fp"]) == _norm(t["fp"]):
                    self._replace_result(i, r)
                    return
        defer = self._is_raw_frame_result(r) and self.cb_best_frame.isChecked()
        if (r.has_polygon and not t.get("external") and self.cb_save.isChecked() and r.status in SAVABLE
                and not defer):
            saved = save_found_record(self.pt, g, t["fp"], r.record_points, r.image_ref_size,
                                      getattr(self.ctxs.get(g, self.ctx), "shape_type", "polygon"),
                                      self.cb_replace.isChecked())
            if saved in ("saved", "replaced"):
                self._saved_fps.append(t["fp"])
        elif t.get("external"):
            saved = "external"
        self.results.append([r, t, saved])
        self._add_row(len(self.results) - 1)
        self._set_result_buttons()

    def _replace_result(self, i, r):
        """Row i gets a new result for the same crown and image. An outline
        the first result saved is saved again from the new one; when the new
        one is not saved by itself (not found), the saved outline stays, as
        for a rejected row."""
        _r0, t, saved = self.results[i]
        g = t.get("group", self.group)
        if saved in ("saved", "replaced") and r.has_polygon and r.status in SAVABLE:
            saved = save_found_record(self.pt, g, t["fp"], r.record_points, r.image_ref_size,
                                      getattr(self.ctxs.get(g, self.ctx), "shape_type", "polygon"), True)
            if saved in ("saved", "replaced") and t["fp"] not in self._saved_fps:
                self._saved_fps.append(t["fp"])
        self.results[i] = [r, t, saved]
        self._drop_temp_outline(i)
        self._add_row(i, row=i)
        self._update_row(i)
        if self.browser is not None and self.browser.isVisible():
            self.browser.result_changed(i)

    def _add_row(self, i, row=None):
        r, t, saved = self.results[i]
        if row is None:
            row = self.table.rowCount()
            self.table.insertRow(row)
        vals = (str(t.get("group", self.group)), os.path.basename(r.target_fp), t.get("root", ""),
                self._status_text(r)
                + (f" — {r.message}" if r.message and r.status == "error" else ""),
                "" if r.score is None else f"{r.score:.3f}",
                f"{r.offset_m:.2f}" if r.has_polygon else "", f"{r.angle:+.1f}" if r.has_polygon else "",
                saved, f"{r.seconds:.2f}")
        for c, v in enumerate(vals):
            it = QtWidgets.QTableWidgetItem(v)
            if c == 3:
                col = {"found": "#2e7d32", "geo": "#1565c0", "low_score": "#ef6c00"}.get(r.status, "#c62828")
                it.setForeground(QtGui.QBrush(QtGui.QColor(col)))
            self.table.setItem(row, c, it)

    @staticmethod
    def _is_raw_frame_result(r):
        tg = r.extra.get("frame")
        return tg is not None and getattr(getattr(tg, "base", None) or tg, "kind", "") == "exif"

    @staticmethod
    def _frame_rank(r):
        """The order of "the best frame" for one crown: (frame aligned on the
        mosaic -- one whose alignment failed keeps its GPS error, 12-26 m on a
        Phase One flight, and its outline can sit whole in the frame and still
        be on another tree --, share of the crown inside the frame in 5 % steps
        -- a crown between two flight lines is cut by the edge of every nearest
        frame, and the frame showing it whole is the one people want --, kind
        of result, the most vertical view (the camera's view angle of the crown,
        tilt and roll included: a banked frame sees a crown near its centre
        obliquely) in FRAME_VIEW_STEP_DEG steps, score, crown near the frame
        centre). A projection kept because the registration moved the crown too
        far counts as neither aligned nor placed."""
        # the registration went further than dsm_aligned_max_move_m and the projection
        # was kept: over 735 such refusals on 34 FLIR Duo Pro R flights (one mosaic;
        # 453 before the FLIR fixes, 282 after) the kept projection matched the mosaic
        # once (NCC >= 0.3, red and green), the refused registration in 34 % and 46 %;
        # ranked as aligned and placed it was suggested over frames where the crown was
        # found -- 33 of 315 crown x date picks, one crown on 10 of 15 dates; 11 with
        # the FLIR fixes (2026-12-08)
        too_far = bool(r.extra.get("registration_too_far"))
        kind = (3 if r.status == "found" or (r.extra.get("aligned_projection") and not too_far) else
                2 if r.status == "geo" and (r.extra.get("dsm") or r.extra.get("anchored")) else
                1 if r.status in ("geo", "low_score") else 0)
        # "frame not aligned on the mosaic (...)" contains "aligned on the mosaic (" too
        aligned = 1 if str(r.extra.get("frame_align") or "").startswith("frame aligned") and not too_far else 0
        score = float(r.score) if r.score is not None else -1.0
        centre, inside = 0.0, CanopyFinderDialog._crown_inside(r)
        tg = r.extra.get("frame")
        if tg is not None and r.raw_pts is not None:
            c = np.asarray(r.raw_pts).mean(axis=0)
            centre = -float(np.hypot((c[0] - tg.raw_w / 2.0) / max(1.0, tg.raw_w),
                                     (c[1] - tg.raw_h / 2.0) / max(1.0, tg.raw_h)))
        view = r.extra.get("view_deg")
        # in 5-degree steps, the score deciding inside one: in whole degrees a frame
        # 0.3 deg more vertical beat one scoring 0.24 higher, often a frame of another
        # flight in other light -- 10 of 21 FLIR Duo Pro R crowns on one date once the
        # fine pass kept view_deg and the FLIR lean was read (2026-12-08)
        vertical = -float(np.floor(view / FRAME_VIEW_STEP_DEG)) if view is not None else 0.0
        return (aligned, round(inside * 20.0) / 20.0, kind, vertical, round(score, 3), centre)

    @staticmethod
    def _crown_inside(r):
        """Share (0-1) of the crown outline's area inside its frame."""
        tg = r.extra.get("frame")
        if tg is None or r.raw_pts is None:
            return 0.0
        P = np.asarray(r.raw_pts, np.float64).reshape(-1, 2)
        if len(P) < 3:
            return 0.0
        x0, y0 = P.min(axis=0)
        x1, y1 = P.max(axis=0)
        k = max(x1 - x0, y1 - y0) / 256.0 or 1.0            # rasterised on a ~256 px grid
        w, h = int(np.ceil((x1 - x0) / k)) + 2, int(np.ceil((y1 - y0) / k)) + 2
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.round((P - (x0, y0)) / k).astype(np.int32)], 1)
        yy, xx = np.nonzero(m)
        if not len(xx):
            return 0.0
        X, Y = x0 + xx * k, y0 + yy * k
        inn = (X >= 0) & (X <= tg.raw_w) & (Y >= 0) & (Y <= tg.raw_h)
        return float(inn.mean())

    def _frame_groups(self, only=None):
        """{(crown, folder): [rows]} of raw-frame results with an outline (the k
        nearest frames of one folder a crown was searched in)."""
        by = {}
        for i, (r, t, _s) in enumerate(self.results):
            if not r.has_polygon or not self._is_raw_frame_result(r):
                continue
            key = (str(self.group_of(i)), os.path.normcase(os.path.dirname(os.path.abspath(r.target_fp))))
            by.setdefault(key, []).append(i)
        if only is not None:
            by = {k: v for k, v in by.items() if only in v}
        return by

    def _suggest_best_frames(self):
        """Review first: every matched frame stays (nothing set aside, nothing
        saved), ranked; the best one is suggested. The choice is the user's
        (choose_frame). Returns {row: rank}."""
        out = {}
        for rows in self._frame_groups().values():
            ranked = sorted(rows, key=lambda i: self._frame_rank(self.results[i][0]), reverse=True)
            for k, i in enumerate(ranked):
                r, t, _s = self.results[i]
                t["rank"], t["best_of"] = k + 1, len(ranked)
                t.pop("best", None); t.pop("alternative", None)
                t["suggested"] = k == 0
                out[i] = k + 1
                it = self.table.item(i, 3)
                if it is not None:
                    lab = (f"suggested best (1 of {len(ranked)})" if k == 0
                           else f"match {k + 1} of {len(ranked)}")
                    it.setText(f"{self._status_text(r)} · {lab} · "
                               f"{self._crown_inside(r) * 100:.0f} % of the crown in the frame")
                    f = it.font(); f.setBold(k == 0); it.setFont(f)
        return out

    def _crown_shift(self, row, user_shift=None):
        """(dE, dN) m: the camera shift of this result's raw frame that puts its
        crown, as the result holds it now (registered, projected or moved by
        the user), on the crown drawn on the orthomosaic. None when the result
        is not a raw frame searched from a georeferenced mosaic with a DSM."""
        from . import dsm_geometry as DG
        r, t, _s = self.results[row]
        ctx = self.ctx_of(row)
        dsm_fp, ortho = self.dsm_file(), self.ortho_file()
        if r.raw_pts is None or ctx is None or not dsm_fp or not ortho or self.dsm_problem():
            return None
        tg = CF.frame_for(r.target_fp, fetch_missing=False, ax=t.get("ax") or {})
        if tg is None or tg.kind != "exif" or ctx.geo.kind != "geotiff":
            return None
        cfg = {"dsm": dsm_fp, "dsm_z_offset": self.dsm_offset.value(),
               "dsm_surface_offset": self.dsm_canopy.value(), "frame_align": self.cb_frame_align.isChecked(),
               "camera_shift_user": dict(self._user_shift if user_shift is None else user_shift)}
        dsm = DG.open_dsm(dsm_fp, self.dsm_canopy.value())
        fcfg, _note = DG.frame_shift_cfg(cfg, r.target_fp, ortho)
        return DG.crown_camera_shift(r.target_fp, tg, r.raw_pts, ctx.geo, ctx.raw_pts, dsm, fcfg)

    def _result_shifts(self, frames):
        """{frame key: (dE, dN)} for the frames to lay over that did not align on
        the mosaic but hold a matched crown: that crown places the frame."""
        out = {}
        for f in frames:
            key = os.path.normcase(os.path.abspath(str(f)))
            if key in self._user_shift:
                continue
            for i, (r, t, _s) in enumerate(self.results):
                if t.get("rejected") or r.raw_pts is None or _norm(r.target_fp) != _norm(f):
                    continue
                if str(r.extra.get("frame_align") or "").startswith("frame aligned"):
                    break                                   # aligned: the alignment places it
                if r.status != "found" and not r.extra.get("moved"):
                    continue                                # only a crown actually matched
                try:
                    sh = self._crown_shift(i, user_shift={})
                except Exception:
                    logging.info("[canopy_finder] frame not placed by its crown", exc_info=True)
                    sh = None
                if sh is not None:
                    out[key] = sh
                    break
        return out

    def crown_moved(self, row):
        """The user moved (or reshaped) a matched crown in its raw frame: where
        they put it says where that frame really is. The camera is moved so the
        crown drawn on the orthomosaic projects onto the moved outline, and a
        frame laid over the orthomosaic is laid again in its new place."""
        try:
            r, _t, _s = self.results[row]
            sh = self._crown_shift(row)
            if sh is None:
                return None
            key = os.path.normcase(os.path.abspath(str(r.target_fp)))
            self._user_shift[key] = sh
            r.extra["frame_align"] = (f"frame aligned on the mosaic ({sh[0]:+.1f} m E, "
                                      f"{sh[1]:+.1f} m N; placed by the crown you moved)")
            name = os.path.basename(str(r.target_fp))
            msg = f"{self.group_of(row)}: {name} placed by your correction ({sh[0]:+.1f} m E, {sh[1]:+.1f} m N)"
            logging.info("[canopy_finder] %s", msg)
            overlaid = any(_norm(f) == _norm(r.target_fp) for f in self._overlaid_frames)
            if overlaid and (self._live_overlays() or self._live_previews()):
                if self.overlay_worker is not None and self.overlay_worker.isRunning():
                    self._overlay_redo = True
                else:
                    frames = list(self._overlaid_frames)
                    self.clear_overlays()
                    self.overlay_frames(frames)
                self.progress.setFormat(msg + "; laying the frame over again…")
            else:
                self.progress.setFormat(msg + (f"; {name} is not laid over the orthomosaic "
                                               f"(Use this frame / Overlay frame to see it)"))
            g = str(self.group_of(row))
            if self.annotator_mode and self.cb_stitch.isChecked():
                QtCore.QTimer.singleShot(0, lambda g=g: self._stitch_again(g))
            self.placements_changed.emit(g)
            return sh
        except Exception:
            logging.exception("[canopy_finder] moved crown -> frame position failed")
            return None

    def _overlay_again(self):
        """A crown was moved while the overlay was being made: once more."""
        if self._overlay_redo:
            self._overlay_redo = False
            frames = list(self._overlaid_frames)
            QtCore.QTimer.singleShot(0, lambda: (self.clear_overlays(), self.overlay_frames(frames)))

    def use_frame(self, row):
        """"Use this frame" (browser / table): the choice (choose_frame), and
        -- with a DSM and an orthomosaic -- that frame alone laid over the
        orthomosaic (earlier overlays are cleared)."""
        out = self.choose_frame(row)
        try:
            busy = self.overlay_worker is not None and self.overlay_worker.isRunning()
            if self.dsm_file() and self.ortho_file() and not self.dsm_problem() and not busy:
                frames = self._frames_for_rows([row])
                if frames:
                    self.clear_overlays()
                    self.overlay_frames(frames)
        except Exception:
            logging.exception("[canopy_finder] overlay of the chosen frame failed")
        g = str(self.group_of(row))
        if self.annotator_mode and self.cb_stitch.isChecked():
            QtCore.QTimer.singleShot(0, lambda g=g: self._stitch_again(g))
        self.placements_changed.emit(g)
        return out

    def choose_frame(self, row):
        """The user's choice: this row becomes the best of its crown's nearest
        frames (saved when results are saved automatically), the others are set
        aside as alternatives (restorable)."""
        return self._pick_best_frames(forced=row)

    def _pick_best_frames(self, forced=None):
        """Of the raw frames of one folder a crown was searched in (its k
        nearest), keep the best (see _frame_rank) -- or `forced`, the row the
        user chose; the others become alternatives (rejected: out of Save all /
        export, restorable). The best is saved now when results are saved
        automatically. Returns {row: "best" | "alternative"}."""
        by = self._frame_groups(only=forced)
        marks = {}
        for rows in by.values():
            ranked = sorted(rows, key=lambda i: self._frame_rank(self.results[i][0]), reverse=True)
            if forced is not None:
                ranked.remove(forced)
                ranked.insert(0, forced)
            best = ranked[0]
            for i in ranked:
                r, t, saved = self.results[i]
                t["best_of"] = len(ranked)
                t.pop("suggested", None)
                if i == best:
                    t["best"] = True
                    t.pop("alternative", None)
                    t["rejected"] = False
                    marks[i] = "best"
                    if (not t.get("external") and self.cb_save.isChecked() and r.status in SAVABLE
                            and saved not in ("saved", "replaced")):
                        st = save_found_record(self.pt, self.group_of(i), t["fp"], r.record_points,
                                               r.image_ref_size,
                                               getattr(self.ctx_of(i), "shape_type", "polygon"),
                                               self.cb_replace.isChecked())
                        self.results[i][2] = st
                        if st in ("saved", "replaced"):
                            self._saved_fps.append(t["fp"])
                else:
                    t["alternative"] = True
                    t["rejected"] = True
                    self._drop_temp_outline(i)
                    marks[i] = "alternative"
                it = self.table.item(i, 3)
                if it is not None:
                    base = self._status_text(r)
                    pct = f" · {self._crown_inside(r) * 100:.0f} % of the crown in the frame"
                    it.setText((f"{base} · best of {len(ranked)}" if i == best and len(ranked) > 1
                                else f"{base} · alternative" if i != best else base) + pct)
                    if i == best and len(ranked) > 1:
                        f = it.font(); f.setBold(True); it.setFont(f)
                self._update_row(i)
        return marks

    @staticmethod
    def _status_text(r):
        if r.extra.get("anchored"):
            return "anchored"
        if r.extra.get("outline") == "registered":
            return f"{STATUS_TEXT.get(r.status, r.status)} (registered outline)"
        if r.extra.get("outline") == "projection":
            return "DSM projection (chosen)"
        if r.extra.get("registration_too_far"):
            return "DSM projection (registration went to another crown)"
        if r.extra.get("aligned_projection"):
            return "DSM projection (frame aligned)"
        if r.extra.get("dsm_kept"):
            return "DSM projection (low score)"
        return STATUS_TEXT.get(r.status, r.status)

    def use_outline(self, row, which):
        """Switch a raw-frame result between its DSM projection ("projection")
        and the crown registered in the frame ("registered"): a search with a
        DSM keeps both (the registered crown is the outline, or the projection
        after a low score); the other stays one click away. Re-saved when it
        was saved. True when switched."""
        r, t, saved = self.results[row]
        reg, geo, tg = r.extra.get("registered_pts"), r.geo_pts, r.extra.get("frame")
        if reg is None or geo is None or tg is None:
            return False
        P = np.asarray(reg if which == "registered" else geo, np.float64).reshape(-1, 2)
        pts, ref, inside = tg.to_record(P)
        if not inside:
            return False
        r.raw_pts = P
        r.record_points, r.image_ref_size = pts, ref
        d = P.mean(axis=0) - np.asarray(geo, np.float64).reshape(-1, 2).mean(axis=0)
        try:
            gx, gy = CF.gsd_m(tg, *P.mean(axis=0))
        except Exception:
            gx = gy = 0.0
        r.offset_px, r.offset_m = (float(d[0]), float(d[1])), float(np.hypot(d[0] * gx, d[1] * gy))
        if which == "registered":
            r.status = r.extra.get("registered_status") or "found"
            r.extra["dsm_kept"] = False
            r.extra["outline"] = "registered"
        else:
            r.status = "geo"
            r.extra["dsm_kept"] = True
            r.extra["outline"] = "projection"
        if saved in ("saved", "replaced") and not t.get("external"):
            st = save_found_record(self.pt, self.group_of(row), t["fp"], pts, ref,
                                   getattr(self.ctx_of(row), "shape_type", "polygon"), True)
            self.results[row][2] = st
            if st in ("saved", "replaced"):
                refresh_after_save(self.pt, [t["fp"]])
        it = self.table.item(row, 3)
        if it is not None:                 # keep what the review added (" · suggested best (1 of 3) · ...")
            old = it.text()
            it.setText(self._status_text(r) + (old[old.index(" · "):] if " · " in old else ""))
            it.setToolTip(r.message)
        it = self.table.item(row, 5)
        if it is not None:
            it.setText(f"{r.offset_m:.2f}")
        self._update_row(row)
        if self.browser is not None and self.browser.isVisible():
            self.browser.refresh_entries()
        return True

    def _anchor_results(self, agree_m=3.0, max_m=25.0):
        """Crowns of one frame share that frame's error (its GPS position: both
        palms of a Phase One frame were registered ~3.4 m W, 2.2 m S of their
        DSM projection, 0.5 m apart -- Barro Colorado, 2026-11-24).

        Each crown of a frame searched with a DSM votes with the shift its
        registration found (confident or not). When two or more votes agree
        within `agree_m` -- wrong matches land anywhere in the search radius and
        almost never agree -- their median moves every crown of that frame whose
        registration was not confident (the DSM projection kept). A single
        match, however good its score, moves nothing: on another frame the one
        crown above the threshold (0.217) was not the same tree in the mosaic
        and would have moved the others 9.5 m. Returns the rows changed."""
        by_pair = {}
        for i, (r, t, _s) in enumerate(self.results):
            if r.raw_pts is None or r.geo_pts is None or not r.extra.get("dsm") or t.get("rejected"):
                continue
            ctx = self.ctx_of(i)
            by_pair.setdefault((_norm(getattr(ctx, "fp", "") or ""), _norm(r.target_fp)), []).append(i)
        changed = []
        for rows in by_pair.values():
            votes = []
            for i in rows:
                r = self.results[i][0]
                reg = r.raw_pts if r.status == "found" else r.extra.get("registered_pts")
                if reg is not None:
                    votes.append((i, np.asarray(reg).mean(axis=0) - np.asarray(r.geo_pts).mean(axis=0)))
            kept = [i for i in rows if self.results[i][0].extra.get("dsm_kept")
                    and not self.results[i][0].extra.get("anchored")
                    and not self.results[i][0].extra.get("aligned_projection")]
            if len(votes) < 2 or not kept:
                continue
            tg = self.results[rows[0]][0].extra.get("frame")
            try:
                gx, gy = CF.gsd_m(tg, *np.asarray(self.results[rows[0]][0].geo_pts).mean(axis=0))
            except Exception:
                gx = gy = 1.0
            to_m = lambda v: float(np.hypot(v[0] * gx, v[1] * gy))
            # the largest group of votes agreeing within agree_m of one another's median
            best = []
            for _i, v in votes:
                grp = [(j, w) for j, w in votes if to_m(w - v) <= agree_m]
                if len(grp) > len(best):
                    best = grp
            if len(best) < 2:
                continue
            med = np.median([w for _j, w in best], axis=0)
            if to_m(med) > max_m or max(to_m(w - med) for _j, w in best) > agree_m:
                continue
            names = ", ".join(str(self.group_of(j)) for j, _w in best)
            for i in kept:
                r, t, saved = self.results[i]
                r.raw_pts = np.asarray(r.geo_pts) + med
                pts, ref, inside = tg.to_record(r.raw_pts)
                if not inside:
                    continue
                r.record_points, r.image_ref_size = pts, ref
                r.offset_px = (float(med[0]), float(med[1]))
                r.offset_m = to_m(med)
                r.extra["anchored"] = names
                r.message = (r.message + "; " if r.message else "") + \
                    f"anchored on {names}: moved {med[0] * gx:+.1f} m E, {-med[1] * gy:+.1f} m N"
                if saved in ("saved", "replaced") and not t.get("external"):
                    st = save_found_record(self.pt, self.group_of(i), t["fp"], pts, ref,
                                           getattr(self.ctx_of(i), "shape_type", "polygon"), True)
                    self.results[i][2] = st
                    if st in ("saved", "replaced"):
                        self._saved_fps.append(t["fp"])
                for c, v in ((3, self._status_text(r)), (5, f"{r.offset_m:.2f}"), (7, self.results[i][2])):
                    it = self.table.item(i, c)
                    if it is not None:
                        it.setText(v)
                        if c == 3:
                            it.setForeground(QtGui.QBrush(QtGui.QColor("#6a1b9a")))
                            it.setToolTip(r.message)
                changed.append(i)
        return changed

    def _update_row(self, i):
        r, t, saved = self.results[i]
        it = self.table.item(i, 7)
        if it is not None:
            it.setText("rejected" if t.get("rejected") else saved)
        grey = QtGui.QColor("#9e9e9e")
        for c in range(self.table.columnCount()):
            cell = self.table.item(i, c)
            if cell is None:
                continue
            f = cell.font()
            f.setStrikeOut(bool(t.get("rejected")))
            cell.setFont(f)
            if t.get("rejected"):
                if cell.data(QtCore.Qt.UserRole + 7) is None:
                    cell.setData(QtCore.Qt.UserRole + 7, cell.foreground())
                cell.setForeground(grey)
            elif cell.data(QtCore.Qt.UserRole + 7) is not None:
                cell.setForeground(cell.data(QtCore.Qt.UserRole + 7))
                cell.setData(QtCore.Qt.UserRole + 7, None)
        self._set_result_buttons()

    def _on_finished(self):
        self.btn_find.setEnabled(True); self.btn_stop.setEnabled(False)
        if getattr(self, "_skip_post", False):
            self._skip_post = False           # abandoned: another crown is on screen
            return
        try:
            self._anchor_results()
        except Exception:
            logging.exception("[canopy_finder] anchoring failed")
        try:
            if self.cb_best_frame.isChecked():
                if self.cb_review.isChecked():
                    self._suggest_best_frames()
                else:
                    self._pick_best_frames()
        except Exception:
            logging.exception("[canopy_finder] best frame selection failed")
        n_found = sum(1 for r, _t, _s in self.results if r.status in ("found", "geo"))
        self.progress.setFormat(f"{n_found} of {len(self.results)} found in "
                                f"{time.perf_counter() - getattr(self, '_t0', time.perf_counter()):.1f} s")
        if getattr(self, "_saved_fps", None):
            refresh_after_save(self.pt, self._saved_fps)
        if self.cb_zoom.isChecked():
            QtCore.QTimer.singleShot(150, self.zoom_all)
        reviewing = any(t.get("rank") for _r, t, _s in self.results)
        if (self.cb_browser.isChecked() or reviewing) and self.ctx is not None and self.results:
            self.open_browser()
        self._set_result_buttons()
        if self.cb_overlay_after.isChecked():
            self._overlay_after_find()
        if self.cb_stitch.isChecked():
            # right away, while the frames the search read are still cached
            self.stitch_crowns(quiet=True, force=self.annotator_mode)
        for g in {str(t.get("group", self.group)) for _r, t, _s in self.results}:
            self.placements_changed.emit(g)

    def _drop_overlays_of(self, key):
        """Remove the overlay items (viewer) tagged with `key` (a frame or a stitch)."""
        keep = []
        for v, it in self._overlays:
            try:
                if it.data(0) == key:
                    if it.scene() is not None:
                        it.scene().removeItem(it)
                    continue
            except RuntimeError:
                continue
            keep.append((v, it))
        self._overlays = keep

    def _stitch_again(self, group):
        if self.stitch_worker is not None and self.stitch_worker.isRunning():
            QtCore.QTimer.singleShot(500, lambda: self._stitch_again(group))
            return
        self.stitch_crowns(groups=[group], force=True, quiet=True)

    # ---------------- driven from code (the Annotator's raw frames) ----------------
    def configure(self, folder=None, dsm=None, ortho=None, k=None, res_m="keep", stitch=None, frames=None,
                  browser=None, zoom=False, workers=None):
        """Set the dialog up for a search driven from code: the raw frames of
        `folder` (external: never written to), the DSM and its orthomosaic, the
        k nearest frames, every frame kept (no best-frame pick), the stitch's
        and the crown detail's pixel (`res_m`, None = the frames' own), what is
        laid over the mosaic after the search (`stitch`, `frames`) and whether
        the canopy browser opens."""
        self.cb_save.setChecked(False)
        self.cb_best_frame.setChecked(False)
        self.cb_review.setChecked(False)
        self.cb_zoom.setChecked(bool(zoom))
        if k is not None:
            self.k_near.blockSignals(True)
            self.k_near.setValue(int(k))
            self.k_near.blockSignals(False)
        if workers is not None:
            self.workers.setValue(int(workers))
        if dsm is not None or ortho is not None:
            if dsm is not None:
                self.dsm_path.setText(str(dsm))
            if ortho is not None:
                self.ortho_path.setText(str(ortho))
            self._save_dsm_settings()
        if res_m != "keep":
            i = self.stitch_res.findData(res_m)
            if i < 0 and res_m:
                self.stitch_res.addItem(f"{res_m * 100:g} cm", res_m)
                i = self.stitch_res.count() - 1
            if i >= 0:
                self.stitch_res.blockSignals(True)
                self.stitch_res.setCurrentIndex(i)
                self.stitch_res.blockSignals(False)
            self.detail_res_m = res_m
        if stitch is not None:
            self.cb_stitch.blockSignals(True)
            self.cb_stitch.setChecked(bool(stitch))
            self.cb_stitch.blockSignals(False)
        if frames is not None:
            self.cb_overlay_after.blockSignals(True)
            self.cb_overlay_after.setChecked(bool(frames))
            self.cb_overlay_after.blockSignals(False)
        if browser is not None:
            self.cb_browser.setChecked(bool(browser))
        if folder:
            f = os.path.normpath(str(folder))
            if self._ext_paths != [f] or not self.rb_ext.isChecked():
                self._ext_paths = [f]
                self._ext_path = f
                self.ext_list.clear()
                self.ext_list.addItems([f])
                self.rb_ext.blockSignals(True)
                self.rb_ext.setChecked(True)
                self.rb_ext.blockSignals(False)

    def run_when_ready(self, group, source_fp):
        """Aim at one crown and search it as soon as its nearest frames are
        known (the scan runs off the UI thread)."""
        self.stop()
        self._start_after_scan = True
        self.set_source(group, source_fp)          # rescans, or fills from the scan cache
        sw = getattr(self, "scan_worker", None)
        if self._start_after_scan and not (sw is not None and sw.isRunning()):
            # the scan was cached: _fill_targets ran before the flag was read
            self._start_after_scan = False
            if self.btn_find.isEnabled():
                self.start()
            else:
                self._say("Find canopy", "the crown's image cannot be read or located")

    def abandon(self):
        """Drop the crown on screen (the Annotator moved on): its search
        stopped with no after-steps, its overlays and stitch no longer laid
        over when they arrive, its overlays and browser cleared."""
        if self.worker is not None and self.worker.isRunning():
            self._skip_post = True
            self.worker.cancel()
            for sig in (self.worker.result, self.worker.source_ready, self.worker.progress, self.worker.failed):
                try:
                    sig.disconnect()      # its late results belong to the crown left behind
                except TypeError:
                    pass
        sw = getattr(self, "scan_worker", None)
        if sw is not None and sw.isRunning():
            sw.cancel()
        self._start_after_scan = False
        self._start_pending = False
        self._stitch_gen += 1
        self._stitch_waiting = False
        for w in (self.overlay_worker, self.stitch_worker):
            if w is not None and w.isRunning():
                w.cancel()
                try:
                    w.done.disconnect()
                except TypeError:
                    pass
        self._overlay_redo = False
        self._overlay_keys = {}
        self.clear_overlays()
        self._clear_temp_items()
        if self.browser is not None:
            self.browser.hide()

    def _render_key(self, kind, what):
        """A RenderCache key: what is drawn (a stitched crown / a frame), on
        which mosaic, at which pixel, from which placements of the crown on
        screen (moved since: another key)."""
        import hashlib
        try:
            pl = self.placements(self.group)
            if kind == "frame":
                pl = [d for d in pl if _norm(d["target_fp"]) == _norm(what)]
            pl = json.dumps(pl, sort_keys=True, default=str)
        except Exception:
            pl = repr(time.time())
        h = hashlib.md5(pl.encode("utf-8")).hexdigest()
        ref = _norm(what) if kind == "frame" else str(what)
        return (kind, ref, _norm(self.ortho_file() or ""), self.detail_res_m if kind == "frame"
                else self.stitch_res.currentData(), bool(self.cb_frame_align.isChecked()), h)

    def busy(self):
        if getattr(self, "_start_pending", False) or self._start_after_scan or self._stitch_waiting:
            return True
        return any(w is not None and w.isRunning()
                   for w in (self.worker, getattr(self, "scan_worker", None), self.stitch_worker,
                             self.overlay_worker))

    _EXTRA_KEYS = ("frame_align", "view_deg", "moved", "outline", "dsm_kept", "aligned_projection", "anchored",
                   "dsm", "registered_status", "registered_pts", "work_scale", "skipped_unread")

    @staticmethod
    def _plainify(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, (np.floating, np.integer)):
            return v.item()
        if isinstance(v, (list, tuple)):
            return [CanopyFinderDialog._plainify(x) for x in v]
        if isinstance(v, dict):
            return {str(k): CanopyFinderDialog._plainify(x) for k, x in v.items()}
        return v

    def placements(self, group):
        """This crown's results as plain data (JSON): per frame where its crown
        is (registered, projected or moved by the user), how the frame was
        placed and the camera shift the user's correction gave it."""
        out = []
        for r, t, _s in self.results:
            if str(t.get("group", self.group)) != str(group):
                continue
            key = os.path.normcase(os.path.abspath(str(r.target_fp)))
            ex = {k: self._plainify(r.extra[k]) for k in self._EXTRA_KEYS if k in r.extra}
            out.append({
                "target_fp": str(r.target_fp), "status": r.status, "message": r.message,
                "raw_pts": self._plainify(r.raw_pts), "geo_pts": self._plainify(r.geo_pts),
                "record_points": self._plainify(r.record_points), "image_ref_size": self._plainify(r.image_ref_size),
                "square": self._plainify(r.square), "offset_px": self._plainify(r.offset_px),
                "offset_m": float(r.offset_m or 0.0), "angle": float(r.angle or 0.0),
                "score": None if r.score is None else float(r.score), "method": r.method,
                "seconds": float(r.seconds or 0.0), "q2raw": self._plainify(r.q2raw), "extra": ex,
                "target": {k: self._plainify(t[k]) for k in ("fp", "root", "project", "external", "rejected")
                           if k in t},
                "user_shift": self._plainify(self._user_shift.get(key))})
        return out

    def load_placements(self, group, source_fp, data):
        """Show a crown from stored placements, with no search: the results
        rebuilt, then the same steps as after a search (browser, frames laid
        over, stitch)."""
        self.stop()
        self.set_source(group, source_fp)
        sfp = self.source_fp()
        _k, src_rec = existing_record(self.pt, group, sfp)
        if src_rec is None:
            self._say("Find canopy", "The source polygon was not found.", warn=True)
            return False
        rec = {k: src_rec.get(k) for k in ("points", "coord_space", "image_ref_size", "type", "name")
               if src_rec.get(k) is not None}
        cfg = self.cfg()
        src_ax = ax_for(self.pt, sfp)
        cfg["bands"] = match_bands(src_ax, CF.file_band_count(sfp))
        ctx = CF.prepare_source(sfp, rec, src_ax, cfg, group)
        self._clear_temp_items()
        if self.browser is not None:
            self.browser.hide()
            self.browser.entries, self.browser.visible = [], []
        self.results = []
        self.table.setRowCount(0)
        self._saved_fps = []
        self.ctxs = {group: ctx}
        self.ctx = ctx
        self._src_rec = rec
        self._src_recs = {group: rec}
        self.group = group
        arr = lambda v: None if v is None else np.asarray(v, np.float64)
        for d in data or []:
            fp = d["target_fp"]
            ex = dict(d.get("extra") or {})
            for k in ("registered_pts",):
                if ex.get(k) is not None:
                    ex[k] = arr(ex[k])
            ax = ax_for(self.pt, fp, (d.get("target") or {}).get("project"))
            tg = CF.frame_for(fp, fetch_missing=False, ax=ax or {})
            if tg is not None:
                ex["frame"] = tg
            r = CF.Result(target_fp=fp, status=d.get("status", "geo"), message=d.get("message", ""),
                          raw_pts=arr(d.get("raw_pts")), geo_pts=arr(d.get("geo_pts")),
                          record_points=d.get("record_points"), image_ref_size=d.get("image_ref_size"),
                          square=tuple(d["square"]) if d.get("square") else None,
                          offset_px=tuple(d.get("offset_px") or (0.0, 0.0)), offset_m=d.get("offset_m", 0.0),
                          angle=d.get("angle", 0.0), score=d.get("score"), method=d.get("method", ""),
                          seconds=d.get("seconds", 0.0), q2raw=arr(d.get("q2raw")), extra=ex)
            t = dict(d.get("target") or {"fp": fp, "external": True})
            t["fp"], t["ax"], t["group"] = fp, ax, group
            self.results.append([r, t, "external" if t.get("external") else ""])
            self._add_row(len(self.results) - 1)
            if d.get("user_shift") is not None:
                self._user_shift[os.path.normcase(os.path.abspath(fp))] = tuple(d["user_shift"])
        self._t0 = time.perf_counter()
        self._on_finished()
        return True

    def _save_stitch_after(self, on):
        try:
            QtCore.QSettings(*SETTINGS_ID).setValue("canopy_finder/stitch_after", "true" if on else "false")
        except Exception:
            pass

    def _stitch_jobs(self, groups=None, force=False):
        """([job], [note]): per crown and folder of raw frames it was searched
        in, the frames to stitch -- most of all those of a crown no frame holds
        whole (all of them, or a crown that is whole, when `force`)."""
        from . import dsm_geometry as DG
        by = {}
        for i, (r, t, _s) in enumerate(self.results):
            if t.get("rejected") or not r.has_polygon or r.raw_pts is None or not self._is_raw_frame_result(r):
                continue
            g = str(self.group_of(i))
            if groups is not None and g not in groups:
                continue
            folder = os.path.normcase(os.path.dirname(os.path.abspath(r.target_fp)))
            by.setdefault((g, folder), []).append(i)
        n_folders = {}
        for g, _f in by:
            n_folders[g] = n_folders.get(g, 0) + 1
        jobs, notes = [], []
        for (g, folder), rows in by.items():
            ctx = self.ctx_of(rows[0])
            if ctx is None or ctx.geo is None or ctx.geo.kind != "geotiff" or ctx.raw_pts is None:
                notes.append(f"{g}: not drawn on a georeferenced mosaic")
                continue
            best = max(self._crown_inside(self.results[i][0]) for i in rows)
            if best >= DG.STITCH_WHOLE and not force:
                continue                                    # one frame holds it whole
            frames, seen = [], set()
            for i in sorted(rows, key=lambda i: self._frame_rank(self.results[i][0]), reverse=True):
                r, t, _s = self.results[i]
                if _norm(r.target_fp) in seen:
                    continue
                seen.add(_norm(r.target_fp))
                tg = CF.frame_for(r.target_fp, fetch_missing=False, ax=t.get("ax") or {})
                if tg is None or tg.kind != "exif":
                    continue
                note = str(r.extra.get("frame_align") or "")
                aligned = note.startswith("frame aligned")
                moved = bool(r.extra.get("moved")) or "placed by the crown you moved" in note
                frames.append({"fp": r.target_fp, "tg": tg, "pts": np.array(r.raw_pts, np.float64),
                               "view_deg": r.extra.get("view_deg"), "aligned": aligned and not moved,
                               "moved": moved, "matched": aligned or r.status == "found" or moved})
            if len(frames) < (1 if force else 2):
                notes.append(f"{g}: only one frame shows it")
                continue
            jobs.append({"group": g, "src_geo": ctx.geo, "src_pts": np.array(ctx.raw_pts, np.float64),
                         "best": best, "frames": frames, "folder": folder,
                         "tag": os.path.basename(folder) if n_folders[g] > 1 else ""})
        return jobs, notes

    def stitch_crowns(self, groups=None, force=False, quiet=False, out_dir=None, write=None, write_frames=False):
        """Stitch the big crowns (the option "Stitch a big crown...", or the
        table's menu for one crown) from their raw frames: StitchWorker.
        `write`: write the GeoTIFF (default: yes, except in annotator mode,
        where a stitch is only shown until exported); `out_dir`: where (default
        the export folder); `write_frames`: each frame's crown too."""
        title = "Stitch crown"
        self._stitch_waiting = False
        if self.stitch_worker is not None and self.stitch_worker.isRunning():
            if self.annotator_mode:
                # the crown on screen is stitched once the previous one is done
                # (silently dropped, the new crown showed no stitch: BCI tree2, 2026-11-27);
                # a crown left meanwhile (abandon) is not stitched any more
                self._stitch_waiting = True
                gen = self._stitch_gen

                def again():
                    if gen != self._stitch_gen:
                        return
                    self.stitch_crowns(groups, force, quiet, out_dir=out_dir, write=write,
                                       write_frames=write_frames)
                QtCore.QTimer.singleShot(300, again)
                return True
            if not quiet:
                QtWidgets.QMessageBox.information(self, title, "Still stitching the previous crowns.")
            return False
        dsm, ortho = self.dsm_file(), self.ortho_file()
        bad = self.dsm_problem()
        if bad or not dsm or not ortho:
            why = f"the DSM can't be used: {bad}" if bad else "set the DSM and the orthomosaic (Surface model)"
            if quiet:
                self.progress.setFormat(self.progress.format() + f"  · stitching skipped: {why}")
                if self.quiet:
                    self.problem.emit(f"Stitch crown: {why}")
            else:
                QtWidgets.QMessageBox.information(self, title, f"Stitching needs the DSM: {why}.")
            return False
        jobs, notes = self._stitch_jobs(groups, force)
        if not jobs and self.annotator_mode:
            for g in groups or []:
                for _v, it in list(self._overlays):
                    try:
                        tag = str(it.data(0))
                    except RuntimeError:
                        continue
                    if tag.endswith(f"{g}_stitched.tif"):
                        self._drop_overlays_of(it.data(0))
        if not jobs:
            if self.quiet and force:
                self.problem.emit("Stitch crown: nothing to stitch" + (": " + "; ".join(notes) if notes else ""))
            if not quiet:
                QtWidgets.QMessageBox.information(
                    self, title, "Nothing to stitch" + (": " + "; ".join(notes) if notes else
                                                        ": one frame holds every crown whole."))
            return False
        out_dir = out_dir or self.ex_dir.text().strip() or self.default_export_dir()
        if not out_dir:
            out_dir = os.path.dirname(os.path.abspath(ortho))
        if write is None:
            write = not self.annotator_mode
        if self.annotator_mode and not write:
            # a crown seen before: its stitch as it was made then (RenderCache)
            todo = []
            for j in jobs:
                j["cache_key"] = self._render_key("stitch", j["group"])
                d = RENDER_CACHE.get(j["cache_key"])
                if d is not None:
                    QtCore.QTimer.singleShot(0, lambda d=d: self._on_stitched(d))
                else:
                    todo.append(j)
            jobs = todo
            if not jobs:
                return True
        self.stitch_worker = StitchWorker(ortho, jobs, dsm,
                                          {"dsm_z_offset": self.dsm_offset.value(),
                                           "dsm_surface_offset": self.dsm_canopy.value(),
                                           "frame_align": self.cb_frame_align.isChecked(),
                                           "camera_shift_user": dict(self._user_shift),
                                           "camera_shift_result": {}}, out_dir, self,
                                          res_m=self.stitch_res.currentData(), write=write,
                                          write_frames=write_frames)
        self.stitch_worker.done.connect(self._on_stitched)
        self.stitch_worker.progress.connect(self.progress.setFormat)
        self.stitch_worker.progress.connect(self._activity)
        self.stitch_worker.failed.connect(lambda msg: self._say(title, msg, warn=True))
        self.stitch_worker.start()
        return True

    def _on_stitched(self, d):
        g, res, out_fp = d["group"], d["res"], d["out_fp"]
        if d.get("cache_key") is not None and not d.get("written", True):
            RENDER_CACHE.put(d["cache_key"], d)
        if self.render_only:
            return                   # a crown prepared ahead: shown when the Annotator opens it
        best = d.get("best")
        msg = (f"{g}: stitched from {len(res['used'])} frame(s), {res['coverage'] * 100:.0f}% of the crown"
               + (f" (whole in no single frame: at most {best * 100:.0f}% inside one)" if best is not None else "")
               + f", {res['seconds']:.1f} s"
               + (f" -> {os.path.basename(out_fp)}" if d.get("written", True) else ""))
        by = {"user": "placed by the crown you moved", "alignment": "placed by its alignment",
              "crown": "placed by its crown match only, confirmed by the frames before it"}
        detail = "\n".join(
            [msg, ""] + [f"{os.path.basename(str(u['fp']))}: "
                         + (f"{by[u['placed_by']]}, " if u.get("placed_by") in by else "")
                         + (f"view {u['view_deg']:.1f}°, " if u.get("view_deg") is not None else "")
                         + f"moved {u['shift_m']:.2f} m by StackReg, {u['covers'] * 100:.0f}% of the crown"
                         for u in res["used"]]
            + [f"{os.path.basename(str(fp))}: left out ({why})" for fp, why in res["skipped"]])
        logging.info("[canopy_finder] %s", detail.replace("\n", " | "))
        self._stitched[g] = {"out_fp": out_fp if d.get("written", True) else None, "coverage": res["coverage"],
                             "frames": len(res["used"]), "res_m": res["res_m"]}
        self.progress.setFormat(msg)
        try:
            if self._stitch_on_viewer(d, detail):
                return
        except Exception:
            logging.info("[canopy_finder] stitched crown not laid on the viewer", exc_info=True)
        try:
            prev = self._preview_for(d["ortho"])
            layer = prev.add_layer({"frame": out_fp, "rgba": res["rgba"], "xy": res["xy"], "step": res["step"],
                                    "geo": d["geo"], "base": d.get("base")},
                                   outlines=[(g, res["crown_px"], "found")], out_fp=out_fp)
            layer["list_item"].setText(f"{g} stitched ({len(res['used'])} frames, "
                                       f"{res['coverage'] * 100:.0f}% of the crown)")
            layer["list_item"].setToolTip(out_fp + "\n\n" + detail)
        except Exception:
            logging.info("[canopy_finder] stitched crown not shown", exc_info=True)

    def _stitch_on_viewer(self, d, tip=""):
        """The stitched crown laid over the orthomosaic's viewer when it is open
        here (at the stitch's own pixel; above the frames laid over it), with
        its crown outline and a tick of its own. False when it is not open."""
        ortho, res = d["ortho"], d["res"]
        v = live_viewer_for(self.pt, ortho)
        self._drop_overlays_of(d["out_fp"])
        pix = getattr(v, "_image", None) if v is not None else None
        if pix is None:
            return False
        pm = pix.pixmap()
        pw, ph = (pm.width(), pm.height()) if pm is not None and not pm.isNull() else (0, 0)
        if not (pw and ph):
            return False
        # stitch px -> the viewer's frame (its .ax may crop / rotate the mosaic)
        # -> the pixmap: an affine map from three corners
        raw = d["geo"]
        vg = CF.frame_for(ortho, ax=ax_for(self.pt, ortho)) or raw
        h, w = res["rgba"].shape[:2]
        src = np.float32([[0, 0], [w, 0], [0, h]])
        on_raw = np.asarray(res["xy"], np.float64) + src.astype(np.float64) * res["step"]
        on_view = vg.world_to_px(raw.px_to_world(on_raw)) * (pw / float(vg.raw_w), ph / float(vg.raw_h))
        A = cv2.getAffineTransform(src, on_view.astype(np.float32))
        to_scene = pix.sceneTransform()
        buf = np.ascontiguousarray(res["rgba"])
        img = QtGui.QImage(buf.data, w, h, 4 * w, QtGui.QImage.Format_RGBA8888).copy()
        item = QtWidgets.QGraphicsPixmapItem(QtGui.QPixmap.fromImage(img))
        del img
        item.setTransform(QtGui.QTransform(float(A[0, 0]), float(A[1, 0]), float(A[0, 1]), float(A[1, 1]),
                                           float(A[0, 2]), float(A[1, 2])) * to_scene)
        item.setTransformationMode(QtCore.Qt.SmoothTransformation)
        item.setOpacity(self.overlay_opacity.value() / 100.0)
        item.setZValue(0.77)
        item.setAcceptedMouseButtons(QtCore.Qt.NoButton)
        item.setToolTip(tip or os.path.basename(d["out_fp"]))
        item.setData(0, d["out_fp"])
        pix.scene().addItem(item)
        self._overlays.append((v, item))
        P = vg.world_to_px(raw.px_to_world(res["crown_px"])) * (pw / float(vg.raw_w), ph / float(vg.raw_h))
        pen = QtGui.QPen(QtGui.QColor(OUTLINE_STYLE["found"][0]), 2.5)
        pen.setCosmetic(True)
        poly = QtWidgets.QGraphicsPolygonItem(QtGui.QPolygonF([QtCore.QPointF(float(x), float(y)) for x, y in P]))
        poly.setPen(pen)
        poly.setTransform(to_scene)
        poly.setZValue(0.8)
        poly.setAcceptedMouseButtons(QtCore.Qt.NoButton)
        poly.setToolTip(f"{d['group']}: the crown drawn on the orthomosaic")
        poly.setData(0, d["out_fp"])
        pix.scene().addItem(poly)
        self._overlays.append((v, poly))
        self._overlay_ticks(v)
        return True

    def _save_overlay_after(self, on):
        try:
            QtCore.QSettings(*SETTINGS_ID).setValue("canopy_finder/overlay_after", "true" if on else "false")
        except Exception:
            pass

    def _overlay_after_find(self):
        """The option "Overlay the matched frames": every raw frame with a
        match (not set aside) laid over the orthomosaic once the search ends.
        Quietly skipped -- with a note in the progress bar -- when the DSM or
        the orthomosaic is missing, or nothing matched in a raw frame."""
        rows = [i for i, (r, t, _s) in enumerate(self.results)
                if r.has_polygon and not t.get("rejected") and self._is_raw_frame_result(r)]
        if not rows:
            return False
        if self.dsm_problem() or not self.dsm_file() or not self.ortho_file():
            self.progress.setFormat(self.progress.format() + "  · overlay skipped: set the DSM and the orthomosaic")
            return False
        frames = self._frames_for_rows(rows)
        if not frames:
            return False
        self.overlay_frames(frames)
        return True

    # ---------------- results -> viewers ----------------
    def _result_record_space(self, r):
        return r.record_points, r.image_ref_size

    def zoom_all(self):
        """Zoom every live viewer showing the source or a result onto the crown;
        draw a dashed, draggable outline for results that were not saved."""
        self._clear_temp_items()
        sfp = self.source_fp()
        v = live_viewer_for(self.pt, sfp)
        if v is not None and self._src_rec is not None:
            zoom_viewer_to(self.pt, v, self._src_rec.get("points") or [], self._src_rec.get("image_ref_size") or {})
        for i, (r, t, saved) in enumerate(self.results):
            if not r.has_polygon or t.get("external") or t.get("rejected"):
                continue
            v = live_viewer_for(self.pt, r.target_fp)
            if v is None:
                continue
            pts, ref = self._result_record_space(r)
            zoom_viewer_to(self.pt, v, pts, ref)
            if saved not in ("saved", "replaced", "browser"):
                self._add_temp_outline(v, pts, ref, r.status, i)

    def _add_temp_outline(self, viewer, pts, ref, status, row=None):
        poly = record_scene_polygon(viewer, pts, ref)
        if poly is None:
            return
        item = TempOutline(poly, self, viewer, row, status)
        try:
            viewer.scene().addItem(item)
            self._temp_items.append((viewer, item))
            viewer._has_canopy_temp = True
        except Exception:
            pass

    def temp_outline_moved(self, item):
        """A dashed outline was dragged in a grid viewer: the result follows it."""
        row, viewer = item.row, item.viewer
        if row is None or not (0 <= row < len(self.results)):
            return
        r, t, _s = self.results[row]
        scene_poly = item.mapToScene(item.polygon())
        pts = []
        for k in range(scene_poly.count()):
            ip = self.pt.scene_to_image_coords(viewer, scene_poly.at(k))
            pts.append((float(ip.x()), float(ip.y())))
        h, w = self.pt.polygon_basis_hw(viewer)
        if not (h and w):
            return
        r.record_points, r.image_ref_size = pts, {"w": int(w), "h": int(h)}
        try:
            g = CF.frame_for(r.target_fp, fetch_missing=False, ax=t.get("ax") or ax_for(self.pt, r.target_fp))
            r.raw_pts = g.from_record({"points": pts, "coord_space": "image", "image_ref_size": r.image_ref_size})
        except Exception:
            logging.debug("[canopy_finder] moved outline -> raw failed", exc_info=True)
        r.extra["moved"] = True
        self.crown_moved(row)
        if self.browser is not None and self.browser.isVisible():
            self.browser.result_changed(row)

    def _clear_temp_items(self):
        for v, item in self._temp_items:
            try:
                v._has_canopy_temp = False
            except RuntimeError:
                pass
            try:
                sc = item.scene()
                if sc is not None:
                    sc.removeItem(item)
            except RuntimeError:
                pass
        self._temp_items = []

    def show_result(self, row):
        """Double-click: zoom to it if it is on screen, else go to its root."""
        if not (0 <= row < len(self.results)):
            return
        r, t, _saved = self.results[row]
        if not r.has_polygon:
            return
        if t.get("external"):
            self.open_browser(focus_fp=r.target_fp)
            return
        show_in_grid(self.pt, r.target_fp, r.record_points, r.image_ref_size)

    def save_row(self, row, replace=None):
        r, t, saved = self.results[row]
        if not r.has_polygon or t.get("external") or saved in ("saved", "replaced"):
            return saved
        st = save_found_record(self.pt, self.group_of(row), t["fp"], r.record_points, r.image_ref_size,
                               getattr(self.ctx_of(row), "shape_type", "polygon"),
                               self.cb_replace.isChecked() if replace is None else replace)
        self.results[row][2] = st
        self._update_row(row)
        if st in ("saved", "replaced"):
            refresh_after_save(self.pt, [t["fp"]])
            self.zoom_all()
        return st

    def save_all(self, ask=True):
        """Save every unsaved result with an outline on a current-project image
        (found, low score or geo). Images already holding the group are replaced
        only after one question (zip backup first). Returns the number saved."""
        rows = [i for i, (r, t, s) in enumerate(self.results)
                if r.has_polygon and not t.get("external") and not t.get("rejected")
                and s not in ("saved", "replaced")]
        if not rows:
            if ask:
                QtWidgets.QMessageBox.information(self, "Save all", "Nothing left to save.")
            return 0
        exists = [i for i in rows
                  if existing_record(self.pt, self.group_of(i), self.results[i][1]["fp"])[1] is not None]
        replace = False
        if exists and ask:
            ans = QtWidgets.QMessageBox.question(
                self, "Save all",
                f"{len(exists)} of the {len(rows)} outline(s) are for images that already hold that polygon.\n"
                "Replace them too (a zip backup is written first)?\n\n"
                "No = save only the others.",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No | QtWidgets.QMessageBox.Cancel,
                QtWidgets.QMessageBox.No)
            if ans == QtWidgets.QMessageBox.Cancel:
                return 0
            replace = ans == QtWidgets.QMessageBox.Yes
        fps, n = [], 0
        for i in rows:
            r, t, _s = self.results[i]
            st = save_found_record(self.pt, self.group_of(i), t["fp"], r.record_points, r.image_ref_size,
                                   getattr(self.ctx_of(i), "shape_type", "polygon"), replace)
            self.results[i][2] = st
            self._update_row(i)
            if st in ("saved", "replaced"):
                fps.append(t["fp"]); n += 1
        if fps:
            refresh_after_save(self.pt, fps)
            self.zoom_all()
        self._set_result_buttons()
        if self.browser is not None and self.browser.isVisible():
            self.browser.refresh_page()
        return n

    def _table_menu(self, pos):
        row = self.table.rowAt(pos.y())
        if row < 0:
            return
        r, t, saved = self.results[row]
        m = QtWidgets.QMenu(self)
        a_show = m.addAction("Show / zoom")
        a_save = m.addAction("Save this polygon")
        a_repl = m.addAction("Save, replacing the existing one")
        a_use = m.addAction("Use this frame (the best of this crown's nearest frames)")
        a_use.setEnabled(r.has_polygon and self._is_raw_frame_result(r) and len(self._frame_groups(only=row)) > 0)
        a_over = m.addAction("Overlay the frame(s) on the orthomosaic (DSM)")
        a_over.setEnabled(bool(self.dsm_file()))
        a_stitch = m.addAction("Stitch this crown from its frames (GeoTIFF)")
        a_stitch.setEnabled(bool(self.dsm_file()) and r.has_polygon and self._is_raw_frame_result(r))
        # the outline shown now: the projection after a low score, an aligned
        # frame's projection, or the user's choice; else the registered crown
        to_reg = bool(r.extra.get("dsm_kept")) and r.extra.get("outline") != "registered"
        a_outline = m.addAction("Use the registered outline instead of the DSM projection" if to_reg
                                else "Use the DSM projection instead of the registered outline")
        a_outline.setEnabled(r.extra.get("registered_pts") is not None and r.geo_pts is not None
                             and not t.get("external"))
        m.addSeparator()
        a_rej = m.addAction("Restore (back into Save all and the export)" if t.get("rejected")
                            else "Reject (leave out of Save all and the export)")
        ok = r.has_polygon and not t.get("external") and not t.get("rejected") and saved not in ("saved", "replaced")
        a_save.setEnabled(ok); a_repl.setEnabled(ok)
        ch = m.exec_(self.table.viewport().mapToGlobal(pos))
        if ch == a_rej:
            self.set_rejected(row, not t.get("rejected"))
        elif ch == a_show:
            self.show_result(row)
        elif ch == a_save:
            if self.save_row(row) == "exists":
                QtWidgets.QMessageBox.information(self, "Find canopy",
                                                  f"'{self.group_of(row)}' already exists on that image (kept).")
        elif ch == a_repl:
            self.save_row(row, replace=True)
        elif ch == a_use:
            self.use_frame(row)
            if self.browser is not None and self.browser.isVisible():
                self.browser.refresh_entries()
        elif ch == a_outline:
            self.use_outline(row, "registered" if to_reg else "projection")
        elif ch == a_stitch:
            self.stitch_crowns(groups=[str(self.group_of(row))], force=True)
        elif ch == a_over:
            sel = sorted({ix.row() for ix in self.table.selectionModel().selectedRows()})
            self.overlay_frames(self._frames_for_rows(sel if row in sel else [row]))

    # ---------------- export / browser ----------------
    def export(self, groups=None, folder=None, fmt=None, quiet=False):
        """Per crown, into <folder>/<crown>_<source>/: the source crop and the
        crop of every target it was found in (rejected ones left out), aligned on
        the source crop, as GeoTIFF or JPEG, + <crown>_metadata.csv. Default
        folder: canopy_exports inside the project. Returns the crown folders."""
        if not self.results or not self.ctxs:
            return []
        d = folder or self.ex_dir.text().strip()
        if not d:
            self._browse_export_dir()
            d = self.ex_dir.text().strip()
            if not d:
                return []
        fmt = fmt or self.ex_format.currentData() or "tif"
        outs, n_img = [], 0
        try:
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
            os.makedirs(d, exist_ok=True)
            for g, ctx in self.ctxs.items():
                if groups is not None and g not in groups:
                    continue
                mine = [(r, t, s_) for r, t, s_ in self.results
                        if t.get("group", self.group) == g and not t.get("rejected")]
                out, files = CF.export_crowns(ctx, [r for r, _t, _s in mine], d, fmt=fmt, frames=self.frames,
                                              saved={r.target_fp: s_ for r, _t, s_ in mine})
                outs.append(out)
                n_img += len(files) - 1
        except Exception as e:
            logging.exception("[canopy_finder] export failed")
            if not quiet:
                QtWidgets.QMessageBox.warning(self, "Export", f"Export failed: {e}")
            return outs
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        if not quiet:
            QtWidgets.QMessageBox.information(
                self, "Export", f"{len(outs)} crown(s): {n_img} aligned crop(s) + metadata CSV in\n"
                                + "\n".join(outs))
        return outs

    def open_browser(self, focus_fp=None):
        if self.ctx is None:
            return
        from .canopy_browser import CanopyBrowser
        if self.browser is None:
            self.browser = CanopyBrowser(self)
        self.browser.set_entries(self.ctxs or {self.ctx.group: self.ctx}, self.results, group=self.group)
        self.browser.show(); self.browser.raise_(); self.browser.activateWindow()
        if focus_fp:
            self.browser.focus_file(focus_fp)

    def closeEvent(self, ev):
        self.stop()
        if self.scan_worker is not None:
            self.scan_worker.cancel()
            self.scan_worker.wait(3000)
        if self.worker is not None:
            self.worker.wait(3000)
        if self.overlay_worker is not None:
            self.overlay_worker.wait(5000)
        if self.stitch_worker is not None:
            self.stitch_worker.cancel()
            self.stitch_worker.wait(5000)
        self._clear_temp_items()
        self.clear_overlays()
        super().closeEvent(ev)


def show_in_grid(pt, fp, points, ref, _tries=0):
    """Zoom the grid viewer showing `fp` onto the crown, loading its root first."""
    v = live_viewer_for(pt, fp)
    if v is not None and getattr(v, "_image", None) is not None:
        zoom_viewer_to(pt, v, points, ref)
        return
    if _tries == 0:
        try:
            rn = pt.get_root_by_filepath(fp)
            rid = (getattr(pt, "root_id_mapping", {}) or {}).get(rn)
            if rid is not None:
                pt.go_to_root_id(int(rid))
            elif rn in (pt.multispectral_root_names or []):
                pt._jump_to_index(pt.multispectral_root_names.index(rn))
        except Exception:
            logging.debug("[canopy_finder] navigation failed", exc_info=True)
    if _tries < 60:     # the root loads asynchronously: look again for up to ~15 s
        QtCore.QTimer.singleShot(250, lambda: show_in_grid(pt, fp, points, ref, _tries + 1))
