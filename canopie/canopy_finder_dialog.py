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
import functools
import json
import logging
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from . import canopy_finder as CF
from . import own_window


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
    "no_georef": "not georeferenced", "error": "error", "gone": "tree gone (Claude)",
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


def qimage_from_u8(a, channels=3):
    """A QImage that OWNS its pixels, from an (h, w) or (h, w, bands) array:
    RGB888 (channels=3: one or two bands are shown as grey, bands past the
    third are dropped) or RGBA8888 (channels=4: the array must have four).

    Qt reads w * h * channels bytes from the buffer it is handed and cannot
    check it: over a shorter one it reads past the end and takes the program
    down (access violation in QImage::copy, 2026-12-19: the canopy browser
    made a tile from an array with NO band -- an RGB orthomosaic asked for
    bands 54, 34, 18 of the 284-band scene the crown came from). The array is
    brought to exactly that size here, or the call fails with an error the
    caller can show."""
    a = np.asarray(a)
    if a.ndim == 2:
        a = a[:, :, None]
    if a.ndim != 3:
        raise ValueError(f"an image is (rows, columns[, bands]); got an array of shape {a.shape}")
    h, w, c = a.shape
    if c == 0:
        raise ValueError("the image has no band to show")
    if channels == 4:
        if c != 4:
            raise ValueError(f"an RGBA picture needs 4 bands; got {c}")
    elif channels == 3:
        a = a[:, :, :3] if c >= 3 else np.repeat(a[:, :, :1], 3, axis=2)
    else:
        raise ValueError("channels is 3 (RGB) or 4 (RGBA)")
    if a.dtype != np.uint8:
        a = np.clip(np.nan_to_num(a.astype(np.float32)), 0, 255).astype(np.uint8)
    a = np.ascontiguousarray(a)
    if h == 0 or w == 0:
        return QtGui.QImage()
    if a.nbytes != h * w * channels:                       # cannot happen; never let Qt find out
        raise ValueError(f"picture buffer of {a.nbytes} bytes for {w} x {h} x {channels}")
    fmt = QtGui.QImage.Format_RGBA8888 if channels == 4 else QtGui.QImage.Format_RGB888
    return QtGui.QImage(a.data, w, h, channels * w, fmt).copy()


def dsm_key(project_folder):
    """Where the DSM section of the window is kept for a project (QSettings)."""
    pf = project_folder or "_no_project"
    return "canopy_finder/dsm/" + os.path.normcase(os.path.abspath(pf)).replace("\\", "/")


def saved_dsm(project_folder):
    """The DSM section as it was last left for a project, for others that lay raw
    frames on the ground (viewer_layers_dialog): the cfg of dsm_geometry.
    frame_shift_cfg / overlay_on, and "ortho". {} when no DSM was chosen."""
    s, k = QtCore.QSettings(*SETTINGS_ID), dsm_key(project_folder)
    path = str(s.value(k + "/path", "") or "").strip()
    if not path:
        return {}
    return {"dsm": path, "ortho": str(s.value(k + "/ortho", "") or "").strip(),
            "dsm_z_offset": float(s.value(k + "/z_offset", 0.0) or 0.0),
            "dsm_surface_offset": float(s.value(k + "/canopy", 0.0) or 0.0),
            "frame_align": str(s.value(k + "/frame_align", "true")).lower() != "false"}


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


def ax_for(pt, fp, ext_project=None, external=False):
    """The .ax of a target: the current project's lookup, or the other
    project's <folder>/<stem>.ax, or -- an image of a plain folder (`external`
    with no project) -- only a .ax lying next to the image.

    The current project's lookup goes by the file NAME (<project>/<stem>.ax):
    asked for an image of another flight's folder it handed back the crop and
    rotation of the project's own DJI_0101.JPG."""
    import json
    stem = os.path.splitext(os.path.basename(fp))[0] + ".ax"
    if ext_project or external:
        p = os.path.join(ext_project or os.path.dirname(os.path.abspath(fp)), stem)
        try:
            return json.load(open(p, encoding="utf-8")) if os.path.isfile(p) else {}
        except Exception:
            return {}
    try:
        return pt._load_ax_mods(fp) or {}
    except Exception:
        return {}


# ════════════════════════════════════════════════════════════════════════
# A window of an image drawn as the grid draws that image
# ════════════════════════════════════════════════════════════════════════
#: a window at least this many pixels across says enough about its image to
#: be stretched by itself (a Phase One crown, an orthomosaic crown); a smaller
#: one -- 30 px of a 1 m scene -- is stretched by a wider piece of the image
STRETCH_MIN_PX = 512
#: that piece: this many pixels across around the crown, or the whole image
#: when it is no larger; read reduced to ~512 px where the file allows it
STRETCH_REGION_PX = 2048
#: a larger image is read whole for its stretch -- as the grid takes it from
#: the whole picture -- when the file gives it reduced at little cost: about
#: this many pixels across ...
STRETCH_WHOLE_PX = 1024
#: ... from an overview level no larger than this (a JPEG is decoded at 1/8)
STRETCH_WHOLE_MAX_PX = 4096


def viewer_band_limits(pt, fp):
    """{file band: (lo, hi)}: the limits the grid viewer showing `fp` maps its
    bands with right now (ProjectTab keeps them with the picture it drew,
    viewer._preview_stretch_bounds). None when the image is not on screen or
    what it shows cannot be told band by band."""
    v = live_viewer_for(pt, fp)
    if v is None:
        return None
    b = getattr(v, "_preview_stretch_bounds", None)
    img = getattr(getattr(v, "image_data", None), "image", None)
    if not isinstance(b, dict) or img is None or b.get("img_id") != id(img):
        return None
    pos = b.get("positions")
    m = pt._display_band_map(v) if hasattr(pt, "_display_band_map") else None
    if not pos or m is None:
        return None
    lo = np.asarray(b.get("lo"), np.float64).ravel()
    hi = np.asarray(b.get("hi"), np.float64).ravel()
    if lo.size == 1:
        lo = np.repeat(lo, len(pos))
    if hi.size == 1:
        hi = np.repeat(hi, len(pos))
    if lo.size != len(pos) or hi.size != len(pos):
        return None
    out = {}
    for p, l, h in zip(pos, lo, hi):
        if 0 <= int(p) < len(m) and m[int(p)][0] == "file" and np.isfinite(l) and np.isfinite(h):
            out[int(m[int(p)][1])] = (float(l), float(h))
    return out or None


def _viewer_display_bands(pt, fp):
    """The FILE bands the viewer showing `fp` draws, red first (one band for a
    single-band display). None when the image is not on screen, or when what
    it shows is not file bands (band math, a classification)."""
    v = live_viewer_for(pt, fp)
    if v is None:
        return None
    b = getattr(v, "_preview_stretch_bounds", None)
    idata = getattr(v, "image_data", None)
    img = getattr(idata, "image", None)
    if not isinstance(b, dict) or img is None or b.get("img_id") != id(img):
        return None
    pos = b.get("positions")
    m = pt._display_band_map(v) if hasattr(pt, "_display_band_map") else None
    if not pos or not m:
        return None
    out = []
    for q in pos:
        if not 0 <= int(q) < len(m) or m[int(q)][0] != "file":
            return None
        out.append(int(m[int(q)][1]))
    mode = str(getattr(getattr(v, "stretch_params", None), "display_mode", None) or "auto").lower()
    if len(out) == 3 and mode != "rgb" \
            and str(getattr(idata, "channel_order", "bgr") or "bgr").lower() == "bgr":
        # an automatic display is the array's first three channels as they are
        # stored: blue first for an image OpenCV read (the viewer swaps them
        # when it makes its picture)
        out.reverse()
    return out


def _own_ax(pt, fp, ax):
    """The .ax to take the LOOK of `fp` from (its stretch, its display bands).
    For an image of the current project, the file as it is now: `ax` is the
    copy a search made when it started, and a stretch changed in the grid
    since then was not in it -- the tile went back to the old one when the
    browser came to the front. For any other image, `ax`."""
    try:
        if pt.get_root_by_filepath(fp):
            now = pt._get_cached_ax(fp)
            if isinstance(now, dict):
                return now
    except Exception:
        pass
    return ax or {}


_PREVIEW_LOADED = {}


def _loads_as_preview(fp):
    """Does the grid show `fp` as a preview of a few chosen bands (a remote
    file, a raster too large to load whole) rather than loaded whole? Only a
    preview takes the display bands saved for the file or chosen in the View
    menu; a raster loaded whole is shown with its first three. True when that
    cannot be told."""
    low = str(fp).lower()
    if low.endswith(".cogref"):
        return True
    if not low.endswith((".tif", ".tiff")):
        return False
    key = (_norm(fp), CF._mtime(fp))
    if key not in _PREVIEW_LOADED:
        ok = True
        try:
            if os.path.isfile(fp):
                from .raster_reader import probe
                from .project_tab import _wants_preview
                prof = probe(fp)
                ok = bool(prof is not None and prof.is_windowable and _wants_preview(prof))
        except Exception:
            logging.debug("[canopy_finder] how %s is loaded not told", fp, exc_info=True)
        if len(_PREVIEW_LOADED) > 4096:
            _PREVIEW_LOADED.clear()
        _PREVIEW_LOADED[key] = ok
    return _PREVIEW_LOADED[key]


def display_bands(pt, fp, ax=None, n_bands=None):
    """The FILE bands (0-based) the grid shows `fp` with -- three, red first,
    or one for a single-band display:

      * the image is on screen: the bands its viewer draws;
      * otherwise the bands a viewer opening it would load and show: those of
        its stretch (grid_stretch: an RGB composite or a single band named by
        file band), else its saved display bands, else the first three.

    A tile of the canopy browser is drawn with these. It used the bands the
    SOURCE image is shown with (the bands the search matches on): a 284-band
    scene found from an RGB orthomosaic was drawn with its bands 1-3 (~390 nm,
    grey noise) while the grid showed it with the bands chosen for it."""
    try:
        n = int(n_bands) if n_bands else int(CF.file_band_count(fp) or 0)
    except Exception:
        n = 0
    if n <= 0:
        return [0]

    def usable(bb, want=None):
        try:
            bb = [int(x) for x in bb]
        except (TypeError, ValueError):
            return None                       # a derived band (its name), or none
        if not bb or any(x < 0 or x >= n for x in bb) or (want and len(bb) != want):
            return None
        return bb[:3] if len(bb) >= 3 else bb[:1]
    try:
        bb = usable(_viewer_display_bands(pt, fp) or [])
        if bb:
            return bb
    except Exception:
        logging.debug("[canopy_finder] the viewer's bands not read for %s", fp, exc_info=True)
    try:
        sp = grid_stretch(pt, fp, ax)
        refs = getattr(sp, "band_refs", None) or {}
        mode = str(getattr(sp, "display_mode", None) or "auto").lower()
        bb = None
        if mode == "rgb":
            bb = usable([refs.get("r_band"), refs.get("g_band"), refs.get("b_band")], 3)
        elif mode == "single":
            bb = usable([refs.get("display_band")], 1)
        if bb:
            return bb
    except Exception:
        logging.debug("[canopy_finder] the stretch's bands not read for %s", fp, exc_info=True)
    if not _loads_as_preview(fp):
        # loaded whole: shown with its first three bands, whatever bands are
        # saved or chosen for the rasters shown as a preview
        return list(range(3)) if n >= 3 else [0]
    own = _own_ax(pt, fp, ax)
    bb = match_bands(own, n)
    if not own.get("display_bands") and n > 3:
        # the bands chosen for the session (View menu) for a raster without its own
        bb = usable(getattr(pt, "_display_bands", None) or []) or bb
    return bb[:3] if len(bb) >= 3 else bb[:1]


def display_look(pt, fp, ax=None, n_bands=None):
    """(bands, stretch): what decides how the grid draws `fp` -- display_bands
    and the stretch's statistic, the same whether the image is on screen or
    not. A picture drawn for one look is kept only while the look is the same."""
    bands = tuple(display_bands(pt, fp, ax, n_bands))
    sp = grid_stretch(pt, fp, ax)
    if sp is None:
        return bands, None

    def vals(v):
        try:
            return None if v is None else tuple(round(float(x), 9) for x in np.ravel(v))
        except (TypeError, ValueError):
            return repr(v)
    g = lambda k, d=None: getattr(sp, k, d)
    return bands, (str(g("mode") or "percentile").lower(), vals(g("low_p")), vals(g("high_p")),
                   vals(g("k_sigma")), vals(g("min_val")), vals(g("max_val")),
                   bool(g("per_channel", True)), bool(g("clip", True)),
                   vals(g("band_mins")), vals(g("band_maxs")))


def grid_stretch(pt, fp, ax=None):
    """The stretch the grid shows `fp` with: its viewer's when it is on screen,
    else what a viewer opening it would get -- the file's own (.ax), its
    root's, the project's. None: the default (percentiles 0.5 - 99.5)."""
    v = live_viewer_for(pt, fp)
    sp = getattr(v, "stretch_params", None) if v is not None else None
    if sp is not None:
        return sp
    try:
        own = _own_ax(pt, fp, ax)
        st = own.get("viewer_stretch") or own.get("stretch")
        if not st and ax is None and hasattr(pt, "_get_cached_ax"):
            full = pt._get_cached_ax(fp) or {}
            st = full.get("viewer_stretch") or full.get("stretch")
        if st:
            sp = pt._stretch_from_dict(st)
    except Exception:
        sp = None
    if sp is None:
        try:
            rn = pt.get_root_by_filepath(fp)
            if rn:
                pt._ensure_cached_stretch_defaults()
                sp = pt._shared_stretch_for((pt._root_stretch_map or {}).get(rn), fp)
        except Exception:
            sp = None
    if sp is None:
        try:
            sp = pt._shared_stretch_for(getattr(pt, "_project_default_stretch", None), fp)
        except Exception:
            sp = None
    return sp


def _grid_picture(pt, fp, bands):
    """File bands `bands` of the picture ProjectTab keeps of `fp` -- the array
    a viewer showing the image draws, kept for the roots already visited --
    in its own dtype. None when it holds none, or not these bands."""
    get = getattr(pt, "_get_cached_imgdata", None)
    if get is None or not hasattr(pt, "_display_band_map"):
        return None
    idata = get(fp)
    img = getattr(idata, "image", None)
    if img is None or getattr(img, "ndim", 0) not in (2, 3):
        return None
    from types import SimpleNamespace
    m = pt._display_band_map(SimpleNamespace(image_data=idata))
    if not m:
        return None
    pos = []
    for b in bands:
        hit = [i for i, (kind, ref) in enumerate(m) if kind == "file" and ref == b]
        if not hit:
            return None
        pos.append(hit[0])
    a = img if img.ndim == 3 else img[:, :, None]
    if max(pos) >= a.shape[2]:
        return None
    return np.ascontiguousarray(a[:, :, pos])


def _whole_image_factor(frames, fp, ax, W, H):
    """The reduction to read the WHOLE of a large image at for its stretch, or
    None when that is not cheap: the file is read through its .ax by window
    at full resolution, or it has no overview level small enough."""
    if frames.mode(fp, ax) != "raw":
        return None
    factor = max(W, H) / float(STRETCH_WHOLE_PX)
    rd = CF._reader(fp)
    if rd is None:
        # decoded whole whatever is asked of it (a JPEG at 1/8, kept: the
        # search and the tile have decoded it already)
        return factor
    try:
        iw = rd.level_shape(0)[1]
        best = None
        for L in range(1, int(getattr(rd.profile, "n_levels", 1) or 1)):
            lh, lw = rd.level_shape(L)[:2]
            if iw / float(lw) <= factor * 1.01:      # the level read_raw_window takes
                best = (lw, lh)
            else:
                break
    except Exception:
        return None
    if best is None or max(best) > STRETCH_WHOLE_MAX_PX:
        return None
    return factor


def _whole_image(frames, fp, ax, bands):
    """A large image whole, reduced (see STRETCH_WHOLE_PX), float32 with NaN
    where there is no data; None when it is small (_stretch_region reads it)
    or not cheap to read whole."""
    wh = frames.size(fp, ax)
    if not wh:
        return None
    W, H = int(wh[0]), int(wh[1])
    if max(W, H) <= STRETCH_REGION_PX:
        return None
    factor = _whole_image_factor(frames, fp, ax, W, H)
    if factor is None:
        return None
    arr, v, _f, _o = frames.read(fp, ax, 0, 0, W, H, bands, factor=factor, zero_is_nodata=False)
    a = np.array(arr, dtype=np.float32)
    a[~v] = np.nan
    return a


def _limits_blue_first(pt, fp, sp):
    """Are the per-band limits of `sp` (band_mins / band_maxs) in blue, green,
    red order? They are kept in the order of the array the grid stretches:
    for an image OpenCV read and shown as it is -- no bands chosen -- blue
    first, while a tile's bands are red first."""
    if sp is None or not getattr(sp, "band_mins", None) or not getattr(sp, "band_maxs", None):
        return False
    if str(getattr(sp, "display_mode", None) or "auto").lower() in ("rgb", "single"):
        return False
    try:
        order = getattr(pt._get_cached_imgdata(fp), "channel_order", None)
        if order:
            return str(order).lower() == "bgr"
    except Exception:
        pass
    return not str(fp).lower().endswith((".tif", ".tiff", ".cogref"))


def _engine_limits(pt, sample, sp, nodata_values, blue_first=False):
    """(lo, hi), one per channel of `sample` (h, w, 1 or 3), as the grid's own
    stretch engine takes them from an image (ProjectTab._compute_stretched_
    preview: percentiles, mean +/- k sigma, a fixed or per-band range, a 0/1
    band). None when the engine is not there or gives no usable limits.
    `blue_first`: the stretch's per-band limits are blue first (see
    _limits_blue_first) while `sample` is red first."""
    engine = getattr(pt, "_compute_stretched_preview", None)
    n = int(sample.shape[2])
    if engine is None or n not in (1, 3):
        return None
    import copy
    q = copy.copy(sp) if sp is not None else pt._stretch_from_dict({})
    if q is None:
        return None
    q.band_refs = None
    if n == 3:
        q.display_mode, q.r_band, q.g_band, q.b_band = "rgb", 0, 1, 2
        if blue_first:
            for k in ("band_mins", "band_maxs"):
                lim = getattr(q, k, None)
                if lim is not None and len(lim) == 3:
                    setattr(q, k, [float(x) for x in lim][::-1])
    else:
        q.display_mode, q.display_band = "single", 0
    out = {}
    engine(sample, q, bounds_out=out, nodata_values=nodata_values, bounds_only=True)
    if "lo" not in out or "hi" not in out:
        return None
    lo = np.asarray(out["lo"], np.float64).ravel()
    hi = np.asarray(out["hi"], np.float64).ravel()
    if lo.size == 1:
        lo = np.repeat(lo, n)
    if hi.size == 1:
        hi = np.repeat(hi, n)
    if lo.size != n or hi.size != n or not (np.isfinite(lo).all() and np.isfinite(hi).all()):
        return None
    return [float(x) for x in lo], [float(x) for x in hi]


def _stretch_region(frames, fp, ax, bands, centre):
    """The piece of the image a small window is stretched by (see
    STRETCH_REGION_PX), float32 with NaN where there is no data."""
    wh = frames.size(fp, ax)
    if not wh:
        return None
    W, H = int(wh[0]), int(wh[1])
    S = STRETCH_REGION_PX
    if max(W, H) <= S:
        x0, y0, x1, y1 = 0, 0, W, H
    elif centre is None:
        return None
    else:
        x0 = int(min(max(0.0, centre[0] - S / 2.0), max(0, W - S)))
        y0 = int(min(max(0.0, centre[1] - S / 2.0), max(0, H - S)))
        x1, y1 = min(W, x0 + S), min(H, y0 + S)
    if x1 <= x0 or y1 <= y0:
        return None
    factor = max(x1 - x0, y1 - y0) / 512.0
    arr, v, _f, _o = frames.read(fp, ax, x0, y0, x1, y1, bands, factor=factor if factor > 1.5 else 1.0,
                                 zero_is_nodata=False)
    a = np.array(arr, dtype=np.float32)
    a[~v] = np.nan
    return a


def display_limits(pt, frames, fp, ax, bands, tile=None, centre=None):
    """(lo, hi), one value per band of `bands` (file bands): the limits the
    grid draws these bands of `fp` with, so a window cut from the image looks
    like the image.

      * the image is on screen: its viewer's own limits (viewer_band_limits);
      * otherwise what the grid's stretch engine (_engine_limits) makes of the
        stretch the grid would show it with (grid_stretch), over the picture
        ProjectTab keeps of the image when its root was shown before, else
        over the whole image read reduced, else -- a large file with no
        overview to read it from -- over `tile` = (array, valid) when that is
        large enough to speak for the image, or a wider piece around `centre`.

    None when nothing can be said (the caller stretches the window by itself)."""
    return display_limits_solve(display_limits_plan(pt, fp, ax, bands, centre), pt, frames, tile)


def display_limits_plan(pt, fp, ax, bands, centre=None):
    """The half of display_limits that asks the viewers and the project's
    state: for the interface's thread, and it reads no pixels of the file."""
    bands = [int(b) for b in bands]
    plan = {"fp": fp, "ax": ax, "bands": bands, "centre": centre, "limits": None}
    if not bands:
        return plan
    try:
        live = viewer_band_limits(pt, fp)
    except Exception:
        logging.debug("[canopy_finder] viewer limits not read for %s", fp, exc_info=True)
        live = None
    if live and all(b in live for b in bands):
        plan["limits"] = [live[b][0] for b in bands], [live[b][1] for b in bands]
        return plan
    sp = grid_stretch(pt, fp, ax)
    try:
        nod = list(pt._stretch_nodata_values(fp, ax) or [])
    except Exception:
        nod = []
    try:
        kept = _grid_picture(pt, fp, bands)
    except Exception:
        logging.debug("[canopy_finder] kept picture of %s not read for its stretch", fp, exc_info=True)
        kept = None
    plan.update(sp=sp, nodata=nod, kept=kept, blue_first=_limits_blue_first(pt, fp, sp))
    return plan


def display_limits_solve(plan, pt, frames, tile=None):
    """The half of display_limits that may read the image: for any thread."""
    fp, ax, bands, centre = plan["fp"], plan["ax"], plan["bands"], plan["centre"]
    if plan["limits"] is not None or not bands:
        return plan["limits"]
    from . import stretch_stats as SS
    sp, nod = plan["sp"], plan["nodata"]

    def masked(arr, valid):
        a = np.array(arr, dtype=np.float32)
        if a.ndim == 2:
            a = a[:, :, None]
        a[~np.asarray(valid, bool)] = np.nan
        return a
    # the image as the grid has it, or would read it: the whole picture
    sample = plan["kept"]
    if sample is None:
        try:
            sample = _whole_image(frames, fp, ax, bands)
        except Exception:
            logging.debug("[canopy_finder] whole image of %s not read for its stretch", fp, exc_info=True)
    if sample is None and tile is not None and np.ndim(tile[0]) == 3 \
            and min(np.shape(tile[0])[:2]) >= STRETCH_MIN_PX:
        sample = masked(*tile)
    if sample is None:
        try:
            sample = _stretch_region(frames, fp, ax, bands, centre)
        except Exception:
            logging.debug("[canopy_finder] no wider piece of %s read for its stretch", fp, exc_info=True)
    if sample is None and tile is not None:
        sample = masked(*tile)
    if sample is None or sample.ndim != 3 or sample.shape[2] != len(bands):
        return None
    try:
        lim = _engine_limits(pt, sample, sp, nod, blue_first=plan["blue_first"])
        if lim is not None:
            return lim
    except Exception:
        logging.debug("[canopy_finder] the grid's stretch engine gave no limits for %s", fp, exc_info=True)
    # without the engine (no project tab): the statistic itself
    mode = str(getattr(sp, "mode", None) or "percentile").lower()
    if mode not in ("percentile", "stddev", "std"):
        lo, hi = getattr(sp, "min_val", None), getattr(sp, "max_val", None)
        if lo is not None and hi is not None and float(hi) > float(lo):
            return [float(lo)] * len(bands), [float(hi)] * len(bands)
        mode = "minmax"
    lo, hi = SS.channel_bounds(sample, mode, float(getattr(sp, "low_p", 0.5)), float(getattr(sp, "high_p", 99.5)),
                               float(getattr(sp, "k_sigma", 1.0)), nodata_values=nod)
    lo = np.atleast_1d(np.asarray(lo, np.float64))
    hi = np.atleast_1d(np.asarray(hi, np.float64))
    if lo.size != len(bands) or hi.size != len(bands):
        return None
    return [float(x) for x in lo], [float(x) for x in hi]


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
    return zoom_viewer_to_rect(pt, viewer, poly.boundingRect())


def zoom_viewer_to_rect(pt, viewer, rect):
    """Fit `viewer` to a scene rectangle (a point: zoomed in around it)."""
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
    size = getattr(v, "_size_editor", None)
    if size is not None and size.anchor in gone:
        v.stop_size_editing()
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


#: keys of a polygon record that ARE its outline (or say whose it is): a
#: replaced crown takes these from the new outline, everything else from the old
_OUTLINE_KEYS = frozenset({"points", "coordinates", "coord_space", "image_ref_size", "name", "root", "type",
                           "last_modified", "annotator_patches"})


def backup_replaced(pt, key, group, old):
    """The sidecar of a crown about to be replaced, added to the day's zip of
    its image: polygons/.reproject_backup/<date>_<image>.found.zip. The first
    state of the day is the one kept (a crown replaced twice keeps the outline
    it had before the first). Returns the zip, None with nothing to back up.

    It was one zip per replaced crown through the re-projection backup, which
    keeps the newest five zips of an image: a search replacing thirty crowns
    of an orthomosaic wrote thirty and deleted twenty-five of them at once,
    and with them the image's real crop / rotate backups."""
    import zipfile
    from . import polygon_lod
    pf = getattr(pt, "project_folder", None)
    if not pf:
        return None
    pdir = os.path.join(pf, "polygons")
    base = os.path.splitext(os.path.basename(key))[0]
    src = getattr(old, "source_path", None) or os.path.join(pdir, f"{group}_{base}_polygons.json")
    if not os.path.isfile(src):
        return None
    bdir = os.path.join(pdir, ".reproject_backup")
    os.makedirs(bdir, exist_ok=True)
    out = os.path.join(bdir, f"{time.strftime('%Y%m%d')}_{base}.found.zip")
    name = os.path.basename(src)
    with zipfile.ZipFile(out, "a", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        if name not in z.namelist():
            text = polygon_lod.cached_text(src)
            if text is not None:
                z.writestr(name, text.encode("utf-8"))
            else:
                z.write(src, name)
    return out


def _carry_over(old, rec):
    """`rec` (a new outline) with what the crown it replaces had beyond its
    outline: its properties, the Annotator's painted patches (re-expressed in
    the new record's basis: they are areas of the image, not of the outline),
    its mask flag. Only `properties` was kept: replacing a crown threw its
    flush / leaf-age patches away."""
    import copy
    from . import polygon_bulk as PB
    try:
        full = dict(old.items())            # a lazy record pages its file in
    except Exception:
        return rec
    for k, v in full.items():
        if k in PB._TRANSIENT_KEYS or k in _OUTLINE_KEYS or v is None:
            continue
        rec[k] = copy.deepcopy(v)
    patches = full.get("annotator_patches")
    if patches:
        try:
            dst = (float(rec["image_ref_size"]["w"]), float(rec["image_ref_size"]["h"]))
            src = PB.record_basis_wh(full, dst) or dst
            rec["annotator_patches"] = PB._scale_patches(patches, dst[0] / float(src[0]),
                                                         dst[1] / float(src[1]), dst)
        except Exception:
            logging.exception("[canopy_finder] the patches of a replaced crown were not carried over")
            rec["annotator_patches"] = copy.deepcopy(patches)
    return rec


def save_found_record(pt, group, fp, points, ref, shape_type="polygon", replace=False, properties=None):
    """Write a found crown as `group` on image `fp`. Returns "saved",
    "replaced" or "exists" (kept, replace not asked). `properties`: set on the
    record beside those it has."""
    key, old = existing_record(pt, group, fp)
    if old is not None and not replace:
        return "exists"
    if old is not None:
        # zip backup of the sidecar being replaced (polygons/.reproject_backup)
        try:
            backup_replaced(pt, key, group, old)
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
        rec = _carry_over(old, rec)
    if properties:
        rec["properties"] = {**(rec.get("properties") or {}), **properties}
    rec["found_by"] = "Find canopy"            # not drawn by the user: Annotate crowns follows a tree from one that is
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
    old.get("points")                   # a lazy record reads its file BEFORE the edit, not over it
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


def highlight_saved(pt, pairs, _tries=0):
    """Select the crowns pairs = [(image, group)] in the viewers showing them
    (the crowns just saved; every crown of a search: CanopyFinderDialog.
    highlight_crowns). A saved crown is drawn like every other one: once its
    dashed outline was replaced by the saved polygon it could no longer be
    told from the 2,000 crowns around it (a replaced crown is also a NEW item,
    so a selection made before the save was lost with the old one). Selected,
    it keeps the viewer's highlight and its row in the Polygon Manager.

    The viewers redraw a moment after a save: a crown not drawn yet is looked
    for, for up to ~3 s. Whatever else was selected in those viewers is
    deselected ONCE, at the call: the later looks only add the crowns that
    have appeared (they deselected the ones already found, and would have
    taken back a selection the user made meanwhile)."""
    left, by_viewer = [], {}
    for fp, group in pairs or []:
        v = live_viewer_for(pt, fp)
        if v is not None:
            by_viewer.setdefault(id(v), (v, []))[1].append((fp, group))
    for v, items in by_viewer.values():
        names = {g for _fp, g in items}
        try:
            polys = list(v.get_all_polygons())
        except Exception:
            continue
        hits = [it for it in polys if (getattr(it, "name", "") or "") in names]
        shown = {getattr(it, "name", "") for it in hits}
        left += [(fp, g) for fp, g in items if g not in shown]
        if not hits and _tries:
            continue
        try:
            import contextlib
            bulk = v.bulk_selection() if hasattr(v, "bulk_selection") else contextlib.nullcontext()
            with bulk:
                keep = set(map(id, hits))
                for it in polys:
                    if not _tries and id(it) not in keep and it.isSelected():
                        it.setSelected(False)
                for it in hits:
                    if hasattr(v, "select_polygon_item"):
                        v.select_polygon_item(it, True)
                    else:
                        it.setSelected(True)
            v.viewport().update()
        except Exception:
            logging.debug("[canopy_finder] highlighting a saved crown failed", exc_info=True)
    if left and _tries < 30:
        QtCore.QTimer.singleShot(100, lambda: highlight_saved(pt, left, _tries + 1))


def refresh_after_save(pt, fps, pairs=None):
    """After found crowns were saved on the images `fps`: files written, the
    viewers redrawn, and the crowns saved -- pairs = [(image, group)] -- left
    selected in them (highlight_saved)."""
    try:
        pt._flush_dirty_polygons()
    except Exception:
        logging.debug("[canopy_finder] flush failed", exc_info=True)
    try:
        # off the GUI thread: with 7,728 crowns the rewrite held the window for
        # 0.6 s at every save
        pt._write_polygon_overview(background=True)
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
    if pairs:
        QtCore.QTimer.singleShot(0, lambda: highlight_saved(pt, list(pairs)))
    # a crown saved is a crown found: the marks of the Find canopy window follow
    dlg = getattr(pt, "_canopy_finder_dialog", None)
    if dlg is not None and hasattr(dlg, "refresh_marks"):
        try:
            dlg.refresh_marks()
        except Exception:
            logging.debug("[canopy_finder] marks not refreshed", exc_info=True)


# ════════════════════════════════════════════════════════════════════════
# The project's other crowns (the neighbour fallback)
# ════════════════════════════════════════════════════════════════════════
class ProjectNeighbours:
    """The project's crowns outlined on the source image AND on a target, for
    the neighbour fallback (CanopyFindWorker._neighbour_pass): called from the
    worker's threads as neighbours(fp, group) -> the CF.NEIGHBOUR_MAX crowns
    nearest `group` on the source, as [{"group", "src", "dst", "weight"}].

    Built on the GUI thread WITHOUT reading a file. It used to read every
    crown of the source image and of every image to search there, before the
    search started: 5,200 sidecars for a 1,600-crown scene and three targets
    -- Find froze the window for 4 s on a warm disk, far longer on a cold one
    -- and all of them were then fitted (see CF.NEIGHBOUR_MAX). A crown still
    on disk is now only pointed at (its sidecar, its place from the overview
    ring); the few nearest the crown asked for are read where they are needed,
    off the GUI thread, straight from their files: the project's records are
    not touched from there."""

    def __init__(self, pt, sfp, target_fps, k=None):
        from . import polygon_lod
        self._lod = polygon_lod
        self.k = int(k or CF.NEIGHBOUR_MAX)
        self._lock = threading.Lock()
        self._read = {}                  # sidecar path -> plain record, or None
        allp = getattr(pt, "all_polygons", {}) or {}
        self.src = {}                    # group -> (cx, cy, w, h, ref)
        for g in list(allp):
            _k, r = existing_record(pt, g, sfp)
            e = self._entry(r)
            if e is not None:
                self.src[g] = e
        self.dst = {}                    # _norm(target) -> {group: ref}
        for fp in target_fps:
            key = _norm(fp)
            if key in self.dst:
                continue
            found = {}
            for g in self.src:
                gmap = allp.get(g) or {}
                rec = gmap.get(fp)
                if rec is None:
                    rec = next((v for kk, v in gmap.items() if _norm(kk) == key), None)
                e = self._entry(rec)
                if e is not None:
                    found[g] = e[4]
            self.dst[key] = found

    def _entry(self, rec):
        """(cx, cy, w, h, ref) of a polygon record, without IO: its centre in
        record units, its image_ref_size, and `ref` -- the plain record when it
        is in memory, else (sidecar path, pinned fields)."""
        if not isinstance(rec, dict):
            return None
        lazy = isinstance(rec, self._lod.LazyPolygonRecord) and not rec.is_materialised
        if str(dict.get(rec, "type") or "polygon").lower() != "polygon":
            return None
        if lazy:
            if int(dict.get(rec, "full_point_count") or 0) < 3:
                return None
            pts = dict.get(rec, "display_points") or []
            ref = (rec.source_path, {k: dict.get(rec, k) for k in rec.pinned if dict.get(rec, k) is not None})
        else:
            if dict.get(rec, "is_mask_polygon", False):
                return None
            pts = rec.get("points")
            if pts is None or len(pts) < 3:
                return None
            ref = _plain_record(rec)
        try:
            a = np.asarray(pts, np.float64).reshape(-1, 2)
            cx, cy = a.mean(axis=0) if len(a) else (0.0, 0.0)
        except (TypeError, ValueError):
            return None
        rs = dict.get(rec, "image_ref_size") or {}
        w = float(rs.get("w") or 0) if isinstance(rs, dict) else 0.0
        h = float(rs.get("h") or 0) if isinstance(rs, dict) else 0.0
        return float(cx), float(cy), w, h, ref

    def _load(self, ref):
        """The plain record behind `ref`, or None (unreadable, a mask, a point)."""
        if isinstance(ref, dict):
            return ref
        path, pinned = ref
        with self._lock:
            if path in self._read:
                return self._read[path]
        d = self._lod.read_sidecar(path)
        out = None
        if isinstance(d, dict) and not d.get("is_mask_polygon") \
                and str(d.get("type") or "polygon").lower() == "polygon" and len(d.get("points") or []) >= 3:
            d = dict(d, **pinned)
            out = {k: d.get(k) for k in ("points", "coord_space", "image_ref_size", "type", "name")
                   if d.get(k) is not None}
        with self._lock:
            self._read[path] = out
        return out

    def __call__(self, fp, group=None):
        there = self.dst.get(_norm(fp)) or {}
        me = self.src.get(group)
        if me is None or not there:
            return []
        cx, cy, w, h, _ref = me

        def dist(e):
            # centres compared as fractions of the image when the records say
            # their basis (crowns of one image may be stored in different ones)
            if w and h and e[2] and e[3]:
                return math.hypot((e[0] / e[2] - cx / w) * w, (e[1] / e[3] - cy / h) * h)
            return math.hypot(e[0] - cx, e[1] - cy)
        near = sorted((g for g in there if g != group and g in self.src),
                      key=lambda g: (dist(self.src[g]), str(g)))
        out = []
        for g in near:
            if len(out) >= self.k:
                break
            a, b = self._load(self.src[g][4]), self._load(there[g])
            if a is not None and b is not None:
                out.append({"group": g, "src": a, "dst": b, "weight": 1.0})
        return out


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
        # known (cache, file unchanged): a plain TIFF. Not taken from the cache
        # for a remote file: its pointer never changes, and what was stored
        # for it may be a read that failed.
        if not str(fp).lower().endswith(".cogref") and M.georef_flag(fp) is False:
            return t, None
        g, known = CF.georef_known(fp)
        if known:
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


# ════════════════════════════════════════════════════════════════════════
# Threads that are never destroyed while they run
# ════════════════════════════════════════════════════════════════════════
#: The finder's QThreads that are running. Qt takes the whole program down
#: ("QThread: Destroyed while thread is still running", an abort) when a
#: running thread's object is deleted. They were children of the finder
#: window and were deleted with it when the application -- or the project
#: tab -- was closed during a search: the crash of 2026-12-19 15:56, nineteen
#: minutes into a search of a remote orthomosaic. A FinderThread has no
#: parent and is held here from start() until it has ended; when the
#: application quits they are asked to stop and waited for.
_RUNNING_THREADS = set()
_QUIT_HOOKED = []


def stop_finder_threads(wait_ms=8000):
    """Ask every running finder thread to stop and wait for it (the application
    is quitting). One still running after `wait_ms` in all is terminated: left
    alone it would be destroyed running, and Qt would abort the program."""
    threads = list(_RUNNING_THREADS)
    for t in threads:
        try:
            t.cancel()
        except Exception:
            pass
    deadline = time.monotonic() + max(0, int(wait_ms)) / 1000.0
    for t in threads:
        try:
            if t.isRunning() and not t.wait(max(1, int((deadline - time.monotonic()) * 1000))):
                logging.warning("[canopy_finder] %s did not stop in time; terminated", type(t).__name__)
                t.terminate()
                t.wait(2000)
        except RuntimeError:
            pass                    # already deleted
        _RUNNING_THREADS.discard(t)


class FinderThread(QtCore.QThread):
    """A QThread that cannot be destroyed while it runs (see _RUNNING_THREADS):
    never a child of a window, whatever `parent` it is given."""

    def __init__(self, parent=None):
        super().__init__(None)
        self.finished.connect(self._ended)

    def start(self, *args):
        _RUNNING_THREADS.add(self)
        if not _QUIT_HOOKED:
            app = QtCore.QCoreApplication.instance()
            if app is not None:
                app.aboutToQuit.connect(stop_finder_threads)
                import atexit
                atexit.register(stop_finder_threads)
                _QUIT_HOOKED.append(True)
        super().start(*args)

    def _ended(self):
        _RUNNING_THREADS.discard(self)

    def cancel(self):
        pass


class TargetScanWorker(FinderThread):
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


# ════════════════════════════════════════════════════════
# Which crowns are on which images (the check after Save all)
# ════════════════════════════════════════════════════════
#: one crown on one image -> (what the check window writes, what it means)
COVER_TEXT = {
    "source": ("source", "the image this crown was drawn on"),
    "saved": ("\u2713", "the crown is saved on this image"),
    "unsaved": ("found \u00b7 not saved", "the last search found it; it is not saved"),
    "rejected": ("rejected", "the last search found it and it was rejected"),
    "notfound": ("not found", "the last search did not place it"),
    "unsearched": ("not searched", "the crown falls in this image and has not been searched there"),
    "outside": ("\u2013", "the crown is not in this image"),
    "skip": ("", "not an image this crown is searched in"),
}
#: the states that leave a crown MISSING on an image
COVER_MISSING = ("unsaved", "rejected", "notfound", "unsearched")
#: a crown's mark, from its row of the check: state -> (colour in the Polygons
#: list, outline colour in the viewers or None for the usual one, what it says)
CROWN_MARKS = {
    "done": ("#2e7d32", (0, 230, 118), "already found: saved on every image of the project it falls in"),
    "part": ("#e08a00", (255, 196, 0), "found on {saved} image(s), still missing on {n}"),
    "none": ("#9e9e9e", None, "not found yet: on none of the {n} other image(s) it falls in"),
    "na": (None, None, "in no other image of the project"),
}


def crown_marks(cov):
    """{crown: {"state", "saved", "missing": [image names]}} of a crown_coverage
    result: "done" (saved on every image it falls in), "part" (on some),
    "none" (on none of them), "na" (it falls in no other image)."""
    names = [os.path.basename(i["fp"]) for i in cov["images"]]
    out = {}
    for r in cov["rows"]:
        saved = sum(1 for s in r["cells"] if s == "saved")
        miss = [names[j] for j, s in enumerate(r["cells"]) if s in COVER_MISSING]
        state = ("part" if miss else "done") if saved else ("none" if miss else "na")
        out[r["group"]] = {"state": state, "saved": saved, "missing": miss}
    return out


_MARK_ICONS = {}


def mark_icon(state):
    """The dot a crown's mark puts before its name in the Polygons list: full
    (found everywhere), half (on some images), a ring (on none)."""
    if state not in _MARK_ICONS:
        col = CROWN_MARKS.get(state, (None,))[0]
        if col is None:
            _MARK_ICONS[state] = QtGui.QIcon()
        else:
            pm = QtGui.QPixmap(14, 14)
            pm.fill(QtCore.Qt.transparent)
            p = QtGui.QPainter(pm)
            p.setRenderHint(QtGui.QPainter.Antialiasing)
            c = QtGui.QColor(col)
            p.setPen(QtGui.QPen(c, 1.6))
            p.setBrush(QtCore.Qt.NoBrush)
            p.drawEllipse(QtCore.QRectF(2, 2, 10, 10))
            if state in ("done", "part"):
                p.setPen(QtCore.Qt.NoPen)
                p.setBrush(c)
                if state == "done":
                    p.drawEllipse(QtCore.QRectF(2, 2, 10, 10))
                else:
                    p.drawPie(QtCore.QRectF(2, 2, 10, 10), 90 * 16, 180 * 16)     # its left half
            p.end()
            _MARK_ICONS[state] = QtGui.QIcon(pm)
    return _MARK_ICONS[state]
#: vertices of a crown's outline the check keeps (where it lies on an image's data)
COVER_RING = 32


def coverage_inputs(pt, crowns, images, results=(), group_of=None):
    """What crown_coverage needs, gathered on the UI thread as plain data
    (crown_coverage runs in a thread: it reads image headers).

    `crowns`: [(group, the image it was drawn on)]; `images`: [{"fp", "root"}]
    of THIS project; `results`: the dialog's [[Result, target, saved], ...].
    No polygon file is read: a crown still on disk (a lazy record) is located
    by its coarse outline."""
    allp = getattr(pt, "all_polygons", None) or {}
    cols, seen = [], set()
    for t in images:
        if t.get("external") or not t.get("fp") or _norm(t["fp"]) in seen:
            continue
        seen.add(_norm(t["fp"]))
        holds = set()
        try:
            for g, key in pt._poly_index_lookup(t["fp"]):
                if key in (allp.get(g) or {}):
                    holds.add(g)
        except Exception:
            pass
        cols.append({"fp": t["fp"], "root": t.get("root", ""), "holds": holds})
    res = {}
    for i, (r, t, _s) in enumerate(results or ()):
        g = group_of(i) if group_of is not None else t.get("group")
        if t.get("external") or g is None:
            continue
        if t.get("rejected") and r.has_polygon:
            state, text = "rejected", ""
        elif r.has_polygon:
            state, text = "unsaved", STATUS_TEXT.get(r.status, r.status)
        elif r.status in ("outside_footprint", "outside_frame"):
            state, text = "outside", STATUS_TEXT.get(r.status, r.status)
        else:
            state = "notfound"
            text = "; ".join(x for x in (STATUS_TEXT.get(r.status, r.status), str(r.message or "")) if x)
        res[(g, _norm(t["fp"]))] = {"row": i, "state": state, "text": text}
    rows = []
    for g, sfp in crowns:
        gmap = allp.get(g) or {}
        _k, rec = existing_record(pt, g, sfp) if sfp else (None, None)
        light = None
        if rec is not None:
            pts = dict.get(rec, "points") or dict.get(rec, "display_points")
            try:
                a = np.asarray(pts, np.float64).reshape(-1, 2)
                if len(a) and np.isfinite(a).all():
                    # its centre (the mean commutes with the record -> frame
                    # scale), then its outline, thinned: all the check needs
                    c = a.mean(axis=0)
                    ring = a[::max(1, int(math.ceil(len(a) / float(COVER_RING))))]
                    light = {"points": [[float(c[0]), float(c[1])]] + ring.tolist(),
                             "coord_space": dict.get(rec, "coord_space"),
                             "image_ref_size": dict(dict.get(rec, "image_ref_size") or {})}
            except Exception:
                light = None
        rows.append({"group": g, "source": sfp, "rec": light, "held": {_norm(k) for k in gmap}})
    return {"crowns": rows, "images": cols, "results": res, "ax_of": None}


def _on_data(sgeo, g, fp, rings):
    """Per crown of `rings` (its outline, pixels of the source frame): the share
    of it where the FILE of target frame `g` holds data, in the cells of
    CF.data_mask. The search calls a crown under CF.CROWN_DATA_MIN "not in
    this image" (its edge, a gap): such a crown is not one left to search.

    Judged by the outline, not its extent: of the 56 crowns at the edge of a
    scene of the gigante project the search placed 15; the outline at 25 %
    listed 28 with all 15, the extent 36, and stricter rules (the data eroded
    as the search's warp does) lost up to 9 of the 15 (2026-12-21).
    None when the file's data is not known."""
    dm = CF.data_mask(fp)
    if dm is None:
        return None
    mask, sx, sy = dm
    raw = g.base if getattr(g, "base", None) is not None else g      # the mask is of the file
    sizes = [len(r) for r in rings]
    xy = np.asarray(CF.map_px(sgeo, raw, np.concatenate(rings)), np.float64) / (sx, sy)
    h, w = mask.shape
    total = np.zeros((h + 1, w + 1), np.int64)
    total[1:, 1:] = mask.astype(np.int64).cumsum(axis=0).cumsum(axis=1)
    out, at, K = np.zeros(len(rings)), 0, 4
    for q, n in enumerate(sizes):
        p = xy[at:at + n]
        at += n
        if not np.isfinite(p).all():
            out[q] = 1.0                        # not known: left to the search
            continue
        x0, y0 = int(math.floor(p[:, 0].min())) - 1, int(math.floor(p[:, 1].min())) - 1
        x1, y1 = int(math.ceil(p[:, 0].max())) + 1, int(math.ceil(p[:, 1].max())) + 1
        cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if cx1 <= cx0 or cy1 <= cy0:
            continue
        on = total[cy1, cx1] - total[cy0, cx1] - total[cy1, cx0] + total[cy0, cx0]
        if on == 0:
            continue
        if on == (x1 - x0) * (y1 - y0):
            out[q] = 1.0
            continue
        # at the edge of the data: the outline itself, K samples a cell
        if (x1 - x0) * (y1 - y0) * K * K > 16000000:
            out[q] = on / float((x1 - x0) * (y1 - y0))
            continue
        cells = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cells[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0] = mask[cy0:cy1, cx0:cx1]
        inside = np.zeros(((y1 - y0) * K, (x1 - x0) * K), np.uint8)
        cv2.fillPoly(inside, [np.round((p - (x0, y0)) * K).astype(np.int32)], 1)
        inside = inside.astype(bool)
        if inside.any():
            out[q] = float(np.kron(cells, np.ones((K, K), np.uint8))[inside].mean())
        else:                                   # smaller than a sample: the cell of its centre
            cx, cy = int(math.floor(p[:, 0].mean())), int(math.floor(p[:, 1].mean()))
            out[q] = float(mask[cy, cx]) if 0 <= cx < w and 0 <= cy < h else 0.0
    return out


def crown_coverage(inp, cancel=None, progress=None):
    """For every crown and every image of `inp` (coverage_inputs): is the crown
    on it? One state of COVER_TEXT per pair:

      * the project holds it -> "saved" (whenever it was saved);
      * the last search has a result for the pair -> found and not saved,
        rejected, not found, or not in this image;
      * otherwise, from the georeference: the crown's centre falls in the
        image, where the file holds data (CF.data_mask: a flight line leaves
        the corners of its raster empty) -> "not searched", else "not in this
        image". Images that cannot
        be related to the crown's (an elevation model; an image without a
        location when the crown's has one: raw frames are searched by their
        nearest ones, not all) are left out.

    Returns {"images": [{"fp", "root"}], "rows": [{"group", "source", "cells":
    [state per image], "notes": {column: text}, "missing": n}], "counts": {...}}
    with the images in which no crown is expected dropped."""
    from . import canopy_finder_meta as M
    from . import dsm_geometry as DG
    cancel = cancel or (lambda: False)
    cols, rows, res = inp["images"], inp["crowns"], inp["results"]
    ax_of = inp.get("ax_of") or (lambda fp: {})
    ncol = len(cols)
    col_norm = [_norm(c["fp"]) for c in cols]
    cells = [[None] * ncol for _ in rows]
    notes = [dict() for _ in rows]
    # what the project and the last search already say
    todo = {}                                   # source image -> [(row, column)] left to place
    for i, c in enumerate(rows):
        g, sn = c["group"], _norm(c["source"]) if c["source"] else None
        for j in range(ncol):
            n = col_norm[j]
            if n == sn:
                cells[i][j] = "source"
            elif g in cols[j]["holds"] or n in c["held"]:
                cells[i][j] = "saved"
            elif (g, n) in res:
                cells[i][j] = res[(g, n)]["state"]
                if res[(g, n)]["text"]:
                    notes[i][j] = res[(g, n)]["text"]
            else:
                todo.setdefault(c["source"], []).append((i, j))
    # the rest, from where the images are
    tframes = {}

    def target_frame(j):
        """(frame | None, "image" | "elevation" | "plain" | "unread") of column j."""
        if j not in tframes:
            fp = cols[j]["fp"]
            kind, g = "plain", None
            if str(fp).lower().endswith((".tif", ".tiff", ".cogref")):
                try:
                    if str(fp).lower().endswith(".cogref") or M.georef_flag(fp) is not False:
                        g, known = CF.georef_known(fp)
                        if not known:
                            kind = "unread"
                        elif g is not None:
                            kind = "elevation" if DG.raster_role(fp)[0] == "elevation" else "image"
                            g = CF.compose_ax(g, ax_of(fp))
                except Exception:
                    logging.debug("[canopy_finder] coverage: %s not located", fp, exc_info=True)
                    kind, g = "unread", None
            tframes[j] = (g, kind)
        return tframes[j]
    n_src = len(todo)
    for k, (sfp, pairs) in enumerate(todo.items()):
        if cancel():
            return None
        if progress is not None:
            progress(k, n_src, "locating the crowns")
        try:
            sgeo = CF.frame_for(sfp, ax=ax_of(sfp)) if sfp else None
        except Exception:
            sgeo = None
        centres = {}
        if sgeo is not None:
            for i in {i for i, _j in pairs}:
                try:
                    a = np.asarray(sgeo.from_record(rows[i]["rec"]), np.float64).reshape(-1, 2)
                    if len(a) >= 2:
                        centres[i] = a          # the centre, then the outline
                except Exception:
                    pass
        by_col = {}
        for i, j in pairs:
            by_col.setdefault(j, []).append(i)
        for j, idx in by_col.items():
            if cancel():
                return None
            g, kind = target_frame(j)
            if kind == "elevation":
                state = "skip"
            elif kind == "unread":
                state = "unsearched"
            elif sgeo is None:
                state = "unsearched"
            elif kind == "plain":
                # the same camera frame (a phenocam series) when neither is located
                state = "skip" if sgeo.located else "unsearched"
            elif not sgeo.located:
                state = "skip"                  # a georeferenced image, a source that is not
            else:
                state = None
            if state is not None:
                for i in idx:
                    cells[i][j] = state
                    if kind == "unread":
                        notes[i][j] = "the image could not be read: where the crown falls is not known"
                continue
            have = [i for i in idx if i in centres]
            for i in idx:
                if i not in centres:
                    cells[i][j] = "unsearched"
            if have:
                data, known = None, True
                try:
                    xy = np.asarray(CF.map_px(sgeo, g, np.array([centres[i][0] for i in have])), np.float64)
                    inside = (xy[:, 0] >= 0) & (xy[:, 0] <= g.raw_w) & (xy[:, 1] >= 0) & (xy[:, 1] <= g.raw_h)
                except Exception:
                    inside, known = np.ones(len(have), bool), False
                if known and inside.any():
                    try:
                        data = _on_data(sgeo, g, cols[j]["fp"], [centres[i][1:] for i in have])
                    except Exception:
                        logging.debug("[canopy_finder] coverage: data of %s", cols[j]["fp"], exc_info=True)
                for q, (i, ok) in enumerate(zip(have, inside)):
                    if ok and data is not None and data[q] < CF.CROWN_DATA_MIN:
                        cells[i][j] = "outside"
                        notes[i][j] = ("the image has no data where the crown is" if data[q] <= 0 else
                                       f"only {100 * data[q]:.0f} % of the crown is on this image's data")
                    else:
                        cells[i][j] = "unsearched" if ok else "outside"
                        if ok and data is not None and data[q] < 0.995:
                            notes[i][j] = (f"at the edge of this image's data ({100 * data[q]:.0f} % of the crown "
                                           f"on it): the search may not place it")
    # the images where a crown is (or could be): the others are not listed
    keep = [j for j in range(ncol) if any(cells[i][j] not in ("skip", "source", None) for i in range(len(rows)))]
    out_rows, counts = [], {s: 0 for s in COVER_TEXT}
    for i, c in enumerate(rows):
        line = [cells[i][j] or "skip" for j in keep]
        for s in line:
            counts[s] += 1
        out_rows.append({"group": c["group"], "source": c["source"], "cells": line,
                         "notes": {q: notes[i][j] for q, j in enumerate(keep) if j in notes[i]},
                         "missing": sum(1 for s in line if s in COVER_MISSING)})
    counts["crowns"] = len(out_rows)
    counts["incomplete"] = sum(1 for r in out_rows if r["missing"])
    return {"images": [{"fp": cols[j]["fp"], "root": cols[j]["root"]} for j in keep],
            "rows": out_rows, "counts": counts}


def coverage_summary(cov):
    """One sentence on a crown_coverage result."""
    if not cov:
        return "The check was not finished."
    c = cov["counts"]
    n, bad = c["crowns"], c["incomplete"]
    if not cov["images"]:
        return f"{n:,} crown(s): no other image of this project to look in."
    if not bad:
        return f"{n:,} of {n:,} crown(s) are saved on every image they fall in."
    parts = [f"{c[s]:,} \u00d7 {label}" for s, label in (("unsearched", "not searched"), ("notfound", "not found"),
                                                          ("unsaved", "found but not saved"), ("rejected", "rejected"))
             if c[s]]
    return (f"{n - bad:,} of {n:,} crown(s) are saved on every image they fall in; "
            f"{bad:,} are missing somewhere ({', '.join(parts)}).")


class CoverageWorker(FinderThread):
    progress = QtCore.pyqtSignal(int, int, str)
    done = QtCore.pyqtSignal(object)

    def __init__(self, inp, parent=None):
        super().__init__(parent)
        self.inp = inp
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        try:
            out = crown_coverage(self.inp, cancel=lambda: self._cancelled, progress=self.progress.emit)
        except Exception as e:
            logging.exception("[canopy_finder] the coverage check failed")
            out = {"error": str(e)}
        if not self._cancelled:
            self.done.emit(out)


# ════════════════════════════════════════════════════════════════════════
# Worker
# ════════════════════════════════════════════════════════════════════════
class CanopyFindWorker(FinderThread):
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

    def _source_of(self, group):
        """The image a crown of this run was drawn on (normalised path)."""
        return _norm((getattr(self, "_src_of", None) or {}).get(group) or self.source_fp)

    def _neighbour_records(self, t, results, group_recs):
        """Other crowns on the source and on t's image: this run's matches there
        (found or low score) and the project's own outlines (set by the dialog)."""
        out, seen = [], set()
        if self._source_of(t["group"]) != _norm(self.source_fp):
            # `group_recs` and the project's outlines are on the dialog's source
            # image: read through the frame of a crown drawn on another image
            # they put it where the other pair of images says
            return out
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
                for item in self.neighbours_of(t["fp"], t["group"]) or []:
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
        mine = self._source_of(t["group"])
        for (r, tt) in results:
            g = tt["group"]
            sh = (r.extra or {}).get("ortho_shift")
            if g == t["group"] or g in seen or _norm(tt["fp"]) != _norm(t["fp"]) or g not in ctx_by_group:
                continue
            if self._source_of(g) != mine:
                continue                     # the shift between ANOTHER pair of images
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
        self._src_of = src_of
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
            else:
                for r_, t_ in held:
                    self.result.emit(r_, t_)          # stopped: as the first search left them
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
                self.result.emit(r, t)           # stopped: as the first search left it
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


class ClaudeWorker(FinderThread):
    """Asks Claude about crowns: crown_redraw.run here, crown_series.run in Annotate crowns. ``ask``: that function with
    all it needs but the stopper, `progress` and `done`."""
    progress = QtCore.pyqtSignal(int, int, float)    # crown-dates, of all, $ so far
    answered = QtCore.pyqtSignal()                   # something new in `got`
    ended = QtCore.pyqtSignal(object)                # crown_redraw.Report

    def __init__(self, ask, parent=None):
        super().__init__(parent)
        from . import crown_outliner as co
        self.ask, self.stopper = ask, co.Stopper()
        self.got = []                                # the answers, taken off by the window

    def cancel(self):
        self.stopper.stop()

    def run(self):
        from . import crown_redraw as CR

        def done(d):
            self.got.append(d)
            self.answered.emit()
        try:
            rep = self.ask(stopper=self.stopper, progress=self.progress.emit, done=done)
        except Exception as e:
            logging.exception("[ask Claude] the run ended with an error")
            rep = CR.Report(problem=str(e))
        self.ended.emit(rep)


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


class OverlayWorker(FinderThread):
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


class StitchWorker(FinderThread):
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
        return QtGui.QPixmap.fromImage(qimage_from_u8(a, ch))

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
    Its controls live in `body`; the folded state is remembered. `folded`: how
    it starts until the user folds or unfolds it."""

    def __init__(self, title, key=None, parent=None, folded=False):
        super().__init__(parent)
        self._title = title
        # ("fold": the sections that start folded changed -- 2026-12 -- so the
        # states kept under the earlier "folded" key are not carried over)
        self._key = f"canopy_finder/fold/{key or title}"
        self.body = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(4, 2, 4, 2)
        lay.addWidget(self.body)
        self.setCheckable(True)
        try:
            folded = QtCore.QSettings(*SETTINGS_ID).value(self._key, bool(folded), type=bool)
        except Exception:
            folded = bool(folded)
        self.setChecked(not folded)
        self._fold(not folded, save=False)
        self.toggled.connect(self._fold)
        self.setToolTip("Click the title to fold / unfold this section")

    def rename(self, title):
        self._title = title
        self.setTitle(("▾ " if self.isChecked() else "▸ ") + title)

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


class SectionScroll(QtWidgets.QScrollArea):
    """Holds the dialog's sections: as tall as they are, up to MAX_H; past that
    (several unfolded at once) they scroll. The window used to grow with every
    section instead -- 1,665 px wide at least and taller than a laptop screen
    with all five open -- and could not be made smaller."""
    MAX_H = 480

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Maximum)

    def sizeHint(self):
        w = self.widget()
        s = w.sizeHint() if w is not None else QtCore.QSize(0, 0)
        bar = self.horizontalScrollBar().sizeHint().height() if self.horizontalScrollBar().isVisible() else 0
        return QtCore.QSize(min(s.width(), 760), min(s.height(), self.MAX_H) + bar)

    def minimumSizeHint(self):
        return QtCore.QSize(240, 48)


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
        self.setSizeGripEnabled(True)
        self.setStyleSheet(STYLE)
        self.worker = None
        self._finish_pending = None        # the search whose end is not handled yet
        self._finish_seen = None           # when busy() first saw its thread finished
        self.redraw_worker = None          # ClaudeWorker, until its end was handled
        self._redraw = None                # (client, model) of this search when its crowns are drawn again
        self._redraw_note = ""
        self.ctx = None
        self.ctxs = {}
        self.results = []            # [(Result, target dict, saved_state)]
        self._temp_items = []        # (viewer, item) dashed outlines of unsaved results
        self._follow_viewers = []    # viewers that came to another image since the crowns were shown
        self._follow_timer = QtCore.QTimer(self)
        self._follow_timer.setSingleShot(True)
        self._follow_timer.timeout.connect(self._follow_viewers_now)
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
        # A small window: Crowns and Search in open, the settings folded.
        # Never larger than the screen it opens on.
        w, h = 760, 700
        try:
            scr = (project_tab.screen() if hasattr(project_tab, "screen") else None) \
                or QtWidgets.QApplication.primaryScreen()
            geo = scr.availableGeometry() if scr is not None else None
            if geo is not None and geo.width() > 0:
                w, h = min(w, int(geo.width() * 0.9)), min(h, int(geo.height() * 0.85))
        except Exception:
            pass
        self.resize(w, h)
        self.set_source(group, source_fp)

    # ---------------- UI ----------------
    def _build_ui(self):
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 4)
        lay.setSpacing(4)
        # the sections, in a scroll area (SectionScroll): unfolding them never
        # grows the window
        self.sections = QtWidgets.QWidget()
        top = QtWidgets.QVBoxLayout(self.sections)
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(4)
        self.scroll = SectionScroll()
        self.scroll.setWidget(self.sections)
        lay.addWidget(self.scroll)
        src_box = self.sec_crowns = Section("Crowns")
        sf = QtWidgets.QGridLayout(src_box.body)
        self.source_combo = QtWidgets.QComboBox()
        # a scene's file name is 90 characters: the box must not be as wide as it
        self.source_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.source_combo.setMinimumContentsLength(18)
        self.source_combo.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.source_combo.view().setTextElideMode(QtCore.Qt.ElideMiddle)
        self.source_combo.currentIndexChanged.connect(lambda _i: self._source_changed())
        sf.addWidget(QtWidgets.QLabel("Source image:"), 0, 0)
        sf.addWidget(self.source_combo, 0, 1, 1, 3)
        # the rows, the clicks and the right-click menu of the Polygon Manager's
        # list; the crowns selected are the ones searched for
        from .polygon_list import PolygonList
        self.crowns = PolygonList(self.pt, self, "crowns", on_pick=self._crown_picked, on_open=self.show_crown)
        self.crowns.selection_changed.connect(self._groups_changed)
        self.group_list = self.crowns.list_widget
        self.group_list.setFixedHeight(104)
        self.group_list.setToolTip("Each crown selected is searched for: Ctrl+click or Shift+click for several, Ctrl+A "
                                   "for all.\nThe images to search, below, are those of the crown clicked last.")
        self._row_tips = {}                 # crown -> its own tooltip (a mark adds to it)
        self._pending_crown = None          # (crown, additive) picked in the list
        self._crown_nav = None
        # the crowns already found, marked in this list and in the viewers
        self.marks = {}                     # crown -> {"state", "saved", "missing"} (crown_marks)
        self._mark_colors = {}              # crown -> the outline colour its mark gives it in a viewer
        self.marks_worker = None
        self._marks_gen = 0
        self._marks_again = False
        self._marks_timer = QtCore.QTimer(self)
        self._marks_timer.setSingleShot(True)
        self._marks_timer.timeout.connect(self._run_marks)
        self.cb_marks = QtWidgets.QCheckBox("Mark the crowns already found")
        self.cb_marks.setToolTip(
            "In this list and in the viewers. Each crown of the list is looked for on every image of the "
            "project it falls in.\n"
            "\u25cf green: already found -- saved on all of them.\n"
            "\u25d0 amber: found on some, still missing on others (the tooltip of the crown names them).\n"
            "\u25cb grey ring: on none of them yet.\n"
            "The viewers draw a crown found everywhere with a green outline and one found on some images "
            "with an amber one; the others keep their usual colour. A colour given by the Polygon "
            "Manager's Filter & Color rules is kept.")
        try:
            self.cb_marks.setChecked(
                str(QtCore.QSettings(*SETTINGS_ID).value("canopy_finder/mark_found", "true")).lower() == "true")
        except Exception:
            self.cb_marks.setChecked(True)
        self.cb_marks.toggled.connect(self._marks_toggled)
        self._crown_timer = QtCore.QTimer(self)
        self._crown_timer.setSingleShot(True)
        self._crown_timer.timeout.connect(self._show_pending_crown)
        sf.addWidget(self.crowns, 1, 0, 1, 4)
        sf.addWidget(self.cb_marks, 2, 0, 1, 4)
        sf.setColumnStretch(1, 1)
        top.addWidget(src_box)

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
        row.setSpacing(14)
        for w in (self.rb_root, self.rb_project, self.rb_ext):
            row.addWidget(w)
        row.addStretch(1)
        tl.addLayout(row)
        row2 = QtWidgets.QHBoxLayout()
        for w in (self.ext_btn, self.ext_sub_btn, self.ext_rm_btn):
            row2.addWidget(w)
        row2.addStretch(1)
        tl.addLayout(row2)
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
        # long file names: the start and the state at the end stay readable
        self.target_list.setTextElideMode(QtCore.Qt.ElideMiddle)
        self.target_list.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        tl.addWidget(self.target_list)
        sel = QtWidgets.QHBoxLayout()
        b_all = QtWidgets.QPushButton("Tick all covering")
        b_none = QtWidgets.QPushButton("Untick all")
        b_all.clicked.connect(lambda: self._tick_all(True))
        b_none.clicked.connect(lambda: self._tick_all(False))
        sel.addWidget(b_all); sel.addWidget(b_none); sel.addStretch(1)
        tl.addLayout(sel)
        top.addWidget(tgt_box)

        # A digital surface model makes every raw frame a camera over the canopy
        # surface (canopie/dsm_geometry.py): the search starts where a crown
        # really appears in the frame, and a frame can be laid over the mosaic.
        dsm_box = self.sec_dsm = Section("Surface model (DSM)", folded=True)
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
        self.btn_overlay_clear.clicked.connect(lambda: self.clear_overlays())
        # (three columns, the numbers and the overlay on rows of their own: one
        # row of seven was 930 px wide)
        dg.addWidget(QtWidgets.QLabel("DSM:"), 0, 0); dg.addWidget(self.dsm_path, 0, 1); dg.addWidget(b_dsm, 0, 2)
        dg.addWidget(QtWidgets.QLabel("Orthomosaic:"), 1, 0); dg.addWidget(self.ortho_path, 1, 1)
        dg.addWidget(b_ortho, 1, 2)
        nums = QtWidgets.QHBoxLayout()
        nums.addWidget(QtWidgets.QLabel("GPS altitude offset:")); nums.addWidget(self.dsm_offset)
        nums.addSpacing(10)
        nums.addWidget(QtWidgets.QLabel("Canopy over the model:")); nums.addWidget(self.dsm_canopy)
        nums.addStretch(1)
        ov = QtWidgets.QHBoxLayout()
        ov.addWidget(self.btn_overlay); ov.addWidget(QtWidgets.QLabel("opacity")); ov.addWidget(self.overlay_opacity)
        ov.addWidget(self.btn_overlay_clear)
        ov.addStretch(1)
        dg.addLayout(nums, 5, 0, 1, 7)
        dg.addLayout(ov, 6, 0, 1, 7)
        dg.addWidget(self.cb_frame_align, 2, 0, 1, 7)
        credit = QtWidgets.QLabel('<span style="color:gray"><i>Projection after '
                                  '<a href="https://github.com/pauzca/Overlay_drone_image">Overlay_drone_image</a> '
                                  '(Uzcátegui León &amp; Gonçalves, MIT)</i></span>')
        credit.setOpenExternalLinks(True)
        self.dsm_status = QtWidgets.QLabel()
        self.dsm_status.setWordWrap(True)
        self.dsm_status.setTextFormat(QtCore.Qt.RichText)
        dg.addWidget(self.dsm_status, 7, 0, 1, 7)
        dg.addWidget(credit, 8, 0, 1, 7)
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
        self._retry_gen = 0           # +1 when a crown is left or the window closed: waiting retries dropped
        self._listed_key = None       # the _scope_key the image list was filled for
        self._scan_key = None         # the _scope_key being scanned for the list
        self._src_fps = {}            # crown -> the image it was searched from in the last run
        self._closed = False          # the window was closed: a search still ending does no after-steps
        self._rejecting = False
        self.cover_worker = None      # the check of which crowns are on which images
        self._cover_gen = 0
        self.coverage = None          # its last result (crown_coverage)
        self.coverage_win = None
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
        top.addWidget(dsm_box)

        set_box = self.sec_reg = Section("Registration", folded=True)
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
        # (on a row of its own, across the grid: beside the other numbers it
        # made the section 1,170 px wide)
        g2.addWidget(lk, 1, 0); g2.addLayout(kn, 1, 1, 1, 4)
        g2.addWidget(QtWidgets.QLabel("Parallel searches:"), 2, 2); g2.addWidget(self.workers, 2, 3)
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
        g2.addWidget(self.cb_hist, 3, 0, 1, 4)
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
        g2.addWidget(self.cb_fast, 4, 0, 1, 4)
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
        g2.addLayout(_os, 5, 0, 1, 5)
        self.cb_ortho_shift.toggled.connect(self.ortho_shift_radius.setEnabled)
        g2.setColumnStretch(4, 1)
        f.addRow(g2)
        self.method.currentIndexChanged.connect(self._method_changed)
        self.k_near.valueChanged.connect(lambda _v: self._refresh_targets())
        top.addWidget(set_box)

        act_box = self.sec_found = Section("When found", folded=True)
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
        stitch_row.setContentsMargins(18, 0, 0, 0)
        stitch_row.addWidget(QtWidgets.QLabel("stitched at"))
        stitch_row.addWidget(self.stitch_res)
        stitch_row.addStretch(1)
        for w in (self.cb_save, self.cb_replace, self.cb_zoom, self.cb_browser, self.cb_overlay_after,
                  self.cb_stitch):
            al.addWidget(w)
        al.addLayout(stitch_row)
        al.addWidget(QtWidgets.QLabel("<i>Images of another project / folder are never written to.</i>"))
        top.addWidget(act_box)
        top.addStretch(1)
        for sec in (self.sec_crowns, self.sec_targets, self.sec_dsm, self.sec_reg, self.sec_found):
            # the scroll area follows the sections' height when one is folded
            sec.toggled.connect(lambda _on: QtCore.QTimer.singleShot(0, self.scroll.updateGeometry))

        redraw = QtWidgets.QHBoxLayout()
        self.cb_redraw = QtWidgets.QCheckBox("Use outline crowns to correct canopy registration")
        self.redraw_model = QtWidgets.QComboBox()
        for txt, val in (("Sonnet, low effort", "claude-sonnet-5-6"), ("Opus, low effort", "claude-opus-5-6"),
                         ("Haiku, low effort", "claude-haiku-5-5")):
            self.redraw_model.addItem(txt, val)
        self.redraw_model.setEnabled(False)
        self.cb_redraw.toggled.connect(self.redraw_model.setEnabled)
        tip = ("When the search ends, Claude draws every crown again on each image: it sees your outline on the "
               "source image and a close-up of the same place on each date, finds the same tree, draws its crown "
               "as it is on that date and says whether it is alive, leafless, dead or gone, and its leaf cover in %. That outline is saved "
               "instead of the registered one; where the tree is gone, nothing is saved. Where Claude is unsure or "
               "gives no answer, the registered outline stays.\n\n"
               "The close-ups are sent to Claude, with the API key or login set by the button beside it. The "
               "price is shown and asked first. Orthomosaics and other images, not raw frames.\n\n"
               "On 15 crowns outlined by hand: mean overlap 0.77 without it, 0.91 with Sonnet, 0.78 with Haiku.")
        self.cb_redraw.setToolTip(tip); self.redraw_model.setToolTip(tip)
        redraw.addWidget(self.cb_redraw); redraw.addWidget(self.redraw_model)
        self.btn_key = QtWidgets.QPushButton()
        self.btn_key.setAutoDefault(False)
        self.btn_key.clicked.connect(lambda: self.pt.show_claude_connection(self))
        redraw.addWidget(self.btn_key); redraw.addStretch(1)
        self._show_key()
        lay.addLayout(redraw)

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
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        # the numbers only as wide as they are, so the nine columns fit the
        # (now narrower) window without scrolling sideways
        for c in (4, 5, 6, 7, 8):
            hh.setSectionResizeMode(c, QtWidgets.QHeaderView.ResizeToContents)
        hh.setMinimumSectionSize(40)
        for c, wd in ((0, 110), (2, 100), (3, 110)):
            self.table.setColumnWidth(c, wd)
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
        self.btn_missing = QtWidgets.QPushButton("Missing crowns\u2026")
        self.btn_missing.setToolTip("Which crowns of the list are already saved on the other images of the "
                                    "project, and which are missing where: not searched yet, not found, found "
                                    "but not saved. The number is how many crowns are missing somewhere. Save "
                                    "all opens it by itself, for the images searched, when something is still "
                                    "missing.")
        self.btn_missing.clicked.connect(lambda: self.check_coverage())
        self.btn_browser = QtWidgets.QPushButton("Canopy browser")
        self.btn_browser.clicked.connect(self.open_browser)
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(self.close)
        bottom.addWidget(QtWidgets.QLabel("Export:"))
        bottom.addWidget(self.ex_format)
        bottom.addWidget(self.ex_dir, 1)
        bottom.addWidget(self.ex_dir_btn)
        bottom.addWidget(self.btn_export)
        lay.addLayout(bottom)
        actions = QtWidgets.QHBoxLayout()
        actions.addStretch(1)
        actions.addWidget(self.btn_missing)
        actions.addWidget(self.btn_save_all); actions.addWidget(self.btn_browser); actions.addWidget(close)
        lay.addLayout(actions)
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
        return dsm_key(getattr(self.pt, "project_folder", None))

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
                self._later(400, lambda: self.overlay_frames(frames, preview=preview))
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
                img = qimage_from_u8(rgba, 4)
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
                    img2 = qimage_from_u8(rgba2, 4)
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
        """The lines of the list over the viewer (layers_panel.LayersPanel)
        while it has overlays: one per raw frame or stitched crown laid over it,
        the top one first (each with its crowns on / off), and one for the
        matched crowns of all of them. This window and the Annotator's raw
        frames can have overlays on the same viewer: the lines are of both."""
        import sip
        from .layers_panel import LayersPanel, Tick
        box = getattr(v, "_cf_overlay_box", None)
        if box is None or sip.isdeleted(box):
            box = LayersPanel.of(v).section("Raw frames", first=True)       # (drawn over the layers)
            box.cb_crown = Tick("Matched crowns", "Show / hide the crowns matched in these frames, projected "
                                                  "through the DSM")
            box.cb_crown.setChecked(True)
            box.cb_crown.toggled.connect(lambda _on: self._overlays_follow(box, v))
            box.add(box.cb_crown, counts=False)
            box.frame_cbs = {}
            box.off = set()                                   # those unticked: laid again, they stay so
            box.laid = {}                                     # id(whose) -> (whose, its frames, has it crowns)
            v._cf_overlay_box = box
        mine = [it for vv, it in self._live_overlays() if vv is v]
        at = {}                                               # a frame -> how high its picture lies
        for i, it in enumerate(mine):
            if isinstance(it, QtWidgets.QGraphicsPixmapItem):
                at.setdefault(it.data(0), (it.zValue(), i))   # (the whole frame comes before its crowns' details)
        box.laid.pop(id(self), None)
        if at:
            box.laid[id(self)] = (self, sorted(at, key=at.get, reverse=True),
                                  any(isinstance(it, QtWidgets.QGraphicsPolygonItem) for it in mine))
        frames = list(dict.fromkeys(f for _who, fs, _c in reversed(list(box.laid.values())) for f in fs))
        for f in [f for f in box.frame_cbs if f not in frames]:                   # frames cleared since
            box.drop(box.frame_cbs.pop(f))
        for f in frames:
            if f not in box.frame_cbs:
                cb = Tick(os.path.splitext(os.path.basename(str(f)))[0],
                          f"Show / hide {os.path.basename(str(f))} and its crowns")
                cb.setChecked(f not in box.off)
                cb.toggled.connect(lambda on, f=f: ((box.off.discard if on else box.off.add)(f),
                                                    self._overlays_follow(box, v)))
                box.add(cb)
                box.frame_cbs[f] = cb
        box.order([box.cb_crown] + [box.frame_cbs[f] for f in frames])
        box.cb_crown.setVisible(any(crowns for _who, _fs, crowns in box.laid.values()))
        self._apply_overlay_visibility(v)                      # a new layer follows its ticks
        box.setVisible(bool(frames))
        return box

    @staticmethod
    def _overlays_follow(box, v):
        """A tick of the list was pressed: the overlays of everyone who has some there."""
        for who, _frames, _crowns in list(box.laid.values()):
            who._apply_overlay_visibility(v)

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

    def clear_overlays(self, again=False):
        """`again`: they are laid again at once, so those unticked stay unticked."""
        for _v, it in self._live_overlays():
            try:
                it.scene().removeItem(it)
            except Exception:
                pass
        was_on = {v for v, _it in self._overlays}
        self._overlays = []
        self._overlay_lines_again(was_on, forget=not again)

    # ---------------- reject ----------------
    def is_rejected(self, row):
        return bool(self.results[row][1].get("rejected"))

    def set_rejected(self, row, on=True):
        """Leave a result out of Save all, the export and the browser (or take it
        back). A polygon already saved stays saved."""
        self.results[row][1]["rejected"] = bool(on)
        self._update_row(row)
        self.refresh_marks()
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

    def _later(self, ms, fn):
        """`fn` in `ms` -- unless the crown on screen is dropped (abandon) or
        the window closed meanwhile: a retry waiting for a worker laid the
        frame of the crown left behind over the mosaic of the next one."""
        gen = self._retry_gen
        QtCore.QTimer.singleShot(ms, lambda: fn() if gen == self._retry_gen else None)

    def _overlay_add(self, fp):
        """Lay one more frame over the mosaic, keeping the ones laid already."""
        if self.overlay_worker is not None and self.overlay_worker.isRunning():
            self._later(400, lambda: self._overlay_add(fp))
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
        its group, the list the crowns of the chosen image (this one selected)."""
        self.group = group
        self._ask_for({group})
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
        self.source_combo.setToolTip(str(self.source_fp() or ""))
        self._fill_groups(self._wanted_groups)
        self.refresh_marks()
        self._refresh_targets()

    def _ask_for(self, groups):
        """These crowns are asked for: selected, whatever the search box or "Only in view" would hide."""
        self._wanted_groups = set(groups)
        self.crowns.always = set(groups)
        blocker = QtCore.QSignalBlocker(self.crowns)        # (they are selected by the caller)
        self.crowns.search.clear()
        del blocker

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
        self._ask_for({g for g, _fp in crowns})
        self._crown_src = {g: fp for g, fp in crowns if _norm(fp) != _norm(sfp)}
        self._fill_groups(self._wanted_groups)
        self.refresh_marks()
        if self._crown_src and not self.rb_ext.isChecked():
            self.rb_project.setChecked(True)
        self._refresh_targets()

    def crown_source(self, group):
        """The image a crown is searched from."""
        return self._crown_src.get(group) or self.source_fp()

    # ---------------- the polygon list ----------------
    def _groups_on(self, fp):
        try:
            return {g for g, _k in self.pt._poly_index_lookup(fp)}
        except Exception:
            return {g for g, m in (self.pt.all_polygons or {}).items() if isinstance(m, dict)
                    and any(_norm(k) == _norm(fp) for k in m)}

    def _fill_groups(self, select=None):
        """The crowns of the source image, and those of other images asked for
        with them (set_crowns); `select`: the ones to select (None: those that
        are). The caller sees to what a change of the selection entails."""
        sfp = self.source_fp()
        here = self._groups_on(sfp) if sfp else set()
        # an applied Polygon Manager filter: only the crowns it kept (and the
        # crown this window is on)
        from .polygon_manager import polygon_filter
        flt = polygon_filter(self.pt)
        rows, left_out, self._row_tips = [], 0, {}
        for g in here.union(self._crown_src):
            src = None if g in here else self._crown_src[g]
            if flt is not None and g != self.group and not flt.keeps(g, src or sfp):
                left_out += 1
                continue
            if src:
                self._row_tips[g] = f"On {src}: searched from that image"
            rows.append((g, f"{g}  [{os.path.basename(src)}]" if src else str(g), ""))
        blocker = QtCore.QSignalBlocker(self.crowns)
        try:
            self.crowns.set_rows(rows, select, current=self.group, left_out=left_out)
        finally:
            del blocker
        self._mark_list()

    def refresh_crowns(self):
        """Polygons were drawn, renamed or deleted, or the Polygon Manager
        applied or cleared a filter: the list again, if it is another."""
        if self._closed:
            return
        names, before = self.crowns.names(), self.selected_groups()
        self._fill_groups()
        if self.crowns.names() != names:
            self.refresh_marks()
        if self.selected_groups() != before:
            self._groups_changed()

    def selected_groups(self):
        """The crowns to search for: the rows selected (and listed)."""
        return self.crowns.selected()

    def _groups_changed(self):
        """Other rows are selected: the crown clicked last is the one whose
        images are listed below. (While a search runs its list stays: start()
        catches up.)"""
        sel = self.selected_groups()
        self._wanted_groups = set(sel)
        if self.worker is not None and self.worker.isRunning():
            return
        self.btn_find.setEnabled(bool(sel) and self.src_kind is not None)
        g = self._crown_of(sel)
        if g != self.group:
            self._set_current_group(g)

    def _crown_of(self, sel):
        """The crown of a selection the window is on."""
        cur = self.crowns.current()
        return cur if cur in sel else self.group if self.group in sel or not sel else sel[0]

    def _set_current_group(self, g):
        self.group = g
        self._refresh_targets()

    # ---------------- a crown picked in the list is shown in the grid ----------------
    def _crown_picked(self, g, rows=None):
        self._pending_crown = (g, rows)
        self._crown_timer.start(80)         # (an arrow key held down: the crown it stops on)

    def _show_pending_crown(self):
        """As in the Polygon Manager, a row picked is selected in the viewers,
        which go to it at the zoom they have (``rows``: with the others of the
        rows selected; one Ctrl + click took out is not gone to). When none of
        them holds the crown, the grid goes to the image it is searched from
        (show_crown, which a double-click calls: it zooms onto the crown)."""
        pick, self._pending_crown = self._pending_crown, None
        if pick is None or not self.isVisible():
            return
        g, rows = pick
        pm = getattr(self.pt, "polygon_manager", None)
        if (rows is None or rows.get(g)) and (pm is None or not self._viewers_holding(g)):
            self.show_crown(g)
            return
        self._crown_nav = None              # (no longer on the way to a crown picked before)
        if pm is not None:
            pm._select_group_in_viewers(g, rows=rows)
        self._mark_viewers_shown()          # these viewers are where the user put them

    def _viewers_holding(self, g):
        """(image, viewer) of every viewer on screen whose image holds crown `g`."""
        out = []
        for w in getattr(self.pt, "viewer_widgets", None) or []:
            vv = w.get("viewer") if isinstance(w, dict) else None
            vfp = getattr(getattr(vv, "image_data", None), "filepath", None)
            if vv is None or not vfp or getattr(vv, "_image", None) is None:
                continue
            try:
                if existing_record(self.pt, g, vfp)[1] is not None:
                    out.append((vfp, vv))
            except Exception:
                logging.debug("[canopy_finder] record lookup failed", exc_info=True)
        return out

    def _root_on_screen(self):
        names = list(getattr(self.pt, "multispectral_root_names", None) or [])
        idx = getattr(self.pt, "current_root_index", None)
        return names[idx] if isinstance(idx, int) and 0 <= idx < len(names) else None

    def show_crown(self, g, _nav=None):
        """Show crown `g` in the grid as the Polygon Manager and the Annotator
        show a crown picked in their lists: on the root shown NOW when the
        crown is there -- every viewer holding it is zoomed onto it and has it
        selected (and only it). The grid changes root only when no viewer on
        screen holds the crown: it then goes to the image the crown is
        searched from. (It used to go to that image's root whenever the image
        itself was not on screen: with the results saved, a click here took the
        user away from the root they were checking them on.) True once the
        crown is shown; False while a root is loading (it is tried again for up
        to ~15 s, unless another crown is picked meanwhile)."""
        if _nav is None:
            self._crown_timer.stop()        # (a click of the double-click that asks for it)
            _nav = self._crown_nav = {"group": g, "tries": 0, "until": time.monotonic() + 16.0}
        elif _nav is not self._crown_nav:
            return False                    # another crown was picked since
        holders = self._viewers_holding(g)
        if not holders:
            fp = self.crown_source(g)
            if not fp:
                self._crown_nav = None
                return False
            if _nav["tries"] == 0:
                try:
                    rn = self.pt.get_root_by_filepath(fp)
                    if rn is not None and rn != self._root_on_screen():
                        rid = (getattr(self.pt, "root_id_mapping", {}) or {}).get(rn)
                        if rid is not None:
                            self.pt.go_to_root_id(int(rid))
                        elif rn in (self.pt.multispectral_root_names or []):
                            self.pt._jump_to_index(self.pt.multispectral_root_names.index(rn))
                except Exception:
                    logging.debug("[canopy_finder] navigation to %s failed", fp, exc_info=True)
            _nav["tries"] += 1
            if _nav["tries"] <= 60:
                QtCore.QTimer.singleShot(250, lambda: self.show_crown(g, _nav))
            else:
                self._crown_nav = None
            return False
        self._crown_nav = None
        pm = getattr(self.pt, "polygon_manager", None)
        zoomed = False
        if pm is not None and hasattr(pm, "zoom_to_groups"):
            try:
                pm.zoom_to_groups([g])      # every viewer holding it, as "Zoom to polygon" in the Polygon Manager
                zoomed = True
            except Exception:
                logging.debug("[canopy_finder] zoom to %s failed", g, exc_info=True)
        if not zoomed:
            for vfp, vv in holders:
                _k, rec = existing_record(self.pt, g, vfp)
                if rec is not None:
                    zoom_viewer_to(self.pt, vv, rec["points"], rec.get("image_ref_size"))
        if not getattr(self, "annotator_mode", False):
            highlight_saved(self.pt, [(vfp, g) for vfp, _vv in holders])
        self._mark_viewers_shown()          # these viewers are where the user put them
        return True

    def highlight_group(self, group, additive=False, on=True, chosen=None):
        """A polygon was clicked in a viewer, or several taken in a box: their
        rows are selected, as in every list of polygons
        (ProjectTab._select_in_lists), and their images are listed below. The
        viewers are not moved: the user is looking at the crown. Returns the
        row, or None when the crown is not in the list (it is not on the source
        image) or the search hides it."""
        return self.crowns.highlight(group, additive, on, chosen)

    def _source_changed(self):
        self.source_combo.setToolTip(str(self.source_fp() or ""))
        self._fill_groups(self._wanted_groups)
        self.refresh_marks()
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

    def _candidate_targets(self, source=None):
        """The images to choose from for a crown on `source` (default: the
        dialog's source image): the scope's, without `source` itself -- and,
        for a crown on another image, with the dialog's source image."""
        sfp = source or self.source_fp()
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
        own = self.source_fp()
        if own and _norm(own) != _norm(sfp) and not any(_norm(f) == _norm(own) for f in files):
            files = list(files) + [own]
        for fp in files:
            if _norm(fp) != _norm(sfp):
                out.append({"fp": fp, "root": roots.get(_norm(fp), ""), "project": None, "external": False})
        return out

    def _scope_key(self):
        """What the image list depends on: the scope, the highlighted crown,
        the image it is on and its outline, the current root's files."""
        scope = "ext" if self.rb_ext.isChecked() else ("project" if self.rb_project.isChecked() else "root")
        cfp = self.crown_source(self.group) if self.source_fp() else None
        _k, rec = existing_record(self.pt, self.group, cfp) if cfp else (None, None)
        pts = tuple(map(tuple, (rec or {}).get("points") or [])) if rec is not None else ()
        ext = tuple(self._ext_paths or ([self._ext_path] if self._ext_path else []))
        return (scope, ext if scope == "ext" else None, _norm(cfp), self.group,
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
            # (a scan still running for another crown or scope ends in the
            # cache only: _on_scan_done)
            self._scan_key = None
            self._listed_key = key
            self._fill_targets(*cache[key])
            return
        old = getattr(self, "scan_worker", None)
        if self._scan_key == key and old is not None and old.isRunning():
            return                              # this very list is being made
        # the highlighted crown is searched from the image it is on (a crown
        # listed as "crown  [image]" is not on the dialog's source image)
        sfp = self.crown_source(self.group)
        _k, src_rec = existing_record(self.pt, self.group, sfp)
        if src_rec is None:
            self.target_list.clear()
            self._listed_key = None
            self.btn_find.setEnabled(False)
            return
        if old is not None and old.isRunning():
            old.cancel()
        self._scan_key = key
        self._listed_key = None
        self.target_list.clear()
        self.target_list.addItem("checking the images…")
        self.btn_find.setEnabled(False)
        rec = {k: src_rec.get(k) for k in ("points", "coord_space", "image_ref_size", "type")
               if src_rec.get(k) is not None}
        w = TargetScanWorker(sfp, rec, ax_for(self.pt, sfp), self._candidate_targets(sfp), self._scan_opts(),
                             getattr(self.pt, "project_folder", None),
                             getattr(self.pt, "_gps_exif_cache", None), self)

        def scanning(i, n, msg, k=key):
            if self._scan_key != k:
                return                          # the list on screen is another crown's by now
            self.activity.emit(int(i), int(n), f"finding the nearest frames: {msg}")
            self.progress.setRange(0, max(1, n))
            self.progress.setValue(i)
            self.progress.setFormat(f"{msg} {i} / {n}")
        w.progress.connect(scanning)
        w.done.connect(lambda items, summary, src_kind, k=key, ww=w: self._on_scan_done(k, ww, items, summary,
                                                                                       src_kind))
        self.scan_worker = w
        w.start()

    def _scan_opts(self):
        return {"k": self.k_near.value(),
                "ax_of": lambda t, pt=self.pt: ax_for(pt, t["fp"], t.get("project"), t.get("external"))}

    def _on_scan_done(self, key, worker, items, summary, src_kind):
        if worker is not getattr(self, "scan_worker", None):
            return                       # a newer scan replaced it
        self._scan_cache[key] = (items, summary, src_kind)
        if self._scan_key == key:
            self._scan_key = None
        if key != self._scope_key():
            # the list on screen was filled from the cache for another crown
            # or scope while this scan ran: kept for when it is asked again.
            # It replaced that list with the images of the crown left behind.
            return
        self._listed_key = key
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
            it.setToolTip(f"{t['fp']}\n{state}")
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
                self._later(250, self.start)                # the abandoned search is still stopping
            return
        if self.redraw_worker is not None:
            return
        bad = self.dsm_problem()
        if bad:
            self._say("Find canopy", f"The DSM can't be used: {bad}.\n\n"
                                     "Choose the elevation file (…_dsm.tif) or clear the DSM field.", warn=True)
            return
        sfp = self.source_fp()
        self._closed = False        # a search asked for: its after-steps are wanted again

        def _plain(rec):            # a lazy record pages its points in on .get
            return {k: rec.get(k) for k in ("points", "coord_space", "image_ref_size", "type", "name")
                    if rec.get(k) is not None}
        # The crowns searched are the ones SELECTED, each from the image it is
        # on and with its own outline. The image list is that of the crown
        # clicked last (self.group); any other crown chooses its own images in
        # the worker.
        groups = self.selected_groups()
        if not groups:
            if self.isVisible():
                self._say("Find canopy", "Select at least one crown to search for.")
                return
            groups = [self.group]
        self.group = self._crown_of(groups)     # (another was selected while a search ran)
        recs = {}
        for g in groups:
            _k, r_ = existing_record(self.pt, g, self.crown_source(g))
            if r_ is not None:
                recs[g] = _plain(r_)
        if self.group not in recs:
            self._say("Find canopy", "The source polygon was not found.", warn=True)
            return
        if self._listed_key != self._scope_key():
            # the list was made for other images (the root was changed since)
            # or for the outline as it was: made again first
            self._start_after_scan = True
            self._refresh_targets()
            return
        targets = []
        for i in range(self.target_list.count()):
            it = self.target_list.item(i)
            if it.checkState() == QtCore.Qt.Checked and it.data(QtCore.Qt.UserRole):
                t = dict(it.data(QtCore.Qt.UserRole))
                t["ax"] = ax_for(self.pt, t["fp"], t.get("project"), t.get("external"))
                targets.append(t)
        if not targets:
            self._say("Find canopy", "No image to search: no raw frame of the folder is near this crown."
                      if self.quiet else "Tick at least one image to search.")
            return
        src_ax = ax_for(self.pt, sfp)
        cfg = self.cfg()
        CF.set_dsm_hint(cfg)          # raw frames' height from the DSM: no neighbour frames downloaded
        cfg["bands"] = match_bands(src_ax, CF.file_band_count(sfp))
        jobs = []
        for g in [self.group] + [g for g in groups if g != self.group]:
            if g not in recs:
                continue
            gfp = self.crown_source(g)
            job = {"group": g, "rec": recs[g], "targets": targets if g == self.group else None}
            if _norm(gfp) != _norm(sfp):
                gax = ax_for(self.pt, gfp)
                job.update(source_fp=gfp, source_ax=gax, bands=match_bands(gax, CF.file_band_count(gfp)))
            jobs.append(job)
        self._redraw, self._redraw_note = None, ""
        if self.cb_redraw.isChecked() and not self.quiet and not self.annotator_mode:
            n = sum(len(j["targets"]) if j["targets"] is not None else len(self._candidate_targets()) for j in jobs)
            self._redraw = self._ask_redraw(len(jobs), n)
            if self._redraw is None:
                return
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
        self._src_fps = {j["group"]: j.get("source_fp") or sfp for j in jobs}
        self.worker = CanopyFindWorker(sfp, jobs, src_ax, cfg, scan, self)
        if cfg.get("ortho_shift"):
            self.worker.neighbours_of = self._project_neighbours(sfp)
        self.worker.progress.connect(self._on_progress)
        self.worker.source_ready.connect(self._on_source)
        self.worker.result.connect(self._on_result)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished.connect(self._on_finished)
        self.btn_find.setEnabled(False); self.btn_stop.setEnabled(True)
        self.progress.setRange(0, max(1, len(targets))); self.progress.setValue(0)
        self._t0 = time.perf_counter()
        self._finish_pending, self._finish_seen = self.worker, None       # busy() until _on_finished has run
        self.worker.start()

    def stop(self):
        if self.worker is not None:
            self.worker.cancel()
        if self.redraw_worker is not None:
            self.redraw_worker.cancel()

    # ---------------- the crowns drawn again by Claude ----------------
    def _show_key(self):
        from .crown_annotator_dialog import connection
        self.btn_key.setText("Claude: API key…" if connection()[0] == "api" else "Claude: my login…")
        self.btn_key.setToolTip("How Claude is reached. Click to give an API key, sign in or test it.")

    def _ask_redraw(self, crowns, n):
        """(client, model) when the user agrees to the price, else None."""
        from . import crown_annotator as ca, crown_redraw as CR
        from .crown_annotator_dialog import connect
        model, client = self.redraw_model.currentData(), connect(self.pt, self)
        self._show_key()
        if client is None:
            return None
        d = CR.estimate(n, model, crowns)
        login = isinstance(client, ca.CliClient)
        price = "" if d is None else (f" That is about ${max(d, 0.01):.2f} at API prices"
                                      + (", counted on your Claude plan." if login else "."))
        ans = QtWidgets.QMessageBox.question(
            self, "Correct the registration with Claude",
            f"{crowns} crown{'s' * (crowns != 1)} on up to {n} image{'s' * (n != 1)} in all: a close-up of each is "
            f"sent to Claude ({self.redraw_model.currentText()}) after the search, "
            f"with your {'Claude login' if login else 'API key'}.{price}\n\nStart?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.Yes)
        return (client, model) if ans == QtWidgets.QMessageBox.Yes else None

    def _waits_for_redraw(self, r, t):
        """This result is saved after Claude has drawn it again."""
        return self._redraw is not None and r.has_polygon and not self._is_raw_frame_result(r)

    def _start_redraw(self):
        """After the search: True when crowns are being drawn again (_redraw_ended goes on from there)."""
        if self._redraw is None or getattr(self.worker, "_cancelled", False):
            return False
        from . import crown_annotator as ca, crown_redraw as CR
        client, model = self._redraw
        crowns, kept = {}, 0
        for r, t, _s in self.results:
            g = str(t.get("group", self.group))
            ctx = self.ctxs.get(t.get("group", self.group))
            if ctx is None or t.get("rejected") or not self._waits_for_redraw(r, t):
                continue
            if (self.cb_save.isChecked() and not self.cb_replace.isChecked() and not t.get("external")
                    and existing_record(self.pt, t.get("group", self.group), t["fp"])[1] is not None):
                kept += 1                 # it would not be saved: not paid for
                continue
            tg = self._frame_of(r, t)
            if tg is None:
                continue
            P = np.asarray(r.raw_pts, np.float64).reshape(-1, 2)
            if g not in crowns:
                S = np.asarray(ctx.raw_pts, np.float64).reshape(-1, 2)
                crowns[g] = CR.Crown(g, ctx.fp, ctx.ax or {}, S, float(np.mean(CF.gsd_m(ctx.geo, *S.mean(axis=0)))),
                                     display_bands(self.pt, ctx.fp, ctx.ax), ca.parse_date(ctx.fp))
            ax = t.get("ax") or {}
            crowns[g].targets.append(CR.Target(r, t["fp"], ax, P, float(np.mean(CF.gsd_m(tg, *P.mean(axis=0)))),
                                               display_bands(self.pt, t["fp"], ax), ca.parse_date(t["fp"])))
        self._redraw_note = (f"{kept} already saved and left alone (tick Replace an existing polygon to draw them "
                             "again)") if kept else ""
        if not crowns:
            return False
        pf = getattr(self.pt, "project_folder", None)
        w = self.redraw_worker = ClaudeWorker(functools.partial(
            CR.run, self.frames.read, list(crowns.values()), client, model,
            cache_dir=os.path.join(pf, "crown_redraw_cache") if pf else ""), self)
        w.progress.connect(self._redraw_progress)
        w.answered.connect(self._take_redrawn)
        w.ended.connect(self._redraw_ended)
        self.btn_find.setEnabled(False); self.btn_stop.setEnabled(True)
        w.start()
        return True

    @staticmethod
    def _frame_of(r, t):
        return r.extra.get("frame") or CF.frame_for(t["fp"], fetch_missing=False, ax=t.get("ax") or {})

    def _redraw_progress(self, i, n, cost):
        self.progress.setRange(0, max(1, n))
        self.progress.setValue(i)
        self.progress.setFormat(f"Claude draws the crowns again: {i} / {n}, ${cost:.2f}")

    def _take_redrawn(self):
        """What Claude has answered so far, put into its rows."""
        w = self.redraw_worker
        while w is not None and w.got:
            d = w.got.pop(0)
            row = next((i for i, x in enumerate(self.results) if x[0] is d.key), None)
            if row is None:
                continue                  # another search is on screen
            r, t, _s = self.results[row]
            if t.get("rejected") or r.extra.get("moved"):
                continue                  # the user has decided meanwhile
            self._apply_redrawn(r, t, d, self._redraw[1])
            self._add_row(row, row=row)
            it = self.table.item(row, 3)
            if it is not None:
                it.setToolTip(r.message)
            self._update_row(row)

    def _apply_redrawn(self, r, t, d, model):
        before = {"status": r.status, "raw_pts": r.raw_pts, "record_points": r.record_points,
                  "image_ref_size": r.image_ref_size}
        P0, tg = np.asarray(r.raw_pts, np.float64).reshape(-1, 2), self._frame_of(r, t)
        try:
            gx, gy = CF.gsd_m(tg, *P0.mean(axis=0))
        except Exception:
            gx = gy = 1.0
        info = {"status": d.status, "model": model, "drawn": False, "moved_m": 0.0, "area_m2": None, "check": d.check,
                "leaf_cover": d.cover}
        r.extra["redrawn"], note = info, d.note
        if d.status == "gone":
            r.extra["before_redraw"], r.status = before, "gone"
        elif d.pts is not None:
            P = np.asarray(d.pts, np.float64).reshape(-1, 2)
            pts, ref, inside = tg.to_record(P)
            if inside:
                r.extra["before_redraw"] = before
                area = lambda q: float(abs(np.dot(q[:, 0], np.roll(q[:, 1], 1)) - np.dot(q[:, 1], np.roll(q[:, 0], 1)))) / 2
                mid = lambda q: (q.min(axis=0) + q.max(axis=0)) / 2.0
                step = mid(P) - mid(P0)
                moved = float(np.hypot(step[0] * gx, step[1] * gy))
                size = area(P) / max(area(P0), 1e-9)
                info.update(drawn=True, moved_m=round(moved, 2), area_m2=round(area(P) * gx * gy, 1))
                r.raw_pts, r.record_points, r.image_ref_size, r.status = P, pts, ref, "found"
                if moved > 3.0 and 0.6 < size < 1.6:
                    # the registration lay on another tree: the aligned crops follow
                    if r.q2raw is not None:
                        q = np.array(r.q2raw, np.float64)
                        q[:, 2] += step
                        r.q2raw = q
                    if r.square is not None:
                        r.square = tuple(float(v) + float(step[k % 2]) for k, v in enumerate(r.square))
                if r.geo_pts is not None:
                    o = P.mean(axis=0) - np.asarray(r.geo_pts, np.float64).reshape(-1, 2).mean(axis=0)
                    r.offset_px, r.offset_m = (float(o[0]), float(o[1])), float(np.hypot(o[0] * gx, o[1] * gy))
                note = f"drawn again {moved:.1f} m from the registered outline"
        r.message = f"Claude: {d.status}" + (f" -- CHECK: {d.check}" if d.check else "") + (f", {note}" if note else "") + (f" | {r.message}" if r.message else "")

    @staticmethod
    def _redraw_properties(r):
        d = r.extra.get("redrawn")
        if not d:
            return None
        cover = {} if d["leaf_cover"] is None else {"redraw leaf cover": d["leaf_cover"]}
        return {"redraw status": d["status"], **cover, "redraw model": d["model"]}

    def _save_waiting(self):
        """Save what _on_result would have saved but for the redraw. Returns the images."""
        fps = []
        if self._redraw is None or not self.cb_save.isChecked():
            return fps
        for i, (r, t, saved) in enumerate(self.results):
            if (saved or t.get("external") or t.get("rejected") or r.status not in SAVABLE
                    or not self._waits_for_redraw(r, t)):
                continue
            g = t.get("group", self.group)
            st = save_found_record(self.pt, g, t["fp"], r.record_points, r.image_ref_size,
                                   getattr(self.ctxs.get(g, self.ctx), "shape_type", "polygon"),
                                   self.cb_replace.isChecked(), self._redraw_properties(r))
            self.results[i][2] = st
            if st in ("saved", "replaced"):
                fps.append(t["fp"])
            self._update_row(i)
        self._saved_fps += fps
        return fps

    def _write_redraw_table(self):
        """<project>/crown_redraw.csv: what Claude said of each crown on each image, the dates a tree was gone too."""
        import csv
        from . import crown_annotator as ca, crown_redraw as CR
        pf = getattr(self.pt, "project_folder", None)
        rows = [(r, t, r.extra["redrawn"]) for r, t, _s in self.results if r.extra.get("redrawn")]
        if not pf or not rows:
            return
        path = os.path.join(pf, "crown_redraw.csv")
        cols = ["crown", "image", "date", "status", "leaf_cover", "drawn_again", "area_m2", "moved_m", "check", "model"]
        kept = {}
        try:
            if os.path.isfile(path):
                with open(path, newline="", encoding="utf-8-sig") as fh:
                    kept = {(d.get("crown"), d.get("image")): d for d in csv.DictReader(fh)}
            for r, t, d in rows:
                k = (str(t.get("group", self.group)), os.path.basename(t["fp"]))
                date = ca.parse_date(t["fp"])
                kept[k] = {"crown": k[0], "image": k[1], "date": CR.date_text(date) if date else "",
                           "status": d["status"], "leaf_cover": "" if d["leaf_cover"] is None else d["leaf_cover"],
                           "drawn_again": "yes" if d["drawn"] else "no",
                           "area_m2": "" if d["area_m2"] is None else d["area_m2"], "moved_m": d["moved_m"], "check": d["check"],
                           "model": d["model"]}
            with open(path + ".tmp", "w", newline="", encoding="utf-8-sig") as fh:
                w = csv.DictWriter(fh, cols, extrasaction="ignore")
                w.writeheader()
                w.writerows(sorted(kept.values(), key=lambda d: (d["crown"] or "", d["date"] or "", d["image"] or "")))
            os.replace(path + ".tmp", path)
        except (OSError, csv.Error) as e:
            logging.warning("[canopy_finder] %s was not written: %s", path, e)

    def _redraw_ended(self, rep):
        if self.redraw_worker is None or self.sender() is not self.redraw_worker:
            return
        self._take_redrawn()
        self.redraw_worker = None
        self.btn_find.setEnabled(True); self.btn_stop.setEnabled(False)
        gone = sum(1 for r, _t, _s in self.results if r.status == "gone")
        note = f"Claude drew {rep.drawn} again" + (f", {gone} gone" if gone else "") + f", ${rep.cost:.2f}"
        self._redraw_note = "; ".join(x for x in (note, self._redraw_note) if x)
        self._write_redraw_table()
        self._after_search()
        why = rep.problem or (f"{rep.failed[0][0]}: {rep.failed[0][1]}" if rep.failed else "")
        if why:
            self._say("Find canopy", "Claude did not answer for every crown. Those keep the outline Find canopy "
                                     f"gave them.\n\n{why}", warn=True)

    def _project_neighbours(self, sfp):
        """The project's crowns outlined on the source `sfp` and on the images
        to search (ProjectNeighbours: indexed here, on the GUI thread, without
        reading a file; the worker reads the few it needs)."""
        return ProjectNeighbours(self.pt, sfp, [t["fp"] for t in self._candidate_targets()])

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
                and not defer and not self._waits_for_redraw(r, t)):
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
                    self.clear_overlays(again=True)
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
            QtCore.QTimer.singleShot(0, lambda: (self.clear_overlays(again=True), self.overlay_frames(frames)))

    def use_frame(self, row):
        """"Use this frame" (browser / table): the choice (choose_frame), and
        -- with a DSM and an orthomosaic -- that frame alone laid over the
        orthomosaic (earlier overlays are cleared)."""
        n0 = len(self._saved_fps)
        out = self.choose_frame(row)
        new = list(self._saved_fps[n0:])
        if new:
            # saved in memory only until the next save of anything else, and
            # not drawn in the grid
            refresh_after_save(self.pt, new, None if self.annotator_mode
                               else [(fp, self.group_of(row)) for fp in new])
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
        d = r.extra.get("redrawn")
        if d and d["drawn"]:
            return f"{d['status']} (drawn by Claude)" + (", check" if d["check"] else "")
        if d and d["check"]:
            return "tree gone (Claude), check"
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
                refresh_after_save(self.pt, [t["fp"]], pairs=[(t["fp"], self.group_of(row))])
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
                anchored = np.asarray(r.geo_pts) + med
                pts, ref, inside = tg.to_record(anchored)
                if not inside:
                    continue            # (its outline was moved there all the same, its record not)
                r.raw_pts = anchored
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
        if self._finish_pending is not None and self.sender() is self._finish_pending:
            # the end of THIS search (not of an abandoned one arriving while
            # the next runs). By the sender, not isRunning(): a thread emits
            # `finished` before it stops running, and the UI thread can get
            # here first -- the search then stayed "busy" for ever
            self._finish_pending = None
            self._finish_seen = None
        self.btn_find.setEnabled(True); self.btn_stop.setEnabled(False)
        if getattr(self, "_skip_post", False):
            self._skip_post = False           # abandoned: another crown is on screen
            return
        if self._closed:
            # the window was closed while searching: what was saved is written
            # and drawn; no viewer is moved, no browser, overlay or stitch made
            self._save_waiting()
            if getattr(self, "_saved_fps", None):
                refresh_after_save(self.pt, self._saved_fps)
            return
        if not self._start_redraw():
            self._after_search()

    def _after_search(self):
        """The end of a search, after the crowns were drawn again if they were to be."""
        self._save_waiting()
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
                                f"{time.perf_counter() - getattr(self, '_t0', time.perf_counter()):.1f} s"
                                + (f" ({self._redraw_note})" if self._redraw_note else ""))
        if getattr(self, "_saved_fps", None):
            refresh_after_save(self.pt, self._saved_fps)
        # every crown of the run selected in the viewers that show it (and zoomed
        # onto, with the option on) -- also where it was already there or was
        # not saved: selected only where it had just been saved, the crown was
        # lost among the others in every other viewer
        self._mark_viewers_shown()
        QtCore.QTimer.singleShot(150, self.zoom_all if self.cb_zoom.isChecked() else self.highlight_crowns)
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
        self.refresh_marks()

    def _drop_overlays_of(self, key):
        """Remove the overlay items (viewer) tagged with `key` (a frame or a stitch),
        and its line in the list over the viewer."""
        keep, was_on = [], []
        for v, it in self._overlays:
            try:
                if it.data(0) == key:
                    if it.scene() is not None:
                        it.scene().removeItem(it)
                    if v not in was_on:
                        was_on.append(v)
                    continue
            except RuntimeError:
                continue
            keep.append((v, it))
        self._overlays = keep
        self._overlay_lines_again(was_on)

    def _overlay_lines_again(self, viewers, forget=False):
        """The list over these viewers, after overlays were taken off them
        (`forget`: also which of them were unticked)."""
        import sip
        for v in viewers:
            box = None if sip.isdeleted(v) else getattr(v, "_cf_overlay_box", None)
            if box is not None and not sip.isdeleted(box):
                if forget and id(self) in box.laid:
                    box.off.difference_update(box.laid[id(self)][1])
                self._overlay_ticks(v)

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
        self._scan_key = None
        self._start_after_scan = False
        self._start_pending = False
        self._retry_gen += 1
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

    #: how long busy() waits for the end of a finished search to be handled
    FINISH_WAIT_S = 10.0

    def busy(self):
        if getattr(self, "_start_pending", False) or self._start_after_scan or self._stitch_waiting \
                or self.redraw_worker is not None:
            return True
        w = getattr(self, "_finish_pending", None)
        if w is not None:
            # a search whose thread has ended is not over: its results are
            # handled (and its stitch started) when the UI thread gets to
            # _on_finished. Going by the thread alone, the Annotator saw "not
            # busy" in between and took the crown for done (a loaded machine
            # widened that gap from microseconds to 0.2 s, 2026-12-21)
            if not w.isFinished():
                return True
            now = time.monotonic()
            if self._finish_seen is None:
                self._finish_seen = now
            if now - self._finish_seen < self.FINISH_WAIT_S:
                return True
            # its end never arrived (it should always): not busy for ever
            logging.warning("[canopy_finder] the end of a search was not handled within %.0f s",
                            self.FINISH_WAIT_S)
            self._finish_pending = self._finish_seen = None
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
            tgt = d.get("target") or {"external": True}
            ax = ax_for(self.pt, fp, tgt.get("project"), tgt.get("external"))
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
        img = qimage_from_u8(res["rgba"], 4)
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

    def _shown_crowns(self, only=None):
        """[(viewer, [(group, points, ref, row or None)])]: this run's crowns in
        the viewers on screen -- a searched crown on the image it was searched
        from (row None) and every result with an outline (not rejected, not on
        an external image). `only`: just these viewers."""
        out = {}

        def add(fp, group, pts, ref, row):
            v = live_viewer_for(self.pt, fp)
            if v is None or pts is None or not len(pts):
                return
            if only is not None and not any(v is o for o in only):
                return
            out.setdefault(id(v), (v, []))[1].append((group, pts, ref or {}, row))
        recs = getattr(self, "_src_recs", None)
        if not recs and self._src_rec is not None:
            recs = {self.group: self._src_rec}
        for g, rec in (recs or {}).items():
            if rec is not None:
                # (the image of the RUN: the source may have been changed since)
                add(self._src_fps.get(g) or self.crown_source(g), g, rec.get("points"),
                    rec.get("image_ref_size"), None)
        for i, (r, t, _saved) in enumerate(self.results):
            if r.has_polygon and not t.get("external") and not t.get("rejected"):
                pts, ref = self._result_record_space(r)
                add(r.target_fp, self.group_of(i), pts, ref, i)
        return list(out.values())

    def _mark_viewers_shown(self):
        """The viewers on screen show their images as far as this window is
        concerned: a redraw of the same image is not a change of root."""
        for w in getattr(self.pt, "viewer_widgets", []) or []:
            v = w.get("viewer") if isinstance(w, dict) else None
            fp = getattr(getattr(v, "image_data", None), "filepath", None) if v is not None else None
            if fp:
                try:
                    v._canopy_finder_fp = _norm(fp)
                except Exception:
                    pass

    def zoom_all(self, only=None):
        """Every viewer on screen that shows a crown of this run -- on the image
        it was searched from, or where it has an outline -- is zoomed onto it
        (onto all of them, when it shows several) and has it selected
        (highlight_crowns); a dashed, draggable outline is drawn for a result
        that is not saved. `only`: just these viewers."""
        self._clear_temp_items(only)
        for v, crowns in self._shown_crowns(only):
            xs, ys = [], []
            for _g, pts, ref, row in crowns:
                poly = record_scene_polygon(v, pts, ref)
                if poly is None or poly.isEmpty():
                    continue
                for k in range(poly.count()):
                    xs.append(poly.at(k).x()); ys.append(poly.at(k).y())
                if row is not None and self.results[row][2] not in ("saved", "replaced", "browser"):
                    self._add_temp_outline(v, pts, ref, self.results[row][0].status, row)
            if xs:
                zoom_viewer_to_rect(self.pt, v, QtCore.QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)))
        if only is None:
            self._mark_viewers_shown()
        self.highlight_crowns(only)

    def highlight_crowns(self, only=None):
        """Select this run's crowns in the viewers on screen: the searched crown
        on its own image and, on every image where it has an outline, the
        polygon the project holds there (saved now, saved before, or left as it
        was). Selected only where it had just been saved, the crown could not
        be told from the others in the other viewers -- in none of them after
        a Save all that found every image already holding it."""
        if getattr(self, "annotator_mode", False):
            return                  # the Annotator keeps its own selection
        pairs = []
        for v, crowns in self._shown_crowns(only):
            fp = getattr(getattr(v, "image_data", None), "filepath", None)
            for g in dict.fromkeys(c[0] for c in crowns):
                if fp and existing_record(self.pt, g, fp)[1] is not None:
                    pairs.append((fp, g))
        if pairs:
            highlight_saved(self.pt, pairs)

    def viewer_drawn(self, viewer, fp=None):
        """ProjectTab finished drawing the crowns of `viewer` (showing `fp`).
        A viewer that has come to ANOTHER image since this window last showed
        its crowns -- the root was changed -- gets the run's crowns selected
        and, with "Zoom the viewers to the crown" on, is zoomed onto them: a
        crown searched over every root is found again on each root, not lost
        among the root's other crowns. A redraw of the same image (a save, an
        edit) changes nothing; nor does anything once this window is closed."""
        if self._mark_colors and self._marks_on():
            self._mark_viewers([viewer])        # its crowns are new items: marked again
        if not self.results or not self.isVisible():
            return
        cur = _norm(getattr(getattr(viewer, "image_data", None), "filepath", None))
        if not cur or (fp is not None and _norm(fp) != cur):
            return
        if getattr(viewer, "_canopy_finder_fp", None) == cur:
            return
        viewer._canopy_finder_fp = cur
        if not any(v is viewer for v in self._follow_viewers):
            self._follow_viewers.append(viewer)
        self._follow_timer.start(200)       # one pass for all the viewers of the root

    def _follow_viewers_now(self):
        viewers, self._follow_viewers = self._follow_viewers, []
        nav = getattr(self, "_crown_nav", None)
        if nav is not None and time.monotonic() < nav["until"]:
            return                  # the grid is on its way to a crown picked in the list
        live = []
        for v in viewers:
            try:
                if getattr(v, "image_data", None) is not None and v.scene() is not None:
                    live.append(v)
            except RuntimeError:
                pass                # the viewer is gone
        if not live or not self.results or (self.worker is not None and self.worker.isRunning()):
            return
        if self.cb_zoom.isChecked():
            self.zoom_all(only=live)
        else:
            self.highlight_crowns(only=live)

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
            g = CF.frame_for(r.target_fp, fetch_missing=False, ax=t.get("ax") or ax_for(self.pt, r.target_fp, t.get("project"), t.get("external")))
            r.raw_pts = g.from_record({"points": pts, "coord_space": "image", "image_ref_size": r.image_ref_size})
        except Exception:
            logging.debug("[canopy_finder] moved outline -> raw failed", exc_info=True)
        r.extra["moved"] = True
        self.crown_moved(row)
        if self.browser is not None and self.browser.isVisible():
            self.browser.result_changed(row)

    def temp_outline_follow(self, row):
        """Result `row` was edited in the canopy browser: its dashed outline in
        the grid takes the new shape (it used to stay where the search had put
        it until the crown was saved)."""
        if row is None or not (0 <= row < len(self.results)):
            return 0
        r = self.results[row][0]
        if r.record_points is None or not r.image_ref_size:
            return 0
        n = 0
        for v, it in self._temp_items:
            if getattr(it, "row", None) != row:
                continue
            try:
                poly = record_scene_polygon(v, r.record_points, r.image_ref_size)
                if poly is None or poly.isEmpty():
                    continue
                it.setPos(0, 0)
                it.setPolygon(poly)
                n += 1
            except RuntimeError:            # the viewer or the item is gone
                pass
        return n

    def _clear_temp_items(self, only=None):
        """Remove the dashed outlines (`only`: those of these viewers)."""
        keep = []
        for v, item in self._temp_items:
            if only is not None and not any(v is o for o in only):
                keep.append((v, item))
                continue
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
        self._temp_items = keep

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
                               self.cb_replace.isChecked() if replace is None else replace,
                               self._redraw_properties(r))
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
            if self.results:
                self.zoom_all()
            if ask:
                QtWidgets.QMessageBox.information(self, "Save all", "Nothing left to save.")
                self._check_after_save(0)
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
                                   getattr(self.ctx_of(i), "shape_type", "polygon"), replace,
                                   self._redraw_properties(r))
            self.results[i][2] = st
            self._update_row(i)
            if st in ("saved", "replaced"):
                fps.append(t["fp"]); n += 1
        if fps:
            refresh_after_save(self.pt, fps)
        # every viewer on its crown with the crown selected, whatever was saved:
        # also where the image already held it and it was left as it was
        self.zoom_all()
        self._set_result_buttons()
        if self.browser is not None and self.browser.isVisible():
            self.browser.refresh_page()
        if ask:
            self._check_after_save(n)
        return n

    # ---------------- which crowns are on which images ----------------
    def coverage_scope(self, groups=None, whole=False):
        """([(crown, the image it was drawn on)], [images]) of the check:
        `groups` (default: every crown of the Polygons list) against this
        project's images of the search scope and those of the last search --
        or, `whole`, against every image of the project whatever the scope
        (is the crown found EVERYWHERE: the marks, the "Missing crowns" button)."""
        if groups is None:
            groups = self.crowns.names()
        crowns, seen = [], set()
        for g in groups:
            fp = self._src_fps.get(g) or self.crown_source(g)
            if fp and g not in seen:
                seen.add(g)
                crowns.append((g, fp))
        roots = {_norm(fp): rn for fp, rn in project_files(self.pt)}
        files = []
        if whole:
            files = [fp for fp, _rn in project_files(self.pt)]
        elif not self.rb_ext.isChecked():
            files = [fp for fp, _rn in project_files(self.pt)] if self.rb_project.isChecked() \
                else list(current_root_files(self.pt))
        files += [t["fp"] for _r, t, _s in self.results if not t.get("external")]
        images, got = [], set()
        for fp in files:
            if _norm(fp) not in got:
                got.add(_norm(fp))
                images.append({"fp": fp, "root": roots.get(_norm(fp), "")})
        return crowns, images

    def check_coverage(self, groups=None, auto=False, saved=None):
        """Which crowns are saved on which images, and which are missing where
        (crown_coverage, off the UI thread: it reads image headers); the
        result is shown in the check window. `auto` (after Save all): the
        window is opened only when something is missing. True when started."""
        if self.quiet or not self.source_fp():
            return False
        # asked for (the buttons): every image of the project; after Save all:
        # the images of the search
        crowns, images = self.coverage_scope(groups, whole=not auto)
        if not crowns or not images:
            if not auto:
                self._say("Missing crowns", "There is no crown to check." if not crowns else
                          "There is no image of this project to look in.")
            return False
        w = self.cover_worker
        if w is not None and w.isRunning():
            w.cancel()
        inp = coverage_inputs(self.pt, crowns, images, self.results, group_of=self.group_of)
        inp["ax_of"] = lambda fp, pt=self.pt: ax_for(pt, fp)
        self._cover_gen += 1
        gen = self._cover_gen
        self.cover_worker = CoverageWorker(inp)
        self.cover_worker.done.connect(
            lambda out, gen=gen, groups=groups, auto=auto, saved=saved: self._on_coverage(out, gen, groups, auto, saved))
        if not auto:
            self.progress.setFormat("checking which crowns are on which images\u2026")
        self.cover_worker.start()
        return True

    def _check_after_save(self, n_saved):
        """After Save all: the crowns of this search that are still missing somewhere."""
        if self.quiet or self.annotator_mode or not self.results:
            return
        try:
            groups = list(dict.fromkeys(self.group_of(i) for i in range(len(self.results))))
            self.check_coverage(groups=groups, auto=True, saved=n_saved)
        except Exception:
            logging.exception("[canopy_finder] the check after Save all failed")

    def _on_coverage(self, out, gen, groups, auto, saved):
        if gen != self._cover_gen or self._closed:
            return
        if not out or out.get("error"):
            msg = "the check of the crowns failed" + (f": {out['error']}" if out and out.get("error") else "")
            self.progress.setFormat(msg)
            if not auto:
                self._say("Missing crowns", msg[0].upper() + msg[1:] + ".", warn=True)
            return
        self.coverage = out
        self.progress.setFormat((f"{saved} saved \u00b7 " if auto and saved is not None else "")
                                + coverage_summary(out))
        missing = out["counts"]["incomplete"]
        win = self.coverage_win
        if auto and not missing and (win is None or not win.isVisible()):
            return                      # nothing missing: the line above says so, no window
        from .canopy_browser import CoverageWindow
        if win is None:
            win = self.coverage_win = CoverageWindow(self)
        win.set_coverage(out, groups, show="missing" if (auto and missing) else None)
        win.show()
        win.raise_()
        if not auto:
            win.activateWindow()

    # ---------------- the crowns already found, marked ----------------
    def refresh_marks(self, delay_ms=500):
        """Look again, soon, at which crowns of the list are already found (a
        save, a rejection, a search, another source image): refresh_marks ->
        the check off the UI thread -> the list and the viewers."""
        if self.quiet or self.annotator_mode or self._closed or not self.cb_marks.isChecked():
            return
        self._marks_timer.start(int(delay_ms))

    def _run_marks(self):
        if self.quiet or self.annotator_mode or self._closed or not self.cb_marks.isChecked() \
                or not self.isVisible():
            return
        w = self.marks_worker
        if w is not None and w.isRunning():
            self._marks_again = True            # once more when this pass ends
            return
        try:
            crowns, images = self.coverage_scope(None, whole=True)
            if not crowns or not images:
                self._set_marks(None)
                return
            inp = coverage_inputs(self.pt, crowns, images, self.results, group_of=self.group_of)
        except Exception:
            logging.exception("[canopy_finder] the marks of the crowns already found failed")
            return
        inp["ax_of"] = lambda fp, pt=self.pt: ax_for(pt, fp)
        self._marks_gen += 1
        gen = self._marks_gen
        self.marks_worker = CoverageWorker(inp)
        self.marks_worker.done.connect(lambda out, gen=gen: self._on_marks(out, gen))
        self.marks_worker.start()

    def _on_marks(self, out, gen):
        if gen != self._marks_gen or self._closed:
            return
        if out and not out.get("error"):
            self._set_marks(out)
        if self._marks_again:
            self._marks_again = False
            self._marks_timer.start(300)

    def _set_marks(self, cov):
        """The marks of a check (None: none), in the list and in the viewers."""
        self.marks = crown_marks(cov) if cov else {}
        self._mark_colors = {g: QtGui.QColor(*CROWN_MARKS[m["state"]][1]) for g, m in self.marks.items()
                             if CROWN_MARKS[m["state"]][1] is not None}
        n = sum(1 for m in self.marks.values() if m["missing"])
        self.btn_missing.setText(f"Missing crowns\u2026 ({n:,})" if n else "Missing crowns\u2026")
        self._mark_list()
        self._mark_viewers()

    def _marks_on(self):
        return bool(self.marks) and self.cb_marks.isChecked() and not self._closed \
            and not self.quiet and not self.annotator_mode

    def mark_text(self, group):
        """What the mark of a crown says ("" when it has none)."""
        m = self.marks.get(group)
        if not m:
            return ""
        text = CROWN_MARKS[m["state"]][2].format(n=len(m["missing"]), saved=m["saved"])
        if m["missing"]:
            text += ":\n" + "\n".join(m["missing"][:12]) + ("\n\u2026" if len(m["missing"]) > 12 else "")
        return text[0].upper() + text[1:]

    def _mark_list(self):
        """The dot and the tooltip of every row of the Polygons list."""
        lw = self.group_list
        on = self._marks_on()
        for i in range(lw.count()):
            it = lw.item(i)
            g = it.data(QtCore.Qt.UserRole)
            m = self.marks.get(g) if on else None
            it.setIcon(mark_icon(m["state"]) if m else QtGui.QIcon())
            it.setToolTip("\n".join(x for x in (self._row_tips.get(g), self.mark_text(g) if m else "") if x))

    def _mark_viewers(self, viewers=None):
        """The outline colour of the marked crowns in the viewers on screen
        (`viewers`: only these). Off, or the window closed: every mark taken back."""
        colors = self._mark_colors if self._marks_on() else {}
        if viewers is None:
            viewers = [w.get("viewer") for w in (getattr(self.pt, "viewer_widgets", None) or [])]
        for v in viewers:
            try:
                if v is not None and hasattr(v, "apply_polygon_marks"):
                    v.apply_polygon_marks(colors)
            except RuntimeError:
                pass                            # a viewer deleted meanwhile

    def _marks_toggled(self, on):
        try:
            QtCore.QSettings(*SETTINGS_ID).setValue("canopy_finder/mark_found", "true" if on else "false")
        except Exception:
            pass
        self._mark_list()
        self._mark_viewers()
        if on:
            self.refresh_marks(0)

    def select_only(self, groups):
        """Select exactly these crowns in the list (the next Find searches
        them). Returns how many of them the list holds."""
        want = set(groups).intersection(self.crowns.names())
        if want:
            self._ask_for(want)
            self.crowns.select(want)
        return len(want)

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
                                              saved={r.target_fp: s_ for r, _t, s_ in mine},
                                              bands_of=lambda fp: display_bands(self.pt, fp))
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

    def showEvent(self, ev):
        self._closed = False
        super().showEvent(ev)
        self.refresh_marks(300)

    def reject(self):
        """Esc: the window is CLOSED (closeEvent), not only hidden. Hidden, its
        search went on, and at the end opened the browser and moved the
        viewers of a window no longer there."""
        if self._rejecting:
            return super().reject()         # (QDialog.closeEvent ends here)
        self.close()

    def closeEvent(self, ev):
        self._rejecting = True
        try:
            # the search's last signals arrive AFTER this (queued): they must
            # not open the browser, zoom the viewers, overlay or stitch
            self._closed = True
            self._retry_gen += 1
            self._start_after_scan = False
            self._start_pending = False
            self._stitch_gen += 1
            self._stitch_waiting = False
            self._scan_key = None
            self.stop()
            if self.scan_worker is not None:
                self.scan_worker.cancel()
                self.scan_worker.wait(3000)
            if self.worker is not None:
                self.worker.wait(3000)
            if self.redraw_worker is not None:
                # what Claude has answered is kept; the other crowns keep the registered outline
                self.redraw_worker.wait(3000)
                self._take_redrawn()
                self.redraw_worker = None
                self._write_redraw_table()
                if self._save_waiting():
                    refresh_after_save(self.pt, self._saved_fps)
            if self.overlay_worker is not None:
                try:
                    self.overlay_worker.cancel()
                except Exception:
                    pass
                self.overlay_worker.wait(5000)
            if self.stitch_worker is not None:
                self.stitch_worker.cancel()
                self.stitch_worker.wait(5000)
            self._cover_gen += 1
            if self.cover_worker is not None:
                self.cover_worker.cancel()
                self.cover_worker.wait(3000)
            self._marks_gen += 1
            self._marks_timer.stop()
            if self.marks_worker is not None:
                self.marks_worker.cancel()
                self.marks_worker.wait(3000)
            self._mark_viewers()                # (closed: the viewers get their usual colours back)
            if self.coverage_win is not None:
                self.coverage_win.close()
            self._clear_temp_items()
            self.clear_overlays()
            super().closeEvent(ev)
        finally:
            self._rejecting = False


def show_in_grid(pt, fp, points, ref, _tries=0):
    """Zoom the grid viewer showing `fp` onto the crown, loading its root first."""
    v = live_viewer_for(pt, fp)
    if v is not None and getattr(v, "_image", None) is not None:
        own_window.to_front(v)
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
