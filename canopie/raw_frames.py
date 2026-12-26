"""
Raw frames in the Annotator: the Phase One frames nearest the crown on
screen, laid over its orthomosaic at high resolution while you annotate.

Every time the Annotator opens a crown drawn on a georeferenced orthomosaic,
its k nearest raw frames of a chosen folder (EXIF GPS headers only) are
searched through the DSM -- the same search as Find canopy, which runs here
hidden (canopy_finder_dialog.CanopyFinderDialog driven from code) -- and laid
over the orthomosaic's viewer: the crown stitched from those frames, and / or
each frame, at the frames' own pixel (~6 mm on a Phase One frame) or 1-2 cm.
The canopy browser opens on the matches, and a crown moved there moves its
frame and the overlays.

What is kept on disk, in the project (the Phase One folder is never written
to; a nearly full disk, 2026-11-27):
  raw_frames.json             the settings below
  raw_frames_placements.json  per crown: where it is in each frame and how each
                              frame was placed (a few KB a crown). A crown
                              opened again, or prepared ahead, is laid over
                              with no search.
Overlays are made when a crown opens (seconds once the frames are local) and
written as GeoTIFFs only on Export.

"Cache the next N crowns" prepares the next crowns in the Annotator's order in
the background: their search (placements) and the reading of their frames
(which Drive then keeps locally), so the next crown opens without waiting.
"Pre-process all crowns" does the same for every crown.
"""
import json
import logging
import os
import time

from PyQt5 import QtCore, QtWidgets

SETTINGS_FILE = "raw_frames.json"
PLACEMENTS_FILE = "raw_frames_placements.json"

#: the pixel choices: label -> metres (None = the frames' own)
RESOLUTIONS = (("frames' own pixel (~6 mm)", None), ("1 cm", 0.01), ("2 cm", 0.02))
MAX_K = 5

DEFAULTS = {
    "folder": "",            # the raw frames (Phase One)
    "dsm": "",               # the surface model the frames are projected on
    "ortho": "",             # the DSM's orthomosaic; "" = the image the crown is drawn on
    "k": 5,                  # nearest frames per crown (1-5)
    "res_m": None,           # the overlays' pixel (None = native)
    "show_stitch": True,     # lay the stitched crown over the mosaic
    "show_frames": False,    # lay each frame over the mosaic
    "follow": True,          # every crown the Annotator opens
    "browser": False,        # open the canopy browser on every crown (else: the Annotator's button)
    "prefetch": True,        # prepare the next crowns in the background
    "prefetch_n": 5,
    "opacity": 100,          # % of the overlays laid over the mosaic (100: the mosaic hidden under them)
    "flight_date": "",       # the flight's date (YYYY-MM-DD); "" = from the frames' EXIF
}


def _norm(fp):
    return os.path.normcase(os.path.abspath(str(fp)))


def _atomic_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    os.replace(tmp, path)


def load_settings(project_folder):
    out = dict(DEFAULTS)
    if project_folder:
        try:
            with open(os.path.join(project_folder, SETTINGS_FILE), encoding="utf-8") as fh:
                out.update({k: v for k, v in json.load(fh).items() if k in DEFAULTS})
        except FileNotFoundError:
            pass
        except Exception:
            logging.info("[raw_frames] settings not read", exc_info=True)
    out["k"] = max(1, min(MAX_K, int(out.get("k") or 5)))
    return out


def save_settings(project_folder, settings):
    if not project_folder:
        return
    try:
        _atomic_json(os.path.join(project_folder, SETTINGS_FILE), {k: settings.get(k) for k in DEFAULTS})
    except Exception:
        logging.warning("[raw_frames] settings not saved", exc_info=True)


def fingerprint(settings):
    """What a crown's placements depend on: a new folder, DSM, mosaic or k
    means searching again."""
    return [_norm(settings.get("folder") or ""), _norm(settings.get("dsm") or ""),
            _norm(settings.get("ortho") or "") if settings.get("ortho") else "", int(settings.get("k") or 5)]


class PlacementStore:
    """<project>/raw_frames_placements.json: per crown (group + the image it is
    drawn on) the placements of its frames (CanopyFinderDialog.placements)."""

    def __init__(self, project_folder):
        self.path = os.path.join(project_folder, PLACEMENTS_FILE) if project_folder else None
        self.data = {"version": 1, "crowns": {}}
        if self.path and os.path.isfile(self.path):
            try:
                with open(self.path, encoding="utf-8") as fh:
                    d = json.load(fh)
                if isinstance(d.get("crowns"), dict):
                    self.data = d
            except Exception:
                logging.warning("[raw_frames] %s not read", self.path, exc_info=True)

    @staticmethod
    def key(group, source_fp):
        return f"{group}|{_norm(source_fp)}"

    def get(self, group, source_fp, fp_, crown=None):
        """The stored frames ([] = searched, no frame near), or None when the
        crown was never searched with these settings -- or its outline on the
        mosaic was moved since (`crown`: crown_hash)."""
        e = self.data["crowns"].get(self.key(group, source_fp))
        if e is None or e.get("fingerprint") != fp_:
            return None
        if crown and e.get("crown") and e["crown"] != crown:
            return None
        return e.get("frames") or []

    def put(self, group, source_fp, fp_, frames, note="", crown=""):
        self.data["crowns"][self.key(group, source_fp)] = {
            "group": str(group), "source": str(source_fp), "fingerprint": fp_, "frames": frames,
            "note": note, "crown": crown, "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
        self.save()

    def save(self):
        if not self.path:
            return
        try:
            _atomic_json(self.path, self.data)
        except Exception:
            logging.warning("[raw_frames] placements not saved", exc_info=True)


def crown_hash(all_polygons, group, fp):
    """The crown's outline on its mosaic, as a short hash: a crown moved or
    reshaped in the viewer is searched again (its frames were matched to the
    old outline)."""
    import hashlib
    try:
        from .annotator import find_record
        _k, rec = find_record(all_polygons, group, fp)
        pts = rec.get("points") if rec is not None else None
        if not pts:
            return ""
        flat = [round(float(v), 2) for p in pts for v in (p if isinstance(p, (list, tuple)) else [p])]
        return hashlib.md5(json.dumps(flat).encode("utf-8")).hexdigest()[:16]
    except Exception:
        logging.info("[raw_frames] crown outline not hashed", exc_info=True)
        return ""


def is_mosaic(fp):
    """A georeferenced GeoTIFF (a crown on it can be looked for in raw frames)."""
    from . import canopy_finder as CF
    try:
        g = CF.frame_for(fp, ax={})
        return g is not None and g.kind == "geotiff" and g.located
    except Exception:
        return False


# ════════════════════════════════════════════════════════════════════════
# The raw frames as a date of the Claude annotator's time series
# ════════════════════════════════════════════════════════════════════════
def exif_date(fp):
    """'YYYY-MM-DD' of a frame's EXIF DateTimeOriginal (its first 256 KB
    only: a Phase One frame is ~55 MB), or ''."""
    import io
    try:
        import exifread
        with open(fp, "rb") as fh:
            head = fh.read(256 * 1024)
        tags = exifread.process_file(io.BytesIO(head), details=False)
        v = tags.get("EXIF DateTimeOriginal") or tags.get("Image DateTime")
        if v:
            d = str(v).strip().split(" ")[0].replace(":", "-")
            if len(d) == 10:
                return d
    except Exception:
        logging.info("[raw_frames] no EXIF date in %s", fp, exc_info=True)
    return ""


def flight_date(settings, store=None):
    """The raw frames' flight date: the one set up, else the EXIF capture date
    of a frame a crown was matched in. '' when neither is known."""
    d = str(settings.get("flight_date") or "").strip()
    if d:
        return d
    for e in ((store.data.get("crowns") or {}).values() if store is not None else []):
        for f in e.get("frames") or []:
            if f.get("raw_pts") and os.path.isfile(str(f.get("target_fp"))):
                d = exif_date(f["target_fp"])
                if d:
                    return d
    return ""


def stitch_for_annotator(pt, settings, group, source_fp, frames, max_side=1024, crop_pad=0.25,
                         context_pad=0.75, cancel=None):
    """The crown `group` drawn on `source_fp`, stitched from its stored
    placements (`frames`, PlacementStore) for the Claude annotator: (rgb uint8,
    crown outline in rgb px), or None. Made only at the pixel the crop sent to
    Claude needs (its ~1.5x crown box over `max_side` px; never finer than the
    frames' own), on a window wide enough (`context_pad`) to match its colours
    to the mosaic dates. Frames rejected in the canopy browser, or placed only
    by GPS, are left out; the best-ranked frame lies on top."""
    import numpy as np
    from . import canopy_finder as CF
    from . import dsm_geometry as DG
    from .annotator import find_record
    from .canopy_finder_dialog import CanopyFinderDialog, ax_for
    if not settings.get("dsm") or not frames:
        return None
    _k, rec = find_record(getattr(pt, "all_polygons", None) or {}, group, source_fp)
    if rec is None:
        return None
    src_geo = CF.frame_for(source_fp, ax=ax_for(pt, source_fp))
    src_pts = src_geo.from_record(rec)
    ortho = settings.get("ortho") or source_fp
    geo = CF.frame_for(ortho, ax={})
    if geo is None or geo.kind != "geotiff":
        return None
    dsm = DG.open_dsm(settings["dsm"])
    import re
    rx = re.compile(r"\(([+-][\d.]+) m E, ([+-][\d.]+) m N")
    rows, user, known = [], {}, {}
    for d in frames:
        t = d.get("target") or {}
        if t.get("rejected") or d.get("raw_pts") is None or d.get("status") not in ("found", "low_score", "geo"):
            continue
        fp = d["target_fp"]
        tg = CF.frame_for(fp, fetch_missing=False, ax=ax_for(pt, fp, t.get("project"), t.get("external")) or {})
        if tg is None or tg.kind != "exif":
            continue
        ex = dict(d.get("extra") or {})
        ex["frame"] = tg
        r = CF.Result(target_fp=fp, status=d["status"], raw_pts=np.asarray(d["raw_pts"], np.float64),
                      score=d.get("score"), extra=ex)
        rows.append(r)
        if d.get("user_shift") is not None:
            user[_norm(fp)] = tuple(d["user_shift"])
        # the frame's alignment as the search measured it (kept in its note):
        # aligning every whole frame again took 68-144 s a crown (BCI, 2026-11-27)
        note = str(ex.get("frame_align") or "")
        m = rx.search(note) if note.startswith(("frame aligned", "frame placed")) else None
        if m:
            known[_norm(fp)] = (float(m.group(1)), float(m.group(2)))
    rows.sort(key=CanopyFinderDialog._frame_rank, reverse=True)
    spec = [{"fp": r.target_fp, "tg": r.extra["frame"], "pts": r.raw_pts, "view_deg": r.extra.get("view_deg"),
             "aligned": _norm(r.target_fp) in known and _norm(r.target_fp) not in user,
             "moved": _norm(r.target_fp) in user or bool(r.extra.get("moved")),
             "matched": _norm(r.target_fp) in known or r.status == "found" or bool(r.extra.get("moved"))}
            for r in rows]
    if not spec:
        return None
    # a frame with its alignment kept is placed from it (no new alignment); one
    # without is aligned now, as the search would
    cfg = {"frame_align": not known or any(_norm(r.target_fp) not in known for r in rows),
           "camera_shift_user": user, "camera_shift": dict(known)}
    if known and cfg["frame_align"]:
        # mixed: only the frames without a kept alignment are aligned again
        user = dict(user)
        for k, v in known.items():
            user.setdefault(k, v)
        cfg["camera_shift_user"] = user
    got = DG.place_frames(spec, ortho, src_geo, src_pts, dsm, settings["dsm"], cfg, cancel=cancel)
    if not got or not got[0]:
        return None
    crown_px = DG.crown_on_mosaic(geo, src_geo, src_pts)
    gsd = float(min(CF.gsd_m(geo, *crown_px.mean(axis=0))))
    span_m = float(np.ptp(crown_px, axis=0).max()) * gsd
    res = DG.stitch_crown(geo, crown_px, got[0], dsm, res_m=(1 + 2 * crop_pad) * span_m / float(max_side),
                          order="given", pad=context_pad, cancel=cancel)
    if res is None or not res["used"]:
        return None
    rgb = np.ascontiguousarray(res["rgba"][..., :3])
    rgb[res["rgba"][..., 3] == 0] = 0                 # unseen ground: no data (left out of the colour match)
    return rgb, (np.asarray(res["crown_px"]) - res["xy"]) / res["step"]


# ════════════════════════════════════════════════════════════════════════
# Set up
# ════════════════════════════════════════════════════════════════════════
class RawFramesSetupDialog(QtWidgets.QDialog):
    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Raw frames: set up")
        self.setWindowFlags(self.windowFlags() & ~QtCore.Qt.WindowContextHelpButtonHint)
        self.s = dict(settings)
        lay = QtWidgets.QVBoxLayout(self)
        intro = QtWidgets.QLabel(
            "The raw frames nearest each crown are found from their GPS headers, matched through the DSM "
            "and laid over the orthomosaic while you annotate. Nothing is written into the frames' folder.")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        f = QtWidgets.QFormLayout()

        def path_row(text, browse):
            w = QtWidgets.QWidget()
            h = QtWidgets.QHBoxLayout(w)
            h.setContentsMargins(0, 0, 0, 0)
            e = QtWidgets.QLineEdit(text or "")
            b = QtWidgets.QPushButton("…")
            b.setFixedWidth(30)
            b.clicked.connect(lambda: browse(e))
            h.addWidget(e, 1)
            h.addWidget(b)
            return w, e
        w, self.folder = path_row(self.s.get("folder"), self._pick_folder)
        f.addRow("Raw frames folder", w)
        w, self.dsm = path_row(self.s.get("dsm"), lambda e: self._pick_tif(e, "The surface model (DSM)"))
        f.addRow("DSM", w)
        w, self.ortho = path_row(self.s.get("ortho"), lambda e: self._pick_tif(e, "The DSM's orthomosaic"))
        self.ortho.setPlaceholderText("the orthomosaic the crown is drawn on")
        f.addRow("Orthomosaic (optional)", w)
        self.k = QtWidgets.QSpinBox()
        self.k.setRange(1, MAX_K)
        self.k.setValue(int(self.s.get("k") or 5))
        f.addRow("Nearest frames", self.k)
        self.res = QtWidgets.QComboBox()
        for txt, val in RESOLUTIONS:
            self.res.addItem(txt, val)
        self.res.setCurrentIndex(max(0, self.res.findData(self.s.get("res_m"))))
        self.res.setToolTip("The overlays' pixel. The frames' own (~6 mm) keeps every leaf; a 35 m crown "
                            "from five frames then takes ~50 s once its frames are local, ~20 s at 2 cm.")
        f.addRow("Overlay pixel", self.res)
        self.show_stitch = QtWidgets.QCheckBox("the crown stitched from its frames")
        self.show_stitch.setChecked(bool(self.s.get("show_stitch")))
        self.show_frames = QtWidgets.QCheckBox("each frame")
        self.show_frames.setChecked(bool(self.s.get("show_frames")))
        ov = QtWidgets.QWidget()
        ol = QtWidgets.QVBoxLayout(ov)
        ol.setContentsMargins(0, 0, 0, 0)
        ol.addWidget(self.show_stitch)
        ol.addWidget(self.show_frames)
        f.addRow("Lay over the mosaic", ov)
        op = QtWidgets.QWidget()
        opl = QtWidgets.QHBoxLayout(op)
        opl.setContentsMargins(0, 0, 0, 0)
        self.opacity = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setValue(int(self.s.get("opacity", 100) if self.s.get("opacity") is not None else 100))
        self.opacity.setToolTip("100%: the orthomosaic is hidden under the overlays (only where no frame sees "
                                "the ground -- behind a neighbouring crown -- does it still show)")
        op_lbl = QtWidgets.QLabel(f"{self.opacity.value()}%")
        op_lbl.setMinimumWidth(36)
        self.opacity.valueChanged.connect(lambda v: op_lbl.setText(f"{v}%"))
        opl.addWidget(self.opacity, 1)
        opl.addWidget(op_lbl)
        f.addRow("Overlay opacity", op)
        self.flight_date = QtWidgets.QLineEdit(str(self.s.get("flight_date") or ""))
        self.flight_date.setPlaceholderText("from the frames' EXIF (YYYY-MM-DD)")
        self.flight_date.setToolTip("The date of the raw frames' flight, for the Claude annotator's time "
                                    "series. Empty: read from the frames' EXIF capture date.")
        f.addRow("Flight date", self.flight_date)
        self.browser = QtWidgets.QCheckBox("open the canopy browser on every crown "
                                           "(otherwise: the Annotator's Canopy browser button)")
        self.browser.setChecked(bool(self.s.get("browser")))
        f.addRow("", self.browser)
        pre = QtWidgets.QWidget()
        pl = QtWidgets.QHBoxLayout(pre)
        pl.setContentsMargins(0, 0, 0, 0)
        self.prefetch = QtWidgets.QCheckBox("prepare the next")
        self.prefetch.setChecked(bool(self.s.get("prefetch")))
        self.prefetch_n = QtWidgets.QSpinBox()
        self.prefetch_n.setRange(1, 20)
        self.prefetch_n.setValue(int(self.s.get("prefetch_n") or 5))
        pl.addWidget(self.prefetch)
        pl.addWidget(self.prefetch_n)
        pl.addWidget(QtWidgets.QLabel("crowns in the background"))
        pl.addStretch(1)
        f.addRow("Cache", pre)
        lay.addLayout(f)
        self.note = QtWidgets.QLabel("")
        self.note.setWordWrap(True)
        self.note.setStyleSheet("color: #b26a00;")
        lay.addWidget(self.note)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.resize(560, 0)

    def _pick_folder(self, e):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "The raw frames' folder", e.text() or "")
        if d:
            e.setText(d)

    def _pick_tif(self, e, title):
        fp, _f = QtWidgets.QFileDialog.getOpenFileName(self, title, os.path.dirname(e.text() or ""),
                                                       "GeoTIFF (*.tif *.tiff);;All files (*)")
        if fp:
            e.setText(fp)

    def result_settings(self):
        out = dict(self.s)
        out.update(folder=self.folder.text().strip(), dsm=self.dsm.text().strip(),
                   ortho=self.ortho.text().strip(), k=self.k.value(), res_m=self.res.currentData(),
                   show_stitch=self.show_stitch.isChecked(), show_frames=self.show_frames.isChecked(),
                   browser=self.browser.isChecked(), prefetch=self.prefetch.isChecked(),
                   prefetch_n=self.prefetch_n.value(), opacity=self.opacity.value(),
                   flight_date=self.flight_date.text().strip())
        return out

    def _accept(self):
        from . import dsm_geometry as DG
        s = self.result_settings()
        if not s["folder"] or not os.path.isdir(s["folder"]):
            self.note.setText("Choose the folder of the raw frames.")
            return
        if not s["dsm"] or not os.path.isfile(s["dsm"]):
            self.note.setText("Choose the DSM (…_dsm.tif).")
            return
        role, info = DG.raster_role(s["dsm"])
        if role != "elevation":
            # the two files swapped: the "DSM" is the orthomosaic
            other = DG.partner(s["dsm"], "elevation") if role == "image" else None
            if other:
                s["ortho"], s["dsm"] = s["ortho"] or s["dsm"], other
                self.dsm.setText(other)
                self.ortho.setText(s["ortho"])
            else:
                self.note.setText(f"{os.path.basename(s['dsm'])} is not an elevation model: "
                                  f"{info.get('why') or 'choose the …_dsm.tif'}.")
                return
        self.s = s
        self.accept()


# ════════════════════════════════════════════════════════════════════════
# The controller
# ════════════════════════════════════════════════════════════════════════
class RawFramesController(QtCore.QObject):
    """Owned by the Annotator. Two hidden Find canopy dialogs: `engine`, the
    crown on screen (search or stored placements, browser, overlays, stitch);
    `ahead`, the crowns prepared in the background (placements only)."""

    status = QtCore.pyqtSignal(str)
    batch_progress = QtCore.pyqtSignal(int, int)     # pre-process all: done, total
    activity = QtCore.pyqtSignal(int, int, str)      # the crown on screen: step, of steps (0, 0: busy), what

    def __init__(self, annotator):
        super().__init__(annotator)
        self.annot = annotator
        pt = annotator._project()
        self.pt = pt
        self.folder = getattr(pt, "project_folder", None) if pt is not None else None
        self.settings = load_settings(self.folder)
        self.store = PlacementStore(self.folder)
        self.engine = None
        self.ahead = None
        self.current = None           # (group, filepath) on screen
        self._queue = []              # crowns to prepare: [(group, filepath)]
        self._ahead_on = None         # the crown `ahead` is preparing
        self._batch = None            # (done, total) while pre-processing all
        self._current_crown = ""      # crown_hash of the crown on screen when it was laid over
        self._edit_timer = QtCore.QTimer(self)
        self._edit_timer.setSingleShot(True)
        self._edit_timer.setInterval(800)        # a drag fires many edits: once it settles
        self._edit_timer.timeout.connect(self._crown_edited_now)

    # ---------------- state ----------------
    def ready(self):
        s = self.settings
        return bool(s.get("folder") and os.path.isdir(s["folder"]) and s.get("dsm") and os.path.isfile(s["dsm"]))

    def set_settings(self, settings):
        self.settings = dict(settings)
        save_settings(self.folder, self.settings)
        if self.engine is not None:
            self.engine.overlay_opacity.setValue(self._opacity())   # the overlays on screen follow at once
        if self.settings.get("prefetch") and self.current is not None:
            self._prefetch_from(*self.current)

    def set_option(self, key, value):
        self.settings[key] = value
        save_settings(self.folder, self.settings)

    def _opacity(self):
        v = self.settings.get("opacity")
        return 100 if v is None else max(0, min(100, int(v)))

    def _crown(self, group, fp):
        return crown_hash(getattr(self.pt, "all_polygons", None), group, fp)

    def polygon_edited(self, group, fp):
        """A polygon was moved or reshaped in a viewer (ProjectTab
        _mark_polygon_dirty). The crown on screen, its outline changed: its
        frames are searched again and laid over anew. Other crowns: their
        stored placements no longer match (crown_hash) and are searched again
        when opened."""
        if self.current is None or str(self.current[0]) != str(group) or _norm(self.current[1]) != _norm(fp):
            return
        if self._crown(group, fp) == self._current_crown:
            return                                     # a property, not the outline
        self._edit_timer.start()

    def _crown_edited_now(self):
        if self.current is None:
            return
        g, fp = self.current
        if self._crown(g, fp) == self._current_crown:
            return
        self.status.emit(f"{g}: its outline changed; looking for it in its frames again…")
        self.on_crown(g, fp, force=True)

    def _fp(self):
        return fingerprint(self.settings)

    def _ortho_for(self, fp):
        return self.settings.get("ortho") or fp

    def _make(self, group, fp, background):
        from .canopy_finder_dialog import CanopyFinderDialog
        d = CanopyFinderDialog(self.pt, group, fp)
        d.hide()
        d.quiet = True
        d.annotator_mode = True
        d.render_only = background     # its stitches go to the RenderCache, not on the viewer
        d.browser_allows_save = False
        return d

    def _engine(self, group, fp):
        if self.engine is None:
            self.engine = self._make(group, fp, background=False)
            self.engine.problem.connect(self._engine_problem)
            self.engine.activity.connect(self.activity)
            self.engine.placements_changed.connect(self._engine_placed)
        return self.engine

    def _ahead_dialog(self, group, fp):
        if self.ahead is None:
            self.ahead = self._make(group, fp, background=True)
            self.ahead.problem.connect(self._ahead_problem)
            self.ahead.placements_changed.connect(self._ahead_placed)
        return self.ahead

    def _configure(self, d, fp, background):
        s = self.settings
        d.configure(folder=s["folder"], dsm=s["dsm"], ortho=self._ortho_for(fp), k=s["k"], res_m=s.get("res_m"),
                    stitch=bool(s.get("show_stitch")),       # ahead: made now, shown at once when opened
                    frames=False if background else bool(s.get("show_frames")),
                    browser=False if background else bool(s.get("browser")), zoom=False,
                    workers=2 if background else None)
        d.overlay_opacity.setValue(self._opacity())

    # ---------------- the crown on screen ----------------
    def on_crown(self, group, fp, force=False):
        """The Annotator opened this crown: lay its raw frames over it (when
        following, or `force`)."""
        if not force and not self.settings.get("follow"):
            return False
        if not self.ready():
            if force:
                self.status.emit("Raw frames: set up the frames' folder and the DSM first (Raw frames ▾ → Set up…)")
            return False
        if not is_mosaic(fp):
            self.status.emit(f"Raw frames: {os.path.basename(str(fp))} is not a georeferenced orthomosaic")
            return False
        eng = self._engine(group, fp)
        eng.abandon()
        self.current = (group, fp)
        self._current_crown = self._crown(group, fp)
        self._configure(eng, fp, background=False)
        stored = self.store.get(group, fp, self._fp(), self._current_crown)
        if stored is not None:
            if not stored:
                self.status.emit(f"{group}: no raw frame near this crown")
                eng.results = []
            else:
                self.status.emit(f"{group}: {len(stored)} frame(s) from the stored placements")
                eng.load_placements(group, fp, stored)
        else:
            self.status.emit(f"{group}: looking for its {self.settings['k']} nearest frames…")
            eng.run_when_ready(group, fp)
        if self.settings.get("prefetch"):
            self._prefetch_from(group, fp)
        return True

    NO_FRAMES = "No image to search"

    def _engine_problem(self, msg):
        self.status.emit(msg)
        if self.current is not None and self.NO_FRAMES in str(msg):
            # searched: no frame of the folder near this crown (kept, not searched again)
            self.store.put(self.current[0], self.current[1], self._fp(), [], note=str(msg),
                           crown=self._current_crown)

    def _engine_placed(self, group):
        if self.current is None or str(self.current[0]) != str(group) or self.engine is None:
            return
        frames = self.engine.placements(group)
        self.store.put(group, self.current[1], self._fp(), frames, crown=self._current_crown)
        n = sum(1 for d in frames if d.get("raw_pts") is not None)
        self.status.emit(f"{group}: {n} frame(s) matched; placements kept")

    def busy(self):
        """Is anything still being made for the crown on screen?"""
        return self.engine is not None and self.engine.busy()

    def open_browser(self):
        if self.engine is not None and self.engine.results:
            self.engine.open_browser()
        else:
            self.status.emit("Raw frames: no crown matched yet")

    def export_current(self, out_dir, frames=True):
        """The crown on screen stitched and written as GeoTIFFs in `out_dir`
        (on the orthomosaic's grid, at the chosen pixel), each frame's crown
        too when `frames`."""
        if self.engine is None or self.current is None or not self.engine.results:
            self.status.emit("Raw frames: no crown to export")
            return False
        g = str(self.current[0])
        ok = self.engine.stitch_crowns(groups=[g], force=True, quiet=True, out_dir=out_dir, write=True,
                                       write_frames=frames)
        if ok:
            self.status.emit(f"{g}: writing its GeoTIFFs to {out_dir}…")
        return ok

    # ---------------- ahead: the next crowns, or all of them ----------------
    def crown_order(self):
        """Every crown on a georeferenced mosaic, in the Annotator's list order."""
        a = self.annot
        try:
            items = list(a.store.iter_polygons(a._all_polygons(), a._root_of))
        except Exception:
            logging.info("[raw_frames] the crown list could not be read", exc_info=True)
            return []
        items.sort(key=lambda t: a._tree_order(t[2], t[0], t[1], t[3]))
        out, seen = [], set()
        for group, fp, _label, _root in items:
            k = (str(group), _norm(fp))
            if k in seen:
                continue
            seen.add(k)
            out.append((group, fp))
        return out

    def _todo(self, crowns):
        fp_ = self._fp()
        return [(g, f) for g, f in crowns if self.store.get(g, f, fp_, self._crown(g, f)) is None and is_mosaic(f)]

    def _prefetch_from(self, group, fp):
        if self._batch is not None:
            return                                     # pre-processing all: that order holds
        order = self.crown_order()
        i = next((j for j, (g, f) in enumerate(order) if str(g) == str(group) and _norm(f) == _norm(fp)), -1)
        nxt = [c for c in order[i + 1:] if not (str(c[0]) == str(group) and _norm(c[1]) == _norm(fp))]
        n = int(self.settings.get("prefetch_n") or 5)
        # every one of them: searched when it has no placements yet, and its
        # stitch made ahead either way (a crown with placements but no stitch
        # in memory still took 38 s to show: BCI dsa23, 2026-11-27)
        self._queue = [(g, f) for g, f in nxt[:n] if is_mosaic(f)]
        self._kick()

    def preprocess_all(self):
        if not self.ready():
            self.status.emit("Raw frames: set up the frames' folder and the DSM first")
            return 0
        todo = self._todo(self.crown_order())
        self._queue = list(todo)
        self._batch = (0, len(todo))
        self.batch_progress.emit(0, len(todo))
        if not todo:
            self._batch = None
            self.status.emit("Raw frames: every crown is already prepared")
            return 0
        self.status.emit(f"Raw frames: preparing {len(todo)} crown(s)…")
        self._kick()
        return len(todo)

    def cancel_ahead(self):
        self._queue = []
        if self._batch is not None:
            self._batch = None
            self.batch_progress.emit(0, 0)
        if self.ahead is not None:
            self.ahead.abandon()
        self._ahead_on = None

    def _kick(self):
        if self._ahead_on is not None or not self._queue or not self.ready():
            return
        if self.ahead is not None and self.ahead.busy():
            # the previous crown's stitch is still being made
            QtCore.QTimer.singleShot(300, self._kick)
            return
        folder = self.settings["folder"]
        if not os.path.isdir(folder):
            # the frames' drive went away (Google Drive disconnected, 2026-11-26)
            self.status.emit(f"Raw frames: {folder} is not reachable; stopped preparing")
            self.cancel_ahead()
            return
        g, fp = self._queue.pop(0)
        self._ahead_on = (g, fp)
        d = self._ahead_dialog(g, fp)
        self._configure(d, fp, background=True)
        stored = self.store.get(g, fp, self._fp(), self._crown(g, fp))
        if stored:
            d.load_placements(g, fp, stored)          # no search: only its stitch, into memory
        elif stored is None:
            d.run_when_ready(g, fp)
        else:
            self._ahead_on = None                     # no frame near it
            QtCore.QTimer.singleShot(0, self._kick)

    def _ahead_done(self, frames, note=""):
        g, fp = self._ahead_on
        if frames is not None:
            self.store.put(g, fp, self._fp(), frames, note, crown=self._crown(g, fp))
        self._ahead_on = None
        if self._batch is not None:
            done, total = self._batch[0] + 1, self._batch[1]
            self._batch = (done, total) if done < total else None
            self.batch_progress.emit(done, total)
            self.status.emit(f"Raw frames: {done} of {total} crown(s) prepared")
        QtCore.QTimer.singleShot(0, self._kick)

    def _ahead_placed(self, group):
        if self._ahead_on is None or str(self._ahead_on[0]) != str(group):
            return
        self._ahead_done(self.ahead.placements(group))

    def _ahead_problem(self, msg):
        if self._ahead_on is None:
            return
        logging.info("[raw_frames] %s not prepared: %s", self._ahead_on[0], msg)
        if self.NO_FRAMES in str(msg):
            self._ahead_done([], note=msg)            # no frame near it: kept, not searched again
        else:
            self._ahead_done(None, note=msg)          # a passing failure: tried again when opened

    def shutdown(self):
        self._edit_timer.stop()
        self.cancel_ahead()
        for d in (self.engine, self.ahead):
            if d is None:
                continue
            try:
                d.abandon()
                d.close()
            except RuntimeError:
                pass
