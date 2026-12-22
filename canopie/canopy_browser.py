"""
Canopy browser: the same crown side by side across many images.

One tile per image -- the source first, then every image the crown was found
in (best score first) -- in pages of cols x rows with a bar to move through
them, so 100 images across roots / projects stay cheap: only the visible page
is read, and each tile holds a small window, never the whole image.

The pictures are read in threads, never in the interface's: the page opens at
once with the outlines, and each picture appears when its read ends. One that
cannot be read says why in its tile, with a Retry button.

The outline in a tile IS the record: dragging a vertex (Edit outlines on)
updates the stored polygon of that image (current project only) and its grid
viewer; for a result not saved yet it updates what Save will write. "Sync
zoom" keeps the same ground extent (metres) and offset from the crown in every
tile, whatever each image's resolution.

A tile can be ROTATED (its buttons, or Ctrl + wheel): only the view turns --
the image file and its .ax are untouched. The scene stays in the image's own
(post-.ax) pixels, so a crown dragged or reshaped in a rotated tile moves in
those pixels and the record lands where it was put on the image.
"""
import html
import logging
import math
import os
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from . import canopy_finder as CF
from . import canopy_finder_dialog as D
from . import remote_raster


def _qpixmap(u8):
    a = np.ascontiguousarray(u8[:, :, :3] if u8.shape[2] >= 3 else np.repeat(u8[:, :, :1], 3, axis=2))
    h, w = a.shape[:2]
    img = QtGui.QImage(a.data, w, h, 3 * w, QtGui.QImage.Format_RGB888)
    return QtGui.QPixmap.fromImage(img.copy())


class _Handle(QtWidgets.QGraphicsEllipseItem):
    def __init__(self, tile, idx, x, y, r):
        super().__init__(-r, -r, 2 * r, 2 * r)
        self.tile, self.idx = tile, idx
        self.setPos(x, y)
        self.setBrush(QtGui.QBrush(QtGui.QColor("#ffeb3b")))
        pen = QtGui.QPen(QtGui.QColor("#000"), 0)
        self.setPen(pen)
        self.setFlags(QtWidgets.QGraphicsItem.ItemIsMovable | QtWidgets.QGraphicsItem.ItemSendsGeometryChanges
                      | QtWidgets.QGraphicsItem.ItemIgnoresTransformations)
        self.setZValue(10)
        self.setCursor(QtCore.Qt.SizeAllCursor)

    def itemChange(self, change, value):
        if change == QtWidgets.QGraphicsItem.ItemPositionHasChanged:
            self.tile._handle_moved(self.idx, self.pos())
        return super().itemChange(change, value)

    def mouseReleaseEvent(self, ev):
        super().mouseReleaseEvent(ev)
        self.tile._edit_finished()


class _Outline(QtWidgets.QGraphicsPolygonItem):
    """The crown in a tile: drag inside it to move the whole crown (the tile pans
    when the drag starts outside it). It used to move only with "Edit outlines"
    ticked -- otherwise the drag panned -- which read as "can't move polygons"."""

    def __init__(self, tile, poly, pen):
        super().__init__(poly)
        self.tile = tile
        self.setPen(pen)

    def set_movable(self, on):
        self.setFlag(QtWidgets.QGraphicsItem.ItemIsMovable, bool(on))
        self.setBrush(QtGui.QBrush(QtGui.QColor(118, 255, 3, 30)) if on else QtGui.QBrush(QtCore.Qt.NoBrush))
        self.setCursor(QtCore.Qt.SizeAllCursor if on else QtCore.Qt.ArrowCursor)

    def mouseReleaseEvent(self, ev):
        super().mouseReleaseEvent(ev)
        d = self.pos()
        if abs(d.x()) > 1e-9 or abs(d.y()) > 1e-9:
            self.tile._outline_moved(d.x(), d.y())


class CanopyTile(QtWidgets.QGraphicsView):
    view_changed = QtCore.pyqtSignal(object)
    edited = QtCore.pyqtSignal(object)

    def __init__(self, entry, parent=None):
        super().__init__(parent)
        self.entry = entry
        self.setScene(QtWidgets.QGraphicsScene(self))
        self.setRenderHints(QtGui.QPainter.Antialiasing | QtGui.QPainter.SmoothPixmapTransform)
        self.setDragMode(QtWidgets.QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QtWidgets.QGraphicsView.AnchorUnderMouse)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.setBackgroundBrush(QtGui.QColor("#202020"))
        self._syncing = False
        self._handles = []
        self.poly_item = None
        self.pix_item = None
        self._fitted = False
        self._auto_view = True      # still as fit() left it: a resized tile is fitted again

    # ---- rotation of the view (the image is not touched) ----
    def view_scale(self):
        """View pixels per scene pixel, whatever the rotation (m11 is s * cos)."""
        t = self.transform()
        return math.sqrt(abs(t.m11() * t.m22() - t.m12() * t.m21())) or 1.0

    def view_rotation(self):
        return float(self.entry.get("view_rot", 0.0) or 0.0)

    def set_view_rotation(self, deg):
        """Turn the view to `deg` (clockwise on screen) about the view centre."""
        deg = float(deg) % 360.0
        self._auto_view = False
        c = self.mapToScene(self.viewport().rect().center())
        s = self.view_scale()
        self.setTransform(QtGui.QTransform().rotate(deg).scale(s, s))
        self.centerOn(c)
        self.entry["view_rot"] = deg
        self.view_changed.emit(self)

    def rotate_by(self, ddeg):
        self.set_view_rotation(self.view_rotation() + ddeg)

    # entry: fp, x0, y0, pixmap, pts (N,2 raw), gsd
    def load(self, pixmap, scale=(1.0, 1.0), offset=(0.0, 0.0)):
        """The outline and its picture (see set_picture)."""
        self.show_outline()
        self.set_picture(pixmap, scale, offset)

    def set_picture(self, pixmap, scale=(1.0, 1.0), offset=(0.0, 0.0)):
        """pixmap: the window around the crown, possibly reduced -- `scale` raw px
        per pixmap px, its top-left `offset` raw px from (x0, y0). The scene stays
        in raw pixels (outline, handles, edits), the picture is just stretched.
        It replaces the one shown; the outline and the view stay as they are."""
        sc = self.scene()
        if self.pix_item is not None:
            sc.removeItem(self.pix_item)
        item = self.pix_item = sc.addPixmap(pixmap)
        fx, fy = float(scale[0]), float(scale[1])
        item.setTransform(QtGui.QTransform.fromScale(fx, fy))
        item.setPos(float(offset[0]), float(offset[1]))
        item.setTransformationMode(QtCore.Qt.SmoothTransformation)
        c = self.mapToScene(self.viewport().rect().center())
        sc.setSceneRect(QtCore.QRectF(float(offset[0]), float(offset[1]), pixmap.width() * fx, pixmap.height() * fy))
        if not self._auto_view:
            self.centerOn(c)

    def show_outline(self):
        """The crown in its (still empty) window: it can be seen, moved and
        zoomed before its picture has arrived."""
        sc = self.scene()
        sc.clear()
        self._handles = []
        self.pix_item = None
        e = self.entry
        if "x1" in e:
            sc.setSceneRect(QtCore.QRectF(0.0, 0.0, float(e["x1"] - e["x0"]), float(e["y1"] - e["y0"])))
        pen = QtGui.QPen(QtGui.QColor("#00e5ff" if self.entry.get("kind") == "source" else "#76ff03"), 0)
        pen.setCosmetic(True); pen.setWidthF(2.0)
        self.poly_item = _Outline(self, self._local_poly(), pen)
        sc.addItem(self.poly_item)
        self.poly_item.setZValue(5)
        self.poly_item.set_movable(True)          # drag inside the crown moves it; outside pans
        self._fitted = False
        if self.view_rotation():
            self.setTransform(QtGui.QTransform().rotate(self.view_rotation()))
        QtCore.QTimer.singleShot(0, self.fit)

    def _local_pts(self):
        return np.asarray(self.entry["pts"], np.float64) - (self.entry["x0"], self.entry["y0"])

    def _local_poly(self):
        return QtGui.QPolygonF([QtCore.QPointF(x, y) for x, y in self._local_pts()])

    def fit(self):
        if self.scene() is None or self.poly_item is None:
            return
        r = self.poly_item.boundingRect()
        pad = max(r.width(), r.height()) * 0.6 + 10
        self.fitInView(r.adjusted(-pad, -pad, pad, pad), QtCore.Qt.KeepAspectRatio)
        self._fitted = self._auto_view = True

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        if self._fitted and self._auto_view:
            self.fit()

    def set_editable(self, on):
        sc = self.scene()
        for h in self._handles:
            sc.removeItem(h)
        self._handles = []
        if on and self.poly_item is not None:
            for i, (x, y) in enumerate(self._local_pts()):
                h = _Handle(self, i, x, y, 4)
                sc.addItem(h)
                self._handles.append(h)

    def _handle_moved(self, idx, pos):
        pts = np.asarray(self.entry["pts"], np.float64).copy()
        pts[idx] = (pos.x() + self.entry["x0"], pos.y() + self.entry["y0"])
        self.entry["pts"] = pts
        if self.poly_item is not None:
            self.poly_item.setPolygon(self._local_poly())

    def _outline_moved(self, dx, dy):
        """The whole outline was dragged by (dx, dy) tile pixels (= raw pixels)."""
        self.entry["pts"] = np.asarray(self.entry["pts"], np.float64) + (dx, dy)
        self.poly_item.setPos(0, 0)
        self.poly_item.setPolygon(self._local_poly())
        editing = bool(self._handles)
        self.set_editable(editing)
        self.edited.emit(self)

    def _edit_finished(self):
        self.edited.emit(self)

    # zoom / pan
    def wheelEvent(self, ev):
        if ev.modifiers() & QtCore.Qt.ControlModifier:
            self.rotate_by(5.0 if ev.angleDelta().y() > 0 else -5.0)
            return
        self._auto_view = False
        f = 1.25 if ev.angleDelta().y() > 0 else 0.8
        self.scale(f, f)
        self.view_changed.emit(self)

    def mouseReleaseEvent(self, ev):
        super().mouseReleaseEvent(ev)
        self._auto_view = False
        self.view_changed.emit(self)

    def mouseDoubleClickEvent(self, ev):
        self.fit()
        self.view_changed.emit(self)

    def ground_state(self):
        """(metres per view pixel, view-centre offset from the crown centroid in metres)."""
        s = self.view_scale()
        g = self.entry["gsd"]
        c = self.mapToScene(self.viewport().rect().center())
        cx, cy = self._local_pts().mean(axis=0)
        return g / s, ((c.x() - cx) * g, (c.y() - cy) * g)

    def apply_ground_state(self, mpp, off):
        g = self.entry["gsd"]
        s = g / max(1e-9, mpp)
        cur = self.view_scale()
        self._syncing = True
        self._auto_view = False
        try:
            self.scale(s / cur, s / cur)
            cx, cy = self._local_pts().mean(axis=0)
            self.centerOn(cx + off[0] / g, cy + off[1] / g)
        finally:
            self._syncing = False


class CanopyBrowser(QtWidgets.QWidget):
    #: (key, picture or None, error or None), from a reading thread
    _read_done = QtCore.pyqtSignal(object, object, object)

    def __init__(self, finder_dialog):
        super().__init__(finder_dialog, QtCore.Qt.Window)
        self.dlg = finder_dialog
        self.pt = finder_dialog.pt
        self.setWindowTitle("Canopy browser")
        self.resize(1300, 820)
        self.setStyleSheet(D.STYLE)
        self.ctxs, self.results = {}, []
        self.entries = []
        self.visible = []
        self.page = 0
        self._pix_cache = OrderedDict()  # key -> (pixmap, scale, offset), least recently shown first
        self._reads = {}                 # key -> Future of a read queued or running
        self._pool = ThreadPoolExecutor(max_workers=self.READERS, thread_name_prefix="canopy-browser")
        self._read_done.connect(self._on_read_done)
        self.tiles = []
        self._build_ui()

    def _build_ui(self):
        lay = QtWidgets.QVBoxLayout(self)
        top = QtWidgets.QHBoxLayout()
        self.crown = QtWidgets.QComboBox()
        self.crown.setToolTip("Which crown's images to show")
        self.crown.currentIndexChanged.connect(lambda _i: self._crown_changed())
        self.title = QtWidgets.QLabel()
        top.addWidget(QtWidgets.QLabel("Crown:")); top.addWidget(self.crown); top.addWidget(self.title, 1)
        lay.addLayout(top)
        self.grid_host = QtWidgets.QWidget()
        self.grid = QtWidgets.QGridLayout(self.grid_host)
        self.grid.setSpacing(6)
        lay.addWidget(self.grid_host, 1)
        bar = QtWidgets.QHBoxLayout()
        self.prev_btn = QtWidgets.QPushButton("◀")
        self.next_btn = QtWidgets.QPushButton("▶")
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.page_lbl = QtWidgets.QLabel()
        self.cols = QtWidgets.QSpinBox(); self.cols.setRange(1, 8); self.cols.setValue(3); self.cols.setPrefix("cols ")
        self.rows = QtWidgets.QSpinBox(); self.rows.setRange(1, 6); self.rows.setValue(2); self.rows.setPrefix("rows ")
        self.sync = QtWidgets.QCheckBox("Sync zoom"); self.sync.setChecked(True)
        self.edit = QtWidgets.QCheckBox("Edit vertices")
        self.edit.setToolTip("Show the vertex handles (drag one to reshape). Drag inside an outline "
                             "to move it, outside to pan; the wheel zooms, Ctrl + wheel rotates the "
                             "view, a double-click refits.")
        self.save_all_btn = QtWidgets.QPushButton("Save all")
        self.save_all_btn.setToolTip("Save every outline not saved yet on this project's images")
        self.save_all_btn.clicked.connect(self._save_all)
        self.export_btn = QtWidgets.QPushButton("Export this crown")
        self.export_btn.setToolTip("Aligned crops of this crown (rejected images left out) + metadata CSV, "
                                   "in the dialog's export format and folder")
        self.export_btn.clicked.connect(lambda: self.dlg.export(groups=[self.group]))
        self.filter = QtWidgets.QComboBox()
        for label, key in (("All", "all"), ("Found", "found"), ("Low score", "low_score"),
                           ("Saved", "saved"), ("Not saved", "unsaved")):
            self.filter.addItem(label, key)
        self.prev_btn.clicked.connect(lambda: self.set_page(self.page - 1))
        self.next_btn.clicked.connect(lambda: self.set_page(self.page + 1))
        self.slider.valueChanged.connect(self.set_page)
        self.cols.valueChanged.connect(lambda _v: self.set_page(0, force=True))
        self.rows.valueChanged.connect(lambda _v: self.set_page(0, force=True))
        self.filter.currentIndexChanged.connect(lambda _i: self._apply_filter())
        self.edit.toggled.connect(lambda on: [t.set_editable(on) for t, _w in self.tiles])
        for w in (self.prev_btn, self.slider, self.next_btn, self.page_lbl, self.cols, self.rows,
                  self.filter, self.sync, self.edit, self.save_all_btn, self.export_btn):
            bar.addWidget(w, 1 if w is self.slider else 0)
        # A parent whose outlines are not crowns (viewer alignment's spots)
        # hides saving and export.
        self.allows_save = bool(getattr(self.dlg, "browser_allows_save", True))
        if not self.allows_save:
            self.save_all_btn.hide()
            self.export_btn.hide()
        lay.addLayout(bar)

    # ---------------- entries ----------------
    def set_entries(self, ctxs, results, src_rec=None, group=None):
        """`ctxs`: {crown group: SourceContext} (or one SourceContext)."""
        if not isinstance(ctxs, dict):
            ctxs = {ctxs.group: ctxs}
        self.ctxs, self.results = dict(ctxs), results
        self.crown.blockSignals(True)
        self.crown.clear()
        for g in self.ctxs:
            n = sum(1 for r, t, _s in results if r.has_polygon and t.get("group", g) == g)
            self.crown.addItem(f"{g}  ({n})", g)
        want = group if group in self.ctxs else next(iter(self.ctxs))
        self.crown.setCurrentIndex(max(0, self.crown.findData(want)))
        self.crown.blockSignals(False)
        self._show_crown(want)

    def _crown_changed(self):
        g = self.crown.currentData()
        if g is not None and g in self.ctxs:
            self._show_crown(g)

    def _show_crown(self, g):
        ctx = self.ctxs[g]
        results = self.results
        self.ctx = ctx
        self.group = ctx.group
        r0, c0, r1, c1 = ctx.bbox
        src = {"kind": "source", "fp": ctx.fp, "label": "SOURCE", "pts": np.asarray(ctx.raw_pts),
               "x0": c0, "y0": r0, "x1": c1, "y1": r1, "gsd": float(min(ctx.gsd)), "row": None,
               "external": False, "status": "source", "score": None, "ax": ctx.ax or {}}
        out = [src]
        rows = sorted(((i, r, t, s) for i, (r, t, s) in enumerate(results)
                       if r.has_polygon and t.get("group", self.group) == self.group and not t.get("rejected")),
                      key=lambda e: (e[2].get("rank") or 999, -(e[1].score if e[1].score is not None else -2)))
        for i, r, t, s in rows:
            x0, y0, x1, y1 = r.square
            m = int(0.15 * max(x1 - x0, y1 - y0))
            tg = r.extra.get("frame") or CF.frame_for(r.target_fp, fetch_missing=False, ax=t.get("ax") or {})
            try:
                g = float(min(CF.gsd_m(tg, *np.asarray(r.raw_pts).mean(axis=0))))
            except Exception:
                g = float(min(ctx.gsd))
            out.append({"kind": "target", "fp": r.target_fp, "label": t.get("root", ""),
                        "pts": np.asarray(r.raw_pts, np.float64), "x0": x0 - m, "y0": y0 - m,
                        "x1": x1 + m, "y1": y1 + m, "gsd": g, "row": i, "external": bool(t.get("external")),
                        "status": r.status, "score": r.score, "ax": t.get("ax") or {},
                        "status_text": (self.dlg._status_text(r) if hasattr(self.dlg, "_status_text") else None),
                        "rank": t.get("rank"), "best_of": t.get("best_of"), "best": bool(t.get("best")),
                        "inside": self.dlg._crown_inside(r) if hasattr(self.dlg, "_crown_inside") else None})
        self.entries = out
        self.title.setText(f"source {os.path.basename(ctx.fp)} — {len(out) - 1} image(s) with the crown")
        self._apply_filter()

    def _saved_state(self, e):
        if e["kind"] == "source":
            return "saved"
        return self.dlg.results[e["row"]][2]

    def _apply_filter(self):
        key = self.filter.currentData()
        vis = []
        for e in self.entries:
            st = self._saved_state(e)
            if e["kind"] == "source" or key == "all" or (key in ("found", "low_score") and e["status"] == key) \
                    or (key == "saved" and st in ("saved", "replaced", "browser")) \
                    or (key == "unsaved" and st not in ("saved", "replaced", "browser")):
                vis.append(e)
        self.visible = vis
        self.set_page(0, force=True)

    def per_page(self):
        return self.cols.value() * self.rows.value()

    def n_pages(self):
        return max(1, int(math.ceil(len(self.visible) / float(self.per_page()))))

    def focus_file(self, fp):
        n = D._norm(fp)
        for i, e in enumerate(self.visible):
            if D._norm(e["fp"]) == n:
                self.set_page(i // self.per_page())
                return

    def set_page(self, p, force=False):
        p = max(0, min(int(p), self.n_pages() - 1))
        if p == self.page and not force and self.tiles:
            return
        self.page = p
        self.slider.blockSignals(True)
        self.slider.setRange(0, self.n_pages() - 1); self.slider.setValue(p)
        self.slider.blockSignals(False)
        self.page_lbl.setText(f"page {p + 1} / {self.n_pages()}  ({len(self.visible)} tiles)")
        self.prev_btn.setEnabled(p > 0); self.next_btn.setEnabled(p < self.n_pages() - 1)
        self._build_page()

    #: a tile's picture is read at most this many px across: a Phase One crown
    #: window (~3,000 px at 6.5 mm) was read at full resolution -- the whole
    #: 13,468 x 9,564 JPEG decoded (~390 MB) for every tile shown
    TILE_MAX_PX = 900

    #: a remote picture is shown first from the overview that is at least this
    #: many px across, then at TILE_MAX_PX: a 1,700 px window is 49 map tiles
    #: at full resolution and 16 one level up
    REMOTE_FIRST_PX = 600
    #: windows read at a time (each remote one already fetches its tiles in parallel)
    READERS = 3
    #: pictures kept
    PICTURES_KEPT = 120

    def _picture_key(self, e, fine=False):
        return (D._norm(e["fp"]), e["x0"], e["y0"], e["x1"], e["y1"],
                tuple(self.ctx.bands) if self.ctx.bands is not None else None, bool(fine))

    def _factors(self, e):
        """Raw px per picture px asked for: (first picture, final picture)."""
        span = max(e["x1"] - e["x0"], e["y1"] - e["y0"])
        final = span / float(self.TILE_MAX_PX)
        final = final if final > 1.5 else 1.0
        if remote_raster.is_cogref(e["fp"]):
            return max(final, span / float(self.REMOTE_FIRST_PX)), final
        return final, final

    def _shown_picture(self, e):
        """The best picture already read for this entry, or None."""
        for fine in (True, False):
            key = self._picture_key(e, fine)
            hit = self._pix_cache.get(key)
            if hit is not None:
                self._pix_cache.move_to_end(key)
                return hit
        return None

    def _request(self, e, fine=False):
        """Queue the read of this entry's picture, unless it is already."""
        key = self._picture_key(e, fine)
        if key in self._reads:
            return
        frames, bands = self.dlg.frames, self.ctx.bands
        fp, ax = e["fp"], e.get("ax") or {}
        x0, y0, x1, y1 = e["x0"], e["y0"], e["x1"], e["y1"]
        factor = self._factors(e)[1 if fine else 0]
        done = self._read_done

        def read():
            pic = err = None
            try:
                # the post-.ax frame: oriented, cropped and stretched-from like the viewer;
                # reduced (a COG overview, a JPEG decoded at 1/2-1/8) when it is large
                arr, v, f, o = frames.read(fp, ax, x0, y0, x1, y1, bands, factor=factor)
                fx, fy = f if f else (1.0, 1.0)
                ox, oy = o if o else (x0, y0)
                pic = (CF.to_uint8(arr, v), (float(fx), float(fy)), (float(ox) - x0, float(oy) - y0))
            except Exception as ex:
                if isinstance(ex, remote_raster.RemoteError):
                    logging.warning("[canopy_browser] %s: %s", fp, ex)
                else:
                    logging.exception("[canopy_browser] %s", fp)
                err = str(ex) or ex.__class__.__name__
            try:
                done.emit(key, pic, err)
            except RuntimeError:                      # the window was deleted meanwhile
                pass

        self._reads[key] = self._pool.submit(read)

    def _request_finer(self, e, hit):
        """Queue the final picture of a remote image when `hit` is its first one."""
        if remote_raster.is_cogref(e["fp"]) and hit[1][0] > self._factors(e)[1] * 1.01:
            self._request(e, fine=True)

    def _drop_queued_reads(self, keep=()):
        """Forget the reads not started yet, except those for `keep` (keys)."""
        for key, fut in list(self._reads.items()):
            if key not in keep and fut.cancel():
                del self._reads[key]

    def _on_read_done(self, key, pic, err):
        self._reads.pop(key, None)
        fine = key[-1]
        if pic is not None:
            hit = (_qpixmap(pic[0]), pic[1], pic[2])
            self._pix_cache[key] = hit
            while len(self._pix_cache) > self.PICTURES_KEPT:
                self._pix_cache.popitem(last=False)
        for tile, _w in self.tiles:
            e = tile.entry
            if self._picture_key(e, fine) != key:
                continue
            if pic is not None:
                tile.set_picture(*hit)
                self._set_state(tile)
                self._request_finer(e, hit)
            elif not fine:                            # a finer one that fails leaves the first
                self._set_state(tile, err)

    def _set_state(self, tile, error=None, loading=False):
        """What the tile's header says about its picture."""
        text = self._head_text(tile.entry)
        if loading:
            text += " · <span style='color:#757575'>loading…</span>"
        tile.head.setText(text)
        tile.note.setText(f"<span style='color:#c62828'>Not loaded. {html.escape(error or '')}</span>")
        tile.note.setVisible(bool(error))
        tile.retry_btn.setVisible(bool(error))

    def _retry(self):
        """Read every picture of the page that is missing again, now."""
        remote_raster.forget_outages()
        for tile, _w in self.tiles:
            if self._shown_picture(tile.entry) is None:
                self._set_state(tile, loading=True)
                self._request(tile.entry)

    def hideEvent(self, ev):
        self._drop_queued_reads()
        super().hideEvent(ev)

    def showEvent(self, ev):
        super().showEvent(ev)
        for tile, _w in self.tiles:                   # reads dropped when it was hidden
            if self._shown_picture(tile.entry) is None and not tile.retry_btn.isVisibleTo(self):
                self._request(tile.entry)

    def _build_page(self):
        for t, w in self.tiles:
            w.setParent(None)
            w.deleteLater()
        self.tiles = []
        cols = self.cols.value()
        start = self.page * self.per_page()
        shown = self.visible[start:start + self.per_page()]
        # the page left behind must not be read before this one
        self._drop_queued_reads(keep={self._picture_key(e, fine) for e in shown for fine in (False, True)})
        for k, e in enumerate(shown):
            box = QtWidgets.QFrame()
            box.setFrameShape(QtWidgets.QFrame.StyledPanel)
            v = QtWidgets.QVBoxLayout(box)
            v.setContentsMargins(3, 3, 3, 3)
            v.setSpacing(2)
            tile = CanopyTile(e)
            tile.head = QtWidgets.QLabel()
            tile.head.setToolTip(e["fp"])
            tile.note = QtWidgets.QLabel()
            tile.note.setWordWrap(True)
            tile.retry_btn = QtWidgets.QPushButton("Retry")
            tile.retry_btn.setToolTip("Read the pictures of this page that did not load again")
            tile.retry_btn.clicked.connect(lambda _c=False: self._retry())
            top = QtWidgets.QHBoxLayout()
            top.addWidget(tile.note, 1); top.addWidget(tile.retry_btn)
            v.addWidget(tile.head)
            v.addLayout(top)
            pic = self._shown_picture(e)
            tile.show_outline()
            if pic is not None:
                tile.set_picture(*pic)
            self._set_state(tile, loading=pic is None)
            if pic is None:
                self._request(e)
            else:
                self._request_finer(e, pic)
            tile.view_changed.connect(self._on_view_changed)
            tile.edited.connect(self._on_edited)
            v.addWidget(tile, 1)
            btns = QtWidgets.QHBoxLayout()
            b_save = QtWidgets.QPushButton("Save")
            b_rej = QtWidgets.QPushButton("Reject")
            b_grid = QtWidgets.QPushButton("Show in grid")
            b_use = QtWidgets.QPushButton("Use this frame")
            b_use.setToolTip("Keep this frame as the crown's best among its nearest frames (saved when "
                             "results are saved automatically); the other frames are set aside")
            b_use.setVisible(e["kind"] == "target" and bool(e.get("rank")))
            b_use.clicked.connect(lambda _c=False, e=e: self._use_frame(e))
            st = self._saved_state(e)
            b_save.setEnabled(e["kind"] == "target" and not e["external"]
                              and st not in ("saved", "replaced", "browser"))
            b_save.setVisible(self.allows_save)
            b_rej.setEnabled(e["kind"] == "target")
            b_grid.setEnabled(not e["external"])
            b_save.clicked.connect(lambda _c=False, e=e: self._save(e))
            b_rej.clicked.connect(lambda _c=False, e=e: self._reject(e))
            b_grid.clicked.connect(lambda _c=False, e=e: self._show_in_grid(e))
            b_rl = QtWidgets.QPushButton("⟲")
            b_rr = QtWidgets.QPushButton("⟳")
            for b, d, tip in ((b_rl, -90.0, "anticlockwise"), (b_rr, 90.0, "clockwise")):
                b.setFixedWidth(30)
                b.setToolTip(f"Rotate this view 90° {tip} (Ctrl + wheel: 5°). The image file is not "
                             f"changed; a crown moved here lands where you put it on the image.")
                b.clicked.connect(lambda _c=False, t=tile, d=d: t.rotate_by(d))
            for b in (b_use, b_save, b_rej, b_grid, b_rl, b_rr):
                btns.addWidget(b)
            v.addLayout(btns)
            self.grid.addWidget(box, k // cols, k % cols)
            self.tiles.append((tile, box))
            if self.edit.isChecked():
                tile.set_editable(True)

    def _head_text(self, e):
        name = os.path.basename(e["fp"])
        if e["kind"] == "source":
            return f"<b>{name}</b> <span style='color:#00838f'>source</span>"
        sc = "" if e["score"] is None else f" · score {e['score']:.2f}"
        st = self._saved_state(e)
        ext = " · other project" if e["external"] else ""
        rk = ""
        if e.get("best"):
            rk = " · <span style='color:#2e7d32'><b>chosen</b></span>"
        elif e.get("rank"):
            rk = (f" · <span style='color:#e65100'><b>suggested best</b></span> (1 of {e.get('best_of')})"
                  if e["rank"] == 1 else f" · match {e['rank']} of {e.get('best_of')}")
        if e.get("inside") is not None and e.get("rank"):
            rk += f" · {e['inside'] * 100:.0f} % of the crown"
        return (f"<b>{name}</b> · {e['label']} · {e.get('status_text') or D.STATUS_TEXT.get(e['status'], e['status'])}{sc}"
                f"{' · ' + st if st and st != 'external' else ''}{ext}{rk}")

    # ---------------- interaction ----------------
    def _on_view_changed(self, tile):
        if not self.sync.isChecked() or tile._syncing:
            return
        mpp, off = tile.ground_state()
        for t, _w in self.tiles:
            if t is not tile:
                t.apply_ground_state(mpp, off)

    def _record_space(self, e):
        tg = CF.frame_for(e["fp"], fetch_missing=False, ax=e.get("ax") or {})
        return tg.to_record(e["pts"])

    def _on_edited(self, tile):
        e = tile.entry
        if e["external"]:
            self._update_result(e)
            return
        pts, ref, _inside = self._record_space(e)
        st = self._saved_state(e)
        if st in ("saved", "replaced", "browser"):
            if D.update_record_points(self.pt, self.group, e["fp"], pts, ref):
                D.refresh_after_save(self.pt, [e["fp"]])
        if e["kind"] == "target":
            self._update_result(e, pts, ref)

    def _update_result(self, e, pts=None, ref=None):
        r = self.dlg.results[e["row"]][0]
        r.raw_pts = np.asarray(e["pts"], np.float64)
        if pts is not None:
            r.record_points, r.image_ref_size = pts, ref
        r.extra["moved"] = True
        if hasattr(self.dlg, "crown_moved"):          # the frame (and its overlay) follow the crown
            self.dlg.crown_moved(e["row"])

    def refresh_page(self):
        self._build_page()

    def result_changed(self, row):
        """The dialog moved, rejected or restored a result: follow it."""
        if self.ctx is not None and any(e.get("row") == row for e in self.entries) != \
                (not self.dlg.results[row][1].get("rejected")
                 and self.dlg.results[row][0].has_polygon
                 and self.dlg.results[row][1].get("group", self.group) == self.group):
            self._show_crown(self.group)
            return
        r = self.dlg.results[row][0]
        for e in self.entries:
            if e.get("row") == row and r.raw_pts is not None:
                e["pts"] = np.asarray(r.raw_pts, np.float64)
        self._build_page()

    def _save_all(self):
        self.dlg.save_all()
        self._build_page()

    def _save(self, e):
        pts, ref, inside = self._record_space(e)
        self._update_result(e, pts, ref)
        st = D.save_found_record(self.pt, self.group, e["fp"], pts, ref, getattr(self.ctx, "shape_type", "polygon"),
                                 replace=False)
        if st == "exists":
            ans = QtWidgets.QMessageBox.question(
                self, "Canopy browser", f"'{self.group}' already exists on {os.path.basename(e['fp'])}.\n"
                                        "Replace it (a zip backup is written first)?")
            if ans != QtWidgets.QMessageBox.Yes:
                return
            st = D.save_found_record(self.pt, self.group, e["fp"], pts, ref,
                                     getattr(self.ctx, "shape_type", "polygon"), replace=True)
        if st in ("saved", "replaced"):
            self.dlg.results[e["row"]][2] = st
            self.dlg._update_row(e["row"])
            D.refresh_after_save(self.pt, [e["fp"]])
        self._build_page()

    def _reject(self, e):
        """Leave this image out of Save all and the export (the dialog's table
        can restore it). It only left this window before: the export kept it."""
        if e.get("row") is not None:
            self.dlg.results[e["row"]][1]["rejected"] = True
            self.dlg._update_row(e["row"])
            self.dlg._drop_temp_outline(e["row"])
            if hasattr(self.dlg, "frames_changed"):
                self.dlg.frames_changed(e["row"])     # its overlay leaves, the crown is stitched without it
        self.visible = [x for x in self.visible if x is not e]
        self.entries = [x for x in self.entries if x is not e]
        self.set_page(self.page, force=True)

    def _use_frame(self, e):
        """The user's pick among the crown's nearest frames."""
        if e.get("row") is None:
            return
        (self.dlg.use_frame if hasattr(self.dlg, "use_frame") else self.dlg.choose_frame)(e["row"])
        self.refresh_entries()

    def refresh_entries(self):
        """Rebuild the current crown's tiles from the dialog's results (after a
        choice: the alternatives leave, the chosen one is marked)."""
        g = self.group
        if g in getattr(self, "ctxs", {}):
            self._show_crown(g)

    def _show_in_grid(self, e):
        pts, ref, _inside = self._record_space(e)
        D.show_in_grid(self.pt, e["fp"], pts, ref)
