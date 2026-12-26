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
    return QtGui.QPixmap.fromImage(D.qimage_from_u8(u8, 3))


class _Caption(QtWidgets.QLabel):
    """One line of a tile's caption that never asks for the width of its text.
    A plain QLabel does: an 86-character scene name made each tile 1,500 -
    2,300 px wide and the browser 4,480 px, wider than any screen, and a
    caption that changed ("exists" -> "saved") resized the window again.
    `elide`: plain text shortened in the middle to the width at hand (a file
    name: its date and its end both stay); otherwise rich text, cut at the
    right. The whole text is the tooltip."""

    def __init__(self, text="", elide=False, parent=None):
        super().__init__(parent)
        self._elide = bool(elide)
        self._full = ""
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        self.setMinimumWidth(0)
        self.setTextFormat(QtCore.Qt.PlainText if self._elide else QtCore.Qt.RichText)
        self.set_full(text)

    def full_text(self):
        return self._full

    def set_full(self, text):
        self._full = str(text)
        self._show()

    def _show(self):
        if self._elide:
            w = max(20, self.width() - 2)
            QtWidgets.QLabel.setText(self, self.fontMetrics().elidedText(self._full, QtCore.Qt.ElideMiddle, w))
        else:
            QtWidgets.QLabel.setText(self, self._full)

    def minimumSizeHint(self):
        return QtCore.QSize(0, self.fontMetrics().height() + 2)

    def sizeHint(self):
        return QtCore.QSize(60, self.fontMetrics().height() + 2)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        if self._elide:
            self._show()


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

    def mousePressEvent(self, ev):
        self._before = np.asarray(self.tile.entry["pts"], np.float64).copy()
        super().mousePressEvent(ev)

    def mouseReleaseEvent(self, ev):
        super().mouseReleaseEvent(ev)
        before, self._before = getattr(self, "_before", None), None
        if before is not None and not np.array_equal(before, np.asarray(self.tile.entry["pts"], np.float64)):
            self.tile._push_undo(before)    # one step back per drag
            # (only then: a plain click on a handle rewrote the crown's record
            # and marked the result as moved by the user)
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
    """One image of the crown, with the outline found on it.

    The outline is edited here with the tools of a grid viewer, under the same
    names and keys:
      * drag inside it to move it (outside: pan);
      * - / + shrink / grow it one step (ProjectTab.resize_selected_polygons'
        own step and geometry -- CanopyBrowser._resize_outline);
      * "Edit this polygon": draw it again -- click to place vertices or drag
        to trace, double-click or Enter ends, Backspace takes the last vertex
        back, Esc keeps the old outline. Shift + click starts it, as in a viewer;
      * "Edit vertices": a handle per vertex;
      * Ctrl+Z takes the last change back.
    Every change is announced with `edited`: the browser writes it to the
    crown's record and the grid redraws it (CanopyBrowser._on_edited)."""

    view_changed = QtCore.pyqtSignal(object)
    edited = QtCore.pyqtSignal(object)
    #: (tile, +1 grow / -1 shrink): the - / + keys
    resize_requested = QtCore.pyqtSignal(object, int)
    #: (tile, global position): a right-click
    menu_requested = QtCore.pyqtSignal(object, object)
    #: (tile): redraw started or ended
    drawing_changed = QtCore.pyqtSignal(object)

    UNDO_MAX = 30
    MAX_HANDLES = 100               # as a viewer: a handle per vertex up to this many
    # (class defaults: a resize event arrives while __init__ still sets the view up)
    _auto_fit = False               # the view is the one fit() made: kept so through a resize
    _fit_size = None                # the viewport size fit() was made for
    _refit_queued = False
    poly_item = None
    _look = None                    # how the grid shows the image, as asked for (CanopyBrowser._look_of)
    loading, error = False, None    # its picture is being read / why it was not
    TRACE_STEP_PX = 8               # a traced vertex every so many screen pixels

    def __init__(self, entry, parent=None):
        super().__init__(parent)
        self.entry = entry
        #: the outline keeps its vertices, one for one (an alignment spot is
        #: its four corners): it is moved and reshaped, never drawn again
        self.fixed_vertices = False
        self._drawing = False
        self._draw_pts = []
        self._draw_down = False
        self._draw_item = None
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.setMouseTracking(True)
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
        self._pix_item = None
        self._pix_scale = (1.0, 1.0)
        self._fitted = False

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        # A tile is loaded -- and fitted -- before the page's layout gives it
        # its size: fitted to a widget not laid out yet, the crown was a speck
        # in the tile once it grew. While the view is still the fitted one
        # (not zoomed or panned by the user), it is fitted again for its new
        # size -- after the event (fitting inside it re-enters it), and once.
        if self._auto_fit and not self._refit_queued:
            self._refit_queued = True
            QtCore.QTimer.singleShot(0, self._refit)

    def _refit(self):
        self._refit_queued = False
        try:
            if (self._auto_fit and self.poly_item is not None and self.scene() is not None
                    and self.viewport().size() != self._fit_size):
                self.fit()
        except RuntimeError:
            pass                            # the tile left the page meanwhile
        except Exception:
            logging.exception("[canopy_browser] a tile was not fitted again")

    def _update_sampling(self):
        """Image pixels are drawn as they are when the picture is magnified
        (one image pixel over several screen pixels), as the grid viewer draws
        them, and smoothed only when it is reduced. Always interpolated, the
        30-pixel window of a 1 m scene was a blur at 10x: it no longer looked
        like the image it was cut from."""
        it = self._pix_item
        if it is None:
            return
        try:
            s = self.view_scale() * min(self._pix_scale)
            mode = QtCore.Qt.FastTransformation if s >= 1.0 else QtCore.Qt.SmoothTransformation
            if it.transformationMode() != mode:
                it.setTransformationMode(mode)
        except RuntimeError:
            self._pix_item = None           # the scene was cleared

    def sizeHint(self):
        # the same for every tile: a view asks for the size of its scene, so
        # the 30-pixel window of a 1 m scene got a sliver of the page and the
        # orthomosaic beside it the rest
        return QtCore.QSize(320, 240)

    def minimumSizeHint(self):
        return QtCore.QSize(80, 60)

    def magnified(self):
        """True when the picture is drawn pixel by pixel (see _update_sampling)."""
        it = self._pix_item
        return it is not None and it.transformationMode() == QtCore.Qt.FastTransformation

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
        c = self.mapToScene(self.viewport().rect().center())
        s = self.view_scale()
        self.setTransform(QtGui.QTransform().rotate(deg).scale(s, s))
        self.centerOn(c)
        self.entry["view_rot"] = deg
        self._update_sampling()
        self.view_changed.emit(self)

    def rotate_by(self, ddeg):
        self.set_view_rotation(self.view_rotation() + ddeg)

    @property
    def pix_item(self):
        """The picture's item, None until it has been read."""
        return self._pix_item

    # entry: fp, x0, y0, pixmap, pts (N,2 raw), gsd
    def load(self, pixmap, scale=(1.0, 1.0), offset=(0.0, 0.0)):
        """The outline and its picture (see set_picture)."""
        self.show_outline()
        self.set_picture(pixmap, scale, offset)

    def set_picture(self, pixmap, scale=(1.0, 1.0), offset=(0.0, 0.0)):
        """pixmap: the window around the crown, possibly reduced -- `scale` raw px
        per pixmap px, its top-left `offset` raw px from (x0, y0). The scene stays
        in raw pixels (outline, handles, edits), the picture is just stretched.
        It replaces the one shown (another stretch, other bands, a finer read):
        the outline, the view and an edit under way stay as they are."""
        if pixmap is None or pixmap.isNull():
            return False
        sc = self.scene()
        fx, fy = float(scale[0]), float(scale[1])
        ox, oy = float(offset[0]), float(offset[1])
        c = self.mapToScene(self.viewport().rect().center())
        if self._pix_item is not None:
            sc.removeItem(self._pix_item)
        item = sc.addPixmap(pixmap)
        item.setTransform(QtGui.QTransform.fromScale(fx, fy))
        item.setPos(ox, oy)
        item.setTransformationMode(QtCore.Qt.SmoothTransformation)
        self._pix_item, self._pix_scale = item, (fx, fy)
        rect = QtCore.QRectF(ox, oy, pixmap.width() * fx, pixmap.height() * fy)
        if sc.sceneRect() != rect:
            sc.setSceneRect(rect)
            if self._auto_fit:
                self.fit()
            else:
                self.centerOn(c)
        self._update_sampling()
        return True

    def show_outline(self):
        """The crown in its (still empty) window: it can be seen, moved and
        zoomed before its picture has arrived."""
        sc = self.scene()
        self._pix_item = None
        self._draw_item = None
        if self._drawing:
            self._end_drawing()
        sc.clear()
        self._handles = []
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
        self._fitted = True
        self._auto_fit = True
        self._fit_size = self.viewport().size()
        self._update_sampling()

    def editable(self):
        return bool(self._handles)

    def set_editable(self, on):
        sc = self.scene()
        for h in self._handles:
            sc.removeItem(h)
        self._handles = []
        if on and self.poly_item is not None:
            pts = self._local_pts()
            # an outline shrunk or grown has hundreds of vertices (the buffer's
            # round corners): a handle every few of them, as in a viewer
            step = max(1, int(math.ceil(len(pts) / float(self.MAX_HANDLES))))
            for i in range(0, len(pts), step):
                h = _Handle(self, i, pts[i][0], pts[i][1], 4)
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
        self._push_undo()
        self.entry["pts"] = np.asarray(self.entry["pts"], np.float64) + (dx, dy)
        self.poly_item.setPos(0, 0)
        self.poly_item.setPolygon(self._local_poly())
        editing = bool(self._handles)
        self.set_editable(editing)
        self.edited.emit(self)

    def _edit_finished(self):
        self.edited.emit(self)

    # ---- the outline as a whole: replace, undo ----
    def _push_undo(self, pts=None):
        """Remember the outline as it is (or was: `pts`) before a change."""
        st = self.entry.setdefault("_undo", [])
        st.append(np.asarray(self.entry["pts"] if pts is None else pts, np.float64).copy())
        del st[:-self.UNDO_MAX]

    def can_undo(self):
        return bool(self.entry.get("_undo"))

    def _apply_points(self, pts):
        self.entry["pts"] = np.asarray(pts, np.float64).reshape(-1, 2)
        if self.poly_item is not None:
            self.poly_item.setPos(0, 0)
            self.poly_item.setPolygon(self._local_poly())
        self.set_editable(bool(self._handles))

    def set_points(self, pts):
        """Replace the outline (raw pixels of the image), as an edit: it can be
        taken back and it is announced. False when `pts` is not an outline."""
        pts = np.asarray(pts, np.float64).reshape(-1, 2)
        if len(pts) < 3 or not np.isfinite(pts).all():
            return False
        if self.fixed_vertices and len(pts) != len(np.asarray(self.entry["pts"]).reshape(-1, 2)):
            return False
        self._push_undo()
        self._apply_points(pts)
        self.edited.emit(self)
        return True

    def undo(self):
        """Take the last change of the outline back. False when there is none."""
        st = self.entry.get("_undo") or []
        if not st or self._drawing:
            return False                    # (drawing: Ctrl+Z takes the last vertex back)
        self._apply_points(st.pop())
        self.edited.emit(self)
        return True

    # ---- "Edit this polygon": draw the outline again ----
    def drawing(self):
        return self._drawing

    def start_redraw(self):
        # an outline only: a point set stays what it is
        if self.poly_item is None or self._drawing or len(np.asarray(self.entry["pts"]).reshape(-1, 2)) < 3:
            return False
        if self.fixed_vertices:
            return False
        self._drawing = True
        self._draw_pts, self._draw_down = [], False
        self.setDragMode(QtWidgets.QGraphicsView.NoDrag)
        self.viewport().setCursor(QtCore.Qt.CrossCursor)
        pen = QtGui.QPen(self.poly_item.pen()); pen.setStyle(QtCore.Qt.DashLine)
        self.poly_item.setPen(pen)                   # the outline being replaced, until it is
        self.poly_item.set_movable(False)
        dp = QtGui.QPen(QtGui.QColor("#ffeb3b"), 0); dp.setCosmetic(True); dp.setWidthF(2.0)
        self._draw_item = QtWidgets.QGraphicsPolygonItem()
        self._draw_item.setPen(dp)
        self._draw_item.setBrush(QtGui.QBrush(QtGui.QColor(255, 235, 59, 30)))
        self._draw_item.setZValue(8)
        self.scene().addItem(self._draw_item)
        self.setFocus()
        self.drawing_changed.emit(self)
        return True

    def _end_drawing(self):
        self._drawing, self._draw_down = False, False
        it, self._draw_item = self._draw_item, None
        try:
            if it is not None and it.scene() is not None:
                it.scene().removeItem(it)
        except RuntimeError:
            pass
        try:
            if self.poly_item is not None:
                pen = QtGui.QPen(self.poly_item.pen()); pen.setStyle(QtCore.Qt.SolidLine)
                self.poly_item.setPen(pen)
                self.poly_item.set_movable(True)
        except RuntimeError:
            pass
        self.setDragMode(QtWidgets.QGraphicsView.ScrollHandDrag)
        self.viewport().unsetCursor()
        self.drawing_changed.emit(self)

    def cancel_redraw(self):
        if self._drawing:
            self._draw_pts = []
            self._end_drawing()

    def finish_redraw(self):
        """End the redraw: the outline drawn replaces the crown's (three
        vertices at least, else the old one is kept). True if it was replaced."""
        if not self._drawing:
            return False
        pts, self._draw_pts = list(self._draw_pts), []
        self._end_drawing()
        if len(pts) < 3:
            return False
        return self.set_points(np.asarray(pts, np.float64) + (self.entry["x0"], self.entry["y0"]))

    def _draw_add(self, p, force=False):
        """A vertex at scene point `p` (tile pixels); while tracing, only once
        the pointer is TRACE_STEP_PX screen pixels from the last one."""
        if not force and self._draw_pts:
            lx, ly = self._draw_pts[-1]
            if math.hypot(p.x() - lx, p.y() - ly) * self.view_scale() < self.TRACE_STEP_PX:
                return False
        self._draw_pts.append((float(p.x()), float(p.y())))
        return True

    def _draw_preview(self, hover=None):
        if self._draw_item is None:
            return
        pts = list(self._draw_pts)
        if hover is not None:
            pts.append((float(hover.x()), float(hover.y())))
        self._draw_item.setPolygon(QtGui.QPolygonF([QtCore.QPointF(x, y) for x, y in pts]))

    # zoom / pan
    def wheelEvent(self, ev):
        if ev.modifiers() & QtCore.Qt.ControlModifier:
            self.rotate_by(5.0 if ev.angleDelta().y() > 0 else -5.0)
            return
        f = 1.25 if ev.angleDelta().y() > 0 else 0.8
        self.scale(f, f)
        self._auto_fit = False
        self._update_sampling()
        self.view_changed.emit(self)

    def mousePressEvent(self, ev):
        if ev.button() == QtCore.Qt.LeftButton:
            self.setFocus()
            if not self._drawing and (ev.modifiers() & QtCore.Qt.ShiftModifier):
                self.start_redraw()                  # Shift + click, as in a viewer
            if self._drawing:
                self._draw_add(self.mapToScene(ev.pos()), force=True)
                self._draw_down = True
                self._draw_preview()
                ev.accept()
                return
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        if self._drawing:
            p = self.mapToScene(ev.pos())
            if self._draw_down:
                self._draw_add(p)                    # dragging traces the outline
            self._draw_preview(p)
            ev.accept()
            return
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev):
        if self._drawing:
            if ev.button() == QtCore.Qt.LeftButton:
                self._draw_down = False
            ev.accept()
            return
        super().mouseReleaseEvent(ev)
        self._auto_fit = False               # (panned, or about to be)
        self.view_changed.emit(self)

    def mouseDoubleClickEvent(self, ev):
        if self._drawing:
            self.finish_redraw()
            ev.accept()
            return
        self.fit()
        self.view_changed.emit(self)

    def enterEvent(self, ev):
        # the keys go to the tile under the pointer (- / +, Ctrl+Z), as they go
        # to the viewer under it in the grid
        try:
            if self.window().isActiveWindow() and not isinstance(
                    QtWidgets.QApplication.focusWidget(), (QtWidgets.QLineEdit, QtWidgets.QAbstractSpinBox)):
                self.setFocus(QtCore.Qt.MouseFocusReason)
        except Exception:
            pass
        super().enterEvent(ev)

    def keyPressEvent(self, ev):
        k, t = ev.key(), (ev.text() or "")
        if self._drawing:
            if k == QtCore.Qt.Key_Escape:
                self.cancel_redraw(); ev.accept(); return
            if k in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
                self.finish_redraw(); ev.accept(); return
            if k == QtCore.Qt.Key_Backspace or ev.matches(QtGui.QKeySequence.Undo):
                # Ctrl+Z took a change of the OLD outline back under the one
                # being drawn
                if self._draw_pts:
                    self._draw_pts.pop()
                    self._draw_preview()
                ev.accept(); return
        if ev.matches(QtGui.QKeySequence.Undo):
            self.undo(); ev.accept(); return
        # the viewer's own keys (ImageViewer.keyPressEvent)
        if k in (QtCore.Qt.Key_Plus, QtCore.Qt.Key_Equal) or t == "+":
            self.resize_requested.emit(self, +1); ev.accept(); return
        if k in (QtCore.Qt.Key_Minus, QtCore.Qt.Key_Underscore) or t in ("-", "_", "\u2212", "\u2013", "\u2014"):
            self.resize_requested.emit(self, -1); ev.accept(); return
        super().keyPressEvent(ev)

    def contextMenuEvent(self, ev):
        if self.poly_item is not None:
            self.menu_requested.emit(self, ev.globalPos())
        ev.accept()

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
        self._auto_fit = False               # the view another tile was given
        try:
            self.scale(s / cur, s / cur)
            cx, cy = self._local_pts().mean(axis=0)
            self.centerOn(cx + off[0] / g, cy + off[1] / g)
            self._update_sampling()
        finally:
            self._syncing = False


class CanopyBrowser(QtWidgets.QWidget):
    #: (run, key, (array, scale, offset, limits) or None, error or None), from a reading thread
    _read_done = QtCore.pyqtSignal(object, object, object, object)

    def __init__(self, finder_dialog):
        super().__init__(finder_dialog, QtCore.Qt.Window)
        self.dlg = finder_dialog
        self.pt = finder_dialog.pt
        self.setWindowTitle("Canopy browser")
        w, h = 1300, 820
        try:
            scr = finder_dialog.screen() if hasattr(finder_dialog, "screen") else None
            geo = scr.availableGeometry() if scr is not None else None
            if geo is not None and geo.width() > 200 and geo.height() > 200:
                w, h = min(w, geo.width() - 40), min(h, geo.height() - 60)
        except Exception:
            pass
        self.resize(w, h)
        self.setStyleSheet(D.STYLE)
        self.ctxs, self.results = {}, []
        self.entries = []
        self.visible = []
        self.page = 0
        #: - / + and "Edit this polygon" change how many vertices an outline
        #: has: not offered where the parent needs them kept (the alignment
        #: spots: `browser_outline_tools = False`)
        self.outline_tools = bool(getattr(finder_dialog, "browser_outline_tools", True))
        self._src_pts = {}                  # id(SourceContext) -> (it, its outline as edited here)
        self._pix_cache = OrderedDict()     # key -> (pixmap, scale, offset), least recently shown first
        self._limits_cache = {}
        self._reads = {}                    # key -> Future of a read queued or running
        self._run = 0                       # a read of an earlier run is not kept (set_entries)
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
        self.title = _Caption(elide=True)        # the source's name: never the window's width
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
                             "view, a double-click refits.\n"
                             "An outline is edited here as in a viewer: - / + shrink / grow it, "
                             "\u270e (or Shift + click) draws it again, Ctrl+Z takes a change back; "
                             "a right-click lists them. A saved crown changes in the grid as you edit.")
        self.save_all_btn = QtWidgets.QPushButton("Save all")
        self.save_all_btn.setToolTip("Save every outline not saved yet on this project's images")
        self.save_all_btn.clicked.connect(self._save_all)
        self.missing_btn = QtWidgets.QPushButton("Missing\u2026")
        self.missing_btn.setToolTip("Which of these crowns are saved on which images, and which are "
                                    "missing where (not found, not saved, never searched)")
        self.missing_btn.clicked.connect(self._check_missing)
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
                  self.filter, self.sync, self.edit, self.save_all_btn, self.missing_btn, self.export_btn):
            bar.addWidget(w, 1 if w is self.slider else 0)
        # A parent whose outlines are not crowns (viewer alignment's spots)
        # hides saving and export.
        self.allows_save = bool(getattr(self.dlg, "browser_allows_save", True))
        if not self.allows_save:
            self.save_all_btn.hide()
            self.export_btn.hide()
        if not self.allows_save or not hasattr(self.dlg, "check_coverage"):
            self.missing_btn.hide()
        lay.addLayout(bar)

    # ---------------- entries ----------------
    def set_entries(self, ctxs, results, src_rec=None, group=None):
        """`ctxs`: {crown group: SourceContext} (or one SourceContext)."""
        if not isinstance(ctxs, dict):
            ctxs = {ctxs.group: ctxs}
        self.ctxs, self.results = dict(ctxs), results
        self._drop_queued_reads()
        self._reads.clear()
        self._run += 1
        self._pix_cache.clear()             # a new run: the grid may show its images otherwise now
        self._limits_cache.clear()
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
        # (the context is the search's: an outline edited here is kept beside
        # it -- rebuilt from the context, the tile went back to the old outline
        # and the next edit wrote that over the record)
        kept = self._src_pts.get(id(ctx))
        src_pts = kept[1] if kept is not None and kept[0] is ctx else np.asarray(ctx.raw_pts)
        src = {"kind": "source", "fp": ctx.fp, "label": "SOURCE", "pts": np.asarray(src_pts),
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
        for e in out:
            e["_rec"] = self._record_sig(e)
        self.title.set_full(f"{len(out) - 1} image(s) with the crown — source {os.path.basename(ctx.fp)}")
        self.title.setToolTip(ctx.fp)
        self._apply_filter()

    def _saved_state(self, e):
        if e["kind"] == "source":
            return "saved"
        return self.dlg.results[e["row"]][2]

    def _model_current(self):
        """Do the tiles still index the parent's results? A parent that starts
        a new run replaces its list: the tiles of the run before are taken
        away rather than left to write into rows that are other results now."""
        if self.dlg.results is self.results:
            return True
        if self.entries or self.tiles:
            self.entries, self.visible = [], []
            try:
                self._build_page()
            except Exception:
                logging.debug("[canopy_browser] stale tiles not cleared", exc_info=True)
        return False

    # ---------------- saved crowns follow their records ----------------
    def _record_sig(self, e):
        """What the stored record of the entry's crown on its image holds (its
        points and their basis), None when there is none or the crown is not
        a saved one."""
        try:
            if e.get("external") or self._saved_state(e) not in ("saved", "replaced", "browser"):
                return None
            _k, rec = D.existing_record(self.pt, self.group, e["fp"])
            if rec is None:
                return None
            ref = rec.get("image_ref_size") or {}
            return (np.asarray(rec.get("points"), np.float64).tobytes(), ref.get("w"), ref.get("h"),
                    str(rec.get("coord_space") or "image"))
        except Exception:
            return None

    def sync_saved(self):
        """Bring the tiles of SAVED crowns up to date with their records: an
        outline changed in the main window since the tile was made is taken
        over (the tile kept the old one, and the next edit here wrote it back
        over the newer), and a crown deleted in the grid is "not saved" again.
        Called when the browser gets the focus back. Returns how many entries
        changed."""
        if not self._model_current():
            return 0
        n = 0
        for e in list(self.entries):
            if e.get("external"):
                continue
            target = e["kind"] == "target"
            if target and self._saved_state(e) not in ("saved", "replaced", "browser"):
                continue
            try:
                _k, rec = D.existing_record(self.pt, self.group, e["fp"])
                if rec is None:
                    if target:
                        self.dlg.results[e["row"]][2] = ""
                        self.dlg._update_row(e["row"])
                        e["_rec"] = None
                        n += 1
                    continue
                sig = self._record_sig(e)
                if e.get("_rec") is None or sig is None or sig == e["_rec"]:
                    e["_rec"] = sig             # (saved after the tile was made: nothing to take over)
                    continue
                tg = CF.frame_for(e["fp"], fetch_missing=False, ax=e.get("ax") or {})
                now = np.asarray(tg.from_record(rec), np.float64).reshape(-1, 2)
                if len(now) < 1 or not np.isfinite(now).all():
                    continue
                e["_rec"] = sig
                e["pts"] = now
                e.pop("_undo", None)            # steps back would lead to the outline replaced elsewhere
                if target:
                    r = self.dlg.results[e["row"]][0]
                    r.raw_pts = now.copy()
                    r.record_points = [(float(x), float(y)) for x, y in rec.get("points")]
                    r.image_ref_size = dict(rec.get("image_ref_size") or {})
                elif self.ctx is not None:
                    self._src_pts[id(self.ctx)] = (self.ctx, now.copy())
                for tile, _box in self.tiles:
                    if tile.entry is e and not tile.drawing():
                        tile._apply_points(now)
                n += 1
            except Exception:
                logging.exception("[canopy_browser] %s not brought up to date with its record", e.get("fp"))
        if n:
            self.refresh_page()
        return n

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

    def _look_of(self, e):
        """What decides how the grid draws this tile's image: its display
        bands and its stretch (D.display_look)."""
        try:
            return D.display_look(self.pt, e["fp"], e.get("ax") or {}, CF.file_band_count(e["fp"]))
        except Exception:
            logging.debug("[canopy_browser] the display of %s not read", e["fp"], exc_info=True)
            return (tuple(CF.target_bands(e["fp"], self.ctx.bands)), None)

    #: a remote picture is shown first from the overview that is at least this
    #: many px across, then at TILE_MAX_PX: a 1,700 px window is 49 map tiles
    #: at full resolution and 16 one level up
    REMOTE_FIRST_PX = 600
    #: windows read at a time (each remote one already fetches its tiles in parallel)
    READERS = 3
    #: pictures kept
    PICTURES_KEPT = 120

    @staticmethod
    def _picture_key(e, look, fine):
        return (D._norm(e["fp"]), e["x0"], e["y0"], e["x1"], e["y1"], look, bool(fine))

    def _factors(self, e):
        """Raw px per picture px asked for: (first picture, final picture)."""
        span = max(e["x1"] - e["x0"], e["y1"] - e["y0"])
        final = span / float(self.TILE_MAX_PX)
        final = final if final > 1.5 else 1.0
        if remote_raster.is_cogref(e["fp"]):
            return max(final, span / float(self.REMOTE_FIRST_PX)), final
        return final, final

    def _shown_picture(self, e, look):
        """The best picture already read for this entry, or None."""
        for fine in (True, False):
            key = self._picture_key(e, look, fine)
            hit = self._pix_cache.get(key)
            if hit is not None:
                self._pix_cache.move_to_end(key)
                return hit
        return None

    def _keep_picture(self, key, pic):
        """A picture read (_read_picture), as it is shown: kept, and returned."""
        u8, scale, offset, lim = pic
        if len(self._limits_cache) > 400:
            self._limits_cache.clear()
        self._limits_cache.setdefault((key[0], key[5]), lim)
        hit = self._pix_cache[key] = (_qpixmap(u8), scale, offset)
        self._pix_cache.move_to_end(key)
        while len(self._pix_cache) > self.PICTURES_KEPT:
            self._pix_cache.popitem(last=False)
        return hit

    def _pixmap_for(self, e):
        """(pixmap, (raw px per pixmap px x, y), offset of its corner from (x0, y0)),
        read here and now when it is not kept."""
        look = self._look_of(e)
        hit = self._shown_picture(e, look)
        if hit is None:
            ax, bands = e.get("ax") or {}, [int(b) for b in look[0]]
            cx, cy = np.asarray(e["pts"], np.float64).mean(axis=0)
            pic = self._read_picture(self._read_args(e), look, self._factors(e)[1], *self._limits_for(
                e, look, lambda tile: D.display_limits(self.pt, self.dlg.frames, e["fp"], ax, bands, tile=tile,
                                                       centre=(float(cx), float(cy)))))
            hit = self._keep_picture(self._picture_key(e, look, True), pic)
        return hit

    def _limits_for(self, e, look, solve):
        """(limits known, limits, how to find them)."""
        key = (D._norm(e["fp"]), look)
        return key in self._limits_cache, self._limits_cache.get(key), solve

    def _read_args(self, e):
        return self.dlg.frames, e["fp"], e.get("ax") or {}, (e["x0"], e["y0"], e["x1"], e["y1"])

    @staticmethod
    def _read_picture(what, look, factor, known, lim, solve):
        """(uint8 picture, raw px per picture px, its corner from (x0, y0), limits)
        of a window, as the grid draws the image it comes from: the bands the
        grid shows (`look`, D.display_look), mapped with the stretch the grid
        shows that image with (D.display_limits: the viewer's own limits when
        the image is on screen, else the same statistic of the image -- not of
        this window), NoData white. A window stretched by its own percentiles
        gave a 30-pixel piece of forest the whole range from black to white: a
        crown as green as any other. Runs in any thread: no widget, no Qt."""
        frames, fp, ax, (x0, y0, x1, y1) = what
        # the post-.ax frame: oriented, cropped and stretched-from like the viewer;
        # reduced (a COG overview, a JPEG decoded at 1/2-1/8) when it is large.
        # THIS image's bands, as the grid shows it -- not the bands of the
        # image the crown came from: a 284-band scene found from an RGB
        # orthomosaic was drawn with its bands 1-3 (grey noise), and an RGB
        # orthomosaic has none of the bands a scene is shown with (a tile
        # with no band took the program down, see D.qimage_from_u8)
        bands = [int(b) for b in look[0]]
        # each band read once (an RGB composite may name one band twice)
        uniq = sorted(set(bands), key=bands.index)
        # zero is a value here, not "no data": only what the image itself
        # marks as NoData is drawn as such (white, like the grid)
        arr, valid, f, o = frames.read(fp, ax, x0, y0, x1, y1, uniq, factor=factor, zero_is_nodata=False)
        if uniq != bands and arr.ndim == 3 and arr.shape[2] == len(uniq):
            arr = arr[:, :, [uniq.index(b) for b in bands]]
        fx, fy = f if f else (1.0, 1.0)
        ox, oy = o if o else (x0, y0)
        if not known:
            try:
                lim = solve((arr, valid))
            except Exception:
                logging.debug("[canopy_browser] no display limits for %s", fp, exc_info=True)
                lim = None
        if lim is None or arr.ndim != 3 or len(lim[0]) != arr.shape[2]:
            stats = valid & (np.nan_to_num(arr) != 0).any(axis=2) if arr.ndim == 3 and arr.shape[2] else valid
            u8 = CF.to_uint8(arr, stats)
        else:
            u8 = CF.to_uint8_limits(arr, lim[0], lim[1])
        try:
            wh = frames.size(fp, ax)
            if wh and u8.ndim == 3 and u8.shape[2]:
                h, w = u8.shape[:2]
                xs = float(ox) + (np.arange(w) + 0.5) * float(fx)
                ys = float(oy) + (np.arange(h) + 0.5) * float(fy)
                inside = ((ys >= 0) & (ys < wh[1]))[:, None] & ((xs >= 0) & (xs < wh[0]))[None, :]
                u8[inside & ~valid] = 255
        except Exception:
            logging.debug("[canopy_browser] NoData not painted for %s", fp, exc_info=True)
        return u8, (float(fx), float(fy)), (float(ox) - x0, float(oy) - y0), lim

    # ---------------- reading in threads ----------------
    def _request(self, e, look, fine=False):
        """Queue the read of this entry's picture, unless it is already. What
        the viewers and the project say is asked here, in the interface's
        thread; the thread reads the image."""
        key = self._picture_key(e, look, fine)
        if key in self._reads:
            return
        what, factor = self._read_args(e), self._factors(e)[1 if fine else 0]
        frames, pt, plan = self.dlg.frames, self.pt, None
        known, lim, _s = self._limits_for(e, look, None)
        if not known:
            try:
                cx, cy = np.asarray(e["pts"], np.float64).mean(axis=0)
                plan = D.display_limits_plan(pt, e["fp"], e.get("ax") or {}, look[0], (float(cx), float(cy)))
            except Exception:
                logging.debug("[canopy_browser] no display limits for %s", e["fp"], exc_info=True)
                known = True
        done, run, read_picture = self._read_done, self._run, self._read_picture

        def read():
            pic = err = None
            try:
                pic = read_picture(what, look, factor, known, lim,
                                   lambda tile: D.display_limits_solve(plan, pt, frames, tile))
            except Exception as ex:
                if isinstance(ex, remote_raster.RemoteError):
                    logging.warning("[canopy_browser] %s: %s", what[1], ex)
                else:
                    logging.exception("[canopy_browser] %s", what[1])
                err = str(ex) or ex.__class__.__name__
            try:
                done.emit(run, key, pic, err)
            except RuntimeError:                      # the window was deleted meanwhile
                pass

        self._reads[key] = self._pool.submit(read)

    def _request_finer(self, e, look, hit):
        """Queue the final picture of a remote image when `hit` is its first one."""
        if remote_raster.is_cogref(e["fp"]) and hit[1][0] > self._factors(e)[1] * 1.01:
            self._request(e, look, fine=True)

    def _drop_queued_reads(self, keep=()):
        """Forget the reads not started yet, except those for `keep` (keys)."""
        for key, fut in list(self._reads.items()):
            if key not in keep and fut.cancel():
                del self._reads[key]

    def _show_picture_of(self, tile):
        """The tile's picture, as the grid shows its image now: the one kept,
        else asked for (it is shown when it arrives, _on_read_done)."""
        e = tile.entry
        look = tile._look = self._look_of(e)
        hit = self._shown_picture(e, look)
        if hit is None:
            self._set_state(tile, loading=True)
            self._request(e, look)
        else:
            tile.set_picture(*hit)
            self._set_state(tile)
            self._request_finer(e, look, hit)

    def _on_read_done(self, run, key, pic, err):
        if run != self._run:
            return
        self._reads.pop(key, None)
        look, fine, hit = key[5], key[-1], None
        if pic is not None:
            try:
                hit = self._keep_picture(key, pic)
            except Exception as ex:
                logging.exception("[canopy_browser] %s", key[0])
                err = str(ex) or ex.__class__.__name__
        for tile, _w in self.tiles:
            e = tile.entry
            if tile._look != look or self._picture_key(e, look, fine) != key:
                continue
            if hit is not None:
                tile.set_picture(*hit)
                self._set_state(tile)
                self._request_finer(e, look, hit)
            elif not fine:                            # a finer one that fails leaves the first
                self._set_state(tile, err)

    def _caption_of(self, tile):
        return self._info_text(tile.entry) + (
            " · <span style='color:#757575'>loading…</span>" if tile.loading else "")

    def _set_state(self, tile, error=None, loading=False):
        """What the tile says about its picture."""
        tile.loading, tile.error = bool(loading), error
        tile.head.set_full(self._caption_of(tile))
        tile.note.setText(f"<span style='color:#c62828'>Not loaded. {html.escape(error or '')}</span>")
        tile.note.setVisible(bool(error))
        tile.retry_btn.setVisible(bool(error))

    def _retry(self):
        """Read every picture of the page that is missing again, now."""
        remote_raster.forget_outages()
        for tile, _w in self.tiles:
            if tile.pix_item is None:
                self._show_picture_of(tile)

    def hideEvent(self, ev):
        self._drop_queued_reads()
        super().hideEvent(ev)

    def showEvent(self, ev):
        super().showEvent(ev)
        for tile, _w in self.tiles:                   # reads dropped when it was hidden
            if tile.pix_item is None and not tile.error:
                self._show_picture_of(tile)

    def refresh_pictures(self):
        """Draw again the tiles whose image the grid now shows otherwise (the
        stretch or the bands were changed in the main window): the picture
        only -- the outline, the zoom and an edit under way stay. Called when
        the browser gets the focus back; costs a look-up per tile when nothing
        changed. Returns the number of tiles drawn again."""
        n = 0
        if not self._model_current():
            return n
        for t, _w in self.tiles:
            e = getattr(t, "entry", None)
            if e is None or getattr(t, "_look", None) is None:
                continue
            look = self._look_of(e)
            if look == t._look:
                continue
            try:
                if t.pix_item is None or remote_raster.is_cogref(e["fp"]):
                    self._show_picture_of(t)        # not in the interface's thread: it may wait for a server
                else:
                    t.set_picture(*self._pixmap_for(e))
                    t._look = look
                n += 1
            except Exception:
                logging.exception("[canopy_browser] %s not drawn again", e["fp"])
        return n

    def changeEvent(self, ev):
        super().changeEvent(ev)
        try:
            if ev.type() == QtCore.QEvent.ActivationChange and self.isActiveWindow() and self.tiles:
                QtCore.QTimer.singleShot(0, self._refresh_pictures_safely)
        except Exception:
            logging.debug("[canopy_browser] activation not handled", exc_info=True)

    def _refresh_pictures_safely(self):
        try:
            self.sync_saved()
            self.refresh_pictures()
        except RuntimeError:
            pass                              # the browser was closed meanwhile
        except Exception:
            logging.exception("[canopy_browser] the tiles were not drawn again")

    def _build_page(self):
        for t, w in self.tiles:
            # hidden, and left where it is until it is deleted. Given no parent
            # while its first show was still queued, a tile came up as a window
            # of its own for a moment (1,500 - 2,300 px wide, one per tile, at
            # every Save all).
            w.hide()
            self.grid.removeWidget(w)
            w.deleteLater()
        self.tiles = []
        cols = self.cols.value()
        # every cell of the page the same size, whatever its image
        for c in range(max(cols, self.grid.columnCount())):
            self.grid.setColumnStretch(c, 1 if c < cols else 0)
        for r in range(max(self.rows.value(), self.grid.rowCount())):
            self.grid.setRowStretch(r, 1 if r < self.rows.value() else 0)
        start = self.page * self.per_page()
        shown = self.visible[start:start + self.per_page()]
        # the page left behind must not be read before this one
        looks = [(e, self._look_of(e)) for e in shown]
        self._drop_queued_reads(keep={self._picture_key(e, look, fine) for e, look in looks for fine in (False, True)})
        for k, e in enumerate(shown):
            # every widget of a tile is a child of its box from the start:
            # a button made visible before it had a parent (setVisible on
            # "Save") was shown as a window of its own, one per tile
            box = QtWidgets.QFrame(self.grid_host)
            box.setFrameShape(QtWidgets.QFrame.StyledPanel)
            v = QtWidgets.QVBoxLayout(box)
            v.setContentsMargins(3, 3, 3, 3)
            v.setSpacing(2)
            name = _Caption(os.path.basename(e["fp"]), elide=True, parent=box)
            f_ = name.font(); f_.setBold(True); name.setFont(f_)
            name.setToolTip(e["fp"])
            head = _Caption(self._info_text(e), parent=box)
            head.setToolTip(e["fp"])
            v.addWidget(name)
            v.addWidget(head)
            tile = CanopyTile(e, box)
            tile.fixed_vertices = not self.outline_tools
            tile.head = head
            tile.note = QtWidgets.QLabel(box)
            tile.note.setWordWrap(True)
            tile.retry_btn = QtWidgets.QPushButton("Retry", box)
            tile.retry_btn.setToolTip("Read the pictures of this page that did not load again")
            tile.retry_btn.clicked.connect(lambda _c=False: self._retry())
            top = QtWidgets.QHBoxLayout()
            top.addWidget(tile.note, 1); top.addWidget(tile.retry_btn)
            v.addLayout(top)
            tile.show_outline()
            self._show_picture_of(tile)
            tile.view_changed.connect(self._on_view_changed)
            tile.edited.connect(self._on_edited)
            tile.resize_requested.connect(self._resize_outline)
            tile.menu_requested.connect(self._tile_menu)
            tile.drawing_changed.connect(self._on_drawing_changed)
            v.addWidget(tile, 1)
            btns = QtWidgets.QHBoxLayout()
            b_save = QtWidgets.QPushButton("Save", box)
            b_rej = QtWidgets.QPushButton("Reject", box)
            b_grid = QtWidgets.QPushButton("Show in grid", box)
            b_use = QtWidgets.QPushButton("Use this frame", box)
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
            b_rl = QtWidgets.QPushButton("⟲", box)
            b_rr = QtWidgets.QPushButton("⟳", box)
            for b, d, tip in ((b_rl, -90.0, "anticlockwise"), (b_rr, 90.0, "clockwise")):
                b.setFixedWidth(30)
                b.setToolTip(f"Rotate this view 90° {tip} (Ctrl + wheel: 5°). The image file is not "
                             f"changed; a crown moved here lands where you put it on the image.")
                b.clicked.connect(lambda _c=False, t=tile, d=d: t.rotate_by(d))
            # the outline's tools, under the names and keys a viewer gives them
            b_minus = QtWidgets.QPushButton("\u2212", box)
            b_plus = QtWidgets.QPushButton("+", box)
            b_draw = QtWidgets.QPushButton("\u270e", box)
            b_draw.setCheckable(True)
            b_minus.setToolTip("Shrink the outline one step (the - key, as in a viewer)")
            b_plus.setToolTip("Grow the outline one step (the + key, as in a viewer)")
            b_draw.setToolTip("Edit this polygon: draw the outline again. Click to place vertices or "
                              "drag to trace it; double-click or Enter ends, Backspace takes the last "
                              "vertex back, Esc keeps the old outline. (Shift + click in the picture "
                              "starts it too.)")
            b_minus.clicked.connect(lambda _c=False, t=tile: self._resize_outline(t, -1))
            b_plus.clicked.connect(lambda _c=False, t=tile: self._resize_outline(t, +1))
            b_draw.clicked.connect(lambda on=False, t=tile: (t.start_redraw() if on else t.cancel_redraw()))
            can_edit = tile.poly_item is not None and len(np.asarray(e["pts"]).reshape(-1, 2)) >= 3
            for b in (b_minus, b_plus, b_draw):
                b.setFixedWidth(30)
                b.setEnabled(can_edit and self.outline_tools)
                b.setVisible(self.outline_tools)
            for b in (b_use, b_save, b_rej, b_grid, b_minus, b_plus, b_draw, b_rl, b_rr):
                if b in (b_use, b_save, b_rej, b_grid):
                    b.setMinimumWidth(34)       # the buttons give way before the window grows
                btns.addWidget(b)
            v.addLayout(btns)
            box._name, box._head, box._b_save = name, head, b_save
            box._b_draw, box._b_minus, box._b_plus, box._b_grid = b_draw, b_minus, b_plus, b_grid
            self.grid.addWidget(box, k // cols, k % cols)
            self.tiles.append((tile, box))
            if self.edit.isChecked():
                tile.set_editable(True)

    def _head_text(self, e):
        """The whole caption of a tile: its file name, then _info_text."""
        name = os.path.basename(e["fp"])
        return f"<b>{name}</b>{' ' if e['kind'] == 'source' else ' · '}{self._info_text(e)}"

    def _info_text(self, e):
        """The caption's second line: root, status, score, saved or not."""
        if e["kind"] == "source":
            return "<span style='color:#00838f'>source</span>"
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
        return (f"{e['label']} · {e.get('status_text') or D.STATUS_TEXT.get(e['status'], e['status'])}{sc}"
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
        """The outline of a tile changed (moved, reshaped, shrunk, grown, drawn
        again, a change taken back): the grid follows. A saved crown's record
        is rewritten and its viewer redrawn; a found crown not saved yet has
        its dashed outline in the grid moved with it."""
        e = tile.entry
        if not self._model_current():
            return
        if e["external"]:
            self._update_result(e)
            return
        pts, ref, _inside = self._record_space(e)
        st = self._saved_state(e)
        if st in ("saved", "replaced", "browser"):
            if D.update_record_points(self.pt, self.group, e["fp"], pts, ref):
                D.refresh_after_save(self.pt, [e["fp"]], pairs=[(e["fp"], self.group)])
            e["_rec"] = self._record_sig(e)
        if e["kind"] == "source" and self.ctx is not None:
            self._src_pts[id(self.ctx)] = (self.ctx, np.asarray(e["pts"], np.float64).copy())
        if e["kind"] == "target":
            self._update_result(e, pts, ref)
            if hasattr(self.dlg, "temp_outline_follow"):
                self.dlg.temp_outline_follow(e["row"])

    # ---------------- the outline's tools ----------------
    def _tile_box(self, tile):
        return next((w for t, w in self.tiles if t is tile), None)

    def _resize_outline(self, tile, sign):
        """- / + : shrink or grow a tile's outline one step, as the keys do on
        a selected polygon in a viewer (ProjectTab.resize_selected_polygons):
        the same step (polygon_resize_step) and the same geometry
        (shrink_or_swell_shapely_polygon). True if the outline changed."""
        e = tile.entry
        pts = [(float(x), float(y)) for x, y in np.asarray(e["pts"], np.float64).reshape(-1, 2)]
        if len(pts) < 3 or tile.drawing() or not self.outline_tools:
            return False                    # (a grown outline has other vertices: see outline_tools)
        step = float(getattr(self.pt, "polygon_resize_step", 0.07) or 0.07)
        fn = getattr(self.pt, "shrink_or_swell_shapely_polygon", None)
        if fn is None:
            from .project_tab import ProjectTab
            fn = lambda p, factor, swell: ProjectTab.shrink_or_swell_shapely_polygon(  # noqa: E731
                None, p, factor=factor, swell=swell)
        new = fn(pts, factor=step, swell=sign > 0)
        new = [(float(x), float(y)) for x, y in (new or [])]
        if len(new) > 3 and new[0] == new[-1]:
            new = new[:-1]                  # shapely closes the ring; outlines here are open
        if len(new) < 3 or new == pts:
            return False
        return tile.set_points(new)

    def _on_drawing_changed(self, tile):
        box = self._tile_box(tile)
        b = getattr(box, "_b_draw", None) if box is not None else None
        if b is not None:
            b.blockSignals(True)
            b.setChecked(tile.drawing())
            b.blockSignals(False)

    def tile_menu_actions(self, tile):
        """The right-click menu of a tile's outline: [(text, callable or None,
        enabled)] -- the entries of a polygon's menu in a viewer that apply
        here, under the same names, then this window's own."""
        e = tile.entry
        can = tile.poly_item is not None and len(np.asarray(e["pts"]).reshape(-1, 2)) >= 3
        box = self._tile_box(tile)
        save_on = bool(box is not None and box._b_save.isEnabled() and self.allows_save)
        out = [("Zoom to polygon", lambda: (tile.fit(), tile.view_changed.emit(tile)), True),
               None]
        if self.outline_tools:
            out.append(("Edit this polygon", tile.start_redraw, can and not tile.drawing()))
        out.append((("Hide vertices" if tile.editable() else "Edit vertices"),
                    lambda: tile.set_editable(not tile.editable()), can))
        if self.outline_tools:
            out += [("Shrink  (\u2212)", lambda: self._resize_outline(tile, -1), can),
                    ("Grow  (+)", lambda: self._resize_outline(tile, +1), can)]
        out += [("Undo the last change  (Ctrl+Z)", tile.undo, tile.can_undo() and not tile.drawing()),
                None,
                ("Show in grid", lambda: self._show_in_grid(e), not e["external"])]
        if self.allows_save:
            out.append(("Save", lambda: self._save(e), save_on))
        return out

    def _tile_menu(self, tile, pos):
        m = QtWidgets.QMenu(self)
        for a in self.tile_menu_actions(tile):
            if a is None:
                m.addSeparator()
                continue
            text, fn, on = a
            act = m.addAction(text)
            act.setEnabled(bool(on))
            act.triggered.connect(lambda _c=False, fn=fn: fn())
        m.exec_(pos)

    def _update_result(self, e, pts=None, ref=None, moved=True):
        """The result takes the tile's outline. `moved`: the user changed it
        (the result is marked so, and its frame and overlay follow) -- not for
        a Save, which changes nothing of the outline."""
        r = self.dlg.results[e["row"]][0]
        r.raw_pts = np.asarray(e["pts"], np.float64)
        if pts is not None:
            r.record_points, r.image_ref_size = pts, ref
        if not moved:
            return
        r.extra["moved"] = True
        if hasattr(self.dlg, "crown_moved"):          # the frame (and its overlay) follow the crown
            self.dlg.crown_moved(e["row"])

    def refresh_page(self):
        """A save changed what the tiles say, not what they show: their captions
        and Save buttons are brought up to date where they are. Rebuilding the
        page for that threw away every tile's zoom and position, twice per
        Save all."""
        if not self._model_current():
            return
        start = self.page * self.per_page()
        now = self.visible[start:start + self.per_page()]
        if len(now) != len(self.tiles) or any(t.entry is not e for (t, _w), e in zip(self.tiles, now)):
            self._build_page()
            return
        for tile, box in self.tiles:
            e = tile.entry
            box._head.set_full(self._caption_of(tile))
            st = self._saved_state(e)
            box._b_save.setEnabled(e["kind"] == "target" and not e["external"]
                                   and st not in ("saved", "replaced", "browser"))

    def result_changed(self, row):
        """The dialog moved, rejected or restored a result: follow it."""
        if not self._model_current():
            return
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
        self.refresh_page()

    def _check_missing(self):
        """The crowns of this window: on which images each is saved, where it is missing."""
        if hasattr(self.dlg, "check_coverage"):
            self.dlg.check_coverage(groups=list(self.ctxs) or None)

    def _save(self, e):
        if not self._model_current():
            return
        pts, ref, inside = self._record_space(e)
        self._update_result(e, pts, ref, moved=False)      # (a Save marked the result "moved by the user")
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
            if hasattr(self.dlg, "_drop_temp_outline"):
                # the dashed "not saved yet" outline: the grid drew it over
                # the saved crown until the window was closed
                self.dlg._drop_temp_outline(e["row"])
            D.refresh_after_save(self.pt, [e["fp"]], pairs=[(e["fp"], self.group)])
            e["_rec"] = self._record_sig(e)
        self.refresh_page()

    def _reject(self, e):
        """Leave this image out of Save all and the export (the dialog's table
        can restore it). It only left this window before: the export kept it."""
        if not self._model_current():
            return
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
        if e.get("row") is None or not self._model_current():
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


# ════════════════════════════════════════════════════════
# Which crowns are on which images
# ════════════════════════════════════════════════════════
def _short_name(fp, n=26):
    name = os.path.basename(str(fp))
    return name if len(name) <= n else name[:n // 2 - 1] + "\u2026" + name[-(n - n // 2):]


class _CoverageModel(QtCore.QAbstractTableModel):
    """Crowns down, images across (D.crown_coverage). Column 0 is the crown,
    column 1 the number of images it is missing on."""

    FIXED = 2
    #: state -> (text colour, cell colour): set together, so a dark theme
    #: never puts its light text on a pale cell
    COLOURS = {"saved": ("#1b6e20", None), "source": ("#00695c", None),
               "outside": ("#9e9e9e", None), "skip": ("#9e9e9e", None),
               "unsearched": ("#5d4037", "#fff3cd"), "notfound": ("#7f1d1d", "#f8d7da"),
               "unsaved": ("#6d4c00", "#ffe0b2"), "rejected": ("#424242", "#e0e0e0")}

    def __init__(self, parent=None):
        super().__init__(parent)
        self.images, self.rows = [], []

    def set_rows(self, images, rows):
        self.beginResetModel()
        self.images, self.rows = list(images), list(rows)
        self.endResetModel()

    def rowCount(self, parent=QtCore.QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QtCore.QModelIndex()):
        return 0 if parent.isValid() else self.FIXED + len(self.images)

    def text_of(self, row, col):
        r = self.rows[row]
        if col == 0:
            return str(r["group"])
        if col == 1:
            return str(r["missing"]) if r["missing"] else ""
        return D.COVER_TEXT[r["cells"][col - self.FIXED]][0]

    def missing_on(self, row):
        r = self.rows[row]
        return [self.images[j]["fp"] for j, s in enumerate(r["cells"]) if s in D.COVER_MISSING]

    def data(self, index, role=QtCore.Qt.DisplayRole):
        if not index.isValid():
            return None
        row, col = index.row(), index.column()
        r = self.rows[row]
        if role == QtCore.Qt.DisplayRole:
            return self.text_of(row, col)
        if col == 0:
            return f"{r['group']}: drawn on {r['source']}" if role == QtCore.Qt.ToolTipRole else None
        if role == QtCore.Qt.TextAlignmentRole:
            return int(QtCore.Qt.AlignCenter)
        if col == 1:
            if role == QtCore.Qt.ToolTipRole:
                names = [os.path.basename(f) for f in self.missing_on(row)]
                return ("Missing on:\n" + "\n".join(names[:40]) + ("\n\u2026" if len(names) > 40 else "")) \
                    if names else "Saved on every image it falls in"
            return None
        j = col - self.FIXED
        s = r["cells"][j]
        if role == QtCore.Qt.ToolTipRole:
            note = r["notes"].get(j)
            return (f"{r['group']} on {os.path.basename(self.images[j]['fp'])}: {D.COVER_TEXT[s][1]}"
                    + (f" ({note})" if note else ""))
        fg, bg = self.COLOURS.get(s, (None, None))
        if role == QtCore.Qt.ForegroundRole and fg:
            return QtGui.QBrush(QtGui.QColor(fg))
        if role == QtCore.Qt.BackgroundRole and bg:
            return QtGui.QBrush(QtGui.QColor(bg))
        return None

    def headerData(self, section, orientation, role=QtCore.Qt.DisplayRole):
        if orientation != QtCore.Qt.Horizontal:
            return section + 1 if role == QtCore.Qt.DisplayRole else None
        if section < self.FIXED:
            if role == QtCore.Qt.DisplayRole:
                return ("Crown", "Missing on")[section]
            if role == QtCore.Qt.ToolTipRole:
                return ("The crown", "On how many of these images the crown is missing")[section]
            return None
        img = self.images[section - self.FIXED]
        if role == QtCore.Qt.DisplayRole:
            return _short_name(img["fp"])
        if role == QtCore.Qt.ToolTipRole:
            return f"{img['fp']}" + (f"\nroot: {img['root']}" if img.get("root") else "")
        return None


class CoverageWindow(QtWidgets.QDialog):
    """Which crowns are saved on which images of the project, and which are
    missing where (D.crown_coverage): after a search and Save all, the crowns
    that were not found, not saved or never searched are one list instead of
    something to look for image by image. Opened from the Find canopy window
    ("Missing crowns…") and by Save all when something is still missing."""

    def __init__(self, finder_dialog):
        super().__init__(finder_dialog)
        self.dlg, self.pt = finder_dialog, finder_dialog.pt
        self.cov, self.groups = None, None
        self.setWindowTitle("Crowns on the images")
        self.setStyleSheet(D.STYLE)
        self.resize(860, 440)
        lay = QtWidgets.QVBoxLayout(self)
        self.summary = QtWidgets.QLabel()
        self.summary.setWordWrap(True)
        lay.addWidget(self.summary)
        top = QtWidgets.QHBoxLayout()
        self.show_box = QtWidgets.QComboBox()
        for label, key in (("Crowns missing somewhere", "missing"), ("All crowns", "all"),
                           ("Crowns saved everywhere", "complete")):
            self.show_box.addItem(label, key)
        self.show_box.currentIndexChanged.connect(lambda _i: self._refill())
        self.find = QtWidgets.QLineEdit()
        self.find.setPlaceholderText("filter crowns\u2026")
        self.find.textChanged.connect(lambda _t: self._refill())
        top.addWidget(QtWidgets.QLabel("Show:")); top.addWidget(self.show_box); top.addWidget(self.find, 1)
        lay.addLayout(top)
        self.model = _CoverageModel(self)
        self.view = QtWidgets.QTableView()
        self.view.setModel(self.model)
        self.view.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.view.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectItems)
        self.view.verticalHeader().setDefaultSectionSize(20)
        self.view.horizontalHeader().setDefaultSectionSize(132)
        self.view.horizontalHeader().setMinimumSectionSize(40)
        self.view.setWordWrap(False)
        self.view.setToolTip("\u2713 saved \u00b7 \u2013 not in this image.\n"
                             "Double-click a cell: a saved crown is shown on that image, any other "
                             "on the image it was drawn on.")
        self.view.doubleClicked.connect(self._open)
        lay.addWidget(self.view, 1)
        bar = QtWidgets.QHBoxLayout()
        self.tick_btn = QtWidgets.QPushButton("Tick these crowns")
        self.tick_btn.setToolTip("Tick the crowns listed here in the Find canopy window and untick the "
                                 "others: Find then searches only them")
        self.tick_btn.clicked.connect(self._tick)
        self.again_btn = QtWidgets.QPushButton("Check again")
        self.again_btn.setToolTip("Look again at what the project holds now")
        self.again_btn.clicked.connect(self._again)
        self.copy_btn = QtWidgets.QPushButton("Copy")
        self.copy_btn.setToolTip("Copy the rows shown (tab-separated: paste into a spreadsheet)")
        self.copy_btn.clicked.connect(self.copy_rows)
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(self.close)
        bar.addWidget(self.tick_btn); bar.addWidget(self.again_btn); bar.addWidget(self.copy_btn)
        bar.addStretch(1); bar.addWidget(close)
        lay.addLayout(bar)

    def set_coverage(self, cov, groups=None, show=None):
        """`cov`: a D.crown_coverage result; `groups`: the crowns it was asked
        for (None: every crown of the list), kept for "Check again"; `show`:
        "missing" / "all" / "complete" (None: as it is)."""
        self.cov, self.groups = cov, groups
        if show is not None:
            self.show_box.blockSignals(True)
            self.show_box.setCurrentIndex(max(0, self.show_box.findData(show)))
            self.show_box.blockSignals(False)
        self._refill()
        if show is None and not self.model.rows and self.show_box.currentData() == "missing" \
                and not self.find.text() and cov and cov["rows"]:
            # nothing is missing: the whole table rather than an empty one
            self.show_box.setCurrentIndex(self.show_box.findData("all"))

    def shown_groups(self):
        return [r["group"] for r in self.model.rows]

    def _refill(self):
        cov = self.cov or {"images": [], "rows": [], "counts": None}
        what = self.show_box.currentData()
        t = self.find.text().strip().lower()
        rows = [r for r in cov["rows"]
                if (what == "all" or (what == "missing") == bool(r["missing"]))
                and (not t or t in str(r["group"]).lower())]
        self.model.set_rows(cov["images"], rows)
        self.view.setColumnWidth(0, 170)
        self.view.setColumnWidth(1, 78)
        text = D.coverage_summary(self.cov) if self.cov else ""
        if self.cov and len(rows) != len(cov["rows"]):
            text += f"  Showing {len(rows):,} of {len(cov['rows']):,}."
        self.summary.setText(text)
        self.tick_btn.setEnabled(bool(rows))
        self.copy_btn.setEnabled(bool(rows))

    def _tick(self):
        if hasattr(self.dlg, "tick_only"):
            self.dlg.tick_only(self.shown_groups())

    def _again(self):
        if hasattr(self.dlg, "check_coverage"):
            self.dlg.check_coverage(groups=self.groups)

    def rows_text(self):
        """The rows shown, tab-separated, with a header line."""
        m = self.model
        head = ["crown", "missing on"] + [os.path.basename(i["fp"]) for i in m.images]
        lines = ["\t".join(head)]
        for row in range(len(m.rows)):
            cells = [m.text_of(row, c) for c in range(m.columnCount())]
            # (the marks of the table, in words)
            cells[2:] = [{"\u2713": "saved", "\u2013": "not in this image"}.get(c, c) for c in cells[2:]]
            lines.append("\t".join(cells))
        return "\n".join(lines)

    def copy_rows(self):
        QtWidgets.QApplication.clipboard().setText(self.rows_text())

    def _open(self, index):
        if not index.isValid() or index.row() >= len(self.model.rows):
            return
        r = self.model.rows[index.row()]
        g = r["group"]
        j = index.column() - self.model.FIXED
        try:
            if j >= 0 and r["cells"][j] == "saved":
                fp = self.model.images[j]["fp"]
                _k, rec = D.existing_record(self.pt, g, fp)
                if rec is not None:
                    D.show_in_grid(self.pt, fp, rec.get("points"), rec.get("image_ref_size"))
                    return
            if hasattr(self.dlg, "highlight_group"):
                self.dlg.highlight_group(g)
            if hasattr(self.dlg, "show_crown"):
                self.dlg.show_crown(g)
        except Exception:
            logging.exception("[canopy_browser] the crown could not be shown")
