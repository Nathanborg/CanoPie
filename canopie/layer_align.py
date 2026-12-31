"""
A layer aligned straight to the image under it: by hand, dragged into place
(PlaceByHand), or by the spots of the viewer alignment's window (LayerAlignment).
For a file with no place in the world -- a JPEG, a PNG, a plain TIFF stack -- and
for one whose georeference is off.

The alignment belongs to the layer, on this image only: layer["align"], a warp of
view_alignment.py from pixels of the main image's file to pixels of the layer's.

    {"M": 2x3, "local": what is corrected between the points,
     "by": "hand" | "spots", "points": [[main x, main y, layer x, layer y], ...],
     "sizes": [main w, main h, layer w, layer h], and how well it fits ("loo_px", "loo_m")}

A layer laid on the DSM (a raw drone frame, on either side) keeps that geometry and
is only moved over it: "nudge": True, and its warp goes from where a place of the
main image is to where the geometry has it, both in pixels of the main image's file.
"""
import logging
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from html import escape

import cv2
import numpy as np
import sip
from PyQt5 import QtCore, QtGui, QtWidgets

from . import canopy_finder as CF
from . import view_alignment as VA
from . import viewer_layers as VL
from .view_alignment_dialog import AlignmentDialog, _affine_from_3, spots_disagree

__all__ = ["Laid", "LayerAlignment", "PlaceByHand", "first_guess", "fit_points", "grey_of"]

#: a point let go takes the place of those nearer to it than this (a share of the layer's side over the image)
NEAR = 0.08
#: pixels of a picture whose features are matched
FEATURE_PIXELS = 1_600_000
#: matches that must agree on where a picture lies, and their share of all
AGREE, AGREE_SHARE = 14, 0.12
#: with matches in so many parts of the picture the layer is aligned by them alone, without searching spots
PARTS = 10


# ════════════════════════════════════════════════════════════════════════
# The fit
# ════════════════════════════════════════════════════════════════════════
def _through(at, res):
    """A "local" of view_alignment.py that is `res` at each of the points `at` and fades beyond them."""
    d2 = ((at[:, None] - at[None]) ** 2).sum(-1)
    far = np.sqrt(d2 + np.diag(np.full(len(at), np.inf)))
    sigma = max(1.0, 0.7 * float(np.median(far.min(axis=1))))
    g = np.exp(-d2 / (2.0 * sigma ** 2))
    share = g / (VA.LOCAL_W0 + g.sum(axis=1))[:, None]
    return {"pts": at.tolist(), "res": np.linalg.lstsq(share, res, rcond=1e-3)[0].tolist(), "q": [1.0] * len(at),
            "sigma": sigma, "w0": VA.LOCAL_W0}


def fit_points(M0, points, rigid=False):
    """The warp that takes (main x, y) to (layer x, y) for each of `points` [[main x, y, layer x, y], ...]: `M0` moved
    for one point, moved, turned and scaled for two; from three on what they still disagree on is corrected around
    each of them, so every point stays where it was put (`rigid`: it is not)."""
    M0 = np.asarray(M0, np.float64).reshape(2, 3)
    p = np.asarray(points, np.float64).reshape(-1, 4)
    if not len(p):
        return {"M": M0.tolist()}
    at, to = p[:, :2], p[:, 2:]
    # turned and scaled on the main image, where a pixel is as wide as high (a layer in degrees has other pixels);
    # as complex numbers: exact for two points and never mirrored
    z, w = (q[:, 0] + 1j * q[:, 1] for q in (at, VA.apply(VA.invert(M0), to)))
    around, wide = z - z.mean(), float((np.abs(z - z.mean()) ** 2).sum())
    a = complex((w * np.conj(around)).sum() / wide) if wide > 0 else 1.0 + 0.0j
    b = complex(w.mean() - a * z.mean())
    M = VA.compose(M0, [[a.real, -a.imag, b.real], [a.imag, a.real, b.imag]])
    out = {"M": np.asarray(M).tolist()}
    if len(p) >= 3 and not rigid:
        out["local"] = _through(at, to - VA.apply(M, at))
    return out


# ════════════════════════════════════════════════════════════════════════
# A first idea of where a picture lies
# ════════════════════════════════════════════════════════════════════════
def grey_of(arr, ok=None):
    """(h, w) uint8 of the first bands of a picture, 1-99 % of what is in it."""
    a = np.asarray(arr)
    a = a[:, :, :3] if a.ndim == 3 else a[:, :, None]
    ok = np.isfinite(a).all(axis=2) & (True if ok is None else ok)
    out = np.zeros(a.shape[:2], np.float32)
    for i in range(a.shape[2]):
        band = a[:, :, i].astype(np.float32)
        if ok.any():
            lo, hi = np.percentile(band[ok][::7] if ok.sum() > 7e5 else band[ok], (1, 99))
            out += np.clip((np.where(ok, band, lo) - lo) / max(hi - lo, 1e-9), 0, 1)
    return (out / a.shape[2] * 255).astype(np.uint8)


def _features(grey):
    """(where, what) of the features of a picture (SIFT, its descriptors compared by the root of their parts)."""
    k, d = cv2.SIFT_create(nfeatures=6000, contrastThreshold=0.02).detectAndCompute(grey, None)
    if d is not None:
        d = np.sqrt(d / np.maximum(d.sum(axis=1, keepdims=True), 1e-9))
    return k, d


def first_guess(a, b, of_a=None):
    """(2x3 pixels of `a` -> pixels of `b`, the places of `a` that agree on it (n, 2), and of `b`): two pictures of one
    scene, of any size and turned any way, by the features found in both; None when they do not tell. `of_a`: the
    _features of `a`, when they were looked for already."""
    if not hasattr(cv2, "SIFT_create"):
        return None
    with ThreadPoolExecutor(2) as pool:                    # (OpenCV works without the interpreter's lock)
        (ka, da), (kb, db) = pool.map(_features, (a, b)) if of_a is None else (of_a, _features(b))
    if da is None or db is None or min(len(ka), len(kb)) < AGREE:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [m[0] for m in pairs if len(m) == 2 and m[0].distance < 0.8 * m[1].distance]
    if len(good) < AGREE:
        return None
    # (OpenCV counts from the middle of a pixel)
    P = np.float64([ka[m.queryIdx].pt for m in good]) + 0.5
    Q = np.float64([kb[m.trainIdx].pt for m in good]) + 0.5
    M, used = cv2.estimateAffinePartial2D(P, Q, method=cv2.RANSAC, ransacReprojThreshold=4.0, maxIters=5000,
                                          confidence=0.999)
    if M is None or not np.isfinite(M).all():
        return None
    used = used.ravel().astype(bool)
    # places, not matches: one tree can hold twenty
    cells = {tuple(c) for c in np.floor(P[used] / (max(a.shape) / 24.0)).astype(int)}
    if used.sum() < AGREE or used.mean() < AGREE_SHARE or len(cells) < 6 or not 0.02 < math.hypot(M[0, 0], M[1, 0]) < 50:
        return None
    return M, P[used], Q[used]


def _parts(P, Q, side):
    """The matches gathered by the part of the picture they are in (squares of `side`): what the fit takes for its
    spots, [(points, points), ...], three to eight of each."""
    out = {}
    for cell, p, q in zip(map(tuple, np.floor(P / side).astype(int)), P, Q):
        out.setdefault(cell, []).append((p, q))
    return [tuple(np.array(x) for x in zip(*m[:8])) for _cell, m in sorted(out.items()) if len(m) >= 3]


def _grey_file(path):
    """(picture, 2x3 its pixels -> the file's) of a whole file, small."""
    w, h = VL._file_wh(path)
    bands = VL.shown_bands(CF.file_band_count(path))
    arr, (sx, sy), (ox, oy) = VL._read_file(path, (0, 0, int(w), int(h)), bands,
                                            max(1.0, math.sqrt(w * h / float(FEATURE_PIXELS))))
    nd = CF.file_nodata(path)
    ok = VL._has_data(arr, range(len(bands)), None, [] if nd is None or nd != nd else [nd])
    return grey_of(arr, ok), np.array([[sx, 0.0, ox], [0.0, sy, oy]])


def _small(picture):
    """A picture with FEATURE_PIXELS at most (a photo is held with all its pixels)."""
    a = np.asarray(picture)
    a = a[:, :, :3] if a.ndim == 3 else a
    h, w = a.shape[:2]
    k = math.sqrt(h * w / float(FEATURE_PIXELS))
    if k <= 1.0:
        return a
    if a.dtype not in (np.uint8, np.uint16, np.float32) or (a.dtype.kind == "f" and not np.isfinite(a).all()):
        return a[::max(1, int(k)), ::max(1, int(k))]
    return cv2.resize(np.ascontiguousarray(a), (max(1, int(w / k)), max(1, int(h / k))), interpolation=cv2.INTER_AREA)


# ════════════════════════════════════════════════════════════════════════
# By hand
# ════════════════════════════════════════════════════════════════════════
class _Pin(QtWidgets.QGraphicsItem):
    """A point let go: the cross and its number, of one size on screen."""

    def __init__(self, n, at):
        super().__init__()
        self.text = str(n)
        self.setFlag(QtWidgets.QGraphicsItem.ItemIgnoresTransformations, True)
        self.setAcceptedMouseButtons(QtCore.Qt.NoButton)
        self.setZValue(1e6)
        self.setPos(at)

    def boundingRect(self):
        return QtCore.QRectF(-12, -20, 42, 34)

    def paint(self, p, _option, _widget=None):
        for color, width in ((QtGui.QColor(0, 0, 0, 150), 4.0), (QtGui.QColor(255, 214, 0), 2.0)):
            p.setPen(QtGui.QPen(color, width))
            p.drawLine(QtCore.QPointF(-8, 0), QtCore.QPointF(8, 0))
            p.drawLine(QtCore.QPointF(0, -8), QtCore.QPointF(0, 8))
            p.drawText(QtCore.QPointF(6, -6), self.text)


class HandBar(QtWidgets.QFrame):
    """What to do, over the viewer while a layer is placed by hand."""

    def __init__(self, viewer, name, undo, cancel, done):
        super().__init__(viewer)
        self.viewer = viewer
        self.setStyleSheet("HandBar { background: rgba(255,255,255,242); border: 1px solid #46749c; border-radius: 3px; }"
                           "HandBar QLabel { color: #202020; font-size: 11px; }"
                           "HandBar QPushButton { font-size: 11px; padding: 2px 9px; }")
        self.setCursor(QtCore.Qt.ArrowCursor)
        self.name = QtWidgets.QLabel()
        self.name.setTextFormat(QtCore.Qt.PlainText)
        self.name.setStyleSheet("font-weight: bold;")
        self.full = f"Place “{name}” by hand"
        self.text = QtWidgets.QLabel()
        self.text.setTextFormat(QtCore.Qt.PlainText)
        self.text.setWordWrap(True)
        self.text.setToolTip("The wheel zooms, the middle button moves the view. The arrow keys move the layer by one "
                             "pixel of the screen, the space bar hides it while it is held.")
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(4)
        self.buttons = {}
        for text, do, tip in (("Undo", undo, "The last point (Backspace)"), ("Cancel", cancel, "As it was before (Esc)"),
                              ("Done", done, "Keep it there (Enter)")):
            b = self.buttons[text] = QtWidgets.QPushButton(text)
            b.setToolTip(tip)
            b.setFocusPolicy(QtCore.Qt.NoFocus)          # (the keys are the viewer's)
            b.clicked.connect(do)
            row.addWidget(b)
        row.insertStretch(0, 1)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(8, 5, 8, 6)
        lay.setSpacing(3)
        lay.addWidget(self.name)
        lay.addWidget(self.text)
        lay.addLayout(row)
        viewer.viewport().installEventFilter(self)

    def say(self, text):
        self.text.setText(text)
        self.arrange()

    def arrange(self):
        vp = self.viewer.viewport().geometry()
        w = min(430, max(170, vp.width() - 16))
        self.name.setText(self.name.fontMetrics().elidedText(self.full, QtCore.Qt.ElideMiddle, w - 20))
        self.ensurePolished()
        h = self.layout().totalHeightForWidth(w)
        # at the bottom, over the bars that come and go there
        self.setGeometry(vp.x() + (vp.width() - w) // 2, max(vp.y() + 4, vp.bottom() - h - 44), w, h)
        self.show()
        self.raise_()

    def eventFilter(self, obj, event):
        if event.type() == QtCore.QEvent.Resize:
            self.arrange()
        return False

    def mousePressEvent(self, event):
        event.accept()

    mouseReleaseEvent = mouseDoubleClickEvent = mouseMoveEvent = wheelEvent = contextMenuEvent = mousePressEvent


class PlaceByHand(QtCore.QObject):
    """A layer of a viewer dragged into place. A drag takes what is under the mouse in the layer and puts it where the
    button is let go: a point. The first moves the layer, one far from it turns and scales it too, and with more of
    them it follows each one (fit_points). Every point is stored with the layer as it is let go; Cancel puts back what
    there was."""

    def __init__(self, layers, viewer, main, key):
        super().__init__(viewer)
        self.L, self.viewer, self.main, self.key = layers, viewer, main, key
        self.before = (layers.layer(main, key) or {}).get("align")
        base = self.item.base
        self.nudge = base.how == "dsm"
        self.mwh, self.lwh = VL._file_wh(main), (base.placement.layer_w, base.placement.layer_h)
        own = self.before or {}
        self.points = [list(p) for p in own.get("points") or []]
        self.M = np.asarray(own["M"], np.float64) if own.get("M") else self._as_drawn(base)
        self._undo, self._drag, self._pins, self._hidden, self._was = [], None, [], False, (None, None)
        self._store_soon = QtCore.QTimer(self, singleShot=True, interval=250)      # (an arrow key held)
        self._store_soon.timeout.connect(self._store)
        self.bar = HandBar(viewer, layers.names(main).get(key, ""), self.undo, self.cancel, self.done)
        self._cursor = viewer.viewport().cursor()
        viewer.viewport().setCursor(QtCore.Qt.SizeAllCursor)
        viewer.viewport().installEventFilter(self)
        viewer.installEventFilter(self)
        viewer.setFocus()
        layers.changed.connect(self._look_around)
        self._show()

    # ---------------- where things are ----------------
    @property
    def item(self):
        return None if sip.isdeleted(self.viewer) else self.viewer.layer_items.get(self.key)

    def _raw(self, p):
        """Pixels of the main image's frame -> of its file."""
        return VA.export_to_raw(p, self.item.base.ax or {}, *self.mwh)

    def _frame(self, raw):
        return VA.raw_to_export(raw, self.item.base.ax or {}, *self.mwh)

    def _as_drawn(self, base):
        """The straight warp nearest to where the layer lies now."""
        if self.nudge:
            return np.asarray(VA.IDENTITY_WARP["M"], np.float64)
        W, H = base.frame
        A, _B, _off = VL._straight(base.placement, base.placement.overlap() or (0, 0, W, H))
        if A is None:                               # (part of it is off the map)
            c = base.covers
            A = VL._straight(base.placement, (c.left(), c.top(), c.right(), c.bottom()))[0]
        P = np.array([[0.0, 0.0], [W, 0.0], [0.0, H]])
        return _affine_from_3(self._raw(P), VA.apply(A, P))

    def _holds(self, p):
        """What a point of the frame holds: a pixel of the layer's file (nudge: the place its geometry has there)."""
        own = (self.L.layer(self.main, self.key) or {}).get("align")
        if own or self.nudge:
            return VA.warp_forward(own or VA.IDENTITY_WARP, self._raw([p]))[0]
        return np.asarray(self.item.base.placement.to_layer([p]), np.float64)[0]

    def _on_layer(self, p, holds):
        if self.nudge:
            return self.item.base.covers.contains(QtCore.QPointF(*p))
        return bool(np.isfinite(holds).all() and (holds >= 0).all() and (holds <= self.lwh).all())

    def _at(self, pos):
        """A place of the viewport on the frame (whatever the drag did to the picture)."""
        T = self.L.frame_to_scene(self.viewer, self.item.base.frame)
        q = T.inverted()[0].map(self.viewer.mapToScene(pos) if isinstance(pos, QtCore.QPoint) else pos)
        return np.array([q.x(), q.y()])

    # ---------------- the points ----------------
    def _with(self, point):
        """The points with another one, in place of those near it."""
        c = self.item.base.covers
        near = NEAR * max(c.width(), c.height()) * math.sqrt(abs(np.linalg.det(self._to_raw_scale())))
        return [p for p in self.points if math.hypot(p[0] - point[0], p[1] - point[1]) > near] + [list(map(float, point))]

    def _to_raw_scale(self):
        o, x, y = self._raw([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)])
        return np.column_stack((x - o, y - o))

    def _warp(self, points):
        return fit_points(self.M, points, rigid=self.nudge)

    def _lay(self, warp):
        """Draw the picture that is on screen as `warp` would have it: moved, turned and scaled, at once."""
        item = self.item
        base = item.base
        T = self.L.frame_to_scene(self.viewer, base.frame)
        W, H = base.frame
        P = np.array([[0.0, 0.0], [W, 0.0], [0.0, H]])
        if self._was[0] is not base:
            self._was = base, np.asarray(base.own["M"] if base.own else self._as_drawn(base), np.float64)
        was = self._was[1]
        D = _affine_from_3(P, self._frame(VA.apply(VA.invert(warp["M"]), VA.apply(was, self._raw(P)))))
        item.setTransform(QtGui.QTransform(D[0, 0], D[1, 0], D[0, 1], D[1, 1], D[0, 2], D[1, 2]) * T)

    def drawn(self):
        """The layer was drawn again meanwhile: the picture where the mouse has it."""
        if self._drag is not None:
            self._lay(self._warp(self._drag["points"]))

    def _store(self):
        """The layer is where the points have it."""
        if self.points or self._undo or self.before:
            align = dict(self._warp(self.points), by="hand", points=self.points,
                         sizes=[int(v) for v in (*self.mwh, *self.lwh)])
            if self.nudge:
                align["nudge"] = True
            self.L.set_align(self.main, self.key, align)
        self._show()

    def undo(self):
        if self._drag is None and self._undo:
            self.M, self.points = self._undo.pop()
            if self._undo:
                self._store()
            else:                                    # (as it was found)
                self.L.set_align(self.main, self.key, self.before)
                self._show()

    def _keep(self):
        self._undo.append((np.array(self.M), [list(p) for p in self.points]))

    def move(self, dx, dy):
        """The whole layer by so many pixels of the screen."""
        if not self._store_soon.isActive():          # (a key held is one step)
            self._keep()
        c = self.viewer.viewport().rect().center()
        zoom = self.viewer.transform().inverted()[0]
        o = self.viewer.mapToScene(c)
        d = self._raw([self._at(o + zoom.map(QtCore.QPointF(dx, dy)) - zoom.map(QtCore.QPointF(0, 0)))])[0] \
            - self._raw([self._at(o)])[0]
        self.points = [[p[0] + d[0], p[1] + d[1], p[2], p[3]] for p in self.points]
        self.M = VA.compose(self.M, [[1.0, 0.0, -d[0]], [0.0, 1.0, -d[1]]])
        self._lay(self._warp(self.points))
        self._store_soon.start()

    # ---------------- what is seen of it ----------------
    def _show(self):
        for pin in self._pins:
            if pin.scene() is not None:
                pin.scene().removeItem(pin)
        self._pins = []
        item = self.item
        if item is None or item.base is None:
            return
        T = self.L.frame_to_scene(self.viewer, item.base.frame)
        for i, p in enumerate(self.points):
            pin = _Pin(i + 1, T.map(QtCore.QPointF(*self._frame([p[:2]])[0])))
            self.viewer.scene().addItem(pin)
            self._pins.append(pin)
        n = len(self.points)
        self.bar.buttons["Undo"].setEnabled(bool(self._undo))
        self.bar.say("Drag something in the layer onto the same thing in the image." if n == 0 else
                     "Is it off elsewhere? Drag something far from this point: the layer turns and scales too." if n == 1 else
                     f"{n} points. Drag again wherever it is still off."
                     + ("" if n == 2 or self.nudge else " The layer follows every point."))

    def _hide(self, on):
        if on != self._hidden and self.item is not None:
            self._hidden = on
            self.item.setVisible(not on)

    # ---------------- the mouse and the keys ----------------
    def eventFilter(self, obj, ev):
        t = ev.type()
        if self.item is None or self.item.base is None:
            return False
        if obj is self.viewer.viewport():
            if t in (QtCore.QEvent.MouseButtonPress, QtCore.QEvent.MouseButtonDblClick):
                return self._press(ev)
            if t == QtCore.QEvent.MouseMove:
                if self._drag is None:
                    return not ev.buttons()          # (a view being moved goes on; no crosshair, no other cursor)
                self._pull(ev.pos())
                return True
            if t == QtCore.QEvent.MouseButtonRelease and ev.button() == QtCore.Qt.LeftButton and self._drag is not None:
                self._pull(ev.pos())
                self._let_go()
                return True
            return t == QtCore.QEvent.ContextMenu
        if t == QtCore.QEvent.ShortcutOverride and self._key(ev, only_ask=True):
            ev.accept()                              # (the key, not the menu entry that has it)
            return True
        if t == QtCore.QEvent.KeyPress:
            return self._key(ev)
        if t == QtCore.QEvent.KeyRelease and ev.key() == QtCore.Qt.Key_Space:
            if not ev.isAutoRepeat():
                self._hide(False)
            return True
        return False

    def _press(self, ev):
        if ev.button() == QtCore.Qt.RightButton:
            return True
        if ev.button() != QtCore.Qt.LeftButton:
            return False
        p = self._at(ev.pos())
        holds = self._holds(p)
        if not self._on_layer(p, holds):
            return bool(self.viewer.drawing)         # (beside the layer: the view is moved)
        self._drag = {"holds": holds, "from": ev.pos(), "points": self.points}
        return True

    def _pull(self, pos):
        d = self._drag
        if d["points"] is self.points and (pos - d["from"]).manhattanLength() < 3:
            return                                   # (a click)
        at = self._raw([self._at(pos)])[0]
        d["points"] = self._with((*at, *d["holds"]))
        self._lay(self._warp(d["points"]))

    def _let_go(self):
        points, self._drag = self._drag["points"], None
        if points is not self.points:
            self._keep()
            self.points = points
            self._store()

    def _key(self, ev, only_ask=False):
        k, shift = ev.key(), 10 if ev.modifiers() & QtCore.Qt.ShiftModifier else 1
        step = {QtCore.Qt.Key_Left: (-1, 0), QtCore.Qt.Key_Right: (1, 0), QtCore.Qt.Key_Up: (0, -1),
                QtCore.Qt.Key_Down: (0, 1)}.get(k)
        do = (lambda: self.move(step[0] * shift, step[1] * shift)) if step else \
            {QtCore.Qt.Key_Return: self.done, QtCore.Qt.Key_Enter: self.done, QtCore.Qt.Key_Escape: self.cancel,
             QtCore.Qt.Key_Backspace: self.undo, QtCore.Qt.Key_Space: lambda: self._hide(True)}.get(k)
        if do is None and k == QtCore.Qt.Key_Z and ev.modifiers() & QtCore.Qt.ControlModifier:
            do = self.undo
        if do is not None and not only_ask:
            do()
        return do is not None

    # ---------------- the end ----------------
    def _look_around(self):
        """The lists or the pictures changed: is the layer still there to be placed?"""
        if sip.isdeleted(self.viewer) or self.L.layer(self.main, self.key) is None or self.item is None:
            self.end()

    def done(self):
        if self._store_soon.isActive():
            self._store_soon.stop()
            self._store()
        self.end()

    def cancel(self):
        self._store_soon.stop()
        changed = bool(self._undo) or self._drag is not None
        self._drag = None
        self.end()
        if changed:
            self.L.set_align(self.main, self.key, self.before)

    def end(self):
        if self.L.hand is self:
            self.L.hand = None
        self._store_soon.stop()
        try:
            self.L.changed.disconnect(self._look_around)
        except TypeError:
            pass
        if not sip.isdeleted(self.viewer):
            self._hide(False)
            self.viewer.viewport().removeEventFilter(self)
            self.viewer.removeEventFilter(self)
            self.viewer.viewport().setCursor(self._cursor)
            for pin in self._pins:
                if not sip.isdeleted(pin) and pin.scene() is not None:
                    pin.scene().removeItem(pin)
            self.bar.hide()
            self.bar.deleteLater()
        self._pins = []
        self.L.flush()
        self.L.placed_by_hand.emit()


# ════════════════════════════════════════════════════════════════════════
# By spots
# ════════════════════════════════════════════════════════════════════════
class Laid:
    """A layer as the window that aligns it knows it: where it lies now, and what the features of its picture said
    (made by ViewerLayers.whereabouts)."""

    def __init__(self, key, name, path, placement, drawn=None):
        self.key, self.name, self.path, self.placement = key, name, path, placement
        self.drawn = drawn                             # its picture, when it is on screen (viewer_layers_dialog._Drawn)
        self.ax = None                                 # of the image, when it was looked up
        self.asked = False                             # were its features looked at?
        self.guess, self.shared = None, []             # frame of the image -> pixels of its file (2x3), by them; and the
        #                                                parts both pictures show, as pairs of _spot_pairs (from PARTS on)

    @property
    def placed(self):
        """Does it lie about where it belongs? (The GPS of a drone is off by metres, and a frame flown low is not much
        wider.)"""
        return self.placement.how not in ("frame", "loose", "gps")

    def covers(self, P):
        """At which of these places (n, 2) of the frame it has something, as far as is known."""
        q = VA.apply(self.guess, P) if self.guess is not None else np.asarray(self.placement.to_layer(P), np.float64)
        with np.errstate(invalid="ignore"):
            on = np.isfinite(q).all(axis=1) & (q >= 0).all(axis=1) \
                & (q <= (self.placement.layer_w, self.placement.layer_h)).all(axis=1)
        if self.guess is None and self.drawn is not None:          # (not where its file is empty)
            image = self.drawn.pixmap.toImage().convertToFormat(QtGui.QImage.Format_ARGB32_Premultiplied)
            bits = image.constBits()
            bits.setsize(image.byteCount())
            alpha = np.frombuffer(bits, np.uint8).reshape(image.height(), image.bytesPerLine())[:, 3::4]
            T = self.drawn.T.inverted()[0]
            i = np.floor(VA.apply([[T.m11(), T.m21(), T.dx()], [T.m12(), T.m22(), T.dy()]], P)).astype(int)
            here = (i >= 0).all(axis=1) & (i < (image.width(), image.height())).all(axis=1)
            on[here] &= alpha[i[here, 1], i[here, 0]] > 0
        return on


class LayerAlignment(AlignmentDialog):
    """The window of the viewer alignment for the layers of a viewer, one of them or several, on screen or not: spots of
    the image under them are searched in each layer's file, from where the layer lies now. A file with no place in the
    world is looked for first, by the features of the two pictures (first_guess). What is found is the layer's own
    alignment. Of several, those the spots agree on are ticked, and Apply lays the ticked ones."""
    OF = "layer"

    def __init__(self, layers, viewer, main, keys, cfg=None):
        self.L, self.main, self.keys = layers, main, [keys] if isinstance(keys, str) else list(keys)
        self.laid = {}                                 # file -> Laid, of those that can be aligned (known after Match)
        self.left_out = []                             # what is said of the others
        self._by_parts = set()                         # files laid by the parts the pictures share, without spots
        self._here = None                              # the part of the image spots are picked in now
        self._ticks, self._filling, self._closed = {}, False, False        # {file: ticked, by the user}
        super().__init__(layers.tab, viewer, [], cfg=cfg)
        self.b_hand = QtWidgets.QPushButton("Place by hand…")
        self.b_hand.setToolTip("Drag the layer into its place instead")
        self.b_hand.clicked.connect(self._by_hand)
        row = next(x for x in self.layout().children() if x.indexOf(self.b_rematch) >= 0)
        row.insertWidget(row.indexOf(self.b_rematch) + 1, self.b_hand)
        self.b_apply.setToolTip("Lay the layer so. It stays with the layer, and its georeference is not used on this "
                                "image any more")
        self.table.setHorizontalHeaderItem(0, QtWidgets.QTableWidgetItem("Layer"))
        self.table.itemChanged.connect(self._ticked)
        self._choose(self.keys)

    # ---------------- which layers ----------------
    def _choose(self, keys):
        """Align these layers; nothing is known of them yet."""
        self.keys, one = list(keys), len(keys) == 1
        self.laid, self.left_out, self._by_parts, self._ticks = {}, [], set(), {}
        self.targets, self.spots, self.results, self.fits, self.ctxs = [], [], [], {}, {}
        self.table.setRowCount(0)
        self.setWindowTitle(f"Align “{self.L.names(self.main).get(keys[0], '')}” to “{os.path.basename(self.main)}”"
                            if one else f"Align the layers of “{os.path.basename(self.main)}”")
        i = self.scope.findData("layer:" + keys[0]) if one else -1
        self.scope.blockSignals(True)
        self.scope.setCurrentIndex(i if i >= 0 else max(0, self.scope.findData("layer:")))
        self.scope.blockSignals(False)
        self.b_hand.setVisible(one)
        self._set_busy(False)
        self._update_info()

    def _on_scope(self):
        what = str(self.scope.currentData())
        if what.startswith("layer:"):
            keys = map(VL.layer_key, VL.of_files(self.L.layers(self.main)))        # (a composite lies where its files do)
            self._choose([k for k in keys if what[6:] in ("", k)] or self.keys)
        elif not sip.isdeleted(self.ref_viewer):
            self.pt.start_view_alignment(self.ref_viewer, like=self)
            self.close()

    def _update_info(self):
        name = self.L.names(self.main).get(self.keys[0], "")
        what = f"the layer <b>{escape(name)}</b>, around where it lies now" if len(self.keys) == 1 else \
            f"its <b>{len(self.keys)} layers</b>, on screen or not, around where each lies now"
        self.info.setText(f"The spots of <b>{escape(os.path.basename(self.ref_fp))}</b> are searched in {what}. Choose the "
                          "spots and press <b>Match</b>.")

    def _set_targets(self, fps):
        # (a layer is drawn from its file: no .ax)
        self.targets = [{"fp": f, "ax": {}, "root": os.path.basename(f), "project": None, "external": False} for f in fps]

    def _set_busy(self, busy):
        super()._set_busy(busy)
        if hasattr(self, "b_hand"):
            self.b_hand.setEnabled(not busy)

    def closeEvent(self, ev):
        self._closed = True
        super().closeEvent(ev)

    def showEvent(self, ev):
        self._closed = False
        super().showEvent(ev)

    def _by_hand(self):
        viewer = self.ref_viewer
        self.close()
        if not sip.isdeleted(viewer):
            self.L.on_screen_then(viewer, self.main, self.keys[0],
                                  lambda: self.L.place_by_hand(viewer, self.main, self.keys[0]))

    # ---------------- matching ----------------
    def _on_match(self):
        from .viewer_layers_dialog import image_of
        if VL.norm(image_of(self.ref_viewer) or "") != VL.norm(self.main) or sip.isdeleted(self.ref_viewer):
            self.info.setText(f"Show <b>{escape(os.path.basename(self.main))}</b> again to align a layer to it.")
            return
        if self.worker is not None and self.worker.isRunning():
            return
        self._set_busy(True)
        # (where they lie, and how the image is cut or turned, can be other than at the last time)
        self.ref_ax = self.pt._load_ax_mods(self.main) or {}
        self.ref_geo = CF.frame_for(self.main, ax=self.ref_ax)
        self.L.whereabouts(self.ref_viewer, self.main, self.keys, self._matched_from)

    def _matched_from(self, laid, left_out):
        if sip.isdeleted(self) or self._closed:
            return
        self._set_busy(False)
        for x in laid:
            was = self.laid.get(x.path)
            if was is not None and not x.placed and was.ax == self.ref_ax:
                x.asked, x.guess, x.shared = was.asked, was.guess, was.shared
            x.ax = self.ref_ax
        self.laid, self.left_out = {x.path: x for x in laid}, left_out
        self._by_parts, self._ticks = set(), {}
        self._set_targets(list(self.laid))
        if not self.laid:
            self.table.setRowCount(0)
            self.info.setText("There is nothing to align. " + self._others())
            return
        super()._on_match()

    def start(self, use_fit_prior=False):
        unknown = [x for x in self.laid.values() if not (x.asked or x.placed or x.path in self.fits)]
        if not unknown:
            if not self.spots:                         # (found by their features before: by spots from there now)
                self._by_parts = set()
            super().start(use_fit_prior=True)
            return
        self._set_busy(True)
        self.info.setText(f"Looking for <b>{escape(os.path.basename(self.ref_fp))}</b> in "
                          + ("the layer…" if len(unknown) == 1 else f"{len(unknown)} layers…"))
        picture = getattr(self.ref_viewer.image_data, "image", None)
        W, H = self._export_wh()
        ax, mwh = self.ref_ax, self._raw_wh(self.ref_geo)

        def look_in(x, a, of_a):
            try:
                t = time.perf_counter()
                b, to_file = _grey_file(x.path)
                got = first_guess(a, b, of_a)
                logging.info("[layers] %s in %s: %s in %.1f s", self.main, x.path,
                             f"{len(got[1])} features agree" if got else "not found by its features",
                             time.perf_counter() - t)
                if got is None:
                    return None, []
                # frame -> small picture -> small picture of the layer -> its file
                to_small = np.array([[a.shape[1] / float(W), 0.0, 0.0], [0.0, a.shape[0] / float(H), 0.0]])
                parts = [{"group": f"part {i + 1}", "status": "found", "score": None, "weight": len(p) / 8.0,
                          "src": VA.export_to_raw(VA.apply(VA.invert(to_small), p), ax, *mwh), "dst": VA.apply(to_file, q)}
                         for i, (p, q) in enumerate(_parts(got[1], got[2], max(a.shape) / 7.5))]
                return VA.compose(to_file, VA.compose(got[0], to_small)), parts
            except Exception:
                logging.info("[layers] %s was not looked for in %s", self.main, x.path, exc_info=True)
                return None, []

        def look():
            try:
                a = grey_of(_small(picture))
                of_a = _features(a) if len(unknown) > 1 and hasattr(cv2, "SIFT_create") else None
            except Exception:
                logging.info("[layers] no features of %s", self.main, exc_info=True)
                return [(None, [])] * len(unknown)
            with ThreadPoolExecutor(2) as pool:
                return list(pool.map(lambda x: look_in(x, a, of_a), unknown))

        def then(found):
            if sip.isdeleted(self) or self._closed:
                return
            self._set_busy(False)
            for x, (guess, parts) in zip(unknown, found):
                x.asked, x.guess, x.shared = True, guess, parts if len(parts) >= PARTS else []
            self._by_parts = {x.path for x in unknown if x.shared}
            if self._by_parts:
                self.refit()
                self._by_parts &= set(self.fits)
            if len(self._by_parts) < len(self.laid):
                AlignmentDialog.start(self, use_fit_prior=True)
                return
            self.progress.setRange(0, 1)
            self.progress.setValue(1)
            self.progress.setFormat("found")
            self._say_found()
        self.L.in_thread(look, then)

    def _on_finished(self):
        super()._on_finished()
        self._say_found()

    def _agreed(self, fit):
        """Do its spots agree on where the layer lies?"""
        return fit is not None and fit["n_used"] >= 3 and not fit["reflected"] \
            and not spots_disagree(fit, fit.get("pairs") or [])

    def _others(self):
        return " Left out: " + ", ".join(escape(x) for x in self.left_out) + "." if self.left_out else ""

    def _say_found(self):
        name = escape(os.path.basename(self.ref_fp))
        if not self.laid:
            return
        if len(self.keys) == 1:
            x = next(iter(self.laid.values()))
            if not self._agreed(self.fits.get(x.path)):
                self.info.setText("The two pictures do not agree on where the layer lies: too little of what they show is "
                                  "the same, or it is seen from another side. <b>Place by hand…</b> lets you drag it into "
                                  "place.")
            elif x.path in self._by_parts:
                self.info.setText(f"The layer shares {len(x.shared)} parts with <b>{name}</b>. Press <b>Apply</b> to lay it "
                                  "by them, or <b>Match</b> to search spots in it, for a finer fit.")
            else:
                self.info.setText(f"The spots agree on where the layer lies on <b>{name}</b>. Press <b>Apply</b> to lay it "
                                  "so.")
            return
        sure = [p for p in self.laid if self._agreed(self.fits.get(p))]
        rest = [escape(x.name) for p, x in self.laid.items() if p not in sure]
        text = f"{len(sure)} of {len(self.laid)} layers agree with <b>{name}</b>."
        if sure:
            text += " Press <b>Apply</b> to lay those that are ticked."
            if self._by_parts:
                text += " <b>Match</b> searches spots in all of them, for a finer fit."
        if rest:
            text += f" Not sure of {', '.join(rest)}: check the spots with <b>Show matches…</b>, or place it by hand " \
                    "(right-click its name in the list over the viewer)."
        self.info.setText(text + self._others())

    # ---------------- the spots, and where they are searched ----------------
    def _grid(self):
        """(rows, columns, places (rows * columns, 2) of the frame): coarse, to see what lies where."""
        W, H = self._export_wh()
        k = 160.0 / max(W, H)
        h, w = max(4, int(round(H * k))), max(4, int(round(W * k)))
        x, y = np.meshgrid((np.arange(w) + 0.5) * W / w, (np.arange(h) + 0.5) * H / h)
        return h, w, np.column_stack((x.ravel(), y.ravel()))

    def _together(self):
        """[(files, (rows, columns) bool of _grid: where they all lie)]: layers over the same part of the image have
        their spots in common, tiles beside one another have each their own."""
        h, w, P = self._grid()
        out = []
        for path, x in self.laid.items():
            if path in self._by_parts:
                continue
            on = x.covers(P).reshape(h, w)
            if on.sum() < 4:                           # (it is not known where: anywhere)
                on = np.ones((h, w), bool)
            for i, (paths, both) in enumerate(out):
                common = both & on
                if common.sum() >= 0.6 * max(both.sum(), on.sum()):
                    out[i] = (paths + [path], common)
                    break
            else:
                out.append(([path], on))
        return out

    def _is_here(self, center):
        W, H = self._export_wh()
        h, w = self._here.shape
        c, r = int(center[0] * w / W), int(center[1] * h / H)
        return 0 <= c < w and 0 <= r < h and bool(self._here[r, c])

    def _make_spots(self):
        spots = []
        try:
            for paths, self._here in self._together():
                for s in super()._make_spots():
                    if self._is_here(s["center"]):
                        _n, colon, whose = s["group"].partition(":")
                        spots.append(dict(s, group=f"spot {len(spots) + 1}{colon}{whose}", only=paths))
        finally:
            self._here = None
        return spots

    def _polygon_spots(self, n, here=None):
        return super()._polygon_spots(n, here or self._is_here)

    def _overlap_region(self, shape):
        """(H, W) bool on the picture of the image under them: where these layers have something."""
        return cv2.resize(self._here.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 0

    def _spot_side(self, n):
        """Smaller in a small part of the image, so that they stay apart; not so small that nothing is in them."""
        W, H = self._export_wh()
        rows, columns = np.nonzero(self._here)
        room = min((np.ptp(columns) + 1) * W / self._here.shape[1], (np.ptp(rows) + 1) * H / self._here.shape[0])
        side, gsd = super()._spot_side(n), self._gsd()
        least = min(0.25 * room, VA.SPOT_MIN_M / gsd if gsd else side)
        return max(VA.SPOT_MIN_PX, min(side, max(least, 0.5 * room / n ** 0.5)))

    def _spot_pairs(self, t):
        x = self.laid.get(t["fp"])
        if x is not None and x.shared and not any(self._is_for(s, t) for s in self.spots):
            return [dict(p) for p in x.shared], CF.frame_for(t["fp"], ax=t["ax"])
        return super()._spot_pairs(t)

    def _fit_prior(self, fp, center=None):
        A, x = super()._fit_prior(fp, center), self.laid.get(fp)
        if A is not None or x is None:
            return A
        if x.guess is not None:
            return x.guess
        W, H = self._export_wh()
        d = max(8.0, 0.05 * min(W, H)) if center is not None else max(W, H)
        cx, cy = center if center is not None else (0.0, 0.0)
        P = np.array([[cx, cy], [cx + d, cy], [cx, cy + d]], np.float64)
        Q = np.asarray(x.placement.to_layer(P), np.float64)
        return _affine_from_3(P, Q) if np.isfinite(Q).all() else None

    def _cfg_of(self, t):
        x = self.laid[t["fp"]]
        W, H = self._export_wh()
        wide = max(W, H) * (self._gsd() or 1.0)        # of the image, in metres
        # (never further than the image is wide: 40 m around a frame flown at 15 m would be a picture of 3.5 GB)
        far = 0.25 * wide if VL.only_pixels(self.ref_geo) else min(float(self.radius.value()), 0.25 * wide)
        cfg = dict(search_radius_m=far, search_radius_exif_m=far)
        if x.guess is not None or x.path in self.fits:  # (by the features: a few pixels off, not a quarter of the image)
            cfg.update(search_radius_pct=5.0, angle_range_pixel=3.0, search_radius_exif_m=min(far, 0.05 * wide),
                       angle_range_exif=3.0, scale_min_exif=0.95, scale_max_exif=1.05)
        elif not x.placed:                             # (nothing to go by: a rough look first, in seconds)
            cfg.update(search_max_px=800, crown_max_px=240)
        cfg.update(self.extra_cfg)
        return cfg

    # ---------------- what is applied ----------------
    def refit(self):
        self._filling = True
        try:
            super().refit()
            for row, t in enumerate(self.targets if len(self.keys) > 1 else ()):
                fit, item = self.fits.get(t["fp"]), self.table.item(row, 0)
                item.setText(self.laid[t["fp"]].name)
                if fit is not None:
                    item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
                    item.setCheckState(QtCore.Qt.Checked if self._ticks.get(t["fp"], self._agreed(fit))
                                       else QtCore.Qt.Unchecked)
        finally:
            self._filling = False

    def _ticked(self, item):
        if not self._filling and item.column() == 0 and item.row() < len(self.targets):
            self._ticks[self.targets[item.row()]["fp"]] = item.checkState() == QtCore.Qt.Checked

    def _wanted(self):
        return {p: f for p, f in self.fits.items() if len(self.keys) == 1 or self._ticks.get(p, self._agreed(f))}

    def apply(self):
        super().apply()
        if self.fits and not self._wanted():
            self.info.setText("Tick the layers to align in the list below.")

    def _store(self, targets, root):
        w, h = VL._file_wh(self.main)
        for path, t in targets.items():
            points = []
            for s in t["spots"]:
                if s["used"] and s["src"] and s["dst"]:
                    points.append([round(float(v), 3) for v in (*np.mean(s["src"], axis=0), *np.mean(s["dst"], axis=0))])
            p = self.laid[path].placement
            align = {k: t[k] for k in ("M", "local", "rms_px", "rms_m", "loo_px", "loo_m", "created") if t.get(k) is not None}
            align.update(by="spots", points=points, sizes=[int(w), int(h), int(p.layer_w), int(p.layer_h)])
            self.L.set_align(self.main, self.laid[path].key, align)
        self.L.flush()
