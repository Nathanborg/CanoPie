"""Edit size: a polygon in a viewer made larger or smaller, its shape kept (right-click > Edit size, and the + / - keys).

The outline is scaled about the middle of its box, so every angle and proportion stays. (+ and - used to add or take off
a margin of the same width all round, shapely's buffer: a crown grew round, lost its bays and narrow parts, and got other
vertices at each press.) What is scaled is the STORED outline, in the pixels polygons are kept in
(ProjectTab.polygon_basis_hw: the full raster of a GeoTIFF or COG, never the preview on screen): ProjectTab.scale_polygons.

SizeEditor is what the user drags: a dashed box round the polygon with a handle at each corner, and the size in percent of
what it was when Edit size began. While a handle is dragged the item is only DRAWN larger (QGraphicsItem.setScale, so an
outline of any length follows the mouse); it is stored when the mouse is released, one undo step a drag.
"""
import logging

import numpy as np
import sip
from PyQt5 import QtCore, QtGui, QtWidgets

STEP = 0.05                 # one press of + or -
WORDS = ("Grow", "Shrink")  # how the undo steps of a resize begin
SMALLEST, LARGEST = 0.05, 20.0      # of one drag
HANDLE_PX, REACH_PX = 12, 10        # on screen: the side of a handle, and how near a press takes it

_FRAME_Z = 1e7              # over every polygon, as the vertex handles
_COLOUR = QtGui.QColor(255, 200, 0)


def middle(pts):
    """The middle of the box of an outline (N x 2)."""
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    return (pts.min(axis=0) + pts.max(axis=0)) / 2.0


def scaled(pts, factor):
    """An outline (N x 2) ``factor`` times as large, about the middle of its box: the same vertices, the same shape."""
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    if not len(pts):
        return pts
    c = middle(pts)
    return c + (pts - c) * float(factor)


def step_factor(sign, step=STEP):
    """What a press of + (``sign`` > 0) or - multiplies the size by: the one takes the other back exactly."""
    return 1.0 + abs(step) if sign > 0 else 1.0 / (1.0 + abs(step))


class SizeEditor:
    """Edit size at work in one viewer (ImageViewer.start_size_editing). The polygons selected there are resized
    together, each about its own middle; the handles are on ``anchor``, one of them."""

    def __init__(self, viewer, owner, anchor):
        self.viewer, self.owner, self.anchor = viewer, owner, anchor
        self.items = [anchor]
        self.first = self._size()   # of the polygon with the handles, for the percentage
        self.steps = []             # (factor, its undo commands) of each change made here
        self._press = None          # (scene position, corner, middle) of a drag
        self._factor = 1.0
        scene = anchor.scene()

        def add(item, z):
            item.setZValue(z)
            item.setAcceptedMouseButtons(QtCore.Qt.NoButton)     # the viewer asks handle_at
            scene.addItem(item)
            return item

        pen = QtGui.QPen(_COLOUR, 1.5, QtCore.Qt.DashLine)
        pen.setCosmetic(True)
        self.box = add(QtWidgets.QGraphicsRectItem(), _FRAME_Z - 1)
        self.box.setPen(pen)
        self.handles = []
        for _i in range(4):
            h = add(QtWidgets.QGraphicsRectItem(-HANDLE_PX / 2, -HANDLE_PX / 2, HANDLE_PX, HANDLE_PX), _FRAME_Z)
            h.setFlag(QtWidgets.QGraphicsItem.ItemIgnoresTransformations, True)
            h.setPen(QtGui.QPen(QtCore.Qt.black, 1))
            h.setBrush(_COLOUR)
            self.handles.append(h)
        self.plate = add(QtWidgets.QGraphicsRectItem(), _FRAME_Z)
        self.plate.setFlag(QtWidgets.QGraphicsItem.ItemIgnoresTransformations, True)
        self.plate.setPen(QtGui.QPen(QtCore.Qt.NoPen))
        self.plate.setBrush(QtGui.QColor(0, 0, 0, 170))
        self.text = QtWidgets.QGraphicsSimpleTextItem(self.plate)
        self.text.setBrush(QtCore.Qt.white)
        self.follow_selection()

    # ---------------- where things are ----------------
    def frame(self):
        """The items drawn for it: the box, the handles and the percentage."""
        return [self.box, self.plate, self.text] + self.handles

    def alive(self):
        try:
            return not sip.isdeleted(self.anchor) and self.anchor.scene() is not None
        except RuntimeError:
            return False

    def follow_selection(self):
        """The polygons to resize are those selected now. False when the one with the handles is no longer among them."""
        if not self.alive() or not self.anchor.isSelected():
            return False
        if not self.dragging():
            self.items = [self.anchor] + [it for it in self.anchor.scene().selectedItems()
                                          if isinstance(it, type(self.anchor)) and it is not self.anchor]
            self.refresh()
        return True

    def in_view(self):
        """Are its four corners on screen?"""
        r = self.viewer.viewport().rect()
        return all(r.contains(self.viewer.mapFromScene(p)) for p in self._corners())

    def _rect(self):
        """The box of the polygon with the handles as it is on screen now, in the scene."""
        return self.anchor.mapRectToScene(self.anchor.polygon.boundingRect())

    def _size(self):
        r = self._rect()
        return max(r.width(), r.height())

    def percent(self):
        """Its size now, in percent of what it was when Edit size began."""
        return 100.0 * self._size() / self.first if self.first > 0 else 100.0

    def _corners(self):
        r = self._rect()
        return [r.topLeft(), r.topRight(), r.bottomRight(), r.bottomLeft()]

    def refresh(self):
        """Put the box, the handles and the percentage where the polygon is now (it was resized, moved, or undone)."""
        if not self.alive() or sip.isdeleted(self.box):
            return
        self.box.setRect(self._rect())
        corners = self._corners()
        c = self.viewer.mapFromScene(self._rect().center())
        for h, p in zip(self.handles, corners):
            h.setPos(p)
            q = self.viewer.mapFromScene(p) - c                  # (a view can be rotated: viewer alignment)
            h.setCursor(QtCore.Qt.SizeFDiagCursor if q.x() * q.y() >= 0 else QtCore.Qt.SizeBDiagCursor)
        n = len(self.items)
        self.text.setText("%.0f %%" % self.percent() + (" (%d polygons)" % n if n > 1 else ""))
        t = self.text.boundingRect()                             # above the highest corner, clear of its handle
        self.plate.setRect(QtCore.QRectF(HANDLE_PX, -t.height() - 4 - HANDLE_PX, t.width() + 8, t.height() + 4))
        self.text.setPos(self.plate.rect().topLeft() + QtCore.QPointF(4, 2))
        self.plate.setPos(min(corners, key=lambda p: self.viewer.mapFromScene(p).y()))

    def handle_at(self, pos):
        """The corner (0 to 3) whose handle is at ``pos`` (viewport px), or None."""
        if not self.alive():
            return None
        near = [(QtCore.QLineF(QtCore.QPointF(self.viewer.mapFromScene(p)), QtCore.QPointF(pos)).length(), i)
                for i, p in enumerate(self._corners())]
        d, i = min(near)
        return i if d <= REACH_PX else None

    def holds(self, pos):
        """Is ``pos`` (viewport px) on one of the polygons being resized?"""
        p = self.viewer.mapToScene(pos)
        for it in self.items:
            try:
                if it.scene() is not None and it.mapToScene(it.polygon).containsPoint(p, QtCore.Qt.OddEvenFill):
                    return True
            except RuntimeError:
                continue
        return False

    # ---------------- a drag ----------------
    def press(self, pos):
        """A press at ``pos`` (viewport px): True when it took a handle."""
        i = self.handle_at(pos)
        if i is None:
            return False
        self._press = (self.viewer.mapToScene(pos), self._corners()[i], self._rect().center())
        self._factor = 1.0
        return True

    def dragging(self):
        return self._press is not None

    def move(self, pos):
        """The mouse is at ``pos`` with a handle held: the polygons are drawn at the size that puts the corner there."""
        if self._press is None or not self.alive():
            return
        start, corner, centre = self._press
        arm, gone = corner - centre, self.viewer.mapToScene(pos) - start
        length2 = QtCore.QPointF.dotProduct(arm, arm)
        if length2 <= 0:
            return
        self._factor = min(LARGEST, max(SMALLEST, 1.0 + QtCore.QPointF.dotProduct(gone, arm) / length2))
        self._draw(self._factor)
        self.refresh()

    def release(self):
        """The mouse was released: the size drawn is stored."""
        factor, self._press, self._factor = self._factor, None, 1.0
        self._draw(1.0)
        if abs(factor - 1.0) > 1e-6:
            self.resize(factor)
        self.refresh()

    def _draw(self, factor):
        """Draw the polygons ``factor`` times as large (1: as they are) without changing them."""
        for it in self.items:
            try:
                it.setTransformOriginPoint(it.polygon.boundingRect().center())
                it.setScale(factor)
                it.size_preview = factor != 1.0          # (not the polygon: ProjectTab.update_all_polygons leaves it out)
            except RuntimeError:                         # deleted meanwhile
                continue

    # ---------------- the change itself ----------------
    def resize(self, factor):
        """``factor`` times as large, stored, as one undo step."""
        self.owner.scale_polygons(self.viewer, [it.name for it in self.items], factor)

    def note_step(self, commands, factor):
        """The polygons were just resized, by a drag or by the + / - keys (ProjectTab.scale_polygons): Esc takes it back."""
        self.steps.append((factor, commands))

    def _last_done(self):
        """The last step of the undo list, or None; of a step of several polygons its first command."""
        stack = self.owner.undo_stack
        step = stack.command(stack.index() - 1) if stack.index() else None
        return step.child(0) if step is not None and step.childCount() else step

    def cancel(self):
        """Back to the size of when Edit size began: the changes made here are undone, which gives the stored outlines
        back exactly. One after which something else was done (a move, which stays) is taken back by its factor.

        (Never by comparing sizes on screen: zoomed out the outlines drawn are simplified ones, up to 1.3 % smaller, and
        Esc then "corrected" 2,500 of 3,500 crowns that had their size back already.)"""
        self._press = None
        self._draw(1.0)
        steps = [s for s in self.steps if s[1][0].applied]               # (the others: Ctrl+Z took them back)
        self.steps = []
        while steps and self._last_done() is steps[-1][1][0]:
            self.owner.undo()
            steps.pop()
        larger, back = {}, {}
        for factor, commands in steps:
            for cmd in commands:
                larger[cmd.group_name] = larger.get(cmd.group_name, 1.0) * factor
        for name, f in larger.items():
            back.setdefault(f, []).append(name)
        for f, names in back.items():
            if abs(f - 1.0) > 1e-9:
                self.owner.scale_polygons(self.viewer, names, 1.0 / f)

    def close(self):
        """Take the box and the handles away."""
        if self._press is not None:
            self._press = None
            self._draw(1.0)
        for it in [self.box, self.plate] + self.handles:
            try:
                if not sip.isdeleted(it) and it.scene() is not None:
                    it.scene().removeItem(it)
            except RuntimeError:
                logging.debug("[edit size] a handle was gone already", exc_info=True)
