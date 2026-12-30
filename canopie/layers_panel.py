"""
The list over a viewer of what is laid over its image, a line each: the layers
of the project (viewer_layers_dialog.py), and the raw frames and stitched crowns
Find canopy lays on an orthomosaic (canopy_finder_dialog.py).

It was a row of ticks before. The row was measured before a tick just added was
on screen, so it kept the width it had and squeezed every name to nothing as
frames were added; and a row of names has no room for more than a few.
"""
import weakref

import sip
from PyQt5 import QtCore, QtGui, QtWidgets

__all__ = ["LayerLine", "LayersPanel", "Section", "Tick"]

STYLE = """
LayersPanel { background: rgba(255,255,255,242); border: 1px solid #9e9e9e; border-radius: 3px; }
LayersPanel QScrollArea, LayersPanel #lines { background: transparent; }
LayersPanel QCheckBox { color: #202020; font-size: 11px; padding: 1px 4px; border: none; }
LayersPanel QCheckBox:hover { background: rgba(0,0,0,18); }
LayersPanel QLabel { color: #666666; font-size: 11px; padding: 3px 4px 1px 4px; }
LayersPanel QToolButton { color: #202020; font-size: 11px; border: none; padding: 1px 4px; }
LayersPanel QToolButton:hover { background: rgba(0,0,0,18); }
LayersPanel QToolButton::menu-indicator { image: none; }
LayersPanel QScrollBar:vertical { background: transparent; width: 9px; margin: 0px; }
LayersPanel QScrollBar::handle:vertical { background: rgba(0,0,0,90); border-radius: 4px; min-height: 18px; }
LayersPanel QScrollBar::add-line:vertical, LayersPanel QScrollBar::sub-line:vertical { height: 0px; }
LayersPanel QScrollBar::add-page:vertical, LayersPanel QScrollBar::sub-page:vertical { background: transparent; }
"""


class Tick(QtWidgets.QCheckBox):
    """A tick whose name is shortened in the middle where there is no room for it
    all: frames differ at the end of their names, mosaics often at the start.
    `box`: only its box is pressed, the name is for something else; "none": it has
    no box."""

    def __init__(self, name, tip="", box=None):
        super().__init__(str(name).replace("&", "&&"))
        self.name, self._box = str(name), box
        self.setToolTip(tip)
        self.setFocusPolicy(QtCore.Qt.NoFocus)           # (the keys are the viewer's)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)

    def minimumSizeHint(self):
        s = super().minimumSizeHint()
        return QtCore.QSize(min(s.width(), 60), s.height())

    def _part(self, which):
        o = QtWidgets.QStyleOptionButton()
        self.initStyleOption(o)
        return o, self.style().subElementRect(which, o, self)

    def hitButton(self, pos):
        if self._box is None:
            return super().hitButton(pos)
        r = self._part(QtWidgets.QStyle.SE_CheckBoxIndicator)[1]
        return self._box != "none" and pos.x() <= r.right() + 3

    def paintEvent(self, _event):
        p = QtWidgets.QStylePainter(self)
        o, room = self._part(QtWidgets.QStyle.SE_CheckBoxContents)
        text = self.fontMetrics().elidedText(self.name, QtCore.Qt.ElideMiddle, room.width())
        if self._box == "none":
            p.setPen(self.palette().color(QtGui.QPalette.WindowText))
            p.drawText(room, QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft, text)
            return
        o.text = text.replace("&", "&&")
        p.drawControl(QtWidgets.QStyle.CE_CheckBox, o)


class LayerLine(QtWidgets.QWidget):
    """A layer of the project: its tick, and its opacity (press it for a slider) or
    a sign that it is being read or could not be drawn. A press on its name chooses
    it, and it can be drawn up and down the list by it. `image`: the line of the
    image under the layers, which is always there."""
    ticked = QtCore.pyqtSignal(bool)
    faded = QtCore.pyqtSignal(float)
    chosen = QtCore.pyqtSignal(bool)                           # (with Ctrl: along with what is on screen)
    menu_asked = QtCore.pyqtSignal(QtCore.QPoint)              # (on the screen)

    def __init__(self, name, image=False):
        super().__init__()
        self.image, self.section = image, None                 # (the Section it is in)
        self.active, self._from, self._dragged = False, None, False
        self.tick = Tick(name, box="none" if image else "own")
        self.tick.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)
        self.tick.toggled.connect(self.ticked)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setRange(0, 100)
        self.slider.setMinimumWidth(150)
        self.slider.valueChanged.connect(lambda v: (self._write(v), self.faded.emit(v / 100.0)))
        self.state = QtWidgets.QToolButton()
        self.state.setFocusPolicy(QtCore.Qt.NoFocus)
        self.state.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        menu = QtWidgets.QMenu(self.state)
        act = QtWidgets.QWidgetAction(menu)
        act.setDefaultWidget(self.slider)
        menu.addAction(act)
        self.state.setMenu(menu)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        lay.addWidget(self.tick, 1)
        lay.addWidget(self.state)
        self.state.setVisible(not image)
        self._sign = ""

    def mark(self, active):
        """Is it the one the stretch and the bands act on?"""
        if active != self.active:
            self.active = bool(active)
            self.update()

    def paintEvent(self, _event):
        if self.active:
            p = QtGui.QPainter(self)
            p.fillRect(self.rect(), QtGui.QColor(70, 130, 180, 56))
            p.fillRect(0, 0, 3, self.height(), QtGui.QColor(70, 130, 180))

    # (a press on the box of the tick or on the opacity is theirs and does not come here)
    def mousePressEvent(self, event):
        event.accept()
        if event.button() == QtCore.Qt.LeftButton:
            self._from, self._dragged = event.globalPos(), False

    def mouseMoveEvent(self, event):
        event.accept()
        if self._from is None or self.image or self.section is None:
            return
        if not self._dragged and (event.globalPos() - self._from).manhattanLength() < QtWidgets.QApplication.startDragDistance():
            return
        if not self._dragged:
            self._dragged = True
            self.setCursor(QtCore.Qt.ClosedHandCursor)
        self.section.carry(self, self.section.mapFromGlobal(event.globalPos()).y())

    def mouseReleaseEvent(self, event):
        event.accept()
        if self._from is not None and event.button() == QtCore.Qt.LeftButton:
            dragged, self._from, self._dragged = self._dragged, None, False
            self.unsetCursor()
            if dragged:
                self.section.put_down()
            elif self.rect().contains(event.pos()):      # (not before: one that is drawn elsewhere is not chosen)
                self.chosen.emit(bool(event.modifiers() & QtCore.Qt.ControlModifier))

    def contextMenuEvent(self, event):
        event.accept()
        self.menu_asked.emit(event.globalPos())

    def _write(self, value):
        self.state.setText(self._sign or f"{value} %")

    def set(self, on, opacity, tip, sign=""):
        """`sign` stands in the place of the opacity ("" for none)."""
        for w in (self.tick, self.slider):
            w.blockSignals(True)
        self.tick.setChecked(bool(on))
        if not self.slider.isSliderDown():
            self.slider.setValue(int(round(opacity * 100)))
        for w in (self.tick, self.slider):
            w.blockSignals(False)
        self._sign = sign
        self._write(self.slider.value())
        self.tick.setToolTip(tip)
        self.state.setToolTip(tip if sign else "Opacity: press for a slider")


class Section(QtWidgets.QWidget):
    """The lines of one owner. Its title is only shown beside another section."""

    def __init__(self, panel, title):
        super().__init__()
        self.panel = panel
        self.title = QtWidgets.QLabel(title)
        self.sorted = None                               # callable(lines): the user drew a line to another place
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.title)
        self._lines = []

    def add(self, line, counts=True):
        """`counts`: a layer, not something said of the others."""
        line.setProperty("counts", bool(counts))
        line.section = self
        self._lines.append(line)
        self.layout().addWidget(line)
        line.show()                                      # (Qt would show it later: the list is measured now)

    def order(self, lines):
        """Put its lines in this order, the first at the top."""
        if lines != self._lines:
            for i, line in enumerate(lines):
                self.layout().insertWidget(i + 1, line)  # (under the title)
            self._lines = list(lines)

    def carried(self):
        """Is a line being drawn to another place now?"""
        return any(getattr(w, "_dragged", False) for w in self._lines)

    def carry(self, line, y):
        """A line is drawn to the height `y`: it changes places with those it passes, never with the image's."""
        others = [w for w in self._lines if w is not line and not getattr(w, "image", False)]
        at = sum(1 for w in others if y > w.geometry().center().y())
        rest = [w for w in self._lines if getattr(w, "image", False)]
        self.order(others[:at] + [line] + others[at:] + rest)
        self.layout().activate()
        self.panel.area.ensureWidgetVisible(line, 0, line.height())

    def put_down(self):
        if self.sorted is not None:
            self.sorted(list(self._lines))

    def drop(self, line):
        self._lines.remove(line)
        self.layout().removeWidget(line)
        line.hide()
        line.deleteLater()

    def count(self):
        return 0 if self.isHidden() else sum(1 for w in self._lines if w.property("counts") and not w.isHidden())

    def setVisible(self, on):
        super().setVisible(on)
        if not sip.isdeleted(self.panel):
            self.panel.arrange()


class LayersPanel(QtWidgets.QFrame):
    """The list of one viewer, at its top left: as wide as its longest name and as
    tall as its lines, up to about half of the viewer; it scrolls then."""
    folded = False                                       # to its title; the same in every viewer
    _all = weakref.WeakSet()

    @classmethod
    def of(cls, viewer, make=True):
        """The list of a viewer (None when it has none and `make` is off)."""
        p = getattr(viewer, "_layers_panel", None)
        if p is not None and not sip.isdeleted(p):
            return p
        if not make:
            return None
        viewer._layers_panel = cls(viewer)
        return viewer._layers_panel

    def __init__(self, viewer):
        super().__init__(viewer)
        self.viewer = viewer
        self.open_window = None                          # callable(): the button at the right of the title
        self.setStyleSheet(STYLE)
        self.setCursor(QtCore.Qt.ArrowCursor)
        self.head = QtWidgets.QToolButton()
        self.head.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.head.setFocusPolicy(QtCore.Qt.NoFocus)
        self.head.setToolTip("What is laid over this image, the first on top. Press to fold or unfold the list.\n"
                             "Press a name to see that layer alone; the others are not read. Tick the boxes to see several\n"
                             "at once, or press a name with Ctrl. The stretch and the bands act on the one chosen.\n"
                             "Draw a name up or down to change its order; right-click it for more")
        self.head.clicked.connect(self._fold)
        self.more = QtWidgets.QToolButton()
        self.more.setText("…")
        self.more.setFocusPolicy(QtCore.Qt.NoFocus)
        self.more.setToolTip("Layers window: add, remove, order")
        self.more.clicked.connect(lambda: self.open_window and self.open_window())
        self.content = QtWidgets.QWidget(objectName="lines")
        self._sections = QtWidgets.QVBoxLayout(self.content)
        self._sections.setContentsMargins(0, 0, 0, 0)
        self._sections.setSpacing(0)
        self.area = QtWidgets.QScrollArea()
        self.area.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.area.setFocusPolicy(QtCore.Qt.NoFocus)
        self.area.setWidgetResizable(True)
        self.area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.area.setWidget(self.content)
        top = QtWidgets.QHBoxLayout()
        top.setSpacing(2)
        top.addWidget(self.head)
        top.addStretch(1)
        top.addWidget(self.more)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(3, 2, 3, 2)
        lay.setSpacing(1)
        lay.addLayout(top)
        lay.addWidget(self.area, 1)
        self._named = {}
        self.hide()
        viewer.viewport().installEventFilter(self)       # (the viewer's own resize comes before its viewport has the size)
        LayersPanel._all.add(self)

    def section(self, title, first=False):
        """The section of that title, made when first asked for."""
        s = self._named.get(title)
        if s is None:
            s = self._named[title] = Section(self, title)
            s.hide()
            self._sections.insertWidget(0 if first else self._sections.count(), s)
        return s

    def _fold(self):
        LayersPanel.folded = not LayersPanel.folded
        for p in list(LayersPanel._all):
            if not sip.isdeleted(p):
                p.arrange()

    def arrange(self):
        """Its title, size and place, from its lines as they are now."""
        shown = [s for s in self._named.values() if not s.isHidden()]
        if not shown or getattr(type(self.viewer), "overlays_muted", False):      # (the eye button)
            self.hide()
            return
        for s in shown:
            s.title.setVisible(len(shown) > 1)
            s.layout().activate()
        self._sections.activate()
        self.head.setText(f"Layers ({sum(s.count() for s in shown)})")
        self.head.setArrowType(QtCore.Qt.RightArrow if self.folded else QtCore.Qt.DownArrow)
        self.more.setVisible(self.open_window is not None)
        self.area.setVisible(not self.folded)
        for w in self.findChildren(QtWidgets.QWidget):
            w.ensurePolished()                           # (the style sheet's font and margins, before measuring)
        vp, bar = self.viewer.viewport().geometry(), getattr(self.viewer, "_stretchbar", None)
        # under the stretch bar, which comes and goes at the top; clear of the bars at the bottom
        y = 8 + (bar.sizeHint().height() + 4 if bar is not None else 0)
        most_w, most_h = max(150, int(0.55 * vp.width())), max(70, min(int(0.6 * vp.height()), vp.height() - y - 60))
        self.ensurePolished()
        head = self.layout().itemAt(0).sizeHint()
        lines = self.content.sizeHint()
        w, h = head.width() + 8, head.height() + 6
        if not self.folded:
            h = min(h + 1 + lines.height(), most_h)
            scrolls = h < head.height() + 7 + lines.height()
            w = max(w, lines.width() + 8 + (self.area.verticalScrollBar().sizeHint().width() if scrolls else 0))
        self.setGeometry(vp.x() + 8, vp.y() + y, min(w, most_w), h)
        self.show()
        self.raise_()

    def eventFilter(self, obj, event):
        if event.type() == QtCore.QEvent.Resize:
            self.arrange()
        return False

    # what is done on the list is not done on the image under it
    def mousePressEvent(self, event):
        event.accept()

    mouseReleaseEvent = mouseDoubleClickEvent = mouseMoveEvent = wheelEvent = contextMenuEvent = mousePressEvent
