"""The list over a viewer of what is laid over its image (layers_panel.py), filled by Find canopy and the Annotator
(CanopyFinderDialog._overlay_ticks). Its lines for the layers of a project are tested in test_viewer_layers_screen.py.

It was one row of ticks: each frame laid over made them narrower, until no name could be read (2026-12-28)."""
import os

import pytest
from PyQt5 import QtCore, QtGui, QtTest, QtWidgets

from ..canopy_finder_dialog import CanopyFinderDialog
from ..image_viewer import ImageViewer
from ..layers_panel import LayersPanel

pytestmark = pytest.mark.viewer


class Owner:
    """What lays frames over a viewer: the real functions of the Find canopy window, without the window."""

    def __init__(self):
        self._overlays = []

    def lay(self, viewer, frame, z=0.75, crown=False):
        items = [QtWidgets.QGraphicsPixmapItem(QtGui.QPixmap(30, 20))]
        items[0].setZValue(z)
        if crown:
            items.append(QtWidgets.QGraphicsPolygonItem(QtGui.QPolygonF([QtCore.QPointF(*p) for p in ((0, 0), (9, 0), (9, 9))])))
            items[1].setZValue(0.8)
        for it in items:
            it.setData(0, frame)
            viewer._scene.addItem(it)
            self._overlays.append((viewer, it))
        self._overlay_ticks(viewer)
        return items


for _name in ("_live_overlays", "_overlay_ticks", "_overlays_follow", "_apply_overlay_visibility",
              "_overlay_lines_again", "_drop_overlays_of", "clear_overlays"):
    setattr(Owner, _name, CanopyFinderDialog.__dict__[_name])


def frames(n):
    return [f"D:/flight/P0194{857 + i}.jpg" for i in range(n)]


def name(frame):
    return os.path.splitext(os.path.basename(frame))[0]


@pytest.fixture
def viewer(qapp, monkeypatch):
    monkeypatch.setattr(LayersPanel, "folded", False)
    monkeypatch.setattr(ImageViewer, "overlays_muted", False)
    v = ImageViewer()
    v.resize(620, 420)
    v.show()
    v.set_image(QtGui.QPixmap(600, 400))
    qapp.processEvents()
    yield v
    v.hide()


def lines(viewer):
    """The ticks shown, from the top of the list down."""
    ticks = [t for t in viewer._layers_panel.findChildren(QtWidgets.QCheckBox) if t.isVisible()]
    return sorted(ticks, key=lambda t: t.mapTo(viewer, QtCore.QPoint(0, 0)).y())


def is_whole(tick):
    """Is there room for its whole name?"""
    return tick.width() >= tick.sizeHint().width()


def inside(viewer):
    return viewer.viewport().geometry().contains(viewer._layers_panel.geometry())


def test_every_frame_has_a_line_and_its_whole_name(viewer, qapp):
    f = Owner()
    for n, frame in enumerate(frames(7)):
        f.lay(viewer, frame)
        if n < 2:
            qapp.processEvents()                       # (laid one by one as they are ready, or many at once)
    panel = viewer._layers_panel
    ticks = lines(viewer)
    assert [t.text() for t in ticks] == [name(x) for x in reversed(frames(7))]       # the last laid is on top
    tops = [t.mapTo(viewer, QtCore.QPoint(0, 0)).y() for t in ticks]
    assert all(b - a >= ticks[0].height() for a, b in zip(tops, tops[1:]))           # none over another
    assert all(is_whole(t) for t in ticks) and inside(viewer)
    assert panel.head.text() == "Layers (7)" and panel.area.verticalScrollBar().maximum() == 0


def test_a_long_list_scrolls_and_stays_inside_the_viewer(viewer, qapp):
    f = Owner()
    for frame in frames(40):
        f.lay(viewer, frame)
    qapp.processEvents()
    panel, bar = viewer._layers_panel, viewer._layers_panel.area.verticalScrollBar()
    assert inside(viewer) and panel.height() <= 0.61 * viewer.viewport().height()
    assert bar.maximum() > 0 and all(is_whole(t) for t in lines(viewer))
    bar.setValue(bar.maximum())
    last = lines(viewer)[-1]
    at = last.mapTo(panel.area.viewport(), QtCore.QPoint(0, 0)).y()
    assert last.text() == name(frames(1)[0]) and 0 <= at <= panel.area.viewport().height() - last.height()


def test_the_list_follows_the_size_of_its_viewer(viewer, qapp):
    f = Owner()
    long = "D:/flight/" + "a_very_long_name_of_a_frame_" * 5 + "0861.jpg"
    for frame in frames(9) + [long]:
        f.lay(viewer, frame)
    for size in ((300, 230), (900, 700), (420, 260)):
        viewer.resize(*size)
        qapp.processEvents()
        assert inside(viewer), size
        assert viewer._layers_panel.width() <= 0.56 * viewer.viewport().width(), size
        assert not is_whole(lines(viewer)[0]) and is_whole(lines(viewer)[1]), size
    assert viewer._cf_overlay_box.frame_cbs[long].toolTip().count("a_very_long_name") == 5


def test_a_stitched_crown_is_listed_over_the_frames(viewer):
    f = Owner()
    f.lay(viewer, "D:/x/crown_stitched.tif", z=0.77, crown=True)
    a = f.lay(viewer, frames(1)[0], crown=True)
    b = f.lay(viewer, frames(2)[1])                    # (no crown of its own: still over the first frame)
    assert [t.text() for t in lines(viewer)] == ["Matched crowns", "crown_stitched", name(frames(2)[1]),
                                                 name(frames(1)[0])]
    assert viewer._layers_panel.head.text() == "Layers (3)"
    box = viewer._cf_overlay_box
    box.cb_crown.setChecked(False)
    assert a[0].isVisible() and not a[1].isVisible() and b[0].isVisible()
    f._drop_overlays_of("D:/x/crown_stitched.tif")     # (a frame rejected, a stitch made again)
    f._drop_overlays_of(frames(1)[0])
    assert [t.text() for t in lines(viewer)] == [name(frames(2)[1])]                 # no crown is left to show


def test_find_canopy_and_the_annotator_share_the_list(viewer):
    """Each cleared the other's ticks, and a frame both had laid followed only one of them."""
    one, two = Owner(), Owner()
    both, only_one, only_two = frames(3)
    a, b = one.lay(viewer, both, crown=True), two.lay(viewer, both, crown=True)
    c, d = one.lay(viewer, only_one), two.lay(viewer, only_two)
    box = viewer._cf_overlay_box
    assert set(box.frame_cbs) == {both, only_one, only_two} and len(lines(viewer)) == 4
    box.frame_cbs[both].setChecked(False)
    assert not any(it.isVisible() for it in a + b) and c[0].isVisible() and d[0].isVisible()
    box.frame_cbs[both].setChecked(True)
    box.cb_crown.setChecked(False)
    assert a[0].isVisible() and b[0].isVisible() and not a[1].isVisible() and not b[1].isVisible()
    one.clear_overlays()
    assert set(box.frame_cbs) == {both, only_two} and d[0].isVisible() and not box.isHidden()
    two.clear_overlays()
    assert box.isHidden() and viewer._layers_panel.isHidden() and not box.laid


def test_a_frame_unticked_stays_off_while_it_is_laid_again(viewer):
    f = Owner()
    a, b = frames(2)
    f.lay(viewer, a)
    f.lay(viewer, b)
    viewer._cf_overlay_box.frame_cbs[a].setChecked(False)
    f.clear_overlays(again=True)                       # (a crown was moved: the frames are laid again on their new place)
    item, = f.lay(viewer, a)
    assert not item.isVisible() and not viewer._cf_overlay_box.frame_cbs[a].isChecked()
    assert f.lay(viewer, b)[0].isVisible()
    f.clear_overlays()                                 # (cleared, or the next crown: a new start)
    assert f.lay(viewer, a)[0].isVisible()


def test_the_list_folds_in_every_viewer_and_the_eye_hides_it(viewer, qapp):
    other = ImageViewer()
    other.resize(500, 400)
    other.show()
    other.set_image(QtGui.QPixmap(600, 400))
    f = Owner()
    for v in (viewer, other):
        for frame in frames(5):
            f.lay(v, frame)
    qapp.processEvents()
    tall = viewer._layers_panel.height()
    viewer._layers_panel.head.click()
    qapp.processEvents()
    assert not lines(viewer) and not lines(other) and viewer._layers_panel.isVisible()
    assert viewer._layers_panel.height() < 0.4 * tall
    viewer._layers_panel.head.click()
    assert len(lines(viewer)) == len(lines(other)) == 5 and viewer._layers_panel.height() == tall
    btn = viewer._overlay_toggle_btn
    btn.toggle_overlays()
    assert viewer._layers_panel.isHidden() and other._layers_panel.isHidden()
    f.lay(viewer, frames(6)[5])
    assert viewer._layers_panel.isHidden()             # (a frame that comes meanwhile does not bring it back)
    btn.toggle_overlays()
    assert len(lines(viewer)) == 6 and len(lines(other)) == 5
    other.hide()


def test_nothing_done_on_the_list_reaches_the_image(viewer, qapp):
    f = Owner()
    for frame in frames(5):
        f.lay(viewer, frame)
    qapp.processEvents()
    panel, reached = viewer._layers_panel, []

    class Watch(QtCore.QObject):
        def eventFilter(self, obj, event):
            if event.type() in (QtCore.QEvent.MouseButtonPress, QtCore.QEvent.Wheel, QtCore.QEvent.ContextMenu):
                reached.append(event.type())
            return False
    watch = Watch()
    viewer.installEventFilter(watch)
    viewer.viewport().installEventFilter(watch)
    zoom = viewer.current_zoom_factor()
    for w in (panel, panel.content, lines(viewer)[2]):
        at = QtCore.QPoint(3, w.height() // 2)
        g = w.mapToGlobal(at)
        qapp.sendEvent(w, QtGui.QWheelEvent(QtCore.QPointF(at), QtCore.QPointF(g), QtCore.QPoint(0, 0),
                                            QtCore.QPoint(0, 120), QtCore.Qt.NoButton, QtCore.Qt.NoModifier,
                                            QtCore.Qt.NoScrollPhase, False))
        QtTest.QTest.mouseClick(w, QtCore.Qt.LeftButton, pos=at)
        qapp.sendEvent(w, QtGui.QContextMenuEvent(QtGui.QContextMenuEvent.Mouse, at, g))
    assert not reached and viewer.current_zoom_factor() == zoom
    viewer.removeEventFilter(watch)
    viewer.viewport().removeEventFilter(watch)
