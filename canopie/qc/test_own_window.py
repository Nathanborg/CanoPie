"""A project in a window of its own, a tab for each image of the root (own_window.py), out of CanoPie's real main window."""
import logging
import os

import cv2
import numpy as np
import pytest
from PyQt5 import QtCore, QtGui, QtTest, QtWidgets

from .. import own_window as OW
from .. import polygon_manager as PM
from .. import viewer_layers as VL
from ..image_viewer import ImageViewer, _ZoomBar
from .test_layer_values import record
from .test_refresh_viewer import N, ring
from .test_remove_image import answer, close, drawn, names  # noqa: F401 (answer: a fixture)
from .test_viewer_layers_screen import _TABS, save_in, screen, textured  # noqa: F401 (screen: a fixture)

pytestmark = [pytest.mark.viewer, pytest.mark.polygons]

KEY = QtCore.Qt
W, H = 480, 360                                # (smaller ones would be shown at more than 20x, which "Fix" does not pass on)
RING = [[120, 100], [320, 110], [280, 280], [130, 240]]


def photos(folder, *names):
    folder.mkdir(exist_ok=True)
    for i, n in enumerate(names):
        cv2.imwrite(str(folder / n), np.random.default_rng(i).integers(0, 255, (H, W, 3), dtype=np.uint8))
    return [str(folder / n) for n in names]


@pytest.fixture
def canopie(screen, monkeypatch):  # noqa: F811
    """The screen, its project in CanoPie's main window."""
    from ..main_window import MainWindow
    screen.mouse = None                                       # (the image it is over)
    monkeypatch.setattr(ImageViewer, "underMouse", lambda v: v is screen.mouse)
    screen.tabs.hide()                                        # (another project on screen would share Z and R)
    win = screen.win = MainWindow()
    win.resize(1800, 900)                                     # (as wide as five images in a row need)
    win.setMinimumSize(1800, 900)                             # (else Windows cuts it to the screen: 1024 x 768 on GitHub)
    win.show()
    in_main(screen)
    yield screen
    logging.getLogger().removeHandler(win._status_handler)
    win.close()


def in_main(screen):
    """The project in front in the main window is the one the test goes on with."""
    screen.tabs, screen.pt = screen.win.tab_widget, screen.win.get_current_tab()
    screen.pt._unsaved_ax_dir = str(screen.edits)
    _TABS.append((screen.win, screen.pt))
    return screen.pt


def press(widget, key, mods=KEY.NoModifier):
    """A key, in the window of this widget (the one in use, whatever else is on the screen of who runs the tests)."""
    QtWidgets.QApplication.setActiveWindow(widget.window())
    QtTest.QTest.keyClick(widget, key, mods)


def out(screen, name):
    """Click the ❐ of an image: the project's own window."""
    rec, = [r for r in screen.pt.viewer_widgets if os.path.basename(r["image_data"].filepath) == name]
    b, = [b for b in rec["container"].findChildren(QtWidgets.QToolButton) if b.text() == "❐"]
    b.click()
    screen.pump(0.05)
    return screen.pt._own_window


def tabs(screen):
    """(the images on its tabs, the one in front). All of them are as large as the window, and only the one in front works."""
    pt, recs, pages = screen.pt, screen.pt.viewer_widgets, screen.pt._own_window.pages
    assert OW.is_out(pt) and pt.window().isVisible() and pages.isVisible() and pt.image_grid_layout.count() == 0
    assert [pages.widget(i) for i in range(pages.count())] == [r["container"] for r in recs]
    assert [r["band_index"] for r in recs] == list(range(1, len(recs) + 1))
    assert len({(v.width(), v.height()) for v in pt._tab_viewers()}) == 1
    assert [v.isEnabled() for v in pt._tab_viewers()] == [i == pages.currentIndex() for i in range(len(recs))]
    assert [pages.tabToolTip(i) for i in range(len(recs))] == [r["image_data"].filepath for r in recs]
    said = [pages.tabText(i) for i in range(pages.count())]
    assert said == [os.path.basename(r["image_data"].filepath) for r in recs]
    return said, said[pages.currentIndex()]


def times(v):
    """How many times as large as the whole picture would be (1: it is just whole)."""
    seen, whole = v.mapToScene(v.viewport().rect()).boundingRect(), v._image.sceneBoundingRect()
    return max(whole.width() / seen.width(), whole.height() / seen.height())


def middle(v):
    """Where the middle of the view is in the picture, as parts of its width and height."""
    c, r = v.mapToScene(v.viewport().rect()).boundingRect().center(), v._image.sceneBoundingRect()
    return (c.x() - r.x()) / r.width(), (c.y() - r.y()) / r.height()


def look(v, zoom, x, y):
    """The user goes to a place of a picture (what the wheel and a drag end in)."""
    _ZoomBar._viewers_cache = None                            # (those of half a second ago)
    for _ in range(2):                                        # (the scroll bars come, and take their part of the view)
        v.set_zoom_factor(v.current_zoom_factor() * zoom / times(v))
        QtWidgets.QApplication.processEvents()
    r = v._image.sceneBoundingRect()
    v.centerOn(r.x() + x * r.width(), r.y() + y * r.height())
    _ZoomBar.update_fixed_center(v)


def whole(pt):
    """Its pictures are shown whole (beside the scroll bars, at most)."""
    return all(0.95 < times(v) < 1.05 for v in pt._tab_viewers())


def show(vs, zoom, x, y, within=0.02):
    """Each of them shows this part of its picture."""
    np.testing.assert_allclose([(times(v) / zoom, *middle(v)) for v in vs], [(1.0, x, y)] * len(vs), rtol=0, atol=within)


# ------------------------------------------------------------------------ out, and back
def test_out_and_back(canopie, tmp_path):
    vs = canopie.open(*photos(tmp_path / "p", "1.png", "2.png", "3.png", "4.png", "5.png", "6.png"))
    pt, small = canopie.pt, vs[0].width()
    look(vs[0], 3.0, 0.4, 0.6)
    canopie.pump(0.1)
    fixed = _ZoomBar._fixed_zoom
    own = out(canopie, "3.png")
    assert own.isMaximized() and own.windowTitle() == "Project 1 - CanoPie"
    assert tabs(canopie) == (["1.png", "2.png", "3.png", "4.png", "5.png", "6.png"], "3.png")
    assert pt._tab_viewers() == vs and vs[0].width() > 2 * small                   # (the same viewers, larger)
    show(vs, 3.0, 0.4, 0.6)
    assert _ZoomBar._fixed_zoom == pytest.approx(fixed)       # (what is shared stays that of the grid)
    main = canopie.win
    assert main.get_current_tab() is pt and main.tab_widget.indexOf(pt) == 0 and main.tab_widget.count() == 1
    stand_in, = main.findChildren(OW.StandIn)
    assert stand_in.isVisible() and not pt.project_label.isVisible()

    own.close()
    canopie.pump(0.05)
    assert names(canopie) == ["1.png", "2.png", "3.png", "4.png", "5.png", "6.png"]
    assert main.get_current_tab() is pt and pt.isVisible() and pt.project_label.isVisible() and own.isHidden()
    assert not main.findChildren(OW.StandIn) and own.pages.count() == 0 and not own.pages.isVisible()
    assert pt._tab_viewers() == vs and all(v.isEnabled() and v.isVisible() and v.fix_scale == 1 for v in vs)
    assert vs[0].width() == small
    show(vs, 3.0, 0.4, 0.6)
    assert _ZoomBar._fixed_zoom == pytest.approx(vs[0].current_zoom_factor())

    assert out(canopie, "6.png") is own                       # (one window for a project, however often)
    assert tabs(canopie)[1] == "6.png"
    own.close()
    canopie.mouse = vs[3]
    press(vs[0], KEY.Key_F11)
    assert tabs(canopie)[1] == "4.png"


def test_f11_wherever_one_is(canopie, tmp_path):
    pt = canopie.pt
    press(pt, KEY.Key_F11)                                    # nothing is open yet
    own = pt._own_window
    assert OW.is_out(pt) and own.pages.count() == 0
    press(own.pages, KEY.Key_S)
    a, _b = canopie.open(*photos(tmp_path / "p", "1.png", "2.png"))
    assert tabs(canopie) == (["1.png", "2.png"], "1.png") and whole(pt)
    press(a, KEY.Key_F11)
    assert names(canopie) == ["1.png", "2.png"] and whole(pt)
    press(a, KEY.Key_F11)
    stand_in, = canopie.win.findChildren(OW.StandIn)
    press(stand_in, KEY.Key_F11)                              # in the main window
    canopie.pump(0.3)
    assert names(canopie) == ["1.png", "2.png"]
    press(a, KEY.Key_F11)
    canopie.win.findChildren(OW.StandIn)[0].findChild(QtWidgets.QPushButton).click()
    assert names(canopie) == ["1.png", "2.png"]


def test_out_while_the_images_are_still_being_read(canopie, tmp_path):
    canopie.pt.open_image_paths(photos(tmp_path / "p", "1.png", "2.png", "3.png"), 3)
    assert canopie.pump(10, lambda: canopie.pt.viewer_widgets)
    press(canopie.pt, KEY.Key_F11)
    canopie.loaded("1.png", "2.png", "3.png")
    assert tabs(canopie) == (["1.png", "2.png", "3.png"], "1.png")
    assert whole(canopie.pt)


def test_its_title_is_the_projects(canopie, tmp_path, monkeypatch):
    canopie.open(*photos(tmp_path / "p", "1.png"))
    own = out(canopie, "1.png")
    save_in(canopie, tmp_path / "Barro Colorado", monkeypatch)
    assert own.windowTitle() == "Barro Colorado - CanoPie" and OW.is_out(canopie.pt)


# ------------------------------------------------------------------------ in the window
def test_another_root(canopie, tmp_path):
    """The next root comes into the same window: the same tab in front, the same place at the same zoom."""
    canopie.open(*photos(tmp_path / "p", *[f"{i}.png" for i in range(1, 9)]), batch=3)
    own = out(canopie, "1.png")
    press(own.pages.front(), KEY.Key_W)
    v = own.pages.front()                                     # (3.png)
    look(v, 3.5, 0.5, 0.55)
    v.horizontalScrollBar().setValue(v.horizontalScrollBar().value() - int(0.1 * v._image.sceneBoundingRect().width() * v.transform().m11()))
    show([v], 3.5, 0.4, 0.55)                                 # (by its scroll bar: the images behind it stay where they were)
    press(v, KEY.Key_D)
    canopie.loaded("4.png", "5.png", "6.png")
    assert tabs(canopie) == (["4.png", "5.png", "6.png"], "6.png") and own.focusWidget() is own.pages.front()
    show(canopie.pt._tab_viewers(), 3.5, 0.4, 0.55)
    assert len(own.findChildren(ImageViewer)) == 3            # (those of the root before are gone)
    press(own.pages.front(), KEY.Key_Right)
    canopie.loaded("7.png", "8.png")
    assert tabs(canopie) == (["7.png", "8.png"], "8.png")     # (it has no third image)
    press(own.pages.front(), KEY.Key_A)
    canopie.loaded("4.png", "5.png", "6.png")
    assert tabs(canopie)[1] == "6.png"
    show(canopie.pt._tab_viewers(), 3.5, 0.4, 0.55)

    own.showNormal()
    own.resize(2400, 900)                                     # (its toolbar is long)
    canopie.pump(0.05)
    box = canopie.pt.root_number_input                        # a number is typed: the box keeps the keys
    box.setFocus()
    assert own.focusWidget() is box
    box.setText("1")
    press(box, KEY.Key_Return)
    canopie.loaded("1.png", "2.png", "3.png")
    assert tabs(canopie)[1] == "3.png" and own.focusWidget() is box
    own.close()
    assert names(canopie) == ["1.png", "2.png", "3.png"]
    show(canopie.pt._tab_viewers(), 3.5, 0.4, 0.55)


def test_its_border_is_dragged(canopie, tmp_path):
    """Its pictures get a new size at every step of the mouse, and the place in the middle stays."""
    vs = canopie.open(*photos(tmp_path / "p", "1.png", "2.png"))
    own = out(canopie, "2.png")
    own.showNormal()
    own.resize(1500, 800)
    canopie.pump(0.05)
    look(vs[1], 3.0, 0.4, 0.6)
    canopie.pump(0.05)
    before, size = [middle(v) for v in vs], own.size()
    for k in [*range(1, 31), *range(29, -1, -1)]:
        own.resize(size.width() + 3 * k, size.height() + 2 * k)
        QtWidgets.QApplication.processEvents()
    np.testing.assert_allclose([middle(v) for v in vs], before, rtol=0, atol=1e-6)


def test_the_image_before_and_after(canopie, tmp_path):
    vs = canopie.open(*photos(tmp_path / "p", "1.png", "2.png", "3.png"))
    own = out(canopie, "2.png")
    look(own.pages.front(), 3.0, 0.6, 0.4)
    canopie.pump(0.1)
    for key, name in ((KEY.Key_S, "3.png"), (KEY.Key_S, "1.png"), (KEY.Key_W, "3.png"), (KEY.Key_W, "2.png")):
        press(own.pages.front(), key)
        assert tabs(canopie)[1] == name and own.focusWidget() is own.pages.front()
        show([own.pages.front()], 3.0, 0.6, 0.4)
    bar = own.pages.tabBar()
    QtTest.QTest.mouseClick(bar, KEY.LeftButton, pos=bar.tabRect(0).center())
    assert tabs(canopie)[1] == "1.png" and own.focusWidget() is vs[0]


def test_only_the_image_in_front_is_painted_and_read(canopie, tmp_path):
    vs = canopie.open(*photos(tmp_path / "p", "1.png", "2.png", "3.png"))
    painted, read = [], []

    class Painted(QtCore.QObject):
        def eventFilter(self, viewport, event):
            if event.type() == QtCore.QEvent.Paint:
                painted.append(viewport.parentWidget())
            return False
    watch = Painted()
    for v in vs:
        v.viewport().installEventFilter(watch)
        v.enable_highres_viewport(lambda viewer, _rect: read.append(viewer))
    one, two, three = vs
    look(one, 3.0, 0.5, 0.5)
    canopie.pump(0.5)
    assert set(painted) == set(read) == set(vs)               # (side by side: all of them)

    own = out(canopie, "2.png")
    canopie.pump(0.5)
    painted.clear(), read.clear()
    look(two, 5.0, 0.4, 0.4)
    canopie.pump(0.5)
    assert set(painted) == {two} and read == [two]
    show(vs, 5.0, 0.4, 0.4)                                   # (the others went there too)
    painted.clear(), read.clear()
    press(two, KEY.Key_S)
    canopie.pump(0.5)
    assert set(painted) == {three} and read == [three]        # its turn
    read.clear()
    press(three, KEY.Key_W)
    canopie.pump(0.5)
    assert read == []                                         # (it has what it needs)
    own.close()
    canopie.pump(0.5)
    assert set(read) == set(vs)


@pytest.mark.parametrize("fix", [True, False])
def test_the_window_gets_another_size(canopie, tmp_path, fix):
    """The pictures grow and shrink with it, each at the place it shows. With "Fix" on they keep one zoom, that of the one in
    front."""
    a, b = photos(tmp_path / "p", "1.png", "2.png")
    if not fix:
        cv2.imwrite(b, cv2.resize(cv2.imread(b), (H, W)))                           # (a tall one)
    vs = canopie.open(a, b)
    if not fix:
        vs[0]._zoombar._btn_fix.click()
    assert _ZoomBar._zoom_sync_enabled is fix
    look(vs[0], 3.0, 0.6, 0.4)
    canopie.pump(0.1)
    if not fix:
        look(vs[1], 5.0, 0.3, 0.5)
    second = (3.0, 0.6, 0.4) if fix else (5.0, 0.3, 0.5)
    own = out(canopie, "1.png")

    def both():
        show(vs[:1], 3.0, 0.6, 0.4)
        show(vs[1:], *second)
    both()
    own.showNormal()
    for w, h in ((640, 420), (420, 580), (700, 560)):
        own.resize(w, h)
        canopie.pump(0.05)
        both()
        tabs(canopie)
    own.close()
    canopie.pump(0.05)
    both()


def drag(v, a, b, button):
    port = v.viewport()
    for kind, pos, which, held in ((QtCore.QEvent.MouseButtonPress, a, button, button), (QtCore.QEvent.MouseMove, b, KEY.NoButton, button),
                                   (QtCore.QEvent.MouseButtonRelease, b, button, KEY.NoButton)):
        QtWidgets.QApplication.sendEvent(port, QtGui.QMouseEvent(kind, QtCore.QPointF(*pos), QtCore.QPointF(port.mapToGlobal(QtCore.QPoint(*pos))),
                                                                 which, held, KEY.NoModifier))


def wheel(v, _images):
    at = v.rect().center()
    v._last_wheel_time = 0.0                                  # (one step, at once)
    v.wheelEvent(QtGui.QWheelEvent(QtCore.QPointF(at), QtCore.QPointF(v.mapToGlobal(at)), QtCore.QPoint(0, 120), QtCore.QPoint(0, 120),
                                   KEY.NoButton, KEY.NoModifier, KEY.NoScrollPhase, False))


def rectangle(v, _images):
    v.set_rect_zoom_mode(True)
    drag(v, (200, 100), (440, 280), KEY.RightButton)
    v.set_rect_zoom_mode(False)


def off_and_on(v, _images):
    v._zoombar._btn_fix.click()
    look(v, 3.0, 0.5, 0.5)
    v._zoombar._btn_fix.click()


def aligned(v, images):
    v._zoombar._btn_fix.click()                               # (off: aligning puts it on)
    look(v, 3.0, 0.5, 0.5)
    v.parentWidget().window().project.apply_view_alignment(images[0], {p: {"M": [[1, 0, 0.0], [0, 1, 0.0]]} for p in images[1:]})


@pytest.mark.parametrize("act", [wheel, rectangle, off_and_on, aligned])
def test_the_zoom_that_fix_shares_is_that_of_the_grid(canopie, tmp_path, act):
    """Whatever sets it there: the other tabs, the next root and the grid have the same view."""
    images = photos(tmp_path / "p", "1.png", "2.png", "3.png", "4.png")
    canopie.open(*images, batch=2)
    own = out(canopie, "1.png")
    v = own.pages.front()
    assert v.fix_scale == own.pages.scale and abs(own.pages.scale - 1) > 0.01      # (larger or smaller, as the screen is)
    before = v.current_zoom_factor()
    act(v, images)
    zoom, part = v.current_zoom_factor(), times(v)
    assert zoom > 1.1 * before and _ZoomBar._fixed_zoom * v.fix_scale == pytest.approx(zoom)
    canopie.pump(0.2)
    assert [x.current_zoom_factor() for x in canopie.pt._tab_viewers()] == [pytest.approx(zoom)] * 2
    press(v, KEY.Key_D)
    canopie.loaded("3.png", "4.png")
    assert [x.current_zoom_factor() for x in canopie.pt._tab_viewers()] == [pytest.approx(zoom)] * 2
    own.close()
    assert _ZoomBar._fixed_zoom == pytest.approx(own.pages.scale * canopie.pt._tab_viewers()[0].current_zoom_factor())
    assert times(canopie.pt._tab_viewers()[0]) == pytest.approx(part, rel=0.05)


def test_the_first_root_after_z(canopie, tmp_path):
    """Z forgets the shared zoom: that of the next picture, shown whole, is shared from then on."""
    canopie.open(*photos(tmp_path / "p", "1.png", "2.png", "3.png", "4.png"), batch=2)
    own = out(canopie, "1.png")
    look(own.pages.front(), 3.0, 0.5, 0.5)
    press(own.pages.front(), KEY.Key_Z)
    assert whole(canopie.pt) and _ZoomBar._fixed_zoom is None
    press(own.pages.front(), KEY.Key_D)
    canopie.loaded("3.png", "4.png")
    assert whole(canopie.pt)
    assert _ZoomBar._fixed_zoom * own.pages.scale == pytest.approx(own.pages.front().current_zoom_factor())
    own.close()
    canopie.pump(0.05)
    assert whole(canopie.pt)


def test_an_image_is_edited_there(canopie, tmp_path):
    """The Image Editor shows its image anew, whole: so it is there."""
    canopie.open(*photos(tmp_path / "p", "1.png", "2.png"))
    v = out(canopie, "1.png").pages.front()
    look(v, 3.0, 0.5, 0.5)
    canopie.pt.refresh_single_viewer(v)
    canopie.pump(0.1)
    assert 0.95 < times(v) < 1.05 and tabs(canopie)[1] == "1.png"


def test_an_image_is_removed_there_and_comes_back(canopie, tmp_path, answer):  # noqa: F811
    canopie.open(*photos(tmp_path / "p", "1.png", "2.png", "3.png"))
    own = out(canopie, "2.png")
    answer.says = None
    close(canopie, "2.png")
    assert tabs(canopie) == (["1.png", "2.png", "3.png"], "2.png")          # (it asks first)
    answer.says = "keep"
    close(canopie, "2.png")
    assert tabs(canopie) == (["1.png", "3.png"], "3.png")
    press(own.pages.front(), KEY.Key_Z, KEY.ControlModifier)
    canopie.loaded("1.png", "2.png", "3.png")
    assert tabs(canopie) == (["1.png", "2.png", "3.png"], "2.png")
    press(own.pages.front(), KEY.Key_Y, KEY.ControlModifier)
    canopie.pump(0.1)
    assert tabs(canopie)[0] == ["1.png", "3.png"]
    own.close()
    assert names(canopie) == ["1.png", "3.png"]


def test_other_images_are_opened_there(canopie, tmp_path):
    canopie.open(*photos(tmp_path / "p", "1.png", "2.png", "3.png"))
    own = out(canopie, "3.png")
    canopie.open(*photos(tmp_path / "q", "7.png", "8.png"))
    assert tabs(canopie)[0] == ["7.png", "8.png"]
    canopie.pt.reset_data_structures()                        # (what a change of folders begins with)
    canopie.pt.clear_image_grid()
    assert own.pages.count() == 0
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    assert not own.findChildren(ImageViewer)


@pytest.mark.parametrize("kept, then", [(None, ["1.png", "2.png", "3.png"]), ([0, 2], ["1.png", "3.png"]), ([], [])],
                         ids=["cancelled", "two of three", "none"])
def test_images_are_filtered_there(canopie, tmp_path, monkeypatch, kept, then):
    from .. import similarity_dialog
    images = photos(tmp_path / "p", "1.png", "2.png", "3.png")
    canopie.open(*images)
    own = out(canopie, "1.png")

    class Filter:
        """The user's answer to the filter's window."""
        def __init__(self, paths, parent=None):
            assert paths == images and own.pages.count() == 0

        def exec_(self):
            return QtWidgets.QDialog.Rejected if kept is None else QtWidgets.QDialog.Accepted

        def get_selected_paths(self):
            return [images[i] for i in kept]
    monkeypatch.setattr(similarity_dialog, "SimilarityFilterDialog", Filter)
    canopie.pt.filter_similar_images(canopie.win)
    canopie.pump(0.5)
    assert [own.pages.tabText(i) for i in range(own.pages.count())] == then
    if then:
        canopie.loaded(*then)
        assert tabs(canopie) == (then, "1.png")


def test_a_polygon_drawn_there_is_kept(canopie, tmp_path, monkeypatch):
    a, b, c, d = photos(tmp_path / "p", "1.png", "2.png", "3.png", "4.png")
    canopie.open(a, b, c, d, batch=2)
    own = out(canopie, "2.png")
    ring = QtGui.QPolygonF([QtCore.QPointF(x, y) for x, y in RING])
    v = own.pages.front()
    monkeypatch.setattr(QtWidgets.QInputDialog, "getText", staticmethod(lambda *a, **k: ("tree", True)))
    v.polygon_drawn.emit(v.add_polygon_to_scene(ring, ""))
    canopie.pump(0.3)
    kept = {k: {f: r["points"] for f, r in m.items()} for k, m in canopie.pt.all_polygons.items()}
    assert set(kept) == {"tree"} and b in kept["tree"]
    press(own.pages.front(), KEY.Key_D)
    canopie.loaded("3.png", "4.png")
    press(own.pages.front(), KEY.Key_A)
    canopie.loaded("1.png", "2.png")
    own.close()
    assert drawn(canopie, "2.png") == ["tree"]
    assert {k: {f: r["points"] for f, r in m.items()} for k, m in canopie.pt.all_polygons.items()} == kept


def test_a_polygon_begun_in_the_grid_is_finished_there(canopie, tmp_path):
    v, _other = canopie.open(*photos(tmp_path / "p", "1.png", "2.png"))

    def click(*corners):
        r = v._image.sceneBoundingRect()
        for x, y in corners:
            at = v.mapFromScene(QtCore.QPointF(r.x() + x * r.width() / W, r.y() + y * r.height() / H))
            QtTest.QTest.mouseClick(v.viewport(), KEY.LeftButton, pos=at)
    v.start_drawing_with_group_name("tree")
    click(*RING[:2])
    press(v, KEY.Key_F11)
    canopie.pump(0.05)
    assert OW.is_out(canopie.pt)
    click(*RING[2:])
    QtTest.QTest.mouseClick(v.viewport(), KEY.RightButton)    # (closes it)
    canopie.pump(0.1)
    np.testing.assert_allclose(canopie.pt.all_polygons["tree"][v.image_data.filepath]["points"], RING, atol=2)


# ------------------------------------------------------------------------ what goes to one image shows it
def crowns(screen, *of):
    """A polygon on each of these (name, image). What is drawn on the images then."""
    pt = screen.pt
    pt.all_polygons = {}
    for name, path in of:
        pt.all_polygons.setdefault(name, {})[path] = record(name, RING, (W, H), root="1")
    pt._poly_norm_index_invalid = True
    for v in pt._tab_viewers():
        pt.load_polygons(v, v.image_data)
    return {name: drawn(screen, name) for name in screen.viewers()}


def test_a_list_goes_to_the_image_of_its_polygon(canopie, tmp_path):
    a, b = photos(tmp_path / "p", "1.png", "2.png")
    canopie.open(a, b)
    assert crowns(canopie, ("on both", a), ("on both", b), ("on 2", b)) == {
        "1.png": ["on both"], "2.png": ["on 2", "on both"]}
    out(canopie, "1.png")
    pm, got = canopie.pt.polygon_manager, []
    pm._with_group_item("on both", lambda v, it: got.append((v, it.name)))
    assert tabs(canopie)[1] == "1.png" and got == [(canopie.viewers()["1.png"], "on both")]     # (it is on that one)
    key = PM.views_key(canopie.pt)
    assert PM.polygons_in_view(canopie.pt) == {"on both"}
    pm._with_group_item("on 2", lambda v, it: got.append((v, it.name)))
    assert tabs(canopie)[1] == "2.png" and got[1:] == [(canopie.viewers()["2.png"], "on 2")]
    assert PM.polygons_in_view(canopie.pt) == {"on both", "on 2"} and PM.views_key(canopie.pt) != key
    canopie.pt._own_window.close()
    pm._with_group_item("on both", lambda v, it: got.append((v, it.name)))
    assert got[2:] == [(canopie.viewers()["1.png"], "on both")]


def test_a_polygon_picked_in_a_list_is_seen(canopie, tmp_path):
    """The image it is on comes to the front, unless the one in front has it too: by a click on its row, by "Zoom to polygon", and
    by "Show in grid" in the Canopy browser."""
    from ..canopy_finder_dialog import show_in_grid
    a, b = photos(tmp_path / "p", "1.png", "2.png")
    canopie.open(a, b)
    crowns(canopie, ("on both", a), ("on both", b), ("on 1", a), ("on 2", b))
    own, pm = out(canopie, "2.png"), canopie.pt.polygon_manager
    pm.set_polygons(canopie.pt.all_polygons)
    pm.show()
    rows = {pm.list_widget.item(i).text(): pm.list_widget.item(i) for i in range(pm.list_widget.count())}

    def click(name):
        QtTest.QTest.mouseClick(pm.list_widget.viewport(), KEY.LeftButton, pos=pm.list_widget.visualItemRect(rows[name]).center())

    def there():
        v = own.pages.front()
        r, seen = v._image.sceneBoundingRect(), v.mapToScene(v.viewport().rect()).boundingRect()
        return seen.contains(r.x() + 220 / W * r.width(), r.y() + 190 / H * r.height())

    def goes(do, name, then):
        for v in canopie.pt._tab_viewers():
            look(v, 4.0, 0.9, 0.1)
        assert not there()
        do(name)
        return there() and tabs(canopie)[1] == then
    for do in (click, lambda name: pm.zoom_to_groups([name])):
        for name, then in (("on 1", "1.png"), ("on both", "1.png"), ("on 2", "2.png"), ("on both", "2.png")):
            assert goes(do, name, then), name
    assert goes(lambda _name: show_in_grid(canopie.pt, a, RING, {"w": W, "h": H}), "on 1", "1.png")


def test_the_annotator_goes_to_its_image(canopie, tmp_path):
    a, b = photos(tmp_path / "p", "1.png", "2.png")
    canopie.open(a, b)
    assert crowns(canopie, ("tree", a), ("tree", b)) == {"1.png": ["tree"], "2.png": ["tree"]}
    own = out(canopie, "1.png")
    dlg = canopie.pt.show_annotator()
    try:
        dlg.open_polygon("tree", b, navigate=True)
        assert canopie.pump(5, lambda: own.pages.currentIndex() == 1)
        dlg.open_polygon("tree", a, navigate=True)
        assert canopie.pump(5, lambda: own.pages.currentIndex() == 0)
        tabs(canopie)
    finally:
        dlg.close()


def test_the_current_image_is_the_one_in_front(canopie, tmp_path, monkeypatch):
    from .. import random_shapes_dialog as RS
    canopie.open(*photos(tmp_path / "p", "1.png", "2.png", "3.png"))
    asked = []

    class Asked(QtWidgets.QDialog):
        def __init__(self, parent, current_image=None, **k):
            super().__init__(parent)
            asked.append(os.path.basename(current_image))

        def exec_(self):
            return self.Rejected
    monkeypatch.setattr(RS, "RandomShapesDialog", Asked)
    out(canopie, "3.png")
    for _ in range(2):                                        # (from the menu of the main window: no image has the focus)
        QtWidgets.QApplication.setActiveWindow(canopie.win)
        canopie.win.menuBar().setFocus()
        assert not isinstance(QtWidgets.QApplication.focusWidget(), ImageViewer)
        canopie.pt.open_random_shapes_dialog()
        canopie.pt._own_window.close()
    assert asked == ["3.png", "1.png"]


def test_the_crowns_of_the_image_in_front_are_drawn_first(canopie, tmp_path, monkeypatch):
    pt = canopie.pt
    a, b = photos(tmp_path / "p", "1.png", "2.png")
    canopie.open(a, b)
    pt.all_polygons = {f"c{i}": {fp: record(f"c{i}", ring(i), (W, H), root="1") for fp in (a, b)} for i in range(N)}
    pt._poly_norm_index_invalid = True
    monkeypatch.setattr(type(pt), "_CHUNK_DRAW_MIN", 20)
    monkeypatch.setattr(type(pt), "_CHUNK_DRAW_SIZE", 10)
    order, real = [], type(pt).load_polygons

    def load(self, viewer, image_data, *x, **k):
        if k.get("only_groups"):
            order.append(os.path.basename(image_data.filepath))
        return real(self, viewer, image_data, *x, **k)
    monkeypatch.setattr(type(pt), "load_polygons", load)
    own = out(canopie, "2.png")
    middle_ = own.pages.mapToGlobal(own.pages.rect().center())
    monkeypatch.setattr(QtGui.QCursor, "pos", staticmethod(lambda *x: middle_))
    pt.refresh_viewer()
    canopie.loaded("1.png", "2.png")
    assert canopie.pump(10, lambda: all(len(v.polygons) == N for v in pt._tab_viewers()))
    assert sorted(order) == ["1.png"] * 6 + ["2.png"] * 6 and order[order.index("2.png"):][:6] == ["2.png"] * 6
    assert order.index("2.png") <= 1, order                   # (the other may have been asked for first: one slice)


def test_plus_and_minus_are_for_the_image_in_front(canopie, tmp_path):
    pt = canopie.pt
    a, b = photos(tmp_path / "p", "1.png", "2.png")
    canopie.open(a, b)
    crowns(canopie, ("tree", b))
    own = out(canopie, "1.png")
    canopie.viewers()["2.png"].get_all_polygons()[0].setSelected(True)
    own.pages.front().clearFocus()
    pt.resize_selected_polygons(0.1)
    assert pt.all_polygons["tree"][b]["points"] == record("tree", RING)["points"]
    press(own.pages, KEY.Key_S)
    press(own.pages.front(), KEY.Key_Plus)
    assert np.all(np.ptp(pt.all_polygons["tree"][b]["points"], axis=0) > np.ptp(RING, axis=0))


def test_what_is_clicked_on_an_image_shows_it(canopie, tmp_path):
    """A layer placed by hand, and the spots by which viewers are aligned."""
    from ..view_alignment_dialog import ClickSpotsMode
    a, b, layer = (textured(tmp_path / f"{n}.tif", seed=i) for i, n in enumerate(("a", "b", "layer")))
    va, vb = canopie.open(a, b)
    canopie.add(b, layer)
    out(canopie, "a.tif")
    hand = canopie.L.place_by_hand(vb, b, VL.norm(layer))
    assert hand is not None and tabs(canopie)[1] == "b.tif"
    hand.done()
    spots = ClickSpotsMode(va, on_done=print)
    assert tabs(canopie)[1] == "a.tif"
    spots._cleanup()


# ------------------------------------------------------------------------ beside another project, and its windows
def test_two_projects_on_screen(canopie, tmp_path):
    """"Fix" shares the view with a project in the main window, whose viewers are smaller; Z and R are for the one in use."""
    one = canopie.pt
    canopie.open(*photos(tmp_path / "p", "1.png", "2.png"))
    out(canopie, "1.png")
    canopie.win.add_new_tab("Two")
    two = in_main(canopie)
    canopie.open(*photos(tmp_path / "q", "3.png", "4.png"))
    vs = one._tab_viewers() + two._tab_viewers()
    look(one._tab_viewers()[0], 3.0, 0.4, 0.6)
    canopie.pump(0.2)
    show(vs, 3.0, 0.4, 0.6)
    look(two._tab_viewers()[1], 4.0, 0.6, 0.5)
    canopie.pump(0.2)
    show(vs, 4.0, 0.6, 0.5)

    press(one._own_window.pages.front(), KEY.Key_Z)
    assert whole(one) and not whole(two)
    look(one._tab_viewers()[0], 3.0, 0.5, 0.5)
    canopie.pump(0.2)
    press(two._tab_viewers()[0], KEY.Key_Z)
    assert whole(two) and not whole(one)
    one.polygon_manager.show()                                # a window of the first project
    press(one.polygon_manager, KEY.Key_R)
    assert one.rectZoomAct.isChecked() and not two.rectZoomAct.isChecked()
    press(two._tab_viewers()[0], KEY.Key_R)
    assert one.rectZoomAct.isChecked() and two.rectZoomAct.isChecked()

    canopie.win.tab_widget.setCurrentWidget(one)              # its place in the main window
    assert canopie.win.get_current_tab() is one and canopie.win.findChildren(OW.StandIn)[0].isVisible()
    press(canopie.win, KEY.Key_Z)
    assert whole(one)
    one._own_window.close()
    assert [canopie.win.tab_widget.tabText(i) for i in range(2)] == ["Project 1", "Two"]
    assert [canopie.win.tab_widget.widget(i) for i in range(2)] == [one, two]


def test_its_windows_go_with_it(canopie, tmp_path):
    a, b = textured(tmp_path / "a.tif"), textured(tmp_path / "b.tif", seed=2)
    v, = canopie.open(a)
    canopie.add(a, b)
    pm, L = canopie.pt.polygon_manager, canopie.L
    pm.show()
    canopie.pt.open_layers_window(v)
    above = lambda w: w.windowHandle().transientParent()
    assert above(pm) is above(L.window) is canopie.win.windowHandle()
    own = out(canopie, "a.tif")
    assert above(pm) is above(L.window) is own.windowHandle() and pm.isVisible() and L.window.isVisible()
    L.window.close()                                          # (closed there, and opened again in the main window)
    own.close()
    assert above(pm) is canopie.win.windowHandle() and pm.isVisible() and not L.window.isVisible()
    canopie.pt.open_layers_window(v)
    assert above(L.window) is canopie.win.windowHandle()


def test_closing(canopie, tmp_path, monkeypatch):
    says = [QtWidgets.QMessageBox.Cancel, QtWidgets.QMessageBox.No]
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", staticmethod(lambda *a, **k: says.pop(0)))
    canopie.open(*photos(tmp_path / "p", "1.png", "2.png"))
    own, main, pt = out(canopie, "1.png"), canopie.win, canopie.pt
    main.close_current_tab()                                  # the project (it asks first: no, not yet)
    assert OW.is_out(pt) and own.isVisible() and main.tab_widget.count() == 1
    main.close_current_tab()
    assert not OW.is_out(pt) and own.isHidden() and main.tab_widget.count() == 0

    main.add_new_tab("Two")
    in_main(canopie)
    canopie.open(*photos(tmp_path / "q", "3.png"))
    own = out(canopie, "3.png")
    main.showMinimized()
    own.close()                                               # its own window: the main window comes up
    assert names(canopie) == ["3.png"] and not main.isMinimized()
    out(canopie, "3.png")
    main.close()                                              # and CanoPie
    assert own.isHidden() and not main.isVisible() and names(canopie) == ["3.png"]


# ------------------------------------------------------------------------ aligned images
def test_aligned_images_show_the_same_ground_there(canopie, tmp_path):
    a, b, c = photos(tmp_path / "p", "1.png", "2.png", "3.png")
    va, vb = canopie.open(a, b, c, batch=2)
    canopie.pt.apply_view_alignment(a, {p: {"M": [[1, 0, d], [0, 1, 20.0]]} for p, d in ((b, 40.0), (c, -40.0))})
    look(va, 4.0, 0.5, 0.5)
    canopie.pump(0.2)

    def ground():
        """Where each view looks, in pixels of the first image, and how large it is there."""
        moved = {"1.png": (0, 0), "2.png": (40, 20), "3.png": (-40, 20)}
        for name, v in canopie.viewers().items():
            x, y = middle(v)
            yield W * x - moved[name][0], H * y - moved[name][1], times(v)
    there = lambda: np.allclose(list(ground()), [(W / 2, H / 2, 4.0)] * len(canopie.viewers()), atol=(6, 6, 0.1))
    assert there(), list(ground())
    own = out(canopie, "2.png")
    assert there(), list(ground())
    canopie.pt.refresh_viewer()
    canopie.loaded("1.png", "2.png")
    assert there(), list(ground())
    own.showNormal()
    own.resize(600, 500)
    canopie.pump(0.1)
    assert there(), list(ground())
    press(own.pages.front(), KEY.Key_D)                       # a root without the first image
    canopie.loaded("3.png")
    assert there(), list(ground())
    own.close()
    canopie.pump(0.1)
    assert there(), list(ground())
    canopie.pt._jump_to_index(0)
    canopie.loaded("1.png", "2.png")
    assert there(), list(ground())
