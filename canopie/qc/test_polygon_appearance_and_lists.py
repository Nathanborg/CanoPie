"""
Polygon & label appearance, lists that follow viewer clicks, a non-blocking
ML manager.

* Labels: in the default "screen" mode a label is label_px SCREEN pixels at
  every zoom -- also on a COG, whose scene unit is a 1/16 preview pixel. The
  old code set the size in scene units clamped to 14..220, so at high zoom a
  BCI label was hundreds of pixels tall. "zoom" mode keeps the old formula.
* apply_polygon_style reaches the outline pens, the label space reserved in
  the bounding rect and the zoomed-out tiles; the dialog previews live and
  Cancel restores the previous style; it saves to QSettings.
* Configuration menu + the gear next to Lock Polygons open the dialog.
* A press on a polygon in a viewer selects (and scrolls to) its row in the
  open Polygon Manager and ML manager; Ctrl adds to the selection.
* The ML manager opens non-modal (the canvas stays usable), one per tab.
"""
import os

import matplotlib
import numpy as np
import pytest
from PyQt5 import QtCore, QtGui, QtWidgets

from canopie import image_viewer as iv
from canopie.image_viewer import ImageViewer, POLYGON_STYLE, apply_polygon_style

pytestmark = [pytest.mark.viewer, pytest.mark.polygons]


class _RecordingPainter:
    """Stands in for QPainter in draw_item_label: records the font size and
    the scale it is drawn at, to compute the on-screen size."""

    def __init__(self):
        self.scale_stack = [1.0]
        self.drawn = []
        self._font = QtGui.QFont()

    def save(self):
        self.scale_stack.append(self.scale_stack[-1])

    def restore(self):
        self.scale_stack.pop()

    def translate(self, *a):
        pass

    def scale(self, sx, sy):
        self.scale_stack[-1] *= sx

    def setFont(self, f):
        self._font = QtGui.QFont(f)

    def setPen(self, p):
        self._pen = p

    def drawText(self, *a):
        self.drawn.append((self._font.pixelSize(), self.scale_stack[-1], self._pen.color().name()))


class _Item:
    label_text = "guayacan_21294"
    is_rgb = True
    _cached_res_boost = 1.0
    _LABEL_SCALE_THRESHOLD = 0.35
    label_offset = QtCore.QPointF(10, -10)


def _screen_px(view_scale):
    p = _RecordingPainter()
    iv.draw_item_label(_Item(), p, QtCore.QPointF(0, 0), view_scale)
    font_px, painter_scale, _c = p.drawn[-1]
    return font_px * painter_scale * view_scale       # device pixels


@pytest.fixture
def font(qapp):
    """(Qt's "offscreen" screen has none on Windows)"""
    n = QtGui.QFontDatabase.addApplicationFont(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf"))
    yield
    QtGui.QFontDatabase.removeApplicationFont(n)


def _painted(view_scale, at=(20.3, 200.2), as_text=False):
    """A name as it comes on screen at this zoom: (its place and size in pixels, its pixels as blue, green, red, opaque)."""
    img = QtGui.QImage(300, 300, QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(img)
    p.translate(*at)
    if as_text:
        p.translate(6, -4)
        iv._draw_label_text(p, _Item.label_text, QtGui.QColor(POLYGON_STYLE["label_color"]))
    else:
        p.scale(view_scale, view_scale)
        iv.draw_item_label(_Item(), p, QtCore.QPointF(0, 0), view_scale)
    p.end()
    b = img.constBits()
    b.setsize(img.byteCount())
    a = np.frombuffer(b, np.uint8).reshape(300, 300, 4).astype(int)
    y, x = np.nonzero(a[:, :, 3])
    return (x.min(), y.min(), np.ptp(x) + 1, np.ptp(y) + 1), a[a[:, :, 3] > 0]


@pytest.mark.parametrize("zoom", [0.36, 0.5, 8.0, 50.0, 800.0])
def test_screen_labels_keep_their_size_at_any_zoom(font, zoom):
    assert POLYGON_STYLE["label_mode"] == "screen"
    (x, y, w, h), _ink = _painted(zoom)
    assert (x, y, w, h) == _painted(1.0)[0]
    assert 20 <= x <= 30 and 180 <= y < y + h <= 202 and 0.6 * POLYGON_STYLE["label_px"] < h < 1.5 * POLYGON_STYLE["label_px"]


@pytest.mark.parametrize("at", [(20, 200), (20.4, 200.4), (20.6, 200.6), (20.9, 200.1)])
def test_the_picture_of_a_name_lies_where_its_text_would(font, at):
    picture, text = _painted(3.0, at)[0], _painted(3.0, at, as_text=True)[0]
    # (Windows puts letters on whole pixels, as a picture is. Linux puts them between two as well.)
    assert np.abs(np.subtract(picture, text)).max() <= (0 if os.name == "nt" else 1)


def test_a_label_shown_when_zoomed_far_out_stays_in_its_room(font):
    """(Of a polygon that is selected or under the mouse.) It gets smaller, or it would be cut off."""
    assert _painted(0.35 / 2)[0][2] < 0.65 * _painted(1.0)[0][2]


def test_old_labels_grew_with_zoom_and_zoom_mode_still_does():
    apply_polygon_style(dict(POLYGON_STYLE, label_mode="zoom"), save=False)
    assert _screen_px(50.0) >= 14 * 50 * 0.99, "zoom mode must keep the old scene-unit size"


def test_label_colour_and_size_follow_the_style(font):
    apply_polygon_style(dict(POLYGON_STYLE, label_color="#00ff00", label_halo=False), save=False)
    (_x, _y, w, h), ink = _painted(3.0)
    assert (ink[:, 0] == 0).all() and (ink[:, 2] == 0).all() and (ink[:, 1] == ink[:, 3]).all(), "green, and no halo when it is off"
    apply_polygon_style(dict(POLYGON_STYLE, label_px=28), save=False)
    (_x, _y, w2, h2), _ink = _painted(3.0)
    assert w2 == pytest.approx(2 * w, rel=0.08) and h2 == pytest.approx(2 * h, abs=3)
    apply_polygon_style(dict(POLYGON_STYLE, label_halo=True), save=False)
    assert (_painted(3.0)[1][:, 1] < 60).any(), "the dark halo"


@pytest.fixture
def viewer(qapp):
    v = ImageViewer()
    v.resize(300, 300)
    pm = QtGui.QPixmap(400, 400)
    pm.fill(QtCore.Qt.gray)
    v._scene.clear()
    v._image = v._scene.addPixmap(pm)
    v.polygons = []
    for i in range(3):
        x = 50 + 100 * i
        v.add_polygon_to_scene(QtGui.QPolygonF([QtCore.QPointF(x, 50), QtCore.QPointF(x + 40, 50),
                                                QtCore.QPointF(x + 40, 90)]), name=f"g{i}")
    yield v
    v._scene.clear()
    v.deleteLater()


def test_style_reaches_outline_pens_and_label_space(viewer):
    it = viewer.get_all_polygons()[0]
    it._ensure_pens()
    assert it._pen_base.color() == QtGui.QColor(QtCore.Qt.red) or it._pen_base.color() == QtGui.QColor(QtCore.Qt.blue)
    apply_polygon_style(dict(POLYGON_STYLE, outline_color="#00ffff", selected_color="#ffff00",
                             outline_width=3.0), save=False)
    it._ensure_pens()
    assert it._pen_base.color().name() == "#00ffff"
    assert it._pen_highlight.color().name() == "#ffff00"

    it.show_label = True
    it._update_bounding_rect()
    small = it._box()               # (what is painted again when it changes; boundingRect() is for the mouse)
    apply_polygon_style(dict(POLYGON_STYLE, label_px=40), save=False)
    big = it._box()
    assert big.height() > small.height(), "a bigger label must reserve more space (or it is clipped)"


def test_style_reaches_the_zoomed_out_tiles():
    apply_polygon_style(dict(POLYGON_STYLE, outline_color="#123456"), save=False)
    import numpy as np
    tile = iv.PolygonTileItem(QtCore.QRectF(0, 0, 10, 10),
                              [(np.array([[0, 0], [5, 0], [5, 5]], float), None)], is_rgb=True)
    assert tile._default_color.name() == "#123456"


def test_dialog_previews_live_and_cancel_restores(qapp):
    before = dict(POLYGON_STYLE)
    dlg = iv.PolygonAppearanceDialog()
    dlg.label_px.setValue(30)
    assert POLYGON_STYLE["label_px"] == 30, "changes must show live"
    dlg.reject()
    assert POLYGON_STYLE == before, "Cancel must put the previous style back"


def test_saved_style_round_trips_through_qsettings(qapp, monkeypatch):
    store = ("CanoPieQC", "polygon_style_test")
    monkeypatch.setattr(iv, "_POLYGON_STYLE_SETTINGS", store)
    QtCore.QSettings(*store).clear()
    try:
        apply_polygon_style(dict(POLYGON_STYLE, label_px=19, outline_width=2.5), save=True)
        apply_polygon_style(dict(iv.POLYGON_STYLE_DEFAULTS), save=False)
        st = iv.load_polygon_style()
        assert st["label_px"] == 19 and st["outline_width"] == 2.5
    finally:
        QtCore.QSettings(*store).clear()


# --------------------------------------------------------- entry points

def test_configuration_menu_and_manager_gear_open_the_dialog(qapp, monkeypatch):
    from canopie.main_window import MainWindow
    opened = []
    monkeypatch.setattr(iv.PolygonAppearanceDialog, "exec_", lambda self: opened.append(self) or 0)
    win = MainWindow()
    try:
        menus = {a.text(): a.menu() for a in win.menuBar().actions()}
        assert "Configuration" in menus, "no Configuration menu"
        texts = [a.text() for a in menus["Configuration"].actions()]
        assert any("Appearance" in t for t in texts)
        win.polygonAppearanceAct.trigger()
        pt = win.get_current_tab() or None
        if pt is None:
            win.add_new_tab("t")
            pt = win.get_current_tab()
        pm = pt.polygon_manager
        assert pm.appearance_button.parent() is not None
        idx = pm.top_controls_layout.indexOf(pm.appearance_button)
        assert idx == pm.top_controls_layout.indexOf(pm.lock_polys_checkbox) + 1, "the gear sits beside Lock Polygons"
        pm.appearance_button.click()
        assert len(opened) == 2
    finally:
        win.close()
        win.deleteLater()


# ----------------------------------------------- lists follow viewer clicks

@pytest.fixture()
def project_tab(qapp, fixtures_ready, tmp_path):
    from .project_builder import build_project_tab
    pt = build_project_tab(str(tmp_path))
    yield pt
    for attr in ("ml_manager",):
        w = getattr(pt, attr, None)
        if w is not None:
            w.close()
            w.deleteLater()
    pt.polygon_manager.hide()


def _first_group_and_fp(pt):
    for g, fm in pt.all_polygons.items():
        for fp in fm:
            return g, fp


def test_a_viewer_click_selects_the_row_in_both_managers(project_tab, qapp, monkeypatch):
    pt = project_tab
    pt.show_polygon_manager()
    mlm = pt.show_machine_learning_manager()
    g, fp = _first_group_and_fp(pt)
    other = next(x for x in pt.all_polygons if x != g)
    v = ImageViewer()
    v.image_data = type("D", (), {"filepath": fp, "image": None})()
    v._scene.clear()
    v._image = v._scene.addPixmap(QtGui.QPixmap(64, 64))
    v.polygons = []
    pt._wire_viewer_for_inspection(v)
    v.add_polygon_to_scene(QtGui.QPolygonF([QtCore.QPointF(2, 2), QtCore.QPointF(12, 2),
                                            QtCore.QPointF(12, 12)]), name=g)
    item = v.get_all_polygons()[0]

    zoomed = []
    monkeypatch.setattr(type(pt.polygon_manager), "zoom_to_groups", lambda self, gs: zoomed.append(gs))
    pt.polygon_manager.highlight_group(other)              # some other row selected first
    iv._notify_polygon_click(item)
    assert pt.polygon_manager.get_selected_polygon_groups() == [g], "the Polygon Manager row did not follow"
    assert pt.polygon_manager.list_widget.currentItem().data(QtCore.Qt.UserRole) == g
    assert mlm.get_selected_groups() == [g], "the ML manager row did not follow"
    assert zoomed == [], "highlighting a row must not re-zoom the viewers"

    monkeypatch.setattr(QtWidgets.QApplication, "keyboardModifiers",
                        staticmethod(lambda: QtCore.Qt.ControlModifier))
    pt.polygon_manager.highlight_group(other, additive=True)
    assert set(pt.polygon_manager.get_selected_polygon_groups()) == {g, other}
    v.deleteLater()


def test_ml_manager_no_longer_blocks_the_main_window(project_tab, qapp):
    pt = project_tab
    mlm = pt.show_machine_learning_manager()
    qapp.processEvents()
    assert mlm.isVisible() and not mlm.isModal()
    assert QtWidgets.QApplication.activeModalWidget() is None, "the ML manager is modal: the canvas is blocked"
    assert pt.show_machine_learning_manager() is mlm, "a second open must raise the same window"

    pt.all_polygons["__new_group__"] = {}
    mlm.refresh_polygon_groups()
    assert "__new_group__" in [mlm.list_widget.item(i).text() for i in range(mlm.list_widget.count())]
    pt.all_polygons.pop("__new_group__")


# ------------------------------------- list click / arrows move the viewer

def _wired_viewer(pt, fp, groups):
    """A shown viewer with one polygon per group, far apart, labels ON, in
    pt.viewer_widgets (what the list handlers walk)."""
    v = ImageViewer()
    v.resize(300, 300)
    v.image_data = type("D", (), {"filepath": fp, "image": None, "ax_config": {},
                                  "raw_shape": (2000, 2000, 3)})()
    pm = QtGui.QPixmap(2000, 2000)
    pm.fill(QtCore.Qt.gray)
    v._scene.clear()
    v._image = v._scene.addPixmap(pm)
    v._scene.setSceneRect(0, 0, 2000, 2000)
    v._cached_pixmap_size = (2000, 2000)
    v.polygons = []
    centres = {}
    for i, g in enumerate(groups):
        x, y = 300 + 1200 * i, 300 + 1200 * i
        pts = [(x, y), (x + 60, y), (x + 60, y + 60), (x, y + 60)]
        pt.all_polygons[g] = {fp: {"name": g, "type": "polygon", "coord_space": "image",
                                   "image_ref_size": {"w": 2000, "h": 2000}, "points": pts}}
        v.add_polygon_to_scene(QtGui.QPolygonF([QtCore.QPointF(a, b) for a, b in pts]), name=g)
        centres[g] = QtCore.QPointF(x + 30, y + 30)
    pt._poly_norm_index_invalid = True
    v.set_labels_visible(True)                       # the label space is what threw centerOn off
    v.show()
    v.resetTransform()
    v.scale(2.0, 2.0)
    return v, centres


def _view_centre(v):
    return v.mapToScene(v.viewport().rect().center())


@pytest.fixture()
def two_crowns(project_tab, qapp):
    pt = project_tab
    # the project's deferred image-group load rebuilds viewer_widgets; let it
    # run now, or it replaces the test's viewer mid-test
    import time
    t0 = time.time()
    while time.time() - t0 < 1.0:
        qapp.processEvents()
        time.sleep(0.01)
    _g, fp = _first_group_and_fp(pt)
    groups = ["__crown_a__", "__crown_b__"]
    v, centres = _wired_viewer(pt, fp, groups)
    saved = pt.viewer_widgets
    pt.viewer_widgets = [{"viewer": v, "image_data": v.image_data}]
    qapp.processEvents()
    try:
        yield pt, v, centres, groups
    finally:
        pt.viewer_widgets = saved
        for g in groups:
            pt.all_polygons.pop(g, None)
        v.hide()
        v.deleteLater()


def test_one_click_in_the_polygon_manager_centres_the_polygon_at_the_same_zoom(two_crowns, qapp):
    from PyQt5.QtTest import QTest
    pt, v, centres, (a, b) = two_crowns
    pm = pt.polygon_manager
    pm.set_polygons(pt.all_polygons)
    pt.show_polygon_manager()
    lw = pm.list_widget
    row = next(lw.item(i) for i in range(lw.count()) if lw.item(i).data(QtCore.Qt.UserRole) == b)
    zoom0 = v.transform().m11()
    QTest.mouseClick(lw.viewport(), QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, lw.visualItemRect(row).center())
    qapp.processEvents()
    c = _view_centre(v)
    assert abs(c.x() - centres[b].x()) < 3 and abs(c.y() - centres[b].y()) < 3, (
        f"one click left the view at ({c.x():.0f}, {c.y():.0f}), the polygon is at "
        f"({centres[b].x():.0f}, {centres[b].y():.0f})")
    assert v.transform().m11() == pytest.approx(zoom0), "a list click must keep the zoom"


def test_arrow_down_in_the_polygon_manager_moves_to_the_next_polygon(two_crowns, qapp):
    from PyQt5.QtTest import QTest
    pt, v, centres, (a, b) = two_crowns
    pm = pt.polygon_manager
    pm.set_polygons(pt.all_polygons)
    pt.show_polygon_manager()
    lw = pm.list_widget
    rows = {lw.item(i).data(QtCore.Qt.UserRole): i for i in range(lw.count())}
    assert rows[b] == rows[a] + 1, "precondition: b follows a in the list"
    QTest.mouseClick(lw.viewport(), QtCore.Qt.LeftButton, QtCore.Qt.NoModifier,
                     lw.visualItemRect(lw.item(rows[a])).center())
    qapp.processEvents()
    QTest.keyClick(lw, QtCore.Qt.Key_Down)
    qapp.processEvents()
    c = _view_centre(v)
    assert abs(c.x() - centres[b].x()) < 3 and abs(c.y() - centres[b].y()) < 3, "Down did not move to the next polygon"
    assert pm.get_selected_polygon_groups() == [b]


# ------------------- the list the other windows share (polygon_list.PolygonList)

def _ml_list(pt):
    mlm = pt.show_machine_learning_manager()
    mlm.refresh_polygon_groups()
    return mlm.polygons


def _annotate_list(pt):
    return pt.show_crown_annotator().crowns


@pytest.fixture(params=[_ml_list, _annotate_list], ids=["ML manager", "Annotate crowns"])
def crown_list(request, two_crowns, own_settings, monkeypatch):
    """The list of a window, with the two crowns and the project's others. The user's saved choices are left alone."""
    import canopie.polygon_manager as PM
    saved = {"on": False}
    monkeypatch.setattr(PM, "list_in_view_only_setting", lambda: saved["on"])
    monkeypatch.setattr(PM, "set_list_in_view_only_setting", lambda on: saved.update(on=bool(on)))
    pt = two_crowns[0]
    pt.polygon_manager.set_polygons(pt.all_polygons)
    pt.polygon_manager.cb_list_in_view.setChecked(False)
    yield request.param(pt), saved
    dlg = getattr(pt, "_crown_annotate_dialog", None)
    if dlg is not None:
        dlg.close()


def _mouse(lst, name, modifier=QtCore.Qt.NoModifier, double=False):
    from PyQt5.QtTest import QTest
    lw, it = lst.list_widget, lst.item(name)
    lw.scrollToItem(it)
    pos = lw.visualItemRect(it).center()
    QTest.mouseClick(lw.viewport(), QtCore.Qt.LeftButton, modifier, pos)
    if double:
        QTest.mouseDClick(lw.viewport(), QtCore.Qt.LeftButton, modifier, pos)
    QtWidgets.QApplication.processEvents()


def test_a_list_works_as_the_polygon_manager_does(crown_list, two_crowns, qapp, monkeypatch):
    """A click selects the polygon in the viewers and goes to it at the same
    zoom; Ctrl adds a row, a plain click drops the others; Up / Down is a
    click; a double-click zooms onto the polygon; a right-click opens the
    Polygon Manager's own menu, for the rows selected."""
    from PyQt5.QtTest import QTest
    lst, _saved = crown_list
    pt, v, centres, (a, b) = two_crowns

    def there(g):
        c = _view_centre(v)
        return abs(c.x() - centres[g].x()) < 3 and abs(c.y() - centres[g].y()) < 3

    def in_viewer():
        return sorted(it.name for it in v.get_all_polygons() if it.isSelected())
    told = []
    lst.selection_changed.connect(lambda: told.append(lst.selected()))
    zoom = v.transform().m11()
    _mouse(lst, a)
    assert there(a) and in_viewer() == [a] and lst.selected() == [a] and told[-1] == [a]
    _mouse(lst, b, QtCore.Qt.ControlModifier)
    assert there(b) and in_viewer() == [a, b] and lst.selected() == [a, b] and told[-1] == [a, b]
    assert f"{lst.list_widget.count():,}" in lst.count.text() and "2 selected" in lst.count.text()
    # the menu: the same as the Polygon Manager's, for both rows; for a row not selected, that one alone
    asked = []
    monkeypatch.setattr(QtWidgets.QMenu, "exec_", lambda menu, *_a: asked.append([x.text() for x in menu.actions()]))
    lst.list_widget.customContextMenuRequested.emit(lst.list_widget.visualItemRect(lst.item(b)).center())
    pm = pt.polygon_manager
    pm.highlight_group(a)
    pm.highlight_group(b, additive=True)
    pm.show_context_menu(pm.list_widget.visualItemRect(pm.list_widget.currentItem()).center())
    assert asked[0] == asked[1] and "Copy (2 selected)" in asked[0]
    _mouse(lst, a)
    assert there(a) and in_viewer() == [a] and lst.selected() == [a]
    lst.list_widget.customContextMenuRequested.emit(lst.list_widget.visualItemRect(lst.item(b)).center())
    assert "Copy" in asked[2] and lst.selected() == [a]
    # the keyboard
    QTest.keyClick(lst.list_widget, QtCore.Qt.Key_Down)
    qapp.processEvents()
    assert there(b) and in_viewer() == [b] and lst.selected() == [b]
    assert v.transform().m11() == pytest.approx(zoom), "a click or an arrow key must keep the zoom"
    # a double-click (the stand-in picture is not the size of the file it is of)
    v.scale(0.5, 0.5)
    zoom = v.transform().m11()
    monkeypatch.setattr(pt, "polygon_basis_hw", lambda *_a, **_k: (2000, 2000))
    _mouse(lst, a, double=True)
    assert there(a) and in_viewer() == [a] and v.transform().m11() > 1.5 * zoom


@pytest.fixture(params=["Polygon Manager", "ML manager", "Annotate crowns", "Find canopy"])
def any_list(request, two_crowns, own_settings, monkeypatch):
    """Every list of polygons, open: (its QListWidget, the rows it works on, picked()) -- picked() lets it carry a click to
    the viewers and returns what they have selected."""
    import canopie.polygon_manager as PM
    monkeypatch.setattr(PM, "list_in_view_only_setting", lambda: False)
    monkeypatch.setattr(PM, "set_list_in_view_only_setting", lambda _on: None)
    pt, v = two_crowns[:2]
    pm = pt.polygon_manager
    pm.set_polygons(pt.all_polygons)
    pm.cb_list_in_view.setChecked(False)
    dlg = lst = None
    if request.param == "Polygon Manager":
        pt.show_polygon_manager()
        lw, rows = pm.list_widget, pm.get_selected_polygon_groups
    else:
        if request.param == "Find canopy":
            from canopie.canopy_finder_dialog import CanopyFinderDialog
            dlg = CanopyFinderDialog(pt, two_crowns[3][0], v.image_data.filepath)
            pt._canopy_finder_dialog = dlg
            dlg.show()
            lst = dlg.crowns
        else:
            lst = {"ML manager": _ml_list, "Annotate crowns": _annotate_list}[request.param](pt)
        lw, rows = lst.list_widget, lst.selected
    QtWidgets.QApplication.processEvents()

    def picked():
        QtWidgets.QApplication.processEvents()
        if dlg is not None and dlg._crown_timer.isActive():     # (Find canopy waits for the row an arrow key stops on)
            dlg._crown_timer.stop()
            dlg._show_pending_crown()
        return sorted(it.name for it in v.get_all_polygons() if it.isSelected())
    yield lw, rows, picked
    if dlg is not None:
        dlg.close()
        dlg.deleteLater()
        pt._canopy_finder_dialog = None
    dlg = getattr(pt, "_crown_annotate_dialog", None)
    if dlg is not None:
        dlg.close()


def _row(lw, name):
    return next(lw.item(i) for i in range(lw.count()) if lw.item(i).data(QtCore.Qt.UserRole) == name)


def test_the_viewers_select_what_the_list_has_selected(any_list, two_crowns, qapp):
    """Ctrl + click on a selected row took it out of the list only: on the image the polygon stayed selected, and Delete
    there deleted it too. Rows taken with Shift, or with the mouse drawn over them, did not all reach the image."""
    from PyQt5.QtTest import QTest
    lw, worked_on, picked = any_list
    pt, v, centres, (a, b) = two_crowns
    CTRL, SHIFT, NO = QtCore.Qt.ControlModifier, QtCore.Qt.ShiftModifier, QtCore.Qt.NoModifier

    def rows():
        return sorted(worked_on())

    def at(name):
        lw.scrollToItem(_row(lw, name))
        return lw.visualItemRect(_row(lw, name)).center()

    def click(name, mods=NO):
        QTest.mouseClick(lw.viewport(), QtCore.Qt.LeftButton, mods, at(name))
        return picked()
    assert lw.row(_row(lw, b)) == lw.row(_row(lw, a)) + 1, "precondition: b follows a in the list"
    try:
        assert click(a) == rows() == [a]
        assert click(b, CTRL) == rows() == [a, b]
        v.centerOn(centres[a])
        qapp.processEvents()
        here = _view_centre(v)
        assert click(b, CTRL) == rows() == [a], "a row taken out must be taken out on the image"
        assert _view_centre(v) == here, "the view went to the polygon that was taken out"
        assert click(b) == rows() == [b]
        assert click(a, SHIFT) == rows() == [a, b], "a range"
        assert click(a) == rows() == [a]
        # the keyboard: a range that grows and shrinks again
        QTest.keyClick(lw, QtCore.Qt.Key_Down, SHIFT)
        assert picked() == rows() == [a, b]
        QTest.keyClick(lw, QtCore.Qt.Key_Up, SHIFT)
        assert picked() == rows() == [a]
        # the mouse drawn over two rows: no click, but they are selected
        QTest.mousePress(lw.viewport(), QtCore.Qt.LeftButton, NO, at(a))
        for name in (a, b):
            QtWidgets.QApplication.sendEvent(lw.viewport(), QtGui.QMouseEvent(
                QtCore.QEvent.MouseMove, QtCore.QPointF(at(name)), QtCore.QPointF(lw.viewport().mapToGlobal(at(name))),
                QtCore.Qt.NoButton, QtCore.Qt.LeftButton, NO))
        QTest.mouseRelease(lw.viewport(), QtCore.Qt.LeftButton, NO, at(b))
        assert picked() == rows() == [a, b]
    finally:
        QTest.mouseClick(lw.viewport(), QtCore.Qt.LeftButton, NO, at(a))     # (the keys held are forgotten)
        picked()


def test_coming_to_a_window_does_not_move_the_viewers(any_list, two_crowns, qapp):
    """A list just filled, with every row selected as it opens, that gets the focus takes its first row as the current one
    (Qt does), and the image went to that polygon."""
    lw, _rows, picked = any_list
    _pt, v, centres, (a, b) = two_crowns
    blocker = QtCore.QSignalBlocker(lw)
    lw.clear()
    for name in (a, b):
        it = QtWidgets.QListWidgetItem(name)
        it.setData(QtCore.Qt.UserRole, name)
        lw.addItem(it)
        it.setSelected(True)
    del blocker
    v.centerOn(centres[b])
    qapp.processEvents()
    here, selected = _view_centre(v), picked()
    QtWidgets.QApplication.sendEvent(lw, QtGui.QFocusEvent(QtCore.QEvent.FocusIn, QtCore.Qt.ActiveWindowFocusReason))
    assert lw.currentItem() is lw.item(0), "precondition"
    assert picked() == selected and _view_centre(v) == here


def test_a_list_follows_the_project_and_keeps_its_rows(crown_list, two_crowns, qapp):
    """tree2 before tree10; the rows selected stay selected when polygons come
    and go, also those the search hides -- which are not worked on meanwhile."""
    lst, _saved = crown_list
    pt, v, _c, (a, b) = two_crowns
    fp = v.image_data.filepath
    for g in ("tree10", "tree2", "tree1"):
        pt.all_polygons[g] = {fp: dict(pt.all_polygons[a][fp], name=g)}
    try:
        pt.update_polygon_manager()
        assert [n for n in lst.names() if n.startswith("tree")] == ["tree1", "tree2", "tree10"]
        lst.select(["tree2", "tree10"])
        lst.search.setText("TREE1")
        assert lst.selected() == ["tree10"]
        assert [n for n in lst.names() if not lst.item(n).isHidden()] == ["tree1", "tree10"]
        assert lst.count.text().startswith("2 of ") and "1 selected" in lst.count.text()
        rows = lst.item("tree1")
        pt.update_polygon_manager()
        assert lst.item("tree1") is rows, "the same polygons: the rows were made again"
        pt.all_polygons["tree3"] = {fp: dict(pt.all_polygons[a][fp], name="tree3")}
        pt.all_polygons.pop("tree10")
        pt.update_polygon_manager()
        assert lst.selected() == []
        lst.search.clear()
        assert lst.selected() == ["tree2"] and lst.item("tree10") is None and lst.item("tree3") is not None
        # a polygon the search hides is left hidden when it is clicked in a viewer
        lst.search.setText("tree1")
        assert lst.highlight("tree2") is None and lst.highlight("no such polygon") is None
        assert lst.highlight("tree1") is lst.item("tree1") and lst.selected() == ["tree1"]
    finally:
        lst.search.clear()
        for g in ("tree1", "tree2", "tree3", "tree10"):
            pt.all_polygons.pop(g, None)
        pt.update_polygon_manager()


def test_only_in_view_is_one_choice_for_every_list(crown_list, two_crowns, qapp):
    """Ticked in one list, in the Polygon Manager or in the Configuration menu:
    ticked in all, and kept. The rows off screen are not listed, nor worked on;
    one clicked in a viewer is listed at once."""
    from types import SimpleNamespace
    from canopie.main_window import MainWindow
    lst, saved = crown_list
    pt, v, centres, (a, b) = two_crowns
    pm = pt.polygon_manager

    def listed():
        return {n for n in lst.names() if not lst.item(n).isHidden()}

    def look(g):
        v.centerOn(centres[g])
        qapp.processEvents()
        lst._watch_views()
    look(a)
    assert a in listed() and b in listed() and lst.item(a).font().bold() and not lst.item(b).font().bold()
    lst.select([a, b])
    lst.cb_in_view.setChecked(True)
    assert saved["on"] and pm.cb_list_in_view.isChecked()
    assert listed() == {a} and lst.selected() == [a]
    look(b)
    assert listed() == {b} and lst.selected() == [b]
    lst.always = {a}                        # a crown the window was opened for
    look(b)
    lst._show_rows()
    assert listed() == {a, b}
    lst.always = set()
    lst._show_rows()
    assert listed() == {b}
    assert lst.highlight(a) is not None and a in listed() and lst.selected() == [a]
    pm.cb_list_in_view.setChecked(False)
    assert not saved["on"] and not lst.cb_in_view.isChecked() and listed() == set(lst.names())
    tabs = SimpleNamespace(count=lambda: 1, widget=lambda i: pt)
    MainWindow.set_list_in_view_only(SimpleNamespace(tab_widget=tabs), True)
    assert saved["on"] and lst.cb_in_view.isChecked() and pm.cb_list_in_view.isChecked()
    lst.cb_in_view.setChecked(False)
    assert not saved["on"] and not pm.cb_list_in_view.isChecked()


def test_only_in_view_follows_a_filter_and_an_edit(crown_list, two_crowns, qapp):
    """The rows were those in view when the viewers last MOVED: polygons a filter had hidden did not come back with "Clear
    Filters", also not after a pan, and a polygon drawn or given another place was looked for at the old one."""
    lst, _saved = crown_list
    pt, v, centres, (a, b) = two_crowns
    pm, fp = pt.polygon_manager, v.image_data.filepath
    v.resetTransform()
    v.scale(.1, .1)                         # the whole image

    def listed():
        qapp.processEvents()
        lst._watch_views()                  # (the timer)
        return {n for n in lst.names() if not lst.item(n).isHidden()}
    lst.cb_in_view.setChecked(True)
    try:
        assert listed() == {a, b}
        pm._on_filter_finished({(g, k): {"visible": g != b, "color": None}
                                for g, images in pt.all_polygons.items() for k in images}, {}, [])
        assert listed() == {a}
        pm._clear_filters()
        assert listed() == {a, b}
        # an outline that is elsewhere now
        v.resetTransform()
        v.scale(2.0, 2.0)
        v.centerOn(centres[a])
        assert listed() == {a}
        x, y = centres[a].x(), centres[a].y()
        pt._outline_changed(b, fp, b, [QtCore.QPointF(x + i, y + j) for i, j in ((9, 9), (40, 9), (40, 40))])
        assert listed() == {a, b}
        # a new polygon
        pt.all_polygons["__crown_c__"] = {fp: dict(pt.all_polygons[a][fp], name="__crown_c__")}
        v.add_polygon_to_scene(QtGui.QPolygonF([QtCore.QPointF(x + i, y + j) for i, j in ((0, 0), (20, 0), (20, 20))]),
                               name="__crown_c__")
        pt.update_polygon_manager()
        assert listed() == {a, b, "__crown_c__"}
    finally:
        pt.all_polygons.pop("__crown_c__", None)
        lst.cb_in_view.setChecked(False)
        pt.update_polygon_manager()
