"""
QC tests: "Edit size" of a polygon in a viewer, the + / - keys, selecting several on the image (Ctrl), and "Delete all
selected".

WHAT THIS PINS. + and - used to change the SHAPE of a polygon: they added or took off a margin of the same width all
round (shapely's buffer), so a crown grew round and lost its bays. A resize must only scale: the same vertices, the same
angles and proportions, about the same middle -- in the stored record (full-raster pixels) and on screen, whatever the
image is: 8 or 16 bit, tiled, many bands, cropped by its .ax, one band, png, jpeg, shown as a reduced preview (a COG), a
georeferenced TIFF.
"""
import time
from collections import defaultdict

import numpy as np
import pytest
from PyQt5 import QtCore, QtGui, QtWidgets

from .fixtures_manifest import FIXTURES
from .generate_fixtures import fixture_image_path
from .test_canopy_finder import geo_project, scene  # noqa: F401  (fixtures)

pytestmark = [pytest.mark.polygons, pytest.mark.viewer]

A, B, DOT = "size_crown_a", "size_crown_b", "size_point"
#: a crown with a bay: scaled it stays this, buffered it does not (in a 0..1 box)
BAY = np.array([(0, 0), (1, .1), (.95, .4), (.45, .5), (.9, .62), (1, 1), (.2, .9), (.05, .5)], float)


def _shape(pts):
    """An outline without its place and its size."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    mid = (pts.min(axis=0) + pts.max(axis=0)) / 2.0
    return (pts - mid) / np.ptp(pts, axis=0).max()


def _span(pts):
    return float(np.ptp(np.asarray(pts, float).reshape(-1, 2), axis=0).max())


def _middle(pts):
    pts = np.asarray(pts, float).reshape(-1, 2)
    return (pts.min(axis=0) + pts.max(axis=0)) / 2.0


def _on_screen(item):
    poly = item.mapToScene(item.polygon)
    return np.array([(p.x(), p.y()) for p in poly])


def _outline(W, H, x, y, side):
    """BAY in a box of ``side`` of the image's width, its top left corner at (x, y) of its size."""
    return [(float(px), float(py)) for px, py in BAY * (side * W, side * H) + (x * W, y * H)]


def _viewer_of(pt, make_viewer, monkeypatch, name, outlines, point=None):
    """A viewer with the fixture image ``name`` and these outlines in it: (viewer, image path, {name: item})."""
    for attr in ("_poly_idle_timer", "_autosave_timer", "_poly_resize_save_timer"):
        t = getattr(pt, attr, None)
        if t is not None:
            t.stop()
    if hasattr(pt, "_cancel_all_scheduled_poly_loads"):
        pt._cancel_all_scheduled_poly_loads()
    t0 = time.monotonic()
    while not pt.viewer_widgets and time.monotonic() - t0 < 3:
        QtWidgets.QApplication.processEvents()      # (the project is still showing its own first root)
    for attr in ("_imgdata_cache", "_pixmap_cache", "_export_image_cache"):
        c = getattr(pt, attr, None)
        if isinstance(c, dict):
            c.clear()
    fp = fixture_image_path(name)
    imgd = pt._imagedata_or_fallback(fp)
    v = make_viewer()
    v.resize(700, 700)
    v.show()
    v.image_data = imgd
    v.set_image(pt.convert_cv_to_pixmap(imgd.image))
    monkeypatch.setattr(v, "_find_project_owner", lambda: pt)
    monkeypatch.setattr(pt, "viewer_widgets", [{"viewer": v, "image_data": imgd}])
    H, W = pt.polygon_basis_hw(v)
    for g, (x, y, side) in outlines.items():
        pt.all_polygons[g] = {fp: {"name": g, "type": "polygon", "coord_space": "image", "root": "",
                                   "image_ref_size": {"w": W, "h": H}, "points": _outline(W, H, x, y, side),
                                   "properties": {"species": "oleifera"}}}
    if point is not None:
        pt.all_polygons[DOT] = {fp: {"name": DOT, "type": "point", "coord_space": "image", "root": "",
                                     "image_ref_size": {"w": W, "h": H}, "points": [(point[0] * W, point[1] * H)]}}
    for g in list(pt.all_polygons):
        pt._save_specific_polygon_file(g, fp)       # (the undo of a deletion reads the file)
    pt._poly_norm_index_invalid = True
    pt.load_polygons(v, imgd)
    v.fitInView(v._image, QtCore.Qt.KeepAspectRatio)
    QtWidgets.QApplication.processEvents()
    monkeypatch.setattr(pt, "viewer_widgets", [{"viewer": v, "image_data": imgd}])
    return v, fp, {i.name: i for i in v.scene().items() if getattr(i, "name", None) in (A, B, DOT)}


@pytest.fixture()
def plain(synthetic_project, viewer_factory, monkeypatch):
    """make(fixture name, outlines, point) -> (ProjectTab, viewer, path, items). The project is cleaned afterwards."""
    pt = synthetic_project
    monkeypatch.setattr(pt, "all_polygons", defaultdict(dict))       # not the sample images' own polygons

    def make(name="rgb_8bit_untiled", outlines=None, point=None):
        return (pt,) + _viewer_of(pt, viewer_factory, monkeypatch, name, outlines or {A: (.3, .3, .3)}, point)
    try:
        yield make
    finally:
        pt.undo_stack.clear()
        pt._poly_norm_index_invalid = True


# ---------------- the mouse and the keys, as Qt sends them ----------------
def _mouse(v, kind, pos, button=QtCore.Qt.LeftButton, mods=QtCore.Qt.NoModifier):
    held = QtCore.Qt.NoButton if kind == QtCore.QEvent.MouseButtonRelease else button
    pos = QtCore.QPointF(pos)
    ev = QtGui.QMouseEvent(kind, pos, QtCore.QPointF(v.viewport().mapToGlobal(pos.toPoint())),
                           QtCore.Qt.NoButton if kind == QtCore.QEvent.MouseMove else button, held, mods)
    QtWidgets.QApplication.sendEvent(v.viewport(), ev)


def _drag(v, a, b, release=True, press=QtCore.QEvent.MouseButtonPress, mods=QtCore.Qt.NoModifier):
    a, b = QtCore.QPointF(a), QtCore.QPointF(b)
    _mouse(v, press, a, mods=mods)
    for k in (0.3, 0.7, 1.0):
        _mouse(v, QtCore.QEvent.MouseMove, a + (b - a) * k, mods=mods)
    if release:
        _mouse(v, QtCore.QEvent.MouseButtonRelease, b, mods=mods)


def _click(v, pos, mods=QtCore.Qt.NoModifier):
    _mouse(v, QtCore.QEvent.MouseButtonPress, pos, mods=mods)
    _mouse(v, QtCore.QEvent.MouseButtonRelease, pos, mods=mods)


def _key(v, key, text=""):
    QtWidgets.QApplication.sendEvent(v, QtGui.QKeyEvent(QtCore.QEvent.KeyPress, key, QtCore.Qt.NoModifier, text))


def _corner(v, i=2):
    """Where handle ``i`` is in the window (2: bottom right), and the middle of the box."""
    e = v._size_editor
    return QtCore.QPointF(v.mapFromScene(e._corners()[i])), QtCore.QPointF(v.mapFromScene(e._rect().center()))


def _drag_to(v, times, i=2, **kw):
    """Drag a handle to ``times`` its distance from the middle."""
    c, mid = _corner(v, i)
    _drag(v, c, mid + (c - mid) * times, **kw)


# ---------------- the shape stays, on every kind of image ----------------
@pytest.mark.parametrize("name", [f["name"] for f in FIXTURES])
@pytest.mark.parametrize("how", ["keys", "drag"])
def test_a_resize_keeps_the_shape_on_every_kind_of_image(plain, name, how):
    pt, v, fp, items = plain(name)
    before = np.array(pt.all_polygons[A][fp]["points"], float)
    drawn = _on_screen(items[A])
    if how == "keys":
        items[A].setSelected(True)
        _key(v, QtCore.Qt.Key_Plus, "+")
        want = 1.05
    else:
        assert v.start_size_editing(items[A])
        _drag_to(v, 1.4)
        want = 1.4
    after = np.array(pt.all_polygons[A][fp]["points"], float)
    assert after.shape == before.shape, "a resize must not add or take vertices"
    assert _span(after) / _span(before) == pytest.approx(want, rel=0.04)
    assert np.abs(_shape(after) - _shape(before)).max() < 1e-6, "the shape changed"
    assert np.abs(_middle(after) - _middle(before)).max() < 1e-6, "it moved"
    now = _on_screen(items[A])
    assert np.abs(_shape(now) - _shape(drawn)).max() < 1e-4, "the shape changed on screen"
    assert _span(now) / _span(drawn) == pytest.approx(_span(after) / _span(before), rel=1e-3)
    # what is drawn is what is stored: loading the image again draws the same outline
    pt.load_polygons(v, v.image_data)
    v.clear_polygons()
    pt.load_polygons(v, v.image_data)
    again = next(i for i in v.scene().items() if getattr(i, "name", None) == A)
    assert np.abs(_on_screen(again) - now).max() < 0.02


def test_a_resize_keeps_the_shape_on_a_reduced_preview(plain, force_preview_decimation):
    """A COG on screen is a reduced copy: the record keeps full-raster pixels."""
    pt, v, fp, items = plain("hyperspectral_200band")
    H, W = pt.polygon_basis_hw(v)
    assert v.image_data.image.shape[0] < H, "precondition: a reduced preview"
    before = np.array(pt.all_polygons[A][fp]["points"], float)
    v.start_size_editing(items[A])
    _drag_to(v, 1.5)
    after = np.array(pt.all_polygons[A][fp]["points"], float)
    assert _span(after) / _span(before) == pytest.approx(1.5, rel=0.04)
    assert np.abs(_shape(after) - _shape(before)).max() < 1e-6
    k = v._image.pixmap().width() / float(W)
    assert np.abs(_on_screen(items[A]) - after * k).max() < 0.01, "drawn elsewhere than stored"


def test_a_resize_on_a_georeferenced_tiff_keeps_shape_and_ground(geo_project, qapp):  # noqa: F811
    from shapely.geometry import Polygon
    pt, imgs = geo_project
    v = pt.viewer_widgets[0]["viewer"]
    item = next(p["item"] for p in v.polygons if getattr(p.get("item"), "name", "") == "crown")
    before = np.array(pt.all_polygons["crown"][imgs[0]]["points"], float)
    others = {g: {f: np.array(r["points"], float) for f, r in m.items()} for g, m in pt.all_polygons.items() if g != "crown"}
    assert v.start_size_editing(item)
    _drag_to(v, 1.25)
    after = np.array(pt.all_polygons["crown"][imgs[0]]["points"], float)
    k = _span(after) / _span(before)
    assert k == pytest.approx(1.25, rel=0.05)
    assert np.abs(_shape(after) - _shape(before)).max() < 1e-6 and np.abs(_middle(after) - _middle(before)).max() < 1e-6
    assert Polygon(after).area / Polygon(before).area == pytest.approx(k * k, rel=1e-6)      # hectares follow
    for g, m in others.items():
        for f, p in m.items():
            assert np.array_equal(np.array(pt.all_polygons[g][f]["points"], float), p), "another polygon changed"
    # and it is in its file a moment later, without a save
    import glob
    import json
    import os
    t0 = time.monotonic()
    while pt._dirty_polys and time.monotonic() - t0 < 5:
        qapp.processEvents()
    side = glob.glob(os.path.join(pt.project_folder, "polygons", "*crown*a_src*.json"))
    assert side, "the resized crown was not written: %s" % os.listdir(pt.project_folder)
    assert np.allclose(np.array(json.load(open(side[0], encoding="utf-8"))["points"], float), after)


# ---------------- + and - ----------------
def test_plus_then_minus_gives_the_same_outline_back(plain):
    pt, v, fp, items = plain()
    before = np.array(pt.all_polygons[A][fp]["points"], float)
    items[A].setSelected(True)
    for key, text in ((QtCore.Qt.Key_Plus, "+"),) * 6 + ((QtCore.Qt.Key_Minus, "-"),) * 6:
        _key(v, key, text)
    assert np.allclose(np.array(pt.all_polygons[A][fp]["points"], float), before, atol=1e-6)


def test_minus_stops_before_a_polygon_is_too_small_to_find(plain):
    pt, v, fp, items = plain()
    items[A].setSelected(True)
    for _ in range(200):
        _key(v, QtCore.Qt.Key_Minus, "-")
    assert _span(pt.all_polygons[A][fp]["points"]) >= 1.0
    assert np.abs(_shape(pt.all_polygons[A][fp]["points"]) - _shape(BAY)).max() < 1e-3


# ---------------- Edit size: handles, keep, cancel ----------------
def test_the_handles_show_the_percentage_and_enter_keeps_the_size(plain):
    pt, v, fp, items = plain()
    n = len(v.scene().items())
    before = _span(pt.all_polygons[A][fp]["points"])
    assert v.start_size_editing(items[A]) and items[A].isSelected()
    e = v._size_editor
    assert len(v.scene().items()) > n and e.text.text() == "100 %"
    c, mid = _corner(v)
    _drag(v, c, mid + (c - mid) * 1.3, release=False)
    assert e.text.text() == "%.0f %%" % e.percent() and 125 <= e.percent() <= 135
    assert _span(pt.all_polygons[A][fp]["points"]) == before, "stored while still being dragged"
    _mouse(v, QtCore.QEvent.MouseButtonRelease, mid + (c - mid) * 1.3)
    assert 125 <= e.percent() <= 135 and items[A].scale() == 1.0
    _key(v, QtCore.Qt.Key_Return)
    assert v._size_editor is None and len(v.scene().items()) == n, "the handles stayed"
    assert _span(pt.all_polygons[A][fp]["points"]) / before == pytest.approx(1.3, rel=0.04)
    assert pt.all_polygons[A][fp]["properties"] == {"species": "oleifera"}


@pytest.mark.parametrize("corner", range(4))
def test_every_corner_grows_outward_and_shrinks_inward(plain, corner):
    pt, v, fp, items = plain()
    v.start_size_editing(items[A])
    _drag_to(v, 1.3, corner)
    big = v._size_editor.percent()
    _drag_to(v, 0.5, corner)
    assert big > 120 and v._size_editor.percent() == pytest.approx(big * 0.5, rel=0.06)


def test_esc_goes_back_to_the_size_it_began_with(plain):
    pt, v, fp, items = plain()
    before = np.array(pt.all_polygons[A][fp]["points"], float)
    steps = pt.undo_stack.index()
    v.start_size_editing(items[A])
    _drag_to(v, 1.4)
    _key(v, QtCore.Qt.Key_Plus, "+")
    _drag_to(v, 0.6)
    assert pt.undo_stack.index() == steps + 3
    _key(v, QtCore.Qt.Key_Escape)
    assert v._size_editor is None
    assert np.allclose(np.array(pt.all_polygons[A][fp]["points"], float), before, atol=1e-9)
    assert pt.undo_stack.index() == steps, "Esc left its steps on the undo list"
    assert np.abs(_shape(_on_screen(items[A])) - _shape(before)).max() < 1e-4


def test_esc_after_a_move_takes_the_size_back_and_leaves_the_move(plain):
    pt, v, fp, items = plain()
    before = np.array(pt.all_polygons[A][fp]["points"], float)
    v.start_size_editing(items[A])
    _drag_to(v, 1.4)
    inside = QtCore.QPointF(v.mapFromScene(QtCore.QPointF(*(_on_screen(items[A]) * (.9, .1) + _middle(_on_screen(items[A])) * (.1, .9))[7])))
    assert v._size_editor.holds(inside.toPoint())
    _drag(v, inside, inside + QtCore.QPointF(60, 0))
    moved = np.array(pt.all_polygons[A][fp]["points"], float)
    assert v._size_editor is not None, "moving the polygon ended Edit size"
    assert _middle(moved)[0] > _middle(before)[0] + 1, "precondition: it was moved"
    assert v._size_editor.box.rect().center().x() == pytest.approx(_middle(_on_screen(items[A]))[0], abs=0.5)
    _key(v, QtCore.Qt.Key_Escape)
    after = np.array(pt.all_polygons[A][fp]["points"], float)
    assert _span(after) == pytest.approx(_span(before), rel=1e-6)
    assert np.allclose(_middle(after), _middle(moved), atol=1e-6)


def test_esc_after_ctrl_z_of_something_older_changes_nothing_more(plain):
    """Esc took "the size it began with" from the screen: with an older change undone meanwhile it resized to that size."""
    pt, v, fp, items = plain()
    first = np.array(pt.all_polygons[A][fp]["points"], float)
    items[A].setSelected(True)
    pt.resize_selected_polygons(+0.05)                 # before Edit size began
    steps = pt.undo_stack.index()
    v.start_size_editing(items[A])
    _drag_to(v, 1.5)
    pt.undo()
    pt.undo()
    assert pt.undo_stack.index() == steps - 1, "precondition"
    _key(v, QtCore.Qt.Key_Escape)
    assert pt.undo_stack.index() == steps - 1 and pt.undo_stack.count() == steps + 1, "the list of undone steps is gone"
    assert np.allclose(np.array(pt.all_polygons[A][fp]["points"], float), first, atol=1e-9)


# ---------------- crowns as a project opened again has them: read when needed, drawn simplified ----------------
@pytest.fixture()
def reopened(plain, monkeypatch, tmp_path):
    """Twelve crowns of 500 points in a project of their own: (pt, viewer, image, stored()) -- stored(): {crown: the
    outline in its file}. The records are lazy and the viewer draws the overview's outlines."""
    import json
    from canopie import polygon_lod
    pt, v, fp, _ = plain()
    pt._flush_dirty_polygons()
    monkeypatch.setattr(pt, "project_folder", str(tmp_path))
    (tmp_path / "polygons").mkdir()
    v.set_full_geometry_callback(pt._upgrade_item_to_full_geometry)         # (display_image_group does)
    H, W = pt.polygon_basis_hw(v)
    a = np.linspace(0, 2 * np.pi, 500, endpoint=False)
    pt.all_polygons.clear()
    for i in range(12):
        r = .08 * W * (1 + .12 * np.sin(5 * a + i) + .04 * np.sin(23 * a))
        pts = np.stack([W * (.16 + .22 * (i % 4)) + r * np.cos(a), H * (.2 + .3 * (i // 4)) + r * np.sin(a)], axis=1)
        name = f"crown{i:02d}"
        pt.all_polygons[name] = {fp: {"name": name, "type": "polygon", "coord_space": "image", "root": "",
                                      "image_ref_size": {"w": W, "h": H}, "points": pts.tolist(), "properties": {}}}
        pt._save_specific_polygon_file(name, fp)
    pt._write_polygon_overview()

    def draw():
        """As when the project is opened."""
        pt.all_polygons = defaultdict(dict, {g: {fp: r for r in m.values()} for g, m in pt._load_polygons_from_dir().items()})
        pt._poly_norm_index_invalid = True
        v.clear_polygons()
        pt.load_polygons(v, v.image_data)
        QtWidgets.QApplication.processEvents()
        return {i.name: i for i in v.get_all_polygons()}

    def stored():
        pt._flush_dirty_polygons()
        out = {}
        for path in sorted((tmp_path / "polygons").glob("*_polygons.json")):
            out[path.name.split("_")[0]] = np.array(json.loads(path.read_text(encoding="utf-8"))["points"], float)
        return out
    pt.undo_stack.clear()
    items = draw()
    assert len(items) == 12 and all(i.is_lod_geometry and len(i.polygon) < 400 for i in items.values()), "precondition"
    assert not any(r.is_materialised for m in pt.all_polygons.values() for r in m.values()), "precondition"
    assert isinstance(pt.all_polygons["crown00"][fp], polygon_lod.LazyPolygonRecord)
    pt._redraw_for_test = draw
    yield pt, v, fp, stored
    del pt._redraw_for_test


def _select_all(v):
    for it in v.get_all_polygons():
        v.select_polygon_item(it, True)


def test_esc_gives_back_the_exact_outlines_of_crowns_drawn_simplified(reopened):
    """The outlines drawn are up to 1.3 % smaller than the stored ones: Esc compared the two and stored "corrected" crowns
    (2,500 of 3,500), as a further undo step."""
    pt, v, fp, stored = reopened
    before = stored()
    crowns = v.get_all_polygons()
    assert v.start_size_editing(crowns[0], crowns)
    _drag_to(v, 1.4)
    _key(v, QtCore.Qt.Key_Minus, "-")
    now = stored()
    assert len(now) == 12 and all(_span(now[g]) == pytest.approx(_span(before[g]) * 1.4 / 1.05, rel=.05) for g in now)
    _key(v, QtCore.Qt.Key_Escape)
    assert pt.undo_stack.index() == 0, "Esc left a step on the undo list"
    after = stored()
    assert all(np.array_equal(after[g], before[g]) for g in before)
    for it in v.get_all_polygons():
        assert _span(_on_screen(it)) == pytest.approx(_span(before[it.name]) * _px(pt, v), rel=.05)


def _px(pt, v):
    """Scene units a stored pixel."""
    return v._image.boundingRect().width() / pt.polygon_basis_hw(v)[1]


def test_esc_after_several_were_moved_keeps_the_move(reopened):
    pt, v, fp, stored = reopened
    before = stored()
    crowns = v.get_all_polygons()
    assert v.start_size_editing(crowns[0], crowns)
    _drag_to(v, 1.3)
    c = QtCore.QPointF(v.mapFromScene(v._size_editor._rect().center()))
    _drag(v, c, c + QtCore.QPointF(30, 0))
    moved = stored()
    way = _middle(moved["crown05"])[0] - _middle(before["crown05"])[0]
    assert way > .5 and v._size_editor is not None, "precondition: they were moved, together"
    _key(v, QtCore.Qt.Key_Escape)
    after = stored()
    for g in before:
        assert _span(after[g]) == pytest.approx(_span(before[g]), rel=1e-6)
        assert np.allclose(_middle(after[g]), _middle(moved[g]), atol=1e-6)


def test_crowns_dragged_along_keep_their_whole_outline(reopened, tmp_path):
    """Only the crown under the mouse got its real outline before a drag. Those selected with it were saved as they were
    drawn, simplified: of 40 crowns of a hyperspectral image dragged together 12 lost points, for good. One whose file
    cannot be read stays where it was."""
    pt, v, fp, stored = reopened
    before = stored()
    gone = next((tmp_path / "polygons").glob("crown07_*"))
    gone.rename(gone.with_suffix(".away"))
    _select_all(v)
    items = {i.name: i for i in v.get_all_polygons()}
    c = QtCore.QPointF(v.mapFromScene(items["crown00"].mapToScene(items["crown00"].polygon).boundingRect().center()))
    _drag(v, c, c + QtCore.QPointF(30, 0))
    assert items["crown07"].pos().isNull() and not items["crown06"].pos().isNull()
    gone.with_suffix(".away").rename(gone)
    moved = stored()
    way = moved["crown00"][0] - before["crown00"][0]
    assert way[0] > .5
    for g in before:
        assert moved[g].shape == before[g].shape, "%s has another outline" % g
        assert np.allclose(moved[g] - before[g], (0, 0) if g == "crown07" else way, atol=1e-6), g
    pt.undo()
    after = stored()
    assert all(np.allclose(after[g], before[g], atol=1e-6) for g in before)


def test_a_copy_to_the_next_tab_has_the_whole_outlines(reopened, viewer_factory, monkeypatch):
    """It got them as they are drawn, simplified."""
    pt, v, _fp, stored = reopened
    w = viewer_factory()
    w.image_data = v.image_data
    w.set_image(v._image.pixmap())
    nxt = QtWidgets.QWidget()
    nxt.project_name, nxt.all_polygons = "next", {}
    nxt.viewer_widgets = [{"viewer": w, "image_data": w.image_data}]

    class Tabs(QtWidgets.QTabWidget):
        indexOf, count, widget = (lambda self, _tab: 0), (lambda self: 2), (lambda self, _i: nxt)
    monkeypatch.setattr(pt, "tab_widget", Tabs())
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", staticmethod(lambda *a, **k: QtWidgets.QMessageBox.Yes))
    pt.copy_polygons_to_next_tab()
    want = stored()
    assert len(want) == 12 and set(nxt.all_polygons) == set(want) == {i.name for i in w.get_all_polygons()}
    for g, on_images in nxt.all_polygons.items():
        (rec,) = on_images.values()
        assert np.shape(rec["points"]) == want[g].shape and np.allclose(rec["points"], want[g], atol=1e-6), g


def test_a_resize_of_many_writes_each_file_once(reopened, monkeypatch):
    """Each was written twice, one after the other, with the window standing still: 20 s for 3,500."""
    from canopie import polygon_lod
    pt, v, fp, stored = reopened
    written = []
    real = polygon_lod.dump_sidecar
    monkeypatch.setattr(polygon_lod, "dump_sidecar", lambda path, *a, **k: (written.append(path), real(path, *a, **k))[1])
    _select_all(v)
    for f in (lambda: pt.resize_selected_polygons(+0.05), pt.undo, pt.redo):
        written.clear()
        f()
        t0 = time.monotonic()
        while pt._dirty_polys and time.monotonic() - t0 < 5:
            QtWidgets.QApplication.processEvents()
        assert len(written) == len(set(written)) == 12


def test_an_outline_drawn_by_redo_is_the_one_resized(plain):
    """The item and the undo step held the same outline: a vertex dragged afterwards moved it in both, and Ctrl+Y then
    drew the resized crown with that vertex."""
    pt, v, fp, items = plain()
    item = items[A]
    item.setSelected(True)
    pt.resize_selected_polygons(+0.05)
    resized = _on_screen(item).copy()
    for _drawn_by in ("the resize", "redo"):
        poly = item.polygon                         # as a vertex handle does, in place
        poly[3] = poly[3] + QtCore.QPointF(5, 5)
        assert not np.allclose(_on_screen(item), resized), "precondition"
        pt.undo()
        pt.redo()
        assert np.allclose(_on_screen(item), resized)


def test_a_crown_deleted_right_after_a_resize_comes_back_resized(plain):
    """Its file waits a moment to be written, and the undo of a deletion puts the FILE back."""
    import json
    import os
    pt, v, fp, items = plain()
    before = _span(pt.all_polygons[A][fp]["points"])
    items[A].setSelected(True)
    pt.resize_selected_polygons(+0.05)
    assert (A, fp) in pt._dirty_polys, "precondition: not written yet"
    v.delete_items([items[A]])
    assert fp not in (pt.all_polygons.get(A) or {}), "precondition"
    pt.undo()
    assert _span(pt.all_polygons[A][fp]["points"]) == pytest.approx(before * 1.05, rel=1e-6)
    pt._flush_dirty_polygons()
    path = os.path.join(pt.polygons_folder(), f"{A}_{os.path.splitext(os.path.basename(fp))[0]}_polygons.json")
    with open(path, encoding="utf-8") as fh:
        assert _span(json.load(fh)["points"]) == pytest.approx(before * 1.05, rel=1e-6)


def test_a_project_opened_again_draws_the_size_it_was_given(reopened):
    """A resize writes the crown's file; what is drawn zoomed out comes from the overview, which kept the old size until
    the next full save. Also for a change made while a new overview is being written in the background."""
    import threading
    from canopie import polygon_lod
    pt, v, fp, stored = reopened
    px = _px(pt, v)

    def drawn():
        return {n: _span(_on_screen(i)) / px for n, i in pt._redraw_for_test().items()}

    def lazy():
        return sum(isinstance(r, polygon_lod.LazyPolygonRecord) for m in pt.all_polygons.values() for r in m.values())
    pt.scale_polygons(v, ["crown03"], 1.8)
    now = stored()
    sizes = drawn()
    assert lazy() == 11, "only the one changed is to be read"
    assert sizes == pytest.approx({g: _span(now[g]) for g in now}, rel=.05)
    # the overview is brought up to date when the project is opened
    pt._load_polygons_from_dir(purge_trash=True)
    drawn()
    assert lazy() == 12
    # an overview written later than the change it does not know of
    go = threading.Event()
    pt._write_polygon_overview(background=True)
    pt._overview_future.result(10)
    pt._overview_executor.submit(go.wait, 10)
    pt._write_polygon_overview(background=True)
    time.sleep(.05)
    pt.scale_polygons(v, ["crown07"], 1.8)
    now = stored()
    time.sleep(.05)
    go.set()
    pt._overview_future.result(10)
    assert drawn() == pytest.approx({g: _span(now[g]) for g in now}, rel=.05)


@pytest.mark.parametrize("what", ["delete them", "another image"])
def test_many_selected_crowns_leave_with_one_notification(reopened, what):
    """Every crown taken off the image told all listeners that the selection had changed, and each time they looked at all
    crowns: 10 s to delete 3,500, 6 s to go to the next image with them selected."""
    pt, v, fp, _stored = reopened
    _select_all(v)
    told = []
    v._scene.selectionChanged.connect(lambda: told.append(len(v._scene.selectedItems())))
    if what == "delete them":
        v.delete_items(v.get_selected_polygons())
    else:
        v.clear_polygons()
    assert v.get_all_polygons() == [] and told == [0]


def test_ctrl_z_takes_one_drag_back_and_the_handles_follow(plain):
    pt, v, fp, items = plain()
    v.start_size_editing(items[A])
    _drag_to(v, 1.4)
    _drag_to(v, 1.2)
    pt.undo()
    assert v._size_editor.percent() == pytest.approx(140, rel=0.04)
    assert v._size_editor.box.rect().width() == pytest.approx(v._size_editor._rect().width(), rel=1e-6)
    pt.undo()
    assert v._size_editor.percent() == pytest.approx(100, abs=0.01)
    pt.redo()
    assert v._size_editor.percent() == pytest.approx(140, rel=0.04)
    _key(v, QtCore.Qt.Key_Escape)
    assert _span(pt.all_polygons[A][fp]["points"]) == pytest.approx(_span(_outline(64, 64, .3, .3, .3)), rel=1e-6)


def test_a_click_beside_it_keeps_the_size_and_a_pan_does_not_end_it(plain):
    pt, v, fp, items = plain()
    before = _span(pt.all_polygons[A][fp]["points"])
    v.scale(2, 2)
    v.centerOn(items[A])
    v.start_size_editing(items[A])
    _drag_to(v, 1.2)
    beside = QtCore.QPointF(v.mapFromScene(v._size_editor._rect().topLeft())) - QtCore.QPointF(60, 60)
    _drag(v, beside, beside + QtCore.QPointF(50, 40))
    assert v._size_editor is not None and items[A].isSelected(), "dragging the image along ended it"
    beside = QtCore.QPointF(v.mapFromScene(v._size_editor._rect().topLeft())) - QtCore.QPointF(60, 60)
    _click(v, beside)
    assert v._size_editor is None
    assert _span(pt.all_polygons[A][fp]["points"]) / before == pytest.approx(1.2, rel=0.04)


def test_two_quick_drags_of_a_handle_both_count(plain):
    """Qt sends the second press of two quick ones as a double-click."""
    pt, v, fp, items = plain()
    v.start_size_editing(items[A])
    _drag_to(v, 1.2)
    _drag_to(v, 1.2, press=QtCore.QEvent.MouseButtonDblClick)
    assert v._size_editor.percent() == pytest.approx(144, rel=0.05)


def test_a_redraw_of_the_image_while_a_handle_is_held_loses_nothing(plain):
    """The autosave (update_all_polygons) and a reload may come in the middle of a drag."""
    pt, v, fp, items = plain()
    before = np.array(pt.all_polygons[A][fp]["points"], float)
    v.start_size_editing(items[A])
    _drag_to(v, 1.6, release=False)
    pt.update_all_polygons()
    assert np.allclose(np.array(pt.all_polygons[A][fp]["points"], float), before), "a size only drawn was stored"
    v.clear_polygons()
    assert v._size_editor is None
    pt.load_polygons(v, v.image_data)
    again = next(i for i in v.scene().items() if getattr(i, "name", None) == A)
    assert _span(_on_screen(again)) == pytest.approx(_span(before) * v._image.pixmap().width() / 64.0, rel=1e-3)


# ---------------- several polygons ----------------
TWO = {A: (.1, .1, .25), B: (.6, .55, .3)}


def test_several_selected_are_resized_together_each_about_its_middle(plain):
    pt, v, fp, items = plain(outlines=TWO)
    before = {g: np.array(pt.all_polygons[g][fp]["points"], float) for g in TWO}
    steps = pt.undo_stack.index()
    assert v.start_size_editing(items[B], [items[A], items[B]])
    assert "(2 polygons)" in v._size_editor.text.text()
    _drag_to(v, 1.3)
    for g in TWO:
        now = np.array(pt.all_polygons[g][fp]["points"], float)
        assert _span(now) / _span(before[g]) == pytest.approx(1.3, rel=0.05)
        assert np.abs(_middle(now) - _middle(before[g])).max() < 1e-6
        assert np.abs(_shape(now) - _shape(before[g])).max() < 1e-6
    assert pt.undo_stack.index() == steps + 1, "one drag is one undo step"
    pt.undo()
    for g in TWO:
        assert np.allclose(np.array(pt.all_polygons[g][fp]["points"], float), before[g])


def test_the_polygons_resized_are_those_selected(plain):
    pt, v, fp, items = plain(outlines=TWO)
    before = {g: _span(pt.all_polygons[g][fp]["points"]) for g in TWO}
    v.start_size_editing(items[A])
    _click(v, _on(v, B), CTRL)
    assert "(2 polygons)" in v._size_editor.text.text(), "Ctrl+click on another crown must add it to those resized"
    _click(v, _on(v, B), CTRL)
    _drag_to(v, 1.3)
    assert _span(pt.all_polygons[A][fp]["points"]) > before[A] * 1.2
    assert _span(pt.all_polygons[B][fp]["points"]) == before[B], "a polygon no longer selected was resized"
    items[A].setSelected(False)
    assert v._size_editor is None, "nothing selected is left to resize"


def _menu(monkeypatch, choose=None):
    seen = []

    def fake_exec(menu, *a, **k):
        acts = [x for x in menu.actions() if not x.isSeparator()]
        seen.append([x.text() for x in acts])
        return next((x for x in acts if choose and x.text().startswith(choose)), None)
    monkeypatch.setattr(QtWidgets.QMenu, "exec_", fake_exec)
    return seen


def test_the_menu_has_edit_size_below_edit_vertices_and_it_starts(plain, monkeypatch):
    pt, v, fp, items = plain(outlines=TWO, point=(.5, .05))
    seen = _menu(monkeypatch, "Edit size")
    items[A].contextMenuEvent(None)
    m = seen[-1]
    assert m.index("Edit size") == m.index("Edit vertices") + 1
    assert v._size_editor is not None and v._size_editor.anchor is items[A] and v._size_editor.items == [items[A]]
    v.stop_size_editing()
    items[A].setSelected(True)
    items[B].setSelected(True)
    items[B].contextMenuEvent(None)
    assert "Edit size (2 selected)" in seen[-1] and set(v._size_editor.items) == {items[A], items[B]}
    v.stop_size_editing()
    items[DOT].contextMenuEvent(None)
    assert not any(t.startswith("Edit size") for t in seen[-1]), "a point has no size"


def test_edit_size_starts_from_a_list_of_polygons_for_the_rows_selected(plain, monkeypatch):
    """The Polygon Manager's menu, which every list of polygons opens."""
    pt, v, fp, items = plain(outlines=TWO)
    pm = pt.polygon_manager
    pm.set_polygons(pt.all_polygons)
    _menu(monkeypatch, "Edit size")
    pm.open_group_menu(B, [A, B], QtCore.QPoint(0, 0))
    assert v._size_editor.anchor is items[B] and set(v._size_editor.items) == {items[A], items[B]}
    before = {g: _span(pt.all_polygons[g][fp]["points"]) for g in (A, B)}
    _key(v, QtCore.Qt.Key_Plus)
    for g in (A, B):
        assert _span(pt.all_polygons[g][fp]["points"]) == pytest.approx(1.05 * before[g], rel=1e-6)
    v.stop_size_editing()


def test_a_hidden_polygon_has_no_handles(plain):
    pt, v, fp, items = plain()
    v.set_polygons_visible(False)
    n = len(v.scene().items())
    assert v.start_size_editing(items[A]) is False and v._size_editor is None
    assert len(v.scene().items()) == n, "the handles of a polygon that is not shown were left behind"
    v.set_polygons_visible(True)
    assert v.start_size_editing(items[A]) is True
    v.stop_size_editing()


def test_edit_size_ends_vertex_editing_and_the_other_way_round(plain):
    pt, v, fp, items = plain()
    v.start_vertex_editing(items[A])
    assert v._vertex_editing_item is items[A]
    v.start_size_editing(items[A])
    assert v._vertex_editing_item is None and v._size_editor is not None
    v.start_vertex_editing(items[A])
    assert v._size_editor is None and v._vertex_editing_item is items[A]
    v.stop_vertex_editing()


# ---------------- several selected on the image: Ctrl + click, Ctrl + drag a box ----------------
CTRL = QtCore.Qt.ControlModifier
C, D = "size_crown_c", "size_crown_d"
FOUR = {A: (.08, .08, .3), B: (.6, .08, .3), C: (.08, .6, .3), D: (.6, .6, .3)}


def _on(v, name, at=(.25, .5)):
    """A place inside the crown, in the window."""
    it = next(i for i in v.get_all_polygons() if i.name == name)
    r = it.polygon.boundingRect()
    return v.mapFromScene(it.mapToScene(QtCore.QPointF(r.x() + at[0] * r.width(), r.y() + at[1] * r.height())))


def _picked(v):
    return sorted(i.name for i in v.get_all_polygons() if i.isSelected())


def test_ctrl_click_selects_several_and_the_lists_follow(plain):
    """The first crown clicked with Ctrl kept the mouse, so every next click, with Ctrl or without, went to it: several
    could be selected with a box only, and a plain click then picked the wrong one."""
    from PyQt5.QtTest import QTest
    pt, v, fp, _ = plain(outlines=FOUR, point=(.5, .5))
    pt._wire_viewer_for_inspection(v)
    pm, mlm = pt.polygon_manager, pt.show_machine_learning_manager()
    pm.set_polygons(pt.all_polygons)
    pm.show()
    mlm.refresh_polygon_groups()

    def click(pos, mods=QtCore.Qt.NoModifier):              # (QTest's clicks also say which keys are held)
        QTest.mouseClick(v.viewport(), QtCore.Qt.LeftButton, mods, QtCore.QPoint(pos))
        assert v.scene().mouseGrabberItem() is None, "a polygon kept the mouse"
        return _picked(v), sorted(pm.get_selected_polygon_groups()), sorted(mlm.polygons.selected())
    try:
        assert click(_on(v, A)) == ([A],) * 3                # (the Polygon Manager opens with every row selected)
        for name, want in ((B, [A, B]), (C, [A, B, C]), (B, [A, C]), (D, [A, C, D])):
            assert click(_on(v, name), CTRL) == (want,) * 3
        dot = next(i for i in v.get_all_polygons() if i.name == DOT)
        assert click(v.mapFromScene(dot.sceneBoundingRect().center()), CTRL) == (sorted([A, C, D, DOT]),) * 3
        assert click(v.mapFromScene(v._image.mapToScene(v._image.boundingRect().topLeft())) + QtCore.QPoint(3, 3),
                     CTRL)[0] == sorted([A, C, D, DOT]), "Ctrl+click beside the crowns must keep the selection"
        assert click(_on(v, B)) == ([B],) * 3, "a plain click must select the crown under the pointer"
    finally:
        pm.hide()
        mlm.close()


@pytest.fixture()
def listed(plain):
    """Four crowns on an image, with the Polygon Manager and the ML manager open: (pt, viewer, now()) -- now(): what the
    image, the one and the other have selected."""
    pt, v, fp, _ = plain(outlines=FOUR)
    pt._wire_viewer_for_inspection(v)
    pm, mlm = pt.polygon_manager, pt.show_machine_learning_manager()
    pm.set_polygons(pt.all_polygons)
    pm.show()
    mlm.refresh_polygon_groups()
    try:
        yield pt, v, lambda: (_picked(v), sorted(pm.get_selected_polygon_groups()), sorted(mlm.polygons.selected()))
    finally:
        pm.hide()
        mlm.close()


def test_a_first_ctrl_click_does_not_keep_every_other_crown(listed):
    """The Polygon Manager opens with every row selected: Ctrl + click on a crown left them so, and "Delete" in the list
    then was for all of them."""
    _pt, v, now = listed
    assert now()[1] == [A, B, C, D], "precondition"
    _click(v, _on(v, B), CTRL)
    assert now() == ([B],) * 3
    _click(v, _on(v, C), CTRL)
    assert now() == ([B, C],) * 3


def test_a_box_reaches_the_lists(listed):
    _pt, v, now = listed
    _click(v, _on(v, D))
    _drag(v, _on(v, A), _on(v, B, (.3, .75)), mods=CTRL)
    assert now() == ([A, B, D],) * 3


def test_ctrl_let_go_before_the_mouse_is_still_ctrl(listed):
    """The lists asked which keys were down at the RELEASE: the crown clicked last was then the only row left."""
    _pt, v, now = listed
    _click(v, _on(v, A))
    for name, want in ((B, [A, B]), (C, [A, B, C]), (C, [A, B])):
        _mouse(v, QtCore.QEvent.MouseButtonPress, _on(v, name), mods=CTRL)
        _mouse(v, QtCore.QEvent.MouseButtonRelease, _on(v, name))
        assert now() == (want,) * 3


def test_one_of_several_dragged_or_clicked(listed):
    """Several selected are dragged together and stay selected, in the lists too; a click on one leaves that one."""
    pt, v, now = listed
    _click(v, _on(v, A))
    _click(v, _on(v, B), CTRL)
    steps = pt.undo_stack.count()
    _drag(v, _on(v, A), _on(v, A) + QtCore.QPoint(25, 25))
    assert pt.undo_stack.count() == steps + 1, "precondition: they were moved"
    assert now() == ([A, B],) * 3
    _click(v, _on(v, B))
    assert now() == ([B],) * 3


def test_dragging_the_image_keeps_the_selection(listed):
    """After a short, quick drag of the image Qt took the release for a click beside the crowns: the selection was gone, and
    crowns further apart than the window could not be selected together."""
    _pt, v, now = listed
    v.scale(1.5, 1.5)
    QtWidgets.QApplication.processEvents()
    _click(v, _on(v, A))
    _click(v, _on(v, B), CTRL)
    r = v.viewport().rect()
    clear = next(QtCore.QPoint(x, y) for x in range(150, r.width() - 150, 7) for y in range(150, r.height() - 150, 7)
                 if v._polygon_at(QtCore.QPoint(x, y)) is None)
    for way in (60, -60):
        before = v.horizontalScrollBar().value()
        _mouse(v, QtCore.QEvent.MouseMove, clear, button=QtCore.Qt.NoButton)     # (the mouse comes there first)
        _drag(v, clear, clear + QtCore.QPoint(way, 0))
        assert abs(v.horizontalScrollBar().value() - before) > 40, "precondition: the image moved"
        assert now() == ([A, B],) * 3
    _click(v, _on(v, C), CTRL)
    assert now() == ([A, B, C],) * 3
    _mouse(v, QtCore.QEvent.MouseMove, clear, button=QtCore.Qt.NoButton)
    _click(v, next(QtCore.QPoint(x, y) for x in range(150, r.width() - 150, 7) for y in range(150, r.height() - 150, 7)
                   if v._polygon_at(QtCore.QPoint(x, y)) is None))
    assert _picked(v) == [], "a click beside the crowns still drops the selection"


def test_two_quick_ctrl_clicks_are_two_clicks(plain):
    pt, v, fp, _ = plain(outlines=FOUR)
    _click(v, _on(v, A), CTRL)
    assert _picked(v) == [A]
    _mouse(v, QtCore.QEvent.MouseButtonDblClick, _on(v, A), mods=CTRL)
    _mouse(v, QtCore.QEvent.MouseButtonRelease, _on(v, A), mods=CTRL)
    assert _picked(v) == [] and v.scene().mouseGrabberItem() is None


def test_a_box_drawn_with_ctrl_can_start_on_a_crown_and_moves_none(plain):
    """In a dense canopy there is nowhere else to start it. The crown used to go with the mouse, on screen only."""
    pt, v, fp, items = plain(outlines=FOUR)
    where = {i.name: _on_screen(i) for i in v.get_all_polygons()}
    stored = {g: list(pt.all_polygons[g][fp]["points"]) for g in FOUR}
    steps = pt.undo_stack.index()
    a, b = _on(v, A), _on(v, B, (.3, .75))
    between = QtCore.QPoint((a.x() + b.x()) // 2, b.y() - 1), QtCore.QPoint((a.x() + b.x()) // 2, (a.y() + b.y()) // 2)
    before = [v.grab().toImage().pixel(v.viewport().mapTo(v, p)) for p in between]
    _drag(v, a, b, mods=CTRL)
    assert _picked(v) == [A, B]
    after = [v.grab().toImage().pixel(v.viewport().mapTo(v, p)) for p in between]
    assert after == before, "the box is still drawn after the mouse was let go"
    _drag(v, _on(v, C), _on(v, D, (.3, .75)), mods=CTRL)
    assert _picked(v) == [A, B, C, D], "a second box must add to the selection"
    for i in v.get_all_polygons():
        assert np.array_equal(_on_screen(i), where[i.name]), "Ctrl+drag moved a crown"
    assert {g: list(pt.all_polygons[g][fp]["points"]) for g in FOUR} == stored and pt.undo_stack.index() == steps
    assert v.dragMode() == QtWidgets.QGraphicsView.ScrollHandDrag, "the next drag must pan again"


def test_ctrl_click_selects_a_locked_crown_without_asking_to_unlock(plain, monkeypatch):
    from canopie import image_viewer
    pt, v, fp, items = plain(outlines=TWO)
    asked = []
    monkeypatch.setattr(image_viewer, "_prompt_unlock_click", lambda it: asked.append(it.name))
    v.set_polygons_locked(True)
    _click(v, _on(v, A), CTRL)
    _click(v, _on(v, B), CTRL)
    assert _picked(v) == [A, B] and asked == [] and items[A].is_locked
    _click(v, _on(v, A))
    assert asked == [A], "a plain click on a locked crown asks, as before"


def test_a_vertex_dragged_with_ctrl_held_lets_go_of_the_mouse(plain):
    pt, v, fp, items = plain(outlines=FOUR)
    v.start_vertex_editing(items[A])
    h = v._vertex_handles[0]
    p = v.mapFromScene(h.scenePos())
    was, held = h.scenePos(), _picked(v)
    _drag(v, p, p + QtCore.QPoint(25, 25), mods=CTRL)
    assert h.scenePos() != was, "the handle did not follow the mouse"
    assert v.scene().mouseGrabberItem() is None and not v._item_being_dragged
    assert _picked(v) == held, "dragging a handle is not a click on the crown under it"
    v.stop_vertex_editing()


# ---------------- Delete all selected ----------------
def test_delete_all_selected_is_below_delete_group_and_only_for_several(plain, monkeypatch):
    pt, v, fp, items = plain(outlines=TWO, point=(.5, .05))
    seen = _menu(monkeypatch)
    items[A].contextMenuEvent(None)
    assert not any(t.startswith("Delete all selected") for t in seen[-1])
    for it in items.values():
        it.setSelected(True)
    items[A].contextMenuEvent(None)
    m = seen[-1]
    assert m.index("Delete all selected (3)") == m.index("Delete all polygons in this group") + 1


def _right_click_beside(v):
    """A right click on the image beside every polygon, as Windows sends it."""
    p = v.mapFromScene(v._image.mapToScene(v._image.boundingRect().topLeft())) + QtCore.QPoint(3, 3)
    assert v._polygon_at(p) is None
    _mouse(v, QtCore.QEvent.MouseButtonPress, p, QtCore.Qt.RightButton)
    _mouse(v, QtCore.QEvent.MouseButtonRelease, p, QtCore.Qt.RightButton)
    v.contextMenuEvent(QtGui.QContextMenuEvent(QtGui.QContextMenuEvent.Mouse, p, v.viewport().mapToGlobal(p)))


def test_a_right_click_beside_them_offers_it_only_for_several(plain, monkeypatch):
    pt, v, fp, items = plain(outlines=TWO)
    seen = _menu(monkeypatch)
    items[A].setSelected(True)
    _right_click_beside(v)
    assert seen[-1] == ["Paste geometry here", "Layers…", "Remove this image from CanoPie…"]
    items[B].setSelected(True)
    _right_click_beside(v)
    assert seen[-1] == ["Paste geometry here", "Layers…", "Remove this image from CanoPie…", "Delete all selected (2)"]
    assert _picked(v) == [A, B]


@pytest.mark.parametrize("how", ["menu", "menu beside them", "Delete key"])
def test_delete_all_selected_deletes_them_on_this_image_in_one_step(plain, monkeypatch, how):
    pt, v, fp, items = plain(outlines=TWO, point=(.5, .05))
    other = fixture_image_path("rgb_8bit_png")
    pt.all_polygons[A][other] = dict(pt.all_polygons[A][fp], points=[(1, 1), (9, 1), (9, 9)])
    kept = {g: list(pt.all_polygons[g][fp]["points"]) for g in (A, DOT)}
    steps = pt.undo_stack.index()
    v.start_size_editing(items[A])                        # (its handles must go with it)
    items[DOT].setSelected(True)
    if how.startswith("menu"):
        _menu(monkeypatch, "Delete all selected")
        _right_click_beside(v) if how != "menu" else items[DOT].contextMenuEvent(None)
    else:
        _key(v, QtCore.Qt.Key_Delete)
    assert fp not in pt.all_polygons.get(A, {}) and fp not in pt.all_polygons.get(DOT, {})
    assert other in pt.all_polygons[A], "the group's polygon on another image was deleted too"
    assert fp in pt.all_polygons[B], "a polygon that was not selected was deleted"
    left = {getattr(i, "name", None) for i in v.scene().items()}
    assert A not in left and DOT not in left and B in left and v._size_editor is None
    assert pt.undo_stack.index() == steps + 1
    pt.undo()
    for g in (A, DOT):
        assert np.allclose(np.array(pt.all_polygons[g][fp]["points"], float), np.array(kept[g], float))
