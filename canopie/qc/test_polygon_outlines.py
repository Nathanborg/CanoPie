"""
QC tests: all polygons of a viewer are painted in one call (image_viewer.PolygonOutlines).

WHAT THIS PINS. A polygon that paints itself costs ~45 us in every frame. The 1,307 crowns of a hyperspectral scene are a
few pixels wide, so all of them are in view at any zoom, and each step of the wheel stopped the window for 30 to 60 ms. Now
one item paints them and is told of every change. What can go wrong: a polygon painted at its old place, colour or size,
twice, or not at all, or left on the screen after it is gone. So each state is compared, pixel for pixel, with the picture of
polygons that paint themselves; and all pixels that changed must lie in what Qt was asked to paint again.
"""
import json
import os
import threading
import time

import matplotlib
import numpy as np
import pytest
from PyQt5 import QtCore, QtGui, QtWidgets

from .. import image_viewer as iv
from .. import polygon_lod
from ..image_viewer import EditablePolygonItem, apply_polygon_style, POLYGON_STYLE
from .fixtures_manifest import fixture_image_path
from .test_polygon_lod_follows_zoom import _record

pytestmark = [pytest.mark.polygons, pytest.mark.viewer]
GREEN = QtGui.QColor(0, 200, 0)
ZOOM = max(1.7, EditablePolygonItem._LABEL_SCALE_THRESHOLD * 1.1)       # (labels are drawn from there on)


def _crown(cx, cy, r=16.0, n=90):
    """Not round, and with enough vertices to be simplified when it is small on screen."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rr = r * (1 + 0.25 * np.sin(5 * a))
    return iv.qpolygonf_from_xy(np.column_stack((cx + rr * np.cos(a), cy + rr * np.sin(a))))


def _pixels(widget):
    img = widget.grab().toImage().convertToFormat(QtGui.QImage.Format_RGB32)
    b = img.constBits()
    b.setsize(img.byteCount())
    return np.frombuffer(b, np.uint8).reshape(img.height(), img.width(), 4)[:, :, :3].copy()


class Watch(QtCore.QObject):
    """What Qt has the view paint again."""

    def __init__(self, viewport):
        super().__init__(viewport)
        self.region = QtGui.QRegion()
        viewport.installEventFilter(self)

    def eventFilter(self, _obj, event):
        if event.type() == QtCore.QEvent.Paint:
            self.region += event.region()
        return False


@pytest.fixture
def v(viewer_factory, qapp):
    # (labels are compared too, and Qt's "offscreen" screen has no font on Windows)
    font = QtGui.QFontDatabase.addApplicationFont(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf"))
    v = viewer_factory()
    v.resize(640, 480)
    pm = QtGui.QPixmap(600, 400)
    pm.fill(QtGui.QColor(30, 60, 30))
    v.set_image(pm)
    for i in range(12):
        v.add_polygon_to_scene(_crown(80 + 140 * (i % 4), 70 + 120 * (i // 4)), name=f"crown {i}")
    v.show()
    v.resetTransform()
    v.scale(ZOOM, ZOOM)
    v.centerOn(300, 200)
    qapp.processEvents()
    style = dict(POLYGON_STYLE)
    yield v
    apply_polygon_style(style, save=False)
    QtGui.QFontDatabase.removeApplicationFont(font)


def _alone(v, qapp):
    """The same picture, of polygons that paint themselves."""
    scene = QtWidgets.QGraphicsScene()
    scene.addPixmap(v._image.pixmap())
    for old in [r["item"] for r in v.polygons]:
        new = EditablePolygonItem(old.polygon, old.name, old.is_rgb, is_mask_polygon=old.is_mask_polygon)
        scene.addItem(new)
        new.current_color, new.status_color = old.current_color, old.status_color
        new._hovered, new.show_label, new._hover_showing_label = old._hovered, old.show_label, old._hover_showing_label
        new.setTransformOriginPoint(old.transformOriginPoint())
        new.setScale(old.scale())
        new.setPos(old.pos())
        new.setVisible(old.isVisible())
        new.setSelected(old.isSelected())
        if old.isSelected():
            new.setZValue(old.zValue() + 0.1)       # (drawn over the others)
    p = QtGui.QPixmap(v.viewport().size())
    p.fill(v.palette().color(QtGui.QPalette.Base))
    painter = QtGui.QPainter(p)
    painter.setRenderHints(v.renderHints())
    painter.setTransform(v.viewportTransform())
    option = QtWidgets.QStyleOptionGraphicsItem()
    for it in sorted(scene.items(), key=lambda i: i.zValue()):
        if it.isVisible():
            painter.save()
            painter.setTransform(it.sceneTransform(), True)
            it.paint(painter, option, None)
            painter.restore()
    painter.end()
    lab = QtWidgets.QLabel()
    lab.setPixmap(p)
    lab.resize(p.size())
    return _pixels(lab)


def _mouse(v, scene_pos):
    vp, p = v.viewport(), QtCore.QPointF(v.mapFromScene(scene_pos))
    QtWidgets.QApplication.sendEvent(vp, QtGui.QMouseEvent(QtCore.QEvent.MouseMove, p, QtCore.QPointF(vp.mapToGlobal(p.toPoint())),
                                                           QtCore.Qt.NoButton, QtCore.Qt.NoButton, QtCore.Qt.NoModifier))


def _larger(v, it):
    it.setTransformOriginPoint(it.polygon.boundingRect().center())
    it.setScale(1.5)


def _vertex(v, it):
    v.start_vertex_editing(it)
    it._set_vertex_point(0, QtCore.QPointF(it.polygon.at(0)) + QtCore.QPointF(20, -9))
    v.stop_vertex_editing()


STATES = {
    "under the mouse": (lambda v, it: _mouse(v, it.polygon.boundingRect().center()), lambda v, it: _mouse(v, QtCore.QPointF(2, 2))),
    "selected": (lambda v, it: it.setSelected(True), lambda v, it: it.setSelected(False)),
    "dragged": (lambda v, it: it.setPos(23.5, -11), lambda v, it: it.setPos(0, 0)),
    "another size": (_larger, lambda v, it: it.setScale(1.0)),
    "a label": (lambda v, it: setattr(it, "show_label", True), lambda v, it: setattr(it, "show_label", False)),
    "hidden by a filter": (lambda v, it: it.set_filter_style(False), lambda v, it: it.set_filter_style(True)),
    "a filter's colour": (lambda v, it: it.set_filter_style(True, GREEN), lambda v, it: it.set_filter_style(True)),
    "a mark": (lambda v, it: it.set_status_color(GREEN), lambda v, it: it.set_status_color(None)),
    "a mask": (lambda v, it: v.update_polygon_mask_status({it.name}), lambda v, it: v.update_polygon_mask_status(())),
    "another outline": (lambda v, it: setattr(it, "polygon", _crown(150, 128, 30)), None),
    "a vertex moved": (_vertex, None),
    "all hidden": (lambda v, it: v.set_polygons_visible(False), lambda v, it: v.set_polygons_visible(True)),
    "all labels": (lambda v, it: v.set_labels_visible(True), lambda v, it: v.set_labels_visible(False)),
    "a wider line": (lambda v, it: apply_polygon_style(dict(POLYGON_STYLE, outline_width=3.0, outline_color="#00ffff")),
                     lambda v, it: apply_polygon_style(dict(POLYGON_STYLE, outline_width=1.0, outline_color=None))),
    "removed": (lambda v, it: v._remove_polygon_item_safely(it), None),
    "one more": (lambda v, it: v.add_polygon_to_scene(_crown(148, 130, 12), name="new"), None),
}


def _step(v, qapp, what, step, seen):
    """Do it: the picture is that of polygons that paint themselves, and Qt was asked to paint again whatever changed."""
    watch = Watch(v.viewport())
    step(v, v.polygons[5]["item"])
    v.prune_detached_polygon_records()
    for _ in range(3):
        qapp.processEvents()
    painted = QtGui.QRegion(watch.region)               # (a picture of the view paints all of it)
    v.viewport().removeEventFilter(watch)
    now = _pixels(v.viewport())
    assert (now != seen).any(), f"{what}: nothing changed on screen"
    assert (now == _alone(v, qapp)).all(), f"{what}: not as polygons that paint themselves"
    for y, x in np.argwhere((now != seen).any(axis=2))[::7]:
        assert painted.contains(QtCore.QPoint(int(x), int(y))), f"{what}: ({x}, {y}) changed and was not painted again"
    return now


@pytest.mark.parametrize("state", STATES)
def test_every_state_is_painted_as_the_polygon_would_and_leaves_nothing_behind(v, qapp, state):
    into, back = STATES[state]
    plain = _pixels(v.viewport())
    assert (plain == _alone(v, qapp)).all(), "the plain outlines"
    seen = _step(v, qapp, state, into, plain)
    if back is not None:
        assert (_step(v, qapp, state + ", and back", back, seen) == plain).all(), f"{state}: something was left behind"


def test_a_vertex_dragged_far_out_is_painted_where_it_goes(v, qapp):
    """The outline's box is not renewed while it is dragged (EditablePolygonItem._set_vertex_point)."""
    it = v.polygons[5]["item"]
    it.show_label = True
    v.start_vertex_editing(it)
    for h in v._vertex_handles:
        h.setVisible(False)
    qapp.processEvents()
    seen = _pixels(v.viewport())
    for i, dx, dy in ((20, -12, 14), (20, -24, 28), (80, 20, -30), (20, 30, -35)):      # (80: the label goes with it)
        to = QtCore.QPointF(it.polygon.at(i)) + QtCore.QPointF(dx, dy)
        seen = _step(v, qapp, f"vertex {i}", lambda _v, item: item._set_vertex_point(i, to), seen)


def test_plain_outlines_cost_no_call_each_and_the_others_one(v, qapp, monkeypatch):
    calls, real = [], EditablePolygonItem.paint
    monkeypatch.setattr(EditablePolygonItem, "paint", lambda self, *a: (calls.append(self.name), real(self, *a))[1])
    v.viewport().repaint()
    assert calls == []
    v.polygons[3]["item"].setSelected(True)
    qapp.processEvents()
    calls.clear()
    v.viewport().repaint()
    assert calls == ["crown 3"]


def test_a_view_that_was_moved_paints_what_came_into_it(v, qapp, monkeypatch):
    """Two strips at its edges. The box around them is the whole view: all 1,307 outlines, for every step of the mouse."""
    w, h = v.viewport().width(), v.viewport().height()
    strips = QtGui.QRegion(0, 10, w, 20) + QtGui.QRegion(w - 30, 10, 30, h - 10)
    drawn, real = [], EditablePolygonItem._display_polygon
    monkeypatch.setattr(EditablePolygonItem, "_display_polygon", lambda self, z: (drawn.append(self.name), real(self, z))[1])
    whole = _pixels(v.viewport())
    seen, drawn[:] = set(drawn), []
    pm = QtGui.QPixmap(w, h)
    v.viewport().render(pm, QtCore.QPoint(0, 10), strips)
    assert set(drawn) == {"crown 1", "crown 2", "crown 3", "crown 7", "crown 11"} and {"crown 5", "crown 6"} < seen
    lab = QtWidgets.QLabel()
    lab.setPixmap(pm)
    lab.resize(pm.size())
    now = _pixels(lab)
    assert (now[10:30] == whole[10:30]).all() and (now[10:, w - 30:] == whole[10:, w - 30:]).all()


def test_a_name_is_drawn_as_text_once(v, qapp, monkeypatch):
    """As text it takes 0.1 ms in every frame: with the names of 1,307 crowns each step of the wheel took 100 ms."""
    drawn, real = [], iv._draw_label_text
    monkeypatch.setattr(iv, "_draw_label_text", lambda p, text, color: (drawn.append(text), real(p, text, color))[1])
    iv._label_pictures.clear()
    v.set_labels_visible(True)
    qapp.processEvents()
    assert sorted(drawn) == sorted(f"crown {i}" for i in range(12))
    v.scale(1.1, 1.1)
    v.viewport().repaint()
    assert len(drawn) == 12
    v.scale(1 / 1.1, 1 / 1.1)
    apply_polygon_style(dict(POLYGON_STYLE, label_color="#00ffff"), save=False)
    qapp.processEvents()
    assert len(drawn) == 24 and (_pixels(v.viewport()) == (255, 255, 0)).all(axis=2).any(), "names in the new colour"


def test_the_names_lie_over_the_outlines(v, qapp):
    apply_polygon_style(dict(POLYGON_STYLE, label_color="#00ffff", label_px=40, label_halo=False), save=False)
    v.polygons[5]["item"].show_label = True
    qapp.processEvents()
    plain = _pixels(v.viewport())
    name = (plain == (255, 255, 0)).all(axis=2)
    corner = v.polygons[5]["item"].polygon.boundingRect().topRight()
    v.add_polygon_to_scene(_crown(corner.x() + 22, corner.y() - 10, 14), name="")
    qapp.processEvents()
    now = _pixels(v.viewport())
    ys, xs = np.nonzero(name)
    over = (slice(ys.min(), ys.max()), slice(xs.min(), xs.max()))
    assert (now[over] != plain[over]).any(), "the new outline crosses the name"
    assert (now[name] == (255, 255, 0)).all()


def test_a_selected_polygon_stays_over_the_zoomed_out_tiles(v, qapp, monkeypatch):
    monkeypatch.setattr(v, "_BATCH_MIN_POLYGONS", 5)
    monkeypatch.setattr(v, "_batch_scale_threshold", lambda: 1.0)
    it = v.polygons[5]["item"]
    it.setSelected(True)
    v.resetTransform()
    v.scale(0.8, 0.8)
    v.centerOn(300, 200)
    v._sync_polygon_batch()
    qapp.processEvents()
    assert v._batch_active and it.isVisible() and not v.polygons[4]["item"].isVisible()
    p = v.mapFromScene(it.polygon.at(0))
    around = _pixels(v.viewport())[p.y() - 1:p.y() + 2, p.x() - 1:p.x() + 2]
    assert (around == QtGui.QColor(QtCore.Qt.magenta).getRgb()[2::-1]).all(axis=2).any(), "its highlight is under the tiles"


def test_after_the_scene_was_cleared_polygons_are_painted_again(v, qapp):
    v._scene.clear()
    v._image, v.polygons = v._scene.addPixmap(QtGui.QPixmap(600, 400)), []
    empty = _pixels(v.viewport())
    v.add_polygon_to_scene(_crown(300, 200, 40), name="again")
    qapp.processEvents()
    assert (_pixels(v.viewport()) != empty).any()


# ---------------------------------------------------------------------------
# finding the polygon under the mouse
# ---------------------------------------------------------------------------
def test_the_mouse_asks_only_the_polygons_near_it(synthetic_project, viewer_factory, qapp, monkeypatch):
    """Loaded in bulk, the scene's index lost its size and every move of the mouse asked every polygon."""
    pt, v = synthetic_project, viewer_factory()
    fp = fixture_image_path("rgb_8bit_untiled")
    v.image_data = pt._imagedata_or_fallback(fp)
    v.set_image(pt.convert_cv_to_pixmap(v.image_data.image))
    monkeypatch.setattr(pt, "get_root_by_filepath", lambda f: None)
    h, w = v.image_data.image.shape[:2]
    names = [f"near_{i}" for i in range(900)]
    for i, name in enumerate(names):
        x, y = (i % 30 + .5) * w / 30, (i // 30 + .5) * h / 30
        ring = [(x + dx * w / 90, y + dy * h / 90) for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        pt.all_polygons[name] = {fp: {**_record(ring), 'name': name, 'image_ref_size': {'w': w, 'h': h}}}
    pt._poly_norm_index_invalid = True
    try:
        pt.load_polygons(v, v.image_data)
        items = {i.name: i for i in v.get_all_polygons()}
        assert set(names) <= set(items)
        asked, real = [], EditablePolygonItem.boundingRect
        monkeypatch.setattr(EditablePolygonItem, "boundingRect", lambda self: (asked.append(self), real(self))[1])
        at = items["near_465"].polygon.boundingRect().center()
        v._scene.items(at)                      # (the index is made with the first question)
        asked.clear()
        found = [i.name for i in v._scene.items(at) if i in asked and i.name in names]
        assert found == ["near_465"]
        assert len(asked) < 90, f"{len(asked)} of 900 polygons were asked whether they are under the mouse"
    finally:
        for name in names:
            pt.all_polygons.pop(name, None)
        pt._poly_norm_index_invalid = True


def test_a_vertex_moved_far_out_is_found_there(v, qapp):
    it = v.polygons[0]["item"]
    v.start_vertex_editing(it)
    for k in range(-3, 4):
        it._set_vertex_point(k % 90, QtCore.QPointF(300 + k, 380 + k))
    v.stop_vertex_editing()
    assert it in v._scene.items(QtCore.QPointF(298, 376))


# ---------------------------------------------------------------------------
# the outlines get finer after a zoom
# ---------------------------------------------------------------------------
def test_crowns_that_wait_for_their_file_are_not_looked_for_again(synthetic_project, viewer_factory, qapp, monkeypatch, tmp_path):
    pt, v = synthetic_project, viewer_factory()
    fp = fixture_image_path("rgb_8bit_untiled")
    v.resize(500, 500)
    v.show()
    v.image_data = pt._imagedata_or_fallback(fp)
    v.set_image(pt.convert_cv_to_pixmap(v.image_data.image))
    monkeypatch.setattr(pt, "get_root_by_filepath", lambda f: None)
    names = [f"wait_{i}" for i in range(9)]
    for i, name in enumerate(names):
        a = np.linspace(0, 2 * np.pi, 400, endpoint=False)
        ring = np.column_stack((50 + 78 * (i % 3) + 30 * np.cos(a), 50 + 78 * (i // 3) + 30 * np.sin(a))).tolist()
        side = tmp_path / f"{name}_polygons.json"
        side.write_text(json.dumps({**_record(ring), 'name': name}), encoding="utf-8")
        meta = {k: x for k, x in _record(ring).items() if k not in ('points', 'properties')}
        meta.update(name=name, display_level=polygon_lod.OVERVIEW_LEVEL,
                    display_points=polygon_lod.decimate(ring, 2.0 ** polygon_lod.OVERVIEW_LEVEL).tolist())
        pt.all_polygons[name] = {fp: polygon_lod.LazyPolygonRecord(meta, str(side))}
    pt._poly_norm_index_invalid = True
    go, real = threading.Event(), polygon_lod.read_sidecar
    monkeypatch.setattr(polygon_lod, "read_sidecar", lambda p: (go.wait(10), real(p))[1])
    try:
        pt.load_polygons(v, v.image_data)
        items = {i.name: i for i in v.get_all_polygons() if i.name in names}
        w = v._image.pixmap().width()
        v.resetTransform()
        v.scale(6 * 256 / w, 6 * 256 / w)
        v.centerOn(v._image)
        looks, search = [], v._scene.items
        v._scene.items = lambda *a: (looks.append(a), search(*a))[1]
        coarse = {n: i.polygon.count() for n, i in items.items()}
        for _ in range(20):
            assert pt._refine_visible_polygon_lod(v) is True
        assert len(looks) == 1, f"all crowns in view were looked for {len(looks)} times while their files were read"
        waiting = [it for it, _src in v._lod_left[1]]
        seen = [n for n, i in items.items() if i in waiting]
        assert seen
        v._scene.removeItem(items[seen[0]])             # deleted meanwhile
        go.set()
        end = time.time() + 10
        while pt._refine_visible_polygon_lod(v):
            assert time.time() < end
            time.sleep(0.005)
        assert len(looks) == 1
        assert all(items[n].polygon.count() == 400 for n in seen[1:]) and items[seen[0]].polygon.count() == coarse[seen[0]]
        # another view, and a new polygon in the same one: all are looked at again
        v.scale(1.1, 1.1)
        pt._refine_visible_polygon_lod(v)
        assert len(looks) == 2
        v._lod_refined_sig = v._view_signature()
        v.add_polygon_to_scene(_crown(20, 20), name="new")
        assert v._lod_refined_sig is None and v._lod_left is None
    finally:
        go.set()
        for name in names:
            pt.all_polygons.pop(name, None)
        pt._poly_norm_index_invalid = True


def test_refining_stops_when_the_view_moves_on(v, monkeypatch):
    runs = []
    v.set_lod_refine_callback(lambda w: (runs.append(w), True)[1])
    v._run_lod_refine()
    v._continue_lod_refine()
    assert len(runs) == 2
    v.scale(1.2, 1.2)
    v._continue_lod_refine()
    assert len(runs) == 2, "it went on in a view that is gone, while the wheel was still turning"
    v._lod_continue_timer.stop()
