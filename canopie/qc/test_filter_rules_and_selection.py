"""
Filter & Color rules: property / value suggestions, hidden attributes, speed;
selection that survives zooming out; the last_modified stamp.

* PolygonAttributeIndex: every polygon's properties plus hidden area,
  perimeter, last_modified (area_px / perimeter_px always computed). A lazily
  loaded crown is read from its file WITHOUT touching the live record, and an
  entry is reused until the polygon changes -- the second Apply reads nothing.
* The catalog suggests property names (hidden first) and values: the
  commonest labels, or min / quartiles / max for numbers.
* RuleRow builds valid expressions (names with spaces -> props["..."],
  contains, numbers vs text) and parses saved ones back.
* Zoomed out, the tiles hide every item and Qt cannot select a hidden item:
  select_polygon_item shows it first, a selected item stays drawn over the
  tiles, and a deselected one goes back to them.
* ProjectTab stamps record["last_modified"] on every edit (dirty marking, the
  drag command) and the sidecar keeps it.
"""
import json
import os
import time

import numpy as np
import pytest
from PyQt5 import QtCore, QtGui, QtWidgets

from canopie.polygon_manager import (HIDDEN_FILTER_ATTRIBUTES, PolygonAttributeIndex,
                                     PolygonFilterWorker, RuleRow, sample_catalog)

pytestmark = [pytest.mark.polygons]

SQ = [(0, 0), (10, 0), (10, 10), (0, 10)]


def _rec(name, props=None, pts=SQ, **kw):
    d = {"name": name, "type": "polygon", "points": list(pts), "properties": dict(props or {})}
    d.update(kw)
    return d


# ------------------------------------------------------------------ index

def test_hidden_attributes_and_suggestions():
    snap = {"a": {"f.tif": _rec("a", {"species": "oleifera", "dbh": "35"})},
            "b": {"f.tif": _rec("b", {"species": "oleifera", "dbh": 12.0})},
            "c": {"f.tif": _rec("c", {"species": "ekmanii", "area": 999.0}, last_modified="2026-11-01 10:00:00")}}
    idx = PolygonAttributeIndex()
    entries, computed = idx.refresh(snap)
    ns_a = entries[("a", "f.tif")][1]
    assert ns_a["area"] == pytest.approx(100.0) and ns_a["perimeter"] == pytest.approx(40.0)
    assert ns_a["dbh"] == 35.0, "numeric text must compare as a number"
    assert entries[("c", "f.tif")][1]["area"] == 999.0, "a polygon's own area property wins"
    assert entries[("c", "f.tif")][1]["area_px"] == pytest.approx(100.0)
    assert entries[("c", "f.tif")][1]["last_modified"] == "2026-11-01 10:00:00"
    assert ("a", "f.tif") in computed and ("c", "f.tif") not in computed

    cat = idx.catalog()
    names = list(cat)
    for h in ("area", "perimeter", "last_modified"):
        assert h in names, f"hidden attribute {h!r} missing from the property list"
    assert names.index("area") < names.index("species"), "hidden attributes are listed first"
    assert cat["species"][0] == "oleifera", "the commonest label comes first"
    assert set(cat["species"]) == {"oleifera", "ekmanii"}
    assert cat["dbh"] == sorted(cat["dbh"]) and len(cat["dbh"]) == 5, "numbers: min, quartiles, max"


def test_lazy_crowns_are_read_from_file_without_touching_the_record(tmp_path):
    from canopie.polygon_lod import LazyPolygonRecord, dump_sidecar
    src = tmp_path / "g_img_polygons.json"
    dump_sidecar(str(src), {"points": SQ, "name": "g", "properties": {"species": "pine"},
                            "last_modified": "2026-10-10 08:00:00"})
    lazy = LazyPolygonRecord({"name": "g"}, str(src))
    entries, _ = PolygonAttributeIndex().refresh({"g": {"img.tif": lazy}})
    ns = entries[("g", "img.tif")][1]
    assert ns["species"] == "pine" and ns["area_px"] == pytest.approx(100.0)
    assert ns["last_modified"] == "2026-10-10 08:00:00"
    assert not lazy.is_materialised, "the live record was paged in by the index"


def test_second_apply_reads_nothing_and_is_fast(monkeypatch):
    snap = {f"g{i}": {"f.tif": _rec(f"g{i}", {"species": ["a", "b", "c"][i % 3], "dbh": i % 50})}
            for i in range(5000)}
    idx = PolygonAttributeIndex()
    rules = [{"expression": "species == 'b' and dbh > 20", "color": (1, 2, 3)}]

    def run():
        w = PolygonFilterWorker(snap, rules, index=idx)
        got = {}
        w.finished.connect(lambda sm, ca, zm: got.update(sm=sm))
        t0 = time.perf_counter()
        w.run()
        return got["sm"], time.perf_counter() - t0

    sm, _t_first = run()
    assert sum(1 for s in sm.values() if s["color"] is not None) == sum(
        1 for i in range(5000) if i % 3 == 1 and i % 50 > 20)
    import canopie.polygon_manager as pmod
    monkeypatch.setattr(pmod, "_area_perimeter", lambda pts: pytest.fail("geometry re-read on the 2nd Apply"))
    sm2, t_second = run()
    assert sm2.keys() == sm.keys()
    assert t_second < 1.0, f"re-applying a filter to 5000 polygons took {t_second:.2f}s"


def test_an_edited_polygon_is_re_indexed():
    rec = _rec("a", {"species": "oak"})
    idx = PolygonAttributeIndex()
    idx.refresh({"a": {"f": rec}})
    rec["properties"] = {"species": "pine"}            # edits replace the dict
    entries, _ = idx.refresh({"a": {"f": rec}})
    assert entries[("a", "f")][1]["species"] == "pine"


def test_sample_catalog_is_quick_and_has_the_hidden_names():
    allp = {f"g{i}": {"f.tif": _rec(f"g{i}", {"species": "x"})} for i in range(2000)}
    t0 = time.perf_counter()
    cat = sample_catalog(allp)
    assert time.perf_counter() - t0 < 0.5
    assert "area" in cat and "species" in cat


# ------------------------------------------------------------- rule editor

def test_rule_row_builds_and_parses_expressions(qapp):
    cat = {"area": [1.0, 5.0], "species": ["oleifera", "ekmanii"], "flower cover": [0.0, 50.0]}
    r = RuleRow(cat)
    r.prop.setEditText("species")
    r.op.setCurrentText("==")
    assert [r.value.itemText(i) for i in range(r.value.count())] == ["oleifera", "ekmanii"], (
        "the value list must suggest the property's labels")
    r.value.setEditText("oleifera")
    assert r.expression() == "species == 'oleifera'"

    r.prop.setEditText("flower cover")
    r.op.setCurrentText(">")
    r.value.setEditText("20")
    assert r.expression() == "props['flower cover'] > 20"

    r.prop.setEditText("species")
    r.op.setCurrentText("contains")
    r.value.setEditText("ole")
    assert r.expression() == "'ole' in str(species)"

    r2 = RuleRow(cat)
    r2.set_expression('species == "ekmanii"')
    assert (r2.prop.currentText(), r2.op.currentText(), r2.value.currentText()) == ("species", "==", "ekmanii")
    r2.set_expression("area > 5 and species == 'x'")
    assert r2.op.currentText() == "expr" and r2.expression() == "area > 5 and species == 'x'"


def test_rule_expressions_evaluate_against_the_index():
    snap = {"a": {"f": _rec("a", {"species": "oleifera", "flower cover": 60})},
            "b": {"f": _rec("b", {"species": "ekmanii", "flower cover": 5})}}
    for expr, want in (("props['flower cover'] > 20", {"a"}),
                       ("'ole' in str(species)", {"a"}),
                       ("perimeter > 39", {"a", "b"}),
                       ("last_modified >= ''", {"a", "b"})):
        w = PolygonFilterWorker(snap, [{"expression": expr, "color": (9, 9, 9)}])
        got = {}
        w.finished.connect(lambda sm, ca, zm: got.update(sm=sm))
        w.run()
        assert {g for (g, _f), s in got["sm"].items() if s["color"] is not None} == want, expr


def test_manager_rule_rows_use_suggestions_and_apply_does_not_save(qapp, monkeypatch):
    from canopie.polygon_manager import PolygonManager

    class _Owner(QtWidgets.QWidget):
        def __init__(self):
            super().__init__()
            self.all_polygons = {"a": {"f": _rec("a", {"species": "oleifera"})}}
            self.project_folder = None
            self.viewer_widgets = []

        def save_incremental(self, *a, **k):
            pytest.fail("Apply saved the project (it used to rewrite every polygon's area)")

    owner = _Owner()
    pm = PolygonManager(owner)
    pm._add_filter_rule_row("")
    editor = pm.filter_rules_table.cellWidget(0, 0)
    assert isinstance(editor, RuleRow)
    names = [editor.prop.itemText(i) for i in range(editor.prop.count())]
    assert "species" in names and "area" in names
    editor.prop.setEditText("species")
    editor.op.setCurrentText("==")
    editor.value.setEditText("oleifera")
    assert pm._collect_filter_rules()[0]["expression"] == "species == 'oleifera'"
    pm._on_filter_finished({("a", "f"): {"visible": True, "color": None}}, {("a", "f"): 100.0}, [])
    assert "area" not in owner.all_polygons["a"]["f"]["properties"], "computed area written into properties"
    # let the background index finish before tearing the dialog down
    t0 = time.time()
    while (pm._index_running or pm._active_filter_threads) and time.time() - t0 < 5:
        qapp.processEvents()
        time.sleep(0.01)
    assert not pm._index_running
    assert "species" in [editor.prop.itemText(i) for i in range(editor.prop.count())], (
        "the full index did not reach the rule row")
    pm.deleteLater()
    owner.deleteLater()
    qapp.processEvents()


# ------------------------------------------------- selection while zoomed out

@pytest.fixture
def zoomed_out_viewer(qapp, monkeypatch):
    from canopie.image_viewer import ImageViewer, _ZoomBar
    monkeypatch.setattr(_ZoomBar, "_zoom_sync_enabled", False)
    v = ImageViewer()
    v.resize(300, 300)
    pm = QtGui.QPixmap(4000, 4000)
    pm.fill(QtCore.Qt.gray)
    v._scene.clear()
    v._image = v._scene.addPixmap(pm)
    v._empty = False                       # as after a real image load
    v.polygons = []
    n = v._BATCH_MIN_POLYGONS + 10
    for i in range(n):
        x, y = 40 * (i % 90), 40 * (i // 90)
        v.add_polygon_to_scene(QtGui.QPolygonF([QtCore.QPointF(x, y), QtCore.QPointF(x + 20, y),
                                                QtCore.QPointF(x + 20, y + 20)]), name=f"p{i}")
    v.show()
    v.resetTransform()
    v.scale(0.02, 0.02)
    v._sync_polygon_batch()
    qapp.processEvents()
    assert v._batch_active, "precondition: zoomed out, tiles drawn"
    yield v
    v.hide()
    v._scene.clear()
    v.deleteLater()


def test_selecting_while_zoomed_out_works_and_survives(zoomed_out_viewer, qapp):
    v = zoomed_out_viewer
    it = v.get_all_polygons()[5]
    assert not it.isVisible()
    it.setSelected(True)
    assert not it.isSelected(), "Qt refuses to select a hidden item -- the reported bug"
    v.select_polygon_item(it, True)
    assert it.isSelected() and it.isVisible(), "selection while zoomed out did nothing"

    v.resetTransform()
    v._sync_polygon_batch()                # zoom in ...
    v.scale(0.02, 0.02)
    v._sync_polygon_batch()                # ... and out again
    assert it.isSelected(), "zooming out wiped the selection"

    it.setSelected(False)
    qapp.processEvents()
    assert not it.isVisible(), "a deselected crown must go back to the tile"


def test_polygon_manager_selects_zoomed_out_items(zoomed_out_viewer, qapp):
    from canopie.polygon_manager import PolygonManager

    class _Owner(QtWidgets.QWidget):
        all_polygons = {}
        viewer_widgets = []
    owner = _Owner()
    owner.viewer_widgets = [{"viewer": zoomed_out_viewer, "image_data": None}]
    pm = PolygonManager(owner)
    pm._select_group_in_viewers("p7", center=False)
    it = next(i for i in zoomed_out_viewer.get_all_polygons() if i.name == "p7")
    assert it.isSelected()
    pm.deleteLater()
    owner.deleteLater()


# ------------------------------------------------------------ last_modified

def test_edits_stamp_last_modified_and_the_sidecar_keeps_it(qapp, fixtures_ready, tmp_path):
    from .project_builder import build_project_tab
    pt = build_project_tab(str(tmp_path))
    g = next(iter(pt.all_polygons))
    fp = next(iter(pt.all_polygons[g]))
    rec = pt.all_polygons[g][fp]
    before = time.strftime("%Y-%m-%d %H:%M:%S")
    pt._mark_polygon_dirty(g, fp)
    assert rec.get("last_modified", "") >= before, "an edit did not stamp last_modified"
    payload = pt._sidecar_payload(g, fp, rec)
    assert payload.get("last_modified") == rec["last_modified"]
    assert "last_modified" not in (rec.get("properties") or {}), "it must stay out of the properties"


def test_index_cache_skips_unchanged_files_next_session(tmp_path, monkeypatch):
    """The first filter of a session used to parse every sidecar (BCI: ~4.8 s).
    The index keeps a small cache next to them, checked by mtime + size."""
    from canopie.polygon_lod import LazyPolygonRecord, dump_sidecar
    import canopie.polygon_lod as lod
    files = []
    for i in range(3):
        src = tmp_path / f"g{i}_img_polygons.json"
        dump_sidecar(str(src), {"points": SQ, "name": f"g{i}", "properties": {"species": f"sp{i}"}})
        files.append(src)
    snap = lambda: {f"g{i}": {"img.tif": LazyPolygonRecord({"name": f"g{i}"}, str(files[i]))} for i in range(3)}
    PolygonAttributeIndex().refresh(snap(), polygons_dir=str(tmp_path))
    assert (tmp_path / PolygonAttributeIndex.CACHE_NAME).exists()
    assert not list(tmp_path.glob("*_filter_index*_polygons.json")), "the cache must not look like a polygon file"

    real = lod.read_sidecar
    reads = []
    monkeypatch.setattr(lod, "read_sidecar", lambda p: reads.append(p) or real(p))
    entries, _ = PolygonAttributeIndex().refresh(snap(), polygons_dir=str(tmp_path))   # a new session
    assert reads == [], "unchanged polygon files were parsed again"
    assert entries[("g1", "img.tif")][1]["species"] == "sp1"

    time.sleep(0.02)
    dump_sidecar(str(files[1]), {"points": SQ, "name": "g1", "properties": {"species": "changed"}})
    os.utime(files[1], None)
    entries, _ = PolygonAttributeIndex().refresh(snap(), polygons_dir=str(tmp_path))
    assert [os.path.basename(p) for p in reads] == ["g1_img_polygons.json"], "only the changed file is read"
    assert entries[("g1", "img.tif")][1]["species"] == "changed"


# ------------------------------------- canvas clicks / remnants, zoomed out

def _crown_centre_on_screen(v, it):
    """The crown's centroid (a triangle's bbox centre lies ON its edge)."""
    pts = it.mapToScene(it.polygon)
    cx = sum(p.x() for p in pts) / len(pts)
    cy = sum(p.y() for p in pts) / len(pts)
    return v.mapFromScene(QtCore.QPointF(cx, cy))


def test_a_canvas_click_selects_a_crown_while_zoomed_out(zoomed_out_viewer, qapp):
    from PyQt5.QtTest import QTest
    v = zoomed_out_viewer
    z = v._batch_scale_threshold() * 0.9  # just zoomed out enough for the tiles
    v.resetTransform()
    v.scale(z, z)
    v._sync_polygon_batch()
    qapp.processEvents()
    assert v._batch_active
    by = {i.name: i for i in v.get_all_polygons()}
    a, b = by["p3"], by["p4"]                       # neighbours: both on screen
    v.centerOn(QtCore.QPointF(150, 10))
    qapp.processEvents()
    QTest.mouseClick(v.viewport(), QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, _crown_centre_on_screen(v, a))
    qapp.processEvents()
    assert a.isSelected() and a.isVisible(), "a click on a crown while zoomed out selected nothing"
    QTest.mouseClick(v.viewport(), QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, _crown_centre_on_screen(v, b))
    qapp.processEvents()
    assert b.isSelected() and not a.isSelected(), "a second click must move the selection"
    assert not a.isVisible(), "the deselected crown goes back to the tile"
    # a click between crowns still pans and selects nothing new
    gap = v.mapFromScene(QtCore.QPointF(30, 30))
    QTest.mouseClick(v.viewport(), QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, gap)
    assert [i for i in v.get_all_polygons() if i.isSelected()] == [b]


def test_ctrl_drag_selects_several_crowns_while_zoomed_out(zoomed_out_viewer, qapp):
    from PyQt5.QtTest import QTest
    v = zoomed_out_viewer
    z = v._batch_scale_threshold() * 0.9
    v.resetTransform()
    v.scale(z, z)
    v._sync_polygon_batch()
    assert v._batch_active
    v.centerOn(QtCore.QPointF(100, 30))
    qapp.processEvents()
    first = [i for i in v.get_all_polygons() if i.name in ("p0", "p1", "p2", "p3")]
    p0 = v.mapFromScene(QtCore.QPointF(-5, -5))
    p1 = v.mapFromScene(QtCore.QPointF(200, 35))   # one screen px ~ 8 scene units here
    QTest.mousePress(v.viewport(), QtCore.Qt.LeftButton, QtCore.Qt.ControlModifier, p0)
    for k in range(1, 6):
        q = p0 + (p1 - p0) * k / 5
        QtWidgets.QApplication.sendEvent(v.viewport(), QtGui.QMouseEvent(
            QtCore.QEvent.MouseMove, QtCore.QPointF(q), QtCore.Qt.NoButton, QtCore.Qt.LeftButton,
            QtCore.Qt.ControlModifier))
    QTest.mouseRelease(v.viewport(), QtCore.Qt.LeftButton, QtCore.Qt.ControlModifier, p1)
    qapp.processEvents()
    assert all(i.isSelected() for i in first), "Ctrl+drag while zoomed out did not select the crowns in the box"
    # Qt remembers the modifiers of the last mouse press: without a plain click,
    # keyboardModifiers() stays Ctrl and the next test's click adds to a selection
    QTest.mouseClick(v.viewport(), QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, p1)
    qapp.processEvents()
    assert QtWidgets.QApplication.keyboardModifiers() == QtCore.Qt.NoModifier


def test_ctrl_clicks_and_a_box_from_a_crown_while_zoomed_out(zoomed_out_viewer, qapp):
    """A crown already selected is drawn on its own over the tiles: with Ctrl it
    kept the mouse, and the next clicks went to it."""
    from PyQt5.QtTest import QTest
    v = zoomed_out_viewer
    z = v._batch_scale_threshold() * 0.9
    v.resetTransform()
    v.scale(z, z)
    v._sync_polygon_batch()
    v.centerOn(QtCore.QPointF(150, 30))
    qapp.processEvents()
    assert v._batch_active
    by = {i.name: i for i in v.get_all_polygons()}
    told = []
    v.polygon_click_listener = lambda it, viewer, additive: told.append((it.name, it.isSelected()))

    def click(name, mods=QtCore.Qt.ControlModifier):
        QTest.mouseClick(v.viewport(), QtCore.Qt.LeftButton, mods, _crown_centre_on_screen(v, by[name]))
        qapp.processEvents()
        assert v._scene.mouseGrabberItem() is None
        return sorted(n for n, i in by.items() if i.isSelected())
    assert click("p3") == ["p3"]
    assert click("p4") == ["p3", "p4"]
    assert click("p5") == ["p3", "p4", "p5"]
    assert click("p4") == ["p3", "p5"], "a second Ctrl+click must take the crown out"
    assert told == [("p3", True), ("p4", True), ("p5", True), ("p4", False)], "the lists were not told"
    assert click("p6", QtCore.Qt.NoModifier) == ["p6"]

    # a box that starts on the crown selected
    where = by["p6"].pos()
    a, b = _crown_centre_on_screen(v, by["p6"]), _crown_centre_on_screen(v, by["p3"])
    QTest.mousePress(v.viewport(), QtCore.Qt.LeftButton, QtCore.Qt.ControlModifier, a)
    for k in (.4, .8, 1.0):
        QtWidgets.QApplication.sendEvent(v.viewport(), QtGui.QMouseEvent(
            QtCore.QEvent.MouseMove, QtCore.QPointF(a + (b - a) * k), QtCore.Qt.NoButton, QtCore.Qt.LeftButton,
            QtCore.Qt.ControlModifier))
    QTest.mouseRelease(v.viewport(), QtCore.Qt.LeftButton, QtCore.Qt.ControlModifier, b)
    qapp.processEvents()
    assert {"p3", "p4", "p5", "p6"} <= {n for n, i in by.items() if i.isSelected()} and by["p6"].pos() == where
    click("p3", QtCore.Qt.NoModifier)       # (keyboardModifiers() back to none for the next test)


def test_a_deleted_crown_never_stays_in_the_tiles(zoomed_out_viewer, qapp):
    """THE remnant: the delete paths filtered viewer.polygons by p['name'],
    which is the LABEL for imported crowns, not the group the item is named
    by -- so the entry survived, the count never changed, the tiles were
    never rebuilt and kept drawing the deleted crown."""
    v = zoomed_out_viewer
    victim = v.get_all_polygons()[10]
    rec = next(r for r in v.polygons if r.get("item") is victim)
    rec["name"] = "a label, not the group"          # as on a shapefile import
    v._scene.removeItem(victim)                      # what the delete command does
    v.invalidate_polygon_batch()
    v._sync_polygon_batch()
    drawn = sum(len(t._polygons) for t in v._batch_tiles)
    assert drawn == len(v.get_all_polygons()), "a crown no longer in the scene is still in the tiles"


# ------------------------------------------- applied filter narrows the lists

def test_applied_filter_narrows_the_polygon_and_ml_lists(qapp, monkeypatch):
    """After Apply the Polygon Manager and ML lists show only the polygons the
    filter kept (coloured and visible; or visible when rules only hide); a
    polygon drawn afterwards still shows; Clear Filters shows all again."""
    from types import SimpleNamespace
    from canopie.polygon_list import PolygonList
    from canopie.polygon_manager import PolygonManager
    from canopie.machine_learning_manager import MachineLearningManager

    class _Owner(QtWidgets.QWidget):
        def __init__(self):
            super().__init__()
            self.all_polygons = {g: {"f": _rec(g)} for g in ("a", "b", "c", "d")}
            self.project_folder = None
            self.viewer_widgets = []
            self.ml_manager = None

    owner = _Owner()
    pm = PolygonManager(owner)
    owner.polygon_manager = pm
    refreshed = []
    owner.ml_manager = SimpleNamespace(refresh_polygon_groups=lambda: refreshed.append(1))
    pm.set_polygons(owner.all_polygons)

    def rows():
        return [pm.list_widget.item(i).data(QtCore.Qt.UserRole) for i in range(pm.list_widget.count())]

    ml = SimpleNamespace(parent=lambda: owner, polygons=PolygonList(owner, owner))

    def ml_rows():
        MachineLearningManager.populate_polygon_groups(ml)
        return ml.polygons.names()

    assert rows() == ["a", "b", "c", "d"] and pm.list_filter_label.isHidden()
    # a and c match (coloured), b doesn't, d matches but is hidden
    pm._on_filter_finished({("a", "f"): {"visible": True, "color": "#f00"},
                            ("b", "f"): {"visible": True, "color": None},
                            ("c", "f"): {"visible": True, "color": "#0f0"},
                            ("d", "f"): {"visible": False, "color": "#f00"}}, {}, [])
    assert rows() == ["a", "c"] and ml_rows() == ["a", "c"]
    assert "2 left out" in ml.polygons.count.text()
    assert refreshed, "the ML list was not refreshed"
    assert not pm.list_filter_label.isHidden() and "2 of 4" in pm.list_filter_label.text()

    # a polygon drawn after the filter is listed; the filter survives refreshes
    owner.all_polygons["e"] = {"f": _rec("e")}
    pm.set_polygons(owner.all_polygons)
    assert rows() == ["a", "c", "e"] and ml_rows() == ["a", "c", "e"]

    # rules that only hide: the visible ones are kept
    pm._on_filter_finished({("a", "f"): {"visible": False, "color": None},
                            ("b", "f"): {"visible": True, "color": None}}, {}, [])
    assert rows() == ["b", "c", "d", "e"]

    pm._clear_filters()
    assert rows() == ["a", "b", "c", "d", "e"] and ml_rows() == ["a", "b", "c", "d", "e"]
    assert pm.list_filter_label.isHidden()
    t0 = time.time()
    while (pm._index_running or pm._active_filter_threads) and time.time() - t0 < 5:
        qapp.processEvents()
        time.sleep(0.01)
    pm.deleteLater()
    owner.deleteLater()
    qapp.processEvents()


def test_what_a_filter_keeps():
    """PolygonFilter: kept = visible and, when some rule colours, coloured; a
    polygon the filter never saw is kept; any spelling of the image path."""
    import os
    from canopie.polygon_manager import PolygonFilter
    d = "C:\\d\\" if os.name == "nt" else "/d/"
    one, two, three = d + "one.tif", d + "two.tif", d + "three.tif"
    other = "C:/d/one.tif" if os.name == "nt" else "/d/./one.tif"       # the same file, spelled another way
    flt = PolygonFilter({("a", one): {"visible": True, "color": "#f00"},
                         ("a", two): {"visible": True, "color": None},
                         ("b", one): {"visible": False, "color": None},
                         ("c", one): {"visible": True, "color": "#0f0"}})
    assert flt.keeps("a", one) and flt.keeps("a", other)
    assert not flt.keeps("a", two), "not coloured while another rule colours"
    assert not flt.keeps("b", other) and flt.keeps("c", one)
    assert flt.keeps("new", one) and flt.keeps("a", three), "never seen: kept"
    assert flt.keeps("a") and not flt.keeps("b") and flt.dropped_groups == {"b"}
    polys = {"a": {one: 1, two: 2}, "b": {one: 3}, "d": {"x": 4}}
    assert flt.keep_polygons(polys) == {"a": {one: 1}, "d": {"x": 4}}
    # rules that only hide: the visible ones are kept
    only_hide = PolygonFilter({("a", "f"): {"visible": False, "color": None},
                               ("b", "f"): {"visible": True, "color": None}})
    assert not only_hide.keeps("a", "f") and only_hide.keeps("b", "f")


def _csv_rows(path):
    import csv
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def test_a_filter_holds_in_the_annotator_csv_export_and_the_ml_manager(qapp, fixtures_ready, tmp_path):
    """The polygons a Polygon Manager filter left out were still listed by
    the annotator and still exported (CSV, the ML manager's training and
    CSVs). Now everything goes by the filter -- and back when it is cleared."""
    from types import SimpleNamespace
    from canopie.annotator import Annotator
    from canopie.machine_learning_manager import MachineLearningManager
    from canopie.polygon_manager import polygon_filter
    from .project_builder import build_project_tab

    pt = build_project_tab(str(tmp_path))
    pt.analysis_options = {}
    fp = next(fp for fm in pt.all_polygons.values() for fp in fm)
    for g in ("__kept__", "__left_out__"):
        pt.all_polygons[g] = {fp: _rec(g, pts=[[0, 0], [10, 0], [10, 10]], root="1",
                                      coord_space="image", image_ref_size={"w": 100, "h": 100})}
    pm = pt.polygon_manager
    dlg = pt.annotator = Annotator(pt)
    dlg.show()                          # (refreshes itself when shown)
    qapp.processEvents()
    from canopie.annotator import norm_fp
    assert {("__kept__", norm_fp(fp)), ("__left_out__", norm_fp(fp))} <= set(dlg._tree_rows)

    pm._on_filter_finished({("__kept__", fp): {"visible": True, "color": None},
                            ("__left_out__", fp): {"visible": False, "color": None}}, {}, [])
    flt = polygon_filter(pt)
    assert flt is not None and not flt.keeps("__left_out__", fp)
    # the annotator lists it no more (refreshed by the filter itself)
    assert ("__left_out__", norm_fp(fp)) not in dlg._tree_rows
    assert ("__kept__", norm_fp(fp)) in dlg._tree_rows
    # the ML manager trains on and exports only what was kept
    snap = MachineLearningManager._snapshot_polygons_by_group(SimpleNamespace(parent_tab=pt),
                                                              ["__kept__", "__left_out__"])
    assert set(snap) == {"__kept__"}
    # CSV export: the polygon left out has no row; the others are all there
    out = pt.save_polygons_to_csv(options={"processing_params": ("sequential", 1, False)})
    ids = {r.get("Object ID") for r in _csv_rows(out)}
    assert "__kept__" in ids and "__left_out__" not in ids
    assert pt._csv_filter_left_out == 1

    # cleared while the annotator is hidden: it is not rebuilt then (1-2 s on a
    # large project) but when it is shown again
    dlg.hide()
    pm._clear_filters()
    assert polygon_filter(pt) is None
    assert ("__left_out__", norm_fp(fp)) not in dlg._tree_rows
    dlg.show()                          # (shown again)
    qapp.processEvents()
    assert ("__left_out__", norm_fp(fp)) in dlg._tree_rows
    snap = MachineLearningManager._snapshot_polygons_by_group(SimpleNamespace(parent_tab=pt),
                                                              ["__kept__", "__left_out__"])
    assert set(snap) == {"__kept__", "__left_out__"}
    dlg.close()
    dlg.deleteLater()
    qapp.processEvents()


def test_the_rows_of_the_polygons_in_view_are_marked(zoomed_out_viewer, qapp):
    """The Polygon Manager marks (bold, tinted) the rows of the polygons on
    screen in the viewers, at their pan and zoom, without moving the list."""
    from canopie.polygon_manager import PolygonManager
    v = zoomed_out_viewer

    class _Owner(QtWidgets.QWidget):
        def __init__(self):
            super().__init__()
            self.all_polygons = {it.name: {"f": _rec(it.name)} for it in v.get_all_polygons()}
            self.project_folder = None
            self.viewer_widgets = [{"viewer": v}]
            self.ml_manager = None

    owner = _Owner()
    pm = PolygonManager(owner)
    owner.polygon_manager = pm
    pm.cb_in_view.setChecked(True)
    pm.set_polygons(owner.all_polygons)
    lw = pm.list_widget

    def marked():
        return {lw.item(i).data(QtCore.Qt.UserRole) for i in range(lw.count()) if lw.item(i).font().bold()}

    pm._watch_views()
    assert marked() == set(owner.all_polygons), "zoomed out: every polygon is in view"
    # zoomed in on a corner: only the polygons there
    v.resetTransform()
    v.centerOn(60, 60)
    qapp.processEvents()
    r = v.mapToScene(v.viewport().rect()).boundingRect()
    want = {it.name for it in v.get_all_polygons()
            if it.mapRectToScene(it.polygon.boundingRect()).intersects(r)}
    assert 0 < len(want) < len(owner.all_polygons)
    lw.scrollToBottom()
    scroll = lw.verticalScrollBar().value()
    pm._watch_views()
    assert marked() == want
    assert lw.verticalScrollBar().value() == scroll, "the list was moved"
    one = next(lw.item(i) for i in range(lw.count()) if lw.item(i).data(QtCore.Qt.UserRole) in want)
    assert one.background().color() != QtGui.QColor(QtCore.Qt.white) and one.background().style() != QtCore.Qt.NoBrush
    assert f"({len(want):,})" in pm.cb_in_view.text()
    # the outline's pen does not count: a pen wider than the polygons (a
    # reduced preview) once put every polygon in every view
    for it in v.get_all_polygons():
        it.sceneBoundingRect = lambda: QtCore.QRectF(-1e6, -1e6, 2e6, 2e6)
    pm._in_view_cache.clear()
    pm._in_view_key = None
    pm._watch_views()
    assert marked() == want
    # the list built again (a save, a filter) keeps the marks
    pm._cached_list_key = None
    pm.set_polygons(owner.all_polygons)
    assert marked() == want
    # off: nothing marked; on again: marked again
    pm.cb_in_view.setChecked(False)
    assert marked() == set()
    pm.cb_in_view.setChecked(True)
    pm._in_view_key = None
    pm._watch_views()
    assert marked() == want
    pm.deleteLater()
    owner.deleteLater()
    qapp.processEvents()


def test_the_list_can_hold_only_the_polygons_in_view(zoomed_out_viewer, qapp, monkeypatch):
    """List only the polygons in view (Polygon Manager and Configuration
    menu): the rows of the polygons off screen are hidden, the list follows
    pan and zoom, actions on the selection act on the rows listed, and a
    polygon clicked in a viewer is listed at once."""
    from types import SimpleNamespace
    import canopie.polygon_manager as pmod
    from canopie.main_window import MainWindow
    from canopie.polygon_manager import PolygonManager
    saved = {"on": False}                     # (the user's own QSettings are left alone)
    monkeypatch.setattr(pmod, "list_in_view_only_setting", lambda: saved["on"])
    monkeypatch.setattr(pmod, "set_list_in_view_only_setting", lambda on: saved.update(on=bool(on)))
    v = zoomed_out_viewer

    class _Owner(QtWidgets.QWidget):
        def __init__(self):
            super().__init__()
            self.all_polygons = {it.name: {"f": _rec(it.name)} for it in v.get_all_polygons()}
            self.all_polygons["elsewhere"] = {"other.tif": _rec("elsewhere")}   # on no image shown
            self.project_folder = None
            self.viewer_widgets = [{"viewer": v}]
            self.ml_manager = None

    owner = _Owner()
    pm = PolygonManager(owner)
    owner.polygon_manager = pm
    assert not pm.cb_list_in_view.isChecked(), "off unless chosen"
    pm.set_polygons(owner.all_polygons)
    lw = pm.list_widget

    def listed():
        return {lw.item(i).data(QtCore.Qt.UserRole) for i in range(lw.count()) if not lw.isRowHidden(i)}

    # chosen from the Configuration menu: before the viewers are looked at, every row stays
    MainWindow.set_list_in_view_only(SimpleNamespace(tab_widget=SimpleNamespace(
        count=lambda: 1, widget=lambda i: owner)), True)
    assert pm.cb_list_in_view.isChecked() and saved["on"]
    assert listed() == set(owner.all_polygons)
    # zoomed out: every polygon of the image shown, not the one on another image
    pm._in_view_key = None
    pm._watch_views()
    drawn = {it.name for it in v.get_all_polygons()}
    assert listed() == drawn
    assert f"({len(drawn):,} of {len(owner.all_polygons):,})" in pm.cb_list_in_view.text()
    # zoomed in on a corner: only the polygons there
    v.resetTransform()
    v.centerOn(60, 60)
    qapp.processEvents()
    r = v.mapToScene(v.viewport().rect()).boundingRect()
    want = {it.name for it in v.get_all_polygons()
            if it.mapRectToScene(it.polygon.boundingRect()).intersects(r)}
    assert 0 < len(want) < len(drawn)
    pm._watch_views()
    assert listed() == want
    # the root's polygons are all selected on navigation; the actions take the rows listed
    lw.selectAll()
    assert set(pm.get_selected_polygon_groups()) == want
    # the list built again (a save, a filter) keeps listing only those
    pm._cached_list_key = None
    pm.set_polygons(owner.all_polygons)
    assert listed() == want
    # a polygon clicked in a viewer is listed at once (the timer looks every 300 ms)
    off = sorted(drawn - want)[0]
    pm.highlight_group(off)
    assert off in listed() and off in pm.get_selected_polygon_groups()
    # unticked in the manager: every row again, and the choice is kept
    pm.cb_list_in_view.setChecked(False)
    assert listed() == set(owner.all_polygons) and not saved["on"]
    assert lw.count() == len(owner.all_polygons)
    pm.deleteLater()
    owner.deleteLater()
    qapp.processEvents()
