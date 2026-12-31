"""Refresh Viewer (E) in a project with many crowns: what it writes, whose crowns it draws first, what they look like."""
import json
import os
import shutil

import numpy as np
import pytest
from PyQt5 import QtCore, QtGui

from .. import polygon_lod
from .. import project_tab as PT
from .test_layer_values import record
from .test_remove_image import H, W, photos
from .test_root_mapping import app, pixels, plain  # noqa: F401 (app: a fixture)
from .test_viewer_layers_screen import save_in, screen  # noqa: F401 (screen: a fixture)

pytestmark = [pytest.mark.viewer, pytest.mark.polygons, pytest.mark.io]

N = 60


def ring(i):
    t = np.linspace(0, 2 * np.pi, 150, endpoint=False)
    return np.stack([11 + 10.5 * (i % 10) + 4.5 * np.cos(t), 9 + 14 * (i // 10) + 5 * np.sin(t)], axis=1)


@pytest.fixture
def saved(screen, tmp_path, monkeypatch):
    """Two images of one root, 60 crowns on each, saved and opened again (a crown's file is read when it is needed):
    (tab, the folder of the crowns, wait until all is on screen)."""
    a, b = photos(tmp_path / "f", "a.png", "b.png")
    screen.open(a, b)
    screen.pt.all_polygons = {f"c{i:02d}": {fp: record(f"c{i:02d}", ring(i), (W, H), root="1", properties={"n": i})
                                            for fp in (a, b)} for i in range(N)}
    screen.pt._poly_norm_index_invalid = True
    save_in(screen, tmp_path / "project", monkeypatch)
    pt = screen.new_tab()
    pt.load_project(str(tmp_path / "project"))

    def ready():
        screen.pump(0.05)
        screen.loaded("a.png", "b.png")
        assert screen.pump(10, lambda: all(len(v.polygons) == N for v in screen.viewers().values())
                           and not getattr(pt, "_chunk_draw_timers", None))
    ready()
    # (not "none has been read": half a second after they are drawn, the exact outlines of these are)
    assert all(isinstance(r, polygon_lod.LazyPolygonRecord) for m in pt.all_polygons.values() for r in m.values()), "precondition"
    return pt, tmp_path / "project" / "polygons", ready


def crown(screen, image, name):
    return next(i for i in screen.viewers()[image].get_all_polygons() if i.name == name)


def test_a_refresh_writes_what_was_changed_and_nothing_else(saved, screen):
    """Each refresh wrote the files of all crowns that had been read (those zoomed on) and the overview of every polygon of
    the project: 5 s before the image came back, with 32,770 of them."""
    pt, folder, ready = saved

    def files():
        # (the overview is written under another name first, by a thread: that one can be gone the next moment)
        return {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in folder.iterdir() if p.suffix != ".tmp"}
    for g in ("c00", "c01", "c02"):
        for r in pt.all_polygons[g].values():
            assert len(r["points"]) == 150 and r.is_materialised
    before = files()
    assert len(before) == 2 * N + 1
    pt.refresh_viewer()
    ready()
    assert files() == before
    # one is moved: its file is written, not those of the crowns only read
    v, it = screen.viewers()["a.png"], crown(screen, "a.png", "c01")
    pt._upgrade_item_to_full_geometry(v, it)
    it.setPos(it.pos() + QtCore.QPointF(3, 2))
    it.polygon_modified.emit()
    pt.refresh_viewer()
    after = files()
    assert {n for n in after if after[n] != before.get(n)} == {"c01_a_polygons.json"}
    moved = np.array(json.loads(after["c01_a_polygons.json"][1])["points"])
    assert np.allclose(moved, ring(1) + (3, 2), atol=1e-6)
    ready()
    at = crown(screen, "a.png", "c01").polygon.boundingRect().center()
    assert (at.x(), at.y()) == pytest.approx(tuple(ring(1).mean(axis=0) + (3, 2)), abs=0.3)
    # the overview comes later, by itself
    pt._overview_timer.start(10)
    assert screen.pump(10, lambda: files()["_overview.json"] != before["_overview.json"])
    pt._overview_future.result(10)
    entry, = [e for e in polygon_lod.read_overview(str(folder))[1] if e["g"] == "c01" and e["f"].endswith("a.png")]
    assert np.allclose(np.mean(entry["p"], axis=0), ring(1).mean(axis=0) + (3, 2), atol=0.3)
    # ... and nothing more
    now = files()
    pt.refresh_viewer()
    ready()
    screen.pump(0.1)
    assert files() == now and not pt._overview_timer.isActive()


def test_a_change_is_there_when_the_project_is_opened_before_the_overview_was_written(saved, screen):
    pt, folder, ready = saved
    v, it = screen.viewers()["b.png"], crown(screen, "b.png", "c42")
    pt._upgrade_item_to_full_geometry(v, it)
    it.setPos(it.pos() + QtCore.QPointF(-4, 1))
    it.polygon_modified.emit()
    pt.refresh_viewer()
    pt._overview_timer.stop()                      # (CanoPie closed at once)
    ready()
    pt = screen.new_tab()
    pt.load_project(str(folder.parent))
    screen.pump(0.05)
    screen.loaded("a.png", "b.png")
    assert screen.pump(10, lambda: all(len(v.polygons) == N for v in screen.viewers().values()))
    at = crown(screen, "b.png", "c42").polygon.boundingRect().center()
    assert (at.x(), at.y()) == pytest.approx(tuple(ring(42).mean(axis=0) + (-4, 1)), abs=0.3)


def test_another_project_opened_in_the_tab_gets_nothing_of_the_first(saved, screen, monkeypatch):
    """For a moment its folder is the new project's and its polygons are still those of the first: what waits to be
    written then belongs to the first."""
    pt, folder, ready = saved
    other = folder.parent.parent / "other"
    shutil.copytree(folder.parent, other)
    file = other / "polygons" / "c05_a_polygons.json"
    data = json.loads(file.read_text(encoding="utf-8"))
    file.write_text(json.dumps({**{k: v for k, v in data.items() if k != "lod"},
                                "points": (ring(5) + (0, 30)).tolist()}), encoding="utf-8")
    os.remove(other / "polygons" / "_overview.json")
    screen.new_tab().load_project(str(other))
    screen.pump(0.05)
    screen.loaded("a.png", "b.png")
    before = {p.name: p.read_bytes() for p in (other / "polygons").iterdir()}
    assert "_overview.json" in before
    # in the first one a crown is moved and saved, and another a moment before the second project is opened
    for i, name in enumerate(("c05", "c06")):
        it = next(i for v in (r["viewer"] for r in pt.viewer_widgets) if v.image_data.filepath.endswith("a.png")
                  for i in v.get_all_polygons() if i.name == name)
        pt._upgrade_item_to_full_geometry(it.scene().views()[0], it)
        it.setPos(it.pos() + QtCore.QPointF(2, 1))
        it.polygon_modified.emit()
        if not i:
            pt.save_polygons_to_json(root_name=pt.root_names[pt.current_root_index])
            assert pt._overview_timer.isActive()
    pt._save_dirty_timer.start(60000)

    def in_between(*a):                             # (called when the folder is the new one: now both are due)
        assert pt.project_folder == str(other) and len(pt.all_polygons) == N
        pt._overview_timer.start(0)
        pt._save_dirty_timer.start(0)
        due.append(True)
    due = []
    monkeypatch.setattr(pt, "_restore_annotator", in_between)
    pt.load_project(str(other))
    assert due == [True]
    if getattr(pt, "_overview_future", None):
        pt._overview_future.result(10)
    assert {p.name: p.read_bytes() for p in (other / "polygons").iterdir()} == before
    of = lambda name: np.array(json.loads((folder / f"{name}_a_polygons.json").read_text(encoding="utf-8"))["points"])
    assert np.allclose(of("c05"), ring(5) + (2, 1), atol=1e-6) and np.allclose(of("c06"), ring(6) + (2, 1), atol=1e-6)
    rec = next(r for fp, r in pt.all_polygons["c05"].items() if fp.endswith("a.png"))
    assert np.allclose(np.mean(rec["points"], axis=0), ring(5).mean(axis=0) + (0, 30), atol=1e-6)


def test_the_windows_get_their_crowns_one_after_the_other(saved, screen, monkeypatch):
    """Eight windows of 2,400 crowns were drawn side by side: all of them stood empty until the last second. The one under
    the mouse is first."""
    pt, _folder, ready = saved
    monkeypatch.setattr(PT.ProjectTab, "_CHUNK_DRAW_MIN", 20)
    monkeypatch.setattr(PT.ProjectTab, "_CHUNK_DRAW_SIZE", 10)
    order, full, real = [], [], PT.ProjectTab.load_polygons

    def load(self, viewer, image_data, *a, **k):
        if k.get("only_groups"):
            order.append(os.path.basename(image_data.filepath))
            full.append([n for n, v in screen.viewers().items() if len(v.polygons) == N and not v._batch_hold])
        return real(self, viewer, image_data, *a, **k)
    monkeypatch.setattr(PT.ProjectTab, "load_polygons", load)
    for first, second in (("b.png", "a.png"), ("a.png", "b.png")):
        v = screen.viewers()[first]
        at = v.mapToGlobal(v.rect().center())
        monkeypatch.setattr(QtGui.QCursor, "pos", staticmethod(lambda *a, at=at: at))
        order.clear()
        full.clear()
        pt.refresh_viewer()
        ready()
        # (the other may have been asked for first: one slice)
        assert sorted(order) == ["a.png"] * 6 + ["b.png"] * 6 and order.index(first) <= 1, order
        assert order[order.index(first):][:6] == [first] * 6 and full[-1] == [first], order
        assert all(i.isVisible() for v in screen.viewers().values() for i in v.get_all_polygons())
        assert not pt._draws_waiting


def test_a_window_that_leaves_the_queue_passes_its_turn_on(saved, screen, monkeypatch):
    pt, _folder, ready = saved
    monkeypatch.setattr(PT.ProjectTab, "_CHUNK_DRAW_MIN", 20)
    monkeypatch.setattr(PT.ProjectTab, "_CHUNK_DRAW_SIZE", 10)
    monkeypatch.setattr(QtGui.QCursor, "pos", staticmethod(lambda *a: QtCore.QPoint(-9999, -9999)))
    pt.refresh_viewer()
    assert screen.pump(10, lambda: len(getattr(pt, "_poly_chunk_stops", None) or ()) == 2)
    drawing = next(v for t, v in pt._draws_waiting if t.isActive())
    pt._end_chunked_poly_load(drawing)
    assert len(pt._draws_waiting) == 1 and pt._draws_waiting[0][0].isActive()
    assert screen.pump(10, lambda: not pt._chunk_draw_timers)
    other, = [v for v in screen.viewers().values() if v is not drawing]
    assert len(other.polygons) == N > len(drawing.polygons) and not pt._draws_waiting
    assert all(i.isVisible() for v in (other, drawing) for i in v.get_all_polygons())
    pt.refresh_viewer()
    ready()


def test_the_filters_colours_are_on_crowns_drawn_in_slices(saved, screen, monkeypatch):
    pt, _folder, ready = saved
    monkeypatch.setattr(PT.ProjectTab, "_CHUNK_DRAW_MIN", 20)
    monkeypatch.setattr(PT.ProjectTab, "_CHUNK_DRAW_SIZE", 10)
    fps = [r["image_data"].filepath for r in pt.viewer_widgets]
    green = QtGui.QColor("#00ff00")
    pt.polygon_manager._last_filter_style_map = {
        (f"c{i:02d}", fp): {"visible": i % 3 > 0, "color": green if i % 3 == 1 else None} for i in range(N) for fp in fps}
    pt.refresh_viewer()
    ready()
    for v in screen.viewers().values():
        for it in v.get_all_polygons():
            i = int(it.name[1:])
            assert it.isVisible() == (i % 3 > 0) and (it.current_color == green) == (i % 3 == 1), it.name


@pytest.mark.parametrize("sliced", [False, True])
def test_only_crowns_wholly_outside_the_image_are_left_out(saved, screen, monkeypatch, sliced):
    pt, _folder, ready = saved
    if sliced:
        monkeypatch.setattr(PT.ProjectTab, "_CHUNK_DRAW_MIN", 2)
        monkeypatch.setattr(PT.ProjectTab, "_CHUNK_DRAW_SIZE", 1)
    fp = next(r["image_data"].filepath for r in pt.viewer_widgets if r["image_data"].filepath.endswith("a.png"))
    box = lambda x0, y0, x1, y1: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    put = {"over the edge": (box(-5, 10, 5, 20), True), "larger than it": (box(-9, -9, W + 9, H + 9), True),
           "a corner": (box(W - 1, H - 1, W + 8, H + 8), True), "its frame": (box(0, 0, W, H), True),
           "left of it": (box(-9, 10, -1, 20), False), "touching": (box(-9, 10, 0, 20), False),
           "below": (box(10, H, 20, H + 9), False), "right": (box(W + 1, 5, W + 9, 9), False)}
    pt.all_polygons = {g: {fp: record(g, r, (W, H), root="1")} for g, (r, _in) in put.items()}
    pt._poly_norm_index_invalid = True
    v = screen.viewers()["a.png"]
    v.clear_polygons()
    pt._schedule_polygons_for_viewer(v, v.image_data, delay_ms=0)
    assert screen.pump(10, lambda: len(v.polygons) and not getattr(pt, "_chunk_draw_timers", None))
    assert sorted(i.name for i in v.get_all_polygons()) == sorted(g for g, (_r, inside) in put.items() if inside)


@pytest.mark.parametrize("how", ["quick save", "Ctrl+Q", "next root", "Save Project"])
def test_two_images_of_one_name_keep_their_crowns(app, how):
    """The file of a crown has the name of its image, not of its folder: only the overview says which of the two it is on.
    It is written later than the files now, and a crown changed on the first image was on the second at the next opening."""
    x, other = pixels(app.images("a", "x.tif") + app.images("b", "x.tif"))

    def crown(name, size):
        return record(name, [(2, 2), (size, 2), (size, size)], (24, 24), root="1")

    def opened(sizes):
        t = app.opened()
        assert {name: plain(files) for name, files in t.all_polygons.items() if files} == {n: plain([x]) for n in sizes}
        assert {name: rec["points"][1][0] for name, files in t.all_polygons.items() for rec in files.values()} == sizes
        return t

    t = app.picked([x, other], 1)
    t.project_folder = app.project
    t.map_matching_roots()
    t.all_polygons = {name: {x: crown(name, 9)} for name in "abc"}
    app.saved(t)
    sizes = dict.fromkeys("abc", 9)
    for size, names in (11, "a"), (13, "abc"), (15, "abc" if how == "quick save" else "abcd"):
        t = opened(sizes)                       # (one changed file is read by itself; after many changes, all are)
        key, = t.all_polygons["a"]
        for name in names:                      # ("d" is new. A quick save alone does not tell its image: older)
            t.all_polygons.setdefault(name, {})[key] = crown(name, size)
            t._mark_polygon_dirty(name, key)
            sizes[name] = size
        t._poly_norm_index_invalid = True
        t.image_data_groups["Root1"] = [key]    # (on the screen)
        {"quick save": t._flush_dirty_polygons, "Ctrl+Q": t.save_incremental, "Save Project": t.save_polygons_to_json,
         "next root": lambda: t.save_polygons_to_json("Root1")}[how]()
        if getattr(t, "_overview_future", None):
            t._overview_future.result(10)
    opened(sizes)
