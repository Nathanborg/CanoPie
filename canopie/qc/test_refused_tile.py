"""A part of an image that cannot be read: exports and statistics name the polygons they left out, Inspect asks once.

A server on 127.0.0.1 answers 503 to every request that touches the bytes of one tile (no internet). The polygon on it
was missing in the CSV without a word, in the ML Manager's CSV, the shapefile's statistics and Polygon Stats as well,
and one click of Inspect asked for the tile again and again, without an end."""
import copy
import csv
import os
import re
import threading
import time
import types

import numpy as np
import pytest
import tifffile
from PyQt5 import QtCore, QtWidgets

from .. import lazy_analysis as LA
from .. import machine_learning_manager as ML
from .. import project_tab as PT
from .. import raster_reader as rr
from .. import remote_raster as rm
from .. import remote_tiles as rt
from . import test_layer_values as TL
from .test_layer_inspect_and_table import Table
from .test_remote_cog import _clear_analysis_caches, _RangeHandler, _start_server, _write_pyramid
from .test_remote_tiles import _Arcgis, arcgis, pointer  # noqa: F401 (two fixtures)
from .test_viewer_layers_screen import screen  # noqa: F401 (a fixture)

pytestmark = [pytest.mark.extraction, pytest.mark.io, pytest.mark.viewer]

W, H, TILE = 1300, 1000, 256
#: the ways of the export window: (processing mode, workers, in the background)
WAYS = {"file by file": ("multiprocessing", 1, False), "polygon by polygon": ("sequential", 1, False),
        "in parallel": ("threading", 2, False), "in the background": ("multiprocessing", 1, True)}
REFUSED = "HTTP 503 Service Unavailable"
NO_B = f"1 polygon has no rows:\nb in flight.cogref: {REFUSED}"


class Refusing(_RangeHandler):
    def do_GET(self):
        m, (first, end) = re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers.get("Range") or ""), self.server.refused
        if not m or int(m.group(1)) >= end or int(m.group(2)) < first or len(self.server.asked) >= self.server.most:
            return super().do_GET()
        self.server.asked.append(m.group(0))
        self.server.go.wait(20)
        self.send_response(503)
        self.send_header("Content-Length", "0")
        self.end_headers()


def forget(tab):
    """What was read before is no longer in memory."""
    rr.clear_reader_cache()
    rm.clear_sources()
    _clear_analysis_caches(tab)


class Flight:
    """An image on a server that refuses the tile under a pixel."""
    size = W, H

    def __init__(self, folder):
        self.pixels = np.random.default_rng(1).integers(1, 250, (H, W, 3), np.uint8)
        path = str(folder / "flight.tif")
        _write_pyramid(path, self.pixels, TILE)
        self.srv, self.ref = _start_server(folder), str(folder / "flight.cogref")
        self.srv.RequestHandlerClass, self.srv.refused, self.srv.asked = Refusing, (0, 0), []
        self.srv.go, self.srv.most = threading.Event(), 9999       # (so many requests are refused)
        self.srv.go.set()
        rm.write_pointer(self.ref, self.srv.base + "flight.tif", size=os.path.getsize(path))
        with tifffile.TiffFile(path) as t:
            self.bytes = [(at, at + n) for at, n in zip(t.pages[0].dataoffsets, t.pages[0].databytecounts)]

    def refuse(self, tab, x=None, y=None):
        """Refuse the tile under this pixel, or none."""
        self.srv.refused = (0, 0) if x is None else self.bytes[y // TILE * -(-W // TILE) + x // TILE]
        forget(tab)


@pytest.fixture(autouse=True)
def _no_pauses(monkeypatch):
    """A request that is refused is made again three times, here without the pauses between them."""
    monkeypatch.setattr(rm._session().adapters["http://"].max_retries, "backoff_factor", 0)


@pytest.fixture
def flight(tmp_path):
    (tmp_path / "server").mkdir()
    f = Flight(tmp_path / "server")
    yield f
    f.srv.go.set()
    f.srv.shutdown()
    f.srv.server_close()
    rr.clear_reader_cache()
    rm.clear_sources()


def square(name, x, y, n=60, ref=(W, H)):
    return TL.record(name, [[x, y], [x + n, y], [x + n, y + n], [x, y + n]], ref)


def three(tab, flight):
    """Three polygons on the image; b lies on the tile under (620, 620), which is refused."""
    places = {"a": (40, 40), "b": (600, 600), "c": (1100, 100)}
    tab.all_polygons = {name: {flight.ref: square(name, *at)} for name, at in places.items()}
    tab._poly_norm_index_invalid = True
    flight.refuse(tab, 620, 620)


def boxes(screen, monkeypatch):
    """The boxes that come up from now on: [(kind, text)], the same list for all of a test."""
    seen = screen.__dict__.setdefault("boxes", [])
    seen.clear()
    for kind in ("information", "warning", "critical"):
        monkeypatch.setattr(QtWidgets.QMessageBox, kind, staticmethod(
            lambda _w, _title, text, *a, kind=kind: seen.append((kind, text))))
    return seen


def exported(screen, tmp_path, monkeypatch, way):
    """(the polygons in the CSV, what the user is told at the end) of an export in one of the WAYS."""
    pt, seen = screen.pt, boxes(screen, monkeypatch)
    (tmp_path / "project").mkdir(exist_ok=True)
    pt.project_folder, pt.project_name = str(tmp_path / "project"), "project"
    manager = PT.ExportManagerDialog()
    monkeypatch.setattr(manager, "show", lambda: None)
    monkeypatch.setattr(manager, "raise_", lambda: None)
    monkeypatch.setattr(PT.ExportManagerDialog, "get_instance", classmethod(lambda cls, *a: manager))
    path = pt.save_polygons_to_csv(options=dict(TL.STATS, processing_params=WAYS[way]))
    if path is None:
        job, = manager._exports.values()
        assert screen.pump(60, lambda: job["completed"])
        job["worker"].wait()
        path = job["output_path"]
        assert job["status_label"].wordWrap()                 # (a long line would end at the edge of the window)
        seen.append(("", re.sub(r"\d+ columns", "N columns", job["status_label"].text())))
    told = [text for _kind, text in seen]
    if not os.path.exists(path):
        return [], told
    with open(path, encoding="utf-8-sig", newline="") as f:
        return sorted({r["Object ID"] for r in csv.DictReader(f)}), told


# ---------------- the export ----------------
@pytest.mark.parametrize("way", WAYS)
def test_the_polygon_on_a_refused_tile_is_told(screen, flight, tmp_path, monkeypatch, way):
    pt = screen.pt
    three(pt, flight)
    names, (told,) = exported(screen, tmp_path, monkeypatch, way)
    assert names == ["a", "c"] and flight.srv.asked
    assert told == {"in the background": f"✓ Exported N columns (1 errors)\nWARNING: {NO_B}"}.get(
        way, f"The CSV was saved, but {NO_B}")
    # ... and an export without a failure is as it was
    flight.refuse(pt)
    assert exported(screen, tmp_path, monkeypatch, way) == (
        ["a", "b", "c"], ["✓ Exported N columns (0 errors)"] if way == "in the background" else [])


def test_an_export_in_the_background_without_any_rows_says_why(screen, flight, tmp_path, monkeypatch):
    screen.pt.all_polygons = {"b": {flight.ref: square("b", 600, 600)}}
    flight.refuse(screen.pt, 620, 620)
    assert exported(screen, tmp_path, monkeypatch, "in the background") == (
        [], [f"✗ No data to export\nWARNING: {NO_B}"])


@pytest.mark.parametrize("way", ["file by file", "in the background"])
def test_every_reason_is_told_before_a_second_polygon_of_one(screen, tmp_path, monkeypatch, way):
    """Five are named. When the first five lie outside of the image, one that could not be read must be seen too."""
    image, broken = TL.plain(tmp_path, "good.tif", TL.noise(300, 400, 3, np.uint8, 0)), tmp_path / "broken.tif"
    broken.write_bytes(b"not a picture")
    of = lambda name, x, y, n=30: square(name, x, y, n, (400, 300))
    polygons = [(of(f"far{i}", 900 + i, 900), image) for i in range(6)] + [
        (of("good", 40, 40), image), (of("large", 10, 10, 200), image), (of("torn", 40, 40), str(broken)),
        (of("lost", 40, 40), str(tmp_path / "gone.tif")), (dict(of("line", 0, 0), points=[[10, 10], [30, 30]]), image)]
    screen.pt.all_polygons = {r["name"]: {fp: r} for r, fp in polygons}
    monkeypatch.setattr(PT, "_EXPORT_LAZY_THRESHOLD_BYTES", 1)
    monkeypatch.setattr(LA, "_FULL_MATERIALIZE_LIMIT_BYTES", 100 * 100 * 3 * 4)
    names, (told,) = exported(screen, tmp_path, monkeypatch, way)
    first, *lines, last = told[told.index("10 polygons"):].splitlines()
    assert names == ["good"] and (first, last) == ("10 polygons have no rows:", "and 5 more")
    assert sorted(lines) == [
        "far0 in good.tif: it lies outside the image", "large in good.tif: too large to be read at once",
        "line in good.tif: no pixel of the image lies in it", "lost in gone.tif: the image was not found",
        "torn in broken.tif: the image could not be read"]


@pytest.mark.parametrize("way", ["file by file", "in parallel"])
def test_an_image_that_fails_as_a_whole(screen, tmp_path, monkeypatch, way):
    images = [TL.plain(tmp_path, n, TL.noise(300, 400, 3, np.uint8, 0)) for n in ("good.tif", "bad.tif")]
    pt, real = screen.pt, screen.pt._process_file_batch
    pt.all_polygons = {n: {fp: square(n, 40, 40, 30, (400, 300)) for fp in images} for n in ("one", "two")}

    def batch(fp, *a, **k):
        if os.path.basename(fp) == "bad.tif":
            raise MemoryError("Unable to allocate 9 GiB")
        return real(fp, *a, **k)
    monkeypatch.setattr(pt, "_process_file_batch", batch)
    assert exported(screen, tmp_path, monkeypatch, way) == (["one", "two"], [
        "The CSV was saved, but 2 polygons have no rows:\n"
        "one in bad.tif: not enough memory\ntwo in bad.tif: not enough memory"])


def test_a_polygon_left_out_on_a_layer_is_told_with_both_names(screen, tmp_path, monkeypatch):
    main = TL.plain(tmp_path, "main.tif", TL.noise(300, 400, 3, np.uint8, 0))
    fine = TL.plain(tmp_path, "fine.tif", TL.noise(900, 1200, 3, np.uint8, 1))
    TL.project(screen, tmp_path, main, [fine])
    monkeypatch.setattr(PT, "_EXPORT_LAZY_THRESHOLD_BYTES", 1)
    monkeypatch.setattr(LA, "_FULL_MATERIALIZE_LIMIT_BYTES", 200 * 200 * 3 * 4)       # (of the layer's file only)
    names, told = exported(screen, tmp_path, monkeypatch, "file by file")
    assert names == ["crown"] and told == [
        "The CSV was saved, but 1 polygon has no rows:\n"
        "crown in fine.tif, a layer of main.tif: too large to be read at once"]


# ---------------- the ML Manager's CSV ----------------
@pytest.fixture
def ml_csv(screen, ml_manager_factory, tmp_path, monkeypatch):
    """The ML Manager's CSV: (its rows, the boxes that came up)."""
    table, seen = Table(screen, ml_manager_factory, tmp_path, monkeypatch), boxes(screen, monkeypatch)

    def make(mode="All Pixel Values"):
        seen.clear()
        _columns, rows = table(mode, "3x3")
        return rows, [(kind, text.replace(str(table.path), "the file")) for kind, text in seen]
    return make


@pytest.mark.parametrize("mode", ["Average Pixel Value", "All Pixel Values", "All Pixels with Surrounding Window"])
def test_the_ml_managers_csv_tells_it_too(screen, flight, ml_csv, mode):
    three(screen.pt, flight)
    rows, seen = ml_csv(mode)
    said = f"CSV exported to:\nthe file\n\n{len(rows)} row(s) written."
    assert {r["group_name"] for r in rows} == {"a", "c"} and flight.srv.asked
    assert seen == [("warning", f"{said}\n\n{NO_B.replace('rows', 'values')}")]
    flight.refuse(screen.pt)
    rows, seen = ml_csv(mode)
    assert {r["group_name"] for r in rows} == {"a", "b", "c"}
    assert seen == [("information", f"CSV exported to:\nthe file\n\n{len(rows)} row(s) written.")]


def test_the_ml_managers_csv_tells_every_reason(screen, ml_csv, tmp_path):
    good, broken = TL.plain(tmp_path, "good.tif", TL.noise(300, 400, 3, np.uint8, 0)), tmp_path / "broken.tif"
    broken.write_bytes(b"not a picture")
    pt, of = screen.pt, lambda name, x, y, n=30: square(name, x, y, n, (400, 300))
    (tmp_path / "project").mkdir()
    pt.project_folder, pt.project_name = str(tmp_path / "project"), "project"
    pt._write_json_safely(pt._ax_path_for(good), {"mask_polygon": {"enabled": True, "names": ["mask"]}})
    pt.all_polygons = {r["name"]: {fp: r} for r, fp in (
        (of("good", 40, 40), good), (of("far", 900, 900), good), (of("mask", 200, 100, 90), good),
        (of("under", 230, 130), good), (of("torn", 40, 40), str(broken)),
        (of("lost", 40, 40), str(tmp_path / "gone.tif")))}
    rows, ((kind, told),) = ml_csv()
    assert {r["group_name"] for r in rows} == {"good"} and kind == "warning"
    first, *lines = told.split("\n\n")[-1].splitlines()
    assert first == "4 polygons have no values:" and sorted(lines) == [        # (a mask polygon never has any)
        "far in good.tif: no pixel with data lies in it", "lost in gone.tif: the image was not found",
        "torn in broken.tif: the image could not be read", "under in good.tif: no pixel with data lies in it"]


def test_the_ml_managers_csv_tells_an_image_that_was_skipped_once(screen, ml_csv, tmp_path, monkeypatch):
    image, pt = TL.plain(tmp_path, "image.tif", TL.noise(300, 400, 3, np.uint8, 0)), screen.pt
    pt.all_polygons = {"a": {image: square("a", 40, 40, 30, (400, 300))}}

    def refuse(fp, *a, **k):
        pt._export_errors = {os.path.normcase(os.path.abspath(fp)): "image.tif: too much"}
        return None, {"error": "image.tif: too much"}
    monkeypatch.setattr(pt, "_get_export_image", refuse)
    rows, ((kind, told),) = ml_csv()
    assert not rows and kind == "warning" and told.count("image.tif") == 1 and "no values" not in told


def test_the_ml_managers_csv_canceled_says_only_that(screen, flight, ml_csv, monkeypatch):
    real = ML._CsvExportWorker._process_one_file

    def cancel(self, *a):
        self.cancel()
        return real(self, *a)
    monkeypatch.setattr(ML._CsvExportWorker, "_process_one_file", cancel)
    screen.pt.all_polygons = {name: {flight.ref: square(name, 600, 600)} for name in "bc"}
    flight.refuse(screen.pt, 620, 620)
    assert ml_csv() == ([], [("information", "Cancelled -- partial export saved (0 row(s)) to:\nthe file")])


@pytest.fixture(params=["CSV", "ML Manager"])
def export(request, screen, ml_csv, tmp_path, monkeypatch):
    """The CSV export, or the ML Manager's, of images that are read in windows: (the polygons in it, what is told)."""
    monkeypatch.setattr(PT, "_EXPORT_LAZY_THRESHOLD_BYTES", 1)

    def make():
        if request.param == "CSV":
            names, told = exported(screen, tmp_path, monkeypatch, "file by file")
            return names, "\n".join(told)
        rows, ((_kind, told),) = ml_csv()
        return sorted({r["group_name"] for r in rows}), told
    return make


def test_on_a_large_image_the_reason_is_the_servers(screen, flight, export, monkeypatch):
    """After a window that cannot be read the whole bands are. There they are too large: that is not the reason."""
    monkeypatch.setattr(LA, "_FULL_MATERIALIZE_LIMIT_BYTES", 400 * 400 * 3 * 4)
    three(screen.pt, flight)
    screen.pt.all_polygons["dots"] = {flight.ref: dict(square("dots", 620, 620, 9), type="point")}
    names, told = export()
    assert names == ["a", "c"] and told.splitlines()[-2:] == [
        f"b in flight.cogref: {REFUSED}", f"dots in flight.cogref: {REFUSED}"]


def test_a_server_that_is_well_again_costs_no_points(screen, flight, export):
    """The whole bands bring what the window could not."""
    screen.pt.all_polygons = {"dots": {flight.ref: dict(square("dots", 620, 620, 9), type="point")}}
    flight.refuse(screen.pt, 620, 620)
    flight.srv.most = 4                                            # (a request, and the three times it is made again)
    names, told = export()
    assert names in (["dots"], [f"dots_point_{i}" for i in range(4)]) and "503" not in told
    assert len(flight.srv.asked) == 4


# ---------------- the shapefile and the statistics ----------------
NO_STATISTICS = NO_B.replace("rows", "statistics")


@pytest.fixture
def shapes(screen, tmp_path, monkeypatch):
    """Export Shapefile of the Polygon Manager, with these groups: the text of the box at its end."""
    seen = boxes(screen, monkeypatch)
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", staticmethod(
        lambda *a, **k: (str(tmp_path / "crowns.shp"), "")))
    monkeypatch.setattr(ML.AnalysisOptionsDialog, "get_options", lambda self: dict(TL.STATS))

    def export(groups, answer=QtWidgets.QDialog.Accepted):
        seen.clear()
        monkeypatch.setattr(ML.AnalysisOptionsDialog, "exec_", lambda self: answer)
        screen.pt.polygon_manager._export_shapefile(list(groups))
        (_kind, text), = seen
        assert f"Features: {len(groups)}\n" in text                # (the shapes are always there)
        return text
    return export


def test_export_shapefile_names_the_shapes_without_statistics(screen, flight, shapes):
    three(screen.pt, flight)
    told = shapes("abc")
    assert "Statistics: embedded (matches CSV export)\n" in told and f":\n{NO_STATISTICS}" in told
    assert "_no_rows" not in screen.pt.analysis_options            # (they are kept for the next time)
    told = shapes("abc", QtWidgets.QDialog.Rejected)               # (without statistics)
    assert "Statistics: not included\n" in told and "no statistics" not in told
    flight.refuse(screen.pt)
    told = shapes("abc")
    assert "Statistics: embedded (matches CSV export)\n" in told and "no statistics" not in told


@pytest.fixture
def stats(screen, monkeypatch):
    """(what the tables of statistics show: [(their polygons, the words under them)], the boxes that come up)"""
    tables, seen = [], boxes(screen, monkeypatch)

    def look(dlg):
        t, = dlg.findChildren(QtWidgets.QTableWidget)
        at = [t.horizontalHeaderItem(i).text() for i in range(t.columnCount())].index("Object ID")
        tables.append((sorted({t.item(r, at).text() for r in range(t.rowCount())}),
                       [x.text() for x in dlg.findChildren(QtWidgets.QLabel) if x.text()]))
    monkeypatch.setattr(QtWidgets.QDialog, "exec_", look)
    screen.pt.analysis_options = dict(TL.STATS)
    return tables, seen


def test_polygon_stats_names_them_under_its_table(screen, flight, stats):
    pt, (tables, seen), pairs = screen.pt, stats, [(name, flight.ref) for name in "abc"]
    three(pt, flight)
    pt.show_stats_for_polygons(pairs)
    assert tables.pop() == (["a", "c"], [NO_STATISTICS]) and not seen
    pt.show_stats_for_polygons(pairs[1:2])                         # (that one alone: no table)
    assert seen.pop() == ("warning", NO_STATISTICS) and not tables
    flight.refuse(pt)
    pt.show_stats_for_polygons(pairs)
    assert tables == [(["a", "b", "c"], [])] and not seen and "_no_rows" not in pt.analysis_options


def test_the_stats_button_shows_the_others_and_names_it(screen, flight, stats):
    v, = screen.open(flight.ref)
    pt, (tables, seen) = screen.pt, stats
    three(pt, flight)
    pt._stats_image(v)
    assert tables.pop() == (["a", "c"], [NO_STATISTICS]) and not seen
    del pt.all_polygons["a"], pt.all_polygons["c"]
    pt._poly_norm_index_invalid = True
    pt._stats_image(v)
    assert seen == [("warning", NO_STATISTICS)] and not tables


def test_statistics_tell_every_reason(screen, shapes, stats, tmp_path):
    good, of = TL.plain(tmp_path, "good.tif", TL.noise(300, 400, 3, np.uint8, 0)), (30, (400, 300))
    pt, (tables, _seen) = screen.pt, stats
    (tmp_path / "project").mkdir()
    pt.project_folder, pt.project_name = str(tmp_path / "project"), "project"
    pt._write_json_safely(pt._ax_path_for(good), {"mask_polygon": {"enabled": True, "names": ["mask"]}})
    pt.all_polygons = {"good": {good: square("good", 40, 40, *of)}, "far": {good: square("far", 900, 900, *of)},
                       "mask": {good: square("mask", 200, 100, *of)},
                       "lost": {str(tmp_path / "gone.tif"): square("lost", 40, 40, *of)}}
    pt.show_stats_for_polygons([(name, fp) for name, by_file in pt.all_polygons.items() for fp in by_file])
    lost = ("2 polygons have no statistics:\nfar in good.tif: it lies outside the image\n"
            "lost in gone.tif: the image was not found")                               # (a mask polygon never has any)
    assert tables == [(["good"], [lost])]
    assert f":\n{lost}\n" in shapes(pt.all_polygons)


@pytest.fixture
def unread(screen, tmp_path, monkeypatch):
    """(an image with the polygon "crown", and a layer on which it is too large to be read; what is to be told)"""
    main = TL.plain(tmp_path, "main.tif", TL.noise(300, 400, 3, np.uint8, 0))
    fp = TL.project(screen, tmp_path, main, [TL.plain(tmp_path, "fine.tif", TL.noise(900, 1200, 3, np.uint8, 1))])
    monkeypatch.setattr(PT, "_EXPORT_LAZY_THRESHOLD_BYTES", 1)
    monkeypatch.setattr(LA, "_FULL_MATERIALIZE_LIMIT_BYTES", 200 * 200 * 3 * 4)       # (of the layer's file only)
    return fp, "1 polygon has no {}:\ncrown in fine.tif, a layer of main.tif: too large to be read at once"


def test_statistics_left_out_on_a_layer_are_told_with_both_names(screen, unread, shapes, stats):
    (fp, lost), (tables, _seen) = unread, stats
    screen.pt.show_stats_for_polygons([("crown", fp)])
    (names, (said,)), = tables
    assert names == ["crown"] and said.splitlines()[:2] == lost.format("statistics").splitlines()
    assert f":\n{lost.format('statistics')}\n" in shapes(["crown"])


@pytest.mark.parametrize("mode", ["Average Pixel Value", "All Pixel Values"])
def test_the_ml_managers_csv_tells_a_layer_with_both_names(screen, unread, ml_csv, mode):
    rows, ((kind, told),) = ml_csv(mode)
    assert kind == "warning" and unread[1].format("values") in told
    mean = "mean_" if mode == "Average Pixel Value" else ""
    assert rows and all(r[mean + band] and not r[f"{mean}L1_{band}"] for r in rows for band in "RGB")


# ---------------- Inspect ----------------
WHY = "  (approximate, the exact value could not be read: {})"


class Mouse:
    """Inspect over the image: what the status bar says."""

    def __init__(self, screen, flight, monkeypatch):
        monkeypatch.setattr(PT, "_PREVIEW_LOAD_THRESHOLD_BYTES", 600_000)      # (the viewer holds every fourth pixel)
        self.screen, self.flight, self.pt, self.said = screen, flight, screen.pt, []
        self.v, = screen.open(flight.ref)
        assert round(self.v.image_data.display_scale, 1) == 4.0
        bar = types.SimpleNamespace(showMessage=self.said.append)
        monkeypatch.setattr(self.pt, "window", lambda: types.SimpleNamespace(statusBar=lambda: bar))
        self.v.pixel_clicked.connect(self.pt.display_pixel_value)
        flight.refuse(self.pt, 620, 620)

    def click(self, x, y):
        r, (w, h) = self.v._image.sceneBoundingRect(), self.flight.size
        assert self.v._inspect_at_scene_point(QtCore.QPointF(r.x() + (x + 0.5) * r.width() / w,
                                                             r.y() + (y + 0.5) * r.height() / h))
        assert self.said[-1].startswith(f"Pixel at ({x}, {y}): R ~=") and "read" not in self.said[-1]

    def answer(self, n=1):
        """What it said after the click, and how many requests were refused for it. More does not come."""
        asked, told = len(self.flight.srv.asked), len(self.said)
        assert self.screen.pump(20, lambda: len(self.said) >= told + n)
        self.screen.pump(0.4)
        assert len(self.said) == told + n and not self.pt._inspect_busy
        return self.said[-1], len(self.flight.srv.asked) - asked

    def exact(self, x, y):
        return f"Pixel at ({x}, {y}): " + ", ".join(f"{n}={v}" for n, v in zip("RGB", self.flight.pixels[y, x]))


def test_inspect_asks_once_for_a_refused_tile_and_says_why(screen, flight, monkeypatch):
    mouse = Mouse(screen, flight, monkeypatch)
    for x, y in ((620, 620), (620, 620), (700, 700)):          # (a click, one more there, another pixel of the tile)
        flight.srv.asked.clear()
        mouse.click(x, y)
        told, _n = mouse.answer()
        assert told.startswith(f"Pixel at ({x}, {y}): R ~=")
        assert told.endswith(WHY.format("HTTP 503 Service Unavailable"))
        assert 1 <= len(flight.srv.asked) <= 4                     # (one read; every read is tried again three times)
    # the tile beside it is read, also close to the one that is refused
    mouse.click(TILE * 3 + 2, 620)
    assert mouse.answer() == (mouse.exact(TILE * 3 + 2, 620), 0)
    # ... and the tile itself when the server gives it again
    flight.srv.refused = (0, 0)
    mouse.click(620, 620)
    assert mouse.answer() == (mouse.exact(620, 620), 0)


def test_inspect_tells_a_lost_connection_in_plain_words(screen, flight, monkeypatch):
    mouse = Mouse(screen, flight, monkeypatch)
    mouse.click(1200, 900)
    assert mouse.answer()[0] == mouse.exact(1200, 900)
    flight.srv.shutdown()
    flight.srv.server_close()
    rm._session().close()                                      # (the connections that are still open)
    for x, why in ((620, ""), (621, flight.srv.base.split("/")[2] + " cannot be reached: ")):
        mouse.click(x, 620)
        assert mouse.answer()[0].endswith(WHY.format(why + "the connection failed (ConnectionError)"))


class MapTiles(_Arcgis):
    def do_GET(self):
        if not self.path.endswith(self.server.refused):
            return super().do_GET()
        self.server.asked.append(self.path)
        self._send(503, b"", "text/plain")


def test_inspect_says_why_for_a_map_tile_too(screen, arcgis, pointer, monkeypatch):  # noqa: F811
    """They have a reader of their own: only its read tells that a tile was refused, not its fetch."""
    ref = pointer["path"]
    z, left, top, *size = rt._service_for(ref).geometry()[0]

    def refuse(tab, x, y):
        arcgis.refused = f"/tile/{z}/{(top + y) // 256}/{(left + x) // 256}"
        forget(tab)
    arcgis.refused, arcgis.asked = "no tile", []
    monkeypatch.setattr(arcgis, "RequestHandlerClass", MapTiles)
    mouse = Mouse(screen, types.SimpleNamespace(ref=ref, size=size, srv=arcgis, refuse=refuse), monkeypatch)
    mouse.click(620, 620)
    told, _n = mouse.answer()
    assert told.endswith(WHY.format("1 of 1 tiles could not be read: HTTP 503"))
    assert 1 <= len(arcgis.asked) <= 4
    arcgis.refused = "no tile"
    mouse.click(620, 620)
    told, n = mouse.answer()
    assert "~" not in told and n == 0


def test_inspect_answers_for_the_last_pixel_clicked(screen, flight, monkeypatch):
    mouse, srv = Mouse(screen, flight, monkeypatch), flight.srv
    srv.go.clear()
    mouse.click(620, 620)
    assert screen.pump(20, lambda: srv.asked)                      # (its tile is on the way)
    mouse.click(900, 620)
    srv.go.set()
    assert mouse.answer()[0] == mouse.exact(900, 620)


def test_inspect_misses_no_click_made_as_the_worker_ends(screen, flight, monkeypatch):
    """After its last look at the pixel that is wanted the worker is still busy for a moment, and takes no other."""
    mouse = Mouse(screen, flight, monkeypatch)
    mouse.click(620, 620)
    end = time.monotonic() + 20
    while mouse.pt._inspect_busy and time.monotonic() < end:
        time.sleep(0.005)
    mouse.pt._inspect_busy = True
    mouse.click(900, 620)
    mouse.pt._inspect_busy = False
    assert mouse.answer()[0] == mouse.exact(900, 620)


def test_inspect_says_nothing_of_the_image_that_came_after(screen, flight, monkeypatch):
    mouse = Mouse(screen, flight, monkeypatch)
    mouse.click(620, 620)
    was, other = mouse.v.image_data, copy.copy(mouse.v.image_data)
    other.filepath = flight.ref + "_of_another_root"
    mouse.v.image_data = other
    assert screen.pump(20, lambda: mouse.pt._inspect_want is None)
    screen.pump(0.2)
    mouse.v.image_data = was
    assert len(mouse.said) == 1
