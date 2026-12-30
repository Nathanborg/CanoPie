"""What Inspect and the table of the Machine Learning Manager say of the layers of an image.

As in test_layer_values.py: against the pixels of the layer's file, at the place where they must lie by the geometry the
files were written with; the pictures are noise, so a pixel beside the right one gives other numbers."""
import csv
import os

import cv2
import numpy as np
import pytest
from PyQt5 import QtCore, QtWidgets

from .. import layer_values as LV
from .. import viewer_layers as VL
from .. import viewer_layers_dialog as LD
from ..raster_reader import release_reader
from .test_layer_values import H, PX, RING, W, noise, plain, project, record, under
from .test_viewer_layers import X0, Y0, write
from .test_viewer_layers_screen import screen  # noqa: F401 (a fixture)

pytestmark = [pytest.mark.viewer, pytest.mark.ml, pytest.mark.extraction]


# ---------------- Inspect ----------------
class Mouse:
    """Inspect over a viewer: what it told, for the middle of a pixel (x, y) of the image."""

    def __init__(self, screen, viewer):
        self.screen, self.v, self.told = screen, viewer, []
        viewer.pixel_clicked.connect(lambda _at, payload: self.told.append(payload))

    def _to(self, x, y, hover):
        r, n = self.v._image.sceneBoundingRect(), len(self.told)
        at = QtCore.QPointF(r.x() + (x + 0.5) * r.width() / W, r.y() + (y + 0.5) * r.height() / H)
        assert self.v._inspect_at_scene_point(at, hover=hover)
        assert len(self.told) == n + 1                              # (at once: from memory)
        return self.told[-1]

    def over(self, x, y):
        return self._to(x, y, True)["layers"]

    def click(self, x, y):
        first, n = self._to(x, y, False), len(self.told)
        assert self.screen.pump(20, lambda: len(self.told) > n)     # (then from the files)
        assert self.told[-1]["values"] == first["values"]
        return self.told[-1]["layers"]


def test_the_mouse_tells_the_values_of_the_layers_under_it(screen, tmp_path):
    own, fine = noise(H, W, 3, np.uint8, 0), noise(260, 300, 4, np.uint16, 1)
    main = write(tmp_path / "main.tif", own, X0, Y0, PX)
    write(tmp_path / "fine.tif", fine, X0 + 20.0, Y0 - 10.0, 0.4, photometric="minisblack", planarconfig="contig")
    coarse = noise(90, 120, 1, np.float32, 2)[:, :, 0]
    coarse[20:30, 30:40] = -9999.0
    write(tmp_path / "coarse.tif", coarse, X0 - 10.0, Y0 + 12.0, 2.0, nodata=-9999)
    v, = screen.open(main)
    screen.add(main, tmp_path / "fine.tif", tmp_path / "coarse.tif")
    mouse = Mouse(screen, v)
    for x, y in ((60, 40), (101, 77), (250, 200)):
        ex, ey = (x + 0.5) * PX, (y + 0.5) * PX                         # metres from the corner of the image
        f = fine[int((ey - 10.0) / 0.4), int((ex - 20.0) / 0.4)]
        c = coarse[int((ey + 12.0) / 2.0), int((ex + 10.0) / 2.0)]
        c = None if c == -9999 else c
        for told in (mouse.over(x, y), mouse.click(x, y)):
            (n1, names1, v1, exact1), (n2, names2, v2, exact2) = told
            assert (n1, n2) == ("fine.tif", "coarse.tif") and exact1 is True and exact2 is True
            assert list(names1) == ["R", "G", "B", "band_4"] and v1 == f.tolist(), (x, y)
            assert list(names2) == ["Gray"]
            assert np.isnan(v2[0]) if c is None else v2[0] == pytest.approx(c), (x, y)
        assert mouse.told[-1]["values"] == pytest.approx(own[y, x].tolist())
    # where the first is not, only the second is told; a hidden one is not told
    assert [n for n, *_ in mouse.over(10, 10)] == ["coarse.tif"] == [n for n, *_ in mouse.click(10, 10)]
    screen.L.set_visible(main, VL.norm(tmp_path / "fine.tif"), False)
    screen.settled()
    assert [n for n, *_ in mouse.over(60, 40)] == ["coarse.tif"]
    screen.L.set_visible(main, VL.norm(tmp_path / "coarse.tif"), False)
    screen.settled()
    assert "layers" not in mouse._to(60, 40, True)


def test_a_pixel_near_by_is_told_as_one_and_a_click_reads_the_right_one(screen, tmp_path, monkeypatch):
    """The picture of a large layer has not all of its pixels."""
    monkeypatch.setattr(VL, "MAX_PIXELS", 5_000)
    big = noise(900, 1200, 3, np.uint16, 1)
    main = write(tmp_path / "main.tif", noise(H, W, 3, np.uint8, 0), X0, Y0, PX)
    write(tmp_path / "big.tif", big, X0, Y0, PX / 3.0, tile=(128, 128), compression="deflate")
    v, = screen.open(main)
    screen.add(main, tmp_path / "big.tif")
    mouse = Mouse(screen, v)
    (_n, names, values, exact), = mouse.over(120, 90)
    assert exact is False and "R ~=" in LD.told_bands(names, values, exact)
    y, x = np.nonzero((big == np.array(values)).all(axis=2))
    assert len(x) and np.abs(x - 361.5).min() < 30 and np.abs(y - 271.5).min() < 30
    (_n, names, values, exact), = mouse.click(120, 90)
    assert exact is True and values == big[271, 361].tolist() and "~" not in LD.told_bands(names, values, exact)


@pytest.mark.parametrize("name", ["photo.jpg", "deep.png", "old.bmp"])
def test_photos_are_told_in_the_order_of_their_colours(screen, tmp_path, name):
    main = plain(tmp_path, "main.tif", noise(H, W, 3, np.uint8, 0))
    cv2.imwrite(str(tmp_path / name), noise(H, W, 3, np.uint16 if name == "deep.png" else np.uint8, 3))
    rgb = cv2.imread(str(tmp_path / name), cv2.IMREAD_UNCHANGED)[:, :, ::-1]
    v, = screen.open(main)
    screen.add(main, tmp_path / name)
    mouse = Mouse(screen, v)
    for told in (mouse.over(200, 100), mouse.click(200, 100)):
        assert told == [(name, ["R", "G", "B"], rgb[100, 200].tolist(), True)]


def test_a_layer_with_edits_is_told_as_it_is_exported(screen, tmp_path):
    """The layer is an image of the project too, turned and cropped in the Image Editor, with a band made of two."""
    arr = noise(H, W, 3, np.uint8, 1)
    main, layer = plain(tmp_path, "main.tif", noise(H, W, 3, np.uint8, 0)), plain(tmp_path, "layer.tif", arr)
    v = {os.path.basename(LD.image_of(x)): x for x in screen.open(main, layer)}["main.tif"]
    (tmp_path / "project").mkdir()
    screen.pt.project_folder = str(tmp_path / "project")
    screen.pt._write_json_safely(screen.pt._ax_path_for(layer), {
        "crop_rect": {"x": 50, "y": 40, "width": 300, "height": 200}, "crop_rect_ref_size": {"w": W, "h": H},
        "rotate": 90, "band_expression": "b1 + b2"})
    screen.pt.invalidate_caches_for_file(layer)
    screen.add(main, layer)
    mouse = Mouse(screen, v)
    (_n, names, values, exact), = mouse.click(200, 100)
    assert exact is True and values[:3] == arr[100, 200].tolist()
    assert values[3] == pytest.approx(int(arr[100, 200, 0]) + int(arr[100, 200, 1])) and len(names) == 4
    (_n, _names, values, _exact), = mouse.click(20, 20)             # (cropped away: an export has nothing there)
    assert not len(values) or values == arr[20, 20].tolist()


def test_the_last_click_counts_and_a_fault_is_told(screen, tmp_path, monkeypatch):
    arr = noise(H, W, 3, np.uint8, 1)
    main, layer = plain(tmp_path, "main.tif", noise(H, W, 3, np.uint8, 0)), plain(tmp_path, "layer.tif", arr)
    v, = screen.open(main)
    screen.add(main, layer)
    mouse = Mouse(screen, v)
    import threading
    gate, real = threading.Event(), LV.pixel

    def slow(*a, **k):
        gate.wait(10)
        return real(*a, **k)
    monkeypatch.setattr(LV, "pixel", slow)
    mouse._to(10, 10, False)
    mouse._to(30, 20, False)
    gate.set()
    screen.pump(0.6)
    assert len(mouse.told) == 3 and mouse.told[-1]["layers"][0][2] == arr[20, 30].tolist()

    def broken(*a, **k):
        raise OSError("the disk is gone")
    monkeypatch.setattr(LV, "pixel", broken)
    (_n, names, values, exact), = mouse.click(40, 40)
    assert LD.told_bands(names, values, exact) == "not read (the disk is gone)"


def test_the_status_line_and_the_table_beside_the_mouse(screen, tmp_path, monkeypatch):
    said = []

    class Window:
        def statusBar(self):
            return self

        def showMessage(self, text):
            said.append(text)
    monkeypatch.setattr(screen.pt, "window", lambda: Window())
    values = tuple(range(1, 13))
    payload = {"values": values, "names": [f"band_{i}" for i in values], "pixel": (7, 9)}
    screen.pt.display_pixel_value(QtCore.QPointF(7, 9), payload)
    assert said[-1].endswith("band_11=11, band_12=12")                   # (without layers: as ever)
    layers = [("top <1>.tif", ["R", "G"], [12.0, float("nan")], True), ("low.tif", ["Gray"], [0.25], False),
              ("gone.tif", (), (), "it could not be read")]
    screen.pt.display_pixel_value(QtCore.QPointF(7, 9), dict(payload, layers=layers))
    assert said[-1] == ("Pixel at (7, 9): " + ", ".join(f"band_{i}={i}" for i in range(1, 9)) + ", … 12 bands"
                        "  |  top <1>.tif: R=12, G=NoData  |  low.tif: Gray ~=0.25"
                        "  |  gone.tif: not read (it could not be read)")
    table = LD.inspect_table("main.tif", dict(payload, layers=layers, channel_nodata=[False] * 11 + [True]))
    order = [table.index(x) for x in ("top &lt;1&gt;.tif", "low.tif", "gone.tif", "main.tif")]
    assert order == sorted(order) and "band_12=NoData" in table


# ---------------- the table of the Machine Learning Manager ----------------
class Table:
    """The table a user makes there: its columns and rows."""

    def __init__(self, screen, make, tmp_path, monkeypatch):
        self.screen, self.make, self.path, self.said, self.asked = screen, make, tmp_path / "table.csv", [], []
        self.answer = QtWidgets.QMessageBox.Yes
        monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(self.path), "")))
        monkeypatch.setattr(QtWidgets.QInputDialog, "getItem", staticmethod(lambda *a, **k: (self.choices.pop(0), True)))
        monkeypatch.setattr(QtWidgets.QMessageBox, "information", staticmethod(lambda *a, **k: self.said.append(a[2])))
        monkeypatch.setattr(QtWidgets.QMessageBox, "critical", staticmethod(lambda *a, **k: self.said.append(a[2])))

        def question(*a, **k):
            self.asked.append(a[2])
            return self.answer
        monkeypatch.setattr(QtWidgets.QMessageBox, "question", staticmethod(question))

    def __call__(self, *choices):
        self.choices = list(choices)
        mgr = self.make(self.screen.pt)
        for i in range(mgr.list_widget.count()):
            mgr.list_widget.item(i).setSelected(True)
        if self.path.exists():
            self.path.unlink()
        mgr.export_csv_data()
        if not self.path.exists():
            return None
        with open(self.path, encoding="utf-8", newline="") as f:
            r = csv.DictReader(f)
            rows = list(r)
            return r.fieldnames, rows


@pytest.fixture
def table(screen, ml_manager_factory, tmp_path, monkeypatch):  # noqa: F811
    return Table(screen, ml_manager_factory, tmp_path, monkeypatch)


def scene(screen, tmp_path):
    """An image with two layers over it: (image's pixels, fine ones, coarse ones), the file of the image."""
    own, fine = noise(H, W, 3, np.uint8, 0), noise(500, 500, 4, np.uint16, 1)
    main = write(tmp_path / "main.tif", own, X0, Y0, PX)
    write(tmp_path / "fine.tif", fine, X0 + 20.03, Y0 - 10.04, 0.2, photometric="minisblack", planarconfig="contig")
    coarse = noise(90, 120, 1, np.float32, 2)[:, :, 0]
    coarse[20:23, 30:34] = -9999.0
    write(tmp_path / "coarse.tif", coarse, X0 - 10.0, Y0 + 12.0, 2.0, nodata=-9999)
    fp = project(screen, tmp_path, main, [tmp_path / "fine.tif", tmp_path / "coarse.tif"])
    return own, fine, np.where(coarse == -9999, np.nan, coarse)[:, :, None].astype(np.float32), fp


FINE, COARSE = (lambda m: (m - (20.03, 10.04)) / 0.2), (lambda m: (m + (10.0, 12.0)) / 2.0)


def test_the_means_of_the_layers_are_in_the_row_of_the_polygon(screen, tmp_path, table):
    own, fine, coarse, fp = scene(screen, tmp_path)
    far = np.array([[330.0, 20], [390, 30], [380, 90]])                 # (beside the fine one)
    screen.pt.all_polygons["far"] = {fp: record("far", far, properties={"leaf": 3})}
    columns, rows = table("Average Pixel Value")
    assert columns == ["group_name", "image_file", "mean_R", "mean_G", "mean_B",
                       "L1_file", "mean_L1_R", "mean_L1_G", "mean_L1_B", "mean_L1_band_4", "L2_file", "mean_L2_Gray",
                       "prop_leaf"]
    by = {r["group_name"]: r for r in rows}
    assert len(rows) == len(by) == 2
    for name, ring in (("crown", RING), ("far", far)):
        r = by[name]
        want = under(own, ring).mean(axis=0)
        assert [float(r[f"mean_{b}"]) for b in "RGB"] == pytest.approx(want.tolist(), rel=1e-5)
        assert float(r["mean_L2_Gray"]) == pytest.approx(np.nanmean(under(coarse, COARSE(ring * PX))), rel=1e-5)
        assert r["L2_file"] == "coarse.tif"
    got = [float(by["crown"][f"mean_L1_{b}"]) for b in ("R", "G", "B", "band_4")]
    assert got == pytest.approx(under(fine, FINE(RING * PX)).mean(axis=0).tolist(), rel=1e-5)
    assert by["crown"]["L1_file"] == "fine.tif" and by["far"]["prop_leaf"] == "3"
    assert [by["far"][f"mean_L1_{b}"] for b in ("R", "G", "B", "band_4")] == [""] * 4
    assert "2 added layers lie over these images" in table.asked[0]
    assert "2 added layers measured too" in table.said[-1], table.said[-1]
    assert "1 time a polygon lies outside of a layer: no values of it there" in table.said[-1], table.said[-1]


def test_each_pixel_has_the_layers_own_pixel_beside_it(screen, tmp_path, table):
    own, fine, coarse, fp = scene(screen, tmp_path)
    columns, rows = table("All Pixel Values")
    assert columns == ["group_name", "image_file", "x", "y", "R", "G", "B", "L1_file", "L1_R", "L1_G", "L1_B",
                       "L1_band_4", "L2_file", "L2_Gray"]
    assert len(rows) == len(under(own, RING))
    for r in rows:
        x, y = int(r["x"]), int(r["y"])
        assert [float(r[b]) for b in "RGB"] == own[y, x].tolist()
        m = (np.array([x, y]) + 0.5) * PX
        (fx, fy), (cx, cy) = np.floor(FINE(m)).astype(int), np.floor(COARSE(m)).astype(int)
        assert [float(r[f"L1_{b}"]) for b in ("R", "G", "B", "band_4")] == fine[fy, fx].tolist(), (x, y)
        want = coarse[cy, cx, 0]
        assert r["L2_Gray"] == "" if np.isnan(want) else float(r["L2_Gray"]) == pytest.approx(want, rel=1e-6), (x, y)
    assert {(r["L1_file"], r["L2_file"]) for r in rows} == {("fine.tif", "coarse.tif")}
    assert any(r["L2_Gray"] == "" for r in rows)


def test_the_pixels_around_each_pixel_too(screen, tmp_path, table):
    own, fine, _coarse, fp = scene(screen, tmp_path)
    corner = np.array([[0.0, 0], [6, 0], [6, 5], [0, 5]])               # (at the edge the window folds back, as it did)
    screen.pt.all_polygons = {"crown": {fp: record("crown", RING)}, "corner": {fp: record("corner", corner)}}
    screen.L.remove(fp, [VL.norm(tmp_path / "coarse.tif")])
    columns, rows = table("All Pixels with Surrounding Window", "3x3")
    assert columns == ["group_name", "image_file", "x", "y"] + [f"{b}_w{w}" for b in "RGB" for w in range(9)] + [
        "L1_file"] + [f"L1_{b}_w{w}" for b in ("R", "G", "B", "band_4") for w in range(9)]
    fold = lambda i, n: -i if i < 0 else 2 * n - 2 - i if i >= n else i
    seen = 0
    for r in rows[::7]:
        x, y = int(r["x"]), int(r["y"])
        for w, (dy, dx) in enumerate((dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)):
            xx, yy = fold(x + dx, W), fold(y + dy, H)
            if [float(r[f"{b}_w{w}"]) for b in "RGB"] != own[yy, xx].tolist():
                xx, yy = int(np.clip(x + dx, 0, W - 1)), int(np.clip(y + dy, 0, H - 1))
                assert [float(r[f"{b}_w{w}"]) for b in "RGB"] == own[yy, xx].tolist(), (x, y, w)
            fx, fy = np.floor(FINE((np.array([xx, yy]) + 0.5) * PX)).astype(int)
            on = 0 <= fx < 500 and 0 <= fy < 500
            seen += on
            got = [r[f"L1_{b}_w{w}"] for b in ("R", "G", "B", "band_4")]
            assert [float(g) for g in got] == fine[fy, fx].tolist() if on else got == [""] * 4, (x, y, w)
    assert seen > 5_000 and {r["group_name"] for r in rows} == {"crown", "corner"}


def test_images_with_other_layers_share_the_columns_by_name(screen, tmp_path, table):
    """Two images: over one a layer of five bands, over the other a photo; and a third with none."""
    paths = [plain(tmp_path, f"{n}.tif", noise(H, W, 3, np.uint8, i)) for i, n in enumerate(("one", "two", "three"))]
    five, photo = noise(H, W, 5, np.uint16, 7), tmp_path / "photo.jpg"
    plain(tmp_path, "five.tif", five)
    cv2.imwrite(str(photo), noise(H // 2, W // 2, 3, np.uint8, 8))
    rgb = cv2.imread(str(photo))[:, :, ::-1]
    screen.open(*paths)
    screen.pt.project_folder = str(tmp_path / "project")
    (tmp_path / "project").mkdir()
    screen.add(paths[0], tmp_path / "five.tif")
    screen.add(paths[1], photo)
    screen.pt.all_polygons = {"crown": {p: record("crown", RING) for p in paths}}
    screen.pt.all_polygons["trees"] = {paths[1]: record("trees", [[30.5, 40.5], [211, 100]], type="point")}
    columns, rows = table("Average Pixel Value")
    bands = ["R", "G", "B", "band_4", "band_5"]
    assert columns[5:] == ["L1_file"] + [f"mean_L1_{b}" for b in bands]
    by = {os.path.basename(r["image_file"]): r for r in rows if r["group_name"] == "crown"}
    cells = lambda r: [r[f"mean_L1_{b}"] for b in bands]
    assert [float(c) for c in cells(by["one.tif"])] == pytest.approx(under(five, RING).mean(axis=0).tolist(), rel=1e-5)
    assert [float(c) for c in cells(by["two.tif"])[:3]] == pytest.approx(under(rgb, RING / 2).mean(axis=0).tolist(),
                                                                       rel=1e-5)
    assert cells(by["two.tif"])[3:] == ["", ""] and cells(by["three.tif"]) == [""] * 5
    assert [by[n]["L1_file"] for n in ("one.tif", "two.tif", "three.tif")] == ["five.tif", "photo.jpg", ""]
    points = [r for r in rows if r["group_name"] == "trees"]
    assert [[float(c) for c in cells(r)[:3]] for r in points] == [rgb[20, 15].tolist(), rgb[50, 105].tolist()]


def test_a_layer_with_edits_goes_into_the_table_as_it_is_exported(screen, tmp_path, table):
    arr = noise(H, W, 3, np.uint8, 1)
    main, layer = plain(tmp_path, "main.tif", noise(H, W, 3, np.uint8, 0)), plain(tmp_path, "layer.tif", arr)
    screen.open(main, layer)
    (tmp_path / "project").mkdir()
    screen.pt.project_folder = str(tmp_path / "project")
    screen.pt._write_json_safely(screen.pt._ax_path_for(layer), {
        "crop_rect": {"x": 50, "y": 40, "width": 300, "height": 200}, "crop_rect_ref_size": {"w": W, "h": H},
        "band_expression": "b1 + b2"})
    screen.pt.invalidate_caches_for_file(layer)
    screen.add(main, layer)
    screen.pt.all_polygons = {"crown": {main: record("crown", RING)}}
    columns, rows = table("All Pixel Values")
    extra = columns[-1]
    assert columns[-5:-1] == ["L1_file", "L1_R", "L1_G", "L1_B"] and extra.startswith("L1_")
    for r in rows[::50]:
        v = arr[int(r["y"]), int(r["x"])].astype(int)
        assert [float(r[f"L1_{b}"]) for b in "RGB"] + [float(r[extra])] == v.tolist() + [v[0] + v[1]]


def test_no_canceled_and_without_layers(screen, tmp_path, table, monkeypatch):
    main, layer = (plain(tmp_path, n, noise(H, W, 3, np.uint8, i)) for i, n in enumerate(("main.tif", "layer.tif")))
    project(screen, tmp_path, main)
    before = table("Average Pixel Value")
    assert not table.asked and len(before[1]) == 1
    screen.add(main, layer)
    table.answer = QtWidgets.QMessageBox.No
    assert table("Average Pixel Value") == before and len(table.asked) == 1       # (the table it had)
    table.answer = QtWidgets.QMessageBox.Yes
    monkeypatch.setattr(LV, "beside", lambda *a, **k: None)                       # (Cancel, while they are placed)
    assert table("Average Pixel Value") is None


def test_a_fault_in_a_layer_leaves_its_cells_empty(screen, tmp_path, table):
    main, layer = (plain(tmp_path, n, noise(H, W, 3, np.uint8, i)) for i, n in enumerate(("main.tif", "layer.tif")))
    project(screen, tmp_path, main, [layer])
    before = table("Average Pixel Value")[1][0]
    assert before["mean_L1_R"]
    release_reader(layer)
    os.remove(layer)
    after = table("Average Pixel Value")
    row = after[1][0]
    assert [row[f"mean_{b}"] for b in "RGB"] == [before[f"mean_{b}"] for b in "RGB"]
    assert not any(v for k, v in row.items() if "L1_" in k)
    assert "layer.tif" in table.said[-1] and "NOT" in table.said[-1], table.said[-1]
