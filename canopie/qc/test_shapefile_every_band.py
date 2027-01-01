"""A shapefile has the statistics of every band, and each shape its own: the numbers of the CSV.

Export Shapefile had those of the first band alone. The shapefile beside a CSV had them all, but it looked for the rows of
a shape by the names of the image and the polygon: two crowns of one name got the numbers of the last one, and so did
two images of one name in two folders."""
import os
import re

import numpy as np
import pytest
import tifffile
from PyQt5 import QtWidgets

from .. import machine_learning_manager as ML
from .. import project_tab as PT
from .. import shapefile_io as SI
from . import test_layer_values as TL
from .test_classification_pixel_eligibility import _bundle
from .test_viewer_layers_screen import screen  # noqa: F401 (a fixture)

pytestmark = [pytest.mark.extraction, pytest.mark.io, pytest.mark.polygons]

W, H = 400, 300
OPTIONS = dict(TL.STATS, band_math={"enabled": True, "formulas": {"NDVI": "(b2-b1)/(b2+b1)"}})
STATISTICS = ("Mean", "Median", "Standard Deviation", "Q5", "Q95")
WAYS = ("Export Shapefile", "with the CSV", "with the CSV, in the background")


def image(folder, name, n, dtype=np.uint8, seed=0, flat=None):
    """A file of noise with n bands; where `flat` is, a square of 40 pixels, all bands are equal."""
    folder.mkdir(exist_ok=True)
    a = TL.noise(H, W, n, dtype, seed)
    if flat:
        a[flat[1]:flat[1] + 40, flat[0]:flat[0] + 40] = 77
    path = str(folder / name)
    tifffile.imwrite(path, a if n > 1 else a[:, :, 0], photometric="rgb" if n == 3 else "minisblack",
                     **({"planarconfig": "contig"} if n > 1 else {}))
    return path


def square(name, x, y, n=30, **more):
    return TL.record(name, [[x, y], [x + n, y], [x + n, y + n], [x, y + n]], (W, H), **more)


def shapes(stem):
    """The records of all shapefiles whose names begin so, by the full names of their columns, each with its first corner."""
    folder, out = os.path.dirname(stem), []
    for f in sorted(os.listdir(folder)):
        if f.startswith(os.path.basename(stem)) and f.endswith(".shp"):
            out += [dict(s["properties"], at=s["geometry"][0]) for s in SI.read_shapefile(os.path.join(folder, f))]
    return out


@pytest.fixture
def export(screen, tmp_path, monkeypatch):  # noqa: F811
    """export(way, polygons, **options) -> (rows of the CSV, records of the shapefiles, what the box says)."""
    pt, said = screen.pt, []
    (tmp_path / "project").mkdir()
    pt.project_folder, pt.project_name = str(tmp_path / "project"), "project"
    for kind in ("information", "warning", "critical"):
        monkeypatch.setattr(QtWidgets.QMessageBox, kind, staticmethod(lambda _w, _t, text, *a: said.append(text)))

    def run(way, polygons, options=OPTIONS):
        pt.all_polygons, pt._poly_norm_index_invalid = polygons, True
        rows = TL.exported(screen, **{k: v for k, v in options.items() if k not in TL.STATS})[1]
        said.clear()
        if way == "Export Shapefile":
            stem = str(tmp_path / "own")
            monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (stem + ".shp", "")))
            monkeypatch.setattr(ML.AnalysisOptionsDialog, "get_options", lambda self: dict(options))
            monkeypatch.setattr(ML.AnalysisOptionsDialog, "exec_", lambda self: QtWidgets.QDialog.Accepted)
            pt.polygon_manager._export_shapefile(list(polygons))
        else:
            more = dict({k: v for k, v in options.items() if k not in TL.STATS}, export_shapefile=True)
            if "background" in way:
                path, told = TL.in_background(screen, monkeypatch, **more)
                assert "shapefile: OK" in told
                said.append(told)
            else:
                path = pt.save_polygons_to_csv(options=dict(TL.STATS, processing_params=("sequential", 1, False), **more))
            columns, again = TL.read_csv(path)
            assert not [c for c in columns if c.startswith("_")]
            assert sorted([r[k] for k in STATISTICS] for r in again) == sorted([r[k] for k in STATISTICS] for r in rows)
            stem = os.path.splitext(path)[0]
        return rows, shapes(stem), "\n".join(said)
    return run


def compare(rows, found):
    """Every statistic of the CSV stands in the record of its own shape; returns how many were compared."""
    n, of_shape = 0, {}
    for r in rows:                     # (the CSV doubles the \\ of a path)
        key = os.path.normpath(r["Root Folder"]), r["File Name"], r["Object ID"], float(r["Centroid X"]), float(r["Centroid Y"])
        of_shape.setdefault(key, []).append(r)
    for (folder, name, ident, x, y), mine in of_shape.items():
        record, = [s for s in found if (s["Root Folder"], s["File Name"], s["Object ID"]) == (folder, name, ident)
                   and (s["type"] == "point" or (s["Centroid X"], s["Centroid Y"]) == (x, y))]
        if record["type"] == "point":
            assert [int(v) for v in record["at"]] == [x, y], "another point's numbers"
        for r in mine:
            band = r["Channel"] + "_" if len(mine) > 1 else ""
            for k in STATISTICS:                  # (what is the same in the bands of all shapes has one column)
                assert float(record.get(band + k, record.get(k))) == pytest.approx(float(r[k]), abs=1e-6), (ident, band + k)
                n += 1
            assert float(record["Pixel Count"]) == float(r["Pixel Count"])
    return n


@pytest.mark.parametrize("way", WAYS)
def test_every_band_of_the_csv_is_in_the_shapefile(export, tmp_path, way):
    five, three, grey = (image(tmp_path / "images", *a, flat=(200, 200)) for a in (
        ("five.tif", 5, np.uint16, 0), ("three.tif", 3, np.uint8, 1), ("grey.tif", 1, np.uint8, 2)))
    rows, found, said = export(way, {
        "crown": {f: square("crown", 40, 40, properties={"species": "Dipteryx"}) for f in (five, three, grey)},
        "flat": {f: square("flat", 205, 205) for f in (five, three)},             # (the bands have the same median there)
        "dots": {five: TL.record("dots", [[10.6, 10.2], [50, 60], [399.5, 700], [215.9, 215]], (W, H), type="point")}})
    bands = {f: len({r["Channel"] for r in rows if r["File Name"] == f}) for f in ("five.tif", "three.tif", "grey.tif")}
    assert bands == {"five.tif": 6, "three.tif": 4, "grey.tif": 1}                # (the formula with them)
    assert len(found) == 9 and compare(rows, found) == len(rows) * len(STATISTICS)
    outside, = [s for s in found if not s["Object ID"]]
    assert outside["at"] == (399.5, 700.0) and outside["R_Mean"] is None         # (a point beside the image)
    assert not re.search("too many|first band only|no statistics|no table", said), said
    one, = [s for s in found if s["filename"] == "grey.tif"]
    assert one["Channel"] == "Gray" and one["R_Mean"] is None and one["species"] == "Dipteryx"
    assert not [k for s in found for k in s if k.startswith("_")]


@pytest.mark.parametrize("way", WAYS)
def test_shapes_of_one_name_keep_their_own_numbers(export, tmp_path, way):
    days = [image(tmp_path / day, "ortho.tif", 3, seed=i) for i, day in enumerate(("day1", "day2"))]
    rows, found, _said = export(way, {
        "crown": {f: square("crown", 40, 40) for f in days},                      # images of one name in two folders
        "map_Dipteryx": {days[0]: square("Dipteryx", 100, 40)},                   # an import keeps the labels of its file
        "map_Dipteryx_02": {days[0]: square("Dipteryx", 200, 90)},
        "plot_point_3": {days[1]: square("plot_point_3", 300, 200)},              # (a set of points has such names)
        "dots": {f: TL.record("dots", [[7, 9], [60, 200]], (W, H), type="point") for f in days}})
    assert len(found) == 9 and compare(rows, found) == 9 * 4 * len(STATISTICS)
    assert sorted(s["group"] for s in found if s["name"] == "Dipteryx") == ["map_Dipteryx", "map_Dipteryx_02"]


@pytest.mark.parametrize("way", WAYS)
def test_each_point_has_its_own_numbers(export, tmp_path, way):
    """With a point beside the image there are fewer rows than points: each row went to the nearest point that was still
    free, up to two pixels away, so a point could get the numbers of its neighbour and the neighbour none."""
    path = image(tmp_path / "images", "three.tif", 3)
    points = [[11.95, 10.5], [-5, 10], [10.9, 10.5], [10.2, 10.1], [200.5, 100.5], [200.5, 101.5], [390, 400]]
    rows, found, _said = export(way, {"dots": {path: TL.record("dots", points, (W, H), type="point")}})
    pixels = tifffile.imread(path)
    for (x, y), s in zip(points, found):
        inside = 0 <= x < W and y < H
        assert s["at"] == (x, y) and s["R_Mean"] == (pixels[int(y), int(x), 0] if inside else None), (x, y)
    assert len(found) == len(points) and compare(rows, found) == 5 * 4 * len(STATISTICS)


def test_records_that_do_not_tell_their_point_go_to_no_other(tmp_path):
    path = image(tmp_path, "three.tif", 3)
    dots = {"g": {path: TL.record("dots", [[-5, 10], [20, 20], [30, 30]], (W, H), type="point")}}
    for numbers in ([2.0, 3.0], [1.0, 2.0, 3.0]):                    # (one point has none; as many as points)
        found, _crs, _said = SI.json_polygons_to_features(
            dots, str(tmp_path), stats_lookup={("g", path): [{"Mean": n} for n in numbers]})
        assert [f["properties"].get("Mean") for f in found] == (numbers if len(numbers) == 3 else [None] * 3)


@pytest.mark.parametrize("way", WAYS)
def test_numbers_of_another_day_take_no_statistic_s_place(export, tmp_path, way):
    """A shapefile of CanoPie, imported on the image of another day, brings its statistics as attributes of the polygons:
    they stood in the new shapefile, in the place of the new ones."""
    path = image(tmp_path / "images", "june.tif", 3)
    may = {"R_Mean": 39.4, "Mean": 1.5, "NDVI_Q5": 7.5, "File_Name": "may.tif", "Channel": "R", "species": "Dipteryx",
           "R_Standard": 2.5, "Standard_D": 2.5}                    # (cut to ten letters: without its _fields.csv)
    rows, found, _said = export(way, {
        "crown": {path: square("crown", 40, 40, properties=dict(may))},
        "gone": {path: square("gone", 900, 40, properties=dict(may))},
        "dots": {path: TL.record("dots", [[7, 9], [-3, 2]], (W, H), type="point", properties=dict(may))}})
    assert len(found) == 4 and compare(rows, found) == 2 * 4 * len(STATISTICS)
    for s in found:
        assert s["species"] == "Dipteryx" and s["R_Mean"] != 39.4 and not {"R_Standard", "File_Name"} & set(s)
        assert not {"Mean", "Standard_D", "Channel"} & set(s)      # (beside R_Mean an old `Mean` would be read as new)
        measured = s["name"] == "crown" or s["at"] == (7.0, 9.0)
        assert (s["R_Mean"] is not None) == measured               # (beside the image there is no number, not an old one)
        # ... it is there under the name it has in the CSV
        assert [s["prop_R_Mean"], s["prop_Mean"]] == ([39.4, 1.5] if measured else [None, None])


@pytest.mark.parametrize("way", WAYS)
def test_a_formula_with_the_name_of_the_classes(export, tmp_path, way):
    path = image(tmp_path / "images", "three.tif", 3)
    formulas = {"Prediction": "b1+b2", "R": "b1/100"}
    rows, found, _said = export(way, {"crown": {path: square("crown", 40, 40)},
                                      "dots": {path: TL.record("dots", [[7, 9], [60, 200]], (W, H), type="point")}},
                                dict(OPTIONS, band_math={"enabled": True, "formulas": formulas}))
    rows = [r for r in rows if r["Channel"] == "Prediction"]
    assert len(rows) == 3 and sorted(float(r["Mean"]) for r in rows) == pytest.approx(sorted(s["Prediction_Mean"] for s in found))


@pytest.mark.parametrize("way", WAYS)
def test_layers_under_shapes_of_one_name(export, screen, tmp_path, way):  # noqa: F811
    main, layer = (image(tmp_path / "images", n, 3, seed=i) for i, n in enumerate(("main.tif", "layer.tif")))
    fp = TL.project(screen, tmp_path, main, [layer])
    rows, found, _said = export(way, {g: {fp: square("Dipteryx", x, 40)} for g, x in (("map_1", 40), ("map_2", 200))})
    assert len(found) == 2 and compare([r for r in rows if not r["Layer"]], found) == 2 * 4 * len(STATISTICS)
    for s in found:
        for r in (r for r in rows if r["Layer"] and float(r["Centroid X"]) == s["Centroid X"]):
            assert float(s[f"L1_{r['Channel']}_Mean"]) == pytest.approx(float(r["Mean"]), abs=1e-6)


@pytest.mark.parametrize("way", WAYS[:2])
def test_the_classes_of_points_take_no_point_s_place(export, tmp_path, monkeypatch, way):
    """A classification writes a row "Prediction" for a set of points: it was put on the first one, in the place of its own."""
    path = image(tmp_path / "images", "three.tif", 3)
    monkeypatch.setattr(PT.ProjectTab, "shared_random_forest_model", _bundle(1), raising=False)
    points = [[10, 10], [50, 60], [90, 200], [150, 20], [399.5, 700]]
    rows, found, said = export(way, {"dots": {path: TL.record("dots", points, (W, H), type="point")}},
                               dict(OPTIONS, use_random_forest=True))
    assert [r["Channel"] for r in rows].count("Prediction") == 1
    rows = [r for r in rows if r["Channel"] != "Prediction"]
    assert compare(rows, found) == 4 * 4 * len(STATISTICS) and "matched" not in said
    pixels = tifffile.imread(path)
    for s in found[:4]:
        x, y = map(int, s["at"])
        assert s[f"Class {int(pixels[y, x, 0] > 128)} %"] == 100.0


@pytest.mark.parametrize("way", WAYS)
def test_more_columns_than_a_shapefile_takes(export, tmp_path, monkeypatch, way):
    path = image(tmp_path / "images", "five.tif", 5, np.uint16)
    monkeypatch.setattr(SI, "MOST_FIELDS", 40)
    rows, (shape,), said = export(way, {"crown": {path: square("crown", 40, 40)}})
    assert re.search(r"statistics of the first band only: those of all bands would make \d\d columns", said), said
    assert shape["Channel"] == "R" and "G_Mean" not in shape
    assert compare(rows[:1], [shape]) == len(STATISTICS)


def test_a_table_that_cannot_be_written_is_told(tmp_path):
    """The format has room for 2046 columns: a shapefile without a table came out, and nobody was told."""
    feature = {"geometry": [(0, 0), (1, 0), (1, 1), (0, 0)], "properties": {f"band_{i}": 1.5 for i in range(2100)}}
    (tmp_path / "wide.dbf").write_bytes(b"the table of an older shapefile")
    written, notes = SI.write_feature_collection([feature], str(tmp_path / "wide"))
    assert [os.path.basename(p) for p in written] == ["wide.shp"] and not (tmp_path / "wide.dbf").exists()
    assert "'wide.shp' has no table, so no names and no statistics: 2100 columns are too many for it" in notes
    feature["properties"] = {f"band_{i}": 1.5 for i in range(300)}
    _written, notes = SI.write_feature_collection([feature], str(tmp_path / "wide"))
    assert "'wide.shp' has 300 columns: QGIS reads all of them, ArcGIS only the first 255" in notes
    assert SI.read_shapefile(str(tmp_path / "wide.shp"))[0]["properties"]["band_299"] == 1.5
