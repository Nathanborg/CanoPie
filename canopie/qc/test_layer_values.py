"""What polygons measure on the layers of an image (layer_values.py): in the CSV, the tables, the shapefile.

The numbers are checked against the pixels of the layer's file, read here, under the outline where it must lie there by
the geometry the files were written with. The pictures are noise: an outline one pixel off gives other numbers."""
import csv
import os

import cv2
import numpy as np
import pytest
import tifffile

from .. import layer_values as LV
from .. import project_tab as PT
from .. import view_alignment as VA
from .. import viewer_layers as VL
from .test_dsm_geometry import _no_dsm_hint_left_behind, _private_exif_cache, dsm_scene  # noqa: F401 (fixtures)
from .test_viewer_layers import X0, Y0, write
from .test_viewer_layers_screen import screen  # noqa: F401 (a fixture)

pytestmark = [pytest.mark.extraction, pytest.mark.io]

W, H, PX = 400, 300, 0.5
#: an outline on the main image, in its pixels, and a set of points
RING = np.array([[101.3, 60.2], [180.9, 71.7], [201.4, 140.8], [150.2, 190.1], [90.6, 150.3]])
POINTS = np.array([[20.4, 30.6], [399.7, 5.5], [450.0, 20.0], [210.5, 200.2]])
STATS = {"stats": {"mean": True, "median": True, "std": True, "quantiles": [5.0, 95.0]}, "include_exif": False}


def noise(h, w, n, dtype, seed):
    rng = np.random.default_rng(seed)
    if np.dtype(dtype).kind == "f":
        return rng.normal(0.4, 0.2, (h, w, n)).astype(dtype)
    return rng.integers(1, np.iinfo(dtype).max, (h, w, n), dtype=dtype, endpoint=True)


def record(name, points, ref=(W, H), **more):
    return dict({"name": name, "points": [list(map(float, p)) for p in points], "type": "polygon",
                 "coord_space": "image", "image_ref_size": {"w": ref[0], "h": ref[1]}}, **more)


def under(arr, ring):
    """The pixels of (h, w, C) under an outline, as CanoPie takes them: corners rounded down, the edge along."""
    m = np.zeros(arr.shape[:2], np.uint8)
    cv2.fillPoly(m, [np.floor(ring).astype(np.int32)], 1)
    return arr[m > 0].astype(np.float64)


def project(screen, tmp_path, main, layers=(), polygons=None):
    """`main` in a viewer of a project, these files over it, and its polygons."""
    v, = screen.open(main)
    folder = tmp_path / "project"
    folder.mkdir(exist_ok=True)
    screen.pt.project_folder, screen.pt.project_name = str(folder), "project"
    if layers:
        screen.add(main, *layers)
    fp = v.image_data.filepath
    screen.pt.all_polygons = {g: {fp: r} for g, r in (polygons or {"crown": record("crown", RING)}).items()}
    return fp


def exported(screen, mode=("sequential", 1, False), **opts):
    """(columns, rows) of the CSV of the project."""
    path = screen.pt.save_polygons_to_csv(options=dict(STATS, processing_params=mode, **opts))
    if mode[2]:
        return path
    return read_csv(path)


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        rows = list(r)
        return r.fieldnames, rows


def check(rows, arr, ring, names=None):
    """These rows, one for each band, are the statistics of `arr` under `ring`."""
    v = under(arr, ring)
    assert len(rows) == arr.shape[2] and len(v) > 5, (len(rows), arr.shape)
    for b, row in enumerate(rows):
        x = v[:, b][np.isfinite(v[:, b])]
        assert int(row["Pixel Count"]) == len(x)
        for col, want in (("Mean", x.mean()), ("Median", np.median(x)), ("Standard Deviation", x.std()),
                          ("Q5", np.percentile(x, 5)), ("Q95", np.percentile(x, 95))):
            assert float(row[col]) == pytest.approx(want, rel=2e-5, abs=1e-6), (row["Layer"], row["Channel"], col)
    if names:
        assert [r["Channel"] for r in rows] == names


# ---------------- every kind of file, against its own pixels ----------------
def plain_files(folder):
    """{file: (its pixels (h, w, C) as they are in it, main image's pixels -> its own)}, none with a georeference."""
    out, same, half = {}, (1.0, 1.0), (0.5, 0.5)

    def tif(name, arr, k, **kw):
        tifffile.imwrite(str(folder / name), arr, **kw)
        out[str(folder / name)] = arr if arr.ndim == 3 and arr.shape[2] < 20 else np.moveaxis(np.atleast_3d(arr), 0, -1), k
    tif("interleaved.tif", noise(H, W, 5, np.uint16, 1), same, planarconfig="contig", photometric="minisblack")
    tif("planar.tif", np.moveaxis(noise(H // 2, W // 2, 6, np.uint16, 2), -1, 0), half, planarconfig="separate",
        photometric="minisblack")
    pages = np.moveaxis(noise(H, W, 4, np.float32, 3), -1, 0).copy()
    pages[:, 100:110, 120:150] = np.nan
    tif("pages.tif", pages, same, photometric="minisblack")

    def cv(name, arr, k, *how):
        path = str(folder / name)
        cv2.imwrite(path, arr, list(how))
        back = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        back = back[:, :, None] if back.ndim == 2 else back[:, :, [2, 1, 0] + list(range(3, back.shape[2]))]
        out[path] = back, k
    cv("photo.jpg", noise(H, W, 3, np.uint8, 4), same, cv2.IMWRITE_JPEG_QUALITY, 90)
    cv("grey.jpg", noise(H, W, 1, np.uint8, 5)[:, :, 0], same)
    cv("rgba.png", noise(H * 2, W * 2, 4, np.uint8, 6), (2.0, 2.0))
    cv("deep.png", noise(H, W, 3, np.uint16, 7), same)
    cv("old.bmp", noise(H, W, 3, np.uint8, 8), same)
    return out


def test_layers_of_every_kind_are_measured_on_their_own_pixels(screen, tmp_path):
    main = str(tmp_path / "main.tif")
    own = noise(H, W, 3, np.uint8, 0)
    tifffile.imwrite(main, own, photometric="rgb")
    files = plain_files(tmp_path)
    fp = project(screen, tmp_path, main, files)
    columns, rows = exported(screen)
    at = columns.index("File Name")
    assert columns[at + 1:at + 4] == list(LV.COLUMNS)
    check([r for r in rows if not r["Layer"]], own, RING, ["R", "G", "B"])
    for path, (arr, k) in files.items():
        mine = [r for r in rows if r["Layer"] == os.path.basename(path)]
        check(mine, arr, RING * k)
        assert {(r["File Name"], r["Object ID"], r["Layer Placement"]) for r in mine} == {
            ("main.tif", "crown", "same frame")}
        assert {(r["Centroid X"], r["Centroid Y"], r["Root ID"], r["Root Folder"]) for r in mine} == {
            (r["Centroid X"], r["Centroid Y"], r["Root ID"], r["Root Folder"]) for r in rows if not r["Layer"]}
        assert {r["Layer Folder"] for r in mine} == {tmp_path.as_posix()}
    assert len(rows) == 3 + sum(a.shape[2] for a, _k in files.values())
    assert "8 added layers measured too" in screen.pt._layers_note and "NOT" not in screen.pt._layers_note
    assert screen.pt.all_polygons == {"crown": {fp: record("crown", RING)}}          # (nothing was left in it)


def test_a_geotiff_on_another_grid_and_in_another_system_is_measured_there(screen, tmp_path):
    main = write(tmp_path / "main.tif", noise(H, W, 3, np.uint8, 0), X0, Y0, PX)
    fine = noise(900, 1100, 4, np.uint16, 1)
    write(tmp_path / "fine.tif", fine, X0 + 20.03, Y0 - 10.04, 0.1, photometric="minisblack", planarconfig="contig")
    coarse = noise(90, 120, 1, np.float32, 2)[:, :, 0]
    coarse[20:23, 30:34] = -9999.0
    write(tmp_path / "coarse.tif", coarse, X0 - 10.0, Y0 + 12.0, 2.0, nodata=-9999)
    from pyproj import Transformer
    lon, lat = Transformer.from_crs(32617, 4326, always_xy=True).transform(X0, Y0)
    deg = noise(600, 800, 3, np.uint8, 3)
    write(tmp_path / "degrees.tif", deg, lon - 0.0001, lat + 0.0001, 4e-6, epsg=4326)
    layers = [str(tmp_path / n) for n in ("fine.tif", "coarse.tif", "degrees.tif")]
    project(screen, tmp_path, main, layers)
    _c, rows = exported(screen)
    of = lambda name: [r for r in rows if r["Layer"] == name]
    metres = RING * PX
    check(of("fine.tif"), fine, (metres - (20.03, 10.04)) / 0.1)
    coarse = np.where(coarse == -9999, np.nan, coarse)[:, :, None]
    check(of("coarse.tif"), coarse, (metres + (10.0, 12.0)) / 2.0, ["Gray"])
    lo, la = Transformer.from_crs(32617, 4326, always_xy=True).transform(X0 + metres[:, 0], Y0 - metres[:, 1])
    check(of("degrees.tif"), deg, np.column_stack(((lo - lon + 0.0001) / 4e-6, (lat + 0.0001 - la) / 4e-6)))
    assert {r["Layer Placement"] for r in rows if r["Layer"]} == {"georeference"}


# ---------------- the image itself ----------------
def plain(folder, name, arr):
    if arr.shape[2] == 1:
        tifffile.imwrite(str(folder / name), arr[:, :, 0])
    else:
        tifffile.imwrite(str(folder / name), arr, planarconfig="contig",
                         photometric="rgb" if arr.shape[2] == 3 else "minisblack")
    return str(folder / name)


def of_image(rows):
    """The rows of the image itself, but for what changes from one export to the next."""
    return [{k: v for k, v in r.items() if k not in (*LV.COLUMNS, "FakePath")} for r in rows if not r.get("Layer")]


def test_the_rows_of_the_image_are_those_it_had(screen, tmp_path):
    main, layer = (plain(tmp_path, n, noise(H, W, 3, np.uint8, i)) for i, n in enumerate(("main.tif", "layer.tif")))
    fp = project(screen, tmp_path, main)
    screen.pt.all_polygons["trees"] = {fp: record("trees", POINTS, type="point")}
    columns, rows = exported(screen)
    assert not set(LV.COLUMNS) & set(columns) and len(rows) == 3 + 3 * 3 and screen.pt._layers_note == ""
    screen.add(main, layer)
    screen.L.set_visible(main, VL.norm(layer), False)                    # (hidden: measured all the same)
    more, all_rows = exported(screen)
    assert [c for c in more if c not in LV.COLUMNS] == columns and of_image(all_rows) == of_image(rows)
    assert len(all_rows) == 2 * len(rows)
    without = exported(screen, layers=False)                             # (the option of the export's window)
    assert without[0] == columns and of_image(without[1]) == of_image(rows) and len(without[1]) == len(rows)


# ---------------- points, masks, shrinking ----------------
def test_points_keep_their_numbers_on_a_layer(screen, tmp_path):
    main, own = str(tmp_path / "main.tif"), noise(H, W, 3, np.uint8, 0)
    write(main, own, X0, Y0, PX)
    layer = noise(200, 200, 5, np.uint16, 1)                             # the right half, pixels of 0.6 m
    write(tmp_path / "layer.tif", layer, X0 + 100.0, Y0 - 3.0, 0.6, photometric="minisblack", planarconfig="contig")
    points = np.array([[20.4, 30.6], [390.7, 9.5], [450.0, 20.0], [210.5, 200.2], [399.9, 299.9], [300.0, 100.0]])
    project(screen, tmp_path, main, [tmp_path / "layer.tif"], {"trees": record("trees", points, type="point")})
    _c, rows = exported(screen)
    image, on_layer = {}, {}
    for r in rows:
        image.setdefault(r["Object ID"], []).append(r) if not r["Layer"] else \
            on_layer.setdefault(r["Object ID"], []).append(r)
    on = [p for p in points if p[0] < W and p[1] < H]
    assert list(image) == [f"trees_point_{i}" for i in range(5)] and len(on) == 5
    want = {}
    for i, (x, y) in enumerate(on):
        x, y = (v + 0.5 * (v == int(v)) for v in (x, y))                 # (whole numbers: that pixel)
        c, r = (x * PX - 100.0) / 0.6, (y * PX - 3.0) / 0.6
        if 0 <= c < 200 and 0 <= r < 200:
            want[f"trees_point_{i}"] = layer[int(r), int(c)].tolist()
    assert {k: [float(r["Mean"]) for r in rs] for k, rs in on_layer.items()} == want
    assert list(want) == ["trees_point_1", "trees_point_2", "trees_point_4"]
    for name, rs in on_layer.items():
        assert {(r["Centroid X"], r["Centroid Y"]) for r in rs} == {(r["Centroid X"], r["Centroid Y"]) for r in image[name]}


def test_what_is_masked_on_the_image_is_masked_on_its_layers(screen, tmp_path):
    own, over = noise(H, W, 3, np.uint8, 0), noise(H, W, 3, np.uint8, 1)
    main, layer = plain(tmp_path, "main.tif", own), plain(tmp_path, "layer.tif", over)
    hole = np.array([[120, 80], [170, 80], [170, 130], [120, 130]])
    fp = project(screen, tmp_path, main, [layer], {
        "crown": record("crown", RING), "hole": record("hole", hole),
        "within": record("within", [[130, 90], [160, 90], [160, 120]]),
        "trees": record("trees", [[125.0, 85.0], [50.0, 50.0]], type="point")})
    screen.pt._write_json_safely(screen.pt._ax_path_for(fp), {"mask_polygon": {"enabled": True, "names": ["hole"]}})
    screen.pt.invalidate_caches_for_file(fp)
    _c, rows = exported(screen)
    pick = lambda name, layer: [r for r in rows if r["Object ID"] == name and bool(r["Layer"]) == layer]
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.floor(RING).astype(np.int32)], 1)
    cv2.fillPoly(m, [hole.astype(np.int32)], 0)
    for arr, rs in ((own, pick("crown", False)), (over, pick("crown", True))):
        assert len(rs) == 3
        for b, r in enumerate(rs):
            assert int(r["Pixel Count"]) == m.sum() and float(r["Mean"]) == pytest.approx(arr[m > 0][:, b].mean(), rel=1e-5)
    assert [r["Pixel Count"] for r in pick("within", False)] == [r["Pixel Count"] for r in pick("within", True)] == ["0"] * 3
    assert pick("hole", True) == [] and not pick("trees_point_0", True) and len(pick("trees_point_1", True)) == 3


def test_a_polygon_is_shrunk_on_its_image_and_carried_then(screen, tmp_path):
    main = plain(tmp_path, "main.tif", noise(H, W, 3, np.uint8, 0))
    fine = noise(2 * H, 2 * W, 1, np.float32, 1)
    layer = plain(tmp_path, "fine.tif", fine)
    project(screen, tmp_path, main, [layer])
    _c, rows = exported(screen, shrink={"enabled": True, "factor": 0.1, "swell": False})
    ring = np.asarray(screen.pt.shrink_or_swell_shapely_polygon(RING.tolist(), factor=0.1, swell=False))
    check([r for r in rows if r["Layer"]], fine, 2 * ring)
    assert int(rows[0]["Pixel Count"]) < 0.95 * len(under(fine[::2, ::2], RING))


# ---------------- edits ----------------
AX = {"crop_rect": {"x": 60, "y": 40, "width": 300, "height": 240}, "crop_rect_ref_size": {"w": W, "h": H}, "rotate": 90}


def test_an_edited_image_does_not_edit_its_layers(screen, tmp_path):
    """Its polygons are drawn on the cropped and turned picture. The layer has the SAME name, in another folder: the .ax
    is found by name."""
    own, over = noise(H, W, 3, np.uint8, 0), noise(H, W, 3, np.uint16, 1)
    (tmp_path / "other").mkdir()
    main, layer = plain(tmp_path, "photo.tif", own), plain(tmp_path / "other", "photo.tif", over)
    fp = project(screen, tmp_path, main, [layer])
    ax = dict(AX, band_expression="b1*0+7")
    screen.pt._write_json_safely(screen.pt._ax_path_for(fp), ax)
    screen.pt.invalidate_caches_for_file(fp)
    ring = VA.raw_to_export(RING, ax, W, H)
    screen.pt.all_polygons = {"crown": {fp: record("crown", ring, (240, 300))}}
    _c, rows = exported(screen)
    check([r for r in rows if r["Layer"]], over, RING)
    assert {r["Layer"] for r in rows} == {"", "other/photo.tif"} and {r["File Name"] for r in rows} == {"photo.tif"}
    assert 7.0 in {float(r["Mean"]) for r in rows if not r["Layer"]}     # (its own edits are there)


def test_a_layer_that_is_an_image_of_the_project_is_read_with_its_edits(screen, tmp_path):
    a, b = noise(H, W, 3, np.uint8, 0), noise(H, W, 3, np.uint8, 1)
    fa, fb = plain(tmp_path, "a.tif", a), plain(tmp_path, "b.tif", b)
    screen.open(fa, fb)
    (tmp_path / "project").mkdir()
    screen.pt.project_folder, screen.pt.project_name = str(tmp_path / "project"), "project"
    screen.add(fa, fb)
    ax = dict(AX, band_expression="b1+b2")
    screen.pt._write_json_safely(screen.pt._ax_path_for(fb), ax)
    screen.pt.invalidate_caches_for_file(fb)
    ring = VA.raw_to_export(RING, ax, W, H)
    screen.pt.all_polygons = {"crown": {fa: record("crown", RING)}, "same": {fb: record("same", ring, (240, 300))}}
    _c, rows = exported(screen)
    stat = lambda r: [r[k] for k in ("Channel", "Pixel Count", "Mean", "Median", "Standard Deviation", "Scene Mean")
                      if k in r]
    there, itself = [r for r in rows if r["Layer"]], [r for r in rows if r["Object ID"] == "same"]
    assert there and list(map(stat, there)) == list(map(stat, itself))
    assert {r["File Name"] for r in there} == {"a.tif"} and {r["Object ID"] for r in there} == {"crown"}


# ---------------- alignments, and a relief ----------------
def test_the_edges_of_an_outline_bend_with_the_alignment():
    at = np.array([[50.0, 40.0], [350.0, 50.0], [200.0, 150.0], [60.0, 250.0], [340.0, 260.0], [200.0, 20.0]])
    from .. import layer_align as LA
    warp = LA.fit_points([[1, 0, 0], [0, 1, 0]], np.column_stack((at, at + [[8, 2], [-9, 4], [0, 14], [6, -7], [1, 3], [-3, 9]])))
    where = VL.Placement(W, H, W, H, lambda p: VA.warp_forward(warp, p), lambda p: VA.warp_inverse(warp, p), "own")
    square = np.array([[60.0, 30.0], [340.0, 30.0], [340.0, 270.0], [60.0, 270.0]])
    got, small = LV.carry(where, [square, square * 0.02 + 100])
    t = np.linspace(0, 1, 200, endpoint=False)[:, None]
    fine = np.vstack([a * (1 - t) + b * t for a, b in zip(square, np.roll(square, -1, axis=0))])
    true = VA.warp_forward(warp, fine)
    far = [abs(cv2.pointPolygonTest(np.float32(got).reshape(-1, 1, 2), (float(x), float(y)), True)) for x, y in true]
    assert max(far) < 0.2 and 4 < len(got) < 80 and len(small) == 4
    straight = VA.warp_forward(warp, square)
    assert max(abs(cv2.pointPolygonTest(np.float32(straight).reshape(-1, 1, 2), (float(x), float(y)), True))
               for x, y in true) > 2                                     # (the four corners alone are wrong)


@pytest.mark.parametrize("way", ["frame over mosaic", "mosaic over frame"])
def test_a_crown_is_carried_over_the_relief(screen, tmp_path, dsm_scene, way):  # noqa: F811
    """The crown of the orthomosaic on the raw frame laid over it, and the other way round. It stands 30 m above the
    ground: laid flat it would come out tens of pixels off."""
    crown = record("crown", dsm_scene.truth_raw(), (800, 600))
    main, layer, rec, there = ((dsm_scene.ortho, dsm_scene.frame, dict(dsm_scene.rec, name="crown"), dsm_scene.truth_raw())
                               if way == "frame over mosaic" else (dsm_scene.frame, dsm_scene.ortho, crown, dsm_scene.P))
    where = VL.place(main, {}, layer, dsm={"dsm": dsm_scene.dsm, "frame_align": True})
    got, = LV.carry(where, [np.asarray(rec["points"], np.float64)])
    assert where.how == "dsm" and np.abs(got - there).max() < 1.0
    project(screen, tmp_path, main, [layer], {"crown": rec})
    _c, rows = exported(screen)
    mine = [r for r in rows if r["Layer"]]
    assert {r["Layer Placement"] for r in mine} == {"DSM"} and [r["Channel"] for r in mine] == ["R", "G", "B"]
    pixels = under(cv2.imread(layer)[:, :, ::-1] if way == "frame over mosaic" else tifffile.imread(layer), there)
    for b, r in enumerate(mine):
        assert int(r["Pixel Count"]) == pytest.approx(len(pixels), rel=0.02)
        assert float(r["Mean"]) == pytest.approx(pixels[:, b].mean(), rel=0.01)


# ---------------- what is left out is told ----------------
def test_what_could_not_be_measured_is_told(screen, tmp_path):
    main = write(tmp_path / "main.tif", noise(H, W, 3, np.uint8, 0), X0, Y0, PX)
    write(tmp_path / "corner.tif", noise(60, 60, 1, np.uint8, 1)[:, :, 0], X0 + 60, Y0 - 40, PX)
    cv2.imwrite(str(tmp_path / "photo.jpg"), noise(200, 310, 3, np.uint8, 2))
    write(tmp_path / "gone.tif", noise(H, W, 3, np.uint8, 3), X0, Y0, PX)
    write(tmp_path / "far.tif", noise(50, 50, 3, np.uint8, 4), X0 + 9000, Y0, PX)
    layers = [tmp_path / n for n in ("corner.tif", "photo.jpg", "gone.tif", "far.tif")]
    project(screen, tmp_path, main, layers, {"crown": record("crown", RING), "away": record("away", RING + [150, 100])})
    gone = screen.L.layer(main, VL.norm(tmp_path / "gone.tif"))
    gone.update(path=str(tmp_path / "moved" / "gone_.tif"), rel=None)    # (it cannot be deleted while it is open)
    _c, rows = exported(screen)
    assert {(r["Layer"], r["Object ID"]) for r in rows} == {("", "crown"), ("", "away"), ("corner.tif", "crown")}
    said = screen.pt._layers_note
    assert said.startswith("1 added layer measured too") and "1 time a polygon lies outside of a layer" in said
    for name, why in (("photo.jpg", "align it first"), ("gone_.tif", "not found"), ("far.tif", "does not overlap")):
        assert any(name in part and why in part and part.startswith("NOT measured") for part in said.split("; ")), \
            (name, said.split("; "))


def test_a_fault_in_the_layers_does_not_stop_the_export(screen, tmp_path, monkeypatch):
    main, layer = (plain(tmp_path, n, noise(H, W, 3, np.uint8, i)) for i, n in enumerate(("main.tif", "layer.tif")))
    project(screen, tmp_path, main, [layer])

    def broken(*a, **k):
        raise RuntimeError("out of luck")
    monkeypatch.setattr(LV, "jobs", broken)
    columns, rows = exported(screen)
    assert len(rows) == 3 and not set(LV.COLUMNS) & set(columns)
    assert screen.pt._layers_note == "WARNING: the added layers were NOT measured (out of luck)"


# ---------------- the other ways out ----------------
def in_background(screen, monkeypatch, **opts):
    """The same export by the Export Manager's thread: (path of the CSV, what it says at the end)."""
    began, said = [], []

    class Manager:
        add_export = staticmethod(lambda worker, path: began.append((worker, path)))
        show = raise_ = staticmethod(lambda: None)
    monkeypatch.setattr(PT.ExportManagerDialog, "get_instance", classmethod(lambda cls, *a: Manager))
    assert exported(screen, ("multiprocessing", 1, True), **opts) is None
    (worker, path), = began
    worker.finished.connect(lambda *a: said.append(a))
    worker.start()
    assert screen.pump(60, lambda: said)
    worker.wait()
    assert said[0][1], said
    return path, said[0][2]


def test_the_export_in_the_background_writes_the_same_rows(screen, tmp_path, monkeypatch):
    main = write(tmp_path / "main.tif", noise(H, W, 3, np.uint8, 0), X0, Y0, PX)
    write(tmp_path / "coarse.tif", noise(90, 120, 5, np.uint16, 2), X0 - 10.0, Y0 + 12.0, 2.0, photometric="minisblack",
          planarconfig="contig")
    fp = project(screen, tmp_path, main, [tmp_path / "coarse.tif"])
    screen.pt.all_polygons["trees"] = {fp: record("trees", POINTS, type="point")}
    ways = [exported(screen, mode) for mode in (("sequential", 1, False), ("multiprocessing", 1, False),
                                                ("threading", 2, False))]
    path, said = in_background(screen, monkeypatch)
    ways.append(read_csv(path))
    assert "1 added layer measured too" in said
    same = lambda rows, keys: sorted(tuple((k, r.get(k) if k not in PATHS else r[k].replace("\\\\", "\\")) for k in keys)
                                     for r in rows)
    keys = [c for c in ways[0][0] if c in ways[-1][0] and c != "FakePath"]
    assert set(LV.COLUMNS) <= set(keys) and {"Mean", "Pixel Count", "Q95", "Centroid X", "Object ID", "Root ID"} <= set(keys)
    for columns, rows in ways[1:]:
        assert same(rows, keys) == same(ways[0][1], keys) and len(rows) == 3 + 9 + 5 + 15


PATHS = ("Root Folder", "Layer Folder")


def test_the_exif_of_a_layer_is_its_own(screen, tmp_path, monkeypatch):
    main, layer = (plain(tmp_path, n, noise(H, W, 3, np.uint8, i)) for i, n in enumerate(("main.tif", "layer.tif")))
    project(screen, tmp_path, main, [layer])
    asked = []

    def exif(paths, ask=False):
        asked.append(sorted(map(os.path.basename, paths)))
        return {p: {"Model": os.path.basename(p).upper()} for p in paths}
    monkeypatch.setattr(screen.pt, "_get_exif_data_with_optional_path", exif)
    columns, rows = exported(screen, include_exif=True)
    model, = [c for c in columns if "Model" in c]
    assert asked == [["layer.tif", "main.tif"]]
    assert {(r["Layer"], r[model]) for r in rows} == {("", "MAIN.TIF"), ("layer.tif", "LAYER.TIF")}


def test_the_shapefile_has_the_layers_in_the_shape_s_record(screen, tmp_path, monkeypatch):
    shapefile = pytest.importorskip("shapefile")
    own, over = noise(H, W, 3, np.uint8, 0), noise(H, W, 5, np.uint16, 1)
    main = write(tmp_path / "main.tif", own, X0, Y0, PX)
    write(tmp_path / "five.tif", over, X0, Y0, PX, photometric="minisblack", planarconfig="contig")
    write(tmp_path / "grey.tif", own[:, :, 1], X0, Y0, PX)
    fp = project(screen, tmp_path, main, [tmp_path / "five.tif", tmp_path / "grey.tif"])
    screen.pt.all_polygons["trees"] = {fp: record("trees", POINTS, type="point")}

    def features(csv_path):
        """Each shape's record, by the names its fields had before they were cut to ten letters."""
        out, stem = [], os.path.splitext(csv_path)[0]
        for shp in sorted(f for f in os.listdir(os.path.dirname(csv_path))
                          if f.startswith(os.path.basename(stem)) and f.endswith(".shp")):
            shp = os.path.join(os.path.dirname(csv_path), shp[:-4])
            legend = [f for f in os.listdir(os.path.dirname(csv_path)) if f.startswith(os.path.basename(shp))
                      and f.endswith("fields.csv")]
            with open(os.path.join(os.path.dirname(csv_path), legend[0]), encoding="utf-8-sig") as f:
                full = {r[0]: r[1] for r in csv.reader(f)}
            with shapefile.Reader(shp) as r:
                out += [{full.get(k, k): v for k, v in rec.as_dict().items()} for rec in r.records()]
        return out
    path = screen.pt.save_polygons_to_csv(options=dict(STATS, processing_params=("sequential", 1, False),
                                                       export_shapefile=True))
    _c, rows = read_csv(path)
    records = features(path)
    assert len(records) == 1 + 4                                         # (no shape twice)
    order = [os.path.basename(x["path"]) for x in screen.L.layers(main)]
    outside, = [r for r in records if not r["L1"]]
    assert outside["Object ID"] in (None, "")                            # (the point that is not on the image)
    for r in [r for r in records if r is not outside]:
        assert [r["L1"], r["L2"]] == order
        for n, layer in enumerate(order, 1):
            mine = [x for x in rows if x["Object ID"] == r["Object ID"] and x["Layer"] == layer]
            assert len(mine) == (5 if layer == "five.tif" else 1)
            for x in mine:
                for stat in ("Mean", "Pixel Count"):
                    assert float(r[f"L{n}_{x['Channel']}_{stat}"]) == pytest.approx(float(x[stat]), rel=1e-5)
        twin, = [x for x in rows if x["Object ID"] == r["Object ID"] and not x["Layer"] and x["Channel"] == "G"]
        assert float(r["G_Mean"]) == pytest.approx(float(twin["Mean"]), rel=1e-5)
    path2, said = in_background(screen, monkeypatch, export_shapefile=True)
    key = lambda r: sorted((k, str(v)) for k, v in r.items() if k != "FakePath")
    assert "layer" in said and sorted(map(key, features(path2))) == sorted(map(key, records))


def test_the_statistics_table_has_the_layers_too(screen, tmp_path, monkeypatch):
    main, layer = (plain(tmp_path, n, noise(H, W, 3, np.uint8, i)) for i, n in enumerate(("main.tif", "layer.tif")))
    fp = project(screen, tmp_path, main, [layer])
    monkeypatch.setattr(screen.pt, "_stats_inputs", lambda *a, **k: (dict(STATS), {}, [], False))
    rows = screen.pt.stats_rows_for_polygons([("crown", fp)])
    assert [r.get("Layer") for r in rows] == [None] * 3 + ["layer.tif"] * 3
    tables = []

    def look(dlg):
        t, = dlg.findChildren(PT.QtWidgets.QTableWidget)
        heads = [t.horizontalHeaderItem(i).text() for i in range(t.columnCount())]
        tables.append((heads, [t.item(3, heads.index("Layer")).text() if "Layer" in heads else None],
                       [x.text() for x in dlg.findChildren(PT.QtWidgets.QLabel)]))
    monkeypatch.setattr(PT.QtWidgets.QDialog, "exec_", look)
    screen.pt._show_stats_rows_dialog(rows)
    heads, (name,), labels = tables.pop()
    assert heads[3:8] == ["File Name", *LV.COLUMNS, "Object ID"] and name == "layer.tif"
    assert any("1 added layer measured too" in x for x in labels)
    lookup = screen.pt.compute_shapefile_stats({"crown": {fp: screen.pt.all_polygons["crown"][fp]}}, dict(STATS))
    one, = lookup[("crown", fp)]                                         # (a record has all bands)
    assert one["L1"] == "layer.tif" and one["L1_B_Mean"] == pytest.approx(rows[5]["Mean"])
    assert one["B_Mean"] == pytest.approx(rows[2]["Mean"])


def test_the_option_is_there_when_there_are_layers(screen, tmp_path):
    from ..machine_learning_manager import AnalysisOptionsDialog
    main, layer = (plain(tmp_path, n, noise(H, W, 3, np.uint8, i)) for i, n in enumerate(("main.tif", "layer.tif")))
    project(screen, tmp_path, main)
    dlg = AnalysisOptionsDialog(screen.pt)
    assert dlg.chk_layers.isHidden() and dlg.get_options()["layers"] is True
    screen.add(main, layer)
    dlg = AnalysisOptionsDialog(screen.pt)
    assert not dlg.chk_layers.isHidden() and dlg.chk_layers.text().startswith("Also the values of the added layer")
    dlg.chk_layers.setChecked(False)
    assert dlg.get_options()["layers"] is False


def test_canceled_while_the_layers_are_placed(screen, tmp_path, monkeypatch):
    main, layer = (plain(tmp_path, n, noise(H, W, 3, np.uint8, i)) for i, n in enumerate(("main.tif", "layer.tif")))
    fp = project(screen, tmp_path, main, [layer])
    dialog = PT.QtWidgets.QProgressDialog("...", "Cancel", 0, 10)
    place = LV._Spot.place

    def slow(spot):
        dialog.cancel()
        place(spot)
    monkeypatch.setattr(LV._Spot, "place", slow)
    items = [("crown", fp, screen.pt.all_polygons["crown"][fp])]
    assert LV.jobs(screen.pt, items, {}, dialog) is None
    got = []
    monkeypatch.setattr(LV, "jobs", lambda *a, **k: got.append(a) or None)
    assert screen.pt.save_polygons_to_csv(options=dict(STATS, processing_params=("sequential", 1, False))) is None
    assert got and not list((tmp_path / "project").rglob("*.csv"))


@pytest.mark.parametrize("before", [True, False])
def test_a_photo_that_asks_to_be_turned(screen, tmp_path, monkeypatch, before):
    """A camera held upright writes "turn it" into the EXIF. CanoPie turns no image, but read the size of such a photo
    turned (`before`) until photos told it in their header: the polygons drawn then are still on their trees."""
    from PIL import Image
    from PyQt5 import QtCore, QtGui

    from .. import shapefile_io
    from ..image_viewer import EditablePolygonItem
    photo, exif = str(tmp_path / "photo.jpg"), Image.Exif()
    exif[0x0112] = 6
    Image.fromarray(noise(H, W, 3, np.uint8, 0)).save(photo, quality=95, exif=exif)
    own = np.asarray(Image.open(photo))
    fp = project(screen, tmp_path, photo, polygons={})
    v = screen.viewers()["photo.jpg"]
    assert shapefile_io._raw_image_dims(fp) == own.shape[:2] == (H, W)
    with monkeypatch.context() as m:
        if before:
            m.setattr(shapefile_io, "_raw_image_dims", lambda _fp: (W, H))
        r = v._image.sceneBoundingRect()
        item = EditablePolygonItem(QtGui.QPolygonF([QtCore.QPointF(r.x() + x * r.width() / W, r.y() + y * r.height() / H)
                                                    for x, y in np.floor(RING)]))
        v._scene.addItem(item)
        v.pending_group_name = "crown"
        v.polygon_drawn.emit(item)
        screen.pt._flush_dirty_polygons()
    assert screen.pt.all_polygons["crown"][fp]["image_ref_size"] == ({"w": H, "h": W} if before else {"w": W, "h": H})
    screen.pt.refresh_viewer()
    screen.loaded("photo.jpg")
    v = screen.viewers()["photo.jpg"]
    assert screen.pump(5, v.get_all_polygons)
    r, (item,) = v._image.sceneBoundingRect(), v.get_all_polygons()
    at = [item.mapToScene(p) for p in item.polygon]
    assert np.allclose([((p.x() - r.x()) * W / r.width(), (p.y() - r.y()) * H / r.height()) for p in at],
                       np.floor(RING), atol=0.01)
    check(exported(screen)[1], own, np.floor(RING) + 0.01)
