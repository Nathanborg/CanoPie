"""Points on an image too large to be read whole have every row, and every value, of points on a small one.

The rows of a formula (an NDVI, ...) were missing there, which only the log said. A set of points spread over the image
was read as the box around all of them: refused above 1 GB, so the set had no rows, no values in the ML Manager's CSV and
no part in a training, and downloaded nearly whole when the image is on a server. And `mean(b1)` was the number of the
window that was read, for polygons too, without a word.

Every test compares with the same image read whole, or with its pixels as they were written."""
import json

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from .. import lazy_analysis as LA
from .. import project_tab as PT
from .. import raster_reader as rr
from ..utils import takes_whole_band
from . import test_layer_values as TL
from .test_layer_inspect_and_table import Table
from .test_ml_lost_polygons import ml  # noqa: F401 (a fixture)
from .test_refused_tile import _no_pauses, boxes, flight, forget  # noqa: F401 (two fixtures)
from .test_viewer_layers_screen import screen  # noqa: F401 (a fixture)

pytestmark = [pytest.mark.extraction, pytest.mark.io, pytest.mark.ml]

W, H, SIDE = 700, 500, 100
FORMULAS = {"ndvi": "(b5-b3)/(b5+b3)", "evi": "2.5*(b5-b3)/(b5+6*b3-7.5*b1+1)", "pick": "b2>b4", "middle": "mean(b1,b2,b3)"}
CLUSTER = [[300.5 + 4 * i, 200.5 + 3 * i] for i in range(6)]
SPREAD = [[0.5, 0.5], [W - 0.5, H - 0.5], [W - 0.5, 0.5], [4.5, H - 6.5], [350.5, 250.5], [352.5, 251.5], [99.5, 100.5], [100.5, 99.5]]


@pytest.fixture
def cube(tmp_path):
    """An image of five bands, some of its pixels without data, and its pixels."""
    a = TL.noise(H, W, 5, np.uint16, 7)
    a[250, 350] = 0                                          # (in all bands)
    a[0, 0, 2] = 0
    return TL.plain(tmp_path, "cube.tif", a), a


def read_in_windows(monkeypatch, yes, box=150):
    """From now on the images of the test are large ones, of which no window beyond box x box pixels is read, or small."""
    monkeypatch.setattr(PT, "_EXPORT_LAZY_THRESHOLD_BYTES", 1 if yes else 1 << 40)
    monkeypatch.setattr(PT, "_available_ram_bytes", lambda: None)        # (with little memory free, small ones are read in windows too)
    monkeypatch.setattr(LA, "_FULL_MATERIALIZE_LIMIT_BYTES", box * box * 5 * 4 if yes else 1 << 30)
    monkeypatch.setattr(rr, "_AROUND_SIDE", SIDE)


def dots(points, ref=(W, H), name="dots"):
    return TL.record(name, points, ref, type="point")


def both(screen, monkeypatch, run, box=150):
    """What `run` gives of the image read whole, and of the same one read in windows."""
    out = []
    for large in (False, True):
        read_in_windows(monkeypatch, large, box)
        forget(screen.pt)
        out.append(run())
    return out


def csv_rows(screen, **more):
    rows = TL.exported(screen, band_math={"enabled": True, "formulas": more.pop("formulas", FORMULAS)}, **more)[1]
    return [{k: v for k, v in r.items() if k != "FakePath"} for r in rows]


# ---------------- the CSV ----------------
@pytest.mark.parametrize("points", [CLUSTER, SPREAD], ids=["near", "spread"])
@pytest.mark.parametrize("edits", [
    {}, {"nodata_values": [0, "b1>40000"]},
    {"crop_rect": {"x": 40, "y": 30, "width": W - 60, "height": H - 50}, "rotate": 90, "resize": {"scale": 60}}],
    ids=["as it is", "without data", "cropped, turned and smaller"])
def test_the_rows_are_those_of_a_small_image(screen, cube, tmp_path, monkeypatch, points, edits):
    TL.project(screen, tmp_path, cube[0], polygons={"dots": dots(points)})
    if edits:
        screen.pt._write_json_safely(screen.pt._ax_path_for(cube[0]), edits)
    small, large = both(screen, monkeypatch, lambda: csv_rows(screen))
    assert large == small
    assert {r["Channel"] for r in large} > set(FORMULAS) and len({r["Object ID"] for r in large}) > 4


def test_the_values_are_those_of_the_file(screen, cube, tmp_path, monkeypatch):
    TL.project(screen, tmp_path, cube[0], polygons={"dots": dots(SPREAD)})
    read_in_windows(monkeypatch, True)
    boxes_read, real = [], LA.LazyAnalysis.read_window_offset
    monkeypatch.setattr(LA.LazyAnalysis, "read_window_offset",
                        lambda self, *box: boxes_read.append(box) or real(self, *box))
    rows, a = csv_rows(screen), cube[1].astype(np.float64)
    assert len(rows) == len(SPREAD) * (5 + len(FORMULAS))
    for i, (x, y) in enumerate(SPREAD):
        b1, b2, b3, b4, b5 = px = a[int(y), int(x)]
        with np.errstate(all="ignore"):
            want = dict(zip(FORMULAS, (np.nan_to_num((b5 - b3) / (b5 + b3)), 2.5 * (b5 - b3) / (b5 + 6 * b3 - 7.5 * b1 + 1),
                                       float(b2 > b4), (b1 + b2 + b3) / 3)))
        own = [r for r in rows if r["Object ID"] == f"dots_point_{i}"]
        assert [float(r["Mean"]) for r in own if r["Channel"] not in FORMULAS] == px.tolist()
        assert {r["Channel"]: float(r["Mean"]) for r in own if r["Channel"] in FORMULAS} == pytest.approx(want, rel=1e-5)
    # Near points share a window, and none is larger than one group of them
    assert len(boxes_read) == 7 and all(x1 - x0 <= SIDE and y1 - y0 <= SIDE for x0, y0, x1, y1 in boxes_read)


@pytest.mark.parametrize("points", [CLUSTER, SPREAD], ids=["near", "spread"])
def test_points_on_an_image_with_one_band(screen, tmp_path, monkeypatch, points):
    """A thermal image, or heights. There the value of a formula at a point was an array with one number, which NumPy 2.5 no
    longer takes for a number: the rows were missing, on small images too."""
    a = TL.noise(H, W, 1, np.uint16, 3)
    TL.project(screen, tmp_path, TL.plain(tmp_path, "thermal.tif", a), polygons={"dots": dots(points)})
    formulas = {"celsius": "b1 * 0.01 - 100", "hot": "b1 > 30000", "above": "b1 > median(b1)", "relative": "b1 / mean(b1)"}
    small, large = both(screen, monkeypatch, lambda: csv_rows(screen, formulas=formulas), box=280)
    assert same(large, small)
    px = np.array([a[int(y), int(x), 0] for x, y in points], float)
    want = {"celsius": px * 0.01 - 100, "hot": px > 30000, "above": px > np.median(a), "relative": px / a.mean()}
    for name, values in want.items():
        assert [float(r["Mean"]) for r in large if r["Channel"] == name] == pytest.approx(values.astype(float).tolist(), rel=1e-5), name


# ---------------- numbers of a whole band ----------------
OF_A_BAND = {"relative": "b1 / mean(b1)", "scaled": "(b2 - min(b2)) / (MAX(b2) - min(b2))", "above": "b3 > median(b3)",
             "apart": "(b4 - avg(b4)) / std(b4)", "share": "b5 * 1000 / sum(b5)", "inner": "b1 / mean(b2 / max(b1 + b2))",
             "turned": "b1 - mean(b1 - b2 - 30000) ** 2 / 1000000", "across": "b2 / mean(b4)",
             "most": "max(b1)", "level": "mean(b2)"}


def same(large, small):
    """The rows are the same, their numbers but for the last digits."""
    def split(rows):
        words, numbers = [], []
        for r in rows:
            for k, v in r.items():
                try:
                    numbers.append(float(v))
                except ValueError:
                    words.append((k, v))
        return words, numbers
    (w1, n1), (w2, n2) = split(large), split(small)
    return w1 == w2 and len(n1) > 0 and n1 == pytest.approx(n2, rel=2e-5, abs=1e-6, nan_ok=True)


def crown(x=300, y=200, w=30, h=30):
    return TL.record("crown", [[x, y], [x + w, y], [x + w, y + h], [x, y + h]], (W, H))


@pytest.mark.parametrize("edits", [
    {}, {"nodata_values": [0, "b1>40000"]},
    {"crop_rect": {"x": 40, "y": 30, "width": W - 60, "height": H - 50}, "rotate": 90, "resize": {"scale": 60}}],
    ids=["as it is", "without data", "cropped, turned and smaller"])
def test_a_number_of_a_whole_band_is_the_one_of_the_image(screen, cube, tmp_path, monkeypatch, edits):
    """`mean(b1)` was the mean of the window around a polygon -- b1 / mean(b1) was 1 for every crown, without a word --, and
    points had no row. The image is read once for it, in parts, however many formulas and polygons there are."""
    TL.project(screen, tmp_path, cube[0], polygons={"dots": dots(SPREAD), "one": dots(CLUSTER[:1], name="one"), "crown": crown()})
    if edits:
        screen.pt._write_json_safely(screen.pt._ax_path_for(cube[0]), edits)
    monkeypatch.setattr(LA, "_PART_BYTES", 60 * W * 5 * 4)               # (60 rows of the image)
    parts, real = [], LA.LazyAnalysis._stack
    monkeypatch.setattr(LA.LazyAnalysis, "_stack", lambda self, x0, y0, x1, y1, k=None: (
        parts.append((y0, y1)) if x1 - x0 == self.width else None) or real(self, x0, y0, x1, y1, k))
    small, large = both(screen, monkeypatch, lambda: csv_rows(screen, formulas=OF_A_BAND), box=280)        # (one band, not five)
    assert same(large, small)
    assert {r["Channel"] for r in large if r["Object ID"] == "crown"} >= set(OF_A_BAND)
    if not edits:
        b = cube[1].astype(np.float64)
        got = {(r["Object ID"], r["Channel"]): float(r["Mean"]) for r in large}
        assert got["crown", "relative"] == pytest.approx(b[200:231, 300:331, 0].mean() / b[..., 0].mean(), rel=1e-5)
        assert got["one_point_0", "scaled"] == pytest.approx((b[200, 300, 1] - b[..., 1].min()) / np.ptp(b[..., 1]), rel=1e-5)
        assert got["one_point_0", "turned"] == pytest.approx(
            b[200, 300, 0] - (b[..., 0] - b[..., 1] - 30000).mean() ** 2 / 1e6, rel=1e-5)
        # (of b1, b2, b3, b4, b5, b1 + b2, the quotient, and the difference)
        assert len(parts) == 8 * -(-H // 60), len(parts)


def test_also_in_the_statistics_of_the_scene(screen, cube, tmp_path, monkeypatch):
    """(They are made of a sample of the image: of all of it, when it is as small as this one.)"""
    TL.project(screen, tmp_path, cube[0], polygons={"one": dots(CLUSTER[:1], name="one"), "crown": crown()})
    stats = dict(TL.STATS["stats"], scene_mean=True, scene_median=True, scene_std=True)
    small, large = both(screen, monkeypatch, lambda: csv_rows(screen, formulas=OF_A_BAND, stats=stats), box=600)
    assert same(large, small) and all(r["Scene Mean"] and r["Scene Median"] for r in large)


@pytest.mark.parametrize("appended", [False, True], ids=["band expression", "appended bands"])
def test_also_in_the_bands_an_edit_makes(screen, cube, tmp_path, monkeypatch, appended):
    exprs = ["b1 / mean(b1)", "(b2 - min(b2)) / (max(b2) - min(b2))", "b6 / max(b6)"]          # (b6 is the first of them)
    TL.project(screen, tmp_path, cube[0], polygons={"dots": dots(SPREAD), "crown": crown()})
    screen.pt._write_json_safely(screen.pt._ax_path_for(cube[0]), {
        "appended_bands": [{"type": "band_expression", "expression": e} for e in exprs]} if appended else {"band_expression": exprs[0]})
    small, large = both(screen, monkeypatch, lambda: csv_rows(screen))
    assert same(large, small)
    b = cube[1][..., 0].astype(np.float64)
    row = next(r for r in large if r["Object ID"] == "crown" and "mean" in r["Channel"])
    assert float(row["Mean"]) == pytest.approx(b[200:231, 300:331].mean() / b.mean(), rel=1e-5)


def test_a_formula_in_capital_letters_leaves_out_what_has_no_data(screen, cube, tmp_path, monkeypatch):
    """The pixels without data were zeros in it, on a small image too: 0.0 at a point, and all of them in the mean of the scene."""
    TL.project(screen, tmp_path, cube[0], polygons={"dots": dots(SPREAD), "crown": crown()})
    screen.pt._write_json_safely(screen.pt._ax_path_for(cube[0]), {"nodata_values": [0, "b3>40000"]})
    stats = dict(TL.STATS["stats"], scene_mean=True)
    formulas = {"small": "(b3-b1)/(b3+b1)", "capital": "(B3-B1)/(B3+B1)"}
    for rows in both(screen, monkeypatch, lambda: csv_rows(screen, formulas=formulas, stats=stats), box=600):
        small, capital = ([{k: v for k, v in r.items() if k not in ("Channel", "Band Name")} for r in rows if r["Channel"] == name]
                          for name in ("small", "capital"))
        assert capital == small and {"0", "1"} < {r["Pixel Count"] for r in small} and all(r["Scene Mean"] for r in small)


@pytest.mark.parametrize("edits", [{}, {"nodata_values": [0]}], ids=["as it is", "without data"])
def test_a_training_has_the_number_of_the_image_too(ml, cube, monkeypatch, edits):
    """(The first point lies where b3 has no data: it has no b1 / mean(b3), and no part in the training, as on a small image.)"""
    ml.expressions = [("relative", "b1 / mean(b3)"), ("green", "b2 * 1")]
    polygons = {"wide": {cube[0]: dots(SPREAD, name="wide")}, "near": {cube[0]: crown()}}
    if edits:
        ml.pt._write_json_safely(ml.pt._ax_path_for(cube[0]), edits)

    def trained():
        ml.run("train_models", json.loads(json.dumps(polygons)))
        return np.concatenate([t.tree_.threshold for t in ml.models()[-1]["model"].estimators_])
    small, large = both(ml, monkeypatch, trained)
    assert large == pytest.approx(small, rel=1e-5)


def test_a_remote_image_is_not_downloaded_for_it(screen, flight, cube, tmp_path, monkeypatch):
    seen = boxes(screen, monkeypatch)
    TL.project(screen, tmp_path, cube[0], polygons={"dots": dots(CLUSTER)})
    screen.pt.all_polygons["far"] = {flight.ref: dots([[2.5, 2.5]], flight.size, name="far")}
    screen.pt.all_polygons["tree"] = {flight.ref: TL.record("tree", [[20, 20], [60, 20], [60, 60]], flight.size)}
    for expr, formulas in (("b1 / mean(b1)", FORMULAS), ("b1 * 2", {"ratio": "b2 / median(b2)"})):
        screen.pt._write_json_safely(screen.pt._ax_path_for(flight.ref), {"band_expression": expr})
        forget(screen.pt)
        seen.clear()
        flight.srv.bytes_sent = 0
        assert {r["File Name"] for r in csv_rows(screen, formulas=formulas)} == {"cube.tif"}
        assert any("2 polygons have no rows:\nfar in flight.cogref: me" in text and "\ntree in " in text
                   and "needs the whole image, which would be downloaded" in text for _kind, text in seen), seen
        assert flight.srv.bytes_sent < 0.3 * flight.pixels.size


def test_a_median_that_does_not_fit_in_memory_is_told(screen, cube, tmp_path, monkeypatch):
    """It is the only one of these numbers that takes all pixels of a band at once."""
    seen = boxes(screen, monkeypatch)
    TL.project(screen, tmp_path, cube[0], polygons={"crown": crown()})
    read_in_windows(monkeypatch, True)
    forget(screen.pt)
    screen.pt.save_polygons_to_csv(options=dict(TL.STATS, processing_params=("sequential", 1, False), band_math={
        "enabled": True, "formulas": {"middle": "b1 > median(b1)"}}))
    assert any("1 polygon has no rows:\ncrown in cube.tif: median(b1) of the whole image needs 0.0 GB of memory" in text
               for _kind, text in seen), seen


def test_a_formula_that_cannot_be_computed_has_no_row(screen, cube, tmp_path, monkeypatch):
    TL.project(screen, tmp_path, cube[0], polygons={"dots": dots(CLUSTER), "crown": crown()})
    small, large = both(screen, monkeypatch, lambda: csv_rows(screen, formulas={"none": "b1 / mean(b9)", "sum": "b1 + b2"}))
    assert large == small and {r["Channel"] for r in large} == {"R", "G", "B", "band_4", "band_5", "sum"}


def test_inspect_does_not_wait_for_it(screen, cube, tmp_path, monkeypatch):
    """The whole image is read in the background when one of its pixels is clicked. Until then, and while the mouse moves,
    the value is the one of the preview, marked with "~"."""
    fp = TL.project(screen, tmp_path, cube[0])
    screen.pt._write_json_safely(screen.pt._ax_path_for(fp), {"band_expression": "b1 / mean(b1)"})
    read_in_windows(monkeypatch, True)
    forget(screen.pt)
    viewer, parts, real = next(iter(screen.viewers().values())), [], LA.LazyAnalysis._number
    a = np.dstack([cube[1].astype(np.float32), cube[1][..., 0] / cube[1][..., 0].mean(dtype=np.float64)]).astype(np.float32)
    viewer.image_data.image, viewer.image_data.full_shape = a[::4, ::4], cube[1].shape            # (a preview)
    monkeypatch.setattr(LA.LazyAnalysis, "_number", lambda self, *k: parts.append(k) or real(self, *k))
    told = []
    viewer.pixel_clicked.connect(lambda _at, payload: told.append(payload))
    for hover in (True, False):
        assert not parts
        payload = screen.pt.inspect_export_pixel(viewer, 301, 203, hover=hover)
        assert payload["approximate"] and payload["values"][-1] == pytest.approx(a[200, 300, -1])
    assert screen.pump(20, lambda: told)
    want = [*a[203, 301, :5], a[203, 301, 5]]
    assert len(parts) == 1 and told[-1]["values"] == pytest.approx(want, rel=1e-5) and "approximate" not in told[-1]
    assert screen.pt.inspect_export_pixel(viewer, 500, 400, hover=True)["values"] == pytest.approx(a[400, 500].tolist(), rel=1e-5)


def test_the_crown_tools_do_not_ask_for_it(cube, flight, monkeypatch):
    from .. import canopy_finder
    monkeypatch.setattr(LA.LazyAnalysis, "of_image", None)
    ax = {"rotate": 90, "band_expression": "b1 / mean(b1)", "appended_bands": [{"type": "band_expression", "expression": "max(b2)"}]}
    for path, pixels in ((cube[0], cube[1]), (flight.ref, flight.pixels)):
        arr, valid, _f, _o = canopy_finder.Frames().read(path, ax, 10, 20, 50, 60)
        assert valid.all() and (arr == np.rot90(pixels, 3)[20:60, 10:50, :3]).all()


@pytest.mark.parametrize("expr, whole", [
    ("mean(b1)", True), ("b1/MAX(b2 + b3)", True), ("(b1 - min(b1)) / 2", True), ("std(b1)", True),
    (" B1 / mean(B1)", True), ("b1 > 2 and b1 < MEAN(abs(b2))", True), ("b1 / Mean(b1)", False), ("b1 + max(2 / 1)", False),
    ("mean(b1, b2)", False), ("max(b1, b2, 3)", False), ("sqrt(b1)", False), ("log10(b1) > 2", False), ("b1 +", False)])
def test_the_formulas_that_take_a_number_of_a_whole_band(expr, whole):
    assert takes_whole_band(expr) == whole


@pytest.mark.parametrize("window", [1, 3])
def test_points_are_classified_as_on_a_small_image(screen, cube, tmp_path, monkeypatch, window):
    bands = ["red_channel", "green_channel", "blue_channel", "band_4", "band_5"]
    names = [f"{b}_{i}" for i in range(window ** 2) for b in bands] if window > 1 else bands
    x = np.random.default_rng(0).integers(0, 65535, (400, len(names))).astype(np.float32)
    model = RandomForestClassifier(5, random_state=0, n_jobs=1).fit(x, np.where(x.sum(axis=1) > x.sum(axis=1).mean(), "high", "low"))
    monkeypatch.setattr(screen.pt, "random_forest_model", {
        "model": model, "feature_names": names, "base_feature_names": bands, "expressions": [], "window_size": window}, raising=False)
    monkeypatch.setattr(PT.ProjectTab, "shared_random_forest_model", screen.pt.random_forest_model, raising=False)
    TL.project(screen, tmp_path, cube[0], polygons={"dots": dots(SPREAD + CLUSTER)})
    small, large = both(screen, monkeypatch, lambda: csv_rows(screen, use_random_forest=True))
    assert large == small
    named = [r for r in large if (r.get("Class high %") or "nan") != "nan"]
    assert named, sorted(large[0])


def test_points_on_a_large_layer(screen, cube, tmp_path, monkeypatch):
    main = TL.plain(tmp_path, "main.tif", TL.noise(H, W, 5, np.uint8, 1))
    TL.project(screen, tmp_path, main, [cube[0]], {"dots": dots(SPREAD)})
    small, large = both(screen, monkeypatch, lambda: csv_rows(screen))
    assert large == small
    assert {r["Channel"] for r in large if r["Layer"]} >= {"band_5"} and len({r["Object ID"] for r in large}) == len(SPREAD)


# ---------------- an image on a server ----------------
def test_only_what_is_under_the_points_is_downloaded(screen, flight, tmp_path, monkeypatch):
    w, h = flight.size
    points = [[2.5, 2.5], [w - 3.5, 3.5], [4.5, h - 3.5], [w - 5.5, h - 4.5]]
    (tmp_path / "project").mkdir()
    screen.pt.project_folder, screen.pt.project_name = str(tmp_path / "project"), "project"
    screen.pt.all_polygons = {"dots": {flight.ref: dots(points, (w, h))}}
    monkeypatch.setattr(rr, "_AROUND_SIDE", 512)
    forget(screen.pt)
    flight.srv.bytes_sent = 0
    rows = csv_rows(screen, formulas={"ratio": "b1/b2"})
    for i, (x, y) in enumerate(points):
        px = flight.pixels[int(y), int(x)].astype(np.float64)
        got = [float(r["Mean"]) for r in rows if r["Object ID"] == f"dots_point_{i}"]
        assert got == pytest.approx([*px, px[0] / px[1]], rel=1e-5)
    # (four of the thirty tiles)
    assert flight.srv.bytes_sent < 0.3 * flight.pixels.size


# ---------------- the ML Manager ----------------
@pytest.mark.parametrize("mode", ["Average Pixel Value", "All Pixel Values", "All Pixels with Surrounding Window"])
def test_the_table_of_the_ml_manager(screen, ml_manager_factory, cube, tmp_path, monkeypatch, mode):
    """Also with points of the set that lie beside the image."""
    TL.project(screen, tmp_path, cube[0], polygons={"dots": dots(SPREAD + [[W + 300, 40], [-50, H + 90]])})
    screen.pt._write_json_safely(screen.pt._ax_path_for(cube[0]), {"nodata_values": [0]})
    table, seen = Table(screen, ml_manager_factory, tmp_path, monkeypatch), boxes(screen, monkeypatch)
    monkeypatch.setattr(LA.LazyAnalysis, "__getitem__", None)              # (never a whole band)
    small, large = both(screen, monkeypatch, lambda: table(mode, "3x3"))
    assert large == small and large[1] and {kind for kind, _t in seen} == {"information"}, seen


@pytest.mark.parametrize("mode", ["All Pixel Values", "All Pixels with Surrounding Window"])
def test_the_pixels_of_a_large_layer_in_that_table(screen, ml_manager_factory, cube, tmp_path, monkeypatch, mode):
    """Points are read in the windows of their groups, a polygon as one: pixel by pixel it took four times as long."""
    main = TL.plain(tmp_path, "main.tif", TL.noise(H, W, 3, np.uint8, 1))
    TL.project(screen, tmp_path, main, [cube[0]], {"dots": dots(SPREAD), "crown": crown(w=120)})         # (wider than SIDE)
    table, single, real = Table(screen, ml_manager_factory, tmp_path, monkeypatch), [], rr.PixelBand.__init__
    monkeypatch.setattr(rr.PixelBand, "__init__", lambda self, at, *a: single.append(len(at)) or real(self, at, *a))
    small, large = both(screen, monkeypatch, lambda: table(mode, "3x3"))
    assert large == small and len(large[1]) == len(SPREAD) + 121 * 31
    assert 0 < max(single) <= 9 * len(SPREAD)


@pytest.mark.parametrize("window", [0, 1], ids=["1 x 1", "3 x 3"])
def test_a_training_takes_the_same_pixels(ml, cube, monkeypatch, window):
    ml.window = window
    polygons = {"wide": {cube[0]: dots(SPREAD + SPREAD[:2], name="wide")}, "near": {cube[0]: dots(CLUSTER, name="near")}}

    def trained():
        said = ml.run("train_models", json.loads(json.dumps(polygons)))
        return [kind for kind, _t in said], [t.tree_.threshold.tolist() for t in ml.models()[-1]["model"].estimators_], said
    small, large = both(ml, monkeypatch, trained)
    assert large[:2] == small[:2] and "without" not in str(large[2])


# ---------------- what reads them ----------------
def test_a_pixel_that_was_not_read_is_an_error():
    band = rr.PixelBand({(5, 900): 0, (400, 3): 1}, np.array([[7.0], [8.0]], np.float32), H, W)
    assert (band[5, 900], band[400, 3]) == (7, 8) and band.shape == (H, W) and band.dtype == np.float32
    assert band.pixels(np.array([400, 5, 5]), np.array([3, 900, 900])).tolist() == [8, 7, 7]
    assert band.like(band.local * 2)[400, 3] == 16
    for ask in (lambda: band[5, 901], lambda: band.pixels([6], [900])):
        with pytest.raises(KeyError):
            ask()
