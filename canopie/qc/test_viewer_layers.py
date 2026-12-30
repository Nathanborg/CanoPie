"""View layers: where a GeoTIFF drawn over another one lands, what it hides, how it is read, and its list.

Marks (small round spots) are put at known ground points of a main image and of a layer; the ground positions of the
pixels are worked out here, so a mark that lands beside its place is an error of viewer_layers and not of the test."""
import json
import os
import shutil

import cv2
import numpy as np
import pytest
import tifffile

from .. import ax_geometry as G
from .. import canopy_finder as CF
from .. import canopy_finder_meta as META
from .. import viewer_layers as VL
from .test_dsm_geometry import _no_dsm_hint_left_behind, _private_exif_cache, dsm_scene  # noqa: F401 (fixtures)

pytestmark = [pytest.mark.viewer, pytest.mark.io]

UTM = 32617                                   # WGS 84 / UTM 17N
X0, Y0 = 625000.0, 1013000.0                  # the main image's corner
PX, W, H = 0.5, 600, 480                      # its pixel (m) and size
#: ground points, metres right of and below that corner
MARKS = [(60.0, 50.0), (231.3, 47.7), (148.6, 121.9), (71.2, 201.4), (252.8, 188.1)]
SPOT = 3.0                                    # sigma (m)


def ground(xs, ys):
    """What the ground looks like at these points: dark, with the marks."""
    v = np.full(np.broadcast(xs, ys).shape, 20.0)
    for mx, my in MARKS:
        v = v + 200.0 * np.exp(-((xs - X0 - mx) ** 2 + (ys - (Y0 - my)) ** 2) / (2 * SPOT ** 2))
    return v


def write(path, arr, x, y, px, epsg=UTM, py=None, nodata=None, levels=0, **kw):
    """A GeoTIFF with (x, y) as its corner."""
    keys = [1, 1, 0, 2, 1024, 0, 1, 2 if epsg == 4326 else 1, 2048 if epsg == 4326 else 3072, 0, 1, int(epsg or 32767)]
    tags = [(33550, "d", 3, (float(px), float(py or px), 0.0), True),
            (33922, "d", 6, (0.0, 0.0, 0.0, float(x), float(y), 0.0), True),
            (34735, "H", len(keys), tuple(keys), True)]
    if nodata is not None:
        tags.append((42113, "s", 0, str(nodata), True))
    kw.setdefault("photometric", "rgb" if arr.ndim == 3 and arr.shape[2] in (3, 4) else "minisblack")
    with tifffile.TiffWriter(str(path)) as tw:
        tw.write(arr, extratags=tags, subifds=levels, **kw)
        for _ in range(levels):
            arr = arr.reshape(arr.shape[0] // 2, 2, arr.shape[1] // 2, 2, -1).mean(axis=(1, 3)).astype(arr.dtype)
            tw.write(arr, subfiletype=1, **kw)
    return str(path)


def rgb(v):
    return np.clip(np.dstack([v, v, v]), 0, 255).round().astype(np.uint8)


def utm_layer(path, dx, dy, px, w, h, **kw):
    """The same ground from (dx, dy) m off the main image's corner, in pixels of `px` m."""
    x, y = X0 + dx, Y0 - dy
    v = ground(x + (np.arange(w) + 0.5) * px, (y - (np.arange(h) + 0.5) * px)[:, None])
    return write(path, rgb(v), x, y, px, **kw)


def frame_xy(pic, cols, rows):
    """The main image's pixel positions of positions in a layer's picture."""
    M = pic.M
    return M[0, 0] * cols + M[0, 1] * rows + M[0, 2], M[1, 0] * cols + M[1, 1] * rows + M[1, 2]


def spots(pic):
    """{mark: (x, y)}: where the marks are in a layer's picture, in pixels of the main image."""
    g = np.clip(pic.bgra[:, :, 1].astype(np.float64) - 20.0, 0, None) * (pic.bgra[:, :, 3] > 0)
    rows, cols = np.mgrid[0:g.shape[0], 0:g.shape[1]] + 0.5
    x, y = frame_xy(pic, cols, rows)
    out = {}
    for m in MARKS:
        part = np.where(np.hypot(x - m[0] / PX, y - m[1] / PX) < 4 * SPOT / PX, g, 0.0)
        if part.max() > 100:
            out[m] = float((part * x).sum() / part.sum()), float((part * y).sum() / part.sum())
    return out


def off(pic, at_least=5):
    """How far (main image pixels) the marks are from their places, the worst one."""
    got = spots(pic)
    assert len(got) >= at_least, got
    return max(np.hypot(x - m[0] / PX, y - m[1] / PX) for m, (x, y) in got.items())


AS_IS = lambda sample, ok: ([0.0] * sample.shape[2], [255.0] * sample.shape[2])      # values drawn unchanged


@pytest.fixture
def main(tmp_path):
    return utm_layer(tmp_path / "main.tif", 0, 0, PX, W, H)


def over(main, layer, ax=None, **kw):
    kw.setdefault("limits", AS_IS)
    return VL.read(VL.place(main, ax, layer), layer, **kw)


# ---------------- where it lands ----------------
@pytest.mark.parametrize("px, dx, dy, w, h", [(0.2, 10.3, 7.7, 1400, 1100), (0.5, 0.0, 0.0, 600, 480),
                                              (0.5, -20.25, -30.4, 700, 600), (1.7, -40.0, -35.0, 220, 180)])
def test_a_layer_of_another_size_and_pixel_lands_on_the_same_ground(main, tmp_path, px, dx, dy, w, h):
    pic = over(main, utm_layer(tmp_path / "layer.tif", dx, dy, px, w, h))
    assert off(pic) < 0.12                    # 6 cm on the ground, in an image of 50 cm pixels
    assert pic.how == "georeference" and pic.note == ""
    assert pic.px_m == pytest.approx(px)
    assert pic.frame == (W, H) and pic.step == 1.0


def degrees_layer(path, d, w=1000, h=850):
    """The same ground in pixels of `d` degrees, from a little up and left of the main image's corner."""
    from pyproj import Transformer
    lon, lat = Transformer.from_crs(UTM, 4326, always_xy=True).transform(X0 - 15.0, Y0 + 12.0)
    lons, lats = np.meshgrid(lon + (np.arange(w) + 0.5) * d, lat - (np.arange(h) + 0.5) * d)
    xs, ys = Transformer.from_crs(4326, UTM, always_xy=True).transform(lons, lats)
    return write(path, rgb(ground(np.asarray(xs), np.asarray(ys))), lon, lat, d, epsg=4326)


def test_a_layer_in_another_coordinate_system(main, tmp_path):
    layer = degrees_layer(tmp_path / "deg.tif", 3.2e-6)      # ~35 cm
    pic = over(main, layer)
    assert off(pic) < 0.12
    assert pic.px_m == pytest.approx(0.352, abs=0.01)


@pytest.mark.parametrize("turn, resize", [(0, None), (90, {"px_w": 200, "px_h": 250}), (180, {"scale": 50}),
                                          (270, {"width": 60, "height": 45})])
def test_a_layer_follows_the_edits_of_the_main_image(main, tmp_path, turn, resize):
    """The main image cropped, turned and resized (.ax), against the picture the program itself makes of it."""
    from ..project_tab import ProjectTab
    layer = utm_layer(tmp_path / "layer.tif", -5, -5, 0.4, 800, 640)
    ax = {"crop_rect": {"x": 60, "y": 40, "width": 500, "height": 400}, "crop_rect_ref_size": {"w": W, "h": H},
          "rotate": turn, "resize": resize}
    want, _c = ProjectTab.__new__(ProjectTab)._apply_ax_to_raw(tifffile.imread(main), ax, src_channel_order="rgb")
    want = np.asarray(want, np.float64)[:, :, 1]
    h, w = want.shape
    pic = over(main, layer, ax)
    assert pic.frame == (w, h)
    y, x = np.mgrid[2:h - 2, 2:w - 2]
    B = np.linalg.inv(np.vstack((pic.M, (0, 0, 1))))                             # -> picture

    def drawn(x, y):
        c, r = (B[i, 0] * (x + 0.5) + B[i, 1] * (y + 0.5) + B[i, 2] for i in (0, 1))
        return pic.bgra[r.astype(int), c.astype(int), 1].astype(np.float64)
    want, marks = want[y, x], want[y, x] > 60
    assert np.abs(drawn(x, y) - want).mean() < 1.6 and np.abs(drawn(x, y) - want)[marks].mean() < 8     # pixel by pixel
    for wrong in (drawn(w - 1 - x, y), drawn(x, h - 1 - y), drawn(w - 1 - x, h - 1 - y)):
        assert np.abs(wrong - want)[marks].mean() > 50                           # (turned or mirrored it does not fit)


def test_an_alignment_places_images_without_a_georeference(tmp_path):
    """The layer shows the main image's ground 14 px right and 9 px down; only the viewer alignment knows it."""
    v = ground(X0 + (np.arange(W) + 0.5) * PX, (Y0 - (np.arange(H) + 0.5) * PX)[:, None])
    a, b = str(tmp_path / "a.tif"), str(tmp_path / "b.tif")
    tifffile.imwrite(a, rgb(v), photometric="rgb")
    shifted = np.full((H + 40, W + 40), 20.0)
    shifted[9:9 + H, 14:14 + W] = v
    tifffile.imwrite(b, rgb(shifted), photometric="rgb")
    chain = {"a": {"M": [[1, 0, 0], [0, 1, 0]]}, "b": {"M": [[1, 0, 14], [0, 1, 9]]}}
    pic = VL.read(VL.place(a, {}, b, chain=chain), b, limits=AS_IS)
    assert off(pic) < 0.12
    assert pic.how == "alignment"
    # the layer's own alignment on this image goes before the viewers'
    wrong = {"a": {"M": [[1, 0, 0], [0, 1, 0]]}, "b": {"M": [[1, 0, 90], [0, 1, 70]]}}
    own = VL.place(a, {}, b, chain=wrong, own={"M": [[1, 0, 14], [0, 1, 9]]})
    assert own.how == "own" and own.sure and off(VL.read(own, b, limits=AS_IS)) < 0.12


@pytest.mark.parametrize("ending", ["tif", "png", "jpg", "bmp"])
def test_an_image_without_a_georeference_is_laid_on_the_frame(tmp_path, ending):
    """Pixel on pixel when it has the size of the main image, over all of it when it has its shape, whatever the edits
    of the main image; in the middle, and not taken for placed, when it has neither."""
    v = ground(X0 + (np.arange(W) + 0.5) * PX, (Y0 - (np.arange(H) + 0.5) * PX)[:, None])
    v2 = ground(X0 + (np.arange(2 * W) + 0.5) * PX / 2, (Y0 - (np.arange(2 * H) + 0.5) * PX / 2)[:, None])

    def save(name, a):
        path = str(tmp_path / f"{name}.{ending}")
        if ending == "tif":
            tifffile.imwrite(path, rgb(a), photometric="rgb")
        else:
            assert cv2.imwrite(path, rgb(a), [cv2.IMWRITE_JPEG_QUALITY, 98] if ending == "jpg" else [])
        return path
    a, same, twice, other = save("a", v), save("same", v), save("twice", v2), save("other", v[:, :300])
    for layer, said in ((same, "the same size"), (twice, "the same shape")):
        p = VL.place(a, {}, layer)
        assert p.how == "frame" and p.sure and said in p.note and "no georeference" in p.note
        assert off(VL.read(p, layer, limits=AS_IS)) < 0.15
    ax = {"crop_rect": {"x": 60, "y": 40, "width": 400, "height": 300}, "crop_rect_ref_size": {"w": W, "h": H}, "rotate": 90}
    p = VL.place(a, ax, twice)
    assert (p.W, p.H) == (300, 400)
    ops, _wh = G.frame_plan(ax, W, H)
    mark = np.array([[MARKS[2][0] / PX, MARKS[2][1] / PX]])
    assert np.allclose(p.to_layer(G.forward_np(ops, mark)), 2 * mark) and np.allclose(p.to_main(2 * mark), G.forward_np(ops, mark))
    p = VL.place(a, {}, other)
    assert p.how == "loose" and not p.sure
    assert np.allclose(p.to_main([(0, 0), (300, H)]), [((W - 300) / 2, 0), ((W + 300) / 2, H)])


def test_part_of_a_layer_is_read_in_the_detail_of_the_file(main, tmp_path):
    """The part on screen: its place is the whole picture's and every pixel of the file is there."""
    px, n = 0.05, 2400
    layer = utm_layer(tmp_path / "fine.tif", 20.0, 10.0, px, n, n)
    whole = over(main, layer, max_pixels=40_000)
    assert whole.step > 10 and off(whole, at_least=1) < 0.35
    p = VL.place(main, {}, layer)
    x, y = MARKS[0][0] / PX, MARKS[0][1] / PX                                    # the first mark, in main pixels
    box = (x - 21.0, y - 17.0, x + 24.0, y + 12.0)
    s = VL.sample(p, layer, box=box, step=px / PX)
    pic = s.picture((0, 1, 2), s.limits((0, 1, 2), AS_IS))
    assert pic.step == 1.0 and pic.box == pytest.approx(box) and s.arr.shape[0] == pytest.approx(29 * PX / px, abs=2)
    xs, ys = np.meshgrid(np.linspace(box[0] + 0.3, box[2] - 0.3, 40), np.linspace(box[1] + 0.3, box[3] - 0.3, 40))
    want = ground(X0 + xs * PX, Y0 - ys * PX)
    c, r = np.linalg.solve(pic.M[:, :2], (np.dstack((xs, ys)) - pic.M[:, 2]).reshape(-1, 2).T)
    got = pic.bgra[r.astype(int), c.astype(int), 1].astype(float).reshape(want.shape)
    assert np.abs(got - want).max() < 3.0                                        # (half a pixel of 5 cm, and rounding)
    with pytest.raises(VL.LayerError, match="does not overlap this part"):
        VL.sample(p, layer, box=(0, 0, 10, 10))


def test_other_bands_and_another_stretch_are_drawn_without_the_file(main, tmp_path, monkeypatch):
    """What was read of a file of four bands holds all of them; of a stack of six, those asked for."""
    v = ground(X0 + (np.arange(W) + 0.5) * PX, (Y0 - (np.arange(H) + 0.5) * PX)[:, None])
    four = write(tmp_path / "four.tif", np.dstack([v, v / 2, v / 4, 100 + v / 8]).astype(np.uint16), X0, Y0, PX,
                 photometric="minisblack", planarconfig="contig")
    six = write(tmp_path / "six.tif", np.dstack([v + 100 * i for i in range(6)]).astype(np.float32), X0, Y0, PX,
                photometric="minisblack", planarconfig="contig")
    s, s6 = VL.sample(VL.place(main, {}, four), four), VL.sample(VL.place(main, {}, six), six, bands=[4])
    assert s.bands == (0, 1, 2, 3) and s6.bands == (4,)
    monkeypatch.setattr(VL, "_read_file", lambda *a: pytest.fail("the file is read"))
    pic = s.picture((3,), (np.array([100.0]), np.array([127.5])))
    assert np.abs(pic.bgra[:, :, 0].astype(float) - np.clip(v / 8, 0, 27.5) / 27.5 * 255).max() < 11
    assert (pic.bgra[:, :, 0] == pic.bgra[:, :, 2]).all() and off(pic) < 0.3
    assert s.range((1,)) == (pytest.approx(10, abs=1), pytest.approx(v.max() / 2, abs=1))
    # the kinds of stretch as they are stored
    lo, hi = s.limits((0, 1, 2), stretch={"mode": "percentile", "low": 10, "high": 50})
    assert lo == pytest.approx([20, 10, 5], abs=1) and hi[0] == pytest.approx(np.percentile(v, 50), abs=1)
    lo, hi = s6.limits((4,), stretch={"mode": "stddev", "k": 2})
    assert (lo[0], hi[0]) == (pytest.approx(400 + v.mean() - 2 * v.std(), abs=2), pytest.approx(400 + v.mean() + 2 * v.std(), abs=2))
    lo, hi = s.limits((0, 1, 2), stretch={"mode": "absolute", "lo": [5.0], "hi": [50.0]})
    assert lo.tolist() == [5, 5, 5] and hi.tolist() == [50, 50, 50]


@pytest.mark.parametrize("bent", [False, True])
def test_a_quick_picture_lies_where_the_whole_one_does(main, tmp_path, monkeypatch, bent):
    if bent:                                                                     # (resampled on the main image's grid)
        monkeypatch.setattr(VL, "STRAIGHT_PX", -1.0)
    layer = utm_layer(tmp_path / "layer.tif", -20.0, -10.0, 0.4, 1000, 800)
    s = VL.sample(VL.place(main, {}, layer), layer)
    lim = s.limits((0, 1, 2), AS_IS)
    whole, quick = s.picture((0, 1, 2), lim), s.picture((0, 1, 2), lim, every=3)
    assert (s.grid is None) != bent
    assert quick.bgra.size < whole.bgra.size / 8 and quick.step == pytest.approx(3 * whole.step)
    a, b = spots(whole), spots(quick)
    assert len(a) == 5 and max(np.hypot(*np.subtract(a[m], b[m])) for m in a) < 0.05


def test_what_the_list_keeps_of_the_look_and_the_place_of_a_layer(tmp_path):
    keep = dict(VL.new_layer("C:/x/b.tif", "C:/x/a.tif"), bands=[4, 2, 1], align={"M": [[1, 0, 5], [0, 1, 7]], "mode": "similarity"},
                stretch={"4,2,1": {"mode": "absolute", "lo": [1.0, 2.0, 3.0], "hi": [4.0, 5.0, 6.0]},
                         "0": {"mode": "percentile", "low": 2.0, "high": 98.0}, "1": {"mode": "stddev", "k": 1.5}})
    path = str(tmp_path / "l.json")
    with open(path, "w") as f:
        json.dump(VL.LayerStore({"images": {"C:/x/a.tif": [keep]}}).to_json(), f)
    assert VL.LayerStore.load(path).layers("C:/x/a.tif") == [keep]
    # what is not one of them is left out, the layer stays
    for bad in ({"bands": [1, 2]}, {"bands": "0"}, {"bands": [-1]}, {"align": {"M": [[0, 0, 1], [0, 0, 1]]}}, {"align": [1]},
                {"align": {"M": [[1, 0, float("nan")], [0, 1, 0]]}}, {"align": {"M": [[1, 0, 0], [0, 1, 0]], "local": {"pts": 3}}},
                {"stretch": {"0": {"mode": "absolute", "lo": [1.0], "hi": [1.0, 2.0]}}}, {"stretch": {"0": 7}}, {"stretch": [1]},
                {"stretch": {"0": {"mode": "percentile", "low": 60, "high": 40}}}, {"stretch": {"0": {"mode": "stddev", "k": 0}}}):
        got, = VL.LayerStore({"images": {"C:/x/a.tif": [dict(VL.new_layer("C:/x/b.tif", "C:/x/a.tif"), **bad)]}}).layers("C:/x/a.tif")
        assert got == VL.new_layer("C:/x/b.tif", "C:/x/a.tif"), bad


def test_layers_with_the_same_file_name_are_told_apart():
    def names(*paths):
        return VL.short_names([p.replace("/", os.sep) for p in paths])
    assert names("D:/2021/odm/ortho.tif", "D:/2022/odm/ortho.tif", "D:/2022/odm/dsm.tif", "D:/2022/odm/ortho.tif") == [
        "2021/odm/ortho.tif", "2022/odm/ortho.tif", "dsm.tif", "2022/odm/ortho.tif"]
    assert names("D:/ortho.tif", "D:/a/ortho.tif") == ["D/ortho.tif", "a/ortho.tif"] and names() == []


def test_only_the_part_over_the_main_image_is_read(main, tmp_path):
    pic = over(main, utm_layer(tmp_path / "layer.tif", 200.0, 150.0, 0.25, 1200, 1200))
    h, w = pic.bgra.shape[:2]
    assert (w, h) == (400, 360)               # 100 x 90 m of its 300 x 300 m
    assert np.allclose(frame_xy(pic, np.array([0, w]), np.array([0, h])), [[400, W], [300, H]], atol=1e-3)


def test_a_wide_area_in_another_zone_is_bent_into_place(tmp_path):
    """300 km: the two grids turn and curve against each other, so no straight placement holds."""
    from pyproj import Transformer
    to16, to17 = Transformer.from_crs(UTM, 32616, always_xy=True), Transformer.from_crs(32616, UTM, always_xy=True)
    px, n = 500.0, 600
    main = write(tmp_path / "main.tif", np.full((n, n, 3), 60, np.uint8), X0 - 3e5, Y0, px)
    corner = np.array([[0, 0], [n, 0], [0, n], [n, n]]) * px * (1, -1) + (X0 - 3e5, Y0)
    ax, ay = to16.transform(corner[:, 0], corner[:, 1])
    lx, ly, lpx = min(ax) - 5e3, max(ay) + 5e3, 400.0
    w, h = int((max(ax) + 5e3 - lx) / lpx), int((ly - min(ay) + 5e3) / lpx)
    u, v = np.meshgrid(lx + (np.arange(w) + 0.5) * lpx, ly - (np.arange(h) + 0.5) * lpx)
    e, nn = to17.transform(u, v)
    fx, fy = (np.asarray(e) - (X0 - 3e5)) / px, (Y0 - np.asarray(nn)) / px                    # main image pixels
    marks = [(60, 60), (540, 70), (300, 300), (50, 530), (550, 540)]
    g = 20 + sum(200 * np.exp(-((fx - mx) ** 2 + (fy - my) ** 2) / (2 * 6.0 ** 2)) for mx, my in marks)
    pic = over(main, write(tmp_path / "layer.tif", rgb(g), lx, ly, lpx, epsg=32616))
    assert pic.M[0, 1] == 0 and pic.M[1, 0] == 0                                 # on the main image's own grid
    rows, cols = np.mgrid[0:pic.bgra.shape[0], 0:pic.bgra.shape[1]] + 0.5
    x, y = frame_xy(pic, cols, rows)
    seen = np.clip(pic.bgra[:, :, 1].astype(np.float64) - 20, 0, None)
    for mx, my in marks:
        part = np.where(np.hypot(x - mx, y - my) < 24, seen, 0)
        assert np.hypot((part * x).sum() / part.sum() - mx, (part * y).sum() / part.sum() - my) < 0.05
    assert pic.bgra[:, :, 3].all()


# ---------------- why it is not drawn ----------------
def test_the_reason_a_layer_is_not_drawn(main, tmp_path):
    plain = str(tmp_path / "plain.tif")
    tifffile.imwrite(plain, np.ones((50, 50, 3), np.uint8), photometric="rgb")
    layer = utm_layer(tmp_path / "layer.tif", 0, 0, 1.0, 100, 90)
    for a, b, why in ((main, plain, "no georeference"), (plain, layer, "the main image has no georeference")):
        p = VL.place(a, {}, b)
        assert (p.how, p.note) == ("loose", why)             # (laid in the middle, to be aligned)
    with pytest.raises(VL.LayerError, match="could not be read"):
        VL.place(main, {}, str(tmp_path / "gone.tif"))
    with pytest.raises(VL.LayerError, match="does not overlap"):
        over(main, utm_layer(tmp_path / "away.tif", 5000, 0, 1.0, 100, 100))
    empty = write(tmp_path / "empty.tif", np.full((100, 100), -9999, np.float32), X0, Y0, 1.0, nodata=-9999)
    with pytest.raises(VL.LayerError, match="no data over this image"):
        over(main, empty)


def test_a_coordinate_system_not_named_in_the_file(main, tmp_path):
    """Metres are taken as the main image's, degrees as WGS 84, and it is said."""
    pic = over(main, utm_layer(tmp_path / "layer.tif", 0, 0, 0.5, 600, 480, epsg=None))
    assert off(pic) < 0.12 and "not named" in pic.note and "main image's" in pic.note
    from pyproj import Transformer
    lon, lat = Transformer.from_crs(UTM, 4326, always_xy=True).transform(X0, Y0)
    deg = write(tmp_path / "deg.tif", np.full((300, 300, 3), 90, np.uint8), lon - 1e-3, lat + 1e-3, 1e-5, epsg=None)
    pic = over(main, deg)
    assert "WGS 84" in pic.note and pic.bgra[:, :, 3].mean() > 100


# ---------------- what it hides ----------------
def alpha_at(pic, x, y):
    c, r = np.linalg.solve(pic.M[:, :2], np.array([x, y]) - pic.M[:, 2])
    return int(pic.bgra[int(r), int(c), 3])


def test_empty_surroundings_do_not_hide_the_main_image(main, tmp_path):
    """The left half of each layer is empty, in the ways mosaics are."""
    full = np.full((480, 600, 3), 90, np.uint8)
    black = full.copy()
    black[:, :300] = 0
    tagged = full.copy()
    tagged[:, :300] = 255
    clear = np.dstack([tagged, np.full((480, 600), 255, np.uint8)])
    clear[:, :300, 3] = 0
    height = np.full((480, 600), 31.5, np.float32)
    height[:, :300] = -9999.0                  # not declared: never data in this program
    holes = height.copy()
    holes[:, :300] = np.nan
    for name, arr, kw in [("black", black, {}), ("tagged", tagged, {"nodata": 255}),
                          ("alpha", clear, {"extrasamples": ["unassalpha"]}), ("height", height, {}),
                          ("holes", holes, {})]:
        pic = over(main, write(tmp_path / f"{name}.tif", arr, X0, Y0, PX, **kw))
        assert alpha_at(pic, 150, 240) == 0, name
        assert alpha_at(pic, 450, 240) == 255, name
        assert not pic.bgra[:, : pic.bgra.shape[1] // 4].any(), name             # no colour left where it is clear
    pic = over(main, write(tmp_path / "asked.tif", tagged, X0, Y0, PX), nodata=[255, "b1<3"])
    assert alpha_at(pic, 150, 240) == 0 and alpha_at(pic, 450, 240) == 255


def test_values_that_are_data_are_drawn(main, tmp_path):
    zero = np.zeros((480, 600), np.uint8)      # one band: a class, a height of 0
    zero[:, 300:] = 1
    pic = over(main, write(tmp_path / "class.tif", zero, X0, Y0, PX))
    assert alpha_at(pic, 150, 240) == 255 and alpha_at(pic, 450, 240) == 255
    dark = np.zeros((480, 600, 3), np.uint8)   # one band at 0 is a colour, not a hole
    dark[:, :, 2] = 40
    assert alpha_at(over(main, write(tmp_path / "blue.tif", dark, X0, Y0, PX, nodata=0)), 150, 240) == 255
    rgbt = np.full((480, 600, 4), 90, np.uint8)      # a thermal 4th band GDAL calls transparency
    rgbt[:, :, 3] = 25
    pic = over(main, write(tmp_path / "rgbt.tif", rgbt, X0, Y0, PX, extrasamples=["unassalpha"]))
    assert alpha_at(pic, 150, 240) == 255


# ---------------- its colours ----------------
def test_colours_and_bands(main, tmp_path):
    arr = np.zeros((480, 600, 5), np.uint16)
    for b in range(5):
        arr[:, :, b] = 1000 * (b + 1)
    layer = write(tmp_path / "ms.tif", arr, X0, Y0, PX, planarconfig="contig")
    lim = lambda sample, ok: ([0] * sample.shape[2], [5000] * sample.shape[2])
    bgra = over(main, layer, limits=lim).bgra
    assert [int(v) for v in bgra[100, 100]] == [153, 102, 51, 255]               # bands 1, 2, 3 as R, G, B
    assert [int(v) for v in over(main, layer, bands=[4, 2, 0], limits=lim).bgra[100, 100]] == [51, 153, 255, 255]
    assert [int(v) for v in over(main, layer, bands=[3], limits=lim).bgra[100, 100]] == [204, 204, 204, 255]
    assert [int(v) for v in over(main, layer, bands=[3, 3, 0], limits=lim).bgra[100, 100]] == [51, 204, 204, 255]


def test_without_limits_its_own_range_is_drawn(main, tmp_path):
    v = np.tile(np.linspace(300.0, 340.0, 600, dtype=np.float32), (480, 1))
    v[:200, :200] = -9999.0                    # not part of the range
    pic = over(main, write(tmp_path / "dsm.tif", v, X0, Y0, PX, nodata=-9999), limits=None)
    row = pic.bgra[-5, :, 1].astype(int)
    assert row[2] <= 3 and row[-3] >= 252 and abs(int(row[len(row) // 2]) - 127) <= 3


# ---------------- how it is read ----------------
def _reads(monkeypatch, path):
    """The windows read from a file: [(level, step, pixels returned), ...]."""
    rd, got = CF._reader(path), []
    real = rd.read_window

    def read_window(x0, y0, x1, y1, bands=None, level=0, step=1):
        a = real(x0, y0, x1, y1, bands=bands, level=level, step=step)
        got.append((level, step, a.shape[0] * a.shape[1]))
        return a
    monkeypatch.setattr(rd, "read_window", read_window)
    return got


def test_a_large_file_is_read_reduced(main, tmp_path, monkeypatch):
    """From its overviews when it has them, every n-th pixel when it has none: never whole. No finer overview than the
    picture is: it was every second pixel of level 2, four times as much to read, for the same picture."""
    x = {"tile": (256, 256), "compression": "zlib"}
    for levels in (0, 3):
        layer = utm_layer(tmp_path / f"big{levels}.tif", -8, -8, 0.1, 3200, 2560, levels=levels, **x)
        got = _reads(monkeypatch, layer)
        pic = over(main, layer, max_pixels=150_000)
        assert off(pic) < 0.35                 # a picture pixel is 1.4 main image pixels here
        assert pic.bgra.shape[0] * pic.bgra.shape[1] <= 1.5 * 150_000
        assert len(got) == 1 and got[0][2] == pic.bgra.shape[0] * pic.bgra.shape[1]
        assert pic.step == pytest.approx(8.0 if levels else 6.0)
        assert got[0][:2] == ((3, 1) if levels else (0, 6)), got


def test_many_bands_are_decoded_in_strips(main, tmp_path, monkeypatch):
    """A pixel-interleaved cube: all its bands are decoded for three of them, a few rows of tiles at a time."""
    v = ground(X0 + (np.arange(W) + 0.5) * PX, (Y0 - (np.arange(H) + 0.5) * PX)[:, None])
    cube = np.repeat(v[:, :, None], 24, axis=2).round().astype(np.uint8)
    layer = write(tmp_path / "cube.tif", cube, X0, Y0, PX, tile=(64, 64), compression="zlib", planarconfig="contig")
    whole = over(main, layer).bgra
    monkeypatch.setattr(VL, "STRIP_BYTES", 2 * 10 * 64 * 64 * 24)                # two rows of ten tiles
    got = _reads(monkeypatch, layer)
    pic = over(main, layer)
    assert len(got) == 4 and np.array_equal(pic.bgra, whole)
    assert off(pic) < 0.12


def test_a_file_that_cannot_be_read_by_window(main, tmp_path, monkeypatch):
    layer = utm_layer(tmp_path / "layer.tif", 0, 0, PX, W, H)
    monkeypatch.setattr(CF, "_reader", lambda path: None)
    assert off(over(main, layer)) < 0.12
    monkeypatch.setattr(VL, "MAX_WHOLE_BYTES", 1000)
    with pytest.raises(VL.LayerError, match="too large"):
        over(main, layer)


def test_a_read_no_longer_wanted_stops(main, tmp_path):
    layer = utm_layer(tmp_path / "layer.tif", 0, 0, PX, W, H)
    assert over(main, layer, cancel=lambda: True) is None


# ---------------- the list ----------------
def test_the_list_comes_back_from_its_file(tmp_path):
    a, b = str(tmp_path / "a.tif"), str(tmp_path / "maps" / "b.tif")
    s = VL.LayerStore()
    assert not s and s.layers(a) == []
    s.put(a, [VL.new_layer(b, a, visible=False, opacity=0.35), VL.new_layer(str(tmp_path / "c.tif"), a)])
    t = VL.LayerStore(json.loads(json.dumps(s.to_json())))
    assert t.layers(a.upper() if os.name == "nt" else a) == s.layers(a)
    assert [x["path"] for x in t.layers(a)] == [b, str(tmp_path / "c.tif")]
    assert (t.layers(a)[0]["visible"], t.layers(a)[0]["opacity"]) == (False, 0.35)
    t.put(a, [])
    assert not t and t.to_json()["images"] == {}


def test_a_damaged_list_is_read_as_far_as_it_goes(tmp_path):
    p = str(tmp_path / "x.tif")
    data = {"images": {"m.tif": [{"path": p, "opacity": "7"}, {"path": p}, {"opacity": 1}, "x", None], "n.tif": 3}}
    assert VL.LayerStore(data).layers("m.tif") == [{"path": p, "rel": None, "visible": True, "opacity": 1.0}]
    for bad in (None, [], {"images": []}, "x"):
        assert not VL.LayerStore(bad)


def test_images_moved_together_keep_their_layers(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    for d in (new / "maps", tmp_path / "other"):
        d.mkdir(parents=True)
    for f in (new / "m.tif", new / "maps" / "b.tif", tmp_path / "other" / "m.tif"):
        f.write_bytes(b"x")
    s = VL.LayerStore()
    s.put(str(old / "m.tif"), [VL.new_layer(str(old / "maps" / "b.tif"), str(old / "m.tif"))])
    assert s.adopt(str(new / "m.tif"), only_one=lambda: False) is None      # another folder's image of that name, perhaps
    assert s.adopt(str(new / "m.tif")) == str(old / "m.tif")
    assert s.layers(str(old / "m.tif")) == []
    layer = s.layers(str(new / "m.tif"))[0]
    assert VL.find_file(layer, str(new / "m.tif")) == str(new / "maps" / "b.tif")
    assert VL.find_file(layer, str(tmp_path / "other" / "m.tif")) is None
    # an image that is still where it was keeps its own
    assert s.adopt(str(tmp_path / "other" / "m.tif")) is None


def test_a_file_that_is_not_a_list_is_set_aside(tmp_path):
    p = str(tmp_path / VL.FILE_NAME)
    assert not VL.LayerStore.load(p) and os.listdir(tmp_path) == []
    for bad in ('{"images": {"m.tif": [', "[1, 2]"):
        with open(p, "w") as f:
            f.write(bad)
        assert not VL.LayerStore.load(p)
        assert not os.path.exists(p) and open(p + ".damaged").read() == bad


# ════════════════════════════════════════════════════════════════════════
# Raw drone frames, over a DSM: the scene of test_dsm_geometry, a frame rendered from the closed form of a plateau
# ════════════════════════════════════════════════════════════════════════
def like(a, b, where):
    """How alike two pictures are where they can be compared (correlation)."""
    assert where.mean() > 0.2, where.mean()
    return np.corrcoef(a[where].astype(float), b[where].astype(float))[0, 1]


def on_the_main(pic, shape):
    """A layer's picture (green, alpha) resampled on the pixels of the main image."""
    centre = np.array([[1, 0, .5], [0, 1, .5], [0, 0, 1]])                        # (cv2 counts from pixel centres)
    to_pic = np.linalg.inv(centre) @ np.linalg.inv(np.vstack([pic.M, (0, 0, 1)])) @ centre
    out = cv2.warpAffine(pic.bgra, to_pic[:2], (shape[1], shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    return out[:, :, 1], out[:, :, 3] > 250


def with_gps_error(scene, folder, east, north, **meta):
    """The scene's frame with its GPS that many metres off."""
    fp = str(folder / "frame_off.jpg")
    shutil.copyfile(scene.frame, fp)
    m = dict(META.get_meta(scene.frame), **meta)
    m["lat"] += north / 110540.0
    m["lon"] += east / (111320.0 * np.cos(np.radians(m["lat"])))
    META._put(fp, {k: v for k, v in m.items() if v is not None})
    return fp


def test_a_raw_frame_is_laid_over_the_mosaic_through_the_dsm(dsm_scene, tmp_path):
    """The mosaic's own picture comes back, on the plateau (30 m high) and on the ground, although the frame's GPS is
    3 m off; without the DSM nothing fits."""
    frame = with_gps_error(dsm_scene, tmp_path, 3.0, -2.0)
    B, dsm = dsm_scene.B[:, :, 1], {"dsm": dsm_scene.dsm, "frame_align": True}
    pic = VL.read_frame(dsm_scene.ortho, {}, frame, dsm)
    assert pic.how == "dsm" and "frame aligned" in pic.note and "approximate" not in pic.note, pic.note
    assert pic.frame == (B.shape[1], B.shape[0])
    got, seen = on_the_main(pic, B.shape)
    assert like(got, B, seen) > 0.93
    raw = VL.read_frame(dsm_scene.ortho, {}, frame, dict(dsm, frame_align=False))
    assert "approximate" in raw.note, raw.note
    flat = VL.read(VL.place(dsm_scene.ortho, {}, frame), frame, limits=AS_IS)
    assert flat.how == "gps"
    for pic in (raw, flat):
        got, seen = on_the_main(pic, B.shape)
        assert like(got, B, seen) < 0.6


def test_a_raw_frame_follows_the_edits_of_the_mosaic(dsm_scene):
    ax = {"crop_rect": {"x": 100, "y": 60, "width": 700, "height": 720}, "crop_rect_ref_size": {"w": 900, "h": 900},
          "rotate": 90}
    from ..project_tab import ProjectTab
    B = ProjectTab.__new__(ProjectTab)._apply_ax_to_raw(dsm_scene.B.copy(), ax, src_channel_order="rgb")[0][:, :, 1]
    pic = VL.read_frame(dsm_scene.ortho, ax, dsm_scene.frame, {"dsm": dsm_scene.dsm})
    assert pic.frame == (B.shape[1], B.shape[0])
    got, seen = on_the_main(pic, B.shape)
    assert like(got, B, seen) > 0.93


def test_a_mosaic_is_laid_over_a_raw_frame_through_the_dsm(dsm_scene, tmp_path):
    """What each pixel of the frame sees, taken from the mosaic: the frame's own picture."""
    frame = with_gps_error(dsm_scene, tmp_path, 3.0, -2.0)
    F = cv2.imread(frame)[:, :, 1]
    dsm = {"dsm": dsm_scene.dsm, "frame_align": True}
    pic = VL.read(VL.place(frame, {}, dsm_scene.ortho, dsm=dsm), dsm_scene.ortho, limits=AS_IS)
    assert pic.how == "dsm" and "frame aligned" in pic.note, pic.note
    got, seen = on_the_main(pic, F.shape)
    assert like(got, F, seen & (F > 0)) > 0.9
    flat = VL.read(VL.place(frame, {}, dsm_scene.ortho), dsm_scene.ortho, limits=AS_IS)
    assert flat.how == "gps"
    got, seen = on_the_main(flat, F.shape)
    assert like(got, F, seen & (F > 0)) < 0.6


def test_the_frames_around_a_raw_frame_are_not_read_for_a_layer(dsm_scene, tmp_path, monkeypatch):
    """A Phase One frame tells its GPS altitude and no height above the ground. Find canopy may measure that on up to
    seven frames of 55 MB; to draw a layer they are left alone, and the reason names the DSM."""
    def read(*_a, **_k):
        raise AssertionError("the frames around it are read")
    monkeypatch.setattr(CF, "calibrate_frame", read)
    monkeypatch.setattr(CF, "_borrowed_calibration", read)
    monkeypatch.setattr(CF, "_DSM_HINT", None)
    frame = with_gps_error(dsm_scene, tmp_path, 0.0, 0.0, alt_rel=None)
    p = VL.place(dsm_scene.ortho, {}, frame)
    assert not p.sure and "Choose a DSM" in p.note
    p = VL.place(frame, {}, dsm_scene.ortho)
    assert not p.sure and p.note == "the main image has no georeference"
    CF.set_dsm_hint({"dsm": dsm_scene.dsm})
    pic = VL.read_frame(dsm_scene.ortho, {}, frame, {"dsm": dsm_scene.dsm})
    B = dsm_scene.B[:, :, 1]
    got, seen = on_the_main(pic, B.shape)
    assert like(got, B, seen) > 0.93


def test_a_frame_beside_the_mosaic_or_off_the_dsm_says_so(dsm_scene, tmp_path):
    with pytest.raises(VL.LayerError, match="the DSM has no data under this frame"):
        VL.read_frame(dsm_scene.ortho, {}, with_gps_error(dsm_scene, tmp_path, 600.0, 0.0), {"dsm": dsm_scene.dsm})


def test_the_dsm_of_a_project_is_found(dsm_scene, tmp_path, own_settings):
    """The one of Find canopy, else the one of the Annotator's raw frames, else a file named like one beside the mosaic."""
    from .. import canopy_finder_dialog as D
    from ..viewer_layers_dialog import dsm_for
    project, flight = tmp_path / "project", tmp_path / "flight"
    project.mkdir(), flight.mkdir()
    mosaic = shutil.copyfile(dsm_scene.ortho, str(flight / "2024_orthomosaic.tif"))
    assert dsm_for(str(project), mosaic) is None and dsm_for("", mosaic) is None
    shutil.copyfile(dsm_scene.dsm, str(flight / "2024_unnamed.tif"))              # (not opened: no word for it)
    shutil.copyfile(dsm_scene.ortho, str(flight / "2024_dsm_hillshade.tif"))      # (three bands: not elevations)
    assert dsm_for(str(project), mosaic) is None
    beside = shutil.copyfile(dsm_scene.dsm, str(flight / "2024_dsm.tif"))
    assert VL.norm(dsm_for(str(project), mosaic)["dsm"]) == VL.norm(beside)
    annotator = shutil.copyfile(dsm_scene.dsm, str(tmp_path / "annotator.tif"))
    (project / "raw_frames.json").write_text(json.dumps({"dsm": annotator}))
    assert dsm_for(str(project), mosaic) == {"dsm": annotator, "frame_align": True}
    finder, s = shutil.copyfile(dsm_scene.dsm, str(tmp_path / "finder.tif")), D.QtCore.QSettings(*own_settings)
    for k, v in (("path", finder), ("z_offset", 1.5), ("canopy", 2.0), ("frame_align", "false")):
        s.setValue(D.dsm_key(str(project)) + "/" + k, v)
    assert dsm_for(str(project), mosaic) == {"dsm": finder, "ortho": "", "dsm_z_offset": 1.5, "dsm_surface_offset": 2.0,
                                             "frame_align": False}
    os.remove(finder)
    assert dsm_for(str(project), mosaic)["dsm"] == annotator                      # (gone: the next one)
