"""Composites: red, green and blue of several files over an image (viewer_layers.composite, ViewerLayers.compose, the
bands of the other files in the Stretch window).

Two checks carry the most: every value of a composite is the one of the file's pixel worked out here by hand, and a
composite of three one-band files looks as the same three bands do in one file."""
import dataclasses
import gc
import json
import os
import shutil
import threading
import time

import numpy as np
import pytest
import tifffile
from PyQt5 import QtCore, QtWidgets, sip

from .. import project_tab as PT
from .. import view_alignment as VA
from .. import viewer_layers as VL
from .. import viewer_layers_dialog as LD
from .test_dsm_geometry import GSD, OX, OY, Z_GROUND, _no_dsm_hint_left_behind, _private_exif_cache, dsm_scene  # noqa: F401 (fixtures)
from .test_layer_values import exported, project, record
from .test_viewer_layers import H, PX, UTM, W, X0, Y0, write
from .test_viewer_layers_screen import drag, save_in, screen, textured, watch_files, zoom_in  # noqa: F401 (screen: a fixture)

pytestmark = [pytest.mark.viewer, pytest.mark.io]

OK, CANCEL = QtWidgets.QDialog.Accepted, QtWidgets.QDialog.Rejected


# ---------------- the values ----------------
def noise(path, dx=0.0, dy=0.0, px=PX, w=W, h=H, dtype=np.uint16, seed=1, epsg=UTM, py=None, x=None, y=None, **kw):
    v = np.random.default_rng(seed).integers(1, 250 if dtype == np.uint8 else 9000, (h, w)).astype(dtype)
    write(path, v, X0 + dx if x is None else x, Y0 - dy if y is None else y, px, epsg=epsg, py=py, **kw)
    return str(path), v


def laid(main, *files, ax=None, **kw):
    return VL.composite([(VL.sample(VL.place(main, ax, f), f, bands=[b], **kw), b) for f, b in files])


def ground_of(s, x, y, px):
    """The ground under the middle of each pixel of a composite, whose finest file has its corner at (x, y)."""
    (sx, sy), (ox, oy) = s.pixel
    h, w = s.arr.shape[:2]
    return x + (ox + (np.arange(w) + 0.5) * sx) * px, y - (oy + (np.arange(h) + 0.5) * sy) * px


def test_each_colour_is_the_pixel_its_file_has_there(tmp_path):
    """Of files with other pixels, other sizes and another corner; the main image is one of them."""
    main, m = noise(tmp_path / "main.tif", px=0.5, seed=1)
    coarse, c = noise(tmp_path / "coarse.tif", 33.3, 21.7, px=1.7, w=90, h=80, seed=2)
    fine, f = noise(tmp_path / "fine.tif", 50.1, 40.2, px=0.31, w=500, h=420, seed=3, dtype=np.float32)
    s = laid(main, (main, 0), (coarse, 0), (fine, 0))
    e, n = ground_of(s, X0 + 50.1, Y0 - 40.2, 0.31)
    assert s.arr.shape == (420, 500, 4) and s.arr.dtype == np.float32
    here = np.ones((420, 500), bool)
    for i, (v, x, y, px) in enumerate(((m, X0, Y0, 0.5), (c, X0 + 33.3, Y0 - 21.7, 1.7), (f, X0 + 50.1, Y0 - 40.2, 0.31))):
        col, row = (e - x) / px, (y - n) / px
        inside = ((col >= 0) & (col < v.shape[1]))[None] & ((row >= 0) & (row < v.shape[0]))[:, None]
        want = v[np.clip(row, 0, v.shape[0] - 1).astype(int)][:, np.clip(col, 0, v.shape[1] - 1).astype(int)]
        sure = (np.abs(col - np.round(col)) > 0.01)[None] & (np.abs(row - np.round(row)) > 0.01)[:, None]     # (not on an edge)
        assert (s.arr[:, :, i] == want)[inside & sure].all(), i
        here &= inside
    edge = np.abs(np.gradient(here.astype(float))).sum(axis=0) > 0
    assert ((s.arr[:, :, 3] > 0) == here)[~edge].all() and 0.5 < here.mean() < 1 and s.data((0, 1, 2)).sum() == (s.arr[..., 3] > 0).sum()


def test_a_colour_in_another_coordinate_system(tmp_path):
    from pyproj import Transformer
    main, m = noise(tmp_path / "main.tif", seed=1)
    lon, lat = Transformer.from_crs(UTM, 4326, always_xy=True).transform(X0 + 40, Y0 - 30)
    far, v = noise(tmp_path / "degrees.tif", px=9e-6, w=180, h=160, seed=2, epsg=4326, x=lon, y=lat)
    s = laid(main, (main, 0), (far, 0), (main, 0))
    h, w = s.arr.shape[:2]
    e, n = np.meshgrid(*ground_of(s, X0, Y0, PX))
    x, y = Transformer.from_crs(UTM, 4326, always_xy=True).transform(e.ravel(), n.ravel())
    col, row = (x - lon) / 9e-6, (lat - y) / 9e-6
    sure = (np.abs(col - np.round(col)) > 0.02) & (np.abs(row - np.round(row)) > 0.02)
    inside = (col >= 0) & (col < 180) & (row >= 0) & (row < 160)
    got = s.arr.reshape(-1, 4)
    use = sure & inside
    assert use.sum() > 20000 and (got[use, 1] == v[row[use].astype(int), col[use].astype(int)]).all()
    assert (got[use, 3] > 0).all() and not got[sure & ~inside, 3].any()


def test_bands_of_one_scene_are_not_moved_and_a_colour_needs_all_three(tmp_path):
    main, _m = noise(tmp_path / "main.tif", seed=9)
    files = [noise(tmp_path / f"B0{i}.tif", 12.25, 8.75, px=2.0, w=100, h=90, seed=i, nodata=0) for i in (4, 3, 2)]
    v = files[1][1].copy()
    v[10:20, 30:50] = 0                            # (no data in the green one only)
    write(files[1][0], v, X0 + 12.25, Y0 - 8.75, 2.0, nodata=0)
    s = laid(main, *[(f, 0) for f, _v in files])
    want = np.dstack([files[0][1], v, files[2][1]])
    assert s.arr.dtype == np.uint16 and (s.arr[:, :, :3] == want).all()
    hole = np.zeros((90, 100), bool)
    hole[10:20, 30:50] = True
    assert (s.data((0, 1, 2)) == ~hole).all() and (s.data((0,)) == ~hole).all()
    pic = s.picture((0, 1, 2), s.limits((0, 1, 2)))
    assert ((pic.bgra[:, :, 3] == 0) == hole).all() and pic.px_m == pytest.approx(2.0, rel=1e-3)
    # masks, of ones and zeros
    masks = [write(tmp_path / f"mask{i}.tif", s.arr[:, :, i] > 4500, X0 + 12.25, Y0 - 8.75, 2.0) for i in range(3)]
    t = laid(main, *[(f, 0) for f in masks])
    assert (t.arr[:, :, :3] == (s.arr[:, :, :3] > 4500)).all() and t.picture((0, 1, 2), t.limits((0, 1, 2))) is not None
    # read coarse, all of them the same: the pixels it tells of are still those of the finest file
    twice = write(tmp_path / "B11.tif", v[::2, ::2], X0 + 12.25, Y0 - 8.75, 4.0)
    u = laid(main, (twice, 0), (files[0][0], 0), (twice, 0), step=16.0)
    assert u.px_m == pytest.approx(2.0, rel=1e-3) and u.px_m * u.step == pytest.approx(8.0, rel=1e-3)
    with pytest.raises(VL.LayerError, match="three bands"):
        apart, _v = noise(tmp_path / "apart.tif", 250.0, 200.0, px=1.0, w=40, h=30, seed=5)
        laid(main, (files[0][0], 0), (files[1][0], 0), (apart, 0))


def test_the_black_around_a_mosaic_is_no_colour(tmp_path):
    """Flights of three dates, black where there was none and without a no-data value: as each is drawn by itself."""
    yy, xx = np.mgrid[0:H, 0:W]
    files, flown = [], [np.ones((H, W), bool), xx > 90, xx + yy < 800]
    for i, on in enumerate(flown):
        v = np.random.default_rng(i).integers(60, 200, (H, W, 3)).astype(np.uint8)
        v[20:26, 120:140, i] = 0                   # (black in one band only: a value)
        v[~on] = 0
        files.append(write(tmp_path / f"date{i}.tif", v, X0, Y0, PX))
    s = laid(files[0], *[(f, i) for i, f in enumerate(files)])
    assert ((s.arr[:, :, 3] > 0) == (flown[0] & flown[1] & flown[2])).all() and min(s.limits((0, 1, 2))[0]) >= 60


def test_zero_is_a_value_of_a_file_with_one_band(tmp_path):
    """Heights of three dates, 0.0 on the ground: the composite is black there, and does not show the image under it. The
    black around a file of many bands is none, also when only one of them was read."""
    main, _m = noise(tmp_path / "main.tif", seed=1)
    trees = np.mgrid[0:H, 0:W][1] > 200
    heights = [write(tmp_path / f"height{i}.tif", np.where(trees, 10.0 + i, 0.0).astype(np.float32), X0, Y0, PX) for i in range(3)]
    a = laid(main, *[(f, 0) for f in heights]).picture((0, 1, 2), ([0.0] * 3, [12.0] * 3)).bgra
    assert a[:, :, 3].all() and not a[~trees][:, :3].any() and a[trees][:, :3].all()
    many = np.random.default_rng(3).integers(60, 900, (H, W, 5)).astype(np.uint16)
    many[~trees] = 0
    many = write(tmp_path / "many.tif", many, X0, Y0, PX, photometric="minisblack", planarconfig="contig")
    s = laid(main, (many, 4), (many, 2), (many, 0))
    assert ((s.picture((0, 1, 2), s.limits((0, 1, 2))).bgra[:, :, 3] > 0) == trees).all()


def test_the_least_sure_place_is_told_and_what_there_is_to_say_of_the_others(tmp_path):
    main, parts = noise(tmp_path / "main.tif", seed=9)[0], []
    for how, note in (("georeference", "related to about 3 m only"), ("gps", "a raw frame placed by its GPS"), ("own", "by 5 spots")):
        f = noise(tmp_path / f"{how}.tif", seed=len(parts))[0]
        s = VL.sample(VL.place(main, None, f), f, bands=[0])
        s.placement = dataclasses.replace(s.placement, how=how, note=note)
        parts.append((s, 0))
    p = VL.composite(parts).placement
    assert (p.how, p.note) == ("gps", "a raw frame placed by its GPS; related to about 3 m only")


def test_a_part_read_coarsely_is_told(tmp_path):
    """The pixels a composite tells of are those of its coarsest reading, and only values that were all read at full
    detail are told as exact."""
    main, _m = noise(tmp_path / "main.tif", seed=1)
    small, _v = noise(tmp_path / "small.tif", 20.0, 20.0, w=60, h=50, seed=2)
    read = {f: VL.sample(VL.place(main, None, f), f, bands=[0], max_pixels=n) for f, n in ((main, W * H // 16), (small, None))}
    s = VL.composite([(read[f], 0) for f in (small, main, main)])
    assert s.coarse >= 4 and not s.exact and not s.at(70.5, 60.5)[1] and s.picture((0, 1, 2), s.limits((0, 1, 2))).coarse >= 4
    whole = laid(main, (small, 0), (main, 0), (main, 0))
    assert whole.coarse == pytest.approx(1.0) and whole.at(70.5, 60.5)[1]


def test_mosaics_over_a_raw_frame_lie_on_one_another(dsm_scene, tmp_path):  # noqa: F811
    """Red, green and blue of one mosaic in a file each, blue cut at another corner, over a drone's frame on a rough
    DSM: every pixel of the composite is one of the mosaic."""
    x, y, px, B = OX, OY, GSD, dsm_scene.B
    z = np.full((B.shape[0] // 4,) * 2, Z_GROUND, np.float32)
    z += 20.0 * (np.random.default_rng(3).random(z.shape) > 0.6)
    dsm = write(tmp_path / "rough.tif", z, x, y, 4 * px, epsg=32721)
    files = [write(tmp_path / f"{n}.tif", B[c:, c:, i], x + c * px, y - c * px, px, epsg=32721) for i, (n, c) in enumerate((("r", 0), ("g", 0), ("b", 7)))]
    s = VL.composite([(VL.sample(VL.place(dsm_scene.frame, {}, f, dsm={"dsm": dsm, "frame_align": False}), f, bands=[0]), 0) for f in files])
    on = s.arr[:, :, 3] > 0
    (sx, sy), (ox, oy) = s.pixel
    assert (sx, sy) == (1.0, 1.0) and on.sum() > 50000
    rows, cols = np.nonzero(on)
    for c in (0, 7):                               # (counted in the file it is laid on)
        true = B[np.clip(rows + int(oy) + c, 0, B.shape[0] - 1), np.clip(cols + int(ox) + c, 0, B.shape[1] - 1)]
        same = [(s.arr[rows, cols, i] == true[:, i]).mean() for i in range(3)]
        if same[0] > 0.999:
            break
    assert min(same) > 0.999, same


# ---------------- names, and the list ----------------
SCENE = [f"C:/x/T20MRB_20261227T142719_{b}.cogref" for b in ("B02_10m", "B03_10m", "B04_10m", "B08_10m", "B11_20m")]


def test_what_the_bands_are_called():
    names = lambda *files: VL.tell_apart(["C:/x/" + f for f in files])
    assert VL.tell_apart(SCENE) == ["B02_10m", "B03_10m", "B04_10m", "B08_10m", "B11_20m"]
    assert VL.tell_apart(SCENE[:3]) == ["B02", "B03", "B04"]
    assert names("LC09_L2SP_231062_SR_B4.tif", "LC09_L2SP_231062_ST_B10.tif") == ["SR_B4", "ST_B10"]
    assert names("2014_10_02_BCI_50ha.tif", "2015_09_24_BCI_50ha.tif", "whole island.tif") == ["2014_10_02", "2015_09_24", "whole island"]
    assert VL.tell_apart(["C:/a/ortho.tif", "C:/b/ortho.tif"]) == ["a/ortho.tif", "b/ortho.tif"]
    assert names("x.tif", "x.png") == ["x.tif", "x.png"] and names("alone.tif") == ["alone"]
    # a file that only happens to share a word with them changes nothing; two words that are one
    assert names("ortho_20261227.tif", *[f"T20MRB_20261227_{b}.tif" for b in ("B02", "B03", "B04")]) == ["ortho_20261227", "B02", "B03", "B04"]
    assert names("p1_blue.tif", "p1_red edge.tif", "p1_red.tif") == ["blue", "red edge", "red"]
    # two products on one grid: the product, its day and the band, not the time it was made
    modis = ["MYD09Q1.A2026345.h10v08.061.2026359005050_sur_refl_b01.cogref"] + [
        f"MCD43A4.A2025169.h10v08.061.2025178033557_Nadir_Reflectance_Band{i}.cogref" for i in (3, 4, 1)]
    assert names(*modis) == ["MYD09Q1_A2026345_b01"] + [f"MCD43A4_A2025169_Band{i}" for i in (3, 4, 1)]
    assert names(*modis[:2]) == ["MYD09Q1_A2026345_b01", "MCD43A4_A2025169_Band3"]
    assert names(*[f"MOD16A3GF.A200{i}001.h12v11.061.202{i}264075104_LE_500m.cogref" for i in (0, 1)]) == ["A2000001", "A2001001"]


def test_a_closed_list_shows_which_band_it_is(qapp):
    """The names are long, red, green and blue stand beside one another: the band is at the end of the name."""
    box = PT._BandCombo()
    box.addItems(["MCD43A4_A2025169_Band1", "red"])
    said = []
    for wide in (12, 40):
        box.resize(box.fontMetrics().averageCharWidth() * wide + 40, 26)
        opt = QtWidgets.QStyleOptionComboBox()
        box.initStyleOption(opt)
        said.append(box.shown_text(opt))
        assert not box.grab().isNull()
    assert said[0].startswith("M") and said[0].endswith("nd1") and "\u2026" in said[0] and said[1] == "MCD43A4_A2025169_Band1"


@pytest.mark.parametrize("names, line", [
    ("B04_10m, B03_10m, B02_10m", None), ("2015_09_24 red, 2014_10_02 red, 2015_09_24 blue", None),
    ("2014_10_02 red, 2014_10_15 red, 2014_10_15 blue", None),                                 # (not "15 red")
    ("20261220_B04, 20261220_B03, 20261220_B02", "20261220_B04, B03, B02"),
    ("2014_10_02 red, 2014_10_02 green, 2014_10_02 blue", "2014_10_02 red, green, blue"),
    ("ortho 3, ortho 2, ortho 1", "ortho 3, 2, 1"), ("second, second, second", None)])
def test_what_three_bands_have_in_common_is_said_once(names, line):
    assert VL.in_a_line(names.split(", ")) == (line or names)


@pytest.mark.parametrize("files, want", [
    (SCENE, "B04_10m B03_10m B02_10m"),
    ([f"C:/x/LC09_L2SP_231062_SR_B{i}.tif" for i in range(1, 8)], "B4 B3 B2"),
    ([f"C:/x/LT05_L2SP_231062_SR_B{i}.tif" for i in range(1, 6)], "B3 B2 B1"),
    ([f"C:/x/MOD09A1.A2023273.h11v09_sur_refl_b0{i}.tif" for i in range(1, 8)], "b01 b04 b03"),
    ([f"C:/x/MCD43A4.A2025169.h10v08_Nadir_Reflectance_Band{i}.tif" for i in range(1, 8)], "Band1 Band4 Band3"),
    (["C:/x/site_nir.tif", "C:/x/site_red.tif", "C:/x/site_blue.tif", "C:/x/site_green.tif"], "red green blue"),
    ([f"C:/x/p1_transparent_reflectance_{b}.tif" for b in ("blue", "green", "nir", "red edge", "red")], "red green blue"),
    ([f"C:/x/scene_{b}.tif" for b in ("coastal_blue", "blue", "green_i", "green", "yellow", "red", "rededge")], "red green blue"),
    (["C:/x/first.tif", "C:/x/second.tif"], "first second second")])
def test_the_first_guess_is_natural_colours_when_the_names_tell_them(files, want):
    got = VL.natural([(n, p, 0) for n, p in zip(VL.tell_apart(files), files)])
    assert " ".join(n for n, _p, _b in got) == want


def test_the_same_bands_of_another_date():
    later = [p.replace("20261227T142719", "20270105T142801") for p in SCENE]
    rgb = VL.new_composite([(n, p, 0) for n, p in zip(VL.tell_apart(SCENE), SCENE)][1:4], SCENE[0])["rgb"]
    want = [("B03_10m", later[1], 0), ("B04_10m", later[2], 0), ("B08_10m", later[3], 0)]
    assert VL.same_bands(rgb, SCENE, later) == want and VL.same_bands(rgb, SCENE, later[::-1]) == want
    assert VL.same_bands(rgb, SCENE, later[:3]) is None and VL.same_bands(rgb, SCENE, later + SCENE) is None      # (not there; two of them)
    # the image itself is known by its name among the bands too, never by its place; else it is the image there
    first = VL.new_composite([("B02_10m", SCENE[0], 0)] * 3, SCENE[0])["rgb"]
    assert VL.same_bands(first, SCENE, later[1:] + later[:1])[0][1] == later[0] and VL.same_bands(first, SCENE, later[1:]) is None
    here, there = ["C:/x/2023-01-01.tif", "C:/x/site_nir.tif", "C:/x/site_red.tif"], ["C:/y/2024-05-01.tif", "C:/y/site_nir.tif", "C:/y/site_red.tif"]
    rgb = VL.new_composite([("a", here[1], 0), ("b", here[0], 2), ("c", here[0], 1)], here[0])["rgb"]
    assert VL.same_bands(rgb, here, there) == [("a", there[1], 0), ("b", there[0], 2), ("c", there[0], 1)]
    # red, not red edge; a name that holds a date is that of the next date's image
    plot = lambda n: [f"C:/x/{n}_ortho.tif"] + [f"C:/x/{n}_reflectance_{b}.tif" for b in ("green", "nir", "red edge", "red")]
    called = VL.tell_apart(plot("p1"))
    rgb = VL.new_composite([(called[i], plot("p1")[i], 0) for i in (4, 1, 3)], plot("p1")[0])["rgb"]
    assert [p for _n, p, _b in VL.same_bands(rgb, plot("p1"), plot("p2"))] == [plot("p2")[i] for i in (4, 1, 3)]
    rgb = VL.new_composite([("2023-01-01 3", here[0], 2)] * 3, here[0])["rgb"]
    assert VL.same_bands(rgb, here, there)[0] == ("2024-05-01 3", there[0], 2)
    # one more word than the image has: its name there; a band of another date here; what looks like it is not it
    here, there = ["C:/x/flight3.tif", "C:/x/chm_flight3.tif"], ["C:/y/flight4.tif", "C:/y/chm_flight4.tif"]
    rgb = VL.new_composite([("chm_flight3", here[1], 0), ("flight3 2", here[0], 1), ("flight3 1", here[0], 0)], here[0])["rgb"]
    assert VL.same_bands(rgb, here, there) == [("chm_flight4", there[1], 0), ("flight4 2", there[0], 1), ("flight4 1", there[0], 0)]
    rgb = VL.new_composite([(n, p, 0) for n, p in zip(VL.tell_apart(SCENE), SCENE)][:3], SCENE[0])["rgb"]
    assert [p for _n, p, _b in VL.same_bands(rgb, SCENE + ["C:/x/T20MRB_20250101T142801_B04_10m.tif"], later)] == later[:3]
    here, there = [["C:/x/%s_%s.tif" % (n, b) for b in bands] for n, bands in (("a", ("rgb", "green", "red")), ("b", ("rgb", "green_i", "red")))]
    rgb = VL.new_composite([("green", here[1], 0), ("red", here[2], 0), ("red", here[2], 0)], here[0])["rgb"]
    assert VL.same_bands(rgb, here, there) is None and VL.same_bands(rgb, here, there + ["C:/x/b_green.tif"])[0][1] == "C:/x/b_green.tif"


def test_a_composite_in_the_list(tmp_path):
    main, other = str(tmp_path / "m.tif"), str(tmp_path / "b.tif")
    new = VL.new_composite([("red", main, 0), ("nir", other, 3), ("b", other, 1)], main)
    new.update(visible=True, stretch={"auto": {"mode": "percentile", "low": 2.0, "high": 98.0}}, bands=[1])
    new["rgb"][1]["align"] = {"M": [[1.0, 0.0, 3.0], [0.0, 1.0, 4.0]], "by": "hand"}
    s = VL.LayerStore()
    s.put(main, [VL.new_layer(other, main), new])
    back = VL.LayerStore(json.loads(json.dumps(s.to_json())))
    assert back.layers(main) == s.layers(main) and VL.layer_key(back.layers(main)[1]) == new["id"]
    assert VL.of_files(back.layers(main)) == [s.layers(main)[0]]
    to = VL.moved(new, lambda p: p.replace("b.tif", "z.tif"))
    assert [os.path.basename(c["path"]) for c in to["rgb"]] == ["m.tif", "z.tif", "z.tif"] and new["rgb"][1]["path"] == other
    # something else in its place is no layer
    for wrong in ({"rgb": new["rgb"][:2]}, {"rgb": "abc"}, {"id": 7}, {"id": "x"}, {"rgb": [dict(c, band=-1) for c in new["rgb"]]},
                  {"rgb": [{"band": 0}] * 3}):
        assert VL.LayerStore({"images": {main: [dict(new, **wrong)]}}).layers(main) == []


# ---------------- on screen ----------------
NAMES = ("B04", "B03", "B02", "B08")


@pytest.fixture
def scene(screen, tmp_path):  # noqa: F811
    """A drone's picture with four bands of a satellite over it, a file each, and the same in one file."""
    yy, xx = np.mgrid[0:90, 0:120]
    v = np.dstack([1000 + 300 * i + 200 * np.sin(xx / (4.0 + i)) + 200 * np.cos(yy / (7.0 - i)) for i in range(4)]).astype(np.uint16)
    at = (X0 + 10, Y0 - 10, 2.0)

    class Scene:
        main = textured(tmp_path / "drone.tif")
        values = v
        files = [write(tmp_path / f"T20MRB_20261227_{n}.tif", band, *at) for n, band in zip(NAMES, np.moveaxis(v, 2, 0))]
        stack = write(tmp_path / "stack.tif", v, *at, photometric="minisblack", planarconfig="contig")
        keys = list(map(VL.norm, files))

        def open(self):
            self.v, = screen.open(self.main)
            (tmp_path / "project").mkdir()
            screen.pt.project_folder = str(tmp_path / "project")
            screen.L.add_and_tell(self.main, self.files)
            screen.settled()
            return self.v

        def names(self):
            return list(screen.L.names(self.main).values())

        def shown(self):
            return [screen.L.names(self.main)[k] for k in self.v.layer_items]

        def layer(self):
            """The composite that is the first of the list."""
            return next(x for x in screen.L.layers(self.main) if "rgb" in x)

        def base(self):
            return self.v.layer_items[VL.layer_key(self.layer())].base
    return Scene()


class Windows:
    """What the user does in the Stretch windows, one after the other."""

    def __init__(self, screen, monkeypatch):  # noqa: F811
        self.screen, self.seen, self.todo, self.wrong = screen, [], [], []

        def exec_(dlg):
            self.seen.append(dlg)
            try:
                assert self.todo, "a window that was not expected: " + dlg.windowTitle()
                back = self.todo.pop(0)(dlg)
            except BaseException as e:             # (raised in a slot it would be the end of Python)
                self.wrong.append(e)
                back = CANCEL
            return CANCEL if dlg.beyond else back
        monkeypatch.setattr(PT.ImageStretchDialog, "exec_", exec_)

    def then(self, *do):
        self.todo += do

    def all_done(self):
        self.screen.settled()
        came = self.screen.pump(20, lambda: self.wrong or not self.todo)
        self.screen.settled()
        if self.wrong:
            raise self.wrong.pop()
        assert came, "no window was opened"

    def stretch(self, viewer):
        self.screen.pt.open_stretch_dialog(viewer, self.screen.pt.get_current_root_name())
        self.all_done()


@pytest.fixture
def windows(screen, monkeypatch):  # noqa: F811
    w = Windows(screen, monkeypatch)
    yield w
    assert not w.wrong


def lists(dlg):
    """What the lists of red, green and blue say now."""
    return [c.currentText() for c in (dlg.cb_r, dlg.cb_g, dlg.cb_b)]


def pick(dlg, colour, name):
    combo = (dlg.cb_r, dlg.cb_g, dlg.cb_b)["rgb".index(colour)]
    i = combo.findText(name)
    assert i >= 0, (name, [combo.itemText(i) for i in range(combo.count())])
    combo.setCurrentIndex(i)


def rgb_mode(dlg):
    dlg.cb_disp_mode.setCurrentIndex(dlg.cb_disp_mode.findData("rgb"))


def test_a_composite_looks_as_one_file_of_the_three_bands(screen, scene, windows):  # noqa: F811
    v = scene.open()
    windows.then(lambda dlg: OK)
    screen.L.compose(v, scene.main)
    windows.all_done()
    x = scene.layer()
    assert [c["name"] for c in x["rgb"]] == ["B04", "B03", "B02"] and scene.names()[0] == "RGB: B04, B03, B02"
    assert scene.shown() == ["RGB: B04, B03, B02"] and x["opacity"] == 1.0 and not screen.told
    v.fit_to_window()
    ours, under = screen.with_and_without(v)
    # ... the same three bands, of the one file
    screen.L.add(scene.main, [scene.stack])
    screen.L.set_opacity(scene.main, VL.norm(scene.stack), 1.0)
    screen.settled()
    assert scene.shown() == ["stack.tif"]
    same = lambda a, b: a.std() > 15 and np.abs(a - b).max() <= 1
    assert same(ours, screen.picture(v)) and np.abs(ours - under).max() > 60
    # ... and near
    zoom_in(v, 5.0)
    screen.pump(0.5)
    screen.settled()
    theirs = screen.picture(v)
    screen.L.select(scene.main, VL.layer_key(x))
    screen.settled()
    screen.pump(0.5)
    screen.settled()
    assert scene.shown() == ["RGB: B04, B03, B02"] and same(screen.picture(v), theirs) and theirs.shape != ours.shape


def test_the_stretch_window_of_a_band_makes_a_composite(screen, scene, windows):  # noqa: F811
    v = scene.open()
    screen.L.select(scene.main, scene.keys[3])     # B08 alone
    screen.settled()
    before = json.dumps(screen.L.layers(scene.main))

    def one_band(dlg):
        names = [dlg.cb_r.itemText(i) for i in range(dlg.cb_r.count())]            # (the drone's: as far as it was read)
        assert "B08" in dlg.windowTitle() and names[:1] + names[-3:] == ["Band 1", "B04", "B03", "B02"] and "drone" in names[1]
        rgb_mode(dlg)
        assert dlg.beyond and not dlg.isVisible()
        return CANCEL

    def change(dlg):
        assert dlg.windowTitle() == "Stretch the layer RGB: B04, B03, B02" and lists(dlg) == ["B04", "B03", "B02"]
        assert dlg.cb_disp_mode.currentData() == "rgb" and dlg.sp_low.value() == 0.5
        screen.settled()
        assert [dlg.cb_r.itemText(i) for i in range(dlg.cb_r.count())] == ["drone 1", "drone 2", "drone 3", "B04", "B03", "B02", "B08"]
        assert dlg._bands_hint.text().startswith("7 bands of this image and its layers")
        pick(dlg, "r", "B08")
        screen.settled()
        assert scene.names()[0] == "RGB: B08, B03, B02" and scene.shown() == ["RGB: B08, B03, B02"]       # (at once)
        assert dlg.windowTitle() == "Stretch the layer RGB: B08, B03, B02"
        assert dlg.sp_min_ch[0].value() == pytest.approx(scene.values[..., 3].min(), abs=1)
        pick(dlg, "g", "B04")
        pick(dlg, "b", "drone 2")
        screen.settled()
        assert [c["name"] for c in scene.layer()["rgb"]] == ["B08", "B04", "drone 2"]
        return answer[0]
    # Cancel: the composite is gone, and what was on screen is there again
    answer = [CANCEL]
    windows.then(one_band, change)
    windows.stretch(v)
    assert json.dumps(screen.L.layers(scene.main)) == before and scene.shown() == ["T20MRB_20261227_B08.tif"]
    assert v.bar_target.key == scene.keys[3]
    # OK: it stays
    answer[0] = OK
    windows.then(one_band, change)
    windows.stretch(v)
    x = scene.layer()
    assert scene.names()[0] == "RGB: B08, B04, drone 2" and [c["band"] for c in x["rgb"]] == [0, 0, 1]
    assert x["stretch"] == {"auto": {"mode": "percentile", "low": 0.5, "high": 99.5}} and "bands" not in x
    assert [y for y in screen.L.layers(scene.main) if "path" in y] == [dict(y, visible=False) for y in json.loads(before)]
    # its window again: a stretch of its own, and Cancel puts back what it was
    def fixed(dlg):
        assert lists(dlg) == ["B08", "B04", "drone 2"]
        dlg.mode_abs.setChecked(True)
        dlg.cb_perch.setChecked(True)
        pick(dlg, "r", "B02")                      # (the limits start from those of the bands)
        for i, hi in enumerate((1500, 1400, 100)):
            dlg.sp_max_ch[i].setValue(hi)
        screen.pump(0.3)
        screen.settled()
        assert list(scene.base().limits[1]) == [1500, 1400, 100]
        return answer[0]
    answer[0], was = CANCEL, json.dumps(x)
    windows.then(fixed)
    windows.stretch(v)
    assert json.dumps(scene.layer()) == was and scene.shown() == ["RGB: B08, B04, drone 2"]
    answer[0] = OK
    windows.then(fixed)
    windows.stretch(v)
    assert scene.names()[0] == "RGB: B02, B04, drone 2" and scene.layer()["stretch"]["auto"]["hi"] == [1500, 1400, 100]
    assert not windows.todo and not screen.told


def test_a_file_with_colours_of_its_own_keeps_its_window(screen, scene, windows):  # noqa: F811
    """Red, green and blue of the file itself: as before. One of another file: a composite with the two others as picked."""
    v = scene.open()
    screen.L.add(scene.main, [scene.stack])
    screen.settled()
    key = VL.norm(scene.stack)

    def own(dlg):
        rgb_mode(dlg)
        dlg.cb_r.setCurrentIndex(dlg.cb_r.findData(3))
        screen.pump(0.3)
        screen.settled()
        assert not dlg.beyond and v.layer_items[key].base.bands == [3, 1, 2] and "RGB" not in " ".join(scene.names())
        return OK
    windows.then(own)
    windows.stretch(v)
    assert screen.L.layer(scene.main, key)["bands"] == [3, 1, 2]

    def another(dlg):
        assert dlg.cb_r.itemText(0) == "Band 1" and lists(dlg) == ["Band 4", "Band 2", "Band 3"]
        pick(dlg, "g", "B08")
        return CANCEL
    windows.then(another, lambda dlg: OK if lists(dlg) == ["stack 4", "B08", "stack 3"] else pytest.fail(str(lists(dlg))))
    windows.stretch(v)
    assert [(c["name"], c["band"]) for c in scene.layer()["rgb"]] == [("stack 4", 3), ("B08", 0), ("stack 3", 2)]
    assert screen.L.layer(scene.main, key)["bands"] == [3, 1, 2]           # (its own look stays)
    assert (scene.base().placement.how, scene.base().n_bands) == ("georeference", 3)


@pytest.mark.parametrize("kind", ["one band", "three bands", "photo"])
def test_from_the_stretch_window_of_the_image_itself(screen, tmp_path, windows, kind):  # noqa: F811
    """... whose bands are counted in its file, whatever the order they have in memory."""
    if kind == "one band":
        main, m = noise(tmp_path / "S_B02.tif", seed=1)
    elif kind == "three bands":
        main = textured(tmp_path / "drone.tif")
    else:
        import cv2
        main = str(tmp_path / "photo.png")
        a = np.dstack([np.full((H, W), k, np.uint8) for k in (30, 120, 220)])      # blue, green, red
        a[::7] += 9
        a[:, ::5] += 7
        cv2.imwrite(main, a)
    layers = [noise(tmp_path / f"S_B0{i}.tif", seed=i)[0] for i in (3, 4)]
    v, = screen.open(main)
    screen.L.add(main, layers)
    screen.L.select(main, None)                    # the image alone
    screen.settled()
    assert v.bar_target is None

    def first(dlg):
        assert dlg.windowTitle() == "Stretch Viewer"
        assert dlg.cb_disp_mode.model().item(dlg.cb_disp_mode.findData("rgb")).isEnabled()
        rgb_mode(dlg)
        if kind != "one band":
            assert not dlg.beyond                  # (its own bands, as ever)
            pick(dlg, "g", "B03")
        assert dlg.beyond
        return CANCEL
    want = {"one band": ["B04", "B03", "B02"]}.get(kind)

    def second(dlg):
        if want:
            assert lists(dlg) == want
        return OK
    windows.then(first, second)
    windows.stretch(v)
    x = screen.L.layers(main)[0]
    if kind == "photo":                            # (red is in the third place in memory, the first band of the file)
        red = x["rgb"][0]
        assert os.path.basename(red["path"]) == "photo.png" and red["band"] == {0: 2, 2: 0}[windows.seen[0].beyond[0]]
        base = v.layer_items[VL.layer_key(x)].base
        s = screen.L.values_of(base)
        assert np.median(s.arr[:, :, 0]) in ((30,) if red["band"] == 2 else (220,))
    assert VL.layer_key(x) in v.layer_items and v.bar_target.key == VL.layer_key(x)


def test_the_bars_act_on_a_composite(screen, scene, windows):  # noqa: F811
    v = scene.open()
    windows.then(lambda dlg: OK)
    screen.L.compose(v, scene.main)
    windows.all_done()
    bar = v._bandbar
    assert [b.toolTip() for b in bar._buttons_by_band.values()] == ["B04", "B03", "B02"]
    assert bar._composite_btn.text() == "RGB" and bar._composite_btn.isChecked()
    bar._buttons_by_band[1].click()                # green alone
    screen.settled()
    x = scene.layer()
    assert x["bands"] == [1] and scene.base().bands == [1]
    assert scene.base().range == (scene.values[..., 1].min(), scene.values[..., 1].max())
    a = screen.picture(v)[250:350, 400:500]
    assert (a[..., 0] == a[..., 1]).all() and a.std() > 5
    drag(v._stretchbar._slider_max, 500)
    screen.settled()
    assert set(x["stretch"]) == {"auto", "1"}
    # its window: that band; Cancel leaves it
    windows.then(lambda dlg: OK if dlg.cb_disp_mode.currentData() == "single" and dlg.cb_band.currentData() == 1
                 and lists(dlg) == ["B04", "B03", "B02"] else pytest.fail("not on its band"))
    windows.stretch(v)
    assert x is scene.layer() and x["bands"] == [1]
    v._bandbar._composite_btn.click()
    screen.settled()
    assert "bands" not in x and tuple(scene.base().bands) == (0, 1, 2)
    # by the pixels on screen
    zoom_in(v, 6.0)
    screen.pump(0.4)
    screen.settled()
    v._stretchbar._btn_view.click() if hasattr(v._stretchbar, "_btn_view") else v.bar_target.to_view()
    screen.pump(0.3)
    screen.settled()
    lo, hi = scene.base().limits
    assert x["stretch"]["auto"]["mode"] == "absolute" and (np.array(lo) < np.array(hi)).all()
    v.bar_target.auto()
    screen.settled()
    assert "auto" not in (x.get("stretch") or {})
    # other bands: the stretch of the former is not theirs
    screen.L.set_look(scene.main, VL.layer_key(x), bands=[1], stretch={"mode": "stddev", "k": 1.0})
    screen.L.set_look(scene.main, VL.layer_key(x), rgb=[x["rgb"][2], x["rgb"][1], x["rgb"][0]], bands=None, stretch=None)
    screen.settled()
    assert "stretch" not in x and scene.names()[0] == "RGB: B02, B03, B04"


def test_inspect_tells_the_three_files(screen, scene, windows):  # noqa: F811
    v = scene.open()
    windows.then(lambda dlg: OK)
    screen.L.compose(v, scene.main)
    windows.all_done()
    got = []
    v.pixel_clicked.connect(lambda _p, payload: got.append(payload["layers"]))
    item = v.layer_items[VL.layer_key(scene.layer())]
    x, y = 200.3, 150.7                            # of the image: 0.5 m; the bands: 2 m, from 10 m on
    row, col = int((y * PX - 10) / 2), int((x * PX - 10) / 2)
    want = [int(k) for k in scene.values[row, col, :3]]
    at = item.sceneTransform().map(QtCore.QPointF(x, y))
    now = screen.L.inspected(v, at, {"names": [], "values": [], "pixel": (0, 0)}, True)["layers"]
    assert now == [("RGB: B04, B03, B02", ["B04", "B03", "B02"], want, True)]
    screen.L.inspected(v, at, {"names": [], "values": [], "pixel": (0, 0)}, False)
    assert screen.pump(10, lambda: got) and got[-1] == [("RGB: B04, B03, B02", ["B04", "B03", "B02"], want, True)]
    # of files with several bands, that band
    screen.L.set_look(scene.main, VL.layer_key(scene.layer()), rgb=[
        VL.colour("drone 2", scene.main, 1, scene.main), VL.colour("stack 4", scene.stack, 3, scene.main), scene.layer()["rgb"][2]])
    screen.settled()
    item = v.layer_items[VL.layer_key(scene.layer())]
    want = [int(tifffile.imread(scene.main)[int(y), int(x), 1]), int(scene.values[row, col, 3]), want[2]]
    now = screen.L.inspected(v, at, {"names": [], "values": [], "pixel": (0, 0)}, True)["layers"]
    assert now == [("RGB: drone 2, stack 4, B02", ["drone 2", "stack 4", "B02"], want, True)]
    got.clear()
    screen.L.inspected(v, at, {"names": [], "values": [], "pixel": (0, 0)}, False)
    assert screen.pump(10, lambda: got) and got[-1] == now
    beside = item.sceneTransform().map(QtCore.QPointF(5.0, 5.0))                   # (the bands do not reach there)
    assert screen.L.inspected(v, beside, {"names": [], "values": [], "pixel": (0, 0)}, True)["layers"] == []
    # a layer that is a file, over it
    screen.L.set_visible(scene.main, scene.keys[1], True)
    screen.settled()
    both = [now[0], ("T20MRB_20261227_B03.tif", ["Gray"], [int(scene.values[row, col, 1])], True)]
    assert screen.L.inspected(v, at, {"names": [], "values": [], "pixel": (0, 0)}, True)["layers"] == both
    got.clear()
    screen.L.inspected(v, at, {"names": [], "values": [], "pixel": (0, 0)}, False)
    assert screen.pump(10, lambda: got) and got[-1] == both


@pytest.mark.parametrize("first", ["the image", "its layers"])
def test_inspect_is_exact_whatever_comes_first(screen, scene, windows, monkeypatch, first):  # noqa: F811
    """After a click the pixel of an image of the web is fetched, and those of the layers are: in any order."""
    v = scene.open()
    windows.then(lambda dlg: OK)
    screen.L.compose(v, scene.main)
    windows.all_done()
    got = []
    v.pixel_clicked.connect(lambda _p, payload: got.append(payload))
    x, y = 200.3, 150.7
    want = [int(k) for k in scene.values[int((y * PX - 10) / 2), int((x * PX - 10) / 2), :3]]
    at = v.layer_items[VL.layer_key(scene.layer())].sceneTransform().map(QtCore.QPointF(x, y))
    monkeypatch.setattr(screen.L, "_in_memory", lambda item, p, rgb=None: (rgb, [1.0, 1.0, 1.0], False))    # (a small picture)
    clicked = {"names": ["b1"], "values": [5.0], "pixel": (200, 150), "approximate": True}
    assert screen.L.inspected(v, at, clicked, False)["layers"][0][2:] == ([1.0, 1.0, 1.0], False)
    if first == "its layers":
        assert screen.pump(10, lambda: got)
    own = screen.L.inspected_again(v, {"names": ["b1"], "values": [6.0], "pixel": (200, 150)})
    if first == "the image":
        assert own["layers"][0][3] is False and screen.pump(10, lambda: got)
        own = got[-1]
    assert own["values"] == [6.0] and own["layers"] == [("RGB: B04, B03, B02", ["B04", "B03", "B02"], want, True)]
    # another place asked for since: nothing more is told of the first
    got.clear()
    screen.L.inspected(v, at, clicked, False)
    screen.L.inspected(v, at, clicked, True)
    assert not screen.pump(1.0, lambda: got)


def test_bands_read_before_are_not_read_again(screen, scene, windows, monkeypatch):  # noqa: F811
    v = scene.open()
    for k in scene.keys:
        screen.L.select(scene.main, k)
        screen.settled()
    read = []
    real = VL._read_file
    monkeypatch.setattr(VL, "_read_file", lambda path, *a, **k: read.append(os.path.basename(path)) or real(path, *a, **k))
    asked, limits = [], VL.Sampled.limits
    monkeypatch.setattr(VL.Sampled, "limits", lambda self, bands, *a, **k: asked.append(len(bands)) or limits(self, bands, *a, **k))
    windows.then(lambda dlg: OK)
    screen.L.compose(v, scene.main)
    windows.all_done()
    assert read == [] and scene.shown() == ["RGB: B04, B03, B02"]
    assert set(asked) == {3}                       # (of the three together; not of each file too)
    # a list of files not seen: those of the composite only
    seen = watch_files(monkeypatch)
    screen.L.reload(scene.main)
    screen.settled()
    assert sorted(set(read)) == ["T20MRB_20261227_B02.tif", "T20MRB_20261227_B03.tif", "T20MRB_20261227_B04.tif"]
    assert "T20MRB_20261227_B08.tif" not in seen


def test_a_composite_is_no_layer_to_measure_or_to_align(screen, scene, windows, tmp_path):  # noqa: F811
    from .. import layer_values as LV
    v = scene.open()
    entries = lambda: [t for t, _k in screen.L.choices(v)]
    before, n = entries(), LV.count(screen.pt, [scene.main])
    windows.then(lambda dlg: OK)
    screen.L.compose(v, scene.main)
    windows.all_done()
    key = VL.layer_key(scene.layer())
    assert entries() == before and LV.count(screen.pt, [scene.main]) == n == 4 and len(LV.files(screen.pt, [scene.main])) == 4
    assert screen.L.can_align(v, key) == (False, False) and not screen.L.align(v, scene.main, key)
    menu = screen.L.menu_of(v, scene.main, key)
    texts = [a.text() for a in menu.actions()]
    assert "Bands and stretch…" in texts and not any("lign" in t or "hand" in t for t in texts)
    menu.close()
    # nor for the window that aligns the layers of a viewer, when all of them are chosen there again
    assert screen.L.align(v, scene.main, start=False) and screen.pump(20, lambda: screen.L._aligning is not None)
    dlg = screen.L._aligning
    for which in (scene.keys[0], ""):
        dlg.scope.setCurrentIndex(dlg.scope.findData("layer:" + which))
    assert dlg.keys == scene.keys
    dlg.close()


def test_the_csv_is_the_same_with_and_without_a_composite(screen, scene, windows, tmp_path, monkeypatch):  # noqa: F811
    ring = [(60, 60), (200, 70), (190, 180), (70, 170)]
    project(screen, tmp_path, scene.main, scene.files[:3], {"crown": record("crown", ring)})
    rows = lambda: [{k: r[k] for k in r if k != "FakePath"} for r in exported(screen)[1]]       # (that one is drawn by lot)
    plain = rows()
    v = screen.viewers()["drone.tif"]
    windows.then(lambda dlg: OK)
    screen.L.compose(v, scene.main)
    windows.all_done()
    assert rows() == plain and [r["Layer"] for r in plain] == [""] * 3 + [os.path.basename(f) for f in scene.files[:3]]


def test_kept_with_the_project_and_its_files_followed(screen, scene, windows, tmp_path, monkeypatch):  # noqa: F811
    v = scene.open()
    windows.then(lambda dlg: OK)
    screen.L.compose(v, scene.main)
    windows.all_done()
    before = scene.base().placement.to_layer([(100.0, 100.0)])[0]
    # a layer of it is aligned: the composite follows, also when that layer is taken off
    align = {"M": [[0.25, 0.0, -20.0], [0.0, 0.25, -7.0]], "by": "hand"}
    screen.L.set_align(scene.main, scene.keys[0], align)
    screen.settled()
    assert scene.layer()["rgb"][0].get("align") is None
    lies = lambda i: screen.L._placed(scene.base().parts[i]).to_layer([(100.0, 100.0)])[0]
    assert np.allclose(lies(0), (5.0, 18.0)) and np.allclose(lies(1), before)
    screen.L.remove(scene.main, [scene.keys[0]])
    screen.settled()
    assert len(screen.L.layers(scene.main)) == 4 and np.allclose(lies(0), (5.0, 18.0))
    save_in(screen, tmp_path / "one", monkeypatch)
    kept = json.dumps(scene.layer(), sort_keys=True)
    screen.new_tab().load_project(str(tmp_path / "one"))
    screen.loaded("drone.tif")
    scene.v = screen.viewers()["drone.tif"]
    assert json.dumps(scene.layer(), sort_keys=True) == kept and scene.shown() == ["RGB: B04, B03, B02"]
    assert np.allclose(lies(0), (5.0, 18.0))


def test_the_same_composite_over_the_other_images(screen, tmp_path, windows):  # noqa: F811
    """Dates of one place, a root each, with their bands as layers; the third has other bands."""
    mains, bands = [], {}
    for i, (day, names) in enumerate((("20260101", ("B03", "B04", "B08")), ("20260601", ("B08", "B04", "B03")), ("20261101", ("B11", "B12")))):
        mains.append(noise(tmp_path / f"T20_{day}_B02.tif", seed=i)[0])
        bands[mains[-1]] = [noise(tmp_path / f"T20_{day}_{n}.tif", seed=10 * i + j)[0] for j, n in enumerate(names)]
    screen.pt.open_image_paths(mains, 1)
    screen.loaded(os.path.basename(mains[0]))
    for m in mains:
        screen.L.add(m, bands[m])
    screen.settled()
    v = screen.viewers()[os.path.basename(mains[0])]

    def everywhere(dlg):
        assert not dlg.cb_scope_project.isHidden() and dlg.cb_scope_root.isHidden()
        assert lists(dlg) == ["B04", "B03", "B02"]
        pick(dlg, "r", "B08")
        screen.settled()
        dlg.cb_scope_project.setChecked(True)
        return OK
    windows.then(everywhere)
    screen.L.compose(v, mains[0])
    windows.all_done()
    there = screen.L.layers(mains[1])
    assert [os.path.basename(c["path"]) for c in there[0]["rgb"]] == [f"T20_20260601_{b}.tif" for b in ("B08", "B03", "B02")]
    assert [x["visible"] for x in there] == [True] + [False] * 3 and there[0]["stretch"] == screen.L.layers(mains[0])[0]["stretch"]
    assert "rgb" not in screen.L.layers(mains[2])[0] and len(screen.told) == 1 and "20261101" in screen.told[0]
    # once more, with another stretch: that one there too, and no second line
    windows.then(lambda dlg: dlg.mode_sigma.setChecked(True) or dlg.cb_scope_project.setChecked(True) or OK)
    windows.stretch(v)
    assert len(screen.L.layers(mains[1])) == 4 and len(screen.L.layers(mains[0])) == 4
    assert screen.L.layers(mains[1])[0]["stretch"] == screen.L.layers(mains[0])[0]["stretch"] == {"auto": {"mode": "stddev", "k": 1.0}}


def camera(path, band, seed, how="<Camera:BandName>{}</Camera:BandName>"):
    """A photo of one band, as a MicaSense writes it: the file has a number, and its header the band."""
    v = np.random.default_rng(seed).integers(1, 60000, (H, W)).astype(np.uint16)
    tifffile.imwrite(str(path), v, extratags=[(700, "B", 0, f"<x:xmpmeta>{how.format(band)}</x:xmpmeta>".encode(), True)])
    return str(path)


@pytest.mark.parametrize("how", ["<Camera:BandName>{}</Camera:BandName>", '<rdf:Description drone-dji:BandName="{}"',
                                 "<Camera:BandName>\n <rdf:Seq>\n  <rdf:li>{}</rdf:li>\n </rdf:Seq>\n</Camera:BandName>"],
                         ids=["an element", "an attribute", "a list"])
def test_the_band_a_camera_wrote_into_its_photo(tmp_path, how):
    assert VL.camera_band(camera(tmp_path / "a.tif", "Red edge-705", 1, how)) == "Red edge-705"
    (tmp_path / "b.jpg").write_bytes(b"\xff\xd8\xff\xe1BandName>Red<\xff\xd9")
    (tmp_path / "c.cogref").write_text('{"url": "https://example.com/BandName>Red<.tif"}')
    assert [VL.camera_band(str(tmp_path / n)) for n in ("b.jpg", "c.cogref", "none.tif")] == [None] * 3
    assert VL.camera_band(noise(tmp_path / "d.tif")[0]) is None


def test_the_bands_of_a_drones_camera_are_called_by_their_names(screen, tmp_path, windows):  # noqa: F811
    """IMG_0113_1 is its green one: natural colours are found, though the names of the files tell nothing."""
    bands = ("Green", "Red", "NIR", "Red edge", "Blue-444", "Green-531", "Red-650", "Red edge-705", "Red edge-740")
    main, *files = [camera(tmp_path / f"IMG_0113_{i}_radiance.tif", b, i) for i, b in enumerate(bands, 1)]
    v, = screen.open(main)
    screen.L.add(main, files)
    screen.settled()
    said = [f"{i} {b}" for i, b in enumerate(bands, 1)]

    def look(dlg):
        assert lists(dlg) == ["2 Red", "1 Green", "5 Blue-444"]
        assert sorted(dlg.cb_r.itemText(i) for i in range(dlg.cb_r.count())) == said
        pick(dlg, "r", "3 NIR")
        return OK
    windows.then(look)
    screen.L.compose(v, main)
    windows.all_done()
    x = screen.L.layers(main)[0]
    assert screen.L.names(main)[VL.layer_key(x)] == "RGB: 3 NIR, 1 Green, 5 Blue-444"
    s = screen.L.values_of(v.layer_items[VL.layer_key(x)].base)
    for i, f in enumerate((files[1], main, files[3])):
        assert (s.arr[:, :, i] == tifffile.imread(f)).all()


def test_the_first_guess_is_the_image_when_no_name_tells_more(screen, tmp_path, windows):  # noqa: F811
    """Mosaics of several dates over a picture: its own three bands, not one band of each."""
    main = textured(tmp_path / "picture.tif")
    layers = [textured(tmp_path / f"{n}.tif", seed=i) for i, n in enumerate(("2014_10_02_plot", "2015_09_24_plot"))]
    v, = screen.open(main)
    screen.L.add(main, layers)
    screen.settled()
    windows.then(lambda dlg: OK if lists(dlg) == ["picture 1", "picture 2", "picture 3"] else pytest.fail(str(lists(dlg))))
    screen.L.compose(v, main)
    windows.all_done()
    x = screen.L.layers(main)[0]
    assert [c["band"] for c in x["rgb"]] == [0, 1, 2] and v.layer_items[VL.layer_key(x)].base.placement.how == "itself"
    a, b = screen.with_and_without(v)
    assert np.abs(a - b).mean() < 8                # (the picture itself, but for the 0.5 % at each end of the stretch)


def test_why_a_composite_is_not_drawn(screen, scene, windows, monkeypatch):  # noqa: F811
    v = scene.open()
    os.remove(scene.files[1])
    screen.L.reload(scene.main)
    screen.settled()
    before = json.dumps(screen.L.layers(scene.main))
    screen.L.compose(v, scene.main)
    assert screen.pump(20, lambda: screen.told)
    screen.settled()
    assert not windows.seen and len(screen.told) == 1 and "B03" in screen.told[0] and "not found" in screen.told[0]
    assert json.dumps(screen.L.layers(scene.main)) == before               # (and all is as it was)
    # another one in its place that cannot be read: told in the window, which goes on with what it has
    told = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a, **k: told.append(a[2]))

    def try_it(dlg):
        pick(dlg, "g", "B03")
        assert len(told) == 1 and "B03" in told[0] and lists(dlg) == ["B04", "B08", "B02"]
        return OK
    windows.then(try_it)
    screen.L.compose(v, scene.main, [("B04", scene.files[0], 0), ("B08", scene.files[3], 0), ("B02", scene.files[2], 0)])
    windows.all_done()
    assert scene.names()[0] == "RGB: B04, B08, B02"


def test_a_composite_lies_right_on_an_edited_image(screen, scene, windows):  # noqa: F811
    """The image is turned and cut by its .ax: the composite goes along, and it is one of the colours itself."""
    v = scene.open()
    windows.then(lambda dlg: OK)
    screen.L.compose(v, scene.main, [("B04", scene.files[0], 0), ("drone 2", scene.main, 1), ("B02", scene.files[2], 0)])
    windows.all_done()
    s = screen.L.values_of(scene.base())
    P = np.array([[150.2, 120.4], [300.9, 200.1]])
    want = [s.at(*p)[0].tolist() for p in P]
    screen.pt._write_json_safely(screen.pt._ax_path_for(scene.main), {"rotate": 90})
    screen.pt.invalidate_caches_for_file(scene.main)
    screen.pt.refresh_viewer(root_name=screen.pt.get_current_root_name())
    screen.loaded("drone.tif")
    scene.v = screen.viewers()["drone.tif"]
    b = scene.base()
    assert (b.placement.W, b.placement.H) == (H, W)
    from .. import view_alignment as VA
    Q = VA.raw_to_export(P, screen.pt._align_raw_info(scene.main)[0], W, H)
    s = screen.L.values_of(b)
    assert [s.at(*q)[0].tolist() for q in Q] == want


def test_the_menus_and_the_window_of_the_layers(screen, scene, windows):  # noqa: F811
    v, = screen.open(scene.main)
    menu = QtWidgets.QMenu()
    entry = lambda: next(a for a in (screen.L.fill_menu(menu, v), menu.actions())[1] if "RGB" in a.text())
    assert not entry().isEnabled()                 # (nothing to make one of)
    scene.v = v
    screen.L.add_and_tell(scene.main, scene.files)
    screen.settled()
    windows.then(lambda dlg: OK)
    entry().trigger()
    windows.all_done()
    x = scene.layer()
    assert "Red: B04" in screen.L.told(scene.main, x) and "Blue: B02" in screen.L.told(scene.main, x)
    # the Stretch window of one that is not on screen: it is put there first
    titles = []
    for key, text in ((scene.keys[0], "Stretch this layer…"), (VL.layer_key(x), "Bands and stretch…")):
        screen.L.select(scene.main, scene.keys[3])
        screen.settled()
        assert list(v.layer_items) == [scene.keys[3]]
        windows.then(lambda dlg: (titles.append(dlg.windowTitle()), CANCEL)[1])
        next(a for a in screen.L.menu_of(v, scene.main, key).actions() if a.text() == text).trigger()
        windows.all_done()
        assert "B04" in titles.pop() and list(v.layer_items) == [key]
    screen.L.open_window(v)
    w = screen.L.window
    line = w.tree.topLevelItem(0)
    assert line.text(w.NAME) == "RGB: B04, B03, B02" and line.text(w.PROJECTION) == "of its files" and "Green: B03" in line.toolTip(w.NAME)
    # the same one again takes the place of the first; it goes with "Remove"
    windows.then(lambda dlg: OK)
    screen.L.compose(v, scene.main)
    windows.all_done()
    assert [n for n in scene.names() if n.startswith("RGB")] == ["RGB: B04, B03, B02"] and scene.layer() is not x
    screen.L.remove(scene.main, [VL.layer_key(scene.layer())])
    screen.settled()
    assert not v.layer_items and len(screen.L.layers(scene.main)) == 4
    w.close()


# ---------------- near, moved, read ----------------
def test_near_it_is_read_finer_as_one_file_is(screen, tmp_path, windows, monkeypatch):  # noqa: F811
    """A small file that was read whole beside a large one that was not; read coarse, Inspect says about (~)."""
    monkeypatch.setattr(VL, "MAX_PIXELS", 10_000)
    main = textured(tmp_path / "mosaic.tif")
    small, t = noise(tmp_path / "thermal.tif", px=3 * PX, w=80, h=60, dtype=np.uint8, seed=4)
    one = tifffile.imread(main)[:180, :240].copy()
    one[..., 0] = np.repeat(np.repeat(t, 3, 0), 3, 1)
    one = write(tmp_path / "one.tif", one, X0, Y0, PX)
    v, = screen.open(main)
    screen.L.add(main, [small, one])
    screen.settled()
    windows.then(lambda dlg: OK)
    screen.L.compose(v, main, [("thermal", small, 0), ("2", main, 1), ("3", main, 2)])
    windows.all_done()
    key = VL.layer_key(screen.L.layers(main)[0])
    fixed = {"mode": "absolute", "lo": [0.0] * 3, "hi": [255.0] * 3}
    for k in (key, VL.norm(one)):
        screen.L.set_look(main, k, stretch=dict(fixed))
        screen.L.set_opacity(main, k, 1.0)
    item, about = v.layer_items[key], lambda: screen.L.values_of(v.layer_items[key].base).at(100.5, 90.5)[1]
    assert item.base.fine > 3 and not about()
    v.fit_to_window()
    zoom_in(v, 8.0)
    v.centerOn(v._image.sceneTransform().map(QtCore.QPointF(120.0, 90.0)))
    seen = []
    for k in (key, VL.norm(one)):
        screen.L.select(main, k)
        screen.settled()
        screen.pump(0.5)
        screen.settled()
        assert v.layer_items[k].part is not None, "never read finer"
        seen.append(screen.picture(v))
    assert np.abs(seen[0] - seen[1]).max() <= 1 and seen[0].std() > 15


@pytest.mark.parametrize("others", ["frame", "mosaic"])
def test_a_raw_frame_is_one_of_the_colours_and_is_moved_by_hand(screen, dsm_scene, windows, others):  # noqa: F811
    """On the DSM. The composite goes along with the frame, at once and when it is read again; near, the mosaic beside
    it is read finer."""
    main, frame = dsm_scene.ortho, dsm_scene.frame
    v, = screen.open(main)
    LD.CF.set_dsm_hint(None)
    screen.add(main, frame)
    windows.then(lambda dlg: OK)
    with_ = (frame, frame) if others == "frame" else (main, main)
    screen.L.compose(v, main, [("frame 1", frame, 0), ("2", with_[0], 1), ("3", with_[1], 2)])
    windows.all_done()
    key = VL.layer_key(screen.L.layers(main)[0])
    values, covers = lambda k: screen.L.values_of(v.layer_items[k].base), lambda k: v.layer_items[k].base.covers
    own = {"M": [[1.0, 0.0, 60.0], [0.0, 1.0, -40.0]], "nudge": True, "by": "hand"}
    before = QtCore.QRectF(covers(key))
    screen.L.set_align(main, VL.norm(frame), own)
    screen.settled()
    moved = QtCore.QRectF(covers(key))
    assert abs(moved.left() - before.left()) > 20 and abs(moved.top() - before.top()) > 20
    screen.L.reload(main)
    screen.settled()
    assert covers(key) == moved
    screen.L.select(main, VL.norm(frame))
    screen.settled()
    assert np.allclose([getattr(covers(VL.norm(frame)), n)() for n in ("left", "top", "right", "bottom")],
                       [getattr(moved, n)() for n in ("left", "top", "right", "bottom")], atol=1.5)
    # its values: those the frame had 60 pixels to the right and 40 up
    alone = values(VL.norm(frame))
    screen.L.select(main, key)
    screen.settled()
    s, n = values(key), 0
    for x, y in np.random.default_rng(0).uniform((moved.left(), moved.top()), (moved.right(), moved.bottom()), (300, 2)):
        a, b = s.at(x, y), alone.at(x + 60, y - 40)
        if a is not None and b is not None and a[0][3] and b[0][3]:
            n += 1
            assert a[0][0] == b[0][0], (x, y)
    assert n > 50
    # those are the colours of its picture; Inspect tells the values of its file, that is after a click only
    nothing, got, off = {"names": [], "values": [], "pixel": (0, 0)}, [], []
    v.pixel_clicked.connect(lambda _p, payload: got.append(payload["layers"]))
    for dx, dy in ((0, 0), (30, 10), (-20, 25), (15, -30), (-35, -5)):
        x, y = moved.center().x() + dx, moved.center().y() + dy
        at = v.layer_items[key].sceneTransform().map(QtCore.QPointF(x, y))
        assert screen.L.inspected(v, at, nothing, True)["layers"] == []
        got.clear()
        screen.L.inspected(v, at, nothing, False)
        assert screen.pump(20, lambda: got)
        (_name, bands, told, exact), = got[-1]
        assert bands == ["frame 1", "2", "3"] and exact is True
        off.append(abs(told[0] - float(dsm_scene.B[int(y) - 40, int(x) + 60, 0])))
    assert np.median(off) < 12, off


def test_two_bands_of_one_file_are_not_read_at_the_same_time(screen, tmp_path, windows, monkeypatch):  # noqa: F811
    """(each would decode the tiles they share); those of two files are."""
    main = textured(tmp_path / "main.tif")
    cube = [write(tmp_path / f"cube{i}.tif", np.random.default_rng(i).integers(1, 9000, (H, W, 6)).astype(np.uint16), X0, Y0, PX,
                  photometric="minisblack", planarconfig="contig") for i in range(2)]
    v, = screen.open(main)
    screen.L.store().put(main, [VL.new_layer(f, main, visible=False) for f in cube])
    now, most, real = [], [], VL._read_file

    def read(path, *a, **k):
        now.append(path)
        most.append(list(now))
        time.sleep(0.15)
        try:
            return real(path, *a, **k)
        finally:
            now.remove(path)
    monkeypatch.setattr(VL, "_read_file", read)
    windows.then(lambda dlg: OK)
    screen.L.compose(v, main, [("a", cube[0], 5), ("b", cube[0], 1), ("c", cube[1], 3)])
    windows.all_done()
    assert len(most) == 3 and max(len(m) for m in most) == 2 and all(len(set(m)) == len(m) for m in most)


# ---------------- what is left when the user goes on ----------------
@pytest.fixture
def two(screen, tmp_path):  # noqa: F811
    """Two images of one root, each with bands over it, in a project."""
    class Two:
        a, b = textured(tmp_path / "a.tif"), textured(tmp_path / "b.tif", seed=3)
        bands = {p: [noise(tmp_path / f"{n}_B0{i}.tif", seed=i + s)[0] for i in (4, 3, 2)] for p, n, s in ((a, "S", 0), (b, "T", 9))}
        written = tmp_path / "project" / VL.FILE_NAME

        def open(self, batch=2):
            screen.open(self.a, self.b, batch=batch)
            (tmp_path / "project").mkdir()
            screen.pt.project_folder = str(tmp_path / "project")
            for p in (self.a, self.b):
                screen.L.add(p, self.bands[p])
            screen.settled()
            screen.L.flush()
            return screen.viewers()["a.tif"]

        def lists(self):
            """What the file of the project holds."""
            return json.loads(self.written.read_text(encoding="utf-8"))["images"]
    return Two()


def slowly(monkeypatch, sec):
    real = VL._read_file
    monkeypatch.setattr(VL, "_read_file", lambda *a, **k: time.sleep(sec) or real(*a, **k))


def test_cancel_when_another_list_was_written_meanwhile(screen, two, windows, monkeypatch):  # noqa: F811
    v = two.open()
    before, there = json.dumps(screen.L.layers(two.a)), VL.norm(two.bands[two.b][1])
    slowly(monkeypatch, 0.3)
    windows.then(lambda dlg: CANCEL)
    screen.L.compose(v, two.a)
    screen.L.select(two.b, there)                  # (written at once)
    windows.all_done()
    screen.L.flush()
    assert json.dumps(screen.L.layers(two.a)) == before == json.dumps(two.lists()[two.a])
    assert [x["visible"] for x in screen.L.layers(two.b)] == [False, True, False]
    # and OK: what is chosen is kept
    windows.then(lambda dlg: screen.L.select(two.b, None) or dlg.mode_sigma.setChecked(True) or OK)
    screen.L.compose(v, two.a)
    windows.all_done()
    screen.L.flush()
    assert two.lists()[two.a][0]["stretch"]["auto"]["mode"] == "stddev"


@pytest.mark.parametrize("how", ["next root", "closed", "another layer", "another composite", "the viewer made anew"])
def test_one_that_was_not_answered_for_leaves_nothing(screen, two, windows, monkeypatch, how):  # noqa: F811
    """The user goes on while a composite is read: no window comes over what is there then, and the list is as before."""
    v, go, real = two.open(batch=1 if how == "next root" else 2), threading.Event(), VL._read_file
    before = json.dumps(screen.L.layers(two.a))
    monkeypatch.setattr(VL, "_read_file", lambda *a, **k: (go.wait(30), real(*a, **k))[1])
    screen.L.compose(v, two.a)
    screen.pump(0.1)
    L, keys = screen.L, list(map(VL.norm, two.bands[two.a]))
    if how == "next root":
        screen.pt.next_group()
        go.set()
        screen.loaded("b.tif")
    elif how == "closed":
        L.close()
    elif how == "another layer":
        L.select(two.a, keys[2])
        before = json.dumps([dict(x, visible=x["path"] == two.bands[two.a][2]) for x in json.loads(before)])
    elif how == "another composite":
        windows.then(lambda dlg: CANCEL if lists(dlg) == ["B02", "B02", "B04"] else pytest.fail(str(lists(dlg))))
        L.compose(v, two.a, [(n, two.bands[two.a][i], 0) for n, i in (("B02", 2), ("B02", 2), ("B04", 0))])
        go.set()
        windows.all_done()
    else:
        screen.pt.refresh_viewer()
        go.set()
        screen.loaded("a.tif", "b.tif")
    go.set()
    screen.pump(0.8)
    screen.settled()
    L.flush()
    assert len(windows.seen) == (how == "another composite") and L._waiting is None
    assert json.dumps(L.layers(two.a)) == before == json.dumps(two.lists()[two.a])


def test_the_window_that_opens_is_that_of_the_composite(screen, two, windows, monkeypatch):  # noqa: F811
    """... also when the image itself, or another layer, was made the active one while it was read; and of the viewer
    it was asked from, when the image is in two."""
    v = two.open()
    slowly(monkeypatch, 0.4)
    windows.then(lambda dlg: OK if dlg.windowTitle() == "Stretch the layer RGB: B04, B03, B02" else pytest.fail(dlg.windowTitle()))
    screen.L.compose(v, two.a)
    screen.pump(0.1)
    screen.L.select(two.a, None, along=True)       # (Ctrl: the others stay on screen)
    windows.all_done()
    assert "rgb" in screen.L.layers(two.a)[0] and screen.L.layers(two.a)[0]["visible"]


def test_an_old_alignment_of_a_band_does_not_come_back(screen, scene, windows):  # noqa: F811
    v = scene.open()
    windows.then(lambda dlg: OK)
    screen.L.compose(v, scene.main)
    windows.all_done()
    key, red = scene.keys[0], lambda: scene.layer()["rgb"][0]
    screen.L.set_align(scene.main, key, {"M": [[0.25, 0.0, -20.0], [0.0, 0.25, -7.0]], "by": "hand"})
    screen.L.remove(scene.main, [key])
    assert red()["align"]["M"][0][2] == -20.0
    screen.L.add(scene.main, [scene.files[0]])     # (added again, without one)
    screen.L.remove(scene.main, [key])
    screen.settled()
    assert "align" not in red()


def test_the_other_images_are_those_of_the_project(screen, two, windows):  # noqa: F811
    """Not one that was taken off it; but one whose list still has the place it had before the project was moved."""
    two.open()
    L, away = screen.L, os.path.dirname(two.a) + "/gone/c.tif"
    assert L.others(two.a) == [two.b]
    L.store().put(two.bands[two.a][0], [VL.new_layer(two.b, two.a)])     # (a file that is no image of the project)
    L.store().put(away, [VL.new_layer(two.b, away)])
    assert L.others(two.a) == [two.b, away] and L.others(two.b) == [two.a, away]


# ---------------- its window ----------------
def composite_of(scene, screen, windows):  # noqa: F811
    scene.open()
    windows.then(lambda dlg: OK)
    screen.L.compose(scene.v, scene.main)
    windows.all_done()
    return scene.layer()


@pytest.mark.parametrize("kind", ["gone", "a web page"])
def test_a_band_that_cannot_be_read_is_told_and_changes_nothing(screen, scene, windows, monkeypatch, kind):  # noqa: F811
    x, told = composite_of(scene, screen, windows), []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a, **k: told.append(a[2]))
    bad = os.path.join(os.path.dirname(scene.main), "T20MRB_20261227_B12.tif")
    if kind != "gone":
        open(bad, "w").write("<html>403 Forbidden</html>")
    screen.L.store().layers(scene.main).append(VL.new_layer(bad, scene.main, visible=False))

    def change(dlg):
        assert screen.pump(5, lambda: dlg.cb_r.findText("B12") >= 0)
        for i, colour in enumerate("rgb"):
            pick(dlg, colour, "B12")
            screen.pump(0.2)
            assert lists(dlg) == ["B04", "B03", "B02"] and len(told) == i + 1 and told[-1].startswith("B12: ")
        pick(dlg, "g", "B08")                      # (and one that can)
        return OK
    windows.then(change)
    windows.stretch(scene.v)
    assert [c["name"] for c in x["rgb"]] == ["B04", "B08", "B02"] and scene.shown() == ["RGB: B04, B08, B02"]


@pytest.mark.parametrize("how", ["Reset", "single band", "single band and back"])
def test_the_bands_picked_stay_whatever_is_pressed_then(screen, scene, windows, how):  # noqa: F811
    x = composite_of(scene, screen, windows)

    def change(dlg):
        assert dlg.cb_disp_mode.findData("auto") < 0 and dlg.cb_disp_mode.currentData() == "rgb"       # (it has no other bands)
        pick(dlg, "r", "B08")
        if how == "Reset":
            dlg._btn_reset_img.click()
            return OK
        dlg.cb_disp_mode.setCurrentIndex(dlg.cb_disp_mode.findData("single"))
        assert [dlg.cb_band.itemText(i) for i in range(dlg.cb_band.count())] == ["B08", "B03", "B02"]
        assert dlg.lb_range.text().startswith("B08 range: ")
        screen.pump(0.3)
        screen.settled()
        a = screen.picture(scene.v)[250:350, 400:500]
        assert (a[..., 0] == a[..., 1]).all() and scene.base().bands == [0]
        if how.endswith("back"):
            rgb_mode(dlg)
        return OK
    windows.then(change)
    windows.stretch(scene.v)
    assert [c["name"] for c in x["rgb"]] == ["B08", "B03", "B02"] and scene.shown() == ["RGB: B08, B03, B02"]
    assert x.get("bands") == ([0] if how == "single band" else None) and (how != "Reset" or "stretch" not in x)


def test_bands_that_have_no_place_in_common(screen, scene, windows):  # noqa: F811
    """Two plots over one image: from the bands of one to those of the other, a colour at a time. While they have no
    place in common the window says so; OK then leaves what was, and tells why."""
    far = [noise(os.path.join(os.path.dirname(scene.main), f"plot_{n}.tif"), 262.0, 200.0, px=1.0, w=35, h=30, seed=i)[0]
           for i, n in enumerate(("red", "green", "blue"))]
    x = composite_of(scene, screen, windows)
    screen.L.store().layers(scene.main).extend(VL.new_layer(f, scene.main, visible=False) for f in far)

    def all_of_them(dlg):
        assert screen.pump(20, lambda: dlg.cb_r.findText("blue") >= 0)
        for i, (colour, name) in enumerate(zip("rgb", ("red", "green", "blue"))):
            pick(dlg, colour, name)
            assert screen.pump(20, lambda: scene.layer()["rgb"][i]["name"] == name), name
            screen.settled()
            assert screen.pump(20, lambda: hint(dlg).startswith("NOT DRAWN: there is no place here") == (name != "blue")), name
            assert dlg.sp_max_ch[i].value() > 1000                             # (its own values all the same)
        return OK

    def not_drawn(colour, name):
        def answer(dlg):
            screen.settled()
            pick(dlg, colour, name)
            assert screen.pump(20, lambda: hint(dlg).startswith("NOT DRAWN"))
            screen.settled()
            return OK
        return answer
    hint = lambda dlg: dlg._bands_hint.text()
    windows.then(all_of_them)
    windows.stretch(scene.v)
    assert scene.shown() == ["RGB: red, green, blue"] and not screen.told
    was = json.dumps(x)
    windows.then(not_drawn("r", "B04"))
    windows.stretch(scene.v)
    assert json.dumps(scene.layer()) == was and scene.shown() == ["RGB: red, green, blue"]
    assert screen.told == ["RGB: B04, green, blue cannot be shown: there is no place here where its three bands have data."]
    # one that was never there does not stay either
    windows.then(not_drawn("r", "red"))
    screen.L.compose(scene.v, scene.main, [(n, f, 0) for n, f in zip(NAMES, scene.files[:3])])
    windows.all_done()
    assert [n for n in scene.names() if n.startswith("RGB")] == ["RGB: red, green, blue"] and len(screen.told) == 2


@pytest.mark.parametrize("ax", [{"band_expression": "(b1-b3)/(b1+b3)"}, {"band_expression": "b9/b1"}])
@pytest.mark.parametrize("kind", ["photo", "four bands"])
def test_the_images_own_bands_beside_a_computed_one(screen, tmp_path, windows, kind, ax):  # noqa: F811
    """Red stays red, the fourth band the fourth; a computed one is in no file, and that is said."""
    a = np.dstack([np.random.default_rng(i).integers(0, 9, (H, W)) + 60 * i for i in range(3 if kind == "photo" else 4)]).astype(np.uint8)
    main = write(tmp_path / "main.tif", a, X0, Y0, PX) if a.shape[2] == 4 else str(tmp_path / "main.png")
    if a.shape[2] == 3:
        import cv2
        cv2.imwrite(main, a[..., ::-1])            # (in the file: red, green, blue)
    others = [noise(tmp_path / f"S_B0{i}.tif", seed=i)[0] for i in (8, 4)]
    screen.open(main)
    (tmp_path / "project").mkdir()
    screen.pt.project_folder = str(tmp_path / "project")
    screen.pt._write_json_safely(screen.pt._ax_path_for(main), ax)
    screen.pt.invalidate_caches_for_file(main)
    screen.pt.refresh_viewer(root_name=screen.pt.get_current_root_name())
    screen.loaded(os.path.basename(main))
    v = screen.viewers()[os.path.basename(main)]
    screen.L.add(main, others)
    screen.L.select(main, None)
    screen.settled()
    img, n = v.image_data.image, a.shape[2]
    computed = "b3" in ax["band_expression"]
    assert (1 if img.ndim == 2 else img.shape[2]) == n + computed
    for i in range(n + computed):
        def first(dlg):
            rgb_mode(dlg)
            dlg.cb_r.setCurrentIndex(dlg.cb_r.findData(i))
            pick(dlg, "g", "B08")
            return CANCEL
        windows.then(first, lambda dlg: CANCEL)
        seen, real = [], VL.new_composite
        screen.told.clear()
        with pytest.MonkeyPatch.context() as m:
            m.setattr(VL, "new_composite", lambda rgb, *k: seen.append(rgb[0]) or real(rgb, *k))
            windows.stretch(v)
        (_name, path, band), = seen
        assert path == main and (np.median(a[..., band]) == np.median(img[..., i]) if i < n else band == 0), (i, band)
        assert len(screen.told) == (i >= n) and all(t.startswith("Computed by CanoPie, not in the file: (b1-b3)/(b1+b3)") for t in screen.told)


@pytest.mark.parametrize("mode", ["P", "LA", "L", "RGBA", "CMYK"])
def test_a_picture_has_the_bands_it_is_read_with(tmp_path, mode):
    """A palette is read as its colours, and so are gray with alpha and the inks of a printed photo."""
    from PIL import Image
    from .. import canopy_finder as CF
    im = Image.fromarray(np.random.default_rng(1).integers(0, 255, (40, 50, 4)).astype(np.uint8))
    f = str(tmp_path / ("a.jpg" if mode == "CMYK" else "a.png"))
    (im.convert("RGB").quantize(8) if mode == "P" else im.convert(mode)).save(f)
    assert CF.file_band_count(f) == CF._decode(f).shape[2]


def test_an_error_nobody_expected_is_told(screen, scene, windows, monkeypatch):  # noqa: F811
    """(It met a second one, and the list said "reading…" for good.)"""
    v, real = scene.open(), LD.ViewerLayers._put
    before = json.dumps(screen.L.layers(scene.main))
    monkeypatch.setattr(LD.ViewerLayers, "_put", lambda self, viewer, job, *a: 1 // 0 if job.parts else real(self, viewer, job, *a))
    screen.L.compose(v, scene.main)
    assert screen.pump(20, lambda: screen.told)
    screen.settled()                               # (what was on screen before is drawn again)
    assert not windows.seen and len(screen.told) == 1 and "it could not be drawn (" in screen.told[0]
    assert json.dumps(screen.L.layers(scene.main)) == before and not screen.L._jobs


def test_the_same_image_in_two_viewers(screen, tmp_path, windows):  # noqa: F811
    """One folder opened as the first and as the second: the window comes also when the other viewer has its picture first."""
    main, pt = textured(tmp_path / "main.tif"), screen.pt
    screen.open(main)
    pt.mode, pt.root_offset, pt.thermal_rgb_root_names = "dual_folder", 0, list(pt.multispectral_root_names)
    pt.thermal_rgb_image_data_groups = {r: list(fps) for r, fps in pt.multispectral_image_data_groups.items()}
    pt.map_matching_roots()
    pt.refresh_viewer()
    assert screen.pump(20, lambda: not pt._load_busy and len(pt.viewer_widgets) == 2)
    screen.L.add_and_tell(main, [noise(tmp_path / f"S_B0{i}.tif", seed=i)[0] for i in (4, 3, 2)])
    screen.settled()
    before = json.dumps(screen.L.layers(main))
    for row in list(pt.viewer_widgets):
        windows.then(lambda dlg: CANCEL)
        screen.L.compose(row["viewer"], main)
        windows.all_done()
        assert json.dumps(screen.L.layers(main)) == before


def test_a_file_whose_header_does_not_come_holds_nothing_up(screen, scene, windows, monkeypatch):  # noqa: F811
    x, slow, real = composite_of(scene, screen, windows), noise(scene.main.replace("drone", "X_1"), seed=20)[0], LD.CF.file_band_count
    screen.L.store().layers(scene.main).append(VL.new_layer(slow, scene.main, visible=False))
    go = threading.Event()
    monkeypatch.setattr(LD.CF, "file_band_count", lambda p: (go.wait(20) if os.path.basename(p) == "X_1.tif" else 0, real(p))[1])

    def use(dlg):
        try:
            for i in range(3):                     # (asked for again each time)
                dlg.cb_disp_mode.setCurrentIndex(dlg.cb_disp_mode.findData("single"))
                rgb_mode(dlg)
                was = scene.base()
                screen.L.set_look(scene.main, VL.layer_key(x), stretch={"mode": "absolute", "lo": [10.0 + i] * 3, "hi": [900.0 + i] * 3})
                assert screen.pump(3, lambda: scene.base() is not was), "the drawing waits for the header"
        finally:
            go.set()
        assert screen.pump(5, lambda: dlg.cb_r.findText("X_1") >= 0)
        return OK
    windows.then(use)
    windows.stretch(scene.v)


def test_a_band_picked_before_its_file_was_read_gets_its_name(screen, scene, windows, monkeypatch):  # noqa: F811
    """The list has only the first band of such a file, called as the file is."""
    v, go, real = scene.open(), threading.Event(), LD.ViewerLayers._look_at_bands
    screen.L.add(scene.main, [scene.stack])
    screen.settled()
    screen.L.select(scene.main, None)              # (the image alone, and its window)
    screen.settled()
    monkeypatch.setattr(LD.ViewerLayers, "_look_at_bands", lambda self, *a: (go.wait(30), real(self, *a))[1])
    windows.then(lambda dlg: (rgb_mode(dlg), pick(dlg, "g", "stack"))[0], lambda dlg: OK)
    windows.stretch(v)
    x = scene.layer()
    assert [c["name"] for c in x["rgb"]][1] == "stack" and x["rgb"][1]["band"] == 0
    x["stretch"] = {VL.look_key([1]): {"mode": "stddev", "k": 2.0}}                      # (of the green one alone)
    go.set()
    windows.then(lambda dlg: OK if screen.pump(10, lambda: lists(dlg)[1] == "stack 1") else CANCEL)
    windows.stretch(v)
    assert scene.names()[0] == "RGB: " + ", ".join(lists(windows.seen[-1])) and x["rgb"][1]["name"] == "stack 1"
    assert x["stretch"][VL.look_key([1])] == {"mode": "stddev", "k": 2.0}
    # and keeps it when the project is opened again, and its window closed before the file was read, or it is gone
    called = [c["name"] for c in x["rgb"]]
    screen.L._bands_of.clear()
    monkeypatch.setattr(LD.ViewerLayers, "_look_at_bands", lambda self, *a: None)
    windows.then(lambda dlg: OK)
    windows.stretch(v)
    assert lists(windows.seen[-1]) == called == [c["name"] for c in scene.layer()["rgb"]]


def test_what_fails_leaves_no_timer_behind(qapp):
    """The windows wait for a file that cannot be read: the timer of that waiting ends with it. (One that went on was
    cleared away by another thread, now and then, and that crashed the program.)"""
    def fails():
        time.sleep(0.15)
        raise VL.LayerError("not read")
    timers = lambda: [o for o in gc.get_objects() if type(o) is QtCore.QTimer and not sip.isdeleted(o) and o.isActive()]
    gc.collect()
    before = len(timers())
    try:
        LD.ViewerLayers.wait_for(fails)
    except VL.LayerError as e:
        assert str(e) == "not read" and len(timers()) == before
    else:
        pytest.fail("the error was lost")
