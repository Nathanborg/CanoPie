"""Where a GeoTIFF says it is (raster_reader.geo_transform, shapefile_io.geotiff_crs): rotated ones, whose place is a
matrix; those whose coordinates are of the middle of a pixel; and coordinate systems the file has no EPSG code for.

Read only from a pixel size and a tiepoint before, a rotated image had no place at all: its polygons went into a
shapefile in pixels, and nothing could be laid over it."""
import json
import math
import os

import numpy as np
import pytest
import tifffile

from .. import canopy_finder as CF
from .. import canopy_finder_meta as META
from .. import layer_values as LV
from .. import viewer_layers as VL
from ..raster_reader import probe
from ..shapefile_io import crs_name, epsg_from_geotiff, get_geotiff_transform, json_polygons_to_features
from .test_layer_values import H, RING, W, check, exported, noise, project
from .test_viewer_layers_screen import screen  # noqa: F401 (a fixture)

pytestmark = [pytest.mark.io]

UTM17 = 32617
X0, Y0 = 626516.0, 1012341.0
#: 77 degrees from north up, pixels of 6 mm: a Phase One frame aligned on a mosaic
S, A = 0.006, math.radians(-76.7)
TURNED = (S * math.cos(A), S * math.sin(A), S * math.sin(A), -S * math.cos(A))          # a, b, d, e

MOLLWEIDE = ('PROJCS["unknown",GEOGCS["GCS_unknown",DATUM["D_Unknown_based_on_WGS84_ellipsoid",'
             'SPHEROID["WGS_1984",6378137.0,298.257223563]],PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]],'
             'PROJECTION["Mollweide"],PARAMETER["False_Easting",0.0],PARAMETER["False_Northing",0.0],'
             'PARAMETER["Central_Meridian",0.0],UNIT["Meter",1.0]]')


def scale(px, py=None, at=(0.0, 0.0), x=X0, y=Y0):
    return [(33550, "d", 3, (px, py or px, 0.0), True), (33922, "d", 6, (at[0], at[1], 0.0, x, y, 0.0), True)]


def matrix(a, b, d, e, x=X0, y=Y0):
    return [(34264, "d", 16, (a, b, 0.0, x, d, e, 0.0, y, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0), True)]


#: the GeoKeys of the MODIS files of the Planetary Computer: a sinusoidal projection told by its numbers, without a name
R = 6371007.181
MODIS = dict(k1024=1, k1025=1, k1026="unnamed", k2048=32767, k2050=32767, k2054=9102, k2056=32767, k2057=R, k2058=R,
             k2049="GCS Name = unnamed ellipse|Datum = unknown|Ellipsoid = unnamed|Primem = Greenwich|", k2061=0.0,
             k3072=32767, k3074=32767, k3075=24, k3076=9001, k3082=0.0, k3083=0.0, k3088=0.0)


def keys(**numbers):
    """The GeoKeys (k3072=32617, k1026="a text", k2057=6371007.181)."""
    entries, texts, decimals = [], "", []
    for k, v in sorted((int(k[1:]), v) for k, v in numbers.items()):
        if isinstance(v, str):
            entries += [k, 34737, len(v) + 1, len(texts)]
            texts += v + "|"
        elif isinstance(v, float):
            entries += [k, 34736, 1, len(decimals)]
            decimals.append(v)
        else:
            entries += [k, 0, 1, v]
    d = [1, 1, 0, len(numbers)] + entries
    return ([(34735, "H", len(d), tuple(d), True)] + ([(34737, "s", 0, texts, True)] if texts else [])
            + ([(34736, "d", len(decimals), tuple(decimals), True)] if decimals else []))


def write(path, tags, arr=None):
    arr = np.zeros((40, 60, 1), np.uint8) if arr is None else arr
    if arr.shape[2] == 1:
        tifffile.imwrite(str(path), arr[:, :, 0], extratags=tags, photometric="minisblack")
    else:
        tifffile.imwrite(str(path), arr, extratags=tags, planarconfig="contig",
                         photometric="rgb" if arr.shape[2] == 3 else "minisblack")
    return str(path)


# ---------------- where it lies ----------------
@pytest.mark.parametrize("tags, at", [
    (scale(0.5), {(0, 0): (X0, Y0), (10, 20): (X0 + 5, Y0 - 10)}),
    (scale(0.5, 0.25, at=(10, 20)), {(10, 20): (X0, Y0), (0, 0): (X0 - 5, Y0 + 5)}),
    (matrix(*TURNED), {(0, 0): (X0, Y0), (100, 0): (X0 + 100 * TURNED[0], Y0 + 100 * TURNED[2]),
                       (0, 100): (X0 + 100 * TURNED[1], Y0 + 100 * TURNED[3])}),
    # the coordinates are those of the middle of the first pixel
    (scale(0.5) + keys(k1025=2, k3072=UTM17), {(0.5, 0.5): (X0, Y0), (0, 0): (X0 - 0.25, Y0 + 0.25)}),
    (matrix(*TURNED) + keys(k1025=2, k3072=UTM17), {(0.5, 0.5): (X0, Y0)}),
    (scale(0.5) + keys(k1025=1, k3072=UTM17), {(0, 0): (X0, Y0)}),
    # a pixel size of nothing beside a matrix
    (scale(0.0) + matrix(*TURNED), {(0, 0): (X0, Y0)}),
    (matrix(math.nan, 0.0, 0.0, math.nan), None),
    ([], None)])
def test_where_a_geotiff_lies(tmp_path, tags, at):
    fp = write(tmp_path / "a.tif", tags)
    t = get_geotiff_transform(fp)[0]
    if at is None:
        assert t is None and CF.georef(fp) is None and probe(fp).transform is None
        return
    assert probe(fp).transform == t
    for px, world in at.items():
        assert CF.georef(fp).px_to_world([px])[0] == pytest.approx(world, abs=1e-7)


@pytest.mark.parametrize("tags, code, name", [
    (keys(k3072=UTM17, k2048=4326), UTM17, "WGS 84 / UTM zone 17N (EPSG:32617)"),
    (keys(k1024=2, k2048=4326), 4326, "WGS 84 (EPSG:4326)"),
    # without a code: as GDAL and as ArcGIS name them
    (keys(k1024=1, k3072=32767, k1026="WGS 84 / UTM zone 17N"), UTM17, None),
    (keys(k1024=1, k3072=32767, k1026="PCS Name = SIRGAS_2000_UTM_Zone_21S", k2048=4674), 31981, None),
    (keys(k1024=2, k2048=32767, k2049="GCS Name = SIRGAS 2000|Ellipsoid = GRS 1980|Primem = Greenwich|"), 4674, None),
    (keys(k1024=32767, k2048=32767, k1026="unknown", k3073="ESRI PE String = " + MOLLWEIDE), None,
     "a projection of its own, without a name"),
    (keys(k1024=1, k3072=32767, k1026="South_America_Albers_Equal_Area_Conic", k2048=4618), None,
     "South_America_Albers_Equal_Area_Conic"),
    (keys(**MODIS), None, "a projection of its own, without a name"),
    # projected, and what it is is not known: its degrees are not given for it, nor is the name of them
    (keys(**dict(MODIS, k3075=11)), None, ""),
    (keys(k1024=1, k3072=32767, k1026="WGS 84", k2048=4326), None, ""),
    (keys(k1024=1, k2048=4326), None, ""),
    (keys(k1024=1, k3072=32767, k1026="my own grid"), None, "")])
def test_what_coordinate_system_a_geotiff_names(tmp_path, tags, code, name):
    fp = write(tmp_path / "a.tif", scale(0.5) + tags)
    g = CF.georef(fp)
    assert (epsg_from_geotiff(fp), probe(fp).epsg, g.epsg) == (code,) * 3
    assert bool(get_geotiff_transform(fp)[1]) == (name != "") == (g.crs is not None)
    if name is not None:
        assert crs_name(g.crs) == name


def test_it_is_read_as_gdal_reads_it(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    for i, tags in enumerate((scale(0.5, 0.25, at=(10, 20)), matrix(*TURNED), scale(0.5) + keys(k1025=2, k3072=UTM17),
                              matrix(*TURNED) + keys(k1025=2, k3072=UTM17))):
        fp = write(tmp_path / f"{i}.tif", tags)
        with rasterio.open(fp) as d:
            assert get_geotiff_transform(fp)[0] == pytest.approx(d.transform.to_gdal(), abs=1e-9), i


# ---------------- what is made of it ----------------
def outline(fp, points, wh):
    return {"points": points, "name": "crown", "root": "r", "type": "polygon", "coord_space": "image",
            "image_ref_size": {"w": wh[0], "h": wh[1]}}


def test_polygons_of_a_rotated_image_go_to_the_shapefile_in_their_place(tmp_path):
    fp = write(tmp_path / "turned.tif", matrix(*TURNED) + keys(k3072=UTM17))
    pts = [(10, 10), (50, 10), (50, 30), (10, 30)]
    feats = json_polygons_to_features({"crown": {fp: outline(fp, pts, (60, 40))}}, str(tmp_path))[0]
    ring = np.array(feats[0]["geometry"], float).reshape(-1, 2)[:4]
    want = CF.georef(fp).px_to_world(pts)
    assert np.allclose(sorted(map(tuple, ring)), sorted(map(tuple, want)), atol=1e-6)
    assert "UTM" in feats[0]["crs_wkt"]


def test_a_projected_image_without_a_known_system_is_not_said_to_be_in_degrees(tmp_path):
    fp = write(tmp_path / "own.tif", scale(0.5) + keys(k1024=1, k3072=32767, k1026="my own grid", k2048=4326))
    feats = json_polygons_to_features({"crown": {fp: outline(fp, [(1, 1), (9, 1), (9, 9)], (60, 40))}}, str(tmp_path))[0]
    assert not feats[0]["crs_wkt"]


def test_a_rotated_layer_is_measured_and_placed(screen, tmp_path):
    """Over an image that has north up, and under one."""
    own, turned = noise(H, W, 3, np.uint8, 0), noise(900, 1100, 4, np.uint16, 1)
    step = 0.004
    a = math.radians(33.0)
    r = (step * math.cos(a), step * math.sin(a), step * math.sin(a), -step * math.cos(a))
    main = write(tmp_path / "main.tif", scale(0.01) + keys(k3072=UTM17), own)
    layer = write(tmp_path / "turned.tif", matrix(*r, x=X0 - 1.0, y=Y0 + 0.4) + keys(k3072=UTM17), turned)
    project(screen, tmp_path, main, [layer])
    v, = screen.viewers().values()
    text = screen.L.said(main, screen.L.layers(main)[0])[0]
    assert v.layer_items and "4 mm pixels" in text.replace("0.4 cm", "4 mm"), text
    q = CF.map_px(CF.georef(main), CF.georef(layer), RING)
    assert (q > 0).all() and (q < (1100, 900)).all()                         # (the crown lies on it)
    _columns, rows = exported(screen)
    check([x for x in rows if not x["Layer"]], own, RING)
    mine = [x for x in rows if x["Layer"]]
    check(mine, turned, q)
    assert {x["Layer Placement"] for x in mine} == {"georeference"}


def test_a_layer_in_a_projection_without_a_code_is_measured(screen, tmp_path):
    """Mollweide by its definition, over UTM: before, it was taken as being in the image's own system."""
    from pyproj import Transformer
    own, far = noise(H, W, 3, np.uint8, 0), noise(500, 600, 2, np.float32, 1)
    main = write(tmp_path / "main.tif", scale(1.0) + keys(k3072=UTM17), own)
    x, y = Transformer.from_crs(UTM17, MOLLWEIDE, always_xy=True).transform(X0 + W / 2, Y0 - H / 2)
    layer = write(tmp_path / "far.tif", scale(1.0, x=x - 300.0, y=y + 250.0)
                  + keys(k1024=32767, k2048=32767, k3073="ESRI PE String = " + MOLLWEIDE), far)
    project(screen, tmp_path, main, [layer])
    q = CF.map_px(CF.georef(main), CF.georef(layer), RING)
    middle = CF.map_px(CF.georef(main), CF.georef(layer), [(W / 2, H / 2)])[0]
    assert middle == pytest.approx((300.0, 250.0), abs=1e-3)
    _columns, rows = exported(screen)
    check([r for r in rows if r["Layer"]], far, q)


def test_a_modis_tile_lies_where_it_is(tmp_path):
    """Over UTM, and under it. Before, its metres were taken for those of the image under it: 43,000 pixels away."""
    from pyproj import Transformer
    main = write(tmp_path / "main.tif", scale(10.0) + keys(k3072=UTM17))
    x0, y0, px = -8895604.157333, 1111950.519667, 463.312716528                 # h10v08
    tile = write(tmp_path / "modis.tif", scale(px, x=x0, y=y0) + keys(**MODIS))
    pts = [(0.0, 0.0), (58.0, 3.5), (31.0, 39.0)]
    lon, lat = np.radians(Transformer.from_crs(UTM17, 4326, always_xy=True).transform(
        *np.array([(X0 + 10 * x, Y0 - 10 * y) for x, y in pts]).T))
    want = np.column_stack(((R * lon * np.cos(lat) - x0) / px, (y0 - R * lat) / px))
    assert (want > 0).all() and (want < 2400).all()                             # (a tile has 2400 x 2400 pixels)
    over = VL.place(main, {}, tile)
    assert over.how == "georeference" and np.allclose(over.to_layer(pts), want, atol=1e-5)
    assert np.allclose(over.to_main(want), pts, atol=1e-4)
    assert np.allclose(VL.place(tile, {}, main).to_layer(want), pts, atol=1e-4)


def test_the_projections_are_told(screen, tmp_path):
    main = write(tmp_path / "main.tif", scale(0.5) + keys(k3072=UTM17), noise(H, W, 3, np.uint8, 0))
    from pyproj import Transformer
    lon, lat = Transformer.from_crs(UTM17, 4326, always_xy=True).transform(X0, Y0)
    x56, y56 = Transformer.from_crs(UTM17, 24817, always_xy=True).transform(X0, Y0)
    degrees = write(tmp_path / "degrees.tif", scale(0.5 / 111320, x=lon, y=lat) + keys(k1024=2, k2048=4326),
                    noise(H, W, 1, np.uint8, 1))
    old = write(tmp_path / "old.tif", scale(0.5, x=x56, y=y56) + keys(k3072=24817), noise(H, W, 1, np.uint8, 2))
    plain = write(tmp_path / "plain.tif", [], noise(H, W, 1, np.uint8, 3))
    v, = screen.open(main)
    screen.add(main, degrees, old, plain)
    screen.L.set_visible(main, VL.norm(degrees), False)                       # (told of a hidden one too)
    screen.pt.open_layers_window(v)
    screen.settled()
    w = screen.L.window
    told = {w.tree.topLevelItem(i).text(0): w.tree.topLevelItem(i).text(2) for i in range(w.tree.topLevelItemCount())}
    assert told == {"degrees.tif": "WGS 84 (EPSG:4326)", "old.tif": "PSAD56 / UTM zone 17N (EPSG:24817)",
                    "plain.tif": "none", "main.tif (the image)": "WGS 84 / UTM zone 17N (EPSG:32617)"}
    # PSAD56 and WGS 84 are some 450 m apart in Panama, and related to some 40 m only: this is said
    layers = {os.path.basename(x["path"]): x for x in screen.L.layers(main)}
    text = screen.L.said(main, layers["old.tif"])[0]
    assert "related to about 42 m only" in text, text
    assert not any("related" in screen.L.said(main, layers[n])[0] or "not known" in screen.L.said(main, layers[n])[0]
                   for n in ("degrees.tif", "plain.tif"))
    w.close()


@pytest.mark.parametrize("crs, metres", [
    (4326, 0.0), (32618, 0.0), (3857, 0.0),     # one datum: exact (PROJ 9.8 says "unknown" of the first and the last)
    (26717, 1.0), (24817, 42.0),                # NAD27 is known well in Panama, PSAD56 is not
    (26917, None)])                             # NAD83 is not defined there
def test_how_well_two_projections_are_related(crs, metres):
    assert VL._related_to(UTM17, crs, -79.8, 9.1) == VL._related_to(crs, UTM17, -79.8, 9.1) == metres


def test_the_place_of_a_rotated_image_on_the_map(screen, tmp_path):
    fp = write(tmp_path / "turned.tif", matrix(*TURNED) + keys(k3072=UTM17))
    got = screen.pt.get_gps_coordinates(fp)
    lat, lon = CF.crown_latlon(CF.georef(fp), (30, 20))
    assert (got["latitude"], got["longitude"]) == pytest.approx((lat, lon), abs=1e-9)


@pytest.mark.parametrize("tags, size", [
    (scale(0.5), 0.5), (scale(0.006), 0.006),                       # (millimetres were taken for degrees)
    (matrix(*TURNED), S)])
def test_the_pixel_size_random_shapes_are_drawn_with(screen, tmp_path, monkeypatch, tags, size):
    from .. import random_shapes_dialog as RD
    fp = write(tmp_path / "a.tif", tags + keys(k3072=UTM17), noise(H, W, 3, np.uint8, 0))
    screen.open(fp)
    asked = {}

    class Dialog:
        def __init__(self, parent, **what):
            asked.update(what)

        def exec_(self):
            return 0
    monkeypatch.setattr(RD, "RandomShapesDialog", Dialog)
    screen.pt.open_random_shapes_dialog()
    assert asked["is_georeferenced"] and asked["gsd"] == pytest.approx(size, rel=1e-6)


def test_crowns_of_a_shapefile_on_a_rotated_image(tmp_path):
    from ..crown_validate import load_crowns
    from ..shapefile_io import write_feature_collection
    fp = write(tmp_path / "turned.tif", matrix(*TURNED) + keys(k3072=UTM17))
    pts = [(10.0, 10.0), (50.0, 12.0), (48.0, 30.0), (12.0, 28.0)]
    rec = dict(outline(fp, pts, (60, 40)), properties={"leaf": 1})
    feats = json_polygons_to_features({"crown": {fp: rec}}, str(tmp_path))[0]
    feats[0].setdefault("properties", {})["leaf"] = 1
    shp, = write_feature_collection(feats, str(tmp_path / "crowns"))[0]
    crowns, wh, _stats = load_crowns(shp, "leaf", fp)
    got = {(round(x, 3), round(y, 3)) for x, y in crowns[0]["points"]}
    assert wh == {"w": 60, "h": 40} and got == set(pts)


# ---------------- "it has none", kept from before ----------------
def test_a_file_said_to_have_no_place_is_looked_at_again_once(tmp_path, monkeypatch):
    fp, raw = (write(tmp_path / f"{n}.tif", matrix(*TURNED)) for n in ("turned", "raw"))
    for p in (fp, raw):
        META.put_georef_flag(p, False)
        monkeypatch.setitem(META._GEO, META._key(p), META._GEO[META._key(p)][:2])      # (as it was kept before)
    monkeypatch.setitem(META._MEM, META._key(raw), {"lat": 9.1, "lon": -79.8})
    assert META.georef_flag(fp) is None
    assert META.georef_flag(raw) is False           # a raw frame: a thousand of them are not read again
    META.put_georef_flag(fp, False)
    assert META.georef_flag(fp) is False
