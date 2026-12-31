"""
"Find canopy in other images…" (2026-10-10): a crown drawn on one GeoTIFF is
taken through world coordinates into other GeoTIFFs and refined by the
notebook's registration engines (canopie/canopy_finder.py), then saved / zoomed /
exported / browsed (canopy_finder_dialog.py, canopy_browser.py).

Synthetic GeoTIFFs are written at runtime: a texture of crowns, and targets
showing the same ground with a KNOWN georeference error (shift + rotation) at
another resolution and CRS -- so the true position of the crown is known.
"""
import json
import math
import os
import time

import cv2
import numpy as np
import pytest
import tifffile

from .. import canopy_finder as CF

pytestmark = [pytest.mark.polygons]


@pytest.fixture(autouse=True)
def _private_dialog_settings(own_settings):
    """Every test of this file has its own settings (conftest.own_settings)."""


@pytest.fixture(autouse=True, scope="module")
def _private_exif_cache(tmp_path_factory):
    """The EXIF cache lives in the user's profile; the tests keep theirs apart."""
    from .. import canopy_finder_meta as M
    old = M._SHARED_DIR
    M.set_shared_cache_dir(str(tmp_path_factory.mktemp("exif_cache")))
    yield
    M.set_shared_cache_dir(old)


def test_the_tests_cannot_reach_the_users_settings():
    """conftest._RunSettings stands for QSettings, also where a module took the class by name."""
    import sys
    from PyQt5 import QtCore
    from ..random_shapes_dialog import QSettings as by_name
    for cls in (QtCore.QSettings, by_name, sys.modules["canopie.project_tab"].QSettings):
        path = cls("CanoPie", "CanoPie").fileName()
        assert path.endswith("CanoPie - CanoPie.ini") and "canopie_qc_settings_" in path


def test_no_test_clears_settings_it_did_not_name():
    """QSettings(*module.SETTINGS_ID).clear() erases the user's settings once the patch is undone."""
    import glob
    import re
    bad = []
    for p in glob.glob(os.path.join(os.path.dirname(__file__), "*.py")):
        for i, line in enumerate(open(p, encoding="utf-8"), 1):
            if re.search(r"QSettings\(\*\w+\.\w+\)\.clear\(", line) and "QSettings(*module" not in line:
                bad.append(f"{os.path.basename(p)}:{i}")
    assert not bad, bad


GSD = 0.15
OX, OY = 500000.0, 9700000.0          # UTM 21S (EPSG:32721) origin of the source


def _write_geotiff(path, arr, origin_x, origin_y, gsd_x, gsd_y=None, epsg=32721):
    gk = [1, 1, 0, 3, 1024, 0, 1, 2 if epsg == 4326 else 1, 1025, 0, 1, 1,
          2048 if epsg == 4326 else 3072, 0, 1, int(epsg)]
    tifffile.imwrite(path, arr, photometric="rgb" if arr.ndim == 3 and arr.shape[2] == 3 else "minisblack",
                     extratags=[(33922, "d", 6, (0, 0, 0, float(origin_x), float(origin_y), 0), True),
                                (33550, "d", 3, (float(gsd_x), float(gsd_y or gsd_x), 0), True),
                                (34735, "H", len(gk), tuple(gk), True)])
    return path


def _world(n=900, seed=5):
    rng = np.random.default_rng(seed)
    img = np.zeros((n, n, 3), np.float32) + (40, 70, 30)
    for _ in range(int(n * n / 10000)):
        cx, cy = rng.uniform(0, n, 2)
        col = rng.uniform((30, 90, 20), (120, 200, 80))
        cv2.circle(img, (int(cx), int(cy)), int(rng.uniform(12, 45)), tuple(float(c) for c in col), -1)
    img += rng.normal(0, 8, img.shape).astype(np.float32)
    return np.clip(cv2.GaussianBlur(img, (0, 0), 1.2), 0, 255).astype(np.uint8)


class Scene:
    """Source GeoTIFF + a target with a known georeference error."""

    def __init__(self, d, shift=(7.3, -2.0), theta=-3.0, tgsd=0.2, epsg_t=32721):
        self.B = _world()
        n = self.B.shape[0]
        self.src = _write_geotiff(os.path.join(d, "src.tif"), self.B, OX, OY, GSD)
        self.c = np.array([OX + n / 2 * GSD, OY - n / 2 * GSD])
        th = math.radians(theta)
        self.R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        self.s = np.array(shift, np.float64)
        self.tgsd, self.epsg_t = tgsd, epsg_t
        self.tox, self.toy = OX + 6.0, OY - 4.0
        m = self.m = int(n * GSD / tgsd) - 40
        yy, xx = np.mgrid[0:m, 0:m].astype(np.float64)
        w = np.column_stack(((self.tox + (xx + 0.5) * tgsd).ravel(), (self.toy - (yy + 0.5) * tgsd).ravel()))
        w = (w - self.c - self.s) @ self.R + self.c            # target-georef world -> true world
        mx = ((w[:, 0] - OX) / GSD - 0.5).reshape(m, m).astype(np.float32)
        my = ((OY - w[:, 1]) / GSD - 0.5).reshape(m, m).astype(np.float32)
        T = cv2.remap(self.B, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        T = np.clip(T.astype(np.float32) * 0.8 + 20, 0, 255).astype(np.uint8)
        if epsg_t == 32721:
            self.tgt = _write_geotiff(os.path.join(d, "tgt.tif"), T, self.tox, self.toy, tgsd)
        else:
            raise ValueError(epsg_t)
        a = np.linspace(0, 2 * math.pi, 13)[:-1]
        self.P = np.column_stack((470 + 40 * np.cos(a), 430 + 33 * np.sin(a)))

    def truth(self, P=None):
        P = self.P if P is None else P
        w = np.column_stack((OX + P[:, 0] * GSD, OY - P[:, 1] * GSD))
        w = (w - self.c) @ self.R.T + self.c + self.s
        return np.column_stack(((w[:, 0] - self.tox) / self.tgsd, (self.toy - w[:, 1]) / self.tgsd))

    def record(self):
        n = self.B.shape[0]
        return {"points": self.P.tolist(), "coord_space": "image", "image_ref_size": {"w": n, "h": n},
                "type": "polygon"}


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    return Scene(str(tmp_path_factory.mktemp("canopy_scene")))


def test_georeference_round_trip_across_crs_and_resolution(tmp_path):
    from pyproj import Transformer
    a = _write_geotiff(str(tmp_path / "utm.tif"), np.zeros((50, 60, 3), np.uint8), OX, OY, 0.15)
    lon, lat = Transformer.from_crs(32721, 4326, always_xy=True).transform(OX - 3, OY + 2)
    b = _write_geotiff(str(tmp_path / "geo.tif"), np.zeros((40, 40, 3), np.uint8), lon, lat,
                       1.6e-6, 1.6e-6, epsg=4326)
    ga, gb = CF.georef(a), CF.georef(b)
    assert (ga.epsg, gb.epsg) == (32721, 4326)
    p = np.array([[0.0, 0.0], [12.5, 7.25], [60, 50]])
    back = CF.map_px(gb, ga, CF.map_px(ga, gb, p))
    assert np.abs(back - p).max() < 0.01
    A = CF.local_affine(ga, gb, 0, 0, 60, 50)
    assert np.abs(p @ A[:, :2].T + A[:, 2] - CF.map_px(ga, gb, p)).max() < 0.5
    gx, gy = CF.gsd_m(gb, 10, 10)
    assert 0.17 < gx < 0.18 and 0.17 < gy < 0.18, (gx, gy)       # 1.6e-6 deg near the equator


@pytest.mark.parametrize("method", ["exhaustive", "stackreg"])
def test_the_crown_is_found_through_a_known_shift_rotation_and_resolution(scene, method):
    ctx = CF.prepare_source(scene.src, scene.record(), {}, {"method": method}, group="g")
    r = CF.find_in_target(ctx, scene.tgt, {}, {"method": method})
    truth = scene.truth()
    geo_err = np.abs(r.geo_pts - truth).max()
    assert geo_err > 20, "precondition: the georeference error is large"
    assert r.status == "found", (r.status, r.message, r.score)
    err = np.abs(np.asarray(r.raw_pts) - truth).max()
    assert err < 1.0, f"{method}: crown {err:.2f} px off (geo only: {geo_err:.1f} px)"
    assert abs(abs(r.angle) - 3.0) < 0.6, r.angle
    assert 6.5 < r.offset_m < 8.5, r.offset_m


@pytest.mark.parametrize("method", ["exhaustive", "stackreg"])
def test_a_source_read_at_a_lower_resolution_still_lands_on_full_resolution_coordinates(scene, method):
    """Nathan, 2026-11-19: a Phase One P5 crown square was 11,250 px at 6.5 mm,
    read and prepared at full resolution (34 s) for a 7 cm orthomosaic. The
    source is now read reduced (source_factor) and the match maps back to each
    image's full-resolution coordinates."""
    full = CF.prepare_source(scene.src, scene.record(), {}, {"method": method, "source_factor": 1})
    ctx = CF.prepare_source(scene.src, scene.record(), {}, {"method": method, "source_factor": 4}, group="g")
    r0, c0, r1, c1 = ctx.bbox
    assert full.crop_u8.shape[:2] == (r1 - r0, c1 - c0)
    assert abs(ctx.crop_u8.shape[0] - (r1 - r0) / 4.0) <= 1 and abs(ctx.crop_u8.shape[1] - (c1 - c0) / 4.0) <= 1
    assert ctx.cmask.shape == ctx.crop_u8.shape[:2] and ctx.cmask.any()
    r = CF.find_in_target(ctx, scene.tgt, {}, {"method": method})
    assert r.status == "found", (r.status, r.message)
    assert np.abs(np.asarray(r.raw_pts) - scene.truth()).max() < 1.5
    # "auto" keeps a small crop as it is and caps a large one
    assert CF.source_factor({"source_factor": "auto", "source_max_px": 2048}, 600, 500) == 1.0
    assert CF.source_factor({"source_factor": "auto", "source_max_px": 2048}, 11247, 11603) == pytest.approx(
        11603 / 2048.0)


@pytest.mark.parametrize("method", ["exhaustive", "stackreg"])
def test_matching_colours_first_still_finds_the_crown(scene, method):
    """Nathan, 2026-11-20: the source crown matched to the target's colours
    BEFORE registration (his notebook did; here it was only in the score).
    The target of this scene is the source darkened and offset (x 0.8 + 20)."""
    cfg = {"method": method, "hist_match_source": True}
    ctx = CF.prepare_source(scene.src, scene.record(), {}, cfg, group="g")
    r = CF.find_in_target(ctx, scene.tgt, {}, cfg)
    assert r.status == "found", (r.status, r.message, r.score)
    assert np.abs(np.asarray(r.raw_pts) - scene.truth()).max() < 1.0
    # scored on the source as it is: the same score scale as without matching
    r0 = CF.find_in_target(ctx, scene.tgt, {}, {"method": method})
    assert abs(r.score - r0.score) < 0.05


def test_a_large_jpeg_is_decoded_reduced(tmp_path):
    """A reduced JPEG decode (libjpeg DCT scaling) stands for an overview level:
    the window comes back at ~1/k with its raw pixel scale."""
    rng = np.random.default_rng(3)
    img = cv2.GaussianBlur((rng.random((800, 1200, 3)) * 255).astype(np.uint8), (0, 0), 3)
    p = str(tmp_path / "big.jpg")
    cv2.imwrite(p, cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 98])
    arr, real, (fx, fy), (ox, oy) = CF.read_raw_window(p, 100, 200, 900, 600, [0, 1, 2], factor=4.0)
    assert fx == pytest.approx(4.0) and fy == pytest.approx(4.0)
    assert arr.shape[:2] == (100, 200) and real.all()
    want = cv2.resize(img[200:600, 100:900], (200, 100), interpolation=cv2.INTER_AREA).astype(np.float32)
    assert np.abs(arr.astype(np.float32) - want).mean() < 4.0


def test_stackreg_finds_a_rotation_away_from_its_start(tmp_path):
    """StackReg refines from a small rotation only; a heading from the GPS track
    can be ~10 deg off (aircraft crab). It now starts from several angles across
    +-angle_range."""
    sc = Scene(str(tmp_path), theta=-26.0)
    ctx = CF.prepare_source(sc.src, sc.record(), {}, {"method": "stackreg"}, group="g")
    # from 0 only: StackReg settles ~28 px off at 26 deg
    r0 = CF.find_in_target(ctx, sc.tgt, {}, {"method": "stackreg", "angle_range": 0.0})
    assert np.abs(np.asarray(r0.raw_pts) - sc.truth()).max() > 3.0, "precondition: one start is not enough"
    r = CF.find_in_target(ctx, sc.tgt, {}, {"method": "stackreg", "angle_range": 30.0})
    assert r.status == "found", (r.status, r.message, r.score)
    assert np.abs(np.asarray(r.raw_pts) - sc.truth()).max() < 1.0
    assert abs(abs(r.angle) - 26.0) < 0.8, r.angle
    assert sorted(CF._stackreg_seeds({"angle_range": 20.0})) == [-20.0, -13.333, -6.667, 0.0, 6.667, 13.333, 20.0]
    assert CF._stackreg_seeds({"angle_range": 5.0}) == [0.0]


def test_geo_only_is_the_plain_projection(scene):
    ctx = CF.prepare_source(scene.src, scene.record(), {}, {"method": "geo"})
    r = CF.find_in_target(ctx, scene.tgt, {}, {"method": "geo"})
    assert r.status == "geo"
    w = np.column_stack((OX + scene.P[:, 0] * GSD, OY - scene.P[:, 1] * GSD))
    exp = np.column_stack(((w[:, 0] - scene.tox) / scene.tgsd, (scene.toy - w[:, 1]) / scene.tgsd))
    assert np.abs(r.raw_pts - exp).max() < 1e-6


def test_records_map_through_the_ax_crop_both_ways(scene):
    n = scene.B.shape[0]
    ax = {"crop_rect": {"x": 100, "y": 50, "width": 600, "height": 500}, "crop_rect_ref_size": {"w": n, "h": n}}
    # a record of the cropped frame: stored relative to that frame, in raw-size units
    e = scene.P - (100, 50)
    rec = {"points": (e * (n / 600.0, n / 500.0)).tolist(), "coord_space": "image",
           "image_ref_size": {"w": n, "h": n}}
    assert np.abs(CF.record_to_raw(rec, ax, n, n) - scene.P).max() < 1e-9
    pts, ref, inside = CF.raw_to_record(scene.P, ax, n, n)
    assert inside and ref == {"w": n, "h": n}
    assert np.abs(np.asarray(pts) - np.asarray(rec["points"])).max() < 1e-9
    _p, _r, inside = CF.raw_to_record(scene.P, {"crop_rect": {"x": 0, "y": 0, "width": 200, "height": 200},
                                                "crop_rect_ref_size": {"w": n, "h": n}}, n, n)
    assert not inside
    # end to end: the source works in its post-.ax (cropped) frame -- what its viewer shows
    ctx = CF.prepare_source(scene.src, rec, ax, {"method": "geo"})
    assert ctx.geo.frame == "export" and (ctx.geo.raw_w, ctx.geo.raw_h) == (600, 500)
    assert np.abs(ctx.raw_pts - e).max() < 1e-9
    r = CF.find_in_target(ctx, scene.tgt, {}, {"method": "geo"})
    w = np.column_stack((OX + scene.P[:, 0] * GSD, OY - scene.P[:, 1] * GSD))
    exp = np.column_stack(((w[:, 0] - scene.tox) / scene.tgsd, (scene.toy - w[:, 1]) / scene.tgsd))
    assert r.status == "geo" and np.abs(r.raw_pts - exp).max() < 1e-6, "the crop is undone through the georeference"
    # a target whose .ax crop misses the crown says so
    r = CF.find_in_target(ctx, scene.tgt, {"crop_rect": {"x": 0, "y": 0, "width": 50, "height": 50},
                                           "crop_rect_ref_size": {"w": 999, "h": 999}}, {"method": "geo"})
    assert r.status == "outside_frame"
    # and one whose crop holds it: found in ITS cropped frame, stored for that frame
    tax = {"crop_rect": {"x": 200, "y": 150, "width": 300, "height": 300},
           "crop_rect_ref_size": {"w": scene.m, "h": scene.m}}
    r = CF.find_in_target(ctx, scene.tgt, tax, {"method": "exhaustive"})
    truth = scene.truth() - (200, 150)
    assert r.status == "found" and np.abs(np.asarray(r.raw_pts) - truth).max() < 1.0
    assert r.image_ref_size == {"w": scene.m, "h": scene.m}
    assert np.abs(np.asarray(r.record_points) - truth * (scene.m / 300.0)).max() < 1.0 * scene.m / 300.0


def test_the_export_has_the_crown_on_each_whole_image(scene, tmp_path):
    """Nathan, 2026-11-18: the matched crown must also come out in the ORIGINAL
    image's coordinates (an orthomosaic), so it can be imported onto it: a
    CanoPie polygon record in its full-frame pixels and a shapefile in its map
    CRS, for the source and every match. Round trip: the shapefile imported onto
    the target lands on the matched outline."""
    import json
    from ..shapefile_io import read_shapefile, reproject_shapefile_geometry_to_image_pixels, parse_crs_from_prj
    ctx = CF.prepare_source(scene.src, scene.record(), {}, {"method": "stackreg"})
    ctx.group = "crown"
    r = CF.find_in_target(ctx, scene.tgt, {}, {"method": "stackreg"})
    assert r.status == "found"
    d, files = CF.export_crowns(ctx, [r], str(tmp_path))
    ic = os.path.join(d, CF.IMAGE_COORDS_DIR)
    names = sorted(os.listdir(ic))
    for stem in ("crown_src", "crown_tgt"):
        assert f"{stem}_polygons.json" in names
        for ext in (".shp", ".shx", ".dbf", ".prj"):
            assert stem + ext in names
    # CanoPie record in the target's full-frame pixels (its raw basis)
    rec = json.load(open(os.path.join(ic, "crown_tgt_polygons.json"), encoding="utf-8"))
    assert rec["coord_space"] == "image" and rec["image_ref_size"] == {"w": scene.m, "h": scene.m}
    assert np.abs(np.asarray(rec["points"]) - np.asarray(r.record_points)).max() < 1e-3
    assert rec["properties"]["role"] == "target" and rec["properties"]["status"] == "found"
    src_rec = json.load(open(os.path.join(ic, "crown_src_polygons.json"), encoding="utf-8"))
    assert np.abs(np.asarray(src_rec["points"]) - scene.P).max() < 1e-3
    # the shapefile is in the target's map coordinates ...
    feats = read_shapefile(os.path.join(ic, "crown_tgt.shp"))
    assert len(feats) == 1
    ring = np.asarray(feats[0]["geometry"], np.float64)[:-1]
    tg = CF.frame_for(scene.tgt, ax={})
    assert np.abs(ring - tg.px_to_world(r.raw_pts)).max() < 1e-6
    # ... and imported back onto the target it lands on the matched outline
    _wkt, crs = parse_crs_from_prj(os.path.join(ic, "crown_tgt.prj"))
    back = np.asarray(reproject_shapefile_geometry_to_image_pixels(
        ring, crs, scene.tgt, ref_size={"w": scene.m, "h": scene.m}))
    assert np.abs(back - np.asarray(r.record_points)).max() < 0.01
    assert feats[0]["properties"]["role"] == "target"


def test_pixels_come_from_the_ax_replay(scene, tmp_path):
    """A 90 degree .ax rotation + a NoData value: the crown is read and matched in
    the rotated frame, the NoData value is not data, and the exported square is
    georeferenced through the rotation."""
    n = scene.B.shape[0]
    ax = {"rotate": 90, "nodata_values": [0], "nodata_enabled": True}
    fr = CF.frame_for(scene.src, ax=ax)
    assert (fr.raw_w, fr.raw_h) == (n, n) and fr.frame == "export"
    e = np.asarray(CF.G.forward_np(CF.G.frame_plan(ax, n, n)[0], scene.P))
    rec = {"points": e.tolist(), "coord_space": "image", "image_ref_size": {"w": n, "h": n}}
    ctx = CF.prepare_source(scene.src, rec, ax, {"method": "exhaustive"})
    r0, c0, r1, c1 = ctx.bbox
    raw = tifffile.imread(scene.src)
    want = np.rot90(raw, k=3)[r0:r1, c0:c1]                     # the viewer's frame
    got, _v, _f, _o = CF.Frames().read(scene.src, ax, c0, r0, c1, r1, [0, 1, 2], zero_is_nodata=False)
    assert np.allclose(got, want), "the crop must come from the rotated (post-.ax) frame"
    r = CF.find_in_target(ctx, scene.tgt, {}, {"method": "exhaustive"})
    assert r.status == "found" and np.abs(np.asarray(r.raw_pts) - scene.truth()).max() < 1.0
    _d, files = CF.export_crowns(ctx, [], str(tmp_path))
    t = tifffile.TiffFile(next(f for f in files if "_SOURCE_" in f)).pages[0].tags
    assert 34264 in t or 33922 in t
    if 34264 in t:                                               # rotated frame: a ModelTransformation
        M = t[34264].value
        assert abs(M[0]) < 1e-9 and abs(M[1]) > 0


def test_a_target_not_covering_the_crown_or_without_georeference(scene, tmp_path):
    far = _write_geotiff(str(tmp_path / "far.tif"), np.full((50, 50, 3), 90, np.uint8), OX + 5000, OY, 0.2)
    plain = str(tmp_path / "plain.tif")
    tifffile.imwrite(plain, np.zeros((20, 20, 3), np.uint8), photometric="rgb")
    ctx = CF.prepare_source(scene.src, scene.record(), {}, {})
    assert CF.find_in_target(ctx, far, {}, {}).status == "outside_footprint"
    assert CF.find_in_target(ctx, plain, {}, {}).status == "no_georef"


def _meta(d):
    import csv
    p = next(os.path.join(d, f) for f in os.listdir(d) if f.endswith("_metadata.csv"))
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _poly_files(d):
    pdir = os.path.join(d, "polygons")
    return {f: json.load(open(os.path.join(pdir, f), encoding="utf-8")) for f in sorted(os.listdir(pdir))}


def test_the_export_is_the_aligned_crops_at_their_own_resolution(scene, tmp_path):
    """The source crop and each target's crop over the same ground, each at its
    OWN image's resolution (the 20 cm target is not stretched to the 15 cm
    source grid), CanoPie polygon files, a CanoPie project and one metadata CSV."""
    from ..shapefile_io import get_geotiff_transform
    ctx = CF.prepare_source(scene.src, scene.record(), {}, {"method": "stackreg"})
    ctx.group = "crown"
    r = CF.find_in_target(ctx, scene.tgt, {}, {"method": "stackreg"})
    d, files = CF.export_crowns(ctx, [r], str(tmp_path), fmt="tif", saved={scene.tgt: "saved"})
    assert os.path.basename(d) == "crown_src"
    assert sorted(os.listdir(d)) == sorted(["crown_00_SOURCE_src.tif", "crown_01_tgt.tif", "crown_metadata.csv",
                                            "polygons", "project.json", "image_coordinates"])
    src_f, tgt_f = os.path.join(d, "crown_00_SOURCE_src.tif"), os.path.join(d, "crown_01_tgt.tif")
    r0, c0, r1, c1 = ctx.bbox
    raw = tifffile.imread(scene.src)
    assert np.array_equal(tifffile.imread(src_f), raw[r0:r1, c0:c1])          # the source pixels as they are
    ts, tt = get_geotiff_transform(src_f)[0], get_geotiff_transform(tgt_f)[0]
    assert abs(ts[1] - GSD) < 1e-9 and abs(abs(tt[1]) - scene.tgsd) < 0.01 * scene.tgsd    # each its own pixel size
    assert abs(tt[0] - ts[0]) < 1e-6 and abs(tt[3] - ts[3]) < 1e-6                         # the same ground
    al = tifffile.imread(tgt_f)
    k = GSD / scene.tgsd
    assert abs(al.shape[0] - (r1 - r0) * k) <= 1 and abs(al.shape[1] - (c1 - c0) * k) <= 1
    rows = _meta(d)
    assert [x["role"] for x in rows] == ["source", "target"]
    assert rows[1]["status"] == "found" and rows[1]["saved"] == "saved" and float(rows[1]["score"]) > 0.5
    assert int(rows[1]["width"]) == al.shape[1] and abs(float(rows[1]["pixel_size_m"]) - scene.tgsd) < 1e-3
    assert abs(float(rows[1]["gt1_dx"]) - tt[1]) < 1e-9 and float(rows[1]["crown_valid_frac"]) > 0.9
    # CanoPie polygon files, in each crop's pixels
    polys = _poly_files(d)
    assert sorted(polys) == ["crown_crown_00_SOURCE_src_polygons.json", "crown_crown_01_tgt_polygons.json"]
    ps, pt_ = polys["crown_crown_00_SOURCE_src_polygons.json"], polys["crown_crown_01_tgt_polygons.json"]
    for rec, img in ((ps, raw[r0:r1, c0:c1]), (pt_, al)):
        assert rec["name"] == "crown" and rec["coord_space"] == "image"
        assert rec["image_ref_size"] == {"w": img.shape[1], "h": img.shape[0]}
    assert np.abs(np.asarray(ps["points"]) - (ctx.raw_pts - (c0, r0))).max() < 1e-2
    assert np.abs(np.asarray(pt_["points"]) - np.asarray(ps["points"]) * k).max() < 1.0
    tg = CF.frame_for(scene.tgt)
    assert np.abs(tg.from_record({"points": pt_["properties"]["image_points"], "coord_space": "image",
                                   "image_ref_size": pt_["properties"]["image_ref_size"]})
                  - np.asarray(r.raw_pts)).max() < 1e-3
    assert pt_["properties"]["status"] == "found" and rows[1]["polygon_json"] == "polygons/crown_crown_01_tgt_polygons.json"


def test_a_finer_target_keeps_its_resolution(scene, tmp_path):
    """The other way round -- the crown drawn on the 20 cm image, found in the
    15 cm one: the target crop is LARGER than the source crop (nothing is
    downsampled to the source's resolution)."""
    from ..shapefile_io import get_geotiff_transform
    T = scene.truth()
    m = scene.m
    rec = {"points": T.tolist(), "coord_space": "image", "image_ref_size": {"w": m, "h": m}}
    ctx = CF.prepare_source(scene.tgt, rec, {}, {"method": "stackreg"})
    ctx.group = "c"
    r = CF.find_in_target(ctx, scene.src, {}, {"method": "stackreg"})
    assert r.status == "found"
    d, _files = CF.export_crowns(ctx, [r], str(tmp_path))
    s_img = tifffile.imread(os.path.join(d, "c_00_SOURCE_tgt.tif"))
    t_img = tifffile.imread(os.path.join(d, "c_01_src.tif"))
    k = scene.tgsd / GSD
    assert t_img.shape[0] > s_img.shape[0] and abs(t_img.shape[0] - s_img.shape[0] * k) <= 1
    tt = get_geotiff_transform(os.path.join(d, "c_01_src.tif"))[0]
    assert abs(abs(tt[1]) - GSD) < 0.01 * GSD


def test_a_jpeg_export_keeps_8_bit_pixels_and_is_located_by_the_csv(scene, tmp_path):
    ctx = CF.prepare_source(scene.src, scene.record(), {}, {"method": "stackreg"})
    ctx.group = "crown"
    r = CF.find_in_target(ctx, scene.tgt, {}, {"method": "stackreg"})
    d, files = CF.export_crowns(ctx, [r], str(tmp_path), fmt="jpg")
    jpgs = sorted(f for f in files if f.endswith(".jpg"))
    assert len(jpgs) == 2
    r0, c0, r1, c1 = ctx.bbox
    raw = tifffile.imread(scene.src)[r0:r1, c0:c1]
    got = cv2.cvtColor(cv2.imread(next(f for f in jpgs if "_SOURCE_" in f)), cv2.COLOR_BGR2RGB)
    assert got.shape == raw.shape and np.abs(got.astype(int) - raw.astype(int)).mean() < 4   # not re-stretched
    al = cv2.imread(next(f for f in jpgs if "_01_" in f))
    k = GSD / scene.tgsd
    assert abs(al.shape[0] - raw.shape[0] * k) <= 1                                        # the target's own size
    rows = _meta(d)
    assert rows[0]["gt0_x"] and rows[0]["epsg"] == "32721" and int(rows[1]["width"]) == al.shape[1]
    assert os.path.getsize(jpgs[0]) < raw.nbytes / 3                                       # compressed
    assert _poly_files(d)["crown_crown_01_tgt_polygons.json"]["image_ref_size"] == {"w": al.shape[1], "h": al.shape[0]}


def test_an_exported_crown_folder_opens_in_canopie_with_the_crown_on_every_crop(scene, tmp_path, qapp):
    from PyQt5 import QtWidgets
    from ..canopy_finder_dialog import record_scene_polygon
    from ..project_tab import ProjectTab
    ctx = CF.prepare_source(scene.src, scene.record(), {}, {"method": "stackreg"})
    ctx.group = "crown"
    r = CF.find_in_target(ctx, scene.tgt, {}, {"method": "stackreg"})
    d, _files = CF.export_crowns(ctx, [r], str(tmp_path), fmt="tif")
    tabs = QtWidgets.QTabWidget()
    pt = ProjectTab("exported", tabs)
    try:
        pt.load_project(d)
        _pump(qapp, 10.0, lambda: len(pt.viewer_widgets) == 2 and all(
            getattr(w["viewer"], "_image", None) is not None for w in pt.viewer_widgets))
        _pump(qapp, 1.0)
        assert sorted(os.path.basename(w["image_data"].filepath) for w in pt.viewer_widgets) == \
            ["crown_00_SOURCE_src.tif", "crown_01_tgt.tif"]
        polys = _poly_files(d)
        for w in pt.viewer_widgets:
            v = w["viewer"]
            stem = os.path.splitext(os.path.basename(w["image_data"].filepath))[0]
            rec = polys[f"crown_{stem}_polygons.json"]
            drawn = [p["item"] for p in v.polygons if getattr(p.get("item"), "name", None) == "crown"]
            assert len(drawn) == 1, stem
            it = drawn[0]
            got = np.array([[it.mapToScene(it.polygon[i]).x(), it.mapToScene(it.polygon[i]).y()]
                            for i in range(it.polygon.count())])
            want = np.array([[q.x(), q.y()] for q in record_scene_polygon(v, rec["points"], rec["image_ref_size"])])
            assert got.shape == want.shape and np.abs(got - want).max() < 1.0, stem
    finally:
        pt.deleteLater()


# ───────────────────────── the app: menus, dialog, browser ─────────────────────────
@pytest.fixture
def geo_project(tmp_path, qapp, scene):
    """A real ProjectTab: one root of source + target + a second shifted target."""
    import shutil
    from PyQt5 import QtWidgets
    from ..project_tab import ProjectTab
    d = tmp_path / "proj"
    d.mkdir()
    imgs = []
    for name, srcp in (("a_src.tif", scene.src), ("b_tgt.tif", scene.tgt), ("c_tgt.tif", scene.tgt)):
        p = str(tmp_path / name)
        shutil.copyfile(srcp, p)
        imgs.append(p.replace("\\", "/"))
    n = scene.B.shape[0]
    data = {"project_name": "geo", "mode": "rgb_only", "root_offset": 0, "current_root_index": 0,
            "root_coordinates": {}, "rgb_folder_path": str(tmp_path), "batch_size": 3,
            "multispectral_root_names": ["R1"], "multispectral_image_data_groups": {"R1": imgs},
            "all_polygons": {"crown": {imgs[0]: dict(scene.record(), name="crown", root="1")},
                             "other": {imgs[2]: {"points": [[5, 5], [30, 5], [30, 30]], "coord_space": "image",
                                                 "image_ref_size": {"w": 999, "h": 999}, "name": "other",
                                                 "root": "1", "type": "polygon"}}}}
    json.dump(data, open(d / "project.json", "w", encoding="utf-8"))
    tabs = QtWidgets.QTabWidget()
    pt = ProjectTab("geo", tabs)
    pt.load_project(str(d))
    _pump(qapp, 10.0, lambda: len(pt.viewer_widgets) == 3 and all(
        getattr(w["viewer"], "_image", None) is not None for w in pt.viewer_widgets) and any(
        getattr(p.get("item"), "name", "") == "crown" for p in pt.viewer_widgets[0]["viewer"].polygons))
    yield pt, imgs
    dlg = getattr(pt, "_canopy_finder_dialog", None)
    if dlg is not None:
        dlg.close()
        if dlg.browser is not None:
            dlg.browser.close()
    pt.deleteLater()


def _pump(qapp, sec, until=None):
    t = time.time()
    while time.time() - t < sec:
        qapp.processEvents()
        if until is not None and until():
            return True
        time.sleep(0.02)
    return until() if until is not None else True


def _wait_scan(qapp, dlg):
    """The target list is filled off the UI thread."""
    _pump(qapp, 60, lambda: (dlg.scan_worker is None or not dlg.scan_worker.isRunning())
          and dlg.btn_find.isEnabled())
    _pump(qapp, 0.1)


def _targets(dlg):
    from PyQt5 import QtCore
    return [dlg.target_list.item(i) for i in range(dlg.target_list.count())
            if dlg.target_list.item(i).data(QtCore.Qt.UserRole)]


def _run(qapp, dlg):
    _wait_scan(qapp, dlg)
    dlg.start()
    assert dlg.worker is not None
    _pump(qapp, 60, lambda: not dlg.worker.isRunning())
    _pump(qapp, 0.6)


def test_both_menus_offer_the_finder(geo_project, monkeypatch, qapp):
    from PyQt5 import QtWidgets
    from .. import image_viewer as IV
    pt, imgs = geo_project
    seen = []

    def fake_exec(menu, *a, **k):
        seen.append([act.text() for act in menu.actions()])
        return None
    monkeypatch.setattr(QtWidgets.QMenu, "exec_", fake_exec)
    v = pt.viewer_widgets[0]["viewer"]
    item = next(p["item"] for p in v.polygons if getattr(p.get("item"), "name", "") == "crown")
    item.contextMenuEvent(None)
    acts = seen[-1]
    # The viewer and Polygon Manager menus share one order for their edit
    # entries: ... Edit vertices, Edit properties, Find canopy (see
    # test_polygon_menus_and_stats.py).
    assert acts.index("Find canopy in other images…") == acts.index("Edit properties") + 1
    pm = pt.polygon_manager
    pt.show_polygon_manager()
    lw = pm.list_widget
    row = next(i for i in range(lw.count()) if lw.item(i).data(0x0100) == "crown")
    pm.show_context_menu(lw.visualItemRect(lw.item(row)).center())
    assert seen[-1].index("Find canopy in other images…") == seen[-1].index("Edit properties") + 1
    pm.hide()


def test_the_dialog_finds_saves_zooms_and_keeps_existing(geo_project, qapp, scene, monkeypatch):
    from PyQt5 import QtWidgets
    from ..canopy_finder_dialog import existing_record, live_viewer_for, record_scene_polygon
    pt, imgs = geo_project
    pt.polygon_manager.find_canopy_for_group("crown")
    dlg = pt._canopy_finder_dialog
    assert dlg.source_fp() == imgs[0]
    _wait_scan(qapp, dlg)
    assert len(_targets(dlg)) == 2
    dlg.cb_browser.setChecked(False)
    _run(qapp, dlg)
    assert [r.status for r, _t, _s in dlg.results] == ["found", "found"]
    assert [s for _r, _t, s in dlg.results] == ["saved", "saved"]
    truth = scene.truth()
    for fp in imgs[1:]:
        _k, rec = existing_record(pt, "crown", fp)
        assert rec is not None and rec["image_ref_size"] == {"w": scene.m, "h": scene.m}
        assert np.abs(np.asarray(rec["points"]) - truth).max() < 1.0
        assert os.path.isfile(os.path.join(pt.project_folder, "polygons",
                                           f"crown_{os.path.splitext(os.path.basename(fp))[0]}_polygons.json"))
        v = live_viewer_for(pt, fp)
        rect = record_scene_polygon(v, rec["points"], rec["image_ref_size"]).boundingRect()
        c = v.mapToScene(v.viewport().rect().center())
        assert rect.adjusted(-3, -3, 3, 3).contains(c), "the viewer was not zoomed onto the crown"
    # again: the records exist -> kept, unless replaced (zip backup first)
    _k, before = existing_record(pt, "crown", imgs[1])
    before_pts = [tuple(p) for p in before["points"]]
    dlg.method.setCurrentIndex(dlg.method.findData("geo"))
    _run(qapp, dlg)
    assert [s for _r, _t, s in dlg.results] == ["exists", "exists"]
    assert [tuple(p) for p in existing_record(pt, "crown", imgs[1])[1]["points"]] == before_pts
    row = next(i for i, (_r, t, _s) in enumerate(dlg.results) if t["fp"] == imgs[1])     # completion order
    assert dlg.save_row(row, replace=True) == "replaced"
    bk = os.path.join(pt.project_folder, "polygons", ".reproject_backup")
    assert os.path.isdir(bk) and any("b_tgt" in f for f in os.listdir(bk))
    assert [tuple(p) for p in existing_record(pt, "crown", imgs[1])[1]["points"]] != before_pts
    # the saved crown is selected in its viewer: replaced, it is a NEW item
    # drawn like every other crown, and could no longer be told from them
    v = live_viewer_for(pt, imgs[1])

    def _selected():
        return [it.name for it in v.get_all_polygons() if it.isSelected()]
    assert _pump(qapp, 4.0, lambda: _selected() == ["crown"]), _selected()
    assert sum(1 for it in v.get_all_polygons() if it.name == "crown") == 1


def test_other_project_images_are_never_written(geo_project, qapp, scene, tmp_path):
    import shutil
    pt, imgs = geo_project
    ext = tmp_path / "ext"
    ext.mkdir()
    shutil.copyfile(scene.tgt, ext / "e.tif")
    dlg = pt.open_canopy_finder("crown", imgs[0])
    dlg.cb_browser.setChecked(False)
    dlg.add_folders([str(ext)])
    assert dlg.rb_ext.isChecked()
    _wait_scan(qapp, dlg)
    assert len(_targets(dlg)) == 1
    _run(qapp, dlg)
    (r, t, s), = dlg.results
    assert r.status == "found" and s == "external"
    pdir = os.path.join(pt.project_folder, "polygons")
    assert not (os.path.isdir(pdir) and any("e_polygons" in f for f in os.listdir(pdir)))
    assert not any(f.endswith("_polygons.json") for f in os.listdir(ext))
    assert all(os.path.normcase(k) != os.path.normcase(str(ext / "e.tif"))
               for k in pt.all_polygons.get("crown", {}))


def test_the_browser_pages_and_its_edits_update_the_record(geo_project, qapp):
    from PyQt5 import QtCore
    from ..canopy_finder_dialog import existing_record
    pt, imgs = geo_project
    dlg = pt.open_canopy_finder("crown", imgs[0])
    dlg.cb_browser.setChecked(True)
    _run(qapp, dlg)
    b = dlg.browser
    assert b is not None and b.isVisible()
    assert [e["kind"] for e in b.entries] == ["source", "target", "target"]
    b.cols.setValue(1); b.rows.setValue(1)
    assert b.n_pages() == 3 and len(b.tiles) == 1
    b.set_page(1)
    tile = b.tiles[0][0]
    fp = tile.entry["fp"]
    b.edit.setChecked(True)
    h = tile._handles[0]
    h.setPos(h.pos() + QtCore.QPointF(4, 0))
    tile._edit_finished()
    _k, rec = existing_record(pt, "crown", fp)
    g = CF.georef(fp)
    pts, ref, _ = CF.raw_to_record(tile.entry["pts"], {}, g.raw_w, g.raw_h)
    assert np.abs(np.asarray(rec["points"]) - np.asarray(pts)).max() < 1e-9
    # sync zoom: same ground extent in metres
    b.cols.setValue(3)
    t0, t1 = b.tiles[0][0], b.tiles[1][0]
    t0.scale(2.0, 2.0)
    b._on_view_changed(t0)
    assert abs(t0.ground_state()[0] - t1.ground_state()[0]) < 1e-6


# ───────────────────── round 2: raw drone frames, phenocams, COGs ─────────────────────
FOCAL, F35 = 8.8, 24.0                  # sensor width 13.2 mm (35 mm equivalent)
RW, RH = 800, 600                       # raw frame size
AGL = 60.0                              # -> 0.1125 m / px


def _raw_frame(d, name, B, E, N, yaw, err_m=(0.0, 0.0), err_agl=1.0, err_yaw=0.0):
    """A synthetic nadir frame of the source world (EPSG:32721, GSD) seen by a
    camera at (E, N) heading `yaw`; its EXIF is injected with the given errors."""
    from pyproj import Transformer
    from .. import canopy_finder_meta as M
    to_ll = Transformer.from_crs(32721, 4326, always_xy=True)
    to_utm = Transformer.from_crs(4326, 32721, always_xy=True)
    lon, lat = to_ll.transform(E, N)
    tr, _ = M.exif_transform({"lat": lat, "lon": lon, "alt_rel": AGL, "focal": FOCAL, "focal35": F35, "yaw": yaw},
                             RW, RH)
    g = CF.GeoRef(path=name, transform=tr, epsg=4326, crs_wkt=None, raw_w=RW, raw_h=RH, kind="exif")
    yy, xx = np.mgrid[0:RH, 0:RW].astype(np.float64)
    wll = g.px_to_world(np.column_stack(((xx + 0.5).ravel(), (yy + 0.5).ravel())))
    e, n = to_utm.transform(wll[:, 0], wll[:, 1])
    mx = ((np.asarray(e) - OX) / GSD - 0.5).reshape(RH, RW).astype(np.float32)
    my = ((OY - np.asarray(n)) / GSD - 0.5).reshape(RH, RW).astype(np.float32)
    img = cv2.remap(B, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    img = np.clip(img.astype(np.float32) * 0.9 + 15, 0, 255).astype(np.uint8)
    p = os.path.join(d, name + ".jpg")
    cv2.imwrite(p, cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    lon2, lat2 = to_ll.transform(E + err_m[0], N + err_m[1])
    M._put(p, {"lat": lat2, "lon": lon2, "alt_rel": AGL * err_agl, "focal": FOCAL, "focal35": F35,
               "yaw": yaw + err_yaw, "full": True})
    return p, g


def _truth_in(g, P):
    from pyproj import Transformer
    to_ll = Transformer.from_crs(32721, 4326, always_xy=True)
    w = np.column_stack((OX + P[:, 0] * GSD, OY - P[:, 1] * GSD))
    lon, lat = to_ll.transform(w[:, 0], w[:, 1])
    return g.world_to_px(np.column_stack((lon, lat)))


class RawScene:
    def __init__(self, d):
        self.B = _world(1100, seed=9)
        n = self.B.shape[0]
        self.ortho = _write_geotiff(os.path.join(d, "ortho.tif"), self.B, OX, OY, GSD)
        a = np.linspace(0, 2 * math.pi, 13)[:-1]
        self.P = np.column_stack((560 + 40 * np.cos(a), 520 + 33 * np.sin(a)))
        rng = np.random.default_rng(3)
        self.frames = {}
        for i in range(4):
            for j in range(3):
                name = f"f{i}{j}"
                self.frames[name] = _raw_frame(d, name, self.B, OX + 25 + i * 40.0, OY - 30 - j * 40.0, 30.0,
                                               err_m=tuple(rng.normal(0, 2.5, 2)), err_agl=1.0 + rng.normal(0, 0.04),
                                               err_yaw=rng.normal(0, 3))
        self.rec = {"points": self.P.tolist(), "coord_space": "image", "image_ref_size": {"w": n, "h": n}}

    def g_true(self, path):
        return self.frames[os.path.splitext(os.path.basename(path))[0]][1]


@pytest.fixture(scope="module")
def raw_scene(tmp_path_factory):
    return RawScene(str(tmp_path_factory.mktemp("canopy_raw")))


def test_exif_frame_model_turns_with_the_heading():
    from .. import canopy_finder_meta as M
    tr, info = M.exif_transform({"lat": 0.0, "lon": 0.0, "alt_rel": 60, "focal": 8.8, "focal35": 24, "yaw": 90},
                                800, 600)
    assert abs(info["gsd_m"] - 0.1125) < 1e-9
    g = CF.GeoRef(path="x", transform=tr, epsg=4326, crs_wkt=None, raw_w=800, raw_h=600, kind="exif")
    c, top, right = g.px_to_world([(400, 300), (400, 0), (800, 300)])
    assert top[0] > c[0] and abs(top[1] - c[1]) < 1e-9, "heading east: the top of the frame is east"
    assert right[1] < c[1] and abs(right[0] - c[0]) < 1e-9, "heading east: the right of the frame is south"
    # no height above ground: no model from EXIF (the frame's overlap measures it instead)
    tr0, why = M.exif_transform({"lat": 0, "lon": 0, "focal": 8.8, "focal35": 24}, 800, 600)
    assert tr0 is None and "overlap" in why


def test_the_kdtree_picks_the_frames_nearest_the_crown(raw_scene):
    from pyproj import Transformer
    from .. import canopy_finder_meta as M
    paths = [v[0] for v in raw_scene.frames.values()]
    pos = M.positions(paths)
    assert len(pos) == len(paths)
    cE, cN = OX + raw_scene.P[:, 0].mean() * GSD, OY - raw_scene.P[:, 1].mean() * GSD
    lon, lat = Transformer.from_crs(32721, 4326, always_xy=True).transform(cE, cN)
    near = M.nearest(pos, lat, lon, k=3)
    assert len(near) == 3 and near[0][1] <= near[1][1] <= near[2][1]
    # the truly nearest frames (by their TRUE centres, not the noisy EXIF)
    true_d = sorted((math.hypot(25 + i * 40 - (cE - OX), -30 - j * 40 - (cN - OY)), f"f{i}{j}")
                    for i in range(4) for j in range(3))
    picked = {os.path.splitext(os.path.basename(p))[0] for p, _d in near}
    assert true_d[0][1] in picked and true_d[1][1] in picked


@pytest.mark.parametrize("method", ["stackreg", "exhaustive"])
def test_orthomosaic_to_raw_frames_at_a_finer_resolution(raw_scene, method):
    from pyproj import Transformer
    from .. import canopy_finder_meta as M
    pos = M.positions([v[0] for v in raw_scene.frames.values()])
    cE, cN = OX + raw_scene.P[:, 0].mean() * GSD, OY - raw_scene.P[:, 1].mean() * GSD
    lon, lat = Transformer.from_crs(32721, 4326, always_xy=True).transform(cE, cN)
    ctx = CF.prepare_source(raw_scene.ortho, raw_scene.rec, {}, {"method": method})
    for p, _d in M.nearest(pos, lat, lon, k=2):
        r = CF.find_in_target(ctx, p, {}, {"method": method})
        truth = _truth_in(raw_scene.g_true(p), raw_scene.P)
        assert r.extra.get("pair") == "exif"
        assert r.status == "found", (r.status, r.message, r.score)
        geo_err = np.abs(r.geo_pts - truth).max()
        err = np.abs(np.asarray(r.raw_pts) - truth).max()
        assert geo_err > 15, "precondition: the EXIF projection is off"
        assert err < 2.5, f"{method}: {err:.2f} raw px off (EXIF only: {geo_err:.1f})"
        assert abs(r.extra["work_gsd_m"] - GSD) < 1e-6, "matched at the coarser (ortho) resolution"


def test_raw_frame_to_orthomosaic_and_to_another_frame(raw_scene):
    from pyproj import Transformer
    from .. import canopy_finder_meta as M
    pos = M.positions([v[0] for v in raw_scene.frames.values()])
    cE, cN = OX + raw_scene.P[:, 0].mean() * GSD, OY - raw_scene.P[:, 1].mean() * GSD
    lon, lat = Transformer.from_crs(32721, 4326, always_xy=True).transform(cE, cN)
    (p0, _), (p1, _) = M.nearest(pos, lat, lon, k=2)
    praw = _truth_in(raw_scene.g_true(p0), raw_scene.P)
    rec = {"points": praw.tolist(), "coord_space": "image", "image_ref_size": {"w": RW, "h": RH}}
    ctx = CF.prepare_source(p0, rec, {}, {"method": "stackreg"})
    assert ctx.geo.kind == "exif"
    r = CF.find_in_target(ctx, raw_scene.ortho, {}, {"method": "stackreg"})
    assert r.status == "found" and np.abs(np.asarray(r.raw_pts) - raw_scene.P).max() < 1.5
    r = CF.find_in_target(ctx, p1, {}, {"method": "stackreg"})
    truth = _truth_in(raw_scene.g_true(p1), raw_scene.P)
    # worst vertex of two EXIF-estimated frames: within 3 px (0.34 m at 0.11 m / px)
    assert r.status == "found" and np.abs(np.asarray(r.raw_pts) - truth).max() < 3.0


def test_phenocam_frames_without_location_match_in_image_coordinates(tmp_path):
    B = _world(500, seed=11)
    M_ = np.float32([[1, 0, 9.0], [0, 1, -6.0]])                      # the camera moved 9 / -6 px
    T = cv2.warpAffine(B, M_, (500, 500), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    T = np.clip(T.astype(np.float32) * 0.85 + 25, 0, 255).astype(np.uint8)
    a, b = str(tmp_path / "cam_day1.png"), str(tmp_path / "cam_day2.png")
    cv2.imwrite(a, cv2.cvtColor(B, cv2.COLOR_RGB2BGR)); cv2.imwrite(b, cv2.cvtColor(T, cv2.COLOR_RGB2BGR))
    t = np.linspace(0, 2 * math.pi, 11)[:-1]
    P = np.column_stack((240 + 35 * np.cos(t), 260 + 28 * np.sin(t)))
    rec = {"points": P.tolist(), "coord_space": "image", "image_ref_size": {"w": 500, "h": 500}}
    ctx = CF.prepare_source(a, rec, {}, {"method": "exhaustive"})
    assert ctx.geo.kind == "pixel"
    r = CF.find_in_target(ctx, b, {}, {"method": "exhaustive"})
    assert r.extra["pair"] == "pixel" and r.status == "found", (r.status, r.message)
    assert np.abs(np.asarray(r.raw_pts) - (P + (9.0, -6.0))).max() < 1.0
    # a located image and a phenocam can't be related
    geo = _write_geotiff(str(tmp_path / "geo.tif"), B, OX, OY, GSD)
    assert CF.find_in_target(ctx, geo, {}, {}).status == "no_georef"


def _write_cog(path, arr, gsd, levels=2):
    gk = [1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 32721]
    tags = [(33922, "d", 6, (0, 0, 0, OX, OY, 0), True), (33550, "d", 3, (gsd, gsd, 0), True),
            (34735, "H", len(gk), tuple(gk), True)]
    with tifffile.TiffWriter(path) as tif:
        tif.write(arr, subifds=levels, extratags=tags, photometric="rgb", tile=(256, 256))
        lv = arr
        for _ in range(levels):
            lv = cv2.resize(lv, (lv.shape[1] // 2, lv.shape[0] // 2), interpolation=cv2.INTER_AREA)
            kw = {"tile": (256, 256)} if min(lv.shape[:2]) >= 256 else {}
            tif.write(lv, subfiletype=1, photometric="rgb", **kw)
    return path


def test_a_cog_target_is_read_from_its_overview_at_the_working_resolution(tmp_path, monkeypatch):
    from .. import raster_reader as RR
    B = _world(700, seed=13)                                           # 0.15 m source
    src = _write_geotiff(str(tmp_path / "src.tif"), B, OX, OY, GSD)
    fine = cv2.resize(B, (2100, 2100), interpolation=cv2.INTER_CUBIC)  # 0.05 m COG of the same ground
    cog = _write_cog(str(tmp_path / "fine_cog.tif"), fine, GSD / 3.0)
    a = np.linspace(0, 2 * math.pi, 11)[:-1]
    P = np.column_stack((350 + 35 * np.cos(a), 330 + 30 * np.sin(a)))
    rec = {"points": P.tolist(), "coord_space": "image", "image_ref_size": {"w": 700, "h": 700}}
    levels = []
    orig = RR.TiledRasterReader.read_window

    def spy(self, *a, **k):
        levels.append(k.get("level", 0))
        return orig(self, *a, **k)
    monkeypatch.setattr(RR.TiledRasterReader, "read_window", spy)
    ctx = CF.prepare_source(src, rec, {}, {"method": "stackreg"})
    levels.clear()
    r = CF.find_in_target(ctx, cog, {}, {"method": "stackreg"})
    assert r.status == "found", (r.status, r.message)
    assert levels and max(levels) == 1, f"read at levels {levels}, expected the 2x overview"
    assert np.abs(np.asarray(r.raw_pts) - P * 3.0).max() < 3.0          # within one working pixel


def test_save_all_and_a_dragged_grid_outline(geo_project, qapp, monkeypatch):
    from PyQt5 import QtCore, QtWidgets
    from ..canopy_finder_dialog import existing_record, TempOutline
    pt, imgs = geo_project
    dlg = pt.open_canopy_finder("crown", imgs[0])
    dlg.cb_browser.setChecked(False)
    dlg.cb_save.setChecked(False)                 # nothing saved automatically
    dlg.cb_zoom.setChecked(True)
    _run(qapp, dlg)
    _pump(qapp, 0.5)
    outlines = [it for _v, it in dlg._temp_items if isinstance(it, TempOutline)]
    assert len(outlines) == 2, "unsaved results are drawn as dashed outlines"
    # drag the outline on b_tgt by 10 scene px to the right
    it = next(o for o in outlines if "b_tgt" in o.viewer.image_data.filepath)
    r = dlg.results[it.row][0]
    before = np.asarray(r.record_points, np.float64).copy()
    it.setPos(it.pos() + QtCore.QPointF(10, 0))
    dlg.temp_outline_moved(it)
    after = np.asarray(r.record_points, np.float64)
    assert np.allclose(after[:, 1], before[:, 1]) and (after[:, 0] - before[:, 0]).min() > 1, \
        "the result follows the dragged outline"
    # c_tgt already holds a crown of this group? no -> plant one, Save all asks once
    pt.all_polygons["crown"][imgs[2]] = dict(pt.all_polygons["other"][imgs[2]], name="crown")
    asked = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        staticmethod(lambda *a, **k: asked.append(a[2]) or QtWidgets.QMessageBox.No))
    assert dlg.save_all() == 1 and len(asked) == 1
    _k, rec = existing_record(pt, "crown", imgs[1])
    assert np.abs(np.asarray(rec["points"]) - after).max() < 1e-9, "saved where it was dropped"
    assert [s for _r, _t, s in dlg.results][it.row] == "saved"
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        staticmethod(lambda *a, **k: QtWidgets.QMessageBox.Yes))
    assert dlg.save_all() == 1                    # now the existing one, replaced
    assert all(s in ("saved", "replaced") for _r, _t, s in dlg.results)


def test_a_browser_outline_is_moved_as_a_whole(geo_project, qapp):
    from PyQt5 import QtCore
    from ..canopy_finder_dialog import existing_record
    pt, imgs = geo_project
    dlg = pt.open_canopy_finder("crown", imgs[0])
    dlg.cb_browser.setChecked(True)
    _run(qapp, dlg)
    b = dlg.browser
    b.edit.setChecked(True)
    tile = next(t for t, _w in b.tiles if t.entry["kind"] == "target")
    before = np.asarray(tile.entry["pts"], np.float64).copy()
    tile.poly_item.setPos(QtCore.QPointF(5, -3))
    tile._outline_moved(5, -3)
    assert np.allclose(np.asarray(tile.entry["pts"]) - before, (5, -3))
    g = CF.frame_for(tile.entry["fp"], fetch_missing=False)
    pts, _ref, _ = CF.raw_to_record(tile.entry["pts"], {}, g.raw_w, g.raw_h)
    _k, rec = existing_record(pt, "crown", tile.entry["fp"])
    assert np.abs(np.asarray(rec["points"]) - np.asarray(pts)).max() < 1e-9


def test_the_target_scan_does_not_block_the_dialog(geo_project, qapp):
    pt, imgs = geo_project
    fake = [f"C:/nowhere/frame_{i:05d}.JPG" for i in range(2000)]
    pt.multispectral_image_data_groups["R_big"] = fake
    pt.multispectral_root_names.append("R_big")
    try:
        dlg = pt.open_canopy_finder("crown", imgs[0])
        _wait_scan(qapp, dlg)
        t0 = time.perf_counter()
        dlg.rb_project.setChecked(True)
        dt = time.perf_counter() - t0
        assert dt < 0.3, f"switching to all roots blocked the UI for {dt:.2f} s"
        _wait_scan(qapp, dlg)
        assert len(_targets(dlg)) >= 2
        t0 = time.perf_counter()
        dlg.rb_root.setChecked(True); dlg.rb_project.setChecked(True)          # cached per scope
        assert time.perf_counter() - t0 < 0.3 and not dlg.scan_worker.isRunning()
    finally:
        pt.multispectral_image_data_groups.pop("R_big", None)
        pt.multispectral_root_names.remove("R_big")


def test_what_a_real_flir_frame_taught():
    """FLIR Duo Pro R (20221212_094602): FocalLength in IFD0, FocalPlaneXResolution
    10.88 px/mm for a 4000 px frame (a 368 mm 'sensor'), GPSTrack but no yaw, and
    GPSAltitude above sea level only."""
    from .. import canopy_finder_meta as M
    meta = {"lat": -2.93, "lon": -59.96, "alt_abs": 202.7, "focal": 8.0, "fp_xres": 10.88, "fp_unit": 4,
            "track": 322.66, "yaw": None, "alt_rel": None}
    assert M.sensor_width_mm(meta, 4000) is None, "an implausible sensor size is not used"
    assert M.exif_transform(meta, 4000, 3000)[0] is None, "no height above ground: needs the overlap"
    # with the frame's own measurement: its ground size and heading, not the GPS track
    tr, info = M.exif_transform(meta, 4000, 3000, calib={"gsd_m": 0.025, "yaw_deg": 95.0})
    assert tr is not None and not info["yaw_known"] and "overlap" in info["note"]
    assert abs(info["gsd_m"] - 0.025) < 1e-12
    g = CF.GeoRef(path="x", transform=tr, epsg=4326, crs_wkt=None, raw_w=4000, raw_h=3000, kind="exif")
    c, top = g.px_to_world([(2000, 1500), (2000, 0)])
    assert top[0] > c[0], "heading 95 deg: the top of the frame points (nearly) east"


def test_a_crown_on_no_data_is_refused(tmp_path):
    B = _world(300, seed=2)
    B[:, :150] = 0                                                     # mosaic edge: no data
    src = _write_geotiff(str(tmp_path / "edge.tif"), B, OX, OY, GSD)
    a = np.linspace(0, 2 * math.pi, 9)[:-1]
    P = np.column_stack((70 + 20 * np.cos(a), 150 + 20 * np.sin(a)))
    rec = {"points": P.tolist(), "coord_space": "image", "image_ref_size": {"w": 300, "h": 300}}
    with pytest.raises(ValueError, match="no-data"):
        CF.prepare_source(src, rec, {}, {})


# ───────────── round 3: GPS-only frames (no height / heading), several crowns, style ─────────────
def _flight_line(d, B, n=7, step_m=8.0, motion_deg=120.0, cam_yaw=30.0, jitter=1.0, seed=4):
    """Frames along a straight line (motion_deg) of a camera turned to cam_yaw,
    whose EXIF has ONLY a jittery GPS (like the FLIR Duo Pro R / MicaSense)."""
    from pyproj import Transformer
    from .. import canopy_finder_meta as M
    to_ll = Transformer.from_crs(32721, 4326, always_xy=True)
    rng = np.random.default_rng(seed)
    E0, N0 = OX + 50.0, OY - 60.0
    th = math.radians(motion_deg)
    out = []
    for k in range(n):
        E, N = E0 + k * step_m * math.sin(th), N0 + k * step_m * math.cos(th)
        p, g = _raw_frame(d, f"IMG_{k + 100:05d}", B, E, N, cam_yaw)
        lon, lat = to_ll.transform(E + rng.normal(0, jitter), N + rng.normal(0, jitter))
        M._put(p, {"lat": lat, "lon": lon, "alt_abs": 190.0, "alt_rel": None, "focal": None, "focal35": None,
                   "yaw": None, "track": None, "model": "TestCam", "full": True})
        out.append((p, g))
    return out


@pytest.fixture(scope="module")
def flight(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("canopy_flight"))
    B = _world(1300, seed=21)
    return d, B, _flight_line(d, B)


def test_a_gps_only_flight_is_calibrated_from_its_own_overlap(flight):
    from .. import canopy_finder_meta as M
    d, B, frames = flight
    p, g_true = frames[3]
    c = CF.calibrate_frame(p)
    assert c is not None, M.get_calibration("frame|" + os.path.normcase(os.path.abspath(p)))
    true_gsd = AGL * 13.2 / (FOCAL * RW)
    assert abs(c["gsd_m"] / true_gsd - 1) < 0.06, (c["gsd_m"], true_gsd)
    assert abs((c["yaw_deg"] - 30.0 + 180) % 360 - 180) < 3.0, c["yaw_deg"]
    fr = CF.frame_for(p)
    assert fr.kind == "exif" and "overlap" in fr.note
    # frames of the measured stretch share it
    assert M.get_calibration("frame|" + os.path.normcase(os.path.abspath(frames[2][0]))) is not None


def _band(d, name, size=(64, 48), lat=-3.0, steps=(0.5, 30.0, 0.5) + (8.0,) * 6):
    """The files of one band, `name`.format(shot), of shots along a line to the north. The GPS and the pictures (`shots`
    below: every step 100 px) disagree around the first shot, and agree 4 shots on."""
    from .. import canopy_finder_meta as M
    out = []
    for k in range(len(steps) + 1):
        out.append(os.path.join(d, name.format(100 + k)))
        tifffile.imwrite(out[-1], np.zeros(size[::-1], np.uint16))
        M._put(out[-1], {"lat": lat + sum(steps[:k]) / 110540.0, "lon": -60.0, "alt_abs": 190.0, "alt_rel": None,
                         "focal": None, "yaw": None, "track": None, "model": "TestCam", "full": True})
    return out


@pytest.fixture
def shots(tmp_path, monkeypatch):
    """(folder, the files of three bands of ten shots, the pairs of pictures registered so far, those that match badly)."""
    pairs, weak = [], set()

    def shift(a, b, cancel=None):
        pairs.append((os.path.basename(a), os.path.basename(b)))
        return (0.0, 100.0), 0.1 if pairs[-1] in weak else 0.9
    monkeypatch.setattr(CF, "_pair_shift", shift)
    d = str(tmp_path)
    return d, [_band(d, "IMG_{:04d}_%d.tif" % b) for b in (1, 2, 3)], pairs, weak


def test_the_bands_of_a_shot_are_measured_once(shots):
    """What was measured for one file of a shot serves the others, a failure too: that of the first shot here, which
    then borrows from the shots after it."""
    from concurrent.futures import ThreadPoolExecutor
    _d, bands, pairs, _weak = shots
    with ThreadPoolExecutor(3) as pool:                    # (at once, as the layers of an image are looked up)
        first = list(pool.map(CF.frame_for, [files[0] for files in bands]))
    assert len(pairs) == 3 + 6, pairs                      # (3 that fail, then those around the fifth shot)
    assert first[0].kind == "exif" and "borrowed" in first[0].note
    # a shot of the stretch it was borrowed from: known for every band, also where nothing may be measured
    later = [CF.frame_for(files[3], measure=False) for files in bands] + [CF.frame_for(files[3]) for files in bands]
    assert later[0].kind == "exif" and len(pairs) == 9
    for frames in (first, later):
        assert len({g.transform for g in frames}) == 1


def test_only_the_files_of_one_shot_share_what_was_measured(shots):
    """The same number in the name is not enough: another size (a thermal band) or another place is measured for itself,
    and what a file has of its own comes first."""
    from .. import canopy_finder_meta as M
    d, bands, pairs, _weak = shots
    own = CF.frame_for(bands[0][5])
    n = len(pairs)
    for other in (_band(d, "IMG_{:04d}_7.tif", size=(32, 24)), _band(d, "SET2_{:04d}_1.tif", lat=-4.0)):
        assert CF.frame_for(other[5], measure=False).kind == "pixel"
        assert CF.frame_for(other[5]).kind == "exif" and len(pairs) == 2 * n
        del pairs[n:]
    key = "frame|" + os.path.normcase(bands[1][5])
    M.put_calibration(key, {"gsd_m": 0.05, "yaw_deg": 0.0})
    assert CF.gsd_m(CF.frame_for(bands[1][5]), 32, 24)[0] == pytest.approx(0.05, rel=0.01)
    assert CF.frame_for(bands[0][5]).transform == own.transform and len(pairs) == n


def test_a_frame_beside_a_weak_pair_is_measured_once(shots):
    """Only the stretch before it can be measured: that is kept for the frame, and no other frame borrows it."""
    from .. import canopy_finder_meta as M
    _d, bands, pairs, weak = shots
    weak.update((f"IMG_0108_{b}.tif", f"IMG_0109_{b}.tif") for b in (1, 2, 3))
    found = [CF.frame_for(files[-1]) for files in bands + bands]
    assert len(pairs) == 3 and {g.transform for g in found} == {found[0].transform} and found[0].kind == "exif"
    assert M.frame_calibration(bands[0][-1]).get("gsd_m") is None


def test_an_orthomosaic_crown_is_found_in_gps_only_frames(flight, tmp_path):
    d, B, frames = flight
    ortho = _write_geotiff(str(tmp_path / "ortho.tif"), B, OX, OY, GSD)
    p, g_true = frames[3]
    c = g_true.world_to_px([g_true.px_to_world([(RW / 2, RH / 2)])[0]])[0]
    from pyproj import Transformer
    to_utm = Transformer.from_crs(4326, 32721, always_xy=True)
    lon, lat = g_true.px_to_world([(RW / 2 + 40, RH / 2 - 30)])[0]
    E, N = to_utm.transform(lon, lat)
    cx, cy = (E - OX) / GSD, (OY - N) / GSD
    a = np.linspace(0, 2 * math.pi, 13)[:-1]
    P = np.column_stack((cx + 35 * np.cos(a), cy + 30 * np.sin(a)))
    n = B.shape[0]
    rec = {"points": P.tolist(), "coord_space": "image", "image_ref_size": {"w": n, "h": n}}
    ctx = CF.prepare_source(ortho, rec, {}, {"method": "stackreg"})
    r = CF.find_in_target(ctx, p, {}, {"method": "stackreg"})
    truth = _truth_in(g_true, P)
    assert r.status == "found", (r.status, r.message)
    assert np.abs(np.asarray(r.raw_pts) - truth).max() < 3.0


def test_gps_written_as_zero_is_no_gps(tmp_path):
    from .. import canopy_finder_meta as M
    m = M._no_null_island({"lat": 0.0, "lon": 0.0})
    assert m["lat"] is None and m["lon"] is None
    p = str(tmp_path / "phenocam.jpg")
    cv2.imwrite(p, np.full((40, 60, 3), 128, np.uint8))
    M._put(p, {"lat": None, "lon": None, "full": True})
    assert M.positions([p]) == {}
    assert CF.frame_for(p, fetch_missing=False).kind == "pixel"


def test_several_crowns_in_one_run(geo_project, qapp, scene):
    from ..canopy_finder_dialog import existing_record
    pt, imgs = geo_project
    # a second crown on the source image
    a = np.linspace(0, 2 * math.pi, 13)[:-1]
    P2 = np.column_stack((330 + 30 * np.cos(a), 300 + 25 * np.sin(a)))
    n = scene.B.shape[0]
    pt.all_polygons["crown2"] = {imgs[0]: {"points": P2.tolist(), "coord_space": "image",
                                           "image_ref_size": {"w": n, "h": n}, "name": "crown2", "root": "1",
                                           "type": "polygon"}}
    pt._ensure_polygon_index() if hasattr(pt, "_ensure_polygon_index") else None
    try:
        pt._add_to_polygon_index("crown2", imgs[0])
    except Exception:
        pass
    dlg = pt.open_canopy_finder("crown", imgs[0])
    dlg.cb_browser.setChecked(False)
    dlg.cb_zoom.setChecked(True)
    _wait_scan(qapp, dlg)
    names = [dlg.group_list.item(i).data(0x0100) for i in range(dlg.group_list.count())]
    assert set(names) >= {"crown", "crown2"} and names[0] == "crown", names
    dlg.crowns.item("crown2").setSelected(True)             # (as a Ctrl+click does)
    assert set(dlg.selected_groups()) == {"crown", "crown2"}
    _run(qapp, dlg)
    by = {}
    for r, t, s in dlg.results:
        by.setdefault(t["group"], []).append((r.status, s))
    assert set(by) == {"crown", "crown2"} and all(st == "found" for g in by for st, _s in by[g]), by
    assert dlg.table.item(0, 0).text() in ("crown", "crown2")
    _k, rec2 = existing_record(pt, "crown2", imgs[1])
    assert rec2 is not None and np.abs(np.asarray(rec2["points"]) - scene.truth(P2)).max() < 1.0
    # every crown of the run is selected where it lies, and the viewer shows them together
    from ..canopy_finder_dialog import live_viewer_for, record_scene_polygon
    for fp in imgs[1:]:
        v = live_viewer_for(pt, fp)

        def _selected(v=v):
            return sorted(it.name for it in v.get_all_polygons() if it.isSelected())
        assert _pump(qapp, 4.0, lambda: _selected() == ["crown", "crown2"]), (os.path.basename(fp), _selected())
        seen = v.mapToScene(v.viewport().rect()).boundingRect()
        for g in ("crown", "crown2"):
            rec = existing_record(pt, g, fp)[1]
            box = record_scene_polygon(v, rec["points"], rec["image_ref_size"]).boundingRect()
            assert seen.contains(box.center()), (g, os.path.basename(fp))


def test_the_dialog_wears_the_image_editors_palette(geo_project, qapp):
    pt, imgs = geo_project
    dlg = pt.open_canopy_finder("crown", imgs[0])
    assert "#FFD700" in dlg.styleSheet() and "#006400" in dlg.styleSheet()
    # CanoPie's dark green and its tints only -- not the yellow-green of round 3
    for off in ("#9acd32", "#eef7d6", "#d9f0a3", "#d6e9b0"):
        assert off not in dlg.styleSheet().lower(), off
    assert dlg.btn_find.objectName() == "primary"


# ───────────── round 4: fast EXIF, no typed priors, the aligned crown stack ─────────────
def _jpg_with_gps(path, lat, lon, track=123.4, model="TestCam", size=(300, 400)):
    from PIL import Image
    im = Image.fromarray(np.random.default_rng(abs(hash(path)) % 2 ** 32).integers(0, 255, size + (3,),
                                                                                       dtype=np.uint8))
    ex = Image.Exif()
    ex[0x0110] = model

    def dms(v):
        v = abs(v)
        d = int(v); m = int((v - d) * 60); s_ = (v - d - m / 60.0) * 3600
        return (float(d), float(m), round(s_, 4))
    ex[0x8825] = {1: "S" if lat < 0 else "N", 2: dms(lat), 3: "W" if lon < 0 else "E", 4: dms(lon),
                  6: 190.5, 0x0E: "T", 0x0F: float(track)}
    im.save(path, exif=ex, quality=85)
    return path


def test_the_header_reader_gives_what_the_whole_file_gives(tmp_path):
    import exifread
    from .. import canopy_finder_meta as M
    p = _jpg_with_gps(str(tmp_path / "a.jpg"), -2.9296, -59.9750, track=45.5)
    head = M._head_meta(p)
    with open(p, "rb") as f:
        whole = M._meta_from_tags(exifread.process_file(f, details=False), b"")
    for k in ("lat", "lon", "alt_abs", "track", "model"):
        assert head[k] == whole[k], (k, head[k], whole[k])
    assert abs(head["lat"] + 2.9296) < 1e-6 and abs(head["lon"] + 59.975) < 1e-6 and head["track"] == 45.5


def test_reading_gps_runs_in_threads_and_keeps_every_file(tmp_path, monkeypatch):
    from .. import canopy_finder_meta as M
    paths = [_jpg_with_gps(str(tmp_path / f"f_{i:05d}.jpg"), -2.93 - i * 1e-5, -59.97, size=(40, 60))
             for i in range(300)]
    monkeypatch.setattr(M, "_exiftool", lambda: None)
    t0 = time.perf_counter()
    pos = M.positions(paths)
    assert len(pos) == 300
    assert all(abs(pos[p][0] - (-2.93 - i * 1e-5)) < 1e-7 for i, p in enumerate(paths))
    assert time.perf_counter() - t0 < 20


def test_the_scan_lists_the_nearest_frames_without_measuring_them(flight, monkeypatch):
    from ..canopy_finder_dialog import classify_targets
    d, B, frames = flight
    ortho = _write_geotiff(os.path.join(d, "scan_ortho.tif"), B, OX, OY, GSD)
    n = B.shape[0]
    a = np.linspace(0, 2 * math.pi, 9)[:-1]
    P = np.column_stack((700 + 30 * np.cos(a), 600 + 30 * np.sin(a)))
    rec = {"points": P.tolist(), "coord_space": "image", "image_ref_size": {"w": n, "h": n}}

    def boom(*a, **k):
        raise AssertionError("the scan must not calibrate frames")
    monkeypatch.setattr(CF, "calibrate_frame", boom)
    monkeypatch.setattr(CF, "_borrowed_calibration", boom)
    targets = [{"fp": p, "root": "f", "project": None, "external": True} for p, _g in frames]
    t0 = time.perf_counter()
    items, summary, kind = classify_targets(ortho, rec, {}, targets, {"k": 3})
    assert time.perf_counter() - t0 < 5
    assert kind == "geotiff" and len(items) == 3 and all(ok for _t, _s, ok in items)
    assert "nearest #1" in items[0][1]


def test_the_removed_settings_are_gone(geo_project, qapp):
    pt, imgs = geo_project
    dlg = pt.open_canopy_finder("crown", imgs[0])
    cfg = dlg.cfg()
    for k in ("default_agl_m", "default_sensor_mm", "scale_range_exif"):
        assert k not in cfg
    assert not hasattr(dlg, "agl") and not hasattr(dlg, "sensor") and not hasattr(dlg, "cb_flight")
    assert "flight" not in dlg._scan_opts()
    assert (cfg["scale_min_exif"], cfg["scale_max_exif"]) == (0.7, 1.4)
    assert dlg.method.currentData() == "stackreg"


@pytest.mark.parametrize("bias", [0.8, 1.25])
def test_a_biased_ground_size_is_still_found(flight, tmp_path, monkeypatch, bias):
    """A frame whose measured ground size is 20 % too small or 25 % too large
    (the bias the palm test showed breaking the old +-15 % scale search)."""
    from pyproj import Transformer
    d, B, frames = flight
    p, g_true = frames[3]
    true_gsd = AGL * 13.2 / (FOCAL * RW)
    monkeypatch.setattr(CF, "calibrate_frame",
                        lambda path, cancel=None, span=3: {"gsd_m": true_gsd * bias, "yaw_deg": 30.0})
    ortho = _write_geotiff(str(tmp_path / "ortho.tif"), B, OX, OY, GSD)
    to_utm = Transformer.from_crs(4326, 32721, always_xy=True)
    lon, lat = g_true.px_to_world([(RW / 2 + 40, RH / 2 - 30)])[0]
    E, N = to_utm.transform(lon, lat)
    cx, cy = (E - OX) / GSD, (OY - N) / GSD
    a = np.linspace(0, 2 * math.pi, 13)[:-1]
    P = np.column_stack((cx + 35 * np.cos(a), cy + 30 * np.sin(a)))
    n = B.shape[0]
    rec = {"points": P.tolist(), "coord_space": "image", "image_ref_size": {"w": n, "h": n}}
    ctx = CF.prepare_source(ortho, rec, {}, {})
    r = CF.find_in_target(ctx, p, {}, {})
    assert r.status == "found", (r.status, r.message)
    assert np.abs(np.asarray(r.raw_pts) - _truth_in(g_true, P)).max() < 3.0


@pytest.mark.parametrize("rotate", [0, 90])
def test_the_aligned_crops_show_the_source_crown(scene, tmp_path, rotate):
    """Each target resampled over the source crown window at its own
    resolution: the same pixels as the source on the crown (within
    interpolation, once the source is brought to the target's pixel size) --
    also from a rotated source frame."""
    n = scene.B.shape[0]
    ax = {"rotate": rotate} if rotate else {}
    e = np.asarray(CF.G.forward_np(CF.G.frame_plan(ax, n, n)[0], scene.P)) if rotate else scene.P
    rec = {"points": e.tolist(), "coord_space": "image", "image_ref_size": {"w": n, "h": n}}
    ctx = CF.prepare_source(scene.src, rec, ax, {"method": "stackreg"})
    r = CF.find_in_target(ctx, scene.tgt, {}, {"method": "stackreg"})
    assert r.status == "found"
    d, files = CF.export_crowns(ctx, [r], str(tmp_path))
    src_sq = tifffile.imread(next(f for f in files if "_SOURCE_" in f and f.endswith(".tif"))).astype(np.float32)
    al_f = next(f for f in files if "_01_" in f and f.endswith(".tif"))
    al = tifffile.imread(al_f).astype(np.float32)
    src_at_t = cv2.resize(src_sq, (al.shape[1], al.shape[0]), interpolation=cv2.INTER_AREA)
    cm = cv2.resize(ctx.cmask.astype(np.uint8), (al.shape[1], al.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    cm = cv2.erode(cm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    # the target is 0.8 x + 20 of the source (other light): undo it and compare on the crown
    ok = cm & np.isfinite(al).all(axis=2)
    assert ok.sum() > 0.9 * cm.sum()
    diff = np.abs((al[ok] - 20.0) / 0.8 - src_at_t[ok])
    assert np.median(diff) < 8.0, np.median(diff)
    if rotate:
        assert 34264 in tifffile.TiffFile(al_f).pages[0].tags, "a rotated source frame: a ModelTransformation"


def test_rejected_images_are_left_out_of_the_export(geo_project, qapp):
    """Reject in the browser used to remove the tile only: the export still
    wrote the image. A re-export after a reject also drops its earlier file."""
    pt, imgs = geo_project
    dlg = pt.open_canopy_finder("crown", imgs[0])
    dlg.cb_browser.setChecked(True)
    _run(qapp, dlg)
    assert dlg.ex_dir.text() == os.path.join(pt.project_folder, "canopy_exports")
    dlg.ex_format.setCurrentIndex(dlg.ex_format.findData("tif"))
    (d,) = dlg.export(quiet=True)
    assert os.path.dirname(d) == os.path.join(pt.project_folder, "canopy_exports")
    assert sorted(x["image"] for x in _meta(d)) == sorted(os.path.basename(p) for p in imgs)
    b = dlg.browser
    e = next(x for x in b.entries if x["kind"] == "target" and x["fp"] == imgs[2])
    b._reject(e)
    row = e["row"]
    assert dlg.is_rejected(row) and dlg.table.item(row, 7).text() == "rejected"
    assert all(x["fp"] != imgs[2] for x in b.entries)
    (d2,) = dlg.export(quiet=True)
    assert d2 == d
    names = [x["image"] for x in _meta(d)]
    assert os.path.basename(imgs[2]) not in names and len(names) == 2
    assert not any(os.path.splitext(os.path.basename(imgs[2]))[0] in f for f in os.listdir(d))
    assert sorted(f for f in os.listdir(d) if os.path.isfile(os.path.join(d, f)) and f.endswith(".tif")) == \
        sorted(f for f in os.listdir(d) if f.endswith(".tif")) and len([f for f in os.listdir(d) if f.endswith(".tif")]) == 2
    assert len(os.listdir(os.path.join(d, "polygons"))) == 2                 # the rejected image's polygon is gone
    # the table restores it
    dlg.set_rejected(row, False)
    assert any(x["fp"] == imgs[2] for x in b.entries)
    dlg.ex_format.setCurrentIndex(dlg.ex_format.findData("jpg"))
    (d3,) = dlg.export(quiet=True)
    assert len([f for f in os.listdir(d3) if f.endswith(".jpg")]) == 3
    assert not [f for f in os.listdir(d3) if f.endswith(".tif")]       # the earlier tif export replaced


# ───────────── round 5: a reusable EXIF cache, several folders, searches in parallel ─────────────
def test_the_exif_cache_is_kept_per_folder_and_reused(tmp_path, monkeypatch):
    """A folder read once is not read again -- next session, from any project --
    and nothing is written beside the images."""
    from .. import canopy_finder_meta as M
    d = tmp_path / "flight_a"
    d.mkdir()
    paths = [_jpg_with_gps(str(d / f"g_{i:03d}.jpg"), -2.93 - i * 1e-5, -59.97, size=(40, 60)) for i in range(20)]
    monkeypatch.setattr(M, "_exiftool", lambda: None)
    pos1 = M.positions(paths)
    assert len(pos1) == 20
    M.save()
    assert any(f.endswith("_flight_a.json") for f in os.listdir(M.shared_cache_dir()))
    assert sorted(os.listdir(d)) == sorted(os.path.basename(p) for p in paths)
    # a new session: nothing in memory, and reading a file is an error
    nd = os.path.normcase(os.path.abspath(str(d)))
    for k in [k for k in M._MEM if os.path.dirname(k) == nd]:
        del M._MEM[k]
    M._LOADED.discard(nd)

    def boom(*a, **k):
        raise AssertionError("the folder was read again")
    monkeypatch.setattr(M, "_head_meta", boom)
    assert M.positions(paths) == pos1
    # a changed file is read again (its stamp no longer matches)
    monkeypatch.undo()
    monkeypatch.setattr(M, "_exiftool", lambda: None)
    time.sleep(0.05)
    _jpg_with_gps(paths[0], -3.0, -60.0, size=(40, 60))
    M._DIRSTAT.clear()
    assert abs(M.positions(paths[:1])[paths[0]][0] + 3.0) < 1e-6


def test_each_folder_gets_its_own_nearest_frames(flight, tmp_path):
    """Two flights over the same crown: k nearest from EACH folder, not k overall."""
    import shutil
    from .. import canopy_finder_meta as M
    from ..canopy_finder_dialog import classify_targets
    d, B, frames = flight
    d2 = tmp_path / "flight_b"
    d2.mkdir()
    targets = []
    for p, _g in frames:
        q = str(d2 / os.path.basename(p))
        shutil.copyfile(p, q)
        m = dict(M.get_meta(p, full=False))
        m.pop("stamp", None)
        m["lat"] += 2e-6                       # the second flight a little off
        M._put(q, m)
        targets += [{"fp": p, "root": "a", "project": None, "external": True},
                    {"fp": q, "root": "b", "project": None, "external": True}]
    ortho = _write_geotiff(str(tmp_path / "ortho.tif"), B, OX, OY, GSD)
    n = B.shape[0]
    a = np.linspace(0, 2 * math.pi, 9)[:-1]
    P = np.column_stack((700 + 30 * np.cos(a), 600 + 30 * np.sin(a)))
    rec = {"points": P.tolist(), "coord_space": "image", "image_ref_size": {"w": n, "h": n}}
    items, summary, kind = classify_targets(ortho, rec, {}, targets, {"k": 2})
    dirs = [os.path.normcase(os.path.dirname(t["fp"])) for t, _s, ok in items if ok]
    assert len(dirs) == 4 and dirs.count(os.path.normcase(str(d2))) == 2, dirs
    assert any("[flight_b]" in st for _t, st, _ok in items)
    assert "2 folders" in summary, summary
    # the same frames, nearest first, in each flight
    names = lambda folder: [os.path.basename(t["fp"]) for t, _s, _ok in items
                            if os.path.normcase(os.path.dirname(t["fp"])) == folder]
    assert names(os.path.normcase(str(d2))) == names(os.path.normcase(os.path.abspath(d)))


def test_several_folders_searched_in_parallel_give_the_sequential_result(geo_project, qapp, scene, tmp_path):
    import shutil
    from ..canopy_finder_dialog import image_folders_under, search_workers
    pt, imgs = geo_project
    parent = tmp_path / "flights"
    for f in ("day1", "day2"):
        (parent / f).mkdir(parents=True)
        for k in range(2):
            shutil.copyfile(scene.tgt, parent / f / f"{f}_{k}.tif")
    (parent / "notes").mkdir()
    (parent / "notes" / "readme.txt").write_text("no images")
    folders = image_folders_under(str(parent))
    assert [os.path.basename(f) for f in folders] == ["day1", "day2"]
    dlg = pt.open_canopy_finder("crown", imgs[0])
    dlg.cb_browser.setChecked(False)
    assert dlg.workers.value() == search_workers() and 1 <= search_workers() <= 8
    dlg.add_folders(folders)
    _wait_scan(qapp, dlg)
    assert len(_targets(dlg)) == 4
    runs = {}
    old_cv = cv2.getNumThreads()
    for w in (1, 4):
        dlg.workers.setValue(w)
        assert dlg.cfg()["workers"] == w
        _run(qapp, dlg)
        assert cv2.getNumThreads() == old_cv            # OpenCV's own pool is given back
        runs[w] = {os.path.normcase(t["fp"]): (r.status, s, np.asarray(r.raw_pts))
                   for r, t, s in dlg.results}
    assert len(runs[1]) == 4 and set(runs[1]) == set(runs[4])
    for fp, (st, sv, pts) in runs[1].items():
        assert st == "found" and sv == "external", (fp, st, sv)
        assert runs[4][fp][0] == st and np.abs(runs[4][fp][2] - pts).max() < 1e-6
    for f in folders:                                   # read only
        assert not any(x.endswith("_polygons.json") for x in os.listdir(f))
    dlg.ext_list.item(0).setSelected(True)
    dlg._remove_folders()
    assert dlg._ext_paths == folders[1:]
    _wait_scan(qapp, dlg)
    assert len(_targets(dlg)) == 2


def _forget_calibrations(folder):
    from .. import canopy_finder_meta as M
    nd = os.path.normcase(os.path.abspath(folder))
    with M._LOCK:
        for k in [k for k in M._CALIB if nd in k]:
            del M._CALIB[k]
        M._DIRTY_DIRS.add(nd)
    M.save()                    # the worker processes read the cache file: forget there too


def test_a_frozen_build_searches_in_threads(monkeypatch):
    import sys
    assert CF.processes_available()
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert not CF.processes_available()
    with pytest.raises(RuntimeError):
        CF.ProcessSearch(2)


def test_worker_processes_load_only_the_finder_at_low_priority():
    import sys
    from .. import canopy_finder_meta as M
    main = sys.modules["__main__"].__dict__
    before = (main.get("__file__"), main.get("__spec__", "absent"))
    pool = CF.ProcessSearch(2)
    try:
        info = pool.submit(CF._process_probe).result(timeout=180)
    finally:
        pool.close()
    assert (main.get("__file__"), main.get("__spec__", "absent")) == before
    assert info["pid"] != os.getpid()
    assert not info["qt"] and not info["app"], info           # not the app, not Qt
    assert info["cv_threads"] == 1
    assert os.path.normcase(info["cache"]) == os.path.normcase(M.shared_cache_dir())
    if os.name == "nt":
        assert info["priority"] == 0x4000                     # BELOW_NORMAL_PRIORITY_CLASS
        # a search thread here too (and the shared ctypes functions are left alone)
        import ctypes
        import threading
        seen = []

        def th():
            seen.append(CF.lower_priority())
            k = CF._kernel32()
            seen.append(k.GetThreadPriority(k.GetCurrentThread()))
        t = threading.Thread(target=th)
        t.start()
        t.join()
        assert seen == [True, -1]
        assert ctypes.windll.kernel32.GetCurrentProcess.restype is ctypes.c_int


def test_a_flight_measured_in_the_processes_is_measured_as_here(flight):
    d, B, frames = flight
    p = frames[3][0]
    _forget_calibrations(d)
    here = CF.calibrate_frame(p)
    pool = CF.ProcessSearch(3)
    try:
        _forget_calibrations(d)
        with CF.pair_shifts_with(pool.pair_shifts):
            there = CF.calibrate_frame(p)
        # a pool that stopped: its pairs are registered here, not cached as a failure
        pool.close()
        _forget_calibrations(d)
        with CF.pair_shifts_with(pool.pair_shifts):
            after = CF.calibrate_frame(p)
    finally:
        pool.close()
    assert here and there and after
    for k in ("gsd_m", "yaw_deg"):
        assert abs(here[k] - there[k]) < 1e-9 and abs(here[k] - after[k]) < 1e-9, (k, here, there, after)


def test_gps_only_frames_give_the_same_crowns_with_one_or_four_workers(flight, tmp_path, qapp):
    """Measured in a fixed order (nearest first, per folder) and searched in
    worker processes: the same answer as one search after another."""
    from PyQt5 import QtCore
    from pyproj import Transformer
    from ..canopy_finder_dialog import CanopyFindWorker
    d, B, frames = flight
    ortho = _write_geotiff(str(tmp_path / "ortho.tif"), B, OX, OY, GSD)
    g3 = frames[3][1]
    to_utm = Transformer.from_crs(4326, 32721, always_xy=True)
    lon, lat = g3.px_to_world([(RW / 2 + 40, RH / 2 - 30)])[0]
    E, N = to_utm.transform(lon, lat)
    cx, cy = (E - OX) / GSD, (OY - N) / GSD
    a = np.linspace(0, 2 * math.pi, 13)[:-1]
    P = np.column_stack((cx + 35 * np.cos(a), cy + 30 * np.sin(a)))
    n = B.shape[0]
    rec = {"points": P.tolist(), "coord_space": "image", "image_ref_size": {"w": n, "h": n}}
    targets = [{"fp": p, "root": "f", "project": None, "external": True, "ax": {}} for p, _g in frames[1:6]]
    runs = {}
    for w in (1, 4):
        _forget_calibrations(d)
        got = []
        wk = CanopyFindWorker(ortho, [{"group": "c", "rec": rec, "targets": targets}], {}, {"workers": w})
        wk.result.connect(lambda r, t: got.append((t["fp"], r)), QtCore.Qt.DirectConnection)
        wk.run()
        assert wk.used_processes == (4 if w == 4 else 0)
        runs[w] = dict(got)
    assert set(runs[1]) == set(runs[4]) and len(runs[1]) == 5
    assert sum(r.status == "found" for r in runs[1].values()) >= 3
    for fp, r in runs[1].items():
        q = runs[4][fp]
        assert q.status == r.status, (fp, r.status, q.status)
        if r.raw_pts is not None:
            assert np.abs(np.asarray(q.raw_pts) - np.asarray(r.raw_pts)).max() < 1e-3   # float order
    p3 = frames[3][0]
    assert np.abs(np.asarray(runs[4][p3].raw_pts) - _truth_in(g3, P)).max() < 3.0


def test_a_plain_tiff_is_not_opened_again_to_look_for_a_georeference(scene, tmp_path, monkeypatch):
    import shutil
    from ..canopy_finder_dialog import classify_targets
    d = tmp_path / "ir"
    d.mkdir()
    for k in range(4):
        tifffile.imwrite(str(d / f"IR_{k}.tiff"), np.full((20, 30), 7 + k, np.uint16))
    shutil.copyfile(scene.tgt, d / "geo.tif")
    targets = [{"fp": str(p), "root": "ir", "project": None, "external": True} for p in sorted(d.iterdir())]
    items1, _s, _k = classify_targets(scene.src, scene.record(), {}, targets, {"k": 5})
    opened = []
    real = CF.georef
    monkeypatch.setattr(CF, "georef", lambda p: opened.append(os.path.basename(p)) or real(p))
    items2, _s, _k = classify_targets(scene.src, scene.record(), {}, targets, {"k": 5})
    assert "geo.tif" in opened and not [o for o in opened if o.startswith("IR_")], opened
    assert [(t["fp"], st, ok) for t, st, ok in items1] == [(t["fp"], st, ok) for t, st, ok in items2]


# ───────────── round 6: replace in the viewer, folding sections, rotated browser tiles ─────────────
def _drawn_outlines(v, group):
    out = []
    for p in v.polygons:
        it = p.get("item")
        if getattr(it, "name", None) == group and it.scene() is v.scene():
            poly = it.polygon
            out.append(np.array([[it.mapToScene(poly[i]).x(), it.mapToScene(poly[i]).y()]
                                 for i in range(poly.count())]))
    return out


def _scene_pts(v, rec):
    from ..canopy_finder_dialog import record_scene_polygon
    q = record_scene_polygon(v, rec["points"], rec["image_ref_size"])
    return np.array([[p.x(), p.y()] for p in q])


def test_a_replaced_crown_replaces_the_outline_in_the_viewer(geo_project, qapp, scene):
    """A crown already drawn in the viewer: the found one replaces it there too
    (load_polygons skips a group the viewer already shows -- the old outline
    stayed on screen)."""
    from ..canopy_finder_dialog import existing_record, live_viewer_for
    pt, imgs = geo_project
    n = scene.B.shape[0]
    wrong = [[20, 20], [80, 20], [80, 80], [20, 80]]
    for fp in imgs[1:]:
        pt.all_polygons["crown"][fp] = {"points": wrong, "coord_space": "image", "image_ref_size": {"w": n, "h": n},
                                        "name": "crown", "root": "1", "type": "polygon"}
        pt._add_to_polygon_index("crown", fp)
        pt._mark_polygon_dirty("crown", fp)
    pt._flush_dirty_polygons()
    for fp in imgs[1:]:
        v = live_viewer_for(pt, fp)
        pt._schedule_polygons_for_viewer(v, v.image_data, delay_ms=0)
    _pump(qapp, 1.5)
    assert all(len(_drawn_outlines(live_viewer_for(pt, fp), "crown")) == 1 for fp in imgs[1:])
    dlg = pt.open_canopy_finder("crown", imgs[0])
    dlg.cb_browser.setChecked(False)
    dlg.cb_replace.setChecked(True)
    _run(qapp, dlg)
    assert [s_ for _r, _t, s_ in dlg.results] == ["replaced", "replaced"]
    _pump(qapp, 1.5)
    truth = scene.truth()
    for fp in imgs[1:]:
        _k, rec = existing_record(pt, "crown", fp)
        assert np.abs(np.asarray(rec["points"]) - truth).max() < 1.0
        v = live_viewer_for(pt, fp)
        got = _drawn_outlines(v, "crown")
        want = _scene_pts(v, rec)
        assert len(got) == 1 and got[0].shape == want.shape and np.abs(got[0] - want).max() < 1.0
    # the record survives the viewer's next save pass (no "deleted by the user" purge)
    pt.update_all_polygons() if hasattr(pt, "update_all_polygons") else None
    assert all(existing_record(pt, "crown", fp)[1] is not None for fp in imgs[1:])


def test_the_dialog_sections_fold(geo_project, qapp):
    pt, imgs = geo_project
    dlg = pt.open_canopy_finder("crown", imgs[0])
    dlg.show()
    secs = (dlg.sec_crowns, dlg.sec_targets, dlg.sec_reg, dlg.sec_found)
    try:
        # what to search and where is open; the settings start folded
        for sec in (dlg.sec_crowns, dlg.sec_targets):
            assert sec.is_open() and sec.body.isVisible() and sec.title().startswith("▾")
        for sec in (dlg.sec_dsm, dlg.sec_reg, dlg.sec_found):
            assert not sec.is_open() and not sec.body.isVisible() and sec.title().startswith("▸")
        assert dlg.cfg()["min_ncc"] == dlg.min_score.value()          # folded settings still apply
        dlg.sec_reg.set_open(True)
        qapp.processEvents()
        h_open = dlg.sec_reg.sizeHint().height()
        dlg.sec_reg.set_open(False)
        qapp.processEvents()
        assert not dlg.sec_reg.body.isVisible() and dlg.sec_reg.title().startswith("▸")
        assert dlg.sec_reg.sizeHint().height() < h_open / 3
        assert dlg.cfg()["min_ncc"] == dlg.min_score.value()          # folded settings still apply
        dlg.sec_reg.set_open(True)
        qapp.processEvents()
        assert dlg.sec_reg.body.isVisible() and dlg.method.isEnabled()
        # a control disabled by the method stays disabled after unfolding
        dlg.method.setCurrentIndex(dlg.method.findData("geo"))
        assert not dlg.radius.isEnabled()
        dlg.sec_reg.set_open(False); dlg.sec_reg.set_open(True)
        assert not dlg.radius.isEnabled() and dlg.method.isEnabled()
        dlg.method.setCurrentIndex(dlg.method.findData("stackreg"))
        assert dlg.radius.isEnabled()
        # remembered, either way
        from ..canopy_finder_dialog import Section
        dlg.sec_targets.set_open(False)
        assert not Section("Search in").is_open()
        dlg.sec_found.set_open(True)
        assert Section("When found", folded=True).is_open()
    finally:
        for sec in (dlg.sec_crowns, dlg.sec_targets):
            sec.set_open(True)
        for sec in (dlg.sec_dsm, dlg.sec_reg, dlg.sec_found):
            sec.set_open(False)


def test_the_dialog_fits_a_laptop_screen(geo_project, qapp):
    """It was 1,665 px wide at least (a 90-character file name in the source
    box, six controls on one row, two sections side by side) and grew with
    every section. Now the sections scroll inside a window that stays small."""
    pt, imgs = geo_project
    dlg = pt.open_canopy_finder("crown", imgs[0])
    long_name = "AV320250226t180418_010_RFL_OBS_stacked_STACKED_HM_mosaicCoeffs_twostage_bands_ALL.tif"
    dlg.source_combo.addItem(long_name, long_name)
    dlg.show()
    qapp.processEvents()
    try:
        assert dlg.minimumSizeHint().width() <= 700, dlg.minimumSizeHint()
        assert dlg.width() <= 800 and dlg.height() <= 720, dlg.size()
        size = dlg.size()
        for sec in (dlg.sec_dsm, dlg.sec_reg, dlg.sec_found):
            sec.set_open(True)
        for _ in range(4):
            qapp.processEvents()
        assert dlg.size() == size, "unfolding sections must not grow the window"
        assert dlg.minimumSizeHint().width() <= 700
        assert dlg.table.height() >= 80, "the results stay visible with every section open"
    finally:
        for sec in (dlg.sec_dsm, dlg.sec_reg, dlg.sec_found):
            sec.set_open(False)


def _drag(view, p0, p1, steps=6):
    from PyQt5 import QtCore, QtGui, QtWidgets
    from PyQt5.QtTest import QTest
    vp = view.viewport()
    QTest.mousePress(vp, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, p0)
    for k in range(1, steps + 1):
        p = QtCore.QPoint(int(round(p0.x() + (p1.x() - p0.x()) * k / steps)),
                          int(round(p0.y() + (p1.y() - p0.y()) * k / steps)))
        ev = QtGui.QMouseEvent(QtCore.QEvent.MouseMove, QtCore.QPointF(p), QtCore.QPointF(vp.mapToGlobal(p)),
                               QtCore.Qt.NoButton, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
        QtWidgets.QApplication.sendEvent(vp, ev)
    QTest.mouseRelease(vp, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, p1)


@pytest.mark.parametrize("deg", [90, 35])
def test_a_crown_moved_in_a_rotated_browser_tile_lands_on_the_image(geo_project, qapp, deg):
    """The tile view turns, the image does not: a drag to the RIGHT on screen in
    a tile turned 90 deg moves the crown along the image's y axis, and the record
    (and the grid viewer) get exactly that move."""
    from PyQt5 import QtCore
    from ..canopy_finder_dialog import existing_record, live_viewer_for
    pt, imgs = geo_project
    dlg = pt.open_canopy_finder("crown", imgs[0])
    dlg.cb_browser.setChecked(True)
    _run(qapp, dlg)
    b = dlg.browser
    b.cols.setValue(1); b.rows.setValue(1)
    b.set_page(1)
    tile = b.tiles[0][0]
    fp = tile.entry["fp"]
    with open(fp, "rb") as f:
        file_before = f.read()
    _pump(qapp, 0.3)                       # the tile's first fit
    s0 = tile.view_scale()
    tile.set_view_rotation(deg)
    _pump(qapp, 0.2)
    assert abs(tile.view_scale() - s0) < 1e-6 * s0 and abs(tile.view_rotation() - deg) < 1e-9
    before = np.asarray(tile.entry["pts"], np.float64).copy()
    c = tile.poly_item.mapToScene(tile.poly_item.boundingRect().center())
    p0 = tile.mapFromScene(c)
    p1 = p0 + QtCore.QPoint(40, 0)
    want = tile.mapToScene(p1) - tile.mapToScene(p0)                 # the drag in image pixels
    _drag(tile, p0, p1)
    _pump(qapp, 0.3)
    moved = np.asarray(tile.entry["pts"], np.float64) - before
    assert np.allclose(moved, moved[0]), "the crown must move as a whole"
    assert np.abs(moved[0] - (want.x(), want.y())).max() < 1.0, (moved[0], want)
    if deg == 90:
        assert abs(moved[0][1]) > 5 * abs(moved[0][0])              # screen-right = image y
    g = CF.frame_for(fp, fetch_missing=False)
    pts, _ref, _ = CF.raw_to_record(tile.entry["pts"], {}, g.raw_w, g.raw_h)
    _k, rec = existing_record(pt, "crown", fp)
    assert np.abs(np.asarray(rec["points"]) - np.asarray(pts)).max() < 1e-9
    _pump(qapp, 1.0)
    v = live_viewer_for(pt, fp)
    got = _drawn_outlines(v, "crown")
    assert len(got) == 1 and np.abs(got[0] - _scene_pts(v, rec)).max() < 1.0
    with open(fp, "rb") as f:
        assert f.read() == file_before                               # the image is never rotated
    # rotation survives paging; sync zoom compares true scales
    b.set_page(0); b.set_page(1)
    assert abs(b.tiles[0][0].view_rotation() - deg) < 1e-9
    b.cols.setValue(3)
    t0, t1 = b.tiles[0][0], b.tiles[1][0]
    t1.set_view_rotation(deg)
    t0.scale(2.0, 2.0)
    b._on_view_changed(t0)
    assert abs(t0.ground_state()[0] - t1.ground_state()[0]) < 1e-6


@pytest.mark.parametrize("method", ["stackreg", "exhaustive"])
def test_a_mosaic_with_no_data_under_the_crown_does_not_hold_it(scene, tmp_path, method):
    """pasta (10): two mosaics hold no data where the crown projects. StackReg
    reported score -1, the exhaustive search 'found' a patch 25 m away."""
    from ..shapefile_io import get_geotiff_transform
    arr = tifffile.imread(scene.tgt)
    T = scene.truth()
    x0, y0 = np.floor(T.min(axis=0)).astype(int) - 25
    x1, y1 = np.ceil(T.max(axis=0)).astype(int) + 25
    arr = arr.copy()
    arr[max(0, y0):y1, max(0, x0):x1] = 0
    tr, _wkt = get_geotiff_transform(scene.tgt)
    p = _write_geotiff(str(tmp_path / "gap.tif"), arr, tr[0], tr[3], tr[1], -tr[5])
    ctx = CF.prepare_source(scene.src, scene.record(), {}, {"method": method})
    r = CF.find_in_target(ctx, p, {}, {"method": method})
    assert r.status == "outside_footprint" and "no data under the crown" in r.message, (r.status, r.score, r.message)
    ok = CF.find_in_target(ctx, scene.tgt, {}, {"method": method})
    assert ok.status == "found"


def test_several_crowns_from_different_roots_from_the_polygon_manager(tmp_path, qapp, scene):
    """Crowns selected together in the polygon manager, each on an image of a
    different root: each is searched from its own image in every root, and the
    export writes one folder per crown."""
    import shutil
    from PyQt5 import QtWidgets
    from ..canopy_finder_dialog import existing_record
    from ..project_tab import ProjectTab
    d = tmp_path / "proj2"
    d.mkdir()
    imgs = []
    for name, srcp in (("a_src.tif", scene.src), ("b_tgt.tif", scene.tgt), ("c_tgt.tif", scene.tgt)):
        p = str(tmp_path / name)
        shutil.copyfile(srcp, p)
        imgs.append(p.replace("\\", "/"))
    n = scene.B.shape[0]
    a = np.linspace(0, 2 * math.pi, 13)[:-1]
    P2 = np.column_stack((330 + 30 * np.cos(a), 300 + 25 * np.sin(a)))
    T2 = scene.truth(P2)                                     # crown2 drawn on c_tgt (root R2)
    m = scene.m
    data = {"project_name": "two", "mode": "rgb_only", "root_offset": 0, "current_root_index": 0,
            "root_coordinates": {}, "rgb_folder_path": str(tmp_path), "batch_size": 2,
            "multispectral_root_names": ["R1", "R2"],
            "multispectral_image_data_groups": {"R1": imgs[:2], "R2": imgs[2:]},
            "all_polygons": {"crown": {imgs[0]: dict(scene.record(), name="crown", root="1")},
                             "crown2": {imgs[2]: {"points": T2.tolist(), "coord_space": "image",
                                                  "image_ref_size": {"w": m, "h": m}, "name": "crown2",
                                                  "root": "2", "type": "polygon"}}}}
    json.dump(data, open(d / "project.json", "w", encoding="utf-8"))
    tabs = QtWidgets.QTabWidget()
    pt = ProjectTab("two", tabs)
    pt.load_project(str(d))
    _pump(qapp, 10.0, lambda: len(pt.viewer_widgets) == 2 and all(
        getattr(w["viewer"], "_image", None) is not None for w in pt.viewer_widgets))
    try:
        pm = pt.polygon_manager
        pm.find_canopy_for_groups(["crown", "crown2"])
        dlg = pt._canopy_finder_dialog
        assert dlg.crown_source("crown") == imgs[0] and dlg.crown_source("crown2") == imgs[2]
        assert set(dlg.selected_groups()) == {"crown", "crown2"} and dlg.rb_project.isChecked()
        labels = [dlg.group_list.item(i).text() for i in range(dlg.group_list.count())]
        assert any(l.startswith("crown2") and "c_tgt.tif" in l for l in labels), labels
        dlg.cb_browser.setChecked(False)
        _run(qapp, dlg)
        by = {}
        for r, t, s_ in dlg.results:
            by.setdefault(t["group"], {})[os.path.basename(t["fp"])] = (r.status, r)
        assert set(by["crown"]) == {"b_tgt.tif", "c_tgt.tif"}, by["crown"].keys()
        assert set(by["crown2"]) == {"a_src.tif", "b_tgt.tif"}, by["crown2"].keys()
        assert all(st == "found" for g in by for st, _r in by[g].values()), by
        assert np.abs(np.asarray(by["crown2"]["a_src.tif"][1].raw_pts) - P2).max() < 1.0
        assert np.abs(np.asarray(by["crown"]["c_tgt.tif"][1].raw_pts) - scene.truth()).max() < 1.0
        _k, rec = existing_record(pt, "crown2", imgs[0])          # saved on the other root's image
        assert rec is not None and np.abs(np.asarray(rec["points"]) - P2).max() < 1.0
        outs = dlg.export(quiet=True)
        assert sorted(os.path.basename(o) for o in outs) == ["crown2_c_tgt", "crown_a_src"]
        for o in outs:
            assert len([f for f in os.listdir(o) if f.endswith(".tif")]) == 3
    finally:
        dlg = getattr(pt, "_canopy_finder_dialog", None)
        if dlg is not None:
            dlg.close()
        pt.deleteLater()


# ── two orthomosaics: the crown searched near the image's own shift ──────
def test_between_orthomosaics_the_search_stays_near_the_image_shift(scene, monkeypatch):
    """The target's own shift is measured around the crown, the search starts
    there and stays within ortho_shift_radius_m of it; when the shift cannot be
    measured the usual free search runs and the result says so."""
    from .. import dsm_geometry as DG
    cfg = {"method": "stackreg", "ortho_shift": True, "search_radius_m": 30.0}
    DG._OO_CACHE.clear()
    ctx = CF.prepare_source(scene.src, scene.record(), {}, cfg, group="g")
    r = CF.find_in_target(ctx, scene.tgt, {}, cfg)
    truth = scene.truth()
    sh = r.extra["ortho_shift"]
    assert sh["ok"], sh
    assert abs(sh["dE"] - 7.3) < 1.0 and abs(sh["dN"] + 2.0) < 1.0, sh        # the scene's georeference error
    assert r.status == "found" and np.abs(np.asarray(r.raw_pts) - truth).max() < 1.5, (r.status, r.message)
    assert np.abs(r.geo_pts - truth).max() < 12, "the search starts at the shifted position"
    assert r.offset_m < 2.0, r.offset_m                                       # what is left after the shift
    assert "searched within 5 m" in r.message
    # off (the default): the free search, as before
    free = CF.find_in_target(ctx, scene.tgt, {}, {"method": "stackreg"})
    assert "ortho_shift" not in free.extra and 6.5 < free.offset_m < 8.5
    # a shift that points elsewhere: the crown is NOT looked for 30 m away
    wrong = lambda *a, **k: {"dE": -22.0, "dN": 20.0, "agree_m": 0.1, "score": 0.9, "ok": True, "why": ""}
    monkeypatch.setattr(DG, "ortho_offset", wrong)
    far = CF.find_in_target(ctx, scene.tgt, {}, cfg)
    if far.raw_pts is not None:
        assert np.abs(np.asarray(far.raw_pts) - truth).max() > 50, "the search left its 5 m radius"
    # no agreement on the shift: the free search, and the result says so
    monkeypatch.setattr(DG, "ortho_offset", lambda *a, **k: {"ok": False, "why": "the engines disagree"})
    fb = CF.find_in_target(ctx, scene.tgt, {}, cfg)
    assert fb.status == "found" and np.abs(np.asarray(fb.raw_pts) - truth).max() < 1.5
    assert "free search" in fb.message and not fb.extra["ortho_shift"]["ok"]


def test_a_match_far_from_the_image_shift_is_not_kept(scene, monkeypatch):
    """The image shift checks the crown's own match: a low score, or a match more
    than ortho_shift_keep_m from where the shift puts the crown, leaves the outline
    at the shift alone. Where the crown's own shift is not measured, the shift the
    other crowns measured on that image stands in for it."""
    from .. import dsm_geometry as DG
    truth = scene.truth()
    cfg = {"method": "stackreg", "ortho_shift": True, "search_radius_m": 30.0, "ortho_shift_radius_m": 10.0}
    ctx = CF.prepare_source(scene.src, scene.record(), {}, cfg, group="g")
    assert CF.DEFAULTS["ortho_shift_keep_m"] == 3.0
    # a shift 6 m off the scene's own: the crown is matched where it is, 6 m from the shift
    off = lambda *a, **k: {"dE": 7.3 + 6.0, "dN": -2.0, "agree_m": 0.1, "score": 0.9, "ok": True, "why": ""}
    monkeypatch.setattr(DG, "ortho_offset", off)
    r = CF.find_in_target(ctx, scene.tgt, {}, cfg)
    assert r.status == "geo" and r.extra["shift_kept"]["moved_m"] > 3.0, (r.status, r.message)
    assert "placed by the image shift alone" in r.message and "coarse search only" not in r.message
    assert np.abs(np.asarray(r.raw_pts) - r.geo_pts).max() < 1e-6, "the outline is the shifted one"
    assert np.abs(np.asarray(r.extra["registered_pts"]) - truth).max() < 3.0, "the match is kept aside"
    assert r.record_points is not None and r.offset_m < 1e-6
    # the check off: the match stands, as before
    r0 = CF.find_in_target(ctx, scene.tgt, {}, dict(cfg, ortho_shift_keep_m=0))
    assert r0.status == "found" and np.abs(np.asarray(r0.raw_pts) - truth).max() < 1.5, (r0.status, r0.message)
    # the right shift: the match is within 3 m of it and kept
    good = lambda *a, **k: {"dE": 7.3, "dN": -2.0, "agree_m": 0.1, "score": 0.9, "ok": True, "why": ""}
    monkeypatch.setattr(DG, "ortho_offset", good)
    rg = CF.find_in_target(ctx, scene.tgt, {}, cfg)
    assert rg.status == "found" and "shift_kept" not in rg.extra and np.abs(np.asarray(rg.raw_pts) - truth).max() < 1.5
    # the crown's own shift not measured: the other crowns' shift on this image
    monkeypatch.setattr(DG, "ortho_offset", lambda *a, **k: {"ok": False, "why": "the engines disagree"})
    ll = CF.crown_latlon(ctx.geo, np.asarray(ctx.raw_pts, float).mean(axis=0))
    shifts = [{"lat": ll[0] + k * 1e-4, "lon": ll[1] - k * 1e-4, "dE": 7.3 + 0.1 * k, "dN": -2.0} for k in range(1, 5)]
    shifts.append({"lat": ll[0] + 1.0, "lon": ll[1], "dE": 90.0, "dN": 90.0})          # 110 km away: not a neighbour
    rn = CF.find_in_target(ctx, scene.tgt, {}, dict(cfg, neighbour_shifts=shifts))
    assert rn.status == "found" and np.abs(np.asarray(rn.raw_pts) - truth).max() < 1.5, (rn.status, rn.message)
    assert "the shift of 4 neighbouring crowns used" in rn.message and rn.extra["ortho_shift"]["neighbours"]["n"] == 4
    assert not rn.extra["ortho_shift"]["ok"] and "neighbours" not in rn.extra
    # ... and it checks the match too
    bad = [dict(s_, dE=s_["dE"] + 6.0) for s_ in shifts[:4]]
    rb = CF.find_in_target(ctx, scene.tgt, {}, dict(cfg, neighbour_shifts=bad))
    assert rb.status == "geo" and "the neighbouring crowns' shift alone" in rb.message, (rb.status, rb.message)
    # fewer than three neighbours: no stand-in
    assert CF.neighbour_shift(ll[0], ll[1], shifts[:2]) is None
    few = CF.find_in_target(ctx, scene.tgt, {}, dict(cfg, neighbour_shifts=shifts[:2]))
    assert "free search" in few.message


def test_the_dialog_offers_the_search_near_the_image_shift(geo_project, qapp):
    pt, _imgs = geo_project
    pt.polygon_manager.find_canopy_for_group("crown")
    dlg = pt._canopy_finder_dialog
    c = dlg.cfg()
    assert c["ortho_shift"] is True and c["ortho_shift_radius_m"] == 5.0
    dlg.cb_ortho_shift.setChecked(False)
    assert dlg.cfg()["ortho_shift"] is False and not dlg.ortho_shift_radius.isEnabled()
    assert CF.DEFAULTS["ortho_shift"] is False          # only Find canopy turns it on


def _ring(cx, cy, rx=30, ry=26, n=12):
    a = np.linspace(0, 2 * math.pi, n + 1)[:-1]
    return np.column_stack((cx + rx * np.cos(a), cy + ry * np.sin(a)))


def _neighbour_records(scene, centres, shift_px=(0.0, 0.0)):
    """Other crowns of the scene on both images: the source outline and its true
    place on the target (moved by `shift_px` to make them wrong)."""
    n = scene.B.shape[0]
    tg = CF.frame_for(scene.tgt, ax={})
    out = []
    for k, (cx, cy) in enumerate(centres):
        P = _ring(cx, cy)
        Q = scene.truth(P) + np.asarray(shift_px, float)
        pts, ref, _in = tg.to_record(Q)
        out.append({"group": "n%d" % k, "weight": 1.0,
                    "src": {"points": P.tolist(), "coord_space": "image", "image_ref_size": {"w": n, "h": n}},
                    "dst": {"points": np.asarray(pts).tolist(), "coord_space": "image", "image_ref_size": ref}})
    return out


NEIGHBOURS = [(200, 200), (700, 220), (250, 700), (690, 680), (460, 160), (450, 760)]


def test_where_the_image_shift_fails_the_other_crowns_place_the_crown(scene, monkeypatch):
    from .. import dsm_geometry as DG
    monkeypatch.setattr(DG, "ortho_offset", lambda *a, **k: {"ok": False, "why": "the engines disagree"})
    truth = scene.truth()
    cfg = {"method": "stackreg", "ortho_shift": True, "search_radius_m": 30.0,
           "neighbour_records": _neighbour_records(scene, NEIGHBOURS)}
    ctx = CF.prepare_source(scene.src, scene.record(), {}, cfg, group="g")
    r = CF.find_in_target(ctx, scene.tgt, {}, cfg)
    assert r.status == "found" and np.abs(np.asarray(r.raw_pts) - truth).max() < 1.5, (r.status, r.message)
    assert np.abs(r.geo_pts - truth).max() < 12, "the search starts where the other crowns put it"
    assert "placed by 6 other crowns" in r.message and r.extra["neighbours"]["used"] == 6
    # the search stays near them: crowns that all point 25 m away take it there, not back
    far = dict(cfg, neighbour_records=_neighbour_records(scene, NEIGHBOURS, shift_px=(125.0, 0.0)))
    rf = CF.find_in_target(ctx, scene.tgt, {}, far)
    assert np.abs(np.asarray(rf.raw_pts) - truth).max() > 50 if rf.raw_pts is not None else True
    # one outlier among them is rejected by the fit
    odd = _neighbour_records(scene, NEIGHBOURS)
    odd[0] = _neighbour_records(scene, [NEIGHBOURS[0]], shift_px=(160.0, 90.0))[0]
    ro = CF.find_in_target(ctx, scene.tgt, {}, dict(cfg, neighbour_records=odd))
    assert ro.status == "found" and np.abs(np.asarray(ro.raw_pts) - truth).max() < 1.5
    # fewer than three: the free search, as before
    few = CF.find_in_target(ctx, scene.tgt, {}, dict(cfg, neighbour_records=_neighbour_records(scene, NEIGHBOURS[:2])))
    assert "free search" in few.message and "neighbours" not in few.extra
    # a measured shift wins: the neighbours are not used
    monkeypatch.setattr(DG, "ortho_offset", lambda *a, **k: {"dE": 7.3, "dN": -2.0, "agree_m": 0.1, "score": 0.9,
                                                              "ok": True, "why": ""})
    rs = CF.find_in_target(ctx, scene.tgt, {}, cfg)
    assert "neighbours" not in rs.extra and "searched within 5 m" in rs.message


def test_only_the_nearest_crowns_place_a_crown(scene, monkeypatch):
    """Every crown of the project outlined on both images was fitted: 1,600 of
    them on a hyperspectral scene, in a leave-one-out fit whose cost grows
    with the square of that number -- one crown had not finished after 100 s.
    Only the nearest CF.NEIGHBOUR_MAX are used: a transform AROUND the crown."""
    from .. import dsm_geometry as DG
    monkeypatch.setattr(DG, "ortho_offset", lambda *a, **k: {"ok": False, "why": "the engines disagree"})
    monkeypatch.setattr(CF, "NEIGHBOUR_MAX", 6)
    truth = scene.truth()
    cfg = {"method": "stackreg", "ortho_shift": True, "search_radius_m": 30.0}
    ctx = CF.prepare_source(scene.src, scene.record(), {}, cfg, group="g")
    c0 = np.asarray(ctx.raw_pts, float).mean(axis=0)
    grid = [(x, y) for x in range(160, 801, 80) for y in range(160, 801, 80)]
    grid.sort(key=lambda c: math.hypot(c[0] - c0[0], c[1] - c0[1]))
    near, far = grid[:6], grid[6:]
    assert len(far) > 40
    # the six nearest are right; every other crown points 25 m away. Given
    # first, so that taking the first six instead of the nearest six fails.
    recs = _neighbour_records(scene, far, shift_px=(125.0, 0.0)) + _neighbour_records(scene, near)
    for k, r_ in enumerate(recs):
        r_["group"] = "n%d" % k
    r = CF.find_in_target(ctx, scene.tgt, {}, dict(cfg, neighbour_records=recs))
    assert r.status == "found" and np.abs(np.asarray(r.raw_pts) - truth).max() < 1.5, (r.status, r.message)
    assert r.extra["neighbours"]["given"] == 6 and "placed by 6 other crowns" in r.message, r.message


def test_the_projects_neighbours_are_the_nearest_and_read_no_file_up_front(tmp_path, monkeypatch):
    """Find read every crown of the source image and of every image to search
    before it started -- 5,200 sidecars on the GUI thread, a 4 s freeze. The
    crowns are now only pointed at; the nearest few are read when asked for."""
    from types import SimpleNamespace
    from .. import canopy_finder_dialog as D
    from .. import polygon_lod
    src, tgt, other = "C:/p/src.tif", "C:/p/tgt.tif", "C:/p/other.tif"
    reads = []
    real_read = polygon_lod.read_sidecar
    monkeypatch.setattr(polygon_lod, "read_sidecar", lambda path: (reads.append(os.path.basename(path)), real_read(path))[1])

    def lazy(group, fp, cx, cy):
        ring = [[cx + 5 * math.cos(a), cy + 5 * math.sin(a)] for a in np.linspace(0, 2 * math.pi, 12, endpoint=False)]
        path = str(tmp_path / f"{group}_{os.path.splitext(os.path.basename(fp))[0]}_polygons.json")
        json.dump({"name": group, "type": "polygon", "coord_space": "image",
                   "image_ref_size": {"w": 1000, "h": 1000}, "points": ring}, open(path, "w"))
        return polygon_lod.LazyPolygonRecord({"name": group, "type": "polygon", "coord_space": "image",
                                              "image_ref_size": {"w": 1000, "h": 1000},
                                              "display_points": ring, "display_level": polygon_lod.FULL_LEVEL,
                                              "full_point_count": len(ring)}, path)
    allp = {}
    for i in range(30):
        g = "g%02d" % i
        allp[g] = {src: lazy(g, src, 100 + 25 * i, 500), tgt: lazy(g, tgt, 110 + 25 * i, 505)}
    allp["g29"].pop(tgt)                                           # not on the target: no pair
    allp["mask"] = {src: {"points": [[0, 0], [9, 0], [9, 9]], "is_mask_polygon": True, "type": "polygon"},
                    tgt: {"points": [[0, 0], [9, 0], [9, 9]], "type": "polygon"}}
    allp["pt"] = {src: {"points": [[300, 500]], "type": "point"}, tgt: {"points": [[300, 500]], "type": "point"}}
    # one already in memory (edited this session): used as it is
    allp["g06"][src] = {"points": [[245, 495], [255, 495], [255, 505], [245, 505]], "type": "polygon",
                        "coord_space": "image", "image_ref_size": {"w": 1000, "h": 1000}, "name": "g06"}
    pt = SimpleNamespace(all_polygons=allp)
    nb = D.ProjectNeighbours(pt, src, [tgt, tgt.replace("/", "\\"), other], k=4)
    assert reads == [], "building the index read crown files"
    assert all(not r.is_materialised for g in allp for r in allp[g].values()
               if isinstance(r, polygon_lod.LazyPolygonRecord)), "the project's records were read"
    got = nb(tgt, "g05")
    names = [r["group"] for r in got]
    # the nearest four, nearest first, not itself (g04 / g06 and g03 / g07 are equally far)
    assert set(names[:2]) == {"g04", "g06"} and set(names[2:]) == {"g03", "g07"}, names
    assert all(len(r["src"]["points"]) >= 4 and len(r["dst"]["points"]) == 12 for r in got)
    g06 = next(r for r in got if r["group"] == "g06")
    assert g06["src"]["points"][0] == [245, 495], "the record in memory is the one used"
    assert len(reads) == 7, reads                                  # four pairs, one side of g06 in memory
    nb(tgt, "g05")
    assert len(reads) == 7, "asked again: read again"
    # the far end: g29 has no outline on the target and is passed over
    assert [r["group"] for r in nb(tgt, "g28")] == ["g27", "g26", "g25", "g24"]
    assert nb(other, "g05") == [] and nb(tgt, "nobody") == []
    assert all(not r.is_materialised for g in allp for r in allp[g].values()
               if isinstance(r, polygon_lod.LazyPolygonRecord))


def test_the_worker_places_a_crown_without_image_shift_by_the_others_of_the_run(scene, qapp, monkeypatch):
    """Several crowns in one run, no image shift anywhere: each is held back,
    then searched again from where the other crowns of the run were found."""
    from .. import dsm_geometry as DG
    monkeypatch.setattr(DG, "ortho_offset", lambda *a, **k: {"ok": False, "why": "test"})
    n = scene.B.shape[0]
    centres = [(470, 430), (310, 300), (630, 300), (310, 590), (630, 590)]    # inside the target
    jobs = [{"group": "c%d" % k, "targets": [{"fp": scene.tgt, "ax": {}}],
             "rec": {"points": _ring(cx, cy).tolist(), "coord_space": "image", "image_ref_size": {"w": n, "h": n},
                     "type": "polygon"}} for k, (cx, cy) in enumerate(centres)]
    from .. import canopy_finder_dialog as D
    w = D.CanopyFindWorker(scene.src, jobs, {}, {"method": "stackreg", "ortho_shift": True, "search_radius_m": 30.0,
                                                  "workers": 1, "processes": False})
    got = []
    w.result.connect(lambda r, t: got.append((r, t)))
    w.run()
    qapp.processEvents()
    assert len(got) == 5, "each crown reported once"
    for r, t in got:
        k = int(t["group"][1:])
        truth = scene.truth(_ring(*centres[k]))
        assert r.status == "found" and np.abs(np.asarray(r.raw_pts) - truth).max() < 1.5, (t["group"], r.message)
        assert "placed by" in r.message and "other crowns" in r.message, r.message


def test_only_a_crown_with_no_aligned_frame_is_searched_again_on_its_own_flight(qapp, monkeypatch):
    """The flight pass: a crown that has a frame aligned on the mosaic keeps its
    results (no cost); a crown none of whose frames aligned has them aligned on
    their own flight and is searched again in the ones that aligned -- the
    others stay as the first search left them (tree28 at BCI, 2026-11-30)."""
    from types import SimpleNamespace
    from .. import canopy_finder_dialog as D
    from .. import dsm_geometry as DG

    def res(fp, note, status="geo"):
        return SimpleNamespace(target_fp=fp, status=status, extra={"frame_align": note},
                               raw_pts=None if status.startswith("outside") else np.zeros((4, 2)))
    ok = "frame aligned on the mosaic (+12.1 m E, -0.6 m N; two methods 0.2 m apart, score 0.29)"
    bad = "frame not aligned on the mosaic (StackReg and the exhaustive search disagree by 77.4 m)"
    w = D.CanopyFindWorker("src.tif", [], {}, {"dsm": "dsm.tif", "frame_align": True})
    a1, a2 = res("a1.jpg", ok, "found"), res("a2.jpg", bad)
    b1, b2, b3, b4 = res("b1.jpg", bad), res("b2.jpg", bad), res("b3.jpg", bad, "outside_frame"), res("b4.jpg", bad)
    c1, c2 = res("c1.jpg", ok, "outside_frame"), res("c2.jpg", bad)          # C: aligned, but not on the crown
    assert w._unaligned(a2) and w._unaligned(b1) and not w._unaligned(a1) and not w._unaligned(b3)
    # held back for the StackReg check as well (frame_align_sr_flight); with both off, not held back
    assert D.CanopyFindWorker("s", [], {}, {"dsm": "d", "frame_align": True, "flight_pass": False})._unaligned(b1)
    assert not D.CanopyFindWorker("s", [], {}, {"dsm": "d", "frame_align": True, "flight_pass": False,
                                                "frame_align_sr_flight": False})._unaligned(b1)
    ta, tc = {"fp": "a.jpg", "group": "A"}, {"fp": "c2.jpg", "group": "C"}
    tb = [{"fp": n, "group": "B"} for n in ("b1.jpg", "b2.jpg", "b4.jpg")]
    results = [(a1, ta), (a2, ta), (b1, tb[0]), (b2, tb[1]), (b3, tb[0]), (b4, tb[2]), (c1, tc), (c2, tc)]
    unaligned = [(a2, ta), (b1, tb[0]), (b2, tb[1]), (b4, tb[2]), (c2, tc)]
    asked, calls, emitted = [], [], []

    def fake_align(frames, ortho_fp, dsm, cfg=None, workers=1, cancel=None, progress=None):
        asked.append((sorted(frames), ortho_fp))
        return {fp: {"ok": fp != "b4.jpg"} for fp in frames}          # b4 could not be aligned

    def fake_find(ctx, fp, ax, cfg, cancel=None):
        calls.append((ctx, fp, cfg.get("frame_align_flight"), cfg.get("flight_keep")))
        return res(fp, ok.replace("score 0.29)", "score 0.27, on 8 frames of the same flight)"))
    monkeypatch.setattr(DG, "open_dsm", lambda *a, **k: object())
    monkeypatch.setattr(DG, "flight_align_frames", fake_align)
    monkeypatch.setattr(D.CF, "find_in_target", fake_find)
    w.result.connect(lambda r, t: emitted.append((r.target_fp, r.extra["frame_align"][:19], t["group"])))
    w._flight_pass(unaligned, results, [("ctxA", ta), ("ctxB", tb[0]), ("ctxC", tc)], 2,
                   {"A": "src.tif", "B": "src.tif", "C": "other.tif"})
    qapp.processEvents()                       # results emitted from the pass's threads are queued
    # A has an aligned frame holding it: nothing done. B and C (its only aligned
    # frame misses the crown) are aligned on their flight, each on its own mosaic
    assert sorted(asked) == [(["b1.jpg", "b2.jpg", "b4.jpg"], "src.tif"), (["c2.jpg"], "other.tif")]
    assert sorted(calls) == [("ctxB", "b1.jpg", True, False), ("ctxB", "b2.jpg", True, False),
                             ("ctxC", "c2.jpg", True, False)]
    assert ("a2.jpg", "frame not aligned o", "A") in emitted                 # A kept as it was
    assert ("b4.jpg", "frame not aligned o", "B") in emitted                 # not aligned: not searched again
    assert sum(1 for fp, note, g in emitted if note == "frame aligned on th") == 3 and len(emitted) == 5


def test_the_band_count_of_a_picture_is_read_once(tmp_path, monkeypatch):
    """Asked four times a search: opening a 52 MB JPEG on a cloud drive took
    0.6 s each time (2026-11-30)."""
    from PIL import Image
    fp = str(tmp_path / "frame.jpg")
    cv2.imwrite(fp, np.zeros((20, 30, 3), np.uint8))
    opened = []
    real = Image.open

    def counting(path, *a, **k):
        opened.append(path)
        return real(path, *a, **k)
    monkeypatch.setattr(Image, "open", counting)
    assert [CF.file_band_count(fp) for _ in range(4)] == [3, 3, 3, 3] and len(opened) == 1


def test_a_reduced_decode_made_in_another_process_is_not_read_again(tmp_path, monkeypatch):
    """The search of a frame that did not align hands its 1/8 decode back with
    the result: the flight pass searches the crown again in that frame without
    reading its file a second time (6-8 s from a cloud drive), and the reduced
    decodes stay within the decode budget."""
    import pickle
    fp = str(tmp_path / "frame.jpg")
    cv2.imwrite(fp, np.random.default_rng(1).integers(0, 255, (80, 120, 3)).astype(np.uint8))
    with CF._FULL_LOCK:
        saved = dict(CF._FULL_CACHE)
        CF._FULL_CACHE.clear()
    try:
        a = CF._decode_reduced(fp, 8)
        kept = CF.reduced_kept(fp)
        assert list(kept) == [8] and CF.reduced_kept(str(tmp_path / "other.jpg")) is None
        kept = pickle.loads(pickle.dumps(kept))
        with CF._FULL_LOCK:
            CF._FULL_CACHE.clear()                             # the other process
        CF.remember_reduced(fp, kept)

        def no_read(*a_, **k):
            raise AssertionError("the file was read again")
        monkeypatch.setattr(np, "fromfile", no_read)
        assert np.array_equal(CF._decode_reduced(fp, 8), a)
        monkeypatch.setattr(CF, "_FULL_BYTES", 2 * a.nbytes + 10)
        for i in range(3):
            CF._full_put(("x", i), np.zeros_like(a))
        assert len(CF._FULL_CACHE) == 2 and ("x", 2) in CF._FULL_CACHE
    finally:
        with CF._FULL_LOCK:
            CF._FULL_CACHE.clear()
            CF._FULL_CACHE.update(saved)


# ───────────── 2026-12-19: two crashes of the finder, and the crowns shown after a save ─────────────
def test_a_picture_is_never_built_over_a_short_buffer(qapp):
    """The canopy browser made a tile from an array with NO band -- an RGB
    orthomosaic asked for bands 54, 34, 18 of the 284-band scene the crown
    came from. Qt read w * h * 3 bytes from an empty buffer and the program
    died in QImage::copy (access violation, twice, 2026-12-19)."""
    from PyQt5 import QtGui
    from .. import canopy_browser as B
    from .. import canopy_finder_dialog as D
    with pytest.raises(ValueError):
        D.qimage_from_u8(np.zeros((731, 979, 0), np.uint8))
    with pytest.raises(ValueError):
        B._qpixmap(np.zeros((731, 979, 0), np.uint8))
    with pytest.raises(ValueError):
        D.qimage_from_u8(np.zeros((40, 50, 3), np.uint8), 4)          # RGBA asked of three bands
    for a in (np.full((40, 50), 7, np.uint8), np.full((40, 50, 1), 7, np.uint8), np.full((40, 50, 2), 7, np.uint8),
              np.full((40, 50, 3), 7, np.uint8), np.full((40, 50, 5), 7, np.uint8),
              np.full((40, 50, 3), 7.4, np.float32), np.asfortranarray(np.full((40, 50, 3), 7, np.uint8)),
              np.full((80, 100, 3), 7, np.uint8)[::2, ::2]):
        img = D.qimage_from_u8(a)
        assert (img.width(), img.height()) == (50, 40) and img.format() == QtGui.QImage.Format_RGB888
        c = QtGui.QColor(img.pixel(49, 39))
        assert (c.red(), c.green(), c.blue()) == (7, 7, 7), a.shape
    rgba = np.zeros((40, 50, 4), np.uint8)
    rgba[..., 1], rgba[..., 3] = 200, 255
    assert QtGui.QColor(D.qimage_from_u8(rgba, 4).pixel(3, 3)).green() == 200
    assert D.qimage_from_u8(np.zeros((0, 50, 3), np.uint8)).isNull()
    pm = B._qpixmap(np.full((40, 50, 2), 9, np.uint8))
    assert (pm.width(), pm.height()) == (50, 40)


def test_a_target_is_read_with_its_own_bands_when_it_lacks_the_sources(tmp_path):
    """The bands a target is MATCHED on: the source's where the target has them
    all, otherwise the target's first three. (A browser tile is drawn with the
    bands the grid shows its own image with: D.display_bands.)"""
    rgb = _write_geotiff(str(tmp_path / "rgb.tif"), np.full((30, 40, 3), 90, np.uint8), 500000, 9000000, 0.1)
    cube = str(tmp_path / "cube.tif")                      # 60 bands, pixel-interleaved like the AVUELO scenes
    tifffile.imwrite(cube, np.full((30, 40, 60), 0.2, np.float32), photometric="minisblack", planarconfig="contig")
    assert CF.file_band_count(cube) == 60
    one = _write_geotiff(str(tmp_path / "one.tif"), np.full((30, 40), 5, np.uint16), 500000, 9000000, 1.0)
    shown = [54, 34, 18]
    assert CF.target_bands(cube, shown) == shown
    assert CF.target_bands(rgb, shown) == [0, 1, 2]
    assert CF.target_bands(rgb, [0, 1, 54]) == [0, 1, 2], "two of three is not the source's picture either"
    assert CF.target_bands(one, shown) == [0]
    assert CF.target_bands(rgb, None) == [0, 1, 2] and CF.target_bands(rgb, [2, 1, 0]) == [2, 1, 0]
    # what the browser did: the source's bands, of which this image has none
    arr, _v, _f, _o = CF.Frames().read(rgb, {}, 0, 0, 40, 30, shown)
    assert arr.shape == (30, 40, 0)
    arr, _v, _f, _o = CF.Frames().read(rgb, {}, 0, 0, 40, 30, CF.target_bands(rgb, shown))
    assert arr.shape == (30, 40, 3)


def test_the_browser_shows_an_image_that_has_none_of_the_sources_bands(geo_project, qapp):
    """The crash itself: a crown searched from a 284-band scene, the browser
    opened on the RGB orthomosaic of another root."""
    pt, imgs = geo_project
    dlg = pt.open_canopy_finder("crown", imgs[0])
    dlg.cb_browser.setChecked(True)
    _run(qapp, dlg)
    b = dlg.browser
    assert b is not None and b.isVisible() and len(b.entries) == 3
    b.ctx.bands = [54, 34, 18]                    # as the hyperspectral source is shown
    b._pix_cache.clear()
    for e in b.entries:
        pm, _sc, _off = b._pixmap_for(e)
        assert pm.width() > 10 and pm.height() > 10
    b.refresh_page()
    assert len(b.tiles) == 3


def test_a_finder_thread_is_not_destroyed_with_its_window(qapp):
    """Closing the application (or the project tab) during a search deleted
    the finder window and, as its child, the running search thread: Qt aborts
    the program on that ("QThread: Destroyed while thread is still running",
    2026-12-19 15:56, with the search's worker processes left behind)."""
    import threading
    from PyQt5 import QtWidgets, sip
    from .. import canopy_finder_dialog as D
    for cls in (D.TargetScanWorker, D.CanopyFindWorker, D.OverlayWorker, D.StitchWorker):
        assert issubclass(cls, D.FinderThread)

    class Slow(D.FinderThread):
        def __init__(self, parent=None):
            super().__init__(parent)
            self.stop, self.began = threading.Event(), threading.Event()

        def cancel(self):
            self.stop.set()

        def run(self):
            self.began.set()
            self.stop.wait(20)

    owner = QtWidgets.QDialog()
    t = Slow(owner)
    assert t.parent() is None, "a child of the window is deleted with it"
    w = D.CanopyFindWorker("src.tif", [], {}, {}, None, owner)
    assert w.parent() is None
    t.start()
    assert t.began.wait(5) and t in D._RUNNING_THREADS
    sip.delete(owner)                              # the window goes while the thread works
    qapp.processEvents()
    assert t.isRunning(), "the thread went with its window"
    D.stop_finder_threads(5000)                    # what the application does when it quits
    assert not t.isRunning() and t not in D._RUNNING_THREADS
    # one that ends by itself leaves the list
    t2 = Slow()
    t2.start()
    assert t2.began.wait(5)
    t2.cancel()
    assert t2.wait(5000)
    assert _pump(qapp, 3.0, lambda: t2 not in D._RUNNING_THREADS)


def _on_crown(v, rec, tol=3):
    """The viewer is zoomed in on the record: its centre is on the crown and
    it does not show the whole image."""
    from ..canopy_finder_dialog import record_scene_polygon
    rect = record_scene_polygon(v, rec["points"], rec["image_ref_size"]).boundingRect()
    c = v.mapToScene(v.viewport().rect().center())
    seen = v.mapToScene(v.viewport().rect()).boundingRect()
    return rect.adjusted(-tol, -tol, tol, tol).contains(c) and seen.width() < 0.8 * v.sceneRect().width()


def test_after_save_all_every_viewer_is_on_the_crown_with_the_crown_selected(geo_project, qapp, monkeypatch):
    """After Save all the crown was selected only in the viewers where it had
    just been saved: in none of them when every image already held it (the
    usual case in a project whose crowns are outlined on every date), and
    never in the viewer of the image it was searched from."""
    from PyQt5 import QtWidgets
    from ..canopy_finder_dialog import existing_record, live_viewer_for
    pt, imgs = geo_project
    dlg = pt.open_canopy_finder("crown", imgs[0])
    dlg.cb_browser.setChecked(False)
    dlg.cb_save.setChecked(True)
    dlg.cb_zoom.setChecked(False)                  # no zoom after the search: Save all zooms by itself
    _run(qapp, dlg)
    assert [s for _r, _t, s in dlg.results] == ["saved", "saved"]

    def selected(fp):
        return [it.name for it in live_viewer_for(pt, fp).get_all_polygons() if it.isSelected()]
    # the search alone: selected everywhere it lies, the source included
    assert _pump(qapp, 4.0, lambda: all(selected(fp) == ["crown"] for fp in imgs)), [selected(fp) for fp in imgs]
    # the user looks elsewhere, then presses Save all with nothing left to save
    for fp in imgs:
        v = live_viewer_for(pt, fp)
        v.fitInView(v.sceneRect(), 1)
        for it in v.get_all_polygons():
            it.setSelected(False)
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", staticmethod(lambda *a, **k: None))
    assert dlg.save_all() == 0
    assert _pump(qapp, 4.0, lambda: all(selected(fp) == ["crown"] for fp in imgs)), [selected(fp) for fp in imgs]
    for fp in imgs:
        assert _on_crown(live_viewer_for(pt, fp), existing_record(pt, "crown", fp)[1]), os.path.basename(fp)
    # found again, every image already holding it and kept as it is ("No"): the same
    _run(qapp, dlg)
    assert [s for _r, _t, s in dlg.results] == ["exists", "exists"]
    for fp in imgs:
        v = live_viewer_for(pt, fp)
        v.fitInView(v.sceneRect(), 1)
        for it in v.get_all_polygons():
            it.setSelected(False)
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        staticmethod(lambda *a, **k: QtWidgets.QMessageBox.No))
    assert dlg.save_all() == 0
    assert _pump(qapp, 4.0, lambda: all(selected(fp) == ["crown"] for fp in imgs)), [selected(fp) for fp in imgs]
    for fp in imgs:
        assert _on_crown(live_viewer_for(pt, fp), existing_record(pt, "crown", fp)[1]), os.path.basename(fp)
    # a crown of another group on one of the images is not part of the run
    assert "other" not in selected(imgs[2])


def test_the_crown_is_shown_again_when_a_viewer_comes_to_its_image(geo_project, qapp):
    """A crown searched over every root: on the roots visited afterwards it
    was one more crown among thousands. While the finder holds its results, a
    viewer that comes to an image of the run gets the crown selected and is
    zoomed onto it; a redraw of the same image leaves the user's view alone."""
    from ..canopy_finder_dialog import existing_record, live_viewer_for
    pt, imgs = geo_project
    dlg = pt.open_canopy_finder("crown", imgs[0])
    dlg.cb_browser.setChecked(False)
    dlg.cb_zoom.setChecked(True)
    _run(qapp, dlg)
    v = live_viewer_for(pt, imgs[1])
    rec = existing_record(pt, "crown", imgs[1])[1]
    assert _pump(qapp, 4.0, lambda: _on_crown(v, rec))

    def away():
        v.fitInView(v.sceneRect(), 1)
        for it in v.get_all_polygons():
            it.setSelected(False)
        assert not _on_crown(v, rec)
    # the same image drawn again (a save, an edit): nothing moves
    away()
    pt._schedule_polygons_for_viewer(v, v.image_data, delay_ms=0)
    _pump(qapp, 0.8)
    assert not _on_crown(v, rec) and not any(it.isSelected() for it in v.get_all_polygons())
    # the viewer comes (back) to the image, as after a change of root
    v._canopy_finder_fp = "another image"
    pt._schedule_polygons_for_viewer(v, v.image_data, delay_ms=0)
    assert _pump(qapp, 4.0, lambda: _on_crown(v, rec) and
                 [it.name for it in v.get_all_polygons() if it.isSelected()] == ["crown"])
    # with the zoom option off the crown is selected and the view is left alone
    dlg.cb_zoom.setChecked(False)
    away()
    v._canopy_finder_fp = "another image"
    pt._schedule_polygons_for_viewer(v, v.image_data, delay_ms=0)
    assert _pump(qapp, 4.0, lambda: [it.name for it in v.get_all_polygons() if it.isSelected()] == ["crown"])
    assert not _on_crown(v, rec)
    # the finder closed: nothing follows any more
    dlg.close()
    away()
    v._canopy_finder_fp = "another image"
    pt._schedule_polygons_for_viewer(v, v.image_data, delay_ms=0)
    _pump(qapp, 0.8)
    assert not any(it.isSelected() for it in v.get_all_polygons())


def test_worker_processes_end_with_the_application(tmp_path):
    """The search's worker processes outlived the application when it crashed
    or was killed: they wait on a queue that never closes. Each now watches
    its parent and ends with it."""
    import subprocess
    import sys
    import textwrap
    pkg_parent = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    pids = tmp_path / "pids.txt"
    script = tmp_path / "parent.py"
    script.write_text(textwrap.dedent(f"""
        import os, sys, time
        sys.path.insert(0, {pkg_parent!r})
        if __name__ == "__main__":
            from canopie import canopy_finder as CF
            pool = CF.ProcessSearch(2)
            got = [pool.submit(CF._process_probe).result(timeout=120)["pid"] for _ in range(2)]
            open({str(pids)!r}, "w").write(" ".join(str(p) for p in sorted(set(got))))
            time.sleep(600)               # the application, busy -- until it is killed
    """), encoding="utf-8")
    parent = subprocess.Popen([sys.executable, str(script)])
    try:
        t0 = time.time()
        while not (pids.exists() and pids.read_text().strip()) and time.time() - t0 < 120:
            assert parent.poll() is None, "the parent ended by itself"
            time.sleep(0.2)
        workers = [int(x) for x in pids.read_text().split()]
        assert workers and all(_alive(p) for p in workers)
    finally:
        parent.kill()                     # no clean-up of any kind, as in a crash
        parent.wait(30)
    t0 = time.time()
    while any(_alive(p) for p in workers) and time.time() - t0 < 30:
        time.sleep(0.2)
    assert not any(_alive(p) for p in workers), "a worker process outlived the application"


def _alive(pid):
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        k.OpenProcess.restype = ctypes.c_void_p
        h = k.OpenProcess(0x1000 | 0x00100000, False, int(pid))      # QUERY_LIMITED_INFORMATION | SYNCHRONIZE
        if not h:
            return False
        try:
            return k.WaitForSingleObject(ctypes.c_void_p(h), 0) == 0x102      # WAIT_TIMEOUT: still running
        finally:
            k.CloseHandle(ctypes.c_void_p(h))
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


# ───────────── 2026-12-20: the browser's tiles, its window, and the crown list ─────────────
def _rgb_of(pixmap):
    img = pixmap.toImage().convertToFormat(4)            # RGB32
    w, h = img.width(), img.height()
    ptr = img.bits()
    ptr.setsize(h * w * 4)
    return np.frombuffer(ptr, np.uint8).reshape(h, w, 4)[:, :, [2, 1, 0]].astype(int)


def _tile_vs_viewer(b, pt, e):
    """Mean and largest difference, in grey levels, between a browser tile and
    the same window of the picture its grid viewer draws."""
    from ..canopy_finder_dialog import live_viewer_for
    v = live_viewer_for(pt, e["fp"])
    pm, sc_, _off = b._pixmap_for(e)
    assert sc_ == (1.0, 1.0)
    tile, shown = _rgb_of(pm), _rgb_of(v._image.pixmap())
    wh = b.dlg.frames.size(e["fp"], e.get("ax") or {})
    assert shown.shape[:2] == (wh[1], wh[0]), "the viewer's picture is not the image, pixel for pixel"
    x0, y0, x1, y1 = int(e["x0"]), int(e["y0"]), int(e["x1"]), int(e["y1"])
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(wh[0], x1), min(wh[1], y1)
    d = np.abs(shown[cy0:cy1, cx0:cx1] - tile[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0])
    return float(d.mean()), int(d.max())


def test_a_browser_tile_looks_like_the_image_in_the_grid(geo_project, qapp, monkeypatch):
    """A tile was stretched by the percentiles of its own window and always
    interpolated. The 30-pixel window of a 1 m hyperspectral scene, drawn at
    10x, was a green blur that did not look like the scene in the grid
    ("completely resampled", 2026-12-20). A tile is now mapped with the limits
    the grid draws the image with, and magnified pixel by pixel."""
    from .. import canopy_finder_dialog as D
    pt, imgs = geo_project
    dlg = pt.open_canopy_finder("crown", imgs[0])
    dlg.cb_browser.setChecked(True)
    _run(qapp, dlg)
    b = dlg.browser
    assert len(b.entries) == 3
    for e in b.entries:
        lim = D.viewer_band_limits(pt, e["fp"])
        assert lim is not None and sorted(lim) == [0, 1, 2], "the grid's limits, by file band"
        mean, worst = _tile_vs_viewer(b, pt, e)
        assert mean < 1.0 and worst <= 2, (os.path.basename(e["fp"]), mean, worst)
    # the image not on screen: the same statistic of the image itself, not of the window
    monkeypatch.setattr(D, "viewer_band_limits", lambda *_a, **_k: None)
    b._pix_cache.clear(); b._limits_cache.clear()
    for e in b.entries:
        mean, worst = _tile_vs_viewer(b, pt, e)
        assert mean < 2.0 and worst <= 6, (os.path.basename(e["fp"]), mean, worst)
    # as it was -- the window's own percentiles -- it is another picture
    monkeypatch.setattr(D, "display_limits", lambda *_a, **_k: None)
    b._pix_cache.clear(); b._limits_cache.clear()
    assert max(_tile_vs_viewer(b, pt, e)[0] for e in b.entries) > 4.0
    monkeypatch.undo()
    # pixels as they are when magnified, smoothed only when reduced
    b._pix_cache.clear(); b._limits_cache.clear()
    b.refresh_entries()
    _pump(qapp, 0.3)
    tile = b.tiles[0][0]
    tile.scale(8.0 / tile.view_scale(), 8.0 / tile.view_scale())
    tile._update_sampling()
    assert tile.magnified()
    tile.scale(0.5 / tile.view_scale(), 0.5 / tile.view_scale())
    tile._update_sampling()
    assert not tile.magnified()
    from PyQt5 import QtCore, QtGui
    wheel = QtGui.QWheelEvent(QtCore.QPointF(20, 20), QtCore.QPointF(20, 20), QtCore.QPoint(0, 0),
                              QtCore.QPoint(0, 120), QtCore.Qt.NoButton, QtCore.Qt.NoModifier,
                              QtCore.Qt.NoScrollPhase, False)
    for _ in range(6):
        tile.wheelEvent(wheel)
    assert tile.view_scale() > 1.0 and tile.magnified(), "the wheel zoomed in: pixels again"
    # every tile the same size, whatever the size of its window (Qt gives a
    # column one pixel more when the width does not divide evenly)
    sizes = {(t.width(), t.height()) for t, _w in b.tiles}
    assert all(max(s) - min(s) <= 1 for s in zip(*sizes)), sizes


def test_fixed_limits_map_a_window(tmp_path):
    a = np.dstack([np.full((4, 5), v, np.float32) for v in (0.0, 0.5, 2.0)])
    a[0, 0, 0] = np.nan
    u = CF.to_uint8_limits(a, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    assert u.dtype == np.uint8 and u.shape == (4, 5, 3)
    # rounded to the nearest level, as the grid viewer does (it was cut down:
    # a tile was up to one level darker than the viewer everywhere)
    assert u[1, 1].tolist() == [0, 128, 255] and u[0, 0, 0] == 0
    assert CF.to_uint8_limits(a, 0.0, 2.0)[1, 1].tolist() == [0, 64, 255]            # one range for every band
    assert CF.to_uint8_limits(a, [1.0, 1.0, 1.0], [0.0, 0.0, 0.0])[1, 1].tolist() == [0, 128, 255]   # reversed
    assert CF.to_uint8_limits(a[:, :, 1], 0.0, 1.0).shape == (4, 5, 1)
    with pytest.raises(ValueError):
        CF.to_uint8_limits(a, [0.0, 0.0], [1.0, 1.0])


def test_a_window_is_stretched_as_its_image_would_be_in_the_grid(tmp_path):
    """Off screen there is no viewer to ask: the limits are the statistic of
    the stretch the grid would use for the file (its .ax, else percentiles
    0.5 - 99.5), over the image -- a small window says nothing about it."""
    import types
    from .. import canopy_finder_dialog as D
    rng = np.random.default_rng(3)
    img = rng.uniform(0.0, 1.0, (300, 400, 3)).astype(np.float32)
    img[:, :, 1] *= 4.0
    img[:150, :200] *= 0.05                              # the dark corner the crown sits in
    fp = str(tmp_path / "cube.tif")
    tifffile.imwrite(fp, img, photometric="minisblack", planarconfig="contig")
    axs = {}
    pt = types.SimpleNamespace(
        viewer_widgets=[], _get_cached_ax=lambda f: axs,
        get_root_by_filepath=lambda f: "R1",        # an image of the project: its .ax as it is now
        _stretch_from_dict=lambda d: types.SimpleNamespace(**d) if d else None,
        _stretch_nodata_values=lambda f, ax: [])
    frames = CF.Frames()
    win, valid, _f, _o = frames.read(fp, {}, 20, 20, 60, 60, [0, 1, 2], zero_is_nodata=False)
    lo, hi = D.display_limits(pt, frames, fp, {}, [0, 1, 2], tile=(win, valid), centre=(40, 40))
    want = np.percentile(img.reshape(-1, 3), [0.5, 99.5], axis=0)
    assert np.allclose(lo, want[0], atol=0.02) and np.allclose(hi, want[1], rtol=0.03), (lo, hi, want)
    assert hi[1] > 3.0 and float(win[:, :, 1].max()) < 0.3, "the window alone would have said 0 - 0.2"
    # the file's own stretch: other percentiles, mean +/- k sigma, a fixed range
    axs["viewer_stretch"] = {"mode": "percentile", "low_p": 10.0, "high_p": 90.0}
    lo, hi = D.display_limits(pt, frames, fp, {}, [0, 1, 2], tile=(win, valid), centre=(40, 40))
    want = np.percentile(img.reshape(-1, 3), [10, 90], axis=0)
    assert np.allclose(lo, want[0], atol=0.03) and np.allclose(hi, want[1], rtol=0.05)
    axs["viewer_stretch"] = {"mode": "stddev", "k_sigma": 2.0}
    lo, hi = D.display_limits(pt, frames, fp, {}, [0, 1, 2], tile=(win, valid), centre=(40, 40))
    mu, sd = img.reshape(-1, 3).mean(axis=0), img.reshape(-1, 3).std(axis=0)
    assert np.allclose(lo, mu - 2 * sd, atol=0.05) and np.allclose(hi, mu + 2 * sd, atol=0.05)
    axs["viewer_stretch"] = {"mode": "absolute", "min_val": 0.1, "max_val": 2.5}
    assert D.display_limits(pt, frames, fp, {}, [0, 1, 2], tile=(win, valid)) == ([0.1] * 3, [2.5] * 3)
    # one band of the file, and no band at all
    axs.clear()
    lo, hi = D.display_limits(pt, frames, fp, {}, [1], centre=(40, 40))
    assert len(lo) == 1 and hi[0] > 3.0
    assert D.display_limits(pt, frames, fp, {}, []) is None
    # a large image with no overview level cannot be read whole at little
    # cost: a window large enough speaks for it, with no second read ...
    wide = str(tmp_path / "wide.tif")
    tifffile.imwrite(wide, np.zeros((2100, 2200, 3), np.uint8), photometric="rgb")
    big = np.full((600, 600, 3), 7.0, np.float32)
    big[:, :300] = 3.0
    reads = []

    class Counting(CF.Frames):
        def read(self, *a, **k):
            reads.append(a[:6])
            return super().read(*a, **k)
    counting = Counting()
    assert D._whole_image_factor(counting, wide, {}, 2200, 2100) is None
    lo, hi = D.display_limits(pt, counting, wide, {}, [0, 1, 2], tile=(big, np.ones((600, 600), bool)))
    assert np.allclose(lo, 3.0) and np.allclose(hi, 7.0) and not reads
    # ... and a small window is stretched by the piece of the image around it
    small = np.full((40, 40, 3), 7.0, np.float32)
    D.display_limits(pt, counting, wide, {}, [0, 1, 2], tile=(small, np.ones((40, 40), bool)), centre=(1000, 1000))
    assert len(reads) == 1
    x0, y0, x1, y1 = reads[0][2:6]
    assert (x1 - x0, y1 - y0) == (D.STRETCH_REGION_PX, D.STRETCH_REGION_PX) and x0 <= 1000 <= x1


def _write_pyramid(path, img, levels=3):
    """A tiled TIFF with overview levels (each half the one before)."""
    with tifffile.TiffWriter(path) as tw:
        tw.write(img, tile=(256, 256), photometric="rgb", subifds=levels)
        cur = img
        for _ in range(levels):
            cur = cv2.resize(cur, (cur.shape[1] // 2, cur.shape[0] // 2), interpolation=cv2.INTER_AREA)
            tw.write(cur, tile=(256, 256), photometric="rgb", subfiletype=1)
    return path


def test_a_large_image_is_stretched_by_the_whole_of_it(tmp_path):
    """Off screen, a window of a large orthomosaic was stretched by the 2,048
    pixels around its crown: dark forest alone gave limits 19 - 136 where the
    grid, which takes them from the whole picture, showed the image with
    0 - 254 -- the tile much brighter than the image (2026-12-20). The whole
    image is now read, from an overview level."""
    import types
    from .. import canopy_finder_dialog as D
    rng = np.random.default_rng(11)
    # blocks of 100 px (an overview level keeps their values), every level
    # from 0 to 255; around the crown, 2,100 px of dark forest
    img = cv2.resize(rng.integers(0, 256, (24, 30, 3), dtype=np.uint8), (3000, 2400),
                     interpolation=cv2.INTER_NEAREST)
    img[150:2250, 450:2550] = cv2.resize(rng.integers(40, 90, (21, 21, 3), dtype=np.uint8), (2100, 2100),
                                         interpolation=cv2.INTER_NEAREST)
    fp = _write_pyramid(str(tmp_path / "ortho.tif"), img)
    pt = types.SimpleNamespace(
        viewer_widgets=[], _get_cached_ax=lambda f: {},
        _stretch_from_dict=lambda d: types.SimpleNamespace(**d) if d else None,
        _stretch_nodata_values=lambda f, ax: [])
    reads = []

    class Counting(CF.Frames):
        def read(self, *a, **k):
            reads.append((a[2:6], k.get("factor", 1.0)))
            return super().read(*a, **k)
    frames = Counting()
    assert frames.size(fp, {}) == (3000, 2400)
    assert D._whole_image_factor(frames, fp, {}, 3000, 2400) == pytest.approx(3000 / float(D.STRETCH_WHOLE_PX))
    win, valid, _f, _o = frames.read(fp, {}, 1480, 1180, 1520, 1220, [0, 1, 2], zero_is_nodata=False)
    del reads[:]
    lo, hi = D.display_limits(pt, frames, fp, {}, [0, 1, 2], tile=(win, valid), centre=(1500, 1200))
    assert len(reads) == 1 and reads[0][0] == (0, 0, 3000, 2400) and reads[0][1] > 1.5, reads
    assert max(lo) < 25 and min(hi) > 225, (lo, hi)
    assert float(win.max()) < 90, "the window, and the 2,048 px around it, are the dark forest"
    # as it was: the piece around the crown
    region = D._stretch_region(frames, fp, {}, [0, 1, 2], (1500, 1200))
    from .. import stretch_stats as SS
    rlo, rhi = SS.channel_bounds(region, "percentile", 0.5, 99.5, 1.0, nodata_values=[])
    assert float(np.min(rlo)) >= 39 and float(np.max(rhi)) <= 91, (rlo, rhi)
    # a file read through its .ax by window is not read whole
    monkey = types.SimpleNamespace(mode=lambda *_a: "lazy")
    assert D._whole_image_factor(monkey, fp, {"rotate": 90}, 3000, 2400) is None


def test_the_bands_a_tile_is_drawn_with_are_those_of_its_own_image(tmp_path, monkeypatch):
    """D.display_bands for an image that is not on screen: what a viewer
    opening it would load and show."""
    import types
    from .. import canopy_finder_dialog as D
    from ..project_tab import ProjectTab
    cube = str(tmp_path / "cube.tif")
    # (the cube stands for a scene too large to load whole: the grid shows a
    # preview of chosen bands -- a raster loaded whole shows its first three)
    monkeypatch.setattr(D, "_loads_as_preview", lambda fp: fp == cube)
    tifffile.imwrite(cube, np.zeros((20, 30, 60), np.float32), photometric="minisblack", planarconfig="contig")
    rgb = str(tmp_path / "rgb.tif")
    tifffile.imwrite(rgb, np.zeros((20, 30, 3), np.uint8), photometric="rgb")
    one = str(tmp_path / "one.tif")
    tifffile.imwrite(one, np.zeros((20, 30), np.uint16))

    def tab(**kw):
        return types.SimpleNamespace(
            viewer_widgets=[], _get_cached_ax=lambda f: {}, get_root_by_filepath=lambda f: None,
            _stretch_from_dict=lambda d: ProjectTab._stretch_from_dict(types.SimpleNamespace(
                _BAND_KEYS=ProjectTab._BAND_KEYS,
                _stretch_from_dict_positions=lambda dd: ProjectTab._stretch_from_dict_positions(None, dd)), d),
            **kw)
    pt = tab()
    rgb_stretch = {"viewer_stretch": {"mode": "percentile", "display_mode": "rgb", "band_basis": "file",
                                      "r_band": 34, "g_band": 22, "b_band": 10}}
    # the stretch names the bands (file bands): an RGB composite, a single band
    assert D.display_bands(pt, cube, rgb_stretch) == [34, 22, 10]
    assert D.display_bands(pt, cube, {"viewer_stretch": {"display_mode": "single", "band_basis": "file",
                                                         "display_band": 41}}) == [41]
    # one band named twice is still three channels
    twice = {"viewer_stretch": dict(rgb_stretch["viewer_stretch"], g_band=34)}
    assert D.display_bands(pt, cube, twice) == [34, 34, 10]
    # an automatic display: the saved display bands, else the first three
    assert D.display_bands(pt, cube, {"display_bands": [54, 34, 18]}) == [54, 34, 18]
    assert D.display_bands(pt, cube, {}) == [0, 1, 2]
    assert D.display_bands(pt, cube, {"viewer_stretch": {"mode": "percentile", "low_p": 2.0}}) == [0, 1, 2]
    # the bands chosen for the session, for a raster without its own
    assert D.display_bands(tab(_display_bands=[50, 30, 12]), cube, {}) == [50, 30, 12]
    assert D.display_bands(tab(_display_bands=[50, 30, 12]), cube, {"display_bands": [5, 4, 3]}) == [5, 4, 3]
    assert D.display_bands(tab(_display_bands=[50, 30, 12]), rgb, {}) == [0, 1, 2]
    # bands the file does not have, a band made by band math: not drawn from the file
    assert D.display_bands(pt, rgb, rgb_stretch) == [0, 1, 2]
    named = {"viewer_stretch": dict(rgb_stretch["viewer_stretch"], r_band="NDVI"), "display_bands": [7, 6, 5]}
    assert D.display_bands(pt, cube, named) == [7, 6, 5]
    # fewer than three bands: one, shown grey
    assert D.display_bands(pt, one, {}) == [0]
    # the look: the same stretch and bands, the same look
    a = D.display_look(pt, cube, rgb_stretch)
    assert a == D.display_look(pt, cube, {"viewer_stretch": dict(rgb_stretch["viewer_stretch"])})
    assert a[0] == (34, 22, 10)
    assert a != D.display_look(pt, cube, {"viewer_stretch": dict(rgb_stretch["viewer_stretch"], low_p=5.0)})
    assert a != D.display_look(pt, cube, {"viewer_stretch": dict(rgb_stretch["viewer_stretch"], b_band=11)})


@pytest.fixture
def cube_project(tmp_path, qapp, scene):
    """Two roots: R1 the RGB source with the crown, R2 the same ground as an
    8-band float cube whose bands 1-3 are noise (as the ~390 nm bands of a
    hyperspectral scene) and which the grid shows with its bands 4, 6, 8."""
    import shutil
    from PyQt5 import QtWidgets
    from ..project_tab import ProjectTab
    d = tmp_path / "proj"
    d.mkdir()
    src = str(tmp_path / "a_src.tif").replace("\\", "/")
    shutil.copyfile(scene.src, src)
    T = tifffile.imread(scene.tgt).astype(np.float32)
    rng = np.random.default_rng(7)
    cube_px = np.zeros(T.shape[:2] + (8,), np.float32)
    cube_px[:, :, :3] = rng.uniform(0.001, 0.004, T.shape[:2] + (3,))
    cube_px[:, :, 3] = T[:, :, 0] * 0.0004
    cube_px[:, :, 5] = T[:, :, 1] * 0.0009
    cube_px[:, :, 7] = T[:, :, 2] * 0.0002
    cube_px[:, :, 4] = 0.3
    cube_px[:, :, 6] = 0.6
    cube = str(tmp_path / "b_cube.tif").replace("\\", "/")
    gk = [1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 32721]
    tifffile.imwrite(cube, cube_px, photometric="minisblack", planarconfig="contig",
                     extratags=[(33922, "d", 6, (0, 0, 0, float(scene.tox), float(scene.toy), 0), True),
                                (33550, "d", 3, (float(scene.tgsd), float(scene.tgsd), 0), True),
                                (34735, "H", len(gk), tuple(gk), True)])
    ax = {"display_bands": [3, 5, 7],
          "viewer_stretch": {"mode": "percentile", "low_p": 2.0, "high_p": 98.0, "k_sigma": 1.0,
                             "min_val": None, "max_val": None, "per_channel": True, "clip": True,
                             "display_mode": "rgb", "display_band": None, "r_band": 3, "g_band": 5,
                             "b_band": 7, "band_basis": "file"}}
    json.dump(ax, open(d / "b_cube.ax", "w", encoding="utf-8"))
    data = {"project_name": "cube", "mode": "rgb_only", "root_offset": 0, "current_root_index": 0,
            "root_coordinates": {}, "rgb_folder_path": str(tmp_path), "batch_size": 1,
            "multispectral_root_names": ["R1", "R2"],
            "multispectral_image_data_groups": {"R1": [src], "R2": [cube]},
            "all_polygons": {"crown": {src: dict(scene.record(), name="crown", root="1")}}}
    json.dump(data, open(d / "project.json", "w", encoding="utf-8"))
    tabs = QtWidgets.QTabWidget()
    pt = ProjectTab("cube", tabs)
    pt.load_project(str(d))
    _pump(qapp, 10.0, lambda: len(pt.viewer_widgets) == 1 and all(
        getattr(w["viewer"], "_image", None) is not None for w in pt.viewer_widgets) and any(
        getattr(q.get("item"), "name", "") == "crown" for q in pt.viewer_widgets[0]["viewer"].polygons))
    yield pt, src, cube
    dlg = getattr(pt, "_canopy_finder_dialog", None)
    if dlg is not None:
        dlg.close()
        if dlg.browser is not None:
            dlg.browser.close()
    pt.deleteLater()


def _show_root(qapp, pt, index, fp):
    from ..canopy_finder_dialog import live_viewer_for
    pt._jump_to_index(index)
    assert _pump(qapp, 20.0, lambda: pt.current_root_index == index and not getattr(pt, "_load_busy", False)
                 and live_viewer_for(pt, fp) is not None
                 and getattr(live_viewer_for(pt, fp), "_image", None) is not None), "the root was not shown"
    _pump(qapp, 0.4)
    return live_viewer_for(pt, fp)


def test_a_tile_of_an_image_of_another_root_looks_like_that_image_in_the_grid(cube_project, qapp, monkeypatch):
    """Nathan, 2026-12-20: "the stretching in canopy browser is different from
    the one in the main viewer (mainly for the hyperspectral)". A crown
    searched from the RGB orthomosaic: the tile of a 284-band scene was drawn
    with the bands the SOURCE is shown with -- the scene's bands 1-3, grey
    noise -- and stretched by itself, while the grid showed the scene with the
    bands and the stretch chosen for it. A tile is now drawn with its own
    image's bands and stretch, also while the image is not on screen."""
    from .. import canopy_finder_dialog as D
    pt, src, cube = cube_project
    dlg = pt.open_canopy_finder("crown", src)
    dlg.rb_project.setChecked(True)
    dlg.cb_browser.setChecked(True)
    _run(qapp, dlg)
    b = dlg.browser
    assert b is not None and b.isVisible()
    e = next(x for x in b.entries if D._norm(x["fp"]) == D._norm(cube))
    assert b.ctx.bands == [0, 1, 2], "the search matches on the bands the source is shown with"
    assert D.live_viewer_for(pt, cube) is None, "precondition: the cube's root is not on screen"
    look = b._look_of(e)
    assert look[0] == (3, 5, 7)
    drawn_off_screen = _rgb_of(b._pixmap_for(e)[0])
    lim_off = b._limits_cache[(D._norm(cube), look)]
    # its root shown: the tile drawn before is the viewer's picture, level for level
    v = _show_root(qapp, pt, 1, cube)
    assert D._viewer_display_bands(pt, cube) == [3, 5, 7]
    live = D.viewer_band_limits(pt, cube)
    assert live is not None and sorted(live) == [3, 5, 7]
    assert np.allclose(lim_off[0], [live[k][0] for k in (3, 5, 7)], rtol=1e-4)
    assert np.allclose(lim_off[1], [live[k][1] for k in (3, 5, 7)], rtol=1e-4)
    assert b._look_of(e) == look, "on screen or not, the same look: nothing is read again"
    mean, worst = _tile_vs_viewer(b, pt, e)
    assert np.array_equal(_rgb_of(b._pixmap_for(e)[0]), drawn_off_screen)
    assert mean < 0.5 and worst <= 1, (mean, worst)
    # as it was: the source's bands
    monkeypatch.setattr(D, "display_bands", lambda *_a, **_k: [0, 1, 2])
    old_mean, _old_worst = _tile_vs_viewer(b, pt, e)
    assert old_mean > 20.0, old_mean
    monkeypatch.undo()
    # the stretch changed in the main window: the tile follows when the
    # browser is looked at again -- the picture only, the outline stays
    import copy
    b.refresh_entries()
    _pump(qapp, 0.3)
    tile = next(t for t, _w in b.tiles if t.entry is e or D._norm(t.entry["fp"]) == D._norm(cube))
    outline, before = tile.poly_item, _rgb_of(tile._pix_item.pixmap())
    assert b.refresh_pictures() == 0, "nothing changed: nothing drawn again"
    sp = copy.copy(v.stretch_params)
    sp.low_p, sp.high_p = 25.0, 75.0
    pt._stretch_apply_preview(sp, v, "R2")
    _pump(qapp, 0.2)
    assert D.viewer_band_limits(pt, cube) is not None, "a stretch applied from the dialog keeps its bands"
    assert b._look_of(tile.entry) != look
    assert b.refresh_pictures() == 1
    after = _rgb_of(tile._pix_item.pixmap())
    assert tile.poly_item is outline and not np.array_equal(after, before)
    mean, worst = _tile_vs_viewer(b, pt, tile.entry)
    assert mean < 0.5 and worst <= 1, (mean, worst)
    assert b.refresh_pictures() == 0
    # ... which is what the browser does by itself when it becomes the active window
    from PyQt5 import QtCore
    sp = copy.copy(v.stretch_params)
    sp.low_p, sp.high_p = 10.0, 90.0
    pt._stretch_apply_preview(sp, v, "R2")
    _pump(qapp, 0.2)
    drawn = []
    real = b.refresh_pictures
    monkeypatch.setattr(b, "refresh_pictures", lambda: drawn.append(real()))
    monkeypatch.setattr(b, "isActiveWindow", lambda: True)
    qapp.sendEvent(b, QtCore.QEvent(QtCore.QEvent.ActivationChange))
    _pump(qapp, 0.3)
    assert drawn == [1], drawn
    mean, worst = _tile_vs_viewer(b, pt, tile.entry)
    assert mean < 0.5 and worst <= 1, (mean, worst)
    # losing the focus draws nothing
    monkeypatch.setattr(b, "isActiveWindow", lambda: False)
    qapp.sendEvent(b, QtCore.QEvent(QtCore.QEvent.ActivationChange))
    _pump(qapp, 0.2)
    assert drawn == [1]


def test_a_root_shown_again_keeps_the_limits_of_its_pictures(cube_project, qapp):
    """A root shown a second time takes its pictures from the pixmap cache and
    renders nothing: its viewers had no stretch limits, so the canopy browser
    drew its tiles of that root with limits of its own (and a zoom tile was
    stretched by its own window). The limits are kept with the picture."""
    from .. import canopy_finder_dialog as D
    pt, src, cube = cube_project
    _show_root(qapp, pt, 1, cube)
    first = D.viewer_band_limits(pt, cube)
    assert first is not None
    _show_root(qapp, pt, 0, src)
    renders = []
    real = pt._render_with_viewer_stretch
    pt._render_with_viewer_stretch = lambda *a, **k: (renders.append(1), real(*a, **k))[1]
    try:
        v = _show_root(qapp, pt, 1, cube)
    finally:
        del pt._render_with_viewer_stretch
    assert not renders, "precondition: the picture came from the cache"
    again = D.viewer_band_limits(pt, cube)
    assert again is not None, "the cached picture came without its limits"
    assert again.keys() == first.keys() and all(np.allclose(again[k], first[k]) for k in first)
    assert v._preview_stretch_bounds["img_id"] == id(v.image_data.image)


def test_saving_from_the_browser_opens_no_window_and_keeps_its_size(geo_project, qapp, monkeypatch):
    """Save all rebuilt the browser's page twice. Each rebuild showed every
    tile's Save button, then every old tile, as a window of its own for a
    moment ("opening several windows"), threw away the tiles' zoom, and --
    the captions being as wide as their 86-character file names -- resized
    the browser, which stood 4,480 px wide on the gigante project."""
    from PyQt5 import QtCore, QtWidgets
    pt, imgs = geo_project
    dlg = pt.open_canopy_finder("crown", imgs[0])
    dlg.cb_browser.setChecked(True)
    dlg.cb_save.setChecked(False)
    _run(qapp, dlg)
    b = dlg.browser
    _pump(qapp, 0.3)
    assert len(b.tiles) == 3

    class Spy(QtCore.QObject):
        shown = []

        def eventFilter(self, o, ev):
            if ev.type() == QtCore.QEvent.Show and isinstance(o, QtWidgets.QWidget) and o.isWindow() \
                    and o is not b and o is not dlg:
                self.shown.append(type(o).__name__)
            return False
    spy = Spy()
    qapp.installEventFilter(spy)
    try:
        monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                            staticmethod(lambda *a, **k: QtWidgets.QMessageBox.No))
        size = (b.width(), b.height())
        before = [t for t, _w in b.tiles]
        zoomed = before[1]
        zoomed.scale(3.0, 3.0)
        scale = zoomed.view_scale()
        assert all(w._b_save.isEnabled() for t, w in b.tiles if t.entry["kind"] == "target")
        b._save_all()
        _pump(qapp, 0.5)
        assert [s for _r, _t, s in dlg.results] == ["saved", "saved"]
        assert spy.shown == [], f"windows shown by Save all: {spy.shown}"
        assert (b.width(), b.height()) == size
        assert [t for t, _w in b.tiles] == before, "the page was rebuilt"
        assert abs(zoomed.view_scale() - scale) < 1e-9, "the tile's zoom was lost"
        for t, w in b.tiles:
            assert not w._b_save.isEnabled()
            if t.entry["kind"] == "target":
                assert "saved" in w._head.full_text()
        # a page that IS rebuilt (another crown, a rejected image) opens no window either
        b._build_page()
        b._build_page()
        _pump(qapp, 0.5)
        assert spy.shown == [], f"windows shown by a rebuilt page: {spy.shown}"
        assert len(b.tiles) == 3 and (b.width(), b.height()) == size
    finally:
        qapp.removeEventFilter(spy)
    # a caption never sets the width of the window, however long the file name
    need = b.minimumSizeHint().width()
    name = b.tiles[0][1]._name
    name.set_full("AV320250206t194805_009_RFL_OBS_stacked_STACKED_HM_mosaicCoeffs_twostage_bands_ALL" * 4 + ".tif")
    b.tiles[1][1]._head.set_full("gigante_AVUELO · found · score 0.93 · saved · " * 12)
    b.title.set_full("3 image(s) with the crown — source " + "x" * 600)
    _pump(qapp, 0.3)
    assert b.minimumSizeHint().width() == need and (b.width(), b.height()) == size
    assert name.minimumSizeHint().width() == 0 and "…" in name.text() and name.text() != name.full_text()


def test_a_crown_picked_in_the_list_is_shown_in_the_grid(geo_project, qapp, scene):
    """The finder's polygon list did nothing in the grid: to see which crown a
    row was, the user had to find it by hand. A crown picked there -- a click,
    or the arrow keys -- is shown at once, as in the Polygon Manager's list:
    every viewer holding it goes to it at the zoom it has, with it, and only
    it, selected; a double-click zooms onto it."""
    from PyQt5 import QtCore, QtTest
    from ..canopy_finder_dialog import existing_record, live_viewer_for
    pt, imgs = geo_project
    a = np.linspace(0, 2 * math.pi, 13)[:-1]
    n = scene.B.shape[0]
    P2 = np.column_stack((0.72 * n + 30 * np.cos(a), 0.70 * n + 25 * np.sin(a)))
    pt.all_polygons["crown2"] = {imgs[0]: {"points": P2.tolist(), "coord_space": "image",
                                           "image_ref_size": {"w": n, "h": n}, "name": "crown2", "root": "1",
                                           "type": "polygon"}}
    try:
        pt._add_to_polygon_index("crown2", imgs[0])
    except Exception:
        pass
    v = live_viewer_for(pt, imgs[0])
    pt._schedule_polygons_for_viewer(v, v.image_data, delay_ms=0)
    assert _pump(qapp, 5.0, lambda: any(it.name == "crown2" for it in v.get_all_polygons()))
    dlg = pt.open_canopy_finder("crown", imgs[0])
    _wait_scan(qapp, dlg)
    rows = {dlg.group_list.item(i).data(QtCore.Qt.UserRole): i for i in range(dlg.group_list.count())}
    assert {"crown", "crown2"} <= set(rows)
    recs = {g: existing_record(pt, g, imgs[0])[1] for g in ("crown", "crown2")}

    def away():
        v.fitInView(v.sceneRect(), 1)
        for it in v.get_all_polygons():
            it.setSelected(False)
        _pump(qapp, 0.2)
        assert not _on_crown(v, recs["crown"]) and not _on_crown(v, recs["crown2"])
        v.scale(3.0, 3.0)
        v.centerOn(0, 0)

    def selected():
        return sorted(it.name for it in v.get_all_polygons() if it.isSelected())

    def there(g):
        return selected() == [g] and _on_crown(v, recs[g])
    # opening the window moved nothing
    _pump(qapp, 0.4)
    away()
    zoom = v.transform().m11()

    def mouse(action, g):
        it = dlg.group_list.item(rows[g])
        dlg.group_list.scrollToItem(it)
        action(dlg.group_list.viewport(), QtCore.Qt.LeftButton, pos=dlg.group_list.visualItemRect(it).center())
    # a click: there, at the zoom the viewer has; the crown clicked is the one to search
    mouse(QtTest.QTest.mouseClick, "crown2")
    assert _pump(qapp, 4.0, lambda: there("crown2")), selected()
    assert v.transform().m11() == pytest.approx(zoom) and dlg.selected_groups() == ["crown2"]
    # the arrow keys
    v.centerOn(0, 0)
    QtTest.QTest.keyClick(dlg.group_list, QtCore.Qt.Key_Up)
    assert _pump(qapp, 4.0, lambda: there("crown")), selected()
    assert v.transform().m11() == pytest.approx(zoom) and dlg.selected_groups() == ["crown"]
    # the same row clicked again: shown again
    away()
    mouse(QtTest.QTest.mouseClick, "crown")
    assert _pump(qapp, 4.0, lambda: there("crown")), selected()
    # a double-click: zoomed onto it
    mouse(QtTest.QTest.mouseClick, "crown2")
    mouse(QtTest.QTest.mouseDClick, "crown2")
    assert _pump(qapp, 4.0, lambda: there("crown2") and v.transform().m11() > 1.2 * zoom), v.transform().m11()
    # the window closed: its list no longer moves the grid
    away()
    dlg.close()
    dlg._crown_picked("crown2")
    _pump(qapp, 0.6)
    assert not _on_crown(v, recs["crown2"]) and selected() == []


def _second_crown(pt, imgs, scene, qapp, name="crown2"):
    """A second crown on the source image, drawn in its viewer."""
    from ..canopy_finder_dialog import live_viewer_for
    a = np.linspace(0, 2 * math.pi, 13)[:-1]
    n = scene.B.shape[0]
    P2 = np.column_stack((0.72 * n + 30 * np.cos(a), 0.70 * n + 25 * np.sin(a)))
    pt.all_polygons[name] = {imgs[0]: {"points": P2.tolist(), "coord_space": "image",
                                       "image_ref_size": {"w": n, "h": n}, "name": name, "root": "1",
                                       "type": "polygon"}}
    try:
        pt._add_to_polygon_index(name, imgs[0])
    except Exception:
        pass
    v = live_viewer_for(pt, imgs[0])
    pt._schedule_polygons_for_viewer(v, v.image_data, delay_ms=0)
    assert _pump(qapp, 5.0, lambda: any(it.name == name for it in v.get_all_polygons()))
    return v


def test_a_crown_picked_in_the_list_stays_on_the_root_shown(geo_project, qapp, monkeypatch):
    """A crown picked in the finder's list took the grid to the root of the
    image the crown is searched from whenever that image was not on screen --
    also when the root shown held the crown (its results just saved there):
    "sending the user to another root". As in the Polygon Manager and the
    Annotator, the crown is shown on the root on screen when it is there; the
    grid changes root only when no viewer on screen holds it."""
    from ..canopy_finder_dialog import existing_record, live_viewer_for
    pt, imgs = geo_project
    dlg = pt.open_canopy_finder("crown", imgs[0])
    _wait_scan(qapp, dlg)
    went = []
    monkeypatch.setattr(pt, "go_to_root_id", lambda rid: went.append(("id", rid)), raising=False)
    monkeypatch.setattr(pt, "_jump_to_index", lambda i: went.append(("index", i)), raising=False)
    monkeypatch.setattr(pt, "get_root_by_filepath", lambda fp: "ELSEWHERE", raising=False)
    monkeypatch.setattr(pt, "root_id_mapping", {"ELSEWHERE": 7}, raising=False)
    # the crown is searched from an image of another root, not on screen
    monkeypatch.setattr(dlg, "crown_source", lambda g: "Z:/elsewhere/not_on_screen.tif")
    v = live_viewer_for(pt, imgs[0])
    rec = existing_record(pt, "crown", imgs[0])[1]
    v.fitInView(v.sceneRect(), 1)
    assert not _on_crown(v, rec)
    # ...but the root on screen holds it: shown here, no change of root
    assert dlg.show_crown("crown") is True
    _pump(qapp, 0.6)
    assert went == [], f"the grid was sent to another root: {went}"
    assert _on_crown(v, rec)
    assert [it.name for it in v.get_all_polygons() if it.isSelected()] == ["crown"]
    # a crown no viewer on screen holds: the grid goes to the image it is searched from, once
    assert dlg.show_crown("no such crown here") is False
    assert went == [("id", 7)]
    _pump(qapp, 0.7)                        # it looks again while that root loads; it does not go again
    assert went == [("id", 7)]
    # ...and not at all when that image's root is the one on screen (it is only loading)
    dlg._crown_nav = None
    went.clear()
    monkeypatch.setattr(pt, "get_root_by_filepath", lambda fp: "R1", raising=False)
    assert dlg.show_crown("no such crown here") is False
    assert went == []
    dlg._crown_nav = None


def test_a_polygon_clicked_in_a_viewer_is_found_in_the_finders_list(geo_project, qapp, scene):
    """With thousands of crowns on the source image, the crown the user was
    looking at had to be found by hand in the finder's list. A polygon clicked
    in a viewer now takes the list to its row, as it does in the Polygon
    Manager; the viewers are left where they are."""
    from PyQt5 import QtCore
    pt, imgs = geo_project
    v = _second_crown(pt, imgs, scene, qapp)
    dlg = pt.open_canopy_finder("crown", imgs[0])
    _wait_scan(qapp, dlg)
    _pump(qapp, 0.4)
    item = next(it for it in v.get_all_polygons() if it.name == "crown2")
    assert dlg.group == "crown" and dlg.group_list.currentItem().data(QtCore.Qt.UserRole) == "crown"

    def view():
        return (round(v.transform().m11(), 6), v.horizontalScrollBar().value(), v.verticalScrollBar().value())
    v.fitInView(v.sceneRect(), 1)
    before = view()
    pt._on_viewer_polygon_pressed(item, v)
    _pump(qapp, 0.6)                        # longer than the list's own click delay
    cur = dlg.group_list.currentItem()
    assert cur is not None and cur.data(QtCore.Qt.UserRole) == "crown2" and cur.isSelected()
    assert dlg.group == "crown2", "the crown clicked drives the image list, as a click on its row does"
    assert dlg.group_list.viewport().rect().intersects(dlg.group_list.visualItemRect(cur))
    assert view() == before, "the viewers were moved: the user is already looking at the crown"
    assert dlg.selected_groups() == ["crown2"], "as in the Polygon Manager: the row clicked, and no other"
    # with Ctrl it joins the others
    assert dlg.highlight_group("crown", additive=True) is not None
    assert dlg.selected_groups() == ["crown", "crown2"] and dlg.group == "crown"
    dlg.highlight_group("crown2")
    # a crown that is not in the list (not on the source image): nothing changes
    assert dlg.highlight_group("other") is None
    assert dlg.group == "crown2"
    # a search is running: the row is shown, the search's crown is left alone
    class Busy:
        def isRunning(self):
            return True
    worker, dlg.worker = dlg.worker, Busy()
    try:
        assert dlg.highlight_group("crown") is not None
        assert dlg.group_list.currentItem().data(QtCore.Qt.UserRole) == "crown"
        assert dlg.group == "crown2"
    finally:
        dlg.worker = worker
    # hidden by the search: left hidden
    dlg.crowns.search.setText("crown2")
    assert dlg.highlight_group("crown") is None
    dlg.crowns.search.setText("")
    # the window closed: a click in a viewer no longer reaches it
    dlg.highlight_group("crown2")
    dlg.close()
    pt._on_viewer_polygon_pressed(next(it for it in v.get_all_polygons() if it.name == "crown"), v)
    assert dlg.group == "crown2"


def _area(pts):
    p = np.asarray(pts, np.float64).reshape(-1, 2)
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def test_a_browser_tile_is_edited_with_the_viewers_tools(geo_project, qapp, monkeypatch):
    """The canopy browser could move an outline and drag its vertices; the
    viewer's other tools were missing. A tile now has them, under the same
    names and keys -- - / + (the viewer's own step and geometry), "Edit this
    polygon" (draw it again), Ctrl+Z -- and the grid follows every change: the
    dashed outline of a crown not saved yet, the saved polygon afterwards."""
    from PyQt5 import QtCore, QtTest, QtWidgets
    from ..canopy_finder_dialog import existing_record, live_viewer_for
    pt, imgs = geo_project
    dlg = pt.open_canopy_finder("crown", imgs[0])
    dlg.cb_browser.setChecked(True)
    dlg.cb_save.setChecked(False)
    _run(qapp, dlg)
    b = dlg.browser
    _pump(qapp, 0.4)
    tile, box = next((t, w) for t, w in b.tiles if t.entry["kind"] == "target")
    e = tile.entry
    row = e["row"]
    v = live_viewer_for(pt, e["fp"])
    dashed = [it for vv, it in dlg._temp_items if vv is v and it.row == row]
    assert len(dashed) == 1, "the found crown is drawn dashed in the grid"

    def grid_area():
        poly = dashed[0].mapToScene(dashed[0].polygon())
        return _area([(poly.at(i).x(), poly.at(i).y()) for i in range(poly.count())])
    a0, g0 = _area(e["pts"]), grid_area()
    assert abs(a0 - g0) / a0 < 0.02
    assert box._b_minus.isEnabled() and box._b_plus.isEnabled() and box._b_draw.isEnabled()

    # - : one step smaller, the shape kept, as the key does on a polygon in a viewer
    p0 = np.asarray(e["pts"], float).copy()
    box._b_minus.click()
    p1 = np.asarray(e["pts"], float)
    a1 = _area(p1)
    assert a1 < 0.95 * a0
    assert p1.shape == p0.shape
    mid = (p0.min(axis=0) + p0.max(axis=0)) / 2
    assert np.allclose(p1, mid + (p0 - mid) / (1 + pt.polygon_resize_step), atol=1e-6)
    assert abs(grid_area() - a1) / a1 < 0.02, "the dashed outline in the grid did not follow"
    assert np.allclose(dlg.results[row][0].raw_pts, e["pts"])
    # + key on the tile
    QtTest.QTest.keyClick(tile, QtCore.Qt.Key_Plus)
    a2 = _area(e["pts"])
    assert a2 > 1.05 * a1 and abs(grid_area() - a2) / a2 < 0.02
    # Ctrl+Z twice: back where it was, in the tile and in the grid
    QtTest.QTest.keyClick(tile, QtCore.Qt.Key_Z, QtCore.Qt.ControlModifier)
    assert abs(_area(e["pts"]) - a1) < 1e-6 * a0
    QtTest.QTest.keyClick(tile, QtCore.Qt.Key_Z, QtCore.Qt.ControlModifier)
    assert abs(_area(e["pts"]) - a0) < 1e-6 * a0 and abs(grid_area() - a0) / a0 < 0.02
    assert not tile.can_undo() and tile.undo() is False

    # an outline of hundreds of vertices (Smart Canopy's, a shapefile's) gets
    # a handle every few of them, as in a viewer
    ang = np.linspace(0, 2 * math.pi, 301)[:-1]
    ctr = np.asarray(e["pts"]).mean(axis=0)
    assert tile.set_points(np.column_stack((ctr[0] + 20 * np.cos(ang), ctr[1] + 20 * np.sin(ang))))
    tile.set_editable(True)
    assert 50 <= len(tile._handles) <= tile.MAX_HANDLES
    assert all(0 <= h.idx < 300 for h in tile._handles)
    tile.set_editable(False)
    assert tile.undo() and abs(_area(e["pts"]) - a0) < 1e-6 * a0

    # a vertex dragged by its handle: one step back per drag, none for a plain click
    from PyQt5 import QtGui

    def mouse(kind, pos, button, buttons):
        ev = QtGui.QMouseEvent(kind, QtCore.QPointF(pos), QtCore.QPointF(tile.viewport().mapToGlobal(pos)),
                               button, buttons, QtCore.Qt.NoModifier)
        QtWidgets.QApplication.sendEvent(tile.viewport(), ev)
    tile.set_editable(True)
    h = tile._handles[0]
    at = tile.mapFromScene(h.pos())
    mouse(QtCore.QEvent.MouseButtonPress, at, QtCore.Qt.LeftButton, QtCore.Qt.LeftButton)
    mouse(QtCore.QEvent.MouseButtonRelease, at, QtCore.Qt.LeftButton, QtCore.Qt.NoButton)
    assert not tile.can_undo(), "a click on a handle that moved nothing is not a change"
    first = np.array(e["pts"][0], copy=True)
    to = at + QtCore.QPoint(14, 9)
    mouse(QtCore.QEvent.MouseButtonPress, at, QtCore.Qt.LeftButton, QtCore.Qt.LeftButton)
    mouse(QtCore.QEvent.MouseMove, at + QtCore.QPoint(7, 4), QtCore.Qt.NoButton, QtCore.Qt.LeftButton)
    mouse(QtCore.QEvent.MouseMove, to, QtCore.Qt.NoButton, QtCore.Qt.LeftButton)
    mouse(QtCore.QEvent.MouseButtonRelease, to, QtCore.Qt.LeftButton, QtCore.Qt.NoButton)
    assert not np.allclose(e["pts"][0], first), "the handle did not move its vertex"
    assert tile.can_undo() and tile.undo()
    assert np.allclose(e["pts"][0], first) and not tile.can_undo()
    tile.set_editable(False)

    # "Edit this polygon": drawn again with the mouse -- three clicks, a double-click
    c = np.asarray(e["pts"]).mean(axis=0) - (e["x0"], e["y0"])
    r = 0.5 * float(np.ptp(np.asarray(e["pts"]), axis=0).max())
    corners = [(c[0] - r, c[1] - r), (c[0] + r, c[1] - r), (c[0] + r, c[1] + r), (c[0] - r, c[1] + r)]
    box._b_draw.click()
    assert tile.drawing() and box._b_draw.isChecked()
    assert b._resize_outline(tile, -1) is False, "- / + wait for the redraw to end"
    vp = tile.viewport()
    for k, (x, y) in enumerate(corners):
        pos = tile.mapFromScene(QtCore.QPointF(x, y))
        QtTest.QTest.mouseClick(vp, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, pos)
        if k == 3:
            QtTest.QTest.mouseDClick(vp, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, pos)
    assert not tile.drawing() and not box._b_draw.isChecked()
    assert len(e["pts"]) == 4
    assert abs(_area(e["pts"]) - (2 * r) ** 2) < 0.1 * (2 * r) ** 2
    assert abs(grid_area() - _area(e["pts"])) / _area(e["pts"]) < 0.03
    # Esc keeps the outline; fewer than three vertices too
    kept = np.array(e["pts"], copy=True)
    tile.start_redraw()
    QtTest.QTest.mouseClick(vp, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, tile.mapFromScene(QtCore.QPointF(*corners[0])))
    QtTest.QTest.keyClick(tile, QtCore.Qt.Key_Escape)
    assert not tile.drawing() and np.array_equal(e["pts"], kept)
    tile.start_redraw()
    QtTest.QTest.mouseClick(vp, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, tile.mapFromScene(QtCore.QPointF(*corners[0])))
    assert tile.finish_redraw() is False and np.array_equal(e["pts"], kept)
    tile.undo()                             # the crown as it was found
    assert abs(_area(e["pts"]) - a0) < 1e-6 * a0

    # the right-click menu: a viewer's names
    names = [a[0] for a in b.tile_menu_actions(tile) if a]
    for want_name in ("Zoom to polygon", "Edit this polygon", "Edit vertices", "Show in grid"):
        assert want_name in names
    assert any(n.startswith("Shrink") for n in names) and any(n.startswith("Grow") for n in names)

    # saved: the polygon in the grid follows an edit made here
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", staticmethod(lambda *a, **k: QtWidgets.QMessageBox.No))
    b._save(e)
    assert _pump(qapp, 5.0, lambda: any(it.name == "crown" for it in v.get_all_polygons()))
    assert b._saved_state(e) == "saved"
    s0 = _area(existing_record(pt, "crown", e["fp"])[1]["points"])
    assert b._resize_outline(tile, -1) is True
    s1 = _area(existing_record(pt, "crown", e["fp"])[1]["points"])
    assert s1 < 0.95 * s0, "the saved record did not follow the edit"

    def drawn_area():
        its = [it for it in v.get_all_polygons() if it.name == "crown"]
        if len(its) != 1:
            return None
        poly = its[0].mapToScene(its[0].polygon)
        return _area([(poly.at(i).x(), poly.at(i).y()) for i in range(poly.count())])
    assert _pump(qapp, 5.0, lambda: drawn_area() is not None and abs(drawn_area() - g0 * s1 / s0) < 0.03 * g0), \
        (drawn_area(), g0 * s1 / s0)


# ─────────────────── what a review of the Find canopy module found ───────────────────
def test_the_crown_selected_is_searched_with_its_own_outline(geo_project, qapp, scene, monkeypatch):
    """The crown searched is the one selected, whatever the image list was
    last made for: a crown clicked in a viewer while a search runs leaves that
    search's list alone, and the next Find is of that crown, with its outline.
    (With a tick per crown, crown A ticked was once saved with the outline of
    crown B, highlighted.) With no row selected nothing is searched."""
    from ..canopy_finder_dialog import existing_record
    pt, imgs = geo_project
    _second_crown(pt, imgs, scene, qapp)
    dlg = pt.open_canopy_finder("crown2", imgs[0])
    dlg.cb_browser.setChecked(False)
    _wait_scan(qapp, dlg)
    assert dlg.selected_groups() == ["crown2"]

    class Busy:
        def isRunning(self):
            return True
    worker, dlg.worker = dlg.worker, Busy()
    assert dlg.highlight_group("crown") is not None
    dlg.worker = worker
    assert dlg.group == "crown2" and dlg.selected_groups() == ["crown"]
    dlg.start()                             # (its images are looked for first)
    assert _pump(qapp, 60, lambda: dlg.worker is not None and not dlg.worker.isRunning() and bool(dlg.results))
    _pump(qapp, 0.6)
    assert dlg.group == "crown" and {t["group"] for _r, t, _s in dlg.results} == {"crown"}
    assert [r.status for r, _t, _s in dlg.results] == ["found", "found"]
    for fp in imgs[1:]:
        _k, rec = existing_record(pt, "crown", fp)
        assert rec is not None and np.abs(np.asarray(rec["points"]) - scene.truth()).max() < 1.0, \
            "the crown selected was saved with another crown's outline"
        assert existing_record(pt, "crown2", fp)[1] is None, "a crown not selected was searched"
    said, found = [], list(dlg.results)
    monkeypatch.setattr(dlg, "_say", lambda title, text, warn=False: said.append(text))
    dlg.group_list.clearSelection()
    assert not dlg.btn_find.isEnabled()
    dlg.start()
    assert said == ["Select at least one crown to search for."] and dlg.results == found


def test_a_search_after_a_root_change_is_of_the_root_now_shown(cube_project, qapp, monkeypatch):
    """"Viewers of this root": the image list is made when the window opens or
    a crown is picked. After a root change, Find searched the list as it
    stood -- the images of the root left behind. It is made again first."""
    from .. import canopy_finder_dialog as D
    pt, src, cube = cube_project
    dlg = pt.open_canopy_finder("crown", src)
    dlg.cb_browser.setChecked(False)
    said = []
    monkeypatch.setattr(dlg, "_say", lambda *a, **k: said.append(a))
    dlg.rb_root.setChecked(True)
    _pump(qapp, 30, lambda: dlg.scan_worker is None or not dlg.scan_worker.isRunning())
    _pump(qapp, 0.2)
    assert _targets(dlg) == [], "root 1 holds the source image alone"
    listed = dlg._listed_key
    assert listed is not None and listed == dlg._scope_key()
    _show_root(qapp, pt, 1, cube)
    assert dlg._scope_key() != listed, "the root shown is part of what the list depends on"
    dlg.start()
    assert _pump(qapp, 60, lambda: dlg.worker is not None and not dlg.worker.isRunning() and bool(dlg.results))
    _pump(qapp, 0.6)
    assert not said, said
    assert [D._norm(t["fp"]) for _r, t, _s in dlg.results] == [D._norm(cube)]
    assert dlg._listed_key == dlg._scope_key()


def test_a_scan_that_ends_late_does_not_replace_the_list_on_screen(geo_project, qapp):
    """A list being made for crown A while the user goes to crown B, whose
    list is kept from before: A's list arrived later and replaced B's on
    screen. It is kept for when A is asked again, and nothing else."""
    pt, imgs = geo_project
    dlg = pt.open_canopy_finder("crown", imgs[0])
    _wait_scan(qapp, dlg)
    shown = [dlg.target_list.item(i).text() for i in range(dlg.target_list.count())]
    assert len(_targets(dlg)) == 2
    late = ("root", None, "another image", "a crown left behind", 0, 1, None)
    dlg._scan_key = None
    dlg._on_scan_done(late, dlg.scan_worker, [], "nothing near this crown", None)
    assert [dlg.target_list.item(i).text() for i in range(dlg.target_list.count())] == shown
    assert late in dlg._scan_cache and dlg._listed_key == dlg._scope_key()
    assert dlg.btn_find.isEnabled()


def test_a_closed_window_does_nothing_more_when_its_search_ends(geo_project, qapp):
    """Closing the window (or Esc, which only hid it) while it searched: the
    search's last signals arrived afterwards and opened the canopy browser and
    moved the viewers of a window no longer there."""
    from PyQt5 import QtCore
    from ..canopy_finder_dialog import existing_record
    pt, imgs = geo_project
    dlg = pt.open_canopy_finder("crown", imgs[0])
    dlg.cb_browser.setChecked(True)
    dlg.cb_zoom.setChecked(True)
    _wait_scan(qapp, dlg)
    views = [(w["viewer"], w["viewer"].transform()) for w in pt.viewer_widgets]
    dlg.start()
    assert dlg.worker is not None
    dlg.close()                                  # waits for the worker; its signals are still queued
    assert dlg._closed and not dlg.isVisible()
    _pump(qapp, 30, lambda: not dlg.worker.isRunning())
    _pump(qapp, 1.5)
    assert dlg.browser is None or not dlg.browser.isVisible(), "the browser opened by itself"
    assert all(v.transform() == t for v, t in views), "a viewer was moved"
    assert not dlg._temp_items
    # what the search saved before it was stopped is written, like after Stop
    for r, t, s in dlg.results:
        if s == "saved":
            assert existing_record(pt, "crown", t["fp"])[1] is not None
    # shown again and run: everything as before
    dlg.show()
    assert not dlg._closed
    dlg.cb_browser.setChecked(False)
    _run(qapp, dlg)
    assert dlg.results and all(r.status == "found" for r, _t, _s in dlg.results)
    # Esc is the close button, not a hide
    dlg.reject()
    assert dlg._closed and not dlg.isVisible()
    dlg.show()
    assert dlg.isVisible() and not dlg._closed


def test_a_replaced_crown_keeps_what_is_not_its_outline(geo_project, qapp, scene):
    """Replacing a crown kept its `properties` only: the Annotator's painted
    patches and the mask flag were dropped. And each replaced crown wrote a
    zip through the re-projection backup, which keeps five per image: thirty
    crowns replaced on an orthomosaic left five backups."""
    import zipfile
    from ..canopy_finder_dialog import existing_record, save_found_record
    pt, imgs = geo_project
    dlg = pt.open_canopy_finder("crown", imgs[0])
    dlg.cb_browser.setChecked(False)
    _run(qapp, dlg)
    fp = imgs[1]
    key, rec = existing_record(pt, "crown", fp)
    ref = dict(rec["image_ref_size"])
    old_pts = [tuple(p) for p in rec["points"]]
    ring = [[100.0, 100.0], [140.0, 100.0], [140.0, 130.0]]
    rec["annotator_patches"] = {"flush": {"polygons": [[ring]], "area_px": 600.0, "value": "yes"}}
    rec["is_mask_polygon"] = True
    rec["properties"] = {"species": "Dipteryx"}
    new_pts = [(x + 3.0, y - 2.0) for x, y in old_pts]
    assert save_found_record(pt, "crown", fp, new_pts, ref, replace=True) == "replaced"
    _k, now = existing_record(pt, "crown", fp)
    assert [tuple(p) for p in now["points"]] == new_pts
    assert now["properties"] == {"species": "Dipteryx"} and now["is_mask_polygon"] is True
    patch = now["annotator_patches"]["flush"]
    assert patch["value"] == "yes" and np.allclose(patch["polygons"][0][0], ring), "the same image pixels"
    assert patch["basis"] == {"w": float(ref["w"]), "h": float(ref["h"])}
    # the same crown at half the basis: its patches are re-expressed with it
    half = {"w": ref["w"] // 2, "h": ref["h"] // 2}
    assert save_found_record(pt, "crown", fp, [(x / 2, y / 2) for x, y in new_pts], half, replace=True) == "replaced"
    _k, now = existing_record(pt, "crown", fp)
    sx, sy = half["w"] / float(ref["w"]), half["h"] / float(ref["h"])
    assert np.allclose(now["annotator_patches"]["flush"]["polygons"][0][0], np.asarray(ring) * (sx, sy), atol=1e-3)
    # one zip for the image and the day, holding the outline as it was BEFORE the first replacement
    bk = os.path.join(pt.project_folder, "polygons", ".reproject_backup")
    base = os.path.splitext(os.path.basename(fp))[0]
    zips = [f for f in os.listdir(bk) if base in f]
    assert len(zips) == 1 and zips[0].endswith(f"_{base}.found.zip"), zips
    with zipfile.ZipFile(os.path.join(bk, zips[0])) as z:
        assert z.namelist() == [f"crown_{base}_polygons.json"]
        kept = json.loads(z.read(z.namelist()[0]).decode("utf-8"))
    assert [tuple(p) for p in kept["points"]] == old_pts
    assert not any(f.endswith(f"_{base}.zip") for f in os.listdir(bk)), \
        "a Find canopy backup must not count among the image's five re-projection backups"


def test_only_crowns_of_the_same_image_pair_stand_in_for_a_crown(qapp, monkeypatch):
    """The neighbour fallback (a crown whose image shift was not measured is
    placed by the other crowns of the run): the crowns drawn on ANOTHER source
    image measured the shift of another pair of images."""
    import types
    from ..canopy_finder_dialog import CanopyFindWorker
    w = CanopyFindWorker("A.tif", [], {}, {})
    w._src_of = {"a1": "A.tif", "a2": "A.tif", "b1": "B.tif", "b2": "B.tif"}
    monkeypatch.setattr(CF, "crown_latlon", lambda geo, c: (-9.0, -79.0))
    ctx = types.SimpleNamespace(geo=None, raw_pts=[[0, 0], [1, 0], [1, 1]])
    by = {g: ctx for g in w._src_of}

    def res(g, de):
        r = types.SimpleNamespace(extra={"ortho_shift": {"ok": True, "dE": de, "dN": 0.0}}, status="found",
                                  record_points=[[0, 0], [1, 0], [1, 1]], image_ref_size={"w": 10, "h": 10})
        return r, {"group": g, "fp": "T.tif"}
    results = [res("a1", 1.0), res("a2", 2.0), res("b1", 30.0)]
    assert [s["dE"] for s in w._neighbour_shifts({"group": "b2", "fp": "T.tif"}, results, by)] == [30.0]
    assert sorted(s["dE"] for s in w._neighbour_shifts({"group": "a2", "fp": "T.tif"}, results, by)) == [1.0]
    recs = {"a1": {"points": []}, "a2": {"points": []}}
    assert w._neighbour_records({"group": "b2", "fp": "T.tif"}, results, recs) == []
    assert [n["group"] for n in w._neighbour_records({"group": "a2", "fp": "T.tif"}, results, recs)] == ["a1"]


def test_a_file_that_could_not_be_read_is_asked_again(tmp_path, monkeypatch, scene):
    """A read that failed (a network drive that stalled) was remembered as an
    answer: the frame "has no GPS", the GeoTIFF "is a plain TIFF" -- for good,
    the caches being on disk and keyed on a file that had not changed."""
    from .. import canopy_finder_meta as M
    from .. import shapefile_io as SIO
    jpg = _jpg_with_gps(str(tmp_path / "frame_0001.jpg"), -9.15, -79.85)
    real = M._head_meta

    def stalled(p):
        raise TimeoutError("the drive did not answer")
    monkeypatch.setattr(M, "_head_meta", stalled)
    M.fetch([jpg], full=False)
    assert M.get_meta(jpg, full=False) is None, "an unread file was stored as a file without GPS"
    assert jpg not in M.positions([jpg])
    monkeypatch.setattr(M, "_head_meta", real)
    pos = M.positions([jpg])
    assert jpg in pos and abs(pos[jpg][0] + 9.15) < 1e-3
    # a GeoTIFF whose header could not be read: not known, and not kept as "no georeference"
    tif = str(tmp_path / "ortho.tif")
    import shutil
    shutil.copyfile(scene.src, tif)
    open_target = SIO._tiff_open_target

    def no_answer(p):
        raise OSError("the drive did not answer")
    monkeypatch.setattr(SIO, "_tiff_open_target", no_answer)
    assert CF.georef_known(tif) == (None, False) and CF.georef(tif) is None
    monkeypatch.setattr(SIO, "_tiff_open_target", open_target)
    g, known = CF.georef_known(tif)
    assert known and g is not None and g.raw_w == scene.B.shape[1]
    # a TIFF that is read and has no georeference IS known
    plain = str(tmp_path / "plain.tif")
    tifffile.imwrite(plain, np.zeros((40, 50, 3), np.uint8), photometric="rgb")
    assert CF.georef_known(plain) == (None, True)


def test_a_failed_replay_of_a_rotated_image_is_not_read_as_raw(tmp_path):
    """The .ax replay of an image failed: its raw pixels were read instead, at
    the coordinates of the frame the .ax makes -- for a cropped or rotated
    image, another place. Only an .ax that leaves the geometry alone falls
    back to the raw pixels."""
    import types
    jpg = _jpg_with_gps(str(tmp_path / "f.jpg"), -9.0, -79.0, size=(120, 160))
    pt = types.SimpleNamespace(_get_export_image=lambda fp: (None, {"error": "out of memory"}))
    frames = CF.Frames(pt)
    with pytest.raises(IOError, match="could not be replayed"):
        frames.read(jpg, {"rotate": 90}, 0, 0, 20, 20, [0, 1, 2])
    arr, valid, _f, _o = frames.read(jpg, {"nodata_values": [0], "nodata_enabled": True}, 0, 0, 20, 20, [0, 1, 2])
    assert arr.shape == (20, 20, 3)


def test_an_exported_jpeg_shows_each_image_with_its_own_bands(scene, tmp_path):
    """The JPEG export picked a target crop's bands with the SOURCE's band
    numbers: a hyperspectral scene found from an RGB orthomosaic was written
    with its bands 1-3 (noise). `bands_of` gives the bands each image is
    displayed with."""
    T = tifffile.imread(scene.tgt).astype(np.float32)
    rng = np.random.default_rng(11)
    cube_px = np.zeros(T.shape[:2] + (8,), np.float32)
    cube_px[:, :, :3] = rng.uniform(0.001, 0.004, T.shape[:2] + (3,))
    for k, b in enumerate((3, 5, 7)):
        cube_px[:, :, b] = T[:, :, k] * 0.0005
    cube = str(tmp_path / "cube.tif")
    gk = [1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 32721]
    tifffile.imwrite(cube, cube_px, photometric="minisblack", planarconfig="contig",
                     extratags=[(33922, "d", 6, (0, 0, 0, float(scene.tox), float(scene.toy), 0), True),
                                (33550, "d", 3, (float(scene.tgsd), float(scene.tgsd), 0), True),
                                (34735, "H", len(gk), tuple(gk), True)])
    ctx = CF.prepare_source(scene.src, scene.record(), {}, {"method": "geo"})
    r_cube = CF.find_in_target(ctx, cube, {}, {"method": "geo"})
    r_rgb = CF.find_in_target(ctx, scene.tgt, {}, {"method": "geo"})
    assert r_cube.has_polygon and r_rgb.has_polygon

    def grey(folder, result, **kw):
        _d, files = CF.export_crowns(ctx, [result], str(tmp_path / folder), fmt="jpg", **kw)
        f = next(x for x in files if "_SOURCE_" not in x and x.lower().endswith(".jpg"))
        return cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_GRAYSCALE).astype(np.float64)
    want = grey("rgb", r_rgb)
    own = grey("own", r_cube, bands_of=lambda fp: [3, 5, 7])
    src_numbers = grey("src", r_cube)
    assert own.shape == want.shape == src_numbers.shape
    corr = lambda a, b: float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    assert corr(own, want) > 0.9, "the crop is the scene's own picture"
    assert abs(corr(src_numbers, want)) < 0.3, "(the source's band numbers in it: noise)"


def test_the_alignment_spots_keep_their_corners(geo_project, qapp):
    """Shrink, grow and "Edit this polygon" give an outline other vertices. An
    alignment spot is its four corners, matched one for one: the browser of
    "Align viewers" does not offer them (a grown spot had 68 vertices and the
    re-fit failed; a shrunk one came back with its corners in another order)."""
    from PyQt5 import QtCore, QtTest
    from ..view_alignment_dialog import AlignmentDialog
    assert AlignmentDialog.browser_outline_tools is False
    pt, imgs = geo_project
    dlg = pt.open_canopy_finder("crown", imgs[0])
    dlg.cb_browser.setChecked(True)
    dlg.cb_save.setChecked(False)
    _run(qapp, dlg)
    b = dlg.browser
    assert b.outline_tools, "the finder's own browser has the tools"
    b.outline_tools = False                       # as a browser made for the alignment window
    b._build_page()
    _pump(qapp, 0.3)
    tile, box = next((t, w) for t, w in b.tiles if t.entry["kind"] == "target")
    before = np.array(tile.entry["pts"], copy=True)
    assert tile.fixed_vertices
    assert box._b_minus.isHidden() and box._b_plus.isHidden() and box._b_draw.isHidden()
    assert b._resize_outline(tile, +1) is False and b._resize_outline(tile, -1) is False
    QtTest.QTest.keyClick(tile, QtCore.Qt.Key_Plus)
    assert tile.start_redraw() is False and not tile.drawing()
    assert tile.set_points(np.vstack([before, before[:1] + 5.0])) is False
    assert np.array_equal(tile.entry["pts"], before)
    texts = [a[0] for a in b.tile_menu_actions(tile) if a is not None]
    assert "Edit vertices" in texts and "Zoom to polygon" in texts
    assert not any(t.startswith(("Edit this polygon", "Shrink", "Grow")) for t in texts), texts
    # the vertices themselves are still moved: the same number of them
    assert tile.set_points(before + (4.0, -3.0)) is True
    assert np.allclose(tile.entry["pts"], before + (4.0, -3.0))


def test_a_save_or_a_click_in_the_browser_is_not_a_move(geo_project, qapp, monkeypatch):
    """Saving a tile, or clicking a vertex handle without dragging it, marked
    the result as "moved by the user" (and rewrote a saved crown's record);
    Save left the dashed "not saved" outline over the crown in the grid; and
    Ctrl+Z while drawing an outline again took a change of the OLD outline
    back under it."""
    from PyQt5 import QtCore, QtGui, QtTest, QtWidgets
    from ..canopy_finder_dialog import existing_record, live_viewer_for
    pt, imgs = geo_project
    dlg = pt.open_canopy_finder("crown", imgs[0])
    dlg.cb_browser.setChecked(True)
    dlg.cb_save.setChecked(False)
    _run(qapp, dlg)
    b = dlg.browser
    _pump(qapp, 0.4)
    tile, box = next((t, w) for t, w in b.tiles if t.entry["kind"] == "target")
    e = tile.entry
    row = e["row"]
    r = dlg.results[row][0]
    moved = []
    monkeypatch.setattr(dlg, "crown_moved", lambda i: moved.append(i))

    def mouse(kind, pos, button, buttons):
        ev = QtGui.QMouseEvent(kind, QtCore.QPointF(pos), QtCore.QPointF(tile.viewport().mapToGlobal(pos)),
                               button, buttons, QtCore.Qt.NoModifier)
        QtWidgets.QApplication.sendEvent(tile.viewport(), ev)
    # a click on a handle
    tile.set_editable(True)
    at = tile.mapFromScene(tile._handles[0].pos())
    mouse(QtCore.QEvent.MouseButtonPress, at, QtCore.Qt.LeftButton, QtCore.Qt.LeftButton)
    mouse(QtCore.QEvent.MouseButtonRelease, at, QtCore.Qt.LeftButton, QtCore.Qt.NoButton)
    tile.set_editable(False)
    assert not moved and not r.extra.get("moved"), "a click on a handle is not a move"
    # Save: saved, not "moved", and the dashed outline leaves the grid
    v = live_viewer_for(pt, e["fp"])
    assert [it for vv, it in dlg._temp_items if vv is v and it.row == row], "precondition: a dashed outline"
    box._b_save.click()
    assert dlg.results[row][2] == "saved" and existing_record(pt, "crown", e["fp"])[1] is not None
    assert not moved and not r.extra.get("moved"), "a Save is not a move"
    assert not [it for vv, it in dlg._temp_items if getattr(it, "row", None) == row], \
        "the dashed outline stayed over the saved crown"
    # Ctrl+Z while drawing again: the last vertex drawn, not the outline underneath
    start = np.array(e["pts"], copy=True)
    assert tile.set_points(start + (3.0, 3.0)) and tile.can_undo()
    assert moved == [row], "(an edit IS a move)"
    edited = np.array(e["pts"], copy=True)
    assert tile.start_redraw()
    c = tile.mapFromScene(QtCore.QPointF(*(edited.mean(axis=0) - (e["x0"], e["y0"]))))
    for d in ((0, 0), (25, 0), (25, 25)):
        p = c + QtCore.QPoint(*d)
        mouse(QtCore.QEvent.MouseButtonPress, p, QtCore.Qt.LeftButton, QtCore.Qt.LeftButton)
        mouse(QtCore.QEvent.MouseButtonRelease, p, QtCore.Qt.LeftButton, QtCore.Qt.NoButton)
    assert len(tile._draw_pts) == 3
    QtTest.QTest.keyClick(tile, QtCore.Qt.Key_Z, QtCore.Qt.ControlModifier)
    assert tile.drawing() and len(tile._draw_pts) == 2
    assert np.array_equal(e["pts"], edited), "the outline underneath was changed while another was drawn"
    assert tile.undo() is False
    assert not [a for a in b.tile_menu_actions(tile) if a is not None and a[0].startswith("Undo")][0][2]
    tile.cancel_redraw()
    assert tile.undo() and np.allclose(e["pts"], start)


def test_the_browser_follows_a_crown_changed_in_the_main_window(geo_project, qapp):
    """A tile kept the outline it was made with: a crown reshaped in the main
    window afterwards was written back as it had been by the next edit in the
    browser, and a crown deleted in the grid still read "saved". The source
    tile went back to the outline of the search at every rebuild."""
    from ..canopy_finder_dialog import existing_record, update_record_points
    pt, imgs = geo_project
    dlg = pt.open_canopy_finder("crown", imgs[0])
    dlg.cb_browser.setChecked(True)
    _run(qapp, dlg)
    b = dlg.browser
    _pump(qapp, 0.4)
    e = next(x for x in b.entries if x["kind"] == "target")
    row = e["row"]
    assert dlg.results[row][2] == "saved" and b.sync_saved() == 0
    # reshaped in the main window
    _k, rec = existing_record(pt, "crown", e["fp"])
    ref = dict(rec["image_ref_size"])
    moved = [(x + 12.0, y + 7.0) for x, y in rec["points"]]
    assert update_record_points(pt, "crown", e["fp"], moved, ref)
    before = np.array(e["pts"], copy=True)
    assert b.sync_saved() == 1
    assert np.allclose(e["pts"], before + (12.0, 7.0), atol=1e-6)
    assert np.allclose(dlg.results[row][0].raw_pts, e["pts"])
    tile = next(t for t, _w in b.tiles if t.entry is e)
    assert np.allclose(tile._local_pts() + (e["x0"], e["y0"]), e["pts"])
    assert b.sync_saved() == 0
    # an edit here starts from the outline as it is NOW
    assert tile.set_points(np.asarray(e["pts"]) + (1.0, 0.0))
    _k, rec = existing_record(pt, "crown", e["fp"])
    assert np.allclose(np.asarray(rec["points"]), np.asarray(moved) + (1.0, 0.0), atol=1e-6)
    assert b.sync_saved() == 0, "its own edit is not a change made elsewhere"
    # deleted in the grid: not saved any more
    gmap = pt.all_polygons["crown"]
    for k in [k for k in gmap if os.path.normcase(os.path.normpath(k)) == os.path.normcase(os.path.normpath(e["fp"]))]:
        del gmap[k]
    assert b.sync_saved() == 1 and dlg.results[row][2] == ""
    box = next(w for t, w in b.tiles if t.entry is e)
    assert box._b_save.isEnabled()
    # the source tile keeps the outline it was given here through a rebuild
    s = next(x for x in b.entries if x["kind"] == "source")
    st = next(t for t, _w in b.tiles if t.entry is s)
    was = np.array(s["pts"], copy=True)
    assert st.set_points(was + (5.0, -4.0))
    b.refresh_entries()
    s2 = next(x for x in b.entries if x["kind"] == "source")
    assert np.allclose(s2["pts"], was + (5.0, -4.0)), "the source tile went back to the outline of the search"
    # a run started again: the tiles of the run before no longer write into the results
    old_tiles = len(b.tiles)
    dlg.results = []
    assert old_tiles and b._model_current() is False and not b.tiles and not b.entries


def test_a_tile_fits_its_crown_after_a_page_is_built_again(geo_project, qapp):
    """A page built in place (no window of its own for a tile): each tile is
    still fitted on its crown once it has its size."""
    pt, imgs = geo_project
    dlg = pt.open_canopy_finder("crown", imgs[0])
    dlg.cb_browser.setChecked(True)
    _run(qapp, dlg)
    b = dlg.browser
    b.cols.setValue(2); b.rows.setValue(1)
    _pump(qapp, 0.5)
    for _again in range(2):
        b.set_page(1 - b.page)
        _pump(qapp, 0.5)
        for tile, _box in b.tiles:
            s0 = tile.view_scale()
            tile.fit()
            assert abs(tile.view_scale() - s0) <= 0.02 * s0, "the tile was fitted before it had its size"


def test_the_look_of_an_image_off_screen_is_the_one_the_grid_gives_it(tmp_path):
    """What a tile of an image that is not on screen is drawn with: the .ax as
    it is NOW (not the copy the search made), the bands the grid would load,
    per-band limits in the order of the tile's bands, and -- for an image of a
    plain folder -- no .ax of a project image that only shares its name."""
    import types
    from .. import canopy_finder_dialog as D
    small = str(tmp_path / "small_cube.tif")
    tifffile.imwrite(small, np.zeros((60, 80, 8), np.float32), photometric="minisblack", planarconfig="contig")
    now = {"viewer_stretch": {"mode": "percentile", "low_p": 10.0, "high_p": 90.0}}
    then = {"viewer_stretch": {"mode": "percentile", "low_p": 2.0, "high_p": 98.0}, "display_bands": [3, 5, 7]}
    in_project = types.SimpleNamespace(
        viewer_widgets=[], get_root_by_filepath=lambda f: "R1", _get_cached_ax=lambda f: now,
        _stretch_from_dict=lambda d: types.SimpleNamespace(**d) if d else None, _display_bands=[4, 5, 6])
    assert D.grid_stretch(in_project, small, then).low_p == 10.0, "the stretch as it is now"
    elsewhere = types.SimpleNamespace(
        viewer_widgets=[], get_root_by_filepath=lambda f: None, _get_cached_ax=lambda f: now,
        _stretch_from_dict=lambda d: types.SimpleNamespace(**d) if d else None)
    assert D.grid_stretch(elsewhere, small, then).low_p == 2.0, "an image of another project: its own .ax"
    # a raster the grid loads whole is shown with its first three bands
    assert D._loads_as_preview(small) is False and D._loads_as_preview("x/remote.cogref") is True
    assert D._loads_as_preview(str(tmp_path / "f.jpg")) is False
    assert D.display_bands(in_project, small, then, 8) == [0, 1, 2]
    # per-band limits are kept in the order of the array the grid stretches
    auto = types.SimpleNamespace(display_mode="auto", band_mins=[1.0, 2.0, 3.0], band_maxs=[10.0, 20.0, 30.0])
    rgb = types.SimpleNamespace(display_mode="rgb", band_mins=[1.0, 2.0, 3.0], band_maxs=[10.0, 20.0, 30.0])
    nothing = types.SimpleNamespace(_get_cached_imgdata=lambda f: None)
    assert D._limits_blue_first(nothing, "frame.JPG", auto) is True
    assert D._limits_blue_first(nothing, "frame.JPG", rgb) is False
    assert D._limits_blue_first(nothing, "ortho.tif", auto) is False
    kept = types.SimpleNamespace(_get_cached_imgdata=lambda f: types.SimpleNamespace(channel_order="bgr"))
    assert D._limits_blue_first(kept, "ortho.tif", auto) is True

    def engine(sample, q, bounds_out=None, nodata_values=None, bounds_only=False):
        bounds_out["lo"], bounds_out["hi"] = list(q.band_mins), list(q.band_maxs)
    eng = types.SimpleNamespace(_compute_stretched_preview=engine)
    sample = np.zeros((4, 4, 3), np.float32)
    assert D._engine_limits(eng, sample, auto, []) == ([1.0, 2.0, 3.0], [10.0, 20.0, 30.0])
    assert D._engine_limits(eng, sample, auto, [], blue_first=True) == ([3.0, 2.0, 1.0], [30.0, 20.0, 10.0])
    assert auto.band_mins == [1.0, 2.0, 3.0], "the stretch itself is not changed"
    # the .ax of an image of a plain folder: the one next to it, never the project's same-named one
    proj = types.SimpleNamespace(_load_ax_mods=lambda f: {"rotate": 90})
    other = tmp_path / "flight_b"
    other.mkdir()
    img = str(other / "DJI_0101.JPG")
    open(img, "wb").close()
    assert D.ax_for(proj, img) == {"rotate": 90}
    assert D.ax_for(proj, img, None, True) == {}
    json.dump({"resize": {"scale": 50}}, open(other / "DJI_0101.ax", "w", encoding="utf-8"))
    assert D.ax_for(proj, img, None, True) == {"resize": {"scale": 50}}


# ─────────────────── which crowns are on which images (the check after Save all) ───────────────────
def _geotiff_like_the_target(scene, path, px, shift_m=0.0, **kw):
    """A GeoTIFF with the target's georeference (moved `shift_m` east)."""
    gk = [1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 32721]
    if px.ndim == 3:
        kw["photometric"] = "rgb"
    tifffile.imwrite(path, px, extratags=[
        (33922, "d", 6, (0, 0, 0, float(scene.tox) + shift_m, float(scene.toy), 0), True),
        (33550, "d", 3, (float(scene.tgsd), float(scene.tgsd), 0), True),
        (34735, "H", len(gk), tuple(gk), True)], **kw)
    return path.replace("\\", "/")


def test_which_crowns_are_missing_where(geo_project, qapp, scene, tmp_path):
    """crown_coverage: for every crown and image, is the crown there -- saved,
    found and not saved, rejected, not found, not searched, or not in that
    image at all (which is not "missing"). Images no crown is expected in (an
    elevation model, an image without a location) are not listed."""
    from .. import canopy_finder_dialog as D
    pt, imgs = geo_project
    _second_crown(pt, imgs, scene, qapp)
    T = tifffile.imread(scene.tgt)
    far = _geotiff_like_the_target(scene, str(tmp_path / "far_away.tif"), T, shift_m=50000.0)
    dsm = _geotiff_like_the_target(scene, str(tmp_path / "site_dsm.tif"),
                                   np.full(T.shape[:2], 120.5, np.float32))
    plain = str(tmp_path / "no_location.tif").replace("\\", "/")
    tifffile.imwrite(plain, np.zeros((40, 50, 3), np.uint8), photometric="rgb")
    crowns = [("crown", imgs[0]), ("crown2", imgs[0])]
    images = [{"fp": f, "root": "R1"} for f in imgs] + [{"fp": f, "root": ""} for f in (far, dsm, plain)]

    def cover(results=(), group_of=None):
        inp = D.coverage_inputs(pt, crowns, images, results, group_of=group_of)
        cov = D.crown_coverage(inp)
        names = [os.path.basename(i["fp"]) for i in cov["images"]]
        return cov, {r["group"]: dict(zip(names, r["cells"])) for r in cov["rows"]}
    # nothing searched yet
    cov, by = cover()
    assert [os.path.basename(i["fp"]) for i in cov["images"]] == ["b_tgt.tif", "c_tgt.tif", "far_away.tif"], \
        "the source, the elevation model and the image without a location are not listed"
    for g in ("crown", "crown2"):
        assert by[g] == {"b_tgt.tif": "unsearched", "c_tgt.tif": "unsearched", "far_away.tif": "outside"}
    assert [r["missing"] for r in cov["rows"]] == [2, 2]
    assert cov["counts"]["incomplete"] == 2 and cov["counts"]["unsearched"] == 4
    text = D.coverage_summary(cov)
    assert text.startswith("0 of 2 crown(s)") and "2 are missing somewhere" in text and "not searched" in text
    # no polygon file is read to place a crown: a lazy record's coarse outline is enough
    from ..polygon_lod import LazyPolygonRecord
    rec = pt.all_polygons["crown2"][imgs[0]]
    lazy = LazyPolygonRecord({"name": "crown2", "coord_space": "image", "image_ref_size": rec["image_ref_size"],
                              "display_points": rec["points"][::3]}, str(tmp_path / "not_there.json"))
    pt.all_polygons["crown2"][imgs[0]] = lazy
    _cov, by2 = cover()
    assert by2["crown2"] == by["crown2"] and not lazy.is_materialised
    pt.all_polygons["crown2"][imgs[0]] = rec
    # a search of one crown, nothing saved
    dlg = pt.open_canopy_finder("crown", imgs[0])
    dlg.cb_browser.setChecked(False)
    dlg.cb_save.setChecked(False)
    _run(qapp, dlg)
    assert [s for _r, _t, s in dlg.results] == ["", ""]
    cov, by = cover(dlg.results, dlg.group_of)
    assert by["crown"] == {"b_tgt.tif": "unsaved", "c_tgt.tif": "unsaved", "far_away.tif": "outside"}
    assert by["crown2"]["b_tgt.tif"] == "unsearched"
    # one rejected, the other saved
    row = next(i for i, (_r, t, _s) in enumerate(dlg.results) if t["fp"].endswith("c_tgt.tif"))
    dlg.set_rejected(row, True)
    r, t, _s = dlg.results[1 - row]
    assert D.save_found_record(pt, "crown", t["fp"], r.record_points, r.image_ref_size) == "saved"
    cov, by = cover(dlg.results, dlg.group_of)
    assert by["crown"] == {"b_tgt.tif": "saved", "c_tgt.tif": "rejected", "far_away.tif": "outside"}
    assert cov["rows"][0]["missing"] == 1
    # a search that did not place it; one that says the crown is not in the image
    r_c = dlg.results[row][0]
    kept = (r_c.status, r_c.raw_pts, r_c.message)
    dlg.results[row][1]["rejected"] = False
    r_c.status, r_c.raw_pts, r_c.message = "error", None, "the window could not be read"
    cov, by = cover(dlg.results, dlg.group_of)
    assert by["crown"]["c_tgt.tif"] == "notfound"
    assert "could not be read" in cov["rows"][0]["notes"][1]
    r_c.status = "outside_footprint"
    cov, by = cover(dlg.results, dlg.group_of)
    assert by["crown"]["c_tgt.tif"] == "outside" and cov["rows"][0]["missing"] == 0
    r_c.status, r_c.raw_pts, r_c.message = kept
    # everything of that crown saved: it is complete, the other is not
    assert D.save_found_record(pt, "crown", r_c.target_fp, r_c.record_points, r_c.image_ref_size) == "saved"
    cov, by = cover(dlg.results, dlg.group_of)
    assert [r["missing"] for r in cov["rows"]] == [0, 2]
    assert D.coverage_summary(cov).startswith("1 of 2 crown(s)")
    # an image that could not be read: not known, so still to look at
    from .. import shapefile_io as SIO

    def no_answer(p):
        raise OSError("the drive did not answer")
    real = SIO._tiff_open_target
    CF._georef_cached.cache_clear()
    SIO._tiff_open_target = no_answer
    try:
        cov, by = cover()
    finally:
        SIO._tiff_open_target = real
        CF._georef_cached.cache_clear()
    assert by["crown2"]["far_away.tif"] == "unsearched", "an unread image was taken for one without the crown"


def test_a_crown_where_an_image_has_no_data_is_not_missing(geo_project, qapp, scene, tmp_path, monkeypatch):
    """A GeoTIFF's frame is not its data: a flight line turned in its raster
    leaves empty corners, and a crown there was listed as "not searched" on
    that image for ever -- 1,878 of the 2,004 crowns of the gigante project on
    one hyperspectral scene (2026-12-21). The check goes by the data, with the
    search's own rule: a quarter of the crown on data."""
    from .. import canopy_finder_dialog as D
    pt, imgs = geo_project
    T = tifffile.imread(scene.tgt)
    gp = CF.map_px(CF.georef(scene.src), CF.georef(scene.tgt), scene.P)      # where the georeference puts it
    x0, y0 = np.floor(gp.min(axis=0)).astype(int)
    x1, y1 = np.ceil(gp.max(axis=0)).astype(int)
    wide = x1 - x0

    def with_gap(name, upto):
        """The target with no data under the crown, left of column `upto`."""
        px = T.copy()
        px[y0 - 8:y1 + 8, x0 - 8:upto] = 0
        return _geotiff_like_the_target(scene, str(tmp_path / name), px, tile=(128, 128), compression="zlib")
    gap = with_gap("gap.tif", x1 + 8)
    half = with_gap("half.tif", x0 + wide // 2)
    sliver = with_gap("sliver.tif", x1 - wide // 8)
    images = [{"fp": f, "root": "R1"} for f in (imgs[1], gap, half, sliver)]

    def cover(ax_of=None):
        inp = D.coverage_inputs(pt, [("crown", imgs[0])], images)
        inp["ax_of"] = ax_of
        cov = D.crown_coverage(inp)
        names = [os.path.basename(i["fp"]) for i in cov["images"]]
        row = cov["rows"][0]
        return dict(zip(names, row["cells"])), {names[j]: t for j, t in row["notes"].items()}, row["missing"]
    cells, notes, missing = cover()
    assert cells == {"b_tgt.tif": "unsearched", "gap.tif": "outside", "half.tif": "unsearched",
                     "sliver.tif": "outside"}
    assert missing == 2
    assert "no data where the crown is" in notes["gap.tif"]
    assert "edge of this image's data" in notes["half.tif"] and "b_tgt.tif" not in notes
    share = int(notes["sliver.tif"].split("only ")[1].split(" %")[0])
    assert 3 <= share < 25, notes["sliver.tif"]
    # an image cropped by its edits: the data is still that of the file
    crop = {"crop_rect": {"x": 20, "y": 30, "width": scene.m - 50, "height": scene.m - 60},
            "crop_rect_ref_size": {"w": scene.m, "h": scene.m}}
    cropped, _n, _m = cover(lambda fp: crop if fp in (gap, half, sliver) else {})
    assert cropped == cells
    # the picture of a file's data: asked once, and not at any cost
    m1, m2 = CF.data_mask(gap), CF.data_mask(gap)
    assert m1 is m2 and m1[0].shape == T.shape[:2] and (m1[1], m1[2]) == (1.0, 1.0)
    assert not m1[0][y0:y1, x0:x1].any() and m1[0][:y0 - 8].all()
    CF._DATA_MASK.clear()
    monkeypatch.setattr(CF, "DATA_MASK_MAX_BYTES", 1000)       # (these are compressed: they are decoded)
    assert CF.data_mask(gap) is None and not CF._DATA_MASK, "a refusal is not kept"
    cells, notes, _m = cover()
    assert cells["gap.tif"] == "unsearched" and not notes, "data not known: the frame alone"
    assert CF.data_mask(str(tmp_path / "f.jpg")) is None


def test_the_data_of_a_cube_is_read_from_a_few_of_its_bands(tmp_path):
    """data_mask: reduced, from up to three bands spread over the file -- one
    empty band does not empty the picture -- and never the whole cube."""
    rng = np.random.default_rng(2)
    cube = rng.uniform(0.01, 0.6, (12, 1500, 2300)).astype(np.float32)
    cube[2] = np.nan                               # an empty band (12 // 6: one of the three read)
    cube[:, :400, :500] = np.nan                   # no data in a corner
    cube[:, 1000:, 2000:] = -9999.0                # the file's nodata in another
    fp = str(tmp_path / "cube.tif")
    tifffile.imwrite(fp, cube, planarconfig="separate", tile=(256, 256), photometric="minisblack",
                     extratags=[(42113, "s", 0, "-9999", True)])
    assert CF.file_nodata(fp) == -9999.0
    read = []
    rd = CF._reader(fp)
    real = type(rd).read_window

    def spy(self, *a, **k):
        read.append((k.get("bands"), k.get("step")))
        return real(self, *a, **k)
    type(rd).read_window = spy
    try:
        mask, sx, sy = CF.data_mask(fp)
    finally:
        type(rd).read_window = real
    assert read == [([2, 6, 10], 2)]
    assert mask.shape == (750, 1150) and (sx, sy) == (2.0, 2.0)
    assert not mask[:200, :250].any() and not mask[500:, 1000:].any()
    assert mask[200:500, 250:].all() and mask[:500, 250:1000].all() and mask[500:, :1000].all()
    # an RGB picture: a pixel with no data is 0 in every band
    px = rng.integers(1, 255, (300, 400, 3)).astype(np.uint8)
    px[:, :100] = 0
    px[50:60, 200:210, 0] = 0                      # dark in one band: still a pixel
    rgb = str(tmp_path / "rgb.tif")
    tifffile.imwrite(rgb, px, photometric="rgb")
    m, sx, sy = CF.data_mask(rgb)
    assert m.shape == (300, 400) and not m[:, :100].any() and m[:, 100:].all()


def test_save_all_shows_the_crowns_still_missing(geo_project, qapp, scene, monkeypatch):
    """After Save all the crowns of the search that are not on every image are
    listed in one window (which image, and why): they had to be looked for
    image by image. Nothing missing: a line in the status, no window."""
    from PyQt5 import QtCore, QtWidgets
    from .. import canopy_finder_dialog as D
    pt, imgs = geo_project
    _second_crown(pt, imgs, scene, qapp)
    boxes = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", staticmethod(lambda *a, **k: boxes.append(a[2])))
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        staticmethod(lambda *a, **k: QtWidgets.QMessageBox.No))
    dlg = pt.open_canopy_finder("crown", imgs[0])
    dlg.cb_browser.setChecked(False)
    dlg.cb_save.setChecked(False)
    _run(qapp, dlg)
    row = next(i for i, (_r, t, _s) in enumerate(dlg.results) if t["fp"].endswith("c_tgt.tif"))
    dlg.set_rejected(row, True)

    def checked(n=1):
        gen = dlg._cover_gen
        assert _pump(qapp, 20, lambda: dlg._cover_gen >= gen and dlg.cover_worker is not None
                     and not dlg.cover_worker.isRunning())
        _pump(qapp, 0.3)
    assert dlg.coverage_win is None
    assert dlg.save_all() == 1
    checked()
    win = dlg.coverage_win
    assert win is not None and win.isVisible(), "Save all left a crown missing and said nothing"
    assert win.shown_groups() == ["crown"], "the check after Save all is of the crowns searched"
    assert win.show_box.currentData() == "missing"
    m = win.model
    assert [os.path.basename(i["fp"]) for i in m.images] == ["b_tgt.tif", "c_tgt.tif"]
    assert [m.text_of(0, c) for c in range(m.columnCount())] == ["crown", "1", "\u2713", "rejected"]
    tip = m.data(m.index(0, 3), QtCore.Qt.ToolTipRole)
    assert "c_tgt.tif" in tip and "rejected" in tip
    assert "c_tgt.tif" in m.data(m.index(0, 1), QtCore.Qt.ToolTipRole)
    assert "1 are missing somewhere" in win.summary.text() and "rejected" in win.summary.text()
    assert dlg.progress.format().startswith("1 saved")
    assert win.rows_text().split("\n") == ["crown\tmissing on\tb_tgt.tif\tc_tgt.tif", "crown\t1\tsaved\trejected"]
    # restored and saved: the window on screen follows, and says nothing is missing
    dlg.set_rejected(row, False)
    assert dlg.save_all() == 1
    checked()
    assert dlg.coverage_win is win and win.isVisible()
    assert "1 of 1 crown(s) are saved on every image" in win.summary.text()
    assert win.show_box.currentData() == "all" and [r["missing"] for r in m.rows] == [0]
    # the button: every crown of the list -- the one never searched is the missing one
    win.close()
    dlg.btn_missing.click()
    checked()
    assert win.isVisible() and sorted(r["group"] for r in win.cov["rows"]) == ["crown", "crown2"]
    win.show_box.setCurrentIndex(win.show_box.findData("missing"))
    assert win.shown_groups() == ["crown2"]
    assert [m.text_of(0, c) for c in range(m.columnCount())] == ["crown2", "2", "not searched", "not searched"]
    # "Select these crowns": the next Find searches them alone, whatever the search box hid
    assert dlg.selected_groups() == ["crown"]
    dlg.crowns.search.setText("no such crown")
    win.select_btn.click()
    assert dlg.selected_groups() == ["crown2"] and dlg.crowns.search.text() == ""
    _wait_scan(qapp, dlg)                 # (the image list follows the crown now selected)
    assert dlg.group == "crown2"
    # a double-click: a saved crown on that image, any other on the image it was drawn on
    shown, crowned = [], []
    monkeypatch.setattr(D, "show_in_grid", lambda pt_, fp, pts, ref: shown.append((os.path.basename(fp), len(pts))))
    monkeypatch.setattr(dlg, "show_crown", lambda g: crowned.append(g))
    win._open(m.index(0, 2))
    assert crowned == ["crown2"] and not shown
    win.show_box.setCurrentIndex(win.show_box.findData("complete"))
    assert win.shown_groups() == ["crown"]
    win._open(m.index(0, 3))
    assert shown and shown[0][0] == "c_tgt.tif" and crowned == ["crown2"]
    win.find.setText("no such crown")
    assert win.shown_groups() == [] and not win.select_btn.isEnabled()
    win.find.setText("")
    # nothing left to save, nothing missing: no window
    win.close()
    del boxes[:]
    assert dlg.save_all() == 0 and boxes == ["Nothing left to save."]
    checked()
    assert not win.isVisible(), "a window was opened to say that nothing is missing"
    assert "saved on every image" in dlg.progress.format()
    # the browser has the same check, for its crowns
    dlg.open_browser()
    b = dlg.browser
    assert not b.missing_btn.isHidden()
    b.missing_btn.click()
    checked()
    assert win.isVisible() and [r["group"] for r in win.cov["rows"]] == ["crown"]
    # closing the Find canopy window closes it
    dlg.close()
    assert not win.isVisible()


def test_the_check_asked_for_looks_at_every_image_of_the_project(geo_project, qapp, monkeypatch):
    """The button asks "is the crown found everywhere": every image of the
    project, whatever the search is set to. After Save all the check is of
    the images searched -- none of the project when the search is of other
    folders, and then it says nothing."""
    pt, imgs = geo_project
    dlg = pt.open_canopy_finder("crown", imgs[0])
    said = []
    monkeypatch.setattr(dlg, "_say", lambda *a, **k: said.append(a[1]))
    dlg.rb_ext.setChecked(True)
    assert [os.path.basename(i["fp"]) for i in dlg.coverage_scope(None, whole=True)[1]] == \
        ["a_src.tif", "b_tgt.tif", "c_tgt.tif"]
    assert dlg.coverage_scope(None)[1] == []
    assert dlg.check_coverage(auto=True) is False and not said, "the check after Save all asks nothing"
    assert dlg.check_coverage() is True
    assert _pump(qapp, 20, lambda: dlg.coverage is not None)
    assert [os.path.basename(i["fp"]) for i in dlg.coverage["images"]] == ["b_tgt.tif", "c_tgt.tif"]
    dlg.quiet = True
    assert dlg.check_coverage() is False


# ─────────────────── an edited image read reduced ───────────────────
def test_an_edited_image_is_read_reduced_when_asked(tmp_path):
    """Frames.read ignored `factor` for an image with edits (.ax): the window
    came back whole at full resolution -- the stretch of a tile of a large
    edited image, or the wide window of a search, allocated all of it. It is
    read in strips, each reduced as it is read."""
    import types
    fp = str(tmp_path / "img.tif")
    rng = np.random.default_rng(1)
    px = rng.uniform(1, 200, (203, 310, 3)).astype(np.float32)
    px[100:104, 200:204] = np.nan                    # a hole
    tifffile.imwrite(fp, px, photometric="rgb")
    ax = {"nodata_values": [-5.0], "nodata_enabled": True}
    frames = CF.Frames()
    assert frames.mode(fp, ax) == "lazy"
    full, v1, f1, _o = frames.read(fp, ax, 10, 20, 290, 180, [0, 1, 2], zero_is_nodata=False)
    red, v4, f4, o4 = frames.read(fp, ax, 10, 20, 290, 180, [0, 1, 2], factor=4.0, zero_is_nodata=False)
    assert full.shape == (160, 280, 3) and f1 == (1.0, 1.0)
    assert red.shape == (40, 70, 3) and f4 == (4.0, 4.0) and o4 == (10.0, 20.0)
    want_valid = v1.reshape(40, 4, 70, 4).all(axis=(1, 3))
    assert np.array_equal(v4, want_valid) and not v4.all() and v4.mean() > 0.99
    want = full.reshape(40, 4, 70, 4, 3).mean(axis=(1, 3))
    assert np.allclose(red[v4], want[v4], atol=1e-3)
    # the strips do not change the picture; nor does a window that leaves the frame
    frames.REDUCED_STRIP_BYTES = 4096
    again, v_again, _f, _o = frames.read(fp, ax, 10, 20, 290, 180, [0, 1, 2], factor=4.0, zero_is_nodata=False)
    assert np.array_equal(red, again) and np.array_equal(v4, v_again)
    out, vv, f, o = frames.read(fp, ax, -8, -8, 320, 210, [1], factor=4.0, zero_is_nodata=False)
    assert out.shape == (55, 82, 1) and f == (4.0, 4.0) and o == (-8.0, -8.0)
    assert not vv[:2].any() and not vv[:, :2].any() and vv[2:50, 2:79].mean() > 0.99
    assert np.allclose(out[10, 10, 0], px[32:36, 32:36, 1].mean(), atol=1e-3)
    # a factor under 2 is read as it was
    same, _v, f, _o = frames.read(fp, ax, 10, 20, 290, 180, [0, 1, 2], factor=1.6, zero_is_nodata=False)
    assert same.shape == full.shape and f == (1.0, 1.0)
    # the whole-image replay (a JPEG with an .ax): the same reduction
    jpg = _jpg_with_gps(str(tmp_path / "f.jpg"), -9.0, -79.0, size=(120, 160))
    whole = rng.uniform(1, 200, (160, 120, 3)).astype(np.float32)
    pt = types.SimpleNamespace(_get_export_image=lambda f_: (whole, {}))
    fr2 = CF.Frames(pt)
    jax = {"hist_match": {"enabled": True, "reference": "x"}}
    assert fr2.mode(jpg, jax) == "full"
    r2, v2, f2, _o = fr2.read(jpg, jax, 0, 0, 120, 160, [0, 1, 2], factor=5.0, zero_is_nodata=False)
    assert r2.shape == (32, 24, 3) and f2 == (5.0, 5.0) and v2.all()
    assert np.allclose(r2, whole.reshape(32, 5, 24, 5, 3).mean(axis=(1, 3)), atol=1e-3)


def test_a_search_is_busy_until_its_end_is_handled(geo_project, qapp):
    """busy() went by the search thread alone. Between the thread's end and the
    UI handling it (the after-steps of the results, the stitch) the window
    said "not busy", and whoever asked then -- the Annotator's raw frames, to
    hide its loading bar and take the crown for done -- was told too early. A
    gap of microseconds, 0.2 s on a loaded machine (2026-12-21)."""
    pt, imgs = geo_project
    dlg = pt.open_canopy_finder("crown", imgs[0])
    dlg.cb_browser.setChecked(False)
    dlg.cb_save.setChecked(False)
    _wait_scan(qapp, dlg)
    assert not dlg.busy()
    dlg.start()
    assert dlg.worker is not None and dlg.busy()
    assert dlg.worker.wait(60000)                 # the thread ends; nothing of the UI has run since
    assert not dlg.worker.isRunning()
    assert dlg.busy(), "a search whose end is not handled yet is not over"
    assert _pump(qapp, 10, lambda: not dlg.busy())
    assert len(dlg.results) == 2 and dlg.btn_find.isEnabled()
    # stopped half way, or abandoned for another crown: over as soon as its end is handled
    dlg.start()
    dlg.abandon()
    assert _pump(qapp, 30, lambda: not dlg.busy())


def _crown_items(pt, name="crown"):
    """The polygon of `name` in each viewer of the grid (None where it is not drawn)."""
    out = []
    for w in pt.viewer_widgets:
        out.append(next((it for it in w["viewer"].get_all_polygons() if getattr(it, "name", None) == name), None))
    return out


def _outline(item):
    item._ensure_pens()
    c = item._pen_base.color()
    return (c.red(), c.green(), c.blue())


def test_the_crowns_already_found_are_marked_in_the_list_and_the_viewers(geo_project, qapp, scene, monkeypatch):
    """Which crowns the tool has already found could only be seen by opening
    each image. The Polygons list now carries a dot per crown (found on every
    image of the project it falls in / on some / on none) and the viewers
    draw a found crown green, one found on some images amber -- kept apart
    from the Polygon Manager's filter colours, which win."""
    from PyQt5 import QtCore, QtGui, QtWidgets
    from .. import canopy_finder_dialog as D
    pt, imgs = geo_project
    _second_crown(pt, imgs, scene, qapp)
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        staticmethod(lambda *a, **k: QtWidgets.QMessageBox.No))
    dlg = pt.open_canopy_finder("crown", imgs[0])
    dlg.cb_browser.setChecked(False)
    dlg.cb_save.setChecked(False)
    assert dlg.cb_marks.isChecked()
    lw = dlg.group_list

    def row(g):
        return next(lw.item(i) for i in range(lw.count()) if lw.item(i).data(QtCore.Qt.UserRole) == g)

    def state(g):
        return (dlg.marks.get(g) or {}).get("state")
    green, amber = D.CROWN_MARKS["done"][1], D.CROWN_MARKS["part"][1]
    usual = _outline(_crown_items(pt)[0])
    # nothing found yet: a ring in the list, the usual outline in the viewer
    assert _pump(qapp, 30, lambda: state("crown") == "none" and state("crown2") == "none")
    assert not row("crown").icon().isNull() and "Not found yet" in row("crown").toolTip()
    assert "b_tgt.tif" in row("crown").toolTip() and "c_tgt.tif" in row("crown").toolTip()
    assert dlg.btn_missing.text().endswith("(2)")
    assert _crown_items(pt)[0].status_color is None and _outline(_crown_items(pt)[0]) == usual
    assert [lw.item(i).text() for i in range(lw.count())] == ["crown", "crown2"], "a mark is not in the name"
    assert dlg.selected_groups() == ["crown"], "marking a row changed the selection"
    # found on one image of two: amber, and the tooltip names the one missing
    _run(qapp, dlg)
    b_row = next(i for i, (_r, t, _s) in enumerate(dlg.results) if t["fp"].endswith("b_tgt.tif"))
    assert dlg.save_row(b_row) == "saved"
    assert _pump(qapp, 30, lambda: state("crown") == "part")
    tip = row("crown").toolTip()
    assert "Found on 1 image(s), still missing on 1" in tip and "c_tgt.tif" in tip and "b_tgt.tif" not in tip
    assert _pump(qapp, 10, lambda: all(it is not None for it in _crown_items(pt)[:2]))
    assert [_outline(it) for it in _crown_items(pt)[:2]] == [amber, amber], "the source and the image it was saved on"
    assert state("crown2") == "none" and _crown_items(pt, "crown2")[0].status_color is None
    # found everywhere: green, in the list and in every viewer that draws it
    assert dlg.save_all() == 1
    assert _pump(qapp, 30, lambda: state("crown") == "done")
    assert "Already found" in row("crown").toolTip() and dlg.btn_missing.text().endswith("(1)")
    assert _pump(qapp, 10, lambda: all(it is not None and it.status_color is not None for it in _crown_items(pt)))
    assert [_outline(it) for it in _crown_items(pt)] == [green, green, green]
    assert dlg.selected_groups() == ["crown"]
    # the icons of the three states differ
    keys = {s: D.mark_icon(s).pixmap(14, 14).toImage() for s in ("done", "part", "none")}
    assert keys["done"] != keys["part"] != keys["none"] and D.mark_icon("na").isNull()
    # a filter colour of the Polygon Manager wins, and gives the mark back when it goes
    it0 = _crown_items(pt)[0]
    it0.set_filter_style(True, QtGui.QColor(0, 0, 255))
    assert _outline(it0) == (0, 0, 255)
    it0.set_filter_style(True, None)
    assert _outline(it0) == green
    # the zoomed-out tiles take the colour too
    v0 = pt.viewer_widgets[0]["viewer"]
    seen = []
    real = v0.invalidate_polygon_batch
    monkeypatch.setattr(v0, "invalidate_polygon_batch", lambda *a, **k: (seen.append(1), real(*a, **k))[1])
    v0._batch_tiles = v0._batch_tiles or [object()]
    assert v0.apply_polygon_marks({}) is True and seen and it0.status_color is None
    assert v0.apply_polygon_marks({}) is False, "nothing changed: nothing redrawn"
    v0._batch_tiles = [t for t in v0._batch_tiles if not type(t) is object]
    dlg._mark_viewers()
    assert _outline(it0) == green
    # a viewer drawn again (a save, another root and back) marks its new items
    drawn = []
    real_drawn = dlg.viewer_drawn
    monkeypatch.setattr(dlg, "viewer_drawn", lambda v, fp=None: (drawn.append(v), real_drawn(v, fp))[1])
    for it in v0.get_all_polygons():
        it.set_status_color(None)             # (as items made anew are)
    pt._schedule_polygons_for_viewer(v0, v0.image_data, delay_ms=0)
    assert _pump(qapp, 10, lambda: v0 in drawn and _crown_items(pt)[0] is not None
                 and _crown_items(pt)[0].status_color is not None)
    assert _outline(_crown_items(pt)[0]) == green
    # off: the usual colours, no dot; on again: they come back
    dlg.cb_marks.setChecked(False)
    assert all(it.status_color is None for it in _crown_items(pt)) and _outline(_crown_items(pt)[0]) == usual
    assert row("crown").icon().isNull() and row("crown").toolTip() == ""
    dlg.cb_marks.setChecked(True)
    assert _pump(qapp, 30, lambda: all(it is not None and it.status_color is not None for it in _crown_items(pt)))
    assert not row("crown").icon().isNull()
    # the window closed: the viewers are as they were
    dlg.close()
    assert all(it.status_color is None for it in _crown_items(pt))
    assert _outline(_crown_items(pt)[0]) == usual


def test_the_marks_of_a_crown_say_where_it_stands():
    from .. import canopy_finder_dialog as D
    cov = {"images": [{"fp": "d/a.tif", "root": ""}, {"fp": "d/b.tif", "root": ""}, {"fp": "d/c.tif", "root": ""}],
           "rows": [{"group": "all", "cells": ["saved", "saved", "outside"]},
                    {"group": "some", "cells": ["saved", "unsearched", "rejected"]},
                    {"group": "nowhere", "cells": ["notfound", "unsaved", "outside"]},
                    {"group": "alone", "cells": ["outside", "skip", "outside"]}]}
    m = D.crown_marks(cov)
    assert {g: v["state"] for g, v in m.items()} == {"all": "done", "some": "part", "nowhere": "none",
                                                     "alone": "na"}
    assert m["some"] == {"state": "part", "saved": 1, "missing": ["b.tif", "c.tif"]}
    assert m["nowhere"]["missing"] == ["a.tif", "b.tif"] and m["all"]["missing"] == []


def test_a_polygon_manager_filter_leaves_its_crowns_out_of_the_list(geo_project, qapp, scene):
    """A crown an applied Polygon Manager filter left out is not in the
    Polygons list (nor selected); the crown the window is on stays; Clear
    Filters brings it back."""
    from PyQt5 import QtCore
    pt, imgs = geo_project
    _second_crown(pt, imgs, scene, qapp)
    dlg = pt.open_canopy_finder("crown", imgs[0])
    lw = dlg.group_list

    def names():
        return [lw.item(i).data(QtCore.Qt.UserRole) for i in range(lw.count())]
    assert names() == ["crown", "crown2"]
    assert dlg.select_only(["crown", "crown2", "no such crown"]) == 2
    _wait_scan(qapp, dlg)
    pm = pt.polygon_manager
    pm._on_filter_finished({("crown", imgs[0]): {"visible": True, "color": None},
                            ("crown2", imgs[0]): {"visible": False, "color": None}}, {}, [])
    assert names() == ["crown"] and dlg.selected_groups() == ["crown"]
    assert "1 left out" in dlg.crowns.count.text()
    # the crown the window is on is kept even when the filter drops it
    pm._on_filter_finished({("crown", imgs[0]): {"visible": False, "color": None},
                            ("crown2", imgs[0]): {"visible": True, "color": None}}, {}, [])
    assert names() == ["crown", "crown2"]
    pm._clear_filters()
    assert names() == ["crown", "crown2"]
    _wait_scan(qapp, dlg)
