"""
Find canopy with a DSM (canopie/dsm_geometry.py): raw frames as cameras over a
digital surface model instead of a flat footprint.

The scene: an orthomosaic of flat ground at 100 m with a canopy plateau -- an
80 m box whose top is at 130 m, a crown drawn on it -- and a nadir raw frame
80 m above the ground. The frame is rendered here from the closed-form geometry
of that box (a ray meets the box top or the ground plane), not by the module
under test. Seen from 80 m, the canopy top (50 m below the camera) is 1.6x
larger and displaced away from the frame centre, so the flat model misses the
crown; ground behind the box's edges is hidden from the camera.
"""
import math
import os
import re

import cv2
import numpy as np
import pytest

from .. import canopy_finder as CF
from .. import dsm_geometry as DG
from .test_canopy_finder import GSD, OX, OY, _world, _write_geotiff

pytestmark = [pytest.mark.polygons]


@pytest.fixture(autouse=True)
def _no_dsm_hint_left_behind():
    """CF.set_dsm_hint is process-wide (raw frames take their height from the
    DSM): reset it so a later test's frame with no height stays unlocated."""
    yield
    CF._DSM_HINT = None

FOCAL, F35 = 8.8, 24.0                 # sensor 13.2 mm
RW, RH = 800, 600
F_PX = FOCAL * RW / (FOCAL / F35 * 36.0)
Z_GROUND, Z_TOP = 100.0, 130.0
AGL = 80.0
YAW = 30.0
BLOCK_OFF = (14.0, 7.0)                # block centre from the camera's nadir point (E, N) m
BLOCK_HALF = 40.0                      # a canopy plateau: the crown and its context on one surface
DSM_GSD = 0.3


@pytest.fixture(autouse=True, scope="module")
def _private_exif_cache(tmp_path_factory):
    from .. import canopy_finder_meta as M
    old = M._SHARED_DIR
    M.set_shared_cache_dir(str(tmp_path_factory.mktemp("exif_cache_dsm")))
    yield
    M.set_shared_cache_dir(old)


def _cam_axes(yaw):
    y = math.radians(yaw)
    right = np.array([math.cos(y), -math.sin(y)])
    down = np.array([-math.sin(y), -math.cos(y)])
    return right, down


class DsmScene:
    def __init__(self, d):
        from pyproj import Transformer
        from .. import canopy_finder_meta as M
        self.B = _world(900, seed=11)
        n = self.B.shape[0]
        self.ortho = _write_geotiff(os.path.join(d, "ortho.tif"), self.B, OX, OY, GSD)
        self.Ec, self.Nc = OX + n / 2 * GSD, OY - n / 2 * GSD
        self.bE, self.bN = self.Ec + BLOCK_OFF[0], self.Nc + BLOCK_OFF[1]
        # DSM
        m = int(n * GSD / DSM_GSD)
        yy, xx = np.mgrid[0:m, 0:m]
        E = OX + (xx + 0.5) * DSM_GSD
        N = OY - (yy + 0.5) * DSM_GSD
        z = np.full((m, m), Z_GROUND, np.float32)
        z[(abs(E - self.bE) <= BLOCK_HALF) & (abs(N - self.bN) <= BLOCK_HALF)] = Z_TOP
        self.dsm = _write_geotiff(os.path.join(d, "dsm.tif"), z, OX, OY, DSM_GSD)
        # the raw frame: each pixel's ray meets the block top or the ground
        right, down = _cam_axes(YAW)
        vv, uu = np.mgrid[0:RH, 0:RW].astype(np.float64)
        x = (uu + 0.5 - RW / 2.0) / F_PX
        y = (vv + 0.5 - RH / 2.0) / F_PX
        dE = x * right[0] + y * down[0]
        dN = x * right[1] + y * down[1]
        Dtop = AGL - (Z_TOP - Z_GROUND)
        Et, Nt = self.Ec + Dtop * dE, self.Nc + Dtop * dN
        on_top = (abs(Et - self.bE) <= BLOCK_HALF) & (abs(Nt - self.bN) <= BLOCK_HALF)
        Eg, Ng = self.Ec + AGL * dE, self.Nc + AGL * dN
        Ew, Nw = np.where(on_top, Et, Eg), np.where(on_top, Nt, Ng)
        mx = ((Ew - OX) / GSD - 0.5).astype(np.float32)
        my = ((OY - Nw) / GSD - 0.5).astype(np.float32)
        img = cv2.remap(self.B, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        self.frame = os.path.join(d, "frame.jpg")
        cv2.imwrite(self.frame, cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        lon, lat = Transformer.from_crs(32721, 4326, always_xy=True).transform(self.Ec, self.Nc)
        M._put(self.frame, {"lat": lat, "lon": lon, "alt_abs": Z_GROUND + AGL, "alt_rel": AGL,
                            "focal": FOCAL, "focal35": F35, "yaw": YAW, "full": True})
        # a crown on the block top, in ortho px
        a = np.linspace(0, 2 * math.pi, 13)[:-1]
        cx, cy = (self.bE - OX) / GSD, (OY - self.bN) / GSD
        self.P = np.column_stack((cx + 45 * np.cos(a), cy + 36 * np.sin(a)))
        self.rec = {"points": self.P.tolist(), "coord_space": "image", "image_ref_size": {"w": n, "h": n},
                    "type": "polygon"}

    def truth_raw(self, P=None, z=Z_TOP):
        """Ortho px of points at elevation z -> raw px (closed form)."""
        P = self.P if P is None else P
        E = OX + P[:, 0] * GSD - self.Ec
        N = OY - P[:, 1] * GSD - self.Nc
        D = AGL - (z - Z_GROUND)
        y_ = math.radians(YAW)
        x = (E * math.cos(y_) - N * math.sin(y_)) / D
        yy = (-E * math.sin(y_) - N * math.cos(y_)) / D
        return np.column_stack((RW / 2.0 + F_PX * x, RH / 2.0 + F_PX * yy))


@pytest.fixture(scope="module")
def dsm_scene(tmp_path_factory):
    return DsmScene(str(tmp_path_factory.mktemp("dsm_scene")))


def test_a_tilted_and_rolled_camera_sees_its_nadir_point_where_the_angles_say():
    f, H = 1000.0, 50.0
    for tilt, roll in ((10.0, 0.0), (0.0, 5.0), (8.0, -4.0)):
        cam = DG.Camera(0.0, 0.0, H, f, 800, 600, DG.rotation(0.0, tilt, roll))
        uv, ok = cam.project([0.0], [0.0], [0.0])
        assert ok[0]
        # looking forward / to the right: the point below is behind / to the left
        assert uv[0, 1] - 300 == pytest.approx(f * math.tan(math.radians(tilt)) / math.cos(math.radians(roll)),
                                               abs=1e-6)
        assert uv[0, 0] - 400 == pytest.approx(-f * math.tan(math.radians(roll)), abs=1e-6)


def test_the_dsm_is_sampled_at_its_own_elevations(dsm_scene):
    from pyproj import Transformer
    dsm = DG.open_dsm(dsm_scene.dsm)
    to_ll = Transformer.from_crs(32721, 4326, always_xy=True)
    lon, lat = to_ll.transform([dsm_scene.bE, dsm_scene.Ec - 30], [dsm_scene.bN, dsm_scene.Nc - 30])
    z = dsm.sample(lat, lon)
    assert z[0] == pytest.approx(Z_TOP, abs=1e-3) and z[1] == pytest.approx(Z_GROUND, abs=1e-3)


def test_rays_cast_on_the_dsm_project_back_to_their_pixels(dsm_scene):
    dsm = DG.open_dsm(dsm_scene.dsm)
    g = CF.frame_for(dsm_scene.frame)
    cam, why = DG.camera_for(g, dsm)
    assert cam is not None, why
    assert cam.z == pytest.approx(Z_GROUND + AGL) and cam.f == pytest.approx(F_PX)
    pts = np.column_stack((np.linspace(20, RW - 20, 15), np.linspace(30, RH - 30, 15)))
    pts = np.vstack((pts, dsm_scene.truth_raw()))
    lat, lon, z, ok = DG.cast(cam, dsm, pts)
    assert ok.all()
    uv, ok2 = cam.project(lat, lon, z)
    assert ok2.all() and np.abs(uv - pts).max() < 0.05
    # the crown's rays stop on the block top, not on the ground
    assert np.allclose(z[15:], Z_TOP, atol=0.05)


def _err_m(a, b, gsd):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b), axis=1).mean() * gsd)


def test_the_dsm_puts_an_emergent_crown_where_the_flat_footprint_does_not(dsm_scene):
    ctx = CF.prepare_source(dsm_scene.ortho, dsm_scene.rec, {}, {"method": "geo"})
    truth = dsm_scene.truth_raw()
    gsd_top = (AGL - (Z_TOP - Z_GROUND)) / F_PX
    flat = CF.find_in_target(ctx, dsm_scene.frame, {}, {"method": "geo"})
    with_dsm = CF.find_in_target(ctx, dsm_scene.frame, {}, {"method": "geo", "dsm": dsm_scene.dsm})
    assert with_dsm.extra.get("dsm"), with_dsm.message
    assert _err_m(with_dsm.raw_pts, truth, gsd_top) < 0.2
    assert _err_m(flat.raw_pts, truth, gsd_top) > 3.0


@pytest.mark.parametrize("method", ["stackreg", "exhaustive"])
def test_the_crown_is_found_in_the_raw_frame_with_the_dsm(dsm_scene, method):
    ctx = CF.prepare_source(dsm_scene.ortho, dsm_scene.rec, {}, {"method": method})
    # the registration itself (an aligned frame otherwise keeps its DSM projection)
    r = CF.find_in_target(ctx, dsm_scene.frame, {}, {"method": method, "dsm": dsm_scene.dsm,
                                                    "dsm_aligned_projection": False})
    gsd_top = (AGL - (Z_TOP - Z_GROUND)) / F_PX
    assert r.status == "found", (r.status, r.message, r.score)
    assert _err_m(r.raw_pts, dsm_scene.truth_raw(), gsd_top) < 0.5


def test_from_the_raw_frame_back_to_the_orthomosaic(dsm_scene):
    g = CF.frame_for(dsm_scene.frame)
    truth_raw = dsm_scene.truth_raw()
    rec, ref, _inside = g.to_record(truth_raw)
    ctx = CF.prepare_source(dsm_scene.frame, {"points": rec, "image_ref_size": ref, "coord_space": "image"},
                            {}, {"method": "geo"})
    r = CF.find_in_target(ctx, dsm_scene.ortho, {}, {"method": "geo", "dsm": dsm_scene.dsm})
    assert r.extra.get("dsm"), r.message
    assert _err_m(r.raw_pts, dsm_scene.P, GSD) < 0.2


def test_a_bad_dsm_path_falls_back_to_the_flat_model(dsm_scene, tmp_path):
    ctx = CF.prepare_source(dsm_scene.ortho, dsm_scene.rec, {}, {"method": "geo"})
    r = CF.find_in_target(ctx, dsm_scene.frame, {}, {"method": "geo", "dsm": str(tmp_path / "missing.tif")})
    flat = CF.find_in_target(ctx, dsm_scene.frame, {}, {"method": "geo"})
    assert "dsm" not in r.extra and "flat model" in r.message
    assert np.allclose(r.raw_pts, flat.raw_pts)


def test_the_overlay_is_the_orthomosaic_where_the_frame_sees_the_ground(dsm_scene):
    dsm = DG.open_dsm(dsm_scene.dsm)
    og = CF.frame_for(dsm_scene.ortho, ax={})
    rgba, (x0, y0), step = DG.overlay_on(og, dsm_scene.frame, dsm)
    assert step == pytest.approx(1.0) and rgba.shape[2] == 4
    valid = rgba[:, :, 3] > 0
    h, w = rgba.shape[:2]
    # ground hidden behind the plateau's edges (closed form: the segment to the
    # camera crosses the box top) is left transparent
    yy, xx = np.mgrid[0:h, 0:w]
    E = OX + (x0 + xx + 0.5) * GSD
    N = OY - (y0 + yy + 0.5) * GSD
    top = (abs(E - dsm_scene.bE) <= BLOCK_HALF) & (abs(N - dsm_scene.bN) <= BLOCK_HALF)
    s = (Z_TOP - Z_GROUND) / AGL
    Eh, Nh = E + s * (dsm_scene.Ec - E), N + s * (dsm_scene.Nc - N)
    hidden = ~top & (abs(Eh - dsm_scene.bE) <= BLOCK_HALF) & (abs(Nh - dsm_scene.bN) <= BLOCK_HALF)
    assert hidden.mean() > 0.1 and (valid & hidden).mean() < 0.005
    assert valid.mean() > 0.35
    ref = dsm_scene.B[int(y0):int(y0) + h, int(x0):int(x0) + w]
    v = valid[:ref.shape[0], :ref.shape[1]]
    a = rgba[:ref.shape[0], :ref.shape[1], 1][v].astype(np.float64)
    b = ref[:, :, 1][v].astype(np.float64)
    assert np.corrcoef(a, b)[0, 1] > 0.95


# ════════════════════════════════════════════════════════════════════════
# The dialog: DSM fields, the search through them, the overlay
# ════════════════════════════════════════════════════════════════════════
@pytest.fixture
def dsm_project(tmp_path, qapp, dsm_scene, monkeypatch):
    """A real ProjectTab with one root: the orthomosaic (crown drawn) + the raw frame."""
    import json
    import shutil
    from PyQt5 import QtCore, QtWidgets
    from .. import canopy_finder_dialog as D
    from .. import canopy_finder_meta as M
    from ..project_tab import ProjectTab
    from .test_canopy_finder import _pump
    store = ("CanoPie_tests", "canopy_finder_dsm")       # by its name: see _private_dialog_settings
    monkeypatch.setattr(D, "SETTINGS_ID", store)
    QtCore.QSettings(*store).clear()
    d = tmp_path / "proj"
    d.mkdir()
    ortho = str(tmp_path / "a_ortho.tif").replace("\\", "/")
    frame = str(tmp_path / "b_frame.jpg").replace("\\", "/")
    shutil.copyfile(dsm_scene.ortho, ortho)
    shutil.copyfile(dsm_scene.frame, frame)
    M._put(frame, dict(M.get_meta(dsm_scene.frame)))
    n = dsm_scene.B.shape[0]
    data = {"project_name": "dsm", "mode": "rgb_only", "root_offset": 0, "current_root_index": 0,
            "root_coordinates": {}, "rgb_folder_path": str(tmp_path), "batch_size": 2,
            "multispectral_root_names": ["R1"], "multispectral_image_data_groups": {"R1": [ortho, frame]},
            "all_polygons": {"crown": {ortho: dict(dsm_scene.rec, name="crown", root="1")}}}
    json.dump(data, open(d / "project.json", "w", encoding="utf-8"))
    tabs = QtWidgets.QTabWidget()
    pt = ProjectTab("dsm", tabs)
    pt.load_project(str(d))
    _pump(qapp, 10.0, lambda: len(pt.viewer_widgets) == 2 and all(
        getattr(w["viewer"], "_image", None) is not None for w in pt.viewer_widgets))
    yield pt, ortho, frame
    dlg = getattr(pt, "_canopy_finder_dialog", None)
    if dlg is not None:
        dlg.close()
        if dlg.browser is not None:
            dlg.browser.close()
    pt.deleteLater()
    QtCore.QSettings(*store).clear()


def test_the_dialog_searches_through_the_dsm_and_lays_the_frame_over_the_mosaic(dsm_project, dsm_scene, qapp,
                                                                                tmp_path, monkeypatch):
    import shutil
    from ..canopy_finder_dialog import existing_record, live_viewer_for
    from .test_canopy_finder import _pump, _run
    pt, ortho, frame = dsm_project
    pt.polygon_manager.find_canopy_for_group("crown")
    dlg = pt._canopy_finder_dialog
    dlg.cb_browser.setChecked(False)
    dlg.dsm_path.setText(dsm_scene.dsm)
    dlg._save_dsm_settings()
    assert dlg.cfg()["dsm"] == dsm_scene.dsm and dlg.ortho_file() == ortho      # a GeoTIFF source
    assert dlg.cb_review.isChecked()                    # check the matches first (default)
    _run(qapp, dlg)
    (r, t, saved), = dlg.results
    # the registered crown is the outline; the DSM projection stays one click away
    assert r.status == "found" and r.extra.get("dsm"), (r.status, r.message)
    assert r.extra.get("registered_pts") is not None and r.geo_pts is not None and r.score is not None
    assert dlg.use_outline(0, "projection")
    assert r.status == "geo" and np.allclose(r.raw_pts, r.geo_pts)
    assert dlg.table.item(0, 3).text().startswith("DSM projection (chosen)")
    assert dlg.use_outline(0, "registered")
    assert r.status == "found" and np.allclose(r.raw_pts, r.extra["registered_pts"])
    assert "registered outline" in dlg.table.item(0, 3).text()
    # nothing chosen or saved yet: the match is suggested and the browser opened on it
    assert saved == "" and t.get("rank") == 1 and t.get("suggested")
    assert "suggested best" in dlg.table.item(0, 3).text()
    b = dlg.browser
    assert b is not None and b.isVisible()
    tgt = [e for e in b.entries if e["kind"] == "target"]
    assert len(tgt) == 1 and tgt[0]["rank"] == 1
    b._use_frame(tgt[0])                                # the user's choice
    assert dlg.results[0][2] == "saved" and dlg.results[0][1].get("best")
    b.close()
    gsd_top = (AGL - (Z_TOP - Z_GROUND)) / F_PX
    _k, rec = existing_record(pt, "crown", frame)
    g = CF.frame_for(frame, ax={})
    assert _err_m(g.from_record(rec), dsm_scene.truth_raw(), gsd_top) < 0.5

    # "Use this frame" laid that frame (alone) over the orthomosaic
    assert dlg.overlay_worker is not None
    _pump(qapp, 60, lambda: not dlg.overlay_worker.isRunning())
    _pump(qapp, 0.3)
    assert len([1 for _v, it in dlg._live_overlays() if type(it).__name__ == "QGraphicsPixmapItem"
                and it.zValue() == 0.75]) == 1
    dlg.clear_overlays()
    # overlay on the open orthomosaic viewer, at the place its pixels say
    dlg.overlay_row(0)
    _pump(qapp, 60, lambda: not dlg.overlay_worker.isRunning())
    _pump(qapp, 0.3)
    from PyQt5 import QtWidgets as _QW
    from .. import image_viewer as _IV
    live = dlg._live_overlays()
    pms = sorted(((vv, it) for vv, it in live if isinstance(it, _QW.QGraphicsPixmapItem)), key=lambda x: x[1].zValue())
    (v, item) = pms[0]
    # the crown again at the frame's own resolution, finer than the whole-frame layer
    assert len(pms) == 2 and pms[1][1].zValue() > item.zValue()
    assert pms[1][1].transform().m11() < 0.8 * item.transform().m11()
    assert v is live_viewer_for(pt, ortho)
    # a layer of its own, above the sharpened viewport tile the viewer draws when
    # zooming in (as a child of the image it disappeared under it), below annotations
    assert item.parentItem() is None and _IV.HIGHRES_TILE_Z < item.zValue() < _IV.POLYGON_Z
    # the crown matched in that frame, projected through the DSM onto the mosaic
    outl = [it for _v, it in live if isinstance(it, _QW.QGraphicsPolygonItem)]
    assert len(outl) == 1 and item.zValue() < outl[0].zValue() < _IV.POLYGON_Z
    oc = outl[0].mapToItem(v._image, outl[0].polygon().boundingRect().center())
    kxy = v._image.pixmap().width() / CF.frame_for(ortho, ax={}).raw_w
    assert abs(oc.x() / kxy - dsm_scene.P[:, 0].mean()) < 8 and abs(oc.y() / kxy - dsm_scene.P[:, 1].mean()) < 8
    # the ticks at the top of the viewer turn each layer on / off
    box = v._cf_overlay_box
    (cb_frame,) = box.frame_cbs.values()                   # one tick per frame laid over
    assert not box.isHidden() and cb_frame.isChecked() and box.cb_crown.isChecked()
    assert cb_frame.text() == os.path.splitext(os.path.basename(frame))[0]
    box.cb_crown.setChecked(False)
    assert item.isVisible() and not outl[0].isVisible()
    box.cb_crown.setChecked(True)
    cb_frame.setChecked(False)                             # the frame off: its crowns too
    assert not item.isVisible() and not outl[0].isVisible()
    cb_frame.setChecked(True)
    assert item.isVisible() and outl[0].isVisible()
    pm = v._image.pixmap()
    og = CF.frame_for(ortho, ax={})
    # the frame is first aligned on the mosaic (whole-frame registration): this
    # synthetic camera has no GPS error, so the correction is tiny
    fc = DG.frame_correction(frame, ortho, DG.open_dsm(dsm_scene.dsm), {})
    assert fc["ok"] and np.hypot(fc["dE"], fc["dN"]) < 0.3, fc
    fcfg, _note = DG.frame_shift_cfg({"dsm": dsm_scene.dsm, "frame_align": True}, frame, ortho)
    _rgba, (x0, y0), step = DG.overlay_on(og, frame, DG.open_dsm(dsm_scene.dsm), fcfg)
    tl = item.mapToItem(v._image, 0.0, 0.0)
    assert tl.x() == pytest.approx(x0 * pm.width() / og.raw_w, abs=1e-6)
    assert tl.y() == pytest.approx(y0 * pm.height() / og.raw_h, abs=1e-6)
    br = item.mapToItem(v._image, float(item.pixmap().width()), float(item.pixmap().height()))
    assert br.x() - tl.x() == pytest.approx(item.pixmap().width() * step * pm.width() / og.raw_w, rel=1e-6)
    dlg.overlay_opacity.setValue(25)
    assert item.opacity() == pytest.approx(0.25)
    dlg.clear_overlays()
    assert item.scene() is None and not dlg._live_overlays() and box.isHidden()

    # an orthomosaic that is not open here: written as a GeoTIFF on its grid
    other = str(tmp_path / "elsewhere_ortho.tif")
    shutil.copyfile(dsm_scene.ortho, other)
    dlg.ortho_path.setText(other)
    dlg.ex_dir.setText(str(tmp_path / "exports"))
    dlg.overlay_row(0)
    _pump(qapp, 60, lambda: not dlg.overlay_worker.isRunning())
    _pump(qapp, 0.3)
    out = os.path.join(str(tmp_path / "exports"), "overlays", "b_frame_on_elsewhere_ortho.tif")
    assert os.path.isfile(out)
    # a preview window shows it at once: the frame over the orthomosaic under it
    from ..canopy_finder_dialog import OverlayPreview
    prev = dlg._previews[-1]
    assert isinstance(prev, OverlayPreview) and prev.out_fp == out and not prev.isHidden()
    assert prev.item.opacity() == pytest.approx(0.25)          # the dialog's slider
    prev.slider.setValue(90)
    assert prev.item.opacity() == pytest.approx(0.9)
    # the frame's polygon ("crown", saved on the frame by the search) projected
    # through the DSM onto the orthomosaic: on the crown drawn there
    from PyQt5 import QtWidgets
    L, = prev.layers.values()
    outl = [it for it in L["outlines"] if isinstance(it, QtWidgets.QGraphicsPolygonItem)]
    assert outl, "no polygon outline in the preview"
    poly = outl[0].polygon()
    c = np.array([[poly[i].x(), poly[i].y()] for i in range(poly.count())]).mean(axis=0)
    assert np.linalg.norm(c - dsm_scene.P.mean(axis=0)) * GSD < 0.5
    prev.cb_outlines.setChecked(False)
    assert not outl[0].isVisible()
    prev.cb_outlines.setChecked(True)
    # a second frame goes into the same preview, as its own layer
    from .. import canopy_finder_meta as M
    frame2 = str(tmp_path / "c_frame2.jpg")
    shutil.copyfile(frame, frame2)
    m2 = dict(M.get_meta(frame))
    m2["lat"] += 5.0 / 110540.0
    M._put(frame2, m2)
    dlg.overlay_frames([frame2])
    _pump(qapp, 60, lambda: not dlg.overlay_worker.isRunning())
    _pump(qapp, 0.3)
    assert dlg._live_previews() == [prev] and len(prev.layers) == 2
    li = prev.layer_list.item(1)
    li.setCheckState(0)
    k2 = li.data(0x0100)
    assert not prev.layers[k2]["overlay"].isVisible() and prev.item.isVisible()
    prev.close()
    # RGB + alpha, not four grey bands
    import tifffile
    with tifffile.TiffFile(out) as tf:
        pg = tf.pages[0]
        assert pg.photometric == tifffile.PHOTOMETRIC.RGB and pg.samplesperpixel == 4
        assert list(pg.extrasamples) == [tifffile.EXTRASAMPLE.UNASSALPHA]
    go, gw = CF.georef(other), CF.georef(out)
    assert gw is not None and gw.epsg == go.epsg
    assert gw.transform[0] == pytest.approx(go.transform[0] + x0 * go.transform[1])
    assert gw.transform[3] == pytest.approx(go.transform[3] + y0 * go.transform[5])
    assert gw.transform[1] == pytest.approx(go.transform[1] * step)


def test_phase_one_and_dji_attitude_are_read_from_their_xmp(tmp_path):
    """Phase One P5 writes its IMU attitude as XMP elements holding rationals
    (Camera:Pitch 26629/5654 = 4.71 deg: nadir is 0, positive looks forward);
    DJI writes gimbal attributes (-90 is nadir)."""
    p1 = tmp_path / "p1.jpg"
    p1.write_bytes(b"\xff\xd8 junk <x:xmpmeta><Camera:IMUPitchAccuracy>2/1</Camera:IMUPitchAccuracy>\n"
                   b"  <Camera:Pitch>26629/5654</Camera:Pitch>\n  <Camera:Roll>-4209/23582</Camera:Roll>\n"
                   b"  <Camera:Yaw>41053/500</Camera:Yaw></x:xmpmeta>")
    tilt, roll, yaw, src = DG.camera_attitude(str(p1))
    assert src == "Phase One IMU"
    # roll negated: positive Camera:Roll looks to the left of the frame (fitted on a P5 flight)
    assert tilt == pytest.approx(26629 / 5654) and roll == pytest.approx(4209 / 23582)
    assert yaw == pytest.approx(82.106)
    dji = tmp_path / "dji.jpg"
    dji.write_bytes(b'\xff\xd8 <rdf:Description drone-dji:GimbalPitchDegree="-85.5" '
                    b'drone-dji:GimbalRollDegree="+1.0" drone-dji:GimbalYawDegree="12.0"/>')
    tilt, roll, yaw, src = DG.camera_attitude(str(dji))
    assert (src, yaw) == ("DJI gimbal", None)
    assert tilt == pytest.approx(4.5) and roll == pytest.approx(1.0)
    plain = tmp_path / "plain.jpg"
    plain.write_bytes(b"\xff\xd8 nothing here")
    assert DG.camera_attitude(str(plain)) == (0.0, 0.0, None, "")


def test_a_canopy_height_over_a_bare_ground_model_raises_every_sample(dsm_scene):
    from pyproj import Transformer
    lon, lat = Transformer.from_crs(32721, 4326, always_xy=True).transform([dsm_scene.Ec - 50], [dsm_scene.Nc - 50])
    plain = DG.open_dsm(dsm_scene.dsm)
    raised = DG.open_dsm(dsm_scene.dsm, 30.0)
    assert raised is not plain
    assert raised.sample(lat, lon)[0] == pytest.approx(plain.sample(lat, lon)[0] + 30.0)
    # with the ground of the scene as the "model" and the plateau height as the
    # canopy, the rays stop on the plateau: the crown is where the true DSM puts it
    flat_ground = os.path.join(os.path.dirname(dsm_scene.dsm), "ground_only.tif")
    import tifffile
    z = tifffile.imread(dsm_scene.dsm).astype(np.float32)
    _write_geotiff(flat_ground, np.full_like(z, Z_GROUND), OX, OY, DSM_GSD)
    ctx = CF.prepare_source(dsm_scene.ortho, dsm_scene.rec, {}, {"method": "geo"})
    r = CF.find_in_target(ctx, dsm_scene.frame, {}, {"method": "geo", "dsm": flat_ground,
                                                     "dsm_surface_offset": Z_TOP - Z_GROUND})
    gsd_top = (AGL - (Z_TOP - Z_GROUND)) / F_PX
    assert r.extra.get("dsm") and _err_m(r.raw_pts, dsm_scene.truth_raw(), gsd_top) < 0.2


def test_an_orthomosaic_is_refused_as_the_dsm(dsm_scene):
    """An RGB orthomosaic in the DSM field gave "elevations" of 0-255 and a
    torn overlay (C:\\phase_one, 2026-11-24): it is refused, with the reason."""
    role, info = DG.raster_role(dsm_scene.ortho)
    assert role == "image" and "not elevations" in info["why"]
    assert DG.raster_role(dsm_scene.dsm)[0] == "elevation"
    with pytest.raises(ValueError, match="not elevations"):
        DG.DSM(dsm_scene.ortho)
    ctx = CF.prepare_source(dsm_scene.ortho, dsm_scene.rec, {}, {"method": "geo"})
    r = CF.find_in_target(ctx, dsm_scene.frame, {}, {"method": "geo", "dsm": dsm_scene.ortho})
    assert "dsm" not in r.extra and "flat model" in r.message


def test_the_dialog_sorts_the_two_files_and_finds_the_partner(dsm_project, dsm_scene, qapp, tmp_path, monkeypatch):
    """Choosing either file of a pair (..._dsm.tif / ..._orthomosaic.tif in one
    folder) fills both fields; an orthomosaic put in the DSM field moves to
    its own; Find and Overlay refuse a DSM that is not elevations."""
    import shutil
    from PyQt5 import QtWidgets
    pt, ortho, frame = dsm_project
    d = tmp_path / "pair"
    d.mkdir()
    o = str(d / "BCI_50ha_2024_orthomosaic_rgb.tif")
    z = str(d / "BCI_50ha_2024_dsm.tif")
    shutil.copyfile(dsm_scene.ortho, o)
    shutil.copyfile(dsm_scene.dsm, z)
    shutil.copyfile(dsm_scene.ortho, str(d / "other_ortho.tif"))
    assert DG.partner(o, "elevation") == z and DG.partner(z, "image") == o
    pt.polygon_manager.find_canopy_for_group("crown")
    dlg = pt._canopy_finder_dialog
    # the orthomosaic picked for the DSM: moved, and its DSM found next to it
    dlg.dsm_path.setText(o)
    dlg.ortho_path.setText("")
    dlg._fields_changed(dlg.dsm_path)
    assert os.path.normcase(dlg.ortho_path.text()) == os.path.normcase(o)
    assert os.path.normcase(dlg.dsm_path.text()) == os.path.normcase(z)
    assert "✔ DSM" in dlg.dsm_status.text() and "✔ Orthomosaic" in dlg.dsm_status.text()
    # the DSM picked: its orthomosaic found when the field is empty
    dlg.ortho_path.setText("")
    dlg._fields_changed(dlg.dsm_path)
    assert os.path.normcase(dlg.ortho_path.text()) == os.path.normcase(o)
    # a wrong DSM typed in: refused by Find and by Overlay, with the reason
    warned = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", staticmethod(lambda *a, **k: warned.append(a[2])))
    dlg.dsm_path.setText(o)
    dlg._update_dsm_status()
    assert "✘ DSM" in dlg.dsm_status.text()
    dlg.start()
    assert dlg.worker is None and warned and "not elevations" in warned[-1]
    dlg.overlay_row(-1)
    assert dlg.overlay_worker is None and "not elevations" in warned[-1]


def test_a_low_score_with_a_dsm_keeps_the_dsm_projection(dsm_scene):
    """Registration that is not confident moved crowns 5-45 m onto other
    crowns (Phase One 2026 vs mosaic 2024): with a DSM the projection is kept."""
    ctx = CF.prepare_source(dsm_scene.ortho, dsm_scene.rec, {}, {"method": "stackreg"})
    cfg = {"method": "stackreg", "dsm": dsm_scene.dsm, "min_ncc": 0.999}
    r = CF.find_in_target(ctx, dsm_scene.frame, {}, cfg)
    geo = CF.find_in_target(ctx, dsm_scene.frame, {}, dict(cfg, method="geo"))
    assert r.status == "geo" and r.extra.get("dsm_kept") and "DSM projection kept" in r.message
    assert np.allclose(r.raw_pts, geo.raw_pts) and r.extra.get("registered_pts") is not None
    assert r.has_polygon and r.angle == 0.0
    pts, _ref, _in = CF.frame_for(dsm_scene.frame, ax={}).to_record(r.raw_pts)
    assert np.allclose(np.asarray(r.record_points), np.asarray(pts))
    # without a DSM a low score stays a low score (nothing better to fall back on)
    r2 = CF.find_in_target(ctx, dsm_scene.frame, {}, dict(cfg, dsm=None))
    assert r2.status == "low_score" and not r2.extra.get("dsm_kept")
    # and the projection can be turned off
    r3 = CF.find_in_target(ctx, dsm_scene.frame, {}, dict(cfg, dsm_keep_projection=False,
                                                          dsm_aligned_projection=False))
    assert r3.status == "low_score"


def test_crowns_of_a_frame_not_found_are_anchored_on_the_found_ones(dsm_project, qapp):
    """Both palms of a Phase One frame were found ~3.4 m W / 2.2 m S of their
    DSM projection (0.5 m apart): a found crown's shift moves the frame's
    other crowns, whose registration was not confident."""
    from types import SimpleNamespace
    pt, ortho, frame = dsm_project
    pt.polygon_manager.find_canopy_for_group("crown")
    dlg = pt._canopy_finder_dialog
    tg = CF.frame_for(ortho, ax={})
    gsd = GSD
    shift = np.array([-3.4 / gsd, 2.2 / gsd])                 # W and S, ortho px

    def result(c, status, kept=False):
        geo = np.array(c, np.float64) + 40 * np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float64)
        r = CF.Result(target_fp=ortho, status=status)
        r.geo_pts = geo
        r.raw_pts = geo + shift if status == "found" else geo.copy()
        r.extra.update(dsm="DSM projection", frame=tg)
        if kept:
            r.extra["dsm_kept"] = True
        r.record_points, r.image_ref_size, _i = tg.to_record(r.raw_pts)
        return r
    dlg.ctx = SimpleNamespace(fp=frame, shape_type="polygon")
    dlg.ctxs = {}
    dlg.results = []
    dlg.table.setRowCount(0)
    for g, r in (("palm", result((300, 300), "found")), ("palm2", result((600, 500), "found")),
                 ("other", result((450, 200), "geo", kept=True))):
        dlg.results.append([r, {"fp": ortho, "group": g, "external": True}, "external"])
        dlg._add_row(len(dlg.results) - 1)
    assert dlg._anchor_results() == [2]
    r = dlg.results[2][0]
    assert np.allclose(r.raw_pts - r.geo_pts, shift)
    assert r.extra["anchored"] == "palm, palm2" and "-3.4 m E, -2.2 m N" in r.message
    assert dlg.table.item(2, 3).text() == "anchored"
    assert dlg._anchor_results() == []                       # once
    # anchors that disagree (> 5 m) move nothing
    dlg.results[1][0].raw_pts = dlg.results[1][0].geo_pts + shift + np.array([40.0 / gsd, 0])
    dlg.results[2][0].extra.pop("anchored")
    dlg.results[2][0].raw_pts = dlg.results[2][0].geo_pts.copy()
    assert dlg._anchor_results() == []
    # one confident crown alone moves nothing (on a Phase One frame the only
    # crown above the threshold was not the same tree in the mosaic)
    dlg.results = dlg.results[:1] + dlg.results[2:]
    dlg.table.removeRow(1)
    assert dlg._anchor_results() == []
    # two crowns whose (not confident) registrations agree within 3 m do anchor
    r0 = dlg.results[0][0]
    r0.status = "geo"
    r0.extra.update(dsm_kept=True, registered_pts=r0.geo_pts + shift + np.array([0.5 / gsd, 0]))
    r0.raw_pts = r0.geo_pts.copy()
    o = dlg.results[1][0]
    o.extra["registered_pts"] = o.geo_pts + shift - np.array([0.5 / gsd, 0])
    assert sorted(dlg._anchor_results()) == [0, 1]
    assert np.allclose(o.raw_pts - o.geo_pts, shift)


def test_a_dsm_next_to_the_orthomosaic_is_never_a_search_target(dsm_scene):
    """Nova pasta (8) holds the orthomosaic and its DSM: both cover the crown,
    but only the image is searched (also for a second ticked crown, whose
    targets the worker classifies itself)."""
    from ..canopy_finder_dialog import classify_targets
    targets = [{"fp": dsm_scene.dsm, "root": "x", "project": None, "external": True},
               {"fp": dsm_scene.ortho, "root": "x", "project": None, "external": True}]
    items, _summary, kind = classify_targets(dsm_scene.ortho, dsm_scene.rec, {}, targets, {})
    by = {os.path.basename(t["fp"]): (state, ok) for t, state, ok in items}
    assert kind == "geotiff"
    assert not by["dsm.tif"][1] and "elevation model" in by["dsm.tif"][0]
    assert bool(by["ortho.tif"][1])


def test_a_frame_with_a_gps_error_is_aligned_on_the_mosaic_as_a_whole(dsm_scene, tmp_path):
    """Its GPS 3 m east and 2 m south of where it was: registering the whole
    frame (orthorectified on the DSM) on the orthomosaic measures that error,
    and the crown is placed right again -- even with no registration of the
    crown itself (method geo)."""
    import shutil
    from .. import canopy_finder_meta as M
    frame = str(tmp_path / "frame_gps_err.jpg")
    shutil.copyfile(dsm_scene.frame, frame)
    m = dict(M.get_meta(dsm_scene.frame))
    err_e, err_n = 3.0, -2.0
    m["lat"] += err_n / 110540.0
    m["lon"] += err_e / (111320.0 * math.cos(math.radians(m["lat"])))
    M._put(frame, m)
    fc = DG.frame_correction(frame, dsm_scene.ortho, DG.open_dsm(dsm_scene.dsm), {})
    assert fc["ok"], fc
    assert fc["dE"] == pytest.approx(-err_e, abs=0.3) and fc["dN"] == pytest.approx(-err_n, abs=0.3)
    ctx = CF.prepare_source(dsm_scene.ortho, dsm_scene.rec, {}, {"method": "geo"})
    gsd_top = (AGL - (Z_TOP - Z_GROUND)) / F_PX
    cfg = {"method": "geo", "dsm": dsm_scene.dsm}
    off = CF.find_in_target(ctx, frame, {}, dict(cfg, frame_align=False))
    on = CF.find_in_target(ctx, frame, {}, dict(cfg, frame_align=True))
    assert _err_m(off.raw_pts, dsm_scene.truth_raw(), gsd_top) > 2.5
    assert _err_m(on.raw_pts, dsm_scene.truth_raw(), gsd_top) < 0.3
    assert "frame aligned on the mosaic" in on.message
    # and back: crown drawn on the frame -> the orthomosaic
    g = CF.frame_for(frame, ax={})
    rec, ref, _i = g.to_record(dsm_scene.truth_raw())
    ctx2 = CF.prepare_source(frame, {"points": rec, "image_ref_size": ref, "coord_space": "image"}, {}, cfg)
    back = CF.find_in_target(ctx2, dsm_scene.ortho, {}, dict(cfg, frame_align=True))
    assert _err_m(back.raw_pts, dsm_scene.P, GSD) < 0.3


def test_frame_alignment_refuses_when_the_two_methods_disagree(dsm_scene, monkeypatch):
    calls = []

    def fake(shift):
        def eng(ref, rv, T8, Treal, cm, cfg, cancel=None):
            calls.append(1)
            h, w = ref.shape[:2]
            m = (T8.shape[1] - w) // 2
            return np.array([[1.0, 0, m + shift], [0, 1.0, m]]), {"score": 0.3}
        return eng
    monkeypatch.setattr(CF, "stackreg_align", fake(0.0))
    monkeypatch.setattr(CF, "exhaustive_align", fake(40.0))
    DG._FC_CACHE.clear()
    fc = DG.frame_correction(dsm_scene.frame, dsm_scene.ortho, DG.open_dsm(dsm_scene.dsm),
                             {"frame_align_res_m": 0.31})
    assert len(calls) == 2 and not fc["ok"] and "disagree" in fc["why"]
    cfg2, note = DG.frame_shift_cfg({"dsm": dsm_scene.dsm, "frame_align": True, "frame_align_res_m": 0.31},
                                    dsm_scene.frame, dsm_scene.ortho)
    assert "camera_shift" not in cfg2 and "not aligned" in note
    DG._FC_CACHE.clear()


def test_neighbour_frames_follow_the_capture_order_on_one_flight_line(tmp_path):
    """The frames just before / after on the same line (heading within 45 deg);
    a frame taken after the turn onto the next line is skipped."""
    from .. import canopy_finder_meta as M
    hd = {1: 90.0, 2: 91.0, 3: 89.0, 4: 270.0, 5: 92.0, 6: 90.5}
    paths = {}
    for n, h in hd.items():
        p = tmp_path / f"P{n:07d}.jpg"
        p.write_bytes(b"\xff\xd8" + bytes(100))
        M._put(str(p), {"lat": 9.15, "lon": -79.85, "track": h, "full": True})
        paths[n] = str(p)
    nb = [os.path.basename(p) for p in DG.frame_neighbours(paths[3], 3)]
    assert nb == ["P0000002.jpg", "P0000001.jpg", "P0000005.jpg"]       # P0000004 turned: skipped
    assert DG.frame_neighbours(paths[3], 0) == []


def test_frames_registered_together_share_one_correction(dsm_scene, tmp_path):
    """Two frames of one line with the same GPS error, mosaicked on the DSM and
    registered as one image: the error is recovered."""
    import shutil
    from .. import canopy_finder_meta as M
    err_e, err_n = 2.5, 1.5
    out = []
    for name, de in (("g1.jpg", 0.0), ("g2.jpg", 0.0)):
        p = str(tmp_path / name)
        shutil.copyfile(dsm_scene.frame, p)
        m = dict(M.get_meta(dsm_scene.frame))
        m["lat"] += err_n / 110540.0
        m["lon"] += (err_e + de) / (111320.0 * math.cos(math.radians(m["lat"])))
        M._put(p, m)
        out.append(p)
    fc = DG.group_correction(out, dsm_scene.ortho, DG.open_dsm(dsm_scene.dsm), {})
    assert fc["ok"] and fc["frames"] == 2, fc
    assert fc["dE"] == pytest.approx(-err_e, abs=0.3) and fc["dN"] == pytest.approx(-err_n, abs=0.3)


def test_the_best_of_the_nearest_frames_is_kept_and_the_others_set_aside(dsm_project, dsm_scene, qapp, tmp_path):
    """A crown searched in the k nearest raw frames: the best is kept (found >
    DSM projection > low score, then a frame aligned on the mosaic, then the
    score, then the crown near the frame centre) and saved; the others are
    alternatives -- rejected, not saved."""
    import shutil
    from types import SimpleNamespace
    from .. import canopy_finder_meta as M
    from ..canopy_finder_dialog import existing_record
    pt, ortho, frame = dsm_project
    pt.polygon_manager.find_canopy_for_group("crown")
    dlg = pt._canopy_finder_dialog
    assert dlg.cb_best_frame.isChecked()
    folder = os.path.dirname(frame)
    fps = [frame]
    for n in (2, 3):
        p = os.path.join(folder, f"b_frame{n}.jpg")
        shutil.copyfile(frame, p)
        M._put(p, dict(M.get_meta(frame)))
        fps.append(p)
    tg = CF.frame_for(frame, ax={})
    truth = dsm_scene.truth_raw()

    def result(fp, status, score, aligned, shift=(0.0, 0.0)):
        r = CF.Result(target_fp=fp, status=status, score=score)
        r.raw_pts = truth + np.asarray(shift)
        r.geo_pts = r.raw_pts.copy()
        r.extra.update(frame=tg, dsm="DSM projection",
                       frame_align="frame aligned on the mosaic (+0.1 m E, +0.0 m N; ...)" if aligned
                       else "frame not aligned on the mosaic (x)")
        r.record_points, r.image_ref_size, _i = tg.to_record(r.raw_pts)
        return r
    dlg.ctx = SimpleNamespace(fp=ortho, shape_type="polygon")
    dlg.ctxs = {}
    dlg.results = []
    dlg._saved_fps = []
    dlg.table.setRowCount(0)
    rows = [result(fps[0], "low_score", 0.15, True), result(fps[1], "found", 0.22, False),
            result(fps[2], "found", 0.31, True, shift=(40, 30))]
    for fp, r in zip(fps, rows):
        dlg._on_result(r, {"fp": fp, "group": "tree", "external": False})
    assert all(s == "" for _r, _t, s in dlg.results), "raw-frame results waited for the best"
    marks = dlg._pick_best_frames()
    assert marks == {2: "best", 0: "alternative", 1: "alternative"}
    assert dlg.results[2][2] == "saved" and existing_record(pt, "tree", fps[2])[1] is not None
    assert existing_record(pt, "tree", fps[0])[1] is None and existing_record(pt, "tree", fps[1])[1] is None
    assert dlg.results[0][1]["rejected"] and dlg.results[1][1]["alternative"]
    assert "best of 3" in dlg.table.item(2, 3).text() and "alternative" in dlg.table.item(0, 3).text()
    # same kind and alignment: the crown nearer the frame centre wins over a
    # slightly higher score? no -- the score first, the centre breaks ties
    a = result(fps[0], "found", 0.25, True, shift=(90, 60))
    b = result(fps[1], "found", 0.25, True)
    assert CanopyFinderDialog_rank(b) > CanopyFinderDialog_rank(a)
    # a crown cut by the frame edge loses to a whole one, whatever its score
    # (a crown between two flight lines: every nearest frame cuts it)
    tg_w = tg.raw_w
    cut = result(fps[0], "found", 0.40, True, shift=(tg_w - truth[:, 0].max() + 30, 0))
    whole = result(fps[1], "geo", 0.12, True)
    from ..canopy_finder_dialog import CanopyFinderDialog
    assert CanopyFinderDialog._crown_inside(whole) == pytest.approx(1.0)
    assert 0.2 < CanopyFinderDialog._crown_inside(cut) < 0.95
    assert CanopyFinderDialog_rank(whole) > CanopyFinderDialog_rank(cut)


def CanopyFinderDialog_rank(r):
    from ..canopy_finder_dialog import CanopyFinderDialog
    return CanopyFinderDialog._frame_rank(r)


def test_a_frame_with_gps_altitude_only_takes_its_height_from_the_dsm(dsm_scene, tmp_path):
    """A Phase One frame has a GPS altitude but no height above ground: with a
    DSM it is located from their difference, instead of measuring the ground
    size from overlapping frames -- which downloads ~55 MB neighbours from
    Google Drive (and a lone frame has none)."""
    import shutil
    from .. import canopy_finder_meta as M
    fp = str(tmp_path / "alt_only.jpg")
    shutil.copyfile(dsm_scene.frame, fp)
    m = dict(M.get_meta(dsm_scene.frame))
    m.pop("alt_rel", None)
    M._put(fp, m)
    try:
        CF.set_dsm_hint(None)
        assert CF.frame_for(fp).kind == "pixel"            # nothing to measure it from
        CF.set_dsm_hint({"dsm": dsm_scene.dsm})
        g = CF.frame_for(fp)
        assert g.kind == "exif" and "over the DSM" in g.note, g.note
        # ground size of the flat model ~ (GPS altitude - DSM under the camera) / focal
        gsd = CF.gsd_m(g, g.raw_w / 2, g.raw_h / 2)[0]
        z = DG.open_dsm(dsm_scene.dsm).sample([m["lat"]], [m["lon"]])[0]
        assert gsd == pytest.approx((Z_GROUND + AGL - z) / F_PX, rel=0.02)
    finally:
        CF.set_dsm_hint(None)


@pytest.mark.parametrize("method", ["stackreg", "exhaustive"])
def test_coarse_to_fine_finds_the_crown_at_high_resolution(dsm_scene, method):
    """Found on a coarse grid (crown ~64 px), refined at high resolution: the
    same answer as the full search, the refined outline returned, the DSM /
    frame-alignment context kept for anchoring and the best-frame choice."""
    ctx = CF.prepare_source(dsm_scene.ortho, dsm_scene.rec, {}, {"method": method})
    cfg = {"method": method, "dsm": dsm_scene.dsm, "dsm_aligned_projection": False}
    gsd_top = (AGL - (Z_TOP - Z_GROUND)) / F_PX
    full = CF.find_in_target(ctx, dsm_scene.frame, {}, cfg)
    fast = CF.find_in_target(ctx, dsm_scene.frame, {}, dict(cfg, coarse_to_fine=True))
    assert fast.status == "found", (fast.status, fast.message)
    assert "refined at high resolution" in fast.message
    assert _err_m(fast.raw_pts, dsm_scene.truth_raw(), gsd_top) < 0.5
    assert _err_m(fast.raw_pts, full.raw_pts, gsd_top) < 0.5
    assert fast.extra.get("dsm") and fast.extra.get("coarse_work_gsd_m") > (full.extra.get("work_gsd_m") or 0)
    assert np.allclose(fast.geo_pts, CF.find_in_target(ctx, dsm_scene.frame, {}, dict(cfg, method="geo")).geo_pts)


def test_coarse_to_fine_keeps_the_coarse_match_when_the_refinement_is_not_confident(dsm_scene, monkeypatch):
    ctx = CF.prepare_source(dsm_scene.ortho, dsm_scene.rec, {}, {"method": "stackreg"})
    cfg = {"method": "stackreg", "dsm": dsm_scene.dsm, "coarse_to_fine": True, "dsm_aligned_projection": False}
    real = CF._find_once
    calls = []

    def fake(src, fp, ax=None, c=None, cancel=None):
        r = real(src, fp, ax, c, cancel)
        calls.append(c.get("prior_affine") is not None)
        if c.get("prior_affine") is not None:                 # the refinement
            r.status, r.score = "low_score", 0.05
        return r
    monkeypatch.setattr(CF, "_find_once", fake)
    r = CF.find_in_target(ctx, dsm_scene.frame, {}, cfg)
    assert calls == [False, True]
    assert r.status == "found" and "coarse match kept" in r.message
    gsd_top = (AGL - (Z_TOP - Z_GROUND)) / F_PX
    assert _err_m(r.raw_pts, dsm_scene.truth_raw(), gsd_top) < 1.0


def test_the_user_checks_all_matches_then_chooses_the_frame(dsm_project, dsm_scene, qapp):
    """Review first: all matched frames stay, ranked, the best suggested and
    nothing saved; choosing another one keeps that one and sets the others
    aside (the suggested one included)."""
    import shutil
    from types import SimpleNamespace
    from .. import canopy_finder_meta as M
    from ..canopy_finder_dialog import existing_record
    pt, ortho, frame = dsm_project
    pt.polygon_manager.find_canopy_for_group("crown")
    dlg = pt._canopy_finder_dialog
    folder = os.path.dirname(frame)
    fps = [frame]
    for n in (2, 3):
        p = os.path.join(folder, f"b_frame{n}.jpg")
        shutil.copyfile(frame, p)
        M._put(p, dict(M.get_meta(frame)))
        fps.append(p)
    tg = CF.frame_for(frame, ax={})
    truth = dsm_scene.truth_raw()

    def result(fp, status, score):
        r = CF.Result(target_fp=fp, status=status, score=score)
        r.raw_pts = truth.copy()
        r.geo_pts = truth.copy()
        r.extra.update(frame=tg, dsm="DSM projection", frame_align="frame aligned on the mosaic (x)")
        r.record_points, r.image_ref_size, _i = tg.to_record(r.raw_pts)
        return r
    dlg.ctx = SimpleNamespace(fp=ortho, shape_type="polygon")
    dlg.ctxs, dlg.results, dlg._saved_fps = {}, [], []
    dlg.table.setRowCount(0)
    for fp, st, sc in zip(fps, ("found", "found", "geo"), (0.30, 0.22, 0.15)):
        dlg._on_result(result(fp, st, sc), {"fp": fp, "group": "tree", "external": False})
    ranks = dlg._suggest_best_frames()
    assert ranks == {0: 1, 1: 2, 2: 3}
    assert all(s == "" for _r, _t, s in dlg.results) and not any(t.get("rejected") for _r, t, _s in dlg.results)
    assert dlg.results[0][1]["suggested"] and "match 2 of 3" in dlg.table.item(1, 3).text()
    dlg.choose_frame(1)                                   # not the suggested one
    assert dlg.results[1][2] == "saved" and existing_record(pt, "tree", fps[1])[1] is not None
    assert dlg.results[0][1]["rejected"] and dlg.results[2][1]["rejected"]
    assert existing_record(pt, "tree", fps[0])[1] is None
    assert "best of 3" in dlg.table.item(1, 3).text()


def test_a_browser_tile_shows_a_reduced_picture_in_full_resolution_coordinates(qapp):
    """A Phase One crown window (~3,600 px) is read reduced for its tile (the
    whole 13,468 x 9,564 JPEG was decoded per tile: 7.8 s, now ~1 s); the
    picture is stretched back, the outline and edits stay in raw pixels."""
    from PyQt5 import QtGui
    from ..canopy_browser import CanopyTile
    pts = np.array([[1200.0, 1100.0], [2600.0, 1150.0], [2500.0, 2400.0], [1300.0, 2300.0]])
    e = {"kind": "target", "pts": pts, "x0": 1000, "y0": 900, "x1": 4600, "y1": 4300}
    tile = CanopyTile(e)
    pm = QtGui.QPixmap(900, 850)
    pm.fill()
    tile.load(pm, (4.0, 4.0), (-2.0, -3.0))
    r = tile.scene().sceneRect()
    assert (r.x(), r.y(), r.width(), r.height()) == (-2.0, -3.0, 3600.0, 3400.0)
    poly = tile.poly_item.polygon()
    local = np.array([[poly[i].x(), poly[i].y()] for i in range(poly.count())])
    assert np.allclose(local + (e["x0"], e["y0"]), pts)


def test_the_matched_frames_are_overlaid_after_find_when_asked(dsm_project, dsm_scene, qapp):
    """"Overlay the matched frames" (When found): once the search ends the
    matched raw frame is laid over the orthomosaic -- its viewer here -- with no
    click; without a DSM it is skipped with a note, no dialog."""
    from .test_canopy_finder import _pump, _run
    pt, ortho, frame = dsm_project
    pt.polygon_manager.find_canopy_for_group("crown")
    dlg = pt._canopy_finder_dialog
    assert not dlg.cb_overlay_after.isChecked()          # off by default
    dlg.cb_browser.setChecked(False)
    dlg.cb_review.setChecked(False)
    dlg.cb_overlay_after.setChecked(True)
    dlg.dsm_path.setText(dsm_scene.dsm)
    dlg._save_dsm_settings()
    _run(qapp, dlg)
    assert dlg.overlay_worker is not None
    _pump(qapp, 60, lambda: not dlg.overlay_worker.isRunning())
    _pump(qapp, 0.3)
    from PyQt5 import QtWidgets as _QW
    (v, _item) = min(((vv, it) for vv, it in dlg._live_overlays() if isinstance(it, _QW.QGraphicsPixmapItem)),
                     key=lambda x: x[1].zValue())
    from ..canopy_finder_dialog import live_viewer_for
    assert v is live_viewer_for(pt, ortho)
    dlg.clear_overlays()
    # no DSM: skipped quietly
    dlg.dsm_path.setText("")
    dlg._save_dsm_settings()
    assert dlg._overlay_after_find() is False and "overlay skipped" in dlg.progress.format()


def test_a_dsm_camera_narrows_the_raw_frame_search(monkeypatch):
    """A crown projected through a DSM camera: the rotation searched shrinks to
    +-dsm_angle_range when the frame's heading is measured (not its GPS track),
    the scale to +-dsm_scale_range, the radius to dsm_aligned_radius_m once the
    whole frame is aligned -- the EXIF ranges let a palm cluster 13 m away win
    at 15 deg and x0.85 (Phase One, Barro Colorado, 2026-11-25)."""
    cfg = dict(CF.DEFAULTS)
    gsd = 0.02
    R40 = 40.0 / gsd
    monkeypatch.setattr(DG, "heading_measured", lambda p: True)
    AR, SR, R, note = CF._dsm_search(cfg, 20.0, (0.7, 1.4), R40, gsd, ["f.jpg"], aligned=True)
    # no further than a registration may move the crown and be kept
    # (dsm_aligned_max_move_m): a neighbour 5-18 m away won and was refused
    assert AR == 3.0 and SR == (0.92, 1.08) and abs(R * gsd - 5.0) < 1e-9
    assert "±3°" in note and "±5 m" in note
    # that limit off: dsm_aligned_radius_m alone
    AR, SR, R, note = CF._dsm_search(dict(cfg, dsm_aligned_max_move_m=0), 20.0, (0.7, 1.4), R40, gsd, ["f.jpg"],
                                     aligned=True)
    assert abs(R * gsd - 12.0) < 1e-9 and "12 m" in note
    # not aligned: the radius stays (the GPS error is still in the prior)
    AR, SR, R, note = CF._dsm_search(cfg, 20.0, (0.7, 1.4), R40, gsd, ["f.jpg"], aligned=False)
    assert R == R40 and AR == 3.0
    # the heading is the GPS track: the rotation stays (aircraft crab)
    monkeypatch.setattr(DG, "heading_measured", lambda p: False)
    AR, SR, R, note = CF._dsm_search(cfg, 20.0, (0.7, 1.4), R40, gsd, ["f.jpg"], aligned=True)
    assert AR == 20.0 and SR == (0.92, 1.08)
    # already narrower (the high-resolution refinement): untouched
    AR, SR, R, note = CF._dsm_search(cfg, 2.0, (0.97, 1.03), 2.0 / gsd, gsd, ["f.jpg"], aligned=True)
    assert (AR, SR, R * gsd, note) == (2.0, (0.97, 1.03), 2.0, "")


def test_a_gps_error_beyond_the_alignment_margin_is_searched_again_wider(dsm_scene, monkeypatch):
    """A frame whose GPS is further off than frame_align_margin_m (a P5 frame
    one or two exposures ahead: 12-26 m): the shift found at the edge of the
    window is not trusted, the frame is searched again with twice the margin
    and its real shift -- inside that window, both engines agreeing -- is used."""
    first_m = []

    def clamped(ref, rv, T8, Treal, cm, cfg, cancel=None):
        h, w = ref.shape[:2]
        m = (T8.shape[1] - w) // 2              # the margin in work px
        if not first_m:
            first_m.append(m)
        true = 1.5 * first_m[0]                 # the real shift: 1.5 x the first margin
        return np.array([[1.0, 0, m + min(true, m)], [0, 1.0, m]]), {"score": 0.3}
    monkeypatch.setattr(CF, "stackreg_align", clamped)
    monkeypatch.setattr(CF, "exhaustive_align", clamped)
    DG._FC_CACHE.clear()
    cfg = {"frame_align_res_m": 0.31, "frame_align_margin_m": 3.0}
    fc = DG.frame_correction(dsm_scene.frame, dsm_scene.ortho, DG.open_dsm(dsm_scene.dsm), cfg)
    assert fc["ok"], fc
    assert fc.get("margin_m") == 6.0
    assert math.hypot(fc["dE"], fc["dN"]) == pytest.approx(4.5, rel=0.15)
    # a shift that stays at the edge of the wider window too is still refused
    DG._FC_CACHE.clear()
    first_m.clear()
    monkeypatch.setattr(CF, "stackreg_align", lambda ref, rv, T8, Treal, cm, cfg, cancel=None: (
        np.array([[1.0, 0, T8.shape[1] - ref.shape[1]], [0, 1.0, (T8.shape[0] - ref.shape[0]) // 2]]), {"score": 0.3}))
    monkeypatch.setattr(CF, "exhaustive_align", lambda ref, rv, T8, Treal, cm, cfg, cancel=None: (
        np.array([[1.0, 0, T8.shape[1] - ref.shape[1]], [0, 1.0, (T8.shape[0] - ref.shape[0]) // 2]]), {"score": 0.3}))
    fc = DG.frame_correction(dsm_scene.frame, dsm_scene.ortho, DG.open_dsm(dsm_scene.dsm), cfg)
    assert not fc["ok"] and "search margin" in fc["why"]
    DG._FC_CACHE.clear()



@pytest.mark.parametrize("fast", [False, True])
def test_an_aligned_frame_can_keep_its_dsm_projection_as_the_outline(dsm_scene, fast):
    """dsm_aligned_projection (off by default): on a frame aligned on the
    mosaic the DSM projection is the outline; the registration still runs --
    its score stays, its outline is the alternative. Not aligned: the
    registration is the outline (it recovers the GPS error)."""
    ctx = CF.prepare_source(dsm_scene.ortho, dsm_scene.rec, {}, {"method": "stackreg"})
    cfg = {"method": "stackreg", "dsm": dsm_scene.dsm, "coarse_to_fine": fast, "dsm_aligned_projection": True}
    gsd_top = (AGL - (Z_TOP - Z_GROUND)) / F_PX
    r = CF.find_in_target(ctx, dsm_scene.frame, {}, cfg)
    geo = CF.find_in_target(ctx, dsm_scene.frame, {}, dict(cfg, method="geo"))
    assert r.status == "geo" and r.extra.get("aligned_projection") and r.extra.get("dsm_kept"), r.message
    assert np.allclose(r.raw_pts, geo.raw_pts) and r.offset_m == 0.0 and r.angle == 0.0
    assert r.score is not None and r.extra.get("registered_status") == "found"
    assert _err_m(r.extra["registered_pts"], dsm_scene.truth_raw(), gsd_top) < 0.5
    assert "the DSM projection kept (registration score" in r.message
    pts, _ref, _in = CF.frame_for(dsm_scene.frame, ax={}).to_record(r.raw_pts)
    assert np.allclose(np.asarray(r.record_points), np.asarray(pts))
    x0, y0, x1, y1 = r.square
    c = np.asarray(r.raw_pts).mean(axis=0)
    assert x0 <= c[0] <= x1 and y0 <= c[1] <= y1
    # the frame not aligned: the registered crown is the outline
    r2 = CF.find_in_target(ctx, dsm_scene.frame, {}, dict(cfg, frame_align=False))
    assert r2.status == "found" and not r2.extra.get("aligned_projection")
    # off by default: the registered crown is the outline, the projection one click away
    r3 = CF.find_in_target(ctx, dsm_scene.frame, {}, {k: v for k, v in cfg.items() if k != "dsm_aligned_projection"})
    assert r3.status == "found" and not r3.extra.get("aligned_projection")
    assert r3.extra.get("registered_pts") is not None and r3.geo_pts is not None



def test_a_crown_is_projected_as_one_surface_and_keeps_its_drawn_shape(dsm_scene):
    """An outline drawn along a crown's edge has vertices where the DSM drops
    into the gap beside it (a Phase One crown: a median 6.6 m below the crown
    top, heights spread 12.5 m): each vertex projected at the DSM under it moves
    its own way and the outline deforms. Projected as one surface at the
    crown's height (the median DSM inside it), it keeps its drawn shape."""
    og, tg = CF.frame_for(dsm_scene.ortho), CF.frame_for(dsm_scene.frame)
    a = np.linspace(0, 2 * math.pi, 41)[:-1]
    cx, cy = (dsm_scene.bE + BLOCK_HALF - 6.0 - OX) / GSD, (OY - dsm_scene.bN) / GSD
    P = np.column_stack((cx + 10.0 / GSD * np.cos(a), cy + 8.0 / GSD * np.sin(a)))   # 20 % past the plateau edge
    dsm = DG.open_dsm(dsm_scene.dsm)
    assert DG.crown_height(og, P, dsm) == pytest.approx(Z_TOP)
    _A, rigid, note = DG.dsm_prior(og, tg, P, {"dsm": dsm_scene.dsm})
    _A, per_vertex, _n = DG.dsm_prior(og, tg, P, {"dsm": dsm_scene.dsm, "dsm_rigid": False})
    truth = dsm_scene.truth_raw(P, z=Z_TOP)                # the crown at its own height
    gsd_top = (AGL - (Z_TOP - Z_GROUND)) / F_PX
    assert _err_m(rigid, truth, gsd_top) < 0.05 and "crown's height" in note
    edge = dsm_scene.bE + BLOCK_HALF
    off = np.array([(OX + x * GSD) > edge + 1.0 for x, _y in P])          # over the ground
    on = np.array([(OX + x * GSD) < edge - 1.0 for x, _y in P])           # well on the plateau
    assert off.sum() >= 4 and on.sum() >= 20
    # per vertex: the vertices past the edge are projected at the ground, 30 m lower
    moved = np.linalg.norm(per_vertex - truth, axis=1) * gsd_top
    assert moved[off].min() > 2.0 and moved[on].max() < 0.05


def test_a_frame_that_fails_to_read_is_read_again_and_never_reported_as_off_the_mosaic(dsm_scene, monkeypatch):
    """A frame streamed from a cloud drive can fail to read now and then: the
    alignment reads it once more; a read that keeps failing says so, is not
    cached, and the next search reads the frame again (six Phase One frames
    that had aligned came out "no frame reaches the orthomosaic")."""
    real = DG.overlay_on
    calls = []

    def flaky(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise ValueError("cannot decode frame.jpg")
        return real(*a, **k)
    monkeypatch.setattr(DG, "overlay_on", flaky)
    monkeypatch.setattr(DG.time, "sleep", lambda s: None)
    _flight_reset()                              # no picture of the frame kept from an earlier test
    dsm = DG.open_dsm(dsm_scene.dsm)
    fc = DG.frame_correction(dsm_scene.frame, dsm_scene.ortho, dsm, {})
    assert len(calls) == 2 and fc["ok"], fc
    # once read, its picture is kept: measured again, the frame is not read again
    DG._FC_CACHE.clear()
    assert DG.frame_correction(dsm_scene.frame, dsm_scene.ortho, dsm, {})["ok"] and len(calls) == 2
    # never readable: said so, not cached
    monkeypatch.setattr(DG, "overlay_on", lambda *a, **k: (_ for _ in ()).throw(ValueError("cannot decode frame.jpg")))
    _flight_reset()
    fc = DG.frame_correction(dsm_scene.frame, dsm_scene.ortho, dsm, {})
    assert not fc["ok"] and "could not be read" in fc["why"] and fc.get("transient")
    assert not DG._FC_CACHE
    # a frame really outside the mosaic is not read twice and is cached
    calls.clear()

    def outside(*a, **k):
        calls.append(1)
        raise ValueError("the frame is outside the orthomosaic")
    monkeypatch.setattr(DG, "overlay_on", outside)
    fc = DG.frame_correction(dsm_scene.frame, dsm_scene.ortho, dsm, {})
    assert len(calls) == 1 and fc["why"] == "no frame reaches the orthomosaic" and len(DG._FC_CACHE) == 1
    DG._FC_CACHE.clear()


def test_an_aligned_frame_is_preferred_and_a_failed_alignment_never_reads_as_aligned(dsm_scene):
    """The best frame of a crown: one aligned on the mosaic before one whose
    alignment failed, even when the latter shows the outline whole -- that
    outline kept the frame's GPS error (Phase One tree4: the suggested best
    was the one frame that could not be aligned). "frame not aligned on the
    mosaic (...)" must not count as aligned."""
    from ..canopy_finder_dialog import CanopyFinderDialog as D
    tg = CF.frame_for(dsm_scene.frame)
    W, H = tg.raw_w, tg.raw_h
    sq = lambda cx, cy, r: np.array([[cx - r, cy - r], [cx + r, cy - r], [cx + r, cy + r], [cx - r, cy + r]], float)

    def res(note, pts, score):
        r = CF.Result(target_fp=dsm_scene.frame, status="found", raw_pts=pts, score=score)
        r.extra.update(frame=tg, frame_align=note, dsm="DSM projection")
        return r
    unaligned = res("frame not aligned on the mosaic (StackReg and the exhaustive search disagree by 66.9 m)",
                    sq(W / 2, H / 2, 60), 0.45)                        # whole, in the middle
    aligned = res("frame aligned on the mosaic (+1.0 m E, -0.5 m N; two methods 0.3 m apart, score 0.30)",
                  sq(W - 20, H / 2, 60), 0.25)                         # cut by the frame edge
    assert D._frame_rank(unaligned)[0] == 0 and D._frame_rank(aligned)[0] == 1
    assert D._crown_inside(unaligned) == pytest.approx(1.0) and D._crown_inside(aligned) < 0.7
    assert D._frame_rank(aligned) > D._frame_rank(unaligned)


def test_on_an_aligned_frame_registration_refines_the_crown_but_does_not_relocate_it(dsm_scene):
    """The camera of an aligned frame is right to ~0.7 m: a registration that
    moves the crown further than dsm_aligned_max_move_m from its projection is
    on another crown, and the projection is kept; a registration that could not
    match (a leafless crown) leaves the projection as a placed result."""
    ctx = CF.prepare_source(dsm_scene.ortho, dsm_scene.rec, {}, {"method": "stackreg"})
    cfg = {"method": "stackreg", "dsm": dsm_scene.dsm}
    ok = CF.find_in_target(ctx, dsm_scene.frame, {}, cfg)                 # moves ~0 m: kept
    assert ok.status == "found" and not ok.extra.get("registration_too_far")
    far = CF.find_in_target(ctx, dsm_scene.frame, {}, dict(cfg, dsm_aligned_max_move_m=1e-6))
    assert far.status == "geo" and far.extra.get("registration_too_far") and far.extra.get("aligned_projection")
    assert np.allclose(far.raw_pts, far.geo_pts) and far.extra.get("registered_pts") is not None
    assert "registration moved the crown" in far.message
    low = CF.find_in_target(ctx, dsm_scene.frame, {}, dict(cfg, min_ncc=0.999))
    assert low.status == "geo" and low.extra.get("dsm_kept") and low.extra.get("aligned_projection")
    from ..canopy_finder_dialog import CanopyFinderDialog as D
    assert D._frame_rank(low)[2] == 3                                     # counts as placed, like found


def test_the_best_frame_is_the_one_that_sees_the_crown_most_vertically(dsm_scene):
    """Between frames alike in alignment, completeness and kind, the camera's
    view angle of the crown decides (tilt and roll included) before the
    registration score: a banked Phase One frame saw a bare crown 16 deg off
    nadir near its centre, the frame beside it at 10 deg -- the one people
    picked by eye (score 0.11 against 0.26 for a crown whose leaves had gone)."""
    from ..canopy_finder_dialog import CanopyFinderDialog as D
    dsm = DG.open_dsm(dsm_scene.dsm)
    tg = CF.frame_for(dsm_scene.frame)
    v = DG.view_angle(tg, dsm_scene.truth_raw(), dsm, {})
    horiz = math.hypot(*BLOCK_OFF)                      # the crown sits on the block, nadir camera
    assert v == pytest.approx(math.degrees(math.atan(horiz / (AGL - (Z_TOP - Z_GROUND)))), abs=0.3)
    ctx = CF.prepare_source(dsm_scene.ortho, dsm_scene.rec, {}, {"method": "stackreg"})
    r = CF.find_in_target(ctx, dsm_scene.frame, {}, {"method": "stackreg", "dsm": dsm_scene.dsm})
    assert r.extra.get("view_deg") == pytest.approx(v, abs=0.5)
    import copy
    steep, vertical = copy.deepcopy(r), copy.deepcopy(r)
    steep.extra["view_deg"], steep.score = 16.1, 0.26
    vertical.extra["view_deg"], vertical.score = 10.2, 0.11
    assert D._frame_rank(vertical) > D._frame_rank(steep)


def test_views_within_one_5_degree_step_go_by_the_score(dsm_scene):
    """The view angle ranks in FRAME_VIEW_STEP_DEG (5 deg) steps and the score
    decides inside one: a FLIR Duo Pro R crown seen at 4.4 deg (score 0.43, a
    frame of the afternoon flight, in other light) beat the same crown at 4.7 deg
    (0.67) only by whole degrees. A step apart the more vertical view still wins,
    whatever the scores (16.1 against 10.2 deg: the test above)."""
    from ..canopy_finder_dialog import CanopyFinderDialog as D, FRAME_VIEW_STEP_DEG
    assert FRAME_VIEW_STEP_DEG == 5.0
    tg = CF.frame_for(dsm_scene.frame)
    W, H = tg.raw_w, tg.raw_h
    pts = np.array([[W / 2 - 60, H / 2 - 60], [W / 2 + 60, H / 2 - 60], [W / 2 + 60, H / 2 + 60],
                    [W / 2 - 60, H / 2 + 60]], float)

    def res(view, score):
        r = CF.Result(target_fp=dsm_scene.frame, status="found", raw_pts=pts, score=score)
        r.extra.update(frame=tg, frame_align="frame aligned on the mosaic (+0.4 m E, +0.2 m N; two methods "
                                             "0.3 m apart, score 0.35)", dsm="DSM projection", view_deg=view)
        return r
    afternoon, morning = res(4.4, 0.43), res(4.7, 0.67)
    assert D._frame_rank(afternoon)[3] == D._frame_rank(morning)[3] == 0.0       # one step
    assert D._frame_rank(morning) > D._frame_rank(afternoon)
    oblique = res(5.1, 0.90)                                                     # the next step
    assert D._frame_rank(afternoon) > D._frame_rank(oblique)
    assert D._frame_rank(res(None, 0.10))[3] == 0.0                              # no view: as before


def test_a_projection_kept_because_the_registration_went_too_far_is_neither_aligned_nor_placed(dsm_scene):
    """On an aligned frame a registration that moves the crown further than
    dsm_aligned_max_move_m leaves the projection; in the best-frame order that
    projection counts as neither aligned nor placed. Over 735 such refusals on 34
    FLIR Duo Pro R flights the kept projection matched the mosaic once (NCC >= 0.3),
    the refused registration in 34-46 %; ranked as aligned and placed it was
    suggested over frames where the crown was found (one crown on 10 of 15 dates).
    A projection kept because the registration could not match (a leafless crown)
    still counts as aligned and placed."""
    from ..canopy_finder_dialog import CanopyFinderDialog as D
    tg = CF.frame_for(dsm_scene.frame)
    W, H = tg.raw_w, tg.raw_h
    pts = np.array([[W / 2 - 60, H / 2 - 60], [W / 2 + 60, H / 2 - 60], [W / 2 + 60, H / 2 + 60],
                    [W / 2 - 60, H / 2 + 60]], float)
    aligned = "frame aligned on the mosaic (+0.4 m E, +0.2 m N; two methods 0.3 m apart, score 0.35)"
    unaligned = "frame not aligned on the mosaic (StackReg and the exhaustive search disagree by 9.0 m)"

    def res(status, note, score, **extra):
        r = CF.Result(target_fp=dsm_scene.frame, status=status, raw_pts=pts, score=score)
        r.extra.update(frame=tg, frame_align=note, dsm="DSM projection", view_deg=3.0, **extra)
        return r
    far = res("geo", aligned, 0.42, aligned_projection=True, registration_too_far=True, dsm_kept=True)
    found = res("found", unaligned, 0.36)
    low = res("geo", aligned, 0.12, aligned_projection=True, dsm_kept=True)
    assert D._frame_rank(far)[0] == 0 and D._frame_rank(far)[2] == 2         # a DSM projection, unaligned
    assert D._frame_rank(found) > D._frame_rank(far)
    assert D._frame_rank(low)[0] == 1 and D._frame_rank(low)[2] == 3          # could not match: as before
    assert D._frame_rank(low) > D._frame_rank(found)


def test_the_offset_between_two_mosaics_is_measured_where_a_frame_is(dsm_scene, tmp_path):
    """Two mosaics of one place from different surveys sit a few metres apart:
    a window of one registered on the other gives the offset to add to a
    position on the first (as frame_correction, both engines agreeing)."""
    from pyproj import Transformer
    from .test_canopy_finder import _write_geotiff
    dx, dy = 2.0, -1.5                                   # the copy is placed 2 m east, 1.5 m south
    copy = _write_geotiff(str(tmp_path / "ortho_shifted.tif"), dsm_scene.B, OX + dx, OY + dy, GSD)
    lon, lat = Transformer.from_crs(32721, 4326, always_xy=True).transform(dsm_scene.Ec, dsm_scene.Nc)
    DG._OO_CACHE.clear()
    off = DG.ortho_offset(copy, dsm_scene.ortho, lat, lon, {})
    assert off["ok"], off
    assert off["dE"] == pytest.approx(-dx, abs=0.3) and off["dN"] == pytest.approx(-dy, abs=0.3)
    back = DG.ortho_offset(dsm_scene.ortho, copy, lat, lon, {})
    assert back["dE"] == pytest.approx(dx, abs=0.3) and back["dN"] == pytest.approx(dy, abs=0.3)
    DG._OO_CACHE.clear()


def test_a_frame_that_will_not_align_is_aligned_on_the_dsms_own_mosaic(dsm_scene, monkeypatch):
    """A frame that does not align on the image the crown was drawn on is
    aligned on the second mosaic (the DSM's own survey) and its camera moved by
    the offset between the two mosaics, so the crown keeps the first mosaic's
    coordinates; without a second mosaic it stays not aligned."""
    calls = []

    def fake_best(frame_fp, ortho_fp, dsm, cfg):
        calls.append(os.path.basename(str(ortho_fp)))
        if os.path.basename(str(ortho_fp)) == "ortho.tif":
            return {"ok": False, "why": "StackReg and the exhaustive search disagree by 58.5 m", "source": "frame"}
        return {"ok": True, "dE": -18.2, "dN": -0.5, "agree_m": 0.6, "score": 0.3, "source": "frame"}
    monkeypatch.setattr(DG, "best_correction", fake_best)
    monkeypatch.setattr(DG, "ortho_offset", lambda a, b, lat, lon, cfg=None: {"ok": True, "dE": -0.7, "dN": 2.6})
    cfg = {"dsm": dsm_scene.dsm, "frame_align": True, "frame_align_ortho2": dsm_scene.dsm}
    cfg2, note = DG.frame_shift_cfg(cfg, dsm_scene.frame, dsm_scene.ortho)
    (shift,) = cfg2["camera_shift"].values()
    assert shift == pytest.approx((-18.9, 2.1)) and calls == ["ortho.tif", "dsm.tif"]
    assert note.startswith("frame aligned on the mosaic") and "moved by the mosaics' offset" in note
    cfg3, note3 = DG.frame_shift_cfg(dict(cfg, frame_align_ortho2=None), dsm_scene.frame, dsm_scene.ortho)
    assert "camera_shift" not in cfg3 and note3.startswith("frame not aligned")


def test_a_crown_moved_by_the_user_moves_its_frame_and_the_overlay(dsm_project, dsm_scene, qapp):
    """The user drags a matched crown in its raw frame (browser / viewer): the
    frame's camera is moved so the crown drawn on the mosaic projects onto the
    moved outline, and the frame laid over the mosaic is laid again there."""
    from .test_canopy_finder import _pump, _run
    pt, ortho, frame = dsm_project
    pt.polygon_manager.find_canopy_for_group("crown")
    dlg = pt._canopy_finder_dialog
    dlg.cb_browser.setChecked(False)
    dlg.cb_review.setChecked(False)
    dlg.dsm_path.setText(dsm_scene.dsm)
    dlg._save_dsm_settings()
    _run(qapp, dlg)
    (r, t, _s), = dlg.results
    dlg.overlay_row(0)
    _pump(qapp, 60, lambda: not dlg.overlay_worker.isRunning())
    _pump(qapp, 0.3)
    first = min((it for _v, it in dlg._live_overlays() if type(it).__name__ == "QGraphicsPixmapItem"),
                key=lambda it: it.zValue())
    x_before = first.sceneBoundingRect().center().x()
    moved = np.asarray(r.raw_pts, np.float64) + (40.0, 0.0)          # 40 px to the right in the frame
    r.raw_pts = moved
    shift = dlg.crown_moved(0)
    assert shift is not None and math.hypot(*shift) > 1.0
    # with that camera the drawn crown projects onto the moved outline
    cfg = {"dsm": dsm_scene.dsm, "frame_align": True, "camera_shift_user": dict(dlg._user_shift)}
    fcfg, note = DG.frame_shift_cfg(cfg, frame, ortho)
    assert "placed by the crown you moved" in note
    _A, proj, _n = DG.dsm_prior(CF.frame_for(ortho), CF.frame_for(frame), dsm_scene.P, fcfg)
    assert np.abs(proj.mean(axis=0) - moved.mean(axis=0)).max() < 1.5
    # and the overlay was laid again, in a new place
    _pump(qapp, 60, lambda: not dlg.overlay_worker.isRunning())
    _pump(qapp, 0.3)
    again = min((it for _v, it in dlg._live_overlays() if type(it).__name__ == "QGraphicsPixmapItem"),
                key=lambda it: it.zValue())
    assert again is not first and abs(again.sceneBoundingRect().center().x() - x_before) > 0.5
    dlg.clear_overlays()


def test_a_crown_moved_in_the_browser_moves_the_overlay(dsm_project, dsm_scene, qapp):
    """The user drags the matched crown in the canopy browser: the frame laid
    over the mosaic is laid again where the moved crown puts it."""
    from .test_canopy_finder import _pump, _run
    pt, ortho, frame = dsm_project
    pt.polygon_manager.find_canopy_for_group("crown")
    dlg = pt._canopy_finder_dialog
    dlg.cb_browser.setChecked(False)
    dlg.cb_review.setChecked(False)
    dlg.dsm_path.setText(dsm_scene.dsm)
    dlg._save_dsm_settings()
    _run(qapp, dlg)
    dlg.overlay_row(0)
    _pump(qapp, 60, lambda: not dlg.overlay_worker.isRunning())
    _pump(qapp, 0.3)
    first = min((it for _v, it in dlg._live_overlays() if type(it).__name__ == "QGraphicsPixmapItem"),
                key=lambda it: it.zValue())
    x_before = first.sceneBoundingRect().center().x()
    dlg.open_browser()
    _pump(qapp, 0.5)
    b = dlg.browser
    tile = next(t for t, _w in b.tiles if t.entry["kind"] == "target")
    tile._outline_moved(40, 0)
    assert dlg._user_shift, "the moved crown did not move its frame"
    _pump(qapp, 60, lambda: not dlg.overlay_worker.isRunning())
    _pump(qapp, 0.5)
    again = min((it for _v, it in dlg._live_overlays() if type(it).__name__ == "QGraphicsPixmapItem"),
                key=lambda it: it.zValue())
    assert again is not first and abs(again.sceneBoundingRect().center().x() - x_before) > 0.5
    b.close()
    dlg.clear_overlays()


def test_the_overlay_draws_the_current_match_not_an_older_saved_polygon(dsm_project, dsm_scene, qapp):
    """A polygon saved on the frame by an earlier run must not replace the
    crown Find canopy holds now (tree18: a bad old registration was overlaid
    while the browser showed the good one)."""
    from .test_canopy_finder import _run
    pt, ortho, frame = dsm_project
    pt.polygon_manager.find_canopy_for_group("crown")
    dlg = pt._canopy_finder_dialog
    dlg.cb_browser.setChecked(False)
    dlg.cb_review.setChecked(False)
    dlg.dsm_path.setText(dsm_scene.dsm)
    dlg._save_dsm_settings()
    _run(qapp, dlg)
    (r, _t, _s), = dlg.results
    good = np.asarray(r.raw_pts, np.float64)
    stale = good + (900.0, 0.0)
    dlg._frame_polygons = lambda f, max_n=200: [("crown", stale), ("other", stale + 50)]
    polys = dict(dlg._overlay_polygons(frame))
    assert np.allclose(polys["crown"], good)          # the current result, not the saved one
    assert "other" in polys                           # saved crowns with no result still shown


def test_a_frame_that_does_not_align_is_placed_by_its_matched_crown(dsm_project, dsm_scene, qapp, monkeypatch):
    """A frame whose alignment fails but whose crown registration found the
    crown is laid over the mosaic where that crown puts it, not by its GPS
    (tree54: every frame failed by 2-4 m and the overlays lay all around)."""
    from .test_canopy_finder import _pump, _run
    pt, ortho, frame = dsm_project
    pt.polygon_manager.find_canopy_for_group("crown")
    dlg = pt._canopy_finder_dialog
    dlg.cb_browser.setChecked(False)
    dlg.cb_review.setChecked(False)
    dlg.dsm_path.setText(dsm_scene.dsm)
    dlg._save_dsm_settings()
    _run(qapp, dlg)
    (r, _t, _s), = dlg.results
    monkeypatch.setattr(DG, "best_correction", lambda *a, **k: {"ok": False, "why": "test: no alignment",
                                                                 "dE": 0.0, "dN": 0.0})

    def lay():
        dlg.clear_overlays()
        dlg.overlay_row(0)
        _pump(qapp, 60, lambda: not dlg.overlay_worker.isRunning())
        _pump(qapp, 0.3)
        return min((it for _v, it in dlg._live_overlays() if type(it).__name__ == "QGraphicsPixmapItem"),
                   key=lambda it: it.zValue())
    r.status = "found"
    r.extra["frame_align"] = "frame not aligned on the mosaic (test)"
    x0 = lay().sceneBoundingRect().center().x()
    r.raw_pts = np.asarray(r.raw_pts, np.float64) + (40.0, 0.0)      # registration found it 40 px over
    item = lay()
    assert "placed by its matched crown" in item.toolTip()
    assert abs(item.sceneBoundingRect().center().x() - x0) > 0.5
    dlg.clear_overlays()


def test_frame_alignment_keeps_engines_a_few_metres_apart(dsm_scene, monkeypatch):
    """Engines 3 m apart (tree54's frames: 2.4-3.5 m) align, on their mean;
    tens of metres apart (a wrong match) still do not."""
    def fake(shift):
        def eng(ref, rv, T8, Treal, cm, cfg, cancel=None):
            h, w = ref.shape[:2]
            m = (T8.shape[1] - w) // 2
            return np.array([[1.0, 0, m + shift], [0, 1.0, m]]), {"score": 0.3}
        return eng
    px = 3.0 / 0.31                                    # 3 m in work pixels
    monkeypatch.setattr(CF, "stackreg_align", fake(0.0))
    monkeypatch.setattr(CF, "exhaustive_align", fake(px))
    DG._FC_CACHE.clear()
    fc = DG.frame_correction(dsm_scene.frame, dsm_scene.ortho, DG.open_dsm(dsm_scene.dsm),
                             {"frame_align_res_m": 0.31})
    assert fc["ok"] and 2.5 < fc["agree_m"] < 3.5, fc
    assert DG.FRAME_ALIGN_AGREE_M == 5.0


# ════════════════════════════════════════════════════════════════════════
# A big crown stitched from several frames
# ════════════════════════════════════════════════════════════════════════
def test_a_crown_cut_by_two_frames_is_stitched_whole_and_seamless(dsm_scene, monkeypatch):
    """Two frames that each see ~60 % of a crown, the second 5 px off and
    darker (each frame is stretched on its own): stitched, the crown is whole,
    StackReg moves the second frame back and its colours match the first."""
    og = CF.frame_for(dsm_scene.ortho, ax={})
    rng = np.random.default_rng(3)
    T = cv2.GaussianBlur(rng.uniform(0, 255, (900, 900, 3)).astype(np.float32), (0, 0), 3)
    T = cv2.normalize(T, None, 20, 235, cv2.NORM_MINMAX).astype(np.uint8)
    P = np.array([[300, 300], [500, 300], [500, 460], [300, 460]], np.float64)
    shift = (5.0, -3.0)
    seen = {"a": lambda X: X < 425, "b": lambda X: X > 375}

    def fake(ortho_geo, fp, dsm, cfg=None, step=None, window=None, cancel=None, **k):
        x0, y0 = math.floor(window[0] / step) * step, math.floor(window[1] / step) * step
        w, h = int(math.ceil((window[2] - x0) / step)), int(math.ceil((window[3] - y0) / step))
        yy, xx = np.mgrid[0:h, 0:w]
        X, Y = x0 + xx * step, y0 + yy * step
        sh = shift if fp == "b" else (0.0, 0.0)
        img = cv2.remap(T, (X + sh[0]).astype(np.float32), (Y + sh[1]).astype(np.float32), cv2.INTER_LINEAR)
        if fp == "b":
            img = np.clip(img.astype(np.float64) * 0.7 + 10, 0, 255).astype(np.uint8)
        a = np.where(seen[fp](X), 255, 0).astype(np.uint8)
        return np.dstack((img, a)), (float(x0), float(y0)), float(step)

    monkeypatch.setattr(DG, "overlay_on", fake)
    frames = [{"fp": "b", "cfg": {}, "view_deg": 9.0}, {"fp": "a", "cfg": {}, "view_deg": 2.0}]
    res = DG.stitch_crown(og, P, frames, dsm=None, res_m=GSD)
    assert res["step"] == pytest.approx(1.0)
    assert [u["fp"] for u in res["used"]] == ["a", "b"]           # the most vertical first
    assert res["coverage"] > 0.99 and 0.5 < res["best_single"] < 0.75
    assert res["used"][1]["shift_m"] == pytest.approx(math.hypot(*shift) * GSD, abs=0.3 * GSD)
    x0, y0 = res["xy"]
    ref = T[int(y0):int(y0) + res["rgba"].shape[0], int(x0):int(x0) + res["rgba"].shape[1]]
    right = np.zeros(res["rgba"].shape[:2], bool)
    right[60:-60, int(440 - x0):int(490 - x0)] = True                 # seen by b only
    err = np.abs(res["rgba"][..., :3][right].astype(float) - ref[right].astype(float)).mean()
    assert err < 6.0, err                                             # moved back and colour matched
    plain = DG.stitch_crown(og, P, frames, dsm=None, res_m=GSD, refine=False, match_colours=False)
    err0 = np.abs(plain["rgba"][..., :3][right].astype(float) - ref[right].astype(float)).mean()
    assert err0 > 2 * err


def _stitch_texture_scene(monkeypatch, where):
    """A canopy texture over the crown's window; overlay_on is faked: frame
    `fp` shows the texture moved by where[fp][0] (px) where where[fp][1](X) is
    true."""
    rng = np.random.default_rng(5)
    T = cv2.GaussianBlur(rng.uniform(0, 255, (1400, 1400, 3)).astype(np.float32), (0, 0), 3)
    T = cv2.normalize(T, None, 20, 235, cv2.NORM_MINMAX).astype(np.uint8)

    def fake(ortho_geo, fp, dsm, cfg=None, step=None, window=None, cancel=None, **k):
        x0, y0 = math.floor(window[0] / step) * step, math.floor(window[1] / step) * step
        w, h = int(math.ceil((window[2] - x0) / step)), int(math.ceil((window[3] - y0) / step))
        yy, xx = np.mgrid[0:h, 0:w]
        X, Y = x0 + xx * step, y0 + yy * step
        sh, seen = where[fp]
        img = cv2.remap(T, (X + sh[0]).astype(np.float32), (Y + sh[1]).astype(np.float32), cv2.INTER_LINEAR)
        a = np.where(seen(X), 255, 0).astype(np.uint8)
        return np.dstack((img, a)), (float(x0), float(y0)), float(step)
    monkeypatch.setattr(DG, "overlay_on", fake)
    return T


def test_a_frame_placed_only_by_its_crown_match_is_stitched_only_where_the_others_confirm_it(dsm_scene,
                                                                                             monkeypatch):
    """A frame that did not align, placed by a crown matched in it: laid when
    the aligned frame laid before it shows the same canopy where they overlap
    (even 3 px off: StackReg moves it back), left out when its match put
    another place of the canopy there (BCI tree2, 2026-12-01: blocks of a
    neighbour's crown in the stitch) -- or when it overlaps too little of the
    others to be checked."""
    og = CF.frame_for(dsm_scene.ortho, ax={})
    P = np.array([[400, 400], [600, 400], [600, 560], [400, 560]], np.float64)
    _stitch_texture_scene(monkeypatch, {
        "aligned": ((0.0, 0.0), lambda X: X < 540),
        "right": ((3.0, -2.0), lambda X: X > 440),           # the same canopy, 3 px off
        "wrong": ((260.0, 190.0), lambda X: X > 440),        # its match is a neighbour
        "apart": ((0.0, 0.0), lambda X: X > 530)})           # sees little of what is laid
    kw = dict(dsm=None, res_m=GSD, order="given")
    good = DG.stitch_crown(og, P, [{"fp": "right", "cfg": {}, "placed_by": "crown"},
                                   {"fp": "aligned", "cfg": {}, "placed_by": "alignment"}], **kw)
    assert [u["fp"] for u in good["used"]] == ["aligned", "right"]   # the aligned frame first
    assert good["used"][1]["placed_by"] == "crown" and good["used"][1]["ncc"] > DG.STITCH_CHECK_NCC + 0.2
    assert good["coverage"] > 0.99
    bad = DG.stitch_crown(og, P, [{"fp": "aligned", "cfg": {}, "placed_by": "alignment"},
                                  {"fp": "wrong", "cfg": {}, "placed_by": "crown"}], **kw)
    assert [u["fp"] for u in bad["used"]] == ["aligned"] and bad["coverage"] < 0.8
    assert bad["skipped"][0][0] == "wrong" and "crown match" in bad["skipped"][0][1], bad["skipped"]
    far = DG.stitch_crown(og, P, [{"fp": "aligned", "cfg": {}, "placed_by": "alignment"},
                                  {"fp": "apart", "cfg": {}, "placed_by": "crown"}], **kw)
    assert [u["fp"] for u in far["used"]] == ["aligned"] and "too little" in far["skipped"][0][1]
    # an aligned frame is not checked: laid as before, its texture correlation reported
    trusted = DG.stitch_crown(og, P, [{"fp": "aligned", "cfg": {}, "placed_by": "alignment"},
                                      {"fp": "wrong", "cfg": {}, "placed_by": "alignment"}], **kw)
    assert [u["fp"] for u in trusted["used"]] == ["aligned", "wrong"]
    assert abs(trusted["used"][1]["ncc"]) < 0.3


def test_a_crown_no_frame_aligned_for_is_still_stitched_from_its_matches(dsm_scene, monkeypatch):
    """No frame aligned: the best-ranked match is laid first, and the next one
    is checked against it."""
    og = CF.frame_for(dsm_scene.ortho, ax={})
    P = np.array([[400, 400], [600, 400], [600, 560], [400, 560]], np.float64)
    _stitch_texture_scene(monkeypatch, {
        "first": ((0.0, 0.0), lambda X: X < 540),
        "second": ((2.0, 1.0), lambda X: X > 440),
        "wrong": ((260.0, 190.0), lambda X: X > 440)})
    res = DG.stitch_crown(og, P, [{"fp": "first", "cfg": {}, "placed_by": "crown"},
                                  {"fp": "wrong", "cfg": {}, "placed_by": "crown"},
                                  {"fp": "second", "cfg": {}, "placed_by": "crown"}],
                          dsm=None, res_m=GSD, order="given")
    assert [u["fp"] for u in res["used"]] == ["first", "second"] and res["coverage"] > 0.99
    assert [fp for fp, _w in res["skipped"]] == ["wrong"]


def test_placing_frames_for_a_stitch_says_how_each_is_placed(monkeypatch):
    """An aligned frame is placed by its alignment, refined by its matched
    crown ("alignment"); a frame that did not align is placed by its match
    alone ("crown"); a crown the user moved places its frame ("user"); a frame
    with neither is left out."""
    al = {"a_near": (10.0, 5.0), "a_far": (-12.0, 3.0), "user": (4.0, 4.0)}

    def shift_cfg(cfg, fp, ortho_fp):
        cfg = dict(cfg)
        if fp in al:
            k = os.path.normcase(os.path.abspath(fp))
            cfg["camera_shift"] = dict(cfg.get("camera_shift") or {}, **{k: al[fp]})
            if fp == "user":
                return cfg, "frame aligned on the mosaic (+4.0 m E, +4.0 m N; placed by the crown you moved)"
            return cfg, f"frame aligned on the mosaic ({al[fp][0]:+.1f} m E, {al[fp][1]:+.1f} m N; two methods 0.4 m apart, score 0.25)"
        return cfg, "frame not aligned on the mosaic (StackReg and the exhaustive search disagree by 40.0 m)"
    by_match = {"a_near": (11.5, 6.0), "a_far": (-12.0, 9.5), "user": (9.0, 4.0), "only": (20.0, -7.0)}
    monkeypatch.setattr(DG, "frame_shift_cfg", shift_cfg)
    monkeypatch.setattr(DG, "crown_camera_shift", lambda fp, *a: by_match.get(fp))
    frames = [{"fp": n, "tg": None, "pts": None, "matched": n != "gps", "moved": n == "user"}
              for n in ("a_near", "a_far", "user", "only", "gps")]
    placed, left = DG.place_frames(frames, "ortho.tif", None, None, None, "dsm.tif", {})
    got = {p["fp"]: (p["placed_by"], p["cfg"]["camera_shift"][os.path.normcase(os.path.abspath(p["fp"]))])
           for p in placed}
    assert got["a_near"] == ("alignment", (11.5, 6.0))             # the match refines it
    assert got["a_far"] == ("alignment", (-12.0, 9.5))
    assert got["user"] == ("user", (9.0, 4.0))
    assert got["only"] == ("crown", (20.0, -7.0))
    assert [fp for fp, _w in left] == ["gps"]


def test_a_stitched_crown_is_written_on_the_mosaics_grid(dsm_scene, tmp_path):
    """The real frame over the DSM: its crown at 2 cm is written as a GeoTIFF
    whose pixels sit where the orthomosaic says the crown is."""
    og = CF.frame_for(dsm_scene.ortho, ax={})
    dsm = DG.open_dsm(dsm_scene.dsm)
    res = DG.stitch_crown(og, dsm_scene.P, [{"fp": dsm_scene.frame, "cfg": {}, "view_deg": 5.0}], dsm,
                          res_m=2.0 * GSD)
    assert res["step"] == pytest.approx(2.0) and res["coverage"] > 0.98
    out = DG.write_stitched(dsm_scene.ortho, og, res, str(tmp_path / "crown_stitched.tif"))
    g = CF.frame_for(out, ax={})
    assert g is not None and g.kind == "geotiff"
    c = dsm_scene.P.mean(axis=0)
    w_ortho = og.px_to_world([c])
    w_out = g.px_to_world([(c - res["xy"]) / res["step"]])
    assert np.abs(w_ortho - w_out).max() < 1e-6
    import tifffile
    a = tifffile.imread(out)
    assert a.shape[2] == 4 and a.shape[:2] == res["rgba"].shape[:2]


def test_the_dialog_stitches_a_crown_and_shows_it(dsm_project, dsm_scene, qapp, tmp_path):
    """Stitch (the table's menu): the crown found in the raw frame is stitched
    into <crown>_stitched.tif in the export folder and shown in the preview.
    The option after Find leaves a crown one frame holds whole alone."""
    from .test_canopy_finder import _pump, _run
    pt, ortho, frame = dsm_project
    pt.polygon_manager.find_canopy_for_group("crown")
    dlg = pt._canopy_finder_dialog
    assert dlg.cb_stitch.isChecked()                          # on by default
    dlg.cb_browser.setChecked(False)
    dlg.cb_review.setChecked(False)
    dlg.cb_stitch.setChecked(True)
    dlg.ex_dir.setText(str(tmp_path / "exports"))
    dlg.dsm_path.setText(dsm_scene.dsm)
    dlg._save_dsm_settings()
    _run(qapp, dlg)
    assert dlg.stitch_worker is None                          # whole in its frame: nothing to stitch
    jobs, _notes = dlg._stitch_jobs(force=True)
    assert len(jobs) == 1 and jobs[0]["frames"][0]["matched"]
    assert dlg.stitch_crowns(groups=["crown"], force=True)
    _pump(qapp, 60, lambda: not dlg.stitch_worker.isRunning())
    _pump(qapp, 0.3)
    out = os.path.join(str(tmp_path / "exports"), "crown_stitched.tif")
    assert os.path.isfile(out) and dlg._stitched["crown"]["coverage"] > 0.95
    assert "stitched from 1 frame" in dlg.progress.format()
    # the orthomosaic is open here: laid over its viewer at the stitch's own
    # pixel, with a tick of its own
    from PyQt5 import QtWidgets as _QW
    from ..canopy_finder_dialog import live_viewer_for
    items = [(v, it) for v, it in dlg._live_overlays() if it.data(0) == out]
    assert items and all(v is live_viewer_for(pt, ortho) for v, _it in items)
    pm_item = next(it for _v, it in items if isinstance(it, _QW.QGraphicsPixmapItem))
    import tifffile
    a = tifffile.imread(out)
    assert pm_item.pixmap().width() == a.shape[1]
    v = items[0][0]
    assert out in v._cf_overlay_box.frame_cbs
    v._cf_overlay_box.frame_cbs[out].setChecked(False)
    assert not pm_item.isVisible()
    # its pixels sit where the mosaic is: the crown's centre on the viewer
    c = dsm_scene.P.mean(axis=0)
    res = dlg._stitched["crown"]
    pix = v._image
    kx = pix.pixmap().width() / float(CF.frame_for(ortho, ax={}).raw_w)
    want = pix.sceneTransform().map(__import__("PyQt5").QtCore.QPointF(c[0] * kx, c[1] * kx))
    g = CF.frame_for(out, ax={})
    cs = g.world_to_px(CF.frame_for(ortho, ax={}).px_to_world([c]))[0]
    got = pm_item.sceneTransform().map(__import__("PyQt5").QtCore.QPointF(cs[0], cs[1]))
    assert abs(got.x() - want.x()) < 1.0 and abs(got.y() - want.y()) < 1.0
    assert res["frames"] == 1
    dlg.clear_overlays()


def test_a_fine_overlay_computes_its_geometry_coarser_and_matches_the_full_computation(dsm_scene):
    """Finer than the orthomosaic (a crown at the frame's own pixel), the
    camera geometry runs on the orthomosaic's grid and only the resampling at
    the fine pixel: the same picture as the geometry at every fine pixel."""
    og = CF.frame_for(dsm_scene.ortho, ax={})
    dsm = DG.open_dsm(dsm_scene.dsm)
    P = dsm_scene.P
    win = (P[:, 0].min() - 20, P[:, 1].min() - 20, P[:, 0].max() + 20, P[:, 1].max() + 20)
    fast, xy, step = DG.overlay_on(og, dsm_scene.frame, dsm, step=0.25, window=win)
    full, xy2, _s = DG.overlay_on(og, dsm_scene.frame, dsm, step=0.25, window=win, geom_px=None)
    assert xy == xy2 and fast.shape == full.shape and step == 0.25
    va, vb = fast[..., 3] > 0, full[..., 3] > 0
    assert (va == vb).mean() > 0.97
    both = va & vb
    d = np.abs(fast[..., :3][both].astype(float) - full[..., :3][both].astype(float))
    assert np.median(d) <= 2.0 and d.mean() < 4.0


def test_a_stitch_is_at_the_frames_own_pixel_by_default(dsm_scene):
    og = CF.frame_for(dsm_scene.ortho, ax={})
    dsm = DG.open_dsm(dsm_scene.dsm)
    res = DG.stitch_crown(og, dsm_scene.P, [{"fp": dsm_scene.frame, "cfg": {}, "view_deg": 5.0}], dsm)
    native = (AGL - (Z_TOP - Z_GROUND)) / F_PX
    assert res["native_m"] == pytest.approx(native, rel=0.03)
    assert res["res_m"] == pytest.approx(res["native_m"], rel=0.01) and res["coverage"] > 0.98


def test_an_exported_overlay_keeps_each_crown_at_the_frames_own_pixel(dsm_project, dsm_scene, qapp, tmp_path,
                                                                       monkeypatch):
    """Not open here, a frame laid over the mosaic is written as GeoTIFFs: the
    whole frame at the orthomosaic's pixel, each crown at the frame's own."""
    from .. import canopy_finder_dialog as D
    pt, ortho, frame = dsm_project
    pt.polygon_manager.find_canopy_for_group("crown")
    dlg = pt._canopy_finder_dialog
    dlg.ex_dir.setText(str(tmp_path / "ex"))
    monkeypatch.setattr(D, "live_viewer_for", lambda *a, **k: None)
    geo = CF.frame_for(ortho, ax={})
    big = np.full((40, 50, 4), 200, np.uint8)
    fine = np.full((160, 120, 4), 90, np.uint8)
    dlg._on_overlay({"ortho": ortho, "frame": frame, "geo": geo, "rgba": big, "xy": (0.0, 0.0), "step": 2.0,
                     "base": None, "detail": [(fine, (10.0, 20.0), 0.25)], "detail_labels": ["crown"]})
    folder = os.path.join(str(tmp_path / "ex"), "overlays")
    names = sorted(os.listdir(folder))
    nat = [n for n in names if n.endswith("_crown_native.tif")]
    assert len(names) == 2 and len(nat) == 1
    g = CF.frame_for(os.path.join(folder, nat[0]), ax={})
    assert abs(g.transform[1]) == pytest.approx(abs(geo.transform[1]) * 0.25)
    w = g.px_to_world([[0, 0]])[0]
    assert np.allclose(w, geo.px_to_world([[10.0, 20.0]])[0])
    for p_ in dlg._live_previews():
        p_.close()


def _flight_reset():
    DG._FC_CACHE.clear()
    with DG._OV_LOCK:
        DG._OV_STASH.clear()
        DG._OV_SIZE[0] = 0
    DG._FLIGHT_POS.clear()
    DG._FLIGHT_SEEN.clear()
    DG._FLIGHT_IDX.clear()


def _flight_of(dsm_scene, tmp_path, monkeypatch, frames, bad, wrong=None, sr=None):
    """Copies of the scene's frame with other GPS errors, as one flight: {name:
    path}. The ones named in `bad` will not align on the mosaic (their picture
    is made and kept all the same, as for a real failure). The ones in `wrong`
    ({name: (dE, dN, score)}) align, the engines agreeing, that far from their
    true place and with that score -- a second maximum on a mosaic of another
    year. The ones in `sr` ({name: (dE, dN)}, all in `bad`) keep StackReg's own
    answer that far from their true place, as _align_on keeps it when the two
    engines disagree."""
    import shutil
    from .. import canopy_finder_meta as M
    d = tmp_path / "flight"
    d.mkdir()
    m0 = dict(M.get_meta(dsm_scene.frame))
    out = {}
    for name, (err_e, err_n) in frames.items():
        fp = str(d / name)
        shutil.copyfile(dsm_scene.frame, fp)
        m = dict(m0)
        m["lat"] += err_n / 110540.0
        m["lon"] += err_e / (111320.0 * math.cos(math.radians(m["lat"])))
        M._put(fp, m)
        out[name] = fp
    real = DG.frame_correction

    def fc(fp, ortho, dsm_, cfg=None):
        res = real(fp, ortho, dsm_, cfg)
        name = os.path.basename(str(fp))
        if name in bad and "StackReg alone" not in str(res.get("source") or ""):
            true_ = dict(res)
            res = dict(res, ok=False, why="StackReg and the exhaustive search disagree by 58.5 m")
            if name in (sr or {}) and true_.get("ok"):
                res["sr"] = {"dE": true_["dE"] + sr[name][0], "dN": true_["dN"] + sr[name][1], "score": 0.12}
            with DG._FC_LOCK:
                DG._FC_CACHE[DG._fc_key(fp, ortho, dsm_, cfg or {})] = dict(res)
        elif name in (wrong or {}) and res.get("ok") and not res.get("moved_for_the_test"):
            e, n, score = wrong[name]
            res = dict(res, dE=res["dE"] + e, dN=res["dN"] + n, score=score, moved_for_the_test=True)
            with DG._FC_LOCK:
                DG._FC_CACHE[DG._fc_key(fp, ortho, dsm_, cfg or {})] = dict(res)
        return res
    monkeypatch.setattr(DG, "frame_correction", fc)
    _flight_reset()
    return out


FLIGHT = {"P0000001.jpg": (-1.5, 1.0), "P0000002.jpg": (3.0, -2.0), "P0000003.jpg": (2.0, 2.5),
          "P0000004.jpg": (-2.5, -1.0), "P0000005.jpg": (1.0, -3.0)}


def test_a_frame_that_will_not_align_on_the_mosaic_is_aligned_on_its_own_flight(dsm_scene, tmp_path, monkeypatch):
    """The canopy changed between the mosaic and the flight (tree28 at BCI:
    every frame holding it failed on the Nov 2024 mosaic): the frame is
    registered on the frames of the same flight around it that did align,
    laid on the mosaic by their own shifts, and its GPS error is found."""
    f = _flight_of(dsm_scene, tmp_path, monkeypatch, {k: FLIGHT[k] for k in list(FLIGHT)[:4]}, bad={"P0000002.jpg"})
    bad = f["P0000002.jpg"]
    dsm = DG.open_dsm(dsm_scene.dsm)
    try:
        assert set(DG.flight_neighbours(bad)) == {f["P0000001.jpg"], f["P0000003.jpg"], f["P0000004.jpg"]}
        # nothing known yet: its neighbours are read (the only frames read), then it aligns on them
        fl = DG.flight_correction(bad, dsm_scene.ortho, dsm, {})
        assert fl["ok"], (fl["why"], fl["anchors"])
        assert fl["dE"] == pytest.approx(-3.0, abs=0.35) and fl["dN"] == pytest.approx(2.0, abs=0.35)
        assert sorted(fl["anchors"]) == ["P0000001.jpg", "P0000003.jpg", "P0000004.jpg"] and fl["cover"] > 0.9
        cfg2, note = DG.frame_shift_cfg({"dsm": dsm_scene.dsm, "frame_align": True, "frame_align_flight": True},
                                        bad, dsm_scene.ortho)
        (shift,) = cfg2["camera_shift"].values()
        assert shift == pytest.approx((-3.0, 2.0), abs=0.35)
        assert note.startswith("frame aligned on the mosaic") and "on 3 frames of the same flight" in note
        # once known, that alignment places the frame wherever it is placed next (an
        # overlay, a stitch, another crown's search), asked for or not
        cfg3, note3 = DG.frame_shift_cfg({"dsm": dsm_scene.dsm, "frame_align": True}, bad, dsm_scene.ortho)
        assert tuple(cfg3["camera_shift"].values()) == (shift,) and "on 3 frames of the same flight" in note3
        # not asked for and not known (the default: Find canopy asks only for a crown
        # with no aligned frame): nothing is measured, the frame stays not aligned
        with DG._FC_LOCK:
            del DG._FC_CACHE[DG._fl_key(bad, dsm_scene.ortho, dsm, {})]
        cfg4, note4 = DG.frame_shift_cfg({"dsm": dsm_scene.dsm, "frame_align": True}, bad, dsm_scene.ortho)
        assert "camera_shift" not in cfg4 and note4.startswith("frame not aligned")
        # a weak match is refused even when the engines agree, and so is a frame
        # the aligned ones hardly cover; what was refused is not tried again
        DG._FC_CACHE.clear()
        weak = {"frame_align_flight_min_score": 1.01}
        fl2 = DG.flight_correction(bad, dsm_scene.ortho, dsm, weak)
        assert not fl2["ok"] and "score only" in fl2["why"]
        assert DG.flight_correction(bad, dsm_scene.ortho, dsm, weak)["final"]
        DG._FC_CACHE.clear()
        fl3 = DG.flight_correction(bad, dsm_scene.ortho, dsm, {"frame_align_flight_min_cover": 1.01})
        assert not fl3["ok"] and "cover" in fl3["why"] and fl3["anchors"]
    finally:
        _flight_reset()


def test_the_flight_alignment_reads_no_frame_the_search_already_read(dsm_scene, tmp_path, monkeypatch):
    """What each search hands back about its frame (flight_keep: its alignment
    and its 0.5 m picture, plain data) is all the flight pass needs: taken in
    by another process (flight_remember), the failed frames align with no
    frame read, and a frame aligned on its flight anchors the next one."""
    import pickle
    f = _flight_of(dsm_scene, tmp_path, monkeypatch, FLIGHT, bad={"P0000002.jpg", "P0000005.jpg"})
    bad1, bad2 = f["P0000002.jpg"], f["P0000005.jpg"]
    cfg = {"dsm": dsm_scene.dsm, "frame_align": True}
    dsm = DG.open_dsm(dsm_scene.dsm)
    try:
        keeps = {}
        for fp in f.values():                                  # the searches, each in its own process
            DG.frame_shift_cfg(cfg, fp, dsm_scene.ortho)
            keeps[fp] = DG.flight_keep(cfg, fp, dsm_scene.ortho)
        assert keeps[bad1]["fc"]["ok"] is False and keeps[f["P0000001.jpg"]]["fc"]["ok"]
        assert all(k["overlay"] and len(k["overlay"][0]) < 300_000 for k in keeps.values())
        keeps = pickle.loads(pickle.dumps(keeps))              # handed to the dialog's process
        _flight_reset()                                        # which has measured nothing itself
        for fp, k in keeps.items():
            DG.flight_remember(cfg, fp, dsm_scene.ortho, k)
        kept = DG.stashed_overlay(bad1, dsm_scene.ortho, dsm, cfg)
        assert kept is not None and kept[0].shape[2] == 4

        def no_read(*a, **k):
            raise AssertionError("a frame was read again")
        monkeypatch.setattr(DG, "overlay_on", no_read)
        got = DG.flight_align_frames([bad1, bad2], dsm_scene.ortho, dsm, cfg)
        for fp, (e, n) in ((bad1, FLIGHT["P0000002.jpg"]), (bad2, FLIGHT["P0000005.jpg"])):
            assert got[fp]["ok"], got[fp]
            assert got[fp]["dE"] == pytest.approx(-e, abs=0.4) and got[fp]["dN"] == pytest.approx(-n, abs=0.4)
        # the second one had the first among its anchors
        assert any(os.path.basename(b) in got[a]["anchors"] for a, b in ((bad1, bad2), (bad2, bad1)))
        # with the frames aligned on the mosaic hidden, a frame aligned on its flight is anchor enough
        for name in ("P0000001.jpg", "P0000003.jpg", "P0000004.jpg"):
            with DG._FC_LOCK:
                DG._FC_CACHE[DG._fc_key(f[name], dsm_scene.ortho, dsm, cfg)] = {"ok": False, "why": "hidden"}
        with DG._FC_LOCK:
            del DG._FC_CACHE[DG._fl_key(bad2, dsm_scene.ortho, dsm, cfg)]
        again = DG.flight_align_frames([bad2], dsm_scene.ortho, dsm, cfg)[bad2]
        assert again["ok"] and again["anchors"] == ["P0000002.jpg"]
        assert again["dE"] == pytest.approx(-FLIGHT["P0000005.jpg"][0], abs=0.6)
    finally:
        _flight_reset()


def test_frame_pictures_are_kept_lossless_within_a_budget(monkeypatch):
    from types import SimpleNamespace
    dsm = SimpleNamespace(path="dsm.tif", offset=0.0)
    rng = np.random.default_rng(4)
    pics = [rng.integers(0, 255, (60, 50, 4), dtype=np.uint8) for _ in range(4)]
    _flight_reset()
    try:
        DG.stash_overlay("f0.jpg", "o.tif", dsm, {}, pics[0], (10.5, 20.25), 3.5)
        rgba, xy, step = DG.stashed_overlay("f0.jpg", "o.tif", dsm, {})
        assert np.array_equal(rgba, pics[0]) and xy == (10.5, 20.25) and step == 3.5
        assert DG.stashed_overlay("f0.jpg", "other.tif", dsm, {}) is None
        blob = DG.export_overlay("f0.jpg", "o.tif", dsm, {})
        DG.import_overlay("g0.jpg", "o.tif", dsm, {}, blob)
        assert np.array_equal(DG.stashed_overlay("g0.jpg", "o.tif", dsm, {})[0], pics[0])
        # the oldest go first once the budget is passed; one just used stays
        monkeypatch.setattr(DG, "FLIGHT_OVERLAY_BYTES", 3 * len(blob[0]) + 100)
        assert DG.stashed_overlay("f0.jpg", "o.tif", dsm, {}) is not None            # f0 used: newest
        for i in (1, 2):
            DG.stash_overlay("f%d.jpg" % i, "o.tif", dsm, {}, pics[i], (0.0, 0.0), 3.5)
        assert DG.stashed_overlay("g0.jpg", "o.tif", dsm, {}) is None
        assert DG.stashed_overlay("f0.jpg", "o.tif", dsm, {}) is not None
        assert DG._OV_SIZE[0] == sum(len(v[0]) for v in DG._OV_STASH.values()) <= DG.FLIGHT_OVERLAY_BYTES
    finally:
        _flight_reset()


def test_the_search_worker_aligns_a_crown_with_no_aligned_frame_on_its_flight(dsm_scene, tmp_path, monkeypatch, qapp):
    """Find canopy's own worker, end to end, on a flight of five frames two of
    which will not align on the mosaic. A crown searched in those two alone:
    they are held back, the flight pass reads frames of the flight never read
    (each once) to anchor them, and the crown is searched again in both with no
    frame read a second time. With the other three frames searched for another
    crown in the same run, the pass reads no frame at all."""
    from .. import canopy_finder_dialog as D
    f = _flight_of(dsm_scene, tmp_path, monkeypatch, FLIGHT, bad={"P0000002.jpg", "P0000005.jpg"})
    bad = [f["P0000002.jpg"], f["P0000005.jpg"]]
    good = [f[k] for k in ("P0000001.jpg", "P0000003.jpg", "P0000004.jpg")]
    made = []                                    # every frame picture made (a frame read for its alignment)
    real = DG.overlay_on

    def counting(ortho_geo, frame_fp, *a, **k):
        made.append(os.path.basename(str(frame_fp)))
        return real(ortho_geo, frame_fp, *a, **k)
    monkeypatch.setattr(DG, "overlay_on", counting)
    cfg = {"dsm": dsm_scene.dsm, "frame_align": True, "workers": 2, "processes": False}
    gsd_top = (AGL - (Z_TOP - Z_GROUND)) / F_PX
    truth = dsm_scene.truth_raw()

    def target(fp):
        return {"fp": fp, "ax": {}, "root": "flight", "project": None, "external": True}

    def run(jobs):
        w = D.CanopyFindWorker(dsm_scene.ortho, jobs, {}, cfg)
        out, msgs, at = [], [], []
        w.result.connect(lambda r, t: out.append((r, t)))
        w.failed.connect(lambda m: msgs.append("FAILED " + m))

        def on_progress(k, n, m):
            if m.startswith("aligning"):
                msgs.append(m)
                at.append(len(made))             # pictures made before the flight pass starts
        w.progress.connect(on_progress)
        w.run()
        qapp.processEvents()                     # results emitted from the search threads are queued
        return out, msgs, (at[0] if at else None)

    def checked(out, group):
        got = {os.path.basename(t["fp"]): r for r, t in out if t["group"] == group}
        assert sorted(got) == ["P0000002.jpg", "P0000005.jpg"]
        for name, r in got.items():
            note = str(r.extra.get("frame_align") or "")
            assert note.startswith("frame aligned on the mosaic") and "of the same flight" in note, note
            assert "flight_keep" not in r.extra
            # the copies show the scene from its true place: the crown is where the scene has it,
            # whatever GPS error the frame was given
            assert _err_m(r.raw_pts, truth, gsd_top) < 0.8, (name, _err_m(r.raw_pts, truth, gsd_top))
        return got
    try:
        # ---- the crown alone: its two frames are all the run has read
        out, msgs, at = run([{"group": "crown", "rec": dsm_scene.rec, "targets": [target(p) for p in bad]}])
        assert msgs == ["aligning 2 frame(s) on their own flight (1 crown(s) with no aligned frame)"], msgs
        assert sorted(made[:at]) == ["P0000002.jpg", "P0000005.jpg"]
        new = made[at:]
        assert 1 <= len(new) <= 3 and set(new) <= {os.path.basename(p) for p in good}, new
        assert len(made) == len(set(made))       # no frame read twice for its alignment
        assert len(out) == 2                     # each frame reported once: the search on its flight
        checked(out, "crown")
        # ---- the same crown with another one whose frames aligned: nothing to read
        _flight_reset()
        del made[:]
        out, msgs, at = run([{"group": "other", "rec": dsm_scene.rec, "targets": [target(p) for p in good]},
                             {"group": "crown", "rec": dsm_scene.rec, "targets": [target(p) for p in bad]}])
        assert len(msgs) == 1 and msgs[0].startswith("aligning 2 frame(s) on their own flight"), msgs
        assert sorted(made) == sorted(FLIGHT) and at == 5, (made, at)
        assert len(out) == 5
        got = checked(out, "crown")
        assert any("on 3 frames of the same flight" in str(r.extra["frame_align"]) for r in got.values())
        for r, t in out:
            if t["group"] == "other":
                note = str(r.extra.get("frame_align") or "")
                assert note.startswith("frame aligned on the mosaic") and "same flight" not in note
    finally:
        _flight_reset()


#: one frame of the flight aligned on the mosaic 17 m from its place, the engines
#: agreeing and with the best score of all -- its picture ends on top of the others'
WRONG = {"P0000003.jpg": (14.0, -9.0, 0.99)}


def test_an_alignment_on_the_mosaic_that_its_flight_contradicts_is_set_aside(dsm_scene, tmp_path, monkeypatch):
    """Two engines can agree on a wrong place on a mosaic of another year
    (P0194077 at BCI: 39 m off, tree46 put on another crown). The frames of
    the same flight around it, each placed by its own alignment, show where it
    is: its alignment on the mosaic is set aside and the flight's stands in
    its place, with no frame read for it. The frames that are right stay as
    they are -- even with the wrong one on top of their canvas, which first
    makes each of them look 17 m off as well."""
    f = _flight_of(dsm_scene, tmp_path, monkeypatch, FLIGHT, bad=set(), wrong=WRONG)
    dsm = DG.open_dsm(dsm_scene.dsm)
    made = []
    real = DG.overlay_on

    def counting(ortho_geo, frame_fp, *a, **k):
        made.append(os.path.basename(str(frame_fp)))
        return real(ortho_geo, frame_fp, *a, **k)
    monkeypatch.setattr(DG, "overlay_on", counting)

    def aligned():
        _flight_reset()
        del made[:]
        own = {n: DG.frame_correction(p, dsm_scene.ortho, dsm, {}) for n, p in f.items()}
        assert all(v["ok"] for v in own.values()) and sorted(made) == sorted(FLIGHT)
        del made[:]

    def states(got):
        return {os.path.basename(k): v["state"] for k, v in got.items()}
    wrong = f["P0000003.jpg"]
    e, n = FLIGHT["P0000003.jpg"]
    try:
        aligned()
        said = []
        got = DG.flight_check_frames(list(f.values()), dsm_scene.ortho, dsm, {}, workers=2, progress=said.append)
        assert made == []                              # on the pictures the alignments kept
        assert states(got) == {k: ("overruled" if k in WRONG else "confirmed") for k in FLIGHT}, got
        assert got[wrong]["apart_m"] == pytest.approx(math.hypot(14.0, 9.0), abs=1.0) and got[wrong]["anchors"] == 4
        assert len(said) == 1 and said[0].startswith("P0000003.jpg: 4 frames of its flight place it")
        # its own alignment no longer stands, and it is placed by its flight wherever it
        # is placed next (a search, an overlay, a stitch), asked for or not
        fc = DG.frame_correction(wrong, dsm_scene.ortho, dsm, {})
        assert not fc["ok"] and fc["overruled"] and "set aside" in fc["why"]
        cfg2, note = DG.frame_shift_cfg({"dsm": dsm_scene.dsm, "frame_align": True}, wrong, dsm_scene.ortho)
        (shift,) = cfg2["camera_shift"].values()
        assert shift == pytest.approx((-e, -n), abs=0.5)
        assert note.startswith("frame aligned on the mosaic") and "on 4 frames of the same flight" in note
        assert re.search(r"its own alignment on the mosaic, 1[67] m away, set aside\)$", note), note
        # a right frame keeps its own alignment
        cfg3, note3 = DG.frame_shift_cfg({"dsm": dsm_scene.dsm, "frame_align": True}, f["P0000001.jpg"],
                                         dsm_scene.ortho)
        assert note3.startswith("frame aligned on the mosaic") and "same flight" not in note3
        # asked again: remembered, nothing registered twice
        again = DG.flight_check_frames(list(f.values()), dsm_scene.ortho, dsm, {})
        assert states(again) == states(got) and made == []
        # the flight overrules only beyond frame_align_check_m
        aligned()
        far = DG.flight_check_frames(list(f.values()), dsm_scene.ortho, dsm, {"frame_align_check_m": 50.0})
        assert set(states(far).values()) == {"confirmed"}
        assert DG.frame_correction(wrong, dsm_scene.ortho, dsm, {})["ok"]
    finally:
        _flight_reset()


def test_two_frames_that_contradict_each_other_are_both_left_as_they_are(dsm_scene, tmp_path, monkeypatch):
    """One frame against one: nothing says which of the two is in the wrong
    place, so neither is evidence against the other and nothing is set aside."""
    two = {k: FLIGHT[k] for k in ("P0000001.jpg", "P0000003.jpg")}
    f = _flight_of(dsm_scene, tmp_path, monkeypatch, two, bad=set(), wrong=WRONG)
    dsm = DG.open_dsm(dsm_scene.dsm)
    try:
        for p in f.values():
            assert DG.frame_correction(p, dsm_scene.ortho, dsm, {})["ok"]
        got = DG.flight_check_frames(list(f.values()), dsm_scene.ortho, dsm, {})
        assert {v["state"] for v in got.values()} == {"unchecked"}, got
        for p in f.values():
            assert DG.frame_correction(p, dsm_scene.ortho, dsm, {})["ok"]
    finally:
        _flight_reset()


def test_the_search_worker_searches_a_crown_again_in_a_frame_its_flight_placed_elsewhere(dsm_scene, tmp_path,
                                                                                        monkeypatch, qapp):
    """Find canopy's own worker on a flight of five frames, one of them aligned
    on the mosaic 17 m from its place: its crown comes out on the wrong spot,
    the check that follows the searches sets that alignment aside, and the
    crown is searched again in that frame alone -- a result marked as
    replacing the first, now on the crown."""
    from .. import canopy_finder_dialog as D
    f = _flight_of(dsm_scene, tmp_path, monkeypatch, FLIGHT, bad=set(), wrong=WRONG)
    gsd_top = (AGL - (Z_TOP - Z_GROUND)) / F_PX
    truth = dsm_scene.truth_raw()
    jobs = [{"group": "crown", "rec": dsm_scene.rec,
             "targets": [{"fp": p, "ax": {}, "root": "flight", "project": None, "external": True}
                         for p in f.values()]}]

    def run(**more):
        _flight_reset()
        w = D.CanopyFindWorker(dsm_scene.ortho, jobs, {},
                               dict({"dsm": dsm_scene.dsm, "frame_align": True, "workers": 2, "processes": False},
                                    **more))
        out, msgs = [], []
        w.result.connect(lambda r, t: out.append((r, t)))
        w.failed.connect(lambda m: msgs.append("FAILED " + m))
        w.progress.connect(lambda k, n, m: msgs.append(m))
        w.run()
        qapp.processEvents()                     # results emitted from the search threads are queued
        return out, msgs
    try:
        out, msgs = run()
        first = {os.path.basename(t["fp"]): r for r, t in out if not t.get("replaces")}
        again = [(r, t) for r, t in out if t.get("replaces")]
        assert sorted(first) == sorted(FLIGHT) and len(again) == 1, msgs
        assert "checking 5 aligned frame(s) against their own flight" in msgs
        assert not any(m.startswith("aligning") for m in msgs)          # no crown without an aligned frame
        r2, t2 = again[0]
        assert os.path.basename(t2["fp"]) == "P0000003.jpg" and t2["group"] == "crown"
        note = str(r2.extra.get("frame_align") or "")
        assert note.startswith("frame aligned on the mosaic") and "of the same flight" in note and "set aside" in note
        assert _err_m(r2.raw_pts, truth, gsd_top) < 0.8, _err_m(r2.raw_pts, truth, gsd_top)
        r1 = first["P0000003.jpg"]
        assert "same flight" not in str(r1.extra.get("frame_align") or "")
        assert r1.raw_pts is None or _err_m(r1.raw_pts, truth, gsd_top) > 5.0     # the first one: on the wrong spot
        for name, r in first.items():
            if name != "P0000003.jpg":
                assert _err_m(r.raw_pts, truth, gsd_top) < 0.8, name
        # switched off: the results stay as the searches left them
        out, msgs = run(flight_check=False)
        assert len(out) == 5 and not any(t.get("replaces") for _r, t in out)
        assert not any(m.startswith("checking") for m in msgs)
    finally:
        _flight_reset()


SR = {"P0000002.jpg": (0.6, -0.4), "P0000004.jpg": (22.0, 9.0)}


def test_a_frame_whose_engines_disagree_is_aligned_by_stackreg_when_its_flight_agrees(dsm_scene, tmp_path,
                                                                                       monkeypatch):
    """Where the canopy changed between the mosaic and the flight, StackReg and
    the exhaustive search disagree and the frame did not align -- although
    StackReg is right about half the time (BCI run 2). StackReg's answer is
    kept, and the frame's own flight is the second opinion: P0000002, StackReg
    0.7 m from where its flight puts it, is aligned by StackReg; P0000004,
    StackReg 24 m off, stays unaligned. No frame is read for it."""
    f = _flight_of(dsm_scene, tmp_path, monkeypatch, FLIGHT, bad=set(SR), sr=SR)
    dsm = DG.open_dsm(dsm_scene.dsm)
    made = []
    real = DG.overlay_on

    def counting(ortho_geo, frame_fp, *a, **k):
        made.append(os.path.basename(str(frame_fp)))
        return real(ortho_geo, frame_fp, *a, **k)
    monkeypatch.setattr(DG, "overlay_on", counting)
    try:
        own = {n: DG.frame_correction(p, dsm_scene.ortho, dsm, {}) for n, p in f.items()}
        assert [n for n, v in own.items() if not v["ok"]] == sorted(SR)
        assert own["P0000002.jpg"]["sr"]["dE"] == pytest.approx(own["P0000002.jpg"]["dE"] + 0.6)
        del made[:]
        said = []
        got = DG.flight_confirm_frames([f[n] for n in SR] + [f["P0000001.jpg"]], dsm_scene.ortho, dsm, {},
                                       workers=2, progress=said.append)
        assert made == []                                       # the pictures the alignments kept
        st = {os.path.basename(k): v["state"] for k, v in got.items()}
        assert st == {"P0000002.jpg": "confirmed", "P0000004.jpg": "not confirmed", "P0000001.jpg": "unchecked"}, got
        assert got[f["P0000002.jpg"]]["apart_m"] < 1.5 and got[f["P0000004.jpg"]]["apart_m"] > 15.0
        assert said == ["checking StackReg on 2 frame(s) against their own flight"]
        fc = DG.frame_correction(f["P0000002.jpg"], dsm_scene.ortho, dsm, {})
        assert fc["ok"] and fc["dE"] == pytest.approx(own["P0000002.jpg"]["sr"]["dE"])
        assert "StackReg alone" in fc["source"]
        _c, note = DG.frame_shift_cfg({"dsm": dsm_scene.dsm, "frame_align": True}, f["P0000002.jpg"], dsm_scene.ortho)
        assert note.startswith("frame aligned on the mosaic") and "StackReg alone" in note
        assert not DG.frame_correction(f["P0000004.jpg"], dsm_scene.ortho, dsm, {})["ok"]
        # and not placed by its flight either: the flight was only a second opinion
        _c, note4 = DG.frame_shift_cfg({"dsm": dsm_scene.dsm, "frame_align": True}, f["P0000004.jpg"], dsm_scene.ortho)
        assert note4.startswith("frame not aligned"), note4
        # switched off: nothing is checked
        got = DG.flight_confirm_frames([f["P0000004.jpg"]], dsm_scene.ortho, dsm, {"frame_align_sr_flight": False})
        assert got[f["P0000004.jpg"]]["state"] == "unchecked"
    finally:
        _flight_reset()


def test_the_search_worker_aligns_a_frame_by_stackreg_its_flight_confirms(dsm_scene, tmp_path, monkeypatch, qapp):
    """Find canopy's own worker: a crown whose other frames aligned, and one
    frame where the two engines disagreed. That frame is held back, StackReg's
    answer is confirmed by its flight, and the crown is searched in it again:
    it comes out aligned and on the crown. Switched off, it stays unaligned."""
    from .. import canopy_finder_dialog as D
    sr = {"P0000002.jpg": (0.5, -0.3)}
    f = _flight_of(dsm_scene, tmp_path, monkeypatch, FLIGHT, bad=set(sr), sr=sr)
    gsd_top = (AGL - (Z_TOP - Z_GROUND)) / F_PX
    truth = dsm_scene.truth_raw()
    jobs = [{"group": "crown", "rec": dsm_scene.rec,
             "targets": [{"fp": p, "ax": {}, "root": "flight", "project": None, "external": True}
                         for p in f.values()]}]

    def run(**more):
        _flight_reset()
        w = D.CanopyFindWorker(dsm_scene.ortho, jobs, {},
                               dict({"dsm": dsm_scene.dsm, "frame_align": True, "workers": 2, "processes": False},
                                    **more))
        out, msgs = [], []
        w.result.connect(lambda r, t: out.append((r, t)))
        w.failed.connect(lambda m: msgs.append("FAILED " + m))
        w.progress.connect(lambda k, n, m: msgs.append(m))
        w.run()
        qapp.processEvents()
        return {os.path.basename(t["fp"]): r for r, t in out}, out, msgs
    try:
        by, out, msgs = run()
        assert sorted(by) == sorted(FLIGHT) and len(out) == 5, msgs
        assert any(m.startswith("checking StackReg on 1 unaligned frame(s)") for m in msgs), msgs
        assert not any(m.startswith("aligning") for m in msgs)            # the crown has aligned frames
        r = by["P0000002.jpg"]
        note = str(r.extra.get("frame_align") or "")
        assert note.startswith("frame aligned on the mosaic") and "StackReg alone" in note, note
        assert _err_m(r.raw_pts, truth, gsd_top) < 0.8, _err_m(r.raw_pts, truth, gsd_top)
        by, out, msgs = run(frame_align_sr_flight=False)
        assert len(out) == 5 and str(by["P0000002.jpg"].extra.get("frame_align") or "").startswith("frame not aligned")
        assert not any(m.startswith("checking StackReg") for m in msgs)
    finally:
        _flight_reset()


def test_a_result_that_replaces_another_takes_its_row(dsm_project, dsm_scene, qapp):
    """The worker reports a frame a second time when its flight placed it
    elsewhere (target "replaces"): the dialog keeps one row for that crown and
    image, holding the new result."""
    import dataclasses
    from .test_canopy_finder import _run
    pt, ortho, frame = dsm_project
    pt.polygon_manager.find_canopy_for_group("crown")
    dlg = pt._canopy_finder_dialog
    dlg.cb_browser.setChecked(False)
    dlg.cb_review.setChecked(False)
    dlg.dsm_path.setText(dsm_scene.dsm)
    dlg._save_dsm_settings()
    _run(qapp, dlg)
    (r, t, _s), = dlg.results
    assert dlg.table.rowCount() == 1
    r2 = dataclasses.replace(r, score=0.123, extra=dict(r.extra, frame_align=(
        "frame aligned on the mosaic (+1.0 m E, +2.0 m N; two methods 0.4 m apart, score 0.20, on 4 frames of the "
        "same flight; its own alignment on the mosaic, 17 m away, set aside)")))
    dlg._on_result(r2, dict(t, replaces=True))
    assert len(dlg.results) == 1 and dlg.table.rowCount() == 1
    assert dlg.results[0][0] is r2 and "replaces" not in dlg.results[0][1]
    assert dlg.table.item(0, 4).text() == "0.123"
    # nothing to replace (another image, outside the project: nothing is saved): it is
    # a result like any other
    dlg._on_result(r2, dict(t, fp=str(frame) + ".other", external=True, replaces=True))
    assert len(dlg.results) == 2 and dlg.table.rowCount() == 2
    assert dlg.results[1][2] == "external" and "replaces" not in dlg.results[1][1]


# ---------------------------------------------------------------- FLIR Duo Pro R
_FLIR_XMP = (b'<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>\n'
             b'<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"\n'
             b'xmlns:Camera="http://pix4d.com/camera/1.0/"\nxmlns:FLIR="http://ns.flir.com/xmp/1.0/">\n'
             b'<rdf:Description rdf:about="">\n<Camera:Yaw>17949/100</Camera:Yaw>\n'
             b'<Camera:Pitch>-8411/100</Camera:Pitch>\n<Camera:Roll>-1768/100</Camera:Roll>\n')


def test_a_flir_frame_leans_from_nadir_towards_its_yaw(tmp_path):
    """FLIR Duo Pro R frames carry the Pix4D Camera: tags with -90 = nadir (not
    the Phase One iXM's 0): no "tilted -84° from nadir", the heading stays the
    flat model's, and the optical axis leans 90 + Pitch towards Camera:Yaw."""
    p = tmp_path / "20230215_092738_128_8b.JPG"
    p.write_bytes(b"\xff\xd8\xff\xe1" + b"\0" * 64 + _FLIR_XMP + b"\xff\xd9")
    tilt, roll, yaw, src = DG.camera_attitude(str(p), {})
    assert (tilt, roll, yaw, src) == (0.0, 0.0, None, "")
    lean, az = DG.flir_lean(str(p))
    assert abs(lean - 5.89) < 1e-9 and abs(az - 179.49) < 1e-9
    # a Phase One frame (no FLIR namespace) keeps its reading
    q = tmp_path / "P0001.IIQ.jpg"
    q.write_bytes(_FLIR_XMP.replace(b'xmlns:FLIR="http://ns.flir.com/xmp/1.0/"', b""))
    assert DG.camera_attitude(str(q), {})[3] == "Phase One IMU" and DG.flir_lean(str(q)) is None


@pytest.mark.parametrize("lean,az,yaw", [(6, 0, 0), (6, 90, 0), (6, 200, 30), (20, 315, 100), (0.5, 10, 350)])
def test_a_lean_becomes_the_tilt_and_roll_of_rotation(lean, az, yaw):
    t, r = DG.lean_to_tilt_roll(lean, az, yaw)
    z = DG.rotation(yaw, t, r)[2]                    # the optical axis, east / north / up
    assert abs(math.degrees(math.acos(-z[2])) - lean) < 1e-9
    assert abs((math.degrees(math.atan2(z[0], z[1])) - az + 180.0) % 360.0 - 180.0) < 1e-6


def test_a_source_whose_third_band_copies_the_second_registers_on_green():
    a = np.zeros((6, 6, 4), np.uint16)
    a[..., 0] = 7
    a[..., 1] = np.arange(36).reshape(6, 6)
    a[..., 2] = a[..., 1]
    assert CF.copies_green(a) and CF.copies_green(a[..., :3], np.ones((6, 6), bool))
    assert not CF.copies_green(a[..., :2])
    b = a.copy()
    b[0, 0, 2] += 1
    assert not CF.copies_green(b)
    assert CF.copies_green(b, ~np.eye(6, dtype=bool))         # only valid pixels count
    src = CF.SourceContext(fp="o.tif", group="g", geo=None, raw_pts=None, bbox=None, crop_u8=None,
                           crop_valid=None, cmask=None, bands=[0, 1, 2], gsd=(0.1, 0.1), reg_band=2)
    assert CF._source_reg_cfg(src, {})["reg_band"] == 2
    assert CF._source_reg_cfg(src, {"reg_band": 1})["reg_band"] == 1      # the user's choice stays


def test_a_flight_without_a_sensor_size_pools_its_focal_length(monkeypatch):
    """The focal length of a camera with no usable sensor size is the median over
    its flight of (GPS altitude - DSM) / measured ground size, not each frame's
    own (one DSM point, +-3 frames of lagging GPS)."""
    from .. import canopy_finder_meta as M
    frames = [f"F:/fl/{i:03d}_8b.JPG" for i in range(12)]
    gsd = {f: 0.02 * (1.0 + 0.1 * ((i % 3) - 1)) for i, f in enumerate(frames)}   # +-10 % noise
    monkeypatch.setattr(M, "collection_members", lambda p: list(frames))
    monkeypatch.setattr(M, "collection_key", lambda p: "fl|test")
    monkeypatch.setattr(M, "get_calibration",
                        lambda k: next(({"gsd_m": g} for f, g in gsd.items() if k.endswith(os.path.normcase(
                            os.path.abspath(f)))), None))
    monkeypatch.setattr(M, "get_meta", lambda p, full=True: {"lat": 9.0, "lon": -79.0, "alt_abs": 180.0})

    class _Dsm:
        path, offset = "dsm.tif", 0.0

        def range_around(self, lat, lon, r):
            return 75.0, 100.0, 125.0
    DG._FF_CACHE.clear()
    f, n = DG.flight_focal(frames[0], _Dsm(), 0.0)
    assert n == 12 and abs(f - 80.0 / 0.02) < 1e-6
    DG._FF_CACHE.clear()
    monkeypatch.setattr(M, "collection_members", lambda p: list(frames[:DG.FLIGHT_FOCAL_MIN_FRAMES - 1]))
    assert DG.flight_focal(frames[0], _Dsm(), 0.0) is None
    DG._FF_CACHE.clear()
