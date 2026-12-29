"""
Raw frames in the Annotator (canopie/raw_frames.py): the frames of a folder
nearest the crown on screen, matched through the DSM and laid over its
orthomosaic; placements kept in the project and reused; the next crowns
prepared ahead; every crown pre-processed; the crown exported.

The scene is test_dsm_geometry's: an orthomosaic with a crown on a canopy
plateau, its DSM and one raw frame over it -- here in a folder of its own,
outside the project, as a Phase One flight is.
"""
import json
import os
import shutil

import numpy as np
import pytest

from .. import canopy_finder as CF
from .. import raw_frames as RF
from .test_canopy_finder import _pump
from .test_dsm_geometry import _private_exif_cache, dsm_project, dsm_scene  # noqa: F401 (fixtures)

pytestmark = [pytest.mark.polygons]


@pytest.fixture(autouse=True)
def _no_dsm_hint_left_behind():
    """CF.set_dsm_hint is process-wide (raw frames take their height from the
    DSM): reset it so a later test's frame with no height stays unlocated."""
    yield
    CF._DSM_HINT = None


@pytest.fixture
def raw_setup(dsm_project, dsm_scene, tmp_path, qapp):
    """The project + a 'Phase One' folder holding the frame, a second crown
    on the plateau, the Annotator open with raw frames set up."""
    from .. import canopy_finder_meta as M
    pt, ortho, frame = dsm_project
    folder = tmp_path / "phase_one"
    folder.mkdir()
    ext = str(folder / "P0000001.jpg")
    shutil.copyfile(dsm_scene.frame, ext)
    M._put(ext, dict(M.get_meta(dsm_scene.frame)))
    key = next(iter(pt.all_polygons["crown"]))
    rec2 = dict(pt.all_polygons["crown"][key])
    rec2["points"] = (np.asarray(dsm_scene.P) + (60.0, 0.0)).tolist()
    rec2["name"] = "crown2"
    pt.all_polygons["crown2"] = {key: rec2}
    annot = pt.show_annotator()
    rf = annot._raw()
    rf.set_settings(dict(rf.settings, folder=str(folder), dsm=dsm_scene.dsm, k=5, res_m=None, show_stitch=True,
                         show_frames=True, browser=False, prefetch=False, follow=True))
    yield pt, ortho, key, ext, annot, rf
    rf.shutdown()
    annot.close()


def _settled(qapp, rf, sec=90):
    """Until nothing of the raw frames is running any more."""
    def idle():
        e = rf.engine
        return (e is not None and not e.busy() and not rf.annot._raw_timer.isActive()
                and rf._ahead_on is None and not rf._queue)
    _pump(qapp, sec, idle)
    _pump(qapp, 0.5)


def test_placements_are_kept_per_crown_and_searched_again_when_the_setup_changes(tmp_path):
    st = RF.PlacementStore(str(tmp_path))
    s = dict(RF.DEFAULTS, folder=str(tmp_path), dsm=str(tmp_path / "d.tif"))
    fp_ = RF.fingerprint(s)
    assert st.get("t1", "a.tif", fp_) is None
    st.put("t1", "a.tif", fp_, [{"target_fp": "x.jpg", "raw_pts": [[0, 0], [1, 0], [1, 1]]}])
    again = RF.PlacementStore(str(tmp_path))
    assert again.get("t1", "a.tif", fp_)[0]["target_fp"] == "x.jpg"
    assert again.get("t1", "a.tif", RF.fingerprint(dict(s, k=3))) is None      # another k: search again
    st.put("t2", "a.tif", fp_, [])
    assert RF.PlacementStore(str(tmp_path)).get("t2", "a.tif", fp_) == []       # searched, no frame near


def test_the_annotator_lays_the_crowns_raw_frames_over_its_mosaic(raw_setup, qapp, monkeypatch):
    """Opening a crown searches its nearest frames in the folder, lays the
    crown stitched from them and each frame over the orthomosaic's viewer
    (a tick each), and keeps the placements; opening it again needs no search;
    a crown moved in the canopy browser is kept moved."""
    from PyQt5 import QtWidgets
    from .. import canopy_finder_dialog as D
    pt, ortho, key, ext, annot, rf = raw_setup
    annot.open_polygon("crown", key, navigate=False)
    _settled(qapp, rf)
    eng = rf.engine
    assert eng is not None and eng.annotator_mode and eng.quiet
    assert [r.target_fp for r, _t, _s in eng.results] == [ext]
    _pump(qapp, 60, lambda: eng.stitch_worker is not None and not eng.stitch_worker.isRunning()
          and not eng.overlay_worker.isRunning())
    _pump(qapp, 0.5)
    tags = {it.data(0) for _v, it in eng._live_overlays()}
    assert ext in tags                                                  # the frame
    assert any(str(t).endswith("crown_stitched.tif") for t in tags)    # the stitched crown
    v = next(vv for vv, _it in eng._live_overlays())
    assert v is D.live_viewer_for(pt, ortho) and len(v._cf_overlay_box.frame_cbs) == 2
    # nothing written: the stitch is shown, not saved (a full disk)
    assert not any(str(t).endswith(".tif") and os.path.isfile(t) for t in tags if t != ext)
    # the placements, in the project
    data = json.load(open(os.path.join(pt.project_folder, RF.PLACEMENTS_FILE), encoding="utf-8"))
    (entry,) = [e for e in data["crowns"].values() if e["group"] == "crown"]
    assert entry["frames"][0]["target_fp"] == ext and entry["frames"][0]["raw_pts"]

    # again: from the placements, no search
    started = []
    monkeypatch.setattr(D.CanopyFindWorker, "start", lambda self, *a: started.append(self))
    annot.open_polygon("crown", key, navigate=False)
    _settled(qapp, rf)
    assert not started and [r.target_fp for r, _t, _s in eng.results] == [ext]
    _pump(qapp, 60, lambda: eng.stitch_worker is not None and not eng.stitch_worker.isRunning())
    _pump(qapp, 0.5)
    assert any(str(it.data(0)).endswith("crown_stitched.tif") for _v, it in eng._live_overlays())

    # moved in the browser: kept moved
    r = eng.results[0][0]
    r.raw_pts = np.asarray(r.raw_pts, np.float64) + (40.0, 0.0)
    assert eng.crown_moved(0) is not None
    data = json.load(open(os.path.join(pt.project_folder, RF.PLACEMENTS_FILE), encoding="utf-8"))
    (entry,) = [e for e in data["crowns"].values() if e["group"] == "crown"]
    assert entry["frames"][0]["user_shift"] is not None
    assert np.allclose(entry["frames"][0]["raw_pts"], r.raw_pts)
    _settled(qapp, rf)


def test_the_next_crowns_are_prepared_and_all_can_be_pre_processed(raw_setup, qapp):
    pt, ortho, key, ext, annot, rf = raw_setup
    fp_ = rf._fp()
    rf.set_option("prefetch", True)
    annot.open_polygon("crown", key, navigate=False)
    _settled(qapp, rf, 120)
    assert rf.store.get("crown2", key, fp_), "the next crown was not prepared"
    # pre-process all: nothing left to do, then everything again after a new setup
    assert rf.preprocess_all() == 0
    rf.set_settings(dict(rf.settings, k=4, prefetch=False))
    assert rf.preprocess_all() == 2
    _settled(qapp, rf, 180)
    fp2 = rf._fp()
    assert rf.store.get("crown", key, fp2) and rf.store.get("crown2", key, fp2)
    assert rf._batch is None


def test_the_crown_is_exported_at_the_chosen_pixel(raw_setup, qapp, tmp_path):
    pt, ortho, key, ext, annot, rf = raw_setup
    rf.set_settings(dict(rf.settings, res_m=0.2, show_frames=False))
    annot.open_polygon("crown", key, navigate=False)
    _settled(qapp, rf)
    eng = rf.engine
    _pump(qapp, 60, lambda: eng.stitch_worker is not None and not eng.stitch_worker.isRunning())
    out = tmp_path / "export"
    assert rf.export_current(str(out))
    _pump(qapp, 60, lambda: not eng.stitch_worker.isRunning())
    _pump(qapp, 0.5)
    names = sorted(os.listdir(out))
    assert "crown_stitched.tif" in names and "crown_P0000001.tif" in names
    g = CF.frame_for(str(out / "crown_stitched.tif"), ax={})
    assert abs(g.transform[1]) == pytest.approx(0.2, rel=0.02)     # 20 cm asked (the mosaic: 15 cm)


def test_going_back_to_a_crown_shows_its_overlays_from_memory(raw_setup, qapp, monkeypatch):
    """The canopy browser opens only on the button; a crown seen before is
    laid over again from memory (no stitch, no frame orthorectified again),
    unless it was moved since."""
    from .. import canopy_finder_dialog as D
    pt, ortho, key, ext, annot, rf = raw_setup
    D.RENDER_CACHE.clear()
    annot.open_polygon("crown", key, navigate=False)
    _settled(qapp, rf)
    eng = rf.engine
    _pump(qapp, 60, lambda: eng.stitch_worker is not None and not eng.stitch_worker.isRunning()
          and not eng.overlay_worker.isRunning())
    _pump(qapp, 0.5)
    assert eng.browser is None or not eng.browser.isVisible()           # not opened by itself
    annot.raw_browser_btn.click()
    _pump(qapp, 1.0)
    assert eng.browser is not None and eng.browser.isVisible()
    assert len(D.RENDER_CACHE.items) == 2                                  # the stitch + the frame
    annot.open_polygon("crown2", key, navigate=False)
    _settled(qapp, rf)
    _pump(qapp, 60, lambda: not eng.stitch_worker.isRunning() and not eng.overlay_worker.isRunning())
    started = []
    monkeypatch.setattr(D.StitchWorker, "start", lambda self, *a: started.append(self))
    monkeypatch.setattr(D.OverlayWorker, "start", lambda self, *a: started.append(self))
    annot.open_polygon("crown", key, navigate=False)                      # back
    _settled(qapp, rf)
    _pump(qapp, 1.0)
    assert not started
    tags = {it.data(0) for _v, it in eng._live_overlays()}
    assert ext in tags and any(str(t).endswith("crown_stitched.tif") for t in tags)
    # moved: made again
    r = eng.results[0][0]
    r.raw_pts = np.asarray(r.raw_pts, np.float64) + (30.0, 0.0)
    eng.crown_moved(0)
    _pump(qapp, 2.0)
    assert started


def test_the_best_ranked_frame_is_laid_first(dsm_scene, monkeypatch):
    from .. import dsm_geometry as DG
    og = CF.frame_for(dsm_scene.ortho, ax={})
    seen = []

    def fake(ortho_geo, fp, dsm, cfg=None, step=None, window=None, cancel=None, **k):
        import math
        seen.append(fp)
        x0, y0 = math.floor(window[0] / step) * step, math.floor(window[1] / step) * step
        w, h = int(math.ceil((window[2] - x0) / step)), int(math.ceil((window[3] - y0) / step))
        a = np.full((h, w, 4), 255 if fp == "best" else 100, np.uint8)
        return a, (float(x0), float(y0)), float(step)
    monkeypatch.setattr(DG, "overlay_on", fake)
    frames = [{"fp": "best", "cfg": {}, "view_deg": 9.0}, {"fp": "vertical", "cfg": {}, "view_deg": 1.0}]
    res = DG.stitch_crown(og, dsm_scene.P, frames, dsm=None, res_m=0.15, order="given", refine=False,
                          match_colours=False)
    assert seen == ["best", "vertical"] and res["used"][0]["fp"] == "best"
    assert (res["rgba"][..., 0][res["rgba"][..., 3] > 0] == 255).all()   # the best on top everywhere
    seen.clear()
    DG.stitch_crown(og, dsm_scene.P, frames, dsm=None, res_m=0.15, refine=False, match_colours=False)
    assert seen == ["vertical", "best"]                                    # default: the most vertical


def test_a_loading_bar_follows_the_raw_frames_and_the_window_stays_narrow(raw_setup, qapp):
    pt, ortho, key, ext, annot, rf = raw_setup
    seen = []
    rf.activity.connect(lambda i, n, t: seen.append((i, n, t)))
    shown = []
    annot.open_polygon("crown", key, navigate=False)
    _pump(qapp, 90, lambda: (shown.append(annot.raw_bar.isVisible()) or False) or
          (rf.engine is not None and not rf.busy() and not annot._raw_timer.isActive() and bool(seen)))
    assert any(shown)
    texts = " | ".join(t for _i, _n, t in seen)
    assert "searching the frames" in texts and "over the crown" in texts      # search, then the stitch
    _pump(qapp, 60, lambda: not annot.raw_bar.isVisible())
    assert not annot.raw_bar.isVisible()                                      # hidden once done
    # the raw frames row keeps the window narrow enough to step aside from the crown
    assert annot.minimumSizeHint().width() < 900


def test_a_crown_prepared_ahead_opens_with_its_stitch_at_once(raw_setup, qapp, monkeypatch):
    from .. import canopy_finder_dialog as D
    pt, ortho, key, ext, annot, rf = raw_setup
    D.RENDER_CACHE.clear()
    rf.set_option("prefetch", True)
    annot.open_polygon("crown", key, navigate=False)
    _settled(qapp, rf, 120)
    _pump(qapp, 120, lambda: rf.ahead is not None and not rf.ahead.busy() and not rf.engine.busy())
    _pump(qapp, 0.5)
    # nothing of crown2 laid over while it was prepared
    assert not any("crown2" in str(it.data(0)) for _v, it in rf.engine._live_overlays() + rf.ahead._live_overlays())
    started = []
    monkeypatch.setattr(D.StitchWorker, "start", lambda self, *a: started.append(self))
    annot.open_polygon("crown2", key, navigate=False)
    _settled(qapp, rf)
    _pump(qapp, 1.0)
    assert not started, "crown2 was stitched again"
    assert any(str(it.data(0)).endswith("crown2_stitched.tif") for _v, it in rf.engine._live_overlays())


def test_a_frame_rejected_in_the_browser_leaves_the_overlays_and_comes_back(raw_setup, qapp):
    """Reject (canopy browser): the frame's overlay leaves, the stitch is made
    again without it (here none is left: it leaves too) and the placements
    keep the rejection; restored, both come back."""
    from .. import canopy_finder_dialog as D
    pt, ortho, key, ext, annot, rf = raw_setup
    D.RENDER_CACHE.clear()
    annot.open_polygon("crown", key, navigate=False)
    _settled(qapp, rf)
    eng = rf.engine
    _pump(qapp, 60, lambda: not eng.busy())
    _pump(qapp, 0.5)
    tags = lambda: {str(it.data(0)) for _v, it in eng._live_overlays()}
    assert ext in tags() and any(t.endswith("crown_stitched.tif") for t in tags())
    eng.open_browser()
    _pump(qapp, 1.0)
    e = next(x for x in eng.browser.entries if x.get("row") == 0)
    eng.browser._reject(e)
    _pump(qapp, 60, lambda: not eng.busy())
    _pump(qapp, 0.5)
    assert ext not in tags() and not any(t.endswith("crown_stitched.tif") for t in tags())
    stored = rf.store.get("crown", key, rf._fp())
    assert stored[0]["target"]["rejected"] is True
    eng.set_rejected(0, False)                                   # restored (the table)
    _pump(qapp, 60, lambda: not eng.busy() and ext in tags())
    _pump(qapp, 60, lambda: not eng.busy() and any(t.endswith("crown_stitched.tif") for t in tags()))
    assert ext in tags() and any(t.endswith("crown_stitched.tif") for t in tags())
    assert rf.store.get("crown", key, rf._fp())[0]["target"]["rejected"] is False


def test_the_overlay_opacity_is_set_in_set_up(raw_setup, qapp):
    from PyQt5 import QtWidgets
    pt, ortho, key, ext, annot, rf = raw_setup
    assert rf._opacity() == 100                                   # the mosaic hidden by default
    annot.open_polygon("crown", key, navigate=False)
    _settled(qapp, rf)
    _pump(qapp, 60, lambda: not rf.engine.busy())
    pix = [it for _v, it in rf.engine._live_overlays() if isinstance(it, QtWidgets.QGraphicsPixmapItem)]
    assert pix and all(abs(it.opacity() - 1.0) < 1e-6 for it in pix)
    rf.set_settings(dict(rf.settings, opacity=40))
    assert all(abs(it.opacity() - 0.4) < 1e-6 for it in pix)       # the overlays on screen follow
    dlg = RF.RawFramesSetupDialog(rf.settings)
    assert dlg.opacity.value() == 40 and dlg.result_settings()["opacity"] == 40


def test_a_crown_moved_on_its_mosaic_is_looked_for_again(raw_setup, qapp, monkeypatch):
    """The crown's polygon moved in the viewer (ProjectTab._mark_polygon_dirty):
    its frames are searched again and laid over anew; a property edit (same
    outline) does nothing."""
    from .. import canopy_finder_dialog as D
    pt, ortho, key, ext, annot, rf = raw_setup
    annot.open_polygon("crown", key, navigate=False)
    _settled(qapp, rf)
    _pump(qapp, 60, lambda: not rf.engine.busy())
    before = rf.store.data["crowns"][RF.PlacementStore.key("crown", key)]
    starts = []
    real = D.CanopyFindWorker.start
    monkeypatch.setattr(D.CanopyFindWorker, "start", lambda self, *a: (starts.append(self), real(self, *a)))
    pt._mark_polygon_dirty("crown", key)                              # a property: same outline
    _pump(qapp, 1.5)
    assert not starts
    rec = pt.all_polygons["crown"][key]
    rec["points"] = (np.asarray(rec["points"], np.float64) + (4.0, 0.0)).tolist()
    pt._mark_polygon_dirty("crown", key)                              # moved 4 px (0.6 m)
    _pump(qapp, 90, lambda: bool(starts) and not rf.engine.busy() and not rf._edit_timer.isActive())
    _pump(qapp, 60, lambda: not rf.engine.busy())
    assert starts, "not searched again"
    after = rf.store.data["crowns"][RF.PlacementStore.key("crown", key)]
    assert after["crown"] and after["crown"] != before.get("crown")
    assert rf.store.get("crown", key, rf._fp(), RF.crown_hash(pt.all_polygons, "crown", key))


# ════════════════════════════════════════════════════════════════════════
# The raw frames' flight as a date of Annotate crowns with Claude
# ════════════════════════════════════════════════════════════════════════
def test_annotate_crowns_takes_the_flight_as_a_date_and_writes_it_on_the_mosaic(raw_setup, own_settings, qapp, monkeypatch):
    """Its picture is the crown put together from the raw frames it was found in, its values are
    <property>@<date> on the crown's polygon on the orthomosaic. A crown not prepared yet is left out."""
    import cv2
    from PyQt5 import QtCore, QtWidgets
    from .. import crown_annotator as ca
    from .. import crown_annotator_dialog as CAD
    from .. import crown_outliner as co
    from .test_crown_annotator import Claude, _values
    pt, _ortho, key, _ext, annot, rf = raw_setup
    annot.open_polygon("crown", key, navigate=False)                    # its placements
    _settled(qapp, rf)
    _pump(qapp, 60, lambda: not rf.engine.busy())
    s = QtCore.QSettings(*own_settings)
    s.setValue(CAD.BACKEND_SETTING, "api"); s.setValue(CAD.KEY_SETTING, "not-a-key"); s.sync()
    claude, pictures, said = Claude(lambda d: {"status": "alive", "leaf_cover": 90 if d == "2026-02-10" else 60}), [], []

    def ask(client, text, images, opt, stopper):
        pictures.append((text, dict(images)))
        return claude(client, text, images, opt, stopper)
    monkeypatch.setattr(co, "_ask_api", ask)
    monkeypatch.setattr(ca, "make_backend", lambda *_a: object())
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a, **_k: (said.append(a[2]), QtWidgets.QMessageBox.Yes)[1])

    def opened():
        """The window, reading the project again, and its row of the flight."""
        dlg = pt.show_crown_annotator()
        dlg.crowns.select(["crown", "crown2"])
        return dlg, next(it for it in (dlg.image_list.item(i) for i in range(dlg.image_list.count()))
                         if it.data(QtCore.Qt.UserRole) == CAD.RAW_KEY)
    dlg, row = opened()
    try:
        assert not row.flags() & QtCore.Qt.ItemIsEnabled                # the frame has no EXIF date
        dlg.close()
        rf.set_settings(dict(rf.settings, flight_date="2026-02-10"))
        dlg, row = opened()
        assert row.flags() & QtCore.Qt.ItemIsEnabled and "2026-02-10" in row.text() and not row.checkState()
        dlg._show_price()
        assert "<b>2 crown-dates" in dlg.price.text()
        row.setCheckState(QtCore.Qt.Checked); dlg._show_price()
        assert "<b>3 crown-dates" in dlg.price.text()
        dlg.start()
        assert _pump(qapp, 60, lambda: dlg.worker is None)
        assert "3 crown-dates of 2 crowns" in said[0] and sorted(claude.dates()) == ["2026-02-10"] + ["date unknown"] * 2
        assert _values(pt, "crown", "leaf cover") == [60.0] and _values(pt, "crown", "leaf cover@2026-02-10") == [90.0]
        assert _values(pt, "crown", "status@2026-02-10") == ["alive"] and _values(pt, "crown2", "status@2026-02-10") == [""]
        # the picture Claude was shown of that day: filled up to its edges
        text, images = next((t, i) for t, i in pictures if "2026-02-10" in t)
        im = cv2.imdecode(np.frombuffer(images[text.split(", 2026-02-10")[0].split(": ")[-1]], np.uint8), cv2.IMREAD_COLOR)
        assert im.shape[0] == im.shape[1] and (im.max(axis=2) > 12).mean() > 0.95
        dlg._show_price()
        assert dlg.price.text() == "Every value is there already."
    finally:
        dlg.close()
