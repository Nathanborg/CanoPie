"""
Navigation stays responsive (QGIS-style: never read or draw more than the
screen can show) -- the contracts behind the 2026-10-05 navigation fix.

Measured on C:\\Nova pasta (6) (BCI mosaic: 28315x25548 uncompressed, one row
per strip, NO overviews) before the fix, with real wheel/drag input: 6.9 s of
GUI stalls (longest 1.5 s) for 8 zoom notches, 3.1 s for a 12-step pan, sharp
detail ~3 s after input. Causes, each pinned here:

  * every zoom above 1.05x fit asked for a "sharp" viewport tile, although the
    1/3-resolution preview already had more pixels than the screen up to zoom
    1.0 -- and with no overviews that tile was read, stretched and turned into
    a pixmap at FULL resolution (8,900 x 5,500 for a 1,600 x 1,000 viewport);
  * the polygon LOD refiner swapped crowns for sub-2-pixel gains, reading one
    sidecar per crown in view on 8 threads that starved the GUI thread;
  * per-vertex Python QPointF loops building outlines (tiles, refine swaps).

After: 0.65 s / 0.09 s of stalls; sharp detail ~0.2 s after input.
"""
import math

import numpy as np
import pytest
from PyQt5 import QtCore, QtGui

from .fixtures_manifest import FIXTURES, fixture_image_path

pytestmark = [pytest.mark.perf, pytest.mark.viewer]


# --------------------------------------------------------------------------
# Strided reads: a raster without overviews can be read at screen resolution
# --------------------------------------------------------------------------
@pytest.mark.parametrize("name", [f["name"] for f in FIXTURES])
@pytest.mark.parametrize("step", [2, 3])
def test_strided_window_equals_sliced_full_read(name, step):
    from ..raster_reader import probe, open_reader
    path = fixture_image_path(name)
    prof = probe(path)
    if prof is None or not getattr(prof, "is_windowable", True):
        pytest.skip("not readable through raster_reader")
    r = open_reader(path, prof)
    if r is None:
        pytest.skip("no reader")
    lv = r._levels[0]
    w, h = lv["width"], lv["height"]
    bands = list(range(min(3, lv["count"])))
    x0, y0, x1, y1 = 1, 2, max(3, w - 1), max(4, h - 3)
    full = r.read_window(x0, y0, x1, y1, bands=bands)[::step, ::step]
    got = r.read_window(x0, y0, x1, y1, bands=bands, step=step)
    assert got.shape == full.shape and np.array_equal(got, full), (
        f"{name} ({prof.strategy}): strided read differs from read_window()[::{step}, ::{step}]")


@pytest.mark.parametrize("planar", ["contig", "separate"])
@pytest.mark.parametrize("rows_per_strip", [1, 7])
def test_strided_read_on_strips(tmp_path, planar, rows_per_strip):
    """The BCI mosaic's layout: strips (one row each), read through the
    segment path, where the strided read must decode only the sampled strips."""
    import tifffile
    from ..raster_reader import probe, open_reader
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 60000, size=(97, 131, 4), dtype=np.uint16)
    path = str(tmp_path / f"strips_{planar}_{rows_per_strip}.tif")
    data = arr if planar == "contig" else np.moveaxis(arr, -1, 0)
    tifffile.imwrite(path, data, compression="zlib", rowsperstrip=rows_per_strip,
                     planarconfig=planar, photometric="rgb" if planar == "contig" else "minisblack",
                     extrasamples=[2] if planar == "contig" else None)
    prof = probe(path)
    assert prof is not None and prof.strategy == "strips", f"fixture is {getattr(prof, 'strategy', None)}"
    r = open_reader(path, prof)
    for step in (2, 3, 5):
        full = r.read_window(5, 3, 120, 90, bands=[0, 2, 3])[::step, ::step]
        got = r.read_window(5, 3, 120, 90, bands=[0, 2, 3], step=step)
        assert np.array_equal(got, full), f"strips/{planar}/rps={rows_per_strip} step {step}"


# --------------------------------------------------------------------------
# No sharp tile while the preview already out-resolves the screen
# --------------------------------------------------------------------------
def test_no_sharp_tile_request_until_the_preview_is_visibly_coarse(viewer_factory, qapp):
    v = viewer_factory()
    v.resize(800, 600)
    v.show()
    qimg = QtGui.QImage(4000, 3000, QtGui.QImage.Format_RGB32)
    qimg.fill(0x336699)
    v.set_image(QtGui.QPixmap.fromImage(qimg))
    qapp.processEvents()
    calls = []
    v.enable_highres_viewport(lambda viewer, rect, req=None: calls.append(v.transform().m11()))
    try:
        for scale, expect in ((0.5, False), (1.0, False), (2.0, True)):
            v.resetTransform()
            v.scale(scale, scale)
            calls.clear()
            v._on_highres_timer_timeout()
            assert bool(calls) == expect, (
                f"at {scale} device px per preview px a sharp tile was "
                f"{'requested' if calls else 'not requested'}: below ~1.1 the preview already has "
                "more detail than the screen, and on a raster without overviews each request read, "
                "stretched and pixmapped the whole viewport at full resolution (1.5 s stalls).")
    finally:
        v.disable_highres_viewport()


# --------------------------------------------------------------------------
# numpy <-> QPolygonF helpers are exact
# --------------------------------------------------------------------------
def test_qpolygonf_helpers_are_exact():
    from ..image_viewer import (qpolygonf_from_xy, xy_from_qpolygonf,
                                _qpolygonf_from_xy_slow, _xy_from_qpolygonf_slow)
    xy = np.random.default_rng(1).random((777, 2)) * 50000 - 1000
    fast, slow = qpolygonf_from_xy(xy), _qpolygonf_from_xy_slow(xy)
    assert fast.size() == slow.size() == 777
    assert all(fast.at(i) == slow.at(i) for i in range(777))
    assert np.array_equal(xy_from_qpolygonf(fast), _xy_from_qpolygonf_slow(slow))
    assert qpolygonf_from_xy(np.empty((0, 2))).size() == 0


# --------------------------------------------------------------------------
# The LOD refiner leaves crowns alone when the error is not visible
# --------------------------------------------------------------------------
def test_refiner_does_not_swap_for_an_invisible_gain(synthetic_project, viewer_factory, monkeypatch):
    """At 1.6 device px of overview error (below the 2 px threshold) no crown
    is swapped and no sidecar read is queued; at 4 px it refines."""
    from .. import polygon_lod
    pt = synthetic_project
    fp = fixture_image_path("rgb_8bit_untiled")
    imgd = pt._imagedata_or_fallback(fp)
    v = viewer_factory()
    v.resize(400, 400)
    v.show()
    v.image_data = imgd
    v.set_image(pt.convert_cv_to_pixmap(imgd.image))
    rec = {"viewer": v, "image_data": imgd}
    pt.viewer_widgets = list(getattr(pt, "viewer_widgets", []) or []) + [rec]
    monkeypatch.setattr(pt, "get_root_by_filepath", lambda f: None)
    ring = [(128 + 100 * math.cos(2 * math.pi * k / 600), 128 + 100 * math.sin(2 * math.pi * k / 600))
            for k in range(600)]
    group = "navspeed_crown"
    pt.all_polygons[group] = {fp: {'name': 'c', 'root': '', 'type': 'polygon', 'coord_space': 'image',
                                   'image_ref_size': {'w': 256, 'h': 256}, 'points': ring}}
    pt._poly_norm_index_invalid = True
    try:
        v.clear_polygons()
        pt.load_polygons(v, imgd)
        it = next(i for i in v.get_all_polygons() if i.name == group)
        n0 = it.polygon.count()
        ov = polygon_lod.OVERVIEW_LEVEL
        # device px per record unit = view scale * 64/256
        for scale, should_swap in ((0.4, False), (1.0, True)):     # error 1.6 px, then 4 px
            v.resetTransform()
            v.scale(scale, scale)
            v.centerOn(it)
            err = (2 ** ov) * scale * (64 / 256)
            before = it.polygon.count()
            pt._refine_visible_polygon_lod(v)
            changed = it.polygon.count() != before
            assert changed == should_swap, (
                f"overview error {err:.1f} device px: crown {'was' if changed else 'was not'} swapped "
                f"({before} -> {it.polygon.count()} vertices); refine only when > 2 px.")
        assert it.polygon.count() > n0
    finally:
        try:
            pt.viewer_widgets.remove(rec)
        except ValueError:
            pass
        pt.all_polygons.pop(group, None)
        pt._poly_norm_index_invalid = True


# --------------------------------------------------------------------------
# The root slider's preview never decodes a whole image
# --------------------------------------------------------------------------
def _cube(tmp_path, bands=8, h=700, w=900):
    import tifffile
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    data = np.stack([(k + 1) * 100.0 + (xx if k % 2 else yy) * 0.01 for k in range(bands)]).astype(np.float32)
    fp = str(tmp_path / "cube.tif")
    tifffile.imwrite(fp, data, tile=(256, 256), photometric="minisblack", planarconfig="separate",
                     compression="deflate")
    return fp, data


def test_the_root_preview_reads_three_bands_of_a_window_not_the_file(tmp_path, monkeypatch, qapp):
    """Pressing the root slider made a thumbnail of the root's first image with
    tifffile.asarray -- the WHOLE file: 3.9 GB for a 284-band scene, about four
    copies of it at the peak, on the GUI thread. That is what took the program
    down on a hyperspectral root."""
    import tifffile
    from .. import project_tab as PT
    fp, data = _cube(tmp_path)

    def _never(self, *a, **k):
        raise AssertionError("the thumbnail decoded the whole file")
    monkeypatch.setattr(tifffile.TiffFile, "asarray", _never)
    arr, handled = PT._thumb_window_read(fp, bands=[6, 3, 1])
    assert handled and arr is not None
    assert arr.shape[2] == 3 and max(arr.shape[:2]) <= 2 * PT._THUMB_READ_PX
    # the bands asked for, in that order (the viewer's display bands)
    assert [int(round(float(np.median(arr[..., c])) / 100.0)) for c in range(3)] == [7, 4, 2]
    # no bands given: the first three
    first, _h = PT._thumb_window_read(fp)
    assert [int(round(float(np.median(first[..., c])) / 100.0)) for c in range(3)] == [1, 2, 3]
    img = PT._load_and_make_thumb(fp, [6, 3, 1])
    assert isinstance(img, QtGui.QImage) and not img.isNull() and img.width() <= 128 and img.height() <= 96


def test_the_root_preview_refuses_a_whole_decode_it_cannot_afford(tmp_path, monkeypatch, qapp):
    import tifffile
    from .. import project_tab as PT
    fp, _data = _cube(tmp_path, bands=4, h=300, w=300)
    monkeypatch.setattr(PT, "_thumb_window_read", lambda *a, **k: (None, False))    # not readable in windows
    assert PT._load_and_make_thumb(fp) is not None                                  # small: decoded as before
    monkeypatch.setattr(PT, "_THUMB_MAX_DECODE_BYTES", 1000)
    monkeypatch.setattr(tifffile.TiffFile, "asarray",
                        lambda self, *a, **k: (_ for _ in ()).throw(AssertionError("decoded whole")))
    assert PT._load_and_make_thumb(fp) is None


def test_the_root_preview_does_not_fetch_a_remote_image_on_the_gui_thread(monkeypatch):
    from .. import project_tab as PT
    from .. import raster_reader as RR
    monkeypatch.setattr(RR, "probe", lambda *a, **k: (_ for _ in ()).throw(AssertionError("header fetched")))
    assert PT._thumb_window_read("somewhere/ortho.cogref", allow_remote=False) == (None, True)
    assert PT._load_and_make_thumb("somewhere/ortho.cogref", None, allow_remote=False) is None


# --------------------------------------------------------------------------
# Many crowns are drawn a slice per event-loop turn
# --------------------------------------------------------------------------
@pytest.fixture
def crowded_viewer(synthetic_project, viewer_factory, monkeypatch):
    pt = synthetic_project
    fp = fixture_image_path("rgb_8bit_untiled")
    imgd = pt._imagedata_or_fallback(fp)
    v = viewer_factory()
    v.resize(400, 400)
    v.show()
    v.image_data = imgd
    v.set_image(pt.convert_cv_to_pixmap(imgd.image))
    rec = {"viewer": v, "image_data": imgd}
    pt.viewer_widgets = list(getattr(pt, "viewer_widgets", []) or []) + [rec]
    monkeypatch.setattr(pt, "get_root_by_filepath", lambda f: None)
    groups = []
    for i in range(130):
        cx, cy = 20 + 18 * (i % 12), 20 + 18 * (i // 12)
        ring = [(cx + 6 * math.cos(2 * math.pi * k / 12), cy + 6 * math.sin(2 * math.pi * k / 12)) for k in range(12)]
        g = f"sliced_{i:03d}"
        groups.append(g)
        pt.all_polygons[g] = {fp: {'name': g, 'root': '', 'type': 'polygon', 'coord_space': 'image',
                                   'image_ref_size': {'w': 256, 'h': 256}, 'points': ring}}
    pt._poly_norm_index_invalid = True
    v.clear_polygons()
    monkeypatch.setattr(type(pt), "_CHUNK_DRAW_MIN", 50)
    monkeypatch.setattr(type(pt), "_CHUNK_DRAW_SIZE", 30)
    # this test's crowns in each load_polygons call for THIS viewer (0: a call
    # for the whole image); the project's own grid may show the same file
    calls = []
    real = pt.load_polygons
    gset = set(groups)

    def _counted(viewer, *a, **k):
        if viewer is v:
            calls.append(len(gset & set(k.get("only_groups") or ())))
        return real(viewer, *a, **k)
    monkeypatch.setattr(pt, "load_polygons", _counted)
    try:
        yield pt, v, imgd, set(groups), calls
    finally:
        pt._cancel_all_scheduled_poly_loads()
        try:
            pt.viewer_widgets.remove(rec)
        except ValueError:
            pass
        for g in groups:
            pt.all_polygons.pop(g, None)
        pt._poly_norm_index_invalid = True


def _mine(v, groups):
    return [it for it in v.get_all_polygons() if it.name in groups]


def _pump_until(qapp, cond, sec=10.0):
    import time
    t = time.time()
    while time.time() - t < sec and not cond():
        qapp.processEvents()
        time.sleep(0.002)
    return cond()


def test_a_crowded_image_is_drawn_in_slices_and_shown_whole(crowded_viewer, qapp):
    """Four viewers of ~2,000 crowns drew back to back when a root opened and
    the window did not answer for over a second. Each viewer now draws a slice
    per event-loop turn; its crowns appear together when the last one is in."""
    pt, v, imgd, groups, calls = crowded_viewer
    pt._schedule_polygons_for_viewer(v, imgd, delay_ms=0)
    assert _pump_until(qapp, lambda: len(calls) >= 1)
    qapp.processEvents()
    partial = _mine(v, groups)
    assert 0 < len(partial) < len(groups), "everything was drawn in one call"
    assert not any(it.isVisible() for it in partial), "crowns of an unfinished draw are not shown yet"
    assert getattr(v, "_batch_hold", 0) == 1
    assert _pump_until(qapp, lambda: len(_mine(v, groups)) == len(groups) and not pt._poly_chunk_stops)
    assert len(calls) >= 5 and max(calls) <= 30 and sum(calls) == len(groups), calls
    items = _mine(v, groups)
    assert all(it.isVisible() for it in items), "the crowns stayed hidden after the last slice"
    assert getattr(v, "_batch_hold", 0) == 0
    assert groups <= set(v._loaded_polygon_names)
    assert not getattr(pt, "_chunk_draw_timers", None)
    # nothing left to draw: one plain call, no slices
    n = len(calls)
    pt._schedule_polygons_for_viewer(v, imgd, delay_ms=0)
    assert _pump_until(qapp, lambda: len(calls) > n)
    assert calls[n:] == [0] and len(_mine(v, groups)) == len(groups)


def test_a_sliced_draw_that_is_interrupted_leaves_the_viewer_usable(crowded_viewer, qapp):
    pt, v, imgd, groups, calls = crowded_viewer
    pt._schedule_polygons_for_viewer(v, imgd, delay_ms=0)
    assert _pump_until(qapp, lambda: len(calls) >= 2)
    # a crown picked from a list while its image is still being drawn is shown
    first = _mine(v, groups)[0]
    v.select_polygon_item(first, True)
    assert first.isVisible() and first.isSelected()
    pt._cancel_all_scheduled_poly_loads()
    drawn = _mine(v, groups)
    assert 0 < len(drawn) < len(groups)
    assert getattr(v, "_batch_hold", 0) == 0 and not pt._poly_chunk_stops
    assert all(it.isVisible() for it in drawn), "an interrupted draw left its crowns hidden"
    assert first.isSelected()
    n = len(calls)
    for _ in range(20):
        qapp.processEvents()
    assert len(calls) == n, "the cancelled draw went on"
    # the next load draws the rest
    pt._schedule_polygons_for_viewer(v, imgd, delay_ms=0)
    assert _pump_until(qapp, lambda: len(_mine(v, groups)) == len(groups) and not pt._poly_chunk_stops)
    assert all(it.isVisible() for it in _mine(v, groups)) and getattr(v, "_batch_hold", 0) == 0


def test_zoomed_out_tiles_keep_small_crowns_whole(qapp, viewer_factory):
    """A tile simplifies its crowns at the zoom level being painted. A crown
    smaller than that tolerance was cut to its first four vertices: a sliver
    beside where the crown is."""
    from ..image_viewer import PolygonTileItem
    rings = []
    for i in range(50):
        cx, cy = 40.0 * (i % 10), 40.0 * (i // 10)
        t = np.linspace(0, 2 * np.pi, 30, endpoint=False)
        rings.append((np.column_stack((cx + 4 * np.cos(t), cy + 4 * np.sin(t))), None))
    tile = PolygonTileItem(QtCore.QRectF(-5, -5, 420, 220), rings)
    for level in (2, 4, 6, 8):
        (path, _color), = tile._path_for(level).values()
        polys = path.toSubpathPolygons()
        assert len(polys) == 50
        for (ring, _c), poly in zip(rings, polys):
            br = poly.boundingRect()
            assert br.width() > 5 and br.height() > 5, f"level {level}: a crown collapsed to {br.width():.1f} x {br.height():.1f}"
            c = br.center()
            assert abs(c.x() - ring[:, 0].mean()) < 2 and abs(c.y() - ring[:, 1].mean()) < 2
        assert path.elementCount() < 50 * 31, "nothing was simplified"

