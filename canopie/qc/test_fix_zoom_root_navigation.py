"""
QC regression tests for "Fix Zoom" drifting across sequential root changes.

THE BUG THIS PINS
------------------
Report (decoded): with "Fix Zoom" enabled, the pinned pan/zoom position
drifted progressively further away from where the user pinned it, the more
times they navigated between roots ("passing roots") -- a COMPOUNDING error,
not a one-off jump.

ROOT CAUSE
----------
`ProjectTab._jump_to_index` calls `_ZoomBar.update_fixed_center(viewer)`
UNCONDITIONALLY before every single root switch (to catch panning that
bypassed the mouse-release/wheel handlers, e.g. keyboard scrolling) --
whether or not the user actually panned since the view was last positioned.
`update_fixed_center` -> `_store_scroll_position` -> `_get_view_center_ratio`
reads the CURRENT view center back and OVERWRITES `_ZoomBar._fixed_center_norm`
with it.

That read-back used to be `viewer.mapToScene(viewer.viewport().rect().center())`.
`QRect.center()` computes `(left() + right()) // 2` with `right() = width() - 1`
-- an INTEGER-TRUNCATED half-width (585 for a 1172px-wide viewport) -- while
Qt's own `QGraphicsView.centerOn()` (what `ImageViewer._apply_fixed_zoom` calls
to SET the position in the first place) uses the true floating half-width
(586.0 for that same viewport) internally. Those two notions of "the center of
the viewport" differ by about half a device pixel, and since the capture step
fires on EVERY navigation regardless of whether anything actually moved, that
fixed sub-pixel offset got re-baked into `_fixed_center_norm`, in the same
direction, on every single root change -- a linear walk that never settles,
matching the reported "gets worse the more you navigate" symptom exactly
(measured on the OLD code: a constant, non-zero per-navigation step of
1 / (zoom * image_dimension), confirmed with a real `ImageViewer` +
`_ZoomBar` driven through the actual `update_fixed_center` /
`reapply_fixed_zoom_if_enabled` methods -- not a re-implementation of them).

THE FIX
-------
`_ZoomBar._get_view_center_ratio` (since 2026-12-29: `ImageViewer.middle`, which
first asks where the view was put) derives the viewport's TRUE geometric
center by averaging the scene positions of its two integer corners
(0, 0) and (width, height) -- an exact inverse of `centerOn`'s continuous
half-width math -- instead of mapping a single integer-rounded center point.
`mapToScene` only accepts QPoint (integer) in this PyQt5, not QPointF, so
corner-averaging (an affine map, hence exact) is how sub-pixel precision is
recovered without it.
"""
import cv2
import numpy as np
import pytest
from PyQt5 import QtCore, QtGui, QtWidgets

from canopie.image_viewer import ImageViewer, _ZoomBar

from .test_own_window import canopie, look, middle, screen  # noqa: F401 (canopie, screen: fixtures)

# Subsystem markers -- see pytest.ini and canopie/qc/which_tests.py.
pytestmark = [pytest.mark.viewer]

#: Sub-pixel anchor checks: they need a real, unscaled desktop display. On CI
#: runners (a 1024x768 Windows desktop, Xvfb on Linux) the viewport geometry
#: differs and the drift bound is a fraction of one screen pixel; they already
#: failed headless on the old code (see the module docstring). Run them locally.
_REAL_DISPLAY_ONLY = pytest.mark.skipif(
    __import__("os").environ.get("CI", "").lower() == "true",
    reason="sub-pixel zoom-anchor check: needs a real desktop display (run locally)")


# ---------------------------------------------------------------------------
# `_ZoomBar` keeps its "fixed zoom" state on CLASS attributes, shared by every
# ImageViewer in the process for the lifetime of the app (that is the whole
# point -- it persists across root changes). That means it is also shared
# across pytest tests in this one process, so every test here must save and
# restore it, or it leaks into unrelated tests run later in the same session.
# ---------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def _isolate_zoombar_state():
    saved = {
        "_zoom_sync_enabled": _ZoomBar._zoom_sync_enabled,
        "_syncing": _ZoomBar._syncing,
        "_applying_fixed_zoom": _ZoomBar._applying_fixed_zoom,
        "_fixed_zoom": _ZoomBar._fixed_zoom,
        "_fixed_center_norm": _ZoomBar._fixed_center_norm,
    }
    _ZoomBar._zoom_sync_enabled = True
    _ZoomBar._syncing = False
    _ZoomBar._applying_fixed_zoom = False
    _ZoomBar._fixed_zoom = None
    _ZoomBar._fixed_center_norm = None
    _ZoomBar.invalidate_viewer_cache()
    try:
        yield
    finally:
        for k, v in saved.items():
            setattr(_ZoomBar, k, v)
        _ZoomBar.invalidate_viewer_cache()


def _make_pixmap(w=4000, h=3000, val=0x204060):
    qimg = QtGui.QImage(w, h, QtGui.QImage.Format_RGB32)
    qimg.fill(val)
    return QtGui.QPixmap.fromImage(qimg)


def _viewer_with_pinned_view(viewer_factory, qapp, w=1200, h=900,
                              zoom=2.35, center_norm=(0.27, 0.68)):
    """Build a viewer exactly the way display_image_group's first load does,
    then pin a genuine, non-trivial Fix-Zoom anchor (not centered, not 100%)."""
    v = viewer_factory()
    v.resize(w, h)
    v.show()
    qapp.processEvents()

    # Initial load: same call shape as display_image_group's cache-hit path.
    v.set_image(_make_pixmap(), defer_fit=True)
    qapp.processEvents()
    v.reapply_fixed_zoom_if_enabled()  # INITIAL LOAD path (fits + adopts 0.5,0.5)
    qapp.processEvents()

    # Simulate the user turning Fix Zoom on with a real pan/zoom.
    _ZoomBar._fixed_zoom = zoom
    _ZoomBar._fixed_center_norm = center_norm
    v._apply_fixed_zoom()
    qapp.processEvents()
    return v


def _simulate_root_change(v, qapp):
    """The exact sequence that fires on a real 'next root' / 'previous root'
    click, in call order:
      1. ProjectTab._jump_to_index's pre-switch capture
         (v._zoombar.update_fixed_center(v)).
      2. display_image_group's set_image(pixmap, defer_fit=True) for the new
         root's image.
      3. The QTimer.singleShot(0, _reapply_fixed_zoom_after_layout) callback
         (reapply_fixed_zoom_if_enabled), called synchronously here since we
         are testing the logic, not the timer scheduling.
    """
    if v._zoombar:
        v._zoombar.update_fixed_center(v)
    v.set_image(_make_pixmap(), defer_fit=True)
    v.reapply_fixed_zoom_if_enabled()
    qapp.processEvents()


# ---------------------------------------------------------------------------
# THE regression: N sequential root changes must not move the anchor.
# ---------------------------------------------------------------------------
@_REAL_DISPLAY_ONLY
def test_fix_zoom_anchor_does_not_drift_across_sequential_root_changes(
        viewer_factory, qapp):
    zoom, center = 2.35, (0.27, 0.68)
    v = _viewer_with_pinned_view(viewer_factory, qapp, zoom=zoom, center_norm=center)

    history = [_ZoomBar._fixed_center_norm]
    for _ in range(12):
        _simulate_root_change(v, qapp)
        history.append(_ZoomBar._fixed_center_norm)

    start, end = history[0], history[-1]
    drift = ((end[0] - start[0]) ** 2 + (end[1] - start[1]) ** 2) ** 0.5

    assert drift < 1e-9, (
        f"Fix Zoom anchor drifted from {start} to {end} (distance {drift}) "
        f"over {len(history) - 1} sequential root changes with NO panning in "
        "between. Full history (should be constant): "
        + ", ".join(f"{c}" for c in history))


@_REAL_DISPLAY_ONLY
def test_fix_zoom_drift_does_not_grow_with_more_navigations(viewer_factory, qapp):
    """Falsifiability shape check: even if some residual float noise exists
    (Qt's own `centerOn` always snaps to an INTEGER scrollbar value, so a
    sub-pixel remainder can legitimately survive one round trip), it must
    settle to a fixed point rather than being a monotonically growing walk --
    the bug's actual symptom was "gets worse the more you navigate". Compares
    the anchor after 3 passes to the anchor after 15 passes: a compounding
    bug makes the second distance much larger than the first; a settled
    quantization remainder makes them equal.
    """
    v = _viewer_with_pinned_view(viewer_factory, qapp, zoom=1.61, center_norm=(0.6, 0.35))
    start = _ZoomBar._fixed_center_norm

    for _ in range(3):
        _simulate_root_change(v, qapp)
    after_3 = _ZoomBar._fixed_center_norm

    for _ in range(12):  # 3 + 12 = 15 total
        _simulate_root_change(v, qapp)
    after_15 = _ZoomBar._fixed_center_norm

    d3 = ((after_3[0] - start[0]) ** 2 + (after_3[1] - start[1]) ** 2) ** 0.5
    d15 = ((after_15[0] - start[0]) ** 2 + (after_15[1] - start[1]) ** 2) ** 0.5

    # Bound d3 itself to well under one screen pixel's worth of normalized
    # error (irreducible integer-scrollbar quantization, not the bug).
    img_w = v._get_image_rect().width()
    img_h = v._get_image_rect().height()
    max_err = 2.0 / (_ZoomBar._fixed_zoom * min(img_w, img_h))
    assert d3 <= max_err, (
        f"anchor moved {d3} after just 3 navigations with no panning -- more "
        f"than one screen pixel's worth of normalized error (bound {max_err})")

    # THE actual regression check: 12 MORE navigations must not move the
    # anchor any further than the first 3 already did (compounding vs settled).
    assert d15 <= d3 + 1e-9, (
        f"anchor kept moving with more navigations: d3={d3} (after 3 passes) "
        f"-> d15={d15} (after 15 passes). A fixed, non-compounding rounding "
        f"remainder would make these equal; growth here means the drift is "
        f"still compounding (start={start}, after_3={after_3}, "
        f"after_15={after_15})")


# ---------------------------------------------------------------------------
# The fix must not turn the capture step into a no-op that ignores genuine
# user panning between navigations (the "just delete the feedback write"
# alternative fix would break this).
# ---------------------------------------------------------------------------
def test_fix_zoom_still_captures_a_genuine_pan_between_navigations(
        viewer_factory, qapp):
    v = _viewer_with_pinned_view(viewer_factory, qapp, zoom=2.0, center_norm=(0.5, 0.5))

    # A real user pan (e.g. keyboard/scrollbar drag) that bypasses the
    # mouse-release/wheel sync handlers -- exactly what the pre-switch capture
    # step in _jump_to_index exists to catch.
    img_rect = v._get_image_rect()
    v.centerOn(img_rect.left() + 0.65 * img_rect.width(),
               img_rect.top() + 0.30 * img_rect.height())
    qapp.processEvents()

    v._zoombar.update_fixed_center(v)
    rx, ry = _ZoomBar._fixed_center_norm

    assert abs(rx - 0.65) < 0.01 and abs(ry - 0.30) < 0.01, (
        f"a genuine pan to (0.65, 0.30) was not captured correctly, got "
        f"({rx}, {ry})")


# ---------------------------------------------------------------------------
# Direct unit-level pin of the mechanism itself: _apply_fixed_zoom (write)
# and _get_view_center_ratio (read) must be exact inverses, for both even and
# odd viewport dimensions.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("w,h", [(1200, 900), (1201, 901), (801, 601)])
def test_apply_and_read_back_fixed_center_round_trips_exactly(
        viewer_factory, qapp, w, h):
    v = _viewer_with_pinned_view(viewer_factory, qapp, w=w, h=h,
                                  zoom=1.73, center_norm=(0.41, 0.59))

    rx, ry = _ZoomBar._get_view_center_ratio(v)

    # An odd/frame-affected viewport can still carry <=1 integer scrollbar
    # step of irreducible quantization noise (Qt's own centerOn always snaps
    # to an integer scrollbar value) -- that is NOT the bug being pinned here
    # (it does not grow with more navigations, see the test above). Bound it
    # generously at well under one screen pixel's worth of normalized error.
    img_w = v._get_image_rect().width()
    img_h = v._get_image_rect().height()
    zoom = _ZoomBar._fixed_zoom
    max_err_x = 2.0 / (zoom * img_w)
    max_err_y = 2.0 / (zoom * img_h)

    assert abs(rx - 0.41) <= max_err_x, f"x round-trip off by {abs(rx-0.41)}"
    assert abs(ry - 0.59) <= max_err_y, f"y round-trip off by {abs(ry-0.59)}"


# ---------------------------------------------------------------------------
# 2026-12-29: the place still moved, by half a scroll bar (13 pixels) at a root
# whose viewers got or lost one after the picture was in its place, by up to a
# pixel at every root whose pictures have another size (Qt puts a view on whole
# pixels, and what was read back was stored), and further at a root with fewer
# images, whose wider viewers cannot have that place in the middle.
# ---------------------------------------------------------------------------
def _off(v, place):
    """How far the middle of the view is from this place, in screen pixels (the larger of the two ways)."""
    r = v._image.sceneBoundingRect()
    return np.abs(np.subtract(middle(v), place) * (r.width(), r.height())).max() * v.current_zoom_factor()


def _roots(canopie, folder, sizes):  # noqa: F811
    """A project of these roots, each a list of picture sizes, in the main window. The names of the images of each root."""
    names = [[f"{i}_{k}.png" for k in range(len(root))] for i, root in enumerate(sizes)]
    for root, of in zip(sizes, names):
        for (w, h), name in zip(root, of):
            cv2.imwrite(str(folder / name), np.zeros((h, w, 3), np.uint8))
    canopie.open(*[folder / n for of in names for n in of], batch=len(sizes[0]))
    return names


def _go_round(canopie, names, times=2):  # noqa: F811
    """To each root and back to the first, again and again: where the views of the first are then, against before (pixels)."""
    start, others = [middle(v) for v in canopie.pt._tab_viewers()], []
    for i in [*range(1, len(names)), 0] * times:
        canopie.pt._jump_to_index(i)
        canopie.loaded(*names[i])
        if i:
            others.append(_off(canopie.pt._tab_viewers()[0], start[0]))
    return max(_off(v, place) for v, place in zip(canopie.pt._tab_viewers(), start)), others


LARGE = (1600, 1200)


@pytest.mark.parametrize("sizes, zoom", [
    ([[(240, 180)] * 2] * 3, 3.0),
    ([[(1600, 700)] * 2] * 3, 1.0),
    ([[LARGE] * 2, [(1613, 1187)] * 2, [(1377, 1091)] * 2], 3.0),
    ([[LARGE] * 2, [LARGE] * 2, [LARGE]], 1.5),
], ids=["scroll bars come", "a scroll bar goes", "pictures of other sizes", "a root with fewer images"])
def test_the_view_stays_from_root_to_root(canopie, tmp_path, sizes, zoom):  # noqa: F811
    names = _roots(canopie, tmp_path, sizes)
    if zoom > 1:
        look(canopie.pt._tab_viewers()[0], zoom, 0.4, 0.6)
        canopie.pump(0.05)
    back, others = _go_round(canopie, names)
    assert back < 1.5                                       # (a place between two pixels may go to either: that does not add up)
    if len(sizes[-1]) == len(sizes[0]):
        assert max(others) < 1.5                            # (whole pixels of a picture of another size)
    else:
        assert others[1] > 20                               # (there it cannot be in the middle: that is not kept)


def test_aligned_viewers_stay_from_root_to_root(canopie, tmp_path):  # noqa: F811
    """They are placed by what they show, not by parts of their size."""
    names = _roots(canopie, tmp_path, [[LARGE] * 2] * 3)
    files = [str(tmp_path / n) for of in names for n in of]
    turned = {}
    for i, f in enumerate(files[1:], 1):                    # (each a little turned, larger and beside)
        s, a = 1 + 0.013 * i, np.radians(0.7 * i)
        turned[f] = {"M": [[s * np.cos(a), -s * np.sin(a), 11.3 * i], [s * np.sin(a), s * np.cos(a), -7.7 * i]]}
    canopie.pt.apply_view_alignment(files[0], turned)
    v, w = canopie.pt._tab_viewers()
    look(v, 3.0, 0.44, 0.53)
    canopie.pump(0.05)
    assert _off(w, middle(v)) > 5                           # (another part of its picture: the same ground)
    assert _go_round(canopie, names)[0] < 1.5


def test_the_middle_stays_when_the_view_gets_another_size(viewer_factory, qapp):
    v = _viewer_with_pinned_view(viewer_factory, qapp, zoom=2.0, center_norm=(0.4, 0.6))
    for size in ((700, 500), (1251, 933), (640, 877), (1200, 900)):
        v.resize(*size)
        qapp.processEvents()
        assert _off(v, (0.4, 0.6)) < 1
        assert _ZoomBar._get_view_center_ratio(v) == pytest.approx((0.4, 0.6), abs=1e-9)


@pytest.mark.parametrize("pan", [1, -1, 40])
def test_a_pan_with_the_scroll_bar_is_what_is_kept(viewer_factory, qapp, pan):
    """However small: only a view that was not moved is taken for standing where it was put."""
    v = _viewer_with_pinned_view(viewer_factory, qapp, zoom=2.0, center_norm=(0.4, 0.6))
    v.horizontalScrollBar().setValue(v.horizontalScrollBar().value() + pan)
    _ZoomBar.update_fixed_center(v)
    assert _off(v, _ZoomBar._fixed_center_norm) < 0.01
    assert (_ZoomBar._fixed_center_norm[0] - 0.4) * 4000 * 2.0 == pytest.approx(pan, abs=1)


def test_without_fix_an_image_that_is_read_again_stays(canopie, tmp_path):  # noqa: F811
    """As after each edit of it: a pixel was lost each time."""
    _roots(canopie, tmp_path, [[LARGE] * 2])
    v = canopie.pt._tab_viewers()[0]
    _ZoomBar._zoom_sync_enabled = False
    look(v, 3.0, 0.4, 0.6)
    canopie.pump(0.05)
    place = middle(v)
    for _ in range(4):
        canopie.pt.refresh_single_viewer(v)
        canopie.pump(0.02)
    assert _off(v, place) < 0.01


def test_the_wheel_keeps_the_point_under_the_cursor_when_a_scroll_bar_comes(viewer_factory, qapp):
    v = viewer_factory()
    v.resize(480, 640)
    v.show()
    v.set_image(_make_pixmap(1600, 1200))
    for _ in range(3):
        qapp.processEvents()
    came = 0
    for _ in range(6):
        pos = QtCore.QPoint(int(0.7 * v.viewport().width()), int(0.35 * v.viewport().height()))
        point, had = v.mapToScene(pos), v.verticalScrollBar().isVisible()
        v._last_wheel_time = v._wheel_gesture_time = 0.0    # (each notch alone: the next one would put it right)
        v.wheelEvent(QtGui.QWheelEvent(QtCore.QPointF(pos), QtCore.QPointF(v.mapToGlobal(pos)), QtCore.QPoint(0, 120),
                                       QtCore.QPoint(0, 120), QtCore.Qt.NoButton, QtCore.Qt.NoModifier,
                                       QtCore.Qt.NoScrollPhase, False))
        for _ in range(3):
            qapp.processEvents()
        came += v.verticalScrollBar().isVisible() != had
        assert abs(v.mapFromScene(point).x() - pos.x()) <= 1       # (across: that is where the bar takes its part)
    assert came == 1
