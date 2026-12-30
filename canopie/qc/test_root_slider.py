"""The root slider and the grid end on the same root, whatever was loading.

WHAT WENT WRONG. Three things in the slider's path, all found on a two-root
project (a remote orthomosaic and four hyperspectral scenes):

  1. Every load greyed the slider (`_set_nav_enabled(False)`), so a click on
     it while a root loaded did nothing.
  2. A move accepted by `_debounced_jump` waits a quarter of a second before
     it is carried out -- and the slider is moved at once, "for visual
     feedback". Any load that began inside that quarter-second threw the move
     away (`_set_nav_enabled(False)` cancelled it, `_execute_debounced_nav`
     dropped it while `_load_busy`): the slider showed one root and the grid
     stayed on another, until the user moved the slider again.
  3. `go_to_root_id` called `_jump_to_index` -- which already saves the root
     being left, moves the slider and loads the root -- and then went on to do
     all of it a second time. The second `load_image_group` found the first
     still running, cancelled it and queued the same root again: every release
     of the slider loaded its root twice (three calls), and a release on the
     root already shown reloaded it.

THE RULE NOW. The slider says which root the user wants; it is not greyed by a
load, and its last position is where the grid ends (`load_image_group` queues
a request made while another root loads: the last one wins). A move waiting
its quarter-second is dropped only when the slider no longer shows it. The
Previous / Next keys and buttons are still ignored while a root loads (a held
key would run through many roots) -- and they then leave the slider alone.

These tests hold a root's load in flight (the worker waits on an event), so
"while a root loads" is a fact of the test, not a matter of timing.
"""
import json
import threading
import time

import numpy as np
import pytest

pytestmark = [pytest.mark.viewer]

ROOTS = ["R1", "R2", "R3", "R4"]


def _pump(qapp, sec, until=None):
    t = time.time()
    while time.time() - t < sec:
        qapp.processEvents()
        if until is not None and until():
            return True
        time.sleep(0.01)
    return until() if until is not None else True


class _Nav:
    """What the tests watch: the roots asked for, the roots drawn, and a gate
    that holds every load in flight while it is closed."""

    def __init__(self, pt, qapp, imgs):
        self.pt, self.qapp, self.imgs = pt, qapp, imgs
        self.sl = pt.group_slider
        self.gate = threading.Event()
        self.gate.set()
        self.asked, self.drawn = [], []

    # -- state ---------------------------------------------------------------
    def shown(self):
        """The root of the image in the grid (None while it is empty)."""
        try:
            fp = self.pt.viewer_widgets[0]["viewer"].image_data.filepath
        except Exception:
            return None
        fp = str(fp).replace("\\", "/")
        return next((r for r, p in self.imgs.items() if p == fp), None)

    def settled(self, root):
        i = ROOTS.index(root)
        pt = self.pt
        return (not pt._load_busy and pt._pending_root is None
                and getattr(pt, "_nav_pending_target", None) is None
                and self.shown() == root and pt.current_root_index == i and self.sl.value() == i)

    def wait(self, root, sec=15.0):
        ok = _pump(self.qapp, sec, lambda: self.settled(root))
        assert ok, ("the grid shows %s, slider %s, index %s, busy %s, pending root %s, waiting move %s"
                    % (self.shown(), self.sl.value(), self.pt.current_root_index, self.pt._load_busy,
                       self.pt._pending_root, getattr(self.pt, "_nav_pending_target", None)))

    def hold(self):
        self.gate.clear()

    def let_go(self):
        self.gate.set()

    def loading(self, sec=5.0):
        """Wait until a load is in flight (and held by the gate)."""
        assert _pump(self.qapp, sec, lambda: self.pt._load_busy)

    # -- the slider, as the user moves it --------------------------------------
    def _rect(self, sub):
        from PyQt5 import QtWidgets
        opt = QtWidgets.QStyleOptionSlider()
        self.sl.initStyleOption(opt)
        return self.sl.style().subControlRect(QtWidgets.QStyle.CC_Slider, opt, sub, self.sl)

    def click(self, right=True):
        """A left click on the groove, beside the handle."""
        from PyQt5 import QtCore, QtTest, QtWidgets
        g = self._rect(QtWidgets.QStyle.SC_SliderGroove)
        x = g.right() - 3 if right else g.left() + 3
        QtTest.QTest.mouseClick(self.sl, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier,
                                QtCore.QPoint(x, g.center().y()))

    def drag(self, to_right=True, move=True):
        """Press the handle, drag it to an end of the groove, let go."""
        from PyQt5 import QtCore, QtGui, QtTest, QtWidgets
        h = self._rect(QtWidgets.QStyle.SC_SliderHandle)
        g = self._rect(QtWidgets.QStyle.SC_SliderGroove)
        at = h.center()
        QtTest.QTest.mousePress(self.sl, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, at)
        if move:
            end = QtCore.QPoint(g.right() - 1 if to_right else g.left() + 1, at.y())
            for x in (int((at.x() + end.x()) / 2), end.x()):
                ev = QtGui.QMouseEvent(QtCore.QEvent.MouseMove, QtCore.QPointF(x, at.y()),
                                       QtCore.Qt.NoButton, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
                QtWidgets.QApplication.sendEvent(self.sl, ev)
            at = end
        QtTest.QTest.mouseRelease(self.sl, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, at)

    def step(self, action):
        """What a key on the slider or the wheel does (QAbstractSlider action)."""
        self.sl.triggerAction(action)


@pytest.fixture
def nav(tmp_path, qapp, monkeypatch):
    """A real ProjectTab with four roots of one small image each, root R1 shown."""
    import cv2
    from PyQt5 import QtWidgets
    from ..project_tab import ProjectTab
    d = tmp_path / "proj"
    d.mkdir()
    imgs = {}
    for i, r in enumerate(ROOTS):
        p = str(tmp_path / ("%s.png" % r.lower())).replace("\\", "/")
        im = np.zeros((60, 80, 3), np.uint8)
        im[..., i % 3] = 60 + 40 * i
        im[10:30, 10 + 10 * i:40 + 10 * i] = 255
        assert cv2.imwrite(p, im)
        imgs[r] = p
    data = {"project_name": "nav", "mode": "rgb_only", "root_offset": 0, "current_root_index": 0,
            "root_coordinates": {}, "rgb_folder_path": str(tmp_path), "batch_size": 1,
            "multispectral_root_names": ROOTS,
            "multispectral_image_data_groups": {r: [imgs[r]] for r in ROOTS},
            "all_polygons": {}}
    json.dump(data, open(d / "project.json", "w", encoding="utf-8"))
    tabs = QtWidgets.QTabWidget()
    pt = ProjectTab("nav", tabs)
    n = _Nav(pt, qapp, imgs)

    # every image is read by a worker (no cache hit), and the worker waits at the gate
    read = pt._imagedata_or_fallback

    def held_read(fp):
        n.gate.wait(30)
        return read(fp)
    monkeypatch.setattr(pt, "_imagedata_or_fallback", held_read, raising=False)
    monkeypatch.setattr(pt, "_get_cached_imgdata", lambda fp: None, raising=False)
    # the drag's preview tooltip is a window of its own: not what is tested here
    monkeypatch.setattr(pt, "_show_root_preview", lambda idx: None, raising=False)

    load, draw = pt.load_image_group, pt.display_image_group

    def spy_load(root_name, progress_dialog=None):
        n.asked.append(root_name)
        return load(root_name, progress_dialog)

    def spy_draw(images, root_name, *a, **k):
        n.drawn.append(root_name)
        return draw(images, root_name, *a, **k)
    monkeypatch.setattr(pt, "load_image_group", spy_load, raising=False)
    monkeypatch.setattr(pt, "display_image_group", spy_draw, raising=False)

    pt.load_project(str(d))
    n.wait("R1")
    assert pt.group_slider.maximum() == len(ROOTS) - 1
    n.asked.clear()
    n.drawn.clear()
    yield n
    n.let_go()                              # no worker is left waiting
    _pump(qapp, 10.0, lambda: not pt._load_busy and pt._pending_root is None)
    try:
        if getattr(pt, "_nav_debounce_timer", None) is not None:
            pt._nav_debounce_timer.stop()
    except Exception:
        pass
    for attr in ("_poly_idle_timer", "_autosave_timer"):
        t = getattr(pt, attr, None)
        if t is not None:
            try:
                t.stop()
            except Exception:
                pass
    pt.deleteLater()
    _pump(qapp, 0.05)


# ───────────────────────── a move made while a root loads ─────────────────────
def test_a_click_on_the_slider_while_a_root_loads_is_carried_out(nav):
    """Greyed for the length of every load, the slider ignored a click made
    while a root loaded. It now stays usable, and the grid goes where it was
    put -- without drawing the root that was loading in between."""
    pt, sl = nav.pt, nav.sl
    nav.hold()
    pt._jump_to_index(1)                    # R2 starts loading and is held
    nav.loading()
    assert sl.isEnabled(), "the slider is greyed while a root loads"
    nav.click(right=True)
    assert sl.value() == 3, "the click did not move the slider"
    # the request is queued behind the load in flight: the last root asked for is R4
    assert _pump(nav.qapp, 3.0, lambda: pt.current_root_index == 3 and pt._pending_root == "R4")
    assert pt._load_busy and nav.shown() == "R1"
    nav.let_go()
    nav.wait("R4")
    assert nav.drawn == ["R4"], "roots drawn: %s" % nav.drawn


def test_the_last_of_several_moves_made_while_a_root_loads_wins(nav):
    from PyQt5.QtWidgets import QAbstractSlider
    pt = nav.pt
    nav.hold()
    pt._jump_to_index(1)
    nav.loading()
    nav.step(QAbstractSlider.SliderToMaximum)       # R4
    _pump(nav.qapp, 0.4)                            # longer than the quarter-second: R4 is queued
    assert pt._pending_root == "R4"
    nav.step(QAbstractSlider.SliderSingleStepSub)   # R3: the last word
    assert _pump(nav.qapp, 3.0, lambda: pt._pending_root == "R3")
    nav.let_go()
    nav.wait("R3")
    assert nav.drawn == ["R3"], "roots drawn: %s" % nav.drawn


def test_a_slider_set_while_the_first_root_loads_is_where_the_grid_ends(nav):
    """The case first seen: the slider set to another root while the root a
    project opens on was still loading stayed there, and the grid stayed on
    the first root."""
    pt, sl = nav.pt, nav.sl
    nav.hold()
    pt.load_image_group("R1")               # the root shown loads again, as at opening
    nav.loading()
    sl.setValue(1)
    nav.let_go()
    nav.wait("R2")


# ───────────────────────── a load that is cancelled ───────────────────────────
@pytest.mark.parametrize("cancelled", ["before", "while it reads", "while it works", "never", "no file"])
def test_a_loader_says_once_that_it_is_done(cancelled, qapp):
    """One cancelled while it read said it twice. The progress window of a project that opens handles events while the
    first is counted, so the second was answered inside it, PyQt freed what receives them twice, and CanoPie was gone
    without a message: half of the times that another root was asked for while the first one still loaded."""
    from types import SimpleNamespace
    from ..loaders import _ImageLoadRunnable
    stop, said = threading.Event(), []

    class Tab:
        def _imagedata_or_fallback(self, fp):
            if cancelled == "while it reads":
                stop.set()
            if cancelled == "no file":
                raise OSError("no such file")
            return SimpleNamespace(image=np.zeros((4, 4, 3), np.uint8))

        @staticmethod
        def apply_aux_modifications(fp, image, *a, **k):
            if cancelled == "while it works":
                stop.set()
            return image

    if cancelled == "before":
        stop.set()
    loader = _ImageLoadRunnable(Tab(), "a.tif", 0, "", False, stop)
    loader.signals.result.connect(lambda i, image: said.append("image"))
    loader.signals.error.connect(lambda i, why: said.append("error"))
    loader.signals.done_one.connect(lambda: said.append("done"))
    loader.run()
    assert said == {"never": ["image", "done"], "no file": ["error", "done"]}.get(cancelled, ["done"])


def test_the_next_root_does_not_wait_for_all_that_a_cancelled_one_reads(nav, monkeypatch):
    """R2 has three slow images. R3, asked for meanwhile, comes when the first of them is through; what the other two
    bring later is not shown."""
    import shutil
    pt = nav.pt
    r2 = [nav.imgs["R2"]] + [nav.imgs["R2"].replace("r2.png", "r2%s.png" % x) for x in "ab"]
    for p in r2[1:]:
        shutil.copy(r2[0], p)
    pt.multispectral_image_data_groups["R2"] = r2
    read, reading, gate = pt._imagedata_or_fallback, [], {p: threading.Event() for p in r2}

    def slow(fp):
        if fp in gate:
            reading.append(fp)
            gate[fp].wait(30)
        return read(fp)
    monkeypatch.setattr(pt, "_imagedata_or_fallback", slow, raising=False)
    try:
        pt._jump_to_index(1)
        assert _pump(nav.qapp, 5.0, lambda: len(reading) == 3)
        pt._jump_to_index(2)
        gate[r2[0]].set()
        nav.wait("R3", 5.0)
    finally:
        for g in gate.values():
            g.set()
    _pump(nav.qapp, 0.3)
    assert nav.shown() == "R3" and nav.drawn == ["R3"], "roots drawn: %s" % nav.drawn


# ───────────────────────── the quarter-second before a move ───────────────────
def test_a_move_waiting_its_quarter_second_survives_a_load_that_begins(nav):
    """The slider is moved at once and the root is loaded a quarter of a
    second later. A load that began in between cancelled the move: slider on
    one root, grid on another."""
    from PyQt5.QtWidgets import QAbstractSlider
    pt, sl = nav.pt, nav.sl
    nav.step(QAbstractSlider.SliderToMaximum)
    assert sl.value() == 3 and pt._nav_pending_target == 3 and pt.current_root_index == 0
    nav.hold()
    pt.load_image_group("R1")               # what Refresh viewer does, inside the quarter-second
    assert pt._load_busy
    assert pt._nav_pending_target == 3, "the load threw the waiting move away"
    assert _pump(nav.qapp, 3.0, lambda: pt._pending_root == "R4" and pt.current_root_index == 3)
    nav.let_go()
    nav.wait("R4")


def test_a_key_move_waiting_its_quarter_second_survives_too(nav):
    """Next / Previous move the slider at once as well: the same load must not
    leave it on a root the grid never goes to."""
    pt, sl = nav.pt, nav.sl
    pt.next_group()
    assert sl.value() == 1 and pt._nav_pending_target == 1
    nav.hold()
    pt.load_image_group("R1")
    nav.let_go()
    nav.wait("R2")


def test_a_waiting_move_is_dropped_when_another_navigation_overtakes_it(nav):
    """...and only then: the slider no longer shows it."""
    from PyQt5.QtWidgets import QAbstractSlider
    pt, sl = nav.pt, nav.sl
    nav.step(QAbstractSlider.SliderToMaximum)
    assert pt._nav_pending_target == 3
    pt._jump_to_index(1)                    # e.g. a crown picked in a list, on another root
    assert sl.value() == 1 and getattr(pt, "_nav_pending_target", None) is None
    nav.wait("R2")
    _pump(nav.qapp, 0.4)
    assert nav.settled("R2") and nav.asked == ["R2"], nav.asked


def test_the_slider_put_back_on_the_root_shown_cancels_a_waiting_move(nav):
    from PyQt5.QtWidgets import QAbstractSlider
    pt, sl = nav.pt, nav.sl
    nav.step(QAbstractSlider.SliderToMaximum)
    assert pt._nav_pending_target == 3
    nav.step(QAbstractSlider.SliderToMinimum)       # back, inside the quarter-second
    _pump(nav.qapp, 0.5)
    assert nav.settled("R1") and nav.asked == [], nav.asked
    # asked to go to the root already shown (the Go to root box): the slider comes back too
    nav.step(QAbstractSlider.SliderToMaximum)
    assert sl.value() == 3
    pt.go_to_root_id(pt.root_id_mapping["R1"])
    assert sl.value() == 0
    _pump(nav.qapp, 0.5)
    assert nav.settled("R1") and nav.asked == [], nav.asked


# ───────────────────────── the keys while a root loads ────────────────────────
def test_keys_pressed_while_a_root_loads_leave_the_slider_where_it_is(nav):
    """Previous / Next are still ignored while a root loads (a held key would
    run through many roots) -- and they do not move the slider either."""
    pt, sl = nav.pt, nav.sl
    nav.hold()
    pt._jump_to_index(1)
    nav.loading()
    pt.next_group()
    pt.next_group()
    pt.prev_group()
    assert sl.value() == 1 and getattr(pt, "_nav_pending_target", None) is None
    nav.let_go()
    nav.wait("R2")
    assert nav.asked == ["R2"], nav.asked


# ───────────────────────── one release, one load ──────────────────────────────
def test_one_release_of_the_slider_loads_its_root_once(nav):
    """go_to_root_id went on after _jump_to_index and loaded the root again:
    three load_image_group calls for one release, the first load cancelled."""
    pt, sl = nav.pt, nav.sl
    nav.hold()
    nav.drag(to_right=True)
    assert sl.value() == 3 and pt.current_root_index == 3
    assert nav.asked == ["R4"], "one release asked for %s" % nav.asked
    assert pt._load_busy and pt._pending_root is None, "the load was cancelled and queued again"
    nav.let_go()
    nav.wait("R4")
    assert nav.asked == ["R4"] and nav.drawn == ["R4"], (nav.asked, nav.drawn)


def test_a_release_on_the_root_shown_does_not_reload_it(nav):
    pt, sl = nav.pt, nav.sl
    nav.drag(move=False)                    # press the handle and let go
    _pump(nav.qapp, 0.5)
    assert nav.asked == [] and nav.drawn == [], (nav.asked, nav.drawn)
    assert nav.settled("R1")


def test_go_to_root_goes_to_another_root_with_one_load(nav):
    pt = nav.pt
    pt.go_to_root_id(pt.root_id_mapping["R3"])
    nav.wait("R3")
    assert nav.asked == ["R3"] and nav.drawn == ["R3"], (nav.asked, nav.drawn)
