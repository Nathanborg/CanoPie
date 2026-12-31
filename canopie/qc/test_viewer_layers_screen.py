"""View layers on screen: a real tab with real viewers (viewer_layers_dialog, the hooks of ImageViewer and ProjectTab).

The strongest check of a layer's place and colours is one that is hard to pass by chance: a layer made of the SAME
picture as the image under it must be invisible -- the viewer is grabbed with and without it."""
import json
import os
import shutil
import time

import cv2
import numpy as np
import pytest
from PyQt5 import QtCore, QtGui, QtWidgets

from .. import project_tab as PT
from .. import viewer_layers as VL
from .. import viewer_layers_dialog as LD
from .test_dsm_geometry import _no_dsm_hint_left_behind, _private_exif_cache, dsm_scene  # noqa: F401 (fixtures)
from .test_root_mapping import app, pixels  # noqa: F401 (app: a fixture)
from .test_viewer_layers import H, PX, W, X0, Y0, write

pytestmark = [pytest.mark.viewer, pytest.mark.io]

_TABS = []                                     # (never deleted: a tab that has just loaded images may crash Qt then)


def textured(path, dx=0.0, dy=0.0, px=PX, w=W, h=H, seed=1, invert=False, **kw):
    """A colour picture with detail everywhere."""
    yy, xx = np.mgrid[0:h, 0:w]
    e, s = dx + (xx + 0.5) * px, dy + (yy + 0.5) * px
    bands = [127 + 60 * np.sin(e / (3.1 + b) + seed) + 60 * np.cos(s / (4.3 - b) + e / 29.0) for b in range(3)]
    v = np.clip(np.dstack(bands), 0, 255).round().astype(np.uint8)
    return write(path, 255 - v if invert else v, X0 + dx, Y0 - dy, px, **kw)


class Screen:
    """A tab on the (offscreen) screen."""

    def __init__(self, qapp, monkeypatch, tmp_path):
        self.qapp, self.told, self.edits = qapp, [], tmp_path / "unsaved_ax"
        self.edits.mkdir()
        # A tab without a project keeps its alignments and stretches in the global.ax of the folder the program was
        # started from: in the project's folder that can be the user's own.
        (tmp_path / "started_from").mkdir()
        monkeypatch.chdir(tmp_path / "started_from")
        monkeypatch.setattr(QtWidgets.QMessageBox, "information", lambda *a, **k: self.told.append(a[2]))
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.resize(1100, 700)
        self.tabs.show()
        self.new_tab()

    def new_tab(self):
        self.pt = PT.ProjectTab("layers-qc", self.tabs)
        self.pt._unsaved_ax_dir = str(self.edits)     # (never the folder of the user's own unsaved projects)
        self.tabs.addTab(self.pt, "x")
        self.tabs.setCurrentWidget(self.pt)
        _TABS.append((self.tabs, self.pt))
        return self.pt

    @property
    def L(self):
        return self.pt.viewer_layers()

    def pump(self, sec, until=None):
        t = time.time()
        while time.time() - t < sec:
            self.qapp.processEvents()
            if until is not None and until():
                return True
            time.sleep(0.005)
        return until() if until is not None else True

    def viewers(self):
        return {os.path.basename(LD.image_of(v)): v for v in self.pt._tab_viewers() if LD.image_of(v)}

    def loaded(self, *names):
        """Wait until these images, and their layers, are on screen."""
        assert self.pump(30, lambda: not self.pt._load_busy and sorted(self.viewers()) == sorted(names)
                         and all(v._image is not None for v in self.viewers().values())), self.viewers()
        self.settled()

    def settled(self):
        self.pump(0.05)
        assert self.pump(60, lambda: not self.pt.__dict__.get("_viewer_layers") or not self.L._jobs)
        self.pump(0.05)

    def open(self, *paths, batch=10):
        self.pt.open_image_paths([str(p) for p in paths], batch)
        self.loaded(*[os.path.basename(str(p)) for p in paths[:batch]])
        return [self.viewers()[os.path.basename(str(p))] for p in paths[:batch]]

    def add(self, main, *layers, opacity=None):
        """Files over an image, all of them on screen, with those that were (CanoPie shows the first of them alone:
        test_only_the_layer_chosen_is_drawn_and_read)."""
        was = [VL.layer_key(x) for x in self.L.layers(str(main)) if x["visible"]]
        self.L.add_and_tell(str(main), [str(p) for p in layers])
        for key in was + [VL.norm(p) for p in reversed(layers)]:
            if self.L.layer(str(main), key) is not None:
                self.L.set_visible(str(main), key, True)
        for p in layers if opacity is not None else ():
            self.L.set_opacity(str(main), VL.norm(p), opacity)
        self.settled()

    def picture(self, viewer):
        """What the viewer shows, (h, w, 3), without its bars."""
        for bar in viewer.findChildren(QtWidgets.QWidget):
            if bar.parent() is viewer and bar is not viewer.viewport() and not isinstance(bar, QtWidgets.QScrollBar):
                bar.hide()
        img = viewer.viewport().grab().toImage().convertToFormat(QtGui.QImage.Format_RGB888)
        a = np.frombuffer(img.constBits().asstring(img.byteCount()), np.uint8).reshape(img.height(), img.bytesPerLine())
        return a[:, :3 * img.width()].reshape(img.height(), img.width(), 3).astype(int)

    def with_and_without(self, viewer):
        """The view with its layers and without them."""
        with_ = self.picture(viewer)
        for it in viewer.layer_items.values():
            it.setVisible(False)
        without = self.picture(viewer)
        for it in viewer.layer_items.values():
            it.setVisible(True)
        return with_, without


@pytest.fixture
def screen(qapp, monkeypatch, tmp_path, own_settings):
    s = Screen(qapp, monkeypatch, tmp_path)
    yield s
    for _tabs, pt in _TABS:
        L = pt.__dict__.get("_viewer_layers")
        if L is not None:
            if L.window is not None:
                L.window.close()
            L.close()
        for attr in ("_poly_idle_timer", "_autosave_timer"):
            t = getattr(pt, attr, None)
            if t is not None:
                t.stop()
    s.tabs.hide()


def zoom_in(viewer, times=4.0):
    viewer.set_zoom_factor(viewer.current_zoom_factor() * times)


# ---------------- place and colours ----------------
def test_a_layer_of_the_same_picture_cannot_be_seen(screen, tmp_path):
    main, same = textured(tmp_path / "main.tif"), textured(tmp_path / "same.tif")
    other = textured(tmp_path / "other.tif", 50, 40, 0.5, 200, 150, invert=True)
    v, = screen.open(main)
    screen.add(main, same, opacity=1.0)
    assert list(v.layer_items) == [VL.norm(same)] and not screen.told
    for times in (1.0, 6.0):
        zoom_in(v, times)
        screen.settled()
        a, b = screen.with_and_without(v)
        assert b.std() > 20                                 # (there is a picture)
        assert np.percentile(np.abs(a - b), 99) <= (12 if times == 1.0 else 2), times
    # ... and one that differs is seen
    screen.add(main, other, opacity=1.0)
    v.fit_to_window()
    a, b = screen.with_and_without(v)
    assert 0.02 < (np.abs(a - b).max(axis=2) > 60).mean() < 0.3


@pytest.mark.parametrize("scope", ["single", "group"])
def test_a_layer_follows_the_edits_of_the_image_under_it(screen, tmp_path, scope):
    """After the Image Editor, as edit_image_viewer refreshes: this viewer alone, or the root loaded again."""
    main, same = textured(tmp_path / "main.tif"), textured(tmp_path / "same.tif")
    screen.open(main)
    (tmp_path / "project").mkdir()
    screen.pt.project_folder = str(tmp_path / "project")
    screen.add(main, same, opacity=1.0)
    ax = {"crop_rect": {"x": 60, "y": 40, "width": 400, "height": 300}, "crop_rect_ref_size": {"w": W, "h": H},
          "rotate": 90}
    screen.pt._write_json_safely(screen.pt._ax_path_for(main), ax)
    screen.pt.invalidate_caches_for_file(main)
    if scope == "single":
        screen.pt.refresh_single_viewer(screen.viewers()["main.tif"], reapply_mods=True, preserve_view=True)
    else:
        screen.pt.refresh_viewer(root_name=screen.pt.get_current_root_name())
    screen.loaded("main.tif")
    v = screen.viewers()["main.tif"]
    pm = v._image.pixmap()
    assert (pm.width(), pm.height()) == (300, 400)
    assert list(v.layer_items) == [VL.norm(same)]
    zoom_in(v, 5.0)
    a, b = screen.with_and_without(v)
    assert b.std() > 20 and np.percentile(np.abs(a - b), 99) <= 2


def test_a_layer_lies_right_on_a_reduced_picture(screen, tmp_path, monkeypatch):
    """A large image is shown as a smaller copy: the layer covers the same ground."""
    monkeypatch.setattr(PT, "_PREVIEW_MAX_PIXELS", 60_000)
    kw = dict(tile=(64, 64), compression="deflate")
    main, same = textured(tmp_path / "main.tif", **kw), textured(tmp_path / "same.tif", **kw)
    part = textured(tmp_path / "part.tif", 75.0, 60.0, 0.25, 300, 240, invert=True)      # (m)
    v, = screen.open(main)
    k = v._image.pixmap().width() / float(W)
    assert k < 0.8
    screen.add(main, same, part)
    whole = v._image.sceneBoundingRect()
    r = v.layer_items[VL.norm(same)].sceneBoundingRect()
    assert max(abs(r.x() - whole.x()), abs(r.y() - whole.y()), abs(r.width() - whole.width()),
               abs(r.height() - whole.height())) < 0.05
    r = v.layer_items[VL.norm(part)].sceneBoundingRect()
    ky = v._image.pixmap().height() / float(H)
    want = (75.0 / PX * k, 60.0 / PX * ky, 75.0 / PX * k, 60.0 / PX * ky)
    assert (r.x(), r.y(), r.width(), r.height()) == pytest.approx(want, abs=0.05)


def test_a_viewer_alignment_places_the_layer(screen, tmp_path):
    main, layer = textured(tmp_path / "main.tif"), textured(tmp_path / "layer.tif")
    v, = screen.open(main)
    screen.add(main, layer)
    at = lambda: v.layer_items[VL.norm(layer)].sceneBoundingRect().topLeft()
    assert (at().x(), at().y()) == pytest.approx((0, 0), abs=0.05)
    # pixel (x, y) of the main image is (x - 30, y + 20) of the layer
    screen.pt.apply_view_alignment(main, {layer: {"M": [[1, 0, -30.0], [0, 1, 20.0]]}})
    screen.settled()
    assert (at().x(), at().y()) == pytest.approx((30, 0), abs=0.05)       # (its first 20 rows are over the edge)
    assert "viewer alignment" in screen.L.said(main, screen.L.layers(main)[0])[0]
    screen.pt.clear_view_alignment(v)
    screen.settled()
    assert (at().x(), at().y()) == pytest.approx((0, 0), abs=0.05)


def test_a_project_loaded_again_has_the_layers_its_file_has_now(screen, tmp_path, monkeypatch):
    """The project is open in two tabs: what is changed in one of them is in the other when it is loaded there again."""
    main = textured(tmp_path / "main.tif")
    a, b = (textured(tmp_path / f"{n}.tif", 10, 10, 1.0, 100, 90, seed=i) for i, n in enumerate("ab"))
    one = tmp_path / "one"
    screen.open(main)
    screen.add(main, a)
    save_in(screen, one, monkeypatch)
    first, other = screen.pt, screen.new_tab()
    other.load_project(str(one))
    screen.loaded("main.tif")
    screen.add(main, b)
    screen.L.remove(main, [VL.norm(a)])
    assert listed(one) == {"main.tif": ["b.tif"]}
    screen.pt = first
    screen.tabs.setCurrentWidget(first)
    first.load_project(str(one))
    screen.loaded("main.tif")
    assert [os.path.basename(x["path"]) for x in screen.L.layers(main)] == ["b.tif"]
    assert list(screen.viewers()["main.tif"].layer_items) == [VL.norm(b)]


def aligned_in(folder):
    """The names of the images the alignments in a folder's global.ax refer to."""
    sets = json.loads((folder / "global.ax").read_text(encoding="utf-8"))["view_alignment"]["sets"]
    return sorted(os.path.basename(s["reference"]) for s in sets.values())


def shifted(reference, target, dx):
    return {"reference": str(reference), "root": "a", "enabled": True, "targets": {str(target): {"M": [[1, 0, dx], [0, 1, 0.0]]}}}


def test_an_alignment_made_before_the_first_save_goes_into_the_project(screen, tmp_path, monkeypatch):
    """Images are opened, aligned and laid over each other, and only then saved: the place of the layer comes back."""
    main, layer = textured(tmp_path / "main.tif"), textured(tmp_path / "layer.tif")
    # what an unsaved tab reads is shared: it has the alignments of images that are not in this project ...
    with open("global.ax", "w", encoding="utf-8") as f:
        json.dump({"view_alignment": {"sets": {"a_1": shifted("not_here.tif", "not_here_2.tif", 5.0)}}}, f)
    one, two = tmp_path / "one", tmp_path / "two"
    two.mkdir()                                          # ... and a folder can have some already: of others, and older ones
    (two / "global.ax").write_text(json.dumps({"kept": 1, "view_alignment": {"sets": {
        "a_2": shifted("more.tif", "more_2.tif", 7.0), "a_3": shifted(main, layer, -90.0)}}}), encoding="utf-8")
    screen.open(main)
    screen.add(main, layer)
    screen.pt.apply_view_alignment(str(main), {str(layer): {"M": [[1, 0, -30.0], [0, 1, 0.0]]}})
    screen.settled()
    save_in(screen, one, monkeypatch)
    save_in(screen, two, monkeypatch)
    assert aligned_in(one) == ["main.tif"] and aligned_in(two) == ["main.tif", "more.tif"]
    assert json.loads((two / "global.ax").read_text(encoding="utf-8"))["kept"] == 1
    for folder in (one, two):
        screen.new_tab().load_project(str(folder))
        screen.loaded("main.tif")
        at = screen.viewers()["main.tif"].layer_items[VL.norm(layer)].sceneBoundingRect().x()
        assert at == pytest.approx(30, abs=0.05), folder.name


def test_a_project_brings_its_own_alignments_into_a_tab_that_had_another(screen, tmp_path, monkeypatch):
    """They were read once a tab: loaded after another project, this one lost its own, on screen and then in its file."""
    chosen = []
    monkeypatch.setattr(QtWidgets.QFileDialog, "getExistingDirectory", lambda *a, **k: chosen[-1])
    made = {}
    for name, dx in (("one", 30.0), ("two", 50.0)):
        folder, main, layer = tmp_path / name, textured(tmp_path / f"{name}.tif"), textured(tmp_path / f"{name}_on_it.tif")
        folder.mkdir()
        chosen.append(str(folder))
        screen.new_tab()
        screen.open(main)
        screen.pt.save_project()
        screen.loaded(f"{name}.tif")
        screen.add(main, layer)
        screen.pt.apply_view_alignment(str(main), {str(layer): {"M": [[1, 0, -dx], [0, 1, 0.0]]}})
        screen.settled()
        made[name] = str(folder), main, layer
    pt = screen.new_tab()

    def at(name):
        """How far to the right the project's layer lies when it is loaded in this tab."""
        folder, _main, layer = made[name]
        pt.load_project(folder)
        screen.loaded(f"{name}.tif")
        return screen.viewers()[f"{name}.tif"].layer_items[VL.norm(layer)].sceneBoundingRect().x()
    assert [at("one"), at("two"), at("one")] == pytest.approx([30, 50, 30], abs=0.05)
    at("two")
    more = textured(tmp_path / "more.tif")
    pt.apply_view_alignment(str(more), {str(tmp_path / "more_2.tif"): {"M": [[1, 0, 1.0], [0, 1, 1.0]]}})
    assert aligned_in(tmp_path / "two") == ["more.tif", "two.tif"]


def test_the_stretch_of_the_layers_own_window_is_followed(screen, tmp_path):
    """The layer is another image of the project: darkened in its own window, it is darker as a layer too."""
    main, layer = textured(tmp_path / "main.tif", seed=2), textured(tmp_path / "layer.tif")
    v, own = screen.open(main, layer)
    if LD.image_of(v) != main:
        v, own = own, v
    screen.add(main, layer, opacity=1.0)

    def bright(viewer):
        return screen.picture(viewer)[100:-100, 100:-100].mean()
    before = bright(v)
    assert before == pytest.approx(bright(own), abs=12)
    params = PT._StretchParams(mode="absolute", min_val=0.0, max_val=1000.0, scope="viewer")
    screen.pt._on_viewer_stretch_applied(params, own, screen.pt.get_current_root_name())
    screen.pump(0.4)
    screen.settled()
    assert bright(own) < 0.5 * before
    assert bright(v) == pytest.approx(bright(own), abs=12)


# ---------------- the active layer: its stretch and its bands ----------------
def middle(screen, viewer):
    return screen.picture(viewer)[100:-100, 100:-100].mean()


def drag(slider, value):
    """The handle of a slider drawn there and let go."""
    slider.setSliderDown(True)
    for x in np.linspace(slider.value(), value, 5):
        slider.setValue(int(x))
    slider.setSliderDown(False)


def test_the_stretch_bar_acts_on_the_layer_on_top(screen, tmp_path):
    main, a, b = (textured(tmp_path / f"{n}.tif", seed=i) for i, n in enumerate(("main", "a", "b")))
    v, = screen.open(main)
    bar, title = v._stretchbar, lambda: v._stretchbar._title.text()
    assert v.bar_target is None and title() == "Stretch:"
    screen.add(main, a, b, opacity=1.0)
    look = lambda p: next(x for x in screen.L.layers(main) if VL.layer_key(x) == VL.norm(p)).get("stretch")
    assert v.bar_target.key == VL.norm(a) and title() == "a.tif:" and bar.property("layer")
    before, own = middle(screen, v), getattr(v, "stretch_params", None)
    lo, hi = v.bar_target.limits()
    assert 0 <= lo < 40 and 215 < hi <= 255 and bar._lbl_vals.text() == f"{lo:.0f} – {hi:.0f}"
    drag(bar._slider_max, 300)                                 # darkest to a third of the range: brighter
    screen.settled()
    got = look(a)["auto"]
    assert got["mode"] == "absolute" and max(got["hi"]) == pytest.approx(0.3 * 255, abs=3) and look(b) is None
    assert middle(screen, v) > before + 40 and getattr(v, "stretch_params", None) is own
    item = v.layer_items[VL.norm(a)]
    assert not item.base.quick and max(item.base.limits[1]) == pytest.approx(max(got["hi"]))
    bar._btn_auto.click()
    screen.settled()
    assert look(a) is None and middle(screen, v) == pytest.approx(before, abs=1)
    # the layer under it when this one is hidden; the image itself when it is chosen
    screen.L.set_visible(main, VL.norm(a), False)
    screen.settled()
    assert v.bar_target.key == VL.norm(b) and title() == "b.tif:"
    screen.L.activate(main, None)
    screen.pump(0.1)
    assert v.bar_target is None and title() == "Image:" and not bar.property("layer")
    drag(bar._slider_max, 300)
    screen.settled()
    assert v.stretch_params.mode == "absolute" and v.stretch_params.max_val == pytest.approx(0.3 * 255, abs=3)
    assert look(a) is None and look(b) is None
    screen.L.remove(main, [VL.norm(a), VL.norm(b)])
    screen.settled()
    assert v.bar_target is None and title() == "Stretch:"


def stack(path, n=6, dtype=np.float32, **kw):
    """`n` bands, each 100 brighter than the one before it, with their own pattern."""
    yy, xx = np.mgrid[0:H, 0:W]
    v = np.dstack([100 * i + 40 * np.sin(xx / (5.0 + i)) + 40 * np.cos(yy / (9.0 - i)) + 90 for i in range(n)])
    return write(path, v.astype(dtype), X0, Y0, PX, photometric="minisblack", planarconfig="contig", **kw), v


def test_the_bands_of_a_layer(screen, tmp_path, monkeypatch):
    main, (layer, values) = textured(tmp_path / "main.tif"), stack(tmp_path / "stack.tif")
    v, = screen.open(main)
    shown = lambda bar: [b.text() for b in bar._buttons_by_band.values()]
    assert shown(v._bandbar) == ["1", "2", "3"]
    screen.add(main, layer, opacity=1.0)
    bar, item = v._bandbar, v.layer_items[VL.norm(layer)]
    assert shown(bar) == list("123456") and bar._composite_btn.isChecked() and tuple(item.base.bands) == (0, 1, 2)
    asked = []
    v.band_selected.connect(asked.append)
    bar._buttons_by_band[4].click()
    screen.settled()
    x, = screen.L.layers(main)
    assert x["bands"] == [4] and item.base.bands == [4] and v._bandbar._buttons_by_band[4].isChecked() and not asked
    assert item.base.range == (pytest.approx(values[..., 4].min(), abs=2), pytest.approx(values[..., 4].max(), abs=2))
    a = screen.picture(v)[200:400, 300:500]
    assert (a[..., 0] == a[..., 1]).all() and a.std() > 20
    # each band keeps the stretch it was left with
    drag(v._stretchbar._slider_max, 500)
    screen.settled()
    v._bandbar._buttons_by_band[1].click()
    screen.settled()
    assert item.base.bands == [1] and item.base.limits[1][0] > 0.9 * item.base.range[1]
    v._bandbar._buttons_by_band[4].click()
    screen.settled()
    lo, hi = item.base.range
    assert item.base.limits[1][0] == pytest.approx((lo + hi) / 2, abs=1)
    v._bandbar._composite_btn.click()
    screen.settled()
    assert "bands" not in x and tuple(item.base.bands) == (0, 1, 2) and set(x["stretch"]) == {"4"}
    # kept with the project
    save_in(screen, tmp_path / "one", monkeypatch)
    screen.L.set_look(main, VL.norm(layer), bands=[5, 3, 0], stretch={"mode": "stddev", "k": 2.0})
    screen.pump(1.0)
    screen.new_tab().load_project(str(tmp_path / "one"))
    screen.loaded("main.tif")
    base = screen.viewers()["main.tif"].layer_items[VL.norm(layer)].base
    assert base.bands == [5, 3, 0] and base.stretch == {"mode": "stddev", "k": 2.0}


def test_the_stretch_window_works_on_the_layer(screen, tmp_path, monkeypatch):
    main, (layer, values) = textured(tmp_path / "main.tif"), stack(tmp_path / "stack.tif", dtype=np.uint16)
    v, = screen.open(main)
    screen.add(main, layer, opacity=1.0)
    x, item, seen = screen.L.layers(main)[0], v.layer_items[VL.norm(layer)], []

    def window(use):
        """What the user does in the window."""
        def exec_(dlg):
            seen.append(dlg)
            assert "stack.tif" in dlg.windowTitle() and dlg._btn_reset_root.isHidden()
            # (its own six bands, then those of the image: test_layer_composites)
            assert [dlg.cb_r.itemData(i) for i in range(6)] == list(range(6)) and dlg.cb_r.itemData(6) >= dlg.OTHERS
            return use(dlg)
        monkeypatch.setattr(PT.ImageStretchDialog, "exec_", exec_)
        screen.pt.open_stretch_dialog(v, screen.pt.get_current_root_name())
        screen.settled()

    def other_bands(dlg):
        for combo, b in ((dlg.cb_r, 5), (dlg.cb_g, 2), (dlg.cb_b, 0)):
            combo.setCurrentIndex(combo.findData(b))
        dlg.cb_r.activated.emit(dlg.cb_r.currentIndex())       # (picked by hand: it is an RGB composite now)
        assert dlg.cb_disp_mode.currentData() == "rgb"
        screen.pump(0.3)
        screen.settled()
        assert item.base.bands == [5, 2, 0]                    # (at once, before OK)
        return done[0]
    done = [QtWidgets.QDialog.Rejected]
    window(other_bands)
    assert "bands" not in x and "stretch" not in x and tuple(item.base.bands) == (0, 1, 2)      # Cancel puts it back
    done[0] = QtWidgets.QDialog.Accepted
    window(other_bands)
    assert x["bands"] == [5, 2, 0] and x["stretch"] == {"5,2,0": {"mode": "percentile", "low": 0.5, "high": 99.5}}

    def fixed(dlg):
        assert dlg.cb_disp_mode.currentData() == "rgb" and [c.currentData() for c in (dlg.cb_r, dlg.cb_g, dlg.cb_b)] == [5, 2, 0]
        assert dlg.sp_min_ch[0].value() == pytest.approx(values[..., 5].min(), abs=3)
        dlg.mode_abs.setChecked(True)
        dlg.cb_perch.setChecked(True)
        for i, hi in enumerate((700, 400, 200)):
            dlg.sp_max_ch[i].setValue(hi)
        return QtWidgets.QDialog.Accepted
    window(fixed)
    assert x["stretch"]["5,2,0"]["hi"] == [700, 400, 200] and item.base.limits[1].tolist() == [700, 400, 200]
    assert getattr(getattr(v, "stretch_params", None), "mode", None) != "absolute"              # (not the image's)
    window(lambda dlg: dlg._btn_reset_img.click() or QtWidgets.QDialog.Accepted)
    assert "bands" not in x and "stretch" not in x


def test_stretch_to_view_of_a_layer(screen, tmp_path):
    """By the part on screen: the layer is dark in one half and bright in the other."""
    v = np.full((H, W), 20.0)
    v[:, W // 2:] = 200.0
    rng = np.random.default_rng(3)
    main = textured(tmp_path / "main.tif")
    layer = write(tmp_path / "halves.tif", (v + rng.uniform(0, 10, v.shape)).astype(np.float32), X0, Y0, PX)
    view, = screen.open(main)
    screen.add(main, layer)
    zoom_in(view, 4.0)
    for at, lo, hi in ((0.2, 20, 30), (0.8, 200, 210)):
        view.centerOn(at * view._image.pixmap().width(), 0.5 * view._image.pixmap().height())
        screen.settled()
        view._stretchbar._btn_view.click()
        assert screen.pump(5, lambda: (screen.L.layers(main)[0].get("stretch") or {}).get("auto", {}).get("lo", [0])[0]
                           == pytest.approx(lo, abs=0.5))
        assert screen.L.layers(main)[0]["stretch"]["auto"]["hi"][0] == pytest.approx(hi, abs=0.5)


def test_zoomed_in_a_layer_is_as_fine_as_its_file(screen, tmp_path, monkeypatch):
    """Its picture has some of the pixels of the file; the part on screen is read again with all it can show."""
    monkeypatch.setattr(VL, "MAX_PIXELS", 30_000)
    main = textured(tmp_path / "main.tif")
    px, n = 0.1, 1200                                          # 10 cm over 50 cm
    yy, xx = np.mgrid[0:n, 0:n]
    v8 = np.where((xx // 5 + yy // 5) % 2, 230, 25).astype(np.uint8)            # a chessboard of 50 cm
    layer = write(tmp_path / "fine.tif", np.dstack([v8] * 3), X0 + 60, Y0 - 50, px)
    v, = screen.open(main)
    screen.add(main, layer, opacity=1.0)
    item = v.layer_items[VL.norm(layer)]
    assert item.base.fine > 1.0 and not item.base.whole_detail and item.part is None
    screen.L.set_look(main, VL.norm(layer), stretch={"mode": "absolute", "lo": [0.0], "hi": [255.0]})
    v.set_zoom_factor(10.0 / v.transform().m11() * v.current_zoom_factor())     # 10 screen pixels for one of the image
    at = lambda x, y: (v.centerOn(x, y), screen.pump(0.3), screen.settled(), screen.pump(20, lambda: not screen.L._parts))
    at((60 + 40) / PX, (50 + 30) / PX)
    x0, _y0, x1, _y1 = item.seen_in(v)
    assert item.part is not None and item.part.whole_detail and item.part.box.width() < 1.3 * (x1 - x0) < item.base.box.width()

    def board():
        """Is the chessboard on screen, and in its place? (middles of its squares)"""
        x0, y0, x1, y1 = item.seen_in(v)
        x, y = np.meshgrid(np.arange(np.ceil(x0) + 1, np.floor(x1) - 1), np.arange(np.ceil(y0) + 1, np.floor(y1) - 1))
        want = np.where((x + y) % 2, 230, 25)                  # (the image's pixels are the squares)
        to = item.sceneTransform() * v.viewportTransform()
        pts = [to.map(a + 0.5, b + 0.5) for a, b in zip(x.ravel(), y.ravel())]
        img = screen.picture(v)
        got = np.array([img[int(q), int(p), 1] if 60 < p < img.shape[1] - 60 and 60 < q < img.shape[0] - 60 else -1
                        for p, q in pts]).reshape(want.shape)
        in_ = got >= 0
        assert in_.sum() > 300
        return np.abs(got - want)[in_].max()
    assert board() <= 2
    was = item.part
    v.centerOn((60 + 43) / PX, (50 + 32) / PX)                 # a small move: what was read around it is shown
    screen.pump(0.3)
    assert item.part is was and board() <= 2
    at((60 + 80) / PX, (50 + 80) / PX)
    assert item.part is not was and board() <= 2
    # another stretch: both are drawn again, without the file
    monkeypatch.setattr(VL, "_read_file", lambda *a: pytest.fail("the file is read"))
    drag(v._stretchbar._slider_max, 800)
    screen.settled()
    assert item.part.limits[1][0] == item.base.limits[1][0] < 230 and not item.part.quick
    v.fit_to_window()
    zoom_in(v, 0.4)
    screen.pump(0.4)
    assert item.part is None


def test_a_small_move_of_the_view_reads_nothing_again(screen, tmp_path, monkeypatch):
    """At no zoom: every other pixel of a file can be a little coarser than the screen, and is all that is to be had."""
    monkeypatch.setattr(VL, "MAX_PIXELS", 30_000)
    main = textured(tmp_path / "main.tif")
    layer = textured(tmp_path / "fine.tif", 60, 50, 0.1, 1200, 1200, seed=3)               # (10 cm over 50 cm)
    v, = screen.open(main)
    screen.add(main, layer, opacity=1.0)
    item, reads, real = v.layer_items[VL.norm(layer)], [], LD.ViewerLayers._read_part
    monkeypatch.setattr(LD.ViewerLayers, "_read_part", lambda self, *a: (reads.append(a[4]), real(self, *a))[1])
    calm = lambda: (screen.pump(0.35), screen.settled(), screen.pump(20, lambda: not screen.L._parts))
    for wide in (0.6, 0.8, 1.1):                               # screen pixels for one of the file
        v.scale(*[wide * 5 / v.transform().m11()] * 2)
        v.centerOn((60 + 60) / PX, (50 + 60) / PX)
        screen.L.view_moved(v)
        calm()
        assert item.part is not None and reads, wide
        del reads[:]
        for d in (5, -5):
            v.horizontalScrollBar().setValue(v.horizontalScrollBar().value() + d)
            screen.L.view_moved(v)
            calm()
        assert not reads, wide


@pytest.mark.parametrize("most", [10 ** 6, 2000])
def test_a_file_can_be_replaced_when_it_was_read(screen, tmp_path, monkeypatch, most):
    """Not compressed, of one band: read whole, and every few pixels of it. (Windows refuses it while a file is in use.)"""
    monkeypatch.setattr(VL, "MAX_PIXELS", most)
    main, one = textured(tmp_path / "main.tif"), tmp_path / "one.tif"
    maps = [np.random.default_rng(i).integers(1, 250, (90, 100)).astype(np.uint8) for i in range(2)]
    write(one, maps[0], X0 + 10, Y0 - 10, 1.0)
    v, = screen.open(main)
    screen.add(main, one)
    assert screen.pump(10, lambda: not screen.L._open)         # (closed when nothing was read for a while)
    write(one, maps[1], X0 + 10, Y0 - 10, 1.0)
    os.utime(one, (1e9, 1e9))
    screen.L.reload(main)
    screen.settled()
    got = screen.L.values_of(v.layer_items[VL.norm(str(one))].base).arr[:, :, 0]
    k = 90 // len(got)
    assert k == (1 if most > 2000 else 2) and any((got == maps[1][i::k, i::k]).all() for i in range(k))


# ---------------- the list ----------------
def test_the_lines_of_the_list_are_chosen_and_drawn_to_their_place(screen, tmp_path, monkeypatch):
    from PyQt5.QtTest import QTest
    main = textured(tmp_path / "main.tif")
    layers = [textured(tmp_path / f"{n}.tif", 10, 10, 1.0, 100, 90, seed=i) for i, n in enumerate("abc")]
    v, = screen.open(main)
    screen.add(main, *layers)
    box = v._layers_panel.section("Added layers")
    names = lambda: [w.tick.text() for w in box._lines]
    line = lambda name: next(w for w in box._lines if w.tick.text() == name)
    active = lambda: [w.tick.text() for w in box._lines if w.active]
    drawn = lambda: [os.path.basename(k) for k in sorted(v.layer_items, key=lambda k: -v.layer_items[k].zValue())]
    assert names() == ["a.tif", "b.tif", "c.tif", "main.tif"] and active() == ["a.tif"]
    name_of = lambda w: QtCore.QPoint(w.tick.width() // 2, w.height() // 2)

    def press(name, *ctrl):
        QTest.mouseClick(line(name).tick, QtCore.Qt.LeftButton, *ctrl, pos=name_of(line(name)))
        screen.settled()
    # with Ctrl: the stretch and the bands act on it, and what is on screen stays
    press("c.tif", QtCore.Qt.ControlModifier)
    assert active() == ["c.tif"] and v.bar_target.key == VL.norm(layers[2]) and drawn() == ["a.tif", "b.tif", "c.tif"]
    press("main.tif", QtCore.Qt.ControlModifier)
    assert active() == ["main.tif"] and v.bar_target is None and drawn() == ["a.tif", "b.tif", "c.tif"]
    # without: that one alone, or the image alone
    press("b.tif")
    assert active() == ["b.tif"] and drawn() == ["b.tif"] and [w.tick.isChecked() for w in box._lines[:3]] == [False, True, False]
    press("main.tif")
    assert active() == ["main.tif"] and not drawn() and v.bar_target is None
    screen.L.set_visible(main, None, True)
    screen.settled()
    assert drawn() == ["a.tif", "b.tif", "c.tif"]
    # its box hides it
    QTest.mouseClick(line("b.tif").tick, QtCore.Qt.LeftButton, pos=QtCore.QPoint(8, line("b.tif").height() // 2))
    screen.pump(0.1)
    assert not screen.L.layers(main)[1]["visible"] and drawn() == ["a.tif", "c.tif"]
    screen.L.set_visible(main, VL.norm(layers[1]), True)
    screen.settled()
    # c is drawn over a: to the top of the list
    w = line("c.tif")
    to = lambda y: w.tick.mapFromGlobal(box.mapToGlobal(QtCore.QPoint(40, y)))
    QTest.mousePress(w.tick, QtCore.Qt.LeftButton, pos=name_of(w))
    screen.pump(0.1)
    assert len(drawn()) == 3                                  # (one that is drawn elsewhere is not chosen)
    for y in np.linspace(w.geometry().center().y(), line("a.tif").geometry().top(), 12):
        e = QtGui.QMouseEvent(QtCore.QEvent.MouseMove, QtCore.QPointF(to(int(y))), QtCore.QPointF(w.tick.mapToGlobal(to(int(y)))),
                              QtCore.Qt.NoButton, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
        QtWidgets.QApplication.sendEvent(w.tick, e)
        screen.pump(0.02)
    assert names() == ["c.tif", "a.tif", "b.tif", "main.tif"] and drawn() == ["a.tif", "b.tif", "c.tif"]
    QTest.mouseRelease(w.tick, QtCore.Qt.LeftButton, pos=to(0))
    screen.pump(0.1)
    assert drawn() == ["c.tif", "a.tif", "b.tif"] == [os.path.basename(x["path"]) for x in screen.L.layers(main)]
    assert active() == ["b.tif"]
    # its menu
    menu = screen.L.menu_of(v, main, VL.norm(layers[0]))
    acts = {a.text(): a for a in menu.actions()}
    assert active() == ["a.tif"] and acts["Up"].isEnabled() and acts["Stretch this layer…"].isEnabled()
    acts["To the bottom"].trigger()
    screen.pump(0.1)
    assert names() == ["c.tif", "b.tif", "a.tif", "main.tif"]
    assert not {a.text(): a for a in screen.L.menu_of(v, main, VL.norm(layers[0])).actions()}["Down"].isEnabled()
    acts["Remove this layer"].trigger()
    screen.settled()
    assert names() == ["c.tif", "b.tif", "main.tif"] and active() == ["c.tif"]
    # what needs a layer on screen puts it there
    press("c.tif")
    opened = []
    monkeypatch.setattr(LD.LayerLook, "open_window", lambda self: opened.append(self.key))
    acts = {a.text(): a for a in screen.L.menu_of(v, main, VL.norm(layers[1])).actions()}
    assert drawn() == ["c.tif"] and all(acts[t].isEnabled() for t in ("Stretch this layer…", "Align to this image…"))
    acts["Stretch this layer…"].trigger()
    screen.settled()
    assert opened == [VL.norm(layers[1])] and drawn() == ["b.tif"]
    acts = {a.text(): a for a in screen.L.menu_of(v, main, VL.norm(layers[2])).actions()}
    acts["Place by hand…"].trigger()
    screen.settled()
    assert screen.L.hand.key == VL.norm(layers[2]) and drawn() == ["c.tif"]
    screen.L.hand.cancel()


def watch_files(monkeypatch):
    """The names of the files that are looked at for the layers, in any way."""
    seen = set()
    for where, name, at in ((VL, "find_file", None), (VL, "georef", 0), (VL, "projection", 0), (VL, "place", 2),
                            (VL, "_read_file", 0), (LD.CF, "_mtime", 0), (LD.CF, "file_band_count", 0),
                            (LD.CF, "_probe", 0)):
        def watched(*a, _real=getattr(where, name), _at=at, **k):
            seen.add(os.path.basename(str(a[0]["path"] if _at is None else a[_at])))
            return _real(*a, **k)
        monkeypatch.setattr(where, name, watched)
    return seen


def test_only_the_layer_chosen_is_drawn_and_read(screen, tmp_path, monkeypatch):
    """Nathan, 2026-12-29: five mosaics on the web laid over a sixth were all read, at each move of the view too."""
    main = textured(tmp_path / "main.tif")
    layers = [textured(tmp_path / f"{n}.tif", 10, 10, 1.0, 100, 90, seed=i) for i, n in enumerate("abcd")]
    v, = screen.open(main)
    seen = watch_files(monkeypatch)
    ours = lambda: {n for n in seen if n != "main.tif"}
    drawn = lambda: [os.path.basename(k) for k in v.layer_items]
    boxes = lambda: [w.tick.isChecked() for w in v._layers_panel.section("Added layers")._lines[:-1]]
    screen.L.add_and_tell(main, layers)
    screen.settled()
    assert drawn() == ["a.tif"] and boxes() == [True, False, False, False] and ours() == {"a.tif"} and not screen.told
    assert v.bar_target.key == VL.norm(layers[0])
    # neither the lists, nor a view that moves, nor the root loaded again looks at the others
    v._zoombar._layers_menu.aboutToShow.emit()
    screen.pt.open_layers_window(v)
    zoom_in(v, 6.0)
    screen.pump(0.4)
    screen.pt.refresh_viewer()
    screen.loaded("main.tif")
    v = screen.viewers()["main.tif"]
    assert drawn() == ["a.tif"] and ours() == {"a.tif"}
    w = screen.L.window
    assert [w.tree.topLevelItem(i).text(w.PROJECTION) for i in (0, 1)] == [VL.projection(layers[0]), "read when it is shown"]
    # another one is chosen: it takes the place of the first
    screen.L.select(main, VL.norm(layers[2]))
    screen.settled()
    assert drawn() == ["c.tif"] and boxes() == [False, False, True, False] and ours() == {"a.tif", "c.tif"}
    # files added later: the first of them, also when it is a layer already
    more = textured(tmp_path / "e.tif", 20, 10, 1.0, 100, 90, seed=9)
    screen.L.add_and_tell(main, [more, layers[3]])
    screen.settled()
    assert drawn() == ["e.tif"] and "d.tif" not in seen
    screen.L.add_and_tell(main, [layers[1], main])
    screen.settled()
    assert drawn() == ["b.tif"] and len(screen.L.layers(main)) == 5 and len(screen.told) == 1      # (main: the image itself)
    # the boxes: several at once, and they stay so with the project
    screen.L.set_visible(main, VL.norm(more), True)
    screen.settled()
    assert sorted(drawn()) == ["b.tif", "e.tif"] and v.bar_target.key == VL.norm(more)
    w.close()


def test_a_layer_seen_before_is_there_at_once(screen, tmp_path, monkeypatch):
    """Going from one date to another and back: no file is read again, zoomed in too, and nothing is waited for."""
    kw = dict(px=0.05)
    main = textured(tmp_path / "main.tif", **kw)
    a, b = (textured(tmp_path / f"{n}.tif", seed=i, **kw) for i, n in enumerate("ab"))
    monkeypatch.setattr(VL, "MAX_PIXELS", 20_000)
    v, = screen.open(main)
    screen.L.add_and_tell(main, [a, b])
    screen.settled()
    zoom_in(v, 5.0)
    fine = lambda key: v.layer_items[key].part is not None and not screen.L._parts and not screen.L._sharp.isActive()
    for p in (a, b):
        screen.L.select(main, VL.norm(p))
        assert screen.pump(20, lambda: VL.norm(p) in v.layer_items and fine(VL.norm(p))), p
    reads = []
    for name in ("sample", "_read_file"):
        monkeypatch.setattr(VL, name, lambda *x, _real=getattr(VL, name), **k: reads.append(name) or _real(*x, **k))
    for p in (a, b, a):
        screen.L.select(main, VL.norm(p))
        assert list(v.layer_items) == [VL.norm(p)] and v.layer_items[VL.norm(p)].part is not None      # (the same turn)
        screen.settled()
        screen.pump(0.3)
    assert not reads and v.layer_items[VL.norm(a)].part is not None
    # ticking the other box reads nothing of this one either
    screen.L.set_visible(main, VL.norm(b), True)
    screen.settled()
    screen.pump(0.3)
    assert not reads and len(v.layer_items) == 2
    # a file that is another one now is read again
    screen.L.select(main, VL.norm(b))
    screen.settled()
    assert screen.pump(10, lambda: not screen.L._open)         # (closed when nothing was read for a while)
    before = v.layer_items[VL.norm(b)].base
    textured(tmp_path / "a.tif", seed=7, **kw)
    os.utime(a, (1e9, 1e9))
    screen.L.select(main, VL.norm(a))
    screen.settled()
    assert reads and v.layer_items[VL.norm(a)].base is not before


def test_a_layer_without_a_place_is_offered_one_when_it_is_first_seen(screen, tmp_path):
    """Several photos added at once: only the first was looked at. Of the others it is told when they are chosen."""
    main, good = textured(tmp_path / "main.tif"), textured(tmp_path / "good.tif", 10, 10, 1.0, 100, 90)
    far = textured(tmp_path / "far.tif", 5000, 0, 1.0, 100, 90)
    plain = str(tmp_path / "plain.png")
    cv2.imwrite(plain, np.full((40, 90, 3), 90, np.uint8))
    other = textured(tmp_path / "other.tif", seed=4)
    v, = screen.open(main, other, batch=1)
    screen.L.add_and_tell(main, [good, far, plain])
    screen.settled()
    assert not screen.told and getattr(screen.L, "_offered", None) is None
    screen.pt._jump_to_index(1)                               # (another root meanwhile)
    screen.loaded("other.tif")
    screen.pt._jump_to_index(0)
    screen.loaded("main.tif")
    assert not screen.told
    screen.L.select(main, VL.norm(far))
    screen.settled()
    assert "far.tif: not drawn: it does not overlap this image" in screen.told.pop() and not screen.told
    screen.L.select(main, VL.norm(plain))
    screen.settled()
    assert "plain.png" in screen.L._offered.text() and not screen.told
    screen.L._offered.close()
    for p in (far, plain, good):                              # (once)
        screen.L.select(main, VL.norm(p))
        screen.settled()
    assert not screen.told and not screen.L._new


def test_order_opacity_and_showing(screen, tmp_path):
    main = textured(tmp_path / "main.tif")
    a, b, c = (textured(tmp_path / f"{n}.tif", 10, 10, 1.0, 100, 90, seed=i) for i, n in enumerate("abc"))
    v, = screen.open(main)
    screen.add(main, a, b)
    screen.add(main, c)                                       # (a later one goes on top)
    names = lambda: [os.path.basename(x["path"]) for x in screen.L.layers(main)]
    drawn = lambda: [os.path.basename(k) for k in sorted(v.layer_items, key=lambda k: -v.layer_items[k].zValue())]
    assert names() == drawn() == ["c.tif", "a.tif", "b.tif"]
    assert all(0.5 < it.zValue() < 0.75 and it.opacity() == pytest.approx(0.7) for it in v.layer_items.values())
    screen.L.move(main, VL.norm(b), -1)
    screen.L.set_opacity(main, VL.norm(b), 0.25)
    assert names() == drawn() == ["c.tif", "b.tif", "a.tif"]
    assert v.layer_items[VL.norm(b)].opacity() == pytest.approx(0.25)
    screen.L.set_visible(main, VL.norm(b), False)
    assert drawn() == ["c.tif", "a.tif"] and names() == ["c.tif", "b.tif", "a.tif"]
    screen.L.set_visible(main, None, False)
    screen.settled()
    assert not v.layer_items and not v._zoombar._btn_layers.isChecked()
    screen.L.set_visible(main, None, True)
    screen.settled()
    assert drawn() == ["c.tif", "b.tif", "a.tif"] and v._zoombar._btn_layers.isChecked()
    assert v.layer_items[VL.norm(b)].opacity() == pytest.approx(0.25)
    screen.L.remove(main, [VL.norm(a), VL.norm(c)])
    assert drawn() == names() == ["b.tif"]
    assert os.path.exists(a)


def test_layers_come_back_with_their_root(screen, tmp_path, monkeypatch):
    first, second = textured(tmp_path / "a1.tif"), textured(tmp_path / "a2.tif", seed=5)
    layer = textured(tmp_path / "layer.tif", 10, 10, 1.0, 100, 90)
    reads = []
    real = VL.sample
    monkeypatch.setattr(VL, "sample", lambda *a, **k: reads.append(a[1]) or real(*a, **k))
    screen.open(first, second, batch=1)
    screen.add(first, layer)

    def go(i, name):
        screen.pt._jump_to_index(i)
        screen.loaded(name)
        return screen.viewers()[name]
    assert not go(1, "a2.tif").layer_items
    v = go(0, "a1.tif")
    assert list(v.layer_items) == [VL.norm(layer)] and len(reads) == 1          # (from memory)


def test_a_picture_that_comes_too_late_is_dropped(screen, tmp_path, monkeypatch):
    """The next root is on screen before the layer of this one was read."""
    import threading
    first, second = textured(tmp_path / "a1.tif"), textured(tmp_path / "a2.tif", seed=5)
    layer = textured(tmp_path / "layer.tif", 10, 10, 1.0, 100, 90)
    go_on, real = threading.Event(), VL.sample
    monkeypatch.setattr(VL, "sample", lambda *a, **k: go_on.wait(20) and real(*a, **k))
    v, = screen.open(first, second, batch=1)
    screen.L.add(first, [layer])
    screen.pump(0.3)
    assert screen.L._jobs and not v.layer_items
    screen.pt._jump_to_index(1)
    assert screen.pump(20, lambda: list(screen.viewers()) == ["a2.tif"])
    go_on.set()
    screen.loaded("a2.tif")
    assert not screen.viewers()["a2.tif"].layer_items and not screen.L._jobs


def test_a_tab_without_layers_has_nothing_to_do_with_them(screen, tmp_path):
    screen.open(textured(tmp_path / "main.tif"))
    assert screen.pt.__dict__.get("_viewer_layers") is None


def test_clicks_go_through_the_layers(screen, tmp_path):
    main, layer = textured(tmp_path / "main.tif"), textured(tmp_path / "layer.tif")
    v, = screen.open(main)
    screen.add(main, layer)
    at = v.viewport().rect().center()
    assert v.itemAt(at) is v._image
    assert not [it for it in v._scene.items(v.mapToScene(at)) if isinstance(it, LD.LayerItem)]


# ---------------- in the project ----------------
def save_in(screen, folder, monkeypatch):
    folder.mkdir(exist_ok=True)
    monkeypatch.setattr(QtWidgets.QFileDialog, "getExistingDirectory", lambda *a, **k: str(folder))
    screen.pt.save_project()
    screen.pump(0.3)


def listed(folder):
    p = folder / VL.FILE_NAME
    data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"images": {}}
    return {os.path.basename(k): [os.path.basename(x["path"]) for x in v] for k, v in data["images"].items()}


def test_the_same_image_in_two_windows(screen, tmp_path):
    """One folder opened as the first and as the second: both windows show the layers of the image."""
    main, a, b = textured(tmp_path / "main.tif"), textured(tmp_path / "a.tif", 10, 10), textured(tmp_path / "b.tif", 20, 5)
    screen.open(main)
    pt = screen.pt
    pt.mode, pt.root_offset = "dual_folder", 0
    pt.thermal_rgb_root_names = list(pt.multispectral_root_names)
    pt.thermal_rgb_image_data_groups = {r: list(fps) for r, fps in pt.multispectral_image_data_groups.items()}
    pt.map_matching_roots()
    pt.refresh_viewer()
    assert screen.pump(20, lambda: not pt._load_busy and len(pt.viewer_widgets) == 2)
    one, two = (r["viewer"] for r in pt.viewer_widgets)
    screen.add(main, a, b)
    assert set(one.layer_items) == set(two.layer_items) == {VL.norm(a), VL.norm(b)}
    assert one.layer_items[VL.norm(a)] is not two.layer_items[VL.norm(a)]
    screen.L.set_visible(main, VL.norm(a), False)
    screen.L.set_opacity(main, VL.norm(b), 0.3)
    screen.settled()
    for v in (one, two):
        hidden = v.layer_items.get(VL.norm(a))
        assert hidden is None or not hidden.isVisible()
        assert v.layer_items[VL.norm(b)].opacity() == pytest.approx(0.3)
    screen.L.remove(main, [VL.norm(b)])
    screen.settled()
    assert VL.norm(b) not in one.layer_items and VL.norm(b) not in two.layer_items


def test_layers_are_saved_with_the_project_and_come_back(screen, tmp_path, monkeypatch):
    flight = tmp_path / "flight"
    flight.mkdir()
    main = textured(flight / "main.tif")
    a, b = (textured(tmp_path / f"{n}.tif", 10, 10, 1.0, 100, 90, seed=i) for i, n in enumerate("ab"))
    screen.open(main)
    screen.add(main, a, b)
    screen.L.set_visible(main, VL.norm(b), False)
    assert not list(tmp_path.rglob(VL.FILE_NAME))              # (no project yet)
    one, two = tmp_path / "one", tmp_path / "two"
    save_in(screen, one, monkeypatch)
    assert listed(one) == {"main.tif": ["a.tif", "b.tif"]}
    screen.L.set_opacity(main, VL.norm(a), 0.4)                # (kept at once, without saving the project again)
    screen.pump(1.0)
    save_in(screen, two, monkeypatch)
    assert listed(two) == listed(one)
    screen.L.remove(main, [VL.norm(b)])
    assert listed(two) == {"main.tif": ["a.tif"]} and listed(one) == {"main.tif": ["a.tif", "b.tif"]}

    pt = screen.new_tab()
    pt.load_project(str(one))
    screen.loaded("main.tif")
    v = screen.viewers()["main.tif"]
    assert list(v.layer_items) == [VL.norm(a)] and v.layer_items[VL.norm(a)].opacity() == pytest.approx(0.4)
    assert [x["visible"] for x in screen.L.layers(main)] == [True, False]
    # another project in the same tab
    pt.load_project(str(two))
    screen.loaded("main.tif")
    assert [os.path.basename(x["path"]) for x in screen.L.layers(main)] == ["a.tif"]


# ---------------- what is told ----------------
def test_why_a_layer_is_not_drawn_is_told_once(screen, tmp_path):
    """... and one that has no place is drawn in the middle, and offered one (test_layer_align.py)."""
    main, good = textured(tmp_path / "main.tif"), textured(tmp_path / "good.tif", 10, 10, 1.0, 100, 90)
    far = textured(tmp_path / "far.tif", 5000, 0, 1.0, 100, 90)
    plain = str(tmp_path / "plain.png")
    cv2.imwrite(plain, np.full((40, 90, 3), 90, np.uint8))
    v, = screen.open(main)
    screen.add(main, main)
    assert len(screen.told) == 1 and "is the image itself" in screen.told.pop()
    screen.add(main, good, far, plain)
    text, = screen.told
    assert "far.tif: not drawn: it does not overlap this image" in text and "good.tif" not in text and "plain" not in text
    assert set(v.layer_items) == {VL.norm(good), VL.norm(plain)}
    assert "plain.png" in screen.L._offered.text()
    screen.L._offered.close()
    screen.L.refresh()
    screen.settled()
    assert len(screen.told) == 1                               # (not at every root change)


def test_a_file_that_went_away_and_came_back(screen, tmp_path):
    main, layer = textured(tmp_path / "main.tif"), textured(tmp_path / "layer.tif", 10, 10, 1.0, 100, 90)
    v, = screen.open(main)
    screen.add(main, layer)
    assert screen.pump(10, lambda: not screen.L._open)         # (closed when nothing was read for a while)
    os.rename(layer, layer + "x")
    screen.L.reload(main)
    screen.settled()
    text, drawn = screen.L.said(main, screen.L.layers(main)[0])
    assert drawn is False and "not found" in text and not v.layer_items
    os.rename(layer + "x", layer)
    screen.L.reload(main)
    screen.settled()
    assert v.layer_items and screen.L.said(main, screen.L.layers(main)[0])[1] is True


# ---------------- menu and window ----------------
def test_closing_the_tab_writes_the_layers(screen, tmp_path, monkeypatch):
    """A list waits a moment for its file, and the project may be opened again at once."""
    from ..main_window import MainWindow
    from .test_polygon_sidecar_writes import _OneTab
    main, a = textured(tmp_path / "main.tif"), textured(tmp_path / "a.tif", 10, 10, 1.0, 100, 90)
    (tmp_path / "project").mkdir()
    screen.open(main)
    screen.pt.project_folder = str(tmp_path / "project")
    screen.add(main, a)
    kept = lambda: VL.LayerStore.load(str(tmp_path / "project" / VL.FILE_NAME)).layers(str(main))[0]["opacity"]
    screen.L.set_opacity(str(main), VL.norm(a), 0.3)
    assert kept() == 0.7
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", staticmethod(lambda *a, **k: QtWidgets.QMessageBox.No))
    win = MainWindow()
    monkeypatch.setattr(win, "tab_widget", _OneTab(screen.pt))
    win.close_current_tab()
    win.deleteLater()
    assert kept() == 0.3
    screen.L.refresh()                                        # (an image that arrives late in a closed tab)
    screen.pump(0.2)


def test_many_layers_share_the_memory_of_a_few(screen, tmp_path, monkeypatch):
    monkeypatch.setattr(VL, "MAX_PIXELS", 40_000)
    monkeypatch.setattr(LD, "FULL", 2)
    assert [LD.pixels_each(n) for n in (0, 1, 2, 3, 4, 5, 8, 9)] == [40000, 40000, 40000, 20000, 20000, 10000, 10000, 5000]
    main = textured(tmp_path / "main.tif")
    layers = [textured(tmp_path / f"{i}.tif", seed=i) for i in range(5)]
    v, = screen.open(main)
    size = lambda: [it.base.pixmap.width() * it.base.pixmap.height() for it in v.layer_items.values()]
    screen.add(main, *layers)
    assert len(size()) == 5 and max(size()) <= 1.5 * 10_000     # (every n-th pixel: up to 1.5 times what is asked)
    for p in layers[2:]:
        screen.L.set_visible(main, VL.norm(p), False)
    screen.settled()
    assert len(size()) == 2 and min(size()) > 30_000          # (few again: with all their pixels)


def test_the_list_over_the_viewer(screen, tmp_path):
    """What is laid over the image is told on the viewer itself, a line each (layers_panel.py)."""
    from .test_layers_panel import Owner
    main = textured(tmp_path / "main.tif")
    a, b = (textured(tmp_path / f"{n}.tif", 10, 10, 1.0, 100, 90, seed=i) for i, n in enumerate("ab"))
    v, = screen.open(main)
    assert getattr(v, "_layers_panel", None) is None          # nothing over it: no list
    screen.add(main, a, b, tmp_path / "gone.tif")
    panel = v._layers_panel
    lines = lambda: [x for x in panel.section("Added layers")._lines if not x.image]
    said = lambda: [(x.tick.text(), x.tick.isChecked(), x.state.text()) for x in lines()]
    image, = [x for x in panel.section("Added layers")._lines if x.image]     # (the last line, not counted)
    assert image.tick.text() == "main.tif" and image is panel.section("Added layers")._lines[-1]
    assert said() == [("a.tif", True, "70 %"), ("b.tif", True, "70 %"), ("gone.tif", True, "⚠")]
    assert panel.isVisible() and panel.head.text() == "Layers (3)" and "not found" in lines()[2].tick.toolTip()
    lines()[0].tick.setChecked(False)
    lines()[1].slider.setValue(40)
    screen.settled()
    assert list(v.layer_items) == [VL.norm(b)] and v.layer_items[VL.norm(b)].opacity() == pytest.approx(0.4)
    assert [(x["visible"], x["opacity"]) for x in screen.L.layers(main)][:2] == [(False, 0.7), (True, 0.4)]
    screen.L.set_visible(main, VL.norm(a), True)              # (in the menu or the window: the list follows)
    screen.L.set_opacity(main, VL.norm(a), 0.9)
    screen.L.move(main, VL.norm(b), -1)
    screen.settled()
    assert said() == [("b.tif", True, "40 %"), ("a.tif", True, "90 %"), ("gone.tif", True, "⚠")]
    # with a raw frame of Find canopy, which is drawn over them
    titles = lambda: [s.title.text() for s in panel._named.values() if s.title.isVisible()]
    assert not titles()
    finder = Owner()
    finder.lay(v, "D:/flight/P0194857.jpg")
    boxes = sorted((s.mapTo(panel, QtCore.QPoint(0, 0)).y(), s.title.text()) for s in panel._named.values())
    assert [t for _y, t in boxes] == ["Raw frames", "Added layers"] and sorted(titles()) == ["Added layers", "Raw frames"]
    assert panel.head.text() == "Layers (4)"
    finder.clear_overlays()
    assert not titles() and panel.head.text() == "Layers (3)"
    panel.more.click()
    assert screen.L.window.isVisible() and screen.L.window.main() == LD.image_of(v)
    screen.L.remove(main, [VL.layer_key(x) for x in screen.L.layers(main)])
    screen.settled()
    assert panel.isHidden()


def test_the_menu_of_the_button(screen, tmp_path, monkeypatch):
    main, a, b = (textured(tmp_path / f"{n}.tif", seed=i) for i, n in enumerate(("main", "a", "b")))
    v, = screen.open(main)
    zb = v._zoombar
    texts = lambda: [x.text() for x in zb._layers_menu.actions() if x.text()]
    zb._layers_menu.aboutToShow.emit()
    assert texts() == ["Add layers…", "RGB composite of the layers…", "Layers window…"]
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileNames", lambda *x, **k: ([a, b], ""))
    zb._layers_menu.actions()[0].trigger()
    screen.settled()
    assert list(v.layer_items) == [VL.norm(a)] and zb._btn_layers.isChecked() and "(hidden) b.tif" in zb._btn_layers.toolTip()
    zb._layers_menu.aboutToShow.emit()
    next(x for x in zb._layers_menu.actions() if x.text() == "Show all").trigger()
    screen.settled()
    assert len(v.layer_items) == 2
    zb._layers_menu.aboutToShow.emit()
    assert texts() == ["Add layers…", "RGB composite of the layers…", "a.tif", "b.tif", "Show all", "Hide all", "Layers window…"]
    act = next(x for x in zb._layers_menu.actions() if x.text() == "a.tif")
    assert act.isChecked()
    act.trigger()
    assert list(v.layer_items) == [VL.norm(b)]


def test_the_layers_window(screen, tmp_path):
    main, other = textured(tmp_path / "main.tif"), textured(tmp_path / "other.tif", seed=3)
    a, b = (textured(tmp_path / f"{n}.tif", seed=i) for i, n in enumerate("ab"))
    screen.open(main, other)
    v = screen.viewers()["main.tif"]
    screen.add(main, a, b)
    screen.pt.open_layers_window(v)
    w = screen.L.window
    names = lambda: [w.tree.topLevelItem(i).text(w.NAME) for i in range(w.tree.topLevelItemCount())]
    pick = lambda i: (w.tree.clearSelection(), w.tree.topLevelItem(i).setSelected(True))
    image = "main.tif (the image)"              # (the last line: what the layers lie on)
    assert w.over.currentText() == "main.tif" and w.over.count() == 2 and names() == ["a.tif", "b.tif", image]
    assert "50 cm pixels" in w.tree.topLevelItem(0).text(w.SAID)
    pick(1)
    assert not w.b_down.isEnabled()
    w.b_up.click()
    screen.pump(0.1)
    assert names() == ["b.tif", "a.tif", image] and [x.text(0) for x in w.tree.selectedItems()] == ["b.tif"]
    w.opacity.setValue(30)
    screen.pump(0.1)
    assert v.layer_items[VL.norm(b)].opacity() == pytest.approx(0.3) and w.tree.topLevelItem(0).text(1) == "30 %"
    w.tree.topLevelItem(1).setCheckState(0, QtCore.Qt.Unchecked)
    screen.settled()
    assert list(v.layer_items) == [VL.norm(b)] and w.tree.topLevelItem(1).text(w.SAID) == "hidden"
    w.over.setCurrentIndex(w.over.findText("other.tif"))
    assert names() == ["other.tif (the image)"] and not w.b_more.isEnabled() and not w.b_remove.isEnabled()
    w.over.setCurrentIndex(w.over.findText("main.tif"))
    pick(0)
    w.b_remove.click()
    screen.settled()
    assert names() == ["a.tif", image] and not v.layer_items
    w.close()


def test_a_line_pressed_in_the_window_is_the_layer_on_screen(screen, tmp_path):
    from PyQt5.QtTest import QTest
    main = textured(tmp_path / "main.tif")
    layers = [textured(tmp_path / f"{n}.tif", 10, 10, 1.0, 100, 90, seed=i) for i, n in enumerate("abc")]
    v, = screen.open(main)
    screen.L.add_and_tell(main, layers)
    screen.settled()
    screen.pt.open_layers_window(v)
    w = screen.L.window
    drawn = lambda: [os.path.basename(k) for k in v.layer_items]
    picked = lambda: [x.text(0) for x in w.tree.selectedItems()]
    screen.pump(0.1)

    def press(line, *ctrl, x=None):
        r = w.tree.visualItemRect(w.tree.topLevelItem(line))
        QTest.mouseClick(w.tree.viewport(), QtCore.Qt.LeftButton, *ctrl, pos=QtCore.QPoint(r.x() + 60 if x is None else x, r.center().y()))
        screen.settled()
    assert drawn() == picked() == ["a.tif"]
    press(2)
    assert drawn() == picked() == ["c.tif"] and w.b_more.isEnabled()
    press(1, QtCore.Qt.ControlModifier)                       # (two of them, to be taken off)
    assert drawn() == ["c.tif"] and sorted(picked()) == ["b.tif", "c.tif"]
    press(1)
    assert drawn() == picked() == ["b.tif"]
    o = QtWidgets.QStyleOptionViewItem()                      # its box: along with the other
    o.initFrom(w.tree)
    o.rect, o.features = w.tree.visualItemRect(w.tree.topLevelItem(0)), QtWidgets.QStyleOptionViewItem.HasCheckIndicator
    box = w.tree.style().subElementRect(QtWidgets.QStyle.SE_ItemViewItemCheckIndicator, o, w.tree)
    press(0, x=box.center().x())
    assert sorted(drawn()) == ["a.tif", "b.tif"] and picked() == ["a.tif"]
    screen.L.select(main, VL.norm(layers[2]))                 # (in the list over the viewer)
    screen.settled()
    assert drawn() == picked() == ["c.tif"]
    press(3)                                                  # the image alone
    assert not drawn() and not picked() and not w.b_remove.isEnabled()

    def key(k):
        QTest.keyClick(w.tree, k)
        screen.settled()
    for k, there in ((QtCore.Qt.Key_Up, ["c.tif"]), (QtCore.Qt.Key_Up, ["b.tif"]), (QtCore.Qt.Key_Down, ["c.tif"]),
                     (QtCore.Qt.Key_Home, ["a.tif"]), (QtCore.Qt.Key_End, [])):
        key(k)                                                # (from one to the next with the arrow keys)
        assert drawn() == picked() == there
    press(0)
    key(QtCore.Qt.Key_Space)                                  # its box, with the keyboard
    assert not drawn()
    press(1)
    assert drawn() == picked() == ["b.tif"]
    w.close()


def test_a_layer_is_drawn_to_another_place_in_the_window(screen, tmp_path):
    """What Qt does when a line is dropped (it takes it out and puts it in again) is done by hand: a real drag needs
    the real mouse on Windows."""
    main = textured(tmp_path / "main.tif")
    v, = screen.open(main)
    screen.add(main, *(textured(tmp_path / f"{n}.tif", seed=i) for i, n in enumerate("abc")))
    screen.pt.open_layers_window(v)
    w = screen.L.window
    names = lambda: [w.tree.topLevelItem(i).text(w.NAME) for i in range(w.tree.topLevelItemCount())]
    ours = lambda: [os.path.basename(x["path"]) for x in screen.L.layers(main)]
    image = "main.tif (the image)"

    def drop(line, at):
        assert w.tree.topLevelItem(line).flags() & QtCore.Qt.ItemIsDragEnabled
        w.tree.insertTopLevelItem(at, w.tree.takeTopLevelItem(line))
        w.tree.drawn.emit()
        screen.L.changed.emit()                 # (a layer has something to tell just then: the list is made anew)
        screen.pump(0.1)
    assert names() == ["a.tif", "b.tif", "c.tif", image]
    drop(2, 0)
    assert ours() == ["c.tif", "a.tif", "b.tif"] and names() == ours() + [image]
    drop(0, 3)                                  # under the image nothing can lie: it stays the last line
    assert ours() == ["a.tif", "b.tif", "c.tif"] and names() == ours() + [image]
    z = [v.layer_items[VL.layer_key(x)].zValue() for x in screen.L.layers(main)]
    assert z == sorted(z, reverse=True)
    # the image is no layer to be drawn away, and nothing is dropped INTO a line
    assert not w.tree.topLevelItem(3).flags() & (QtCore.Qt.ItemIsDragEnabled | QtCore.Qt.ItemIsSelectable)
    assert not any(w.tree.topLevelItem(i).flags() & QtCore.Qt.ItemIsDropEnabled for i in range(4))
    w.close()


# ---------------- raw frames ----------------
def test_a_raw_frame_added_over_the_mosaic_is_laid_on_the_dsm(screen, dsm_scene):  # noqa: F811
    v, = screen.open(dsm_scene.ortho)
    LD.CF.set_dsm_hint(None)
    screen.add(dsm_scene.ortho, dsm_scene.frame)
    text, drawn = screen.L.said(dsm_scene.ortho, screen.L.layers(dsm_scene.ortho)[0])
    assert drawn and "on the DSM dsm.tif" in text and "frame aligned" in text, text      # (dsm.tif is beside the mosaic)
    assert list(v.layer_items) == [VL.norm(dsm_scene.frame)] and not screen.told


@pytest.mark.parametrize("the_old_folder", ["is still there", "is gone", "was not found"])
def test_layers_and_alignments_go_along_with_change_folders_path(app, the_old_folder):
    """As the polygons do. With the old folder still there (a flight copied to another drive) they stayed with its images,
    and the alignments always."""
    (x, y), (z,) = pixels(app.images("a", "x.tif", "y.tif")), pixels(app.images("maps", "z.tif"))
    t = app.picked([x, y], 2)
    t.project_folder = app.project
    t.map_matching_roots()
    layers = t.viewer_layers()
    layers.store().put(x, [VL.new_layer(z, x), VL.new_layer(y, x)])       # (one of them an image of the project itself)
    layers._changed(x)
    t._alignment_sets().put(x, {y: {"M": [[1, 0, 2], [0, 1, 0], [0, 0, 1]]}})
    t._save_alignment_sets()
    app.saved(t)
    (shutil.copytree if the_old_folder == "is still there" else os.rename)(os.path.dirname(x), app.where + "/b")
    if the_old_folder == "was not found":
        t = app.opened()
        assert "does not exist" in app.asked[-1] and not t.multispectral_image_data_groups
    app.change_folder(t, "b")
    x2, y2 = (p.replace(os.sep + "a" + os.sep, os.sep + "b" + os.sep) for p in (x, y))
    app.saved(t)
    for tab in (t, app.opened()):
        first = tab.multispectral_image_data_groups["Root1"][0]
        assert VL.norm(first) == VL.norm(x2)
        assert [VL.norm(VL.find_file(m, first)) for m in tab.viewer_layers().layers(first)] == [VL.norm(z), VL.norm(y2)]
        assert tab.viewer_layers().store().layers(x) == []
        (kept,) = tab._alignment_sets().sets.values()
        assert VL.norm(kept["reference"]) == VL.norm(x2) and [VL.norm(f) for f in kept["targets"]] == [VL.norm(y2)]


def test_change_folders_path_keeps_the_layers_of_every_image(app):
    """(only those of the first image were left)"""
    ims, (z,) = pixels(app.images("a", "x.tif", "y.tif", "w.tif")), pixels(app.images("maps", "z.tif"))
    t = app.picked(ims, 3)
    t.project_folder = app.project
    t.map_matching_roots()
    for fp in ims:
        t.viewer_layers().store().put(fp, [VL.new_layer(z, fp)])
        t.viewer_layers()._changed(fp)
    app.saved(t)
    os.rename(app.where + "/a", app.where + "/b")
    app.change_folder(t, "b", size=3)
    app.saved(t)
    there = {VL.norm(fp.replace(os.sep + "a" + os.sep, os.sep + "b" + os.sep)) for fp in ims}
    for tab in (t, app.opened()):
        store = tab.viewer_layers().store()
        assert {VL.norm(fp) for fp in store.images()} == there and all(len(store.layers(fp)) == 1 for fp in there)


def test_of_two_folders_each_image_goes_to_its_own(app, monkeypatch):
    """Both folders can have files of the same names."""
    ms, rgb = pixels(app.images("ms", "1.tif")), pixels(app.images("rgb", "1.tif"))
    t = app.two_folders("ms", "rgb", 0)
    t.project_folder = app.project
    t.map_matching_roots()
    t.viewer_layers().store().put(ms[0], [VL.new_layer(rgb[0], ms[0])])
    shutil.copytree(app.where + "/rgb", app.where + "/rgb2")
    monkeypatch.setattr(PT.ProjectTab, "matching_roots_dialog", lambda self: None)
    app.change_folder(t, "ms", "rgb2")
    (layer,), store = t.viewer_layers().layers(ms[0]), t.viewer_layers().store()
    assert VL.norm(layer["path"]) == VL.norm(app.where + "/rgb2/1.tif") and [VL.norm(f) for f in store.images()] == [VL.norm(ms[0])]
