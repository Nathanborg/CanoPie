"""An image taken out of CanoPie with the × over its window (remove_image.py), and put back with Ctrl+Z."""
import gc
import os

import cv2
import numpy as np
import pytest
from PyQt5 import QtCore, QtGui, QtWidgets

from .. import remove_image as RI
from .. import viewer_layers as VL
from .test_layer_values import record
from .test_viewer_layers_screen import save_in, screen  # noqa: F401 (screen: a fixture)

pytestmark = [pytest.mark.viewer, pytest.mark.polygons, pytest.mark.io]

W, H = 120, 90
RING = [[20.0, 20], [80, 25], [70, 70], [25, 60]]


def photos(folder, *names):
    folder.mkdir(exist_ok=True)
    out = []
    for i, n in enumerate(names):
        cv2.imwrite(str(folder / n), np.random.default_rng(i).integers(0, 255, (H, W, 3), dtype=np.uint8))
        out.append(str(folder / n))
    return out


def names(screen):
    """The images on screen, as their windows lie."""
    grid, recs = screen.pt.image_grid_layout, screen.pt.viewer_widgets
    at = [grid.getItemPosition(grid.indexOf(r["container"]))[:2] for r in recs]
    assert at == [divmod(i, 5) for i in range(len(recs))] and grid.count() == len(recs)
    assert [r["band_index"] for r in recs] == list(range(1, len(recs) + 1))
    return [os.path.basename(r["image_data"].filepath) for r in recs]


def roots(screen):
    """The images of each root; what is derived from them is checked on the way."""
    pt = screen.pt
    first = [[os.path.basename(p) for p in pt.multispectral_image_data_groups[r]] for r in pt.multispectral_root_names]
    assert pt.root_names == pt.multispectral_root_names and len(pt.multispectral_image_data_groups) == len(first)
    assert pt.root_id_mapping.keys() >= set(pt.root_names)
    for n, r in enumerate(pt.multispectral_root_names):
        assert pt.root_id_mapping[r] == n + 1
        assert all(pt.get_root_by_filepath(p) == r for p in pt.multispectral_image_data_groups[r])
    assert pt.group_slider.maximum() == max(0, len(first) - 1) and pt.group_slider.isEnabled() == bool(first)
    if first:
        at = pt.current_root_index
        assert pt.group_slider.value() == at
        assert pt.slider_label.text() in (str(at + 1), f"Root: {pt.root_names[at]}")      # (its name: files just opened)
    return first


def close(screen, name):
    """Click the × of an image."""
    rec, = [r for r in screen.pt.viewer_widgets if os.path.basename(r["image_data"].filepath) == name]
    x, = [b for b in rec["container"].findChildren(QtWidgets.QToolButton) if b.text() == "✕"]
    x.click()
    screen.pump(0.1, lambda: not screen.pt._load_busy)


def drawn(screen, name):
    screen.pump(3, lambda: screen.viewers()[name].get_all_polygons())
    return sorted(it.name for it in screen.viewers()[name].get_all_polygons())


@pytest.fixture
def answer(monkeypatch):
    """What is answered when it asks; .asked: (name, how many polygons are on it)."""
    class Answer:
        says, asked = "keep", []
    a = Answer()
    a.asked = []

    def ask(_tab, name, polygons):
        a.asked.append((name, polygons))
        return a.says
    monkeypatch.setattr(RI, "ask", ask)
    return a


def test_a_window_goes_and_the_others_stay_as_they_are(screen, tmp_path, answer):
    files = photos(tmp_path / "f", *(f"{c}.png" for c in "abcdefg"))
    screen.open(*files)
    v = screen.viewers()
    v["c.png"].set_zoom_factor(5.0)
    zoom = v["c.png"].current_zoom_factor()
    assert names(screen) == [f"{c}.png" for c in "abcdefg"]
    close(screen, "b.png")
    assert names(screen) == [f"{c}.png" for c in "acdefg"] and roots(screen) == [names(screen)]
    now = screen.viewers()
    assert all(now[n] is v[n] for n in now) and now["c.png"].current_zoom_factor() == zoom      # (nothing was loaded)
    assert os.path.exists(files[1]) and answer.asked == [("b.png", 0)] and screen.pt.get_root_by_filepath(files[1]) is None
    assert screen.pt.image_data_groups[screen.pt.root_names[0]] == [f for f in files if f != files[1]]
    assert [os.path.basename(p) for p in screen.pt._collect_all_image_paths_for_exif()] == names(screen)
    close(screen, "a.png")
    screen.pt.undo()
    screen.loaded(*(f"{c}.png" for c in "acdefg"))
    screen.pt.undo()
    screen.loaded(*(f"{c}.png" for c in "abcdefg"))
    assert names(screen) == [f"{c}.png" for c in "abcdefg"] and roots(screen) == [names(screen)]
    screen.pt.redo()
    assert names(screen) == [f"{c}.png" for c in "acdefg"] and roots(screen) == [names(screen)]


def test_a_picture_shown_whole_is_fitted_to_its_larger_window(screen, tmp_path, monkeypatch, answer):
    screen.open(*photos(tmp_path / "f", *(f"{c}.png" for c in "abcd")))
    v = screen.viewers()
    monkeypatch.setattr(type(v["a.png"]._zoombar), "_zoom_sync_enabled", False)       # (each window its own zoom)
    for n in "abcd":
        v[f"{n}.png"].zoom_out_to_fit()
    v["c.png"].set_zoom_factor(6.0)
    v["d.png"]._view_rotation_deg = 10.0
    before = {n: v[n].transform().m11() for n in v}
    close(screen, "a.png")
    screen.pump(0.2)
    after = {n: v[n].transform().m11() for n in v if n != "a.png"}
    assert after["b.png"] > 1.15 * before["b.png"] and after["c.png"] == 6.0 and after["d.png"] == before["d.png"]
    size, r = v["b.png"].viewport().size(), v["b.png"]._image.sceneBoundingRect()
    assert after["b.png"] == pytest.approx(min(size.width() / r.width(), size.height() / r.height()), rel=0.05)


@pytest.mark.parametrize("says", ["remove", "keep", None])
def test_what_becomes_of_its_polygons_is_asked(screen, tmp_path, monkeypatch, answer, says):
    a, b = photos(tmp_path / "f", "a.png", "b.png")
    screen.open(a, b)
    pt = screen.pt
    pt.all_polygons = {g: {fp: record(g, RING, (W, H), root="1") for fp in (a, b)} for g in ("one", "two")}
    pt._poly_norm_index_invalid = True
    save_in(screen, tmp_path / "project", monkeypatch)
    screen.loaded("a.png", "b.png")
    folder = tmp_path / "project" / "polygons"
    on_disk = lambda: sorted(p.name for p in folder.glob("*_polygons.json"))
    assert on_disk() == [f"{g}_{n}_polygons.json" for g in ("one", "two") for n in "ab"]
    answer.says = says
    close(screen, "b.png")
    assert answer.asked == [("b.png", 2)]
    of = lambda fp: sorted(g for g, by in pt.all_polygons.items() if any(RI._key(k) == RI._key(fp) for k in by))
    if says is None:                                    # (canceled: all as it was)
        assert names(screen) == ["a.png", "b.png"] and of(b) == ["one", "two"] and pt.undo_stack.count() == 0
        return
    kept = ["one", "two"] if says == "keep" else []
    assert names(screen) == ["a.png"] and of(b) == kept and of(a) == ["one", "two"]
    assert on_disk() == [f"{g}_{n}_polygons.json" for g in ("one", "two") for n in ("ab" if kept else "a")]
    path = pt.save_polygons_to_csv(options={"stats": {"mean": True}, "include_exif": False,
                                            "processing_params": ("sequential", 1, False)})
    assert ("b.png" in open(path, encoding="utf-8-sig").read()) == bool(kept)
    pt.undo()
    screen.loaded("a.png", "b.png")
    assert of(b) == ["one", "two"] and len(on_disk()) == 4 and drawn(screen, "b.png") == ["one", "two"]
    assert not pt.undo_stack.canUndo()                  # (it was one step)


@pytest.mark.parametrize("how", ["the X", "the menu"])
def test_it_is_always_asked_first(screen, tmp_path, monkeypatch, answer, how):
    """One click on the X, beside the name and the button of the own window, took out an image without polygons."""
    screen.open(*photos(tmp_path / "f", "a.png", "b.png"))
    v = screen.viewers()

    def press():
        if how == "the X":
            return close(screen, "b.png")
        monkeypatch.setattr(QtWidgets.QMenu, "exec_", lambda menu, *a: next(
            x for x in menu.actions() if x.text() == "Remove this image from CanoPie…"))
        at = v["b.png"].viewport().rect().center()
        v["b.png"].contextMenuEvent(QtGui.QContextMenuEvent(QtGui.QContextMenuEvent.Mouse, at, v["b.png"].viewport().mapToGlobal(at)))
    answer.says = None
    press()
    assert answer.asked == [("b.png", 0)] and names(screen) == ["a.png", "b.png"] and roots(screen) == [["a.png", "b.png"]]
    assert screen.viewers() == v and screen.pt.undo_stack.count() == 0
    answer.says = "keep"
    press()
    assert answer.asked == [("b.png", 0)] * 2 and names(screen) == ["a.png"] and roots(screen) == [["a.png"]]


def test_the_question(screen, tmp_path, monkeypatch):
    said = {}

    def exec_(box):
        said.update(text=box.text() + " " + box.informativeText(), buttons=[b.text() for b in box.buttons()])
        box.buttons()[[i for i, t in enumerate(said["buttons"]) if wanted in t][0]].click()
    monkeypatch.setattr(QtWidgets.QMessageBox, "exec_", exec_)
    for wanted, n, back in (("keep the polygons", 7, "keep"), ("with its polygons", 7, "remove"), ("Cancel", 7, None),
                            ("with the polygon", 1, "remove"), ("keep the polygon", 1, "keep")):
        assert RI.ask(screen.pt, "a.png", n) == back
        assert "Remove a.png from CanoPie? The file stays on the disk." in said["text"]
        assert ("7 polygons are drawn on it" if n == 7 else "1 polygon is drawn on it") in said["text"]
    for wanted, back in (("Remove", "keep"), ("Cancel", None)):
        assert RI.ask(screen.pt, "a.png", 0) == back
        assert said == {"text": "Remove a.png from CanoPie? The file stays on the disk. Ctrl+Z brings it back.",
                        "buttons": ["Remove", "Cancel"]}


def test_with_its_last_image_a_root_goes_and_the_next_is_shown(screen, tmp_path, answer):
    files = photos(tmp_path / "f", "a.png", "b.png", "c.png", "d.png")
    screen.open(*files, batch=1)
    pt = screen.pt
    pt.all_polygons = {"crown": {fp: record("crown", RING, (W, H), root=str(i + 1)) for i, fp in enumerate(files)
                                 if fp != files[1]}}
    pt._poly_norm_index_invalid = True
    pt._jump_to_index(1)
    screen.loaded("b.png")
    numbers = lambda: {os.path.basename(fp): r["root"] for fp, r in pt.all_polygons["crown"].items()}
    close(screen, "b.png")
    screen.loaded("c.png")
    assert roots(screen) == [["a.png"], ["c.png"], ["d.png"]] and pt.current_root_index == 1
    assert numbers() == {"a.png": "1", "c.png": "2", "d.png": "3"} and drawn(screen, "c.png") == ["crown"]
    pt._jump_to_index(2)
    screen.loaded("d.png")
    answer.says = "remove"
    close(screen, "d.png")                              # (the last root: the one before it is shown)
    screen.loaded("c.png")
    assert roots(screen) == [["a.png"], ["c.png"]] and numbers() == {"a.png": "1", "c.png": "2"}
    pt._jump_to_index(0)
    screen.loaded("a.png")
    pt.undo()
    screen.loaded("d.png")
    assert roots(screen) == [["a.png"], ["c.png"], ["d.png"]] and drawn(screen, "d.png") == ["crown"]
    pt.undo()
    screen.loaded("b.png")
    assert roots(screen) == [["a.png"], ["b.png"], ["c.png"], ["d.png"]]
    assert numbers() == {"a.png": "1", "c.png": "3", "d.png": "4"}
    pt._jump_to_index(3)
    screen.loaded("d.png")
    pt.redo()                                           # (another root is shown: it stays, and has another number)
    assert names(screen) == ["d.png"] and pt.current_root_index == 2
    assert roots(screen) == [["a.png"], ["c.png"], ["d.png"]]


def test_the_only_image_is_removed(screen, tmp_path, answer):
    a, b = photos(tmp_path / "f", "a.png", "b.png")
    screen.open(a)
    close(screen, "a.png")
    assert names(screen) == [] and roots(screen) == [] and not screen.told
    screen.pt.update_polygon_manager()
    screen.pt.refresh_viewer()
    screen.pt.undo()
    screen.loaded("a.png")
    assert roots(screen) == [["a.png"]]
    screen.pt.redo()
    assert names(screen) == []
    screen.open(b)                                      # (the tab can be used again)
    assert names(screen) == ["b.png"] and roots(screen) == [["b.png"]]


def two_folders(screen, tmp_path, offset, ms, th):
    """Roots of one image each, "m1" with "t1" where the offset is 0."""
    pt = screen.pt
    first = photos(tmp_path / "ms", *(f"m{i}.png" for i in range(1, ms + 1)))
    second = photos(tmp_path / "th", *(f"t{i}.png" for i in range(1, th + 1)))
    screen.open(first[0])
    pt.mode, pt.root_offset = "dual_folder", offset
    pt.multispectral_root_names = pt.root_names = [f"M{i}" for i in range(1, ms + 1)]
    pt.multispectral_image_data_groups = {f"M{i + 1}": [p] for i, p in enumerate(first)}
    pt.thermal_rgb_root_names = [f"T{i}" for i in range(1, th + 1)]
    pt.thermal_rgb_image_data_groups = {f"T{i + 1}": [p] for i, p in enumerate(second)}
    pt._filepath_to_root_cache = pt._ms_root_name_to_index = None
    pt.map_matching_roots()
    pt.group_slider.setMaximum(ms - 1)


def pairs(screen):
    """What each root shows, by the lists."""
    pt = screen.pt
    out = []
    for i, r in enumerate(pt.multispectral_root_names):
        t = RI._partner(pt, i)
        out.append("+".join(os.path.basename(p)[:-4] for p in pt.multispectral_image_data_groups[r]
                            + (pt.thermal_rgb_image_data_groups[t] if t else [])))
    return out


@pytest.mark.parametrize("offset, before", [(0, ["m1+t1", "m2+t2", "m3+t3"]), (1, ["m1+t2", "m2+t3", "m3+t4"]),
                                            (-1, ["m1", "m2+t1", "m3+t2"])])
def test_two_folders_keep_their_pairs(screen, tmp_path, answer, offset, before):
    two_folders(screen, tmp_path, offset, 3, 4)
    pt = screen.pt
    assert pairs(screen) == before
    for i in range(3):                                  # each root in turn: one image, the other, and back
        both = [n + ".png" for n in before[i].split("+")]
        RI._show(pt, i)
        screen.loaded(*both)
        close(screen, both[-1])
        if len(both) == 2:                              # (a root stays while its partner has an image)
            assert names(screen) == both[:1] and pairs(screen) == before[:i] + [both[0][:-4]] + before[i + 1:]
            close(screen, both[0])
        screen.pump(0.2, lambda: not pt._load_busy)
        assert pairs(screen) == before[:i] + before[i + 1:] and len(pt.root_mapping_dict) >= 2
        pt.undo()
        screen.pump(5, lambda: not pt._load_busy)
        if len(both) == 2:
            screen.loaded(both[0])
            pt.undo()
        screen.loaded(*both)
        assert pairs(screen) == before and pt.root_offset == offset and pt.current_root_index == i


def test_the_image_of_the_first_folder_goes_and_its_partner_stays(screen, tmp_path, answer):
    two_folders(screen, tmp_path, 0, 2, 2)
    RI._show(screen.pt, 0)
    screen.loaded("m1.png", "t1.png")
    close(screen, "m1.png")
    assert names(screen) == ["t1.png"] and pairs(screen) == ["t1", "m2+t2"]
    RI._show(screen.pt, 1)
    screen.loaded("m2.png", "t2.png")
    RI._show(screen.pt, 0)
    screen.loaded("t1.png")


@pytest.mark.parametrize("saved_after", [False, True])
def test_it_stays_out_of_a_saved_project(screen, tmp_path, monkeypatch, answer, saved_after):
    files = photos(tmp_path / "f", *(f"{c}.png" for c in "abcdef"))
    screen.open(*files, batch=2)
    screen.pt.all_polygons = {"crown": {fp: record("crown", RING, (W, H), root=str(i // 2 + 1))
                                        for i, fp in enumerate(files)}}
    screen.pt._poly_norm_index_invalid = True
    project = tmp_path / "project"
    save_in(screen, project, monkeypatch)
    screen.loaded("a.png", "b.png")
    answer.says = "remove"
    close(screen, "a.png")
    close(screen, "b.png")
    screen.loaded("c.png", "d.png")
    close(screen, "d.png")
    if saved_after:
        screen.pt.save_project_quick()
        screen.pump(0.3)
    screen.new_tab().load_project(str(project))
    screen.pump(20, lambda: not screen.pt._load_busy and len(screen.viewers()) > 0)
    screen.pt._jump_to_index(0)
    screen.loaded("c.png")
    assert roots(screen) == [["c.png"], ["e.png", "f.png"]] and drawn(screen, "c.png") == ["crown"]
    screen.pt._jump_to_index(1)
    screen.loaded("e.png", "f.png")
    assert drawn(screen, "e.png") == drawn(screen, "f.png") == ["crown"]
    assert sorted(os.path.basename(p) for p in screen.pt.all_polygons["crown"]) == ["c.png", "e.png", "f.png"]
    assert all(os.path.exists(f) for f in files)


@pytest.mark.parametrize("folder", ["f", "g"])
@pytest.mark.parametrize("saved", [True, False])
def test_one_that_is_added_again(screen, tmp_path, monkeypatch, answer, folder, saved):
    """(Also one from another folder than the first of its root: the list of a project's images has one folder for a root.)"""
    a, b = photos(tmp_path / "f", "a.png", "b.png")
    c, d = photos(tmp_path / folder, "c.png", "d.png")
    screen.open(a, b)
    pt = screen.pt
    pt.all_polygons = {"crown": {fp: record("crown", RING, (W, H), root="7") for fp in (b, c)}}     # (its root was the 7th)
    pt._poly_norm_index_invalid = True
    project = tmp_path / "project"
    save_in(screen, project, monkeypatch)
    screen.loaded("a.png", "b.png")
    pt.add_images_to_root([c, d])
    screen.loaded("a.png", "b.png", "c.png", "d.png")
    assert drawn(screen, "c.png") == ["crown"]
    for name in ("b.png", "c.png", "d.png"):
        close(screen, name)
    pt.add_images_to_root([c, b])
    screen.loaded("a.png", "b.png", "c.png")
    assert drawn(screen, "b.png") == drawn(screen, "c.png") == ["crown"] and answer.asked == [
        ("b.png", 1), ("c.png", 1), ("d.png", 0)]
    if saved:
        pt.save_project_quick()
        screen.pump(0.3)
    screen.new_tab().load_project(str(project))
    screen.pump(20, lambda: not screen.pt._load_busy and len(screen.viewers()) > 0)
    # (not saved, c is in root_mapping.json only: whether it comes back is not for this test to say)
    screen.loaded("a.png", "b.png", *(["c.png"] if saved or "c.png" in screen.viewers() else []))
    assert drawn(screen, "b.png") == ["crown"]
    if saved:
        assert roots(screen) == [["a.png", "c.png", "b.png"]] and drawn(screen, "c.png") == ["crown"]


def test_one_folder_opened_twice(screen, tmp_path, answer):
    """Each image is there two times: the one of the window clicked goes, not the other."""
    first = photos(tmp_path / "f", "x1.png", "x2.png", "x3.png")
    screen.open(first[0])
    pt = screen.pt
    pt.mode, pt.root_offset = "dual_folder", 1                          # (x1 with x2, x2 with x3)
    pt.multispectral_root_names, pt.thermal_rgb_root_names = (["x1", "x2", "x3"] for _ in range(2))
    pt.multispectral_image_data_groups, pt.thermal_rgb_image_data_groups = (
        {f"x{i + 1}": [p] for i, p in enumerate(first)} for _ in range(2))
    pt._filepath_to_root_cache = pt._ms_root_name_to_index = None
    pt.map_matching_roots()
    pt.group_slider.setMaximum(2)
    RI._show(pt, 0)
    screen.loaded("x1.png", "x2.png")
    close(screen, "x2.png")
    assert names(screen) == ["x1.png"] and pairs(screen) == ["x1", "x2+x3", "x3"]
    pt.undo()
    screen.loaded("x1.png", "x2.png")
    assert pairs(screen) == ["x1+x2", "x2+x3", "x3"]
    pt.root_offset = 0                                                  # (the same image in two windows)
    pt.map_matching_roots()
    RI._show(pt, 1)
    screen.pump(5, lambda: not pt._load_busy and len(pt.viewer_widgets) == 2)
    rec = pt.viewer_widgets[0]
    assert pt.remove_viewer(rec["viewer"]) and names(screen) == ["x2.png"] and pairs(screen)[1] == "x2"
    pt.undo()
    screen.pump(5, lambda: not pt._load_busy and len(pt.viewer_widgets) == 2)
    assert names(screen) == ["x2.png", "x2.png"] and pairs(screen)[1] == "x2+x2"


def test_the_previews_over_the_slider(screen, tmp_path, answer):
    """They follow the roots, also when they are still being made."""
    files = photos(tmp_path / "f", *(f"{c}.png" for c in "abcdef"))
    for i, f in enumerate(files):                                       # (each of one grey, to tell them apart)
        cv2.imwrite(f, np.full((H, W, 3), 40 * i + 20, dtype=np.uint8))
    screen.open(*files, batch=1)
    pt = screen.pt

    def shown():
        screen.pump(10, lambda: not pt._thumb_gen_running and len(pt._root_thumbnails) >= len(pt.root_names))
        return [pt._root_thumbnails[i][0].toImage().pixelColor(5, 5).red() for i in range(len(pt.root_names))]
    pt._generate_thumbnail_cache()
    assert shown() == [20, 60, 100, 140, 180, 220]
    pt._jump_to_index(2)
    screen.loaded("c.png")
    close(screen, "c.png")
    screen.loaded("d.png")
    assert {i: t[0].toImage().pixelColor(5, 5).red() for i, t in pt._root_thumbnails.items()} == {
        0: 20, 1: 60, 2: 140, 3: 180, 4: 220}                           # (moved, not made again)
    pt.undo()
    screen.loaded("c.png")
    assert {i: t[0].toImage().pixelColor(5, 5).red() for i, t in pt._root_thumbnails.items()} == {
        0: 20, 1: 60, 3: 140, 4: 180, 5: 220}
    pt._generate_thumbnail_cache()                                      # (taken out while they are being made)
    assert pt._thumb_gen_running
    pt.redo()
    assert shown() == [20, 60, 140, 180, 220]


def test_a_late_message_of_the_worker_that_makes_the_previews(screen, tmp_path, monkeypatch):
    """Python may clean up while it is on its way. (The worker's class was made for each run and went with it: CanoPie
    crashed, now and then, after the last picture.)"""
    screen.open(*photos(tmp_path / "f", "a.png", "b.png"), batch=1)
    pt, started = screen.pt, []
    screen.pump(10, lambda: not pt._thumb_gen_running)

    class Pool:
        start = staticmethod(started.append)
    with monkeypatch.context() as m:
        m.setattr(QtCore.QThreadPool, "globalInstance", staticmethod(lambda: Pool))
        for _ in range(2):
            pt._generate_thumbnail_cache()
            pt._thumb_gen_running = False
    first, second = started
    assert type(first) is type(second) and type(first.signals) is type(second.signals)
    pt._generate_thumbnail_cache()
    QtCore.QThreadPool.globalInstance().waitForDone()
    gc.collect()
    screen.pump(10, lambda: not pt._thumb_gen_running)
    assert sorted(pt._root_thumbnails) == [0, 1]


def test_its_layers_come_back_with_it(screen, tmp_path, answer):
    a, b, over = photos(tmp_path / "f", "a.png", "b.png", "over.png")
    screen.open(a, b)
    screen.add(a, b, over)                              # (b is an image of the project and a layer over a)
    screen.pt.open_layers_window(screen.viewers()["b.png"])
    w = screen.L.window
    close(screen, "b.png")
    screen.pump(0.1)
    assert [w.over.itemText(i) for i in range(w.over.count())] == ["a.png"]
    assert set(screen.viewers()["a.png"].layer_items) == {VL.norm(b), VL.norm(over)}
    screen.pt.undo()
    screen.loaded("a.png", "b.png")
    close(screen, "a.png")
    assert names(screen) == ["b.png"] and [os.path.basename(x["path"]) for x in screen.L.layers(a)] == ["b.png", "over.png"]
    screen.pt.undo()
    screen.loaded("a.png", "b.png")
    assert set(screen.viewers()["a.png"].layer_items) == {VL.norm(b), VL.norm(over)}
    w.close()


def test_not_while_a_root_is_loading_and_not_after_another_project(screen, tmp_path, monkeypatch, answer):
    a, b, c = photos(tmp_path / "f", "a.png", "b.png", "c.png")
    screen.open(a, b)
    screen.pt._load_busy = True
    monkeypatch.setattr(RI, "_tell", lambda _tab, text: screen.told.append(text))
    assert not screen.pt.remove_viewer(screen.viewers()["a.png"]) and "still being loaded" in screen.told[-1]
    screen.pt._load_busy = False
    assert names(screen) == ["a.png", "b.png"]
    close(screen, "a.png")
    screen.pt.add_images_to_root([a])                   # (added again by hand: Ctrl+Z has nothing to put back)
    screen.loaded("a.png", "b.png")
    screen.pt.undo()
    screen.pump(0.3)
    assert roots(screen) == [["b.png", "a.png"]]
    close(screen, "a.png")
    screen.pt.project_folder = str(tmp_path)            # (another project was opened in this tab since)
    screen.pt.undo()
    screen.pump(0.3)
    assert roots(screen) == [["b.png"]]
