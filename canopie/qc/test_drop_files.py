"""Images dropped on a tab: added to the root on screen, laid over an image as layers, or opened -- the user chooses."""
import os
import types

import numpy as np
import pytest
import tifffile
from PyQt5 import QtCore, QtGui, QtWidgets

from .. import viewer_layers as VL
from ..dropped_images import MANY, DroppedImagesDialog
from ..project_tab import ProjectTab
from .test_viewer_layers_screen import screen, textured  # noqa: F401 (a fixture)

pytestmark = [pytest.mark.io, pytest.mark.viewer]


def write(folder, *names):
    folder.mkdir(exist_ok=True)
    for n in names:
        tifffile.imwrite(str(folder / n), np.zeros((8, 8), np.uint8))
    return folder


@pytest.fixture
def folder(tmp_path):
    d = write(tmp_path / "flight", "a.tif", "b.tif", "c.tif", "d.tif")
    (d / "notes.txt").write_text("x")
    return d


@pytest.fixture
def tab(qapp, monkeypatch, tmp_path):
    """A real tab; which images it would show is recorded, none is loaded."""
    (tmp_path / "started_from").mkdir()
    monkeypatch.chdir(tmp_path / "started_from")      # (without a project, root_mapping.json is written there)
    tabs = QtWidgets.QTabWidget()
    pt = ProjectTab("drop-qc", tabs)
    monkeypatch.setattr(pt, "load_image_group", lambda *a, **k: None)
    tabs.addTab(pt, "x")
    tabs.resize(1000, 700)
    tabs.show()
    yield pt
    for attr in ("_poly_idle_timer", "_autosave_timer"):
        t = getattr(pt, attr, None)
        if t is not None:
            t.stop()
    pt.deleteLater()
    tabs.deleteLater()


def held(pt):
    """The images of the tab, root by root."""
    return [sorted(os.path.basename(p) for p in pt.multispectral_image_data_groups[r]) for r in pt.root_names]


def drop(pt, qapp, *paths, at=None):
    """Drag these over `at` (a widget of the tab; the title of the tab when it is None) and let go. The events go to
    the window, as those of the file manager do, and Qt looks there for the widget that takes them."""
    md = QtCore.QMimeData()
    md.setUrls([QtCore.QUrl.fromLocalFile(str(p)) for p in paths])
    win = pt.window()
    pos = at.mapTo(win, at.rect().center()) if at is not None else pt.mapTo(win, QtCore.QPoint(pt.width() // 2, 12))
    how = (QtCore.Qt.CopyAction, md, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
    for ev in (QtGui.QDragEnterEvent(pos, *how), QtGui.QDragMoveEvent(pos, *how),
               QtGui.QDropEvent(QtCore.QPointF(pos), *how)):
        if type(ev) is QtGui.QDragMoveEvent:                  # (Qt accepts the moves beforehand once a drag was let in)
            ev.setDropAction(QtCore.Qt.CopyAction)
            ev.accept()
        qapp.sendEvent(win.windowHandle(), ev)
        assert ev.isAccepted(), type(ev).__name__
    qapp.processEvents()


def answer(monkeypatch, choice, over=None):
    """Press that button of the real question (None: Cancel); returns the questions asked."""
    asked = []

    def exec_(dlg):
        asked.append(types.SimpleNamespace(
            said=dlg.text.text(), offered=list(dlg.buttons), titles={c: b.text() for c, b in dlg.buttons.items()},
            first=next(c for c, b in dlg.buttons.items() if b.isDefault()),
            windows=None if dlg.where is None else [dlg.where.itemText(i) for i in range(dlg.where.count())]))
        if over is not None:
            dlg.where.setCurrentIndex(dlg.where.findData(str(over)))
        b = dlg.buttons[choice] if choice else dlg.findChild(QtWidgets.QDialogButtonBox).buttons()[0]
        QtCore.QTimer.singleShot(0, b.click)
        return QtWidgets.QDialog.exec_(dlg)

    monkeypatch.setattr(DroppedImagesDialog, "exec_", exec_)
    return asked


# ---------------- a tab without images ----------------
def test_only_the_dropped_file(tab, qapp, folder, monkeypatch):
    asked = answer(monkeypatch, "files")
    drop(tab, qapp, folder / "b.tif")
    assert held(tab) == [["b.tif"]]
    assert len(asked) == 1 and "b.tif" in asked[0].said and "4 images" in asked[0].said
    assert asked[0].offered == ["files", "folder"] and asked[0].first == "files"


def test_only_the_dropped_files(tab, qapp, folder, monkeypatch):
    answer(monkeypatch, "files")
    drop(tab, qapp, folder / "d.tif", folder / "b.tif", folder / "notes.txt")
    assert held(tab) == [["b.tif", "d.tif"]]


def test_the_whole_folder(tab, qapp, folder, monkeypatch):
    answer(monkeypatch, "folder")
    drop(tab, qapp, folder / "b.tif")
    assert held(tab) == [["a.tif", "b.tif", "c.tif", "d.tif"]]


def test_no_question_when_there_is_nothing_to_choose(tab, qapp, folder, tmp_path, monkeypatch):
    other, asked = write(tmp_path / "other", "z.tif"), answer(monkeypatch, None)
    for paths, there in (([folder], ["a.tif", "b.tif", "c.tif", "d.tif"]),
                         ([folder / f"{n}.tif" for n in "abcd"], ["a.tif", "b.tif", "c.tif", "d.tif"]),
                         ([folder, other], ["a.tif", "b.tif", "c.tif", "d.tif", "z.tif"])):
        tab.reset_data_structures()
        drop(tab, qapp, *paths)
        assert held(tab) == [there]
    assert asked == []


# ---------------- a tab with images ----------------
def test_a_tab_in_use_asks_what_to_do(tab, qapp, folder, tmp_path, monkeypatch):
    other = write(tmp_path / "other", "x.tif", "y.tif", "z.tif")
    tab.open_image_paths([str(folder / "a.tif"), str(folder / "b.tif")], 1)      # (two roots)
    asked = answer(monkeypatch, None)
    drop(tab, qapp, other / "x.tif")
    assert held(tab) == [["a.tif"], ["b.tif"]]                    # cancelled: as it was
    assert asked[0].offered == ["root", "files", "folder"] and asked[0].first == "root"
    asked = answer(monkeypatch, "root")
    drop(tab, qapp, other / "x.tif")
    assert held(tab) == [["a.tif", "x.tif"], ["b.tif"]]           # the root on screen
    assert tab.get_root_by_filepath(str(other / "x.tif")) == tab.root_names[0]
    drop(tab, qapp, other)                                        # a folder asks too: it would replace the images
    assert held(tab) == [["a.tif", "x.tif", "y.tif", "z.tif"], ["b.tif"]] and asked[1].offered == ["root", "files"]
    answer(monkeypatch, "files")
    drop(tab, qapp, other / "z.tif", other / "y.tif")
    assert held(tab) == [["y.tif", "z.tif"]]                      # in place of the others


def test_an_image_of_the_project_is_not_added_twice(tab, qapp, folder, monkeypatch):
    told = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", lambda *a, **k: told.append(a[2]))
    tab.open_image_paths([str(folder / f"{n}.tif") for n in "abc"], 2)           # a, b | c
    answer(monkeypatch, "root")
    drop(tab, qapp, folder / "a.tif", folder / "c.tif", folder / "d.tif")
    assert held(tab) == [["a.tif", "b.tif", "d.tif"], ["c.tif"]]
    assert len(told) == 1 and "a.tif (this root)" in told[0] and "c.tif (root Selection2)" in told[0]
    assert "d.tif" not in told[0]


def test_many_images_are_rather_opened(tab, qapp, folder, tmp_path, monkeypatch):
    many = write(tmp_path / "many", *[f"{i:03d}.tif" for i in range(MANY + 1)])
    tab.open_image_paths([str(folder / "a.tif")], 10)
    asked = answer(monkeypatch, None)
    drop(tab, qapp, many)
    assert asked[0].first == "files" and f"{MANY + 1} images" in asked[0].said


def test_a_folder_without_images_leaves_the_tab_as_it_was(tab, qapp, folder, tmp_path, monkeypatch):
    told = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a, **k: told.append(a[2]))
    tab.open_image_paths([str(folder / "a.tif")], 10)
    drop(tab, qapp, write(tmp_path / "empty"))
    assert held(tab) == [["a.tif"]] and len(told) == 1


# ---------------- on screen, with images that load ----------------
def test_an_image_dropped_after_a_folder_is_shown(screen, qapp, tmp_path, monkeypatch):  # noqa: F811
    """One root after another: the roots were looked up in the names of those before, and nothing was shown."""
    (tmp_path / "f").mkdir()
    textured(tmp_path / "f" / "a.tif")
    b = textured(tmp_path / "b.tif")
    drop(screen.pt, qapp, tmp_path / "f")
    screen.loaded("a.tif")
    answer(monkeypatch, "files")
    drop(screen.pt, qapp, b)
    screen.loaded("b.tif")
    assert screen.pt.get_root_by_filepath(str(b)) == screen.pt.get_current_root_name()


def test_dropped_on_a_window_it_can_go_inside(screen, qapp, tmp_path, monkeypatch):  # noqa: F811
    a, b = textured(tmp_path / "a.tif"), textured(tmp_path / "b.tif", seed=2)
    c, d = textured(tmp_path / "c.tif", 10, 10, 1.0, 100, 90), textured(tmp_path / "d.tif", 5, 5, 1.0, 100, 90)
    va, vb = screen.open(a, b)
    asked = answer(monkeypatch, "layers")
    drop(screen.pt, qapp, c, at=vb.viewport())
    screen.settled()
    assert asked[0].offered == ["root", "layers", "files", "folder"] and asked[0].first == "layers"
    assert asked[0].windows is None and "b.tif" in asked[0].said and "b.tif" in asked[0].titles["layers"]
    assert list(vb.layer_items) == [VL.norm(c)] and not va.layer_items
    # beside the windows: the user says over which image
    asked = answer(monkeypatch, "layers", over=a)
    drop(screen.pt, qapp, c, d)
    screen.settled()
    assert asked[0].first == "root" and asked[0].windows == ["a.tif", "b.tif"]
    assert [os.path.basename(x["path"]) for x in screen.L.layers(a)] == ["c.tif", "d.tif"]
    assert list(va.layer_items) == [VL.norm(c)] == list(vb.layer_items)      # (the first of them is on screen)
    assert held(screen.pt) == [["a.tif", "b.tif"]] and not screen.told


def test_added_to_the_root_it_has_a_window_and_the_rest_stays(screen, qapp, tmp_path, monkeypatch):  # noqa: F811
    a, b = textured(tmp_path / "a.tif"), textured(tmp_path / "b.tif", seed=2)
    layer = textured(tmp_path / "layer.tif", 10, 10, 1.0, 100, 90)
    screen.open(a)
    screen.add(a, layer)
    screen.pt.all_polygons = {"tree1": {str(a): {"name": "tree1", "root": "1", "type": "polygon", "coord_space": "image",
                                                 "image_ref_size": {"w": 600, "h": 480},
                                                 "points": [(50, 50), (200, 50), (200, 200)]}}}
    answer(monkeypatch, "root")
    drop(screen.pt, qapp, b, at=screen.viewers()["a.tif"].viewport())
    screen.loaded("a.tif", "b.tif")
    assert list(screen.viewers()["a.tif"].layer_items) == [VL.norm(layer)]
    assert list(screen.pt.all_polygons["tree1"]) == [str(a)]
    assert len(screen.pt.all_polygons["tree1"][str(a)]["points"]) == 3


def test_a_project_of_two_folders_takes_one_more_image(screen, qapp, tmp_path, monkeypatch):  # noqa: F811
    """Two cameras: it goes to the root on screen and stays there, whichever root is looked at next."""
    for d, names in (("ms", ("IMG_0001_1.tif", "IMG_0002_1.tif")), ("th", ("IMG_0001_9.tif", "IMG_0002_9.tif"))):
        (tmp_path / d).mkdir()
        for i, n in enumerate(names):
            textured(tmp_path / d / n, seed=i)
    x = textured(tmp_path / "x.tif", seed=7)
    folders = iter([str(tmp_path / "ms"), str(tmp_path / "th")])
    monkeypatch.setattr(QtWidgets.QFileDialog, "getExistingDirectory", lambda *a, **k: next(folders))
    monkeypatch.setattr(screen.pt, "matching_roots_dialog", lambda: None)
    screen.pt.open_folder()
    screen.loaded("IMG_0001_1.tif", "IMG_0001_9.tif")
    asked = answer(monkeypatch, "root")
    drop(screen.pt, qapp, x)
    screen.loaded("IMG_0001_1.tif", "IMG_0001_9.tif", "x.tif")
    assert asked[0].offered[0] == "root" and asked[0].first == "root"
    screen.pt.next_group()
    screen.loaded("IMG_0002_1.tif", "IMG_0002_9.tif")
    screen.pt.prev_group()
    screen.loaded("IMG_0001_1.tif", "IMG_0001_9.tif", "x.tif")


@pytest.mark.parametrize("save", ["project", "quick"])
def test_what_was_dropped_comes_back_with_the_project(screen, qapp, tmp_path, monkeypatch, save):  # noqa: F811
    """An image added from another folder, and a layer. (That needs a project to remember a folder for each image:
    root_mapping.py, 3cbc446.)"""
    pytest.importorskip("canopie.root_mapping", reason="without it a root has the images of one folder only")
    (tmp_path / "f").mkdir()
    (tmp_path / "project").mkdir()
    a, x = textured(tmp_path / "f" / "a.tif"), textured(tmp_path / "x.tif", seed=2)
    layer = textured(tmp_path / "layer.tif", 10, 10, 1.0, 100, 90)
    monkeypatch.setattr(QtWidgets.QFileDialog, "getExistingDirectory", lambda *_a, **_k: str(tmp_path / "project"))
    screen.open(a)
    if save == "quick":
        screen.pt.save_project()                    # (the project exists already when the image is added)
        screen.loaded("a.tif")
    answer(monkeypatch, "root")
    drop(screen.pt, qapp, x)
    screen.loaded("a.tif", "x.tif")
    answer(monkeypatch, "layers")
    drop(screen.pt, qapp, layer, at=screen.viewers()["x.tif"].viewport())
    screen.settled()
    screen.pt.save_project_quick(skip_recompute=True) if save == "quick" else screen.pt.save_project()
    pt = screen.new_tab()
    pt.load_project(str(tmp_path / "project"))
    screen.loaded("a.tif", "x.tif")
    assert {os.path.normcase(v.image_data.filepath) for v in screen.viewers().values()} \
        == {os.path.normcase(str(a)), os.path.normcase(str(x))}
    assert list(screen.viewers()["x.tif"].layer_items) == [VL.norm(layer)]
    assert not screen.viewers()["a.tif"].layer_items
