"""The ML Manager tells which polygons a training, the thumbnails and the masks go on without.

Only the log said so. A training whose image was gone gave a model without that class, and one part of an image that a
server refused ended the training, or the thumbnails, without a message. The masks of two images of one name in two
folders replaced one another, and the points of a set were one pixel in the middle of them."""
import csv
import os
import pickle
import re

import cv2
import numpy as np
import pytest
import tifffile
from PyQt5 import QtWidgets

from .. import lazy_analysis as LA
from .. import machine_learning_manager as ML
from .. import project_tab as PT
from . import test_layer_values as TL
from .test_refused_tile import REFUSED, _no_pauses, boxes, flight, square, three  # noqa: F401 (two fixtures)
from .test_viewer_layers_screen import screen  # noqa: F401 (a fixture)

pytestmark = [pytest.mark.ml, pytest.mark.io, pytest.mark.extraction]

W, H = 400, 300
GONE, BROKEN = "the image was not found", "the image could not be read"
OUTSIDE, INVALID = "it lies outside the image", "its points are not valid"


class Manager:
    """The ML Manager of a project, whose dialogs are answered: run("train_models", polygons) -> (kind, text) of its boxes."""

    def __init__(self, screen, make, folder, monkeypatch):
        self.pt, self.make, self.folder = screen.pt, make, folder
        self.seen, self.asked, self.yes = boxes(screen, monkeypatch), [], True
        self.window, self.expressions = 0, None             # (of the dialog of the bands: 0 is 1 x 1, 1 is 3 x 3)
        (folder / "project").mkdir()
        (folder / "out").mkdir()
        self.pt.project_folder, self.pt.project_name = str(folder / "project"), "project"

        def accept(dialog):
            for each in dialog.findChildren(QtWidgets.QListWidget):
                if each.count() and not each.selectedItems():
                    each.item(0).setSelected(True)
            if hasattr(dialog, "window_combo"):
                dialog.window_combo.setCurrentIndex(self.window)
                if self.expressions:
                    type(dialog).get_selected_band_indices = lambda _s: []
                    type(dialog).get_selected_expressions = lambda _s: self.expressions
                    type(dialog).get_all_feature_names = lambda _s: [name for name, _x in self.expressions]
            return QtWidgets.QDialog.Accepted

        def question(_w, title, text, *a):
            if title == "Classes Without Pixels":
                self.asked.append(self.short(text))
            return QtWidgets.QMessageBox.Yes if self.yes else QtWidgets.QMessageBox.No
        monkeypatch.setattr(QtWidgets.QDialog, "exec_", accept)
        monkeypatch.setattr(QtWidgets.QMessageBox, "question", staticmethod(question))
        monkeypatch.setattr(QtWidgets.QInputDialog, "getInt", staticmethod(lambda _p, _t, _l, value=0, *a, **k: (min(value, 20), True)))
        monkeypatch.setattr(QtWidgets.QInputDialog, "getItem", staticmethod(lambda _p, _t, _l, items, at=0, *a, **k: (items[at], True)))
        monkeypatch.setattr(QtWidgets.QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(folder / "out")))

    def short(self, text):
        text = re.sub(r"\w+_\d{8}_\d{6}_classes", "model_classes", text.replace(str(self.folder), "."))
        return text.replace("\\", "/")

    def run(self, what, polygons=None):
        if polygons is not None:
            self.pt.all_polygons, self.pt._poly_norm_index_invalid = polygons, True
        manager = self.make(self.pt)
        for i in range(manager.list_widget.count()):
            manager.list_widget.item(i).setSelected(True)
        self.seen.clear()
        self.asked.clear()
        getattr(manager, what)()
        return [(kind, self.short(text)) for kind, text in self.seen]

    def files(self):
        return sorted(os.listdir(self.folder / "out"))

    def table(self, name):
        with open(self.folder / "out" / name, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def models(self):
        folder, out = self.folder / "project" / "Machine_learning_models", []
        for f in sorted(os.listdir(folder)) if folder.exists() else []:
            if f.endswith(".pkl"):
                with open(folder / f, "rb") as g:
                    out.append(pickle.load(g))
        return out


@pytest.fixture
def ml(screen, ml_manager_factory, tmp_path, monkeypatch):  # noqa: F811
    return Manager(screen, ml_manager_factory, tmp_path, monkeypatch)


@pytest.fixture
def good(tmp_path):
    return TL.plain(tmp_path, "good.tif", TL.noise(H, W, 3, np.uint8, 0))


def of(name, x=40, y=40, n=30, **more):
    return dict(square(name, x, y, n, (W, H)), **more)


def lost_ones(folder, good):
    """Polygons that nothing can be had of: {group: {file: record}}, and why."""
    broken, gone = folder / "broken.tif", str(folder / "gone.tif")
    broken.write_bytes(b"not a picture")
    return ({"lost": {gone: of("lost")}, "torn": {str(broken): of("torn")}, "far": {good: of("far", 900, 900)},
             "bad": {good: of("bad", points=[[1, 2, 3], [4, 5, 6]])}},
            {"lost in gone.tif: " + GONE, "torn in broken.tif: " + BROKEN})


def told(text):
    """The list at the end of a box: (its first line, its other lines)."""
    first, *lines = text.split("\n\n")[-1].splitlines()
    return first, set(lines)


SAVED = "Saved model bundle(s):\n\n./project/Machine_learning_models/model_classes{}_feat{}.pkl"


# ---------------- the training ----------------
def test_a_training_goes_on_without_a_polygon_that_a_server_refuses(ml, flight):
    three(ml.pt, flight)
    ml.pt.all_polygons["b2"] = {flight.ref: square("b2", 100, 300)}
    ml.pt.all_polygons["b"][flight.ref]["name"] = "crown 7"
    assert ml.run("train_models") == [("warning", SAVED.format(3, 3) + "\n\n1 polygon has no pixels in the training:\n"
                                       f"crown 7 (b) in flight.cogref: {REFUSED}")]
    assert ml.asked == ["No pixels for b.\n\n1 polygon has no pixels in the training:\n"
                        f"crown 7 (b) in flight.cogref: {REFUSED}\n\nTrain a model of the other 3 classes?"]
    model, = ml.models()
    assert model["label_names"] == ["a", "b2", "c"] and model["meta"]["notes"].endswith("groups: a, b2, c")
    flight.refuse(ml.pt)                                   # ... and without a failure it is as it was
    assert ml.run("train_models") == [("information", SAVED.format(4, 3))] and not ml.asked
    assert ml.models()[-1]["label_names"] == ["a", "b", "b2", "c"]


def test_a_training_tells_every_reason(ml, good, tmp_path, monkeypatch):
    lost, why = lost_ones(tmp_path, good)
    grey = str(tmp_path / "grey.tif")
    tifffile.imwrite(grey, TL.noise(H, W, 3, np.uint8, 0)[:, :, 0], photometric="minisblack")
    (kind, text), = ml.run("train_models", {
        "one": {good: of("one"), grey: of("one"), **lost["lost"], **lost["torn"]}, "two": {good: of("two", 140, 90)}})
    first, lines = told(text)
    assert kind == "warning" and first == "3 polygons have no pixels in the training:" and not ml.asked
    assert lines == {w.replace(" in", " (one) in", 1) for w in why} | {"one in grey.tif: the image has only 1 band"}
    first, lines = told(ml.run("train_models", {"one": {good: of("one")}, "two": {good: of("two", 140, 90)}, **{
        k: lost[k] for k in ("far", "bad")}})[0][1])
    assert lines == {f"{k} in good.tif: no pixel with data lies in it" for k in ("far", "bad")}


def test_a_polygon_too_large_to_be_read_and_one_at_the_edge(ml, good, monkeypatch):
    monkeypatch.setattr(PT, "_EXPORT_LAZY_THRESHOLD_BYTES", 1)
    monkeypatch.setattr(LA, "_FULL_MATERIALIZE_LIMIT_BYTES", 100 * 100 * 3 * 4)
    ml.window = 1
    (_kind, text), = ml.run("train_models", {
        "one": {good: of("one")}, "two": {good: of("two", 140, 90)}, "large": {good: of("large", 10, 10, 200)},
        "edge": {good: of("edge", points=[[0, 7]], type="point")}})
    assert told(text) == ("2 polygons have no pixels in the training:", {
        "large in good.tif: too large to be read at once", "edge in good.tif: no pixel in it has data all around (3 x 3)"})


def test_a_model_without_a_class_is_made_only_when_the_user_says_so(ml, good, tmp_path):
    lost, _why = lost_ones(tmp_path, good)
    classes = {"one": {good: of("one")}, "two": {good: of("two", 140, 90)}, **lost}
    ml.yes = False
    assert ml.run("train_models", classes) == [] and not ml.models()
    asked, = ml.asked
    assert asked.startswith("No pixels for bad, far, lost, torn.\n\n4 polygons have no pixels in the training:\n")
    assert asked.endswith("\n\nTrain a model of the other 2 classes?")


def test_one_class_is_not_enough_for_a_model(ml, good, tmp_path):
    lost, _why = lost_ones(tmp_path, good)
    kinds = ml.run("train_models", {"one": {good: of("one")}, "lost": lost["lost"]})
    assert kinds == [("warning", "Only the class one has pixels: a model needs two.\n\n"
                      f"1 polygon has no pixels in the training:\nlost in gone.tif: {GONE}")]
    ml.expressions = [("x", "b9/b1")]                       # (a band that no image has)
    (kind, text), = ml.run("train_models", {"one": {good: of("one")}, "two": {good: of("two", 140, 90)}})
    assert kind == "warning" and text.startswith("No valid training pixels could be collected.\n\n2 polygons have no ")
    assert told(text)[1] == {f"{k} in good.tif: an expression cannot be computed from its bands" for k in ("one", "two")}
    assert not ml.asked and not ml.models()


def test_an_error_on_one_image_does_not_end_the_training(ml, good, tmp_path, monkeypatch):
    other, real = TL.plain(tmp_path, "other.tif", TL.noise(H, W, 3, np.uint8, 1)), ML.MachineLearningManager._sample_training_file

    def sample(self, group, path, *a, **k):
        if path == other:
            raise MemoryError("Unable to allocate 9 GiB")
        return real(self, group, path, *a, **k)
    monkeypatch.setattr(ML.MachineLearningManager, "_sample_training_file", sample)
    (kind, text), = ml.run("train_models", {"one": {good: of("one"), other: of("one")}, "two": {good: of("two", 140, 90)}})
    assert kind == "warning" and told(text)[1] == {"one in other.tif: not enough memory"} and len(ml.models()) == 1


# ---------------- thumbnails and masks ----------------
@pytest.mark.parametrize("what, title, one", [("generate_thumbnails", "Saved in ./out", "thumbnail"),
                                              ("generate_segmentation_images", "Masks + CSV saved to:\n./out", "mask")])
def test_thumbnails_and_masks_tell_every_reason(ml, good, tmp_path, what, title, one):
    lost, why = lost_ones(tmp_path, good)
    present = {"one": {good: of("one")}, "two": {good: of("two", 140, 90)}}
    assert ml.run(what, present) == [("information", title)]
    files = {f: open(tmp_path / "out" / f, "rb").read() for f in ml.files()}
    (kind, text), = ml.run(what, {**lost, **present})
    assert kind == "warning" and text.startswith(title + "\n\n4 polygons have no ") and told(text) == (
        f"4 polygons have no {one}:", why | {f"far in good.tif: {OUTSIDE}", f"bad in good.tif: {INVALID}"})
    assert files == {f: open(tmp_path / "out" / f, "rb").read() for f in ml.files()}       # (nothing else is changed)


def test_thumbnails_go_on_after_a_part_that_a_server_refuses(ml, flight):
    three(ml.pt, flight)
    assert ml.run("generate_thumbnails") == [("warning", "Saved in ./out\n\n1 polygon has no thumbnail:\n"
                                              f"b in flight.cogref: {REFUSED}")]
    assert ml.files() == ["a_0_flight_RGB.jpg", "c_0_flight_RGB.jpg", "thumbnail_properties.csv"]
    assert [r["group_name"] for r in ml.table("thumbnail_properties.csv")] == ["a", "c"]


def test_masks_go_on_when_a_server_is_gone(ml, flight, good):
    flight.srv.shutdown()
    flight.srv.server_close()
    (kind, text), = ml.run("generate_segmentation_images", {"one": {flight.ref: square("one", 40, 40), good: of("one")}})
    assert kind == "warning" and told(text)[1] == {f"one in flight.cogref: {BROKEN}"}
    assert ml.files() == ["good_mask.png", "segmentation_labels.csv"]


@pytest.mark.parametrize("what, name", [("generate_thumbnails", "one_0_good_RGB.jpg"),
                                        ("generate_segmentation_images", "good_mask.png")])
def test_a_file_that_cannot_be_written_is_told(ml, good, monkeypatch, what, name):
    real = cv2.imwrite
    monkeypatch.setattr(cv2, "imwrite", lambda path, *a: False if os.path.basename(path) == name else real(path, *a))
    (kind, text), = ml.run(what, {"one": {good: of("one")}})
    assert kind == "warning" and told(text)[1] == {f"one in good.tif: {name} could not be written"}


def test_a_table_of_thumbnails_that_is_open_elsewhere_is_told(ml, good, monkeypatch):
    def write(*a):
        raise PermissionError(13, "Permission denied")
    monkeypatch.setattr(ML, "_write_thumbnail_sidecar_csv", write)
    assert ml.run("generate_thumbnails", {"one": {good: of("one")}}) == [
        ("warning", "Saved in ./out\n\nthumbnail_properties.csv could not be written: [Errno 13] Permission denied")]


@pytest.mark.parametrize("large", [False, True])
def test_images_of_one_name_keep_their_own_files(ml, tmp_path, monkeypatch, large):
    days, places = [], [(40, 40), (200, 200), (300, 20)]
    for i, day in enumerate(("day1", "day2", os.path.join("late", "day2"))):
        os.makedirs(tmp_path / day)
        days.append(TL.plain(tmp_path / day, "ortho.tif", TL.noise(H, W, 3, np.uint8, i)))
    polygons = {"crown": {f: of("crown", *at) for f, at in zip(days, places)}}
    if large:                                              # (a mask past the largest PNG is a TIFF)
        monkeypatch.setattr(ML, "_MASK_PNG_MAX_PIXELS", 100)
    assert ml.run("generate_segmentation_images", polygons)[0][0] == "information"
    end, read = (".tif", tifffile.imread) if large else (".png", lambda p: cv2.imread(p, cv2.IMREAD_UNCHANGED))
    names = [n + "ortho_mask" + end for n in ("", "day2_", "day2_2_")]
    assert ml.files() == sorted(names + ["segmentation_labels.csv"])
    for name, (x, y) in zip(names, places):
        ys, xs = np.nonzero(read(str(tmp_path / "out" / name)))
        assert (xs.min(), ys.min(), len(xs)) == (x, y, 31 * 31), name
    for f in ml.files():
        os.remove(tmp_path / "out" / f)
    assert ml.run("generate_thumbnails", polygons)[0][0] == "information"
    rows = ml.table("thumbnail_properties.csv")
    assert [r["image_file"] for r in rows] == days and len({r["thumbnail_file"] for r in rows}) == 3
    assert {r["thumbnail_file"] for r in rows} < set(ml.files())


def test_each_point_of_a_set_is_a_pixel_of_the_mask(ml, good, tmp_path):
    dots = [[10.7, 10.2], [100, 50], [200, 200], [900, 40]]                       # (the last one lies beside the image)
    (kind, text), = ml.run("generate_segmentation_images", {
        "beside": {good: of("beside", points=[[-5, 10], [900, 40]], type="point")},
        "dots": {good: of("dots", points=dots, type="point")}, "one": {good: of("one", 300, 200)},
        "old": {good: {"name": "old", "points": [{"x": 5, "y": 6}], "type": "point"}}})
    mask, labels = cv2.imread(str(tmp_path / "out" / "good_mask.png"), cv2.IMREAD_UNCHANGED), {
        r["group_name"]: int(r["object_id"]) for r in ml.table("segmentation_labels.csv")}
    at = {name: sorted(zip(*(v.tolist() for v in np.nonzero(mask == n)[::-1]))) for name, n in labels.items()}
    assert at["dots"] == [(10, 10), (100, 50), (200, 200)] and at["old"] == [(5, 6)] and len(at["one"]) == 31 * 31
    assert "beside" not in at and kind == "warning" and told(text)[1] == {f"beside in good.tif: {OUTSIDE}"}
