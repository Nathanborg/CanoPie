"""File > Change Batch Size leaves the files of the polygons alone.

It wrote the new root number into each of them. For 32,000 files that took 14 minutes, the window frozen all the while:
Windows' virus scanner checks a file when it is first opened. The number in a file means nothing now; whoever reads one
takes the number of its image. Everything goes through the real tab, with the helpers of test_root_mapping.py.
"""
import gc
import os
import weakref

import pytest
from PyQt5 import QtCore, QtWidgets

from .. import shapefile_io
from ..project_tab import DeletePolygonCommand, ProjectTab
from .test_root_mapping import (BOTH, app, batch, crowns, gps, make_thumbnails, opened_lazily, pixels,  # noqa: F401
                                plain, roots, seen_twice, shown, with_crowns)

pytestmark = [pytest.mark.io]
NAMES = "IMG_1.tif", "IMG_2.tif", "1.tif", "IMG_10.tif", "IMG_11.tif"       # (one begins or ends like another)
GROUPS = "elm_2", "oak", "random_shape_5"


def files(app):
    """What is in the files of the crowns, and when they were written."""
    folder = os.path.join(app.project, "polygons")
    paths = [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith("_polygons.json")]
    return {os.path.basename(p): (open(p, "rb").read(), os.stat(p).st_mtime_ns) for p in paths}


def numbers(t):
    """The root number each crown has: that of its image."""
    found = {(name, plain([p])[0]): dict.get(record, "root") for name, records in t.all_polygons.items()
             for p, record in records.items()}
    of_images = {plain([p])[0]: str(t.root_id_mapping[root]) for root, images in t.multispectral_image_data_groups.items()
                 for p in images}
    assert found == {(name, p): of_images[p] for name, p in found}
    return found


def test_no_file_of_a_crown_is_opened(app, monkeypatch):
    """That is what took the time. (No clock here: a fast disk, or no virus scanner, would hide it.)"""
    with_crowns(app, app.images("a", *NAMES), 3)
    t, before, opened, real = app.opened(), files(app), [], open
    with monkeypatch.context() as m:
        m.setattr("builtins.open", lambda f, *a, **k: opened.append(os.path.dirname(str(f))) or real(f, *a, **k))
        batch(app, t, 1)
    assert app.project in opened and os.path.join(app.project, "polygons") not in opened
    assert files(app) == before and len(before) == 10
    assert app.asked[-1] == "Batch size updated to 1.\nImages re-grouped into 5 roots."


@pytest.mark.parametrize("size", [1, 2, 4, 9])
def test_crowns_have_the_number_of_their_image(app, viewer_factory, size):
    """In the tab, and when the project is opened again: from the overview of the crowns, and from their files."""
    images = app.images("a", *NAMES)
    with_crowns(app, images, 3, crowns=GROUPS)
    t = batch(app, app.opened(), size)
    want = numbers(t)
    assert want == {(c, p): str(i // size + 1) for c in GROUPS for i, p in enumerate(plain(images))}
    for _ in range(2):
        t = app.opened()
        assert numbers(t) == want
        assert seen_twice(t, viewer_factory, images) == [list(GROUPS)] * 5
        assert numbers(t) == want                           # (their files, with the former numbers, are read now)
        os.remove(os.path.join(app.project, "polygons", "_overview.json"))


def test_two_images_of_one_name(app, viewer_factory):
    """The files of both got the number of the last one."""
    (x, y), (other,) = app.images("a", "x.tif", "y.tif"), app.images("b", "x.tif")
    t = with_crowns(app, [x, y, other], 3)
    del t.all_polygons["elm"][x], t.all_polygons["oak"][other]
    t.save_polygons_to_json()
    app.saved(t)
    t = batch(app, app.opened(), 1)
    for t in (t, app.opened()):
        assert seen_twice(t, viewer_factory, [x, y, other]) == [["oak"], BOTH, ["elm"]]
        numbers(t)


def test_crowns_of_an_image_that_was_filtered_out(app, viewer_factory):
    """They are there when the image is back. (IMG_10 was taken for IMG_1, and its files got the number of that root.)"""
    images = app.images("a", *NAMES)
    with_crowns(app, images, 1)
    t = app.opened()
    app.filter_out(t, images[3])
    app.saved(t)
    before = files(app)
    t = batch(app, app.opened(), 2)
    assert files(app) == before and "oak_IMG_10_polygons.json" in before
    t = app.picked(images, 2)                               # (its polygons are read from the files that are there)
    t.project_folder = app.project
    assert [crowns(shown(t, viewer_factory, p)) for p in images] == [BOTH] * 5


@pytest.mark.parametrize("folder", ["", "new"], ids=["none chosen", "one chosen"])
def test_a_project_without_a_folder(app, viewer_factory, folder):
    """It asks for one, to save the project."""
    images = app.images("a", *NAMES)
    t = with_crowns(app, images, 3)
    t.project_folder, before = None, files(app)
    chosen = folder and os.path.join(app.where, folder)
    app.patch.setattr(QtWidgets.QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: chosen))
    batch(app, t, 2)
    assert files(app) == before
    want = numbers(t)
    assert sorted(set(want.values())) == ["1", "2", "3"]
    if folder:
        app.project = chosen
        t = app.opened()
        assert numbers(t) == want and seen_twice(t, viewer_factory, images) == [BOTH] * 5


def test_closed_half_way(app, viewer_factory, monkeypatch):
    """Between root_mapping.json and project.json: the project opens as it was, not with half of each."""
    class Killed(BaseException):
        pass

    def write(f, mode="r", *a, real=open, **k):
        if str(f) == app.json and "w" in mode:
            raise Killed
        return real(f, mode, *a, **k)
    images = app.images("a", *NAMES)
    former = roots(with_crowns(app, images, 3))
    t = app.opened()
    with monkeypatch.context() as m, pytest.raises(Killed):
        m.setattr("builtins.open", write)
        batch(app, t, 1)
    assert len(app.mapping()) == 5                          # (the new roots)
    t = app.opened()
    assert roots(t) == former
    assert set(numbers(t).values()) == {"1", "2"} and seen_twice(t, viewer_factory, images) == [BOTH] * 5


@pytest.mark.parametrize("on_screen", [True, False], ids=["", "its image is not on the screen"])
@pytest.mark.parametrize("first", ["delete", "change"])
def test_a_deleted_crown_comes_back(app, viewer_factory, first, on_screen):
    """Undo takes it from its file, and the number there is that of the former root."""
    images = app.images("a", *NAMES)
    with_crowns(app, images, 3)
    t = app.opened()
    path = next(p for p in t.all_polygons["oak"] if p.endswith("IMG_10.tif"))
    if first == "change":
        batch(app, t, 1)
    v = shown(t, viewer_factory, path)
    t.undo_stack.push(DeletePolygonCommand(t, "oak", path))
    assert crowns(v) == ["elm"]
    if first == "delete":
        batch(app, t, 1)
    if not on_screen:
        t.viewer_widgets = []
    t.undo()
    assert len(numbers(t)) == 10
    assert crowns(shown(t, viewer_factory, path)) == BOTH
    app.saved(t)
    assert seen_twice(app.opened(), viewer_factory, images) == [BOTH] * 5


def test_crowns_that_are_only_in_their_files(app, viewer_factory):
    """load_polygons looks there when it has none for an image. ("*_1_polygons.json" finds those of IMG_1 too.)"""
    images = app.images("a", *NAMES)
    with_crowns(app, images, 3)
    t = batch(app, app.opened(), 1)
    t.all_polygons = {}
    assert [crowns(shown(t, viewer_factory, p)) for p in images] == [BOTH] * 5


def test_the_roots_in_a_shapefile(app):
    """The files of the crowns are read for it, with the former numbers in them."""
    gps(app)
    with_crowns(app, app.images("a", *NAMES), 3)
    t = batch(app, opened_lazily(app), 1)
    t.analysis_options = {}
    t.save_polygons_to_csv(options={"processing_params": ("sequential", 1, False), "export_shapefile": True})
    tables = [os.path.join(d, f) for d, _, names in os.walk(app.where) for f in names if f.endswith(".dbf")]
    assert {(r["group"], r["filename"], str(r["root"])) for f in tables for r in shapefile_io.read_dbf(f)} == {
        (name, image, str(i)) for name in BOTH for i, image in enumerate(NAMES, 1)}


def test_thumbnails_of_the_former_roots(app, qapp, monkeypatch):
    """They are still being made when the batch size is changed once more: the slider shows those of the new roots."""
    workers = []

    class Pool:
        start = staticmethod(workers.append)
    monkeypatch.setattr(QtCore.QThreadPool, "globalInstance", staticmethod(Pool))
    monkeypatch.setattr(ProjectTab, "_generate_thumbnail_cache", make_thumbnails)
    t = app.saved(app.picked(pixels(app.images("a", *NAMES)), 1))
    batch(app, batch(app, t, 3), 2)
    for worker in reversed(workers):
        worker.run()
        qapp.processEvents()
    assert {i: len(images) for i, images in t._root_thumbnails.items()} == {0: 2, 1: 2, 2: 1}


def test_thumbnails_that_arrive_late(app, qapp, monkeypatch):
    """Their worker is done, Python tidies up, and then the window gets its messages. The worker's class was gone by
    then: CanoPie crashed while it saved the project with the new batch size."""
    monkeypatch.setattr(ProjectTab, "_generate_thumbnail_cache", make_thumbnails)
    t, pool, classes = app.picked(pixels(app.images("a", *NAMES)), 3), QtCore.QThreadPool.globalInstance(), []
    qapp.processEvents()

    class Pool:
        @staticmethod
        def start(worker):
            classes.append(weakref.ref(type(worker)))
            pool.start(worker)
    monkeypatch.setattr(QtCore.QThreadPool, "globalInstance", staticmethod(lambda: Pool))
    t._thumb_gen_running = False
    t._generate_thumbnail_cache()
    pool.waitForDone()
    gc.collect()
    if classes[0]() is None:
        QtCore.QCoreApplication.removePostedEvents(None)    # (or the crash takes the other tests with it)
    assert classes[0]() is not None
    qapp.processEvents()
    assert {i: len(images) for i, images in t._root_thumbnails.items()} == {0: 3, 1: 2} and not t._thumb_gen_running
