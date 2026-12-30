"""Saving a project with many crowns: closing its tab with Yes, and File > Save Project."""
import json
import os
import shutil
from collections import Counter

import numpy as np
import pytest
from PyQt5 import QtCore, QtWidgets

from .. import polygon_lod
from ..project_tab import ProjectTab
from .test_refresh_viewer import N, ring, saved  # noqa: F401 (saved: a fixture)
from .test_root_mapping import app, opened_lazily, with_crowns  # noqa: F401 (app: a fixture)
from .test_viewer_layers_screen import save_in, screen  # noqa: F401 (screen: a fixture)

pytestmark = [pytest.mark.polygons, pytest.mark.io]


@pytest.fixture(autouse=True)
def _none_is_read_by_the_view(monkeypatch):
    """(Half a second after they are drawn, the exact outlines of the crowns on screen are read.)"""
    monkeypatch.setattr(ProjectTab, "_refine_visible_polygon_lod", lambda self, viewer: False)


def records(pt):
    return [r for files in pt.all_polygons.values() for r in files.values()]


def files(folder):
    """The files of the crowns: their times and what they say."""
    return {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in folder.glob("*_polygons.json")}


@pytest.fixture
def opened(monkeypatch):
    """The files of crowns that are opened, copied or put in place, by name."""
    names = []

    def seen(real):
        def f(path, *a, **k):
            for p in (path, *a[:1]):
                if "_polygons.json" in str(p):
                    names.append(os.path.basename(str(p)).replace(".tmp", ""))
            return real(path, *a, **k)
        return f
    monkeypatch.setattr("builtins.open", seen(open))
    monkeypatch.setattr(os, "replace", seen(os.replace))
    monkeypatch.setattr(QtCore.QFile, "copy", staticmethod(seen(QtCore.QFile.copy)))
    return names


def of(pt, group, image):
    return next(r for fp, r in pt.all_polygons[group].items() if fp.endswith(image))


@pytest.mark.parametrize("read", [False, True], ids=["as opened", "after a CSV export"])
@pytest.mark.parametrize("how", ["Yes", "Save Project", "the folder spelled otherwise"])
def test_only_what_was_changed_is_written(saved, screen, monkeypatch, opened, how, read):  # noqa: F811
    """Each crown was read, only to be written again: more than 8 minutes with 32,769 of them, and the window stood still."""
    pt, folder, ready = saved
    where = str(folder.parent)
    if how == "the folder spelled otherwise":                      # (in capitals it is another one on Linux)
        where = where.replace("\\", "/").upper() if os.name == "nt" else os.path.join(where, "..", folder.parent.name)
    monkeypatch.setattr(QtWidgets.QFileDialog, "getExistingDirectory", lambda *a, **k: where)
    if read:
        pt.save_polygons_to_csv(options={"stats": {"mean": True}, "include_exif": False,
                                         "processing_params": ("sequential", 1, False)})
    assert {r.is_materialised for r in records(pt)} == {read}, "precondition"

    def save():
        opened.clear()
        pt.save_project_quick() if how == "Yes" else pt.save_project()
        written = set(opened)
        if getattr(pt, "_overview_future", None) is not None:
            pt._overview_future.result(10)
        return written
    before = files(folder)
    assert len(before) == 2 * N and save() == set() and files(folder) == before

    # changed by a part of CanoPie that tells nobody: another outline, and a value within
    outline, value = of(pt, "c07", "a.png"), of(pt, "c31", "b.png")
    was = outline["points"]
    outline["points"] = (ring(7) + (4, 3)).tolist()
    value["properties"]["n"] = 99
    two = {"c07_a_polygons.json", "c31_b_polygons.json"}
    assert save() == two
    now = files(folder)
    assert {n for n in now if now[n] != before[n]} == two and now.keys() == before.keys()
    assert json.loads(now["c07_a_polygons.json"][1])["points"] == outline["points"]
    assert json.loads(now["c31_b_polygons.json"][1])["properties"] == {"n": 99}
    entry, = [e for e in polygon_lod.read_overview(str(folder))[1] if e["g"] == "c07" and e["f"].endswith("a.png")]
    assert np.allclose(np.mean(entry["p"], axis=0), ring(7).mean(axis=0) + (4, 3), atol=0.3)

    # and taken back after it was saved: it is as it was read, but its file is not
    outline["points"], value["properties"]["n"] = was, 31
    assert save() == two and {n: t[1] for n, t in files(folder).items()} == {n: t[1] for n, t in before.items()}


@pytest.mark.parametrize("there", ["nothing", "an older copy"])
def test_saved_in_another_folder(saved, screen, tmp_path, monkeypatch, there):  # noqa: F811
    pt, folder, ready = saved
    before, other = files(folder), tmp_path / "other"
    if there == "an older copy":
        shutil.copytree(folder.parent, other)
        for i in range(10, 20):
            (other / "polygons" / f"c{i}_a_polygons.json").write_text('{"points": [[1, 1], [9, 1], [5, 9]]}')
    moved = of(pt, "c07", "a.png")
    assert len(moved["points"]) == 150                             # (read first, as everywhere: else the file is read over it)
    moved["points"] = (ring(7) + (4, 3)).tolist()
    unread = [r for r in records(pt) if not r.is_materialised]
    assert len(unread) == 2 * N - 1, "precondition"
    save_in(screen, other, monkeypatch)
    pt._overview_future.result(10)
    now = files(other / "polygons")
    assert pt.project_folder == str(other) and files(folder) == before
    assert now.keys() == before.keys() and {n for n in now if now[n][1] != before[n][1]} == {"c07_a_polygons.json"}
    assert not any(r.is_materialised for r in unread)              # (they were not read for it: 1 GB with 32,769)
    # they are of that folder now
    shutil.rmtree(folder)
    assert all(len(r["points"]) == 150 for r in records(pt))
    pt = screen.new_tab()
    pt.load_project(str(other))
    assert sum(isinstance(r, polygon_lod.LazyPolygonRecord) for r in records(pt)) == 2 * N
    assert np.allclose(of(pt, "c07", "a.png")["points"], ring(7) + (4, 3))


def test_a_file_that_is_gone(app):  # noqa: F811
    """An unread crown was written without an outline then. One that was read is written again."""
    x, y = app.images("a", "x.tif", "y.tif")
    with_crowns(app, [x, y], 2)
    t, folder = opened_lazily(app), os.path.join(app.project, "polygons")
    unread, read = (os.path.join(folder, f"{g}_x_polygons.json") for g in ("oak", "elm"))
    said = open(read, encoding="utf-8").read()
    assert of(t, "elm", "x.tif")["points"]
    os.remove(unread)
    os.remove(read)
    app.saved(t)
    assert not os.path.exists(unread) and json.loads(open(read, encoding="utf-8").read())["points"] == json.loads(said)["points"]


def test_what_an_older_version_left_in_a_file_is_not_believed(tmp_path):
    """How detailed the outline on screen is was in the files too. A save leaves such a file alone, so it stays there, and
    of an outline drawn again since it was wrong: the polygon stayed coarse however far one zoomed in."""
    ring_ = [[float(i), float(i * i % 97)] for i in range(314)]
    path = str(tmp_path / "oak_x_polygons.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dict(name="oak", points=ring_, display_level=-7, display_points=ring_[:3], full_point_count=3), f)
    on_screen = dict(display_level=4, display_points=ring_[::9], full_point_count=314)
    rec = polygon_lod.LazyPolygonRecord(dict(on_screen, name="oak"), path)
    assert rec["points"] == ring_ and rec.is_materialised
    assert {k: dict.get(rec, k) for k in on_screen} == on_screen
    assert rec.unchanged


def test_what_cannot_be_compared_is_written(app):  # noqa: F811
    """A value that has no short form (here a function) does not keep a polygon from being saved."""
    x, = app.images("a", "x.tif")
    with_crowns(app, [x], 1)
    t = opened_lazily(app)
    rec = of(t, "oak", "x.tif")
    rec["points"] = [[1.0, 2.0], [9.0, 2.0], [5.0, 8.0]] if rec["points"] else None
    dict.__setitem__(rec, "drawn_by", lambda: None)
    assert not rec.unchanged
    app.saved(t)
    with open(os.path.join(app.project, "polygons", "oak_x_polygons.json"), encoding="utf-8") as f:
        assert json.load(f)["points"] == rec["points"]


def test_an_image_is_asked_for_its_size_once(app, monkeypatch):  # noqa: F811
    """For each crown a link whose file is gone was asked again: 73 s for the 1,720 of one image."""
    from .. import shapefile_io
    images = app.images("a", "x.tif", "y.tif")
    t, asked = with_crowns(app, images, 2, crowns=[f"c{i}" for i in range(20)]), []
    monkeypatch.setattr(shapefile_io, "_raw_image_dims", lambda fp: asked.append(fp) or (24, 24))
    app.saved(t)
    assert Counter(map(os.path.basename, asked)) == {"x.tif": 1, "y.tif": 1}
