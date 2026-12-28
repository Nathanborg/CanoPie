"""A project opens with the images, roots and pairs it was saved with.

When a project was opened, root_mapping.json took the place of the image groups of project.json. That file named one
folder per root (two images of one name, from two folders, became the first one twice), was not written again after
"Change Batch Size" (the former roots came back), and did not list the roots of the second folder before the first pair
(an offset above 0 was applied twice: every pair wrong). Of 328 real projects 30 opened otherwise than saved.

Everything here goes through the real tab: images are picked or two folders opened, saved, opened again, saved, opened.
Only the drawing of the images is left out (load_image_group).
"""
import json
import os

import pytest
from PyQt5 import QtWidgets

from .. import polygon_lod, similarity_dialog
from ..project_tab import DeletePolygonCommand, ProjectTab

pytestmark = [pytest.mark.io]


def plain(paths):
    return [os.path.normcase(os.path.normpath(p)) for p in paths]


def roots(tab):
    """What the user has: number, name, images and partner of every root; the roots of the second folder; the offset."""
    first, second = tab.multispectral_image_data_groups, tab.thermal_rgb_image_data_groups
    rows = []
    for i, name in enumerate(tab.multispectral_root_names):
        partner = tab._paired_trgb_root(name)
        rows.append((tab._root_number_for_index(i), name, plain(first[name]),
                     None if partner is None else plain(second[partner])))      # (a root can be named "")
    if tab.mode != "dual_folder":
        return rows
    return rows, [(name, plain(second[name])) for name in tab.thermal_rgb_root_names], tab.root_offset


class App:
    """CanoPie with one project folder; a new tab for each opening."""

    def __init__(self, where, patch):
        self.where, self.patch, self.tabs, self.asked = str(where), patch, [], []
        self.project = os.path.join(self.where, "project")
        os.makedirs(self.project)
        self.file, self.json = (os.path.join(self.project, f) for f in ("root_mapping.json", "project.json"))

    def images(self, folder, *names):
        os.makedirs(os.path.join(self.where, folder), exist_ok=True)
        paths = [os.path.join(self.where, folder, n) for n in names]
        for p in paths:
            open(p, "wb").close()
        return paths

    def tab(self):
        t = ProjectTab("qc", QtWidgets.QTabWidget())
        self.tabs.append(t)
        return t

    def picked(self, paths, batch):
        """File > Open image files."""
        t = self.tab()
        t.open_image_paths(paths, batch, root_prefix="Root", sort=False)
        return t

    def two_folders(self, first, second, offset):
        """File > Open two folders, the offset from the window that asks which roots belong together."""
        t = self.tab()
        t.mode, t.root_offset = "dual_folder", offset
        t.current_folder_path, t.thermal_rgb_folder_path = (os.path.join(self.where, f) for f in (first, second))
        t.load_multispectral_images_from_folder(t.current_folder_path)
        t.load_thermal_rgb_images_from_folder(t.thermal_rgb_folder_path)
        return t

    def saved(self, t, whole=False):
        """Saved as when the tab is closed; whole: File > Save project."""
        if whole:
            self.patch.setattr(QtWidgets.QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: self.project))
            t.save_project()
        else:
            t.project_folder = self.project
            t.save_project_quick(skip_recompute=True)
        return t

    def opened(self):
        t = self.tab()
        t.load_project(self.project)
        return t

    def stays(self, want):
        """Opened, saved, opened, saved the other way, opened: these roots each time. Returns the last tab."""
        for whole in (True, False):
            t = self.opened()
            assert roots(t) == want, self.asked[-1:]
            self.saved(t, whole)
        t = self.opened()
        assert roots(t) == want, self.asked[-1:]
        return t

    def mapping(self):
        return json.load(open(self.file, encoding="utf-8"))

    def rewrite(self, change, file=True, project=True):
        """root_mapping.json and its copy in project.json as an older version left them: change(mapping) -> mapping."""
        if file:
            m = change(self.mapping())
            json.dump(m, open(self.file, "w", encoding="utf-8"))
        if project:
            d = json.load(open(self.json, encoding="utf-8"))
            d["root_mapping"] = change(d["root_mapping"])
            json.dump(d, open(self.json, "w", encoding="utf-8"))

    def filter_out(self, t, *paths):
        """Filter Similar Images, these ones not kept."""
        out = set(plain(paths))

        class Dialog:
            def __init__(self, shown, parent=None):
                self.shown = shown

            def exec_(self):
                return QtWidgets.QDialog.Accepted

            def get_selected_paths(self):
                return [p for p in self.shown if plain([p])[0] not in out]
        self.patch.setattr(similarity_dialog, "SimilarityFilterDialog", Dialog)
        t.filter_similar_images()


@pytest.fixture
def app(qapp, tmp_path, monkeypatch):
    here = tmp_path / "current directory"
    here.mkdir()
    monkeypatch.chdir(here)
    a = App(tmp_path, monkeypatch)
    monkeypatch.setattr(ProjectTab, "load_image_group",
                        lambda self, root, progress_dialog=None: progress_dialog and progress_dialog.close())
    monkeypatch.setattr(ProjectTab, "_generate_thumbnail_cache", lambda self: None)
    monkeypatch.setattr(ProjectTab, "compute_root_coordinates_async", lambda self, *args, **k: None)
    for box in ("information", "warning", "critical"):
        monkeypatch.setattr(QtWidgets.QMessageBox, box, staticmethod(lambda *args, **k: a.asked.append(str(args[2]))))
    yield a
    for t in a.tabs:
        for timer in ("_poly_idle_timer", "_autosave_timer"):
            if getattr(t, timer, None) is not None:
                getattr(t, timer).stop()
        t.close()
        t.setParent(None)
        t.deleteLater()
    qapp.processEvents()


def without_dirs(mapping):
    for e in mapping.values():
        e["folder1"].pop("dirs", None)
    return mapping


# ---- one folder, or picked images -------------------------------------------

def test_one_folder(app):
    images = app.images("a", *["x%d.tif" % i for i in range(5)])
    want = roots(app.saved(app.picked(images, 2)))
    t = app.stays(want)
    assert t.root_id_mapping == {"Root1": 1, "Root2": 2, "Root3": 3}
    assert not t.thermal_rgb_root_names and not t.thermal_rgb_image_data_groups     # (a new tab has example names)
    assert app.mapping()["3"] == {"folder1": {"dir": os.path.dirname(images[4]), "files": ["x4.tif"]},
                                  "folder2": {"dir": None, "files": []}, "RGB": None, "thermal": None}


@pytest.mark.parametrize("older", [False, True], ids=["", "mapping of an older version"])
@pytest.mark.parametrize("names", [("x.tif", "y.tif"), ("x.tif", "x.tif")], ids=["two names", "one name"])
def test_images_of_two_folders_in_one_root(app, names, older):
    images = [p for i, name in enumerate(names) for p in app.images("folder%d" % i, name, "z%d.tif" % i)]
    want = roots(app.saved(app.picked([images[0], images[2], images[1], images[3]], 2)))
    entry = app.mapping()["1"]["folder1"]
    assert (entry["dir"], entry["files"]) == (os.path.dirname(images[0]), list(names))    # what others read
    assert entry["dirs"] == [os.path.dirname(images[0]), os.path.dirname(images[2])]
    if older:
        app.rewrite(without_dirs)
    app.stays(want)


def test_paths_are_written_as_before(app):
    """The polygons of a project are filed under the paths its images had when it was opened, folder and file name put
    together. Some places that look one up compare the text."""
    folder = os.path.dirname(app.images("a", "1.tif", "2.tif")[0]).replace(os.sep, "/")
    app.saved(app.picked([folder + "/1.tif", folder + "/2.tif"], 2))
    for _ in range(2):
        t = app.opened()
        assert t.multispectral_image_data_groups["Root1"] == [os.path.join(folder, f) for f in ("1.tif", "2.tif")]
        app.saved(t)


def test_a_missing_image_is_not_replaced_by_another_of_the_project(app):
    here, there = app.images("a", "x.tif") + app.images("a/b", "x.tif")     # the folder of the project is a
    want = roots(app.saved(app.picked([here, there], 2)))
    os.remove(there)
    t = app.opened()
    assert roots(t) == want
    app.saved(t)
    app.images("a/b", "x.tif")
    app.stays(want)


def test_a_missing_image_stays_in_its_root(app):
    images = app.images("a", "1.tif", "2.tif", "3.tif", "4.tif")
    want = roots(app.saved(app.picked(images, 2)))
    os.remove(images[1])
    app.stays(want)


def test_moved_images_after_change_of_folder(app):
    """Change Folders Path, after the images were moved: found in the new folder by their names."""
    images = app.images("a", "1.tif", "2.tif", "3.tif")
    t = app.saved(app.picked(images, 2))
    os.rename(os.path.join(app.where, "a"), os.path.join(app.where, "b"))
    app.patch.setattr(QtWidgets.QFileDialog, "getExistingDirectory",
                      staticmethod(lambda *a, **k: os.path.join(app.where, "b")))
    app.patch.setattr(QtWidgets.QInputDialog, "getInt", staticmethod(lambda *a, **k: (2, True)))
    t.change_folders_path()
    app.saved(t)
    moved = plain(os.path.join(app.where, "b", os.path.basename(p)) for p in images)
    app.stays([("1", "Root1", moved[:2], None), ("2", "Root2", moved[2:], None)])


def test_two_missing_images_of_one_name(app):
    """In the folder of the project there is one file of that name: it is one of them, not both."""
    a, b, c = app.images("a", "x.tif"), app.images("b", "x.tif", "y.tif"), app.images("c", "x.tif", "y.tif")
    app.saved(app.picked(a + b, 3))
    d = json.load(open(app.json, encoding="utf-8"))
    d["rgb_folder_path"] = os.path.join(app.where, "c")
    json.dump(d, open(app.json, "w", encoding="utf-8"))
    for p in a + b:
        os.remove(p)
    app.stays([("1", "Root1", plain([c[0], b[0], c[1]]), None)])


FORMER = {"other names": ("b", "new", 0), "the same names": ("b", "x", 0), "other images of the folder": ("a", "x", 2)}


@pytest.mark.parametrize("project", [True, False], ids=["", "its copy is up to date"])
@pytest.mark.parametrize("folder, names, start", list(FORMER.values()), ids=list(FORMER))
def test_mapping_of_the_former_images(app, folder, names, start, project):
    """The images were changed by a version that wrote project.json only. The former ones came back; and fewer images of
    the same names must not be taken for what "Filter Similar Images" left."""
    app.saved(app.picked(app.images("a", "x0.tif", "x1.tif", "x2.tif"), 2))
    former = app.mapping()
    want = roots(app.saved(app.picked(app.images(folder, *["%s%d.tif" % (names, start + i) for i in range(6)]), 2)))
    app.rewrite(lambda m: former, project=project)
    app.stays(want)


def test_images_added_since_the_mapping_was_written(app):
    """By such a version, from the same folder. The file and its copy say the same: nothing was filtered since."""
    images = app.images("a", *["%d.tif" % i for i in range(6)])
    app.saved(app.picked(images[:4], 2))
    former = app.mapping()
    want = roots(app.saved(app.picked(images, 2)))
    app.rewrite(lambda m: former)
    app.stays(want)


def batch(app, t, n):
    app.patch.setattr(QtWidgets.QInputDialog, "getInt", staticmethod(lambda *a, **k: (n, True)))
    t.change_batch_size()
    return t


@pytest.mark.parametrize("older", [False, True], ids=["", "mapping of an older version"])
def test_changed_batch_size(app, older):
    images = app.images("a", *["%d.tif" % i for i in range(5)])
    t = app.saved(app.picked(images, 3))
    former = app.mapping()
    assert t.get_root_by_filepath(images[3]) == "Root2"
    batch(app, t, 4)                                        # (two roots again, but 3.tif is in the first one now)
    assert t.get_root_by_filepath(images[3]) == "Root1"
    assert [len(e["folder1"]["files"]) for e in app.mapping().values()] == [4, 1]       # (Correct polygons reads it)
    if older:
        app.rewrite(lambda m: former)
    app.stays([("1", "Root1", plain(images[:4]), None), ("2", "Root2", plain(images[4:]), None)])


@pytest.mark.parametrize("after", ["closed without saving", "Ctrl+Q", "saved"])
def test_filtered_images_stay_out(app, after):
    """The filter writes root_mapping.json at once; Ctrl+Q writes project.json, but with the images it had."""
    images = app.images("a", *["%d.tif" % i for i in range(6)])
    app.saved(app.picked(images, 2))
    t = app.opened()
    app.filter_out(t, images[0], images[2], images[3])
    want = roots(t)
    assert want == [("1", "Root1", plain(images[1:2]), None), ("2", "Root3", plain(images[4:]), None)]
    if after == "Ctrl+Q":
        t.save_incremental()
    elif after == "saved":
        app.saved(t)
    app.stays(want)


@pytest.mark.parametrize("older", [False, True], ids=["", "mapping of an older version"])
def test_filtered_images_of_two_folders(app, older):
    a, b = app.images("a", "1.tif", "2.tif", "x.tif"), app.images("b", "3.tif", "4.tif", "x.tif")
    app.saved(app.picked([a[0], b[0], a[1], b[1], a[2], b[2]], 6))
    t = app.opened()
    app.filter_out(t, a[1], b[1])
    want = roots(t)
    assert want == [("1", "Root1", plain([a[0], b[0], a[2], b[2]]), None)]
    if older:                       # one folder for the root: 3.tif and the second x.tif are found by their names
        app.rewrite(without_dirs, project=False)
    app.stays(want)


def test_one_of_two_images_of_one_name_filtered(app):
    a, b = app.images("a", "x.tif", "y.tif"), app.images("b", "x.tif", "z.tif")
    app.saved(app.picked(a + b, 4))
    t = app.opened()
    app.filter_out(t, a[0])
    want = roots(t)
    assert want == [("1", "Root1", plain([a[1], *b]), None)]
    app.stays(want)


def test_project_from_before_the_groups_were_saved(app):
    """It has the folder and the batch size; the roots are in the mapping, also those beyond what the folder gives now."""
    images = app.images("a", *["%d.tif" % i for i in range(8)])
    want = roots(app.saved(app.picked(images, 2)))
    d = json.load(open(app.json, encoding="utf-8"))
    d["batch_size"] = 4
    for key in ("multispectral_root_names", "multispectral_image_data_groups"):
        del d[key]
    json.dump(d, open(app.json, "w", encoding="utf-8"))
    app.stays(want)


@pytest.mark.parametrize("project", ["one folder", "two folders", "of a kind not known"])
def test_a_project_that_could_not_be_opened_is_not_saved_over(app, project):
    """An unplugged drive: "Folder Not Found", and an empty tab stays. Saved when it was closed, it took the place of the
    project: no folder, no roots."""
    t = two(app, 3, 4, 1) if project == "two folders" else app.picked(app.images("ms", *["%d.tif" % i for i in range(5)]), 2)
    want, path = roots(app.saved(t)), os.path.join(app.where, "ms")
    if project == "of a kind not known":
        d = json.load(open(app.json, encoding="utf-8"))
        json.dump(dict(d, mode="three_folders"), open(app.json, "w", encoding="utf-8"))
    else:
        os.rename(path, path + " away")
    before = [open(f, encoding="utf-8").read() for f in (app.json, app.file) if os.path.exists(f)]
    app.asked.clear()
    t = app.opened()
    assert len(app.asked) == 1
    t.set_root_offset(0)
    app.saved(t)
    assert [open(f, encoding="utf-8").read() for f in (app.json, app.file) if os.path.exists(f)] == before
    assert "Nothing was saved" in app.asked[-1]
    if os.path.exists(path + " away"):
        os.rename(path + " away", path)
        app.stays(want)


# ---- two folders ------------------------------------------------------------

def two(app, n_first, n_second, offset):
    app.images("ms", *["IMG_%04d_%d.tif" % (i, band) for i in range(n_first) for band in (1, 2)])
    app.images("rgb", *["DJI_%04d_T.jpg" % i for i in range(n_second)])
    return app.two_folders("ms", "rgb", offset)


CASES = pytest.mark.parametrize("n_first, n_second, offset", [
    (3, 3, 0), (3, 3, -1), (4, 2, -2), (3, 6, -1), (2, 5, 0), (3, 4, 1), (3, 7, 2), (4, 4, 3), (2, 3, 5), (3, 2, -4)])


@CASES
def test_two_folders(app, n_first, n_second, offset):
    t = app.saved(two(app, n_first, n_second, offset))
    pairs = [("IMG_%04d" % i, "DJI_%04d" % (i + offset) if 0 <= i + offset < n_second else None) for i in range(n_first)]
    assert [(n, t._paired_trgb_root(n)) for n in t.multispectral_root_names] == pairs
    t = app.stays(roots(t))
    assert [t.root_id_mapping[n] for n, _ in pairs] == list(range(1, n_first + 1))
    assert len(app.mapping()) == n_first + n_second - sum(partner is not None for _, partner in pairs)


@CASES
def test_two_folders_with_the_mapping_of_an_older_version(app, n_first, n_second, offset):
    """It did not list the roots of the second folder before the first pair. They come from the folder: the last ones
    before the pair, whatever has been added there since."""
    want = roots(app.saved(two(app, n_first, n_second, offset)))
    before = {"DJI_%04d_T.jpg" % i for i in range(offset)}
    app.rewrite(lambda m: {k: e for k, e in m.items() if not before & set(e["folder2"]["files"]) or e["folder1"]["files"]})
    if offset > 0 and offset < n_second:
        app.images("rgb", "A_0000_T.jpg")
    app.stays(want)


@pytest.mark.parametrize("older", [False, True], ids=["", "mapping of an older version"])
def test_offset_changed_after_opening(app, older):
    """Every root of the second folder can be reached, also those that had no partner."""
    app.saved(two(app, 3, 6, 2))
    if older:
        app.rewrite(lambda m: {k: e for k, e in m.items() if e["folder1"]["files"] or k == "4"})
    for offset in (0, 3, 1):
        t = app.opened()
        t.set_root_offset(offset)
        assert [t._paired_trgb_root(n) for n in t.multispectral_root_names] == ["DJI_%04d" % (i + offset) for i in range(3)]
        assert roots(app.opened()) == roots(t)              # (kept at once, before any save)
        app.saved(t)


@pytest.mark.parametrize("save", [False, True], ids=["closed without saving", "saved"])
@pytest.mark.parametrize("offset", [0, 1])
def test_two_folders_filtered(app, offset, save):
    """A root filtered out of both folders. The later ones keep their names: the exports look up coordinates by them."""
    app.saved(two(app, 4, 5, offset))
    t = app.opened()
    gone = "DJI_%04d" % (1 + offset)
    app.filter_out(t, *t.multispectral_image_data_groups["IMG_0001"], *t.thermal_rgb_image_data_groups[gone])
    want = roots(t)
    assert [(row[1], t._paired_trgb_root(row[1])) for row in want[0]] == [
        ("IMG_%04d" % i, "DJI_%04d" % (i + offset)) for i in (0, 2, 3)]
    if save:
        app.saved(t)
    app.stays(want)


def test_two_folders_images_missing_or_added(app):
    want, second, offset = roots(app.saved(two(app, 3, 4, 1)))
    for p in want[0][2] + want[1][2][:1] + second[1][1]:
        os.remove(p)
    app.images("ms", "IMG_0000a_1.tif", "A_0000_1.tif")
    app.images("rgb", "A_0000_T.jpg")
    app.stays((want, second, offset))


@pytest.mark.parametrize("older", [False, True], ids=["", "mapping of an older version"])
def test_second_folder_out_of_reach(app, older):
    """An unplugged drive: opened and saved without it, then it is back."""
    t = app.saved(two(app, 3, 6, 2))
    want, path = roots(t), t.thermal_rgb_folder_path
    if older:
        app.rewrite(lambda m: {k: e for k, e in m.items() if e["folder1"]["files"] or k == "4"})
    os.rename(path, path + " away")
    for whole in (False, True):
        t = app.opened()
        assert roots(t)[0] == want[0] and t.root_offset == want[2]
        app.saved(t, whole)
    os.rename(path + " away", path)
    t = app.stays(want)
    assert t.thermal_rgb_folder_path == path


@pytest.mark.parametrize("offset, numbers", [(-1, [2, 3, 4, 4]), (1, [1, 2, 3, 4])])
def test_one_folder_twice(app, offset, numbers):
    """The same names on both sides, as in a real project: each image next to the one before it, or after it. A name
    that has a number keeps it: the polygons are filed under it."""
    app.images("ms", *["IMG_%04d_1.tif" % i for i in range(4)])
    t = app.saved(app.two_folders("ms", "ms", offset))
    names = ["IMG_%04d" % i for i in range(4)]
    assert [t._paired_trgb_root(n) for n in names] == [
        names[i + offset] if 0 <= i + offset < 4 else None for i in range(4)]
    assert [t.root_id_mapping[n] for n in names] == numbers
    t = app.stays(roots(t))
    assert [t.root_id_mapping[n] for n in names] == numbers


def test_second_folder_skipped(app):
    """Opening two folders, without choosing the second one."""
    app.images("ms", "IMG_0000_1.tif", "IMG_0001_1.tif")
    t = app.two_folders("ms", "_FAKE_SECOND_FOLDER_", 0)
    want = roots(app.saved(t))
    assert [row[3] for row in want[0]] == [None, None] and want[1:] == ([], 0)
    t = app.stays(want)
    assert t._dual_folder_fake_second and os.path.basename(t.thermal_rgb_folder_path) == "_FAKE_SECOND_FOLDER_"


def test_a_root_without_partner_between_others(app):
    app.saved(two(app, 3, 3, 0))

    def second_alone(m):
        m["2"]["folder2"], m["2"]["RGB"] = {"dir": None, "files": []}, None
        return m
    app.rewrite(second_alone)
    rows, _, _ = want = roots(app.opened())
    assert [row[3] and os.path.basename(row[3][0]) for row in rows] == ["dji_0000_t.jpg", [], "dji_0002_t.jpg"]
    app.stays(want)


def test_two_roots_are_never_put_under_one_name(app):
    """Roots a version with other rules for names had made: a_1.tif and b_1.tif are of one root for this one."""
    app.images("ms", "a_1.tif", "b_1.tif")
    app.images("rgb", "c_1.jpg", "d_1.jpg")
    t = app.saved(app.two_folders("ms", "rgb", 0))
    first, second = (os.path.join(app.where, f) for f in ("ms", "rgb"))
    app.rewrite(lambda m: {
        str(i + 1): {"folder1": {"dir": first, "files": [a]}, "folder2": {"dir": second, "files": [b]}, "RGB": b, "thermal": None}
        for i, (a, b) in enumerate((("a_1.tif", "c_1.jpg"), ("b_1.tif", "d_1.jpg")))})
    t = app.opened()
    assert [(row[2], row[3]) for row in roots(t)[0]] == [
        (plain([os.path.join(first, a)]), plain([os.path.join(second, b)])) for a, b in (("a_1.tif", "c_1.jpg"), ("b_1.tif", "d_1.jpg"))]
    app.stays(roots(t))


def test_mapping_of_other_folders(app):
    """Change Folders Path writes root_mapping.json at once; the project was closed without saving."""
    want = roots(app.saved(two(app, 3, 4, 1)))
    app.images("ms2", *["IMG_%04d_1.tif" % i for i in range(1, 9)])
    app.images("rgb2", *["DJI_%04d_T.jpg" % i for i in range(1, 9)])
    t = app.two_folders("ms2", "rgb2", 0)
    t.project_folder = app.project
    t.map_matching_roots()
    app.stays(want)


def test_names_are_looked_up_in_the_roots_there_are(app):
    """The lookups noticed a change in the number of roots only."""
    t = two(app, 3, 3, 0)
    t.map_matching_roots()
    assert (t._get_ms_root_index("IMG_0002"), t._get_th_root_index("DJI_0002")) == (2, 2)
    assert t.get_root_by_filepath(t.multispectral_image_data_groups["IMG_0002"][0]) == "IMG_0002"
    app.images("ms2", *["IMG_%04d_1.tif" % i for i in (2, 3, 4)])
    app.images("rgb2", *["DJI_%04d_T.jpg" % i for i in (2, 3, 4)])
    t.load_multispectral_images_from_folder(os.path.join(app.where, "ms2"))
    t.load_thermal_rgb_images_from_folder(os.path.join(app.where, "rgb2"))
    t.map_matching_roots()
    assert (t._get_ms_root_index("IMG_0002"), t._get_th_root_index("DJI_0002")) == (0, 0)
    assert t.get_root_by_filepath(t.multispectral_image_data_groups["IMG_0002"][0]) == "IMG_0002"


def test_mappings_of_other_folders_only(app):
    """The file and its copy: the folders say what the roots are, and project.json the offset."""
    want = roots(app.saved(two(app, 3, 4, 1)))
    a, b = ({"dir": os.path.join(app.where, f), "files": [f + "_1.tif"]} for f in ("other", "folders"))
    app.rewrite(lambda m: {"1": {"folder1": a, "folder2": b, "RGB": "folders_1.tif", "thermal": None}})
    app.stays(want)


# ---- the first formats, and the file itself -----------------------------------

FIRST_FORMATS = {
    "RGB and thermal": lambda e: {"RGB": e["RGB"], "thermal": e["thermal"]},
    "lists": lambda e: {"root_name": "Root", "multispectral": e["folder1"]["files"], "rgb_list": e["folder2"]["files"],
                        "thermal_list": [], "all": [], "RGB": e["RGB"], "thermal": e["thermal"]},
}


@pytest.mark.parametrize("kind", list(FIRST_FORMATS))
@pytest.mark.parametrize("folders", [1, 2])
def test_first_formats(app, folders, kind):
    """They do not say what the images of a root are: the groups of project.json do, or the folders."""
    t = two(app, 3, 5, 1) if folders == 2 else app.picked(app.images("a", *["%d.tif" % i for i in range(6)]), 2)
    want = roots(app.saved(t))
    app.rewrite(lambda m: {k: FIRST_FORMATS[kind](e) for k, e in m.items()})
    old = app.mapping()
    t = app.opened()
    assert roots(t) == want
    assert app.mapping() == old             # left for a save: the import of polygons finds the names in it
    app.saved(t)
    assert "folder1" in app.mapping()["1"]
    app.stays(want)


@pytest.mark.parametrize("project", ["one folder", "two folders in a root", "two folders"])
def test_opening_leaves_a_mapping_that_says_the_same(app, project):
    app.saved(two(app, 3, 5, 1) if project == "two folders" else
              app.picked(app.images("a", "1.tif", "2.tif") + app.images("b" if "root" in project else "a", "1.tif", "3.tif"), 4))
    os.utime(app.file, (1e9, 1e9))
    app.opened()
    assert os.path.getmtime(app.file) == 1e9


def test_opening_asks_nothing_when_the_mapping_cannot_be_written(app):
    want = roots(app.saved(two(app, 3, 4, 1)))
    app.asked.clear()
    os.remove(app.file)
    os.mkdir(app.file)                      # neither read nor written
    assert roots(app.opened()) == want
    assert app.asked == []


def test_a_mapping_cut_short_is_written_anew(app):
    want = roots(app.saved(two(app, 3, 4, 1)))
    whole = app.mapping()
    text = open(app.file, encoding="utf-8").read()
    open(app.file, "w", encoding="utf-8").write(text[:len(text) // 2])
    assert roots(app.opened()) == want
    assert app.mapping() == whole


def test_no_mapping_in_the_current_directory(app):
    """Without a project folder it was written there."""
    t = two(app, 3, 4, 1)
    t.map_matching_roots()
    t.set_root_offset(0)
    assert os.listdir(os.getcwd()) == [] and app.asked == []


# ---- the polygons -------------------------------------------------------------

SQUARE = [[2.0, 2.0], [20.0, 2.0], [20.0, 20.0], [2.0, 20.0]]


def with_crowns(app, images, size, crowns=("oak", "elm")):
    import cv2
    import numpy as np
    for p in images:
        cv2.imwrite(p, np.full((24, 24, 3), 90, np.uint8))
    t = app.picked(images, size)
    t.project_folder = app.project
    t.map_matching_roots()
    t.all_polygons = {c: {p: {"name": c, "root": str(t.root_id_mapping[t.get_root_by_filepath(p)]), "type": "polygon",
                              "points": SQUARE, "coord_space": "image", "image_ref_size": {"w": 24, "h": 24},
                              "coordinates": {}, "properties": {}} for p in images} for c in crowns}
    t.save_polygons_to_json()
    return app.saved(t)


def crowns(viewer):
    return sorted(item.name for item in viewer.get_all_polygons())


def shown(t, make_viewer, path):
    """A viewer of the grid with this image and its crowns."""
    v, image = make_viewer(), t._imagedata_or_fallback(path)
    v.image_data = image
    v.set_image(t.convert_cv_to_pixmap(image.image))
    t.viewer_widgets = [{"viewer": v, "image_data": image}]
    t.load_polygons(v, image)
    return v


def number_in_files(app, number):
    folder = os.path.join(app.project, "polygons")
    for f in os.listdir(folder):
        if f.endswith("_polygons.json"):
            d = json.load(open(os.path.join(folder, f), encoding="utf-8"))
            d["root"] = number
            json.dump(d, open(os.path.join(folder, f), "w", encoding="utf-8"))
        elif f.endswith(".json"):
            os.remove(os.path.join(folder, f))              # the overview of these files


@pytest.mark.parametrize("number", ["0", "7"], ids=["its root had no number", "number of another root"])
def test_crowns_are_shown_whatever_root_number_their_files_have(app, viewer_factory, monkeypatch, number):
    """load_polygons hides a crown whose number is not that of its image. In the user's main project 1,647 of 2,069
    were: saved while it was open with other roots."""
    images = app.images("a", "1.tif", "2.tif", "3.tif")
    with_crowns(app, images, 1)
    number_in_files(app, number)
    read, real = [], polygon_lod.read_sidecar
    monkeypatch.setattr(polygon_lod, "read_sidecar", lambda *a, **k: read.append(a) or real(*a, **k))
    for opening in ("the files", "their overview"):
        read.clear()
        t = app.opened()
        record = t.all_polygons["oak"][next(p for p in t.all_polygons["oak"] if p.endswith("2.tif"))]
        assert isinstance(record, polygon_lod.LazyPolygonRecord) == (opening == "their overview")
        assert read == []                                   # (thousands of files, when a project is opened)
        assert crowns(shown(t, viewer_factory, images[1])) == ["elm", "oak"]
        assert len(record["points"]) == 4                   # its file is read now, with the old number
        assert crowns(shown(t, viewer_factory, images[1])) == ["elm", "oak"]
        assert record["root"] == "2"


def test_crowns_are_shown_after_a_bulk_delete_was_undone(app, viewer_factory):
    images = app.images("a", "1.tif", "2.tif", "3.tif")
    with_crowns(app, images, 1)
    number_in_files(app, "0")
    app.opened()                                            # writes the overview, "0" in it
    t = app.opened()
    path = next(p for p in t.all_polygons["oak"] if p.endswith("2.tif"))
    v = shown(t, viewer_factory, images[1])
    with t._bulk_polygon_delete():
        t.undo_stack.beginMacro("both")
        for name in ("oak", "elm"):
            t.undo_stack.push(DeletePolygonCommand(t, name, path))
        t.undo_stack.endMacro()
    assert crowns(v) == []
    t.undo()
    assert crowns(v) == ["elm", "oak"]


def test_crowns_after_a_changed_batch_size(app, viewer_factory):
    images = app.images("a", *["%d.tif" % i for i in range(5)])
    with_crowns(app, images, 3)
    app.opened()                                            # writes the overview, with these numbers
    batch(app, app.opened(), 1)
    t = app.opened()
    assert len(t.multispectral_root_names) == 5
    assert [crowns(shown(t, viewer_factory, p)) for p in images] == [["elm", "oak"]] * 5


def test_a_quick_save_numbers_the_files_of_crowns_by_the_roots_there_are(app):
    images = app.images("a", *["%d.tif" % i for i in range(5)])
    t = with_crowns(app, images, 3)
    assert t.get_root_by_filepath(images[3]) == "Root2"
    t._setup_roots_from_single_folder_with_batch_SAFE(t.current_folder_path, override_batch_size=4)
    for p in list(t.all_polygons["oak"]):
        t._mark_polygon_dirty("oak", p)
    app.saved(t)
    files = [os.path.join(app.project, "polygons", "oak_%d_polygons.json" % i) for i in range(5)]
    assert [json.load(open(f, encoding="utf-8"))["root"] for f in files] == ["1", "1", "1", "1", "2"]
