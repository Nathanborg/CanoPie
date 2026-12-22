"""
"Import Polygons from Project" on orthomosaic projects (BUG-027).

The button only knew one way to pair a polygon with an image: the camera GPS
in each photo's EXIF, through a KD-tree over the images folder. An
orthomosaic opened as a file has no images folder (current_folder_path is the
TIFF's own path) and no camera GPS, so the import stopped at once.

Such a project is now matched by the images themselves: the same raster keeps
the polygon on the same pixels (whatever the crop on either side), another
orthomosaic gets it on the same ground, and a polygon that can't be placed is
left out and reported. Projects of ordinary photos keep the EXIF pipeline.
"""
import json
import os
import time

import numpy as np
import pytest
from PyQt5 import QtWidgets

from .test_canopy_finder import _write_geotiff

pytestmark = [pytest.mark.polygons, pytest.mark.io]

OX, OY, GSD = 500000.0, 9700000.0, 0.1
W, H = 400, 300
RING = [[100.0, 80.0], [160.0, 80.0], [160.0, 140.0], [100.0, 140.0]]


def _ortho(path, ox=OX, oy=OY, gsd=GSD, w=W, h=H, epsg=32721):
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    return _write_geotiff(str(path), np.full((h, w, 3), 90, np.uint8), ox, oy, gsd, epsg=epsg)


def _write_project(folder, images, base):
    """A project as File > Open Image files saves it: `base` is
    os.path.commonpath(images), the file itself when there is only one."""
    os.makedirs(os.path.join(str(folder), "polygons"), exist_ok=True)
    data = {
        "project_name": os.path.basename(str(folder)), "mode": "rgb_only", "root_offset": 0,
        "all_polygons": {}, "current_root_index": 0, "root_coordinates": {},
        "rgb_folder_path": str(base), "batch_size": 1,
        "multispectral_root_names": ["Selection%d" % (i + 1) for i in range(len(images))],
        "multispectral_image_data_groups": {"Selection%d" % (i + 1): [str(p)] for i, p in enumerate(images)},
    }
    with open(os.path.join(str(folder), "project.json"), "w", encoding="utf-8") as f:
        json.dump(data, f)
    return str(folder)


def _write_crown(project, group, image, points=RING, ref=(W, H), **extra):
    base = os.path.splitext(os.path.basename(str(image)))[0]
    rec = {"points": points, "name": group, "root": "1", "type": "polygon", "coord_space": "image",
           "image_ref_size": {"w": ref[0], "h": ref[1]}, "properties": {"species": "ekmanii"},
           "coordinates": {"latitude": None, "longitude": None}}
    rec.update(extra)
    path = os.path.join(project, "polygons", f"{group}_{base}_polygons.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rec, f)
    return path


@pytest.fixture()
def run_import(qapp, monkeypatch):
    """run_import(target project, folder picked) -> (ProjectTab, messages shown)."""
    from ..polygon_manager import PolygonManager
    from ..project_tab import ProjectTab
    tabs, managers = [], []

    def _run(target, picked):
        holder = QtWidgets.QTabWidget()
        pt = ProjectTab("ortho", holder)
        tabs.append((pt, holder))
        pt.load_project(target)
        mgr = PolygonManager(pt)
        managers.append(mgr)
        shown = []
        for kind in ("information", "warning", "critical"):
            monkeypatch.setattr(QtWidgets.QMessageBox, kind, staticmethod(
                lambda _p, title, text="", *a, **k: shown.append((title, text)) or QtWidgets.QMessageBox.Ok))
        monkeypatch.setattr(QtWidgets.QFileDialog, "getExistingDirectory",
                            staticmethod(lambda *a, **k: str(picked)))
        mgr.on_import_polygons_from_project()
        t0 = time.time()
        while (getattr(pt, "_bulk_threads", None) or not shown) and time.time() - t0 < 30:
            qapp.processEvents()
        return pt, shown

    yield _run
    for mgr in managers:
        mgr.close()
        mgr.deleteLater()
    for pt, _holder in tabs:
        for attr in ("_poly_idle_timer", "_autosave_timer"):
            t = getattr(pt, attr, None)
            if t is not None:
                t.stop()
    qapp.processEvents()


def _points(pt, group, image):
    """The points written to the target project's sidecar."""
    base = os.path.splitext(os.path.basename(str(image)))[0]
    with open(os.path.join(pt.project_folder, "polygons", f"{group}_{base}_polygons.json"),
              encoding="utf-8") as f:
        rec = json.load(f)
    return np.asarray(rec["points"]), rec


def test_import_into_a_project_opened_as_one_orthomosaic(run_import, tmp_path):
    """THE regression test for BUG-027."""
    img = _ortho(tmp_path / "img" / "site_ortho.tif")
    src = _write_project(tmp_path / "source", [img], img)
    dst = _write_project(tmp_path / "target", [img], img)
    # an underscore in the group name: the crowns of a shapefile import have one
    _write_crown(src, "ekmanii_23", img)

    pt, shown = run_import(dst, os.path.join(src, "polygons"))

    assert os.path.isfile(pt.current_folder_path), "precondition: the 'folder' is the TIFF itself"
    assert "ekmanii_23" in pt.all_polygons, f"nothing imported; the app said {shown}"
    got, rec = _points(pt, "ekmanii_23", img)
    assert np.allclose(got, RING)
    assert rec["image_ref_size"] == {"w": W, "h": H}
    assert rec["properties"] == {"species": "ekmanii"}
    assert rec["coordinates"]["latitude"] is not None
    # one undo step takes the import back
    pt.undo_stack.undo()
    assert not pt.all_polygons.get("ekmanii_23")


def test_a_folder_of_orthomosaics_needs_no_exif_gps(run_import, tmp_path):
    a = _ortho(tmp_path / "img" / "a_ortho.tif")
    b = _ortho(tmp_path / "img" / "b_ortho.tif", ox=OX + 1000)
    src = _write_project(tmp_path / "source", [a, b], tmp_path / "img")
    dst = _write_project(tmp_path / "target", [a, b], tmp_path / "img")
    _write_crown(src, "t1", b)

    pt, shown = run_import(dst, os.path.join(src, "polygons"))

    assert [os.path.basename(f) for f in pt.all_polygons.get("t1", {})] == ["b_ortho.tif"], shown


def test_another_orthomosaic_gets_the_polygon_on_the_same_ground(run_import, tmp_path):
    """Other name, origin and pixel size: the same fraction would be wrong."""
    a = _ortho(tmp_path / "img" / "may.tif")
    b = _ortho(tmp_path / "img" / "june.tif", ox=OX - 5.0, oy=OY + 3.0, gsd=0.2)
    src = _write_project(tmp_path / "source", [a], a)
    dst = _write_project(tmp_path / "target", [b], b)
    _write_crown(src, "t1", a)

    pt, shown = run_import(dst, os.path.join(src, "polygons"))

    assert "t1" in pt.all_polygons, shown
    got, rec = _points(pt, "t1", b)
    truth = (np.asarray(RING) * GSD + (5.0, 3.0)) / 0.2
    assert np.abs(got - truth).max() < 0.01


def test_a_crop_on_either_side_keeps_the_polygon_on_its_pixels(run_import, tmp_path):
    """Records are fractions of the cropped frame; the two projects crop
    the same image differently."""
    from .. import view_alignment as VA
    img = _ortho(tmp_path / "img" / "site.tif")
    src = _write_project(tmp_path / "source", [img], img)
    dst = _write_project(tmp_path / "target", [img], img)

    def crop(x, y, w, h):
        return {"crop_enabled": True, "crop_rect": {"x": x, "y": y, "width": w, "height": h},
                "crop_rect_ref_size": {"w": W, "h": H}}
    ax_s, ax_d = crop(50, 40, 200, 150), crop(20, 10, 300, 200)
    for folder, ax in ((src, ax_s), (dst, ax_d)):
        with open(os.path.join(folder, "site.ax"), "w", encoding="utf-8") as f:
            json.dump(ax, f)
    _write_crown(src, "t1", img, points=VA.raw_to_record_pts(RING, ax_s, W, H).tolist())

    pt, shown = run_import(dst, os.path.join(src, "polygons"))

    assert "t1" in pt.all_polygons, shown
    got, _rec = _points(pt, "t1", img)
    assert np.abs(VA.record_to_raw_pts(got, ax_d, W, H) - RING).max() < 0.01


def test_polygons_that_cannot_be_placed_are_left_out_and_reported(run_import, tmp_path):
    a = _ortho(tmp_path / "img" / "here.tif")
    far = _ortho(tmp_path / "img" / "far.tif", ox=OX + 50000)
    src = _write_project(tmp_path / "source", [a, far], tmp_path / "img")
    dst = _write_project(tmp_path / "target", [a], a)
    _write_crown(src, "good", a)
    _write_crown(src, "elsewhere", far)

    pt, shown = run_import(dst, os.path.join(src, "polygons"))

    assert "good" in pt.all_polygons
    assert "elsewhere" not in pt.all_polygons
    assert any("1 not imported" in text and "elsewhere" in text for _t, text in shown), shown


def test_same_name_but_another_raster_is_not_guessed(run_import, tmp_path):
    """The source image is gone; an equally named image of another size is
    not taken for it."""
    img = _ortho(tmp_path / "img" / "ortho.tif")
    src = _write_project(tmp_path / "source", [tmp_path / "gone" / "ortho.tif"], tmp_path / "gone" / "ortho.tif")
    dst = _write_project(tmp_path / "target", [img], img)
    _write_crown(src, "same", img)
    _write_crown(src, "other", img, ref=(W * 2, H * 2))

    pt, shown = run_import(dst, os.path.join(src, "polygons"))

    assert "same" in pt.all_polygons, shown
    assert "other" not in pt.all_polygons


def test_the_projects_own_polygons_are_not_imported_onto_themselves(run_import, tmp_path):
    img = _ortho(tmp_path / "img" / "site.tif")
    dst = _write_project(tmp_path / "target", [img], img)
    path = _write_crown(dst, "t1", img)
    before = open(path, encoding="utf-8").read()

    _pt, shown = run_import(dst, os.path.join(dst, "polygons"))

    assert open(path, encoding="utf-8").read() == before
    assert any("already in this project" in text for _t, text in shown), shown


def test_projects_of_photos_keep_the_exif_pipeline(qapp, tmp_path, monkeypatch):
    """One image without a georeference, in a real folder: not ours."""
    from .. import project_import
    img = _ortho(tmp_path / "img" / "a.tif")
    photo = str(tmp_path / "img" / "b.jpg")
    import cv2
    cv2.imwrite(photo, np.zeros((20, 20, 3), np.uint8))
    folder = str(tmp_path / "img")
    assert not project_import.matches_by_image([img, photo], folder)
    assert not project_import.matches_by_image([], folder)
    assert project_import.matches_by_image([img], folder)
    assert project_import.matches_by_image([photo], photo)
