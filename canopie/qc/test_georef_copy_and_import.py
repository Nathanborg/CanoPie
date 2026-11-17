"""
Copy to all roots and shapefile import on georeferenced mosaics of one forest
(Nathan, 2026-11-17, C:\\BCI_a_bunch: 20 streamed BCI orthomosaics in 4 roots,
4,500 crowns of a crown map).

  * A copy between georeferenced images with different frames places a crown
    on the same GROUND (an affine fitted to the georeference), not at the same
    fraction of the image: on BCI the same ground sat ~11,000 x 6,600 px
    apart between two mosaics.
  * The copy reads each source crown once for all its target images, and does
    nothing for a target that is already the very same file.
  * The import puts a feature on every image that covers it (an option), with
    a quick "fully inside" footprint test and the CRS step shared by the
    images of one feature, and keeps the points as arrays to the writer.
"""
import json
import os

import numpy as np
import pytest

from .. import view_alignment as VA
from .test_canopy_finder import GSD, OX, OY, Scene

pytestmark = [pytest.mark.polygons, pytest.mark.io]


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    return Scene(str(tmp_path_factory.mktemp("georef_copy")))


def _georef_truth(sc, P):
    """Where the GEOREFERENCE (not the true ground: the scene's target has a
    deliberate 7.3 m error) puts source pixels P on the target."""
    wx, wy = OX + P[:, 0] * GSD, OY - P[:, 1] * GSD
    return np.column_stack(((wx - sc.tox) / sc.tgsd, (sc.toy - wy) / sc.tgsd))


def test_a_copy_between_georeferenced_images_lands_on_the_same_ground(synthetic_project, scene):
    pt = synthetic_project
    pt.__dict__.pop("_georef_pm_cache", None)
    pm = pt._georef_point_map(scene.src, scene.tgt)
    assert pm is not None and pm.get("kind") == "georef"
    got = VA.map_record_points(scene.P, pm)
    assert np.abs(got - _georef_truth(scene, scene.P)).max() < 0.6
    # the same frame both ways: the plain copy is already right, no map
    assert pt._georef_point_map(scene.src, scene.src) is None


def test_a_job_reads_its_source_once_for_every_target(tmp_path):
    from .. import polygon_bulk, polygon_lod
    src = tmp_path / "src_polygons.json"
    rec = {"points": [[0, 0], [100, 0], [100, 50]], "coord_space": "image",
           "image_ref_size": {"w": 1000, "h": 800}, "type": "polygon", "name": "g"}
    src.write_text(json.dumps(rec))
    reads = []
    orig = polygon_lod.read_sidecar
    polygon_lod.read_sidecar = lambda p: (reads.append(p), orig(p))[1]
    try:
        jobs = []
        for k in range(5):
            jobs.append({"group": "g", "dst_fp": str(tmp_path / f"t{k}.tif"),
                         "sidecar": str(tmp_path / f"g_t{k}_polygons.json"), "src_path": str(src),
                         "src_wh": (1000, 800), "dst_wh": (500, 400), "root_id": "1", "coords": None,
                         "point_map": {"M": [[0.5, 0, k], [0, 0.5, 0]], "src_ax": {}, "dst_ax": {},
                                       "src_raw_wh": (1000, 800), "dst_raw_wh": (500, 400)}})
        out = polygon_bulk._run_chunk(jobs, list(range(5)), "2026-11-17 00:00:00")
    finally:
        polygon_lod.read_sidecar = orig
    assert all(err is None for _i, _m, _t, err in out)
    assert len(reads) == 1, "the source sidecar was parsed once per target"
    pts = polygon_lod.read_sidecar(str(tmp_path / "g_t3_polygons.json"))["points"]
    assert np.allclose(pts, [[3, 0], [53, 0], [53, 25]])


def test_imported_points_can_be_arrays_all_the_way_to_the_sidecar(tmp_path):
    from .. import polygon_bulk, polygon_lod
    pts = np.array([[1.0, 2.0], [30.0, 2.0], [30.0, 40.0]])
    job = {"group": "g", "dst_fp": str(tmp_path / "a.tif"), "sidecar": str(tmp_path / "g_a_polygons.json"),
           "src": {"points": pts, "coord_space": "image", "image_ref_size": {"w": 100, "h": 100},
                   "type": "polygon", "name": "g"},
           "src_wh": (100, 100), "dst_wh": (100, 100), "root_id": "1", "coords": None}
    meta, _trash, _linked = polygon_bulk.run_job(job)
    assert meta["full_point_count"] == 3
    assert polygon_lod.read_sidecar(job["sidecar"])["points"] == pts.tolist()


def test_a_feature_goes_on_every_image_that_covers_it():
    from shapely.geometry import box
    from ..spatial_index import SpatialIndexManager
    m = SpatialIndexManager()
    m.image_records = [{"filepath": "a.tif", "center": None}, {"filepath": "b.tif", "center": None},
                       {"filepath": "c.tif", "center": None}]
    m.footprint_polygons = [box(0, 0, 10, 10), box(5, 0, 15, 10), box(20, 20, 30, 30)]
    from shapely.strtree import STRtree
    m.str_tree = STRtree(m.footprint_polygons)
    m.kd_tree = None
    crown = [(6.0, 4.0), (8.0, 4.0), (8.0, 6.0), (6.0, 6.0)]           # inside a and b
    every = m.match_feature_geometry(crown, None, match_all_overlapping=True)
    best = m.match_feature_geometry(crown, None, match_all_overlapping=False)
    assert sorted(f for f, _s, _k in every) == ["a.tif", "b.tif"]
    assert all(s == 1.0 for _f, s, _k in every)
    assert len(best) == 1
    edge = [(9.0, 4.0), (11.0, 4.0), (11.0, 6.0), (9.0, 6.0)]          # half on a, all on b
    got = dict((f, s) for f, s, _k in m.match_feature_geometry(edge, None, match_all_overlapping=True))
    assert got["a.tif"] == pytest.approx(0.5) and got["b.tif"] == pytest.approx(1.0)


def test_reprojection_as_an_array_matches_the_list(scene):
    from ..shapefile_io import reproject_shapefile_geometry_to_image_pixels as R
    geo = np.column_stack((OX + scene.P[:, 0] * GSD, OY - scene.P[:, 1] * GSD))
    n = scene.B.shape[0]
    a = R(geo, None, scene.src, ref_size={"w": n, "h": n}, as_array=True)
    b = R(geo.tolist(), None, scene.src, ref_size={"w": n, "h": n})
    assert isinstance(a, np.ndarray) and np.allclose(a, np.asarray(b))
    assert np.abs(a - scene.P).max() < 0.6
