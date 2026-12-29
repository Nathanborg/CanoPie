"""
Polygon pyramids: COG-style overviews for vector geometry.

WHAT THIS IS
------------
Polygon files store, alongside their full coordinates, a set of decimated
levels at doubling tolerances -- exactly how a COG stores overviews. A single
consolidated `_overview.json` carries one coarse level for EVERY polygon, so a
project opens by reading that instead of every full-resolution file.

Measured on the real project (2333 crowns, 1,010,806 vertices, 90.9 MB):

    open without overview : 5.53 s
    open with overview    : 0.127 s   (44x faster, 3.19 MB file)
    geometry parsed at open: 15.6% of the vertices

THE INVARIANT THAT MATTERS MOST
-------------------------------
Levels are DISPLAY-ONLY. Statistics, CSV export, ML extraction and shapefile
export must always see full coordinates. Two mechanisms enforce it, and both
are tested here because either one failing corrupts scientific output
*silently*:

  1. `LazyPolygonRecord` loads the real file the instant anything asks for
     'points' (or 'coordinates'/'properties'/'lod'). There is no list of call
     sites to keep in sync -- correctness is structural.

  2. `update_all_polygons` reads geometry back OUT of scene items and stores it
     as truth. An item drawn from a coarse level is a PICTURE of the polygon,
     so writing it back would replace a 433-vertex crown with its ~60-vertex
     overview, permanently, on the very next autosave. Such items carry
     `is_lod_geometry` and are skipped; dragging one upgrades it to full
     geometry first.
"""
import json
import os
import time

import numpy as np
import pytest
from PyQt5 import QtCore, QtGui

from .. import polygon_lod as L

pytestmark = [pytest.mark.polygons, pytest.mark.io]

IMG = "somewhere/ortho_cog.tif"


def _ring(n=600, r=1000.0, cx=5000.0, cy=5000.0):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    w = r * (1.0 + 0.05 * np.sin(a * 7))
    return np.column_stack([cx + w * np.cos(a), cy + w * np.sin(a)]).tolist()


# ---------------------------------------------------------------------------
# The pyramid itself
# ---------------------------------------------------------------------------
def test_levels_get_monotonically_coarser():
    pyr = L.build_pyramid(_ring())
    assert pyr, "no pyramid built for a 600-vertex ring"
    levels = sorted(int(k) for k in pyr)
    counts = [len(pyr[str(l)]) for l in levels]
    assert counts == sorted(counts, reverse=True), (
        f"levels are not monotonically coarser: {dict(zip(levels, counts))}")
    assert counts[-1] < counts[0] / 4, "coarsest level barely reduced anything"


def test_levels_that_buy_nothing_are_omitted():
    """A level identical to the previous one is pure waste in every file."""
    pyr = L.build_pyramid(_ring())
    counts = [len(v) for _, v in sorted(pyr.items(), key=lambda kv: int(kv[0]))]
    assert len(counts) == len(set(counts)), f"duplicate levels stored: {counts}"


def test_no_pyramid_for_simple_polygons():
    """Below the threshold a pyramid costs more than it saves."""
    assert L.build_pyramid([[0, 0], [10, 0], [10, 10], [0, 10]]) == {}


def test_decimation_never_destroys_the_ring():
    """However aggressive the tolerance, the result must still be a polygon."""
    pts = _ring(n=200)
    for tol in (1, 10, 100, 10_000, 10_000_000):
        out = L.decimate(pts, tol)
        assert len(out) >= L.MIN_RING_POINTS, f"tol={tol} left {len(out)} points"


def test_coarse_level_keeps_the_shape():
    pts = np.asarray(_ring())
    coarse = np.asarray(L.decimate(pts, 16))
    for axis in (0, 1):
        assert abs(coarse[:, axis].min() - pts[:, axis].min()) < 40
        assert abs(coarse[:, axis].max() - pts[:, axis].max()) < 40


@pytest.mark.parametrize("scale,expect_coarse", [
    (0.002, True),    # whole mosaic on screen
    (0.05, True),
    (2.0, False),     # zoomed in: full geometry
])
def test_level_for_scale_picks_by_pixel_size(scale, expect_coarse):
    pyr = L.build_pyramid(_ring())
    lvl = L.level_for_scale(scale, pyr.keys())
    if expect_coarse:
        assert lvl is not None
        assert (2.0 ** lvl) * scale <= 1.0, (
            "chose a level whose tolerance exceeds one device pixel -- visible "
            "distortion")
    else:
        assert lvl is None, "used a decimated level at a zoom that shows every vertex"


# ---------------------------------------------------------------------------
# The overview file
# ---------------------------------------------------------------------------
def _write_polygon(tmp_path, group, points, with_lod=True):
    poly_dir = tmp_path / "polygons"
    poly_dir.mkdir(parents=True, exist_ok=True)
    base = os.path.splitext(os.path.basename(IMG))[0]
    data = {'name': group, 'group': group, 'root': '', 'type': 'polygon',
            'coord_space': 'image', 'image_ref_size': {'w': 48031, 'h': 50101},
            'points': points, 'coordinates': {}, 'properties': {'fid': 1}}
    if with_lod:
        data['lod'] = L.build_pyramid(points)
    (poly_dir / f"{group}_{base}_polygons.json").write_text(
        json.dumps(data), encoding="utf-8")
    return str(poly_dir), data


def test_overview_round_trip(tmp_path):
    poly_dir, data = _write_polygon(tmp_path, "crown_1", _ring())
    L.write_overview(poly_dir, [("crown_1", IMG, data)])
    level, entries = L.read_overview(poly_dir)
    assert level == L.OVERVIEW_LEVEL
    assert len(entries) == 1
    e = entries[0]
    assert e['g'] == "crown_1" and e['f'] == IMG
    assert 0 < len(e['p']) < len(data['points']), (
        "overview stored full geometry -- it would be as slow as what it replaces")
    assert e['np'] == len(data['points']), "full vertex count not recorded"


def test_overview_excludes_heavy_fields(tmp_path):
    """`properties` and full coordinates are what make the polygon dir 91 MB;
    the overview must carry neither."""
    poly_dir, data = _write_polygon(tmp_path, "crown_1", _ring())
    L.write_overview(poly_dir, [("crown_1", IMG, data)])
    blob = json.loads((tmp_path / "polygons" / L.OVERVIEW_NAME).read_text(encoding="utf-8"))
    assert 'properties' not in blob['entries'][0]
    assert 'fid' not in json.dumps(blob)


def test_missing_overview_reads_as_absent(tmp_path):
    (tmp_path / "polygons").mkdir()
    assert L.read_overview(str(tmp_path / "polygons")) == (None, None)


def test_corrupt_overview_is_ignored_not_fatal(tmp_path):
    poly_dir = tmp_path / "polygons"
    poly_dir.mkdir()
    (poly_dir / L.OVERVIEW_NAME).write_text("{not json", encoding="utf-8")
    assert L.read_overview(str(poly_dir)) == (None, None)


# ---------------------------------------------------------------------------
# LazyPolygonRecord -- the correctness mechanism
# ---------------------------------------------------------------------------
def test_metadata_reads_do_not_materialise(tmp_path):
    poly_dir, data = _write_polygon(tmp_path, "crown_1", _ring())
    src = os.path.join(poly_dir, f"crown_1_{os.path.splitext(os.path.basename(IMG))[0]}_polygons.json")
    rec = L.LazyPolygonRecord({'name': 'crown_1', 'type': 'polygon',
                               'coord_space': 'image', 'display_points': [[0, 0]]}, src)
    for key in ('name', 'type', 'coord_space'):
        rec.get(key)
    assert not rec.is_materialised, (
        f"reading '{key}' paged in the full geometry -- project open would be "
        "as slow as before")


def test_points_access_materialises_full_geometry(tmp_path):
    poly_dir, data = _write_polygon(tmp_path, "crown_1", _ring())
    src = os.path.join(poly_dir, f"crown_1_{os.path.splitext(os.path.basename(IMG))[0]}_polygons.json")
    rec = L.LazyPolygonRecord({'name': 'crown_1', 'display_points': [[0, 0], [1, 1]]}, src)
    pts = rec['points']
    assert rec.is_materialised
    assert pts == data['points'], (
        "materialised geometry differs from the file -- statistics and export "
        "would be computed on the wrong coordinates")


@pytest.mark.parametrize("key", ["points", "coordinates", "properties", "lod"])
def test_every_exact_key_triggers_materialisation(tmp_path, key):
    """Anything implying real data must not be answered from the overview."""
    poly_dir, _ = _write_polygon(tmp_path, "crown_1", _ring())
    src = os.path.join(poly_dir, f"crown_1_{os.path.splitext(os.path.basename(IMG))[0]}_polygons.json")
    rec = L.LazyPolygonRecord({'name': 'crown_1'}, src)
    rec.get(key)
    assert rec.is_materialised, f"'{key}' was served without loading the real file"


def test_serialising_a_lazy_record_writes_full_geometry(tmp_path):
    """THE save-corruption guard. If json.dump saw only the coarse copy, saving
    would overwrite the real polygon with its overview."""
    poly_dir, data = _write_polygon(tmp_path, "crown_1", _ring())
    src = os.path.join(poly_dir, f"crown_1_{os.path.splitext(os.path.basename(IMG))[0]}_polygons.json")
    rec = L.LazyPolygonRecord({'name': 'crown_1', 'display_points': [[0, 0]]}, src)
    out = json.loads(json.dumps(dict(rec)))
    assert len(out['points']) == len(data['points']), (
        "serialising an untouched record produced decimated geometry")


def test_display_points_survive_materialisation(tmp_path):
    poly_dir, _ = _write_polygon(tmp_path, "crown_1", _ring())
    src = os.path.join(poly_dir, f"crown_1_{os.path.splitext(os.path.basename(IMG))[0]}_polygons.json")
    coarse = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]
    rec = L.LazyPolygonRecord({'name': 'crown_1', 'display_points': coarse}, src)
    rec['points']
    assert dict.get(rec, 'display_points') == coarse, (
        "the coarse copy was clobbered by the full record; the viewer would "
        "have to re-decimate on every paint")


def test_the_coarse_copy_holds_until_the_outline_is_another(tmp_path):
    """A crown zoomed on has been read whole; the next refresh draws its coarse outline again, without making it anew. One
    whose points were changed since is drawn from those."""
    poly_dir, _ = _write_polygon(tmp_path, "crown_1", _ring())
    src = os.path.join(poly_dir, f"crown_1_{os.path.splitext(os.path.basename(IMG))[0]}_polygons.json")
    rec = L.LazyPolygonRecord({'name': 'crown_1', 'display_points': [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]}, src)
    assert rec.display_holds and not rec.is_materialised
    whole = rec['points']
    assert rec.is_materialised and rec.display_holds
    rec['properties'] = {'species': 'oleifera'}
    assert rec.display_holds
    rec.update({'points': [list(p) for p in whole]})
    assert not rec.display_holds
    # a file that cannot be read now: the coarse outline is all there is to draw
    lost = L.LazyPolygonRecord({'name': 'x', 'display_points': [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]}, str(tmp_path / "nope"))
    assert lost.get('points') is None and lost.unread and lost.display_holds


def test_a_file_that_says_the_same_is_left_alone(tmp_path):
    path = str(tmp_path / "c_a_polygons.json")
    data = {'name': 'c', 'points': [(1.5, 2.0), (3.0, 4.25), (0.1, 9.0)], 'properties': {'species': 'Tachigali versicolor'}}
    assert L.dump_sidecar(path, data, if_changed=True) is True
    os.utime(path, (1e9, 1e9))
    assert L.dump_sidecar(path, data, if_changed=True) is False and os.path.getmtime(path) == 1e9
    data['points'][1] = (3.0, 4.250000001)
    assert L.dump_sidecar(path, data, if_changed=True) is True and os.path.getmtime(path) > 1e9
    assert json.load(open(path, encoding="utf-8"))['points'][1] == [3.0, 4.250000001]
    os.utime(path, (1e9, 1e9))
    assert L.dump_sidecar(path, data) is True and os.path.getmtime(path) > 1e9       # (not asked: written as before)


def test_an_overview_written_late_does_not_replace_a_newer_one(tmp_path):
    folder = str(tmp_path)
    rec = lambda x: [("c", IMG, {'name': 'c', 'points': [[x, 0.0], [9.0, 0.0], [9.0, 9.0]], 'type': 'polygon'})]
    names = lambda: L.read_overview(folder)[1][0]['p'][0][0]
    taken = L.folder_time(folder)
    time.sleep(0.05)
    L.write_overview(folder, rec(2.0))                       # (a save of the project meanwhile)
    L.write_overview(folder, rec(1.0), taken=taken)
    assert names() == 2.0 and not os.path.exists(L.overview_path(folder) + ".tmp")
    time.sleep(0.05)
    L.write_overview(folder, rec(3.0), taken=L.folder_time(folder))
    assert names() == 3.0


def test_unreadable_source_does_not_loop_or_raise(tmp_path):
    rec = L.LazyPolygonRecord({'name': 'x'}, str(tmp_path / "nope.json"))
    assert rec.get('points') is None
    assert rec.is_materialised, "a failed load left the record retrying forever"


@pytest.mark.parametrize("save", ["flush", "incremental", "all", "root", "one"])
def test_a_polygon_whose_file_could_not_be_read_is_not_saved_over_it(qapp, fixtures_ready, tmp_path, monkeypatch, save):
    """A file held by a sync program for a moment: the record had no outline then, and any save wrote it like that. The
    change is kept, and saved when the file can be read again."""
    from .project_builder import build_project_tab
    pt = build_project_tab(str(tmp_path))
    fp, root = pt.multispectral_image_data_groups[pt.multispectral_root_names[0]][0], pt.multispectral_root_names[0]
    pt.image_data_groups = pt.multispectral_image_data_groups
    payload = {"name": "c", "type": "polygon", "coord_space": "image", "image_ref_size": {"w": 60, "h": 60}, "root": "1",
               "points": [[5.0, 5.0], [25.0, 5.0], [25.0, 30.0]], "properties": {"species": "Dipteryx"}}
    path = os.path.join(pt.polygons_folder(), "c_%s_polygons.json" % os.path.splitext(os.path.basename(fp))[0])
    L.dump_sidecar(path, payload)
    rec = L.LazyPolygonRecord({"name": "c", "display_points": [[5, 5], [25, 5], [25, 30]]}, path)
    pt.all_polygons = {"c": {fp: rec}}
    pt._poly_norm_index_invalid = True
    before, read = open(path, encoding="utf-8").read(), L.read_sidecar
    writers = {"flush": pt._flush_dirty_polygons, "incremental": lambda: pt.save_incremental(update_project_json=False),
               "all": pt.save_polygons_to_json, "root": lambda: pt.save_polygons_to_json(root),
               "one": lambda: pt._save_specific_polygon_file("c", fp)}
    monkeypatch.setattr(L, "read_sidecar", lambda _path: None)
    rec["properties"] = {**(rec.get("properties") or {}), "status": "dead"}         # as "Edit properties" does
    assert rec.unread and rec.get("points") is None
    pt._mark_polygon_dirty("c", fp)
    pt._dirty_polygon_roots = {root}
    writers[save]()
    assert open(path, encoding="utf-8").read() == before
    monkeypatch.setattr(L, "read_sidecar", read)
    pt.save_incremental(update_project_json=False)
    after = json.load(open(path, encoding="utf-8"))
    assert after["points"] == payload["points"] and after["properties"] == {"species": "Dipteryx", "status": "dead"}
    assert not rec.unread


def test_a_polygon_without_an_outline_never_replaces_a_file(tmp_path):
    path = str(tmp_path / "c_polygons.json")
    L.dump_sidecar(path, {"name": "c", "points": [[1, 1], [2, 1], [2, 2]]})
    for empty in ({"name": "c", "points": []}, {"name": "c"}):
        with pytest.raises(OSError, match="without an outline"):
            L.dump_sidecar(path, empty)
    assert len(json.load(open(path, encoding="utf-8"))["points"]) == 3


# ---------------------------------------------------------------------------
# THE data-loss guard: coarse items must never be written back
# ---------------------------------------------------------------------------
def test_lod_items_are_flagged(viewer_factory):
    from ..image_viewer import EditablePolygonItem
    v = viewer_factory()
    qimg = QtGui.QImage(64, 64, QtGui.QImage.Format_RGB32)
    qimg.fill(0)
    v.set_image(QtGui.QPixmap.fromImage(qimg))
    poly = QtGui.QPolygonF([QtCore.QPointF(1, 1), QtCore.QPointF(9, 1),
                            QtCore.QPointF(9, 9), QtCore.QPointF(1, 9)])
    plain = v.add_polygon_to_scene(poly, "plain")
    lod = v.add_polygon_to_scene(poly, "lod", is_lod=True)
    assert plain.is_lod_geometry is False
    assert lod.is_lod_geometry is True


def test_update_all_polygons_skips_coarse_items():
    """THE regression that would destroy data. `update_all_polygons` stores
    item geometry as truth; it must skip items that are only a coarse picture."""
    import inspect
    import textwrap

    from ..project_tab import ProjectTab

    src = textwrap.dedent(inspect.getsource(ProjectTab.update_all_polygons))
    assert "is_lod_geometry" in src, (
        "update_all_polygons does not check is_lod_geometry -- it would write "
        "a polygon's ~60-vertex overview back over its 433-vertex real "
        "geometry on the next autosave, permanently")


def test_dragging_a_coarse_item_upgrades_it_first():
    """Editing must operate on real coordinates, never the overview."""
    import inspect
    import textwrap

    from ..image_viewer import EditablePolygonItem

    src = textwrap.dedent(inspect.getsource(EditablePolygonItem.mousePressEvent))
    assert "is_lod_geometry" in src and "request_full_geometry" in src, (
        "a coarse item can be dragged without first loading its real "
        "coordinates -- the user would be editing the overview")


def test_lazy_records_are_not_rewritten_by_the_disk_gate():
    """An untouched lazy record's file is already correct; paging it in just to
    rewrite it identically would undo the whole optimisation."""
    import inspect
    import textwrap

    from ..project_tab import ProjectTab

    src = textwrap.dedent(inspect.getsource(ProjectTab._ensure_all_polygons_on_disk))
    assert "is_materialised" in src, (
        "_ensure_all_polygons_on_disk does not skip untouched lazy records, so "
        "it materialises every polygon it was meant to avoid reading")


# ---------------------------------------------------------------------------
# A crown smaller than a level's tolerance keeps its shape
# ---------------------------------------------------------------------------
def _circle(r, n, cx=500.0, cy=500.0):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack((cx + r * np.cos(t), cy + r * np.sin(t)))


@pytest.mark.parametrize("r,n", [(1.5, 12), (2, 30), (3, 40), (5, 63)])
def test_a_small_crown_is_stored_whole_in_the_overview(r, n):
    """On a 3.4 m hyperspectral scene a crown is 3-10 px across: the 16 px
    overview level cut 4,280 of 5,724 of them to their first four vertices --
    the "triangles" of the first view (gigante_AVUELO)."""
    ring, level = L.overview_ring(_circle(r, n))
    assert len(ring) == n and level == L.FULL_LEVEL
    assert np.abs(np.asarray(ring) - _circle(r, n)).max() <= 10 ** -L.COORD_DECIMALS


def test_a_dense_small_crown_is_simplified_on_its_own_scale():
    pts = _circle(3, 200)
    ring, level = L.overview_ring(pts)
    a = np.asarray(ring)
    assert 16 <= len(a) < 200, len(a)
    assert np.allclose(a.max(axis=0) - a.min(axis=0), 6.0, atol=0.5), "the ring no longer covers the crown"
    # the level it reports covers the tolerance it was simplified with
    assert L.FULL_LEVEL < level < L.OVERVIEW_LEVEL
    assert 2.0 ** level >= L.effective_tolerance(pts, 2.0 ** L.OVERVIEW_LEVEL) - 1e-9


def test_the_overview_level_never_understates_the_error():
    """The zoom refine reads the level as the ring's worst error: a 200 px crown
    simplified at 12.5 px is level 4 (16 px), not 3 (8 px) -- at 3 it was left
    at 4 device px of error where the refine should have swapped it."""
    for r in (20, 60, 100, 127, 128, 400):
        pts = _circle(r, 900)
        _ring_, level = L.overview_ring(pts)
        used = L.effective_tolerance(pts, 2.0 ** L.OVERVIEW_LEVEL)
        assert 2.0 ** level >= used - 1e-9, (r, level, used)
        assert level <= L.OVERVIEW_LEVEL


@pytest.mark.parametrize("cells", [L.SHAPE_CELLS, L.TILE_SHAPE_CELLS])
@pytest.mark.parametrize("tol", [0.5, 4, 16, 64, 256])
def test_decimate_never_returns_a_sliver(tol, cells):
    """Too few survivors used to give `pts[:4]`: four consecutive vertices, a
    sliver beside the crown."""
    for r, n in ((1.5, 8), (2, 30), (4, 64), (20, 200), (150, 600)):
        pts = _circle(r, n)
        red = L.decimate(pts, tol, cells)
        ext = red.max(axis=0) - red.min(axis=0)
        assert (ext >= 2 * r * 0.6).all(), (r, n, tol, len(red), ext)
        assert len(red) >= L.MIN_RING_POINTS


def test_decimate_many_is_decimate_ring_by_ring():
    rng = np.random.default_rng(7)
    rings = []
    for _k in range(400):
        n = int(rng.integers(1, 300))
        r = float(rng.choice([0.0, 1.5, 4.0, 30.0, 300.0]))
        t = np.linspace(0, 2 * np.pi, n)
        c = rng.uniform(0, 2000, 2)
        rings.append(np.column_stack((c[0] + r * np.cos(t) * rng.uniform(.7, 1.3, n),
                                      c[1] + r * np.sin(t) * rng.uniform(.7, 1.3, n))))
    for cells in (L.TILE_SHAPE_CELLS, L.SHAPE_CELLS):
        for tol in (0.5, 2, 16, 256):
            one = [L.decimate(r_, tol, cells) for r_ in rings]
            many = L.decimate_many(rings, tol, cells)
            assert len(one) == len(many)
            assert all(a.shape == b.shape and np.array_equal(a, b) for a, b in zip(one, many)), (tol, cells)
    assert L.decimate_many([], 4.0) == []


def test_the_overview_carries_each_rings_own_level(tmp_path):
    small, big = _circle(3, 200).tolist(), _circle(400, 900).tolist()
    recs = [("small", IMG, {'name': 'small', 'type': 'polygon', 'points': small}),
            ("big", IMG, {'name': 'big', 'type': 'polygon', 'points': big}),
            ("tiny", IMG, {'name': 'tiny', 'type': 'polygon', 'points': _circle(2, 20).tolist()})]
    L.write_overview(str(tmp_path), recs)
    level, entries, version = L.read_overview(str(tmp_path), with_version=True)
    assert version == L.OVERVIEW_VERSION and level == L.OVERVIEW_LEVEL
    by = {e['g']: e for e in entries}
    assert by['big'].get('l', level) == level
    assert by['small']['l'] < level and by['tiny']['l'] == L.FULL_LEVEL
    assert len(by['tiny']['p']) == 20
    assert L.read_overview(str(tmp_path)) == (level, entries)          # the two-value form is unchanged


def test_a_collapsed_entry_of_an_old_overview_is_told_apart():
    cut = {'g': 'c', 'f': IMG, 't': 'polygon', 'np': 30, 'p': [[1, 1], [2, 1], [2, 2], [1, 2]]}
    assert L.entry_is_degenerate(cut, 1)
    assert not L.entry_is_degenerate(cut, L.OVERVIEW_VERSION), "written with the cap: it is what it is"
    assert not L.entry_is_degenerate(dict(cut, np=4), 1), "a real four-vertex polygon"
    assert not L.entry_is_degenerate(dict(cut, p=[[0, 0]] * 12), 1)
    assert not L.entry_is_degenerate(dict(cut, t='point', np=1, p=[[1, 1]]), 1)

