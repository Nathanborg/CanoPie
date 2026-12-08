"""The tutorial's example project (examples/make_example_project.py) keeps
giving what docs/tutorial.md says it gives."""
import json
import os
import sys

import numpy as np
import pytest

from .. import canopy_finder as CF

pytestmark = [pytest.mark.io]

_EX = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "examples")


@pytest.fixture(scope="module")
def example(tmp_path_factory):
    sys.path.insert(0, _EX)
    try:
        import make_example_project as E
    finally:
        sys.path.remove(_EX)
    out = E.main(str(tmp_path_factory.mktemp("canopie_example")))
    return E, out


def test_the_example_project_has_what_the_tutorial_lists(example):
    E, out = example
    proj = json.load(open(os.path.join(out, "project.json"), encoding="utf-8"))
    assert proj["multispectral_root_names"] == ["Mosaics", "Phenocam"]
    groups = proj["multispectral_image_data_groups"]
    assert len(groups["Mosaics"]) == 3 and len(groups["Phenocam"]) == 5
    assert all(os.path.isfile(p) for g in groups.values() for p in g)
    assert set(proj["all_polygons"]) == {"tree_1", "tree_2", "tree_3", "tree_4", "tree_5", "leaf", "bare",
                                         "understory"}
    ms = sorted(os.listdir(os.path.join(out, "flight", "multispectral")))
    th = sorted(os.listdir(os.path.join(out, "flight", "thermal")))
    assert len(ms) == 16 and ms[0] == "IMG_0001_1.tif" and th == [f"IMG_{k:04d}_IR.tif" for k in (101, 102, 103, 104)]
    g = CF.georef(groups["Mosaics"][0])
    assert g is not None and g.epsg == 32721 and CF.file_band_count(groups["Mosaics"][0]) == 4


@pytest.mark.parametrize("k", [1, 2])
def test_the_crowns_are_found_at_the_built_in_offsets(example, k):
    """docs/tutorial.md section 10: 3.1 m E, 1.7 m S on date 2; 2.4 m W, 2.2 m N on date 3.
    tree_3 has lost its leaves on date 3 and is not found there: a low score (since 1.3.1's
    halved registration grey; 1.3.0 found it at 0.56), placed by hand in the tutorial."""
    E, out = example
    proj = json.load(open(os.path.join(out, "project.json"), encoding="utf-8"))
    src, tgt = proj["multispectral_image_data_groups"]["Mosaics"][0], proj["multispectral_image_data_groups"]["Mosaics"][k]
    dx, dy = E.DATES[k][1]
    for name in ("tree_1", "tree_3"):
        rec = proj["all_polygons"][name][src]
        ctx = CF.prepare_source(src, rec, {}, {"method": "stackreg"})
        r = CF.find_in_target(ctx, tgt, {}, {"method": "stackreg"})
        if name == "tree_3" and k == 2:
            assert r.status == "low_score" and r.score < CF.DEFAULTS["min_ncc"], (r.status, r.score)
            continue
        off = (np.asarray(r.raw_pts).mean(axis=0) - np.asarray(r.geo_pts).mean(axis=0)) * E.GSD
        assert r.status == "found", (name, k, r.status, r.score)
        assert abs(off[0] - dx) < 0.15 and abs(-off[1] - dy) < 0.15, (name, k, off, (dx, dy))
        assert r.score > 0.85, (name, k, r.score)
        # the table's Offset (m) with "Between orthomosaics" unticked: the georeference error
        assert abs(r.offset_m - np.hypot(dx, dy)) < 0.15, (name, k, r.offset_m)


# What the Find canopy dialog runs when the tutorial says "press Find": StackReg (the first
# Method), with "Match colours first", "Fast" and "Between orthomosaics: search only within
# 5 m" ticked, as the dialog opens (canopy_finder_dialog.CanopyFinderDialog)
DIALOG_CFG = {"method": "stackreg", "hist_match_source": True, "coarse_to_fine": True, "ortho_shift": True}


def test_the_tutorial_search_with_the_dialog_defaults(example, qapp):
    """docs/tutorial.md section 10 as the dialog runs it: on date 2 the image shift is measured
    and the five crowns are found at the built-in offset, within 0.2 m of where the shift puts
    them (the table's Offset); on date 3 it is not (StackReg and the exhaustive search
    disagree), each crown starts from where the other crowns were found, four are found in
    place, and tree_3 (bare) is a low score, not saved -- the tutorial moves it by hand."""
    from .. import canopy_finder_dialog as D
    E, out = example
    proj = json.load(open(os.path.join(out, "project.json"), encoding="utf-8"))
    mos = proj["multispectral_image_data_groups"]["Mosaics"]
    names = ("tree_1", "tree_2", "tree_3", "tree_4", "tree_5")
    jobs = [{"group": n, "rec": proj["all_polygons"][n][mos[0]],
             "targets": [{"fp": mos[k], "ax": {}} for k in (1, 2)]} for n in names]
    got = {}
    w = D.CanopyFindWorker(mos[0], jobs, {}, dict(DIALOG_CFG, workers=1, processes=False))
    w.result.connect(lambda r, t: got.__setitem__((t["group"], mos.index(t["fp"])), r))
    w.run()
    qapp.processEvents()
    assert len(got) == 10, sorted(got)
    for (name, k), r in sorted(got.items()):
        dx, dy = E.DATES[k][1]
        shift = (r.extra or {}).get("ortho_shift") or {}
        if k == 2 and name == "tree_3":
            assert r.status == "low_score" and r.status not in D.SAVABLE, (r.status, r.score, r.message)
            continue
        ctx = CF.prepare_source(mos[0], proj["all_polygons"][name][mos[0]], {}, {"method": "geo"})
        geo = CF.find_in_target(ctx, mos[k], {}, {"method": "geo"}).raw_pts      # where the georeference puts it
        off = (np.asarray(r.raw_pts).mean(axis=0) - np.asarray(geo).mean(axis=0)) * E.GSD
        assert r.status == "found", (name, k, r.status, r.score, r.message)
        assert abs(off[0] - dx) < 0.3 and abs(-off[1] - dy) < 0.3, (name, k, off, (dx, dy), r.message)
        if k == 1:
            assert shift.get("ok") and r.score > 0.85 and r.offset_m < 0.3, (name, r.score, r.offset_m, r.message)
        else:
            assert not shift.get("ok") and "other crowns" in r.message, (name, r.message)
            if name in ("tree_1", "tree_2"):
                assert r.score > 0.85 and r.offset_m < 0.3, (name, r.score, r.offset_m, r.message)


def test_tree_3_loses_its_leaves_on_the_last_date(example):
    E, out = example
    proj = json.load(open(os.path.join(out, "project.json"), encoding="utf-8"))
    mos = proj["multispectral_image_data_groups"]["Mosaics"]
    rec = proj["all_polygons"]["tree_3"][mos[0]]
    P = np.asarray(rec["points"])
    ndvi = []
    for k, fp in enumerate(mos):
        sx, sy = round(E.DATES[k][1][0] / E.GSD), round(-E.DATES[k][1][1] / E.GSD)
        x0, y0 = (P.min(axis=0) + (sx, sy)).astype(int)
        x1, y1 = (P.max(axis=0) + (sx, sy)).astype(int)
        a, _v = CF.read_raw_window(fp, x0, y0, x1, y1, bands=[0, 3])
        a = a.astype(float)
        ndvi.append(float(np.median((a[:, :, 1] - a[:, :, 0]) / (a[:, :, 1] + a[:, :, 0] + 1e-9))))
    assert ndvi[0] > 0.75 and ndvi[1] > 0.75 and ndvi[2] < 0.55, ndvi
