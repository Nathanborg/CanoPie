"""
Validate the crown annotator against field observations.

Takes a crown map (a polygon shapefile with a field-observed class per crown,
e.g. the BCI crown map's ``Liana`` index 0-4), puts the crowns on one image
(georeferenced: any CRS the .prj names, any image CanoPie reads with a
transform, including ArcGIS tile pointers), asks Claude for the matching
built-in field on a stratified sample, as Annotate crowns asks about a crown
with one date (crown_series.py), and reports how well the two agree.

    python -m canopie.crown_validate \\
        --shapefile C:\\BCI_a_bunch\\converted_vectors\\combined_crownmaps_2025\\combined_crownmaps_2025_woodysp6_final.shp \\
        --image "C:\\Users\\natha\\CanoPie remote images\\BCI_50ha_Orthophoto_February_2025.cogref" \\
        --per-class 10 --dry-run

``--dry-run`` writes the crops (and a contact sheet) only, so the alignment can
be checked before anything is sent. Without it each crop goes to Claude (your
login via Claude Code, or an API key) and the results land in
``<out>/validation.csv``, ``summary.txt`` and ``summary.json``.

Class mapping (default, the usual liana-load scale): 0 = none, 1 = 1-25 %,
2 = 26-50 %, 3 = 51-75 %, 4 = 76-100 % of the crown. Claude's percentage is
binned with ``--cuts`` (upper bounds of classes 0-3). Check that the field
protocol really uses that scale before quoting the numbers.
"""
from __future__ import annotations

import csv
import json
import logging
import os
import random

import numpy as np

from . import canopy_finder as CF
from . import crown_annotator as ca
from . import crown_series as CS

DEFAULT_SITE = ("RGB orthophotos of the 50-ha forest dynamics plot on Barro Colorado Island, "
                "Panama. Dry season December-April, wet season May-November.")


# --- crowns ---------------------------------------------------------------------
def _ring(feat):
    """The largest ring of a polygon feature (exterior of the main part)."""
    parts = feat.get("parts") or [feat.get("geometry") or []]
    parts = [p for p in parts if p and len(p) >= 3]
    if not parts:
        return None

    def area(r):
        a = np.asarray(r, dtype=np.float64)
        x, y = a[:, 0], a[:, 1]
        return abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2.0
    return max(parts, key=area)


def load_crowns(shp_path, field, image_path, min_area=0.0, min_illum=None, valid=None):
    """Crowns of the shapefile that fall on the image, in its pixel space.

    Returns (crowns, image_size, stats): crowns are dicts with ``points``
    (image pixels), ``truth`` (the field value as an int), ``props``.
    """
    from pyproj import CRS, Transformer
    from . import shapefile_io as sio
    from . import raster_reader as rr

    feats = sio.read_shapefile(shp_path)
    prj = os.path.splitext(shp_path)[0] + ".prj"
    src = CRS.from_wkt(open(prj, encoding="utf-8", errors="ignore").read()) if os.path.isfile(prj) else None
    prof = rr.probe(image_path)
    if prof is None or not getattr(prof, "transform", None) or not getattr(prof, "epsg", None):
        raise RuntimeError("The image has no georeference CanoPie can read: %s" % image_path)
    if src is None:
        raise RuntimeError("The shapefile has no .prj; its coordinate system is unknown.")
    x0, a, b, y0, d, e = [float(v) for v in prof.transform]
    W, H = int(prof.width), int(prof.height)
    tr = Transformer.from_crs(src, CRS.from_epsg(int(prof.epsg)), always_xy=True)
    stats = {"features": len(feats), "no_value": 0, "small": 0, "shaded": 0, "off_image": 0}
    crowns = []
    for f in feats:
        props = dict(f.get("properties") or {})
        try:
            truth = int(float(str(props.get(field, "")).strip()))
        except ValueError:
            stats["no_value"] += 1
            continue
        if valid is not None and truth not in valid:
            stats["no_value"] += 1
            continue
        try:
            if min_area and float(props.get("Area_m2") or 0) < min_area:
                stats["small"] += 1
                continue
        except ValueError:
            pass
        if min_illum is not None and "Illuminati" in props:
            try:
                if float(props["Illuminati"]) < min_illum:
                    stats["shaded"] += 1
                    continue
            except ValueError:
                pass
        ring = _ring(f)
        if ring is None:
            continue
        xs, ys = tr.transform(np.asarray(ring)[:, 0], np.asarray(ring)[:, 1])
        px, py = np.linalg.solve([[a, b], [d, e]], [np.asarray(xs) - x0, np.asarray(ys) - y0])
        if px.min() < 0 or py.min() < 0 or px.max() >= W or py.max() >= H:
            stats["off_image"] += 1
            continue
        crowns.append({"points": np.stack([px, py], axis=1).tolist(), "truth": truth, "props": props})
    return crowns, {"w": W, "h": H}, stats


def as_tree(crown, name, image, geo=None):
    """A crown of load_crowns() as crown_series asks about it. ``geo``: the image's canopy_finder frame."""
    pts = np.asarray(crown["points"], np.float64)
    located = geo is not None and geo.located
    shot = CS.Shot(name, image, {}, pts, float(np.mean(CF.gsd_m(geo, *pts.mean(axis=0)))) if located else None)
    return CS.Tree(name, shot, [shot])


def picture(read, tree, max_nodata):
    """The JPEG of the crown as it is sent, None where more than ``max_nodata`` of its box holds no data (the edge of
    the mosaic, missing tiles)."""
    t = tree.ref
    (x0, y0), (x1, y1) = np.floor(t.pts.min(axis=0)).astype(int), np.ceil(t.pts.max(axis=0)).astype(int)
    a, ok, _f, _o = read(t.fp, t.ax, x0, y0, x1, y1, bands=t.bands, factor=max(1.0, max(x1 - x0, y1 - y0) / 400.0))
    if a.size == 0 or float((~ok | (np.nan_to_num(a).max(axis=2) == 0)).mean()) > max_nodata:
        return None
    return CS.look(read, tree, t)


def stratified(crowns, per_class, seed=0):
    rnd = random.Random(seed)
    by = {}
    for c in crowns:
        by.setdefault(c["truth"], []).append(c)
    out = []
    for k in sorted(by):
        items = by[k][:]
        rnd.shuffle(items)
        out += items[:per_class]
    return out


# --- scoring ------------------------------------------------------------------------
def to_class(pct, cuts):
    if pct is None:
        return None
    for k, c in enumerate(cuts):
        if pct <= c:
            return k
    return len(cuts)


def _ranks(a):
    a = np.asarray(a, dtype=np.float64)
    order = a.argsort(kind="mergesort")
    r = np.empty(len(a))
    r[order] = np.arange(len(a))
    for v in np.unique(a):                  # average ties
        idx = a == v
        r[idx] = r[idx].mean()
    return r


def spearman(x, y):
    if len(x) < 3:
        return None
    rx, ry = _ranks(x), _ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def weighted_kappa(truth, pred, k):
    """Quadratic-weighted Cohen's kappa for classes 0..k-1."""
    O = np.zeros((k, k))
    for t, p in zip(truth, pred):
        O[t, p] += 1
    n = O.sum()
    if n == 0:
        return None
    w = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)], dtype=float) / (k - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / n
    den = (w * E).sum()
    return None if den == 0 else float(1 - (w * O).sum() / den)


def summarise(rows, cuts, n_classes):
    ok = [r for r in rows if r.get("pred_class") is not None]
    t = [r["truth"] for r in ok]
    p = [r["pred_class"] for r in ok]
    pct = [r["claude_pct"] for r in ok]
    cm = [[0] * n_classes for _ in range(n_classes)]
    for a, b in zip(t, p):
        cm[a][b] += 1
    by_class = {}
    for k in range(n_classes):
        v = [r["claude_pct"] for r in ok if r["truth"] == k]
        if v:
            by_class[k] = {"n": len(v), "mean_pct": round(float(np.mean(v)), 1),
                           "median_pct": round(float(np.median(v)), 1)}
    present = sorted({r["truth"] for r in ok})
    auc = None
    if len(present) >= 2:
        hi = [r["claude_pct"] for r in ok if r["truth"] == present[-1]]
        lo = [r["claude_pct"] for r in ok if r["truth"] == present[0]]
        auc = round(sum((x > y) + 0.5 * (x == y) for x in hi for y in lo) / float(len(hi) * len(lo)), 3)
    return {
        "n": len(ok), "failed": len(rows) - len(ok),
        "auc_highest_vs_lowest_class": auc,
        "exact": round(float(np.mean([a == b for a, b in zip(t, p)])), 3) if ok else None,
        "within_one": round(float(np.mean([abs(a - b) <= 1 for a, b in zip(t, p)])), 3) if ok else None,
        "spearman_pct_vs_class": None if spearman(pct, t) is None else round(spearman(pct, t), 3),
        "weighted_kappa": None if weighted_kappa(t, p, n_classes) is None else round(weighted_kappa(t, p, n_classes), 3),
        "presence_accuracy": round(float(np.mean([(a > 0) == (b > 0) for a, b in zip(t, p)])), 3) if ok else None,
        "confusion_rows_truth_cols_claude": cm, "by_truth_class": by_class, "cuts": cuts}


def format_summary(s, field):
    lines = ["Claude vs field '%s' on %d crowns (%d failed)" % (field, s["n"], s["failed"]),
             "  exact class agreement : %s" % s["exact"],
             "  within one class      : %s" % s["within_one"],
             "  presence/absence acc. : %s" % s["presence_accuracy"],
             "  weighted kappa (quad.): %s" % s["weighted_kappa"],
             "  Spearman (Claude %% vs class): %s" % s["spearman_pct_vs_class"],
             "  AUC, highest vs lowest field class (0.5 = chance): %s" % s["auc_highest_vs_lowest_class"],
             "  Claude % by field class: " + ", ".join(
                 "%s: mean %s / median %s (n=%d)" % (k, v["mean_pct"], v["median_pct"], v["n"])
                 for k, v in s["by_truth_class"].items()),
             "  confusion (rows = field class, columns = Claude class):"]
    for k, row in enumerate(s["confusion_rows_truth_cols_claude"]):
        lines.append("    %d | %s" % (k, " ".join("%3d" % c for c in row)))
    return "\n".join(lines)


# --- few-shot examples -------------------------------------------------------------
def class_labels(cuts):
    """['none', '1-25 %', ...] for classes 0..len(cuts)."""
    out = ["none"]
    lo = None                               # class 1 starts at 1 %, whatever cut 0 is
    for c in list(cuts[1:]) + [100]:
        out.append("%d-%d %%" % (1 if lo is None else round(lo) + 1, round(c)))
        lo = c
    return out


def _tag(c):
    return str(c["props"].get("Plot_tag") or c["props"].get("Tag") or id(c))


def few_shot_grid(read, image, geo, crowns, per_class, cuts, seed=1, exclude=(), side=256, max_nodata=0.03):
    """One labelled image: a column per field class, ``per_class`` example
    crowns each, drawn from crowns NOT in ``exclude`` (the test sample).
    Returns (jpg bytes, label text, [tags used])."""
    import cv2
    rnd = random.Random(seed)
    labels = class_labels(cuts)
    n = len(cuts) + 1
    cols, used = [], []
    for k in range(n):
        pool = [c for c in crowns if c["truth"] == k and _tag(c) not in exclude]
        rnd.shuffle(pool)
        tiles = []
        for c in pool:
            if len(tiles) >= per_class:
                break
            jpg = picture(read, as_tree(c, _tag(c), image, geo), max_nodata)
            if jpg is None:
                continue
            tiles.append(cv2.resize(cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)[..., ::-1], (side, side)))
            used.append(_tag(c))
        while len(tiles) < per_class:
            tiles.append(np.zeros((side, side, 3), np.uint8))
        head = np.full((34, side, 3), 255, np.uint8)
        cv2.putText(head, "class %d: %s" % (k, labels[k]), (6, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                    (0, 0, 0), 2, cv2.LINE_AA)
        cols.append(np.vstack([head] + tiles))
        cols.append(np.full((cols[-1].shape[0], 6, 3), 255, np.uint8))
    grid = np.hstack(cols[:-1])
    text = ("examples.jpg holds LABELLED EXAMPLES from field surveys of this same forest and mosaic. Each COLUMN is one "
            "field liana class, scored by observers on the ground for the outlined crown: "
            + "; ".join("class %d = %s of the crown covered by lianas" % (k, labels[k]) for k in range(n))
            + ". Study how the classes differ in THIS imagery, then estimate the crown of ref.jpg on the "
              "same scale.")
    return ca.jpeg_bytes(grid, 85), text, used


# --- an inspection project ---------------------------------------------------------
def export_project(project_dir, shp, images, field, tags, results=None, min_area=0.0, valid=None):
    """A small CanoPie project: one root with ``images``, and the crowns whose
    tag is in ``tags`` as polygons on each image (named 'L<class>_<tag>'), with
    the field value and any Claude results as properties. For checking by eye
    that the crown map sits on the crowns of each mosaic."""
    import time as _t
    pdir = os.path.join(project_dir, "polygons")
    os.makedirs(pdir, exist_ok=True)
    tags = set(tags)
    results = results or {}
    n_written = 0
    for img in images:
        crowns, ref, _st = load_crowns(shp, field, img, min_area=min_area, valid=valid)
        base = os.path.splitext(os.path.basename(img))[0]
        for c in crowns:
            tag = _tag(c)
            if tag not in tags:
                continue
            group = "L%d_%s" % (c["truth"], ca._safe(tag, 40))
            props = {"field %s" % field.lower(): c["truth"],
                     "species": c["props"].get("SpeciesNam", ""),
                     "plot tag": tag, "area m2": c["props"].get("Area_m2", ""),
                     "census date": c["props"].get("Census_dat", "")}
            props.update(results.get(tag, {}))
            rec = {"points": [[round(x, 2), round(y, 2)] for x, y in c["points"]], "name": group,
                   "root": "1", "coordinates": {"latitude": None, "longitude": None},
                   "type": "polygon", "coord_space": "image", "image_ref_size": ref,
                   "properties": props, "last_modified": _t.strftime("%Y-%m-%d %H:%M:%S")}
            with open(os.path.join(pdir, "%s_%s_polygons.json" % (group, base)), "w", encoding="utf-8") as fh:
                json.dump(rec, fh)
            n_written += 1
    folder = os.path.dirname(os.path.abspath(images[0]))
    files = [os.path.basename(i) for i in images]
    numeric = ["field %s" % field.lower()] + sorted({k for r in results.values() for k, v in r.items()
                                                     if isinstance(v, (int, float))})
    proj = {"project_name": os.path.basename(os.path.abspath(project_dir)), "mode": "rgb_only",
            "root_offset": 0, "all_polygons": {}, "polygons_external": True, "current_root_index": 0,
            "root_coordinates": {"Remote1": {"latitude": None, "longitude": None}},
            "root_mapping": {"1": {"folder1": {"dir": folder, "files": files},
                                   "folder2": {"dir": None, "files": []}, "RGB": None, "thermal": None}},
            "rgb_folder_path": folder, "batch_size": 5, "multispectral_root_names": ["Remote1"],
            "multispectral_image_data_groups": {"Remote1": [os.path.join(folder, f) for f in files]},
            "annotator": {"version": 2, "values": {}, "properties": [
                {"id": "cv%02d" % i, "name": nm, "kind": "numeric", "scope": "project", "scope_value": None,
                 "label": None, "minimum": 0.0, "maximum": 4.0 if nm.startswith("field") else 100.0,
                 "step": 1.0, "choices": [], "multi": False, "export": True, "patch_sets_value": None}
                for i, nm in enumerate(numeric)]}}
    with open(os.path.join(project_dir, "project.json"), "w", encoding="utf-8") as fh:
        json.dump(proj, fh, indent=2)
    return n_written


# --- calibration ---------------------------------------------------------------------
def fit_cuts(xs, ys, n_classes):
    """Cut-points (upper bounds of classes 0..n-2) on Claude's percentage that
    maximise the quadratic-weighted kappa against the field classes. Exhaustive
    over midpoints between observed values (equal cuts = an empty class)."""
    import itertools
    u = sorted(set(float(x) for x in xs))
    cand = [u[0] - 1.0] + [(a + b) / 2.0 for a, b in zip(u, u[1:])] + [u[-1] + 1.0]
    best, best_key = None, None
    for cuts in itertools.combinations_with_replacement(cand, n_classes - 1):
        pred = [to_class(x, cuts) for x in xs]
        k = weighted_kappa(ys, pred, n_classes)
        exact = float(np.mean([a == b for a, b in zip(ys, pred)]))
        key = (-1.0 if k is None else k, exact)
        if best_key is None or key > best_key:
            best, best_key = list(cuts), key
    return best


def calibrate(rows, n_classes, folds=5, seed=0):
    """Fit cut-points on all crowns, and judge them by k-fold cross-validation
    (each crown predicted by cuts fitted without it)."""
    ok = [r for r in rows if r.get("claude_pct") not in (None, "")]
    xs = [float(r["claude_pct"]) for r in ok]
    ys = [int(r["truth"]) for r in ok]
    if len(ok) < 2 * folds:
        return None
    rnd = random.Random(seed)
    fold_of = {}
    for k in sorted(set(ys)):                       # stratified folds
        idx = [i for i, y in enumerate(ys) if y == k]
        rnd.shuffle(idx)
        for j, i in enumerate(idx):
            fold_of[i] = j % folds
    pred = [None] * len(ok)
    for f in range(folds):
        tr = [i for i in range(len(ok)) if fold_of[i] != f]
        cuts = fit_cuts([xs[i] for i in tr], [ys[i] for i in tr], n_classes)
        for i in range(len(ok)):
            if fold_of[i] == f:
                pred[i] = to_class(xs[i], cuts)
    full = fit_cuts(xs, ys, n_classes)
    fitted = [to_class(x, full) for x in xs]

    def scores(p):
        return {"exact": round(float(np.mean([a == b for a, b in zip(ys, p)])), 3),
                "within_one": round(float(np.mean([abs(a - b) <= 1 for a, b in zip(ys, p)])), 3),
                "weighted_kappa": round(weighted_kappa(ys, p, n_classes), 3)}
    # what guessing the commonest class would score, for comparison
    base = max(set(ys), key=ys.count)
    return {"n": len(ok), "cuts": [round(c, 2) for c in full], "in_sample": scores(fitted),
            "cross_validated": scores(pred), "folds": folds,
            "baseline_most_common_class": scores([base] * len(ys))}


def format_calibration(c, field):
    if not c:
        return "Calibration: too few crowns."
    return "\n".join([
        "Calibration of Claude's %% to field '%s' classes (n=%d, %d-fold CV):" % (field, c["n"], c["folds"]),
        "  cut-points (upper bounds of classes 0..%d): %s" % (len(c["cuts"]) - 1, c["cuts"]),
        "  cross-validated: exact %(exact)s, within one %(within_one)s, weighted kappa %(weighted_kappa)s" % c["cross_validated"],
        "  in-sample (optimistic): exact %(exact)s, within one %(within_one)s, weighted kappa %(weighted_kappa)s" % c["in_sample"],
        "  baseline (always the commonest class): exact %(exact)s, within one %(within_one)s" % c["baseline_most_common_class"]])


def calibrate_dir(out, field="Liana", n_classes=5):
    with open(os.path.join(out, "validation.csv"), encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    c = calibrate(rows, n_classes)
    text = format_calibration(c, field)
    with open(os.path.join(out, "calibration.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    with open(os.path.join(out, "calibration.json"), "w", encoding="utf-8") as fh:
        json.dump(c, fh, indent=1)
    return c, text


# --- run ------------------------------------------------------------------------------
def run(shp, image, out, field="Liana", rubric_field="liana cover", per_class=10, cuts=(2, 25, 50, 75),
        model=CS.MODEL, backend="auto", workers=3, dry_run=False, min_area=30.0, min_illum=None,
        seed=0, site=DEFAULT_SITE, log=print, max_nodata=0.03, classes=None, few_shot=0):
    os.makedirs(out, exist_ok=True)
    n_classes = len(cuts) + 1
    crowns, ref, st = load_crowns(shp, field, image, min_area=min_area, min_illum=min_illum,
                                  valid=set(range(n_classes)))
    log("crowns on the image: %d of %d (no value %d, small %d, shaded %d, off the image %d)"
        % (len(crowns), st["features"], st["no_value"], st["small"], st["shaded"], st["off_image"]))
    if classes is not None:
        crowns = [c for c in crowns if c["truth"] in set(classes)]
    sample = stratified(crowns, per_class, seed)
    log("sample: %d crowns, %s per class" % (len(sample), {k: sum(1 for c in sample if c["truth"] == k)
                                                           for k in range(n_classes)}))
    spec = ca.builtin(rubric_field)
    if spec is None or spec["kind"] != ca.KIND_NUMBER or spec.get("compute"):
        raise SystemExit("No built-in number field named '%s'." % rubric_field)
    fields = [ca.normalise_field(dict(spec, use=True))]
    read, geo = CF.Frames().read, CF.frame_for(image, ax={})
    crops, skipped = [], 0
    for i, c in enumerate(sample):
        tag = str(c["props"].get("Plot_tag") or c["props"].get("Tag") or i)
        tree = as_tree(c, tag, image, geo)
        jpg = picture(read, tree, max_nodata)
        if jpg is None:
            skipped += 1
            continue
        name = "%s__%s__c%d.jpg" % (field, ca._safe(tag, 30), c["truth"])
        with open(os.path.join(out, name), "wb") as fh:
            fh.write(jpg)
        tree.ref.key = len(crops)
        crops.append((c, tag, name, jpg, tree))
    if skipped:
        log("skipped %d crop(s) with more than %d%% no-data (mosaic edge)" % (skipped, round(max_nodata * 100)))
    _contact_sheet(out, crops)
    more = None
    if few_shot:
        all_on_image, _r, _s = load_crowns(shp, field, image, min_area=min_area, min_illum=min_illum,
                                           valid=set(range(n_classes)))
        grid, text, _used = few_shot_grid(read, image, geo, all_on_image, few_shot, cuts,
                                          exclude={crop[1] for crop in crops})
        with open(os.path.join(out, "few_shot_examples.jpg"), "wb") as fh:
            fh.write(grid)
        more = ("examples.jpg", grid, text)
        log("few-shot: %d example crowns per class, none from the test sample (few_shot_examples.jpg)" % few_shot)
    if dry_run:
        log("dry run: %d crops and contact_sheet.jpg in %s" % (len(crops), out))
        return None
    client = ca.make_backend(backend)
    rows = []

    def done(a):
        c, tag, name = crops[a.key][:3]
        pct = a.values.get(spec["id"])
        row = {"tag": tag, "species": c["props"].get("SpeciesNam", ""), "truth": c["truth"],
               "claude_pct": None if pct is None else round(pct, 1), "pred_class": to_class(pct, cuts),
               "status": a.status, "area_m2": c["props"].get("Area_m2"), "census_date": c["props"].get("Census_dat"),
               "crop": name}
        rows.append(row)
        log("[%d/%d] %s field %d -> Claude %s%% (class %s)" % (
            len(rows), len(crops), tag, row["truth"], row["claude_pct"], row["pred_class"]))

    rep = CS.run(read, [crop[4] for crop in crops], client, fields, model, place=site,
                 cache_dir=os.path.join(out, "cache"), parallel=max(1, int(workers)), done=done, more=more)
    for what, why in rep.failed:
        log("failed: %s: %s" % (what, why))
    if rep.problem:
        raise SystemExit(rep.problem)
    rows.sort(key=lambda r: (r["truth"], r["tag"]))
    with open(os.path.join(out, "validation.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["tag"])
        w.writeheader()
        w.writerows(rows)
    s = summarise(rows, list(cuts), n_classes)
    s.update({"field": field, "rubric_field": rubric_field, "model": model, "image": os.path.basename(image)})
    text = format_summary(s, field)
    with open(os.path.join(out, "summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(s, fh, indent=1)
    log(text)
    if s["n"] >= 30:
        _c, ctext = calibrate_dir(out, field, n_classes)
        log(ctext)
    return s


def _contact_sheet(out, crops, cols=8, side=200):
    try:
        import cv2
    except ImportError:
        return
    tiles = []
    for c, tag, _name, jpg, _tree in crops:
        im = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        im = cv2.resize(im, (side, side))
        cv2.rectangle(im, (0, 0), (side, 18), (0, 0, 0), -1)
        cv2.putText(im, "%s c%d" % (tag[:16], c["truth"]), (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (255, 255, 255), 1)
        tiles.append(im)
    if not tiles:
        return
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imwrite(os.path.join(out, "contact_sheet.jpg"), sheet)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Validate the crown annotator against a field crown map.")
    ap.add_argument("--shapefile", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--field", default="Liana", help="field-observed class column (integers)")
    ap.add_argument("--rubric-field", default="liana cover", help="built-in field Claude is asked for")
    ap.add_argument("--per-class", type=int, default=10)
    ap.add_argument("--cuts", default="2,25,50,75", help="upper %% bounds of classes 0..n-2")
    ap.add_argument("--min-area", type=float, default=30.0, help="m2 (Area_m2 column)")
    ap.add_argument("--min-illum", type=float, default=None, help="drop crowns with Illuminati below this")
    ap.add_argument("--model", default=CS.MODEL)
    ap.add_argument("--backend", choices=["auto", "api", "claude-cli"], default="auto")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--site", default=DEFAULT_SITE)
    ap.add_argument("--classes", default=None, help="only these field classes, e.g. 0,4 (the extremes)")
    ap.add_argument("--few-shot", type=int, default=0,
                    help="show Claude this many labelled example crowns per class (one grid image)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--calibrate-only", action="store_true",
                    help="only fit cut-points on the validation.csv already in --out")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.shapefile)),
                                "validation_%s_%s" % (a.field, os.path.splitext(os.path.basename(a.image))[0]))
    if a.calibrate_only:
        print(calibrate_dir(out, a.field, len(a.cuts.split(",")) + 1)[1])
        return
    run(a.shapefile, a.image, out, a.field, a.rubric_field, a.per_class,
        tuple(float(c) for c in a.cuts.split(",")), a.model, a.backend, a.workers, a.dry_run,
        a.min_area, a.min_illum, a.seed, a.site,
        classes=None if not a.classes else [int(c) for c in a.classes.split(",")], few_shot=a.few_shot)


if __name__ == "__main__":
    main()
