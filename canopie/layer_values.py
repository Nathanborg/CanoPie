"""
What is measured on the layers of an image (viewer_layers.py): the values under its polygons, and under the mouse.

A polygon is carried from the main image to the layer's OWN pixels, through the layer's Placement, and measured there by
the statistics of the CSV export (ProjectTab.process_polygon). Nothing is resampled: a layer gives the numbers the same
outline drawn on that file would give. (As bands on the main image's grid, a layer with larger pixels would have them
repeated, one with smaller pixels would lose most of them, and all of them would be blended.)

jobs() makes the work of an export: [group, layer's file, record] for each polygon and layer, as the export's own list
has them, so a layer goes through it like any other image. The record is a copy of the polygon's with its points in the
layer's frame, and under "_layer" what its rows are signed with (label_rows): they keep the File Name, the Object ID and
the centroid of the polygon on its image, and name the layer in columns of their own (COLUMNS).

A table with ONE row for each polygon, or for each pixel, of the image has the layers in further columns: the shapefile
(into_shapes), and the ML manager's export (Beside).

All layers in the list of an image are measured, shown or hidden. Not one that was only laid in the middle of the image
("loose"), and not one whose file is gone: what was left out is told in words.

A layer that is an image of the project too is read with its edits (.ax), as in its own rows. Any other file has none:
an .ax found by its name would be another image's (ProjectTab._read_as_layer).

No Qt here.
"""
import logging
import math
import os
import re
from collections import OrderedDict

import cv2
import numpy as np

from . import ax_geometry as G
from . import canopy_finder as CF
from . import view_alignment as VA
from . import viewer_layers as VL

__all__ = ["Beside", "COLUMNS", "beside", "carry", "count", "files", "into_shapes", "jobs", "label_rows", "pixel",
           "placed_by"]

#: the columns that tell what a row was measured on; blank in the rows of the image itself
COLUMNS = ("Layer", "Layer Folder", "Layer Placement")

#: an edge gets more corners on the layer where it bends this much there, in its pixels
BENT_PX = 0.1
#: ... and so many at most
MOST_CORNERS = 64
#: a part of a layer larger than this is not measured at once (lazy_analysis has the same limit)
MAX_BYTES = 1024 * 1024 * 1024

#: the most fields the table of a shapefile may have (its header's length is told in 16 bits), and those ArcGIS reads
MOST_FIELDS, ARCGIS_FIELDS = 2000, 255
#: the columns of a row that are statistics
_STAT = re.compile(r"Pixel Count|Mean|Median|Standard Deviation|Scene .+|counts_[01]|Counts|Q\d+(\.\d+)?")
#: what a record says of its place on the image, given anew for the layer
_PLACE = ("points", "display_points", "image_ref_size", "image_size", "pixmap_size", "coord_space", "lod")

_BY = {"own": "aligned to the image", "alignment": "viewer alignment", "georeference": "georeference", "dsm": "DSM",
       "gps": "GPS position (approximate)", "frame": "same frame"}


def placed_by(where, own=None):
    """How a layer came to its place, in the words of the column "Layer Placement"."""
    by = _BY.get(where.how, where.how)
    if own and own.get("by") == "hand":
        by = "placed by hand" if where.how == "own" else f"{by}, moved by hand"
    return by


# ════════════════════════════════════════════════════════════════════════
# From the image to the layer
# ════════════════════════════════════════════════════════════════════════
def carry(where, rings):
    """Outlines on the frame of the main image (a list of (N, 2)) as the pixels of the layer's file see them: a list of
    (M, 2), None for one that cannot be placed there."""
    if not rings:
        return []
    if where.outline is not None:                    # over a relief: each as one surface
        out = [where.outline(P) for P in rings]
        return [Q if Q is not None and np.isfinite(Q).all() else None for Q in out]
    # corners and the middles of the edges, of all of them in one go
    ends = np.cumsum([len(P) for P in rings])
    P = np.vstack(rings)
    after = np.arange(1, len(P) + 1)
    after[ends - 1] = np.r_[0, ends[:-1]]            # (the last corner of a ring goes to its first)
    both = np.asarray(where.to_layer(np.vstack((P, (P + P[after]) / 2.0))), np.float64)
    Q, mid = both[:len(P)], both[len(P):]
    off = np.hypot(*(mid - (Q + Q[after]) / 2.0).T)  # how far the edge bends (NaN: a middle without a place)
    out = []
    for a, b in zip(np.r_[0, ends[:-1]], ends):
        q, bend = Q[a:b], off[a:b]
        if not np.isfinite(q).all():
            out.append(None)
            continue
        if b - a >= 3 and np.nanmax(np.r_[0.0, bend]) > BENT_PX:
            q = _bent(where, P[a:b], q, bend)
        out.append(q)
    return out


def _bent(where, P, Q, bend):
    """`Q`, the corners of a ring on the layer, with more of them on the edges that are not straight there."""
    n = np.minimum(MOST_CORNERS, np.ceil(np.sqrt(np.nan_to_num(bend) / BENT_PX))).astype(int)
    along, at = [], []
    for i in np.flatnonzero(n > 1):                  # (cut in n, an edge bends n x n times less)
        t = np.arange(1, n[i])[:, None] / float(n[i])
        along.append(P[i] * (1.0 - t) + P[(i + 1) % len(P)] * t)
        at.append(np.full(len(t), i + 1))
    if not along:
        return Q
    more = np.asarray(where.to_layer(np.vstack(along)), np.float64)
    ok = np.isfinite(more).all(axis=1)
    return np.insert(Q, np.concatenate(at)[ok], more[ok], axis=0)


# ════════════════════════════════════════════════════════════════════════
# The work of an export
# ════════════════════════════════════════════════════════════════════════
class _Spot:
    """A layer over one image, to be measured (what ViewerLayers._find and .lay fill in)."""
    dsm = path = name = ax = layer_ax = own = chain = where = error = None
    is_frame = is_image = False

    def __init__(self, main, layer, number, folder):
        self.main, self.layer, self.folder = main, layer, folder
        self.number = number                         # in the image's list, 1 on top

    def go(self, work):
        """`work`(self), its trouble kept in words."""
        if self.error is None:
            try:
                work(self)
            except VL.LayerError as e:
                self.error = str(e)
            except Exception as e:
                logging.warning("[layers] %s over %s", self.layer["path"], self.main, exc_info=True)
                self.error = f"it could not be read ({e or e.__class__.__name__})"

    def place(self):
        where = VL.place(self.main, self.ax, self.path, chain=self.chain, dsm=self.dsm, own=self.own)
        if not where.sure:
            raise VL.LayerError("it has no place on the image yet: align it first")
        if where.to_layer is None or where.overlap() is None:
            raise VL.LayerError("it does not overlap the image")
        self.where = where


class _Shapes:
    """The polygons of one image, in the pixels of its frame."""

    def __init__(self, tab, fp, polygons, opts):
        ax, w, h = tab._align_raw_info(fp)
        self.fp = fp
        self.W, self.H = (int(v) for v in G.frame_plan(ax, w, h)[1])
        self.of = []                                 # (group, record, (N, 2), is it a set of points)
        shrink, mask = opts.get("shrink") or {}, (ax or {}).get("mask_polygon") or {}
        masks = set(mask.get("names") or [mask.get("name")]) if mask.get("enabled") else ()
        for group, record in polygons:
            points = record.get("points") if isinstance(record, dict) else None
            if not points or not record.get("name") or group in masks or record["name"] in masks:
                continue
            is_points = record.get("type", "polygon") == "point"
            if shrink.get("enabled") and not is_points:
                points = tab.shrink_or_swell_shapely_polygon(points, factor=float(shrink.get("factor", 0.07)),
                                                             swell=bool(shrink.get("swell", False)))
            if record["name"] == "FullFrame":        # (all of the image, whatever its points say)
                P = [(0, 0), (self.W, 0), (self.W, self.H), (0, self.H)]
            else:
                P = tab._points_to_export_frame(fp, points, record, (self.H, self.W))
            P = np.asarray(P, np.float64).reshape(-1, 2)
            if len(P) and np.isfinite(P).all():
                self.of.append((group, record, P, is_points))
        from .analysis_replay import _mask_polygon_records
        masks = []
        for points, ref in _mask_polygon_records(tab, ax or {}, fp, getattr(tab, "all_polygons", None)):
            k = [n / float((ref or {}).get(side) or n) for n, side in ((self.W, "w"), (self.H, "h"))]
            masks.append(np.asarray(points, np.float64).reshape(-1, 2) * k)
        self.masks = masks                           # what is left out of the image is left out of its layers


def _centroid(P):
    """Of an outline, as process_polygon has it."""
    if len(P) >= 3:
        try:
            from shapely.geometry import Polygon
            c = Polygon(P).centroid
            if math.isfinite(c.x) and math.isfinite(c.y):
                return [c.x, c.y]
        except Exception:
            pass
    return [float(v) for v in P.mean(axis=0)]


def _points(shapes, spot, P, frame):
    """(points on the layer, their numbers and their pixels on the image) for a set of points: a point is measured on
    the layer when it is on both, and keeps the number it has on the image."""
    p = np.floor(P)
    inside = ((p >= 0) & (p < (shapes.W, shapes.H))).all(axis=1)
    on = p[inside]
    if not len(on):
        return on, np.zeros(0, bool), on
    at = np.where(P[inside] == on, on + 0.5, P[inside])          # (whole numbers name a pixel: its middle)
    Q = frame(np.asarray(spot.where.to_layer(at), np.float64))
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(Q).all(axis=1) & (Q >= 0).all(axis=1)
    for m in shapes.masks:
        ring = np.float32(m).reshape(-1, 1, 2)
        ok &= np.array([cv2.pointPolygonTest(ring, (float(x), float(y)), False) < 0 for x, y in at], bool)
    return Q, ok, on


def _measure(shapes, spot):
    """The jobs of one layer over one image: ([[group, file, record], ...], polygons outside of it, too large ones)."""
    where, path, out, outside, large = spot.where, spot.path, [], 0, 0
    lax, lw, lh = spot.layer_ax, where.layer_w, where.layer_h
    W, H = (int(v) for v in G.frame_plan(lax, lw, lh)[1])
    n_bands = CF.file_band_count(path)
    # (a place counts from the edge of its pixel and is rounded down there: 99.9999999 is 100)
    frame = lambda Q: np.round(VA.raw_to_export(Q, lax, lw, lh), 6)
    # (its folder with "/": a CSV has each "\\" twice)
    of = {"main": shapes.fp, "name": spot.name, "folder": os.path.dirname(path).replace("\\", "/"),
          "placement": placed_by(where, spot.own), "number": spot.number}
    masks = [frame(Q).tolist() for Q in carry(where, shapes.masks) if Q is not None]
    if masks:
        of["masks"] = masks
    rings = iter(carry(where, [P for _g, _r, P, is_points in shapes.of if not is_points]))
    for group, record, P, is_points in shapes.of:
        if is_points:
            Q, ok, on = _points(shapes, spot, P, frame)
            ok &= (Q < (W, H)).all(axis=1)
            Q, sign = Q[ok], {"ids": np.flatnonzero(ok).tolist(), "centroids": on[ok].tolist()}
        else:
            Q = next(rings)
            Q = np.empty((0, 2)) if Q is None else frame(Q)
            sign = {"centroid": _centroid(P) if record["name"] != "FullFrame" else [(shapes.W - 1) / 2.0,
                                                                                   (shapes.H - 1) / 2.0]}
            if len(Q):
                a, b = np.maximum(Q.min(axis=0), 0), np.minimum(Q.max(axis=0), (W, H))
                if (b <= a).any():
                    Q = Q[:0]
                elif np.prod(b - a + 1) * n_bands * 4 > MAX_BYTES:
                    large += 1
                    continue
        if not len(Q):
            outside += 1
            continue
        new = {k: v for k, v in dict(record).items() if k not in _PLACE}
        new.update(points=Q.tolist(), image_ref_size={"w": W, "h": H}, coord_space="image", _layer=dict(of, **sign))
        out.append([group, path, new])
    return out, outside, large


def _layers_of(tab, mains):
    """[(image, its layers)] for those of these images that have any."""
    if not tab._has_layers():
        return []
    L = tab.viewer_layers()
    out = OrderedDict()
    for fp in mains:
        if VL.norm(fp) not in out:
            out[VL.norm(fp)] = (fp, VL.of_files(L.layers(fp)))          # (a composite is a picture of them)
    return [(fp, layers) for fp, layers in out.values() if layers]


def count(tab, mains=None):
    """How many layers the images of a tab have (`mains`: these ones; None: those with polygons)."""
    if mains is None:
        mains = [fp for by_fp in (getattr(tab, "all_polygons", None) or {}).values() if isinstance(by_fp, dict)
                 for fp in by_fp]
    return sum(len(layers) for _fp, layers in _layers_of(tab, mains))


def files(tab, mains):
    """The files of the layers of these images, those that are there."""
    found = OrderedDict()
    for fp, layers in _layers_of(tab, mains):
        for x in layers:
            path = VL.find_file(x, fp)
            if path is not None:
                found.setdefault(VL.norm(path), path)
    return list(found.values())


def _measured(tab, items, opts, dialog):
    """(interface) The layers over the images of `items`, each in its place, with the polygons on them:
    [(spot, (jobs, polygons outside of it, too large ones), None when spot.error tells why not)]; None when the dialog
    was canceled."""
    by_main = OrderedDict()
    for group, fp, record in items:
        by_main.setdefault(VL.norm(fp), (fp, []))[1].append((group, record))
    L, spots = tab.viewer_layers(), []
    for fp, layers in _layers_of(tab, [fp for fp, _p in by_main.values()]):
        spots += [_Spot(fp, x, i + 1, L._folder) for i, x in enumerate(layers)]
    if not spots:
        return []

    canceled = lambda: dialog is not None and dialog.wasCanceled()

    def find():
        for s in spots:
            if not canceled():
                s.go(L._find)
    if dialog is not None:
        dialog.setLabelText("Finding the added layers…")
    L.wait_for(find, dialog)
    shapes, drop = {}, set()
    for s in spots:
        if canceled():
            return None
        s.go(L.lay)
        if s.error is None:
            s.layer_ax = (tab._load_ax_mods(s.path) or {}) if s.is_image else {}
            if not s.is_image:
                drop.add(VL.norm(s.path))
            if VL.norm(s.main) not in shapes:
                shapes[VL.norm(s.main)] = _Shapes(tab, *by_main[VL.norm(s.main)], opts)
    tab._layer_files = frozenset(drop) | (tab.__dict__.get("_layer_files") or frozenset())
    there = list(OrderedDict((VL.norm(s.path), s.path) for s in spots if s.path is not None).values())
    names = dict(zip(map(VL.norm, there), VL.short_names(there + [s.main for s in spots])))
    done = {}

    def measure(s):
        s.name = names[VL.norm(s.path)]
        done[s] = _measure(shapes[VL.norm(s.main)], s)

    def place():
        for s in spots:
            if canceled():
                return
            s.go(_Spot.place)
            s.go(measure)
    if dialog is not None:
        dialog.setLabelText("Placing the polygons on the added layers…")
    L.wait_for(place, dialog)
    L.read_elsewhere(s.path for s in spots if s.path is not None and not s.is_image)
    return None if canceled() else [(s, done.get(s)) for s in spots]


def jobs(tab, items, opts=None, dialog=None):
    """(interface) What the added layers give an export: ([[group, layer's file, record], ...], a note in words).

    items   the (group, image, record) of the export
    opts    its options: polygons are shrunk or swollen on their image, before they are carried; "layers" False: nothing
    dialog  a QProgressDialog that is shown meanwhile; canceled, the result is None"""
    opts = opts or {}
    if not opts.get("layers", True) or not tab._has_layers():
        return [], ""
    got = _measured(tab, items, opts, dialog)
    if not got:
        return None if got is None else ([], "")
    by_file = OrderedDict()                          # (each file is opened once)
    for _s, done in got:
        for job in done[0] if done else ():
            by_file.setdefault(VL.norm(job[1]), []).append(job)
    return [job for some in by_file.values() for job in some], _note(len(by_file), got, " (see the column “Layer”)")


def _note(n, got, where=""):
    """What to say of the layers after an export ("" when there is nothing)."""
    spots, tell = [s for s, _d in got], dict(zip(("outside", "large"), (sum(d[i] for _s, d in got if d) for i in (1, 2))))
    said = [f"{n} added layer{'s' * (n != 1)} measured too{where}"] if n else []
    left = OrderedDict()                             # why -> the layers
    for s in spots:
        if s.error is not None:
            left.setdefault(s.error, []).append(f"{os.path.basename(s.layer['path'])} over {os.path.basename(s.main)}")
    for why, which in list(left.items())[:4]:
        more = f" and {len(which) - 2} more" if len(which) > 2 else ""
        said.append(f"NOT measured: {', '.join(which[:2])}{more}: {why}")
    if len(left) > 4:
        said.append(f"... and {sum(map(len, list(left.values())[4:]))} more layers were not measured")
    if tell["outside"]:
        said.append(f"{tell['outside']} time{'s' * (tell['outside'] != 1)} a polygon lies outside of a layer: "
                    "no values of it there")
    if tell["large"]:
        said.append(f"{tell['large']} polygon{'s' * (tell['large'] != 1)} too large to be measured on a layer at once")
    return "; ".join(said)


def into_shapes(lookup, rows, layer_jobs):
    """Add the statistics of layers to the records of a shapefile, which has one for each shape.

    lookup      {(group, image): the records of its shapes}, changed here
    rows        those of the layers (label_rows)
    layer_jobs  what they were made from (jobs)
    A record gets L1, the name of the first layer of its image, L1_R_Mean, the mean of that layer's red band, and so on.
    Returns what is to be said ("" for nothing)."""
    image = lambda row: VL.norm(os.path.join(row["Root Folder"], row["File Name"]))
    number = {}                                      # (image, layer's name) -> its place in the image's list
    for _g, _fp, record in layer_jobs:
        of = record["_layer"]
        number[(VL.norm(of["main"]), of["name"])] = of["number"]
    of_shape = {}                                    # (image, Object ID) -> its fields
    for row in sorted(rows, key=lambda r: number.get((image(r), r["Layer"]), 0)):
        n = number.get((image(row), row["Layer"]))
        fields = of_shape.setdefault((image(row), str(row["Object ID"])), OrderedDict())
        fields[f"L{n}"] = row["Layer"]
        for k, v in row.items():
            if _STAT.fullmatch(str(k)):
                fields[f"L{n}_{row.get('Channel')}_{k}"] = v
    have = {k for records in lookup.values() for r in records for k in r}
    more = {k for fields in of_shape.values() for k in fields}
    if len(have) + len(more) > MOST_FIELDS:
        return (f"the statistics of the added layers are not in the shapefile: {len(more)} more columns are too many "
                "for one (the CSV has them)")
    for (_group, fp), records in lookup.items():
        for r in records:
            r.update(of_shape.get((VL.norm(fp), str(r.get("Object ID"))), {}))
    if more and len(have) + len(more) > ARCGIS_FIELDS:
        return (f"with the added layers the shapefile has {len(have) + len(more)} columns: QGIS reads all of them, "
                f"ArcGIS only the first {ARCGIS_FIELDS}")
    return ""


def label_rows(rows, of):
    """The rows process_polygon made of a layer (`of`: the "_layer" of its record), signed as the polygon's own."""
    name, folder = os.path.basename(of["main"]), os.path.dirname(of["main"])
    ids, at = of.get("ids"), of.get("centroids")
    for row in rows:
        row["File Name"], row["Root Folder"] = name, folder
        row.update(zip(COLUMNS, (of["name"], of["folder"], of["placement"])))
        if ids is not None:                          # "<name>_point_<number among those on the layer>"
            base, _, i = str(row.get("Object ID")).rpartition("_point_")
            row["Object ID"] = f"{base}_point_{ids[int(i)]}"
            row["Centroid X"], row["Centroid Y"] = at[int(i)]
        else:
            row["Centroid X"], row["Centroid Y"] = of["centroid"]
    return rows


# ════════════════════════════════════════════════════════════════════════
# In a table with one row for each polygon, or each pixel, of the image
# ════════════════════════════════════════════════════════════════════════
class Beside:
    """The layers over the images of such a table (the ML manager's export). The first layer of each image, the one on
    top, gives its columns L1_<band>, the second L2_<band> ..., and L1_file names it.

    The value of a polygon is the mean of the layer's own pixels under it, as in the CSV; that of a pixel, or a point, is
    the layer's own pixel under its middle. Nothing is blended."""

    def __init__(self, got):
        self._at = {(VL.norm(s.main), s.number): s for s, done in got if done is not None}
        self._on = {(VL.norm(s.main), s.number, group): record for s, done in got if done is not None
                    for group, _path, record in done[0]}
        self.bands = OrderedDict((n, []) for n in sorted({n for _fp, n in self._at}))     # number -> its columns' bands

    def files(self):
        """[(number, file, its .ax)]: each file once."""
        return list(OrderedDict(((s.number, VL.norm(s.path)), (s.number, s.path, s.layer_ax))
                                for s in self._at.values()).values())

    def columns(self, name=str):
        """The heads of the columns: L1_file, those of its bands (`name`(L1_R) -> one or several), L2_file ..."""
        out = []
        for n, bands in self.bands.items():
            out.append(f"L{n}_file")
            for b in bands:
                more = name(f"L{n}_{b}")
                out += [more] if isinstance(more, str) else more
        return out

    def over(self, image):
        """[(number, its bands' names, the layer or None)] of an image, for its cells in the order of the columns."""
        return [(n, bands, self._at.get((VL.norm(image), n))) for n, bands in self.bands.items()]

    def polygon(self, image, number, group):
        """The record of a polygon as it lies on a layer, or None."""
        return self._on.get((VL.norm(image), number, group))

    @staticmethod
    def pixels(spot, ys, xs):
        """(rows, columns, which are on the layer) of the pixels of a layer, as the export has it, under the middle of
        these pixels of the image's."""
        where = spot.where
        Q = np.asarray(where.to_layer(np.column_stack((xs, ys)) + 0.5), np.float64)
        Q = np.round(VA.raw_to_export(Q, spot.layer_ax, where.layer_w, where.layer_h), 6)
        W, H = G.frame_plan(spot.layer_ax, where.layer_w, where.layer_h)[1]
        with np.errstate(invalid="ignore"):
            on = np.isfinite(Q).all(axis=1) & (Q >= 0).all(axis=1) & (Q < (W, H)).all(axis=1)
        p = np.floor(np.where(on[:, None], Q, 0)).astype(np.int64)
        return p[:, 1], p[:, 0], on


def beside(tab, items, dialog=None):
    """(interface) (Beside or None, a note in words) of the images of `items`, as jobs() has them; None: canceled."""
    got = _measured(tab, items, {}, dialog) if tab._has_layers() else []
    if got is None:
        return None
    n = len({VL.norm(s.path) for s, done in got if done is not None})
    return (Beside(got) if n else None), _note(n, got, " (the columns L1_…, L2_…)") if got else ""


# ════════════════════════════════════════════════════════════════════════
# Under the mouse
# ════════════════════════════════════════════════════════════════════════
def pixel(tab, path, ax, where, x, y, some=(), most=16):
    """(thread) What the file of a layer holds under a place (x, y) of the image's frame: (band names, values, NaN for no
    data), read as an export reads it, `ax` being its edits; None where it is not. Of a file with more than `most` bands,
    `some` of them."""
    from .band_layout import file_band_names
    from .nodata import band_mask, rules_from_values
    q = np.asarray(where.to_layer(np.array([[x, y]], np.float64)), np.float64)
    if not np.isfinite(q).all():
        return None
    W, H = G.frame_plan(ax, where.layer_w, where.layer_h)[1]
    c, r = np.floor(np.round(VA.raw_to_export(q, ax, where.layer_w, where.layer_h)[0], 6))
    if not (0 <= c < W and 0 <= r < H):
        return None
    c, r, n = int(c), int(r), CF.file_band_count(path)
    if ax:                                           # (its edits: the picture the export makes with them)
        img, info = tab._get_export_image(path)
        if img is None:
            raise VL.LayerError((info or {}).get("error") or "it could not be read")
        lay, plain = (info or {}).get("layout"), (info or {}).get("nodata") != "rules"
        v = np.ravel(img[r, c]) if isinstance(img, np.ndarray) else \
            [np.asarray(b)[0, 0] for b in img.read_window(c, r, c + 1, r + 1)]
        bands = range(len(v))
        names = lay.names() if lay is not None and len(lay) == len(v) else file_band_names(len(v))
    else:
        plain, bands = False, list(range(n)) if n <= most else [b for b in some if b < n]
        names, rd = [file_band_names(n)[b] for b in bands], CF._reader(path)
        v = np.ravel(CF._decode(path)[r, c])[bands] if rd is None else \
            np.ravel(rd.read_window(c, r, c + 1, r + 1, bands=bands))
    v = np.asarray(v, np.float64)
    rules = None if plain else rules_from_values(tab.effective_nodata_values(path, ax))
    if rules:
        for i, b in enumerate(bands):
            if band_mask(np.float32([[v[i]]]), b, rules)[0, 0]:
                v[i] = np.nan
    if len(v) > most:
        keep = [b for b in some if b < len(v)] or range(3)
        names, v = [names[b] for b in keep], v[keep]
    return list(names), v.tolist()
