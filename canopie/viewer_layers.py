"""
View layers: other images laid over the image of a viewer, each in its place.

The image a viewer was opened on stays its MAIN image: polygons and the .ax edits
are its own. A layer is another file -- a GeoTIFF, a stack, a JPEG, a PNG -- placed
here in the main image's own frame (its pixels after the .ax crop / rotation /
resize, which is what the viewer shows), so whatever is drawn on the main image
lies on the same ground in every layer. What the polygons and the mouse read of a
layer is read from its own pixels, through the same Placement (layer_values.py).

Two images are related by, the first there is:
  * the layer's own alignment, made on this image (layer_align.py);
  * the viewer alignment that holds both (view_alignment.py): like the first, it
    exists to correct what the georeferences get wrong;
  * their georeferences, through pyproj when the CRS differs;
  * a raw drone frame, on either side, is a camera over a DSM: the same geometry
    and the same alignment on the mosaic as Find canopy's "Overlay frame"
    (dsm_geometry.py). Without a DSM it is a flat footprint at its GPS position
    ("gps": approximate);
  * when one of the two has no place in the world, the frame itself: pixel on
    pixel for two images of the same size, stretched for two of the same shape
    ("frame"). Of any other shape the layer is laid in the middle, to be aligned
    from there ("loose": it is seen, and nothing is measured on it).

A layer is drawn from its FILE: edits made to it in the Image Editor are not
applied. It is read by window -- the part over the main image, or the part on
screen, from an overview or every n-th pixel -- so a mosaic of any size costs
MAX_PIXELS at most. What was read is kept as values (Sampled): another stretch is
another picture of them, without the file.

A composite is a layer without a file of its own: its red, green and blue are
bands of the image and of the files over it (one file a band is how satellite
images come). The three are read as layers are, and laid on the pixels of the
finest of them (composite); from there on it is drawn like any other. It is a
picture: what is measured are the files.

The list is kept in <project>/viewer_layers.json (LayerStore), beside the
project's other per-feature files. Not in global.ax: that file is also read as
the .ax of an image that has none.

No Qt here: the items, the threads and the window are in viewer_layers_dialog.py.
"""
import copy
import dataclasses
import functools
import json
import logging
import math
import os
import re
import threading
import uuid
from dataclasses import dataclass

import cv2
import numpy as np

from . import ax_geometry as G
from . import canopy_finder as CF
from . import view_alignment as VA
from .stretch_stats import channel_bounds, data_range, valid_mask

__all__ = ["FILE_NAME", "LayerError", "LayerStore", "Picture", "Placement", "Sampled", "colour", "composite", "find_file",
           "in_a_line", "layer_key", "limits_of", "moved", "natural", "new_composite", "new_layer", "norm", "of_files",
           "onto", "place", "projection", "read", "read_frame", "same_bands", "same_rgb", "sample", "short_names",
           "shown_bands", "tell_apart"]

#: in the project folder
FILE_NAME = "viewer_layers.json"

#: pixels of the picture of a whole layer (4 bytes each): 12 MB, ~1,730 x 1,730. (Zoomed in, the part on screen is
#: read again, as fine as the screen: viewer_layers_dialog.ViewerLayers._sharpen.)
MAX_PIXELS = 3_000_000
#: ... of a frame laid on the DSM, whose part on screen is not read finer
FRAME_PIXELS = 6_000_000
#: ... and its longest side (cv2.remap takes less than 32,767)
MAX_SIDE = 8192
#: a file that cannot be read by window is decoded whole, up to this size
MAX_WHOLE_BYTES = 512 * 1024 * 1024
#: decoded bytes held at once while a file is read by window
STRIP_BYTES = 96 * 1024 * 1024
#: a coarser overview is taken rather than decode more than this
MAX_DECODE_BYTES = 1536 * 1024 * 1024
#: opacity of a layer just added: the main image shows through
NEW_OPACITY = 0.7
#: the file's own pixels are shown where a straight (affine) placement of them is
#: this close to the exact one, in pixels of the picture; resampled otherwise
STRAIGHT_PX = 0.1
#: ... and then: picture pixels between two exactly computed positions
_NODE = 32
#: what the id of a composite begins with
_RGB = "rgb:"
#: a file of so many bands is kept with all of them: other bands are then shown without reading it
KEEP_BANDS = 4
#: two frames whose sides differ by less than this (a share) have the same shape
SAME_SHAPE = 0.005
NO_DATA = "it has no data over this image"


class LayerError(ValueError):
    """Why a layer is not drawn, in words for the user."""


# ════════════════════════════════════════════════════════════════════════
# The list
# ════════════════════════════════════════════════════════════════════════
def norm(fp):
    return os.path.normcase(os.path.abspath(str(fp)))


def layer_key(layer):
    """What tells one layer of an image from another: its file; a composite has an id."""
    return layer["id"] if "rgb" in layer else norm(layer["path"])


def of_files(layers):
    """The layers that are files, without the composites made of them."""
    return [x for x in layers if "rgb" not in x]


def _rel(path, main_fp):
    """`path` from the main image's folder, or None (another drive)."""
    try:
        return os.path.relpath(os.path.abspath(path), os.path.dirname(os.path.abspath(main_fp)))
    except ValueError:
        return None


def new_layer(path, main_fp, visible=True, opacity=NEW_OPACITY):
    path = os.path.abspath(str(path))
    return {"path": path, "rel": _rel(path, main_fp), "visible": bool(visible), "opacity": float(opacity)}


def new_composite(rgb, main_fp):
    """A layer whose red, green and blue are bands of the image and of files over it: rgb = [(name, path, band), ...],
    counted from 0. "id" tells it from the others."""
    return {"id": _RGB + uuid.uuid4().hex[:10], "rgb": [colour(*c, main_fp) for c in rgb], "visible": False, "opacity": 1.0}


def colour(name, path, band, main_fp):
    """One of the three bands of a composite, as the list keeps it."""
    return {"path": os.path.abspath(str(path)), "rel": _rel(path, main_fp), "band": int(band), "name": str(name)}


def same_rgb(a, b):
    """Do two layers show the same three bands?"""
    of = lambda x: [(norm(p["path"]), p["band"]) for p in x.get("rgb") or ()]
    return bool(of(a)) and of(a) == of(b)


def moved(layer, to):
    """The layer with its files at another place, to(path)."""
    if "rgb" in layer:
        return dict(layer, rgb=[dict(p, path=to(p["path"])) for p in layer["rgb"]])
    return dict(layer, path=to(layer["path"]))


def _stem(path):
    return os.path.splitext(os.path.basename(str(path)))[0]


#: a word of a name: what stands between separators; "red edge" is one, a band other than the red
_WORD = re.compile(r"red[\s_.\-]*edge|[^\s_.\-]+", re.IGNORECASE)


def _words(text):
    """The words of a name, in small letters."""
    return [re.sub(r"[\s_.\-]", "", w).lower() for w in _WORD.findall(text)]


def tell_apart(paths):
    """What each of some files is called where there is little room: the words that only its name has among those built
    alike ("B04" of T20MRB_20261227T142719_B04_10m among the bands of that day), else all of its name. Of words that
    change together, as a product and the time it was made, the first are enough, with the last (that is the band)."""
    split, out = [_WORD.findall(_stem(p)) for p in paths], []
    for path, mine in zip(paths, split):
        # (as many words, and one of them the same at its place)
        alike = [w for w in split if len(w) == len(mine) and any(a.lower() == b.lower() for a, b in zip(w, mine))]
        # for each word: which of these files have the same one there (all of them: 0, 0, 0 ...)
        ways = [tuple(map(c.index, c)) for c in zip(*([w.lower() for w in o] for o in alike))]
        last = max((i for i, way in enumerate(ways) if any(way)), default=None)
        own = [w for i, (w, way) in enumerate(zip(mine, ways)) if any(way) and (
            i == last and not w.isdigit() or set(ways[ways.index(way):i + 1]) == {way})]
        out.append("_".join(own) or _stem(path))
    return out if len({n.lower() for n in out}) == len(set(map(norm, paths))) else short_names(paths)


def in_a_line(names):
    """The names of the bands of a composite; what all of them begin with is said once ("20261220_B04, B03, B02")."""
    same = re.match("(.*[_ ])?", os.path.commonprefix(names))[0]
    if same.endswith("_") and any(n[len(same):][:1].isdigit() for n in names):                 # (half of a date)
        same = ""
    return same + ", ".join(n[len(same):] for n in names)


def _telling(files):
    """For each file the words of its name, and those that tell which one it is: most of the files that share a word with
    it do not have them (its "B04", and neither the day they all are of nor "10m")."""
    words = [set(_words(_stem(f))) for f in files]
    near = [[o for o in words if o != w and o & w] for w in words]
    return [(w, {x for x in w if 2 * sum(x in o for o in ns) <= len(ns)} if ns else set()) for w, ns in zip(words, near)]


def same_bands(rgb, here, there):
    """The bands of a composite (its "rgb") among the files of another image, as new_composite() takes them; None when
    they are not all there. `here`, `there`: the files of the two images, the image itself first. A file is known by
    the words that tell it from the others here: the B04 of one date is the B04 of the next."""
    files = list({norm(f): f for f in here + [p["path"] for p in rgb]}.values())     # (a band may be off the list by now)
    mine, theirs, out = dict(zip(map(norm, files), zip(_telling(files), tell_apart(files)))), _telling(there), []
    for p in rgb:
        (words, own), name = mine[norm(p["path"])]
        has = [i for i, (w, _own) in enumerate(theirs) if (own or words) <= w]
        found = [i for i in has if not any(theirs[o][0] < theirs[i][0] for o in has)]              # (green, not green i)
        if not found and not own and norm(p["path"]) == norm(here[0]):
            found = [0]                              # (the image itself, whose name is its own)
        elif not all(theirs[i][1] <= words for i in found):
            return None                              # (there is a green i, and no green)
        if len(found) != 1:
            return None
        i = found[0]
        told = p["name"] if set(_words(name)) <= theirs[i][0] else p["name"].replace(name, tell_apart(there)[i], 1)
        out.append((told, there[i], p["band"]))
    return out


#: natural colours: what the red, the green and the blue band are called, where a name has one of the words before them
_NATURAL = ((("refl",), ("b01", "b04", "b03")), (("nadir",), ("band1", "band4", "band3")),            # MODIS
            (("lt04", "lt05", "le07"), ("b3", "b2", "b1")),                                           # Landsat 4-7
            ((), ("red", "green", "blue")), ((), ("b04", "b03", "b02")), ((), ("b4", "b3", "b2")))


def natural(bands):
    """Three of these bands, [(name, path, band), ...], for a first composite: natural colours when their names tell
    which they are, else the first three. Of two that have the word, the one with less beside it: green, not green i."""
    words = [set(_words(name) + _words(_stem(path))) for name, path, _b in bands]
    for of, names in _NATURAL:
        at = [min((i for i, w in enumerate(words) if n in w and (not of or w & set(of))), key=lambda i: len(words[i]),
                  default=None) for n in names]
        if None not in at:
            return [bands[i] for i in at]
    return [bands[min(i, len(bands) - 1)] for i in range(3)]


def short_names(paths):
    """What each file is called in a list: its name, with as many of its folders as tell it from the others that
    have the same one (every flight has its odm_orthophoto.tif)."""
    parts = [os.path.normpath(str(p)).split(os.sep) for p in paths]
    alike = {}                                       # file name -> the files that have it
    for mine, p in zip(parts, paths):
        alike.setdefault(mine[-1].lower(), {})[norm(p)] = [s.lower() for s in mine]
    out = []
    for mine, p in zip(parts, paths):
        n, low = 1, [s.lower() for s in mine]
        others = [o for q, o in alike[low[-1]].items() if q != norm(p)]
        while n < len(mine) and any(o[-n:] == low[-n:] for o in others):
            n += 1
        out.append("/".join(x.rstrip(":") for x in mine[-n:]))
    return out


def find_file(layer, main_fp):
    """The layer's file, or None: where it was, else at the same place from the
    main image (the images were moved together), else beside the main image."""
    folder = os.path.dirname(os.path.abspath(main_fp))
    tries = [layer["path"]]
    if layer.get("rel"):
        tries.append(os.path.normpath(os.path.join(folder, layer["rel"])))
    tries.append(os.path.join(folder, os.path.basename(layer["path"])))
    return next((p for p in tries if os.path.isfile(p)), None)


def _finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _bands_of(v):
    """The file bands a layer is shown with, [red, green, blue] or [grey]; None for something else."""
    if isinstance(v, (list, tuple)) and len(v) in (1, 3) and all(type(b) is int and b >= 0 for b in v):
        return list(v)
    return None


def _stretch_of(v):
    """A stretch as it is stored, or None for something else:
    {"mode": "absolute", "lo": [...], "hi": [...]} (one value for all bands, or one each),
    {"mode": "percentile", "low", "high"} or {"mode": "stddev", "k"}, these two with "together": True for one
    range of all bands."""
    v = v if isinstance(v, dict) else {}
    mode, both = v.get("mode"), {"together": True} if v.get("together") else {}
    if mode == "absolute":
        lo, hi = v.get("lo"), v.get("hi")
        if isinstance(lo, list) and isinstance(hi, list) and len(lo) == len(hi) in (1, 3) and all(map(_finite, lo + hi)):
            return {"mode": mode, "lo": [float(x) for x in lo], "hi": [float(x) for x in hi]}
    elif mode == "percentile" and _finite(v.get("low")) and _finite(v.get("high")) and 0 <= v["low"] < v["high"] <= 100:
        return dict({"mode": mode, "low": float(v["low"]), "high": float(v["high"])}, **both)
    elif mode == "stddev" and _finite(v.get("k")) and v["k"] > 0:
        return dict({"mode": mode, "k": float(v["k"])}, **both)
    return None


def _align_of(v):
    """A layer's own alignment -- a warp of view_alignment.py, pixels of the main image's file -> pixels of the
    layer's, with what is said of it -- or None for something else."""
    try:
        M = np.asarray(v["M"], np.float64)
        if M.shape != (2, 3) or not np.isfinite(M).all() or not abs(np.linalg.det(M[:, :2])) > 0:
            return None
        if v.get("local"):
            VA.warp_forward(v, [(0.0, 0.0)])
        out = {k: x for k, x in v.items() if k not in ("points", "sizes")}
        points, sizes = v.get("points"), v.get("sizes")
        if isinstance(points, list) and all(isinstance(p, list) and len(p) == 4 and all(map(_finite, p)) for p in points):
            out["points"] = points
        if isinstance(sizes, list) and len(sizes) == 4 and all(_finite(x) and x > 0 for x in sizes):
            out["sizes"] = sizes
        return out
    except (TypeError, ValueError, KeyError, IndexError):
        return None


def look_key(bands):
    """Under what the stretch of these bands is stored: each set of bands keeps the one it was left with."""
    return ",".join(str(int(b)) for b in bands or ()) or "auto"


def _file_of(v):
    """{"path", "rel"} of a file as read from the list, or None for something else."""
    if not isinstance(v, dict) or not isinstance(v.get("path"), str) or not v["path"]:
        return None
    rel = v.get("rel")
    return {"path": v["path"], "rel": rel if isinstance(rel, str) and rel else None}


def _rgb_of(v):
    """The bands of a composite: {"path", "rel", "band", "name"} of its red, green and blue, with the "align" of a file
    that was taken off the list; None for something else."""
    out = []
    for p in v if isinstance(v, list) and len(v) == 3 else ():
        file = _file_of(p)
        if file is None or type(p.get("band")) is not int or p["band"] < 0:
            return None
        name, align = p.get("name"), _align_of(p.get("align"))
        out.append(dict(file, band=p["band"], name=name if isinstance(name, str) and name else _stem(p["path"]),
                        **({"align": align} if align else {})))
    return out or None


def _clean(layer):
    """A layer as read from a file, or None for something else."""
    made = isinstance(layer, dict) and isinstance(layer.get("id"), str) and layer["id"].startswith(_RGB)
    rgb = _rgb_of(layer.get("rgb")) if made else None
    file = {"id": layer["id"], "rgb": rgb} if rgb else _file_of(layer)
    if file is None:
        return None
    try:
        opacity = min(1.0, max(0.0, float(layer.get("opacity", NEW_OPACITY))))
    except (TypeError, ValueError):
        opacity = NEW_OPACITY
    out = dict(file, visible=bool(layer.get("visible", True)), opacity=opacity)
    bands, align = _bands_of(layer.get("bands")), _align_of(layer.get("align"))
    stretch = layer.get("stretch")
    stretch = {str(k): s for k, s in ((k, _stretch_of(v)) for k, v in stretch.items()) if s} \
        if isinstance(stretch, dict) else None
    out.update({k: v for k, v in (("bands", bands), ("stretch", stretch), ("align", align)) if v})
    return out


class LayerStore:
    """The layers of every image: {main image: [layer, ...]}, the first of a
    list on top. A layer is {"path", "rel", "visible", "opacity"} and, when they
    were chosen for it here: "bands" (_bands_of), "stretch" ({look_key(bands):
    _stretch_of}) and "align" (_align_of). A composite has "id" and "rgb"
    (new_composite) in the place of a file; "bands" is then one of its three."""

    def __init__(self, data=None):
        self._lists = {}                       # normalized main path -> (main path, [layer, ...])
        images = data.get("images") if isinstance(data, dict) else None
        for fp, layers in (images.items() if isinstance(images, dict) else ()):
            seen, kept = set(), []
            for layer in map(_clean, layers if isinstance(layers, list) else ()):
                if layer is not None and layer_key(layer) not in seen:
                    seen.add(layer_key(layer))
                    kept.append(layer)
            if kept:
                self._lists[norm(fp)] = (fp, kept)

    def to_json(self):
        return {"version": 1, "images": {fp: layers for fp, layers in self._lists.values() if layers}}

    @classmethod
    def load(cls, path):
        """The list in a file: empty when there is none. A file that is not a
        list is set aside (<name>.damaged), never written over."""
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError("not a list of layers")
            return cls(data)
        except FileNotFoundError:
            return cls()
        except ValueError as e:
            logging.warning("[layers] %s could not be read (%s): set aside", path, e)
            try:
                os.replace(path, path + ".damaged")
            except OSError:
                logging.warning("[layers] %s was not set aside", path, exc_info=True)
            return cls()

    def __bool__(self):
        return any(layers for _fp, layers in self._lists.values())

    def images(self):
        """The images that have layers."""
        return [fp for fp, _layers in self._lists.values()]

    def layers(self, fp):
        """The layers of an image (the list itself; [] when it has none)."""
        hit = self._lists.get(norm(fp))
        return hit[1] if hit else []

    def put(self, fp, layers):
        if layers:
            self._lists[norm(fp)] = (str(fp), list(layers))
        else:
            self._lists.pop(norm(fp), None)

    def take(self, other):
        """Hold what `other` holds. A layer that is in both stays the object it is: a window may be open on it."""
        for at, (_fp, layers) in other._lists.items():
            mine = {layer_key(x): x for x in self._lists.get(at, ("", ()))[1]}
            for i, x in enumerate(layers):
                was = mine.get(layer_key(x), x)
                if was is not x:
                    was.clear()
                    was.update(x)
                    layers[i] = was
        self._lists = other._lists

    def adopt(self, fp, only_one=lambda: True):
        """Give `fp`, which has no layers, those stored for the same file name at
        a place that is gone: the project's images were moved (Change Folders
        Path). The old place, or None when there is no such list or more than
        one. `only_one()`: the project has a single image of that name;
        otherwise the folder must have the same name too."""
        if norm(fp) in self._lists:
            return None
        parts = lambda p: [x.lower() for x in os.path.normpath(p).split(os.sep)]
        mine = parts(fp)
        hits = [(key, old) for key, (old, _l) in self._lists.items()
                if parts(old)[-1] == mine[-1] and not os.path.exists(old)]
        if hits and not only_one():
            hits = [(key, old) for key, old in hits if parts(old)[-2:] == mine[-2:]]
        if len(hits) != 1:
            return None
        old, layers = self._lists.pop(hits[0][0])
        # (a colour of a composite that is the image itself: at its new place, too)
        self._lists[norm(fp)] = (str(fp), [moved(x, lambda p: str(fp) if norm(p) == norm(old) else p) for x in layers])
        return old


# ════════════════════════════════════════════════════════════════════════
# Where a layer lies on the main image
# ════════════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class Placement:
    """How the pixels of a layer's file lie on the main image's frame (its
    pixels after the .ax: W x H). Continuous pixel-edge coordinates."""
    W: int
    H: int
    layer_w: int
    layer_h: int
    to_layer: object              # callable((N, 2) frame px) -> layer px
    to_main: object               # callable((N, 2) layer px) -> frame px
    how: str                      # "own" | "alignment" | "georeference" | "dsm" | "gps" | "frame" | "loose" | "itself"
    note: str = ""
    px_m: object = None           # callable(x, y) -> metres of one layer pixel there
    #: over a relief: callable((N, 2) frame px, an outline) -> layer px, or None. A crown is carried as one surface at
    #: its own height; corner by corner it would come out jagged (the DSM drops between two crowns, dsm_prior)
    outline: object = None
    #: the file's georeference when it lies by that: two such files lie on one another without the main image (onto)
    world: object = None

    @property
    def sure(self):
        """Does it lie where it belongs? Not when it was only laid in the middle."""
        return self.how != "loose"

    def overlap(self):
        """(x0, y0, x1, y1): the part of the frame the layer can cover, or None."""
        if "_box" not in self.__dict__:                       # (asked for every part that is drawn)
            self.__dict__["_box"] = self._overlap()
        return self.__dict__["_box"]

    def _overlap(self):
        W, H = float(self.W), float(self.H)
        boxes = []
        # the frame's own points that fall in the layer: right for a layer of any
        # size, also where the corners of a continent-wide one do not project
        gx, gy = np.meshgrid(np.linspace(0, W, 33), np.linspace(0, H, 33))
        P = np.column_stack((gx.ravel(), gy.ravel()))
        q = self.to_layer(P)
        with np.errstate(invalid="ignore"):
            inside = (np.isfinite(q).all(axis=1) & (q[:, 0] >= 0) & (q[:, 1] >= 0)
                      & (q[:, 0] <= self.layer_w) & (q[:, 1] <= self.layer_h))
        if inside.any():
            mx, my = W / 32.0, H / 32.0               # it goes on up to one step further
            a, b = P[inside].min(axis=0), P[inside].max(axis=0)
            boxes.append((a[0] - mx, a[1] - my, b[0] + mx, b[1] + my))
        # the layer's outline on the frame: right for one smaller than those steps
        t = np.linspace(0.0, 1.0, 17)
        w, h = self.layer_w, self.layer_h
        edge = np.vstack((np.column_stack((t * w, 0 * t)), np.column_stack((t * w, 0 * t + h)),
                          np.column_stack((0 * t, t * h)), np.column_stack((0 * t + w, t * h))))
        r = self.to_main(edge)
        if np.isfinite(r).all():
            boxes.append((*r.min(axis=0), *r.max(axis=0)))
        boxes = [(max(0.0, x0), max(0.0, y0), min(W, x1), min(H, y1)) for x0, y0, x1, y1 in boxes]
        boxes = [b for b in boxes if b[2] - b[0] > 1e-6 and b[3] - b[1] > 1e-6]
        if not boxes:
            return None
        return (min(b[0] for b in boxes), min(b[1] for b in boxes),
                max(b[2] for b in boxes), max(b[3] for b in boxes))

    def scale(self, x, y):
        """Layer pixels per frame pixel around a frame point (the larger of the
        two directions), or None where the layer cannot be placed. The middle of
        five places: over a relief one of them may be on the edge of a crown."""
        d = max(1.0, 0.005 * max(self.W, self.H))
        ks = []
        for u, v in ((x, y), (x - 4 * d, y), (x + 4 * d, y), (x, y - 4 * d), (x, y + 4 * d)):
            q = self.to_layer([(u - d, v), (u + d, v), (u, v - d), (u, v + d)])
            ks.append(max(float(np.hypot(*(q[1] - q[0]))), float(np.hypot(*(q[3] - q[2])))) / (2.0 * d))
        ks = [k for k in ks if np.isfinite(k) and k > 0]
        return float(np.median(ks)) if ks else None


def only_pixels(g):
    """Is the georeference of a file none at all: a unit a pixel, counted from the corner, in no coordinate system?
    GDAL and rasterio write that into a stack made of images without one."""
    g = getattr(g, "base", None) or g
    t = g.transform
    return bool(t) and g.crs is None and abs(t[1]) == abs(t[5]) == 1 \
        and not (t[0] or t[2] or t[4]) and abs(t[3]) in (0, g.raw_h)


def georef(fp):
    """(where a file says it is in the world, or None; whether it could be read)."""
    g, known = CF.georef_known(fp)
    return (None if g is not None and only_pixels(g) else g), known


def projection(fp):
    """What is said of the coordinate system of an image: "WGS 84 / UTM zone 17N (EPSG:32617)", or "none"."""
    from .shapefile_io import crs_name
    g, known = georef(fp)
    if g is None:
        return "none" if known else "the file could not be read"
    return crs_name(g.crs) or "not named in the file"


@functools.lru_cache(maxsize=64)
def _related_to(a, b, lon, lat):
    """How well, in metres, PROJ relates two coordinate systems at a place: 0.0 with the same datum, for a map
    projection is exact (PROJ 9.8 says of WGS 84 and its UTM zones that it does not know). None: not known."""
    from pyproj import CRS
    from pyproj.aoi import AreaOfInterest
    from pyproj.transformer import TransformerGroup
    one, two = (CRS.from_user_input(c).geodetic_crs for c in (a, b))
    if one is not None and two is not None and (one.equals(two, ignore_axis_order=True) or one.datum == two.datum):
        return 0.0
    at = AreaOfInterest(lon - 0.05, lat - 0.05, lon + 0.05, lat + 0.05)
    ways = TransformerGroup(a, b, always_xy=True, area_of_interest=at).transformers
    return ways[0].accuracy if ways and ways[0].accuracy >= 0 else None


def _named_crs(g):
    """(georeference, note): degrees are taken as WGS 84 when the file does not say what they are."""
    if g.crs is not None:
        return g, ""
    note = "its coordinate system is not named in the file"
    if CF._is_geographic(g):
        return dataclasses.replace(g, epsg=4326), note + ", taken as WGS 84"
    return g, note + ", taken as the main image's"


def _raw_frame(fp):
    """A raw drone frame as a flat footprint, from the GPS and the height in its
    EXIF. Raises LayerError for any other image without a georeference. (Its
    ground size is never measured here: that reads the frames around it.)"""
    g = CF.frame_for(fp, measure=False)
    if g is None:
        raise LayerError("the file could not be read")
    if g.located and not only_pixels(g):
        return g
    from . import canopy_finder_meta as META
    if (META.get_meta(fp) or {}).get("lat") is not None:
        raise LayerError("no georeference: a raw frame that does not tell its height above the ground. Choose a DSM in "
                         "\"Find canopy in other images\" to have it laid on it")
    raise LayerError("no georeference")


def _aligned(cfg, frame_fp, mosaic_fp):
    """(cfg, note): the GPS error of a raw frame taken out by registering it on a
    mosaic, as Find canopy does (measured once a session)."""
    from . import dsm_geometry as DG
    cfg, note = DG.frame_shift_cfg(cfg, frame_fp, mosaic_fp) if mosaic_fp else (cfg, "")
    if not note.startswith("frame aligned"):
        note = "; ".join(x for x in (note, "place approximate: its GPS position") if x)
    return cfg, note


def _over_relief(g_main, g_layer, main_fp, layer_fp, dsm):
    """(to_layer, to_main, outline, note) when one of the two is a raw frame: what each pixel of the main image
    shows of the DSM, and where that is in the layer."""
    from . import dsm_geometry as DG
    try:
        surface = DG.open_dsm(dsm["dsm"], dsm.get("dsm_surface_offset") or 0.0)
        mosaic = dsm.get("ortho") if os.path.isfile(dsm.get("ortho") or "") else None
        if g_main.kind == "geotiff":               # (as the frame is drawn over it: sample_frame)
            mosaic = main_fp
        elif mosaic is None and g_layer.kind == "geotiff" and DG.raster_role(layer_fp)[0] == "image":
            mosaic = layer_fp
        cfg, notes = dict(dsm), [f"on the DSM {os.path.basename(dsm['dsm'])}"]
        for g, fp in ((g_main, main_fp), (g_layer, layer_fp)):
            if g.kind == "exif":
                cfg, note = _aligned(cfg, fp, mosaic)
                notes.append(note)
                cam, why = DG.camera_for(g, surface, cfg)
                if cam is None:
                    raise LayerError(why)
    except LayerError:
        raise
    except Exception as e:
        logging.info("[layers] %s over %s on the DSM", layer_fp, main_fp, exc_info=True)
        raise LayerError(f"the DSM could not be used ({e})") from e

    def through(a, b):
        def f(p):
            lat, lon, z, ok, _note = DG.px_to_ground(a, p, surface, cfg)
            q, ok2, _note = DG.ground_to_px(b, lat, lon, z, surface, cfg)
            q = np.array(q, np.float64)
            q[~(np.asarray(ok, bool) & np.asarray(ok2, bool))] = np.nan
            return q
        return f

    def outline(p):
        got = DG.dsm_prior(g_main, g_layer, p, cfg)
        return None if got is None else np.asarray(got[1], np.float64)
    return through(g_main, g_layer), through(g_layer, g_main), outline, "; ".join(notes)


def _by_pixels(main_fp, ax, layer_fp, chain, how, note="", g_layer=None):
    """The Placement of a chain, pixels of the main image's file -> pixels of the layer's."""
    mwh, lwh = _file_wh(main_fp), _file_wh(layer_fp)
    if not (mwh and lwh):
        raise LayerError("the file could not be read")
    _ops, (W, H) = G.frame_plan(ax, *mwh)
    back = {"a": chain["b"], "b": chain["a"]}
    return Placement(int(W), int(H), int(lwh[0]), int(lwh[1]),
                     lambda p: VA.chain_apply(chain, VA.export_to_raw(p, ax, *mwh)),
                     lambda p: VA.raw_to_export(VA.chain_apply(back, p), ax, *mwh),
                     how, note, None if g_layer is None else lambda x, y: min(CF.gsd_m(g_layer, x, y)))


def _on_the_frame(main_fp, ax, layer_fp, why):
    """The Placement of an image when one of the two has no place in the world (`why`): its frame on the main
    image's. Both as they are in their files, before the .ax."""
    mwh, lwh = _file_wh(main_fp), _file_wh(layer_fp)
    if not (mwh and lwh):
        raise LayerError("the file could not be read")
    (mw, mh), (lw, lh) = mwh, lwh
    kx, ky = lw / float(mw), lh / float(mh)
    if kx == ky == 1.0:
        how, note = "frame", f"{why}: laid pixel on pixel, both have the same size"
    elif abs(kx / ky - 1.0) <= SAME_SHAPE:
        how, note = "frame", f"{why}: laid over the whole image, both have the same shape"
    else:
        how, note, kx, ky = "loose", why, max(kx, ky), max(kx, ky)
    warp = {"M": [[kx, 0.0, (lw - kx * mw) / 2.0], [0.0, ky, (lh - ky * mh) / 2.0]]}
    return _by_pixels(main_fp, ax, layer_fp, {"a": VA.IDENTITY_WARP, "b": warp}, how, note)


def _file_wh(fp):
    """(width, height) of a file as it is now (a photo saved again in its place is not noticed by its folder's
    listing, which canopy_finder_meta goes by); None when it cannot be read."""
    fp = str(fp)
    if fp.lower().endswith((".tif", ".tiff", ".cogref")):
        return CF._file_wh(fp)
    return _picture_wh(fp, CF._mtime(fp)) or CF._file_wh(fp)


@functools.lru_cache(maxsize=512)
def _picture_wh(fp, _mtime):
    try:
        from PIL import Image
        with Image.open(fp) as im:
            return tuple(int(v) for v in im.size)
    except Exception:
        return None


def _own_now(own, main_fp, layer_fp):
    """(a layer's own alignment for the two files as they are now, what is to be said): in pixels of another size when
    one of them was saved in another size since; None when it has another shape, too."""
    mwh, lwh, was = _file_wh(main_fp), _file_wh(layer_fp), own.get("sizes")
    if not (was and mwh and lwh) or [int(v) for v in was] == [int(v) for v in (*mwh, *lwh)]:
        return own, ""
    m, k = np.divide(mwh, was[:2]), np.divide(lwh, was[2:])
    if abs(m[0] / m[1] - 1.0) > SAME_SHAPE or abs(k[0] / k[1] - 1.0) > SAME_SHAPE:
        return None, "its alignment was made with a file of another shape and is not used: align it again"
    if own.get("nudge"):                             # (in pixels of the main image on both sides)
        k = m
    out = dict(own, M=(np.asarray(own["M"], np.float64) * np.append(1.0 / m, 1.0) * k[:, None]).tolist())
    if own.get("local"):
        f = own["local"]
        out["local"] = dict(f, pts=(np.asarray(f["pts"]) * m).tolist(), res=(np.asarray(f["res"]) * k).tolist(),
                            sigma=float(f["sigma"]) * float(m.mean()))
    return out, ""


def _by_whom(own):
    """How a layer was aligned, and how well it fits."""
    n, off, px = len(own.get("points") or ()), own.get("loo_m"), own.get("loo_px")
    if own.get("by") == "hand":
        return "by hand" + (f", {n} point{'s' * (n != 1)}" if n else "")
    return f"by {n} spots" + (f", about {off:.2f} m off between them" if _finite(off) else
                              f", about {px:.1f} of its pixels off between them" if _finite(px) else "")


def nudged(where, own, main_ax, mwh):
    """The Placement of a layer laid on the DSM, moved over it by hand (layer_align.py)."""
    ax, note = main_ax or {}, "; ".join(x for x in (where.note, "moved " + _by_whom(own)) if x)
    if where.to_layer is None:                       # (a picture with a place, and no way to its pixels)
        return dataclasses.replace(where, note=note)
    before = lambda p: VA.raw_to_export(VA.warp_forward(own, VA.export_to_raw(p, ax, *mwh)), ax, *mwh)
    return dataclasses.replace(
        where, note=note, how=where.how, world=None, to_layer=lambda p: where.to_layer(before(p)),
        outline=None if where.outline is None else lambda p: where.outline(before(p)),
        to_main=lambda p: VA.raw_to_export(VA.warp_inverse(own, VA.export_to_raw(where.to_main(p), ax, *mwh)), ax, *mwh))


def place(main_fp, main_ax, layer_fp, chain=None, dsm=None, own=None):
    """The Placement of `layer_fp` on `main_fp` as its .ax (`main_ax`) shows it.
    `own`: the layer's own alignment on this image (_align_of); `chain`: the viewer
    alignment raw main -> raw layer (view_alignment.AlignmentSets.chain). Either
    is used instead of the georeferences, `own` first. `dsm`: the surface a raw
    frame, the main image or the layer, looks at (canopy_finder_dialog.saved_dsm).
    Raises LayerError."""
    ax, said = main_ax or {}, ""
    g_layer, known = georef(layer_fp)
    if not known:
        raise LayerError("the file could not be read")
    if norm(layer_fp) == norm(main_fp):              # (a colour of a composite)
        same = {"a": VA.IDENTITY_WARP, "b": VA.IDENTITY_WARP}
        return _by_pixels(main_fp, ax, layer_fp, same, "itself", g_layer=g_layer)
    if own is not None:
        own, said = _own_now(own, main_fp, layer_fp)
    if own is not None and not own.get("nudge"):
        return _by_pixels(main_fp, ax, layer_fp, {"a": VA.IDENTITY_WARP, "b": own}, "own", _by_whom(own), g_layer)
    if chain is not None:
        where = _by_pixels(main_fp, ax, layer_fp, chain, "alignment", g_layer=g_layer)
    else:
        where = _by_the_world(main_fp, ax, layer_fp, g_layer, dsm)
    if own is not None:
        where = nudged(where, own, ax, _file_wh(main_fp))
    return dataclasses.replace(where, note="; ".join(x for x in (said, where.note) if x)) if said else where


def _by_the_world(main_fp, ax, layer_fp, g_layer, dsm):
    """The Placement of a layer by where the two files say they are; by their frames when one does not."""
    try:
        if g_layer is None:
            g_layer = _raw_frame(layer_fp)
    except LayerError as e:
        return _on_the_frame(main_fp, ax, layer_fp, str(e))
    _g, known = georef(main_fp)
    if not known:
        raise LayerError("the main image could not be read")
    try:
        g_main = CF.frame_for(main_fp, ax=ax, measure=False)
    except Exception:
        logging.info("[layers] the frame of %s was not made", main_fp, exc_info=True)
        g_main = None
    if g_main is None:
        raise LayerError("the main image could not be read")
    if not g_main.located or only_pixels(g_main):
        return _on_the_frame(main_fp, ax, layer_fp, "the main image has no georeference")
    g_main, main_note = _named_crs(g_main)
    g_layer, note = _named_crs(g_layer)
    if main_note:
        note = "; ".join(x for x in (note, "the main image's coordinate system is not named in its file") if x)
    if not CF._same_crs(g_main, g_layer):
        from .shapefile_io import crs_name
        try:
            CF._transformer(g_main.crs, g_layer.crs)
            lat, lon = CF.crown_latlon(g_main, (g_main.raw_w / 2.0, g_main.raw_h / 2.0))
            off = _related_to(g_main.crs, g_layer.crs, round(lon, 1), round(lat, 1))
        except Exception as e:
            logging.info("[layers] %s and %s not related: %s", g_main.crs, g_layer.crs, e)
            raise LayerError(f"its coordinate system, {crs_name(g_layer.crs)}, could not be related to the "
                             f"main image's, {crs_name(g_main.crs)}") from e
        if off is None or off > 1.0:
            note = "; ".join(x for x in (note, "how far its coordinate system is from the main image's is not known "
                                         "exactly" if off is None else "its coordinate system and the main image's are "
                                         f"related to about {off:.0f} m only") if x)
    how = "gps" if "exif" in (g_main.kind, g_layer.kind) else "georeference"
    to_layer, to_main = lambda p: CF.map_px(g_main, g_layer, p), lambda p: CF.map_px(g_layer, g_main, p)
    outline = None
    if dsm and how == "gps":
        to_layer, to_main, outline, on = _over_relief(g_main, g_layer, main_fp, layer_fp, dsm)
        how, note = "dsm", "; ".join(x for x in (on, note) if x)
    return Placement(int(g_main.raw_w), int(g_main.raw_h), int(g_layer.raw_w), int(g_layer.raw_h), to_layer, to_main,
                     how, note=note, px_m=lambda x, y: min(CF.gsd_m(g_layer, x, y)), outline=outline,
                     world=None if g_layer.kind == "exif" or g_layer.crs is None else g_layer)


# ════════════════════════════════════════════════════════════════════════
# Its picture
# ════════════════════════════════════════════════════════════════════════
@dataclass
class Picture:
    """A layer as it is drawn. `bgra` is (h, w, 4) uint8, the colours multiplied
    by the alpha: what QImage.Format_ARGB32_Premultiplied holds. `M` (2x3) takes
    its pixels to the main image's frame, both in pixel-edge coordinates; it may
    stick out of `box`, the part of the frame it was asked for."""
    bgra: np.ndarray
    M: np.ndarray
    frame: tuple                  # (W, H) of the main image's frame
    how: str
    note: str = ""
    px_m: object = None           # metres of one pixel of the file, or None
    step: float = 1.0             # pixels of the file for one of the picture (1: all of its detail)
    box: tuple = None             # (x0, y0, x1, y1) of the frame
    coarse: float = 0.0           # of a composite: frame pixels for one pixel of its file that was read coarsest


def shown_bands(n, bands=None):
    """The bands a file of n is shown with: those asked for, else its first three, or the first of fewer."""
    use = [int(b) for b in (bands or ()) if 0 <= int(b) < n] or list(range(3 if n >= 3 else 1))
    return use[:3] if len(use) >= 3 else use[:1]


def limits_of(stretch, values, ok):
    """(lo, hi), one each per band of `values` (h, w, C): what a stretch as it is stored (_stretch_of; None:
    0.5-99.5 %) makes of the values where `ok`."""
    s, n = stretch or {}, values.shape[2]
    if s.get("mode") == "absolute" and len(s["lo"]) in (1, n):
        return np.resize(np.float64(s["lo"]), n), np.resize(np.float64(s["hi"]), n)
    kw = {"mode": "stddev", "k_sigma": s["k"]} if s.get("mode") == "stddev" else \
        {"low_p": s["low"], "high_p": s["high"]} if s.get("mode") == "percentile" else {}
    mask = ~ok if ok.any() else None
    if s.get("together") and n > 1:
        lo, hi = channel_bounds(values.reshape(len(values), -1), mask=None if mask is None else np.repeat(mask, n, axis=1), **kw)
        return np.full(n, lo), np.full(n, hi)
    return channel_bounds(values, mask=mask, **kw)


class Sampled:
    """The values of a layer's file over the main image, or over a part of it, as
    they were read: any stretch, and other bands when it holds them, are another
    picture() of them."""

    def __init__(self, arr, bands, alpha, nodata, placement, box, M, grid, px_m, step, pixel=None):
        self.arr, self.bands = arr, tuple(bands)              # (h, w, C), and the file band each of them is
        # ((sx, sy), (ox, oy)): arr[r, c] is the file's pixel (ox + c * sx, oy + r * sy). None: a picture made of it
        self.pixel = pixel
        self.alpha, self.nodata = alpha, list(nodata)
        self.placement, self.box = placement, box
        # `grid` None: a picture has the pixels of `arr`. Else (x, y, w, h): it has w x h of its own, whose place in
        # `arr` (as cv2.remap counts) is known for every _NODE-th
        self.M, self.grid = M, grid
        self.px_m, self.step, self.coarse = px_m, step, 0.0
        self.exact = pixel is not None and max(pixel[0]) <= 1.0            # (are they the file's own pixels?)
        self.colours = True                                   # (may three bands of 0 be the black around a mosaic?)
        self._ok, self._range = {}, {}

    def moved(self, own, main_ax, mwh):
        """A picture without a way to its pixels (a raw frame on the DSM) moved by hand."""
        W, H = self.placement.W, self.placement.H
        P = np.array([[0.0, 0.0], [W, 0.0], [0.0, H]])
        Q = VA.raw_to_export(VA.apply(VA.invert(own["M"]), VA.export_to_raw(P, main_ax or {}, *mwh)), main_ax or {}, *mwh)
        A = np.linalg.solve(np.column_stack((P, np.ones(3))), Q).T
        out = copy.copy(self)
        out.M, out.placement = VA.compose(A, self.M), nudged(self.placement, own, main_ax, mwh)
        h, w = self.arr.shape[:2]
        q = VA.apply(out.M, [(0, 0), (w, 0), (w, h), (0, h)])
        out.box = (*q.min(axis=0), *q.max(axis=0))
        return out

    def at(self, x, y):
        """What it holds at a place of the frame: (its values, one for each of `bands`; are they those of the file's own
        pixel there, not of one that stands for some). None where the layer is not."""
        c, r = self.of_frame(np.array([[x, y]], np.float64))[0]
        h, w = self.arr.shape[:2]
        if not (0 <= c < w and 0 <= r < h):                   # (nor when it is not a number)
            return None
        return self.arr[int(r), int(c)], self.exact

    def of_frame(self, P):
        """Places of the frame, (N, 2), in pixels of `arr` (0, 0: the corner of the first)."""
        if self.pixel is None:
            return VA.apply(VA.invert(self.M), P)
        return (np.asarray(self.placement.to_layer(P), np.float64) - self.pixel[1]) / self.pixel[0]

    def to_frame(self, P):
        """... and back."""
        if self.pixel is None:
            return VA.apply(self.M, P)
        return np.asarray(self.placement.to_main(P * np.array(self.pixel[0]) + self.pixel[1]), np.float64)

    def fine(self):
        """How many of its pixels lie along one of the frame's, about."""
        if self.pixel is None:
            return 1.0 / math.hypot(self.M[0, 0], self.M[1, 0])
        x0, y0, x1, y1 = self.box
        return (self.placement.scale((x0 + x1) / 2.0, (y0 + y1) / 2.0) or 0.0) / max(self.pixel[0])

    @property
    def bytes(self):
        return self.arr.nbytes + len(self._ok) * self.arr.shape[0] * self.arr.shape[1]

    def has(self, bands):
        return all(b in self.bands for b in bands)

    def _at(self, bands):
        return [self.bands.index(b) for b in bands]

    def data(self, bands):
        """(h, w) bool: where these bands hold data."""
        key = tuple(bands)
        if key not in self._ok:
            self._ok[key] = _has_data(self.arr, self._at(bands),
                                      self.bands.index(self.alpha) if self.alpha in self.bands else None, self.nodata,
                                      self.colours)
        return self._ok[key]

    def few(self, bands):
        """(values, data) of about a million of its pixels, for the statistics."""
        s = max(1, int(min(self.arr.shape[:2]) // 900))
        return self.arr[::s, ::s][:, :, self._at(bands)], self.data(bands)[::s, ::s]

    def limits(self, bands, ask=None, stretch=None):
        """(lo, hi), one each per band: what `ask`(values, data) says, else (it says nothing) of `stretch`."""
        values, ok = self.few(bands)
        lim = ask(values, ok) if ask is not None else None
        if lim is None or len(np.ravel(lim[0])) != len(bands):
            lim = limits_of(stretch, values, ok)
        return tuple(np.ravel(np.asarray(v, np.float64)) for v in lim)

    def range(self, bands):
        """(lowest, highest) value of these bands, or None."""
        key = tuple(bands)
        if key not in self._range:
            values, ok = self.few(bands)
            self._range[key] = data_range(values, mask=~ok)
        return self._range[key]

    def within(self, box):
        """The values of the part `box` (x0, y0, x1, y1) of the frame, for the statistics; those of a raw frame on the
        DSM can be drawn, too."""
        x, y = np.array([box[0], box[2]]), np.array([box[1], box[3]])
        if self.grid is None:
            p = np.linalg.solve(self.M[:, :2], np.array([(a, b) for a in x for b in y], np.float64).T - self.M[:, 2:])
        else:
            nx, ny = self.grid[:2]
            c = np.clip((x - self.M[0, 2]) / self.M[0, 0] / _NODE, 0, nx.shape[1] - 1)
            r = np.clip((y - self.M[1, 2]) / self.M[1, 1] / _NODE, 0, nx.shape[0] - 1)
            at = slice(int(r[0]), int(math.ceil(r[1])) + 1), slice(int(c[0]), int(math.ceil(c[1])) + 1)
            p = np.array([nx[at].ravel(), ny[at].ravel()])
            p = p[:, (p > -1e8).all(axis=0)]
        (h, w), few = self.arr.shape[:2], p.size == 0
        c0, r0 = (0, 0) if few else np.clip(np.floor(p.min(axis=1)), 0, (w, h)).astype(int)
        c1, r1 = (0, 0) if few else np.clip(np.ceil(p.max(axis=1)), 0, (w, h)).astype(int)
        if c1 <= c0 or r1 <= r0:
            raise LayerError("it does not overlap this part of the image")
        out = copy.copy(self)
        out.arr, out._ok, out._range = self.arr[r0:r1, c0:c1], {}, {}
        out.pixel = self.pixel and (self.pixel[0], tuple(o + k * s for o, k, s in zip(self.pixel[1], (c0, r0), self.pixel[0])))
        if self.grid is None:
            out.M, out.box = VA.compose(self.M, [[1.0, 0.0, c0], [0.0, 1.0, r0]]), _shared(self.box, box)
        return out

    def picture(self, bands, limits, every=1, stop=lambda: False):
        """The Picture of these bands between limits = (lo, hi), dark to bright. `every`: of every n-th pixel (a
        quick one, while a slider moves). None when `stop()`; raises LayerError when there is nothing to see."""
        e = max(1, int(every))
        cut = np.array([[e, 0.0, 0.5 - 0.5 * e], [0.0, e, 0.5 - 0.5 * e]])
        bgra = _colours(self.arr[::e, ::e], self._at(bands), self.data(bands)[::e, ::e], *limits)
        if self.grid is not None:
            nx, ny, w, h = self.grid
            src, across, rows = bgra, np.arange(0, w, e) / float(_NODE), np.arange(0, h, e) / float(_NODE)
            bgra = np.empty((len(rows), len(across), 4), np.uint8)
            for r in range(0, len(rows), 256):
                if stop():
                    return None
                mx, my = ((_lerp(_lerp(n, rows[r:r + 256]).T, across).T / e).astype(np.float32, order="C")
                          for n in (nx, ny))
                bgra[r:r + 256] = cv2.remap(src, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                            borderValue=(0, 0, 0, 0))
        if not bgra[:, :, 3].any():
            raise LayerError(NO_DATA)
        p = self.placement
        return Picture(bgra, VA.compose(self.M, cut), (p.W, p.H), p.how, p.note, self.px_m, self.step * e, self.box, self.coarse)


def _shared(*boxes):
    """The part of the frame that lies in all of these (x0, y0, x1, y1)."""
    lo, hi = zip(*(b[:2] for b in boxes)), zip(*(b[2:] for b in boxes))
    return (*map(max, lo), *map(min, hi))


def onto(base, s, band):
    """(values, data) of a band of `s`, (h, w) each, on the pixels of `base`: what the file has under the middle of
    each, its nearest pixel, never a mixture of two."""
    (h, w), (sh, sw) = base.arr.shape[:2], s.arr.shape[:2]
    plane, ok = s.arr[:, :, s.bands.index(band)], s.data((band,))
    colours = [i for i, b in enumerate(s.bands) if b != s.alpha][:3]
    if len(colours) == 3:                          # (black in all three: the surroundings of a mosaic, as in _has_data)
        ok = ok & np.logical_or.reduce([s.arr[:, :, i] != 0 for i in colours])
    if s is base:
        return plane, ok
    nx, ny = (int(math.ceil((n - 1) / float(_NODE))) + 2 for n in (w, h))
    P = np.dstack(np.meshgrid(np.arange(nx) * _NODE + 0.5, np.arange(ny) * _NODE + 0.5)).reshape(-1, 2)
    one, two = base.placement.world, s.placement.world
    if one is None or two is None:
        Q = s.of_frame(base.to_frame(P))
    else:                                          # (straight from map to map: a raw frame sees the ground by the DSM only)
        Q = (np.asarray(CF.map_px(one, two, P * base.pixel[0] + base.pixel[1]), np.float64) - s.pixel[1]) / s.pixel[0]
    if (h, w) == (sh, sw) and np.abs(Q - P).max() < 0.49:      # (as the bands of one scene: the nearest is the same one)
        return plane, ok
    Q[~np.isfinite(Q).all(axis=1)] = -1e9                       # outside of any file
    Q = Q.reshape(ny, nx, 2)
    out, has, across = np.zeros((h, w), plane.dtype), np.zeros((h, w), bool), np.arange(w) / float(_NODE)
    for r in range(0, h, 256):
        rows = np.arange(r, min(h, r + 256)) / float(_NODE)
        x, y = (_lerp(_lerp(Q[:, :, i], rows).T, across).T for i in (0, 1))
        there = (x >= 0) & (y >= 0) & (x < sw) & (y < sh)
        at = np.where(there, y, 0).astype(np.intp), np.where(there, x, 0).astype(np.intp)
        out[r:r + 256], has[r:r + 256] = plane[at], ok[at] & there
    return out, has


def composite(parts):
    """The Sampled of a composite: parts = [(Sampled, band)] of its red, green and blue, which may come from files of
    another size, pixel or coordinate system. They are laid on the pixels of the finest as they were read. Its bands are
    0, 1, 2; the fourth says where all three have data: a colour needs its three bands. What can be read finer, and what
    is said of its pixels, goes by the file that was read coarsest."""
    base = max((s for s, _b in parts), key=lambda s: (round(s.fine(), 3), -(s.px_m or 0.0)))
    got = [onto(base, s, b) for s, b in parts]
    ok = got[0][1] & got[1][1] & got[2][1]
    if not ok.any():
        raise LayerError("there is no place here where its three bands have data")
    dtype = np.result_type(np.uint8, *(v.dtype for v, _ok in got))
    arr = np.empty(ok.shape + (4,), np.float32 if dtype.itemsize > 4 else dtype)
    for i, v in enumerate([v for v, _ok in got] + [ok]):
        arr[:, :, i] = v
    lie = [base.placement] + [s.placement for s, _b in parts]
    said = min(lie, key=lambda p: ("loose", "gps", "dsm", p.how).index(p.how))            # (that of the least sure place)
    note = "; ".join(dict.fromkeys(p.note for p in [said] + lie if p.note and (p is said or p.how != "own")))
    # (not a raw frame on the DSM, which is read once)
    worst = max((s for s, _b in parts if s.pixel is not None), key=lambda s: (s.step, s is base), default=base)
    out = Sampled(arr, range(4), 3, (), dataclasses.replace(base.placement, how=said.how, note=note),
                  _shared(*(s.box for s, _b in parts)), base.M, base.grid, worst.px_m, worst.step, base.pixel)
    out.exact, out.coarse = all(s.exact for s, _b in parts), 1.0 / max(worst.fine(), 1e-9)
    out.colours = any(s.colours for s, _b in parts)            # (black where all three are 0 of three maps: heights, say)
    return out


@functools.lru_cache(maxsize=256)
def _alpha_band(path, _mtime):
    """The 0-based band the file marks as its transparency, or None."""
    try:
        import tifffile
        from .remote_tiles import is_tile_pointer
        from .shapefile_io import _tiff_open_target
        if is_tile_pointer(path):
            names = getattr(CF._probe(path), "band_names", None) or []
            return names.index("alpha") if "alpha" in names else None
        with tifffile.TiffFile(_tiff_open_target(path)) as tif:
            page = tif.pages[0]
            extra = [int(e) for e in (page.extrasamples or ())]
            first = int(page.samplesperpixel) - len(extra)
            return next((first + i for i, e in enumerate(extra) if e in (1, 2)), None)
    except Exception:
        logging.debug("[layers] the transparency of %s was not read", path, exc_info=True)
        return None


#: what the makers of drones write into a photo of one band: <Camera:BandName>Red edge</Camera:BandName>
_CAMERA_BAND = re.compile(rb'BandName(?:>|=")\s*(?:<[^>]+>\s*)*([^<">]+)')


def camera_band(path):
    """The band that a photo of one band says it is ("Red edge"), or None: its name has only a number for it."""
    try:
        import tifffile
        with tifffile.TiffFile(path) as tif:
            xmp = tif.pages[0].tags.valueof(700, b"")
        said = _CAMERA_BAND.search(xmp if isinstance(xmp, bytes) else str(xmp).encode("utf-8"))
        return said and said[1].decode("utf-8", "replace").strip() or None
    except Exception:                                # (no TIFF: a JPEG, a link to a file on the web)
        return None


def _nth(factor, scale):
    """Every so many pixels of a level, `scale` of the file's each, are taken for one per `factor`: finer than asked
    rather than coarser, by 1.5 times the pixels at most."""
    return max(1, int(math.ceil(0.82 * factor / scale)))


def _level_for(rd, box, factor, n_bands):
    """(level, sx, sy): the overview to read `box` from for about one pixel per
    `factor` -- the coarsest that has as many pixels as would be taken of a finer
    one (_nth: a quarter to read, for the same picture), or a coarser one still when
    that costs too much: every band of a pixel-interleaved cube is decoded for
    three of them, and what a remote file holds comes over the network."""
    H, W = rd.level_shape(0)[:2]
    remote = bool(getattr(rd.profile, "remote", False))
    share = (box[2] - box[0]) * (box[3] - box[1]) / float(max(1, W * H))
    item = np.dtype(rd.profile.dtype).itemsize
    from .raster_reader import _REMOTE_PREVIEW_FETCH_BYTES as FETCH

    def dear(level):
        if getattr(rd, "_memmap", None) is not None:
            return False
        lh, lw, n = rd.level_shape(level)
        planes = n if rd._levels[level].get("planar") == 1 else n_bands
        return (share * lh * lw * planes * item > MAX_DECODE_BYTES
                or (remote and share * rd.level_fetch_bytes(level, n_bands) > FETCH))
    out = (0, 1.0, 1.0)
    for level in range(1, int(getattr(rd.profile, "n_levels", 1) or 1)):
        lh, lw = rd.level_shape(level)[:2]
        sx, sy, had = W / float(lw), H / float(lh), max(out[1:])
        if max(sx, sy) > 1.01 * max(factor, had * _nth(factor, had)) and not dear(out[0]):
            break
        out = (level, sx, sy)
    return out


def _read_strips(rd, level, x0, y0, x1, y1, bands, stop):
    """rd.read_window at a level, some rows of tiles at a time: it holds every
    decoded tile of what it is asked for, all bands of them."""
    lv = rd._levels[level]
    if getattr(rd, "_memmap", None) is not None:
        return np.asarray(rd.read_window(x0, y0, x1, y1, bands=bands, level=level))
    th, tw = int(lv["th"]), int(lv["tw"])
    tiles = (x1 - 1) // tw - x0 // tw + 1
    row_bytes = tiles * int(lv["tile_bytes"]) * (len(bands) if lv.get("planar") == 2 else 1)
    rows = max(1, STRIP_BYTES // max(1, row_bytes)) * th
    if y1 - y0 <= rows:
        return np.asarray(rd.read_window(x0, y0, x1, y1, bands=bands, level=level))
    out, y = np.empty((y1 - y0, x1 - x0, len(bands)), rd.profile.dtype), y0
    while y < y1:
        if stop():
            return out[:0]
        to = min(y1, y // th * th + rows)
        out[y - y0:to - y0] = rd.read_window(x0, y, x1, to, bands=bands, level=level)
        y = to
    return out


def _read_jpeg(path, box, bands, factor):
    """_read_file for a JPEG much finer than needed: decoded at a half, a quarter or an eighth of its size, which takes
    a fraction of the time and the memory of all of it, and reduced from there."""
    k = 8 if factor >= 8.0 else 4 if factor >= 4.0 else 2
    small = CF._decode_reduced(path, k)
    x0, y0, x1, y1 = box
    c0, r0 = int(x0 // k), int(y0 // k)
    arr = small[r0:int(math.ceil(y1 / k)), c0:int(math.ceil(x1 / k))][:, :, bands]
    h, w = arr.shape[:2]
    if factor > 1.2 * k and min(h, w) > 1:
        size = max(1, int(round(w * k / factor))), max(1, int(round(h * k / factor)))
        arr = cv2.resize(np.ascontiguousarray(arr), size, interpolation=cv2.INTER_AREA)
        arr = arr[:, :, None] if arr.ndim == 2 else arr
    return arr, (w * k / float(arr.shape[1]), h * k / float(arr.shape[0])), (c0 * k, r0 * k)


def _read_file(path, box, bands, factor, stop=lambda: False):
    """The file's pixels in `box` (x0, y0, x1, y1), about one for every
    `factor`: (array (h, w, C), (sx, sy), (ox, oy)) -- array position (c, r) is
    the file's (ox + c * sx, oy + r * sy), pixel edges both. Every n-th pixel
    stands for the n around it."""
    x0, y0, x1, y1 = box
    rd = CF._reader(path)
    if rd is None:
        prof = CF._probe(path)
        size = int(getattr(prof, "bytes_if_fully_loaded", 0) or 0)
        if size > MAX_WHOLE_BYTES:
            raise LayerError(f"too large to read in this format ({size / 1e9:.1f} GB): "
                             "save it as a tiled GeoTIFF (COG)")
        if factor >= 2.0 and path.lower().endswith((".jpg", ".jpeg")):
            return _read_jpeg(path, box, bands, factor)
        full = CF._decode(path)
        k = _nth(factor, 1.0)
        arr = np.asarray(full[y0:y1:k, x0:x1:k][:, :, bands])
        return arr, (k, k), (x0 + 0.5 - 0.5 * k, y0 + 0.5 - 0.5 * k)
    level, sx, sy = _level_for(rd, box, factor, len(bands))
    lh, lw = rd.level_shape(level)[:2]
    lx0, ly0 = max(0, int(math.floor(x0 / sx))), max(0, int(math.floor(y0 / sy)))
    lx1, ly1 = min(lw, int(math.ceil(x1 / sx))), min(lh, int(math.ceil(y1 / sy)))
    k = _nth(factor, max(sx, sy))
    if k > 1:                                    # (reads in bounded strips by itself)
        arr = np.asarray(rd.read_window(lx0, ly0, lx1, ly1, bands=bands, level=level, step=k))
    else:
        arr = _read_strips(rd, level, lx0, ly0, lx1, ly1, bands, stop)
    if getattr(rd, "_memmap", None) is not None and np.may_share_memory(arr, rd._memmap):
        arr = np.array(arr)                      # (one band, not compressed: as long as it is kept the file is in use)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    return arr, (sx * k, sy * k), (sx * (lx0 + 0.5 - 0.5 * k), sy * (ly0 + 0.5 - 0.5 * k))


def _has_data(arr, shown, alpha, nodata, colours=True):
    """(h, w) bool: where the layer hides what is under it. Not where a shown
    band is not a number or every shown band is NoData (stretch_stats.
    valid_mask: the rule of every display here); not where the file's
    transparency is 0 -- a mask, not a degree: GDAL also marks the 4th band of
    an 8-bit file that way when it is NIR or thermal; and in a colour picture
    (`colours`) not where all three bands are 0, the surroundings of a mosaic that
    names no NoData (a single band is left alone, and so are three files with one
    each: 0 can be a height or a class)."""
    planes = [arr[:, :, i] for i in shown]
    ok = np.zeros(arr.shape[:2], bool)
    for p in planes:
        ok |= valid_mask(p, nodata)
    if arr.dtype.kind == "f":
        for p in planes:
            ok &= np.isfinite(p)
    if colours and len(planes) >= 3:
        some = planes[0] != 0
        for p in planes[1:]:
            some |= p != 0
        ok &= some
    if alpha is not None:
        ok &= arr[:, :, alpha] != 0
    return ok


def _to_uint8(plane, lo, hi):
    """One band mapped from lo..hi to 0..255 without a float copy of all of it."""
    if plane.dtype.kind in "u" and plane.dtype.itemsize <= 2:
        table = CF.to_uint8_limits(np.arange(1 << (8 * plane.dtype.itemsize))[:, None], lo, hi).ravel()
        return table[plane] if plane.dtype.itemsize == 2 else cv2.LUT(np.ascontiguousarray(plane, np.uint8), table)
    out = np.empty(plane.shape, np.uint8)
    for r in range(0, len(plane), 512):
        out[r:r + 512] = CF.to_uint8_limits(plane[r:r + 512], lo, hi)[:, :, 0]
    return out


def _lerp(nodes, at):
    """`nodes` (n, ...) at the positions `at`, straight between two of them."""
    i = np.clip(np.floor(at).astype(int), 0, len(nodes) - 2)
    f = (at - i).reshape((-1,) + (1,) * (nodes.ndim - 1))
    return nodes[i] * (1.0 - f) + nodes[i + 1] * f


def _straight(placement, box):
    """(A, B, off): the affine that fits frame px -> layer px best over `box`,
    its inverse, and how far (layer px) it is from the exact placement at worst."""
    gx, gy = np.meshgrid(np.linspace(box[0], box[2], 9), np.linspace(box[1], box[3], 9))
    P = np.column_stack((gx.ravel(), gy.ravel()))
    Q = np.asarray(placement.to_layer(P), np.float64)
    if not np.isfinite(Q).all():
        return None, None, float("inf")
    c, q0 = P.mean(axis=0), Q.mean(axis=0)              # (centred: UTM-sized numbers lose digits in a fit)
    L = np.linalg.lstsq(P - c, Q - q0, rcond=None)[0].T
    if not abs(np.linalg.det(L)) > 0:
        return None, None, float("inf")
    A = np.column_stack((L, q0 - L @ c))
    return A, VA.invert(A), float(np.abs(VA.apply(A, P) - Q).max())


def _colours(arr, shown, ok, lo, hi):
    """(h, w, 4) uint8 -- blue, green, red, alpha, the colours multiplied by it."""
    alpha = np.ascontiguousarray(ok).astype(np.uint8) * np.uint8(255)
    planes = [cv2.bitwise_and(_to_uint8(arr[:, :, i], lo[j], hi[j]), alpha) for j, i in enumerate(shown)]
    return cv2.merge((planes * 3 if len(planes) == 1 else planes[::-1]) + [alpha])


#: one raw frame at a time: decoded, a Phase One frame takes 400 MB
_ONE_FRAME = threading.Lock()


def sample_frame(main_fp, main_ax, frame_fp, dsm, max_pixels=None, cancel=None):
    """The Sampled of a raw drone frame over an orthomosaic: aligned on it and
    orthorectified on the DSM, as Find canopy lays it (dsm_geometry.overlay_on:
    ground the camera did not see is left out). Its values are the colours of that
    picture, 0-255, and its placement leads to no pixel of the frame's file.
    `dsm`: see place(). None when `cancel()`; raises LayerError."""
    from . import dsm_geometry as DG
    g_main, frame = CF.frame_for(main_fp, ax=main_ax or {}), _raw_frame(frame_fp)
    with _ONE_FRAME:
        if cancel is not None and cancel():
            return None
        try:
            surface = DG.open_dsm(dsm["dsm"], dsm.get("dsm_surface_offset") or 0.0)
            cfg, note = _aligned(dsm, frame_fp, main_fp)
            q, seen = DG.footprint_on(frame, g_main, surface, cfg)
            if q is None or seen.sum() < 3:
                raise LayerError("it does not reach the DSM")
            q = q[seen]
            a, b = np.maximum(q.min(axis=0), 0), np.minimum(q.max(axis=0), (g_main.raw_w, g_main.raw_h))
            if (b - a).min() <= 0:
                raise LayerError("it does not overlap this image")
            # main image pixels for one of the frame, and for one of the picture
            x, y = q[:, 0], q[:, 1]
            own = math.sqrt(abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))) / 2.0
                            / (frame.raw_w * frame.raw_h))
            step = max(own, math.sqrt(float(np.prod(b - a)) / (max_pixels or FRAME_PIXELS)),
                       float((b - a).max()) / MAX_SIDE)
            got = DG.overlay_on(g_main, frame_fp, surface, cfg, cancel=cancel, step=step)
        except LayerError:
            raise
        except Exception as e:
            logging.info("[layers] %s over %s on the DSM", frame_fp, main_fp, exc_info=True)
            raise LayerError(str(e) or e.__class__.__name__) from e
    if got is None:
        return None
    rgba, (x0, y0), step = got
    if not rgba[:, :, 3].any():
        raise LayerError(NO_DATA)
    where = Placement(int(g_main.raw_w), int(g_main.raw_h), int(frame.raw_w), int(frame.raw_h), None, None, "dsm",
                      f"on the DSM {os.path.basename(dsm['dsm'])}; {note}")
    return Sampled(rgba, range(4), 3, (), where, (x0, y0, x0 + step * rgba.shape[1], y0 + step * rgba.shape[0]),
                   np.array([[step, 0.0, x0], [0.0, step, y0]]), None,
                   own * min(CF.gsd_m(g_main, *((a + b) / 2.0))), max(1.0, step / own))


def read_frame(main_fp, main_ax, frame_fp, dsm, max_pixels=None, cancel=None):
    """The Picture of sample_frame(), in its own colours."""
    s = sample_frame(main_fp, main_ax, frame_fp, dsm, max_pixels, cancel)
    return None if s is None else s.picture((0, 1, 2), ([0.0] * 3, [255.0] * 3), stop=cancel or (lambda: False))


def sample(placement, layer_fp, bands=None, nodata=(), box=None, step=None, max_pixels=None, cancel=None):
    """The Sampled of a layer over the main image.

    bands   the file bands to show (shown_bands)
    nodata  more NoData values than the file's own
    box     (x0, y0, x1, y1): only this part of the main image's frame
    step    pixels of the frame for one of the picture, when it need not be as fine as `max_pixels` allow
    cancel  callable() -> True to give up (the result is then None)
    Raises LayerError, with the reason in words."""
    stop = cancel or (lambda: False)
    whole = placement.overlap()
    if whole is None:
        raise LayerError("it does not overlap this image")
    x0, y0, x1, y1 = whole
    k = placement.scale((x0 + x1) / 2.0, (y0 + y1) / 2.0)
    if box is not None:
        x0, y0, x1, y1 = max(x0, box[0]), max(y0, box[1]), min(x1, box[2]), min(y1, box[3])
        if x1 - x0 <= 0 or y1 - y0 <= 0:
            raise LayerError("it does not overlap this part of the image")
        k = placement.scale((x0 + x1) / 2.0, (y0 + y1) / 2.0) or k
    if k is None:
        raise LayerError("it could not be placed on this image")
    # frame pixels for one of the picture, and the file's pixels for one of it
    step = max(math.sqrt((x1 - x0) * (y1 - y0) / float(max_pixels or MAX_PIXELS)),
               max(x1 - x0, y1 - y0) / float(MAX_SIDE), step or 0.0)
    factor = max(1.0, k * step)
    A, B, off = _straight(placement, (x0, y0, x1, y1))
    straight = off <= STRAIGHT_PX * factor
    if straight:
        far = VA.apply(A, [(x0, y0), (x1, y0), (x0, y1), (x1, y1)])
        margin = 0.0
    else:
        # the grid of the picture: the frame's, half a layer pixel at the finest
        step = max(step, 0.5 / k)
        w, h = max(1, int((x1 - x0) / step)), max(1, int((y1 - y0) / step))
        sx, sy = (x1 - x0) / w, (y1 - y0) / h
        nx, ny = int(math.ceil((w - 1) / float(_NODE))) + 2, int(math.ceil((h - 1) / float(_NODE))) + 2
        gx, gy = np.meshgrid(x0 + (np.arange(nx) * _NODE + 0.5) * sx, y0 + (np.arange(ny) * _NODE + 0.5) * sy)
        nodes = np.asarray(placement.to_layer(np.column_stack((gx.ravel(), gy.ravel()))), np.float64)
        good = np.isfinite(nodes).all(axis=1)
        if not good.any():
            raise LayerError("it could not be placed on this image")
        far, margin = nodes[good], 2.0 * factor
        nodes[~good] = -1e9                             # outside of any file
        nodes = nodes.reshape(ny, nx, 2)
    lx0, ly0 = (int(v) for v in np.maximum(0, np.floor(far.min(axis=0) - margin + 1e-6)))
    lx1, ly1 = (int(v) for v in np.minimum((placement.layer_w, placement.layer_h),
                                           np.ceil(far.max(axis=0) + margin - 1e-6)))
    if lx1 <= lx0 or ly1 <= ly0:
        raise LayerError("it does not overlap this image")
    if stop():
        return None

    n = CF.file_band_count(layer_fp)
    use = shown_bands(n, bands)
    alpha = _alpha_band(str(layer_fp), CF._mtime(layer_fp))
    wanted = list(range(n)) if n <= KEEP_BANDS else \
        sorted(set(use) | ({alpha} if alpha is not None and alpha < n else set()))
    try:
        arr, scale, origin = _read_file(layer_fp, (lx0, ly0, lx1, ly1), wanted, factor, stop)
    except LayerError:
        raise
    except Exception as e:
        logging.info("[layers] %s was not read", layer_fp, exc_info=True)
        raise LayerError(f"the file could not be read ({e or e.__class__.__name__})") from e
    if stop():
        return None
    if arr.size == 0:
        raise LayerError("it does not overlap this image")
    nd = CF.file_nodata(layer_fp)
    if straight:
        M, grid = VA.compose(B, [[scale[0], 0.0, origin[0]], [0.0, scale[1], origin[1]]]), None
    else:
        # (cv2 counts from pixel centres)
        ax, ay = ((nodes[:, :, i] - origin[i]) / scale[i] - 0.5 for i in (0, 1))
        M, grid = np.array([[sx, 0.0, x0], [0.0, sy, y0]]), (ax, ay, w, h)
    px_m = None
    if placement.px_m is not None:
        try:
            px_m = float(placement.px_m((lx0 + lx1) / 2.0, (ly0 + ly1) / 2.0))
        except Exception:
            logging.debug("[layers] pixel size of %s not told", layer_fp, exc_info=True)
    out = Sampled(arr, wanted, alpha, list(nodata or ()) + ([nd] if nd is not None and nd == nd else []), placement,
                  (x0, y0, x1, y1), M, grid, px_m, max(1.0, max(scale) if straight else max(k * max(sx, sy), *scale)),
                  (scale, origin))
    out.colours = n >= 3
    if not out.data(use).any():
        raise LayerError(NO_DATA)
    return out


def read(placement, layer_fp, bands=None, nodata=(), limits=None, max_pixels=None, cancel=None):
    """The Picture of a layer over the main image; `limits`: callable(values (h, w, C), data (h, w)) -> (lo, hi) per
    band, or None: the 0.5-99.5 % range of what is read. The rest as sample()."""
    s = sample(placement, layer_fp, bands, nodata, max_pixels=max_pixels, cancel=cancel)
    if s is None:
        return None
    use = shown_bands(CF.file_band_count(layer_fp), bands)
    return s.picture(use, s.limits(use, limits), stop=cancel or (lambda: False))
