"""Place another project's polygons by the images themselves (no Qt).

"Import Polygons from Project" pairs a polygon with the photo taken nearest to
it: camera GPS from EXIF, through a KD-tree over the images folder. An
orthomosaic has neither -- it is one georeferenced file, often opened on its
own, and its position is in the GeoTIFF tags. Here the pairing is by image:

  * the same raster in both projects: the polygon stays on the same pixels;
  * another georeferenced raster: the polygon goes to the same ground;
  * anything else is left out with a reason, never placed by guess.

Records are fractions of the frame after the image's .ax (crop / rotate /
resize), and each project has its own .ax, so every placement goes through
view_alignment's point maps: record -> raw source px -> raw target px -> record.
"""
import json
import logging
import os
import re
from collections import Counter

import numpy as np

from . import canopy_finder as CF
from . import polygon_bulk, polygon_lod
from . import view_alignment as VA
from .shapefile_io import _raw_image_dims

SIDECAR_SUFFIX = "_polygons.json"
_GROUP_KEYS = ("image_data_groups", "multispectral_image_data_groups", "thermal_rgb_image_data_groups")
_IDENTITY = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]

NO_SOURCE = "its source image was not found, and no project image has the same name and size"
NOT_LOCATED = "its source image has no georeference and is not in this project"
OUTSIDE = "it is outside this project's images"
OWN = "it is already in this project"
UNREADABLE = "its file could not be read"
DUPLICATE = "another imported polygon has the same name on the same image"


def matches_by_image(filepaths, images_folder):
    """True when the project's polygons are to be paired by image instead of
    camera GPS: every image is a georeferenced raster, or there is no folder of
    photos to search (images opened as files). The first photo without a
    georeference ends the test, so a photo project reads one file header."""
    if not filepaths:
        return False
    if not images_folder or not os.path.isdir(images_folder):
        return True
    return all(CF.georef(fp) is not None for fp in filepaths)


def _basename(path):
    """Also for a Windows path read on another system."""
    return re.split(r"[\\/]", str(path))[-1]


def _base(path):
    return os.path.splitext(_basename(path))[0]


def _norm(path):
    return os.path.normcase(os.path.abspath(path))


def _load_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


class SourceProject:
    """The project a folder of polygon sidecars belongs to: its images and .ax."""

    def __init__(self, polygons_folder):
        self.polygons_folder = polygons_folder
        parent = os.path.dirname(os.path.abspath(polygons_folder))
        self.folder = next((d for d in (parent, polygons_folder)
                            if os.path.isfile(os.path.join(d, "project.json"))), None)
        data = _load_json(os.path.join(self.folder, "project.json")) if self.folder else {}
        #: image base name (lower case) -> paths, as the project lists them
        self.images = {}
        for key in _GROUP_KEYS:
            for fps in (data.get(key) or {}).values():
                for fp in fps or []:
                    known = self.images.setdefault(_base(fp).lower(), [])
                    if fp not in known:
                        known.append(fp)

    def image(self, base):
        """The source image on this computer, or None."""
        return next((fp for fp in self.images.get(base, []) if os.path.isfile(fp)), None)

    def ax(self, base, image=None):
        """The source project's edits of an image: its own .ax, else one next to the image."""
        cands = [os.path.join(self.folder, base)] if self.folder else []
        if image:
            cands.append(os.path.splitext(image)[0])
        for stem in cands:
            if os.path.isfile(stem + ".ax"):
                return _load_json(stem + ".ax")
        return {}


def _split_name(filename, bases):
    """(group, image base) of `<group>_<base>_polygons.json`. Both parts may
    hold underscores, so the base is the longest known image name that fits;
    (None, None) when none does."""
    stem = filename[:-len(SIDECAR_SUFFIX)]
    low = stem.lower()
    for base in bases:                              # longest first
        if low.endswith("_" + base) and len(stem) > len(base) + 1:
            return stem[:-len(base) - 1], stem[-len(base):]
    return None, None


class _Placer:
    def __init__(self, source, targets, target_ax):
        self.source = source
        self.targets = []                           # (path, base, (w, h), georef, ax)
        for fp in targets:
            h, w = _raw_image_dims(fp)
            if h and w:
                self.targets.append((fp, _base(fp).lower(), (int(w), int(h)), CF.georef(fp), target_ax(fp) or {}))
        self._src = {}

    def _source_info(self, base):
        """(path or None, (w, h) or None, georef or None, ax) of a source image."""
        key = base.lower()
        if key not in self._src:
            fp = self.source.image(key)
            wh = None
            if fp:
                h, w = _raw_image_dims(fp)
                wh = (int(w), int(h)) if h and w else None
            self._src[key] = (fp if wh else None, wh, CF.georef(fp) if wh else None, self.source.ax(base, fp))
        return self._src[key]

    @staticmethod
    def _same_raster(src_fp, src_wh, src_geo, target):
        fp, _b, wh, geo, _ax = target
        if src_wh != wh:
            return False
        if _norm(src_fp) == _norm(fp):
            return True
        if (src_geo is None) != (geo is None):
            return False
        if geo is None:
            return True                             # same name and size, checked by the caller
        return src_geo.epsg == geo.epsg and np.allclose(src_geo.transform, geo.transform, rtol=0, atol=1e-9)

    def place(self, rec, base):
        """(target path, record on it, None) or (None, None, reason)."""
        src_fp, src_wh, src_geo, src_ax = self._source_info(base)
        ref_wh = polygon_bulk.record_basis_wh(rec, src_wh)
        name = base.lower()
        cands = []                                  # (rank, target, kind)
        for t in self.targets:
            same_name = t[1] == name
            if src_fp is None:
                # Nothing but the record to go by: it says the raster's size
                if same_name and ref_wh == tuple(map(float, t[2])):
                    cands.append((0, t, True))
            elif self._same_raster(src_fp, src_wh, src_geo, t) and (
                    same_name or _norm(src_fp) == _norm(t[0])):
                cands.append((0, t, True))
            elif src_geo is not None and t[3] is not None:
                cands.append((1 if same_name else 2, t, False))
        if not cands:
            return None, None, NO_SOURCE if src_fp is None else NOT_LOCATED

        best = None
        for rank, t, same in cands:
            wh = t[2]
            pm = {"M": _IDENTITY, "src_ax": src_ax, "dst_ax": t[4],
                  "src_raw_wh": src_wh or wh, "dst_raw_wh": wh}
            if not same:
                raw = VA.record_to_raw_pts(rec["points"], src_ax, *src_wh, ref_wh=ref_wh)
                pad = 50.0                          # a point still needs a box to fit
                (x0, y0), (x1, y1) = raw.min(axis=0) - pad, raw.max(axis=0) + pad
                try:
                    pm["M"] = CF.local_affine(src_geo, t[3], x0, y0, x1, y1).tolist()
                except Exception as e:
                    logging.warning("[ImportFromProject] %s -> %s: %s", base, t[1], e)
                    continue
                if not np.all(np.isfinite(pm["M"])):
                    continue
            # inside the frame as this project shows it (records are fractions of it)
            c = VA.map_record_points(rec["points"], pm, ref_wh).mean(axis=0) / wh
            if not (np.all(c >= 0) and np.all(c <= 1)):
                continue
            key = (rank, float(np.hypot(*(c - 0.5))))
            if best is None or key < best[0]:
                best = (key, t, pm)
        if best is None:
            return None, None, OUTSIDE
        _key, t, pm = best
        full = dict(rec)
        full.pop("coordinates", None)               # the source image's; the target has its own
        full["image_ref_size"] = {"w": ref_wh[0], "h": ref_wh[1]} if ref_wh else {}
        return t[0], VA.map_record(full, pm, src_wh=src_wh or t[2]), None


def collect(polygons_folder, targets, target_ax, target_polygons_dir):
    """Place every polygon of `polygons_folder` on the images `targets`.

    `target_ax(path)` gives the target project's .ax of an image. Returns
    ({group: {path: record}}, [(file name, reason)]), the first ready for
    ProjectTab.import_polygons_bulk.
    """
    source = SourceProject(polygons_folder)
    placer = _Placer(source, targets, target_ax)
    bases = sorted(set(source.images) | {t[1] for t in placer.targets}, key=len, reverse=True)
    imported, skipped, exact = {}, [], set()
    own = _norm(polygons_folder) == _norm(target_polygons_dir)
    for filename in sorted(os.listdir(polygons_folder)):
        if not filename.lower().endswith(SIDECAR_SUFFIX):
            continue
        if own:
            skipped.append((filename, OWN))
            continue
        group, base = _split_name(filename, bases)
        if group is None:
            skipped.append((filename, NO_SOURCE))
            continue
        rec = polygon_lod.read_sidecar(os.path.join(polygons_folder, filename))
        space = str((rec or {}).get("coord_space") or "image").lower() if isinstance(rec, dict) else ""
        if space not in ("image", "pixel", "norm_pixmap") or not rec.get("points"):
            skipped.append((filename, UNREADABLE))
            continue
        try:
            fp, out, reason = placer.place(rec, base)
        except (ValueError, TypeError) as e:
            logging.warning("[ImportFromProject] %s: %s", filename, e)
            fp, out, reason = None, None, UNREADABLE
        if fp is None:
            skipped.append((filename, reason))
            continue
        on = imported.setdefault(group, {})
        same_name = _base(fp).lower() == base.lower()
        if fp in on and not (same_name and (group, fp) not in exact):
            skipped.append((filename, DUPLICATE))
            continue
        if fp in on:                                # the image's own polygon wins
            skipped.append((filename, DUPLICATE))
        if same_name:
            exact.add((group, fp))
        on[fp] = out
    return imported, skipped


def skipped_text(skipped, examples=3):
    """What was left out and why, for the completion message ('' if nothing)."""
    if not skipped:
        return ""
    lines = [f"{len(skipped)} not imported:"]
    for reason, n in Counter(r for _f, r in skipped).most_common():
        names = [f[:-len(SIDECAR_SUFFIX)] for f, r in skipped if r == reason]
        lines.append(f"- {n}: {reason} ({', '.join(names[:examples])}{', ...' if n > examples else ''})")
    return "\n".join(lines)
