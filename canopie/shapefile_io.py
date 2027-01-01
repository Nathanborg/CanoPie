import os
import re
import csv
import struct
import math
import json
import hashlib
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from collections import Counter, OrderedDict
from itertools import chain
import functools
import numpy as np
import tifffile
import geopy.distance
import shapely.geometry
from canopie.utils import get_exif_data_exiftool_multiple

WGS84_WKT = 'GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,298.257223563]],PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]]'
EPSG_WKT = {
    4326: WGS84_WKT,
}

_WGS84_GEOGCS = ('GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",'
                 'SPHEROID["WGS_1984",6378137.0,298.257223563]],'
                 'PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]]')


def _asked_by_python(ask):
    """An image loader has its questions to pyproj asked by a thread of Python's own.

    A thread of Qt's pool loses Python's side of it after every job. pyproj 3.7 frees its data for the thread with that,
    but keeps the pointer: the next question from the same thread ended the program. (3.8 does not.)"""
    @functools.wraps(ask)
    def asked(*args):
        if threading.current_thread() is threading.main_thread():
            return ask(*args)
        with ThreadPoolExecutor(1) as one:
            return one.submit(ask, *args).result()
    return asked


@functools.lru_cache(maxsize=128)
@_asked_by_python
def wkt_for_epsg(code):
    """
    Best-effort WKT for an EPSG code, for writing the ``.prj`` sidecar.

    Without a ``.prj`` a GIS has to guess the CRS: a UTM shapefile (metres, e.g.
    500000/4000000) opened against a lat/lon project is placed absurdly far from
    the raster it came from. The original table only held EPSG:4326, so EVERY
    projected raster exported with no ``.prj`` at all.

    Order: pyproj if installed (authoritative, covers everything) -> the explicit
    table -> formulaic WGS84/UTM (EPSG 326xx north, 327xx south), which covers the
    overwhelming majority of drone and airborne products. Returns None if unknown,
    in which case the caller should warn rather than write a guessed projection.
    """
    try:
        code = int(code)
    except (TypeError, ValueError):
        return None

    try:
        import pyproj
        crs = pyproj.CRS.from_epsg(code)
        # A shapefile's .prj holds WKT1 in ESRI's flavour. `to_wkt()` defaults to
        # WKT2_2019, which for EPSG:32617 is a 1.6 KB string built around an
        # ENSEMBLE[...] node that simply does not exist in WKT1 -- ArcGIS cannot
        # read it at all, and GDAL/QGIS below ~3.x either reject it or fall back
        # to the project CRS, which is what "my shapefile opens in a completely
        # different coordinate system" looks like from the user's side. The
        # hand-written fallbacks further down this function already emit WKT1
        # ESRI-style, so this branch was also the only one producing a different
        # dialect than the rest of the module.
        for flavour in ("WKT1_ESRI", "WKT1_GDAL"):
            try:
                wkt = crs.to_wkt(flavour)
                if wkt:
                    return wkt
            except Exception:
                continue
        return crs.to_wkt()          # last resort: better a WKT2 .prj than none
    except Exception:
        pass

    if code in EPSG_WKT:
        return EPSG_WKT[code]

    # WGS84 / UTM: 326zz = zone zz North, 327zz = zone zz South.
    zone = None
    north = True
    if 32601 <= code <= 32660:
        zone, north = code - 32600, True
    elif 32701 <= code <= 32760:
        zone, north = code - 32700, False
    if zone is not None:
        central_meridian = zone * 6 - 183
        false_northing = 0.0 if north else 10000000.0
        hemi = 'N' if north else 'S'
        return (f'PROJCS["WGS_1984_UTM_Zone_{zone}{hemi}",{_WGS84_GEOGCS},'
                'PROJECTION["Transverse_Mercator"],'
                'PARAMETER["False_Easting",500000.0],'
                f'PARAMETER["False_Northing",{false_northing}],'
                f'PARAMETER["Central_Meridian",{float(central_meridian)}],'
                'PARAMETER["Scale_Factor",0.9996],'
                'PARAMETER["Latitude_Of_Origin",0.0],'
                'UNIT["Meter",1.0]]')
    return None


def _tiff_open_target(filepath):
    """What tifffile.TiffFile should open: the path, or for a remote image
    (.cogref pointer) a RangeFile on it. The header blocks are cached per
    pointer, so asking for the transform, EPSG and size costs no extra
    requests once the image has been opened."""
    from .remote_raster import is_cogref, open_pointer
    return open_pointer(filepath) if is_cogref(filepath) else filepath


def geotiff_crs(keys):
    """(EPSG code or None, WKT or None) of the coordinate system the keys of a GeoTIFF name (raster_reader.geo_keys).

    A projected one wins over the geographic one it is made on; that one is never given in its place, its coordinates
    are degrees. One without a code (32767, "user defined") is looked for by what the file calls it; the sinusoidal one
    of the MODIS products has no name either, and is made from its numbers."""
    names = lambda projected, *which: next(
        (c for c in (_crs_by_name(str(keys.get(k) or ""), projected) for k in which) if c[1]), (None, None))
    code = keys.get(3072)                                   # ProjectedCSTypeGeoKey
    if code and code != 32767:
        return int(code), wkt_for_epsg(code)
    if code or keys.get(1024) == 1 or keys.get(3073):       # projected (GTModelTypeGeoKey, its citation)
        found = names(True, 3073, 1026)
        if not found[1] and keys.get(3075) == 24 and keys.get(3076) == 9001 and keys.get(2057) and keys.get(2058):
            found = _crs_by_name("+proj=sinu +lon_0={!r} +x_0={!r} +y_0={!r} +a={!r} +b={!r} +units=m".format(
                *(keys.get(k, 0.0) for k in (3088, 3082, 3083, 2057, 2058))), True)
        return found
    code = keys.get(2048)                                   # GeographicTypeGeoKey
    if code and code != 32767:
        return int(code), wkt_for_epsg(code)
    return names(False, 2049, 1026) if code else (None, None)


@functools.lru_cache(maxsize=64)
@_asked_by_python
def _crs_by_name(text, projected):
    """(EPSG code or None, WKT or None) of what a GeoTIFF calls its coordinate system: "WGS 84 / UTM zone 17N", ArcGIS's
    "PCS Name = WGS_1984_UTM_Zone_17N", or a whole definition ("ESRI PE String = PROJCS[...]", "+proj=...")."""
    plain = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())
    for part in text.split("|"):
        part = part.split(" = ", 1)[-1].strip()
        if not part:
            continue
        try:
            import pyproj
            crs = pyproj.CRS.from_user_input(part)
            if bool(crs.is_projected) != projected:
                continue
            wkt = crs.to_wkt("WKT1_ESRI") or crs.to_wkt("WKT1_GDAL") or crs.to_wkt()
            # a name has to be the very one: pyproj also finds similar ones
            if "[" in part or part.startswith("+proj") or plain(part) in (plain(crs.name), plain(wkt.split('"')[1])):
                code = crs.to_epsg()
                return code, (wkt_for_epsg(code) if code else None) or wkt
        except Exception:
            continue
    return None, None


@functools.lru_cache(maxsize=128)
def crs_name(crs):
    """What to call a coordinate system, an EPSG code or a WKT: "WGS 84 / UTM zone 17N (EPSG:32617)"."""
    if not crs:
        return ""
    try:
        import pyproj
        name = pyproj.CRS.from_user_input(crs).name
    except Exception:
        name = ""
    if isinstance(crs, str):
        return name if name.lower() not in ("", "unknown", "unnamed") else "a projection of its own, without a name"
    return f"{name} (EPSG:{crs})" if name else f"EPSG:{crs}"


def epsg_from_geotiff(filepath):
    """Return the EPSG code declared in a GeoTIFF's GeoKeyDirectory, or None."""
    from .remote_tiles import is_tile_pointer, georef
    if is_tile_pointer(filepath):
        try:
            return georef(filepath)[1]
        except Exception:
            return None
    try:
        from .raster_reader import geo_keys
        with tifffile.TiffFile(_tiff_open_target(filepath)) as tif:
            return geotiff_crs(geo_keys(tif.pages[0].tags))[0]
    except Exception:
        return None


def _dbf_safe_fieldname(name, used_upper):
    """
    Produce a DBF-legal field name (<=10 chars, ASCII) that doesn't collide with an
    already-used name.

    DBF's 10-character limit means real statistic column names ("Green_Mean",
    "NDVI_Mean", "Class 0 %"...) truncate to the same prefix easily. The previous
    writer truncated with no de-duplication at all, so two different CSV columns
    could silently collide into one DBF field. Collisions here are resolved with a
    numeric suffix that still respects the 10-char limit; the caller is expected to
    keep a name_map (original -> dbf name) and write it out as a legend file so the
    short names stay traceable back to the source CSV columns.
    """
    base = ''.join(ch if (ch.isalnum() or ch == '_') else '_' for ch in str(name)) or "FIELD"
    base = base[:10]
    candidate = base
    n = 1
    while candidate.upper() in used_upper:
        suffix = str(n)
        candidate = base[:max(1, 10 - len(suffix))] + suffix
        n += 1
    used_upper.add(candidate.upper())
    return candidate


#: the most columns a table may have (its head, 32 bytes for each, tells its length in 16 bits), and those ArcGIS reads
MOST_FIELDS, ARCGIS_FIELDS = 2000, 255


def one_record_per_shape(lookup):
    """The rows of a CSV as the records of a shapefile, which has one for each shape, not for each band.

    lookup: {(group, image): the rows process_polygon made of it}, for each band and formula, and in a point set for each
    point, which "_point" tells. Returns ({(group, image): [the records of its shapes]}, [what is to be said of them]).

    What differs between the bands of a shape gets their names before its own (R_Mean, NDVI_Q5), and that in every shape:
    where the bands of a crown have the same median, R_Median must not be empty. What is the same in all rows (the image,
    the EXIF, the share of a class, of which the rows of formulas know nothing) keeps its name, as does all of an image
    with one band."""
    shapes, columns = {}, {k for k in set().union(*chain(*lookup.values())) if not k.startswith("_") or k == "_point"}
    same = columns - {"Channel"}                       # those that are the same in all rows of each shape
    for key, rows in lookup.items():
        by_point = OrderedDict()
        # (a set of points has a row of its classes too, which is no point's: they are in the rows of bands as well)
        for r in [r for r in rows if "_point" in r] or rows:
            by_point.setdefault(r.get("_point"), []).append(r)
        shapes[key] = list(by_point.values())
        for first, *others in shapes[key]:
            for r in others:
                same.difference_update([k for k in same if r.get(k) != first.get(k)])

    def record(rs):
        if len(rs) == 1:
            return OrderedDict((k, v) for k, v in rs[0].items() if k in columns)
        out, bands = OrderedDict(), [str(r.get("Channel") or "").strip() for r in rs]
        for k in dict.fromkeys(chain(*rs)):
            if k in same:
                out[k] = rs[0].get(k)
            elif k in columns and k != "Channel":
                values = [r.get(k) for r in rs]
                known = [v for v in values if v is not None or not k.startswith("Class ")] or [None]
                if all(v == known[0] for v in known):
                    out[k] = known[0]
                out.update(zip([f"{band}_{k}" for band in bands], values))
        return out
    records = {key: [record(rs) for rs in made] for key, made in shapes.items()}
    many = len(set().union(*chain(*records.values())) - {"_point"})
    if many <= MOST_FIELDS:
        return records, []
    return ({key: [record(rs[:1]) for rs in made] for key, made in shapes.items()},
            [f"the shapefile has the statistics of the first band only: those of all bands would make {many} "
             "columns, too many for its table. The CSV has them all; with fewer statistics chosen they fit"])


def write_dbf(dbf_path, features, legend_path=None, field_order=None):
    """
    Write a DBF file using struct. Returns what is to be said of it ("" for nothing).

    Schema is derived from the UNION of every feature's property keys, not just the
    first feature's — once per-shape statistics are embedded, later features
    legitimately carry keys earlier ones lack (e.g. RF classification columns only
    exist when a model was used; multispectral band counts vary by image). Deriving
    the schema from feature 0 alone silently dropped every such column.

    `legend_path`, if given, gets a small "dbf_field,original_name" CSV so a field
    truncated/renamed for the 10-char DBF limit stays traceable to its real name.
    """
    if not features:
        return

    # 1) Ordered union of property keys across ALL features.
    all_keys = []
    seen_keys = set()
    for feat in features:
        for k in feat['properties'].keys():
            if k not in seen_keys:
                seen_keys.add(k)
                all_keys.append(k)

    # 1b) Reorder to match `field_order` when given -- CSV export passes its own
    #     column order here so the attribute table reads like the CSV instead of
    #     in whatever order process_polygon happened to build each row's dict.
    #     Keys the caller didn't list keep their discovered order, after the
    #     listed ones, so nothing is ever dropped.
    if field_order:
        rank = {}
        for i, k in enumerate(field_order):
            rank.setdefault(k, i)
        # Channel-flattened stats ("R_Mean", "NDVI_Q75") should sort with their
        # base statistic, otherwise every channel's columns interleave randomly.
        def _key(k):
            if k in rank:
                return (0, rank[k], "")
            if "_" in k:
                prefix, _, base = k.partition("_")
                if base in rank:
                    return (1, rank[base], prefix)
            return (2, 0, "")
        # sort() is stable, so keys that tie keep their discovered order.
        all_keys.sort(key=_key)

    # 2) Infer type + width by scanning every feature's value for that key — not
    #    just the first feature, which could easily have an unrepresentative value
    #    (None, or an int where later rows are float).
    used_upper = set()
    fields = []          # (original_key, dbf_name, type, length, dec)
    name_map = {}         # original_key -> dbf_name (for the legend)
    for k in all_keys:
        values = [feat['properties'].get(k) for feat in features]
        non_none = [v for v in values if v is not None]

        dbf_name = _dbf_safe_fieldname(k, used_upper)
        name_map[k] = dbf_name

        if non_none and all(isinstance(v, bool) for v in non_none):
            fields.append((k, dbf_name, 'L', 1, 0))
        elif non_none and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in non_none):
            is_int = all(float(v).is_integer() for v in non_none)
            if is_int:
                width = max([len(str(int(v))) for v in non_none] + [1])
                fields.append((k, dbf_name, 'N', min(18, max(3, width + 1)), 0))
            else:
                fields.append((k, dbf_name, 'F', 19, 6))
        else:
            width = max([len(str(v)) for v in non_none] + [1]) if non_none else 1
            fields.append((k, dbf_name, 'C', min(254, max(10, width)), 0))

    num_records = len(features)
    header_length = 32 + 32 * len(fields) + 1
    record_length = 1 + sum(f[3] for f in fields)
    if max(header_length, record_length) > 0xFFFF:             # (16 bits for each)
        raise ValueError(f"{len(fields)} columns are too many for it")

    with open(dbf_path, 'wb') as f:
        # DBF Header
        now = datetime.now()
        f.write(struct.pack("<BBB", 3, now.year - 1900, now.month))
        f.write(struct.pack("<B", now.day))
        f.write(struct.pack("<i", num_records))
        f.write(struct.pack("<HH", header_length, record_length))
        f.write(b'\x00' * 20)

        # Field descriptors
        for _orig, dbf_name, typ, length, dec in fields:
            name_bytes = dbf_name.encode('ascii', 'ignore').ljust(11, b'\x00')
            f.write(name_bytes)
            f.write(typ.encode('ascii'))
            f.write(struct.pack("<i", 0))
            f.write(struct.pack("<BB", length, dec))
            f.write(b'\x00' * 14)

        f.write(b'\x0D')

        # Records
        for feature in features:
            props = feature['properties']
            f.write(b' ')  # Valid record marker
            for orig_key, _dbf_name, typ, length, dec in fields:
                val = props.get(orig_key)
                if val is None:
                    val_str = ''.ljust(length)
                elif typ == 'L':
                    val_str = ('T' if val else 'F')
                elif typ == 'N':
                    try:
                        val_str = str(int(round(float(val)))).rjust(length)
                    except (TypeError, ValueError):
                        val_str = ''.rjust(length)
                elif typ == 'F':
                    try:
                        val_str = f"{float(val):.{dec}f}".rjust(length)
                    except (TypeError, ValueError):
                        val_str = ''.rjust(length)
                else:
                    val_str = str(val).encode('ascii', 'ignore').decode('ascii').ljust(length)
                val_str = val_str[:length]
                f.write(val_str.encode('ascii', 'ignore').ljust(length, b' '))

        f.write(b'\x1A')

    if legend_path and any(k != v for k, v in name_map.items()):
        try:
            with open(legend_path, 'w', encoding='utf-8') as lf:
                lf.write("dbf_field,original_name\n")
                for orig, short in name_map.items():
                    safe_orig = str(orig).replace('"', '""')
                    lf.write(f'{short},"{safe_orig}"\n')
        except Exception as e:
            logging.warning(f"Failed to write field-name legend: {e}")
    return (f"has {len(fields)} columns: QGIS reads all of them, ArcGIS only the first {ARCGIS_FIELDS}"
            if len(fields) > ARCGIS_FIELDS else "")


def write_shapefile(features, output_path, crs_wkt=None, shape_type=5, legend_path=None,
                    field_order=None):
    """
    Write an ESRI Shapefile using struct. output_path should not include the extension.

    shape_type: 1 = Point, 5 = Polygon. A single .shp is homogeneous — ESRI's format
    declares one shape type in its header for the whole file. Callers with a mix of
    point and polygon features must call this twice, once per type (see
    polygon_manager.py's shapefile export, which splits on `properties['type']`).

    For shape_type == 1, each feature's geometry must be a single [(x, y)] pair.
    For shape_type == 5, each feature's geometry is the polygon ring's points.

    Returns what is to be said of its table ("" for nothing).
    """
    if not features:
        logging.warning("No features to write.")
        return

    # Keep exactly the features that have usable geometry, and reuse THIS SAME
    # filtered list for shp, shx, AND dbf. Previously shp/shx silently skipped
    # empty-geometry features while write_dbf() still got the FULL, unfiltered
    # list — after any skip, every subsequent DBF row then described the WRONG
    # geometry, since GIS readers match dbf row i to shp record i by position.
    written = [f for f in features if f.get('geometry')]
    if not written:
        logging.warning("No features with geometry to write.")
        return

    shp_path = f"{output_path}.shp"
    shx_path = f"{output_path}.shx"
    dbf_path = f"{output_path}.dbf"
    prj_path = f"{output_path}.prj"

    if crs_wkt:
        # Explicit encoding, and ASCII by preference. `open(..., 'w')` used the
        # machine's ANSI codepage, so a pyproj WKT -- which carries a degree sign
        # in its AREA description ("Between 60°W and 54°W") -- was written as
        # cp1252 0xB0 on this locale and as something else on another. A .prj is
        # expected to be plain ASCII; encoding it per-machine makes the same
        # export byte-different on different computers and can trip strict
        # readers. Degrees are spelled out, everything else non-ASCII is dropped.
        try:
            safe_wkt = crs_wkt.replace('°', ' deg ')
            safe_wkt = safe_wkt.encode('ascii', 'ignore').decode('ascii')
        except Exception:
            safe_wkt = crs_wkt
        with open(prj_path, 'w', encoding='ascii', errors='ignore') as f:
            f.write(safe_wkt)

    # Calculate bounding box
    all_x = []
    all_y = []
    for feat in written:
        for x, y in feat['geometry']:
            all_x.append(x)
            all_y.append(y)

    if all_x:
        min_x, max_x = min(all_x), max(all_x)
        min_y, max_y = min(all_y), max(all_y)
    else:
        min_x, max_x, min_y, max_y = 0.0, 0.0, 0.0, 0.0

    # Shapefile writing
    shp_records = []
    shx_records = []

    # Pre-build shp records to calculate file length
    offset = 50  # 100 bytes = 50 16-bit words
    for i, feature in enumerate(written):
        geom = feature['geometry']

        if shape_type == 1:
            # Point (Type 1): 4 (type) + 16 (x, y) = 20 bytes, no bbox/parts.
            x, y = geom[0]
            content_bytes = 4 + 16
            content_words = content_bytes // 2
            rec_hdr = struct.pack(">ii", i + 1, content_words)
            content = struct.pack("<i", 1)
            content += struct.pack("<2d", x, y)
        else:
            # Ensure closure
            geom = list(geom)
            if geom[0] != geom[-1]:
                geom = geom + [geom[0]]

            num_points = len(geom)
            num_parts = 1

            pts_x = [p[0] for p in geom]
            pts_y = [p[1] for p in geom]
            f_min_x, f_max_x = min(pts_x), max(pts_x)
            f_min_y, f_max_y = min(pts_y), max(pts_y)

            # Content length in 16-bit words:
            # Polygon (Type 5):
            # 4 (type) + 32 (box) + 4 (num parts) + 4 (num points) + 4*num_parts (parts) + 16*num_points (points)
            content_bytes = 44 + 4 * num_parts + 16 * num_points
            content_words = content_bytes // 2

            # Record Header (8 bytes = 4 words)
            rec_hdr = struct.pack(">ii", i + 1, content_words)

            # Record Content
            content = struct.pack("<i", 5)
            content += struct.pack("<4d", f_min_x, f_min_y, f_max_x, f_max_y)
            content += struct.pack("<ii", num_parts, num_points)
            content += struct.pack("<i", 0)  # part 0 index
            for x, y in geom:
                content += struct.pack("<2d", x, y)

        shp_records.append(rec_hdr + content)
        shx_records.append(struct.pack(">ii", offset, content_words))

        offset += 4 + content_words

    file_length_words = offset

    # SHP Header
    shp_header = struct.pack(">i20xi", 9994, file_length_words)
    shp_header += struct.pack("<i", 1000)
    shp_header += struct.pack("<i", shape_type)
    shp_header += struct.pack("<8d", min_x, min_y, max_x, max_y, 0.0, 0.0, 0.0, 0.0)

    with open(shp_path, 'wb') as f:
        f.write(shp_header)
        for rec in shp_records:
            f.write(rec)

    # SHX Header
    shx_file_length_words = 50 + 4 * len(shx_records)
    shx_header = struct.pack(">i20xi", 9994, shx_file_length_words)
    shx_header += struct.pack("<i", 1000)
    shx_header += struct.pack("<i", shape_type)
    shx_header += struct.pack("<8d", min_x, min_y, max_x, max_y, 0.0, 0.0, 0.0, 0.0)

    with open(shx_path, 'wb') as f:
        f.write(shx_header)
        for rec in shx_records:
            f.write(rec)

    # DBF writing — same `written` list as shp/shx, so record N always describes
    # the correct geometry.
    try:
        return write_dbf(dbf_path, written, legend_path=legend_path, field_order=field_order)
    except Exception as e:
        logging.warning(f"Error writing DBF file: {e}")
        if os.path.exists(dbf_path):       # half of it, or that of the shapefile this one replaces
            os.remove(dbf_path)
        return f"has no table, so no names and no statistics: {e}"


def get_geotiff_transform(filepath, strict=False):
    """
    Extract affine transform (raster_reader.geo_transform) and CRS WKT from GeoTIFF using tifffile.TiffFile.

    (None, None) for a file without a georeference -- and, unless `strict`,
    also for a file that could not be read. `strict`: a file that could not
    be read raises, so the caller can tell the two apart.
    """
    from .remote_tiles import is_tile_pointer, georef
    if is_tile_pointer(filepath):
        # a tiled map service: the service's own grid (Web Mercator, usually)
        try:
            tr, epsg, _hw = georef(filepath)
            return tr, (wkt_for_epsg(epsg) if epsg else None)
        except Exception as e:
            logging.warning(f"Failed to read the tile service's georeference for {filepath}: {e}")
            if strict:
                raise
            return None, None
    try:
        from .raster_reader import geo_keys, geo_transform
        with tifffile.TiffFile(_tiff_open_target(filepath)) as tif:
            tags = tif.pages[0].tags
            keys = geo_keys(tags)
            transform = geo_transform(tags, keys)
            if transform:
                # Resolve the CRS through wkt_for_epsg (pyproj / table / UTM formula)
                # instead of the old EPSG:4326-only lookup, which left every
                # projected raster without a .prj sidecar.
                return transform, geotiff_crs(keys)[1]
    except Exception as e:
        logging.warning(f"Failed to read GeoTIFF transform for {filepath}: {e}")
        if strict:
            raise
        
    return None, None


def pixel_to_geo(points, transform):
    """
    Convert list of (col, row) pixel coordinates to (x_geo, y_geo).
    """
    if not points:
        return []
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(-1, 2)
    cols = pts[:, 0]
    rows = pts[:, 1]
    x_geo = transform[0] + cols * transform[1] + rows * transform[2]
    y_geo = transform[3] + cols * transform[4] + rows * transform[5]
    return list(zip(x_geo.tolist(), y_geo.tolist()))


def geo_to_pixel(points, transform):
    """
    Convert list of (x_geo, y_geo) geographic coordinates to (col, row) pixel coordinates.
    """
    det = transform[1] * transform[5] - transform[2] * transform[4]
    if det == 0 or not points:
        return []
    
    inv_transform = [
        (transform[0] * transform[5] - transform[3] * transform[2]) / -det,
        transform[5] / det,
        -transform[2] / det,
        (transform[3] * transform[1] - transform[0] * transform[4]) / -det,
        -transform[4] / det,
        transform[1] / det
    ]
    
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(-1, 2)
    x = pts[:, 0]
    y = pts[:, 1]
    col = inv_transform[0] + x * inv_transform[1] + y * inv_transform[2]
    row = inv_transform[3] + x * inv_transform[4] + y * inv_transform[5]
    return list(zip(col.tolist(), row.tolist()))


def _convert_exifread_gps(value, ref):
    if not value or not ref: return None
    try:
        d = float(value.values[0].num) / max(1, float(value.values[0].den))
        m = float(value.values[1].num) / max(1, float(value.values[1].den))
        s = float(value.values[2].num) / max(1, float(value.values[2].den))
        deg = d + (m / 60.0) + (s / 3600.0)
        if ref.values in ('S', 'W'):
            deg = -deg
        return deg
    except Exception:
        return None

def estimate_transform_from_exif(filepath, image_w, image_h):
    """
    Estimate affine transform for non-georeferenced images with EXIF GPS data.

    Uses GPS lat/lon as image centre, altitude + focal length + sensor width
    to compute GSD, and flight yaw for rotation.

    Returns (transform_list, WGS84_WKT) or (None, None) if data is insufficient.
    """
    try:
        lat = lon = alt = focal_length = sensor_width = yaw = None
        
        # 1. Try exiftool first (best coverage for DJI drone metadata)
        exif_dict = get_exif_data_exiftool_multiple([filepath])
        if exif_dict:
            abs_fp = os.path.abspath(filepath)
            exif = exif_dict.get(abs_fp) or next(iter(exif_dict.values()), None)
            if exif:
                lat = exif.get('GPSLatitude')
                lon = exif.get('GPSLongitude')
                alt = exif.get('RelativeAltitude') or exif.get('GPSAltitude')
                focal_length = exif.get('FocalLength')
                sensor_width = exif.get('SensorWidth')
                if not sensor_width:
                    fl35 = exif.get('FocalLengthIn35mmFormat')
                    if fl35 and focal_length:
                        sensor_width = (float(focal_length) / float(fl35)) * 36.0
                yaw = exif.get('FlightYawDegree') or exif.get('GimbalYawDegree')
                
        # 2. Pure-Python Fallback (exifread + XMP regex) if exiftool failed/missing
        if lat is None or lon is None or alt is None:
            import exifread, re
            logging.getLogger("exifread").setLevel(logging.ERROR)
            with open(filepath, 'rb') as f:
                tags = exifread.process_file(f, details=False)
                
            lat = _convert_exifread_gps(tags.get('GPS GPSLatitude'), tags.get('GPS GPSLatitudeRef'))
            lon = _convert_exifread_gps(tags.get('GPS GPSLongitude'), tags.get('GPS GPSLongitudeRef'))
            
            alt_tag = tags.get('GPS GPSAltitude')
            if alt_tag:
                try:
                    alt = float(alt_tag.values[0].num) / max(1, float(alt_tag.values[0].den))
                except Exception: pass
                
            fl_tag = tags.get('EXIF FocalLength')
            if fl_tag:
                try:
                    focal_length = float(fl_tag.values[0].num) / max(1, float(fl_tag.values[0].den))
                except Exception: pass
                
            fl35_tag = tags.get('EXIF FocalLengthIn35mmFilm')
            if fl35_tag and focal_length:
                try:
                    sensor_width = (float(focal_length) / float(fl35_tag.values[0])) * 36.0
                except Exception: pass
                
            # Regex scan for DJI XMP Yaw
            try:
                with open(filepath, 'rb') as f:
                    content = f.read(100000) # XMP is usually near the start
                match = re.search(br'FlightYawDegree="([^"]+)"', content) or re.search(br'GimbalYawDegree="([^"]+)"', content)
                if match:
                    yaw = float(match.group(1))
            except Exception: pass

        if lat is None or lon is None or alt is None:
            return None, None

        # Ensure numeric
        lat, lon, alt = float(lat), float(lon), float(alt)
        if alt <= 0:
            alt = 50.0 # Fallback default altitude in meters if <= 0

        if focal_length is None or sensor_width is None:
            return None, None
            
        focal_length = float(focal_length)
        sensor_width = float(sensor_width)
        if focal_length <= 0 or sensor_width <= 0:
            return None, None

        yaw = float(yaw) if yaw is not None else 0.0

        # GSD in metres/pixel
        gsd = (alt * sensor_width) / (focal_length * image_w)

        # Degrees per pixel
        deg_lat_per_pixel = gsd / 111320.0
        deg_lon_per_pixel = gsd / (111320.0 * math.cos(math.radians(lat)))

        yaw_rad = math.radians(yaw)
        cos_y = math.cos(yaw_rad)
        sin_y = math.sin(yaw_rad)

        # Affine coefficients (pixel → geo, Y positive up but row increases down)
        a = deg_lon_per_pixel * cos_y
        b = deg_lon_per_pixel * sin_y
        d = deg_lat_per_pixel * sin_y
        e = -deg_lat_per_pixel * cos_y

        # Origin so that image centre maps to (lon, lat)
        cx, cy = image_w / 2.0, image_h / 2.0
        origin_x = lon - (a * cx + b * cy)
        origin_y = lat - (d * cx + e * cy)

        transform = [origin_x, a, b, origin_y, d, e]
        return transform, WGS84_WKT

    except Exception as e:
        logging.warning(f"EXIF estimation failed for {filepath}: {e}")
        return None, None


def get_ax_transform_matrix(ax, raw_w, raw_h):
    """
    Returns (M, out_w, out_h) where M is a 3x3 matrix mapping RAW pixel coordinates
    to MODIFIED (.ax) pixel coordinates.
    """
    M = np.eye(3, dtype=np.float64)
    if not ax or not isinstance(ax, dict):
        return M, raw_w, raw_h

    cur_w, cur_h = float(raw_w), float(raw_h)

    # 1. Rotate & Crop Order Detection
    rot = int(ax.get("rotate", 0)) if ax.get("rotate_enabled", True) else 0
    if rot not in (90, 180, 270):
        rot = 0

    crop_enabled = bool(ax.get("crop_enabled", True))
    crop_rect_raw = ax.get("crop_rect")
    crop_ref_raw = ax.get("crop_rect_ref_size")

    def _parse_ref(ref_obj, default_w, default_h):
        if isinstance(ref_obj, dict):
            w = ref_obj.get("w") or ref_obj.get("width") or default_w
            h = ref_obj.get("h") or ref_obj.get("height") or default_h
            return float(w), float(h)
        elif isinstance(ref_obj, (list, tuple)) and len(ref_obj) >= 2:
            return float(ref_obj[0]), float(ref_obj[1])
        return float(default_w), float(default_h)

    def _parse_crop(crop_obj):
        if isinstance(crop_obj, dict):
            x = crop_obj.get("x", 0)
            y = crop_obj.get("y", 0)
            w = crop_obj.get("width") if "width" in crop_obj else crop_obj.get("w")
            h = crop_obj.get("height") if "height" in crop_obj else crop_obj.get("h")
            if w is not None and h is not None:
                return float(x), float(y), float(w), float(h)
        elif isinstance(crop_obj, (list, tuple)) and len(crop_obj) >= 4:
            return float(crop_obj[0]), float(crop_obj[1]), float(crop_obj[2]), float(crop_obj[3])
        return None

    rotated_w, rotated_h = (cur_h, cur_w) if rot in (90, 270) else (cur_w, cur_h)

    do_rotate_first = True  # Default
    if crop_rect_raw and rot:
        # Prefer the app's explicit signal when present (matches utils._infer_crop_basis):
        # "pre_rotate" => crop was drawn before rotate (crop first); "after_rotate" => rotate first.
        basis = str(ax.get("crop_rect_basis", "")).strip().lower()
        if basis == "pre_rotate":
            do_rotate_first = False
        elif basis == "after_rotate":
            do_rotate_first = True
        else:
            ref_w, ref_h = _parse_ref(crop_ref_raw, cur_w, cur_h)
            if (int(round(ref_w)), int(round(ref_h))) == (int(round(cur_w)), int(round(cur_h))):
                do_rotate_first = False
            elif (int(round(ref_w)), int(round(ref_h))) == (int(round(rotated_w)), int(round(rotated_h))):
                do_rotate_first = True

    def apply_rotate():
        nonlocal M, cur_w, cur_h
        if rot == 90:
            R = np.array([[0.0, -1.0, cur_h - 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            cur_w, cur_h = cur_h, cur_w
        elif rot == 180:
            R = np.array([[-1.0, 0.0, cur_w - 1.0], [0.0, -1.0, cur_h - 1.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        elif rot == 270:
            R = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, cur_w - 1.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            cur_w, cur_h = cur_h, cur_w
        else:
            R = np.eye(3, dtype=np.float64)
        M = R @ M

    def apply_crop():
        nonlocal M, cur_w, cur_h
        if not crop_enabled or not crop_rect_raw:
            return
        parsed = _parse_crop(crop_rect_raw)
        if not parsed:
            return
        cx, cy, cw, ch = parsed
        ref_w, ref_h = _parse_ref(crop_ref_raw, cur_w, cur_h)
        ref_w = max(1.0, ref_w)
        ref_h = max(1.0, ref_h)

        sx = cur_w / ref_w
        sy = cur_h / ref_h

        x = cx * sx
        y = cy * sy
        w = cw * sx
        h = ch * sy

        C = np.array([[1.0, 0.0, -x], [0.0, 1.0, -y], [0.0, 0.0, 1.0]], dtype=np.float64)
        M = C @ M
        cur_w, cur_h = max(1.0, w), max(1.0, h)

    if do_rotate_first:
        apply_rotate()
        apply_crop()
    else:
        apply_crop()
        apply_rotate()

    # 3. Resize
    resize_enabled = bool(ax.get("resize_enabled", True))
    res = ax.get("resize")
    if resize_enabled and isinstance(res, dict) and res:
        new_w = new_h = None
        if "px_w" in res or "px_h" in res:
            tw = res.get("px_w")
            th = res.get("px_h")
            if tw and th:
                new_w, new_h = float(tw), float(th)
            elif tw:
                s = float(tw) / cur_w
                new_w, new_h = float(tw), cur_h * s
            elif th:
                s = float(th) / cur_h
                new_w, new_h = cur_w * s, float(th)
        elif "scale" in res:
            sc = float(res["scale"]) / 100.0
            if sc > 0:
                new_w, new_h = cur_w * sc, cur_h * sc
        elif "width" in res or "height" in res:
            # CanoPie stores resize "width"/"height" as PERCENTAGES (see
            # apply_aux_modifications and image_editor_dialog: pct = value/100.0), NOT
            # absolute pixels. Treating them as pixels produced a wildly wrong scale.
            pw = float(res.get("width", 100.0)) / 100.0
            ph = float(res.get("height", 100.0)) / 100.0
            if pw > 0 and ph > 0:
                new_w, new_h = cur_w * pw, cur_h * ph

        if new_w and new_h and new_w > 0 and new_h > 0:
            sx = new_w / cur_w
            sy = new_h / cur_h
            if abs(sx - 1.0) > 1e-6 or abs(sy - 1.0) > 1e-6:
                S = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                M = S @ M
                cur_w, cur_h = new_w, new_h

    return M, int(round(cur_w)), int(round(cur_h))


def _raw_image_dims(filepath):
    """
    Return (raw_h, raw_w) for an image on disk, or (None, None).

    CACHED per file VERSION -- (path, mtime, size) -- not per path. A file
    can be replaced while the app runs (an exported crop copied over the
    original keeps the name); a path-only cache then kept serving the old
    size, and every reader of this one authority -- polygon basis, Inspect,
    the crown finder, shapefile export -- worked in a frame the image no
    longer has: crowns drawn on the new 1197x923 file were stored as if it
    were 6080x3420 and landed outside it. One stat() per call is cheap next
    to the decode the cache saves.
    """
    try:
        st = os.stat(filepath)
        version = (st.st_mtime_ns, st.st_size)
    except (OSError, TypeError, ValueError):
        version = None
    try:
        return _raw_image_dims_cached(filepath, version)
    except _RemoteDimsUnread:
        return None, None


class _RemoteDimsUnread(Exception):
    """A remote header could not be read, perhaps only the network: raised so
    that it is asked again next time, not remembered as an image without a size."""


_raw_image_dims.cache_clear = lambda: _raw_image_dims_cached.cache_clear()


@functools.lru_cache(maxsize=256)
def _raw_image_dims_cached(filepath, _version):
    """
    _raw_image_dims for one version of the file (`_version` is only the key).

    CACHED. This is called PER FEATURE during shapefile import whenever the target
    image has no recorded ``ref_size`` (polygon_manager's per-feature fallback).
    Uncached, that path opens the TIFF for every feature -- and for a non-TIFF,
    or on any tifffile error, falls through to ``cv2.imread``, i.e. a FULL
    IMAGE DECODE per feature. That is the difference between a one-second
    import and an unusable one.

    BAND-FIRST SAFE. `tif.pages[0].shape[:2]` is WRONG for planar-separate /
    band-first rasters: an AVIRIS-style stack with 7 bands has
    ``series[0].shape == (7, H, W)`` and ``axes == 'SYX'``, so pages[0].shape[:2]
    yields ``(7, H)`` — i.e. a "height" of 7. Downstream that made
    ``out_h`` 7 and scaled every polygon's Y by ``7/ref_h`` (~0.004), collapsing
    exported shapes into a sliver at the top of the image.

    Resolve Y/X through the series axes (same approach as
    ``ProjectTab._image_dims_only``), falling back to the page shape and then cv2.
    """
    ext = os.path.splitext(filepath)[1].lower()
    from .remote_tiles import is_tile_pointer
    if is_tile_pointer(filepath):
        try:
            from .remote_tiles import georef
            return georef(filepath)[2]
        except Exception:
            raise _RemoteDimsUnread(filepath) from None
    if ext in ('.tif', '.tiff', '.cogref'):
        try:
            with tifffile.TiffFile(_tiff_open_target(filepath)) as tif:
                ser = tif.series[0]
                shape = tuple(ser.shape)
                axes = (getattr(ser, "axes", "") or "")
                if 'Y' in axes and 'X' in axes and len(axes) == len(shape):
                    return int(shape[axes.index('Y')]), int(shape[axes.index('X')])
                pshape = tif.pages[0].shape
                if len(pshape) >= 3 and pshape[0] <= 4 and pshape[1] > 4:
                    # Band-first single page, e.g. (C, H, W).
                    return int(pshape[1]), int(pshape[2])
                if len(pshape) >= 2:
                    return int(pshape[0]), int(pshape[1])
        except Exception:
            pass
    if ext == '.cogref':
        raise _RemoteDimsUnread(filepath)
    if ext not in ('.tif', '.tiff'):
        # A photo tells its size in its header: decoding it for that took 4 s for a 128 MP JPEG, in the interface.
        # (Its pixels as they are stored: the rotation some cameras ask for in the EXIF is not applied to any image here.)
        try:
            from PIL import Image
            with Image.open(filepath) as im:
                return int(im.size[1]), int(im.size[0])
        except Exception:
            pass
    try:
        import cv2
        img = cv2.imread(filepath, cv2.IMREAD_UNCHANGED)
        if img is not None:
            return int(img.shape[0]), int(img.shape[1])
    except Exception:
        pass
    return None, None


def _sanitize_dbf_value(v):
    """
    Coerce a process_polygon stat value into something write_dbf can type (bool/int/
    float/str/None) — CSV rows can carry numpy scalars, dicts (e.g. class-count
    breakdowns), arrays, etc. that DBF has no native representation for.
    """
    import numpy as _np
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, _np.integer):
        return int(v)
    if isinstance(v, _np.floating):
        return float(v)
    if isinstance(v, dict):
        return " ".join(f"{k}:{val}" for k, val in v.items())
    if isinstance(v, (list, tuple, set, _np.ndarray)):
        try:
            seq = list(v)
        except Exception:
            return str(v)
        return f"[{len(seq)} values]" if len(seq) > 20 else " ".join(str(x) for x in seq)
    return str(v)


def json_polygons_to_features(all_polygons, project_folder,
                               get_image_filepath_fn=None, get_gps_fn=None,
                               get_ax_path_fn=None, stats_lookup=None):
    """
    Convert CanoPie's ``all_polygons`` dict to a flat feature list for
    ``write_shapefile()``.

    Parameters
    ----------
    all_polygons : dict
        Structure: all_polygons[group_name][filepath] = polygon_data_dict
        Each polygon_data_dict has: points, name, root, type, coord_space,
        image_ref_size, coordinates.
    project_folder : str
        Project folder path. Used both for resolving relative image paths and, when
        ``get_ax_path_fn`` is not given, for locating the per-image ``.ax`` sidecar
        (CanoPie writes ``.ax`` files into the project folder, NOT next to the image).
    get_image_filepath_fn : callable, optional
        Not used currently; reserved for future image path resolution.
    get_gps_fn : callable, optional
        Not used currently; reserved for future GPS lookup.
    get_ax_path_fn : callable, optional
        ``filepath -> ax_path`` resolver (pass ``ProjectTab._ax_path_for``). This is the
        single source of truth for where the ``.ax`` lives (project folder if saved,
        else a temp cache, else a legacy image-sidecar). Without it the crop/rotate/resize
        modifications cannot be undone and shapes are misplaced for edited images.
    stats_lookup : dict, optional
        ``(group_name, filepath) -> list[record]`` — the SAME per-shape statistics
        CSV export computes (see ``ProjectTab.compute_shapefile_stats``, which calls
        ``process_polygon`` directly, the canonical implementation CSV export itself
        uses), with those of all bands in one record (``one_record_per_shape``). When given:
          - a 'polygon' shape's single record (if any) is merged into its feature's
            properties;
          - a 'point' shape's list of records (there is one PER independently
            measured point) each becomes its OWN Point feature, located at that
            row's own "Centroid X"/"Centroid Y" — which is already in the same
            export/.ax-frame pixel space this function maps through M_inv, so no
            separate bounds/mask re-checking is needed;
          - a shape whose key maps to an EMPTY row list (process_polygon found
            nothing exportable — e.g. fully masked, or out of image bounds) is
            SKIPPED entirely, so the shapefile never carries a stats-less feature
            that the CSV wouldn't have a row for either.
        When ``None``, stats aren't attached (a shapefile with just identity
        properties is written — including the point-type fix below, which is not
        gated on stats being requested).

    Returns
    -------
    (features_list, crs_wkt, warnings_list)
    """
    features_list = []
    warnings_list = []
    global_crs = None

    def _resolve_ax_path(image_fp):
        """Find the .ax for this image, mirroring ProjectTab._ax_path_for.
        Order: explicit resolver -> project_folder/<base>.ax -> image-sidecar."""
        base = os.path.splitext(os.path.basename(image_fp))[0] + ".ax"
        candidates = []
        if callable(get_ax_path_fn):
            try:
                p = get_ax_path_fn(image_fp)
                if p:
                    candidates.append(p)
            except Exception:
                pass
        if project_folder:
            candidates.append(os.path.join(project_folder, base))
        candidates.append(os.path.splitext(image_fp)[0] + ".ax")  # legacy sidecar
        for c in candidates:
            try:
                if c and os.path.exists(c):
                    return c
            except Exception:
                continue
        return candidates[0] if candidates else (os.path.splitext(image_fp)[0] + ".ax")

    # Cache transforms per image filepath to avoid re-reading the same raster
    _transform_cache = {}

    # The names of this run's statistics, whole and as a table cuts them. Also without the band, as older shapefiles have
    # them: beside R_Mean, an old `Mean` would be read as a new one
    measured = set().union(*(r for records in (stats_lookup or {}).values() for r in records or ()))
    if measured:
        ends = Counter(k.split("_", n)[n] for k in measured if not k.startswith("prop_") for n in range(1, 1 + k.count("_")))
        measured |= {"Channel"} | {k for k in ends if ends[k] > 1}
    measured |= {_dbf_safe_fieldname(k, set()) for k in measured}

    try:
        for group_name, by_filepath in all_polygons.items():
            if not isinstance(by_filepath, dict):
                continue

            for filepath, polygon_data in by_filepath.items():
                if not isinstance(polygon_data, dict):
                    continue

                points = polygon_data.get('points', [])
                if not points:
                    continue

                ref_size = polygon_data.get('image_ref_size', {})
                ref_w = float(ref_size.get('w', 0) or ref_size.get('width', 0))
                ref_h = float(ref_size.get('h', 0) or ref_size.get('height', 0))
                if ref_w <= 0 or ref_h <= 0:
                    warnings_list.append(
                        f"Missing image_ref_size for polygon "
                        f"'{group_name}' on '{os.path.basename(filepath)}' — skipped."
                    )
                    continue

                # --- get / cache transform for this image ------------------
                norm_fp = os.path.normpath(filepath)
                if norm_fp not in _transform_cache:
                    transform, crs = None, None

                    # Get RAW dims for ax transform (band-first safe — see
                    # _raw_image_dims; using pages[0].shape[:2] here reported a
                    # height of 7 for 7-band planar stacks and flattened every
                    # exported shape).
                    raw_w = raw_h = None
                    if os.path.isfile(norm_fp):
                        raw_h, raw_w = _raw_image_dims(norm_fp)

                    if os.path.isfile(norm_fp):
                        transform, crs = get_geotiff_transform(norm_fp)

                    georef_method = "geotiff" if transform else None

                    if not transform and os.path.isfile(norm_fp):
                        if raw_w and raw_h:
                            transform, crs = estimate_transform_from_exif(norm_fp, raw_w, raw_h)
                        else:
                            transform, crs = estimate_transform_from_exif(norm_fp, ref_w, ref_h)
                        if transform:
                            georef_method = "exif"

                    if transform and not crs:
                        # A .prj cannot be written without a CRS, and a GIS then has
                        # to guess — which silently mislocates projected (metre) data.
                        # Never let that pass unreported.
                        _epsg = epsg_from_geotiff(norm_fp) if os.path.isfile(norm_fp) else None
                        if _epsg:
                            warnings_list.append(
                                f"'{os.path.basename(filepath)}': CRS EPSG:{_epsg} could not be "
                                "converted to WKT, so no .prj was written — assign EPSG:"
                                f"{_epsg} manually in your GIS (installing 'pyproj' fixes this)."
                            )
                        else:
                            warnings_list.append(
                                f"'{os.path.basename(filepath)}': georeferenced but the CRS is "
                                "undeclared, so no .prj was written — set the layer CRS manually."
                            )

                    if not transform:
                        georef_method = "none"
                        warnings_list.append(
                            f"No georeferencing for "
                            f"'{os.path.basename(filepath)}' — using pixel coords."
                        )
                        
                    # Handle .ax modifications for correct pixel coordinates.
                    # NOTE: CanoPie stores .ax in the PROJECT FOLDER (not next to the image),
                    # so resolve via _resolve_ax_path — otherwise crop/resize/rotate is never
                    # undone and shapes land in the wrong place for edited images.
                    ax_path = _resolve_ax_path(norm_fp)
                    M_inv = np.eye(3, dtype=np.float64)
                    out_w = out_h = None
                    if raw_w and raw_h and os.path.exists(ax_path):
                        try:
                            import json
                            with open(ax_path, 'r', encoding='utf-8') as f:
                                ax_data = json.load(f)
                            M, out_w, out_h = get_ax_transform_matrix(ax_data, raw_w, raw_h)
                            M_inv = np.linalg.inv(M)
                        except Exception as e:
                            logging.warning(f"Failed to apply .ax transform for {norm_fp}: {e}")

                    _transform_cache[norm_fp] = (transform, crs, georef_method, M_inv, out_w, out_h)
                else:
                    transform, crs, georef_method, M_inv, out_w, out_h = _transform_cache[norm_fp]

                if crs and not global_crs:
                    global_crs = crs

                extraction_type = str(polygon_data.get('type', 'polygon')).lower()

                # Statistics are STRICTLY ADDITIVE. Geometry export must never depend on
                # them succeeding — an earlier version skipped any shape whose stats
                # lookup came back empty, which silently produced an EMPTY shapefile
                # whenever stats computation failed or returned nothing.
                rows = list((stats_lookup or {}).get((group_name, filepath)) or [])

                root_val = polygon_data.get('root', '')
                coords = polygon_data.get('coordinates', {}) or {}

                def _base_props(name_val, type_val):
                    p = OrderedDict()
                    p['group'] = str(group_name)[:254]
                    p['name'] = str(name_val)[:254]
                    p['root'] = str(root_val)[:50]
                    p['filename'] = str(os.path.basename(filepath))[:254]
                    p['type'] = str(type_val)[:50]
                    p['georef'] = str(georef_method)[:20]
                    p['gps_lat'] = float(coords.get('latitude') or 0.0)
                    p['gps_lon'] = float(coords.get('longitude') or 0.0)
                    return p

                def _with_values(props, record):
                    """The polygon's own attributes, then the statistics of this run. An attribute with the name of one
                    came with a shapefile of CanoPie that was imported: it is the number of another image."""
                    own = {k: v for k, v in (polygon_data.get('properties') or {}).items() if k not in measured}
                    for k, v in {**own, **record}.items():
                        if k not in props and k != '_point':
                            props[k] = _sanitize_dbf_value(v)
                    return props

                def _stored_to_export(p):
                    """
                    Stored point -> .ax/export pixel frame. This is the ONE coordinate
                    derivation used for every geometry in this function (points and
                    polygon rings alike).

                    Do NOT substitute a CSV row's "Centroid X/Y" here: those are produced
                    by a different code path (`_points_to_export_frame` against the actual
                    export image shape) and are floored to whole pixels, whereas out_w/out_h
                    come from this module's own independent `get_ax_transform_matrix`.
                    Mixing the two put points in the wrong place.
                    """
                    x, y = float(p[0]), float(p[1])
                    if ref_w > 0 and ref_h > 0 and out_w and out_h and \
                            (abs(ref_w - out_w) > 1.0 or abs(ref_h - out_h) > 1.0):
                        x *= (out_w / ref_w)
                        y *= (out_h / ref_h)
                    return x, y

                # ---------------------------------------------------------- #
                # POINT shapes: one stored polygon_data entry can hold MANY
                # independently-measured points (a "point set"). Each is its own
                # shape with its own location and — where matchable — its own CSV
                # row. The original code strung ALL of a point set's coordinates
                # into a single closed "polygon" ring, fabricating a shape with no
                # relation to what was actually drawn. Geometry always comes from
                # the stored points, exactly as the polygon path does.
                # ---------------------------------------------------------- #
                if extraction_type == 'point':
                    export_pts = [_stored_to_export(p) for p in points]

                    # Each record tells which of the stored points is its own: those beside the image have none. (Where they
                    # do not tell it, and are not as many as the points, no point gets one: it could be another's.)
                    whose = range(len(rows)) if len(rows) == len(export_pts) else [None] * len(rows)
                    record_of = {r.get('_point', i): {k: v for k, v in r.items() if k not in ('Centroid X', 'Centroid Y')}
                                 for i, r in zip(whose, rows)}

                    for i, (ex, ey) in enumerate(export_pts):
                        pt_mod = np.array([ex, ey, 1.0], dtype=np.float64)
                        pt_raw = M_inv @ pt_mod
                        px, py = float(pt_raw[0]), float(pt_raw[1])
                        geo_pt = pixel_to_geo([(px, py)], transform)[0] if transform else (px, py)

                        props = _with_values(_base_props(polygon_data.get('name', group_name), 'point'), record_of.get(i, {}))
                        features_list.append({'geometry': [geo_pt], 'properties': props,
                                              'crs_wkt': crs if transform else None})
                    continue

                # ---------------------------------------------------------- #
                # POLYGON shapes: unchanged ring geometry, plus its stats row
                # (normally exactly one) merged into the properties.
                # ---------------------------------------------------------- #
                pixel_pts = []
                for p in points:
                    x, y = _stored_to_export(p)
                    pt_mod = np.array([x, y, 1.0], dtype=np.float64)
                    pt_raw = M_inv @ pt_mod
                    pixel_pts.append((float(pt_raw[0]), float(pt_raw[1])))

                if transform:
                    geo_points = pixel_to_geo(pixel_pts, transform)
                else:
                    # Keep raw pixel coordinates
                    geo_points = pixel_pts

                # Ensure polygon ring is closed
                if geo_points and geo_points[0] != geo_points[-1]:
                    geo_points.append(geo_points[0])

                props = _with_values(_base_props(polygon_data.get('name', group_name), extraction_type), rows[0] if rows else {})

                features_list.append({
                    'geometry': geo_points,
                    'properties': props,
                    'crs_wkt': crs if transform else None,
                })

    except Exception as e:
        logging.warning(f"Error converting polygons to features: {e}")
        warnings_list.append(f"Conversion error: {e}")

    # A shapefile carries ONE .prj, so features from rasters in different CRSs
    # cannot share a file. Report it here; group_features_by_crs() is what
    # actually splits them.
    _groups = group_features_by_crs(features_list)
    if len(_groups) > 1:
        _labels = ", ".join(f"{lbl} ({len(fs)} feature(s))"
                            for lbl, (_w, fs) in _groups.items())
        warnings_list.append(
            "Features span MORE THAN ONE coordinate reference system and were "
            f"written to separate shapefiles: {_labels}. A single .shp can only "
            "carry one .prj, so merging them would have silently mislocated "
            "every feature outside the first CRS.")

    return features_list, global_crs, warnings_list


def write_feature_collection(features, output_stem, field_order=None):
    """Write `features` as however many shapefiles ESRI's format actually requires.

    A .shp is homogeneous in BOTH respects that matter here:
      * one geometry type per file (Point vs Polygon), and
      * one CRS per file (there is exactly one .prj).

    Callers used to handle only the first of those, splitting Point/Polygon but
    writing every CRS into one file with a single .prj -- see
    `group_features_by_crs` for what that did to the coordinates. This is the
    single place both export paths (CSV export and the Polygon Manager) now go
    through, so the two cannot drift apart again.

    Naming: the dominant CRS group keeps the plain stem, so the common
    single-CRS case is unchanged (`export.shp`, or `export_points.shp` /
    `export_polygons.shp` when both geometry types are present). Additional CRS
    groups get a `_<label>` suffix (`export_EPSG32621_polygons.shp`,
    `export_pixel_polygons.shp`).

    Returns
    -------
    (written_paths, notes)
    """
    written, notes = [], []
    groups = group_features_by_crs(features)
    if not groups:
        return written, notes

    # Largest group keeps the unsuffixed name -- it is what the user thinks of
    # as "the" output, and suffixing it would break existing workflows.
    ordered = sorted(groups.items(), key=lambda kv: -len(kv[1][1]))

    for gi, (label, (crs_wkt, feats)) in enumerate(ordered):
        stem = output_stem if gi == 0 else f"{output_stem}_{label}"
        if crs_wkt is None and feats:
            notes.append(
                f"{len(feats)} feature(s) had no georeferencing and carry RAW PIXEL "
                f"coordinates; written to '{os.path.basename(stem)}' with no .prj. "
                "Do not overlay these on a map -- they are image coordinates.")

        pts = [f for f in feats if f['properties'].get('type') == 'point']
        pgs = [f for f in feats if f['properties'].get('type') != 'point']

        for feats_sub, suffix, shape_type in ((pgs, "_polygons", 5), (pts, "_points", 1)):
            if not feats_sub:
                continue
            # Only disambiguate by geometry when both kinds are present.
            sub_stem = stem + suffix if (pts and pgs) else stem
            said = write_shapefile(feats_sub, sub_stem, crs_wkt=crs_wkt,
                                   shape_type=shape_type,
                                   legend_path=sub_stem + "_fields.csv",
                                   field_order=field_order)
            written.append(sub_stem + ".shp")
            if said:
                notes.append(f"'{os.path.basename(sub_stem)}.shp' {said}")

    return written, notes


@functools.lru_cache(maxsize=128)
def crs_label(crs_wkt):
    """Short, filename-safe label for a CRS, used to name per-CRS output files.

    Prefers the authority code (`UTM20N` reads better than a WKT hash); falls
    back to the projection name, then to a stable digest so two different
    unnamed CRSs never collide into one filename.
    """
    if not crs_wkt:
        return "pixel"
    try:
        import pyproj
        crs = pyproj.CRS.from_wkt(crs_wkt)
        code = crs.to_epsg()
        if code:
            return f"EPSG{int(code)}"
    except Exception:
        pass
    m = re.search(r'(?:PROJCS|PROJCRS|GEOGCS|GEOGCRS)\["([^"]+)"', crs_wkt or "")
    if m:
        safe = re.sub(r'[^A-Za-z0-9]+', '_', m.group(1)).strip('_')
        if safe:
            return safe[:40]
    return "CRS_" + hashlib.md5((crs_wkt or "").encode("utf-8")).hexdigest()[:8]


def group_features_by_crs(features):
    """Split `features` into one bucket per coordinate reference system.

    ESRI shapefiles are single-CRS by definition -- there is exactly one .prj
    per .shp. Before this existed, `json_polygons_to_features` returned only
    the FIRST CRS it encountered and every caller wrote all features into one
    file with that single .prj, so:

      * a project mixing UTM zones (or any two CRSs) placed every feature
        outside the first zone hundreds of kilometres from where it belongs;
      * a raster with NO georeferencing falls back to RAW PIXEL coordinates
        (10, 10), which then landed next to the projection's origin -- for
        UTM, in the ocean off West Africa -- inside a file claiming metres;
      * an EXIF-estimated transform yields WGS84 DEGREES, which mixed into a
        metre-based file the same way.

    All three presented identically to the user: "QGIS shows my shapefile in a
    very different coordinate system".

    Returns
    -------
    OrderedDict[label -> (crs_wkt, [features])]
        `label` is filename-safe (see `crs_label`); un-georeferenced features
        group under "pixel" with a crs_wkt of None, so the caller writes them
        without a .prj rather than mislabelling them.
    """
    groups = OrderedDict()
    for feat in (features or []):
        wkt = feat.get('crs_wkt')
        label = crs_label(wkt)
        if label not in groups:
            groups[label] = (wkt, [])
        groups[label][1].append(feat)
    return groups


# ============================================================================
# Binary Shapefile & DBF Readers (Zero-Dependency Inverse Path)
# ============================================================================

def parse_crs_from_prj(prj_path):
    """
    Parse Coordinate Reference System (CRS) from a shapefile's .prj sidecar.
    Returns (wkt_string, pyproj_crs_or_None).
    """
    if not prj_path or not os.path.exists(prj_path):
        return None, None
    try:
        with open(prj_path, 'r', encoding='utf-8', errors='ignore') as f:
            wkt_str = f.read().strip()
        if not wkt_str:
            return None, None
        crs_obj = None
        try:
            import pyproj
            crs_obj = pyproj.CRS.from_user_input(wkt_str)
        except Exception:
            pass
        return wkt_str, crs_obj
    except Exception as e:
        logging.warning("Failed to parse CRS from %s: %s", prj_path, e)
        return None, None


def read_dbf(dbf_path, encoding='cp1252', legend_path=None):
    """
    Pure-Python binary dBASE III / IV reader using standard library struct.
    Reads field descriptors and records, optionally mapping 10-char truncated
    field names back to original full names using an accompanying _fields.csv.

    Returns
    -------
    list of OrderedDict
        Record dictionaries: [{'field_name': value, ...}, ...]
    """
    if not os.path.exists(dbf_path):
        return []

    # Check for accompanying field legend CSV produced by write_shapefile
    legend_map = {}
    if legend_path is None:
        cand_legend = os.path.splitext(dbf_path)[0] + "_fields.csv"
        if os.path.exists(cand_legend):
            legend_path = cand_legend

    if legend_path and os.path.exists(legend_path):
        try:
            with open(legend_path, 'r', encoding='utf-8', errors='ignore') as lf:
                reader = csv.DictReader(lf)
                for row in reader:
                    if 'dbf_field' in row and 'original_name' in row:
                        legend_map[row['dbf_field']] = row['original_name']
        except Exception as e:
            logging.debug("Could not load DBF legend CSV: %s", e)

    records = []
    try:
        with open(dbf_path, 'rb') as f:
            header = f.read(32)
            if len(header) < 32:
                return []

            num_records, header_len, record_len = struct.unpack('<IHH', header[4:12])

            fields = []
            while True:
                b = f.read(1)
                if not b or b == b'\x0D':
                    break
                field_bytes = b + f.read(31)
                if len(field_bytes) < 32:
                    break
                raw_name = field_bytes[:11].split(b'\x00')[0]
                try:
                    name = raw_name.decode('ascii', errors='ignore').strip()
                except Exception:
                    name = f"FIELD_{len(fields)+1}"
                typ = chr(field_bytes[11])
                length = field_bytes[16]
                dec = field_bytes[17]
                fields.append((name, typ, length, dec))

            f.seek(header_len)

            for _ in range(num_records):
                rec_buf = f.read(record_len)
                if len(rec_buf) < record_len:
                    break
                if rec_buf[0:1] == b'*':  # Deleted record marker
                    continue

                row = OrderedDict()
                offset = 1  # Skip 1-byte deletion flag
                for dbf_name, typ, length, dec in fields:
                    val_bytes = rec_buf[offset:offset + length]
                    offset += length
                    try:
                        val_str = val_bytes.decode(encoding, errors='replace').strip()
                    except Exception:
                        val_str = val_bytes.decode('ascii', errors='ignore').strip()

                    if not val_str or val_str == '*':
                        val = None
                    elif typ in ('N', 'I'):
                        if dec == 0:
                            try:
                                val = int(val_str)
                            except ValueError:
                                try:
                                    val = float(val_str)
                                except ValueError:
                                    val = None
                        else:
                            try:
                                val = float(val_str)
                            except ValueError:
                                val = None
                    elif typ == 'F':
                        try:
                            val = float(val_str)
                        except ValueError:
                            val = None
                    elif typ == 'L':
                        val = True if val_str.upper() in ('T', 'Y', '1') else (False if val_str.upper() in ('F', 'N', '0') else None)
                    elif typ == 'D':
                        val = val_str if len(val_str) == 8 else val_str
                    else:
                        val = val_str

                    real_name = legend_map.get(dbf_name, dbf_name)
                    row[real_name] = val

                records.append(row)
    except Exception as e:
        logging.warning("Error reading DBF %s: %s", dbf_path, e)

    return records


def read_shapefile(shp_path, dbf_path=None, encoding='cp1252'):
    """
    Pure-Python binary Shapefile (.shp) reader using struct.
    Supports Point (1), PolyLine (3), Polygon (5), MultiPoint (8), and Null (0).

    Returns
    -------
    list of dict
        [
            {
                'geometry': [(x, y), ...],
                'parts': [[(x, y), ...], ...],  # List of rings / sub-parts
                'shape_type': int,
                'bbox': (xmin, ymin, xmax, ymax),
                'properties': OrderedDict(...)
            },
            ...
        ]
    """
    stem = os.path.splitext(shp_path)[0]
    shp_file = stem + ".shp"
    if not os.path.exists(shp_file):
        shp_file = shp_path
    if not os.path.exists(shp_file):
        raise FileNotFoundError(f"Shapefile not found: {shp_path}")

    actual_dbf = dbf_path or (stem + ".dbf")
    dbf_records = read_dbf(actual_dbf, encoding=encoding) if os.path.exists(actual_dbf) else []

    features = []
    try:
        with open(shp_file, 'rb') as f:
            header = f.read(100)
            if len(header) < 100:
                return []
            file_code, _, _, _, _, _, file_length_words = struct.unpack('>7i', header[:28])
            if file_code != 9994:
                raise ValueError(f"Invalid Shapefile header code: {file_code} (expected 9994)")

            version, global_shape_type = struct.unpack('<2i', header[28:36])

            rec_idx = 0
            while True:
                hdr_bytes = f.read(8)
                if not hdr_bytes or len(hdr_bytes) < 8:
                    break
                rec_num, content_words = struct.unpack('>2i', hdr_bytes)
                content_bytes = content_words * 2
                data = f.read(content_bytes)
                if len(data) < content_bytes or len(data) < 4:
                    break

                shape_type = struct.unpack('<i', data[:4])[0]
                geom = []
                parts_list = []
                bbox = None

                if shape_type == 0:  # Null
                    geom = []
                elif shape_type == 1:  # Point
                    if len(data) >= 20:
                        x, y = struct.unpack('<2d', data[4:20])
                        geom = [(x, y)]
                        parts_list = [geom]
                        bbox = (x, y, x, y)
                elif shape_type in (3, 5):  # PolyLine (3) or Polygon (5)
                    if len(data) >= 44:
                        xmin, ymin, xmax, ymax = struct.unpack('<4d', data[4:36])
                        num_parts, num_points = struct.unpack('<2i', data[36:44])
                        bbox = (xmin, ymin, xmax, ymax)

                        parts_offset = 44
                        parts_size = 4 * num_parts
                        if len(data) >= parts_offset + parts_size + 16 * num_points:
                            parts_indices = list(struct.unpack(f'<{num_parts}i', data[parts_offset:parts_offset + parts_size]))
                            pts_offset = parts_offset + parts_size
                            # `.tolist()` converts to native Python floats in C.
                            # Without it the coordinates stay numpy.float64 --
                            # which happens to work today only because it
                            # subclasses float, while the Point/MultiPoint
                            # branches below still produce real floats. That
                            # mixed-type reader output is a trap for any
                            # `type(x) is float` check or a later switch to
                            # float32, and costs nothing to avoid.
                            flat_pts = np.frombuffer(
                                data, dtype='<f8', count=num_points * 2,
                                offset=pts_offset).tolist()
                            all_pts = [(flat_pts[i], flat_pts[i + 1]) for i in range(0, len(flat_pts), 2)]

                            part_bounds = parts_indices + [num_points]
                            for p_i in range(num_parts):
                                p_start = part_bounds[p_i]
                                p_end = part_bounds[p_i + 1]
                                ring = all_pts[p_start:p_end]
                                if ring:
                                    parts_list.append(ring)

                            geom = all_pts
                elif shape_type == 8:  # MultiPoint
                    if len(data) >= 40:
                        xmin, ymin, xmax, ymax, num_points = struct.unpack('<4di', data[4:40])
                        bbox = (xmin, ymin, xmax, ymax)
                        if len(data) >= 40 + 16 * num_points:
                            flat_pts = struct.unpack(f'<{num_points * 2}d', data[40:40 + 16 * num_points])
                            geom = [(flat_pts[i], flat_pts[i + 1]) for i in range(0, len(flat_pts), 2)]
                            parts_list = [[pt] for pt in geom]

                props = dbf_records[rec_idx] if rec_idx < len(dbf_records) else OrderedDict()
                features.append({
                    'geometry': geom,
                    'parts': parts_list if parts_list else ([geom] if geom else []),
                    'shape_type': shape_type,
                    'bbox': bbox,
                    'properties': props
                })
                rec_idx += 1
    except Exception as e:
        logging.warning("Error parsing Shapefile %s: %s", shp_file, e)

    return features


_image_metadata_cache = {}
_transformer_cache = {}

def clear_shapefile_io_caches():
    """Clear metadata and transformer caches."""
    _image_metadata_cache.clear()
    _transformer_cache.clear()
    _raw_image_dims_cached.cache_clear()


def _ax_cache_token(ax_data):
    """A stable, content-derived cache token for an `.ax` dict.

    Deliberately NOT `id(ax_data)`: see the comment at the cache lookup in
    `reproject_shapefile_geometry_to_image_pixels`. Only the keys that actually
    affect the pixel transform are hashed, so two separately-loaded but
    identical `.ax` dicts share a cache entry (a real speedup) while any
    difference in crop/rotate/resize forces a rebuild (correctness).
    """
    if not isinstance(ax_data, dict):
        return str(ax_data)
    try:
        relevant = {k: ax_data.get(k) for k in (
            'crop_rect', 'crop_rect_ref_size', 'crop_enabled',
            'rotate', 'rotate_enabled',
            'resize', 'resize_enabled',
            'orig_size',
        ) if k in ax_data}
        return json.dumps(relevant, sort_keys=True, default=str)
    except Exception:
        # Unhashable/unserialisable content: fall back to "never share".
        return ('uncacheable', id(ax_data))


def _crs_cache_token(crs):
    """A stable cache token for a CRS.

    `id(crs)` is wrong for the same reason as above, and worse here: pyproj CRS
    objects DO expose `__dict__`, so the id() branch was always taken, a fresh
    CRS object is parsed per import, and the cache therefore MISSED every time
    -- rebuilding `Transformer.from_crs` on each call. That made the "cache" a
    net pessimisation versus keying on the WKT string.
    """
    if crs is None:
        return None
    hit = _crs_token_memo.get(id(crs))
    if hit is not None and hit[0] is crs:
        return hit[1]           # to_wkt() costs ~0.1 ms, twice per feature per image
    tok = _crs_cache_token_uncached(crs)
    if len(_crs_token_memo) > 64:
        _crs_token_memo.clear()
    _crs_token_memo[id(crs)] = (crs, tok)      # the object is held: its id cannot be reused
    return tok


_crs_token_memo = {}

#: (input points object, transformer key, reprojected array): an import places
#: one feature on every image that covers it, and those images nearly always
#: share a CRS -- the CRS step is then the same for all of them
_last_crs_step = [None, None, None]


def _crs_cache_token_uncached(crs):
    try:
        to_wkt = getattr(crs, 'to_wkt', None)
        if callable(to_wkt):
            return to_wkt()
    except Exception:
        pass
    return str(crs)


def reproject_shapefile_geometry_to_image_pixels(
    geo_points,
    shapefile_crs,
    target_image_path,
    ax_data=None,
    ref_size=None,
    as_array=False
):
    """
    Inverse coordinate transform: Reprojects geographic coordinates from a Shapefile
    into CanoPie's target image coordinate frame, taking into account CRS differences,
    inverse raster affine transform, and forward .ax modifications (rotate/crop/resize).

    Parameters
    ----------
    geo_points : list of (x, y)
        Geographic coordinate tuples (meters or degrees).
    shapefile_crs : str or pyproj.CRS or None
        CRS of the shapefile (from .prj or EPSG code).
    target_image_path : str
        Filepath of the destination raster image in CanoPie.
    ax_data : dict, optional
        Loaded .ax sidecar dictionary for this image.
    ref_size : dict, optional
        Target image reference size {'w': ..., 'h': ...}.

    Returns
    -------
    list of (x_stored, y_stored)
        Canvas pixel points scaled to target image_ref_size.
    """
    if geo_points is None or len(geo_points) == 0:
        return []

    pts_arr = np.asarray(geo_points, dtype=np.float64)
    if pts_arr.ndim == 1:
        pts_arr = pts_arr.reshape(-1, 2)

    norm_fp = os.path.normpath(target_image_path)
    
    # 1. Obtain image georeferencing transform, dimensions, and image CRS
    #
    # The .ax part of the key is a CONTENT hash, not id(ax_data).
    #
    # id() is only unique among LIVE objects: CPython reuses an address once an
    # object is freed. `_image_metadata_cache` is module-level and (since
    # clear_shapefile_io_caches() has no callers anywhere) never emptied, while
    # ax_data dicts are json.load-ed fresh per import and become garbage when it
    # finishes. A later import can therefore allocate a dict at a recycled
    # address and, for the same (path, ref_w, ref_h), hit a stale entry whose
    # M_comp was built from a DIFFERENT crop/rotate/resize -- silently placing
    # every polygon wrong, with no exception and no log line.
    ax_id = _ax_cache_token(ax_data)
    ref_w_val = float(ref_size.get('w') or ref_size.get('width') or 0) if ref_size else None
    ref_h_val = float(ref_size.get('h') or ref_size.get('height') or 0) if ref_size else None
    cache_key = (norm_fp, ref_w_val, ref_h_val, ax_id)
    
    if cache_key in _image_metadata_cache:
        raw_w, raw_h, transform, img_crs, inv_matrix, M_comp = _image_metadata_cache[cache_key]
    else:
        raw_h, raw_w = _raw_image_dims(norm_fp)
        if not raw_w or not raw_h:
            if ref_size:
                raw_w = float(ref_size.get('w', 0) or ref_size.get('width', 0) or 1000)
                raw_h = float(ref_size.get('h', 0) or ref_size.get('height', 0) or 1000)
            else:
                raw_w, raw_h = 1000.0, 1000.0
        transform, img_crs = None, None
        if os.path.isfile(norm_fp):
            transform, img_crs = get_geotiff_transform(norm_fp)
            if not transform:
                transform, img_crs = estimate_transform_from_exif(norm_fp, raw_w, raw_h)

        inv_matrix = None
        if transform:
            det = transform[1] * transform[5] - transform[2] * transform[4]
            if det != 0.0:
                inv_matrix = np.array([
                    [transform[5] / det, -transform[4] / det],
                    [-transform[2] / det, transform[1] / det]
                ], dtype=np.float64)

        M = np.eye(3, dtype=np.float64)
        out_w, out_h = int(raw_w), int(raw_h)
        if ax_data and isinstance(ax_data, dict):
            try:
                M, out_w, out_h = get_ax_transform_matrix(ax_data, raw_w, raw_h)
            except Exception as e:
                logging.debug("Failed to calculate .ax transform matrix: %s", e)

        target_ref_w = float(ref_w_val if ref_w_val else out_w)
        target_ref_h = float(ref_h_val if ref_h_val else out_h)
        scale_x = target_ref_w / float(max(out_w, 1))
        scale_y = target_ref_h / float(max(out_h, 1))

        S = np.array([[scale_x, 0.0, 0.0], [0.0, scale_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        M_comp = S @ M

        _image_metadata_cache[cache_key] = (raw_w, raw_h, transform, img_crs, inv_matrix, M_comp)

    # 2. CRS Reprojection if shapefile_crs and img_crs differ
    if transform and shapefile_crs and img_crs:
        try:
            trans_key = (_crs_cache_token(shapefile_crs), _crs_cache_token(img_crs))
            if trans_key in _transformer_cache:
                transformer = _transformer_cache[trans_key]
            else:
                import pyproj
                src_c = pyproj.CRS.from_user_input(shapefile_crs)
                dst_c = pyproj.CRS.from_user_input(img_crs)
                if src_c == dst_c or src_c.equals(dst_c):
                    transformer = None
                else:
                    transformer = pyproj.Transformer.from_crs(src_c, dst_c, always_xy=True)
                _transformer_cache[trans_key] = transformer

            if transformer is not None:
                last = _last_crs_step
                if last[0] is geo_points and last[1] == trans_key and isinstance(geo_points, np.ndarray):
                    pts_arr = last[2]
                else:
                    x_out, y_out = transformer.transform(pts_arr[:, 0], pts_arr[:, 1])
                    pts_arr = np.column_stack([x_out, y_out])
                    last[0], last[1], last[2] = geo_points, trans_key, pts_arr
        except Exception as e:
            logging.debug("CRS reprojection hook skipped: %s", e)

    # 3. Geographic -> RAW pixels via geo_to_pixel
    if transform:
        if inv_matrix is not None:
            origin = np.array([transform[0], transform[3]], dtype=np.float64)
            pts_arr = (pts_arr - origin) @ inv_matrix
        else:
            pts_to_project = [(float(x), float(y)) for x, y in pts_arr]
            raw_pixels = geo_to_pixel(pts_to_project, transform)
            pts_arr = np.array(raw_pixels, dtype=np.float64)

    # 4 & 5. RAW pixels -> MODIFIED (.ax) pixels -> Stored reference pixels
    pts_arr = pts_arr @ M_comp[:2, :2].T + M_comp[:2, 2]

    if as_array:
        # (n, 2) float array: a bulk import keeps it an array to the sidecar
        # (a crown map of 4,500 crowns x 540 vertices on 15 images is 36 M
        # Python tuples otherwise -- most of the import time)
        return pts_arr
    return list(map(tuple, pts_arr.tolist()))


def _sanitize_dbf_value(val):
    if val is None:
        return None
    if isinstance(val, (int, float, bool, str)):
        return val
    try:
        if isinstance(val, (bytes, bytearray)):
            return val.decode('utf-8', errors='ignore').strip()
    except Exception:
        pass
    return str(val).strip()


def resolve_feature_identity(props, feat_idx, shp_stem="Imported", existing_keys=None, name_field=None, group_field=None, selected_properties=None):
    """
    Resolve unique group key, polygon display name, base class group, root ID,
    and sanitized DBF properties for a single shapefile feature.
    """
    props = props or {}
    # Use the caller's set DIRECTLY -- do not copy it.
    #
    # `set(existing_keys)` looked harmless but the caller passes the
    # accumulating `assigned_keys` set and calls this once per feature, so the
    # copy is O(features) inside an O(features) loop: measured 0.293 s of pure
    # set-copying for 6000 features, and quadratic beyond (~12 s at 40k).
    # Only membership is tested below, so a read-only reference is enough.
    if existing_keys is None:
        existing_keys = set()
    elif not isinstance(existing_keys, (set, frozenset)):
        existing_keys = set(existing_keys)

    # 1. Base classification group
    base_group = None
    if group_field and group_field in props and props[group_field] is not None and str(props[group_field]).strip():
        base_group = str(props[group_field]).strip()
    else:
        for k in ('GROUP', 'group', 'CLASS', 'class', 'LAYER', 'layer', 
                  'CATEGORY', 'category', 'SPECIES', 'species', 'TYPE', 'type'):
            if k in props and props[k] is not None and str(props[k]).strip():
                base_group = str(props[k]).strip()
                break
    if not base_group:
        base_group = shp_stem or "Imported_Polygons"

    # 2. Polygon feature name / ID
    poly_name = None
    if name_field and name_field in props and props[name_field] is not None and str(props[name_field]).strip():
        poly_name = str(props[name_field]).strip()
    else:
        for k in ('NAME', 'name', 'ID', 'id', 'TREE_ID', 'tree_id', 
                  'POLY_ID', 'poly_id', 'LABEL', 'label', 'TAG', 'tag', 'PLOT_ID'):
            if k in props and props[k] is not None and str(props[k]).strip():
                poly_name = str(props[k]).strip()
                break

    # 3. Disaggregate into a unique entry key for all_polygons
    if poly_name:
        if poly_name.startswith(base_group):
            candidate_key = poly_name
        else:
            candidate_key = f"{base_group}_{poly_name}"
    else:
        candidate_key = f"{base_group}_{feat_idx:03d}"

    entry_key = candidate_key
    dup_counter = 1
    while entry_key in existing_keys:
        dup_counter += 1
        entry_key = f"{candidate_key}_{dup_counter:02d}"

    display_name = poly_name if poly_name else entry_key

    root_val = ""
    for k in ('ROOT', 'root', 'PLANT_ID', 'plant_id', 'PLOT_ID', 'plot_id'):
        if k in props and props[k] is not None and str(props[k]).strip():
            root_val = str(props[k]).strip()
            break

    clean_props = {}
    for k, v in props.items():
        if selected_properties is not None and k not in selected_properties:
            continue
        clean_props[k] = _sanitize_dbf_value(v)

    return {
        'entry_key': entry_key,
        'display_name': display_name,
        'base_group': base_group,
        'root_val': root_val,
        'clean_props': clean_props
    }

def simplify_polygon_points(points, tolerance):
    """
    Reduces the number of vertices in a polygon using the Douglas-Peucker algorithm.
    :param points: List of (x, y) coordinates.
    :param tolerance: Simplification tolerance.
    :return: Simplified list of (x, y) coordinates.
    """
    if tolerance <= 0 or len(points) < 4:
        return points
    try:
        poly = shapely.geometry.Polygon(points)
        simplified = poly.simplify(tolerance, preserve_topology=True)
        # Shapely simplify on a polygon returns a Polygon (if it doesn't collapse).
        if isinstance(simplified, shapely.geometry.Polygon):
            if isinstance(points, np.ndarray):
                return np.asarray(simplified.exterior.coords, dtype=np.float64)[:, :2]
            return list(simplified.exterior.coords)
        return points
    except Exception as e:
        print(f"Error simplifying polygon: {e}")
        return points


def calculate_signed_area(ring):
    n = len(ring)
    if n < 3:
        return 0.0
    arr = np.asarray(ring, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        return 0.0          # ragged/odd input: match the old loop's tolerance
    x = arr[:, 0]
    y = arr[:, 1]
    area = np.sum(x[:-1] * y[1:] - y[:-1] * x[1:])
    area += x[-1] * y[0] - y[-1] * x[0]
    # float(), so this returns the same type it always did regardless of the
    # input's type -- callers compare/serialise the result.
    return float(area) / 2.0


def classify_and_group_rings(parts_list):
    if not parts_list:
        return []
    if len(parts_list) == 1:
        return [{'outer': parts_list[0], 'holes': []}]

    outers = []
    for ring in parts_list:
        if len(ring) < 3:
            continue
        closed_ring = list(ring)
        if closed_ring[0] != closed_ring[-1]:
            closed_ring.append(closed_ring[0])
        outers.append(closed_ring)

    if not outers:
        return [{'outer': parts_list[0], 'holes': []}]

    # Largest area ring is primary outer boundary
    outers.sort(key=lambda r: abs(calculate_signed_area(r)), reverse=True)
    return [{'outer': outers[0], 'holes': outers[1:]}]


def decompose_shapefile_features(features):
    decomposed_features = []
    for feat_idx, feat in enumerate(features, start=1):
        raw_geom = feat.get('geometry', [])
        parts = feat.get('parts', [raw_geom])
        shape_type = feat.get('shape_type', 5)
        props = feat.get('properties', {})

        if not raw_geom:
            continue

        if shape_type in (1, 8):
            for pt_idx, pt in enumerate(raw_geom, start=1):
                pt_props = dict(props)
                if len(raw_geom) > 1:
                    pt_props['part_index'] = pt_idx
                try:
                    pt_bbox = (pt[0], pt[1], pt[0], pt[1])
                except (TypeError, IndexError):
                    pt_bbox = None
                decomposed_features.append({
                    'type': 'point',
                    'geometry': [pt],
                    'holes': [],
                    'bbox': pt_bbox,
                    'properties': pt_props
                })
            continue

        grouped_rings = classify_and_group_rings(parts if parts else [raw_geom])
        for g_idx, group in enumerate(grouped_rings, start=1):
            poly_props = dict(props)
            if len(grouped_rings) > 1:
                poly_props['part_index'] = g_idx

            # Carry a per-PART bbox, not the parent record's.
            #
            # `read_shapefile` puts a 'bbox' on the raw feature, but this
            # function used to drop it -- which is why the import's bbox
            # pre-filter was silently dead code (`feat.get('bbox')` was always
            # None) and never actually skipped anything.
            #
            # A multi-part feature's record bbox covers ALL its parts, so
            # reusing it would under-filter; computing each ring's own extent
            # here is both correct and cheap.
            outer = group['outer']
            part_bbox = None
            if outer:
                try:
                    xs = [p[0] for p in outer]
                    ys = [p[1] for p in outer]
                    part_bbox = (min(xs), min(ys), max(xs), max(ys))
                except (TypeError, IndexError):
                    part_bbox = feat.get('bbox')

            decomposed_features.append({
                'type': 'polygon',
                'geometry': outer,
                'holes': group['holes'],
                'bbox': part_bbox,
                'properties': poly_props
            })

    return decomposed_features


def shapefile_to_json_polygons(
    shp_path,
    target_filepaths,
    project_folder=None,
    get_ref_size_fn=None,
    get_ax_path_fn=None,
    default_group="Imported_Polygons"
):
    """
    Ingest a Shapefile and map its features to internal CanoPie polygon dictionaries
    for target project images, disaggregating each feature into a unique polygon entity.
    """
    stem = os.path.splitext(os.path.basename(shp_path))[0]
    prj_file = os.path.splitext(shp_path)[0] + ".prj"
    shp_crs_wkt, shp_crs_obj = parse_crs_from_prj(prj_file)

    features = read_shapefile(shp_path)
    if not features:
        return {}, [f"No features found in {os.path.basename(shp_path)}"]

    decomposed = decompose_shapefile_features(features)

    warnings_list = []
    imported_polygons = {}
    assigned_keys = set()

    target_list = [os.path.normpath(fp) for fp in target_filepaths] if target_filepaths else []
    if not target_list:
        return {}, ["No target images available in active project."]

    for feat_idx, feat in enumerate(decomposed, start=1):
        raw_geom = feat['geometry']
        props = feat.get('properties', {})
        type_val = feat.get('type', 'polygon')

        if not raw_geom:
            continue

        identity = resolve_feature_identity(
            props=props,
            feat_idx=feat_idx,
            shp_stem=stem,
            existing_keys=assigned_keys
        )
        entry_key = identity['entry_key']
        assigned_keys.add(entry_key)

        gps_lat = props.get('gps_lat') or props.get('latitude') or props.get('lat')
        gps_lon = props.get('gps_lon') or props.get('longitude') or props.get('lon')
        try:
            lat_f = float(gps_lat) if gps_lat is not None else 0.0
            lon_f = float(gps_lon) if gps_lon is not None else 0.0
        except (ValueError, TypeError):
            lat_f, lon_f = 0.0, 0.0

        for norm_tfp in target_list:
            ref_size = get_ref_size_fn(norm_tfp) if callable(get_ref_size_fn) else None

            ax_data = None
            ax_path = None
            if callable(get_ax_path_fn):
                ax_path = get_ax_path_fn(norm_tfp)
            if not ax_path and project_folder:
                base_ax = os.path.splitext(os.path.basename(norm_tfp))[0] + ".ax"
                cand_ax = os.path.join(project_folder, base_ax)
                if os.path.exists(cand_ax):
                    ax_path = cand_ax
            if ax_path and os.path.exists(ax_path):
                try:
                    with open(ax_path, 'r', encoding='utf-8', errors='ignore') as axf:
                        ax_data = json.load(axf)
                except Exception:
                    pass

            stored_points = reproject_shapefile_geometry_to_image_pixels(
                geo_points=raw_geom,
                shapefile_crs=shp_crs_obj or shp_crs_wkt,
                target_image_path=norm_tfp,
                ax_data=ax_data,
                ref_size=ref_size
            )

            if type_val == 'polygon' and len(stored_points) > 2:
                if (abs(stored_points[0][0] - stored_points[-1][0]) < 1e-4 and
                    abs(stored_points[0][1] - stored_points[-1][1]) < 1e-4):
                    stored_points.pop()

            ref_w = float(ref_size.get('w', 0)) if ref_size else 0.0
            ref_h = float(ref_size.get('h', 0)) if ref_size else 0.0
            if ref_w <= 0 or ref_h <= 0:
                raw_h_t, raw_w_t = _raw_image_dims(norm_tfp)
                ref_w = float(raw_w_t or 1000)
                ref_h = float(raw_h_t or 1000)

            poly_dict = {
                'name': identity['display_name'],
                'group': identity['base_group'],
                'root': identity['root_val'],
                'type': type_val,
                # Every consumer (load_polygons, machine_learning_manager,
                # _normalize_points_for_save) checks coord_space for the
                # literal string 'image' to mean "points are in full-res
                # raster pixel coordinates, scale by image_ref_size". None of
                # them recognize 'pixel' -- it silently fell into the
                # else/'scene' branch, which uses the points AS SCENE
                # COORDINATES with NO scaling at all. For a raster the viewer
                # displays decimated (any raster over the lazy threshold),
                # that places every imported polygon far outside the visible
                # scene rect -- reported as "imported to the polygon manager
                # but I don't see their paint in the viewer".
                'coord_space': 'image',
                'image_ref_size': {'w': ref_w, 'h': ref_h},
                'points': stored_points,
                'coordinates': {'latitude': lat_f, 'longitude': lon_f},
                'properties': identity['clean_props']
            }

            imported_polygons.setdefault(entry_key, {})[norm_tfp] = poly_dict

    return imported_polygons, warnings_list


