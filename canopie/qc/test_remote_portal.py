"""
Data portals (ArcGIS Hub / open data, e.g. the STRI data portal):
canopie.remote_portal -- searching, classifying items, downloading, and turning
vector layers (feature services, GeoPackages, GeoJSON) into shapefiles that
CanoPie's shapefile import reads; and the satellite scenes of the Microsoft
Planetary Computer over a place. No GDAL; everything runs against local
stand-ins.
"""
import json
import os
import re
import sqlite3
import struct
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import pytest

from .. import remote_portal as rp
from .. import remote_raster as rm

pytestmark = [pytest.mark.io]

shapefile = pytest.importorskip("shapefile")


# --------------------------------------------------------------------------
# A portal stand-in: Hub domain lookup, search, item data, a feature service
# --------------------------------------------------------------------------

ORG = "OrgId1234567890"
FEATURES = [{"type": "Feature", "properties": {"plot": "P{}".format(i), "area_m2": 25.0 * i},
             "geometry": {"type": "Polygon", "coordinates": [[[-79.85 + i * 1e-4, 9.15], [-79.8499 + i * 1e-4, 9.15],
                                                              [-79.8499 + i * 1e-4, 9.1501], [-79.85 + i * 1e-4, 9.15]]]}}
            for i in range(5)]
ITEMS = [
    {"id": "a" * 32, "title": "BCI 50ha ortho 2020", "type": "Map Service", "name": "o",
     "url": "https://tiles.arcgis.com/tiles/x/arcgis/rest/services/BCI/MapServer"},
    {"id": "b" * 32, "title": "BCNM DTM", "type": "Image Service", "name": "d",
     "url": "https://tiledimageservices2.arcgis.com/x/arcgis/rest/services/DTM/ImageServer"},
    {"id": "c" * 32, "title": "Canal basin DEM", "type": "Image", "name": "dem30.tif", "url": None},
    {"id": "d" * 32, "title": "Trail map", "type": "Image", "name": "trails.jpg", "url": None},
    {"id": "e" * 32, "title": "Panama DEM 30m", "type": "Image Collection", "name": "dem.zip", "url": None},
    {"id": "f" * 32, "title": "50ha plot polygons", "type": "Feature Service", "name": "p", "url": None},
    {"id": "1" * 32, "title": "Plots shapefile", "type": "Shapefile", "name": "plots.zip", "url": None},
]


S2 = "https://sentinel2l2a01.blob.core.windows.net/sentinel2-l2/20/M/RB/"
COG = "image/tiff; application=geotiff; profile=cloud-optimized"


def _scene(name, assets, **properties):
    return {"id": name, "properties": properties, "assets": assets}


def _s2(day, clouds, bands=("B08", "B04", "AOT")):
    """A Sentinel-2 scene as the service tells it: its files in no order, and others beside the GeoTIFFs."""
    told = {"B08": ("Band 8 - NIR - 10m", 0.842), "B04": ("Band 4 - Red - 10m", 0.665), "AOT": ("Aerosol (AOT)", None)}
    assets = {b: {"href": S2 + day + "/" + b + ".tif", "type": COG, "title": told[b][0],
                  **({"eo:bands": [{"name": b, "center_wavelength": told[b][1]}]} if told[b][1] else {})} for b in bands}
    assets["visual"] = {"href": S2 + day + "/TCI.tif?sig=x", "type": COG, "title": "True color image",
                        "eo:bands": [{"name": b, "center_wavelength": 0.5} for b in ("B04", "B03", "B02")]}
    assets["safe-manifest"] = {"href": S2 + day + "/manifest.safe", "type": "application/xml"}
    assets["elsewhere"] = {"href": "https://example.org/x.tif", "type": COG}
    return _scene("S2A_" + day, assets, **{"datetime": day + "T14:20:51.024000Z", "platform": "sentinel-2a",
                                           "eo:cloud_cover": clouds})


MODIS = "https://modiseuwest.blob.core.windows.net/modis-061-cogs/MOD13Q1/"
DEM = "https://elevationeuwest.blob.core.windows.net/copernicus-dem/DEM.tif"
SCENES = {
    "sentinel-2-l2a": [_s2("2026-10-28", 18.76), _s2("2026-08-26", 0.08), _s2("2026-08-01", 7)],
    "landsat-c2-l2": [_s2("2026-08-26", 3.0, ("B04",)), _s2("2026-08-01", 5.0)],
    "modis-13Q1-061": [
        _scene("MOD13Q1.A2026337", {"250m_16_days_NDVI": {"href": MODIS + "NDVI.tif", "type": COG, "title": "16 day NDVI"},
                                    "hdf": {"href": MODIS + "a.hdf", "type": "application/x-hdf"}},
               datetime=None, start_datetime="2026-12-03T00:00:00Z", platform="aqua,terra"),
        _scene("only_a_table", {"csv": {"href": MODIS + "a.csv", "type": "text/csv"}}, datetime="2026-12-03T00:00:00Z")],
    "cop-dem-glo-30": [_scene("Copernicus_DSM_COG_10_S03_00_W060_00_DEM",
                              {"data": {"href": DEM, "type": COG, "title": "S03_00_W060_00"}},
                              datetime="2021-04-22T00:00:00Z", platform="TanDEM-X")],
}


class _Portal(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        srv = self.server
        parts = urlsplit(self.path)
        q = {k: v[0] for k, v in parse_qs(parts.query).items()}
        if parts.path == "/scenes":
            srv.asked.append(q)
            if srv.refuses:
                return self._send(400, {"detail": srv.refuses})
            return self._send(200, {"features": SCENES.get(q["collections"], []),
                                    "links": [{"rel": "next"}] if q["collections"] == "landsat-c2-l2" else []})
        if parts.path.startswith("/domains/"):
            return self._send(200, {"orgId": ORG, "siteTitle": "Test portal"})
        if parts.path == "/search":
            assert "orgid:" + ORG in q["q"]
            items = [dict(it) for it in ITEMS]
            for it in items:
                if it["type"] == "Feature Service":
                    it["url"] = srv.base + "fs/FeatureServer"
            start = int(q.get("start", 1)) - 1
            page = items[start:start + 4]                     # two pages
            nxt = start + 5 if start + 4 < len(items) else -1
            return self._send(200, {"results": page, "nextStart": nxt, "total": len(items)})
        m = re.fullmatch(r"/items/(\w+)/data", parts.path)
        if m:
            return self._send(200, srv.files[m.group(1)], "application/octet-stream")
        if parts.path == "/fs/FeatureServer":
            return self._send(200, {"layers": [{"id": 0, "name": "50ha plot polygons"}]})
        if parts.path == "/fs/FeatureServer/0/query":
            off, n = int(q.get("resultOffset", 0)), int(q.get("resultRecordCount", 2000))
            n = min(n, 2)                                      # the service pages by 2
            page = FEATURES[off:off + n]
            return self._send(200, {"type": "FeatureCollection", "features": page,
                                    "exceededTransferLimit": off + n < len(FEATURES)})
        return self._send(404, b"", "text/plain")


@pytest.fixture(scope="module")
def portal():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Portal)
    srv.daemon_threads = True
    srv.base = "http://127.0.0.1:{}/".format(srv.server_address[1])
    srv.files = {}
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


@pytest.fixture()
def endpoints(portal, monkeypatch):
    monkeypatch.setattr(rp, "HUB_DOMAIN_URL", portal.base + "domains/{}")
    monkeypatch.setattr(rp, "SEARCH_URL", portal.base + "search")
    monkeypatch.setattr(rp, "ITEM_DATA_URL", portal.base + "items/{}/data")
    monkeypatch.setattr(rp, "SCENES_URL", portal.base + "scenes")
    portal.asked, portal.refuses = [], None
    return portal


def test_a_hub_site_is_searched_and_its_items_sorted(endpoints):
    org, title = rp.org_for_site("https://test-si.opendata.arcgis.com")
    assert (org, title) == (ORG, "Test portal")
    items = rp.search(org, num=1000)
    kinds = {it["title"]: it["kind"] for it in items}
    assert kinds == {"BCI 50ha ortho 2020": "stream", "BCNM DTM": "stream", "Canal basin DEM": "stream",
                     "Panama DEM 30m": "download", "50ha plot polygons": "vector",
                     "Plots shapefile": "vector"}, "a trail-map JPG is not a raster layer"
    by = {it["title"]: it for it in items}
    assert rp.item_link(by["BCI 50ha ortho 2020"]).endswith("/MapServer")
    assert rp.item_link(by["Canal basin DEM"]) == endpoints.base + "items/{}/data".format("c" * 32), \
        "a GeoTIFF item streams from its download address"
    assert [it["title"] for it in rp.search(org, kinds=("vector",))] == ["50ha plot polygons", "Plots shapefile"]


def test_a_feature_service_becomes_a_shapefile_across_pages(endpoints, tmp_path):
    items = {it["title"]: it for it in rp.search(ORG)}
    shps = rp.vector_to_shapefiles(items["50ha plot polygons"], str(tmp_path))
    assert len(shps) == 1
    r = shapefile.Reader(shps[0])
    assert r.shapeType == shapefile.POLYGON and len(r) == len(FEATURES), "every page was fetched"
    assert [rec["plot"] for rec in r.records()] == ["P{}".format(i) for i in range(5)]
    assert [rec["area_m2"] for rec in r.records()] == [25.0 * i for i in range(5)]
    assert r.shape(2).points[0] == pytest.approx([-79.85 + 2e-4, 9.15])
    prj = open(shps[0][:-4] + ".prj").read()
    assert "WGS" in prj and "84" in prj


def test_a_zipped_shapefile_item_is_downloaded_and_unpacked_safely(endpoints, tmp_path):
    import io
    src = tmp_path / "src"
    src.mkdir()
    w = shapefile.Writer(str(src / "plots"), shapeType=shapefile.POINT)
    w.field("name", "C")
    w.point(1.0, 2.0)
    w.record("a")
    w.close()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for ext in ("shp", "shx", "dbf"):
            z.write(str(src / "plots.{}".format(ext)), "plots.{}".format(ext))
        z.writestr("../escape.txt", "outside")                 # must not land outside
    endpoints.files["1" * 32] = buf.getvalue()
    items = {it["title"]: it for it in rp.search(ORG)}
    out = tmp_path / "out"
    shps = rp.vector_to_shapefiles(items["Plots shapefile"], str(out))
    assert len(shps) == 1 and shapefile.Reader(shps[0]).record(0)["name"] == "a"
    assert not (out / "escape.txt").exists() and not (tmp_path / "escape.txt").exists()


def _gp_blob(wkb, srs_id=4326):
    """A GeoPackage geometry blob: magic, version, flags (little endian, no
    envelope), srs id, then WKB."""
    return b"GP" + bytes([0, 0b00000001]) + struct.pack("<i", srs_id) + wkb


def test_a_geopackage_is_read_without_gdal(tmp_path):
    from shapely.geometry import Polygon, Point
    path = str(tmp_path / "plots.gpkg")
    con = sqlite3.connect(path)
    con.executescript("""
        CREATE TABLE gpkg_spatial_ref_sys (srs_name TEXT, srs_id INTEGER PRIMARY KEY, organization TEXT,
            organization_coordsys_id INTEGER, definition TEXT, description TEXT);
        CREATE TABLE gpkg_contents (table_name TEXT PRIMARY KEY, data_type TEXT, identifier TEXT);
        CREATE TABLE gpkg_geometry_columns (table_name TEXT, column_name TEXT, geometry_type_name TEXT,
            srs_id INTEGER, z INTEGER, m INTEGER);
        CREATE TABLE crowns (fid INTEGER PRIMARY KEY, geom BLOB, species TEXT, dbh REAL);
        CREATE TABLE trees (fid INTEGER PRIMARY KEY, geom BLOB, tag INTEGER);
    """)
    con.execute("INSERT INTO gpkg_spatial_ref_sys VALUES ('UTM 17N', 32617, 'EPSG', 32617, ?, '')",
                ('PROJCS["WGS 84 / UTM zone 17N"]',))
    con.execute("INSERT INTO gpkg_contents VALUES ('crowns', 'features', 'crowns')")
    con.execute("INSERT INTO gpkg_contents VALUES ('trees', 'features', 'trees')")
    con.execute("INSERT INTO gpkg_geometry_columns VALUES ('crowns', 'geom', 'POLYGON', 32617, 0, 0)")
    con.execute("INSERT INTO gpkg_geometry_columns VALUES ('trees', 'geom', 'POINT', 32617, 0, 0)")
    holed = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)], [[(4, 4), (6, 4), (6, 6), (4, 6)]])
    con.execute("INSERT INTO crowns VALUES (1, ?, 'Ficus', 81.5)", (_gp_blob(holed.wkb, 32617),))
    con.execute("INSERT INTO crowns VALUES (2, ?, 'Ceiba', 120.0)",
                (_gp_blob(Polygon([(20, 0), (25, 0), (25, 5)]).wkb, 32617),))
    con.execute("INSERT INTO trees VALUES (1, ?, 7)", (_gp_blob(Point(3, 4).wkb, 32617),))
    con.commit()
    con.close()

    shps = sorted(rp.vector_to_shapefiles(path, str(tmp_path / "out")))
    assert [os.path.basename(s) for s in shps] == ["crowns.shp", "trees.shp"]
    crowns = shapefile.Reader(shps[0])
    assert crowns.shapeType == shapefile.POLYGON and len(crowns) == 2
    assert [(r["species"], r["dbh"]) for r in crowns.records()] == [("Ficus", 81.5), ("Ceiba", 120.0)]
    assert len(crowns.shape(0).parts) == 2, "the hole was kept as a second ring"
    from shapely.geometry import shape
    assert shape(crowns.shape(0).__geo_interface__).area == pytest.approx(holed.area)
    assert "UTM zone 17N" in open(shps[0][:-4] + ".prj").read()
    trees = shapefile.Reader(shps[1])
    assert trees.shapeType == shapefile.POINT and list(trees.shape(0).points[0]) == [3.0, 4.0]


def test_geojson_with_mixed_geometry_splits_into_one_shapefile_per_type(tmp_path):
    gj = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"n": 1},
         "geometry": {"type": "MultiPolygon", "coordinates": [[[[0, 0], [1, 0], [1, 1], [0, 0]]],
                                                               [[[2, 2], [3, 2], [3, 3], [2, 2]]]]}},
        {"type": "Feature", "properties": {"n": 2}, "geometry": {"type": "Point", "coordinates": [5, 5]}}]}
    path = tmp_path / "mixed.geojson"
    path.write_text(json.dumps(gj))
    shps = sorted(rp.vector_to_shapefiles(str(path), str(tmp_path / "out")))
    kinds = sorted(shapefile.Reader(s).shapeType for s in shps)
    assert kinds == sorted([shapefile.POLYGON, shapefile.POINT])
    poly = [s for s in shps if shapefile.Reader(s).shapeType == shapefile.POLYGON][0]
    assert len(shapefile.Reader(poly).shape(0).parts) == 2


# --------------------------------------------------------------------------
# Satellite images over a place
# --------------------------------------------------------------------------

def test_the_scenes_of_a_dataset_over_a_place(endpoints):
    scenes, more = rp.search_scenes("sentinel-2-l2a", (-2.95, -59.95), "2026-06 to 2026-10", 30)
    q, = endpoints.asked
    assert json.loads(q.pop("intersects")) == {"type": "Point", "coordinates": [-59.95, -2.95]}, "longitude first"
    assert q == {"collections": "sentinel-2-l2a", "sortby": "-datetime", "limit": "100", "filter-lang": "cql2-text",
                 "datetime": "2026-06-01T00:00:00Z/2026-10-31T23:59:59Z",
                 "filter": "eo:cloud_cover <= 30 OR eo:cloud_cover IS NULL"}
    assert not more and [(s["id"], s["date"], s["clouds"], s["satellite"]) for s in scenes] == [
        ("S2A_2026-10-28", "2026-10-28", 18.76, "Sentinel-2A"), ("S2A_2026-08-26", "2026-08-26", 0.08, "Sentinel-2A"),
        ("S2A_2026-08-01", "2026-08-01", 7, "Sentinel-2A")]
    # the picture, the bands by their wavelength, the rest; only what CanoPie opens, and without a signature
    assert list(scenes[1]["files"].items()) == [
        ("visual", ("visual: True color image", S2 + "2026-08-26/TCI.tif")),
        ("B04", ("B04: Band 4 - Red - 10m", S2 + "2026-08-26/B04.tif")),
        ("B08", ("B08: Band 8 - NIR - 10m", S2 + "2026-08-26/B08.tif")),
        ("AOT", ("AOT: Aerosol (AOT)", S2 + "2026-08-26/AOT.tif"))]
    assert rp.search_scenes("landsat-c2-l2", (0, 0), clouds=100)[1], "there are more than were given"
    assert not {"filter", "datetime"} & set(endpoints.asked[-1])


def test_scenes_without_a_date_or_a_name_for_their_file(endpoints):
    s, = rp.search_scenes("modis-13Q1-061", (-2.95, -59.95))[0]                  # (the other one has nothing to open)
    assert (s["date"], s["clouds"], s["satellite"]) == ("2026-12-03", None, "Aqua,Terra")
    assert s["files"] == {"250m_16_days_NDVI": ("250m_16_days_NDVI: 16 day NDVI", MODIS + "NDVI.tif")}
    s, = rp.search_scenes("cop-dem-glo-30", (-2.95, -59.95))[0]
    assert (s["satellite"], s["files"]) == ("TanDEM-X", {"data": ("data", DEM)})
    endpoints.refuses = "Invalid collection"
    with pytest.raises(rm.RemoteError, match="Planetary Computer"):
        rp.search_scenes("sentinel-2-l2a", (-2.95, -59.95))


@pytest.mark.parametrize("typed, want", [
    ("", None), ("  ", None), ("2026", "2026-01-01 2026-12-31"), ("2024-02", "2024-02-01 2024-02-29"),
    ("2026-8-5", "2026-08-05 2026-08-05"), ("2026-06 to 2026-10", "2026-06-01 2026-10-31"),
    ("2026-10 - 2026-06", "2026-06-01 2026-10-31"), ("2024-2026", "2024-01-01 2026-12-31"),
    ("2026-06-03 to 2026-06", "2026-06-01 2026-06-30"), ("1999, 2026-02-03", "1999-01-01 2026-02-03"),
    ("2026-13", None), ("2026-02-30", None), ("August", None), ("15/08/2026", None), ("2024 to 2025 to 2026", None)])
def test_dates_as_they_are_typed(typed, want):
    if typed.strip() and want is None:
        with pytest.raises(rm.RemoteError, match="2026-06 to 2026-10"):
            rp.period_of(typed)
        return
    assert rp.period_of(typed) == (want and "{}T00:00:00Z/{}T23:59:59Z".format(*want.split()))


@pytest.mark.parametrize("typed, want", [
    ("-2.95, -59.95", (-2.95, -59.95)), (" 9.1543 ; -79.8461 ", (9.1543, -79.8461)), ("+9 -80", (9.0, -80.0)),
    ("-59.95", None), ("91, 0", None), ("0, 181", None), ("9.15 N, 79.85 W", None), ("-2,95; -59,95", None), ("BCI", None)])
def test_a_place_as_it_is_typed(typed, want):
    if want is None:
        with pytest.raises(rm.RemoteError, match="latitude, longitude"):
            rp.place_of(typed)
    else:
        assert rp.place_of(typed) == want


# --------------------------------------------------------------------------
# The window that finds data
# --------------------------------------------------------------------------

@pytest.fixture()
def finder(endpoints, monkeypatch, tmp_path, qapp):
    """Opens the window, with settings of this test, and waits for what it searches: finder(mode=..., place=...)."""
    from PyQt5 import QtCore
    from .. import portal_finder_dialog as pfd
    monkeypatch.setattr(pfd, "_SETTINGS", (str(tmp_path / "settings.ini"), QtCore.QSettings.IniFormat))
    opened = []

    def settled(d):
        end = time.time() + 20
        qapp.processEvents()
        while d._timer.isActive() and time.time() < end:
            qapp.processEvents()
            time.sleep(0.005)
        assert not d._timer.isActive() and d.search_btn.isEnabled(), d.status.text()

    def open_(**kw):
        d = pfd.PortalFinderDialog(None, **kw)
        opened.append(d)
        settled(d)
        return d

    def choose(combo, data):
        i = combo.findData(data)
        combo.setCurrentIndex(i)
        combo.activated.emit(i)

    open_.settled, open_.choose = settled, choose
    open_.titles = lambda d: [d.table.horizontalHeaderItem(c).text() for c in range(d.table.columnCount())]
    open_.column = lambda d, c: [d.table.item(r, c).text() for r in range(d.table.rowCount())]
    yield open_
    for d in opened:
        d.done(0)
        d.deleteLater()


def test_satellite_images_are_found_and_chosen(finder, endpoints):
    d = finder()
    assert d.portal == rp.DEFAULT_PORTAL and finder.titles(d) == ["Title", "Type", "How", "Owner"]
    assert d.table.rowCount() == 3 and d.dataset_combo.isHidden() and not d.search_edit.isHidden()
    finder.choose(d.portal_box, rp.PLANETARY)
    assert finder.titles(d) == ["Date", "Clouds (%)", "Satellite", "Scene"] and d.table.rowCount() == 0
    assert not d.dataset_combo.isHidden() and d.search_edit.isHidden() and d.kind_combo.isHidden()
    assert "Type a place" in d.status.text() and not endpoints.asked

    d.place_edit.setText("-2.95, -59.95")
    d.search_btn.click()
    finder.settled(d)
    assert finder.column(d, 0) == ["2026-10-28", "2026-08-26", "2026-08-01"], "the newest first"
    d.table.sortItems(1)
    assert finder.column(d, 0) == ["2026-08-26", "2026-08-01", "2026-10-28"], "0.1, 7, 18.8: numbers, not texts"
    lines = [d.bands_list.item(i) for i in range(d.bands_list.count())]
    assert [x.text().split(":")[0] for x in lines] == ["visual", "B04", "B08", "AOT"]

    d._accept()
    assert "at least one band" in d.status.text() and d.result() == 0
    d.table.selectRow(0)
    d._accept()
    assert "at least one band" in d.status.text() and d.selected == []
    lines[2].setSelected(True)
    lines[1].setSelected(True)
    d.search_btn.click()                                              # (once more: the bands stay chosen, the rows do not)
    finder.settled(d)
    assert d._bands() == ["B04", "B08"] and not d.table.selectedIndexes()
    model = d.table.selectionModel()
    for r in (0, 1):
        model.select(d.table.model().index(r, 0), model.Select | model.Rows)
    d._accept()
    assert d.result() == d.Accepted and d.per_scene == 2
    assert [rp.item_link(it) for it in d.selected] == [S2 + day + "/" + band + ".tif" for day in ("2026-08-26", "2026-08-01")
                                                       for band in ("B04", "B08")], "scene by scene, as the table shows them"
    assert {it["kind"] for it in d.selected} == {"stream"}


def test_the_window_opens_where_it_was_left(finder, endpoints):
    d = finder(place=(-2.95, -59.95))
    finder.choose(d.portal_box, rp.PLANETARY)
    finder.settled(d)
    d.clouds_spin.setValue(55)
    finder.choose(d.dataset_combo, "cop-dem-glo-30")
    finder.settled(d)
    assert d._bands() == ["data"], "there is only one to choose"
    d.close()
    del endpoints.asked[:]
    d = finder()
    assert (d.portal, d.dataset_combo.currentData(), d.place_edit.text(), d.clouds_spin.value()) == (
        rp.PLANETARY, "cop-dem-glo-30", "-2.9500, -59.9500", 55)
    assert d.table.rowCount() == 1 and len(endpoints.asked) == 1, "and searches by itself"
    assert finder(place=(9.15, -79.85)).place_edit.text() == "9.1500, -79.8500", "the place on screen goes first"
    # importing outlines: no satellite images there, and the outlines are looked for as before
    d = finder(mode="vectors")
    assert d.portal == rp.DEFAULT_PORTAL and d.portal_box.findData(rp.PLANETARY) == -1
    assert d.table.rowCount() == 2 and d.dataset_combo.isHidden()


def test_scenes_with_other_bands_say_no_number_for_a_root(finder):
    d = finder(place=(-2.95, -59.95))
    finder.choose(d.portal_box, rp.PLANETARY)
    finder.choose(d.dataset_combo, "landsat-c2-l2")
    finder.settled(d)
    assert "newest 2 scenes" in d.status.text()
    d.table.selectAll()
    for i in range(d.bands_list.count()):
        d.bands_list.item(i).setSelected(True)
    d._accept()
    assert len(d.selected) == 2 + 4 and d.per_scene == 0


def test_an_answer_for_the_other_kind_of_portal_is_not_shown(finder, endpoints, monkeypatch, qapp):
    go, search = threading.Event(), rp.search
    d = finder()
    monkeypatch.setattr(rp, "search", lambda *a, **k: (go.wait(20), search(*a, **k))[1])
    d.search_btn.click()
    assert d._timer.isActive()
    d.portal_box.setEditText(rp.PLANETARY)                            # (typed, and not searched yet)
    assert finder.titles(d)[0] == "Date" and d.search_btn.isEnabled()
    go.set()
    end = time.time() + 0.5
    while time.time() < end:
        qapp.processEvents()
    assert d.table.rowCount() == 0
    endpoints.refuses = "Invalid collection"
    d.place_edit.setText("1, 2")
    d.search_btn.click()
    finder.settled(d)
    assert d.status.text().startswith("Search failed") and "Planetary Computer" in d.status.text()


# --------------------------------------------------------------------------
# Where the user meets it: Import Shapefile asks, Add Remote Images lists vectors
# --------------------------------------------------------------------------

def test_import_shapefile_asks_file_or_portal(synthetic_project, monkeypatch):
    from PyQt5 import QtWidgets
    pm = synthetic_project.polygon_manager
    calls = []
    monkeypatch.setattr(pm, "on_import_from_portal", lambda: calls.append("portal"))
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileNames",
                        staticmethod(lambda *a, **k: (calls.append("file") or [], "")))
    for answer, want in (("portal", ["portal"]), ("file", ["file"]), (None, [])):
        calls.clear()
        monkeypatch.setattr(pm, "_ask_import_source", lambda a=answer: a)
        pm.on_import_shapefile()
        assert calls == want, (answer, calls)
    assert not hasattr(pm, "import_portal_button"), "the extra button is gone"


def test_add_remote_images_lists_vectors_and_accepts_them_alone(qapp, monkeypatch):
    from PyQt5 import QtCore
    from .. import portal_finder_dialog as pfd
    from .. import remote_images_dialog as rid
    monkeypatch.setattr(QtCore.QTimer, "singleShot", staticmethod(lambda *a, **k: None))   # no search
    f = pfd.PortalFinderDialog(None, mode="rasters")
    try:
        kinds = [f.kind_combo.itemData(i) for i in range(f.kind_combo.count())]
        assert ("vector",) in kinds and ("stream", "download", "vector") in kinds
    finally:
        f.deleteLater()
    monkeypatch.setattr(rid, "_SETTINGS", ("CanoPie-QC", "portal-vectors-test"))
    d = rid.RemoteImagesDialog(None)
    try:
        d.vector_items = [{"id": "f" * 32, "title": "50ha plot polygons", "type": "Feature Service",
                           "kind": "vector", "url": "x", "name": "p", "snippet": "", "owner": ""}]
        d._update_extra_label()
        assert "imported as polygons" in d.local_label.text()
        d._check_and_open()
        assert d.result() == d.Accepted and d.result_paths == []
    finally:
        QtCore.QSettings("CanoPie-QC", "portal-vectors-test").clear()
        d.deleteLater()
