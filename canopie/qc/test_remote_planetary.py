"""
Satellite images of the Microsoft Planetary Computer: their links work only with a signature that lasts 45 minutes.
CanoPie keeps the link without it, signs it when the file is opened, and again when the signature runs out.

No internet: the links are real ones, but every https request goes to the server of test_remote_cog.py, which stands in
for the signing service and for Azure's storage (`_Azure`, `_ToStandIn`).
"""
import logging
import os
import socket
import threading
import time
from urllib.parse import parse_qsl, quote, urlsplit

import numpy as np
import pytest
import requests
from requests.adapters import HTTPAdapter

from .. import raster_reader as rr
from .. import remote_raster as rm
from .. import viewer_layers as VL
from .test_remote_cog import _RangeHandler, _fresh_remote_state, _od_count, qc_settings, served  # noqa: F401 (fixtures)
from .test_viewer_layers import H, PX, UTM, W, X0, Y0
from .test_viewer_layers_screen import screen, textured, zoom_in  # noqa: F401 (screen: a fixture)

pytestmark = [pytest.mark.io]

STORE = "https://landsateuwest.blob.core.windows.net/"
LINK = STORE + "landsat-c2/level-2/standard/oli-tirs/2023/231/062/LC09_L2SP/pyr.tif"
OLD = "?st=2026-12-29T16%3A02%3A43Z&se=2026-12-30T16%3A47%3A43Z&sp=rl&sr=c&sig=oldSECRET%2Fx%3D"      # expired
PRIVATE = "https://mylab.blob.core.windows.net/flights/pyr.tif?sp=r&sr=b&sig=ownSECRET%3D"


class _Azure(_RangeHandler):
    """Answers for the host that a request was meant for, the first folder of its path."""

    def date_time_string(self, timestamp=None):
        return super().date_time_string(time.time() + self.server.clock)

    def do_GET(self):
        srv, parts = self.server, urlsplit(self.path)
        host, _, path = parts.path.lstrip("/").partition("/")
        query = dict(parse_qsl(parts.query))
        if host == "planetarycomputer.microsoft.com":
            with srv.lock:
                srv.asked.append(query["href"])
            if srv.refuses:
                return self._json(*srv.refuses)
            ends = time.gmtime(time.time() + srv.clock + 45 * 60)
            return self._json(200, {"href": "{}?sr=c&sig={}".format(query["href"], quote(srv.sig, safe="")),
                                    "msft:expiry": time.strftime("%Y-%m-%dT%H:%M:%SZ", ends)})
        wants = {"mylab": "ownSECRET=", "sentinel-cogs": None}.get(host.split(".")[0], srv.sig)
        with srv.lock:
            srv.reads.append((host, query.get("sig"), query.get("sig") == wants))
        if query.get("sig") != wants:
            return self._json(403 if "sig" in query else 409, {"error": "PublicAccessNotPermitted"})
        self.path = "/" + path.rsplit("/", 1)[-1]
        return super().do_GET()


class _ToStandIn(HTTPAdapter):
    """Sends every https request to the local server instead."""
    offline = False

    def __init__(self, base, **kw):
        super().__init__(**kw)
        self.base = base

    def send(self, request, **kw):
        if self.offline:
            raise requests.ConnectionError("Failed to resolve (getaddrinfo failed): " + request.url)
        meant, request.url = request.url, self.base + request.url.split("://", 1)[1]
        try:
            resp = super().send(request, **kw)
        finally:
            request.url = meant
        resp.url = meant
        return resp


@pytest.fixture()
def azure(served, monkeypatch):
    srv = served["srv"]
    monkeypatch.setattr(srv, "RequestHandlerClass", _Azure)
    srv.sig, srv.asked, srv.reads, srv.refuses, srv.clock = "SECRET1/+=", [], [], None, 0
    adapters = rm._session().adapters
    srv.net = _ToStandIn(srv.base, max_retries=adapters["https://"].max_retries.new(backoff_factor=0))
    monkeypatch.setitem(adapters, "https://", srv.net)
    monkeypatch.setattr(rm, "_SIGNED", {})
    rm.forget_outages()
    yield srv
    rm.forget_outages()


def _pointer(folder, url=LINK, **extra):
    path = str(folder / "pyr.cogref")
    rm.write_pointer(path, url, **extra)
    return path


def _signature_free(*texts):
    return not any("SECRET" in str(t) for t in texts)


# --------------------------------------------------------------------------
# Which links
# --------------------------------------------------------------------------

def test_links_are_known_by_their_storage_account():
    for account in rm.PLANETARY_ACCOUNTS:
        link = "https://{}.blob.core.windows.net/c/x.tif".format(account)
        assert rm.planetary_link(link) == rm.planetary_link(link + OLD) == link
    assert rm.planetary_link(" http://LandsatEUwest.blob.core.windows.net:443/a/B.TIF" + OLD + "#x ") == STORE + "a/B.TIF"
    for other in (PRIVATE, "https://landsateuwest.blob.core.windows.net.example.org/a/b.tif", "http://[bad", "", "# " + LINK,
                  "https://example.org/landsateuwest.blob.core.windows.net/b.tif", "https://1drv.ms/i/s!AbCdEf",
                  "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/20/M/RB/B04.tif"):
        assert rm.planetary_link(other) is None, other


def test_other_azure_links_and_public_links_stay_as_they_are(azure, tmp_path):
    public = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/20/M/RB/pyr.tif"
    for k, url in enumerate((PRIVATE, public)):
        path = rm.make_pointer(url, str(tmp_path / str(k)))["path"]
        assert rm.read_pointer(path)["url"] == url
        assert rr.open_reader(path) is not None, rr.last_probe_error(path)
    assert azure.asked == [] and all(ok for _host, _sig, ok in azure.reads)
    assert {sig for host, sig, _ok in azure.reads if host.startswith("mylab")} == {"ownSECRET="}


def test_every_sentinel_1_scene_has_a_name_of_its_own(azure, tmp_path):
    """The files of all of them are called iw-vv.rtc.tiff and iw-vh.rtc.tiff: the scene is the name of a folder."""
    of = "https://sentinel1euwestrtc.blob.core.windows.net/sentinel1-grd-rtc/GRD/2026/12/21/IW/DV/S1D_{}/measurement/pyr.tif"
    names = [os.path.basename(rm.make_pointer(of.format(k), str(tmp_path))["path"]) for k in ("a", "b", "a")]
    assert names == ["S1D_a_pyr.cogref", "S1D_b_pyr.cogref", "S1D_a_pyr.cogref"]
    assert os.path.basename(rm.make_pointer("https://sentinel-cogs.s3.us-west-2.amazonaws.com/S1/measurement/pyr.tif",
                                            str(tmp_path))["path"]) == "pyr.cogref", "other links keep their name"


# --------------------------------------------------------------------------
# Signing and renewing
# --------------------------------------------------------------------------

def test_an_unsigned_link_is_signed_once_and_reads_like_the_local_file(azure, served, tmp_path):
    info = rm.make_pointer(LINK, str(tmp_path))
    assert rm.read_pointer(info["path"])["url"] == LINK
    a, b = rr.open_reader(served["refs"]["pyr"][0]), rr.open_reader(info["path"])
    assert b is not None, rr.last_probe_error(info["path"])
    for win in ((0, 0, 1300, 1000), (700, 300, 1200, 900)):
        assert np.array_equal(a.read_window(*win), b.read_window(*win))
    assert azure.asked == [LINK], "the check, the opening and all the tiles share one signature"
    assert all(ok for _host, _sig, ok in azure.reads)


def _twelve_tiles_at_once(served, b):
    a = rr.open_reader(served["refs"]["pyr"][0])
    wins = [(x, y, x + 256, y + 256) for x in range(0, 1024, 256) for y in range(0, 768, 256)]
    got, start = {}, threading.Barrier(len(wins))

    def read(win):
        start.wait()
        got[win] = b.read_window(*win)
    threads = [threading.Thread(target=read, args=(w,)) for w in wins]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert all(np.array_equal(got[w], a.read_window(*w)) for w in wins)


def test_a_refused_signature_is_renewed_once_however_many_tiles_wait(azure, served, tmp_path):
    b = rr.open_reader(_pointer(tmp_path))
    azure.sig = "SECRET2"                                   # the first one is answered with 403 now
    _twelve_tiles_at_once(served, b)
    assert azure.asked == [LINK, LINK] and any(not ok for _host, _sig, ok in azure.reads)


def test_an_expired_onedrive_address_is_renewed_once_as_well(served, tmp_path):
    srv = served["srv"]
    srv.od_token = "t1"
    b = rr.open_reader(_pointer(tmp_path, srv.base + "od/share/pyr.tif", provider="sharepoint"))
    srv.od_token, asked = "t2", _od_count(srv, "/od/share/")
    _twelve_tiles_at_once(served, b)
    assert _od_count(srv, "/od/share/") == asked + 1


@pytest.mark.parametrize("hours", (0, -5, 5))
def test_a_signature_is_renewed_shortly_before_it_expires(azure, tmp_path, monkeypatch, hours):
    azure.clock = hours * 3600                              # the clock of this computer may be wrong: the service's counts
    src, now = rm.open_pointer(_pointer(tmp_path)), time.monotonic
    late = [45 * 60 - rm.SIGN_MARGIN_S - 30]
    monkeypatch.setattr(rm.time, "monotonic", lambda: now() + late[0])
    src.pread(300_000, 1000, cached=False)
    assert len(azure.asked) == 1
    # the service is down when a new one is due: the old one is still good, and is used
    late[0] += 60
    azure.refuses = 503, {}
    src.pread(400_000, 1000, cached=False)
    rm.forget_outages()
    azure.refuses, azure.asked[:], azure.sig = None, [], "SECRET2"
    src.pread(500_000, 1000, cached=False)
    src.pread(600_000, 1000, cached=False)
    assert azure.asked == [LINK] and azure.reads[-1][1] == "SECRET2"
    assert all(ok for _host, _sig, ok in azure.reads), "no read had to fail first"


# --------------------------------------------------------------------------
# One image, one pointer
# --------------------------------------------------------------------------

def test_signed_and_unsigned_links_give_the_same_pointer(azure, tmp_path):
    first = rm.make_pointer(LINK, str(tmp_path))["path"]
    for link in (LINK + OLD, LINK.replace("https://landsat", "http://LANDSAT"), LINK):
        assert rm.make_pointer(link, str(tmp_path))["path"] == first
    # one made with a signed link before CanoPie knew these: it opens, and adding the image again finds it
    with open(first, "w") as fh:
        fh.write('{"canopie_cogref": 1, "url": "' + LINK + OLD + '"}')
    rm.clear_sources()
    assert rr.open_reader(first) is not None, rr.last_probe_error(first)
    assert rm.make_pointer(LINK, str(tmp_path))["path"] == first and rm.read_pointer(first)["url"] == LINK
    assert os.listdir(tmp_path) == ["pyr.cogref"]


def test_images_of_one_name_checked_at_once_get_a_pointer_each(azure, tmp_path, monkeypatch):
    """Every scene of Sentinel-1 is an iw-vv.rtc.tiff, and the dialog checks four links at a time."""
    links, paths = [LINK.replace("LC09_L2SP", scene) for scene in "abcd"], {}
    inspect, write, ready = rm.inspect_url, rm.write_pointer, threading.Barrier(len(links))

    def together(*args, **kw):
        info = inspect(*args, **kw)
        ready.wait(30)
        return info

    def slowly(*args, **kw):
        time.sleep(0.05)
        return write(*args, **kw)
    monkeypatch.setattr(rm, "inspect_url", together)
    monkeypatch.setattr(rm, "write_pointer", slowly)
    threads = [threading.Thread(target=lambda u=u: paths.update({u: rm.make_pointer(u, str(tmp_path))["path"]})) for u in links]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert len(set(paths.values())) == 4 and {u: rm.read_pointer(p)["url"] for u, p in paths.items()} == {u: u for u in links}


# --------------------------------------------------------------------------
# What goes wrong is said, without a signature
# --------------------------------------------------------------------------

def test_a_signing_service_that_fails_is_told_clearly_and_asked_once(azure, tmp_path):
    says = "pyr.cogref: the Planetary Computer did not sign the link, and without that the file cannot be read"
    path = _pointer(tmp_path)
    azure.refuses = 403, {"error": "The GeoCatalog does not sign this container."}
    assert rr.probe(path) is None
    assert rr.last_probe_error(path) == says + " (HTTP 403 The GeoCatalog does not sign this container.)"
    azure.refuses = None
    b = rr.open_reader(path)
    # it is down when a signature runs out: the tiles that wait do not each ask it again
    azure.refuses, azure.sig, azure.asked[:] = (503, {}), "SECRET2", []
    for k in range(20):
        with pytest.raises(rm.RemoteError, match="did not sign the link.*HTTP 503") as ei:
            b._remote.pread(300_000 + 5000 * k, 1000, cached=False)
    assert len(azure.asked) <= 4 and _signature_free(ei.value)
    # without internet
    azure.refuses, azure.net.offline = None, True
    rm.forget_outages()
    rm.clear_sources()
    rm._SIGNED.clear()
    with pytest.raises(rm.RemoteError, match="did not sign the link.*check the internet connection"):
        rm.open_pointer(path)
    # and all is well again
    azure.net.offline = False
    rm.forget_outages()
    assert rm.open_pointer(path).size


@pytest.mark.parametrize("starts, what", [
    (b"\x89HDF\r\n\x1a\n", "a NetCDF-4 or HDF5 file"), (b"CDF\x02", "a NetCDF file"),
    (b"\x0e\x03\x13\x01", "an HDF4 file"), (b"<?xml version", "an XML file")])
def test_a_file_that_is_no_geotiff_is_told_as_one(azure, served, tmp_path, starts, what):
    (served["root"] / "other.nc").write_bytes(starts + bytes(500))
    with pytest.raises(rm.RemoteError, match="^other.nc: this is " + what + ", not a GeoTIFF"):
        rm.make_pointer(LINK.replace("pyr.tif", "other.nc"), str(tmp_path))
    assert os.listdir(tmp_path) == []


def test_no_signature_is_kept_or_told(azure, tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    info = rm.make_pointer(LINK + OLD, str(tmp_path))
    assert rm._main(["make", LINK + OLD, str(tmp_path / "by_hand.cogref")]) == 0
    rm.write_pointer(str(tmp_path / "written.cogref"), LINK + OLD)
    prof = rr.probe(info["path"])
    rr.open_reader(info["path"], prof).read_window(0, 0, 600, 600)
    with pytest.raises(rm.RemoteError, match="HTTP 404") as ei:
        rm.make_pointer(LINK.replace("pyr.tif", "none.tif") + OLD, str(tmp_path))
    assert _signature_free(info, prof.source, rm.open_pointer(info["path"]).url, ei.value, caplog.text)
    files = [os.path.join(tmp_path, f) for f in os.listdir(tmp_path)]
    assert len(files) == 3 and _signature_free(*(open(f, encoding="utf-8").read() for f in files))


def test_a_connection_that_breaks_does_not_put_the_address_into_the_log(caplog, monkeypatch):
    """urllib3 warns of each request that it tries again, with its whole address."""
    door = socket.create_server(("127.0.0.1", 0))

    def hang_up():
        while True:
            try:
                line, _ = door.accept()
            except OSError:
                return
            with line:
                line.recv(65536)
                line.shutdown(socket.SHUT_WR)
                line.recv(10)
    threading.Thread(target=hang_up, daemon=True).start()
    monkeypatch.setattr(rm, "HTTP_TRIES", 1)
    monkeypatch.setattr(rm._session(), "verify", False)     # (it breaks before that, and reading the certificates takes 3 s)
    monkeypatch.setattr(rm._session().adapters["https://"].max_retries, "backoff_factor", 0)
    try:
        with pytest.raises(rm.RemoteError) as ei:
            rm.RangeFile("https://127.0.0.1:{}/x.TIF?sr=c&sig=SECRET".format(door.getsockname()[1]))
    finally:
        door.close()
        rm.forget_outages()
    assert "sig=***" in caplog.text and _signature_free(caplog.text, ei.value)


# --------------------------------------------------------------------------
# File > Add Remote Images
# --------------------------------------------------------------------------

def test_the_dialog_names_the_satellites_and_takes_a_link_once(azure, tmp_path, qapp, qc_settings):  # noqa: F811
    from PyQt5 import QtWidgets
    dlg = qc_settings.RemoteImagesDialog(None, batch_size=1)
    try:
        told = " ".join(lb.text() for lb in dlg.findChildren(QtWidgets.QLabel))
        assert "Planetary Computer" in told and all(name in told for name in rm.PLANETARY_ACCOUNTS.values())
        dlg.urls_edit.setPlainText("\n".join([LINK + OLD, LINK, LINK.replace("pyr.tif", "none.tif") + OLD]))
        dlg.folder_edit.setText(str(tmp_path / "pointers"))
        dlg._check_and_open()
        assert dlg.result_paths == [str(tmp_path / "pointers" / "pyr.cogref")] and len(dlg.results) == 2
        shown = [dlg.results_list.item(k) for k in range(dlg.results_list.count())]
        assert "HTTP 404" in shown[1].text() and _signature_free(*(i.text() + i.toolTip() for i in shown))
    finally:
        dlg.deleteLater()


@pytest.fixture()
def add(azure, screen, tmp_path, qc_settings, monkeypatch):  # noqa: F811
    """File > Add Remote Images on the tab of `screen`, for files of the stand-in: add(names, how, images per root).
    Returns their pointers. `add.told`: what the window offered."""
    def add_(names, how, per_root):
        def used(dlg):
            add_.told = [dlg.how_combo.itemText(i) for i in range(dlg.how_combo.count())]
            dlg.urls_edit.setPlainText("\n".join(STORE + "scene/" + n for n in names))
            dlg.folder_edit.setText(str(tmp_path / "pointers"))
            dlg.how_combo.setCurrentIndex(how)
            dlg.batch_spin.setValue(per_root)
            add_.said = (dlg.batch_spin.text(), dlg.batch_spin.isEnabled())
            dlg._check_and_open()
            return dlg.result()
        monkeypatch.setattr(qc_settings.RemoteImagesDialog, "exec_", used)
        screen.pt.open_remote_images()
        return [str(tmp_path / "pointers" / n.replace(".tif", ".cogref")) for n in names]

    add_.files = lambda **looks: [textured(os.path.join(azure.root, n + ".tif"), **dict(
        dict(tile=(64, 64), compression="deflate"), **kw)) for n, kw in looks.items()]
    return add_


def _drawn_right(screen, main, layer, seen=2):  # noqa: F811
    """`layer` is on screen over `main`, and as it shows the same ground, it cannot be told from it."""
    v = screen.viewers()[os.path.basename(main)]
    assert list(v.layer_items) == [VL.norm(layer)], screen.L.said(main, screen.L.layer(main, VL.norm(layer)))
    zoom_in(v, 6.0)
    screen.settled()
    a, b = screen.with_and_without(v)
    assert b.std() > 20 and np.percentile(np.abs(a - b), 99) <= seen


def test_added_as_layers_of_one_viewer(add, screen):  # noqa: F811
    """All in one, or some in each root: the first is the image, and its polygons, the others lie over it."""
    add.files(red={}, nir={}, part=dict(dx=20.0, dy=15.0, w=300, h=200), swir=dict(px=PX * 2, w=W // 2, h=H // 2))
    names = ["red.tif", "nir.tif", "part.tif", "swir.tif"]
    red, nir, part, swir = add(names, 1, 1)
    assert add.told == ["side by side", "as layers, in one viewer"] and add.said == ("all", True)
    screen.loaded("red.cogref")
    assert screen.pt.root_names == ["Remote1"] and dict(screen.pt.multispectral_image_data_groups) == {"Remote1": [red]}
    assert [x["path"] for x in screen.L.layers(red)] == [nir, part, swir]
    _drawn_right(screen, red, nir)
    screen.L.select(red, VL.norm(part))                                       # another line of the list is pressed
    screen.settled()
    _drawn_right(screen, red, part)

    assert add(names, 1, 2) == [red, nir, part, swir] and add.said == ("2", True)
    screen.loaded("red.cogref")
    assert screen.pt.root_names == ["Remote1", "Remote2"]
    assert dict(screen.pt.multispectral_image_data_groups) == {"Remote1": [red], "Remote2": [part]}
    assert [x["path"] for x in screen.L.layers(part)] == [swir]
    screen.pt.next_group()
    screen.loaded("part.cogref")
    assert list(screen.viewers()["part.cogref"].layer_items) == [VL.norm(swir)]


def test_added_side_by_side_as_before(add, screen):  # noqa: F811
    add.files(red={}, nir={}, part=dict(dx=20.0, dy=15.0, w=300, h=200))
    red, nir, part = add(["red.tif", "nir.tif", "part.tif"], 0, 2)
    assert add.said == ("2", True)
    screen.loaded("red.cogref", "nir.cogref")
    assert dict(screen.pt.multispectral_image_data_groups) == {"Remote1": [red, nir], "Remote2": [part]}
    assert not screen.L.layers(red) and not screen.L.layers(nir)


def test_added_over_an_image_on_screen(add, screen, tmp_path, qc_settings):  # noqa: F811
    """The tab keeps its images and what is drawn on them."""
    first, main = textured(tmp_path / "first.tif", seed=4), textured(tmp_path / "main.tif")
    add.files(nir={}, far=dict(dx=1e5))
    screen.open(first, main)
    outline = {"crown": {main: {"points": [(1, 1), (9, 1), (9, 9)]}}}
    screen.pt.all_polygons, root = dict(outline), screen.pt.get_current_root_name()
    nir, far = add(["nir.tif", "far.tif"], 3, 5)
    assert add.told[2:] == ["as layers over first.tif", "as layers over main.tif"] and add.said[1] is False
    screen.settled()
    assert screen.pt.get_current_root_name() == root and sorted(screen.viewers()) == ["first.tif", "main.tif"]
    assert screen.pt.all_polygons == outline
    assert [x["path"] for x in screen.L.layers(main)] == [nir, far] and not screen.L.layers(first)
    _drawn_right(screen, main, nir)
    screen.L.select(main, VL.norm(far))
    screen.settled()
    assert "does not overlap" in screen.L.said(main, screen.L.layer(main, VL.norm(far)))[0]


def test_what_was_chosen_is_offered_again(add, screen, qapp, qc_settings):  # noqa: F811
    offered = lambda: qc_settings.RemoteImagesDialog(None).how_combo.currentData()
    add.files(red={}, nir={})
    assert offered() is None
    add(["red.tif", "nir.tif"], 1, 1)
    screen.loaded("red.cogref")
    assert offered() == ""
    add(["nir.tif"], 2, 1)                                                    # (over this image: that is for this time)
    screen.settled()
    assert offered() == ""
    add(["red.tif"], 0, 1)
    screen.loaded("red.cogref")
    assert offered() is None


def test_the_search_starts_in_the_middle_of_the_view(screen, tmp_path, qc_settings):  # noqa: F811
    from pyproj import Transformer
    from PyQt5 import QtCore
    to_deg = Transformer.from_crs(UTM, 4326, always_xy=True).transform
    at = lambda x, y: pytest.approx(to_deg(X0 + x * PX, Y0 - y * PX)[::-1], abs=2 * PX / 111000)      # (two pixels)
    photo = str(tmp_path / "photo.png")
    __import__("cv2").imwrite(photo, np.zeros((90, 120, 3), np.uint8))
    screen.open(photo)
    assert qc_settings.place_on_screen(screen.pt) is None
    main = textured(tmp_path / "main.tif")
    _photo, v = screen.open(photo, main)
    v.fit_to_window()
    assert qc_settings.place_on_screen(screen.pt) == at(W / 2, H / 2)
    zoom_in(v, 6.0)
    v.centerOn(v._image.mapToScene(QtCore.QPointF(350.0, 160.0)))
    assert qc_settings.place_on_screen(screen.pt) == at(350, 160)
    # an edited image: its middle is that of the part that is left
    (tmp_path / "project").mkdir()
    screen.pt.project_folder = str(tmp_path / "project")
    ax = {"crop_rect": {"x": 60, "y": 40, "width": 400, "height": 300}, "crop_rect_ref_size": {"w": W, "h": H}, "rotate": 90}
    screen.pt._write_json_safely(screen.pt._ax_path_for(main), ax)
    screen.pt.invalidate_caches_for_file(main)
    screen.pt.refresh_viewer(root_name=screen.pt.get_current_root_name())
    screen.loaded("photo.png", "main.tif")
    screen.viewers()["main.tif"].fit_to_window()
    assert qc_settings.place_on_screen(screen.pt) == at(260, 190)


def test_scenes_found_go_into_the_box(qapp, qc_settings, monkeypatch):  # noqa: F811
    from .. import portal_finder_dialog as pfd
    monkeypatch.setattr(pfd.PortalFinderDialog, "run_search", lambda d: None)
    links = [STORE + "{}/{}.tif".format(day, band) for day in (1, 2) for band in ("red", "nir")]

    def used(d):
        d.selected, d.per_scene = [{"kind": "stream", "type": "Scene", "url": u} for u in links[used.first:]], 2
        return d.Accepted
    monkeypatch.setattr(pfd.PortalFinderDialog, "exec_", used)
    dlg = qc_settings.RemoteImagesDialog(None, batch_size=7)
    try:
        used.first = 2
        dlg.find_btn.click()
        assert dlg.urls_edit.toPlainText().split("\n") == links[2:] and dlg.batch_spin.value() == 2
        used.first = 0
        dlg.batch_spin.setValue(4)
        dlg.find_btn.click()                                                  # (the number is the user's now)
        assert dlg.urls_edit.toPlainText().split("\n") == links[2:] + links and dlg.batch_spin.value() == 4
        assert qc_settings.parse_urls(dlg.urls_edit.toPlainText()) == links[2:] + links[:2]
    finally:
        dlg.deleteLater()
