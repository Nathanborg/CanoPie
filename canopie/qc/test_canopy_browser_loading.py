"""
The canopy browser reads its pictures off the interface's thread, and a remote
image whose server cannot be reached fails quickly, says so and can be retried:
canopie.canopy_browser, remote_raster.http_get, remote_tiles.

Tiles come from the local stand-in of test_remote_tiles, made slow or cut off.
"""
import os
import socket
import threading
import time
import types

import numpy as np
import pytest

from .. import canopy_finder as CF
from .. import raster_reader as rr
from .. import remote_raster as rm
from .. import remote_tiles as rt
from .test_remote_tiles import _Arcgis, _origin_at, pattern, ZDATA

pytestmark = [pytest.mark.io, pytest.mark.polygons]

CROWN = np.array([[700., 500], [1000, 500], [1000, 800], [700, 800]])


class _Net:
    """The stand-in service, with a delay per tile and a name lookup to break."""

    def __init__(self, tmp_path):
        from http.server import ThreadingHTTPServer
        net = self
        self.delay, self.lookup_s, self.down, self.lookups = 0.0, 0.0, False, 0

        class Handler(_Arcgis):
            def do_GET(self):
                if "/tile/" in self.path:
                    time.sleep(net.delay)
                super().do_GET()

        class Server(ThreadingHTTPServer):
            request_queue_size = 128
            daemon_threads = True

        self.srv = Server(("127.0.0.1", 0), Handler)
        self.srv.lock, self.srv.paths = threading.Lock(), []
        self.srv.base = "http://localhost:{}/".format(self.srv.server_address[1])
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.tmp = tmp_path
        self._real = socket.getaddrinfo

    def getaddrinfo(self, *a, **k):
        if self.down:
            self.lookups += 1
            time.sleep(self.lookup_s)
            raise socket.gaierror(11001, "getaddrinfo failed")
        return self._real(*a, **k)

    def cut(self, lookup_s=0.0):
        self.lookup_s, self.down, self.lookups = lookup_s, True, 0
        rm._session().close()                    # no keep-alive connection survives it

    def tiles_asked(self):
        return sum("/tile/" in p for p in self.srv.paths)

    def image(self, name):
        d = self.tmp / name
        d.mkdir()
        p = rm.make_pointer(self.srv.base + "arcgis/rest/services/Test/MapServer", str(d))["path"]
        q = str(d / (name + ".cogref"))
        os.replace(p, q)
        return q


@pytest.fixture
def net(tmp_path, monkeypatch):
    def clean():
        rr.clear_reader_cache()
        rt._SERVICES.clear()
        rm.forget_outages()
        CF._georef_cached.cache_clear()
    clean()
    n = _Net(tmp_path)
    monkeypatch.setattr(socket, "getaddrinfo", n.getaddrinfo)
    yield n
    n.down = False
    n.srv.shutdown()
    n.srv.server_close()
    clean()


@pytest.fixture
def browser(net, qapp):
    from PyQt5 import QtWidgets
    from ..canopy_browser import CanopyBrowser
    fps = [net.image("ortho_{}".format(i)) for i in range(4)]
    for f in fps:
        assert CF.georef(f) is not None and rr.open_reader(f) is not None
    ctx = types.SimpleNamespace(group="c", fp=fps[0], bbox=(200, 400, 1100, 1300), raw_pts=CROWN,
                                gsd=(1.2, 1.2), ax={}, bands=[0, 1, 2])
    results = [[types.SimpleNamespace(has_polygon=True, square=(500, 300, 1200, 1000), raw_pts=CROWN, target_fp=f,
                                      score=0.5, status="found", extra={}), {"group": "c", "root": "R"}, ""]
               for f in fps[1:]]

    class Dlg(QtWidgets.QWidget):
        pt, frames = None, CF.Frames(None)
    dlg = Dlg()
    dlg.results = results
    b = CanopyBrowser(dlg)
    b.open = lambda: (b.set_entries({"c": ctx}, results), b.show())
    b.cols.setValue(2)
    yield b
    b.close()
    _pump(qapp, 30, lambda: not b._reads)
    dlg.deleteLater()


def _pump(qapp, sec, until):
    t = time.time()
    while time.time() - t < sec:
        qapp.processEvents()
        if until():
            return True
        time.sleep(0.01)
    return until()


def _pictures(b):
    return sum(t.pix_item is not None for t, _w in b.tiles)


def _failed(b):
    return sum(t.retry_btn.isVisible() and "Not loaded" in t.note.text() for t, _w in b.tiles)


def test_the_browser_opens_at_once_on_a_slow_source(browser, net, qapp):
    """The page (outlines, buttons) is there before any picture; it was built
    only when the last picture had been read, one after the other."""
    net.delay = 0.5
    t0 = time.perf_counter()
    browser.open()
    dt = time.perf_counter() - t0
    assert dt < 0.5, "opening waited {:.2f} s for the pictures".format(dt)
    assert len(browser.tiles) == 4 and _pictures(browser) == 0
    assert all(t.poly_item is not None and "loading" in t.head.text() for t, _w in browser.tiles)
    # moved before its picture is there: kept, and the picture does not reset the view
    tile = browser.tiles[1][0]
    qapp.processEvents()
    tile.scale(2.0, 2.0)
    scale = tile.view_scale()
    assert _pump(qapp, 30, lambda: _pictures(browser) == 4)
    assert tile.view_scale() == pytest.approx(scale)
    assert not any("loading" in t.head.text() for t, _w in browser.tiles)
    # shown again: from memory
    n = net.tiles_asked()
    browser.refresh_page()
    assert _pictures(browser) == 4 and net.tiles_asked() == n


def test_leaving_a_page_drops_its_reads_and_the_new_page_comes_first(browser, net, qapp):
    net.delay = 0.3
    browser.READERS = 1
    browser._pool.shutdown()
    browser._pool = type(browser._pool)(max_workers=1)
    browser.cols.setValue(1); browser.rows.setValue(1)
    browser.open()
    for p in (1, 2, 3):
        browser.set_page(p)
    assert len(browser._reads) <= 2                       # the running one and the page shown
    assert _pump(qapp, 30, lambda: _pictures(browser) == 1)
    keys = {k[0] for k in browser._pix_cache}
    assert len(keys) <= 2, "pages passed over were read"


def test_a_large_remote_window_is_shown_from_an_overview_first(browser, net, qapp):
    browser.open()
    e = dict(browser.entries[0], x0=0, y0=0, x1=1700, y1=1250)
    assert browser._factors(e) == (pytest.approx(1700 / 600.0), pytest.approx(1700 / 900.0))
    local = dict(e, fp="C:/x/frame.jpg")
    assert browser._factors(local)[0] == browser._factors(local)[1]     # one read for a local image
    assert _pump(qapp, 30, lambda: _pictures(browser) == 4 and not browser._reads)
    browser.entries[0].update(x0=0, y0=0, x1=1340, y1=1000)             # overview (x2) first, then full size
    browser.set_page(0, force=True)
    t = browser.tiles[0][0]
    assert _pump(qapp, 30, lambda: t.pix_item is not None and not browser._reads)
    assert {k[-1] for k in browser._pix_cache if k[3] == 1340} == {False, True}
    assert t.pix_item.pixmap().width() == 1340


def test_a_lost_connection_shows_in_the_tiles_and_retry_reads_them(browser, net, qapp):
    """Nothing blocks, each tile says why, and once the network is back Retry
    shows the real pictures (failed tiles were kept as black pixels)."""
    net.cut(lookup_s=0.1)
    t0 = time.perf_counter()
    browser.open()
    assert time.perf_counter() - t0 < 0.5
    assert _pump(qapp, 20, lambda: _failed(browser) == 4)
    assert "internet connection" in browser.tiles[0][0].note.text() and _pictures(browser) == 0
    net.down = False
    browser.tiles[0][0].retry_btn.click()
    assert _pump(qapp, 20, lambda: _pictures(browser) == 4)
    assert _failed(browser) == 0


def test_a_lost_connection_costs_one_wait_not_one_per_tile(net, monkeypatch):
    """A lookup that fails slowly is not repeated: 49 tiles took 4 rounds x 4
    tries (196 s at ~12 s a lookup)."""
    monkeypatch.setattr(rm, "QUICK_FAILURE_S", 0.3)
    r = rr.open_reader(net.image("ortho"))
    net.cut(lookup_s=0.8)
    t0 = time.perf_counter()
    with pytest.raises(rm.RemoteError, match="tiles could not be read"):
        r.read_window(0, 0, 1700, 1250)
    dt = time.perf_counter() - t0
    assert dt < 2.0, "{:.1f} s".format(dt)
    assert net.lookups <= rm.HTTP_WORKERS
    # the next read does not wait at all
    t0, n = time.perf_counter(), net.lookups
    with pytest.raises(rm.RemoteError, match="cannot be reached"):
        r.read_window(0, 0, 300, 300)
    assert time.perf_counter() - t0 < 0.3 and net.lookups == n


def test_an_answer_just_before_the_connection_is_lost_does_not_double_the_wait(net, monkeypatch):
    """time.monotonic() can move in ~16 ms steps on Windows: the answer that
    came just before a request was taken for one that came during it, and
    every tile waited for a second lookup (32 for 16, seen on GitHub)."""
    from types import SimpleNamespace
    coarse = SimpleNamespace(**{k: getattr(time, k) for k in dir(time) if not k.startswith("_")})
    step = 0.25
    coarse.monotonic = lambda: time.monotonic() // step * step
    monkeypatch.setattr(rm, "time", coarse)
    monkeypatch.setattr(rm, "QUICK_FAILURE_S", 0.3)
    r = rr.open_reader(net.image("ortho"))
    host = net.srv.base.split("/")[2]
    while time.monotonic() % step > 0.02:                   # the start of a step
        time.sleep(0.002)
    assert rm.http_get(net.srv.base + "arcgis/rest/services/Test/MapServer?f=json", timeout=5).ok
    assert host in rm._LAST_ANSWER
    net.cut(lookup_s=0.8)
    with pytest.raises(rm.RemoteError, match="tiles could not be read"):
        r.read_window(0, 0, 1700, 1250)
    assert net.lookups <= rm.HTTP_WORKERS


def test_a_failed_tile_is_an_error_and_never_kept_as_empty_pixels(net):
    r = rr.open_reader(net.image("ortho"))
    ox, oy = _origin_at(ZDATA)
    jj, ii = np.mgrid[0:300, 0:300]
    want = pattern(ox + ii, oy + jj)
    net.cut()
    with pytest.raises(rm.RemoteError):
        r.read_window(0, 0, 300, 300)
    assert r.prefetch_rects([(0, 0, 300, 300)]) == 0
    net.down = False
    rm.forget_outages()
    assert np.array_equal(r.read_window(0, 0, 300, 300), want)


def test_a_service_that_was_unreachable_is_georeferenced_once_it_answers(net):
    """"No georeference" / "no size" was remembered until CanoPie restarted."""
    from .. import canopy_finder_meta as M
    fp = net.image("ortho")
    net.cut()
    assert CF.georef(fp) is None and M.image_size(fp) is None
    net.down = False
    rm.forget_outages()
    assert CF.georef(fp) is not None and M.image_size(fp) is not None


def test_a_quick_failure_is_tried_again(net, monkeypatch):
    import requests
    real, calls = rm._session().get, []

    def flaky(url, **k):
        calls.append(url)
        if len(calls) == 1:
            raise requests.ConnectionError("connection reset")
        return real(url, **k)
    monkeypatch.setattr(rm, "_session", lambda: types.SimpleNamespace(get=flaky))
    r = rm.http_get(net.srv.base + "arcgis/rest/services/Test/MapServer?f=json", timeout=5)
    assert r.status_code == 200 and len(calls) == 2
