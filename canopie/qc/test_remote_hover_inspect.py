"""
Hover Inspect on a remote image (.cogref) streams nothing.

Hover Inspect runs on every mouse move over a viewer. On a remote image whose
full-resolution tile under the cursor was not in memory it fetched that tile
in the background -- one more level-0 tile for every tile the mouse crossed.
On the pearson project's Drive COG (512 px tiles of 4 x uint16, ~0.9 MB each)
a 4 s sweep over a zoomed-out view pulled 3.7 MB of full-resolution tiles
while the view itself showed overview level 4: "it streams the full-resolution
image when it should stream the level of the view". Now a hover readout never
downloads; a click still fetches the exact value.

No network: a Range-capable HTTP server on 127.0.0.1 serves a small COG.
"""
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit

import numpy as np
import pytest
import tifffile

from .. import raster_reader as rr
from .. import remote_raster as rm

pytestmark = [pytest.mark.viewer, pytest.mark.io]


class _RangeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_GET(self):
        srv = self.server
        path = os.path.join(srv.root, unquote(urlsplit(self.path).path.lstrip("/")))
        if not os.path.isfile(path):
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        size = os.path.getsize(path)
        m = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range") or "")
        with open(path, "rb") as fh:
            if m:
                start = int(m.group(1))
                end = min(size - 1, int(m.group(2)) if m.group(2) else size - 1)
                fh.seek(start)
                body = fh.read(end - start + 1)
                self.send_response(206)
                self.send_header("Content-Range", "bytes {}-{}/{}".format(start, end, size))
            else:
                body = fh.read()
                self.send_response(200)
        self.send_header("Content-Type", "image/tiff")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return
        with srv.lock:
            srv.requests += 1
            srv.bytes_sent += len(body)


@pytest.fixture(scope="module")
def cog_server(tmp_path_factory):
    """A 1300 x 1000 4-band COG (256 px DEFLATE tiles, two overviews), served
    over HTTP Range requests."""
    root = tmp_path_factory.mktemp("remote_hover")
    yy, xx = np.mgrid[0:1000, 0:1300]
    data = np.stack([(xx * 7 + yy) % 251, (yy * 3) % 241, (xx ^ yy) % 256,
                     (xx + 2 * yy) % 253], axis=-1).astype(np.uint8)
    path = str(root / "ortho.tif")
    with tifffile.TiffWriter(path) as tw:
        tw.write(data, tile=(256, 256), compression="deflate", photometric="minisblack",
                 planarconfig="contig", subifds=2)
        for k in (2, 4):
            tw.write(data[::k, ::k], tile=(256, 256), compression="deflate",
                     photometric="minisblack", planarconfig="contig", subfiletype=1)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    srv.daemon_threads = True
    srv.root = str(root)
    srv.lock = threading.Lock()
    srv.requests = 0
    srv.bytes_sent = 0
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = "http://127.0.0.1:{}/ortho.tif".format(srv.server_address[1])
    yield {"root": root, "srv": srv, "url": url, "size": os.path.getsize(path), "data": data}
    srv.shutdown()
    srv.server_close()


@pytest.fixture()
def remote_image(cog_server, synthetic_project, monkeypatch, tmp_path):
    """(ProjectTab, image_data of a fresh .cogref) with a decimated preview,
    every remote cache empty."""
    from .. import project_tab as ptm
    rm.clear_sources()
    rr.clear_reader_cache()
    monkeypatch.setattr(ptm, "_PREVIEW_LOAD_THRESHOLD_BYTES", 600_000)    # a level-2 preview
    ref = str(tmp_path / "ortho.cogref")
    rm.write_pointer(ref, cog_server["url"], size=cog_server["size"])
    pt = synthetic_project
    for attr in ("_export_image_cache", "_export_cache"):
        c = getattr(pt, attr, None)
        if hasattr(c, "clear"):
            c.clear()
    lite = pt._imagedata_or_fallback(ref)
    assert lite.display_scale == 4.0 and getattr(lite.reader, "is_remote", False)
    yield pt, lite
    _wait_inspect_idle(pt)
    rr.clear_reader_cache()
    rm.clear_sources()


def _pump(seconds, until=None):
    from PyQt5 import QtWidgets
    app = QtWidgets.QApplication.instance()
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        if until is not None and until():
            return True
        time.sleep(0.01)
    return False


def _wait_inspect_idle(pt):
    _pump(15, lambda: not getattr(pt, "_inspect_busy", False))


def _stub_viewer(lite):
    from PyQt5 import QtCore

    class _Viewer(QtCore.QObject):
        pixel_clicked = QtCore.pyqtSignal(object, object)

    v = _Viewer()
    v.image_data = lite
    v.got = []
    v.pixel_clicked.connect(lambda _p, payload: v.got.append(payload))
    return v


def test_a_hover_readout_never_downloads_a_full_resolution_tile(remote_image, cog_server):
    pt, lite = remote_image
    srv, data = cog_server["srv"], cog_server["data"]
    v = _stub_viewer(lite)
    ex, ey = 1001, 777                                  # full-resolution tile (3, 3)

    before = srv.requests
    payload = pt.inspect_export_pixel(v, ex, ey, hover=True)
    assert payload is not None and payload.get("approximate"), payload
    assert all(n.endswith("~") for n in payload["names"])
    # nothing is fetched behind the readout either
    _pump(1.5)
    assert srv.requests == before, \
        "a hover readout downloaded the full-resolution tile under the cursor"
    assert not v.got and not getattr(pt, "_inspect_busy", False)

    # a mouse moving across the image: still nothing
    for k in range(40):
        pt.inspect_export_pixel(v, 40 + 31 * k, 60 + 23 * k, hover=True)
    _pump(1.0)
    assert srv.requests == before, "hovering across the image streamed full-resolution tiles"

    # a click still reads the exact value, in the background
    first = pt.inspect_export_pixel(v, ex, ey)
    assert first is not None and first.get("approximate")
    assert _pump(15, lambda: bool(v.got)), "the clicked pixel's exact value never arrived"
    exact = v.got[-1]
    assert not exact.get("approximate") and exact["pixel"] == (ex, ey)
    assert exact["values"][:4] == [float(x) for x in data[ey, ex, :4]]
    assert srv.requests > before

    # that tile is in memory now: hovering on it is exact at once, offline
    _wait_inspect_idle(pt)
    n = srv.requests
    again = pt.inspect_export_pixel(v, ex + 1, ey, hover=True)
    assert again is not None and not again.get("approximate")
    assert again["values"][:4] == [float(x) for x in data[ey, ex + 1, :4]]
    assert srv.requests == n


def test_the_viewer_asks_for_a_hover_readout_on_a_mouse_move_and_an_exact_one_on_a_click(
        remote_image, cog_server, viewer_factory, monkeypatch):
    """The wiring: ImageViewer.mouseMoveEvent asks with hover=True (no
    download), an Inspect click with hover=False."""
    from PyQt5 import QtCore, QtGui, QtWidgets
    pt, lite = remote_image
    srv = cog_server["srv"]
    v = viewer_factory()
    v.resize(400, 400)
    h, w = lite.image.shape[:2]
    qimg = QtGui.QImage(w, h, QtGui.QImage.Format_RGB32)
    qimg.fill(0)
    v.set_image(QtGui.QPixmap.fromImage(qimg))
    v._image.setPos(0, 0)
    v.image_data = lite
    monkeypatch.setattr(v, "_find_project_owner", lambda: pt)
    asked = []
    real = pt.inspect_export_pixel

    def spy(viewer, ex, ey, hover=False):
        asked.append(bool(hover))
        return real(viewer, ex, ey, hover=hover)
    monkeypatch.setattr(pt, "inspect_export_pixel", spy)

    before = srv.requests
    vp = v.viewport()
    for k in range(25):
        pos = v.mapFromScene(QtCore.QPointF(20 + 11 * k, 15 + 8 * k))
        ev = QtGui.QMouseEvent(QtCore.QEvent.MouseMove, QtCore.QPointF(pos), QtCore.Qt.NoButton,
                               QtCore.Qt.NoButton, QtCore.Qt.NoModifier)
        QtWidgets.QApplication.sendEvent(vp, ev)
    assert len(asked) >= 20 and all(asked), "a mouse move did not ask for a hover readout: {}".format(asked)
    _pump(1.5)
    assert srv.requests == before, "moving the mouse over a remote image streamed tiles"

    asked.clear()
    v.set_inspection_mode(True)
    pos = v.mapFromScene(QtCore.QPointF(250.5, 194.5))
    for kind in (QtCore.QEvent.MouseButtonPress, QtCore.QEvent.MouseButtonRelease):
        QtWidgets.QApplication.sendEvent(vp, QtGui.QMouseEvent(
            kind, QtCore.QPointF(pos), QtCore.Qt.LeftButton, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier))
    assert asked[:1] == [False], "an Inspect click must read the exact value"
    assert _pump(15, lambda: srv.requests > before), "the click fetched nothing"
    v.set_inspection_mode(False)
