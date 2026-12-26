"""
A reader closed while another thread reads from it.

The reader cache closes the reader it evicts (open_reader, past _MAX_READERS
files) and clear_reader_cache -- a change of display bands -- closes them
all, while a Canopy browser tile, a viewer or an export may be reading from
one in another thread. The close shut the reader's thread pool under the
read: in the user's log (pearson, 2026-12-22, a browser tile of the 2024
Drive COG)

    RuntimeError: cannot schedule new futures after shutdown

and the tile came up as failed. Now a close asked for during a read waits
for the read to end, and a reader closed before its read opens again what
it needs.

No network: the remote case reads a COG served by a Range-capable HTTP
server on 127.0.0.1.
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

pytestmark = [pytest.mark.io]

H, W = 512, 640


def _data():
    yy, xx = np.mgrid[0:H, 0:W]
    return np.stack([(xx * 7 + yy) % 251, (yy * 3) % 241, (xx ^ yy) % 256], axis=-1).astype(np.uint8)


def _tiff(path, tiled=True):
    """A 640 x 512 RGB TIFF: 64 px zlib tiles (80 of them), or plain strips
    the reader memory-maps."""
    data = _data()
    if tiled:
        tifffile.imwrite(str(path), data, tile=(64, 64), compression="zlib", photometric="rgb")
    else:
        tifffile.imwrite(str(path), data, photometric="rgb")
    return data


class _RangeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_GET(self):
        path = os.path.join(self.server.root, unquote(urlsplit(self.path).path.lstrip("/")))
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
            pass


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    root = tmp_path_factory.mktemp("reader_close")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    srv.daemon_threads = True
    srv.root = str(root)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


@pytest.fixture(autouse=True)
def _fresh_caches():
    rr.clear_reader_cache()
    rm.clear_sources()
    yield
    rr.clear_reader_cache()
    rm.clear_sources()


def _image(kind, tmp_path, server, name="a"):
    """(path the reader opens, its pixels): a local tiled TIFF, a local
    memory-mapped one, or a .cogref pointing at a tiled TIFF on the server."""
    if kind == "remote":
        sub = os.path.basename(str(tmp_path))
        os.makedirs(os.path.join(server.root, sub), exist_ok=True)
        tif = os.path.join(server.root, sub, name + ".tif")
        data = _tiff(tif)
        ref = str(tmp_path / (name + ".cogref"))
        rm.write_pointer(ref, "http://127.0.0.1:{}/{}/{}.tif".format(server.server_address[1], sub, name),
                         size=os.path.getsize(tif))
        return ref, data
    path = str(tmp_path / (name + ".tif"))
    return path, _tiff(path, tiled=(kind != "memmap"))


def _hold_at_the_pool(rd):
    """The reader's _pool() hands its pool out, then waits for the test's go:
    the user's reader was closed exactly there, between the two."""
    real = rd._pool
    at, go = threading.Event(), threading.Event()

    def pool():
        p = real()
        at.set()
        go.wait(15)
        return p
    rd._pool = pool
    return at, go


def _read_in_a_thread(rd, *window):
    box = {}

    def read():
        try:
            box["arr"] = rd.read_window(*window, bands=[0, 1, 2])
        except Exception as ex:                       # what the browser caught
            box["error"] = "{}: {}".format(type(ex).__name__, ex)
    t = threading.Thread(target=read, daemon=True)
    t.start()
    return t, box


def _free(path):
    """True when nothing holds the file open: Windows refuses to replace an
    open file."""
    other = path + ".new"
    with open(other, "wb") as fh:
        fh.write(b"x")
    try:
        os.replace(other, path)
        return True
    except PermissionError:
        os.remove(other)
        return False


@pytest.mark.parametrize("kind", ["local", "remote"])
def test_a_close_during_a_read_waits_for_its_end(kind, tmp_path, server):
    path, data = _image(kind, tmp_path, server)
    rd = rr.TiledRasterReader(rr.probe(path))
    at, go = _hold_at_the_pool(rd)
    t, box = _read_in_a_thread(rd, 0, 0, W, H)
    assert at.wait(15), "the read did not go through the thread pool: nothing tested"
    t0 = time.time()
    rd.close()                                         # (the cache evicting it)
    took = time.time() - t0
    go.set()
    t.join(30)
    assert not t.is_alive()
    assert "error" not in box, box.get("error")
    np.testing.assert_array_equal(box["arr"], data)
    assert took < 2.0, "the close held its caller until the read ended"
    # closed when the read ended: pool and file let go
    assert rd._tpool is None and rd._closed
    if kind == "local":
        assert _free(path), "the reader still holds the file after its close"


@pytest.mark.parametrize("how", ["evicted", "cleared"])
def test_the_reader_cache_spares_a_read_under_way(how, tmp_path, server):
    """As in the app: the reader comes from open_reader, and the cache lets
    it go -- more images opened than it keeps, or a change of display bands
    (clear_reader_cache) -- while a browser tile reads from it."""
    path, data = _image("local", tmp_path, server)
    rd = rr.open_reader(path)
    at, go = _hold_at_the_pool(rd)
    t, box = _read_in_a_thread(rd, 32, 16, 600, 500)
    assert at.wait(15)
    if how == "evicted":
        for i in range(rr._MAX_READERS):
            p, _d = _image("local", tmp_path, server, name="other%d" % i)
            assert rr.open_reader(p) is not None
    else:
        rr.clear_reader_cache()
    assert rd not in rr._READERS.values()
    go.set()
    t.join(30)
    assert "error" not in box, box.get("error")
    np.testing.assert_array_equal(box["arr"], data[16:500, 32:600])
    assert rd._closed and _free(path)


@pytest.mark.parametrize("kind", ["local", "memmap", "remote"])
def test_a_reader_closed_before_its_read_opens_again(kind, tmp_path, server):
    """A thread can get a reader from the cache just before the cache closes
    it: the read then opens again what it needs (pool, file handles, memory
    map, the remote handle), and a close after it lets them go again."""
    path, data = _image(kind, tmp_path, server)
    rd = rr.TiledRasterReader(rr.probe(path))
    if kind == "memmap":
        assert rd._memmap is not None
    rd.close()
    arr = rd.read_window(10, 20, 300, 400, bands=[0, 1, 2])
    np.testing.assert_array_equal(arr, data[20:400, 10:300])
    if kind == "memmap":
        assert rd._memmap is not None, "read again without its memory map"
    np.testing.assert_array_equal(rd.read_bands_full([2], level=0), data[:, :, 2:3])
    rd.close()
    assert rd._closed
    if kind != "remote":
        assert _free(path)


def test_a_close_asked_twice_during_a_read_closes_once(tmp_path, server):
    path, data = _image("local", tmp_path, server)
    rd = rr.TiledRasterReader(rr.probe(path))
    closes = []
    real = rd._close_now
    rd._close_now = lambda: (closes.append(1), real())[1]
    at, go = _hold_at_the_pool(rd)
    t, box = _read_in_a_thread(rd, 0, 0, W, H)
    assert at.wait(15)
    rd.close()
    rd.close()
    assert closes == [], "closed under the read"
    go.set()
    t.join(30)
    assert "error" not in box, box.get("error")
    assert closes == [1]
    rd.close()
    assert closes == [1], "an idle reader already closed is closed again"
