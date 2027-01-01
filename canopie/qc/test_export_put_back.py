"""However a CSV export in front of the user ends, the tab is as it was before.

After one that was canceled, or whose file could not be written, the tab stayed "exporting" for the rest of the session: it
kept fewer images in memory, so browsing read them from the disk again and again, the images of the export stayed there as
well, its crash log was never closed, and after a failed save the progress window stayed in front of the program. Every
export, also a good one, left a copy of all its polygons in the temporary folder."""
import builtins
import os
import tempfile
import time

import numpy as np
import pytest
from PyQt5 import QtCore, QtWidgets

from . import test_layer_values as TL
from .test_export_crash_log import fake_faulthandler  # noqa: F401 (a fixture; at its end no crash log may be open)
from .test_refused_tile import WAYS, boxes
from .test_viewer_layers_screen import screen  # noqa: F401 (a fixture)

pytestmark = [pytest.mark.io, pytest.mark.contract]

MEMORY = "_export_cache", "_export_image_cache", "_scene_stats_cache", "_raw_cache", "_bm_expr_cache"
SET_VALUE = QtWidgets.QProgressDialog.setValue           # (conftest.py turns it off; it is where a click on Cancel arrives)


@pytest.fixture
def export(screen, fake_faulthandler, tmp_path, monkeypatch):  # noqa: F811
    """An export of three images in one of the ways, with the progress windows that came up in `export.windows`."""
    pt, seen, windows = screen.pt, boxes(screen, monkeypatch), []
    for folder in ("project", "temp"):
        (tmp_path / folder).mkdir()
    pt.project_folder, pt.project_name = str(tmp_path / "project"), "project"
    pt.all_polygons = {f"crown{i}": {TL.plain(tmp_path, f"{i}.tif", TL.noise(TL.H, TL.W, 3, np.uint8, i)):
                                     TL.record(f"crown{i}", TL.RING)} for i in range(3)}
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "temp"))
    monkeypatch.setattr(QtWidgets.QProgressDialog, "setValue", lambda self, n: SET_VALUE(self, n))
    show = QtWidgets.QProgressDialog.show
    monkeypatch.setattr(QtWidgets.QProgressDialog, "show", lambda self: windows.append(self) or show(self))

    def run(way, **opts):
        return pt.save_polygons_to_csv(options=dict(TL.STATS, processing_params=WAYS[way], **opts))
    run.windows, run.seen, run.temp = windows, seen, tmp_path / "temp"
    return run


def cancel_after_the_first(screen, export, monkeypatch):
    real = screen.pt.process_polygon

    def process(*a, **k):
        out = real(*a, **k)
        assert screen.pt._is_exporting and os.listdir(export.temp)
        QtCore.QMetaObject.invokeMethod(export.windows[-1], "cancel", QtCore.Qt.QueuedConnection)
        time.sleep(0.3 if QtCore.QThread.currentThread() is not screen.qapp.thread() else 0)
        return out
    monkeypatch.setattr(screen.pt, "process_polygon", process)


def refuse_to_write(monkeypatch):
    real = builtins.open

    def refuse(file, mode="r", *a, **k):
        if str(file).endswith(".csv") and "w" in mode:
            raise PermissionError(13, "Permission denied", str(file))
        return real(file, mode, *a, **k)
    monkeypatch.setattr(builtins, "open", refuse)


@pytest.mark.parametrize("way", [w for w in WAYS if w != "in the background"])
@pytest.mark.parametrize("end", ["saved", "canceled", "not written", "an error"])
def test_the_tab_is_as_it_was(screen, export, monkeypatch, fake_faulthandler, way, end):  # noqa: F811
    pt = screen.pt
    if end == "canceled":
        cancel_after_the_first(screen, export, monkeypatch)
    elif end == "not written":
        refuse_to_write(monkeypatch)
    elif end == "an error":
        monkeypatch.setattr(pt, "export_shapefile_bundle", lambda *a, **k: 1 / 0)
        with pytest.raises(ZeroDivisionError):                                    # (the main window tells it)
            export(way, export_shapefile=True)
    path = export(way) if end != "an error" else None
    assert bool(path) == (end == "saved") and [kind for kind, _t in export.seen] == ["critical"] * (end == "not written")
    assert not pt._is_exporting
    assert fake_faulthandler["file"].closed and not fake_faulthandler["on"]
    assert not any(w.isVisible() for w in export.windows) and export.windows
    assert not os.listdir(export.temp)
    assert not [name for name in MEMORY if len(getattr(pt, name, None) or ())]


def test_canceled_before_it_begins(screen, export, monkeypatch):
    real = QtWidgets.QProgressDialog.wasCanceled
    monkeypatch.setattr(QtWidgets.QProgressDialog, "wasCanceled", lambda self: self.windowTitle() == "Export" or real(self))
    assert export("file by file") is None
    assert not getattr(screen.pt, "_is_exporting", False) and not os.listdir(export.temp) and not export.windows


def test_an_export_that_begins_in_another_one(screen, export, monkeypatch):
    """The program goes on while one runs. Each puts back what it changed itself, whichever ends first."""
    real, inner = screen.pt.process_polygon, []

    def process(*a, **k):
        if not inner:
            inner.append(None)
            inner[0] = export("polygon by polygon")
        return real(*a, **k)
    monkeypatch.setattr(screen.pt, "process_polygon", process)
    assert export("file by file") and inner[0]
    assert not screen.pt._is_exporting and not os.listdir(export.temp) and not any(w.isVisible() for w in export.windows)
