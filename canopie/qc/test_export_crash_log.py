"""A CSV export's crash log (faulthandler) is on only while the export runs.

The foreground CSV export turned faulthandler on, dumping ALL threads, and
left it on for the rest of the session; the background export closed the
log file but left faulthandler writing to its descriptor. Windows raises
harmless COM exceptions on its own threads (RPC_E_DISCONNECTED 0x80010108,
RPC_E_SERVER_DIED_DNE 0x80010012, e.g. as a window goes); faulthandler took
each for a crash and walked the main thread's frames from that foreign
thread while they changed -- an access violation (exit code 139), at exit
or at any moment after an export.

Here faulthandler is replaced by a recorder: no real crash handler is
touched, and each assertion is exact.
"""
import os

import pytest

pytestmark = [pytest.mark.io, pytest.mark.contract]


@pytest.fixture()
def fake_faulthandler(monkeypatch):
    import faulthandler
    from canopie import project_tab as ptm
    st = {"on": False, "file": None, "calls": []}

    def enable(file=None, all_threads=True):
        st["calls"].append(("enable", all_threads))
        st["on"], st["file"] = True, file

    def disable():
        f = st["file"]
        st["calls"].append(("disable", bool(f is not None and getattr(f, "closed", False))))
        st["on"] = False
        return True

    monkeypatch.setattr(faulthandler, "is_enabled", lambda: st["on"])
    monkeypatch.setattr(faulthandler, "enable", enable)
    monkeypatch.setattr(faulthandler, "disable", disable)
    assert ptm._EXPORT_CRASH_LOG["n"] == 0, "an earlier export left the crash log counted"
    yield st
    assert ptm._EXPORT_CRASH_LOG["n"] == 0, "an export did not end its crash log"


@pytest.fixture()
def project_tab(qapp, fixtures_ready, tmp_path):
    from .project_builder import build_project_tab
    pt = build_project_tab(str(tmp_path / "project"))
    pt.analysis_options = {}
    yield pt


def test_the_foreground_export_turns_its_crash_log_off(project_tab, fake_faulthandler, tmp_path):
    st = fake_faulthandler
    out = project_tab.save_polygons_to_csv(
        options={"processing_params": ("sequential", 1, False)})
    assert out and os.path.exists(out)
    # on for the crashing thread only; off again -- while its file is still
    # open (disable() came first: "False" = not yet closed)
    assert st["calls"] == [("enable", False), ("disable", False)]
    assert not st["on"] and st["file"].closed
    assert os.path.dirname(st["file"].name) == os.path.dirname(out), "the log sits by the CSV"


def test_the_background_export_turns_its_crash_log_off(project_tab, fake_faulthandler, tmp_path):
    from canopie.project_tab import ExportWorker
    st = fake_faulthandler
    pt = project_tab
    g, fm = next((g, fm) for g, fm in pt.all_polygons.items() if fm)
    fp, rec = next(iter(fm.items()))
    snap = tmp_path / "canopie_csv_export_snapshot"
    snap.mkdir()
    out = str(tmp_path / "bg.csv")
    ExportWorker(pt, out, {"stats": {"mean": True}}, [(g, fp, rec)],
                 {}, [], False, True, "sequential", 1, snapshot_dir=str(snap)).run()
    assert os.path.exists(out)
    assert st["calls"] == [("enable", False), ("disable", False)]
    assert not st["on"] and st["file"].closed
    text = open(st["file"].name, encoding="utf-8").read()
    assert "CSV EXPORT START" in text and "CSV EXPORT END" in text
    # the log no longer sits in the snapshot folder, which is now removed
    assert not snap.exists(), "the export's snapshot folder was left behind"


def test_a_crash_log_someone_else_turned_on_is_left_alone(project_tab, fake_faulthandler):
    """python -X faulthandler, or pytest: the export does not touch it."""
    st = fake_faulthandler
    st["on"] = True
    out = project_tab.save_polygons_to_csv(
        options={"processing_params": ("sequential", 1, False)})
    assert out
    assert st["calls"] == [] and st["on"]


def test_two_exports_at_once_share_one_crash_log(fake_faulthandler, tmp_path):
    """A background export still running when a foreground one ends keeps
    the crash log; the last to end turns it off."""
    from canopie.project_tab import _export_crash_log_begin, _export_crash_log_end
    st = fake_faulthandler
    f1 = _export_crash_log_begin(str(tmp_path / "a.log"))
    f2 = _export_crash_log_begin(str(tmp_path / "b.log"))
    assert f1 is not None and f2 is f1
    _export_crash_log_end()
    assert st["on"] and not f1.closed and st["calls"] == [("enable", False)]
    _export_crash_log_end()
    assert not st["on"] and f1.closed
    assert st["calls"] == [("enable", False), ("disable", False)]
    _export_crash_log_end()             # an extra end does nothing
    assert st["calls"] == [("enable", False), ("disable", False)]
