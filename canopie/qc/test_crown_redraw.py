"""Find canopy > "Use outline crowns to correct canopy registration": the registered crowns drawn again by Claude.
No model is called: a stand-in answers from the pictures it gets."""
import csv
import json
import os

import cv2
import numpy as np
import pytest
from shapely.geometry import Polygon

from .. import canopy_finder as CF
from .. import crown_annotator as ca
from .. import crown_outliner as co
from .. import crown_redraw as CR
from .test_canopy_finder import (_private_dialog_settings, _private_exif_cache, _pump, _wait_scan,  # noqa: F401
                                 geo_project, scene)

pytestmark = [pytest.mark.polygons]

TREE = (610.0, 420.0, 95.0)              # x, y, radius of the one bright crown of _photo(), px


def _iou(a, b):
    a, b = Polygon(a), Polygon(b)
    return a.intersection(b).area / a.union(b).area


def _circle(x, y, r, n=30):
    a = np.linspace(0, 2 * np.pi, n + 1)[:-1]
    return np.column_stack((x + r * np.cos(a), y + r * np.sin(a)))


def _photo(shift=(0, 0)):
    rng = np.random.default_rng(3)
    im = rng.integers(20, 45, (900, 1200, 3), dtype=np.uint8)
    cv2.circle(im, (int(TREE[0] + shift[0]), int(TREE[1] + shift[1])), int(TREE[2]), (120, 200, 90), -1)
    return cv2.GaussianBlur(im, (0, 0), 1.0)


def _reader(images):
    """Stands for canopy_finder.Frames.read over arrays."""
    def read(fp, ax, x0, y0, x1, y1, bands=None, factor=1.0):
        im = images[fp]
        out, ok = np.zeros((y1 - y0, x1 - x0, 3), im.dtype), np.zeros((y1 - y0, x1 - x0), bool)
        a, b, c, d = max(0, x0), max(0, y0), min(im.shape[1], x1), min(im.shape[0], y1)
        if c > a and d > b:
            out[b - y0:d - y0, a - x0:c - x0] = im[b:d, a:c]
            ok[b - y0:d - y0, a - x0:c - x0] = True
        return out, ok, (1.0, 1.0), (float(x0), float(y0))
    return read


def _look(jpg):
    """The outline of the bright crown in a close-up."""
    im = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    im = cv2.medianBlur(im, 31)
    n, _lab, st, mid = cv2.connectedComponentsWithStats((im[..., 1] > 150).astype(np.uint8))
    k = 1 + int(np.argmax(st[1:, 4]))
    return _circle(*mid[k], np.sqrt(st[k, 4] / np.pi)).round().tolist()


class Claude:
    """Replaces the API call of crown_outliner; ``say``: (number of the date, its JPEG) -> (status, outline)."""

    def __init__(self, say):
        self.say, self.asked = say, []

    def __call__(self, client, text, images, opt, stopper):
        self.asked.append((text, [n for n, _j in images], opt))
        d = {str(i + 1): dict(zip(("status", "cover", "outline"), (lambda st, q, c=85: (st, c, q))(*self.say(i + 1, jpg)))) for i, (_n, jpg) in enumerate(x for x in images if x[0].startswith("date_"))}
        return co.Answer(text=json.dumps(d, separators=(",", ":")), cost=0.01, stop_reason="end_turn", model=opt.model)


def _crown(n_dates, off=(0, 0)):
    ring = _circle(*TREE)
    ts = [CR.Target(i, "t%d" % i, {}, ring + off, 0.1, None, (2015 + i, 3, 0)) for i in range(n_dates)]
    return CR.Crown("tree1", "src", {}, ring, 0.1, None, (2014, 10, 2), ts[::-1])


def _go(monkeypatch, say, crown, images, **kw):
    fake, got = Claude(say), []
    monkeypatch.setattr(co, "_ask_api", fake)
    rep = CR.run(_reader(images), [crown], object(), done=got.append, **kw)
    return rep, {r.key: r for r in got}, fake


def test_a_crown_registered_beside_its_tree_is_moved_onto_it(monkeypatch):
    move = (14, -9)
    images = {"src": _photo(), "t0": _photo(move)}
    crown = _crown(1, off=(-60, 40))
    rep, got, _f = _go(monkeypatch, lambda i, jpg: ("alive", _look(jpg)), crown, images)
    truth = _circle(TREE[0] + move[0], TREE[1] + move[1], TREE[2])
    assert _iou(crown.targets[0].pts, truth) < 0.5
    assert got[0].status == "alive" and _iou(got[0].pts, truth) > 0.9
    assert (rep.asked, rep.drawn, rep.problem) == (1, 1, "") and rep.cost == pytest.approx(0.01)


def test_the_dates_are_asked_in_order_five_at_a_time_at_low_effort(monkeypatch):
    images = {"src": _photo(), **{"t%d" % i: _photo() for i in range(7)}}
    rep, got, fake = _go(monkeypatch, lambda i, jpg: ("alive", _look(jpg)), _crown(7), images, parallel=1)
    assert [n for _t, n, _o in fake.asked] == [["ref.jpg"] + ["date_%d.jpg" % i for i in (1, 2, 3, 4, 5)],
                                               ["ref.jpg", "last.jpg", "date_1.jpg", "date_2.jpg"]]
    assert "2019-03 alive. last.jpg shows it on 2019-03" in fake.asked[1][0] and "Earlier" not in fake.asked[0][0]
    text, _n, opt = fake.asked[0]
    assert "- date_1.jpg: 2015-03\n- date_2.jpg: 2016-03" in text and "(2014-10-02)" in text
    assert "about 42 m wide" in text                    # 2.2 x the 19 m crown
    assert (opt.model, opt.effort) == ("claude-sonnet-5-6", "low")
    assert sorted(got) == list(range(7)) and rep.drawn == 7


def test_a_tree_that_is_gone_has_no_outline_and_an_unsure_or_empty_one_keeps_its_own(monkeypatch):
    images = {"src": _photo(), **{"t%d" % i: _photo() for i in range(4)}}
    says = {1: ("gone", []), 2: ("unsure", _circle(400, 400, 90).tolist()), 3: ("alive", []), 4: ("dead", [[1, 1], [3, 1], [2, 3]])}
    rep, got, _f = _go(monkeypatch, lambda i, jpg: says[i], _crown(4), images)
    assert [got[i].status for i in range(4)] == ["gone", "unsure", "alive", "dead"]
    assert all(got[i].pts is None for i in range(4)) and rep.drawn == 0 and rep.asked == 4


def test_a_tree_that_was_gone_twice_stays_gone_and_the_date_is_to_be_checked(monkeypatch):
    images = {"src": _photo(), **{"t%d" % i: _photo() for i in range(12)}}
    truth = ["alive", "dead", "gone", "gone", "unsure", "alive", "gone"] + ["alive"] * 5
    asked = []

    def say(i, jpg):
        asked.append(i)
        return truth[len(asked) - 1], _look(jpg)
    rep, got, fake = _go(monkeypatch, say, _crown(12), images)
    assert [got[i].status for i in range(12)] == ["alive", "dead", "gone", "gone", "unsure"] + ["gone"] * 7
    assert [i for i in range(12) if got[i].check] == [5, 7, 8, 9, 10, 11] and all(got[i].pts is None for i in range(2, 12))
    assert "does not come back" in fake.asked[1][0] and "2017-03 gone" in fake.asked[1][0] and rep.asked == 12


def test_one_wrong_gone_does_not_end_a_living_tree(monkeypatch):
    images = {"src": _photo(), **{"t%d" % i: _photo() for i in range(4)}}
    says = {1: "gone", 2: "alive", 3: "dead", 4: "alive"}
    _rep, got, _f = _go(monkeypatch, lambda i, jpg: (says[i], _look(jpg)), _crown(4), images)
    assert [got[i].status for i in range(4)] == ["gone", "alive", "dead", "alive"]
    assert "gone on the image before" in got[1].check and "dead on 2017-03" in got[3].check and got[3].pts is not None


def test_the_leaf_cover_comes_with_the_outline(monkeypatch):
    images = {"src": _photo(), **{"t%d" % i: _photo() for i in range(3)}}
    says = {1: ("alive", 92), 2: ("leafless", 5), 3: ("gone", None)}
    _rep, got, fake = _go(monkeypatch, lambda i, jpg: (says[i][0], _look(jpg), says[i][1]), _crown(3), images)
    assert [got[i].cover for i in range(3)] == [92.0, 5.0, None]
    assert CR.LEAF_COVER in fake.asked[0][0] and "OWN living leaves" in CR.LEAF_COVER
    assert CR.parse('{"1":{"status":"alive","cover":140,"outline":[[1,2],[3,4],[5,6]]}}')[1][2] == 100.0


def test_an_answer_of_only_gone_trees_is_an_answer(monkeypatch):
    rep, got, _f = _go(monkeypatch, lambda i, jpg: ("gone", []), _crown(1), {"src": _photo(), "t0": _photo()})
    assert got[0].status == "gone" and not rep.failed


def test_the_complete_dates_of_an_answer_that_was_cut_off_count():
    text = 'Here: {"1":{"status":"alive","outline":[[1,2],[3,4],[5,6]]},"2":{"status":"gone","outline":[]},"3":{"status":"alive","outline":[[1,2],[3'
    got = CR.parse(text)
    assert sorted(got) == [1, 2] and got[1][1].shape == (3, 2) and got[2][0] == "gone" and got[1][2] is None
    assert CR.parse("I cannot see it") is None and CR.parse("{}") is None


def test_a_date_without_pixels_is_not_sent(monkeypatch):
    images = {"src": _photo(), "t0": np.zeros((10, 10, 3), np.uint8), "t1": _photo()}
    _rep, got, fake = _go(monkeypatch, lambda i, jpg: ("alive", _look(jpg)), _crown(2), images)
    assert fake.asked[0][1] == ["ref.jpg", "date_1.jpg"] and list(got) == [1]


def test_a_rejected_key_ends_the_run_and_says_why(monkeypatch):
    def refuse(*_a):
        raise SystemExit("The API rejected the key")
    monkeypatch.setattr(co, "_ask_api", refuse)
    images = {"src": _photo(), **{"t%d" % i: _photo() for i in range(7)}}
    rep = CR.run(_reader(images), [_crown(7)], object(), parallel=1)
    assert "rejected the key" in rep.problem and rep.asked == 0 and not rep.stopped


def test_the_price_grows_with_the_crowns_and_the_model():
    assert 0.5 < CR.estimate(200, crowns=20) < 2.0
    assert CR.estimate(200, "claude-haiku-5-5", 20) < CR.estimate(200, crowns=20) < CR.estimate(200, "claude-opus-5-6", 20)
    assert CR.estimate(5, "unknown") is None


# ---------------------------------------------------------------- the window
@pytest.fixture
def dialog(geo_project, qapp, monkeypatch):  # noqa: F811
    from PyQt5 import QtWidgets
    pt, imgs = geo_project
    pt.polygon_manager.find_canopy_for_group("crown")
    dlg = pt._canopy_finder_dialog
    _wait_scan(qapp, dlg)
    for cb in (dlg.cb_browser, dlg.cb_zoom, dlg.cb_stitch):
        cb.setChecked(False)
    asked, said = [], []
    monkeypatch.setattr(ca, "make_backend", lambda *_a, **_k: object())
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a, **_k: (asked.append(a[2]), dialog_answer[0])[1])
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a, **_k: said.append(a[2]))
    dialog_answer = [QtWidgets.QMessageBox.Yes]
    dlg.t_asked, dlg.t_said, dlg.t_answer = asked, said, dialog_answer
    return dlg, pt, imgs


def _find(qapp, dlg):
    dlg.start()
    assert _pump(qapp, 90, lambda: not dlg.busy())
    _pump(qapp, 0.4)


NEW = _circle(430, 410, 190)


def test_the_tick_is_off_and_nothing_is_asked_without_it(dialog, qapp, monkeypatch):
    dlg, _pt, _imgs = dialog
    fake = Claude(lambda i, jpg: ("alive", NEW.tolist()))
    monkeypatch.setattr(co, "_ask_api", fake)
    assert not dlg.cb_redraw.isChecked() and dlg.redraw_model.currentData() == "claude-sonnet-5-6"
    _find(qapp, dlg)
    assert not fake.asked and not dlg.t_asked and [s for _r, _t, s in dlg.results] == ["saved", "saved"]


def test_the_crown_claude_draws_is_saved_and_a_gone_tree_is_not(dialog, qapp, monkeypatch):
    from ..canopy_finder_dialog import existing_record
    dlg, pt, imgs = dialog
    monkeypatch.setattr(co, "_ask_api", Claude(lambda i, jpg: ("alive", NEW.tolist()) if i == 1 else ("gone", [])))
    dlg.cb_redraw.setChecked(True)
    _find(qapp, dlg)
    assert "1 crown on up to 2 images" in dlg.t_asked[0] and "$0.01" in dlg.t_asked[0]
    by = {r.extra["redrawn"]["status"]: (r, t, s) for r, t, s in dlg.results}
    r, t, s = by["alive"]
    assert s == "saved" and r.status == "found" and r.extra["redrawn"]["drawn"]
    _k, rec = existing_record(pt, "crown", t["fp"])
    assert np.allclose(rec["points"], r.record_points)
    assert rec["properties"] == {"redraw status": "alive", "redraw leaf cover": 85.0, "redraw model": "claude-sonnet-5-6"}
    # in its place on the image: what was drawn at (430, 410) of an 840 px close-up around the registered crown
    P0 = np.asarray(r.extra["before_redraw"]["raw_pts"], float)
    src = np.asarray(dlg.ctxs["crown"].raw_pts, float)
    side = CR.ROOM * np.ptp(src, axis=0).max() * CF.gsd_m(dlg.ctxs["crown"].geo, *src.mean(0))[0] \
        / CF.gsd_m(r.extra["frame"], *P0.mean(0))[0]
    want = (P0.min(0) + P0.max(0)) / 2 + (NEW - 420) * side / 840
    assert _iou(want, r.raw_pts) > 0.7
    r2, t2, s2 = by["gone"]
    assert r2.status == "gone" and not r2.has_polygon and s2 == "" and existing_record(pt, "crown", t2["fp"])[1] is None
    dlg.save_all(ask=False)
    assert existing_record(pt, "crown", t2["fp"])[1] is None
    rows = {d["image"]: d for d in csv.DictReader(open(os.path.join(pt.project_folder, "crown_redraw.csv"), encoding="utf-8-sig"))}
    assert rows[os.path.basename(t["fp"])]["status"] == "alive" and rows[os.path.basename(t["fp"])]["leaf_cover"] == "85.0" and rows[os.path.basename(t2["fp"])]["status"] == "gone"
    texts = {dlg.table.item(i, 3).text() for i in range(2)}
    assert texts == {"alive (drawn by Claude)", "tree gone (Claude)"}


def test_a_key_given_here_is_saved_and_used(dialog, qapp, monkeypatch):
    from .. import claude_connection as CC
    dlg, _pt, _imgs = dialog
    used = []
    monkeypatch.setattr(ca, "make_backend", lambda *a: used.append(a) or object())
    monkeypatch.setattr(co, "_ask_api", Claude(lambda i, jpg: ("alive", NEW.tolist())))

    def paste(self):
        self.key.setText("sk-here "); self._key_edited()
    monkeypatch.setattr(CC.ClaudeConnectionDialog, "exec_", paste)
    assert dlg.btn_key.text() == "Claude: my login…"
    dlg.btn_key.click()
    assert dlg.btn_key.text() == "Claude: API key…"
    dlg.cb_redraw.setChecked(True)
    _find(qapp, dlg)
    assert used == [("api", "sk-here")] and "with your API key" in dlg.t_asked[0]


def test_no_to_the_price_starts_nothing(dialog, qapp, monkeypatch):
    from PyQt5 import QtWidgets
    dlg, _pt, _imgs = dialog
    dlg.t_answer[0] = QtWidgets.QMessageBox.No
    dlg.cb_redraw.setChecked(True)
    dlg.start()
    assert dlg.worker is None and not dlg.results and not dlg.busy()


def test_when_claude_does_not_answer_the_registered_crowns_are_saved(dialog, qapp, monkeypatch):
    dlg, _pt, _imgs = dialog

    def refuse(*_a):
        raise SystemExit("The API rejected the key")
    monkeypatch.setattr(co, "_ask_api", refuse)
    dlg.cb_redraw.setChecked(True)
    _find(qapp, dlg)
    assert [s for _r, _t, s in dlg.results] == ["saved", "saved"] and not any("redrawn" in r.extra for r, _t, _s in dlg.results)
    assert "rejected the key" in dlg.t_said[0] and dlg.btn_find.isEnabled()


def test_crowns_that_would_not_be_saved_are_not_paid_for(dialog, qapp, monkeypatch):
    dlg, _pt, _imgs = dialog
    fake = Claude(lambda i, jpg: ("alive", NEW.tolist()))
    monkeypatch.setattr(co, "_ask_api", fake)
    _find(qapp, dlg)
    dlg.cb_redraw.setChecked(True)
    _find(qapp, dlg)
    assert not fake.asked and [s for _r, _t, s in dlg.results] == ["exists", "exists"]
    dlg.cb_replace.setChecked(True)
    _find(qapp, dlg)
    assert len(fake.asked) == 1 and [s for _r, _t, s in dlg.results] == ["replaced", "replaced"]


def test_closing_the_window_meanwhile_keeps_the_registered_crowns(dialog, qapp, monkeypatch):
    import threading
    from ..canopy_finder_dialog import existing_record
    dlg, pt, imgs = dialog
    asked = threading.Event()

    def slow(client, text, images, opt, stopper):
        asked.set()
        stopper.sleep(30)
    monkeypatch.setattr(co, "_ask_api", slow)
    dlg.cb_redraw.setChecked(True)
    dlg.start()
    assert _pump(qapp, 60, asked.is_set)
    assert existing_record(pt, "crown", imgs[1])[1] is None
    dlg.close()
    _pump(qapp, 0.5)
    assert all(existing_record(pt, "crown", fp)[1] is not None for fp in imgs[1:]) and dlg.redraw_worker is None
