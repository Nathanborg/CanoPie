"""The window "Annotate crowns with Claude" (crown_annotator_dialog.py) and the fields of a project (crown_annotator.py).
The engine has its own tests (test_crown_series.py). No model is called: a stand-in answers."""
import json
import os
import re
import threading

import pytest

from .. import annotator as annot
from .. import crown_annotator as ca
from .. import crown_annotator_dialog as CAD
from .. import crown_outliner as co
from .. import crown_series as CS
from .test_canopy_finder import GSD, OX, OY, _pump, _world, _write_geotiff
from .test_crown_redraw import _circle

pytestmark = [pytest.mark.polygons]

DAYS = ("2019-01-10", "2020-02-20", "2020-08-05", "2021-03-30", "2022-04-10", "2023-05-15", "2024-06-01")
DRAWN = 1                                       # the image whose outline was drawn first


@pytest.fixture(autouse=True)
def settings(own_settings, monkeypatch):
    """The test's own settings, with a key that is none."""
    from PyQt5 import QtCore
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    s = QtCore.QSettings(*own_settings)
    s.setValue(CAD.BACKEND_SETTING, "api")
    s.setValue(CAD.KEY_SETTING, "not-a-key")
    s.sync()
    return s


class Claude:
    """Answers for the API; ``say(date)`` -> the answer for a crown on that date."""

    def __init__(self, say):
        self.say, self.asked = say, []

    def __call__(self, client, text, images, opt, stopper):
        dates = re.findall(r"^\d+: \S+\.jpg, (.+)$", text, re.M)
        self.asked.append((dates, text, opt))
        return co.Answer(text=json.dumps({str(i + 1): self.say(d) for i, d in enumerate(dates)}), cost=0.01,
                         stop_reason="end_turn", model=opt.model)

    def dates(self):
        return [d for ds, _t, _o in self.asked for d in ds]


def _alive(_date="", cover=80):
    return {"status": "alive", "leaf_cover": cover}


@pytest.fixture(scope="module")
def mosaics(tmp_path_factory):
    d, im = tmp_path_factory.mktemp("plot"), _world(400)
    return [_write_geotiff(str(d / ("plot_%s.tif" % day.replace("-", "_"))).replace("\\", "/"), im, OX, OY, GSD) for day in DAYS]


@pytest.fixture
def plot(tmp_path, qapp, mosaics, monkeypatch):
    """(tab, images, what was asked and said): a project of seven orthomosaics with tree1 and tree2 on each of them. No
    viewer is open."""
    from PyQt5 import QtWidgets
    from ..project_tab import ProjectTab
    (tmp_path / "proj").mkdir()
    (tmp_path / "proj" / "project.json").write_text('{"all_polygons": {}}', encoding="utf-8")
    pt = ProjectTab("plot", QtWidgets.QTabWidget())
    pt.project_folder, pt.current_folder_path = str(tmp_path / "proj"), os.path.dirname(mosaics[0])
    pt.multispectral_image_data_groups, pt.multispectral_root_names = {"R1": list(mosaics)}, ["R1"]
    pt.all_polygons = {
        name: {fp: {"points": _circle(x, x, 40).tolist(), "coord_space": "image", "image_ref_size": {"w": 400, "h": 400},
                    "name": name, "root": "1", "type": "polygon",
                    "last_modified": "2026-01-%02d 10:00:00" % (1 if i == DRAWN else 5 + i)} for i, fp in enumerate(mosaics)}
        for name, x in (("tree1", 140), ("tree2", 260))}
    seen = {"question": [], "warning": [], "yes": True, "claude": Claude(_alive)}
    monkeypatch.setattr(co, "_ask_api", lambda *a: seen["claude"](*a))
    monkeypatch.setattr(ca, "make_backend", lambda *_a: object())
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a, **_k: (seen["question"].append(
        a[2]), QtWidgets.QMessageBox.Yes if seen["yes"] else QtWidgets.QMessageBox.No)[1])
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a, **_k: seen["warning"].append(a[2]))
    yield pt, mosaics, seen
    dlg = getattr(pt, "_crown_annotate_dialog", None)
    if dlg is not None:
        dlg.close()
    pt.deleteLater()


def _open(pt, *crowns):
    dlg = pt.show_crown_annotator()
    if crowns:
        dlg.crowns.select(crowns)
    dlg._show_price()
    return dlg


def _run(qapp, dlg):
    dlg.start()
    assert _pump(qapp, 40, lambda: dlg.worker is None)
    dlg._show_price()


def _values(pt, crown, name):
    """What the polygons of a crown hold under a name, by date; "" where they have nothing."""
    return [(rec.get("properties") or {}).get(name, "") for rec in pt.all_polygons[crown].values()]


def _set(pt, crown, fp, name, value):
    """A value entered in the Annotator."""
    store = annot.store_for(pt)
    pid = next(p["id"] for p in store.properties if p["name"] == name)
    store.set_value(crown, fp, pid, value)
    store.write_record(crown, fp, pt.all_polygons[crown][fp], pid)


def _row(dlg, name):
    return next(r for r in range(dlg.table.rowCount()) if dlg.table.item(r, 0).text() == name)


def _tick_field(dlg, name, on=True):
    from PyQt5 import QtCore
    dlg.table.item(_row(dlg, name), 0).setCheckState(QtCore.Qt.Checked if on else QtCore.Qt.Unchecked)


# ── the window ───────────────────────────────────────────────────────────
def test_it_opens_ready_to_fill_in_leaf_cover_and_status_with_the_price(plot):
    pt, imgs, _seen = plot
    dlg = _open(pt)
    assert [cb.isChecked() for cb in dlg.ticks] == [True, True] and not any(f["use"] for f in dlg.fields[2:])
    assert [cb.text() for cb in dlg.ticks] == ["Leaf cover (%)", "Status: alive, leafless, dead, gone"]
    assert not any(s.is_open() for s in (dlg.sec_fields, dlg.sec_images, dlg.sec_claude))
    assert dlg.sec_claude._title == "Claude: Sonnet 5.6, API key saved" and dlg.sec_images._title == "Images and dates (7 of 7)"
    assert dlg.crowns.selected() == ["tree1", "tree2"]                      # none selected before: all
    assert re.match(r"<b>14 crown-dates, about \$0\.0\d</b>$", dlg.price.text()) and dlg.cb_again.isHidden()
    dlg.crowns.select(["tree2"]); dlg._show_price()
    assert "<b>7 crown-dates" in dlg.price.text() and dlg.btn_start.isEnabled()
    dlg.image_list.item(3).setCheckState(0); dlg._show_price()
    assert "<b>6 crown-dates" in dlg.price.text() and dlg.sec_images._title == "Images and dates (6 of 7)"
    dlg.crowns.select([]); dlg._show_price()
    assert "Select the crowns" in dlg.price.text() and not dlg.btn_start.isEnabled()
    dlg.crowns.select(["tree2"])
    for cb in dlg.ticks:
        cb.setChecked(False)
    dlg._show_price()
    assert "Tick what to fill in" in dlg.price.text() and not dlg.btn_start.isEnabled()


def test_the_crowns_selected_in_the_polygon_manager_are_selected_at_opening(plot, monkeypatch):
    pt, _imgs, _seen = plot
    monkeypatch.setattr(pt.polygon_manager, "get_selected_polygon_groups", lambda: ["tree2", "a point"])
    assert _open(pt).crowns.selected() == ["tree2"]


def test_the_price_at_the_model_and_the_login(plot, settings):
    pt, _imgs, _seen = plot
    dlg = _open(pt)

    def dollars():
        dlg._show_price()
        return float(re.search(r"\$([\d.]+)", dlg.price.text()).group(1))
    sonnet = dollars()
    dlg.model.setCurrentIndex(dlg.model.findData("claude-opus-5-6")); dlg._model_chosen()
    assert dollars() == pytest.approx(2 * sonnet, abs=0.011) and "Opus 5.6" in dlg.sec_claude._title
    settings.setValue(CAD.BACKEND_SETTING, "claude-cli"); settings.sync()
    dlg.show_connection(); dlg._show_price()
    assert "counted on your Claude plan" in dlg.price.text() and "your Claude login" in dlg.sec_claude._title
    dlg.close()
    assert CAD.CrownAnnotateDialog(pt).model.currentData() == "claude-opus-5-6"          # kept


def test_a_crown_drawn_while_it_is_open_is_listed(plot):
    pt, imgs, _seen = plot
    dlg = _open(pt, "tree1")
    pt.all_polygons["tree10"] = {imgs[0]: dict(pt.all_polygons["tree1"][imgs[0]], name="tree10")}
    pt.all_polygons["place"] = {imgs[0]: {"points": [[5, 5]], "type": "point", "name": "place"}}
    dlg.refresh_crowns()
    assert dlg.crowns.names() == ["tree1", "tree2", "tree10"] and dlg.crowns.selected() == ["tree1"]
    dlg.highlight_group("tree10")
    assert dlg.crowns.selected() == ["tree10"]
    dlg._show_price()
    assert "<b>1 crown-date," in dlg.price.text()


def test_an_empty_project_opens_too(qapp):
    from PyQt5 import QtWidgets
    from ..project_tab import ProjectTab
    pt = ProjectTab("empty", QtWidgets.QTabWidget())
    dlg = _open(pt)
    assert "No crowns" in dlg.price.text() and not dlg.btn_start.isEnabled()
    dlg.close()
    pt.deleteLater()


# ── a run ────────────────────────────────────────────────────────────────
def test_the_selected_crowns_are_filled_in(plot, qapp):
    pt, imgs, seen = plot
    dlg = _open(pt, "tree1")
    _run(qapp, dlg)
    assert "7 crown-dates of 1 crown" in seen["question"][0] and "(Sonnet 5.6), with your API key" in seen["question"][0]
    assert "at API prices" in seen["question"][0] and "from its outline of 2020-02-20." in seen["question"][0]
    assert [ds for ds, _t, _o in seen["claude"].asked] == [list(DAYS[:5]), list(DAYS[5:])]
    assert (seen["claude"].asked[0][2].model, seen["claude"].asked[0][2].effort) == ("claude-sonnet-5-6", "low")
    assert _values(pt, "tree1", "leaf cover") == [80.0] * 7 and _values(pt, "tree1", "status") == ["alive"] * 7
    assert _values(pt, "tree2", "status") == [""] * 7
    props = {p["name"]: p for p in annot.store_for(pt).properties}
    assert props["leaf cover"]["kind"] == annot.KIND_NUMERIC and props["leaf cover"]["maximum"] == 100
    assert props["status"]["choices"] == ["alive", "leafless", "dead", "gone"] and set(props) == {"leaf cover", "status"}
    assert dlg.report.toPlainText() == "7 crown-dates described, $0.02." and not seen["warning"]
    pt._flush_dirty_polygons()
    files = [f for f in os.listdir(os.path.join(pt.project_folder, "polygons")) if f.startswith("tree1_")]
    saved = json.load(open(os.path.join(pt.project_folder, "polygons", files[0]), encoding="utf-8"))
    assert len(files) == 7 and saved["properties"]["status"] == "alive"
    assert "leaf cover" in open(os.path.join(pt.project_folder, "project.json"), encoding="utf-8").read()


def test_only_what_is_missing_is_asked_and_nothing_entered_by_hand_changes(plot, qapp):
    pt, imgs, seen = plot
    annot.store_for(pt).add_property("leaf cover")
    _set(pt, "tree1", imgs[2], "leaf cover", 33)
    dlg = _open(pt, "tree1")
    assert "<b>7 crown-dates" in dlg.price.text()                           # its status is missing
    _run(qapp, dlg)
    assert _values(pt, "tree1", "leaf cover") == [80.0, 80.0, 33, 80.0, 80.0, 80.0, 80.0]
    assert dlg.price.text() == "Every value is there already." and not dlg.btn_start.isEnabled()
    store = annot.store_for(pt)
    store.clear_value("tree1", imgs[3], next(p["id"] for p in store.properties if p["name"] == "leaf cover"))
    pt.all_polygons["tree1"][imgs[3]]["properties"].pop("leaf cover")
    seen["claude"] = Claude(lambda d: _alive(cover=55))
    dlg._show_price()
    assert "<b>1 crown-date," in dlg.price.text()
    _run(qapp, dlg)
    (dates, text, _opt), = seen["claude"].asked
    assert dates == ["2021-03-30"] and "2019-01-10 alive, 2020-02-20 alive, 2020-08-05 alive" in text
    assert _values(pt, "tree1", "leaf cover") == [80.0, 80.0, 33, 55.0, 80.0, 80.0, 80.0]


@pytest.mark.parametrize("defined", [False, True])
def test_what_was_typed_or_imported_is_kept_also_what_the_annotator_cannot_read(plot, qapp, defined):
    """"felled 2019" and "~40%", typed with "Edit properties", counted as no value: they were asked for and replaced, and a
    typed "dead since" was removed. "Dead", as in a census table, now also counts as dead for the series."""
    pt, imgs, seen = plot
    if defined:
        store = annot.store_for(pt)
        store.add_property("leaf cover")
        store.add_property("status", kind=annot.KIND_CATEGORICAL, choices=["alive", "leafless", "dead", "gone"])
    typed = {0: {"status": "felled 2019 (NBG)", "leaf cover": "~40%", "dead since": "2019, storm"}, 4: {"status": "Dead"}}
    for i, props in typed.items():
        pt.all_polygons["tree1"][imgs[i]]["properties"] = dict(props)
    seen["claude"] = Claude(lambda d: {"status": "dead", "leaf_cover": 0} if d > DAYS[4] else _alive())
    dlg = _open(pt, "tree1")
    assert "<b>6 crown-dates" in dlg.price.text() and "(2)" in dlg.cb_again.text() and not dlg.cb_again.isHidden()
    _run(qapp, dlg)
    assert seen["claude"].dates() == list(DAYS[1:])
    assert "Kept, as typed: '~40%', 'felled 2019 (NBG)', 'Dead' (3 values" in seen["question"][0]
    assert _values(pt, "tree1", "status") == ["felled 2019 (NBG)"] + ["alive"] * 3 + ["Dead", "dead", "dead"]
    assert _values(pt, "tree1", "leaf cover")[:2] == ["~40%", 80.0]
    assert _values(pt, "tree1", "dead since") == ["2019, storm"] + [""] * 3 + [DAYS[4]] * 3
    dlg.cb_again.setChecked(True); dlg._show_price()
    _run(qapp, dlg)
    assert "The values of 7 crown-dates are replaced" in seen["question"][1] and "Kept" not in seen["question"][1]
    assert _values(pt, "tree1", "status") == ["alive"] * 5 + ["dead"] * 2
    assert _values(pt, "tree1", "dead since") == [""] * 5 + [DAYS[5]] * 2 and _values(pt, "tree1", "leaf cover")[0] == 80.0


def test_what_is_typed_while_claude_is_asked_stays(plot, qapp):
    pt, imgs, seen = plot

    def say(date):
        if date == DAYS[2]:
            pt.all_polygons["tree1"][imgs[2]]["properties"] = {"leaf cover": "35"}
        return _alive()
    seen["claude"] = Claude(say)
    _run(qapp, _open(pt, "tree1"))
    assert _values(pt, "tree1", "leaf cover") == [80.0, 80.0, "35"] + [80.0] * 4
    assert _values(pt, "tree1", "status") == ["alive"] * 7


def _on_disk(pt):
    """Every polygon of the project gets its file and is read again when it is needed, as after opening a project."""
    from .. import polygon_bulk, polygon_lod
    for g, fm in pt.all_polygons.items():
        for fp, rec in list(fm.items()):
            path = os.path.join(pt.polygons_folder(), "%s_%s_polygons.json" % (g, os.path.splitext(os.path.basename(fp))[0]))
            polygon_lod.dump_sidecar(path, pt._sidecar_payload(g, fp, rec))
            fm[fp] = polygon_lod.LazyPolygonRecord(polygon_bulk.lazy_meta(rec, g), path)


def test_a_polygon_file_that_cannot_be_read_is_left_alone(plot, qapp, monkeypatch):
    """A sync program held one file while the run was started: the crown was asked about there, and the file was replaced
    by a polygon without an outline."""
    from .. import polygon_lod
    pt, imgs, seen = plot
    _on_disk(pt)
    held, read = pt.all_polygons["tree1"][imgs[3]].source_path, polygon_lod.read_sidecar
    before = open(held, encoding="utf-8").read()
    monkeypatch.setattr(polygon_lod, "read_sidecar", lambda path: None if path == held else read(path))
    dlg = _open(pt, "tree1")
    _run(qapp, dlg)
    pt.save_incremental(update_project_json=False)
    assert seen["claude"].dates() == [d for d in DAYS if d != DAYS[3]] and "1 crown-date left out" in dlg.report.toPlainText()
    assert open(held, encoding="utf-8").read() == before
    # let go of: the next run asks for the one that is missing
    monkeypatch.setattr(polygon_lod, "read_sidecar", read)
    dlg._show_price()
    _run(qapp, dlg)
    pt.save_incremental(update_project_json=False)
    after = json.load(open(held, encoding="utf-8"))
    assert seen["claude"].dates()[6:] == [DAYS[3]]
    assert after["points"] == json.loads(before)["points"] and after["properties"] == {"leaf cover": 80.0, "status": "alive"}


def test_ask_again_replaces_the_values(plot, qapp):
    pt, imgs, seen = plot
    dlg = _open(pt, "tree1")
    _run(qapp, dlg)
    pt.all_polygons["tree1"][imgs[0]]["properties"]["claude_note"] = "an old remark"
    assert not dlg.cb_again.isHidden() and dlg.cb_again.text().endswith("replace them (7)")
    dlg.cb_again.setChecked(True)
    seen["claude"] = Claude(lambda d: {"status": "leafless", "leaf_cover": 5})
    import shutil
    shutil.rmtree(os.path.join(pt.project_folder, "crown_annotator_cache"))
    _run(qapp, dlg)
    assert "The values of 7 crown-dates are replaced." in seen["question"][-1]
    assert "alive" not in seen["claude"].asked[0][1].split("For each date")[0]           # no old answer is told
    assert _values(pt, "tree1", "leaf cover") == [5.0] * 7 and _values(pt, "tree1", "claude_note") == [""] * 7
    assert not dlg.cb_again.isChecked()


def test_a_further_field_is_asked_and_the_rest_stays(plot, qapp):
    pt, _imgs, seen = plot
    dlg = _open(pt, "tree1")
    _run(qapp, dlg)
    _tick_field(dlg, "flower cover")
    dlg._show_price()
    assert "<b>7 crown-dates" in dlg.price.text() and dlg.sec_fields._title == "More fields: flower cover"
    seen["claude"] = Claude(lambda d: {"status": "alive", "leaf_cover": 10, "flower_cover": 25})
    _run(qapp, dlg)
    assert '"flower_cover": 0 to 100' in seen["claude"].asked[0][1]
    assert _values(pt, "tree1", "flower cover") == [25.0] * 7 and _values(pt, "tree1", "leaf cover") == [80.0] * 7


def test_the_death_is_read_from_the_whole_series(plot, qapp):
    pt, imgs, seen = plot
    seen["claude"] = Claude(lambda d: _alive() if d < "2021" else {"status": "dead" if d < "2022" else "gone", "leaf_cover": 0})
    dlg = _open(pt, "tree1")
    _tick_field(dlg, "days dead"); _tick_field(dlg, "dead")
    _run(qapp, dlg)
    assert _values(pt, "tree1", "status") == ["alive"] * 3 + ["dead"] + ["gone"] * 3
    assert _values(pt, "tree1", "leaf cover") == [80.0] * 3 + [0.0] + [None] * 3            # N/A where it is gone
    assert _values(pt, "tree1", "dead since") == [""] * 3 + ["2021-03-30"] * 4
    assert _values(pt, "tree1", "dead") == ["alive"] * 3 + ["dead"] * 4
    assert _values(pt, "tree1", "days dead")[:5] == [None] * 3 + [0, 376]
    assert "(1 of 1 tree; look at them): tree1 2021-03-30." in dlg.report.toPlainText()
    # the user sees that it lives: nothing is asked, the rest follows from the status
    for fp in imgs[3:]:
        _set(pt, "tree1", fp, "status", "alive")
    seen["claude"].asked.clear()
    dlg._show_price()
    assert dlg.btn_start.isEnabled()
    _run(qapp, dlg)
    assert "computes 'dead', 'days dead' again" in seen["question"][-1] and not seen["claude"].asked
    assert _values(pt, "tree1", "dead since") == [""] * 7 and _values(pt, "tree1", "dead") == ["alive"] * 7
    assert _values(pt, "tree1", "days dead") == [None] * 7


def test_an_answer_that_contradicts_the_series_is_marked(plot, qapp):
    pt, _imgs, seen = plot
    seen["claude"] = Claude(lambda d: _alive() if d[:4] != "2022" else {"status": "gone", "leaf_cover": None})
    dlg = _open(pt, "tree1")
    _run(qapp, dlg)
    assert _values(pt, "tree1", "claude check") == [""] * 5 + ["alive, but gone on the image before", ""]
    assert "tree1 2023-05-15, alive, but gone on the image before" in dlg.report.toPlainText()
    assert _values(pt, "tree1", "dead since") == [""] * 7


def test_what_find_canopy_was_told_costs_nothing(plot, qapp):
    pt, imgs, seen = plot
    del pt.all_polygons["tree1"][imgs[6]]                                   # gone there: Find canopy draws no polygon
    rows = ["crown,image,date,status,leaf_cover"]
    for i, fp in enumerate(imgs):
        status, cover = ("alive", 70) if i < 4 else ("unsure", "") if i == 4 else ("gone", "")
        rows.append("tree1,%s,%s,%s,%s" % (os.path.basename(fp), DAYS[i], status, cover))
        if i < 6:
            pt.all_polygons["tree1"][fp]["properties"] = {"redraw status": status, "redraw model": "claude-sonnet-5-6",
                                                          **({"redraw leaf cover": 70.0} if cover else {})}
    open(os.path.join(pt.project_folder, "crown_redraw.csv"), "w", encoding="utf-8-sig").write("\n".join(rows))
    dlg = _open(pt, "tree1")
    assert dlg.price.text() == "<b>6 crown-dates, free</b>: from what Claude said in Find canopy"
    _run(qapp, dlg)
    assert "6 crown-dates: taken from what Claude said in Find canopy, free." in seen["question"][0]
    assert not seen["claude"].asked and _values(pt, "tree1", "leaf cover") == [70.0] * 4 + [None, None]
    assert _values(pt, "tree1", "status") == ["alive"] * 4 + [None, "gone"]
    assert _values(pt, "tree1", "dead since") == [""] * 5 + ["2023-05-15"]
    dlg.crowns.select(["tree1", "tree2"]); dlg._show_price()
    assert "<b>7 crown-dates" in dlg.price.text() and "free" not in dlg.price.text()


def test_no_to_the_question_changes_nothing(plot, qapp):
    pt, _imgs, seen = plot
    seen["yes"] = False
    dlg = _open(pt)
    dlg.start()
    assert dlg.worker is None and not seen["claude"].asked and not annot.store_for(pt).properties
    assert "14 crown-dates of 2 crowns" in seen["question"][0] and _values(pt, "tree1", "status") == [""] * 7


# ── which outline is followed ────────────────────────────────────────────
def _followed(seen):
    return {re.search(r"shows the tree from above \((\S+)\)", t).group(1) for _d, t, _o in seen["claude"].asked}


def test_a_tree_is_followed_from_the_outline_drawn_first_also_later(plot, qapp):
    pt, imgs, seen = plot
    drawn = {fp: r["last_modified"] for fp, r in pt.all_polygons["tree1"].items()}
    dlg = _open(pt, "tree1")
    _run(qapp, dlg)
    assert _followed(seen) == {"2020-02-20"}
    assert all(pt.all_polygons["tree1"][fp]["last_modified"] > was for fp, was in drawn.items())    # writing changed them all
    dlg.close()
    pt._crown_annotate_dialog = None
    for fp in imgs[4:]:
        for name in ("leaf cover", "status"):
            pt.all_polygons["tree1"][fp]["properties"].pop(name)
    seen["claude"].asked.clear()
    dlg = _open(pt, "tree1")
    assert "<b>7 crown-dates" not in dlg.price.text()
    _run(qapp, dlg)
    assert _followed(seen) == {"2020-02-20"} and seen["claude"].dates() == list(DAYS[4:])
    # or from the image one chooses
    dlg.follow.setCurrentIndex(dlg.follow.findText("2023-05-15", flags=__import__("PyQt5.QtCore").QtCore.Qt.MatchStartsWith))
    seen["claude"].asked.clear()
    dlg.cb_again.setChecked(True)
    _run(qapp, dlg)
    assert _followed(seen) == {"2023-05-15"}


def test_an_outline_find_canopy_placed_is_not_followed(plot, qapp):
    from .. import canopy_finder_dialog as D
    pt, imgs, seen = plot
    ref = {"w": 400, "h": 400}
    assert D.save_found_record(pt, "tree1", imgs[DRAWN], _circle(150, 140, 40), ref, replace=True) == "replaced"
    pt.all_polygons["tree1"][imgs[DRAWN]]["last_modified"] = "2020-01-01 00:00:00"
    _run(qapp, _open(pt, "tree1"))
    assert _followed(seen) == {DAYS[0]}                                     # the oldest of the others
    pt._flush_dirty_polygons()
    path = next(os.path.join(pt.project_folder, "polygons", f) for f in os.listdir(os.path.join(pt.project_folder, "polygons"))
                if f.startswith("tree1_plot_2020_02_20"))
    assert json.load(open(path, encoding="utf-8"))["found_by"] == "Find canopy"             # known in the next session too


# ── a run that is disturbed ──────────────────────────────────────────────
def test_a_crown_edited_meanwhile_gets_its_answer(plot, qapp):
    pt, imgs, seen = plot
    asked, go_on = threading.Event(), threading.Event()

    def slow(d):
        asked.set()
        assert go_on.wait(20)
        return _alive()
    seen["claude"] = Claude(slow)
    dlg = _open(pt, "tree1")
    dlg.start()
    assert _pump(qapp, 20, asked.is_set)
    # an edit in a viewer puts another record in its place; a polygon is deleted; a field gets another name
    pt.all_polygons["tree1"][imgs[0]] = dict(pt.all_polygons["tree1"][imgs[0]], points=_circle(141, 141, 42).tolist())
    del pt.all_polygons["tree1"][imgs[6]]
    dlg.fields[0]["name"] = "another name"
    go_on.set()
    assert _pump(qapp, 40, lambda: dlg.worker is None)
    assert _values(pt, "tree1", "leaf cover") == [80.0] * 6 and "another name" not in {
        p["name"] for p in annot.store_for(pt).properties}


def test_closing_the_window_keeps_what_was_answered(plot, qapp, monkeypatch):
    pt, _imgs, seen = plot
    ask = seen["claude"]

    def second_is_slow(client, text, images, opt, stopper):
        if ask.asked:
            stopper.sleep(30)
        return ask(client, text, images, opt, stopper)
    monkeypatch.setattr(co, "_ask_api", second_is_slow)
    dlg = _open(pt, "tree1")
    dlg.start()
    assert _pump(qapp, 30, lambda: _values(pt, "tree1", "status")[4] == "alive")
    dlg.close()
    assert dlg.worker is None and _values(pt, "tree1", "status") == ["alive"] * 5 + ["", ""]
    seen["claude"].asked.clear()
    monkeypatch.setattr(co, "_ask_api", ask)
    _run(qapp, _open(pt, "tree1"))
    assert ask.dates() == list(DAYS[5:])


def test_a_rejected_key_is_said_and_the_window_goes_on(plot, qapp, monkeypatch):
    pt, _imgs, seen = plot

    def refuse(*_a):
        raise SystemExit("The API rejected the key")
    monkeypatch.setattr(co, "_ask_api", refuse)
    dlg = _open(pt)
    _run(qapp, dlg)
    assert "rejected the key" in seen["warning"][0] and "rejected the key" in dlg.report.toPlainText()
    assert dlg.btn_start.isEnabled() and not dlg.btn_stop.isEnabled() and _values(pt, "tree1", "status") == [""] * 7


def test_without_a_key_the_connection_window_is_opened(plot, settings, monkeypatch):
    pt, _imgs, seen = plot
    settings.remove(CAD.KEY_SETTING); settings.sync()
    opened = []
    monkeypatch.setattr(pt, "show_claude_connection", opened.append)
    dlg = _open(pt)
    assert "no API key yet" in dlg.sec_claude._title
    dlg.start()
    assert opened == [dlg] and not seen["question"] and dlg.worker is None


def test_the_filter_of_the_polygon_manager_counts(plot, qapp, monkeypatch):
    """What it leaves out is not listed, or not asked; but the death is read from all dates."""
    from .. import polygon_manager as PM
    pt, imgs, seen = plot
    seen["claude"] = Claude(lambda d: {"status": "dead", "leaf_cover": 0})

    class Filter:
        def keeps(self, group, fp=None):
            return group == "tree1" and fp in imgs[:2]
    flt = Filter()
    monkeypatch.setattr(PM, "polygon_filter", lambda _pt: flt)
    annot.store_for(pt).add_property("status", kind=annot.KIND_CATEGORICAL, choices=["alive", "leafless", "dead", "gone"])
    for fp in imgs[2:]:
        _set(pt, "tree1", fp, "status", "alive")
    dlg = _open(pt)
    assert dlg.crowns.names() == ["tree1"] and "1 left out" in dlg.crowns.count.text() and "<b>2 crown-dates" in dlg.price.text()
    _run(qapp, dlg)
    assert seen["claude"].dates() == list(DAYS[:2]) and _values(pt, "tree1", "dead since") == [""] * 7


# ── the images ───────────────────────────────────────────────────────────
def test_images_are_in_order_of_date_or_as_dragged(plot, qapp):
    from PyQt5 import QtCore
    pt, imgs, seen = plot
    undated = os.path.join(os.path.dirname(imgs[0]), "ortho.tif").replace("\\", "/")
    import shutil
    shutil.copyfile(imgs[0], undated)
    pt.multispectral_image_data_groups["R1"] = [undated] + imgs[::-1]
    pt.all_polygons["tree1"][undated] = dict(pt.all_polygons["tree1"][imgs[0]])
    dlg = _open(pt, "tree1")
    listed = lambda: [dlg.image_list.item(i).data(QtCore.Qt.UserRole) for i in range(dlg.image_list.count())]  # noqa: E731
    assert listed() == imgs + [undated] and dlg.image_list.item(7).text().startswith("no date")
    dlg.image_list.insertItem(0, dlg.image_list.takeItem(7))                # as dragged to the top
    dlg._images_dragged()
    dlg.close()
    pt._crown_annotate_dialog = None
    dlg = _open(pt, "tree1")
    assert listed() == [undated] + imgs                                     # kept
    _run(qapp, dlg)
    assert seen["claude"].dates() == ["date unknown"] + list(DAYS)
    dlg._sort_images()
    assert listed() == imgs + [undated]


def test_the_date_of_a_death_is_read_from_all_images_whichever_are_listed(plot, qapp):
    """After a row of the images had been dragged, the series was the images listed: with one root chosen, "dead since"
    became the first of its images."""
    from PyQt5 import QtCore
    pt, imgs, seen = plot
    pt.multispectral_image_data_groups = {"R1": imgs[:3], "R2": imgs[3:]}
    pt.multispectral_root_names = ["R1", "R2"]
    seen["claude"] = Claude(lambda d: {"status": "alive" if d < DAYS[2] else "dead", "leaf_cover": 0})
    dlg = _open(pt, "tree1")
    dlg._images_dragged()                                                   # dropped where it was
    dlg.root_combo.setCurrentIndex(dlg.root_combo.findData("R2")); dlg._root_chosen()
    lw = dlg.image_list
    lw.insertItem(0, lw.takeItem(3)); dlg._images_dragged()                 # 2024 before 2021
    whole = [os.path.basename(fp)[5:15].replace("_", "-") for fp in dlg._whole_series()]
    assert whole == [*DAYS[:3], DAYS[6], *DAYS[3:6]]                        # among the images of R1
    lw.insertItem(3, lw.takeItem(0)); dlg._images_dragged()
    dlg.crowns.select(["tree1"]); dlg._show_price()
    _run(qapp, dlg)
    assert seen["claude"].dates() == list(DAYS[3:]) and _values(pt, "tree1", "dead since") == [""] * 3 + [DAYS[3]] * 4
    dlg.root_combo.setCurrentIndex(dlg.root_combo.findData(dlg.ALL_ROOTS)); dlg._root_chosen()
    assert [lw.item(i).data(QtCore.Qt.UserRole) for i in range(lw.count())] == imgs
    _run(qapp, dlg)                                                         # R1: the tree was dead before
    dlg.root_combo.setCurrentIndex(dlg.root_combo.findData("R2")); dlg._root_chosen()
    dlg.crowns.select(["tree1"]); dlg.cb_again.setChecked(True); dlg._show_price()
    _run(qapp, dlg)
    assert _values(pt, "tree1", "dead since") == [""] * 2 + [DAYS[2]] * 5


def test_a_crown_that_went_to_another_image_while_the_window_was_closed(plot, qapp):
    """The names and the number of the polygons were the same, so the window kept looking at the image it had left."""
    pt, imgs, seen = plot
    del pt.all_polygons["tree1"][imgs[6]]
    dlg = _open(pt, "tree1")
    dlg.close()
    pt.all_polygons["tree1"][imgs[6]] = pt.all_polygons["tree1"].pop(imgs[0])
    dlg = _open(pt, "tree1")
    assert "<b>6 crown-dates" in dlg.price.text()
    _run(qapp, dlg)
    assert seen["claude"].dates() == list(DAYS[1:])


def test_an_image_not_ticked_is_not_asked_and_its_status_is_told(plot, qapp):
    pt, imgs, seen = plot
    annot.store_for(pt).add_property("status", kind=annot.KIND_CATEGORICAL, choices=["alive", "leafless", "dead", "gone"])
    _set(pt, "tree1", imgs[0], "status", "leafless")
    dlg = _open(pt, "tree1")
    dlg.image_list.item(0).setCheckState(0)
    _run(qapp, dlg)
    assert seen["claude"].dates() == list(DAYS[1:]) and "2019-01-10 leafless" in seen["claude"].asked[0][1]
    assert _values(pt, "tree1", "leaf cover")[0] == ""


# ── the fields ───────────────────────────────────────────────────────────
def test_a_computed_field_brings_what_it_is_read_from(plot):
    pt, _imgs, _seen = plot
    dlg = _open(pt)
    on = lambda: {f["id"] for f in dlg.fields if f["use"]}                  # noqa: E731
    dlg.ticks[1].setChecked(False)
    _tick_field(dlg, "leaf age")
    assert on() == {"leaf cover", "status", "new flush", "new leaf age", "leaf age"} and dlg.ticks[1].isChecked()
    dlg.ticks[1].setChecked(False)
    assert on() == {"leaf cover", "new flush", "new leaf age"}


def test_fields_of_the_users_own(plot, qapp):
    pt, _imgs, seen = plot
    dlg = _open(pt, "tree1")
    dlg.sec_fields.set_open(True)                                           # (what a closed section holds is disabled)
    dlg._add_field(ca.KIND_NUMBER)
    r = dlg.table.rowCount() - 1
    dlg.table.item(r, 0).setText("vine load")
    dlg.table.item(r, 2).setText("0 to 10")
    dlg.definition.setPlainText("How much vine lies on the crown.")
    dlg._add_field(ca.KIND_CHOICE)
    with pytest.raises(ValueError, match="no categories yet"):
        CAD.check_fields([f for f in dlg.fields if f["use"]])
    dlg.table.item(r + 1, 2).setText("round, flat")
    dlg.table.item(r, 2).setText("ten")                                     # cannot be read: said, and it stays
    assert "write the range as 0-100" in dlg.report.toPlainText() and dlg.table.item(r, 2).text() == "0-10"
    assert [f["name"] for f in dlg.fields[-2:]] == ["vine load", "new field"] and dlg.fields[-2]["max"] == 10
    seen["claude"] = Claude(lambda d: {**_alive(), "vine_load": 4, "new_field": "flat"})
    _run(qapp, dlg)
    assert '"vine_load": 0 to 10. How much vine lies on the crown.' in seen["claude"].asked[0][1]
    assert "only their name: new field." in seen["question"][0]
    assert _values(pt, "tree1", "vine load") == [4.0] * 7 and _values(pt, "tree1", "new field") == ["flat"] * 7
    dlg.table.setCurrentCell(r + 1, 0)
    assert dlg.btn_remove.isEnabled()
    dlg._remove_field()
    dlg.close()
    again = CAD.CrownAnnotateDialog(pt)
    f = again.fields[-1]
    assert (f["name"], f["use"], f["description"]) == ("vine load", True, "How much vine lies on the crown.")
    again._add_field(ca.KIND_BOOL)
    again.table.item(again.table.rowCount() - 1, 0).setText("Vine Load")
    with pytest.raises(ValueError, match="same property"):
        CAD.check_fields([f for f in again.fields if f["use"]])


def test_a_built_in_text_can_be_changed_and_put_back(plot):
    pt, _imgs, _seen = plot
    dlg = _open(pt)
    dlg.sec_fields.set_open(True)
    r = _row(dlg, "gap")
    dlg.table.setCurrentCell(r, 0)
    text = dlg.definition.toPlainText()
    assert text == ca.builtin("gap")["description"] and not dlg.btn_remove.isEnabled() and not dlg.btn_reset.isEnabled()
    dlg.definition.setPlainText("A hole in the canopy.")
    assert dlg.btn_reset.isEnabled()
    dlg.close()
    again = CAD.CrownAnnotateDialog(pt)
    assert next(f for f in again.fields if f["id"] == "gap")["description"] == "A hole in the canopy."
    again.table.setCurrentCell(r, 0)
    again._reset_field()
    assert again.definition.toPlainText() == text and not again.btn_reset.isEnabled()
    saved = CAD.fields_to_save(again.fields)
    assert all(set(f) == {"id", "name", "use"} for f in saved)              # CanoPie's own texts are not kept


def test_the_properties_a_project_has_are_used(plot, qapp):
    pt, _imgs, _seen = plot
    store = annot.store_for(pt)
    store.add_property("Leaf cover %")
    store.add_property("leaf age")
    store.add_property("status", kind=annot.KIND_CATEGORICAL, choices=["done", "to do"])
    dlg = _open(pt, "tree1")
    assert [f["name"] for f in dlg.fields[:2]] == ["Leaf cover %", "claude status"]
    assert dlg.ticks[0].text() == "Leaf cover (%), in 'Leaf cover %'"
    _run(qapp, dlg)
    assert _values(pt, "tree1", "Leaf cover %") == [80.0] * 7 and _values(pt, "tree1", "claude status") == ["alive"] * 7
    assert _values(pt, "tree1", "status") == [""] * 7


def test_a_number_field_turns_a_categories_property_into_a_slider(plot, qapp):
    """'leaf cover' was a yes/no category in a project: every number failed ("'80.0' is not a choice of 'leaf cover'")."""
    pt, imgs, seen = plot
    store = annot.store_for(pt)
    pid = store.add_property("leaf cover", kind=annot.KIND_CATEGORICAL, choices=["no", "yes"])
    _set(pt, "tree2", imgs[0], "leaf cover", "yes")
    dlg = _open(pt, "tree1")
    seen["yes"] = False
    with pytest.raises(ValueError, match="cannot hold a number"):
        dlg._ensure_properties(dlg.fields[:1])
    assert store.property(pid)["kind"] == annot.KIND_CATEGORICAL
    seen["yes"] = True
    _run(qapp, dlg)
    assert any("Those values are lost" in q for q in seen["question"])
    assert store.property(pid)["kind"] == annot.KIND_NUMERIC and _values(pt, "tree1", "leaf cover") == [80.0] * 7


def test_a_percentage_in_a_property_of_another_range(plot, qapp):
    """A slider of 0 to 1 or of 0 to 10 made its end of every leaf cover above it: 85 % and 40 % were both 1."""
    pt, imgs, seen = plot
    store = annot.store_for(pt)
    pid = store.add_property("leaf cover", minimum=0, maximum=1, step=0.01)
    _set(pt, "tree1", imgs[0], "leaf cover", 0.3)
    cover = dict(zip(DAYS, (0, 85, 40, 5, 100, 0, 62)))
    seen["claude"] = Claude(lambda d: _alive(cover=cover[d]))
    dlg = _open(pt, "tree1")
    _run(qapp, dlg)
    assert _values(pt, "tree1", "leaf cover") == [0.3, 0.85, 0.4, 0.05, 1.0, 0.0, 0.62]
    assert "85 % is written as 0.85" in seen["question"][0]
    # another range: only after a question
    store.update_property(pid, maximum=10)
    dlg.crowns.select(["tree2"]); dlg._show_price()
    seen["yes"] = False
    with pytest.raises(ValueError, match="goes from 0 to 10 in the Annotator, so it cannot hold Claude's 0 to 100"):
        dlg._ensure_properties(dlg.fields[:1])
    seen["yes"] = True
    _run(qapp, dlg)
    assert any("Make it 0 to 100?" in q for q in seen["question"])
    assert _values(pt, "tree2", "leaf cover") == [0, 85, 40, 5, 100, 0, 62] and _values(pt, "tree1", "leaf cover")[1] == 0.85


def test_match_words_tell_leaf_age_from_leaf_cover():
    m, words = CAD._name_matches, CAD.MATCH_WORDS
    assert m("Leaf cover %", words["leaf cover"]) and m("leaf age", words["leaf age"])
    for n in ("leaf age", "new leaf cover", "total leaf cover"):
        assert not m(n, words["leaf cover"]), n
    assert m("Crown_status", words["crown status"]) and not m("status", words["crown status"])
    assert m("fine twigs", words["fine twigs"]) and m("same crown", words["same crown"]) and m("gap", words["gap"])


def test_no_category_holds_a_comma():
    """The table separates categories with commas: one with a comma came back split in two."""
    assert not [(f["name"], c) for f in ca.DEFAULT_FIELDS for c in f.get("choices") or () if "," in c]


def test_a_total_or_new_leaf_cover_is_not_a_share():
    """'total leaf cover' counted as a share beside 'leaf cover': the shares added up past 100 % and every cover was
    scaled down (85 -> 48.6)."""
    assert ca.default_share("leaf cover") and ca.default_share("Liana cover %")
    for n in ("total leaf cover", "new leaf cover", "young leaf cover", "old leaf cover"):
        assert not ca.default_share(n), n


# ── what a project keeps ─────────────────────────────────────────────────
def test_only_a_change_is_written(plot):
    pt, _imgs, _seen = plot
    path = os.path.join(pt.project_folder, CAD.PROJECT_FILE)
    _open(pt).close()
    assert not os.path.exists(path)
    dlg = _open(pt)
    dlg.ticks[0].setChecked(False)
    dlg.image_list.item(2).setCheckState(0)
    dlg.place.setText("BCI, Panama"); dlg.close()
    data = json.load(open(path, encoding="utf-8"))
    assert data["version"] == 3 and data["place"] == "BCI, Panama" and len(data["unticked"]) == 1
    again = CAD.CrownAnnotateDialog(pt)
    assert not again.ticks[0].isChecked() and again.ticks[1].isChecked() and len(again._ticked_images()) == 6


def _old(name, kind, use=True, **more):
    return {"use": use, "name": name, "kind": kind, "description": "the text of an earlier version", "share": False,
            "permanent": False, "remind_last": False, **more}


def test_a_project_of_before_keeps_its_fields(plot):
    """As in a project of July 2026: what was ticked stays so, "dead" is computed now, the categories an old version had
    split in two are whole again, and the texts are those of this version."""
    pt, _imgs, _seen = plot
    pc, yn, no = dict(min=0.0, max=100.0), ["no", "yes"], ca.KIND_BOOL
    fields = [_old("Leaf cover %", ca.KIND_NUMBER, **pc), _old("flower cover", ca.KIND_NUMBER, **pc),
              _old("liana cover", ca.KIND_NUMBER, False, **pc), _old("dead", no, choices=["alive", "dead"], permanent=True),
              _old("crown present", no, choices=yn), _old("same crown", no, choices=yn),
              _old("crown status", ca.KIND_CHOICE, choices=["leafy", "leafless", "fine twigs intact", "dying", "dead snag", "gone"]),
              _old("leaf age", ca.KIND_NUMBER, False, min=0.0, max=730.0),
              _old("total leaf cover", ca.KIND_NUMBER, **pc)]
    path = os.path.join(pt.project_folder, CAD.PROJECT_FILE)
    json.dump({"version": 2, "defaults_version": 5, "site": CAD.OLD_PLACE, "match_colours": True, "fields": fields},
              open(path, "w", encoding="utf-8"))
    dlg = _open(pt)
    f = {x["id"]: x for x in dlg.fields}
    assert {k for k, x in f.items() if x["use"]} == {"leaf cover", "status", "flower cover", "dead", "same crown", "crown status",
                                                     "own: total leaf cover"}
    assert f["leaf cover"]["name"] == "Leaf cover %" and f["leaf cover"]["description"] == ca.builtin("leaf cover")["description"]
    assert f["dead"]["compute"] and f["leaf age"]["max"] == ca.builtin("leaf age")["max"]
    assert f["crown status"]["choices"] == ca.builtin("crown status")["choices"]
    assert "permanent" not in f["own: total leaf cover"] and not f["own: total leaf cover"]["share"]
    assert dlg.place.text() == "" and "crown present" not in {x["name"] for x in dlg.fields}
    dlg.close()
    assert json.load(open(path, encoding="utf-8"))["version"] == 2          # looked at, not changed
    dlg = _open(pt)
    _tick_field(dlg, "liana cover")
    dlg.close()
    data = json.load(open(path, encoding="utf-8"))
    names = {x["name"]: x["use"] for x in CAD.load_fields(data, [])}
    assert data["version"] == 3 and names["liana cover"] and names["total leaf cover"] and names["Leaf cover %"]


def test_a_text_the_user_wrote_and_a_broken_field_survive_the_upgrade():
    mine = _old("flower cover", ca.KIND_NUMBER, min=0.0, max=50.0)
    mine["description"] = "Only the yellow ones."
    fields = CAD.load_fields({"version": 2, "defaults_version": 8, "fields": [
        mine, _old("status", ca.KIND_CHOICE, choices=["done", "to do"]), _old("odd", ca.KIND_NUMBER, min=5, max=5)]}, [])
    f = {x["id"]: x for x in fields}
    assert (f["flower cover"]["description"], f["flower cover"]["max"]) == ("Only the yellow ones.", 50.0)
    assert f["status"]["name"] == "claude status" and f["own: status"]["choices"] == ["done", "to do"] and "own: odd" not in f
    # a built-in field with a range that cannot be: CanoPie's own, at its place
    fields = CAD.load_fields({"version": 3, "fields": [{"id": "leaf cover", "name": "cover", "use": False, "min": 9, "max": 1}]}, [])
    assert (fields[0]["id"], fields[0]["name"], fields[0]["max"], fields[0]["use"]) == ("leaf cover", "cover", 100.0, False)
    assert fields[1]["id"] == "status" and CS.fields_to_ask(fields) == []
