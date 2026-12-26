"""The Claude crown annotator's engine (crown_annotator.py) and the parts of
its dialog that keep the field settings: the crown-status defaults (the
tested dead3 rubric), leaf age with the reminder of its last value, final
categories carried forward, empty numbers, and the per-call stats. No model
is called: annotate_crown is replaced by a fake, or the client is a fake
HTTP session."""

import json

import numpy as np
import pytest

from .. import crown_annotator as ca


# ── helpers ──────────────────────────────────────────────────────────────
SQ = [[50.0, 50.0], [150.0, 50.0], [150.0, 150.0], [50.0, 150.0]]


@pytest.fixture(autouse=True)
def _private_connection(monkeypatch):
    """The window saves the connection and the model: never into the user's settings."""
    from PyQt5 import QtCore
    from .. import crown_annotator_dialog as CAD
    store = ("CanoPie_tests", "crown_annotator")
    monkeypatch.setattr(CAD, "SETTINGS_ID", store)
    QtCore.QSettings(*store).clear()
    yield
    QtCore.QSettings(*store).clear()


def _mosaics(tmp_path, dates):
    """One random 200x200 picture per date, named mosaic_<date>.png."""
    import cv2
    rng = np.random.default_rng(3)
    out = []
    for d in dates:
        p = str(tmp_path / ("mosaic_%s.png" % d.replace("-", "_")))
        cv2.imwrite(p, rng.integers(0, 255, (200, 200, 3), dtype=np.uint8))
        out.append(p)
    return out


def _jobs(paths, group="t1", annotate=None):
    return [{"group": group, "filepath": p, "points": SQ, "ref_size": {}, "order": i,
             "annotate": True if annotate is None else annotate[i]} for i, p in enumerate(paths)]


def _field(rubric, name):
    return next(f for f in rubric.fields if f["name"] == name)


# ── the defaults ─────────────────────────────────────────────────────────
def test_the_new_default_fields_and_their_schema():
    names = [f["name"] for f in ca.DEFAULT_FIELDS]
    for n in ("crown status", "gap", "fine twigs", "new flush", "new leaf age", "leaf age", "same crown"):
        assert n in names
    # death is computed from 'crown present'; the asked 'dead' preset is gone
    assert names[:4] == ["image quality", "crown present", "dead", "days dead"]
    assert "dead" not in [f["name"] for f in ca.PRESET_FIELDS]
    assert (ca.RUBRIC_VERSION, ca.DEFAULTS_VERSION) == (11, 8)
    st = next(f for f in ca.DEFAULT_FIELDS if f["name"] == "crown status")
    assert "DEEP SHADOW is evidence" in st["description"]
    assert "A bare crown with intact fine twigs is NOT dead." in st["description"]
    # 'same crown' is asked by default: is the outline still on the first image's tree?
    r = ca.Rubric()
    assert "same crown" in [f["name"] for f in r.fields]
    props = r.tool_schema()["input_schema"]["properties"]
    req = r.tool_schema()["input_schema"]["required"]
    assert props["crown_status"]["enum"] == ca.CROWN_STATUS == [
        "leafy", "leafless (fine twigs intact)", "dying", "dead snag", "gone"]
    for k in ("gap", "fine_twigs", "same_crown", "new_flush"):
        assert props[k]["type"] == "boolean"
    assert props["new_leaf_age"]["type"] == ["number", "null"]             # may be left empty
    assert props["leaf_cover"]["type"] == "number"                          # may not
    # leaf age is computed, never asked
    assert "leaf_age" not in props
    assert {"crown_status", "gap", "fine_twigs", "new_flush", "new_leaf_age", "same_crown"} <= set(req)
    la = _field(r, "leaf age")
    assert la["compute"] == "days_since_flush" and la["nullable"] and not la["remind_last"] and not la["share"]
    assert [f["name"] for f in r.computed_fields()] == ["dead", "days dead", "leaf age"]
    assert r.remind_fields() == []
    # only the computed death is final by default: one 'gone' is not
    assert [f["name"] for f in r.permanent_fields()] == ["dead"]
    # 'crown present' is asked alone, in a second short call (reference + current only)
    assert "crown_present" not in props and [f["name"] for f in r.focus.fields] == ["crown present"]
    fprops = r.focus.tool_schema()["input_schema"]["properties"]
    assert list(fprops) == ["observations", "crown_present", "confidence"]
    assert fprops["crown_present"]["enum"] == ca.CROWN_PRESENT == ["yes", "partly", "no", "cannot tell"]
    assert r.focus.tool_schema()["name"] == "record_crown" and "is it still there?" in r.focus.system_prompt()
    assert r.clean({"crown_status": "leafy"})["crown present"] is None       # filled by the second call
    assert props["image_quality"]["enum"] == ca.IMAGE_QUALITY == ["good", "poor", "unusable"]
    assert "dead" not in props and "days_dead" not in props
    # what the model saw is written first, and there is no note after the answers
    assert list(props)[0] == "observations" and "note" not in props
    assert "Write `observations` FIRST" in r.system_prompt()
    assert r.clean({"observations": "One dome, as on the reference."})["note"] == "One dome, as on the reference."
    old = ca.Rubric(observe=False).tool_schema()["input_schema"]["properties"]
    assert "observations" not in old and list(old)[-1] == "note"
    with pytest.raises(ValueError):          # a computed field without its source
        ca.Rubric([f for f in ca.DEFAULT_FIELDS if f["name"] != "crown present"])
    with pytest.raises(ValueError):          # a computation on the wrong kind of field
        ca.normalise_field({"name": "x", "kind": ca.KIND_NUMBER, "compute": "crown_lost"})
    with pytest.raises(ValueError):
        ca.normalise_field({"name": "x", "kind": ca.KIND_NUMBER, "compute": "nonsense"})


def test_an_empty_number_is_kept_empty():
    r = ca.Rubric()
    for empty in (None, "", "null"):
        out = r.clean({"new_leaf_age": empty, "leaf_cover": 80, "crown_status": "leafy"})
        assert out["new leaf age"] is None and out["leaf age"] is None
    assert r.clean({"new_leaf_age": 300})["new leaf age"] == 120.0           # clamped to the range
    assert "leaf age 45" not in r.describe({"leaf age": 45.0, "leaf cover": 80.0})  # computed: not shown
    assert "new leaf age 12 days" in r.describe({"new leaf age": 12.0})
    assert r.carry_forward({"crown status": "gone", "leaf age": 40.0}) is None   # one 'gone' is not final
    carried = r.carry_forward({"dead": True, "crown status": "gone", "leaf age": 40.0, "leaf cover": 0.0})
    assert carried["leaf age"] is None and carried["leaf cover"] == 0.0 and carried["dead"] is True
    assert carried["days dead"] is None                                     # filled by derive()


# ── leaf age, computed from the flushes ──────────────────────────────────
def _series(rubric, answers):
    """[(date, answer)] -> leaf ages, as annotate_jobs computes them."""
    st, out = {}, []
    for d, a in answers:
        res = dict(a)
        rubric.derive(res, st, ca.parse_date(d))
        out.append(res["leaf age"])
    return out


def test_leaf_age_counts_from_the_flush_and_stops_when_leafless():
    r = ca.Rubric()
    leafy = {"crown status": "leafy", "leaf cover": 85.0, "new flush": False}
    bare = {"crown status": "leafless (fine twigs intact)", "leaf cover": 5.0, "new flush": False}
    got = _series(r, [
        ("2021-01-01", leafy),                                     # no flush seen yet: empty
        ("2021-02-01", bare),                                      # leafless: empty
        ("2021-03-01", dict(leafy, **{"new flush": True, "new leaf age": 10.0})),   # flush: 10
        ("2021-04-01", leafy),                                     # 10 + 31
        ("2021-06-01", dict(leafy, **{"new leaf age": 50.0})),     # no flush: the estimate is ignored
        ("2022-01-01", bare),                                      # leafless again: stops
        ("2022-02-01", leafy),                                     # leafy after leafless: a flush, implied
        ("2022-03-01", leafy),
    ])
    assert got[:2] == [None, None]
    assert got[2] == 10.0 and got[3] == 41.0 and got[4] == 102.0
    assert got[5] is None
    assert got[6] == 16.0                                          # half the 31 days since the bare image
    assert got[7] == 16.0 + 28


def test_leaf_age_is_not_carried_over_a_long_gap_or_through_death():
    r = ca.Rubric()
    leafy = {"crown status": "leafy", "leaf cover": 85.0, "new flush": False}
    flush = dict(leafy, **{"new flush": True, "new leaf age": 20.0})
    assert _series(r, [("2019-03-01", flush), ("2019-06-01", leafy), ("2021-06-01", leafy),
                       ("2021-07-01", leafy)]) == [20.0, 112.0, None, None]
    assert _series(r, [("2019-03-01", flush), ("2019-04-01", dict(leafy, **{"crown status": "gone"})),
                       ("2019-05-01", leafy)]) == [20.0, None, None]
    # a flush estimate older than the gap since the previous image is cut to the gap
    assert _series(r, [("2019-03-01", leafy), ("2019-03-11", dict(flush, **{"new leaf age": 60.0}))]) == [None, 10.0]
    # without a crown status, a low leaf cover counts as leafless
    nostatus = ca.Rubric([f for f in ca.DEFAULT_FIELDS if f["name"] != "crown status"])
    assert _series(nostatus, [("2020-01-01", {"leaf cover": 4.0}), ("2020-03-01", {"leaf cover": 70.0}),
                              ("2020-04-01", {"leaf cover": 75.0})]) == [None, 30.0, 61.0]
    # a month-only date counts from the 15th; no month: no age
    assert _series(r, [("March_2019", flush), ("April_2019", leafy)]) == [20.0, 51.0]
    assert _series(r, [("2019", flush)]) == [None]


def test_annotate_jobs_hands_back_the_computed_leaf_age(tmp_path, monkeypatch):
    paths = _mosaics(tmp_path, ["2021-01-27", "2021-02-25", "2021-03-25", "2021-05-26"])
    status = ["leafy", "leafless (fine twigs intact)", "leafy", "leafy"]
    flush = [False, False, True, False]
    calls = []

    def fake(client, jpg, ctx, model, cache_dir, rubric=None, history=None, current_date="", stats=None):
        if rubric.focused:                                                  # the 'crown present' call
            return {"crown present": "yes", "confidence": 0.8, "note": ""}, False
        calls.append(history)
        i = len(calls) - 1
        return {"crown status": status[i], "leaf cover": 10.0 if i == 1 else 80.0, "new flush": flush[i],
                "new leaf age": 12.0 if flush[i] else None, "leaf age": None,
                "confidence": 0.8, "note": ""}, False
    monkeypatch.setattr(ca, "annotate_crown", fake)
    got = []
    ca.annotate_jobs(_jobs(paths), None, ca.Rubric(), match_colours=False,
                     on_result=lambda j, r, c: got.append(r["leaf age"]))
    assert got == [None, None, 12.0, 12.0 + 62]
    for h in calls:                                                         # never told a leaf age
        assert "leaf age" not in (h or "").replace("new leaf age", "")


# ── the reminder of the last value (any field with remind_last) ──────────
DAYS = {"name": "flush days", "kind": ca.KIND_NUMBER, "min": 0, "max": 730, "nullable": True,
        "remind_last": True, "unit": "days", "since_text": "If the crown has not flushed since",
        "description": "days"}


def test_the_reminder_survives_a_failed_and_a_skipped_date(tmp_path, monkeypatch):
    """No line before a first value; after it, the last recorded value, its
    date, the days since and the value now, even though the dates in between
    failed or were skipped."""
    paths = _mosaics(tmp_path, ["2021-01-27", "2021-02-25", "2021-03-10", "2021-03-15", "2021-03-25"])
    answers = {"2021-01-27": None, "2021-02-25": 45.0, "2021-03-25": 70.0}
    calls = []

    def fake(client, jpg, ctx, model, cache_dir, rubric=None, history=None, current_date="", stats=None):
        calls.append((current_date, history))
        if current_date == "2021-03-10":
            raise RuntimeError("network down")
        if stats is not None:
            stats.update({"seconds": 1.5, "input_tokens": 1000, "output_tokens": 60, "from_cache": False})
        return {"flush days": answers[current_date], "confidence": 0.8, "note": ""}, False
    monkeypatch.setattr(ca, "annotate_crown", fake)
    got = []
    jobs = _jobs(paths, annotate=[True, True, True, False, True])           # 03-15: not annotated
    done, bad = ca.annotate_jobs(jobs, None, ca.Rubric([DAYS]), match_colours=False,
                                 on_result=lambda j, r, c: got.append((j, r, c)))
    assert (done, bad) == (3, 1)
    hist = dict(calls)
    assert hist["2021-01-27"] is None
    assert "Last recorded flush days" not in (hist["2021-02-25"] or "")
    assert "Last recorded flush days: 45 days on 2021-02-25" in hist["2021-03-10"]
    assert ("Last recorded flush days: 45 days on 2021-02-25, 28 days before this image. "
            "If the crown has not flushed since, the flush days is now 73 days.") in hist["2021-03-25"]
    assert [j["stats"]["input_tokens"] for j, _r, _c in got] == [1000, 1000, 1000]
    assert all(j["stats"]["seconds"] == 1.5 for j, _r, _c in got)


def test_the_reminder_takes_a_known_value_and_stops_after_a_year(tmp_path, monkeypatch):
    paths = _mosaics(tmp_path, ["2019-02-01", "2019-03-01", "2021-03-01"])
    calls = []

    def fake(client, jpg, ctx, model, cache_dir, rubric=None, history=None, current_date=""):
        calls.append((current_date, history))
        return {"flush days": None}, False
    monkeypatch.setattr(ca, "annotate_crown", fake)
    jobs = _jobs(paths, annotate=[False, True, True])
    jobs[0]["known"] = {"flush days": 10.0}                                 # filled earlier, by hand
    done, bad = ca.annotate_jobs(jobs, None, ca.Rubric([DAYS]), match_colours=False)
    assert (done, bad) == (2, 0)
    hist = dict(calls)
    assert "flush days: 10 days on 2019-02-01, 28 days before this image" in hist["2019-03-01"]
    assert "the flush days is now 38 days" in hist["2019-03-01"]
    assert "more than a year earlier" in hist["2021-03-01"] and "is now" not in hist["2021-03-01"]
    r = ca.Rubric([DAYS])
    txt = r.remind_text(_field(r, "flush days"), 20.0, (2021, 1, 0), (2021, 2, 15))
    assert "about 31 days before this image" in txt and "now about 51 days" in txt
    assert ca.days_between((2021, 0, 0), (2021, 3, 1)) is None              # year only: no count


# ── final categories ─────────────────────────────────────────────────────
def test_a_final_crown_status_is_carried_forward(tmp_path, monkeypatch):
    """'gone' on a wet-season image ends the series: later dates are not sent.
    Seen only in the dry season, it is not yet final."""
    paths = _mosaics(tmp_path, ["2021-01-10", "2021-03-01", "2021-06-01", "2021-09-01"])
    status = {"2021-01-10": "leafy", "2021-03-01": "gone", "2021-06-01": "gone", "2021-09-01": "leafy"}
    calls = []

    def fake(client, jpg, ctx, model, cache_dir, rubric=None, history=None, current_date=""):
        calls.append(current_date)
        return {"crown status": status[current_date], "gap": True, "leaf age": None,
                "confidence": 0.9, "note": ""}, False
    monkeypatch.setattr(ca, "annotate_crown", fake)
    st = next(f for f in ca.DEFAULT_FIELDS if f["name"] == "crown status")
    assert not ca.normalise_field(st)["permanent"]               # off by default since 2026-11-29
    final = dict(st, permanent=True)
    got = []
    done, bad = ca.annotate_jobs(_jobs(paths), None, ca.Rubric([final]), match_colours=False,
                                 wet_months=set(range(5, 13)), on_result=lambda j, r, c: got.append((j, r, c)))
    assert (done, bad) == (4, 0)
    assert calls == ["2021-01-10", "2021-03-01", "2021-06-01"]              # 09-01: carried
    j, res, cached = got[-1]
    assert res["crown status"] == "gone" and cached is True and "crown status: gone" in res["note"]
    assert j["stats"]["carried"] and j["stats"]["input_tokens"] == 0
    # without the wet-season rule the dry-season 'gone' is final at once
    calls.clear()
    ca.annotate_jobs(_jobs(paths), None, ca.Rubric([final]), match_colours=False)
    assert calls == ["2021-01-10", "2021-03-01"]
    # switched off, or not one of the categories: nothing is final
    off = ca.normalise_field(dict(st, permanent=False))
    assert off["permanent_values"] == ["dead snag", "gone"] and not off["permanent"]
    odd = ca.normalise_field(dict(final, permanent_values=["gone", "not a class"]))
    assert odd["permanent_values"] == ["gone"] and odd["permanent"]
    calls.clear()
    ca.annotate_jobs(_jobs(paths), None, ca.Rubric([off]), match_colours=False)
    assert len(calls) == 4
    # an asked yes/no 'dead' still works as before
    r = ca.Rubric([{"name": "dead", "kind": ca.KIND_BOOL, "choices": ["alive", "dead"], "use": True,
             "permanent": True, "description": "Yes if the tracked tree is dead (asked, as before 2026-11-29)."}])
    assert r.carry_forward({"dead": True})["dead"] is True and r.carry_forward({"dead": False}) is None


# ── stats ────────────────────────────────────────────────────────────────
class _Resp:
    status_code = 200
    text = ""

    def __init__(self, payload, status=200):
        self._p = payload
        self.status_code = status
        self.text = json.dumps(payload) if status != 200 else ""

    def json(self):
        return self._p


class _FakeSession:
    api_key = "test-key"

    def __init__(self):
        self.posts = 0

    def post(self, url, headers=None, json=None, timeout=None):
        self.posts += 1
        return _Resp({"content": [{"type": "tool_use", "name": "record_annotation",
                                   "input": {"leaf_cover": 70, "leaf_age": None, "crown_status": "leafy",
                                             "confidence": 0.7, "note": "ok"}}],
                      "usage": {"input_tokens": 2100, "output_tokens": 88,
                                "cache_creation_input_tokens": 0, "cache_read_input_tokens": 400}})


def test_stats_are_filled_from_the_api_response_and_the_cache(tmp_path):
    client = _FakeSession()
    st = {}
    res, cached = ca.annotate_crown(client, b"jpegbytes", [], cache_dir=str(tmp_path), stats=st)
    assert not cached and res["leaf cover"] == 70.0 and res["leaf age"] is None
    assert st["input_tokens"] == 2100 and st["output_tokens"] == 88
    assert st["cache_read_input_tokens"] == 400 and st["input_tokens_total"] == 2500
    assert st["from_cache"] is False and st["attempts"] == 1 and st["backend"] == "api"
    assert st["seconds"] >= 0.0
    st2 = {}
    res2, cached2 = ca.annotate_crown(client, b"jpegbytes", [], cache_dir=str(tmp_path), stats=st2)
    assert cached2 and res2 == res and client.posts == 1
    assert st2["from_cache"] is True and st2["input_tokens"] == 0 and st2["output_tokens"] == 0
    # stats=None: unchanged behaviour
    assert ca.annotate_crown(client, b"other", [])[0]["crown status"] == "leafy"


def test_stats_from_the_cli_json():
    out = json.dumps({"type": "result", "is_error": False, "total_cost_usd": 0.0123, "duration_ms": 9100,
                      "duration_api_ms": 7000, "num_turns": 3,
                      "usage": {"input_tokens": 12, "output_tokens": 150,
                                "cache_creation_input_tokens": 3000, "cache_read_input_tokens": 9000},
                      "structured_output": {"leaf_cover": 50}})
    st = {}
    assert ca._parse_cli_output(out, st) == {"leaf_cover": 50}
    assert st["output_tokens"] == 150 and st["input_tokens_total"] == 12012
    assert st["cost_usd"] == pytest.approx(0.0123) and st["duration_ms"] == 9100 and st["num_turns"] == 3
    assert ca._parse_cli_output(out) == {"leaf_cover": 50}                  # no stats: as before


def test_annotate_jobs_hands_back_the_real_calls_stats(tmp_path):
    paths = _mosaics(tmp_path, ["2021-01-27", "2021-02-25"])
    got = []
    ca.annotate_jobs(_jobs(paths), _FakeSession(), ca.Rubric(), match_colours=False,
                     cache_dir=str(tmp_path / "cache"), on_result=lambda j, r, c: got.append(j["stats"]))
    # the second date also asks 'crown present' alone (the first has no reference yet): two calls
    assert [s["input_tokens"] for s in got] == [2100, 4200]
    assert all(s["from_cache"] is False and s["seconds"] >= 0 for s in got)


# ── the dialog: matching words, the Remind option, upgrading saved settings ─
def test_match_words_tell_leaf_age_from_leaf_cover():
    from .. import crown_annotator_dialog as CAD
    m = CAD._name_matches
    assert m("Leaf cover %", CAD.MATCH_WORDS["leaf cover"])
    assert not m("leaf age", CAD.MATCH_WORDS["leaf cover"])
    assert not m("new leaf cover", CAD.MATCH_WORDS["leaf cover"])
    assert m("leaf age", CAD.MATCH_WORDS["leaf age"]) and m("Crown_status", CAD.MATCH_WORDS["crown status"])
    assert m("fine twigs", CAD.MATCH_WORDS["fine twigs"]) and m("same crown", CAD.MATCH_WORDS["same crown"])
    assert m("gap", CAD.MATCH_WORDS["gap"])


def test_the_dialog_saves_the_remind_option_and_upgrades_old_settings(synthetic_project, tmp_path, monkeypatch):
    from PyQt5 import QtCore
    from .. import crown_annotator_dialog as CAD
    pf = str(tmp_path / CAD.PROJECT_FILE)
    monkeypatch.setattr(CAD.CrownAnnotateDialog, "_project_file", lambda self: pf)
    dlg = CAD.CrownAnnotateDialog(synthetic_project)
    try:
        fields = {f["name"]: f for f in dlg._fields()}
        assert fields["leaf age"]["compute"] == "days_since_flush" and not fields["leaf cover"]["remind_last"]
        assert fields["leaf age"]["nullable"] and fields["leaf age"]["unit"] == "days"
        assert fields["new flush"]["use"] and fields["new leaf age"]["nullable"]
        assert not fields["crown status"]["permanent"] and fields["crown status"]["permanent_values"] == ["dead snag", "gone"]
        assert fields["dead"]["compute"] == "crown_lost" and fields["dead"]["permanent"]
        assert fields["crown present"]["no_history"] and fields["days dead"]["dead_field"] == "dead"
        row = next(r for r in range(dlg.table.rowCount()) if dlg.table.item(r, 1).text() == "leaf cover")
        st_row = next(r for r in range(dlg.table.rowCount()) if dlg.table.item(r, 1).text() == "crown status")
        assert dlg.table.item(st_row, 5).flags() & QtCore.Qt.ItemIsUserCheckable   # 'Stays' for categories
        dlg.table.item(row, 6).setCheckState(QtCore.Qt.Checked)
        dlg._save_settings(dlg._fields())
    finally:
        dlg.close()
    data = json.load(open(pf, encoding="utf-8"))
    saved = {f["name"]: f for f in data["fields"]}
    assert data["defaults_version"] == ca.DEFAULTS_VERSION
    assert saved["leaf cover"]["remind_last"] and saved["leaf age"]["compute"] == "days_since_flush"
    assert saved["crown status"]["permanent_values"] == ["dead snag", "gone"]
    dlg = CAD.CrownAnnotateDialog(synthetic_project)
    try:
        again = {f["name"]: f for f in dlg._fields()}
        assert again["leaf cover"]["remind_last"] and again["leaf age"]["nullable"]
    finally:
        dlg.close()
    # a file saved before these fields: they are offered, not ticked; an asked
    # 'dead' becomes the computed one, and 'crown present' is ticked with it
    old = [dict(f) for f in ca.DEFAULT_FIELDS if f["name"] == "leaf cover"] + [{"name": "dead", "kind": ca.KIND_BOOL, "choices": ["alive", "dead"], "use": True,
             "permanent": True, "description": "Yes if the tracked tree is dead (asked, as before 2026-11-29)."}]
    json.dump({"version": 2, "defaults_version": 4, "fields": old}, open(pf, "w", encoding="utf-8"))
    dlg = CAD.CrownAnnotateDialog(synthetic_project)
    try:
        up = {f["name"]: f for f in dlg._fields()}
        assert up["dead"]["use"] and up["dead"]["permanent"] and up["dead"]["compute"] == "crown_lost"
        assert up["crown present"]["use"] and not up["days dead"]["use"]
        for n in ("crown status", "gap", "fine twigs", "leaf age", "same crown", "new flush"):
            assert n in up and not up[n]["use"]
        assert up["leaf age"]["compute"] and up["crown status"]["permanent_values"]
    finally:
        dlg.close()
    # a leaf age the model used to give (remind_last): now computed, and what it
    # is computed from is ticked with it
    asked = dict(next(f for f in ca.DEFAULT_FIELDS if f["name"] == "leaf age"), use=True, remind_last=True,
                 description="Age in days of the crown's current leaves ...", max=730)
    asked.pop("compute"); asked.pop("flush_field"); asked.pop("age_field")
    json.dump({"version": 2, "defaults_version": 6, "fields": [asked]}, open(pf, "w", encoding="utf-8"))
    dlg = CAD.CrownAnnotateDialog(synthetic_project)
    try:
        up = {f["name"]: f for f in dlg._fields()}
        assert up["leaf age"]["use"] and up["leaf age"]["compute"] == "days_since_flush"
        assert up["new flush"]["use"] and up["new leaf age"]["use"]
    finally:
        dlg.close()


# ── fixes from a real run (2026-11-28) ───────────────────────────────────
def test_no_category_holds_a_comma():
    """The dialog's field table separates categories with commas: a category
    with a comma came back split in two ('leafless', 'fine twigs intact')."""
    for f in list(ca.DEFAULT_FIELDS) + list(ca.PRESET_FIELDS):
        for c in f.get("choices") or []:
            assert "," not in c, (f["name"], c)


def test_a_total_or_new_leaf_cover_is_not_a_share():
    """'total leaf cover' counted as a share beside 'leaf cover': the shares
    added up past 100 % and every cover was scaled down (85 -> 48.6)."""
    assert ca.default_share("leaf cover") and ca.default_share("Liana cover %")
    for n in ("total leaf cover", "new leaf cover", "young leaf cover", "old leaf cover"):
        assert not ca.default_share(n), n
    from .. import crown_annotator_dialog as CAD
    assert not CAD._name_matches("total leaf cover", CAD.MATCH_WORDS["leaf cover"])


class _NoForcedToolSession(_FakeSession):
    """A model that refuses a forced tool call, as Opus / Sonnet 5.5 do."""

    def __init__(self):
        super().__init__()
        self.bodies = []

    def post(self, url, headers=None, json=None, timeout=None):
        self.bodies.append(json)
        if json.get("tool_choice", {}).get("type") in ("tool", "any"):
            return _Resp({"type": "error", "error": {
                "type": "invalid_request_error",
                "message": "tool_choice: type \"tool\" and \"any\" are not supported for this model."}},
                status=400)
        return super().post(url, headers, json, timeout)


def test_a_model_that_refuses_a_forced_tool_is_asked_without_forcing(monkeypatch):
    monkeypatch.setattr(ca.time, "sleep", lambda s: None)
    monkeypatch.setattr(ca, "_NO_FORCED_TOOL", set())
    client = _NoForcedToolSession()
    st = {}
    res, _c = ca.annotate_crown(client, b"jpg", [], model="claude-some-new-model", stats=st)
    assert res["crown status"] == "leafy"
    assert [b["tool_choice"]["type"] for b in client.bodies] == ["tool", "auto"]
    assert client.bodies[1]["max_tokens"] >= 4000 and "record_annotation" in client.bodies[1]["system"]
    client.bodies.clear()
    ca.annotate_crown(client, b"jpg2", [], model="claude-some-new-model")      # learnt: no 400 again
    assert [b["tool_choice"]["type"] for b in client.bodies] == ["auto"]
    client.bodies.clear()
    ca.annotate_crown(client, b"jpg3", [], model="claude-haiku-5-5")           # Haiku still forced
    assert client.bodies[0]["tool_choice"] == {"type": "tool", "name": "record_annotation"}
    monkeypatch.setattr(ca, "_NO_FORCED_TOOL", {"claude-opus-5-5"})
    client.bodies.clear()
    ca.annotate_crown(client, b"jpg4", [], model="claude-opus-5-5")            # known: never forced
    assert [b["tool_choice"]["type"] for b in client.bodies] == ["auto"]


def test_a_split_crown_status_is_repaired_on_upgrade(synthetic_project, tmp_path, monkeypatch):
    from .. import crown_annotator_dialog as CAD
    pf = str(tmp_path / CAD.PROJECT_FILE)
    monkeypatch.setattr(CAD.CrownAnnotateDialog, "_project_file", lambda self: pf)
    st = dict(next(f for f in ca.DEFAULT_FIELDS if f["name"] == "crown status"), use=True,
              choices=["leafy", "leafless", "fine twigs intact", "dying", "dead snag", "gone"],
              description="older text")
    json.dump({"version": 2, "defaults_version": 5, "fields": [st]}, open(pf, "w", encoding="utf-8"))
    dlg = CAD.CrownAnnotateDialog(synthetic_project)
    try:
        f = next(x for x in dlg._fields() if x["name"] == "crown status")
        assert f["choices"] == ca.CROWN_STATUS and f["use"]
    finally:
        dlg.close()


def test_a_number_field_turns_a_categories_property_into_a_slider(synthetic_project, tmp_path, monkeypatch):
    """'leaf cover' existed as a yes/no category: every number failed
    ("'80.0' is not a choice of 'leaf cover'")."""
    from PyQt5 import QtWidgets
    from .. import annotator as annot
    from .. import crown_annotator_dialog as CAD
    monkeypatch.setattr(CAD.CrownAnnotateDialog, "_project_file", lambda self: str(tmp_path / CAD.PROJECT_FILE))
    dlg = CAD.CrownAnnotateDialog(synthetic_project)
    try:
        store = dlg._store()
        pid = store.add_property("leaf cover", kind=annot.KIND_CATEGORICAL, choices=["no", "yes"])
        leaf = next(f for f in dlg._fields() if f["name"] == "leaf cover")
        # crowns hold a category: asked first; No keeps it and stops the run with a message
        group, fp = next((g, k) for g, d in synthetic_project.all_polygons.items() for k in d)
        store.set_value(group, fp, pid, "yes")
        monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a, **k: QtWidgets.QMessageBox.No)
        with pytest.raises(ValueError, match="categories property"):
            dlg._ensure_properties([leaf])
        assert store.property(pid)["kind"] == annot.KIND_CATEGORICAL
        monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a, **k: QtWidgets.QMessageBox.Yes)
        pairs, _conf = dlg._ensure_properties([leaf])
        p = store.property(pid)
        assert pairs[0][1] == pid and p["kind"] == annot.KIND_NUMERIC and p["maximum"] == 100
        assert store.get_value(group, fp, pid) is annot.MISSING           # the 'yes' was cleared
        store.set_value(group, fp, pid, 80)                    # the answer now goes in
        assert store.get_value(group, fp, pid) == 80
    finally:
        dlg.close()


def test_the_first_image_of_a_tree_is_always_the_reference(synthetic_project, tmp_path, monkeypatch):
    """Annotating one root (or one image) still shows the model the tree as it
    was first drawn: its first image in the project joins the run, not annotated."""
    from .. import crown_annotator_dialog as CAD
    monkeypatch.setattr(CAD.CrownAnnotateDialog, "_project_file", lambda self: str(tmp_path / CAD.PROJECT_FILE))
    pt = synthetic_project
    roots = list(pt.multispectral_root_names)
    first_fp = pt.multispectral_image_data_groups[roots[0]][0]
    later_fp = pt.multispectral_image_data_groups[roots[-1]][0]
    g = next(grp for grp, fm in pt.all_polygons.items() if first_fp in fm
             and (fm[first_fp].get("type") == "polygon") and len(fm[first_fp].get("points") or []) >= 3)
    # the crown on a later root exists only for this test: the project is shared
    monkeypatch.setitem(pt.all_polygons[g], later_fp, dict(pt.all_polygons[g][first_fp]))
    dlg = CAD.CrownAnnotateDialog(pt)
    try:
        dlg.root_combo.setCurrentIndex(dlg.root_combo.findData(str(roots[-1])))
        for i in range(dlg.tree_list.count()):
            it = dlg.tree_list.item(i)
            it.setCheckState(2 if it.text() == g else 0)
        used = [f for f in dlg._fields() if f["use"]]
        jobs, _odd = dlg._build_jobs(used)
        mine = [j for j in jobs if j["group"] == g]
        refs = [j for j in mine if j.get("reference_only")]
        assert len(refs) == 1 and refs[0]["key"] == first_fp
        assert refs[0]["order"] < min(j["order"] for j in mine if not j.get("reference_only"))
        assert refs[0]["annotate"] is False
        # annotating the first root itself: nothing added
        dlg.root_combo.setCurrentIndex(dlg.root_combo.findData(str(roots[0])))
        jobs, _odd = dlg._build_jobs(used)
        assert not [j for j in jobs if j.get("reference_only")]
    finally:
        dlg.close()


def test_a_yes_no_written_in_words_is_read():
    r = ca.Rubric()
    out = r.clean({"same_crown": "yes", "gap": "False", "fine_twigs": 1, "new_flush": "no", "crown_status": "leafy"})
    assert out["same crown"] is True and out["gap"] is False and out["fine twigs"] is True
    assert out["new flush"] is False
    assert r.clean({"same_crown": "maybe"})["same crown"] is None
    dead = ca.Rubric([{"name": "dead", "kind": ca.KIND_BOOL, "choices": ["alive", "dead"], "description": "x"}])
    assert dead.clean({"dead": "dead"})["dead"] is True and dead.clean({"dead": "alive"})["dead"] is False


# ── death computed from 'crown present' (BCI orthomosaics, 2026-11-29) ───
def _deaths(rubric, answers):
    """[(date, crown present)] -> [(dead, days dead, dead since)] and the
    images a later one confirmed (the backfill), as annotate_jobs runs them."""
    st, out, back = {}, [], []
    for i, (d, v) in enumerate(answers):
        res = {"crown present": v}
        rubric.derive(res, st, ca.parse_date(d))
        if rubric.take_backfill(st):
            back.append(i - 1)
        out.append((res["dead"], res["days dead"], res.get("dead since")))
    return out, back


def test_a_tree_is_dead_from_the_first_of_two_missing_crowns():
    r = ca.Rubric()
    got, back = _deaths(r, [("2017-01-10", "yes"), ("2018-03-01", "no"), ("2018-10-26", "no"),
                            ("2019-11-28", "yes"), ("2021-05-26", "partly")])
    assert got == [(False, None, None), (False, None, None), (True, 239.0, "2018-03-01"),
                   (True, 637.0, "2018-03-01"), (True, 1182.0, "2018-03-01")]      # regrowth does not revive it
    assert back == [1]                                                          # 2018-03-01 marked afterwards
    # one 'no' alone, or a run broken by another answer: alive
    got, back = _deaths(r, [("2017-01-10", "no"), ("2017-07-01", "cannot tell"), ("2018-01-10", "no"),
                            ("2018-07-01", "yes"), ("2019-03-01", "no")])
    assert [g[0] for g in got] == [False, False, False, False, False] and back == []
    # no answer: unknown, and the run is broken
    got, _ = _deaths(r, [("2017-01-10", "no"), ("2017-07-01", None), ("2018-01-10", "no")])
    assert [g[0] for g in got] == [False, None, False]
    # the leaf age stops on a dead crown
    st = {}
    for d, v in [("2019-01-10", "no"), ("2019-03-01", "no")]:
        res = {"crown present": v, "crown status": "leafy", "leaf cover": 80.0, "new flush": True,
               "new leaf age": 10.0}
        r.derive(res, st, ca.parse_date(d))
    assert res["dead"] is True and res["leaf age"] is None


def test_the_death_is_dated_from_the_first_no_of_the_doubtful_run():
    """'no' and 'partly' alternating on a standing snag, then two 'no': dead
    from the first 'no' of that run, and every image of it marked."""
    r = ca.Rubric()
    dates = ["2017-01-10", "2018-03-01", "2018-10-26", "2019-03-01", "2019-11-28", "2020-07-15"]
    st, back = {}, []
    for i, (d, v) in enumerate(zip(dates, ["yes", "no", "partly", "cannot tell", "no", "no"])):
        res = {"crown present": v}
        r.derive(res, st, ca.parse_date(d), i)
        back += r.take_backfill(st)
    assert res["dead"] is True and res["dead since"] == "2018-03-01" and res["days dead"] == 867.0
    assert [u["_ref"] for u in back] == [1, 2, 3, 4]
    assert [u["days dead"] for u in back] == [0.0, 239.0, 365.0, 637.0]
    # a 'yes' ends the run: dated from the 'no' after it
    st, back = {}, []
    for i, (d, v) in enumerate(zip(dates, ["no", "yes", "partly", "no", "no", "yes"])):
        res = {"crown present": v}
        r.derive(res, st, ca.parse_date(d), i)
        back += r.take_backfill(st)
    assert res["dead since"] == "2019-03-01" and [u["_ref"] for u in back] == [3]
    # 'partly' alone never makes a tree dead
    st = {}
    for i, d in enumerate(dates):
        res = {"crown present": "partly"}
        r.derive(res, st, ca.parse_date(d), i)
    assert res["dead"] is False


def test_an_unusable_image_is_skipped_by_the_death_rule(tmp_path, monkeypatch):
    """A smeared or cloudy image between two missing crowns neither breaks
    the run nor counts in it, and the death goes back to the right image."""
    r = ca.Rubric()
    st, dead = {}, []
    for i, (d, q, v) in enumerate([("2018-01-10", "good", "yes"), ("2018-03-01", "poor", "no"),
                                   ("2018-07-01", "unusable", "cannot tell"), ("2018-10-26", "good", "no")]):
        res = {"image quality": q, "crown present": v}
        r.derive(res, st, ca.parse_date(d), i)
        dead.append(res["dead"])
        if i == 3:
            upd = r.take_backfill(st)
    assert dead == [False, False, None, True] and [u["_ref"] for u in upd] == [1]
    assert upd[0]["dead since"] == "2018-03-01"
    # one 'no' then an unusable image: still not dead
    st = {}
    for i, (q, v) in enumerate([("good", "no"), ("unusable", "no")]):
        res = {"image quality": q, "crown present": v}
        r.derive(res, st, (2019, i + 1, 1), i)
    assert res["dead"] is None and not r.take_backfill(st)
    # through annotate_jobs: the update goes to the 2018-03-01 polygon, not the unusable one
    paths = _mosaics(tmp_path, ["2018-01-10", "2018-03-01", "2018-07-01", "2018-10-26"])
    ans = {"2018-01-10": ("good", "yes"), "2018-03-01": ("poor", "no"), "2018-07-01": ("unusable", "cannot tell"),
           "2018-10-26": ("good", "no")}

    def fake(client, jpg, ctx, model, cache_dir, rubric=None, history=None, current_date="", stats=None):
        q, v = ans[current_date]
        return {"image quality": q, "crown present": v, "confidence": 0.8, "note": ""}, False
    monkeypatch.setattr(ca, "annotate_crown", fake)
    got = []
    ca.annotate_jobs(_jobs(paths), None, r, match_colours=False, on_result=lambda j, res, c: got.append((j, res)))
    upd = [j["filepath"] for j, res in got if j.get("update")]
    assert upd == [paths[1]] and "_ref" not in got[-1][1]


def test_annotate_jobs_marks_the_first_missing_image_and_stops_calling(tmp_path, monkeypatch):
    paths = _mosaics(tmp_path, ["2017-01-10", "2018-03-01", "2018-10-26", "2019-11-28", "2021-05-26"])
    present = {"2017-01-10": "yes", "2018-03-01": "no", "2018-10-26": "no", "2019-11-28": "yes"}
    calls = []

    def fake(client, jpg, ctx, model, cache_dir, rubric=None, history=None, current_date="", stats=None):
        if rubric.focused:
            assert history is None and [lab for lab, _ in ctx][0].startswith("REFERENCE")
            return {"crown present": present[current_date], "confidence": 0.8, "note": "a hole"}, False
        calls.append((current_date, history))
        return {"crown present": None, "crown status": "leafy", "confidence": 0.8,
                "note": "seen"}, False
    monkeypatch.setattr(ca, "annotate_crown", fake)
    got = []
    done, bad = ca.annotate_jobs(_jobs(paths), None, ca.Rubric(), match_colours=False,
                                 on_result=lambda j, r, c: got.append((j, r)))
    assert (done, bad) == (5, 0)
    # once dead on two images, no more calls (the 'dead' answer stays)
    assert [c[0] for c in calls] == ["2017-01-10", "2018-03-01", "2018-10-26"]
    # the earlier answer shown to the model leaves 'crown present' out: judged afresh
    assert "crown present" not in (calls[2][1] or "") and "crown status: leafy" in calls[2][1]
    upd = [(j["filepath"], r) for j, r in got if j.get("update")]
    assert len(upd) == 1 and upd[0][0] == paths[1]
    assert upd[0][1]["dead"] is True and upd[0][1]["days dead"] == 0.0 and upd[0][1]["dead since"] == "2018-03-01"
    final = [r for j, r in got if not j.get("update")]
    assert [r["dead"] for r in final] == [False, False, True, True, True]
    assert final[-1]["days dead"] == 1182.0 and final[-1]["dead since"] == "2018-03-01"
    assert "carried forward" in final[-1]["note"]
    # with wet months set, the computed death needs no wet-season image to be final
    calls.clear()
    ca.annotate_jobs(_jobs(paths), None, ca.Rubric(), match_colours=False, wet_months={7, 8, 9})
    assert len(calls) == 3


def test_small_crops_are_enlarged_and_the_reference_is_shown_at_the_current_pixel_size(tmp_path, monkeypatch):
    import cv2
    rng = np.random.default_rng(5)
    big = str(tmp_path / "mosaic_2014_10_02.png")
    small = str(tmp_path / "mosaic_2018_10_26.png")
    cv2.imwrite(big, rng.integers(0, 255, (800, 800, 3), dtype=np.uint8))       # the sharp reference
    cv2.imwrite(small, rng.integers(0, 255, (100, 100, 3), dtype=np.uint8))     # 8x coarser
    seen = []

    def shape(j):
        return cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR).shape

    def fake(client, jpg, ctx, model, cache_dir, rubric=None, history=None, current_date="", stats=None):
        seen.append((shape(jpg), [(lab, shape(j)) for lab, j in ctx]))
        return {"crown present": "yes", "confidence": 0.8, "note": ""}, False
    monkeypatch.setattr(ca, "annotate_crown", fake)
    box = [[200.0, 200.0], [600.0, 200.0], [600.0, 600.0], [200.0, 600.0]]
    jobs = [{"group": "t", "filepath": big, "points": box, "ref_size": {"w": 800, "h": 800},
             "order": 0, "annotate": False},
            {"group": "t", "filepath": small, "points": box, "ref_size": {"w": 800, "h": 800},
             "order": 1, "annotate": True}]
    ca.annotate_jobs(jobs, None, ca.Rubric(), match_colours=False)
    cur, ctx = seen[0]
    assert max(cur[:2]) >= ca.MIN_SIDE                                          # 100 px, enlarged
    labels = [lab for lab, _ in ctx]
    assert labels[0].startswith("REFERENCE") and labels[1] == ca.REF_COARSE_LABEL
    assert max(ctx[1][1][:2]) >= ca.MIN_SIDE
    # the 50 % pad: the 400 px crown with 200 px on each side, the whole picture
    assert ctx[0][1][:2] == (800, 800)
    seen.clear()
    ca.annotate_jobs(jobs, None, ca.Rubric(), match_colours=False, ref_at_current=False)
    assert [lab for lab, _ in seen[0][1]] == labels[:1]
    # the same pixel size: no second reference
    seen.clear()
    ca.annotate_jobs([dict(jobs[0]), dict(jobs[0], order=1, annotate=True)], None,
                     ca.Rubric(), match_colours=False)
    assert ca.REF_COARSE_LABEL not in [lab for lab, _ in seen[0][1]]


def test_the_dialog_writes_the_backfilled_death_and_dead_since(synthetic_project, tmp_path, monkeypatch):
    from .. import annotator as annot
    from .. import crown_annotator_dialog as CAD
    monkeypatch.setattr(CAD.CrownAnnotateDialog, "_project_file", lambda self: str(tmp_path / CAD.PROJECT_FILE))
    pt = synthetic_project
    g, fm = next((grp, fm) for grp, fm in pt.all_polygons.items() if fm)
    fp = next(iter(fm))
    dlg = CAD.CrownAnnotateDialog(pt)
    try:
        used = [f for f in dlg._fields() if f["use"]]
        dlg.pairs, dlg.conf_pid = dlg._ensure_properties(used)
        dlg._applied, dlg._touched = 0, set()
        job = {"group": g, "key": fp, "filepath": fp}
        dlg._apply(job, {"crown present": "no", "dead": False, "crown status": "leafy",
                         "confidence": 0.7, "note": "a hole"}, False)
        store = dlg._store()
        pid = {f["name"]: p for f, p in dlg.pairs}
        key, rec = annot.find_record(pt.all_polygons, g, fp)
        assert store.get_value(g, key, pid["dead"]) == "alive" and "dead since" not in rec["properties"]
        dlg._apply(dict(job, update=True), {"crown present": "no", "dead": True, "days dead": 0.0,
                                            "dead since": "2018-03-01", "crown status": None, "note": "x"}, False)
        assert store.get_value(g, key, pid["dead"]) == "dead" and store.get_value(g, key, pid["days dead"]) == 0
        assert store.get_value(g, key, pid["crown status"]) == "leafy"          # only the computed fields
        assert rec["properties"]["dead since"] == "2018-03-01" and rec["properties"][CAD.NOTE_KEY] == "a hole"
        assert dlg._applied == 1                                               # an update is not counted
    finally:
        dlg.close()
