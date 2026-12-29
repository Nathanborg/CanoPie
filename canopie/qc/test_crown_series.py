"""The engine of "Annotate crowns with Claude" (crown_series.py). No model is called: a stand-in answers."""
import json

import cv2
import numpy as np
import pytest

from .. import crown_annotator as ca
from .. import crown_outliner as co
from .. import crown_series as CS
from .test_crown_redraw import TREE, _circle, _photo, _reader

pytestmark = [pytest.mark.polygons]


def _fields(*ticked, **changed):
    """The built-in fields, normalised, with only these ticked; ``changed``: {id with _ for a space: {key: value}}."""
    return [ca.normalise_field({**f, "use": f["id"] in ticked, **changed.get(f["id"].replace(" ", "_"), {})})
            for f in ca.DEFAULT_FIELDS]


BASIC = ("leaf cover", "status")


class Claude:
    """Replaces the API call of crown_outliner; ``say``: number of the crown-date among all asked -> its answer (a dict)."""

    def __init__(self, say):
        self.say, self.asked, self.n = say, [], 0

    def __call__(self, client, text, images, opt, stopper):
        names = [n for n, _j in images]
        self.asked.append((text, names, opt, dict(images)))
        d = {}
        for i in range(text.split("The pictures to answer for:\n")[1].split("\n\n")[0].count(".jpg")):
            d[str(i + 1)] = self.say(self.n)
            self.n += 1
        return co.Answer(text=json.dumps(d, separators=(",", ":")), cost=0.01, stop_reason="end_turn", model=opt.model)


def _tree(n, ref_in=True, **kw):
    ring = _circle(*TREE)
    shots = [CS.Shot(i, "t%d" % i, {}, ring, 0.1, None, (2015 + i, 3, 0), **kw) for i in range(n)]
    ref = shots[0] if ref_in else CS.Shot("ref", "src", {}, ring, 0.1, None, (2014, 10, 2))
    return CS.Tree("tree1", ref, shots)


def _go(monkeypatch, say, tree, fields=None, images=None, **kw):
    fake, got = Claude(say), []
    monkeypatch.setattr(co, "_ask_api", fake)
    images = images or {fp: _photo() for fp in ["src"] + [t.fp for t in tree.shots]}
    rep = CS.run(_reader(images), [tree], object(), fields or _fields(*BASIC), done=got.append, **kw)
    return rep, {a.key: a for a in got}, fake


def _alive(cover=80):
    return {"status": "alive", "leaf_cover": cover}


# ── the questions ────────────────────────────────────────────────────────
def test_the_dates_of_a_crown_are_asked_in_order_five_at_a_time(monkeypatch):
    rep, got, fake = _go(monkeypatch, lambda i: _alive(i), _tree(7, ref_in=False))
    assert [n for _t, n, _o, _j in fake.asked] == [["ref.jpg"] + ["date_%d.jpg" % i for i in (1, 2, 3, 4, 5)],
                                                   ["ref.jpg", "last.jpg", "date_1.jpg", "date_2.jpg"]]
    first, second = (a[0] for a in fake.asked)
    assert "1: date_1.jpg, 2015-03\n2: date_2.jpg, 2016-03" in first and "(2014-10-02)" in first
    assert "about 42 m wide" in first and "Earlier" not in first         # 2.2 x the 19 m crown
    assert "2019-03 alive. last.jpg shows it on 2019-03" in second
    opt = fake.asked[0][2]
    assert (opt.model, opt.effort) == ("claude-sonnet-5-6", "low")
    assert [got[i].values["leaf cover"] for i in range(7)] == list(range(7)) and rep.asked == 7
    assert rep.cost == pytest.approx(0.02) and not rep.problem and not rep.failed


def test_the_date_of_the_outline_to_follow_is_answered_from_the_same_picture(monkeypatch):
    rep, got, fake = _go(monkeypatch, lambda i: _alive(), _tree(3))
    assert fake.asked[0][1] == ["ref.jpg", "date_2.jpg", "date_3.jpg"] and rep.asked == 3
    assert "1: ref.jpg, 2015-03\n2: date_2.jpg, 2016-03" in fake.asked[0][0]
    # a crown with that one date: one picture, and nothing about other dates
    rep, got, fake = _go(monkeypatch, lambda i: _alive(), _tree(1))
    assert fake.asked[0][1] == ["ref.jpg"] and "other dates" not in fake.asked[0][0] and got[0].status == "alive"


def _yellow(jpg):
    """The middle and the width of what is yellow in a picture."""
    im = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR).astype(int)
    y, x = np.nonzero((im[..., 2] > 180) & (im[..., 1] > 180) & (im[..., 0] < 110))
    return (x.min() + x.max()) / 2, (y.min() + y.max()) / 2, x.max() - x.min()


def test_each_date_is_shown_with_its_own_outline_at_the_same_ground_size(monkeypatch):
    tree = _tree(3)
    half = cv2.resize(_photo(), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)     # the same ground at 0.2 m
    tree.shots[1].fp, tree.shots[1].pts, tree.shots[1].gsd = "half", np.asarray(tree.shots[1].pts) / 2, 0.2
    tree.shots[2].pts, tree.shots[2].gsd = _circle(TREE[0], TREE[1], 60), None          # no ground size: by its outline
    _rep, _got, fake = _go(monkeypatch, lambda i: _alive(), tree, images={"t0": _photo(), "half": half, "t2": _photo()})
    pics = fake.asked[0][3]
    for name in ("ref.jpg", "date_2.jpg", "date_3.jpg"):
        x, y, w = _yellow(pics[name])
        assert abs(x - 420) < 8 and abs(y - 420) < 8 and abs(w - 840 / 2.2) < 12, name


def test_answered_dates_are_told_and_not_asked_again(monkeypatch):
    tree = _tree(6)
    for i, st in ((0, "alive"), (1, "alive"), (3, "dead"), (5, "gone")):
        tree.shots[i].ask, tree.shots[i].status = False, st
    rep, got, fake = _go(monkeypatch, lambda i: {"status": "dead", "leaf_cover": 0}, tree)
    text, names, _o, _j = fake.asked[0]
    assert sorted(got) == [2, 4] and names == ["ref.jpg", "last.jpg", "date_1.jpg", "date_2.jpg"]
    assert "2015-03 alive, 2016-03 alive, 2018-03 dead. last.jpg shows it on 2016-03" in text      # not what comes after
    assert "does not come back" in text and "2020" not in text and rep.asked == 2


def test_a_tree_that_was_gone_twice_stays_gone_with_nothing_of_the_one_in_its_place(monkeypatch):
    says = ["alive", "gone", "gone", "alive", "unsure", "alive", "alive"]
    fields = _fields(*BASIC, "phenophase", "gap")
    rep, got, fake = _go(monkeypatch, lambda i: {"status": says[i], "leaf_cover": 70, "phenophase": "mature", "gap": i == 1},
                         _tree(7), fields)
    assert [got[i].status for i in range(7)] == ["alive", "gone", "gone", "gone", "unsure", "gone", "gone"]
    assert got[1].values == {"leaf cover": None, "phenophase": "mature", "gap": True}
    assert got[3].values == {"leaf cover": None, "phenophase": None, "gap": None}
    assert [i for i in range(7) if got[i].check] == [3, 5, 6] and "alive here, after it was gone" in got[3].check
    assert "gone, 2018-03 gone, 2019-03 unsure." in fake.asked[1][0]
    assert fake.asked[1][1] == ["ref.jpg", "date_1.jpg", "date_2.jpg"]       # seen last on ref.jpg itself


def test_a_date_without_a_picture_is_not_sent(monkeypatch):
    images = {"t0": _photo(), "t1": _photo()[:100], "t2": _photo()}
    rep, got, fake = _go(monkeypatch, lambda i: _alive(), _tree(3), images=images)
    assert fake.asked[0][1] == ["ref.jpg", "date_2.jpg"] and "2: date_2.jpg, 2017-03" in fake.asked[0][0]
    assert got[1].status == "" and got[1].check and not got[1].values and got[2].status == "alive"
    images["t0"] = _photo()[:100]                          # nor is anything asked without the tree to follow
    rep, got, fake = _go(monkeypatch, lambda i: _alive(), _tree(3), images=images)
    assert not fake.asked and not got and "no picture" in rep.failed[0][1]


def test_the_raw_frames_picture_is_shown_as_any_other_date(monkeypatch):
    tree, stitched = _tree(2), np.full((400, 500, 3), 90, np.uint8)
    tree.shots[1].picture = lambda: (stitched, _circle(250, 200, 70))
    _rep, got, fake = _go(monkeypatch, lambda i: _alive(), tree)
    x, y, w = _yellow(fake.asked[0][3]["date_2.jpg"])
    assert abs(x - 420) < 8 and abs(y - 420) < 8 and abs(w - 840 / 2.2) < 12 and got[1].status == "alive"
    tree = _tree(2)
    tree.shots[1].picture = lambda: None                    # no frame saw the crown
    _rep, got, fake = _go(monkeypatch, lambda i: _alive(), tree)
    assert fake.asked[0][1] == ["ref.jpg"] and got[1].status == ""


def test_the_question_holds_the_ticked_fields_and_what_they_need():
    ask = CS.fields_to_ask(_fields(*BASIC, "leaf age", "dead"))
    assert [f["key"] for f in ask] == ["leaf_cover", "new_flush", "new_leaf_age"]
    own = {"name": "bird nests", "kind": ca.KIND_NUMBER, "min": 0, "max": 9, "description": "Nests that can be counted."}
    fields = _fields(*BASIC, "liana cover", leaf_cover={"name": "LC of Nathan"}) + [ca.normalise_field(own)]
    text = CS.question_text(CS.fields_to_ask(fields), 0, None, [("ref.jpg", None), ("date_2.jpg", (2020, 1, 1))],
                            place="A dry forest.")
    assert '3. Give "leaf_cover", 0 to 100' in text and "LC of Nathan" not in text      # asked as it was tried
    assert ' - "bird_nests": 0 to 9. Nests that can be counted.' in text
    assert '"leaf_cover", "liana_cover" are parts of the crown\'s surface' in text
    assert "About the place and the pictures: A dry forest." in text and "date unknown" in text and "m wide" not in text
    assert text.endswith('{"1":{"status":"alive","leaf_cover":85,"liana_cover":0,"bird_nests":0},"2":{...},...}')
    only = CS.question_text(CS.fields_to_ask(_fields("status")), 0, None, [("ref.jpg", None)])
    assert "leaf_cover" not in only and only.endswith('{"1":{"status":"alive"}}')


def test_the_leaf_cover_and_the_states_are_told_as_in_find_canopy():
    """Both windows ask the same thing: what one was tested for holds for the other."""
    from .. import crown_redraw as CR
    a = CS.question_text(CS.fields_to_ask(_fields(*BASIC)), 0, None, [("ref.jpg", None)])
    b = CR.question_text(0, None, [None])
    for said in (CR.LEAF_COVER, CR.STATUS_TEXT, CR.SHORT_TEXT):
        assert said in a and said in b


# ── the answers ──────────────────────────────────────────────────────────
def test_an_answer_is_read_also_when_it_was_cut_off_or_lacks_the_number():
    whole = 'Sure: {"1":{"status":"Alive","leaf_cover":80},"date_2.jpg":{"status":"gone","leaf_cover":null},"3":{"status":"al'
    assert {k: v["status"] for k, v in CS.parse(whole).items()} == {1: "alive", 2: "gone"}
    assert CS.parse('{"status":"dead","leaf_cover":0}') == {1: {"status": "dead", "leaf_cover": 0}}
    assert CS.parse("I cannot tell.") is None and CS.parse("") is None and CS.parse('{"1":{"status":"sleepy"}}') is None


def test_what_was_not_told_is_left_open_and_what_does_not_apply_is_empty():
    ask = CS.fields_to_ask(_fields(*BASIC, "flower cover", "phenophase", "gap", "leaf age"))
    got = CS.clean(ask, {"status": "alive", "leaf_cover": "85%", "flower_cover": None, "phenophase": "Mature", "gap": "yes",
                         "new_flush": "maybe", "new_leaf_age": None})
    assert got == {"leaf cover": 85.0, "phenophase": "mature", "gap": True, "new leaf age": None}
    got = CS.clean(ask, {"status": "gone", "leaf_cover": 40, "gap": "True", "phenophase": "leafy"})
    assert got == {"leaf cover": None, "flower cover": None, "gap": True, "new flush": None, "new leaf age": None}
    got = CS.clean(ask, {"status": "alive", "leaf_cover": 120, "flower_cover": 60, "new_leaf_age": 300, "gap": 0})
    assert (got["leaf cover"], got["flower cover"]) == (62.5, 37.5) and got["new leaf age"] == 120 and got["gap"] is False


# ── what is read from the series ─────────────────────────────────────────
@pytest.mark.parametrize("series, at", [
    ("alive alive dead dead gone", 2), ("alive gone", 1), ("alive dead unsure gone", 1), ("alive gone unsure", 1),
    ("alive dead alive leafless", None), ("alive dead alive dead gone", 3), ("alive leafless alive", None), ("unsure", None)])
def test_a_tree_is_dead_from_the_run_that_reaches_the_end_of_its_series(series, at):
    assert CS.death(series.split()) == at


def test_the_days_since_the_death_are_counted_from_its_first_image():
    dates = [ca.parse_date(d) for d in ("2017-01-10", "2018-03-01", "2018-10-26", "2019", "2021-05-26")]
    got = CS.derive(dates, ["alive", "dead", "", "unsure", "gone"], [{}] * 5)
    assert [d["dead"] for d in got] == [False, True, None, True, True]
    assert [d["days dead"] for d in got] == [None, 0, 239, None, 1182]
    assert [d["dead since"] for d in got] == ["", "2018-03-01", "2018-03-01", "2018-03-01", "2018-03-01"]
    got = CS.derive([None, None], ["alive", "gone"], [{}, {}], ["a", "b"])       # no dates in the names: the image's name
    assert [d["dead since"] for d in got] == ["", "b"]


def _ages(*rows):
    return CS.leaf_ages([ca.parse_date(r[0]) for r in rows], [r[1] for r in rows], [r[2] if len(r) > 2 else {} for r in rows])


def test_leaf_age_counts_from_the_flush_and_stops_when_leafless():
    flush = {"new flush": True, "new leaf age": 10.0}
    assert _ages(("2021-01-01", "alive"), ("2021-02-01", "leafless"), ("2021-03-01", "alive", flush), ("2021-04-01", "alive"),
                 ("2021-06-01", "alive", {"new leaf age": 50.0}),       # no flush: the estimate is not used
                 ("2022-01-01", "leafless"), ("2022-02-01", "alive"),   # leaves after a bare image: a flush, 31 / 2 days ago
                 ("2022-03-01", "alive")) == [None, None, 10.0, 41.0, 102.0, None, 16.0, 44.0]


def test_leaf_age_is_not_carried_over_a_long_gap_or_through_death():
    flush = {"new flush": True, "new leaf age": 20.0}
    assert _ages(("2019-03-01", "alive", flush), ("2019-06-01", "alive"), ("2021-06-01", "alive"), ("2021-07-01", "alive")) \
        == [20.0, 112.0, None, None]
    assert _ages(("2019-03-01", "alive", flush), ("2019-04-01", "gone"), ("2019-05-01", "alive")) == [20.0, None, None]
    # a flush estimate older than the image before is cut to the days since
    assert _ages(("2019-03-01", "alive"), ("2019-03-11", "alive", {"new flush": True, "new leaf age": 60.0})) == [None, 10.0]
    # an unclear image with hardly a leaf counts as leafless; one not answered is passed over
    assert _ages(("2020-01-01", "unsure", {"leaf cover": 4.0}), ("2020-02-01", ""), ("2020-03-01", "alive"), ("2020-04-01", "alive")) \
        == [None, None, 30.0, 61.0]
    assert _ages(("March_2019", "alive", flush), ("April_2019", "alive")) == [20.0, 51.0]        # from the 15th
    assert _ages(("2019", "alive", flush)) == [None]


# ── the price ────────────────────────────────────────────────────────────
def test_the_price_grows_with_the_dates_the_fields_and_the_model():
    basic, more = _fields(*BASIC), _fields(*BASIC, "flower cover", "liana cover", "gap")
    one, all_ = CS.estimate([(1, True)], basic), CS.estimate([(24, True)] * 140, basic)
    assert 0.002 < one < 0.006 and 7 < all_ < 14                        # dollars
    assert CS.estimate([(24, True)] * 140, more) > all_ and CS.estimate([(24, False)] * 140, basic) > all_
    assert CS.estimate([(24, True)], basic, "claude-opus-5-6") == pytest.approx(2 * CS.estimate([(24, True)], basic))
    assert CS.estimate([(24, True)], basic, "claude-new-9") is None and CS.estimate([], basic) == 0


def test_a_rejected_key_ends_the_run_and_says_why(monkeypatch):
    def no(*_a):
        raise SystemExit("The API key was not accepted")
    monkeypatch.setattr(co, "_ask_api", no)
    got = []
    rep = CS.run(_reader({"t%d" % i: _photo() for i in range(12)}), [_tree(12)], object(), _fields(*BASIC), done=got.append)
    assert "not accepted" in rep.problem and not got and rep.cost == 0


def test_the_same_question_is_paid_for_once(monkeypatch, tmp_path):
    for k in range(2):
        rep, got, fake = _go(monkeypatch, lambda i: _alive(), _tree(7), cache_dir=str(tmp_path))
        assert (len(fake.asked), rep.cost) == ((2, pytest.approx(0.02)) if k == 0 else (0, 0.0)) and len(got) == 7


# ── the field validation tool asks the same way ──────────────────────────
def test_the_validation_against_field_classes_asks_as_annotate_crowns_does(monkeypatch, tmp_path):
    from .. import crown_validate as CV
    photo = np.full((600, 900, 3), 60, np.uint8)
    crowns = [{"points": _circle(150 + 150 * i, 300, 50).tolist(), "truth": i % 2 * 4, "props": {"Tag": "t%d" % i}}
              for i in range(4)]
    crowns.append({"points": _circle(880, 300, 60).tolist(), "truth": 4, "props": {"Tag": "edge"}})     # half off the image
    image, out = str(tmp_path / "mosaic_2020_01_01.png"), str(tmp_path / "out")
    cv2.imwrite(image, photo)
    monkeypatch.setattr(CV, "load_crowns", lambda *a, **k: (crowns, {"w": 900, "h": 600}, dict(
        features=5, no_value=0, small=0, shaded=0, off_image=0)))
    monkeypatch.setattr(CV.ca, "make_backend", lambda b: object())
    fake = Claude(lambda i: {"status": "alive", "liana_cover": 90})
    monkeypatch.setattr(co, "_ask_api", fake)
    s = CV.run("map.shp", image, out, per_class=5, few_shot=1, workers=1, log=lambda *_a: None)
    assert s["n"] == 4 and s["confusion_rows_truth_cols_claude"][4][4] == 2 and s["confusion_rows_truth_cols_claude"][0][4] == 2
    text, names, _o, _j = fake.asked[0]
    assert names == ["ref.jpg", "examples.jpg"] and "LABELLED EXAMPLES" in text and '"liana_cover": 0 to 100' in text
    assert "About the place and the pictures: RGB orthophotos of the 50-ha" in text and "leaf_cover" not in text
    head, row = open(out + "/validation.csv", encoding="utf-8").read().splitlines()[:2]
    assert head.split(",")[:5] == ["tag", "species", "truth", "claude_pct", "pred_class"] and row.startswith("t0,,0,90.0,4")
    assert CV.run("map.shp", image, out, per_class=5, dry_run=True, log=lambda *_a: None) is None
    with pytest.raises(SystemExit, match="No built-in number field"):
        CV.run("map.shp", image, out, rubric_field="gap", log=lambda *_a: None)
