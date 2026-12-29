"""Describe crowns on every date with Claude (no Qt): the engine of "Annotate crowns with Claude".

It asks the way that worked when the crowns were drawn again (crown_redraw.py): a question is one crown on up to
GROUP dates, in order of date, shown in close-ups of the same ground size after the outline the user drew (the
reference). The questions of a crown follow each other: each gives the answers so far and the last picture. A tree
that was gone on two images stays gone (crown_redraw.in_series). Here the project has an outline for every date, so
that outline is shown instead of a cross.

On each date Claude says what became of the tree (crown_redraw.STATUSES) and fills in the ticked fields
(crown_annotator.DEFAULT_FIELDS and the project's own). When a tree died is not asked: it is read from its whole
series (death), as are the days it has been dead and the age of its leaves (derive).
"""
import json
import logging
import math
import os
import re
import threading
from dataclasses import dataclass, field

import numpy as np

from . import crown_annotator as ca
from . import crown_outliner as co
from . import crown_redraw as CR
from .crown_redraw import ALIVE, DEAD, GONE, LEAFLESS, STATUSES, UNSURE

MODEL, EFFORT, GROUP, PARALLEL = CR.MODEL, CR.EFFORT, CR.GROUP, CR.PARALLEL

#: for the price: tokens of a picture, characters of a question for one token, tokens of a date's answer, and of each
#: further field in it
PICTURE_TOKENS, CHARS, ANSWER_TOKENS, FIELD_TOKENS = 940, 3.5, 35, 8

#: leaf cover at or under this (%) counts as leafless for the leaf age where the status is not known
LEAFLESS_COVER = 10.0
#: a longer gap between images (days) and the leaf age is not carried over
MAX_CARRY_DAYS = 365


@dataclass
class Shot(CR.Target):
    """The crown on one image, with the outline the project keeps for that date. ``gsd`` None: no ground size."""
    ask: bool = True
    status: str = ""                     # what became of it, when that was answered before
    picture: object = None               # the raw frames' flight: () -> (RGB, outline in its px) or None


@dataclass
class Tree:
    name: str
    ref: Shot                            # the outline to follow; one of ``shots`` when its date is in the series
    shots: list = field(default_factory=list)            # in the order of the series


@dataclass
class Answer:
    key: object                          # the Shot's
    status: str = ""                     # one of STATUSES; "" when there was no picture to send
    values: dict = field(default_factory=dict)           # {id of a field: value, None = does not apply}
    check: str = ""                      # why the user should look at this date


# --------------------------------------------------------------------------------
# What is asked
# --------------------------------------------------------------------------------
def fields_to_ask(fields):
    """The fields of a question, each with its JSON ``key``: those ticked and those a ticked computed one is read from.
    The status is asked always, so it is not among them."""
    need = {n for f in fields if f["use"] for n in f.get("needs") or ()}
    out, taken = [], ["status"]
    for f in fields:
        if (f["use"] or f["id"] in need) and not f["compute"] and f["id"] != "status":
            key = ca.wire_key("leaf cover" if f["id"] == "leaf cover" else f["name"], taken)
            taken.append(key)
            out.append({**f, "key": key})
    return out


def _field_text(f):
    if f["kind"] == ca.KIND_NUMBER:
        what = "%g to %g%s" % (f["min"], f["max"], ", null when it does not apply" if f["nullable"] else "")
    elif f["kind"] == ca.KIND_CHOICE:
        what = "one of " + ", ".join('"%s"' % c for c in f["choices"])
    else:
        what = "true or false" + ("" if f["choices"] == ["no", "yes"] else " (true: %s, false: %s)" % tuple(f["choices"][::-1]))
    return ' - "%s": %s. %s' % (f["key"], what, f["description"] or f["name"])


def _example(f):
    if f["kind"] == ca.KIND_NUMBER:
        return "null" if f["nullable"] else "%g" % (85 if f["id"] == "leaf cover" else f["min"])
    return "false" if f["kind"] == ca.KIND_BOOL else '"%s"' % f["choices"][0]


def question_text(fields, side_m, ref_date, listed, history=None, place="", more=""):
    """``fields``: as fields_to_ask() gives them. ``side_m``: metres a picture shows, 0 = unknown. ``listed``:
    [(name of the picture, its date)] in the order of the answers. ``more``: what is said of a further picture."""
    several = any(name != "ref.jpg" for name, _d in listed)
    ref = " (%s)" % CR.date_text(ref_date) if ref_date else ""
    size = "%d x %d px%s" % (CR.PX, CR.PX, ", about %.0f m wide" % side_m if side_m else "")
    before = CR.earlier_text(history, "with the outline kept for it")
    if several or before:
        head = ("Describe one tree crown on several dates.\n\nref.jpg shows the tree from above%s with the outline of its "
                "crown in yellow: this is the tree to follow. The other pictures show the same place on other dates, at "
                "the same scale: %s. In them the yellow line is the outline kept for that date, drawn by hand or placed "
                "by an automatic registration. It is usually on the tree, but it can be off by several metres, and then "
                "it holds part of a neighbour; where the tree has fallen, it holds what is there now." % (ref, size))
        find = ("1. Find the same tree. Use the crowns and gaps around it in ref.jpg, not only the line. Colours differ "
                "between dates because of light and season.\n")
    else:
        head = ("Describe one tree crown.\n\nref.jpg shows the tree from above%s with the outline of its crown in yellow: "
                "%s." % (ref, size))
        find = "1. Look at the outlined crown and at the crowns around it.\n"
    steps = [find + "2. Give its \"status\":\n" + CR.STATUS_TEXT]
    leaf = next((f for f in fields if f["id"] == "leaf cover"), None)
    if leaf:
        steps.append('3. Give "leaf_cover", 0 to 100, for the tree\'s own crown as it is on that date; where the line is '
                     'off the tree, judge the tree, not what the line holds. %s For "gone" and "unsure" it is null.'
                     % leaf["description"])
    rest = [f for f in fields if f is not leaf]
    if rest:
        steps.append('%d. Give also the following. In them the reference is ref.jpg, the current image is the picture you '
                     'answer for, and the previous image is that of the date before. The numbers are null for "gone" and '
                     '"unsure".\n%s' % (len(steps) + 2, "\n".join(_field_text(f) for f in rest)))
    shares = [f["key"] for f in fields if f.get("share")]
    if len(shares) > 1:
        steps.append("%s are parts of the crown's surface: together they are at most 100." % ", ".join(
            '"%s"' % k for k in shares))
    example = ",".join('"%s":%s' % (f["key"], _example(f)) for f in fields)
    return "%s\nThe pictures to answer for:\n%s\n%s\nFor each date:\n%s\n%s\n%s{\"1\":{\"status\":\"alive\"%s}%s}" % (
        head, "\n".join("%d: %s, %s" % (i + 1, name, CR.date_text(d)) for i, (name, d) in enumerate(listed)), before,
        "\n".join(steps),
        ("\n%s\n" % more if more else "") + ("\nAbout the place and the pictures: %s\n" % place.strip() if place.strip() else ""),
        CR.SHORT_TEXT, "," + example if example else "", ',"2":{...},...' if len(listed) > 1 else "")


_NUMBER = re.compile(r'"(?:date_)?(\d{1,2})(?:\.jpg)?"\s*:\s*(?=\{)')


def parse(text):
    """{number of the date: its answer, a dict with a "status"}, None when there is none in the text. Of an answer that
    was cut off the complete dates count."""
    out, dec, text = {}, json.JSONDecoder(), text or ""
    for at, n in [(m.end(), int(m.group(1))) for m in _NUMBER.finditer(text)] or [(text.find("{"), 1)]:
        try:
            d = dec.raw_decode(text, at)[0] if at >= 0 else None
        except ValueError:
            continue
        if isinstance(d, dict) and str(d.get("status")).lower() in STATUSES:
            out[n] = {**d, "status": str(d["status"]).lower()}
    return out or None


def clean(fields, raw):
    """{id of a field: value} of one date's answer: numbers inside their range, known categories, yes/no as a bool. None:
    it does not apply. What was not told, or cannot be understood, is left out: it can be asked again."""
    out, no_tree = {}, raw["status"] in (GONE, UNSURE)
    for f in fields:
        v, number = raw.get(f["key"]), f["kind"] == ca.KIND_NUMBER
        if number and no_tree:
            out[f["id"]] = None
        elif v is None:
            if no_tree or number and f["nullable"] and f["key"] in raw:
                out[f["id"]] = None
        elif number:
            try:
                out[f["id"]] = min(f["max"], max(f["min"], float(str(v).strip().rstrip("%"))))
            except ValueError:
                pass
        elif f["kind"] == ca.KIND_BOOL:
            v = ca._as_bool(v, f)
            if v is not None:
                out[f["id"]] = v
        else:
            hit = [c for c in f["choices"] if c.lower() == str(v).strip().lower()]
            if hit:
                out[f["id"]] = hit[0]
    shares = [f["id"] for f in fields if f.get("share") and out.get(f["id"])]
    total = sum(out[i] for i in shares)
    for i in shares if total > 100 else ():
        out[i] = round(out[i] * 100.0 / total, 1)
    return out


# --------------------------------------------------------------------------------
# What is read from a whole series
# --------------------------------------------------------------------------------
def death(statuses):
    """The index of the image from which a tree is dead, None for one that lives: the first image of the unbroken run of
    "dead" and "gone" that reaches the end of its series; images that are unclear or not answered are passed over.

    Tried on the answers for 140 crowns of BCI on 24 orthomosaics of 2015-2025 (2026-12-26, 19 of them died): it finds
    all 19 and 6 living trees with them. The first "dead" or "gone" of a series, whatever follows, finds the same 19 and
    10 living trees. 14 of the 19 came out within one image of the date read by eye."""
    first = None
    for i in range(len(statuses) - 1, -1, -1):
        if statuses[i] in (DEAD, GONE):
            first = i
        elif statuses[i] in (ALIVE, LEAFLESS):
            break
    return first


def leaf_ages(dates, statuses, values):
    """Days since the crown's last flush of leaves on each image, None where that cannot be told. A flush: the answer
    says so ("new flush"), or the crown was leafless on the image before and has leaves now. The age of the new leaves
    is the one told ("new leaf age"), else half the days since the leafless image (30 at most), and never more than
    the days since the image before. Leafless, dead or gone: the count stops."""
    import datetime
    out, last, flush, bare = [None] * len(dates), None, None, None
    for i, (when, st, v) in enumerate(zip(dates, statuses, values)):
        d, cover = ca.as_date(when), v.get("leaf cover")
        if d is None or not st or last is not None and d < last:
            continue
        gap, last = None if last is None else (d - last).days, d
        if st in (DEAD, GONE):
            flush = bare = None
        elif st == LEAFLESS or st == UNSURE and cover is not None and cover <= LEAFLESS_COVER:
            flush, bare = None, d
        elif v.get("new flush") is True or bare is not None:
            age = v.get("new leaf age")
            if age is None:
                age = min(30.0, (d - bare).days / 2.0) if bare is not None else 15.0
            age = int(float(age) + 0.5) if gap is None else min(int(float(age) + 0.5), gap)
            flush, bare = d - datetime.timedelta(days=age), None
            out[i] = float(age)
        elif flush is not None and gap is not None and gap <= MAX_CARRY_DAYS:
            out[i] = float((d - flush).days)
        else:
            flush = None
    return out


def derive(dates, statuses, values, names=()):
    """What CanoPie reads from the whole series of a crown, one dict per image: "dead" (None where nothing was
    answered), "days dead", "leaf age" and "dead since" ("" while it lives; the name of the image when it has no date).
    ``statuses``: "" for an image that was not answered."""
    first, ages, out = death(statuses), leaf_ages(dates, statuses, values), []
    for i, st in enumerate(statuses):
        dead = first is not None and i >= first
        out.append({"dead": dead if st else None, "leaf age": ages[i],
                    "days dead": ca.days_between(dates[first], dates[i]) if dead else None,
                    "dead since": (ca.date_label(dates[first]) or (names[first] if names else "?")) if dead else ""})
    return out


# --------------------------------------------------------------------------------
# The price
# --------------------------------------------------------------------------------
def estimate(counts, fields, model=MODEL, place=""):
    """Dollars for a run, None for a model whose price is not listed. ``counts``: for each crown (dates to ask, whether
    the reference is one of them). ``fields``: normalised."""
    p = co.PRICES.get(model)
    if not p:
        return None
    ask = fields_to_ask(fields)
    text = len(question_text(ask, 30, (2020, 1, 1), [("date_1.jpg", (2020, 1, 1))] * GROUP, None, place)) / CHARS
    asks = pictures = n = 0
    for dates, own in counts:
        k = math.ceil(dates / GROUP)
        asks, n = asks + k, n + dates
        pictures += dates + k + max(0, k - 1) - bool(own and dates)       # with ref.jpg, and last.jpg from the 2nd on
    told = ANSWER_TOKENS + FIELD_TOKENS * len([f for f in ask if f["id"] != "leaf cover"])
    return ((asks * text + pictures * PICTURE_TOKENS) * p[0] + n * told * p[1]) / 1e6


# --------------------------------------------------------------------------------
# The pictures
# --------------------------------------------------------------------------------
def _longer(pts):
    return float(np.ptp(np.asarray(pts, float).reshape(-1, 2), axis=0).max())


def _array_read(rgb):
    """An array read as canopy_finder.Frames.read reads an image; outside it, and where it is black, there is no data."""
    def read(_fp, _ax, x0, y0, x1, y1, bands=None, factor=1.0):
        a = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
        h, w = rgb.shape[:2]
        l, t, r, b = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if r > l and b > t:
            a[t - y0:b - y0, l - x0:r - x0] = rgb[t:b, l:r, :3]
        return a, a.any(axis=2), (1.0, 1.0), (x0, y0)
    return read


def look(read, tree, t):
    """The JPEG of the crown on one date, its outline in yellow, None when there is hardly any picture there. It shows
    ROOM times the reference crown, on the ground; without a ground size, ROOM times the outline of that date."""
    pts, bands = t.pts, t.bands
    if t.picture is not None:
        got = t.picture()
        if got is None:
            return None
        read, bands, pts = _array_read(got[0]), None, got[1]
    side = CR.ROOM * _longer(pts)
    if t.picture is None and t.gsd and tree.ref.gsd:
        side = CR.ROOM * _longer(tree.ref.pts) * tree.ref.gsd / t.gsd
    got = CR.close_up(read, t.fp, t.ax, CR._middle(pts), side, bands)
    if got is None:
        return None
    im = got[0]
    co._ring(im, CR._to_px(pts, got[1]), co.YELLOW, 3)
    return co.picture_jpeg(im)


# --------------------------------------------------------------------------------
# Asking
# --------------------------------------------------------------------------------
class _Series:
    """What is known of a crown while it is asked about. One question of a crown at a time: no lock."""

    def __init__(self, tree):
        self.tree = tree
        self.said = {id(t): t.status for t in tree.shots if t.status}
        self.doubted = set()                    # answered, but to be looked at
        self.ref = None                         # the reference's JPEG
        self.last = (None, None)                # a Shot and its JPEG, kept for the next question

    def questions(self):
        ask = [t for t in self.tree.shots if t.ask]
        return [ask[i:i + GROUP] for i in range(0, len(ask), GROUP)]

    def before(self, ts):
        """(History of the images before those of a question, the last of them with the tree on it or None)."""
        hist, last = CR.History(), None
        for t in self.tree.shots[:self.at(ts[0])]:
            st = self.said.get(id(t))
            if st:
                CR.remember(st, t.date, hist)
                if st in (ALIVE, LEAFLESS, DEAD) and id(t) not in self.doubted:
                    last = t
        return hist, last

    def at(self, t):
        return next(i for i, x in enumerate(self.tree.shots) if x is t)

    def settle(self, ts, raw, hist, fields):
        """The Answers for the images of a question, in the light of the earlier ones. ``raw``: {id(shot): answer}."""
        out = []
        for t in self.tree.shots[self.at(ts[0]):self.at(ts[-1]) + 1]:
            r = raw.get(id(t))
            if r is None:
                if self.said.get(id(t)):                # answered in an earlier run
                    CR.remember(self.said[id(t)], t.date, hist)
                continue
            status, check = CR.in_series(r["status"], t.date, hist)
            values = clean(fields, r)
            if status != r["status"]:                   # another tree stood there: nothing of it counts
                values = {f["id"]: None for f in fields}
            self.said[id(t)] = status
            if check:
                self.doubted.add(id(t))
            out.append(Answer(t.key, status, values, check))
        return out


def run(read, trees, client, fields, model=MODEL, effort=EFFORT, place="", cache_dir="", parallel=PARALLEL, stopper=None,
        progress=None, done=None, more=None):
    """Asks about the ``trees``. ``read``: canopy_finder.Frames.read; ``fields``: normalised (crown_annotator). ``done(
    Answer)`` for every crown-date, ``progress(n, total, $)``: both are called from the thread that called run(). ``more``:
    (name, JPEG, what to say of it), a picture sent with every question. Returns a crown_redraw.Report."""
    stopper, ask = stopper or co.Stopper(), fields_to_ask(fields)
    opt = co.Options(scale=1.0, model=model, effort=effort, cache_dir=cache_dir)
    drawing = threading.Semaphore(max(1, min(3, (os.cpu_count() or 2) // 2)))

    def question(tree, ts, series):
        stopper.check()
        hist, last = series.before(ts)
        images, listed, out = [], [], []
        with drawing:
            if series.ref is None:
                series.ref = look(read, tree, tree.ref)
            if series.ref is None:
                raise RuntimeError("the outline to follow has no picture under it")
            images.append(("ref.jpg", series.ref))
            if last is not None and last is not tree.ref:
                jpg = series.last[1] if series.last[0] is last else look(read, tree, last)
                if jpg is not None:
                    images.append(("last.jpg", jpg))
                    hist.last, hist.last_date = jpg, last.date
            for t in ts:
                name, jpg = "ref.jpg", series.ref
                if t is not tree.ref:
                    stopper.check()
                    name, jpg = "date_%d.jpg" % (len(listed) + 1), look(read, tree, t)
                    if jpg is None:
                        out.append(Answer(t.key, check="no picture under the outline"))
                        continue
                    images.append((name, jpg))
                listed.append((name, t, jpg))
        if not listed:
            return out, 0.0
        if more:
            images.append(more[:2])
        told = CR.History(list(hist.said), hist.last, hist.last_date)
        told.said += [(t.date, series.said[id(t)]) for t in tree.shots[series.at(ts[0]):series.at(ts[-1])]
                      if series.said.get(id(t)) and not any(t is x for x in ts)]
        side = CR.ROOM * _longer(tree.ref.pts) * tree.ref.gsd if tree.ref.gsd else 0
        text = question_text(ask, side, tree.ref.date, [(name, t.date) for name, t, _j in listed], told, place,
                             more[2] if more else "")
        answer = co.ask_claude(client, text, images, opt, stopper, read=parse)
        found = parse(answer.text)
        got = series.settle(ts, {id(t): found[i + 1] for i, (_n, t, _j) in enumerate(listed) if i + 1 in found}, hist, ask)
        for _name, t, jpg in listed:
            if series.said.get(id(t)) in (ALIVE, LEAFLESS, DEAD):
                series.last = (t, jpg)
        if len(got) < len(listed):
            logging.warning("[crown series] %s: %d of %d dates answered", tree.name, len(got), len(listed))
        return out + got, 0.0 if answer.cached else answer.cost

    todo = [(t, s.questions(), s) for t, s in ((t, _Series(t)) for t in trees)]
    return CR.in_turn(todo, question, stopper, parallel, progress, done)
