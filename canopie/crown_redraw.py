"""Draw a registered crown again on every date with Claude (no Qt).

Find canopy places the outline of a crown on the other images: the outline keeps the shape it had on the
source image, and where the registration went wrong it lies on a neighbour. Here Claude sees the source
crown with its outline and close-ups of the same place on the later dates, at the same ground size, with a
cross where the registration put the crown. For each date it answers what became of the tree (STATUSES) and
draws its crown as it is on that date. Smart Canopy then lays the line on the leaves
(crown_outliner.snap_to_edge).

One question is one crown on up to GROUP dates, in order of date. The questions of a crown follow each other:
each gives the answers so far and the last picture with the outline drawn on it (History). Asked apart, a
later question took a new tree in the gap for the tree that had fallen: on 5 trees that died, 25 of the 81
images from the death on came back "alive". A tree that was gone on two images stays gone (settle).

Tried on 20 crowns of BCI (4 of them died), 10 orthomosaics of 2015-2025, one run a model at low effort.
Against 15 crowns outlined by hand on the November 2024 orthomosaic: the registration alone mean IoU 0.77,
drawn again by claude-sonnet-5-6 0.91 (14 of 15 better), by claude-haiku-5-5 0.78: Haiku mostly draws an
oval around the cross. Sonnet told all four deaths and called no living tree dead; Haiku told three and
called four living trees dead on some date. Seen to fail: two leafless neighbours taken for one crown.
A neighbour whose leaves touch the crown can be drawn with it (seen on some dates of tree101).
Not tried on raw frames (oblique views): the dialog leaves those out.
"""
import json
import logging
import math
import os
import re
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import crown_annotator as ca
from . import crown_outliner as co

MODEL = "claude-sonnet-5-6"
EFFORT = "low"
GROUP = 5                # dates in one question
ROOM = 2.2               # a close-up shows this many times the longer side of the source crown
PARALLEL = 4             # questions at the same time
PX = co.CLOSE_PX

#: what the leaf cover is: as Annotate crowns with Claude asks it
LEAF_COVER = ca.builtin("leaf cover")["description"]

ALIVE, LEAFLESS, DEAD, GONE, UNSURE = STATUSES = ("alive", "leafless", "dead", "gone", "unsure")

#: what they mean, as Claude is told
STATUS_TEXT = """ - "alive": it has leaves (or most of its crown still has).
 - "leafless": bare branches of a whole, living crown (dry season).
 - "dead": the dead tree is standing: a bare, grey, broken or shrinking skeleton, often with green plants from below showing through, and no leaves on the dates after it.
 - "gone": the tree fell: a gap, fallen wood, or low young plants and other trees where its crown was.
 - "unsure": the picture is too poor to tell."""
#: how every question ends: without it Sonnet describes each picture first
SHORT_TEXT = ("Look at each picture once, decide quickly, and don't describe the trees. Answer with compact JSON without "
              "spaces, and nothing else, one entry per date in the order of the list: ")

#: tokens of a question: (the text and the picture of the source, each date's picture; each date's answer).
#: Measured with Sonnet at low effort, 2026-12-25: 150 crown-dates in 30 questions, $0.67
TOKENS = (1550, 940, 195)

_LOOK = (np.zeros(3, np.float32), np.full(3, 255, np.float32))      # of a picture make_photo() made already


@dataclass
class Target:
    """The crown on one other image, as the registration left it."""
    key: object                          # the caller's: comes back with the answer
    fp: str
    ax: dict
    pts: np.ndarray                      # frame px (post-.ax), as Result.raw_pts
    gsd: float                           # m per frame px
    bands: list = None
    date: tuple = None                   # (year, month, day), crown_annotator.parse_date


@dataclass
class Crown:
    name: str
    fp: str
    ax: dict
    pts: np.ndarray
    gsd: float
    bands: list = None
    date: tuple = None
    targets: list = field(default_factory=list)


@dataclass
class Redrawn:
    key: object
    status: str                          # one of STATUSES
    pts: np.ndarray = None               # frame px; None: keep the registered outline (or, "gone", no outline)
    note: str = ""
    cover: float = None                  # leaf cover %, None when not told or the tree is gone
    check: str = ""                      # why the user should look at this date


@dataclass
class History:
    """What the earlier questions said of a crown."""
    said: list = field(default_factory=list)            # (date, status)
    last: bytes = None                                  # JPEG: the crown as drawn last
    last_date: tuple = None
    gone: int = 0                                       # images in a row without the tree, "unsure" aside


@dataclass
class Report:
    asked: int = 0                       # crown-dates answered
    drawn: int = 0
    cost: float = 0.0
    failed: list = field(default_factory=list)          # (what, why)
    problem: str = ""                    # why it ended early, when the user can put it right
    stopped: bool = False


def estimate(n, model=MODEL, crowns=1):
    """Dollars for ``n`` crown-dates; None for a model whose price is not listed."""
    p = co.PRICES.get(model)
    if not p:
        return None
    asks = max(math.ceil(n / GROUP), min(n, crowns))
    return ((asks * TOKENS[0] + (n + max(0, asks - crowns)) * TOKENS[1]) * p[0] + n * TOKENS[2] * p[1]) / 1e6


def date_text(d):
    return "-".join(("%04d", "%02d", "%02d")[i] % v for i, v in enumerate(d or ()) if v) or "date unknown"


def earlier_text(history, outline="with the outline drawn then"):
    """What a question says of the dates answered before it; "" for the first question of a crown."""
    if not history or not history.said:
        return ""
    text = "\nEarlier pictures of this tree were answered before: %s.%s\n" % (
        ", ".join("%s %s" % (date_text(d), st) for d, st in history.said),
        " last.jpg shows it on %s %s." % (date_text(history.last_date), outline) if history.last else "")
    if any(st in (DEAD, GONE) for _d, st in history.said):
        text += ("A dead tree does not come back to life and a fallen one does not stand up again: leaves in its "
                 "place are then another tree, a neighbour's branches or young plants, and its status stays \"dead\" "
                 "or \"gone\". Only if you clearly see the very crown of ref.jpg again, with its size and its "
                 "neighbours, was the earlier answer wrong.\n")
    return text


def question_text(side_m, ref_date, dates, history=None):
    """``side_m``: metres a picture shows, 0 = unknown."""
    listed = "\n".join("- date_%d.jpg: %s" % (i + 1, date_text(d)) for i, d in enumerate(dates))
    return """Draw one tree crown again on several dates.

ref.jpg shows the tree from above%(ref)s with the outline of its crown in yellow: this is the tree to follow. The other pictures (listed below) show the same place on other dates, at the same scale: %(n)d x %(n)d px%(m)s. In them the yellow cross is where an automatic registration put the middle of the crown. It is usually near it, but it can be off by several metres, and then it stands on a neighbour.
%(list)s
%(before)s
For each date:
1. Find the same tree. Use the crowns and gaps around it in ref.jpg, not only the cross. Colours differ between dates because of light and season.
2. Give its status:
%(status)s
3. Draw the outline of the crown as it is on that date: everything of this one tree, its foliage or its bare branches out to their tips. A crown can grow, lose branches or shrink; do not copy the yellow outline. The edge is where leaf size, colour or texture changes to a neighbour's, or where a dark gap separates two trees. For "dead", draw what still stands. For "gone", the outline is []. A new tree growing in the gap is not this tree.
4. Give "cover", its leaf cover, 0 to 100, within the outline you drew. %(cover)s For "gone" and "unsure" it is null.

An outline is 24 to 36 points in order along the edge, all the way round, in pixels of that picture: the small yellow labels along the top and left edges show them, (0, 0) is the top left, x goes right, y goes down.

%(short)s{"1":{"status":"alive","cover":85,"outline":[[x,y],[x,y],...]},"2":{...},...}""" % {
        "ref": " (%s)" % date_text(ref_date) if ref_date else "", "n": PX, "list": listed, "before": earlier_text(history),
        "status": STATUS_TEXT, "short": SHORT_TEXT, "cover": LEAF_COVER,
        "m": ", about %.0f m wide" % side_m if side_m else ""}


_ENTRY = re.compile(r'"(?:date_)?(\d{1,2})(?:\.jpg)?"\s*:\s*\{\s*"status"\s*:\s*"(\w+)"\s*,\s*(?:"cover"\s*:\s*(null|[\d.]+)\s*,\s*)?"outline"\s*:\s*(\[\s*\]|%s)'
                    % co._LIST.pattern)


def _cover(text):
    try:
        return min(100.0, max(0.0, float(text)))
    except (TypeError, ValueError):
        return None


def parse(text):
    """{number of the date: (status, Nx2 array in picture px, leaf cover % or None)}, None when there is no answer in the text. Of an
    answer that was cut off the complete dates count."""
    out = {int(m.group(1)): (m.group(2).lower(), np.array(json.loads(m.group(4)), float).reshape(-1, 2),
                               _cover(m.group(3)))
           for m in _ENTRY.finditer(text or "")}
    return {k: v for k, v in out.items() if v[0] in STATUSES} or None


def close_up(read, fp, ax, centre, side, bands=None):
    """(PX x PX x 3 picture without marks, (x0, y0, sx, sy)): a square of ``side`` frame px around ``centre``.
    ``read``: canopy_finder.Frames.read. None when hardly any of it holds data."""
    x0, y0 = (int(math.floor(c - side / 2.0)) for c in centre)
    n = max(8, int(round(side)))
    a, ok, (fx, fy), (ox, oy) = read(fp, ax, x0, y0, x0 + n, y0 + n, bands=bands, factor=max(1.0, n / float(PX)))
    if a.size == 0 or ok.mean() < 0.3:
        return None
    a = a[..., :3] if a.shape[2] >= 3 else np.repeat(a[..., :1], 3, axis=2)
    a = np.nan_to_num(a.astype(np.float32))
    lo, hi = np.percentile(a[ok], (0.5, 99.5), axis=0).astype(np.float32)
    a[~ok] = lo
    h, w = a.shape[:2]
    a = cv2.resize(np.ascontiguousarray(a), (PX, PX), interpolation=cv2.INTER_AREA if min(h, w) >= PX else cv2.INTER_LINEAR)
    ok = cv2.resize(ok.astype(np.uint8), (PX, PX), interpolation=cv2.INTER_NEAREST) > 0
    im = co.make_photo(a, (lo, np.maximum(hi, lo + np.maximum(1e-6, np.abs(lo) * 1e-3))))
    im[~ok] = 0
    return im, (float(ox), float(oy), w * fx / PX, h * fy / PX)


def _cross(im, x, y):
    for colour, width in ((co.BLACK, 6), (co.YELLOW, 2)):
        cv2.line(im, (x - 14, y), (x + 14, y), colour, width, cv2.LINE_AA)
        cv2.line(im, (x, y - 14), (x, y + 14), colour, width, cv2.LINE_AA)


def _to_px(q, aff):
    return (np.asarray(q, float) - aff[:2]) / aff[2:]


def _middle(pts):
    pts = np.asarray(pts, float).reshape(-1, 2)
    return (pts.min(0) + pts.max(0)) / 2.0


def questions(crown):
    """Its targets of each question, in order of date."""
    ts = sorted(crown.targets, key=lambda t: t.date or (9999, 0, 0))
    return [ts[i:i + GROUP] for i in range(0, len(ts), GROUP)]


def remember(status, date, history):
    """The status of the next date, put into ``history``."""
    if status == GONE:
        history.gone += 1
    elif status != UNSURE:
        history.gone = 0
    history.said.append((date, status))


def in_series(status, date, history):
    """(status, why the user should look at this date or "") of an answer in the light of the earlier ones; ``history``
    with it. A tree that was gone on two images stays gone."""
    dead, check = next((d for d, st in history.said if st == DEAD), None), ""
    if status in (ALIVE, LEAFLESS, DEAD) and history.gone >= 2:
        status, check = GONE, "Claude saw it %s here, after it was gone" % status
    elif status in (ALIVE, LEAFLESS) and history.gone:
        check = "%s, but gone on the image before" % status
    elif status in (ALIVE, LEAFLESS) and dead is not None:
        check = "%s, but dead on %s" % (status, date_text(dead))
    remember(status, date, history)
    return status, check


def settle(r, date, history):
    """The answer ``r`` of one date in the light of the earlier ones, and ``history`` with it."""
    status, check = in_series(r.status, date, history)
    if status != r.status:
        r = Redrawn(r.key, status, None, "the tree was gone before")
    r.check = check
    return r


def _side_m(crown):
    return ROOM * float(np.ptp(np.asarray(crown.pts, float).reshape(-1, 2), axis=0).max()) * crown.gsd


def make_images(read, crown, targets, history=None):
    """([(name, JPEG)], [(target, picture without marks, affine)]) of a question; a target with no pixels is left out."""
    side = _side_m(crown)
    got = close_up(read, crown.fp, crown.ax, _middle(crown.pts), side / crown.gsd, crown.bands)
    if got is None:
        raise RuntimeError("the source crown could not be read")
    im = got[0].copy()
    co._ring(im, _to_px(crown.pts, got[1]), co.YELLOW, 3)
    images, seen = [("ref.jpg", co.picture_jpeg(co._label_edges(im)))], []
    if history and history.last:
        images.append(("last.jpg", history.last))
    for t in targets:
        got = close_up(read, t.fp, t.ax, _middle(t.pts), side / t.gsd, t.bands)
        if got is None:
            continue
        im = got[0].copy()
        g = co.polygon(np.asarray(t.pts, float))
        x, y = _to_px(co.middle_of(g) if g is not None else _middle(t.pts), got[1])
        _cross(im, int(round(x)), int(round(y)))
        seen.append((t, *got))
        images.append(("date_%d.jpg" % len(seen), co.picture_jpeg(co._label_edges(im))))
    return images, seen


def take(t, plain, aff, status, q):
    """The Redrawn of one date: ``q`` is Claude's outline in picture px."""
    if status == GONE:
        return Redrawn(t.key, GONE, None, "the tree is gone")
    if status == UNSURE:
        return Redrawn(t.key, UNSURE, None, "too unclear to draw: the registered outline is kept")
    g = co.polygon(np.clip(q, 0, PX)) if len(q) >= 3 else None
    if g is None or co.width_of(g) < 0.03 * PX or g.area > 0.9 * PX * PX:
        return Redrawn(t.key, status, None, "no usable outline in the answer: the registered one is kept")
    try:
        g = co.snap_to_edge(ca.ArrayReader(np.ascontiguousarray(plain)), g, _LOOK)
    except Exception:                                  # Smart Canopy: Claude's own line will do
        logging.debug("[crown redraw] the outline was not laid on the edge", exc_info=True)
    pts = np.array(co._largest(g).exterior.coords)[:-1]
    return Redrawn(t.key, status, pts * aff[2:] + aff[:2])


def in_turn(todo, ask, stopper, parallel=PARALLEL, progress=None, done=None):
    """Asks the questions of many crowns: those of a crown one after the other, ``parallel`` crowns at a time. ``todo``:
    [(crown, [its targets of a question, ...], its History)]; ``ask(crown, targets, history)`` -> ([answer of a date], $),
    in another thread; ``done(answer)`` and ``progress(crown-dates, of all, $ so far)`` are called in this one. It ends
    early at a SystemExit (a rejected key), or when nothing is answered and three questions failed. Returns a Report."""
    todo, rep = [t for t in todo if t[1]], Report()
    total, n, bad = sum(len(ts) for _c, qs, _h in todo for ts in qs), 0, 0
    if progress:
        progress(0, total, 0.0)
    with ThreadPoolExecutor(max(1, parallel)) as pool:
        jobs = {pool.submit(ask, c, qs[0], h): (c, qs, h) for c, qs, h in todo}
        while jobs:
            job = next(iter(wait(jobs, return_when=FIRST_COMPLETED).done))
            c, qs, h = jobs.pop(job)
            ts = qs[0]
            n += len(ts)
            if len(qs) > 1 and not stopper():
                jobs[pool.submit(ask, c, qs[1], h)] = (c, qs[1:], h)
            try:
                got, cost = job.result()
            except co.Stopped:
                continue
            except SystemExit as exc:                  # a rejected key, an unknown model: it would be the same for all
                rep.problem = rep.problem or str(exc)
                stopper.stop()
                continue
            except Exception as exc:
                logging.warning("[ask Claude] %s: %s", c.name, exc)
                rep.failed.append(("%s, %d image(s)" % (c.name, len(ts)), str(exc)))
                bad += 1
                if bad >= 3 and not rep.asked:
                    rep.problem = rep.problem or str(exc)
                    stopper.stop()
            else:
                rep.cost += cost
                rep.asked += len(got)
                for r in got:
                    if done:
                        done(r)
            if progress:
                progress(n, total, rep.cost)
    rep.stopped = bool(stopper()) and not rep.problem
    return rep


def run(read, crowns, client, model=MODEL, effort=EFFORT, cache_dir="", parallel=PARALLEL, stopper=None,
        progress=None, done=None):
    """Draws the crowns again. ``done(Redrawn)`` for every crown-date answered, ``progress(n, total, $)``: both are
    called from the thread that called run(). What was not answered keeps its registered outline. Returns a Report."""
    stopper, drawn = stopper or co.Stopper(), []
    opt = co.Options(scale=1.0, model=model, effort=effort, cache_dir=cache_dir)
    drawing = threading.Semaphore(max(1, min(3, (os.cpu_count() or 2) // 2)))      # pictures and Smart Canopy

    def ask(crown, targets, history):          # one at a time for a crown: the history needs no lock
        stopper.check()
        with drawing:
            images, seen = make_images(read, crown, targets, history)
        if not seen:
            return [], 0.0
        text = question_text(_side_m(crown) if crown.gsd != 1.0 else 0, crown.date, [t.date for t, _p, _a in seen],
                             history)
        answer = co.ask_claude(client, text, images, opt, stopper, read=parse)
        found, out = parse(answer.text), []
        with drawing:
            for i, (t, plain, aff) in enumerate(seen):
                if i + 1 not in found:
                    continue
                status, q, cover = found[i + 1]
                r = settle(take(t, plain, aff, status, q), t.date, history)
                r.cover = cover if r.status in (ALIVE, LEAFLESS, DEAD) else None
                out.append(r)
                if r.pts is not None and not r.check:
                    im = plain.copy()
                    co._ring(im, _to_px(r.pts, aff), co.YELLOW, 3)
                    history.last, history.last_date = co.picture_jpeg(im), t.date
        return out, 0.0 if answer.cached else answer.cost

    def got(r):
        drawn.append(r.pts is not None)
        if done:
            done(r)
    rep = in_turn([(c, questions(c), History()) for c in crowns], ask, stopper, parallel, progress, got)
    rep.drawn = sum(drawn)
    return rep
