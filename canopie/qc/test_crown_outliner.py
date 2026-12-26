"""
"Outline crowns with Claude" (crown_outliner.py, crown_outliner_dialog.py): an area of an image is
cut into pictures, Claude marks the trees in them, Smart Canopy draws the edges, and the crowns
become polygons of the image.

No model is called and nothing is billed. FakeClaude is a local server that speaks the streaming
Messages API and knows only the picture it is sent: it looks for the bright discs whose centre is
inside the magenta line, and answers in the pixels of that picture. So a wrong scale, offset or
line puts the crowns in the wrong place, and the tests know where the trees really are. In the
refine pass it draws the disc under the yellow cross, and the discs without a cyan line.
"""
import base64
import json
import os
import re
import sys
import textwrap
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import pytest
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

from .. import crown_annotator as ca
from .. import crown_outliner as co

pytestmark = [pytest.mark.polygons]

CM = 0.1                                 # m per pixel of the synthetic orthomosaic
STEP = 160                               # px between its trees
W, H = 8 * STEP + 10, 6 * STEP + 10


@pytest.fixture(scope="module")
def forest():
    """(image, [crown polygon]): 48 leafy crowns 9-12 m wide on dark ground."""
    rng = np.random.default_rng(4)
    img, trees = rng.normal(0, 3, (H, W, 1)).astype(np.float32) + np.array((38, 34, 26), np.float32), []
    leaves = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 2.0)
    leaves = (leaves / leaves.std())[..., None] * 12
    a = np.linspace(0, 2 * np.pi, 49)[:-1]
    for cy in range(STEP // 2 + 5, H, STEP):
        for cx in range(STEP // 2 + 5, W, STEP):
            r = rng.uniform(44, 60) * (1 + 0.1 * np.sin(3 * a + rng.uniform(0, 6)))
            x, y = (cx, cy) + rng.uniform(-6, 6, 2)
            ring = np.column_stack((x + r * np.cos(a), y + r * np.sin(a)))
            mask = np.zeros((H, W), np.uint8)
            cv2.fillPoly(mask, [np.round((ring - 0.5) * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
            img[mask > 0] = rng.uniform((70, 125, 45), (105, 165, 75)).astype(np.float32) + leaves[mask > 0]
            trees.append(Polygon(ring))
    return np.clip(img, 0, 255).astype(np.uint8), trees


def see(photo, outline=False, missed=False):
    """What FakeClaude answers for a photo: {"1": [[x, y], ...], ...}. ``missed``: only trees that have no
    cyan line around them."""
    rgb = photo.astype(int)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    line = ((r > 150) & (b > 150) & (g < 110)).astype(np.uint8)
    ys, xs = np.nonzero(line)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    tree = ((rgb.mean(-1) > 70) & (cv2.dilate(line, np.ones((7, 7), np.uint8)) == 0)).astype(np.uint8)
    tree = cv2.morphologyEx(tree, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    n, lab, stats, centres = cv2.connectedComponentsWithStats(tree)
    cyan, out = (r < 110) & (g > 170) & (b > 170), {}
    for i in range(1, n):
        cx, cy = centres[i]
        if stats[i, 4] < 5000 or not (x0 < cx < x1 and y0 < cy < y1):
            continue
        if missed and cyan[cv2.dilate((lab == i).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0].sum() > 60:
            continue
        ring = max(cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
        ring = ring[:, 0].astype(float)

        def at(k, share):
            return (cx, cy) + share * (ring[np.linspace(0, len(ring), k, endpoint=False).astype(int)] - (cx, cy))
        pts = at(26, 1.0) if outline else np.vstack((at(12, 0.8), at(6, 0.42), [(cx, cy)]))
        out[str(len(out) + 1)] = np.round(pts).astype(int).tolist()
    return out


def see_cross(photo):
    """What FakeClaude draws in a close-up: the disc under the yellow cross with its black rim."""
    cross, on = np.zeros((41, 41, 3), np.uint8), np.zeros((41, 41, 3), np.uint8)
    for a, b in (((6, 20), (34, 20)), ((20, 6), (20, 34))):
        cv2.line(on, a, b, (1, 1, 1), 5)
    for a, b in (((7, 20), (33, 20)), ((20, 7), (20, 33))):
        cv2.line(cross, a, b, co.YELLOW, 2)
    x, y = np.add(cv2.minMaxLoc(cv2.matchTemplate(photo, cross, cv2.TM_SQDIFF, mask=on))[2], 20)
    tree = cv2.morphologyEx((photo.mean(-1) > 70).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
    lab = cv2.connectedComponents(tree)[1]
    assert lab[y, x], "the cross is on no tree"
    ring = max(cv2.findContours((lab == lab[y, x]).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
    return ring[np.linspace(0, len(ring), 30, endpoint=False).astype(int), 0].tolist()


def _sse(handler, events):
    handler.send_response(200)
    handler.send_header("content-type", "text/event-stream")
    handler.end_headers()
    for ev in events:
        handler.wfile.write(("event: %s\ndata: %s\n\n" % (ev["type"], json.dumps(ev))).encode())


def _message(text, stop_reason="end_turn", model="claude-opus-5-6", tokens=(6000, 20000)):
    """The events of one answer, its text in pieces, after a thinking block."""
    yield {"type": "message_start", "message": {"model": model, "usage": {"input_tokens": tokens[0], "output_tokens": 1}}}
    yield {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}}
    yield {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "xx"}}
    yield {"type": "content_block_stop", "index": 0}
    yield {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}}
    for i in range(0, len(text), 400):
        yield {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": text[i:i + 400]}}
    yield {"type": "content_block_stop", "index": 1}
    yield {"type": "message_delta", "delta": {"stop_reason": stop_reason}, "usage": {"output_tokens": tokens[1]}}
    yield {"type": "message_stop"}


def _refuse(status, message, **headers):
    """A turn of FakeClaude's script: this error instead of an answer."""
    def turn(handler):
        data = json.dumps({"type": "error", "error": {"type": "x", "message": message}}).encode()
        handler.send_response(status)
        for k, v in headers.items():
            handler.send_header(k.replace("_", "-"), v)
        handler.send_header("content-length", str(len(data)))
        handler.end_headers()
        handler.wfile.write(data)
    return turn


class FakeClaude:
    def __init__(self):
        self.asked = []                  # (headers, body) of every request
        self.script = []                 # what the next requests get instead of an answer
        self.open = threading.Event()    # answers wait for it
        self.open.set()
        self.spoil = {}                  # {"first", "close", "search": what to do to such an answer}
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                fake.asked.append(({k.lower(): v for k, v in self.headers.items()}, body))
                turn = fake.script.pop(0) if fake.script else None
                try:
                    if turn is not None:
                        turn(self)
                    else:
                        fake.open.wait(60)
                        kind = fake.kind(body)
                        seen = fake.spoil.get(kind, lambda a: a)(fake.answer(body, kind))
                        _sse(self, _message(json.dumps(seen, separators=(",", ":")), model=body["model"]))
                except (ConnectionError, OSError):
                    pass                 # the run was stopped

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = "http://127.0.0.1:%d/v1/messages" % self.server.server_port
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @staticmethod
    def pictures(body):
        """{label: picture} of a request."""
        content, out = body["messages"][0]["content"], {}
        for label, im in zip(content, content[1:]):
            if im["type"] == "image":
                data = np.frombuffer(base64.b64decode(im["source"]["data"]), np.uint8)
                out[label["text"]] = cv2.imdecode(data, cv2.IMREAD_COLOR)[..., ::-1]
        return out

    @staticmethod
    def text(body):
        return body["messages"][0]["content"][-1]["text"]

    def kind(self, body):
        """Which question it is: "first", "close" or "search"."""
        text = self.text(body)
        return "search" if text.startswith("Find the tree crowns that were missed") else \
            "close" if "A small yellow cross stands on one tree" in text else "first"

    def answer(self, body, kind):
        pics = self.pictures(body)
        if kind == "close":
            assert list(pics) == ["crown_%d.jpg:" % (i + 1) for i in range(len(pics))]
            return {str(i + 1): see_cross(p) for i, p in enumerate(pics.values())}
        return see(pics["photo.jpg:"], kind == "search" or self.text(body).startswith("Draw the outlines"), kind == "search")

    def asked_for(self, kind):
        """The requests of a kind."""
        return [body for _h, body in self.asked if self.kind(body) == kind]


@pytest.fixture
def fake(monkeypatch):
    f = FakeClaude()
    monkeypatch.setattr(ca, "API_URL", f.url)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    yield f
    f.open.set()
    f.server.shutdown()
    f.server.server_close()


def _options(**kw):
    return co.Options(**{"scale": 10.5 / co.CROWN_PX / CM, "ground": CM, "typical": (169, 225), **kw})


def _run(forest, area, log=None, **kw):
    img, _trees = forest
    names = ("known", "progress", "stopper", "plan")
    return co.run(ca.ArrayReader(img), area, _options(**{k: v for k, v in kw.items() if k not in names}),
                  ca.make_client("test-key"), log=(log.append if log is not None else lambda t: None),
                  **{k: kw[k] for k in names if k in kw})


def _inside(trees, area):
    return [t for t in trees if area.contains(t.centroid)]


def _score(res, trees):
    return co.compare([co.polygon(c) for c in res.crowns], trees)


ONE = box(330, 170, 810, 490)            # six trees, in one picture
DRAWN = {"mode": co.MODE_OUTLINE}        # for tests of the calls: Smart Canopy would only take time


# ── from an area to crowns ───────────────────────────────────────────────
@pytest.mark.parametrize("mode", [co.MODE_CLICKS, co.MODE_OUTLINE])
def test_every_tree_whose_centre_is_in_the_area_is_outlined_once_and_in_its_place(forest, fake, mode):
    area, log, steps = box(165, 5, 965, 805), [], []
    res = _run(forest, area, log, mode=mode, progress=lambda *a: steps.append(a))
    want = _inside(forest[1], area)
    assert res.pictures == len(fake.asked) == res.answered == 2 and not res.failed and not res.stopped
    seam = co.plan_pictures(area, _options().scale, (W, H))[0].core.boundary
    assert sum(seam.distance(t.centroid) < 10 for t in want) == 5      # the seam runs through five trees
    assert len(want) == 25 and len(res.crowns) == 25
    s = _score(res, want)
    assert s["found"] == 25 and s["iou"] > (0.9 if mode == co.MODE_OUTLINE else 0.85), s
    # numbered like text: the first row from left to right, then the next
    xy = np.array([c.mean(0) for c in res.crowns])
    assert (np.diff(xy[:5, 0]) > 0).all() and xy[:5, 1].max() < xy[5:, 1].min()
    # the crowns don't overlap
    shapes = [co.polygon(c) for c in res.crowns]
    assert sum(g.area for g in shapes) == pytest.approx(unary_union(shapes).area, rel=0.005)
    assert steps[0] == ("ask", 0, res.pictures) and ("ask", res.pictures, res.pictures) in steps
    assert res.cost == pytest.approx(res.pictures * (6000 * 4 + 20000 * 20) / 1e6)
    assert "%d pictures of 5.3 cm per pixel" % res.pictures in log[0]


def test_a_16_bit_image_and_a_coarse_one_work_as_well(forest, fake):
    img, trees = forest
    want = _inside(trees, ONE)
    deep = co.run(ca.ArrayReader(img.astype(np.uint16) * 37 + 500), ONE, _options(), ca.make_client("k"), log=lambda t: None)
    assert _score(deep, want)["found"] == 6
    # half the resolution: 20 cm pixels, enlarged for Claude
    small = cv2.resize(img, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    half = box(*(v / 2 for v in ONE.bounds))
    res = co.run(ca.ArrayReader(small), half, _options(scale=10.5 / co.CROWN_PX / 0.2, ground=0.2), ca.make_client("k"),
                 log=lambda t: None)
    s = co.compare([co.polygon(c * 2) for c in res.crowns], want)
    assert s["found"] == 6 and s["iou"] > 0.8


def test_what_is_sent_for_a_picture(forest, fake):
    img, trees = forest
    known = [co.Known(t) for t in trees[24:]] + [co.Known(trees[23], by_hand=False)]
    area = box(330, 10, 810, 330)
    _run(forest, area, known=known, note="  Many trees\nare leafless. ", effort="high", scene="gallery forest")
    (headers, body), = fake.asked
    assert headers["x-api-key"] == "test-key" and headers["anthropic-version"] == co.API_VERSION
    assert body["model"] == "claude-opus-5-6" and body["stream"] is True and body["max_tokens"] == 128000
    assert body["output_config"] == {"effort": "high"}
    assert body["fallbacks"] == "default" and headers["anthropic-beta"] == co.FALLBACK_BETA
    assert not {"temperature", "top_p", "top_k", "thinking"} & set(body)
    pics = fake.pictures(body)
    assert list(pics) == ["example.jpg:", "photo.jpg:"]
    h, w = pics["photo.jpg:"].shape[:2]
    assert w == pytest.approx(480 / _options().scale + 2 * co.MARGIN_PX, abs=3)      # the area and its margin
    text = fake.text(body)
    assert "gallery forest seen straight from above, %d x %d px, 5.3 cm per pixel" % (w, h) in text
    assert "example.jpg: another part of the same forest" in text
    assert "Many trees are leafless." in text and "Leave out palms, dark gaps" in text
    widths = [co.width_of(t) / _options().scale for t in trees[24:]]
    assert "%d to %d px across" % (round(np.percentile(widths, 25), -1), round(np.percentile(widths, 75), -1)) in text
    # the example has cyan outlines, the photo has none
    cyan = [((p[..., 1] > 170) & (p[..., 2] > 170) & (p[..., 0] < 90)).mean() for p in pics.values()]
    assert cyan[0] > 0.004 and cyan[1] < 1e-4


def test_the_example_shows_the_users_crowns_but_no_palms(forest):
    img, trees = forest
    reads = []

    def read(i):
        reads.append(i)
        return trees[i], i == 30         # its file says that it is a palm
    known = [co.Known(t, by_hand=i != 31, read=lambda i=i: read(i)) for i, t in enumerate(trees)]
    area = box(330, 10, 810, 330)
    plan = co.prepare(ca.ArrayReader(img), area, _options(), known)
    assert len(plan.example_crowns) >= co.MIN_FOR_EXAMPLE and not {30, 31} & set(plan.example_crowns)
    assert plan.example_note == "another part" and len(reads) < len(trees)   # only the files it needs are read
    shown = unary_union([known[i].shape for i in plan.example_crowns])
    assert not shown.intersects(area)
    assert not co.prepare(ca.ArrayReader(img), area, _options(example=False), known).example
    assert not co.prepare(ca.ArrayReader(img), area, _options(), known[:5]).example
    # crowns inside the area only: better than none
    plan = co.prepare(ca.ArrayReader(img), box(0, 0, W, H), _options(), known)
    assert plan.example and plan.example_note == "a part"


def test_trees_that_are_outlined_already_are_left_out_and_not_crossed(forest, fake):
    img, trees = forest
    want, log = _inside(trees, ONE), []
    theirs = [want[0].buffer(4), want[4].buffer(4)]
    res = _run(forest, ONE, log, known=[co.Known(g) for g in theirs])
    assert len(res.crowns) == 4 and _score(res, want[1:4] + want[5:])["found"] == 4 and res.score is None
    assert all(co.polygon(c).intersection(unary_union(theirs)).area < 20 for c in res.crowns)
    assert any("2 trees are outlined already" in t for t in log)
    # with skip_existing off all are outlined, and measured against the user's own
    res = _run(forest, ONE, known=[co.Known(g) for g in theirs] + [co.Known(want[1], by_hand=False)], skip_existing=False)
    assert len(res.crowns) == 6 and res.score["n"] == res.score["found"] == 2 and res.score["iou"] > 0.7


def test_a_plot_polygon_is_not_a_crown(forest, fake):
    """A plot drawn over the area is narrower than the widest crown there can be: its trees are not 'outlined
    already', and it is no example of a crown."""
    trees = forest[1]
    plot = box(*ONE.buffer(20).bounds)
    assert co.width_of(plot) < _options().widest
    res = _run(forest, ONE, known=[co.Known(plot)] + [co.Known(t) for t in trees[24:]])
    assert len(res.crowns) == 6
    assert co.crowns_among([co.Known(plot), co.Known(trees[0])], trees, 1e9) == [1]
    assert co.crowns_among([co.Known(plot), co.Known(trees[0])], [], 1e9) == [0, 1]
    assert co.crowns_among([co.Known(plot), co.Known(trees[0])], [], 200) == [1]
    # a big crown that Claude cut in six is still a crown, but a round plot with ten trees is not
    big = Point(500, 500).buffer(170)

    def pieces(n):
        return [Point(500 + 110 * np.cos(a), 500 + 110 * np.sin(a)).buffer(25)
                for a in np.linspace(0, 2 * np.pi, n + 1)[:-1]]
    assert co.crowns_among([co.Known(big)], pieces(6), 1e9) == [0]
    assert co.crowns_among([co.Known(big)], pieces(10), 1e9) == []


# ── the pictures ─────────────────────────────────────────────────────────
@pytest.mark.parametrize("bounds, scale", [((0, 0, 9000, 7000), 1.0), ((100, 200, 700, 9000), 0.7), ((50, 50, 90, 80), 0.5),
                                           ((0, 0, 48031, 50101), 2.8), ((8000, 100, 12000, 900), 1.3)])
def test_the_pictures_cover_the_area_and_are_not_shrunk_by_claude(bounds, scale):
    raster = (50000, 51000) if bounds[2] > 20000 else (10000, 9500)
    area = box(*bounds)
    pics = co.plan_pictures(area, scale, raster)
    seen = area.intersection(box(0, 0, *raster))
    assert unary_union([p.core for p in pics]).symmetric_difference(seen).area < 1e-6 * seen.area + 1
    assert [p.index for p in pics] == list(range(len(pics)))
    for p in pics:
        w, h = p.size
        assert max(w, h) <= 2000 and -(-w // 28) * -(-h // 28) <= 4784
        assert (p.box[2] - p.box[0]) / w == pytest.approx(scale, rel=0.02)
        want = p.core.buffer(co.MARGIN_PX * scale * 0.98, join_style=2).intersection(box(0, 0, *raster))
        assert box(*p.box).contains(want)
    # as few as possible: on average more than half of the largest square is used
    if len(pics) > 4:
        assert seen.area / scale ** 2 / len(pics) > 0.5 * 1482 ** 2


def test_an_area_outside_the_image_has_no_pictures(forest):
    assert co.plan_pictures(box(20000, 0, 21000, 500), 1.0, (10000, 9000)) == []
    with pytest.raises(ValueError, match="outside"):
        co.prepare(ca.ArrayReader(forest[0]), box(9000, 0, 9500, 400), _options())


def test_nothing_is_sent_of_the_empty_part_of_an_orthomosaic(forest):
    img = np.zeros((H, 3 * W, 3), np.uint8)
    img[:, :W] = forest[0]
    reader = ca.ArrayReader(img)
    area = box(0, 0, 3 * W, H)
    everything = co.plan_pictures(area, _options().scale, (3 * W, H))
    pics = co.prepare(reader, area, _options()).pictures
    assert 0 < len(pics) < len(everything) and [p.index for p in pics] == list(range(len(pics)))
    assert unary_union([p.core for p in pics]).contains(box(1, 1, W - 1, H - 1))
    with pytest.raises(ValueError, match="empty"):
        co.prepare(reader, box(W + 400, 100, 2 * W, 700), _options())


def test_a_tree_marked_in_two_pictures_is_kept_once():
    pics = co.plan_pictures(box(0, 0, 3000, 1000), 1.0, (3000, 1000))
    seam = pics[0].cell[2]
    assert len(pics) == 2

    def tree(x, y, r, picture):
        g = Point(x, y).buffer(r)
        return co.Tree(np.array(g.exterior.coords), picture, g)
    left, right = tree(seam - 20, 500, 90, 0), tree(seam - 10, 505, 85, 1)
    beside, alone = tree(seam + 160, 500, 80, 1), tree(300, 300, 80, 0)
    kept, n = co.merge_seams([left, right, beside, alone], pics)
    assert n == 1 and kept == [left, beside, alone]          # its centre lies on the left
    same = [tree(300, 300, 80, 0), tree(320, 300, 40, 0)]    # two marks of one picture are Claude's own choice
    assert co.merge_seams(same, pics) == (same, 0)


# ── the answers ──────────────────────────────────────────────────────────
def test_an_answer_is_read_with_words_around_it_and_when_it_was_cut_off():
    a = co.parse_answer('Here you are:\n```json\n{"1":[[1,2],[3,4],[5,6]],\n "2":[[7.5,8],[9,-1]]}\n``` 2 trees [1, 2].')
    assert [t.tolist() for t in a] == [[[1, 2], [3, 4], [5, 6]], [[7.5, 8], [9, -1]]]
    assert len(co.parse_answer('{"1":[[1,2],[3,4]],"2":[[7,8],[9,1')) == 1
    assert co.parse_answer("{}") == [] and co.parse_answer(" { } ") == []
    for nothing in ("", None, "I can't see any trees.", '{"1":[]'):
        assert co.parse_answer(nothing) is None


def test_points_far_outside_the_picture_are_dropped():
    pic = co.Picture(0, None, (), (), (1000, 800), (500.0, 100.0, 2.0, 2.0))
    ans = co.Answer(text='{"1":[[10,10],[1010,790],[5000,20]],"2":[[4000,1],[4000,9]]}')
    tree, = co.to_trees(ans, pic, _options())
    assert tree.points.tolist() == [[520, 120], [2500, 1680]]       # 1010 is taken as the edge, 5000 is a mistake


def test_answers_are_kept_so_that_the_same_picture_is_not_paid_twice(forest, fake, tmp_path):
    kept, log = str(tmp_path / "kept"), []
    first = _run(forest, ONE, cache_dir=kept, **DRAWN)
    again = _run(forest, ONE, log, cache_dir=kept, **DRAWN)
    assert len(fake.asked) == 1 and first.cost > 0 and again.cost == 0
    assert all(np.array_equal(a, b) for a, b in zip(first.crowns, again.crowns)) and len(again.crowns) == 6
    assert any("kept from an earlier run" in t for t in log)
    _run(forest, ONE, cache_dir=kept, ask_again=True, **DRAWN)
    assert len(fake.asked) == 2
    for n, other in enumerate(({"note": "Look for figs."}, {"model": "claude-sonnet-5-6"}, {"effort": "low"},
                               {"mode": co.MODE_CLICKS})):
        _run(forest, ONE, cache_dir=kept, **{**DRAWN, **other})
        assert len(fake.asked) == 3 + n, other
    for name in os.listdir(kept):                            # a damaged file is asked for again, not trusted
        with open(os.path.join(kept, name), "w") as fh:
            fh.write("{")
    assert len(_run(forest, ONE, cache_dir=kept, **DRAWN).crowns) == 6 and len(fake.asked) == 7


# ── what can go wrong with the API ───────────────────────────────────────
@pytest.fixture
def waits(monkeypatch):
    """How long the engine would have waited between tries."""
    out = []
    monkeypatch.setattr(co.Stopper, "sleep", lambda self, seconds: out.append(seconds))
    return out


def test_a_busy_or_broken_connection_is_tried_again(forest, fake, waits):
    fake.script = [
        _refuse(429, "slow down", retry_after="37"), _refuse(529, "overloaded"),
        lambda h: _sse(h, [{"type": "message_start", "message": {}}, {"type": "error", "error": {"message": "Overloaded"}}]),
        lambda h: _sse(h, list(_message('{"1":[[1,2],[3,4]]}'))[:-2])]              # cut off before its end
    res = _run(forest, ONE, **DRAWN)
    assert len(fake.asked) == 5 and waits == [37, 10, 20, 40]
    assert len(res.crowns) == 6 and not res.failed


def test_a_model_without_fallbacks_is_asked_without_them(forest, fake):
    fake.script = [_refuse(400, "fallbacks: not supported on this model")]
    assert len(_run(forest, ONE, **DRAWN).crowns) == 6
    (h1, b1), (h2, b2) = fake.asked
    assert b1.pop("fallbacks") and "fallbacks" not in b2 and "anthropic-beta" not in h2 and b1 == b2
    _run(forest, ONE, model="claude-haiku-5-5", **DRAWN)
    assert "fallbacks" not in fake.asked[-1][1] and "anthropic-beta" not in fake.asked[-1][0]


@pytest.mark.parametrize("script, says", [
    ([_refuse(401, "invalid x-api-key")], "key"), ([_refuse(404, "model: nope")], "Unknown model"),
    ([_refuse(400, "x"), _refuse(400, "Your credit balance is too low")], "credit balance is too low")])
def test_what_only_the_user_can_put_right_ends_the_run_at_once(forest, fake, script, says):
    fake.script = list(script)
    with pytest.raises(SystemExit, match=says):
        _run(forest, box(0, 0, W, H), parallel=1)
    assert len(fake.asked) == len(script)


def test_a_picture_without_an_answer_does_not_end_the_run(forest, fake, tmp_path):
    area, log = box(0, 0, W, H), []
    fake.script = [lambda h: _sse(h, _message("", "refusal"))]
    res = _run(forest, area, log, parallel=1, cache_dir=str(tmp_path), **DRAWN)
    assert [n for n, _why in res.failed] == ["Picture 1 of %d" % res.pictures] and "declined" in res.failed[0][1]
    assert res.answered == res.pictures - 1
    assert 0 < len(res.crowns) < 48 and any("Picture 1 of" in t and "no answer" in t for t in log)
    n = len(fake.asked)
    again = _run(forest, area, parallel=1, cache_dir=str(tmp_path), **DRAWN)
    assert len(again.crowns) == 48 and len(fake.asked) == n + 1        # only the missing picture was asked for


def test_a_run_gives_up_when_nothing_is_ever_answered(forest, fake):
    fake.script = [lambda h: _sse(h, _message("I would rather not."))] * 9
    with pytest.raises(RuntimeError, match="Three pictures got no answer.*I would rather not"):
        _run(forest, box(0, 0, W, H), parallel=1)
    assert len(fake.asked) in (3, 4)                         # the fourth may have left already


def test_an_answer_that_was_cut_off_is_used_but_not_kept(forest, fake, tmp_path):
    def cut(handler):
        text = json.dumps(see(fake.pictures(fake.asked[-1][1])["photo.jpg:"]), separators=(",", ":"))
        _sse(handler, _message(text[:len(text) // 2], "max_tokens"))
    fake.script, log = [cut], []
    res = _run(forest, ONE, log, cache_dir=str(tmp_path))
    assert 1 <= len(res.crowns) < 6 and any("cut off" in t for t in log) and os.listdir(tmp_path) == [co.USAGE_FILE]


def test_the_log_says_when_another_model_answered(forest, fake):
    def other(handler):
        text = json.dumps(see(fake.pictures(fake.asked[-1][1])["photo.jpg:"]))
        ev = list(_message(text))
        ev.insert(1, {"type": "content_block_start", "index": 0, "content_block": {
            "type": "fallback", "from": {"model": "claude-opus-5-6"}, "to": {"model": "claude-opus-4-8"}}})
        _sse(handler, ev)
    fake.script, log = [other], []
    assert len(_run(forest, ONE, log).crowns) == 6
    assert any("answered by claude-opus-4-8" in t for t in log)


# ── stopping ─────────────────────────────────────────────────────────────
def test_stop_keeps_what_was_answered_and_does_not_wait_for_the_rest(forest, fake):
    area, stopper = box(0, 0, W, H), co.Stopper()

    def progress(stage, done, total):
        if (stage, done) == ("ask", 1):
            fake.open.clear()                                # Claude takes its time from here on
            threading.Timer(0.3, stopper.stop).start()
    t0 = time.perf_counter()
    res = _run(forest, area, parallel=1, stopper=stopper, progress=progress)
    assert time.perf_counter() - t0 < 30 and res.stopped and res.answered == 1 < res.pictures
    first = co.plan_pictures(area, _options().scale, (W, H))[0]
    assert len(res.crowns) == len(_inside(forest[1], first.core)) > 0

    fake.open.set()
    stopper = co.Stopper()
    with pytest.raises(co.Stopped):                          # the window is closing: nothing is drawn either
        _run(forest, area, parallel=1, stopper=stopper, progress=lambda stage, n, _m: n and stopper.stop(now=True))


# ── Claude Code on the user's login ──────────────────────────────────────
@pytest.fixture
def cli(monkeypatch, tmp_path):
    """(client, set_script): ``claude`` is a Python script, run as a real process."""
    path = tmp_path / "claude_stub.py"
    real = co.subprocess.Popen
    monkeypatch.setattr(co.subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(path)] + cmd[1:], **kw))

    def script(text):
        path.write_text("import json, os, sys, time\nprompt = sys.stdin.read()\nargs = sys.argv[1:]\n" + textwrap.dedent(text),
                        encoding="utf-8")
    return ca.CliClient("claude-not-installed.exe"), script


def test_claude_code_gets_the_pictures_as_files_and_its_answer_is_used(forest, cli, tmp_path):
    client, script = cli
    note = tmp_path / "seen.json"
    script("""
        folder = args[args.index("--add-dir") + 1]
        files = {n: os.path.getsize(os.path.join(folder, n)) for n in os.listdir(folder)}
        json.dump({"args": args, "prompt": prompt, "files": files, "folder": folder,
                   "limit": os.environ.get("CLAUDE_CODE_MAX_OUTPUT_TOKENS")}, open(%r, "w"))
        print(json.dumps({"is_error": False, "result": '{"1":[[300,300],[340,300],[340,340]]}', "stop_reason": "end_turn",
                          "total_cost_usd": 0.42, "usage": {"input_tokens": 10, "cache_read_input_tokens": 5, "output_tokens": 7}}))
        """ % str(note))
    opt = _options(model="claude-sonnet-5-6", effort="low")
    a = co.ask_claude(client, "TEXT", [("example.jpg", b"1234"), ("photo.jpg", b"123456")], opt, co.Stopper())
    seen = json.load(open(note))
    assert a.cost == 0.42 and a.usage == {"input_tokens": 15, "output_tokens": 7} and len(co.parse_answer(a.text)) == 1
    assert seen["files"] == {"example.jpg": 4, "photo.jpg": 6} and not os.path.exists(seen["folder"])
    assert seen["prompt"].endswith("TEXT") and all(os.path.join(seen["folder"], n) in seen["prompt"] for n in seen["files"])
    args = seen["args"]
    assert args[args.index("--model") + 1] == "claude-sonnet-5-6" and args[args.index("--effort") + 1] == "low"
    assert args[args.index("--tools") + 1] == "Read" and "--strict-mcp-config" in args and seen["limit"]
    # an older one that reports no token counts
    script("""print(json.dumps({"is_error": False, "result": "{}"}))""")
    a = co.ask_claude(client, "TEXT", [("photo.jpg", b"1")], opt, co.Stopper())
    assert a.usage == {"input_tokens": 0, "output_tokens": 0} and a.cost == 0


def test_claude_code_problems_are_told_apart(cli):
    client, script = cli

    def ask():
        return co.ask_claude(client, "TEXT", [("photo.jpg", b"1")], _options(), co.Stopper())
    script("""print(json.dumps({"is_error": True, "result": "Failed to authenticate. Please run /login"}))""")
    with pytest.raises(SystemExit, match="not signed in"):
        ask()
    script("""print(json.dumps({"is_error": True, "result": "You've hit your session limit"}))""")
    with pytest.raises(RuntimeError, match="session limit"):
        ask()
    script("""sys.exit("unknown option --tools")""")
    with pytest.raises(RuntimeError, match="unknown option"):
        ask()


def test_stop_ends_claude_code(cli, tmp_path):
    client, script = cli
    alive = tmp_path / "alive"
    script("""
        for i in range(600):
            open(%r, "w").write(str(i)); time.sleep(0.1)
        """ % str(alive))
    stopper, t0 = co.Stopper(), time.perf_counter()

    def stop():
        while not alive.exists() and time.perf_counter() - t0 < 30:
            time.sleep(0.05)
        stopper.stop()
    threading.Thread(target=stop, daemon=True).start()
    with pytest.raises(co.Stopped):
        co.ask_claude(client, "TEXT", [("photo.jpg", b"1")], _options(), stopper)
    assert time.perf_counter() - t0 < 30
    before = alive.read_text()
    time.sleep(0.5)
    assert alive.read_text() == before, "Claude Code went on working"


# ── the refine pass ──────────────────────────────────────────────────────
def _sloppy(share=0.55, dx=14, skip=4):
    """A first pass that leaves much of each crown outside its outline, and misses every ``skip``-th tree."""
    def spoil(answer):
        out = {}
        for n, (k, p) in enumerate(answer.items()):
            if n % skip != skip - 1:
                p = np.array(p, float)
                out[k] = np.round((p - p.mean(0)) * share + p.mean(0) + (dx, 0)).astype(int).tolist()
        return out
    return spoil


def _halves(answer):
    """A first pass that cuts every crown in two."""
    out = {}
    for k, p in answer.items():
        p = np.array(p, float)
        for side in (-1, 1):
            q = p[(p[:, 0] - p[:, 0].mean()) * side > 4]
            a = np.arctan2(*(q - q.mean(0)).T)
            out[str(2 * int(k) + (side > 0))] = q[np.argsort(a)].round().astype(int).tolist()
    return out


@pytest.mark.parametrize("mode", [co.MODE_OUTLINE, co.MODE_CLICKS])
def test_the_refine_pass_draws_crowns_again_and_adds_the_missed_ones(forest, fake, mode):
    area, want, log, steps = box(165, 5, 965, 805), None, [], []
    want = _inside(forest[1], area)
    fake.spoil["first"] = _sloppy() if mode == co.MODE_OUTLINE else _sloppy(1.0, 0)
    before = _run(forest, area, mode=mode)
    asked = len(fake.asked)
    res = _run(forest, area, log, mode=mode, refine=True, note="Figs.", progress=lambda *a: steps.append(a))
    n, s = len(before.crowns), _score(res, want)
    assert n < 22 and (mode == co.MODE_CLICKS or _score(before, want)["iou"] < 0.35)
    assert len(res.crowns) == 25 and s["found"] == 25 and s["iou"] > 0.9, s
    assert (res.redrawn, res.missed, res.names, res.same) == (n, 25 - n, [""] * 25, []) and not res.failed
    # numbered anew, and no two of them overlap
    xy, shapes = np.array([c.mean(0) for c in res.crowns]), [co.polygon(c) for c in res.crowns]
    assert (np.diff(xy[:5, 0]) > 0).all() and xy[:5, 1].max() < xy[5:, 1].min()
    assert sum(g.area for g in shapes) == pytest.approx(unary_union(shapes).area, rel=0.005)
    kinds = [fake.kind(b) for _h, b in fake.asked[asked:]]
    assert kinds == sorted(kinds, key=("first", "close", "search").index) or kinds.index("search") > kinds.index("close")
    assert list(dict.fromkeys(st for st, _d, _t in steps))[:2] == ["ask", "draw" if mode == co.MODE_CLICKS else "close"]
    assert ("close", n, n) in steps and ("close", 25 - n, 25 - n) in steps and any(st == "search" for st, _d, _t in steps)
    assert any("%d crowns again, each from close by" % n in t for t in log)
    assert res.cost == pytest.approx(len(kinds) * (6000 * 4 + 20000 * 20) / 1e6)


def test_what_is_sent_in_the_refine_pass(forest, fake):
    img, trees = forest
    area = box(165, 5, 965, 805)
    fake.spoil["first"] = _sloppy(0.8, 0)
    res = _run(forest, area, refine=True, note=" Many\nfigs. ", scene="gallery forest", effort="low", **DRAWN)
    close, search = fake.asked_for("close"), fake.asked_for("search")
    assert sorted(len(fake.pictures(b)) for b in close[:3]) == [4, 8, 8] and res.redrawn == 20 and res.missed == 5
    for b in close + search:
        text = fake.text(b)
        assert "gallery forest seen straight from above" in text
        assert "From the person who knows this forest: Many figs." in text
        assert "A tree without leaves is a net of" in text and b["output_config"] == {"effort": "low"}
    pics = [p for b in close for p in fake.pictures(b).values()]
    assert {p.shape for p in pics} == {(co.CLOSE_PX, co.CLOSE_PX, 3)}
    for p in pics[:8]:                                       # the outline it has is not shown: Claude would keep to it
        q = p[60:-60, 60:-60].astype(int)
        assert not ((q[..., 0] < 90) & (q[..., 1] > 170) & (q[..., 2] > 170)).any()
        # the crown takes about half of the picture's width, or a little more: its outline was a little small
        tree = Polygon(see_cross(p))
        assert 0.45 < co.width_of(tree) / co.CLOSE_PX < 0.75 and tree.centroid.distance(Point(420, 420)) < 90
    for b in search:
        p = fake.pictures(b)["photo.jpg:"].astype(int)
        h, w = p.shape[:2]
        text = fake.text(b)
        assert "%d x %d px" % (w, h) in text and "cyan lines are the crowns" in text and "palms, low shaded plants" in text
        assert "5.3 cm per pixel" in text        # like the first pictures: the image itself has only 10 cm pixels
        assert ((p[..., 0] < 110) & (p[..., 1] > 170) & (p[..., 2] > 170)).mean() > 0.001


def test_an_outline_is_kept_when_the_close_up_brings_nothing_better(forest, fake):
    fake.spoil["first"] = _sloppy(0.8, 0, skip=99)
    before = _run(forest, ONE, **DRAWN)
    dot, far = [[420, 420], [424, 420], [424, 424]], [[10, 10], [150, 10], [150, 120], [10, 120]]
    fake.spoil["close"] = lambda a: {"1": dot, "2": far, "crown_3.jpg": a["3"], "4": [[1, 2]], "9": a["1"]}
    res = _run(forest, ONE, refine=True, **DRAWN)
    old, new = ([co.polygon(c) for c in r.crowns] for r in (before, res))
    same = [any(co._iou(g, h) > 0.97 for h in old) for g in new[:6]]
    assert len(new) >= 6 and same.count(True) == 5 and res.redrawn == 1
    assert _score(res, _inside(forest[1], ONE))["found"] == 6


def test_a_crown_that_fills_its_close_up_is_looked_at_from_further_away(forest, fake):
    """The first pass outlined one lobe: around it the close-up shows nothing but leaves of the same tree."""
    fake.spoil["first"] = _sloppy(0.3, 10, skip=99)
    log, want = [], _inside(forest[1], ONE)
    res = _run(forest, ONE, log, refine=True, **DRAWN)
    s = _score(res, want)
    assert len(res.crowns) == 6 and s["found"] == 6 and s["iou"] > 0.9, (s, log)
    assert any(t.startswith("Wider close-ups 1-6 of 6: 6 crowns drawn") for t in log)
    # at the edge of the image there is nothing further away to see
    fake.asked.clear()
    img = forest[0][:, 60:]                                  # cuts through the first column of trees
    fake.spoil.clear()
    res = co.run(ca.ArrayReader(img), box(0, 0, 160, 480), _options(refine=True, **DRAWN), ca.make_client("k"),
                 log=log.append)
    assert len(res.crowns) == 3 and len(fake.asked_for("close")) == 1


def test_one_tree_outlined_twice_becomes_one(forest, fake):
    """The first pass cut a crown in two; from close by both halves turn out to be the whole tree."""
    fake.spoil["first"] = _halves
    assert len(_run(forest, ONE, **DRAWN).crowns) == 12
    res = _run(forest, ONE, refine=True, **DRAWN)
    assert len(res.crowns) == 6 and _score(res, _inside(forest[1], ONE))["iou"] > 0.9 and res.missed == 0


def test_what_ends_the_refine_pass_does_not_cost_the_first_one(forest, fake, tmp_path):
    fake.spoil["first"] = _sloppy(0.8, 0)
    kw = {"refine": True, "parallel": 1, "cache_dir": str(tmp_path), **DRAWN}
    fake.script, log = [None, _refuse(400, "x"), _refuse(400, "Your credit balance is too low")], []
    res = _run(forest, ONE, log, **kw)
    assert len(res.crowns) == 5 and "credit balance is too low" in res.problem and res.redrawn == res.missed == 0
    assert len(fake.asked) == 3 and any("The refine pass ends here" in t for t in log)
    # a question without an answer is one crown less looked at, not the end
    fake.script = [lambda h: _sse(h, _message("", "refusal"))]
    res = _run(forest, ONE, **kw)
    assert [n for n, _w in res.failed] == ["Close-ups 1-5 of 5"] and res.missed == 1 and not res.problem
    res = _run(forest, ONE, **kw)
    assert (res.redrawn, res.missed, res.failed, len(res.crowns)) == (5, 1, [], 6)
    # stopped in the middle of it: the crowns so far are there
    stopper = co.Stopper()
    res = _run(forest, ONE, stopper=stopper, progress=lambda st, d, t: st == "close" and stopper.stop(),
               **{**kw, "cache_dir": ""})
    assert res.stopped and len(res.crowns) == 5


def test_only_the_crowns_made_here_are_refined(forest, fake):
    """The refine pass alone: crowns made here get new outlines under their names, those of the user are left alone and
    not crossed -- and so are those made here that the user has corrected since."""
    trees, reads = _inside(forest[1], ONE), []

    def small(g, f=0.8):
        return Polygon((np.array(g.exterior.coords) - g.centroid.coords[0]) * f + g.centroid.coords[0])
    x = trees[0].centroid.x
    halves = [trees[0].intersection(box(*b)) for b in ((0, 0, x - 3, H), (x + 3, 0, W, H))]

    def read(g):
        reads.append(1)
        return g, False
    known = [co.Known(halves[0], by_hand=False, name="c1", made_areas=(halves[0].area,)),
             co.Known(halves[1], by_hand=False, name="c2"),                               # its area was not written down
             co.Known(small(trees[1]).simplify(5), by_hand=False, name="c3", made_areas=(small(trees[1]).area, 9.0),
                      read=lambda: read(small(trees[1]))),
             co.Known(small(trees[2]), by_hand=False, name="corrected", made_areas=(trees[2].area, 9.0)),
             co.Known(small(trees[3], 0.9), name="mine"),
             co.Known(small(forest[1][-1]), by_hand=False, name="outside", made_areas=(1.0,))]
    log = []
    res = _run(forest, ONE, log, known=known, only_refine=True, **DRAWN)
    assert not fake.asked_for("first") and res.pictures == 0 and reads == [1]
    got = {name: co.polygon(c) for name, c in zip(res.names, res.crowns) if name}
    assert len(got) == 2 and "c3" in got and len(res.same) == 1 and {*got, *res.same} == {"c1", "c2", "c3"}
    assert co._iou(got["c3"], trees[1]) > 0.9 and co._iou(next(g for n, g in got.items() if n != "c3"), trees[0]) > 0.9
    new = [co.polygon(c) for name, c in zip(res.names, res.crowns) if not name]
    assert co.compare(new, trees[4:])["found"] == len(new) == res.missed == 2               # the two nobody had outlined
    with pytest.raises(ValueError, match="no crowns made here"):
        _run(forest, ONE, known=known[3:], only_refine=True)


def test_smart_canopy_lays_a_drawn_outline_on_the_leaves(forest):
    img, trees = forest
    reader, look = ca.ArrayReader(img), (np.zeros(3), np.full(3, 255.0))
    for t in (trees[9], trees[0]):
        rough = Polygon(np.array(t.simplify(6).exterior.coords) + (3, -3))
        assert co._iou(co.snap_to_edge(reader, rough, look), t) > co._iou(rough, t) + 0.02
    # what it makes of an outline that is on no tree at all is not trusted
    ground = box(trees[0].bounds[2] - 5, trees[0].bounds[3] - 5, trees[0].bounds[2] + 25, trees[0].bounds[3] + 25)
    assert co._iou(co.snap_to_edge(reader, ground, look), ground) >= 0.7
    # nor at the edge of the image, nor for a speck
    for g in (box(0, 0, 40, 40), Point(100, 100).buffer(1.5)):
        assert co.snap_to_edge(reader, g, look).area > 0


# ── the parts ────────────────────────────────────────────────────────────
def test_neighbours_that_touch_are_cut_apart():
    rng = np.random.default_rng(2)
    img = np.full((400, 600, 3), (30, 28, 24), np.uint8)
    for (x, y, r), colour in zip(((200, 200, 95), (375, 200, 90)), ((60, 130, 50), (150, 160, 60))):
        cv2.circle(img, (x, y), r, colour, -1)
    img = np.clip(img + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    trees = []
    for x, y, r in ((200, 200, 95), (375, 200, 90)):
        a = np.linspace(0, 2 * np.pi, 15)[:-1]
        p = np.vstack([(x + f * r * np.cos(a), y + f * r * np.sin(a)) for f in (0.8, 0.4)]).reshape(2, 2, -1)
        p = np.vstack([np.column_stack(q) for q in p])
        trees.append(co.Tree(p, 0, Polygon(p[:14])))
    found = co.trace_clicks(ca.ArrayReader(img), trees, (np.zeros(3), np.full(3, 255.0)), _options(scale=1.447))
    a, b = (co.polygon(found[i]) for i in (0, 1))
    assert co.compare([a, b], [Point(200, 200).buffer(95), Point(375, 200).buffer(90)])["found"] == 2
    assert a.intersection(b).area < 0.01 * a.area
    again = co.trace_clicks(ca.ArrayReader(img), trees, (np.zeros(3), np.full(3, 255.0)), _options(scale=1.447))
    assert all(np.array_equal(found[i], again[i]) for i in (0, 1))


def test_what_neighbours_leave_of_a_tree_is_no_crown(forest):
    """Clicks on a tree that others have taken: Smart Canopy finds a sliver between them."""
    img, trees = forest
    x, y = trees[9].centroid.coords[0]
    clicks = np.array([(x + r * np.cos(a), y + r * np.sin(a)) for r in (35, 18) for a in np.linspace(0, 6, 9)])
    look = np.zeros(3), np.full(3, 255.0)
    tree, taken = co.Tree(clicks, 0, trees[9]), [box(x - 80, y - 80, x + 27, y + 80)]
    assert set(co.trace_clicks(ca.ArrayReader(img), [tree], look, _options())) == {0}
    assert co.trace_clicks(ca.ArrayReader(img), [tree], look, _options(), taken) == {}


def test_outlines_drawn_by_claude_do_not_overlap():
    def tree(g):
        return co.Tree(np.array(g.exterior.coords), 0, g)
    big, small, theirs = Point(100, 100).buffer(60), Point(150, 100).buffer(30), box(20, 20, 70, 180)
    hidden = Point(150, 105).buffer(28)
    out = {i: co.polygon(p) for i, p in co.tidy_outlines([tree(big), tree(small), tree(hidden)], [theirs]).items()}
    assert set(out) == {0, 2}                                # almost all of the second one is under the third
    assert out[0].intersection(out[2]).area < 1 and out[0].intersection(theirs).area < 1
    assert out[2].equals_exact(hidden, 1e-6)


def test_the_sizes_claude_is_told():
    assert co.size_text([], ()) == ""
    assert "150 to 240 px" in co.size_text([10] * 19, (150, 244))      # too few drawn by hand to measure
    t = co.size_text([100] * 5 + [150] * 10 + [200] * 4 + [500], (1, 2))
    assert "Half of the crowns" in t and "100 to 200 px" not in t and "up to about" in t


def test_palms_are_known_by_name():
    for t in ("Oenocarpus mapora", "palm_12", "Palmeira 3", "palma", "ATTALEA butyracea", "Euterpe"):
        assert co.is_palm(t), t
    for t in ("palmatum", "Napalm", "Jacaranda copaia", "", None, "Ceiba pentandra", "Trattinnickia"):
        assert not co.is_palm(t), t


#: real runs of 24 December 2026, five pictures at a time: model, effort, the part of the area in each picture (its own
#: px), dollars, seconds
REAL = [("claude-opus-5-6", "", [(853, 1160)], 0.1181, 43), ("claude-opus-5-6", "", [(952, 1365)], 0.1640, 61),
        ("claude-opus-5-6", "high", [(865, 1077)], 0.6226, 258), ("claude-sonnet-5-6", "medium", [(560, 630)], 0.0335, 22),
        ("claude-sonnet-5-6", "medium", [(1300, 1000), (1000, 750), (1260, 790), (1210, 900), (1305, 657), (1125, 795)],
         0.2711, 57)]


def test_the_estimate_covers_what_real_runs_took():
    for model, effort, sizes, dollars, seconds in REAL:
        pics = [co.Picture(i, box(0, 0, w, h), (), (), (w + 520, h + 520)) for i, (w, h) in enumerate(sizes)]
        look = co.estimate(co.Plan(pics, (), b"example"), _options(scale=1.0, model=model, effort=effort, parallel=5))
        assert look.dollars[0] < dollars < look.dollars[1], (model, look)
        assert look.minutes[0] < seconds / 60 < look.minutes[1], (model, look)
        assert look.pictures == len(sizes) and look.dollars[1] < (6.5 if effort == "high" else 2.6) * look.dollars[0]


def test_what_an_estimate_depends_on():
    def look(**kw):
        past, cli, crowns, n = (kw.pop(k, v) for k, v in (("past", ()), ("cli", False), ("crowns", None), ("n", 1)))
        opt = _options(**{"scale": 1.0, "effort": "low", **kw})
        return co.estimate(co.Plan(plan.pictures * n, ()), opt, past, cli, crowns)
    plan = co.Plan(co.plan_pictures(box(0, 0, 1482, 1482), 1.0, (5000, 5000), 0), ())
    assert len(plan.pictures) == 1
    opus, sonnet = look(), look(model="claude-sonnet-5-6")
    assert sonnet.dollars[1] < 0.55 * opus.dollars[1]                      # half the price per token
    assert look(effort="high").dollars[0] > 2.5 * opus.dollars[0] and look(effort="high").basis == "guess" != opus.basis
    assert look(effort="medium").dollars == look(effort="").dollars       # what the models do by themselves
    assert look(model="claude-next").dollars is None and co.cost_of("claude-next", {}) == 0
    four = look(n=4, parallel=2)
    assert 3 * opus.dollars[0] < four.dollars[0] < four.dollars[1] < 4 * opus.dollars[1]
    assert opus.minutes[1] < four.minutes[1] < 4 * opus.minutes[1] and look(n=4, parallel=4).minutes[1] < four.minutes[1]
    assert look(cli=True).minutes[0] > opus.minutes[0]                     # Claude Code has to start first
    # the refine pass: mostly close-ups, and more than the first pass itself
    fine = look(refine=True)
    assert fine.dollars[0] > 2 * opus.dollars[0] and fine.refine[0] == pytest.approx(fine.dollars[0] - opus.dollars[0])
    assert 40 < fine.close_ups[0] < fine.close_ups[1] < 250 and fine.searched >= 1 and fine.pictures == 1
    only = look(only_refine=True, crowns=100)
    assert only.pictures == 0 and 100 < only.close_ups[0] < only.close_ups[1] <= 200 and only.dollars == only.refine
    assert look(only_refine=True, crowns=200).dollars[0] > 1.5 * only.dollars[0]
    # three answers of this project count more than the tests; other models, efforts and kinds don't
    size = co._mpx(plan.pictures[0].core, 1.0)
    mine = {"kind": co.MODE_CLICKS, "model": co.MODEL, "effort": "low", "via": "api", "size": size, "out": 50000, "s": 600,
            "trees": 30}
    others = [{**mine, "model": "claude-sonnet-5-6"}, {**mine, "effort": "high"}, {**mine, "kind": co.KIND_CLOSE}] * 3
    assert look(past=others + [mine] * 2).dollars == opus.dollars
    own = look(past=others + [mine] * 3)
    assert own.basis == "own" and own.dollars[0] < (50000 * 20 + 4000 * 4) / 1e6 < own.dollars[1] < 1.3 * own.dollars[0]
    assert own.minutes[0] < 10 < own.minutes[1] < 13
    assert look(past=[mine] * 3, refine=True).close_ups[0] < fine.close_ups[0]       # few trees in this forest


def test_the_close_ups_of_an_estimate_follow_the_widths_of_the_crowns():
    def shown(mpx, scale=1.0, crowns=None, **kw):
        side = 1000 * scale * mpx ** 0.5
        plan = co.Plan(co.plan_pictures(box(0, 0, side, side), scale, (90000, 90000), 0), ())
        return co.estimate(plan, _options(scale=scale, refine=crowns is None, only_refine=crowns is not None, **kw),
                           crowns=crowns).close_ups
    # two halves of a plot at "1 to 31 m" (8.1 cm per pixel): million picture px, crowns before, close-ups really asked
    for mpx, before, asked in ((3.52, 134, 245), (3.62, 112, 223)):
        for lo, hi in (shown(mpx, typical=(12.3, 381.7)), shown(mpx, crowns=before)):
            assert lo < asked < hi < 1.7 * lo
    # the same forest in finer pictures ("8 to 13 m", 5.3 cm): about as many crowns, though 2.3 times the pixels
    lo, hi = shown(8.18, typical=(150.1, 243.9))
    assert 200 < lo < 245 < hi < 370 and shown(8.18) == pytest.approx((lo, hi), rel=0.05)      # as it is when not told
    assert shown(8.18, scale=3.0) == shown(8.18)
    for lo, hi in ((197, 197), (0, 394)):                                                      # no division by zero
        assert 20 < shown(1.0, typical=(lo, hi))[0] < 60


def test_what_questions_took_is_written_down(forest, fake, tmp_path):
    kept = str(tmp_path / "kept")
    assert co.past_usage(kept) == []
    _run(forest, ONE, cache_dir=kept, refine=True, effort="low", **DRAWN)
    lines = co.past_usage(kept)
    assert [d["kind"] for d in lines] == [co.MODE_OUTLINE, co.KIND_CLOSE, co.KIND_SEARCH]
    first, close, _search = lines
    assert (first["model"], first["effort"], first["via"], first["trees"]) == (co.MODEL, "low", "api", 6)
    assert (first["in"], first["out"], first["usd"]) == (6000, 20000, pytest.approx(0.424)) and close["size"] == 6
    _run(forest, ONE, cache_dir=kept, refine=True, effort="low", **DRAWN)
    assert len(co.past_usage(kept)) == 3                                                   # kept answers took nothing
    with open(os.path.join(kept, co.USAGE_FILE), "a") as fh:
        fh.write('{"kind": "cl')                                                           # the computer went down here
    assert len(co.past_usage(kept)) == 3


def test_compare_matches_one_to_one():
    a, b = box(0, 0, 10, 10), box(20, 0, 30, 10)
    s = co.compare([box(0, 0, 10, 9), box(0, 0, 10, 8), box(20, 0, 30, 4)], [a, b])
    assert s == {"n": 2, "found": 1, "iou": pytest.approx((0.9 + 0.4) / 2)}
    assert co.compare([], [a]) == {"n": 1, "found": 0, "iou": 0.0} and co.compare([a], []) is None


# ── the window ───────────────────────────────────────────────────────────
def _pump(qapp, until, sec=60.0):
    t = time.time()
    while time.time() - t < sec:
        qapp.processEvents()
        if until():
            return True
        time.sleep(0.01)
    return until()


def _geotiff(path, arr):
    import tifffile
    gk = [1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 32617]
    tifffile.imwrite(path, arr, photometric="rgb", tile=(256, 256),
                     extratags=[(33922, "d", 6, (0, 0, 0, 626000.0, 1012000.0, 0), True),
                                (33550, "d", 3, (CM, CM, 0), True), (34735, "H", len(gk), tuple(gk), True)])


EDITS = {"crop_rect": {"x": 100, "y": 60, "width": 1100, "height": 860}, "crop_rect_ref_size": {"w": W, "h": H}, "rotate": 90}


@pytest.fixture(params=["as it is", "cropped and turned"])
def project(request, tmp_path, qapp, forest, fake, monkeypatch):
    """(tab, window, path, edits): a real project showing the forest, with the user's 16 crowns of its last two
    rows and a plot named "here" over six trees; the window is connected to FakeClaude."""
    yield from _project(tmp_path, qapp, forest, fake, monkeypatch, {} if request.param == "as it is" else EDITS)


@pytest.fixture
def plain_project(tmp_path, qapp, forest, fake, monkeypatch):
    yield from _project(tmp_path, qapp, forest, fake, monkeypatch, {})


def _project(tmp_path, qapp, forest, fake, monkeypatch, ax):
    from PyQt5 import QtCore, QtWidgets
    from .. import crown_outliner_dialog as COD
    from .. import view_alignment as VA
    from ..project_tab import ProjectTab
    store = ("CanoPie_tests", "crown_outliner")
    from .. import crown_annotator_dialog as CAD
    monkeypatch.setattr(CAD, "SETTINGS_ID", store)
    monkeypatch.setattr(COD, "SETTINGS_ID", store)      # never the user's settings or key
    QtCore.QSettings(*store).clear()
    monkeypatch.setattr(ca, "find_claude_cli", lambda: None)                          # nor their Claude login
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    img, trees = forest
    d = tmp_path / "proj"
    d.mkdir()
    fp = str(tmp_path / "ortho.tif").replace("\\", "/")
    _geotiff(fp, img)
    if ax:
        json.dump(ax, open(d / "ortho.ax", "w", encoding="utf-8"))

    def record(g, name):
        ring = np.array(g.exterior.coords[:-1])
        return {"points": VA.raw_to_record_pts(ring, ax, W, H).tolist(), "coord_space": "image",
                "image_ref_size": {"w": W, "h": H}, "name": name, "root": "1", "type": "polygon"}
    polys = {"tree%d" % i: {fp: record(trees[i], "tree%d" % i)} for i in range(32, 48)}
    polys["here"] = {fp: record(ONE, "here")}
    json.dump({"project_name": "p", "mode": "rgb_only", "root_offset": 0, "current_root_index": 0,
               "root_coordinates": {}, "rgb_folder_path": str(tmp_path), "batch_size": 1,
               "multispectral_root_names": ["R1"], "multispectral_image_data_groups": {"R1": [fp]},
               "all_polygons": polys}, open(d / "project.json", "w", encoding="utf-8"))
    tabs = QtWidgets.QTabWidget()
    pt = ProjectTab("p", tabs)
    tabs.addTab(pt, "p")
    tabs.resize(900, 700)
    tabs.show()
    pt.load_project(str(d))
    assert _pump(qapp, lambda: len(pt.viewer_widgets) == 1 and getattr(pt.viewer_widgets[0]["viewer"], "_image", None)
                 is not None and len(pt.viewer_widgets[0]["viewer"].polygons) == 17, 20)
    dlg = pt.show_crown_outliner()
    dlg.backend_combo.setCurrentIndex(dlg.backend_combo.findData("api"))
    dlg.key_edit.setText("test-key")
    try:
        yield pt, dlg, fp, ax
    finally:
        if dlg.worker is not None:
            dlg.worker.stopper.stop(now=True)
            fake.open.set()
            _pump(qapp, lambda: dlg.worker is None)
        dlg.close()
        QtCore.QSettings(*store).clear()
        _settle(qapp, pt)
        tabs.close()
        pt.deleteLater()
        tabs.deleteLater()


def _settle(qapp, pt):
    """Until the crowns are written and drawn."""
    _pump(qapp, lambda: not getattr(pt, "_bulk_threads", None) and not getattr(pt, "_chunk_draw_timers", None))
    fut = getattr(pt, "_overview_future", None)
    if fut is not None:
        fut.result(timeout=30)


def _choose(dlg, area, polygon=""):
    dlg.area_combo.setCurrentIndex(dlg.area_combo.findData(area))
    if polygon:
        dlg.polygon_combo.setCurrentText(polygon)


def _refine(dlg, which):
    dlg.refine_combo.setCurrentIndex(dlg.refine_combo.findData(which))


def _go(qapp, dlg):
    dlg._start()
    assert _pump(qapp, lambda: dlg.worker is None), dlg.log.toPlainText()
    _settle(qapp, dlg.pt)


def _crowns(pt, fp, ax, prefix="claude"):
    """{name: polygon in raw px} of the crowns made by the window."""
    from .. import view_alignment as VA
    out = {}
    for g, k in pt._poly_index_lookup(fp):
        if g.startswith(prefix):
            rec = pt.all_polygons[g][k]
            assert rec["image_ref_size"] == {"w": W, "h": H} and rec["name"] == g
            out[g] = co.polygon(VA.record_to_raw_pts(rec["points"], ax, W, H))
    return out


def test_the_crowns_of_a_plot_become_polygons_and_one_undo_removes_them(project, forest, fake, qapp, monkeypatch):
    from PyQt5 import QtWidgets
    from .. import crown_outliner_dialog as COD
    pt, dlg, fp, ax = project
    asked = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        staticmethod(lambda *a, **k: asked.append(a[2]) or QtWidgets.QMessageBox.Yes))
    assert dlg.from_spin.suffix() == " m" and dlg.polygon_combo.itemText(0) == "here"        # the biggest first
    _choose(dlg, COD.AREA_POLYGON, "here")
    assert "1 picture" in dlg.summary.text() and "0.15 ha at 5.3 cm per pixel" in dlg.summary.text()
    _go(qapp, dlg)
    assert len(asked) == 1 and asked[0].startswith("1 picture will be sent to Anthropic's servers (model claude-opus-5-6), "
                                                   "from ortho.tif. An example picture")
    made, want = _crowns(pt, fp, ax), _inside(forest[1], ONE)
    assert sorted(made) == ["claude_%03d" % i for i in range(1, 7)], dlg.log.toPlainText()
    s = co.compare(list(made.values()), want)
    assert s["found"] == 6 and s["iou"] > 0.85
    rec = pt.all_polygons["claude_001"][next(iter(pt.all_polygons["claude_001"]))]
    assert rec["properties"] == {"outlined_by": "claude-opus-5-6 + Smart Canopy"}
    # drawn where the trees are on the screen: bright leaves inside, not the dark ground
    v = pt.viewer_widgets[0]["viewer"]
    items = [it for it in v.get_all_polygons() if str(getattr(it, "name", "")).startswith("claude")]
    assert len(items) == 6
    shown = v._image.pixmap().toImage().convertToFormat(4)
    a = np.frombuffer(shown.bits().asstring(shown.byteCount()), np.uint8).reshape(shown.height(), -1, 4)[..., :3].mean(-1)
    for it in items:
        q = v._image.mapFromScene(it.mapToScene(it.polygon))
        mask = np.zeros(a.shape, np.uint8)
        cv2.fillPoly(mask, [np.array([[p.x(), p.y()] for p in q]).round().astype(np.int32)], 1)
        ring = cv2.dilate(mask, np.ones((9, 9), np.uint8)) - cv2.dilate(mask, np.ones((5, 5), np.uint8))
        assert a[mask > 0].mean() > 2 * a[ring > 0].mean(), it.name
    pt.undo_stack.undo()
    _settle(qapp, pt)
    assert not _crowns(pt, fp, ax) and "tree40" in pt.all_polygons
    pt.undo_stack.redo()
    _settle(qapp, pt)
    # a second run finds all six there, asks nothing it has asked before, and adds nothing
    n = len(fake.asked)
    _go(qapp, dlg)
    assert len(_crowns(pt, fp, ax)) == 6 and len(fake.asked) == n
    assert "6 trees are outlined already" in dlg.log.toPlainText()


def test_the_area_on_the_screen(project, forest, qapp):
    from PyQt5 import QtCore, QtGui
    from .. import crown_outliner_dialog as COD
    from .. import view_alignment as VA
    pt, dlg, fp, ax = project
    v = pt.viewer_widgets[0]["viewer"]
    x0, y0, x1, y1 = ONE.bounds
    r, (pw, ph) = VA.raw_to_record_pts([(x0, y0), (x1, y1)], ax, W, H), (v._image.pixmap().width(), v._image.pixmap().height())
    (a, b), (c, d) = r * (pw / W, ph / H)
    rect = QtCore.QRectF(QtCore.QPointF(min(a, c), min(b, d)), QtCore.QPointF(max(a, c), max(b, d)))
    v.fitInView(v._image.mapRectToScene(rect.adjusted(-50, -50, 50, 50)), QtCore.Qt.KeepAspectRatio)
    qapp.processEvents()
    _choose(dlg, COD.AREA_VIEW)
    seen = co.polygon(dlg._job().ring)
    assert seen.contains(ONE) and seen.area < 5 * ONE.area
    # its corners are the corners of what the viewer shows of the image
    pts = VA.raw_to_record_pts(np.array(seen.exterior.coords[:-1]), ax, W, H) * (pw / W, ph / H)
    got = QtGui.QPolygon([v.mapFromScene(v._image.mapToScene(QtCore.QPointF(*q))) for q in pts]).boundingRect()
    want = v.viewport().rect() & v.mapFromScene(v._image.sceneBoundingRect()).boundingRect()
    assert max(abs(g - w) for g, w in zip(got.getCoords(), want.getCoords())) <= 2, (got, want)
    _choose(dlg, COD.AREA_IMAGE)
    whole = co.polygon(dlg._job().ring)
    assert whole.area == pytest.approx(1100 * 860 if ax else W * H, rel=0.01)


def test_nothing_leaves_the_computer_without_a_yes(plain_project, fake, qapp, monkeypatch):
    from PyQt5 import QtGui, QtWidgets
    from .. import crown_outliner_dialog as COD
    pt, dlg, fp, ax = plain_project
    _choose(dlg, COD.AREA_POLYGON, "here")
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", staticmethod(lambda *a, **k: QtWidgets.QMessageBox.No))
    dlg._start()
    assert dlg.worker is None and dlg.start_btn.isEnabled()
    dlg._preview()
    assert _pump(qapp, lambda: dlg.worker is None)
    tabs = [dlg.preview.tabs.tabText(i) for i in range(dlg.preview.tabs.count())]
    assert tabs[0] == "Picture 1 of 1" and re.match(r"Example \([6-9] of your crowns\)", tabs[1]) and len(tabs) == 3
    # both pictures are really there (conda's Qt reads no JPEG): the area's magenta line, the example's cyan outlines
    for i, colour in ((0, co.MAGENTA), (1, co.CYAN)):
        im = dlg.preview.tabs.widget(i)._full.toImage().convertToFormat(QtGui.QImage.Format_RGB888)
        px = np.frombuffer(im.bits().asstring(im.sizeInBytes()), np.uint8).reshape(im.height(), -1)[:, :3 * im.width()]
        assert (np.abs(px.reshape(im.height(), im.width(), 3).astype(int) - colour).max(-1) < 60).sum() > 500
    dlg.preview.close()
    assert not fake.asked and not _crowns(pt, fp, ax)


def test_the_refine_pass_from_the_window(plain_project, forest, fake, qapp, monkeypatch):
    from PyQt5 import QtWidgets
    from .. import crown_outliner_dialog as COD
    pt, dlg, fp, ax = plain_project
    asked = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        staticmethod(lambda *a, **k: asked.append(a[2]) or QtWidgets.QMessageBox.Yes))
    fake.spoil["first"] = _sloppy(0.8, 0)
    _choose(dlg, COD.AREA_POLYGON, "here")
    once = dlg._outlook(dlg._job())
    _refine(dlg, COD.REFINE_YES)
    twice = dlg._outlook(dlg._job())
    assert twice.dollars[0] > 1.5 * once.dollars[0] and "most of it for the refine pass" in dlg.summary.text()
    assert re.search(r"1 picture, about \d+–\d+ close-ups and \d pictures? to search", dlg.summary.text())
    dlg._preview()
    assert _pump(qapp, lambda: dlg.worker is None)
    assert dlg.preview.tabs.tabText(dlg.preview.tabs.count() - 1) == "What it is told in the refine pass"
    dlg.preview.close()
    _go(qapp, dlg)
    assert "close-ups" in asked[0] and not fake.asked[0][1]["messages"][0]["content"][-1]["text"].startswith("Find")
    made = _crowns(pt, fp, ax)
    s = co.compare(list(made.values()), _inside(forest[1], ONE))
    assert len(made) == s["found"] == 6 and s["iou"] > 0.9
    rec = next(iter(pt.all_polygons["claude_001"].values()))
    assert rec["properties"] == {"outlined_by": "claude-opus-5-6 + Smart Canopy, refined"}
    assert "5 drawn again from close by, 1 missed tree added" in dlg.log.toPlainText()
    assert "Close-up 1 of 1: 1 crown drawn" in dlg.log.toPlainText()
    pt.undo_stack.undo()
    _settle(qapp, pt)
    assert not _crowns(pt, fp, ax)


def test_crowns_made_before_are_refined_and_corrected_ones_left_alone(plain_project, forest, fake, qapp, monkeypatch):
    """The crowns keep their names and properties and get new outlines; one that the user has corrected stays, also after
    the undo of a refine pass, which brings back outlines that this tool made."""
    from PyQt5 import QtWidgets
    from .. import crown_outliner_dialog as COD
    pt, dlg, fp, ax = plain_project
    asked = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        staticmethod(lambda *a, **k: asked.append(a[2]) or QtWidgets.QMessageBox.Yes))
    dlg.mode_combo.setCurrentIndex(dlg.mode_combo.findData(co.MODE_OUTLINE))
    _choose(dlg, COD.AREA_POLYGON, "here")
    _refine(dlg, COD.REFINE_ONLY)
    assert "No crowns made here" in dlg.summary.text()
    _refine(dlg, COD.REFINE_NO)
    fake.spoil["first"] = _sloppy(0.8, 0, skip=6)
    _go(qapp, dlg)
    first = _crowns(pt, fp, ax)
    assert len(first) == 5
    # the user corrects one and says what another is
    rec = {**next(iter(pt.all_polygons["claude_002"].values()))}
    rec["points"] = [(x + 5 * (x > np.mean([q[0] for q in rec["points"]])), y) for x, y in rec["points"]]
    pt.all_polygons["claude_002"] = {fp: rec}
    pt.all_polygons["claude_003"] = {fp: {**next(iter(pt.all_polygons["claude_003"].values())),
                                          "properties": {"species": "Ficus", "outlined_by": "x"}}}
    pt._poly_norm_index_invalid = True
    theirs = _crowns(pt, fp, ax)["claude_002"]
    _refine(dlg, COD.REFINE_ONLY)
    assert re.match(r"<b>about \d+(–\d+)? close-ups and ", dlg.summary.text())
    asked.clear()
    _go(qapp, dlg)
    n = len(fake.asked)
    assert "except those you have corrected since" in asked[0] and "could be recognised" not in asked[0]
    made, want = _crowns(pt, fp, ax), _inside(forest[1], ONE)
    assert sorted(made) == ["claude_00%d" % i for i in range(1, 7)] and made["claude_002"].equals(theirs)
    for name, g in first.items():
        now = max(co._iou(made[name], t) for t in want)
        assert name == "claude_002" or now > 0.93 > 0.75 > max(co._iou(g, t) for t in want), (name, now)
    assert next(iter(pt.all_polygons["claude_003"].values()))["properties"] == \
        {"species": "Ficus", "outlined_by": "claude-opus-5-6, refined"}
    assert "4 crowns have a new outline, added claude_006. Undo takes it back" in dlg.log.toPlainText()
    pt.undo_stack.undo()
    _settle(qapp, pt)
    back = _crowns(pt, fp, ax)
    assert sorted(back) == sorted(first) and co._iou(back["claude_001"], first["claude_001"]) > 0.99
    _go(qapp, dlg)
    assert len(fake.asked) == n and _crowns(pt, fp, ax)["claude_001"].equals(made["claude_001"])


def test_two_halves_of_a_tree_made_before_become_one_crown(plain_project, forest, fake, qapp, monkeypatch):
    from PyQt5 import QtWidgets
    from .. import crown_outliner_dialog as COD
    pt, dlg, fp, ax = plain_project
    dlg.mode_combo.setCurrentIndex(dlg.mode_combo.findData(co.MODE_OUTLINE))
    _choose(dlg, COD.AREA_POLYGON, "here")
    fake.spoil["first"] = _halves
    _go(qapp, dlg)
    assert len(_crowns(pt, fp, ax)) == 12
    dlg._made = {name: [] for name in dlg._made}             # as the version before this one had written it down
    asked = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        staticmethod(lambda *a, **k: asked.append(a[2]) or QtWidgets.QMessageBox.Yes))
    _refine(dlg, COD.REFINE_ONLY)
    _go(qapp, dlg)
    assert "12 of them were made before corrections could be recognised" in asked[0]
    assert _pump(qapp, lambda: len(_crowns(pt, fp, ax)) == 6, 20), dlg.log.toPlainText()
    assert co.compare(list(_crowns(pt, fp, ax).values()), _inside(forest[1], ONE))["iou"] > 0.93
    assert "removed 6 that turned out to be part of another crown. Undo twice" in dlg.log.toPlainText()
    pt.undo_stack.undo()
    pt.undo_stack.undo()
    _settle(qapp, pt)
    assert _pump(qapp, lambda: len(_crowns(pt, fp, ax)) == 12, 20)


def test_what_ends_the_refine_pass_is_shown_and_the_crowns_are_added(plain_project, fake, qapp, monkeypatch):
    from PyQt5 import QtWidgets
    from .. import crown_outliner_dialog as COD
    pt, dlg, fp, ax = plain_project
    said = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", staticmethod(lambda *a, **k: said.append(a[2])))
    _choose(dlg, COD.AREA_POLYGON, "here")
    _refine(dlg, COD.REFINE_YES)
    fake.script = [None, _refuse(400, "x"), _refuse(400, "Your credit balance is too low")]
    _go(qapp, dlg)
    assert len(said) == 1 and "ended early" in said[0] and "credit balance is too low" in said[0]
    assert len(_crowns(pt, fp, ax)) == 6


def test_what_a_run_takes_in_words(plain_project):
    from .. import crown_outliner_dialog as COD
    pt, dlg, fp, ax = plain_project

    def look(dollars=(0.8, 1.6), minutes=(1.2, 5.1), pictures=4, refine=(), basis="tests"):
        return co.Outlook(pictures, dollars, minutes, (118, 255), 20 if refine else 0, refine, basis)
    assert COD._takes(look(), True) == "about 1–5 minutes, about $0.80–1.60"
    assert COD._takes(look((0.01, 0.04), (0.2, 0.5)), True) == "less than a minute, less than $0.10"
    assert COD._takes(look((0.1, 0.2), (0.6, 1.2)), True) == "about 1 minute, about $0.10–0.20"
    assert COD._takes(look((20, 41), (130, 300)), False) == \
        "about 2.2–5.0 hours, on your Claude plan, worth about $20.0–41.0 at API prices"
    assert "most of it for the refine pass (a rough guess" in COD._takes(look(refine=(0.6, 1.4), basis="guess"), True)
    assert COD._takes(look(None), True) == "about 1–5 minutes; no price is known for this model"
    assert COD._what(look(refine=(1, 2))) == \
        "4 pictures, about 118–255 close-ups and 20 pictures to search for missed trees"
    assert COD._what(look()) == "4 pictures" and COD._what(look(pictures=1)) == "1 picture"
    # crowns "1 to 31 m wide" make pictures coarser than what was tested, and the window says so
    _choose(dlg, COD.AREA_POLYGON, "here")
    assert "coarse" not in dlg.summary.text()
    dlg.from_spin.setValue(1)
    dlg.to_spin.setValue(31)
    assert "at 8.1 cm per pixel" in dlg.summary.text() and "These pictures are coarse" in dlg.summary.text()


def test_a_comparison_with_the_users_own_crowns(plain_project, forest, qapp):
    from .. import crown_outliner_dialog as COD
    pt, dlg, fp, ax = plain_project
    dlg.skip_check.setChecked(False)
    dlg.example_check.setChecked(False)
    dlg.prefix_edit.setText("tree")
    _choose(dlg, COD.AREA_IMAGE)
    _go(qapp, dlg)
    assert re.search(r"your own 16 crowns in the area: 16 found .*mean IoU 0\.[89]", dlg.log.toPlainText())
    new = [g for g in _crowns(pt, fp, ax, "tree_")]
    assert len(new) == 48 and "tree40" in pt.all_polygons


def test_an_error_is_shown_and_the_window_can_be_used_again(plain_project, fake, qapp, monkeypatch):
    from PyQt5 import QtWidgets
    from .. import crown_outliner_dialog as COD
    pt, dlg, fp, ax = plain_project
    said = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", staticmethod(lambda *a, **k: said.append(a[2])))
    _choose(dlg, COD.AREA_POLYGON, "no such plot")
    dlg._start()
    assert "no polygon named 'no such plot'" in said.pop() and "no such plot" in dlg.summary.text()
    _choose(dlg, COD.AREA_POLYGON, "here")
    dlg.key_edit.clear()
    dlg._start()
    assert "API key" in said.pop() and not fake.asked
    dlg.key_edit.setText("wrong")
    fake.script = [_refuse(401, "invalid x-api-key")]
    _go(qapp, dlg)
    assert "rejected the key" in said.pop() and not _crowns(pt, fp, ax)
    assert dlg.start_btn.isEnabled() and not dlg.stop_btn.isEnabled() and dlg.progress.isHidden()
    _go(qapp, dlg)
    assert len(_crowns(pt, fp, ax)) == 6 and not said


def test_stop_and_close_while_claude_is_working(plain_project, fake, qapp, monkeypatch):
    from PyQt5 import QtWidgets
    from .. import crown_outliner_dialog as COD
    pt, dlg, fp, ax = plain_project
    answer, asked = {"": QtWidgets.QMessageBox.Yes}, []
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        staticmethod(lambda *a, **k: asked.append(a[2]) or answer[""]))
    dlg.parallel_spin.setValue(1)
    _choose(dlg, COD.AREA_IMAGE)
    real = fake.pictures

    def first_only(body):                                    # the first picture is answered, the second waits
        if len(fake.asked) == 1:
            fake.open.clear()
        return real(body)
    fake.pictures = first_only
    dlg._start()
    assert _pump(qapp, lambda: len(fake.asked) == 2)
    answer[""] = QtWidgets.QMessageBox.No
    assert not dlg.close() and dlg.worker is not None and "still working" in asked[-1]       # stays open
    answer[""] = QtWidgets.QMessageBox.Yes
    dlg._stop()
    assert _pump(qapp, lambda: dlg.worker is None)
    _settle(qapp, pt)
    assert "answered so far" in asked[-1] and 0 < len(_crowns(pt, fp, ax)) < 40
    n = len(_crowns(pt, fp, ax))
    dlg._start()
    assert _pump(qapp, lambda: len(fake.asked) == 3) and dlg.close() and dlg.isHidden()      # and closes on a yes
    assert _pump(qapp, lambda: dlg.worker is None, 5) and len(_crowns(pt, fp, ax)) == n


def test_the_settings_are_kept_for_each_project(plain_project, qapp):
    from PyQt5 import QtCore
    from .. import crown_outliner_dialog as COD
    pt, dlg, fp, ax = plain_project
    assert (dlg.from_spin.value(), dlg.to_spin.value()) == COD.TYPICAL["m"]
    dlg.from_spin.setValue(5)
    dlg.to_spin.setValue(9)
    dlg.refresh()                                            # the window was left and entered again
    assert (dlg.from_spin.value(), dlg.to_spin.value()) == (5, 9)
    assert dlg._job().opt.scale * CM * co.CROWN_PX == pytest.approx(7)
    dlg.note_edit.setPlainText("Lianas everywhere.")
    dlg.mode_combo.setCurrentIndex(dlg.mode_combo.findData(co.MODE_OUTLINE))
    dlg.effort_combo.setCurrentIndex(dlg.effort_combo.findData("low"))
    _refine(dlg, COD.REFINE_YES)
    dlg.model_edit.setCurrentText("claude-haiku-5-5")
    dlg.palm_check.setChecked(False)
    dlg._save_settings()
    saved = open(os.path.join(pt.project_folder, COD.PROJECT_FILE), encoding="utf-8").read()
    s = QtCore.QSettings(*COD.SETTINGS_ID)
    assert "test-key" not in saved and not s.value(COD.KEY_SETTING, "", type=str)            # not asked to remember it
    dlg.remember.setChecked(True)
    dlg._save_settings()
    other = COD.CrownOutlineDialog(pt)
    try:
        job = other._job()
        assert (job.opt.note, job.opt.mode, job.opt.effort, job.opt.model, job.opt.skip_palms) == \
            ("Lianas everywhere.", co.MODE_OUTLINE, "low", "claude-haiku-5-5", False)
        assert (job.opt.refine, job.opt.only_refine) == (True, False)
        assert (other.from_spin.value(), other.key_edit.text(), other._backend()) == (5, "test-key", "api")
    finally:
        other.close()


@pytest.mark.parametrize("window", ["outline", "annotate"])
def test_the_key_is_kept_as_soon_as_it_is_given(plain_project, qapp, monkeypatch, window):
    """2026-12-25: it was saved only when a run started; pasted, ticked and closed, it was lost without a word."""
    from PyQt5 import QtCore, QtTest
    from .. import crown_annotator_dialog as CAD
    from .. import crown_outliner_dialog as COD
    pt = plain_project[0]
    make = (lambda: COD.CrownOutlineDialog(pt)) if window == "outline" else (lambda: CAD.CrownAnnotateDialog(pt))
    s = QtCore.QSettings(*COD.SETTINGS_ID)
    s.clear()

    def stored():
        s.sync()
        return s.value(COD.KEY_SETTING, "", type=str)
    dlg = make()
    dlg.backend_combo.setCurrentIndex(dlg.backend_combo.findData("api"))
    QtTest.QTest.keyClicks(dlg.key_edit, "sk-one")
    assert not stored() and "NOT SAVED" in dlg.backend_note.text()
    dlg.remember.click()
    assert stored() == "sk-one" and dlg.backend_note.text().startswith("The key is saved")
    dlg.close()
    again = make()
    assert (again.key_edit.text(), again.remember.isChecked(), again._backend()) == ("sk-one", True, "api")
    CAD.save_connection("api", "", False, s)                 # a window that never had the key takes nothing away
    assert stored() == "sk-one"
    again.remember.click()
    assert not stored()
    again.close()


def test_crowns_whose_files_were_not_read_yet_are_read_only_when_needed(plain_project, forest, qapp):
    """After a project is opened its crowns are coarse outlines in memory. The window lists them without
    opening a file; a run reads the exact outline and the species of the few it shows or runs into."""
    from .. import crown_outliner_dialog as COD
    from .. import polygon_bulk, polygon_lod
    pt, dlg, fp, ax = plain_project
    folder = os.path.join(pt.project_folder, "polygons")
    os.makedirs(folder, exist_ok=True)
    trees, paths = forest[1], {}
    for i in range(24, 32):
        name = "lazy%d" % i
        rec = {"name": name, "type": "polygon", "coord_space": "image", "root": "1", "image_ref_size": {"w": W, "h": H},
               "points": np.array(trees[i].exterior.coords[:-1]).tolist(),
               "properties": {"species": "Attalea butyracea" if i == 25 else "Ficus", "tag": i}}
        paths[name] = polygon_bulk.sidecar_path(folder, name, fp)
        polygon_lod.dump_sidecar(paths[name], rec)
        pt.all_polygons[name] = {fp: polygon_lod.LazyPolygonRecord(polygon_bulk.lazy_meta(rec, name), paths[name])}
    pt._poly_norm_index_invalid = True
    dlg.refresh()
    _choose(dlg, COD.AREA_POLYGON, "here")
    job = dlg._job(rows=True)
    assert len(job.rows) == 24 and all(not pt.all_polygons[n][fp].is_materialised for n in paths)
    assert "lazy25" in [dlg.polygon_combo.itemText(i) for i in range(dlg.polygon_combo.count())]
    known = {row[0]: k for row, k in zip(job.rows, COD._known_crowns(job.rows, ax, W, H))}
    k = known["lazy25"]
    assert not k.palm and k.by_hand and co.compare([k.shape], [trees[25]])["iou"] > 0.9
    exact = k.load().shape
    assert k.palm and co.compare([exact], [trees[25]])["iou"] > 0.999
    # crowns made by the window are no example of how the user draws them
    dlg._made = {"lazy26": []}
    job = dlg._job(rows=True)
    known = {row[0]: k for row, k in zip(job.rows, COD._known_crowns(job.rows, ax, W, H))}
    assert not known["lazy26"].by_hand and known["lazy27"].by_hand


def test_the_window_opens_from_the_modules_menu(plain_project):
    pt, dlg, fp, ax = plain_project
    from PyQt5 import QtWidgets
    texts = [a.text() for m in pt.findChildren(QtWidgets.QMenu) for a in m.actions()]
    assert texts.index("Outline crowns with Claude…") < texts.index("Annotate crowns with Claude…")
    dlg.close()
    pt.crownOutlineAct.trigger()
    assert not dlg.isHidden()
