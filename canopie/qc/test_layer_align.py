"""A layer aligned straight to the image under it (layer_align.py): dragged into place, or by its spots. For files
without a georeference too: the layers here are often a JPEG or a plain TIFF.

As in test_viewer_layers_screen.py, a layer that shows the picture under it, in its place, cannot be seen."""
import os

import cv2
import numpy as np
import pytest
from PyQt5 import QtCore, QtGui, QtTest, QtWidgets

from .. import layer_align as LA
from .. import view_alignment as VA
from .. import viewer_layers as VL
from ..view_alignment_dialog import AlignmentDialog
from .test_dsm_geometry import _no_dsm_hint_left_behind, _private_exif_cache, dsm_scene  # noqa: F401 (fixtures)
from .test_viewer_layers import UTM, X0, Y0, write
from .test_viewer_layers_screen import screen, zoom_in  # noqa: F401 (a fixture)

pytestmark = [pytest.mark.viewer, pytest.mark.io]

W, H, PX = 900, 640, 0.1


def forest(w=W, h=H, seed=3):
    """(h, w, 3) uint8 with crowns of every size: features to be found again."""
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w, 3), np.float32)
    for size, much in ((90, 60), (34, 55), (13, 45), (5, 30)):
        small = rng.random((h // size + 3, w // size + 3, 3)).astype(np.float32) - 0.5
        out += much * cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(out + 125, 0, 255).astype(np.uint8)


def turned(rgb, w, h, scale, degrees, dx, dy):
    """(picture, warp): `rgb` as another camera has it, w x h; the warp takes pixels of rgb to those of the picture."""
    c, s = scale * np.cos(np.radians(degrees)), scale * np.sin(np.radians(degrees))
    M = np.array([[c, -s, dx], [s, c, dy]])
    half = np.array([[1, 0, 0.5], [0, 1, 0.5]])
    A = VA.compose(VA.invert(half), VA.compose(M, half))
    return cv2.warpAffine(rgb, A, (w, h), flags=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC), M


def save(path, rgb):
    """A file without a place in the world."""
    cv2.imwrite(str(path), rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 97])
    return str(path)


# ---------------- the fit ----------------
def test_the_points_say_where_a_layer_lies():
    M0 = np.array([[0.5, 0.02, 10.0], [-0.02, 0.5, -7.0]])
    assert np.allclose(LA.fit_points(M0, [])["M"], M0)
    one = LA.fit_points(M0, [[100, 50, 80, 30]])                       # moved, and only moved
    assert np.allclose(VA.apply(one["M"], [[100, 50]]), [[80, 30]]) and np.allclose(np.array(one["M"])[:, :2], M0[:, :2])
    true = np.array([[0.9, -0.3, 40.0], [0.3, 0.9, -25.0]])
    at = np.array([[100.0, 50.0], [800.0, 400.0], [90.0, 500.0], [700.0, 60.0]])
    p = np.column_stack((at, VA.apply(true, at)))
    assert np.allclose(LA.fit_points(M0, p[:2])["M"], true)            # turned and scaled
    many = LA.fit_points(M0, p)
    assert np.allclose(many["M"], true) and np.allclose(many["local"]["res"], 0, atol=1e-6)


def test_every_point_stays_where_it_was_put():
    at = np.array([[100.0, 80.0], [820.0, 90.0], [450.0, 320.0], [130.0, 560.0], [790.0, 580.0]])
    to = at * 0.5 + [[3, -2], [-4, 1], [6, 5], [0, -3], [2, 2]]
    warp = LA.fit_points([[0.5, 0, 0], [0, 0.5, 0]], np.column_stack((at, to)))
    assert np.abs(VA.warp_forward(warp, at) - to).max() < 0.02
    everywhere = np.random.default_rng(1).uniform((0, 0), (900, 640), (200, 2))
    assert np.abs(VA.warp_inverse(warp, VA.warp_forward(warp, everywhere)) - everywhere).max() < 0.02
    assert "local" not in LA.fit_points([[0.5, 0, 0], [0, 0.5, 0]], np.column_stack((at, to)), rigid=True)


def test_a_picture_is_found_in_another_by_its_features():
    rgb = forest()
    for w, h, *how in ((500, 380, 0.55, 12.0, 60, -40), (1300, 900, 1.7, -160.0, 1300, 800)):
        other, M = turned(rgb, w, h, *how)
        got, p, q = LA.first_guess(LA.grey_of(rgb), LA.grey_of(255 - (255 - other) // 2))
        inside = np.array([[200.0, 150.0], [500.0, 300.0], [350.0, 420.0]])
        assert np.abs(VA.apply(got, inside) - VA.apply(M, inside)).max() < 1.5 * max(1, how[0]) and len(p) == len(q) > 30, how
    assert LA.first_guess(LA.grey_of(rgb), LA.grey_of(forest(seed=8))) is None         # (another forest)
    assert LA.first_guess(LA.grey_of(rgb), np.zeros((300, 300), np.uint8)) is None


# ---------------- where it is kept, and for which files ----------------
def test_an_alignment_holds_for_the_same_picture_in_another_size(tmp_path):
    rgb = forest()
    main = write(tmp_path / "main.tif", rgb, X0, Y0, PX)
    layer = save(tmp_path / "layer.png", cv2.resize(rgb[100:500, 200:800], (300, 200)))
    own = {"M": [[0.5, 0, -100.0], [0, 0.5, -50.0]], "by": "hand", "points": [[1.0, 2.0, 3.0, 4.0]],
           "sizes": [W, H, 300, 200]}
    at = np.array([[300.0, 200.0], [700.0, 450.0]])
    place = VL.place(main, {}, layer, own=own)
    assert place.how == "own" and place.note == "by hand, 1 point" and np.allclose(place.to_layer(at), at / 2 - [100, 50])
    save(tmp_path / "layer.png", cv2.resize(rgb[100:500, 200:800], (600, 400)))        # saved again, twice as large
    os.utime(layer, (1, 1))
    place = VL.place(main, {}, layer, own=own)
    assert (place.layer_w, place.layer_h) == (600, 400) and np.allclose(place.to_layer(at), at - [200, 100])
    assert np.allclose(place.to_main(at - [200, 100]), at)
    save(tmp_path / "layer.png", rgb[100:500, 200:500])                                 # ... another picture
    os.utime(layer, (2, 2))
    place = VL.place(main, {}, layer, own=own)
    assert place.how == "loose" and "align it again" in place.note


# ---------------- by hand ----------------
class Hand:
    """A layer of a viewer being placed by hand, with a mouse."""

    def __init__(self, screen, viewer, key):
        self.s, self.v, self.key = screen, viewer, VL.norm(key)
        self.main = viewer.image_data.filepath
        self.mode = screen.L.place_by_hand(viewer, self.main, self.key)

    def at(self, x, y):
        """A place of the image on the viewport."""
        base = self.v.layer_items[self.key].base
        return self.v.mapFromScene(self.s.L.frame_to_scene(self.v, base.frame).map(QtCore.QPointF(x, y)))

    def drag(self, a, b, button=QtCore.Qt.LeftButton, let_go=True):
        port = self.v.viewport()

        def send(kind, pos, held, which=button):
            ev = QtGui.QMouseEvent(kind, QtCore.QPointF(pos), QtCore.QPointF(port.mapToGlobal(pos)), which, held,
                                   QtCore.Qt.NoModifier)
            QtWidgets.QApplication.sendEvent(port, ev)
        send(QtCore.QEvent.MouseButtonPress, a, button)
        for f in (0.3, 0.7, 1.0):
            send(QtCore.QEvent.MouseMove, a + (b - a) * f, button, QtCore.Qt.NoButton)
        if let_go:
            send(QtCore.QEvent.MouseButtonRelease, b, QtCore.Qt.NoButton)
            self.s.settled()

    def key_(self, key, mods=QtCore.Qt.NoModifier):
        QtTest.QTest.keyClick(self.v, key, mods)
        self.s.pump(0.4)
        self.s.settled()

    def align(self):
        return self.s.L.layer(self.main, self.key).get("align")


def unseen(screen, viewer, most):
    """Is the layer the picture under it, in its place?"""
    a, b = screen.with_and_without(viewer)
    d = np.abs(a - b).max(axis=2)
    assert b.std() > 20
    return np.percentile(d, 98) <= most, np.percentile(d, 98)


def test_a_layer_is_dragged_into_place(screen, tmp_path):
    """A georeference that is off by 6 m, in a file with other pixels."""
    rgb = forest()
    main = write(tmp_path / "main.tif", rgb, X0, Y0, PX)
    layer = write(tmp_path / "layer.tif", cv2.resize(rgb, (W * 2, H * 2), interpolation=cv2.INTER_CUBIC),
                  X0 + 6.0, Y0 - 3.5, PX / 2)
    v, = screen.open(main)
    screen.add(main, layer, opacity=1.0)
    ok, off = unseen(screen, v, 12)
    assert not ok and off > 40
    hand = Hand(screen, v, layer)
    assert hand.align() is None and hand.mode.points == []
    # something of the layer at (460, 335) belongs at (400, 300)
    hand.drag(hand.at(460, 335), hand.at(400, 300))
    (x, y, u, w), = hand.mode.points
    assert abs(x - 400) < 1.5 and abs(y - 300) < 1.5
    hand.mode.done()
    screen.settled()
    assert screen.L.hand is None and hand.align()["by"] == "hand" and "aligned to this image by hand, 1 point" in \
        screen.L.said(main, screen.L.layer(main, hand.key))[0]
    # (the mouse has whole pixels of the screen: a pixel of the image or so off)
    M = np.array(hand.align()["M"])
    assert np.allclose(M[:, :2], 2 * np.eye(2), atol=1e-6) and np.abs(M[:, 2]).max() < 4
    ok, off = unseen(screen, v, 45)
    assert ok, off
    # it is the layer's own, on this image: stored, and there again
    screen.L.flush()
    screen.L.set_align(main, hand.key, None)
    screen.settled()
    assert hand.align() is None and not unseen(screen, v, 45)[0]


def test_two_points_turn_and_scale_a_jpeg(screen, tmp_path):
    """No georeference, another shape: it is laid in the middle, and two drags put it where it belongs."""
    rgb = forest()
    main = write(tmp_path / "main.tif", rgb, X0, Y0, PX)
    other, M = turned(rgb, 640, 520, 0.8, 7.0, 40, -60)
    layer = save(tmp_path / "photo.jpg", other)
    v, = screen.open(main)
    screen.add(main, layer, opacity=1.0)
    assert screen.L.said(main, screen.L.layers(main)[0])[1] == "loose"
    hand = Hand(screen, v, layer)
    for at in ((150.0, 330.0), (620.0, 200.0)):
        # where that place of the image is in the photo, and where the photo has it on the image now
        q = VA.apply(M, [at])
        own = hand.align()
        now = VA.warp_inverse(own, q)[0] if own else v.layer_items[hand.key].base.placement.to_main(q)[0]
        hand.drag(hand.at(*now), hand.at(*at))
    assert len(hand.mode.points) == 2
    got = np.array(hand.align()["M"])
    assert np.abs(VA.apply(got, [[150, 330], [620, 200]]) - VA.apply(M, [[150, 330], [620, 200]])).max() < 2.5
    # back to one point, and to none
    hand.key_(QtCore.Qt.Key_Backspace)
    assert len(hand.mode.points) == 1 and len(hand.align()["points"]) == 1
    hand.key_(QtCore.Qt.Key_Z, QtCore.Qt.ControlModifier)
    assert hand.mode.points == [] and hand.align() is None
    hand.key_(QtCore.Qt.Key_Escape)
    assert screen.L.hand is None and hand.align() is None and not v.findChildren(LA.HandBar)[0].isVisible()


def test_a_point_let_go_near_another_takes_its_place(screen, tmp_path):
    rgb = forest()
    main, layer = write(tmp_path / "main.tif", rgb, X0, Y0, PX), save(tmp_path / "same.png", rgb)
    v, = screen.open(main)
    screen.add(main, layer)
    hand = Hand(screen, v, layer)
    hand.drag(hand.at(400, 300), hand.at(430, 300))
    hand.drag(hand.at(420, 310), hand.at(410, 330))           # (nearer than 8 % of its side)
    assert len(hand.mode.points) == 1
    M = np.array(hand.align()["M"])
    assert np.allclose(M[:, :2], np.eye(2), atol=1e-9)          # moved twice, never turned
    hand.drag(hand.at(800, 500), hand.at(800, 520))
    assert len(hand.mode.points) == 2
    # cancelled: as it was found
    hand.mode.cancel()
    screen.settled()
    assert hand.align() is None


def test_the_keys_and_the_view_while_a_layer_is_placed(screen, tmp_path):
    rgb = forest()
    main, layer = write(tmp_path / "main.tif", rgb, X0, Y0, PX), save(tmp_path / "same.png", rgb)
    v, = screen.open(main)
    screen.add(main, layer)
    zoom_in(v, 3)
    screen.settled()
    hand, item = Hand(screen, v, layer), v.layer_items[VL.norm(layer)]
    zoom = v.transform().m11() * item.sceneTransform().m11()
    hand.key_(QtCore.Qt.Key_Right)
    hand.key_(QtCore.Qt.Key_Down, QtCore.Qt.ShiftModifier)
    M = np.array(hand.align()["M"])
    assert np.allclose(M, [[1, 0, -1 / zoom], [0, 1, -10 / zoom]], atol=1e-6)
    QtTest.QTest.keyPress(v, QtCore.Qt.Key_Space)
    assert not item.isVisible()
    QtTest.QTest.keyRelease(v, QtCore.Qt.Key_Space)
    assert item.isVisible()
    # the middle button still moves the view, and draws nothing in the layer's list
    bar = v.horizontalScrollBar()
    was, align = bar.value(), hand.align()
    hand.drag(QtCore.QPoint(300, 200), QtCore.QPoint(180, 200), QtCore.Qt.MiddleButton)
    assert bar.value() != was and hand.align() == align and hand.mode.points == []
    # the layer is taken off: there is nothing to place any more
    screen.L.remove(main, [VL.norm(layer)])
    screen.settled()
    assert screen.L.hand is None
    # ... and a click selects and moves as before
    assert not [w for w in v.findChildren(LA.HandBar) if w.isVisible()]


# ---------------- by its spots ----------------
def match(screen, viewer, main, keys):
    dlg = LA.LayerAlignment(screen.L, viewer, main, keys, cfg={"processes": False})
    matched(screen, dlg)
    return dlg


def matched(screen, dlg):
    dlg._on_match()
    assert not dlg.b_match.isEnabled()
    assert screen.pump(90, lambda: dlg.b_match.isEnabled()), dlg.info.text()


def off_by(screen, main, layer, M):
    """How far a layer lies from where it belongs (M: pixels of the image -> of the layer's), in its pixels."""
    warp = screen.L.layer(main, VL.norm(layer))["align"]
    at = np.array([[250.0, 200.0], [450.0, 320.0], [600.0, 420.0]])
    return np.abs(VA.warp_forward(warp, at) - VA.apply(M, at)).max()


@pytest.mark.parametrize("kind", ["photo.jpg", "stack.tif", "geo.tif"])
def test_a_layer_is_aligned_by_the_spots_of_the_image(screen, tmp_path, kind):
    """A photo turned, scaled and cut; a stack of the same size, shifted; and a GeoTIFF 4 m off its place."""
    rgb = forest()
    main = write(tmp_path / "main.tif", rgb, X0, Y0, PX)
    if kind == "photo.jpg":
        other, M = turned(rgb, 640, 520, 0.8, 7.0, 40, -60)
        layer = save(tmp_path / kind, other)
    elif kind == "stack.tif":
        other, M = turned(rgb, W, H, 1.0, 0.0, 14, -9)
        stack = np.dstack((other.astype(np.uint16) * 200, other[:, :, 1:] * 90 + 7))    # (5 bands)
        layer = str(tmp_path / kind)
        import tifffile
        tifffile.imwrite(layer, stack, planarconfig="contig", photometric="minisblack")
    else:
        layer, M = write(tmp_path / kind, rgb, X0 + 4.0, Y0 - 1.5, PX), np.array([[1.0, 0, 0], [0, 1, 0]])
    v, = screen.open(main)
    screen.add(main, layer, opacity=1.0)
    key = VL.norm(layer)
    dlg = match(screen, v, main, key)
    assert dlg.fits, [r[0].message for r in dlg.results]
    x, = dlg.laid.values()
    if kind == "geo.tif":                                            # (it says where it is: its spots are searched there)
        assert dlg.spots and not x.asked and "The spots agree" in dlg.info.text()
    else:                                                            # (found by what the pictures share)
        assert len(x.shared) >= LA.PARTS and not dlg.spots and "The layer shares" in dlg.info.text()
        if kind == "stack.tif":
            matched(screen, dlg)                                     # ... and by spots from there
            assert dlg.spots and dlg.fits and "The spots agree" in dlg.info.text()
    dlg.apply()
    screen.settled()
    dlg.close()
    align = screen.L.layer(main, key)["align"]
    assert off_by(screen, main, layer, M) < 1.5, off_by(screen, main, layer, M)
    assert align["by"] == "spots" and len(align["points"]) >= 3 and "spots" not in align
    assert "aligned to this image by" in screen.L.said(main, screen.L.layer(main, key))[0]
    assert not screen.pt._alignment_sets().sets                      # (the viewers' alignments are another thing)
    if kind == "geo.tif":                                            # (the others have other pixels, or colours)
        ok, how = unseen(screen, v, 60)
        assert ok, how
    # by hand from there: its spots are the points
    hand = Hand(screen, v, layer)
    assert len(hand.mode.points) == len(align["points"])
    hand.mode.cancel()
    assert screen.L.layer(main, key)["align"] == align


def test_a_stack_whose_georeference_is_its_pixel_grid_has_no_place(screen, tmp_path):
    """GDAL and rasterio write "a unit a pixel, from the corner" into a stack made of images without a georeference."""
    rgb = forest()
    other, M = turned(rgb, 620, 470, 0.7, 3.0, -8, -30)
    main = write(tmp_path / "stack.tif", np.dstack([rgb, rgb[:, :, :2]]), 0.0, float(H), 1.0, epsg=0, planarconfig="contig")
    layer = save(tmp_path / "pan.jpg", other)
    assert VL.georef(main) == (None, True) and VL.georef(write(tmp_path / "geo.tif", rgb, X0, Y0, PX))[0].epsg == UTM
    for a, b in ((main, layer), (layer, main)):
        place = VL.place(a, {}, b)
        assert place.how == "loose" and "no georeference" in place.note, place
    v, = screen.open(main)
    screen.add(main, layer)
    dlg = match(screen, v, main, VL.norm(layer))
    assert len(next(iter(dlg.laid.values())).shared) >= LA.PARTS     # (not looked for around where 0, 0 is)
    dlg.apply()
    screen.settled()
    inside = np.array([[200.0, 150.0], [500.0, 300.0], [350.0, 420.0]])
    got = VA.apply(np.array(screen.L.layers(main)[0]["align"]["M"]), inside)
    assert np.abs(got - VA.apply(M, inside)).max() < 1.5
    dlg.close()


def test_all_the_layers_of_a_viewer_are_aligned_at_once(screen, tmp_path):
    """From the menu of the alignment button (⌖): a GeoTIFF off its place, a photo without one, and a picture of
    something else, none of them on screen but the first."""
    rgb = forest()
    main = write(tmp_path / "main.tif", rgb, X0, Y0, PX)
    geo = write(tmp_path / "geo.tif", rgb, X0 + 4.0, Y0 - 1.5, PX)
    other, M = turned(rgb, 640, 520, 0.8, 7.0, 40, -60)
    photo, strange = save(tmp_path / "photo.jpg", other), save(tmp_path / "strange.png", forest(520, 330, seed=8))
    v, = screen.open(main)
    screen.L.add_and_tell(main, [geo, photo, strange])
    screen.settled()
    menu = QtWidgets.QMenu()
    screen.L.align_entries(menu, v)
    act, = menu.actions()                                            # (none of them has an alignment to forget yet)
    assert act.text() == "Align the layers of this viewer…" and act.isEnabled()
    act.trigger()
    assert screen.pump(20, lambda: screen.L._aligning is not None)
    dlg = screen.L._aligning
    assert dlg.isVisible() and dlg.scope.currentText() == "Layers of this viewer (3)" and dlg.b_hand.isHidden()
    assert dlg.b_match.isEnabled() and not dlg.fits and "3 layers" in dlg.info.text()       # (it waits: spots are chosen)
    dlg.extra_cfg = {"processes": False}
    matched(screen, dlg)
    rows = {dlg.table.item(i, 0).text(): dlg.table.item(i, 0) for i in range(dlg.table.rowCount())}
    assert list(rows) == ["geo.tif", "photo.jpg", "strange.png"]
    assert [rows[n].checkState() for n in rows] == [QtCore.Qt.Checked, QtCore.Qt.Checked, QtCore.Qt.Unchecked], \
        dlg.info.text()
    said = dlg.info.text()
    assert "2 of 3 layers agree" in said and "Not sure of strange.png" in said
    # what is not ticked is left alone
    rows["photo.jpg"].setCheckState(QtCore.Qt.Unchecked)
    dlg.b_apply.click()
    align = lambda p: screen.L.layer(main, VL.norm(p)).get("align")
    assert align(geo) and not align(photo) and not align(strange) and "Aligned 1 layer(s)" in dlg.info.text()
    rows["photo.jpg"].setCheckState(QtCore.Qt.Checked)
    dlg.b_apply.click()
    screen.settled()
    assert align(photo) and not align(strange) and "Aligned 2 layer(s)" in dlg.info.text()
    assert off_by(screen, main, geo, np.eye(3)[:2]) < 1.5 and off_by(screen, main, photo, M) < 1.5
    assert list(v.layer_items) == [VL.norm(geo)] and not screen.told and screen.L.__dict__.get("_offered") is None
    # by spots from there, all of them; and what they have is forgotten
    matched(screen, dlg)
    assert {p for s in dlg.spots for p in s["only"]} == {geo, photo, strange} and "2 of 3" in dlg.info.text()
    menu.clear()
    screen.L.align_entries(menu, v)
    assert [a.text() for a in menu.actions()][1:] == ["Forget the alignment of its layers"]
    menu.actions()[1].trigger()
    screen.settled()
    assert not any("align" in x for x in screen.L.layers(main))
    dlg.close()


def test_layers_beside_one_another_have_their_own_spots(screen, tmp_path, monkeypatch):
    """Two tiles of a mosaic, each off in its own way: no spot is searched in a tile that does not show it."""
    rgb = forest()
    main = write(tmp_path / "main.tif", rgb, X0, Y0, PX)
    west = write(tmp_path / "west.tif", rgb[:, :430], X0 + 2.0, Y0 - 1.0, PX)
    east = write(tmp_path / "east.tif", rgb[:, 470:], X0 + 47.0 - 1.5, Y0 + 2.0, PX)
    v, = screen.open(main)
    screen.L.add_and_tell(main, [west, east])
    screen.settled()
    dlg = match(screen, v, main, [VL.norm(west), VL.norm(east)])
    for path, lo, hi in ((west, 0, 450), (east, 455, W)):
        own = [s for s in dlg.spots if s["only"] == [path]]
        assert len(own) >= 5 and all(lo <= s["center"][0] <= hi for s in own), path
        fit = dlg.fits[path]
        assert len(fit["pairs"]) == len(own) and fit["n_used"] >= 5
    assert len({s["group"] for s in dlg.spots}) == len(dlg.spots) == sum(len(s["only"]) for s in dlg.spots)
    dlg.apply()
    at = np.array([[250.0, 200.0], [700.0, 420.0]])
    for path, p, M in ((west, at[:1], [[1, 0, 0], [0, 1, 0]]), (east, at[1:], [[1, 0, -470], [0, 1, 0]])):
        assert np.abs(VA.warp_forward(screen.L.layer(main, VL.norm(path))["align"], p) - VA.apply(M, p)).max() < 1.5
    # crowns drawn on the image as the spots: each in the tile it is in
    ring = lambda x, y: {"points": [(x - 30, y - 30), (x + 30, y - 30), (x + 30, y + 30), (x - 30, y + 30)],
                         "coord_space": "image", "image_ref_size": {"w": W, "h": H}}
    monkeypatch.setattr(screen.pt, "_view_align_polygon_records", lambda fp: [
        (f"crown {i}", ring(x, y)) for i, (x, y) in enumerate(((100, 100), (300, 500), (200, 300), (800, 200)))])
    dlg.set_source("polygons")
    spots = dlg._make_spots()
    assert sorted((s["group"].split(": ")[1], *s["only"]) for s in spots) == [
        ("crown 0", west), ("crown 1", west), ("crown 2", west), ("crown 3", east)]
    dlg.close()


def test_a_layer_is_aligned_to_a_cut_and_turned_image(screen, tmp_path):
    """The alignment is of the files' pixels; and what was cut off meanwhile has no spots."""
    rgb = forest()
    main, layer = write(tmp_path / "main.tif", rgb, X0, Y0, PX), write(tmp_path / "geo.tif", rgb, X0 + 3.0, Y0 - 2.0, PX)
    v, = screen.open(main)
    (tmp_path / "project").mkdir()
    screen.pt.project_folder = str(tmp_path / "project")
    screen.L.add_and_tell(main, [layer])
    screen.settled()
    dlg = LA.LayerAlignment(screen.L, v, main, VL.norm(layer), cfg={"processes": False})
    ax = {"crop_rect": {"x": 60, "y": 40, "width": 700, "height": 560}, "crop_rect_ref_size": {"w": W, "h": H},
          "rotate": 90}
    screen.pt._write_json_safely(screen.pt._ax_path_for(main), ax)
    screen.pt.invalidate_caches_for_file(main)
    screen.pt.refresh_single_viewer(v, reapply_mods=True, preserve_view=True)
    screen.settled()
    matched(screen, dlg)
    assert (dlg.ref_geo.raw_w, dlg.ref_geo.raw_h) == (560, 700)
    dlg.apply()
    assert off_by(screen, main, layer, np.eye(3)[:2]) < 1.5, dlg.info.text()
    dlg.close()


def test_viewers_and_layers_are_chosen_in_the_same_window(screen, tmp_path):
    """"Images" of the viewer alignment has the layers of the viewer too; the settings go along."""
    rgb = forest()
    main, beside = write(tmp_path / "main.tif", rgb, X0, Y0, PX), write(tmp_path / "beside.tif", rgb, X0, Y0, PX)
    one, two = write(tmp_path / "one.tif", rgb, X0 + 1, Y0, PX), save(tmp_path / "two.png", rgb)
    v, _w = screen.open(main, beside)
    screen.pt.start_view_alignment(v)
    first = screen.pt._view_align_dialog
    assert [first.scope.itemText(i) for i in range(first.scope.count())] == ["This root", "All roots"]
    screen.L.add_and_tell(main, [one, two])
    screen.settled()
    screen.pt.start_view_alignment(v)
    first = screen.pt._view_align_dialog
    assert type(first) is AlignmentDialog and [first.scope.itemText(i) for i in range(first.scope.count())] == [
        "This root", "All roots", "Layers of this viewer (2)", "Layer one.tif", "Layer two.png"]
    first.n_spots.setValue(9)
    first.set_source("click")
    first.scope.setCurrentIndex(2)
    assert screen.pump(20, lambda: screen.L._aligning is not None and screen.L._aligning.isVisible())
    dlg = screen.L._aligning
    assert not first.isVisible() and dlg.keys == [VL.norm(one), VL.norm(two)] and dlg.scope.currentIndex() == 2
    assert dlg.n_spots.value() == 9 and dlg.source.currentData() == "click"
    # one of them, in the same window
    dlg.scope.setCurrentIndex(4)
    assert dlg.keys == [VL.norm(two)] and "two.png" in dlg.windowTitle() and not dlg.b_hand.isHidden()
    # ... which can be placed by hand: it was not on screen
    assert list(v.layer_items) == [VL.norm(one)]
    dlg.b_hand.click()
    screen.settled()
    assert not dlg.isVisible() and screen.L.hand.key == VL.norm(two) and list(v.layer_items) == [VL.norm(two)]
    screen.L.hand.cancel()
    # and back to the viewers
    dlg.show()
    dlg.scope.setCurrentIndex(1)
    now = screen.pt._view_align_dialog
    assert type(now) is AlignmentDialog and now is not first and now.isVisible() and not dlg.isVisible()
    assert now.scope.currentData() == "all" and now.n_spots.value() == 9
    now.close()


def test_a_hidden_layer_is_aligned_from_its_menu(screen, tmp_path, monkeypatch):
    """It is put on screen, and nothing else is asked."""
    rgb = forest()
    main = write(tmp_path / "main.tif", rgb, X0, Y0, PX)
    one, photo = write(tmp_path / "one.tif", rgb, X0 + 1, Y0, PX), save(tmp_path / "photo.jpg", rgb[:300, :300])
    v, = screen.open(main)
    screen.L.add_and_tell(main, [one, photo])
    screen.settled()
    asked = []
    monkeypatch.setattr(LA.LayerAlignment, "_on_match", lambda self: asked.append(self.keys))
    menu = screen.L.menu_of(v, main, VL.norm(photo))
    act, = [a for a in menu.actions() if a.text() == "Align to this image…"]
    act.trigger()
    assert screen.pump(20, lambda: asked)
    screen.settled()
    assert asked == [[VL.norm(photo)]] and list(v.layer_items) == [VL.norm(photo)]
    assert screen.L.__dict__.get("_offered") is None
    screen.L._aligning.close()
    menu.close()


def test_two_pictures_of_other_things_are_not_aligned(screen, tmp_path):
    main, layer = save(tmp_path / "one.png", forest(500, 400)), save(tmp_path / "other.png", forest(520, 330, seed=8))
    v, = screen.open(main)
    screen.add(main, layer)
    dlg = match(screen, v, main, VL.norm(layer))
    assert "do not agree" in dlg.info.text() and not next(iter(dlg.laid.values())).shared, (dlg.info.text(), dlg.fits)
    dlg.b_hand.click()
    assert not dlg.isVisible() and screen.L.hand is not None and screen.L.hand.key == VL.norm(layer)
    screen.L.hand.cancel()


def test_a_frame_on_the_dsm_is_moved_over_it(screen, dsm_scene):  # noqa: F811
    v, = screen.open(dsm_scene.ortho)
    LA.CF.set_dsm_hint(None)
    screen.add(dsm_scene.ortho, dsm_scene.frame)
    key, main = VL.norm(dsm_scene.frame), dsm_scene.ortho
    was = v.layer_items[key].base
    assert was.how == "dsm" and screen.L.can_align(v, key) == (False, True)
    at = was.box.center()
    hand = Hand(screen, v, dsm_scene.frame)
    a, b = hand.at(at.x(), at.y()), hand.at(at.x() + 40, at.y() - 25)
    hand.drag(a, b)
    now = v.layer_items[key].base
    assert hand.align()["nudge"] and "moved by hand, 1 point" in screen.L.said(main, screen.L.layer(main, key))[0]
    assert abs(now.T.dx() - was.T.dx() - 40) < 2.5 and abs(now.T.dy() - was.T.dy() + 25) < 2.5
    assert now.data_key == was.data_key                              # (the DSM is not looked at again)
    hand.mode.done()
    screen.L.reload(main)                                            # ... and from the file, in the same place
    screen.settled()
    again = v.layer_items[key].base
    assert abs(again.T.dx() - now.T.dx()) < 0.01 and abs(again.T.dy() - now.T.dy()) < 0.01
    screen.L.set_align(main, key, None)
    screen.settled()
    assert abs(v.layer_items[key].base.T.dx() - was.T.dx()) < 0.01


def test_an_orthomosaic_over_a_raw_frame_is_moved_over_the_dsm(dsm_scene):  # noqa: F811
    """The other way round its pixels are known, moved or not."""
    cfg = {"dsm": dsm_scene.dsm, "ortho": dsm_scene.ortho, "frame_align": True}
    own = {"M": [[1, 0, 30.0], [0, 1, -12.0]], "by": "hand", "points": [[0, 0, 30, -12]], "nudge": True,
           "sizes": [*VL._file_wh(dsm_scene.frame), *VL._file_wh(dsm_scene.ortho)]}
    still = VL.place(dsm_scene.frame, {}, dsm_scene.ortho, dsm=cfg)
    moved = VL.place(dsm_scene.frame, {}, dsm_scene.ortho, dsm=cfg, own=own)
    p = np.array([[400.0, 300.0], [460.0, 250.0]])
    assert still.how == moved.how == "dsm" and "moved by hand" in moved.note
    assert np.allclose(moved.to_layer(p), still.to_layer(p + [30, -12]))
    assert np.abs(moved.to_main(moved.to_layer(p)) - p).max() < 0.5


def test_a_layer_without_a_place_is_offered_one(screen, tmp_path):
    rgb = forest()
    main = write(tmp_path / "main.tif", rgb, X0, Y0, PX)
    layer, same = save(tmp_path / "photo.jpg", rgb[:300, :300]), save(tmp_path / "same.png", rgb)
    v, = screen.open(main)
    screen.add(main, same)
    assert not screen.told and screen.L.__dict__.get("_offered") is None    # (pixel on pixel: nothing to ask)
    screen.add(main, layer)
    box = screen.L._offered
    assert "photo.jpg" in box.text() and "laid in the middle" in box.text() and "no georeference" in box.text()
    by_hand, = [b for b in box.buttons() if b.text() == "Place by hand"]
    by_hand.click()
    screen.pump(0.3)
    assert screen.L.hand is not None and screen.L.hand.key == VL.norm(layer)
    screen.L.hand.cancel()
    # several at once: said, not asked one by one
    screen.add(main, save(tmp_path / "a.png", rgb[:200, :300]), save(tmp_path / "b.png", rgb[:250, :300]))
    assert "a.png" in screen.L._offered.text() and "b.png" in screen.L._offered.text()
    screen.L._offered.close()
    menu = screen.L.menu_of(v, main, VL.norm(layer))
    acts = {a.text(): a.isEnabled() for a in menu.actions()}
    assert acts["Align to this image…"] and acts["Place by hand…"] and not acts["Forget its alignment"]
    menu.close()
