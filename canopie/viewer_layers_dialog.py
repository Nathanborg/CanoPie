"""
View layers on screen: the pictures drawn over the image of a viewer, the
threads that make them, the menu of the zoom bar and the Layers window. Where a
layer lies, what is read of its file and the list the project keeps are in
viewer_layers.py, which knows no Qt.

One ViewerLayers per ProjectTab (ProjectTab.viewer_layers). A layer is made in
three steps: a thread looks its file up (it may be on a slow drive), the
interface's thread asks the viewers and the project how to draw it, a thread
reads it. That is a picture of all of it (viewer_layers.MAX_PIXELS); where the
screen shows more detail than it has, the part on screen is read again as fine as
the screen (_sharpen), like the main image's own sharp tile. The last pictures are
kept, so a root shown again has its layers at once, and so are the values of the
last files read: another stretch or other bands are drawn from them.

One layer of an image is the ACTIVE one (active): the one on top, or the one the
user chose. The stretch bar, the band buttons and the Stretch window of the viewer
act on it instead of on the image (layer_look.py).

Only what is on screen is read, and that is the layer chosen in a list (select);
others are drawn along with it when their boxes are ticked. Of files just added the
first is chosen. So a list of twenty mosaics on the web costs what one does: to
read, at each move of the view, and in memory. (Exports measure all of the list.)
"""
import json
import logging
import math
import os
import threading
import weakref
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import sip
from PyQt5 import QtCore, QtGui, QtWidgets

from . import ax_geometry as G
from . import canopy_finder as CF
from . import own_window
from . import viewer_layers as VL
from .layer_look import LayerLook
from .layers_panel import LayerLine, LayersPanel
from .raster_reader import release_reader

__all__ = ["LayerItem", "LayersWindow", "ViewerLayers", "layers_icon"]

#: over the main image and its sharp tile (0.5), under what Find canopy (0.75 on) and the polygons (1) draw
Z_LOW, Z_TOP = 0.55, 0.74
#: pictures kept for the layers not on screen, and values kept of the files read last
KEEP_BYTES = KEEP_VALUES = 150 * 1024 * 1024
#: so many layers over an image are drawn with all the pixels one may have (viewer_layers.MAX_PIXELS); of up to
#: twice as many each has half, and so on: a folder of tiles dropped on a viewer costs the memory of eight layers
FULL = 8
#: pixels of a picture made while a slider moves
QUICK_PIXELS = 500_000
#: the part on screen is read finer when its pixels are this much larger than the screen's
COARSE = 1.15
#: ... and that much more of it on each side (of its width), so that a small move shows no edge
AROUND = 0.12

IMAGE_FILTER = "GeoTIFF and other images (*.tif *.tiff *.cogref *.png *.jpg *.jpeg *.bmp);;All files (*)"

WHAT_FOR = ("Press a name to see that layer alone, or the image alone; tick the boxes to see several layers at once. "
            "Polygons are drawn on the image at the bottom. Exports and statistics can measure its layers too, hidden "
            "ones as well, each in its own pixels; Inspect tells the values of those on screen. A layer is drawn from "
            "its file, without the edits made to it in the Image Editor.")


#: of a composite
COLOURS = ("Red", "Green", "Blue")
#: what is said of a layer that is not aligned by its spots
ON_DSM = "it lies on the DSM, aligned to the mosaic already"


def image_of(viewer):
    """The path of the image a viewer shows, or None."""
    return getattr(getattr(viewer, "image_data", None), "filepath", None)


def pixels_each(n, most=None):
    """The pixels each of n layers over an image may have."""
    return (most or VL.MAX_PIXELS) // 2 ** max(0, math.ceil(math.log2(max(1, n) / FULL)))


def told_value(v):
    """A value as Inspect has it."""
    return "NoData" if v != v else f"{v:.6g}"


def told_bands(names, values, exact=True, most=8):
    """"R=12, G=34": the values of a layer (names with "~": of a pixel near by), of `most` bands."""
    if isinstance(exact, str):
        return f"not read ({exact})"
    said = [f"{n}{'' if exact else ' ~'}={told_value(v)}" for n, v in zip(names, values)]
    return ", ".join(said[:most] + ([f"… {len(said)} bands"] if len(said) > most else [])) or "nothing here"


def inspect_table(image, payload):
    """What is shown beside the mouse after a click of Inspect: a line for the image and for each layer."""
    from html import escape
    nodata = payload.get("channel_nodata") or [False] * len(payload.get("values", ()))
    values = [float("nan") if bad else v for v, bad in zip(payload.get("values", ()), nodata)]
    lines = [(name, told_bands(names, vals, exact, 12)) for name, names, vals, exact in payload.get("layers", ())]
    lines.append((image, told_bands(payload.get("names", ()), values, True, 12)))
    return "<table>" + "".join(f"<tr><td><b>{escape(n)}</b>&nbsp;&nbsp;</td><td>{escape(v)}</td></tr>"
                               for n, v in lines) + "</table>"


def layers_icon():
    """Three sheets, one over the other."""
    pm = QtGui.QPixmap(32, 32)
    pm.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.setPen(QtGui.QPen(QtGui.QColor(40, 40, 40), 2.4, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin))
    for dy, fill in ((9, None), (4.5, None), (0, QtGui.QColor(255, 255, 255, 230))):
        sheet = QtGui.QPolygonF([QtCore.QPointF(x, y + dy) for x, y in ((16, 4), (29, 11), (16, 18), (3, 11))])
        if fill is None:
            p.drawPolyline(QtGui.QPolygonF([sheet[1], sheet[2], sheet[3]]))
        else:
            p.setBrush(fill)
            p.drawPolygon(sheet)
    p.end()
    pm.setDevicePixelRatio(2.0)
    return QtGui.QIcon(pm)


class LayerItem(QtWidgets.QGraphicsItem):
    """A layer in the scene of a viewer: the picture of all of it (`base`) and,
    zoomed in, a finer one of the part on screen (`part`), which takes the place
    of the first there. Its coordinates are the main image's frame. It is seen and
    never hit: it has no shape, so a click, a selection or a menu goes to what is
    under it."""
    #: zoomed in until its pixels are this large on screen they are squares, as
    #: the main image's; before that they are blended (they lie across its grid)
    SQUARES = 3.0

    def __init__(self):
        super().__init__()
        self.setAcceptedMouseButtons(QtCore.Qt.NoButton)
        self.setFlag(QtWidgets.QGraphicsItem.ItemUsesExtendedStyleOption)      # (it is told what to paint)
        self._none = QtGui.QPainterPath()
        self._rect = QtCore.QRectF()
        self.base = self.part = None               # _Drawn

    def show_pictures(self, base, part=None):
        rect = base.covers
        if rect != self._rect:
            self.prepareGeometryChange()
            self._rect = rect
        self.base, self.part = base, part
        self.update()

    def seen_in(self, viewer):
        """(x0, y0, x1, y1): the part of the frame a viewer shows."""
        back, ok = self.sceneTransform().inverted()
        seen = viewer.mapToScene(viewer.viewport().rect()).boundingRect()
        r = back.mapRect(seen).intersected(self._rect) if ok else QtCore.QRectF()
        return r.left(), r.top(), r.right(), r.bottom()

    def boundingRect(self):
        return self._rect

    def shape(self):
        return self._none

    def _draw(self, painter, drawn, clip=None):
        painter.save()
        if clip is not None:
            painter.setClipRect(clip, QtCore.Qt.IntersectClip)
        painter.setTransform(drawn.T, True)
        t = painter.worldTransform()
        painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, math.hypot(t.m11(), t.m12()) < self.SQUARES)
        painter.drawPixmap(0, 0, drawn.pixmap)
        painter.restore()

    def paint(self, painter, option, widget=None):
        base, part = self.base, self.part
        if base is None:
            return
        seen = option.exposedRect.intersected(self._rect)
        clip = None if base.inside else self._rect
        if part is None or not part.box.intersects(seen):
            self._draw(painter, base, clip)
            return
        if not part.box.contains(seen):
            around = QtGui.QPainterPath()              # (what is in one of the two only: beside the part)
            around.addRect(seen)
            around.addRect(part.box.intersected(seen))
            painter.save()
            painter.setClipPath(around, QtCore.Qt.IntersectClip)
            self._draw(painter, base, clip)
            painter.restore()
        self._draw(painter, part, part.box)


class _Drawn:
    """A picture ready to be shown, as it is kept, and what the bars of a viewer say of it."""

    def __init__(self, image, pic, of, sampled=None):
        """`of`: the _Job it was made for, or the _Drawn of all of it; `sampled`: the values, of a part."""
        self.pixmap = QtGui.QPixmap.fromImage(image)
        self.bytes = image.width() * image.height() * 4
        self.frame, M = pic.frame, pic.M
        self.T = QtGui.QTransform(M[0, 0], M[1, 0], M[0, 1], M[1, 1], M[0, 2], M[1, 2])
        # frame pixels for one of it (of a composite: of its file that was read coarsest)
        self.fine = max(math.hypot(M[0, 0], M[1, 0]), math.hypot(M[0, 1], M[1, 1]), pic.coarse)
        self.whole_detail = pic.step <= 1.05
        self.box = QtCore.QRectF(QtCore.QPointF(*pic.box[:2]), QtCore.QPointF(*pic.box[2:])) if pic.box else \
            QtCore.QRectF(0, 0, *pic.frame)
        rect, frame = self.T.mapRect(QtCore.QRectF(0, 0, image.width(), image.height())), QtCore.QRectF(0, 0, *pic.frame)
        self.covers = rect.intersected(frame)
        self.inside = frame.adjusted(-1e-6, -1e-6, 1e-6, 1e-6).contains(rect)      # (else it is cut at the edge)
        self.text, self.how = _said_of(pic, bool(of.parts)), pic.how
        self.sampled = sampled
        self.last_part = None                      # (of all of it: the fine one of a part it was shown with last)
        for k in ("key", "data_key", "quick", "path", "bands", "limits", "range", "stretch", "nodata", "whole_numbers",
                  "n_bands", "max_pixels") + _Job.PLACED:
            setattr(self, k, getattr(of, k))


def _length(m):
    """0.034 -> "3.4 cm", 12.0 -> "12 m"."""
    return f"{m * 100:.3g} cm" if m < 1 else f"{m:.3g} m" if m < 1000 else f"{m / 1000:.3g} km"


def _said_of(pic, made=False):
    said = []
    if pic.px_m:
        said.append(f"{_length(pic.px_m)} pixels" + (f", drawn at {_length(pic.px_m * pic.step)}"
                                                     if pic.step > 1.05 else ""))
    elif pic.step > 1.05:
        said.append(f"drawn with 1 of every {pic.step:.3g} pixels")
    if pic.how == "own":
        said.append(f"aligned to this image {pic.note}")
    elif pic.how == "alignment":
        said.append("placed by the viewer alignment")
    elif pic.how == "loose":
        said.append("NOT PLACED: laid in the middle, align " + ("its files" if made else "it") + " to this image (right-click)")
    elif pic.how == "gps":
        said.append("place approximate: a raw frame placed by its GPS, without a DSM")
    if pic.note and pic.how != "own":
        said.append(pic.note)
    return "; ".join(said)


class _Job:
    """One layer asked for one viewer."""
    #: what its values are read again with
    PLACED = ("main", "ax", "own", "chain", "dsm", "is_frame", "placement", "parts")

    def __init__(self, viewer, main, layer, quick=False):
        self.viewer = weakref.ref(viewer)          # (weak: the last reference must not go in a thread)
        self.main, self.layer = main, layer
        self.layer_key = VL.layer_key(layer)
        self.name = layer.get("path") or "a composite"             # (for the log)
        self.parts = None                          # of a composite: the _Job of its red, green and blue
        self.colour = False                        # is it one of these?
        self.stop = threading.Event()
        self.quick = quick                         # a slider moves: a small picture, and soon
        self.again = False                         # asked for once more meanwhile
        self.path = self.key = self.data_key = self.image = self.pic = self.error = self.dsm = None
        self.folder = None                         # of the project
        self.is_image = False                      # is the file an image of the tab too?
        self.is_frame = False                      # is it a raw frame, laid on the DSM?
        self.ax = self.own = self.chain = self.bands = self.stretch = self.ask = self.max_pixels = None
        self.limits = self.range = self.placement = self.nodata = None
        self.whole_numbers, self.n_bands = True, 1
        # the fine picture of the part on screen: drawn again along with the other
        self.part = self.part_image = self.part_pic = None


def _to_qimage(pic):
    """(thread) The picture as Qt has it; its array is not needed any more."""
    h, w = pic.bgra.shape[:2]
    # (a copy: the pixmap made of it shares its memory)
    image = QtGui.QImage(pic.bgra.data, w, h, 4 * w, QtGui.QImage.Format_ARGB32_Premultiplied).copy()
    pic.bgra = None
    return image


def _each(items, work):
    """(thread) [`work`(item), ...], at the same time: a file on the web takes its time."""
    items = list(items)
    if len(items) < 2:
        return [work(x) for x in items]
    with ThreadPoolExecutor(min(8, len(items)), "canopie-layers-part") as pool:
        return list(pool.map(work, items))


def _plain(x):
    """A part of a key: the same text for the same content."""
    return json.dumps(x, sort_keys=True, default=lambda a: np.asarray(a).tolist())


def _quick_step(shape):
    return max(1, int(math.ceil(math.sqrt(shape[0] * shape[1] / float(QUICK_PIXELS)))))


def dsm_for(folder, mosaic=None):
    """(thread) The surface a raw frame is laid on: the DSM chosen in Find canopy
    for this project, else the one of the Annotator's raw frames, else a file
    named like one beside the mosaic. The cfg of dsm_geometry, or None."""
    from . import canopy_finder_dialog as D
    from . import dsm_geometry as DG
    from . import raw_frames as RF
    for ask in (lambda: D.saved_dsm(folder), lambda: {"dsm": RF.load_settings(folder).get("dsm")},
                lambda: {"dsm": DG.partner(mosaic, "elevation", named=True) if mosaic else None}):
        cfg = ask()
        if os.path.isfile(cfg.get("dsm") or "") and DG.raster_role(cfg["dsm"])[0] == "elevation":
            return dict({"frame_align": True}, **cfg)
    return None


class ViewerLayers(QtCore.QObject):
    """The layers over the viewers of one ProjectTab."""
    changed = QtCore.pyqtSignal()                  # a list, or what is said of a layer (at most one a turn)
    placed_by_hand = QtCore.pyqtSignal()           # a layer is no longer being dragged into place
    _back = QtCore.pyqtSignal(object)              # a thread is done with a _Job
    _done = QtCore.pyqtSignal(object, object)      # ... with something else: (what is done with it, what it is)

    def __init__(self, tab):
        super().__init__(tab)
        self.tab = tab
        self.window = None
        self._store = self._folder = None
        self._jobs = {}                            # (id(viewer), layer key) -> _Job
        self._kept = OrderedDict()                 # _Job.key -> _Drawn, the last shown last
        self._values = OrderedDict()               # _Job.data_key -> Sampled, the last used last (threads too)
        self._values_lock = threading.Lock()
        self._active = {}                          # main -> layer key the user chose, "" for the image itself
        self._found = {}                           # (main, layer key) -> what _find() said of the file
        self._parts = {}                           # (id(viewer), layer key) -> the event that stops its fine part
        self._moved = weakref.WeakSet()            # viewers that show another part of their image now
        self._sharp = QtCore.QTimer(self, singleShot=True, interval=130)
        self._sharp.timeout.connect(self._sharpen_moved)
        self._open = set()                         # files read here that are no images of the tab
        self._rest = QtCore.QTimer(self, singleShot=True, interval=2500)
        self._rest.timeout.connect(self._let_go)
        self._said = {}                            # (main, layer key) -> (text, True drawn / False not / None not yet)
        self._projections = {}                     # file -> what is said of its projection, "" until it is read
        self._bands_of = {}                        # file -> the names of its bands (None: it does not tell), once read
        self._new = {}                             # (main, layer key) -> name: added by hand, told when not in place
        self._asked = None                         # the last click of Inspect, and what was told of the layers there
        self.hand = None                           # layer_align.PlaceByHand while a layer is dragged into place
        self._aligning = None                      # layer_align.LayerAlignment
        self._waiting = None                       # (viewer, main, layer key, what is done when that layer is on screen)
        self._frames = CF.Frames(tab)
        self._pool = ThreadPoolExecutor(2, "canopie-layers")
        self._back.connect(self._on_back)
        self._done.connect(self._on_done)
        self._tell = QtCore.QTimer(self, singleShot=True, interval=0)
        self._tell.timeout.connect(self._told)
        self._save = QtCore.QTimer(self, singleShot=True, interval=700)      # (a slider being dragged)
        self._save.timeout.connect(self.flush)
        self._unsaved = {}                         # main -> the place its list was taken over from, or None
        self._looks = set()                        # files whose window is drawn otherwise now
        self._look_again = QtCore.QTimer(self, singleShot=True, interval=250)
        self._look_again.timeout.connect(self._follow_looks)
        QtWidgets.QApplication.instance().aboutToQuit.connect(self.close)

    # ---------------- the lists ----------------
    def store(self):
        """The lists of the project in this tab: read when first asked for, and
        again when the tab holds another project. A tab without a project folder
        has them in memory, and they go along with its first save (saved_as)."""
        folder = str(getattr(self.tab, "project_folder", "") or "").strip()
        if self._store is None or folder != self._folder:
            self.flush()
            self._store = VL.LayerStore.load(os.path.join(folder, VL.FILE_NAME)) if folder else VL.LayerStore()
            self._folder, self._unsaved, self._said = folder, {}, {}
        return self._store

    def read_again(self):
        """A project is loaded: its lists come from its file, also when the tab had this project already."""
        self.flush()
        self._store = None

    def layers(self, main):
        """The layers of an image, the first on top ([] for none)."""
        if not main:
            return []
        s = self.store()
        if not s:
            return []
        if not s.layers(main) and self.tab.get_root_by_filepath(main) is not None:
            old = s.adopt(main, lambda: self._images_named(os.path.basename(main)) == 1)
            if old is not None:
                logging.info("[layers] %s takes over the layers of %s", main, old)
                self._changed(main, old)
        return s.layers(main)

    def layer(self, main, key):
        """The layer of that key over an image, or None."""
        return next((x for x in self.layers(main) if VL.layer_key(x) == key), None)

    def _images_named(self, name):
        groups = [getattr(self.tab, g, None) or {}
                  for g in ("multispectral_image_data_groups", "thermal_rgb_image_data_groups")]
        return sum(os.path.basename(p).lower() == name.lower() for g in groups for fps in g.values() for p in fps)

    def _changed(self, main, old=None, soon=False, tell=True):
        self._unsaved[main] = old or self._unsaved.get(main)
        if tell:
            self._tell.start()
        if soon:
            self._save.start()
        else:
            self.flush()

    def flush(self):
        """Write the lists that changed. Only those: the rest of the file stays
        as it is now (the project may be open in another tab too)."""
        self._save.stop()
        if not self._unsaved or not self._folder:
            return
        path = os.path.join(self._folder, VL.FILE_NAME)
        now = VL.LayerStore(self._store.to_json())
        try:
            if os.path.exists(path):
                now = VL.LayerStore.load(path)
        except OSError:                            # in use: what is known of it here is written
            logging.info("[layers] %s was not read before it is written", path, exc_info=True)
        for main, old in self._unsaved.items():
            if old:
                now.put(old, [])
            now.put(main, self._store.layers(main))
        self._write(path, now)
        self._store.take(now)
        self._unsaved = {}

    def _write(self, path, store):
        if store or os.path.exists(path):
            self.tab._write_json_safely(path, store.to_json())

    def saved_as(self, old_folder):
        """The project was given another folder (Save Project): its layers go along."""
        new = str(getattr(self.tab, "project_folder", "") or "").strip()
        old = str(old_folder or "").strip()
        if self._store is None or self._folder != old:
            self._store = VL.LayerStore.load(os.path.join(old, VL.FILE_NAME)) if old else VL.LayerStore()
        else:
            self.flush()
        if not old:                                # images opened before the ones that are saved now
            for fp in self._store.images():
                if self.tab.get_root_by_filepath(fp) is None:
                    self._store.put(fp, [])
        self._folder, self._unsaved = new, {}
        if new:
            self._write(os.path.join(new, VL.FILE_NAME), self._store)

    def images_moved(self, moved):
        """The project's images are in another folder (Change Folders Path): moved(path) is the new place of one, or
        `path` itself. The lists go along; an image that has one there already keeps it."""
        s = self.store()
        for fp in s.images():
            new, had = moved(fp), s.layers(fp)
            now = [VL.moved(x, moved) for x in had]
            if (new == fp and now == had) or (new != fp and s.layers(new)):
                continue
            s.put(fp, [])
            s.put(new, now)
            self._changed(new, None if new == fp else fp, soon=True)
        self.flush()                               # (all of them at once)

    def add(self, main, paths):
        """Put files on top of the layers of an image, and the first of them on
        screen. The images that are layers of it already stay where they are.
        Returns the names that are the image itself."""
        layers, same, at, first = list(self.layers(main)), [], 0, None
        for path in paths:
            new = VL.new_layer(path, main, visible=False)
            key = VL.layer_key(new)
            if key == VL.norm(main):
                same.append(os.path.basename(path))
                continue
            if not any(VL.layer_key(x) == key for x in layers):
                layers.insert(at, new)             # (the first of those added on top)
                at += 1
            self._new[(VL.norm(main), key)] = os.path.basename(path)
            first = first or key
        self.store().put(main, layers)
        if first:
            self.select(main, first)
        return same

    def remove(self, main, keys):
        off = {VL.layer_key(x): x for x in self.layers(main) if VL.layer_key(x) in keys}
        left = [x for x in self.layers(main) if VL.layer_key(x) not in keys]
        for p in (p for x in left for p in x.get("rgb") or ()):
            was = off.get(VL.norm(p["path"]))
            if was is not None:                    # (a composite of it stays, and where it was)
                p.pop("align", None)
                if was.get("align"):
                    p["align"] = was["align"]
        self.store().put(main, left)
        self._changed(main)
        self.refresh(main)

    def move(self, main, key, by):
        """One layer up (-1) or down (+1)."""
        keys = [VL.layer_key(x) for x in self.layers(main)]
        if key in keys and 0 <= keys.index(key) + by < len(keys):
            i = keys.index(key)
            keys.insert(i + by, keys.pop(i))
            self.put_in_order(main, keys)

    def put_in_order(self, main, keys):
        """The layers of an image in the order of these keys, the first on top; those not named keep their order
        under them."""
        layers = list(self.layers(main))
        new = sorted(layers, key=lambda x: keys.index(VL.layer_key(x)) if VL.layer_key(x) in keys else len(keys))
        if [id(x) for x in new] != [id(x) for x in layers]:
            self.store().put(main, new)
            self._changed(main)
            self._restack(main)

    def set_visible(self, main, key, on):
        """Show or hide one layer, or all of them (key None). One that is shown is the active one."""
        for x in self.layers(main):
            if key is None or VL.layer_key(x) == key:
                x["visible"] = bool(on)
        if on:
            self._active.pop(VL.norm(main), None)
            if key is not None:
                self._active[VL.norm(main)] = key
        self._changed(main)
        self.refresh(main)

    def select(self, main, key, along=False):
        """A line of a list was chosen: that layer alone is drawn over the image, and the stretch and the bands act on
        it. None: the image itself, without a layer. `along`: what is on screen stays there."""
        for x in self.layers(main):
            x["visible"] = VL.layer_key(x) == key or bool(along and x["visible"])
        self._active[VL.norm(main)] = key or ""
        self._changed(main)
        self.refresh(main)

    def set_opacity(self, main, key, value):
        for x in self.layers(main):
            if VL.layer_key(x) == key:
                x["opacity"] = min(1.0, max(0.0, float(value)))
        self._changed(main, soon=True)
        self._restack(main)

    def reload(self, main):
        """Read the layers of an image again: their files changed."""
        from .remote_raster import forget_outages
        forget_outages()                           # (a server that did not answer, a link whose file was not there)
        paths = {VL.layer_key(x) for x in self.layers(main)} | {
            VL.norm(p["path"]) for x in self.layers(main) for p in x.get("rgb") or ()}
        for key in [k for k in self._kept if k[-1] in paths]:
            del self._kept[key]
        with self._values_lock:
            for key in [k for k in self._values if k[-1] in paths]:
                del self._values[key]
        for key in paths | {VL.norm(main or "")}:
            self._projections.pop(key, None)
            self._bands_of.pop(key, None)
        for v in self._viewers(main):
            for key in list(v.layer_items):
                v.remove_layer_item(key)
        self.refresh(main)

    def projection(self, path, read=True):
        """What is said of the coordinate system of a file; it is read in a thread when first asked for ("" till then,
        and with `read` off when it was not read before)."""
        key = VL.norm(path)
        if key not in self._projections and not read:
            return ""
        if key not in self._projections:
            self._projections[key] = ""

            def then(text):
                self._projections[key] = text
                self._tell.start()
            self.in_thread(lambda: VL.projection(path), then)
        return self._projections[key]

    def told(self, main, layer):
        """What the lists say of a layer when the mouse rests on it."""
        if "rgb" in layer:
            return "\n".join([f"{colour}: {p['name']}  ({p['path']})" for colour, p in zip(COLOURS, layer["rgb"])]
                             + [self.said(main, layer)[0] if layer["visible"] else "Not on screen: press its name to see it"])
        if not layer["visible"]:                   # (a file on the web, or a slow drive: read when it is shown)
            known = self.projection(layer["path"], read=False)
            return "\n".join([layer["path"], "Not on screen: press its name to see it"]
                             + (["Projection: " + known] if known else []))
        return "\n".join(t for t in (layer["path"], self.said(main, layer)[0],
                                     "Projection: " + (self.projection(layer["path"]) or "…"),
                                     "The image's: " + (self.projection(main) or "…")) if t)

    def said(self, main, layer):
        """What the window says of a layer: (text, True drawn / False not / None not yet)."""
        if not layer["visible"]:
            return "hidden", None
        return self._said.get((VL.norm(main), VL.layer_key(layer)), ("", None))

    def names(self, main):
        """{layer key: what it is called}: its file name, with a folder where two of them, or the image, have the same; of
        a composite its three bands."""
        layers = self.layers(main)
        files = [x["path"] for x in VL.of_files(layers)]
        of = dict(zip(files, VL.short_names(files + [main]) if files else ()))
        return {VL.layer_key(x): of[x["path"]] if "path" in x else "RGB: " + VL.in_a_line([p["name"] for p in x["rgb"]])
                for x in layers}

    # ---------------- composites: red, green and blue of several files ----------------
    def bands_here(self, main):
        """What red, green and blue can be of: [(name, path, band), ...], of the image and of the files over it. Of a
        file not read yet the first band only (look_up_bands)."""
        files, out = [main] + [x["path"] for x in VL.of_files(self.layers(main))], []
        for name, path in zip(VL.tell_apart(files), files):
            bands = self._bands_of.get(VL.norm(path)) or [None]
            out += [(f"{name} {b or i + 1}" if b or len(bands) > 1 else name, path, i) for i, b in enumerate(bands)]
        return out

    def knows_bands(self, path):
        return VL.norm(path) in self._bands_of

    def look_up_bands(self, main, then):
        """`then`() when the bands of all the files here are known: their headers are read, once."""
        want = [x for x in [{"path": main}] + VL.of_files(self.layers(main)) if VL.norm(x["path"]) not in self._bands_of]

        def done(paths):
            self.read_elsewhere([p for p in paths if p])
            then()
        if want:                                   # (not in the threads that draw: a server may let them wait)
            self.in_thread(lambda: _each(want, lambda x: self._look_at_bands(main, x)), done, apart=True)
        else:
            then()

    def _look_at_bands(self, main, x):
        """(thread) The bands of a file here, kept. Returns where it was found, None when it cannot be read."""
        path = VL.find_file(x, main)
        try:
            n, names = CF.file_band_count(path), getattr(CF._probe(path), "band_names", None) or []
            if n == 1:                             # (its file's name tells it, but of a camera's: IMG_0113_4 is "Red edge")
                names = [VL.camera_band(path)]
            self._bands_of[VL.norm(x["path"])] = (list(names) + [None] * n)[:n]
            return path
        except Exception:                          # (gone, or a server that does not answer: asked again next time)
            logging.info("[layers] the bands of %s were not read", x["path"], exc_info=True)

    def compose(self, viewer, main, rgb=None):
        """A composite over an image: rgb = [(name, path, band), ...], or None for a first guess. It is on screen alone,
        and its Stretch window is opened, where its bands are chosen. Cancel there takes it off again, and so does going
        on to something else before it is drawn."""
        self._leave()
        was, active = list(self.layers(main)), self._active.get(VL.norm(main))
        shown = [x for x in was if x["visible"]]
        if not rgb:                                # (the image is on screen: its header was read)
            def read(*files):
                self.wait_for(lambda: [self._look_at_bands(main, x) for x in files if not self.knows_bands(x["path"])])
            read({"path": main})
            if VL.camera_band(main):               # (photos of one band each, beside this one)
                read(*(x for x in VL.of_files(self.layers(main)) if not x["path"].lower().endswith(".cogref")))
            rgb = VL.natural(self.bands_here(main))
        new = VL.new_composite(rgb, main)
        key = VL.layer_key(new)
        self.store().put(main, [new] + was)

        def back():
            if self.layer(main, key) is not new:   # (taken off by hand meanwhile)
                return
            if new["visible"]:                     # (else another one was chosen since: that stays)
                for x in shown:
                    x["visible"] = True
                self._active[VL.norm(main)] = active
            self.store().put(main, [x for x in self.layers(main) if x is not new])
            self._changed(main)
            self.refresh(main)

        def cannot(why):
            name = self.names(main).get(key)
            back()
            if why:
                QtWidgets.QMessageBox.information(self.tab, "Layers", f"{name} cannot be shown: {why.split(': ', 1)[-1]}.")
        self.on_screen_then(viewer, main, key, lambda: LayerLook(self, viewer, main, key).open_window(back), cannot)

    def others(self, main):
        """The other images of the project that have layers; also of a project that was moved, whose lists follow when
        their images are opened (adopt)."""
        return [fp for fp in self.store().images() if VL.norm(fp) != VL.norm(main)
                and (self.tab.get_root_by_filepath(fp) is not None or not os.path.exists(fp))]

    def compose_everywhere(self, main, x):
        """The composite `x` of an image over the other images whose layers have the same bands, with its stretch.
        Returns the images that do not have them."""
        files = lambda fp: [fp] + [y["path"] for y in VL.of_files(self.layers(fp))]
        without = []
        for fp in self.others(main):
            rgb = VL.same_bands(x["rgb"], files(main), files(fp))
            if rgb is None:
                without.append(fp)
                continue
            new = VL.new_composite(rgb, fp)
            old = next((y for y in self.layers(fp) if VL.same_rgb(y, new)), None)
            if old is None:
                self.store().put(fp, [new] + self.layers(fp))
            else:
                new = old
            for k in ("bands", "stretch"):
                new.pop(k, None)
                if x.get(k):
                    new[k] = json.loads(json.dumps(x[k]))
            for y in self.layers(fp):
                y["visible"] = y is new
            self._active[VL.norm(fp)] = VL.layer_key(new)
            self._changed(fp, soon=True)
            self.refresh(fp)
        return without

    # ---------------- the active one, and how it is drawn ----------------
    def active(self, main):
        """The layer the stretch and the bands of a viewer act on: the one the user chose, else the one on top. None:
        the image itself, chosen or without a layer shown."""
        shown = [x for x in self.layers(main) if x["visible"]]
        key = self._active.get(VL.norm(main)) if main else ""
        if key == "" or not shown:
            return None
        return next((x for x in shown if VL.layer_key(x) == key), shown[0])

    def activate(self, main, key):
        """`key`: of a layer; None for the image itself."""
        if self._active.get(VL.norm(main)) != (key or ""):
            self._active[VL.norm(main)] = key or ""
            self._tell.start()

    def set_look(self, main, key, quick=False, **look):
        """The bands (bands=[...] or None: those of its file) or the stretch of the bands shown (stretch={...} or None:
        the usual one) of a layer on this image; what a composite is made of (rgb=[...]). `quick`: a slider still moves."""
        x = next((x for x in self.layers(main) if VL.layer_key(x) == key), None)
        if x is None:
            return
        if "rgb" in look:
            if not VL.same_rgb(look, x):
                x.pop("stretch", None)             # (it was of other bands)
            x["rgb"] = look["rgb"]
        if "bands" in look:
            x.pop("bands", None)
            if look["bands"]:
                x["bands"] = [int(b) for b in look["bands"]]
        if "stretch" in look:
            kept, at = dict(x.get("stretch") or {}), VL.look_key(x.get("bands"))
            kept.pop(at, None)
            if look["stretch"]:
                kept[at] = look["stretch"]
            x.pop("stretch", None)
            if kept:
                x["stretch"] = kept
        self.look_changed(main, x, quick)

    def set_align(self, main, key, align):
        """Give a layer its own place on this image (layer_align.py). None: where its georeference has it."""
        x = self.layer(main, key)
        if x is None:
            return
        x.pop("align", None)
        if align:
            x["align"] = align
        self._changed(main, soon=True)
        for v in self._viewers(main):
            for y in self.layers(main):            # (the composites of it lie where it lies)
                if y["visible"] and (y is x or key in [VL.norm(p["path"]) for p in y.get("rgb") or ()]):
                    self._ask(v, main, y)

    def look_changed(self, main, layer, quick=False):
        """The look of a layer in the list was changed: draw it so."""
        self._changed(main, soon=True, tell=not quick)
        for v in self._viewers(main):
            if layer["visible"]:
                self._ask(v, main, layer, quick=quick)

    # ---------------- drawing them ----------------
    def _viewers(self, main=None):
        return [v for v in self.tab._tab_viewers()
                if main is None or VL.norm(image_of(v) or "") == VL.norm(main)]

    def on_screen(self):
        """The images the viewers show, in their order."""
        return list(OrderedDict.fromkeys(fp for fp in map(image_of, self._viewers()) if fp))

    def refresh(self, main=None):
        """Draw the layers of an image again (None: of all on screen)."""
        for v in self._viewers(main):
            self.show_in(v)

    def show_in(self, viewer):
        """Draw the layers of the image in a viewer, as its list says now."""
        if viewer is None or sip.isdeleted(viewer) or getattr(viewer, "_image", None) is None:
            return
        main = image_of(viewer)
        layers = {VL.layer_key(x): x for x in self.layers(main) if x["visible"]}
        for key in [k for k in viewer.layer_items if k not in layers]:
            viewer.remove_layer_item(key)
        for at in [at for at in self._jobs if at[0] == id(viewer) and at[1] not in layers]:
            self._jobs.pop(at).stop.set()
        self._stack(viewer, layers)
        for layer in layers.values():
            self._ask(viewer, main, layer)
        self._tell.start()

    def _restack(self, main):
        for v in self._viewers(main):
            self._stack(v, {VL.layer_key(x): x for x in self.layers(main) if x["visible"]})

    @staticmethod
    def _stack(viewer, layers):
        """Order and opacity of the pictures in a viewer."""
        for i, (key, layer) in enumerate(layers.items()):
            item = viewer.layer_items.get(key)
            if item is not None:
                item.setZValue(Z_TOP - (Z_TOP - Z_LOW) * i / len(layers))
                item.setOpacity(layer["opacity"])

    def file_look_changed(self, path):
        """The bands or the stretch an image is shown with changed (perhaps): the
        layers made of its file follow, when the slider rests."""
        if path and self.store():
            self._looks.add(VL.norm(path))
            self._look_again.start()

    def _follow_looks(self):
        looks, self._looks = self._looks, set()
        for v in self._viewers():
            for x in self.layers(image_of(v)):
                if x["visible"] and looks & {VL.norm(p["path"]) for p in x.get("rgb") or [x]}:
                    self._ask(v, image_of(v), x)

    # ---------------- in threads ----------------
    def _ask(self, viewer, main, layer, quick=None):
        """`quick`: not None when only the look of the layer changed. What is being read for it is of use then, and the
        layer is asked for again when that is done."""
        at = (id(viewer), VL.layer_key(layer))
        old, item = self._jobs.get(at), viewer.layer_items.get(at[1])
        if old is not None:
            if quick is not None:
                old.again = "quick" if quick else "whole"
                return
            old.stop.set()
        job = self._jobs[at] = self._job(viewer, main, layer, bool(quick))
        job.part = item.part if item is not None else None
        if item is None and not self._at_once(viewer, job):
            self._say(job, "reading…", None)
        if quick and self._known(job):
            self._on_back(job)
        else:
            self._submit(job, self._look_up)

    def _job(self, viewer, main, layer, quick=False):
        job = _Job(viewer, main, dict(layer), quick)
        job.folder = self._folder
        job.shown = sum(1 for x in self.layers(main) if x["visible"])
        if "rgb" in layer:                         # (each band is read as a layer is, and lies where its file does)
            job.parts = [self._job(viewer, main, dict(
                {k: x[k] for k in ("path", "rel", "align") if x.get(k)}, bands=[p["band"]])) for p in layer["rgb"]
                for x in [self.layer(main, VL.norm(p["path"])) or p]]
            for p in job.parts:
                p.colour = True
        return job

    def _known(self, job):
        """Put into a job what was found of its file before, or of the files of a composite. Was it?"""
        jobs = job.parts or [job]
        found = [self._found.get((VL.norm(j.main), j.layer_key)) for j in jobs]
        if None in found:
            return False
        for j, f in zip(jobs, found):
            j.__dict__.update(f)
        return True

    def _at_once(self, viewer, job):
        """Put a layer on screen as it was there last, from memory, so that going from one to another is not waited for.
        Whether its file is still the same is looked up meanwhile. Returns whether it was there."""
        was = self._job(viewer, job.main, job.layer)
        if not self._known(was):
            return False
        try:
            self._plan(was)
            drawn = self._kept.get(was.key)
            if drawn is None:
                return False
            self._put(viewer, was, drawn)
        except Exception:
            logging.info("[layers] %s was not shown from memory", was.name, exc_info=True)
            return False
        self._say(was, drawn.text, "loose" if drawn.how == "loose" else True)
        return True

    def _submit(self, job, work):
        back = self._back

        def run():
            if not job.stop.is_set():
                try:
                    work(job)
                except VL.LayerError as e:
                    job.error = str(e)
                except Exception as e:
                    logging.exception("[layers] %s over %s", job.name, job.main)
                    job.error = f"it could not be drawn ({e or e.__class__.__name__})"
            try:
                back.emit(job)
            except RuntimeError:                   # the tab was closed meanwhile
                pass
        try:
            self._pool.submit(run)
        except RuntimeError:                       # closing
            logging.debug("[layers] no thread left for %s", job.name)

    def _look_up(self, job):
        """(thread) _find, of each file of a composite."""
        _each(job.parts or [job], self._find)

    @staticmethod
    def _find(job):
        """(thread) The file, and what its header says."""
        path = VL.find_file(job.layer, job.main)
        if path is None:
            raise VL.LayerError(f"the file was not found ({job.layer['path']})")
        if path.lower().endswith(".cogref") and CF._probe(path) is None:
            from .raster_reader import last_probe_error
            raise VL.LayerError(last_probe_error(path) or "the remote image cannot be opened")
        on_map = [fp for fp in (job.main, path) if VL.georef(fp)[0] is not None]
        if len(on_map) < 2:                        # a raw frame, or an image without a place
            job.dsm = dsm_for(job.folder, on_map[0] if on_map else None)
            if job.dsm is not None and CF._DSM_HINT is None:
                CF.set_dsm_hint(job.dsm)           # (frames that tell only their GPS altitude)
        job.is_frame = job.dsm is not None and on_map == [job.main]
        job.mtime, job.n_bands = CF._mtime(path), CF.file_band_count(path)
        job.path = path

    def lay(self, job):
        """(interface) What the place of a layer that was found is made of: the .ax of the image under it, the alignment
        of the two, the layer's own. Returns the size of the image's file."""
        ax, w, h = self.tab._align_raw_info(job.main)
        job.ax, own = ax, job.layer.get("align")
        nudge = bool(own and own.get("nudge"))     # (moved over the DSM it lies on)
        job.chain = None if own and not nudge else self.tab._aligned_chain(job.main, job.path)
        if job.chain is not None or own and not nudge:
            job.dsm, job.is_frame = None, False
        job.own = None if nudge and job.dsm is None else own
        job.is_image = self.tab.get_root_by_filepath(job.path) is not None
        return w, h

    def _plan(self, job):
        """(interface) How it is drawn: where it lies, and the look of the file."""
        if job.parts:
            for p in job.parts:
                self._plan(p)
            own = job.layer.get("bands")
            job.ax, job.is_frame = job.parts[0].ax, all(p.is_frame for p in job.parts)
            job.bands, job.n_bands, job.nodata = VL.shown_bands(3, own), 3, ()
            job.stretch = (job.layer.get("stretch") or {}).get(VL.look_key(own))
            job.data_key = tuple((p.data_key, p.bands[0], _plain(p.own) if p.is_frame else None)
                                 for p in job.parts) + (job.layer_key,)
            job.key = (repr((job.bands, job.stretch)), job.quick) + job.data_key
            return
        self._found[(VL.norm(job.main), job.layer_key)] = {k: job.__dict__.get(k) for k in (
            "path", "mtime", "n_bands", "is_frame", "dsm")}
        w, h = self.lay(job)
        ax = job.ax
        job.max_pixels = pixels_each(job.shown, VL.FRAME_PIXELS if job.is_frame else VL.MAX_PIXELS)
        if not job.is_image:
            self._open.add(job.path)
            self._rest.start()
        look = self._look(job)
        if job.colour and job.bands != job.layer["bands"]:
            raise VL.LayerError(f"{os.path.basename(job.path)} has no band {job.layer['bands'][0] + 1}"
                                + (" on the DSM, only its colours" if job.is_frame else ""))
        # (the picture of all of it and the fine one of a part are of the same values when this is the same; a raw
        # frame moved over the DSM is not laid on it again)
        job.data_key = (VL.norm(job.path), job.mtime, VL.norm(job.main), repr(G.frame_plan(ax, w, h)),
                        _plain([None if job.is_frame else job.own, job.chain, job.dsm]),
                        None if job.is_frame or job.n_bands <= VL.KEEP_BANDS else tuple(job.bands),
                        repr(job.nodata), job.max_pixels, job.layer_key)
        job.key = (repr(look), job.quick, _plain(job.own) if job.is_frame else None) + job.data_key

    def _look(self, job):
        """The bands and the stretch the file is drawn with: the layer's own when it was given some here; else those of
        its own window for an image of this project, and those a window opening it would have for another file. When its
        .ax changes the VALUES (band math, histogram matching, a classification ...) its window's limits say nothing of
        the file's: the first bands, 0.5-99.5 %."""
        from . import canopy_finder_dialog as D
        tab, path, ax, own = self.tab, job.path, {}, job.layer.get("bands")
        job.stretch = (job.layer.get("stretch") or {}).get(VL.look_key(own))
        if job.is_frame:                           # (its values are the colours of its picture)
            job.n_bands, job.nodata = 3, ()
            job.bands, job.ask = VL.shown_bands(3, own), None
            if not job.stretch:
                job.ask = lambda values, ok: ([0.0] * values.shape[2], [255.0] * values.shape[2])
            return job.bands, job.stretch
        if job.is_image:
            ax = tab._get_cached_ax(path) or {}
        job.bands, job.ask, stretch = VL.shown_bands(job.n_bands, own), None, None
        job.nodata = tuple(tab.effective_nodata_values(path, ax) or ())
        values = {k: v for k, v in ax.items() if k not in ("nodata_values", "nodata_expression", "nodata_expressions",
                                                           "mask_polygon")}
        if not CF._pixel_steps(values):
            try:
                if not own:
                    job.bands = VL.shown_bands(job.n_bands, D.display_bands(tab, path, ax, job.n_bands))
                if not job.stretch and not job.colour:             # (three colours have one stretch, the composite's)
                    stretch = D.display_look(tab, path, ax, job.n_bands)
                    plan, frames = D.display_limits_plan(tab, path, ax, job.bands), self._frames
                    plan["ax"] = {}                # (the file's own values are drawn)
                    job.ask = lambda values, ok: D.display_limits_solve(plan, tab, frames, (values, ok))
            except Exception:
                logging.info("[layers] the look of %s was not read", path, exc_info=True)
        return job.bands, job.stretch or stretch, job.nodata

    def values_of(self, of, stop=None):
        """(any thread) The values of a layer over the image, those kept or read now (None: stopped). `of`: its _Job,
        or its _Drawn. Raises viewer_layers.LayerError. (A raw frame that was moved by hand: laid_values.)"""
        with self._values_lock:
            s = self._values.get(of.data_key)
            if s is not None:
                self._values.move_to_end(of.data_key)
                return s
        if of.parts:
            s = self._together(of, lambda p: self.laid_values(p, stop))
        elif of.is_frame:
            s = VL.sample_frame(of.main, of.ax, of.path, of.dsm, max_pixels=of.max_pixels, cancel=stop)
        else:
            s = VL.sample(self._placed(of), of.path, bands=of.bands, nodata=of.nodata, max_pixels=of.max_pixels, cancel=stop)
        if s is not None:
            with self._values_lock:
                self._values[of.data_key] = s
                size = sum(x.bytes for x in self._values.values())
                while size > KEEP_VALUES and len(self._values) > 1:
                    size -= self._values.popitem(last=False)[1].bytes
        return s

    @staticmethod
    def _by_hand(of, s):
        """(any thread) The values `s` of a layer where it lies now: a raw frame moved by hand is not laid on the DSM
        again for that."""
        return s.moved(of.own, of.ax, VL._file_wh(of.main)) if s is not None and of.is_frame and of.own else s

    def laid_values(self, of, stop=None):
        """(any thread) values_of(), where the layer lies."""
        return self._by_hand(of, self.values_of(of, stop))

    @staticmethod
    def _placed(of):
        """(any thread) Where a file lies; looked up when it is first asked for."""
        if of.placement is None:
            of.placement = VL.place(of.main, of.ax, of.path, chain=of.chain, dsm=of.dsm, own=of.own)
        return of.placement

    @staticmethod
    def _together(of, read):
        """(any thread) The values of a composite, of those `read`(one of its parts) gives; None when it was stopped."""
        files = {}                                 # (two bands of a small file: read once)
        for p in of.parts:
            files.setdefault(p.path, {})[p.data_key] = p
        got = {}
        # (those of one file after one another: its tiles, with all the bands in them, are in memory then)
        for one in _each(files.values(), lambda parts: [(key, read(p)) for key, p in parts.items()]):
            got.update(one)
        if any(s is None for s in got.values()):
            return None
        return VL.composite([(got[p.data_key], p.bands[0]) for p in of.parts])

    def values_beside(self, viewer, main, colour):
        """(interface) The values of one more band of the files here, read as those of a composite are; waited for while
        the windows go on being drawn."""
        job, = self._job(viewer, main, {"id": "", "rgb": [colour]}).parts
        self.wait_for(lambda: self._find(job))
        self._plan(job)
        return self.wait_for(lambda: self.laid_values(job))

    # ---------------- what they hold under the mouse (Inspect) ----------------
    def inspected(self, viewer, at, payload, hover):
        """What Inspect says of a place of the scene, with the layers shown there: payload["layers"] is [(name, band
        names, values, are they exact)], the top one first.

        They come from the pictures in memory, so they keep up with the mouse: of a picture that has not all of the
        file's pixels, those of a pixel near by. After a click each file is read there, in a thread, and it is told
        again (pixel_clicked), and beside the mouse."""
        under, seen = [], []
        for key, name in self.names(image_of(viewer)).items():
            item = viewer.layer_items.get(key)
            if item is None or item.base is None or item.base.placement is None:
                continue
            p = item.sceneTransform().inverted()[0].map(at)
            if not item.boundingRect().contains(p):
                continue
            rgb = [c["name"] for c in (self.layer(image_of(viewer), key) or {}).get("rgb") or ()]
            under.append((name, item.base, p.x(), p.y(), rgb))
            told = self._in_memory(item, p, rgb)
            if told is not None:
                seen.append((name,) + told)
        payload = dict(payload, layers=seen)
        self._asked = asked = None if hover else (weakref.ref(viewer), QtCore.QPointF(at), payload)
        if hover or not under:
            return payload
        tab, back = self.tab, self._done

        def read():
            from .layer_values import pixel
            told = []

            def of_its_files(d, x, y, rgb):        # (a composite: each band where its file has it)
                v = _each(d.parts, lambda p: self._placed(p).to_layer and pixel(tab, p.path, {}, p.placement, x, y, p.bands, 1))
                return (rgb, [w[1][0] if w else float("nan") for w in v]) if any(v) else None
            for (name, d, x, y, rgb) in under:
                try:
                    if d.parts:
                        told.append((name,) + ((of_its_files(d, x, y, rgb) or ((), ())) + (True,)))
                        continue
                    is_image = tab.get_root_by_filepath(d.path) is not None
                    v = pixel(tab, d.path, (tab._load_ax_mods(d.path) or {}) if is_image else {}, d.placement, x, y,
                              d.bands) if d.placement.to_layer is not None else None
                    told.append((name,) + (v + (True,) if v is not None else next((s[1:] for s in seen if s[0] == name),
                                                                                  ((), (), True))))
                except Exception as e:
                    logging.info("[layers] %s was not read under the mouse", d.path or name, exc_info=True)
                    told.append((name, (), (), str(e) or e.__class__.__name__))
            try:
                back.emit(self._read_there, (asked, told))
            except RuntimeError:                   # the tab was closed meanwhile
                pass
        threading.Thread(target=read, name="canopie-layers-inspect", daemon=True).start()
        self.read_elsewhere(p.path for u in under for p in u[1].parts or [u[1]])
        return payload

    def _in_memory(self, item, p, rgb=None):
        """(band names, values, are they those of the file's own pixel) of the picture of a layer at a place, or None."""
        from .band_layout import file_band_names
        from .nodata import band_mask, rules_from_values
        d = item.part if item.part is not None and item.part.sampled is not None and item.part.box.contains(p) else item.base
        if d.parts and any(q.is_frame for q in d.parts):          # (its picture has the colours of a frame, not its values)
            return None
        s = d.sampled
        if s is None:
            with self._values_lock:
                s = self._values.get(d.data_key)
            s = self._by_hand(d, s)
        got = s.at(p.x(), p.y()) if s is not None else None
        if got is None:
            return None
        use = [i for i, b in enumerate(s.bands) if b in d.bands or s.alpha is None or d.parts and i != s.alpha]
        v, rules = [float(got[0][i]) for i in use], rules_from_values(s.nodata)
        names = rgb or file_band_names(max(d.n_bands, 1 + max(s.bands)))
        if (d.is_frame or d.parts) and not got[0][s.alpha]:        # (ground the camera did not see)
            return None
        for i, b in enumerate(use):
            if rules and band_mask(np.float32([[v[i]]]), s.bands[b], rules)[0, 0]:
                v[i] = float("nan")
        return [names[s.bands[b]] for b in use], v, got[1]

    def _read_there(self, asked, told):
        """(interface) The files were read where Inspect was clicked."""
        viewer, now = asked[0](), self._asked
        if now is None or now[1] is not asked[1] or viewer is None or sip.isdeleted(viewer):
            return                                 # (clicked elsewhere since)
        payload = dict(now[2], layers=told)        # (the image's own values may have come first: inspected_again)
        self._asked = (asked[0], asked[1], payload)
        viewer.pixel_clicked.emit(asked[1], payload)
        if viewer.underMouse():
            QtWidgets.QToolTip.showText(QtGui.QCursor.pos(), inspect_table(os.path.basename(image_of(viewer) or ""), payload),
                                        viewer, QtCore.QRect(), 20000)

    def inspected_again(self, viewer, payload):
        """The image's own values came later (a remote one): with what was told of the layers at that click."""
        if self._asked is None or self._asked[0]() is not viewer or self._asked[2].get("pixel") != payload.get("pixel"):
            return payload
        payload = dict(payload, layers=self._asked[2]["layers"])
        self._asked = (self._asked[0], self._asked[1], payload)
        return payload

    def read_elsewhere(self, paths):
        """(interface) These files, no images of the tab, are read by an export, or for Inspect: they are closed too when
        nothing was read for a while."""
        self._open.update(p for p in paths if self.tab.get_root_by_filepath(p) is None)
        if self._open:
            self._rest.start()

    def in_thread(self, work, then, apart=False):
        """`then`(what `work`() returned) in the interface. `apart`: in a thread of its own, not one of those that draw."""
        def run():
            try:
                self._done.emit(then, (work(),))
            except RuntimeError:                   # the tab was closed meanwhile
                pass
        if apart:
            threading.Thread(target=run, name="canopie-layers-apart", daemon=True).start()
        else:
            self._start(run)

    @staticmethod
    def wait_for(work, dialog=None):
        """(interface) `work`() in a thread of its own, waited for while the windows go on being drawn. Clicks and keys
        are held back, but for a modal `dialog` that is shown meanwhile."""
        out = {}

        def run():
            try:
                out["back"] = work()
            except Exception as e:
                out["error"] = e
        thread = threading.Thread(target=run, name="canopie-layers-wait", daemon=True)
        thread.start()
        thread.join(0.1)                           # (most of what is asked is done by then)
        if thread.is_alive():
            loop, look = QtCore.QEventLoop(), QtCore.QTimer(interval=20)
            look.timeout.connect(lambda: thread.is_alive() or loop.quit())
            look.start()
            loop.exec_(QtCore.QEventLoop.ExcludeUserInputEvents if dialog is None else QtCore.QEventLoop.AllEvents)
            del look, loop                         # (here: an error keeps what is in this function, and a timer that goes
        if "error" in out:                         # on and is then cleared away by another thread crashes the program)
            raise out["error"]
        return out.get("back")

    def _read(self, job):
        """(thread) The picture, and that of the part on screen with the same look."""
        stop, part = job.stop.is_set, job.part
        s = self.laid_values(job, stop)
        if s is None:
            return
        job.limits, job.range = s.limits(job.bands, job.ask, job.stretch), s.range(job.bands)
        job.placement, job.whole_numbers = s.placement, s.arr.dtype.kind in "iub"
        pic = s.picture(job.bands, job.limits, _quick_step(s.arr.shape) if job.quick else 1, stop)
        if part is not None and part.data_key == job.data_key and not stop():
            try:
                fine = part.sampled.picture(job.bands, job.limits,
                                            _quick_step(part.sampled.arr.shape) if job.quick else 1, stop)
                if fine is not None:
                    job.part_image, job.part_pic = _to_qimage(fine), fine
            except VL.LayerError:                  # (nothing to see in that part)
                pass
        if pic is not None:
            job.image, job.pic = _to_qimage(pic), pic

    def _on_back(self, job):
        """(interface) A thread is done with a job."""
        viewer = job.viewer()
        gone = viewer is None or sip.isdeleted(viewer)
        if gone or self._jobs.get((id(viewer), job.layer_key)) is not job \
                or VL.norm(image_of(viewer) or "") != VL.norm(job.main):
            self._jobs = {at: j for at, j in self._jobs.items() if j is not job}
            return
        try:
            if job.error is None and job.key is None:
                self._plan(job)
                if job.key not in self._kept:
                    self._submit(job, self._read)
                    return
            del self._jobs[(id(viewer), job.layer_key)]
            if job.error is None:
                drawn = self._kept.get(job.key)
                if job.image is not None:
                    drawn = _Drawn(job.image, job.pic, job)
                    if not job.quick:
                        self._kept[job.key] = drawn
                part = _Drawn(job.part_image, job.part_pic, job, job.part.sampled) if job.part_image is not None else None
                self._put(viewer, job, drawn, part)
                if not job.quick:
                    self._kept.move_to_end(job.key)
                    self._forget_oldest()
                    self._say(job, drawn.text, "loose" if drawn.how == "loose" else True)
        except VL.LayerError as e:
            job.error = str(e)
        except Exception as e:
            logging.exception("[layers] %s over %s", job.name, job.main)
            job.error = f"it could not be drawn ({e})"
        if job.error is not None:
            self._jobs.pop((id(viewer), job.layer_key), None)
            viewer.remove_layer_item(job.layer_key)
            self._say(job, "not drawn: " + job.error, False)
        if job.again:
            layer = next((x for x in self.layers(job.main) if VL.layer_key(x) == job.layer_key and x["visible"]), None)
            if layer is not None:
                self._ask(viewer, job.main, layer, quick=job.again == "quick")

    def _forget_oldest(self):
        weight = lambda d: d.bytes + (d.last_part.bytes + d.last_part.sampled.bytes if d.last_part is not None else 0)
        size = sum(map(weight, self._kept.values()))
        while size > KEEP_BYTES and len(self._kept) > 1:
            size -= weight(self._kept.popitem(last=False)[1])

    def _put(self, viewer, job, drawn, part=None):
        """The picture into the scene, on its place."""
        item = viewer.layer_items.get(job.layer_key)
        new = item is None
        if new:
            item = LayerItem()
        # (a part asked for with the look before this one, in the time this took: it is asked for again)
        if part is not None:
            drawn.last_part = part
        item.show_pictures(drawn, drawn.last_part)
        T = self.frame_to_scene(viewer, drawn.frame)
        if item.transform() != T:
            item.setTransform(T)
        if new:
            viewer.add_layer_item(job.layer_key, item)
        self._stack(viewer, {VL.layer_key(x): x for x in self.layers(job.main) if x["visible"]})
        if self.hand is not None and (self.hand.viewer, self.hand.key) == (viewer, job.layer_key):
            self.hand.drawn()
        self.view_moved(viewer)

    @staticmethod
    def frame_to_scene(viewer, frame):
        """The frame (W, H) -- the image after its .ax -- to the pixmap on screen, which may be a reduced one."""
        pm = viewer._image.pixmap()
        return QtGui.QTransform.fromScale(pm.width() / float(frame[0]), pm.height() / float(frame[1])) \
            * viewer._image.sceneTransform()

    # ---------------- the part on screen, as fine as the screen ----------------
    def view_moved(self, viewer):
        """Another part of the image is on screen, or in another size (perhaps)."""
        self._moved.add(viewer)
        self._sharp.start()

    def _sharpen_moved(self):
        moved, self._moved = list(self._moved), weakref.WeakSet()
        for v in moved:
            if not sip.isdeleted(v):
                self._sharpen(v)

    def _sharpen(self, viewer):
        """Read the part on screen of each layer whose picture is coarser than the screen and its file."""
        port = viewer.viewport()
        for key, item in list(viewer.layer_items.items()):
            old = self._parts.pop((id(viewer), key), None)
            if old is not None:
                old.set()
            base, part = getattr(item, "base", None), getattr(item, "part", None)
            if base is None or base.is_frame or base.quick:
                continue                           # (a frame on the DSM; one whose slider moves)
            to_view = item.sceneTransform() * viewer.transform()
            zoom = math.hypot(to_view.m11(), to_view.m12()) * port.devicePixelRatioF()       # screen pixels for one of the frame
            x0, y0, x1, y1 = item.seen_in(viewer)
            want = QtCore.QRectF(x0, y0, x1 - x0, y1 - y0).intersected(base.box)
            if want.isEmpty() or base.whole_detail or base.fine * zoom <= COARSE:
                if part is not None:
                    item.show_pictures(base)
                continue
            had = next((p for p in (part, base.last_part) if p is not None and p.key == base.key and p.box.contains(want)
                        and (p.whole_detail or p.fine * zoom <= COARSE)), None)
            if had is not None:
                if had is not part:
                    item.show_pictures(base, had)
                continue
            more = AROUND * max(want.width(), want.height())
            box = want.adjusted(-more, -more, more, more).intersected(base.box)
            stop = self._parts[(id(viewer), key)] = threading.Event()
            self._start(self._read_part, weakref.ref(viewer), key, base, box, 1.0 / zoom, stop)

    def _start(self, work, *a):
        try:
            self._pool.submit(work, *a)
        except RuntimeError:                       # closing
            logging.debug("[layers] no thread left")

    def _read_part(self, viewer, key, base, box, step, stop):
        """(thread)"""
        image = pic = s = None
        try:
            seen = box.left(), box.top(), box.right(), box.bottom()

            def there(of):
                if of.is_frame:                    # (of a composite: it was read once, as fine as it gets)
                    s = self.laid_values(of, stop.is_set)
                    return s and s.within(seen)
                return VL.sample(self._placed(of), of.path, bands=of.bands, nodata=of.nodata, box=seen, step=step,
                                 max_pixels=VL.FRAME_PIXELS, cancel=stop.is_set)
            if not stop.is_set():
                s = self._together(base, there) if base.parts else there(base)
            if s is not None:
                pic = s.picture(base.bands, base.limits, stop=stop.is_set)
            if pic is not None:
                image = _to_qimage(pic)
        except VL.LayerError as e:                 # (nothing of it there)
            logging.debug("[layers] part of %s: %s", base.path, e)
        except Exception:
            logging.info("[layers] part of %s was not read", base.path, exc_info=True)
        try:
            self._done.emit(self._put_part, (viewer, key, base, stop, image, pic, s, step))
        except RuntimeError:                       # the tab was closed meanwhile
            pass

    def _on_done(self, do, what):
        do(*what)

    def _put_part(self, viewer, key, base, stop, image, pic, s, step):
        viewer = viewer()
        if viewer is None or sip.isdeleted(viewer) or self._parts.get((id(viewer), key)) is not stop:
            return
        del self._parts[(id(viewer), key)]
        item = viewer.layer_items.get(key)
        if image is None or item is None:
            return
        if item.base is base:
            base.last_part = _Drawn(image, pic, base, s)
            # (all that was asked for: a small move of the view reads nothing again, zooming in does)
            base.last_part.fine = min(base.last_part.fine, 1.1 * step)
            item.show_pictures(base, base.last_part)
            self._forget_oldest()
        else:                                      # drawn otherwise since
            self.view_moved(viewer)

    def _let_go(self):
        """Nothing was read for a while: close the files that are no images of the tab, so that they can be replaced
        while CanoPie is open. (One on the web stays open: to open it again takes its time.)"""
        if self._jobs or self._parts:
            self._rest.start()
            return
        paths, self._open = self._open, set()
        for path in paths:
            if path.lower().endswith(".cogref"):
                self._open.add(path)
            else:
                release_reader(path)

    # ---------------- telling ----------------
    def _say(self, job, text, drawn):
        at = (VL.norm(job.main), job.layer_key)
        self._said[at] = (text, drawn)
        if drawn is True:
            self._new.pop(at, None)
        self._tell.start()

    def _told(self):
        self.changed.emit()
        for v in self._viewers():
            self._list_over(v)
            self._aim_bars(v)
            zb = getattr(v, "_zoombar", None)
            if zb is not None and hasattr(zb, "sync_layers_button"):
                zb.sync_layers_button()
        # those just added that are not drawn, or not in their place: said once, when all of them that are on screen
        # are done (of the others when they are first shown; not of one taken off since)
        mains = {VL.norm(fp): fp for fp in self.on_screen()}
        lists = {(at, VL.layer_key(x)): x["visible"] for at, fp in mains.items() for x in self.layers(fp)}
        self._new = {at: name for at, name in self._new.items() if at in lists or at[0] not in mains}
        new = {at: self._said.get(at, ("", None)) for at in self._new if lists.get(at)}
        self._go_on()
        if new and not any(drawn is None for _t, drawn in new.values()):
            names = self._new
            self._new = {at: name for at, name in names.items() if at not in new}
            lines = [f"{names[at]}: {text}" for at, (text, drawn) in new.items() if not drawn]
            loose = {at: names[at] for at, (_t, drawn) in new.items() if drawn == "loose"}
            if lines:
                QtWidgets.QMessageBox.information(self.tab, "Layers", "Added to the layers, but not on screen:\n\n"
                                                  + "\n".join(lines))
            if loose:
                self._offer(loose)

    def on_screen_then(self, viewer, main, key, do, cannot=None):
        """`do`() with a layer that is on screen; one that is not is chosen first, and waited for. `cannot`(why) when it
        is not drawn."""
        self._leave()
        if getattr(viewer.layer_items.get(key), "base", None) is not None:
            do()
            return
        self._new.pop((VL.norm(main), key), None)  # (nothing is asked about it: the user said what to do)
        self._waiting = (viewer, main, key, do, cannot, self.tab._load_token)
        self.select(main, key)

    def _leave(self):
        """What was waited for is not wanted any more: `cannot`(""), without a word to the user."""
        waiting, self._waiting = self._waiting, None
        if waiting is not None and waiting[4] is not None:
            waiting[4]("")

    def _go_on(self):
        if self._waiting is None:
            return
        viewer, main, key, do, cannot, load = self._waiting
        x, (text, drawn) = self.layer(main, key), self._said.get((VL.norm(main), key), ("", None))
        next_root = self.tab._load_token != load or getattr(self.tab, "_nav_pending_target", None) is not None
        if x is None or not x["visible"] or next_root or sip.isdeleted(viewer) or VL.norm(image_of(viewer) or "") != VL.norm(main):
            self._leave()                          # (the user went on)
        elif getattr(viewer.layer_items.get(key), "base", None) is not None:       # (in this viewer: two may show the image)
            self._waiting = None
            # (later: what it opens can wait for an answer. In a lambda: Qt forgets the method of an object nobody holds)
            QtCore.QTimer.singleShot(0, lambda: do())
        elif drawn is False:
            self._waiting = None
            if cannot is not None:
                QtCore.QTimer.singleShot(0, lambda: cannot(text))

    def _offer(self, loose):
        """Layers just added lie in the middle of their image, for want of a place: what to do with them. The box
        waits beside the viewers, it holds nothing up."""
        at, name = next(iter(loose.items()))
        viewer = next((v for v in self._viewers() if VL.norm(image_of(v) or "") == at[0]), None)
        item = viewer.layer_items.get(at[1]) if viewer is not None else None
        if item is None:
            return
        main, why = image_of(viewer), (item.base.placement.note or "no georeference").split(":")[0]
        box = QtWidgets.QMessageBox(self.tab)
        box.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        box.setWindowTitle("Layers")
        box.setTextFormat(QtCore.Qt.PlainText)
        if len(loose) > 1:
            box.setText(f"These layers were laid in the middle of “{os.path.basename(main)}”: nothing tells where they "
                        "belong.\n\n" + "\n".join(loose.values())
                        + "\n\nTo align them to the image, press ⌖ on the bar of the viewer; or right-click the "
                        "name of one in the list over it.")
            box.setStandardButtons(QtWidgets.QMessageBox.Ok)
        else:
            box.setText(f"“{name}” was laid in the middle of “{os.path.basename(main)}”: nothing tells where it belongs "
                        f"({why}).\n\nAlign it to the image?")
            for text, do in (("Find its place", self.align), ("Place by hand", self.place_by_hand)):
                b = box.addButton(text, QtWidgets.QMessageBox.AcceptRole)
                b.clicked.connect(lambda _on=False, do=do: QtCore.QTimer.singleShot(0, lambda: do(viewer, main, at[1])))
            box.addButton("Leave it there", QtWidgets.QMessageBox.RejectRole)
        self._offered = box
        box.open()

    # ---------------- aligning one to the image under it ----------------
    def can_align(self, viewer, key):
        """(by its spots, by hand): what can be done with a layer, as it is drawn now or as far as is known."""
        item = viewer.layer_items.get(key) if viewer is not None and not sip.isdeleted(viewer) else None
        base, x = getattr(item, "base", None), self.layer(image_of(viewer), key)
        if x is not None and "rgb" in x:           # (a composite lies where its files do)
            return False, False
        if base is None:                           # (one that cannot be drawn cannot be aligned either)
            can = x is not None and not x["visible"]
            return can, can
        return base.how != "dsm", True

    def align(self, viewer, main, key=None, start=True, like=None):
        """The window that finds the spots of the image in the file of a layer, or of all its layers (key None), on
        screen or not. `start`: they are searched at once; `like`: it takes the place of that window, with its settings.
        Returns whether there is such a layer."""
        from .layer_align import LayerAlignment
        keys = [k for k in map(VL.layer_key, VL.of_files(self.layers(main))) if key in (None, k)]
        if not keys or VL.norm(image_of(viewer) or "") != VL.norm(main):
            return False
        if self.hand is not None:
            self.hand.done()
        if key is not None and start and not self.layer(main, key)["visible"]:
            self._new.pop((VL.norm(main), key), None)          # (nothing is asked about it: this is the answer)
            self.select(main, key)                 # (what comes of it is to be seen)
        ax = self.tab._align_raw_info(main)[0]

        def look_up():                             # (a drone's frame: its EXIF, and the ground size of its pixels)
            try:
                CF.frame_for(main, ax=ax)
            except Exception:
                logging.info("[layers] the frame of %s was not made", main, exc_info=True)

        def then(_done):
            QtWidgets.QApplication.restoreOverrideCursor()
            if sip.isdeleted(viewer) or VL.norm(image_of(viewer) or "") != VL.norm(main):
                return
            old = self._aligning
            if old is not None and not sip.isdeleted(old):
                old.close()
                if old.browser is None and (old.worker is None or not old.worker.isRunning()):
                    old.deleteLater()
            self._aligning = LayerAlignment(self, viewer, main, keys)
            if like is not None and not sip.isdeleted(like):
                self._aligning.take_over(like)
                like.close()
            self._aligning.show()
            self._aligning.raise_()
            if start:
                self._aligning._on_match()
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.BusyCursor)
        self.in_thread(look_up, then)
        return True

    def whereabouts(self, viewer, main, keys, then):
        """(interface) `then`([layer_align.Laid, ...], [what is said of the others, ...]): where these layers of an image
        lie, those on screen as they are drawn and the others as their files say, which are only looked up."""
        from .layer_align import Laid
        names, laid, jobs = self.names(main), {}, []
        for key in keys:
            layer, base = self.layer(main, key), getattr(viewer.layer_items.get(key), "base", None)
            if layer is None:
                continue
            if base is not None and (id(viewer), key) not in self._jobs:
                laid[key] = Laid(key, names[key], base.path, base.placement, base) if base.how != "dsm" else ON_DSM
            else:
                job = _Job(viewer, main, dict(layer))
                job.folder = self._folder
                jobs.append(job)

        def each(work, items):
            def one(item):
                try:
                    if getattr(item, "error", None) is None:
                        work(item)
                except VL.LayerError as e:
                    item.error = str(e)
                except Exception as e:
                    logging.info("[layers] looked up for the alignment", exc_info=True)
                    if isinstance(item, _Job):
                        item.error = str(e) or e.__class__.__name__
            if items:
                with ThreadPoolExecutor(min(4, len(items))) as pool:
                    list(pool.map(one, items))

        def place(job):
            if not job.is_frame:
                job.placement = VL.place(job.main, job.ax, job.path, chain=job.chain, dsm=job.dsm, own=job.own)

        def lay(_done):                            # (interface)
            for job in jobs:
                if job.error is None:
                    self.lay(job)
                    if not job.is_image:
                        self.read_elsewhere([job.path])
            self.in_thread(lambda: (each(place, jobs), each(lambda path: CF.frame_for(path, ax={}), [
                x.path for x in laid.values() if x is not ON_DSM] + [j.path for j in jobs if j.error is None])), done)

        def done(_done):
            for job in jobs:
                p = job.placement
                laid[job.layer_key] = job.error if job.error is not None else ON_DSM if p is None or p.how == "dsm" else \
                    Laid(job.layer_key, names[job.layer_key], job.path, p)
            then([laid[k] for k in keys if isinstance(laid.get(k), Laid)],
                 [f"{names[k]} ({laid[k]})" for k in keys if isinstance(laid.get(k), str)])
        self.in_thread(lambda: each(self._find, jobs), lay)

    def choices(self, viewer):
        """What the window of the viewer alignment offers of the layers of a viewer: [(text, "layer:" + key)], and
        "layer:" for all of them."""
        names = {k: name for k, name in self.names(image_of(viewer)).items() if "path" in self.layer(image_of(viewer), k)}
        if not names:
            return []
        return [("Layers of this viewer" + (f" ({len(names)})" if len(names) > 1 else ""), "layer:")] + [
            (f"Layer {name}", "layer:" + key) for key, name in names.items() if len(names) > 1]

    def align_entries(self, menu, viewer):
        """What the menu of the alignment button (⌖) has for the layers of a viewer."""
        main = image_of(viewer)
        layers = VL.of_files(self.layers(main))
        a = menu.addAction("Align the layers of this viewer…", lambda: self.align(viewer, main, start=False))
        a.setEnabled(bool(layers))
        a.setToolTip("Find spots of this image in each layer, and lay the layers by them" if layers else
                     "There is no layer over this image: drop another image on it, or press the layers button beside ⌖")
        if any(x.get("align") for x in layers):
            b = menu.addAction("Forget the alignment of its layers", lambda: [
                self.set_align(main, VL.layer_key(x), None) for x in list(self.layers(main)) if x.get("align")])
            b.setToolTip("Lay each of them by its georeference again")

    def place_by_hand(self, viewer, main, key):
        """The layer is dragged into its place, from now on."""
        from .layer_align import PlaceByHand
        if not self.can_align(viewer, key)[1] or VL.norm(image_of(viewer) or "") != VL.norm(main):
            return None
        if self.hand is not None:
            self.hand.done()
        own_window.to_front(viewer)
        self.hand = PlaceByHand(self, viewer, main, key)
        return self.hand

    def _aim_bars(self, viewer):
        """The stretch and the band bar of a viewer on its active layer, or on the image itself."""
        main, now = image_of(viewer), viewer.bar_target
        x = self.active(main) if self.layers(main) else None
        item = viewer.layer_items.get(VL.layer_key(x)) if x is not None else None
        base = getattr(item, "base", None)         # (None: not drawn, or not yet)
        if base is None:
            if now is None and not viewer.layer_items and not viewer.__dict__.pop("_bars_named", False):
                return
            viewer.bar_target = None
        elif now is None or (now.main, now.key) != (main, VL.layer_key(x)):
            viewer.bar_target = LayerLook(self, viewer, main, VL.layer_key(x))
        # (on the image: filled again when it had a layer; else only its name can be another)
        said = (id(viewer.bar_target), None if base is None else base.key, tuple(self.names(main).items()))
        if viewer.__dict__.get("_bars_say") != said:
            viewer._bars_say, viewer._bars_named = said, True
            viewer._refresh_band_bar()
            viewer._refresh_stretch_bar()

    def _list_over(self, viewer):
        """The lines of its layers in the list over a viewer."""
        main = image_of(viewer)
        layers = self.layers(main)
        panel = LayersPanel.of(viewer, make=bool(layers))
        if panel is None:
            return
        box = panel.section("Added layers")
        names, lines = self.names(main), box.__dict__.setdefault("by_key", {})     # (key, name) -> its line
        want = [((main, k), name) for k, name in names.items()]
        if layers:
            want.append(((main, None), os.path.basename(main)))                    # the image under them
        if set(want) != set(lines):
            for line in lines.values():
                box.drop(line)
            lines.clear()
            for (at, name) in want:
                lines[(at, name)] = line = LayerLine(name, image=at[1] is None)
                line.ticked.connect(lambda on, k=at[1]: self.set_visible(main, k, on))
                line.faded.connect(lambda value, k=at[1]: self.set_opacity(main, k, value))
                line.chosen.connect(lambda along, k=at[1]: self._chosen(viewer, main, k, along))
                line.menu_asked.connect(lambda pos, k=at[1]: self.menu_of(viewer, main, k).exec_(pos))
                line.key = at[1]
                box.add(line, counts=at[1] is not None)
            box.sorted = lambda new: self.put_in_order(main, [w.key for w in new if w.key is not None])
        if not box.carried():
            box.order([lines[w] for w in want])
        active = self.active(main)
        for x, w in zip(layers, want):
            text, drawn = self.said(main, x)
            lines[w].set(x["visible"], x["opacity"], self.told(main, x),
                         "" if drawn is True or not x["visible"] else "…" if drawn is None else "⚠")
            lines[w].mark(x is active)
        if layers:
            lines[want[-1]].tick.setToolTip(f"{main}\nThe image itself: press its name to see it without the layers\n"
                                            f"Projection: {self.projection(main) or '…'}")
            lines[want[-1]].mark(active is None)
        panel.open_window = lambda: self.open_window(viewer)
        box.setVisible(bool(layers))

    def _chosen(self, viewer, main, key, along=False):
        """A line of the list over a viewer was pressed."""
        self.select(main, key, along)
        for bar in (getattr(viewer, "_stretchbar", None), getattr(viewer, "_bandbar", None)):
            if bar is not None and not viewer.drawing:
                bar.show_briefly()

    def menu_of(self, viewer, main, key):
        """The menu of a line of the list over a viewer: of a layer, or (None) of the image under them."""
        self.activate(main, key)
        self._told()                               # (the bars are on it now)
        menu = QtWidgets.QMenu(viewer)
        menu.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        layers = self.layers(main)
        i = next((i for i, x in enumerate(layers) if VL.layer_key(x) == key), None)
        if i is None:
            root = self.tab.get_root_by_filepath(main)
            menu.addAction("Stretch this image…", lambda: self.tab.open_stretch_dialog(viewer, root))
        else:
            target = viewer.bar_target
            menu.setToolTipsVisible(True)
            act = menu.addAction("Stretch this layer…", lambda: self.on_screen_then(
                viewer, main, key, LayerLook(self, viewer, main, key).open_window))
            act.setEnabled(not layers[i]["visible"] or target is not None and target.key == key)
            if "rgb" in layers[i]:
                act.setText("Bands and stretch…")
            else:
                menu.addSeparator()
                self._align_actions(menu, viewer, main, key)
            menu.addSeparator()
            keys = [VL.layer_key(x) for x in layers]
            for text, at, can in (("To the top", 0, i > 0), ("Up", i - 1, i > 0), ("Down", i + 1, i + 1 < len(keys)),
                                  ("To the bottom", len(keys) - 1, i + 1 < len(keys))):
                rest = keys[:i] + keys[i + 1:]
                menu.addAction(text, lambda new=rest[:max(0, at)] + [key] + rest[max(0, at):]:
                               self.put_in_order(main, new)).setEnabled(can)
            menu.addSeparator()
            menu.addAction("Remove this layer", lambda: self.remove(main, [key]))
        menu.addSeparator()
        menu.addAction("Add layers…", lambda: self.ask_files(viewer))
        self._composite_action(menu, viewer, main)
        menu.addAction("Layers window…", lambda: self.open_window(viewer))
        return menu

    def _composite_action(self, menu, viewer, main):
        a = menu.addAction("RGB composite of the layers…", lambda: self.compose(viewer, main))
        a.setEnabled(bool(VL.of_files(self.layers(main))))
        a.setToolTip("Red, green and blue from the bands of this image and of the files over it, as one more layer")

    def _align_actions(self, menu, viewer, main, key):
        """What puts a layer in its place on this image."""
        by_spots, by_hand = self.can_align(viewer, key)
        menu.setToolTipsVisible(True)
        a = menu.addAction("Align to this image…", lambda: self.align(viewer, main, key))
        a.setEnabled(by_spots)
        a.setToolTip("Find the same spots in the two pictures, and lay the layer by them" if by_spots or not by_hand else
                     "It lies on the DSM, aligned to the mosaic already: it can be moved by hand")
        b = menu.addAction("Place by hand…", lambda: self.on_screen_then(
            viewer, main, key, lambda: self.place_by_hand(viewer, main, key)))
        b.setEnabled(by_hand)
        b.setToolTip("Drag it into place")
        c = menu.addAction("Forget its alignment", lambda: self.set_align(main, key, None))
        c.setEnabled(bool((self.layer(main, key) or {}).get("align")))
        c.setToolTip("Lay it by its georeference again")

    # ---------------- menu and window ----------------
    def ask_files(self, viewer):
        """Choose files to put over the image of a viewer."""
        main = image_of(viewer)
        if not main:
            return
        paths, _f = QtWidgets.QFileDialog.getOpenFileNames(
            self.tab, f"Layers over {os.path.basename(main)}", os.path.dirname(main), IMAGE_FILTER)
        if paths:
            self.add_and_tell(main, paths)

    def add_and_tell(self, main, paths):
        for name in self.add(main, paths):
            QtWidgets.QMessageBox.information(self.tab, "Layers", f"{name} is the image itself: it is at the bottom "
                                                                  "of its layers already.")

    def fill_menu(self, menu, viewer):
        """The menu of the Layers button of a viewer."""
        menu.clear()
        menu.setToolTipsVisible(True)
        main = image_of(viewer)
        menu.addAction("Add layers…", lambda: self.ask_files(viewer)).setEnabled(bool(main))
        self._composite_action(menu, viewer, main)
        layers = self.layers(main)
        if layers:
            menu.addSeparator()
            for x, (key, name) in zip(layers, self.names(main).items()):
                act = menu.addAction(name.replace("&", "&&"))
                act.setCheckable(True)
                act.setChecked(x["visible"])
                act.setToolTip(self.told(main, x))
                act.toggled.connect(lambda on, k=key: self.set_visible(main, k, on))
            if len(layers) > 1:
                menu.addSeparator()
                menu.addAction("Show all", lambda: self.set_visible(main, None, True))
                menu.addAction("Hide all", lambda: self.set_visible(main, None, False))
        menu.addSeparator()
        menu.addAction("Layers window…", lambda: self.open_window(viewer))

    def state(self, viewer):
        """(any layer shown, tooltip) for the button of a viewer."""
        main = image_of(viewer)
        layers = self.layers(main) if self._store is not None else []
        on = [x for x in layers if x["visible"]]
        tip = "Layers: other images laid over this one"
        if layers:
            tip += "\n" + "\n".join(("• " if x["visible"] else "  (hidden) ") + name
                                    for x, name in zip(layers, self.names(main).values()))
        return bool(on), tip

    def open_window(self, viewer=None):
        if self.window is None or sip.isdeleted(self.window):
            self.window = LayersWindow(self)
        self.window.show()
        self.window.refresh(image_of(viewer) if viewer is not None else None)
        self.window.raise_()
        self.window.activateWindow()

    def close(self):
        """The tab or the program closes: write what waits, stop reading."""
        for do in (self._leave, self.flush):
            try:
                do()
            except Exception:
                logging.warning("[layers] the lists were not written", exc_info=True)
        if self.hand is not None:
            self.hand.end()
        for job in self._jobs.values():
            job.stop.set()
        self._jobs = {}
        for stop in self._parts.values():
            stop.set()
        self._parts = {}
        self._pool.shutdown(wait=False)
        self._sharp.stop()
        self._rest.stop()
        for path in self._open:                    # (one being read is closed after that)
            release_reader(path)
        self._open = set()


class _CutAtTheEnd(QtWidgets.QStyledItemDelegate):
    """A column whose text keeps its beginning when it is too long, in a list that keeps both ends."""

    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        option.textElideMode = QtCore.Qt.ElideRight


class _Lines(QtWidgets.QTreeWidget):
    """The list of the window, whose lines the mouse draws to another place."""
    drawn = QtCore.pyqtSignal()
    went = QtCore.pyqtSignal(object, int)          # to a line with the arrow keys

    def __init__(self):
        super().__init__()
        self.setRootIsDecorated(False)
        self.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.setDragDropMode(QtWidgets.QAbstractItemView.InternalMove)
        self.setTextElideMode(QtCore.Qt.ElideMiddle)               # (a date is often at the end of a name)

    def dropEvent(self, event):
        super().dropEvent(event)
        self.drawn.emit()

    def keyPressEvent(self, event):
        was = self.currentItem()
        super().keyPressEvent(event)
        if self.currentItem() is not None and self.currentItem() is not was:
            self.went.emit(self.currentItem(), 0)


class LayersWindow(QtWidgets.QDialog):
    """The layers over an image on screen: shown or not, their order, their opacity, the projection of each."""
    #: the columns of the list
    NAME, OPACITY, PROJECTION, SAID = range(4)

    def __init__(self, layers):
        super().__init__(layers.tab)               # (it goes with the project to its own window and back)
        self.setWindowFlags(self.windowFlags() & ~QtCore.Qt.WindowContextHelpButtonHint)
        self.setWindowTitle("Layers")
        wide = self.fontMetrics().horizontalAdvance
        self.resize(max(820, 125 * wide("0")), 340)
        self.L = layers
        self._filling = self._boxed = False        # (_boxed: the box of a line was pressed, not its name)
        self._was_active = None

        self.over = QtWidgets.QComboBox()
        self.over.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.tree = _Lines()
        self.tree.setHeaderLabels(["Layer (the first is on top)", "Opacity", "Projection", ""])
        head = self.tree.header()
        head.setStretchLastSection(False)
        head.setSectionResizeMode(self.NAME, QtWidgets.QHeaderView.Stretch)
        head.setSectionResizeMode(self.OPACITY, QtWidgets.QHeaderView.ResizeToContents)
        self.tree.setItemDelegateForColumn(self.PROJECTION, _CutAtTheEnd(self.tree))
        self.tree.setItemDelegateForColumn(self.SAID, _CutAtTheEnd(self.tree))
        self.tree.setColumnWidth(self.PROJECTION, wide("WGS 84 / UTM zone 17N (EPSG:32617)") + 24)
        self.tree.setColumnWidth(self.SAID, wide("not drawn: the file was not found (") + 24)
        self.tree.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.opacity = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity_text = QtWidgets.QLabel()
        self.opacity_text.setMinimumWidth(40)
        note = QtWidgets.QLabel(WHAT_FOR)
        note.setWordWrap(True)

        def button(text, tip, do):
            b = QtWidgets.QPushButton(text)
            b.setToolTip(tip)
            b.setAutoDefault(False)
            b.clicked.connect(do)
            return b
        self.b_add = button("Add…", "Put other images over this one", self._add)
        self.b_remove = button("Remove", "Take the selected layers off this image (the files stay)", self._remove)
        self.b_up = button("Up", "Draw the selected layer over the one above it", lambda: self._move(-1))
        self.b_down = button("Down", "Draw the selected layer under the one below it", lambda: self._move(1))
        self.b_more = button("Stretch, align…", "What can be done with the selected layer (or right-click it)",
                             lambda: self._menu(self.b_more.mapToGlobal(self.b_more.rect().bottomLeft())))
        self.b_reload = button("Reload", "Read the files again (they changed)", lambda: self.L.reload(self.main()))
        close = button("Close", "", self.close)

        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("Over:"))
        top.addWidget(self.over, 1)
        mid = QtWidgets.QHBoxLayout()
        mid.addWidget(QtWidgets.QLabel("Opacity of the selected layer:"))
        mid.addWidget(self.opacity, 1)
        mid.addWidget(self.opacity_text)
        low = QtWidgets.QHBoxLayout()
        for b in (self.b_add, self.b_remove, self.b_up, self.b_down, self.b_more, self.b_reload):
            low.addWidget(b)
        low.addStretch(1)
        low.addWidget(close)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(self.tree, 1)
        lay.addLayout(mid)
        lay.addWidget(note)
        lay.addLayout(low)

        self.over.currentIndexChanged.connect(lambda _i: self._filling or self.refresh())
        self.tree.itemChanged.connect(self._ticked)
        self.tree.itemClicked.connect(self._clicked)
        self.tree.went.connect(self._clicked)
        self.tree.itemSelectionChanged.connect(self._selected)
        self.tree.customContextMenuRequested.connect(lambda at: self._menu(self.tree.viewport().mapToGlobal(at)))
        self.tree.drawn.connect(self._drawn)
        self.opacity.valueChanged.connect(self._opacity)
        layers.changed.connect(self._changed)

    def main(self):
        return self.over.currentData()

    def _changed(self):
        if self.isVisible():
            self.refresh()

    def _keys(self):
        return [it.data(0, QtCore.Qt.UserRole) for it in self.tree.selectedItems()]

    def refresh(self, main=None):
        """What is on screen now; `main`: the image to look at."""
        selected = self._keys()
        self._filling = True
        try:
            fps = self.L.on_screen()
            if [self.over.itemData(i) for i in range(self.over.count())] != fps:
                at, was = self.over.currentIndex(), self.over.currentData()
                self.over.clear()
                for fp in fps:
                    self.over.addItem(os.path.basename(fp), fp)
                    self.over.setItemData(self.over.count() - 1, fp, QtCore.Qt.ToolTipRole)
                # the same image, or the one at the same place of the next root
                self.over.setCurrentIndex(fps.index(was) if was in fps else min(max(at, 0), len(fps) - 1))
            if main in fps:
                self.over.setCurrentIndex(fps.index(main))
            main = self.main()
            active = self.L.active(main)           # (chosen here, or in the list over the viewer)
            active = (main, active and VL.layer_key(active))
            if active != self._was_active:
                self._was_active, selected = active, [active[1]]
            self.tree.clear()
            for x, (key, name) in zip(self.L.layers(main), self.L.names(main).items()):
                text, drawn = self.L.said(main, x)
                it = self._line(name, f"{x['opacity'] * 100:.0f} %", x.get("path"), text, x["visible"])
                if "rgb" in x:
                    it.setToolTip(self.NAME, self.L.told(main, x))
                it.setData(0, QtCore.Qt.UserRole, key)
                it.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable | QtCore.Qt.ItemIsUserCheckable
                            | QtCore.Qt.ItemIsDragEnabled)
                it.setCheckState(0, QtCore.Qt.Checked if x["visible"] else QtCore.Qt.Unchecked)
                if drawn is False:
                    it.setForeground(self.SAID, QtGui.QColor(190, 60, 0))
                it.setSelected(key in selected)
                if key == active[1]:                               # (the arrow keys go on from there)
                    self.tree.setCurrentItem(it, 0, QtCore.QItemSelectionModel.NoUpdate)
            if main:                                               # at the bottom, and it stays there
                it = self._line(f"{os.path.basename(main)} (the image)", "", main, "")
                it.setFlags(QtCore.Qt.ItemIsEnabled)
                if active[1] is None:
                    self.tree.setCurrentItem(it, 0, QtCore.QItemSelectionModel.NoUpdate)
        finally:
            self._filling = False
        self._selected()

    def _line(self, name, opacity, path, text, shown=True):
        projection = self.L.projection(path, read=shown) if path else "of its files"
        it = QtWidgets.QTreeWidgetItem([name, opacity, projection or ("…" if shown else "read when it is shown"), text])
        for column, tip in ((self.NAME, path), (self.PROJECTION, projection), (self.SAID, text)):
            it.setToolTip(column, tip)
        self.tree.addTopLevelItem(it)
        return it

    def _drawn(self):
        """A line was drawn to another place. That is read at once: a layer that has something to tell makes the list
        anew, in the order it is kept in."""
        lines = [self.tree.topLevelItem(i).data(0, QtCore.Qt.UserRole) for i in range(self.tree.topLevelItemCount())]
        self.L.put_in_order(self.main(), [key for key in lines if key])
        # the image goes back to the bottom (when Qt is done with the drop: the lines are made anew)
        QtCore.QTimer.singleShot(0, self.refresh)

    def _menu(self, at):
        """The menu a layer has in the list over the viewer."""
        viewer, keys = next(iter(self.L._viewers(self.main())), None), self._keys()
        if viewer is not None and len(keys) == 1:
            self.L.menu_of(viewer, self.main(), keys[0]).exec_(at)

    def _selected(self):
        if self._filling:
            return
        main, keys = self.main(), self._keys()
        layers = self.L.layers(main)
        at = [i for i, x in enumerate(layers) if VL.layer_key(x) in keys]
        self.b_add.setEnabled(bool(main))
        self.b_reload.setEnabled(bool(layers))
        self.b_remove.setEnabled(bool(at))
        self.b_up.setEnabled(len(at) == 1 and at[0] > 0)
        self.b_down.setEnabled(len(at) == 1 and at[0] < len(layers) - 1)
        self.b_more.setEnabled(len(at) == 1)
        self.opacity.setEnabled(bool(at))
        if at and not self.opacity.isSliderDown():
            self._filling = True
            self.opacity.setValue(int(round(layers[at[0]]["opacity"] * 100)))
            self._filling = False
        self.opacity_text.setText(f"{self.opacity.value()} %" if at else "")

    def _clicked(self, item, _column):
        """A line was pressed, or reached with the arrow keys, as in the list over the viewer: that layer alone is on
        screen, or the image alone. (Not when its box was, nor when several are chosen, to be taken off.)"""
        boxed, self._boxed = self._boxed, False
        if not boxed and not QtWidgets.QApplication.keyboardModifiers() & (QtCore.Qt.ControlModifier | QtCore.Qt.ShiftModifier):
            self.L.select(self.main(), item.data(0, QtCore.Qt.UserRole))

    def _ticked(self, item, column):
        if not self._filling and column == 0:
            self._boxed = True                     # (the press that did it comes after this, if it was one)
            QtCore.QTimer.singleShot(0, lambda: setattr(self, "_boxed", False))
            self.L.set_visible(self.main(), item.data(0, QtCore.Qt.UserRole), item.checkState(0) == QtCore.Qt.Checked)

    def _opacity(self, value):
        if self._filling:
            return
        for key in self._keys():
            self.L.set_opacity(self.main(), key, value / 100.0)
        self.opacity_text.setText(f"{value} %")

    def _add(self):
        viewer = next(iter(self.L._viewers(self.main())), None)
        if viewer is not None:
            self.L.ask_files(viewer)

    def _remove(self):
        self.L.remove(self.main(), self._keys())

    def _move(self, by):
        for key in self._keys():
            self.L.move(self.main(), key, by)
