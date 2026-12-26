"""
"Outline crowns with Claude": the window of crown_outliner.py.

An area of one image -- what is on screen, the inside of a polygon, or all of it -- is cut into
pictures and sent to a Claude vision model, which marks every tree crown in them. Smart Canopy
draws the edge of each crown from those marks (or Claude draws it, as the user chooses), and
the crowns are added to the image as ordinary polygons, in one undo step. In the refine pass
Claude looks at every crown again from close by and searches for missed trees; it can also be
run alone, on crowns made here before.

Backend: the same two as "Annotate crowns with Claude" (the user's Claude login through Claude
Code, or an Anthropic API key), and the same stored key. The window shows what will be sent and
asks before anything leaves the computer. Settings are kept per project in
<project>/crown_outliner.json, answers in <project>/crown_outliner_cache.
"""
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from . import canopy_finder as CF
from . import crown_annotator as ca
from . import crown_outliner as co
from . import polygon_lod
from . import view_alignment as VA
from .crown_annotator_dialog import BACKEND_SETTING, KEY_SETTING, SETTINGS_ID, _hint, key_note, save_connection

MODEL_SETTING = "crown_outliner/model"
PROJECT_FILE = "crown_outliner.json"
CACHE_DIR = "crown_outliner_cache"
#: the property of a crown made here: what outlined it
MADE_KEY = "outlined_by"
#: the refine pass: not at all, after the first pass, or alone on the crowns made here before
REFINE_NO, REFINE_YES, REFINE_ONLY = "", "yes", "only"

AREA_VIEW, AREA_POLYGON, AREA_IMAGE = "view", "polygon", "image"
#: width of most crowns, for images with a ground size (m) and without (image px)
TYPICAL = {"m": (8.0, 13.0), "px": (150.0, 250.0)}

HELP_INTRO = (
    "<b>What this does.</b> Claude looks at pictures of the area and marks every tree crown it sees. Smart "
    "Canopy then finds the edge of each crown from those marks. The crowns are added to the image as polygons "
    "that you can correct and export like your own. In the <b>refine pass</b> it looks at every crown once more "
    "from close by and searches for missed trees.<br>"
    "<b>Check them.</b> Of 129 hand-drawn crowns in closed tropical forest, Claude Opus found about 8 in 10 at a high "
    "effort. Of 111 on another photo, Sonnet at low effort found 5 in 10 in coarse pictures (8.1 cm per pixel), 6 in "
    "10 in finer ones (5.3 cm), and 7 in 10 with the refine pass. What goes wrong most: a big crown split in two, or "
    "two similar neighbours taken for one, above all when they have no leaves.")
REFINE_TIP = (
    "Claude then sees every crown in a picture of its own, about twice as wide as the crown, and draws its border "
    "again; Smart Canopy lays that line on the edge of the leaves. After that Claude looks for trees that still have "
    "no outline. On the half of a plot that was not used for tuning, Sonnet at low effort found 78 of 111 hand-drawn "
    "crowns with it instead of 54, and the part of an outline outside its crown fell from 28 % to 12 %. A run costs "
    "about 5 to 7 times as much with it.\n\n"
    "The last choice does only this, for the crowns made here before in the area: they keep their names and get new "
    "outlines, except those you have corrected since.")


@dataclass
class _Job:
    """What the worker needs, taken from the window and the project on the GUI thread."""
    fp: str
    ax: dict
    wh: tuple                            # raw (w, h)
    ring: np.ndarray                     # the area, raw px
    opt: object
    folder: str = ""
    prefix: str = ""
    rows: list = field(default_factory=list)      # the image's polygons, see _known_crowns


def _known_crowns(rows, ax, w, h):
    """[crown_outliner.Known] from [(group, record keys for the coordinates, outline, its file or None,
    properties, None or the areas it was given here)]: the coarse outlines held in memory, with the exact
    ones read from their files when a run needs them."""
    out = []
    for group, meta, pts, path, props, made in rows:
        def shape(rec, ring):
            try:
                return co.polygon(CF.record_to_raw(rec, ax, w, h, points=ring))
            except (ValueError, TypeError):        # several rings, no vertices, another coordinate space
                return None

        def palm(props, group=group):
            words = [str(v) for k, v in (props or {}).items() if re.search("species|genus|taxon|latin|name", k, re.I)]
            return co.is_palm(" ".join([group] + words))

        def read(meta=meta, path=path, shape=shape, palm=palm):
            full = polygon_lod.read_sidecar(path) or {}
            return (shape({**meta, **{k: full[k] for k in meta if k in full}}, full.get("points")),
                    palm(full.get("properties")))

        g = shape(meta, pts)
        if g is not None:
            out.append(co.Known(g, by_hand=made is None, palm=palm(props), name=group, made_areas=tuple(made or ()),
                                read=read if path else None))
    return out


class _Worker(QtCore.QThread):
    message = QtCore.pyqtSignal(str)
    progress = QtCore.pyqtSignal(str, int, int)
    previewed = QtCore.pyqtSignal(object)
    result = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, job, client=None, parent=None):
        """``client`` None: only make the first picture, for the preview."""
        super().__init__(parent)
        self.job, self.client, self.stopper = job, client, co.Stopper()

    def run(self):
        job = self.job
        try:
            reader = ca.open_image(job.fp)
            if reader is None:
                raise ValueError("This image could not be opened.")
            if co.raster_size(reader) != tuple(job.wh):
                raise ValueError("The image opens at another size (%d x %d) than its polygons use (%d x %d)."
                                 % (*co.raster_size(reader), *job.wh))
            area = co.polygon(job.ring)
            known = _known_crowns(job.rows, job.ax, *job.wh)
            plan = co.prepare(reader, area, job.opt, known)
            if self.client is None:
                self.previewed.emit(_preview_pages(reader, area, plan, known, job.opt))
            else:
                self.result.emit(co.run(reader, area, job.opt, self.client, known, plan, self.message.emit,
                                        self.progress.emit, self.stopper))
        except co.Stopped:
            pass
        except SystemExit as exc:                  # a fatal, user-fixable problem
            self.failed.emit(str(exc))
        except Exception as exc:
            logging.exception("crown outliner worker failed")
            self.failed.emit(str(exc))


class _FitLabel(QtWidgets.QLabel):
    """A picture (h x w x 3, RGB) scaled to the room it has."""

    def __init__(self, rgb):
        super().__init__()
        h, w = rgb.shape[:2]
        self._full = QtGui.QPixmap.fromImage(QtGui.QImage(rgb.tobytes(), w, h, 3 * w, QtGui.QImage.Format_RGB888).copy())
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.setPixmap(self._full.scaled(self.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))


def _preview_pages(reader, area, plan, known, opt):
    """[(title, picture or text)]: what Claude gets for the first picture, and in the refine pass for a crown."""
    pages = []
    if not opt.only_refine:
        pic = plan.pictures[0]
        pages.append(("Picture 1 of %d" % len(plan.pictures), co.picture_image(reader, pic, plan.look)))
        if plan.example:             # not by Qt: conda's has no JPEG reader
            pages.append(("Example (%d of your crowns)" % len(plan.example_crowns),
                          cv2.imdecode(np.frombuffer(plan.example, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]))
        pages.append(("What Claude is told", co.instructions(pic, plan, opt)))
    if opt.refine or opt.only_refine:
        inside = [k for k in known if not (opt.only_refine and k.by_hand) and co.width_of(k.shape) <= opt.widest
                  and area.contains(k.shape.centroid)]
        if inside:
            shape = inside[0].load().shape
            pages.append(("Close-up (%s)" % inside[0].name, co.close_up(reader, shape, co.middle_of(shape), plan.look)[0]))
        pages.append(("What it is told in the refine pass", co.close_up_text(opt)))
    return pages


class PreviewDialog(QtWidgets.QDialog):
    """What Claude gets: the _preview_pages."""

    def __init__(self, pages, parent=None):
        super().__init__(parent)
        self.setWindowTitle("What Claude gets")
        self.setWindowFlag(QtCore.Qt.WindowContextHelpButtonHint, False)
        self.resize(820, 860)
        lay = QtWidgets.QVBoxLayout(self)
        self.tabs = QtWidgets.QTabWidget()
        for title, what in pages:
            if isinstance(what, str):
                page = QtWidgets.QPlainTextEdit(what)
                page.setReadOnly(True)
            else:
                page = _FitLabel(what)
            self.tabs.addTab(page, title)
        lay.addWidget(self.tabs)
        lay.addWidget(_hint("Magenta: the area, whose trees Claude has to mark. Around it is a margin, so that crowns "
                            "on its border are whole. A yellow cross: the tree to draw from close by. Nothing has been "
                            "sent yet."))


#: how far an estimate can be trusted (co.Outlook.basis)
BASIS = {"own": " (going by the last answers in this project)", "tests": "",
         "guess": " (a rough guess: this effort was hardly measured)"}
#: the progress bar (co.run: ``progress``)
STAGES = {"ask": "Claude: %d of %d pictures answered", "draw": "Smart Canopy: %d of %d crowns",
          "close": "Refine pass: %d of %d crowns seen from close by",
          "search": "Refine pass: %d of %d pictures searched for missed trees"}


def _range_text(lo, hi, fmt):
    a, b = fmt % lo, fmt % hi
    return a if a == b else "%s–%s" % (a, b)


def _what(look):
    """What a run sends, in words."""
    out = ["%d picture%s" % (look.pictures, "s" * (look.pictures != 1))] if look.pictures else []
    if look.searched:
        out.append("about %s close-ups" % _range_text(*look.close_ups, "%d"))
        out.append("%d picture%s to search for missed trees" % (look.searched, "s" * (look.searched != 1)))
    return " and ".join([", ".join(out[:-1]), out[-1]] if len(out) > 1 else out)


def _takes(look, api):
    """What a run takes, in words: time and money, and how sure that is."""
    lo, hi = look.minutes
    time_ = "less than a minute" if hi < 0.8 else "about %s" % (
        _range_text(lo / 60, hi / 60, "%.1f") + " hours" if hi > 120 else
        _range_text(max(1, round(lo)), max(1, round(hi)), "%d") + " minute" + "s" * (round(hi) > 1))
    if look.dollars is None:
        return time_ + "; no price is known for this model"
    lo, hi = look.dollars
    money = "less than $0.10" if hi < 0.1 else "about $" + _range_text(lo, hi, "%.2f" if hi < 2 else "%.1f")
    return "%s, %s%s%s" % (
        time_, "" if api else "on your Claude plan, worth ", money + ("" if api else " at API prices"),
        (", most of it for the refine pass" if look.pictures and look.refine and look.refine[0] > lo / 2 else "")
        + BASIS[look.basis])


class CrownOutlineDialog(QtWidgets.QDialog):
    def __init__(self, project_tab):
        super().__init__(project_tab)
        self.pt = project_tab
        self.setWindowTitle("Outline crowns with Claude")
        self.setWindowFlag(QtCore.Qt.WindowContextHelpButtonHint, False)
        scr = QtWidgets.QApplication.primaryScreen()
        avail = scr.availableGeometry() if scr is not None else None
        self.resize(min(720, int(avail.width() * 0.9)) if avail is not None else 700,
                    min(860, int(avail.height() * 0.85)) if avail is not None else 700)
        self.setMinimumSize(420, 320)
        self.worker = None
        self._made = {}                  # the crowns made here, of this project: {name: [areas it was given, raw px]}
        self._usage = (None, [])         # see _past
        self._settings_of = ""           # the project file the settings were read from; None: no project
        self._listed = None              # what the polygon list was filled from
        self._typical = dict(TYPICAL)
        self._unit = "m"
        self._stage, self._t0 = ("ask", 0, 0), 0.0
        self._build()
        self._load_connection()
        self.refresh()
        self._clock = QtCore.QTimer(self)
        self._clock.setInterval(1000)
        self._clock.timeout.connect(self._tick)
        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._abandon)

    # ------------------------------------------------------------------ UI
    def _build(self):
        # The settings scroll; the summary, progress, log and buttons stay put
        # at the bottom, so Start/Stop/Close are visible on any screen.
        outer = QtWidgets.QVBoxLayout(self)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        content = QtWidgets.QWidget()
        scroll.setWidget(content)
        outer.addWidget(scroll, 1)
        lay = QtWidgets.QVBoxLayout(content)
        lay.setContentsMargins(0, 0, 6, 0)
        intro = QtWidgets.QLabel(HELP_INTRO)
        intro.setWordWrap(True)
        intro.setTextFormat(QtCore.Qt.RichText)
        lay.addWidget(intro)

        # --- where --------------------------------------------------------------
        box = QtWidgets.QGroupBox("1. Where")
        form = QtWidgets.QFormLayout(box)
        self.image_combo = QtWidgets.QComboBox()
        self.image_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.image_combo.currentIndexChanged.connect(self._on_image)
        form.addRow("Image:", self.image_combo)
        row = QtWidgets.QHBoxLayout()
        self.area_combo = QtWidgets.QComboBox()
        for text, data in (("What is on screen now", AREA_VIEW), ("Inside a polygon:", AREA_POLYGON),
                           ("The whole image", AREA_IMAGE)):
            self.area_combo.addItem(text, data)
        self.area_combo.setToolTip("Every tree whose centre lies in the area is outlined, whole.")
        self.area_combo.currentIndexChanged.connect(self._on_area)
        self.polygon_combo = QtWidgets.QComboBox()
        self.polygon_combo.setEditable(True)
        self.polygon_combo.setInsertPolicy(QtWidgets.QComboBox.NoInsert)
        self.polygon_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.polygon_combo.completer().setCompletionMode(QtWidgets.QCompleter.PopupCompletion)
        self.polygon_combo.completer().setFilterMode(QtCore.Qt.MatchContains)
        self.polygon_combo.setToolTip("The polygons of this image, the biggest first. Type to search.")
        self.polygon_combo.currentTextChanged.connect(self._update_summary)
        row.addWidget(self.area_combo)
        row.addWidget(self.polygon_combo, 1)
        form.addRow("Area:", row)
        row = QtWidgets.QHBoxLayout()
        self.from_spin, self.to_spin = QtWidgets.QDoubleSpinBox(), QtWidgets.QDoubleSpinBox()
        for s in (self.from_spin, self.to_spin):
            s.setDecimals(1)
            s.setRange(0.1, 20000.0)
            s.setToolTip("The middle of the two sets how much of the forest goes into one picture: Claude sees such a "
                         "crown about 200 pixels wide. 8 to 13 m is what this was tested with; a wide range like 1 to "
                         "31 m gives coarser pictures. When the image has %d or more crowns drawn by you, Claude is "
                         "told how wide those are." % co.MIN_FOR_SIZES)
            s.valueChanged.connect(self._on_typical)
        row.addWidget(self.from_spin)
        row.addWidget(QtWidgets.QLabel("to"))
        row.addWidget(self.to_spin)
        row.addWidget(QtWidgets.QLabel("wide"))
        row.addStretch(1)
        form.addRow("Most crowns are:", row)
        lay.addWidget(box)

        # --- the forest ------------------------------------------------------------
        box = QtWidgets.QGroupBox("2. What Claude should know")
        form = QtWidgets.QFormLayout(box)
        self.scene_edit = QtWidgets.QLineEdit(co.Options.scene)
        self.scene_edit.setToolTip("What the image shows, in English, e.g. tropical forest, savanna, apple orchard.")
        form.addRow("The image shows:", self.scene_edit)
        self.note_edit = QtWidgets.QPlainTextEdit()
        self.note_edit.setMaximumHeight(54)
        self.note_edit.setPlaceholderText("Optional, e.g. The dry season has started: many big trees are leafless. "
                                          "Lianas cover some crowns; count them as part of the tree.")
        form.addRow("Also tell it:", self.note_edit)
        self.example_check = QtWidgets.QCheckBox("Show it some of my own crowns as an example")
        self.example_check.setToolTip("The spot of this image with the most crowns drawn by you is added as a second "
                                      "picture, outside the area if it can be. It needs %d crowns close together."
                                      % co.MIN_FOR_EXAMPLE)
        self.example_check.toggled.connect(self._update_summary)
        self.palm_check = QtWidgets.QCheckBox("Leave out palms")
        form.addRow(self.example_check)
        form.addRow(self.palm_check)
        lay.addWidget(box)

        # --- which Claude, and how ----------------------------------------------------
        box = QtWidgets.QGroupBox("3. Which Claude, and how")
        grid = QtWidgets.QGridLayout(box)
        self.backend_combo = QtWidgets.QComboBox()
        self.cli_path = ca.find_claude_cli()
        self.backend_combo.addItem("My Claude login (Claude Code, no API key)", "claude-cli")
        self.backend_combo.addItem("Anthropic API key (billed per call)", "api")
        self.backend_combo.currentIndexChanged.connect(self._sync_backend)
        self.key_edit = QtWidgets.QLineEdit()
        self.key_edit.setEchoMode(QtWidgets.QLineEdit.Password)
        self.key_edit.setPlaceholderText("sk-ant-… (or set ANTHROPIC_API_KEY)")
        self.remember = QtWidgets.QCheckBox("Remember on this computer")
        # kept as soon as it is given, not only when a run starts: these signals come from the user alone
        self.key_edit.textEdited.connect(self._keep_connection)
        self.remember.clicked.connect(self._keep_connection)
        self.backend_combo.activated.connect(self._keep_connection)
        self.setup_btn = QtWidgets.QPushButton("Set up and test…")
        self.setup_btn.setAutoDefault(False)
        self.setup_btn.clicked.connect(lambda: self.pt.show_claude_connection(self))
        self.model_edit = QtWidgets.QComboBox()
        self.model_edit.setEditable(True)
        self.model_edit.addItems(co.MODELS)
        self.model_edit.setToolTip(
            "Opus finds trees best: on 53 hand-drawn crowns it found 77 %, Haiku 55 %, both at a high effort. Haiku costs "
            "about a fortieth. "
            "Sonnet costs half of Opus: at low effort it found 49 % of 111 crowns on another photo, and 70 % with the "
            "refine pass, which was tested with Sonnet only.")
        self.model_edit.currentTextChanged.connect(self._update_summary)
        self.mode_combo = QtWidgets.QComboBox()
        self.mode_combo.addItem("Claude clicks on each tree, Smart Canopy draws the edge", co.MODE_CLICKS)
        self.mode_combo.addItem("Claude draws the outlines itself", co.MODE_OUTLINE)
        self.mode_combo.setToolTip(
            "On the same clicks, Smart Canopy's edges fit hand-drawn crowns a little better than a plain shape round "
            "the clicks (mean IoU 0.68 against 0.65). Outlines drawn by Claude scored about the same in one small "
            "test and cost a little more.")
        self.refine_combo = QtWidgets.QComboBox()
        self.refine_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        for text, data in (("No: one look at each picture", REFINE_NO),
                           ("Yes: then each crown from close by, and a search for missed trees", REFINE_YES),
                           ("Only that, for the crowns made here before", REFINE_ONLY)):
            self.refine_combo.addItem(text, data)
        self.refine_combo.setToolTip(REFINE_TIP)
        self.refine_combo.currentIndexChanged.connect(self._update_summary)
        self.effort_combo = QtWidgets.QComboBox()
        self.effort_combo.addItem("The model's default (medium)", "")
        for e in co.EFFORTS:
            self.effort_combo.addItem(e, e)
        self.effort_combo.setToolTip("How long Claude thinks. Opus was tested at a high effort, Sonnet at low. High took "
                                     "about 5 times as many tokens as the default on a few pictures, so it costs and "
                                     "takes that much more. How many trees Opus finds at its default was not measured.")
        self.effort_combo.currentIndexChanged.connect(self._update_summary)
        self.parallel_spin = QtWidgets.QSpinBox()
        self.parallel_spin.setRange(1, 8)
        self.parallel_spin.setToolTip("Pictures sent at the same time. Fewer if you run into rate limits.")
        self.parallel_spin.valueChanged.connect(self._update_summary)
        self.again_check = QtWidgets.QCheckBox("Ask again for pictures that were answered before")
        self.again_check.setToolTip("Answers are kept in the project (%s): the same picture with the same settings is "
                                    "not paid for twice. Tick this for a second opinion." % CACHE_DIR)
        for r, (label, widgets) in enumerate((
                ("Use:", (self.backend_combo, self.setup_btn)), ("API key:", (self.key_edit, self.remember)),
                ("Model:", (self.model_edit,)), ("Outlines:", (self.mode_combo,)),
                ("Refine pass:", (self.refine_combo,)), ("Effort:", (self.effort_combo,)),
                ("At the same time:", (self.parallel_spin,)))):
            grid.addWidget(QtWidgets.QLabel(label), r, 0)
            for c, w in enumerate(widgets):
                grid.addWidget(w, r, 1 + c, 1, 2 if len(widgets) == 1 else 1)
        grid.addWidget(self.again_check, 7, 1, 1, 2)
        self.backend_note = _hint("")
        grid.addWidget(self.backend_note, 8, 0, 1, 3)
        grid.setColumnStretch(1, 1)
        lay.addWidget(box)

        # --- the new crowns ----------------------------------------------------------
        box = QtWidgets.QGroupBox("4. The new crowns")
        form = QtWidgets.QFormLayout(box)
        self.prefix_edit = QtWidgets.QLineEdit("claude")
        self.prefix_edit.setToolTip("claude gives claude_001, claude_002, … Numbers already used are skipped.")
        form.addRow("Names start with:", self.prefix_edit)
        self.skip_check = QtWidgets.QCheckBox("Leave out trees that are outlined already")
        self.skip_check.setToolTip("Untick it to compare: all trees are then outlined, and the window tells how many of "
                                   "your own crowns in the area Claude found and how well they overlap.")
        form.addRow(self.skip_check)
        lay.addWidget(box)
        lay.addStretch(1)

        # --- pinned bottom ----------------------------------------------------------
        self.summary = QtWidgets.QLabel()
        self.summary.setWordWrap(True)
        outer.addWidget(self.summary)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setVisible(False)
        outer.addWidget(self.progress)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(110)
        outer.addWidget(self.log)
        row = QtWidgets.QHBoxLayout()
        self.preview_btn = QtWidgets.QPushButton("Show what Claude gets…")
        self.preview_btn.setToolTip("Makes the first picture and shows it here. Nothing is sent.")
        self.preview_btn.clicked.connect(self._preview)
        self.start_btn = QtWidgets.QPushButton("Outline crowns")
        self.start_btn.setDefault(True)
        self.start_btn.clicked.connect(self._start)
        self.stop_btn = QtWidgets.QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._stop)
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(self.close)
        row.addWidget(self.preview_btn)
        row.addStretch(1)
        for b in (self.start_btn, self.stop_btn, close):
            row.addWidget(b)
        outer.addLayout(row)

    # ------------------------------------------------------------ settings
    def _project_file(self):
        pf = getattr(self.pt, "project_folder", None)
        return os.path.join(os.fspath(pf), PROJECT_FILE) if pf else None

    def _load_connection(self):
        s = QtCore.QSettings(*SETTINGS_ID)
        saved, key = s.value(BACKEND_SETTING, "", type=str), s.value(KEY_SETTING, "", type=str)
        self.backend_combo.setCurrentIndex(max(0, self.backend_combo.findData(
            saved or ("claude-cli" if self.cli_path else "api"))))
        self.model_edit.setCurrentText(s.value(MODEL_SETTING, "", type=str) or co.MODEL)
        if key:
            self.key_edit.setText(key)
            self.remember.setChecked(True)
        self._sync_backend()

    def _load_settings(self):
        """The project's settings; once per project."""
        before, path, data = self._settings_of, self._project_file(), {}
        if path == before:
            return
        self._settings_of = path
        if path and os.path.isfile(path):
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    data = json.load(fh) or {}
            except (OSError, ValueError):
                logging.warning("could not read %s", path, exc_info=True)
        elif before is None:             # the project was saved just now: what is set here stays
            return
        made = data.get("made") or {}
        self._made = made if isinstance(made, dict) else {name: [] for name in made}      # a list until 2026-12-25
        self._typical = {u: tuple((data.get("typical") or {}).get(u) or v) for u, v in TYPICAL.items()}
        self.scene_edit.setText(data.get("scene") or co.Options.scene)
        self.note_edit.setPlainText(data.get("note") or "")
        self.prefix_edit.setText(data.get("prefix") or "claude")
        self.example_check.setChecked(bool(data.get("example", True)))
        self.palm_check.setChecked(bool(data.get("skip_palms", True)))
        self.skip_check.setChecked(bool(data.get("skip_existing", True)))
        self.parallel_spin.setValue(int(data.get("parallel") or co.Options.parallel))
        self.mode_combo.setCurrentIndex(max(0, self.mode_combo.findData(data.get("mode"))))
        self.effort_combo.setCurrentIndex(max(0, self.effort_combo.findData(data.get("effort") or "")))
        self.refine_combo.setCurrentIndex(max(0, self.refine_combo.findData(data.get("refine") or REFINE_NO)))

    def _save_settings(self):
        path = self._project_file()
        if path:
            data = {"version": 1, "scene": self.scene_edit.text().strip(), "note": self.note_edit.toPlainText().strip(),
                    "typical": self._typical, "prefix": self.prefix_edit.text().strip(),
                    "example": self.example_check.isChecked(), "skip_palms": self.palm_check.isChecked(),
                    "skip_existing": self.skip_check.isChecked(), "parallel": self.parallel_spin.value(),
                    "mode": self.mode_combo.currentData(), "effort": self.effort_combo.currentData(),
                    "refine": self.refine_combo.currentData(),
                    "made": self._made}
            try:
                with open(path + ".tmp", "w", encoding="utf-8") as fh:
                    json.dump(data, fh, indent=1)
                os.replace(path + ".tmp", path)
            except OSError:
                logging.warning("could not save %s", path, exc_info=True)
        s = QtCore.QSettings(*SETTINGS_ID)
        s.setValue(MODEL_SETTING, self._model())
        save_connection(self._backend(), self.key_edit.text(), self.remember.isChecked(), s)

    def _backend(self):
        return self.backend_combo.currentData()

    def _model(self):
        return self.model_edit.currentText().strip() or co.MODEL

    def _keep_connection(self, *_):
        save_connection(self._backend(), self.key_edit.text(), self.remember.isChecked(),
                        QtCore.QSettings(*SETTINGS_ID))
        self._sync_backend()

    def _sync_backend(self, *_):
        api = self._backend() == "api"
        self.key_edit.setEnabled(api)
        self.remember.setEnabled(api)
        if api:
            self.backend_note.setText(
                key_note(self.key_edit.text(), self.remember.isChecked()) +
                "Billed per call on your Anthropic API account. The key stays on this computer and is saved only if you "
                "tick 'Remember'. If a safety check stops a picture by mistake, another Claude model answers it; the "
                "log says so.")
        elif self.cli_path:
            self.backend_note.setText(
                "Runs Claude Code on your Claude login: no API bill, but it counts against your plan's usage limits. If "
                "it says you are not signed in, press Set up and test, then Sign in.")
            self.backend_note.setToolTip(self.cli_path)
        else:
            self.backend_note.setText("Claude Code was not found on this computer; use an API key instead, or install "
                                      "Claude Code and sign in.")
        self._update_summary()

    # ----------------------------------------------------- image and area
    def event(self, e):
        if e.type() == QtCore.QEvent.WindowActivate and self.worker is None:
            self.refresh()               # the view, the polygons or the root may have changed
        return super().event(e)

    def refresh(self):
        """The images on screen, their polygons and the project's settings, as they are now."""
        self._load_settings()
        fps, now = [], self._fp()
        for d in getattr(self.pt, "viewer_widgets", None) or []:
            fp = getattr(d.get("image_data"), "filepath", None)
            if fp and fp not in fps:
                fps.append(fp)
        if fps != [self.image_combo.itemData(i) for i in range(self.image_combo.count())]:
            self.image_combo.blockSignals(True)
            self.image_combo.clear()
            for fp in fps:
                self.image_combo.addItem(os.path.basename(str(fp)), fp)
            self.image_combo.setCurrentIndex(fps.index(now) if now in fps else 0)
            self.image_combo.blockSignals(False)
        self._on_image()

    def _fp(self):
        return self.image_combo.currentData()

    def _viewer(self, fp):
        return next((d["viewer"] for d in getattr(self.pt, "viewer_widgets", None) or []
                     if getattr(d.get("image_data"), "filepath", None) == fp), None)

    def _records(self, fp):
        """[(group, record)] of the image's polygons."""
        out = []
        for group, key in self.pt._poly_index_lookup(fp) if fp else []:
            rec = (self.pt.all_polygons.get(group) or {}).get(key)
            if isinstance(rec, dict) and dict.get(rec, "type", "polygon") == "polygon":
                out.append((group, rec))
        return out

    def _on_image(self, *_):
        fp = self._fp()
        recs = self._records(fp)
        groups = {g for g, _r in recs}
        if (fp, groups) != self._listed:
            self._listed = (fp, groups)

            def size(rec):
                try:
                    return float(np.prod(np.ptp(np.asarray(_ring_in_memory(rec)[0], float).reshape(-1, 2), axis=0)))
                except (ValueError, TypeError):
                    return 0.0
            names = [g for g, _r in sorted(recs, key=lambda q: -size(q[1]))]
            text = self.polygon_combo.currentText()
            self.polygon_combo.blockSignals(True)
            self.polygon_combo.clear()
            self.polygon_combo.addItems(names)
            if text in names:
                self.polygon_combo.setCurrentText(text)
            self.polygon_combo.blockSignals(False)
        self._unit = "m" if fp and self._ground(fp) else "px"
        for s, v in zip((self.from_spin, self.to_spin), self._typical[self._unit]):
            s.blockSignals(True)
            s.setSuffix(" m" if self._unit == "m" else " image px")
            s.setValue(float(v))
            s.blockSignals(False)
        self._on_area()

    def _on_typical(self, *_):
        self._typical[self._unit] = (self.from_spin.value(), self.to_spin.value())
        self._update_summary()

    def _on_area(self, *_):
        self.polygon_combo.setEnabled(self.area_combo.currentData() == AREA_POLYGON)
        self._update_summary()

    def _ground(self, fp, ring=None):
        """Ground size of the image's own pixels (m) in the middle of ``ring``; 0 when it has none."""
        g = CF.frame_for(fp, fetch_missing=False)
        if g is None or not g.located:
            return 0.0
        x, y = np.mean(ring, axis=0) if ring is not None else (g.raw_w / 2.0, g.raw_h / 2.0)
        return float(np.mean(CF.gsd_m(g, x, y)))

    def _area_ring(self, fp, ax, w, h):
        """(the area as Nx2 raw px, the polygon it is or None). ValueError: what is missing."""
        kind = self.area_combo.currentData()
        if kind == AREA_POLYGON:
            name = self.polygon_combo.currentText().strip()
            rec = dict(self._records(fp)).get(name)
            if rec is None:
                raise ValueError("Choose the polygon to work in." if not name else
                                 "This image has no polygon named '%s'." % name)
            try:
                return CF.record_to_raw(rec, ax, w, h), name
            except (ValueError, TypeError):
                raise ValueError("'%s' is not a single outline in image coordinates." % name)
        corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
        if kind == AREA_VIEW:
            viewer = self._viewer(fp)
            item = getattr(viewer, "_image", None)
            if item is None or item.pixmap().isNull():
                raise ValueError("The image is not on screen.")
            pw, ph = item.pixmap().width(), item.pixmap().height()
            seen = item.mapFromScene(viewer.mapToScene(viewer.viewport().rect()))
            corners = np.array([[min(max(p.x(), 0), pw), min(max(p.y(), 0), ph)] for p in seen]) * (w / pw, h / ph)
        return VA.record_to_raw_pts(corners, ax, w, h), None

    def _job(self, rows=False):
        """The run as the window is set now. ValueError: what is missing."""
        fp = self._fp()
        if not fp:
            raise ValueError("Open an image first.")
        ax, w, h = self.pt._align_raw_info(fp)
        if not (w and h):
            raise ValueError("The size of this image could not be read.")
        ring, group = self._area_ring(fp, ax, w, h)
        if co.polygon(ring) is None:
            raise ValueError("The area is empty.")
        ground = self._ground(fp, ring)
        lo, hi = sorted((self.from_spin.value(), self.to_spin.value()))
        scale = (lo + hi) / 2.0 / co.CROWN_PX / (ground or 1.0)
        folder = os.fspath(getattr(self.pt, "project_folder", None) or "")
        opt = co.Options(
            scale=scale, ground=ground, model=self._model(), mode=self.mode_combo.currentData(),
            effort=self.effort_combo.currentData(), scene=self.scene_edit.text().strip(),
            typical=(lo / (ground or 1.0) / scale, hi / (ground or 1.0) / scale), note=self.note_edit.toPlainText(),
            skip_palms=self.palm_check.isChecked(), example=self.example_check.isChecked(),
            skip_existing=self.skip_check.isChecked(), refine=self.refine_combo.currentData() == REFINE_YES,
            only_refine=self.refine_combo.currentData() == REFINE_ONLY, parallel=self.parallel_spin.value(),
            cache_dir=os.path.join(folder, CACHE_DIR) if folder else "", ask_again=self.again_check.isChecked())
        job = _Job(fp, dict(ax or {}), (w, h), ring, opt, folder, self.prefix_edit.text().strip() or "claude")
        if rows:
            for g, rec in self._records(fp):
                if g != group:
                    pts, path = _ring_in_memory(rec)
                    props = None if path else dict.get(rec, "properties") or {}
                    job.rows.append((g, {k: dict.get(rec, k) for k in ("coord_space", "image_ref_size", "image_size",
                                                                       "pixmap_size") if dict.get(rec, k)},
                                     pts, path, props, self._made.get(g, [] if props and props.get(MADE_KEY) else None)))
        return job

    def _past(self, folder):
        """What the questions of this project have taken so far, for the estimates."""
        try:
            key = (folder, os.path.getmtime(os.path.join(folder, co.USAGE_FILE)))
        except OSError:
            return []
        if self._usage[0] != key:
            self._usage = (key, co.past_usage(folder))
        return self._usage[1]

    def _mine(self, job):
        """The crowns in the area that were made here."""
        area = co.polygon(job.ring)
        return [k for k in _known_crowns([r for r in job.rows if r[-1] is not None], job.ax, *job.wh)
                if area.contains(k.shape.centroid)]

    def _outlook(self, job):
        """The co.Outlook of a run, before the image is read. ValueError: there is nothing to do."""
        opt, crowns = job.opt, None
        pics = co.plan_pictures(co.polygon(job.ring), opt.scale, job.wh, opt.margin)
        if not pics:
            raise ValueError("The area lies outside the image.")
        if opt.only_refine:
            crowns = len(self._mine(job))
            if not crowns:
                raise ValueError("No crowns made here lie in this area.")
        return co.estimate(co.Plan(pics, (), b"?" if opt.example else b""), opt, self._past(opt.cache_dir),
                           self._backend() != "api", crowns)

    def _update_summary(self, *_):
        if not hasattr(self, "log"):              # still building the widgets
            return
        try:
            job = self._job(rows=self.refine_combo.currentData() == REFINE_ONLY)
            look = self._outlook(job)
        except ValueError as exc:
            self.summary.setText(str(exc))
            return
        where = coarse = ""
        if job.opt.ground:
            cm = job.opt.scale * job.opt.ground * 100
            where = " (%.2f ha%s)" % (co.polygon(job.ring).area * job.opt.ground ** 2 / 1e4,
                                      "" if job.opt.only_refine else " at %.1f cm per pixel" % cm)
            if cm > 100 * TYPICAL["m"][1] / co.CROWN_PX and not job.opt.only_refine:
                coarse = " These pictures are coarse: of 111 crowns in a test, Sonnet found 54 at 8.1 cm per pixel and " \
                         "69 at 5.3 cm, for up to twice the price. Smaller numbers at 'Most crowns are' make them finer."
        self.summary.setText("<b>%s</b>%s with <b>%s</b>: %s.%s" % (
            _what(look), where, self._model(), _takes(look, self._backend() == "api"), coarse))

    # ------------------------------------------------------------------ run
    def _log(self, text):
        self.log.appendPlainText(text)

    def _launch(self, job, client):
        self.worker = w = _Worker(job, client, self)
        w.message.connect(self._log)
        w.progress.connect(self._on_progress)
        w.previewed.connect(self._on_preview)
        w.result.connect(self._on_result)
        w.failed.connect(self._on_failed)
        w.finished.connect(self._on_thread_end)
        w.finished.connect(w.deleteLater)
        for b in (self.start_btn, self.preview_btn):
            b.setEnabled(False)
        self.stop_btn.setEnabled(client is not None)
        w.start()

    def _preview(self):
        try:
            job = self._job(rows=True)
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Outline crowns", str(exc))
            return
        self._launch(job, None)

    def _on_preview(self, made):
        self.preview = PreviewDialog(made, parent=self)
        self.preview.show()

    def _start(self):
        try:
            job = self._job(rows=True)
            if not job.folder:
                raise ValueError("Open or save a project first: the crowns are stored in it.")
            look = self._outlook(job)
            client = ca.make_client(self.key_edit.text().strip() or None) if self._backend() == "api" \
                else ca.make_backend("claude-cli")
        except (ValueError, RuntimeError) as exc:
            QtWidgets.QMessageBox.warning(self, "Outline crowns", str(exc))
            return
        replaced = ""
        if job.opt.only_refine:
            unsure = sum(not k.made_areas for k in self._mine(job))
            replaced = "\n\nThe crowns made here before in this area get new outlines, except those you have corrected " \
                       "since. Undo brings the old ones back."
            if unsure:
                replaced += " %d of them were made before corrections could be recognised: if you corrected any of those, " \
                            "it gets a new outline too." % unsure
        takes = _takes(look, self._backend() == "api")
        if QtWidgets.QMessageBox.question(
                self, "Send pictures to Claude?",
                "%s will be sent to Anthropic's servers (model %s), from %s.%s\n\nThis takes %s.%s\n\nDo you want to "
                "continue?" % (
                    _what(look).capitalize(), job.opt.model, os.path.basename(str(job.fp)),
                    " An example picture goes along if enough crowns you outlined lie close together."
                    if job.opt.example and not job.opt.only_refine else "", takes, replaced),
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No) != QtWidgets.QMessageBox.Yes:
            return
        self._save_settings()
        self._t0 = time.monotonic()
        self._on_progress(*(("close", 0, look.close_ups[0]) if job.opt.only_refine else ("ask", 0, look.pictures)))
        self.progress.setVisible(True)
        self._clock.start()
        self._log("%s, model %s." % (os.path.basename(str(job.fp)), job.opt.model))
        self._launch(job, client)

    def _on_progress(self, stage, done, total):
        self._stage = (stage, done, total)
        self.progress.setRange(0, max(1, total))
        self.progress.setValue(done)
        self._tick()

    def _tick(self):
        stage, done, total = self._stage
        t = int(time.monotonic() - self._t0)
        self.progress.setFormat("%s, %d:%02d" % (STAGES[stage] % (done, total), t // 60, t % 60))

    def _stop(self):
        if self.worker is not None:
            self.worker.stopper.stop()
            self.stop_btn.setEnabled(False)
            self._log("Stopping…")

    def _on_failed(self, text):
        self._log(text)
        QtWidgets.QMessageBox.warning(self, "Outline crowns", text)

    def _on_thread_end(self):
        self.worker = None
        self._clock.stop()
        self.progress.setVisible(False)
        for b in (self.start_btn, self.preview_btn):
            b.setEnabled(True)
        self.stop_btn.setEnabled(False)

    def _on_result(self, res):
        job, opt = self.worker.job, self.worker.job.opt
        cost = ", $%.2f" % res.cost if res.cost else ""
        parts = [] if opt.only_refine else ["%d of %d pictures answered" % (res.answered, res.pictures)]
        if opt.refine or opt.only_refine:
            parts += ["%d drawn again from close by" % res.redrawn,
                      "%d missed tree%s added" % (res.missed, "s" * (res.missed != 1))]
        self._log("%d crowns: %s, %d:%02d min%s." % (
            len(res.crowns), ", ".join(parts), *divmod(int(round(res.seconds)), 60),
            cost + (" at API prices" if cost and isinstance(self.worker.client, ca.CliClient) else "")))
        if res.failed:
            self._log("%d question(s) got no answer. Start again to ask for those: the other answers are kept and cost "
                      "nothing the second time." % len(res.failed))
        if res.score:
            self._log("Against your own %(n)d crowns in the area: %(found)d found (IoU 0.5 or more), mean IoU %(iou).2f."
                      % res.score)
        if res.problem:
            QtWidgets.QMessageBox.warning(
                self, "Outline crowns", "The refine pass ended early: %s\n\nThe crowns it had not reached keep the outlines "
                "they had. Start again later: what was answered costs nothing the second time." % res.problem)
        if not res.crowns or opt.only_refine and not (res.redrawn or res.missed):
            return
        text = "%s the %d crowns of the pictures answered so far?" % ("Use" if opt.only_refine else "Add", len(res.crowns))
        if res.stopped and QtWidgets.QMessageBox.question(
                self, "Stopped", text, QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.Yes) != QtWidgets.QMessageBox.Yes:
            return
        self._add(job, res)

    def _add(self, job, res):
        """The crowns as polygons of the image, in one undo step: new ones, and new outlines of those that have a name.
        Crowns that turned out to be a part of another one go, in a second step."""
        if os.fspath(getattr(self.pt, "project_folder", None) or "") != job.folder:
            self._log("Another project is open now, so nothing was added. Claude's answers are kept in the first one: "
                      "start there again.")
            return
        w, h = job.wh
        used = [int(m.group(1)) for m in (re.fullmatch(re.escape(job.prefix) + r"_(\d+)", g)
                                          for g in self.pt.all_polygons) if m]
        first, n_new = max(used, default=0) + 1, sum(not name for name in res.names)
        digits, there = max(3, len(str(first + n_new - 1))), dict(self._records(job.fp))
        by = job.opt.model + (" + Smart Canopy" if job.opt.mode == co.MODE_CLICKS else "") \
            + (", refined" if job.opt.refine or job.opt.only_refine else "")
        new, fresh = {}, []
        for raw, name in zip(res.crowns, res.names):
            if name and name not in there:       # the user deleted or renamed it meanwhile
                continue
            props = _properties(there[name]) if name else {}
            if not name:
                name = "%s_%0*d" % (job.prefix, digits, first + len(fresh))
                fresh.append(name)
            pts = VA.raw_to_record_pts(raw, job.ax, w, h)
            new[name] = {job.fp: {"points": [(float(x), float(y)) for x, y in pts], "name": name, "type": "polygon",
                                  "coord_space": "image", "image_ref_size": {"w": w, "h": h},
                                  "properties": {**props, MADE_KEY: by}}}
            self._made[name] = [*self._made.get(name, ()), round(co.polygon(raw).area, 1)][-5:]     # undo goes back
        gone = [name for name in res.same if name in there]

        def added(n_ok, n_err):
            if gone:
                self.pt.delete_polygons_on_files(gone, [job.fp], title="Removing double crowns")
            again = len(new) - len(fresh)
            told = ["%d crown%s a new outline" % (again, " has" if again == 1 else "s have")] if again else []
            told += ["added " + " to ".join(dict.fromkeys((fresh[0], fresh[-1])))] if fresh else []
            told += ["removed %d that turned out to be part of another crown" % len(gone)] if gone else []
            text = ", ".join(told)
            self._log("%s%s%s. Undo%s." % (text[:1].upper(), text[1:], "" if n_ok == len(new) else
                                           " (only %d of %d were saved)" % (n_ok, len(new)),
                                           " twice brings back what was there" if gone else " takes it back"))
        self._save_settings()
        self.pt.import_polygons_bulk(new, parent_widget=self, on_done=added,
                                     title="Refining crowns" if job.opt.only_refine else "Adding crowns")

    # ------------------------------------------------------------------ end
    def _abandon(self):
        """Give a run up: the application or the window is closing."""
        if self.worker is not None:
            self.worker.stopper.stop(now=True)
            self.worker.wait(5000)

    def closeEvent(self, event):
        if self.worker is not None and self.worker.client is not None and QtWidgets.QMessageBox.question(
                self, "Outline crowns", "Claude is still working. Stop it and close?\n\nPictures answered so far are kept: "
                "they cost nothing the next time.",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No) != QtWidgets.QMessageBox.Yes:
            event.ignore()
            return
        self._abandon()
        super().closeEvent(event)


def _properties(rec):
    """The properties of a crown, from its file when that has not been read."""
    path = _ring_in_memory(rec)[1]
    return dict(((polygon_lod.read_sidecar(path) or {}) if path else rec).get("properties") or {})


def _ring_in_memory(rec):
    """(outline, file of the exact one or None): the coarse outline of a crown whose file has not been
    read, without reading it."""
    if isinstance(rec, polygon_lod.LazyPolygonRecord) and not rec.is_materialised:
        return dict.get(rec, "display_points"), rec.source_path
    return dict.get(rec, "points"), None
