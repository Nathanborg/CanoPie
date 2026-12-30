"""
"Annotate crowns with Claude" (Modules): leaf cover and status of crowns on every date, as Annotator values.

The crowns are the rows selected in a list that works as the Polygon Manager's (polygon_list.py). Each is asked about
on all its dates in one go, following the outline drawn first (crown_series.py: the method, and how well it did). The
values go into the Annotator properties of each polygon, and with them into the polygon files, the shapefiles and the
CSV. One that is there already is not asked for, unless that is ticked. When a tree died is read from its series.

What is set here is kept in <project>/crown_annotator.json. How Claude is reached is set in Modules > Claude
connection, for every window that asks it; the functions for that are here too.
"""
import bisect
import copy
import csv
import functools
import html
import itertools
import json
import logging
import os
import time
from dataclasses import dataclass

import numpy as np
from PyQt5 import QtCore, QtWidgets

from . import annotator as annot
from . import canopy_finder as CF
from . import canopy_finder_dialog as D
from . import crown_annotator as ca
from . import crown_series as CS
from . import polygon_lod

SETTINGS_ID = ("CanoPie", "CanoPie")
KEY_SETTING = "crown_annotator/api_key"
BACKEND_SETTING = "crown_annotator/backend"
MODEL_SETTING = "crown_annotator/series_model"
PROJECT_FILE = "crown_annotator.json"
PROJECT_VERSION = 3


# --------------------------------------------------------------------------------
# How Claude is reached
# --------------------------------------------------------------------------------
def saved_connection(settings=None):
    """(backend, key) as saved; "" for what is not."""
    s = QtCore.QSettings(*SETTINGS_ID) if settings is None else settings
    return s.value(BACKEND_SETTING, "", type=str), s.value(KEY_SETTING, "", type=str)


def connection():
    """(backend, key) to use: as saved; where nothing is, an API key when there is one, else the Claude login."""
    backend, key = saved_connection()
    return backend or ("api" if key or os.environ.get("ANTHROPIC_API_KEY") else "claude-cli"), key


def connect(pt, parent):
    """What asks Claude (crown_annotator.make_backend), None when it cannot be reached: the user was told. A missing API
    key is asked for in the Claude connection window."""
    if connection() == ("api", "") and not os.environ.get("ANTHROPIC_API_KEY"):
        pt.show_claude_connection(parent)
        if connection() == ("api", ""):
            return None
    try:
        backend, key = connection()
        return ca.make_backend(backend, key or None)
    except RuntimeError as e:
        QtWidgets.QMessageBox.warning(parent, parent.windowTitle(), "%s\n\nModules > Claude connection sets this up." % e)
        return None


def show_saved_connection(dlg):
    """Put the saved connection into the fields of the outline window."""
    backend, key = saved_connection()
    if backend:
        dlg.backend_combo.setCurrentIndex(max(0, dlg.backend_combo.findData(backend)))
    if key or dlg.remember.isChecked():          # a key that was typed but not to be remembered stays
        dlg.key_edit.setText(key)
        dlg.remember.setChecked(bool(key))
    dlg._sync_backend()


def save_connection(backend, key, remember, settings=None):
    """How Claude is reached, for every window that asks it. The key is kept only when `remember` is ticked."""
    s = QtCore.QSettings(*SETTINGS_ID) if settings is None else settings
    s.setValue(BACKEND_SETTING, backend)
    if backend == "api":
        if remember and key.strip():
            s.setValue(KEY_SETTING, key.strip())
        elif key.strip() or remember:     # an empty, unticked field is a window that never had the key
            s.remove(KEY_SETTING)
    s.sync()


def key_note(key, remember):
    """Whether the key in the field is kept, for the line under it."""
    if not key.strip():
        return ""
    return "The key is saved on this computer. " if remember else \
        "THE KEY IS NOT SAVED: tick 'Remember on this computer' to keep it. "


def _hint(text):
    lab = QtWidgets.QLabel(text)
    lab.setWordWrap(True)
    lab.setStyleSheet("color:#666;")
    return lab


# --------------------------------------------------------------------------------
# The fields of a project
# --------------------------------------------------------------------------------
MODELS = (("Sonnet 5.6", "claude-sonnet-5-6"), ("Opus 5.6", "claude-opus-5-6"), ("Haiku 5.5", "claude-haiku-5-5"))
KIND_LABELS = ((ca.KIND_NUMBER, "Number"), (ca.KIND_CHOICE, "Categories"), (ca.KIND_BOOL, "Yes / no"))
#: the id of a field the user added starts with this
OWN = "own: "
#: properties of a polygon beside those of the fields: the date it is dead from; why the user should look at it
DEAD_SINCE_KEY, CHECK_KEY = "dead since", "claude check"
#: what was kept beside the answers until 2026-12; it goes when they are replaced
OLD_NOTES = ("claude_note", "claude_crown_note")
#: the raw frames' flight in the list of images (Annotator > Raw frames): it is not a file
RAW_KEY = "rawframes://flight"
#: what the note about the place said until 2026-12 when nobody had written one
OLD_PLACE = "RGB orthophotos from UAV surveys of a tropical forest. The images come from different surveys and dates."

#: said of crown-dates that cannot be sent
ODD = "%s left out: the image or the polygon's file cannot be read, or the crown is not a polygon of one part."

#: words that find the Annotator property a project already has for a built-in field ("!word": it is not that one)
MATCH_WORDS = {"leaf cover": ("leaf", "!age", "!new", "!total", "!young", "!old"), "flower cover": ("flow",),
               "fruit cover": ("fruit",), "liana cover": ("lian",), "dead": ("dead", "alive", "mortal", "!days", "!since"),
               "image quality": ("image quality", "image_quality"), "days dead": ("days dead", "days_dead"),
               "crown status": ("crown status", "crown_status"), "gap": ("gap",), "fine twigs": ("twig",),
               "leaf age": ("leaf age", "leaf_age", "leafage", "!new"),
               "new flush": ("new flush", "new_flush", "flushed"),
               "new leaf age": ("new leaf age", "new_leaf_age", "new leaves age", "flush age"),
               "same crown": ("same crown", "same_crown", "same tree", "same_tree"),
               "confidence": ("claude confidence",)}


def _name_matches(name, words):
    """Does a property name match a built-in field's MATCH_WORDS?"""
    n = str(name).lower()
    return any(w in n for w in words if w[0] != "!") and not any(w[1:] in n for w in words if w[0] == "!")


def property_name(f, properties):
    """The Annotator property a built-in field fills: the one of its name, else one of its kind that is clearly meant
    for the same. A property "status" for something else is left alone."""
    same = next((p for p in properties if p["name"].lower() == f["name"]), None)
    if f["id"] == "status":
        mine = same is None or same["kind"] == annot.KIND_CATEGORICAL and set(same["choices"]) & set(f["choices"])
        return (same["name"] if same else "status") if mine else "claude status"
    kind = annot.KIND_NUMERIC if f["kind"] == ca.KIND_NUMBER else annot.KIND_CATEGORICAL
    like = same or next((p for p in properties if p["kind"] == kind
                         and _name_matches(p["name"], MATCH_WORDS.get(f["id"], (f["name"],)))), None)
    return like["name"] if like else f["name"]


def _from_old(fields, defaults_version):
    """The fields of a project file written before version 3 as that one has them: a built-in field by its id, with the
    name, the tick and the range the project gave it. Its text was replaced at every new version of CanoPie, so only one
    that differs from the last of them was written by the user."""
    out, seen = [], {"status"}
    for f in fields:
        name = str(f.get("name") or "")
        if name.lower() == "crown present":
            continue                                    # was asked for the death, which is read from the status now
        d = next((d for d in ca.DEFAULT_FIELDS if d["id"] not in seen and d["kind"] == f.get("kind") and (
            name.lower() == d["name"] or _name_matches(name, MATCH_WORDS.get(d["id"], (d["name"],))))), None)
        if d is None:
            out.append({"id": OWN + name, **{k: f[k] for k in ("name", "kind", "use", "description", "min", "max", "nullable",
                                                               "share", "choices") if k in f}})
            continue
        seen.add(d["id"])
        g = {"id": d["id"], "name": name, "use": bool(f.get("use", True))}
        if d["id"] not in ("leaf cover", "crown status") and not d.get("compute"):
            g.update({k: f[k] for k in ("min", "max", "choices") if k in f and k in d})
            if defaults_version >= 8 and f.get("description"):
                g["description"] = f["description"]
        out.append(g)
    return out


def load_fields(data, properties):
    """The fields of a project: the built-in ones as it has them (always all of them, in their order), then its own.
    ``data``: what is in PROJECT_FILE."""
    saved = [f for f in data.get("fields") or () if isinstance(f, dict) and f.get("name")]
    if int(data.get("version") or 0) < PROJECT_VERSION:
        saved = _from_old(saved, int(data.get("defaults_version") or 0))
    by, own, fields = {f.get("id"): f for f in saved}, [f for f in saved if str(f.get("id")).startswith(OWN)], []
    for d in ca.DEFAULT_FIELDS:
        mine = by.get(d["id"]) or {"name": property_name(d, properties)}
        if d["id"] == "status" and any(f["name"].lower() == mine["name"].lower() for f in own):
            mine["name"] = "claude status"              # a field of that name was in the project before
        try:
            fields.append(ca.normalise_field({**d, **mine}))
        except ValueError as e:
            logging.warning("[annotate crowns] %s: CanoPie's own definition is used", e)
            fields.append(ca.normalise_field({**d, "name": mine["name"], "use": mine.get("use", d["use"])}))
    for f in own:
        try:
            fields.append(ca.normalise_field(f))
        except ValueError as e:
            logging.warning("[annotate crowns] a field of the project is left out: %s", e)
    for f in fields:
        if f["use"]:
            tick(fields, f, True)
    return fields


def fields_to_save(fields):
    """The fields for PROJECT_FILE: of a built-in one only what the user changed, so that it follows CanoPie's."""
    out = []
    for f in fields:
        d = ca.builtin(f["id"])
        d = ca.normalise_field(d) if d else {}
        out.append({k: v for k, v in f.items() if k in ("id", "name", "use") or d.get(k) != v})
    return out


def tick(fields, f, on):
    """Tick a field, and with it those it is computed from; without one of these it is not computed."""
    f["use"] = bool(on)
    for g in fields:
        if on and g["id"] in (f.get("needs") or ()) and not g["use"]:
            tick(fields, g, True)
        elif not on and f["id"] in (g.get("needs") or ()) and g["use"]:
            tick(fields, g, False)


def check_fields(used):
    """ValueError, for the user, when these ticked fields cannot be asked for."""
    names = [f["name"].lower() for f in used]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise ValueError("Two fields write to the same property: %s." % ", ".join(twice))
    for f in used:
        if f["kind"] == ca.KIND_CHOICE and [c.lower() for c in f["choices"]] == ["option a", "option b"]:
            raise ValueError("'%s' has no categories yet: type them, with commas between them." % f["name"])


def as_fraction(f, prop):
    """Does the Annotator keep this percentage as a fraction, 0 to 1? 85 is 0.85 there."""
    return prop is not None and f["kind"] == ca.KIND_NUMBER and prop["kind"] == annot.KIND_NUMERIC \
        and (f["min"], f["max"], prop["minimum"], prop["maximum"]) == (0, 100, 0, 1)


def range_text(f):
    return "%g-%g" % (f["min"], f["max"]) if f["kind"] == ca.KIND_NUMBER else ", ".join(f["choices"])


def read_range(f, text):
    """The field with the range or the categories typed; ValueError when they cannot be read."""
    if f["kind"] != ca.KIND_NUMBER:
        return ca.normalise_field({**f, "choices": text.split(",")})
    try:
        lo, hi = (float(v) for v in text.replace("–", "-").replace(" to ", "-").split("-"))
    except ValueError:
        raise ValueError("'%s': write the range as 0-100" % f["name"]) from None
    return ca.normalise_field({**f, "min": lo, "max": hi})


def redraw_table(project_folder):
    """{(crown, name of the image): (status, leaf cover or None)}: what Claude said when Find canopy drew the crowns
    again, the dates a tree was gone too (<project>/crown_redraw.csv)."""
    out = {}
    try:
        with open(os.path.join(os.fspath(project_folder or ""), "crown_redraw.csv"), newline="", encoding="utf-8-sig") as fh:
            for d in csv.DictReader(fh):
                if d.get("status") in CS.STATUSES:
                    out[d.get("crown"), d.get("image")] = d["status"], float(d["leaf_cover"]) if d.get("leaf_cover") else None
    except (OSError, ValueError, csv.Error):
        pass
    return out


# --------------------------------------------------------------------------------
# The window
# --------------------------------------------------------------------------------
@dataclass(eq=False)
class Date:
    """A crown on one image of its series."""
    group: object
    fp: str                              # the image, or RAW_KEY
    date: tuple                          # (year, month, day) or None
    key: str = ""                        # its polygon is all_polygons[group][key]; "": none, the tree was gone
    suffix: str = ""                     # RAW_KEY: its values are kept on the mosaic's polygon, as <name>@<date>
    frames: list = None                  # RAW_KEY: where the crown lies in the raw frames
    status: str = ""                     # what became of the tree, "" when that was not answered
    ask: bool = False
    missing: tuple = ()                  # the ids of the fields it had no value for when the run was started

    def label(self):
        return ca.date_label(self.date) or os.path.splitext(os.path.basename(self.fp))[0]


def _outline(rec):
    """The vertices of a polygon of one part, None for anything else."""
    try:
        a = np.asarray(rec.get("points") or [], np.float64)
    except (TypeError, ValueError):
        return None
    return a if a.ndim == 2 and a.shape[1] == 2 and len(a) >= 3 else None


def _as_typed(v):
    """A value of a polygon's properties as text, "" for nothing and for N/A."""
    return "" if v is None or v != v else str(v).strip()


def _n(n, what):
    return "%s %s%s" % (format(n, ","), what, "s" * (n != 1))


class CrownAnnotateDialog(QtWidgets.QDialog):
    ALL_ROOTS = "__all_roots__"
    FIRST = ""                                          # follow the outline drawn first

    def __init__(self, project_tab):
        super().__init__(project_tab)
        self.pt = project_tab
        self.setWindowTitle("Annotate crowns with Claude")
        self.setWindowFlag(QtCore.Qt.WindowContextHelpButtonHint, False)
        self.setStyleSheet(D.STYLE)
        self.worker = None                              # canopy_finder_dialog.ClaudeWorker, until its end was handled
        self._series, self._touched, self._problem = {}, set(), ""           # of the run
        self._typed = []                                # what was typed for the fields and the Annotator cannot read
        self._images, self._on, self._key = [], {}, None                     # of the project (_index)
        self._raw = None                                # (settings, PlacementStore, date) of the raw frames
        self._redrawn = (None, {})                      # (when crown_redraw.csv was written, what is in it)
        self._loading = False
        self._run_fields = []                           # a copy of the fields, as the run has them
        self._price_timer = QtCore.QTimer(self)
        self._price_timer.setSingleShot(True)
        self._price_timer.timeout.connect(self._show_price)
        self._load()
        self._build()
        self._index()
        self._fill_roots(self._start_root)
        self._saved = self._settings()
        area = (QtWidgets.QApplication.primaryScreen() or self).availableGeometry() \
            if QtWidgets.QApplication.primaryScreen() else QtCore.QRect(0, 0, 900, 800)
        self.resize(min(480, int(area.width() * 0.9)), min(680, int(area.height() * 0.85)))

    # ---------------- the widgets ----------------
    def _build(self):
        from .polygon_list import PolygonList
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 4)
        lay.setSpacing(4)
        row = QtWidgets.QHBoxLayout()
        self.root_combo = QtWidgets.QComboBox()
        self.root_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.root_combo.setToolTip("The images whose crowns are listed, one root or all. The images themselves are under "
                                   "'Images and dates'.")
        self.root_combo.currentIndexChanged.connect(lambda _i: self._root_chosen())
        row.addWidget(QtWidgets.QLabel("Root:"))
        row.addWidget(self.root_combo, 1)
        lay.addLayout(row)

        self.crowns = PolygonList(self.pt, self, "crowns")
        self.crowns.selection_changed.connect(self._changed)
        self.crowns.list_widget.setMinimumHeight(90)
        self.crowns.list_widget.setToolTip("The crowns selected are annotated: Ctrl+click or Shift+click for several, "
                                           "Ctrl+A for all.")
        lay.addWidget(self.crowns, 1)

        box = QtWidgets.QGroupBox("Fill in")
        col = QtWidgets.QVBoxLayout(box)
        col.setSpacing(2)
        self.ticks = []                                 # the two fields that were tried: leaf cover and status
        for f, text in zip(self.fields, ("Leaf cover (%)", "Status: alive, leafless, dead, gone")):
            cb = QtWidgets.QCheckBox(text + ("" if f["name"] == f["id"] else ", in '%s'" % f["name"]))
            cb.setToolTip("<p>%s</p><p>Kept in the Annotator property '%s'.</p>" % (
                html.escape(f["description"]), html.escape(f["name"])))
            cb.toggled.connect(functools.partial(self._tick, f["id"]))
            self.ticks.append(cb)
            col.addWidget(cb)
        lay.addWidget(box)

        inner = QtWidgets.QWidget()
        sec = QtWidgets.QVBoxLayout(inner)
        sec.setContentsMargins(0, 0, 0, 0)
        sec.setSpacing(4)
        self.sec_fields = D.Section("More fields", "annotate_fields", folded=True)
        self.sec_images = D.Section("Images and dates", "annotate_images", folded=True)
        self.sec_claude = D.Section("Claude", "annotate_claude", folded=True)
        self._build_fields(self.sec_fields.body)
        self._build_images(self.sec_images.body)
        self._build_claude(self.sec_claude.body)
        self.scroll = D.SectionScroll()
        for s in (self.sec_fields, self.sec_images, self.sec_claude):
            sec.addWidget(s)
            s.toggled.connect(lambda _on: QtCore.QTimer.singleShot(0, self.scroll.updateGeometry))
        sec.addStretch(1)
        self.scroll.setWidget(inner)
        lay.addWidget(self.scroll)

        self.cb_again = QtWidgets.QCheckBox()
        self.cb_again.setToolTip("Off: only what is missing is asked for, and nothing that is there is changed.\n"
                                 "On: every date is asked again, and the values of the ticked fields are replaced, "
                                 "those entered by hand too.\nThe project keeps Claude's answers: a question that is "
                                 "the same as before, with the same pictures, costs nothing.")
        self.cb_again.toggled.connect(self._changed)
        lay.addWidget(self.cb_again)
        self.price = QtWidgets.QLabel()
        self.price.setWordWrap(True)
        lay.addWidget(self.price)
        self.progress = QtWidgets.QProgressBar()
        self.progress.hide()
        lay.addWidget(self.progress)
        self.report = QtWidgets.QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setMaximumHeight(130)
        self.report.hide()
        lay.addWidget(self.report)
        row = QtWidgets.QHBoxLayout()
        self.btn_start = QtWidgets.QPushButton("Annotate")
        self.btn_start.setObjectName("primary")
        self.btn_start.setDefault(True)
        self.btn_start.clicked.connect(self.start)
        self.btn_stop = QtWidgets.QPushButton("Stop")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop)
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(self.close)
        row.addWidget(self.btn_start)
        row.addWidget(self.btn_stop)
        row.addStretch(1)
        row.addWidget(close)
        lay.addLayout(row)
        for b in (self.btn_stop, close):
            b.setAutoDefault(False)

    def _build_fields(self, body):
        lay = QtWidgets.QVBoxLayout(body)
        lay.setContentsMargins(4, 2, 4, 2)
        lay.addWidget(_hint("Asked with the same pictures. How well Claude answers these was not measured: compare some with "
                            "your own eye first."))
        t = self.table = QtWidgets.QTableWidget(0, 3)
        t.setHorizontalHeaderLabels(["Annotator property", "Answer", "Range or categories"])
        t.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        t.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeToContents)
        t.verticalHeader().hide()
        t.verticalHeader().setDefaultSectionSize(20)
        t.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        t.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        t.setMinimumHeight(150)
        t.itemChanged.connect(self._field_edited)
        t.currentCellChanged.connect(lambda *_a: self._show_definition())
        lay.addWidget(t)
        self.definition = QtWidgets.QPlainTextEdit()
        self.definition.setMaximumHeight(76)
        self.definition.setPlaceholderText("What Claude is told: what counts, what does not, what 0 and the maximum mean.")
        self.definition.textChanged.connect(self._definition_edited)
        lay.addWidget(self.definition)
        row = QtWidgets.QHBoxLayout()
        self.btn_add = QtWidgets.QPushButton("Add field")
        menu = QtWidgets.QMenu(self.btn_add)
        for kind, label in KIND_LABELS:
            menu.addAction(label, functools.partial(self._add_field, kind))
        self.btn_add.setMenu(menu)
        self.btn_remove = QtWidgets.QPushButton("Remove")
        self.btn_remove.setToolTip("Takes a field you added off this list. Its values stay in the Annotator.")
        self.btn_remove.clicked.connect(self._remove_field)
        self.btn_reset = QtWidgets.QPushButton("Reset the text")
        self.btn_reset.setToolTip("CanoPie's own text, range and categories for this field")
        self.btn_reset.clicked.connect(self._reset_field)
        for b in (self.btn_add, self.btn_remove, self.btn_reset):
            b.setAutoDefault(False)
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        self._fill_fields()

    def _build_images(self, body):
        lay = QtWidgets.QVBoxLayout(body)
        lay.setContentsMargins(4, 2, 4, 2)
        self.image_list = QtWidgets.QListWidget()
        self.image_list.setMinimumHeight(130)
        self.image_list.setTextElideMode(QtCore.Qt.ElideMiddle)
        self.image_list.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.image_list.setDragDropMode(QtWidgets.QAbstractItemView.InternalMove)
        self.image_list.setToolTip("The crowns are asked about on the images ticked, from the first to the last: the order "
                                   "is that of time.\nAn image without a date in its name is at the end: drag it to its place.")
        self.image_list.itemChanged.connect(self._image_ticked)
        self.image_list.model().rowsMoved.connect(self._images_dragged)
        lay.addWidget(self.image_list)
        row = QtWidgets.QHBoxLayout()
        for text, what in (("All", lambda: self._tick_images(True)), ("None", lambda: self._tick_images(False)),
                           ("Sort by date", self._sort_images)):
            b = QtWidgets.QPushButton(text)
            b.setAutoDefault(False)
            b.clicked.connect(lambda _on, what=what: what())
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        self.follow = QtWidgets.QComboBox()
        self.follow.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.follow.setToolTip("The outline that tells Claude which tree to look for on the other dates. Best is the one you "
                               "drew by hand. A crown without a polygon on the image chosen is followed from the outline "
                               "drawn first.")
        self.follow.activated.connect(self._changed)
        row.addWidget(QtWidgets.QLabel("Follow each tree from:"))
        row.addWidget(self.follow, 1)
        lay.addLayout(row)
        self.place = QtWidgets.QLineEdit(self._place)
        self.place.setPlaceholderText("About the place and the pictures (may be empty): forest, sensor, pixel size")
        self.place.setToolTip("Claude is told this with every question.")
        self.place.textEdited.connect(self._changed)
        lay.addWidget(self.place)

    def _build_claude(self, body):
        lay = QtWidgets.QHBoxLayout(body)
        lay.setContentsMargins(4, 2, 4, 2)
        self.model = QtWidgets.QComboBox()
        for text, model in MODELS:
            self.model.addItem(text, model)
        saved = QtCore.QSettings(*SETTINGS_ID).value(MODEL_SETTING, CS.MODEL, type=str)
        self.model.setCurrentIndex(max(0, self.model.findData(saved)))
        self.model.setToolTip("Sonnet is the one that was tried. Opus costs twice as much, Haiku a twentieth.\nAll of them "
                              "work at low effort.")
        self.model.activated.connect(self._model_chosen)
        self.btn_connect = QtWidgets.QPushButton("Set up and test…")
        self.btn_connect.setAutoDefault(False)
        self.btn_connect.setToolTip("The API key or the login CanoPie uses (Modules > Claude connection)")
        self.btn_connect.clicked.connect(lambda: self.pt.show_claude_connection(self))
        lay.addWidget(QtWidgets.QLabel("Model:"))
        lay.addWidget(self.model)
        lay.addStretch(1)
        lay.addWidget(self.btn_connect)
        self.show_connection()

    def show_connection(self):
        """Also called when it was set in the Claude connection window."""
        backend, key = connection()
        self._login = backend != "api"
        self.sec_claude.rename("Claude: %s, %s" % (self.model.currentText(), "your Claude login" if self._login else
                                                   "API key saved" if key else "API key from the environment"
                                                   if os.environ.get("ANTHROPIC_API_KEY") else "no API key yet"))
        self._changed()

    def _model_chosen(self, *_):
        QtCore.QSettings(*SETTINGS_ID).setValue(MODEL_SETTING, self.model.currentData())
        self.show_connection()

    # ---------------- the settings of the project ----------------
    def _project_file(self):
        pf = getattr(self.pt, "project_folder", None)
        return os.path.join(os.fspath(pf), PROJECT_FILE) if pf else None

    def _load(self):
        data, path = {}, self._project_file()
        if path and os.path.isfile(path):
            try:
                with open(path, encoding="utf-8") as fh:
                    data = json.load(fh)
            except (OSError, ValueError):
                logging.warning("[annotate crowns] %s was not read", path, exc_info=True)
            data = data if isinstance(data, dict) else {}
        self.fields = load_fields(data, self._store().properties)
        place = data.get("place") if "place" in data else data.get("site")
        self._place = "" if not place or " ".join(place.split()) == OLD_PLACE else " ".join(place.split())
        self._start_root = data.get("root")
        self._unticked = set(data.get("unticked") or ())        # images, as annotator.norm_fp has them
        self._order = data.get("order") or []                   # the same, all of them: the order the user gave them
        self._use_raw = bool(data.get("raw_flight"))
        self._start_follow = data.get("follow") or self.FIRST
        self._followed = dict(data.get("followed") or {})       # {crown: the image it was followed from}

    def _settings(self):
        return {"version": PROJECT_VERSION, "fields": fields_to_save(self.fields), "place": self.place.text().strip(),
                "root": self.root_combo.currentData(), "unticked": sorted(self._unticked), "order": list(self._order),
                "raw_flight": self._use_raw, "follow": self.follow.currentData(), "followed": dict(self._followed)}

    def _save(self):
        now, path = self._settings(), self._project_file()
        if not path or now == self._saved:
            return
        try:
            with open(path + ".tmp", "w", encoding="utf-8") as fh:
                json.dump(now, fh, indent=1)
            os.replace(path + ".tmp", path)
            self._saved = now
        except OSError:
            logging.warning("[annotate crowns] %s was not written", path, exc_info=True)

    # ---------------- the crowns of the project ----------------
    def _store(self):
        return annot.store_for(self.pt)

    def _find_prop(self, name):
        return next((p for p in self._store().properties if p["name"].lower() == name.lower()), None)

    def _polygons(self):
        return getattr(self.pt, "all_polygons", None) or {}

    def _index(self):
        """The images of the project that hold crowns, and where each crown has a polygon. Those of the second folder
        (thermal) are left out."""
        first = getattr(self.pt, "multispectral_image_data_groups", None) or {}
        files = [(fp, root) for fp, root in D.project_files(self.pt) if root in first]
        at, norm = {annot.norm_fp(fp): i for i, (fp, _r) in enumerate(files)}, {}
        self._images, self._on, used = files, {}, set()
        for g, fm in self._polygons().items():
            row = {}
            for key, rec in fm.items() if isinstance(fm, dict) else ():
                if key not in norm:
                    norm[key] = at.get(annot.norm_fp(key))
                if norm[key] is not None and isinstance(rec, dict) and not dict.get(rec, "is_mask_polygon") \
                        and dict.get(rec, "type") != "point":
                    row[norm[key]] = key
            if row:
                self._on[g] = row
                used.update(row)
        self._held = sorted(used)                       # numbers of the images that hold any
        self._key = self._project_key()
        self._raw = self._raw_info()

    def _project_key(self):
        """Changes when polygons come, go, are renamed or go to another image, when the Polygon Manager's filter does, and
        when the raw frames are set up otherwise or more crowns were found in them."""
        from . import raw_frames as RF
        from .polygon_manager import polygon_filter
        return (hash(tuple((g, *m) for g, m in self._polygons().items() if isinstance(m, dict))), polygon_filter(self.pt),
                self._written(RF.SETTINGS_FILE), self._written(RF.PLACEMENTS_FILE))

    def _written(self, name):
        """When a file of the project folder was written last, None when it is not there."""
        try:
            return os.path.getmtime(os.path.join(os.fspath(self.pt.project_folder), name))
        except (AttributeError, OSError, TypeError):
            return None

    def _raw_info(self):
        """(settings, PlacementStore, flight date) of the project's raw frames, None when they are not set up."""
        from . import raw_frames as RF
        pf = getattr(self.pt, "project_folder", None)
        if not pf or not os.path.isfile(os.path.join(os.fspath(pf), RF.SETTINGS_FILE)):
            return None
        st = RF.load_settings(os.fspath(pf))
        if not (st.get("folder") and st.get("dsm")):
            return None
        store = RF.PlacementStore(os.fspath(pf))
        return st, store, RF.flight_date(st, store)

    def _fill_roots(self, want=None):
        """The roots that hold crowns. The first time all of them when the crowns are on several, else the one on screen."""
        count = {}
        for i in self._held:
            count[self._images[i][1]] = count.get(self._images[i][1], 0) + 1
        if want is None:
            here = getattr(self.pt, "get_current_root_name", lambda: None)()
            want = here if len(count) == 1 or here in count and all(
                len({self._images[i][1] for i in row}) == 1 for row in self._on.values()) else self.ALL_ROOTS
        blocker = QtCore.QSignalBlocker(self.root_combo)
        self.root_combo.clear()
        if len(count) > 1:
            self.root_combo.addItem("All roots (%s)" % _n(len(self._held), "image"), self.ALL_ROOTS)
        for root, n in count.items():
            self.root_combo.addItem("%s (%s)" % (root, _n(n, "image")), str(root))
        self.root_combo.setCurrentIndex(max(0, self.root_combo.findData(str(want))))
        del blocker
        self._fill_images(self._start_follow)
        self._fill_crowns()

    def _root_chosen(self):
        self._fill_images()
        self._fill_crowns()

    def _in_root(self):
        """The numbers of the images of the root chosen that hold crowns."""
        root = self.root_combo.currentData()
        return [i for i in self._held if root in (None, self.ALL_ROOTS, str(self._images[i][1]))]

    def _fill_crowns(self, select=None):
        from .polygon_manager import polygon_filter
        flt, here, rows, left_out = polygon_filter(self.pt), set(self._in_root()), [], 0
        for g, row in self._on.items():
            keys = [k for i, k in row.items() if i in here]
            if keys and flt is not None and not any(flt.keeps(g, k) for k in keys):
                left_out += 1
            elif keys:
                rows.append(g)
        self.crowns.set_rows(rows, select, left_out=left_out)
        self._changed()

    def refresh_crowns(self):
        """Polygons were drawn, renamed or deleted, or the Polygon Manager applied or cleared a filter."""
        if self._project_key() != self._key:
            root = self.root_combo.currentData()
            self._start_follow = self.follow.currentData() or self.FIRST
            self._index()
            self._fill_roots(root)
        else:
            self._changed()

    def highlight_group(self, group, additive=False, on=True, chosen=None):
        """A polygon was clicked in a viewer, or several taken in a box: their rows are selected."""
        return self.crowns.highlight(group, additive, on, chosen)

    def showEvent(self, ev):
        if not ev.spontaneous():
            self.refresh_crowns()
            pm = getattr(self.pt, "polygon_manager", None)
            picked = set(pm.get_selected_polygon_groups() or ()) if hasattr(pm, "get_selected_polygon_groups") else set()
            if picked & set(self.crowns.names()):
                self.crowns.select(picked)
            elif not self.crowns.selected():
                self.crowns.select(self.crowns.names())
        super().showEvent(ev)

    def changeEvent(self, ev):
        super().changeEvent(ev)
        if ev.type() == QtCore.QEvent.ActivationChange and self.isActiveWindow():
            self.refresh_crowns()

    # ---------------- the images ----------------
    def _date_of(self, fp):
        return ca.parse_date(self._raw[2]) if fp == RAW_KEY and self._raw else ca.parse_date(fp)

    def _by_date(self, fps):
        dates = {fp: self._date_of(fp) for fp in fps}
        return sorted(fps, key=lambda fp: (dates[fp] is None, dates[fp] or ()))

    def _in_order(self, fps):
        """Images in order of time. Those the user dragged stay in that order, and the others go between them by date."""
        place, dates = {n: i for i, n in enumerate(self._order)}, {fp: self._date_of(fp) for fp in fps}
        mine = sorted((fp for fp in fps if annot.norm_fp(fp) in place), key=lambda fp: place[annot.norm_fp(fp)])
        dated = sorted((dates[fp], i) for i, fp in enumerate(mine) if dates[fp])
        ends = list(itertools.accumulate((i for _date, i in dated), max))       # the last one until each date
        at = {fp: (i, 0) for i, fp in enumerate(mine)}
        for n, fp in enumerate(self._by_date([fp for fp in fps if fp not in at])):
            k = bisect.bisect_right(dated, (dates[fp], len(mine))) if dates[fp] else 0
            at[fp] = (ends[k - 1] if k else -1 if dates[fp] else len(mine), 1 + n)
        return sorted(fps, key=at.get)

    def _fill_images(self, follow=None):
        fps = self._in_order([self._images[i][0] for i in self._in_root()] + ([] if self._raw is None else [RAW_KEY]))
        lw, follow = self.image_list, self.follow.currentData() if follow is None else follow
        blockers = QtCore.QSignalBlocker(lw), QtCore.QSignalBlocker(self.follow)
        lw.clear()
        self.follow.clear()
        self.follow.addItem("the outline drawn first", self.FIRST)
        for fp in fps:
            raw, date = fp == RAW_KEY, self._date_of(fp)
            name = "raw frames' flight" if raw else os.path.splitext(os.path.basename(fp))[0]
            it = QtWidgets.QListWidgetItem("%s  %s" % (ca.date_label(date) or "no date", name))
            it.setData(QtCore.Qt.UserRole, fp)
            it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.Checked if (self._use_raw and date if raw else annot.norm_fp(fp) not in self._unticked)
                             else QtCore.Qt.Unchecked)
            it.setToolTip(fp)
            if raw:
                it.setToolTip("Each crown put together from the raw frames it was found in (Annotator > Raw frames). Its "
                              "values go on the crown's orthomosaic polygon, as <property>@%s." % (self._raw[2] or "date"))
                if not date:
                    it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEnabled)
                    it.setToolTip("The date of the flight is not known: give it in Annotator > Raw frames > Set up.")
            else:
                self.follow.addItem(it.text(), annot.norm_fp(fp))
            lw.addItem(it)
        self.follow.setCurrentIndex(max(0, self.follow.findData(follow)))
        del blockers

    def _ticked_images(self):
        items = [self.image_list.item(i) for i in range(self.image_list.count())]
        return [it.data(QtCore.Qt.UserRole) for it in items if it.checkState() == QtCore.Qt.Checked]

    def _image_ticked(self, it):
        fp, on = it.data(QtCore.Qt.UserRole), it.checkState() == QtCore.Qt.Checked
        if fp == RAW_KEY:
            self._use_raw = on
        else:
            (self._unticked.discard if on else self._unticked.add)(annot.norm_fp(fp))
        self._changed()

    def _tick_images(self, on):
        for i in range(self.image_list.count()):
            it = self.image_list.item(i)
            if it.data(QtCore.Qt.UserRole) != RAW_KEY or not on:        # (the raw flight is ticked by itself only)
                it.setCheckState(QtCore.Qt.Checked if on else QtCore.Qt.Unchecked)

    def _images_dragged(self, *_):
        """The images listed take the places they had in the whole series, in their new order."""
        whole = [annot.norm_fp(fp) for fp in self._whole_series()]
        now = [annot.norm_fp(self.image_list.item(i).data(QtCore.Qt.UserRole)) for i in range(self.image_list.count())]
        both = set(whole) & set(now)
        now = iter([n for n in now if n in both])
        self._order = [next(now) if n in both else n for n in whole]
        self._changed()

    def _sort_images(self):
        self._order = []
        self._fill_images()
        self._changed()

    def _whole_series(self):
        """The images in order of time, those of the other roots too: a tree's history is all of it."""
        return self._in_order([self._images[i][0] for i in self._held] + ([RAW_KEY] if self._raw and self._raw[2] else []))

    # ---------------- the fields ----------------
    def _more(self):
        return self.fields[2:]

    def _fill_fields(self, at=0):
        """The table of the further fields, from self.fields."""
        t, self._loading = self.table, True
        t.setRowCount(0)
        for r, f in enumerate(self._more()):
            t.insertRow(r)
            it = QtWidgets.QTableWidgetItem(f["name"])
            it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.Checked if f["use"] else QtCore.Qt.Unchecked)
            it.setToolTip("Tick it to have it filled in. Double-click to give the Annotator property another name.")
            t.setItem(r, 0, it)
            it = QtWidgets.QTableWidgetItem("computed" if f["compute"] else dict(KIND_LABELS)[f["kind"]].lower())
            it.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
            t.setItem(r, 1, it)
            it = QtWidgets.QTableWidgetItem(range_text(f))
            if f["compute"]:
                it.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
            t.setItem(r, 2, it)
        self._loading = False
        t.setCurrentCell(min(at, t.rowCount() - 1), 0)
        self._show_ticks()

    def _show_ticks(self):
        """The ticks as the fields have them."""
        self._loading = True
        for cb, f in zip(self.ticks, self.fields):
            cb.setChecked(f["use"])
        for r, f in enumerate(self._more()):
            self.table.item(r, 0).setCheckState(QtCore.Qt.Checked if f["use"] else QtCore.Qt.Unchecked)
        self._loading = False
        on = [f["name"] for f in self._more() if f["use"]]
        self.sec_fields.rename("More fields: %s" % ", ".join(on) if on else "More fields (flowers, fruit, lianas…)")
        self._changed()

    def _tick(self, id_, on):
        if not self._loading:
            tick(self.fields, next(f for f in self.fields if f["id"] == id_), on)
            self._show_ticks()

    def _field_edited(self, it):
        if self._loading:
            return
        i, text = 2 + it.row(), it.text().strip()
        f = self.fields[i]
        if it.column() == 0 and text and text != f["name"]:
            f["name"] = text
            if f["id"].startswith(OWN):
                f["id"] = OWN + text
        elif it.column() == 0:
            tick(self.fields, f, it.checkState() == QtCore.Qt.Checked)
        else:
            try:
                self.fields[i] = read_range(f, text)
            except ValueError as e:
                self._say(str(e))
        self._fill_fields(it.row())

    def _add_field(self, kind):
        names, n = {f["name"].lower() for f in self.fields}, 1
        while "new field%s" % (" %d" % n if n > 1 else "") in names:
            n += 1
        name = "new field%s" % (" %d" % n if n > 1 else "")
        self.fields.append(ca.normalise_field({"id": OWN + name, "name": name, "kind": kind, "use": True, "choices":
                                               ["option A", "option B"] if kind == ca.KIND_CHOICE else ["no", "yes"]}))
        self._fill_fields(len(self._more()) - 1)
        self.table.editItem(self.table.item(self.table.rowCount() - 1, 0))

    def _remove_field(self):
        r = self.table.currentRow()
        if r >= 0 and self._more()[r]["id"].startswith(OWN):
            del self.fields[2 + r]
            self._fill_fields(max(0, r - 1))

    def _reset_field(self):
        r = self.table.currentRow()
        d = ca.builtin(self._more()[r]["id"]) if r >= 0 else None
        if d:
            f = self.fields[2 + r]
            self.fields[2 + r] = ca.normalise_field({**d, "name": f["name"], "use": f["use"]})
            self._fill_fields(r)

    def _show_definition(self):
        r = self.table.currentRow()
        f = self._more()[r] if 0 <= r < len(self._more()) else None
        d = ca.builtin(f["id"]) if f else None
        blocker = QtCore.QSignalBlocker(self.definition)
        self.definition.setPlainText(f["description"] if f else "")
        del blocker
        self.definition.setReadOnly(f is None or bool(f["compute"]))
        self.btn_remove.setEnabled(f is not None and d is None)
        self.btn_reset.setEnabled(d is not None and len(fields_to_save([f])[0]) > 3)

    def _definition_edited(self):
        r = self.table.currentRow()
        if r >= 0:
            f = self._more()[r]
            f["description"] = self.definition.toPlainText().strip()
            self.btn_reset.setEnabled(ca.builtin(f["id"]) is not None and len(fields_to_save([f])[0]) > 3)
            self._changed()

    # ---------------- what is there, and what a run would take ----------------
    def _rec(self, d):
        """The polygon of a date as it is now (an edit in a viewer puts another record in its place), None for none and for
        one whose file cannot be read: nothing is asked or written for it."""
        rec = (self._polygons().get(d.group) or {}).get(d.key) if d.key else None
        return None if getattr(rec, "unread", False) else rec

    def _get(self, d, f):
        """The value of a field on a date as the answers have it (yes/no: a bool), annotator.MISSING for none."""
        prop = None if d.suffix else self._find_prop(f["name"])
        if d.suffix:
            v = ((self._rec(d) or {}).get("properties") or {}).get(f["name"] + d.suffix, annot.MISSING)
            v = annot.MISSING if v == "" else v
        else:
            v = self._store().get_value(d.group, d.key, prop["id"]) if prop else annot.MISSING
        if v is annot.MISSING or v is None or f["kind"] != ca.KIND_BOOL:
            return round(v * 100, 4) if v is not annot.MISSING and v is not None and as_fraction(f, prop) else v
        if prop is not None and prop["kind"] == annot.KIND_NUMERIC:
            return v >= (prop["minimum"] + prop["maximum"]) / 2.0
        return v == f["choices"][1]

    def _text(self, d, f):
        """What the polygon of a date holds for a field, as it was typed or imported; "" for nothing and for N/A. The
        Annotator cannot read all of it: "felled 2019" is no status, "~40%" no number."""
        prop = None if d.suffix else self._find_prop(f["name"])
        return _as_typed(((self._rec(d) or {}).get("properties") or {}).get((prop or f)["name"] + d.suffix))

    def _there(self, d, f):
        """Has a date a value of a field? Then it is not asked for, and replaced only with "Ask again"."""
        return self._get(d, f) is not annot.MISSING or bool(self._text(d, f))

    def _put(self, d, f, v):
        """Write a value on the polygon of a date."""
        rec, store, prop = self._rec(d), self._store(), self._find_prop(f["name"])
        if v is not None and f["kind"] == ca.KIND_BOOL:
            v = f["choices"][1 if v else 0]
        if d.suffix:
            rec["properties"] = {**(rec.get("properties") or {}), f["name"] + d.suffix: v}
            return
        if v is not None and prop["kind"] == annot.KIND_NUMERIC:
            if f["kind"] == ca.KIND_BOOL:
                v = prop["maximum"] if v == f["choices"][1] else prop["minimum"]
            elif as_fraction(f, prop):
                v = round(v / 100.0, 2)
            else:
                v = round(v) if float(prop.get("step") or 1.0) >= 1 else round(v, 2)
        store.set_value(d.group, d.key, prop["id"], v)
        store.write_record(d.group, d.key, rec, prop["id"])

    def _table_of_redrawn(self):
        """redraw_table() of the project, read again when Find canopy has written it."""
        when = self._written("crown_redraw.csv")
        if when != self._redrawn[0]:
            self._redrawn = when, redraw_table(self.pt.project_folder) if when else {}
        return self._redrawn[1]

    @staticmethod
    def _covers(found, missing):
        """Does what Find canopy was told, (status, leaf cover), hold the values of these fields?"""
        return bool(found) and all(f["id"] == "status" or f["id"] == "leaf cover" and (
            found[1] is not None or found[0] in (CS.GONE, CS.UNSURE)) for f in missing)

    def _count(self):
        """For the line with the price, without reading the files of the polygons: ([(crown-dates to ask, whether the
        outline to follow is one of them) of each crown], those that have values, those Find canopy was told). What only a
        file not read yet holds, and the Annotator cannot read, is not known here; _plan reads them."""
        from .polygon_manager import polygon_filter
        used = [f for f in self.fields if f["use"] and not f["compute"]]
        ticked, flt, values = set(self._ticked_images()), polygon_filter(self.pt), self._store().values
        pids = [(f, p.get("id"), p.get("name", f["name"])) for f in used for p in [self._find_prop(f["name"]) or {}]]
        polys = self._polygons()
        images = {i: annot.norm_fp(self._images[i][0]) for i in self._held if self._images[i][0] in ticked}
        names = {i: os.path.basename(self._images[i][0]) for i in images}
        redrawn, again, counts, have, free = self._table_of_redrawn(), self.cb_again.isChecked(), [], 0, 0
        for g in self.crowns.selected() if used else ():
            mine, dates = values.get(str(g)) or {}, []          # [(the fields without a value, what Find canopy was told)]
            for i, key in self._on.get(g, {}).items():
                if i in images and (flt is None or flt.keeps(g, key)):
                    vals, typed = mine.get(images[i]) or (), dict.get(polys.get(g, {}).get(key) or {}, "properties") or {}
                    dates.append(([f for f, pid, name in pids if pid not in vals and not _as_typed(typed.get(name))],
                                  redrawn.get((str(g), names[i]))))
            hit = self._raw_frames_of(g) if RAW_KEY in ticked else None
            if hit:
                d = Date(g, RAW_KEY, None, hit[0], "@" + self._raw[2])
                dates.append(([f for f in used if not self._there(d, f)], None))
            took = 0 if again else sum(bool(missing) and self._covers(found, missing) for missing, found in dates)
            have += sum(len(missing) < len(used) for missing, _found in dates)
            free += took
            counts.append((len(dates) if again else sum(bool(missing) for missing, _found in dates) - took, True))
        return counts, have, free

    def _raw_frames_of(self, g):
        """(key of the crown's polygon on the mosaic, where it lies in the raw frames), None when it was not prepared."""
        from . import raw_frames as RF
        st, store, _date = self._raw
        crowns = store.data.get("crowns", {})
        for key in self._on.get(g, {}).values():
            if RF.PlacementStore.key(g, key) in crowns:
                frames = store.get(g, key, RF.fingerprint(st), RF.crown_hash(self._polygons(), g, key))
                if frames:
                    return key, frames
        return None

    def _changed(self, *_):
        self._price_timer.start(60)

    def _show_price(self):
        n_images, ticked = self.image_list.count(), len(self._ticked_images())
        self.sec_images.rename("Images and dates (%d of %d)" % (ticked, n_images))
        counts, have, free = self._count()
        n = sum(k for k, _own in counts)
        self.cb_again.setText("Ask again where there are values already, and replace them (%s)" % format(have, ","))
        self.cb_again.setVisible(have > 0)
        used, computed = [f for f in self.fields if f["use"]], [f for f in self.fields if f["use"] and f["compute"]]
        self.btn_start.setEnabled(self.worker is None and bool(counts) and bool(n or free or computed))
        if not used:
            text = "Tick what to fill in."
        elif not self.crowns.names():
            text = "No crowns on these images."
        elif not counts:
            text = "Select the crowns to annotate (Ctrl+A: all)."
        elif not ticked:
            text = "Tick the images to look at, under 'Images and dates'."
        elif n:
            price = CS.estimate(counts, used, self.model.currentData(), self.place.text())
            text = "<b>%s%s</b>%s%s" % (
                _n(n, "crown-date"), "" if price is None else ", about $%.2f" % max(price, 0.01),
                " at API prices, counted on your Claude plan" if self._login else "",
                ". %s more from Find canopy, free" % format(free, ",") if free else "")
        elif free:
            text = "<b>%s, free</b>: from what Claude said in Find canopy" % _n(free, "crown-date")
        else:
            text = "Every value is there already."
        self.price.setText(text)

    # ---------------- a run ----------------
    def _say(self, text):
        self.report.setPlainText(text)
        self.report.setVisible(bool(text))

    def _status_on(self, d):
        """What became of the tree on a date, as its Annotator value says (or "Dead", typed); "" when there is none."""
        status = self._run_fields[1]
        v = self._get(d, status) if d.key and status["use"] else ""
        v = self._text(d, status).lower() if v is annot.MISSING else v
        return CS.UNSURE if v is None else v if v in CS.STATUSES else ""

    def _dates(self, g, series, redrawn):
        """The Dates of a crown, in order: its polygons, and the images where Find canopy was told that it was gone."""
        at, out = {self._images[i][0]: k for i, k in self._on.get(g, {}).items()}, []
        for fp in series:
            date = self._date_of(fp)
            if fp == RAW_KEY:
                hit = self._raw_frames_of(g) if self._use_raw else None
                if hit:
                    out.append(Date(g, fp, date, hit[0], "@" + self._raw[2], hit[1]))
            elif fp in at:
                out.append(Date(g, fp, date, at[fp]))
            elif redrawn.get((str(g), os.path.basename(fp)), ("",))[0] == CS.GONE:
                out.append(Date(g, fp, date, status=CS.GONE))
        return out

    def _plan(self, used):
        """What there is to do for the crowns selected: ([crown_series.Tree to ask about], [(Date, status, leaf cover)
        known from Find canopy], crown-dates left out). Fills self._series: every date of a crown, as the death is read
        from all of them; those not ticked, or left out by the Polygon Manager's filter, are only not asked."""
        from .polygon_manager import polygon_filter
        asked, crowns, polys = [f for f in used if not f["compute"]], self.crowns.selected(), self._polygons()
        again, ticked = self.cb_again.isChecked(), set(self._ticked_images())
        series, flt, redrawn = self._whole_series(), polygon_filter(self.pt), self._table_of_redrawn()
        self._series, self._typed, trees, free, odd, views = {}, [], [], [], 0, {}
        polygon_lod.materialise_many(polys[g][k] for g in crowns for k in self._on[g].values())
        for g in crowns:
            row = self._series[g] = self._dates(g, series, redrawn)
            for d in row:
                rec = self._rec(d)
                if rec is None:
                    if d.key:                       # its file cannot be read
                        d.status, odd = self._status_on(d), odd + (d.fp in ticked)
                    continue
                if not d.suffix:
                    self._store().sync_record(g, d.key, rec, force=True)
                props, missing = rec.get("properties") or {}, [f for f in asked if not self._there(d, f)]
                d.missing = tuple(f["id"] for f in missing)
                if d.fp in ticked:
                    self._typed += [self._text(d, f) for f in asked if f["id"] not in d.missing
                                    and self._get(d, f) is annot.MISSING]
                was = "" if d.suffix else str(props.get("redraw status") or "")
                found = (was, props.get("redraw leaf cover")) if was in CS.STATUSES else None
                d.status = self._status_on(d) or (found or ("",))[0]
                if d.fp in ticked and (flt is None or flt.keeps(g, d.key)) and (again and asked or missing):
                    if not again and self._covers(found, missing):
                        free.append((d, *found))
                    else:
                        d.ask = True
            if any(d.ask for d in row):
                shots = [s for s in (self._shot(d, views) for d in row) if s is not None]
                odd += sum(d.ask for d in row) - sum(s.ask for s in shots)
                ref = self._reference(g, shots)
                if ref is None:
                    odd += sum(s.ask for s in shots)
                    continue
                for s in shots:
                    s.pts = ref.pts if s.pts is None else s.pts
                if any(s.ask for s in shots):
                    trees.append(CS.Tree(str(g), ref, shots))
        return trees, free, odd

    def _shot(self, d, views):
        """A Date as crown_series asks about it; None when its outline cannot be used."""
        ask, rec = dict(ask=d.ask, status="" if d.ask else d.status), self._rec(d)
        if rec is None:
            return None if d.key else CS.Shot(d, d.fp, {}, None, None, None, d.date, **ask)
        if d.suffix:
            from . import raw_frames as RF
            return CS.Shot(d, d.fp, {}, None, None, None, d.date, **ask, picture=functools.partial(
                RF.stitch_for_annotator, self.pt, dict(self._raw[0]), d.group, d.key, d.frames, CS.CR.PX, CS.CR.ROOM))
        if d.fp not in views:
            ax = D.ax_for(self.pt, d.fp)
            geo = CF.frame_for(d.fp, fetch_missing=False, ax=ax)
            views[d.fp] = (ax, geo, D.display_bands(self.pt, d.fp, ax)) if geo is not None else None
        if views[d.fp] is None or _outline(rec) is None:
            return None
        ax, geo, bands = views[d.fp]
        try:
            pts = geo.from_record(rec)
        except ValueError:
            return None
        gsd = float(np.mean(CF.gsd_m(geo, *pts.mean(axis=0)))) if geo.located else None
        return CS.Shot(d, d.fp, ax, pts, gsd, bands, d.date, **ask)

    def _reference(self, g, shots):
        """The outline a crown is followed from: on the image chosen, else on the one it was followed from before, else the
        one drawn first. A polygon tells when it was changed last. One that Find canopy placed is not the user's own."""
        mine = [(s, self._rec(s.key)) for s in shots if s.pts is not None]
        chosen = self.follow.currentData()
        for want in (chosen, "" if chosen else self._followed.get(str(g))):
            hit = next((s for s, _rec in mine if want and annot.norm_fp(s.fp) == want), None)
            if hit is not None:
                return hit
        own = [(s, rec) for s, rec in mine if not (rec.get("found_by") or (rec.get("properties") or {}).get("redraw status"))]
        return min(own or mine, key=lambda m: str(m[1].get("last_modified") or ""), default=(None,))[0]

    def start(self):
        if self.worker is not None:
            return
        self.refresh_crowns()
        self._run_fields = copy.deepcopy(self.fields)            # they can be changed while it runs
        used = [f for f in self._run_fields if f["use"]]
        try:
            check_fields(used)
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), str(e))
            return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            trees, free, odd = self._plan(used)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        client = connect(self.pt, self) if trees else None
        if trees and client is None or not self._agreed(used, trees, free, odd, client):
            return
        try:
            self._ensure_properties(used)
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), str(e))
            return
        self._again, self._t0, self._cost, self._problem = self.cb_again.isChecked(), time.monotonic(), 0.0, ""
        self._touched, self._doubts, self._told = set(), [], {"described": 0, "free": len(free), "blank": 0, "odd": odd}
        for d, status, cover in free:
            self._write(d, {"leaf cover": cover}, status)
        for g in self._series:
            self._settle(g)
        self._followed.update({t.name: annot.norm_fp(t.ref.fp) for t in trees})
        self._save()
        self._say("")
        if not trees:
            self._ended(CS.CR.Report())
            return
        pf = getattr(self.pt, "project_folder", None)
        w = self.worker = D.ClaudeWorker(functools.partial(
            CS.run, CF.Frames(self.pt).read, trees, client, used, self.model.currentData(), place=self.place.text().strip(),
            cache_dir=os.path.join(os.fspath(pf), "crown_annotator_cache") if pf else ""), self)
        w.progress.connect(self._progressed)
        w.answered.connect(self._take)
        w.ended.connect(self._run_ended)
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.progress.show()
        w.start()

    def _agreed(self, used, trees, free, odd, client):
        """The one question before a run: what is sent, the price, and what is replaced."""
        n, text = sum(s.ask for t in trees for s in t.shots), []
        if n:
            price = CS.estimate([(sum(s.ask for s in t.shots), t.ref.ask) for t in trees], used, self.model.currentData(),
                                self.place.text())
            login = isinstance(client, ca.CliClient)
            text.append("%s of %s: a close-up of each is sent to Claude (%s), with your %s.%s" % (
                _n(n, "crown-date"), _n(len(trees), "crown"), self.model.currentText(), "Claude login" if login else "API key",
                "" if price is None else " That is about $%.2f at API prices%s." % (
                    max(price, 0.01), ", counted on your Claude plan" if login else "")))
            refs = {}
            for t in trees:
                refs[t.ref.key.label()] = refs.get(t.ref.key.label(), 0) + 1
            top = sorted(refs.items(), key=lambda kv: -kv[1])
            text.append("Each tree is followed from its outline of %s%s." % (
                top[0][0] if len(top) == 1 else ", ".join("%s (%d)" % kv for kv in top[:3]),
                " and %s" % _n(len(top) - 3, "other date") if len(top) > 3 else ""))
            again = self.cb_again.isChecked() and sum(any(self._there(s.key, f) for f in used if not f["compute"])
                                                      for t in trees for s in t.shots if s.ask)
            if again:
                text.append("The values of %s are replaced." % _n(again, "crown-date"))
            parts = ["'%s'" % f["name"] for f in used if as_fraction(f, self._find_prop(f["name"]))]
            if parts:
                text.append("%s goes from 0 to 1 in the Annotator: 85 %% is written as 0.85." % ", ".join(parts))
            bare = [f["name"] for f in used if not f["description"]]
            if bare:
                text.append("Claude is not told what these mean, only their name: %s." % ", ".join(bare))
        if free:
            text.append("%s: taken from what Claude said in Find canopy, free." % _n(len(free), "crown-date"))
        if self._typed and not self.cb_again.isChecked():
            text.append("Kept, as typed: %s (%s the Annotator cannot read). 'Ask again' replaces them." % (
                ", ".join("'%s'" % t for t in list(dict.fromkeys(self._typed))[:3]), _n(len(self._typed), "value")))
        computed = [f["name"] for f in used if f["compute"] and self._find_prop(f["name"])]
        if computed:
            text.append("CanoPie computes %s again; values it has now are replaced." % ", ".join("'%s'" % c for c in computed))
        if odd:
            text.append(ODD % _n(odd, "crown-date"))
        if not text:                                    # only values to compute, for the first time
            return bool(self._series)
        return QtWidgets.QMessageBox.question(
            self, self.windowTitle(), "\n\n".join(text + ["Start?"]), QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.Yes) == QtWidgets.QMessageBox.Yes

    def _ensure_properties(self, used):
        """Create the Annotator properties the run fills, or make them hold its answers; ValueError when one cannot."""
        store, made = self._store(), False
        for f in used:
            p, number = self._find_prop(f["name"]), f["kind"] == ca.KIND_NUMBER
            step = 1.0 if not number or f["max"] - f["min"] >= 20 else (f["max"] - f["min"]) / 100.0
            if p is None and number:
                store.add_property(f["name"], minimum=f["min"], maximum=f["max"], step=step)
            elif p is None:
                store.add_property(f["name"], kind=annot.KIND_CATEGORICAL, choices=list(f["choices"]))
            elif number and p["kind"] == annot.KIND_CATEGORICAL:
                self._to_slider(store, p, f, step)
            elif number and not as_fraction(f, p) and not p["minimum"] <= f["min"] <= f["max"] <= p["maximum"]:
                self._widen(store, p, f)
            elif f["kind"] == ca.KIND_CHOICE and p["kind"] == annot.KIND_NUMERIC:
                raise ValueError("'%s' is a number in the Annotator. Give the field with categories another name." % f["name"])
            elif not number and p["kind"] == annot.KIND_CATEGORICAL and set(f["choices"]) - set(p.get("choices") or ()):
                store.update_property(p["id"], choices=list(p.get("choices") or []) + [
                    c for c in f["choices"] if c not in (p.get("choices") or [])])
            else:
                continue
            made = True
        if made:
            annot.persist_to_project_json(self.pt)
            self._refresh_annotator()

    def _to_slider(self, store, p, f, step):
        """Turn a property of categories into the number a field needs: every answer would fail otherwise ("'80.0' is not
        a choice of 'leaf cover'"). Asks first when crowns hold one of its categories, as these are lost."""
        held = [vals for fm in store.values.values() for vals in fm.values() if vals.get(p["id"]) is not None]
        if held and QtWidgets.QMessageBox.question(
                self, self.windowTitle(), "'%s' has categories in the Annotator (%s), and %s one of them.\n\nTurn it into a "
                "number from %g to %g? Those values are lost." % (p["name"], ", ".join(p.get("choices") or []), _n(
                    len(held), "polygon") + (" has" if len(held) == 1 else " have"), f["min"], f["max"]),
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No) != QtWidgets.QMessageBox.Yes:
            raise ValueError("'%s' has categories in the Annotator, so it cannot hold a number. Give it another name there."
                             % f["name"])
        for vals in held:
            vals.pop(p["id"], None)
        store.update_property(p["id"], kind=annot.KIND_NUMERIC, minimum=f["min"], maximum=f["max"], step=step, choices=[])

    def _widen(self, store, p, f):
        """Give a property the range of the field, after a question: a value outside its own was written as its end."""
        is_, new = "'%s' goes from %g to %g in the Annotator" % (p["name"], p["minimum"], p["maximum"]), "%g to %g" % (
            f["min"], f["max"])
        if QtWidgets.QMessageBox.question(
                self, self.windowTitle(), "%s, and Claude answers from %s.\n\nMake it %s? The values it has stay as they are."
                % (is_, new, new), QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No) != QtWidgets.QMessageBox.Yes:
            raise ValueError("%s, so it cannot hold Claude's %s. Give it that range or another name there." % (is_, new))
        store.update_property(p["id"], minimum=min(p["minimum"], f["min"]), maximum=max(p["maximum"], f["max"]))

    # ---------------- the answers ----------------
    def _write(self, d, values, status, check=None):
        """Put what was answered for a date on its polygon: the ticked fields, those that had a value (or were given one
        since) only when they are to be replaced. ``values``: {id of a field: value}, without what was not told."""
        values = {**values, "status": None if status == CS.UNSURE else status}
        if status in (CS.GONE, CS.UNSURE):
            values["leaf cover"] = None
        for f in self._run_fields:
            if f["use"] and not f["compute"] and f["id"] in values and (
                    self._again or f["id"] in d.missing and not self._text(d, f)):
                self._put(d, f, values[f["id"]])
        rec = self._rec(d)
        props = dict(rec.get("properties") or {})
        if check:
            props[CHECK_KEY + d.suffix] = check
        elif check is not None:
            props.pop(CHECK_KEY + d.suffix, None)
        for k in OLD_NOTES if self._again else ():
            props.pop(k + d.suffix, None)
        rec["properties"] = props
        d.status = self._status_on(d) or status
        self._mark(d)

    def _mark(self, d):
        self._touched.add((d.group, d.key))
        self.pt._mark_polygon_dirty(d.group, d.key)

    def _settle(self, g):
        """What CanoPie reads from the whole series of a crown: the ticked computed fields, and "dead since". What it cannot
        have written there itself, such as "2019, storm", was typed and stays, unless the values are replaced."""
        row, used = self._series[g], [f for f in self._run_fields if f["use"]]
        if not self._run_fields[1]["use"] or not any(d.status for d in row):
            return
        sources = [{f["id"]: v for f in used if d.key and f["id"] in ("leaf cover", "new flush", "new leaf age")
                    for v in [self._get(d, f)] if v is not annot.MISSING} for d in row]
        found = CS.derive([d.date for d in row], [d.status for d in row], sources, [d.label() for d in row])
        own = {"", *(d.label() for d in row)}
        for d, x in zip(row, found):
            rec, key, changed = self._rec(d), DEAD_SINCE_KEY + d.suffix, False
            if rec is None:
                continue
            props = rec.get("properties") or {}
            was = _as_typed(props.get(key))
            if was != x["dead since"] and (self._again or was in own):
                props = {k: v for k, v in props.items() if k != key}
                rec["properties"], changed = {**props, **({key: x["dead since"]} if x["dead since"] else {})}, True
            for f in used if d.status else ():
                if f["compute"] and self._get(d, f) != x[f["id"]] and (
                        self._again or self._get(d, f) is not annot.MISSING or not self._text(d, f)):
                    self._put(d, f, x[f["id"]])
                    changed = True
            if changed:
                self._mark(d)

    def _take(self):
        """Write what Claude has answered so far."""
        w, crowns = self.worker, set()
        if w is None or not w.got or self._problem:
            return
        try:
            self._ensure_properties([f for f in self._run_fields if f["use"]])      # as the user may have changed them
        except ValueError as e:
            self._problem = str(e)
            w.cancel()
            return
        while w.got:
            a = w.got.pop(0)
            self._told["described" if a.status else "blank"] += 1
            if not a.status or self._rec(a.key) is None:            # no picture, or its polygon was deleted meanwhile
                continue
            if a.check:
                self._doubts.append("%s %s, %s" % (a.key.group, a.key.label(), a.check))
            self._write(a.key, a.values, a.status, a.check)
            crowns.add(a.key.group)
        for g in crowns:
            self._settle(g)

    def _progressed(self, n, total, cost):
        self._cost = cost
        self.progress.setRange(0, max(1, total))
        self.progress.setValue(n)
        left = (time.monotonic() - self._t0) / n * (total - n) if n else 0
        self.progress.setFormat("%s of %s, $%.2f%s" % (format(n, ","), format(total, ","), cost, "" if not n or n == total else
                                                       ", about %d min left" % max(1, round(left / 60))))

    def stop(self):
        if self.worker is not None:
            self.worker.cancel()
            self.btn_stop.setEnabled(False)

    def _run_ended(self, rep):
        if self.worker is not None and self.sender() is self.worker:
            self._take()
            self.worker = None
            rep.problem = self._problem or rep.problem
            self._ended(rep)
            if rep.problem:
                QtWidgets.QMessageBox.warning(self, self.windowTitle(),
                                              "Claude did not answer for every crown.\n\n%s" % rep.problem)

    def _ended(self, rep):
        self.btn_stop.setEnabled(False)
        self.progress.hide()
        self._refresh_project()
        self._say(self._summary(rep))
        if not rep.stopped and not rep.problem:
            self.cb_again.setChecked(False)
        self._changed()

    def _summary(self, rep):
        """The report under the price."""
        out, told = [], self._told
        if told["described"]:
            out.append("%s described, $%.2f." % (_n(told["described"], "crown-date"), self._cost))
        if told["free"]:
            out.append("%s taken from Find canopy." % _n(told["free"], "crown-date"))
        if rep.stopped or rep.problem:
            out.append("Stopped before the end: 'Annotate' goes on with the rest. %s" % rep.problem)
        if self._run_fields[1]["use"]:
            dead = {g: CS.death([d.status for d in row]) for g, row in self._series.items()}
            dead = ["%s %s" % (g, self._series[g][i].label()) for g, i in dead.items() if i is not None]
            if dead:
                out.append("Dead or gone, with the first date (%d of %s; look at them): %s." % (
                    len(dead), _n(len(self._series), "tree"), ", ".join(dead)))
        if self._doubts:
            out.append("To look at (also in '%s'): %s." % (CHECK_KEY, "; ".join(self._doubts)))
        if told["blank"]:
            out.append("%s had no picture under the outline." % _n(told["blank"], "crown-date"))
        if told["odd"]:
            out.append(ODD % _n(told["odd"], "crown-date"))
        if rep.failed:
            out.append("Not answered: %s." % "; ".join("%s (%s)" % f for f in rep.failed[:5]) + (
                " And %d more." % (len(rep.failed) - 5) if len(rep.failed) > 5 else ""))
        return "\n".join(out)

    def _refresh_annotator(self):
        dlg = getattr(self.pt, "annotator", None)
        try:
            if dlg is not None:
                dlg.schedule_refresh()
        except RuntimeError:                            # its Qt side was deleted
            pass

    def _refresh_project(self):
        annot.persist_to_project_json(self.pt)
        for group, key in self._touched:
            self.pt._annotator_record_changed(group, key)
        self._refresh_annotator()

    def closeEvent(self, ev):
        if self.worker is not None:                     # what was answered is kept
            self.worker.cancel()
            self.worker.wait(3000)
            self._take()
            self.worker = None
            self._ended(CS.CR.Report(stopped=True))
        self._save()
        super().closeEvent(ev)
