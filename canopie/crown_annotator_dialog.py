"""
"Annotate crowns with Claude": fill Annotator properties from the crown crops.

For the trees (polygon groups) of one root, in the image order set here, each
crown is cropped from each image and sent -- with the same crown from the
previous image -- to a Claude vision model (crown_annotator.py). The answers go
into the Annotator properties of each polygon, so they ride along in the polygon
sidecars, shapefiles and the CSV export like any hand-entered value.

The fields are editable: numeric sliders (with a range), categories (a
dropdown) and yes/no flags, each with the definition Claude is given. They are
kept per project in <project>/crown_annotator.json.

Backend: your Claude login (Claude Code's ``claude -p``; no API key, uses the
plan's allowance) or an Anthropic API key (billed per call). The dialog asks
before any crown leaves the computer.
"""
import json
import logging
import os

from PyQt5 import QtCore, QtWidgets

from . import annotator as annot
from . import crown_annotator as ca

SETTINGS_ID = ("CanoPie", "CanoPie")
KEY_SETTING = "crown_annotator/api_key"
BACKEND_SETTING = "crown_annotator/backend"


def saved_connection(settings=None):
    """(backend, key) as saved; "" for what is not."""
    s = QtCore.QSettings(*SETTINGS_ID) if settings is None else settings
    return s.value(BACKEND_SETTING, "", type=str), s.value(KEY_SETTING, "", type=str)


def show_saved_connection(dlg):
    """Put the saved connection into the fields of this window or the outline window."""
    backend, key = saved_connection()
    if backend:
        dlg.backend_combo.setCurrentIndex(max(0, dlg.backend_combo.findData(backend)))
    if key or dlg.remember.isChecked():          # a key that was typed but not to be remembered stays
        dlg.key_edit.setText(key)
        dlg.remember.setChecked(bool(key))
    dlg._sync_backend()


def save_connection(backend, key, remember, settings=None):
    """How Claude is reached: for this window, Outline crowns with Claude and Find canopy. The key is kept
    only when `remember` is ticked."""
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


MODEL_SETTING = "crown_annotator/model"
PROJECT_FILE = "crown_annotator.json"

CONF_NAME = "claude confidence"
NOTE_KEY = "claude_note"
CROWN_NOTE_KEY = "claude_crown_note"
#: the date from which the computed 'dead' holds, on the polygon (exported)
DEAD_SINCE_KEY = "dead since"
#: the image list's entry for the raw frames' flight (not a file)
RAW_KEY = "rawframes://flight"

KIND_LABELS = [(ca.KIND_NUMBER, "Number (slider)"),
               (ca.KIND_CHOICE, "Categories"),
               (ca.KIND_BOOL, "Yes / no")]

#: words that find a project's existing Annotator property for a built-in field
#: ("!word": a name containing it is not that field)
MATCH_WORDS = {"leaf cover": ("leaf", "!age", "!new", "!total", "!young", "!old"), "flower cover": ("flow",), "fruit cover": ("fruit",),
               "liana cover": ("lian",), "dead": ("dead", "alive", "mortal", "!days", "!since"),
               "crown present": ("crown present", "crown_present"),
               "image quality": ("image quality", "image_quality"),
               "days dead": ("days dead", "days_dead"),
               "crown status": ("crown status", "crown_status", "status"),
               "gap": ("gap",), "fine twigs": ("twig",),
               "leaf age": ("leaf age", "leaf_age", "leafage", "!new"),
               "new flush": ("new flush", "new_flush", "flushed"),
               "new leaf age": ("new leaf age", "new_leaf_age", "new leaves age", "flush age"),
               "same crown": ("same crown", "same_crown", "same tree", "same_tree")}

#: field keys with no column of their own, kept on the row as they were loaded
EXTRA_KEYS = ("permanent_values", "nullable", "unit", "since_text", "compute", "flush_field", "age_field",
              "from_field", "dead_field", "no_history", "quality_field", "alone")
EXTRA_ROLE = QtCore.Qt.UserRole + 1


def _name_matches(name, words):
    """Does a property name match a built-in field's MATCH_WORDS?"""
    n = str(name).lower()
    yes = [w for w in words if not w.startswith("!")]
    return any(w in n for w in yes) and not any(w[1:] in n for w in words if w.startswith("!"))

HELP_INTRO = (
    "<b>What this does.</b> For each tree (a polygon group) on each image of the root, the crown "
    "is cut out with its outline drawn and sent to Claude, which fills the fields below. The "
    "answers are written into the Annotator properties of that polygon, so you can review and "
    "correct them in the Annotator, and they are exported with the CSV and shapefiles.<br>"
    "<b>Treat them as estimates.</b> Check a sample against your own eye before trusting a "
    "whole run: flowers and fruit are often too small to see, and surveys differ in colour.")

HELP_FIELDS = (
    "Each row is one property Claude fills. <b>Property</b> is the Annotator property it is written "
    "to (created if missing; an existing one with the same name is reused). <b>Type</b>: a number on "
    "a range, one of several categories, or yes/no. <b>Range / categories</b>: <i>0-100</i> for a "
    "number, <i>leafless, flushing, mature</i> for categories, and for yes/no the words written for "
    "<i>no, yes</i> (e.g. <i>alive, dead</i>). Select a row to edit what Claude is told about it: "
    "a precise definition is the biggest lever on the quality of the answers. <b>Share</b>: tick it for "
    "fields that are a share of the crown's surface (leaf, flower, fruit, liana cover): they cannot add "
    "up to more than 100, so Claude is told that and any answer that does is scaled down to 100. "
    "<b>Remind</b>: Claude is told the tree's last recorded value of the field, its date and the days "
    "since (for leaf age, the age it would have now).")


def _norm(fp):
    return annot.norm_fp(fp)


def _is_simple_ring(pts):
    return (isinstance(pts, (list, tuple)) and len(pts) >= 3 and
            isinstance(pts[0], (list, tuple)) and len(pts[0]) == 2 and
            not isinstance(pts[0][0], (list, tuple)))


def _hint(text):
    lab = QtWidgets.QLabel(text)
    lab.setWordWrap(True)
    lab.setStyleSheet("color:#666;")
    return lab


class _Worker(QtCore.QThread):
    result = QtCore.pyqtSignal(object, object, bool)   # job, result dict, from cache
    message = QtCore.pyqtSignal(str)
    failed = QtCore.pyqtSignal(str)
    finished_counts = QtCore.pyqtSignal(int, int)

    def __init__(self, jobs, client, rubric, model, cache_dir, opts, parent=None, raw_provider=None):
        super().__init__(parent)
        self.jobs, self.client, self.rubric = jobs, client, rubric
        self.model, self.cache_dir, self.opts = model, cache_dir, opts
        self.raw_provider = raw_provider        # a crown stitched from the raw frames (raw jobs)
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        try:
            done, bad = ca.annotate_jobs(
                self.jobs, self.client, self.rubric, self.model, self.cache_dir,
                use_previous=self.opts["previous"], match_colours=self.opts["match"],
                use_reference=self.opts["reference"], use_history=self.opts["history"],
                keep_dead=self.opts["keep_dead"], wet_months=self.opts.get("wet") or None,
                ref_at_current=self.opts.get("ref_coarse", True),
                on_result=lambda j, r, c: self.result.emit(j, r, c),
                on_log=self.message.emit, should_stop=lambda: self._stop, raw_provider=self.raw_provider)
            self.finished_counts.emit(done, bad)
        except SystemExit as exc:                   # a fatal, user-fixable problem
            self.failed.emit(str(exc))
        except Exception as exc:
            logging.exception("crown annotator worker failed")
            self.failed.emit(str(exc))


class CrownAnnotateDialog(QtWidgets.QDialog):
    def __init__(self, project_tab):
        super().__init__(project_tab)
        self.pt = project_tab
        self.setWindowTitle("Annotate crowns with Claude")
        self.setWindowFlag(QtCore.Qt.WindowContextHelpButtonHint, False)
        scr = QtWidgets.QApplication.primaryScreen()
        avail = scr.availableGeometry() if scr is not None else None
        h = min(820, int(avail.height() * 0.85)) if avail is not None else 700
        w = min(820, int(avail.width() * 0.9)) if avail is not None else 800
        self.resize(w, h)
        self.setMinimumSize(440, 320)
        self.worker = None
        self._applied = 0
        self._touched = set()
        self._loading_row = False
        self._build()
        self._load_settings()
        self._fill_roots()

    # ------------------------------------------------------------------ UI
    def _build(self):
        # The settings scroll; the summary, progress, log and buttons stay put
        # at the bottom, so Annotate/Stop/Close are visible on any screen.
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

        # --- which crowns -----------------------------------------------------
        which = QtWidgets.QGroupBox("1. Which crowns")
        wl = QtWidgets.QVBoxLayout(which)
        form = QtWidgets.QFormLayout()
        self.root_combo = QtWidgets.QComboBox()
        self.root_combo.currentIndexChanged.connect(self._on_root)
        self.root_combo.setToolTip(
            "One root, or 'All roots': then the images of every root form ONE series (root by "
            "root, in the order below), and each tree is annotated on all of them.")
        form.addRow("Root:", self.root_combo)
        wl.addLayout(form)
        split = QtWidgets.QHBoxLayout()
        left = QtWidgets.QVBoxLayout()
        lrow = QtWidgets.QHBoxLayout()
        lrow.addWidget(QtWidgets.QLabel("Images, oldest first (drag to reorder):"))
        lrow.addStretch(1)
        self.sort_btn = QtWidgets.QPushButton("Sort by date in name")
        self.sort_btn.setToolTip(
            "Orders the images by the date in their file names (2021_03_25, 20200801, February_2025, "
            "...). Images with no readable date go to the end, in their current order. The root's own "
            "order is often not chronological, and the series only works in time order.")
        self.sort_btn.clicked.connect(self._sort_by_date)
        lrow.addWidget(self.sort_btn)
        left.addLayout(lrow)
        self.image_list = QtWidgets.QListWidget()
        self.image_list.setDragDropMode(QtWidgets.QAbstractItemView.InternalMove)
        self.image_list.model().rowsMoved.connect(self._update_summary)
        self.image_list.setMinimumHeight(90)
        self.image_list.setToolTip(
            "The order is the time series. Each crown is shown with the same crown on the image "
            "above it, and colours are matched to the first image.")
        left.addWidget(self.image_list)
        right = QtWidgets.QVBoxLayout()
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Trees (polygon groups):"))
        row.addStretch(1)
        b_all = QtWidgets.QPushButton("All")
        b_none = QtWidgets.QPushButton("None")
        b_all.clicked.connect(lambda: self._check_trees(True))
        b_none.clicked.connect(lambda: self._check_trees(False))
        row.addWidget(b_all)
        row.addWidget(b_none)
        right.addLayout(row)
        self.tree_list = QtWidgets.QListWidget()
        self.tree_list.setMinimumHeight(90)
        self.tree_list.itemChanged.connect(self._update_summary)
        right.addWidget(self.tree_list)
        split.addLayout(left, 1)
        split.addLayout(right, 1)
        wl.addLayout(split)
        wl.addWidget(_hint("Only single-outline polygons are read. The same tree must have the same "
                           "group name on every image (as 'Copy to all roots' or Find canopy make it)."))
        lay.addWidget(which)

        # --- fields -------------------------------------------------------------
        fbox = QtWidgets.QGroupBox("2. What Claude should estimate")
        fl = QtWidgets.QVBoxLayout(fbox)
        h = QtWidgets.QLabel(HELP_FIELDS)
        h.setWordWrap(True)
        h.setTextFormat(QtCore.Qt.RichText)
        h.setStyleSheet("color:#555;")
        fl.addWidget(h)
        self.table = QtWidgets.QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Use", "Property", "Type", "Range / categories", "Share", "Stays",
                                              "Remind"])
        tips = ["Tick to ask Claude for this field.",
                "The Annotator property the answer is written to.",
                "Number on a range, one of several categories, or yes/no.",
                "Number: min-max (e.g. 0-100). Categories: comma-separated. "
                "Yes/no: the two words written for no, yes (e.g. alive, dead).",
                "Tick for fields that are a share of the crown's surface (leaf, flower, fruit, "
                "liana cover): together they cannot exceed 100. Claude is told so, and an answer "
                "that adds up to more is scaled down to 100 in proportion.",
                "Yes/no fields (and categories with final values, such as crown status 'dead snag' "
                "or 'gone'): once Claude says yes (e.g. 'dead') it stays yes on every later "
                "image of that tree, with no further call. Trees do not come back to life.",
                "Remind the model of the last value: Claude is told this tree's last recorded value "
                "of the field (the last non-empty one, even if dates in between were skipped), its "
                "date and the days since. For a count of days such as leaf age it is also told the "
                "value it would have now if nothing changed."]
        for i, t in enumerate(tips):
            self.table.horizontalHeaderItem(i).setToolTip(t)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        hh.setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(3, QtWidgets.QHeaderView.Stretch)
        hh.setSectionResizeMode(4, QtWidgets.QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(5, QtWidgets.QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(6, QtWidgets.QHeaderView.ResizeToContents)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.setMinimumHeight(170)
        self.table.currentCellChanged.connect(self._on_row)
        self.table.itemChanged.connect(self._update_summary)
        fl.addWidget(self.table)
        brow = QtWidgets.QHBoxLayout()
        add = QtWidgets.QPushButton("Add field ▾")
        menu = QtWidgets.QMenu(add)
        for kind, label in KIND_LABELS:
            menu.addAction("New: %s" % label, lambda k=kind: self._add_blank(k))
        menu.addSeparator()
        for p in ca.PRESET_FIELDS:
            menu.addAction("Example: %s" % p["name"], lambda p=p: self._add_row(p, select=True))
        add.setMenu(menu)
        rem = QtWidgets.QPushButton("Remove field")
        rem.clicked.connect(self._remove_row)
        reset = QtWidgets.QPushButton("Reset to defaults")
        reset.clicked.connect(self._reset_fields)
        brow.addWidget(add)
        brow.addWidget(rem)
        brow.addStretch(1)
        brow.addWidget(reset)
        fl.addLayout(brow)
        self.def_label = QtWidgets.QLabel("What Claude is told about this field:")
        fl.addWidget(self.def_label)
        self.def_edit = QtWidgets.QPlainTextEdit()
        self.def_edit.setMaximumHeight(80)
        self.def_edit.setPlaceholderText(
            "Define the field as you would for a new field assistant: what counts, what does not, "
            "and what 0 and the maximum mean.")
        self.def_edit.textChanged.connect(self._on_def_edited)
        fl.addWidget(self.def_edit)
        extra = QtWidgets.QHBoxLayout()
        self.conf_check = QtWidgets.QCheckBox("Also save Claude's confidence (0–100) to")
        self.conf_check.setChecked(True)
        self.conf_check.setToolTip("Lets you sort or filter the answers Claude was unsure about.")
        self.conf_name = QtWidgets.QLineEdit(CONF_NAME)
        extra.addWidget(self.conf_check)
        extra.addWidget(self.conf_name, 1)
        fl.addLayout(extra)
        self.note_check = QtWidgets.QCheckBox("Save what Claude saw (its observations) on the polygon (property "
                                              "'claude_note': exported, not an Annotator slider)")
        self.note_check.setChecked(True)
        fl.addWidget(self.note_check)
        lay.addWidget(fbox)

        # --- imagery + options ----------------------------------------------------
        obox = QtWidgets.QGroupBox("3. About the images")
        ol = QtWidgets.QVBoxLayout(obox)
        ol.addWidget(QtWidgets.QLabel("Describe the imagery for Claude (sensor, place, forest type):"))
        self.site_edit = QtWidgets.QPlainTextEdit()
        self.site_edit.setMaximumHeight(60)
        self.site_edit.setPlaceholderText(ca.DEFAULT_SITE)
        ol.addWidget(self.site_edit)
        self.match_check = QtWidgets.QCheckBox(
            "Match colours to the first image, using the area around each crown")
        self.match_check.setChecked(True)
        self.match_check.setToolTip(
            "Surveys differ in exposure and colour balance, and Claude can read a colour cast as "
            "biology. The correction is fitted on the pixels OUTSIDE the outline (a wider window) "
            "and applied to the whole crop, so a crown that really changed keeps its change.")
        ol.addWidget(self.match_check)
        self.prev_check = QtWidgets.QCheckBox("Show Claude the previous image of the same crown")
        self.prev_check.setChecked(True)
        self.prev_check.setToolTip("Helps judge change (leaf loss, death), but doubles the images sent.")
        ol.addWidget(self.prev_check)
        self.ref_check = QtWidgets.QCheckBox("Also show the FIRST image of the tree (what the tracked tree looks like)")
        self.ref_check.setChecked(True)
        self.ref_check.setToolTip(
            "Without it Claude only sees the image before, so after a tree has died it cannot tell "
            "what the crown was. A third image per call, a bit more cost.")
        ol.addWidget(self.ref_check)
        self.coarse_check = QtWidgets.QCheckBox(
            "…and that first image again at the current image's pixel size, when the current one is coarser")
        self.coarse_check.setChecked(True)
        self.coarse_check.setToolTip(
            "A 2 cm reference next to a 15 cm image compares fine twigs with blur. The reference is "
            "also shown brought to the current pixel size, so like is compared with like (one more "
            "image per call, only when the current image is coarser).")
        ol.addWidget(self.coarse_check)
        self.hist_check = QtWidgets.QCheckBox("Tell Claude its earlier answer for this tree")
        self.hist_check.setChecked(True)
        self.hist_check.setToolTip("The previous annotation is given as context (not as the answer).")
        ol.addWidget(self.hist_check)
        self.dead_check = QtWidgets.QCheckBox("Once a tree is dead, keep it dead on later images (no more calls)")
        self.dead_check.setChecked(True)
        self.dead_check.setToolTip(
            "Applies to the Yes/no fields marked 'Stays' (the computed 'dead': two 'crown present: no' "
            "answers in a row). Saves cost and stops a dead tree from being 'resurrected' by "
            "neighbours' foliage inside the outline.")
        ol.addWidget(self.dead_check)
        self.skip_check = QtWidgets.QCheckBox("Skip crowns that already have every ticked field filled")
        self.skip_check.setChecked(True)
        self.skip_check.toggled.connect(self._update_summary)
        ol.addWidget(self.skip_check)
        self.raw_check = QtWidgets.QCheckBox("Add the raw frames' flight (Phase One) as a date")
        self.raw_check.setToolTip(
            "Each crown stitched from the raw frames it was found in (Annotator → Raw frames), sent as one "
            "more date of the series at the crop's own size (≤1024 px, the same cost as any other date). "
            "Its answers go on the crown's orthomosaic polygon as <field>@<flight date>.")
        self.raw_check.setEnabled(False)
        self.raw_check.toggled.connect(self._toggle_raw)
        ol.addWidget(self.raw_check)
        lay.addWidget(obox)

        # --- rules over time ------------------------------------------------------------
        rbox = QtWidgets.QGroupBox("5. Rules over time")
        rl = QtWidgets.QGridLayout(rbox)
        rl.addWidget(_hint(
            "A tree that is bare in the dry season may only be deciduous; a dead tree stays bare in "
            "the rains. Give the wet-season months and a 'dead' answer is only made final once it is "
            "seen on a wet-season image, and the series rule below needs one too. Leave the months "
            "empty to switch the season logic off."), 0, 0, 1, 4)
        rl.addWidget(QtWidgets.QLabel("Wet-season months:"), 1, 0)
        self.wet_edit = QtWidgets.QLineEdit()
        self.wet_edit.setPlaceholderText("e.g. May-Nov  (BCI), or 5-11, or 5,6,7,8,9,10,11")
        self.wet_edit.textChanged.connect(self._update_summary)
        rl.addWidget(self.wet_edit, 1, 1, 1, 3)
        self.rule_check = QtWidgets.QCheckBox("After each run, also mark trees dead from their leaf-cover series")
        self.rule_check.setToolTip(
            "Claude judges one date at a time and is cautious about death. This rule looks at the "
            "whole series: a tree counts as dead from the first date after which its leaf cover stays "
            "low on every image (low = at or under the threshold, or under the given share of its "
            "best earlier value), for at least the given number of images, including a wet-season "
            "one when months are set. A tree that leafs out again is never marked.")
        rl.addWidget(self.rule_check, 2, 0, 1, 4)
        rl.addWidget(QtWidgets.QLabel("Leaf field:"), 3, 0)
        self.rule_leaf = QtWidgets.QComboBox()
        self.rule_leaf.setEditable(True)
        rl.addWidget(self.rule_leaf, 3, 1)
        rl.addWidget(QtWidgets.QLabel("Low if ≤"), 3, 2)
        self.rule_thr = QtWidgets.QDoubleSpinBox()
        self.rule_thr.setRange(0, 100)
        self.rule_thr.setValue(30)
        self.rule_thr.setSuffix(" %")
        rl.addWidget(self.rule_thr, 3, 3)
        rl.addWidget(QtWidgets.QLabel("or ≤ this share of its best earlier value:"), 4, 0, 1, 2)
        self.rule_rel = QtWidgets.QSpinBox()
        self.rule_rel.setRange(0, 100)
        self.rule_rel.setValue(40)
        self.rule_rel.setSuffix(" %")
        self.rule_rel.setToolTip("0 switches the relative test off. 40 % means: leaf cover fell to "
                                 "under 40 % of the tree's best earlier value (e.g. 85 -> 34).")
        rl.addWidget(self.rule_rel, 4, 3)
        rl.addWidget(QtWidgets.QLabel("Low on at least this many images, to the last one:"), 5, 0, 1, 2)
        self.rule_n = QtWidgets.QSpinBox()
        self.rule_n.setRange(1, 20)
        self.rule_n.setValue(2)
        rl.addWidget(self.rule_n, 5, 3)
        self.rule_btn = QtWidgets.QPushButton("Apply the rule to the stored values now")
        self.rule_btn.setToolTip("Uses the values already in the Annotator for the trees and image "
                                 "order above. No call to Claude.")
        self.rule_btn.clicked.connect(lambda: self._apply_death_rule(verbose=True))
        rl.addWidget(self.rule_btn, 6, 0, 1, 4)
        lay.addWidget(rbox)

        # --- backend --------------------------------------------------------------
        be = QtWidgets.QGroupBox("4. Which Claude")
        bl = QtWidgets.QGridLayout(be)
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
        self.model_edit.addItems(ca.MODELS)
        self.model_edit.setToolTip(
            "Haiku: fastest and cheapest, good for leaf cover and dead/alive. Sonnet/Opus: "
            "slower and dearer, worth trying for subtle fields (lianas, flowers). Compare a few "
            "crowns against your own labels before a large run.")
        self.model_edit.currentTextChanged.connect(self._update_summary)
        bl.addWidget(QtWidgets.QLabel("Use:"), 0, 0)
        bl.addWidget(self.backend_combo, 0, 1)
        bl.addWidget(self.setup_btn, 0, 2)
        bl.addWidget(QtWidgets.QLabel("API key:"), 1, 0)
        bl.addWidget(self.key_edit, 1, 1)
        bl.addWidget(self.remember, 1, 2)
        bl.addWidget(QtWidgets.QLabel("Model:"), 2, 0)
        bl.addWidget(self.model_edit, 2, 1, 1, 2)
        self.backend_note = _hint("")
        bl.addWidget(self.backend_note, 3, 0, 1, 3)
        lay.addWidget(be)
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
        self.log.setMaximumHeight(70)
        outer.addWidget(self.log)
        btns = QtWidgets.QHBoxLayout()
        self.start_btn = QtWidgets.QPushButton("Annotate")
        self.start_btn.setDefault(True)
        self.start_btn.clicked.connect(self._start)
        self.stop_btn = QtWidgets.QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._stop)
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(self.close)
        btns.addStretch(1)
        btns.addWidget(self.start_btn)
        btns.addWidget(self.stop_btn)
        btns.addWidget(close)
        outer.addLayout(btns)

    # ------------------------------------------------------------ field table
    def _add_row(self, f, select=False):
        f = dict(f)
        self.table.blockSignals(True)
        r = self.table.rowCount()
        self.table.insertRow(r)
        use = QtWidgets.QTableWidgetItem()
        use.setFlags(QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
        use.setCheckState(QtCore.Qt.Checked if f.get("use", True) else QtCore.Qt.Unchecked)
        self.table.setItem(r, 0, use)
        name = QtWidgets.QTableWidgetItem(f.get("name", ""))
        name.setData(QtCore.Qt.UserRole, f.get("description", ""))
        name.setData(EXTRA_ROLE, {k: f[k] for k in EXTRA_KEYS if k in f})
        self.table.setItem(r, 1, name)
        kind = QtWidgets.QComboBox()
        for k, label in KIND_LABELS:
            kind.addItem(label, k)
        kind.setCurrentIndex(max(0, kind.findData(f.get("kind", ca.KIND_NUMBER))))
        kind.currentIndexChanged.connect(lambda _i, c=kind: self._on_kind(c))
        self.table.setCellWidget(r, 2, kind)
        if f.get("kind") == ca.KIND_NUMBER or "kind" not in f:
            rng = "%g-%g" % (f.get("min", 0), f.get("max", 100))
        else:
            rng = ", ".join(f.get("choices") or [])
        self.table.setItem(r, 3, QtWidgets.QTableWidgetItem(rng))
        share = QtWidgets.QTableWidgetItem()
        share.setFlags(QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
        is_num = f.get("kind", ca.KIND_NUMBER) == ca.KIND_NUMBER
        share_on = f["share"] if "share" in f else ca.default_share(f.get("name", ""))
        share.setCheckState(QtCore.Qt.Checked if (is_num and share_on) else QtCore.Qt.Unchecked)
        if not is_num:
            share.setFlags(QtCore.Qt.ItemIsEnabled)
        self.table.setItem(r, 4, share)
        stays = QtWidgets.QTableWidgetItem()
        can_stay = self._can_stay(f.get("kind"), f.get("permanent_values"))
        if f.get("kind") == ca.KIND_BOOL:
            stays_on = f["permanent"] if "permanent" in f else ca.default_permanent(f.get("name", ""))
        else:
            stays_on = f.get("permanent", True)
        stays.setCheckState(QtCore.Qt.Checked if (can_stay and stays_on) else QtCore.Qt.Unchecked)
        stays.setFlags((QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
                       if can_stay else QtCore.Qt.ItemIsEnabled)
        if f.get("kind") == ca.KIND_CHOICE and can_stay:
            stays.setToolTip("Final categories: %s" % ", ".join(f.get("permanent_values") or []))
        self.table.setItem(r, 5, stays)
        remind = QtWidgets.QTableWidgetItem()
        remind.setFlags(QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
        remind.setCheckState(QtCore.Qt.Checked if f.get("remind_last") else QtCore.Qt.Unchecked)
        remind.setToolTip("Remind the model of the last value")
        self.table.setItem(r, 6, remind)
        self.table.blockSignals(False)
        if select:
            self.table.setCurrentCell(r, 1)
        self._update_summary()

    @staticmethod
    def _can_stay(kind, permanent_values):
        """Whether the 'Stays' tick applies: yes/no fields, and categories that
        have final values (crown status: dead snag, gone)."""
        return kind == ca.KIND_BOOL or (kind == ca.KIND_CHOICE and bool(permanent_values))

    def _add_blank(self, kind):
        defaults = {ca.KIND_NUMBER: {"min": 0, "max": 100},
                    ca.KIND_CHOICE: {"choices": ["option A", "option B"]},
                    ca.KIND_BOOL: {"choices": ["no", "yes"]}}[kind]
        self._add_row(dict({"name": "new field", "kind": kind, "use": True, "description": ""},
                           **defaults), select=True)
        self.table.editItem(self.table.item(self.table.rowCount() - 1, 1))

    def _on_kind(self, combo):
        for r in range(self.table.rowCount()):
            if self.table.cellWidget(r, 2) is combo:
                k = combo.currentData()
                txt = {ca.KIND_NUMBER: "0-100", ca.KIND_CHOICE: "option A, option B",
                       ca.KIND_BOOL: "no, yes"}[k]
                self.table.item(r, 3).setText(txt)
                sh = self.table.item(r, 4)
                if k == ca.KIND_NUMBER:
                    sh.setFlags(QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
                else:
                    sh.setCheckState(QtCore.Qt.Unchecked)
                    sh.setFlags(QtCore.Qt.ItemIsEnabled)
                st = self.table.item(r, 5)
                extra = self.table.item(r, 1).data(EXTRA_ROLE) or {}
                if self._can_stay(k, extra.get("permanent_values")):
                    st.setFlags(QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
                else:
                    st.setCheckState(QtCore.Qt.Unchecked)
                    st.setFlags(QtCore.Qt.ItemIsEnabled)
                break

    def _remove_row(self):
        r = self.table.currentRow()
        if r >= 0:
            self.table.removeRow(r)
            self._on_row(self.table.currentRow())
            self._update_summary()

    def _reset_fields(self):
        self.table.setRowCount(0)
        for f in self._default_fields():
            self._add_row(f)
        if self.table.rowCount():
            self.table.setCurrentCell(0, 1)

    def _on_row(self, row, *_):
        self._loading_row = True
        it = self.table.item(row, 1) if row is not None and row >= 0 else None
        self.def_edit.setEnabled(it is not None)
        self.def_edit.setPlainText(it.data(QtCore.Qt.UserRole) or "" if it else "")
        self.def_label.setText("What Claude is told about '%s':" % it.text() if it
                               else "What Claude is told about this field:")
        self._loading_row = False

    def _on_def_edited(self):
        if self._loading_row:
            return
        it = self.table.item(self.table.currentRow(), 1)
        if it is not None:
            it.setData(QtCore.Qt.UserRole, self.def_edit.toPlainText())

    def _row_field(self, r):
        """The field spec of one table row (not yet validated)."""
        kind = self.table.cellWidget(r, 2).currentData()
        extra = dict(self.table.item(r, 1).data(EXTRA_ROLE) or {})
        f = dict(extra)
        f.update({"use": self.table.item(r, 0).checkState() == QtCore.Qt.Checked,
                  "name": self.table.item(r, 1).text().strip(),
                  "description": self.table.item(r, 1).data(QtCore.Qt.UserRole) or "",
                  "kind": kind,
                  "share": kind == ca.KIND_NUMBER and self.table.item(r, 4).checkState() == QtCore.Qt.Checked,
                  "permanent": self._can_stay(kind, extra.get("permanent_values"))
                  and self.table.item(r, 5).checkState() == QtCore.Qt.Checked,
                  "remind_last": self.table.item(r, 6).checkState() == QtCore.Qt.Checked})
        rng = self.table.item(r, 3).text().strip()
        if kind == ca.KIND_NUMBER:
            parts = rng.replace("–", "-").replace(" to ", "-").split("-")
            try:
                f["min"], f["max"] = float(parts[0]), float(parts[1])
            except (ValueError, IndexError):
                raise ValueError("'%s': write the range as min-max, e.g. 0-100" % f["name"])
        else:
            f["choices"] = [c.strip() for c in rng.split(",") if c.strip()]
        return f

    def _fields(self, validate=True):
        out = []
        for r in range(self.table.rowCount()):
            f = self._row_field(r)
            out.append(ca.normalise_field(f) if validate else f)
        if validate:
            for f in out:
                if f["use"] and f["kind"] == ca.KIND_CHOICE and                         [c.lower() for c in f["choices"]] == ["option a", "option b"]:
                    raise ValueError("'%s' still has the placeholder categories 'option A, option B'. "
                                     "Type the real categories (comma-separated)." % f["name"])
            names = [f["name"].lower() for f in out if f["use"]]
            dup = {n for n in names if names.count(n) > 1}
            if dup:
                raise ValueError("Two fields write to the same property: %s" % ", ".join(sorted(dup)))
        return out

    def _default_fields(self):
        """The built-in fields, renamed to the project's existing Annotator
        properties where one clearly matches (and then ticked)."""
        out = []
        for f in ca.DEFAULT_FIELDS:
            f = dict(f)
            found = self._existing_property(MATCH_WORDS.get(f["name"], (f["name"],)))
            if found:
                f["name"], f["use"] = found, True
            out.append(f)
        return out

    def _upgrade_saved(self, fields):
        """Project files saved with older built-in definitions: bring the built-in
        fields up to the current ones (and the 'Stays' flag), keeping the names,
        ticks and ranges the user set. Logged, so an edited definition can be
        put back by hand."""
        out, changed, seen = [], [], set()
        builtins = list(ca.DEFAULT_FIELDS)       # (an asked 'dead' becomes the computed one)
        for f in fields:
            f = dict(f)
            name = str(f.get("name", ""))
            for d in builtins:
                words = MATCH_WORDS.get(d["name"], (d["name"],))
                if f.get("kind") != d["kind"] or not (name.lower() == d["name"] or _name_matches(name, words)):
                    continue
                seen.add(d["name"])
                if f.get("description") != d["description"]:
                    f["description"] = d["description"]
                    if "permanent" in d:
                        f["permanent"] = d["permanent"]
                    if d["kind"] == ca.KIND_CHOICE:
                        # the description defines the categories: keep them in step
                        # (a category with a comma was split in two by the table)
                        f["choices"] = list(d["choices"])
                    changed.append(name)
                for k in EXTRA_KEYS + ("remind_last",):        # flags newer than the saved file
                    if k in d and k not in f:
                        f[k] = d[k]
                break
            out.append(f)
        added = []
        for d in ca.DEFAULT_FIELDS:         # built-in fields newer than the saved file: offered, not ticked
            if d["name"] not in seen and not any(
                    str(f.get("name", "")).lower() == d["name"] for f in out):
                out.append(dict(d, use=False))
                added.append(d["name"])
        # a computed field in use needs the answers it is computed from (and
        # those theirs: days dead <- dead <- crown present)
        for _ in range(3):
            for f in out:
                if f.get("use") and f.get("compute"):
                    for src in (f.get("flush_field"), f.get("age_field"), f.get("from_field"),
                                f.get("dead_field")):
                        for g in out:
                            if src and g.get("name") == src and g["name"] in added:
                                g["use"] = True
        if changed or added:
            msg = []
            if changed:
                msg.append("Updated the built-in definitions of: %s." % ", ".join(changed))
            if added:
                msg.append("New built-in fields added (not ticked): %s." % ", ".join(added))
            QtCore.QTimer.singleShot(0, lambda: self._log(" ".join(msg)))
        return out

    # ----------------------------------------------------------- persistence
    def _project_file(self):
        pf = getattr(self.pt, "project_folder", None)
        return os.path.join(os.fspath(pf), PROJECT_FILE) if pf else None

    def _load_settings(self):
        data = {}
        path = self._project_file()
        if path and os.path.isfile(path):
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    data = json.load(fh) or {}
            except Exception:
                logging.warning("could not read %s", path, exc_info=True)
        fields = data.get("fields") or self._default_fields()
        if data.get("fields") and int(data.get("defaults_version") or 0) < ca.DEFAULTS_VERSION:
            fields = self._upgrade_saved(fields)
        for f in fields:
            self._add_row(f)
        if self.table.rowCount():
            self.table.setCurrentCell(0, 1)
        self.site_edit.setPlainText(data.get("site") or ca.DEFAULT_SITE)
        self.match_check.setChecked(bool(data.get("match_colours", True)))
        self.prev_check.setChecked(bool(data.get("previous_image", True)))
        self.ref_check.setChecked(bool(data.get("reference_image", True)))
        self.coarse_check.setChecked(bool(data.get("reference_at_current", True)))
        self.hist_check.setChecked(bool(data.get("history", True)))
        self.dead_check.setChecked(bool(data.get("keep_dead", True)))
        rules = data.get("rules") or {}
        self.wet_edit.setText(rules.get("wet_months", ""))
        self.rule_check.setChecked(bool(rules.get("series_death", False)))
        self.rule_thr.setValue(float(rules.get("threshold", 30)))
        self.rule_rel.setValue(int(rules.get("relative", 40)))
        self.rule_n.setValue(int(rules.get("min_images", 2)))
        self._refresh_leaf_choices(rules.get("leaf_field"))
        s = QtCore.QSettings(*SETTINGS_ID)
        try:
            saved_be = s.value(BACKEND_SETTING, "", type=str)
            model = s.value(MODEL_SETTING, "", type=str)
            k = s.value(KEY_SETTING, "", type=str)
        except Exception:
            saved_be, model, k = "", "", ""
        want = saved_be or ("claude-cli" if self.cli_path else "api")
        self.backend_combo.setCurrentIndex(max(0, self.backend_combo.findData(want)))
        self.model_edit.setCurrentText(model or ca.MODEL)
        if k:
            self.key_edit.setText(k)
            self.remember.setChecked(True)
        self._sync_backend()

    def _save_settings(self, fields):
        path = self._project_file()
        if path:
            try:
                tmp = path + ".tmp"
                with open(tmp, "w", encoding="utf-8") as fh:
                    json.dump({"version": 2, "defaults_version": ca.DEFAULTS_VERSION, "site": self.site_edit.toPlainText().strip(),
                               "fields": fields, "match_colours": self.match_check.isChecked(),
                               "previous_image": self.prev_check.isChecked(),
                               "reference_image": self.ref_check.isChecked(),
                               "reference_at_current": self.coarse_check.isChecked(),
                               "history": self.hist_check.isChecked(),
                               "keep_dead": self.dead_check.isChecked(),
                               "rules": self._rule_settings()}, fh, indent=2)
                os.replace(tmp, path)
            except Exception:
                logging.warning("could not save %s", path, exc_info=True)
        try:
            s = QtCore.QSettings(*SETTINGS_ID)
            s.setValue(MODEL_SETTING, self._model())
            save_connection(self._backend(), self.key_edit.text(), self.remember.isChecked(), s)
        except Exception:
            pass

    # ----------------------------------------------------------- project data
    def _store(self):
        return annot.store_for(self.pt)

    def _existing_property(self, words):
        for p in self._store().properties:
            if _name_matches(p["name"], words):
                return p["name"]
        return None

    def _find_prop(self, name):
        for p in self._store().properties:
            if p["name"].lower() == name.lower():
                return p
        return None

    def _groups(self):
        return getattr(self.pt, "multispectral_image_data_groups", None) or {}

    ALL_ROOTS = "__all_roots__"

    def _fill_roots(self):
        names = list(self._groups().keys())
        self.root_combo.blockSignals(True)
        self.root_combo.clear()
        for n in names:
            self.root_combo.addItem(str(n), str(n))
        if len(names) > 1:
            self.root_combo.addItem("All roots (%d)" % len(names), self.ALL_ROOTS)
        cur = None
        try:
            cur = self.pt.get_current_root_name()
        except Exception:
            pass
        if cur in names:
            self.root_combo.setCurrentIndex(names.index(cur))
        self.root_combo.blockSignals(False)
        self._on_root()

    def _root_images(self):
        """[(label, path)] of the chosen root, or of every root, in root order
        and each root's own image order (duplicates dropped)."""
        want = self.root_combo.currentData()
        out, seen = [], set()
        for k, v in self._groups().items():
            if want != self.ALL_ROOTS and str(k) != want:
                continue
            for p in v:
                if not p or _norm(p) in seen:
                    continue
                seen.add(_norm(p))
                stem = os.path.splitext(os.path.basename(p))[0]
                d = ca.date_label(ca.parse_date(stem))
                label = ("%s  ·  %s" % (d, stem)) if d else stem
                out.append(("%s  ·  %s" % (k, label) if want == self.ALL_ROOTS else label, p))
        return out

    def _root_paths(self):
        return [p for _, p in self._root_images()]

    # ---------------------------------------------- the raw frames' flight
    def _raw_info(self, refresh=False):
        """(settings, PlacementStore, flight date) of the project's raw frames
        (Annotator → Raw frames), or None when they are not set up."""
        if getattr(self, "_raw_cache", None) is not None and not refresh:
            return self._raw_cache or None
        from . import raw_frames as RF
        pf = getattr(self.pt, "project_folder", None)
        info = False
        if pf and os.path.isfile(os.path.join(os.fspath(pf), RF.SETTINGS_FILE)):
            st = RF.load_settings(os.fspath(pf))
            if st.get("folder") and st.get("dsm"):
                store = RF.PlacementStore(os.fspath(pf))
                info = (st, store, RF.flight_date(st, store))
        self._raw_cache = info
        return info or None

    def _sync_raw_check(self):
        info = self._raw_info(refresh=True)
        if info is None:
            self.raw_check.setEnabled(False)
            self.raw_check.setToolTip("Set up the raw frames first: Annotator → Raw frames ▾ → Set up…")
            return
        st, store, date = info
        n = sum(1 for e in store.data.get("crowns", {}).values() if e.get("frames"))
        self.raw_check.setEnabled(bool(date))
        self.raw_check.setText("Add the raw frames' flight%s as a date" % (" (%s)" % date if date else ""))
        self.raw_check.setToolTip(
            ("Raw frames in %s; %d crown(s) prepared. " % (st.get("folder"), n)) +
            ("Each crown is stitched from the frames it was found in and sent as one more date of the series, "
             "at the crop's own size (≤1024 px: the same cost as any other date). The answers go on the crown's "
             "orthomosaic polygon as <field>@%s. Crowns not prepared yet: Annotator → Raw frames ▾ → "
             "Pre-process all crowns." % date if date else
             "The flight's date is unknown: give it in Annotator → Raw frames ▾ → Set up… (Flight date)."))

    def _raw_label(self):
        info = self._raw_info()
        return "%s  ·  raw frames' flight (stitched crowns)" % (info[2] if info else "?")

    def _toggle_raw(self, on):
        items = [self.image_list.item(i) for i in range(self.image_list.count())]
        had = [i for i, it in enumerate(items) if it.data(QtCore.Qt.UserRole) == RAW_KEY]
        for i in reversed(had):
            self.image_list.takeItem(i)
        if on:
            info = self._raw_info()
            d = ca.parse_date(info[2]) if info else None
            at = self.image_list.count()
            for i in range(self.image_list.count()):
                di = ca.parse_date(self.image_list.item(i).data(QtCore.Qt.UserRole))
                if d and di and di > d:
                    at = i
                    break
            it = QtWidgets.QListWidgetItem(self._raw_label())
            it.setData(QtCore.Qt.UserRole, RAW_KEY)
            it.setToolTip("The crowns stitched from the raw frames (Annotator → Raw frames); placed by date")
            self.image_list.insertItem(at, it)
        self._update_summary()

    def _item_date(self, p):
        if p == RAW_KEY:
            info = self._raw_info()
            return ca.parse_date(info[2]) if info and info[2] else None
        return ca.parse_date(p)

    def _on_root(self, *_):
        images = self._root_images()
        paths = [p for _, p in images]
        self.image_list.clear()
        for label, p in images:
            it = QtWidgets.QListWidgetItem(label)
            it.setData(QtCore.Qt.UserRole, p)
            it.setToolTip(p)
            self.image_list.addItem(it)
        if hasattr(self, "raw_check"):
            self._sync_raw_check()
            if self.raw_check.isChecked() and self.raw_check.isEnabled():
                self._toggle_raw(True)
        want = {_norm(p) for p in paths}
        trees = []
        for group, fm in (getattr(self.pt, "all_polygons", None) or {}).items():
            if isinstance(fm, dict) and any(_norm(fp) in want for fp in fm.keys()):
                trees.append(str(group))
        trees.sort(key=lambda s: (len(s), s))
        self.tree_list.blockSignals(True)
        self.tree_list.clear()
        for t in trees:
            it = QtWidgets.QListWidgetItem(t)
            it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.Checked)
            self.tree_list.addItem(it)
        self.tree_list.blockSignals(False)
        self._update_summary()

    def _sort_by_date(self):
        items = [(self.image_list.item(i).text(), self.image_list.item(i).data(QtCore.Qt.UserRole))
                 for i in range(self.image_list.count())]
        keyed = [(self._item_date(p), i, t, p) for i, (t, p) in enumerate(items)]
        keyed.sort(key=lambda k: (k[0] is None, k[0] or (0, 0, 0), k[1]))
        self.image_list.clear()
        for _d, _i, t, p in keyed:
            it = QtWidgets.QListWidgetItem(t)
            it.setData(QtCore.Qt.UserRole, p)
            it.setToolTip(p)
            self.image_list.addItem(it)
        und = [t for d, _i, t, _p in keyed if d is None]
        if und:
            self._log("No date in the name of: %s (left at the end; drag them into place)." % "; ".join(und))
        self._update_summary()

    def _check_trees(self, on):
        self.tree_list.blockSignals(True)
        for i in range(self.tree_list.count()):
            self.tree_list.item(i).setCheckState(QtCore.Qt.Checked if on else QtCore.Qt.Unchecked)
        self.tree_list.blockSignals(False)
        self._update_summary()

    def _ordered_images(self):
        return [self.image_list.item(i).data(QtCore.Qt.UserRole) for i in range(self.image_list.count())]

    def _checked_trees(self):
        return [self.tree_list.item(i).text() for i in range(self.tree_list.count())
                if self.tree_list.item(i).checkState() == QtCore.Qt.Checked]

    def _known_result(self, group, fp, used):
        """The values already stored for a crown, as a rubric result (or None)."""
        store = self._store()
        res = {}
        for f in used:
            p = self._find_prop(f["name"])
            v = store.get_value(group, fp, p["id"]) if p else annot.MISSING
            if v is annot.MISSING or v is None:
                continue
            if f["kind"] == ca.KIND_BOOL:
                res[f["name"]] = (v == f["choices"][1]) if p["kind"] == annot.KIND_CATEGORICAL \
                    else v >= (p["minimum"] + p["maximum"]) / 2.0
            elif f["kind"] == ca.KIND_NUMBER and p["kind"] == annot.KIND_NUMERIC:
                res[f["name"]] = float(v)
            else:
                res[f["name"]] = v
        return res or None

    # -------------------------------------------------------------- job list
    def _build_jobs(self, used_fields):
        """(jobs, skipped_odd_polygons). Reads each selected polygon once."""
        images = self._ordered_images()
        order = {_norm(p): i for i, p in enumerate(images)}
        store = self._store()
        prop_ids = [p["id"] for p in (self._find_prop(f["name"]) for f in used_fields) if p]
        complete_possible = len(prop_ids) == len(used_fields) and prop_ids
        skip = self.skip_check.isChecked()
        all_polygons = getattr(self.pt, "all_polygons", None) or {}
        jobs, odd = [], 0
        for group in self._checked_trees():
            fm = all_polygons.get(group) or {}
            for fp, rec in fm.items():
                i = order.get(_norm(fp))
                if i is None or not isinstance(rec, dict) or dict.get(rec, "is_mask_polygon", False):
                    continue
                pts = rec.get("points")
                space = (rec.get("coord_space") or "").lower()
                if not _is_simple_ring(pts) or space not in ("image", "pixel"):
                    odd += 1
                    continue
                done = bool(complete_possible) and all(
                    store.get_value(group, fp, pid) is not annot.MISSING for pid in prop_ids)
                ann = not (skip and done)
                jobs.append({"group": group, "filepath": images[i], "key": fp,
                             "points": [list(map(float, p)) for p in pts],
                             "ref_size": dict(rec.get("image_ref_size") or {}),
                             "order": i, "annotate": ann,
                             "known": self._known_result(group, fp, used_fields)})
        jobs += self._first_canopy_jobs(jobs)
        if RAW_KEY in images:
            jobs += self._raw_jobs(images, used_fields, skip)
        return jobs, odd

    def _first_canopy_jobs(self, jobs):
        """Each tree's FIRST image in the whole project (earliest date, then
        project order) as a context-only job when the run does not hold it
        (another root, or a single image annotated): the model always sees the
        crown as it was first drawn, the reference it compares with -- and can
        tell when the outline now sits on another tree."""
        all_polygons = getattr(self.pt, "all_polygons", None) or {}
        rank = {}
        for _root, paths in self._groups().items():
            for p in paths:
                if p and _norm(p) not in rank:
                    rank[_norm(p)] = len(rank)
        out = []
        for group in {j["group"] for j in jobs if not j.get("raw")}:
            cands = []
            for fp, rec in (all_polygons.get(group) or {}).items():
                if _norm(fp) not in rank or not isinstance(rec, dict) or dict.get(rec, "is_mask_polygon", False):
                    continue
                pts = rec.get("points")
                if not _is_simple_ring(pts) or (rec.get("coord_space") or "").lower() not in ("image", "pixel"):
                    continue
                d = ca.parse_date(os.path.splitext(os.path.basename(str(fp)))[0]) or (0, 0, 0)
                cands.append(((d[0] or 9999, d[1], d[2], rank[_norm(fp)]), fp, rec))
            if not cands:
                continue
            _k, fp, rec = min(cands, key=lambda t: t[0])
            mine = [j for j in jobs if j["group"] == group and not j.get("raw")]
            if any(_norm(j["key"]) == _norm(fp) for j in mine):
                continue                       # already in the run (its first image or not)
            first_run = min(mine, key=lambda j: j["order"])
            d_run = ca.parse_date(os.path.splitext(os.path.basename(str(first_run["filepath"])))[0]) or (0, 0, 0)
            if _k[0] != 9999 and (d_run[0] or 9999, d_run[1], d_run[2]) < _k[:3]:
                continue                       # the run starts earlier than any other image
            out.append({"group": group, "filepath": fp, "key": fp,
                        "points": [list(map(float, p)) for p in rec.get("points")],
                        "ref_size": dict(rec.get("image_ref_size") or {}),
                        "order": -1, "annotate": False, "known": None, "reference_only": True})
        if out:
            self._log("First image of %d tree(s) added as the reference (not annotated)." % len(out))
        return out

    def _raw_jobs(self, images, used_fields, skip):
        """One job per ticked crown with stored raw-frame placements: the crown
        on its orthomosaic polygon (the first of the series that has them),
        stitched from those frames when annotated."""
        from . import raw_frames as RF
        info = self._raw_info(refresh=True)
        if info is None or not info[2]:
            self._log("Raw frames: not set up, or the flight's date is unknown (Annotator → Raw frames ▾ → Set up…).")
            return []
        st, store, date = info
        i_raw = images.index(RAW_KEY)
        fp_ = RF.fingerprint(st)
        all_polygons = getattr(self.pt, "all_polygons", None) or {}
        out, missing, none_near = [], [], []
        for group in self._checked_trees():
            fm = all_polygons.get(group) or {}
            hit = None
            for p in images:
                if p == RAW_KEY:
                    continue
                key, rec = annot.find_record(all_polygons, group, p)
                if rec is None or not isinstance(rec, dict):
                    continue
                frames = store.get(group, key, fp_, RF.crown_hash(all_polygons, group, key))
                if frames:
                    hit = (key, rec, frames)
                    break
                if frames == []:
                    none_near.append(group)
            if hit is None:
                if group not in none_near and fm:
                    missing.append(group)
                continue
            key, rec, frames = hit
            props = rec.get("properties") or {}
            known = {}
            for f in used_fields:
                v = props.get("%s@%s" % (f["name"], date))
                if v is None:
                    continue
                if f["kind"] == ca.KIND_BOOL:          # stored as its label ("dead"): back to yes / no
                    v = (v == f["choices"][1]) if f.get("choices") and isinstance(v, str) else bool(v)
                known[f["name"]] = v
            ann = not (skip and len(known) == len(used_fields))
            out.append({"group": group, "filepath": key, "key": key, "points": [], "ref_size": {},
                        "order": i_raw, "annotate": ann, "known": known or None, "date": date,
                        "raw": {"source_fp": key, "frames": frames}})
        if missing:
            self._log("Raw frames: %d crown(s) not prepared yet, left out of the flight date: %s "
                      "(Annotator → Raw frames ▾ → Pre-process all crowns)." % (len(missing), ", ".join(missing[:12])
                                                                                  + (" …" if len(missing) > 12 else "")))
        if none_near:
            self._log("Raw frames: no frame near %d crown(s): %s." % (len(none_near), ", ".join(none_near[:12])))
        return out

    # ------------------------------------------------------------ backend
    def _backend(self):
        return self.backend_combo.currentData()

    def _model(self):
        return self.model_edit.currentText().strip() or ca.MODEL

    def _keep_connection(self, *_):
        save_connection(self._backend(), self.key_edit.text(), self.remember.isChecked())
        self._sync_backend()

    def _sync_backend(self, *_):
        api = self._backend() == "api"
        self.key_edit.setEnabled(api)
        self.remember.setEnabled(api)
        if api:
            self.backend_note.setText(
                key_note(self.key_edit.text(), self.remember.isChecked()) +
                "Billed per call on your Anthropic API account (console.anthropic.com). A Claude "
                "Pro or Max plan does not include API credits. The key stays on this computer "
                "and is saved only if you tick 'Remember'.")
        elif self.cli_path:
            self.backend_note.setText(
                "Runs Claude Code on your Claude login: no API bill, but it counts against your "
                "plan's usage limits and is slower (one crown at a time). If it says you are not "
                "signed in, press Set up and test, then Sign in.")
            self.backend_note.setToolTip(self.cli_path)
        else:
            self.backend_note.setText("Claude Code was not found on this computer; use an API key "
                                      "instead, or install Claude Code and sign in.")
        self._update_summary()

    def _refresh_leaf_choices(self, want=None):
        if not hasattr(self, "rule_leaf"):
            return
        cur = want or self.rule_leaf.currentText()
        names = []
        for r in range(self.table.rowCount()):
            w = self.table.cellWidget(r, 2)
            it = self.table.item(r, 1)
            if w is not None and it is not None and w.currentData() == ca.KIND_NUMBER:
                names.append(it.text().strip())
        self.rule_leaf.blockSignals(True)
        self.rule_leaf.clear()
        self.rule_leaf.addItems(names)
        if not cur:
            cur = next((n for n in names if "leaf" in n.lower() and "new" not in n.lower()), "")
        self.rule_leaf.setCurrentText(cur)
        self.rule_leaf.blockSignals(False)

    def _update_summary(self, *_):
        if not hasattr(self, "summary"):        # still building the widgets
            return
        self._refresh_leaf_choices()
        trees = len(self._checked_trees())
        imgs = self.image_list.count()
        try:
            nf = sum(1 for f in self._fields(validate=False) if f["use"])
        except Exception:
            nf = 0
        n = trees * imgs
        if self._backend() == "claude-cli":
            per = "roughly 10–60 s each on your Claude login"
        else:
            per = "API cost about %s per crown-image" % ("a fraction of a cent" if "haiku" in self._model()
                                                         else "a cent or two")
        self.summary.setText(
            "Up to <b>%d</b> crown-images (%d trees × %d images), %d field(s), model <b>%s</b>; %s. "
            "Crowns already filled are skipped when that box is ticked." % (
                n, trees, imgs, nf, self._model(), per))

    # ------------------------------------------------------------------ run
    def _log(self, text):
        self.log.appendPlainText(text)

    def _convert_to_slider(self, store, p, f):
        """Turn the categories property ``p`` into the number slider the field
        ``f`` needs, after asking when crowns already hold one of its categories
        (those values are cleared). True when converted."""
        pid = p["id"]
        n = sum(1 for fm in store.values.values() for vals in fm.values() if vals.get(pid) is not None)
        if n:
            ans = QtWidgets.QMessageBox.question(
                self, "Annotator property",
                "'%s' is a categories property in the Annotator (%s) and %d crown(s) hold one of "
                "its categories.\n\nTurn it into a %g-%g slider for Claude's numbers? Those "
                "%d value(s) are cleared." % (p["name"], ", ".join(p.get("choices") or []), n,
                                              f["min"], f["max"], n),
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No)
            if ans != QtWidgets.QMessageBox.Yes:
                return False
            for fm in store.values.values():
                for vals in fm.values():
                    vals.pop(pid, None)
        span = f["max"] - f["min"]
        store.update_property(pid, kind=annot.KIND_NUMERIC, minimum=f["min"], maximum=f["max"],
                              step=1.0 if span >= 20 else span / 100.0, choices=[])
        self._log("'%s' is now a %g-%g slider in the Annotator%s." % (
            p["name"], f["min"], f["max"], " (%d category value(s) cleared)" % n if n else ""))
        return True

    def _ensure_properties(self, used):
        """Create (or extend) the Annotator properties the run fills.
        Returns [(field, pid)] plus the confidence pid (or None)."""
        store = self._store()
        pairs, made = [], False
        for f in used:
            p = self._find_prop(f["name"])
            if p is None:
                if f["kind"] == ca.KIND_NUMBER:
                    span = f["max"] - f["min"]
                    pid = store.add_property(f["name"], minimum=f["min"], maximum=f["max"],
                                             step=1.0 if span >= 20 else span / 100.0)
                else:
                    pid = store.add_property(f["name"], kind=annot.KIND_CATEGORICAL,
                                             choices=list(f["choices"]))
                made = True
            else:
                pid = p["id"]
                if f["kind"] != ca.KIND_NUMBER and p["kind"] == annot.KIND_CATEGORICAL:
                    missing = [c for c in f["choices"] if c not in (p.get("choices") or [])]
                    if missing:
                        store.update_property(pid, choices=list(p.get("choices") or []) + missing)
                        made = True
                elif f["kind"] == ca.KIND_CHOICE and p["kind"] == annot.KIND_NUMERIC:
                    raise ValueError("'%s' already exists as a number slider in the Annotator; a "
                                     "categories field needs another name." % f["name"])
                elif f["kind"] == ca.KIND_NUMBER and p["kind"] == annot.KIND_CATEGORICAL:
                    # a number into a categories property: every answer would fail
                    # ("'80.0' is not a choice of 'leaf cover'")
                    if not self._convert_to_slider(store, p, f):
                        raise ValueError(
                            "'%s' is a categories property in the Annotator (%s), so it cannot hold "
                            "Claude's number. Rename the field, or let CanoPie turn the property "
                            "into a 0-100 slider." % (f["name"], ", ".join(p.get("choices") or [])))
                    made = True
            pairs.append((f, pid))
        conf = None
        if self.conf_check.isChecked():
            name = self.conf_name.text().strip() or CONF_NAME
            p = self._find_prop(name)
            if p is None:
                conf = store.add_property(name, minimum=0.0, maximum=100.0, step=1.0)
                made = True
            else:
                conf = p["id"]
        if made:
            annot.persist_to_project_json(self.pt)
            dlg = getattr(self.pt, "annotator", None)
            if dlg is not None:
                try:
                    dlg.schedule_refresh()
                except Exception:
                    pass
        return pairs, conf

    def _start(self):
        try:
            fields = self._fields()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Fields", str(exc))
            return
        used = [f for f in fields if f["use"]]
        if not used:
            QtWidgets.QMessageBox.information(self, "Nothing to fill", "Tick at least one field.")
            return
        empty = [f["name"] for f in used if not f["description"]]
        if empty and QtWidgets.QMessageBox.question(
                self, "Fields without a definition",
                "These fields have no definition for Claude: %s.\nClaude will only have the name "
                "to go on. Continue anyway?" % ", ".join(empty),
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No) != QtWidgets.QMessageBox.Yes:
            return
        try:
            ca.Rubric(used)                 # a computed field without its source, etc.
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Fields", str(exc))
            return
        try:
            self.pairs, self.conf_pid = self._ensure_properties(used)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Properties", str(exc))
            return
        jobs, odd = self._build_jobs(used)
        todo = [j for j in jobs if j["annotate"]]
        if odd:
            self._log("%d polygon(s) skipped: only single-outline polygons in image coordinates are read." % odd)
        if not todo:
            QtWidgets.QMessageBox.information(self, "Nothing to do",
                                              "No crowns to annotate (all filled, or none selected).")
            return
        try:
            if self._backend() == "api":
                client = ca.make_client(self.key_edit.text().strip() or None)
            else:
                client = ca.make_backend("claude-cli")
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Claude", str(exc))
            return
        if QtWidgets.QMessageBox.question(
                self, "Send crowns to Claude?",
                "%d crown-images will be cropped and sent to Anthropic's servers for analysis "
                "(model %s, %s).\n\nDo you want to continue?" % (
                    len(todo), self._model(),
                    "with the first and previous images" if self.ref_check.isChecked() else
                    ("with the previous image" if self.prev_check.isChecked() else "one image each")),
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No) != QtWidgets.QMessageBox.Yes:
            return
        self._save_settings(fields)
        rubric = ca.Rubric(used, self.site_edit.toPlainText().strip() or ca.DEFAULT_SITE,
                           matched=self.match_check.isChecked())
        pf = getattr(self.pt, "project_folder", None)
        cache_dir = os.path.join(os.fspath(pf), "crown_annotator_cache") if pf else None
        self._applied = 0
        self._touched = set()
        self.progress.setRange(0, len(todo))
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self._log("Starting: %d crown-images, model %s." % (len(todo), self._model()))
        raw_provider = None
        if any(j.get("raw") for j in jobs):
            from . import raw_frames as RF
            rst = dict(self._raw_info()[0])
            pt = self.pt

            def raw_provider(j, rst=rst, pt=pt):
                return RF.stitch_for_annotator(pt, rst, j["group"], j["raw"]["source_fp"], j["raw"]["frames"])
        self.worker = _Worker(jobs, client, rubric, self._model(), cache_dir, self._options(), self,
                              raw_provider=raw_provider)
        self.worker.result.connect(self._apply)
        self.worker.message.connect(self._log)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished_counts.connect(self._on_finished)
        self.worker.finished.connect(self._on_thread_end)
        self.worker.start()

    def _options(self):
        return {"previous": self.prev_check.isChecked(), "match": self.match_check.isChecked(),
                "reference": self.ref_check.isChecked(), "history": self.hist_check.isChecked(),
                "ref_coarse": self.coarse_check.isChecked(),
                "keep_dead": self.dead_check.isChecked(),
                "wet": ca.parse_months(self.wet_edit.text())}

    def _rule_settings(self):
        return {"wet_months": self.wet_edit.text().strip(), "series_death": self.rule_check.isChecked(),
                "leaf_field": self.rule_leaf.currentText().strip(), "threshold": self.rule_thr.value(),
                "relative": self.rule_rel.value(), "min_images": self.rule_n.value()}

    def _stop(self):
        if self.worker is not None:
            self.worker.stop()
            self._log("Stopping after the current crown…")

    def _value_for(self, f, prop, v):
        """A rubric answer as the value the Annotator property holds."""
        if v is None:
            return None
        if f["kind"] == ca.KIND_BOOL:
            if prop["kind"] == annot.KIND_CATEGORICAL:
                return f["choices"][1] if v else f["choices"][0]
            return prop["maximum"] if v else prop["minimum"]
        if f["kind"] == ca.KIND_NUMBER and prop["kind"] == annot.KIND_NUMERIC:
            step = float(prop.get("step") or 1.0)
            return round(v) if step >= 1 else round(v, 2)
        return v

    def _pairs_for(self, job):
        """The (field, pid) pairs to write for a job: a death confirmed by the
        next image (``update``) rewrites only the computed fields."""
        if job.get("update"):
            return [(f, pid) for f, pid in self.pairs if f.get("compute")]
        return self.pairs

    def _apply(self, job, res, cached):
        """GUI thread: write one crown's answer into its polygon + the store."""
        store = self._store()
        key, rec = annot.find_record(getattr(self.pt, "all_polygons", {}), job["group"], job["key"])
        if rec is None:
            return
        group = job["group"]
        if job.get("raw"):
            self._apply_raw(job, res, cached, key, rec)
            return
        update = bool(job.get("update"))
        writes = [(pid, self._value_for(f, store.property(pid), res.get(f["name"])))
                  for f, pid in self._pairs_for(job) if store.property(pid) is not None]
        if self.conf_pid and store.property(self.conf_pid) is not None and not update:
            c = res.get("confidence")
            writes.append((self.conf_pid, None if c is None else round(c * 100.0)))
        for pid, v in writes:
            try:
                store.set_value(group, key, pid, v)
                store.write_record(group, key, rec, pid)
            except Exception as exc:
                self._log("%s: %s" % (group, exc))
        props = dict(rec.get("properties") or {})
        if self.note_check.isChecked() and res.get("note") and not update:
            props[NOTE_KEY] = res["note"]
        if self.note_check.isChecked() and res.get("crown note") and not update:
            props[CROWN_NOTE_KEY] = res["crown note"]       # what the 'crown present' call saw
        if res.get("dead since"):
            props[DEAD_SINCE_KEY] = res["dead since"]
        elif not update:
            props.pop(DEAD_SINCE_KEY, None)
        rec["properties"] = props
        fn = getattr(self.pt, "_mark_polygon_dirty", None)
        if fn is not None:
            try:
                fn(group, key)
            except Exception:
                logging.debug("mark dirty failed", exc_info=True)
        self._touched.add((group, key))
        if update:
            self._log("%s / %s: dead from this image (confirmed by the next one)" % (
                group, os.path.splitext(os.path.basename(str(job["filepath"])))[0][:28]))
            return
        self._applied += 1
        self.progress.setValue(self._applied)
        shown = ", ".join("%s %s" % (f["name"], res.get(f["name"])) for f, _ in self.pairs[:3])
        self._log("%s / %s: %s%s" % (
            group, os.path.splitext(os.path.basename(str(job["filepath"])))[0][:28], shown,
            "  (cached)" if cached else ""))

    def _apply_raw(self, job, res, cached, key, rec):
        """The raw frames' flight: the answers as <field>@<date> properties of
        the crown's orthomosaic polygon (the frames are outside the project)."""
        d = job["date"]
        props = dict(rec.get("properties") or {})
        if res.get("dead since"):
            props["%s@%s" % (DEAD_SINCE_KEY, d)] = res["dead since"]
        for f, _pid in self._pairs_for(job):
            v = res.get(f["name"])
            if f["kind"] == ca.KIND_BOOL and v is not None and f.get("choices"):
                v = f["choices"][1] if v else f["choices"][0]
            props["%s@%s" % (f["name"], d)] = v
        if self.conf_pid and res.get("confidence") is not None and not job.get("update"):
            props["confidence@%s" % d] = round(res["confidence"] * 100.0)
        if self.note_check.isChecked() and res.get("note") and not job.get("update"):
            props["%s@%s" % (NOTE_KEY, d)] = res["note"]
        rec["properties"] = props
        fn = getattr(self.pt, "_mark_polygon_dirty", None)
        if fn is not None:
            try:
                fn(job["group"], key)
            except Exception:
                logging.debug("mark dirty failed", exc_info=True)
        self._touched.add((job["group"], key))
        if job.get("update"):
            return
        self._applied += 1
        self.progress.setValue(self._applied)
        shown = ", ".join("%s %s" % (f["name"], res.get(f["name"])) for f, _ in self.pairs[:3])
        self._log("%s / raw frames %s: %s%s" % (job["group"], d, shown, "  (cached)" if cached else ""))

    def _on_failed(self, msg):
        self._log("Stopped: %s" % msg)
        QtWidgets.QMessageBox.warning(self, "Annotation stopped", msg)

    def _on_finished(self, done, bad):
        self._log("Finished: %d annotated, %d failed." % (done, bad))

    def _on_thread_end(self):
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.worker = None
        if self.rule_check.isChecked():
            self._apply_death_rule(refresh=False)
        self._refresh_after(self._touched)

    def _refresh_after(self, touched):
        annot.persist_to_project_json(self.pt)
        for group, key in touched:
            try:
                self.pt._annotator_record_changed(group, key)
            except Exception:
                logging.debug("annotator refresh failed", exc_info=True)
        dlg = getattr(self.pt, "annotator", None)
        if dlg is not None:
            try:
                dlg.schedule_refresh()
            except Exception:
                pass

    def _apply_death_rule(self, verbose=False, refresh=True):
        """The series rule over the stored values (no call to Claude).
        Returns the number of crowns newly marked dead."""
        store = self._store()
        leaf = self._find_prop(self.rule_leaf.currentText().strip())
        if leaf is None or leaf["kind"] != annot.KIND_NUMERIC:
            self._log("Rule: no numeric Annotator property '%s' to read." % self.rule_leaf.currentText())
            return 0
        try:
            specs = [ca.normalise_field(self._row_field(r)) for r in range(self.table.rowCount())]
        except ValueError as exc:
            self._log("Rule: %s" % exc)
            return 0
        dead_spec = next((f for f in specs if f["kind"] == ca.KIND_BOOL and f.get("permanent")), None)
        if dead_spec is None:
            self._log("Rule: tick 'Stays' on the yes/no field that means dead.")
            return 0
        prop = self._find_prop(dead_spec["name"])
        if prop is None:
            pid = store.add_property(dead_spec["name"], kind=annot.KIND_CATEGORICAL,
                                     choices=list(dead_spec["choices"]))
            prop = store.property(pid)
        yes = dead_spec["choices"][1] if prop["kind"] == annot.KIND_CATEGORICAL else prop["maximum"]
        if prop["kind"] == annot.KIND_CATEGORICAL and yes not in (prop.get("choices") or []):
            store.update_property(prop["id"], choices=list(prop.get("choices") or []) + [yes])
        wet = ca.parse_months(self.wet_edit.text())
        all_polygons = getattr(self.pt, "all_polygons", None) or {}
        images = self._ordered_images()
        touched, marked = set(), 0
        for g in self._checked_trees():
            series = []
            for p in images:
                key, rec = annot.find_record(all_polygons, g, p)
                if rec is not None:
                    v = store.get_value(g, key, leaf["id"])
                    series.append((p, key, rec, None if v is annot.MISSING or v is None else float(v)))
            idx, why = ca.series_death([s_[3] for s_ in series], [ca.parse_date(s_[0]) for s_ in series],
                                       self.rule_thr.value(), self.rule_rel.value() / 100.0,
                                       self.rule_n.value(), wet or None)
            if idx is None:
                if verbose:
                    self._log("Rule: %s not dead (%s)." % (g, why))
                continue
            since = ca.date_label(ca.parse_date(series[idx][0])) or os.path.basename(series[idx][0])
            n_new = 0
            for p, key, rec, v in series[idx:]:
                # only crowns the rule actually saw (a value); undated, unvalued ones are left alone
                if v is None or store.get_value(g, key, prop["id"]) == yes:
                    continue
                store.set_value(g, key, prop["id"], yes)
                store.write_record(g, key, rec, prop["id"])
                props = dict(rec.get("properties") or {})
                props["death_rule"] = "dead from %s: %s" % (since, why)
                rec["properties"] = props
                fn = getattr(self.pt, "_mark_polygon_dirty", None)
                if fn is not None:
                    try:
                        fn(g, key)
                    except Exception:
                        logging.debug("mark dirty failed", exc_info=True)
                touched.add((g, key))
                n_new += 1
            marked += n_new
            self._log("Rule: %s dead from %s (%s); %d image(s) newly marked." % (g, since, why, n_new))
        self._touched = set(getattr(self, "_touched", set())) | touched
        if refresh:
            self._refresh_after(touched)
        if verbose and not marked:
            self._log("Rule: no crown newly marked dead.")
        return marked

    def closeEvent(self, event):
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(5000)
        super().closeEvent(event)
