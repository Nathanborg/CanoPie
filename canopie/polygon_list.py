"""The polygons of a project in a list that works like the Polygon Manager's: in the ML Manager, Annotate crowns and Find
canopy, so that a list of polygons is the same thing wherever it is.

One row a polygon (a group), in natural order (tree2 before tree10):
  * a click, or Up / Down, selects it in the viewers and goes to it at the zoom they have; it drops the other rows, Ctrl
    and Shift (or the mouse drawn over them) take several, and the viewers select the same; Ctrl+A takes all rows (here
    only: 3,000 polygons selected on an image make it slow to move);
  * a double-click zooms onto it, on the root it is on;
  * a right-click opens the Polygon Manager's menu for the rows selected (PolygonManager.open_group_menu);
  * what is clicked, or taken in a box, in a viewer is selected here (ProjectTab._select_in_lists -> highlight);
  * the polygons in view are marked, or are the only ones listed: the two settings of the Polygon Manager;
  * what a Filter & Color of the Polygon Manager left out is not listed (the window that fills the list sees to it).
What the window works on is ``selected()``: the rows selected AND listed. One the search or "Only in view" hides is not.
"""
import logging
import weakref

from PyQt5 import QtCore, QtWidgets

from . import polygon_manager as PM

NAME = QtCore.Qt.UserRole
_LISTS = weakref.WeakSet()          # every list open, for the setting they share


def list_only_in_view(on):
    """"Only in view" was ticked or unticked in one list, the Polygon Manager or the Configuration menu: in all."""
    for lst in list(_LISTS):
        try:
            lst.set_only_in_view(on)
        except RuntimeError:                    # its window was deleted
            _LISTS.discard(lst)


class PolygonList(QtWidgets.QWidget):
    selection_changed = QtCore.pyqtSignal()     # selected() may be another

    def __init__(self, project_tab, parent=None, what="polygons", on_pick=None, on_open=None):
        """``what``: what the rows are called in the count. ``on_pick(name, rows)`` / ``on_open(name)``: a click and a
        double-click, where a window has its own way to go to a polygon (default: the Polygon Manager's). ``rows``: see
        polygon_manager.rows_picked."""
        super().__init__(parent)
        self.pt, self.what = project_tab, what
        self._on_pick, self._on_open = on_pick, on_open
        self.always = set()                     # names "Only in view" does not hide: those the window was opened for
        self._rows, self._left_out = [], 0
        self._was = ([], None)                  # (selected(), current()) when last told
        self._in_view, self._in_view_known, self._in_view_key, self._in_view_cache = set(), False, None, {}
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        top = QtWidgets.QHBoxLayout()
        self.search = QtWidgets.QLineEdit()
        self.search.setPlaceholderText("Search")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(lambda _t: self._show_rows())
        self.cb_in_view = QtWidgets.QCheckBox("Only in view")
        self.cb_in_view.setToolTip("List only the polygons on screen in the viewers; the list follows as you pan and zoom.\n"
                                   "The same choice in every list of polygons (also under Configuration).")
        self.cb_in_view.setChecked(PM.list_in_view_only_setting())
        self.cb_in_view.toggled.connect(self._in_view_toggled)
        top.addWidget(self.search, 1)
        top.addWidget(self.cb_in_view)
        lay.addLayout(top)
        self.list_widget = lw = QtWidgets.QListWidget()
        lw.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        lw.setUniformItemSizes(True)
        lw.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        lw.customContextMenuRequested.connect(self._menu)
        lw.itemClicked.connect(self._pick)
        lw.itemDoubleClicked.connect(self._open)
        lw.itemSelectionChanged.connect(self._selection_changed)
        self._row_keys = PM.follow_keyboard_rows(lw, self._pick, drags=True)
        lay.addWidget(lw, 1)
        self.count = QtWidgets.QLabel()
        self.count.setStyleSheet("color:#666; font-size:11px;")
        lay.addWidget(self.count)
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(300)
        self._timer.timeout.connect(self._watch_views)
        _LISTS.add(self)
        self._tell_count()

    # ---------------- the rows ----------------
    def set_rows(self, rows, select=None, current=None, left_out=0):
        """List these polygons: names, or (name, text, tooltip). The rows selected stay so, or are ``select`` (names).
        ``current``: the row the keyboard goes on from. ``left_out``: how many a filter keeps out of the list."""
        rows = [(r, str(r), "") if not isinstance(r, tuple) else r for r in rows]
        rows.sort(key=lambda r: PM.PolygonManager.natural_sort_key(str(r[0])))
        self._left_out = left_out
        if rows == self._rows:
            if select is not None:
                self.select(select, current)
            self._tell_count()
            return
        lw = self.list_widget
        keep = set(self._names_selected() if select is None else select)
        if current is None:
            current = self.current()
        blocker = QtCore.QSignalBlocker(lw)
        lw.setUpdatesEnabled(False)
        try:
            lw.clear()
            at = None
            for name, text, tip in rows:
                it = QtWidgets.QListWidgetItem(text or "Unnamed")
                it.setData(NAME, name)
                if tip:
                    it.setToolTip(tip)
                lw.addItem(it)
                if name == current:
                    at = it
            self._rows = rows
            PM.select_rows(lw, keep, at)
        finally:
            lw.setUpdatesEnabled(True)
            del blocker
        self._show_rows(force=True)
        if at is not None and not at.isHidden():
            lw.scrollToItem(at)

    def names(self):
        """Every polygon of the list, those hidden too."""
        return [r[0] for r in self._rows]

    def item(self, name):
        lw = self.list_widget
        return next((lw.item(i) for i in range(lw.count()) if lw.item(i).data(NAME) == name), None)

    def current(self):
        it = self.list_widget.currentItem()
        return it.data(NAME) if it is not None else None

    # ---------------- the rows selected ----------------
    def _names_selected(self):
        return [it.data(NAME) for it in self.list_widget.selectedItems()]

    def selected(self):
        """The polygons to work on: the rows selected and listed, in the order of the list."""
        lw = self.list_widget
        return [lw.item(i).data(NAME) for i in range(lw.count()) if lw.item(i).isSelected() and not lw.isRowHidden(i)]

    def select(self, names, current=None):
        """Select exactly these polygons, without going to them in the viewers. How many of them the list holds."""
        lw, names = self.list_widget, set(names)
        n = len(names.intersection(self.names()))
        at = self.item(current) if current is not None else None
        blocker = QtCore.QSignalBlocker(lw)
        try:
            PM.select_rows(lw, names, at)
        finally:
            del blocker
        lw.viewport().update()
        self._show_rows()
        return n

    def highlight(self, names, additive=False, on=True, chosen=None):
        """Polygons were clicked, or taken in a box, in a viewer: see polygon_manager.highlight_rows. The viewers stay where
        they are. The (first) row, or None when they are not in the list or the search hides them."""
        it = PM.highlight_rows(self.list_widget, names, additive, on, chosen, self._found)
        if it is not None:
            self._selection_changed()
        return it

    def _selection_changed(self):
        self._tell_count()
        now = (self.selected(), self.current())
        if now != self._was:
            self._was = now
            self.selection_changed.emit()

    # ---------------- the mouse and the keys ----------------
    def _manager(self):
        return getattr(self.pt, "polygon_manager", None)

    def _pick(self, item):
        if item is None:
            return
        rows = PM.rows_picked(self.list_widget)
        try:
            if self._on_pick is not None:
                self._on_pick(item.data(NAME), rows)
            elif hasattr(self._manager(), "_select_group_in_viewers"):
                self._manager()._select_group_in_viewers(item.data(NAME), rows=rows)
        except Exception:
            logging.warning("[polygon list] could not go to %s", item.data(NAME), exc_info=True)

    def _open(self, item):
        try:
            if self._on_open is not None:
                self._on_open(item.data(NAME))
            elif hasattr(self._manager(), "go_to_group"):
                self._manager().go_to_group(item.data(NAME))
        except Exception:
            logging.warning("[polygon list] could not zoom onto %s", item.data(NAME), exc_info=True)

    def _menu(self, pos):
        item = self.list_widget.itemAt(pos)
        if item is not None and hasattr(self._manager(), "open_group_menu"):
            self._manager().open_group_menu(item.data(NAME), self.selected(),
                                            self.list_widget.viewport().mapToGlobal(pos), self)

    # ---------------- which rows are listed ----------------
    def _found(self, item):
        t = self.search.text().strip().lower()
        return not t or t in item.text().lower()

    def _show_rows(self, force=False):
        """Hide the rows the search does not find and, with "Only in view", those off screen (once the viewers were looked
        at); mark those in view."""
        lw = self.list_widget
        only = self.cb_in_view.isChecked() and self._in_view_known
        blocker = QtCore.QSignalBlocker(lw)
        try:
            PM.mark_rows_in_view(lw, self._in_view, PM.mark_in_view_setting(), only, force, self._found, self.always)
        finally:
            del blocker
        self._selection_changed()

    def _tell_count(self):
        lw = self.list_widget
        n = lw.count()
        shown = sum(1 for i in range(n) if not lw.isRowHidden(i))
        text = f"{shown:,} of {n:,} {self.what}" if shown != n else f"{n:,} {self.what}"
        text += f", {len(self.selected()):,} selected"
        if self._left_out:
            text += f"   ({self._left_out:,} left out by the Polygon Manager's filter)"
        self.count.setText(text)

    # ---------------- the polygons in view ----------------
    def set_only_in_view(self, on):
        if self.cb_in_view.isChecked() != bool(on):
            blocker = QtCore.QSignalBlocker(self.cb_in_view)
            self.cb_in_view.setChecked(bool(on))
            del blocker
            self._watch(restart=True)

    def _in_view_toggled(self, on):
        PM.set_list_in_view_only_setting(on)
        list_only_in_view(on)                               # the other lists
        if hasattr(self._manager(), "set_list_in_view_only"):
            self._manager().set_list_in_view_only(on)
        self._watch(restart=True)

    def _watch(self, restart=False):
        """Look at the viewers while the list is shown and one of the two settings is on."""
        if restart:
            self._in_view_key = None
        if self.isVisible() and (self.cb_in_view.isChecked() or PM.mark_in_view_setting()):
            self._timer.start()
            self._watch_views()
        else:
            self._timer.stop()
        self._show_rows()

    def _watch_views(self):
        """The timer: a viewer moved, zoomed, came to another image or drew its polygons again."""
        key = PM.views_key(self.pt)
        if key == self._in_view_key:
            return
        self._in_view_key = key
        try:
            self._in_view = PM.polygons_in_view(self.pt, self._in_view_cache)
        except Exception:
            logging.debug("[polygon list] polygons in view not found", exc_info=True)
            return
        self._in_view_known = bool(key)
        self._show_rows()

    def showEvent(self, ev):
        super().showEvent(ev)
        self.set_only_in_view(PM.list_in_view_only_setting())
        self._watch(restart=True)

    def hideEvent(self, ev):
        self._timer.stop()
        super().hideEvent(ev)
