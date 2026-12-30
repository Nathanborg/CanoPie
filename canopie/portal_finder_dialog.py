"""
Find data in an ArcGIS Hub / open-data portal (default: the STRI data portal),
or satellite images in the Microsoft Planetary Computer.

Two modes, one window:

* ``rasters`` (from File > Add Remote Images): layers CanoPie can stream, and
  rasters that only download whole. Streamable ones go into the links box;
  for download-only ones the user is asked before anything is downloaded.
  In the Planetary Computer a dataset is searched at a place; the bands of its
  scenes are files of their own, chosen in a list beside the scenes.
* ``vectors`` (from the Polygon Manager): feature layers, shapefiles,
  GeoPackages and GeoJSON, imported as polygons.

Searching runs on a worker thread (the portal answers in a few seconds), so
the window never blocks. The work itself is canopie.remote_portal.
"""

import concurrent.futures
import logging
import os

from PyQt5 import QtCore, QtGui, QtWidgets

from . import remote_portal as rp

_SETTINGS = ("CanoPie", "CanoPie")
PORTAL_SETTING = "data_portal_url"
#: what was looked for last in the Planetary Computer
DATASET_SETTING, PLACE_SETTING, CLOUDS_SETTING = "planetary_dataset", "planetary_place", "planetary_clouds"

PORTALS = {"STRI data portal": rp.DEFAULT_PORTAL,
           "Microsoft Planetary Computer: Sentinel, Landsat, MODIS ...": rp.PLANETARY}
_HOW = {"stream": "Stream", "download": "Download", "vector": "Import shapes"}


class PortalFinderDialog(QtWidgets.QDialog):
    """``exec_()`` then ``selected``: the chosen items (remote_portal.search
    dicts; one for each band of a satellite scene), and ``per_scene``: how many
    files each chosen scene has among them (0: not the same, or no scenes).
    ``place``: the (latitude, longitude) to look at first."""

    def __init__(self, parent=None, mode="rasters", place=None):
        super().__init__(parent)
        self.mode = mode
        self.selected = []
        self.per_scene = 0
        self._org = None
        self._items = []
        self._scenes = None                 # satellite images are looked for, not the items of a Hub site
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="canopie-portal")
        self._future = self._asked = None
        settings = QtCore.QSettings(*_SETTINGS)
        self.setWindowTitle("Find data in a portal" + (" -- layers to import" if mode == "vectors" else ""))
        self.setWindowFlags(self.windowFlags() & ~QtCore.Qt.WindowContextHelpButtonHint)
        self.resize(1100 if mode == "rasters" else 900, 600)

        lay = QtWidgets.QVBoxLayout(self)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Portal"))
        self.portal_box = QtWidgets.QComboBox(editable=True, insertPolicy=QtWidgets.QComboBox.NoInsert)
        self.portal_box.setToolTip("Choose one, or type the address of another ArcGIS Hub / open-data site")
        for name, url in PORTALS.items():
            if mode == "rasters" or url != rp.PLANETARY:
                self.portal_box.addItem(name, url)
        last = settings.value(PORTAL_SETTING, "", type=str)
        self.portal_box.setCurrentIndex(max(0, self.portal_box.findData(last)))
        if last and last not in PORTALS.values():
            self.portal_box.setEditText(last)
        row.addWidget(self.portal_box, 1)
        self.dataset_combo = QtWidgets.QComboBox(maxVisibleItems=20)
        for key, name in rp.PLANETARY_DATASETS.items():
            self.dataset_combo.addItem(name, key)
        self.dataset_combo.setCurrentIndex(max(0, self.dataset_combo.findData(
            settings.value(DATASET_SETTING, "", type=str))))
        row.addWidget(self.dataset_combo, 1)
        lay.addLayout(row)

        row = QtWidgets.QHBoxLayout()
        self.place_edit = QtWidgets.QLineEdit("{:.4f}, {:.4f}".format(*place) if place
                                              else settings.value(PLACE_SETTING, "", type=str))
        self.place_edit.setPlaceholderText("latitude, longitude")
        self.place_edit.setToolTip("Scenes over this place: latitude, longitude in degrees, for example -2.95, -59.95")
        self.dates_edit = QtWidgets.QLineEdit()
        self.dates_edit.setPlaceholderText("any, or 2026-06 to 2026-10")
        self.dates_edit.setToolTip("2026, 2026-08 or 2026-08-15, or two of them: 2026-06 to 2026-10")
        self.clouds_spin = QtWidgets.QSpinBox(maximum=100, suffix=" %", value=settings.value(CLOUDS_SETTING, 30, type=int))
        self.clouds_spin.setToolTip("In the whole scene. Radar images and maps are listed whatever is set here")
        self._of_scenes = [self.dataset_combo]              # (shown for satellite images only)
        for name, w in (("Place", self.place_edit), ("Dates", self.dates_edit), ("Clouds up to", self.clouds_spin)):
            self._of_scenes += [QtWidgets.QLabel(name), w]
            row.addWidget(self._of_scenes[-2])
            row.addWidget(w, 0 if w is self.clouds_spin else 1)
        self.search_edit = QtWidgets.QLineEdit()
        self.search_edit.setPlaceholderText("Search, e.g. BCI 50ha, LiDAR, forest cover, plots ... (empty: everything)")
        row.addWidget(self.search_edit, 1)
        self.kind_combo = QtWidgets.QComboBox()
        if mode == "vectors":
            self.kind_combo.addItem("Vector layers", ("vector",))
        else:
            self.kind_combo.addItem("Rasters CanoPie can stream", ("stream",))
            self.kind_combo.addItem("Rasters that only download", ("download",))
            self.kind_combo.addItem("Vector layers (imported as polygons)", ("vector",))
            self.kind_combo.addItem("Everything", ("stream", "download", "vector"))
        row.addWidget(self.kind_combo)
        self.search_btn = QtWidgets.QPushButton("Search")
        self.search_btn.setDefault(True)                    # Enter searches; in the lists it adds
        self.search_btn.clicked.connect(self.run_search)
        row.addWidget(self.search_btn)
        lay.addLayout(row)

        row = QtWidgets.QHBoxLayout()
        self.table = QtWidgets.QTableWidget(0, 4)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.setSortingEnabled(True)
        self.table.itemDoubleClicked.connect(lambda *_: self._accept())
        pal = self.table.palette()                # the scenes selected are seen while their bands are clicked, too
        for role in (QtGui.QPalette.Highlight, QtGui.QPalette.HighlightedText):
            pal.setBrush(QtGui.QPalette.Inactive, role, pal.brush(QtGui.QPalette.Active, role))
        self.table.setPalette(pal)
        row.addWidget(self.table, 5)
        self.bands_list = QtWidgets.QListWidget()
        self.bands_list.setSelectionMode(QtWidgets.QAbstractItemView.MultiSelection)       # (a click chooses, or not)
        self.bands_list.setToolTip("The files to add of each scene selected: click those you want")
        self._of_scenes.append(self.bands_list)
        row.addWidget(self.bands_list, 3)
        lay.addLayout(row, 1)
        for view in (self.table, self.bands_list):
            for key in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
                QtWidgets.QShortcut(key, view, self._accept, context=QtCore.Qt.WidgetShortcut)

        self.status = QtWidgets.QLabel("")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)

        buttons = QtWidgets.QDialogButtonBox()
        self.add_btn = buttons.addButton("Add selected" if mode == "rasters" else "Import selected",  # noqa
                                         QtWidgets.QDialogButtonBox.AcceptRole)
        buttons.addButton(QtWidgets.QDialogButtonBox.Close)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._poll)
        self._portal_changed()
        self.portal_box.editTextChanged.connect(self._portal_changed)
        for combo in (self.portal_box, self.dataset_combo):
            combo.activated.connect(lambda *_: self.run_search())
        QtCore.QTimer.singleShot(0, self.run_search)

    @property
    def portal(self):
        text = self.portal_box.currentText().strip()
        return PORTALS.get(text, text) or rp.DEFAULT_PORTAL

    def _portal_changed(self, *_):
        """From one kind of portal to the other: its fields, and an empty table with its columns."""
        scenes = self.mode == "rasters" and self.portal.startswith(rp.PLANETARY)
        if scenes == self._scenes:
            return
        self._scenes = scenes
        self._let_go()
        self.status.setText("")
        for w in self._of_scenes:
            w.setVisible(self._scenes)
        for w in (self.search_edit, self.kind_combo):
            w.setVisible(not self._scenes)
        self.table.setHorizontalHeaderLabels(["Date", "Clouds (%)", "Satellite", "Scene"] if self._scenes
                                             else ["Title", "Type", "How", "Owner"])
        self.show_items([])

    # -- searching (off the GUI thread) -------------------------------------

    def _let_go(self):
        """What is being searched is not asked for any longer."""
        if self._future is not None:
            self._future.cancel()
        self._future = None
        self._timer.stop()
        self.search_btn.setEnabled(True)

    def run_search(self):
        portal, scenes = rp.PLANETARY if self._scenes else self.portal, self._scenes
        text = self.search_edit.text().strip()
        kinds = self.kind_combo.currentData()
        org = self._org if self._org and self._org[0] == portal else None
        dataset, place = self.dataset_combo.currentData(), self.place_edit.text().strip()
        dates, clouds = self.dates_edit.text(), self.clouds_spin.value()
        asked = (portal, text, kinds, dataset, place, dates, clouds)
        if self._timer.isActive() and asked == self._asked:
            return                                # (Enter in the portal's field: chosen, and Search pressed)
        self._let_go()
        self._asked = asked
        if scenes and not place:
            self.status.setText("Type a place: latitude, longitude in degrees, for example -2.95, -59.95")
            return
        self.status.setText("Searching {} ...".format(self.dataset_combo.currentText() if scenes else portal))
        self.search_btn.setEnabled(False)

        def job():
            if scenes:
                return (portal, "", ""), rp.search_scenes(dataset, rp.place_of(place), dates, clouds)
            o = org or (portal,) + rp.org_for_site(portal)
            return o, rp.search(o[1], text=text, kinds=kinds, num=1000)

        self._future = self._pool.submit(job)
        self._timer.start()

    def _poll(self):
        if self._future is None or not self._future.done():
            return
        self._timer.stop()
        self.search_btn.setEnabled(True)
        try:
            self._org, items = self._future.result()
        except Exception as e:
            self.status.setText("Search failed: {}".format(e))
            return
        settings = QtCore.QSettings(*_SETTINGS)
        settings.setValue(PORTAL_SETTING, self._org[0])
        if self._scenes:
            items, more = items
            for key, value in zip((DATASET_SETTING, PLACE_SETTING, CLOUDS_SETTING), (self._asked[3], self._asked[4],
                                                                                     self._asked[6])):
                settings.setValue(key, value)
            self.show_items(items)
            self.status.setText("Nothing there. Try other dates, or let more clouds through." if not items else
                                ("The newest {} scenes; type dates for older ones. " if more else "{} scene(s). ").format(
                                    len(items)) + "Select one or more (Ctrl/Shift for several), and their bands at the right.")
            return
        self.show_items(items)
        self.status.setText("{} item(s) in {}. Select one or more{}.".format(
            len(items), self._org[2],
            " (Ctrl/Shift for several)" if items else ""))

    def show_items(self, items):
        self._items = list(items)
        self.table.clearSelection()               # (the rows chosen before are others now)
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(self._items))
        for r, it in enumerate(self._items):
            if self._scenes:
                cells = [it["date"], "" if it["clouds"] is None else round(float(it["clouds"]), 1), it["satellite"], it["id"]]
            else:
                cells = [it["title"], it["type"], _HOW.get(it["kind"], it["kind"]), it["owner"]]
            for c, value in enumerate(cells):
                cell = QtWidgets.QTableWidgetItem()
                cell.setData(QtCore.Qt.DisplayRole, value)      # (a number is sorted as one)
                cell.setData(QtCore.Qt.UserRole, r)
                cell.setToolTip(it["id"] if self._scenes else it.get("snippet") or "")
                self.table.setItem(r, c, cell)
        self.table.setSortingEnabled(True)
        self.table.resizeColumnsToContents()
        for c in range(4):
            self.table.horizontalHeader().setSectionResizeMode(c, QtWidgets.QHeaderView.Stretch if c == 3 * self._scenes
                                                               else QtWidgets.QHeaderView.Interactive)
        if self._scenes:
            self._show_bands()

    def _show_bands(self):
        """The bands of the scenes listed; those that were chosen stay so."""
        chosen, names = self._bands(), {}
        for it in self._items:
            for band, (name, _link) in it["files"].items():
                names.setdefault(band, name)
        self.bands_list.clear()
        for band, name in names.items():
            line = QtWidgets.QListWidgetItem(name, self.bands_list)
            line.setData(QtCore.Qt.UserRole, band)
            line.setToolTip(name)
            line.setSelected(band in chosen or len(names) == 1)

    def _bands(self):
        lines = map(self.bands_list.item, range(self.bands_list.count()))
        return [x.data(QtCore.Qt.UserRole) for x in lines if x.isSelected()]

    def _accept(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        idx = [self.table.item(r, 0).data(QtCore.Qt.UserRole) for r in rows]
        self.selected = [self._items[i] for i in idx if i is not None]
        if self._scenes:
            files = [[it["files"][b][1] for b in self._bands() if b in it["files"]] for it in self.selected]
            self.per_scene = len(files[0]) if len({len(x) for x in files}) == 1 else 0
            self.selected = [{"kind": "stream", "type": "Scene", "url": link} for x in files for link in x]
        if not self.selected:
            self.status.setText("Select at least one scene, and at least one band at the right." if self._scenes
                                else "Select at least one item.")
            return
        self.accept()

    def done(self, r):
        self._timer.stop()
        self._pool.shutdown(wait=False, cancel_futures=True)
        super().done(r)


def run_with_progress(parent, title, fn):
    """Run ``fn(progress, cancelled)`` on a worker thread behind a progress
    dialog; returns its result (raises its exception). ``progress(done, total)``
    may be called from the worker."""
    import time
    dlg = QtWidgets.QProgressDialog(title, "Cancel", 0, 0, parent)
    dlg.setWindowModality(QtCore.Qt.WindowModal)
    dlg.setMinimumDuration(200)
    state = {"done": 0, "total": None}

    def progress(done, total):
        state["done"], state["total"] = done, total

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    fut = pool.submit(fn, progress, dlg.wasCanceled)
    try:
        while not fut.done():
            QtWidgets.QApplication.processEvents()
            d, t = state["done"], state["total"]
            if t:
                dlg.setMaximum(100)
                dlg.setValue(int(100 * d / max(1, t)))
                dlg.setLabelText("{}  {:.1f} of {:.1f} MB".format(title, d / 1e6, t / 1e6))
            elif d:
                dlg.setLabelText("{}  {:,}".format(title, d))
            time.sleep(0.05)
        return fut.result()
    finally:
        dlg.close()
        pool.shutdown(wait=False)


def fetch_download_items(parent, items, folder):
    """Ask, then download download-only raster items into ``folder``.
    Returns the raster files to open."""
    out = []
    for it in items:
        size = rp.download_size(it)
        what = "{:.1f} MB".format(size / 1e6) if size else "unknown size"
        ans = QtWidgets.QMessageBox.question(
            parent, "Download only",
            "'{}' cannot be streamed: it is only available as a download ({}).\n\n"
            "Download it into\n{}\nand open it locally?".format(it["title"], what, folder))
        if ans != QtWidgets.QMessageBox.Yes:
            continue
        try:
            files = run_with_progress(parent, "Downloading {}".format(it["title"]),
                                      lambda p, c, it=it: rp.download(it, folder, p, c))
        except Exception as e:
            QtWidgets.QMessageBox.warning(parent, "Download failed", "{}: {}".format(it["title"], e))
            continue
        rasters = [f for f in files if f.lower().endswith((".tif", ".tiff", ".jpg", ".png", ".img"))]
        if not rasters:
            QtWidgets.QMessageBox.information(
                parent, "Downloaded", "{} downloaded to {}, but it holds no raster CanoPie opens "
                "(.tif / .jpg / .png).".format(it["title"], folder))
        out += rasters
    return out


def vectors_to_shapefiles(parent, items, folder):
    """Convert chosen vector items to shapefiles under ``folder`` (with a
    progress dialog). Returns the .shp paths; failures are reported."""
    import re
    shps, failed = [], []
    for it in items:
        sub = os.path.join(folder, re.sub(r"[^\w-]+", "_", it["title"]).strip("_") or it["id"])
        try:
            shps += run_with_progress(parent, "Fetching {}".format(it["title"]),
                                      lambda p, c, it=it, sub=sub: rp.vector_to_shapefiles(it, sub, p, c))
        except Exception as e:
            logging.warning("[portal] %s: %s", it["title"], e)
            failed.append("{}: {}".format(it["title"], e))
    if failed:
        QtWidgets.QMessageBox.warning(parent, "Some layers were not imported", "\n".join(failed[:10]))
    return shps
