"""A project in a window of its own, maximized, with a tab for each image of the root.

F11, or ❐ beside the name of an image, opens it. The same, or closing it, brings the project back. The project's page (its
ProjectTab) moves there as it is, with its toolbar, its keys and its viewers: nothing is copied, and nothing is read again. In
the main window a StandIn takes its place, and Projects gives out the project for it, so the menus, undo, the shared zoom and
all that goes over the projects find it as before.

The images lie on top of each other, each as large as the window (StackAll): what fits, aligns and shares the views of a root
works on them as in the grid. Qt does not paint what is covered. The covered ones are disabled: no key reaches them, and they
read no sharp detail until they come to the front (ImageViewer._trigger_highres_update)."""
import contextlib
import os

from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt

from .image_viewer import ImageViewer, _ZoomBar, attach_zoom_bar

#: images side by side in the grid of a root
COLUMNS = 5


# ════════════════════════════════════════════════════════════════════════
# The main window's side
# ════════════════════════════════════════════════════════════════════════
class StandIn(QtWidgets.QWidget):
    """What the main window shows of a project that is in its own."""

    def __init__(self, project):
        super().__init__()
        self.project = project
        back = QtWidgets.QPushButton("Bring it back")
        back.setShortcut("F11")
        back.setToolTip("F11")
        back.clicked.connect(project._own_window.close)
        column = QtWidgets.QVBoxLayout(self)
        column.addStretch()
        column.addWidget(QtWidgets.QLabel("This project is in its own window."), 0, Qt.AlignCenter)
        column.addWidget(back, 0, Qt.AlignCenter)
        column.addStretch()


class Projects(QtWidgets.QTabWidget):
    """The projects of the main window. In the place of a StandIn it gives out the project."""

    def widget(self, i):
        page = super().widget(i)
        return page.project if isinstance(page, StandIn) else page

    def currentWidget(self):
        return self.widget(self.currentIndex())

    def indexOf(self, page):
        i = super().indexOf(page)
        return i if i >= 0 else next((k for k in range(self.count()) if self.widget(k) is page), -1)

    def setCurrentWidget(self, page):
        self.setCurrentIndex(self.indexOf(page))

    def put(self, i, page):
        """This page in the place of page i, and in front. The one that was there."""
        old = super().widget(i)
        self.insertTab(i, page, self.tabText(i))
        self.setCurrentIndex(i)
        self.removeTab(i + 1)
        return old


# ════════════════════════════════════════════════════════════════════════
# The project's own window
# ════════════════════════════════════════════════════════════════════════
class Pages(QtWidgets.QTabWidget):
    """The images of the root, a tab each."""

    def __init__(self, project):
        super().__init__()
        self.project = project
        self.wanted = 0                 # the tab that was chosen; a root with fewer images shows its last one
        self.scale = 1.0                # (ImageViewer.fix_scale)
        self.setDocumentMode(True)
        self.setElideMode(Qt.ElideMiddle)
        self.tabBar().setExpanding(False)
        self.tabBar().setFocusPolicy(Qt.NoFocus)         # (← and → go to the root before and after)
        self.findChild(QtWidgets.QStackedWidget).layout().setStackingMode(QtWidgets.QStackedLayout.StackAll)
        self.currentChanged.connect(self._chosen)

    def front(self):
        """The viewer in front, or None."""
        page = self.currentWidget()
        return page.findChild(ImageViewer) if page is not None else None

    def _only_the_front_works(self):
        for i in range(self.count()):
            self.widget(i).setEnabled(i == self.currentIndex())

    def _focus(self):
        if self.front() is not None:
            self.front().setFocus()

    def _chosen(self, i):
        self.wanted = i
        self._only_the_front_works()
        self._focus()

    def step(self, by):
        """W and S: the image before and after, in a circle."""
        if self.count():
            self.setCurrentIndex((self.currentIndex() + by) % self.count())

    def fill(self, records):
        """These images (ProjectTab.viewer_widgets), with the same tab in front as before."""
        at = self.window().focusWidget()
        focus = at is None or self.isAncestorOf(at)      # (not while a root number is typed)
        new = [r["container"] for r in records]
        self.blockSignals(True)
        while self.count():
            page = self.widget(0)
            self.removeTab(0)
            if page not in new:
                page.deleteLater()
        for i, r in enumerate(records):
            path = getattr(r["image_data"], "filepath", None) or ""
            r["viewer"].fix_scale = self.scale
            r["container"].setAutoFillBackground(True)   # (opaque: what lies under it is not painted)
            self.addTab(r["container"], os.path.basename(path))
            self.setTabToolTip(i, path)
            r["container"].show()
        self.setCurrentIndex(min(self.wanted, self.count() - 1))
        self.blockSignals(False)
        self._only_the_front_works()
        if focus:
            self._focus()

    def resizeEvent(self, event):
        with _same_view(self.project, self.front()):
            super().resizeEvent(event)


class OwnWindow(QtWidgets.QMainWindow):
    """(Kept, hidden, while the project is in the main window: Windows would destroy with it the project's windows it owned.)"""

    def __init__(self, project):
        super().__init__()
        from .remote_images_dialog import install_stream_progress
        self.project = project
        main = project.tab_widget.window()
        self.setWindowIcon(main.windowIcon())
        install_stream_progress(self.statusBar())
        self.pages = Pages(project)
        project.layout.insertWidget(1, self.pages)       # (in the place of the grid, which is empty then)
        for key, do in (("Ctrl+Z", project.undo), ("Ctrl+Y", project.redo),
                        ("W", lambda: self.pages.step(-1)), ("S", lambda: self.pages.step(1))):
            QtWidgets.QShortcut(QtGui.QKeySequence(key), self, do)
        project.windowTitleChanged.connect(self._name)
        self._name()
        room = main.screen().availableGeometry()         # (its size when it is not maximized)
        self.setGeometry(room.adjusted(room.width() // 10, room.height() // 10, -room.width() // 10, -room.height() // 10))

    def _name(self):
        self.setWindowTitle(f"{self.project.project_name} - CanoPie")

    def closeEvent(self, event):
        bring_back(self.project)
        main = self.project.tab_widget.window()
        main.setWindowState(main.windowState() & ~Qt.WindowMinimized)
        main.raise_()
        main.activateWindow()


def is_out(project):
    own = getattr(project, "_own_window", None)
    return own is not None and own.centralWidget() is project


def place(project):
    """The images on screen (viewer_widgets), in the grid or in the tabs of the project's own window."""
    for n, r in enumerate(project.viewer_widgets):
        r["band_index"] = n + 1
        if not is_out(project):
            project.image_grid_layout.addWidget(r["container"], n // COLUMNS, n % COLUMNS)
    if is_out(project):
        project._own_window.pages.fill(project.viewer_widgets)


def clear(project):
    """No image on screen: its tabs go, as the grid's images do (ProjectTab.clear_image_grid)."""
    if is_out(project):
        project._own_window.pages.fill([])


def take_out(project, viewer=None):
    """Into its own window, with the image of this viewer in front."""
    projects, shown = project.tab_widget, project._tab_viewers()
    own = getattr(project, "_own_window", None)
    if own is None:
        own = project._own_window = OwnWindow(project)
    if viewer in shown:
        own.pages.wanted = shown.index(viewer)
    with _same_view(project, viewer):
        projects.put(projects.indexOf(project), StandIn(project))
        own.setCentralWidget(project)
        project.project_label.hide()
        own.pages.show()
        place(project)
        project.show()
        own.showMaximized()
    _hand_over(project, own)
    own.activateWindow()
    own.pages._focus()


def bring_back(project):
    """Into the main window again, when it is in its own."""
    if not is_out(project):
        return
    own, projects = project._own_window, project.tab_widget
    with _same_view(project, own.pages.front()):
        own.takeCentralWidget()
        own.pages.hide()
        project.project_label.show()
        place(project)
        for r in project.viewer_widgets:
            r["container"].setAutoFillBackground(False)
            r["container"].setEnabled(True)
            r["container"].show()
        projects.put(projects.indexOf(project), project).deleteLater()
    _hand_over(project, projects.window())
    own.hide()


def to_front(*viewers):
    """When their project is in its own window and none of these viewers is in front: the first of them comes to the front.
    Something begins there, or is to be seen."""
    if viewers and isinstance(viewers[0].window(), OwnWindow) and not any(v.isEnabled() for v in viewers):
        viewers[0].window().pages.setCurrentWidget(viewers[0].parentWidget())


def toggle(project, viewer=None):
    """❐ and F11 (that one brings the image under the mouse to the front)."""
    if is_out(project):
        project._own_window.close()
    else:
        take_out(project, viewer or next((v for v in project._tab_viewers() if v.underMouse()), None))


def _hand_over(project, window):
    """The project's open windows (its Polygon Manager...) stay above the window it is in now. (Whose they are, Windows asks when
    they are shown.)"""
    for w in QtWidgets.QApplication.topLevelWidgets():
        above = w.parentWidget()
        while above is not None and above is not project:
            above = above.parentWidget()
        if above is project and w.windowHandle() is not None:
            w.windowHandle().setTransientParent(window.windowHandle())
            if w.isVisible():
                w.hide()
                w.show()


# ════════════════════════════════════════════════════════════════════════
# The pictures follow the size of the window
# ════════════════════════════════════════════════════════════════════════
def _fit(viewer, bars):
    """The zoom at which its picture is shown whole, beside scroll bars of this size (without a picture: any)."""
    zoom, room = viewer.current_zoom_factor(), viewer.maximumViewportSize() - bars
    r = viewer.transform().mapRect(viewer._get_image_rect() or QtCore.QRectF(0, 0, 4, 3))
    return zoom * min(max(1, room.width() - 4) / r.width(), max(1, room.height() - 4) / r.height())


@contextlib.contextmanager
def _same_view(project, front):
    """The viewers get another size inside: each shows the same part of its picture as before, larger or smaller. With "Fix" on
    they all follow the one in front, so that they keep one zoom."""
    viewers, pages = project._tab_viewers(), project._own_window.pages
    for v in viewers:
        attach_zoom_bar(v)                               # (a new viewer gets it a moment later)
    bars = {v: v.maximumViewportSize() - v.viewport().size() for v in viewers}
    was = [(v, _fit(v, bars[v]), v.current_zoom_factor(), _ZoomBar._get_view_center_ratio(v)) for v in viewers]
    scale, fixed, aligned = pages.scale, _ZoomBar._fixed_zoom, getattr(project, "_view_align_anchor", None)
    turned = aligned["L"] if aligned else None
    yield
    if not was:
        return
    times = {v: _fit(v, bars[v]) / fit for v, fit, _zoom, _centre in was}
    lead = times[front if front in times else viewers[0]]
    pages.scale = scale * lead if is_out(project) else 1.0
    if fixed is not None:                                # (that of the grid)
        _ZoomBar._fixed_zoom = fixed * scale * lead / pages.scale
    if aligned:                                          # (screen pixels per pixel of the reference)
        aligned["L"] = turned * lead
    _ZoomBar._syncing = True
    try:
        for v, _fit_was, zoom, (x, y) in was:
            v.fix_scale = pages.scale
            r = v._get_image_rect()
            if not r.isEmpty():
                v.set_zoom_factor(zoom * (lead if _ZoomBar._zoom_sync_enabled else times[v]), QtWidgets.QGraphicsView.AnchorViewCenter)
                v.centerOn(r.left() + x * r.width(), r.top() + y * r.height())
    finally:
        _ZoomBar._syncing = False


# ════════════════════════════════════════════════════════════════════════
# Its button and its keys
# ════════════════════════════════════════════════════════════════════════
def button(project, viewer):
    """The ❐ beside the name of an image."""
    b = QtWidgets.QToolButton()
    b.setText("❐")
    b.setAutoRaise(True)
    b.setFixedSize(20, 20)
    b.setFocusPolicy(Qt.NoFocus)
    b.setToolTip("Own window for this project, a tab per image; press again to bring it back (F11)")
    b.clicked.connect(lambda: toggle(project, viewer))
    return b


class _OneAnswers(QtCore.QObject):
    """Z and R work in every window of CanoPie (ApplicationShortcut). With two projects on screen both have them, and Qt then asks
    neither: here the one of the window in use answers."""

    def eventFilter(self, action, event):
        if event.type() != QtCore.QEvent.Shortcut or not event.isAmbiguous():
            return False
        project = self.parent()
        w = QtWidgets.QApplication.activeWindow()
        while w is not None and not isinstance(w, (OwnWindow, type(project))):
            w = w.parentWidget()                         # (a dialog of a project)
        project = w.project if isinstance(w, OwnWindow) else w or project.tab_widget.currentWidget()
        for a in (project.zoomAllAct, project.rectZoomAct):
            if a.shortcut() == action.shortcut():
                a.trigger()
        return True


def keys(project):
    """F11, and Z and R for one project of two."""
    act = QtWidgets.QAction("Own window", project)
    act.setShortcut("F11")
    act.triggered.connect(lambda: toggle(project))
    project.addAction(act)
    one = _OneAnswers(project)
    project.zoomAllAct.installEventFilter(one)
    project.rectZoomAct.installEventFilter(one)
