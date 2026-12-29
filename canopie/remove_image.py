"""Take an image out of CanoPie: its window goes, and its place in the project. The file stays on the disk.

`remove` is what the × over a window and its right-click menu do (ProjectTab.remove_viewer). It is one step of the tab's
undo stack: Ctrl+Z puts the image back where it was, with its polygons when they went with it.

The other windows stay as they are, with their zoom and their layers; nothing is read again. With the last image of a root
the root goes too, and the roots after it get other numbers, which their polygons carry (`renumber`). Of two folders, a root
goes with its partner, and only when neither has an image left: the pairs are counted (root_offset), one root alone taken out
would give all that follow it another partner.

The layers of the image (viewer_layers.json) are kept for when it comes back. Where it is itself a layer over other images it
stays one."""
import logging
import os

from PyQt5 import QtCore, QtWidgets

from . import polygon_lod

#: images side by side in the window of a root (as ProjectTab.display_image_group has them)
COLUMNS = 5


def _key(path):
    return os.path.normcase(os.path.normpath(path or ""))


def _at(paths, path):
    """Which of these it is, or None. (They can be spelled C:/a.tif here and C:\\a.tif there.)"""
    return next((k for k, p in enumerate(paths or ()) if _key(p) == _key(path)), None)


# ════════════════════════════════════════════════════════════════════════
# The lists of a project
# ════════════════════════════════════════════════════════════════════════
class _Place:
    """Where an image was: image `at` of the first folder's root number `i` (from 0), or of the root of the second folder
    shown with it. `names`: both roots. `gone`: they went with it. `twice`: the project has the image a second time."""
    __slots__ = ("i", "second", "at", "names", "gone", "offset", "twice")


def _groups(tab):
    return tab.multispectral_image_data_groups, tab.thermal_rgb_image_data_groups


def _partner(tab, i):
    """The root of the second folder shown with root i, or None."""
    j = i + tab.root_offset
    return tab.thermal_rgb_root_names[j] if tab.mode == "dual_folder" and 0 <= j < len(tab.thermal_rgb_root_names) else None


def _without(names, i):
    return names[:i] + names[i + 1:]


def _find(tab, path, i):
    """Its _Place, or None when no window can show it. In root i first: one folder opened twice has it in two roots."""
    names, root = tab.multispectral_root_names, tab.get_root_by_filepath(path)
    roots = [i] if 0 <= i < len(names) else []
    if root in names:
        roots.append(names.index(root))
    if root in tab.thermal_rgb_root_names:
        roots.append(tab.thermal_rgb_root_names.index(root) - tab.root_offset)
    p = _Place()
    for p.i in roots:
        if 0 <= p.i < len(names):
            p.names, p.offset = (names[p.i], _partner(tab, p.i)), tab.root_offset
            for p.second, groups in enumerate(_groups(tab)):
                p.at = _at(groups.get(p.names[p.second]), path)
                if p.at is not None:
                    return p
    return None


def _take_out(tab, path, i):
    """Its _Place, now empty, or None: it is no image of the project."""
    p = _find(tab, path, i)
    if p is None:
        return None
    first, second = _groups(tab)
    groups, root = (first, second)[p.second], p.names[p.second]
    groups[root] = _without(list(groups[root]), p.at)
    p.gone = not first.get(p.names[0]) and not (p.names[1] is not None and second.get(p.names[1]))
    if p.gone:
        first.pop(p.names[0], None)
        tab.multispectral_root_names = _without(tab.multispectral_root_names, p.i)
        if p.names[1] is not None:
            second.pop(p.names[1], None)
            tab.thermal_rgb_root_names = _without(tab.thermal_rgb_root_names, p.i + tab.root_offset)
        elif tab.mode == "dual_folder" and p.i + tab.root_offset < 0:
            tab.root_offset += 1                     # (before the first pair: that one moves up)
    changed(tab, None if p.gone else ())
    p.twice = tab.get_root_by_filepath(path) is not None
    return p


def _put_back(tab, path, p):
    """False when the project is not the one it was in any more."""
    first, second = _groups(tab)
    if tab.get_root_by_filepath(path) is not None and not p.twice:       # (it was added again)
        return False
    if p.gone:
        if any(n is not None and n in g for n, g in zip(p.names, (first, second))):
            return False
        names = list(tab.multispectral_root_names)
        p.i = min(p.i, len(names))
        tab.multispectral_root_names = names[:p.i] + [p.names[0]] + names[p.i:]
        first[p.names[0]] = []
        tab.root_offset = p.offset
        if p.names[1] is not None:
            names, j = list(tab.thermal_rgb_root_names), max(0, p.i + p.offset)
            tab.thermal_rgb_root_names = names[:j] + [p.names[1]] + names[j:]
            second[p.names[1]] = []
    root, groups = p.names[p.second], (first, second)[p.second]
    if root not in groups or p.names[0] not in tab.multispectral_root_names:
        return False
    images = list(groups[root])
    groups[root] = images[:p.at] + [path] + images[p.at:]
    p.i = tab.multispectral_root_names.index(p.names[0])
    changed(tab, None if p.gone else [path])
    return True


def changed(tab, images=()):
    """What is derived from the lists follows them, also the list a project opens with. `images`: those that are new in it;
    None: whole roots came or went. (The caches of ProjectTab only notice another NUMBER of roots.)"""
    tab.root_names = list(tab.multispectral_root_names)
    tab._filepath_to_root_cache = tab._filepath_to_root_cache_key = None
    tab._ms_root_name_to_index = tab._th_root_name_to_index = None
    tab.map_matching_roots()                         # (root_mapping.json too: what was taken out stays out)
    _from_elsewhere(tab)
    if images is None:
        renumber(tab)
        tab._refresh_root_offset_ui()
    elif images:
        renumber(tab, images)


def _from_elsewhere(tab):
    """An image from another folder than the first of its root goes into root_mapping.json with its whole path. (Until the
    folder of each image is written there, "dirs": then this finds nothing to do.)"""
    found = False
    for i, root in enumerate(tab.multispectral_root_names):
        paths = tab.multispectral_image_data_groups.get(root) or ()
        if len({os.path.dirname(p) for p in paths}) > 1:
            part = tab.root_mapping_dict[str(i + 1)]["folder1"]
            files = [f if "dirs" in part or _key(os.path.join(part["dir"], f)) == _key(p) else p
                     for f, p in zip(part["files"], paths)]
            found = found or files != part["files"]
            part["files"] = files
    if found:
        tab.save_root_mapping_json()


def renumber(tab, images=None):
    """Give each polygon (of these images) the number the root of its image has now, in memory: ProjectTab.load_polygons
    does not draw one with another number, and its file can still have the number from before a root went."""
    polygons = tab.all_polygons or {}
    if images is not None:
        some = {}
        for group, fp in (at for path in images for at in tab._poly_index_lookup(path)):
            some.setdefault(group, {})[fp] = polygons[group][fp]
        polygons = some
    by_image = getattr(tab, "_number_polygons_by_image", None)
    if by_image is not None:                         # (ProjectTab has one since "A project opens with exactly ...")
        by_image(polygons)
        return
    numbers = {}
    for records in polygons.values():
        for fp, rec in records.items() if isinstance(records, dict) else ():
            if fp not in numbers:
                numbers[fp] = tab.root_id_mapping.get(tab.get_root_by_filepath(fp))
            if numbers[fp] is None or not isinstance(rec, dict):
                continue
            old = dict.get(rec, "root")
            if isinstance(rec, polygon_lod.LazyPolygonRecord):
                if "root" not in rec.pinned:         # (its file, read later, does not bring the old one back)
                    rec._pinned += ("root",)
            elif old in (None, ""):
                continue
            if str(old) != str(numbers[fp]):
                rec["root"] = str(numbers[fp])


# ════════════════════════════════════════════════════════════════════════
# What is on screen
# ════════════════════════════════════════════════════════════════════════
def _whole(viewer):
    """Whether it shows its picture whole, about as large as it can. (Not in a view turned by "Align views".)"""
    r = viewer._image.sceneBoundingRect() if viewer._image is not None else QtCore.QRectF()
    if r.isEmpty() or getattr(viewer, "_view_rotation_deg", 0.0):
        return False
    size = viewer.viewport().size()
    return 0.8 < viewer.transform().m11() / min(size.width() / r.width(), size.height() / r.height()) < 1.05


def _fit(tab, records):
    for r in tab.viewer_widgets:
        if any(r is x for x in records):             # (it can have gone meanwhile)
            r["viewer"].zoom_out_to_fit()


def _drop_windows(tab, path=None):
    """The window of an image (None: all) goes, and the others move up. They keep their zoom; pictures shown whole are
    fitted to their new windows."""
    grid, gone = tab.image_grid_layout, list(tab.viewer_widgets)
    if path is not None:
        at = _at([getattr(r["image_data"], "filepath", None) for r in gone], path)
        gone = [] if at is None else [gone[at]]
    for r in gone:
        timer = (getattr(tab, "_poly_load_timers", None) or {}).pop(r["viewer"], None)
        if timer is not None:
            timer.stop()
        tab.viewer_widgets.remove(r)                 # (in the same list: polygons still to be drawn go by it)
        grid.removeWidget(r["container"])
        r["container"].hide()
        r["container"].deleteLater()
    whole = [r for r in tab.viewer_widgets if _whole(r["viewer"])] if gone else []
    for r in tab.viewer_widgets if gone else ():
        grid.removeWidget(r["container"])
    for n, r in enumerate(tab.viewer_widgets if gone else ()):
        r["band_index"] = n + 1
        grid.addWidget(r["container"], n // COLUMNS, n % COLUMNS)
    if whole:
        QtCore.QTimer.singleShot(0, lambda: _fit(tab, whole))            # (once they have their new size)


def _slider(tab):
    """It has as many places as there are roots, and stands at the one shown."""
    n, at = len(tab.multispectral_root_names), max(0, tab.current_root_index)
    tab.group_slider.blockSignals(True)
    tab.group_slider.setMaximum(max(0, n - 1))
    tab.group_slider.setValue(at)
    tab.group_slider.setEnabled(n > 0)
    tab.group_slider.blockSignals(False)
    tab.update_slider_label(at)


def _previews(tab, i, by):
    """The pictures over the slider: that of root i is made anew, those after it moved by `by` places."""
    tab._hide_root_preview()
    # (those still being made are for the former roots: they land in the former dictionary, and are made again)
    tab._thumb_again = tab._thumb_gen_running
    move = lambda k: k + by if k > i or (k == i and by > 0) else k
    tab._root_thumbnails = {move(k): v for k, v in tab._root_thumbnails.items() if k != i or by > 0}
    tab._root_thumb_failed = {move(k) for k in tab._root_thumb_failed if k != i or by > 0}


def _show(tab, i):
    """Go to root i, also when a root of that number is shown."""
    tab.current_root_index = -1
    tab._jump_to_index(i)


def _show_without(tab, path, p):
    """An image was taken out."""
    here = tab.current_root_index
    _previews(tab, p.i, -1 if p.gone else 0)
    if not p.gone:
        shown = list(tab.image_data_groups.get(p.names[0]) or ())
        at = _at(shown, path)
        if at is not None:
            tab.image_data_groups[p.names[0]] = _without(shown, at)
        if here == p.i:
            _drop_windows(tab, path)
    else:
        tab.image_data_groups.pop(p.names[0], None)
        if here > p.i:
            tab.current_root_index = here - 1
        _slider(tab)
        if here == p.i:
            if tab.multispectral_root_names:
                _show(tab, min(p.i, len(tab.multispectral_root_names) - 1))
                return
            _drop_windows(tab)
            tab.current_root_index = 0
    _tell_the_lists(tab)


def _show_again(tab, p):
    """An image was put back: go to it."""
    here = tab.current_root_index
    _previews(tab, p.i, 1 if p.gone else 0)
    if p.gone and here >= p.i:
        tab.current_root_index = here + 1
    _slider(tab)
    if here == p.i and not p.gone:
        tab.refresh_viewer(root_name=p.names[0])
    else:
        _show(tab, p.i)


def _tell_the_lists(tab):
    """The windows that list the images on screen, or their polygons."""
    root = tab.get_current_root_name()
    tab.polygon_manager.set_current_root(root, tab.image_data_groups)
    tab.update_polygon_manager()
    if tab.__dict__.get("_viewer_layers") is not None:
        tab.viewer_layers().changed.emit()


# ════════════════════════════════════════════════════════════════════════
# The step that can be undone, and the question before it
# ════════════════════════════════════════════════════════════════════════
class RemoveImageCommand(QtWidgets.QUndoCommand):
    """(An exception must not leave redo() or undo(): Qt calls them, and PyQt ends the program then.)"""

    def __init__(self, tab, path):
        super().__init__(f"Remove {os.path.basename(path)}")
        self.tab, self.path, self.folder, self.place = tab, path, tab.project_folder, None

    def redo(self):
        try:
            i = self.tab.current_root_index if self.place is None else self.place.i
            self.place = _take_out(self.tab, self.path, i)
            if self.place is not None:
                _show_without(self.tab, self.path, self.place)
            else:                                    # (shown, but of no list: only its window goes)
                _drop_windows(self.tab, self.path)
                _tell_the_lists(self.tab)
        except Exception:
            logging.error("[remove] %s was not taken out", self.path, exc_info=True)

    def undo(self):
        try:
            if self.place is None or self.folder != self.tab.project_folder:
                return                               # (another project was opened in this tab)
            if _put_back(self.tab, self.path, self.place):
                _show_again(self.tab, self.place)
        except Exception:
            logging.error("[remove] %s was not put back", self.path, exc_info=True)


def ask(tab, name, polygons):
    """What is to become of the polygons on it: "keep", "remove", or None: it stays."""
    some = f"{polygons} polygons are" if polygons != 1 else "1 polygon is"
    them, they = ("them", "they stay") if polygons != 1 else ("it", "it stays")
    box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Question, "Remove from CanoPie",
                                f"Remove {name} from CanoPie? The file stays on the disk.", parent=tab.window())
    box.setInformativeText(f"{some} drawn on it. If you keep {them}, {they} in the project and in its exports, and on the "
                           "image when you add it again.\n\nCtrl+Z brings everything back.")
    keep = box.addButton(f"Remove, keep the polygon{'s' * (polygons != 1)}", QtWidgets.QMessageBox.AcceptRole)
    both = box.addButton(f"Remove with {'its' if polygons != 1 else 'the'} polygon{'s' * (polygons != 1)}",
                         QtWidgets.QMessageBox.DestructiveRole)
    box.setDefaultButton(keep)
    box.setEscapeButton(box.addButton(QtWidgets.QMessageBox.Cancel))
    box.exec_()
    clicked = box.clickedButton()
    box.deleteLater()
    return "keep" if clicked is keep else "remove" if clicked is both else None


def remove(tab, viewer):
    """The image of this window, out of CanoPie. Asked first only when polygons are drawn on it."""
    path = getattr(getattr(viewer, "image_data", None), "filepath", None)
    if not path:
        return False
    if getattr(tab, "_load_busy", False):
        _tell(tab, "The images of this root are still being loaded: remove it when they are all there.")
        return False
    groups = [g for g, _fp in tab._poly_index_lookup(path)]
    what = ask(tab, os.path.basename(path), len(set(groups))) if groups else "keep"
    if what is None:
        return False
    tab._flush_dirty_polygons()                      # (what was moved or edited is written before the window goes)
    tab.update_all_polygons()
    tab.undo_stack.beginMacro(f"Remove {os.path.basename(path)}")
    try:
        if what == "remove":
            tab.delete_polygons_on_files(set(groups), [path], title="Remove its polygons")
        tab.undo_stack.push(RemoveImageCommand(tab, path))
    finally:
        tab.undo_stack.endMacro()
    logging.info("[remove] %s taken out of the project (%s)", path,
                 "no polygons" if not groups else f"{len(groups)} polygon(s): {what}")
    _tell(tab, f"{os.path.basename(path)} was removed from CanoPie (its file is still there). Ctrl+Z brings it back.")
    return True


def _tell(tab, text):
    bar = getattr(tab.window(), "statusBar", None)
    if callable(bar):
        bar().showMessage(text, 10000)


def button(tab, viewer):
    """The × beside the name of an image."""
    b = QtWidgets.QToolButton()
    b.setText("✕")
    b.setAutoRaise(True)
    b.setFixedSize(20, 20)
    b.setFocusPolicy(QtCore.Qt.NoFocus)
    b.setToolTip("Remove this image from CanoPie (the file stays on the disk)")
    b.clicked.connect(lambda: tab.remove_viewer(viewer))
    return b
