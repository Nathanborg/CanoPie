"""
The question asked when images are dropped on a tab: what to do with them. All the
choices are in one window, and it is asked only when there is something to choose
(ProjectTab._open_dropped).
"""
import os

from PyQt5 import QtCore, QtWidgets

__all__ = ["DroppedImagesDialog"]

#: with more images than this, opening them is what is offered first (a folder dropped on a tab in use)
MANY = 20


class DroppedImagesDialog(QtWidgets.QDialog):
    """What to do with the images dropped. After it closed, `choice` is

        "root"     add them to the root on screen, a window each
        "layers"   lay them over the image `over`
        "files"    open them, and only them, in place of the images of the tab
        "folder"   open them with all the images beside them
        None       nothing: it was cancelled
    """

    def __init__(self, parent, dropped, everything, n_folders=1, root=None, shown=(), under=None):
        """dropped     the images dropped, with those of the folders dropped
        everything  with the images beside the files dropped, too
        n_folders   how many folders those are in
        root        the root on screen, or None in a tab without images
        shown       the images on screen
        under       the one they were dropped on, or None"""
        super().__init__(parent)
        self.setWindowFlags(self.windowFlags() & ~QtCore.Qt.WindowContextHelpButtonHint)
        self.setWindowTitle("Dropped images")
        self.choice = None
        n, one = len(dropped), len(dropped) == 1
        text = f"You dropped “{os.path.basename(dropped[0])}”" if one else f"You dropped {n} images"
        text += f" on “{os.path.basename(under)}”." if under else "."
        if len(everything) > n:
            where = "folder has" if n_folders == 1 else f"{n_folders} folders have"
            text += f" The {where} {len(everything)} images in all."
        self.text = QtWidgets.QLabel(text)
        self.text.setTextFormat(QtCore.Qt.PlainText)
        self.text.setWordWrap(True)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setSpacing(4)
        lay.addWidget(self.text)
        lay.addSpacing(6)
        self.buttons = {}

        def offer(choice, title, what=""):
            b = QtWidgets.QCommandLinkButton(title.replace("&", "&&"), what)
            b.clicked.connect(lambda: self._take(choice))
            b.setAutoDefault(False)
            lay.addWidget(b)
            self.buttons[choice] = b

        self.where = None
        if root is not None:
            offer("root", "Add to this root",
                  ("A window of its own" if one else f"{n} windows of their own")
                  + (f", beside the {len(shown)} on screen." if len(shown) > 1 else ", beside the one on screen."
                     if shown else "."))
        if shown:
            alone = under or (shown[0] if len(shown) == 1 else None)
            offer("layers", f"Put inside “{os.path.basename(alone)}”" if alone else "Put inside one of the windows",
                  "A layer over that image, on the same ground. One without a georeference can be aligned to the image "
                  "there." if one else "Layers over that image, on the same ground, seen one at a time. Those without a "
                  "georeference can be aligned to the image there.")
            self._over = alone
            if alone is None:
                self.where = QtWidgets.QComboBox()
                for fp in shown:
                    self.where.addItem(os.path.basename(fp), fp)
                    self.where.setItemData(self.where.count() - 1, fp, QtCore.Qt.ToolTipRole)
                row = QtWidgets.QHBoxLayout()
                row.setContentsMargins(38, 0, 8, 6)       # (under the text of its button)
                row.addWidget(QtWidgets.QLabel("Window:"))
                row.addWidget(self.where, 1)
                lay.addLayout(row)
        instead = "In place of the images open in this tab." if root is not None else ""
        offer("files", "Open only this image" if one else f"Open only these {n} images"
              if len(everything) > n else f"Open these {n} images", instead)
        if len(everything) > n:
            offer("folder", f"Open all {len(everything)} images in the "
                            + ("folder" if n_folders == 1 else f"{n_folders} folders"), instead)

        cancel = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Cancel)
        cancel.rejected.connect(self.reject)
        lay.addSpacing(6)
        lay.addWidget(cancel)
        first = "files" if root is None or n > MANY else "layers" if under else "root"
        self.buttons[first].setDefault(True)
        self.buttons[first].setFocus()
        self.setMinimumWidth(440)

    @property
    def over(self):
        """The image the layers go on."""
        return self.where.currentData() if self.where is not None else self._over

    def _take(self, choice):
        self.choice = choice
        self.accept()
