"""
What the stretch bar, the band buttons, "stretch to view" and the Stretch window
of a viewer act on while one of its layers is the active one
(viewer_layers_dialog.ViewerLayers.active): the look of that layer on that image.
It is kept in the project's list of layers (viewer_layers.LayerStore) and changes
nothing of the image, nor of the layer's file or of its own window.

In the Stretch window of an image that has layers, and of each of them, red, green
and blue can be bands of any of these files (offer_bands): the three are shown as
one more layer then, a composite, and its window takes the place of the first.

ImageViewer.bar_target holds the LayerLook, or None: then they act on the image.
"""
import copy
import logging
import os
import weakref

import numpy as np
import sip
from PyQt5 import QtCore, QtWidgets

from . import canopy_finder as CF
from . import viewer_layers as VL

__all__ = ["LayerLook", "offer_bands"]


class LayerLook:
    """The active layer of a viewer, as its bars see it."""

    def __init__(self, layers, viewer, main, key):
        self.L, self.main, self.key = layers, main, key
        self._viewer = weakref.ref(viewer)
        self._from = None                          # the limits a slider's move began with
        self._composite = None                     # the three bands shown before a single one

    def layer(self):
        return next((x for x in self.L.layers(self.main) if VL.layer_key(x) == self.key), None)

    def drawn(self):
        """What is on screen of it (viewer_layers_dialog._Drawn), or None."""
        v = self._viewer()
        item = v.layer_items.get(self.key) if v is not None and not sip.isdeleted(v) else None
        return getattr(item, "base", None)

    @property
    def name(self):
        return self.L.names(self.main).get(self.key, "")

    # ---------------- the stretch bar ----------------
    @property
    def whole_numbers(self):
        d = self.drawn()
        return d is None or d.whole_numbers

    def range(self):
        """(lowest, highest) value of the bands shown, or None."""
        d = self.drawn()
        return None if d is None else d.range

    def limits(self):
        """(from, to): what it is drawn between now, dark to bright, over all of its bands."""
        d = self.drawn()
        return None if d is None or d.limits is None else (float(np.min(d.limits[0])), float(np.max(d.limits[1])))

    def _between(self, lo, hi):
        """The limits lo..hi of all bands together, each band's own keeping its place between them."""
        if self._from is None:
            d = self.drawn()
            if d is None or d.limits is None:
                return None
            self._from = np.array(d.limits, np.float64)
        old, hi = self._from, max(hi, lo + 1e-9 * max(1.0, abs(lo)))
        a, b = old[0].min(), old[1].max()
        new = lo + (old - a) * (hi - lo) / max(b - a, 1e-12)
        return {"mode": "absolute", "lo": [float(v) for v in new[0]], "hi": [float(v) for v in new[1]]}

    def preview(self, lo, hi):
        """A slider moves: soon, and coarser."""
        s = self._between(lo, hi)
        if s:
            self.L.set_look(self.main, self.key, quick=True, stretch=s)

    def stretch(self, lo, hi):
        s, self._from = self._between(lo, hi), None
        if s:
            self.L.set_look(self.main, self.key, quick=False, stretch=s)

    def auto(self):
        self._from = None
        self.L.set_look(self.main, self.key, quick=False, stretch=None)

    def to_view(self):
        """By the pixels on screen now; the values stay."""
        v, d, x = self._viewer(), self.drawn(), self.layer()
        if d is None or x is None:
            return
        item = v.layer_items[self.key]
        seen, part = item.seen_in(v), item.part
        if part is not None and part.bands == d.bands:
            fine = part.sampled                    # (as fine as the screen)
        else:
            fine = None
        stat = (x.get("stretch") or {}).get(VL.look_key(x.get("bands")))
        if stat and stat["mode"] == "absolute":
            stat = None                            # (0.5-99.5 %)

        def work():
            try:
                s = (fine or self.L.laid_values(d)).within(seen)
            except VL.LayerError as e:             # (nothing of it on screen)
                logging.debug("[layers] stretch to view: %s", e)
                return None
            if not s.data(d.bands).any():
                return None
            lim = s.limits(d.bands, stretch=stat)
            return {"mode": "absolute", "lo": [float(a) for a in lim[0]], "hi": [float(a) for a in lim[1]]}

        def done(s):
            now = self.drawn()
            if s and now is not None and now.bands == d.bands:
                self._from = None
                self.L.set_look(self.main, self.key, quick=False, stretch=s)
        self.L.in_thread(work, done)

    # ---------------- the band bar ----------------
    def band_names(self):
        d = self.drawn()
        if d.parts:
            return [c["name"] for c in self.layer()["rgb"]]
        try:
            names = list(getattr(CF._probe(d.path), "band_names", None) or [])
        except Exception:
            names = []
        return (names + [None] * d.n_bands)[:d.n_bands]

    def bands(self):
        """What _BandBar.populate takes."""
        x, d = self.layer(), self.drawn()
        own = (x or {}).get("bands") or []
        single = own[0] if len(own) == 1 else None
        three = own if len(own) == 3 else self._composite if single is not None else None
        return dict(band_names=self.band_names(), count=d.n_bands, active_band=single,
                    composite_label="RGB" if three or d.parts else "Auto", composite_active=single is None)

    def show_band(self, i):
        """The button of band i (from 0), or -1: all bands again, as before a single one."""
        x = self.layer()
        if x is None:
            return
        own, self._from = x.get("bands") or [], None
        if i < 0:
            self.L.set_look(self.main, self.key, quick=False, bands=self._composite if len(own) == 1 else x.get("bands"))
            return
        if len(own) != 1:
            self._composite = list(own) or None
        self.L.set_look(self.main, self.key, quick=False, bands=[i])

    # ---------------- the Stretch window ----------------
    def open_window(self, undo=None):
        """CanoPie's own Stretch window on the values of the layer. What is changed is drawn at once; Cancel puts it
        back, or does `undo` (a composite that was just made)."""
        x, d = self.layer(), self.drawn()
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            sampled = None if x is None or d is None else self.L.values_of(d)      # (kept, as a rule)
        except VL.LayerError as e:
            logging.info("[layers] no Stretch window for %s: %s", self.name, e)
            sampled = None
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        if sampled is None:
            return undo() if undo is not None else None
        before = {k: x.get(k) for k in ("rgb", "bands", "stretch")}
        dlg, band = _window(self, x, d, sampled)
        self._rgb, self._band = x.get("rgb"), band                 # (the numbers of its lists: offer_bands)
        dlg.applyRequested.connect(lambda params: self._apply(dlg, params))
        reset = []
        dlg.resetRequested.connect(reset.append)
        self._from = None

        def why():
            """Why it is not drawn as it is now, or ""."""
            text, drawn = self.L.said(self.main, x)
            return text.split(": ", 1)[-1] if drawn is False else ""
        tell = lambda: band.say(why())
        self.L.changed.connect(tell)
        ok = dlg.exec_() == QtWidgets.QDialog.Accepted
        self.L.changed.disconnect(tell)
        dlg._live_timer.stop()                     # (a change made just before it was closed)
        dlg.deleteLater()
        if self.layer() is not x:                  # (taken off meanwhile)
            return
        if ok and self._rgb and why():             # (three bands that have no place in common)
            QtWidgets.QMessageBox.information(self.L.tab, "Layers", f"{self.name} cannot be shown: {why()}.")
            ok = False
        for k, v in before.items():                # (without what was tried on the way)
            x.pop(k, None)
            if v and (k == "rgb" or not (ok and reset)):
                x[k] = v
        if ok and not reset:
            self._apply(dlg, dlg.get_params())
        elif ok:                                   # (the usual stretch, of the bands that were picked)
            self.L.set_look(self.main, self.key, bands=None, stretch=None, **self._picked(dlg)[1])
        elif undo is not None:
            undo()
        else:
            self.L.look_changed(self.main, x)
        if dlg.beyond:
            self.L.compose(self._viewer(), self.main, band.picked())
        elif ok and "rgb" in x:
            self._composite_done(x, dlg.cb_scope_project.isChecked())

    def _composite_done(self, x, everywhere):
        self.L.remove(self.main, [VL.layer_key(y) for y in self.L.layers(self.main) if y is not x and VL.same_rgb(x, y)])
        without = self.L.compose_everywhere(self.main, x) if everywhere else ()
        if without:
            QtWidgets.QMessageBox.information(
                self.L.tab, "Layers", "These images do not have the three bands among their layers, and stay as they are:\n\n"
                + "\n".join(map(os.path.basename, without[:15])) + (f"\n… {len(without)} images" if len(without) > 15 else ""))

    def _picked(self, dlg):
        """Of a composite: (the numbers of the bands in the lists of red, green and blue, {"rgb": what that makes});
        ([], {}) of a file."""
        if not self._rgb:
            return [], {}
        lists = dlg.cb_r, dlg.cb_g, dlg.cb_b
        three = [int(c.currentData()) for c in lists]              # (0, 1, 2: those it was opened with)
        # (their names as the lists have them now: of a file not read yet they had only that of the file)
        return three, {"rgb": [dict(self._rgb[i], name=c.currentText()) if i < 3 else VL.colour(*self._band(i), self.main)
                               for i, c in zip(three, lists)]}

    def _apply(self, dlg, params):
        """What the Stretch window says, as the list keeps it."""
        files, mode = dlg.file_bands(), params.display_mode
        at = [params.display_band] if mode == "single" else [params.r_band, params.g_band, params.b_band]
        bands = None if mode == "auto" else [int(files[i]) for i in at]
        (three, look), n = self._picked(dlg), 1 if mode == "single" else min(3, len(files))
        if three:                                  # (one of them alone, or the three)
            bands = [three.index(bands[0])] if mode == "single" and bands[0] in three else None
        if params.mode == "absolute":
            lo, hi = params.band_mins, params.band_maxs
            if not (lo and hi) or n == 1:
                lo, hi = [params.min_val], [params.max_val]
            s = {"mode": "absolute", "lo": [float(v) for v in lo], "hi": [float(v) for v in hi]}
        elif params.mode == "stddev":
            s = {"mode": "stddev", "k": params.k_sigma}
        else:
            s = {"mode": "percentile", "low": params.low_p, "high": params.high_p}
        if n == 3 and not params.per_channel:
            s["together"] = True
        self.L.set_look(self.main, self.key, quick=False, bands=bands, stretch=s, **look)
        dlg.setWindowTitle(f"Stretch the layer {self.name}")


def offer_bands(dlg, L, main, path=None, rgb=(), file_band=int):
    """Red, green and blue of a Stretch window list the bands of all the files here too, the image and those over it.
    `path`: the file the window is for, whose bands are in its lists, each with a number (`file_band`: which band of the
    file it is, or the name of one that was computed); `rgb`: the three of a composite, numbered 0 to 2. The bands of
    other files are numbered from dlg.OTHERS on. Returns number -> (name, path, band), with `picked`(): the three of a
    window that was closed for others, and `say`(why nothing is drawn, or ""), told under the lists."""
    from .project_tab import _compact_band_combo
    combos, places, known, said = (dlg.cb_r, dlg.cb_g, dlg.cb_b), {}, {}, {"many": 0, "why": ""}
    own = [(dlg.cb_r.itemText(i), dlg.cb_r.itemData(i)) for i in range(dlg.cb_r.count())] if path else []

    def say(why=None):
        said["why"] = said["why"] if why is None else why
        if dlg._bands_hint is not None:
            dlg._bands_hint.setText(f"NOT DRAWN: {said['why']}." if said["why"] else
                                    f"{said['many']} bands of this image and its layers for red, green and blue. Picking "
                                    "one that is not loaded reads it from its file.")
            dlg._bands_hint.setStyleSheet("font-size: 11px; color: " + ("#b00000; font-weight: bold;" if said["why"] else "#006400;"))

    def put(combo, items, now):
        blocked = combo.blockSignals(True)
        combo.clear()
        for name, n in items:
            combo.addItem(name, n)
        combo.setCurrentIndex(max(0, combo.findData(now)))
        combo.blockSignals(blocked)
        _compact_band_combo(combo, 8 if combo in combos else 14)

    def one_of_three(*_):
        """(of a composite) "Single band" lists the three that are picked now."""
        put(dlg.cb_band, dict.fromkeys((c.currentText(), c.currentData()) for c in combos), dlg.cb_band.currentData())

    def fill():
        if sip.isdeleted(dlg):
            return
        if any(c.view().isVisible() for c in combos):              # (one is open now)
            QtCore.QTimer.singleShot(200, fill)
            return
        items, left = list(own), dict(enumerate(rgb))
        for name, p, b in L.bands_here(main):
            at = VL.norm(p)
            n = dlg.OTHERS * (1 + places.setdefault(at, len(places))) + b
            known[n] = (name, p, b)
            if not path or at != VL.norm(path):
                mine = [i for i, c in left.items() if (VL.norm(c["path"]), c["band"]) == (at, b)]
                # (of a file not read yet they keep the names they had)
                items += [(name if L.knows_bands(p) else left[i]["name"], i) for i in mine] or [(name, n)]
                left = {i: c for i, c in left.items() if i not in mine}
        items += [(c["name"], i) for i, c in left.items()]         # (of a file that is not in the list any more)
        for combo in combos:
            put(combo, items, combo.currentData())
        if rgb:
            one_of_three()
        said["many"] = len(items)
        say()

    def complete(*_):
        """The files that were not read yet tell their first band only: their headers are read when there is use for it."""
        if dlg.cb_disp_mode.currentData() == "rgb":
            L.look_up_bands(main, fill)

    def band(n):
        if n >= dlg.OTHERS:
            return known[n]
        if rgb:
            return tuple(rgb[n][k] for k in ("name", "path", "band"))
        b = file_band(n)
        if isinstance(b, str):                     # (its first band in the place of a computed one)
            b = 0
        return known.get(dlg.OTHERS * (1 + places[VL.norm(path)]) + b) or (f"{os.path.basename(path)} {b + 1}", path, b)

    def picked():
        if max(dlg.beyond) < dlg.OTHERS:
            return None
        made = list(dict.fromkeys(b for b in map(file_band, (n for n in dlg.beyond if n < dlg.OTHERS)) if isinstance(b, str)))
        if made:
            QtWidgets.QMessageBox.information(
                L.tab, "Layers", "Computed by CanoPie, not in the file: " + ", ".join(made) + ".\n\nA composite is made of the "
                f"bands in the files: the first band of {os.path.basename(path)} is in its place. Choose another in the "
                "window that opens now.")
        return [band(n) for n in dlg.beyond]
    band.picked, band.say = picked, say

    for i, combo in enumerate(combos if rgb else ()):
        put(combo, [(c["name"], j) for j, c in enumerate(rgb)], i)
        combo.currentIndexChanged.connect(one_of_three)
    fill()
    dlg.lists_others = not rgb
    dlg.cb_disp_mode.model().item(dlg.cb_disp_mode.findData("rgb")).setEnabled(True)
    dlg.cb_disp_mode.currentIndexChanged.connect(complete)
    complete()
    return band


def _window(look, x, d, sampled):
    """The Stretch window (project_tab.ImageStretchDialog) for a layer, and what its lists offer (offer_bands). The
    scopes of an image's stretch -- its root, the project -- are not a layer's; a composite can be made of the same bands
    over the other images."""
    from .project_tab import ImageStretchDialog, _StretchParams

    def values(s, bands):
        """About a million of its pixels, NaN where it has no data (the whole numbers of a file without any stay)."""
        v, ok = s.few(bands)
        if not ok.all():
            v = np.where(ok[:, :, None], v, np.nan).astype(np.float32)
        return v

    def more(bands):
        got = []
        for b in bands:
            if sampled.has([b]):
                got.append(values(sampled, [b]))
            elif d.parts:                          # (of another file: on the pixels of the composite)
                name, path, i = band(b)
                try:
                    s = look.L.values_beside(look._viewer(), look.main, VL.colour(name, path, i, look.main))
                except Exception as e:
                    if not isinstance(e, VL.LayerError):
                        logging.info("[layers] %s was not read", path, exc_info=True)
                    QtWidgets.QMessageBox.warning(dlg, "Layers", f"{name}: {e or e.__class__.__name__}")
                    for combo, n in zip((dlg.cb_r, dlg.cb_g, dlg.cb_b), dlg.file_bands()):
                        blocked = combo.blockSignals(True)
                        combo.setCurrentIndex(combo.findData(n))
                        combo.blockSignals(blocked)
                    return None
                one = copy.copy(sampled)
                one.arr, one.bands, one.alpha = np.dstack(VL.onto(sampled, s, i)), (0, 1), 1
                one._ok, one._range = {}, {}
                v = values(one, [0])
                if np.isnan(v).all():              # (it lies elsewhere: the values it has there, for the limits)
                    own = values(s, [i])
                    v = np.resize(own[~np.isnan(own)], v.shape)
                got.append(v)
            else:
                s = VL.sample(d.placement, d.path, bands=[b], nodata=d.nodata, max_pixels=d.max_pixels)
                got.append(values(s, [b]))
        return np.concatenate(got, axis=2)

    class LayerStretch(ImageStretchDialog):
        def _nodata_values(self):
            return list(sampled.nodata)

        def file_bands(self):
            return list(self._file_bands)

    own, s = x.get("bands") or [], (x.get("stretch") or {}).get(VL.look_key(x.get("bands"))) or {}
    init = _StretchParams(mode=s.get("mode", "percentile"), low_p=s.get("low", 0.5), high_p=s.get("high", 99.5),
                          k_sigma=s.get("k", 1.0), per_channel=not s.get("together"),
                          display_mode={1: "single", 3: "rgb"}.get(len(own), "rgb" if d.parts else "auto"))
    if len(own) == 1:
        init.display_band = 0
    elif len(own) == 3 or d.parts:
        init.r_band, init.g_band, init.b_band = 0, 1, 2
    if s.get("mode") == "absolute":
        init.min_val, init.max_val = min(s["lo"]), max(s["hi"])
        if len(s["lo"]) == 3:
            init.band_mins, init.band_maxs = list(s["lo"]), list(s["hi"])
    dlg = LayerStretch(look.L.tab, values(sampled, d.bands), initial_params=init, image_filepath="",
                       band_names=look.band_names(), preview_bands=list(d.bands), reload_bands_cb=more)
    dlg.setWindowTitle(f"Stretch the layer {look.name}")
    here = d.parts and look.L.others(look.main)
    for w in (dlg.cb_scope_root if here else dlg.cb_scope_root.parentWidget().parentWidget(), dlg._btn_reset_root,
              dlg._btn_reset_all, dlg.cb_clip):
        w.hide()
    dlg.cb_scope_project.setText("Over the other images too, where the layers have these bands")
    if d.parts:                                    # (a composite has no bands but these three)
        blocked = dlg.cb_disp_mode.blockSignals(True)
        dlg.cb_disp_mode.removeItem(dlg.cb_disp_mode.findData("auto"))
        dlg.cb_disp_mode.blockSignals(blocked)
    band = offer_bands(dlg, look.L, look.main, path=None if d.parts else look.layer()["path"], rgb=x.get("rgb") or ())
    for combo in (dlg.cb_r, dlg.cb_g, dlg.cb_b):   # (a band picked for a colour: these three are to be shown)
        combo.activated.connect(lambda _i: dlg.cb_disp_mode.setCurrentIndex(dlg.cb_disp_mode.findData("rgb")))
    dlg._btn_reset_img.setText("Reset Layer")
    dlg._btn_reset_img.setToolTip("Draw its three bands with the usual stretch again" if d.parts else
                                  "Draw it with the bands and the stretch of its own file again")
    return dlg, band
