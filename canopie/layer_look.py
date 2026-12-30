"""
What the stretch bar, the band buttons, "stretch to view" and the Stretch window
of a viewer act on while one of its layers is the active one
(viewer_layers_dialog.ViewerLayers.active): the look of that layer on that image.
It is kept in the project's list of layers (viewer_layers.LayerStore) and changes
nothing of the image, nor of the layer's file or of its own window.

ImageViewer.bar_target holds the LayerLook, or None: then they act on the image.
"""
import logging
import weakref

import numpy as np
import sip
from PyQt5 import QtCore, QtWidgets

from . import canopy_finder as CF
from . import viewer_layers as VL

__all__ = ["LayerLook"]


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
                s = (fine or self.L.values_of(d)).within(seen)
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
                    composite_label="RGB" if three else "Auto", composite_active=single is None)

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
    def open_window(self):
        """CanoPie's own Stretch window on the values of the layer. What is changed is drawn at once; Cancel puts it
        back."""
        x, d = self.layer(), self.drawn()
        if x is None or d is None:
            return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            sampled = self.L.values_of(d)          # (kept, as a rule)
        except VL.LayerError as e:
            logging.info("[layers] no Stretch window for %s: %s", d.path, e)
            return
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        before = {k: x.get(k) for k in ("bands", "stretch")}
        dlg = _window(self, x, d, sampled)
        dlg.applyRequested.connect(lambda params: self._apply(dlg, params))
        reset = []
        dlg.resetRequested.connect(reset.append)
        self._from = None
        ok = dlg.exec_() == QtWidgets.QDialog.Accepted
        dlg._live_timer.stop()                     # (a change made just before it was closed)
        dlg.deleteLater()
        if self.layer() is not x:                  # (taken off meanwhile)
            return
        for k, v in before.items():                # (without what was tried on the way)
            x.pop(k, None)
            if v and not (ok and reset):
                x[k] = v
        if ok and not reset:
            self._apply(dlg, dlg.get_params())
        else:
            self.L.look_changed(self.main, x)

    def _apply(self, dlg, params):
        """What the Stretch window says, as the list keeps it."""
        files, mode = dlg.file_bands(), params.display_mode
        at = [params.display_band] if mode == "single" else [params.r_band, params.g_band, params.b_band]
        bands = None if mode == "auto" else [int(files[i]) for i in at]
        n = 1 if mode == "single" else min(3, len(files))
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
        self.L.set_look(self.main, self.key, quick=False, bands=bands, stretch=s)


def _window(look, x, d, sampled):
    """The Stretch window (project_tab.ImageStretchDialog) for a layer: the scopes of an image's stretch -- its root,
    the project -- are not a layer's."""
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
                          display_mode={1: "single", 3: "rgb"}.get(len(own), "auto"))
    if len(own) == 1:
        init.display_band = 0
    elif len(own) == 3:
        init.r_band, init.g_band, init.b_band = 0, 1, 2
    if s.get("mode") == "absolute":
        init.min_val, init.max_val = min(s["lo"]), max(s["hi"])
        if len(s["lo"]) == 3:
            init.band_mins, init.band_maxs = list(s["lo"]), list(s["hi"])
    dlg = LayerStretch(look.L.tab, values(sampled, d.bands), initial_params=init, image_filepath="",
                       band_names=look.band_names(), preview_bands=list(d.bands), reload_bands_cb=more)
    dlg.setWindowTitle(f"Stretch the layer {look.name}")
    for w in (dlg.cb_scope_root.parentWidget().parentWidget(), dlg._btn_reset_root, dlg._btn_reset_all, dlg.cb_clip):
        w.hide()
    for combo in (dlg.cb_r, dlg.cb_g, dlg.cb_b):   # (a band picked for a colour: these three are to be shown)
        combo.activated.connect(lambda _i: dlg.cb_disp_mode.setCurrentIndex(dlg.cb_disp_mode.findData("rgb")))
    dlg._btn_reset_img.setText("Reset Layer")
    dlg._btn_reset_img.setToolTip("Draw it with the bands and the stretch of its own file again")
    return dlg
