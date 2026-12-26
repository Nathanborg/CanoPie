"""
Crown annotator: ask a Claude vision model to fill in per-crown properties.

For every polygon in a root (one tree = one polygon group, one date = one image)
the crown is cropped from that image, optionally paired with the same crown from
the PREVIOUS image in the series, and sent to Claude with a RUBRIC: the fields to
estimate (numeric sliders, categories, yes/no flags), each with a definition
the model is told, plus a short description of the imagery. The answer comes
back as JSON forced to the rubric's schema and is validated before use.

Colour matching (optional): surveys differ in exposure and colour balance, and a
model reads a colour cast as biology. Each crop can be matched to the same
tree's crop on the FIRST image of the series, with the transform fitted on the
SURROUNDINGS of the crown (pixels outside the outline in a wider window), then
applied to the whole crop. The scene-wide cast is removed; what is particular
to the crown (leaf loss, flowering) is kept, which matching the crown onto
itself would erase.

Pure functions first (no Qt), then a small CLI for trying it on a project:

    python -m canopie.crown_annotator --project C:\\BCI_a_bunch --root 4 --dry-run
    python -m canopie.crown_annotator --project C:\\BCI_a_bunch --root 4

``--dry-run`` only writes the crops it WOULD send (nothing leaves the machine).
Backends: your Claude login through Claude Code (``claude -p``), or an API key
from ANTHROPIC_API_KEY. Responses are cached on disk by crop hash + rubric +
model, so reruns are free.
"""

from __future__ import annotations

import base64
import csv
import glob
import hashlib
import json
import logging
import os
import re
import time

import numpy as np

MODEL = "claude-haiku-5-5"
MODELS = ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"]
RUBRIC_VERSION = 11
#: bump when the built-in definitions change: saved projects then get the new ones
DEFAULTS_VERSION = 8
MAX_SIDE = 1024          # longest side of a crop sent to the API, pixels
# Context around the crown's bounding box, in the crop sent. 50 %, not 25 %: with
# a quarter the neighbours that show whether the crown is still the same one are
# mostly cut off (BCI orthomosaics 2014-2025, 2026-11-29: with 50 %, enlarged
# crops and the reference at the current pixel size, the death dates of 7 of the
# 8 dead trees came out on the right image, against a median of 643 days off).
PAD_FRACTION = 0.5
MATCH_PAD = 1.0          # wider window whose surroundings fit the colour match
#: a crop smaller than this (longest side, pixels) is enlarged before it is sent:
#: a 15 m crown at 15 cm is ~100 px, too few for the model to read its shape
MIN_SIDE = 512
OUTLINE_RGB = (255, 235, 0)

KIND_NUMBER = "number"
KIND_CHOICE = "choice"
KIND_BOOL = "yesno"
KINDS = (KIND_NUMBER, KIND_CHOICE, KIND_BOOL)

# --- the rubric ------------------------------------------------------------
DEFAULT_SITE = ("RGB orthophotos from UAV surveys of a tropical forest. The images come "
                "from different surveys and dates.")

#: The classes of the built-in "crown status" field (the tested dead3 rubric).
#: (no commas in a category: the dialog's field table separates categories with commas)
CROWN_STATUS = ["leafy", "leafless (fine twigs intact)", "dying", "dead snag", "gone"]
#: the answers of the built-in "crown present" field
CROWN_PRESENT = ["yes", "partly", "no", "cannot tell"]
#: the answers of the built-in "image quality" field
IMAGE_QUALITY = ["good", "poor", "unusable"]

#: The built-in fields. ``name`` is the Annotator property the value goes to.
#: For a yes/no field ``choices`` are the labels written for [no, yes].
#: Optional keys: ``permanent`` (yes/no: a yes stays yes), ``permanent_values``
#: (categories: these answers are final, e.g. a tree that is gone), ``nullable``
#: (number: an empty answer is allowed and kept), ``remind_last`` (the model is
#: told the tree's last recorded value, its date and the days since), ``unit``
#: and ``since_text`` (a count of ``days``: the reminder adds the value it would
#: have now, after ``since_text``), ``no_history`` (left out of the earlier
#: answer the model is shown, so it judges the field afresh), ``compute``
#: (CanoPie computes it from other fields: ``from_field``, ``dead_field``,
#: ``flush_field``, ``age_field`` name them).
#:
#: Death is computed, not asked. Asked for a status per date, Haiku saw most
#: deaths when they happened but answered "leafy" again once neighbours or
#: regrowth filled the gap, and called bare living crowns dead in the dry
#: season. Asked only whether the reference crown itself is still in the
#: outline, after writing what it sees, and with a tree counted dead from the
#: first of two such "no" answers in a row, it found 7-8 of the 8 trees that
#: died among 55, with no false alarm (BCI orthomosaics 2014-2025, 2026-11-29).
DEFAULT_FIELDS = [
    # a flag on the picture itself, so bad images can be filtered out in the
    # Annotator, and the death rule skips the unusable ones
    {"name": "image quality", "kind": KIND_CHOICE, "use": True, "choices": IMAGE_QUALITY,
     "no_history": True,
     "description": (
         "The quality of the CURRENT image around the outline, not the state of the tree. "
         "good: crowns, gaps and branches are sharp enough to judge. "
         "poor: usable but limited: coarse pixels, slight blur, haze or a colour cast, the crown's "
         "shape still readable. "
         "unusable: the crown cannot be judged from this image: smeared or stretched pixels (an "
         "orthomosaic artefact), ghosting or a seamline across the crown, cloud, thick haze or a "
         "cloud shadow over it, missing data (black or white areas), or pixels so coarse that the "
         "crown's outline and texture cannot be made out.")},
    {"name": "crown present", "kind": KIND_CHOICE, "use": True, "choices": CROWN_PRESENT,
     "no_history": True, "alone": True,
     "description": (
         "Is the REFERENCE crown itself still in the outline on the CURRENT image? A living canopy "
         "crown is one continuous dome filling the outline, with about the size and shape it has on "
         "the reference; it may be green, or leafless in the dry season (a pale, grey or pink-brown "
         "crown of bare twigs that still fills the outline at canopy height, and leafs out again "
         "later). A tree that DIED leaves, in turn: bare coarse limbs with nothing between them; then "
         "a hole in the canopy (dark shadow, the understorey, palms, low vegetation); then, years "
         "later, several smaller crowns of other trees growing into the space, green but with another "
         "shape and texture than the reference crown and with dark seams between them. Green inside "
         "the outline is therefore NOT enough: ask whether it is the same single crown. "
         "yes: one crown of about the reference's size and shape fills the outline at canopy height, "
         "in leaf or leafless. partly: the same crown is there but has lost a large part (a broken "
         "half, a big hole). no: the crown is not there: only bare coarse limbs, a hole in the canopy, "
         "low vegetation, or several smaller or different crowns in its place. cannot tell: the image "
         "is too coarse, blurred or dark to judge.")},
    {"name": "dead", "kind": KIND_BOOL, "choices": ["alive", "dead"], "use": True, "permanent": True,
     "compute": "crown_lost", "from_field": "crown present",
     "description": (
         "Computed by CanoPie, not asked from the model: the tree counts as dead from the first of two "
         "images in a row on which 'crown present' is no, and stays dead. One 'no' alone (a bare "
         "crown in the dry season, a blurred image) is not enough; the earlier image of the pair is "
         "marked once the next one confirms it.")},
    {"name": "days dead", "kind": KIND_NUMBER, "min": 0, "max": 7300, "share": False, "use": True,
     "nullable": True, "unit": "days", "compute": "days_dead", "dead_field": "dead",
     "description": (
         "Computed by CanoPie, not asked from the model: the days since the first image on which the "
         "crown was missing (0 on that image); empty while the tree is alive. The date itself is "
         "saved on the polygon as 'dead since'.")},
    {"name": "leaf cover", "kind": KIND_NUMBER, "min": 0, "max": 100, "share": True, "use": True,
     "description": (
         "Percent of the outlined crown covered by the tree's OWN living leaves, seen from "
         "above. 100 = closed, fully leafed crown; 0 = leafless or dead, only bare branches. "
         "Gaps where branches, shadow or the understorey show through lower the value. "
         "Leaves that are brown, orange, tan or grey (dying or dead foliage) are NOT living "
         "leaves. Do not count liana foliage lying on the crown, or neighbouring crowns inside "
         "the outline, as the tree's leaves.")},
    {"name": "flower cover", "kind": KIND_NUMBER, "min": 0, "max": 100, "share": True, "use": False,
     "description": (
         "Percent of the crown surface covered by open flowers or flower clusters: patches of "
         "white, yellow, pink, red or purple with a texture unlike leaves. Young flushing "
         "leaves (often reddish, bronze or pale green) are NOT flowers. 0 if none are visible.")},
    {"name": "fruit cover", "kind": KIND_NUMBER, "min": 0, "max": 100, "share": True, "use": True,
     "description": (
         "Percent of the crown covered by visible fruit or fruit clusters. Usually small and "
         "often unresolvable at this pixel size: give 0 unless fruit is clearly visible, and "
         "say so in the note.")},
    {"name": "liana cover", "kind": KIND_NUMBER, "min": 0, "max": 100, "share": True, "use": False,
     "description": (
         "Percent of the crown covered by liana (woody vine) foliage lying on top of the "
         "tree's own canopy. Key cue: one tree's crown normally has ONE leaf colour and ONE "
         "phenophase, so patches inside the same outline whose leaf colour, texture, leaf size "
         "or phenophase differ from the rest of the crown are usually lianas -- for example "
         "green leafy patches on a leafless, flushing or flowering host, or a smaller-leaved, "
         "differently coloured layer draped over part of the crown. Lianas also drape over the "
         "crown edge, hang in curtains or blanket the crown continuously. 0 = the crown is "
         "uniform with no such patches.")},
    # its final values are kept, but off ("Stays" unticked): one 'gone' answer is
    # a poor guide to death (a bare living crown, a blurred image); 'dead' is
    # computed from 'crown present' instead
    {"name": "crown status", "kind": KIND_CHOICE, "use": True, "choices": CROWN_STATUS,
     "permanent_values": ["dead snag", "gone"], "permanent": False,
     "description": (
         "The state of the TRACKED crown (the one in the reference image) on the current image. "
         "Look at the same place and compare it with the reference. "
         "leafy: the crown is there and carries its own green leaves (fully or partly). "
         "leafless (fine twigs intact): the crown is still there at canopy height with its full "
         "extent and a dense network of FINE twigs and small branches, but few or no leaves -- a "
         "deciduous tree in the dry season, ALIVE. "
         "dying: the crown is there but its foliage is mostly brown, orange or grey-brown at once. "
         "dead snag: only COARSE bare limbs remain, the fine twigs are gone, the branches look "
         "broken or white/grey, and the crown is smaller or ragged compared with the reference. "
         "gone: the crown is no longer there -- the outline now shows a dark gap, shadow, the "
         "understorey or ground, lower vegetation, palms, or the crowns of neighbouring trees "
         "filling the space with a different texture than the reference crown. "
         "DEEP SHADOW is evidence, not missing data: the tracked tree is a canopy tree that was sunlit "
         "in the reference, so if the outline is now mostly dark shadow with little or no crown at "
         "canopy height, you are looking down into the gap it left -- answer gone (or dead snag if "
         "bare coarse limbs remain), not leafless. "
         "Green leaves inside the outline that belong to neighbours do NOT make the crown leafy. "
         "A bare crown with intact fine twigs is NOT dead.")},
    {"name": "gap", "kind": KIND_BOOL, "choices": ["no", "yes"], "use": True,
     "description": (
         "Yes if a canopy gap now occupies a large part of the outline where the "
         "sunlit reference crown was: deep dark shadow, the understorey or ground, or much "
         "lower vegetation. A mostly dark outline over a crown that was sunlit and at canopy "
         "height in the reference IS a gap.")},
    {"name": "fine twigs", "kind": KIND_BOOL, "choices": ["no", "yes"], "use": True,
     "description": (
         "Yes if a dense network of fine twigs is visible where the crown has no "
         "leaves (the mark of a living leafless crown). No if only coarse limbs, or "
         "if the crown is leafy (nothing bare to judge).")},
    # Leaf age is COMPUTED, not asked: the model only says whether the crown
    # flushed since the previous image and how old the new leaves look; CanoPie
    # counts the days from that flush. Asked to add up days itself, Haiku gave
    # ages on leafless dates, started counting with no flush seen and carried
    # ages through leafless spells (BCI orthomosaics 2014-2025, 2026-11-28).
    {"name": "new flush", "kind": KIND_BOOL, "choices": ["no", "yes"], "use": True,
     "description": (
         "Yes if the TRACKED crown has put out a new flush of leaves since the PREVIOUS image: it "
         "was leafless (or nearly) on the previous image and now carries leaves, or it now shows "
         "new pale, lime, bronze or red-tinged leaves over much of the crown that were not there "
         "on the previous image. No when the foliage is the same mature foliage as before, when "
         "the crown is leafless, dead or gone now, and when there is no previous image.")},
    {"name": "new leaf age", "kind": KIND_NUMBER, "min": 0, "max": 120, "share": False, "use": True,
     "nullable": True, "unit": "days",
     "description": (
         "Only when `new flush` is yes: how old the new leaves look, in days -- a few days for "
         "small, pale leaves just emerging, two to six weeks for full-size leaves still lighter "
         "than mature foliage. It can never be more than the days since the previous image. "
         "Leave it EMPTY (null) when there is no new flush.")},
    {"name": "leaf age", "kind": KIND_NUMBER, "min": 0, "max": 1460, "share": False, "use": True,
     "nullable": True, "unit": "days", "compute": "days_since_flush",
     "flush_field": "new flush", "age_field": "new leaf age",
     "description": (
         "Computed by CanoPie, not asked from the model: the days since the crown's last flush of "
         "new leaves (from 'new flush' and 'new leaf age'), counted from image to image. Empty "
         "until a flush has been seen, while the crown is leafless, dead or gone, and after a gap "
         "of more than a year between images.")},
    {"name": "same crown", "kind": KIND_BOOL, "choices": ["no", "yes"], "use": True,
     "description": (
         "Yes if the outline on the CURRENT image sits on the same tree as on the reference: the "
         "same crown in the same place, recognisable by its shape, texture and position among its "
         "neighbours, even when its leaves or colour have changed with the season. No if the "
         "outline sits on a neighbouring crown, on a gap or on a part of the canopy that was not "
         "the reference crown -- the outline is misplaced on this image. If the tracked tree has "
         "died or fallen, judge the position by the neighbouring crowns and landmarks around the "
         "outline: yes if the outline is still where the tracked tree stood.")},
]

#: Extra fields the dialog offers under "Add field".
#: (The asked "dead" yes/no that was here is now the built-in computed "dead":
#: a saved project's "dead" field is upgraded to it.)
PRESET_FIELDS = [
    {"name": "phenophase", "kind": KIND_CHOICE, "use": True,
     "choices": ["leafless", "flushing", "mature", "senescing"],
     "description": (
         "The crown's leaf stage. leafless: few or no leaves. flushing: many new leaves, often "
         "paler, reddish or bronze. mature: full, dark-green foliage. senescing: leaves "
         "yellowing, browning or thinning before they drop.")},
    {"name": "new leaf cover", "kind": KIND_NUMBER, "min": 0, "max": 100, "use": True,
     "description": "Percent of the crown covered by young, recently flushed leaves "
                    "(paler, lime, reddish or bronze compared with mature foliage)."},
    {"name": "crown broken", "kind": KIND_BOOL, "choices": ["no", "yes"], "use": True,
     "description": "Yes if a major part of the crown has broken off or collapsed since "
                    "the previous image, or large dead limbs are visible."},
    {"name": "epiphyte cover", "kind": KIND_NUMBER, "min": 0, "max": 100, "use": True,
     "description": "Percent of the crown covered by epiphytes (bromeliads, ferns, orchids "
                    "growing on branches)."},
]


def wire_key(name, taken=()):
    """A JSON key the API accepts (^[a-zA-Z0-9_.-]{1,64}$), unique among ``taken``."""
    k = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(name).strip()).strip("_")[:60] or "field"
    base, i = k, 2
    while k in taken:
        k = "%s_%d" % (base[:56], i)
        i += 1
    return k


_SHARE_WORDS = ("leaf", "flow", "fruit", "lian")
#: a cover with one of these words overlaps the others (a total, or a part of the
#: leaf cover), so it is not one more share of the crown surface
_NOT_SHARE_WORDS = ("new", "total", "young", "old", "mature", "all", "sum")


def default_share(name):
    """Whether a numeric field named like the built-in covers is a share of the
    crown surface (a saved project from before the flag existed has none)."""
    n = str(name).lower()
    return any(w in n for w in _SHARE_WORDS) and "new" not in n and \
        not any(w in n.split() for w in _NOT_SHARE_WORDS)


_PERMANENT_WORDS = ("dead", "mortal")


def default_permanent(name):
    """Whether a yes/no field named like 'dead' stays yes once seen."""
    n = str(name).lower()
    return any(w in n for w in _PERMANENT_WORDS)


def normalise_field(f):
    """A field spec with every key filled in; raises ValueError if unusable."""
    f = dict(f)
    f["name"] = str(f.get("name") or "").strip()
    if not f["name"]:
        raise ValueError("a field needs a name")
    f["kind"] = f.get("kind") if f.get("kind") in KINDS else KIND_NUMBER
    f["description"] = str(f.get("description") or "").strip()
    f["use"] = bool(f.get("use", True))
    f["remind_last"] = bool(f.get("remind_last", False))
    f["no_history"] = bool(f.get("no_history", False))
    f["alone"] = bool(f.get("alone", False))
    # a field CanoPie computes from the model's answers (never asked)
    f["compute"] = str(f.get("compute") or "").strip()
    if f["compute"] and f["compute"] not in COMPUTED:
        raise ValueError("'%s': unknown computation '%s'" % (f["name"], f["compute"]))
    if f["compute"] and f["kind"] != COMPUTED[f["compute"]]:
        raise ValueError("'%s': the computation '%s' needs a %s field" % (
            f["name"], f["compute"], {KIND_NUMBER: "number", KIND_BOOL: "yes/no",
                                      KIND_CHOICE: "categories"}[COMPUTED[f["compute"]]]))
    if f["compute"]:
        f["remind_last"] = False
    if f["kind"] == KIND_NUMBER:
        lo, hi = float(f.get("min", 0) or 0), float(f.get("max", 100) if f.get("max") is not None else 100)
        if hi <= lo:
            raise ValueError("'%s': the maximum must be above the minimum" % f["name"])
        f["min"], f["max"] = lo, hi
        f["share"] = bool(f["share"]) if "share" in f else default_share(f["name"])
        f["permanent"] = False
        f["nullable"] = bool(f.get("nullable", False)) or bool(f["compute"])
        if f["compute"]:
            f["share"] = False
            f["remind_last"] = False
        f["unit"] = str(f.get("unit") or "").strip()
        f["since_text"] = str(f.get("since_text") or "").strip()
    else:
        ch = [str(c).strip() for c in (f.get("choices") or []) if str(c).strip()]
        if f["kind"] == KIND_BOOL:
            ch = (ch + ["no", "yes"])[:2] if len(ch) < 2 else ch[:2]
        elif len(ch) < 2:
            raise ValueError("'%s' needs at least two categories" % f["name"])
        f["choices"] = ch
        if f["kind"] == KIND_BOOL:
            f["permanent"] = bool(f["permanent"]) if "permanent" in f else default_permanent(f["name"])
        else:
            # categories: the final answers (a tree that is gone stays gone), on
            # unless 'permanent' was switched off
            pv = [str(c).strip() for c in (f.get("permanent_values") or [])]
            f["permanent_values"] = [c for c in pv if c in ch]
            f["permanent"] = bool(f["permanent_values"]) and bool(f.get("permanent", True))
    return f


class Rubric:
    """What Claude is asked: the fields in use, and the imagery description."""

    def __init__(self, fields=None, site=DEFAULT_SITE, matched=False, observe=True, focused=False):
        used = [normalise_field(f) for f in (DEFAULT_FIELDS if fields is None else fields)]
        used = [f for f in used if f["use"]]
        taken = {"confidence", "note", "observations"}
        for f in used:
            f["key"] = wire_key(f["name"], taken)
            taken.add(f["key"])
        self.fields = used
        self.site = (site or DEFAULT_SITE).strip()
        self.matched = bool(matched)
        # Observations first: the model writes what it sees BEFORE the answers
        # (the tool's first field), instead of a note after them. With the note
        # last, Haiku committed to an answer its own note then contradicted
        # ("leafy", note: the green "looks mostly like neighbouring crowns").
        self.observe = bool(observe)
        # Fields asked ALONE ('alone'): a second, short call with only the
        # reference and the current image. 'crown present' inside the full call
        # (previous image, earlier answer, eleven other fields) came back
        # 'partly' for ten years on trees that had died; asked alone it was 'no'
        # (BCI, 55 crowns: 5 of 8 dead trees found with it in the full call,
        # 7 of 8 asked alone, 2026-11-29).
        self.focused = bool(focused)
        alone = [f for f in used if f.get("alone") and not f.get("compute")]
        self.focus = None
        if alone and not self.focused:
            self.focus = Rubric([dict(f, alone=False) for f in alone], self.site, self.matched,
                                observe=True, focused=True)
            for f, g in zip(alone, self.focus.fields):
                g["key"] = f["key"]
        names = {f["name"] for f in used}
        for f in used:
            for k in ("from_field", "dead_field"):
                src = f.get(k)
                if f.get("compute") and src and src not in names:
                    raise ValueError("'%s' is computed from '%s': tick that field too." % (f["name"], src))

    def model_fields(self):
        """The fields the model answers in this call (computed ones are left
        out of the prompt, and those asked alone go to ``self.focus``)."""
        return [f for f in self.fields if not f.get("compute") and not f.get("alone")]

    def alone_fields(self):
        return [f for f in self.fields if f.get("alone") and not f.get("compute")]

    def computed_fields(self):
        return [f for f in self.fields if f.get("compute")]

    def share_fields(self):
        return [f for f in self.model_fields() if f["kind"] == KIND_NUMBER and f.get("share")]

    def permanent_fields(self):
        """Yes/no fields whose yes stays (asked or computed, as 'dead'), and
        category fields with final values."""
        return [f for f in self.fields if f.get("permanent") and
                (f["kind"] == KIND_BOOL or (f["kind"] == KIND_CHOICE and f.get("permanent_values")))]

    @staticmethod
    def is_final(f, v):
        """Is ``v`` a final answer of the permanent field ``f`` (dead, gone)?"""
        if f["kind"] == KIND_BOOL:
            return v is True
        return v is not None and v in (f.get("permanent_values") or ())

    def final_fields(self, res):
        """The permanent fields whose answer in ``res`` is final."""
        if not res:
            return []
        return [f for f in self.permanent_fields() if self.is_final(f, res.get(f["name"]))]

    def remind_fields(self):
        return [f for f in self.model_fields() if f.get("remind_last")]

    def derive(self, res, state, when, ref=None):
        """Fill the computed fields of ``res`` (one tree's answer for the image
        taken ``when``, (y, m, d)), carrying ``state`` (a dict kept per tree,
        images given in date order) from image to image. Death first: the
        leaf age stops on a dead crown. ``ref`` names the image (any value):
        take_backfill hands it back for the image a death goes back to."""
        rank = {"crown_lost": 0, "days_dead": 1}
        for f in sorted(self.computed_fields(), key=lambda g: rank.get(g["compute"], 2)):
            if f["compute"] == "days_since_flush":
                v = _days_since_flush(self, f, res, state.setdefault(f["name"], {}), when)
                res[f["name"]] = None if v is None else max(f["min"], min(f["max"], float(v)))
            elif f["compute"] == "crown_lost":
                res[f["name"]] = _crown_lost(f, res, state.setdefault(f["name"], {}), when, ref)
                since = state[f["name"]].get("since")
                if since is not None:
                    res["dead since"] = date_label(since[0]) or None
            elif f["compute"] == "days_dead":
                st = state.get(f.get("dead_field") or "dead") or {}
                v = None
                if st.get("since") is not None:
                    gap = days_between(st["since"][0], when)
                    v = None if gap is None else gap[0]
                res[f["name"]] = None if v is None else max(f["min"], min(f["max"], float(v)))
        return res

    def take_backfill(self, state):
        """After derive(): the earlier images a death just confirmed now
        covers (from the first 'no' of the run up to the image before this
        one), as a list of dicts of the computed values each should now hold,
        each with ``_ref`` the ``ref`` it was derived with; [] when there are
        none. Taken once."""
        out = []
        for f in self.computed_fields():
            if f["compute"] != "crown_lost":
                continue
            st = state.get(f["name"]) or {}
            back = st.pop("backfill", None) or []
            since = st.get("since")
            for when, ref in back:
                upd = {f["name"]: True, "dead since": date_label(since[0]) or None, "_ref": ref}
                for g in self.computed_fields():
                    if g["compute"] == "days_dead" and (g.get("dead_field") or "dead") == f["name"]:
                        gap = days_between(since[0], when)
                        upd[g["name"]] = None if gap is None else float(gap[0])
                    elif g["compute"] == "days_since_flush":
                        upd[g["name"]] = None          # the crown was not there: no leaf age
                out.append(upd)
        return out

    def carry_forward(self, last):
        """The answer for a crown whose tree was already marked dead (a permanent
        yes, or a final category such as 'gone') on an earlier image: it stays
        dead, with no call. None otherwise."""
        dead = self.final_fields(last)
        if not dead:
            return None
        out = {}
        for f in self.fields:
            if f["kind"] == KIND_NUMBER:
                out[f["name"]] = None if f.get("nullable") else \
                    (f["min"] if (f.get("share") or f["min"] == 0) else None)
            elif f["kind"] == KIND_BOOL:
                out[f["name"]] = True if f in dead else last.get(f["name"])
            else:
                out[f["name"]] = last.get(f["name"]) if f in dead else None
        out["confidence"] = last.get("confidence")
        d0 = dead[0]
        what = d0["name"] if d0["kind"] == KIND_BOOL else "%s: %s" % (d0["name"], last.get(d0["name"]))
        out["note"] = "Dead on an earlier image (%s); carried forward without a new analysis." % what
        return out

    @staticmethod
    def format_value(f, v):
        """One answer as text ('45 days', 'gone', the yes/no label)."""
        if f["kind"] == KIND_NUMBER:
            return "%g%s" % (round(v), (" " + f["unit"]) if f.get("unit") else "")
        if f["kind"] == KIND_BOOL:
            return f["choices"][1] if v else f["choices"][0]
        return str(v)

    def remind_text(self, f, value, when, now):
        """The reminder of a field's last recorded value: ``value`` recorded on
        ``when``, the image annotated now taken on ``now`` ((y, m, d) or None).
        For a count of days the value it would have now is added."""
        s = "Last recorded %s: %s" % (f["name"], self.format_value(f, value))
        if when:
            s += " on %s" % date_label(when)
        gap = days_between(when, now)
        if gap is not None:
            n, approx = gap
            about = "about " if approx else ""
            s += ", %s%d days before this image" % (about, n)
            if f["kind"] == KIND_NUMBER and f.get("unit") == "days":
                if n > 365:
                    s += ". That is more than a year earlier, too long to carry it over"
                else:
                    s += ". %s, the %s is now %s%g days" % (
                        f.get("since_text") or "If nothing has changed since", f["name"], about,
                        round(value) + n)
        return s + "."

    def describe(self, res):
        """A previous answer as one line of text for the model."""
        parts = []
        for f in self.model_fields():
            v = res.get(f["name"])
            if v is None or f.get("no_history"):
                continue
            if f["kind"] == KIND_NUMBER:
                parts.append("%s %s" % (f["name"], self.format_value(f, v)))
            elif f["kind"] == KIND_BOOL:
                parts.append("%s: %s" % (f["name"], f["choices"][1] if v else f["choices"][0]))
            else:
                parts.append("%s: %s" % (f["name"], v))
        note = str(res.get("note") or "")[:160]
        return "; ".join(parts) + ((" | note: " + note) if note else "")

    def system_prompt(self):
        if self.focused:
            return self._focused_prompt()
        shares = self.share_fields()
        share_txt = ""
        if len(shares) >= 2:
            share_txt = (
                "The fields %s are shares of the SAME crown surface seen from above, so they are "
                "mutually exclusive and must add up to at most 100 (whatever is left is gaps, "
                "shadow, bare branches or anything else). " % ", ".join("`%s`" % f["key"] for f in shares))
        colour = ("Colours have been roughly normalised between surveys using the area around "
                  "the crown, but some differences can remain. " if self.matched else "")
        where = "`observations`" if self.observe else "`note`"
        first = ("\n\nWrite `observations` FIRST, before any answer: what fills the outline now (one "
                 "crown or several, their size and shape against the reference crown, foliage, bare "
                 "limbs, holes or shadow) and how the crowns just outside it compare with the "
                 "reference. Then answer the fields so that they agree with what you wrote."
                 if self.observe else "")
        return (
            "You annotate individual tree crowns in aerial images. Imagery: %s\n\n"
            "You track ONE tree through a series of images. The yellow outline was drawn around "
            "the tree on the first image, the REFERENCE: that is what the tracked tree looks like. "
            "You may be given the REFERENCE, the PREVIOUS image and the CURRENT image (in that "
            "order), and sometimes the earlier annotation. Annotate the CURRENT image only, and "
            "the TRACKED tree only, never its neighbours: on later dates the tree may have lost "
            "its leaves, died, broken or fallen, and the outline may then also contain foliage of "
            "neighbouring trees, lianas or regrowth, which is not the tracked tree's. The tracked "
            "tree is the MAIN crown the outline was drawn around on the reference (normally the one "
            "filling most of the outline); smaller crowns along its edge are neighbours, even when "
            "they stay green after the tracked tree has died. Compare the "
            "CURRENT crown with the reference to see whether it is still there and in what state. "
            "The earlier annotation is context, not the answer: judge the CURRENT image afresh. "
            "When only the CURRENT image is given there is no series: just annotate the outlined "
            "crown, and do not mention the missing images.\n\n"
            "Surveys differ in exposure and colour balance. %sJudge texture, structure and "
            "gaps rather than absolute colour, and treat a colour cast that also covers the "
            "neighbouring crowns as a difference between surveys, not biology. Report only what "
            "you can see: if the pixel size is too coarse to tell (flowers and fruit often are), "
            "give a low value and say so in %s. `confidence` (0-1) is your overall "
            "certainty in this answer.%s" % (self.site, colour + share_txt, where, first))

    def _focused_prompt(self):
        colour = "colours roughly matched" if self.matched else "colours may differ"
        return (
            "You compare aerial images of the same place, taken on different dates with different "
            "cameras and pixel sizes (%s). Imagery: %s\n\n"
            "On the REFERENCE image the yellow outline was drawn around ONE tree crown, the tracked "
            "tree. The CURRENT image shows the same outline at the same place on a later date. Answer "
            "about the tracked crown only: is it still there?\n\n"
            "First describe what you see in `observations`, then answer so that the answers agree "
            "with what you wrote. Report only what the pixels show; when the image is too coarse to "
            "tell, answer `cannot tell`. `confidence` (0-1) is your overall certainty."
            % (colour, self.site))

    def tool_schema(self):
        props = {}
        if self.observe:
            props["observations"] = {
                "type": "string",
                "description": "Written BEFORE the answers, two or three sentences: what fills the "
                               "outline now (one crown or several, their size and shape against the "
                               "reference crown, foliage, bare limbs, holes or shadow), how the "
                               "crowns just outside it compare with the reference, and anything "
                               "you could not judge."}
        for f in self.model_fields():
            if f["kind"] == KIND_NUMBER:
                props[f["key"]] = {"type": ["number", "null"] if f.get("nullable") else "number",
                                   "minimum": f["min"], "maximum": f["max"],
                                   "description": "%s (scale %g-%g%s)" % (
                                       f["description"], f["min"], f["max"],
                                       "; null = empty" if f.get("nullable") else "")}
            elif f["kind"] == KIND_CHOICE:
                props[f["key"]] = {"type": "string", "enum": list(f["choices"]),
                                   "description": f["description"]}
            else:
                props[f["key"]] = {"type": "boolean", "description": f["description"]}
        props["confidence"] = {"type": "number", "minimum": 0, "maximum": 1}
        if not self.observe:
            props["note"] = {"type": "string",
                             "description": "One short sentence describing the crown and anything "
                                            "you could not judge."}
        if self.focused:
            return {"name": "record_crown",
                    "description": "Record what the outline holds on the current image.",
                    "input_schema": {"type": "object", "properties": props,
                                     "required": list(props), "additionalProperties": False}}
        return {"name": "record_annotation",
                "description": "Record the annotation of the outlined crown.",
                "input_schema": {"type": "object", "properties": props,
                                 "required": list(props), "additionalProperties": False}}

    def clean(self, raw):
        """{field name: value} clamped to the rubric (None = could not use the
        answer), plus 'confidence' (0-1) and 'note'."""
        out = {f["name"]: None for f in self.computed_fields()}     # filled by derive()
        out.update({f["name"]: None for f in self.alone_fields()})   # filled by the second call
        for f in self.model_fields():
            v = raw.get(f["key"])
            if f["kind"] == KIND_NUMBER:
                if v is None or (isinstance(v, str) and v.strip().lower() in ("", "null", "none")):
                    out[f["name"]] = None       # empty: allowed (and kept) for a nullable field
                    continue
                try:
                    out[f["name"]] = max(f["min"], min(f["max"], float(v)))
                except (TypeError, ValueError):
                    out[f["name"]] = None
            elif f["kind"] == KIND_CHOICE:
                out[f["name"]] = v if v in f["choices"] else None
            else:
                out[f["name"]] = _as_bool(v, f)
        try:
            out["confidence"] = max(0.0, min(1.0, float(raw.get("confidence"))))
        except (TypeError, ValueError):
            out["confidence"] = None
        # the observations are the note (what the model saw), kept a bit longer
        out["note"] = str(raw.get("observations") or raw.get("note") or "")[:600 if self.observe else 300]
        # Shares of one surface cannot add up to more than 100: scale them down together.
        shares = [f["name"] for f in self.share_fields() if out.get(f["name"]) is not None]
        total = sum(out[n] for n in shares)
        if total > 100.0:
            k = 100.0 / total
            for n in shares:
                out[n] = out[n] * k
            out["note"] = (out["note"] + " [shares added up to %d%%, scaled to 100%%]" % round(total)).strip()
        return out

    def fingerprint(self):
        return json.dumps([self.system_prompt(), self.tool_schema()], sort_keys=True)


# --- cropping and colour matching -------------------------------------------
def _to_u8(arr):
    arr = np.ascontiguousarray(arr[..., :3])
    if arr.dtype == np.uint8:
        return arr
    a = arr.astype(np.float32)
    lo, hi = np.percentile(a, (1, 99))
    return np.clip((a - lo) / max(hi - lo, 1e-6) * 255.0, 0, 255).astype(np.uint8)


def read_crown(reader, pts, ref_size=None, pad=PAD_FRACTION, context_pad=None,
               max_side=MAX_SIDE):
    """Read the window around a crown.

    Returns a dict: ``rgb`` (uint8, the window read, which is the wider
    ``context_pad`` window when given), ``outline`` (int32 points in ``rgb``
    pixels) and ``box`` (x0, y0, x1, y1 in ``rgb`` pixels of the crop to send,
    bbox + ``pad``). None if the window is empty. ``ref_size`` is the {w, h}
    the points were drawn against; they are scaled to the image's size.
    """
    lv0 = reader._levels[0]
    W, H = int(lv0["width"]), int(lv0["height"])
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if ref_size and ref_size.get("w") and ref_size.get("h"):
        pts = pts * np.array([W / float(ref_size["w"]), H / float(ref_size["h"])])
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    bw, bh = x1 - x0, y1 - y0

    def window(p):
        return (int(max(0, x0 - bw * p)), int(max(0, y0 - bh * p)),
                int(min(W, x1 + bw * p)), int(min(H, y1 + bh * p)))

    sx0, sy0, sx1, sy1 = window(pad)
    rx0, ry0, rx1, ry1 = window(max(pad, context_pad)) if context_pad else (sx0, sy0, sx1, sy1)
    step = max(1, int(np.ceil(max(sx1 - sx0, sy1 - sy0) / float(max_side))))
    # Read from the coarsest pyramid level that is still at least as fine as
    # needed: a big crown on a cm-scale mosaic would otherwise fetch hundreds of
    # full-resolution tiles only to subsample them.
    levels = getattr(reader, "_levels", None) or [lv0]
    level, f = 0, 1.0
    for i, lv in enumerate(levels):
        try:
            fi = W / float(lv["width"])
        except (KeyError, TypeError, ZeroDivisionError):
            continue
        if fi <= step + 1e-6 and fi > f:
            level, f = i, fi
    sub = max(1, int(round(step / f)))
    lx0, ly0 = int(rx0 / f), int(ry0 / f)
    lx1, ly1 = int(np.ceil(rx1 / f)), int(np.ceil(ry1 / f))
    arr = reader.read_window(lx0, ly0, lx1, ly1, bands=[0, 1, 2], level=level, step=sub)
    if arr is None or arr.size == 0:
        return None
    rgb = _to_u8(arr)

    def to_px(x, y):
        return (x / f - lx0) / sub, (y / f - ly0) / sub

    outline = np.stack(to_px(pts[:, 0], pts[:, 1]), axis=1).astype(np.int32)
    bx0, by0 = to_px(sx0, sy0)
    bx1, by1 = to_px(sx1, sy1)
    box = (max(0, int(bx0)), max(0, int(by0)),
           min(rgb.shape[1], int(np.ceil(bx1))), min(rgb.shape[0], int(np.ceil(by1))))
    return {"rgb": rgb, "outline": outline, "box": box}


def enlarge(rgb, min_side=MIN_SIDE, to=None):
    """``rgb`` resized to ``to`` (w, h) when given (area-averaged: a sharp
    reference brought to a coarser image's pixel size), then enlarged (cubic)
    until its longest side is at least ``min_side``."""
    import cv2
    a = rgb
    if to is not None and (a.shape[1], a.shape[0]) != tuple(to):
        a = cv2.resize(a, (int(to[0]), int(to[1])), interpolation=cv2.INTER_AREA)
    h, w = a.shape[:2]
    if min_side and max(h, w) < min_side:
        k = min_side / float(max(h, w))
        a = cv2.resize(a, (max(1, int(round(w * k))), max(1, int(round(h * k)))),
                       interpolation=cv2.INTER_CUBIC)
    return np.ascontiguousarray(a)


def surroundings(crown, max_px=200000):
    """(N, 3) uint8 pixels of the window OUTSIDE the outline, without the
    no-data black of missing tiles. Subsampled to ``max_px``."""
    import cv2
    rgb = crown["rgb"]
    mask = np.ones(rgb.shape[:2], np.uint8)
    cv2.fillPoly(mask, [crown["outline"].reshape(-1, 1, 2)], 0)
    mask &= (rgb.max(axis=2) > 0).astype(np.uint8)
    px = rgb[mask.astype(bool)]
    if len(px) > max_px:
        px = px[np.random.default_rng(0).choice(len(px), max_px, replace=False)]
    return px


def match_luts(src_px, ref_px):
    """Per-channel 256-entry lookup tables mapping the src histogram onto ref's."""
    luts = []
    levels = np.arange(256)
    for c in range(3):
        s = np.bincount(src_px[:, c], minlength=256).astype(np.float64)
        r = np.bincount(ref_px[:, c], minlength=256).astype(np.float64)
        s_cdf = np.cumsum(s) / max(s.sum(), 1)
        r_cdf = np.cumsum(r) / max(r.sum(), 1)
        luts.append(np.clip(np.interp(s_cdf, r_cdf, levels), 0, 255).astype(np.uint8))
    return luts


def apply_luts(rgb, luts):
    out = np.empty_like(rgb)
    for c in range(3):
        out[..., c] = luts[c][rgb[..., c]]
    return out


MIN_CONTEXT_PX = 500


def finish_crop(crown, rgb=None):
    """The crop to send: the ``box`` part of the window, outline drawn."""
    import cv2
    rgb = crown["rgb"] if rgb is None else rgb
    x0, y0, x1, y1 = crown["box"]
    crop = np.ascontiguousarray(rgb[y0:y1, x0:x1].copy())
    outline = crown["outline"] - [x0, y0]
    thick = max(2, int(round(max(crop.shape[:2]) / 300)))
    cv2.polylines(crop, [outline.reshape(-1, 1, 2)], True, OUTLINE_RGB, thick, cv2.LINE_AA)
    return crop


def crop_crown(reader, pts, ref_size=None, pad=PAD_FRACTION, max_side=MAX_SIDE):
    """RGB crop with the outline drawn, no colour matching (None if empty)."""
    c = read_crown(reader, pts, ref_size, pad, None, max_side)
    return None if c is None else finish_crop(c)


def jpeg_bytes(rgb, quality=88):
    import cv2
    ok, buf = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()


# --- the API call -----------------------------------------------------------
# Plain HTTPS through `requests` (already a CanoPie dependency): no extra SDK to
# install, and no long-path trouble with the SDK's thousands of files on Windows.
API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"


def make_client(api_key=None):
    """A requests.Session that carries the key as ``.api_key``."""
    import requests
    key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError("Enter an API key, or set the ANTHROPIC_API_KEY environment variable.")
    s = requests.Session()
    s.api_key = key
    return s


def _cache_key(context, current_jpg, model, rubric, history):
    h = hashlib.sha256()
    h.update(("v%d|%s|" % (RUBRIC_VERSION, model)).encode())
    h.update(rubric.fingerprint().encode())
    h.update((history or "").encode())
    for label, j in list(context) + [("current", current_jpg)]:
        h.update(label.encode())
        h.update(hashlib.sha256(j).digest())
    return h.hexdigest()


class CliClient:
    """Backend that runs the Claude Code CLI (``claude -p``) on the user's own
    Claude login (Pro/Max), so no API key or API billing is needed. Slower per
    crop (one process each) and it counts against the plan's usage limits."""

    def __init__(self, cli_path):
        self.cli_path = cli_path


def find_claude_cli():
    """Path to the Claude Code executable, or None."""
    import shutil
    env = os.environ.get("CLAUDE_CLI")
    if env and os.path.isfile(env):
        return env
    p = shutil.which("claude")
    if p:
        return p
    home = os.path.expanduser("~")
    cands = glob.glob(os.path.join(os.environ.get("LOCALAPPDATA", ""), "Claude-Data", "*",
                                   "claude-code", "*", "*", "claude.exe"))
    cands += [os.path.join(home, ".local", "bin", n) for n in ("claude.exe", "claude")]
    cands = [c for c in cands if os.path.isfile(c)]
    return max(cands, key=os.path.getmtime) if cands else None


def make_backend(backend="auto", api_key=None):
    """'api' -> requests session with the key; 'claude-cli' -> CliClient;
    'auto' -> the API when a key is given or set, else the CLI."""
    if backend == "auto":
        backend = "api" if (api_key or os.environ.get("ANTHROPIC_API_KEY")) else "claude-cli"
    if backend == "api":
        return make_client(api_key)
    cli = find_claude_cli()
    if not cli:
        raise RuntimeError("Claude Code was not found. Install it, set CLAUDE_CLI to its path, "
                           "or use an API key instead.")
    return CliClient(cli)


_CLI_PATH_HINT = ["claude"]


_USAGE_KEYS = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")


def _usage_stats(usage, stats):
    """The token counts of an API/CLI ``usage`` block into ``stats``."""
    if stats is None or not isinstance(usage, dict):
        return
    for k in _USAGE_KEYS:
        try:
            stats[k] = int(usage.get(k) or 0)
        except (TypeError, ValueError):
            stats[k] = 0
    stats["input_tokens_total"] = (stats["input_tokens"] + stats["cache_creation_input_tokens"]
                                   + stats["cache_read_input_tokens"])


def read_cli_output(stdout, stats=None):
    """What ``claude -p --output-format json`` printed, as a dict. SystemExit when it is not signed
    in, RuntimeError for any other error it reports."""
    data = json.loads(stdout)
    if stats is not None and isinstance(data, dict):
        _usage_stats(data.get("usage"), stats)
        for src, dst in (("total_cost_usd", "cost_usd"), ("duration_ms", "duration_ms"),
                         ("duration_api_ms", "duration_api_ms"), ("num_turns", "num_turns")):
            if data.get(src) is not None:
                stats[dst] = data[src]
    if data.get("is_error"):
        msg = str(data.get("result") or "claude -p failed")
        if "authenticate" in msg.lower() or "login" in msg.lower():
            raise SystemExit(
                "Claude Code is not signed in (%s).\nOpen Modules > Claude connection and press "
                "Sign in, then try again. Or run this once in a terminal:\n  & \"%s\" auth login"
                % (msg[:200], _CLI_PATH_HINT[0]))
        raise RuntimeError(msg[:300])
    return data


def _parse_cli_output(stdout, stats=None):
    data = read_cli_output(stdout, stats)
    so = data.get("structured_output")
    if isinstance(so, dict):
        return so
    text = (data.get("result") or "").strip()
    return json.loads(text[text.find("{"): text.rfind("}") + 1])


def _annotate_via_cli(client, current_jpg, context, model, rubric, history=None, current_date="",
                      stats=None):
    import subprocess
    import tempfile
    _CLI_PATH_HINT[0] = client.cli_path
    with tempfile.TemporaryDirectory(prefix="canopie_crown_") as td:
        lines = []
        for i, (label, jpg) in enumerate(context):
            pp = os.path.join(td, "context%d.jpg" % (i + 1))
            with open(pp, "wb") as fh:
                fh.write(jpg)
            lines.append("%s %s" % (label, pp))
        cp = os.path.join(td, "current.jpg")
        with open(cp, "wb") as fh:
            fh.write(current_jpg)
        lines.append("CURRENT image of the tracked tree%s (annotate this one): %s" % (_on(current_date), cp))
        if history:
            lines.append(history)
        prompt = ("Read the image file(s) below with the Read tool, in the order given, then "
                  "answer using the required JSON schema.\n" + "\n".join(lines))
        cmd = [client.cli_path, "-p", "--output-format", "json",
               "--json-schema", json.dumps(rubric.tool_schema()["input_schema"]),
               "--tools", "Read", "--allowedTools", "Read", "--add-dir", td,
               "--no-session-persistence", "--model", model,
               "--system-prompt", rubric.system_prompt()]
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True,
                              encoding="utf-8", cwd=td, timeout=240, creationflags=flags)
        if proc.returncode != 0 and not proc.stdout.strip():
            raise RuntimeError("claude -p exit %d: %s" % (proc.returncode, proc.stderr[:300]))
        return rubric.clean(_parse_cli_output(proc.stdout, stats))


def annotate_crown(client, current_jpg, context=None, model=MODEL,
                   cache_dir=None, retries=4, rubric=None, history=None, current_date="",
                   stats=None):
    """Annotate one crown. ``client`` comes from make_backend() / make_client().
    ``context``: [(label, jpg)] shown before the current crop (the reference and
    previous images); ``history``: the earlier annotation as text.
    ``stats``: a dict filled with ``seconds`` (wall time of the call, retries
    included), ``from_cache``, ``attempts``, ``backend`` and the tokens used
    (``input_tokens``, ``output_tokens``, the cache counts and
    ``input_tokens_total``; 0 for a cached answer), plus ``cost_usd`` and the
    CLI's durations when the Claude Code CLI reports them.
    Returns (result_dict, from_cache)."""
    t0 = time.perf_counter()
    if stats is not None:
        stats.update({"seconds": 0.0, "from_cache": False, "attempts": 0,
                      "backend": "claude-cli" if isinstance(client, CliClient) else "api"})
        _usage_stats({}, stats)

    def took():
        if stats is not None:
            stats["seconds"] = time.perf_counter() - t0
    rubric = rubric or Rubric()
    context = list(context or [])
    key = _cache_key(context, current_jpg, model, rubric, (history or "") + "|" + (current_date or ""))
    cpath = os.path.join(cache_dir, key + ".json") if cache_dir else None
    if cpath and os.path.isfile(cpath):
        with open(cpath, "r", encoding="utf-8") as fh:
            res = json.load(fh)
        if stats is not None:
            stats["from_cache"] = True
        took()
        return res, True

    def img(j):
        return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                            "data": base64.b64encode(j).decode()}}

    content = []
    for label, jpg in context:
        content += [{"type": "text", "text": label}, img(jpg)]
    content += [{"type": "text", "text": "CURRENT image of the tracked tree%s (annotate this one):"
                 % _on(current_date)}, img(current_jpg)]
    if history:
        content.append({"type": "text", "text": history})

    def save(result):
        if cpath:
            os.makedirs(cache_dir, exist_ok=True)
            with open(cpath, "w", encoding="utf-8") as fh:
                json.dump(result, fh)
        return result, False

    try:
        return _call(client, content, context, current_jpg, model, rubric, history, current_date,
                     retries, stats, save)
    finally:
        took()


#: models that refuse a forced tool call (tool_choice "tool"/"any" -> HTTP 400);
#: others are added the first time they refuse
_NO_FORCED_TOOL = {"claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-1", "claude-fable-5-2",
                   "claude-mythos-5-1", "claude-mythos-5-2"}


def _call(client, content, context, current_jpg, model, rubric, history, current_date, retries,
          stats, save):
    """annotate_crown's model call, with retries."""
    last = None
    for attempt in range(retries):
        if stats is not None:
            stats["attempts"] = attempt + 1
        try:
            if isinstance(client, CliClient):
                return save(_annotate_via_cli(client, current_jpg, context, model, rubric, history,
                                              current_date, stats))
            forced = model not in _NO_FORCED_TOOL
            tool = rubric.tool_schema()
            body = {"model": model, "system": rubric.system_prompt(),
                    "tools": [tool],
                    "messages": [{"role": "user", "content": content}]}
            if forced:
                body.update(max_tokens=800, tool_choice={"type": "tool", "name": tool["name"]})
            else:
                # Opus / Sonnet 5.5 and the Fable models reject a forced tool call
                # (HTTP 400): the model is told to call the tool instead, and its
                # thinking (always on there) needs room inside max_tokens
                body.update(max_tokens=8000, tool_choice={"type": "auto"})
                body["system"] += ("\n\nAnswer only by calling the %s tool, exactly "
                                   "once, with every field filled in." % tool["name"])
            resp = client.post(
                API_URL,
                headers={"x-api-key": client.api_key, "anthropic-version": API_VERSION,
                         "content-type": "application/json"},
                json=body, timeout=180)
            if forced and resp.status_code == 400 and "tool_choice" in resp.text:
                _NO_FORCED_TOOL.add(model)     # learnt once per model, then asked without forcing
                last = RuntimeError("HTTP 400: %s" % resp.text[:300])
                continue
            if resp.status_code in (401, 403):
                raise SystemExit(
                    "The API rejected the key (HTTP %d). Check the key, or use your Claude "
                    "login instead." % resp.status_code)
            if resp.status_code == 404:
                raise SystemExit("Unknown model '%s' (HTTP 404)." % model)
            if resp.status_code != 200:
                raise RuntimeError("HTTP %d: %s" % (resp.status_code, resp.text[:300]))
            data = resp.json()
            block = next(b for b in data["content"] if b.get("type") == "tool_use")
            _usage_stats(data.get("usage"), stats)
            return save(rubric.clean(block["input"]))
        except Exception as exc:          # rate limit, overload, network, bad JSON
            last = exc
            time.sleep(2 ** attempt)
    raise RuntimeError("annotation failed after %d tries: %s" % (retries, last))


# --- opening images ------------------------------------------------------------
class ArrayReader:
    """The slice of the raster_reader API that read_crown uses, over an array."""

    def __init__(self, rgb):
        self.rgb = rgb
        self._levels = [{"width": rgb.shape[1], "height": rgb.shape[0]}]

    def read_window(self, x0, y0, x1, y1, bands=None, level=0, step=1):
        return self.rgb[y0:y1:step, x0:x1:step, :3]


def open_image(path):
    """A reader for read_crown(): CanoPie's tiled/remote reader when the file
    is windowable, otherwise the whole picture decoded into memory. None if
    neither works."""
    try:
        from . import raster_reader as rr
        r = rr.open_reader(path)
        if r is not None:
            return r
    except Exception:
        logging.debug("open_reader failed for %s", path, exc_info=True)
    try:
        import cv2
        buf = np.fromfile(str(path), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is not None:
            return ArrayReader(np.ascontiguousarray(img[..., ::-1]))
    except Exception:
        logging.debug("cv2 decode failed for %s", path, exc_info=True)
    return None


_MONTHS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7, "aug": 8,
           "sep": 9, "oct": 10, "nov": 11, "dec": 12}


def parse_date(name):
    """(year, month, day) read from an image name, or None.

    Understands 2021_03_25 / 2021-03-25 / 20210325, 'February_2025' / '2025_Feb',
    and a bare year (taken as mid-year). Month or day it cannot read is 0."""
    s = os.path.splitext(os.path.basename(str(name)))[0]
    m = re.search(r"(?<!\d)((?:19|20)\d{2})[-_.]?(0[1-9]|1[0-2])[-_.]?(0[1-9]|[12]\d|3[01])(?!\d)", s)
    if m:
        return int(m.group(1)), int(m.group(2)), int(m.group(3))
    m = re.search(r"(?<!\d)(0[1-9]|[12]\d|3[01])[-_.](0[1-9]|1[0-2])[-_.]((?:19|20)\d{2})(?!\d)", s)
    if m:                                   # 21_07_2022 (day first)
        return int(m.group(3)), int(m.group(2)), int(m.group(1))
    m = re.search(r"([A-Za-z]{3,9})[-_ ]*(0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?[-_ ,]*((?:19|20)\d{2})(?!\d)", s)
    if m and m.group(1).lower()[:3] in _MONTHS:          # February_26th_2023
        return int(m.group(3)), _MONTHS[m.group(1).lower()[:3]], int(m.group(2))
    m = re.search(r"([A-Za-z]{3,9})[-_ ]*((?:19|20)\d{2})(?!\d)|((?:19|20)\d{2})[-_ ]*([A-Za-z]{3,9})", s)
    if m:
        word = (m.group(1) or m.group(4) or "").lower()[:3]
        year = int(m.group(2) or m.group(3))
        if word in _MONTHS:
            return year, _MONTHS[word], 0
    m = re.search(r"(?<![A-Za-z0-9])((?:19|20)\d{2})(?![0-9])", s)
    if m:                                   # a bare year, not glued to letters (Temp1900)
        return int(m.group(1)), 0, 0
    return None


def parse_months(text):
    """Set of month numbers from '5-11', 'May-Nov', '12-4' (wraps), '5,6,7'.
    Empty set when blank or unreadable."""
    out = set()
    for part in re.split(r"[,;]+", str(text or "")):
        part = part.strip().lower()
        if not part:
            continue
        ends = [e.strip() for e in re.split(r"\s*(?:-|–|to)\s*", part) if e.strip()]

        def month(t):
            if t.isdigit() and 1 <= int(t) <= 12:
                return int(t)
            return _MONTHS.get(t[:3])
        ms = [month(e) for e in ends]
        if not ms or any(m is None for m in ms):
            continue
        if len(ms) == 1:
            out.add(ms[0])
        else:
            a, b = ms[0], ms[-1]
            m = a
            while True:
                out.add(m)
                if m == b:
                    break
                m = m % 12 + 1
    return out


def series_death(values, dates, threshold=30.0, relative=0.4, min_images=2, wet_months=None):
    """When did a tree die, judging by its leaf-cover series?

    ``values``: leaf cover per image in time order (None = no value);
    ``dates``: (y, m, d) or None per image. An image is LOW when its leaf cover
    is <= ``threshold``, or <= ``relative`` x the tree's best earlier value
    (the drop matters more than the number, which neighbours' foliage inside
    the outline inflates). The tree counts as dead from the first image after
    which EVERY image is low, if that run has at least ``min_images`` images
    and -- when ``wet_months`` is given -- at least one of them falls in the
    wet season (a deciduous tree is bare only in the dry season; a dead one
    stays bare in the rains). Returns (index or None, reason).
    """
    pts = [(i, float(v)) for i, v in enumerate(values) if v is not None]
    if len(pts) < 2:
        return None, "fewer than two images with a value"
    low = []
    best = None
    for i, v in pts:
        is_low = v <= threshold or (best is not None and best > 0 and v <= relative * best)
        low.append((i, v, is_low))
        best = v if best is None else max(best, v)
    start = None
    for k in range(len(low) - 1, -1, -1):
        if not low[k][2]:
            break
        start = k
    if start is None:
        return None, "leaf cover is not low on the last image"
    run = low[start:]
    if start == 0:
        return None, "leaf cover was never high (no living reference state)"
    if len(run) < max(1, int(min_images)):
        return None, "low on only %d image(s) at the end (need %d)" % (len(run), min_images)
    if wet_months:
        wet = [i for i, _v, _l in run if dates[i] and dates[i][1] in wet_months]
        if not wet:
            return None, "low only in the dry season so far (could be deciduous); needs a wet-season image"
    first = run[0][0]
    return first, "leaf cover low on all %d images from here on" % len(run)


def date_label(d):
    if not d:
        return ""
    y, mo, da = d
    return "%04d" % y + ("-%02d" % mo if mo else "") + ("-%02d" % da if da else "")


def _as_bool(v, f=None):
    """A yes/no answer: true/false, or written out ('yes', 'true', '1', the
    field's own labels such as 'dead'). Haiku sometimes answers a boolean
    field in words: every yes/no came back empty on ~15 % of its answers
    (BCI orthomosaics, 2026-11-28). None when it cannot be read."""
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    if isinstance(v, str):
        t = v.strip().lower()
        no, yes = ((f or {}).get("choices") or ["no", "yes"])[:2]
        if t in ("true", "yes", "y", "1", str(yes).lower()):
            return True
        if t in ("false", "no", "n", "0", str(no).lower()):
            return False
    return None


#: computations a field can ask for (``compute``), and the kind of field each fills
COMPUTED = {"days_since_flush": KIND_NUMBER, "crown_lost": KIND_BOOL, "days_dead": KIND_NUMBER}
#: the 'crown present' answers that mean the crown is not there
LOST_VALUES = ("no",)
#: the 'image quality' answers whose image the death rule skips
UNUSABLE = ("unusable",)
#: the answers that keep a run of doubt going (the death is dated from its first 'no')
DOUBTFUL_VALUES = ("no", "partly", "cannot tell")
#: leaf cover at or under this (%) counts as leafless when there is no crown status
LEAFLESS_COVER = 10.0
#: a longer gap between images (days) and the leaf age is not carried over
MAX_CARRY_DAYS = 365


def _as_date(d):
    import datetime
    if not d or not d[0] or not d[1]:
        return None
    try:
        return datetime.date(int(d[0]), int(d[1]), int(d[2]) or 15)
    except ValueError:
        return None


def _days_since_flush(rubric, f, res, st, when):
    """Leaf age (days since the last flush) of one tree on the image taken
    ``when``, from the model's 'new flush' / 'new leaf age' answers and the
    crown's state; ``st`` carries the flush date from image to image.

    Leafless (crown status leafless, or leaf cover <= LEAFLESS_COVER), dead or
    gone: empty, and the count stops. A flush (the model says so, or the crown
    was leafless on the previous image and has leaves now): the age of the new
    leaves -- the model's estimate, else half the days since the leafless image
    (at most 30). Otherwise the days since the flush, while images are at most
    MAX_CARRY_DAYS apart; empty before any flush has been seen."""
    import datetime
    d = _as_date(when)
    if d is None:
        return None                                   # no month: cannot count days
    names = {g["name"]: g for g in rubric.fields}
    status = str(res.get("crown status") or "") if "crown status" in names else ""
    cover = res.get("leaf cover") if "leaf cover" in names else None
    dead = status in ("dead snag", "gone") or res.get("dead") is True
    leafless = status.startswith("leafless") or (
        not status and cover is not None and float(cover) <= LEAFLESS_COVER)
    flush_name, age_name = f.get("flush_field") or "new flush", f.get("age_field") or "new leaf age"
    flushed = res.get(flush_name) is True
    last = st.get("last")
    gap = (d - last).days if last is not None else None
    if gap is not None and gap < 0:
        return None                                   # out of date order: leave the state alone
    prev_leafless = st.get("leafless_on")
    st["last"] = d
    if dead or leafless:
        st["flush"] = None
        st["leafless_on"] = None if dead else d
        return None
    implied = prev_leafless is not None and gap is not None
    st["leafless_on"] = None
    if flushed or implied:
        age = res.get(age_name)
        if age is None:
            since = (d - prev_leafless).days if prev_leafless is not None else None
            age = min(30.0, since / 2.0) if since is not None else 15.0
        age = float(int(float(age) + 0.5))           # whole days
        if gap is not None:
            age = min(age, float(gap))                # never older than the previous image
        st["flush"] = d - datetime.timedelta(days=age)
        return age
    if st.get("flush") is None or gap is None or gap > MAX_CARRY_DAYS:
        st["flush"] = None
        return None
    return float((d - st["flush"]).days)


def _crown_lost(f, res, st, when, ref=None):
    """Is the tree dead on this image? Confirmed by two images in a row whose
    ``from_field`` answer is in LOST_VALUES ('crown present': no), and dead for
    good after that. The death is then dated from the first 'no' of the
    unbroken run of doubtful answers (no, partly, cannot tell) that ends in
    that pair: Haiku often alternates 'no' and 'partly' on a standing snag for
    a year or two before two 'no' come in a row (BCI, 2026-11-29: median date
    error 661 days from the pair, 266 days from the run's first 'no', with the
    same 7 of 8 dead trees found and no false alarm).

    ``st`` carries from image to image: ``pending`` (a first 'no', not yet
    confirmed), ``run`` ([(when, ref, answer)] of the current doubtful run),
    ``since`` ((when, ref) of the first missing image) and ``backfill`` (the
    earlier images of the run the death now covers, [(when, ref)]; read with
    Rubric.take_backfill). 'yes' or an empty answer ends the run; any answer
    but 'no' ends the pair. An image flagged unusable ('image quality') is
    skipped: it neither breaks nor counts."""
    if st.get("since") is not None:
        return True
    if res.get(f.get("quality_field") or "image quality") in UNUSABLE:
        return None
    v = res.get(f.get("from_field") or "crown present")
    run = st.setdefault("run", [])
    if v is None or v not in DOUBTFUL_VALUES:
        run[:] = []
        st["pending"] = None
        return None if v is None else False
    run.append((when, ref, v))
    if v in LOST_VALUES:
        if st.get("pending") is not None:
            first = next(k for k, r in enumerate(run) if r[2] in LOST_VALUES)
            st["since"] = run[first][:2]
            st["backfill"] = [r[:2] for r in run[first:-1]]
            st["pending"], run[:] = None, []
            return True
        st["pending"] = (when, ref)
        return False
    st["pending"] = None
    return False


def days_between(a, b):
    """(days from date ``a`` to date ``b``, approximate) for two (y, m, d), or
    None when either has no month or ``b`` is before ``a``. A missing day is
    taken as the 15th, and the result is then approximate."""
    import datetime

    def as_date(d):
        if not d or not d[0] or not d[1]:
            return None
        try:
            return datetime.date(int(d[0]), int(d[1]), int(d[2]) or 15)
        except ValueError:
            return None
    da, db = as_date(a), as_date(b)
    if da is None or db is None or db < da:
        return None
    return (db - da).days, not (a[2] and b[2])


def _safe(s, n=40):
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(s))[:n]


def _on(date):
    return " (taken %s)" % date if date else ""


REF_COARSE_LABEL = ("The same REFERENCE image brought to the pixel size of the CURRENT image, to "
                    "compare like with like:")


def _context_images(use_previous, use_reference, first, prev, first_date="", prev_date="",
                    ref_coarse=None):
    """[(label, jpg)] shown before the current crop. ``ref_coarse``: the
    reference at the current image's pixel size, shown right after it."""
    ref = first if use_reference else None
    coarse = [(REF_COARSE_LABEL, ref_coarse)] if (ref is not None and ref_coarse is not None) else []
    if ref is not None and prev is not None and ref is prev:
        return [("REFERENCE image of the tracked tree (the first date; it is also the PREVIOUS image)%s:"
                 % _on(first_date), ref)] + coarse
    ctx = []
    if ref is not None and (prev is None or ref is not prev):
        ctx.append(("REFERENCE image of the tracked tree (the first date)%s:" % _on(first_date), ref))
        ctx += coarse
    if use_previous and prev is not None:
        ctx.append(("PREVIOUS image of the tracked tree%s:" % _on(prev_date), prev))
    return ctx


def _takes_kw(fn, name):
    """Does ``fn`` accept the keyword argument ``name``?"""
    import inspect
    try:
        ps = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in ps or any(p.kind == p.VAR_KEYWORD for p in ps.values())


def annotate_jobs(jobs, client, rubric, model=MODEL, cache_dir=None, use_previous=True,
                  match_colours=True, on_result=None, on_log=None, should_stop=None,
                  crops_dir=None, dry_run=False, use_reference=True, use_history=True,
                  keep_dead=True, wet_months=None, raw_provider=None, ref_at_current=True,
                  min_side=MIN_SIDE):
    """Annotate a series of crowns.

    ``jobs``: dicts with ``group`` (the tree), ``filepath``, ``points``,
    ``ref_size``, ``annotate`` (False = only crop it, as the previous image or
    the colour reference of that tree's later dates) and ``order`` (position in
    the series, 0 = first). With ``match_colours`` each crop is matched to the
    same tree on its first image, fitted on the crown's surroundings.
    ``use_reference`` also shows the tree's FIRST image (what the tracked tree
    looks like), ``use_history`` tells the model its answer for the previous
    image, and ``keep_dead`` carries a permanent yes (the tree is dead) forward
    to every later image without a call -- with ``wet_months`` only once the
    death was seen on a wet-season image (a dry-season "dead" may be leaf-off).
    A permanent field is a yes/no whose yes stays, or categories with
    ``permanent_values`` (crown status 'gone'). For a field with
    ``remind_last`` the model is told the tree's last NON-EMPTY value, its date
    and the days since (a date skipped, failed or left empty does not erase
    it). ``on_result(job, result, from_cache)`` is called per annotated crown,
    with ``job["stats"]`` set to the call's stats (see annotate_crown; a
    carried-forward answer has ``carried`` True and no tokens). Returns
    (n_done, n_failed). No Qt here; runs on any thread.

    A job may also be a picture that is not a file: ``raw`` set (a crown
    stitched from raw drone frames, the Annotator's raw frames) is turned into
    ``(rgb, outline points)`` by ``raw_provider(job)``; ``date`` ("2026-02-10")
    then gives its date, which a file name otherwise does.

    Pictures: a crop whose longest side is under ``min_side`` is enlarged
    before it is sent, and with ``ref_at_current`` the reference is also shown
    brought to the current crop's pixel size when the current image is
    coarser, so like is compared with like.

    A computed death ('dead': two 'no' answers in a row for 'crown present')
    is confirmed on the second image; the first one is then handed back again
    through ``on_result`` with ``job["update"]`` True and only the computed
    values (and 'dead since') to write.
    """
    log = on_log or (lambda m: None)
    stop = should_stop or (lambda: False)
    done = failed = 0
    prev, ref_ctx, first, last = {}, {}, {}, {}
    first_arr = {}          # tree -> its reference crop (array, outline drawn, not enlarged)
    seen_job = {}           # (tree, order) -> (job, result, from_cache) of each derived image
    first_date, prev_date, confirmed = {}, {}, {}
    remind = {}             # tree -> {field name: (last non-empty value, its (y, m, d))}
    derived = {}            # tree -> the computed fields' state (leaf age: the flush date)
    call = annotate_crown   # looked up now: a test may stand in for it
    pass_stats = _takes_kw(call, "stats")

    def note_values(g, res, d):
        for f in rubric.remind_fields():
            v = (res or {}).get(f["name"])
            if v is not None and v != "":
                remind.setdefault(g, {})[f["name"]] = (v, d)

    def job_date(j):
        return parse_date(j["date"]) if j.get("date") else parse_date(j["filepath"])

    def confirms(res, d):
        """Does this answer make the death final? (a permanent yes, seen in the
        wet season when wet months are set; `d` the image's (y, m, d))"""
        fin = rubric.final_fields(res)
        if not fin:
            return False
        if not wet_months or any(f.get("compute") for f in fin):
            return True             # a computed death was already seen on two images
        return bool(d and d[1] in wet_months)

    def backfill(g):
        """The image just derived confirmed a death that goes back to earlier
        images: hand those back with the computed values they now hold."""
        for upd in rubric.take_backfill(derived.get(g) or {}):
            key = (g, upd.pop("_ref", None))
            if key not in seen_job:
                continue
            pj, pres, pcached = seen_job[key]
            pres = dict(pres, **upd)
            seen_job[key] = (pj, pres, pcached)
            if on_result:
                on_result(dict(pj, update=True), pres, pcached)
    by_image = {}
    for j in sorted(jobs, key=lambda j: (j["order"], str(j["group"]))):
        by_image.setdefault((j["order"], j["filepath"]), []).append(j)
    for (_, fp), items in by_image.items():
        if stop():
            break
        reader = None
        if any(not j.get("raw") for j in items):
            reader = open_image(fp)
            if reader is None:
                log("cannot open %s" % os.path.basename(str(fp)))
                failed += sum(1 for j in items if j["annotate"] and not j.get("raw"))
                items = [j for j in items if j.get("raw")]
        for j in items:
            if stop():
                break
            g = j["group"]
            jd = job_date(j)
            try:
                if j.get("raw"):
                    # a crown stitched from raw frames: its own picture
                    got = raw_provider(j) if raw_provider is not None else None
                    if got is None:
                        raise RuntimeError("no picture from the raw frames")
                    rgb_raw, pts_raw = got
                    crown = read_crown(ArrayReader(np.ascontiguousarray(rgb_raw)), pts_raw, None,
                                       context_pad=MATCH_PAD if match_colours else None)
                else:
                    crown = read_crown(reader, j["points"], j.get("ref_size"),
                                       context_pad=MATCH_PAD if match_colours else None)
                if crown is None:
                    raise RuntimeError("empty crop")
                rgb = None
                if match_colours:
                    ctx = surroundings(crown)
                    if g not in ref_ctx:
                        if len(ctx) >= MIN_CONTEXT_PX:
                            ref_ctx[g] = ctx          # this tree's first image: the reference
                    elif len(ctx) >= MIN_CONTEXT_PX:
                        rgb = apply_luts(crown["rgb"], match_luts(ctx, ref_ctx[g]))
                crop = finish_crop(crown, rgb)
                jpg = jpeg_bytes(enlarge(crop, min_side))
                if crops_dir:
                    os.makedirs(crops_dir, exist_ok=True)
                    with open(os.path.join(crops_dir, "%s__%d.jpg" % (_safe(g), j["order"])), "wb") as fh:
                        fh.write(jpg)
                if j["annotate"] and not dry_run:
                    carried = None
                    if keep_dead:       # dead (confirmed) earlier, or already set by hand on this one
                        carried = (rubric.carry_forward(last.get(g)) if confirmed.get(g) else None) \
                            or rubric.carry_forward(j.get("known"))
                    if carried is not None:
                        res, cached = carried, True
                        st = {"seconds": 0.0, "from_cache": True, "carried": True, "attempts": 0}
                        _usage_stats({}, st)
                    else:
                        coarse = None
                        ref_arr = first_arr.get(g)
                        if use_reference and ref_at_current and ref_arr is not None and \
                                max(crop.shape[:2]) < 0.8 * max(ref_arr.shape[:2]):
                            coarse = jpeg_bytes(enlarge(ref_arr, min_side, to=(crop.shape[1], crop.shape[0])))
                        ctx = _context_images(use_previous, use_reference, first.get(g), prev.get(g),
                                              first_date.get(g, ""), prev_date.get(g, ""), coarse)
                        lines = []
                        if use_history and last.get(g) is not None:
                            lines.append("Earlier annotation of this tree (previous image): "
                                         + rubric.describe(last[g]))
                        for f in rubric.remind_fields():
                            got_v = remind.get(g, {}).get(f["name"])
                            if got_v is not None:
                                lines.append(rubric.remind_text(f, got_v[0], got_v[1], jd))
                        hist = "\n".join(lines) or None
                        st = {}
                        t0 = time.perf_counter()
                        kw = {"stats": st} if pass_stats else {}
                        res, cached = call(client, jpg, ctx, model, cache_dir, rubric=rubric,
                                           history=hist, current_date=date_label(jd), **kw)
                        if rubric.focus is not None and first.get(g) is not None:
                            # the fields asked alone: reference (and its coarse copy) + current
                            ctx2 = _context_images(False, True, first.get(g), None,
                                                   first_date.get(g, ""), "", coarse)
                            st2 = {}
                            res2, cached2 = call(client, jpg, ctx2, model, cache_dir, rubric=rubric.focus,
                                                 current_date=date_label(jd),
                                                 **({"stats": st2} if pass_stats else {}))
                            res = dict(res)
                            for f in rubric.focus.fields:
                                res[f["name"]] = res2.get(f["name"])
                            if res2.get("note"):
                                res["crown note"] = res2["note"]
                            cached = bool(cached) and bool(cached2)
                            for k, v in st2.items():
                                if isinstance(v, (int, float)) and not isinstance(v, bool) and k != "attempts":
                                    st[k] = (st.get(k) or 0) + v
                        elif rubric.focus is not None:
                            # the tree's first image IS the reference: its crown is there
                            res = dict(res)
                            for f in rubric.focus.fields:
                                if f["kind"] == KIND_CHOICE and "yes" in f["choices"]:
                                    res[f["name"]] = "yes"
                        st.setdefault("seconds", time.perf_counter() - t0)
                        st.setdefault("from_cache", bool(cached))
                    j["stats"] = st
                    res = dict(res)
                    rubric.derive(res, derived.setdefault(g, {}), jd, j["order"])
                    seen_job[(g, j["order"])] = (j, res, cached)
                    backfill(g)
                    last[g] = res
                    note_values(g, res, jd)
                    confirmed[g] = confirmed.get(g) or cached is True and carried is not None \
                        or confirms(res, jd) or rubric.carry_forward(j.get("known")) is not None
                    done += 1
                    if on_result:
                        on_result(j, res, cached)
                elif j.get("known"):
                    last[g] = j["known"]        # filled earlier: still context for the next date
                    note_values(g, j["known"], jd)
                    kres = rubric.derive(dict(j["known"]), derived.setdefault(g, {}), jd, j["order"])
                    seen_job[(g, j["order"])] = (j, kres, True)
                    backfill(g)
                    confirmed[g] = confirmed.get(g) or confirms(kres, jd)
                if g not in first_arr:
                    first_arr[g] = crop
                first.setdefault(g, jpg)
                first_date.setdefault(g, date_label(jd))
                prev[g] = jpg
                prev_date[g] = date_label(jd)
            except SystemExit:
                raise
            except Exception as exc:
                failed += 1
                log("%s / %s: %s" % (g, os.path.basename(str(fp)), exc))
    return done, failed


# --- project plumbing for the CLI (root -> images -> polygon sidecars) ---------
def root_images(project_dir, root):
    with open(os.path.join(project_dir, "project.json"), "r", encoding="utf-8") as fh:
        proj = json.load(fh)
    entry = proj["root_mapping"][str(root)]["folder1"]
    return [os.path.join(entry["dir"], f) for f in entry["files"]]


def polygons_for_image(project_dir, image_path, root):
    """{tree name: polygon sidecar dict} for one image of a root."""
    stem = os.path.splitext(os.path.basename(image_path))[0]
    found = {}
    for fp in glob.glob(os.path.join(project_dir, "polygons", "*_%s_polygons.json" % glob.escape(stem))):
        try:
            with open(fp, "r", encoding="utf-8") as fh:
                d = json.load(fh)
        except Exception:
            continue
        if str(d.get("root")) == str(root) and d.get("type") == "polygon" and d.get("points"):
            found[d.get("name") or os.path.basename(fp)] = d
    return found


def run(project_dir, root, out_dir, images=None, dry_run=False, model=MODEL, log=print,
        backend="auto", match_colours=True):
    images = images or root_images(project_dir, root)
    os.makedirs(out_dir, exist_ok=True)
    jobs = []
    for order, path in enumerate(images):
        for tree, poly in sorted(polygons_for_image(project_dir, path, root).items()):
            jobs.append({"group": tree, "filepath": path, "points": poly["points"],
                         "ref_size": poly.get("image_ref_size"), "order": order, "annotate": True,
                         "image": os.path.splitext(os.path.basename(path))[0]})
    rubric = Rubric(matched=match_colours)
    client = None
    if not dry_run:
        client = make_backend(backend)
        log("backend: %s, model %s" % ("claude-cli (your Claude login)"
                                       if isinstance(client, CliClient) else "API key", model))
    rows = []

    def got(j, res, cached):
        row = dict({"tree": j["group"], "order": j["order"], "image": j["image"]}, **res)
        if j.get("update"):         # a death confirmed by the next image: replace the row
            rows[:] = [r for r in rows if (r["tree"], r["order"]) != (row["tree"], row["order"])]
        rows.append(row)
        log("%s / %s -> %s (%s)" % (j["group"], j["image"][:30],
                                    ", ".join("%s %s" % (k, v) for k, v in res.items() if k != "note"),
                                    "cache" if cached else "model"))

    annotate_jobs(jobs, client, rubric, model, os.path.join(out_dir, "cache"),
                  match_colours=match_colours, on_result=got, on_log=log,
                  crops_dir=out_dir, dry_run=dry_run)
    if rows:
        fields = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
        with open(os.path.join(out_dir, "annotations.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    return rows


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Annotate tree crowns with Claude.")
    ap.add_argument("--project", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true", help="write crops only; nothing is sent")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--no-match", action="store_true", help="do not colour-match the crops")
    ap.add_argument("--backend", choices=["auto", "api", "claude-cli"], default="auto",
                    help="auto: API if ANTHROPIC_API_KEY is set, else your Claude login via `claude -p`")
    ap.add_argument("--order", default=None,
                    help="comma-separated image stems, to override the root's order")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    imgs = root_images(a.project, a.root)
    if a.order:
        by = {os.path.splitext(os.path.basename(p))[0]: p for p in imgs}
        imgs = [by[s.strip()] for s in a.order.split(",")]
    out = a.out or os.path.join(a.project, "crown_annotations_root%s" % a.root)
    run(a.project, a.root, out, imgs, a.dry_run, a.model, backend=a.backend,
        match_colours=not a.no_match)


if __name__ == "__main__":
    main()
