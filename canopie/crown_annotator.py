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
RUBRIC_VERSION = 8
#: bump when the built-in definitions change: saved projects then get the new ones
DEFAULTS_VERSION = 4
MAX_SIDE = 1024          # longest side of a crop sent to the API, pixels
PAD_FRACTION = 0.25      # context around the crown's bounding box, in the crop sent
MATCH_PAD = 0.75         # wider window whose surroundings fit the colour match
OUTLINE_RGB = (255, 235, 0)

KIND_NUMBER = "number"
KIND_CHOICE = "choice"
KIND_BOOL = "yesno"
KINDS = (KIND_NUMBER, KIND_CHOICE, KIND_BOOL)

# --- the rubric ------------------------------------------------------------
DEFAULT_SITE = ("RGB orthophotos from UAV surveys of a tropical forest. The images come "
                "from different surveys and dates.")

#: The built-in fields. ``name`` is the Annotator property the value goes to.
#: For a yes/no field ``choices`` are the labels written for [no, yes].
DEFAULT_FIELDS = [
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
    {"name": "dead", "kind": KIND_BOOL, "choices": ["alive", "dead"], "use": True, "permanent": True,
     "description": (
         "Yes if the TRACKED tree (the one shown in the reference image) is dead on the CURRENT "
         "image. Answer yes when its crown is no longer there: it has gone, fallen or broken "
         "off, or it is a bare grey/white snag, or the outline now holds only the foliage of "
         "neighbouring trees, lianas or regrowth (a different canopy texture, height or crown "
         "shape than the reference crown) with none of the reference crown's own leaves left. "
         "Green foliage inside the outline that belongs to other trees does NOT make the "
         "tracked tree alive: look for the reference crown's own distinctive shape and "
         "texture. Answer no if the crown is still recognisable and carries leaves, or is only "
         "leafless with fine twigs and branch structure intact during a dry season (many "
         "tropical trees are deciduous); then lower your confidence if unsure. A tree that was "
         "dead on the PREVIOUS image is still dead. A whole crown turning brown or orange at "
         "once and then dropping to a bare skeleton is the usual course of a dying tree, and a "
         "bare skeleton in the wet season is dead.")},
]

#: Extra fields the dialog offers under "Add field".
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


def default_share(name):
    """Whether a numeric field named like the built-in covers is a share of the
    crown surface (a saved project from before the flag existed has none)."""
    n = str(name).lower()
    return any(w in n for w in _SHARE_WORDS) and "new" not in n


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
    if f["kind"] == KIND_NUMBER:
        lo, hi = float(f.get("min", 0) or 0), float(f.get("max", 100) if f.get("max") is not None else 100)
        if hi <= lo:
            raise ValueError("'%s': the maximum must be above the minimum" % f["name"])
        f["min"], f["max"] = lo, hi
        f["share"] = bool(f["share"]) if "share" in f else default_share(f["name"])
        f["permanent"] = False
    else:
        ch = [str(c).strip() for c in (f.get("choices") or []) if str(c).strip()]
        if f["kind"] == KIND_BOOL:
            ch = (ch + ["no", "yes"])[:2] if len(ch) < 2 else ch[:2]
        elif len(ch) < 2:
            raise ValueError("'%s' needs at least two categories" % f["name"])
        f["choices"] = ch
        f["permanent"] = (bool(f["permanent"]) if "permanent" in f else default_permanent(f["name"])) \
            if f["kind"] == KIND_BOOL else False
    return f


class Rubric:
    """What Claude is asked: the fields in use, and the imagery description."""

    def __init__(self, fields=None, site=DEFAULT_SITE, matched=False):
        used = [normalise_field(f) for f in (DEFAULT_FIELDS if fields is None else fields)]
        used = [f for f in used if f["use"]]
        taken = {"confidence", "note"}
        for f in used:
            f["key"] = wire_key(f["name"], taken)
            taken.add(f["key"])
        self.fields = used
        self.site = (site or DEFAULT_SITE).strip()
        self.matched = bool(matched)

    def share_fields(self):
        return [f for f in self.fields if f["kind"] == KIND_NUMBER and f.get("share")]

    def permanent_fields(self):
        return [f for f in self.fields if f["kind"] == KIND_BOOL and f.get("permanent")]

    def carry_forward(self, last):
        """The answer for a crown whose tree was already marked dead (a permanent
        yes) on an earlier image: it stays dead, with no call. None otherwise."""
        if not last:
            return None
        dead = [f for f in self.permanent_fields() if last.get(f["name"]) is True]
        if not dead:
            return None
        out = {}
        for f in self.fields:
            if f["kind"] == KIND_NUMBER:
                out[f["name"]] = f["min"] if (f.get("share") or f["min"] == 0) else None
            elif f["kind"] == KIND_BOOL:
                out[f["name"]] = True if f in dead else last.get(f["name"])
            else:
                out[f["name"]] = None
        out["confidence"] = last.get("confidence")
        out["note"] = "Dead on an earlier image (%s); carried forward without a new analysis." % dead[0]["name"]
        return out

    def describe(self, res):
        """A previous answer as one line of text for the model."""
        parts = []
        for f in self.fields:
            v = res.get(f["name"])
            if v is None:
                continue
            if f["kind"] == KIND_NUMBER:
                parts.append("%s %g" % (f["name"], round(v)))
            elif f["kind"] == KIND_BOOL:
                parts.append("%s: %s" % (f["name"], f["choices"][1] if v else f["choices"][0]))
            else:
                parts.append("%s: %s" % (f["name"], v))
        note = str(res.get("note") or "")[:160]
        return "; ".join(parts) + ((" | note: " + note) if note else "")

    def system_prompt(self):
        shares = self.share_fields()
        share_txt = ""
        if len(shares) >= 2:
            share_txt = (
                "The fields %s are shares of the SAME crown surface seen from above, so they are "
                "mutually exclusive and must add up to at most 100 (whatever is left is gaps, "
                "shadow, bare branches or anything else). " % ", ".join("`%s`" % f["key"] for f in shares))
        colour = ("Colours have been roughly normalised between surveys using the area around "
                  "the crown, but some differences can remain. " if self.matched else "")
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
            "give a low value and say so in `note`. `confidence` (0-1) is your overall "
            "certainty in this answer." % (self.site, colour + share_txt))

    def tool_schema(self):
        props = {}
        for f in self.fields:
            if f["kind"] == KIND_NUMBER:
                props[f["key"]] = {"type": "number", "minimum": f["min"], "maximum": f["max"],
                                   "description": "%s (scale %g-%g)" % (f["description"], f["min"], f["max"])}
            elif f["kind"] == KIND_CHOICE:
                props[f["key"]] = {"type": "string", "enum": list(f["choices"]),
                                   "description": f["description"]}
            else:
                props[f["key"]] = {"type": "boolean", "description": f["description"]}
        props["confidence"] = {"type": "number", "minimum": 0, "maximum": 1}
        props["note"] = {"type": "string",
                         "description": "One short sentence describing the crown and anything "
                                        "you could not judge."}
        return {"name": "record_annotation",
                "description": "Record the annotation of the outlined crown.",
                "input_schema": {"type": "object", "properties": props,
                                 "required": list(props), "additionalProperties": False}}

    def clean(self, raw):
        """{field name: value} clamped to the rubric (None = could not use the
        answer), plus 'confidence' (0-1) and 'note'."""
        out = {}
        for f in self.fields:
            v = raw.get(f["key"])
            if f["kind"] == KIND_NUMBER:
                try:
                    out[f["name"]] = max(f["min"], min(f["max"], float(v)))
                except (TypeError, ValueError):
                    out[f["name"]] = None
            elif f["kind"] == KIND_CHOICE:
                out[f["name"]] = v if v in f["choices"] else None
            else:
                out[f["name"]] = bool(v) if isinstance(v, bool) else None
        try:
            out["confidence"] = max(0.0, min(1.0, float(raw.get("confidence"))))
        except (TypeError, ValueError):
            out["confidence"] = None
        out["note"] = str(raw.get("note") or "")[:300]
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


def _parse_cli_output(stdout):
    data = json.loads(stdout)
    if data.get("is_error"):
        msg = str(data.get("result") or "claude -p failed")
        if "authenticate" in msg.lower() or "login" in msg.lower():
            raise SystemExit(
                "Claude Code is not signed in (%s).\nRun this once in a terminal, finish the "
                "sign-in in the browser, then try again:\n  & \"%s\" auth login"
                % (msg[:120], _CLI_PATH_HINT[0]))
        raise RuntimeError(msg[:300])
    so = data.get("structured_output")
    if isinstance(so, dict):
        return so
    text = (data.get("result") or "").strip()
    return json.loads(text[text.find("{"): text.rfind("}") + 1])


def _annotate_via_cli(client, current_jpg, context, model, rubric, history=None, current_date=""):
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
        return rubric.clean(_parse_cli_output(proc.stdout))


def annotate_crown(client, current_jpg, context=None, model=MODEL,
                   cache_dir=None, retries=4, rubric=None, history=None, current_date=""):
    """Annotate one crown. ``client`` comes from make_backend() / make_client().
    ``context``: [(label, jpg)] shown before the current crop (the reference and
    previous images); ``history``: the earlier annotation as text.
    Returns (result_dict, from_cache)."""
    rubric = rubric or Rubric()
    context = list(context or [])
    key = _cache_key(context, current_jpg, model, rubric, (history or "") + "|" + (current_date or ""))
    cpath = os.path.join(cache_dir, key + ".json") if cache_dir else None
    if cpath and os.path.isfile(cpath):
        with open(cpath, "r", encoding="utf-8") as fh:
            return json.load(fh), True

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

    last = None
    for attempt in range(retries):
        try:
            if isinstance(client, CliClient):
                return save(_annotate_via_cli(client, current_jpg, context, model, rubric, history, current_date))
            resp = client.post(
                API_URL,
                headers={"x-api-key": client.api_key, "anthropic-version": API_VERSION,
                         "content-type": "application/json"},
                json={"model": model, "max_tokens": 800, "system": rubric.system_prompt(),
                      "tools": [rubric.tool_schema()],
                      "tool_choice": {"type": "tool", "name": "record_annotation"},
                      "messages": [{"role": "user", "content": content}]},
                timeout=120)
            if resp.status_code in (401, 403):
                raise SystemExit(
                    "The API rejected the key (HTTP %d). Check the key, or use your Claude "
                    "login instead." % resp.status_code)
            if resp.status_code == 404:
                raise SystemExit("Unknown model '%s' (HTTP 404)." % model)
            if resp.status_code != 200:
                raise RuntimeError("HTTP %d: %s" % (resp.status_code, resp.text[:300]))
            block = next(b for b in resp.json()["content"] if b.get("type") == "tool_use")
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


def _safe(s, n=40):
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(s))[:n]


def _on(date):
    return " (taken %s)" % date if date else ""


def _context_images(use_previous, use_reference, first, prev, first_date="", prev_date=""):
    """[(label, jpg)] shown before the current crop."""
    ref = first if use_reference else None
    if ref is not None and prev is not None and ref is prev:
        return [("REFERENCE image of the tracked tree (the first date; it is also the PREVIOUS image)%s:"
                 % _on(first_date), ref)]
    ctx = []
    if ref is not None and (prev is None or ref is not prev):
        ctx.append(("REFERENCE image of the tracked tree (the first date)%s:" % _on(first_date), ref))
    if use_previous and prev is not None:
        ctx.append(("PREVIOUS image of the tracked tree%s:" % _on(prev_date), prev))
    return ctx


def annotate_jobs(jobs, client, rubric, model=MODEL, cache_dir=None, use_previous=True,
                  match_colours=True, on_result=None, on_log=None, should_stop=None,
                  crops_dir=None, dry_run=False, use_reference=True, use_history=True,
                  keep_dead=True, wet_months=None, raw_provider=None):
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
    death was seen on a wet-season image (a dry-season "dead" may be leaf-off). ``on_result(job, result, from_cache)``
    is called per annotated crown. Returns (n_done, n_failed). No Qt here;
    runs on any thread.

    A job may also be a picture that is not a file: ``raw`` set (a crown
    stitched from raw drone frames, the Annotator's raw frames) is turned into
    ``(rgb, outline points)`` by ``raw_provider(job)``; ``date`` ("2026-02-10")
    then gives its date, which a file name otherwise does.
    """
    log = on_log or (lambda m: None)
    stop = should_stop or (lambda: False)
    done = failed = 0
    prev, ref_ctx, first, last = {}, {}, {}, {}
    first_date, prev_date, confirmed = {}, {}, {}

    def job_date(j):
        return parse_date(j["date"]) if j.get("date") else parse_date(j["filepath"])

    def confirms(res, d):
        """Does this answer make the death final? (a permanent yes, seen in the
        wet season when wet months are set; `d` the image's (y, m, d))"""
        if not res or not any(res.get(f["name"]) is True for f in rubric.permanent_fields()):
            return False
        if not wet_months:
            return True
        return bool(d and d[1] in wet_months)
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
                jpg = jpeg_bytes(finish_crop(crown, rgb))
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
                    else:
                        ctx = _context_images(use_previous, use_reference, first.get(g), prev.get(g),
                                              first_date.get(g, ""), prev_date.get(g, ""))
                        hist = None
                        if use_history and last.get(g) is not None:
                            hist = ("Earlier annotation of this tree (previous image): "
                                    + rubric.describe(last[g]))
                        res, cached = annotate_crown(client, jpg, ctx, model, cache_dir, rubric=rubric,
                                                     history=hist, current_date=date_label(jd))
                    last[g] = res
                    confirmed[g] = confirmed.get(g) or cached is True and carried is not None \
                        or confirms(res, jd) or rubric.carry_forward(j.get("known")) is not None
                    done += 1
                    if on_result:
                        on_result(j, res, cached)
                elif j.get("known"):
                    last[g] = j["known"]        # filled earlier: still context for the next date
                    confirmed[g] = confirmed.get(g) or confirms(j["known"], jd)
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
        rows.append(dict({"tree": j["group"], "order": j["order"], "image": j["image"]}, **res))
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
