"""
What "Annotate crowns with Claude" asks for, and the ground it shares with the other windows that ask Claude (no Qt).

  * the fields: numbers on a range, categories, yes/no flags, each with the definition Claude is told and the
    Annotator property its value goes to (DEFAULT_FIELDS, normalise_field);
  * the connection: your Claude login through Claude Code (``claude -p``) or an API key (make_backend);
  * the dates in image names (parse_date), and pictures that are not tiled (open_image).

How a crown is asked about is in crown_series.py, the window in crown_annotator_dialog.py.
"""

from __future__ import annotations

import glob
import json
import logging
import os
import re

import numpy as np

#: bump when the built-in fields change: saved projects then get the new ones
DEFAULTS_VERSION = 9

KIND_NUMBER = "number"
KIND_CHOICE = "choice"
KIND_BOOL = "yesno"
KINDS = (KIND_NUMBER, KIND_CHOICE, KIND_BOOL)

#: what CanoPie reads from a crown's whole series instead of asking (``compute``), and the kind of field each fills
COMPUTED = {"dead": KIND_BOOL, "days_dead": KIND_NUMBER, "leaf_age": KIND_NUMBER}

#: The built-in fields. ``id`` is theirs for good, ``name`` the Annotator property the value goes to (a project can
#: have another). ``use``: ticked in a new project. For a yes/no field ``choices`` are the words written for [no, yes]
#: (no commas in a category: the window's table separates them with commas). ``share``: a part of the crown's surface,
#: together with the others at most 100. ``nullable``: an empty answer is one. ``compute``: see COMPUTED; ``needs``:
#: the fields asked for it.
#:
#: Leaf cover and status were tried on the BCI orthomosaics of 2014-2025 (crown_series.py has the results). The
#: others are as they were asked, one image at a time, until 2026-12 and were not tried since.
DEFAULT_FIELDS = [
    {"id": "leaf cover", "name": "leaf cover", "kind": KIND_NUMBER, "min": 0, "max": 100, "share": True, "use": True,
     "description": (
         "Percent of the outlined crown covered by the tree's OWN living leaves, seen from "
         "above. 100 = closed, fully leafed crown; 0 = leafless or dead, only bare branches. "
         "Gaps where branches, shadow or the understorey show through lower the value. "
         "Leaves that are brown, orange, tan or grey (dying or dead foliage) are NOT living "
         "leaves. Do not count liana foliage lying on the crown, or neighbouring crowns inside "
         "the outline, as the tree's leaves.")},
    {"id": "status", "name": "status", "kind": KIND_CHOICE, "choices": ["alive", "leafless", "dead", "gone"], "use": True,
     "description": (
         "What became of the tree. alive: it has leaves. leafless: the bare branches of a whole, living crown (dry "
         "season). dead: the dead tree is standing. gone: the tree fell. An image too poor to tell is left N/A. A tree "
         "counts as dead from the first of the images, up to the last one of its series, on which it is dead or gone; "
         "that date goes on its polygon as 'dead since'.")},
    {"id": "flower cover", "name": "flower cover", "kind": KIND_NUMBER, "min": 0, "max": 100, "share": True, "use": False,
     "description": (
         "Percent of the crown surface covered by open flowers or flower clusters: patches of "
         "white, yellow, pink, red or purple with a texture unlike leaves. Young flushing "
         "leaves (often reddish, bronze or pale green) are NOT flowers. 0 if none are visible.")},
    {"id": "fruit cover", "name": "fruit cover", "kind": KIND_NUMBER, "min": 0, "max": 100, "share": True, "use": False,
     "description": (
         "Percent of the crown covered by visible fruit or fruit clusters. Usually small and "
         "often unresolvable at this pixel size: give 0 unless fruit is clearly visible, and "
         "say so in the note.")},
    {"id": "liana cover", "name": "liana cover", "kind": KIND_NUMBER, "min": 0, "max": 100, "share": True, "use": False,
     "description": (
         "Percent of the crown covered by liana (woody vine) foliage lying on top of the "
         "tree's own canopy. Key cue: one tree's crown normally has ONE leaf colour and ONE "
         "phenophase, so patches inside the same outline whose leaf colour, texture, leaf size "
         "or phenophase differ from the rest of the crown are usually lianas -- for example "
         "green leafy patches on a leafless, flushing or flowering host, or a smaller-leaved, "
         "differently coloured layer draped over part of the crown. Lianas also drape over the "
         "crown edge, hang in curtains or blanket the crown continuously. 0 = the crown is "
         "uniform with no such patches.")},
    {"id": "phenophase", "name": "phenophase", "kind": KIND_CHOICE, "use": False,
     "choices": ["leafless", "flushing", "mature", "senescing"],
     "description": (
         "The crown's leaf stage. leafless: few or no leaves. flushing: many new leaves, often "
         "paler, reddish or bronze. mature: full, dark-green foliage. senescing: leaves "
         "yellowing, browning or thinning before they drop.")},
    {"id": "new flush", "name": "new flush", "kind": KIND_BOOL, "choices": ["no", "yes"], "use": False,
     "description": (
         "Yes if the TRACKED crown has put out a new flush of leaves since the PREVIOUS image: it "
         "was leafless (or nearly) on the previous image and now carries leaves, or it now shows "
         "new pale, lime, bronze or red-tinged leaves over much of the crown that were not there "
         "on the previous image. No when the foliage is the same mature foliage as before, when "
         "the crown is leafless, dead or gone now, and when there is no previous image.")},
    {"id": "new leaf age", "name": "new leaf age", "kind": KIND_NUMBER, "min": 0, "max": 120, "share": False, "use": False, "nullable": True,
     "description": (
         "Only when `new flush` is yes: how old the new leaves look, in days -- a few days for "
         "small, pale leaves just emerging, two to six weeks for full-size leaves still lighter "
         "than mature foliage. It can never be more than the days since the previous image. "
         "Leave it EMPTY (null) when there is no new flush.")},
    {"id": "leaf age", "name": "leaf age", "kind": KIND_NUMBER, "min": 0, "max": 1460, "share": False, "use": False,
     "nullable": True, "compute": "leaf_age", "needs": ["status", "new flush", "new leaf age"],
     "description": (
         "Computed by CanoPie, not asked: the days since the crown's last flush of new leaves (from 'new flush' and "
         "'new leaf age', which are asked for it), counted from image to image. Empty until a flush has been seen, "
         "while the crown is leafless, dead or gone, and after a gap of more than a year between images.")},
    {"id": "new leaf cover", "name": "new leaf cover", "kind": KIND_NUMBER, "min": 0, "max": 100, "share": False, "use": False,
     "description": "Percent of the crown covered by young, recently flushed leaves "
                    "(paler, lime, reddish or bronze compared with mature foliage)."},
    {"id": "epiphyte cover", "name": "epiphyte cover", "kind": KIND_NUMBER, "min": 0, "max": 100, "share": False, "use": False,
     "description": "Percent of the crown covered by epiphytes (bromeliads, ferns, orchids "
                    "growing on branches)."},
    {"id": "crown broken", "name": "crown broken", "kind": KIND_BOOL, "choices": ["no", "yes"], "use": False,
     "description": "Yes if a major part of the crown has broken off or collapsed since "
                    "the previous image, or large dead limbs are visible."},
    {"id": "gap", "name": "gap", "kind": KIND_BOOL, "choices": ["no", "yes"], "use": False,
     "description": (
         "Yes if a canopy gap now occupies a large part of the outline where the "
         "sunlit reference crown was: deep dark shadow, the understorey or ground, or much "
         "lower vegetation. A mostly dark outline over a crown that was sunlit and at canopy "
         "height in the reference IS a gap.")},
    {"id": "fine twigs", "name": "fine twigs", "kind": KIND_BOOL, "choices": ["no", "yes"], "use": False,
     "description": (
         "Yes if a dense network of fine twigs is visible where the crown has no "
         "leaves (the mark of a living leafless crown). No if only coarse limbs, or "
         "if the crown is leafy (nothing bare to judge).")},
    {"id": "crown status", "name": "crown status", "kind": KIND_CHOICE, "use": False,
     "choices": ["leafy", "leafless (fine twigs intact)", "dying", "dead snag", "gone"],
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
    {"id": "dead", "name": "dead", "kind": KIND_BOOL, "choices": ["alive", "dead"], "use": False, "compute": "dead",
     "needs": ["status"],
     "description": (
         "Computed by CanoPie from the status, not asked: dead on every image from the tree's death on, alive before.")},
    {"id": "days dead", "name": "days dead", "kind": KIND_NUMBER, "min": 0, "max": 7300, "share": False, "use": False,
     "nullable": True, "compute": "days_dead", "needs": ["status"],
     "description": (
         "Computed by CanoPie from the status, not asked: the days since the first image on which the tree is dead or "
         "gone (0 on that image); empty while it lives.")},
    {"id": "image quality", "name": "image quality", "kind": KIND_CHOICE, "choices": ["good", "poor", "unusable"], "use": False,
     "description": (
         "The quality of the CURRENT image around the outline, not the state of the tree. "
         "good: crowns, gaps and branches are sharp enough to judge. "
         "poor: usable but limited: coarse pixels, slight blur, haze or a colour cast, the crown's "
         "shape still readable. "
         "unusable: the crown cannot be judged from this image: smeared or stretched pixels (an "
         "orthomosaic artefact), ghosting or a seamline across the crown, cloud, thick haze or a "
         "cloud shadow over it, missing data (black or white areas), or pixels so coarse that the "
         "crown's outline and texture cannot be made out.")},
    {"id": "same crown", "name": "same crown", "kind": KIND_BOOL, "choices": ["no", "yes"], "use": False,
     "description": (
         "Yes if the outline on the CURRENT image sits on the same tree as on the reference: the "
         "same crown in the same place, recognisable by its shape, texture and position among its "
         "neighbours, even when its leaves or colour have changed with the season. No if the "
         "outline sits on a neighbouring crown, on a gap or on a part of the canopy that was not "
         "the reference crown -- the outline is misplaced on this image. If the tracked tree has "
         "died or fallen, judge the position by the neighbouring crowns and landmarks around the "
         "outline: yes if the outline is still where the tracked tree stood.")},
    {"id": "confidence", "name": "claude confidence", "kind": KIND_NUMBER, "min": 0, "max": 100, "share": False, "use": False,
     "description": "How sure you are of your answers for this date: 0 a guess, 100 certain."},
]


def builtin(id_):
    """The built-in field ``id_`` (a copy), None for a field of the project's own."""
    return next((dict(f) for f in DEFAULT_FIELDS if f["id"] == id_), None)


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


def normalise_field(f):
    """A field spec with every key filled in; raises ValueError if unusable."""
    f = dict(f)
    f["name"] = str(f.get("name") or "").strip()
    if not f["name"]:
        raise ValueError("a field needs a name")
    f["id"] = str(f.get("id") or f["name"])
    f["kind"] = f.get("kind") if f.get("kind") in KINDS else KIND_NUMBER
    f["description"] = str(f.get("description") or "").strip()
    f["use"] = bool(f.get("use", True))
    f["compute"] = str(f.get("compute") or "")
    if f["compute"] and COMPUTED.get(f["compute"]) != f["kind"]:
        raise ValueError("'%s': unknown computation '%s'" % (f["name"], f["compute"]))
    if f["kind"] == KIND_NUMBER:
        lo, hi = float(f.get("min", 0) or 0), float(f.get("max", 100) if f.get("max") is not None else 100)
        if hi <= lo:
            raise ValueError("'%s': the maximum must be above the minimum" % f["name"])
        f["min"], f["max"] = lo, hi
        f["share"] = not f["compute"] and bool(f["share"] if "share" in f else default_share(f["name"]))
        f["nullable"] = bool(f.get("nullable") or f["compute"])
    else:
        ch = [str(c).strip() for c in (f.get("choices") or []) if str(c).strip()]
        if f["kind"] == KIND_BOOL:
            ch = (ch + ["no", "yes"])[:2] if len(ch) < 2 else ch[:2]
        elif len(ch) < 2:
            raise ValueError("'%s' needs at least two categories" % f["name"])
        f["choices"] = ch
    return f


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


# --- opening images ------------------------------------------------------------
class ArrayReader:
    """The slice of the raster_reader API that Smart Canopy uses, over an array."""

    def __init__(self, rgb):
        self.rgb = rgb
        self._levels = [{"width": rgb.shape[1], "height": rgb.shape[0]}]

    def read_window(self, x0, y0, x1, y1, bands=None, level=0, step=1):
        return self.rgb[y0:y1:step, x0:x1:step, :3]


def open_image(path):
    """A reader of the picture: CanoPie's tiled/remote reader when the file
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


def as_date(d):
    """A datetime.date for (y, m, d) (a day that is not known: the 15th), None without a month."""
    import datetime
    if not d or not d[0] or not d[1]:
        return None
    try:
        return datetime.date(int(d[0]), int(d[1]), int(d[2]) or 15)
    except ValueError:
        return None


def days_between(a, b):
    """Days from the date ``a`` to ``b``, two (y, m, d); None when either has no month or ``b`` is before ``a``."""
    da, db = as_date(a), as_date(b)
    return None if da is None or db is None or db < da else (db - da).days


def _safe(s, n=40):
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(s))[:n]
