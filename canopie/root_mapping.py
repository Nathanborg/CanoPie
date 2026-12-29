"""root_mapping.json: which images belong to which root.

ProjectTab.map_matching_roots writes it into the project folder at once; a save puts a copy
into project.json (``root_mapping``). One entry per root number:

    {"1": {"folder1": {"dir": "C:/flight/ms", "files": ["IMG_0001_1.tif", "IMG_0001_2.tif"]},
           "folder2": {"dir": "C:/flight/rgb", "files": ["DJI_0004.jpg"]},
           "RGB": "DJI_0004.jpg", "thermal": null}, ...}

  * ``folder1``: the images of the root in the first folder, or in the only one;
  * ``folder2``: those of the root of the second folder it is paired with;
  * ``dirs``, one folder per file: only when the images of a root come from several folders
    (``dir`` is the folder of the first);
  * ``RGB`` / ``thermal``: the first two files of ``folder2``.

Roots of the second folder without a partner have the last numbers and an empty ``folder1``:
first those after the last pair, then those before the first one (an offset above 0 leaves that
many there; versions before 2026-12-27 did not list them).

Nothing but root numbers may be a key (ProjectTab sorts them), and ``dir`` and ``files`` keep
their meaning: the polygon import, "Correct polygons" and older versions of CanoPie read them.
The first versions wrote ``RGB`` and ``thermal`` only, or lists under other names; such a file
says nothing about the images of a root (`lists_images`).

Plain functions, no Qt. ProjectTab._restore_saved_roots uses them when a project is opened.
"""
import os
from collections import Counter


def _key(path):
    """A path or a file name, for comparing."""
    return os.path.normcase(os.path.normpath(path))


def _name(path):
    return _key(os.path.basename(path))


# ---- writing ----------------------------------------------------------------

def _part(paths):
    dirs = [os.path.dirname(p) for p in paths]
    part = {"dir": dirs[0] if dirs else None, "files": [os.path.basename(p) for p in paths]}
    if len({_key(d) for d in dirs}) > 1:
        part["dirs"] = dirs
    return part


def entry(first, second=()):
    """The entry of a root with these images (full paths) in the first and in the second folder."""
    out = {"folder1": _part(first), "folder2": _part(second)}
    files = out["folder2"]["files"]
    out["RGB"] = files[0] if files else None
    out["thermal"] = files[1] if len(files) > 1 else None
    return out


# ---- reading ----------------------------------------------------------------

def _entries(mapping):
    """(root number, entry), by number."""
    out = []
    for key, e in (mapping.items() if isinstance(mapping, dict) else ()):
        try:
            number = int(key)
        except (TypeError, ValueError):
            continue
        if isinstance(e, dict):
            out.append((number, e))
    return sorted(out, key=lambda x: x[0])


def _paths(part, folder):
    """Full paths of the images of a part. Those without a folder of their own lie in ``folder``."""
    if not isinstance(part, dict):
        return []
    files = part.get("files") or []
    dirs = part.get("dirs") or []
    if len(dirs) != len(files):
        dirs = [part.get("dir")] * len(files)
    return [os.path.join(d if d and os.path.isabs(d) else (folder or ""), f) for d, f in zip(dirs, files)]


def lists_images(mapping):
    """False for the first formats, which do not say what the images of a root are."""
    return any("folder1" in e or "folder2" in e for _, e in _entries(mapping))


def roots_of_one_folder(mapping, folder):
    """{root name: images} for a project whose project.json holds no groups. Its roots are named by number."""
    roots = {"Root%d" % number: _paths(e.get("folder1"), folder) for number, e in _entries(mapping)}
    return {name: images for name, images in roots.items() if images}


def without_filtered(groups, mapping, folder):
    """The groups of project.json without the images "Filter Similar Images" took out since the last save.

    That filter writes the mapping at once, project.json only follows with the next save, and what it took out
    must stay out. None when the mapping tells nothing of the kind: no image less, or an image or a folder that is
    not the project's (then it is the older of the two: from another folder, or another batch size).

    Compared by path, and by file name where that fails: a mapping without ``dirs`` names one folder for the whole
    root. If that leaves open which of several images of one name went, all of them stay.
    """
    listed = [p for _, e in _entries(mapping) for p in _paths(e.get("folder1"), folder)]
    images = [p for paths in groups.values() for p in paths]
    named, there = Counter(map(_name, listed)), Counter(map(_name, images))
    if (not listed or len(listed) >= len(images) or any(n > there[name] for name, n in named.items())
            or not {_key(os.path.dirname(p)) for p in listed} <= {_key(os.path.dirname(p)) for p in images}):
        return None
    paths = set(map(_key, listed))
    found = Counter(_name(p) for p in images if _key(p) in paths)

    def stays(p):
        n = named[_name(p)]
        return n > 0 and (_key(p) in paths or found[_name(p)] < n)

    left = {root: [p for p in paths_ if stays(p)] for root, paths_ in groups.items()}
    return {root: paths_ for root, paths_ in left.items() if paths_}


def spelled_as_in(mapping, groups, folder):
    """The same images, those the mapping lists with their paths as it writes them ("C:/a\\b.tif": folder and file
    name put together). Projects have opened with these since the mapping took the place of the groups (February
    2026). The polygons drawn since then are filed under them, and not every place that looks one up sees that two
    spellings are one path."""
    known = {_key(p): p for _, e in _entries(mapping) for p in _paths(e.get("folder1"), folder)}
    return {root: [known.get(_key(p), p) for p in paths] for root, paths in groups.items()}


def fit(mapping, first, folders):
    """How well a mapping suits the two folders of a project: 0 when it has no image of the first one (it is about
    other folders), else 1, and 1 more for each folder that is the project's.

    first: {root name: images} as the first folder is now.
    """
    images = [[p for _, e in _entries(mapping) for p in _paths(e.get(part), folder)]
              for part, folder in zip(("folder1", "folder2"), folders)]
    same = [all(_key(os.path.dirname(p)) == _key(folder or "") for p in paths)
            for paths, folder in zip(images, folders)]
    there = {_name(p) for paths in first.values() for p in paths}
    if not images[0] or not (same[0] or any(_name(p) in there for p in images[0])):
        return 0
    return 1 + sum(same)


class _Folder:
    """The roots of one of two folders, put together from the entries of a mapping."""

    def __init__(self, now, path, name_of):
        self.path, self.name_of, self.groups = path, name_of, {}
        self.now = {_name(p): p for images in now.values() for p in images}

    def add(self, part):
        """Adds the root with these images and returns its name, which comes from its first file, as when a folder is
        read; None if there are no images. One that is not there now stays: its drive may be unplugged."""
        images = [self.now.get(_name(p), p) for p in _paths(part, self.path)]
        return self.put(self.name_of(os.path.basename(images[0])), images) if images else None

    def put(self, name, images):
        """Each name once: a second root of that name would take the place of the first."""
        own, n = name, 2
        while own in self.groups:
            own, n = "%s (%d)" % (name, n), n + 1
        self.groups[own] = images
        return own


def roots_of_two_folders(mapping, first, second, folders, offset, name_of):
    """The roots of the two folders of a project and their pairs, as the mapping has them.

    first, second: {root name: images} as the folders are now. offset: the one of project.json.
    name_of: file name -> root name.

    Returns (names, groups, names in the second folder, its groups, offset): the partner of ``names[i]`` is
    ``names in the second folder[i + offset]``. The pairs of the mapping hold whatever has been added to the
    folders or deleted from them since, and whatever was filtered out: the offset is counted from the first pair.
    """
    one, two = _Folder(first, folders[0], name_of), _Folder(second, folders[1], name_of)
    names, partners, alone = [], [], []
    for _, e in _entries(mapping):
        name, partner = one.add(e.get("folder1")), two.add(e.get("folder2"))
        if name is not None:
            names.append(name)
            partners.append(partner)
        elif partner is not None:
            alone.append(partner)

    start = next((i for i, p in enumerate(partners) if p is not None), None)
    if start is None:                   # no pairs: an offset beyond the last root, or nothing in the second folder
        if offset > 0 and not alone:
            alone = [two.put(p, second[p]) for p in sorted(second)[:offset]]
        return names, one.groups, sorted(alone), two.groups, offset

    # The roots of a folder are in the order of their names.
    before = [] if start else sorted(p for p in alone if p < partners[0])
    after = [p for p in alone if p not in before]
    if offset > 0 and not start and not before:
        # A mapping from before they were listed: the last ones ahead of the first pair, as many as the offset says.
        ahead = [p for p in sorted(second) if p < partners[0] and p not in two.groups][-offset:]
        before = [two.put(p, second[p]) for p in ahead]
        if not second:                  # folder out of reach: their places are kept, or a save would lose them
            before = [two.put("(not found)", []) for _ in range(offset)]
    pairs = partners[start:]
    while pairs[-1] is None and not after:
        pairs.pop()
    in_second = before + [two.put("(no image)", []) if p is None else p for p in pairs] + after
    return names, one.groups, in_second, two.groups, len(before) - start
