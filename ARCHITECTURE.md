# CanoPie — Architecture & Developer Guide

> Internal developer reference. For end-user install/usage see `README.md` and
> `CanoPie_Quick_start_user_guide.docx`. This document describes what the program
> does, how the modules connect, and the core concepts you need before editing code.

## What CanoPie is

CanoPie is a **PyQt5 desktop application** for analyzing RGB, multispectral, thermal,
and multitemporal imagery from UAVs and phenocams, aimed at forest/agricultural
**canopy studies**. Instead of building orthomosaics (which resample pixels and distort
radiometry), it works **directly on raw images**: you draw polygons/points on images,
extract per-polygon pixel statistics and vegetation indices, run scikit-learn pixel
classification, and export everything to CSV — while preserving EXIF metadata and
spectral integrity.

Core libraries: **PyQt5** (GUI), **OpenCV** + **tifffile**/**imagecodecs** (image I/O),
**NumPy/SciPy** (math), **shapely** (polygon geometry), **scikit-learn** (classification),
**folium**/**geopy** (GPS mapping), **ExifTool** (external, for metadata).

Entry point: `main.py` → sets Windows AppID + icon → creates `MainWindow`.
Platform target: **Windows 10/11**, Python **3.10**, conda env `canopie-env`.

## Module map

```
main.py
  └── canopie/main_window.py      MainWindow (QMainWindow) — menus, toolbar, tabs, global actions
        └── project_tab.py        ProjectTab (QWidget) — THE central controller (~26k lines)
              ├── image_viewer.py         ImageViewer (QGraphicsView) + EditablePolygonItem / EditablePointItem
              │     ├── size_editor.py    Edit size (the box and its handles) and what + / - do: the shape stays
              │     ├── layers_panel.py   the list on a viewer: what is laid over its image, one line each
              │     ├── canopy_tracer.py  Smart Canopy brush: strokes on a crown -> its outline (graph cut, no Qt)
              │     └── canopy_auto.py    Auto Canopy engine: offline only, not wired into the app (no Qt)
              ├── image_editor_dialog.py  ImageEditorDialog (QDialog) — per-image non-destructive edits (.ax files)
              ├── polygon_manager.py      PolygonManager (QDialog) — polygon-group tree, import/visibility
              │     ├── polygon_list.py   PolygonList: the same list in the ML manager, Find canopy, Annotate crowns
              │     └── annotator.py      Annotator (PolygonManager subclass) — custom per-polygon properties
              ├── polygon_bulk.py         bulk crown copies (replicate, copy to roots, import) off the GUI thread
              ├── project_import.py       places another project's polygons by image (same raster / same ground), no Qt
              ├── dropped_images.py       the question when images are dropped on a tab: root, inside a viewer, or open
              ├── viewer_layers_dialog.py layers over an image: reading and drawing them, View > Image Layers…
              │     ├── viewer_layers.py  what a project keeps of them, and where a layer's pixels go (no Qt)
              │     ├── layer_look.py     the stretch and the bands of one layer, as a viewer's bars set them
              │     ├── layer_align.py    a layer aligned to the image under it: by its spots, or dragged into place
              │     └── layer_values.py   the polygons and the mouse on a layer's own pixels: CSV, tables, Inspect (no Qt)
              ├── remove_image.py         an image taken out of CanoPie, its file kept; undoable
              ├── own_window.py           a project in a window of its own, a tab per image; the grid of a root
              ├── canopy_finder_dialog.py Find canopy in other images (dialog, worker, saved records, overlay)
              │     ├── canopy_finder.py  the search: georeference -> geo prior -> registration (no Qt)
              │     ├── canopy_finder_meta.py  EXIF/XMP camera fields, flat EXIF footprint, shared EXIF cache
              │     ├── crown_redraw.py   Claude draws the crowns found again, date by date (no Qt)
              │     └── dsm_geometry.py   raw frames as cameras over a DSM: ray cast, prior, overlay (no Qt, no GDAL)
              ├── crown_outliner_dialog.py  Modules > Outline crowns with Claude (window, worker, the new polygons)
              │     └── crown_outliner.py  pictures of an area -> Claude marks the trees -> Smart Canopy edges (no Qt)
              ├── crown_annotator_dialog.py  Modules > Annotate crowns with Claude (the window, and where the key is kept)
              │     ├── crown_series.py   a crown on all its dates -> Claude -> status, leaf cover, date of death (no Qt)
              │     └── crown_annotator.py  the fields, the dates in image names, the connection to Claude (no Qt)
              ├── claude_connection.py    Modules > Claude connection: the key or login, set up and tested
              ├── machine_learning_manager.py  MachineLearningManager + RootOffsetDialog + AnalysisOptionsDialog
              ├── loaders.py              async image loading (QThreadPool/QRunnable), EXIF batch, ImageProcessor
              ├── image_data.py           ImageData — reads one image file, classifies rgb/thermal/multispectral
              ├── raster_reader.py        tiled/windowed TIFF + COG reads, previews, the decoded-tile cache (no Qt)
              │     └── remote_raster.py  RangeFile + .cogref pointers: a COG over HTTP Range requests (no Qt)
              ├── remote_images_dialog.py File > Add Remote Images (URLs)…: check links, write pointers, open as roots
              ├── performance.py          optional accelerators (NumExpr/Numba/joblib) with NumPy fallback
              ├── utils.py                shared helpers: band math, veg indices, crop/rotate geom, exiftool
              ├── root_mapping.py         root_mapping.json: its format, and what it says when a project is opened (no Qt)
              (image_pipeline.py was REMOVED — it was a dead, divergent copy of the .ax replay;
               the live implementations are ProjectTab.apply_aux_modifications + _apply_ax_to_raw)
              ├── phenocam_filter.py      filter images by similarity to a reference image
              ├── similarity_dialog.py    threaded thumbnail chooser for the similarity filter
              ├── patch_dialog.py         dev utility (not core runtime)
              └── log_window.py           in-app log viewer (QtLogHandler → QPlainTextEdit)
```

`canopie/__init__.py` re-exports the public classes and *optionally* the `performance.py`
fast functions (wrapped in try/except — the app runs without NumExpr/Numba installed).

## The control flow (how a session works)

1. **MainWindow** owns a `QTabWidget` (`own_window.Projects`). Each tab is a **ProjectTab** (one "project").
   Menus/toolbar actions in MainWindow almost always just delegate to
   `self.get_current_tab().<method>()` — MainWindow is a thin router; the real logic
   lives in ProjectTab.
2. **ProjectTab** loads a folder of images, groups them into **roots**, renders the
   current root into one or more **ImageViewer** panes, and lets the user draw polygons.
3. Drawing/editing happens in **ImageViewer**; polygons live in `ProjectTab.all_polygons`
   and are mirrored to disk. **PolygonManager** is the management UI over that dict.
   The **Annotator** (`annotator.py`, Modules > Annotator, Ctrl+Shift+P) adds user-defined
   numeric/categorical properties scoped to the project, a root or an image (optionally one
   label). VALUES live in each polygon's own `properties` under the property's name (number,
   choice, tags 'a;b', null = N/A), so the viewer's Edit properties dialog, the sidecar JSON,
   shapefile DBF and `prop_<name>` CSV columns all carry them. `project.json["annotator"]`
   holds the definitions plus a value INDEX (a cache) so completion stats never page in a
   LazyPolygonRecord; any read of a record refreshes it. Applicability is computed on demand,
   so a property covers existing and later polygons. "Include in exports" off takes the
   property out of each export's copy (attach_export_values), never off the polygon.
   The Polygon Properties panel is the left half of the Annotator window, which moves off the
   polygon a list click zooms to. Per property, "Draw" turns on a plain brush (PatchBrush, an
   event filter on that viewer's viewport): painted areas are clipped to the crown
   (PatchCanvas, OpenCV mask) and saved as polygons in record["annotator_patches"][name], which is
   lazy-loaded like `properties` (polygon_lod._EXACT_KEYS) and written with the outline: three functions
   write a sidecar (ProjectTab.save_polygons_to_json, ProjectTab._sidecar_payload,
   polygon_bulk.sidecar_payload), and a record's further keys reach the file only when they are in
   polygon_lod.KEPT_KEYS. Finishing can set a numeric value to the % drawn.
   While the Annotator is open, ←/→/A/D mean previous/next polygon to fill (the project
   window's root-stepping shortcuts are borrowed and restored on close), the marked viewer's
   strip is red while anything is pending and green when complete, and "From previous image"
   copies a property's patches from the same group's latest earlier image (transfer_patches:
   source crown bbox -> target crown bbox).
   Patches of different properties never overlap (PatchCanvas.set_blocked: the crown's other
   properties' paint is off limits). With the Annotator open a click on a locked crown only
   opens it; a drag past startDragDistance asks to unlock (ImageViewer._locked_drag).
   **Bulk copies** (Replicate to all viewers, Copy to next / previous / all roots, shapefile
   import) go through `polygon_bulk.py`: a list of jobs (one crown, one image) run by
   `BulkPolygonWorker` on a QThread, then `ProjectTab._apply_bulk_results` on the GUI thread
   (lazy records, `_draw_groups_chunked`, one `AddPolygonsCommand` undo step). A copy is placed
   by image-size ratio -- the same FRACTION of the frame, which is how records are stored -- so
   its sidecar is the source's bytes and is made by HARD LINK (~0.2 ms; a written file costs
   1-2 ms on Windows). Every sidecar writer must REPLACE the file (`polygon_lod.dump_sidecar`:
   temp file + os.replace), never write into it, or a linked crown changes on both images. A
   linked record pins its own `root` (`LazyPolygonRecord(pinned=...)`, kept in the overview).
   - **Where a copy goes:** between georeferenced images with different frames,
     `ProjectTab._georef_point_map` places the crown on the same GROUND instead: an affine
     fitted to the georeference, a real copy, not a link. A stored viewer alignment wins over
     the georeference. On the BCI mosaics the same ground sat ~11,000 × 6,600 px apart.
   - **Jobs:** they are built once per image pair and ordered crown by crown, so a process
     chunk parses each source sidecar once for all its targets (`run_job(cache=)`). A target
     that already is the very same file is skipped.
   - **Copy to all roots** (`broadcast`): when nothing pairs two images (no common name
     suffix, no common size), every image of the target root gets the crowns. It used to be one
     image by position.
   - **Shapefile import:** each feature goes on every image that covers it (import option,
     default), placed by that image's own georeference. Matching starts with a quick "fully
     inside" prepared-footprint test. The CRS step is shared by the images of one feature.
     Points stay (n, 2) arrays to the writer: 36 M BCI vertices are 0.6 GB as arrays against
     ~5 GB as lists, and the worker's `finished` signal is `object`, not a `dict` deep-copied
     to a QVariantMap.
4. **ImageEditorDialog** applies non-destructive per-image edits saved as **.ax** sidecars.
5. **MachineLearningManager** trains sklearn models from polygon labels and/or applies a
   model during CSV export. Heavy pixel math is offloaded to **performance.py** when available.
6. Export (CSV / EXIF / thumbnails / images) runs in **background QThread workers** so the
   UI stays responsive.

## Core concepts (read this before editing)

### "Root" — the fundamental navigation unit
A **root** is a logical group/batch of related images treated as one synchronized frame.
Examples: 10 consecutive multispectral bands from one capture, or one phenocam timestamp.
- `current_root_index` — 0-based slider position across all roots.
- `root_offset` — a fixed index shift used in **dual-folder mode** to align a multispectral
  root N with the corresponding thermal/RGB root N+offset (two capture sets, one sensor lags).
- `root_coordinates` — `{root_name: {latitude, longitude}}` from GPS EXIF, drives the folium map and the
  *Lat*/*Long* of the CSV (`_csv_coordinates`). It goes by name, so it is emptied when the tab gets other
  images, and for each root that a new batch size gives other images.
- `root_id_mapping` / `root_id` — stable numeric IDs per root, persisted so CSV rows are joinable.
Navigation (`next_group`/`prev_group`/`_jump_to_index` → `load_image_group`) swaps which
images are shown and reloads that root's polygons.

**Fix** (`_ZoomBar`, on by default) takes the zoom and the place from root to root. `_jump_to_index` reads the place from a viewer
before each new root, so read it with `ImageViewer.middle()`, never from the screen: that is the exact place `centerOn` was
given, as long as the view stands there. Qt puts a view on whole pixels, and shows or hides its scroll bars a moment *after* the
picture is in its place. A viewer therefore keeps its middle when its size changes (`AnchorViewCenter`). To keep another point in
place, as the wheel does, send it a `LayoutRequest` first: its scroll bars come or go at once.

### Two loading modes
- **`dual_folder`** — two synchronized folders (e.g. multispectral + thermal/RGB) aligned via `root_offset`.
- **`rgb_only`** — a single folder or hand-picked file set (RGB or stacked bands).
`ImageData` auto-detects type from shape/dtype/filename: 3-channel → RGB (or thermal if
`_IR` suffix + uint16); single-channel → multispectral (or thermal if `_IR`).

### `.ax` files — non-destructive edits
Every image edit (crop, rotate, brightness/contrast via histogram matching, resize,
**band-math expression**, false color, registration matrix, per-pixel classification) is
stored as JSON in a sidecar `<image>.ax` (or in the project folder). Nothing is written
back to the raw image. The canonical application order is
**crop → rotate → histogram/CLAHE → resize → band_expression → appended_bands** (see
`ProjectTab.apply_aux_modifications` for the display path and `ProjectTab._apply_ax_to_raw`
for the export path — both are replayed by `MachineLearningManager` too via `_apply_hist_local`).
`.ax` edits can be applied to one image, a group, or all images.

**`appended_bands`**: the Image Editor's Append (+) button turns a live classification result
or boolean/numeric band expression into a *permanent extra band*, stored as
`{"type": "classification"|"boolean_expression"|"band_expression", "index", "expression"?,
"model_name"?, "label_names"?}`. Only the reference/expression is persisted — the pixel data is
regenerated on every replay. A classification entry therefore needs the ORIGINAL sklearn model
back in memory (`ProjectTab._get_sklearn_bundle()` → `self.random_forest_model` or the
class-shared `ProjectTab.shared_random_forest_model`) to re-run prediction; that state is
runtime-only and never persisted, so restarting the app (or never re-loading the `.pkl` this
session) makes every classification-type appended band silently vanish from every consumer
(CSV, ML training, image export) unless the caller checks `_record_appended_band_error`'s
counter — see the channel-order/silent-failure gotchas above.

**Histogram matching is applied EXACTLY ONCE per image**, inside those two functions.
Renderers must never re-apply it: `_render_with_viewer_stretch` receives arrays that have
already been through the replay, and a second pass there used to make the viewer disagree
with CSV/ML export (it also dropped the NoData mask). `ProjectTab._apply_hist_match` is the
single canonical implementation — the editor and `MachineLearningManager` delegate to it.

### Band-math expressions
User expressions like `(b4-b3)/(b4+b3)` (NDVI) or named indices (`GCC=b2/(b1+b2+b3)`) are
evaluated in float32. Two engines:
- `utils.eval_band_expression` / `process_band_expression` — pure-NumPy reference impl,
  supports arithmetic, comparisons, logical ops, and reducers (mean/min/max/std/median/clip/where/…).
- `performance.FastBandMathEngine` — NumExpr-accelerated with a NumPy fallback; used on hot paths.
Bands are referenced `b1..bN` (also uppercase). Prebuilt veg-index helpers live in `utils`
(`calculate_exg/gcc/bcc/gbd/wdx/shd`).

**`b1` IS RED, everywhere, for every loader.** `eval_band_expression` itself is purely
positional (`b1` = array channel 0), so every caller must hand it an array whose first three
channels are already R,G,B. The one way to do that is
`utils.to_rgb_band_order(arr, channel_order)` driven by the loader's real provenance
(`ImageData.channel_order` / `_Lite.channel_order` / `ProjectTab._last_export_channel_order` /
`ImageEditorDialog._editor_channel_order` / `MachineLearningManager._current_channel_order()`).
Two idioms that used to do this and must never come back: an `if C == 3: swap` shape guess
(right for cv2, silently backwards for tifffile), and rewriting the expression STRING via a
`__B1_TEMP__` placeholder (only ever handled b1/b3, so `b4`+ on a wider stack addressed the
wrong plane). Bands 4..N are NEVER reordered — their index is their identity.
`utils.swap_b1_b3_tokens` survives for a hypothetical one-shot migration of stored expressions
only and must not appear on any live pixel path. Pinned by
`canopie/qc/test_band_convention_contract.py`, which drives the viewer replay, the export
replay, `process_polygon`, the Image Editor and the ML manager on the SAME image delivered
under BOTH provenances and requires one number.

### Polygons
Stored hierarchically: `all_polygons[group_name][image_filepath] = [ {points, image_ref_size, root, class, ...}, ... ]`.
- `points` are raw-image pixel coordinates.
- `image_ref_size` records the image dimensions when drawn, so polygons remap correctly onto
  cropped/resized/rotated versions.
- `group_name` = a label/category (e.g. "canopy_mask", a species); `class` = optional per-polygon label.
- `found_by` = "Find canopy" marks an outline the search placed (`canopy_finder_dialog.save_found_record`); the
  user's own have none.
On disk each is a `*_polygons.json` sidecar in `<project>/polygons`. That folder, once it holds a file, is all that is
read when the project is opened; only without one are the polygons embedded in `project.json` used (projects of older
versions). So a writer takes the folder from `ProjectTab.polygons_folder()`, never from its own `os.makedirs`: in such a
project it first gives every polygon its file, or the first one written would be the only one left.

**The polygon files are read when needed and written a little later.**
- Opening a project reads `_overview.json` (coarse outlines) and makes a `polygon_lod.LazyPolygonRecord` of each polygon.
  Its file is read when something asks for the outline or the properties (for many: `polygon_lod.materialise_many`). A
  file that cannot be read just then (`rec.unread`: a sync program holds it) is tried again the next time. Who writes an
  outline asks `polygon_lod.need_outline(rec)` first, and `dump_sidecar` refuses to replace a file by a polygon without
  one: a save once emptied such files.
- The overview is a cache. A sidecar newer than it is read itself at opening (`_load_polygons_from_dir`). So an overview
  written in the background gets the time at which its records were taken: `write_overview(taken=folder_time(folder))`,
  and it never replaces a later one.
- It is more than a cache when two images of the project have one file name, in two folders. The file of a polygon has
  that name, not the folder, so only the overview says which of the two it is on. A file newer than the overview goes to
  the image the overview names, and in such a project a save writes it at once (`_names_twice`).
- A save (`save_polygons_to_json`) leaves the polygons alone that are as their files say (`rec.unchanged`: never read, or
  the same as when they were read, and the file too). They are neither read nor compared: that was 9 to 20 ms for each. So
  a change need not be marked to be saved, but read a record before you change it: the file is read over it otherwise. In
  another folder they get a copy of their file (`rec.copy_to`).
- A root marked as changed (`_dirty_polygon_roots`) is saved on the way to another root and at a refresh:
  `save_polygons_to_json(root)`. The overview then waits until nothing is loaded or drawn (`_overview_soon`): 35 MB and 5 s of work for 32,770 polygons.
  It is dropped when the tab has another project by then, whose polygons may not be read yet.
  The set of marked roots does not exist before the first change, and the save then takes every root for changed. Callers
  that save what they changed themselves rely on that, so do not create the set earlier.
- A change is marked (`_mark_polygon_dirty`) and written by the quick save, from 200 ms later and a tenth of a second at
  a time (`_flush_some_dirty_polygons`). Who reads, moves or leaves the files calls `_flush_dirty_polygons()` first: the
  undo of a bulk copy, saving to another folder, the backup before a crop, closing the project, quitting. A save that
  failed stays marked. No threads for these small files: on Windows they are no faster to write, and far slower to rename.
- Compare the paths of images with `polygon_manager.norm_fp`, never as text: a shapefile import stores `C:\a\b.tif`,
  `project.json` and the viewers have `C:/a/b.tif`.

**Drawing them.** The outlines of an image with 1,000 or more are drawn by `_draw_groups_chunked(hold_paint=True)`, 400 in
a turn of the event loop, and shown together at the end. Such draws take turns (`_draws_waiting`), the window under the
mouse first. `load_polygons(part=n)` is slice *n* of one: what holds for the whole viewer is set by slice 0 and the
filter's colours at the end. An `EditablePolygonItem` is made 15,000 times in a refresh, so nothing in its `__init__` and
`itemChange` (8 calls for a new item) may ask Qt for more than it needs, and `shape()` makes its path when first asked.
A record that was read keeps its coarse outline for this until its points are replaced (`rec.display_holds`): replace the
list of points, never change it in place.

**Painting them.** One item, `image_viewer.PolygonOutlines`, paints all polygons of a viewer in one call; an
`EditablePolygonItem` in a viewer paints nothing (`ItemHasNoContents`). In a hyperspectral scene all 1,300 crowns are in
view at any zoom, and an item that paints itself costs ~45 us a frame. So Qt does not repaint a polygon by itself any
more: whatever changes how one looks must go through `update()`, `prepareGeometryChange()` or `itemChange`, which tell the
painter. Set `_pen_base = None` before `update()` when the colour changes. `boundingRect()` is the outline alone, for the
mouse; what is painted again is `_box()`, with the label. A name is drawn as text once, and its picture used from then on
(`_label_picture`); the names come after all outlines. A view that is moved paints only the crowns in the two strips that
came into it (`ImageViewer._to_paint`). After adding or removing many items without an index call `index_scene(scene)`,
never `setItemIndexMethod` alone: a new index does not know how large the scene is, and every move of the mouse then asks
every crown.

A refine pass (`_refine_visible_polygon_lod`, 15 ms) looks at all crowns in view once; the next passes take what it left
(`viewer._lod_left`), and stop when the view has moved on.

**What is drawn is not what may be saved.** With `is_lod_geometry` an item holds a simplified outline. Whoever stores or
copies the outline of an item calls `ImageViewer.ensure_full_geometry(item)` first (for many, `read_outlines(items)` before
that) and leaves the item out when it says False. That goes for those that only move along with the one under the mouse
too (`handle_undoable_move_batch`).

**Many polygons at once.** What changes many outlines does it in `ProjectTab._outlines_together()` (drawn and saved
together, at its end), what deletes many in `_bulk_polygon_delete()`, and what selects many in
`ImageViewer.bulk_selection()` (one `selectionChanged`, whose handler looks at every crown). Undo and redo go through
`ProjectTab.undo()` / `redo()`, which open the first two; `undo_stack.redo()` itself took 18 s for 3,500 crowns, not 1.

**Lists of polygons.** `polygon_list.PolygonList` is the Polygon Manager's list for the other windows (ML manager, Find
canopy, Annotate crowns). A double-click zooms, and a right-click opens the manager's own menu
(`PolygonManager.open_group_menu`). A window works on `selected()`: the rows selected and listed. One that the search or
*Only in view* hides is not among them. The window fills it with `set_rows`, without what a filter of the Polygon Manager
left out (`polygon_manager.polygon_filter`), and again whenever `ProjectTab.update_polygon_manager` runs. Find canopy
passes `on_pick` / `on_open`, as it goes to a crown its own way.

**A list and the viewers hold the same selection.** One rule for every list, in `polygon_manager.py` (the Annotator's
table takes one row at a time and needs none of it):
- *List to viewers.* `rows_picked(list)` is None when the current row is the only one selected: the viewers select that
  polygon alone and go to it. Otherwise it is `{name: selected}` of the rows listed, and
  `_select_group_in_viewers(rows=...)` selects just these; polygons that are not listed stay as they are. A click comes
  from `itemClicked`, the rest from `follow_keyboard_rows`, which acts only while a key or the mouse button is down: a
  list just filled makes its first row the current one when it gets the focus, and the image must not move for that.
  Ctrl+A is not carried to the image (thousands selected make it slow).
- *Viewers to lists.* A press, `ImageViewer._ctrl_release` or a box (`tell_selection`) goes to
  `ProjectTab._select_in_lists`, `highlight_group` of each open window and `highlight_rows`. Ctrl is passed along
  (`additive`), never asked of the keyboard: it may be let go before the mouse. A list with every row selected, as it
  opens, takes what the viewers have selected (`chosen`).
- The polygons *in view* are looked for again when a viewer moved (`views_key`) or `look_again(project_tab)` was called:
  by what draws, hides or reshapes polygons.

**Selecting several on the image** (Ctrl) is the viewer's work, not the polygons': `EditablePolygonItem` and
`EditablePointItem` ignore a press with Ctrl, and `ImageViewer._ctrl_release` adds the polygon clicked or takes it out,
or adds what the box touched, also where the zoomed-out tiles draw the crowns. An item that accepts a press must get its
release: `mouseReleaseEvent` once returned before Qt saw it, so the item stayed the scene's mouse grabber and took every
next click. The release of a drag of the image is not handed to `QGraphicsView`, which takes a short, quick one for a
click beside the polygons and drops the selection.

**Drawing modes** (`ProjectTab.toggle_drawing_mode`, Alt+D): polygon, point, rectangle, circle,
smart_canopy, random_points. Every non-point mode MUST be listed in
`ImageViewer._is_point_drawing_mode`, or it is silently treated as point mode. **Smart Canopy**
is a brush (as in RoosterFly): Shift+click/drag starts a session, later clicks/drags add strokes,
Ctrl+drag erases, `[`/`]` size the brush, `-`/`+` (or Alt+scroll) set how far the crown may grow
past the paint (`CanopyParams.grow` x brush radius — the only reach, so it never runs away),
Backspace undoes a stroke, Esc cancels. Defaults are optimised on BCI crowns for ~10 clicks inside
a crown (brush ~1/6 of the crown radius, grow 4: F1 0.84 held out). Existing polygons and erased
bands win over paint — crowns never overlap. Strokes are kept in scene
coordinates (`_sc_strokes`) and after each one `_trace_smart_canopy` re-selects the crown from all
of them: it reads the *displayed* pixels — the sharp COG viewport tile when it is shown, else the
pixmap — and calls `canopy_tracer.select_canopy` (a GrabCut graph cut seeded by the paint; erased
bands, polygons already in the viewer and everything beyond a reach around the paint are hard
background). The yellow preview is `_sc_sel_item`. Only **Enter** (or right-click) commits: the
outline goes through the ordinary `add_polygon_to_scene` / `polygon_drawn` path, so ProjectTab's
name dialog opens then, and it is saved, undone and exported like a hand-drawn polygon.

**Vertex editing** drags handles (at most 100 per outline, `start_vertex_editing`); a drag pulls every
vertex within `VERTEX_SOFT_RADIUS_SCREEN_PX` (`[`/`]` while editing) along with a smooth falloff —
`_vertex_drag_begin` fixes the weights at the press, `_apply_vertex_update` moves the vertices in
place (`EditablePolygonItem._set_vertex_points`) and the handles with them; Shift+drag moves one
vertex.

**Edit size** (`size_editor.py`; right-click > *Edit size*, `ImageViewer.start_size_editing`) and the `+` / `-` keys
make a polygon larger or smaller and keep its shape: `ProjectTab.scale_polygons` scales the record's exact points about
the middle of their box, in the FULL-raster basis (`polygon_basis_hw`), and draws the item from them with
`image_points_to_scene` — never by way of the preview's size: on a COG that once put the outline in the image's corner.
(The keys used shapely's buffer before: a margin of one width all round makes a crown round, closes its bays and gives
it other vertices at each press.) One `ModifyPolygonCommand` per polygon, one undo step per press or drag;
`ModifyPolygonCommand._apply_state` loads a lazy crown before writing its points and drops its stale
`lod`/`display_points`. The item gets a copy of the outline, not the command's: a vertex is dragged in place. During a
drag the item is only *drawn* larger (`QGraphicsItem.setScale`) and carries `size_preview`: nothing may store its
outline then (`ProjectTab.update_all_polygons`, the autosave). Enter or a click beside the polygon keeps the size. Esc
(`SizeEditor.cancel`) undoes the editor's own steps (`note_step`) while the last thing done is one of them, and takes one
under something else, such as a move, back by its factor. It never compares sizes on screen: the outlines drawn when
zoomed out are simplified ones, up to 1.3 % smaller.

**Auto Canopy** (`canopy_auto.py`, every crown in a region found automatically) is **not wired into
the app** — it was removed from the toolbar after testing (held-out BCI crown F1 ~0.57–0.60 against
0.84 for Smart Canopy by hand). The engine, its tests (`canopie/qc/test_canopy_auto.py`) and the
optimiser (`scripts/optimise_auto_canopy.py`: dense blocks from a project's polygons or a crown
shapefile, `--auto-align` to shift a crown map drawn on another orthomosaic onto this one, random
search with a held-out split) remain for offline work. Diagnostic on BCI (held-out crown F1): found
centres 0.57, true centres 0.66, true centres and sizes 0.77; `SIZE_MODEL_BCI` (ridge on
`size_features`) predicts each crown's size well (correlation 0.75), but finding the centres is the
limit.

**Claude connection** (`claude_connection.py`, opened by `ProjectTab.show_claude_connection`): the API key or
login for all that asks Claude, kept by `crown_annotator_dialog.save_connection`. `check` tests a key with
the list of models (free) and a login with one short question. A window gets it with
`crown_annotator_dialog.connect(pt, parent)`, which opens the connection window when nothing is set up.
`canopy_finder_dialog.ClaudeWorker(ask)` is the thread both Find canopy and Annotate crowns ask on; its engine tells it
`progress(done, total, $ so far)`.

**Crowns drawn again after Find canopy** (`crown_redraw.py`, no Qt; the tick in `canopy_finder_dialog.py`).
`_on_result` leaves the saving of these rows to `_save_waiting`; `_start_redraw` hands them to `ClaudeWorker`
(`crown_redraw.run`, five dates per question, answers kept in `<project>/crown_redraw_cache`), `_apply_redrawn`
puts an answer into its `Result` (the registered outline stays in `extra["before_redraw"]`), and `_after_search`
goes on as without the tick. The tests (`canopie/qc/test_crown_redraw.py`) call no model.

**Annotate crowns with Claude** (`crown_series.py`, no Qt; window `crown_annotator_dialog.py`; Modules menu): the status
and leaf cover of crowns on every date, and the project's own fields. It asks the way that worked for the redraw.
1. The window makes a `Tree` for each row selected in its list, with a `Shot` for each image ticked, in the order
   listed. `_plan` leaves out the dates that have every value ticked (*Ask again* takes them too), and what Claude said
   of a crown in Find canopy (`<project>/crown_redraw.csv`) is taken over without asking.
2. `run` asks about a crown on up to `GROUP` (5) dates at a time: the outline to follow in yellow (`ref.jpg`), a
   close-up per date at the same ground size, the last picture of the question before, and the answers so far. The
   questions of a crown follow each other, those of several crowns run side by side. Answers are kept in
   `<project>/crown_annotator_cache`, by picture and text.
3. When a tree died is not asked: `death` reads it from the series (dead or gone on the last dates without a break), and
   `derive` works out the days dead and the leaf age. An answer the series contradicts is marked (`Answer.check`).
4. The answers are written as they come, as Annotator values of each polygon. A value that is there, typed or imported,
   is not asked for and never overwritten unless *Ask again* is ticked, also one the Annotator cannot read ("felled
   2019", "~40%"; `_text`). A status typed there counts in `death`. A property of 0 to 1 gets fractions (`as_fraction`);
   for any other range that the answers do not fit in, the window asks (`_widen`, `_to_slider`).
The outline followed is the one on the image the user picks, else the one followed before, else the one drawn first by
hand (the oldest `last_modified` without `found_by` or a "redraw status"). `estimate` gives the price before anything is sent (`PICTURE_TOKENS`, `ANSWER_TOKENS`… are from real answers).
The fields are in `crown_annotator.DEFAULT_FIELDS`; `<project>/crown_annotator.json` (version 3) keeps what is set in the
window. A flight of raw frames can be a date: `raw_frames.stitch_for_annotator` puts the crown together. The tests
(`canopie/qc/test_crown_series.py`, `test_crown_annotator.py`) call no model.

**Outline crowns with Claude** (`crown_outliner.py`, no Qt; window `crown_outliner_dialog.py`; Modules
menu): a vision model finds the trees, Smart Canopy draws their edges. The engine works in raw file px.
1. `prepare` cuts the area (what is on screen, a polygon or the image) into pictures (`plan_pictures`) in
   which an ordinary crown is `CROWN_PX` (197) px wide, with a margin around the area. A picture has at
   most 2000 px a side and 4784 patches of 28 px: Claude shrinks a larger one and answers in the shrunken
   pixels. `look_of` / `make_photo` stretch the colours and even out the light. The example picture is
   the spot with the most crowns drawn by hand (6 or more); from 20 on, their widths are told too.
2. `ask_claude` sends each picture once, over HTTPS (`_ask_api`) or through `claude -p` and its Read tool
   (`_ask_cli`), which compresses a picture to about 500 KB first. Key and login: *Claude connection* above.
   Answers are kept in `<project>/crown_outliner_cache`, by picture, text, model and effort.
3. `trace_clicks` runs `canopy_tracer.select_canopy` for each tree, with a brush of 0.6 x a user's and the
   clicks of the trees around it erased. `merge_seams` keeps a tree marked in two pictures once,
   `leave_out` drops trees outlined already, `tidy_outlines` removes overlaps. In `MODE_OUTLINE` the
   outlines are Claude's own.
4. The dialog maps the crowns back (`view_alignment.raw_to_record_pts`) and adds them with
   `ProjectTab.import_polygons_bulk`, in one undo step. Their property `outlined_by` keeps them out of the
   example picture and out of the comparison below.
5. The refine pass (`refine`, `Options.refine`) is a second look. `_look_closer` shows every crown in a
   close-up (`close_up`: 840 px, twice as wide as the outline it has, a yellow cross on the tree), eight to a
   question, and Claude draws its border again. The old outline stays when the answer is missing, off the
   cross, tiny or wider than a crown can be; one that reaches the edge of its picture is asked for once more
   from further away. `snap_to_edge` lays the line on the leaves with Smart Canopy (mode clicks only).
   `_search` then shows pictures twice as fine with the outlines so far in cyan and asks for the trees that
   have none, which get close-ups too; `one_each` makes two outlines of one tree one. What ends the pass
   early (no credits, three failures) is `Result.problem`, and the crowns keep the outlines they have.
   `Options.only_refine` runs it alone on crowns made before: `Result.names` tells whose new outline each one
   is, `Result.same` which crowns turned out to be part of another. `<project>/crown_outliner.json` keeps the
   areas every crown was given (`made`); one with another area was corrected by hand and is left alone.
6. `estimate` says before a run what it sends, costs and takes (`Outlook`). `TOKENS`, `THINKING` and `SPEED`
   hold the rates per million picture px, from real answers; how many close-ups there will be follows from the
   widths at *Most crowns are* (`_fill`). Every answer adds a line to `usage.jsonl` in the answers' folder; from
   three of the same model, effort and kind on, those count instead.

The wording of `instructions` was tested on hand-drawn crowns (129 in closed tropical forest: 79 % found,
mean IoU 0.68 with Opus 5.6 at a high effort), so measure again after changing it. The window does that: with
*Leave out trees that are outlined already* unticked, it tells how many of your crowns were found and their
mean IoU. The refine pass (`close_up_text`, `search_text`) was tuned with Sonnet 5.6 at low effort on one half
of a plot; on the other half (111 crowns, asked once) it found 78 instead of 54, mean IoU 0.63 instead of 0.44.
The first pictures were coarse there, 8.1 cm per pixel; at 5.3 cm the first pass alone found 69 (0.55).
The tests (`canopie/qc/test_crown_outliner.py`) call no model: a local server answers from the picture it
is sent, so a wrong scale or offset puts the crowns in the wrong place.

**Point items carry SUB-PIXEL precision, and must keep it.** `EditablePolygonItem.polygon`
holds genuine scene coordinates; `EditablePointItem.points` is pixmap-LOCAL instead, so a true
scene position is `item.mapToScene(QPointF(*item._scene_xy(p)))` -- BOTH steps (`_scene_xy`
converts pixmap-local -> item-local; `mapToScene` adds the `pos()` Qt's default drag
accumulated). `ImageViewer._scene_to_pix_local` used to `floor()` that storage to a whole
PIXMAP pixel. The saved coordinate is a float in the FULL-RASTER basis, so one pixmap pixel is
one raster pixel only at 1:1 -- under an `.ax` resize (measured: a 2064x1544 capture displayed
at 50x33) it is 41 x 47 RASTER pixels, and the reload quantised the user's drop position away:
24/24 dragged points moved 19-61 raster pixels on the next refresh, and a freshly drawn point
could jump a whole pixmap pixel because the load-side round trip (`stored * pm_w / ref_w`)
lands a hair below the integer it started from. Pinned by
`canopie/qc/test_point_drag_refresh_stability.py`.

**The point PREVIEW and the committed point must come from one builder.** There are two
point-preview call sites in `ImageViewer` -- `update_temp_drawing()` (after each click) and
`mouseMoveEvent()`'s hover branch (the marker that follows the cursor) -- and they used to
carry two independent copies of the same math. Making the finalize side sub-pixel updated only
the first; the hover copy kept `int(math.floor(...))`, so the marker sat on the top-left corner
of the containing PIXMAP pixel while the committed point kept its true fractional position, and
it visibly jumped the instant the point was committed ("the temporary pixel point and the final
drawn point not matching"). Measured with the real handlers on the reported image
(IMG_0402_stacked.tif, 2064x1544): 0.93 scene units = **16.6 screen px = 38 raw raster px**
under an `.ax` resize to 50x33, 0.4 screen px with no `.ax`. Both preview sites now call
`ImageViewer._point_marker_path`, which must stay the single source of that geometry --
it has to place the marker exactly where `EditablePointItem.paint()` will draw it
(`QRectF(*_scene_xy(p), 1, 1)`). Note the temp item and the point item are NOT in different
coordinate spaces (both are scene children at pos (0,0), identity transform) -- that was
measured and refuted, and is pinned so a future reparent cannot reintroduce the symptom.

**An `EditablePointItem`'s grab region is centred ON the point.** `shape()` uses
`addEllipse(QPointF(sx, sy), POINT_GRAB_RADIUS, POINT_GRAB_RADIUS)`. The four-argument
`addEllipse(sx, sy, 6, 6)` it replaces INSCRIBES the ellipse in that rect, so the region was
centred on `(sx + 3, sy + 3)` and the point sat outside its own grab region -- measured, for a
point at (40, 25) the region spanned x 40.1..45.9 / y 25.1..30.9 and `scene.itemAt(exact point)`
returned the pixmap item. That was "to move the points the pan has to be further away from the
point and not exact". Both copies of the shape geometry (the cached one in
`_invalidate_point_cache` and the fallback inside `shape()`) must stay identical. Pinned by
`canopie/qc/test_point_preview_matches_final.py`.

There is **no in-memory undo transaction system for polygons** beyond the QUndoStack in
ProjectTab/ImageViewer + file versioning — be careful with bulk operations.

### project.json
Saved at `<project_folder>/project.json`. Key fields:
`project_name`, `mode`, folder paths (`multispectral_folder_path` / `thermal_rgb_folder_path` /
`rgb_folder_path`), `root_offset`, `current_root_index`, `batch_size`,
`multispectral_root_names`, `multispectral_image_data_groups` (root → file list),
`root_coordinates`, `root_mapping`/`root_id_mapping`, and `all_polygons`.
`MainWindow.load_project` requires at least
`{all_polygons, current_root_index, root_offset, root_coordinates}` to accept a folder.

### root_mapping.json
Beside `project.json`: per root number, the images of the root and those of its partner in the second
folder (format: top of `root_mapping.py`). `ProjectTab.map_matching_roots` numbers the roots and writes
it at once (offset, filter, both saves); a save puts a copy into `project.json["root_mapping"]`. The
polygon import and "Correct polygons" read the file: `dir`, `files`, `RGB`, `thermal` must keep their
meaning, and no key may be anything but a root number.

What it decides when a project is opened (`ProjectTab._restore_saved_roots`):
- **`rgb_only`**: nothing, except which images "Filter Similar Images" took out since the last save.
  `project.json` holds the groups and is the truth; the mapping can be older. (Projects from before the
  groups were saved take their roots from it.)
- **`dual_folder`**: which images belong together, and what was filtered out: `project.json` has only the
  folders and the offset. The offset is counted from the first pair, so pairs hold when files are added
  or deleted.
- An image that is not there now stays in its root: its drive may be unplugged. When the (first) folder
  itself is not found, nothing is opened, and nothing is written from that empty tab: no
  `current_folder_path`, no save.
- Mappings of the first versions (no `folder1`/`folder2`) say nothing about images: groups or folders do.

A polygon's `root` is that number too, and `load_polygons` hides a polygon whose number is not its
image's. The number in a file, and in `_overview.json`, is that of the day it was written: no file is
written when the filter, a batch size or a folder changes the roots (32,000 files took 14 minutes; the
virus scanner of Windows checks each one when it is first opened). The numbers in memory are set from the
images then, and when a project is opened (`_number_polygons_by_image`; lazy records pin it). So **what
reads a polygon file takes the number of its image, never the one in the file** (`_sidecar_root_id`;
`_images_of_polygon_files` says which image a file is of).

Polygons are filed under the whole path of their image. Those in a folder that is not the project's any
more go to its image of the same file name (`_polygons_by_image`): after "Change Folders Path", and at
opening, because `_overview.json` can name another folder than `project.json` does (Ctrl+Q writes the
first, but the folder only a save of the project). Layers and viewer alignments are filed under whole
paths too: `_images_moved` takes them along when the folder is changed.

## Threading model

- **Image loading**: `loaders.ImageLoaderWorker` (QObject) + `_ImageLoadRunnable` (QRunnable)
  on a `QThreadPool`; results delivered via Qt signals (`image_loaded`/`finished`/`error`).
  OpenCV thread count is pinned to 0 inside runnables to avoid oversubscription.
- **Export**: CSV/EXIF/thumbnail/image exports each run in dedicated worker threads defined
  inside `project_tab.py` (`ExportWorker` for CSV, `ExifExportWorker`, `ThumbnailExportWorker`,
  `ProjectImagesExportWorker` for "Export Project Images"). They emit progress/finished signals
  surfaced by `ExportManagerDialog` (a singleton, non-modal, multi-export status panel);
  ProjectTab methods often **return `None` when work went to the background** and a path when it
  completed in the foreground — respect this contract when wiring new callers (MainWindow relies
  on it to decide whether to show a popup). "Export Project Images" prompts via
  `export_images_options_dialog.ExportImagesOptionsDialog` (format/band-order/EXIF/background) —
  the same options dict must reach BOTH `ProjectImagesExportWorker.__init__` (background) and the
  inline `export_project_images` foreground loop, since they don't share code.
  A QThread worker returning `finished(path, ok, message)` should append any
  `_appended_band_error_count`/EXIF-copy/BigTIFF-fallback notes to `message` — that string is
  literally what `ExportManagerDialog` displays, so it's the only place those notes reach the user.
- **Cross-thread safety**: polygons are deep-copied (`_snapshot_polygons_by_group`) before
  export; all Qt widget updates are marshaled to the main thread via signals (see the
  status-bar logging handler in `main_window.py`).
- **A worker's class, and the QObject with its signals, belong at module level**, not inside the function that starts
  the worker. A class made there is garbage as soon as its worker is done; when Python cleans up before a queued
  message of it was delivered, the delivery is an access violation, with nothing but `processEvents` in the trace (the
  slider's thumbnails: `_ThumbWorker`, `test_remove_image.py`).
- **A loader says `done_one` once.** The progress window of a project that opens handles events while it is counted
  (`QProgressDialog.setValue()` of a modal window does that), so a second one of the same loader is answered inside the
  first, and with it the end of the loader's signals object, whose thread is already gone. PyQt then frees the hidden
  receiver of the signal twice: `abort()` in `QObject::~QObject`, no Python line, no message. Holds for any object that
  ends in another thread and sends one signal more than once to a slot that runs the event loop.
  After a cancel (`stop_event`) the first `done_one` ends the load, so the next root does not wait for images the
  cancelled one still reads (`load_image_group`, `test_root_slider.py`).
- **An image loader does not ask pyproj itself** (`shapefile_io._asked_by_python`). A thread of Qt's pool loses Python's
  side of it after every job. pyproj 3.7, the newest for Python 3.10 and 3.11, frees its context with that and keeps the
  pointer for the thread: the next question from there is an access violation. What runs in a `QRunnable` asks through
  `wkt_for_epsg` or `_crs_by_name`, or wraps its question the same way. A `QThread` that runs once may ask by itself.

## Performance & caching

ProjectTab keeps several LRU caches: `_pixmap_cache`, `_imgdata_cache`, `_raw_cache`,
`_export_cache`, `_scene_stats_cache`, and ImageEditorDialog reuses the parent's raw-image
cache. `performance.py` adds `FastBandMathEngine`, `FastSklearnPredictor` (batched, multi-core
prediction), `fast_polygon_mask` (OpenCV `fillPoly`), `fast_stats`, and `BatchPolygonProcessor`.
All of it degrades gracefully to NumPy/sklearn if NumExpr/Numba aren't installed
(`numexpr_available()` / `numba_available()`).

## Machine learning

`MachineLearningManager` samples pixels inside polygon ROIs (grouped by `group_name`),
trains one or more sklearn classifiers (RandomForest and friends; XGBoost/LightGBM if
present), tunes with Grid/RandomizedSearchCV, and writes `.pkl` bundles under
`<project>/Machine_learning_models/`. Feature order is fixed:
`red, green, blue, band_4, band_5, …`. A loaded model becomes
`ProjectTab.shared_random_forest_model` (see `MainWindow.load_random_forest_model`) and is
applied per-pixel during export via `ProjectTab._classify_array` / `_apply_sklearn_classification`.
`AnalysisOptionsDialog` collects export stats + index definitions; `RootOffsetDialog` tunes
the dual-folder offset.

### Which pixels are eligible for classification (inference must match training)

`train_models` never fits on every pixel inside a labelled polygon. It DROPS a sampled pixel
when any value in its window is non-finite, when any value in its window equals a declared
numeric NoData literal, or (for `window_size > 1`) when its window would leave the image.
`process_polygon`'s CSV `Class N %` columns exclude exactly those pixels too.

Every inference path must therefore exclude them as well — a median-imputed feature, an
edge-padded neighbour and a NoData sentinel are all rows the model was never trained on, and
predicting from one makes the screen and the CSV describe different pixel populations for the
same polygon. The single definition lives in `utils`:
`classification_invalid_rows` / `mark_ineligible_rows` / `window_edge_rows` /
`nodata_match_tolerance` (the tolerance ladder is copied from
`MachineLearningManager._build_training_row`, which is what training actually uses).

Mechanics: both `_make_feature_stack_for_model` copies (ProjectTab's and
ImageEditorDialog's) set ineligible rows to **NaN** instead of imputing them — NaN survives
`iter_tiled_feature_matrices`' row slicing and `apply_normalization`, and makes a caller that
forgets to filter fail loudly in `model.predict` rather than silently classify. Callers filter
with `np.all(np.isfinite(X), axis=1)` and write `utils.UNCLASSIFIED_CLASS_INDEX` (-1) for the
rest; `_colorize_class_map` renders a negative index as 0. The hand-built classification blocks
in `_apply_ax_to_raw` / `apply_aux_modifications` keep their own `nodata_fill` convention for
the exported label band but apply the same three rules. Computing the window-edge mask INSIDE
the builder is correct under tiling: `iter_tiled_feature_matrices` supplies halo rows and
discards exactly them, so only the image's true boundary is ever marked.

**Known remaining gap** (not fixed, measured): at `window_size > 1` with a *numeric* NoData
literal, `process_polygon` excludes a pixel only when its OWN centre is NoData (plus
non-finite anywhere in the window), while training and the feature builders exclude a pixel
whose window merely TOUCHES NoData. `_apply_ax_to_raw` zeroes NoData pixels before
`process_polygon` sees them, so process_polygon cannot detect them by value; matching training
there needs its NoData mask dilated by `half`. Covered by
`canopie/qc/test_classification_pixel_eligibility.py`, which deliberately tests NoData at
`window_size == 1` and the edge/non-finite rules at `window_size == 3`.

### Training augmentation + feature normalization

`MachineLearningManager.train_models` optionally augments training pixels and/or
normalizes features before fitting, via `MLAugmentationOptionsDialog`
(`ml_augmentation_options_dialog.py`), shown as one more wizard step right before
feature names are built. Two things to know before touching any of this:

- **Two parallel row collections, not one `is_augmented` mask.**
  `X_rows_report`/`y_rows_report` are pristine and are the *only* thing the
  holdout-metrics `train_test_split` calls ever see; `X_rows_train`/`y_rows_train`
  (aliased to the same list objects when augmentation is off — zero extra cost in
  the common case) are what actually gets `.fit()`ed. `ml_augmentation.assemble_pixel_rows`
  is the policy function deciding what goes into the train collection per pixel
  ("add" appends every successful augmented variant; "replace" always emits exactly
  one row, falling back to the pristine row if every variant failed). Never merge
  these into one array + a boolean column — Replace mode can legitimately touch
  every sampled pixel, which would shrink or exhaust an `is_augmented`-filtered
  holdout pool.
- **Augment the raw image, before bands/expressions are derived from it.**
  `_channels_in_export_order` returns copies and band-expression evaluation reads
  the raw image directly — patching only the extracted channels would leave
  expressions (e.g. NDVI) computed from unaugmented pixels while raw bands look
  augmented. `MachineLearningManager._select_bands_and_expressions` is the shared
  helper both the pristine pass and every augmented variant call, so this can't
  drift.

A trained bundle can carry a `"normalization"` key —
`{"method": "none"|"l2"|"zscore", "mean": [...]|None, "scale": [...]|None}`, built by
`utils.fit_normalization` and applied by `utils.apply_normalization` — recording how
features were transformed before `.fit()`. **Every place that later loads a bundle and
calls `model.predict()` on a freshly-built feature matrix must apply this same
transform**, since `_make_feature_stack_for_model` is *not* a universal choke point
(several sites hand-build their own `X`). As of this writing there are six such sites,
each taking a `normalization_cfg` parameter or reading `bundle.get("normalization")`
directly: `project_tab.py`'s and `image_editor_dialog.py`'s own
`_make_feature_stack_for_model` (covers `_apply_sklearn_classification[_with_indices]`
and both `.ax` "appended classification band" replay blocks), the hand-built main
classification block inside both `_apply_ax_to_raw` and `apply_aux_modifications`,
`ProjectTab._safe_predict` (the choke point for `process_polygon`'s three independent
feature builders), and `MachineLearningManager._predict_class_map_from_bundle`. Adding
a 7th classification call site anywhere means adding it to this list too —
`canopie/qc/test_ml_normalization_end_to_end.py` only covers three of the six
end-to-end; check the others by inspection when you add a new one.

## Conventions & gotchas

- **ProjectTab is huge (~26k lines) and central.** Most features are methods on it. Use grep
  to locate a feature by its menu label or action name in `main_window.py`, then follow the
  delegated `current_tab.<method>()` call into `project_tab.py`.
- **MainWindow delegates almost everything** via `hasattr(tab, "…")` guards — new ProjectTab
  methods are auto-reachable if you add the matching action.
- **Windows Unicode paths**: `ImageData` falls back to `np.fromfile` + `cv2.imdecode` for
  non-ASCII paths (plain `cv2.imread` fails on them). Preserve this pattern for any new image read.
- **Logging never writes user files by default**: `basicConfig` is monkey-patched to strip
  FileHandlers; a RotatingFileHandler writes to `%TEMP%/CanoPie/app.log`. `logging.raiseExceptions`
  is disabled for frozen builds.
- **Frozen/Nuitka builds**: `main.py` resolves the logo relative to `__file__` for Nuitka
  onefile; keep asset paths robust to bundling.
- **This IS a git repo** (`origin` → `github.com/Nathanborg/CanoPie`, branch `main`) — `git log`/
  `git blame` are real history here, use them. (Stale note from before the repo was fixed onto
  the right root — see the skill's "Repo setup" section for the incident.)
- **`from .utils import *`** is used widely; new shared helpers must be added to `utils.__all__`
  to be visible.
- **Channel order is provenance, not a format constant.** cv2 (`imread`/`imdecode`) always
  decodes to BGR; tifffile always returns the file's native order (never BGR). Code that treats
  "3-channel array" as unconditionally one or the other has repeatedly caused real R/B swaps —
  in histogram-match reference application, in `_channels_in_export_order`, in Export Project
  Images' save step, in thumbnail/segmentation-mask rendering. The fix pattern every time is the
  same: track the true order at the point of loading (`channel_order` on `ImageData`,
  `_last_export_channel_order` on `ProjectTab`, the `(img, channel_order)` tuple
  `ProjectImagesExportWorker._load_image_simple` returns) and branch on it, never assume.
- **A `try/except` that only `logging.warning()`s hides real, silent failures.** Multiple bugs
  this project has shipped were a feature working perfectly *when its precondition held* (a model
  loaded, an expression naming existing bands) and silently doing nothing otherwise, with only a
  log line nobody reads. The established fix pattern (`_record_rf_prediction_error`,
  `_record_appended_band_error`): track a count + a few sample messages on `self`, reset it at
  the start of each export run, and append a `WARNING: ...` note to that run's completion
  message. Apply this pattern to any new swallowed-exception path that affects export output.
  A polygon that is left out is told by name: `_note_no_rows(opts, ...)` keeps it, with the reason,
  in the options of that run (`opts["_no_rows"]`, so runs side by side stay apart), and
  `_no_rows_text` tells it at the end: of the CSV exports, Polygon Stats, Export Shapefile
  (`_no_statistics`) and the ML Manager's CSV (`_CsvExportWorker.lost`). Its training, thumbnails and
  masks begin with `_new_run`, note with `_lose` and tell with `_left_out`; a class without pixels is
  asked about before the models are fitted. A new early `return` in
  `process_polygon` needs that line too, or the polygon is missing without a word. When a polygon's
  window cannot be read the whole bands are read next; where they are too large for that, what is
  told is why the window failed.
- **Points of an image that is read in windows** come from `LazyChannels.read_around`: one window when
  they are near one another, else one for each group of near ones (`_AROUND_SIDE`), never the box around
  them all. What it gives is indexed like the whole image (`ch[y, x]`; a pixel that was not read is a
  KeyError, `PixelBand`), and `.local` is a small image to compute with: `process_polygon` computes the
  formulas on the points' pixels alone.
- **A function of one whole band in an expression (`mean(b1)`) is another number on a window.** So on an
  image that is read in windows it is written out first: `LazyAnalysis.of_image(expr)` gives the expression
  with the numbers of the whole image, which is read once for them, part by part. Whatever computes an
  expression on a window goes through it: the bands an `.ax` makes, the formulas of `process_polygon`, the
  expressions of a training. A remote image is refused there (an `OSError`, which is told as the reason of a
  polygon that is left out), and `fetch_bytes` says that there is something to wait for, so Inspect does not.
  Which bands an expression reads (`nodata.expression_source_bands`, for the pixels without data) is asked of
  the expression as it was typed: written out, it has lost the bands of its numbers.
- **What a CSV export in front of the user changes, it puts back in `at_end`** (`_then_put_back`): the
  export flag, its memory, its crash log, its job list, its window. So each new `return`, or an error,
  leaves the tab as it was. An export in the background does that in its worker.
- **A shapefile has one record for a shape, the CSV one row for each of its bands.** Both ways to a
  shapefile (`compute_shapefile_stats` for Export Shapefile, `export_shapefile_bundle` beside a CSV) join
  the rows in `shapefile_io.one_record_per_shape`: what differs between the bands gets their names before
  its own (`R_Mean`), and that in every shape of the file. The rows of a shape are found by its group and
  image, never by names, which repeat; so in these runs each row carries its group, and a point's row
  which of the stored points it is (`_group`, `_point`: a key that begins with `_` is no column). An
  attribute of a polygon that is called like a statistic of the run, with or without its band (`R_Mean`,
  `Mean`, of an imported shapefile), gives way to it. A `.dbf` takes some 2,000 columns (`MOST_FIELDS`); with more of them the
  statistics of the first band are written, and the message at the end says so.
- **Don't force `QFileDialog.DontUseNativeDialog`.** Every folder/file picker in the app
  (`main_window.py`'s Load Project/Load All Projects/model picker, `project_tab.py`'s Open
  Folder/Open RGB Folder/Save/Load Project/thumbnail-output/change-folder pickers,
  `machine_learning_manager.py`'s export-folder picker — 13 sites total) used to set this flag
  unconditionally, with no comment or documented reason at 12 of the 13 sites. Forcing Qt's own
  non-native dialog widget means every picker depends on Qt's `QFileSystemModel`/
  `QFileIconProvider` working correctly on this machine instead of the OS's native (COM
  `IFileDialog`-backed) picker; when that Qt-side path misbehaves the symptom is exactly "folders
  don't show up, and Cancel hangs the whole app" — reported across effectively every picker in the
  app at once, on plain local folders as well as cloud-synced ones, so it isn't simply "slow
  enumeration of a big/remote directory." **This was already diagnosed once before**, at exactly
  one of the 13 sites (`image_editor_dialog.py`'s "Select scikit-learn model bundle" picker),
  committed 2026-02-24 (`f93072bb`) with the comment "FIX: Removed DontUseNativeDialog to prevent
  Windows freezing on drive scan" — but the same fix was never carried over to the other 13 sites
  that shipped in that same commit, which is why the bug kept recurring. Removed the flag from all
  13 (kept the now-inert `options = QFileDialog.Options()` line and the `options=options` kwarg as
  harmless no-ops so the diff stays minimal) so every picker uses the native OS dialog. If a
  *future* picker genuinely needs Qt's own non-native dialog (custom sidebar, multi-selection UI
  beyond what `getExistingDirectory`/`getOpenFileName` support), document the reason right next to
  the flag — don't reintroduce it silently, and check this list isn't missing a new site.

### Remote COGs (`.cogref`)

A `.cogref` is a small JSON pointer (`{"canopie_cogref": 1, "url": ..., "size": ...}`, optional
`auth`) that stands in for a remote Cloud-Optimized GeoTIFF. The pointer's PATH is the image's
identity everywhere (caches, `.ax`, polygon sidecars, project.json), so `ortho.cogref` shares
`ortho.ax` with a local `ortho.tif`. `raster_reader.probe`/`open_reader` open it through
`remote_raster.RangeFile`: the header parse reads aligned 256 KB blocks (cached), tile reads fetch
exactly their bytes, adjacent tiles share a request and separate requests run in parallel. A
remote profile never uses memmap and always loads as a viewer/editor preview
(`_wants_preview`, `_load_editor_preview`), at a level whose download fits
`_REMOTE_PREVIEW_FETCH_BYTES` (`level_for_bytes`' fetch budget); the zoom tiles bring full resolution.
Size, transform and EPSG come from the remote header too (`shapefile_io._tiff_open_target`
inside `_raw_image_dims` / `get_geotiff_transform` / `epsg_from_geotiff`), so the polygon basis
is the full raster, never the preview, and the canopy finder reads `.cogref` window by window.
A pointer whose server answered that the file is not there (404, 410) is remembered (`remote_raster.gone(path)`, by the
pointer's path and time): `load_image_group` shows the other images without waiting for it and asks again beside them.
For `GONE_S` (a minute) `open_pointer` gives that answer without asking, whoever wants the image; `gone(path,
ask_again=True)` and `forget_outages()`, for what the user does to try again, end that.
Data portals: `remote_portal.py` (no Qt, no GDAL) finds a Hub site's org, searches it and classifies
items as stream / download / vector, downloads (zip-slip safe) and turns feature services (GeoJSON
pages), GeoPackages (sqlite3 + Shapely WKB) and GeoJSON into shapefiles; `portal_finder_dialog.py` is
the search window (rasters and vectors from Add Remote Images -- vectors imported by
ProjectTab.import_portal_vectors_when_ready once the viewers have their images -- and vectors from
Import Shapefile > From a data portal, i.e. PolygonManager.on_import_from_portal,
which hands the shapefiles to on_import_shapefile(file_paths=...)). LERC image services stream as
float32 data (`TileService.data`).
Satellite images are found in the same window: `remote_portal.search_scenes` asks the Planetary Computer's STAC search
(`SCENES_URL`, no login) for the scenes of a dataset (`PLANETARY_DATASETS`; its files must lie in one of
`PLANETARY_ACCOUNTS`) over a place, the newest 100, with the links of their GeoTIFFs. The window gives one item for each band
chosen of each scene, and `per_scene`, which sets *Images per root*. `RemoteImagesDialog.layers_over` says how
`ProjectTab.open_remote_images` opens the pointers: side by side, as layers over the first of each root, or over an image
on screen (`ViewerLayers.add`).
Tiled ArcGIS services (`remote_tiles.py`; pointer `"kind": "arcgis-tiles"`, made from a MapServer /
ImageServer URL or an ArcGIS item / Hub page): `raster_reader.probe` defers to `remote_tiles.probe` and
`open_reader` returns `TileServiceReader`, a `TiledRasterReader` subclass whose levels are the service's
zoom levels (level 0 = finest zoom with data, cropped to the extent, 4 bands RGBA) and whose I/O fetches
`.../tile/{z}/{row}/{col}`; size/georeference helpers in shapefile_io answer from the service (EPSG:3857).
OneDrive / SharePoint share links (`onedrive_kind`, or a pointer's `"provider"`) get a resolver:
`resolve_onedrive` tries the consumer shares endpoint and `?download=1` (and `/redir` -> `/download`),
keeps the first address answering a Range request with file bytes, and `_RangeSource` renews it on
401/403/410 (its token expires). Microsoft Planetary Computer links (`planetary_link`: the storage accounts in
`PLANETARY_ACCOUNTS`) get one too: `resolve_planetary` asks `PLANETARY_SIGN` for a signed address, which every reader of
the file shares until `SIGN_MARGIN_S` before it expires; then, or on a 403, `_RangeSource` gets another. Pointers hold
the link without its signature (`write_pointer` drops it), and `make_pointer` compares links that way. The name of a
Sentinel-1 file is the same in every scene: its pointer has that of the scene's folder before it (`_name_from_url`).
Google Drive links resolve to Drive's public download endpoint (`GDRIVE_DOWNLOAD`,
`confirm=t`; no key, file shared by link) or, when a key is set, to `files.get?alt=media`; the key comes from the app
(`remote_raster.set_default_api_key`, remembered in QSettings by the dialog and applied in
`MainWindow.__init__`) or `CANOPIE_GDRIVE_API_KEY`, is masked in every message and is never
written into a pointer. **File > Add Remote Images (URLs)…** (`remote_images_dialog.py`) runs
`remote_raster.make_pointer` per link and opens the pointers through
`ProjectTab.open_image_paths` -- the grouping into roots that File > Open Image files also uses.
CLI: `python -m canopie.remote_raster make <url> ortho.cogref`; measure with
`scripts/bench_remote_cog.py`; examples and user steps in `examples/remote_cogs/`.
Analysis: `_get_export_image` always gives a remote image the windowed `LazyAnalysis` (never a
whole read); an `.ax` step that needs the whole image (hist match, registration, classification,
up-size) is refused with that reason. `ProjectTab.iter_with_remote_prefetch` wraps the polygon
loops (`_process_file_batch`, ML `train_models` and `_CsvExportWorker` via
`MachineLearningManager._remote_prefetched`): items keep their order, and before an item whose
tiles are not in memory the tiles of it and the following items (`_REMOTE_PREFETCH_BATCH_BYTES`)
come down in one parallel round (`LazyChannels.prefetch` -> `TiledRasterReader.prefetch_rects`,
compressed bytes held in the reader's raw cache). Downloads report progress
(`remote_raster.add_progress_listener`) to the status bar's `StreamProgress`; each batch logs one
INFO line. Still refused: Export Project Images and exiftool. Inspect: a moving mouse downloads
nothing; a click reads its pixel in a thread, once (`_inspect_remote_later`), and when that fails
the value stays the preview's and the status bar tells why (`payload["why"]`).

### Display stretch: statistics and Stretch to view

Every display stretch takes its bounds from `canopie/stretch_stats.py`: the render engine
(`ProjectTab._compute_stretched_preview`, used by `_render_with_viewer_stretch` and the live
`_stretch_apply_preview`), the in-viewer `_StretchBar`, and the Stretch Viewer dialog
(`ImageStretchDialog._valid_range`). NaN/Inf, float sentinels (|v| > 1e37, ArcGIS
-3.4e38), -9999 and the file's effective NoData (`ProjectTab._stretch_nodata_values` →
`effective_nodata_values`, the .ax list UNION the GDAL_NODATA tag) never enter percentile,
±σ or min/max statistics. The statistics are a strided sample of the FULL-resolution stack,
taken before the display downsample (INTER_AREA blends a -9999 border into values no NoData
test can find). Zoom tiles are read raw from the file, so `_request_highres_viewport_region`
turns their NoData into NaN (`stretch_stats.nan_nodata_window`) before rendering them with the
preview's bounds. With no `.ax`, `apply_aux_modifications` still applies the declared tag NoData
for `.tif`/`.tiff`/`.cogref`.

**Stretch to view** (ENVI's "stretch to view"): the small ▣ square beside Auto on the in-viewer
stretch bar (`_StretchBar._btn_view`) is a ONE-SHOT action, not a mode. `ImageViewer.stretch_to_view()`
→ `ProjectTab._apply_view_stretch` computes the bounds from the on-screen part of the preview
(`stretch_stats.view_window`; the viewer's own percentile/±σ method, 0.5–99.5 % for a fixed range;
`_compute_stretched_preview(..., bounds_only=True)`), and applies them as an absolute stretch
(per channel for a composite) through `_on_viewer_stretch_applied`, so they are saved like a
stretch-bar change and stay while the user pans and zooms. Nothing is recomputed on view changes:
an earlier continuous version re-rendered every viewer and re-requested the COG zoom tiles on each
pan. Pressing it again stretches to the new view.

**Each band keeps its stretch.** `_save_file_stretch` also stores the stretch under the band it
shows in the `.ax`'s `band_stretches` (`{"<file band>": stretch, "composite": stretch}`), and a
band-bar click (`_on_band_bar_clicked`) restores that band's entry before falling back to the
default percentile stretch, so the values stay until the user changes them. Auto on the stretch bar
forgets the entry of the band on screen; Reset Image (`_clear_file_stretch`) forgets them all.

The Stretch Viewer's body is a scroll area bounded by the screen (`ImageStretchDialog.adjustSize`)
and its band combos are compact (`_compact_band_combo`), so a 298-band cube with long band names
no longer makes a window several thousand pixels wide.

### Viewer alignment (display-only "fake registration")

Images that cover the same ground on different pixel grids (orthomosaics with different
row/col counts or resolution, a small rotation, a residual georeference error, local
distortions) are aligned for DISPLAY and POLYGON PLACEMENT only: nothing is resampled or
reprojected.

- **UI:** the tiny ⌖ button beside **Fix** on the zoom bar (`_ZoomBar._btn_align`, menu built
  by `_build_align_menu`): *Align viewers to this image…*, *Align the layers of this viewer…*, Use
  alignment, Show matches, Clear. `AlignmentDialog` has the options and starts on **Match**:
  - images: this root or all roots (`ProjectTab._view_align_target_fps`), or the layers of the viewer:
    `layer_align.LayerAlignment`, a subclass, then takes the window's place (`take_over`);
  - spots: automatic (`view_alignment.pick_spots` on the in-memory preview, inside the overlap
    of the target footprints; a grid of cells for many spots), clicked
    (`view_alignment_dialog.ClickSpotsMode`), or the user's polygons on the reference
    (`_view_align_polygon_records`, the most spread ones);
  - the number of spots (3–60) and the fit (local or global).

  Each spot is matched in every target with the canopy finder's `CanopyFindWorker`
  (per-target `cfg` and `prior_affine` hooks in `find_in_target`). The spots are shown in
  `CanopyBrowser` (`browser_allows_save = False`), so spots that were not found can be dragged
  into place, then Re-fit, Re-match with this fit (the fit's local affine around each spot
  becomes its prior), or Apply. Apply switches Fix on.
- **Update with my polygons** (⌖ menu → `ProjectTab.refit_view_alignment_with_polygons` →
  `PolygonRefitDialog`): crowns under the same name on the reference and an aligned image are
  tie points the user checked by eye.
  - Copies the user never touched (within 0.5 px of the current fit) are left out.
  - A corrected copy pairs vertex by vertex, which fixes local rotation and scale. Otherwise
    (drawn twice, or the crown changed) its centroid is used.
  - The user picks the crowns, optionally together with the stored matched spots. Picked crowns
    have `keep` and are never dropped as outliers. Re-fit shows the between-spots error before
    and after; Apply replaces the stored fit.
- **Fit:** `fit_alignment`.
  - **Global:** `fit_similarity`, a weighted Umeyama over every spot point (a spot's weight is
    shared by its points) with leave-one-out outlier rejection.
  - **Local** (default): the global similarity plus a correction field. The residuals of the
    spot points are blended with Gaussian weights whose sigma follows the spot spacing, and
    fade to the global fit far from every spot. Outliers are rejected by leave-one-out
    against the field of the other spots. `loo_px` (each spot predicted by the others) is the
    error to expect between spots.
  - Plain data: `{"M", "local"}` warps, `warp_forward` / `warp_inverse` (fixed point).
- **Model:** `global.ax` → `"view_alignment": {"sets": {id: {"reference", "root", "enabled",
  "targets": {fp: {"M", "local", "mode", "rms_px", "loo_px", "n_used", "spots", ...}}}}}`.
  - The warps map reference **raw file pixels** → target raw pixels. Records are fractions of
    the post-.ax frame and anisotropic after a crop, while raw pixels survive later .ax edits.
  - Any two members map through the reference (`AlignmentSets.chain` → `chain_apply`).
  - An image belongs to one alignment: a new one replaces older sets holding its images.
  - `ProjectTab._alignment_sets()` reads them once and writes them all back at each change, so `load_project` and
    `reset_data_structures` forget them first: with those of another project in the tab, the file would lose its own.
    `save_project` takes them to the new folder (`_alignments_saved_as`). An unsaved tab's `global.ax` is the one in the
    working directory, which all of them share, so from there only those of the project's images go along.
  - Records ↔ raw: `record_to_raw_pts` / `raw_to_record_pts` through each file's `.ax`
    (`ax_geometry`).
- **Views:** an ANCHOR on the ProjectTab (`_view_align_anchor`: the view centre in reference
  raw pixels and the view's linear part per reference pixel).
  - `_ZoomBar._align_anchor_from(viewer)` stores it from the viewer the user moves, through
    `ProjectTab._view_align_ground` (scene ↔ reference raw).
  - `_pose_from_anchor(viewer)` poses any member: centre, zoom and view rotation from the
    local Jacobian of the warp (`viewer._view_rotation_deg`, kept by `set_zoom_factor` /
    `_apply_fixed_zoom`). A local fit therefore gives each place its own rotation and scale,
    and a root whose reference is not shown still lands on the same tree.
  - Used by `update_fixed_center`, `_sync_zoom_to_all_viewers`, and after navigation
    (`apply_fixed_zoom_to_viewer` → `_resync_aligned`). While a fresh viewer is posed by
    fraction the anchor is frozen (`_align_anchor_frozen`).
  - Unaligned viewers keep the fraction sync.
  - A rotated view draws with `SmoothPixmapTransform` below 3 screen px per scene unit
    (`ImageViewer.paintEvent`). Nearest-neighbour sampling of a slightly rotated image shows
    bands of pixels.
- **Polygons:** placement only. `add_polygon_to_other_images` (live drawing sync) and
  `_bulk_copy_jobs` → `polygon_bulk.run_job(point_map=...)` (Replicate / Copy; never
  hard-linked) use `_aligned_record_map` / `_aligned_point_map` when an enabled alignment holds
  both images. Moving or reshaping a polygon changes only its own image, since each copy is
  fitted to its own tree.
- **Not done:** a coarse pre-pass for misregistration beyond the search radius (use a larger
  radius, or correct a few spots by hand and *Re-match with this fit*).

### Layers over an image

A viewer shows one image; `viewer_layers_dialog.ViewerLayers` (one per tab, `ProjectTab.viewer_layers()`, made when
first asked for) draws others over it. The image under them stays the viewer's image: polygons, `.ax` and the rows of an
export go by `viewer.image_data.filepath`, and no layer changes them. A layer adds a stretch and bands of its own, and
values measured on its own pixels.

- **Kept** in `<project>/viewer_layers.json` (`LayerStore`): per image its layers, top first, with path, shown and
  opacity, and what the user set: `bands`, `stretch` (one for each choice of bands), `align`. Not in `global.ax`: that
  file is also read as the `.ax` of an image that has none. A tab without a project folder has them in memory until its
  first save (`saved_as`). Closing the tab writes what waits. A list written by another window meanwhile is taken over
  (`LayerStore.take`), and the layers in it stay the objects they are: a Stretch window may be open on one.
- **Where a layer goes** (`viewer_layers.place`, a `Placement`), the first that holds:
  1. its own alignment on this image (`layer["align"]`, a warp of `view_alignment.py`; `layer_align.py`);
  2. an enabled viewer alignment of the two images;
  3. both georeferences, any two CRS (pyproj);
  4. for a raw frame, the DSM (`dsm_geometry.overlay_on` with `frame_shift_cfg`: Find canopy's DSM, the Annotator's, or
     one beside the mosaic, see `dsm_for`), else its GPS footprint (`how` "gps": approximate);
  5. when one of the two has no place in the world, the frame: pixel on pixel, or stretched to an image of the same
     shape ("frame"); else in the middle, to be aligned from there ("loose": seen, never measured).

  Two georeferences that cannot be related give a `LayerError`: the layer is listed with the reason, and not drawn
  somewhere by guess. Everything is worked out in the frame after the `.ax` of the image under it, so a crop or a
  rotation carries the layers along.
- **Where a file says it is**: `raster_reader.geo_transform` (tie point and scale, or the matrix of a rotated GeoTIFF;
  coordinates of a pixel's corner or of its middle) and `shapefile_io.geotiff_crs` (by code, else by the name or the
  definition in the file; MODIS's sinusoidal projection by its numbers). Find canopy, the shapefile, the map, the random shapes and the layers all read it there.
- **Aligned** by `layer_align.LayerAlignment`, for one layer or all of them, shown or not. `ViewerLayers.whereabouts` says
  where each lies (`Laid`), the hidden ones by their headers only. One without a place is looked for by the features of
  the two pictures first (`first_guess`), and from `PARTS` shared parts on it is laid by these. Layers over the same part
  of the image have their spots in common, others their own (`_together`; a spot's `only` names the files it is searched
  in), and each has its own search radius (`_cfg_of`). The result is `layer["align"]`: the viewers' sets are not touched.
  The metres, and the scale and turn a fit starts from, come from the ground size of the files. A raw frame that does not
  tell its height is measured on the frames around it (`canopy_finder.calibrate_frame`, up to six pairs, some seconds each,
  kept per frame), once for all files of a shot (`canopy_finder_meta.frame_calibration`: the bands of a MicaSense).
- **On screen**: a name pressed in a list shows that layer alone (`select`), its box adds it (`set_visible`), and `add`
  puts new ones hidden in the list and selects the first. Nothing is read of a hidden layer: `told` and
  `projection(read=False)` say what is known. One seen before is put back from `_kept` in the same turn (`_at_once`),
  while a thread looks whether its file is still the same.
- **Drawn** as items at Z 0.55-0.74 (`LayerItem`): over the image and its sharp tile, under Find canopy's frames (0.75)
  and the polygons (1). Read in two threads, from the coarsest overview that is fine enough: `MAX_PIXELS` for all of a
  layer, and beyond `FULL` = 8 shown layers they share the memory of eight (`pixels_each`). Zoomed in, the part on screen
  is read again as fine as the screen (`_sharpen`). The last pictures are kept, each with its last fine part
  (`_Drawn.last_part`), so a root shown again has its layers at once; the values last read are kept as well, so another
  stretch needs no file.
- **Look**: the bands and stretch of the file's own window when it is an image of the project, else those a window opening
  it would have, until the user sets others. One layer of an image is the active one (`ViewerLayers.active`: the one
  pressed, else the top one shown). `ImageViewer.bar_target` then holds its `layer_look.LayerLook`, on which the stretch
  bar, the band buttons, "stretch to view" and the Stretch window act; None is the image itself. Edits of the layer's
  `.ax` are not drawn.
- **A composite** (`new_composite`) is a layer with `id` and `rgb`, three of {path, band, name}, in the place of a file; the
  image itself can be one of them. Its `_Job` has `parts`, a job per colour: each band is found, planned, placed and read
  as a layer is, so what was read for one serves the other. `viewer_layers.composite` lays the three on the pixels of the
  finest (`onto`: the nearest pixel, never a mixture) and gives an ordinary `Sampled` of bands 0, 1, 2 and a mask, where all
  three have data (black in the first three bands of a file is none, as when the file is drawn). Limits, picture, sharp part
  and Inspect go on from there as for a file; what was read coarser than the screen is told by its coarsest file
  (`Sampled.coarse`, and `exact` for Inspect). It lies where its files lie, also when one was moved by hand (`laid_values`):
  it has no alignment of its own, and one of them that is taken off the list leaves its `align` in it. A new one is on
  trial until its Stretch window is closed with OK: `compose` puts the list back on Cancel, when it cannot be drawn, and
  when the user goes on to something else first (`_leave`). What takes files
  (measuring, aligning, the headers) goes by `of_files(layers)`. In the Stretch window `layer_look.offer_bands` adds the
  bands of the other files to R, G and B, numbered from `ImageStretchDialog.OTHERS` on; picking one in the window of a file
  or of the image closes it (`beyond`), and `ViewerLayers.compose` opens that of the composite. `compose_everywhere` finds
  the same bands over other images by the words that tell the files apart (`tell_apart`, `same_bands`). The headers of the
  files are read in a thread of their own (`look_up_bands`), not in the two that draw; a photo of one band is called by
  what the camera wrote into it (`camera_band`), and then read before the first guess (`natural`). A CanoPie older than this drops
  composites when it reads the list.
- **Measured** (`layer_values.py`). `jobs()` carries each polygon through the `Placement` to the layer's own pixels and
  hands (group, layer's file, record) to `process_polygon`, like any other image: nothing is resampled. `label_rows` signs
  the rows with the polygon's own File Name, Object ID and centroid, and with `Layer`, `Layer Folder`, `Layer Placement`;
  the image's own rows have these empty. Tables with one row for a polygon or a pixel have the layers in columns `L1_...`:
  the shapefile (`into_shapes`) and the ML manager's CSV (`Beside`). All layers in the list are measured, hidden ones too,
  except "loose" ones and missing files, which the message after the export names. A layer that is an image of the project
  is read with its `.ax`; another file has none, whatever `.ax` its name would find (`ProjectTab._read_as_layer`).
- **Inspect** (`ViewerLayers.inspected`): under a moving mouse the values come from the pictures in memory; after a click
  the files are read in a thread, at the exact pixel.
- **The list on the viewer** (`layers_panel.LayersPanel.of(viewer)`): one `LayerLine` (box, name, opacity) per layer in
  a scrolling list, a `Section` for each owner. Find canopy and the Annotator fill *Raw frames*
  (`CanopyFinderDialog._overlay_ticks`; those overlays are not saved), `ViewerLayers` fills *Added layers*. Anything else
  laid over a viewer should get a section there, not widgets of its own.
- **Not done:** band math between an image and its layers or on a composite, training on the bands of a layer, drawing polygons on a layer,
  layers in the thumbnails and in *Export Project Images*.
  World files (`.tfw`) and GeoTIFFs with ground control points only are not read as georeferences.

**Images dropped on a tab.** Viewers take no drops (`setAcceptDrops(False)`), so Qt hands them to the `ProjectTab`, which
finds the viewer under the pointer. `ProjectTab._open_dropped` asks with `DroppedImagesDialog`: add to the root
(`add_images_to_root`), inside a viewer (`ViewerLayers.add_and_tell`), or open in place of what is there.

**An image taken out** (`remove_image.remove`, from the ✕ over a window or its menu, always after a question;
`ProjectTab.remove_viewer`) leaves the lists of its root, and its window goes while the others stay as they are. One undo step brings it back. After any change
of the roots or their images call `remove_image.changed(tab, images)`: it renews what is derived from the lists,
`root_mapping.json` too (a project opens with what that file lists), and gives the polygons the number their root has now.
`load_polygons` hides a polygon whose number is not that of its image's root.

**A project in its own window** (`own_window.py`; F11, or ❐ beside the name of an image). The ProjectTab itself moves into
an `OwnWindow`, with its toolbar, its keys and its viewers, and each image of the root becomes a tab (`Pages`). In the main
window a `StandIn` keeps its place.
- `MainWindow.tab_widget` gives out the project in the place of its stand-in (`widget`, `currentWidget`, `indexOf`). Go over
  the projects with these, not over the children of the tab widget.
- After a change of `viewer_widgets` call `own_window.place(project)`: it puts the images into the grid or into the tabs.
- The images lie on top of each other, each as large as the window, so what fits, aligns or shares the views works on them as
  in the grid. To Qt the covered ones are visible as well. They are disabled: the image the user looks at is
  `isVisible() and isEnabled()`, and a covered one reads its sharp detail when it comes to the front. Where something begins
  on a viewer, or is to be seen on some, call `own_window.to_front(*viewers)`: the first of them comes to the front, unless
  one of them is there already.
- `_ZoomBar._fixed_zoom` stays the zoom of the grid. A viewer there shows `viewer.fix_scale` times that, so that a project in
  the main window beside it shows the same part of its images.

## Where to start for common tasks

| Task | Start here |
|------|-----------|
| Add a menu action / global command | `main_window.py` `setup_menu` / `setup_main_toolbar`, then a delegate method on `ProjectTab` |
| Change how images are grouped into roots | `ProjectTab.open_folder` / `load_*_images_from_folder`, root offset logic |
| Change polygon drawing/editing UX | `image_viewer.py` (`EditablePolygonItem`, `start_drawing_with_group_name`, mouse events) |
| Change what Claude is told or shown when it outlines crowns | `crown_outliner.instructions` / `picture_image` / `example_image`; compare on hand-drawn crowns before and after (see "Outline crowns with Claude" under Polygons) |
| Change what Claude is asked about a crown on its dates (Annotate crowns) | `crown_series.question_text`, `crown_annotator.DEFAULT_FIELDS`; compare with hand-checked crowns before and after (the results are in the docstring of `crown_series.py`) |
| Lay something over the image of a viewer, or change how that is listed | `layers_panel.LayersPanel` / `LayerLine` (the list), `viewer_layers_dialog.ViewerLayers` (layers kept in the project), `viewer_layers.place` (where the pixels go); see "Layers over an image" |
| Change what is measured on layers, or how an export names them | `layer_values.py` (`jobs`, `label_rows`, `into_shapes`, `Beside`), called from `ProjectTab._layer_jobs`; compare with the pixels of the layer's own file, as `test_layer_values.py` does |
| Change how a layer is stretched, or aligned to its image | `layer_look.LayerLook`; `layer_align.LayerAlignment` (by its spots), `layer_align.PlaceByHand` |
| Read the georeference of a GeoTIFF | `raster_reader.geo_transform`, `shapefile_io.geotiff_crs`; `canopy_finder.georef` has both |
| Take an image or a root out of a project | `remove_image.py`; after changing the lists of roots yourself, `remove_image.changed` |
| Put the images of a root on screen in another way | `own_window.py`: `place` (the grid or the tabs), `Pages` (the tabs) |
| Change what dropping images does | `ProjectTab._open_dropped`, `dropped_images.DroppedImagesDialog` |
| Change how the lists of polygons behave | `polygon_list.PolygonList` (every window but the Polygon Manager and the Annotator); what is selected with what: `rows_picked`, `highlight_rows` in `polygon_manager.py` |
| Add/adjust an image edit | `image_editor_dialog.py` + `ProjectTab.apply_aux_modifications` / `_apply_ax_to_raw` + `.ax` schema |
| Add a vegetation index / band function | `utils.py` (add helper + expose in `__all__`) and/or `performance.FastBandMathEngine` |
| Change CSV/EXIF/thumbnail export | export worker classes + `save_polygons_to_csv` / `extract_exif_to_csv` / `save_all_thumbnails` in `project_tab.py` |
| Change "Export Project Images" (image files, not CSV) | `ProjectImagesExportWorker` + `export_project_images` (both in `project_tab.py`) + `export_images_options_dialog.py` |
| ML training/prediction | `machine_learning_manager.py`, `performance.FastSklearnPredictor` |
| Project save/load format | `ProjectTab.save_project`/`load_project`, `MainWindow.load_project`, project.json keys |
| Speed up a hot pixel loop | `performance.py`; guard new deps behind availability checks |
| A drawn point/polygon looks wrong after reload, or you need to clean up already-corrupted saved coordinates | `image_viewer.py` (`EditablePointItem._scene_xy`, `on_polygon_drawn`/`on_polygon_modified` composing it with `item.mapToScene`) for the live bug; `ProjectTab.find_suspect_point_coordinates` (detect-only migration, next to `migrate_polygon_basis`) for already-saved files |
| Find canopy: where a crown starts the search in another image | `canopy_finder.find_in_target` (the `A0` / `geo_pts` prior); with a DSM, `dsm_geometry.dsm_prior` replaces it when either side is a raw EXIF frame (falls back to the flat footprint on any failure, noted in the result message) |
| A raw frame's GPS error vs an orthomosaic | `dsm_geometry.frame_correction` (whole-frame StackReg + exhaustive on the overlay; trusted when both agree) → `frame_shift_cfg` puts it in `cfg["camera_shift"]`, which `camera_for` applies; `find_in_target` calls it for raw↔GeoTIFF pairs when `frame_align` is on. A shift at the edge of the window is searched again with twice `frame_align_margin_m`. `dsm_prior` projects the crown as one surface at `crown_height` (median DSM inside the outline; `cfg["dsm_rigid"]`). `find_in_target` keeps both outlines (`extra["registered_pts"]`, `geo_pts`); with `cfg["dsm_aligned_projection"]` (off) `_aligned_projection` makes an aligned frame's projection the outline. `_dsm_search` narrows angle / scale / radius for a DSM camera; on an aligned frame a registration further than `dsm_aligned_max_move_m` from the projection is replaced by it. `frame_shift_cfg` falls back to `cfg["frame_align_ortho2"]` (the DSM section's mosaic) moved by `ortho_offset`; `view_angle` (`extra["view_deg"]`) ranks frames in `CanopyFinderDialog._frame_rank` (aligned, share inside, kind, view, score). Low-score crowns keep the DSM projection (`extra["dsm_kept"]`); `CanopyFinderDialog._anchor_results` then moves them by agreeing votes of the same frame (never an aligned projection); `use_outline` switches a row between the two outlines |
| Lay a raw frame over an orthomosaic | `dsm_geometry.overlay_on` (backward mapping ortho px -> DSM z -> camera, z-buffer occlusion mask) + `CanopyFinderDialog.overlay_row` / `_on_overlay` (pixmap item parented to the ortho viewer's `_image`, else a GeoTIFF) |
| Verify a change touching pixel values/export | `canopie/qc/` — the one permanent regression suite here, see the skill's "QC test suite" section and `python -m canopie.qc.which_tests <files>`. The tests never see the user's settings: `conftest._RunSettings` stands for `QSettings`, in files of the run |
