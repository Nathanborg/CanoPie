"""
Feature-grouped reporting for the QC suite.

Produces a structured report at the end of every run, grouped by the CanoPie
FEATURE each test file covers rather than by filename, so the output answers
"which parts of the app are verified, and did any of them regress?" directly.

Written to `canopie/qc/last_run_report.txt` (gitignored) as well as printed,
because this environment's known native-crash flakiness can truncate terminal
output after results are computed -- the file always survives.
"""
import os
import time

# test module -> (feature name, what it actually asserts)
FEATURE_MAP = {
    "test_image_viewer": (
        "ImageViewer / image loading",
        "loader routing, band count, channel_order, raw pixel values, preview decimation"),
    "test_inspect_tool": (
        "Pixel Inspector",
        "per-band values at known coords, NoData per band (values and expressions), the band expression named by its text"),
    "test_process_polygon_csv": (
        "Main CSV export (process_polygon)",
        "per-band Mean/Median/Std/Q25/Q75/PixelCount vs ground truth, NoData per band; an all-NoData band keeps an empty row"),
    "test_ml_manager_csv_and_training": (
        "ML manager CSV export",
        "all 3 extraction modes, agreement with process_polygon, NoData handling"),
    "test_point_polygon_consistency": (
        "Point <-> polygon consistency",
        "1px-polygon == point, polygon Mean == mean of its points, cross-tool agreement"),
    "test_lazy_eager_agreement": (
        "Lazy vs eager raster reads",
        "windowed reader == whole-array reader, .ax windowability gate, crop offset"),
    "test_ml_manager_bugfix": (
        "ML manager LazyChannels fix",
        "regression guard for the .ndim crash on large rasters"),
    "test_ax_pipeline": (
        ".ax edit pipeline",
        "rotate / resize / crop / band_expression applied correctly and in order"),
    "test_stretch_rendering": (
        "Display stretch rendering",
        "percentile/stddev/absolute stretch, single-band vs RGB, raw data left untouched"),
    "test_band_bar": (
        "In-viewport band selector",
        "population, band switching, composite restore, auto-hide on draw"),
    "test_band_math": (
        "Band math / vegetation indices",
        "expression evaluation, reducers, band references, NaN handling"),
    "test_random_shapes": (
        "Random shape generation",
        "count, containment in valid area, spacing constraints, stratification"),
    "test_polygon_menus_and_stats": (
        "Polygon menus + Polygon Stats for selected polygons",
        "Export Manager under Modules; viewer and Polygon Manager menus share their entries (Edit vertices / "
        "properties, Find canopy, Lock, Polygon Stats, Polygon Info); Polygon Stats = process_polygon rows for "
        "the selected polygons (several, viewer or manager, either path spelling); old counts = Polygon Info"),
    "test_import_from_project_ortho": (
        "Import Polygons from Project on orthomosaics",
        "same raster = same pixels under either project's crop, another orthomosaic = same ground, what "
        "can't be placed is reported, photo projects keep the EXIF pipeline"),
    "test_bulk_polygons": (
        "Bulk copies: replicate, copy to next/all roots, shapefile import (polygon_bulk)",
        "crowns are copied by hard link (same fraction of the frame = same file) or, when memory is ahead of "
        "the file, written scaled to the target's full-resolution basis; attributes, Annotator values and "
        "patches kept; the window never freezes (heartbeat); copies drawn in chunks on the target viewer "
        "only (not on viewers outside the grid); existing crowns asked about once (replace / skip / "
        "cancel); one undo step restores everything; crowns under the import's path spelling found; the "
        "import writes off the GUI thread and installs lazy records; saving one name of a linked crown "
        "never changes the other; many selections notify once; index buckets are O(1); Polygon Manager with "
        "thousands of groups: Lock label in one pass, Info and Zoom without reading crown files, Copy / Move "
        "selected through the engine (Move deletes the source undoably); a bulk delete checks a missing .ax once"),
    "test_filter_rules_and_selection": (
        "Filter rules: suggestions, hidden attributes, speed; zoomed-out selection; last_modified; filtered lists",
        "property list (hidden area / perimeter / last_modified first) and value suggestions (commonest labels, "
        "number quartiles); rule rows build / parse expressions; lazy crowns read without paging them in, reused "
        "until changed, cached on disk across sessions; 5000 polygons re-filter < 1 s; Apply no longer rewrites "
        "properties or saves; selecting while zoomed out works (lists, canvas click, Ctrl+drag) and survives "
        "zooming; a deleted crown never stays in the zoomed-out tiles; edits stamp last_modified; after Apply the "
        "Polygon Manager and ML lists show only the kept polygons, Clear Filters shows all; the annotator, CSV "
        "export and the ML manager's training and exports leave out what the filter left out; the Polygon "
        "Manager marks the rows of the polygons in view without moving the list, and with List only the "
        "polygons in view (or the Configuration menu) lists only those, following pan and zoom, its actions "
        "taking only the rows listed"),
    "test_polygon_appearance_and_lists": (
        "Polygon & label appearance; lists follow viewer clicks; non-blocking ML manager",
        "labels keep their on-screen size at any zoom (also on a COG preview); style reaches pens, label space and "
        "zoomed-out tiles, previews live, Cancel restores, saved in QSettings; Configuration menu + gear beside "
        "Lock Polygons; a viewer click selects the row in the Polygon Manager and ML manager (Ctrl adds); the ML "
        "manager opens non-modal, one per tab, and picks up new groups"),
    "test_cog_pixel_zoom": (
        "A COG zooms in to its real pixels",
        "wheel and zoom bar limits are per REAL pixel (50x / 20x of the raster, not of the 1/16 preview a COG is "
        "shown from); a plain image keeps its 50x / 20x"),
    "test_polygon_resize": (
        "Grow / shrink a polygon with + / -",
        "stays in place on a decimated (COG) preview, keeps the record, drops stale overview, undoable; a "
        "shapefile-imported crown (other path spelling) resizes in place; one shortcut per key (duplicates "
        "made Qt swallow + / -); a moved imported crown is stored and stays put on the next + / -; a resize "
        "saves only that crown, not the whole root (the ~1 s lag per key pause on BCI)"),
    "test_vertex_smooth_drag": (
        "Smooth vertex dragging",
        "falloff around the dragged vertex, handles follow, Shift = one vertex, [ / ] reach, throttle"),
    "test_canopy_auto": (
        "Auto Canopy engine (offline; not in the app)",
        "closed-canopy crown F1, no overlaps, region, cancel, size model, learning"),
    "test_crown_outliner": (
        "Outline crowns with Claude (Modules menu)",
        "pictures and instructions sent, clicks -> Smart Canopy outlines on the right ground (16-bit, .ax), "
        "seams and crowns outlined already, API and Claude Code errors, saved answers, the window"),
    "test_crown_redraw": (
        "Find canopy: the registered crowns drawn again by Claude",
        "outline and status per date, gone trees not saved, price asked first, no answer = registered outline kept"),
    "test_viewer_layers": (
        "Layers over an image: where they lie, what is read",
        "georeferences in any two projections, alignments, frames on a DSM, plain photos; part and detail read; the list kept"),
    "test_viewer_layers_screen": (
        "Layers over an image: on screen",
        "drawn in their place, order, opacity, stretch and bands of each, zoomed in, saved with the project, the Layers window"),
    "test_layer_composites": (
        "RGB composites of the layers",
        "every value against the file's own pixel, as one file of the three bands, the Stretch windows, kept, other dates"),
    "test_layers_panel": (
        "The list of layers over a viewer",
        "one line each, scrolls and folds, the frames of Find canopy in it"),
    "test_layer_align": (
        "A layer aligned to the image under it",
        "found by itself or dragged into place, kept in the project, frames on a DSM moved over it"),
    "test_layer_values": (
        "Layers in the CSV, the tables and the shapefile",
        "every kind of file against its own pixels, Layer columns, edits, NoData, what is left out is told"),
    "test_layer_inspect_and_table": (
        "Layers in Inspect and in the ML table",
        "exact pixels under a click, L1_ columns in the three modes"),
    "test_geotiff_georeference": (
        "Georeference of a GeoTIFF",
        "rotated, pixel is point, projections by code, by name or by their definition, against pyproj"),
    "test_drop_files": (
        "Images dropped on a tab",
        "asked: only these or the folder, the root, inside a viewer, in place of the others"),
    "test_remove_image": (
        "An image taken out of CanoPie",
        "the other windows stay, its polygons kept or not, whole roots, two folders, Ctrl+Z, saved project"),
    "test_own_window": (
        "A project in its own window",
        "a tab per image, other roots, the shared zoom, what goes to one image, two projects, its windows, back, closing"),
    "test_save_project": (
        "Saving a project with many crowns",
        "opens and writes only what was changed; another folder gets copies; the size of an image is asked for once"),
    "test_refresh_viewer": (
        "Refresh Viewer with many crowns",
        "writes only what was changed, the overview later in the background; one window's crowns after the other"),
    "test_smart_canopy": (
        "Smart Canopy brush (paint a crown, Enter saves)",
        "crown selection IoU, erase, stop at neighbours, 16-bit/1-band input, viewer session keys"),
    "test_shapefile_export": (
        "Shapefile export",
        "geometry/attribute round-trip, pixel<->geo transforms, DBF field naming"),
    "test_project_roundtrip": (
        "Project save / load",
        "project.json round-trip, polygon persistence, root mapping"),
    "test_root_mapping": (
        "A project opens with the images, roots and pairs it was saved with",
        "several folders in a root, batch size, offset, filter, missing files, first formats, crowns shown"),
    "test_batch_size": (
        "Change Batch Size leaves the polygon files alone",
        "no polygon file opened, crowns numbered by their image, undo, closed half way, late thumbnails"),
    "test_jpeg_compressed_tiff": (
        "JPEG-compressed TIFF / COG decoding",
        "shared JPEGTables forwarding, tile decode, real GDAL COG regression"),
    "test_expression_nodata_lazy_path": (
        "Expression-based NoData on the lazy read path",
        "boolean NoData rules (b7==0) on windowed reads, real-project regression"),
    "test_scene_stats_nodata": (
        "Scene stats under NoData",
        "Scene Mean/Median exclude fill values on the lazy path, lazy==eager"),
    "test_band_math_formula_parsing": (
        "Band-math / indices formula parsing",
        "bare comparisons (b7==0) parse and yield a CSV row with the boolean average"),
    "test_stretch_bar": (
        "In-viewport stretch bar",
        "min/max readout populates, range follows the selected band, agrees with the dialog"),
    "test_inspect_nodata_nan": (
        "Pixel Inspector / non-finite pixels",
        "NaN and Inf read as NoData without an .ax, per channel, incl. band-expression index"),
    "test_shapefile_crs": (
        "Shapefile CRS handling",
        "per-feature CRS, mixed-CRS split into separate files, pixel coords get no .prj"),
    "test_shapefile_every_band": (
        "A shapefile has the numbers of the CSV",
        "each band and each formula of the CSV has its columns in Export Shapefile and in the shapefile beside a CSV, for "
        "polygons and points; polygons of one name, and images of one name in two folders, keep their own numbers; a table "
        "that is too wide, or cannot be written, is told"),
    "test_shapefile_batch_export": (
        "Shapefile export during batched/background CSV runs",
        "ExportWorker writes the shapefile, processed-subset scoping, CSV-ordered DBF fields"),
    "test_hist_match": (
        "Histogram matching",
        "diagnostic plot maths, windowing gate, viewer/CSV/ML/Inspect agreement"),
    "test_hist_match_nodata": (
        "Histogram matching under NoData",
        "declared GDAL_NODATA honoured, fill sentinel preserved, per-band masking"),
    "test_contract_band_math": (
        "CONTRACT: band-math engine equivalence",
        "FastBandMathEngine == eval_band_expression on hostile inputs; cache cannot leak across images"),
    "test_classification_pixel_eligibility": (
        "CONTRACT: viewer and CSV classify the same pixels",
        "NoData / non-finite / window-edge pixels excluded from prediction exactly as training "
        "drops them; viewer class percentages == process_polygon's Class N % columns"),
    "test_band_convention_contract": (
        "CONTRACT: b1 = Red everywhere",
        "viewer/export/process_polygon/editor/ML agree on b1 for BOTH cv2 and tifffile provenance; "
        "bands 4+ never reordered; appended bands share the same b1; no __B1_TEMP__ token rewriting"),
    "test_contract_ax_consumers": (
        "CONTRACT: .ax replays agree across consumers",
        "viewer/CSV/ML/Inspect see identical pixels per .ax op; stats match a NumPy recompute"),
    "test_perf_budgets": (
        "Speed and memory budgets",
        "lazy cube never materialised, bounded windowed reads, peak-memory and latency ceilings"),
    "test_nodata_expression_per_band": (
        "Per-band NoData expressions (b2>1) on R/G/B",
        "a rule naming any band affects THAT band's row; R/G/B no longer collapse onto band 1's mask"),
    "test_highres_viewport_threading": (
        "COG zoom refinement (high-res viewport tiles)",
        "worker-thread tiles reach the GUI via a signal, not a dead QTimer; zoom requests a region"),
    "test_highres_ax_consistency": (
        "Editor edits vs the zoom overlay (COG)",
        "crop/resize/rotate/band math are replayed on the zoom tile; hist match correctly disables it"),
    "test_highres_ax_freshness": (
        "Zoom tile uses the CURRENT edits",
        "the tile resolves image data and .ax per request, so edits are never rendered stale"),
    "test_polygon_display_simplification": (
        "Zoom-aware vertex decimation",
        "display-only simplification: 1.01M vertices drawn at screen resolution, geometry untouched"),
    "test_delete_undo_cost": (
        "Bulk delete / undo cost",
        "undo snapshots cost nothing: sidecars are moved to trash, not read or re-serialised"),
    "test_polygon_manager_scaling": (
        "Polygon manager at thousands of groups",
        "batched list rebuild + range selection; clean paths use the bulk-delete context"),
    "test_project_polygons_external": (
        "project.json does not duplicate polygons",
        "polygons/ dir is the single source of truth: 360x faster saves, no resurrected deletes; an overview "
        "written before the ring-size cap has its collapsed crowns re-read and is rewritten"),
    "test_shapefile_import_worker": (
        "Shapefile import, end to end",
        "the worker actually runs; bbox pre-filter is CRS-correct and fails open; skips are counted"),
    "test_shapefile_import_perf": (
        "Shapefile import speed + progress bar",
        "the CRS transformer is built once per file, not per feature; progress moves per feature"),
    "test_polygon_bounding_rect_perf": (
        "Polygon boundingRect stays tight",
        "no label box is reserved when no label is drawn -- 10.6x faster panning at 6000 polygons"),
    "test_bulk_polygon_delete_perf": (
        "Bulk polygon delete is O(N), not O(N^2)",
        "manager refresh, .ax read, and scene scan happen once per batch, not once per polygon"),
    "test_shapefile_import_render": (
        "Shapefile-imported polygons render",
        "coord_space stamped 'image' not 'pixel'; empty-string root isn't a mismatch; import draw loop batches, catches errors, repaints"),
    "test_editor_refresh_preserves_view": (
        "Viewer state across Apply All Changes",
        "the post-editor refresh reaches the stretch-aware renderer instead of silently falling back"),
    "test_fix_zoom_root_navigation": (
        "Fix Zoom anchor across root navigation",
        "the pinned view center reads back exactly what centerOn set (sub-pixel), so N root changes with no panning never move it; "
        "nor do scroll bars that come or go, pictures of other sizes or a root with fewer images; the wheel keeps its point"),
    "test_root_slider": (
        "The root slider and the grid end on the same root",
        "a slider move made while a root loads is carried out (the last one wins, the root in flight is not drawn); a move waiting its "
        "quarter-second survives a load that begins and is dropped only when the slider no longer shows it; keys during a load leave "
        "the slider alone; one release is one load, none on the root shown; a cancelled loader says once that it is done (said twice, "
        "CanoPie was gone without a message), and the next root does not wait for the others it still reads"),
    "test_classification_render_eligibility_fast_path": (
        "Classification render: eligible-rows fast path",
        "all-valid tiles skip the boolean-index copy and scatter; partly-invalid tiles still exclude NoData rows; offsets correct"),
    "test_polygon_identity_vs_label": (
        "Polygon identity is the group key, not the label",
        "reloaded crowns named by group and labelled by name; moving keeps group, name and properties; PM delete and Clean Vector remove them from the screen"),
    "test_polygon_sidecar_writes": (
        "Polygon sidecars: written once, by the C encoder",
        "one write per dirty polygon per save (no second flush write), one canonical format with properties, no pure-Python JSON encoding"),
    "test_navigation_speed_contracts": (
        "Navigation never reads or draws more than the screen shows",
        "strided reads == sliced full reads (memmap, tiles, strips); no sharp tile below 1.1 device px per preview px; no LOD swap for sub-2-px gains; exact numpy<->QPolygonF; "
        "the root slider's preview reads three bands of a window (never the whole file, never a remote image on the GUI thread); "
        "a crowded image is drawn a slice per event-loop turn and shown whole, also when interrupted; zoomed-out tiles keep small crowns whole"),
    "test_lazy_point_nodata": (
        "Points on NoData give empty rows on both read paths",
        "large files (lazy windowed read) no longer export a point on NoData with the fill value as its mean -- the row is kept, empty; eager and lazy CSVs agree"),
    "test_ax_geometry_exact": (
        "Crop / rotate / resize geometry matches the export exactly",
        "frame size and point forward/inverse maps equal _apply_ax_to_raw's rounding, rotation order and resize modes on every .ax combination"),
    "test_polygons_follow_ax": (
        "Polygons and points stay on their trees when crop / rotation / resize change",
        "exact re-projection on every image type with a zip backup first, resize-only changes free, one move per image "
        "whatever its path spelling, lazy crowns stay lazy, Reset counted once, stale items never read back; editor "
        "opens without paging crowns in; the zoom tile shows exported pixels; a point drag paints each pixel once"),
    "test_post_ax_size_helpers": (
        "Copy/replicate size helpers give the exported frame size",
        "_raw_hw_quick reads the header (it raised TypeError); the post-.ax size equals the exported image's size for crop, "
        "rotation, px_w resize, disabled crop and a stale orig_size"),
    "test_editor_open_state": (
        "The image editor opens knowing its pixels",
        "a reopen served from the viewer's or the editor's cache keeps the channel order (b1 = Red on a stack); "
        "orig_size is the raster header size; the editor's expression is NoData where a band it reads is"),
    "test_lazy_analysis": (
        "Large rasters: band math and booleans computed window by window",
        "the windowed analysis image equals the whole-image replay for crop, every rotation, integer and odd down-sizes, "
        "NoData (number / expression / NaN), booleans, appended bands and mask polygons -- in one window, in odd-sized "
        "windows and in row strips; steps needing the whole image are refused; a huge full band is refused, not attempted"),
    "test_preview_px_resize": (
        "A pixel resize on a decimated preview",
        "viewer and editor apply the export's resize FACTOR to a preview (they blew it back up to the full size); "
        "the editor's resize boxes and save work in full-frame pixels and an open + save writes no resize; "
        "a full image keeps the exact pixel size"),
    "test_stretch_dialog_previews": (
        "The stretch dialog on preview-loaded rasters",
        "a preview loads the file band its stretch shows; 'all viewers' loads it into every preview and draws it; a "
        "band the viewer does not hold is saved as its file band (not band 1); the dialog opens on the saved band and "
        "keeps the saved Absolute range (it reset it to the band's data range on every open); an image without the "
        "band a root / project stretch shows keeps its own display (and its own stretch); reloaded bands keep the .ax crop"),
    "test_annotator": (
        "Annotator: custom polygon properties",
        "project / root / image scope and label restriction; a new property covers existing and later polygons; N/A "
        "saves null, counts as filled and disables the slider; per-label % filled, OK marks and the to-do list agree; "
        "values live in the polygon's properties (Edit properties shows and edits them, null survives it), survive Ctrl+Q + "
        "reopen; the current canopy is highlighted in the list, its viewer framed, arrows step its images, Next to fill; "
        "a viewer click (locked too) opens the polygon, no prompt; dragging a locked crown asks to unlock, then "
        "the canvas is idle"),
    "test_annotator_csv_export": (
        "Annotator values in exports",
        "prop_<name> columns in the main CSV (foreground and background writers) and the ML manager's CSVs; a "
        "property with 'Include in exports' off is left out of the export copy but stays on the polygon"),
    "test_annotator_patches": (
        "Annotator brush patches + one Annotator window",
        "strokes clipped to the crown, separate strokes stay separate polygons, erased holes survive reload; a real "
        "drag on a viewer stores annotator_patches in the crown's basis and in the sidecar JSON; finishing offers the "
        "% as the value (remembered Always / Never skip the question); the panel is in the Annotator window, which "
        "moves off the polygon a list click zoomed to; the marked viewer strip is red while pending, green when OK; "
        "→/D and ←/A walk the polygons to fill (borrowed from root stepping while open, given back on close); a "
        "drawing is copied from the canopy's previous image, fitted to the new crown; two properties' patches "
        "never overlap (strokes and copies stay off the other property's paint)"),
    "test_locked_polygon_pan_reset": (
        "Locked polygon prompt leaves the canvas idle",
        "after Cancel / Unlock on the lock prompt the pan is not stuck (hover no longer scrolls, open-hand cursor, "
        "no mouse grabber), a background drag still pans, and an unlocked polygon drags on the next click"),
    "test_polygon_zoom": (
        "Polygon manager: click and Zoom to polygon",
        "a list click pans only, Zoom to polygon fits a real polygon with a native-resolution cap; a polygon "
        "the cap would leave small (a crown 5-16 px across on 1 m imagery, a crown on a 1/64 mosaic preview) "
        "is magnified until it takes about half the view, never to fewer than 24 real pixels across; the zoom "
        "rect is where the polygon is drawn -- also on a decimated COG / mosaic preview with an .ax (it "
        "drifted ~7x off)"),
    "test_exiftool_prompt": (
        "No exiftool: asked for only when it is needed",
        "a polygon save or a background export never opens 'Locate exiftool.exe' (it blocked a save); an explicit "
        "EXIF export asks once per session, never from a worker thread, and goes on without EXIF if cancelled"),
    "test_example_project": (
        "The tutorial's example project",
        "examples/make_example_project.py writes the roots, images, crowns and training classes docs/tutorial.md "
        "lists; the crowns are found at the documented offsets, also with the Find canopy dialog's defaults, "
        "except tree_3 on the last date (bare: a low score, moved by hand), when its NDVI drops"),
    "test_canopy_browser_loading": (
        "Canopy browser on slow or unreachable images",
        "the page opens at once with its outlines while the pictures are read in threads; leaving a page drops "
        "its reads; a large remote window comes from an overview first; a lost connection costs one wait, not one "
        "per tile, is shown in each tile and Retry reads the pictures once the network is back; a failed map tile "
        "is an error, never kept as empty pixels; a service that was unreachable gets its georeference later"),
    "test_canopy_finder": (
        "Find canopy in other images (GeoTIFF)",
        "a crown goes through world coordinates (any CRS / resolution) and the .ax crop into other GeoTIFFs and the "
        "exhaustive / StackReg engines find it within 1 px through a known shift + rotation; it is saved as the same "
        "group (an existing one kept unless replaced, after a zip backup), viewers zoom onto it, other projects are "
        "never written, the exported square is georeferenced, browser edits update the record; raw drone frames "
        "located by EXIF (KD-tree picks the frames nearest the crown) ortho->raw, raw->ortho, raw->raw at their own "
        "resolution with GPS / height / heading errors; phenocams in image coordinates; a COG read from the overview "
        "at the working resolution; dragged outlines and Save all; the target scan never blocks the dialog; "
        "images are matched in their post-.ax frame (crop / rotation / NoData from the .ax replay, rotated squares "
        "exported with a ModelTransformation); a GPS-only flight (no height / heading) is calibrated from its own "
        "overlap; GPS 0,0 is no GPS; several crowns in one run; the image editor's palette; GPS from the file "
        "header in threads (same values as the whole file); the image list never measures frames; a typed "
        "flying height per folder only for frames with GPS but no height above ground (a single Phase One "
        "frame); a 20 % low or 25 % high ground size still found; the aligned crown "
        "stack (every target on the source crown grid, georeferenced like the source square); the EXIF cache "
        "kept per image folder and reused next session (nothing written beside the images, a changed file read "
        "again, a plain TIFF not reopened for a georeference); several folders, each with its own nearest frames; "
        "searches and flight-line measurements in worker processes (finder modules only, no Qt, below-normal "
        "priority) give the result of one search after another, also for GPS-only frames; a replaced or "
        "browser-edited crown replaces the outline drawn in the grid viewer; the dialog sections fold; a crown "
        "dragged in a rotated browser tile lands where it was put on the (unrotated) image; a mosaic with no "
        "data under the crown does not hold it; the export is only the source crop + each target's crop aligned "
        "over the same ground at each image's own resolution (GeoTIFF or JPEG) + one metadata CSV, into the project's canopy_exports by default, rejected "
        "images left out (a re-export drops their earlier files), with each image's crown polygon as JSON (its own "
        "frame + the crop's pixels); crowns selected together in the polygon manager, from different roots, are "
        "each searched from their own image; only the nearest crowns place a crown (not every crown of the "
        "project), and none is read before the search starts; a saved crown stays selected in its viewer; the "
        "window fits a laptop screen, its settings folded, and does not grow when they are unfolded; an image "
        "without the source's bands is read (and shown in the browser) with its own, and no picture is built "
        "over a short buffer; the finder's threads are not destroyed with its window and its worker processes end with the "
        "application; after the search and "
        "after Save all every viewer is on the crown with the crown selected, also on a root visited later; a "
        "browser tile is drawn with the limits the grid draws its image with (within a grey level of the "
        "viewer; off screen, the file's own stretch over the image, not the window) and pixel by pixel when "
        "magnified; saving from the browser opens no window, keeps its size and the tiles' zoom, and no "
        "caption sets its width; a crown picked in the polygon list is zoomed onto and selected in the grid, "
        "on the root shown when the crown is there (the grid changes root only when no viewer holds it); a "
        "polygon clicked in a viewer takes the finder's list to its row without moving the viewers; a browser "
        "tile's outline is shrunk and grown with the viewer's own step and geometry, drawn again, and a "
        "change taken back, and the grid follows -- the dashed outline before the save, the polygon after"),
    "test_polygon_sync_scaling": (
        "A synced polygon keeps its place on every image of the root",
        "drawn with sync on, the copies sit at the same fraction of each frame (as copy-to-root) and are stamped "
        "with each image's basis -- also when an image is shown resized, cropped or as a decimated preview"),
    "test_export_speed_exactness": (
        "Faster CSV export, same bytes",
        "median/quantiles from one partition keep numpy's bits; the expression evaluator never returns the caller's "
        "memory; band math after an .ax edit comes from the new image and is dropped per file; the label-band guess "
        "runs once per file; thumbnails and the augmentation preview work on windowed rasters; a whole-image replay "
        "that cannot fit is refused and reported; previews hold at most 16 Mpx; saving a polygon's size reads no pixels"),
    "test_band_bar_names": (
        "The band bar names bands like the CSV",
        "on a B,G,R-loaded image button 1 is file band 1 (Red) and selects its array position; "
        "the band expression's button carries its expression text"),
    "test_stretch_band_basis": (
        "A saved stretch names file bands (red stays red)",
        "a stretch saved on a B,G,R-loaded image draws natural colour on a file-order one; a legacy 2/1/0 entry shows "
        "file Red as red (it showed Blue); root stretches follow each image's band order; a derived band is kept by name"),
    "test_tile_stretch": (
        "Zoom tiles keep the preview's stretch; 0/1 bands stay black/white",
        "a tile maps with the bounds the preview was drawn with (both stretch engines, wiring included); "
        "a boolean band maps 0 -> black, 1 -> white even when a tile is all True; back to RGB in the stretch "
        "dialog the tiles get the RGB bounds (they kept a boolean's 0..1); bounds of another stretch are never reused"),
    "test_export_dialog_nodata": (
        "Export dialog NoData adds to each image's own",
        "values typed in the CSV export dialog are masked in addition to every image's own NoData (eager and lazy), "
        "never instead of it; the field is no longer prefilled from another image's .ax"),
    "test_inspect_export_pixel": (
        "Inspect reads the exported pixel",
        "full resolution on a decimated preview (eager and lazy), CSV band names with no duplicate index, NoData per band incl. the raster's own tag"),
    "test_ml_training_rows": (
        "ML training samples the exported pixels",
        "training rows are raw file pixels in file band order whatever another export left behind; NoData drops a row "
        "only when one of its features is NoData (eager and lazy); an expression reading NoData is NoData; rows keep "
        "their class label when the image has a mask polygon; expressions work on lazily read images"),
    "test_viewer_nodata_display": (
        "NoData on screen: white only where a shown band is NoData",
        "the display whitens a pixel when a band it shows is NaN, never for a band that is not on screen; "
        "a raster's own GDAL_NODATA tag reaches the viewer data with no .ax, NaN exactly where the export's is"),
    "test_undo_trash_and_mask_replay": (
        "Undo keeps the trash; mask polygons replay from memory",
        "the undo reload does not purge .trash (only opening a project does); a mask polygon held only in memory "
        "no longer breaks the viewer's .ax replay"),
    "test_point_pixel_snapping": (
        "A point is one export pixel: click, highlight, marker, CSV and ML agree",
        "clicks and drags snap to the export pixel centre; hover and marker cover exactly that pixel on decimated previews; points follow a crop / rotate change; ML neither clamps nor shifts edge points"),
    "test_polygon_lod_follows_zoom": (
        "Polygon detail follows the zoom (QGIS-style)",
        "exact outlines zoomed in, coarsest sub-pixel level in between, decimated-preview aware, display-only; Edit Vertices upgrades first"),
    "test_band_expression_display_persists": (
        "A band expression applied in the editor stays on screen",
        "Apply stores the expression band as the .ax display (no revert to RGB on refresh/reopen); switching band math off restores the previous stretch"),
    "test_export_and_ax_regressions": (
        "Export path + .ax durability regressions",
        "atomic .ax writes (no truncation, None deletes, concurrent merges), CSV path-spelling dedupe, classification failures surfaced, cache-clear completeness"),
    "test_point_drag_refresh_stability": (
        "A point stays where it was dropped, across refreshes",
        "EditablePointItem stored its geometry floor()ed to a whole PIXMAP pixel, but the SAVED coordinate is a float in the full-raster basis -- with an .ax resize one pixmap pixel is 41 x 47 raster pixels, so every reload quantised away the drop position (measured on the reported 5-band 2064x1544 capture: 24/24 dragged points moved 19-61 raster pixels on the next refresh, and freshly drawn ones jumped a full pixmap pixel when the load-side round trip landed at k - 1e-15)"),
    "test_point_preview_matches_final": (
        "Point drawing preview == the committed point",
        "the temp marker that follows the cursor is built by the SAME helper as the finalized point (it used to keep its own floor()ing copy, so the marker jumped up to a whole pixmap pixel -- 16.6 screen px / 38 raster px on the reported .ax-resized capture -- the instant the point was committed), plus EditablePointItem's grab region is centred ON the point instead of 3px down-right of it"),
    "test_point_scene_coordinates": (
        "Point item scene-coordinate reconstruction",
        "drawn/moved points saved via _scene_xy, not raw pixmap-local storage -- fixes points going stray on project reload"),
    "test_suspect_point_coordinates": (
        "Migration: detect stray points saved before the scene-coordinate fix",
        "filepath resolved by filename-stem match (no such key exists in the JSON body), out-of-bounds points removable, sibling-outlier points report-only via leave-one-out extent"),
    "test_export_images_band_order": (
        "Export Project Images band order (background + foreground)",
        "channel order tracked from the loader (tifffile=native, cv2=BGR) instead of assumed; the real bug was in the tifffile.imwrite branch (band expr/classification/float sources), not the cv2.imwrite branch which already round-tripped correctly -- verified empirically both ways"),
    "test_export_images_options_dialog": (
        "Export Images options dialog (format / band order / EXIF / background)",
        "replaces the old pair of QMessageBox prompts; defaults reproduce their old answers exactly; format and band order now thread through to both the background worker and the foreground path"),
    "test_vertex_edit_perf": (
        "Edit Vertices crash on high-vertex-count polygons",
        "dragging a handle rebuilt the ENTIRE polygon (3 full O(n) passes) on every throttled frame regardless of the 100-handle cap; _set_vertex_point does an O(1) in-place update instead, deferring the one full resync to drag-end -- verified with a real 20,000-vertex polygon through the actual start/apply/stop methods, and confirmed the old code blows the timing bound on revert"),
    "test_polygon_disappear_on_refresh_race": (
        "Polygons vanishing after Image Editor apply (classification and others)",
        "the debounced polygon-load pipeline bailed on a global _nav_seq counter bumped by ANY navigation/refresh anywhere, silently dropping loads for grids it never touched; both bail-outs now ask the precise question (grid identity / per-viewer filepath) instead"),
    "test_appended_band_failures": (
        "Appended bands (classification/boolean/band-expression) silently missing from exports",
        "_apply_ax_to_raw's per-band try/excepts only logged a warning on failure -- most commonly a classification band whose sklearn model isn't loaded in the current session -- so the band just vanished from CSV/image/ML output with nothing visible; now tracked and surfaced in every consumer's completion message, verified against a real project + a real trained model"),
    "test_csv_column_order": (
        "CSV column ordering",
        "canonical order shared by foreground and background exports; quantiles numeric not alphabetical"),
    "test_band_math_scene_stats_sampling": (
        "Band-math Scene Mean/Median/Std on the lazy export path",
        "no longer NaN, agrees with eager within tolerance, per-band NoData reindexed correctly"),
    "test_image_editor_ml": (
        "Image editor / ML integration",
        "classification mapping, hist-match + crop consistency, model class sync"),
    "test_image_viewer_ui": (
        "Viewer overlay toggle",
        "global overlays_muted flag, bars hide while drawing"),
    "test_label_defaults_and_mapping": (
        "Label defaults + image->scene mapping",
        "labels OFF by default (3-5x zoomed-in paint, culling not defeated); mapping bit-identical to Qt incl. rotation"),
    "test_polygon_save_basis": (
        "Saving never rebases polygons onto the viewer preview",
        "save_polygons_to_json keeps the raster basis; repeated saves do not walk polygons toward the origin; a genuinely stale basis is still repaired"),
    "test_polygon_coordinate_basis": (
        "Polygon coordinate basis (COG preview vs raster)",
        "image_ref_size is always the full raster, stable across preview levels; migration rescales and is idempotent"),
    "test_polygon_outlines": (
        "All polygons of a viewer are painted in one call",
        "every state (hover, selected, dragged, resized, label, filter, mask, a vertex held, hidden, removed) is pixel for pixel what "
        "the polygon painted itself, and whatever changes is painted again; the mouse asks only the polygons near it; a name is "
        "drawn as text once and lies over the outlines; a moved view paints only what came into it"),
    "test_polygon_batch_layer": (
        "Tiled batch rendering above ~800 polygons",
        "items hidden not removed (no autosave purge), tight cullable tile rects, lazy LOD levels, 11x faster zoomed out"),
    "test_polygon_manager_advanced": (
        "PolygonManager advanced operations",
        "nearest-image search, copy/move between roots, multispectral->thermal correction"),
    "test_thumbnail_options": (
        "Thumbnail options dialog and DL tiling",
        "dialog defaults reproduce the old hardcoded 200x200/1.4/outline behaviour exactly; outline toggle skips drawing; every polygon yields at least one tile (crop grown, not dropped); inside-only keeps whole squares and its live estimate matches what the run writes; zero-padded row-major tile names; the crop is read once, not once per tile"),
    "test_ml_manager_cog_windowed": (
        "Thumbnails and segmentation masks stay windowed on a COG",
        "per-polygon crops instead of a whole-frame preview (eager crops byte-identical); geometry-only shape without decoding; full-res masks built in strips, pixel-exact vs a dense build"),
    "test_polygon_path_key_shadowing": (
        "Two spellings of one image path must not hide each other",
        "polygon lookups union the exact and normalised indices, so one drawn polygon cannot hide every imported one; saving finds polygons keyed under normpath; untouched pyramid records are not paged in"),
    "test_export_crash_log": (
        "A CSV export's crash log is on only while it runs",
        "the foreground and background CSV exports turn faulthandler on for the crashing thread only and off "
        "again before its file closes; left alone when something else turned it on; two exports share one; "
        "the background export's working folder is removed"),
    "test_reader_close_during_read": (
        "A reader closed during a read spares that read",
        "the reader cache evicting a reader, clearing them all, or a close called directly while another thread "
        "reads from it waits for the read to end (no 'cannot schedule new futures after shutdown') and then lets the "
        "pool and the file go; a reader closed just before its read (local, memory-mapped, remote) opens again"),
    "test_remote_hover_inspect": (
        "Hover Inspect on a remote image streams nothing",
        "a mouse move over a .cogref asks for a hover readout, which never downloads the full-resolution tile under the cursor "
        "(the preview's value, marked ~, unless that tile is already in memory); an Inspect click still fetches the exact value"),
    "test_ml_lost_polygons": (
        "The ML Manager tells the polygons it goes on without",
        "a training, the thumbnails and the masks name them with the reason and use the others (image gone or unreadable, a "
        "part that a server refuses, too few bands, outside, too large, a file that cannot be written); a model without a "
        "class only when the user says so; images of one name in two folders keep their own files; each point of a set is "
        "a pixel of the mask"),
    "test_points_on_large_images": (
        "Points on a large image are as on a small one",
        "the CSV has the same rows and values, of bands, formulas, a classification and layers, for near points and for a set "
        "spread over an image too large to be read whole, and so have the ML Manager's CSV and its training; near points share "
        "a window, and from a server only what is under the points is downloaded; mean(b1) in a formula, an edit or a training "
        "is the number of the whole image, read once, for polygons too; a formula in capital letters leaves out the pixels "
        "without data"),
    "test_export_put_back": (
        "A CSV export leaves the tab as it was, however it ends",
        "saved, canceled, not written or with an error, in each mode: the export flag, its memory, its crash log, its window "
        "and its folder of polygons are gone"),
    "test_refused_tile": (
        "A part of an image that cannot be read is told",
        "the CSV exports (the ML Manager's too), Export Shapefile and Polygon Stats name the polygons that they left out, "
        "with their image and the reason, in every mode and in the background, and are silent when none is missing; Inspect "
        "asks once for a tile that a server refuses, and the status bar says why the value is approximate"),
}


class QCReporter:
    def __init__(self, report_path):
        self.report_path = report_path
        self.results = []          # (module, testname, outcome, duration, longrepr)
        self.session_start = time.time()

    def record(self, report):
        if report.when != "call" and not (report.when == "setup" and report.outcome in ("failed", "skipped")):
            return
        if report.when == "setup" and report.outcome == "passed":
            return
        module = report.nodeid.split("::")[0].split("/")[-1].replace(".py", "")
        testname = report.nodeid.split("::", 1)[1] if "::" in report.nodeid else report.nodeid
        longrepr = ""
        if report.outcome == "failed":
            longrepr = str(report.longrepr)
            # keep the assertion line, drop the noise
            lines = [ln for ln in longrepr.splitlines() if ln.strip().startswith("E ")]
            longrepr = " | ".join(ln.strip()[2:].strip() for ln in lines[:3]) or longrepr[-300:]
        self.results.append((module, testname, report.outcome, report.duration, longrepr))

    def build(self):
        by_module = {}
        for module, testname, outcome, duration, longrepr in self.results:
            by_module.setdefault(module, []).append((testname, outcome, duration, longrepr))

        total = len(self.results)
        passed = sum(1 for r in self.results if r[2] == "passed")
        failed = sum(1 for r in self.results if r[2] == "failed")
        skipped = sum(1 for r in self.results if r[2] == "skipped")
        elapsed = time.time() - self.session_start

        W = 78
        out = []
        out.append("=" * W)
        out.append("CANOPIE QC REPORT".center(W))
        out.append(time.strftime("%Y-%m-%d %H:%M:%S").center(W))
        out.append("=" * W)
        out.append("")

        out.append("FEATURE COVERAGE")
        out.append("-" * W)
        for module in sorted(by_module):
            feature, detail = FEATURE_MAP.get(module, (module, ""))
            entries = by_module[module]
            p = sum(1 for e in entries if e[1] == "passed")
            f = sum(1 for e in entries if e[1] == "failed")
            s = sum(1 for e in entries if e[1] == "skipped")
            dur = sum(e[2] or 0.0 for e in entries)
            status = "FAIL" if f else ("PASS" if p else "----")
            out.append(f"[{status}] {feature}")
            out.append(f"        {p} passed"
                       + (f", {f} FAILED" if f else "")
                       + (f", {s} skipped" if s else "")
                       + f"  ({dur:.2f}s)")
            if detail:
                out.append(f"        covers: {detail}")
            for testname, outcome, _d, longrepr in entries:
                if outcome == "failed":
                    out.append(f"          FAILED: {testname}")
                    if longrepr:
                        out.append(f"                  {longrepr[:200]}")
                elif outcome == "skipped":
                    out.append(f"          skipped: {testname}")
            out.append("")

        untested = [m for m in FEATURE_MAP if m not in by_module]
        if untested:
            out.append("NOT EXERCISED IN THIS RUN")
            out.append("-" * W)
            for m in sorted(untested):
                out.append(f"  - {FEATURE_MAP[m][0]}  ({m}.py)")
            out.append("")

        out.append("=" * W)
        verdict = "ALL GREEN" if failed == 0 else f"{failed} FAILURE(S) -- SEE ABOVE"
        out.append(f"TOTAL: {total} tests | {passed} passed | {failed} failed | "
                   f"{skipped} skipped | {elapsed:.1f}s")
        out.append(f"VERDICT: {verdict}")
        out.append("=" * W)
        return "\n".join(out)

    def write(self):
        text = self.build()
        try:
            os.makedirs(os.path.dirname(self.report_path), exist_ok=True)
            with open(self.report_path, "w", encoding="utf-8") as f:
                f.write(text + "\n")
        except Exception:
            pass
        return text
