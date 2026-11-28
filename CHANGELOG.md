# Changelog

All notable changes to CanoPie. Versions follow `pyproject.toml`.

## 1.3.0 - 2026-11-28

### Added
- **Raw frames over a DSM** (Find canopy, *Surface model* section): each raw frame becomes a camera at
  its GPS position (attitude from DJI gimbal or Phase One IMU tags) and crowns are projected onto a
  digital surface model instead of a flat footprint. No GDAL: the model is read with CanoPie's own
  TIFF reader and coordinates are converted with pyproj. DSM projection after Overlay_drone_image
  (P. Uzcátegui León & N. B. Gonçalves).
- **Frame alignment**: each whole raw frame, orthorectified on the DSM, is registered on the
  orthomosaic (StackReg and the exhaustive search, coarse to fine, colours matched first) to remove
  its GPS error (~15 m on a Phase One P5 flight over Barro Colorado). A frame that will not align is
  placed by its matched crown, or aligned on the DSM's own mosaic.
- **Nearest raw frames**: search the *k* frames nearest a crown by GPS in a folder of raw frames
  (Google Drive works), keep the best (aligned, crown inside, most vertical) or check them first; a
  typed flying height for frames with GPS but no height; ground elevation per folder.
- **Overlay frame**: a raw frame orthorectified on the DSM and laid over the orthomosaic's viewer,
  the orthomosaic's own pixel for the frame and the frame's own (~6 mm) for each crown; a tick per
  layer, an opacity slider; a crown moved in the canopy browser moves its frame and the overlay.
- **Stitch big crowns**: a crown no single frame holds whole is stitched from its frames (placed by
  their matched crowns, one StackReg translation each, colours matched, the best match on top) and
  written as a GeoTIFF on the orthomosaic's grid at the frames' own pixel, 1 cm or 2 cm. On by
  default.
- **Raw frames in the Annotator** (*Raw frames* menu): the nearest frames of the crown on screen are
  found, stitched and laid over its orthomosaic while you annotate; the canopy browser on demand; the
  next crowns prepared in the background; *Pre-process all crowns*; overlays kept in memory for
  going back; export of the crown's GeoTIFFs; a loading bar. Placements are kept in
  `raw_frames_placements.json` (a few KB a crown); the frames' folder is never written to.
- **Annotate crowns with Claude** (Modules menu): leaf cover, phenophase, death and your own fields
  scored per crown and date by a Claude model, with the first and previous images as context,
  colours matched across dates and rules over time (wet-season death); answers go into Annotator
  properties. The raw frames' flight can be added as a date (each crown stitched from its frames);
  its answers go on the crown's orthomosaic polygon as `<field>@<date>`.
- **Remote images**: open Cloud-Optimized GeoTIFFs from links (File > Add Remote Images: HTTP,
  keyless Google Drive, OneDrive / SharePoint), and tiled ArcGIS services, including data values
  (LERC tiles); Inspect, CSV export, stats and machine learning stream from the remote file.
- **Data portals**: find streamable rasters and import vector layers (STRI data portal); Import
  Shapefile asks where from.
- **Viewer alignment**: match a few spots to keep viewers and polygons of different grids on the same
  ground, per root or for all roots, with a local fit.
- **Find canopy export**: the crown on each whole image, as JSON in its pixels and a shapefile in its
  CRS.

### Changed
- Stretch: each band keeps its own stretch, *Stretch to view*, NoData never enters the statistics,
  16-bit renders use a lookup table, a compact stretch bar.
- Copy to all roots reaches every image on the same ground; faster copies (hard links) and shapefile
  import.
- Frame alignment accepts its two methods within 5 m of each other (was 1.5 m: 223 of 948 Phase One
  frames were left on their GPS position).

### Fixed
- Frames laid over the orthomosaic vanished when zooming in.
- Remote images: hover inspect no longer waits for the network.
- Viewer alignment: the button's menu no longer crashes on a fit whose error was not measured.

## 1.2.0 - 2026-11-12

### Added
- **Annotator** (Modules menu): custom numeric, categorical and tag properties per crown, scoped to
  the project, a root or an image and optionally to certain labels; values live in the polygon's
  properties and reach CSV / shapefile exports (each property can be left out of exports). A red /
  green strip on each viewer shows what is still to fill; arrows or A / D step to the next crown;
  brush-drawn patches inside a crown give a percentage cover, never overlap between properties, are
  saved with the polygon and can be copied from the previous image.
- **Polygon Stats** for the selected polygons (viewer and Polygon Manager menus); the former stats
  window is now *Polygon Info*. Export Manager moved to the Modules menu.
- **Polygon & label appearance** (Configuration menu, and the gear beside Lock Polygons): label size
  fixed on screen or growing with zoom, colours, outline width.
- **Filter & Color**: property drop-down with hidden area / perimeter / last_modified, value
  suggestions, an attribute index cached on disk (fast re-filtering); after Apply the Polygon
  Manager and ML lists show only the matching polygons.
- Polygons record a `last_modified` date when edited.

### Changed
- The Machine Learning Manager no longer blocks the main window; its list and the Polygon Manager's
  follow clicks in the viewers, and clicking a row (or the arrow keys) moves the viewers.
- COG orthomosaics zoom in to their real pixels.

### Fixed
- Pan stuck after cancelling the locked-polygon prompt; the prompt now appears when dragging a
  locked polygon.
- `+` / `-` on polygons imported from shapefiles, a moved polygon snapping back after resizing, and
  resize lag.
- Selecting crowns while zoomed far out, and deleted polygons left drawn in the zoomed-out tiles.

## 1.1.0 - 2026-10-29

First tagged release.

### Added
- **Find canopy in other images**: register a drawn crown into other orthomosaics, raw UAV frames
  (located by EXIF GPS) and folders, with a results table and a Canopy browser to adjust or reject
  each match.
- **Export crowns**: the aligned crop of every date at each image's own resolution, plus the crown as
  CanoPie polygon files; the export folder opens as a CanoPie project.
- **Smart Canopy brush**: paint over a crown and its outline snaps to the crown edge.
- Packaging (`pip install .`, the `canopie` command), MIT license, tutorial with a generated example
  project, CONTRIBUTING guide, and CI on Windows and Linux.
- Window-by-window analysis for large rasters, one NoData rule, native OS file dialogs.

### Fixed
- Zoom-sync crash, stale band-math cache, `+` / `-` resize on COGs, smooth vertex dragging.
- Python 3.10 byte-budgeted cache deadlock.
- Earlier CSV-export, band-order, image-editor and polygon-coordinate fixes (see `BUGS.md` and the git
  history).

## Before 1.1.0

Development history from September 2025 is in the git log.
