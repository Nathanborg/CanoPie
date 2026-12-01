# Changelog

All notable changes to CanoPie. Versions follow `pyproject.toml`.

## Unreleased

### Added
- **Raw frames: StackReg's alignment is accepted when the frame's own flight confirms it.** A
  frame is aligned on the orthomosaic with StackReg and the exhaustive search, and used only when
  the two agree within 5 m. Where the canopy changed between the mosaic and the flight they
  disagree, and the frame was left unaligned. In the 107-crown run on Barro Colorado (February
  2026 frames, November 2024 mosaic), 238 such frames could be placed by their own flight with
  their alignment hidden: StackReg was within 5 m of that on 53% of them and the exhaustive search
  on 20%, but StackReg alone put the other 47% 10-60 m off, and its score did not tell which. On
  frames where the two agree, both are as good (median 0.9 and 0.8 m from the flight). StackReg's
  answer is now kept when the two disagree, the frame is aligned on the aligned frames of its
  flight (from the pictures the searches kept, no frame read), and where that lands within 5 m of
  StackReg, StackReg's shift becomes the frame's alignment and the crown is searched in it again,
  for every crown, not only those with no aligned frame. A crown none of whose frames aligned on
  the mosaic still has its other frames aligned on their flight (the flight pass), and a frame the
  flight does not confirm is left as it was, not placed by its flight. In that run 125 frames are recovered
  (81% to 89% of 1,582 aligned); by eye, the crowns sit in those frames as on the mosaic, and the
  ones the flight did not confirm show other canopy under the outline. The alignment's note says
  "StackReg alone, its flight (N frames) X m from it". `frame_align_sr_flight: False` switches it
  off.
- **Raw frames: alignment on the flight's own frames.** A raw frame that will not align on the
  orthomosaic, because the canopy changed between the mosaic and the flight (leaf drop, flowering,
  a tree dying), is now aligned on the frames of the same flight around it that did align: they are
  laid on the orthomosaic by their own shifts, and the frame is registered on them with both
  engines. On Barro Colorado every frame holding tree28 failed on the November 2024 mosaic (the
  engines 18-93 m apart on February 2026 frames); on the frames of its own flight all of them
  align. Find canopy runs it only for a crown none of whose frames aligned, after the other
  searches (in the BCI flight one crown of 55), and it reads no frame the run already read: every
  alignment keeps its frame's 0.5 m picture (lossless, about 65 KB) and each search hands it back
  with its result, worker processes included, so a frame is aligned on its flight in 0.2-0.4 s
  (the first version read up to 40 frames again: 25-80 s a frame). A frame aligned this way
  anchors the next ones of its crown. Frames of the flight the run never read are read only when
  nothing covers a frame: at most 16 a crown, 6 at a time, the ones that overlap it most first and
  the ones next to frames that already failed last (tree28 searched alone: 6 frames). The result
  is used only when the aligned frames cover half the frame, the two engines agree within 5 m and
  the score is 0.15 or more. Of 204 BCI frames that had aligned on the mosaic, 197 aligned on
  their flight, at a median 0.9 m from their mosaic shift (90% within 1.9 m, 3 over 5 m); the two
  alignments scoring under 0.15 in these tests were 42-50 m off. It needs the flight's overlap:
  with the flight thinned to 18% forward and 24% side overlap the aligned frames rarely cover
  half of a failed one (1 of 10 frames aligned; 9 of 22 in the lighter thinnings). The crown is
  then searched again in the frames that aligned, from the decode its first search made.
  `flight_pass: False` switches it off.

- **Raw frames: an alignment on the orthomosaic is checked against the flight.** On a mosaic of
  another year the two engines can agree on a wrong place. Of 207 Barro Colorado frames that
  aligned (February 2026 frames, November 2024 mosaic), the flight contradicts two. P0194077 is
  placed 39 m away by the frames of its flight; it had put tree46 on another crown (the user's
  "no" in the review), P0194075, two exposures before it on its flight line, has the shift the
  flight gives, and its own had the sign of the lines flown the other way. Searched again on the
  real frames with its flight's alignment, tree46 is found 3 m from where its outline projects,
  on one crown of its shape (13 m before). P0192595 is placed 13 m away; the mosaic matched it
  about as well at both places (0.25 where it was put, 0.24 where the flight puts it). After the
  searches, every frame that aligned is now checked against the aligned frames of its own flight
  around it, each laid by its own alignment, on the pictures the searches kept (no frame is
  read). A frame is first screened with StackReg alone at half the resolution; one that lands
  more than 5 m from its own alignment gets both engines. When they place it more than 10 m away,
  and of two halves of its anchors, each alone, at least one agrees and neither places it
  somewhere else again, its alignment on the orthomosaic is set aside, the flight's stands in its
  place, and the crowns searched in that frame are searched in it again: the new result replaces
  the first one in the table, its note saying so. A frame that only another doubtful frame
  contradicts is left as it is. On those 207 frames: 201 confirmed (0.9 m from their own
  alignment, median; 5.6 m at most), the 2 set aside, 4 not checked (too few aligned frames
  around, or the engines apart), in 0.04-0.15 s a frame. In the run of tree46 on the real frames
  the check took 7.7 s, 4.4 s of it the crown searched again, and read no frame. It needs
  aligned frames of the flight around the frame: one they cover less than half of is not
  checked. Under 10 m the two alignments are not told apart. `flight_check: False` switches it
  off.

### Changed
- **Stitch: a frame placed only by its own crown match is laid only where the others confirm it.**
  A frame that did not align on the orthomosaic (nor on its flight) was placed for a stitch by
  the crown matched in it, and laid like any other. Its GPS is 12-30 m off on a Phase One flight
  and that match scores 0.2-0.4, so it is often a neighbour or the same crown some metres off: in
  the 16 crowns annotated on Barro Colorado from 28 November to 1 December, 9 frames were placed
  this way, moved 13-47 m by their match, and tree2's stitch showed blocks of its own crown 5 m
  from where they belong. Such a frame now goes after the frames placed by an alignment or by a
  crown the user moved, and it is laid only when a quarter of it overlaps them, StackReg moves
  it at most 3 m onto them, and the canopy there correlates with theirs at 0.25 or more. The
  canopy is compared at 0.32 m, without what is larger than 5 m (the light of each frame): crowns,
  gaps and shadows, which two views of one place share. Leaves are not, and two aligned frames of
  one crown correlate only 0.0-0.5 at 8 cm. In nine of those crowns, the 6 such frames that fit
  the frames laid before them by eye correlated 0.38-0.72 and are kept, and the 3 that did not
  (tree2, ass21, dsa32) correlated -0.05 to 0.08, at most 0.19 anywhere within 6 m, and are left
  out, with the coverage of the crowns unchanged (tree2 93% to 92%). A crown with no structure
  at that scale, one even mass of fine leaves, can leave out such a frame that is right. A frame
  placed by an alignment or by the user is laid as before. The stitch's report says how each
  frame was placed and why one was left out.
- **Raw frames: a search opens its frame less.** The band count of a frame was read four times a
  search (0.6 s each from a cloud drive: 2.5 s of a 5.7 s search of a frame already read) and is
  now read once. The reduced decodes of the frames now count in the decode budget (they were never
  dropped: 6 MB a Phase One frame, every frame of a run).
- **Raw frames: a frame aligned on its flight is placed by it everywhere.** The alignment of a
  frame on its own flight was used only by the search that asked for it: an overlay or a stitch
  made afterwards placed that frame as if it had not aligned. An alignment on the flight known in
  the session now places the frame wherever it is placed next.
- **Crown annotator: death is computed, not asked.** A new built-in question, *crown present* (is
  the reference crown itself still in the outline: yes / partly / no / cannot tell), asked in a
  short call of its own with only the first image and the current one, and two computed fields:
  *dead*, confirmed by two images in a row on which the crown is not there and dated from the first
  'no' of the doubtful run (no / partly / cannot tell) that leads to them (those earlier images are
  marked once the death is confirmed), and *days dead*, counted from it; the date is saved on the
  polygon as `dead since`. A dead tree stays dead and is not sent again. On 55 crowns of Barro
  Colorado followed over 31 orthomosaics (2014-2025) this found 7 of the 8 trees that died, with no
  false alarm and a median date error of 266 days; the eighth died after the last wet-season image.
  Asking for a crown status per date had found 6-7 with 1-2 false alarms, and the same question
  inside the full call found 5 (it answered 'partly' for years). The second call adds about 40 % to
  the cost (US$1.63 against US$1.19 for 55 crowns × 31 dates with Haiku). *crown status* no longer
  ends a series by itself ("Stays" off), and the asked *dead* preset is replaced by the computed one
  (a saved project's *dead* field is upgraded).
- **Crown annotator: image quality.** A new built-in question flags the current image as good,
  poor or unusable (smeared orthomosaic pixels, a seamline or cloud over the crown, missing data,
  pixels too coarse to see the crown), so bad images can be filtered in the Annotator; the death
  rule skips unusable images instead of letting them break or confirm a death. On the Barro
  Colorado series 'poor' fell on 80-96 % of crowns of the whole-island orthomosaics (7-15 cm) and
  of the 18 March 2023 mosaic, and on 20-45 % of most 50 ha ones; 'unusable' was rare (8 of about
  1,400 answers), so it is a filter for poor products more than for single bad crowns.
- **Crown annotator: observations first.** Claude now writes what it sees in the outline before it
  answers (the tool's first field, saved as `claude_note`), instead of a note after the answers,
  which its answers sometimes contradicted.
- **Crown annotator: pictures.** Crops carry 50 % context around the crown (was 25 %), crops under
  512 px are enlarged, and when the current image is coarser the first image is also shown at the
  current pixel size, so like is compared with like (a tick in the dialog).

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
