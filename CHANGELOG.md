# Changelog

All notable changes to CanoPie. Versions follow `pyproject.toml`.

## Unreleased

### Added
- **Satellite images of the Microsoft Planetary Computer**, streamed by **File > Add Remote Images**: Landsat, Sentinel-2,
  HLS, Sentinel-1, MODIS, ASTER, ALOS PALSAR, elevation models and land cover maps, 35 datasets in all.
  - **Find in a data portal…** has it beside the STRI portal. Choose a dataset, a place (the middle of the view on screen
    is there already), dates, and how many clouds may be in a scene. Select scenes in the list and their bands beside it.
    In most products each band is a file of its own.
  - The link of a file can be pasted too. It needs a signature that lasts 45 minutes. CanoPie gets it by itself, free and
    without a login, when an image is opened and again before it expires, so a project opens on another day as well. The
    `.cogref` holds the link without a signature: an image that is added again keeps its name, and with it its polygons
    and edits.
- **Remote images as layers**: beside *Images per root*, **Add Remote Images** opens the links side by side, as before, or
  *as layers, in one viewer*: all of them, or so many in each root. It can also lay them over an image on screen; the tab
  then keeps its images. Each lies where its georeference puts it, whatever its projection.
- **Layers over an image**: other images can be laid over the image of a viewer, each in its place. Use the layers
  button on the zoom bar (beside ⌖), right-click > *Layers…*, **View > Image Layers…**, or drop the files on the
  viewer. GeoTIFFs, plain TIFF stacks, JPEG, PNG and BMP can be mixed, with other pixel sizes and other numbers of
  bands, also from a server (`.cogref`). The project keeps them.
  - **A list on the viewer** has a line for each layer. Press a name to see that layer alone, or the last line to see
    the image alone; the boxes, or Ctrl, show several at once. The percentage sets the opacity, and a right-click moves
    a layer up or down, stretches it, aligns it or takes it away. In the *Layers* window the lines can be dragged into
    another order.
  - **Only the layers on screen are read and drawn.** Of several files added the first is shown and the others wait in
    the list, so *Refresh Viewer*, zooming and moving cost what one layer costs. No more of a file is read than the
    picture shows: 3 MB for a band of a Sentinel-2 scene on the web.
  - **Each layer has a stretch and bands of its own.** The stretch bar, the band buttons and the Stretch window act on
    the layer whose name was pressed. Press the last line, the image, to put them back on it.
  - **RGB composites from the layers.** Red, green and blue can be bands of different files, such as B04, B03 and B02 of a
    Sentinel-2 scene, which come as a file each. In the Stretch window choose *RGB composite*: the three lists now have the
    bands of the image and of every layer over it. Or use *RGB composite of the layers…* in the layers menu. CanoPie starts
    with natural colours when the names of the files tell which bands they are. A MicaSense camera writes the band into each
    photo: the lists say "2 Red" there, not only "2". The composite is one more line in the list,
    with its own stretch, band buttons, opacity and place in the order, and the project keeps it. The files can have
    other pixel sizes and projections; the colours are laid on the pixels of the finest. **Cancel** leaves the layers as
    they were. A tick in the Stretch window makes the same composite, with the same stretch, over the other images whose
    layers have these bands (the next dates). A colour lies where its file lies: align the file, and the composite follows.
    **Inspect** shows the value of each file. A composite is a picture: the CSV measures the files, as before.
  - **Values from the layers.** The CSV export and *Polygon Stats* measure each polygon on every layer too, on the
    layer's own pixels, and write them as rows of their own. Three new columns say where a row comes from: *Layer*,
    *Layer Folder* and *Layer Placement* (how the layer was put in its place). They are empty in the rows of the image.
    The shapefile has the same statistics as fields `L1_…`, `L2_…`; the CSV of the ML Manager has the layers' bands as
    columns `L1_…`, `L2_…`; and **Inspect** shows the values of the layers on screen. A tick in the export window
    leaves the layers out.
  - **Projections.** The image at the bottom is the reference. A place in it is converted to the coordinate system of
    the layer and read there: no file is changed or resampled. The *Layers* window shows the projection of each file
    (of a layer, once it was on screen). A layer whose projection cannot be related to that of the image is not drawn,
    and its line says why.
  - **Images without a place in the world** (a JPEG, a PNG, a plain stack) are laid over the whole image when they have
    its shape, else in the middle until they are aligned. A raw drone frame is laid with its GPS and camera angles on
    the DSM of *Find canopy* or the Annotator, or one beside the orthomosaic; without a DSM its place is approximate.
  - **Align to this image…** (right-click a layer) finds the same spots in the two pictures and lays the layer by them.
    **Place by hand…** is for when they are too different: drag something in the layer onto the same thing in the
    image; a second point turns and scales the layer. Without either, a layer lies as well as the georeferences
    agree: with two orthomosaics 4 m apart it is 4 m off.
  - **Align the layers of this viewer…** (⌖) does it for all the layers in one window, on screen or not. It is the
    window of *Align viewers*, and its *Images* list has the layers too. The layers whose spots agree are ticked, and
    **Apply** lays the ticked ones.
  - A layer is drawn from its file, without the edits of the Image Editor. When it is an image of the project too, it
    is measured with them, as in its own rows.
- **A project in its own window**: **F11**, or ❐ beside the name of an image, moves the project into a window of its own,
  maximized, with a tab for each image of the root. The root changes as in the grid (*Previous* / *Next*, the slider,
  **A** / **D**), the image with a click on its tab or **W** / **S**. With **Fix** on, all tabs show the same place at the
  same zoom. F11 again, or closing the window, brings the project back. Nothing is read again on the way, and only the
  tab in front reads sharp detail. Another project can stay open in the main window beside it.
- **Remove an image from CanoPie**: ✕ beside its name, or right-click > *Remove this image from CanoPie…*. You are always
  asked first, and, when polygons are drawn on the image, whether to keep them. The file stays on the disk, and **Ctrl+Z**
  brings the image back. The other viewers keep their zoom and their layers, and the image stays out when the project is opened again.
- **Edit size** (right-click a polygon, under *Edit vertices*): a box with a handle at each corner makes the
  polygon larger or smaller and keeps its shape; the size is shown in % of what it was. **+** and **-** work too,
  **Enter** keeps the new size and **Esc** takes it back. Several selected polygons are resized together, each
  about its own middle. It works on any image, GeoTIFF and COG included, and each drag is one step for **Ctrl+Z**.
- **Delete all selected** (right-click, under *Delete all polygons in this group*, when several polygons are
  selected in a viewer; also with a right-click beside them): deletes them on that image, in one undo step. Their
  outlines on the other images stay.
- **The lists of polygons work alike.** The ML Manager, *Find canopy* and *Annotate crowns with Claude* have the
  Polygon Manager's list: click a polygon to select it and see it in the viewers, Ctrl or Shift + click and Ctrl+A
  for several, up and down arrows, double-click to zoom, and the same right-click menu. Each has a search and
  *Only in view*, and leaves out what a filter of the Polygon Manager left out. The Annotator's list has the
  right-click menu and the arrow keys as well.
- **A list and the images show the same selection.** What you select in a list is selected in the viewers: a range,
  the rows the mouse is drawn over, and a row taken out with Ctrl. What you select in a viewer, with a click, Ctrl +
  click or a Ctrl + drag box, is selected in every open list. (Ctrl+A in a list selects its rows only.)
- **Find canopy: Use outline crowns to correct canopy registration** (a tick above *Find*, off each
  time the window opens). When the search ends, Claude sees your outline on the source image and a
  close-up of the same place on each date, draws the crown as it is on that date and says whether the
  tree is alive, leafless, dead or gone, with its leaf cover in %. That outline is saved instead of the registered one; a gone
  tree is not saved. Without a usable answer the registered outline stays. The price is asked before
  the search; the button beside the tick sets up the key or login. The status is kept with the polygon and in `<project>/crown_redraw.csv`. Each tree is asked in order of date with the earlier answers, so a fallen
  tree stays gone, and answers that contradict earlier ones are marked *check*. Raw drone
  frames are left as registered. On 15 hand-drawn crowns the mean IoU was 0.77 without it, 0.91 with
  Sonnet and 0.78 with Haiku, both at low effort (one run each).
- **Claude connection** (Modules menu, and a button in each window that asks Claude): choose an API key
  or your Claude login in one place, sign in without typing commands, and *Test* whether it works.
- **The API key is saved as soon as it is given**, in *Claude connection* and in *Outline crowns with Claude*
  (*Remember on this computer* ticked). It was saved only when a run started: pasted, ticked and closed, it was
  lost. The window now says whether the key is saved.
- **Outline crowns with Claude** (Modules menu): Claude finds the trees in an area and Smart Canopy
  draws their edges. The area is what is on screen, the inside of a polygon or the whole image. The
  window gives the number of pictures, the time and the price, shows what will be sent, and asks
  before anything leaves the computer. You choose the model (Opus, Sonnet, Haiku), who draws the
  edges (Smart Canopy from Claude's clicks, or Claude itself), the effort, and your Claude login or
  an API key, as in *Annotate crowns with Claude*. Some of your own crowns are shown as an example,
  palms and trees outlined already are left out, and the new crowns come in as ordinary polygons, in
  one undo step. With *Leave out trees that are outlined already* unticked, it tells how many of your
  own crowns it found and how well they overlap. On 129 hand-drawn crowns of closed tropical forest,
  Opus at a high effort found 79 % (mean IoU 0.68). The instructions name bare branches as well as
  foliage: in a dry-season image 10 of 11 leafless crowns were then found instead of 8 (one run each).
  Two leafless neighbours can still be taken for one tree.
  - **Refine pass** (off by default): Claude looks at every crown again in a close-up of its own and
    draws its border again, then searches for trees that still have no outline. Of 111 hand-drawn
    crowns, Sonnet at low effort found 78 with it instead of 54 (mean IoU 0.63 instead of 0.44), and
    the part of an outline that lies outside its crown fell from 28 to 12 %. A run costs about 5 to 7
    times as much with it. *Only that, for the crowns made here before* gives those new outlines under
    the names they have; crowns you corrected by hand are left alone.
  - **Finer pictures** help too, for less: at 5.3 cm per pixel instead of that test's 8.1, the first
    pass alone found 69 of the 111 (mean IoU 0.55). *Most crowns are* sets it; the window says so
    when its numbers make the pictures coarse.
  - **Price and time** are worked out from real answers for each model and effort, and from the
    project's own last answers once it has three. At API prices a hectare in pictures of 5.3 cm per
    pixel costs about $0.10-0.20 with Sonnet at low effort ($0.50-0.90 with the refine pass) and
    $0.25-0.45 with Opus at its default effort ($1.20-2.20); at high effort 2 to 5 times that.
- **Polygon Manager: the rows of the polygons in view are marked.** With **Mark the polygons in
  view** (under the list, on by default and remembered), the rows of the polygons drawn in the
  part of a viewer on screen, at its pan and zoom, are bold and tinted, and the box gives their
  number. The list itself does not move, so you can browse it while the viewers stay where they
  are. The marks follow each pan, zoom, change of image and redraw of the polygons.
- **Polygon Manager: list only the polygons in view.** Tick **List only the polygons in view**
  beside *Mark the polygons in view*, or **Configuration → Polygon Manager: List Only the Polygons
  in View** in the main window, and the list holds only the polygons drawn in the part of a viewer
  on screen; it follows each pan and zoom (zoom out to list every polygon of the images shown), and
  the box gives how many of the list are shown. The rows of a root are still all selected when you
  move to it, but the right-click actions (delete, edit, copy, move…) take only the rows listed. A
  polygon clicked in a viewer is listed at once. Off by default; the choice is remembered and
  shared by every open project.
- **Canopy browser: an outline is edited with the viewer's tools.** A tile could move an outline
  and drag its vertices. It now also has, under the names and keys a viewer gives them: **−** / **+**
  (buttons and keys: shrink / grow one step, the viewer's own step and geometry), **✎** *Edit this
  polygon* (draw the outline again: click to place vertices or drag to trace, double-click or Enter
  ends, Backspace takes the last vertex back, Esc keeps the old outline; Shift + click starts it
  too), **Ctrl+Z** (the last change back, up to 30) and a right-click menu listing them with
  *Zoom to polygon*, *Edit vertices*, *Show in grid* and *Save*. The keys go to the tile under the
  pointer. The grid follows every change: a saved crown is rewritten and redrawn in its viewer, and
  the dashed outline of a crown not saved yet now takes the new shape too (it stayed where the
  search had put it). An outline of hundreds of vertices gets a handle every few of them.
- **Find canopy: which crowns are still missing, and on which images.** After **Save all**, the
  crowns of the search that are not saved on every image they fall in are listed in one window,
  *Crowns on the images*: a row per crown, a column per image, each cell saying *✓* (saved),
  *found · not saved*, *rejected*, *not found*, *not searched* or *–* (the crown is not in that
  image); the status line gives the count, and when nothing is missing no window opens. The same
  check, for every crown of the list whenever it was matched, is under **Missing crowns…** in the
  Find canopy window and **Missing…** in the Canopy browser. The window filters to the crowns
  missing somewhere, saved everywhere or all, finds a crown by name, copies the table, and
  **Select these crowns** selects the listed crowns in the *Polygons* list so the next **Find** searches
  them alone; a double-click shows the crown (on that image when it is saved there). A crown
  counts as in a georeferenced image when a quarter of it lies on the image's data, as the search
  has it -- not merely inside the raster's frame: on a project of 2,004 crowns and four
  hyperspectral scenes, going by the frame listed 2,292 crown-image pairs as not searched, the
  data 28. Elevation rasters and, for a located crown, images without a location are left out.
  The check reads no polygon file and runs off the UI thread (1.7 s for that project).
- **Find canopy: the crowns already found are marked, in the list and in the viewers.** Whether a
  crown had already been matched could only be seen by opening each image. With **Mark the crowns
  already found** (in the *Polygons* section, on by default and remembered), every crown of the
  list carries a dot: full green when it is saved on every image of the project it falls in, half
  amber when it is saved on some and missing on others, a grey ring when it is on none; its
  tooltip names the images it is missing on. The viewers draw a crown found everywhere with a
  green outline and one found on some images with an amber one, in every viewer that shows it;
  the others keep their usual colour, and so does everything once the window is closed. The marks
  follow each save, rejection and search, a viewer drawn again (another root) is marked again,
  and a colour given by the Polygon Manager's *Filter & Color* rules is kept. The **Missing
  crowns…** button shows how many crowns are missing somewhere, and now looks at every image of
  the project whatever the search is set to (after **Save all** the check stays with the images
  searched). On the 2,004-crown project the marks are up 1.3 s after the window opens (0.06 s of
  it on the UI thread).
- **Find canopy: a polygon clicked in a viewer takes the *Polygons* list to its row**, as in the
  Polygon Manager: the row is selected, scrolled to and becomes the highlighted crown (the one the
  image list is for); the viewers are not moved. While a search runs the row is only shown.

### Changed
- **Dropping images asks what to do with them.** In an empty tab: open only those files, or all the images of their
  folder (it used to open the whole folder without asking). With images open: add them to the root on screen, put them
  inside a viewer as layers (the one they were dropped on, or one you choose), or open them in place of the others. A
  drop on a viewer did nothing before. An image added to a root keeps the polygons and layers of the others, and one
  that is in the project already is not added twice.
- **What is laid over a viewer is listed one per line**, with its whole name, a tick and its opacity, in a list that
  scrolls and folds. The ticks of the raw frames laid by *Find canopy* and the Annotator were on top of each other,
  without their names, as soon as there were more than a few.
- **Annotate crowns with Claude was made again**, simpler, and it asks the way that worked in *Find canopy*. Claude
  follows a crown through its dates, five at a time and in order, from the outline you drew first, and sees its
  earlier answers and the last picture. *Sonnet* at low effort is the default.
  - Two things are filled in: **leaf cover (%)** and the **status** (alive, leafless, dead or gone). The other
    fields (flowers, fruit, lianas, leaf age, your own...) are under *More fields*, off in a new project; a
    project that uses them keeps them.
  - When a tree died is no longer asked: it is read from its whole series and kept as *dead since*. Dates that do
    not agree with the others are marked to check.
  - The crowns are the rows selected in the list. The window gives the number of crown-dates and **the price**
    before anything is sent, and *Stop* keeps what was answered.
  - Only what is missing is asked for. Values already there, typed or imported, are changed only with *Ask again*
    ticked, and a tree you marked *Dead* counts as dead. What Claude said of a crown in *Find canopy* is taken over
    for free.
  - Gone from the window: the key (now in *Modules > Claude connection*), the matching of colours, the reminders and
    the rules about wet months and later images.
- **+ and - keep the shape of a polygon.** They added or took off a margin of the same width all round, which made
  a crown rounder at each press, closed its bays and lost its narrow parts. They now make it 5 % larger, or as much
  smaller, and - takes a + back exactly. With many selected it is much faster: 700 crowns took a minute, now 3 seconds
  the first time and 1 after that.
- **Delete and Backspace delete every selected polygon** of the image, in one undo step. With several selected, only
  the first was deleted.
- **Find canopy: the crowns to search are the rows selected** in the *Polygons* list; there are no ticks any more. A
  click shows the crown at the zoom you have, and a double-click zooms onto it.
- *Configuration > Polygon Lists: Only the Polygons in View* (it was *Polygon Manager: List Only...*) now holds for
  all the lists.

### Fixed
- **Export Shapefile has the statistics of every band.** Its table had those of the first band alone, while the CSV had
  them all. Now each band and each formula has its columns (`R_Mean`, `band_4_Median`, `NDVI_Q5`), with the numbers of the
  CSV, for points too. A shapefile allows ten letters for a name; the `_fields.csv` beside it tells the whole ones.
- **In the shapefile written with a CSV each shape has its own numbers.** Polygons of one name on the same image got those
  of the last one (an import keeps the names of its file, so they can repeat), and so did two images of one name in two
  folders. The CSV was right. A band's column is also no longer empty where all bands of a polygon have the same value.
  And a table with too many columns is told at the end: the shapefile came without it, and only the log said so.
- **Crowns imported from a CanoPie shapefile get the numbers of their new image.** They bring the statistics of the old
  one along, and on the image of another day those stood in the new shapefile, in place of the new ones. The CSV was right.
  Now the old ones are only there under the name they have in the CSV (`prop_R_Mean`). And a point could get the numbers of
  its neighbour in a shapefile, when another point of its set lay beside the image.
- **A training, the thumbnails and the masks of the ML Manager tell which polygons they go on without**, and why. An image
  that was gone or could not be read, a polygon outside of its image or an image with too few bands was only told in the
  log. When a class lost all its pixels, the model was made without that class; now CanoPie asks first. And when a
  server refused a part of an image, the training or the thumbnails ended there without a message; now the others are made.
- **Masks and thumbnails keep all they are made of.** The mask of an image replaced that of another one with the same name
  in another folder; now the second one has the name of its folder before it (`day2_ortho_mask.png`), and so with
  thumbnails. A set of points was one pixel in the middle of them; now each point has its pixel. What lies wholly outside
  of its image left a pixel at the edge of the mask, and a picture of the image's corner; now it is left out, and told.
- **Points on a large image have the rows of the formulas in the CSV.** An image that is read in parts, because it is on
  a server or is a TIFF of more than 64 MB when it is open (23 megapixels with three 8-bit bands), had none of them
  (NDVI, ...) for points, and only the log said so; polygons had them. And a set of points spread over such an image is
  now read in small windows, near points together. Before, the box around all of them was read at once: above 1 GB the
  set was missing in the CSV, in the ML Manager's CSV and in a training, and from a server nearly the whole image was
  downloaded (for three points in its corners 168 MB, now 3). Points on an image with one band, thermal or heights, had
  no such rows with NumPy 2.5 either, on small images too.
- **A formula in capital letters leaves out the pixels without data.** `(B3 - B1) / (B3 + B1)` took them for zeros, on
  every image: in *Scene Mean*, at a point there, and in a polygon at pixels where the first band has data and another
  has none. With small letters they were left out.
- **`mean(b1)` in a formula is the number of the whole image, on a large one too.** So are `min`, `max`, `std`, `median`
  and `sum` of one band. On an image that is read in parts it was the number of the part around each polygon:
  `b1/mean(b1)` was 1 for every crown, without a word, in the CSV, in a band that an edit makes and in a training. Now
  the image is read once for it (1 GB takes some 20 seconds). One on a server is not downloaded for that: its polygons
  are left out, and the message at the end says why. *Inspect* shows the value of the preview (`~`) until a click has
  had the image read. With `numexpr` installed, a formula that is no more than `max(b1)`, `min(b1)` or `sum(b1)` gave
  each polygon its own number and points no row, on every image; it is the number of the image now, as `mean(b1)` was.
- **A CSV export that is canceled leaves CanoPie as it was.** After one that was canceled, or whose file could not be
  written, CanoPie kept fewer images in memory until it was closed, so browsing was slower, and after a failed save the
  progress window stayed. Every export that was not in the background also left a copy of its polygons in the temporary
  folder of Windows (the old ones, `canopie_csv_export_...`, can be deleted).
- **Exports and statistics tell which polygons they had to leave out.** When a part of an image could not be read (its
  server refused it), or a polygon was too large to be read at once, the polygon was missing in the CSV, and only the log
  said so. It was the same in the ML Manager's CSV, in *Polygon Stats* and in the statistics of *Export Shapefile*. Now
  each of them tells it at its end (an export in the background in the Export Manager): how many polygons are missing,
  and five of them with their image and the reason; the log names all. Polygons that lie outside of their image, or whose
  image is not found, are told as well. The files are the same as before. The *Stats* button of an image shows the other
  polygons when one fails; it showed none.
- **Inspect asks a server once for a part of an image that it refuses.** One click asked for it again and again, without
  an end. Now the approximate value stays, the status bar says why, and only another click asks again. Close to such a
  part, the pixels beside it have their exact values.
- **Change Folders Path keeps the layers of every image.** When a project was led to another folder, only the first of its
  images kept its layers; those of the others were gone from the project.
- **CanoPie no longer ends without a message some time after a layer's file could not be read** (a dead link, a drive that
  is not connected). The clock of the waiting went on, and was sometimes cleared away while it ran.
- **Inspect tells the exact values of the layers over an image of the web.** When the pixel of the image arrived before
  those of its layers, the values of the layers stayed those of the picture on screen (with a "~").
- **A small move of the view no longer reads the layers again.** At some zooms the part on screen was read anew each time.
- **Aligning the bands of one MicaSense shot takes about a minute the first time**, not four to five. These photos do not
  tell their height, so CanoPie measures the size of a pixel on the ground on the shots before and after. It did so for
  each of the nine bands. Now one band is measured and the others take its value; the nine lay within 5 % of one another.
  *Find canopy* and *Align viewers* take it too when another band of the shot was measured before. And a photo at a turn or
  at the end of a flight line is no longer measured again each time its place is asked for.
- **The file of a layer can be replaced while CanoPie is open**, also one of a single band that is not compressed: Windows
  said that it was in use.
- **Images in the sinusoidal projection of MODIS are laid in their place.** Their files tell the projection by its numbers,
  without a name, and CanoPie took their metres for those of the other image: a layer was thousands of pixels away.
- **In *Find in a data portal*, Enter searches.** It also pressed *Add selected*, which closed the window when a line was
  selected. And the lines selected before a new search are not selected after it.
- **Remote images with the same file name, added together, stay apart.** When two of them were checked at the same moment,
  both could get the same `.cogref`, and one image was lost, or its link failed.
- **Keys and signatures of remote links stay out of the log** also when a connection breaks off and is tried again. A
  link to a NetCDF, HDF, XML, JPEG or PNG file now says that this is not a GeoTIFF.
- **With *Fix* on, the view stays where you put it, from root to root.** It moved at each new root: by half a scroll bar
  (13 pixels on a screen at 150 %) when its viewers got or lost one, by up to a pixel when the pictures have another size,
  and further after a root with fewer images. It stays now with aligned viewers and in the project's own window too, and
  no pixel is lost on the way into that window and back, or with *Fix* off when an image is read again after an edit. A
  viewer also keeps what is in its middle when the window is made larger or smaller.
- **Save Project, and closing a project with Yes, write only the polygons that were changed.** Every polygon of the project
  was read and written again. With 32,769 of them that took more than 8 minutes, in which the window did not answer; now
  about 1 s, and 2 to 3 s when all of them have been read (by a CSV export, for example). Saved into another folder, the
  files of the polygons are copied as they are: about half a minute.
- **Align viewers works when one of the images cannot be read** (the link of a remote image is dead, for example). The
  window ended in an error after the search, and nothing could be applied. Now the others are aligned, and the line of that
  image says that it cannot be read.
- **Refresh Viewer (E), Ctrl+Q and going to another root are quick in a project with many polygons.** Each wrote more
  than was needed before the image came: the files of all the crowns you had zoomed on, and a list of every polygon of
  the project (35 MB for 32,770 polygons), the refresh even when nothing had been changed. Now only the polygons you
  changed are written, and the list a little later, in the background. In that project a refresh shows the image after
  0.2 s (it was 1 to 7 s), and Ctrl+Q, the automatic save and the way to the next root no longer stop the window for 5 s
  or more after an edit.
- **Zooming and moving over an image with polygons is fluid.** Each polygon was drawn by itself, and every step of the
  wheel asked all of them where they are. On a hyperspectral image with 1,307 crowns a step showed after 30 to 220 ms, and
  the window stood still again and again while zooming in; now after about 15 ms, with hardly a stop. The outlines are drawn as
  before, but a selected polygon lies over the others, so that a selection is seen also when zoomed far out. With *Show
  Labels* on, the names lie over all outlines, and a step takes a quarter of the time (100 ms with 1,307 names before).
- **Crowns dragged together, and polygons copied to the next tab, keep their whole outline.** Zoomed out, a polygon is
  drawn with fewer points. Only the one under the mouse was saved with its real outline; those selected with it, and every
  polygon copied to the next tab, were saved as they were drawn, and Ctrl+Z did not bring the points back. Letting go of
  300 crowns takes half a second now; it held the window for 4.
- **A polygon used as a mask gets its colour at once**, not at the next refresh.
- **CanoPie is no longer gone without a message when another root is asked for while a project still opens.** An image
  loader stopped halfway said twice that it was done.
- **CanoPie no longer ends without a message while GeoTIFFs load, under Python 3.10 or 3.11.** The newest pyproj for
  these (3.7) used memory it had freed when an image loader asked it a second time, for example about images in two
  coordinate systems. The Windows app has a pyproj without this fault.
- **The outlines of the polygons appear sooner.** The windows of a root were filled side by side, so all of them stood
  empty until the end; now one after the other, the one under the mouse first, and each outline takes about half the
  work. With 15,300 outlines in eight windows, the last is complete after 4 to 9 s (it was 7 to 24 s) and CanoPie
  answers meanwhile.
- **A remote image that is gone from its server is told once.** At every refresh, and each time you came back to its
  root, all the images waited for the server's answer and a message asked for another OK. The others no longer wait, the
  status bar says it from the second time on, and the image comes back when the file is there again. Everything else that
  wants such an image (a save, *Align viewers*...) asks its server once a minute at most; a refresh, and *Reload* in the
  *Layers* window, ask at once. The message, and the line of a layer from such a link, give the reason (*HTTP 404 Not Found*) without the web page around it.
- **A rotated GeoTIFF has its place in the world.** Such a file gives its position as a matrix (frames exported as
  `..._aligned.cog.tif`, for example), which was not read: its polygons went into the shapefile without coordinates on
  the ground, and nothing could be related to it. A GeoTIFF whose coordinates are those of the middle of the pixel was
  half a pixel off. Both now lie where GDAL and QGIS have them.
- **A projection without an EPSG code is used** when the GeoTIFF gives its name or its definition, also for the `.prj`
  of the shapefile. A file in metres whose projection was not known got a `.prj` that said degrees (WGS 84).
- **Random shapes have the right size on very fine images.** Pixels smaller than a centimetre were taken for degrees.
- **Large photos no longer stop the window.** The size of a JPEG was found by reading all of it, about 4 s each time
  for 128 megapixels; it is now read from the start of the file.
- **An image added to a root from another folder is there when the project is opened again.**
- **Opening one image after a folder shows it.** With one root open, a file dropped or opened next left the tab empty:
  the root was looked up among the names of the one before.
- **A dropped folder without images leaves the tab as it was**; it emptied it.
- **A project keeps its viewer alignments (⌖).** Those made before the first save, or before the project was saved in
  another folder, did not get into it. And in a tab that had held another project, the alignments of that one stayed:
  those of the loaded project were not used, and the next alignment made there replaced them in its `global.ax`.
- **A band keeps the stretch you gave it.** When the image's `.ax` was written twice within one tick of the clock, the
  content in between came back, and with it the stretch from before.
- **Ctrl + click selects several polygons on the image.** Only the first one was selected: it kept the mouse, so
  each next click went to it, and a plain click after that picked the wrong polygon. Every Ctrl + click now adds
  the polygon under the pointer, or takes it out again, and the open lists follow. A Ctrl + drag box can start on
  a polygon: it used to shift that polygon on the screen, without saving it. Locked polygons can be selected
  this way without unlocking them. Zoomed out, a box with no height or no width selects what it crosses.
- **The rows of the Polygon Manager and the polygons selected on the image agree.** A row taken out with Ctrl + click
  stayed selected on the image, and of a range only the two ends were selected there. A short, quick drag of the image
  lost the selection. Coming back to the Polygon Manager's window moved the image to the first polygon of the list.
- **"Edit" in the Polygon Manager takes one polygon and can be undone.** With several selected it deleted all of them
  for good and let you draw the last one only.
- **"Delete" in the Polygon Manager keeps to the image shown.** A polygon imported from a shapefile was deleted on
  every date, without a word. Polygons that are not on the image shown are now deleted from the others only after a
  question.
- **A polygon whose file cannot be read for a moment is no longer lost.** When another program held the file (a sync
  program, for example), the next save wrote the polygon back without its outline. The file is now left alone, and the
  change is kept and saved when the file can be read again. A save that fails is tried again as well.
- **A changed polygon is drawn as it is when the project is opened again.** Zoomed out, it had its outline of the last
  full save, though the file held the new one.
- **An older project keeps all its polygons.** Such a project has them inside `project.json` and no `polygons`
  folder. The first polygon drawn there made the folder, which from then on is all that is read: at the next opening
  every other polygon was gone. Changes to the polygons it had were lost too, without a message. Now the first
  change gives each of them its file, and changes and deletions are saved at once, as in any project.
- **CanoPie no longer risks crashing after a CSV export.** The export turned on Python's crash
  log (faulthandler) and left it on for the rest of the session, set to write out every thread.
  Windows raises harmless notices on its own threads, for instance as a window closes, and the
  crash log took each for a crash. Writing out the main thread from that other thread, while it
  kept running, could crash the program: it did crash test processes, at their end, after an
  export or with a window shown. The crash log is now on only while an export runs, for the
  thread that crashes, and is left alone when something else turned it on. A background export
  also closed its log while the crash log kept writing to it (into whichever file opened next);
  that log now goes in the temporary folder, so the export's working folder is removed again.
  The QC suite's own crash log, and the occasional exit code 139 its notes put down to a native
  race, came from the same thing.
- **A project opens with exactly the images, roots and pairs it was saved with.** At opening,
  `root_mapping.json` took the place of the images listed in `project.json`, though it could be older
  or say less. Of 328 projects on one computer, 30 opened otherwise than they were saved:
  - two folders with an offset above 0: every pair was shifted by the offset once more, and a full
    save would have kept the wrong pairs (20 projects);
  - two folders and a mapping written by an early version: no root had a partner (3 projects);
  - a changed batch size or folder was undone (a project of 16 roots opened with 7);
  - an image from another folder than the first of its root was looked for in that first folder: with
    two files of one name, one image was shown twice;
  - roots of the second folder without a partner were dropped, so a later offset could not reach them.

  Crowns come back too: one whose root number was not that of its image was loaded but not drawn (1,647
  of 2,069 in one project). A second folder that is out of reach, on an unplugged drive for instance,
  keeps its place in the project. A project never saved no longer leaves a `root_mapping.json` in the
  current directory.
- **A project that could not be opened is no longer replaced by an empty one.** When its folder was not
  found (an unplugged drive), an empty tab stayed, and answering *Yes* to "save before closing?" wrote
  that empty tab over the project: no folder, no roots. Nothing is saved from such a tab now, and a
  message says so.
- **File > Change Folders Path shows the images of the new folder.** In a project with one folder
  the roots kept the images of the old one, also after the project was saved and opened again. Now
  they hold those of the new folder, in batches of the size asked for, and crowns go to the images
  of the same file name. A crown without one is kept but not drawn, and is back when a folder with
  its image is chosen. The layers over an image and the alignments (⌖) go along too. A project whose
  folder was not found gets its crowns, batch size and coordinates back too. Cancelling, or choosing
  a folder without images, changes nothing.
- **Crowns no longer vanish after Filter Similar Images took out a whole root.** The later roots have
  another number then, but the file of a crown brought its old one back, and from the second visit on
  the crown was not drawn until the project was opened again.
- **Change Batch Size takes seconds, not minutes, with tens of thousands of crowns.** It wrote the new
  root number into every polygon file, and the window did not answer until that was done: 14 minutes for
  32,000 files, most of it Windows' virus scanner, which checks a file when it is first opened. The files
  stay as they are now, and CanoPie takes the root of a crown from its image. Two crowns that could stay
  hidden are drawn now: one deleted before the change, when the delete is undone after it, and one of a
  filtered-out image, when the image is back (the crowns of IMG_10 were given the root of IMG_1).
- **CanoPie no longer crashes now and then just after a project was opened or its batch size changed.** The
  small pictures over the root slider are made in the background. When Python freed memory between the
  last of them and its arrival in the window, the program went down.
- **The quick Save no longer deletes the crowns of an older project whose folder was not found.** Such a
  project can have its crowns in project.json only, and *Save* in the toolbar of its empty tab, or the
  autosave, wrote the empty tab over them. Nothing is written now, and *Save* says so.
- **The CSV no longer gives an image the coordinates of another root.** A root without coordinates got
  those of another one, picked by its number from the sorted names ("Root10" comes before "Root2").
  *Lat* and *Long* are now those of the root, of its images, or of the root paired with it in the other
  folder; without any, the cells are empty. Roots also kept their former coordinates after *Change Batch
  Size*, and when other images were opened in the same tab; they are read again now. A project already
  saved with wrong ones keeps them: change its batch size to another number and back, then File > Save
  Project.
- **A Polygon Manager filter now holds across CanoPie.** The polygons a *Filter & Color* left
  out dropped out of the viewers and of the Polygon Manager's and ML manager's lists, but the
  annotator still listed them, the Find canopy window still offered them, and CSV export and the
  ML manager still exported them. Now all of these go by the filter: the annotator's polygon
  tree and statistics, the Find canopy *Polygons* list (the crown the window is on stays), the
  main CSV export and its shapefile, and the ML manager's training and CSV exports, pixels
  included. A polygon counts as kept as it does in the lists: shown, and coloured when some rule
  gives a colour. A polygon drawn after the filter is kept, and **Clear Filters** brings
  everything back. The CSV export's message says how many polygons the filter left out.
- **A tile of the Canopy browser no longer fails when an image's reader is let go during its
  read.** CanoPie keeps the readers of the last 8 images open and closes the oldest when another
  image is opened; a change of display bands closes them all. A reader closed while another
  thread was still reading from it -- a Canopy browser tile, a viewer, an export -- lost its
  thread pool or its file under that read: on the pearson project a browser tile of the 2024
  Drive orthomosaic failed with "cannot schedule new futures after shutdown". Now a close asked
  for during a read waits for the read to end, and a reader closed just before its read opens
  again what it needs.
- **Moving the mouse over a remote image no longer streams it at full resolution.** Hover
  *Inspect* reads the pixel under the pointer on every mouse move. On a remote image (`.cogref`)
  it downloaded, in the background, the full-resolution tile under the pointer each time the
  mouse crossed into a new one, whatever the zoom. On the pearson project's Google Drive
  orthomosaic (512-pixel tiles of four 16-bit bands, about 0.9 MB each), a 4-second sweep across a
  zoomed-out view pulled 3.7 MB of full-resolution tiles while the view itself showed overview
  level 4, and those downloads shared the connection with the view's own tiles. A hover readout
  now never downloads: it is exact when that tile is already in memory (a view at full resolution
  has read it), otherwise it is the preview's value, its band names marked "~". A click with
  *Inspect* still fetches the exact value. The log also no longer gets one
  `[_get_export_image] CACHE HIT` line per mouse move: they filled `app.log` (2 MB every ~40 s)
  and rotated everything else out of it.
- **Zoom to polygon zooms on coarse imagery.** *Zoom to Polygon Points* (Polygon Manager), *Zoom to
  polygon* (a viewer), **Show in grid** and the zoom after a Find canopy search all stopped at
  200 % of the image's resolution. On 1 m hyperspectral scenes a crown is 5 - 16 pixels across: it
  came out 9 - 29 pixels on screen, 1 - 6 % of the viewer ("not zooming at all"). A polygon that
  200 % would leave small is now magnified until it takes about half of the viewer's shorter side,
  never to fewer than 24 image pixels across. The view also kept 2 % of the *preview's* longer side
  in sight, which on the 1/64 preview of a 164,598-pixel orthomosaic is 3,665 image pixels: a
  256-pixel crown was framed at 5 % of the viewer, and is now at about 45 %. Polygons that were
  already a good part of the view at 200 % are framed as before.
- **Find canopy no longer stalls on a project with thousands of crowns.** Where the image shift
  cannot be measured, the crown is placed by the other crowns outlined on both images. Every such
  crown of the project was handed to that fit (1,600 on a four-scene hyperspectral root), whose
  leave-one-out cost grows with the square of that number: one crown had not finished after 100 s
  and the search looked frozen. Only the 40 nearest the crown are used now (`NEIGHBOUR_MAX`): three
  scenes are searched in 3 s. Pressing **Find** also read the sidecar of every crown of the source
  and of every image to search before starting (5,200 files, a 3-4 s freeze); the crowns are now
  only indexed from the overview and the nearest ones are read where they are needed, off the
  window's thread.
- **Find canopy no longer takes the program down on an image without the source's bands.** The
  canopy browser read every image with the SOURCE's bands. A crown searched from a hyperspectral
  scene shown as bands 54, 34, 18 gave, on the RGB orthomosaic of another root, a tile with no band
  at all, and Qt read the picture from an empty buffer: an access violation in `QImage::copy`
  right after the search (*All roots of this project*, twice on 2026-12-19). Each image is now read
  with its own bands where it lacks the source's (`canopy_finder.target_bands`, the rule the search
  already followed), and no picture is built from an array without checking its size
  (`qimage_from_u8`): a tile that cannot be shown says so instead.
- **Closing CanoPie or a project during a Find canopy search no longer aborts it.** The search,
  the image check, the overlay and the stitch ran in threads owned by the finder window; closing
  the application deleted the window and the running thread with it, which Qt answers by aborting
  the program ("QThread: Destroyed while thread is still running"), leaving the search's worker
  processes behind. The threads are no longer owned by the window; they are held until they end,
  and asked to stop and waited for when the application quits. The worker processes of a search
  now end by themselves when the application that started them is gone (after a crash they stayed,
  idle, until the computer was restarted).
- **Find canopy: after a search and after Save all, the crown is selected and zoomed onto in
  every viewer that shows it** -- the image it was searched from, and every image where it has an
  outline, also those that already held it and were left as they were (it was selected only where
  it had just been saved: nowhere after a *Save all* in a project whose crowns are outlined on
  every image). Several crowns in one run are all selected, and the viewer shows them together.
  While the finder window stays open, a viewer that comes to an image of the run -- the root was
  changed -- gets the crown selected there too, and zoomed onto with *Zoom the viewers to the
  crown* ticked; a redraw of the same image leaves the view alone.
- **Canopy browser: a tile looks like its image in the grid.** A tile was stretched by the
  percentiles of its own window and always interpolated: the 30-pixel window of a 1 m
  hyperspectral scene, drawn at ten times its size, was a green blur that did not look like the
  scene it was cut from. A tile is now mapped with the limits the grid draws the image with (the
  viewer's own when the image is on screen, else the same stretch of the image -- its `.ax`, its
  root's, the project's -- computed over the image, not the window; `display_limits`), NoData is
  white as in the grid, and a magnified tile shows the image's pixels as they are (smoothed only
  when reduced). On the gigante scenes a tile and the grid now differ by at most one grey level.
  Every tile of a page has the same size, whatever the size of its window.
- **Canopy browser: a tile is drawn with its own image's bands and stretch.** Three things made a
  tile differ from its image in the main viewers, mostly on hyperspectral scenes. (1) A tile was
  read with the bands the SOURCE of the search is shown with: a crown searched from the RGB
  orthomosaic gave, for each 284-band scene, a tile of the scene's bands 1-3 (~390 nm: grey
  noise), stretched by itself, where the viewers show the scene with the bands and the stretch
  chosen for it (bands 35, 23, 11 at 2 - 98 %). A tile now takes the bands its own image is shown
  with (`display_bands`: its viewer's when it is on screen, else those of its stretch, its saved
  display bands, the first three); the search still matches on the source's bands. (2) An image of
  a root that is not on screen was stretched by the 2,048 pixels around the crown: on the
  orthomosaic, dark forest alone, limits 19 - 136 where the viewer -- which takes them from the
  whole picture -- uses 0 - 254, so the tile was much brighter. Its limits now come from the
  viewer's own stretch engine over the picture the grid keeps of the image, or over the whole image
  read from an overview level (a large file with no overview keeps the piece around the crown).
  (3) A root shown a second time takes its pictures from a cache and its viewers came without
  their stretch limits, so the tiles of that root fell back on limits of their own; the limits are
  now kept with the cached picture (a zoom tile of such a viewer also keeps the picture's stretch
  instead of its window's), and a stretch applied from the stretch dialog records which bands its
  limits belong to. On the gigante project a tile of a scene is now the viewer's picture level for
  level, searched from the orthomosaic or from a scene, on screen or not. A tile also follows a
  stretch or a band choice changed in the main window, when the browser gets the focus back: the
  picture alone is replaced, the outline, the zoom and an edit under way stay.
- **Find canopy: a ticked crown is searched with its own outline.** The image list of the window
  belongs to the HIGHLIGHTED crown, and a click on a row or on a crown in a viewer moves the
  highlight. With crown A ticked and crown B highlighted, the first ticked crown was searched with
  the highlighted crown's outline and images: B's outline was saved on every image as "A". A
  search is now built from the ticked crowns alone, each from the image it is on and with its own
  outline; the list's ticks apply to the highlighted crown when it is one of them, every other
  crown chooses its own images. A crown listed as "crown [image]" (it is on another image) is
  looked up on that image, where it gave "The source polygon was not found".
- **Find canopy: the image list is made again when it no longer fits.** "Viewers of this root"
  was listed when the window opened; after a root change, *Find* searched the images of the root
  left behind. The list is now checked against the root shown and the crown's outline, and made
  again before the search when they changed. A list that arrived late for a crown the user had
  left replaced the list on screen; it is now kept for when that crown is asked again.
- **Find canopy: closing the window ends its work.** Closing it while it searched (or Esc, which
  only hid it) let the search finish behind: its last steps opened the canopy browser, zoomed the
  viewers, and laid frames over the mosaic. A closed window now does none of that (what was
  already saved is written and drawn), Esc closes it, and a retry waiting for a worker is dropped
  with the crown it was for.
- **Find canopy: replacing a crown keeps its patches, and its backup.** A replaced crown kept
  its `properties` only; the Annotator's painted patches and the mask flag were dropped. They are
  now carried over (patches re-expressed in the new record's basis). Each replaced crown also
  wrote a zip through the re-projection backup, which keeps five per image: replacing thirty
  crowns of an orthomosaic left five backups and pushed out the image's own crop / rotate ones.
  Replaced crowns now go into one zip per image and day
  (`polygons/.reproject_backup/<date>_<image>.found.zip`), each as it was before its first
  replacement.
- **Find canopy: a file that could not be read is asked again.** A read that failed -- a network
  drive that stalled, a remote orthomosaic that did not answer -- was remembered as an answer, in
  caches kept on disk: the frame "has no GPS", the GeoTIFF "is a plain TIFF", the flight stretch
  "cannot be measured". The image was then left out of every search until the file changed (a
  `.cogref` never does). A failed read is no longer stored, a stored "plain TIFF" is not trusted
  for a remote file, and a frame calibration that failed on an error is tried again in the next
  session. An image whose edits (.ax) could not be replayed is reported as such when the .ax
  crops, rotates or resizes it, instead of being read raw at the wrong place.
- **Find canopy: an edited image is read reduced when a reduced read is asked.** A window of an
  image with pixel edits (.ax: NoData values, a band expression, histogram matching...) came back
  whole at full resolution whatever reduction was asked, so the stretch of a tile or the wide
  first window of a search on a large edited image allocated all of it. It is now read in strips
  of bounded size, each averaged down as it is read (the result is the block mean of the full
  read).
- **Shapefile import: long field names come back.** Export writes the full names of fields longer
  than the DBF's ten characters to `<name>_fields.csv`; the import never read it (the module used
  `csv` without importing it and the error was swallowed), so every re-imported shapefile had
  the truncated names.
- **A blocked .ax write is retried.** Windows refuses to replace a file another thread or program
  holds open for a moment (a reader, the indexer, antivirus); the write was then dropped with a
  warning and the stretch or edit just made was not kept. The replace is tried five times
  over about a third of a second; the file is still never written in place.
- **Find canopy: a search is busy until its results are handled.** The window went by its search
  thread alone, so between the thread ending and the results being handled (the after-steps, the
  stitch) it reported "not busy". The Annotator's raw frames ask exactly that, to hide the
  loading bar and to prepare the next crown: on a loaded machine the gap grew from microseconds
  to 0.2 s and a QC test caught it. The search now counts as running until its end is handled.
- **Find canopy: smaller fixes.** *Use this frame* writes and draws what it saves at once. The
  neighbour fallback takes only crowns drawn on the same source image (those of another image
  measured the shift of another pair). *Stop* keeps the results held for that fallback instead
  of dropping them. An image of a plain external folder no longer takes the .ax of a project
  image of the same name. A tile of an image off screen follows a stretch changed since the
  search, uses per-band limits in the right colour order for a JPEG / PNG, and shows a raster
  loaded whole with its first three bands, as the grid does. A JPEG export writes each image
  with the bands it is displayed with (a 284-band scene found from an RGB orthomosaic was
  written with its bands 1-3).
- **Canopy browser: fixes to the outline tools.** After a page was rebuilt each tile was fitted
  before it had its size, so the crown was drawn far too small; a tile is fitted again when it
  gets its size, until the user zooms or pans it. The "Alignment spots" browser of *Align
  viewers* no longer offers shrink, grow and *Edit this polygon*: a spot is its four corners, and
  a grown spot (68 vertices) made the re-fit fail. Saving a tile, or clicking a vertex handle
  without dragging it, no longer marks the result as moved by the user; *Save* removes the dashed
  "not saved" outline from the grid; Ctrl+Z while an outline is drawn again takes the last vertex
  back instead of changing the outline underneath. A saved crown reshaped or deleted in the main
  window is taken over by its tile when the browser gets the focus back (the tile kept the old
  outline and the next edit wrote it back), and the source tile keeps an outline edited in the
  browser when the page is rebuilt.
- **Canopy browser: Save all opens no window and leaves the browser where it is.** Save all
  rebuilt the page twice; each rebuild showed every tile's *Save* button, then every old tile, as
  a window of its own for a moment, and reset the zoom of every tile. Saving now only brings the
  captions and *Save* buttons up to date. A tile's caption no longer sets the width of the window
  (an 86-character scene name made the browser 4,480 px wide, and a caption that changed resized
  it again): the file name is shortened in the middle, with the whole path as its tooltip.
- **Find canopy: a crown picked in the *Polygons* list is shown in the grid at once**, as in the
  Annotator's and the Polygon Manager's lists: a click (or the arrow keys) zooms every viewer
  holding the crown onto it and selects it there, on the root shown. The grid changes root only
  when no viewer on screen holds the crown (it then goes to the image the crown is searched from).
- **Find canopy: a saved crown stays highlighted.** Saved or replaced, the crown is selected in the
  viewer that shows it (a replaced crown is a new item, and its dashed outline is gone, so it could
  not be told from the crowns around it). Saving no longer rewrites the polygon overview on the
  window's thread (1.45 s per save with 7,700 crowns, now 0.13 s).
- **Find canopy: the window fits the screen.** It was at least 1,665 px wide with a long file name
  in the source box, and grew taller with every section. The sections now scroll inside a 760 x 700
  window (380 px at the narrowest); *Crowns* and *Search in* are open, and *Surface model (DSM)*,
  *Registration* and *When found* start folded (click a title to unfold it; this is remembered).
- **Moving the root slider onto a root of large images no longer takes the program down.** The
  slider's preview made its thumbnail from the WHOLE first image of the root (3.9 GB decoded for a
  284-band scene, about four copies of it while it was stretched), on the window's thread. It now
  reads three bands -- the viewer's display bands -- of a reduced window (0.1-0.2 s, about 100 MB),
  never decodes a whole file larger than 256 MB, and does not fetch a remote image for a preview.
- **The root slider and the grid always end on the same root.** A move of the slider (a click on
  its groove, the wheel, **Next** / **Previous**) moves the slider at once and loads the root a
  quarter of a second later. A load that began in between (*Refresh viewer*, the reload after a
  polygon edit) threw the move away: the slider showed one root and the grid stayed on another. The
  slider was also greyed for the length of every load, so a click on it while a root loaded did
  nothing. It now stays usable while a root loads and its last position is where the grid goes
  (the root that was loading is not drawn in between). **Next** / **Previous** are still ignored
  while a root loads.
- **Releasing the root slider loads its root once.** A release (and the *Go to root* box, and a
  crown picked in Find canopy on another root) started the load, cancelled it and started it
  again; a release on the root already shown reloaded it. One release is now one load, and none
  when the root is the one shown.
- **Small crowns no longer draw as triangles.** The polygon overview simplifies every crown on a
  16-pixel grid; on a coarse raster a crown is smaller than that (3-10 px on 3.4 m scenes) and was
  left with its first four vertices: 4,280 of 5,724 crowns of one project. A crown is now never
  simplified on a grid coarser than a sixteenth of its own size, and one under 64 vertices is
  stored whole; the zoomed-out tiles keep a rough ring of a crown smaller than their tolerance
  instead of a sliver. An overview written before this is repaired the next time the project opens
  (its collapsed crowns are read from their files again, once).
- **Opening a root with thousands of crowns no longer holds the window.** Every viewer of the root
  drew all its crowns in one call, one viewer after another (four viewers, 5,700 crowns: the window
  did not answer for 3-4 s on a busy machine). Each viewer now draws a slice per event-loop turn
  (the longest hold fell to 0.7 s, mostly the images themselves) and shows its crowns when the last
  slice is in; the tiles simplify their crowns in one pass.
- **Import Polygons from Project works on orthomosaics** (BUG-027). It needed a folder of photos
  with camera GPS, so a project opened from an orthomosaic file was refused. Georeferenced images
  are now matched by the image itself: the same orthomosaic keeps each polygon on its pixels, even
  if the two projects crop it differently, and another orthomosaic gets it on the same ground.
  Polygons that can't be placed are listed, not guessed. Photo projects import as before.
- Canopy browser: it no longer freezes while its pictures load. They were read one after another in
  the interface's thread, so a page of six remote images waited for all six before anything was
  drawn. The page now opens at once with the outlines, the pictures are read in threads and appear
  as they arrive, and leaving a page drops the reads still queued for it. A large window of a remote
  image is shown from an overview first, then at full size. A picture that cannot be read says why
  in its tile, with a *Retry* button.
- Remote images: a lost connection fails after one wait, not one per tile. Each map tile tried a
  failing name lookup four times, 16 tiles at a time (49 s for 10 tiles, 196 s for 49, at ~12 s a
  lookup). The first slow failure now marks the server unreachable for 30 s, and the reads behind it
  fail at once.
- Remote map services: a tile that could not be downloaded is an error. It was returned, and kept
  until CanoPie was restarted, as empty (black) pixels, which searches and exports read as the
  image. A service that could not be reached when first asked is no longer remembered as an image
  without a georeference or a size.
- Tutorial, section 10 (Follow a crown through time): it now gives what 1.3.1's Find canopy
  dialog gives on the example with its defaults. `tree_3`, bare on the last date, is no longer
  found there (the halved registration grey; 1.3.0 found it at 0.56): it is listed as a low score,
  and the tutorial moves it onto the bare crown by hand in the Canopy browser. The search starts
  from the image's own shift, so the table's *Offset (m)* is measured from there, not from the
  georeference; on the last date that shift is not measured and the crowns start from where the
  other crowns were found. The default method is StackReg, not Exhaustive as the tutorial said,
  and the *Between orthomosaics* option is described. A QC test runs the search with the
  dialog's defaults.

## 1.3.1 - 2026-12-08

### Added
- **Find canopy: between orthomosaics, the crown is searched from the image's own shift.** Two
  orthomosaics of different surveys rarely sit on one another (2.5 m apart at the median on Barro
  Colorado, up to 11 m), and a free ±30 m search put 16% of the crowns more than 5 m off, on a
  neighbouring crown that looked alike, with a score no lower than a good match. The target's own
  shift is now measured around the crown first (two engines that must agree), and the search starts
  there and stays within `ortho_shift_radius_m` (5 m): on 229 misplaced crowns the outline came back
  to 1.1 m (median) from its expected place, and 150 well-placed ones moved 0.3 m. The match is kept
  only when it is found within 3 m (`ortho_shift_keep_m`) of where the shift puts the crown;
  otherwise the outline is the source outline moved by the shift alone (status "geo", the match kept
  in `extra["registered_pts"]`). On 93 crowns over 31 Barro Colorado orthomosaics (2014-2025), a
  third of the matches were low scores and a fifth of those sat more than 5 m from the shift, on a
  look-alike neighbour, and small crowns were "found" 3-11 m off with scores of 0.20-0.25. Where the
  shift cannot be measured, the free search runs and the result says so; raw frames are not
  affected. Off in the engine's defaults; the Find canopy dialog turns it on (*Between
  orthomosaics: search only within ... of the image's own shift*).
- **Find canopy: where the image shift fails, the other crowns place the crown.** When a crown's own
  shift cannot be measured, the shift the other crowns measured on the same image stands in for it
  (`neighbour_shifts`: the median of the 5 nearest, at least 3 within 250 m); leaving each crown
  out, it gave the crown's own measured shift to 0.5 m (median; 95% within 2 m). Without those, the
  crown is placed by the other crowns outlined on both images (viewer alignment's local fit of their
  outlines, mismatched ones rejected; with fewer than three, the free search runs as before) and
  searched within the same 5 m. Find canopy holds such a crown back until the other crowns of the
  run are matched on that image; the project's own crowns outlined on the source and on that image
  count too. On the Barro Colorado orthomosaics (55 crowns, 7 dates) that fit put 4% of the crowns
  more than 5 m from their expected place, as the image shift did, against 22% for the free search
  and 53% after an automatic viewer alignment of 12 picked spots.
- **Raw frames: FLIR Duo Pro R.** Its frames' `Camera:Pitch` is -90 at nadir, not 0 as on the Phase
  One iXM; read the Phase One way, every frame was "tilted -84° from nadir" and got no DSM camera.
  The camera now leans 90 + Pitch from nadir towards `Camera:Yaw`, the heading staying the flight
  line's. A camera with no usable sensor size takes the median focal length of its flight (at least
  8 measured frames) instead of each frame's own, which ranged 3,300-5,200 px (scales found at the
  ±8% limit: 38% to 28%). A source whose third band copies its second, as the FLIR mosaic (R, G, G +
  thermal), registers on green (its colour grey was 2R alone), and the whole-frame alignment on such
  a mosaic does too. On 21 crowns drawn on one FLIR Duo Pro R mosaic and searched in the visible
  frames of 34 flights over 15 dates, 1.3.0 registered 282 of the 315 crown × date picks (the other
  33 were DSM projections kept after a refused registration) and now all 315 are; frames aligned on
  the mosaic rose from 62% to 86%, searches refused as too far fell from 459 to 284, and the picks'
  median score (NCC in red and green on the mosaic) rose from 0.353 to 0.379, with picks under 0.15
  down from 33 to 5.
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
- **Crown annotator: crown status and leaf age.** New built-in fields: *crown status* (leafy,
  leafless with fine twigs intact, dying, dead snag or gone; "dead snag" and "gone" are final),
  *gap*, *fine twigs*, *new flush*, *same crown*, and *new leaf age*, the days since the last flush,
  computed by CanoPie and never asked: empty before a flush is seen, on leafless, dead or gone dates
  and after a gap of more than a year, a leafless-then-leafy crown counting as a flush. Each tree's
  first image in the project always joins a run as the reference (not annotated), so a run on one
  root or one image still sees the crown as first drawn. Each call's seconds, tokens, cost and cache
  use are recorded.

### Changed
- **Find canopy: the registration grey is halved.** A colour image is registered on B + 2R - G (the
  notebook's wood index), which was clipped to 0-255: around a crown 15-66% of the pixels went over
  255 depending on the orthomosaic, so on a bright one StackReg and the search compared nearly white
  windows. It is now (B + 2R - G) / 2. On five Barro Colorado orthomosaics, 93 crowns each, the
  crown matches kept rose from 210 to 356 of 465 (2023-05-26: 14 to 54; 2023-06-15: 10 to 61;
  2023-06-19: 41 to 76; 2017-06-15: 55 to 75; 2015-09-24: 90 either way). A single band chosen for
  registration, as the FLIR mosaic's green, is unchanged.
- **Raw frames: on a frame aligned on the orthomosaic, the crown is searched no further than 5 m**
  (`dsm_aligned_max_move_m`), the move a match may make and still be kept (it was searched to
  `dsm_aligned_radius_m`, 12 m). Searched to 12 m, a neighbour 5-18 m away outscored the crown, was
  refused as too far and left the DSM projection: 33 of 315 crown × date answers over 15 FLIR Duo Pro
  R dates on one mosaic.
- **Raw frames: the best frame is chosen by view angle in 5° steps,** the score deciding within a
  step. A DSM projection kept because the registration went too far now counts as neither aligned
  nor placed: it was suggested over frames where the crown was found (33 of 315 picks), and it
  matched the mosaic once in 453 such refusals.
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

### Fixed
- Raw frames: a refined result kept no view angle and ranked as the most vertical view.
- Crown annotator: models that refuse a forced tool call (Sonnet and Opus 5.5) are asked without
  forcing it; yes/no answers written in words are read; a number field over a categories property
  becomes a slider instead of failing on every answer; a total, new, young or old leaf cover is no
  longer a share, and categories no longer hold commas.
- Annotator: clicking a crown's own row in the list goes to it, as in the Polygon Manager.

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
