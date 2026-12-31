# CanoPie tutorial

A tour of CanoPie on a small example project that you generate on your own computer
(synthetic data, no download), so every step gives the same result for everyone. It
takes about 30 minutes; each section can also be read on its own.

1. [Install](#1-install)
2. [Make the example project](#2-make-the-example-project)
3. [Open a project, roots and viewers](#3-open-a-project-roots-and-viewers)
4. [Open images from one or two folders](#4-open-images-from-one-or-two-folders)
5. [Draw and manage polygons, and the Smart Canopy brush](#5-draw-and-manage-polygons)
6. [The image editor: non-destructive edits, histogram matching, band and boolean math](#6-the-image-editor)
7. [Extract statistics to CSV](#7-extract-statistics-to-csv)
8. [Machine learning](#8-machine-learning)
9. [Phenocam series: filter similar images](#9-phenocam-series-filter-similar-images)
10. [Follow a crown through time: Find canopy in other images](#10-follow-a-crown-through-time)
11. [Export images and other tools](#11-export-images-and-other-tools)
12. [Run the tests](#12-run-the-tests)

## 1. Install

On Windows, the simplest is the standalone app: download `CanoPie-<version>-windows.zip`
from the [latest release](https://github.com/Nathanborg/CanoPie/releases/latest), unzip
it and run `CanoPie.exe` (no Python needed). From source, on any system:

```sh
conda create --name canopie-env python=3.10 -y
conda activate canopie-env
git clone https://github.com/Nathanborg/CanoPie.git
cd CanoPie
pip install -r requirements.txt      # or: pip install .   (adds a `canopie` command)
```

[ExifTool](https://exiftool.org) is optional: it is only needed to put the images'
EXIF metadata in the exports (**File > Set exiftool Path**).

## 2. Make the example project

```sh
python examples/make_example_project.py canopie_example
```

It writes, in `canopie_example/`:

| Folder | What |
|---|---|
| `mosaics/` | Three dates (2024-02-10, 05-12, 08-20) of a 4-band orthomosaic -- bands R, G, B, NIR; 10 cm; UTM 21S -- of the same 90 m patch of canopy. Each date's georeference is off by a few metres, as flights are, and one tree (`tree_3`) is bare on the last date. |
| `phenocam/` | Five RGB frames of a fixed camera over the canopy, in changing light. |
| `flight/multispectral/`, `flight/thermal/` | Raw frames of a drone flight, as two cameras write them: four captures of four single-band frames (`IMG_0001_1.tif` ... `IMG_0004_4.tif` = R, G, B, NIR) and one thermal frame per capture, numbered by its own camera (`IMG_0101_IR.tif` ...). |
| `project.json`, `polygons/` | A CanoPie project with two roots (`Mosaics`, `Phenocam`), five crowns (`tree_1` ... `tree_5`) drawn on the first date, and three training classes (`leaf`, `bare`, `understory`). |

## 3. Open a project, roots and viewers

```sh
python main.py        # or: canopie
```

**File > Load Project** and choose `canopie_example`. A project is a set of *roots*: a
root is a group of images shown together in synchronized viewers -- the bands of one
capture, the sensors of one flight, the dates of one site, or one phenocam frame. Here
the first root, `Mosaics`, shows the three dates side by side. **Next** / **Previous**
(or the slider) move between roots; **Zoom All** and **Rectangle Zoom** zoom every
viewer of the root together. The slider can be moved while a root is still loading:
the grid goes to the root it was last put on.

- **View > Select Display Bands…** chooses the bands shown (e.g. 4, 1, 2 for false
  colour). **Stretch…** sets the contrast for one image, a root or the whole project.
  Display settings never change the files.
- **Inspect** shows every band's value under the cursor.
- **Show Map** places the roots on a map when the images carry GPS.
- **File > Save Project** writes `project.json`; polygons are saved as you go.

### One image at a time, on the whole screen

**F11**, or ❐ beside the name of an image, moves the project into a window of its own, maximized,
with a tab for each image of the root. Drawing, the right-click menus and the buttons are the same
there.

| To | Do this |
|---|---|
| see another image of the root | click its tab, or press **W** / **S** |
| go to another root | **Previous** / **Next**, the slider, or **A** / **D** |
| see the images side by side again | press **F11** again, close the window, or press *Bring it back* in the main window |

With **Fix** on (on the zoom bar), all tabs show the same place at the same zoom: change the tab to
compare the dates of a crown. A polygon picked in the Polygon Manager brings its image to the front.
Another project can stay open in the main window meanwhile.

## 4. Open images from one or two folders

Projects start from image folders:

- **File > Open RGB/stack Folder** -- one folder of RGB images or multi-band stacks;
  you are asked how many images make one root (**File > Change Batch Size** changes it
  later).
- **File > Open Image files (Select Files…)** -- hand-picked files.
- **Drop files or a folder on the tab** -- for files you are asked whether to open only those
  or all the images of their folder; a folder opens with all its images. When the tab has
  images already, you are asked whether to add them to the root on screen, to put them
  inside a viewer as layers (below), or to open them in place of the others.
- **File > Open multispectral/multiple Folders** -- two cameras flown together. Try it
  on the example: choose `flight/multispectral` as the first folder and
  `flight/thermal` as the second. Frames are grouped into roots by their capture name
  (`IMG_0001_1.tif` ... `IMG_0001_4.tif` are root `IMG_0001`), and **Set Matching
  Roots** asks which thermal capture matches which multispectral one -- pick `IMG_0001`
  and `IMG_0101`, since each camera numbers its own frames. Each root then shows the
  four bands and the thermal frame of one capture. **Set Root Offset** changes the
  pairing later.

### Lay other images over a viewer

A viewer can show other images over its own, each in its place: another date, a finer flight,
a height model, a photo. Drop the file on the viewer and choose *Put inside*, or use the
layers button on the viewer's zoom bar, beside ⌖. In the example project, drop
`mosaics/mosaic_RGBN_2024-05-12.tif` on the viewer of `mosaic_RGBN_2024-02-10.tif`.

The list at the top left of the viewer has a line for each layer, the top one first, and the
image itself last. Press a name to see that layer alone, or the last line to see the image
alone. To see several at once, tick their boxes or press their names with **Ctrl**; the
percentage sets the opacity. The project keeps the list and the ticks.

Only the layers on screen are read and drawn, so many dates can wait in the list without making
the viewer slower. When you add several files, the first one is shown.

- **Order.** Right-click a line: *To the top*, *Up*, *Down*, *To the bottom*. **…** opens the
  *Layers* window (also **View > Image Layers…**), where the lines can be dragged.
- **Stretch and bands.** The stretch bar, the band buttons and **Stretch…** act on the layer
  whose name you pressed, or on the image after you press the last line.
- **Colours from several files.** Choose *RGB composite of the layers…* in the layers menu (or right-click a line), or set
  *Display* to *RGB composite* in the Stretch window: the lists of red, green and blue have the bands of the image and of all its
  layers. With the three bands of a satellite scene, a file each, that is its natural colour picture; with another band as
  red, vegetation or water stands out. The bands of one shot of a MicaSense camera are listed by what they are (*2 Red*,
  *3 NIR*): align them to one another first. **OK** keeps the composite as one more line of the list, with a stretch of its own;
  **Cancel** leaves the layers as they were. A colour lies where its file lies: align the file, and the composite follows.
  Tick *Over the other images too* to have the same one over the other dates. It is a picture only: the CSV has the values
  of the files.
- **Aligning.** A layer lies as well as the two georeferences agree, and the example's dates are
  a few metres apart. Right-click the layer > *Align to this image…*: CanoPie looks for the same
  spots in both pictures; press **Apply** to lay the layer by them. When the pictures are too
  different, use *Place by hand…*: drag something in the layer onto the same thing in the image,
  then, if it is off elsewhere, drag something far from that point. *Forget its alignment* takes
  it back. Aligning the viewers (⌖) works too, and the layers follow it.
- **Aligning all the layers of a viewer.** ⌖ > *Align the layers of this viewer…*, choose the
  spots and press **Match**. It is the window that aligns viewers, and its *Images* list switches
  between the two. The layers need not be on screen. Those whose spots agree are ticked, and
  **Apply** lays the ticked ones; check the others with *Show matches…* or place them by hand.
- **Images without a georeference** (JPEG, PNG, plain stacks) cover the whole image when they
  have the same shape. Any other is laid in the middle, to be aligned from there.
- ⚠ on a line means that the layer is not drawn; hold the mouse over it to read why.

**Values from the layers.** Polygons are drawn on the image at the bottom and measured on all the
layers in its list, shown or not, each on its own pixels:

| Where | How the layers appear |
|---|---|
| CSV export, *Polygon Stats* | Rows of their own. The column `Layer` has the name of the layer's file and is empty for the image itself; `Layer Placement` says how the layer was put in its place. |
| Shapefile | Fields `L1_...` for the layer on top, `L2_...` for the next. |
| CSV of the ML Manager | Columns `L1_...`, `L2_...` in the same row. |
| **Inspect** | A line for each layer on screen. |

To export the image alone, untick *Also the values of the added layers* under *Image Options* in
the export window. A layer that was only laid in the middle is not measured before it is aligned,
and where a polygon lies outside a layer there is no row for it.

**Projections.** The files may have different ones. The image at the bottom is the reference, and
no file is changed. The *Layers* window shows the projection of each layer once it was on screen.

### Remove an image

✕ beside the name of an image, or right-click > *Remove this image from CanoPie…*, takes it out of
the project. You are asked first, and, if polygons are drawn on it, whether to keep them. The file
stays on the disk, and **Ctrl+Z** brings the image back.

## 5. Draw and manage polygons

Back in the example project (File > Load Project). The **Drawing Mode** menu sets the
shape; in every mode, **Shift + click** starts drawing (a plain drag pans the image),
and you are asked for the shape's name (its *group*) when it is done.

| Mode | How |
|---|---|
| **Polygon** | Shift + click the first vertex, click the others, double-click or right-click to close. |
| **Rectangle** / **Circle** | Shift + click one corner (or the centre), click again to finish. |
| **Point** | Shift + click a pixel: a single-pixel sample, snapped to the pixel centre. |
| **Random Points** | Shift + click: asks how many points to scatter over the image. |
| **Smart Canopy** | A brush that outlines a crown for you -- below. |

**Smart Canopy brush.** Choose **Drawing Mode: Smart Canopy** and Shift + drag a short
stroke over a crown (`tree_1` on the first date): the outline snaps to the crown's own
edge -- the colour and shadow break between it and its neighbours -- and is shown as
you paint. Drag again to add more of the crown, **Ctrl + drag** to erase what should
not be in it. **[** / **]** shrink or grow the brush; **-** / **+** (or Alt + scroll)
set how far the outline may spread past the paint; **Backspace** undoes the last
stroke, **Esc** starts over. Press **Enter** (or right-click) to keep the crown and
name it. Crowns already outlined are never taken into a new one, so you can go from
tree to tree across a closed canopy.

**Outline crowns with Claude.** For a whole area of real forest (the example project is
synthetic), open **Modules > Outline crowns with Claude...**: Claude marks the trees and
Smart Canopy finds their edges. It needs your Claude login (through Claude Code; it counts
against your plan) or an Anthropic API key. Choose the area -- what is on screen, the
inside of a polygon such as a plot, or the whole image -- and say how wide most crowns
are. The line at the bottom gives the number of pictures, the time and the price, and
**Show what Claude gets...** makes the first picture without sending it. **Outline crowns**
asks before the pictures go to Anthropic's servers. The new crowns are named `claude_001`,
`claude_002` and so on, and **Undo** removes them all. Start with a small area and check
the result: a big crown can be split in two, and two similar neighbours can be taken for
one. When outlines run over into the next tree or small trees are missing, set *Refine
pass* to *Yes*: Claude then looks at every crown again from close by, draws its border
again, and searches for the trees it missed. A run costs about 5 to 7 times as much then.
*Only that, for the crowns made here before* does it later, for crowns you already have:
they keep their names, and those you have corrected stay as they are. To measure it in
your own forest, outline some crowns yourself, untick *Leave out trees that are outlined
already*, and read in the window's log how many of them Claude found.

With **Sync On**, a shape drawn in one viewer is placed at the same position on every
image of the root. **Edit > Undo** / **Redo** (Ctrl+Z) step back through polygon
changes. Right-click a polygon to copy it to the other viewers, *Edit vertices*
(drag a handle; **[** / **]** set how much of the outline follows it), *Edit size*, edit
its properties, or delete it. *Edit size* makes it larger or smaller and keeps its shape:
drag a corner of the box, or press **+** / **-**; **Enter** keeps the new size, **Esc**
takes it back. (**+** / **-** also work on a selected polygon without it.) With several
polygons selected (Ctrl + click, or Ctrl + drag a box), both act on all of them, and
**Delete all selected** at the end of the menu, or the **Delete** key, removes them from
that image. **Copy Polys Next / Previous** and **Copy Polys → All Roots**
copy the current root's polygons to the next, the previous or every root; **Clean root
Polys** removes them.

**Random Shapes...** scatters sampling shapes (points, circles or rectangles of a size
in pixels or metres) over the current image, the root or the whole project, with a
minimum distance between shapes and from the image edge -- optionally only over valid
(non-NoData) pixels and spread evenly across separate patches. It is a quick way to make
unbiased samples for statistics or training data.

The **Polygon Manager** lists every group: click one to find it, right-click to zoom,
edit, copy or move it, show statistics, import or export shapefiles (`.shp`), or export
the selected groups' pixels, thumbnails and segmentation masks for machine learning
(section 8). The lists of polygons in the ML Manager, *Find canopy* and *Annotate crowns
with Claude* work the same way: click a polygon to go to it, Ctrl or Shift + click (or
Ctrl+A) for several, double-click to zoom onto it, right-click for the same menu. What a
window does, it does for the rows selected. The rows selected are the polygons selected
on the image, whichever of the two you use (only Ctrl+A stays in the list).

## 6. The image editor

**Edit Image** opens the editor on a viewer's image. Every edit is saved in a small
`.ax` file next to the image and replayed by the viewer, the CSV and the
machine-learning exports alike -- the image file is never rewritten, so the original
radiometry is always there. The *Current Scope* sets where an edit goes (*Single image*,
*all images at this root*, or *all roots*); **Apply All Changes** applies it, **Reset
Image / Root / All** removes it.

Each edit has a **Use** box: untick it to switch the edit off without losing it.

- **Geometry**: crop (draw a box), rotate (↶ / ↷), resize (*Scale %* or an exact
  *Size (px)*).
- **NoData**: values or expressions to ignore, e.g. `0, b1<123`; **Pick** takes one
  from the image.
- **Polygons** (mask): pick polygon groups from the *Select...* menu; the pixels inside
  them are left out, like NoData, of the display stretch, the CSV and the ML exports --
  e.g. a cloud, a gap or a tower in the scene.
- **Histogram matching** (*Hist Norm*): *Mean/Std* or *CDF* match an image's
  distribution to a reference image -- open the editor on the reference (e.g. the
  2024-02-10 mosaic), choose the mode, press **Calc**, and apply it to the root: the
  later dates are brought to the reference's brightness, which removes the light
  differences between flights before comparing them. **Show Histogram** compares the
  two distributions.
- **Band math** (*Band Expr*): any expression of the bands `b1 ... bN` (`b1` = red,
  `b2` = green, `b3` = blue, `b4` = NIR here). `(b4-b1)/(b4+b1)` shows NDVI;
  **boolean** expressions such as `(b4-b1)/(b4+b1) > 0.6` or `(b1>150) & (b2<200)` show
  a mask. **+ Append Band** keeps the result as an extra band that every export sees.
- **Classify** (with *Use scikit-learn*) shows a trained model's classes (section 8);
  **+ Append Band** keeps the class map as a band too.
- The JSON panel shows the `.ax` itself (**Refresh** reloads it); **Apply from JSON**
  applies an edited one -- a quick way to copy the same edits to another project.

## 7. Extract statistics to CSV

**File > Extract polygons CSV from Current Project** (or *from All Projects*). The
options dialog chooses:

- the statistics: mean, median, standard deviation, quantiles, and the same over the
  whole image (*Scene Mean / Median / Std*);
- *Channel-math indices*: formulas computed per polygon, e.g. `NDVI = (b4-b1)/(b4+b1)`;
- *Shrink / Swell polygons* (a buffer, by a factor) and *Export modified polygons JSON*;
- *Include EXIF metadata* (needs ExifTool), *NoData masking*, a trained
  *scikit-learn pkl model* (adds class counts per polygon), a custom path, and *Also
  export as Shapefile*;

then how to run it (one file after another, in threads, or in the background while you
keep working). The CSV has one row per polygon, image and band (or index), with the
group (*Object ID*), file, root, centroid, pixel count and statistics. On the example,
with the NDVI formula, `tree_3`'s NDVI mean is **0.83** on the first two dates and
**0.42** on the last one, when it has lost its leaves -- once the crown is on every
date (section 10, where you place it by hand on the last one). **File > Extract all
images EXIF** exports the metadata of every image.

## 8. Machine learning

Open the **MachineLearning Manager** and tick the groups `leaf`, `bare` and
`understory` -- each group is a class. **Train Model(s)** then asks:

1. the training bands, in order, plus optional index expressions and a neighbourhood
   window (1×1, 3×3, 5×5 pixels);
2. how many pixels to sample per polygon;
3. which models to train: RandomForest, ExtraTrees, GradientBoosting,
   LogisticRegression, SVM, GaussianNB (XGBoost / LightGBM when installed);
4. the number of trees, an optional hyperparameter search, and data augmentation.

Each model is saved in `canopie_example/Machine_learning_models/` with a report:
classes, features, holdout accuracy, confusion matrix and feature importances. On the
example, a RandomForest on the default bands (R, G, B) reaches about **0.86** accuracy
(`bare` is never confused); add band 4 (NIR) and an NDVI expression in step 1 and train
again to see what the near-infrared adds. The model then classifies pixels in the image
editor (**Classify**) and per polygon in the CSV export.

The manager also writes training data for other tools: **Export CSV Data** (the pixel
values inside each polygon), **Generate Thumbnails** (an image around every polygon) and
**Generate Segmentation Masks** (image + mask pairs).

## 9. Phenocam series: filter similar images

Go to the `Phenocam` root. Long phenocam series hold frames taken in fog, rain or with
the sun in the lens. **File > Filter Similar Images...** scores every frame against one
to three reference frames you pick (*Threshold* sets how similar they must be), shows the
distribution of scores, and **Apply Filter (Keep Selected)** keeps the frames above the
threshold. Draw a crown on a frame with **Sync On** and export the CSV: the indices
(e.g. green chromatic coordinate, `b2/(b1+b2+b3)`) follow the canopy through the series.

## 10. Follow a crown through time

The five crowns were drawn on the first date only. To put them on the other two dates:

1. In the **Polygon Manager**, select `tree_1` ... `tree_5`, right-click and choose
   **Find canopy in other images…**.
2. Keep *Search in: Viewers of this root* (the two other dates are listed and ticked)
   and press **Find**.

Each crown is registered on each date and saved there under the same name. The example's
later dates are off their georeference by **3.1 m east, 1.7 m south** (2024-05-12) and
**2.4 m west, 2.2 m north** (2024-08-20), as flights are. Between two orthomosaics the
search starts from the image's own shift, measured around each crown, and looks only
within 5 m of it; the table's *Offset (m)* is how far the crown lies from that start.

- **2024-05-12**: the shift is measured (3.5 m) and the five crowns are found within
  0.2 m of it, scores about 0.97.
- **2024-08-20**: the shift is not measured -- the two methods that measure it disagree
  on this date -- so each crown starts from where the other crowns were found. `tree_1`
  and `tree_2` are found there, scores about 0.97; `tree_4` and `tree_5` are found in
  place, about 5 m from that start, with lower scores (0.3-0.5).
- `tree_3` has lost its leaves on 2024-08-20 and is not found: its best match scores
  under 0.1, about 9 m off. It is listed as *low score* (orange) and not saved. Press
  **Canopy browser**, pick `tree_3` under *Crown*, drag its outline on the 2024-08-20
  tile onto the bare crown and press **Save** on that tile.

Untick *Between orthomosaics* (under *Registration*, below) and press **Find** again to
see the georeference errors themselves in *Offset (m)*: about 3.5 m on 2024-05-12 and
3.3 m on 2024-08-20.

The dialog opens with *Crowns* and *Search in* shown and its settings folded: click
*Surface model (DSM)*, *Registration* or *When found* to unfold a section (it stays as
you leave it). The finder dialog also sets:

- **Search in**: *Viewers of this root*, *All roots of this project*, or *Other folders /
  projects* -- **Add folders…** (one or several; each folder is one flight or date) or
  **Add subfolders of…** a parent folder that holds one folder per flight.
- **Method** (under *Registration*, like the next two): *StackReg rigid (fast)*, the
  default; *Exhaustive (rotation + shift search)*, slower; or *Geo only (no
  registration)*, which just places the crown by its coordinates. *Rotation step* and *Min score (NCC)* tune the search; results below the
  score are kept but flagged (*low score*) and not saved until you save them.
- **Between orthomosaics: search only within** 5 m *of the image's own shift* (on by
  default): the shift described above, measured over a wide window by two methods that
  must agree. Where it is measured, a match with a low score, or more than 3 m from where
  the shift puts the crown, is not kept: the outline is placed by the shift alone (*geo
  only*). Raw frames are not affected.
- **Nearest raw frames**: for folders of raw frames, how many frames nearest the crown
  (by their GPS) are searched; **Parallel searches** runs several images at once.

- **Use outline crowns to correct canopy registration** (above *Find*, off by default):
  after the search, Claude draws each crown again as it is on each date -- with fewer
  leaves, broken, or moved back onto its own tree -- and says whether it is alive,
  leafless, dead or gone, with its leaf cover in %. A gone tree is not saved. It needs an API key or your
  Claude login (*Modules > Claude connection*), sends close-ups to Claude, and asks with the
  price first. *Sonnet* is the model to use; raw frames are left as registered. The
  statuses are listed in `crown_redraw.csv` in the project folder; look at the dates with
  something in its *check* column, where an answer does not agree with the earlier ones.

It works across very different images, with no photogrammetry and no elevation model:

- **orthomosaic → orthomosaic** of other dates, coordinate systems and pixel sizes (by
  their GeoTIFF georeference);
- **orthomosaic → raw drone frames**, located from their EXIF GPS, altitude, camera
  and heading -- RGB, multispectral or thermal, each at its own resolution and
  rotation. Cameras that record GPS only (FLIR Duo Pro R, MicaSense) are calibrated
  from the overlap of consecutive frames of their flight line;
- **raw frame → orthomosaic**, or → another flight's frames;
- **phenocam frames**, matched in image coordinates.

The crowns searched are the rows selected in the *Polygons* list of the window. Clicking
one shows it at once in the viewers: each viewer holding the crown goes to it, at the zoom
it has, and has it selected (the root on screen is kept when the crown is there); a
double-click zooms onto it. The other way round, clicking a polygon in a viewer takes the
list to its row.

The **Canopy browser** pages through each crown on every date, each tile drawn with the
bands and the stretch its image has in the viewers (change them in the main window and
the tiles follow when you come back to the browser). An outline is edited there with the
tools of a viewer: drag it to move it, **−** / **+** (buttons or keys) shrink and grow
it, **✎** draws it again (click or drag, double-click to end, Esc to keep the old one),
*Edit vertices* shows its handles, **Ctrl+Z** takes a change back; a right-click lists
them. The viewers follow each change. You can also rotate a tile (only the view turns),
or **Reject** a date. **Export crowns** writes, per crown, the crop of every date over the same ground
and orientation as the first one, each at its own image's original resolution (GeoTIFF
or JPEG), a metadata CSV, and the crown on every crop as CanoPie polygon files -- the
crown's folder (by default in `canopie_example/canopy_exports/`) is itself a CanoPie
project: **File > Load Project** on it shows every date side by side with the crown
drawn. Crowns found but not wanted can be left unsaved: **Save all** saves every
outline not rejected, and **Save, replacing the existing one** overwrites a crown that
was already there (a zip backup is written first). After **Save all**, a window lists the
crowns of the search that are still not saved on every image they fall in, with the reason
per image (not saved, rejected, not found, not searched); **Missing crowns…** shows the same
for every crown of the project at any time, and **Select these crowns** selects them for the
next search. While the window is open, the crowns already found are marked: a green dot in
the *Polygons* list and a green outline in the viewers for a crown saved on every image it
falls in, amber for one saved on some of them (untick **Mark the crowns already found** to
keep the usual colours).

**Annotate crowns with Claude** (*Modules* menu) describes the crowns on every date once they
are outlined there: the leaf cover in %, and whether the tree is alive, leafless, dead or gone.
Select the crowns in the list, as in the Polygon Manager; the window gives the number of
crown-dates and the price, and asks before the close-ups go to Anthropic's servers. Claude
follows each tree through its dates from the outline you drew first (*Images and dates*
changes that, and which images are used). The date a tree died is read from its whole
series, and dates that do not agree with the others are marked to check. The values are kept
with each polygon, as in the Annotator, so they go into the CSV and the shapefiles. Only what
is missing is asked for, unless you tick *Ask again*.
*More fields* has flowers, fruit, lianas and others, and takes your own. It needs an API key or
your Claude login (*Modules > Claude connection*).

## 11. Export images and other tools

- **File > Export Project Images** writes every image of the project with its `.ax`
  edits applied (crop, rotation, resize, appended bands), as TIFF, JPEG or PNG, keeping
  or forcing the band order and optionally copying the EXIF metadata -- the way to hand
  edited images to another program.
- **File > Save All Thumbnails** (Ctrl+T) saves a thumbnail of every polygon of the
  project.
- **Export Manager** lists the exports running in the background (CSV, images), with
  their progress, while you keep working.
- **File > CSV Viewer…** opens an exported CSV in a table, without leaving CanoPie.
- **File > Load Multiple Projects** opens several projects in tabs (CSV and EXIF exports
  can then run on *All Projects*); **Copy Polygons to Next Tab** copies polygons
  between them.
- **File > Change Folders Path** fixes a project whose image folders have moved (another
  drive or computer).
- **Open Log File** shows CanoPie's log, useful when reporting a problem.

## 12. Run the tests

```sh
pip install -r requirements-dev.txt
python -m pytest canopie/qc -q -p no:cacheprovider
```

A report by feature is written to `canopie/qc/last_run_report.txt`.
