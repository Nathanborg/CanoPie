<img width="456" height="135" alt="logo" src="https://github.com/user-attachments/assets/8cf3f529-817b-45cb-b9ce-0315d12cea37" />

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23772111.svg)](https://doi.org/10.5281/zenodo.23772111)
[![Latest release](https://img.shields.io/github/v/release/Nathanborg/CanoPie)](https://github.com/Nathanborg/CanoPie/releases/latest)

**DOI:** [10.5281/zenodo.23772111](https://doi.org/10.5281/zenodo.23772111) ·
**Zenodo:** [record](https://zenodo.org/records/24983768) ·
**Download:** [latest release](https://github.com/Nathanborg/CanoPie/releases/latest) ·
**Docs:** [tutorial](docs/tutorial.md), [white paper](docs/whitepaper.md)

CanoPie was developed by Nathan B. Gonçalves during a PhD at Michigan State University,
with Scott C. Stark, and continues to be developed at the Smithsonian Tropical Research Institute (STRI), where
Nathan B. Gonçalves is now a postdoctoral researcher.

## Project Description
CanoPie is an image analysis tool for RGB, multispectral, and multitemporal data, designed for forest and agricultural canopy studies. With an intuitive PyQt5-based GUI, it enables researchers to process UAV and phenocam imagery (multispectral, thermal, and RGB), draw and manage polygons for data extraction, compute image statistics, and retrieve metadata directly via ExifTool,  all without relying on heavy photogrammetry pipelines.
Canopie's core functionality relies on libraries such as OpenCV, tiffile, and PyQt5.

Unlike orthomosaics, which can distort radiometry and demand large storage and computing resources, CanoPie provides fast, direct access to raw image data while preserving metadata and maintaining spectral integrity.
<img width="800" height="800" alt="Canopie_fig1" src="https://github.com/user-attachments/assets/02aac60c-c71c-42b0-8d3c-acd9f4233f0d" />

## Why CanoPie?
Orthomosaics are useful for mapping when you need , but they come at a cost:
-   *Require resampling and interpolation, which alters pixel values.
-   *Blend across overlaps in the stiching process, often smoothing or distorting radiometry.
-   *Add artifacts, shadows, or inconsistencies due to geometry and illumination differences.
-   *Can be computationally intensive and storage-heavy.
-   *For many ecological and forestry applications — such as monitoring specific trees, crown patches, or hundreds of individuals over time — orthomosaics are not necessary. -   *CanoPie provides a faster, lighter, and more spectrally faithful alternative.

## Getting Started

**New to CanoPie?** The [tutorial](docs/tutorial.md) walks through every feature on a small example project
you generate in one command (`python examples/make_example_project.py`).

### Download (Windows, no Python needed)
Download `CanoPie-<version>-windows.zip` from the [latest release](https://github.com/Nathanborg/CanoPie/releases/latest),
unzip it anywhere and run `CanoPie.exe`. The optional accelerators (numba) and the XGBoost / LightGBM
classifiers are left out of this build; install from source (below) if you need them.

### Prerequisites
Before you begin, ensure you have the following installed:
*   Python 3.10
*   The required libraries listed in `requirements.txt`
*   ExifTool by Phil Harvey if you need exif data information from imagery
### Platform support
CanoPie has been developed and tested on **Windows 10/11**.  
The test suite also runs on Linux (Ubuntu) in continuous integration; macOS should work but is not tested.  

### Installation and Usage (Conda)

1. **Install Miniconda/Conda (if not already installed)**  
   Download and install Miniconda for your operating system from:  
   [https://docs.conda.io/en/latest/miniconda.html](https://docs.conda.io/en/latest/miniconda.html)  

2. **Create and activate environment**
```sh
conda create --name canopie-env python=3.10 -y
conda activate canopie-env
```
3. **Clone the repository** (if you haven't already) or download the raw file (on the top) and extract from zipfile
anywhere in your computer:
```sh
git clone https://github.com/Nathanborg/CanoPie.git
```
4. **Navigate to the project directory (Folder where CanoPie was stored and extracted where main.py is stored)**
```sh
cd CanoPie
```
5. **Install dependencies**
```sh
pip install -r requirements.txt
```
6. **Run CanoPie**
```sh
python main.py
```
Or install it as a package, which adds a `canopie` command:
```sh
pip install .
canopie
```

### One image at a time, on the whole screen
**F11**, or ❐ beside the name of an image, moves the project into a window of its own, maximized, with a tab for each image
of the root. Change the root as before, and the image with a click on its tab or **W** / **S**; with **Fix** on, all tabs
show the same place. Press F11 again or close the window to have the images side by side.

### Several images over each other (layers)
Drop an image on a viewer and choose *Put inside*, or use the layers button beside ⌖: GeoTIFFs, TIFF stacks, JPEG,
PNG and raw drone frames are laid over the viewer's image, each in its place. Press a name in the list on the viewer to
see that layer alone; only the layers on screen are read and drawn. A layer can be made transparent and moved up or down,
and has a stretch and bands of its own. GeoTIFFs may have different projections (the coordinates are converted, the files
are not changed). A layer without a georeference, or with one that is off, can be dragged into place or aligned to the
image under it, alone or with all the layers of the viewer (⌖).

Satellite images often come with a file for each band. Lay them over a viewer and choose *RGB composite of the layers…* in
the layers menu, or *RGB composite* in the Stretch window: red, green and blue can be a band of any of the files, or of the image
itself. The composite is one more layer, kept with the project.

Polygons are drawn once, on the image at the bottom, and measured on the layers as well, on each file's own pixels. In
the CSV the column `Layer` says which image a row comes from; the shapefile and the ML Manager's CSV have the layers in
columns `L1_...`, `L2_...`. See the [tutorial](docs/tutorial.md#lay-other-images-over-a-viewer).

### Following a crown across images (Find canopy in other images)
Right-click a polygon (in a viewer or in the Polygon Manager; several polygons can be selected) and choose
**Find canopy in other images…**. CanoPie locates the same crown in:
- orthomosaics of other dates, coordinate systems and resolutions (GeoTIFF georeference); between two
  orthomosaics the crown can be searched within 5 m of the image's own shift, measured around it (or given by
  the crowns around it where it cannot be measured);
- raw UAV frames, from their EXIF GPS and a camera model -- GPS-only cameras such as the FLIR Duo Pro R and
  MicaSense are calibrated from the overlap of consecutive frames of their flight line -- and back from a raw
  frame to an orthomosaic or to another flight's frames;
- phenocam images, matched in image coordinates.

Images can come from the current root, every root of the project, or other folders / projects (one or several,
each folder treated as one flight). The crown is registered with StackReg (rigid body) or an exhaustive
rotation and shift search, saved as the same polygon group on each image, and can be reviewed (moved, reshaped,
rejected) in the canopy browser. **Export crowns** writes, per crown, the source crop and every image's crop
over the same ground and orientation, each at its own image's original resolution (GeoTIFF or JPEG), a metadata
CSV, and the crown on every crop as CanoPie polygon files: each crown's folder (by default in `canopy_exports`
inside the project) opens in CanoPie with **File > Load Project**.

**Surface model (DSM).** Optionally, give a digital surface model (a GeoTIFF of canopy surface elevations) and
an orthomosaic in the dialog's *Surface model (DSM)* section. Each raw frame then becomes a pinhole camera at its
GPS position (focal length from EXIF, or the median of its flight for a camera with no usable sensor size;
attitude from the DJI gimbal tags, the Phase One IMU tags `Camera:Yaw/Pitch/Roll`, or the FLIR Duo Pro R's
`Camera:Pitch`, -90 at nadir, and `Camera:Yaw`), and crowns are projected onto the DSM instead of a flat
footprint: a tall crown away from the frame centre, or a frame from a tilted camera, is searched for where it
really appears. *GPS altitude
offset* brings the GPS altitude to the model's vertical datum; without a usable altitude, the height above
take-off over the model's lowest ground nearby is used. With a bare-ground model (a LiDAR DTM) instead of a
surface model, set *Canopy over the model* to the canopy height so the rays stop at the crowns. A remote
elevation service works as the model (e.g. an ArcGIS ImageServer with LERC tiles added as a `.cogref`).
**Overlay frame** (or the result's right-click menu) orthorectifies a raw frame on the DSM into the
orthomosaic's grid and lays it over the orthomosaic's viewer with an opacity slider, leaving ground hidden from
the camera transparent; with no result yet it lays over the source frame itself, and an orthomosaic not open
in the project gets a GeoTIFF in `canopy_exports/overlays`. No GDAL is needed: the model is read with
CanoPie's own TIFF reader and coordinates are converted with pyproj.

**Aligning frames of another date.** One crown is often too little to match a raw frame against an
orthomosaic of another year. With *Align each frame on the orthomosaic first* (on by default), each whole raw
frame, orthorectified on the DSM, is registered on the orthomosaic (StackReg and the exhaustive search, colours
matched first). When both agree within 5 m, the shift found (the frame's GPS error) corrects its camera
position; a shift at the edge of the ±25 m window is searched again with twice the margin. The crown is
then placed two ways, and both are kept on the result: its **DSM projection** -- drawn on the orthomosaic,
lifted to its own height on the DSM (the median height inside the outline, so it keeps its drawn shape) and
projected through the frame's camera -- and its **registration**, the crown image itself matched in the frame
around that projection. The registered crown is the outline; right-click → *Use the DSM projection* switches
(and back). When the registration is not confident the DSM projection is kept, and crowns of one frame whose
registrations agree within 3 m anchor the others. With a DSM camera the search is narrower: ±3° when the
frame's heading is measured (IMU / gimbal), ±8 % in scale, ±12 m once the frame is aligned. On a Phase One P5
flight over Barro Colorado (Feb 2026, on the Feb 2025 orthophoto and the Nov 2024 DSM) the EXIF positions were
~15 m ahead of the images (a geotag 0.7-1.1 s late): whole-frame alignment, confirmed within 0.7 m on a second
mosaic, is what puts the crown on the right tree. Projected one vertex at a time (before 2026-11-26), outlines
drawn along a crown's edge deformed by up to 3 m off nadir; as one surface they keep their shape (0.1 m).

**Retrieving raw frames for a crown.** Raw frames too large to mosaic (a Phase One P5 flight: 2,806 frames of
~55 MB) stay raw: draw the crown on an orthomosaic and search a folder of raw frames (*Other folders / projects*;
a Google Drive shortcut works). The *k* nearest frames to the crown by GPS are searched (*Nearest raw frames*,
10 by default: with a GPS ~15 m ahead of its frames, the frame truly above a crown was often the 6th-10th
nearest), each aligned on the orthomosaic first -- or, when it will not align there, on the DSM section's
orthomosaic, moved by the offset between the two mosaics. With *keep the best* the best one is kept and
saved: a frame aligned on the mosaic first, then the share of the crown inside the frame, then a placed crown
(registered, or the DSM projection of an aligned frame) over a low score, then the most vertical view of the
crown (from the camera, tilt and roll included: a banked frame sees a crown near its centre obliquely), then
the score; the others are listed as alternatives. On an aligned frame a registration that moves the crown more
than 5 m from its projection is taken to be on another crown and the projection is kept. Reading the GPS of a
large flight takes a few minutes once (it is cached).

**Overlay preview.** With several results selected, **Overlay frame** lays each raw frame over the
orthomosaic as its own layer, with its polygons projected through the DSM (dashed) and the outlines Find canopy
placed (solid); **Add frames…** adds more.

**Stitching a big crown.** A crown wider than the strip two frames share can be cut by the edge of every
frame. *Stitch a big crown no single frame holds whole* (on by default, or right-click a result → *Stitch this
crown from its frames*) builds it from the frames it was found in: each placed by its matched crown,
orthorectified on the DSM over the crown only, moved by one StackReg translation against the frames already
laid, its colours matched to them, the best match on top. The result is a GeoTIFF on the orthomosaic's grid at
the frames' own pixel (~6 mm on a Phase One frame), 1 cm or 2 cm. On Barro Colorado, keeping one frame in four
along track, stitching made 87 % of the crowns whole (69 % in a single frame).

**Raw frames while annotating.** In the Annotator, *Raw frames ▾ → Set up…* takes the frames' folder and the
DSM; then every crown you open has its nearest frames (up to 5) found, stitched and laid over its orthomosaic,
with a loading bar, an opacity slider and a tick per layer. *Canopy browser* opens the matches to check or move
them (the overlay follows); *Prepare the next crowns* readies the following crowns in the background and
*Pre-process all crowns* does them all. Only the placements are kept on disk (`raw_frames_placements.json`, a
few KB a crown); overlays live in memory, and *Export this crown's GeoTIFFs* writes them when asked.
*Annotate crowns with Claude* can then take the flight as one more date of the series: each crown stitched from
its frames is described like the orthomosaic dates, and its answers are stored on the crown's orthomosaic polygon
as `<field>@<flight date>`.

*Don't know where a raw frame lies on the orthomosaic?* Draw the crown on the raw frame (where you can see it)
and search the orthomosaic from there: Find canopy works from a raw frame to a GeoTIFF as well. On Barro
Colorado, Phase One P5 frames (10 Feb 2026) over the January 2025 whole-island orthophoto, with the 5 cm LiDAR
DEM, a GPS altitude offset of -15 m and 30 m of canopy, put two palms within 1-4 m of where they were found
(the flat EXIF model: 10-17 m).

### Running the tests
```sh
pip install -r requirements-dev.txt
python -m pytest canopie/qc -q -p no:cacheprovider
```
A feature-level report is written to `canopie/qc/last_run_report.txt`. See [CONTRIBUTING.md](CONTRIBUTING.md).

### Contributing and support
Bug reports, questions and pull requests are welcome through the
[issue tracker](https://github.com/Nathanborg/CanoPie/issues); see [CONTRIBUTING.md](CONTRIBUTING.md).

### License
CanoPie is released under the [MIT License](LICENSE).

### How to cite
If you use CanoPie in your research, please cite it:

Gonçalves, N. B., & Stark, S. C. (2026). *CanoPie: A Graphical User Interface for Multitemporal Canopy Imagery
Data Analysis* (Version 1.3.1) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.23772111

This DOI always resolves to the latest version; each release also has its own DOI on
[Zenodo](https://doi.org/10.5281/zenodo.23772111) (1.3.1: `10.5281/zenodo.24983768`; 1.3.0: `10.5281/zenodo.24628137`; 1.2.0: `10.5281/zenodo.24181400`; 1.1.0: `10.5281/zenodo.23772112`). GitHub's
"Cite this repository" button (from `CITATION.cff`) gives the same reference in APA and BibTeX.

### Acknowledgements
The DSM projection and raw-frame overlay in *Find canopy in other images* follow the approach of
[Overlay_drone_image](https://github.com/pauzca/Overlay_drone_image) by Paula Uzcátegui León and Nathan B.
Gonçalves (MIT License; https://doi.org/10.5281/zenodo.22943816), whose projection code was adapted from
[closeup-ortho](https://github.com/traitlab/closeup-ortho) by Étienne Laliberté. CanoPie reimplements the
geometry (per-point ray casting on the DSM, without GDAL) rather than copying that code; if you use this
feature, please also cite Overlay_drone_image:

Uzcátegui León, P., & Gonçalves, N. B. (2026). *Overlay_drone_image* (Version 1.0.0) [Computer software].
Zenodo. https://doi.org/10.5281/zenodo.22943816

### Funding
This research was supported by Simons Foundation award 429440 (postdoctoral position of N.B. Gonçalves at
the Smithsonian Tropical Research Institute). At Michigan State University, N.B. Gonçalves and S.C. Stark were
supported by NSF DEB awards no. 1950080 and 1754357, and N.B. Gonçalves was also financed by the Michigan
State University Mericle Memorial Fund.

### Project status
CanoPie is an early-stage collaborative project intirelly python-based developed by and for the research community. 
As a project in active development, it welcomes contributions from researchers, developers, 
and users interested in advancing open-source tools for environmental and agricultural monitoring.







