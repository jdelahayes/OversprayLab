# OversprayLab

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.png">
    <img src="docs/logo-light.png" alt="OversprayLab" width="440">
  </picture>
</p>

**Turn any picture into a set of multi-layer airbrush stencils, ready to cut on a Silhouette Cameo.**

OversprayLab is a small web application that runs on your own computer. Give it a photo or a
drawing: it reduces the image to a few paint tones, builds one cuttable stencil per tone, adds the
bridges that hold the stencils together and the marks that line them up, and exports everything as
**SVG files in millimetres**, with a printable spraying sheet.

![OversprayLab main window: a dancer's leap turned into three stencils and an outline stencil](docs/screenshots/main.jpg)

*Example project used in the screenshots: a dancer's leap turned into 3 stencils (light grey,
slate, navy) on white paper 330 × 410 mm, plus an outline stencil for the key details.*

---

## What it does

With an airbrush you build an image from the lightest tone to the darkest, spraying through one
stencil after another. OversprayLab takes care of the tedious part:

| Problem | What OversprayLab does |
|---|---|
| A photo has millions of colours | Reduces it to **1 – 8 paint tones**, sorted in spraying order, and recommends a number. |
| The inside of an "O" falls out of the stencil | Detects these **islands** and holds them with **bridges**, preferably where a darker layer paints over them; or merges them away when the visible change is small. |
| Shapes too thin to cut, parts that flap | Enforces the **material limits** and adds **structural bridges** to badly held parts. |
| Layers must line up | **Registration marks** (corner brackets, crosses, pin holes), layer-number notches, ruler measurements. |
| Fine details vanish in the airbrush blur | **Key-detail lines** and the subject's **silhouette**, on an outline stencil or cut into a colour layer. |

## Installation

Requirements: **Windows, Linux or macOS** with **Python 3.10+** (any recent browser).

Start the launcher of your system: the first launch creates a virtual environment and installs the
dependencies, then the application opens in the browser at **http://127.0.0.1:5000**.

- **Windows**: double-click **`start.bat`**.
- **Linux**: run **`./start.sh`** in a terminal. On Debian/Ubuntu, the venv module may need to be
  installed first: `sudo apt install python3-venv`.
- **macOS**: double-click **`start.command`** (or run `./start.sh` in a terminal). The first time,
  macOS may block it: right-click it, then **Open**. Python 3.10+ comes from
  [python.org](https://www.python.org/downloads/) or Homebrew (the `python3` of the Xcode tools is
  too old).

If port 5000 is already used by another program (on macOS, the AirPlay Receiver), the next free
port from 5002 to 5009 is used instead; the console shows the address. Manually (any OS):

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt      # Linux/macOS: .venv/bin/python
.venv\Scripts\python app.py --open
```

Everything runs locally; your images never leave your computer. The **Object** selection tool
downloads its model once on first use (MobileSAM, ~45 MB, checked by SHA-256). The interface is in
English or French (**Preferences**, sliders icon under the project buttons).

## Quick start

1. **Drop an image** on the image box (`samples/test_visage.png` is a good first test).
2. **Surface to paint**: size (A4, 24 × 30 cm, 6F…) and colour of your support.
3. **Simplification**: number of stencils (3 is a good start).
4. **Cutting**: your Cameo, mat and material (e.g. Mylar), or
   **Hand cutting** when you cut the stencils yourself with a craft knife (no cutting width or mat to check).
5. Check the **Preview** and the stencil cards on the right (the button above them switches their
   thumbnails between small, medium and large), then **Export the project**.

Open the SVG files in Silhouette Studio, cut, and spray layer 1, 2, 3… in order.

---

## Main features

### Layout on the support

Crop the image, then place and size it on the support (fit, fill, or **fit to stencil**: as large
as the cutting mat allows). The **Support**, **Mat**, **Sheet** and **Marks** buttons show the
support, the cutting mat, the material sheet and the registration marks in every view, so you see
at once whether the stencil fits. A warning tells you when the image resolution is too low (or
uselessly high) for its printed size.

On a dark support, a **primer stencil** (Surface to paint section) is sprayed first, usually in
white, under everything the layers paint so that the colours stay bright. It is set back from the
edge of the colours (0.5 mm by default) so that no rim of primer shows past them, leaves the bare
support alone, has its own bridges, and is exported as layer 0.

### Stencils larger than the machine or the material

A stencil larger than what can be cut in one go (the **material sheet** you cut from – A4, 12 × 12″,
12 × 24″… –, the mat, or without a mat the cutting width and the longest cut on a roll, 16 ft on
the Cameo) is cut into **assembled pieces** (*Cutting* section): each layer is cut into
pieces that overlap by 12 mm (0 = edge to edge), to tape together before spraying; the
registration on the support does not change.

- The grid of pieces is the same for every layer (fewest pieces, the material sheet and the mat
  may be turned), but each layer has its own **seams**: they run through the material, away from
  the openings and the registration marks, cross an opening where it is narrowest, and the seams
  of two rows do not meet at the same point.
- **Registration holes** (2 or 3 per seam) are cut in both pieces where they overlap: lay one over
  the other, then tape the seam (the tape also covers the holes).
- Material that no piece holds any more once cut (held only across a seam) is outlined in red on
  the layer, with a warning: hold it with a manual bridge, or tick **One more piece** (one more row
  or column where the pieces are most cramped, which gives the seams more room).
- The layer views show the edges of the pieces and their names (A1, A2…: row letter, column
  number). With the **Sheet** button, each piece shows the material sheet it is cut from, in its
  colour (piece solid, sheet dashed): turned so that the piece fits, laid against the corner of the
  piece on the outside of the stencil, so that what is left of the sheet is one L-shaped offcut.
  **Piece in its sheet** (a 3 x 3 grid of icons, plus the outer one by default) moves the piece in its
  sheet instead: a corner, the middle of a side or the centre (with whole sheets, it also sets the side
  the sheet overhangs).
  Since each piece is turned as it fits, the orientation of the mat and of the material sheet is not
  offered while the stencil is in pieces, and the mat is not drawn under the stencil sheet.
  The export holds one SVG per piece, as large as that material sheet with the piece in the same
  place (at the origin without a sheet format), one PDF per piece, and `silhouette.svg`
  one layer per piece; the spraying sheet adds an assembly page with the pieces of each layer and
  the number of material sheets needed.

**Piece by piece** is the other way, for very large formats or rigid material: each layer is
sprayed in several passes, one piece after the other. Every opening belongs to one piece; past its
seams a piece stays solid for 25 mm (**solid margin**), which masks the neighbouring part while
spraying. The seams keep away from the openings (an opening a seam cuts is painted in two passes,
and reported). Each piece has two registration crosses of its own, at the same places for every
layer and measured from the support's top-left corner (a table in **Ruler positioning** and on the
spraying sheet), preferably where no layer paints so that the pencil marks stay visible. They replace
the registration marks of the sheet: no corner marks, layer notches or sheet dimensions are made
in this mode. A piece that paints nothing in a
layer is not cut. With a material sheet format, **Whole sheet under the seams** leaves the solid
margin uncut: each piece stays its whole material sheet, in which only its own openings, marks and
crosses are cut (the margin is then the least solid material past the seams).

In both modes the seams can be **moved by hand**: on a layer view, the **Seams** tool (J) lets you
drag a seam, which then goes through the point where you drop it (within the room it has, so that
no piece gets too large; a point beyond is moved to the edge of that room). The points follow the
crop and the layout, like the manual bridges; Delete removes the selected one, **Automatic seams**
those of the layer.

While composing, the **pieces pause** (header button, next to the bridges pause) skips the cut into
pieces (no seam search, no crosses), which saves its time on every computation. On both pause
buttons, a double click turns the pause on or off, and a single click computes the bridges or the
pieces once without leaving the pause. A snapshot, an export or the Seams tool compute the pieces
anyway; a result computed during the pause is never exported or saved.

![Layout view with the cutting mat](docs/screenshots/layout.jpg)

### Preprocessing

Levels, local contrast (CLAHE), shadows / highlights, gamma, an editable **tone curve** with
presets, saturation, sharpening, background removal. The histogram shows where each tone ends; drag
its lines for **manual thresholds**. Preprocessing only guides the cut: paint colours are always
measured on the original photo. For a deeper preparation of the source image, see the
[Qwen-Image-Edit prompts](docs/qwen_prompts.md).

![Original tab and preprocessing: the histogram with the layer painting each tone range](docs/screenshots/preprocessing.jpg)

### Simplification

- **Stencil style**: flat colours (one layer per tone), **lines only** (a line drawing / colouring book)
  or **halftone**: each stencil renders the gradients of the image with round or square dots whose
  size follows the tones, like a printed photo, or with **continuous lines** whose width swells
  along them in the dark tones (the strips of material between them are held by their ends, or by
  screen bridges cut across the lines at a chosen width, at a fixed interval leaving a chosen length of open line between two of them). One stencil (the default) gives a classic one-colour halftone, from the
  lightest to the darkest tone of the image. The dots stay within the material limits (smallest
  opening, strip between two dots), grow with the tones, or keep one size and get closer together
  (density), or both; they stretch into lines in the dark tones on request, and a slider sets the
  tone beyond which the layer is cut flat (never, by default). With
  several stencils the layers are nested: under the darker tones a layer keeps its largest dots or
  widest lines, the darker ones laid in their middle (or, for dots, is cut flat on request), and a
  zone is not screened with a tone of a distant hue.
- **Level of detail**, **hue weight** (split colours of similar lightness), **colour vividness**.
  In **expert** mode the level of detail is replaced by the four settings it drives: smoothing passes and
  strength before the tones, shape simplification radius, and extra minimum area of a piece.
- **Hues mode** (colour mode *Hues (lightness ignored)*): one layer per hue, shadows and highlights of a coloured
  surface included. Black, greys and white have no hue: they are told apart by their lightness (adjustable, down to
  none), and a threshold sets which dull colours count as grey.
- **Picked colours** (colour mode *Colours picked on the image*): point at the colours to cut in the *Original* tab, one
  stencil per colour (several points allowed for one colour). Each point has its tolerance and its lightness weight,
  and may be limited to a painted area; the areas captured show at once. What no colour captures is left to the
  support, or goes to the nearest colour.
- **Flat areas**: poster-like flat layers, automatic or painted zone by zone, optionally forced into a given layer
  (a forced zone can keep its small pieces: minimum piece area without the level-of-detail supplement).
- **Stacking**: exclusive (each layer paints its own tone) or cumulative (layers overlap, forgiving registration).
  In exclusive stacking no spot is painted by two layers; two options relax it: a lighter layer may paint
  under a darker one (merges and material limits, hidden, fewer bridges), and key details cut into a colour
  layer may be painted over the lighter layers instead of being removed from them (general setting, each
  zone, the silhouette and each outline stencil can override it; the colour layers do not
  paint under an excluded outline stencil).
- **Merge instead of bridges**: close narrow channels or drop small islands when the visible change stays small.

### Masks and object selection

Paint masks with a brush, a **smart brush** that follows colour edges, or select objects with one
click (**Object** tool, Segment Anything / MobileSAM). **Exclude** paints areas where a mask must not act
(key details, colour points, effects, general flat areas, subject): alone, the mask acts everywhere but there. Masks: **subject** (background removal),
**key details** (where to look for lines, one per zone), **silhouette** and **flat areas**.

![Masks tab: the silhouette mask (blue) selected on the dancer](docs/screenshots/masks.jpg)

### Key details and silhouette

Fine lines lost by the simplification are found again and sent to an **outline stencil** sprayed
last, or cut into a colour layer. Five detection methods: sharp edges (Canny), drawn line (DoG),
flowing drawn line (FDoG), thin lines (ridges) and **learned edges** (TEED, a small neural network
shipped with the app). The search can be split into zones with their own settings, including
interruptions every few mm that hold what long lines cut out (an arm between two lines). On the
detection preview of the Masks tab, the **Lines** tool forces a detected line into the stencil or
out of it, whatever the sensitivity and the minimum length: a click takes the branch of the line
under the pointer (up to its crossings), Ctrl + click the whole line, Shift + click excludes it. The
**silhouette** option draws the outline of a mask, only where the subject does not stand out,
with optional interruptions to hold it like bridges.

### Bridges and material

Material presets set the minimum opening, strip and piece area, and the colour of the material on
the layer views (preview only). Bridges are short, kept away from
other edges and placed where possible under darker paint. **Structural bridges** come from a
**mechanical simulation** of the sheet (finite elements in its plane, held by its frame, under its
own weight both ways, with scipy and qdldl): the material that moves relative to the material next to it as
much as a reference piece (*Bridges* section: a square of that size held by a single bridge on its
side) – a long thin strip, a piece pivoting on one bridge, a large piece hanging from a narrow
attachment – gets a short bridge from its most mobile point onto steadier material; the simulation
is then made again with the new bridges, a few rounds. A bridge added next to an earlier one is
taken off again if a last simulation shows the sheet holds without it. The bridge button of a card
turns the structural bridges off for that stencil alone (its islands keep their bridges). Small pieces move much less than large
ones, so a fine motif is not covered with bridges. A face surrounded by hair may need long bridges
across it (their longest length is a setting). Each island gets one bridge, landing on solid
material (a large piece barely held, as a mouth above a chin, is avoided); an island that moves too
much, as a large one turning on that bridge, gets a structural bridge from its far end. Two settings
set the precision of the simulation, off by default to compare their effect: the **directions of the
weight** (along the sheet's sides, or with the diagonals too: a piece held by a slanting bridge moves
most under a diagonal weight) and a **refined mesh** on the narrow material and the bridges (elements
of 0.25 mm instead of 0.5 mm: thin strips bend as they should, and a piece attached by a tip finer
than an element is analysed instead of being taken for a loose island); a third one **measures across
wide openings**: a large piece in a wide opening (a face in the middle of the hair) moves with the
material next to it, and only the material across the opening shows that it swings (a long thin
bridge holds only along its length: those are placed in line with the motion). A **support map** on the cards shows that mobility (how well each part is held). You can
also **draw bridges by hand** or remove automatic ones; a hand-drawn bridge only strengthens its
stencil (cut after the merges): it never changes what the layers paint once the bridges are retouched.

### Several stencils for one layer

A busy colour layer (hair, ornaments: many islands and thin strips) can be cut into **2 or 3
stencils** sprayed one after the other with the same paint (flat-colour style; set on the layer's
card, with the seam width and the overlap). Its openings are shared between the stencils so that
each one holds its material by the areas the others paint: seams are placed like bridges (two per
island, and where a part is held from one side only), the pieces of opening they leave are spread
over the stencils so that two pieces separated by thin material go to different stencils, and where
a stencil stops at a seam it keeps a tab of material (the seam width) that another stencil paints.
The stencils overlap slightly (painted twice) so that a small registration error leaves no gap, and
need far fewer bridges, none of them visible at the seams. With **Finer details** (on the card),
such a layer also keeps material strips narrower than the minimum strip (down to 0.5 mm) when their
two sides fall in different stencils (seams are added at the tips of those strips), instead of
painting them over. They are numbered **3.1, 3.2…**: each has
its own view, bridges (a manual bridge drawn on one stays on it), export files and notches (the
layer's notches, an empty slot, then one notch per stencil number).

### Layer effects

Each layer gets its own stack of effects, applied before the bridges: smoothing, polygonal or
angular outlines, rough or wavy edges, drips, **halftone dots**, **halftone lines**, hatching, engraving, contour lines,
patterns, outline only, drop shadow, halo, blends between layers, mosaic, decorative bridges,
overlap… Each effect can be limited to a painted area (**Effect area**, with excluded areas).

![Layer effects: halftone dots on layer 2](docs/screenshots/effects.jpg)

### Paint colours and palettes

Click a layer's swatch to pick a colour (palette, image tones, HSV picker, eyedropper). Or apply one
of **99 built-in palettes** (or your own): *Closest* assigns the colours by perceptual distance, *By
values* by lightness as on a screen-printed poster, *Other colours* shuffles the combinations. The
**palette assistant** proposes complete colour schemes (styles, harmonies, vividness…) previewed
on the real stencils.

![Layer 2 shown alone, with its colour picker open](docs/screenshots/colors.jpg)

### Check the result

**Preview** stacks the real stencils (bridges included) on the support colour, optionally with a
**simulated airbrush render**. **Compare** puts the original, the preprocessed image, the current
version or any snapshot on either side of a slider (or side by side), with the mean colour
difference (ΔE).

![Compare: photo on the left, simulated airbrush render on the right](docs/screenshots/compare.jpg)

### Export

**Export the project** produces a zip with:

- one **SVG cutting file per layer** (mm, registration marks, number notches), plus the outline stencil;
  for a stencil cut into pieces, one file per piece instead (`layer01_of04_…_A1.svg`), at the origin;
  a layer cut into several stencils has one file per stencil (`layer03.1_of04_…svg`);
- `silhouette.svg` for Silhouette Studio (one compound path per layer, or per piece) and an `inkscape.svg` document;
- an overview SVG, the simulated render (PNG) and the **spraying sheet** (PDF): colours in spraying
  order, ruler measurements for the registration crosses;
- the original image, the masks and `infos.json` with every setting, so the project can be reopened;
- optionally (**Layer PDFs**, *Cutting* section, set to A4 when you choose *Hand cutting*), a
  `pdf/` folder with each stencil at actual size, to print and cut with a craft knife: tiled on A4
  pages (10 mm shared strip, assembly lines, page numbers) and/or on one page as large as the sheet;
  every page carries a 50 mm bar to check the print scale.

![Spraying sheet (PDF) of the example project](docs/screenshots/spray_sheet.jpg)

### Projects, snapshots and presets

- **Snapshots** keep versions of a project (image, masks, settings and computed result) in the
  `projets/` folder; click a thumbnail to go back to it instantly. A modified version can also
  replace an existing snapshot (same name) instead of adding a new one.
- **Open a project…** reopens recent projects, a project folder or an exported zip.
- The **Project** section holds the project name and a free **note** (paints, support, ideas…),
  both kept with the project rather than with each snapshot.
- **Undo / redo** (Ctrl + Z / Ctrl + Y) covers settings and painted masks.
- Reloading the page (F5) gets the current work back (image, masks, settings, result) as long as
  the server keeps running; after a restart, the last snapshot of the project is reopened.
- Your own supports, materials, mats, machines and palettes are saved as presets.

---

## Cutting and painting

1. In Silhouette Studio (Designer Edition or higher for SVG import), open `silhouette.svg` or one
   layer file. Sizes are in mm: do not rescale. Do a test cut, then cut each layer.
   By hand: print the layer PDFs at 100 %, check the 50 mm bar, assemble the A4 pages, fix the print
   on the material and cut out the grey areas with a craft knife.
   A stencil in pieces: cut each piece, then tape them together following the assembly page of the
   spraying sheet (registration holes one over the other). Piece by piece: pencil the crosses of
   each piece from the table of the spraying sheet, then spray each layer one piece at a time.
2. Fix the support; for stencils inside the support, pencil the registration crosses using the ruler
   measurements of the spraying sheet.
3. Spray layer 1 (lightest), then 2, 3… aligning the marks each time; finish with the outline
   stencil. Light, short passes with the stencil held flat give the sharpest edges.

## Tips

| Symptom | What to try |
|---|---|
| Details disappear | Make the image larger, choose a finer material, add key-detail lines. |
| Too many bridges | Raise *Merge instead of bridges*, lower the level of detail, or use cumulative stacking. |
| Two colours end up in one tone | Raise the hue weight or the saturation, add a stencil, or set manual thresholds. |
| Shadows split one colour into several layers | Choose the *Hues (lightness ignored)* colour mode. |
| The subject does not stand out | Select it with the Object tool and tick *Silhouette*. |
| Dull colours | Raise *Colour vividness*, or pick a palette with *Closest*. |
| Computing is slow | Turn off *Auto compute* (lightning icon next to the full-screen button) and recompute with **Ctrl + Enter**. |

Hover any setting for a tooltip explaining it.

## How it works

The image is cropped and resampled at its real size, preprocessed, then clustered into tones
(k-means in Lab). Each tone becomes a layer mask, cleaned up to the material limits, reshaped by the
layer effects, then held by merges and bridges before being vectorised into Bézier curves.

```
overspraylab/
├── pipeline.py      image → layers → bridges → paths
├── split.py         stencils cut into pieces (seams, registration holes and crosses)
├── parts.py         a colour layer shared between several stencils
├── effects.py       layer effects
├── svg_export.py    SVG / Inkscape / zip export
├── pdf_sheet.py     spraying sheet (minimal PDF writer)
├── semantic.py      object selection (MobileSAM, ONNX)
├── teed.py          learned edges (TEED, ONNX)
└── projects.py      projects folder and snapshots
app.py               web server (Flask)
static/index.html    the interface (+ i18n.js: English / French)
```

## License

OversprayLab is released under the [MIT License](LICENSE).

The learned edges method uses TEED (*Tiny and Efficient Edge Detector*, X. Soria, Y. Li, M. Rouhani,
A. D. Sappa, 2023, [github.com/xavysp/TEED](https://github.com/xavysp/TEED)), MIT License,
Copyright (c) 2022 Xavier Soria Poma: see `overspraylab/edge_model/LICENSE_TEED.txt`. The ONNX file
was exported from its BIPED checkpoint by `tools/export_teed_onnx.py`.
