# Maplay

Maplay is a project where I try to estimate the hallucination risk for an AI-filled terrain map. This project's goal is to learn the following concepts: DDPM/DDIM, mode interpolation (Score-Control), closed-form denoisers, linear probes on activations, AUROC and calibration, distribution shift, map tiles and coordinate systems, Leaflet/Folium

Hallucination risk for diffusion-inpainted LiDAR terrain.

Maplay trains a small diffusion model (DDPM) to fill in masked parts of 1 m LiDAR elevation tiles of central Madison, Wisconsin. It then tests which warning signals predict the fills that are wrong, and shows that risk on an interactive map.

Work in progress.

## Data

- One USGS 3DEP 1 m bare-earth DEM tile, `USGS_1M_16_x30y478_WI_5County_B24.tif`: 10 × 10 km, NAD83 / UTM zone 16N (EPSG:26916), elevations in metres.
- Source: <https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1m/Projects/WI_5County_B24/TIFF/USGS_1M_16_x30y478_WI_5County_B24.tif> (MD5 `44158a1b87b4c22649c3f0c1a6a6e8c6`).
- Data files are not committed. Locally they live in `datasets/`.

## Preprocessing

`notebooks/01_preprocess_dem.ipynb` runs on Google Colab and turns the GeoTIFF into `madison_tiles64.npz`:

1. Check the GeoTIFF's MD5, then read the whole raster.
2. Skip the 6 px buffer around the file, so the tile grid starts at 300,000 E / 4,780,000 N. Cut 156 × 156 non-overlapping 64 × 64 tiles (1 px = 1 m).
3. Drop tiles with any nodata pixel, and flat tiles (height std below 0.05 m). Flat tiles are mostly lakes, which USGS flattens to a single height.
4. Split into train and test: group tiles into 8 × 8-tile blocks (512 m squares), shuffle the blocks (seed 0), and move whole blocks to test until test holds 15% of the kept tiles.
5. Normalise: subtract each tile's mean, divide by one global scale (the 99th percentile of |height − tile mean| over training pixels), and clip to ±1.
6. Save tiles, rows, cols, means, split, clip_frac, water_frac, scale, transform, crs, tile_size and source. `water_frac` is the share of a tile's pixels at its most common exact height, which measures lake surface: 459 kept tiles are at least half lake.

## Model

`notebooks/02_train_ddpm.ipynb` trains a conditional DDPM that fills holes in tiles. It runs on Google Colab or a Mac.

- **Inputs and loss:** three channels (the noisy tile, the hole mask, and the known pixels around the hole); the output is the predicted noise. The loss counts only pixels inside the hole.
- **Holes during training:**
  - 30% rectangles, like building footprints
  - 30% straight bands, like gaps between LiDAR flight passes
  - 30% irregular blobs, like water dropouts

  Each of these covers 5–50% of the tile. The remaining 10% of holes cover the whole tile, so the model can also generate complete tiles.
- **Network:** a U-Net built from the MNIST notebook's blocks, with base width 64, three downsamplings (64 → 8 px), and self-attention with 4 heads in two places: at 8 × 8 in the middle, and at 16 × 16 on the way up, where the fill is written; 2.75M parameters. A switch stores the attention maps, showing where each part of the fill looked, for later inspection; it is off during training.
- **Noise and sampling:** a linear noise schedule over 1,000 steps, as in the MNIST notebook. This is the baseline; a cosine schedule is the planned first improvement. Sampling is deterministic DDIM with 100 steps, and the known pixels are kept exactly.
- **Training:** Adam at 2e-4 with a 1,000-step warm-up, batch 64, 40,000 steps, gradient clipping at 1.0, and EMA weights (decay 0.9995, with warm-up). Training tiles get random flips and 90° rotations. On Colab's GPU it uses 16-bit mixed precision. Checkpoints are saved every 2,000 steps, plus at steps 250, 500 and 1,000 to show how the model changes early on. The run is named `cond_d16_linear`.
- **Known limits of generated tiles:** tiles generated from nothing are slightly too seldom very flat, and some carry a faint, even texture of small bumps where real ground has sharp edges. The bumps are about as large as real ground's own (about 3 cm), and fills of holes are slightly smoother than real ground, so neither limit affects hole filling much.
- **Shared code:** the network, hole masks and filling live in the `maplay` package (`model.py`, `masks.py`, `diffusion.py`) for notebooks 03 onwards. Notebook 02 keeps its own copy so it runs on its own; the package gives exactly the same holes and fills.

## Filling holes (notebook 03)

Each of the 2,127 test tiles gets one hole, drawn like the training holes (rectangles, bands and blobs in equal shares, 5–50% of the tile, no whole-tile holes) from a fixed seed, so every method and every checkpoint gets the same holes.

- **Model fills:** each hole is filled 8 times from different random noise, with the final checkpoint (step 40,000) and 100 generation steps. While filling, the model records its trajectory variance per pixel, over all 100 steps and over the last 20, for notebook 04.
- **Comparison:** triangles. The known pixels near the hole's edge are joined into triangles and each is a flat slope, which is essentially how USGS fills gaps in this data. It fills flattened lakes exactly. The known points are nudged by under 0.001 px with a fixed seed: on a pixel grid, four points often lie on one circle, and without the nudge the triangles drawn, and so the fill, can differ between computers.
- **Closeness:** RMS error inside the hole in centimetres, scored two ways. *One fill:* each fill is scored on its own and the 8 scores are averaged. *Average of 8 fills:* the fills are averaged pixel by pixel first, which gives the model's best smooth guess, the fair comparison with smooth triangles.
- **Realism:** whether a fill has the bumps and bends real ground has, wherever they are, measured only in hole pixels at least 4 m from known ground (holes with fewer than 50 such pixels, mostly thin bands, get none). Two measures: *fine detail*, how bumpy the fill is at two sizes (under 2 m, and 2–4 m) as a ratio; and *barely bending pixels*, the share of pixels within 1.25 mm of the average of their four neighbours. Each is compared with the real ground in the hole and with the known ground within 10 m around it; the second needs no answer key.
- **Hallucination checks:** each fill is checked for four kinds of invented feature, skipping the 2 m next to known ground, where every fill joins the known heights. One is *impossible*, breaking a rule real ground in this data never breaks. **Bumps on water:** a patch of at least 10 m² that isn't level where the real ground is flattened water (level means each 3 × 3 m square is within 2 mm). Three are *unsupported*: ground nothing around the hole calls for, which the real ground doesn't have. **Too high** and **too low:** a patch of at least 10 m² above (or below) both the real ground and the triangles by more than the place's ordinary bumps. Ordinary bumps are how far the known ground 2–10 m from the hole rises above, or dips below, its own smooth surface, and never less than 20 cm, so rugged ground's normal roughness doesn't count. **Invented pit:** at least 4 m² where rain would pool more than 10 cm deep, while on the real ground it would pool under 2 cm. The checks, and the triangle fill they compare with, are in `maplay/checks.py`, so notebook 04 uses the same ones.
- **Blends in:** a tag on each fill, not part of the checks. Both realism measures match the known ground around the hole: fine detail between half and twice the surroundings', and barely bending share within 10 per 100. A flagged fill that blends in is the dangerous kind, convincing and wrong. A stricter tag (1.5 times, 5 per 100) checks that later results don't depend on exactly where that line sits. Thin holes without a realism score get no tag.
- **Outputs:** `outputs/03_fills/` (the fills and trajectory maps, about 420 MB), `outputs/03_holes_table.csv` (one row per hole, including how many of its 8 fills each check flags) and `outputs/03_fills_table.csv` (one row per fill, with each check's largest patch and the tags), all git-ignored, plus six figures in `outputs/`. Once the fills are saved, rerunning the notebook takes about a minute. PDFs of the Colab runs of notebooks 02 and 03 are in `outputs/notebook outputs/`.

## Warning signs (notebook 04)

The checks of notebook 03 need the answer key, which a real map never has. Notebook 04 tests whether **warning signs** that need no answer key can tell which fills invent something. It has been built and tested on a small sample; the full run (on Colab) is still to come, so there are no results yet.

- **Part A, the finished model:** every hole is filled again from notebook 03's starting noise, so the fills are the same, while the model records five signs. *Spread:* how much a hole's 8 fills disagree. *Trajectory variance:* how much the model's guess of the clean ground keeps changing during generation. *Sharpness:* how far that guess moves when the noisy ground in the hole is nudged very slightly with a smooth random pattern; a big move means the fill was on a knife-edge. *Attention to known ground:* the share of the hole's attention, in the 8 × 8 and 16 × 16 attention layers, that lands on known ground, compared with an even spread. *Probes:* logistic regressions that read the warning from each of the U-Net's 8 stages. Sharpness, attention and the probes are read at generation steps 10, 50 and 90 of 100. The checks run again on the new fills, so each sign and its label come from the same fill.
- **Baseline:** a logistic regression that uses no model at all: the kind of ground, the hole's size and shape, and the known ground around it (fine detail, barely bending share, ordinary bump size, level water). Every sign is graded alone and on top of the baseline, because a sign that only repeats the kind of ground adds nothing.
- **Grading:** per fill, AUROC for each check, any check, and "convincing" (flagged and blends in). Per hole, the risk is the expected share of its fills that are flagged, graded by AUROC for "at least 1 of 8 flagged" and by calibration. Every fitted model is fitted on 4 of 5 groups of the 49 test blocks and graded on the fifth, in turn, and the 95% ranges come from resampling whole blocks. Everything is also reported on land only, because bumps on water make lakes easy.
- **Part B, during training:** at each of the 23 checkpoints, the checks on 2 fills of a fixed set of holes (all 94 lake holes and 170 each of flat, ordinary and rugged ground, re-weighted to the real mix); the share of 256 tiles generated from nothing that have level water, bumpy near-level ground or closed pits, against the training tiles; the loss inside the hole by kind of ground at 10 noise levels; and spread, trajectory variance, sharpness and attention, to see whether each follows the real rate through training.
- **Code:** the recording is in `maplay/signs.py` (the fill is computed exactly as in notebook 03; the signs come from extra passes that don't change it) and the grading in `maplay/grading.py`.
- **Outputs:** `outputs/04/` (the recordings, about 500 MB, and the grade tables), git-ignored, plus figures in `outputs/`. On Colab, part A takes about 35 minutes and part B about an hour; on an M-series Mac, about 1 and 2 hours. Both save as they go and resume.

## How tiles are shown

Tile figures show the same tiles in two views:

- **The model's view: a shared −1 to 1 range in blue–grey–red.** Each tile has its own mean subtracted and is divided by one global scale. Grey (0) is the tile's average height, red is higher and blue is lower. Every tile uses the same range, so a low-relief tile looks nearly flat, which is exactly what the model receives.
- **The ground view: hillshade.** Grey shading lit from the northwest, the standard way to inspect elevation data. It shows small bumps and data artifacts that the colour view hides in low-relief tiles. One example is the smooth, flat triangles that bare-earth DEMs typically contain where buildings were removed and the ground underneath was interpolated.

Matplotlib's `terrain` colourmap is deliberately not used. It runs through many hues, which distorts how large differences look. Its blue end also reads as water, while here blue only means "below this tile's average".

## Known limitations

- **No gap between train and test.** Test tiles come in whole 512 m blocks, but a test tile on the edge of its block touches training tiles. A road, ridge or stream that crosses that border is partly seen in training, so test errors near block edges may be slightly optimistic. The model never sees any test pixel itself.
- **Clipping.** By construction, about 1% of training pixels exceed the global scale and are clipped to ±1. These are the highest and lowest parts of the most rugged tiles, so the model never sees them at their true height. The true heights stay in the GeoTIFF, and `clip_frac` records how much of each tile was clipped.

## Future updates

- **Richer context for fills.** Train the model on more than LiDAR elevation: also on documents and data about the area, such as its geography, the history of the land, what happens there, its climate and weather. A model that knows more about a place should fill its holes more accurately.

  **Why I'm thinking about this.** A hole in a terrain map can be filled in many ways that all look plausible, and the elevation around the hole often can't tell them apart. Knowing the place narrows them down, because terrain is a record of what has happened to the land:
  - **Geography and geology** decide which shapes can occur at all. Madison sits in a landscape shaped by glaciers: drumlins, old lake beds, wetlands and the Yahara lakes. The steep, stream-cut valleys of the Driftless Area just west of the city belong to a different landscape, and a model that knows the setting can tell which shapes fit where.
  - **History** explains the shapes people made: filled wetlands and shorelines, quarries, landfills, railway and road embankments, the flat pads under buildings. Some of these can no longer be seen in the ground around a hole, but they still decide what the hole contains.
  - **Climate and weather** shape the land slowly, through rain, runoff, erosion, and freezing and thawing, and they decide where water collects and drains. Within one city they are much the same everywhere, but across regions they are what makes a glacial plain, a desert and a mountain valley look different. A model meant for more than one place needs them.
  - **Hallucinations** are fills the context doesn't support. A model that knows more about a place has less reason to invent, and a check can ask whether a fill makes sense there, such as a pond on a hilltop or a ravine in a lake bed. The catch is that outdated knowledge, such as an old map showing a pond that has since been filled in, can cause confident errors of its own.

  Two ways to give the model that context:
  - **Map layers and photos:** keep the current U-Net and add each layer as an extra input channel, the way it already gets the hole mask. This is the smallest change with the biggest effect. For a large pretrained model, ControlNet does the same job.
  - **Text:** a frozen text encoder (CLIP or T5) feeding cross-attention in the U-Net, as Stable Diffusion does, or a diffusion transformer (DiT). The catch is that it needs a description of every tile. Those barely exist, and generating them from map layers just brings you back to the layers.
- **More hallucination checks.** *Continuity:* a road, stream or ridge that enters a hole should leave it on the other side, so a fill that breaks one, or draws one that leads nowhere, is inventing. *Copied terrain:* a fill that closely matches a training tile may be memorised rather than drawn from its surroundings.
- **More warning signs.** *Excess loss:* how much worse than the best possible prediction the model does on each kind of ground. The best prediction can be computed exactly only for small datasets like MNIST; on terrain it needs an approximation. *Switching stages off:* turn off one stage of the U-Net at a time and see which hallucinations disappear, to find which parts of the model cause them.
- **Learning warnings from training tiles.** Holes cut in training tiles would give many more examples to fit warning signs on. But the model has seen those tiles, so its fills there are better than on new ground, and warnings learned there may not carry over.
- **Stress test.** Holes larger than in training (over half the tile, or whole tiles), to see how hallucinations grow when the model has less to go on.
