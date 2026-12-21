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

## How tiles are shown

Tile figures show the same tiles in two views:

- **The model's view: a shared −1 to 1 range in blue–grey–red.** Each tile has its own mean subtracted and is divided by one global scale. Grey (0) is the tile's average height, red is higher and blue is lower. Every tile uses the same range, so a low-relief tile looks nearly flat, which is exactly what the model receives.
- **The ground view: hillshade.** Grey shading lit from the northwest, the standard way to inspect elevation data. It shows small bumps and data artifacts that the colour view hides in low-relief tiles. One example is the smooth, flat triangles that bare-earth DEMs typically contain where buildings were removed and the ground underneath was interpolated.

Matplotlib's `terrain` colourmap is deliberately not used. It runs through many hues, which distorts how large differences look. Its blue end also reads as water, while here blue only means "below this tile's average".

## Known limitations

- **No gap between train and test.** Test tiles come in whole 512 m blocks, but a test tile on the edge of its block touches training tiles. A road, ridge or stream that crosses that border is partly seen in training, so test errors near block edges may be slightly optimistic. The model never sees any test pixel itself.
- **Clipping.** By construction, about 1% of training pixels exceed the global scale and are clipped to ±1. These are the highest and lowest parts of the most rugged tiles, so the model never sees them at their true height. The true heights stay in the GeoTIFF, and `clip_frac` records how much of each tile was clipped.

