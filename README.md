# Maplay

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
6. Save tiles, rows, cols, means, split, clip_frac, scale, transform, crs, tile_size and source.

## How tiles are shown

Tile figures show the same tiles in two views:

- **The model's view: a shared −1 to 1 range in blue–grey–red.** Each tile has its own mean subtracted and is divided by one global scale. Grey (0) is the tile's average height, red is higher and blue is lower. Every tile uses the same range, so a low-relief tile looks nearly flat, which is exactly what the model receives.
- **The ground view: hillshade.** Grey shading lit from the northwest, the standard way to inspect elevation data. It shows small bumps and data artifacts that the colour view hides in low-relief tiles. One example is the smooth, flat triangles that bare-earth DEMs typically contain where buildings were removed and the ground underneath was interpolated.

Matplotlib's `terrain` colourmap is deliberately not used. It runs through many hues, which distorts how large differences look. Its blue end also reads as water, while here blue only means "below this tile's average".

## Known limitations

- **No gap between train and test.** Test tiles come in whole 512 m blocks, but a test tile on the edge of its block touches training tiles. A road, ridge or stream that crosses that border is partly seen in training, so test errors near block edges may be slightly optimistic. The model never sees any test pixel itself.
- **Clipping.** By construction, about 1% of training pixels exceed the global scale and are clipped to ±1. These are the highest and lowest parts of the most rugged tiles, so the model never sees them at their true height. The true heights stay in the GeoTIFF, and `clip_frac` records how much of each tile was clipped.

# maplay
Map-Lay is a project where I try to estimate the hallucination risk for an AI-filled terrain map. This project's goal is to learn the following concepts: DDPM/DDIM, mode interpolation (Score-Control), closed-form denoisers, linear probes on activations, AUROC and calibration, distribution shift, map tiles and coordinate systems, Leaflet/Folium
