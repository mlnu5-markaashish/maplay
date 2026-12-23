"""Hallucination checks: does a fill invent something the real ground doesn't have?

Two kinds of check (notebook 03, section 9):
- impossible: breaks a rule real ground in this data never breaks (flattened water is level)
- unsupported: possible ground that nothing around the hole calls for and the real ground lacks

All heights are in centimetres; arrays are (..., 64, 64) and pixels are 1 m, so a patch of n pixels covers n m².
Each check returns the area of the largest offending patch per fill, so a different minimum size can be applied later.
"""
import numpy as np
from scipy.interpolate import griddata
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter, grey_erosion, label, maximum_filter, minimum_filter

EDGE_M = 2          # skip the 2 m next to known ground, where every fill joins the known heights
LEVEL_MM = 2        # flattened water: heights in each 3 x 3 m square within 2 mm
MIN_HEIGHT_CM = 20  # out-of-place height: at least 20 cm (USGS lidar accuracy) or the place's ordinary bumps, if taller
BUMP_M = 10         # ordinary bumps: features up to about 10 m across, in the known ground 2-10 m from the hole
RING_M = (2, 10)
PIT_CM = 10         # invented pit: water would stand more than 10 cm deep...
PIT_REAL_CM = 2     # ...where on the real ground it would stand under 2 cm

# Whole generated tiles (no hole, no answer key): the same rules, compared with training tiles
NEAR_LEVEL_CM = 1      # nearly level: heights in each 3 x 3 m square within 1 cm
BUMPY_FLAT_M2 = 100    # a nearly level patch this big that is mostly not level looks like water drawn with bumps

CHECKS = ["water_bumps", "too_high", "too_low", "invented_pit"]
MIN_M2 = {"water_bumps": 10, "too_high": 10, "too_low": 10, "invented_pit": 4}  # a fill is flagged from this patch size


def _spatial(a, k):
    """Filter size k over the last two axes only."""
    return (1,) * (a.ndim - 2) + (k, k)


def level(z):
    """True where the 3 x 3 m neighbourhood is level within LEVEL_MM: flattened water."""
    return (maximum_filter(z, size=_spatial(z, 3)) - minimum_filter(z, size=_spatial(z, 3))) < LEVEL_MM / 10


def pond_depth(z, max_iter=1000):
    """How deep water would stand on each pixel if every closed pit filled up (water drains off the tile's edges).

    Morphological reconstruction by erosion: start high everywhere except the tile's edge, and lower the
    water step by step until it rests on the ground or spills over the lowest rim.
    """
    water = np.full_like(z, np.inf)
    for edge in (np.s_[..., 0, :], np.s_[..., -1, :], np.s_[..., :, 0], np.s_[..., :, -1]):
        water[edge] = z[edge]
    for _ in range(max_iter):
        new = np.maximum(grey_erosion(water, size=_spatial(z, 3)), z)
        if np.array_equal(new, water):
            break
        water = new
    return water - z


def largest_patch(m):
    """Area (pixels = m²) of the largest connected patch in each mask; m is (..., H, W) bool."""
    flat = m.reshape(-1, *m.shape[-2:])
    out = np.zeros(len(flat))
    for j in np.flatnonzero(flat.any(axis=(1, 2))):
        lab, _ = label(flat[j])
        out[j] = np.bincount(lab.ravel())[1:].max()
    return out.reshape(m.shape[:-2])


def inner(hole):
    """Hole pixels at least EDGE_M from known ground (the tile's own edge does not count as known ground)."""
    return np.stack([binary_erosion(h, iterations=EDGE_M, border_value=1) for h in hole])


def ordinary_bumps(truth, hole):
    """How far the known ground near each hole rises above (and dips below) its own smooth surface, at most.

    Measured on known pixels RING_M[0]-RING_M[1] m from the hole, for features up to about BUMP_M across,
    and never less than MIN_HEIGHT_CM. Needs no answer key: only known ground is used.
    """
    known = (~hole).astype(np.float32)
    s = (0, BUMP_M / 2.67, BUMP_M / 2.67)  # a blur of sigma px flattens bumps narrower than about 2.67 sigma
    smooth = gaussian_filter(truth * known, s, mode="constant") / np.maximum(gaussian_filter(known, s, mode="constant"), 1e-6)
    dep = truth - smooth
    ring = np.stack([binary_dilation(h, iterations=RING_M[1]) & ~binary_dilation(h, iterations=RING_M[0] - 1) for h in hole])
    rise = np.array([dep[i][ring[i]].max() if ring[i].any() else 0.0 for i in range(len(hole))])
    dip = np.array([-dep[i][ring[i]].min() if ring[i].any() else 0.0 for i in range(len(hole))])
    return np.maximum(MIN_HEIGHT_CM, rise), np.maximum(MIN_HEIGHT_CM, dip)


def offending_pixels(fills, truth, tri, hole, rise, dip):
    """Pixels that break each check, before the minimum patch size is applied.

    fills: (n_fills, holes, 64, 64); truth, tri: (holes, 64, 64), the real ground and the triangle fill;
    hole: (holes, 64, 64) bool; rise, dip: (holes,) ordinary bump sizes from ordinary_bumps.
    """
    core = inner(hole)[None]
    up, down = rise[None, :, None, None], dip[None, :, None, None]
    diff, from_tri = fills - truth[None], fills - tri[None]
    return dict(
        # impossible: water is level, so where the real ground is flattened water the fill must be level too
        water_bumps=~level(fills) & level(truth)[None] & core,
        # unsupported: higher (lower) than both the real ground and the plain guess from the edges, by more than
        # this place's ordinary bumps; "than the plain guess" keeps out fills that only smoothed over a real feature
        too_high=(diff > up) & (from_tri > up) & core,
        too_low=(diff < -down) & (from_tri < -down) & core,
        # unsupported: a closed pit that would hold water, where the real ground would not
        invented_pit=(pond_depth(fills) > PIT_CM) & (pond_depth(truth)[None] < PIT_REAL_CM) & core,
    )


def check_fills(fills, truth, tri, hole):
    """Largest offending patch (m²) of each check, per fill: {check: (n_fills, holes)}, plus the bump sizes used."""
    rise, dip = ordinary_bumps(truth, hole)
    px = offending_pixels(fills, truth, tri, hole, rise, dip)
    return {c: largest_patch(m) for c, m in px.items()}, rise, dip


def patches_at_least(m, min_px):
    """Keep only the connected patches of one mask (H, W) that cover at least min_px pixels."""
    lab, _ = label(m)
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_px
    keep[0] = False
    return keep[lab]


def triangle_fill(z, h, ring=2):
    """The plain guess: fill hole h (bool) of tile z by linear interpolation over triangles of the known pixels
    within `ring` px of its edge, as USGS fills gaps. Pixels outside every triangle take the nearest known height.
    Returns the filled tile and the number of such pixels."""
    near = binary_dilation(h, iterations=ring) & ~h
    pts, vals, target = np.argwhere(near).astype(np.float64), z[near], np.argwhere(h)
    # On a pixel grid, four points often lie on one circle, so two ways of drawing the triangles are equally good,
    # and which one the library picks can differ between computers. A fixed nudge of under 0.001 px leaves one way.
    nudged = pts + np.random.default_rng(0).uniform(-1e-3, 1e-3, pts.shape)
    est = griddata(nudged, vals, target, method="linear")
    edge = np.isnan(est)  # pixels on the outer edge of the triangles can end up just outside the nudged ones
    if edge.any():
        est[edge] = griddata(pts, vals, target[edge], method="linear")  # along an edge there is no tie to break
    outside = np.isnan(est)
    if outside.any():
        est[outside] = griddata(nudged, vals, target[outside], method="nearest")
    out = z.copy()
    out[h] = est
    return out, outside.sum()


def tile_rules(z):
    """Rule checks on whole tiles, which need no answer key: the largest patch (m²) per tile of
    - level: flattened water (heights in each 3 x 3 m square within LEVEL_MM)
    - bumpy_flat: nearly level ground (within NEAR_LEVEL_CM) where under half the patch is level: water drawn with bumps
    - pit: a closed pit where rain would pool more than PIT_CM deep
    z: (N, 64, 64) heights in cm."""
    lev = level(z)
    near = (maximum_filter(z, size=_spatial(z, 3)) - minimum_filter(z, size=_spatial(z, 3))) < NEAR_LEVEL_CM
    bumpy = np.zeros(len(z))
    for i in range(len(z)):
        lab, n = label(near[i])
        if n:
            area = np.bincount(lab.ravel(), minlength=n + 1)[1:]
            on_level = np.bincount(lab.ravel(), weights=lev[i].ravel(), minlength=n + 1)[1:]
            mostly_bumpy = on_level < area / 2
            bumpy[i] = area[mostly_bumpy].max() if mostly_bumpy.any() else 0
    return dict(level=largest_patch(lev), bumpy_flat=bumpy, pit=largest_patch(pond_depth(z) > PIT_CM))
