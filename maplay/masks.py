"""Random hole masks: rectangles, straight bands and irregular blobs (as in notebook 02).

Given the same random generator, make_masks draws exactly the same masks as notebook 02.
"""
import math

import torch

TRAINING_MIX = {"rect": 0.3, "band": 0.3, "blob": 0.3, "full": 0.1}
COVER = (0.05, 0.50)

_grids = {}


def _grid(tile):
    if tile not in _grids:
        r = torch.arange(tile, dtype=torch.float32)
        _grids[tile] = torch.meshgrid(r, r, indexing="ij")
    return _grids[tile]


def _per_mask(v):
    """Shape (n,) or (n, k) values so they broadcast against (n, [k,] tile, tile) pixel grids."""
    return v[..., None, None]


def _rects(n, g, tile):
    YY, XX = _grid(tile)
    k = torch.randint(1, 4, (n, 1), generator=g)  # 1-3 rectangles per mask
    h = torch.randint(8, 41, (n, 3), generator=g).float()
    w = torch.randint(8, 41, (n, 3), generator=g).float()
    y0 = (torch.rand(n, 3, generator=g) * (tile - h + 1)).floor()
    x0 = (torch.rand(n, 3, generator=g) * (tile - w + 1)).floor()
    p = _per_mask
    inside = (YY >= p(y0)) & (YY < p(y0 + h)) & (XX >= p(x0)) & (XX < p(x0 + w))  # (n, 3, tile, tile)
    used = torch.arange(3) < k
    return (inside & p(used)).any(1)


def _bands(n, g, tile):
    YY, XX = _grid(tile)
    theta = torch.rand(n, generator=g) * math.pi
    width = 4 + torch.rand(n, generator=g) * 12
    cy, cx = 16 + torch.rand(2, n, generator=g) * 32  # the band passes near the middle
    p = _per_mask
    dist = (XX - p(cx)) * p(torch.sin(theta)) - (YY - p(cy)) * p(torch.cos(theta))  # distance to the band's centre line
    return dist.abs() < p(width) / 2


def _blobs(n, g, tile, k_max=10):
    YY, XX = _grid(tile)
    k = torch.randint(3, k_max + 1, (n, 1), generator=g)  # 3-10 circles along a random walk
    step = 3 + torch.rand(n, k_max, generator=g) * 5
    angle = torch.rand(n, k_max, generator=g) * 2 * math.pi
    start = 12 + torch.rand(n, 2, generator=g) * 40
    cy = start[:, :1] + torch.cumsum(step * torch.sin(angle), 1)
    cx = start[:, 1:] + torch.cumsum(step * torch.cos(angle), 1)
    r = 4 + torch.rand(n, k_max, generator=g) * 8
    p = _per_mask
    disk = (YY - p(cy)) ** 2 + (XX - p(cx)) ** 2 < p(r) ** 2
    used = torch.arange(k_max) < k
    return (disk & p(used)).any(1)


SHAPES = {"rect": _rects, "band": _bands, "blob": _blobs}


def make_masks(n, mix=TRAINING_MIX, cover=COVER, tile=64, generator=None, return_kind=False):
    """(n, 1, tile, tile) float masks on the CPU: 1 = hole, 0 = known.

    mix: share of each shape ("rect", "band", "blob", "full"). Apart from full-tile masks, a mask must
    cover between cover[0] and cover[1] of the tile; masks outside that range are redrawn.
    With return_kind, also returns each mask's shape as an index into list(mix).
    """
    names = list(mix)
    kinds = torch.multinomial(torch.tensor(list(mix.values())), n, replacement=True, generator=generator)
    masks = torch.zeros(n, tile, tile, dtype=torch.bool)
    for i, name in enumerate(names):
        idx = torch.nonzero(kinds == i).flatten()
        if name == "full":
            masks[idx] = True
            continue
        while len(idx):  # redraw masks whose hole is too small or too large
            m = SHAPES[name](len(idx), generator, tile)
            share = m.float().mean((1, 2))
            ok = (share >= cover[0]) & (share <= cover[1])
            masks[idx[ok]] = m[ok]
            idx = idx[~ok]
    masks = masks[:, None].float()
    return (masks, kinds) if return_kind else masks
