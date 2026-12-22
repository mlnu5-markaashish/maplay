"""The U-Net that fills holes in terrain tiles (the design trained in notebook 02).

The classes are copied from notebook 02, which keeps its own copy so it runs on its own.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# Model "D" as trained in notebook 02 (run cond_d16_linear)
MODEL_D = dict(in_ch=3, base=64, mults=(1, 2, 2, 2), attn=(8, 16), size=64)


class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.SiLU(), nn.Linear(dim * 4, dim * 4))

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        return self.mlp(torch.cat([args.sin(), args.cos()], dim=1))


class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, t_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, c_in)
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.time = nn.Linear(t_dim, c_out)
        self.norm2 = nn.GroupNorm(8, c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, temb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time(temb)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class SelfAttention(nn.Module):
    """Every position attends to every other position (residual).
    With keep_maps on, the attention maps are stored in .maps: (tiles, heads, positions, positions)."""

    def __init__(self, c, heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(8, c)
        self.mha = nn.MultiheadAttention(c, heads, batch_first=True)
        self.keep_maps = False  # the switch: off during training, because the maps are not needed there
        self.maps = None

    def forward(self, x):
        b, c, h, w = x.shape
        s = self.norm(x).flatten(2).transpose(1, 2)  # (b, h*w, c)
        out, maps = self.mha(s, s, s, need_weights=self.keep_maps, average_attn_weights=False)
        self.maps = maps.detach() if self.keep_maps else None
        return x + out.transpose(1, 2).reshape(b, c, h, w)


class UNet(nn.Module):
    """mults: channel multiplier per resolution level; len(mults) - 1 downsamplings.
    attn: the sizes that get self-attention. The smallest size gets it in the middle; larger sizes get it on the way up."""

    def __init__(self, in_ch=3, base=64, mults=(1, 2, 2, 2), attn=(8, 16), size=64):
        super().__init__()
        t_dim = base * 4
        self.temb = TimeEmbedding(base)
        self.conv_in = nn.Conv2d(in_ch, base, 3, padding=1)
        chs = [base * m for m in mults]
        self.downs = nn.ModuleList()
        c_prev = base
        for c in chs:
            self.downs.append(ResBlock(c_prev, c, t_dim))
            c_prev = c
        self.mid = ResBlock(c_prev, c_prev, t_dim)
        self.attn = SelfAttention(c_prev) if size >> (len(mults) - 1) in attn else nn.Identity()
        self.ups = nn.ModuleList()
        self.up_attn = nn.ModuleList()
        for level in reversed(range(len(mults) - 1)):  # on the way up: size 16, then 32, then 64
            c_skip = chs[level]
            self.ups.append(ResBlock(c_prev + c_skip, c_skip, t_dim))
            self.up_attn.append(SelfAttention(c_skip) if size >> level in attn else nn.Identity())
            c_prev = c_skip
        self.norm_out = nn.GroupNorm(8, c_prev)
        self.conv_out = nn.Conv2d(c_prev, 1, 3, padding=1)

    def forward(self, x, t):
        temb = self.temb(t)
        h = self.conv_in(x)
        skips = []
        for i, block in enumerate(self.downs):
            if i > 0:
                h = F.avg_pool2d(h, 2)
            h = block(h, temb)
            skips.append(h)
        h = self.attn(self.mid(h, temb))
        skips.pop()  # the deepest level has no skip connection to join
        for block, attn in zip(self.ups, self.up_attn):
            h = attn(block(torch.cat([F.interpolate(h, scale_factor=2.0, mode="nearest"), skips.pop()], dim=1), temb))
        return self.conv_out(F.silu(self.norm_out(h)))

    def keep_attention_maps(self, on=True):
        """The switch: store (on=True) or stop storing (on=False) the maps of every attention layer."""
        for m in self.modules():
            if isinstance(m, SelfAttention):
                m.keep_maps = on


def load_model(path, device="cpu", **config):
    """Load a checkpoint saved by notebook 02 (EMA weights), ready to use. config overrides MODEL_D."""
    net = UNet(**{**MODEL_D, **config}).to(device).eval()
    net.load_state_dict(torch.load(path, map_location=device))
    return net
