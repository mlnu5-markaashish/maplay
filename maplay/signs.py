"""Warning signs recorded while the model fills holes (notebook 04).

The fill itself is exactly maplay.diffusion.fill (deterministic DDIM, known pixels kept), started from given noise.
At a few moments of generation, extra passes that don't change the fill record:
- sharpness: how far the model's guess of the clean ground moves when the noisy ground in the hole is nudged slightly
- attention to known ground: the share of the hole's attention that goes to known ground, in each attention layer
- activations: each U-Net stage's output averaged over the hole, for the probes
Trajectory variance is recorded over all steps and over the last few, as in maplay.diffusion.fill.
"""
import contextlib

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

from .diffusion import _autocast, _RunningVar, model_input

STAGES = ["down64", "down32", "down16", "down8", "middle8", "up16", "up32", "up64"]
ATTENTION = ["8x8", "16x16"]


def stage_modules(net):
    """The 8 stages of the U-Net, from the 64 x 64 layer down to the 8 x 8 middle and back up (names in STAGES)."""
    return [net.downs[0], net.downs[1], net.downs[2], net.downs[3], net.attn, net.up_attn[0], net.ups[1], net.ups[2]]


def attention_modules(net):
    return [net.attn, net.up_attn[0]]


def nudge_directions(hole, seeds, smooth_px=4.0):
    """One smooth random pattern per hole: white noise blurred by smooth_px (bumps about 10 m across), zero outside
    the hole, scaled so its RMS over the hole is 1. The same seed gives the same pattern on every computer.
    hole: (N, 64, 64) bool; seeds: one integer per hole."""
    out = np.zeros(hole.shape, np.float32)
    for i, (h, s) in enumerate(zip(hole, seeds)):
        z = gaussian_filter(np.random.default_rng(int(s)).standard_normal(h.shape), smooth_px) * h
        out[i] = z / np.sqrt((z[h] ** 2).mean())
    return out


@contextlib.contextmanager
def _full_precision():
    """No TF32 on the GPU: the nudged passes are compared with each other, so tiny rounding differences matter."""
    old = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old


def _hole_weights(m, size):
    """Share of each cell that is hole, at a stage's grid size: (b, 1, size, size)."""
    return F.avg_pool2d(m, m.shape[-1] // size)


@torch.no_grad()
def fill_and_record(net, known, mask, noise, sched, steps=100, moments=(10, 50, 90), nudge=None, h=0.01,
                    batch=256, traj_last=20, amp=None, record_acts=True, keep_maps=False):
    """Fill the holes (mask = 1) of `known`, starting from `noise`, and record the warning signs.

    known, mask, noise: (N, 1, 64, 64); noise may live on the CPU. moments: generation steps (0 = first) at which
    sharpness, attention and activations are recorded. nudge: (N, 1, 64, 64) directions from nudge_directions;
    None skips sharpness. Returns a dict of tensors on the CPU:
      fill (N, 1, 64, 64); traj_all, traj_last: per-pixel variance of the clean-ground guesses (N, 1, 64, 64);
      sharp (N, moments); attn_share (N, layers, moments) and attn_chance (N, layers): the share of the hole's
      attention on known ground, and the share it would get if attention were spread evenly;
      acts (N, moments, channels): the stages' outputs averaged over the hole, stages in STAGES order.
    With keep_maps, also maps_8x8 and maps_16x16 (N, moments, queries, keys): the attention maps, averaged over the
    heads. They are large, so use it only for a few tiles (figures).
    """
    device = known.device
    ts = torch.linspace(sched.T - 1, 0, steps, device=device).round().long()
    moments = list(moments)
    assert all(0 <= i < steps for i in moments)
    stages, layers = stage_modules(net), attention_modules(net)
    captured, recording = {}, [False]

    def hook(j):
        def f(module, inputs, output):
            if recording[0]:
                captured[j] = output
        return f

    handles = [mod.register_forward_hook(hook(j)) for j, mod in enumerate(stages)]
    keys = ["fill", "traj_all", "traj_last", "sharp", "attn_share", "attn_chance", "acts"] + [f"maps_{a}" for a in ATTENTION]
    out = {k: [] for k in keys}
    try:
        for s in range(0, len(known), batch):
            m = mask[s:s + batch]
            kn = known[s:s + batch] * (1 - m)
            b = len(m)
            x = sched.alpha[ts[0]] * kn + sched.sigma[ts[0]] * noise[s:s + batch].to(device)
            u = nudge[s:s + batch].to(device) if nudge is not None else None
            run_all, run_last = _RunningVar(), _RunningVar()
            sharp = torch.full((b, len(moments)), float("nan"))
            share = torch.zeros(b, len(layers), len(moments))
            acts, maps = [], {a: [] for a in ATTENTION}
            for i, t in enumerate(ts):
                tt = t.repeat(b)
                with _autocast(device, amp):
                    eps_hat = net(model_input(x, m, kn), tt).float()
                if i in moments:
                    j = moments.index(i)
                    # 1. activations and attention maps: one extra pass on the same input, which doesn't change the fill
                    recording[0] = True
                    net.keep_attention_maps(True)
                    with _autocast(device, amp):
                        net(model_input(x, m, kn), tt)
                    recording[0] = False
                    net.keep_attention_maps(False)
                    if record_acts:
                        acts.append(torch.cat([
                            ((captured[k].float() * (w := _hole_weights(m, captured[k].shape[-1]))).sum((2, 3))
                             / w.sum((2, 3)).clamp_min(1e-8)) for k in range(len(stages))], dim=1).cpu())
                    for li, layer in enumerate(layers):
                        a = layer.maps.float().mean(1)  # (b, queries, keys), averaged over the heads
                        hf = _hole_weights(m, int(round(a.shape[-1] ** 0.5))).flatten(1)  # hole share of each cell
                        on_known = (a * (1 - hf)[:, None, :]).sum(-1)  # each query's attention on known ground
                        share[:, li, j] = ((on_known * hf).sum(-1) / hf.sum(-1).clamp_min(1e-8)).cpu()
                        if keep_maps:
                            maps[ATTENTION[li]].append(a.cpu())
                        layer.maps = None
                    captured.clear()
                    # 2. sharpness: nudge the noisy ground in the hole both ways and see how far the clean guess moves
                    if u is not None:
                        with _full_precision():
                            x0p = (x + h * u - sched.sigma[t] * net(model_input(x + h * u, m, kn), tt).float()) / sched.alpha[t]
                            x0m = (x - h * u - sched.sigma[t] * net(model_input(x - h * u, m, kn), tt).float()) / sched.alpha[t]
                        slope = (x0p - x0m) / (2 * h)
                        sharp[:, j] = ((slope ** 2 * m).sum((1, 2, 3)) / m.sum((1, 2, 3))).sqrt().cpu()  # u has RMS 1
                # the fill itself, exactly as maplay.diffusion.fill
                x0 = (x - sched.sigma[t] * eps_hat) / sched.alpha[t]
                x0 = (m * x0 + (1 - m) * kn).clamp(-1, 1)
                run_all.add(x0)
                if i >= steps - traj_last:
                    run_last.add(x0)
                if i + 1 < len(ts):
                    eps_c = (x - sched.alpha[t] * x0) / sched.sigma[t]
                    x = sched.alpha[ts[i + 1]] * x0 + sched.sigma[ts[i + 1]] * eps_c
                else:
                    x = x0
            chance = torch.stack([1 - _hole_weights(m, g).flatten(1).mean(-1)
                                  for g in (8, 16)], dim=1).cpu()  # attention spread evenly over all cells
            out["fill"].append(x.cpu())
            out["traj_all"].append(run_all.var().cpu())
            out["traj_last"].append(run_last.var().cpu())
            out["sharp"].append(sharp)
            out["attn_share"].append(share)
            out["attn_chance"].append(chance)
            if record_acts and moments:
                out["acts"].append(torch.stack(acts, dim=1).half())
            if keep_maps and moments:
                for a in ATTENTION:
                    out[f"maps_{a}"].append(torch.stack(maps[a], dim=1))
    finally:
        for hd in handles:
            hd.remove()
        net.keep_attention_maps(False)
    return {k: torch.cat(v) for k, v in out.items() if v}
