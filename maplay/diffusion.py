"""Noise schedule and hole filling (as in notebook 02), plus trajectory variance recorded while filling."""
import contextlib

import torch


class NoiseSchedule:
    """Linear betas from 1e-4 to 0.02 over T steps, as in the MNIST notebook: x_t = alpha[t] * x0 + sigma[t] * eps."""

    def __init__(self, device="cpu", T=1000):
        self.T = T
        betas = torch.linspace(1e-4, 0.02, T, device=device)
        alphas_cumprod = torch.cumprod(1 - betas, dim=0)
        self.alpha = alphas_cumprod.sqrt()
        self.sigma = (1 - alphas_cumprod).sqrt()

    def q_sample(self, x0, t, eps):
        """Noise clean tiles x0 to level t (one t per tile)."""
        return self.alpha[t].view(-1, 1, 1, 1) * x0 + self.sigma[t].view(-1, 1, 1, 1) * eps


def model_input(x_t, mask, known):
    """The model's three input channels: noisy tile, mask (1 = hole), known pixels (zeros in the hole)."""
    return torch.cat([x_t, mask, known * (1 - mask)], dim=1)


def _autocast(device, amp):
    amp = device.type == "cuda" if amp is None else amp
    return torch.autocast("cuda", dtype=torch.float16) if amp else contextlib.nullcontext()


class _RunningVar:
    """Per-pixel variance over a sequence of tensors (Welford's method, numerically stable)."""

    def __init__(self):
        self.n, self.mean, self.m2 = 0, None, None

    def add(self, x):
        self.n += 1
        if self.mean is None:
            self.mean, self.m2 = x.clone(), torch.zeros_like(x)
            return
        delta = x - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (x - self.mean)

    def var(self):
        return self.m2 / max(self.n - 1, 1)  # sample variance, like torch.var


@torch.no_grad()
def fill(net, known, mask, sched, steps=100, batch=256, generator=None, traj_last=None, amp=None):
    """Fill the holes (mask = 1) of `known` with deterministic DDIM; pixels outside the holes are kept exactly.

    Each step, the model's estimate of the clean tile x0 is overwritten with the true pixels outside the hole,
    and the next noisy tile is built from that estimate.

    With traj_last set, also returns two per-pixel trajectory variances of the x0 estimates: over all steps,
    and over the last `traj_last` steps. Returns fills, or (fills, var_all, var_last).
    """
    device = known.device
    ts = torch.linspace(sched.T - 1, 0, steps, device=device).round().long()
    out, var_all, var_last = [], [], []
    for s in range(0, len(known), batch):
        m = mask[s:s + batch]
        kn = known[s:s + batch] * (1 - m)
        noise = torch.randn(kn.shape, generator=generator).to(device)
        x = sched.alpha[ts[0]] * kn + sched.sigma[ts[0]] * noise
        run_all, run_last = _RunningVar(), _RunningVar()
        for i, t in enumerate(ts):
            with _autocast(device, amp):
                eps_hat = net(model_input(x, m, kn), t.repeat(len(x))).float()
            x0 = (x - sched.sigma[t] * eps_hat) / sched.alpha[t]
            x0 = (m * x0 + (1 - m) * kn).clamp(-1, 1)  # keep the true pixels outside the hole
            if traj_last is not None:
                run_all.add(x0)
                if i >= steps - traj_last:
                    run_last.add(x0)
            if i + 1 < len(ts):
                eps_c = (x - sched.alpha[t] * x0) / sched.sigma[t]  # noise consistent with that x0
                x = sched.alpha[ts[i + 1]] * x0 + sched.sigma[ts[i + 1]] * eps_c
            else:
                x = x0
        out.append(x)
        if traj_last is not None:
            var_all.append(run_all.var())
            var_last.append(run_last.var())
    if traj_last is None:
        return torch.cat(out)
    return torch.cat(out), torch.cat(var_all), torch.cat(var_last)
