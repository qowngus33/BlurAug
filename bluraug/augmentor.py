"""Appendix A.4. Only the three moving local components receive tokens."""

import torch
from torch import nn

from ._precision import promote, region_pool
from .renderer import render


def perturb(p, delta, std, ratio):
    p = promote(p)
    q = p + ratio * promote(std) * promote(delta)
    return torch.cat((p[..., :1], q[..., 1:6], q[..., 6:7].clamp(0, 1), q[..., 7:]), -1)


class Augmentor(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("sigma_g", torch.zeros(9))
        self.register_buffer("sigma_l", torch.zeros(7))
        self.register_buffer("calibrated", torch.tensor(False))
        self.image = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, 2, 1),
            nn.ReLU(),
        )
        self.region = nn.Sequential(
            nn.Conv2d(1, 32, 3, 4, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, 4, 1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, 2, 1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.global_proj = nn.Sequential(nn.Linear(9 + 128 + 64, 128), nn.ReLU())
        self.local_proj = nn.Sequential(nn.Linear(7 + 128 + 64, 128), nn.ReLU())
        self.shared = nn.Sequential(
            nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU()
        )
        self.global_head = nn.Sequential(nn.Linear(128, 9), nn.Tanh())
        self.local_head = nn.Sequential(nn.Linear(128, 7), nn.Tanh())

    @torch.no_grad()
    def estimate(self, motion, pairs):
        """Estimate fixed scales once from batches of (blur, sharp) on the model device."""
        gs, ls = [], []
        for blur, sharp in pairs:
            g, local_params, _ = motion(blur, sharp)
            gs.append(promote(g).cpu())
            ls.append(promote(local_params).flatten(0, 1).cpu())
        if sum(len(g) for g in gs) < 2:
            raise ValueError("Estimate scales on at least two training pairs")
        self.sigma_g.copy_(torch.cat(gs).std(0, correction=0))
        self.sigma_l.copy_(torch.cat(ls).std(0, correction=0))
        self.calibrated.fill_(True)

    def forward(self, sharp, g, local_params, w):
        if not self.calibrated:
            raise RuntimeError(
                "Call estimate() on the training split before augmentation"
            )
        b, k, h, width = w.shape
        feat = self.image(sharp)
        dtype = self.region[0].weight.dtype
        region = self.region(w.reshape(b * k, 1, h, width).to(dtype)).reshape(b, k, 64)
        context = (promote(region) * promote(w).mean((-1, -2)).unsqueeze(-1)).sum(1)
        pooled = region_pool(feat, w[:, 1:])
        gt = self.global_proj(
            torch.cat((g, promote(feat).mean((-1, -2)), context), -1).to(dtype)
        )
        lt = self.local_proj(
            torch.cat((local_params, pooled, region[:, 1:]), -1).to(dtype)
        )

        def mask(d):
            return torch.cat((torch.zeros_like(d[..., :1]), d[..., 1:]), -1)

        dg = mask(self.global_head(self.shared(gt)))
        dl = mask(self.local_head(self.shared(lt)))
        image = render(
            sharp,
            perturb(g, dg, self.sigma_g, 1.0),
            perturb(local_params, dl, self.sigma_l, 0.3),
            w,
        )[0]
        return image, dg, dl
