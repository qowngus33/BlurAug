"""Reblurring and augmentation objectives (Eqs. 33–45)."""

import torch
import torch.nn.functional as F

from ._precision import promote


def augmentor_loss(reconstruction, dg, dl):
    dg, dl = promote(dg), promote(dl)
    magnitude = dg.square().mean() + dl.square().mean()
    return -reconstruction + 1e-4 * magnitude - diversity(dg, dl)


def diversity(dg, dl):
    if len(dg) < 2:
        raise ValueError("Diversity requires at least two samples")
    delta = torch.cat((promote(dg), promote(dl).flatten(1)), dim=1)
    u = F.normalize(delta, dim=1, eps=1e-8)
    return (u - u.mean(0)).square().sum(1).mean()


def reblur_loss(syn, target, flow, residual, weights):
    flow = promote(flow)
    loss = F.l1_loss(promote(syn), promote(target))
    loss += 1e-3 * (flow.diff(dim=-1).abs().mean() + flow.diff(dim=-2).abs().mean())
    loss += 1e-4 * flow.diff(n=2, dim=1).abs().mean()
    if weights is not None:
        weights, residual = promote(weights), promote(residual)
        entropy = -(weights * weights.clamp_min(1e-8).log()).sum(1).mean()
        loss += 1e-3 * residual.abs().mean() + 1e-5 * entropy
    return loss
