"""Backward warping and temporal integration (Eqs. 15 and 26–31)."""

import torch
import torch.nn.functional as F

from ._precision import promote
from .trajectory import trajectory


def coordinates(image):
    h, w = image.shape[-2:]
    return torch.meshgrid(
        *(
            torch.linspace(-1, 1, k, device=image.device, dtype=image.dtype)
            for k in (h, w)
        ),
        indexing="ij",
    )


def render(sharp, global_p, local_p=None, weights=None, n=15):
    """Return the synthesized image, total flow and optional local flow.

    sharp is [B, 3, H, W], global_p is [B, 9]. For local motion, pass
    local_p [B, K-1, 7] and weights [B, K, H, W] including the background.
    """
    if (local_p is None) != (weights is None):
        raise ValueError("Pass local parameters and mixing weights together")
    if weights is not None and local_p.size(1) != weights.size(1) - 1:
        raise ValueError("Omit the stationary background from local parameters")
    h, w = sharp.shape[-2:]
    if min(h, w) < 2:
        raise ValueError("Image dimensions must be at least two pixels")
    sharp, global_p = promote(sharp), promote(global_p)
    y, x = coordinates(sharp)
    x, y = x * ((w - 1) / 2), y * ((h - 1) / 2)
    t = torch.linspace(0, 1, n, device=sharp.device, dtype=sharp.dtype)
    phi = global_p[:, 7:8] * t + 0.5 * global_p[:, 8:9] * t.square()
    phi = (phi - phi[:, n // 2 : n // 2 + 1])[:, :, None, None]
    c, s = phi.cos() - 1, phi.sin()
    flow = (
        torch.stack((c * x - s * y, s * x + c * y), dim=2)
        + trajectory(global_p, n)[..., None, None]
    )
    residual = None
    if weights is not None:
        with torch.autocast(device_type=sharp.device.type, enabled=False):
            residual = torch.einsum(
                "bktd,bkhw->btdhw", trajectory(local_p, n), promote(weights[:, 1:])
            )
        flow = flow + residual
    base = torch.stack((x, y), -1)
    scale = sharp.new_tensor([2 / (w - 1), 2 / (h - 1)])
    result = 0
    for offset in flow.unbind(1):
        grid = (base + offset.movedim(1, -1)) * scale
        result = result + F.grid_sample(
            sharp, grid, mode="bilinear", padding_mode="border", align_corners=True
        )
    return (result / n).clamp(0, 1), flow, residual
