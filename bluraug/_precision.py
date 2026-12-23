"""Keep small denominators and spatial reductions in at least float32."""

import torch
import torch.nn.functional as F


def promote(x):
    # The paper's epsilon (1e-8) rounds to zero in float16.
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def region_pool(features, weights):
    with torch.autocast(device_type=features.device.type, enabled=False):
        small = F.interpolate(
            promote(weights),
            size=features.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        prob = small / (small.sum((-1, -2), keepdim=True) + 1e-8)
        return torch.einsum("bkhw,bchw->bkc", prob, promote(features))
