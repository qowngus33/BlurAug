"""Motion prediction heads for an external feature extractor (Appendix A.3)."""

import torch
from torch import nn

from ._precision import promote, region_pool
from .renderer import coordinates
from .trajectory import physical


def moments(weights):
    weights = promote(weights)
    y, x = coordinates(weights)
    prob = weights / (weights.sum((-1, -2), keepdim=True) + 1e-8)

    def avg(z):
        return (prob * z).sum((-1, -2), keepdim=True)

    mx, my = avg(x), avg(y)
    dx, dy = x - mx, y - my
    return torch.cat(
        (mx, my, avg(dx * dx), avg(dy * dy), avg(dx * dy)), dim=-1
    ).squeeze(-2)


class ReblurNet(nn.Module):
    """The backbone takes 9 channels and returns (features, full-resolution logits)."""

    def __init__(self, backbone, channels=128):
        super().__init__()
        self.backbone = backbone
        self.pose_mlp = nn.Sequential(
            nn.Linear(channels, 128), nn.ReLU(), nn.Linear(128, 9)
        )
        self.basis_mlp = nn.Sequential(
            nn.Linear(channels + 5, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 7),
        )
        with torch.no_grad():
            for head in (self.pose_mlp, self.basis_mlp):
                head[-1].bias.zero_()
                head[-1].bias[1] = 1
                head[-1].weight.mul_(0.01)

    def forward(self, blur, sharp, pose_only=False):
        inp = torch.cat((blur, sharp, (blur - sharp).abs()), 1)
        feat, logits = self.backbone(inp)
        global_p = physical(
            self.pose_mlp(
                promote(feat).mean((-1, -2)).to(self.pose_mlp[0].weight.dtype)
            )
        )
        if pose_only:
            return global_p, None, None
        if logits.shape[-2:] != sharp.shape[-2:] or logits.size(1) < 2:
            raise ValueError(
                "Expected full-resolution logits including a background channel"
            )
        weights = (promote(logits) / 0.5).softmax(1)
        local = weights[:, 1:]
        pooled = region_pool(feat, local)
        inputs = torch.cat((pooled, moments(local)), -1)
        local_p = physical(self.basis_mlp(inputs.to(self.basis_mlp[0].weight.dtype)))
        return global_p, local_p, weights
