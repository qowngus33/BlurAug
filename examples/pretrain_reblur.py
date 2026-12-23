"""One global and one joint update on synthetic pairs."""

import torch
from torch import nn

from bluraug import ReblurNet, reblur_loss, render


class DemoBackbone(nn.Module):
    """Small stand-in for the paper's motion backbone. Returns features and logits."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(9, 32, 3, padding=1), nn.ReLU())
        self.logits = nn.Conv2d(32, 4, 1)

    def forward(self, x):
        features = self.features(x)
        return features, self.logits(features)


def reblur_step(motion, optimizer, blur, sharp, *, pose_only):
    optimizer.zero_grad(set_to_none=True)
    global_p, local_p, weights = motion(blur, sharp, pose_only=pose_only)
    image, flow, residual = render(sharp, global_p, local_p, weights)
    loss = reblur_loss(image, blur, flow, residual, weights)
    loss.backward()
    optimizer.step()
    return loss.detach()


if __name__ == "__main__":
    torch.manual_seed(0)
    motion = ReblurNet(DemoBackbone(), channels=32)
    sharp = torch.rand(4, 3, 32, 32)
    blur = torch.nn.functional.avg_pool2d(sharp, 3, stride=1, padding=1)
    for pose_only in (True, False):
        optimizer = torch.optim.AdamW(
            motion.parameters(),
            lr=1e-3 if pose_only else 5e-4,
            betas=(0.9, 0.9),
            weight_decay=1e-3,
        )
        loss = reblur_step(motion, optimizer, blur, sharp, pose_only=pose_only)
        print("Global" if pose_only else "Joint", loss.item())
