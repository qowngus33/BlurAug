"""One alternating update, independent of the restoration architecture."""

import torch
from torch import nn

from bluraug import Augmentor, ReblurNet, augmentor_loss

from .pretrain_reblur import DemoBackbone


def deblur_step(
    blur,
    sharp,
    *,
    motion,
    augmentor,
    deblur,
    criterion,
    aug_opt,
    deblur_opt,
    step,
    warmup=5000,
):
    """Use the number of completed deblurring updates as step. The loss must be a batch mean."""
    deblur_opt.zero_grad(set_to_none=True)
    if step >= warmup:
        with torch.no_grad():
            params = motion(blur, sharp)

        if (step - warmup) % 4 == 0:
            # Keep gradients through the restoration model to the synthesized input.
            trainable = [p for p in deblur.parameters() if p.requires_grad]
            # Use batch statistics without counting the Augmentor pass twice.
            bn_types = (
                nn.BatchNorm1d,
                nn.BatchNorm2d,
                nn.BatchNorm3d,
                nn.SyncBatchNorm,
            )
            tracked = [
                m
                for m in deblur.modules()
                if isinstance(m, bn_types) and m.training and m.track_running_stats
            ]
            try:
                for p in trainable:
                    p.requires_grad_(False)
                for layer in tracked:
                    layer.track_running_stats = False
                aug_opt.zero_grad(set_to_none=True)
                image, dg, dl = augmentor(sharp, *params)
                reconstruction = criterion(deblur(image), sharp)
                augmentor_loss(reconstruction, dg, dl).backward()
                aug_opt.step()
            finally:
                for layer in tracked:
                    layer.track_running_stats = True
                for p in trainable:
                    p.requires_grad_(True)

        # Re-render with the latest parameters, outside the augmentation graph.
        with torch.no_grad():
            image, _, _ = augmentor(sharp, *params)
        blur = torch.cat((blur, image))
        sharp = torch.cat((sharp, sharp))

    loss = criterion(deblur(blur), sharp)
    loss.backward()
    deblur_opt.step()
    return loss.detach()


if __name__ == "__main__":
    torch.manual_seed(0)
    sharp = torch.rand(4, 3, 32, 32)
    blur = nn.functional.avg_pool2d(sharp, 3, stride=1, padding=1)
    # For training, use a pretrained motion model and all pairs from the training split.
    motion = ReblurNet(DemoBackbone(), channels=32).eval().requires_grad_(False)
    augmentor = Augmentor()
    augmentor.estimate(motion, [(blur, sharp)])
    deblur = nn.Conv2d(3, 3, 3, padding=1)
    loss = deblur_step(
        blur,
        sharp,
        motion=motion,
        augmentor=augmentor,
        deblur=deblur,
        criterion=nn.L1Loss(),
        aug_opt=torch.optim.AdamW(augmentor.parameters(), lr=5e-4),
        deblur_opt=torch.optim.Adam(deblur.parameters(), lr=1e-4),
        step=0,
        warmup=0,
    )
    print("Deblurring", loss.item())
