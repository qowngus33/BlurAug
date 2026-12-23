# BlurAug

**Trajectory-Aware Differentiable Blur Augmentation for Image Deblurring**  
ICLR 2027 · Korea University

[Paper on OpenReview](https://openreview.net/forum?id=JKleuAE2gx) · [Trajectory comparisons](https://qowngus33.github.io/assets/figures/iclr-4.png) · [Deblurring results](https://qowngus33.github.io/assets/figures/iclr-3.png)

Juhyun Bae<sup>†</sup>, Sejin Park<sup>†</sup>, Seung-Won Jung<sup>*</sup>  
<sup>†</sup> Equal contribution · <sup>*</sup> Corresponding author

BlurAug learns how to change the motion behind a blurry image. It estimates camera and local object trajectories from an aligned blur–sharp pair, perturbs those trajectories, and renders a new blurry image from the same sharp reference. At inference time, only the deblurring model is needed.

[Quick start](#quick-start) · [Method](#method) · [Training examples](#training-examples) · [MIMO-UNet+ inference](#inference) · [Citation](#citation)

This repository provides a **reference implementation** of the core method. It includes two runnable training examples and a single-image inference script. The full experimental pipeline, datasets, backbone implementations and pretrained reblurring weights are outside the scope of this release.

## Quick start

Use Python 3.10+ and a current PyTorch build for your device. Run the commands from the repository root.

```sh
python -m pip install -r requirements.txt
```

Render horizontal motion blur on a synthetic white line. This example needs only PyTorch and the local `bluraug` package.

```python
import torch
from bluraug import render

sharp = torch.zeros(1, 3, 64, 64)
sharp[:, :, :, 32] = 1

# Speed, direction (x, y), acceleration, curve, S-curve, turn time,
# angular velocity and angular acceleration.
motion = torch.tensor([[14.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0]])
blur, flow, _ = render(sharp, motion)
print(blur.shape)  # torch.Size([1, 3, 64, 64])
```

The horizontal sampling offset runs from −7 to +7 pixels relative to the exposure midpoint. The renderer averages 15 samples and preserves the input size.

### Verify the render

The input line is at column 32. With this constant horizontal speed, the output spreads its intensity equally across columns 25 through 39. Run these checks immediately after the example above:

```python
assert blur.shape == sharp.shape
assert flow.shape == (1, 15, 2, 64, 64)
torch.testing.assert_close(flow[0, :, 0, 32, 32], torch.arange(-7., 8.))
torch.testing.assert_close(flow[:, :, 1], torch.zeros_like(flow[:, :, 1]))
torch.testing.assert_close(
    blur[0, 0, 32, 25:40], torch.full((15,), 1 / 15), atol=1e-6, rtol=0
)
```

For your own trajectories, choose an odd sample count `n >= 3` so the middle sample represents the exposure midpoint. The returned flow has shape `[B, n, 2, H, W]` with horizontal and vertical offsets in pixels. The third return value is `None` for global motion alone.

## Method

| Component | What it does |
|---|---|
| [Trajectory model](bluraug/trajectory.py) | Integrates forward, curve and S-curve velocities over normalized exposure time. |
| [Motion prediction](bluraug/reblur.py) | Estimates global motion, local trajectories and spatial mixing weights from backbone features. |
| [Differentiable renderer](bluraug/renderer.py) | Combines global rotation and translation with local displacement, warps the sharp image and averages the samples. |
| [Augmentor](bluraug/augmentor.py) | Predicts bounded changes to the trajectories while preserving initial speeds, spatial weights and the stationary background component. |
| [Objectives](bluraug/losses.py) | Implements reblurring regularization and the Augmentor objective, including perturbation magnitude and diversity. |

## Training examples

```sh
python -m examples.pretrain_reblur
python -m examples.train_deblur
```

Both examples run independently on synthetic RGB pairs and write no checkpoints. The deblurring demo uses a randomly initialized motion estimator and a single batch to illustrate the update order. It does not load weights from the pretraining demo.

1. **[Estimate motion](examples/pretrain_reblur.py).** Train the global trajectory first, then enable local motion and optimize both branches. Supply a backbone that takes the concatenated blur, sharp image and absolute difference (9 channels). It should return a feature map and full-resolution mixing logits. Set `ReblurNet(backbone, channels=...)` to the feature width. The paper uses 128 feature channels and four logits per pixel, including the stationary background.
2. **[Train a deblurring model](examples/train_deblur.py).** Freeze a pretrained motion estimator with `motion.eval().requires_grad_(False)`. Call `augmentor.estimate(motion, pairs)` once over the entire training split using aligned `(blur, sharp)` batches on the model device. Then pass your restoration model, batch-mean reconstruction loss and optimizers to `deblur_step`. For a multi-scale model, the loss should handle all output scales.

Images use floating-point RGB tensors of shape `[B, 3, H, W]` in [0, 1]. Use at least two pairs for an Augmentor update. The paper uses 5,000 initial deblurring steps and updates the Augmentor every four steps thereafter. The demo sets `warmup=0` to show the first alternating update immediately.

During the Augmentor update, gradients flow through the frozen deblurring model to the synthesized image. Training-mode BatchNorm layers use batch statistics without updating their running estimates. The subsequent deblurring update tracks statistics as usual. Dropout retains its original mode.

**Numerical precision.** Use float32 inputs and model weights for the reference examples. With mixed precision, the code promotes sensitive trajectory, pooling and loss calculations to at least float32 because the paper's stability constant (`1e-8`) rounds to zero in float16.

The reference renderer uses trapezoidal integration on [0, 1] with midpoint alignment. The examples illustrate the method and do not reproduce the full training runs reported in the paper.

## Inference

| Deblurring model | Training data | Download |
|---|---|---|
| MIMO-UNet+ with BlurAug | GoPro | Pending |

If you have compatible deblurring weights, use the official [MIMO-UNet](https://github.com/chosj95/MIMO-UNet) implementation alongside this repository. No motion estimator or Augmentor is needed.

```sh
git clone https://github.com/chosj95/MIMO-UNet.git ../MIMO-UNet
python inference.py --mimo-root ../MIMO-UNet \
  --model /path/to/model.pth \
  --input blurred.png --output results/restored.png
```

Use a trusted local checkout and a MIMO-UNet+ state dict with 20 residual blocks per stage. The script loads `models/MIMOUNet.py` and its sibling `layers.py` directly from `--mimo-root` in a private namespace. It checks the weights strictly, uses CUDA when available and preserves the image dimensions. Pass `--device cpu` for CPU inference.

## Citation

```bibtex
@inproceedings{bae2027trajectory,
  title     = {Trajectory-Aware Differentiable Blur Augmentation for Image Deblurring},
  author    = {Bae, Juhyun and Park, Sejin and Jung, Seung-Won},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```

## Acknowledgments

The paper uses [NAFNet](https://github.com/megvii-research/NAFNet) for motion estimation and evaluates [MIMO-UNet+](https://github.com/chosj95/MIMO-UNet) as a deblurring backbone. The reference modules accept user-supplied networks.
