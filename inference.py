"""Restore one image using a local checkout of the official MIMO-UNet repository."""

import argparse
import importlib.util
import sys
from pathlib import Path
from uuid import uuid4

import torch
import torch.nn.functional as F
from PIL import Image


def build_mimo(repo):
    """Resolve the official relative .layers import inside the selected checkout."""
    folder = repo.resolve() / "models"
    if not all((folder / f).is_file() for f in ("MIMOUNet.py", "layers.py")):
        raise FileNotFoundError(
            "Set --mimo-root to the official MIMO-UNet repository root"
        )
    name = f"_bluraug_mimo_{uuid4().hex}"
    spec = importlib.util.spec_from_file_location(
        name, folder / "MIMOUNet.py", submodule_search_locations=[str(folder)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        return module.MIMOUNetPlus(num_res=20)
    finally:
        sys.modules.pop(f"{name}.layers", None)
        sys.modules.pop(name, None)


def load_model(repo, checkpoint, device):
    model = build_mimo(repo)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    for key in ("model", "state_dict", "model_state_dict", "params"):
        if key in state:
            state = state[key]
            break
    model.load_state_dict(
        {k.removeprefix("module."): v for k, v in state.items()}, strict=True
    )
    return model.to(device).eval()


@torch.inference_mode()
def restore(model, image, device):
    rgb = image.convert("RGB")
    w, h = rgb.size
    x = torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8)
    x = (
        x.view(h, w, 3).permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.float32)
        / 255
    )
    x = F.pad(x, (0, -w % 4, 0, -h % 4), mode="replicate")
    pred = model(x)[-1][0, :, :h, :w].clamp(0, 1)
    pixels = pred.mul(255).round().byte().permute(1, 2, 0).contiguous().cpu()
    return Image.frombytes("RGB", (w, h), pixels.numpy().tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mimo-root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    if args.output.resolve() in {args.input.resolve(), args.model.resolve()}:
        parser.error("Choose a separate output file")
    model = load_model(args.mimo_root, args.model, args.device)
    with Image.open(args.input) as image:
        result = restore(model, image, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.save(args.output)


if __name__ == "__main__":
    main()
