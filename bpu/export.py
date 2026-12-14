"""Prepare a DP2-S scaled-LayerNorm ONNX and INT16 hb_compile inputs for S100P."""
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from export_utils import Calibration, export, export_parser, load_model


class TokenScaledLN(nn.Module):
    """Bound each token before squaring and rescale epsilon to preserve LayerNorm."""

    def __init__(self, ln):
        super().__init__()
        self.ln = ln

    def forward(self, x):
        m = x.abs().amax(-1, keepdim=True).clamp_min(1e-6)
        y = x / m
        d = y - y.mean(-1, keepdim=True)
        y = d * torch.rsqrt((d * d).mean(-1, keepdim=True) + self.ln.eps / (m * m))
        return y * self.ln.weight + self.ln.bias


def scale_layernorms(model):
    for b in model.encoder.blocks:
        b.norm1, b.norm2 = TokenScaledLN(b.norm1), TokenScaledLN(b.norm2)


@torch.no_grad()
def main():
    args = export_parser(__doc__).parse_args()
    frames = Calibration(args.calib)
    sample = frames.sample
    h, w = sample.shape[-2:]
    args.out.mkdir(parents=True, exist_ok=True)
    folder = args.out / "calib"
    if folder.exists() and any(folder.iterdir()):
        raise ValueError("Use a fresh --out directory to avoid stale hb_compile calibration frames")
    folder.mkdir(exist_ok=True)
    model, _ = load_model(args.upstream, args.checkpoint)
    original = model(sample)
    scale_layernorms(model)
    diff = (model(sample) - original).abs().max() / original.abs().max().clamp_min(1e-8)
    print(f"Scaled LN first-frame relative max error: {float(diff):.3g}")
    name = f"depthpro2-s_{h}x{w}"
    export(model, sample, args.out / f"{name}.onnx")
    for i, frame in enumerate(frames):
        np.save(folder / f"{i:03d}.npy", frame.numpy())
    template = Path(__file__).with_name("config.yaml.in").read_text()
    (args.out / "config.yaml").write_text(template.replace("@MODEL@", name))
    print(f"Prepared {len(frames)} calibration frames for nash-m INT16 in {args.out}")


if __name__ == "__main__":
    main()
