"""Export residual-scaled DP2-S and optional FC1 INT8 Q/DQ for TensorRT."""
from itertools import islice
from pathlib import Path
import sys

import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from export_utils import Calibration, export, export_parser, load_model


class QuantFC1(nn.Module):
    """Fold channel scaling into LayerNorm and fc1, then quantize both MatMul inputs."""

    def __init__(self, norm, fc, amax):
        super().__init__()
        wmax = fc.weight.abs().amax(dim=0).clamp_min(1e-6)
        s = (amax.clamp_min(1e-6) / wmax).sqrt()
        norm.weight.div_(s)
        norm.bias.div_(s)
        self.weight = nn.Parameter(fc.weight * s, requires_grad=False)
        self.bias = fc.bias
        self.input_scale = float((amax / s).max().clamp_min(1e-8)) / 127
        self.register_buffer("scales", self.weight.abs().amax(dim=1).clamp_min(1e-8) / 127)
        self.register_buffer("zeros", torch.zeros(fc.out_features, dtype=torch.int32))

    def forward(self, x):
        x = torch.fake_quantize_per_tensor_affine(x, self.input_scale, 0, -128, 127)
        w = torch.fake_quantize_per_channel_affine(self.weight, self.scales, self.zeros, 0, -128, 127)
        return F.linear(x, w, self.bias)


def quantize_fc1(model, frames):
    peaks = {}

    def observe(layer, args):
        x = args[0].abs().flatten(0, -2).amax(dim=0)
        peaks[layer] = torch.maximum(peaks[layer], x) if layer in peaks else x

    blocks = model.encoder.blocks
    hooks = [block.mlp.fc1.register_forward_pre_hook(observe) for block in blocks]
    try:
        for x in frames:
            model(x)
    finally:
        for hook in hooks:
            hook.remove()
    for block in blocks:
        fc = block.mlp.fc1
        block.mlp.fc1 = QuantFC1(block.norm2, fc, peaks[fc])


@torch.no_grad()
def main():
    parser = export_parser(__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--float-only", action="store_true",
                      help="Estimate residual peak on all supplied frames and skip FC1 quantization")
    mode.add_argument("--keep", type=int, nargs="+", choices=range(12), metavar="BLOCK",
                      help="Also export a selective Q/DQ graph for these zero-based block IDs")
    args = parser.parse_args()
    frames = Calibration(args.calib)
    model, _ = load_model(args.upstream, args.checkpoint)
    from demo.export.fp16 import divide_residual_stream, fitting_divisor, residual_peak

    def observe_residuals():
        for x in frames if args.float_only else islice(frames, 4):
            model(x)

    peak = residual_peak(model.encoder, observe_residuals)
    divisor = fitting_divisor(peak, 64)
    divide_residual_stream(model, divisor)
    print(f"{len(frames)} frames, {tuple(frames.sample.shape)}, residual divisor {divisor:g}")
    args.out.mkdir(parents=True, exist_ok=True)
    export(model, frames.sample, args.out / "dp2s_float.onnx")
    if args.float_only:
        return
    quantize_fc1(model, frames)
    full = args.out / "dp2s_fc1_qdq.onnx"
    export(model, frames.sample, full)
    if args.keep:
        from select_fc1 import save_selected
        save_selected(full, args.out / "dp2s_selective.onnx", args.keep)


if __name__ == "__main__":
    main()
