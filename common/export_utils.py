"""Static single-frame DP2-S model loading and ONNX export for both backends."""
import argparse
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import onnx
import torch

UPSTREAM = Path("third_party/ml-depth-pro-2")
CHECKPOINT = Path("models/depthpro2-s-bgcc6f8bg3.pt")


def load_model(upstream, checkpoint):
    sys.path[:0] = [str(upstream / "src"), str(upstream)]
    from depth_pro_2 import create_model_and_transforms
    from depth_pro_2.model import PRESETS

    cfg = replace(PRESETS["depthpro2-s"], checkpoint_uri=str(checkpoint), fov_checkpoint_uri=None)
    model, transform = create_model_and_transforms(cfg, device="cpu", precision=torch.float32)
    return model.eval(), transform


def add_model_paths(parser):
    parser.add_argument("--upstream", type=Path, default=UPSTREAM, help="Apple checkout (default: %(default)s)")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT, help="DP2-S weights (default: %(default)s)")


def export_parser(description):
    parser = argparse.ArgumentParser(description=description)
    add_model_paths(parser)
    parser.add_argument("--calib", type=Path, required=True, help="Directory of normalized NCHW .npy frames")
    parser.add_argument("--out", type=Path, required=True)
    return parser


class Calibration:
    """Read one frame at a time, including when a backend needs several passes."""

    def __init__(self, directory):
        self.paths = sorted(directory.glob("*.npy"))
        if not self.paths:
            raise ValueError(f"No calibration frames in {directory}")
        self.sample = self._read(self.paths[0])
        shape = self.sample.shape
        if len(shape) != 4 or shape[:2] != (1, 3) or any(n <= 0 or n % 32 for n in shape[2:]):
            raise ValueError(f"{self.paths[0]}: expected (1,3,H,W) with H,W multiples of 32, got {tuple(shape)}")

    @staticmethod
    def _read(path):
        x = np.load(path, allow_pickle=False)
        if x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError(f"{path}: expected finite float32 values")
        return torch.from_numpy(np.ascontiguousarray(x))

    def __len__(self):
        return len(self.paths)

    def __iter__(self):
        yield self.sample
        for path in self.paths[1:]:
            x = self._read(path)
            if x.shape != self.sample.shape:
                raise ValueError(f"{path}: shape {tuple(x.shape)} differs from {tuple(self.sample.shape)}")
            yield x


def export(model, sample, path):
    torch.onnx.export(
        model.eval(), (sample,), str(path), dynamo=False, opset_version=17,
        input_names=["image"], output_names=["inverse_depth"], do_constant_folding=True,
    )
    onnx.checker.check_model(str(path))
    print(f"Wrote {path}")
