"""Study token ranges and a simple symmetric INT16 proxy before HBM compilation."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from export import load_model, scale_layernorms


def rounded_zero(x, prefix):
    squared = (x - x.mean(dim=-1, keepdim=True)).square()
    # One step for the complete tensor. Only count patch-token elements.
    step = squared.amax() / 32767
    return float((squared[:, prefix:] <= step / 2).float().mean())


def measure(x, prefix):
    peak = x.abs().amax(dim=-1, keepdim=True)
    return dict(prefix_peak=float(peak[:, :prefix].max()),
                typical_patch_peak=float(peak[:, prefix:].median()),
                zero_before=rounded_zero(x, prefix),
                zero_scaled=rounded_zero(x / peak.clamp_min(1e-6), prefix))


@torch.no_grad()
def study(model, transform, images):
    paths = sorted(images.glob("*.png"))[::6]
    if not paths:
        raise ValueError("Expected prepared RGB PNGs")
    frames = [transform(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB))[None] for p in paths]
    n = model.encoder.num_prefix_tokens
    stats, hooks = {}, []
    for i, block in enumerate(model.encoder.blocks):
        for j, norm in enumerate((block.norm1, block.norm2), 1):
            rows = stats[f"{i}.{j}"] = []
            hooks.append(norm.register_forward_pre_hook(
                lambda module, inputs, rows=rows: rows.append(measure(inputs[0], n))))
    originals = [model(x) for x in frames]
    for hook in hooks:
        hook.remove()
    scale_layernorms(model)
    errors = [float((model(x) - ref).abs().max() / ref.abs().max()) for x, ref in zip(frames, originals)]
    return {"frames": [p.stem for p in paths], "prefix_tokens": n,
            "fp32_relative_max_error": max(errors),
            "layers": {k: {key: float(np.median([r[key] for r in rows])) for key in rows[0]}
                       for k, rows in stats.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = study(*load_model(args.upstream, args.checkpoint), args.images)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
