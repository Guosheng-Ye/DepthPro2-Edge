"""Quantize or bypass one FC1 at a time. This experiment uses ONNX Runtime CPU."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch

from select_fc1 import select_blocks


def sweep(path, evaluation, stride=6):
    paths = sorted(evaluation.glob("*.png"))[::stride]
    if not paths:
        raise ValueError("Expected paired .png and .ref files")
    samples = []
    for image in paths:
        rgb = cv2.cvtColor(cv2.imread(str(image)), cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(rgb).permute(2, 0, 1).contiguous().float().div_(255.)
        x.sub_(torch.tensor([.485, .456, .406])[:, None, None])
        x.div_(torch.tensor([.229, .224, .225])[:, None, None])
        ref = np.fromfile(image.with_suffix(".ref"), dtype="<f4").reshape(rgb.shape[:2])
        samples.append((x[None].numpy(), ref))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    all_blocks = set(range(12))

    def evaluate(keep):
        graph = select_blocks(onnx.load(path), keep)
        session = ort.InferenceSession(graph.SerializeToString(), opts, providers=["CPUExecutionProvider"])
        errors = []
        for x, ref in samples:
            pred = session.run(["inverse_depth"], {"image": x})[0][0, 0]
            # Same focal factor cancels in Z_pred / Z_ref.
            mask = ref > 0
            errors.append(np.median(np.abs(ref[mask] / np.maximum(pred[mask], 1e-9) - 1)))
        return float(np.median(errors))

    return {"runtime": f"ONNX Runtime {ort.__version__} CPU", "frames": [p.stem for p in paths],
            "all_12": evaluate(all_blocks), "keep_10_11": evaluate({10, 11}),
            "omitted_fc1": {str(i): evaluate(all_blocks - {i}) for i in range(12)},
            "only_fc1": {str(i): evaluate({i}) for i in range(12)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(sweep(args.onnx, args.evaluation), indent=2, allow_nan=False) + "\n")
