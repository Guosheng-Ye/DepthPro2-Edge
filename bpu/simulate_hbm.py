"""Execute a compiled HBM on the x86 simulator in the OE CPU image."""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("inputs", type=Path, help="Normalized NCHW .npy frames")
    parser.add_argument("output", type=Path)
    parser.add_argument("--first", action="store_true", help="Simulate just the first frame")
    args = parser.parse_args()
    frames = sorted(args.inputs.glob("*.npy"))
    if not frames:
        parser.error(f"No .npy inputs in {args.inputs}. Prepare the evaluation tensors first.")
    if args.first:
        frames = frames[:1]

    from horizon_tc_ui.hb_runtime import HBRuntime

    args.output.mkdir(parents=True, exist_ok=True)
    runtime = HBRuntime(str(args.model))
    for path in frames:
        start = monotonic()
        x = np.load(path, allow_pickle=False)
        y = np.asarray(runtime.run(None, {runtime.input_names[0]: x})[0])
        if y.shape != (1, 1, *x.shape[-2:]) or y.dtype != np.float32 or not np.isfinite(y).all():
            raise ValueError(f"Unexpected result for {path.name} ({y.shape}, {y.dtype})")
        y.astype("<f4", copy=False).tofile(args.output / f"{path.stem}.bin")
        print(f"{path.stem}  {monotonic()-start:.2f} s  range {y.min():.6g} .. {y.max():.6g}", flush=True)


if __name__ == "__main__":
    main()
