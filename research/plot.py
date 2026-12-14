"""Render one matched frame using a single physical depth scale for every panel."""
import argparse
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .score import meters
else:
    from score import meters

MODELS = {
    "bpu": "S100P  /  BPU INT16",
    "hbm": "OE x86  /  INT16 HBM simulation",
    "float": "Orin Nano  /  FP16 mixed",
    "selective": "Orin Nano  /  INT8 FC1 10 + 11",
    "fc1_qdq": "Orin Nano  /  INT8 FC1 0–11",
}


def prediction_files(root, name, models=None):
    selected = models or [k for k in MODELS if (root / k / f"{name}.bin").is_file()]
    if not selected:
        raise ValueError(f"No predictions for frame {name} under {root}. Expected folders: {', '.join(MODELS)}")
    return [(MODELS[k], root / k / f"{name}.bin") for k in selected]


def plot(data, reference, predictions, frame, out, models=None):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    name = f"{frame:06d}"
    rgb = cv2.imread(str(data / "rgb" / f"{name}.png"))
    sensor = cv2.imread(str(data / "depth" / f"{name}.png"), cv2.IMREAD_UNCHANGED)
    panels = [("RGB input", cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)),
              ("Kinect  /  registered depth", sensor / 5000),
              ("PyTorch  /  FP32", meters(reference / f"{name}.ref"))]
    for title, path in prediction_files(predictions, name, models):
        panels.append((title, meters(path)))

    columns = 2 if len(panels) == 4 else 3
    rows = (len(panels) + columns - 1) // columns
    height = 8.5 + (rows - 2) * 3.7825
    scale = 8.5 / height
    fig = plt.figure(figsize=(16 * columns / 3, height), facecolor="#101d2d")
    cmap = plt.get_cmap("turbo_r").copy()
    cmap.set_bad("#303f50")
    for i, (title, values) in enumerate(panels):
        row, col = divmod(i, columns)
        count = min(columns, len(panels) - row * columns)
        left = (0.018 + (col + (columns - count) / 2) * 0.325) * 3 / columns
        bottom = (0.115 + 0.445 * (rows - 1 - row)) * scale
        ax = fig.add_axes([left, bottom, 0.314 * 3 / columns, 3.14 / height])
        if i:
            im = ax.imshow(np.ma.masked_less_equal(values, 0), cmap=cmap, vmin=0.5, vmax=4.5,
                           interpolation="nearest")
        else:
            ax.imshow(values, interpolation="nearest")
        ax.set_axis_off()
        fig.text(left, bottom + 0.387 * scale, title, color="#f4f8fc", fontsize=16, weight="bold")
    bar = fig.colorbar(im, cax=fig.add_axes([0.2, 0.063 * scale, 0.55, 0.018 * scale] if columns == 2
                                           else [0.184, 0.063 * scale, 0.63, 0.018 * scale]),
                       orientation="horizontal", ticks=np.arange(0.5, 4.6, 0.5))
    bar.ax.tick_params(colors="#eff6fc", labelsize=13, length=0, pad=6)
    bar.outline.set_visible(False)
    fig.text(0.018, 0.055 * scale, "Depth  /  meters", color="#eff6fc", fontsize=15, weight="bold")
    fig.text(0.982, 0.055 * scale, "Gray = no return", ha="right", color="#c4cedb", fontsize=14)
    fig.savefig(out, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--frame", type=int, default=14)
    parser.add_argument("--models", nargs="+", choices=MODELS, help="Default: all available predictions")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plot(args.data, args.reference, args.predictions, args.frame, args.out, args.models)
