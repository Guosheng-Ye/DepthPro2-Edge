"""Render one matched frame using a single physical depth scale for every panel."""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from score import meters


def plot(data, reference, predictions, frame, out):
    name = f"{frame:06d}"
    rgb = cv2.imread(str(data / "rgb" / f"{name}.png"))
    sensor = cv2.imread(str(data / "depth" / f"{name}.png"), cv2.IMREAD_UNCHANGED)
    panels = [("RGB input", cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)),
              ("Kinect  /  registered depth", sensor / 5000),
              ("PyTorch  /  FP32", meters(reference / f"{name}.ref"))]
    for title, run in [("S100P  /  BPU INT16", "bpu"), ("Orin Nano  /  FP16 mixed", "float"),
                       ("Orin Nano  /  INT8 FC1 10 + 11", "selective")]:
        panels.append((title, meters(predictions / run / f"{name}.bin")))

    fig = plt.figure(figsize=(16, 8.5), facecolor="#101d2d")
    cmap = plt.get_cmap("turbo_r").copy()
    cmap.set_bad("#303f50")
    for i, (title, values) in enumerate(panels):
        row, col = divmod(i, 3)
        left, bottom = 0.018 + col * 0.325, 0.56 - 0.445 * row
        ax = fig.add_axes([left, bottom, 0.314, 0.314 * 10 / 8.5])
        if i:
            im = ax.imshow(np.ma.masked_less_equal(values, 0), cmap=cmap, vmin=0.5, vmax=4.5,
                           interpolation="nearest")
        else:
            ax.imshow(values, interpolation="nearest")
        ax.set_axis_off()
        fig.text(left, bottom + 0.387, title, color="#f4f8fc", fontsize=16, weight="bold")
    bar = fig.colorbar(im, cax=fig.add_axes([0.184, 0.063, 0.63, 0.018]),
                       orientation="horizontal", ticks=np.arange(0.5, 4.6, 0.5))
    bar.ax.tick_params(colors="#eff6fc", labelsize=13, length=0, pad=6)
    bar.outline.set_visible(False)
    fig.text(0.018, 0.055, "Depth  /  meters", color="#eff6fc", fontsize=15, weight="bold")
    fig.text(0.982, 0.055, "Gray = no return", ha="right", color="#c4cedb", fontsize=14)
    fig.savefig(out, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--frame", type=int, default=14)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plot(args.data, args.reference, args.predictions, args.frame, args.out)
