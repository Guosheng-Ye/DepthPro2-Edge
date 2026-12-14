"""Plot two FC1 sweeps from sensitivity.py. Input values are relative depth errors."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np


def plot(data, out):
    x = np.arange(12)
    fig, axes = plt.subplots(2, 1, figsize=(13, 6.7), sharex=True)
    fig.subplots_adjust(left=.09, right=.98, bottom=.12, top=.88, hspace=.5)
    ink, teal, orange = "#152b43", "#007b7f", "#be4e19"
    for ax, key, title, baseline, label in [
        (axes[0], "only_fc1", "Only the indicated FC1 uses INT8", "keep_10_11", "Blocks 10 + 11"),
        (axes[1], "omitted_fc1", "All FC1s except the indicated one use INT8", "all_12", "All 12 blocks"),
    ]:
        y = np.array([data[key][str(i)] * 100 for i in x])
        ref = data[baseline] * 100
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#d9e3ea")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=7, labelsize=12, colors=ink)
        ax.set_title(title, loc="left", color=ink, weight="bold", fontsize=15, pad=14)
        ax.set_xlim(-.6, 11.6)
        ax.set_ylim(0, max(y.max(), ref) * 1.22)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=2))
        ax.bar(x, y, width=.66, color=[teal if i >= 10 else "#37618b" for i in x])
        ax.axhline(ref, color=orange, lw=2, ls="--", label=f"{label}   {ref:.3f}%")
        ax.legend(loc="lower right", bbox_to_anchor=(1, 1), fontsize=13, frameon=False)
    axes[1].set_xticks(x)
    axes[1].set_xlabel("Encoder block   /   median depth deviation from FP32, ONNX Runtime CPU",
                      fontsize=13, color=ink, labelpad=10)
    fig.savefig(out, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plot(json.loads(args.results.read_text()), args.out)
