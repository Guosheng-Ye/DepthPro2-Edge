"""Plot measured token ranges and the INT16 rounding proxy from layernorm_study.py."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


def plot(data, out):
    rows = list(data["layers"].values())
    x = np.arange(len(rows))
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(13, 6.4), sharex=True)
    fig.subplots_adjust(left=.08, right=.975, bottom=.13, top=.88, hspace=.45)
    ink, orange, teal = "#152b43", "#be4e19", "#007b7f"
    for ax in (top, bottom):
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#d9e3ea")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=7, labelsize=12, colors=ink)
        ax.set_xlim(-.65, len(rows) - .35)
        for i in range(0, len(rows), 4):
            ax.axvspan(i - .5, i + 1.5, color="#eff4f8", zorder=-1)
    top.set_title("Token amplitude  /  log scale", loc="left", fontsize=16, color=ink, weight="bold", pad=14)
    for name, label, color in [("prefix_peak", "Prefix maximum", orange),
                               ("typical_patch_peak", "Median patch peak", teal)]:
        top.semilogy(x, [r[name] for r in rows], "o-", label=label, color=color, lw=2.5, ms=5)
    top.set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    bottom.set_title("Rounded to zero  /  INT16 proxy", loc="left", fontsize=16, color=ink, weight="bold", pad=14)
    for name, label, color, dx in [("zero_before", "Original", orange, -.2),
                                  ("zero_scaled", "Scaled by token", teal, .2)]:
        bottom.bar(x + dx, [r[name] * 100 for r in rows], width=.38, color=color, label=label)
    bottom.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    bottom.set_xticks(x[::2] + .5, [str(i) for i in range(len(rows) // 2)])
    bottom.set_xlabel("Encoder block   /   Norm 1 then Norm 2", fontsize=13, color=ink, labelpad=10)
    for ax in (top, bottom):
        ax.legend(ncol=2, frameon=False, loc="lower right", bbox_to_anchor=(1, 1), fontsize=13)
    fig.savefig(out, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    plot(json.loads(args.results.read_text()), args.out)
