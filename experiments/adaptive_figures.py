"""Development-only plot of paired success and independent checkpoint error."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from experiments.pilot_figures import GRAY, INK, RUST, TEAL


def plot(data, rows, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.8), gridspec_kw={"width_ratios": [1, 1.3]})
    fig.subplots_adjust(left=.155, right=.97, top=.75, bottom=.24, wspace=.38)
    fig.text(.035, .905, "GF-AFM in grouped development validation", weight="bold", fontsize=21, color=INK)
    fig.text(.035, .84, "SUIRD v1.0   /   15 pairs   /   13 scene groups   /   360 degraded inputs",
             color=GRAY, fontsize=12)
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=GRAY, pad=7)
        ax.set_axisbelow(True)
    diffs = [r for r in rows if r["mode"] == "oof" and r["kind"] == "degraded"
             and r["method"] != "adaptive"]
    left.set_title("GF-AFM minus comparator", loc="left", fontsize=13, color=INK, weight="bold", pad=10)
    left.axvline(0, color=GRAY, lw=1)
    left.grid(axis="x", color="#e2eaef")
    for i, row in enumerate(diffs):
        lo, mid, hi = (100 * row[k] for k in ("low", "adaptive_delta", "high"))
        left.plot([lo, hi], [i, i], color=TEAL, lw=3, solid_capstyle="round")
        left.scatter(mid, i, s=80, color=TEAL, edgecolors="white", zorder=3)
        left.text(mid, i - .19, f"{mid:+.2f}", ha="center", color=INK, weight="bold")
    left.set_yticks(range(3), ["Standard SIFT", "Lower-threshold SIFT", "Exhaustive"])
    left.set_ylim(2.5, -.55)
    left.set_xlim(-2.4, 10)
    left.set_xlabel("Balanced success difference (percentage points)", color=INK, labelpad=9)
    valid = [d["adaptive"] for k, d in data.items() if k[1] != "clean" and d["adaptive"]["winner"]]
    x = np.array([float(r["confidence"]) for r in valid])
    y = np.array([float(r["p90_px"]) for r in valid])
    right.set_title(f"Confidence and checkpoint error   ·   ρ = {spearmanr(x, y).statistic:.2f}",
                    loc="left", fontsize=13, color=INK, weight="bold", pad=10)
    right.set_yscale("log")
    right.minorticks_off()
    right.set_yticks([.5, 1, 2, 5, 10, 20, 50], [".5", "1", "2", "5", "10", "20", "50"])
    right.grid(axis="y", color="#e2eaef")
    right.axhline(5, color=RUST, ls="--", lw=1.3)
    right.scatter(x, y, c=np.where(y > 5, RUST, TEAL), s=23, alpha=.7, linewidths=0)
    right.set_ylabel("90th percentile error (px, log scale)", color=INK)
    right.set_xlabel("Selected geometric confidence", color=INK, labelpad=9)
    fig.text(.035, .05, "Intervals use 10,000 paired scene-group draws.  "
             f"Each dot represents one of {len(valid)} returned transforms.  Orange marks errors above 5 px.",
             fontsize=10, color=GRAY)
    path.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
