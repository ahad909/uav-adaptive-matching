"""Plot held-out paired success differences separately from live timing."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.pilot_figures import GRAY, INK, TEAL, RUST
from experiments.run_heldout import ALL

LABELS = ("SIFT", "ORB", "Lower-threshold SIFT", "CLAHE", "Gamma", "Sharpen",
          "Denoise", "SIFT + MAGSAC", "Exhaustive", "GF-AFM")


def plot(rows, timings, path):
    results = {r["method"]: r for r in rows if r["kind"] == "degraded"}
    times = {r["method"]: r["mean_ms"] for r in timings}
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 7.4), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.subplots_adjust(left=.17, right=.976, top=.78, bottom=.15, wspace=.18)
    fig.text(.038, .91, "Registration on held-out UAV scenes", color=INK, weight="bold", fontsize=22)
    fig.text(.038, .852, "SUIRD v1.0   /   35 test pairs in 32 scene groups   /   840 degraded inputs",
             color=GRAY, fontsize=12)
    for ax in (left, right):
        ax.set_ylim(len(ALL) - .5, -.5)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=7, colors=GRAY)
        ax.grid(axis="x", color="#dce5eb")
        ax.axhspan(len(ALL)-1.45, len(ALL)-.55, color="#e6f4ef", zorder=-2)
    left.set_yticks(range(len(ALL)), LABELS, color=INK, fontsize=11)
    right.set_yticks([])
    left.set_title("GF-AFM minus each method (percentage points)", fontsize=13,
                   color=INK, weight="bold", loc="left", pad=14)
    right.set_title("Mean registration time (ms)", fontsize=13, color=INK, weight="bold", loc="left", pad=14)
    left.axvline(0, color=GRAY, lw=1)
    widths = [times[m] for m in ALL]
    right.barh(range(len(ALL)), widths, color=[TEAL if m == "adaptive" else "#7894a9" for m in ALL],
               height=.48)
    right.set_xlim(0, 1.22 * max(widths))
    for i, method in enumerate(ALL):
        right.text(times[method] + .02 * max(widths), i, f"{times[method]:,.0f}", va="center", color=INK)
        r = results[method]
        lo, mid, hi = [100 * r[f] for f in ("delta_low", "adaptive_delta", "delta_high")]
        color = TEAL if mid >= 0 else RUST
        if method == "adaptive":
            left.text(.5, i, f"Reference   ·   {100 * r['success']:.2f}% balanced success",
                      transform=left.get_yaxis_transform(), va="center", ha="center", color=INK, weight="bold",
                      bbox=dict(facecolor="#e6f4ef", edgecolor="none", pad=2))
            continue
        left.plot([lo, hi], [i, i], color=color, lw=3, solid_capstyle="round")
        left.scatter(mid, i, color=color, s=64, edgecolors="white", zorder=3)
    left.margins(x=.08)
    fig.text(.038, .045, "Left   95% paired intervals from 10,000 group resamples. Positive values favor GF-AFM."
             "       Right   15 sampled inputs, three trials each.", color=GRAY, fontsize=10)
    path.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
