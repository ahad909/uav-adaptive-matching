"""Paired component contrasts and one-parameter sensitivity curves."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from experiments.ablation import CORE
from experiments.pilot_figures import GRAY, INK, TEAL, RUST

LABELS = ("Full GF-AFM", "Fixed order", "No coverage term", "No count term", "No early stop")


def plot(summary, specs, path):
    rows = {r["variant"]: r for r in summary if r["kind"] == "degraded"}
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.6))
    fig.subplots_adjust(left=.144, right=.969, top=.825, bottom=.13, wspace=.37, hspace=.55)
    fig.text(.035, .926, "Which parts of GF-AFM matter?", color=INK, weight="bold", fontsize=22)
    fig.text(.035, .875, "Exploratory test analysis   /   35 pairs in 32 scene groups   /   840 degraded inputs",
             color=GRAY, fontsize=12)
    for ax in axes.flat:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors=GRAY)
        ax.set_axisbelow(True)

    left, right = axes[0]
    for ax, title in [(left, "Change in balanced success (percentage points)"),
                      (right, "Mean attempts per input")]:
        ax.set_title(title, loc="left", weight="bold", color=INK, pad=12, fontsize=13)
        ax.grid(axis="x", color="#dfe8ed")
    left.axvline(0, color=GRAY, lw=1)
    left.set_yticks(range(4), LABELS[1:], color=INK)
    left.set_ylim(3.5, -.57)
    left.set_xlim(-1.8, 1.)
    for i, name in enumerate(CORE[1:]):
        r = rows[name]
        lo, mid, hi = (100 * r[k] for k in ("low", "delta", "high"))
        left.plot([lo, hi], [i, i], color="#567995", lw=3, solid_capstyle="round")
        left.scatter(mid, i, color=INK, s=58, edgecolors="white", zorder=3)
        left.text(mid, i - .16, f"{mid:+.2f}", color=INK, ha="center", weight="bold")
    right.set_yticks(range(5), LABELS, color=INK)
    right.set_ylim(4.5, -.5)
    right.set_xlim(0, 3.4)
    for i, name in enumerate(CORE):
        value = rows[name]["attempts"]
        right.barh(i, value, color=TEAL if not i else "#7894a9", height=.52)
        right.text(value + .06, i, f"{value:.2f}", color=INK, va="center")

    for ax, prefix, attr, title in (
        (axes[1, 0], "retries_", "retries", "Retry limit at a 0.60 threshold"),
        (axes[1, 1], "threshold_", "threshold", "Stopping threshold with two retries")):
        names = sorted([n for n in rows if n == "full" or n.startswith(prefix)],
                       key=lambda n: getattr(specs[n].policy, attr))
        x = [rows[n]["attempts"] for n in names]
        y = [100 * rows[n]["success"] for n in names]
        ax.set_title(title, loc="left", weight="bold", color=INK, pad=12, fontsize=13)
        ax.set_xlabel("Mean attempts per input", color=INK, labelpad=9)
        ax.set_ylabel("Balanced success", color=INK, labelpad=8)
        ax.grid(axis="y", color="#dfe8ed")
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.set_ylim(71.5, 77.9)
        ax.set_yticks(range(72, 78))
        ax.margins(x=.09)
        ax.plot(x, y, lw=2, color="#7894a9")
        for i, name in enumerate(names):
            value = getattr(specs[name].policy, attr)
            label = str(value) if attr == "retries" else f"{value:.2f}"
            color = RUST if name == "full" else INK
            ax.scatter(x[i], y[i], color=color, edgecolors="white", s=95 if name == "full" else 60, zorder=3)
            offset = (-12, -16) if attr == "threshold" and i == 0 else (0, 10)
            ax.annotate(label, (x[i], y[i]), xytext=offset, textcoords="offset points",
                        ha="center", weight="bold", color=color)
    fig.text(.035, .038, "Intervals use 10,000 paired scene-group resamples against full GF-AFM.  "
             "Orange points show the frozen settings.  Lower plots share the same success scale.",
             color=GRAY, fontsize=10)
    path.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(path, dpi=135)
    plt.close(fig)
