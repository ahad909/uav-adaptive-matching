"""Development pilot plots from matched trials and serial replays."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from experiments.run_pilot import METHODS

INK = "#142f46"
GRAY = "#536678"
TEAL = "#00786f"
RUST = "#b44b26"
LABELS = ["SIFT", "Lower\nthreshold", "CLAHE", "Gamma", "Sharpen", "Denoise"]
FAMILIES = {"darkness": "Low light", "noise": "Noise", "blur": "Motion blur", "combined": "Combined"}


def condition_plot(summary, path):
    lookup = {(r["kind"], r["severity"], r["method"]): r for r in summary}
    labels = ["Clean"]
    keys = [("clean", "clean")]
    for kind, label in FAMILIES.items():
        for severity in ("mild", "moderate", "severe"):
            keys.append((kind, severity))
            labels.append(f"{label}  ·  {severity}")
    fig, axes = plt.subplots(1, 2, figsize=(14, 8.4))
    fig.subplots_adjust(left=.15, right=.985, top=.77, bottom=.105, wspace=.08)
    fig.text(.035, .93, "Registration under synthetic degradation", fontsize=22,
             color=INK, weight="bold")
    fig.text(.035, .881, "SUIRD v1.0    /    15 development pairs    /    Three motion directions per blur condition",
             fontsize=12, color=GRAY)
    for ax, field, title, color, limit in (
        (axes[0], "success", "Successful registrations (%)", "#00665d", 100),
        (axes[1], "valid_median_px", "Median error for returned models (px)", "#983b14", 3),
    ):
        data = np.array([[lookup[kind, level, m][field] for m in METHODS]
                         for kind, level in keys], dtype=float)
        if field == "success":
            data *= 100
        cmap = LinearSegmentedColormap.from_list("metric", ["#f2f6f8", color])
        cmap.set_bad("#e0e5ea")
        ax.imshow(data, aspect="auto", vmin=0, vmax=limit, cmap=cmap)
        ax.set_xticks(range(len(METHODS)), LABELS)
        ax.set_yticks(range(len(keys)), labels if ax is axes[0] else [])
        ax.xaxis.tick_top()
        ax.tick_params(length=0, pad=6, colors=INK, labelsize=10)
        ax.set_title(title, color=INK, fontsize=13, weight="bold", pad=12, loc="left")
        ax.spines[:].set_visible(False)
        for edge in (.5, 3.5, 6.5, 9.5):
            ax.axhline(edge, color="white", lw=3)
        for (i, j), value in np.ndenumerate(data):
            label = f"{value:.1f}" if field == "success" else f"{value:.2f}"
            ax.text(j, i, label if np.isfinite(value) else "—", fontsize=10, ha="center",
                    va="center", color="white" if value > .6 * limit else INK)
    fig.text(.035, .05, "Success requires 90% of checkpoints within 5 px. Failed estimates count as unsuccessful and have no pixel error.",
             fontsize=10, color=GRAY)
    fig.text(.035, .022, "The right panel shows the median of valid case medians. Darkest shading starts at 3 px. A dash means no model was returned.",
             fontsize=10, color=GRAY)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def tradeoff_plot(summary, timing, path):
    overall = {r["method"]: r for r in summary if r["kind"] == "degraded"}
    speed = {r["method"]: r for r in timing}
    fig, (effect, runtime) = plt.subplots(1, 2, figsize=(12.7, 5.7))
    fig.subplots_adjust(left=.16, right=.965, top=.72, bottom=.2, wspace=.17)
    fig.text(.036, .9, "Success gains and processing time", color=INK, fontsize=21, weight="bold")
    fig.text(.036, .831, "SIFT baselines    /    15 development pairs in 13 scene groups",
             color=GRAY, fontsize=12)
    for ax in (effect, runtime):
        ax.set_ylim(len(METHODS) - .5, -.5)
        ax.set_yticks(range(len(METHODS)))
        ax.tick_params(length=0, pad=7, colors=GRAY)
        ax.grid(axis="x", color="#dce4e9")
        ax.spines[:].set_visible(False)
        for i in range(0, len(METHODS), 2):
            ax.axhspan(i - .5, i + .5, color="#f2f6f9", zorder=-1)
    effect.set_yticklabels([s.replace("\n", " ") for s in LABELS], color=INK)
    runtime.set_yticklabels([])
    effect.set_title("Change vs SIFT (percentage points)", loc="left", pad=12, weight="bold", color=INK)
    runtime.set_title("Serial runtime (ms)", loc="left", pad=12, weight="bold", color=INK)
    effect.axvline(0, color=GRAY, lw=1.1)
    runtime.set_xlim(0, max(r["q75_ms"] for r in timing) * 1.24)
    for i, method in enumerate(METHODS):
        result, times = overall[method], speed[method]
        change = 100 * result["success_delta"]
        color = TEAL if change > 0 else RUST if change < 0 else GRAY
        effect.hlines(i, 100 * result["success_low"], 100 * result["success_high"], color=color, lw=2)
        effect.scatter(change, i, color=color, s=55, zorder=3)
        runtime.hlines(i, times["q25_ms"], times["q75_ms"], color="#436f98", lw=2)
        runtime.scatter(times["median_ms"], i, color="#305c82", s=55, zorder=3)
        runtime.text(times["q75_ms"] + .02 * runtime.get_xlim()[1], i, f"{times['median_ms']:.0f}",
                     color=INK, fontsize=10, va="center")
    fig.text(.035, .081, "Success rates give each degradation family equal weight. Lines show paired 95% scene-group bootstrap intervals.",
             fontsize=10, color=GRAY)
    fig.text(.035, .038, "Runtime shows the median and interquartile range of 15 case medians, three repeats each, including three clean controls.",
             fontsize=10, color=GRAY)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def plot_pilot(summary, timing, output):
    folder = output / "graphs"
    folder.mkdir(exist_ok=True, parents=True)
    condition_plot(summary, folder / "pilot_conditions.png")
    tradeoff_plot(summary, timing, folder / "pilot_tradeoffs.png")
