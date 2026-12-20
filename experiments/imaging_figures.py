"""Development-only image examples and plots of the unenhanced image indicators."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.image_degradation import conditions, degrade
from src.preprocessing import CANDIDATES, enhance

INK = "#142f46"
GRAY = "#536678"
STYLES = {
    "blur": ("Motion blur", "#16766f", "o"),
    "darkness": ("Low light", "#395baf", "s"),
    "noise": ("Gaussian noise", "#c15220", "D"),
    "combined": ("Combined", "#873e88", "^"),
}


def plot_indicators(summary, output):
    raw = {(r["kind"], r["severity"]): r for r in summary if r["candidate"] == "identity"}
    levels = [severity for kind, severity in raw if kind == "blur"]
    metrics = [
        ("mean_intensity", "Mean intensity"),
        ("contrast", "Intensity standard deviation"),
        ("laplacian_variance", "Laplacian variance  ·  log scale"),
        ("noise_estimate", "Estimated noise σ"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.1))
    fig.subplots_adjust(left=.09, right=.96, top=.78, bottom=.10, hspace=.49, wspace=.26)
    fig.text(.055, .925, "How image degradation changes the quality indicators",
             fontsize=19, weight="bold", color=INK)
    fig.text(.055, .88, f"SUIRD v1.0   /   {summary[0]['pairs']} development pairs   /   "
             "Mean across sensed frames before enhancement", color=GRAY, fontsize=11)
    for ax, (metric, title) in zip(axes.flat, metrics, strict=True):
        for kind, (label, color, marker) in STYLES.items():
            values = [raw["clean", "clean"][metric]] + [raw[kind, level][metric] for level in levels]
            ax.plot(values, color=color, label=label, marker=marker, markersize=6,
                    linewidth=2, markeredgecolor="white", markeredgewidth=.6)
        ax.set_xticks(range(len(levels) + 1), ["Clean"] + [s.title() for s in levels])
        if metric == "laplacian_variance":
            ax.set_yscale("log")
        ax.spines[:].set_visible(False)
        ax.set_title(title, loc="left", color=INK, weight="bold", fontsize=12, pad=10)
        ax.tick_params(which="both", length=0, pad=6, colors=GRAY)
        ax.grid(axis="y", color="#dce5ea")
        ax.set_axisbelow(True)
        ax.margins(x=.055, y=.1)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.045, .868),
               ncol=4, frameon=False, fontsize=10)
    fig.text(.055, .025, "Each pair contributes equally. Blur directions are averaged within each pair.",
             color=GRAY, fontsize=10)
    folder = output / "graphs"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / "quality_indicators.png", dpi=150)
    plt.close(fig)


def image_grid(rows, columns, heading, subtitle, path):
    fig, axes = plt.subplots(len(rows), len(columns), figsize=(len(columns) * 2.7 + 1.45, 9.7))
    fig.subplots_adjust(left=.125, right=.985, top=.845, bottom=.025, wspace=.025, hspace=.035)
    fig.text(.025, .94, heading, color=INK, weight="bold", fontsize=19)
    fig.text(.025, .90, subtitle, color=GRAY, fontsize=11)
    for i, (kind, frames) in enumerate(rows.items()):
        for j, frame in enumerate(frames):
            ax = axes[i, j]
            ax.imshow(frame, interpolation="nearest")
            ax.axis("off")
            if i == 0:
                ax.set_title(columns[j], color=INK, fontsize=12, weight="bold", pad=8)
            if j == 0:
                ax.text(-.045, .5, STYLES[kind][0].replace(" ", "\n"), transform=ax.transAxes,
                        ha="right", va="center", color=INK, fontsize=11, weight="bold")
    fig.savefig(path, dpi=145)
    plt.close(fig)


def plot_examples(image, pair_id, config, settings, output):
    folder = output / "imaging_examples"
    folder.mkdir(parents=True, exist_ok=True)
    angle = config["angles_deg"][0]
    samples = {(case.kind, case.severity): degrade(image, case, seed=config["seed"], pair_id=pair_id)
               for case in conditions(config) if case.angle_deg in (None, angle)}
    levels = list(config["levels"])
    rows = {kind: [image] + [samples[kind, level] for level in levels] for kind in STYLES}
    subtitle = f"SUIRD pair {pair_id}   /   Sensed frame   /   Motion direction {angle}°"
    image_grid(rows, ["Clean"] + [s.title() for s in levels], "Controlled degradation", subtitle,
               folder / "degradation_grid.png")

    level = "moderate" if "moderate" in levels else levels[len(levels) // 2]
    height, width = image.shape[:2]
    region = (slice(height // 4, 3 * height // 4), slice(width // 4, 3 * width // 4))
    rows = {kind: [enhance(samples[kind, level], method, settings)[region] for method in CANDIDATES]
            for kind in STYLES}
    image_grid(rows, ["Input", "CLAHE", "Gamma", "Unsharp mask", "Denoise"],
               f"Fixed enhancements under {level} degradation",
               subtitle + "   /   Center crops after full-frame processing",
               folder / "enhancement_grid.png")
