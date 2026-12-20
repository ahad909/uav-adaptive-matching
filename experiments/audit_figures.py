"""Figures for inspecting annotations and geometric model suitability."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
import numpy as np

from src.dataset_loader import load_pair

INK = "#142f46"
TEAL = "#00796c"
RUST = "#bc4622"
GRAY = "#536678"


def plot_labels(files, folder):
    pair = load_pair(files)
    rng = np.random.default_rng(867 + files.number)
    canvas = np.hstack([pair.image1, pair.image2])
    offset = np.array([pair.image1.shape[1], 0])
    fig, axes = plt.subplots(2, 1, figsize=(12, 10.7))
    fig.subplots_adjust(top=.89, bottom=.025, left=.025, right=.975, hspace=.19)
    fig.text(.025, .956, f"Pair {files.number}   /   {files.category}", fontsize=19,
             weight="bold", color=INK)
    fig.text(.025, .928, "SUIRD v1.0    •    Sensed frame on the left, reference on the right"
             "    •    Up to 8 sampled rows per label", color=GRAY, fontsize=11)
    for ax, label, name, color in zip(axes, (True, False), ("Correct", "Incorrect"),
                                       ("#55ffcb", "#ffae54")):
        ax.imshow(canvas)
        rows = np.flatnonzero(pair.correct == label)
        selected = rng.choice(rows, min(8, len(rows)), replace=False)
        for index in selected:
            xy = np.array([pair.point1[index], pair.point2[index] + offset])
            line, = ax.plot(*xy.T, color=color, linewidth=1.15, marker="o", markersize=5,
                            markeredgecolor=INK, markeredgewidth=.8)
            line.set_path_effects([effects.Stroke(linewidth=2.8, foreground="#0a1a2acc"),
                                   effects.Normal()])
        ax.set_title(f"{name}   ·   {len(rows):,} of {len(pair.correct):,} labelled matches",
                     loc="left", fontsize=12, color=INK, weight="bold", pad=7)
        ax.axis("off")
    fig.savefig(folder / f"pair_{files.number}_labels.png", dpi=145)
    plt.close(fig)


def plot_geometry(pairs, path):
    ordered = sorted(pairs, key=lambda p: p["p90_px"], reverse=True)
    fig, (ax, share) = plt.subplots(1, 2, figsize=(12, 13), width_ratios=[2.2, 1])
    fig.subplots_adjust(left=.09, right=.94, top=.89, bottom=.065, wspace=.16)
    fig.text(.04, .958, "How well does one homography fit each scene?",
             color=INK, fontsize=20, weight="bold")
    fig.text(.04, .932, "SUIRD v1.0    /    Five-fold diagnostic on manually accepted matches"
             "    /    Each row represents one image pair", color=GRAY, fontsize=11)
    y = np.arange(len(ordered))
    median = [p["median_px"] for p in ordered]
    tail = [p["p90_px"] for p in ordered]
    pct = np.array([p["within_3px"] for p in ordered]) * 100
    for axis in (ax, share):
        axis.set_ylim(len(y) - .5, -.5)
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, labelsize=9, colors=GRAY, pad=6)
        axis.grid(axis="x", color="#dfe7eb")
        axis.set_axisbelow(True)
        for i in range(0, len(y), 2):
            axis.axhspan(i - .5, i + .5, color="#f2f6f9", zorder=-1)
    ax.set_yticks(y, [p["pair"] for p in ordered])
    ax.set_xscale("log")
    ax.set_xlim(.1, 1000)
    ax.set_xticks([.1, .3, 1, 3, 10, 30, 100, 300, 1000],
                  [".1", ".3", "1", "3", "10", "30", "100", "300", "1,000"])
    ax.minorticks_off()
    ax.hlines(y, median, tail, color="#96aebb", lw=1.7)
    ax.scatter(median, y, s=26, color=TEAL, label="Median", zorder=3)
    ax.scatter(tail, y, s=25, marker="D", color=RUST, label="90th percentile", zorder=3)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.005), ncol=2, frameon=False, borderaxespad=0)
    ax.set_xlabel("Forward transfer error in pixels (log scale)", color=INK, labelpad=9)
    ax.set_ylabel("Pair ID", color=INK, labelpad=9)
    share.set_yticks([])
    share.set_title("Checkpoints within 3 px", fontsize=12, color=INK, pad=12)
    share.set_xlim(0, 119)
    share.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    share.barh(y, pct, height=.46, color="#36698c")
    for i, value in enumerate(pct):
        share.text(118, i, f"{value:.1f}%", ha="right", va="center", fontsize=8.5, color=INK)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_conventions(frames, path):
    fig, ax = plt.subplots(figsize=(10, 4.7))
    fig.subplots_adjust(left=.215, right=.95, top=.75, bottom=.16)
    fig.text(.04, .885, "Which coordinates align with the image features?",
             color=INK, fontsize=18, weight="bold")
    fig.text(.04, .815, "Each dot shows one frame’s median distance to the nearest detected SIFT location.",
             color=GRAY, fontsize=11)
    keys = ["xy_px", "minus_one_px", "yx_px", "other_frame_px"]
    rng = np.random.default_rng(867)
    for i, key in enumerate(keys):
        distances = [f[key] for f in frames]
        color = TEAL if i == 0 else "#537695"
        ax.scatter(distances, i + rng.uniform(-.18, .18, len(frames)),
                   s=13, color=color, alpha=.5, edgecolor="none")
        ax.plot(np.median(distances), i, "D", markersize=7, color=INK, markeredgecolor="white")
    ax.set_yticks(range(4), ["Stored (x, y)", "Subtract 1 on both axes",
                            "Swap x and y", "Use opposite image"])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xticks([.02, .05, .1, .2, .5, 1, 2, 5, 10, 20, 50, 100, 200],
                  [".02", ".05", ".1", ".2", ".5", "1", "2", "5", "10", "20", "50", "100", "200"])
    ax.minorticks_off()
    ax.set_xlabel("Distance in pixels (log scale)    •    Diamonds mark the median across frames", labelpad=10)
    ax.grid(axis="x", color="#dfe7eb")
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=INK, pad=7)
    ax.spines[:].set_visible(False)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def make_figures(files, pairs, frames, output):
    graphs = output / "graphs"
    examples = output / "matched_images"
    graphs.mkdir(parents=True, exist_ok=True)
    examples.mkdir(parents=True, exist_ok=True)
    plot_geometry(pairs, graphs / "homography_audit.png")
    plot_conventions(frames, graphs / "coordinate_audit.png")
    for item in files:
        if item.number in (1, 12, 17, 55, 61):
            plot_labels(item, examples)
