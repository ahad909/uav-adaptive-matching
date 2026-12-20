"""Local pixel examples and an aggregate plot for the clean development run."""

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as effects

INK = "#152f44"
GRAY = "#536678"
COLORS = {"SIFT": "#007c74", "ORB": "#bd501e"}


def registration_views(images, homography):
    source, target = images
    height, width = target.shape[:2]
    size = (width, height)
    warped = cv2.warpPerspective(source, homography, size)
    support = cv2.warpPerspective(np.ones(source.shape[:2], np.uint8), homography, size,
                                  flags=cv2.INTER_NEAREST).astype(bool)
    y, x = np.indices((height, width))
    tiles = ((x // 64 + y // 64) % 2 == 0) & support
    checker = np.where(tiles[..., None], warped, target)
    blend = cv2.addWeighted(warped, .5, target, .5, 0)
    blend[~support] = target[~support]
    return blend, checker


def plot_example(images, result, row, output):
    rng = np.random.default_rng(867)
    canvas = np.hstack(images)
    offset = [images[0].shape[1], 0]
    stem = f"clean_{row['pair']}_{row['method'].lower()}"
    folder = output / "matched_images"
    folder.mkdir(exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(11, 14))
    fig.subplots_adjust(top=.93, bottom=.01, hspace=.13, left=.015, right=.985)
    title = f"Pair {row['pair']}   /   {row['method']}   /   {row['category']}"
    fig.suptitle(title, fontsize=18, weight="bold", color=INK, y=.98)
    for axis in axes:
        axis.imshow(canvas)
        axis.axis("off")
    for i, points in enumerate((result.keypoints1, result.keypoints2)):
        sample = rng.choice(len(points), size=min(180, len(points)), replace=False)
        xy = points[sample] + np.array(offset) * i
        axes[0].scatter(*xy.T, facecolors="#63ffe2", edgecolors=INK, linewidths=.5, s=10)
    axes[0].set_title(f"Detected locations   ·   {row['keypoints1']} left, {row['keypoints2']} right"
                      "   ·   up to 180 shown per frame", loc="left", color=INK)
    for axis, indices, label, color in (
        (axes[1], np.arange(len(result.source)), "Tentative matches", "#ffc163"),
        (axes[2], np.flatnonzero(result.inliers), "RANSAC inliers", "#5bffcf"),
    ):
        sample = rng.choice(indices, size=min(len(indices), 18), replace=False)
        for i in sample:
            points = np.array([result.source[i], result.target[i] + offset])
            line, = axis.plot(*points.T, color=color, linewidth=1, marker="o", markersize=3)
            line.set_path_effects([effects.Stroke(linewidth=2.5, foreground="#0b2033bb"),
                                   effects.Normal()])
        axis.set_title(f"{label}   ·   {len(sample)} shown out of {len(indices)}", loc="left", color=INK)
    fig.savefig(folder / f"{stem}.png", dpi=130)
    plt.close(fig)

    folder = output / "registered_images"
    folder.mkdir(exist_ok=True)
    path = folder / f"{stem}.png"
    if result.homography is None:
        path.unlink(missing_ok=True)
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.9))
    fig.subplots_adjust(left=.02, right=.98, top=.84, bottom=.09, wspace=.025)
    fig.suptitle(title, fontsize=17, weight="bold", color=INK, y=.98)
    for ax, image, label in zip(axes, registration_views(images, result.homography),
                                ("Equal blend", "Alternating 64 px tiles"), strict=True):
        ax.imshow(image)
        ax.set_title(label, loc="left", color=INK, fontsize=12)
        ax.axis("off")
    fig.text(.02, .025, f"Reference outside overlap     /     Median checkpoint error {row['median_px']:.2f} px"
             f"     /     {row['within_5px']:.1%} within 5 px", color=GRAY)
    fig.savefig(path, dpi=135)
    plt.close(fig)


def plot_comparison(rows, output):
    folder = output / "graphs"
    folder.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 7))
    fig.subplots_adjust(left=.09, right=.94, top=.79, bottom=.11, wspace=.19)
    fig.text(.05, .925, "Registration on clean UAV pairs", color=INK, weight="bold", fontsize=21)
    fig.text(.05, .872, "SUIRD v1.0    /    Development split    /    Each row compares the same two frames",
             color=GRAY, fontsize=11)
    methods = {method: [r for r in rows if r["method"] == method] for method in COLORS}
    y = np.arange(len(methods["SIFT"]))
    for ax, metric, title in zip(axes, ("within_5px", "runtime_ms"),
                                 ("Checkpoints within 5 px (%)", "Median runtime (ms)"), strict=True):
        factor = 100 if metric == "within_5px" else 1
        values = {m: [r[metric] * factor for r in data] for m, data in methods.items()}
        for i in y[::2]:
            ax.axhspan(i - .5, i + .5, color="#eff4f7", zorder=-1)
        # Offset the symbols so equal checkpoint scores remain visible.
        for i in y:
            ax.plot([values["SIFT"][i], values["ORB"][i]], [i - .16, i + .16],
                    color="#91a4b1", lw=1.25)
        for m, marker, offset in (("SIFT", "o", -.16), ("ORB", "D", .16)):
            ax.scatter(values[m], y + offset, color=COLORS[m], marker=marker, s=38, edgecolor="white",
                       linewidth=.65, label=m, zorder=3)
        ax.set_yticks(y, [r["pair"] for r in methods["SIFT"]])
        ax.set_ylim(len(y) - .5, -.5)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=GRAY, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dde5ea")
        ax.set_title(title, loc="left", color=INK, pad=12, fontsize=12, weight="bold")
    axes[0].set_ylabel("Pair ID", color=INK, labelpad=10)
    axes[0].set_xlim(-2, 102)
    axes[0].axvline(90, color=GRAY, linewidth=.9, linestyle="--")
    axes[1].set_xlim(left=0)
    axes[1].legend(loc="upper right", bbox_to_anchor=(1, 1.27), ncol=2, frameon=False)
    fig.text(.05, .025, "Dashed line marks the 90% success threshold. A failed estimate scores 0%.",
             color=GRAY, fontsize=10)
    fig.savefig(folder / "clean_comparison.png", dpi=155)
    plt.close(fig)
