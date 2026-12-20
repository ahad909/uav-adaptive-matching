"""Phase 1 diagnostics. No registration benchmark uses these annotation fits."""

import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from src.dataset_loader import DEFAULT_ROOT, discover_pairs, load_pair
from src.geometry import forward_errors, hull_fraction
from experiments.audit_figures import make_figures

CATEGORY_COUNTS = {"Extreme": 23, "HorizontalRotation": 10, "Mixture": 9, "VerticalRotation": 8}
SEED = 867
FOLDS = 5
RANSAC_PX = 3.0


def coordinate_checks(pair):
    """Probe competing conventions against independently redetected SIFT locations."""
    detector = cv2.SIFT_create(contrastThreshold=0.01)
    trees = []
    for image in (pair.image1, pair.image2):
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        keys = detector.detect(gray, None)
        if not keys:
            raise ValueError("No SIFT locations available for the coordinate check")
        trees.append(cKDTree([key.pt for key in keys]))

    rows = []
    sides = [(pair.image1, pair.point1), (pair.image2, pair.point2)]
    for side, (image, points) in enumerate(sides):
        tree = trees[side]
        height, width = image.shape[:2]
        xy_distances = tree.query(points)[0]
        rows.append({
            "side": side + 1,
            "xy_px": np.median(xy_distances),
            "near_sift_fraction": np.mean(xy_distances <= 0.5),
            "minus_one_px": np.median(tree.query(points - 1)[0]),
            "yx_px": np.median(tree.query(points[:, ::-1])[0]),
            "other_frame_px": np.median(trees[1 - side].query(points)[0]),
            "yx_outside": int((points[:, ::-1] >= [width, height]).any(axis=1).sum()),
        })
    return rows


def grouped_folds(target, seed):
    # A reference location may occur in multiple manually accepted rows.
    unique, group = np.unique(target, axis=0, return_inverse=True)
    order = np.random.default_rng(seed).permutation(len(unique))
    return order[group] % FOLDS


def fit_reference(source, target):
    homography, _ = cv2.findHomography(
        source, target, cv2.RANSAC, RANSAC_PX, maxIters=5000, confidence=0.995,
    )
    if homography is None or not np.isfinite(homography).all():
        return None
    if np.linalg.matrix_rank(homography) < 3:
        return None
    return homography


def held_out_errors(source, target, seed):
    """Each labelled checkpoint is scored once, outside its own fitting fold."""
    fold = grouped_folds(target, seed)
    errors = np.full(len(source), np.inf)
    failures = 0
    for k in range(FOLDS):
        test = fold == k
        train = ~test
        if not test.any() or train.sum() < 4:
            failures += 1
            continue
        homography = fit_reference(source[train], target[train])
        if homography is None:
            failures += 1
            continue
        errors[test] = forward_errors(homography, source[test], target[test])
    return errors, failures


def geometry_summary(pair, number):
    source = pair.point1[pair.correct]
    target = pair.point2[pair.correct]
    if len(source) < 5:
        raise ValueError(f"Pair {number} has too few labelled checkpoints")
    errors, failures = held_out_errors(source, target, SEED + number)
    # Separate full-data diagnostic for disagreements with the negative labels.
    fit = fit_reference(source, target)
    nearby_negatives = None
    if fit is not None:
        negative = ~pair.correct
        distances = forward_errors(fit, pair.point1[negative], pair.point2[negative])
        nearby_negatives = int((distances <= RANSAC_PX).sum())
    # Empirical quantiles retain infinite errors when a projection fails.
    median, p90 = np.quantile(errors, [0.5, 0.9], method="inverted_cdf")
    return {
        "rows": len(pair.correct),
        "correct": len(source),
        "unique_source": len(np.unique(source, axis=0)),
        "unique_target": len(np.unique(target, axis=0)),
        "hull1": hull_fraction(source, pair.image1),
        "hull2": hull_fraction(target, pair.image2),
        "median_px": median,
        "p90_px": p90,
        "within_3px": np.mean(errors <= 3),
        "within_5px": np.mean(errors <= 5),
        "positive_over_20px": int((errors > 20).sum()),
        "negative_within_3px": nearby_negatives,
        "failed_folds": failures,
        "invalid_projections": int((~np.isfinite(errors)).sum()),
    }


def frame_inventory(files, pair):
    folder = files.data.parents[1] / "imgs"
    rows = []
    for side, (suffix, image) in enumerate([("l", pair.image1), ("r", pair.image2)], 1):
        matches = [p for p in folder.glob(f"{files.number}-{suffix}.*") if p.suffix.lower() == ".jpg"]
        if len(matches) != 1:
            raise ValueError(f"Expected one JPEG for {files.number}-{suffix} in {folder}")
        with Image.open(matches[0]) as jpeg:
            rows.append({
                "side": side, "jpeg": matches[0].name,
                "jpeg_width": jpeg.width, "jpeg_height": jpeg.height,
                "width": image.shape[1], "height": image.shape[0],
                "sha256_rgb": hashlib.sha256(image.tobytes()).hexdigest(),
            })
    return rows


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(SEED)
    files = discover_pairs(args.root)
    counts = Counter(f.category for f in files)
    if counts != CATEGORY_COUNTS or len(files) != 50 or len({f.number for f in files}) != 50:
        raise ValueError(f"Unexpected SUIRD v1.0 inventory: {counts}, {len(files)} pairs")

    pairs, frames = [], []
    for item in files:
        pair = load_pair(item)
        key = {"category": item.category, "pair": item.number}
        pairs.append({**key, **geometry_summary(pair, item.number)})
        for frame, check in zip(frame_inventory(item, pair), coordinate_checks(pair), strict=True):
            frames.append({**key, **frame, **check})

    metrics = args.output / "metrics"
    metrics.mkdir(parents=True, exist_ok=True)
    save_csv(metrics / "audit_pairs.csv", pairs)
    save_csv(metrics / "audit_frames.csv", frames)
    print(f"{len(pairs)} pairs, {len(frames)} frames, {sum(p['correct'] for p in pairs)} correct rows")
    alternatives = ("minus_one_px", "yx_px", "other_frame_px")
    aligned = sum(f["xy_px"] < min(f[k] for k in alternatives) for f in frames)
    print(f"Stored xy closest to redetected SIFT: {aligned}/{len(frames)} frames")
    print(f"Distinct embedded RGB images: {len({f['sha256_rgb'] for f in frames})}")
    print(f"Median error <= 3 px: {sum(p['median_px'] <= 3 for p in pairs)}/{len(pairs)} pairs")
    print(f"90th percentile <= 5 px: {sum(p['p90_px'] <= 5 for p in pairs)}/{len(pairs)} pairs")

    make_figures(files, pairs, frames, args.output)


if __name__ == "__main__":
    main()
