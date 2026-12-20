"""Measure synthetic conditions on development frames without loading point labels."""

import argparse
import hashlib
import json
import platform
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from experiments.common import MANIFEST, RESAMPLES, SEED, development_pairs, group_weights, save_rows
from src.dataset_loader import DEFAULT_ROOT, discover_pairs, load_images
from src.image_degradation import conditions, degrade
from src.preprocessing import CANDIDATES, EnhancementSettings, enhance
from src.quality_assessment import assess_quality

CONFIG = MANIFEST.with_name("imaging.json")
MEASURES = ("mean_intensity", "contrast", "laplacian_variance", "noise_estimate", "gray_rmse")


def digest(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def inspect_pair(files, group, config, settings):
    sensed, reference = load_images(files)
    original = digest(sensed)
    fixed = digest(reference)
    clean_gray = cv2.cvtColor(sensed, cv2.COLOR_RGB2GRAY).astype(np.float32)
    for case in conditions(config):
        frame = degrade(sensed, case, seed=config["seed"], pair_id=files.number)
        input_hash = digest(frame)
        for candidate in CANDIDATES:
            processed = enhance(frame, candidate, settings)
            if processed.shape != sensed.shape or processed.dtype != np.uint8:
                raise ValueError(f"Unexpected image format for {files.number}, {case}, {candidate}")
            residual = cv2.cvtColor(processed, cv2.COLOR_RGB2GRAY) - clean_gray
            yield {
                "pair": files.number, "group": group, "category": files.category,
                **asdict(case), "candidate": candidate, **assess_quality(processed),
                "gray_rmse": np.sqrt(np.mean(residual ** 2, dtype=np.float64)),
                "input_sha256": input_hash, "output_sha256": digest(processed),
                "reference_sha256": fixed,
            }
        if digest(frame) != input_hash:
            raise RuntimeError("A candidate modified the common input")
    if digest(sensed) != original or digest(reference) != fixed:
        raise RuntimeError("An original frame changed")


def summarize(rows):
    """Average directions inside a pair before comparing candidates or resampling."""
    grouped = defaultdict(lambda: defaultdict(list))
    groups = {}
    for row in rows:
        key = row["kind"], row["severity"], row["candidate"]
        grouped[key][row["pair"]].append([row[name] for name in MEASURES])
        groups[row["pair"]] = row["group"]
    pairs = sorted(groups)
    weights = group_weights(np.array([groups[pair] for pair in pairs]))
    means = {}
    for key, by_pair in grouped.items():
        if set(by_pair) != set(pairs):
            raise ValueError(f"Incomplete pair set for {key}")
        means[key] = np.array([np.mean(by_pair[pair], axis=0) for pair in pairs])

    summary = []
    for (kind, severity, candidate), values in means.items():
        baseline = means[kind, severity, "identity"]
        difference = values[:, MEASURES.index("gray_rmse")] - baseline[:, MEASURES.index("gray_rmse")]
        bootstrap = (weights * difference).sum(axis=1) / weights.sum(axis=1)
        low, high = np.quantile(bootstrap, [.025, .975])
        summary.append({
            "kind": kind, "severity": severity, "candidate": candidate, "pairs": len(pairs),
            **dict(zip(MEASURES, values.mean(axis=0), strict=True)),
            "rmse_delta": difference.mean(), "delta_low": low, "delta_high": high,
        })
    return summary


def run(root, output, config_path):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    config = json.loads(config_path.read_text())
    settings = EnhancementSettings(**config["enhancements"])
    pairs = development_pairs(discover_pairs(root))
    rows = []
    for files, group in pairs:
        rows.extend(inspect_pair(files, group, config, settings))
        print(f"Pair {files.number} complete, {len(rows)} outputs checked", flush=True)
    summary = summarize(rows)
    metadata = {
        "split": "development", "pairs": len(pairs), "conditions_per_pair": len(list(conditions(config))),
        "candidates": CANDIDATES, "settings": config, "output_count": len(rows),
        "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        "bootstrap_seed": SEED, "resamples": RESAMPLES,
        "python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__,
        "opencv_threads": cv2.getNumThreads(), "opencl": cv2.ocl.useOpenCL(),
    }
    metrics = output / "metrics"
    metrics.mkdir(exist_ok=True, parents=True)
    save_rows(metrics / "imaging_development.csv", rows)
    save_rows(metrics / "imaging_summary.csv", summary)
    (metrics / "imaging_run.json").write_text(json.dumps(metadata, indent=2) + "\n")

    from experiments.imaging_figures import plot_examples, plot_indicators
    plot_indicators(summary, output)
    example, _ = pairs[0]
    sensed, _ = load_images(example)
    plot_examples(sensed, example.number, config, settings, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    run(args.root, args.output, args.config)
