"""Run the clean SIFT/ORB development benchmark. The test split stays sealed."""

import argparse
import hashlib
import json
import platform
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
import scipy

from experiments.common import MANIFEST, SEED, RESAMPLES, development_pairs, group_weights, save_rows
from src.dataset_loader import DEFAULT_ROOT, discover_pairs, load_pair
from src.evaluation import registration_metrics
from src.registration import Settings, register

METHODS = ("SIFT", "ORB")


def measure(images, settings, repeats, first):
    samples = {method: [] for method in METHODS}
    results = {}
    for trial in range(repeats):
        order = METHODS if (trial + first) % 2 == 0 else METHODS[::-1]
        for method in order:
            cv2.setRNGSeed(SEED)
            start = perf_counter_ns()
            result = register(*images, method, settings)
            samples[method].append((perf_counter_ns() - start) / 1e6)
            results[method] = result
    return results, samples


def paired_summary(rows):
    """Bootstrap whole scene groups. Every pair has equal weight in each statistic."""
    by_method = {m: [r for r in rows if r["method"] == m] for m in METHODS}
    if [r["pair"] for r in by_method["SIFT"]] != [r["pair"] for r in by_method["ORB"]]:
        raise ValueError("Expected the same pairs in the same order")
    groups = np.array([r["group"] for r in by_method["SIFT"]])
    weights = group_weights(groups)
    summary = []
    for metric in ("success", "within_3px", "within_5px", "runtime_ms"):
        values = np.array([[r[metric] for r in by_method[m]] for m in METHODS], dtype=float)
        delta = values[0] - values[1]
        boot = (weights * delta).sum(axis=1) / weights.sum(axis=1)
        lo, hi = np.quantile(boot, [.025, .975])
        summary.append(dict(metric=metric, sift_mean=values[0].mean(), orb_mean=values[1].mean(),
                            sift_minus_orb=delta.mean(), ci_low=lo, ci_high=hi))
    return summary


def run(root, output, repeats):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    settings = Settings()
    pairs = development_pairs(discover_pairs(root))
    rows, samples, examples = [], [], []
    for index, (files, group) in enumerate(pairs):
        pair = load_pair(files)
        images = pair.image1, pair.image2
        if index == 0:
            for method in METHODS:
                register(*images, method, settings)
        results, timings = measure(images, settings, repeats, index)
        for method in METHODS:
            result = results[method]
            key = dict(pair=files.number, category=files.category, group=group, method=method)
            for trial, ms in enumerate(timings[method], 1):
                samples.append(dict(**key, trial=trial, runtime_ms=ms))
            row = dict(**key, **registration_metrics(result, pair),
                       runtime_ms=np.median(timings[method]))
            rows.append(row)
            if files.number in (19, 43):
                examples.append((images, result, row))
        print(f"Completed {index + 1}/{len(pairs)} development pairs", flush=True)

    summary = paired_summary(rows)
    metrics = output / "metrics"
    metrics.mkdir(parents=True, exist_ok=True)
    save_rows(metrics / "clean_development.csv", rows)
    save_rows(metrics / "clean_timings.csv", samples)
    save_rows(metrics / "clean_comparison.csv", summary)
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.machine())
    metadata = dict(
        split="development", manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        seed=SEED, settings=asdict(settings), repeats=repeats, resamples=RESAMPLES,
        cpu=cpu, platform=platform.platform(), python=platform.python_version(),
        opencv=cv2.__version__, numpy=np.__version__, scipy=scipy.__version__,
        opencv_threads=cv2.getNumThreads(), opencl=cv2.ocl.useOpenCL(),
    )
    (metrics / "clean_run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    for item in summary:
        print(item["metric"], f"SIFT {item['sift_mean']:.4f}, ORB {item['orb_mean']:.4f}")

    from experiments.baseline_figures import plot_comparison, plot_example
    plot_comparison(rows, output)
    for images, result, row in examples:
        plot_example(images, result, row, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    run(args.root, args.output, args.repeats)
