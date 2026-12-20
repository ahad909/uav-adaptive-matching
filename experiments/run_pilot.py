"""Collect fixed SIFT registrations for the frozen Phase 3 development inputs."""

import argparse
import csv
import hashlib
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import cv2
import numpy as np

from experiments.common import MANIFEST, SEED, development_pairs, save_rows
from experiments.inspect_imaging import CONFIG, digest
from src.dataset_loader import DEFAULT_ROOT, discover_pairs, load_pair
from src.evaluation import registration_metrics
from src.image_degradation import conditions, degrade
from src.adaptive_matching import LOW, METHODS, STANDARD, preprocessing_for, run_candidate
from src.preprocessing import CANDIDATES, EnhancementSettings
from src.registration import register


def input_index(metrics, config):
    metadata = json.loads((metrics / "imaging_run.json").read_text())
    if metadata["manifest_sha256"] != hashlib.sha256(MANIFEST.read_bytes()).hexdigest():
        raise ValueError("Split changed since Phase 3")
    if metadata["settings"] != config or metadata["split"] != "development":
        raise ValueError("Phase 3 configuration or split mismatch")

    index = {}
    with (metrics / "imaging_development.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            angle = int(row["angle_deg"]) if row["angle_deg"] else None
            key = (int(row["pair"]), row["kind"], row["severity"], angle)
            outputs = index.setdefault(key, {})
            method = row["candidate"]
            if method in outputs:
                raise ValueError(f"Duplicate Phase 3 candidate {key}, {method}")
            outputs[method] = (row["input_sha256"], row["reference_sha256"], row["output_sha256"])
    if any(set(outputs) != set(CANDIDATES) for outputs in index.values()):
        raise ValueError("Incomplete Phase 3 candidate grid")
    return index


def measure(frame, reference, method, settings):
    """Time the complete image-only path, including fresh reference extraction."""
    cv2.setRNGSeed(SEED)
    start_cpu = process_time_ns()
    start = perf_counter_ns()
    result, processed = run_candidate(frame, reference, method, settings)
    elapsed = (perf_counter_ns() - start) / 1e6
    cpu_ms = (process_time_ns() - start_cpu) / 1e6
    return result, digest(processed), elapsed, cpu_ms


def run_case(job):
    files, group, case, order, hashes, config = job
    pair = load_pair(files)
    settings = EnhancementSettings(**config["enhancements"])
    frame = degrade(pair.image1, case, seed=config["seed"], pair_id=files.number)
    input_hash = digest(frame)
    reference_hash = digest(pair.image2)
    if any(expected[:2] != (input_hash, reference_hash) for expected in hashes.values()):
        raise ValueError(f"Input mismatch for pair {files.number}, {case}")

    rows = []
    for position, method in enumerate(order, 1):
        result, output_hash, elapsed, cpu_ms = measure(frame, pair.image2, method, settings)
        candidate = preprocessing_for(method)
        if output_hash != hashes[candidate][2]:
            raise ValueError(f"Processed image mismatch for pair {files.number}, {case}, {method}")
        rows.append(dict(
            pair=files.number, category=files.category, group=group, **asdict(case),
            method=method, position=position, input_sha256=input_hash, output_sha256=output_hash,
            runtime_ms=elapsed, cpu_ms=cpu_ms, **registration_metrics(result, pair),
        ))
    return rows


def setup_worker():
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    # Initialize the detector and matcher before timing the first real case.
    noise = np.random.default_rng(SEED).integers(0, 256, (240, 320, 3), dtype=np.uint8)
    register(noise, noise, "SIFT", STANDARD)


def run(root, output, workers, phase3):
    config = json.loads(CONFIG.read_text())
    index = input_index(phase3, config)
    rng = np.random.default_rng(SEED)
    jobs = []
    for files, group in development_pairs(discover_pairs(root)):
        for case in conditions(config):
            key = (files.number, case.kind, case.severity, case.angle_deg)
            order = rng.permutation(METHODS).tolist()
            jobs.append((files, group, case, order, index.pop(key), config))
    if index:
        raise ValueError("Unexpected inputs in the Phase 3 manifest")

    metrics = output / "metrics"
    metrics.mkdir(exist_ok=True, parents=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=setup_worker) as pool:
        for i, case_rows in enumerate(pool.map(run_case, jobs), 1):
            rows.extend(case_rows)
            if i % 25 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} inputs verified, {len(rows)} registrations", flush=True)

    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.machine())
    metadata = dict(
        split="development", manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        imaging_sha256=hashlib.sha256((phase3 / "imaging_development.csv").read_bytes()).hexdigest(),
        imaging=config, methods=METHODS, settings=asdict(STANDARD), low_contrast=LOW.sift_contrast,
        inputs=len(jobs), registrations=len(rows), repeats=1, seed=SEED,
        workers=workers, opencv_threads_per_worker=1, opencl=False, cpu=cpu,
        platform=platform.platform(), python=platform.python_version(),
        opencv=cv2.__version__, numpy=np.__version__,
    )
    save_rows(metrics / "pilot_development.csv", rows)
    (metrics / "pilot_run.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--phase3", type=Path, default=Path("results/metrics"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    run(args.root, args.output, args.workers, args.phase3)
