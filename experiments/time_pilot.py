"""Serial timing cross-check with one seeded case per development pair."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.common import SEED, development_pairs, save_rows
from experiments.run_pilot import CONFIG, METHODS, input_index, run_case, setup_worker
from src.dataset_loader import DEFAULT_ROOT, discover_pairs
from src.image_degradation import conditions

REPEATS = 3


def timing_cases(config):
    """Cover every family and severity, with three clean controls and balanced angles."""
    available = list(conditions(config))
    clean = available[0]
    cases = [clean] * 3
    rng = np.random.default_rng(SEED)
    for kind in ("darkness", "noise", "blur", "combined"):
        angles = rng.permutation(config["angles_deg"])
        for level, angle in zip(config["levels"], angles, strict=True):
            cases.append(next(c for c in available if c.kind == kind and c.severity == level
                              and c.angle_deg in (None, angle)))
    rng.shuffle(cases)
    return cases


def run(root, output, phase3):
    metrics = output / "metrics"
    config = json.loads(CONFIG.read_text())
    hashes = input_index(phase3, config)
    with (metrics / "pilot_development.csv").open(newline="") as stream:
        full = {(r["input_sha256"], r["method"]): r for r in csv.DictReader(stream)}

    pairs = development_pairs(discover_pairs(root))
    setup_worker()
    rng = np.random.default_rng(SEED)
    samples = []
    for (files, group), case in zip(pairs, timing_cases(config), strict=True):
        key = (files.number, case.kind, case.severity, case.angle_deg)
        for trial in range(1, REPEATS + 1):
            order = rng.permutation(METHODS).tolist()
            for row in run_case((files, group, case, order, hashes[key], config)):
                original = full[row["input_sha256"], row["method"]]
                for field in ("output_sha256", "status", "tentative", "inliers", "within_5px", "success"):
                    if str(row[field]) != original[field]:
                        raise ValueError(f"Serial replay mismatch for {key}, {row['method']}, {field}")
                fields = ("pair", "group", "kind", "severity", "angle_deg", "input_sha256",
                          "method", "position", "runtime_ms", "cpu_ms")
                samples.append(dict(trial=trial, **{k: row[k] for k in fields}))
        print(f"Pair {files.number} reproduced, {len(samples)} serial measurements", flush=True)
    save_rows(metrics / "pilot_serial.csv", samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--phase3", type=Path, default=Path("results/metrics"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    run(args.root, args.output, args.phase3)
