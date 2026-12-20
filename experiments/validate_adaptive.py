"""Time live, uncached matchers serially and verify frozen replay on a seeded subset."""

import json
import platform
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import cv2
import numpy as np

from experiments.calibrate import FROZEN, METRICS, load_inputs, replay, sha
from experiments.common import SEED, development_pairs, save_rows
from experiments.run_pilot import CONFIG, digest, input_index, setup_worker
from experiments.time_pilot import REPEATS, timing_cases
from src.adaptive_matching import Matcher, match, run_candidate
from src.dataset_loader import discover_pairs, load_pair
from src.evaluation import score_checkpoints
from src.image_degradation import degrade

COMPARATORS = ("sift", "low_contrast", "adaptive", "exhaustive")


def run():
    config = json.loads(CONFIG.read_text())
    matcher = Matcher.load()
    meta = json.loads((METRICS / "adaptive_run.json").read_text())
    if meta["frozen_sha256"] != sha(FROZEN) or meta["pilot_sha256"] != sha(METRICS / "pilot_development.csv"):
        raise ValueError("Recalibrate after changing parameters or measurements")
    cases, _, observations = load_inputs(METRICS)
    hashes = input_index(METRICS, config)
    pairs = development_pairs(discover_pairs())
    setup_worker()
    rng = np.random.default_rng(SEED)
    samples = []
    for trial in range(1, REPEATS + 1):
        for (files, group), case in zip(pairs, timing_cases(config), strict=True):
            pair = load_pair(files)
            key = files.number, case.kind, case.severity, case.angle_deg
            frame = degrade(pair.image1, case, seed=config["seed"], pair_id=files.number)
            raw, ref, _ = hashes[key]["identity"]
            if (digest(frame), digest(pair.image2)) != (raw, ref):
                raise ValueError(f"Input mismatch for {key}")
            for position, method in enumerate(rng.permutation(COMPARATORS).tolist(), 1):
                decision = None
                cpu_start = process_time_ns()
                start = perf_counter_ns()
                if method in ("adaptive", "exhaustive"):
                    result, decision = match(frame, pair.image2, matcher, exhaustive=method == "exhaustive")
                else:
                    cv2.setRNGSeed(matcher.seed)
                    result, _ = run_candidate(frame, pair.image2, method, matcher.enhancements)
                elapsed = (perf_counter_ns() - start) / 1e6
                cpu = (process_time_ns() - cpu_start) / 1e6

                if decision and decision != replay(observations[key], matcher.policy, method == "exhaustive"):
                    raise ValueError(f"Decision mismatch for {key}, {method}")
                winner = decision.winner if decision else method
                expected = cases[key].get(winner)
                actual = score_checkpoints(result.homography if result else None, pair)
                for field in ("success", "within_5px", "median_px", "p90_px"):
                    saved = expected[field] if expected else {"success": False, "within_5px": 0.}.get(field)
                    if saved == "":
                        saved = None
                    if isinstance(saved, str):
                        saved = float(saved)
                    if actual[field] != saved:
                        raise ValueError(f"Checkpoint mismatch for {key}, {method}, {field}")
                samples.append(dict(trial=trial, pair=files.number, group=group, kind=case.kind, severity=case.severity,
                                    angle_deg=case.angle_deg, input_sha256=raw, method=method, position=position,
                                    attempts=len(decision.attempts) if decision else 1, winner=winner,
                                    success=actual["success"], runtime_ms=elapsed, cpu_ms=cpu))
            print(f"Verified pair {files.number}, {len(samples)} timed paths", flush=True)
    save_rows(METRICS / "adaptive_serial.csv", samples)
    cpu_name = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                     if line.startswith("model name")), platform.machine())
    metadata = dict(frozen_sha256=sha(FROZEN), inputs=len(pairs), methods=COMPARATORS, repeats=REPEATS,
                    seed=SEED, workers=1, opencv_threads=cv2.getNumThreads(), opencl=cv2.ocl.useOpenCL(),
                    python=platform.python_version(), platform=platform.platform(), numpy=np.__version__,
                    opencv=cv2.__version__, cpu=cpu_name)
    (METRICS / "adaptive_serial.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    run()
