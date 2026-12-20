"""Three serial trials of each live path on 15 prespecified, group-distinct test inputs."""

import csv
import json
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np

from experiments.checkpoints import atomic_json, checksum, locked, read, save
from experiments.common import SEED, save_rows
from experiments.run_heldout import (ALL, METRICS, ROOT, digest, fixed, grid, inventory,
                                     provenance, setup_worker, sha, verified_pair)
from experiments.time_pilot import REPEATS, timing_cases
from src.adaptive_matching import Matcher, match
from src.evaluation import score_checkpoints
from src.image_degradation import degrade


def completed_grid():
    pairs = inventory()
    metadata = json.loads((METRICS / "heldout_run.json").read_text())
    settings = provenance(pairs, metadata["workers"])
    path = METRICS / "heldout.csv"
    if checksum(settings) != metadata["run_id"] or sha(path) != metadata["csv_sha256"]:
        raise ValueError("Test grid or provenance changed")
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    cases = {}
    for r in rows:
        item = int(r["pair"]), r["kind"], r["severity"], r["angle_deg"]
        case = cases.setdefault(item, {})
        if r["method"] in case:
            raise ValueError("Duplicate test result")
        case[r["method"]] = r
    for _, f, group, hashes, c in grid(pairs):
        key = case_key(f.number, c)
        case = cases[key]
        if (set(case) != set(ALL) or len({r["input_sha256"] for r in case.values()}) != 1
                or any(int(r["group"]) != group or r["reference_sha256"] != hashes[1]
                       or (r["success"] == "True") != (r["status"] == "ok" and float(r["within_5px"]) >= .9)
                       for r in case.values())):
            raise ValueError(f"Unpaired or inconsistent results at {key}")
    if len(rows) != 875 * len(ALL):
        raise ValueError("Incomplete test grid")
    return pairs, cases, metadata


def case_key(number, case):
    return number, case.kind, case.severity, "" if case.angle_deg is None else str(case.angle_deg)


def sample(pairs, imaging):
    rng = np.random.default_rng(SEED)
    groups = sorted({g for _, g, _ in pairs})
    cases = timing_cases(imaging)
    chosen = rng.choice(groups, len(cases), replace=False)
    for g, case in zip(chosen, cases, strict=True):
        options = [p for p in pairs if p[1] == g]
        yield (*options[int(rng.integers(len(options)))], case)


def measure(frame, pair, matcher, method, expected):
    start_cpu = process_time_ns()
    start = perf_counter_ns()
    decision = None
    if method in ("adaptive", "exhaustive"):
        result, decision = match(frame, pair.image2, matcher, exhaustive=method == "exhaustive")
    else:
        result = fixed(frame, pair.image2, matcher, method)
    elapsed = (perf_counter_ns() - start) / 1e6
    cpu = (process_time_ns() - start_cpu) / 1e6

    if decision:
        trace = [vars(a) for a in decision.attempts]
        if ((decision.winner or "") != expected["winner"] or decision.stop != expected["stop"]
                or trace != json.loads(expected["trace"])):
            raise ValueError(f"Live trace differs from grid for {method}")
    status = result.status if result is not None else "no_model"
    actual = score_checkpoints(result.homography if result is not None else None, pair)
    if status != expected["status"] or actual["success"] != (expected["success"] == "True"):
        raise ValueError(f"Live outcome differs from grid for {method}")
    for field in ("within_3px", "within_5px", "median_px", "p90_px"):
        if actual[field] != (float(expected[field]) if expected[field] else None):
            raise ValueError(f"Live {field} differs from grid for {method}")
    return dict(method=method, attempts=len(decision.attempts) if decision else 1,
                runtime_ms=elapsed, cpu_ms=cpu)


def run():
    pairs, cases, meta = completed_grid()
    settings = dict(grid_id=meta["run_id"], csv_sha256=meta["csv_sha256"], repeats=REPEATS,
                    seed=SEED, workers=1, opencv_threads=1, opencl=False,
                    cpu=next((s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                              if s.startswith("model name")), "unknown"),
                    scripts={p: sha(Path(p)) for p in ("experiments/time_heldout.py", "experiments/time_pilot.py")})
    directory = ROOT / "serial"
    matcher = Matcher.load()
    rng = np.random.default_rng(SEED)
    trials = list(sample(pairs, meta["imaging"]))
    rows = []
    with locked(directory, settings) as run_id:
        setup_worker()
        for trial in range(1, REPEATS + 1):
            for files, group, hashes, case in trials:
                key = f"trial{trial}-p{files.number:03d}"
                path = directory / f"{key}.json"
                order = rng.permutation(ALL).tolist()
                timed = read(path, run_id, key)
                if timed is None:
                    pair = verified_pair(files, hashes)
                    frame = degrade(pair.image1, case, seed=SEED, pair_id=files.number)
                    expected = cases[case_key(files.number, case)]
                    raw = digest(frame)
                    if raw != expected["sift"]["input_sha256"]:
                        raise ValueError(f"Test input changed for {key}")
                    timed = [dict(trial=trial, pair=files.number, group=group, kind=case.kind,
                                  severity=case.severity, angle_deg=case.angle_deg, input_sha256=raw,
                                  position=j, **measure(frame, pair, matcher, m, expected[m]))
                             for j, m in enumerate(order, 1)]
                    save(path, run_id, key, timed)
                if [r["method"] for r in timed] != order:
                    raise ValueError(f"Incomplete serial block {key}")
                rows.extend(timed)
                print(f"{len(rows)}/{len(trials) * len(ALL) * REPEATS} live timings verified", flush=True)
        path = METRICS / "heldout_serial.csv"
        save_rows(path.with_suffix(".tmp"), rows)
        path.with_suffix(".tmp").replace(path)
        atomic_json(METRICS / "heldout_serial.json", dict(**settings, serial_sha256=sha(path)))


if __name__ == "__main__":
    run()
