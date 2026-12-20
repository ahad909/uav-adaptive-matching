"""Time the five main ablations on the Phase 6 sample and verify against replay."""

import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np

from experiments.ablation import CORE, decide, live, observe_case, variants, verify_original
from experiments.checkpoints import atomic_json, locked, read, save
from experiments.common import SEED, save_rows
from experiments.run_heldout import METRICS, digest, setup_worker, sha, verified_pair
from experiments.time_heldout import REPEATS, case_key, completed_grid, sample
from src.adaptive_matching import Matcher
from src.evaluation import score_checkpoints
from src.image_degradation import degrade

DIRECTORY = Path("results/phase7/serial")


def settings(meta, specs):
    scripts = ("ablation.py", "time_ablation.py", "time_heldout.py", "time_pilot.py")
    cpu = next((s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")), "unknown")
    # Match the representation obtained when reopening JSON lists on resume.
    return json.loads(json.dumps(dict(
        grid_id=meta["run_id"], csv_sha256=meta["csv_sha256"], seed=SEED,
        workers=1, opencv_threads=1, opencl=False, cpu=cpu, repeats=REPEATS,
        specs={m: asdict(specs[m]) for m in CORE},
        scripts={p: sha(Path("experiments") / p) for p in scripts})))


def measure(frame, pair, matcher, spec, expected, case):
    cpu = process_time_ns()
    start = perf_counter_ns()
    result, decision = live(frame, pair.image2, matcher, spec)
    wall_ms = (perf_counter_ns() - start) / 1e6
    cpu_ms = (process_time_ns() - cpu) / 1e6
    if decision != expected:
        raise ValueError("Live trace differs from candidate replay")
    scores = score_checkpoints(result.homography if result else None, pair)
    winner = case.get(decision.winner)
    if scores["success"] != bool(winner and winner["success"] == "True"):
        raise ValueError("Live success differs from replay")
    for field in ("within_3px", "within_5px", "median_px", "p90_px"):
        target = float(winner[field]) if winner else (0. if field.startswith("within") else None)
        if scores[field] != target:
            raise ValueError(f"Live {field} differs from replay")
    return dict(attempts=len(decision.attempts), winner=decision.winner, stop=decision.stop,
                success=scores["success"], runtime_ms=wall_ms, cpu_ms=cpu_ms)


def run():
    pairs, cases, meta = completed_grid()
    matcher = Matcher.load()
    specs = variants(matcher.policy)
    config = settings(meta, specs)
    rng = np.random.default_rng(SEED)
    design = list(sample(pairs, meta["imaging"]))
    rows = []
    with locked(DIRECTORY, config) as run_id:
        setup_worker()
        for trial in range(1, REPEATS + 1):
            for files, group, hashes, condition in design:
                key = f"trial{trial}-p{files.number:03d}"
                path = DIRECTORY / f"{key}.json"
                order = rng.permutation(CORE).tolist()
                block = read(path, run_id, key)
                case = cases[case_key(files.number, condition)]
                raw = case["sift"]["input_sha256"]
                cues, evidence = observe_case(case)
                expected = {m: decide(specs[m], cues, evidence.__getitem__) for m in CORE}
                verify_original(case, expected["full"], "adaptive")
                if block is None:
                    pair = verified_pair(files, hashes)
                    frame = degrade(pair.image1, condition, seed=SEED, pair_id=files.number)
                    if digest(frame) != raw:
                        raise ValueError(f"Changed test input {key}")
                    block = [dict(trial=trial, pair=files.number, group=group, kind=condition.kind,
                                  severity=condition.severity, angle_deg=condition.angle_deg,
                                  input_sha256=raw, position=i, variant=m,
                                  **measure(frame, pair, matcher, specs[m], expected[m], case))
                             for i, m in enumerate(order, 1)]
                    save(path, run_id, key, block)
                if ([r["variant"] for r in block] != order
                        or any(r["input_sha256"] != raw or r["trial"] != trial for r in block)):
                    raise ValueError(f"Inconsistent timing block {key}")
                rows.extend(block)
                print(f"{len(rows)}/{len(design) * REPEATS * len(CORE)} live checks verified", flush=True)
        path = METRICS / "ablation_serial.csv"
        save_rows(path.with_suffix(".tmp"), rows)
        path.with_suffix(".tmp").replace(path)
        atomic_json(METRICS / "ablation_serial.json", dict(**config, serial_sha256=sha(path)))


if __name__ == "__main__":
    run()
