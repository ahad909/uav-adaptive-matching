"""Aggregate locked test decisions, preserving the paired scene-group design."""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from experiments.calibrate import balanced_weights
from experiments.common import SEED, RESAMPLES, group_weights, save_rows
from experiments.checkpoints import atomic_json
from experiments.run_heldout import ALL, METRICS, sha
from experiments.summarize_pilot import FAMILIES, paired_interval
from experiments.time_heldout import REPEATS, case_key, completed_grid, sample


def summary(cases, groups):
    pairs = sorted(groups)
    draws = group_weights(np.array([groups[p] for p in pairs]))
    results, individual = [], []
    blocks = [("clean", "all"), ("degraded", "all")]
    blocks += [(kind, level) for kind in FAMILIES for level in ("all", "mild", "moderate", "severe")]
    for kind, level in blocks:
        keys = [k for k in cases if (k[1] == kind or kind == "degraded" and k[1] != "clean")
                and (level == "all" or k[2] == level)]
        weights = balanced_weights(keys, pairs)
        if not np.allclose(weights.sum(axis=1), 1):
            raise ValueError("Missing pair in condition block")
        gf = np.array([cases[k]["adaptive"]["success"] == "True" for k in keys], dtype=int)
        for method in ALL:
            selected = [cases[k][method] for k in keys]
            passed = np.array([r["success"] == "True" for r in selected], dtype=int)
            valid = [r for r in selected if r["status"] == "ok"]
            successes = weights @ passed
            attempts = weights @ [int(r["attempts"]) for r in selected]
            coverage = weights @ [float(r["within_5px"]) for r in selected]
            delta = weights @ (gf - passed)
            lo, hi = paired_interval(delta, draws)
            low, high = paired_interval(successes, draws)
            results.append(dict(kind=kind, severity=level, method=method, inputs=len(keys),
                                passes=passed.sum(), no_model=len(keys) - len(valid),
                                inaccurate=len(valid) - passed.sum(), success=successes.mean(),
                                success_low=low, success_high=high, attempts=attempts.mean(),
                                within_3px=(weights @ [float(r["within_3px"]) for r in selected]).mean(),
                                within_5px=coverage.mean(),
                                valid_median_px=np.median([float(r["median_px"]) for r in valid]) if valid else None,
                                valid_median_p90_px=np.median([float(r["p90_px"]) for r in valid]) if valid else None,
                                adaptive_gained=(gf > passed).sum(), adaptive_lost=(gf < passed).sum(),
                                adaptive_delta=delta.mean(), delta_low=lo, delta_high=hi))
            if kind == "degraded":
                individual.extend(dict(pair=p, group=groups[p], method=method, success=successes[i],
                                       attempts=attempts[i], within_5px=coverage[i], adaptive_delta=delta[i])
                                  for i, p in enumerate(pairs))
    return results, individual


def diagnostics(cases):
    selected = [c["adaptive"] for k, c in cases.items() if k[1] != "clean"]
    valid = [r for r in selected if r["status"] == "ok"]
    rho = spearmanr([float(r["confidence"]) for r in valid], [float(r["p90_px"]) for r in valid])
    return dict(seed=SEED, draws=RESAMPLES, inputs=len(selected), valid=len(valid),
                score_vs_p90=float(rho.statistic), attempts=dict(Counter(r["attempts"] for r in selected)),
                winners=dict(Counter(r["winner"] or "none" for r in selected)),
                stops={s: dict(inputs=sum(r["stop"] == s for r in selected),
                               passed=sum(r["stop"] == s and r["success"] == "True" for r in selected))
                       for s in ("threshold", "budget", "no_model")})


def serial_summary(pairs, cases, metadata):
    timing = json.loads((METRICS / "heldout_serial.json").read_text())
    path = METRICS / "heldout_serial.csv"
    if (timing["grid_id"] != metadata["run_id"] or timing["csv_sha256"] != metadata["csv_sha256"]
            or timing["serial_sha256"] != sha(path)):
        raise ValueError("Stale serial measurements")
    design = list(sample(pairs, metadata["imaging"]))
    expected = {f.number: (g, cases[case_key(f.number, c)]) for f, g, _, c in design}
    samples = {}
    with path.open() as stream:
        for r in csv.DictReader(stream):
            p, m, t = int(r["pair"]), r["method"], int(r["trial"])
            group, case = expected[p]
            if ((p, m, t) in samples or int(r["group"]) != group or r["attempts"] != case[m]["attempts"]
                    or r["input_sha256"] != case[m]["input_sha256"]):
                raise ValueError("Duplicate or mismatched timing")
            samples[p, m, t] = r
    trials = range(1, REPEATS + 1)
    if set(samples) != {(p, m, t) for p in expected for m in ALL for t in trials}:
        raise ValueError("Incomplete timing sample")
    draws = group_weights(np.array([g for g, _ in expected.values()]))

    def medians(method, field):
        return np.array([np.median([float(samples[p, method, t][field]) for t in trials]) for p in expected])

    gf = medians("adaptive", "runtime_ms")
    rows = []
    for m in ALL:
        times = medians(m, "runtime_ms")
        low, high = paired_interval(gf - times, draws)
        rows.append(dict(method=m, inputs=len(expected), repeats=REPEATS, mean_ms=times.mean(),
                         median_ms=np.median(times), cpu_ms=medians(m, "cpu_ms").mean(),
                         adaptive_delta_ms=(gf - times).mean(), delta_low_ms=low, delta_high_ms=high))
    return rows


def run():
    from experiments.heldout_figures import plot

    pairs, cases, metadata = completed_grid()
    groups = {f.number: g for f, g, _ in pairs}
    rows, individual = summary(cases, groups)
    checks = diagnostics(cases)
    timings = serial_summary(pairs, cases, metadata)
    save_rows(METRICS / "heldout_summary.csv", rows)
    save_rows(METRICS / "heldout_pairs.csv", individual)
    save_rows(METRICS / "heldout_timing.csv", timings)
    atomic_json(METRICS / "heldout_diagnostics.json", checks)
    plot(rows, timings, Path("results/graphs/heldout_comparison.png"))


if __name__ == "__main__":
    run()
