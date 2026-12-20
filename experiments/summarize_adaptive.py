"""Group-paired development estimates and independent checks of GF-AFM confidence."""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from experiments.calibrate import FROZEN, METRICS, balanced_weights, load_inputs, sha
from experiments.common import group_weights, save_rows
from experiments.summarize_pilot import FAMILIES, paired_interval
from experiments.time_pilot import REPEATS
from experiments.validate_adaptive import COMPARATORS


def read_rows(name):
    with (METRICS / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def joined(cases, groups, mode):
    data = {}
    for k, case in cases.items():
        data[k] = {m: dict(case[m], attempts=1, stop="fixed",
                           winner=m if case[m]["status"] == "ok" else None)
                   for m in ("sift", "low_contrast")}
    for r in read_rows(f"adaptive_{mode}.csv"):
        k = int(r["pair"]), r["kind"], r["severity"], int(r["angle_deg"]) if r["angle_deg"] else None
        method = r["method"]
        if (method in data[k] or int(r["group"]) != groups[k[0]]
                or r["input_sha256"] != cases[k]["sift"]["input_sha256"]):
            raise ValueError(f"Unpaired or duplicate decision at {k}")
        data[k][method] = dict(r, success=r["success"] == "True", attempts=int(r["attempts"]),
                               within_5px=float(r["within_5px"]))
    if any(set(d) != set(COMPARATORS) for d in data.values()):
        raise ValueError("Incomplete selector results")
    return data


def summary(data, groups, mode):
    pairs = sorted(groups)
    draws = group_weights(np.array([groups[p] for p in pairs]))
    rows = []
    for kind in ("clean", *FAMILIES, "degraded"):
        keys = [k for k in data if k[1] == kind or (kind == "degraded" and k[1] != "clean")]
        weights = balanced_weights(keys, pairs)
        policy = np.array([data[k]["adaptive"]["success"] for k in keys], dtype=int)
        for method in COMPARATORS:
            selected = [data[k][method] for k in keys]
            passed = np.array([r["success"] for r in selected], dtype=int)
            difference = policy - passed
            delta = weights @ difference
            low, high = paired_interval(delta, draws)
            missing = sum(not r["winner"] for r in selected)
            rows.append(dict(mode=mode, kind=kind, method=method, inputs=len(keys), passes=passed.sum(),
                             no_model=missing, inaccurate=len(keys) - passed.sum() - missing,
                             success=(weights @ passed).mean(),
                             within_5px=(weights @ [r["within_5px"] for r in selected]).mean(),
                             attempts=(weights @ [r["attempts"] for r in selected]).mean(),
                             adaptive_gains=sum(difference == 1), adaptive_losses=sum(difference == -1),
                             adaptive_delta=delta.mean(), low=low, high=high))
    return rows


def diagnostics(data, mode):
    degraded = [d for k, d in data.items() if k[1] != "clean"]
    selected = [d["adaptive"] for d in degraded]
    valid = [r for r in selected if r["winner"]]
    scores = [float(r["confidence"]) for r in valid]
    p90 = [float(r["p90_px"]) for r in valid]
    first = [(json.loads(r["trace"])[0]["score"], float(d["sift"]["p90_px"]))
             for r, d in zip(selected, degraded) if d["sift"]["winner"]]
    counts = Counter((r["stop"], r["success"]) for r in selected)
    return dict(
        mode=mode, degraded=len(selected), first_valid=len(first),
        first_score_vs_p90=spearmanr(*zip(*first)).statistic,
        selected_valid=len(valid), selected_score_vs_p90=spearmanr(scores, p90).statistic,
        first_stops=sum(r["attempts"] == 1 for r in selected),
        first_inaccurate=sum(r["attempts"] == 1 and not r["success"] for r in selected),
        threshold_pass=counts["threshold", True], threshold_fail=counts["threshold", False],
        budget_pass=counts["budget", True], budget_fail=counts["budget", False],
        no_model=counts["no_model", False],
        recovered_rejections=sum(not d["sift"]["winner"] and d["adaptive"]["success"] for d in degraded),
        recovered_inaccurate=sum(bool(d["sift"]["winner"]) and not d["sift"]["success"]
                                 and d["adaptive"]["success"] for d in degraded))


def timing(samples, cases, groups):
    by_trial = {}
    hashes = {}
    for r in samples:
        p = int(r["pair"])
        key = p, r["kind"], r["severity"], int(r["angle_deg"]) if r["angle_deg"] else None
        trial = p, r["method"], int(r["trial"])
        if (trial in by_trial or groups[p] != int(r["group"])
                or cases[key]["sift"]["input_sha256"] != r["input_sha256"]
                or hashes.setdefault(p, r["input_sha256"]) != r["input_sha256"]):
            raise ValueError("Duplicate or unpaired timing trial")
        by_trial[trial] = r
    pairs = sorted(groups)
    repeats = range(1, REPEATS + 1)
    if set(by_trial) != {(p, m, t) for p in pairs for m in COMPARATORS for t in repeats}:
        raise ValueError("Incomplete timing grid")
    draws = group_weights(np.array([groups[p] for p in pairs]))

    def medians(method, field):
        return np.array([np.median([float(by_trial[p, method, t][field]) for t in repeats])
                         for p in pairs])

    adaptive = medians("adaptive", "runtime_ms")
    rows = []
    for method in COMPARATORS:
        times = medians(method, "runtime_ms")
        low, high = paired_interval(adaptive - times, draws)
        rows.append(dict(method=method, inputs=len(pairs), repeats=REPEATS, mean_ms=times.mean(),
                         median_ms=np.median(times), mean_cpu_ms=medians(method, "cpu_ms").mean(),
                         mean_attempts=medians(method, "attempts").mean(),
                         adaptive_delta_ms=(adaptive - times).mean(), low_ms=low, high_ms=high))
    return rows


def run():
    from experiments.adaptive_figures import plot

    meta = json.loads((METRICS / "adaptive_run.json").read_text())
    serial = json.loads((METRICS / "adaptive_serial.json").read_text())
    if (meta["frozen_sha256"] != sha(FROZEN) or serial["frozen_sha256"] != sha(FROZEN)
            or meta["oof_sha256"] != sha(METRICS / "adaptive_oof.csv")
            or meta["replay_sha256"] != sha(METRICS / "adaptive_frozen.csv")
            or meta["pilot_sha256"] != sha(METRICS / "pilot_development.csv")):
        raise ValueError("Stale calibration or live verification")
    cases, groups, _ = load_inputs(METRICS)
    rows, checks = [], []
    for mode in ("oof", "frozen"):
        data = joined(cases, groups, mode)
        rows.extend(summary(data, groups, mode))
        checks.append(diagnostics(data, mode))
        if mode == "oof":
            plot(data, rows, Path("results/graphs/adaptive_validation.png"))
    save_rows(METRICS / "adaptive_summary.csv", rows)
    save_rows(METRICS / "adaptive_diagnostics.csv", checks)
    save_rows(METRICS / "adaptive_timing_summary.csv",
              timing(read_rows("adaptive_serial.csv"), cases, groups))


if __name__ == "__main__":
    run()
