"""Calibrate GF-AFM from development-only candidate measurements and freeze a matcher."""

import csv
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from experiments.common import MANIFEST, RESAMPLES, SEED, save_rows
from experiments.run_pilot import CONFIG, input_index
from experiments.summarize_pilot import read_cases
from src.adaptive_matching import (FROZEN, LOW, METHODS, STANDARD, Evidence, Matcher,
                                   Policy, preprocessing_for, select)
from src.preprocessing import EnhancementSettings

METRICS = Path("results/metrics")
PROFILES = {
    "equal": (.25, .25, .25, .25),
    "support": (.4, .15, .35, .1),
    "coverage": (.2, .1, .55, .15),
    "residual": (.2, .15, .25, .4),
}
THRESHOLDS = (.40, .50, .60, .70, .80, .90)
BUDGETS = (1, 2, 3)
TOLERANCE = .005
CUES = ("mean_intensity", "contrast", "laplacian_variance", "noise_estimate")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_inputs(metrics):
    meta = json.loads((metrics / "pilot_run.json").read_text())
    config = json.loads(CONFIG.read_text())
    expected = dict(split="development", seed=SEED, methods=list(METHODS),
                    manifest_sha256=sha(MANIFEST), imaging=config,
                    imaging_sha256=sha(metrics / "imaging_development.csv"),
                    settings=asdict(STANDARD), low_contrast=LOW.sift_contrast)
    if any(meta[k] != value for k, value in expected.items()):
        raise ValueError("Pilot and current candidate settings, split or source data differ")
    cases, groups = read_cases(metrics)
    index = input_index(metrics, config)
    quality = {}
    with (metrics / "imaging_development.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["candidate"] == "identity":
                quality[row["input_sha256"]] = {k: float(row[k]) for k in CUES}

    observations = {}
    for key, case in cases.items():
        hashes = index.pop(key)
        evidence = {}
        for method, row in case.items():
            raw, _, processed = hashes[preprocessing_for(method)]
            if raw != row["input_sha256"] or processed != row["output_sha256"]:
                raise ValueError(f"Candidate image mismatch: {key} {method}")
            evidence[method] = Evidence(
                row["status"], int(row["inliers"]), float(row["inlier_ratio"]),
                min(float(row["hull1"]), float(row["hull2"])),
                float(row["inlier_symmetric_px"]) if row["inlier_symmetric_px"] else None)
        observations[key] = quality[case["sift"]["input_sha256"]], evidence
    if index or len(quality) != len(cases):
        raise ValueError("Unexpected Phase 3 inputs")
    return cases, groups, observations


def replay(observation, policy, exhaustive=False):
    cues, evidence = observation
    return select(cues, policy, evidence.__getitem__, exhaustive=exhaustive)


def balanced_weights(keys, pairs):
    """Rows average angles within condition, then conditions within original pair."""
    cells = Counter(k[:3] for k in keys)
    counts = Counter(k[0] for k in cells)
    return np.array([[1 / (cells[k[:3]] * counts[p]) if k[0] == p else 0.
                      for k in keys] for p in pairs])


def grid(cases, groups, observations):
    keys = [k for k in cases if k[1] != "clean"]
    weights = balanced_weights(keys, sorted(groups))
    scores = {}
    for name, profile in PROFILES.items():
        for threshold, retries in [(0., 0)] + [(t, r) for t in THRESHOLDS for r in BUDGETS]:
            # Zero retries is a sentinel for the six-candidate exhaustive comparator.
            policy = Policy(profile, threshold, retries)
            values = []
            for k in keys:
                decision = replay(observations[k], policy, exhaustive=retries == 0)
                row = cases[k].get(decision.winner)
                values.append((row["success"] if row else False, row["within_5px"] if row else 0.,
                               len(decision.attempts)))
            scores[name, threshold, retries] = weights @ np.array(values)
    return scores


def choose(scores, training):
    """Select shared weights first. Every statistic uses only the training pair mask."""
    means = {key: values[training].mean(axis=0).round(12) for key, values in scores.items()}
    profile, _, _ = max((k for k in means if k[2] == 0), key=lambda k: tuple(means[k][:2]))
    adaptive = [k for k in means if k[0] == profile and k[2]]
    floor = max(means[k][0] for k in adaptive) - TOLERANCE
    options = [k for k in adaptive if means[k][0] >= floor - 1e-12]
    name, t, r = min(options, key=lambda k: (means[k][2], -means[k][0], -means[k][1], k[2], k[1]))
    return name, Policy(PROFILES[name], t, r)


def fit_folds(scores, groups):
    by_pair = np.array([groups[p] for p in sorted(groups)])
    return {g: choose(scores, by_pair != g) for g in [*sorted(set(groups.values())), None]}


def describe(key, group, method, decision, case):
    pair, kind, level, angle = key
    row = case.get(decision.winner)
    return dict(pair=pair, group=group, kind=kind, severity=level, angle_deg=angle,
                input_sha256=case["sift"]["input_sha256"], method=method,
                winner=decision.winner, confidence=decision.confidence, stop=decision.stop,
                attempts=len(decision.attempts), trace=json.dumps([asdict(a) for a in decision.attempts]),
                success=row["success"] if row else False, within_5px=row["within_5px"] if row else 0.,
                median_px=row["median_px"] if row else None, p90_px=row["p90_px"] if row else None)


def run(metrics=METRICS, frozen=FROZEN):
    cases, groups, observations = load_inputs(metrics)
    scores = grid(cases, groups, observations)
    folds = fit_folds(scores, groups)
    config = json.loads(CONFIG.read_text())
    matcher = Matcher(folds[None][1], EnhancementSettings(**config["enhancements"]), SEED)
    frozen.write_text(json.dumps(matcher.configuration(), indent=2) + "\n")
    save_rows(metrics / "adaptive_grid.csv", [
        dict(profile=n, threshold=t if r else None, retries=r or None,
             method="adaptive" if r else "exhaustive", success=v[:, 0].mean(),
             within_5px=v[:, 1].mean(), attempts=v[:, 2].mean())
        for (n, t, r), v in scores.items()])
    save_rows(metrics / "adaptive_folds.csv", [
        dict(excluded_group=g, training_pairs=sum(x != g for x in groups.values()),
             profile=name, threshold=p.threshold, retries=p.retries)
        for g, (name, p) in folds.items()])
    for mode in ("oof", "frozen"):
        rows = []
        for key, case in cases.items():
            g = groups[key[0]]
            policy = folds[g if mode == "oof" else None][1]
            for method in ("adaptive", "exhaustive"):
                decision = replay(observations[key], policy, method == "exhaustive")
                rows.append(describe(key, g, method, decision, case))
        save_rows(metrics / f"adaptive_{mode}.csv", rows)
    metadata = dict(split="development", groups=len(folds) - 1, inputs=len(cases),
                    profiles=PROFILES, thresholds=THRESHOLDS, budgets=BUDGETS, tolerance=TOLERANCE,
                    manifest_sha256=sha(MANIFEST), frozen_sha256=sha(frozen),
                    imaging_sha256=sha(metrics / "imaging_development.csv"),
                    pilot_sha256=sha(metrics / "pilot_development.csv"), numpy=np.__version__, seed=SEED,
                    resamples=RESAMPLES, oof_sha256=sha(metrics / "adaptive_oof.csv"),
                    replay_sha256=sha(metrics / "adaptive_frozen.csv"))
    (metrics / "adaptive_run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("Final development fit", folds[None])


if __name__ == "__main__":
    run()
