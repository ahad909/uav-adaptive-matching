"""Aggregate matched development cases, giving each scene's directions equal total weight."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.common import MANIFEST, group_weights, save_rows
from experiments.run_pilot import METHODS
from src.image_degradation import conditions

METRICS = ("success", "within_3px", "within_5px", "runtime_ms", "cpu_ms")
FAMILIES = ("darkness", "noise", "blur", "combined")


def read_cases(metrics):
    metadata = json.loads((metrics / "pilot_run.json").read_text())
    with MANIFEST.open() as stream:
        groups = {int(r["pair"]): int(r["group"]) for r in csv.DictReader(stream)
                  if r["split"] == "development"}
    cases = defaultdict(dict)
    with (metrics / "pilot_development.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            pair = int(row["pair"])
            angle = int(row["angle_deg"]) if row["angle_deg"] else None
            key = pair, row["kind"], row["severity"], angle
            method = row["method"]
            if method in cases[key] or int(row["group"]) != groups.get(pair):
                raise ValueError(f"Duplicate or out-of-split registration: {key}, {method}")
            for name in METRICS[1:]:
                row[name] = float(row[name])
            row["success"] = row["success"] == "True"
            if row["success"] != (row["status"] == "ok" and row["within_5px"] >= .9):
                raise ValueError(f"Inconsistent success flag: {key}, {method}")
            cases[key][method] = row

    expected = {(p, c.kind, c.severity, c.angle_deg)
                for p in groups for c in conditions(metadata["imaging"])}
    if cases.keys() != expected:
        raise ValueError("Incomplete or unexpected condition grid")
    for key, case in cases.items():
        if set(case) != set(METHODS) or len({r["input_sha256"] for r in case.values()}) != 1:
            raise ValueError(f"Unpaired methods or different inputs: {key}")
    return cases, groups


def paired_interval(delta, weights):
    bootstrap = (weights * delta).sum(axis=1) / weights.sum(axis=1)
    return np.quantile(bootstrap, [.025, .975])


def summarize(cases, groups):
    """Average directions within pair and condition, then average conditions within pair."""
    pairs = sorted(groups)
    weights = group_weights(np.array([groups[p] for p in pairs]))
    cells = defaultdict(lambda: defaultdict(list))
    for (pair, kind, severity, _), case in cases.items():
        cells[kind, severity][pair].append(case)

    values = {}
    blocks = defaultdict(list)
    for cell, by_pair in cells.items():
        kind, level = cell
        values[cell] = np.array([
            [[np.mean([case[m][field] for case in by_pair[p]]) for field in METRICS]
             for m in METHODS] for p in pairs
        ])
        blocks[cell].append(cell)
        if kind != "clean":
            blocks[kind, "all"].append(cell)
            blocks["degraded", "all"].append(cell)

    summary = []
    for (kind, severity), members in blocks.items():
        scores = np.mean([values[cell] for cell in members], axis=0)
        trials = [case for cell in members for p in pairs for case in cells[cell][p]]
        for i, method in enumerate(METHODS):
            selected = [c[method] for c in trials]
            row = dict(kind=kind, severity=severity, method=method, inputs=len(trials),
                       passes=sum(r["success"] for r in selected),
                       no_model=sum(r["status"] != "ok" for r in selected),
                       gained=sum(c[method]["success"] and not c["sift"]["success"] for c in trials),
                       lost=sum(c["sift"]["success"] and not c[method]["success"] for c in trials))
            for j, field in enumerate(METRICS):
                row[field] = scores[:, i, j].mean()
                if field in ("success", "within_5px", "runtime_ms"):
                    delta = scores[:, i, j] - scores[:, 0, j]
                    low, high = paired_interval(delta, weights)
                    row.update({field + "_delta": delta.mean(), field + "_low": low,
                                field + "_high": high})
            # Error only exists for a returned transform. Report its denominator separately.
            errors = [float(r["median_px"]) for r in selected if r["status"] == "ok"]
            row["valid_median_px"] = np.median(errors) if errors else None
            summary.append(row)
    return summary


def timing_summary(metrics):
    samples = defaultdict(list)
    with (metrics / "pilot_serial.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            samples[row["method"], row["pair"]].append(float(row["runtime_ms"]))
    result = []
    for method in METHODS:
        times = [np.median(v) for (m, _), v in samples.items() if m == method]
        if len(times) != 15 or any(len(v) != 3 for v in samples.values()):
            raise ValueError("Serial run requires three trials per pair and method")
        result.append(dict(method=method, pairs=len(times), mean_ms=np.mean(times),
                           median_ms=np.median(times), q25_ms=np.quantile(times, .25),
                           q75_ms=np.quantile(times, .75)))
    return result


def retry_opportunities(cases):
    """Retrospective diagnostics only. A real selector never sees success labels."""
    rows = []
    for kind in (*FAMILIES, "degraded"):
        inputs = [case for (_, family, _, _), case in cases.items()
                  if family == kind or (kind == "degraded" and family != "clean")]
        missed = [case for case in inputs if not case["sift"]["success"]]
        recovered = [case for case in missed if any(r["success"] for r in case.values())]
        rows.append(dict(
            kind=kind, inputs=len(inputs), sift_misses=len(missed),
            recovered_after_rejection=sum(c["sift"]["status"] != "ok" for c in recovered),
            recovered_after_bad_fit=sum(c["sift"]["status"] == "ok" for c in recovered),
            recovered_by_low_contrast=sum(c["low_contrast"]["success"] for c in missed),
            recovered_by_enhancement=sum(any(c[m]["success"] for m in METHODS[2:]) for c in missed),
            recovered_by_any=len(recovered), all_failed=len(missed) - len(recovered),
        ))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    output = parser.parse_args().output
    metrics = output / "metrics"
    cases, groups = read_cases(metrics)
    summary = summarize(cases, groups)
    timing = timing_summary(metrics)
    save_rows(metrics / "pilot_summary.csv", summary)
    save_rows(metrics / "pilot_timing_summary.csv", timing)
    save_rows(metrics / "pilot_opportunities.csv", retry_opportunities(cases))
    for row in summary:
        if row["kind"] == "degraded":
            print(row["method"], f"{row['passes']}/{row['inputs']} raw,"
                  f" {row['success']:.1%} balanced, +{row['gained']} / -{row['lost']} vs SIFT")
    from experiments.pilot_figures import plot_pilot
    plot_pilot(summary, timing, output)


if __name__ == "__main__":
    main()
