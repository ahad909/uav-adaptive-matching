"""Replay fixed Phase 7 contrasts without tuning or rewriting the primary test grid."""

import csv
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from experiments.ablation import CORE, FIXED_ORDER, decide, observe_case, variants, verify_original
from experiments.calibrate import balanced_weights
from experiments.checkpoints import atomic_json
from experiments.common import RESAMPLES, SEED, group_weights, save_rows
from experiments.run_heldout import METRICS, sha
from experiments.summarize_pilot import FAMILIES, paired_interval
from experiments.time_ablation import settings
from experiments.time_heldout import REPEATS, case_key, completed_grid, sample
from src.adaptive_matching import Matcher


def evaluate(decision, case, threshold):
    """Use labelled outcomes only after image-only selection has finished."""
    winner = case.get(decision.winner)
    return dict(winner=decision.winner, attempts=len(decision.attempts), stop=decision.stop,
                order="|".join(a.method for a in decision.attempts), confidence=decision.confidence,
                flagged=decision.confidence < threshold if winner else None,
                success=bool(winner and winner["success"] == "True"),
                within_5px=float(winner["within_5px"]) if winner else 0.,
                p90_px=float(winner["p90_px"]) if winner else None)


def replay(cases, specs):
    outcomes = {}
    for key, case in cases.items():
        cues, evidence = observe_case(case)
        results = {m: decide(spec, cues, evidence.__getitem__) for m, spec in specs.items()}
        verify_original(case, results["full"], "adaptive")
        verify_original(case, results["all_full"], "exhaustive")
        outcomes[key] = {m: evaluate(d, case, specs[m].policy.threshold) for m, d in results.items()}
        if outcomes[key]["retries_0"]["success"] != (case["sift"]["success"] == "True"):
            raise ValueError(f"Zero retries did not reproduce SIFT at {key}")
    return outcomes


def case_rows(cases, outcomes, groups):
    rows = []
    for key, results in outcomes.items():
        pair, kind, severity, angle = key
        for name, r in results.items():
            rows.append(dict(pair=pair, group=groups[pair], kind=kind, severity=severity, angle_deg=angle,
                             input_sha256=cases[key]["sift"]["input_sha256"], variant=name, **r))
    return rows


def reliability(rows):
    """Flag only returned models, separating rejected fits from confidence errors."""
    valid = [r for r in rows if r["winner"]]
    correct = [r for r in valid if r["success"]]
    wrong = [r for r in valid if not r["success"]]
    detected = sum(r["flagged"] for r in wrong)
    false_alarms = sum(r["flagged"] for r in correct)
    scores = [r["confidence"] for r in valid]
    errors = [r["p90_px"] for r in valid]
    rho = None
    if len(set(scores)) > 1 and len(set(errors)) > 1:
        rho = float(spearmanr(scores, errors).statistic)
    return dict(valid=len(valid), no_model=len(rows) - len(valid), inaccurate=len(wrong),
                flagged_wrong=detected, unflagged_wrong=len(wrong) - detected, flagged_correct=false_alarms,
                error_recall=detected / len(wrong) if wrong else None,
                false_alarm_rate=false_alarms / len(correct) if correct else None,
                score_vs_p90=rho)


def first_fit_checks(cases, specs):
    """Compare confidence on identical initial fits, before any retry changes the model."""
    initial = [(observe_case(case)[1]["sift"], case["sift"])
               for key, case in cases.items() if key[1] != "clean"]
    checks = []
    for name, spec in specs.items():
        if name not in ("full", "no_coverage", "no_count") and not name.startswith("threshold_"):
            continue
        records = []
        for evidence, row in initial:
            score = evidence.score(spec.policy)
            valid = score is not None
            records.append(dict(winner="sift" if valid else None, confidence=score,
                                flagged=valid and score < spec.policy.threshold,
                                success=row["success"] == "True",
                                p90_px=float(row["p90_px"]) if valid else None))
        checks.append(dict(variant=name, threshold=spec.policy.threshold,
                           inputs=len(records), **reliability(records)))
    return checks


def summarize(outcomes, groups):
    pairs = sorted(groups)
    draws = group_weights(np.array([groups[p] for p in pairs]))
    summary, individual = [], []
    names = list(next(iter(outcomes.values())))
    for kind in ("clean", "degraded", *FAMILIES):
        keys = [k for k in outcomes if k[1] == kind or (kind == "degraded" and k[1] != "clean")]
        weights = balanced_weights(keys, pairs)
        if not np.allclose(weights.sum(axis=1), 1):
            raise ValueError(f"Incomplete block {kind}")
        for name in names:
            # Separate forced six-candidate ranking from bounded, adaptive operation.
            ref = "all_full" if name.startswith("all_") else "full"
            rows = [outcomes[k][name] for k in keys]
            baseline = [outcomes[k][ref] for k in keys]
            passed = np.array([r["success"] for r in rows], dtype=int)
            delta = passed - [r["success"] for r in baseline]
            diff = weights @ delta
            lo, hi = paired_interval(diff, draws)
            attempts = weights @ [r["attempts"] for r in rows]
            extra = attempts - weights @ [r["attempts"] for r in baseline]
            low_cost, high_cost = paired_interval(extra, draws)
            success = weights @ passed
            coverage = weights @ [r["within_5px"] for r in rows]
            summary.append(dict(kind=kind, variant=name, reference=ref, inputs=len(keys),
                                passes=passed.sum(), success=success.mean(), within_5px=coverage.mean(),
                                attempts=attempts.mean(), gained=(delta > 0).sum(), lost=(delta < 0).sum(),
                                delta=diff.mean(), low=lo, high=hi, extra_attempts=extra.mean(),
                                extra_low=low_cost, extra_high=high_cost,
                                changed_winner=sum(r["winner"] != b["winner"] for r, b in zip(rows, baseline)),
                                **reliability(rows)))
            if kind == "degraded":
                individual.extend(dict(pair=p, group=groups[p], variant=name, reference=ref,
                                       success=success[i], delta=diff[i], attempts=attempts[i],
                                       extra_attempts=extra[i], within_5px=coverage[i])
                                  for i, p in enumerate(pairs))
    return summary, individual


def timings(samples, design, cases, outcomes):
    expected = {f.number: (group, case_key(f.number, c)) for f, group, _, c in design}
    table = {}
    for row in samples:
        p, m, trial = int(row["pair"]), row["variant"], int(row["trial"])
        group, key = expected[p]
        reference = outcomes[key][m]
        if ((p, m, trial) in table or int(row["group"]) != group
                or row["input_sha256"] != cases[key]["sift"]["input_sha256"]
                or row["winner"] != (reference["winner"] or "") or row["stop"] != reference["stop"]
                or row["success"] != str(reference["success"]) or int(row["attempts"]) != reference["attempts"]):
            raise ValueError("Unpaired or duplicate ablation timing")
        table[p, m, trial] = row
    trials = range(1, REPEATS + 1)
    if set(table) != {(p, m, t) for p in expected for m in CORE for t in trials}:
        raise ValueError("Incomplete ablation timing grid")
    draws = group_weights(np.array([g for g, _ in expected.values()]))

    def medians(name, field):
        return np.array([np.median([float(table[p, name, t][field]) for t in trials]) for p in expected])

    original = medians("full", "runtime_ms")
    result = []
    for name in CORE:
        wall = medians(name, "runtime_ms")
        lo, hi = paired_interval(wall - original, draws)
        result.append(dict(variant=name, pairs=len(expected), repeats=REPEATS,
                           mean_ms=wall.mean(), median_ms=np.median(wall), mean_cpu_ms=medians(name, "cpu_ms").mean(),
                           mean_attempts=medians(name, "attempts").mean(),
                           delta_ms=(wall - original).mean(), low_ms=lo, high_ms=hi))
    return result


def run():
    from experiments.ablation_figures import plot

    pairs, cases, meta = completed_grid()
    groups = {f.number: g for f, g, _ in pairs}
    specs = variants(Matcher.load().policy)
    outcomes = replay(cases, specs)
    summary, individual = summarize(outcomes, groups)
    path = METRICS / "ablation_serial.csv"
    timing_meta = json.loads((METRICS / "ablation_serial.json").read_text())
    if timing_meta != dict(**settings(meta, specs), serial_sha256=sha(path)):
        raise ValueError("Stale timing inputs, software or settings")
    with path.open(newline="") as stream:
        costs = timings(csv.DictReader(stream), sample(pairs, meta["imaging"]), cases, outcomes)

    outputs = dict(cases=case_rows(cases, outcomes, groups), pairs=individual, summary=summary,
                   first_fit=first_fit_checks(cases, specs), timing=costs)
    hashes = {}
    for name, rows in outputs.items():
        out = METRICS / f"ablation_{name}.csv"
        save_rows(out.with_suffix(".tmp"), rows)
        out.with_suffix(".tmp").replace(out)
        hashes[out.name] = sha(out)
    plot(summary, specs, Path("results/graphs/ablation.png"))
    atomic_json(METRICS / "ablation_run.json", dict(
        split="test", analysis="exploratory", grid_id=meta["run_id"], csv_sha256=meta["csv_sha256"],
        inputs=len(cases), pairs=len(groups), groups=len(set(groups.values())), seed=SEED, draws=RESAMPLES,
        fixed_order=FIXED_ORDER, specs={name: asdict(spec) for name, spec in specs.items()},
        outputs=hashes, scripts={p: sha(Path("experiments") / p) for p in
                                 ("ablation.py", "summarize_ablation.py", "ablation_figures.py")}))
    print(f"Verified {2 * len(cases)} original traces, {len(outputs['cases'])} variant decisions")


if __name__ == "__main__":
    run()
