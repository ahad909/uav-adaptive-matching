"""Phase 7 comparisons must isolate the intended change and reproduce frozen decisions."""

from dataclasses import asdict, replace
import json

import pytest

from experiments.ablation import CORE, FIXED_ORDER, decide, observe_case, variants, verify_original
from experiments.summarize_ablation import evaluate, first_fit_checks, reliability, timings
from experiments.time_heldout import REPEATS, case_key
from src.adaptive_matching import METHODS, Evidence, Matcher, select
from src.image_degradation import Condition
from src.dataset_loader import PairFiles

POLICY = Matcher.load().policy
SPECS = variants(POLICY)
CUES = dict(mean_intensity=50., noise_estimate=2., laplacian_variance=250., contrast=30.)
GOOD = Evidence("ok", 60, .8, .4, .5)
WEAK = Evidence("ok", 9, .4, .02, 1.)
BAD = Evidence("invalid_model", 40, .8, .4, 1.)


def test_specs_change_only_one_factor_and_keep_validity_gates():
    assert len(SPECS) == 18 and set(FIXED_ORDER) == set(METHODS)
    for name, i in [("no_count", 0), ("no_coverage", 2)]:
        policy = SPECS[name].policy
        assert policy.weights[i] == 0
        assert sum(policy.weights) == pytest.approx(1)
        assert replace(policy, weights=POLICY.weights) == POLICY
        assert SPECS["all_" + name].policy == policy
        assert replace(GOOD, inliers=7).score(policy) is None
        assert replace(GOOD, area=.003).score(policy) is None
    for name, spec in SPECS.items():
        if name.startswith("threshold_"):
            assert replace(spec.policy, threshold=POLICY.threshold) == POLICY
        if name.startswith("retries_"):
            assert replace(spec.policy, retries=POLICY.retries) == POLICY


@pytest.mark.parametrize("initial", [BAD, WEAK, GOOD])
def test_frozen_control_and_exhaustive_match_original(initial):
    evidence = {name: GOOD for name in METHODS}
    evidence["sift"] = initial
    for exhaustive, name in [(False, "full"), (True, "all_full")]:
        actual = decide(SPECS[name], CUES, evidence.__getitem__)
        assert actual == select(CUES, POLICY, evidence.__getitem__, exhaustive=exhaustive)
    assert decide(SPECS["retries_0"], CUES, {"sift": initial}.__getitem__).attempts[0].method == "sift"


def test_fixed_order_has_no_quality_input_and_no_stop_retains_budget():
    evidence = {m: GOOD for m in METHODS}
    evidence["sift"] = WEAK
    assert decide(SPECS["full"], CUES, evidence.__getitem__).winner == "gamma"
    assert decide(SPECS["fixed_order"], None, evidence.__getitem__).winner == "low_contrast"
    forced = decide(SPECS["no_stop"], CUES, evidence.__getitem__)
    assert [a.method for a in forced.attempts] == ["sift", "gamma", "low_contrast"]
    assert forced.stop == "fixed_budget" and forced.winner == "low_contrast"
    assert len(decide(SPECS["no_stop"], CUES, lambda _: GOOD).attempts) == 3
    assert len(decide(SPECS["retries_5"], CUES, lambda _: GOOD).attempts) == 1
    assert len(decide(SPECS["retries_5"], CUES, lambda _: BAD).attempts) == 6


def test_labels_cannot_change_decision_and_original_mismatch_is_rejected():
    case = {m: dict(**CUES, status="ok", inliers="60", inlier_ratio=".8", hull1=".4", hull2=".8",
                    inlier_symmetric_px=".5", success="True", within_5px="1.0", within_3px="1.0",
                    median_px=".5", p90_px="1.0") for m in METHODS}
    cues, info = observe_case(case)
    d = decide(SPECS["full"], cues, info.__getitem__)
    case["adaptive"] = dict(case["sift"], winner="sift", stop="threshold", attempts="1",
                            confidence=str(d.confidence), trace=json.dumps([asdict(a) for a in d.attempts]))
    verify_original(case, d, "adaptive")
    case["sift"].update(success="False", within_5px="0.1", p90_px="35", severity="severe")
    assert observe_case(case) == (cues, info)
    checks = first_fit_checks({(12, "blur", "mild", "0"): case}, SPECS)
    assert len(checks) == 8
    assert all(r["valid"] == r["inaccurate"] == 1 for r in checks)
    with pytest.raises(ValueError, match="outcome"):
        verify_original(case, d, "adaptive")
    case["adaptive"]["winner"] = "gamma"
    with pytest.raises(ValueError, match="decision"):
        verify_original(case, d, "adaptive")


def test_confidence_warnings_exclude_missing_models_and_keep_correct_returns():
    missing = evaluate(decide(SPECS["full"], CUES, lambda _: BAD), {}, POLICY.threshold)
    assert missing["flagged"] is None and not missing["success"]
    flagged = dict(winner="sift", confidence=.35, p90_px=9., flagged=True, success=False)
    rows = [missing, flagged, dict(flagged, confidence=.8, flagged=False),
            dict(flagged, success=True, p90_px=1.)]
    stats = reliability(rows)
    assert stats["valid"] == 3 and stats["no_model"] == 1
    assert stats["error_recall"] == .5 and stats["false_alarm_rate"] == 1.
    assert reliability([missing])["score_vs_p90"] is None


def test_serial_measurements_are_paired_and_complete():
    files = PairFiles("A", 4, None, None)
    c = Condition("clean", "clean")
    design = [(files, 2, (), c)]
    key = case_key(4, c)
    cases = {key: {"sift": {"input_sha256": "raw"}}}
    outcomes = {key: {m: dict(winner="sift", attempts=1, stop="threshold", success=True) for m in CORE}}
    samples = [dict(pair=4, group=2, trial=t, variant=m, input_sha256="raw", winner="sift",
                    stop="threshold", attempts=1, success="True", cpu_ms=1, runtime_ms=t + i)
               for i, m in enumerate(CORE) for t in range(1, REPEATS + 1)]
    result = timings(samples, design, cases, outcomes)
    assert result[-1]["delta_ms"] == 4.
    with pytest.raises(ValueError, match="Incomplete"):
        timings(samples[:-1], design, cases, outcomes)
    with pytest.raises(ValueError, match="duplicate"):
        timings(samples + [samples[0]], design, cases, outcomes)
