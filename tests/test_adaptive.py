"""GF-AFM control flow, leakage boundaries, grouped calibration and live registration."""

from dataclasses import replace
import json

import cv2
import numpy as np
import pytest

from experiments.calibrate import PROFILES, balanced_weights, choose, fit_folds, replay
from experiments.summarize_adaptive import timing
from experiments.validate_adaptive import COMPARATORS
from main import main
from src.adaptive_matching import METHODS, Evidence, Matcher, Policy, match, priority, select

P = Policy(PROFILES["coverage"], .6, 2)
CUES = dict(mean_intensity=110., contrast=40., laplacian_variance=400., noise_estimate=4.)
GOOD = Evidence("ok", 90, .8, .35, .6)
WEAK = Evidence("ok", 8, .4, .02, 1.2)
BAD = Evidence("invalid_model", 80, .9, .3, .3)


@pytest.mark.parametrize("change,first", [
    ({"mean_intensity": 50, "noise_estimate": 20}, "gamma"),
    ({"noise_estimate": 16, "laplacian_variance": 40}, "denoise"),
    ({"contrast": 15}, "clahe"),
    ({"laplacian_variance": 60}, "sharpen"),
    ({}, "low_contrast"),
])
def test_quality_only_changes_retry_order(change, first):
    order = priority({**CUES, **change}, P)
    assert order[:2] == ("sift", first)
    assert sorted(order) == sorted(METHODS)
    assert "low_contrast" in order[1:3]


def test_score_gates_and_support():
    assert 0 < WEAK.score(P) < P.threshold < GOOD.score(P) <= 1
    for e in (BAD, replace(GOOD, inliers=7), replace(GOOD, area=.004),
              replace(GOOD, residual=np.inf), replace(GOOD, ratio=np.nan)):
        assert e.score(P) is None
    assert replace(WEAK, ratio=1., residual=0).score(P) < P.threshold
    for e in (replace(GOOD, inliers=40), replace(GOOD, ratio=.3),
              replace(GOOD, area=.05), replace(GOOD, residual=2)):
        assert e.score(P) < GOOD.score(P)


def test_invalid_policy_or_changed_detector_is_rejected(tmp_path):
    for kwargs in (dict(weights=(0., 0., 0., 0.)), dict(retries=6),
                   dict(threshold=np.nan), dict(area_scale=0)):
        with pytest.raises(ValueError):
            replace(P, **kwargs)
    settings = Matcher.load().configuration()
    settings["low"]["sift_contrast"] = .02
    path = tmp_path / "changed.json"
    path.write_text(json.dumps(settings))
    with pytest.raises(ValueError, match="Frozen"):
        Matcher.load(path)


def test_threshold_is_lazy_and_inclusive():
    decision = replay((CUES, {"sift": GOOD}), replace(P, threshold=GOOD.score(P)))
    assert decision.winner == "sift" and decision.stop == "threshold"
    assert len(decision.attempts) == 1
    decision = replay((CUES, {"sift": BAD, "low_contrast": GOOD}), P)
    assert decision.winner == "low_contrast" and len(decision.attempts) == 2


def test_budget_returns_best_earlier_fit_or_explicit_failure():
    decision = replay((CUES, {"sift": WEAK, "low_contrast": BAD, "gamma": BAD}), P)
    assert decision.winner == "sift" and decision.stop == "budget"
    assert len(decision.attempts) == 3
    failed = select(CUES, P, lambda _: BAD)
    assert failed.winner is failed.confidence is None and failed.stop == "no_model"


def test_same_score_and_tie_break_despite_different_attempt_order():
    obs = ({**CUES, "mean_intensity": 30},
           {m: WEAK if m in {"gamma", "low_contrast"} else BAD for m in METHODS})
    adaptive = replay(obs, P)
    exhaustive = replay(obs, P, True)
    assert len(exhaustive.attempts) == len(METHODS)
    assert adaptive.attempts[1].method == "gamma"
    assert adaptive.winner == exhaustive.winner == "low_contrast"
    assert adaptive.confidence == exhaustive.confidence == WEAK.score(P)


def test_training_mask_omits_whole_related_group():
    groups = {10: 4, 11: 4, 12: 5}
    scores = {}
    for name, passes in [("coverage", [1, 1, 0]), ("equal", [0, 0, 1])]:
        for t, r, attempts in [(0, 0, 6), (.5, 2, 2), (.6, 1, 1)]:
            scores[name, t, r] = np.array([[v, v, attempts] for v in passes], dtype=float)
    folds = fit_folds(scores, groups)
    assert folds[4][0] == "equal" and folds[5][0] == "coverage"
    assert folds[None][0] == "coverage" and folds[None][1].retries == 1
    for values in scores.values():
        values[:2] = 0
    assert fit_folds(scores, groups)[4] == folds[4]


def test_pair_weights_keep_motion_directions_together():
    keys = [(p, "noise", "mild", None) for p in (1, 2)]
    keys += [(p, "blur", "mild", a) for p in (1, 2) for a in (0, 45, 90)]
    weights = balanced_weights(keys, [1, 2])
    assert np.allclose(weights.sum(axis=1), 1)
    assert np.allclose(weights @ [1, 0, 0, 0, 0, 1, 0, 0], [.5, 1 / 6])


def test_serial_pairing_and_median_before_averaging():
    groups = {1: 1, 2: 1}
    cases = {(p, "clean", "clean", None): {"sift": {"input_sha256": str(p)}} for p in groups}
    rows = [dict(pair=p, kind="clean", severity="clean", angle_deg="", group=1,
                 input_sha256=str(p), trial=t, method=m, attempts=1, cpu_ms=10,
                 runtime_ms=duration * p + (5 if m == "adaptive" else 0))
            for p in groups for m in COMPARATORS for t, duration in enumerate([8, 10, 120], 1)]
    result = timing(rows, cases, groups)
    assert result[0]["mean_ms"] == 15
    assert result[0]["adaptive_delta_ms"] == result[0]["low_ms"] == result[0]["high_ms"] == 5
    with pytest.raises(ValueError, match="Incomplete"):
        timing(rows[:-1], cases, groups)
    with pytest.raises(ValueError, match="Duplicate"):
        timing(rows + [rows[0]], cases, groups)


def test_tolerance_prefers_cheaper_near_tie():
    scores = {("equal", 0., 0): np.array([[.9, .92, 6.]]),
              ("equal", .5, 1): np.array([[.795, .82, 1.3]]),
              ("equal", .6, 2): np.array([[.80, .85, 1.6]]),
              ("equal", .4, 1): np.array([[.794, .87, 1.2]])}
    assert choose(scores, np.array([True]))[1].threshold == .5


def test_cli_reports_transform_direction_and_failure(tmp_path, capsys):
    frame = np.random.default_rng(64).integers(0, 256, (220, 260), dtype=np.uint8)
    sensed, reference = str(tmp_path / "a.png"), str(tmp_path / "b.png")
    assert cv2.imwrite(sensed, frame)
    assert cv2.imwrite(reference, np.roll(frame, 7, axis=1))
    assert main([sensed, reference]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["sensed_to_reference"][0][2] == pytest.approx(7, abs=.2)
    assert cv2.imwrite(reference, np.zeros_like(frame))
    assert main([sensed, reference, "--exhaustive"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["sensed_to_reference"] is None and len(payload["attempts"]) == 6


def test_live_pixel_only_path_and_no_model():
    matcher = Matcher.load()
    rng = np.random.default_rng(867)
    gray = rng.integers(0, 256, (220, 260), dtype=np.uint8)
    image = np.repeat(gray[:, :, None], 3, axis=2)
    result, decision = match(image, image, matcher)
    assert decision.winner == "sift" and len(decision.attempts) == 1
    assert np.allclose(result.homography, np.eye(3), atol=1e-5)
    blank = np.zeros_like(image)
    for exhaustive in (False, True):
        result, decision = match(blank, blank, matcher, exhaustive=exhaustive)
        assert result is None and decision.stop == "no_model"
        assert len(decision.attempts) == (len(METHODS) if exhaustive else matcher.policy.retries + 1)
