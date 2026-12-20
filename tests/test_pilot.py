"""Regression checks for input pairing, the contrast control and paired comparisons."""

import json
from collections import Counter
from dataclasses import replace

import cv2
import numpy as np
import pytest
from scipy.io import savemat

from experiments.run_pilot import CONFIG, LOW, METHODS, STANDARD, digest, measure, run_case
from experiments.summarize_pilot import retry_opportunities, summarize
from experiments.time_pilot import timing_cases
from src.dataset_loader import PairFiles
from src.image_degradation import Condition
from src.preprocessing import EnhancementSettings

CONFIG_DATA = json.loads(CONFIG.read_text())


def test_low_threshold_changes_only_detector_contrast():
    assert LOW == replace(STANDARD, sift_contrast=.01)
    rng = np.random.default_rng(3)
    gray = rng.integers(108, 146, (240, 320), dtype=np.uint8)
    frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    settings = EnhancementSettings(**CONFIG_DATA["enhancements"])
    normal, first_hash, *_ = measure(frame, frame, "sift", settings)
    low, second_hash, *_ = measure(frame, frame, "low_contrast", settings)
    assert first_hash == second_hash == digest(frame)
    assert len(low.keypoints1) > len(normal.keypoints1)
    with pytest.raises(ValueError, match="Unsupported"):
        measure(frame, frame, "typo", settings)


def test_hash_mismatch_aborts_case(tmp_path):
    files = PairFiles("Extreme", 19, tmp_path / "19.mat", tmp_path / "19-Completed.mat")
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    points = np.float32([[3, 5]])
    savemat(files.data, dict(image1=image, image2=image, point1=points, point2=points))
    savemat(files.labels, {"GroundTruth": [[1]]})
    case = Condition("clean", "clean")
    hashes = {"identity": (digest(image), digest(image), "invalid")}
    job = (files, 19, case, ["sift"], hashes, CONFIG_DATA)
    with pytest.raises(ValueError, match="Processed image mismatch"):
        run_case(job)
    hashes["identity"] = ("wrong", digest(image), digest(image))
    with pytest.raises(ValueError, match="Input mismatch"):
        run_case(job)


def test_direction_averaging_precedes_aggregation():
    cases = {}
    for kind, angle in [("noise", None), ("blur", 0), ("blur", 45), ("blur", 90)]:
        case = {}
        for method in METHODS:
            success = (kind == "noise") if method == "sift" else (angle == 0)
            case[method] = dict(success=success, within_3px=float(success), within_5px=float(success),
                                runtime_ms=10, cpu_ms=9, status="ok" if success else "invalid_model",
                                median_px=1 if success else None)
        cases[19, kind, "mild", angle] = case
    rows = summarize(cases, {19: 19})
    overall = {r["method"]: r for r in rows if r["kind"] == "degraded"}
    assert overall["sift"]["success"] == .5
    gamma = overall["gamma"]
    assert gamma["success"] == pytest.approx(1 / 6)
    assert gamma["gained"] == gamma["lost"] == 1
    assert gamma["no_model"] == 3 and gamma["valid_median_px"] == 1
    assert gamma["success_low"] == gamma["success_high"] == pytest.approx(-1 / 3)


def test_serial_design_covers_all_levels_and_angles():
    cases = timing_cases(CONFIG_DATA)
    assert cases == timing_cases(CONFIG_DATA)
    assert len(cases) == 15
    assert Counter(c.severity for c in cases) == {"clean": 3, "mild": 4, "moderate": 4, "severe": 4}
    for kind in ("blur", "combined"):
        assert {c.angle_deg for c in cases if c.kind == kind} == {0, 45, 90}


def test_retry_diagnostics_count_overlapping_recoveries_once():
    cases = {}
    for i, passing in enumerate([{"gamma", "low_contrast"}, {"clahe"}, set(), {"sift"}]):
        cases[i, "noise", "severe", None] = {
            m: dict(success=m in passing, status="insufficient_matches" if i == 0 and m == "sift" else "ok")
            for m in METHODS
        }
    totals = retry_opportunities(cases)[-1]
    assert totals["sift_misses"] == 3
    assert totals["recovered_after_rejection"] == totals["recovered_after_bad_fit"] == 1
    assert totals["recovered_by_low_contrast"] == 1
    assert totals["recovered_by_enhancement"] == totals["recovered_by_any"] == 2
    assert totals["all_failed"] == 1
