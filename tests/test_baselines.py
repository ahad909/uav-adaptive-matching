"""Checks for the split, image-only matching and independent scoring."""

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

from experiments.run_baselines import MANIFEST, development_pairs, paired_summary
from src.dataset_loader import AnnotatedPair, PairFiles
from src.evaluation import score_checkpoints
from src.geometry import forward_errors, symmetric_errors
from src.registration import match_locations, register


def test_manifest_groups_and_inventory(tmp_path):
    with MANIFEST.open() as stream:
        rows = list(csv.DictReader(stream))
    files = [PairFiles(r["category"], int(r["pair"]), Path("a"), Path("b")) for r in rows]
    dev = development_pairs(files)
    assert len(dev) == 15
    assert len({group for _, group in dev}) == 13
    assert {f.number for f, _ in dev} == {11, 17, 19, 30, 33, 38, 40, 41, 43, 45, 57, 58, 60, 71, 77}
    with pytest.raises(ValueError, match="inventory"):
        development_pairs(files[:-1])
    modified = tmp_path / "overlap.csv"
    modified.write_text(MANIFEST.read_text().replace("30,HorizontalRotation,17,development",
                                                     "30,HorizontalRotation,17,test"))
    with pytest.raises(ValueError, match="inconsistent"):
        development_pairs(files, modified)


@pytest.mark.parametrize("method", ["SIFT", "ORB"])
def test_register_known_translation(method):
    rng = np.random.default_rng(456)
    gray = rng.integers(0, 256, (320, 440), dtype=np.uint8)
    frame = cv2.cvtColor(cv2.GaussianBlur(gray, (3, 3), .8), cv2.COLOR_GRAY2RGB)
    warp = np.float64([[1, 0, 11], [0, 1, -8]])
    reference = cv2.warpAffine(frame, warp, (440, 320))
    result = register(frame, reference, method)
    assert result.status == "ok"
    samples = np.float32([[50, 60], [200, 200], [390, 280]])
    assert np.max(forward_errors(result.homography, samples, samples + [11, -8])) < 1
    assert result.inliers.sum() >= 8
    assert result.hull1 > 0 and result.hull2 > 0


@pytest.mark.parametrize("method", ["SIFT", "ORB"])
def test_textureless_failure(method):
    image = np.zeros((200, 300, 3), np.uint8)
    result = register(image, image, method)
    assert result.status == "insufficient_matches"
    assert result.homography is None
    assert not result.inliers.any()


def test_strict_ratio_and_spatial_uniqueness():
    xy = np.float32([[5, 4], [6, 7], [6.2, 7.1], [7, 8]])
    source = xy, np.float32([[0], [1], [10], [15]])
    target = xy[:3], np.float32([[0], [10], [20]])
    src, dst = match_locations(source, target, cv2.NORM_L2, .75)
    # Targets 1 and 2 round to the same pixel. A distance tie at 15 must also fail.
    assert len(src) == len(dst) == 2
    np.testing.assert_array_equal(src, xy[[0, 2]])
    empty, _ = match_locations(source, (xy[:1], np.float32([[0]])), cv2.NORM_L2, .75)
    assert empty.shape == (0, 2)


def test_checkpoint_scoring_respects_labels_thresholds_and_failures():
    a = np.zeros((11, 2))
    b = a.copy()
    b[-3:, 0] = [5, 50, 1000]
    pair = AnnotatedPair(None, None, a, b, np.arange(11) < 10)
    scores = score_checkpoints(np.eye(3), pair)
    assert scores["success"] and scores["checkpoints"] == 10
    assert scores["within_3px"] == .8 and scores["within_5px"] == .9
    assert scores["p90_px"] == 5
    assert scores["mean_px"] == 5.5
    failed = score_checkpoints(None, pair)
    assert failed["median_px"] is None
    assert not failed["success"] and failed["within_5px"] == 0


def test_symmetric_distance_and_point_at_infinity():
    xy = np.float64([[1, 1]])
    assert symmetric_errors(np.diag([2, 2, 1]), xy, xy)[0] == pytest.approx(np.sqrt(1.25))
    horizon = np.float64([[1, 0, 0], [0, 1, 0], [0, 1, -1]])
    assert np.isinf(forward_errors(horizon, xy, xy)[0])


def test_bootstrap_resamples_groups_together():
    rows = []
    for pair, group, value in [(1, 1, 0), (2, 1, 1), (3, 2, .5)]:
        for method in ("SIFT", "ORB"):
            score = value if method == "SIFT" else 0
            rows.append(dict(pair=pair, group=group, method=method, within_3px=score,
                             within_5px=score, runtime_ms=score, success=score))
    for metric in paired_summary(rows):
        assert metric["sift_minus_orb"] == metric["ci_low"] == metric["ci_high"] == .5
