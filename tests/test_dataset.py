"""Loader invariants and regression checks for the annotation diagnostic."""

import numpy as np
import pytest
from scipy.io import savemat

from experiments.inspect_dataset import forward_errors, grouped_folds, held_out_errors
from src.dataset_loader import DEFAULT_ROOT, discover_pairs, load_pair


@pytest.fixture
def sample(tmp_path):
    folder = tmp_path / "Extreme"
    points = folder / "points_mats"
    labels = folder / "ground_truth_mats"
    points.mkdir(parents=True)
    labels.mkdir()
    image = np.zeros((5, 9, 3), dtype=np.uint8)
    xy = np.array([[0., 0.], [7.5, 3.1], [8., 4.]])
    data = dict(image1=image, image2=image + 10, point1=xy, point2=xy[::-1])
    savemat(points / "12.mat", data)
    savemat(labels / "12-Completed.mat", {"GroundTruth": [[1], [0], [1]]})
    return discover_pairs(tmp_path)[0], data


def test_native_xy_and_label_alignment(sample):
    files, data = sample
    pair = load_pair(files)
    assert files.number == 12 and files.category == "Extreme"
    np.testing.assert_array_equal(pair.point1, data["point1"])
    np.testing.assert_array_equal(pair.point2, data["point2"])
    np.testing.assert_array_equal(pair.image2, data["image2"])
    np.testing.assert_array_equal(pair.correct, [True, False, True])
    assert pair.correct.dtype == bool


@pytest.mark.parametrize("labels", [[[1], [2], [0]], [[1], [0]], [[1, 0, 1]]])
def test_invalid_labels(sample, labels):
    files, _ = sample
    savemat(files.labels, {"GroundTruth": labels})
    with pytest.raises(ValueError):
        load_pair(files)


@pytest.mark.parametrize("xy", [[-1, 0], [0, 5], [9, 3], [np.nan, 1]])
def test_invalid_point(sample, xy):
    files, data = sample
    data["point1"][1] = xy
    savemat(files.data, data)
    with pytest.raises(ValueError, match="point1"):
        load_pair(files)


def test_missing_partner(tmp_path, sample):
    files, _ = sample
    files.labels.rename(files.labels.with_name("13-Completed.mat"))
    with pytest.raises(ValueError, match="Unpaired"):
        discover_pairs(tmp_path)


def test_repeated_targets_never_cross_folds():
    xy = np.arange(40).reshape(20, 2)
    fold = grouped_folds(np.vstack([xy, xy]), seed=45)
    np.testing.assert_array_equal(fold[:20], fold[20:])
    assert len(np.unique(fold)) == 5


def test_known_translation_and_direction():
    source = np.random.default_rng(9).uniform(0, 500, (80, 2))
    target = source + [17, -21]
    errors, failures = held_out_errors(source, target, seed=13)
    assert failures == 0 and np.max(errors) < 1e-3
    np.testing.assert_allclose(forward_errors(np.eye(3), source, target), np.hypot(17, 21))


def test_degenerate_fit_is_counted():
    xy = np.column_stack([np.arange(20, dtype=float), np.zeros(20)])
    errors, failures = held_out_errors(xy, xy, seed=123)
    assert failures == 5 and np.isinf(errors).all()


@pytest.mark.skipif(not DEFAULT_ROOT.exists(), reason="SUIRD download required for integration check")
def test_local_v1_inventory_and_pair_12():
    files = discover_pairs()
    assert len(files) == 50
    pair = load_pair(next(f for f in files if f.number == 12))
    assert pair.image1.shape == pair.image2.shape == (600, 800, 3)
    assert len(pair.correct) == 1178 and pair.correct.sum() == 801
