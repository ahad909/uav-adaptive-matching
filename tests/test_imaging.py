"""Geometry, reproducibility and split-safe image processing checks."""

import json

import numpy as np
import pytest
from scipy.io import savemat

from experiments.inspect_imaging import CONFIG, inspect_pair, summarize
from src.dataset_loader import PairFiles
from src.image_degradation import conditions, degrade, motion_kernel
from src.preprocessing import CANDIDATES, EnhancementSettings, enhance
from src.quality_assessment import assess_quality, estimate_noise

CONFIG_DATA = json.loads(CONFIG.read_text())
SETTINGS = EnhancementSettings(**CONFIG_DATA["enhancements"])
CASES = list(conditions(CONFIG_DATA))


def test_condition_inventory():
    assert len(CASES) == len(set(CASES)) == 25
    assert sum(case.kind == "clean" for case in CASES) == 1
    for kind in ("blur", "combined"):
        grid = {(c.kernel, c.angle_deg) for c in CASES if c.kind == kind}
        assert grid == {(k, angle) for k in (5, 11, 21) for angle in (0, 45, 90)}
    assert [c.sigma for c in CASES if c.kind == "noise"] == [5, 15, 30]
    assert [c.brightness for c in CASES if c.kind == "darkness"] == [.8, .5, .3]


@pytest.mark.parametrize("size", [5, 11, 21])
@pytest.mark.parametrize("angle", [0, 45, 90])
def test_motion_kernel_and_impulse_alignment(size, angle):
    kernel = motion_kernel(size, angle)
    assert kernel.shape == (size, size)
    assert kernel.min() >= 0 and kernel.sum() == pytest.approx(1)
    np.testing.assert_allclose(kernel, kernel[::-1, ::-1], atol=1e-7)
    image = np.zeros((53, 65, 3), np.uint8)
    image[22, 31] = 255
    case = next(c for c in CASES if c.kind == "blur" and c.kernel == size and c.angle_deg == angle)
    filtered = degrade(image, case, seed=10, pair_id=5)[:, :, 0]
    y, x = np.indices(filtered.shape)
    assert np.average(x, weights=filtered) == pytest.approx(31)
    assert np.average(y, weights=filtered) == pytest.approx(22)
    if angle == 0:
        assert np.all(np.where(filtered)[0] == 22)
    if angle == 90:
        assert np.all(np.where(filtered)[1] == 31)
    if angle == 45:
        assert np.sum((x - 31) * (y - 22) * filtered) > 0


def test_even_motion_kernel_rejected():
    with pytest.raises(ValueError, match="odd"):
        motion_kernel(4, 0)


def test_repeatability_independent_of_generation_order_and_pair():
    frame = np.full((64, 96, 3), 125, dtype=np.uint8)
    first = {c: degrade(frame, c, seed=867, pair_id=19) for c in CASES}
    for c in reversed(CASES):
        repeat = degrade(frame, c, seed=867, pair_id=19)
        np.testing.assert_array_equal(first[c], repeat)
        assert repeat.shape == frame.shape and repeat.dtype == np.uint8
        assert not np.shares_memory(frame, repeat)
        if c.sigma:
            assert not np.array_equal(first[c], degrade(frame, c, seed=867, pair_id=20))
            assert not np.array_equal(first[c], degrade(frame, c, seed=868, pair_id=19))
        else:
            assert np.all(repeat == np.rint(125 * c.brightness))
    assert np.all(frame == 125)


def test_noise_scale_and_exposure_order():
    image = np.full((360, 480, 3), 120, np.uint8)
    case = next(c for c in CASES if c.kind == "noise" and c.sigma == 15)
    noisy = degrade(image, case, seed=867, pair_id=11)
    assert noisy.std() == pytest.approx(15, abs=.2)
    assert assess_quality(noisy)["noise_estimate"] == pytest.approx(15, abs=1)
    np.testing.assert_array_equal(noisy[:, :, 0], noisy[:, :, 1])
    combined = next(c for c in CASES if c.kind == "combined" and c.sigma == 15)
    degraded = degrade(image, combined, seed=867, pair_id=11)
    expected = np.maximum(noisy.astype(int) - 60, 0)
    np.testing.assert_allclose(degraded, expected, atol=1)


@pytest.mark.parametrize("method", CANDIDATES)
def test_candidate_keeps_native_coordinates_and_input(method):
    image = np.full((75, 101, 3), 32, np.uint8)
    image[32, 56] = 220
    original = image.copy()
    processed = enhance(image, method, SETTINGS)
    assert processed.shape == image.shape and processed.dtype == np.uint8
    assert not np.shares_memory(processed, image)
    np.testing.assert_array_equal(image, original)
    assert np.unravel_index(processed[:, :, 0].argmax(), image.shape[:2]) == (32, 56)
    if method == "identity":
        np.testing.assert_array_equal(processed, image)
    else:
        assert np.any(processed != image)


def test_image_only_indicators_and_candidate_effects():
    uniform = np.full((81, 67, 3), 55, np.uint8)
    assert assess_quality(uniform) == dict(mean_intensity=55, contrast=0,
                                           laplacian_variance=0, noise_estimate=0)
    assert enhance(uniform, "gamma", SETTINGS).mean() > 55
    noisy = np.random.default_rng(4).integers(30, 175, uniform.shape, dtype=np.uint8)
    before = assess_quality(noisy)
    assert assess_quality(enhance(noisy, "denoise", SETTINGS))["noise_estimate"] < before["noise_estimate"]
    sharpened = enhance(noisy, "sharpen", SETTINGS)
    assert assess_quality(sharpened)["laplacian_variance"] > before["laplacian_variance"]
    with pytest.raises(ValueError, match="2 x 2"):
        estimate_noise(np.ones((1, 8)))
    with pytest.raises(ValueError, match="Unknown"):
        enhance(noisy, "unknown", SETTINGS)


def test_image_experiment_without_annotations(tmp_path):
    files = PairFiles("Extreme", 19, tmp_path / "19.mat", tmp_path / "missing.mat")
    image = np.random.default_rng(7).integers(0, 256, (47, 59, 3), dtype=np.uint8)
    savemat(files.data, {"image1": image, "image2": image[::-1]})
    rows = list(inspect_pair(files, 19, CONFIG_DATA, SETTINGS))
    assert len(rows) == 125
    assert len({r["reference_sha256"] for r in rows}) == 1
    assert len({r["input_sha256"] for r in rows}) == 25
    assert all(r["input_sha256"] == r["output_sha256"] for r in rows if r["candidate"] == "identity")
    assert rows[0]["gray_rmse"] == 0
    summary = summarize(rows)
    assert len(summary) == 65
    assert all(r["rmse_delta"] == 0 for r in summary if r["candidate"] == "identity")
    blur = next(r for r in summary if r["kind"] == "blur" and r["severity"] == "mild"
                and r["candidate"] == "identity")
    angles = [r["gray_rmse"] for r in rows if r["kind"] == "blur" and r["severity"] == "mild"
              and r["candidate"] == "identity"]
    assert blur["gray_rmse"] == pytest.approx(np.mean(angles))
