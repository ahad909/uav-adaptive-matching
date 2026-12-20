"""Held-out protocol, checkpoint recovery, sample design and estimator checks."""

from dataclasses import asdict
import json

import cv2
import numpy as np
import pytest

from experiments.checkpoints import locked, read, save
from experiments.run_heldout import ALL, CONFIG, collect, evaluate, grid, inventory, measured_rows
from experiments.time_heldout import measure, sample
from experiments.summarize_heldout import summary
from src.image_degradation import conditions
from src.adaptive_matching import Matcher
from src.dataset_loader import AnnotatedPair, DEFAULT_ROOT
from src.registration import register


def test_reopen_after_partial_write_and_protect_run_identity(tmp_path):
    checkpoint = tmp_path / "case.json"
    with locked(tmp_path, {"seed": 867}) as run:
        with pytest.raises(RuntimeError, match="already"):
            with locked(tmp_path, {"seed": 867}):
                pass
        save(checkpoint, run, "case", [{"n": 1}])
        (tmp_path / ".pending-interrupted").write_text('{"unfinished":')
    with locked(tmp_path, {"seed": 867}) as resumed:
        assert read(checkpoint, resumed, "case") == [{"n": 1}]
        assert read(tmp_path / "next.json", resumed, "next") is None
        with pytest.raises(ValueError, match="incompatible"):
            read(checkpoint, resumed, "other")
        checkpoint.write_text(checkpoint.read_text().replace('"n": 1', '"n": 2'))
        with pytest.raises(ValueError, match="Damaged"):
            read(checkpoint, resumed, "case")
    with pytest.raises(ValueError, match="changed"):
        with locked(tmp_path, {"seed": 869}):
            pass


@pytest.mark.skipif(not DEFAULT_ROOT.exists(), reason="SUIRD is not installed")
def test_full_test_inventory_and_resume(tmp_path):
    pairs = inventory()
    items = grid(pairs)
    assert len(items) == len({i[0] for i in items}) == 875
    assert len({i[1].number for i in items}) == 35
    assert len({i[2] for i in items}) == 32
    config = json.loads(CONFIG.read_text())
    trials = list(sample(pairs, config))
    assert trials == list(sample(pairs, config))
    assert len({t[1] for t in trials}) == len(trials) == 15
    assert len({(t[3].kind, t[3].severity) for t in trials}) == 13
    key, f, group, hashes, case = items[0]
    rows = [dict(method=m, pair=f.number, group=group, input_sha256="raw",
                 reference_sha256=hashes[1], **asdict(case)) for m in ALL]
    path = tmp_path / f"{key}.json"
    save(path, "id", key, rows)
    saved, pending = collect(tmp_path, "id", items[:3])
    assert saved == rows and pending == items[1:3]
    save(path, "id", key, rows[:-1])
    with pytest.raises(ValueError, match="Invalid grid"):
        collect(tmp_path, "id", items[:3])


def test_magsac_only_changes_estimator():
    image = np.random.default_rng(3).integers(0, 256, (140, 200, 3), dtype=np.uint8)
    normal = register(image, image, "SIFT")
    other = register(image, image, "SIFT", estimator="magsac")
    assert np.array_equal(normal.source, other.source)
    assert np.array_equal(normal.target, other.target)
    assert np.allclose(other.homography, np.eye(3), atol=1e-4)
    with pytest.raises(ValueError, match="estimator"):
        register(image, image, "SIFT", estimator="unknown")


def test_summary_balances_families_and_counts_failures():
    cases = {}
    for c in conditions(json.loads(CONFIG.read_text())):
        rows = {}
        for method in ALL:
            passed = c.kind == "noise" and method == "adaptive"
            rows[method] = dict(success=str(passed), status="ok" if passed else "no_model",
                                within_5px=float(passed), within_3px=float(passed), attempts=1,
                                median_px=1 if passed else None, p90_px=2 if passed else None)
        cases[12, c.kind, c.severity, c.angle_deg] = rows
    result, individual = summary(cases, {12: 12})
    overall = {r["method"]: r for r in result if r["kind"] == "degraded"}
    assert overall["adaptive"]["success"] == pytest.approx(.25)
    assert overall["adaptive"]["no_model"] == 21
    assert overall["sift"]["adaptive_gained"] == 3
    assert overall["sift"]["delta_low"] == pytest.approx(.25)
    assert len(individual) == 10


@pytest.mark.parametrize("textured", [False, True])
def test_fixed_bank_matches_live_selection_and_keeps_rejections(textured):
    cv2.setNumThreads(1)
    image = np.zeros((140, 200, 3), dtype=np.uint8)
    if textured:
        image[:] = np.random.default_rng(3).integers(0, 256, image.shape, dtype=np.uint8)
    points = np.array([[10., 30.], [50., 80.]])
    pair = AnnotatedPair(image, image, points, points, np.ones(2, dtype=bool))
    matcher = Matcher.load()
    fits, _, decisions = evaluate(image, image, matcher)
    rows = measured_rows(fits, decisions, pair)
    assert len(rows) == 10 and set(rows) == set(ALL)
    for m, row in rows.items():
        assert row["success"] == textured
        expected = {k: str(v) if v is not None else "" for k, v in row.items()}
        timed = measure(image, pair, matcher, m, expected)
        assert timed["attempts"] == row["attempts"]
        if not textured:
            assert not row["winner"] and row["median_px"] is None
            assert row["within_5px"] == 0
