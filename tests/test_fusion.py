from dataclasses import replace
import cv2
import numpy as np
import pytest
from experiments.conditions import cases, warp_metrics, known
from src.fusion import Config, choose, distinct, register, plausible, order
from src.registration import Registration

CFG = Config('magsac', 'mixed', .75, .45, 3)


def test_gates():
    assert choose([None, .44, .4, .9], CFG) == (None, 3)
    assert choose([.5, .4, .5, .9], CFG) == (0, 3)
    assert choose([.8, .9], CFG) == (0, 1)
    assert choose([.8, .9], CFG, True) == (1, 2)
    assert choose([None] * 6, CFG, True) == (None, 6)
    with pytest.raises(ValueError):
        replace(CFG, accept=.8)


def test_conflicting_locations():
    pool = np.array([[.2, 0, 0, 8, 8], [.1, 0, 0, 16, 16], [.3, 4, 4, 16, 16]])
    a, b = distinct(pool)
    assert len(a) == 1
    assert np.array_equal(b, distinct(pool[::-1])[1])
    assert b.tolist() == [[16,16]]


def test_shared_prefix_and_reuse():
    a = np.random.default_rng(8).integers(0, 255, (190, 250, 3), dtype=np.uint8)
    b = np.roll(a, 5, axis=0)
    r, decision = register(a, b, CFG)
    full, trace = register(a, b, CFG, True)
    uncached, other = register(a, b, replace(CFG, reuse=False), True)
    assert decision['trace'] == trace['trace'][:decision['attempts']]
    assert trace == other and len(trace['trace']) == 6
    assert np.allclose(full.homography, uncached.homography)
    assert np.allclose(r.homography[1,2], 5, atol=.2)
    assert not plausible(np.diag([-1.,1,1]), r.source, a, b)
    assert len(set(order(a))) == 6
    assert register(a*0, b, CFG)[0] is None


def test_precision_visibility_and_denominator():
    assert len(list(cases())) == 53
    image = np.zeros((100, 150, 3), np.uint8)
    _, truth = known(image, 'translation')
    a = np.array([[10.,30.],[50.,40.],[145.,60.],[30.,40.]])
    b = np.array([[47.,11.],[91.,21.],[90.,60.],[5.,25.]])
    r = Registration(a, b, a, b, np.array([True,False,True,False]), truth[0])
    m = warp_metrics(r, truth)
    assert m['tentative'] == m['excluded'] == 2
    assert m['tentative_precision3'] == .5 and m['tentative_precision5'] == 1
    assert m['verified_precision3'] == 1
    assert warp_metrics(None, truth)['tentative_precision3'] is None
