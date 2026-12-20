import numpy as np
from experiments.benchmark import fixed_fits
from experiments.conditions import cases, WARPS
from src.controls import control, CONTROLS


def test_cached_controls_are_identical():
    image = np.random.default_rng(1).integers(0,256,size=(150,200,3),dtype=np.uint8)
    b = np.roll(image, 8, axis=1)
    results = fixed_fits(image,b)
    for name in CONTROLS:
        r, attempts = results[name]
        q, count = control(image,b,name)
        assert attempts == count
        assert (r is None) == (q is None)
        if r is not None:
            assert np.array_equal(r.homography,q.homography)
            assert np.array_equal(r.source,q.source)


def test_study_design():
    items = list(cases())
    assert len(items)==len(set(items))==53
    assert len([x for x in items if x.family in WARPS]) == 5
    for level in range(1,6):
        assert sum(x.level==level and x.family!='both' for x in items)==9
