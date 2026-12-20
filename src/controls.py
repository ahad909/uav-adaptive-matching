"""Historical comparators and fixed controls with one RGB convention."""
import cv2

from legacy.adaptive import adaptive_register
from src.adaptive_matching import Matcher, METHODS, LOW, STANDARD, select, Evidence, run_candidate
from src.quality_assessment import assess_quality
from src.registration import Registration, register, fit

ORIGINAL = Matcher.load()
CONTROLS = (*METHODS, 'orb', 'magsac', 'sensitive_magsac', 'original', 'parent')


def control(a, b, name, cache=None):
    """Cache is local to one pair. Omit it when timing independent methods."""
    if cache is None:
        cache = {}
    if name in cache:
        return cache[name]
    cv2.setRNGSeed(ORIGINAL.seed)
    if name == 'parent':
        r = adaptive_register(cv2.cvtColor(a, cv2.COLOR_RGB2BGR), cv2.cvtColor(b, cv2.COLOR_RGB2BGR))
        result = Registration(r.p1, r.p2, r.p1, r.p2, r.inliers, r.H, r.status)
        attempts = len(r.trace)
    elif name == 'original':
        def observe(key):
            return Evidence.from_result(control(a, b, key, cache)[0])
        decision = select(assess_quality(a), ORIGINAL.policy, observe)
        attempts = len(decision.attempts)
        result = cache[decision.winner][0] if decision.winner else None
    else:
        attempts = 1
        if name == 'orb':
            result = register(a, b, 'ORB')
        elif name in ('magsac', 'sensitive_magsac'):
            base, settings = ('sift', STANDARD) if name == 'magsac' else ('low_contrast', LOW)
            if base in cache:
                r = cache[base][0]
                result = fit(a, b, r.source, r.target, settings, 'magsac', r.keypoints1, r.keypoints2)
            else:
                result = register(a, b, 'SIFT', settings, estimator='magsac')
        else:
            result = run_candidate(a, b, name, ORIGINAL.enhancements)[0]
    cache[name] = result, attempts
    return cache[name]
