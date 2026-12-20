"""Deterministic image perturbations and known geometry for evaluation only."""
from dataclasses import dataclass
from itertools import product

import cv2
import numpy as np

from src.image_degradation import Condition, degrade
from src.geometry import forward_errors

LEVELS = [(5, .8, 5), (11, .5, 15), (21, .3, 30), (31, .15, 50), (41, .08, 75)]
WARPS = ('translation', 'rotation', 'scaling', 'perspective', 'mixed')


@dataclass(frozen=True)
class Case:
    family: str
    level: int = 0
    repeat: int = 0


def cases():
    yield Case('clean')
    for level in range(1, 6):
        for family, times in [('blur', 3), ('darkness', 1), ('noise', 2), ('combined', 3)]:
            for i in range(times):
                yield Case(family, level, i)
    yield Case('both', 2)
    yield Case('both', 5)
    for name in WARPS:
        yield Case(name)


def perturb(image, number, case, side=0):
    k, gain, noise = LEVELS[case.level - 1]
    family = 'combined' if case.family == 'both' else case.family
    blur = family in ('combined', 'blur')
    c = Condition(family, str(case.level), k if blur else 1,
                  (0, 45, 90)[(case.repeat + side) % 3] if blur else None,
                  gain if family in ('combined', 'darkness') else 1.,
                  noise if family in ('combined', 'noise') else 0.)
    seed = 867 + 100 * case.level + 10 * side + case.repeat
    return degrade(image, c, seed=seed, pair_id=number)


def known(image, family):
    h, w = image.shape[:2]
    angle = 18 if family in ('rotation', 'mixed') else 0
    scale = .78 if family in ('scaling', 'mixed') else 1
    matrix = np.eye(3)
    matrix[:2] = cv2.getRotationMatrix2D(((w-1)/2, (h-1)/2), angle, scale)
    if family in ('translation', 'mixed'):
        matrix[:2, 2] += [37, -19]
    if family in ('perspective', 'mixed'):
        matrix[2, :2] = [.16/w, -.07/h]
    target = cv2.warpPerspective(image, matrix, (w, h))
    valid = cv2.warpPerspective(np.ones((h, w), np.uint8), matrix, (w, h),
                                flags=cv2.INTER_NEAREST)
    return target, (matrix, valid)


def inputs(pair, number, case):
    a, b = pair.image1, pair.image2
    if case.family == 'clean':
        return a, b, None
    if case.family in WARPS:
        target, truth = known(a, case.family)
        if case.family == 'mixed':
            a = perturb(a, number, Case('combined', 2))
        return a, target, truth
    if case.family == 'both':
        b = perturb(b, number, case, side=1)
    return perturb(a, number, case), b, None


def warp_metrics(result, truth):
    matrix, valid = truth
    h, w = valid.shape
    grid = np.array(list(product(range(10, w, 20), range(10, h, 20))), float)
    projected = cv2.perspectiveTransform(grid[:, None], matrix)[:, 0]
    def inside(xy):
        return ((xy >= 0) & (xy <= [w-1, h-1])).all(axis=1)
    visible = inside(projected)
    out = dict(grid_median=None, grid_success=False)
    if result is not None and result.homography is not None:
        errors = forward_errors(result.homography, grid[visible], projected[visible])
        out.update(grid_median=float(np.median(errors)), grid_success=bool((errors <= 5).mean() >= .9))
    errors = np.empty(0)
    good = inliers = np.zeros(0, bool)
    if result is not None and len(result.source):
        a, b = result.source, result.target
        expected = cv2.perspectiveTransform(a[:, None].astype(float), matrix)[:, 0]
        x, y = np.rint(b).astype(int).T
        good = inside(expected) & inside(b) & (valid[y.clip(0, h-1), x.clip(0, w-1)] > 0)
        errors = forward_errors(matrix, a, b)
        inliers = result.inliers if result.homography is not None else np.zeros(len(a), bool)
    out['excluded'] = int((~good).sum())
    for stage, mask in [('tentative', good), ('verified', good & inliers)]:
        out[stage] = int(mask.sum())
        for tolerance in (3, 5):
            count = int((errors[mask] <= tolerance).sum())
            out[f'{stage}_correct{tolerance}'] = count
            out[f'{stage}_precision{tolerance}'] = count / int(mask.sum()) if mask.any() else None
    return out
