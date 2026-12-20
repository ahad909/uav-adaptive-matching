"""Feature detection, matching and robust homography estimation with timings."""
from dataclasses import dataclass, field
from time import perf_counter

import cv2
import numpy as np

from legacy.enhancement import ENHANCE


@dataclass(frozen=True)
class Method:
    name: str
    detector: str = "sift"            # "sift" or "orb"
    enhance: str = "none"             # a key of enhancement.ENHANCE
    contrast: float = 0.04            # SIFT contrast threshold (0.04 = OpenCV default)
    n_features: int = 5000            # ORB only; OpenCV's default of 500 is very low
    ratio: float = 0.75               # Lowe's ratio test
    estimator: int = cv2.RANSAC       # or cv2.USAC_MAGSAC
    thresh: float = 3.0               # inlier threshold in pixels
    max_iters: int = 5000
    confidence: float = 0.999


@dataclass
class Result:
    H: np.ndarray | None
    p1: np.ndarray                    # matches left after the ratio test
    p2: np.ndarray
    inliers: np.ndarray               # boolean, per match
    n_keypoints: tuple = (0, 0)
    times: dict = field(default_factory=dict)   # seconds: enhance, detect, match, estimate


def to_gray(img):
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def make_detector(m):
    if m.detector == "sift":
        return cv2.SIFT_create(contrastThreshold=m.contrast)
    return cv2.ORB_create(nfeatures=m.n_features)


def ratio_matches(d1, d2, m):
    norm = cv2.NORM_L2 if m.detector == "sift" else cv2.NORM_HAMMING
    if d1 is None or d2 is None or len(d1) < 2 or len(d2) < 2:
        return np.empty((0, 2), int)
    knn = cv2.BFMatcher(norm).knnMatch(d1, d2, k=2)
    return np.array([(a.queryIdx, a.trainIdx) for a, b in knn
                     if a.distance < m.ratio * b.distance], int).reshape(-1, 2)


def estimate(p1, p2, m, seed=0):
    """Robust homography. The match order is shuffled by seed, because OpenCV's own random
    generator is fixed and would otherwise hide run-to-run variation."""
    none = np.zeros(len(p1), bool)
    if len(p1) < 4:
        return None, none
    order = np.random.default_rng(seed).permutation(len(p1))
    H, mask = cv2.findHomography(p1[order], p2[order], m.estimator, m.thresh,
                                 maxIters=m.max_iters, confidence=m.confidence)
    if H is None or not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-12:
        return None, none
    inliers = none.copy()
    inliers[order] = mask.ravel() > 0
    return H, inliers


def extract(img1, img2, m):
    """Enhance, detect and match. Returns p1, p2, keypoint counts and times."""
    t0 = perf_counter()
    g1, g2 = (ENHANCE[m.enhance](to_gray(i)) for i in (img1, img2))
    t1 = perf_counter()
    det = make_detector(m)
    (k1, d1), (k2, d2) = (det.detectAndCompute(g, None) for g in (g1, g2))
    t2 = perf_counter()
    idx = ratio_matches(d1, d2, m)
    p1 = np.array([k1[i].pt for i in idx[:, 0]], float).reshape(-1, 2)
    p2 = np.array([k2[i].pt for i in idx[:, 1]], float).reshape(-1, 2)
    t3 = perf_counter()
    return p1, p2, (len(k1), len(k2)), dict(enhance=t1 - t0, detect=t2 - t1, match=t3 - t2)


def finish(matches, m, seed=0):
    """Estimate the homography from the output of extract()."""
    p1, p2, n_kp, times = matches
    t = perf_counter()
    H, inl = estimate(p1, p2, m, seed)
    return Result(H, p1, p2, inl, n_kp, dict(times, estimate=perf_counter() - t))


def register(img1, img2, m, seed=0):
    return finish(extract(img1, img2, m), m, seed)
