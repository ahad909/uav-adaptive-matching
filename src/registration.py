"""Image-only feature matching. No access to dataset IDs or annotations."""

from dataclasses import dataclass

import cv2
import numpy as np

from src.geometry import forward_errors, hull_fraction, symmetric_errors


@dataclass(frozen=True)
class Settings:
    features: int = 3000
    ratio: float = 0.75
    ransac_px: float = 3.0
    iterations: int = 5000
    confidence: float = 0.995
    min_inliers: int = 8
    min_hull: float = 0.005
    sift_contrast: float = 0.04


@dataclass
class Registration:
    keypoints1: np.ndarray
    keypoints2: np.ndarray
    source: np.ndarray
    target: np.ndarray
    inliers: np.ndarray
    homography: np.ndarray | None = None
    status: str = "insufficient_matches"
    hull1: float = 0.0
    hull2: float = 0.0
    inlier_symmetric_px: float | None = None


def extract(image, detector):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    keypoints, descriptors = detector.detectAndCompute(gray, None)
    return np.array([k.pt for k in keypoints], dtype=np.float32).reshape(-1, 2), descriptors


def match_locations(first, second, norm, ratio):
    """Apply the two-neighbour ratio test and keep one match per pixel on either side."""
    xy1, desc1 = first
    xy2, desc2 = second
    if desc1 is None or desc2 is None or len(desc2) < 2:
        return xy1[:0], xy2[:0]

    neighbours = cv2.BFMatcher(norm).knnMatch(desc1, desc2, k=2)
    accepted = [(m.distance / n.distance, m.queryIdx, m.trainIdx)
                for m, n in neighbours if m.distance < ratio * n.distance]
    source_pixels, target_pixels = set(), set()
    src, dst = [], []
    for _, i, j in sorted(accepted):
        left = tuple(xy1[i].round())
        right = tuple(xy2[j].round())
        if left in source_pixels or right in target_pixels:
            continue
        source_pixels.add(left)
        target_pixels.add(right)
        src.append(i)
        dst.append(j)
    return xy1[src], xy2[dst]


def register(image1, image2, method, settings=Settings(), *, estimator="ransac"):
    """Map image1 to image2. Return diagnostics even if no valid model survives."""
    if estimator not in {"ransac", "magsac"}:
        raise ValueError(f"Unknown homography estimator: {estimator}")
    if method == "SIFT":
        detector = cv2.SIFT_create(nfeatures=settings.features, contrastThreshold=settings.sift_contrast)
        norm = cv2.NORM_L2
    elif method == "ORB":
        detector = cv2.ORB_create(nfeatures=settings.features)
        norm = cv2.NORM_HAMMING
    else:
        raise ValueError(f"Unknown detector: {method}")

    first = extract(image1, detector)
    second = extract(image2, detector)
    src, dst = match_locations(first, second, norm, settings.ratio)
    return fit(image1, image2, src, dst, settings, estimator, first[0], second[0])


def fit(image1, image2, src, dst, settings, estimator, keypoints1=None, keypoints2=None):
    """Estimate and validate geometry from an already matched set."""
    if estimator not in {"ransac", "magsac"}:
        raise ValueError(estimator)
    result = Registration(src if keypoints1 is None else keypoints1,
                          dst if keypoints2 is None else keypoints2,
                          src, dst, np.zeros(len(src), dtype=bool))
    if len(src) < max(4, settings.min_inliers):
        return result

    h, mask = cv2.findHomography(
        src, dst, cv2.RANSAC if estimator == "ransac" else cv2.USAC_MAGSAC, settings.ransac_px,
        maxIters=settings.iterations, confidence=settings.confidence,
    )
    if h is None or mask is None or not np.isfinite(h).all() or np.linalg.cond(h) > 1e12:
        result.status = "invalid_model"
        return result

    # Recheck the returned mask against the final refined transform.
    result.inliers = mask.ravel().astype(bool) & (forward_errors(h, src, dst) <= settings.ransac_px)
    a, b = src[result.inliers], dst[result.inliers]
    result.hull1 = hull_fraction(a, image1)
    result.hull2 = hull_fraction(b, image2)
    if len(a) < settings.min_inliers:
        result.status = "insufficient_inliers"
    elif min(result.hull1, result.hull2) < settings.min_hull:
        result.status = "concentrated_inliers"
    else:
        result.inlier_symmetric_px = float(np.median(symmetric_errors(h, a, b)))
        result.homography = h
        result.status = "ok"
    return result
