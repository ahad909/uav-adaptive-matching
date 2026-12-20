"""Error measures for homographies and fundamental matrices, in pixels."""
import cv2
import numpy as np


def warp(H, pts):
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 2)


def homography_error(H, p1, p2):
    """Symmetric transfer error: average of the forward and backward distance."""
    fwd = np.linalg.norm(warp(H, p1) - p2, axis=1)
    bwd = np.linalg.norm(warp(np.linalg.inv(H), p2) - p1, axis=1)
    return (fwd + bwd) / 2


def epipolar_error(F, p1, p2):
    """Average distance of each point to its epipolar line, over both images."""
    h1 = np.c_[p1, np.ones(len(p1))]
    h2 = np.c_[p2, np.ones(len(p2))]
    l2, l1 = h1 @ F.T, h2 @ F
    num = np.abs(np.sum(h2 * l2, axis=1))
    return (num / np.hypot(l2[:, 0], l2[:, 1]) + num / np.hypot(l1[:, 0], l1[:, 1])) / 2


def fit_homography(p1, p2, robust=False, thresh=3.0):
    method = cv2.USAC_MAGSAC if robust else 0
    cv2.setRNGSeed(0)
    H, _ = cv2.findHomography(p1, p2, method, thresh, maxIters=10000, confidence=0.9999)
    return H


def fit_fundamental(p1, p2, robust=False, thresh=1.5):
    cv2.setRNGSeed(0)
    if robust:
        F, _ = cv2.findFundamentalMat(p1, p2, cv2.USAC_MAGSAC, thresh, 0.9999, 10000)
    else:
        F, _ = cv2.findFundamentalMat(p1, p2, cv2.FM_8POINT)
    return F


# Labelled-correct matches further than this from the robust homography are treated as
# labelling mistakes. It is loose on purpose: real 3D effects in SUIRD stay below it.
LABEL_ERROR_PX = 10.0


def reference(pair):
    """Evaluation reference for a pair: (H, checkpoints1, checkpoints2).

    Uses ground-truth labels, so it is for evaluation only, never for the adaptive method.
    """
    H = fit_homography(pair.gt1, pair.gt2, robust=True)
    keep = homography_error(H, pair.gt1, pair.gt2) <= LABEL_ERROR_PX
    c1, c2 = pair.gt1[keep], pair.gt2[keep]
    return fit_homography(c1, c2), c1, c2
