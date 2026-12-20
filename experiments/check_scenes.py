"""Image-only screen for possible scene reuse across distinct SUIRD pair IDs."""

from itertools import combinations

import cv2
import numpy as np
from scipy.io import loadmat

from src.dataset_loader import discover_pairs


def screen_features(image, detector):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    keys, desc = detector.detectAndCompute(gray, None)
    xy = np.float32([key.pt for key in keys])
    # RootSIFT reduces the influence of a few large gradient bins.
    return xy, np.sqrt(desc / np.maximum(desc.sum(axis=1, keepdims=True), 1))


def overlap_support(first, second, matcher):
    xy1, desc1 = first
    xy2, desc2 = second
    matches = matcher.knnMatch(desc1, desc2, k=2)
    good = [m for m, n in matches if m.distance < 0.78 * n.distance]
    if len(good) < 8:
        return 0
    a = xy1[[m.queryIdx for m in good]]
    b = xy2[[m.trainIdx for m in good]]
    # Repeated scales or orientations at one pixel count once.
    _, unique = np.unique(b.round(), axis=0, return_index=True)
    _, distinct = np.unique(a[unique].round(), axis=0, return_index=True)
    idx = unique[distinct]
    if len(idx) < 8:
        return 0
    _, mask = cv2.findHomography(a[idx], b[idx], cv2.RANSAC, 4.0, maxIters=500)
    return int(mask.sum()) if mask is not None else 0


def main():
    cv2.setNumThreads(4)
    cv2.setRNGSeed(867)
    detector = cv2.SIFT_create(nfeatures=600)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    features = {}
    for pair in discover_pairs():
        images = loadmat(pair.data, variable_names=["image1", "image2"])
        for side in (1, 2):
            features[pair.number, side] = screen_features(images[f"image{side}"], detector)

    checked = 0
    flagged = 0
    for left, right in combinations(features, 2):
        if left[0] == right[0]:
            continue
        checked += 1
        support = overlap_support(features[left], features[right], matcher)
        if support >= 8:
            print(f"Review {left} and {right}: {support} distinct inliers")
            flagged += 1
    print(f"Checked {checked} cross-pair frame combinations. Flagged {flagged} for review.")


if __name__ == "__main__":
    main()
