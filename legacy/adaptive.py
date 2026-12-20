"""The proposed method: geometry-feedback adaptive feature matching.

1. Detect SIFT keypoints once with a sensitive threshold. Match only the strong ones first.
2. Estimate a homography (MAGSAC) and judge it from the matches alone: it must be geometrically
   plausible, and is scored by its number of distinct agreeing matches.
3. Reliable enough: stop. Otherwise add evidence step by step: all keypoints, then matches from
   CLAHE-enhanced and then denoised copies of the images.
4. Return the most reliable result, or report failure if none is reliable.

Frozen after step 4 (tuning pairs only). Ordering the enhancements by measured image quality and
scoring by predicted error were tested there and did not help; they remain as ablation options.
"""
from dataclasses import dataclass, field, replace
from time import perf_counter

import cv2
import numpy as np

from legacy.enhancement import ENHANCE, noise_sigma
from legacy.matching import Method, Result, estimate, to_gray
from legacy.reliability import measures

STRONG = 0.04            # OpenCV's default SIFT contrast threshold
SENSITIVE = 0.01
OCTAVE_LAYERS = 3        # OpenCV compares response * layers with the threshold
MAGSAC = Method("magsac", estimator=cv2.USAC_MAGSAC, max_iters=100000)


@dataclass(frozen=True)
class Config:
    """Thresholds apply to the unreliability below, where lower is better.

    count:     1 / distinct agreeing matches. stop 1/20 = stop with more than 20 such matches;
               accept 1/10 = report failure unless there are more than 10.
    predicted: predicted error of the homography in px (needs min_significance as well).
    ratio:     1 - inlier ratio.
    """
    name: str = "Adaptive (proposed)"
    stages: tuple = ("strong", "sensitive", "clahe", "denoise")
    score: str = "count"
    stop: float = 1 / 20
    accept: float = 1 / 10
    min_significance: float = 8.0  # -log10 of the chance of such agreement arising at random
    noise_limit: float = 10.0      # for "by quality" stages: above this noise, denoise first
    merge: bool = True             # add new matches to the earlier ones


def unreliability(m, cfg):
    """Lower is better; infinite means unusable."""
    if not m["plausible"] or m["count"] == 0:
        return np.inf
    if cfg.score == "ratio":
        return 1 - m["ratio"]
    if cfg.score == "count":
        return 1 / m["count"]
    return m["predicted"] if m["significance"] > cfg.min_significance else np.inf


class Features:
    """SIFT features of both images for one enhancement."""

    def __init__(self, grays, enhance="none"):
        sift = cv2.SIFT_create(contrastThreshold=SENSITIVE)
        self.f = []
        for g in grays:
            k, d = sift.detectAndCompute(ENHANCE[enhance](g), None)
            self.f.append((np.array([p.pt for p in k], float).reshape(-1, 2),
                           np.array([p.response for p in k]), d))

    def match(self, ratio, strong_only=False):
        sel = [np.where(r * OCTAVE_LAYERS >= STRONG)[0] if strong_only else np.arange(len(r))
               for _, r, _ in self.f]
        if min(map(len, sel)) < 2:
            return np.empty((0, 2)), np.empty((0, 2))
        (p1, _, d1), (p2, _, d2) = self.f
        knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1[sel[0]], d2[sel[1]], k=2)
        ij = np.array([(a.queryIdx, a.trainIdx) for a, b in knn if a.distance < ratio * b.distance],
                      int).reshape(-1, 2)
        return p1[sel[0][ij[:, 0]]], p2[sel[1][ij[:, 1]]]


def merge(a, b):
    """Union of two match lists without near-identical repeats."""
    p = np.vstack([np.c_[a[0], a[1]], np.c_[b[0], b[1]]])
    _, i = np.unique(p.round(), axis=0, return_index=True)
    return p[i, :2], p[i, 2:]


@dataclass
class AdaptiveResult(Result):
    status: str = "failed"             # "ok" or "failed"
    stage: str = ""                    # stage that gave the returned result
    uncertainty: float = np.inf
    trace: list = field(default_factory=list)


def option_matches(grays, option, cache):
    """Matches for one option and the seconds they cost. The cache only speeds up experiments:
    a repeated option is charged its original time."""
    base_option = option in ("strong", "sensitive")
    if base_option and "base" not in cache:
        t = perf_counter()
        cache["base"] = Features(grays), perf_counter() - t
    if option not in cache:
        t = perf_counter()
        if base_option:
            new = cache["base"][0].match(0.75 if option == "strong" else 0.8, option == "strong")
        else:
            new = Features(grays, option).match(0.8)
        cache[option] = new, perf_counter() - t
    return cache[option]


def adaptive_register(img1, img2, cfg=Config(), seed=0, cache=None):
    cache = {} if cache is None else cache
    start = perf_counter()
    grays = [to_gray(i) for i in (img1, img2)]
    order = ["clahe", "denoise"]
    if "by quality" in cfg.stages and max(map(noise_sigma, grays)) > cfg.noise_limit:
        order = order[::-1]
    seconds = perf_counter() - start
    base_paid, pool, best, trace = False, None, None, []
    for stage in cfg.stages:
        option = order.pop(0) if stage == "by quality" else stage
        new, cost = option_matches(grays, option, cache)
        if option in ("strong", "sensitive") and not base_paid:      # one detection serves both
            cost, base_paid = cost + cache["base"][1], True
        start = perf_counter()
        # The strong matches are contained in the sensitive ones, so they are not pooled.
        if cfg.merge and option != "strong":
            new = pool = new if pool is None else merge(pool, new)
        H, inl = estimate(*new, MAGSAC, seed)
        m = measures(H, *new, inl, grays[0].shape)
        u = unreliability(m, cfg)
        seconds += cost + perf_counter() - start
        trace.append(dict(option=option, H=H, uncertainty=u, seconds=seconds, **m))
        if best is None or u < best[0]:
            best = (u, option, H, new, inl)
        if u < cfg.stop:
            break
    u, option, H, (p1, p2), inl = best
    ok = u < cfg.accept
    return AdaptiveResult(H if ok else None, p1, p2, inl if ok else np.zeros(len(p1), bool),
                          times=dict(total=seconds), status="ok" if ok else "failed",
                          stage=option, uncertainty=u, trace=trace)


PROPOSED = Config()
TRY_ALL = Config("Try everything, keep best", merge=False, stop=0.0,
                 stages=("strong", "sensitive", "clahe", "gamma", "sharpen", "denoise"))
QUALITY = ("strong", "sensitive", "by quality", "by quality")
ABLATIONS = [
    replace(PROPOSED, name="- no merging", merge=False),
    replace(PROPOSED, name="- no enhancement", stages=("strong", "sensitive")),
    replace(PROPOSED, name="- no early stop", stop=0.0),
    replace(PROPOSED, name="- always answer", accept=np.inf),
    replace(PROPOSED, name="+ quality check orders enhancements", stages=QUALITY),
    replace(PROPOSED, name="predicted-error score (earlier version)", stages=QUALITY,
            score="predicted", stop=1.0, accept=2.0),
    replace(PROPOSED, name="inlier-ratio score", score="ratio", stop=0.3, accept=0.3),
]
