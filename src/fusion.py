"""Training-free image-only registration. No file or annotation access."""
from dataclasses import dataclass
import cv2
import numpy as np

from legacy.enhancement import denoise, gamma
from src.adaptive_matching import Evidence, LOW, Policy, priority
from src.preprocessing import enhance, EnhancementSettings
from src.quality_assessment import assess_quality
from src.registration import fit

SETTINGS = EnhancementSettings(2., 8, .6, 1.2, 1., 1.)
OPTIONS = ('clahe', 'gamma', 'sharpen', 'denoise')
PROFILES = {'mixed': (.4, .15, .30, .15), 'area': (.2, .10, .55, .15),
            'count': (1., 0., 0., 0.), 'ratio': (0., 1., 0., 0.)}


@dataclass(frozen=True)
class Config:
    estimator: str
    profile: str
    stop: float
    accept: float
    budget: int
    ordered: bool = True
    merge: bool = True
    adaptive_filters: bool = False
    reuse: bool = True

    def __post_init__(self):
        if not (0 <= self.accept <= self.stop <= 1 and 1 <= self.budget <= 6):
            raise ValueError('Invalid confidence gates or stage budget')
        if self.estimator not in ('ransac', 'magsac') or self.profile not in PROFILES:
            raise ValueError('Unknown estimator or confidence profile')


def order(image, ordered=True):
    if not ordered:
        return ('strong', 'sensitive', *OPTIONS)
    quality = assess_quality(image)
    choices = priority(quality, Policy(PROFILES['mixed'], .6, 2))
    # After the two detection stages, prefer the enhancement indicated by the pixels.
    return ('strong', 'sensitive', *(k for k in choices if k in OPTIONS))


def features(image):
    detector = cv2.SIFT_create(nfeatures=LOW.features, contrastThreshold=LOW.sift_contrast)
    keys, desc = detector.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), None)
    return (np.array([k.pt for k in keys], np.float32).reshape(-1, 2),
            np.array([k.response for k in keys]), desc)


def tentative(first, second, strong):
    subsets = []
    for xy, response, desc in (first, second):
        idx = np.flatnonzero(response * 3 >= .04) if strong else np.arange(len(xy))
        if len(idx) < 2:
            return np.empty((0, 5))
        subsets.append((xy[idx], desc[idx]))
    (a, da), (b, db) = subsets
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    ratio = .75 if strong else .8
    rows = [(m.distance / n.distance, *a[m.queryIdx], *b[m.trainIdx])
            for m, n in matches if m.distance < ratio * n.distance]
    return np.array(rows, float).reshape(-1, 5)


def distinct(pool):
    """Resolve conflicts from scratch by ratio then coordinates, independent of insertion order."""
    occupied_a, occupied_b, keep = set(), set(), []
    for i in np.lexsort(pool.T[::-1]):
        ax, ay, bx, by = np.rint(pool[i, 1:] / 4).astype(int)
        if (ax, ay) in occupied_a or (bx, by) in occupied_b:
            continue
        occupied_a.add((ax, ay))
        occupied_b.add((bx, by))
        keep.append(i)
    return pool[keep, 1:3], pool[keep, 3:5]


def plausible(h, xy, a, b):
    """Evaluate the local area change on the visible side of the projective horizon."""
    height, width = a.shape[:2]
    hh, ww = b.shape[:2]
    grid = np.stack(np.meshgrid(np.linspace(0, width-1, 21),
                                np.linspace(0, height-1, 16)), -1).reshape(-1, 2)
    center = np.r_[xy.mean(axis=0), 1.] @ h[2]
    if abs(center) < 1e-10:
        return False
    h = h / center
    if np.any(xy @ h[2, :2] + h[2, 2] <= 1e-6):
        return False
    depth = grid @ h[2, :2] + h[2, 2]
    mapped = cv2.perspectiveTransform(grid[:, None], h)[:, 0]
    visible = (depth > 1e-6) & ((mapped >= 0) & (mapped < [ww, hh])).all(axis=1)
    if visible.sum() < 5:
        return False
    return .01 < np.median(np.linalg.det(h) / depth[visible]**3) < 100


def render(image, name, adaptive):
    if name in ('strong', 'sensitive'):
        return image
    if adaptive and name in ('gamma', 'denoise'):
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        processed = gamma(gray) if name == 'gamma' else denoise(gray)
        return cv2.cvtColor(processed, cv2.COLOR_GRAY2RGB)
    return enhance(image, name, SETTINGS)


class Search:
    """One pair per instance. Cache by exact options for replay across research variants."""
    def __init__(self, a, b):
        self.a, self.b = a, b
        self.descriptors = {}
        self.matches = {}
        self.models = {}

    def detect(self, key, image, reuse):
        if not reuse:
            return features(image)
        if key not in self.descriptors:
            self.descriptors[key] = features(image)
        return self.descriptors[key]

    def observe(self, prefix, cfg):
        name = prefix[-1]
        variant = cfg.adaptive_filters and name in ('gamma', 'denoise')
        key = (name, variant)
        if key not in self.matches:
            view = render(self.a, name, variant)
            source = 'base' if name in ('strong', 'sensitive') else key
            first = self.detect(source, view, cfg.reuse)
            second = self.detect('reference', self.b, cfg.reuse)
            self.matches[key] = tentative(first, second, name == 'strong')
        names = prefix if cfg.merge else (name,)
        keys = tuple(sorted((n, cfg.adaptive_filters and n in ('gamma', 'denoise')) for n in names))
        identity = (keys, cfg.estimator)
        if identity not in self.models:
            src, dst = distinct(np.vstack([self.matches[k] for k in keys]))
            cv2.setRNGSeed(867)
            r = fit(self.a, self.b, src, dst, LOW, cfg.estimator)
            if r.homography is not None and not plausible(r.homography, src[r.inliers], self.a, self.b):
                r.homography = None
                r.status = 'implausible'
            self.models[identity] = r
        return self.models[identity]


def terms(r):
    e = Evidence.from_result(r)
    if e.status != 'ok' or e.residual is None or not np.isfinite(e.residual):
        return None
    return (e.inliers / (20 + e.inliers), e.ratio, e.area / (.08 + e.area), 1 / (1 + e.residual))


def choose(scores, cfg, exhaustive=False):
    """Earliest maximum wins. A weak best model stays available during retries."""
    winner, best = None, -1.
    attempts = 0
    for i, value in enumerate(scores):
        attempts += 1
        if value is not None and value > best:
            winner, best = i, value
        if not exhaustive and (best >= cfg.stop or attempts == cfg.budget):
            break
    return winner if best >= cfg.accept else None, attempts


def register(a, b, cfg, exhaustive=False, search=None):
    search = search or Search(a, b)
    sequence = order(a, cfg.ordered)
    results, trace = [], []

    def scores():
        for i, stage in enumerate(sequence):
            r = search.observe(sequence[:i+1], cfg)
            values = terms(r)
            score = None if values is None else float(np.dot(values, PROFILES[cfg.profile]))
            results.append(r)
            trace.append(dict(stage=stage, score=score, status=r.status,
                              matches=len(r.source), support=int(r.inliers.sum())))
            yield score

    winner, count = choose(scores(), cfg, exhaustive)
    accepted = winner is not None
    reason = 'rejected'
    if accepted:
        reason = 'exhaustive' if exhaustive else ('early' if trace[winner]['score'] >= cfg.stop else 'budget')
    decision = dict(winner=sequence[winner] if accepted else None, attempts=count,
                    confidence=trace[winner]['score'] if accepted else None, stop=reason, trace=trace)
    return results[winner] if accepted else None, decision
