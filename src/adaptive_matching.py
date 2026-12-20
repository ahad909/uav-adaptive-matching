"""Image-only GF-AFM and exhaustive selection over the same SIFT candidates."""

from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path

import cv2

from src.preprocessing import CANDIDATES, EnhancementSettings, enhance
from src.quality_assessment import assess_quality
from src.registration import Registration, Settings, register

METHODS = ("sift", "low_contrast", *CANDIDATES[1:])
STANDARD = Settings()
LOW = replace(STANDARD, sift_contrast=0.01)
FROZEN = Path(__file__).resolve().parents[1] / "configs/gf_afm.json"


def preprocessing_for(method):
    if method not in METHODS:
        raise ValueError(f"Unsupported method: {method}")
    return method if method in CANDIDATES else "identity"


def run_candidate(frame, reference, method, settings):
    candidate = preprocessing_for(method)
    detector = LOW if method == "low_contrast" else STANDARD
    processed = frame if candidate == "identity" else enhance(frame, candidate, settings)
    return register(processed, reference, "SIFT", detector), processed


@dataclass(frozen=True)
class Policy:
    weights: tuple[float, float, float, float]
    threshold: float
    retries: int
    count_scale: float = 20.
    area_scale: float = .08
    residual_scale: float = 1.
    dark: float = 75.
    noisy: float = 10.
    flat: float = 30.
    soft: float = 100.

    def __post_init__(self):
        if len(self.weights) != 4 or not all(math.isfinite(w) and w >= 0 for w in self.weights) \
                or not math.isclose(sum(self.weights), 1.):
            raise ValueError("Four nonnegative weights must sum to one")
        if not 0 <= self.threshold <= 1 or type(self.retries) is not int or not 0 <= self.retries < len(METHODS):
            raise ValueError("Invalid threshold or retry limit")
        scales = (self.count_scale, self.area_scale, self.residual_scale,
                  self.dark, self.noisy, self.flat, self.soft)
        if not all(math.isfinite(x) and x > 0 for x in scales):
            raise ValueError("Scales must be finite and positive")


@dataclass(frozen=True)
class Matcher:
    policy: Policy
    enhancements: EnhancementSettings
    seed: int

    def configuration(self):
        return dict(**asdict(self), methods=list(METHODS), standard=asdict(STANDARD), low=asdict(LOW))

    @classmethod
    def load(cls, path=FROZEN):
        data = json.loads(Path(path).read_text())
        params = data["policy"]
        params["weights"] = tuple(params["weights"])
        matcher = cls(Policy(**params), EnhancementSettings(**data["enhancements"]), data["seed"])
        if matcher.configuration() != data:
            raise ValueError("Frozen candidates or parameters do not match this implementation")
        return matcher


@dataclass(frozen=True)
class Evidence:
    status: str
    inliers: int
    ratio: float
    area: float
    residual: float | None

    @classmethod
    def from_result(cls, result: Registration):
        n = int(result.inliers.sum())
        return cls(result.status, n, n / len(result.source) if len(result.source) else 0.,
                   min(result.hull1, result.hull2), result.inlier_symmetric_px)

    def score(self, policy):
        n, a, r = self.inliers, self.area, self.residual
        if (self.status != "ok" or n < STANDARD.min_inliers or not STANDARD.min_hull <= a <= 1
                or not 0 < self.ratio <= 1 or r is None or not math.isfinite(r) or r < 0):
            return None
        terms = (n / (n + policy.count_scale), self.ratio, a / (a + policy.area_scale),
                 policy.residual_scale / (policy.residual_scale + r))
        return sum(w * x for w, x in zip(policy.weights, terms, strict=True))


def priority(quality, policy):
    """Fixed quality cues order retries. Never chain enhancements."""
    noise = quality["noise_estimate"]
    if quality["mean_intensity"] < policy.dark:
        first = "gamma"
    elif noise >= policy.noisy:
        first = "denoise"
    elif quality["contrast"] < policy.flat:
        first = "clahe"
    elif quality["laplacian_variance"] < policy.soft:
        first = "sharpen"
    else:
        first = "low_contrast"
    # Keep the strong fixed control in the first two retries.
    return tuple(dict.fromkeys(("sift", first, "low_contrast", "gamma", "clahe", "sharpen", "denoise")))


@dataclass(frozen=True)
class Attempt:
    method: str
    status: str
    score: float | None


@dataclass(frozen=True)
class Decision:
    winner: str | None
    confidence: float | None
    stop: str
    attempts: tuple[Attempt, ...]


def select(quality, policy, observe, *, exhaustive=False):
    """Lazy observer exposes only the geometric diagnostics of each requested fit."""
    order = METHODS if exhaustive else priority(quality, policy)[:1 + policy.retries]
    attempts = []
    winner = best = None
    for method in order:
        evidence = observe(method)
        score = evidence.score(policy)
        attempts.append(Attempt(method, evidence.status, score))
        if score is None:
            continue
        if best is None or score > best or (score == best and METHODS.index(method) < METHODS.index(winner)):
            winner, best = method, score
        if not exhaustive and best >= policy.threshold:
            return Decision(winner, best, "threshold", tuple(attempts))
    stop = "exhaustive" if exhaustive else "budget"
    return Decision(winner, best, stop if winner else "no_model", tuple(attempts))


def match(frame, reference, matcher, *, exhaustive=False):
    """Return the selected registration (or None) and an auditable decision trace."""
    results = {}

    def observe(method):
        cv2.setRNGSeed(matcher.seed)
        result, _ = run_candidate(frame, reference, method, matcher.enhancements)
        results[method] = result
        return Evidence.from_result(result)

    quality = None if exhaustive else assess_quality(frame)
    decision = select(quality, matcher.policy, observe, exhaustive=exhaustive)
    return results.get(decision.winner), decision
