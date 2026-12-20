"""Exploratory GF-AFM variants. Keep the Phase 6 matcher and its provenance intact."""

import json
from dataclasses import asdict, dataclass, replace

from experiments.calibrate import CUES, THRESHOLDS
from experiments.run_heldout import fixed
from src.adaptive_matching import METHODS, Attempt, Decision, Evidence, Policy, priority
from src.quality_assessment import assess_quality

CORE = ("full", "fixed_order", "no_coverage", "no_count", "no_stop")
FIXED_ORDER = ("sift", "low_contrast", "gamma", "clahe", "sharpen", "denoise")


@dataclass(frozen=True)
class Variant:
    policy: Policy
    use_quality: bool = True
    early_stop: bool = True
    exhaustive: bool = False


def omit(policy, index):
    weights = list(policy.weights)
    weights[index] = 0.
    total = sum(weights)
    return replace(policy, weights=tuple(w / total for w in weights))


def variants(policy):
    specs = {
        "full": Variant(policy),
        "fixed_order": Variant(policy, use_quality=False),
        "no_coverage": Variant(omit(policy, 2)),
        "no_count": Variant(omit(policy, 0)),
        "no_stop": Variant(policy, early_stop=False),
    }
    for retries in range(len(METHODS)):
        if retries != policy.retries:
            specs[f"retries_{retries}"] = Variant(replace(policy, retries=retries))
    for threshold in THRESHOLDS:
        if threshold != policy.threshold:
            specs[f"threshold_{threshold:.2f}"] = Variant(replace(policy, threshold=threshold))
    for name in ("full", "no_coverage", "no_count"):
        specs[f"all_{name}"] = Variant(specs[name].policy, use_quality=False, early_stop=False, exhaustive=True)
    return specs


def decide(spec, quality, observe):
    """A separate research loop supports fixed order and full budget without changing production."""
    policy = spec.policy
    if spec.exhaustive:
        order = METHODS
    else:
        ordered = priority(quality, policy) if spec.use_quality else FIXED_ORDER
        order = ordered[:policy.retries + 1]
    attempts = []
    valid = []
    for method in order:
        evidence = observe(method)
        score = evidence.score(policy)
        attempts.append(Attempt(method, evidence.status, score))
        if score is None:
            continue
        valid.append((score, -METHODS.index(method), method))
        if spec.early_stop and score >= policy.threshold:
            return Decision(method, score, "threshold", tuple(attempts))
    if not valid:
        return Decision(None, None, "no_model", tuple(attempts))
    score, _, winner = max(valid)
    stop = "exhaustive" if spec.exhaustive else ("budget" if spec.early_stop else "fixed_budget")
    return Decision(winner, score, stop, tuple(attempts))


def observe_case(case):
    """Project recorded measurements onto the image-only interface before replay."""
    cues = {field: float(case["sift"][field]) for field in CUES}
    evidence = {}
    for method in METHODS:
        row = case[method]
        evidence[method] = Evidence(row["status"], int(row["inliers"]), float(row["inlier_ratio"]),
                                    min(float(row["hull1"]), float(row["hull2"])),
                                    float(row["inlier_symmetric_px"]) if row["inlier_symmetric_px"] else None)
    return cues, evidence


def verify_original(case, decision, method):
    recorded = case[method]
    if (recorded["winner"] != (decision.winner or "") or recorded["stop"] != decision.stop
            or int(recorded["attempts"]) != len(decision.attempts)
            or (float(recorded["confidence"]) if recorded["confidence"] else None) != decision.confidence
            or json.loads(recorded["trace"]) != [asdict(a) for a in decision.attempts]):
        raise ValueError(f"Frozen {method} decision differs from Phase 6")
    winner = case.get(decision.winner)
    for field in ("success", "within_3px", "within_5px", "median_px", "p90_px"):
        default = {"success": "False", "within_3px": "0.0", "within_5px": "0.0"}.get(field, "")
        if recorded[field] != (winner[field] if winner else default):
            raise ValueError(f"Frozen {method} outcome differs from Phase 6")


def live(frame, reference, matcher, spec):
    """Run exactly the requested candidates from pixels with fresh feature extraction."""
    fits = {}

    def observe(method):
        fits[method] = fixed(frame, reference, matcher, method)
        return Evidence.from_result(fits[method])

    quality = assess_quality(frame) if spec.use_quality else None
    result = decide(spec, quality, observe)
    return fits.get(result.winner), result
