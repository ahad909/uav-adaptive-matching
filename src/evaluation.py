"""Post-registration measurements on SUIRD's labelled positive rows."""

import numpy as np

from src.geometry import forward_errors, symmetric_errors


def registration_metrics(result, pair):
    """Keep image-only diagnostics and post-hoc checkpoint scores in distinct fields."""
    count = len(result.source)
    inliers = int(result.inliers.sum())
    return dict(
        status=result.status, keypoints1=len(result.keypoints1), keypoints2=len(result.keypoints2),
        tentative=count, inliers=inliers, inlier_ratio=inliers / count if count else 0,
        hull1=result.hull1, hull2=result.hull2, inlier_symmetric_px=result.inlier_symmetric_px,
        **score_checkpoints(result.homography, pair),
    )


def score_checkpoints(homography, pair):
    source = pair.point1[pair.correct]
    target = pair.point2[pair.correct]
    if not len(source):
        raise ValueError("A registration cannot be evaluated without accepted checkpoints")

    # Failed registrations have no conditional pixel error and earn zero coverage.
    scores = dict(checkpoints=len(source), median_px=None, p90_px=None, mean_px=None,
                  rmse_px=None, symmetric_median_px=None, within_3px=0.0, within_5px=0.0,
                  success=False, invalid_projections=None)
    if homography is None:
        return scores
    error = forward_errors(homography, source, target)
    median, p90 = np.quantile(error, [0.5, 0.9], method="inverted_cdf")
    symmetric = symmetric_errors(homography, source, target)
    scores.update(
        median_px=median, p90_px=p90, mean_px=error.mean(),
        rmse_px=np.sqrt(np.mean(error ** 2)),
        symmetric_median_px=np.quantile(symmetric, .5, method="inverted_cdf"),
        within_3px=np.mean(error <= 3), within_5px=np.mean(error <= 5),
        success=bool(p90 <= 5), invalid_projections=int((~np.isfinite(error)).sum()),
    )
    return scores
