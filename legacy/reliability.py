"""How far can a homography be trusted? Uses only the matches, never the ground truth."""
import cv2
import numpy as np
from scipy.special import gammaln

from legacy.geometry import homography_error, warp

MIN_SIGMA = 0.5        # px; matches are never assumed to be more precise than this


def distinct(p1, p2, cell=4.0):
    """Keep one match per place. SIFT often returns several keypoints at one spot, and these
    are not independent evidence."""
    keep = np.arange(len(p1))
    for p in (p1, p2):
        _, i = np.unique((p[keep] / cell).round(), axis=0, return_index=True)
        keep = keep[np.sort(i)]
    return keep


def jacobian(H, pts):
    """Derivative of the projected points with respect to the first 8 entries of H (H[2, 2] = 1)."""
    x, y = pts.T
    w = H[2, 0] * x + H[2, 1] * y + 1
    u, v = warp(H, pts).T
    z, o = np.zeros_like(x), np.ones_like(x)
    ju = np.c_[x, y, o, z, z, z, -u * x, -u * y] / w[:, None]
    jv = np.c_[z, z, z, x, y, o, -v * x, -v * y] / w[:, None]
    return np.stack([ju, jv], 1)                      # N x 2 x 8


def overlap_grid(H, centre, shape, nx=21, ny=16):
    """Grid points of image 1 (relative to centre) that H maps into image 2."""
    h, w = shape[:2]
    g = np.stack(np.meshgrid(np.linspace(0, w, nx), np.linspace(0, h, ny)), -1).reshape(-1, 2) - centre
    g = g[g @ H[2, :2] + 1 > 1e-6]                    # in front of the camera
    if len(g) == 0:
        return g
    q = warp(H, g)
    return g[(q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)]


def plausible(H, pts, grid):
    """Reject mirrored images, extreme scaling, and horizons that cut through the matches."""
    if len(grid) < 5 or np.any(pts @ H[2, :2] + 1 <= 1e-6):
        return False
    area = np.linalg.det(H) / (grid @ H[2, :2] + 1) ** 3          # local area change
    return bool(np.all(area > 0) and 1 / 100 < np.median(area) < 100)


def measures(H, p1, p2, inliers, shape=(600, 800), thresh=3.0):
    """All candidate reliability measures for one estimated homography."""
    bad = dict(count=0, ratio=0.0, coverage=0.0, residual=np.inf, significance=-np.inf,
               predicted=np.inf, plausible=False)
    if H is None or inliers.sum() < 4:
        return bad
    all_d = distinct(p1, p2)
    k = distinct(p1[inliers], p2[inliers])
    a, b = p1[inliers][k], p2[inliers][k]
    n, N = len(a), max(len(all_d), len(a))
    r = homography_error(H, a, b)
    hull = min(cv2.contourArea(cv2.convexHull(x.astype(np.float32))) for x in (a, b)) / (shape[0] * shape[1])
    out = dict(bad, count=n, ratio=n / N, coverage=hull, residual=float(np.sqrt(np.mean(r**2))))
    # Work relative to the centre of the matches. The image corner can lie behind the camera
    # (beyond the horizon) in a perfectly good result, the matched points cannot.
    centre = a.mean(axis=0)
    H = H @ np.array([[1, 0, centre[0]], [0, 1, centre[1]], [0, 0, 1.0]])
    if abs(H[2, 2]) < 1e-12:
        return out
    H, a = H / H[2, 2], a - centre
    grid = overlap_grid(H, centre, shape)
    out["plausible"] = plausible(H, a, grid)
    if n < 5 or not out["plausible"]:
        return out
    # Chance of this many agreeing matches appearing at random (a-contrario test), as -log10.
    ln = lambda m, j: gammaln(m + 1) - gammaln(j + 1) - gammaln(m - j + 1)
    p = np.pi * thresh**2 / (shape[0] * shape[1])
    out["significance"] = float(-(np.log(max(N - 4, 1)) + ln(N, n) + ln(n, 4) + (n - 4) * np.log(p)) / np.log(10))
    # Expected error of H over the overlap, from the inliers' number, spread and residual.
    e = warp(H, a) - b
    sigma2 = max(np.sum(e**2) / (2 * n - 8), MIN_SIGMA**2)
    S = np.diag([1 / 400, 1 / 400, 1, 1 / 400, 1 / 400, 1, 1 / 400, 1 / 400])   # scaling, for stability
    J = jacobian(H, a).reshape(-1, 8) @ S
    A = J.T @ J
    if np.linalg.cond(A) > 1e13:
        return out
    cov = sigma2 * np.linalg.inv(A)
    Jg = jacobian(H, grid) @ S
    out["predicted"] = float(np.median(np.sqrt(np.einsum("nij,jk,nik->n", Jg, cov, Jg))))
    return out
