"""Fixed image-only alternatives for the later baseline and adaptive runs."""

from dataclasses import dataclass

import cv2
import numpy as np

CANDIDATES = ("identity", "clahe", "gamma", "sharpen", "denoise")


@dataclass(frozen=True)
class EnhancementSettings:
    clahe_clip: float
    clahe_grid: int
    gamma: float
    unsharp_sigma: float
    unsharp_amount: float
    denoise_sigma: float

    def __post_init__(self):
        if any(not np.isfinite(value) or value <= 0 for value in vars(self).values()):
            raise ValueError("Enhancement settings must be finite and positive")
        if not isinstance(self.clahe_grid, int):
            raise ValueError("CLAHE grid size must be an integer")


def enhance(image, method, settings):
    """Each candidate starts with the same input and returns a separate RGB array."""
    if method == "identity":
        return image.copy()
    if method == "clahe":
        ycc = cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb)
        grid = (settings.clahe_grid, settings.clahe_grid)
        clahe = cv2.createCLAHE(clipLimit=settings.clahe_clip, tileGridSize=grid)
        ycc[:, :, 0] = clahe.apply(ycc[:, :, 0])
        return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)
    if method == "gamma":
        lut = np.rint(255 * (np.arange(256) / 255) ** settings.gamma).astype(np.uint8)
        return cv2.LUT(image, lut)
    if method == "sharpen":
        smooth = cv2.GaussianBlur(image, (0, 0), settings.unsharp_sigma)
        amount = settings.unsharp_amount
        return cv2.addWeighted(image, 1 + amount, smooth, -amount, 0)
    if method == "denoise":
        return cv2.GaussianBlur(image, (0, 0), settings.denoise_sigma)
    raise ValueError(f"Unknown enhancement: {method}")
