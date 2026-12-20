"""Image-only diagnostics. These indicators also respond to scene content."""

import cv2
import numpy as np


def estimate_noise(gray):
    """Median absolute deviation of unit-norm diagonal Haar detail coefficients."""
    height, width = gray.shape
    if min(height, width) < 2:
        raise ValueError("Noise estimation needs at least a 2 x 2 patch")
    pixels = gray[:height - height % 2, :width - width % 2].astype(np.float32)
    detail = (pixels[::2, ::2] - pixels[::2, 1::2]
              - pixels[1::2, ::2] + pixels[1::2, 1::2]) * 0.5
    return float(np.median(np.abs(detail - np.median(detail))) / 0.67448975)


def assess_quality(image):
    """Measure 8-bit grayscale brightness, contrast, high-frequency energy and noise."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_32F)
    return {
        "mean_intensity": float(gray.mean()),
        "contrast": float(gray.std()),
        "laplacian_variance": float(laplacian.var(dtype=np.float64)),
        "noise_estimate": estimate_noise(gray),
    }
