"""Deterministic perturbations of the sensed frame at its native resolution."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Condition:
    kind: str
    severity: str
    kernel: int = 1
    angle_deg: int | None = None
    brightness: float = 1.0
    sigma: float = 0.0


def conditions(config):
    """Only blur and combined cases vary by direction."""
    angles = config["angles_deg"]
    if not angles or len(set(angles)) != len(angles):
        raise ValueError("Provide distinct motion directions")
    if not config["levels"]:
        raise ValueError("Provide at least one degradation level")
    yield Condition("clean", "clean")
    for level, params in config["levels"].items():
        k = params["kernel"]
        gain = params["brightness"]
        sigma = params["sigma"]
        if not 0 < gain < 1 or not np.isfinite(sigma) or sigma <= 0:
            raise ValueError(f"Invalid brightness or noise level for {level}")
        yield Condition("darkness", level, brightness=gain)
        yield Condition("noise", level, sigma=sigma)
        for angle in angles:
            yield Condition("blur", level, k, angle)
            yield Condition("combined", level, k, angle, gain, sigma)


def motion_kernel(size, angle_deg):
    """Project equally weighted taps onto a centered line with bilinear weights."""
    if not isinstance(size, int) or size < 3 or size % 2 != 1:
        raise ValueError("Motion kernel size must be an odd integer of at least 3")
    if angle_deg is None or not 0 <= angle_deg < 180:
        raise ValueError("Motion direction must be in [0, 180) degrees")
    radius = size // 2
    angle = np.deg2rad(angle_deg)
    offset = np.arange(-radius, radius + 1)
    x = radius + offset * np.cos(angle)
    y = radius + offset * np.sin(angle)
    # Pixel-center distances along the path are the same for all angles.
    grid = np.arange(size)
    wx = np.maximum(0, 1 - np.abs(x[:, None] - grid))
    wy = np.maximum(0, 1 - np.abs(y[:, None] - grid))
    kernel = wy.T @ wx
    return (kernel / kernel.sum()).astype(np.float32)


def degrade(image, condition, *, seed, pair_id):
    """Apply blur, exposure loss, then additive luminance noise. Quantize once."""
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected an 8-bit RGB image")
    if condition.kind == "clean":
        return image.copy()
    pixels = image.astype(np.float32)
    if condition.kind in ("blur", "combined"):
        kernel = motion_kernel(condition.kernel, condition.angle_deg)
        pixels = cv2.filter2D(pixels, -1, kernel, borderType=cv2.BORDER_REFLECT_101)
    pixels *= condition.brightness
    if condition.sigma:
        # The pair-specific field is independent of iteration order and method.
        rng = np.random.default_rng([seed, pair_id])
        field = rng.standard_normal(image.shape[:2], dtype=np.float32)
        pixels += condition.sigma * field[:, :, None]
    return np.clip(np.rint(pixels), 0, 255).astype(np.uint8)
