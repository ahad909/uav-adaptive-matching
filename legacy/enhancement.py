"""Enhancement options. All work on a grayscale 8-bit image and use fixed default settings."""
import cv2
import numpy as np


def noise_sigma(gray):
    """Immerkaer's fast noise estimate (standard deviation, 8-bit units)."""
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    r = cv2.filter2D(gray.astype(np.float32), -1, k)
    return float(np.sqrt(np.pi / 2) * np.abs(r).mean() / 6)


def clahe(g):
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)


def gamma(g):
    """Choose the exponent that moves the mean brightness to mid-grey."""
    mean = np.clip(g.mean() / 255, 0.01, 0.99)
    e = np.clip(np.log(0.5) / np.log(mean), 0.2, 2.0)
    return cv2.LUT(g, np.rint(255 * (np.arange(256) / 255) ** e).astype(np.uint8))


def sharpen(g):
    """Unsharp mask."""
    return cv2.addWeighted(g, 2.0, cv2.GaussianBlur(g, (0, 0), 2.0), -1.0, 0)


def denoise(g):
    """Non-local means with its strength set from the estimated noise."""
    return cv2.fastNlMeansDenoising(g, None, h=float(np.clip(0.8 * noise_sigma(g), 3, 40)),
                                    templateWindowSize=7, searchWindowSize=21)


ENHANCE = {"none": lambda g: g, "clahe": clahe, "gamma": gamma, "sharpen": sharpen, "denoise": denoise}
