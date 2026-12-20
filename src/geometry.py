"""Projective geometry shared by the dataset audit, registration and scoring."""

import cv2
import numpy as np


def forward_errors(homography, source, target):
    projected = np.column_stack((source, np.ones(len(source)))) @ homography.T
    valid = np.abs(projected[:, 2]) > 1e-10
    xy = projected[valid, :2] / projected[valid, 2:3]
    errors = np.full(len(source), np.inf)
    errors[valid] = np.linalg.norm(xy - target[valid], axis=1)
    return errors


def symmetric_errors(homography, source, target):
    forward = forward_errors(homography, source, target)
    backward = forward_errors(np.linalg.inv(homography), target, source)
    return np.hypot(forward, backward) / np.sqrt(2)


def hull_fraction(points, image):
    if len(points) < 3:
        return 0.0
    area = cv2.contourArea(cv2.convexHull(points.astype(np.float32)))
    return area / (image.shape[0] * image.shape[1])
