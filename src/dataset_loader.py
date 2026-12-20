"""Read original SUIRD v1.0 rows without resizing, reindexing or deduplicating."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat

DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "datasets/SUIRD/SUIRD_v1.0"


@dataclass(frozen=True)
class PairFiles:
    category: str
    number: int
    data: Path
    labels: Path


@dataclass(frozen=True)
class AnnotatedPair:
    image1: np.ndarray
    image2: np.ndarray
    point1: np.ndarray
    point2: np.ndarray
    correct: np.ndarray


def discover_pairs(root: Path = DEFAULT_ROOT) -> list[PairFiles]:
    """Join by category and numeric ID. IDs are sparse and not directory indices."""
    def index(folder):
        paths = {}
        for path in root.glob(f"*/{folder}/*.mat"):
            key = (path.parents[1].name, int(path.stem.split("-")[0]))
            if key in paths:
                raise ValueError(f"Multiple {folder} files for {key}")
            paths[key] = path
        return paths

    data = index("points_mats")
    labels = index("ground_truth_mats")
    if data.keys() != labels.keys():
        raise ValueError(f"Unpaired MAT files: {sorted(data.keys() ^ labels.keys())}")
    if not data:
        raise FileNotFoundError(f"No SUIRD pairs under {root}")
    return [PairFiles(*key, data[key], labels[key]) for key in sorted(data)]


def load_images(files: PairFiles):
    """Load only the native sensed and reference frames for image-only experiments."""
    data = loadmat(files.data, variable_names=["image1", "image2"])
    return data["image1"], data["image2"]


def load_pair(files: PairFiles) -> AnnotatedPair:
    """Each point row is an (x, y) coordinate in the corresponding embedded RGB frame."""
    data = loadmat(files.data, variable_names=["image1", "image2", "point1", "point2"])
    labels = loadmat(files.labels, variable_names=["GroundTruth"])["GroundTruth"]
    if labels.ndim != 2 or labels.shape[1] != 1 or not len(labels):
        raise ValueError(f"{files.labels}: expected a nonempty N x 1 label column")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError(f"{files.labels}: expected binary labels")

    for side in (1, 2):
        image = data[f"image{side}"]
        points = data[f"point{side}"]
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError(f"{files.data}: invalid RGB image{side}")
        if points.shape != (len(labels), 2) or not np.isfinite(points).all():
            raise ValueError(f"{files.data}: invalid point{side} rows for {len(labels)} labels")
        height, width = image.shape[:2]
        if (points < 0).any() or (points >= [width, height]).any():
            raise ValueError(f"{files.data}: point{side} outside image{side}")
    return AnnotatedPair(
        data["image1"], data["image2"], data["point1"], data["point2"],
        labels[:, 0].astype(bool),
    )
