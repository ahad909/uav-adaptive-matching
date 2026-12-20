"""Shared development split and group-aware resampling for SUIRD experiments."""

import csv
from pathlib import Path

import numpy as np

MANIFEST = Path(__file__).resolve().parents[1] / "configs/suird_v1_split.csv"
SEED = 867
RESAMPLES = 10000


def development_pairs(files, manifest=MANIFEST):
    with manifest.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    index = {(item.category, item.number): item for item in files}
    keys = [(row["category"], int(row["pair"])) for row in rows]
    if len(rows) != 50 or len(files) != 50 or len(set(keys)) != 50 or set(keys) != set(index):
        raise ValueError("Manifest and SUIRD v1.0 inventory must match exactly")
    groups = {}
    selected = []
    for row, key in zip(rows, keys, strict=True):
        group = int(row["group"])
        split = row["split"]
        if split not in {"development", "test"} or groups.setdefault(group, split) != split:
            raise ValueError(f"Invalid or inconsistent split for scene group {group}")
        if split == "development":
            selected.append((index[key], group))
    if len(selected) != 15:
        raise ValueError("Expected 15 development pairs")
    return selected


def group_weights(groups):
    """Count each pair once per draw of its scene group."""
    unique = np.unique(groups)
    rng = np.random.default_rng(SEED)
    draws = rng.choice(unique, (RESAMPLES, len(unique)))
    return (draws[:, :, None] == groups).sum(axis=1)


def save_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
