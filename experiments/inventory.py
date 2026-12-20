"""Audit data identity. Run before freezing the manifest."""
import csv
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import cv2
import numpy as np
from experiments.check_scenes import screen_features, overlap_support
from experiments.common import MANIFEST, development_pairs, save_rows
from experiments.inspect_dataset import coordinate_checks
from src.dataset_loader import DEFAULT_ROOT, discover_pairs, load_pair

FRESH = (75, 78, 79, 80, 81, 82, 83, 84, 85, 86)
LATEST = DEFAULT_ROOT.parent / 'SUIRD_v2.2'
INVENTORY = Path('configs/inventory.csv')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def audit():
    cv2.setNumThreads(4)
    cv2.setRNGSeed(867)
    original = discover_pairs()
    development_pairs(original)
    with MANIFEST.open() as stream:
        split = {int(r['pair']): r for r in csv.DictReader(stream)}
    latest = {f.number: f for f in discover_pairs(LATEST)}
    assert sorted(latest.keys() - split.keys()) == list(FRESH)
    detector = cv2.SIFT_create(nfeatures=600)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    features, seen, rows = {}, set(), []
    for f in original + [latest[n] for n in FRESH]:
        n = f.number
        data = load_pair(f)
        revised = load_pair(latest[n])
        same = all(np.array_equal(getattr(data, k), getattr(revised, k))
                   for k in ('image1', 'image2', 'point1', 'point2'))
        assert same == (n not in (7, 39))
        if n in FRESH:
            for r in coordinate_checks(data):
                assert r['xy_px'] < min(r['minus_one_px'], r['yx_px'], r['other_frame_px'])
        for side, image in enumerate((data.image1, data.image2), 1):
            assert image.shape == (600, 800, 3)
            seen.add(sha256(image.tobytes()).hexdigest())
            features[n, side] = screen_features(image, detector)
        metadata = split.get(n, dict(group=n, split='confirmation'))
        rows.append(dict(pair=n, group=metadata['group'], split=metadata['split'],
                         category=f.category, rows=len(data.correct), positives=int(data.correct.sum()),
                         changed=int((data.correct != revised.correct).sum()) if same else '',
                         data=digest(f.data), labels=digest(f.labels),
                         revision=digest(latest[n].labels)))
    assert len(seen) == 120
    checked = 0
    for left, right in combinations(features, 2):
        if right[0] not in FRESH or left[0] == right[0]:
            continue
        for u, v in [(left, right), (right, left)]:
            if overlap_support(features[u], features[v], matcher) >= 8:
                raise RuntimeError(f'Review overlap {u} vs {v}')
            checked += 1
    assert checked == 4360
    print(len(rows), len(seen), checked, sum(r['changed'] or 0 for r in rows))
    save_rows(INVENTORY, rows)


if __name__ == '__main__':
    audit()
