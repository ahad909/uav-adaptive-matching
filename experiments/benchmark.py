"""Frozen comparisons and paired ablations. Reuse intermediate computations only for accuracy."""
from dataclasses import replace
import gzip
import hashlib
import json
from pathlib import Path
import csv
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from experiments.conditions import warp_metrics
from experiments.study import FROZEN, OUT, measure
from src.adaptive_matching import STANDARD, METHODS
from experiments.inventory import FRESH
from src.controls import control, CONTROLS, ORIGINAL
from src.dataset_loader import load_pair
from src.evaluation import score_checkpoints
from src.fusion import Config, register, Search
from src.preprocessing import enhance
from src.registration import extract, match_locations, fit


def variants(cfg):
    other = 'ransac' if cfg.estimator == 'magsac' else 'magsac'
    return {
        'combined': cfg,
        'exhaustive': cfg,
        'fixed_order': replace(cfg, ordered=False),
        'no_merge': replace(cfg, merge=False),
        'no_enhancement': replace(cfg, budget=2),
        'no_rejection': replace(cfg, accept=0),
        'no_early_stop': replace(cfg, stop=1.),
        'alternate_estimator': replace(cfg, estimator=other),
        'alternate_filters': replace(cfg, adaptive_filters=not cfg.adaptive_filters),
        'count_only': replace(cfg, profile='count'),
        'ratio_only': replace(cfg, profile='ratio'),
        # Highest development utility among mixed profiles, fixed before evaluation.
        'proposal_mixed': Config('magsac', 'mixed', .60, .55, 5, adaptive_filters=True),
        'mixed_score': replace(cfg, profile='mixed'),
        'coverage_score': replace(cfg, profile='area'),
        'three_stages': replace(cfg, budget=3),
        'five_stages': replace(cfg, budget=5),
    }


def fixed_fits(a, b):
    """The five standard SIFT paths have exactly the same reference descriptors."""
    cache = {}
    detector = cv2.SIFT_create(nfeatures=STANDARD.features, contrastThreshold=STANDARD.sift_contrast)
    second = extract(b, detector)
    for name in CONTROLS:
        if name in METHODS and name != 'low_contrast':
            frame = a if name == 'sift' else enhance(a, name, ORIGINAL.enhancements)
            first = extract(frame, detector)
            src, dst = match_locations(first, second, cv2.NORM_L2, STANDARD.ratio)
            cv2.setRNGSeed(ORIGINAL.seed)
            r = fit(frame, b, src, dst, STANDARD, 'ransac', first[0], second[0])
            cache[name] = r, 1
        else:
            control(a, b, name, cache)
    return cache


def predict(a, b, cfg):
    """Receive pixels only. Ground truth scoring occurs after all choices."""
    paths = fixed_fits(a, b)
    results = {name:(r, dict(attempts=k)) for name,(r,k) in paths.items()}
    search = Search(a, b)
    for name, variant in variants(cfg).items():
        results[name] = register(a, b, variant, exhaustive=name=='exhaustive', search=search)
    return results


def outcome(r, decision, pair, revised, truth):
    h = None if r is None else r.homography
    row = dict(attempts=decision['attempts'], winner=decision.get('winner'),
               confidence=decision.get('confidence'), stop=decision.get('stop'),
               status=r.status if r is not None else 'rejected', returned=h is not None,
               matches=len(r.source) if r else 0, inliers=int(r.inliers.sum()) if r else 0)
    if truth is not None:
        return dict(**row, **warp_metrics(r, truth))
    scores = score_checkpoints(h, pair)
    row.update(success=scores['success'], wrong=h is not None and not scores['success'],
               median3=h is not None and bool(scores['median_px'] < 3),
               revision=score_checkpoints(h, revised)['success'] if revised is not None else None)
    for k in ('median_px','p90_px','rmse_px','within_3px','within_5px','invalid_projections'):
        value = scores[k]
        row[k] = value if value is None or np.isfinite(value) else None
    return row


def evaluate(a, b, truth, pair, latest, case):
    cfg = Config(**json.loads(FROZEN.read_text()))
    results = predict(a, b, cfg)
    revised = None
    if truth is None and latest.number not in (7,39) and latest.number not in FRESH:
        revised = load_pair(latest)
    rows = {name:outcome(r,d,pair,revised,truth) for name,(r,d) in results.items()}
    return dict(input_hash=hashlib.sha256(a.tobytes()+b.tobytes()).hexdigest(),
                rows=rows, trace=results['exhaustive'][1]['trace'])


def export(stage, items):
    records, traces = [], []
    for (f, _, split, group), case, result in items:
        key = dict(pair=f.number, group=group, split=split, category=f.category,
                   family=case.family, level=case.level, repeat=case.repeat)
        if set(result['rows']) != set(CONTROLS) | set(variants(Config(**json.loads(FROZEN.read_text())))):
            raise ValueError(f'Incomplete {key}')
        traces.append(dict(**key,input_hash=result['input_hash'],trace=json.dumps(result['trace'])))
        for name,row in result['rows'].items():
            records.append(dict(**key, method=name, **row))
    for label, values in [('measurements',records),('traces',traces)]:
        keys = list(dict.fromkeys(k for row in values for k in row))
        with NamedTemporaryFile(dir=OUT, delete=False) as tmp:
            path = Path(tmp.name)
        with path.open('wb') as raw, gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as compressed:
            import io
            with io.TextIOWrapper(compressed,encoding='utf8',newline='') as stream:
                writer = csv.DictWriter(stream,keys,lineterminator='\n')
                writer.writeheader()
                writer.writerows(values)
        path.replace(OUT / f'{stage}_{label}.csv.gz')
    print(stage,len(items),len(records),flush=True)


if __name__ == '__main__':
    for split in ('development','test','confirmation'):
        export(split,measure(split,evaluate,__file__))
