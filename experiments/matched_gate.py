"""Follow-up of 24 December 2026: compare the parent matcher and GF-AFM at equal strictness.

Ran after the evaluation results were known. Alternative gates are chosen on development pairs only.
The first run measures the parent matcher without its acceptance gate (about 13 minutes on 12 workers)
and needs SUIRD. Later runs reuse results/metrics/parent_ungated.csv and take a few seconds.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import cv2
import numpy as np
import pandas as pd

from experiments.conditions import cases, inputs
from experiments.study import OUT, catalog, setup
from legacy.adaptive import PROPOSED, adaptive_register
from src.dataset_loader import load_pair
from src.evaluation import score_checkpoints

UNGATED = OUT / 'parent_ungated.csv'
FAMILIES = ('blur', 'darkness', 'noise', 'combined')
# Pairs used to tune the parent matcher in the first project.
PARENT_TUNING = {1, 11, 19, 32, 33, 35, 40, 42, 43, 45, 48, 49, 52, 58, 60, 66, 67, 68, 70, 71}
PARENT_GATE, FINAL_GATE = 11, 17   # smallest accepted number of distinct inliers


def measure_pair(item, only=None):
    number, (f, _, split, group) = item
    pair, rows = load_pair(f), []
    for i, case in enumerate(cases()):
        if case.family not in FAMILIES or (only and i not in only):
            continue
        a, b, _ = inputs(pair, number, case)
        cv2.setRNGSeed(867)
        r = adaptive_register(cv2.cvtColor(a, cv2.COLOR_RGB2BGR), cv2.cvtColor(b, cv2.COLOR_RGB2BGR),
                              replace(PROPOSED, accept=np.inf))
        s = score_checkpoints(r.H, pair)
        rows.append(dict(pair=number, group=group, split=split, family=case.family, level=case.level,
                         repeat=case.repeat, count=round(1/r.uncertainty) if np.isfinite(r.uncertainty) else 0,
                         ok=r.H is not None and bool(s['success']),
                         med3=r.H is not None and bool(s['median_px'] < 3), stages=len(r.trace)))
    return rows


def final_ungated(split):
    d = pd.read_csv(OUT / f'{split}_measurements.csv.gz', low_memory=False)
    d = d[d.family.isin(FAMILIES)].copy()
    d['ok'] = d.success.astype(str).eq('True')
    f = d[d.method == 'no_rejection'].copy()
    f['count'] = (20*f.confidence/(1-f.confidence)).round().fillna(0)
    return f, {m: d[d.method == m] for m in ('parent', 'combined')}


def balanced(d, value):
    cells = d.assign(v=value.astype(float)).groupby(['pair', 'group', 'family', 'level']).v.mean()
    return cells.groupby(['pair', 'group']).mean()


def rates(d, gate):
    kept = d['count'] >= gate
    return balanced(d, kept & d.ok), balanced(d, kept & ~d.ok)


def interval(x):
    g = x.groupby('group').agg(['sum', 'count']).to_numpy()
    b = g[np.random.default_rng(867).integers(0, len(g), (10000, len(g)))].sum(1)
    return np.percentile(b[:, 0]/b[:, 1], [2.5, 97.5])


def main():
    if not UNGATED.exists():
        setup()
        with ProcessPoolExecutor(12, initializer=setup) as pool:
            pd.DataFrame([r for rows in pool.map(measure_pair, catalog().items()) for r in rows]
                         ).to_csv(UNGATED, index=False)
    parent = pd.read_csv(UNGATED)
    data = {}
    for split in ('development', 'test', 'confirmation'):
        final, saved = final_ungated(split)
        data[split] = dict(parent=parent[parent.split == split], final=final)
        for name, method, gate in (('parent', 'parent', PARENT_GATE), ('final', 'combined', FINAL_GATE)):
            again, stored = rates(data[split][name], gate)[0], balanced(saved[method], saved[method].ok)
            if not np.allclose(again, stored):
                raise ValueError(f'{split} {name} does not reproduce the stored benchmark')
    dev = data['development']
    limit = rates(dev['final'], FINAL_GATE)[1].mean()
    table = {g: [r.mean() for r in rates(dev['parent'], g)] for g in range(5, 61)}
    same_goal = max(table, key=lambda g: table[g][0] - 2*table[g][1])
    same_wrong = min(g for g in table if table[g][1] <= limit)
    policies = [('GF-AFM', 'final', FINAL_GATE, 'published'),
                ('Parent matcher', 'parent', PARENT_GATE, 'published'),
                ('Parent matcher', 'parent', same_goal, 'development utility'),
                ('Parent matcher', 'parent', same_wrong, 'development wrong rate'),
                ('GF-AFM', 'final', PARENT_GATE, 'parent gate')]

    def untouched(name):
        t, c = data['test'][name], data['confirmation'][name]
        return pd.concat([t[~t.pair.isin(PARENT_TUNING)], c.assign(group=c.group + 1000)])

    samples = dict(benchmark=data['test'], new=data['confirmation'],
                   untouched={n: untouched(n) for n in ('parent', 'final')})
    out = []
    for sample, d in samples.items():
        base = rates(d['final'], FINAL_GATE)
        for label, name, gate, rule in policies:
            ok, wrong = rates(d[name], gate)
            row = dict(sample=sample, pairs=len(ok), method=label, gate=gate, rule=rule,
                       success=ok.mean(), wrong=wrong.mean(), rejected=1-ok.mean()-wrong.mean())
            for key, x, y in (('success', ok, base[0]), ('wrong', wrong, base[1])):
                low, high = interval(x-y)
                row.update({f'{key}_delta': (x-y).mean(), f'{key}_low': low, f'{key}_high': high})
            out.append(row)
    pd.DataFrame(out).to_csv(OUT/'matched_gates.csv', index=False, float_format='%.9g')


if __name__ == '__main__':
    main()
