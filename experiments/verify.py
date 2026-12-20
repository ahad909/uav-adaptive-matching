"""Read-only checks on the released results. No SUIRD checkout is required."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.report import MAIN, SPLITS, aggregate, load
from experiments.study import OUT, CACHE
from experiments.timing import METHODS, sample


def provenance():
    for stage in ('calibration', *SPLITS, 'timing'):
        path = OUT.parent/'provenance'/f'{stage}.json'
        if not path.exists():
            path = CACHE/stage/'manifest.json'
        info = json.loads(path.read_text())
        for name, expected in info['files'].items():
            p = Path(name)
            if len(p.parts) == 1:
                p = Path('experiments')/p
            if sha256(p.read_bytes()).hexdigest() != expected:
                raise ValueError(f'Run manifest mismatch for {stage} in {p}')


def timing(catalog):
    live = pd.read_csv(OUT/'live.csv')
    summary = pd.read_csv(OUT/'timing.csv').set_index(['threads','method'])
    assert live.ms.gt(0).all() and np.isfinite(live.ms).all()
    assert live[live.threads == 1].matched.all()
    assert set(live.threads) == {1,4}
    schedule = list(sample(catalog))
    for threads, frame in live.groupby('threads'):
        examples = schedule if threads == 1 else schedule[5:10]
        names = METHODS if threads == 1 else ('sift','sensitive_magsac','combined','exhaustive')
        expected = {(number,case.family,case.level,t,name) for number,(_,case) in examples
                    for t in range(3) for name in names}
        observed = frame[['pair','family','level','trial','method']]
        assert len(frame) == len(expected) and set(observed.itertuples(index=False,name=None)) == expected
        for method, block in frame.groupby('method'):
            medians = block.groupby('pair').ms.median()
            row = summary.loc[(threads,method)]
            assert row.n == len(medians)
            np.testing.assert_allclose([row.mean_ms,row.median_ms,row.p95_ms],
                                       [medians.mean(),medians.median(),medians.quantile(.95)])
    print(f'{len(live)} timing measurements verified. {int((~live.matched).sum())} decision discrepancies.')


def main():
    if not __debug__:
        raise RuntimeError('Run verification with assertions enabled')
    provenance()
    inventory = pd.read_csv('configs/inventory.csv').set_index('pair',verify_integrity=True)
    assert inventory.groupby('group').split.nunique().max() == 1
    for split in SPLITS:
        df = load(split)
        meta = df[['pair','group','split','category']].drop_duplicates().set_index('pair')
        expected = inventory[inventory.split == split][['group','split','category']]
        pd.testing.assert_frame_equal(meta.sort_index(),expected.sort_index())
        main_cases = df[df.family.isin(MAIN)]
        assert (main_cases.success + main_cases.wrong == main_cases.returned).all()
        assert (main_cases.within_5px.ge(.9) == main_cases.success).all()
        pairs,_ = aggregate(main_cases)
        metrics = ['success','wrong','rejected','attempts']
        means = pairs.groupby('method')[metrics].mean()
        s = pd.read_csv(OUT/f'{split}_summary.csv')
        table = s[s.condition == 'degraded'].set_index('method')
        np.testing.assert_allclose(means,table.loc[means.index,metrics],rtol=1e-7)
        print(f'{split} verified, {len(df):,} method outcomes')
    timing({i:(None,None,row.split,row.group) for i,row in inventory.iterrows()})


if __name__ == '__main__':
    main()
