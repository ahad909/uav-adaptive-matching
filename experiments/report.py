"""Regenerate study tables from compressed case-level exports, without running registration."""
import json
import numpy as np
import pandas as pd

from experiments.common import group_weights
from experiments.conditions import WARPS, cases
from experiments.benchmark import variants
from experiments.study import FROZEN, OUT
from src.controls import CONTROLS
from src.fusion import Config, choose

SPLITS = {'development':15, 'test':35, 'confirmation':10}
MAIN = ['blur','darkness','noise','combined']
MEASURES = ['success','wrong','rejected','median3','within_3px','within_5px','attempts',
            'median_px','p90_px','rmse_px','revision']
INDEX = ['pair','group','category','method']
KEY = ['pair','family','level','repeat']


def load(split):
    df = pd.read_csv(OUT/f'{split}_measurements.csv.gz')
    traces = pd.read_csv(OUT/f'{split}_traces.csv.gz')
    cfg = Config(**json.loads(FROZEN.read_text()))
    methods = set(CONTROLS) | set(variants(cfg))
    expected = {(c.family,c.level,c.repeat) for c in cases()}
    assert set(df.method)==methods and df.pair.nunique()==SPLITS[split]
    assert len(traces)==SPLITS[split]*len(expected) and not traces.duplicated(KEY).any()
    assert not df.duplicated(KEY+['method']).any() and len(df)==len(traces)*len(methods)
    assert df.split.eq(split).all() and traces.split.eq(split).all()
    assert df.groupby(KEY).size().eq(len(methods)).all()
    for n, values in traces.groupby('pair'):
        assert set(values[KEY[1:]].itertuples(index=False,name=None))==expected
    for name in ['combined','exhaustive']:
        merged = traces.merge(df[df.method==name],on=KEY,validate='one_to_one')
        assert len(merged)==len(traces)
        for row in merged.itertuples():
            stages = json.loads(row.trace)
            assert len(stages)==6
            i,k = choose([t['score'] for t in stages],cfg,name=='exhaustive')
            assert k==row.attempts and (i is not None)==row.returned
            if i is not None:
                assert row.winner==stages[i]['stage']
                assert abs(row.confidence-stages[i]['score']) < 1e-12
    df['rejected'] = ~df.returned
    for key in ('success','wrong','median3','revision','grid_success'):
        df[key] = df[key].astype(float)
    return df


def aggregate(df):
    cells = df.groupby(INDEX+['family','level'])[MEASURES].mean().reset_index()
    return cells.groupby(INDEX)[MEASURES].mean().reset_index(),cells


def contrasts(pairs):
    baseline = pairs[pairs.method=='combined'].sort_values('pair')
    weights = group_weights(baseline.group.to_numpy())
    weights = weights / weights.sum(1,keepdims=True)
    rows = []
    for method, m in pairs.groupby('method'):
        m = m.sort_values('pair')
        assert np.array_equal(m.pair,baseline.pair)
        for metric in ('success','wrong','rejected','attempts'):
            diff = baseline[metric].to_numpy()-m[metric].to_numpy()
            low,high = np.quantile(weights@diff,[.025,.975])
            rows.append(dict(method=method,metric=metric,delta=diff.mean(),low=low,high=high))
    return pd.DataFrame(rows)


def precision(frame):
    rows = []
    for method, df in frame.groupby('method'):
        row = dict(method=method,cases=len(df),grid_success=df.grid_success.mean(),
                   grid_median=df.grid_median.median(),excluded=df.excluded.sum())
        for name in ('tentative','verified'):
            total = df[name].sum()
            row[name+'_sets'] = (df[name]>0).sum()
            row[name+'_count'] = total
            for t in (3,5):
                key = f'{name}_correct{t}'
                row[key] = df[key].sum()
                row[f'{name}_micro{t}'] = row[key]/total if total else np.nan
                row[f'{name}_macro{t}'] = df[f'{name}_precision{t}'].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def uncertainty(pairs, warp):
    """Resample scene groups as units for absolute rates and pooled precision."""
    rows = []
    for method, block in pairs.groupby('method'):
        ordered = block.sort_values('pair')
        weights = group_weights(ordered.group.to_numpy())
        totals = weights.sum(axis=1)
        for key in ('success','wrong','rejected'):
            values = ordered[key].to_numpy()
            draws = (weights @ values) / totals
            low, high = np.quantile(draws,[.025,.975])
            rows.append(dict(method=method,metric=key,estimate=values.mean(),low=low,
                             high=high,defined=len(draws)))
        counts = warp[warp.method==method].groupby('pair').sum(numeric_only=True).loc[ordered.pair]
        for stage in ('tentative','verified'):
            denominator = counts[stage].to_numpy()
            samples = weights @ denominator
            valid = samples>0
            for tol in (3,5):
                num = counts[f'{stage}_correct{tol}'].to_numpy()
                draws = (weights @ num)[valid] / samples[valid]
                low, high = np.quantile(draws,[.025,.975]) if len(draws) else (None,None)
                estimate = num.sum()/denominator.sum() if denominator.sum() else None
                rows.append(dict(method=method,metric=f'{stage}_micro{tol}',estimate=estimate,
                                 low=low,high=high,defined=len(draws)))
    return pd.DataFrame(rows)


def analyze(split, df):
    def export(name, table):
        table.to_csv(OUT/f'{split}_{name}.csv',index=False,float_format='%.9g')
    warp = df[df.family.isin(WARPS)]
    export('precision',precision(warp))
    export('by_warp',pd.concat([precision(block).assign(warp=family)
                               for family,block in warp.groupby('family')]))
    real = df[~df.family.isin(WARPS)]
    assert (real.success+real.wrong+real.rejected==1).all()
    degraded = real[real.family.isin(MAIN)]
    pairs,cells = aggregate(degraded)
    export('pairs',pairs)
    export('intervals',uncertainty(pairs,warp))
    export('contrasts',contrasts(pairs))
    export('level',cells.groupby(['method','family','level'])[MEASURES].mean().reset_index())
    by_category = pairs.groupby(['category','method'])[MEASURES].mean().reset_index()
    export('category',by_category)
    summaries = []
    for label,block in [('degraded',degraded),('clean',real[real.family=='clean']),
                        ('both',real[real.family=='both'])]:
        per_pair,_ = aggregate(block)
        summary = per_pair.groupby('method')[MEASURES].mean()
        summary['condition'] = label
        summary['pairs'] = block.pair.nunique()
        summary['raw_cases'] = block.groupby('method').size()
        summary['raw_pass'] = block.groupby('method').success.sum()
        summary['raw_wrong'] = block.groupby('method').wrong.sum()
        summary['raw_reject'] = block.groupby('method').rejected.sum()
        summary['accuracy_if_returned'] = summary.success/(summary.success+summary.wrong)
        summaries.append(summary.reset_index())
    export('summary',pd.concat(summaries))
    revised = pairs[pairs.revision.notna()]
    if len(revised):
        export('labels',revised.groupby('method')[['success','revision']].mean().reset_index())
    selected = degraded[degraded.method=='combined'].copy()
    risk = []
    for gate in [0,.5,.6,.7,.8,.9]:
        # Stricter post-hoc suppressions only. No new model selections.
        accepted = selected.confidence.ge(gate)
        temp = selected.assign(success=selected.success*accepted,wrong=selected.wrong*accepted,
                               rejected=~accepted)
        means = aggregate(temp)[0][['success','wrong','rejected']].mean()
        risk.append(dict(gate=gate,coverage=1-means.rejected,
                         risk=means.wrong/(1-means.rejected) if means.rejected<1 else np.nan))
    export('risk',pd.DataFrame(risk))
    export('decisions',selected.groupby(['stop','attempts'],dropna=False).agg(
        cases=('pair','size'),passes=('success','sum'),wrong=('wrong','sum')).reset_index())


def main():
    frames = {s:load(s) for s in SPLITS}
    all_data = pd.concat(frames.values())
    assert all_data.groupby('group').split.nunique().max()==1
    assert all_data.groupby('pair').split.nunique().max()==1
    for split,frame in frames.items():
        analyze(split,frame)
    for category,frame in frames['confirmation'].groupby('category'):
        analyze(category.lower(),frame)
    print('Verified',len(all_data),'results and replayed the two selectors on every input.')


if __name__ == '__main__':
    main()
