import numpy as np
import pandas as pd
from experiments.report import aggregate, MEASURES, contrasts, precision
from experiments.timing import sample
from experiments.conditions import cases


def test_balanced_case_and_group_weights():
    rows = []
    for n,g in [(1,1),(2,1),(3,3)]:
        for case in list(cases())[1:46]:
            for method in ('combined','control'):
                success = float(case.family=='darkness' and method=='combined')
                fields = {k:0. for k in MEASURES}
                fields.update(success=success,rejected=1-success)
                rows.append(dict(pair=n,group=g,category='demo',method=method,
                                 family=case.family,level=case.level,**fields))
    pairs,cells = aggregate(pd.DataFrame(rows))
    assert len(cells)==120
    interval = contrasts(pairs).query("method=='control' and metric=='success'").iloc[0]
    assert np.allclose([interval.delta,interval.low,interval.high],.25)


def test_precision_empty_lists_have_zero_yield():
    rows = []
    for count in (2,0):
        r = dict(method='example',grid_success=float(count>0),grid_median=0.,excluded=1)
        for stage in ('tentative','verified'):
            r[stage]=count
            for tol in (3,5):
                r[f'{stage}_correct{tol}']=count
                r[f'{stage}_precision{tol}']=1 if count else None
        rows.append(r)
    row = precision(pd.DataFrame(rows)).iloc[0]
    assert row.verified_sets==1 and row.verified_count==2
    assert row.verified_macro3==row.verified_micro3==1 and row.grid_success==.5


def test_timing_respects_groups():
    data={n:(None,None,'test',n//2) for n in range(40)}
    values = list(sample(data))
    assert values == list(sample(data))
    assert len({n//2 for n,_ in values})==len(values)==15
    assert {case.family for _,(_,case) in values}=={'clean','blur','noise','darkness','combined'}
