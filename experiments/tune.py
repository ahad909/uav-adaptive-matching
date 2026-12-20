"""Leave one scene group out. Cache geometric evidence on development only."""
from itertools import product
import json
import numpy as np

from experiments.study import FROZEN, OUT, measure
from experiments.common import save_rows
from experiments.checkpoints import atomic_json
from src.evaluation import score_checkpoints
from src.fusion import Config, Search, order, terms, PROFILES


def observations(a, b, truth, pair, latest, case):
    search = Search(a, b)
    stages = order(a)
    out = {}
    for estimator, adaptive in product(('magsac','ransac'), (False,True)):
        cfg = Config(estimator, 'mixed', 1, 0, 5, adaptive_filters=adaptive)
        rows = []
        for i in range(5):
            r = search.observe(stages[:i+1], cfg)
            rows.append([terms(r), score_checkpoints(r.homography, pair)['success']])
        out[estimator+str(adaptive)] = rows
    return out


def fit(data):
    numbers = sorted({files[0].number for files,_,_ in data})
    groups = {f.number:g for (f,_,_,g),_,_ in data}
    assert len(numbers)==15 and len(set(groups.values()))==13
    weights = np.zeros((len(numbers),len(data)))
    for i, ((f,_,_,_), case, _) in enumerate(data):
        repeats = dict(blur=3, darkness=1, noise=2, combined=3)[case.family]
        weights[numbers.index(f.number),i] = 1/(20*repeats)
    assert np.allclose(weights.sum(axis=1),1)
    grid, values = [], []
    for estimator, adaptive in product(('magsac','ransac'), (False,True)):
        raw = [d[estimator+str(adaptive)] for _,_,d in data]
        x = np.array([[v or [-1.]*4 for v,_ in row] for row in raw])
        success = np.array([[ok for _,ok in row] for row in raw])
        for profile in ('mixed','area','count'):
            scores = x @ PROFILES[profile]
            for budget, stop in product((3,4,5), (.50,.60,.70,.80,.90)):
                reached = scores[:,:budget] >= stop
                attempts = np.where(reached.any(1),reached.argmax(1)+1,budget)
                winner = np.where(np.arange(5)<attempts[:,None],scores,-2).argmax(1)
                index = np.arange(len(raw)), winner
                for accept in (.25,.35,.45,.55,.65):
                    if accept > stop:
                        continue
                    accepted = scores[index]>=accept
                    metrics = weights @ np.column_stack((accepted & success[index],
                                                          accepted & ~success[index], attempts))
                    grid.append(dict(estimator=estimator,profile=profile,stop=stop,
                                     accept=accept,budget=budget,adaptive_filters=adaptive))
                    values.append(metrics)
    values = np.array(values)
    utility = values[:,:,0] - 2*values[:,:,1] - .005*(values[:,:,2]-1)
    def choose(mask):
        return int(np.argmax(np.round(utility[:,mask].mean(1),12)))
    folds = []
    for group in sorted(set(groups.values())):
        held = np.array([groups[n]==group for n in numbers])
        j = choose(~held)
        for k in np.flatnonzero(held):
            ok,wrong,count = values[j,k]
            folds.append(dict(pair=numbers[k], group=group, **grid[j], success=ok,
                              wrong=wrong, attempts=count))
    save_rows(OUT/'folds.csv',folds)
    rows = [dict(**cfg,success=ok,wrong=bad,attempts=count,utility=u)
            for cfg,(ok,bad,count),u in zip(grid,values.mean(1),utility.mean(1))]
    save_rows(OUT/'calibration.csv',rows)
    best = choose(np.ones(len(numbers),bool))
    print(len(rows), rows[best], 'out-of-fold', np.mean([[r[k] for k in ('success','wrong','attempts')]
                                                        for r in folds],axis=0))
    if FROZEN.exists() and json.loads(FROZEN.read_text()) != grid[best]:
        raise RuntimeError('Existing freeze differs')
    atomic_json(FROZEN,grid[best])


if __name__ == '__main__':
    fit(measure('calibration', observations, __file__))
