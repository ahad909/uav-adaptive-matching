"""Paired serial timing on 15 different v1 benchmark groups. Warm up before timing."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import resource
import time

import cv2
import numpy as np
import pandas as pd

from experiments.benchmark import outcome, variants
from experiments.checkpoints import locked, read, save, checksum
from experiments.conditions import cases, inputs
from experiments.study import CACHE, FROZEN, OUT, catalog, metadata, setup
from src.controls import CONTROLS, control
from src.dataset_loader import load_pair
from src.fusion import Config, register

METHODS = (*CONTROLS, 'combined', 'exhaustive', 'proposal_mixed', 'fixed_order',
           'no_early_stop', 'no_reuse')


def sample(data):
    rng = np.random.default_rng(867)
    groups = {}
    for n, (_, _, split, group) in sorted(data.items()):
        if split == 'test':
            groups.setdefault(group, []).append(n)
    selected = rng.choice(sorted(groups), 15, replace=False)
    schedule = ('clean','blur','darkness','noise','combined')
    for i, group in enumerate(selected):
        family = schedule[i % 5]
        eligible = [(j,c) for j,c in enumerate(cases()) if c.family == family and
                    (family == 'clean' or c.level == 1 + 2*(i//5))]
        yield int(rng.choice(groups[group])), eligible[int(rng.integers(len(eligible)))]


def timed(a, b, name, cfg):
    if name in CONTROLS:
        r, k = control(a,b,name)
        return r, dict(attempts=k)
    return register(a,b,cfg[name],exhaustive=name=='exhaustive')


def measure():
    setup()
    data = catalog()
    cfg = Config(**json.loads(FROZEN.read_text()))
    paths = dict(variants(cfg), no_reuse=replace(cfg,reuse=False))
    grid = CACHE/'test'
    manifest = json.loads((grid/'manifest.json').read_text())
    if manifest != metadata(Path('experiments/benchmark.py').resolve(),8,True):
        raise ValueError('Benchmark provenance mismatch')
    run_id = checksum(manifest)
    cpu = next(line.split(':')[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
               if line.startswith('model name'))
    info = dict(metadata(__file__,1,True), cpu=cpu, benchmark=run_id,
                tested_threads=[1,4], repeats=3, opencl=False)
    folder = CACHE/'timing'
    samples = list(sample(data))
    rows = []
    with locked(folder, info) as timing_id:
        for threads in (1,4):
            cv2.setNumThreads(threads)
            methods = METHODS if threads==1 else ('sift','sensitive_magsac','combined','exhaustive')
            subset = samples if threads==1 else samples[5:10]
            warm = False
            for trial in range(3):
                for number,(index,case) in subset:
                    key = f'p{number:03d}-{index:02d}'
                    block = f'{threads}-{trial}-{key}'
                    path = folder/(block+'.json')
                    cached = read(path,timing_id,block)
                    if cached is not None:
                        rows.extend(cached)
                        continue
                    expected = read(grid/(key+'.json'),run_id,key)
                    pair = load_pair(data[number][0])
                    a,b,_ = inputs(pair,number,case)
                    assert hashlib.sha256(a.tobytes()+b.tobytes()).hexdigest()==expected['input_hash']
                    if not warm:
                        for method in methods:
                            timed(a,b,method,paths)
                        warm = True
                    order = np.random.default_rng([867,trial,number]).permutation(methods)
                    current = []
                    for method in order.tolist():
                        start = time.perf_counter_ns()
                        r,d = timed(a,b,method,paths)
                        ms = (time.perf_counter_ns()-start)/1e6
                        actual = outcome(r,d,pair,None,None)
                        wanted = expected['rows']['combined' if method=='no_reuse' else method]
                        same = all(actual[k]==wanted[k] for k in ('returned','success','attempts','winner'))
                        if threads == 1 and not same:
                            raise ValueError((block,method,actual,wanted))
                        power = Path('/sys/class/power_supply/ADP1/online')
                        current.append(dict(pair=number,family=case.family,level=case.level,
                                            trial=trial,threads=threads,method=method,ms=ms,
                                            matched=same,ac=power.read_text().strip() if power.exists() else '',
                                            process_peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
                    save(path,timing_id,block,current)
                    rows.extend(current)
                    print(block,len(rows),flush=True)
    result = pd.DataFrame(rows)
    result.to_csv(OUT/'live.csv',index=False)
    by_case = result.groupby(['threads','method','pair']).ms.median().reset_index()
    summary = []
    for threads, frame in by_case.groupby('threads'):
        table = frame.pivot(index='pair',columns='method',values='ms')
        draw = np.random.default_rng(867).integers(0,len(table),(10000,len(table)))
        for method in table.columns:
            vs = table['combined']-table[method]
            lo,hi = np.percentile(vs.to_numpy()[draw].mean(1),[2.5,97.5])
            summary.append(dict(threads=threads,method=method,n=len(table),mean_ms=table[method].mean(),
                                median_ms=table[method].median(),p95_ms=table[method].quantile(.95),
                                delta_ms=vs.mean(),lo=lo,hi=hi))
    pd.DataFrame(summary).to_csv(OUT/'timing.csv',index=False)


if __name__ == '__main__':
    measure()
