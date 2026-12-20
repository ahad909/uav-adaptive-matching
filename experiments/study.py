"""Resumable paired measurements. Each checkpoint belongs to one pair and one condition."""
import csv
import platform
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import cv2
import numpy as np
import scipy

from experiments.checkpoints import locked, read, save
from experiments.conditions import cases, inputs
from experiments.inventory import INVENTORY, LATEST, digest, FRESH
from src.dataset_loader import discover_pairs, load_pair

CACHE = Path('results/cache')
OUT = Path('results/metrics')
FROZEN = Path('configs/combined.json')


def setup():
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cv2.setRNGSeed(867)


def catalog():
    with INVENTORY.open() as stream:
        records = {int(r['pair']): r for r in csv.DictReader(stream)}
    original = {f.number:f for f in discover_pairs()}
    latest = {f.number:f for f in discover_pairs(LATEST)}
    assert len(original) == 50 and set(records) == set(original) | set(FRESH)
    result = {}
    for n, row in records.items():
        f = latest[n] if n in FRESH else original[n]
        if [digest(f.data), digest(f.labels), digest(latest[n].labels)] != [
                row['data'], row['labels'], row['revision']]:
            raise ValueError(f'Dataset changed for pair {n}')
        result[n] = (f, latest[n], row['split'], int(row['group']))
    return result


def metadata(script, workers, frozen):
    files = [Path(script), Path(__file__), INVENTORY, Path('configs/gf_afm.json'),
             Path('experiments/conditions.py'), Path('experiments/inventory.py'),
             Path('experiments/checkpoints.py'), *Path('src').glob('*.py'), *Path('legacy').glob('*.py')]
    if frozen:
        files.append(FROZEN)
    return dict(seed=867, workers=workers, threads=1, opencv=cv2.__version__, numpy=np.__version__,
                python=platform.python_version(), scipy=scipy.__version__,
                files={p.name if p.is_absolute() else str(p):digest(p) for p in files})


def task(func, item, path, run_id):
    key, files, case = item
    f, latest, split, group = files
    pair = load_pair(f)
    a, b, truth = inputs(pair, f.number, case)
    rows = func(a, b, truth, pair, latest, case)
    save(path, run_id, key, rows)


def measure(stage, func, script, workers=8):
    setup()
    data = catalog()
    dev = stage == 'calibration'
    items = []
    for number, files in data.items():
        if dev and files[2] != 'development':
            continue
        if not dev and files[2] != stage:
            continue
        for index, case in enumerate(cases()):
            if dev and not 1 <= index <= 45:
                continue
            items.append((f'p{number:03d}-{index:02d}', files, case))
    if not items:
        raise ValueError(stage)
    folder = CACHE / stage
    identity = metadata(script, workers, not dev)
    with locked(folder, identity) as run_id:
        pending = []
        for item in items:
            path = folder / (item[0]+'.json')
            if read(path, run_id, item[0]) is None:
                pending.append((item, path))
        print(stage, len(items)-len(pending), 'completed of',len(items),flush=True)
        if pending:
            with ProcessPoolExecutor(workers, initializer=setup) as pool:
                jobs = {pool.submit(task, func, item, path, run_id):item[0] for item,path in pending}
                for i, job in enumerate(as_completed(jobs), len(items)-len(pending)+1):
                    job.result()
                    if i % 50 == 0 or i == len(items):
                        print(stage, i, '/', len(items), jobs[job], flush=True)
        if metadata(script, workers, not dev) != identity:
            raise ValueError('Code changed while running')
        return [(files, case, read(folder/(key+'.json'), run_id, key)) for key,files,case in items]
