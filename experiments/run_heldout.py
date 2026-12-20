"""Evaluate the locked SUIRD test grid. Repeat the same command to resume."""

import argparse
import csv
import hashlib
import json
import platform
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import scipy

from experiments.checkpoints import atomic_json, locked, read, save
from experiments.common import MANIFEST, SEED, development_pairs, save_rows
from experiments.inspect_imaging import CONFIG, digest
from experiments.run_pilot import setup_worker
from src.adaptive_matching import FROZEN, METHODS, Evidence, Matcher, run_candidate, select
from src.dataset_loader import discover_pairs, load_pair
from src.evaluation import registration_metrics, score_checkpoints
from src.image_degradation import conditions, degrade
from src.quality_assessment import assess_quality
from src.registration import register

ROOT = Path("results/phase6")
METRICS = Path("results/metrics")
AUDIT = METRICS / "audit_frames.csv"
BASE = ("sift", "orb", *METHODS[1:], "magsac")
ALL = (*BASE, "exhaustive", "adaptive")
EXPECTED = {
    FROZEN: "71f7e800771a6cb944f2a757d9f95ffbb75e9a63974af0a6b18c810a579ab6d5",
    MANIFEST: "8924b3b2e660722dbc5a959311815a37ec5402598b2f65d264f507b67c45859c",
    CONFIG: "66fa697cf7b7efb34121405246b20fd301b5c74c53768959972221342087a009",
    AUDIT: "a2d33a23fd7bf6ba356427f273882302a62fa5b0b2a94d70b75f2d374f7d8932",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory():
    for path, expected in EXPECTED.items():
        if sha(path) != expected:
            raise ValueError(f"Frozen input changed: {path}")
    files = discover_pairs()
    development_pairs(files)  # Validate the entire inventory and scene grouping.
    with MANIFEST.open() as stream:
        groups = {int(r["pair"]): int(r["group"]) for r in csv.DictReader(stream) if r["split"] == "test"}
    with AUDIT.open() as stream:
        hashes = {(int(r["pair"]), int(r["side"])): r["sha256_rgb"] for r in csv.DictReader(stream)}
    pairs = [(f, groups[f.number], (hashes[f.number, 1], hashes[f.number, 2]))
             for f in files if f.number in groups]
    if len(pairs) != 35 or len(set(groups.values())) != 32:
        raise ValueError("Unexpected test split")
    return pairs


def provenance(pairs, workers):
    sources = sorted(Path("src").glob("*.py")) + [Path("experiments") / name for name in
               ("run_heldout.py", "common.py", "run_pilot.py", "inspect_imaging.py", "checkpoints.py")]
    return dict(split="test", methods=list(ALL), seed=SEED, workers=workers, opencv_threads=1,
                opencl=False, python=platform.python_version(), opencv=cv2.__version__,
                numpy=np.__version__, scipy=scipy.__version__, platform=platform.platform(),
                inputs={path.name: sha(path) for path in EXPECTED},
                code={str(path): sha(path) for path in sources},
                dataset={str(f.number): [sha(f.data), sha(f.labels)] for f, _, _ in pairs},
                imaging=json.loads(CONFIG.read_text()), matcher=json.loads(FROZEN.read_text()))


@lru_cache(maxsize=1)
def verified_pair(files, hashes):
    pair = load_pair(files)
    if (digest(pair.image1), digest(pair.image2)) != hashes:
        raise ValueError(f"Native image mismatch for {files.number}")
    return pair


def fixed(frame, reference, matcher, method):
    cv2.setRNGSeed(matcher.seed)
    if method == "orb":
        return register(frame, reference, "ORB")
    if method == "magsac":
        return register(frame, reference, "SIFT", estimator="magsac")
    return run_candidate(frame, reference, method, matcher.enhancements)[0]


def evaluate(frame, reference, matcher):
    """Compute each fixed candidate once. Selectors can see only geometric evidence."""
    quality = assess_quality(frame)
    fits = {m: fixed(frame, reference, matcher, m) for m in BASE}
    evidence = {m: Evidence.from_result(fits[m]) for m in METHODS}
    decisions = {m: select(quality, matcher.policy, evidence.__getitem__, exhaustive=m == "exhaustive")
                 for m in ("adaptive", "exhaustive")}
    return fits, quality, decisions


def measured_rows(fits, decisions, pair):
    rows = {}
    for m in ALL:
        d = decisions.get(m)
        result = fits.get(d.winner) if d else fits[m]
        if result is None:
            metrics = dict.fromkeys(registration_metrics(fits["sift"], pair))
            metrics.update(status="no_model", **score_checkpoints(None, pair))
        else:
            metrics = registration_metrics(result, pair)
        rows[m] = dict(method=m, winner=d.winner if d else (m if result.status == "ok" else None),
                       attempts=len(d.attempts) if d else 1, stop=d.stop if d else "fixed",
                       confidence=d.confidence if d else None,
                       trace=json.dumps([asdict(a) for a in d.attempts]) if d else None, **metrics)
    return rows


def run_one(item, matcher, directory, run_id):
    key, files, group, hashes, case = item
    pair = verified_pair(files, hashes)
    frame = degrade(pair.image1, case, seed=SEED, pair_id=files.number)
    raw = digest(frame)
    fits, quality, decisions = evaluate(frame, pair.image2, matcher)
    if digest(frame) != raw or digest(pair.image2) != hashes[1]:
        raise ValueError("Registration modified input pixels")
    common = dict(pair=files.number, category=files.category, group=group, **asdict(case),
                  input_sha256=raw, reference_sha256=hashes[1], **quality)
    rows = [dict(**common, **r) for r in measured_rows(fits, decisions, pair).values()]
    save(directory / f"{key}.json", run_id, key, rows)
    return key


def grid(pairs):
    cases = list(conditions(json.loads(CONFIG.read_text())))
    return [(f"p{f.number:03d}-{i:02d}", f, g, hashes, c)
            for f, g, hashes in pairs for i, c in enumerate(cases)]


def collect(directory, run_id, items):
    rows, todo = [], []
    for item in items:
        key, files, group, hashes, case = item
        data = read(directory / f"{key}.json", run_id, key)
        if data is None:
            todo.append(item)
            continue
        if ([r["method"] for r in data] != list(ALL) or len({r["input_sha256"] for r in data}) != 1
                or any(r["pair"] != files.number or r["group"] != group or r["reference_sha256"] != hashes[1]
                       or any(r[k] != v for k, v in asdict(case).items()) for r in data)):
            raise ValueError(f"Invalid grid entry {key}")
        rows.extend(data)
    return rows, todo


def run(workers, limit=None):
    pairs = inventory()
    metadata = provenance(pairs, workers)
    directory = ROOT / "grid"
    items = grid(pairs)
    with locked(directory, metadata) as run_id:
        _, pending = collect(directory, run_id, items)
        done = len(items) - len(pending)
        print(f"{done}/{len(items)} inputs already verified", flush=True)
        if pending:
            matcher = Matcher.load()
            with ProcessPoolExecutor(max_workers=workers, initializer=setup_worker) as pool:
                futures = {pool.submit(run_one, i, matcher, directory, run_id): i[0] for i in pending[:limit]}
                for job in as_completed(futures):
                    try:
                        job.result()
                    except Exception as error:
                        for other in futures:
                            other.cancel()
                        raise RuntimeError(f"Failed at {futures[job]}") from error
                    done += 1
                    if done % 25 == 0 or done == len(items):
                        print(f"{done}/{len(items)} saved", flush=True)
        rows, pending = collect(directory, run_id, items)
        if pending:
            print(f"Paused with {len(pending)} inputs left. Repeat without --limit to finish.")
            return
        if provenance(pairs, workers) != metadata:
            raise ValueError("Inputs changed during the run")
        path = METRICS / "heldout.csv"
        pending_csv = path.with_suffix(".csv.tmp")
        save_rows(pending_csv, rows)
        pending_csv.replace(path)
        atomic_json(METRICS / "heldout_run.json", dict(**metadata, run_id=run_id, inputs_count=len(items),
                    rows=len(rows), csv_sha256=sha(path)))
        print(f"Complete: {len(rows)} paired method rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, help="Stop after this many new inputs")
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Workers and limit must be positive")
    run(args.workers, args.limit)
