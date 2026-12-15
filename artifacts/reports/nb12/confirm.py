"""Repeat the ten-step physical criteria at four new tilts, from both starting feet."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import multiprocessing
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from core.evaluator.level_gait import POLICY, assess, trial
from core.memory.missions import write_json
from core.memory.registry import sha256
from scripts.evaluate_level_gait import snapshot


def cases():
    rows = []
    for seed in (1270301, 1270302, 1270303, 1270304):
        angles = np.random.default_rng(seed).uniform(-.005,.005,2).tolist()
        rows.extend(dict(seed=seed, first_foot=side, angles=angles, split='confirmation') for side in ('left','right'))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('output', type=Path, help='new directory')
    args = parser.parse_args()
    weights, digest = snapshot(args.candidate)
    args.output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context('spawn')) as pool:
        rows = list(pool.map(partial(trial, snapshot=weights),cases()))
    observations = []
    for row, case in zip(rows,cases(),strict=True):
        if (any(row[k] != v for k,v in case.items()) or row['model_sha256'] != digest
                or row['requested_steps'] != 10 or row['surface'] != 'standard'):
            raise ValueError('unexpected confirmation evidence')
        metrics,reasons = assess(row)
        observations.append(dict(**case, passed=not reasons, reasons=reasons, metrics=metrics))
    passed = sum(r['passed'] for r in observations)
    write_json(args.output/'trials.json', rows)
    write_json(args.output/'decision.json',dict(policy=POLICY,model_sha256=digest,passed=passed==len(rows),
               passed_count=passed,trials=len(rows),trials_sha256=sha256(args.output/'trials.json'),
               observations=observations))
    print(f'{passed}/{len(rows)}')
    return 0 if passed == len(rows) else 2


if __name__ == '__main__':
    sys.exit(main())
