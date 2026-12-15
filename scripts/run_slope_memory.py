"""Compare three inheritance conditions across paired random seeds in guarded MuJoCo."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
import multiprocessing
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from core.evaluator.slope_memory import POLICY, accepted_first, qualify, suite
from core.evaluator.slope_transfer import verified_flat
from core.locomotion.residual_footsteps import base_id
from core.memory.missions import write_json
from core.memory.registry import sha256
from evolution.experiments.slope_memory import (ARMS, GENERATIONS, MAX_EARLY_SUBMISSIONS, SEEDS,
                                                historical_sensitivity, search_arm)
from scripts.run_slope_transfer import SOURCES as BASE_SOURCES


SOURCES = (*BASE_SOURCES, 'core/evaluator/slope_memory.py', 'evolution/experiments/slope_memory.py',
           'scripts/run_slope_memory.py', 'scripts/trace_slope_support.py')


def experiment(pool, blobs, out):
    out.mkdir(parents=True, exist_ok=False)
    first, digest = accepted_first(blobs)
    memory, origin = historical_sensitivity()
    hashes = {p: sha256(ROOT/p) for p in SOURCES}
    protocol = dict(policy=POLICY, seeds=SEEDS, arms=ARMS, flat_id=base_id(blobs), first_sha256=digest,
                    history=origin, sensitivity=memory.tolist(), source_sha256=hashes,
                    generations=GENERATIONS, population=8, early_submissions=MAX_EARLY_SUBMISSIONS,
                    qualification=[[suite(i, j) for j in range(MAX_EARLY_SUBMISSIONS+1)] for i in range(len(SEEDS))],
                    unseen=[suite(i, 0, generalization=True) for i in range(len(SEEDS))],
                    cost='All completed training and independent qualification physics ticks through first pass; '
                         'full batches charged; later unseen test reported separately. Failure is right-censored.')
    write_json(out/'protocol.json', protocol)
    results = []
    with ThreadPoolExecutor(len(ARMS)) as runners:
        for i, seed in enumerate(SEEDS):
            jobs = [runners.submit(search_arm, pool, blobs, arm, i, first, digest, memory,
                                   out/f'{seed}-{arm}') for arm in ARMS]
            results.extend(job.result() for job in jobs)
    if accepted_first(verified_flat())[1] != digest or any(sha256(ROOT/p) != h for p,h in hashes.items()):
        raise ValueError('a frozen parent or source changed during the experiment')
    write_json(out/'results.json', results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, choices=range(1, 13), default=8)
    parser.add_argument('--evaluate', type=Path, metavar='FROZEN')
    args = parser.parse_args()
    blobs = verified_flat()
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('spawn'),
                             initializer=torch.set_num_threads, initargs=(1,)) as pool:
        if args.evaluate:
            decision = qualify(pool, blobs, args.evaluate, args.output, suite(len(SEEDS), 0))
            print(json.dumps(dict(passed=decision['passed'], ticks=decision['ticks'])))
            return 0 if decision['passed'] else 2
        outcomes = experiment(pool, blobs, args.output)
    print(f'{len(outcomes)} arm/seed runs completed: {args.output / "results.json"}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
