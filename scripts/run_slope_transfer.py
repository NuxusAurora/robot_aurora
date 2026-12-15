"""Train and compare a flat-start and a slope-start residual in isolated MuJoCo trials."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from core.evaluator.slope_transfer import (ACCEPTANCE, FIRST, POLICY, SECOND, cases, evaluate_frozen,
                                           verified_flat)
from core.locomotion.residual_footsteps import SHAPE, base_id, checkpoint
from core.memory.missions import write_json
from core.memory.registry import sha256
from evolution.experiments.slope_transfer import (GENERATIONS, POPULATION, SEARCH_SEED, search,
                                                  training_cases)


SOURCES = ('core/locomotion/residual_footsteps.py', 'core/locomotion/footsteps.py',
           'simulation/walking.py', 'simulation/terrains/catalog.py', 'simulation/motion_env.py',
           'core/evaluator/slope_transfer.py', 'core/evaluator/walking.py',
           'core/guardian/safety.py', 'core/locomotion/spinal.py', 'assets/robots/unitree_g1/SIMULATION_LIMITS.json',
           'evolution/experiments/slope_transfer.py', 'scripts/run_slope_transfer.py')


def experiment(pool, blobs, out):
    out.mkdir(parents=True, exist_ok=False)
    source_hashes = {name: sha256(ROOT / name) for name in SOURCES}
    policy = dict(policy=POLICY, base_id=base_id(blobs), base_decision_sha256=sha256(ACCEPTANCE),
                  sources=source_hashes, generations=GENERATIONS, population=POPULATION,
                  mutation_seed=SEARCH_SEED, training_cases=[training_cases(d) for d in (FIRST, SECOND)],
                  first_suite=cases('first'), final_suite=cases('final'),
                  selection='Two-step search; at most two ten-step training checks per generation. '
                            'Count every completed physics tick through the entire passing batch.')
    write_json(out / 'protocol.json', policy)
    flat = checkpoint(np.zeros(SHAPE), base_id(blobs))
    write_json(out / 'flat.json', flat)
    flat_hash = sha256(out / 'flat.json')
    def stage(name, parent, parent_hash, degrees, suite):
        folder = out / name
        training = search(pool, blobs, parent, degrees, folder, parent_hash)
        decision = evaluate_frozen(pool, blobs, folder / 'candidate.json', folder / 'evaluation', suite)
        return dict(training=training, decision=decision)

    results = {'first': stage('first', flat, flat_hash, FIRST, 'first')}
    if results['first']['decision']['passed']:
        accepted = (out / 'first/candidate.json').read_bytes()
        accepted_hash = hashlib.sha256(accepted).hexdigest()
        if accepted_hash != results['first']['decision']['candidate_sha256']:
            raise ValueError('accepted first skill changed before inheritance')
        results['inherited'] = stage('inherited', json.loads(accepted), accepted_hash, SECOND, 'final')
        results['flat_start'] = stage('flat_start', flat, flat_hash, SECOND, 'final')
    else:
        results['second_stage_skipped'] = 'first skill failed independent retention or slope qualification'
    if base_id(verified_flat()) != policy['base_id'] or any(sha256(ROOT / n) != h for n,h in source_hashes.items()):
        raise RuntimeError('experiment sources or flat parent changed during the run')
    write_json(out / 'results.json', results)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='new directory for experiment evidence')
    parser.add_argument('--workers', type=int, choices=range(1, 9), default=6)
    parser.add_argument('--evaluate', type=Path, metavar='CHECKPOINT', help='only run independent qualification')
    parser.add_argument('--suite', choices=('first', 'final'), default='final')
    args = parser.parse_args(argv)
    blobs = verified_flat()
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('spawn'),
                             initializer=torch.set_num_threads, initargs=(1,)) as pool:
        if args.evaluate:
            result = evaluate_frozen(pool, blobs, args.evaluate, args.output, args.suite)
            print(f"Independent qualification passed: {result['passed']}", flush=True)
            return 0 if result['passed'] else 2
        results = experiment(pool, blobs, args.output)
    print(args.output / 'results.json', flush=True)
    return 0 if 'inherited' in results and results['inherited']['decision']['passed'] else 2


if __name__ == '__main__':
    sys.exit(main())
