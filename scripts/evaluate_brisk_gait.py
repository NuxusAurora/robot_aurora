"""Run a frozen brisk gait and NB-12 under identical conditions in MuJoCo."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from io import BytesIO
import json
import multiprocessing
from pathlib import Path
import sys
from uuid import uuid4

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from core.evaluator.brisk_gait import POLICY_SHA256, assess_pair, policy
from core.evaluator.pelvis import PelvisTrace
from core.locomotion.brisk_gait import BriskGaitActor
from core.locomotion.level_gait import LevelGaitActor
from core.memory.missions import write_json
from core.memory.registry import sha256
from scripts.evaluate_level_gait import snapshot
from simulation.level_gait import run_level_gait


BASELINE = ROOT/'evolution/candidates/nb12-level-r4'


def trial(case, *, models, output, viewer=False):
    torch.set_num_threads(1)
    rows, traces = {}, {}
    for name, model_type in (('baseline', LevelGaitActor), ('candidate', BriskGaitActor)):
        weights, digest = models[name]
        trace = PelvisTrace()
        row = run_level_gait(model_type.load(BytesIO(weights)), 10, case['first_foot'], angles=case['angles'],
                             viewer=viewer and name == 'candidate', on_tick=trace.observe)
        rows[name] = row | case | dict(model_sha256=digest)
        traces[name] = trace.array()
    path = output / f"{case['seed']}-{case['first_foot']}.npz"
    with path.open('xb') as stream:
        np.savez_compressed(stream, **traces)
    decision = assess_pair(rows, traces, case, models['candidate'][1])
    return dict(case=case, rows=rows, trace_file=path.name, trace_sha256=sha256(path)), decision


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--confirmation', action='store_true')
    mode.add_argument('--replay', action='store_true')
    mode.add_argument('--viewer', action='store_true', help='show the new model at simulation speed')
    parser.add_argument('--first', choices=('left','right'))
    parser.add_argument('--workers', type=int, choices=range(1,9), default=4)
    parser.add_argument('--reports', type=Path, default=ROOT/'artifacts/reports/nb13')
    args = parser.parse_args(argv)
    replay = args.replay or args.viewer
    if args.first and not replay:
        parser.error('--first selects a single replay')
    suite = 'replay' if replay else 'confirmation' if args.confirmation else 'primary'
    spec = policy()
    models = dict(baseline=snapshot(BASELINE), candidate=snapshot(args.candidate))
    if models['baseline'][1] != spec['baseline_sha256']:
        raise ValueError('wrong baseline snapshot')
    output = args.reports / f'{suite}-{uuid4().hex[:12]}'
    output.mkdir(parents=True, exist_ok=False)
    run = partial(trial, models=models, output=output)
    if replay:
        case = next(c for c in spec['primary'] if c['first_foot'] == (args.first or 'right'))
        results = [run(case, viewer=args.viewer)]
    else:
        with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            results = list(pool.map(run, spec[suite]))
    records, observations = zip(*results)
    write_json(output/'trials.json', records)
    passed = sum(o['passed'] for o in observations)
    result = dict(suite=suite, policy_sha256=POLICY_SHA256, baseline_sha256=models['baseline'][1],
                  model_sha256=models['candidate'][1], trials_sha256=sha256(output/'trials.json'),
                  pairs=len(results), passed_count=passed, passed=passed == len(results), observations=observations)
    write_json(output/'decision.json', result)
    print(json.dumps(dict(report=str(output/'decision.json'), pairs=len(results), passed=passed)))
    return 0 if result['passed'] else 2


if __name__ == '__main__':
    sys.exit(main())
