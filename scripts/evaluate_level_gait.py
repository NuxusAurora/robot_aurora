"""Independently qualify a frozen gait, or replay one walk through the guarded simulator."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
from io import BytesIO
import json
import multiprocessing
from pathlib import Path
import sys
from uuid import uuid4

import torch

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from core.evaluator.level_gait import POLICY, assess, cases, decide, trial
from core.locomotion.level_gait import LevelGaitActor
from core.memory.missions import write_json
from core.memory.registry import sha256
from simulation.level_gait import run_level_gait


def snapshot(candidate):
    weights = (candidate/'actor.pt').read_bytes()
    digest = hashlib.sha256(weights).hexdigest()
    if json.loads((candidate/'training.json').read_text())['model_sha256'] != digest:
        raise ValueError('candidate snapshot does not match the training manifest')
    return weights, digest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--reports', type=Path, default=ROOT/'artifacts/reports/nb12')
    parser.add_argument('--workers', type=int, choices=range(1, 9), default=4)
    parser.add_argument('--replay', action='store_true', help='run one walk instead of the qualification suite')
    parser.add_argument('--viewer', action='store_true', help='show a single replay at simulation speed')
    parser.add_argument('--first', choices=('left','right'))
    parser.add_argument('--steps', type=int, choices=range(4,11))
    args = parser.parse_args(argv)
    replay = args.replay or args.viewer
    if not replay and (args.first or args.steps):
        parser.error('--first and --steps select a single --replay or --viewer walk')
    weights, digest = snapshot(args.candidate)
    mode = 'replay' if replay else 'qualification'
    directory = args.reports / f'{mode}-{uuid4().hex[:12]}'
    directory.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    if replay:
        actor = LevelGaitActor.load(BytesIO(weights))
        row = run_level_gait(actor, args.steps or 10, args.first or 'right', viewer=args.viewer)
        metrics, reasons = assess(row)
        rows = [dict(**row, model_sha256=digest)]
        result = dict(policy=POLICY, model_sha256=digest, metrics=metrics, reasons=reasons, passed=not reasons)
    else:
        with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            rows = list(pool.map(partial(trial, snapshot=weights), cases()))
        result = decide(rows, digest)
    write_json(directory/'trials.json', rows)
    result.update(mode=mode, trials_sha256=sha256(directory/'trials.json'))
    write_json(directory/'decision.json', result)
    print(json.dumps(dict(report=str(directory/'decision.json'), passed=result['passed'],
                          passed_count=int(result['passed']) if replay else result['passed_count'],
                          trials=len(rows), model_sha256=digest)))
    return 0 if result['passed'] else 2


if __name__ == '__main__':
    sys.exit(main())
