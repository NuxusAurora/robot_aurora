"""Replay the frozen jump or run the preselected additional verification cases."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from apps.runtime.missions import replay_jump
from core.evaluator.jump import verdict
from core.memory.missions import write_json
from core.memory.registry import sha256
from simulation.jump import JumpActor, trial

REPORT = Path(__file__).resolve().parent
CANDIDATE = REPORT/'candidate-3'
MODEL = '43239afce000b98534d55c21706e764ea94037bd222f20d7e1f3036acf647473'
DECISION = '3bec0d399287693695484f902eb3217b9a4cdec55816d77cd4920647816d73fd'


def physical(seed):
    row = trial(JumpActor.load(CANDIDATE/'actor.npy', MODEL), seed)
    return dict(measurements=row, reasons=verdict(row))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--viewer', action='store_true')
    group.add_argument('--verification', type=Path, metavar='NEW_DIRECTORY')
    args = parser.parse_args()
    if args.verification is None:
        record = dict(model=MODEL, candidate=str(CANDIDATE), evaluation=dict(
            report=str(CANDIDATE/'evaluations/decision.json'), sha256=DECISION))
        result = replay_jump(record, 73109, args.viewer, None)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result['outcome'] == 'passed' else 2

    args.verification.mkdir(parents=True, exist_ok=False)
    import numpy as np
    seeds = np.random.default_rng(202612051154).choice(900000, size=16, replace=False) + 100000
    seeds = list(map(int, seeds))
    write_json(args.verification/'cases.json', dict(model=MODEL, seeds=seeds, decision=DECISION))
    if sha256(CANDIDATE/'evaluations/decision.json') != DECISION:
        raise ValueError('qualification changed')
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(physical, seeds))
    passed = sum(not r['reasons'] for r in rows)
    write_json(args.verification/'results.json', dict(model=MODEL, passed=passed, total=len(rows), trials=rows))
    print(f'{passed}/{len(rows)}')
    return 0 if passed == len(rows) else 2


if __name__ == '__main__':
    raise SystemExit(main())
