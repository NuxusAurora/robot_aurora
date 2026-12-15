"""Screen a candidate on development cases, record the exact input for independent qualification."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from core.memory.registry import sha256
from scripts.evaluate_single_step import frozen_actor, trial


def screen(case, path, digest):
    torch.set_num_threads(1)
    return trial(case, frozen_actor(path, digest))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('actor', type=Path)
    p.add_argument('output', type=Path, help='new development report directory')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    digest = sha256(args.actor)
    cases = ([('development', s, .003) for s in range(8103000, 8103004)] + [('nominal', 0, 0.)]
             + [('screen', s, .005) for s in range(8104000, 8104008)])
    passed = 0
    with ProcessPoolExecutor(6) as pool, (args.output/'trials.jsonl').open('x') as f:
        for row in pool.map(partial(screen, path=args.actor, digest=digest), cases):
            passed += row['passed']
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
            print(row['seed'], row['passed'], row['reasons'], flush=True)
    if sha256(args.actor) != digest:
        raise ValueError('model changed during screening')
    report = dict(actor=str(args.actor), actor_sha256=digest, protocol_sha256=sha256(HERE/'protocol-v1.json'),
                  training_sha256=sha256(args.actor.parent/'training.json'),
                  development_sha256=sha256(args.output/'trials.jsonl'), passed=passed, trials=len(cases),
                  frozen_for_qualification=passed == len(cases))
    (args.output/'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    return 0 if report['frozen_for_qualification'] else 2


if __name__ == '__main__':
    sys.exit(main())
