"""Qualify a frozen left/right pair on one surface using the independent multi-length suite."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from core.evaluator.footstep_release import evaluate
from core.memory.footstep_registry import FootstepRegistry
from core.memory.registry import Registry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--surface', choices=('standard','uneven','low-friction'), default='standard')
    parser.add_argument('--registry', type=Path, default=ROOT/'data/memory')
    parser.add_argument('--reports', type=Path, default=ROOT/'artifacts/reports/footsteps')
    parser.add_argument('--workers', type=int, choices=range(1,9), default=4)
    parser.add_argument('--activate', action='store_true')
    args = parser.parse_args()
    store = FootstepRegistry(Registry(args.registry))
    model = store.register(args.candidate)
    decision, path = evaluate(store,model,args.surface,args.reports,args.workers)
    result = dict(decision=decision,report=str(path))
    if decision['passed'] and args.activate:
        result['release'] = store.activate(decision['evaluation'])
    print(json.dumps(result))
    return 0 if decision['passed'] else 2


if __name__ == '__main__':
    sys.exit(main())
