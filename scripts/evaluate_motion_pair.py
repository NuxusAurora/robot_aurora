"""Register, independently evaluate, and optionally activate a pair of locomotion actors."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from core.evaluator.locomotion import evaluate_pair
from core.memory.motion_registry import MotionRegistry
from core.memory.registry import Registry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('gait', type=Path)
    parser.add_argument('stop_actor', type=Path)
    parser.add_argument('--registry', type=Path, default=ROOT/'data/memory')
    parser.add_argument('--reports', type=Path, default=ROOT/'artifacts/reports/motion-releases')
    parser.add_argument('--workers', type=int, choices=range(1, 9), default=4)
    parser.add_argument('--activate', action='store_true')
    args = parser.parse_args()
    registry = MotionRegistry(Registry(args.registry))
    pair = registry.register(args.gait, args.stop_actor)
    decision = evaluate_pair(registry, pair.id, args.reports, args.workers)
    print(json.dumps(decision))
    if not decision['passed']:
        raise SystemExit(2)
    if args.activate:
        registry.activate(decision['evaluation_id'])


if __name__ == '__main__':
    main()
