"""Inspect local model history or atomically restore the previous accepted version."""
import argparse
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))
from core.memory.registry import Registry

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('status', 'rollback', 'usage'))
    parser.add_argument('--registry', type=Path, default=ROOT/'data/memory')
    args = parser.parse_args()
    if args.action == 'usage':
        from core.memory.cognition_budget import CallBudget
        print(json.dumps(CallBudget(args.registry/'cognition.sqlite3').summary(), indent=2))
        return
    registry = Registry(args.registry)
    if args.action == 'rollback':
        registry.rollback()
    print(json.dumps({'active_id': registry.active_id(), 'events': registry.history()}, indent=2))

if __name__ == '__main__':
    main()
