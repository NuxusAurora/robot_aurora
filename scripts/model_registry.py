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
    parser.add_argument('action', choices=('status', 'rollback', 'usage', 'motion-status', 'motion-activate',
                                          'motion-rollback', 'footstep-status', 'footstep-rollback',
                                          'turn-status', 'turn-rollback'))
    parser.add_argument('--evaluation', help='accepted independent evaluation for motion-activate')
    parser.add_argument('--registry', type=Path, default=ROOT/'data/memory')
    parser.add_argument('--surface', choices=('standard','uneven','low-friction'), default='standard')
    parser.add_argument('--stride-cm', type=float, default=8.)
    args = parser.parse_args()
    if (args.action == 'motion-activate') != (args.evaluation is not None):
        parser.error('--evaluation is required only for motion-activate')
    if args.action == 'usage':
        from core.memory.cognition_budget import CallBudget
        print(json.dumps(CallBudget(args.registry/'cognition.sqlite3').summary(), indent=2))
        return
    registry = Registry(args.registry)
    if args.action.startswith(('footstep-', 'turn-')):
        from core.memory.footstep_registry import FootstepRegistry, TurnWalkRegistry
        feet = TurnWalkRegistry(registry) if args.action.startswith('turn-') else FootstepRegistry(registry)
        stride = args.stride_cm / 100
        if args.action.endswith('-rollback'):
            feet.rollback(args.surface, stride)
        print(json.dumps(feet.lookup(args.surface, stride, exact=True), indent=2))
        return
    if args.action.startswith('motion-'):
        from core.memory.motion_registry import MotionRegistry
        motion = MotionRegistry(registry)
        if args.action == 'motion-activate':
            motion.activate(args.evaluation)
        elif args.action == 'motion-rollback':
            motion.rollback()
        print(json.dumps({'active_motion_id': motion.active_id(), 'release': motion.release_id(),
                          'events': [e for e in registry.history() if e['kind'].startswith('motion_')]}, indent=2))
        return
    if args.action == 'rollback':
        registry.rollback()
    print(json.dumps({'active_id': registry.active_id(), 'events': registry.history()}, indent=2))

if __name__ == '__main__':
    main()
