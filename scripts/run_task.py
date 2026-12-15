"""Execute an explicit bounded Goal with the active independently accepted model."""
import argparse
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))
from core.interfaces.brain import Goal
from core.memory.registry import Registry
from apps.runtime.stepping import SURFACES

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('goal', type=Path)
    parser.add_argument('--registry', type=Path, default=ROOT/'data/memory')
    parser.add_argument('--output-root', type=Path, default=ROOT/'data/episodes')
    parser.add_argument('--viewer', action='store_true')
    parser.add_argument('--surface', choices=SURFACES, default='standard', help='flat stepping simulation surface')
    args = parser.parse_args()
    goal = Goal.model_validate_json(args.goal.read_bytes())
    from apps.runtime.tasks import execute_cli_goal
    registry = Registry(args.registry)
    directory = execute_cli_goal(goal, registry, args.output_root, args.viewer, surface=args.surface)
    print(json.dumps({'episode': str(directory)}))

if __name__ == '__main__':
    main()
