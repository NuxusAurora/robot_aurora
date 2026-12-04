"""Plan a single natural-language task with Codex, then run the verified local skill."""
import argparse
import json
import sys
from pathlib import Path
from uuid import uuid4
ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))
from apps.brain_service.factory import configured_service, DEFAULT_CONFIG
from apps.brain_service.service import BrainService
from apps.runtime.tasks import execute_goal
from core.interfaces.brain import BrainRequest
from core.memory.registry import Registry
from simulation.mujoco_env import MujocoEnv

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('instruction')
    parser.add_argument('--brain-config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--registry', type=Path, default=ROOT/'data/memory')
    parser.add_argument('--output-root', type=Path, default=ROOT/'data/episodes')
    parser.add_argument('--viewer', action='store_true')
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    # A fresh simulation task begins at the same fixed reset state used by run_episode.
    state = MujocoEnv('planning-'+uuid4().hex[:8]).last_verified_sample.state
    request = BrainRequest(instruction=args.instruction, state=state)
    try:
        service = configured_service(args.brain_config)
    except Exception:
        service = BrainService(None)
    reply = service.plan(request)
    registry = Registry(args.registry)
    registry.record('brain_reply', {'backend': type(service).__name__,
                                  'requested_model': getattr(service.config, 'model', None),
                                  'request': request.model_dump(mode='json'),
                                  'reply': reply.model_dump(mode='json')})
    print(reply.model_dump_json(), flush=True)
    if not args.plan_only:
        print(execute_goal(reply.goal, registry, args.output_root, args.viewer))

if __name__ == '__main__':
    main()
