"""Interpret one instruction, execute it in MuJoCo and supervise bounded independent improvement."""
import argparse
import json
import os
import sys
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from apps.brain_service.factory import DEFAULT_CONFIG, configured_service
from apps.runtime.diagnostics import failure_reason
from apps.runtime.missions import run_mission
from apps.runtime.stepping import signal_requests
from core.interfaces.brain import BrainRequest
from core.interfaces.mission import Objective, check_interpretation
from core.memory.missions import MissionJournal
from core.memory.registry import Registry
from simulation.mujoco_env import MujocoEnv


def interpret_instruction(service, instruction):
    state = MujocoEnv('planning-'+uuid4().hex[:8]).last_verified_sample.state
    request = BrainRequest(instruction=instruction, state=state)
    if service is None:
        raise ValueError('unconfigured')
    return service.interpret(request)


def main(argv=None, *, viewer_factory=None, mission_started=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('instruction', nargs='?')
    source.add_argument('--objective', type=Path, help='explicit structured objective JSON')
    source.add_argument('--resume', metavar='MISSION_ID')
    parser.add_argument('--brain-config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--registry', type=Path, default=ROOT/'data/memory')
    parser.add_argument('--output-root', type=Path, default=ROOT/'data/episodes')
    parser.add_argument('--viewer', action='store_true')
    parser.add_argument('--surface', choices=('standard', 'low-friction', 'uneven'))
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--planner', choices=('codex', 'local'), default='codex')
    parser.add_argument('--require-approval', action='store_true', help='pause the first experiment for operator review')
    parser.add_argument('--decision', choices=('approve', 'reject'), help='decide the pending proposal on --resume')
    parser.add_argument('--jump-parent', type=Path, metavar='ACTOR', help='start an approved jump experiment from these frozen weights')
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument('--max-rounds', type=int, choices=range(9))
    budget.add_argument('--until-complete', action='store_true', help='keep trying distinct training experiments')
    parser.add_argument('--additional-rounds', type=int, choices=range(1,9))
    parser.add_argument('--workers', type=int, choices=range(1,9), default=4)
    args = parser.parse_args(argv)
    if (args.additional_rounds and (not args.resume or args.until_complete)
            or args.resume and (args.plan_only or args.surface or args.max_rounds is not None)):
        parser.error('resume uses the original objective and surface; additional rounds require --resume')
    if args.decision and (not args.resume or args.additional_rounds or args.until_complete):
        parser.error('a proposal decision requires --resume without budget flags')
    if args.jump_parent is not None and args.decision != 'approve':
        parser.error('--jump-parent requires --resume and --decision approve')
    registry = Registry(args.registry)
    config_reason = None
    try:
        service = configured_service(args.brain_config)
    except (OSError, ValueError, KeyError) as exc:
        service = None
        config_reason = '读取大脑配置失败。' + failure_reason(exc)
    config = getattr(service, 'config', None)
    if args.resume:
        journal = MissionJournal(registry, args.resume)
    else:
        error = reason = None
        if args.objective:
            objective = Objective.model_validate_json(args.objective.read_bytes())
            instruction = objective.instruction
            objective = check_interpretation(objective, instruction)
            source_name = 'explicit_objective'
        else:
            instruction = args.instruction
            if instruction.strip().lower() in ('急停', '紧急停止', 'emergency stop', 'emergency_stop'):
                objective = Objective(instruction=instruction, kind='emergency_stop')
                source_name = 'operator_emergency'
            else:
                source_name = type(service).__name__ if service else 'unconfigured'
                try:
                    objective = interpret_instruction(service, instruction)
                except Exception as exc:
                    objective, error = None, type(exc).__name__
                    reason = config_reason or failure_reason(exc)
        if objective and args.surface and objective.surface and args.surface != objective.surface:
            parser.error('explicit surface conflicts with the original instruction')
        spec = dict(instruction=instruction, objective=objective.model_dump() if objective else None,
                    source=source_name, brain_model=(getattr(config,'model',None)
                    if source_name in ('CodexBrainService','BrainService') else None), brain_error=error,
                    planner=args.planner, planner_model=getattr(config,'model',None) if args.planner=='codex' else None,
                    surface=args.surface or (objective.surface if objective else None) or 'standard', surface_override=args.surface,
                    max_rounds=None if args.until_complete else (args.max_rounds if args.max_rounds is not None else 3),
                    explicit_round_limit=args.max_rounds is not None,
                    require_approval=args.require_approval, workers=args.workers, seed=73109, output_root=str(args.output_root.resolve()))
        if reason:
            spec['brain_reason'] = reason
        print(json.dumps({k:spec[k] for k in ('objective','source','brain_error','brain_reason','surface') if k in spec},
                         ensure_ascii=False), flush=True)
        if args.plan_only:
            return 0 if objective else 2
        journal = MissionJournal.create(registry, spec)
    print(json.dumps(dict(mission=journal.id, directory=str(journal.directory), pid=os.getpid())), flush=True)
    with signal_requests() as requests:
        if mission_started is not None:
            mission_started(journal)
        state = run_mission(journal, config=config, viewer=viewer_factory or args.viewer, requests=requests,
                            additional_rounds=args.additional_rounds or 0, resume=bool(args.resume), decision=args.decision,
                            continue_training=bool(args.resume and args.until_complete), jump_parent=args.jump_parent,
                            interpret_again=(lambda text: interpret_instruction(service, text)) if service else None)
    print(json.dumps(dict(mission=journal.id, status=state['status'], attempts=len(state['attempts']),
                          rounds=len(state['rounds']), report=str(journal.directory/'state.json')),
                     ensure_ascii=False), flush=True)
    return 0 if state['status'] == 'completed' else 2


if __name__ == '__main__':
    sys.exit(main())
