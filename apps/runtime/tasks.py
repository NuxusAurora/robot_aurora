"""Execute an already validated goal using an accepted snapshot and fixed runtime."""
import json
from collections.abc import Callable
from pathlib import Path
from apps.runtime.goals import command_for_goal
from core.interfaces.brain import Goal
from core.memory.registry import Registry
from scripts.run_simulation import RunSettings, ScheduledCommand, run_episode


def execute_goal(goal: Goal, registry: Registry, output_root: Path, viewer: bool | Callable = False, *,
                 surface='standard', requests=None, mission_id=None) -> Path:
    goal = Goal.model_validate(goal)
    command = command_for_goal(goal, 1)
    event = {'goal': goal.model_dump(mode='json')}
    if mission_id is not None:
        event['mission_id'] = mission_id
    try:
        if goal.skill == 'step_in_place':
            from apps.runtime.stepping import SURFACES, StopRequests, run_stepping
            from core.memory.motion_registry import MotionRegistry
            if surface not in SURFACES:
                raise ValueError('unqualified stepping surface')
            with MotionRegistry(registry).task_pair() as (pair, release, actors):
                event.update(motion_pair_id=pair.id, motion_release=release)
                directory = run_stepping(goal, command, pair, release, actors, output_root, viewer,
                                         surface, requests if requests is not None else StopRequests())
        else:
            if surface != 'standard' and goal.skill == 'stand':
                raise ValueError('standing goal requires its accepted standard surface')
            model_id = registry.active_id()
            event['model_id'] = model_id
            actor = None
            if goal.skill == 'stand':
                if model_id is None:
                    raise ValueError('no independently accepted active model')
                actor = registry.model(model_id) / 'actor.pt'
            steps = command.parameters.timeout_steps if goal.skill == 'stand' else max(1, int(goal.max_duration/.002))
            settings = RunSettings(steps=steps, actor=actor, viewer=bool(viewer),
                                   commands=(ScheduledCommand(step=0, command=command),))
            directory = run_episode(settings, output_root, requests=requests,
                                    viewer_factory=viewer if callable(viewer) else None)
    except BaseException as error:
        if directory := getattr(error, 'episode_directory', None):
            event['episode'] = str(directory)
        registry.record('task_failed', {**event, 'error_type': type(error).__name__})
        raise
    status = json.loads((directory / 'run.json').read_bytes())['status']
    kind = 'task_interrupted' if goal.skill == 'step_in_place' and status == 'emergency_stopped' else 'task_completed'
    if mission_id is not None:
        kind = 'mission_episode_finished'
    registry.record(kind, {**event, 'episode': str(directory), 'status': status})
    return directory


def execute_cli_goal(goal, registry, output_root, viewer=False, *, surface='standard'):
    if goal.skill == 'step_in_place':
        from apps.runtime.stepping import signal_requests
        with signal_requests() as requests:
            return execute_goal(goal, registry, output_root, viewer, surface=surface, requests=requests)
    return execute_goal(goal, registry, output_root, viewer, surface=surface)
