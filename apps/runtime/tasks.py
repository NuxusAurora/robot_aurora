"""Execute an already validated goal using an accepted snapshot and fixed runtime."""
from pathlib import Path
from apps.runtime.goals import command_for_goal
from core.interfaces.brain import Goal
from core.memory.registry import Registry
from scripts.run_simulation import RunSettings, ScheduledCommand, run_episode

def execute_goal(goal: Goal, registry: Registry, output_root: Path, viewer: bool = False) -> Path:
    goal = Goal.model_validate(goal)
    command = command_for_goal(goal, 1)
    model_id = registry.active_id()
    actor = None
    if goal.skill == 'stand':
        if model_id is None:
            raise ValueError('no independently accepted active model')
        actor = registry.model(model_id)/'actor.pt'
    steps = command.parameters.timeout_steps if goal.skill == 'stand' else max(1, int(goal.max_duration/.002))
    settings = RunSettings(steps=steps, actor=actor, viewer=viewer,
                           commands=(ScheduledCommand(step=0, command=command),))
    try:
        directory = run_episode(settings, output_root)
    except BaseException as error:
        registry.record('task_failed', {'goal': goal.model_dump(mode='json'), 'model_id': model_id,
                                       'error_type': type(error).__name__})
        raise
    registry.record('task_completed', {'goal': goal.model_dump(mode='json'), 'model_id': model_id,
                                      'episode': str(directory)})
    return directory
