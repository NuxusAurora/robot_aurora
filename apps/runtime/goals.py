"""Compile validated goals to the existing fixed action interface."""
import math
from decimal import Decimal
from core.interfaces.brain import Goal
from core.interfaces.spinal_command import command_adapter
from core.locomotion.protocol import MotionCommand

def command_for_goal(goal: Goal, sequence_id: int):
    goal = Goal.model_validate(goal)
    if goal.skill == 'step_in_place':
        # The normal handoff must precede expiry, including for a 30 s upper bound.
        requested = int(Decimal(str(goal.max_duration)) * 500)
        return MotionCommand(action='step_in_place', sequence_id=sequence_id,
                             timeout_steps=min(requested + 1, 15000), speed=0.)
    parameters = {'timeout_steps': max(1, math.floor(goal.max_duration / .002))} if goal.skill == 'stand' else {}
    return command_adapter.validate_python({'action': goal.skill, 'parameters': parameters,
                                             'sequence_id': sequence_id})
