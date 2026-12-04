"""Compile validated goals to the existing fixed action interface."""
import math
from core.interfaces.brain import Goal
from core.interfaces.spinal_command import command_adapter

def command_for_goal(goal: Goal, sequence_id: int):
    goal = Goal.model_validate(goal)
    parameters = {'timeout_steps': max(1, math.floor(goal.max_duration / .002))} if goal.skill == 'stand' else {}
    return command_adapter.validate_python({'action': goal.skill, 'parameters': parameters,
                                             'sequence_id': sequence_id})
