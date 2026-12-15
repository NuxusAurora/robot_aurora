"""Untrusted cognition produces bounded goals and evidence, never motor commands."""
from typing import Annotated, Literal
from pydantic import Field, model_validator
from core.interfaces.spinal_command import CommandRecord
from core.interfaces.robot_state import Vector3, RobotState

Text = Annotated[str, Field(min_length=1, max_length=4000)]

class Goal(CommandRecord):
    goal: Text
    skill: Literal['stand', 'stop', 'emergency_stop', 'step_in_place']
    target_velocity: Vector3 = (0., 0., 0.)
    max_duration: Annotated[float, Field(ge=.002, le=30, allow_inf_nan=False)]
    intervention_level: Literal['supervised', 'autonomous'] = 'supervised'

    @model_validator(mode='after')
    def supported_velocity(self):
        if any(self.target_velocity):
            raise ValueError('verified in-place skills require zero target velocity')
        return self

class DefectReport(CommandRecord):
    target: Literal['standing_cerebellum']
    problem: Text
    evidence: Annotated[tuple[Text, ...], Field(min_length=1, max_length=32)]
    priority: Literal['low', 'normal', 'high']
    expected_improvement: Text
    regression_requirements: tuple[Literal['static_standing', 'push_recovery', 'guardian'], ...]

    @model_validator(mode='after')
    def required_regressions(self):
        if set(self.regression_requirements) != {'static_standing', 'push_recovery', 'guardian'}:
            raise ValueError('all existing capabilities and safety must be regression tested')
        return self

class BrainReply(CommandRecord):
    goal: Goal
    defect: DefectReport | None = None
    explanation: Text

class BrainRequest(CommandRecord):
    instruction: Text
    state: RobotState
    experiment_summary: Annotated[str, Field(max_length=20000)] = ''
