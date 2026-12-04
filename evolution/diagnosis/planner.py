"""Bounded experiment proposals; no access to acceptance criteria or actuators."""
from typing import Annotated, Literal
from pydantic import Field
from core.interfaces.spinal_command import CommandRecord
from core.interfaces.brain import DefectReport

class TrainingPlan(CommandRecord):
    schema_version: Literal['standing-ppo-v1'] = 'standing-ppo-v1'
    curriculum: Literal['standard', 'landing', 'contact'] = 'contact'
    timesteps: Annotated[int, Field(ge=16, le=500000)] = 32760
    seed: Annotated[int, Field(ge=0, lt=2**32)] = 20261204
    envs: Annotated[int, Field(ge=1, le=8)] = 6
    report: DefectReport

def propose(report: DefectReport, *, timesteps=32760, seed=20261204, envs=6) -> TrainingPlan:
    report = DefectReport.model_validate(report)
    return TrainingPlan(report=report, timesteps=timesteps, seed=seed, envs=envs)
