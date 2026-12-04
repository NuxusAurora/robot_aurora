"""Seed/curriculum mutation of training proposals; never mutate safety or evaluation."""
from evolution.diagnosis.planner import TrainingPlan

def offspring(parent: TrainingPlan, generation: int) -> tuple[TrainingPlan, ...]:
    parent = TrainingPlan.model_validate(parent)
    if type(generation) is not int or not 1 <= generation <= 1000:
        raise ValueError('generation must be in [1, 1000]')
    return tuple(TrainingPlan.model_validate({**parent.model_dump(), 'curriculum': curriculum,
                 'seed': (parent.seed + generation * 101 + i) % 2**32})
                 for i, curriculum in enumerate(('standard', 'landing', 'contact')))
