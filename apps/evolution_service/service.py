"""Execute one bounded plan into a fresh candidate; evaluation is a separate service."""
import json
from pathlib import Path
from evolution.diagnosis.planner import TrainingPlan
from evolution.training.ppo import train

def execute(plan: TrainingPlan, candidate_root: Path, parent_checkpoint: Path | None = None) -> Path:
    plan = TrainingPlan.model_validate(plan)
    candidate = train(candidate_root, plan.timesteps, plan.seed, plan.curriculum, plan.envs, parent_checkpoint)
    with (candidate / 'proposal.json').open('x') as stream:
        json.dump(plan.model_dump(mode='json'), stream, indent=2, allow_nan=False)
    return candidate
