"""Optimize small neural policies using guarded MuJoCo rollouts in a fresh directory."""
import numpy as np

from core.evaluator.jump import DEFAULT_CLEARANCE_M, clearance_threshold, verdict
from core.memory.missions import write_json
from core.memory.registry import sha256
from simulation.jump import JumpActor, PhaseJumpActor, trial


def train(directory, seed, parent=None, *, parent_sha256=None, min_clearance_m=None, workers=1):
    threshold = clearance_threshold(min_clearance_m)
    rng = np.random.default_rng(seed)
    if parent is None:
        center = np.zeros((3, 6))
        center[:, :2] = [[-.3, .25], [.45, -.3], [-.2, .15]]
    else:
        parent_sha256 = parent_sha256 or sha256(parent)
        center = JumpActor.load(parent, parent_sha256).weights
        if threshold > DEFAULT_CLEARANCE_M and center.shape == PhaseJumpActor.SHAPE:
            from evolution.training.jump_height import DEVELOPMENT_SEEDS, search
            return search(directory, parent, parent_sha256, seed, threshold, workers=workers,
                          development_seeds=DEVELOPMENT_SEEDS)
    directory.mkdir(parents=True, exist_ok=False)
    trials = []
    scales = (.0005, .0015, .004, .008, .016) if center.shape == PhaseJumpActor.SHAPE else (.18,) * 5
    candidates = [center, *(center + rng.normal(0, scale, center.shape) for scale in scales)]
    for weights in candidates:
        row = trial(JumpActor.from_weights(weights), seed)
        score = (row['clearance_m'] * 100 + row['flight_ticks'] * .05 + row['upward_m_s']
                 - row['drift_m'] - 4 * row['safety_trip'] + .001 * row['quiet_ticks'])
        trials.append(dict(score=score, **row))
    # Keep an incumbent that already meets the goal on this training rollout.
    # The independent qualification and original-goal replay still run afterwards.
    best = next((i for i, row in enumerate(trials) if not verdict(row, threshold)), None)
    if best is None:
        if threshold > DEFAULT_CLEARANCE_M and any(not verdict(row) for row in trials):
            from evolution.training.jump_height import candidate_rank
            best = max(range(len(trials)), key=lambda i: candidate_rank(trials[i], threshold))
        else:
            best = max(range(len(trials)), key=lambda index: trials[index]['score'])
    actor = directory/'actor.npy'
    np.save(actor, candidates[best], allow_pickle=False)
    write_json(directory/'training.json', dict(seed=seed, trials=trials, best=best, sha256=sha256(actor),
                                              parent_sha256=parent_sha256, min_clearance_m=threshold))
    return directory
