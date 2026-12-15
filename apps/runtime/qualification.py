"""Hand candidates to the existing skill-specific registries and independent Evaluators."""
import json
from pathlib import Path

from core.memory.footstep_registry import FootstepRegistry, TurnWalkRegistry
from core.memory.motion_registry import MotionRegistry
from core.memory.registry import sha256


def register_candidate(registry, kind, candidate):
    if kind == 'turn_then_walk':
        return TurnWalkRegistry(registry).register(candidate)
    if kind == 'walk':
        return FootstepRegistry(registry).register(candidate)
    if kind == 'step_in_place':
        return MotionRegistry(registry).register(candidate/'gait.pt', candidate/'brake/actor.pt').id
    # A registration may have committed immediately before a process interruption.
    for event in reversed(registry.history()):
        if event['kind'] == 'registered':
            data = json.loads(event['payload'])
            if data['source'] == str(candidate.resolve()):
                registry.model(data['model_id'])
                return data['model_id']
    return registry.register(candidate)


def qualify(registry, kind, model, surface, directory, workers, *, objective=None):
    """Recover a decision only from this round's evaluation directory and SQLite ledger."""
    table, key, path_key, digest = {
        'walk': ('foot_evaluations', 'model', 'report', 'digest'),
        'turn_then_walk': ('foot_evaluations', 'model', 'report', 'digest'),
        'stand': ('evaluations', 'model_id', 'report_path', 'report_sha'),
        'step_in_place': ('motion_evaluations', 'pair_id', 'report_path', 'report_sha')
    }[kind]
    turn_store = TurnWalkRegistry(registry) if kind == 'turn_then_walk' else None
    ledger = turn_store.registry if turn_store else registry
    with ledger.connection() as db:
        recorded = db.execute(f'SELECT * FROM {table} WHERE {key}=? ORDER BY rowid DESC', (model,)).fetchall()
    for row in recorded:
        path = Path(row[path_key])
        if path.is_relative_to(directory.resolve()):
            if sha256(path) != row[digest]:
                raise ValueError('recorded evaluation was modified')
            return dict(id=row['id'], passed=bool(row['passed']), report=str(path), sha256=row[digest])
    if turn_store is not None:
        from core.evaluator.turn_release import evaluate
        evaluate(turn_store, model, surface, directory, workers, objective=objective)
    elif kind == 'walk':
        from core.evaluator.footstep_release import evaluate
        evaluate(FootstepRegistry(registry), model, surface, directory, workers)
    elif kind == 'stand':
        from core.evaluator.service import evaluate_candidate
        evaluate_candidate(registry, model, directory, workers)
    else:
        from core.evaluator.locomotion import evaluate_pair
        evaluate_pair(MotionRegistry(registry), model, directory, workers)
    # Read the authoritative registered decision, also used after a restart.
    with ledger.connection() as db:
        row = next(r for r in db.execute(f'SELECT * FROM {table} WHERE {key}=? ORDER BY rowid DESC', (model,))
                   if Path(r[path_key]).is_relative_to(directory.resolve()))
    return dict(id=row['id'], passed=bool(row['passed']), report=row[path_key], sha256=row[digest])


def activate(registry, kind, model, evaluation):
    if kind == 'turn_then_walk':
        return TurnWalkRegistry(registry).activate(evaluation)
    if kind == 'walk':
        return FootstepRegistry(registry).activate(evaluation)
    if kind == 'step_in_place':
        return MotionRegistry(registry).activate(evaluation)
    if registry.active_id() == model:
        registry.model(model)
        return model
    return registry.activate(evaluation)
