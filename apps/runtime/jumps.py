"""Resolve a qualified single jump from the local mission ledger and run its frozen actor."""
import hashlib
import json
from pathlib import Path

from apps.runtime.experiment_review import JUMP, jump_request
from core.interfaces.mission import requested_jump_height
from core.memory.missions import MissionJournal


def _evidence(path, digest, changed_reason):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(changed_reason)
    return json.loads(raw)


def _qualified_actor(candidate, min_clearance_m=None):
    from core.evaluator.jump import QUALIFICATION_SEEDS, clearance_threshold, verdict
    from simulation.jump import JumpActor
    evaluation = candidate['evaluation']
    report = _evidence(Path(evaluation['report']), evaluation['sha256'], 'mission evaluation evidence changed')
    certified = clearance_threshold(report.get('min_clearance_m'))
    if (evaluation['passed'] is not True or report['passed'] is not True or report.get('reasons')
            or report['model'] != candidate['model']
            or certified < clearance_threshold(min_clearance_m)
            or certified < clearance_threshold(candidate.get('qualified_min_clearance_m'))
            or tuple(row['seed'] for row in report['trials']) != QUALIFICATION_SEEDS
            or any(verdict(row, certified) for row in report['trials'])):
        raise ValueError('jump candidate lacks an independent qualification')
    return JumpActor.load(Path(candidate['candidate'])/'actor.npy', candidate['model'])


def accepted_jump(journal, min_clearance_m=None):
    """Read an original completed experiment, including ones predating cross-mission reuse."""
    from core.evaluator.jump import clearance_threshold
    required = clearance_threshold(min_clearance_m if min_clearance_m is not None else
                                   requested_jump_height(journal.original_request()['instruction']))
    with journal.registry.connection() as db:
        records = db.execute('''SELECT id, state FROM mission_states
            WHERE json_extract(state, '$.status') = 'completed'
              AND json_extract(state, '$.experiment') = ?
              AND json_extract(state, '$.rounds[#-1].reused_from') IS NULL
            ORDER BY rowid DESC''', (JUMP,)).fetchall()
    for record in records:
        source = MissionJournal(journal.registry, record['id'])
        spec = source.original_request()
        state = json.loads(record['state'])
        if recovered := state.get('recovered_objective'):
            spec = spec | {'objective': recovered, 'surface': recovered.get('surface') or spec['surface']}
        if state['review']['decision'] != 'approve' or not jump_request(spec):
            raise ValueError('saved jump is outside its approved scope')
        certified = clearance_threshold(requested_jump_height(spec['instruction']))
        if certified >= required:
            return _source_candidate(source, spec, state, certified)
    return None


def _source_candidate(source, spec, state, certified):
    from core.evaluator.jump import clearance_threshold, verdict
    candidate = state['rounds'][-1]
    evaluation = candidate['evaluation']
    attempt = state['attempts'][-1]
    # All three artifacts belong to this experiment. Later replays cannot become new authorities.
    directory = source.directory / f"round-{candidate['number']}"
    if (Path(candidate['candidate']).resolve().parent != directory
            or Path(evaluation['report']).resolve() != directory/'evaluations/decision.json'
            or Path(attempt['evidence']).resolve() != source.directory/f"attempt-{len(state['attempts'])}.json"):
        raise ValueError('saved jump evidence is outside its source mission')
    replay = _evidence(Path(attempt['evidence']), attempt['sha256'], 'recorded mission attempt was modified')
    if (attempt['outcome'] != 'passed' or replay['outcome'] != 'passed' or replay.get('reasons')
            or replay['model'] != candidate['model'] or replay['measurements']['seed'] != spec['seed']
            or clearance_threshold(replay.get('min_clearance_m')) < certified
            or verdict(replay['measurements'], certified)):
        raise ValueError('saved jump lacks a passing replay of the original instruction')
    release = dict(skill=JUMP, surface='standard', mission=source.id, round=candidate['number'],
                   model=candidate['model'], evaluation_sha256=evaluation['sha256'], attempt_sha256=attempt['sha256'])
    result = dict(candidate=candidate['candidate'], model=candidate['model'], evaluation=evaluation,
                  qualified_min_clearance_m=certified, reused_from=release)
    _qualified_actor(result, certified)
    return result


def reuse_before_training(journal, spec, state):
    """A newly available skill can satisfy an already-approved job at a clean round boundary."""
    if state['review'].get('jump_parent') or not jump_request(spec, state.get('recovered_objective')):
        return False
    candidate = accepted_jump(journal)
    if candidate is None:
        return False
    model = candidate['model']
    if (any((a.get('release') or {}).get('model') == model for a in state['attempts'])
            or any(r.get('model') == model and r.get('evaluation', {}).get('passed') for r in state['rounds'][:-1])):
        return False
    state['rounds'][-1].update(candidate)
    journal.save(state, 'ready')
    return True


def replay_jump(candidate, seed, viewer, requests, min_clearance_m=None):
    from core.evaluator.jump import clearance_threshold, verdict
    from simulation.jump import trial
    threshold = clearance_threshold(min_clearance_m)
    row = trial(_qualified_actor(candidate, threshold), seed, viewer, requests)
    reasons = verdict(row, threshold)
    outcome = 'interrupted' if row['interrupted'] else 'failed' if reasons else 'passed'
    result = dict(outcome=outcome, reasons=reasons, measurements=row, model=candidate['model'], min_clearance_m=threshold)
    if release := candidate.get('reused_from'):
        result['release'] = release
    return result
