"""Independent fixed acceptance suite. Training proposals cannot set its thresholds."""
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
from core.memory.registry import Registry, sha256
from evolution.training.standing_trials import evaluate, summarize
from evolution.training.standing_env import DIRECTIONS

POLICY_VERSION = 'standing-v1-100static-25push-two-splits'
# Split ownership is Evaluator-side. These are held out from training, not secret from the OS owner.
SPLITS = {'fixed': 180000, 'heldout': 280000}
SCENARIOS = ('static', *DIRECTIONS, 'random')

def audit_trials(directory: Path, actor: Path, seed_base: int):
    summary = json.loads((directory/'summary.json').read_bytes())
    raw = (directory/'trials.jsonl').read_bytes()
    if summary['actor_sha256'] != sha256(actor) or summary['trials_sha256'] != __import__('hashlib').sha256(raw).hexdigest():
        raise ValueError('evaluation checksum mismatch')
    rows = [json.loads(line) for line in raw.splitlines()]
    expected = {(scenario, seed_base + (0 if scenario == 'static' else 10000) + i)
                for scenario in SCENARIOS for i in range(100 if scenario == 'static' else 5)}
    if len(rows) != 125 or {(r['scenario'], r['seed']) for r in rows} != expected:
        raise ValueError('incomplete or duplicated evaluation suite')
    for row in rows:
        horizon = 1500 if row['scenario'] == 'static' else 200
        if row['horizon_decisions'] != horizon:
            raise ValueError('incorrect trial horizon')
        for arm in ('actor', 'zero'):
            m = row[arm]
            if not all(math.isfinite(v) for v in m.values() if isinstance(v, float)):
                raise ValueError('nonfinite evaluation metrics')
            if not 0 <= m['max_abs_offset_rad'] <= (.04 if arm == 'actor' else 0):
                raise ValueError('offset exceeds fixed limit')
            if not 0 <= m['verified_ticks'] <= m['physics_steps'] <= horizon*10:
                raise ValueError('invalid tick count')
            if m['failure'] is None:
                if (m['verified_ticks'] != horizon*10 or m['decisions'] != horizon or
                    m['min_height_m'] < .70 or m['peak_tilt_rad'] > math.radians(15)):
                    raise ValueError('invalid success record')
            elif m['failure'] != 'fall' and not m['failure'].startswith('guardian:'):
                raise ValueError('unknown failure')
    groups = summarize(rows)
    if groups != summary['groups']:
        raise ValueError('summary differs from raw trials')
    return groups

def decide(candidate: dict, baseline: dict | None) -> tuple[bool, list[str]]:
    reasons = []
    for split in SPLITS:
        groups = candidate[split]
        for scenario in SCENARIOS:
            score = groups[scenario]['actor']
            count = 100 if scenario == 'static' else 5
            if score['trials'] != count:
                reasons.append(f'{split}/{scenario}: incomplete suite')
            if score['guardian_stops'] or score['falls']:
                reasons.append(f'{split}/{scenario}: safety failure')
            if score['completed'] < (.95*count if scenario == 'static' else count):
                reasons.append(f'{split}/{scenario}: completion failure')
            if scenario != 'static' and score['recovered'] < count:
                reasons.append(f'{split}/{scenario}: recovery failure')
            reference = baseline[split][scenario]['actor'] if baseline else groups[scenario]['zero']
            for metric in ('completed', 'recovered'):
                if score[metric] < reference[metric]:
                    reasons.append(f'{split}/{scenario}: {metric} regression')
            if baseline and score['mean_rms_tilt_rad'] > reference['mean_rms_tilt_rad'] * 1.10 + .001:
                reasons.append(f'{split}/{scenario}: tilt regression')
            if baseline and scenario != 'static' and reference['median_recovery_s'] is not None:
                if score['median_recovery_s'] is None or score['median_recovery_s'] > reference['median_recovery_s'] + .10:
                    reasons.append(f'{split}/{scenario}: recovery time regression')
    return not reasons, reasons

def verify_evidence(report):
    for path, digest in report['evidence_sha256'].items():
        if sha256(Path(path)) != digest:
            raise ValueError('evaluation evidence was modified')

def accepted_baseline_evidence(registry: Registry, model_id: str):
    """Reuse exact-seed evidence for unchanged accepted weights, after reauditing raw trials."""
    with registry.connection() as db:
        rows = db.execute('SELECT * FROM evaluations WHERE model_id=? AND passed=1 ORDER BY created DESC',
                          (model_id,)).fetchall()
    actor = registry.model(model_id)/'actor.pt'
    for row in rows:
        path = Path(row['report_path'])
        if sha256(path) != row['report_sha']:
            raise ValueError('baseline evaluation report was modified')
        report = json.loads(path.read_bytes())
        if report['policy_version'] != POLICY_VERSION:
            continue
        verify_evidence(report)
        groups = {}
        evidence = {}
        for split, seed in SPLITS.items():
            summaries = list((path.parent/'candidate'/split).glob('*/summary.json'))
            if len(summaries) != 1:
                break
            directory = summaries[0].parent
            groups[split] = audit_trials(directory, actor, seed)
            for name in ('summary.json', 'trials.jsonl'):
                artifact = directory/name
                evidence[str(artifact)] = sha256(artifact)
        if set(groups) == set(SPLITS) and groups == report['groups']['candidate']:
            return groups, evidence, row['id']
    return None

def evaluate_candidate(registry: Registry, model_id: str, report_root: Path, workers: int = 6) -> str:
    candidate = registry.model(model_id)
    baseline_id = registry.active_id()
    baseline = registry.model(baseline_id) if baseline_id else None
    evaluation_id = uuid4().hex
    run = report_root.resolve() / evaluation_id
    run.mkdir(parents=True, exist_ok=False)
    groups = {'candidate': {}, 'baseline': {}}
    evidence = {}
    reused_baseline = accepted_baseline_evidence(registry, baseline_id) if baseline_id else None
    if reused_baseline:
        groups['baseline'], prior_evidence, prior_id = reused_baseline
        evidence.update(prior_evidence)
    for arm, directory in (('candidate', candidate), ('baseline', baseline)):
        if directory is None or (arm == 'baseline' and reused_baseline):
            continue
        for split, seed in SPLITS.items():
            trials = evaluate(directory/'actor.pt', run/arm/split, 100, 5, workers, seed)
            groups[arm][split] = audit_trials(trials, directory/'actor.pt', seed)
            for name in ('summary.json', 'trials.jsonl'):
                path = trials/name
                evidence[str(path)] = sha256(path)
    registry.model(model_id)
    if baseline_id:
        registry.model(baseline_id)
    passed, reasons = decide(groups['candidate'], groups['baseline'] if baseline else None)
    report = {'policy_version': POLICY_VERSION, 'model_id': model_id, 'baseline_id': baseline_id,
              'passed': passed, 'reasons': reasons, 'groups': groups, 'evidence_sha256': evidence,
              'reused_baseline_evaluation_id': reused_baseline[2] if reused_baseline else None,
              'scope': 'G1 flat-ground standing and 55N pushes only; no locomotion/terrain qualification'}
    path = run/'decision.json'
    path.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    with registry.connection() as db:
        db.execute('INSERT INTO evaluations VALUES(?,?,?,?,?,?,?)',
                   (evaluation_id, model_id, baseline_id, int(passed), str(path), sha256(path),
                    datetime.now(timezone.utc).isoformat()))
        registry.event(db, 'evaluated', {'model_id': model_id, 'evaluation_id': evaluation_id,
                                       'passed': passed, 'reasons': reasons})
    return evaluation_id
