"""Run a local evidence -> proposal -> real PPO -> independent evaluation cycle."""
import argparse
import json
import sys
from pathlib import Path
from uuid import uuid4
ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))
from apps.evolution_service.service import execute
from core.interfaces.brain import DefectReport
from core.memory.registry import Registry
from core.evaluator.service import evaluate_candidate
from evolution.diagnosis.evidence import report_from_trials
from evolution.diagnosis.planner import propose

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--defect', type=Path, help='validated Brain DefectReport JSON')
    source.add_argument('--failed-trials', type=Path, help='local fallback: extract a recorded failure, no LLM claim')
    parser.add_argument('--registry', type=Path, default=ROOT/'data/memory')
    parser.add_argument('--reports', type=Path, default=ROOT/'artifacts/reports/nb07')
    parser.add_argument('--candidate-root', type=Path, default=ROOT/'evolution/candidates')
    parser.add_argument('--parent', type=Path, help='explicit PPO parent; defaults to active registered model')
    parser.add_argument('--timesteps', type=int, default=32760)
    parser.add_argument('--seed', type=int, default=20261204)
    parser.add_argument('--envs', type=int, default=6)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--activate', action='store_true')
    parser.add_argument('--planner', choices=('local', 'codex'), default='codex')
    args = parser.parse_args()
    registry = Registry(args.registry)
    cycle_id = uuid4().hex
    report = (DefectReport.model_validate_json(args.defect.read_bytes()) if args.defect
              else report_from_trials(args.failed_trials))
    if args.planner == 'codex':
        from apps.brain_service.factory import configured_service
        from apps.brain_service.codex_backend import CodexBrainService
        from apps.evolution_service.planner import plan_with_codex
        service = configured_service()
        if not isinstance(service, CodexBrainService):
            raise ValueError('Codex Evolver requires an explicit Codex configuration')
        plan = plan_with_codex(service.config, report, timesteps=args.timesteps, seed=args.seed, envs=args.envs)
    else:
        plan = propose(report, timesteps=args.timesteps, seed=args.seed, envs=args.envs)
    registry.record('cycle_started', {'cycle_id': cycle_id, 'plan': plan.model_dump(mode='json'),
                                    'diagnosis': 'brain_report' if args.defect else 'local_evidence_extraction',
                                    'planner': args.planner,
                                    'requested_model': service.config.model if args.planner == 'codex' else None})
    try:
        parent = args.parent
        if parent is None and registry.active_id():
            parent = registry.model(registry.active_id())/'ppo.zip'
        candidate = execute(plan, args.candidate_root, parent)
        model_id = registry.register(candidate)
        evaluation_id = evaluate_candidate(registry, model_id, args.reports, args.workers)
        with registry.connection() as db:
            row = db.execute('SELECT passed,report_path FROM evaluations WHERE id=?', (evaluation_id,)).fetchone()
        if row['passed'] and args.activate:
            registry.activate(evaluation_id)
        result = {'cycle_id': cycle_id, 'candidate': str(candidate), 'model_id': model_id,
                  'evaluation_id': evaluation_id, 'passed': bool(row['passed']),
                  'decision': row['report_path'], 'active_id': registry.active_id()}
        registry.record('cycle_completed', result)
        print(json.dumps(result), flush=True)
    except BaseException as error:
        registry.record('cycle_failed', {'cycle_id': cycle_id, 'error_type': type(error).__name__})
        raise
    if not result['passed']:
        raise SystemExit(2)

if __name__ == '__main__':
    main()
