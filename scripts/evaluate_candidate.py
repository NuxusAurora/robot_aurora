"""Register and independently qualify a model; optional atomic activation after passing."""
import argparse
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))
from core.memory.registry import Registry
from core.evaluator.service import evaluate_candidate

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', type=Path, nargs='?')
    parser.add_argument('--model-id', help='reevaluate an existing immutable registry snapshot')
    parser.add_argument('--registry', type=Path, default=ROOT/'data/memory')
    parser.add_argument('--reports', type=Path, default=ROOT/'artifacts/reports/nb06')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--activate', action='store_true')
    args = parser.parse_args()
    registry = Registry(args.registry)
    if (args.candidate is None) == (args.model_id is None):
        parser.error('specify either a candidate directory or --model-id')
    model_id = args.model_id or registry.register(args.candidate)
    evaluation_id = evaluate_candidate(registry, model_id, args.reports, args.workers)
    event = json.loads(registry.history()[-1]['payload'])
    if args.activate and event['passed']:
        registry.activate(evaluation_id)
    print(json.dumps({'model_id': model_id, 'evaluation_id': evaluation_id, 'passed': event['passed'],
                      'active_id': registry.active_id()}))
    if not event['passed']:
        raise SystemExit(2)

if __name__ == '__main__':
    main()
