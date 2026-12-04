"""Make and independently evaluate a small genetic update to the active neural policy."""
import argparse
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if __package__ in (None,''):
    sys.path.insert(0,str(ROOT))
from core.memory.registry import Registry
from core.evaluator.service import evaluate_candidate
from evolution.experiments.recombine import recombine

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('challenger',type=Path)
    parser.add_argument('--registry',type=Path,default=ROOT/'data/memory')
    parser.add_argument('--candidate-root',type=Path,default=ROOT/'evolution/candidates')
    parser.add_argument('--reports',type=Path,default=ROOT/'artifacts/reports/nb07')
    parser.add_argument('--fraction',type=float,default=.2)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--activate',action='store_true')
    args=parser.parse_args()
    registry=Registry(args.registry)
    parent_id=registry.active_id()
    if parent_id is None:
        parser.error('an independently accepted parent is required')
    candidate=recombine(registry.model(parent_id),args.challenger,args.candidate_root,args.fraction)
    model_id=registry.register(candidate)
    registry.record('recombined',{'parent_id':parent_id,'model_id':model_id,'fraction':args.fraction,
                                  'challenger':str(args.challenger.resolve()),'candidate':str(candidate)})
    print(f'Recombined candidate: {candidate}',flush=True)
    evaluation_id=evaluate_candidate(registry,model_id,args.reports,args.workers)
    with registry.connection() as db:
        row=db.execute('SELECT passed,report_path FROM evaluations WHERE id=?',(evaluation_id,)).fetchone()
    if row['passed'] and args.activate:
        registry.activate(evaluation_id)
    print(json.dumps({'model_id':model_id,'evaluation_id':evaluation_id,'passed':bool(row['passed']),
                      'decision':row['report_path'],'active_id':registry.active_id()}),flush=True)
    if not row['passed']:
        raise SystemExit(2)

if __name__=='__main__':
    main()
