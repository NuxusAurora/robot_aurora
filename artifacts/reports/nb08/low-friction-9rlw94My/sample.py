"""Diagnostic sampling only. Official acceptance uses scripts/evaluate_motion.py."""
import argparse,json,sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
sys.path.insert(0,str(ROOT))
from scripts.evaluate_motion import trial
from simulation.terrains.catalog import TerrainSpec

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('actor',type=Path);p.add_argument('first',type=int);p.add_argument('count',type=int)
    p.add_argument('output',type=Path);p.add_argument('--workers',type=int,default=8);p.add_argument('--friction',type=float,default=.4)
    args=p.parse_args()
    seeds=range(args.first,args.first+args.count)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(partial(trial,terrain=TerrainSpec(friction=args.friction)),[(args.actor,s,'feedback-v3') for s in seeds]))
    with args.output.open('x') as f:json.dump(rows,f,indent=2)
    print(args.output,sum(r['passed'] for r in rows),'/',len(rows),flush=True)
