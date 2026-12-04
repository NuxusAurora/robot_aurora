"""Replay the eight original failing scenarios with the accepted new actor."""
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from evolution.training.standing_trials import paired_trial
from core.memory.registry import Registry,sha256

def main():
    registry=Registry(ROOT/'data/memory')
    actor=registry.model('9512440835f446d2ac262c575379e587')/'actor.pt'
    original=ROOT/'artifacts/reports/nb03/trials-20261204T151711Z-2adfe875/trials.jsonl'
    rows=[json.loads(line) for line in original.read_text().splitlines()]
    failures=[r for r in rows if r['actor']['failure'] is not None]
    assert len(failures)==8
    tasks=[(actor,r['scenario'],r['horizon_decisions'],r['seed']) for r in failures]
    with ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context('spawn')) as pool:
        result=list(pool.map(paired_trial,tasks))
    output=Path(__file__).with_name('historical-replay.json')
    output.write_text(json.dumps({'actor_sha256':sha256(actor),'original_trials_sha256':sha256(original),
                                 'trials':result,'passed':all(r['actor']['failure'] is None for r in result)},indent=2)+'\n')
    print('Historical failures recovered:',sum(r['actor']['failure'] is None for r in result),'/',len(result))
    assert all(r['actor']['failure'] is None for r in result)
if __name__=='__main__':
    main()
