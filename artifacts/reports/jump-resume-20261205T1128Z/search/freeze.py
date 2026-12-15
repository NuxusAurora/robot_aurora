"""Fit the feedback network to guarded training observations, freeze it, then qualify."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from core.evaluator.jump import qualify
from core.locomotion.protocol import MotionCorrection, SCALE
from core.memory.missions import write_json
from core.memory.registry import sha256
from simulation.jump import JumpActor, PhaseJumpActor, trial


class TrainingTrace:
    def __init__(self, learned_offsets):
        self.offsets=learned_offsets
        self.observations=[]
        self.labels=[]

    def predict(self, phase, state):
        self.observations.append(PhaseJumpActor.features(phase,state))
        offsets=self.offsets[round(phase*100)]/SCALE[[0,3,4]]
        self.labels.append(offsets)
        h,k,a=offsets
        return MotionCorrection.from_array(np.array([h,0,0,k,a,0]*2))


def freeze(source, directory, seed):
    source=Path(source).resolve();directory=Path(directory).resolve()
    directory.mkdir(exist_ok=False,parents=True)
    trace=TrainingTrace(np.asarray(json.loads(source.read_text())['angles']))
    physical=trial(trace,seed)
    if len(trace.observations)!=100:
        raise ValueError('training trajectory ended before the end of the motion')
    x=np.array(trace.observations);y=np.array(trace.labels)
    # Keep a modest feedback gain with a scaled minimum-norm interpolation.
    x[:,-4:]*=.1
    weights=np.linalg.lstsq(x,y,rcond=None)[0].T
    weights[:,-4:]*=.1
    file=directory/'actor.npy'
    with file.open('xb') as out:np.save(out,weights,allow_pickle=False)
    actor=JumpActor.load(file,sha256(file))
    replay=trial(actor,seed)
    write_json(directory/'training.json',dict(schema=PhaseJumpActor.SCHEMA,training_seed=seed,
               source=str(source),source_sha256=sha256(source),sha256=sha256(file),
               method='Guarded phase-weight search and least-squares RBF/feedback fit',
               supervised_rollout=physical, frozen_rollout=replay,
               maximum_fitting_error=float(np.max(abs((x@np.linalg.lstsq(x,y,rcond=None)[0])-y)))))
    decision=qualify(file,sha256(file),directory/'evaluations')
    print(json.dumps(dict(training=replay,qualification=decision),ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source');p.add_argument('directory');p.add_argument('--seed',type=int,default=71311)
    freeze(**vars(p.parse_args()))
