"""Record offline feedback-teacher examples on a verified low-friction surface."""
import argparse,json,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
sys.path[:0]=[str(ROOT),str(HERE.parent/'teacher-comparison-RbsWsiXL')]
from compare import ObservedEnv, teacher
from core.locomotion.feedback_policy import FeedbackObservation
from simulation.terrains.catalog import TerrainSpec

class DataEnv(ObservedEnv):
    def __init__(self, friction):
        super().__init__('offline-friction-teacher',TerrainSpec(friction=friction))
        self.observations=[]; self.labels=[]; self.heights=[]; self.contacts=[]
        self.previous=np.zeros(12)
        self.actual_friction=sorted({float(c.friction[0]) for c in self.data.contact if self.robot.floor in c.geom})
        if self.actual_friction != [friction]:
            raise ValueError(f'unexpected contact friction {self.actual_friction}')
    def step(self, *, correction):
        if self.steps % 10 == 0:
            self.observations.append(FeedbackObservation.encode(self,self.previous,self.data.time).values)
            self.labels.append(correction.unit)
            self.previous=np.array(correction.unit)
        super().step(correction=correction)
        if self.steps % 10 == 0:
            self.heights.append([min(self.data.geom_xpos[g,2]-self.model.geom_size[g,0] for g in foot) for foot in self.feet])
            c=self.last_verified_sample.state.foot_contact
            self.contacts.append((c.left,c.right))

def collect(task):
    seed,friction,factor,gain,directory=task
    env=DataEnv(friction)
    with patch.object(teacher,'MotionEnv',return_value=env):
        row=teacher.trial((factor,gain,seed))
    failure=row['failure']
    record=env.metrics(seed,failure if failure in (None,'fall') else 'guardian: '+failure)
    with (directory/f'seed-{seed}.npz').open('xb') as f:
        np.savez_compressed(f,observations=np.array(env.observations,dtype=np.float32), actions=np.array(env.labels,dtype=np.float32),
                            sole_height_m=np.array(env.heights,dtype=np.float32),contact=np.array(env.contacts))
    record.update(contact_friction=env.actual_friction,sway_factor=factor,angular_gain=gain)
    return record

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('first',type=int);p.add_argument('count',type=int)
    p.add_argument('--friction',type=float,default=.4);p.add_argument('--factor',type=float,default=.85);p.add_argument('--gain',type=float,default=.5)
    p.add_argument('--workers',type=int,default=6);args=p.parse_args()
    args.directory.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[(s,args.friction,args.factor,args.gain,args.directory) for s in range(args.first,args.first+args.count)]
        rows=list(pool.map(collect,jobs))
    (args.directory/'collection.json').write_text(json.dumps(rows,indent=2)+'\n')
    print([(r['steps'],r['lift_events'],r['passed'],r['failure']) for r in rows],flush=True)
