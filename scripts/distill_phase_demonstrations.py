"""Offline supervised neural distillation; no teacher is called during deployment."""
import argparse,hashlib,json,sys
from pathlib import Path
from datetime import datetime,timezone
from uuid import uuid4
ROOT=Path(__file__).resolve().parents[1]
if __package__ in (None,''):sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from core.locomotion.phase_policy import PhaseActor,SCHEMA,harmonics


def load_demonstration(path):
    with np.load(path) as archive:
        x,y=archive['observations'].copy(),archive['actions'].copy()
    if x.ndim!=2 or x.shape[1]!=125 or y.shape!=(len(x),12) or not len(x):
        raise ValueError('invalid demonstration dimensions')
    if not np.isfinite(x).all() or not np.isfinite(y).all() or (abs(y)>1).any():
        raise ValueError('invalid demonstration values')
    return x,y


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset',type=Path);p.add_argument('parent',type=Path)
    p.add_argument('--epochs',type=int,default=20000);p.add_argument('--seed',type=int,default=600)
    args=p.parse_args()
    files=sorted(args.dataset.glob('seed-*.npz'))
    if len(files)<4 or args.epochs<1:p.error('need at least four trajectories and a positive epoch budget')
    torch.set_num_threads(1);torch.manual_seed(args.seed)
    rows=[load_demonstration(path) for path in files]
    rows=[(np.concatenate((x,np.asarray([harmonics(i*.02) for i in range(len(x))],dtype=np.float32)),axis=1),y) for x,y in rows]
    x=torch.tensor(np.concatenate([r[0] for r in rows[:-2]]),dtype=torch.float32)
    y=torch.tensor(np.concatenate([r[1] for r in rows[:-2]]),dtype=torch.float32)
    vx=torch.tensor(np.concatenate([r[0] for r in rows[-2:]]),dtype=torch.float32)
    vy=torch.tensor(np.concatenate([r[1] for r in rows[-2:]]),dtype=torch.float32)
    enabled=[1,2,4,5,7,8,*range(88,96),108,109,111,114,*range(125,135)]
    disabled=[i for i in range(135) if i not in enabled]
    x[:,disabled]=0.;vx[:,disabled]=0.
    actor=PhaseActor.from_feedback(args.parent)
    with torch.no_grad():actor.net[0].weight[:,disabled]=0.
    optimizer=torch.optim.Adam(actor.parameters(),lr=.0001)
    weights=torch.tensor([1.,1.,.1,4.,2.,1.]*2)
    directory=ROOT/'evolution/candidates'/('phase-distilled-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ-')+uuid4().hex[:8])
    directory.mkdir();print(directory,flush=True)
    manifest={'schema':SCHEMA,'qualified':False,'algorithm':'supervised neural distillation of labeled offline teacher trajectories',
              'arguments':{'epochs':args.epochs,'seed':args.seed},'parent_sha256':hashlib.sha256(args.parent.read_bytes()).hexdigest(),
              'dataset_sha256':{str(f.resolve()):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
              'heldout_trajectories':[f.name for f in files[-2:]],'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (directory/'started.json').write_text(json.dumps(manifest,indent=2)+'\n')
    best=float('inf')
    for epoch in range(args.epochs):
        if epoch==args.epochs*3//4:
            for group in optimizer.param_groups:group['lr']=.00001
        idx=torch.randint(len(x),(256,))
        loss=((actor.net(x[idx])-y[idx]).square()*weights).mean()
        optimizer.zero_grad();loss.backward();optimizer.step()
        if (epoch+1)%1000==0:
            with torch.no_grad():validation=float(((actor.net(vx)-vy).square()*weights).mean())
            if validation<best:
                best=validation
                snapshot={k:v.detach().clone() for k,v in actor.state_dict().items()}
    if args.epochs<1000:
        snapshot={k:v.detach().clone() for k,v in actor.state_dict().items()}
        with torch.no_grad():best=float(((actor.net(vx)-vy).square()*weights).mean())
    actor.load_state_dict(snapshot);actor.save(directory/'actor.pt')
    manifest.update(heldout_weighted_mse=best,training_frames=len(x),heldout_frames=len(vx),
                    actor_sha256=hashlib.sha256((directory/'actor.pt').read_bytes()).hexdigest())
    (directory/'training.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Held-out imitation loss',best,flush=True)

if __name__=='__main__':main()
