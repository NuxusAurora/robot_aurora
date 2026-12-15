"""Fine tune the existing v3 neural actor using low-friction teacher-labelled states."""
import argparse,json,math,sys
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
sys.path.insert(0,str(ROOT))
from core.locomotion.phase_policy import PhaseActor,harmonics
from scripts.train_counterfactual_phase import INPUTS,JOINT_WEIGHTS,digest,normalized_net,offline_labels,raw_actor
from scripts.distill_phase_demonstrations import load_demonstration

def examples(paths,actions,pelvis,rng,*,augment=True,verify=True):
    all_x=[];all_y=[]
    clock=np.asarray([harmonics(i*.02) for i in range(1500)],dtype=np.float32)
    for path in paths:
        raw,recorded=load_demonstration(path)
        raw=raw.astype(np.float32,copy=False)
        if not 1<=len(raw)<=1500:raise ValueError(f'invalid length in {path}')
        frame=np.arange(len(raw))
        base=offline_labels(raw,frame,actions,pelvis)
        if verify and np.max(abs(base-recorded))>2e-5:
            raise ValueError(f'inconsistent teacher in {path}')
        for multiplier in ((0.,.25,.8,1.8) if augment else (0.,)):
            x=raw.copy()
            if multiplier:
                axes=[1,2,4,5,7,8,108,109,111,114]
                sd=np.asarray([.07,.07,.02,.02,.012,.012,.007,.007,.008,.008])
                x[:,axes]+=rng.normal(size=(len(x),len(axes)))*sd*multiplier
                x[:,0]=np.sqrt(np.maximum(0,1-(x[:,1]/20)**2-(x[:,2]/20)**2-x[:,3]**2))
            y=offline_labels(x,frame,actions,pelvis) if multiplier else base
            all_x.append(np.column_stack((x,clock[:len(x)]))[:,INPUTS]);all_y.append(y)
    return torch.from_numpy(np.concatenate(all_x)),torch.from_numpy(np.concatenate(all_y))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference',type=Path);p.add_argument('dataset',type=Path);p.add_argument('parent',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--extra',type=Path,nargs='*',default=[]);p.add_argument('--old-states',action='store_true')
    p.add_argument('--lr',type=float,default=.0005);p.add_argument('--seed',type=int,default=61231)
    p.add_argument('--updates',nargs='+',type=int,default=[4000,12000,24000])
    args=p.parse_args()
    if args.updates!=sorted(set(args.updates)) or args.updates[0]<1 or not 0<args.lr<=.003:p.error('invalid training budget')
    with np.load(args.reference) as data:
        actions,pelvis=data['actions'],data['pelvis']
    paths=sorted(args.dataset.glob('seed-*.npz'))
    if len(paths)<4:p.error('need at least four physics trajectories')
    validation=paths[-2:]; training=paths[:-2]
    for extra in args.extra:training+=sorted(extra.glob('seed-*.npz'))
    if set(training)&set(validation):p.error('duplicate validation trajectory')
    seed=args.seed;torch.manual_seed(seed);torch.set_num_threads(1)
    rng=np.random.default_rng(seed)
    x,y=examples(training,actions,pelvis,rng)
    vx,vy=examples(validation,actions,pelvis,np.random.default_rng(seed+1))
    old=[]
    if args.old_states:
        old=sorted((HERE.parent/'teacher-demonstrations-v1').glob('seed-*.npz'))[:4]
        ox,oy=examples(old,actions,pelvis,rng,verify=False)
        x=torch.cat([x,ox]);y=torch.cat([y,oy])
    mean,scale=x.mean(0),x.std(0).clamp_min(.015)
    net=normalized_net(PhaseActor.load(args.parent),mean,scale)
    x=(x-mean)/scale;vx=(vx-mean)/scale
    optimizer=torch.optim.Adam(net.parameters(),lr=args.lr);weights=torch.tensor(JOINT_WEIGHTS)
    args.output.mkdir(exist_ok=False)
    manifest=dict(method='supervised continuation using real low-friction trajectories and offline perturbed feedback labels',
                  friction=.4,seed=seed,updates=args.updates,learning_rate=args.lr,parent=str(args.parent),parent_sha256=digest(args.parent),
                  reference=str(args.reference),reference_sha256=digest(args.reference),source_sha256=digest(Path(__file__)),
                  helper_sha256=digest(ROOT/'scripts/train_counterfactual_phase.py'),
                  training_rows=len(x),teacher_examples={str(f):digest(f) for f in training},heldout_rows=len(vx),
                  heldout_examples={str(f):digest(f) for f in validation},old_states_relabelled={str(f):digest(f) for f in old})
    (args.output/'training.json').write_text(json.dumps(manifest,indent=2)+'\n')
    for step in range(1,args.updates[-1]+1):
        optimizer.param_groups[0]['lr']=args.lr*(.025+.975*(1+math.cos(math.pi*step/args.updates[-1]))/2)
        idx=torch.randint(len(x),(384,))
        prediction=net(x[idx])
        # Inference clamps outputs at the existing physical action envelope.
        loss=((prediction.clamp(-1,1)-y[idx]).square()*weights).mean()+.01*(prediction-prediction.clamp(-1,1)).square().mean()
        optimizer.zero_grad();loss.backward();optimizer.step()
        if step in args.updates:
            with torch.no_grad():val=float(((net(vx).clamp(-1,1)-vy).square()*weights).mean())
            folder=args.output/f'update-{step}';folder.mkdir()
            actor=folder/'actor.pt';raw_actor(net,mean,scale).save(actor);PhaseActor.load(actor)
            result=dict(update=step,validation_weighted_mse=val,actor_sha256=digest(actor))
            (folder/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
            print(folder, val, flush=True)
if __name__=='__main__':main()
