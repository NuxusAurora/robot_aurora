"""Train a genuine neural locomotion candidate with offline imitation then guarded PPO."""
import argparse,json,sys,time,hashlib
from pathlib import Path
from datetime import datetime,timezone
from uuid import uuid4
ROOT=Path(__file__).resolve().parents[1]
if __package__ in (None,''):sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from torch import nn
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.logger import configure
from core.locomotion.policy import MotionActor,MotionObservation,WIDTH
from core.locomotion.protocol import SCHEMA
from evolution.training.motion_env import MotionTrainingEnv,REFERENCE
from evolution.experiments.gait_reference import GaitReference
from simulation.motion_env import MotionEnv

def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--timesteps',type=int,default=200000)
 parser.add_argument('--envs',type=int,default=8)
 parser.add_argument('--seed',type=int,default=100)
 parser.add_argument('--parent',type=Path)
 args=parser.parse_args()
 if args.envs<1 or args.envs>8 or args.timesteps<256:parser.error('invalid bounded training budget')
 torch.set_num_threads(1);torch.manual_seed(args.seed)
 if not REFERENCE.exists():
  ref=GaitReference(period=12.,stride=0.,clearance=.03,sway=.08)
  actions=[];pelvis=[];feet=[]
  for t in np.arange(0,30.02,.02):
   actions.append(ref.action(t));p,f=ref.targets(t);pelvis.append(p);feet.append(f)
  np.savez(REFERENCE,actions=actions,pelvis=pelvis,feet=feet)
 run_id=datetime.now(timezone.utc).strftime('motion-%Y%m%dT%H%M%SZ-')+uuid4().hex[:8]
 directory=ROOT/'evolution/candidates'/run_id;directory.mkdir()
 print('Candidate:',directory,flush=True)
 env=SubprocVecEnv([MotionTrainingEnv]*args.envs,start_method='spawn')
 start=time.monotonic()
 try:
  model=PPO('MlpPolicy',env,device='cpu',seed=args.seed,n_steps=256,batch_size=256,n_epochs=5,
    learning_rate=.00015,gamma=.995,gae_lambda=.95,ent_coef=.0001,
    policy_kwargs={'net_arch':{'pi':[WIDTH,WIDTH],'vf':[WIDTH,WIDTH]},'activation_fn':nn.Tanh,'log_std_init':-3.5})
  if args.parent:
   prior=PPO.load(args.parent,device='cpu');model.policy.load_state_dict(prior.policy.state_dict())
  else:
   with np.load(REFERENCE) as archive:data={key:archive[key] for key in archive.files}
   sample=MotionEnv('imitation').last_verified_sample
   times=np.arange(len(data['actions']))*.02
   obs=np.array([MotionObservation.encode(sample,data['actions'][max(0,i-1)],t).values for i,t in enumerate(times)],dtype=np.float32)
   x=torch.tensor(obs);y=torch.tensor(data['actions'],dtype=torch.float32)
   actor=nn.Sequential(*model.policy.mlp_extractor.policy_net.children(),model.policy.action_net)
   optimizer=torch.optim.Adam(actor.parameters(),lr=.002)
   for epoch in range(2500):
    idx=torch.randint(len(x),(256,));features=x[idx].clone()
    features[:,:88]+=torch.randn_like(features[:,:88])*.01
    loss=(actor(features)-y[idx]).square().mean()
    optimizer.zero_grad();loss.backward();optimizer.step()
   print('Imitation MSE',float(loss.detach()),flush=True)
  initial=MotionActor();initial.net.load_state_dict(nn.Sequential(*model.policy.mlp_extractor.policy_net.children(),model.policy.action_net).state_dict())
  initial.save(directory/'imitation.pt')
  model.set_logger(configure(str(directory),['csv']))
  model.learn(args.timesteps)
  model.save(directory/'ppo.zip')
  actor=MotionActor();actor.net.load_state_dict(nn.Sequential(*model.policy.mlp_extractor.policy_net.children(),model.policy.action_net).state_dict())
  actor.save(directory/'actor.pt')
  manifest={'schema':SCHEMA,'algorithm':'offline IK imitation + PPO','seed':args.seed,'requested_decisions':args.timesteps,
            'collected_decisions':model.num_timesteps,'elapsed_s':time.monotonic()-start,
            'parent':str(args.parent) if args.parent else None,
            'reference_sha256':hashlib.sha256(REFERENCE.read_bytes()).hexdigest(),
            'sha256':{p:hashlib.sha256((directory/p).read_bytes()).hexdigest() for p in ('actor.pt','ppo.zip')}}
  (directory/'training.json').write_text(json.dumps(manifest,indent=2)+'\n')
  print('Finished',directory,flush=True)
 finally:env.close()
if __name__=='__main__':main()
