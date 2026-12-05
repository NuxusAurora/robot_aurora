"""Isolated neural feedback experiment: labeled synthetic teacher BC then guarded PPO.

The classical teacher exists only in pretraining; deployed actors contain neural
weights only. Neither imitation error nor PPO reward grants qualification.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
from functools import partial
ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''): sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch import nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.logger import configure
from core.locomotion.feedback_policy import FeedbackActor, FeedbackObservation, SCHEMA
from core.locomotion.protocol import SCALE
from evolution.training.feedback_env import FeedbackTrainingEnv
from evolution.experiments.gait_reference import GaitReference
from simulation.motion_env import MotionEnv


def export_actor(model, path):
    actor = FeedbackActor()
    actor.net.load_state_dict(nn.Sequential(*model.policy.mlp_extractor.policy_net.children(),
                                           model.policy.action_net).state_dict())
    actor.save(path)

class Checkpoints(BaseCallback):
    def __init__(self, directory):
        super().__init__()
        self.directory, self.last = directory, 0

    def _on_step(self):
        if self.num_timesteps-self.last >= 20000:
            self.last = self.num_timesteps
            target = self.directory/f'checkpoint-{self.num_timesteps}'
            target.mkdir()
            self.model.save(target/'ppo.zip')
            export_actor(self.model, target/'actor.pt')
        return True


def make_env(reference):
    return Monitor(FeedbackTrainingEnv(reference=reference, horizon=1500))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timesteps', type=int, default=200000)
    parser.add_argument('--envs', type=int, default=6)
    parser.add_argument('--seed', type=int, default=300)
    parser.add_argument('--bc-epochs', type=int, default=10000)
    args = parser.parse_args()
    if not 1 <= args.envs <= 8 or args.timesteps < 256 or args.bc_epochs < 1:
        parser.error('invalid bounded budget')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    directory = ROOT/'evolution/candidates'/('feedback-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ-')+uuid4().hex[:8])
    directory.mkdir()
    sources = [Path(__file__), ROOT/'core/locomotion/feedback_policy.py',
               ROOT/'core/locomotion/spinal.py', ROOT/'simulation/motion_env.py',
               ROOT/'evolution/training/feedback_env.py', ROOT/'evolution/training/motion_env.py',
               ROOT/'evolution/experiments/gait_reference.py']
    manifest = {'schema': SCHEMA, 'status': 'running', 'arguments': vars(args),
                'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                'teacher': 'offline synthetic IK + position/orientation feedback, not deployed',
                'qualified': False}
    (directory/'started.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print('Candidate:', directory, flush=True)
    reference = directory/'reference.npz'
    teacher = GaitReference(period=12., stride=0., clearance=.06, sway=.12,
                            transfer=.6, swing_start=.65, swing_duration=.3)
    times = np.arange(1501)*.02
    actions, pelvis, feet = [], [], []
    for t in times:
        actions.append(teacher.action(t))
        p, f = teacher.targets(t); pelvis.append(p); feet.append(f)
    actions, pelvis = np.asarray(actions), np.asarray(pelvis)
    np.savez(reference, actions=actions, pelvis=pelvis, feet=feet)
    env = SubprocVecEnv([partial(make_env, reference)]*args.envs, start_method='spawn')
    model = None
    try:
        model = PPO('MlpPolicy', env, device='cpu', seed=args.seed, n_steps=256, batch_size=256,
                    n_epochs=5, learning_rate=.0001, gamma=.999, gae_lambda=.95,
                    clip_range=.15, target_kl=.025, ent_coef=0.,
                    policy_kwargs={'net_arch': {'pi':[128,128], 'vf':[128,128]},
                                   'activation_fn':nn.Tanh, 'log_std_init':-3.5})
        network = nn.Sequential(*model.policy.mlp_extractor.policy_net.children(), model.policy.action_net)
        # Only explicit teacher inputs are enabled during imitation; PPO can learn all others.
        enabled = [1,2,4,5,7,8,*range(88,96),108,109]
        disabled = [i for i in range(125) if i not in enabled]
        with torch.no_grad(): network[0].weight[:,disabled] = 0.
        physics = MotionEnv('feedback-imitation')
        baseline = np.asarray([FeedbackObservation.encode(physics,np.zeros(12),t).values for t in times],dtype=np.float32)
        positions = pelvis.copy(); positions[:,1] *= .85
        velocity = np.gradient(positions,.02,axis=0)
        optimizer = torch.optim.Adam(network.parameters(), lr=.001)
        for epoch in range(args.bc_epochs):
            index = rng.integers(0,len(times),256)
            x = baseline[index].copy(); x[:,disabled] = 0.
            errors = rng.normal(0,.025,(256,2)); velocities = rng.normal(0,.04,(256,2))
            angles = rng.normal(0,.025,(256,2)); angular = rng.normal(0,.05,(256,2))
            x[:,108:110] = positions[index,:2]+errors
            x[:,7:9] = velocity[index,:2]+velocities
            x[:,1:3] = angles*10.; x[:,4:6] = angular
            offsets = actions[index]*SCALE
            cr = np.clip(-3.*errors[:,1]-.5*velocities[:,1],-.22,.22)
            cp = np.clip(errors[:,0]+.25*velocities[:,0],-.12,.12)
            for base in (0,6):
                offsets[:,base+5] += cr+np.clip(angles[:,0]+.1*angular[:,0],-.12,.12)
                offsets[:,base+1] -= cr
                offsets[:,base+4] += cp+np.clip(angles[:,1]+.1*angular[:,1],-.12,.12)
                offsets[:,base] -= cp
            y = torch.tensor(np.clip(offsets/SCALE,-1,1),dtype=torch.float32)
            loss = (network(torch.tensor(x))-y).square().mean()
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        print('Synthetic teacher imitation MSE:',float(loss.detach()),flush=True)
        export_actor(model,directory/'imitation.pt')
        model.set_logger(configure(str(directory),['csv']))
        model.learn(args.timesteps,callback=Checkpoints(directory))
        model.save(directory/'ppo.zip'); export_actor(model,directory/'actor.pt')
        manifest.update(status='trained_unqualified',collected_decisions=model.num_timesteps,
                        imitation_mse=float(loss.detach()),
                        actor_sha256=hashlib.sha256((directory/'actor.pt').read_bytes()).hexdigest())
        (directory/'training.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print('Finished:',directory,flush=True)
    finally:
        env.close()
        if model is not None:
            for output in model.logger.output_formats: output.close()

if __name__ == '__main__': main()
