"""Fit phase-local neural readout changes on training examples, for isolated simulation trials."""
import json
from pathlib import Path

import numpy as np
import torch

from fit_components import HERE, ROOT
from scripts.train_counterfactual_phase import INPUTS, SCALE, PhaseActor, digest, make_examples


def profiles(time):
    def smooth(u):
        u = np.clip(u, 0, 1)
        return u*u*(3-2*u)
    profiles = []
    for peak in (11.65, 5.65):  # Left and right peak relative to the two-second settle.
        phase = (time-2-peak+6) % 12-6
        profiles.append(smooth((phase+.9)/.6)*smooth((.55-phase)/.55)*(time>=2))
    return np.column_stack(profiles)


def corrected_readout(parent, slopes, intercept, amount):
    actor = PhaseActor.load(parent)
    change = np.zeros((2,12))
    for side in range(2):
        axes = [6*side+j for j in (0,3,4)]
        change[side,axes] = np.array([-.5,1,-.5])*amount/SCALE[axes]
    with torch.no_grad():
        actor.net[-1].weight.add_(torch.from_numpy((slopes @ change).T).float())
        actor.net[-1].bias.add_(torch.from_numpy(intercept @ change).float())
    return actor


def main():
    output = ROOT/'evolution/candidates'/HERE.name/'clearance'
    output.mkdir(exist_ok=False)
    freeze = json.loads((HERE/'frozen.json').read_text())
    parent = ROOT/freeze['selected']
    assert digest(parent)==freeze['sha256']
    manifest = json.loads((output.parent/'training.json').read_text())
    training = [ROOT/p for p in manifest['train_sha256']]
    validation = [ROOT/p for p in manifest['heldout_sha256']]
    with np.load(ROOT/manifest['reference']) as ref:
        actions,pelvis = ref['actions'],ref['pelvis']
    torch.set_num_threads(1)
    actor = PhaseActor.load(parent)
    def encoded(files, seed):
        x,_ = make_examples(files,actions,pelvis,np.random.default_rng(seed))
        hidden=[]
        with torch.no_grad():
            for batch in x.split(2048):
                v = torch.zeros(len(batch),135)
                v[:,INPUTS] = batch
                hidden.append(actor.net[:4](v).numpy())
        values = np.concatenate(hidden).astype(np.float64)
        return values, np.tile(profiles(np.arange(1500)*.02), (len(values)//1500,1))
    x,y = encoded(training,37004)
    mean_x,mean_y = x.mean(0),y.mean(0)
    x -= mean_x
    ridge = 1e-6*len(x)
    slopes = np.linalg.solve(x.T@x + ridge*np.eye(x.shape[1]),x.T@(y-mean_y))
    intercept = mean_y-mean_x@slopes
    vx,vy = encoded(validation,37005)
    error = vx@slopes+intercept-vy
    design = json.loads((HERE/'clearance-plan.json').read_text())
    for radians in design['knee_delta_rad']:
        candidate = corrected_readout(parent,slopes,intercept,radians)
        folder=output/f'knee-{round(1000*radians):03d}mrad'
        folder.mkdir()
        path=folder/'actor.pt'
        candidate.save(path)
        PhaseActor.load(path)
        row=dict(method='ridge regression on frozen neural activations for a bounded swing-leg flexion target',
                 parent=str(parent.relative_to(ROOT)),parent_sha256=digest(parent),actor_sha256=digest(path),
                 source_sha256=digest(Path(__file__)),data_manifest_sha256=digest(output.parent/'training.json'),
                 training_rows=len(x),heldout_rows=len(vx),heldout_profile_rmse=float(np.mean(error**2)**.5),
                 heldout_profile_p99_abs_error=float(np.quantile(abs(error),.99)),knee_target_rad=radians)
        (folder/'training.json').write_text(json.dumps(row,indent=2)+'\n')
        print(folder.name,row['heldout_profile_rmse'],flush=True)


if __name__=='__main__':
    main()
