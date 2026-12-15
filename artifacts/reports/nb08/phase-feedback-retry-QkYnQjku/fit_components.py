"""Supervise clock-dependent motion and state-dependent corrections separately, then export one v3 actor."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from core.locomotion.phase_policy import PhaseActor, harmonics
from scripts.train_counterfactual_phase import INPUTS, JOINT_WEIGHTS, digest, make_examples
from scripts.distill_phase_demonstrations import load_demonstration

CLOCK = [*range(88, 96), *range(125, 135)]
PERIODIC = [i for i, column in enumerate(CLOCK) if column not in (94, 95)]


def network(inputs, width, outputs):
    return nn.Sequential(nn.Linear(inputs, width), nn.Tanh(), nn.Linear(width, width),
                         nn.Tanh(), nn.Linear(width, outputs))


def learn_reference(clocks, targets):
    # Start some hidden units near the high-curvature parts of the offline reference.
    # Train their locations, widths, and output weights on all 1,500 reference frames.
    net = network(len(CLOCK), 84, 12).double()
    curvature = torch.diff(targets[700:1300], n=2, dim=0).abs().amax(1)
    mass = torch.cumsum(curvature + .0001, 0)
    edge = torch.searchsorted(mass, torch.linspace(0, mass[-1], 23, dtype=mass.dtype)) + 701
    centers = [*range(700, 1300, 14), *edge.tolist()]
    with torch.no_grad():
        for unit, frame in enumerate(centers):
            net[0].weight[unit].zero_()
            net[0].weight[unit, PERIODIC] = 1.6 * clocks[frame, PERIODIC]
            net[0].bias[unit] = -12.05
        net[2].weight.copy_(torch.eye(84, dtype=clocks.dtype))
        net[2].bias.zero_()
        h = torch.column_stack((net[:4](clocks), torch.ones(len(clocks), dtype=clocks.dtype)))
        coefficients = torch.linalg.solve(h.T @ h + 1e-7 * torch.eye(h.shape[1], dtype=h.dtype), h.T @ targets)
        net[4].weight.copy_(coefficients[:-1].T)
        net[4].bias.copy_(coefficients[-1])
    # The reference has sharp transitions near full knee extension.
    speed = torch.diff(targets, dim=0, prepend=targets[:1]).abs().amax(1)
    frame_weight = (1 + 8 * speed / speed.max()).unsqueeze(1)
    optimizer = torch.optim.LBFGS(net.parameters(), lr=.6, history_size=50, max_iter=300,
                                  tolerance_grad=1e-12, tolerance_change=1e-14, line_search_fn='strong_wolfe')
    def closure():
        optimizer.zero_grad()
        error = net(clocks) - targets
        loss = (frame_weight * error.square()).mean() + .5 * torch.diff(error, dim=0).square().mean()
        loss.backward()
        return loss
    optimizer.step(closure)
    with torch.no_grad():
        errors = net(clocks) - targets
        metrics = dict(rmse=float(errors.square().mean().sqrt()), maximum=float(errors.abs().max()),
                       knee_rmse=float(errors[:, [3, 9]].square().mean().sqrt()),
                       knee_max=float(errors[:, [3, 9]].abs().max()))
    return net.float(), metrics


def combine(clock_net, state_net, mean, scale, output_axes):
    actor = PhaseActor()
    split = clock_net[0].out_features
    with torch.no_grad():
        for parameter in actor.parameters():
            parameter.zero_()
        actor.net[0].weight[:split, CLOCK] = clock_net[0].weight
        actor.net[0].bias[:split] = clock_net[0].bias
        weights = state_net[0].weight / scale
        actor.net[0].weight[split:, INPUTS] = weights
        actor.net[0].bias[split:] = state_net[0].bias - weights @ mean
        actor.net[2].weight[:split, :split] = clock_net[2].weight
        actor.net[2].weight[split:, split:] = state_net[2].weight
        actor.net[2].bias.copy_(torch.cat((clock_net[2].bias, state_net[2].bias)))
        actor.net[4].weight[:, :split] = clock_net[4].weight
        actor.net[4].weight[output_axes, split:] = state_net[4].weight
        actor.net[4].bias.copy_(clock_net[4].bias)
        actor.net[4].bias[output_axes] += state_net[4].bias
    return actor.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    seed = 37002
    torch.manual_seed(seed)
    sources = json.loads((ROOT/'evolution/candidates'/HERE.name/'training.json').read_text())
    ref = ROOT / sources['reference']
    with np.load(ref) as data:
        actions, pelvis = data['actions'], data['pelvis']
    training = [ROOT / p for p in sources['train_sha256']]
    validation = [ROOT / p for p in sources['heldout_sha256']]
    obs, _ = load_demonstration(training[0])
    raw = np.column_stack((obs, [harmonics(i*.02) for i in range(len(obs))]))
    clocks = torch.tensor(raw[:, CLOCK], dtype=torch.float64)
    args.output.mkdir(exist_ok=False)
    clock_net, fit = learn_reference(clocks, torch.from_numpy(actions[:-1]).double())
    print('Reference fit:', fit, flush=True)
    x, y = make_examples(training, actions, pelvis, np.random.default_rng(seed))
    vx, vy = make_examples(validation, actions, pelvis, np.random.default_rng(seed + 1))
    mean, scale = x.mean(0), x.std(0).clamp_min(.015)
    nframes = len(obs)
    ref_y = torch.from_numpy(actions[:-1].astype(np.float32))
    # Only axes with observed state-dependent corrections need a residual.
    output_axes = torch.nonzero((y[:nframes] - ref_y).abs().amax(0) > 2e-5).flatten().tolist()
    other_axes = sorted(set(range(12)).difference(output_axes))
    assert (y.reshape(-1,nframes,12)[:,:,other_axes] - ref_y[:,other_axes]).abs().max() < 2e-5
    net = network(len(INPUTS), 44, len(output_axes))
    with torch.no_grad():
        net[4].weight.zero_()
        net[4].bias.zero_()
    targets = y[:, output_axes]
    ref_y = ref_y[:, output_axes]
    x = (x - mean) / scale
    vx = (vx - mean) / scale
    optimizer = torch.optim.Adam(net.parameters(), lr=.001)
    weights = torch.tensor(JOINT_WEIGHTS)[output_axes]
    updates = 18000
    steps = [6000, updates]
    manifest = dict(schema='g1-locomotion-feedback-v3', seed=seed, initialization='offline supervised fit from scratch',
                    data_manifest_sha256=digest(ROOT/'evolution/candidates'/HERE.name/'training.json'),
                    trainer_sha256=digest(Path(__file__)), helper_sha256=sources['trainer_sha256'],
                    reference_sha256=digest(ref), temporal_fit=fit, output_axes=output_axes, updates=steps)
    (args.output/'training.json').write_text(json.dumps(manifest,indent=2)+'\n')
    with torch.no_grad():
        nominal = clock_net(clocks.float())
    for step in range(1, updates+1):
        optimizer.param_groups[0]['lr'] = .00002 + .00098 * (1 + np.cos(np.pi * step / updates)) / 2
        idx = torch.randint(len(x), (512,))
        predicted = (net(x[idx]) + ref_y[idx % nframes]).clamp(-1,1)
        loss = ((predicted-targets[idx]).square() * weights).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step in steps:
            with torch.no_grad():
                prediction = nominal.repeat(len(vx)//nframes,1)
                prediction[:,output_axes] += net(vx)
                validation_loss = ((prediction.clamp(-1,1)-vy).square()*torch.tensor(JOINT_WEIGHTS)).mean().item()
            actor = combine(clock_net, net, mean, scale, output_axes)
            folder = args.output/f'update-{step}'
            folder.mkdir()
            actor.save(folder/'actor.pt')
            reloaded = PhaseActor.load(folder/'actor.pt')
            with torch.no_grad():
                all_input = torch.zeros((nframes,135))
                all_input[:,INPUTS] = vx[:nframes] * scale + mean
                torch.testing.assert_close(reloaded.net(all_input), prediction[:nframes], atol=2e-5, rtol=2e-5)
            result = dict(update=step, heldout_weighted_mse=validation_loss, actor_sha256=digest(folder/'actor.pt'))
            (folder/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
            print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
