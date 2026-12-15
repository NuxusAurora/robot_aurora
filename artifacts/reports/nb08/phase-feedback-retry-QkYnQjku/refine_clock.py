"""Choose temporal neural features by fitting error on the offline reference only."""
import argparse
import json

import numpy as np
import torch
from fit_components import CLOCK, HERE, ROOT, PERIODIC, network
from scripts.train_counterfactual_phase import INPUTS, PhaseActor, digest, harmonics, make_examples
from scripts.distill_phase_demonstrations import load_demonstration


def fit_clock(clocks, reference):
    # Each candidate atom is an ordinary first-layer Tanh unit on existing clock inputs.
    weights, biases = [], []
    for width in (.05, .10, .19, .32, .55, .90, 1.5, 2.4):
        count = max(1, min(8, int(1.8 / width)))
        freq = np.arange(1, count+1)
        k = 1.5 / np.sum(1 - np.cos(2 * np.pi * freq * width / 12))
        for t in np.arange(0, 12, .06):
            w = np.zeros(len(CLOCK))
            w[PERIODIC[:2*count]] = k * np.column_stack((np.sin(2*np.pi*freq*t/12), np.cos(2*np.pi*freq*t/12))).ravel()
            weights.append(w); biases.append(1.5 - count*k)
    for axis, duration, end in ((6, 2, 2),(7, 12, 6)):
        for width in (.04, .10, .22, .5, 1.0):
            for t in np.arange(0, end+.005, .06):
                w = np.zeros(len(CLOCK)); w[axis] = duration/width
                weights.append(w); biases.append(-t/width)
    w, b = np.asarray(weights), np.asarray(biases)
    features = np.tanh(np.tanh(clocks @ w.T + b))
    slope = abs(np.diff(reference, axis=0, prepend=reference[:1])).max(1)
    importance = 1 + 4 * slope / slope.max()
    center_x = np.average(features, axis=0, weights=importance)
    center_y = np.average(reference, axis=0, weights=importance)
    basis = (features-center_x) * np.sqrt(importance[:,None])
    target = (reference-center_y) * np.sqrt(importance[:,None])
    power = np.sum(basis*basis, axis=0)
    # Orthogonal least squares: score improvement after projecting away selected units.
    corr = basis.T @ target
    residual_power = power.copy()
    chosen = []
    q = np.zeros((len(clocks), 84))
    for i in range(84):
        gain = np.sum(corr*corr, axis=1) / np.maximum(residual_power, 1e-13)
        gain[residual_power < 1e-9] = -1
        gain[chosen] = -1
        j = int(np.argmax(gain)); chosen.append(j)
        direction = basis[:, j].copy()
        if i:
            direction -= q[:, :i] @ (q[:, :i].T @ direction)
        direction /= np.linalg.norm(direction)
        q[:, i] = direction
        coefficients = basis.T @ direction
        corr -= coefficients[:,None] * (direction @ target)
        residual_power = np.maximum(0, residual_power-coefficients**2)
    slopes = np.linalg.lstsq(basis[:,chosen], target, rcond=1e-10)[0]
    result = network(len(CLOCK), 84, 12).double()
    with torch.no_grad():
        result[0].weight.copy_(torch.from_numpy(w[chosen]))
        result[0].bias.copy_(torch.from_numpy(b[chosen]))
        result[2].weight.copy_(torch.eye(84)); result[2].bias.zero_()
        result[4].weight.copy_(torch.from_numpy(slopes.T))
        result[4].bias.copy_(torch.from_numpy(center_y - center_x[chosen] @ slopes))
    x, y = torch.from_numpy(clocks), torch.from_numpy(reference)
    weight = torch.from_numpy(importance[:,None])
    optimizer = torch.optim.LBFGS(result.parameters(), lr=.6, history_size=60, max_iter=500,
                                 tolerance_grad=1e-12, tolerance_change=1e-14, line_search_fn='strong_wolfe')
    def loss():
        optimizer.zero_grad()
        error = result(x) - y
        objective = (weight*error.square()).mean() + .5*torch.diff(error,dim=0).square().mean()
        objective.backward()
        return objective
    optimizer.step(loss)
    return result.float()


def main():
    from pathlib import Path
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('state_actor', type=Path); p.add_argument('output', type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    upstream = ROOT/'evolution/candidates'/HERE.name/'training.json'
    data = json.loads(upstream.read_text())
    training = [ROOT / f for f in data['train_sha256']]
    validation = [ROOT / f for f in data['heldout_sha256']]
    with np.load(ROOT/data['reference']) as archive:
        actions, pelvis = archive['actions'], archive['pelvis']
    obs, _ = load_demonstration(training[0])
    v3 = np.column_stack((obs, [harmonics(i*.02) for i in range(len(obs))]))
    clocks = v3[:,CLOCK].astype(np.float64)
    temporal = fit_clock(clocks, actions[:-1].astype(np.float64))
    net = PhaseActor.load(args.state_actor)
    x,y = make_examples(training,actions,pelvis,np.random.default_rng(37002))
    vx,vy = make_examples(validation,actions,pelvis,np.random.default_rng(37003))
    with torch.no_grad():
        net.net[0].weight[:84].zero_()
        net.net[0].weight[:84,CLOCK] = temporal[0].weight
        net.net[0].bias[:84] = temporal[0].bias
        net.net[2].weight[:84,:84] = temporal[2].weight
        net.net[2].bias[:84] = temporal[2].bias
        net.net[4].weight[:,:84] = temporal[4].weight
        net.net[4].bias.zero_()
        def raw(compact):
            full = torch.zeros((len(compact),135))
            full[:,INPUTS] = compact
            return net.net(full)
        use = y.abs() < .99999
        error = y-torch.cat([raw(batch) for batch in x.split(2048)])
        net.net[4].bias.copy_((error*use).sum(0)/use.sum(0))
        ve = torch.cat([raw(batch) for batch in vx.split(2048)]).clamp(-1,1)-vy
        te = temporal(torch.from_numpy(clocks).float()).numpy()-actions[:-1]
    args.output.mkdir(exist_ok=False)
    path = args.output/'actor.pt'
    net.save(path); PhaseActor.load(path)
    result = dict(method='orthogonal least squares clock feature selection plus L-BFGS; offline supervised only',
                  parent=str(args.state_actor), parent_sha256=digest(args.state_actor), sha256=digest(path),
                  source_sha256=digest(Path(__file__)), shared_fit_source_sha256=digest(HERE/'fit_components.py'),
                  dataset_manifest_sha256=digest(upstream),
                  reference_rmse=float(np.sqrt(np.mean(te**2))), max_knee_error=float(np.max(abs(te[:,[3,9]]))),
                  heldout_rmse=ve.square().mean().sqrt().item())
    (args.output/'training.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__ == '__main__':
    main()
