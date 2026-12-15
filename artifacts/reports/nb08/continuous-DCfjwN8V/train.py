"""Fine tune the phase actor on newly collected flat ground demonstrations."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

run = Path(__file__).resolve().parent
root = run.parents[3]
sys.path.insert(0, str(root))
from core.locomotion.phase_policy import PhaseActor, harmonics
from scripts.distill_phase_demonstrations import load_demonstration

parent, out = map(Path, sys.argv[1:3])
seed, updates = map(int, sys.argv[3:5])
lr = float(sys.argv[5])
out.mkdir()
torch.manual_seed(seed)
torch.set_num_threads(1)
actor = PhaseActor.load(parent)
actor.net.requires_grad_(False)
actor.net[-1].requires_grad_(True)
optimizer = torch.optim.Adam(actor.net[-1].parameters(), lr=lr)
x, y, weights = [], [], []
records = json.loads((run.parent / 'landing-round-h6RXInpA/collect.json').read_text())
for record in records:
    if record['failure'] or min(record['lifts']) < 2:
        continue
    obs, actions = load_demonstration(run.parent / 'landing-round-h6RXInpA/demonstrations' / f"seed-{record['seed']}.npz")
    times = np.arange(len(obs)) * .02
    x.append(np.column_stack([obs, [harmonics(t) for t in times]]))
    y.append(actions)
    weights.append(1 + 3 * ((times >= 23.5) & (times <= 26.0)))
inputs = torch.tensor(np.concatenate(x), dtype=torch.float32)
targets = torch.tensor(np.concatenate(y))
sampling = torch.tensor(np.concatenate(weights), dtype=torch.float32)
# Preserve the parent's input mask during this short update.
mask = actor.net[0].weight.detach().abs().sum(0) != 0
inputs[:, ~mask] = 0
for _ in range(updates):
    batch = torch.multinomial(sampling, 256, replacement=True)
    loss = (actor.net(inputs[batch])[:, :6] - targets[batch, :6]).square().mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
actor.save(out / 'actor.pt')
PhaseActor.load(out / 'actor.pt')
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
(out / 'training.json').write_text(json.dumps(dict(parent=str(parent), parent_sha256=digest(parent),
    actor_sha256=digest(out/'actor.pt'), frames=len(inputs), updates=updates, seed=seed,
    run=str(run), learning_rate=lr, qualified=False), indent=2))
