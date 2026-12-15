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

parent = root / json.loads((run.parent / 'status.json').read_text())['best_full_evaluation']['actor']
out = root / 'evolution/candidates' / run.name
out.mkdir()
torch.manual_seed(238)
torch.set_num_threads(1)
actor = PhaseActor.load(parent)
optimizer = torch.optim.Adam(actor.parameters(), lr=0.000002)
x, y, weights = [], [], []
records = json.loads((run / 'collect.json').read_text())
for record in records:
    if record['failure'] or min(record['lifts']) < 2:
        continue
    obs, actions = load_demonstration(run / 'demonstrations' / f"seed-{record['seed']}.npz")
    times = np.arange(len(obs)) * .02
    x.append(np.column_stack([obs, [harmonics(t) for t in times]]))
    y.append(actions)
    weights.append(1 + 3 * ((times >= 2) & (((times - 2) % 6) >= 4.8)))
inputs = torch.tensor(np.concatenate(x), dtype=torch.float32)
targets = torch.tensor(np.concatenate(y))
sampling = torch.tensor(np.concatenate(weights), dtype=torch.float32)
# Preserve the parent's input mask during this short update.
mask = actor.net[0].weight.detach().abs().sum(0) != 0
inputs[:, ~mask] = 0
for _ in range(100):
    batch = torch.multinomial(sampling, 256, replacement=True)
    loss = (actor.net(inputs[batch]) - targets[batch]).square().mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
actor.save(out / 'actor.pt')
PhaseActor.load(out / 'actor.pt')
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
(out / 'training.json').write_text(json.dumps(dict(parent=str(parent), parent_sha256=digest(parent),
    actor_sha256=digest(out/'actor.pt'), frames=len(inputs), updates=100, seed=238,
    run=str(run), learning_rate=2e-6, qualified=False), indent=2))
