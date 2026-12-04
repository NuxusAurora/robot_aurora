"""Genetic candidate: blend two trained PPO policies, retaining both parents unchanged."""
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
import numpy as np
import torch
from stable_baselines3 import PPO
from core.cerebellum.policy import StandingActor
from core.cerebellum.protocol import StandObservation, OBS_SIZE, SCHEMA
from core.memory.registry import sha256
from evolution.training.ppo import export_actor


def recombine(parent: Path, challenger: Path, root: Path, challenger_fraction: float = .2) -> Path:
    if not np.isfinite(challenger_fraction) or not 0 < challenger_fraction < 1:
        raise ValueError('recombination fraction must be strictly between zero and one')
    parent_digests = []
    for directory in (parent, challenger):
        manifest = json.loads((directory/'training.json').read_bytes())
        for name in ('actor.pt', 'ppo.zip'):
            if sha256(directory/name) != manifest['sha256'][name]:
                raise ValueError('parent checksum mismatch')
        parent_digests.append({name: manifest['sha256'][name] for name in ('actor.pt', 'ppo.zip')})
    if sha256(parent/'actor.pt') == sha256(challenger/'actor.pt'):
        raise ValueError('identical parents do not create a new candidate')
    torch.set_num_threads(1)
    models = [PPO.load(directory/'ppo.zip', device='cpu') for directory in (parent, challenger)]
    probe = np.linspace(-.1, .1, OBS_SIZE, dtype=np.float32)
    observation = StandObservation(values=tuple(probe.tolist()))
    for model, directory in zip(models, (parent, challenger)):
        reference, _ = model.predict(probe, deterministic=True)
        np.testing.assert_allclose(StandingActor.load(directory/'actor.pt').unit_action(observation), reference,
                                   atol=1e-6, rtol=1e-6)
    base, trial = (model.policy.state_dict() for model in models)
    if base.keys() != trial.keys() or any(base[k].shape != trial[k].shape for k in base):
        raise ValueError('incompatible parent architectures')
    mixed = {k: (1-challenger_fraction)*base[k] + challenger_fraction*trial[k] for k in base}
    if not all(torch.isfinite(value).all() for value in mixed.values()):
        raise ValueError('nonfinite recombination')
    change = sum((mixed[k]-base[k]).square().sum().item() for k in base)
    if change <= 0:
        raise ValueError('identical parents do not create a new candidate')
    models[0].policy.load_state_dict(mixed, strict=True)
    actor = export_actor(models[0])
    run_id = datetime.now(timezone.utc).strftime('blend-%Y%m%dT%H%M%SZ-') + uuid4().hex[:8]
    work, final = root/('.'+run_id), root/run_id
    work.mkdir(parents=True, exist_ok=False)
    actor.save(work/'actor.pt')
    models[0].save(work/'ppo.zip')
    restored = StandingActor.load(work/'actor.pt')
    expected, _ = models[0].predict(probe, deterministic=True)
    np.testing.assert_allclose(restored.unit_action(observation), expected, atol=1e-6, rtol=1e-6)
    manifest = {'algorithm': 'genetic recombination of trained PPO policies', 'schema': SCHEMA,
                'challenger_fraction': challenger_fraction, 'new_training_decisions': 0,
                'parent_actor_sha256': [d['actor.pt'] for d in parent_digests],
                'parent_checkpoint_sha256': [d['ppo.zip'] for d in parent_digests],
                'policy_weight_change_l2': float(np.sqrt(change)),
                'export_max_abs_error': float(np.max(np.abs(restored.unit_action(observation)-expected))),
                'sha256': {name: sha256(work/name) for name in ('actor.pt', 'ppo.zip')},
                'note': 'Neural weight interpolation only; no new PPO training or acceptance implied.'}
    (work/'training.json').write_text(json.dumps(manifest, indent=2)+'\n')
    for index, directory in enumerate((parent, challenger)):
        if (sha256(directory/'actor.pt') != manifest['parent_actor_sha256'][index] or
            sha256(directory/'ppo.zip') != manifest['parent_checkpoint_sha256'][index]):
            raise ValueError('parent changed during recombination')
    work.rename(final)
    return final
