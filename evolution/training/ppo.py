"""Train one actor-critic and publish its artifacts in a new candidate directory."""

import hashlib
import json
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv
from torch import nn

from core.cerebellum.policy import WIDTH, StandingActor
from core.cerebellum.protocol import SCHEMA, StandObservation
from evolution.training.standing_env import CURRICULA, StandingEnv

ROOT = Path(__file__).resolve().parents[2]
CANDIDATES = ROOT / "evolution" / "candidates"


def export_actor(model: PPO) -> StandingActor:
    actor = StandingActor()
    layers = nn.Sequential(*model.policy.mlp_extractor.policy_net.children(), model.policy.action_net)
    actor.net.load_state_dict(layers.state_dict())
    return actor.eval()


def train(root: Path, timesteps: int, seed: int, curriculum: str = "standard", envs: int = 1,
          initialize_from: Path | None = None) -> Path:
    if envs < 1 or timesteps < 2*envs or not 0 <= seed < 2**32:
        raise ValueError("expected positive envs, at least two decisions per env and a 32-bit unsigned seed")
    if curriculum not in CURRICULA:
        raise ValueError("unknown training curriculum")
    run_id = datetime.now(timezone.utc).strftime("nb03-%Y%m%dT%H%M%SZ-") + uuid4().hex[:8]
    work, final = root / ("." + run_id), root / run_id
    work.mkdir(parents=True, exist_ok=False)
    print(f"Training in {work}", flush=True)
    start = time.monotonic()
    torch.set_num_threads(1)
    def build_env():
        return Monitor(StandingEnv(curriculum=curriculum))

    env = build_env() if envs == 1 else SubprocVecEnv([build_env] * envs, start_method="spawn")
    logger = None
    try:
        rollout = max(2, min(timesteps, 256) // envs)
        settings = {"n_steps": rollout, "batch_size": min(64, rollout*envs), "n_epochs": 6,
                    "learning_rate": .0003 if initialize_from else .0005, "gamma": .98, "gae_lambda": .95,
                    "ent_coef": .001, "clip_range": .2}
        model = PPO("MlpPolicy", env, seed=seed, device="cpu", **settings,
                    policy_kwargs={"net_arch": {"pi": [WIDTH, WIDTH], "vf": [WIDTH, WIDTH]},
                                   "activation_fn": nn.Tanh, "log_std_init": -1.})
        parent_digest = None
        if initialize_from is not None:
            parent_digest = hashlib.sha256(initialize_from.read_bytes()).hexdigest()
            prior = PPO.load(initialize_from, device="cpu")
            model.policy.load_state_dict(prior.policy.state_dict())
            with torch.no_grad():
                model.policy.log_std.fill_(-1.)
            model.set_random_seed(seed)
        initial = export_actor(model)
        logger = configure(str(work), ["csv"])
        model.set_logger(logger)
        model.learn(total_timesteps=timesteps, log_interval=1)
        model.logger.dump(step=int(model.num_timesteps))
        actor = export_actor(model)
        change = sum((a-b).square().sum().item() for a, b in zip(actor.parameters(), initial.parameters()))
        if not np.isfinite(change) or change <= 0:
            raise RuntimeError("PPO did not produce a finite actor update")
        actor_path = work / "actor.pt"
        actor.save(actor_path)
        model.save(work / "ppo.zip")
        restored = StandingActor.load(actor_path)
        # Compare the deployment actor with SB3's deterministic policy on a separate rollout.
        validation = StandingEnv(scenario="static")
        observed, _ = validation.reset(seed=seed ^ 0xFA13)
        max_error = 0.
        for _ in range(32):
            ref, _ = model.predict(observed, deterministic=True)
            action = restored.unit_action(StandObservation(values=tuple(observed.tolist())))
            np.testing.assert_allclose(action, ref, atol=1e-6, rtol=1e-6)
            max_error = max(max_error, float(np.max(np.abs(action - ref))))
            observed, _, term, trunc, _ = validation.step(action)
            if term or trunc:
                break
        validation.close()
        manifest = {"algorithm": "PPO", "schema": SCHEMA, "seed": seed, "device": "cpu",
                    "curriculum": curriculum, "parallel_envs": envs, "initial_checkpoint_sha256": parent_digest,
                    "policy_hidden": [WIDTH, WIDTH], "value_hidden": [WIDTH, WIDTH],
                    "activation": "Tanh", "log_std_init": -1., "settings": settings,
                    "requested_decisions": timesteps, "collected_decisions": int(model.num_timesteps),
                    "gradient_epochs": model._n_updates, "actor_weight_change_l2": float(np.sqrt(change)),
                    "export_max_abs_error": max_error, "elapsed_wall_s": time.monotonic()-start,
                    "versions": {n: version(n) for n in ("torch", "stable-baselines3", "gymnasium",
                                                        "numpy", "mujoco-core", "pydantic")},
                    "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in (actor_path, work / "ppo.zip", ROOT / "uv.lock")}}
        (work / "training.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        work.rename(final)
    finally:
        env.close()
        if logger is not None:
            for output in logger.output_formats:
                output.close()
    return final
