import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from core.cerebellum.policy import StandingActor
from core.cerebellum.protocol import OBS_SIZE, StandObservation
from evolution.training.ppo import train
from evolution.training.standing_trials import paired_trial, summarize
from scripts.run_simulation import RunSettings
from tests.audit_cerebellum import audit


class CandidateTests(unittest.TestCase):
    def test_explicit_empty_schedule_keeps_the_initial_stop(self):
        actor = Path("candidate/actor.pt")
        self.assertEqual(RunSettings(steps=10, actor=actor, commands=()).commands, ())
        event, = RunSettings(steps=10, actor=actor).commands
        self.assertEqual((event.step, event.command.action, event.command.parameters.timeout_steps), (0, "stand", 10))

    def test_archived_trial_audit_detects_corrupted_evidence(self):
        root = Path(__file__).resolve().parents[1]
        candidate = root / "evolution/candidates/nb03-20261204T151337Z-468c2366"
        trials = root / "artifacts/reports/nb03/trials-20261204T151711Z-2adfe875"
        self.assertEqual(audit(candidate, trials), 125)
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp)
            (copy / "summary.json").write_bytes((trials / "summary.json").read_bytes())
            (copy / "trials.jsonl").write_bytes((trials / "trials.jsonl").read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "trial checksum"):
                audit(candidate, copy)

    def test_training_checkpoints_trials_and_runtime_use_the_same_actor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            candidate = train(root / "candidates", timesteps=64, seed=35)
            self.assertFalse(candidate.name.startswith("."))
            manifest = json.loads((candidate / "training.json").read_text())
            path = candidate / "actor.pt"
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(manifest["sha256"]["actor.pt"], digest)
            self.assertEqual(manifest["collected_decisions"], 64)
            self.assertGreater(manifest["actor_weight_change_l2"], 0)
            saved = PPO.load(candidate / "ppo.zip", device="cpu")
            actor = StandingActor.load(path)
            x = np.linspace(-.2, .2, OBS_SIZE, dtype=np.float32)
            expected, _ = saved.predict(x, deterministic=True)
            observed = actor.unit_action(StandObservation(values=tuple(x.tolist())))
            np.testing.assert_allclose(observed, expected, atol=1e-6)
            row = paired_trial((path, "static", 3, 4800))
            scores = summarize([row])["static"]
            self.assertEqual(scores["actor"]["completed"], 1)
            self.assertEqual(row["actor"]["verified_ticks"], 30)
            self.assertGreater(row["actor"]["max_abs_offset_rad"], 0.)
            self.assertEqual(row["zero"]["max_abs_offset_rad"], 0.)
            script = Path(__file__).resolve().parents[1] / "scripts/run_simulation.py"
            episodes = root / "episodes"
            commands = root / "commands.json"
            commands.write_text(json.dumps([
                {"step": 0, "command": {"action": "stand", "sequence_id": 1, "parameters": {"timeout_steps": 20}}},
                {"step": 15, "command": {"action": "stop", "sequence_id": 2}}]))
            subprocess.run([sys.executable, str(script), "--steps", "31", "--actor", str(path),
                            "--commands", str(commands), "--output-root", str(episodes)],
                           check=True, capture_output=True, cwd=root, timeout=30)
            report_path, = episodes.glob("*/run.json")
            report = json.loads(report_path.read_text())
            self.assertEqual(report["status"], "completed")
            self.assertEqual(report["actor"]["sha256"], digest)
            self.assertEqual(report["actor"]["inference_calls"], 2)
            self.assertEqual(report["control"]["action"], "stop")
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
            parent = candidate / "ppo.zip"
            refined = train(root / "candidates", 16, 36, curriculum="contact", initialize_from=parent)
            child = json.loads((refined / "training.json").read_text())
            self.assertNotEqual(refined, candidate)
            self.assertEqual(child["initial_checkpoint_sha256"], manifest["sha256"]["ppo.zip"])
            self.assertEqual(hashlib.sha256(parent.read_bytes()).hexdigest(), manifest["sha256"]["ppo.zip"])
