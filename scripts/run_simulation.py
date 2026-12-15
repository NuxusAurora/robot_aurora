"""Run one guarded G1 episode and persist its commands and validated observations."""

import argparse
import hashlib
import json
import sys
import threading
import time
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from importlib.metadata import distributions
from pathlib import Path
from types import SimpleNamespace
from typing import Self
from uuid import uuid4

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np
from pydantic import NonNegativeInt, PositiveInt, TypeAdapter, ValidationError, model_validator

from core.cerebellum.protocol import POLICY_PERIOD, ZERO, StandObservation
from core.guardian.safety import SafetyTrip
from core.interfaces.robot_state import Nonnegative, Record, TelemetrySample
from core.interfaces.spinal_command import SpinalCommand
from simulation.mujoco_env import MujocoEnv
from simulation.robot import ASSET_DIR
from simulation.sensors import CONTACT_THRESHOLD_N

EPISODES = Path(__file__).resolve().parents[1] / "data" / "episodes"


class ScheduledCommand(Record):
    step: NonNegativeInt
    command: SpinalCommand


class RunSettings(Record):
    steps: PositiveInt = 1500
    log_every: PositiveInt = 10
    lift_m: Nonnegative = 0.0
    viewer: bool = False
    commands: tuple[ScheduledCommand, ...] = ()
    actor: Path | None = None

    @model_validator(mode="before")
    @classmethod
    def default_actor_stand(cls, data):
        if isinstance(data, dict) and data.get("actor") is not None and "commands" not in data:
            command = {"action": "stand", "sequence_id": 1,
                       "parameters": {"timeout_steps": data.get("steps", 1500)}}
            return {**data, "commands": ({"step": 0, "command": command},)}
        return data

    @model_validator(mode="after")
    def check_schedule(self) -> Self:
        previous = -1
        last_sequence = 0
        for index, event in enumerate(self.commands):
            if not previous < event.step < self.steps:
                raise ValueError("command steps must increase and precede the final step")
            if event.command.action == "emergency_stop" and index != len(self.commands) - 1:
                raise ValueError("emergency_stop ends the episode and must be the last command")
            if event.command.action != "emergency_stop" and event.command.sequence_id <= last_sequence:
                raise ValueError("ordinary command sequence_id must increase")
            previous = event.step
            last_sequence = event.command.sequence_id
        return self


@contextmanager
def native_viewer(env: MujocoEnv):
    import glfw
    from mujoco.viewer import launch_passive

    # In the pinned Linux binding, a GLFW startup error on the daemon thread
    # would leave launch_passive waiting for a handle that never arrives.
    if not glfw.init():
        raise RuntimeError("GLFW could not open the desktop display")
    existing = set(threading.enumerate())
    handle = launch_passive(env.model, env.data, show_left_ui=False, show_right_ui=False)
    # MuJoCo 4.1.0 returns a Handle without a join method. close() only requests
    # exit: the worker must finish destroying its window before Python finalizes GLFW.
    workers = [t for t in threading.enumerate()
               if t not in existing and t.name.endswith("(_launch_internal)")]
    try:
        if len(workers) != 1:
            raise RuntimeError("could not identify the pinned MuJoCo viewer thread")
        yield handle
    finally:
        handle.close()
        for worker in workers:
            worker.join(timeout=10)
            if worker.is_alive():
                raise RuntimeError("MuJoCo viewer did not finish closing")


def viewer_context(env, viewer):
    """Open the requested observer on the exact environment used for this episode."""
    if callable(viewer):
        return viewer(env)
    return native_viewer(env) if viewer else nullcontext()


def observed_actor(actor, viewer, skill):
    notify = getattr(viewer, 'on_inference', None)
    if notify is None:
        return actor

    def predict(*observations):
        correction = actor.predict(*observations)
        notify(skill)
        return correction

    return SimpleNamespace(predict=predict)


def model_metadata(env: MujocoEnv) -> dict:
    m, robot = env.model, env.robot
    manifest = (ASSET_DIR / "SOURCE.json").read_bytes()
    return {
        "scene": "unitree_g1/scene.xml", "menagerie_revision": json.loads(manifest)["revision"],
        "source_manifest_sha256": hashlib.sha256(manifest).hexdigest(),
        "urdf_limits_sha256": robot.joint_limits_sha256,
        "joint_limits_source": robot.joint_limits_source,
        "nq": m.nq, "nv": m.nv, "nu": m.nu, "njnt": m.njnt, "nsensor": m.nsensor,
        "timestep_s": m.opt.timestep, "gravity_m_s2": m.opt.gravity.tolist(),
        "joints_in_log_order": robot.joints, "sensor_names": [m.sensor(i).name for i in range(m.nsensor)],
        "floor_geom_id": robot.floor, "foot_geom_ids": {
            side: [g for g, s in robot.foot_geoms.items() if s == side] for side in ("left", "right")
        },
        "foot_contact_threshold_n": CONTACT_THRESHOLD_N,
        "initial_keyframe": "stand", "keyframe_ctrl_rad": m.key_ctrl[robot.stand_key].tolist(),
    }


def write_sample(log, report: dict, sample: TelemetrySample | None) -> None:
    if sample is None:
        raise RuntimeError("no verified simulation state available to record")
    log.write(sample.model_dump_json() + "\n")
    report["samples"] += 1
    report["last_sample_step"] = sample.step


def run_episode(settings: RunSettings, output_root: Path = EPISODES, *, requests=None, viewer_factory=None) -> Path:
    started = datetime.now(timezone.utc)
    episode_id = started.strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:10]
    directory = output_root.resolve() / episode_id
    directory.mkdir(parents=True, exist_ok=False)
    print(f"Episode directory: {directory}", flush=True)
    log_path = directory / "states.jsonl"
    report = {
        "episode_id": episode_id, "started_utc": started.isoformat(), "settings": settings.model_dump(mode="json"),
        "python": sys.version.split()[0], "mujoco": mujoco.mj_versionString(),
        "packages": {p.metadata["Name"]: p.version for p in distributions()},
        "samples": 0, "viewer_syncs": 0, "control_targets_unchanged": True, "status": "incomplete",
        "control_events": [],
    }
    env = None
    try:
        env = MujocoEnv(episode_id, settings.lift_m)
        ctrl = env.data.ctrl.copy()
        report["model"] = model_metadata(env)
        commands = {event.step: event.command for event in settings.commands}
        actor = None
        correction, next_inference = ZERO, 0
        if settings.actor is not None:
            from core.cerebellum.policy import StandingActor
            actor = StandingActor.load(settings.actor)
            report["actor"] = {"sha256": hashlib.sha256(settings.actor.read_bytes()).hexdigest(),
                               "inference_calls": 0, "max_abs_offset_rad": 0.}
        dt = env.model.opt.timestep
        render_every = max(1, round(1 / (60 * dt)))
        context = viewer_context(env, viewer_factory or settings.viewer)
        with context as viewer, log_path.open("x", encoding="utf-8", buffering=1) as log:
            if actor is not None:
                actor = observed_actor(actor, viewer, 'stand')
            if viewer is not None:
                with viewer.lock():
                    viewer.cam.lookat[:] = (0, 0, 0.70)
                    viewer.cam.distance = 2.55
                    viewer.cam.azimuth = 135
                    viewer.cam.elevation = -12
                viewer.sync()
                report["viewer_syncs"] += 1
            clock_start = time.monotonic()
            write_sample(log, report, env.last_verified_sample)
            for step in range(1, settings.steps + 1):
                if viewer is not None and not viewer.is_running():
                    env.submit(dict(action='emergency_stop', sequence_id=env.spinal.sequence_id+1))
                    report["status"] = "viewer_closed"
                    break
                if requests and (requested := requests(env.steps)):
                    env.submit(dict(action=requested, sequence_id=env.spinal.sequence_id+1))
                    report['status'] = 'operator_stopped'
                    break
                command = commands.get(env.steps)
                if command is not None:
                    env.submit(command)
                    correction, next_inference = ZERO, env.steps
                    report["control_events"].append({"step": env.steps, **env.control_status()})
                    if command.action == "emergency_stop":
                        report["status"] = "emergency_stopped"
                        break
                if actor is not None and env.spinal.action == "stand":
                    if env.steps == next_inference:
                        try:
                            observation = StandObservation.from_sample(env.last_verified_sample, correction)
                            correction = actor.predict(observation)
                        except Exception as error:
                            env.submit({"action": "emergency_stop", "sequence_id": env.spinal.sequence_id})
                            raise SafetyTrip(f"actor inference failed: {error}") from error
                        next_inference += POLICY_PERIOD
                        report["actor"]["inference_calls"] += 1
                        report["actor"]["max_abs_offset_rad"] = max(
                            report["actor"]["max_abs_offset_rad"], *map(abs, correction.joint_offset))
                    env.step(correction=correction)
                else:
                    env.step()
                if not np.array_equal(env.data.ctrl, ctrl):
                    report["control_targets_unchanged"] = False
                if step % settings.log_every == 0 or step == settings.steps:
                    write_sample(log, report, env.last_verified_sample)
                if viewer is not None and (step % render_every == 0 or step == settings.steps):
                    viewer.sync()
                    report["viewer_syncs"] += 1
                    time.sleep(max(0.0, clock_start + env.data.time - time.monotonic()))
            else:
                report["status"] = "completed"
            report["stepping_wall_s"] = time.monotonic() - clock_start
    except (Exception, KeyboardInterrupt) as error:
        error.episode_directory = directory
        report["status"] = "safety_stopped" if isinstance(error, SafetyTrip) else "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        if env is not None:
            report["steps_completed"] = env.steps
            report["simulation_time_s"] = env.data.time if np.isfinite(env.data.time) else None
            report["control"] = env.control_status()
            if not np.array_equal(env.data.ctrl, ctrl):
                report["control_targets_unchanged"] = False
            last = env.last_verified_sample
            if last is not None and log_path.exists() and report.get("last_sample_step") != last.step:
                with log_path.open("a", encoding="utf-8") as log:
                    write_sample(log, report, last)
            report["warning_counts"] = {
                flag.name: int(env.data.warning.number[flag.value])
                for flag in mujoco.mjtWarning.__members__.values()
                if flag.value < len(env.data.warning.number)
            }
        if log_path.exists():
            with log_path.open("rb") as stream:
                report["states_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        temporary = directory / "run.json.tmp"
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(directory / "run.json")
    print(f"{report['status']}: {env.steps} steps, {report['samples']} samples", flush=True)
    if report["status"] not in ("completed", "emergency_stopped"):
        error = RuntimeError("episode ended before the requested step count")
        error.episode_directory = directory
        raise error
    return directory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1500, help="number of physics steps")
    parser.add_argument("--log-every", type=int, default=10, help="sampling interval in physics steps")
    parser.add_argument("--lift-m", type=float, default=0.0, help="initial vertical offset in metres")
    parser.add_argument("--viewer", action="store_true", help="open and pace the native interactive viewer")
    parser.add_argument("--commands", type=Path, help="JSON array of fixed actions and their simulation steps")
    parser.add_argument("--actor", type=Path, help="isolated actor.pt for 50 Hz corrections during stand")
    parser.add_argument("--output-root", type=Path, default=EPISODES)
    args = parser.parse_args()
    try:
        schedule = {}
        if args.commands is not None:
            schedule["commands"] = TypeAdapter(tuple[ScheduledCommand, ...]).validate_json(args.commands.read_bytes())
        settings = RunSettings(steps=args.steps, log_every=args.log_every, lift_m=args.lift_m,
                               viewer=args.viewer, actor=args.actor, **schedule)
    except ValidationError as error:
        problems = error.errors(include_input=False, include_url=False)
        parser.error("\n".join(f"{'.'.join(map(str, p['loc']))} {p['msg']}".strip() for p in problems))
    except OSError as error:
        parser.error(str(error))
    try:
        run_episode(settings, args.output_root)
    except SafetyTrip as error:
        parser.exit(1, f"Guardian stopped the simulation: {error}\n")


if __name__ == "__main__":
    main()
