"""Execute a pinned G1 step/stop pair in one supervised local physics episode."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import time
from uuid import uuid4

from core.cerebellum.protocol import POLICY_PERIOD
from core.evaluator.step_stop_metrics import HOLD_TICKS, TICK_S, Measurements, support_at_request
from core.guardian.safety import SafetyTrip
from core.memory.registry import sha256
from scripts.run_simulation import model_metadata, observed_actor, viewer_context, write_sample
from simulation.motion_env import MotionEnv
from simulation.step_stop import approach_request, settle_from_step
from simulation.terrains.catalog import TerrainSpec

SURFACES = {'standard': .6, 'low-friction': .4}


class StopRequests:
    """Monotonic request flags. The physics thread consumes them at a tick boundary."""
    def __init__(self):
        self.normal = False
        self.emergency = False

    def request_stop(self, *_):
        self.normal = True

    def request_emergency(self, *_):
        self.emergency = True

    def __call__(self, step):
        if self.emergency:
            return 'emergency_stop'
        return 'stop' if self.normal else None


@contextmanager
def signal_requests():
    requests = StopRequests()
    previous = {}
    try:
        for sig, handler in ((signal.SIGUSR1, requests.request_stop), (signal.SIGUSR2, requests.request_emergency),
                             (signal.SIGINT, requests.request_emergency)):
            previous[sig] = signal.signal(sig, handler)
        yield requests
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


class RequestedEmergency(SafetyTrip):
    """Actuation was disabled in response to the operator."""


class TimedActor:
    """Record inference on the physics clock and reject skipped or repeated policy ticks."""
    def __init__(self, actor, env, steps):
        self.actor = actor
        self.env = env
        self.steps = steps

    def predict(self, obs):
        step = self.env.steps
        if self.steps and step != self.steps[-1] + POLICY_PERIOD:
            self.env.submit(dict(action='emergency_stop', sequence_id=self.env.spinal.sequence_id + 1))
            raise SafetyTrip('missed neural policy tick')
        self.steps.append(step)
        return self.actor.predict(obs)


def run_stepping(goal, command, pair, release, actors, root: Path, viewer, surface, requests):
    episode_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ-') + uuid4().hex[:10]
    directory = root.resolve() / episode_id
    directory.mkdir(parents=True, exist_ok=False)
    traces = directory / 'states.jsonl'
    request_step = command.timeout_steps - 1
    report = dict(episode_id=episode_id, started_utc=datetime.now(timezone.utc).isoformat(),
                  goal=goal.model_dump(mode='json'), pair_id=pair.id, release=release, gait_sha256=pair.gait_sha,
                  stop_sha256=pair.stop_sha, surface=surface, friction=SURFACES[surface],
                  planned_request_step=request_step, status='incomplete', samples=0, viewer_syncs=0,
                  control_events=[], gait_inference_steps=[], brake_inference_steps=[])
    env = None
    metrics = Measurements()
    try:
        env = MotionEnv(episode_id, TerrainSpec(friction=SURFACES[surface]))
        if env.guardian.timestep != TICK_S:
            raise RuntimeError('unsupported physics timestep')
        report['model'] = model_metadata(env)
        with viewer_context(env, viewer) as window, traces.open('x', buffering=1) as log:
            gait = TimedActor(observed_actor(actors[0], window, 'step_in_place'), env, report['gait_inference_steps'])
            brake = TimedActor(observed_actor(actors[1], window, 'settle_from_step'), env, report['brake_inference_steps'])
            if window is not None:
                with window.lock():
                    window.cam.lookat[:] = (0, 0, .70)
                    window.cam.distance, window.cam.azimuth, window.cam.elevation = 2.55, 135, -12
                window.sync()
                report['viewer_syncs'] += 1
            write_sample(log, report, env.last_verified_sample)
            last_tick_wall = time.monotonic()
            last_action = None

            def record_action(step):
                nonlocal last_action
                if last_action != env.spinal.action:
                    report['control_events'].append(dict(step=step, **env.control_status()))
                    last_action = env.spinal.action

            def poll():
                requested = requests(env.steps)
                if requested == 'emergency_stop' or (window is not None and not window.is_running()):
                    record_action(env.steps)
                    env.submit(dict(action='emergency_stop', sequence_id=env.spinal.sequence_id + 1))
                    record_action(env.steps)
                    raise RequestedEmergency('operator or viewer requested emergency stop')
                return requested == 'stop'

            def observe(physics):
                nonlocal last_tick_wall
                record_action(physics.steps - 1)
                poll()
                metrics.observe(physics)
                if metrics.contact_ticks != metrics.hold_ticks:
                    raise SafetyTrip('lost double support during fixed stop')
                if physics.steps % POLICY_PERIOD == 0:
                    write_sample(log, report, physics.last_verified_sample)
                if window is not None and physics.steps % 8 == 0:
                    window.sync()
                    report['viewer_syncs'] += 1
                # Pace supervised simulation without accumulating "owed" ticks after a host pause.
                remaining = last_tick_wall + TICK_S - time.monotonic()
                if remaining > 0:
                    time.sleep(remaining)
                last_tick_wall = time.monotonic()
                poll()

            print(f'Step episode: {directory} (PID {os.getpid()})', flush=True)
            poll()
            approach_request(env, gait, request_step, observe, stop_requested=poll, command=command)
            report['request_step'] = env.steps
            report['request_source'] = 'operator' if poll() else 'goal_duration'
            report['entry'] = support_at_request(env)
            settle_from_step(env, brake, observe, before_tick=poll)
            report['capture_step'] = env.steps
            record_action(env.steps)
            metrics.capture_xy = env.data.qpos[:2].copy()
            for _ in range(HOLD_TICKS):
                poll()
                env.step()
                observe(env)
            reasons = metrics.hold_failures()
            if reasons:
                env.submit(dict(action='emergency_stop', sequence_id=env.spinal.sequence_id + 1))
                raise SafetyTrip(', '.join(reasons))
            report['status'] = 'completed'
    except RequestedEmergency as error:
        report.update(status='emergency_stopped', reason=str(error))
    except (Exception, KeyboardInterrupt) as error:
        if env is not None and env.guardian.stop_reason is None:
            env.submit(dict(action='emergency_stop', sequence_id=env.spinal.sequence_id + 1))
        report.update(status='safety_stopped' if isinstance(error, SafetyTrip) else 'failed',
                      reason=f'{type(error).__name__}: {error}')
        error.episode_directory = directory
        raise
    finally:
        report.update(hold_ticks=metrics.hold_ticks, double_support_hold_ticks=metrics.contact_ticks,
                      max_hold_drift_m=metrics.drift, final_window_ticks=metrics.final_ticks,
                      max_final_linear_m_s=metrics.final_linear, max_final_angular_rad_s=metrics.final_angular,
                      max_final_joint_rad_s=metrics.final_joint, max_final_tilt_rad=metrics.final_tilt)
        if env is not None:
            report.update(steps_completed=env.steps, simulation_time_s=env.data.time, control=env.control_status())
            if not report['control_events'] or report['control_events'][-1]['action'] != env.spinal.action:
                report['control_events'].append(dict(step=env.steps, **env.control_status()))
            if traces.exists() and report.get('last_sample_step') != env.last_verified_sample.step:
                with traces.open('a') as log:
                    write_sample(log, report, env.last_verified_sample)
        if traces.exists():
            report['states_sha256'] = sha256(traces)
        report['finished_utc'] = datetime.now(timezone.utc).isoformat()
        temp = directory / 'run.json.tmp'
        temp.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        temp.replace(directory / 'run.json')
    return directory
