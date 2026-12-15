"""A single continuous guarded simulation for any supported number of footsteps."""
import time

from core.cerebellum.protocol import POLICY_PERIOD
from core.evaluator.step_stop_metrics import HOLD_TICKS
from core.evaluator.walking import WalkMeasurements
from core.evaluator.turning import TurnMeasurements
from core.guardian.safety import SafetyTrip
from core.locomotion.footsteps import DECISIONS, FootFrame, StepSequence, ankle
from core.locomotion.pivot import local_xy
from scripts.run_simulation import observed_actor, viewer_context
from simulation.motion_env import MotionEnv
from simulation.single_step import INITIAL_STAND_TICKS, QUIET_TICKS
from simulation.step_stop import ready_to_hold
from simulation.terrains.catalog import TerrainSpec
from simulation.turning import pivot


def surface_spec(surface, seed=0, *, slope_deg=None):
    if surface == 'slope' and slope_deg is not None:
        return TerrainSpec(kind='slope', slope_deg=slope_deg)
    if slope_deg is not None:
        raise ValueError('a slope angle requires the slope surface')
    if surface == 'standard':
        return TerrainSpec()
    if surface == 'uneven':
        return TerrainSpec(kind='rough', height_m=.003, seed=seed)
    if surface == 'low-friction':
        return TerrainSpec(friction=.4)
    raise ValueError('unknown surface')


def walk(actors, count, first, stride_m, *, surface='standard', seed=0, angles=(0., 0.),
         viewer=False, requests=None, turn_degrees=None, slope_deg=None, on_motion_tick=None,
         cycle_decisions=None):
    if turn_degrees is not None and surface != 'standard':
        raise ValueError('pivot and forward composition requires standard level ground')
    terrain = surface_spec(surface, seed, slope_deg=slope_deg)
    env = MotionEnv('composed-footsteps', terrain, roll_rad=angles[0], pitch_rad=angles[1])
    measure = WalkMeasurements(env)
    sequence = StepSequence(count, first)
    failure = None
    failure_type = None
    interrupted = False
    normal_stop = False
    syncs = 0
    terrain_inputs = []
    turn = None
    heading_rad = 0.
    with viewer_context(env, viewer) as window:
        start = time.monotonic()
        if window is not None:
            actors = {side: observed_actor(actor, window, 'step_'+side if side in ('left', 'right') else side)
                      for side, actor in actors.items()}
            with window.lock():
                window.cam.lookat[:] = (0., 0., .65)
                window.cam.distance, window.cam.azimuth, window.cam.elevation = 2.25, 125., -10.

        def tick(action=None):
            nonlocal interrupted, normal_stop, syncs
            signal = requests(env.steps) if requests else None
            normal_stop |= signal == 'stop'
            if signal == 'emergency_stop' or (window is not None and not window.is_running()):
                interrupted = True
                raise SafetyTrip('operator interrupted walking')
            env.step(correction=action)
            measure.observe(env)
            if on_motion_tick is not None and measure.current is not None:
                on_motion_tick(env, measure)
            if turn is not None:
                turn.observe(env)
            if window is not None and env.steps % 8 == 0:
                with window.lock():
                    window.cam.lookat[0] = env.data.qpos[0]
                window.sync()
                syncs += 1
                time.sleep(max(0., start + env.data.time - time.monotonic()))
            return ready_to_hold(env.last_verified_sample.state)

        try:
            env.submit(dict(action='stand', sequence_id=1, parameters=dict(timeout_steps=INITIAL_STAND_TICKS+1)))
            quiet = 0
            for _ in range(INITIAL_STAND_TICKS):
                quiet = quiet + 1 if tick() else 0
            if quiet < QUIET_TICKS:
                raise SafetyTrip('initial stance did not settle')
            if turn_degrees is not None and not normal_stop:
                turn = TurnMeasurements(env)
                pivot(env, actors, turn_degrees, turn, tick, lambda: normal_stop, first, stride_m)
                heading_rad = turn.last_yaw
                measure = WalkMeasurements(env, heading_rad)
            while sequence.completed < count and not normal_stop:
                side = sequence.side
                frame = FootFrame.measure(env, side, stride_m, heading_rad)
                period = DECISIONS if cycle_decisions is None else cycle_decisions(frame.surface_rise_m)
                if type(period) is not int or not 1 <= period <= DECISIONS:
                    raise ValueError('footstep duration outside the spinal watchdog period')
                terrain_inputs.append(frame.surface_rise_m)
                measure.start_step(env, side)
                start_xy = ankle(env, side)[:2].copy()
                env.submit_motion(sequence.command(env.spinal.sequence_id+1))
                quiet = air_ticks = flights = 0
                support_lost = flight_counted = False
                actor = actors[side]
                for d in range(period):
                    action = actor.predict(frame.observe(env, d * DECISIONS / period))
                    for _ in range(POLICY_PERIOD):
                        quiet = quiet + 1 if tick(action) else 0
                        contacts = env.last_verified_sample.state.foot_contact
                        support_lost |= not getattr(contacts, 'right' if side == 'left' else 'left')
                        if getattr(contacts, side):
                            air_ticks, flight_counted = 0, False
                        else:
                            air_ticks = air_ticks + 1 if measure.swing_clearance_m >= .005 else 0
                            if not flight_counted and air_ticks >= 50:
                                flights += 1
                                flight_counted = True
                measure.end_step(env)
                advance = local_xy(ankle(env, side)[:2] - start_xy, heading_rad)[0]
                if not sequence.confirm(flights, quiet >= QUIET_TICKS, advance, support_lost):
                    raise SafetyTrip(f'{side} foot did not complete a supported forward step')
            env.submit(dict(action='stop', sequence_id=env.spinal.sequence_id+1))
            measure.capture(env)
            for _ in range(HOLD_TICKS):
                tick()
        except (Exception, KeyboardInterrupt) as error:
            interrupted |= isinstance(error, KeyboardInterrupt)
            failure = str(error) or type(error).__name__
            failure_type = 'motion' if isinstance(error,(ValueError,SafetyTrip)) else 'runtime'
            if env.guardian.stop_reason is None:
                env.submit(dict(action='emergency_stop', sequence_id=env.spinal.sequence_id+1))
    return dict(seed=seed, angles=list(angles), surface=surface, first_foot=first, requested_steps=count,
                **({'slope_deg': terrain.slope_deg,
                    'terrain_normal': list(env.last_verified_sample.state.terrain_normal)}
                   if terrain.kind == 'slope' else {}),
                interrupted=interrupted or normal_stop, failure=failure, failure_type=failure_type,
                viewer_syncs=syncs, ground_inputs_m=terrain_inputs,
                **({'turn': turn.report() if turn is not None else None, 'requested_degrees': turn_degrees}
                   if turn_degrees is not None else {}), **measure.report(env))
