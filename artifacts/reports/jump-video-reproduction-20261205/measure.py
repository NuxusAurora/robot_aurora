"""Protected, read-only measurement of frozen jump policies on flat ground or two decks."""
import argparse
import math
from pathlib import Path
from threading import RLock
import sys

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from core.guardian.safety import SafetyTrip
from core.memory.missions import write_json
from core.memory.registry import sha256
from simulation.jump import JumpActor
from simulation.motion_env import MotionEnv
from simulation.robot import G1Robot, SCENE
from simulation.terrains.catalog import Terrain

START, STOP, END = 250, 1250, 2250
TARGET_M = 1.40
DECK_HEIGHT, DEPARTURE_EDGE = .18, .18
DESTINATION_EDGE = DEPARTURE_EDGE + TARGET_M
QUALIFICATION_SEEDS = (71201, 71203, 71207)
TRACE_COLUMNS = (
    'step', 'com_x_m', 'com_z_m', 'left_foot_x_m', 'right_foot_x_m', 'left_contact', 'right_contact',
    'clearance_above_launch_plane_m', 'quiet', 'max_joint_speed_rad_s', 'target_tracking_gap_rad',
    'foot_load_n', 'left_destination_contact', 'right_destination_contact',
)


class PlatformEnv(MotionEnv):
    """Give the original guarded integrator two equal-height support surfaces."""

    def __init__(self, seed, pitch):
        self._lock = RLock()
        self.episode_id = f'platform-{seed}'
        spec = mujoco.MjSpec.from_file(str(SCENE))
        floor = spec.geom('floor')
        floor.friction = (.6, .005, .0001)
        floor.priority = 2
        for name, lo, hi in [('departure', -.95, DEPARTURE_EDGE),
                             ('destination', DESTINATION_EDGE, 2.60)]:
            spec.worldbody.add_geom(
                name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=((lo + hi) / 2, 0, DECK_HEIGHT / 2),
                size=((hi - lo) / 2, .48, DECK_HEIGHT / 2), friction=(.6, .005, .0001), priority=2)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.robot = G1Robot(self.model)
        self.ground = {self.robot.floor, self.model.geom('departure').id, self.model.geom('destination').id}
        self._timestep = self.model.opt.timestep
        # MotionEnv.reset consults this specification for its slope-only path.
        self.terrain = Terrain()
        self.reset(DECK_HEIGHT, pitch_rad=pitch)


def contact_runs(frame):
    airborne = (~frame[:, 5].astype(bool)) & (~frame[:, 6].astype(bool)) & (frame[:, 7] > .001)
    indices = np.flatnonzero(airborne & (frame[:, 0] > START) & (frame[:, 0] <= STOP))
    return [part for part in np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1) if len(part) >= 10]


def destination_contact(env, geom, left, right):
    if geom is None or not (left or right):
        return False, False
    feet = set()
    for contact in env.data.contact:
        if contact.efc_address < 0 or abs(contact.frame[2]) < .5:
            continue
        if contact.geom[0] == geom:
            feet.add(env.robot.foot_geoms.get(int(contact.geom[1])))
        elif contact.geom[1] == geom:
            feet.add(env.robot.foot_geoms.get(int(contact.geom[0])))
    return 'left' in feet, 'right' in feet


def measure(actor, seed, *, platforms=False, observer=None, trace=False):
    pitch = np.random.default_rng(seed).uniform(-.001, .001)
    env = PlatformEnv(seed, pitch) if platforms else MotionEnv(f'flat-{seed}', pitch_rad=pitch)
    plane = DECK_HEIGHT if platforms else 0.
    dt = env.model.opt.timestep
    feet = [[i for i, foot_side in env.robot.foot_geoms.items() if foot_side == side] for side in ('left', 'right')]
    geoms = np.array(feet)
    radii = env.model.geom_size[geoms, 0]
    motion_axes = np.array(env.spinal.motion_axes)
    source_targets = env.data.ctrl[motion_axes].copy()
    destination = env.model.geom('destination').id if platforms else None
    base_height = env.last_verified_sample.state.base_height
    rows = []
    correction = None
    if observer:
        observer(env)
    try:
        for tick in range(END):
            if tick == START:
                env.submit_motion(dict(action='jump_in_place', sequence_id=1, timeout_steps=1001))
            if tick == STOP:
                env.submit(dict(action='stop', sequence_id=2))
                correction = None
            if START <= tick < STOP and (tick - START) % 10 == 0:
                correction = actor.predict((tick - START) / (STOP - START), env.last_verified_sample.state)
            env.step(correction=correction)
            sample = env.last_verified_sample
            state = sample.state
            left, right = state.foot_contact.left, state.foot_contact.right
            quiet = (left and right and state.base_height >= base_height - .04
                     and math.hypot(*state.linear_velocity) < .05 and math.hypot(*state.angular_velocity) < .15
                     and abs(state.orientation[0]) > .995)
            com = env.data.subtree_com[env.robot.pelvis]
            xyz = env.data.geom_xpos[geoms]
            motor_error = 0.
            if correction is not None:
                requested = source_targets + correction.offsets()
                motor_error = np.max(np.abs(requested - env.data.ctrl[motion_axes]))
            rows.append((env.steps, com[0], com[2], *xyz[:, :, 0].mean(axis=1), left, right,
                         (xyz[:, :, 2] - radii).min() - plane, quiet, max(map(abs, state.joint_velocity)),
                         motor_error, sample.foot_normal_force_n.left + sample.foot_normal_force_n.right,
                         *destination_contact(env, destination, left, right)))
            if observer:
                observer(env)
    except SafetyTrip:
        pass
    frame = np.array(rows, dtype=float).reshape((-1, len(TRACE_COLUMNS)))
    result = summarize(frame, dt, env.guardian.stop_reason, platforms)
    return (result, frame) if trace else result


def summarize(frame, dt, trip_reason, platforms):
    active = frame[(frame[:, 0] > START) & (frame[:, 0] <= STOP)]
    warmup = frame[frame[:, 0] <= START]
    origin = warmup[-1] if len(warmup) else np.zeros(frame.shape[1])
    hold = frame[frame[:, 0] > STOP, 8]
    quiet = next((i for i, value in enumerate(hold[::-1]) if not value), len(hold))
    runs = contact_runs(frame)
    result = dict(verified_steps=len(frame), trip_reason=trip_reason, flights=len(runs),
                  takeoff_s=None, first_touch_s=None, air_s=0., clearance_m=0.,
                  com_forward_in_air_m=0., com_takeoff_vx_m_s=None, com_takeoff_vz_m_s=None,
                  com_rise_in_air_m=0., feet_forward_at_touch_m=None, min_foot_forward_in_air_m=None,
                  both_feet_beyond_destination_edge=False, corrective_step=False, quiet_stop_s=quiet * dt,
                  initial_quiet=bool(len(warmup) >= 50 and np.all(warmup[-50:, 8])),
                  crouch_m=float(max(0., origin[2] - active[:, 2].min())) if len(active) else 0.,
                  max_verified_joint_speed_rad_s=float(frame[:, 9].max()) if len(frame) else 0.,
                  max_requested_applied_gap_rad=float(active[:, 10].max()) if len(active) else 0.,
                  fraction_active_steps_tracking_gap_over_002rad=float(np.mean(active[:, 10] > .02)) if len(active) else 0.)
    if not runs:
        return result
    run = runs[0]
    first = int(run[0])
    while first > START and not frame[first - 1, 5:7].any():
        first -= 1
    # A flight can end in a safety stop before touchdown. Count each foot's first actual contact separately.
    foot_contact = [np.flatnonzero(frame[run[-1] + 1:, 5 + i]) + run[-1] + 1 for i in range(2)]
    landed = all(len(contacts) for contacts in foot_contact)
    air_end = min((int(contacts[0]) for contacts in foot_contact if len(contacts)), default=int(run[-1]) + 1)
    airborne = frame[first:air_end]
    vz = (frame[first, 2] - frame[first - 1, 2]) / dt
    vx = (frame[first, 1] - frame[first - 1, 1]) / dt
    result.update(takeoff_s=float((frame[first, 0] - START) * dt), air_s=float(len(airborne) * dt),
                  clearance_m=float(airborne[:, 7].max()), com_takeoff_vx_m_s=float(vx),
                  com_takeoff_vz_m_s=float(vz), com_forward_in_air_m=float(airborne[-1, 1] - frame[first, 1]),
                  com_rise_in_air_m=float(airborne[:, 2].max() - frame[first, 2]),
                  crouch_m=float(max(0., origin[2] - frame[START - 1:first, 2].min())))
    if landed:
        touchdown = [int(contacts[0]) for contacts in foot_contact]
        result.update(first_touch_s=float((frame[min(touchdown), 0] - START) * dt),
                      feet_forward_at_touch_m=[float(frame[t, 3 + i] - origin[3 + i])
                                               for i, t in enumerate(touchdown)],
                      min_foot_forward_in_air_m=min(float(frame[t, 3 + i] - frame[first - 1, 3 + i])
                                                    for i, t in enumerate(touchdown)),
                      both_feet_beyond_destination_edge=bool(platforms and all(
                          frame[t, 12 + i] for i, t in enumerate(touchdown))))
        together = np.flatnonzero(np.all(frame[max(touchdown):, 5:7], axis=1))
        result['corrective_step'] = bool(len(together) and
                                         not np.all(frame[max(touchdown) + together[0]:, 5:7]))
    return result


def failures(row, *, platforms=False):
    reasons = []
    if row['trip_reason'] or row['verified_steps'] != END:
        reasons.append('guardian_or_incomplete')
    if not row['initial_quiet'] or row['flights'] != 1 or row['feet_forward_at_touch_m'] is None:
        reasons.append('no_single_jump_from_stillness_with_two_landings')
    if min(row['feet_forward_at_touch_m'] or [-math.inf]) < TARGET_M:
        reasons.append('both_feet_forward_distance_below_1_4_m')
    if row['corrective_step'] or row['quiet_stop_s'] != 2.:
        reasons.append('landing_not_stably_held')
    if platforms and not row['both_feet_beyond_destination_edge']:
        reasons.append('destination_platform_not_reached')
    return reasons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights', type=Path)
    parser.add_argument('sha256')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    actor = JumpActor.load(args.weights, args.sha256)
    trials = []
    for platforms in (False, True):
        for seed in QUALIFICATION_SEEDS:
            metrics = measure(actor, seed, platforms=platforms)
            trials.append(dict(seed=seed, platforms=platforms, metrics=metrics,
                               failures=failures(metrics, platforms=platforms)))
    decision = dict(weight_sha256=sha256(args.weights), target_m=TARGET_M,
                    passed=all(not trial['failures'] for trial in trials), trials=trials)
    write_json(args.output, decision)
    return 0 if decision['passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
