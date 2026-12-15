"""Evaluate an ordered whole-foot countermovement in a protected G1 rollout."""
from pathlib import Path
import sys

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'jump-takeoff-only-20261205'))
from evaluate import JumpActor, STAND_TICKS, TARGET_M, rollout
from simulation.sensors import CONTACT_THRESHOLD_N

PARENT = HERE.parent / 'jump-human-reference-20261205/release-search/height.npy'
PARENT_SHA = '9ba4f7d42369ea5002495a1fe51dfabe47a96cd02918d11775bdc2e83c88a73b'
# Experiment acceptance thresholds. Distances in metres, angles in radians.
MINIMUM = dict(com_drop=.040, hip_flex=.32, knee_flex=.65, descent_whole_foot=.85,
               bottom_whole_foot=.75, early_push_whole_foot=.60, push_rise=.030,
               hip_extension=.12, knee_extension=.25, coordinated_extension_s=.020)
LINK_MINIMUM = dict(late_extension_s=.024, leg_work_share=.50)
ZONE_BW = .025  # Minimum normal load on each of four zones, as a fraction of body weight.
DT = .002
FRAME = np.dtype([
    ('step', 'i4'), ('com_z', 'f8'), ('com_vz', 'f8'), ('pelvis_z', 'f8'),
    ('tilt', 'f8'), ('hip', 'f8', 2), ('knee', 'f8', 2),
    ('hip_speed', 'f8', 2), ('knee_speed', 'f8', 2), ('loads', 'f8', 4),
    ('sole_gap', 'f8'), ('foot_drift', 'f8'), ('positive_power_w', 'f8', 3),
])


class Recorder:
    def __init__(self):
        self.frames = []
        self.wrench = np.empty(6)

    def __call__(self, env):
        sample = env.last_verified_sample
        if sample.step < STAND_TICKS:
            return
        data, robot = env.data, env.robot
        if not self.frames:
            assert np.isclose(env.model.opt.timestep, DT)
            names = [joint.name for joint in robot.limits]
            self.hips = [names.index(f'{side}_hip_pitch_joint') for side in ('left', 'right')]
            self.knees = [names.index(f'{side}_knee_joint') for side in ('left', 'right')]
            self.ankles = [names.index(f'{side}_ankle_pitch_joint') for side in ('left', 'right')]
            self.feet = list(robot.foot_geoms)
            self.origins = data.geom_xpos[self.feet, :2].copy()
            self.radii = env.model.geom_size[self.feet, 0].copy()
            # Actual G1 sole sphere centres use negative local x at the heel, positive at the toe.
            self.zones = {g: 2 * int(side == 'right') + int(env.model.geom_pos[g, 0] > 0.)
                          for g, side in robot.foot_geoms.items()}
            if sorted(self.zones.values()) != [0, 0, 1, 1, 2, 2, 3, 3]:
                raise ValueError('expected two sole spheres in each G1 contact zone')
        load = [0.] * 4
        for index, contact in enumerate(data.contact):
            a, b = contact.geom
            if contact.efc_address < 0 or robot.floor not in (a, b):
                continue
            zone = self.zones.get(b if a == robot.floor else a)
            if zone is not None:
                mujoco.mj_contactForce(env.model, data, index, self.wrench)
                load[zone] += self.wrench[0]
        mujoco.mj_subtreeVel(env.model, data)
        state = sample.state
        q, v = state.joint_position, state.joint_velocity
        tilt = np.arccos(np.clip(data.xmat[robot.pelvis, 8], -1., 1.))
        positive = [sum(max(0., data.actuator_force[i]*v[i]) for i in axes)
                    for axes in (self.hips, self.knees, self.ankles)]
        self.frames.append((sample.step, data.subtree_com[robot.pelvis, 2],
                            data.subtree_linvel[robot.pelvis, 2], state.base_height, tilt,
                            tuple(q[i] for i in self.hips), tuple(q[i] for i in self.knees),
                            tuple(v[i] for i in self.hips), tuple(v[i] for i in self.knees), load,
                            min(data.geom_xpos[self.feet, 2] - self.radii),
                            np.linalg.norm(data.geom_xpos[self.feet, :2] - self.origins, axis=1).max(), positive))


def longest_run(mask):
    changes = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return int(max(changes[1::2] - changes[::2], default=0))


def measure(frames, flight, *, connected=False):
    """Score only the first continuous ground-to-flight sequence from settled standing."""
    required = MINIMUM | LINK_MINIMUM if connected else MINIMUM
    facts = dict.fromkeys(required, 0.)
    reasons = []
    if len(frames) < 2 or frames['step'][0] != STAND_TICKS:
        return dict(**facts, passed=False, reasons=['standing'], ordered_score=0.)
    body = flight['first_body_contact']
    if body is not None:
        frames = frames[frames['step'] < body]
    if len(frames) < 2:
        return dict(**facts, passed=False, reasons=['body_contact'], ordered_score=0.)
    left = frames['loads'][:, :2].sum(axis=1)
    right = frames['loads'][:, 2:].sum(axis=1)
    unsupported = (left <= CONTACT_THRESHOLD_N) & (right <= CONTACT_THRESHOLD_N)
    edges = np.flatnonzero(np.diff(np.r_[False, unsupported, False]))
    first_air = len(frames)
    for start, stop in zip(edges[::2], edges[1::2], strict=True):
        # A contact switch can produce a force-free tick with negligible gap.
        # A physically separate hop has measurable clearance across consecutive ticks.
        if longest_run(frames['sole_gap'][start:stop] > .001) >= 3:
            first_air = int(start)
            break
    continuous = bool(flight['confirmed'] and first_air < len(frames) and
                      frames['step'][first_air] == flight['takeoff_step'])
    if not continuous:
        reasons.append('first_upward_flight')
    # For unsuccessful candidates find the best actual recovery on the initial support interval.
    # This gives the optimizer a gradient even when a squat only returns to standing.
    grounded = frames[:first_air]
    if len(grounded) < 2:
        return dict(**facts, passed=False, reasons=['initial_ground_support'], ordered_score=0.)
    z = grounded['com_z']
    end = len(z) - 1
    if first_air == len(frames):
        end = int(np.argmax(z - np.minimum.accumulate(z)))
        if z[end] - min(z[:end + 1]) < .002:
            end = len(z) - 1
    bottom = int(np.argmin(z[:end + 1]))
    prep = grounded[:bottom + 1]
    push = grounded[bottom:end + 1]
    knee_flex = prep['knee'][-1] - prep['knee'][0]
    hip_flex = prep['hip'][0] - prep['hip'][-1]
    rise = float(z[end] - z[bottom])
    # Omit waiting at standing height from the denominator of the descent support fraction.
    moving = np.flatnonzero((prep['knee'] - prep['knee'][0]).min(axis=1) >= .10)
    start = int(moving[0]) if moving.size else 0
    full = grounded['loads'].min(axis=1) >= ZONE_BW * flight['mass_kg'] * 9.81
    first_third = np.flatnonzero(push['com_z'] >= z[bottom] + rise / 3.)
    third = bottom + (int(first_third[0]) if first_third.size else 0)
    bilateral = (left[:end + 1] > CONTACT_THRESHOLD_N) & (right[:end + 1] > CONTACT_THRESHOLD_N)
    simultaneous = ((push['hip_speed'].min(axis=1) >= .15) &
                    (push['knee_speed'].max(axis=1) <= -.35) &
                    (push['com_vz'] > 0.) & bilateral[bottom:])
    bearing = np.minimum(left[bottom:end+1], right[bottom:end+1]) >= .05 * flight['mass_kg'] * 9.81
    active = np.flatnonzero(simultaneous & bearing)
    last_extension_gap = (len(push)-1-int(active[-1]))*DT if active.size else None
    late = (simultaneous & bearing)[-80:]  # Last 160 ms, allowing a terminal ankle roll or tuck.
    changes = np.flatnonzero(np.diff(np.r_[False, late, False]))
    linked = max((b-a for a,b in zip(changes[::2], changes[1::2], strict=True)
                  if len(late)-b <= 50), default=0)
    # A continuous training signal for marginal terminal coordination. The final
    # decision always uses the checked consecutive physical frames above.
    signal = np.minimum.reduce([push['hip_speed'].min(axis=1)/.15, -push['knee_speed'].max(axis=1)/.35,
                                1.+push['com_vz']/.09, np.minimum(left[bottom:end+1], right[bottom:end+1]) /
                                (.05*flight['mass_kg']*9.81)])[-80:]
    terminal_signal = -10.
    if len(signal) >= 12:
        windows = np.lib.stride_tricks.sliding_window_view(signal, 12)[-51:]
        terminal_signal = float(np.max(np.min(windows, axis=1)))
    work = DT * push['positive_power_w'][bearing].sum(axis=0)
    share = float(sum(work[:2])/sum(work)) if sum(work) > 0. else 0.
    facts.update(late_extension_s=float(linked*DT), leg_work_share=share)
    total_load = push['loads'].sum(axis=1) / (flight['mass_kg'] * 9.81)
    pushing_up = (push['com_vz'] >= .035) & (push['com_z'] >= z[bottom] + .018)
    low_load = float(np.min(total_load[pushing_up])) if np.any(pushing_up) else 1.
    # Where a push has upward momentum but little remaining ground reaction, the
    # timing of leg retraction can determine whether both feet actually leave.
    smoothed_load = np.convolve(np.pad(total_load, (3, 3), mode='edge'), np.ones(7)/7, mode='valid')
    release_potential = np.clip(1.1 - smoothed_load, 0., 1.) * np.maximum(push['com_vz'], 0.)
    release_potential[~pushing_up] = 0.
    late = ((push['com_z'] >= z[bottom] + .025) &
            ((push['knee'][0] - push['knee']).min(axis=1) >= .20) &
            ((push['hip'] - push['hip'][0]).min(axis=1) >= .10))
    if np.any(late & (release_potential > 0.)):
        release_potential[~late] = 0.
    unload_index = int(np.argmax(release_potential))
    peak_index = int(np.argmax(push['com_vz']))
    attempt = dict(air_s=0., gap_m=0., vz=0., step=int(push['step'][unload_index]))
    for start_air, stop_air in zip(edges[::2], edges[1::2], strict=True):
        if not bottom < start_air <= min(first_air, end+1) or frames['com_vz'][start_air] <= 0:
            continue
        span = frames[start_air:stop_air]
        if (len(span)*DT, max(span['sole_gap'])) > (attempt['air_s'], attempt['gap_m']):
            attempt = dict(air_s=len(span)*DT, gap_m=float(max(span['sole_gap'])),
                           vz=float(span['com_vz'][0]), step=int(span['step'][0]))
    facts.update(com_drop=float(z[0] - z[bottom]), hip_flex=float(min(hip_flex)),
                 knee_flex=float(min(knee_flex)), descent_whole_foot=float(np.mean(full[start:bottom + 1])),
                 bottom_whole_foot=float(np.mean(full[max(0, bottom-10):min(end+1, bottom+11)])),
                 early_push_whole_foot=float(np.mean(full[bottom:third+1])), push_rise=rise,
                 hip_extension=float(min(push['hip'][-1] - push['hip'][0])),
                 knee_extension=float(min(push['knee'][0] - push['knee'][-1])),
                 coordinated_extension_s=DT * longest_run(simultaneous))
    reasons.extend(key for key, threshold in required.items() if facts[key] < threshold)
    if not np.all(bilateral[:bottom+1]):
        reasons.append('bilateral_descent')
    tilt = float(max(grounded['tilt'][:end+1]))
    drift = float(max(grounded['foot_drift'][:end+1]))
    if tilt > .42 or drift > .060:
        reasons.append('upright_stationary_support')
    dips = np.maximum.accumulate(push['com_z']) - push['com_z']
    dip_end = int(np.argmax(dips))
    dip_start = int(np.argmax(push['com_z'][:dip_end+1]))
    reversal = float(dips[dip_end])
    if reversal > .007:
        reasons.append('second_dip')
    passed = not reasons
    ratios = [min(1., max(0., facts[k] / v)) for k, v in required.items()]
    return dict(**facts, passed=passed, reasons=reasons, ordered_score=float(np.mean(ratios)),
                bottom_step=int(grounded['step'][bottom]), last_support_step=int(grounded['step'][end]),
                push_duration_s=(end-bottom)*DT, max_ground_tilt_rad=tilt, max_foot_drift_m=drift,
                push_reversal_m=reversal, bottom_loads_n=grounded['loads'][bottom].tolist(),
                reversal_steps=[int(push['step'][i]) for i in (dip_start, dip_end)],
                pelvis_drop_m=float(prep['pelvis_z'][0] - prep['pelvis_z'][-1]),
                 min_upward_load_bw=low_load,
                 positive_work_hip_knee_ankle_j=work.tolist(),
                 terminal_signal=terminal_signal,
                 last_loaded_extension_to_release_s=last_extension_gap,
                 peak_push_step=int(push['step'][peak_index]), unload_step=int(push['step'][unload_index]),
                 upward_unload=float(release_potential[unload_index]), release_attempt=attempt,
                peak_push_speed_m_s=float(max(push['com_vz'])),
                apex_vs_standing_m=(float(flight['apex_com_z_m'] - z[0]) if continuous else None))


def replay(weights, seed, *, trace_path=None, connected=False):
    recorder = Recorder()
    flight = rollout(JumpActor.from_weights(weights), seed, recorder)
    frames = np.array(recorder.frames, dtype=FRAME)
    technique = measure(frames, flight, connected=connected)
    if trace_path is not None:
        with trace_path.open('xb') as stream:
            np.savez_compressed(stream, frames=frames)
    return dict(seed=seed, linked_criteria=connected, technique=technique, flight=flight,
                target_passed=technique['passed'] and flight['clearance_m'] >= TARGET_M)
