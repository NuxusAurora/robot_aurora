"""Trace a frozen gait's support-foot movement and contact loading on a measured incline."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import sys

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from core.evaluator.slope_transfer import angles, reasons, verified_flat
from core.locomotion.footsteps import DECISIONS
from core.cerebellum.protocol import POLICY_PERIOD
from core.locomotion.residual_footsteps import STRIDE, load_pair
from core.memory.missions import write_json
from simulation.walking import walk


COLUMNS = ('step', 'tick', 'phase', 'dx_m', 'dy_m', 'heel_n', 'forefoot_n', 'swing_n',
           'support_pitch_rad', 'support_roll_rad', 'support_yaw_rad', 'pelvis_vx_m_s',
           'pelvis_vy_m_s', 'contact_v_uphill_m_s', 'contact_v_cross_m_s')


class SoleTrace:
    def __init__(self):
        self.rows = []

    def observe(self, env, measure):
        ids = measure.geoms[measure.support]
        body = env.model.geom_bodyid[ids[0]]
        dx, dy = measure.xy(env, measure.support) - measure.anchor
        rotation = env.data.xmat[body].reshape(3, 3)
        twist = np.zeros(6)
        mujoco.mj_objectVelocity(env.model, env.data, mujoco.mjtObj.mjOBJ_XBODY, body, twist, 0)
        normal = np.array(env.last_verified_sample.state.terrain_normal)
        tangent = np.array([normal[2], 0., -normal[0]])
        loads = np.zeros(2)
        speeds = np.zeros(2)
        wrench = np.empty(6)
        for i, contact in enumerate(env.data.contact):
            a, b = map(int, contact.geom)
            geom = b if a == env.robot.floor else a if b == env.robot.floor else -1
            if geom not in ids or contact.efc_address < 0:
                continue
            mujoco.mj_contactForce(env.model, env.data, i, wrench)
            force = max(0., wrench[0])
            loads[int(env.model.geom_pos[geom, 0] > 0)] += force
            point_v = twist[3:] + np.cross(twist[:3], contact.pos - env.data.xpos[body])
            speeds += force * np.array([point_v @ tangent, point_v[1]])
        speeds /= max(1.e-9, loads.sum())
        phase = (env.steps - measure.current['start_tick']) / (DECISIONS * POLICY_PERIOD)
        s = env.last_verified_sample
        self.rows.append((len(measure.phases), env.steps, phase, dx, dy, *loads,
                          getattr(s.foot_normal_force_n, measure.side),
                          math.asin(np.clip(-rotation[2, 0], -1., 1.)),
                          math.atan2(rotation[2, 1], rotation[2, 2]),
                          math.atan2(rotation[1, 0], rotation[0, 0]), *s.state.linear_velocity[:2], *speeds))


def summarize(matrix):
    events = []
    for step in np.unique(matrix[:, 0]):
        block = matrix[matrix[:, 0] == step]
        distance = np.hypot(block[:, 3], block[:, 4])
        def at(index):
            return dict(zip(COLUMNS, block[index].tolist()))
        def first_over(limit):
            indices = np.flatnonzero(distance > limit)
            return at(indices[0]) if len(indices) else None
        events.append(dict(step=int(step), first_2mm=first_over(.002), first_15mm=first_over(.015),
                           peak=at(np.argmax(distance)), peak_mm=float(distance.max() * 1000)))
    return events


def trace_case(blobs, candidate, output, case):
    trace = SoleTrace()
    row = walk(load_pair(blobs, candidate), case['steps'], case['first'], STRIDE, surface='slope',
               slope_deg=case['degrees'], seed=case['seed'], angles=angles(case['seed']), on_motion_tick=trace.observe)
    if row['failure_type'] == 'runtime' or row['interrupted']:
        raise RuntimeError(row['failure'] or 'trace interrupted')
    matrix = np.asarray(trace.rows)
    name = f"{case['degrees']:g}deg-{case['first']}"
    with (output / f'{name}.npz').open('xb') as stream:
        np.savez_compressed(stream, columns=COLUMNS, samples=matrix)
    summary = summarize(matrix)
    for event, phase in zip(summary, row['phases'], strict=True):
        if abs(event['peak_mm'] / 1000 - phase['support_drift_m']) > 1.e-9:
            raise ValueError('support trace and walking evaluator disagree')
    return dict(case=case, reasons=reasons(row, case), trial=row, support=summary, file=f'{name}.npz')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    source = ROOT / 'artifacts/reports/slope-transfer-r1/paired/first'
    raw = (source / 'candidate.json').read_bytes()
    decision = json.loads((source / 'evaluation/decision.json').read_bytes())
    digest = hashlib.sha256(raw).hexdigest()
    if not decision['passed'] or decision['candidate_sha256'] != digest:
        raise ValueError('trace needs the independently accepted first skill')
    args.output.mkdir(parents=True, exist_ok=False)
    suite = [dict(degrees=deg, first=side, steps=2, seed=419137)
             for deg in (1., 2.) for side in ('left', 'right')]
    with ProcessPoolExecutor(4, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        runs = list(pool.map(partial(trace_case, verified_flat(), json.loads(raw), args.output), suite))
    write_json(args.output / 'trace.json', dict(candidate_sha256=digest, runs=runs))


if __name__ == '__main__':
    main()
