"""Run the archived stand-then-stop diagnostic on both declared surfaces."""
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT), str(HERE.parent / 'continuous-DCfjwN8V')]
import stop_trials
from simulation.motion_env import MotionEnv
from simulation.terrains.catalog import TerrainSpec


def surface_env(episode, *, friction):
    env = MotionEnv(episode, TerrainSpec(friction=friction))
    coefficients = {
        float(contact.friction[0]) for contact in env.data.contact
        if contact.efc_address >= 0 and env.robot.floor in contact.geom
        and any(int(geom) in env.robot.foot_geoms for geom in contact.geom)
    }
    if coefficients != {friction}:
        raise ValueError(f'expected a loaded sole at friction {friction}, observed {coefficients}')
    return env


def surface_trial(task):
    actor, seed, decisions, friction = task
    # Reuse the historical timing and command sequence with a real terrain-specific scene.
    with patch.object(stop_trials, 'MotionEnv', partial(surface_env, friction=friction)):
        row = stop_trials.probe((actor, seed, decisions))
    row['passed'] = (row['failure'] is None and row['submitted'] and row['steps'] == 10 * decisions + 2000
                     and all(row['final_contact'].values()) and row['final_height_m'] >= .69)
    return dict(friction=friction, **row)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    frozen = json.loads((HERE / 'qs-a-frozen.json').read_text())
    actor = ROOT / frozen['actor']
    plan = frozen['supplemental_stop_probe']
    if digest(actor) != frozen['actor_sha256']:
        raise ValueError('frozen actor checksum mismatch')
    jobs = [(actor, seed, round(t / .02), friction)
            for friction in plan['friction'] for seed in plan['seeds'] for t in plan['request_times_s']]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(surface_trial, jobs))
    if digest(actor) != frozen['actor_sha256']:
        raise ValueError('frozen actor changed during stop trials')
    with (HERE / 'qs-a-stops.json').open('x') as output:
        json.dump(dict(actor_sha256=frozen['actor_sha256'], probe_sha256=digest(Path(stop_trials.__file__)),
                       source_sha256=digest(Path(__file__)), trials=rows), output, indent=2)
        output.write('\n')


if __name__ == '__main__':
    main()
