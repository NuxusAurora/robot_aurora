"""Screen frozen checkpoints on development seeds and record the next independent evaluation input."""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from margin_probe import HERE, SpeedObserver
from paired_stops import ROOT, digest
from scripts import evaluate_motion


def load(path):
    return json.loads(path.read_bytes())


def save(path, data):
    with path.open('x') as out:
        json.dump(data, out, indent=2)
        out.write('\n')


def check_seeds(rows, bounds):
    if [r['seed'] for r in rows] != list(range(bounds[0], bounds[1] + 1)):
        raise ValueError('trials do not match the declared ordered seed block')


def screen(family):
    plan = load(HERE / f'{family}-plan.json')
    directory = ROOT / 'evolution/candidates' / HERE.name / family
    scores = []
    for update in plan['fit']['updates']:
        actor = directory / f'update-{update}' / 'actor.pt'
        metrics = load(actor.parent / 'metrics.json')
        trials = HERE / f'{family}-dev-{update}.json'
        rows = load(trials)
        check_seeds(rows, plan['development'])
        if digest(actor) != metrics['actor_sha256']:
            raise ValueError('checkpoint checksum mismatch')
        scores.append(dict(update=update, passed=sum(r['passed'] for r in rows),
                           completed=sum(r['steps'] == 15000 for r in rows),
                           validation_mse=metrics['validation_weighted_mse'],
                           actor=str(actor.relative_to(ROOT)), actor_sha256=metrics['actor_sha256'],
                           development_report=trials.name, report_sha256=digest(trials)))
    best = max(scores, key=lambda r: (r['passed'], r['completed'], -r['validation_mse']))
    bounds = plan.get('screen', plan.get('screening'))
    output = HERE / f'{family}-screen.json'
    subprocess.run([sys.executable, HERE / 'sample.py', ROOT / best['actor'], str(bounds[0]),
                    str(bounds[1] - bounds[0] + 1), output, '--workers', '6'], check=True)
    rows = load(output)
    check_seeds(rows, bounds)
    if digest(ROOT / best['actor']) != best['actor_sha256']:
        raise ValueError('selected checkpoint changed during screening')
    save(HERE / f'{family}-selection.json', dict(selected=best, scores=scores, screening_report=output.name,
         screening_sha256=digest(output), screening_passed=sum(r['passed'] for r in rows), screening_trials=len(rows)))


def measured_trial(job):
    actor, seed = job
    terrain = evaluate_motion.LOW_FRICTION_TERRAIN
    env = SpeedObserver('neural-speed-probe', terrain)
    with patch.object(evaluate_motion, 'MotionEnv', return_value=env):
        row = evaluate_motion.trial((actor, seed, 'feedback-v3'), terrain=terrain)
    return dict(row, peak_speed_rad_s=env.peak_speed, peak_joint=env.peak_joint, peak_step=env.peak_step)


def freeze():
    plan = load(HERE / 'finalist-plan.json')
    first, last = plan['paired_screening_seeds']
    eligible = []
    for family in plan['families']:
        selection = load(HERE / f'{family}-selection.json')
        screen_path = HERE / selection['screening_report']
        if digest(screen_path) != selection['screening_sha256']:
            raise ValueError('screening report checksum mismatch')
        screen_rows = load(screen_path)
        family_plan = load(HERE / f'{family}-plan.json')
        check_seeds(screen_rows, family_plan.get('screen', family_plan.get('screening')))
        if not all(r['passed'] for r in screen_rows):
            continue
        model = selection['selected']
        actor = ROOT / model['actor']
        if digest(actor) != model['actor_sha256']:
            raise ValueError('selected checkpoint checksum mismatch')
        with ProcessPoolExecutor(max_workers=6) as pool:
            rows = list(pool.map(measured_trial, [(actor, seed) for seed in range(first, last + 1)]))
        check_seeds(rows, [first, last])
        path = HERE / f'{family}-paired-screen.json'
        save(path, rows)
        if digest(actor) != model['actor_sha256']:
            raise ValueError('selected checkpoint changed during paired screening')
        if all(r['passed'] for r in rows):
            eligible.append(dict(model, family=family, peak_speed_rad_s=max(r['peak_speed_rad_s'] for r in rows),
                                 paired_screen=path.name, paired_screen_sha256=digest(path)))
    if not eligible:
        raise ValueError('no checkpoint passed all screening trials')
    winner = min(eligible, key=lambda row: row['peak_speed_rad_s'])
    save(HERE / 'final-frozen.json', dict(winner, frozen_at_utc=datetime.now(timezone.utc).isoformat(),
         attempt_index=plan['attempt_index'], eligible=eligible, plan_sha256=digest(HERE / 'finalist-plan.json'),
         evaluator_sha256=digest(Path(evaluate_motion.__file__)), selector_sha256=digest(Path(__file__))))
    print(winner['actor'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('margin', 'rate', 'freeze'))
    operation = parser.parse_args().operation
    if operation == 'freeze':
        freeze()
    else:
        screen(operation)
