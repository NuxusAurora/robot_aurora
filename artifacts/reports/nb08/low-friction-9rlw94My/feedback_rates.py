"""Offline teacher comparison and distillation with reduced sagittal rate feedback."""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from unittest.mock import patch

import numpy as np

import fit
import quasistatic
from margin_probe import SpeedObserver, ranking
from quasistatic import HERE, ROOT, TerrainSpec
from scripts.train_counterfactual_phase import digest, offline_labels


def rate_labels(obs, frames, actions, pelvis, *, linear, pitch):
    adjusted = obs.copy()
    desired = (pelvis[frames + 1, 0] - pelvis[frames, 0]) / .02
    adjusted[:, 7] = desired + linear * (obs[:, 7] - desired)
    adjusted[:, 5] *= pitch
    return offline_labels(adjusted, frames, actions, pelvis)


def collect_trial(task):
    path, parameters, rates, seed, directory = task
    env = SpeedObserver('offline-feedback-rate-trial', TerrainSpec(friction=.4))
    labels = partial(rate_labels, linear=rates[0], pitch=rates[1])
    with (patch.object(quasistatic, 'ObservedEnv', return_value=env),
          patch.object(quasistatic, 'offline_labels', labels)):
        row = quasistatic.rollout((path, parameters, seed, directory))
    return dict(row, rates=rates, peak_speed_rad_s=env.peak_speed, peak_joint=env.peak_joint, peak_step=env.peak_step)


def compare(plan):
    jobs = [(HERE / plan['reference'], plan['parameters'], rates, seed, None)
            for rates in plan['rates'] for seed in plan['training_probe_seeds']]
    with ProcessPoolExecutor(max_workers=6) as pool, (HERE / 'rate-probes.jsonl').open('x') as out:
        rows = []
        for row in pool.map(collect_trial, jobs):
            rows.append(row)
            print(json.dumps(row), file=out, flush=True)
    groups = [[r for r in rows if r['rates'] == rates] for rates in plan['rates']]
    best = max(groups, key=ranking)
    baseline = next(group for group in groups if group[0]['rates'] == [1., 1.])
    improvement = ranking(best)[1] - ranking(baseline)[1]
    choice = dict(rates=best[0]['rates'], reduction_rad_s=improvement,
                  use=all(r['passed'] and r['clipped_reference_frames'] == 0 for r in best) and improvement >= .20)
    with (HERE / 'rate-choice.json').open('x') as out:
        json.dump(choice, out, indent=2)
    for group in groups:
        print(group[0]['rates'], ranking(group), flush=True)


def collect(plan, rates):
    ref = HERE / plan['reference']
    parameters = plan['parameters']
    directory = HERE / 'rate-demo'
    actions, pelvis, clipped = quasistatic.targets(ref, *parameters)
    if clipped:
        raise ValueError('selected trajectory clips training targets')
    directory.mkdir()
    with (directory / 'reference.npz').open('xb') as out:
        np.savez(out, actions=actions, pelvis=pelvis)
    first, last = plan['collection']
    jobs = [(ref, parameters, rates, seed, directory) for seed in range(first, last + 1)]
    with ProcessPoolExecutor(max_workers=6) as pool, (HERE / 'rate-teacher.jsonl').open('x') as out:
        for row in pool.map(collect_trial, jobs):
            print(json.dumps(row), file=out, flush=True)


def train(plan, rates):
    data = HERE / 'rate-demo'
    parent = ROOT / json.loads((HERE / 'qs-a-frozen.json').read_text())['actor']
    output = ROOT / 'evolution/candidates' / HERE.name / 'rate'
    options = plan['fit']
    argv = [str(fit.__file__), str(data / 'reference.npz'), str(data), str(parent), str(output),
            '--lr', str(options['learning_rate']), '--seed', str(options['seed']),
            '--updates', *map(str, options['updates'])]
    # The fitter sees raw observations. Both its verification and augmented labels use the chosen teacher.
    with (patch.object(fit, 'offline_labels', partial(rate_labels, linear=rates[0], pitch=rates[1])),
          patch.object(sys, 'argv', argv)):
        fit.main()
    with (output / 'teacher.json').open('x') as out:
        json.dump(dict(rates=rates, source_sha256=digest(HERE / 'feedback_rates.py'),
                       plan_sha256=digest(HERE / 'rate-plan.json')), out, indent=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('compare', 'collect', 'train'))
    operation = parser.parse_args().operation
    plan = json.loads((HERE / 'rate-plan.json').read_text())
    if operation == 'compare':
        compare(plan)
    else:
        choice = json.loads((HERE / 'rate-choice.json').read_text())
        if not choice['use']:
            parser.exit(message='selection criterion was not reached\n')
        (collect if operation == 'collect' else train)(plan, choice['rates'])
