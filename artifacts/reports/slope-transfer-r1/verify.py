"""Recompute the archived decisions and costs, without retraining or writing any files."""
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from core.evaluator.slope_transfer import cases, reasons, verified_flat
from core.locomotion.residual_footsteps import base_id
from core.memory.registry import sha256
from evolution.experiments.slope_transfer import fitness


def read(path):
    return json.loads(path.read_bytes())


def check(value, message):
    if not value:
        raise ValueError(message)


def evaluation(directory, model, stage):
    decision = read(directory / 'decision.json')
    check(decision['stage'] == stage and decision['candidate_sha256'] == sha256(model), 'frozen evaluation')
    check(decision['trials_sha256'] == sha256(directory / 'trials.json'), 'qualification evidence')
    rows = read(directory / 'trials.json')
    counts, drift = {}, {}
    for row, case, outcome in zip(rows, cases(stage), decision['decisions'], strict=True):
        errors = reasons(row, case)
        check(outcome == dict(case=case, reasons=errors), 'independent verdict')
        key = str(case['degrees'])
        counts[key] = counts.get(key, 0) + int(not errors)
        if case['degrees'] == 2. and row['phases']:
            drift[case['first']] = round(1000 * max(p['support_drift_m'] for p in row['phases']), 2)
    check(decision['passed'] == all(not d['reasons'] for d in decision['decisions']), 'qualification')
    check(decision['physics_ticks'] == sum(row['completed_ticks'] for row in rows), 'evaluation cost')
    return dict(evaluation_ticks=decision['physics_ticks'], passed_per_two=counts,
                second_slope_peak_support_drift_mm=drift)


def verify():
    root = HERE / 'paired'
    protocol = read(root / 'protocol.json')
    check(base_id(verified_flat()) == protocol['base_id'], 'flat parent')
    with ZipFile(HERE / 'experiment-sources.zip') as archive:
        for name, digest in protocol['sources'].items():
            check(hashlib.sha256(archive.read(name)).hexdigest() == digest, name)
    result = read(root / 'results.json')
    summary = {}
    for arm in ('first', 'inherited', 'flat_start'):
        folder = root / arm
        parent = root / ('first/candidate.json' if arm == 'inherited' else 'flat.json')
        frozen = read(folder / 'candidate.json')
        check(frozen['parent_sha256'] == sha256(parent) and frozen['base_id'] == protocol['base_id'], 'lineage')
        initial = read(folder / 'generation-00.json')['screens'][0]['candidate']
        check(initial['weights'] == read(parent)['weights'] and initial['base_id'] == frozen['base_id'],
              'actual starting weights')
        training = read(folder / 'training.json')
        ticks = trials = 0
        for generation in sorted(folder.glob('generation-*.json')):
            record = read(generation)
            for run in [*record['screens'], *record['ten_step_trials'].values()]:
                row, case = run['trial'], run['case']
                check(fitness(row, case) == (run['passed'], run['score']), 'training score')
                check(reasons(row, case) == run['reasons'], 'screening verdict')
                ticks += row['completed_ticks']
                trials += 1
            check(record['cumulative_ticks'] == ticks, 'batch cost')
        check((ticks, trials) == (training['physics_ticks'], training['trials']), 'training cost')
        check(training == result[arm]['training'], 'reported training result')
        directory = folder / 'evaluation'
        check(read(directory / 'decision.json') == result[arm]['decision'], 'reported evaluation')
        details = evaluation(directory, folder / 'candidate.json', 'first' if arm == 'first' else 'final')
        summary[arm] = dict(training_trials=trials, training_ticks=ticks, ticks_to_target=training['ticks_to_target'],
                            **details)
    for name, file in [('flat', 'flat.json'), ('first', 'first/candidate.json')]:
        summary['reference_' + name] = evaluation(HERE / 'references' / name, root / file, 'final')
    return summary


if __name__ == '__main__':
    print(json.dumps(verify(), ensure_ascii=False, indent=2))
