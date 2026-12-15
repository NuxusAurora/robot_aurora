"""Rebuild the three-arm cost table from physics evidence, or run common post-freeze confirmation."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from core.cerebellum.protocol import POLICY_PERIOD
from core.evaluator.slope_memory import accepted_first, qualify, suite
from core.evaluator.slope_transfer import reasons, verified_flat
from core.locomotion.residual_footsteps import SHAPE, base_id, cycle_length, timed_checkpoint
from core.memory.missions import write_json
from core.memory.registry import sha256
from evolution.experiments.slope_memory import (ARMS, GENERATIONS, SEEDS, historical_sensitivity,
                                                movement_rank, proposals)
from scripts.trace_slope_support import COLUMNS, summarize


def read(path):
    return json.loads(path.read_bytes())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def evidence(folder, model, cases):
    decision = read(folder/'decision.json')
    rows = read(folder/'trials.json')
    check(sha256(model) == decision['sha256'] and sha256(folder/'trials.json') == decision['trials_sha256'],
          'qualification evidence digest')
    items = [dict(case=c, reasons=reasons(r, c)) for r,c in zip(rows, cases, strict=True)]
    check(items == decision['cases'] and decision['passed'] == all(not i['reasons'] for i in items),
          'qualification verdict')
    check(decision['ticks'] == sum(r['completed_ticks'] for r in rows), 'qualification cost')
    return decision


def counts(decision):
    result = {}
    for item in decision['cases']:
        key = str(item['case']['degrees'])
        result[key] = result.get(key, 0) + int(not item['reasons'])
    return result


def trace_summary():
    replay = read(HERE/'diagnosis/trace.json')
    check(replay['candidate_sha256'] == accepted_first(verified_flat())[1], 'diagnostic parent')
    result = []
    for run in replay['runs']:
        case, row = run['case'], run['trial']
        check(reasons(row, case) == run['reasons'], 'diagnostic verdict')
        with np.load(HERE/'diagnosis'/run['file'], allow_pickle=False) as raw:
            check(raw['columns'].tolist() == list(COLUMNS), 'trace schema')
            samples = raw['samples']
        events = summarize(samples)
        check(events == run['support'], 'recorded threshold crossings')
        for i, event in enumerate(events):
            block = samples[samples[:,0] == event['step']]
            check(len(block) == row['phases'][i]['end_tick'] - row['phases'][i]['start_tick'], 'trace clock')
            check(abs(event['peak_mm'] - 1000*row['phases'][i]['support_drift_m']) < 1.e-7, 'drift peak')
            loaded = (block[:,5] > 1.) & (block[:,6] > 1.)
            phase = block[:,2]
            displacement = 1000*np.hypot(block[:,3], block[:,4])
            result.append(dict(degrees=case['degrees'], first=case['first'], step=event['step'],
                               peak_mm=event['peak_mm'], first_2mm=event['first_2mm']['phase'],
                               first_15mm=event['first_15mm'] and event['first_15mm']['phase'],
                               both_loaded_fraction=float(loaded.mean()),
                               median_contact_uphill_mm_s=float(1000*np.median(block[loaded,13])),
                               mean_contact_cross_mm_s=float(1000*np.mean(block[loaded,14])),
                               drift_mm_at_5pct=np.interp(np.linspace(0,1,21),phase,displacement,left=0.).tolist()))
    return result


def confirm(directory):
    directory.mkdir(parents=True, exist_ok=False)
    root = HERE/'paired'
    results = read(root/'results.json')
    blobs = verified_flat()
    cases = read(HERE/'common-confirmation.json')['cases']
    with ProcessPoolExecutor(10, mp_context=multiprocessing.get_context('spawn'),
                             initializer=torch.set_num_threads, initargs=(1,)) as pool, ThreadPoolExecutor(6) as feed:
        jobs, ablated, mapping = [], {}, {}
        for r in results:
            name = f"{r['seed']}-{r['arm']}"
            path = root/name/r['frozen']
            check(sha256(path) == r['sha256'], 'post-freeze candidate')
            jobs.append(feed.submit(qualify, pool, blobs, path, directory/name, cases))
            fixed_time = read(path) | dict(shortening=0.)
            key = hashlib.sha256(json.dumps(fixed_time, sort_keys=True).encode()).hexdigest()
            mapping[name] = key
            if key not in ablated:
                folder = directory/'timing-ablation'/key
                folder.mkdir(parents=True)
                write_json(folder/'gait.json', fixed_time)
                ablated[key] = folder
        write_json(directory/'ablation-map.json', mapping)
        for folder in ablated.values():
            jobs.append(feed.submit(qualify, pool, blobs, folder/'gait.json', folder/'qualification', cases))
        for job in jobs:
            job.result()


def verify():
    root = HERE/'paired'
    protocol = read(root/'protocol.json')
    with ZipFile(HERE/'sources.zip') as archive:
        for name, digest in protocol['source_sha256'].items():
            check(hashlib.sha256(archive.read(name)).hexdigest() == digest, f'source {name}')
    blobs = verified_flat()
    first, digest = accepted_first(blobs)
    memory, history = historical_sensitivity()
    check(protocol['history'] == history and np.array_equal(protocol['sensitivity'], memory), 'first-slope data')
    check(protocol['first_sha256'] == digest and protocol['flat_id'] == base_id(blobs), 'parent')
    results = read(root/'results.json')
    check([(r['seed'],r['arm']) for r in results] == [(seed,arm) for seed in SEEDS for arm in ARMS], 'complete study')
    common = read(HERE/'common-confirmation.json')['cases']
    ablations = read(HERE/'confirmation/ablation-map.json')
    summary = []
    for r in results:
        seed, arm = r['seed'], r['arm']
        name = f'{seed}-{arm}'
        folder = root/name
        check(r == read(folder/'result.json'), 'arm ledger')
        replica = SEEDS.index(seed)
        prior = memory if arm == 'experience' else np.zeros(SHAPE[0])
        init = timed_checkpoint(np.zeros(SHAPE) if arm == 'flat' else first['weights'], base_id(blobs), 0.)
        start = read(folder/'start.json')
        check(start['gait'] == init and start['memory'] == prior.tolist(), 'assigned experience')
        check(start['slope_parent'] == (None if arm == 'flat' else digest), 'starting skill')
        center, best = init, None
        ticks = n = 0
        screened = set()
        for generation, log in enumerate(sorted(folder.glob('round-*.json'))):
            check(generation <= GENERATIONS and log.name == f'round-{generation:02}.json', 'generations')
            batch = read(log)
            probes, monitor = batch['probes'], batch['monitor']
            expected = proposals(center, prior, seed, generation) if generation else [init]
            check(expected == [p['gait'] for p in probes], 'matched random proposals')
            for obs in probes + ([monitor] if monitor else []):
                row, case, gait = obs['row'], obs['case'], obs['gait']
                np.testing.assert_allclose(movement_rank(row, case), obs['rank'], atol=1.e-9)
                check(case['degrees'] == 2. and case['seed'] == 6410000 + 2*seed + int(case['steps'] == 10),
                      'training reset')
                for p, rise in zip(row['phases'], row['ground_inputs_m'], strict=True):
                    if 'end_tick' in p:
                        check(p['end_tick']-p['start_tick'] == cycle_length(gait['shortening'],rise)*POLICY_PERIOD,
                              'applied gait timing')
                ticks += row['completed_ticks']
                n += 1
                screened.add(json.dumps(gait, sort_keys=True))
            eligible = [i for i,p in enumerate(probes) if p['rank'][0]]
            chosen = max(eligible,key=lambda i:probes[i]['rank']) if eligible else None
            check((chosen is None) == (monitor is None), 'training ten-step selection')
            if monitor:
                check(monitor['gait'] == probes[chosen]['gait'], 'training ten-step checkpoint')
            for i, p in enumerate(probes):
                full = monitor if i == chosen else None
                rank = (p['rank'][0], bool(full and full['rank'][0]), tuple(full['rank']) if full else (), tuple(p['rank']))
                if best is None or rank > best:
                    center, best = p['gait'], rank
            check(ticks == batch['train_ticks'] and n == batch['train_trials'], 'batch cost')
        check(ticks == r['train_ticks'] and n == r['train_trials'], 'total training cost')
        eval_ticks = 0
        passed = []
        known = set()
        for idx in range(r['submissions']):
            file = folder/f'frozen-{idx}.json'
            key = json.dumps(read(file), sort_keys=True)
            check(key in screened and key not in known, 'submitted checkpoint')
            known.add(key)
            decision = evidence(folder/f'qualification-{idx}', file, suite(replica,idx))
            eval_ticks += decision['ticks']
            if decision['passed']:
                passed.append(file.name)
        check(passed == ([r['frozen']] if r['reached'] else []), 'independent gate')
        check(eval_ticks == r['qualification_ticks'] and r['ticks_to_qualified'] ==
              (eval_ticks + ticks if passed else None), 'cost to first qualification')
        model = folder/r['frozen']
        idx = int(model.stem.split('-')[1])
        last = read(folder/f'qualification-{idx}/decision.json')
        check(r['final_decision'] == last and r['sha256'] == sha256(model), 'selected candidate')
        unseen = evidence(folder/'unseen', model, suite(replica,0,generalization=True))
        common_decision = evidence(HERE/'confirmation'/name,model,common)
        control = HERE/'confirmation/timing-ablation'/ablations[name]
        check(read(control/'gait.json') == (read(model) | dict(shortening=0.)), 'timing ablation weights')
        fixed_time = evidence(control/'qualification',control/'gait.json',common)
        common_rows = read(HERE/'confirmation'/name/'trials.json')
        gait = read(model)
        durations = [(p['end_tick']-p['start_tick'])*.002 for row in common_rows for p in row['phases']
                     if 'end_tick' in p]
        summary.append(dict(seed=seed, arm=arm, trained=n, training_ticks=ticks, qualification_ticks=eval_ticks,
                            cost=r['ticks_to_qualified'], passed=counts(last), unseen=counts(unseen),
                            common_2deg=counts(common_decision)['2.0'], original_timing=counts(fixed_time)['2.0'],
                            peak_drift_mm=[round(1000*max(p['support_drift_m'] for p in row['phases']),3)
                                           if row['phases'] else None for row in common_rows],
                            target_step_s=round(float(np.mean(durations)),3) if durations else None,
                            first_residual_unchanged=gait['residual']['weights']==first['weights'],
                            shortening=gait['shortening'],
                            model_sha256=r['sha256']))
    return dict(study=summary, diagnosis=trace_summary())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--confirm', type=Path, metavar='NEW_DIRECTORY')
    args = parser.parse_args()
    if args.confirm:
        confirm(args.confirm)
    else:
        print(json.dumps(verify(), indent=2))
