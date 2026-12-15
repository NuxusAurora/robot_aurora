"""Fit isolated phase-network candidates for a whole-foot squat, extension and flight."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np

from squat_metrics import DT, JumpActor, LINK_MINIMUM, MINIMUM, PARENT, PARENT_SHA, STAND_TICKS, replay
from core.locomotion.protocol import SCALE
from core.memory.missions import write_json
from core.memory.registry import sha256
from simulation.jump import PhaseJumpActor, trial
from reachable_reference import refit

GRID = PhaseJumpActor.CENTERS * 2.
TRAIN = 26033
DEVELOPMENT = (26413, 26713)
HOLDOUT = (27103, 27239, 27337, 27427, 27527, 27617, 27733, 27823)
OBJECTIVES = ('technique', 'impulse', 'flight')


def template(rng, *, nominal=False):
    """Offline reference in radians, projected onto the existing RBF output layer."""
    dip = rng.uniform(.82, 1.02)
    squat = np.array([-rng.uniform(.39, .51), rng.uniform(.77, .83), -rng.uniform(.397, .446)])
    if nominal:
        dip, squat = .88, np.array([-.43, .8, -.42])
    hold = rng.uniform(0., .10)
    duration = rng.uniform(.30, .60)
    lift = np.array([rng.uniform(.24, .70), -rng.uniform(.36, .90), rng.uniform(.14, .72)])
    retract = np.array([-rng.uniform(.08, .55), rng.uniform(.15, .80), -rng.uniform(.08, .75)])
    w = np.zeros(PhaseJumpActor.SHAPE)
    for j in range(3):
        start = dip + hold + rng.uniform(-.065, .065)
        end = start + duration + rng.uniform(-.07, .07)
        mid = start + (end - start) * rng.uniform(.25, .68)
        times = [0., .025, start - max(.08, hold), start, mid, end, end + .12, end + .30]
        positions = [0., 0., squat[j], squat[j], squat[j] + lift[j] * rng.uniform(.1, .90),
                     squat[j] + lift[j], squat[j] + lift[j] + retract[j], squat[j] * .6]
        w[j, :len(GRID)] = np.interp(GRID, times, positions) / SCALE[[0, 3, 4][j]]
    return w


def late_push_template(rng):
    """Keep the heel down through part of extension before the final ankle drive."""
    w = np.zeros(PhaseJumpActor.SHAPE)
    squat_time = rng.uniform(.86, .98)
    turn = squat_time + rng.uniform(.015, .09)
    knee = rng.uniform(.775, .815)
    squat = np.array([-rng.uniform(.404, .495), knee, -rng.uniform(.401, .433)])
    remaining = rng.uniform(.40, .63)
    extended = squat * remaining + rng.uniform([-.017, 0., -.019], [.017, 0., .019])
    drive = turn + (knee - extended[1])/rng.uniform(.81, 1.03)
    # Small joint-specific offsets in the terminal drive and the subsequent tuck.
    duration = rng.uniform(.075, .21)
    ankle_drive = rng.choice([-1., 1.]) * rng.uniform(.20, .70)
    push = np.array([rng.uniform(-.24,.58), rng.uniform(-.62,.04), ankle_drive])
    tuck = np.array([rng.uniform(-.48,.24), rng.uniform(.25,.76), -ankle_drive*rng.uniform(.55,1.6)])
    for j in range(3):
        start = drive + rng.uniform(-.055,.055)
        end = start + duration + rng.uniform(-.042,.042)
        times = [0., .025, squat_time, turn, start, start+.012, end, end+.015, end+.18]
        positions = [0., 0., squat[j], squat[j], extended[j], extended[j]+push[j], extended[j]+push[j],
                     extended[j]+tuck[j], extended[j]+tuck[j]]
        w[j, :len(GRID)] = np.interp(GRID, times, positions) / SCALE[[0, 3, 4][j]]
    return w


def rank(row, objective):
    m, f = row['technique'], row['flight']
    if m['passed']:
        # Prefer a real whole-body jump over sole clearance caused entirely by tucking.
        quality = f['clearance_m'] + 1.5 * f['com_rise_m']
        if objective == 'impulse':
            quality = f['com_rise_m']
        if objective == 'flight':
            quality = f['clearance_m']
        return 1, quality
    closeness = m['ordered_score'] - .085 * sum(k in m['reasons'] for k in
                                              ('bilateral_descent', 'upright_stationary_support', 'second_dip'))
    speed = np.clip(m.get('peak_push_speed_m_s', 0.), 0., .6)
    unload = np.clip(1. - m.get('min_upward_load_bw', 1.), 0., 1.)
    launch = (float(f['confirmed'] and 'first_upward_flight' not in m['reasons'])
              + min(f['com_rise_m'] / .015, 1.))
    if objective == 'impulse':
        return 0, closeness + .55 * speed + .06 * unload + .10 * launch
    if objective == 'flight':
        return 0, closeness + .25 * speed + .09 * unload + .25 * launch
    return 0, closeness + .13 * speed + .025 * unload + .025 * launch


def mutate(parent, row, rng, scale, focus):
    w = parent.copy()
    bottom = (row['technique'].get('bottom_step', 700) - STAND_TICKS) * DT
    bottom = np.clip(bottom, .65, 1.25)
    end = (row['flight']['takeoff_step'] or row['technique'].get('last_support_step', 1000))
    end = np.clip((end - STAND_TICKS) * DT, bottom + .12, 1.8)
    if focus == 0:
        centers = np.array([.28, .58, bottom - .14, bottom, bottom + .18, end])
    elif focus == 1:
        centers = np.linspace(bottom - .10, min(end + .09, 1.98), 6)
    else:
        centers = np.linspace(end - .21, end + .08, 6)
    centers += rng.uniform(-.035, .035, len(centers))
    width = rng.uniform(.026, .105) if focus else rng.uniform(.055, .14)
    basis = np.exp(-.5 * ((GRID[None, :] - centers[:, None]) / width) ** 2)
    w[:, :len(GRID)] += scale * (rng.normal(size=(3, len(centers))) @ basis)
    w[:, len(GRID):] += scale * .22 * rng.normal(size=(3, 4))
    return w


def release_rank(row, objective):
    stage, quality = rank(row, objective)
    if stage:
        return stage, quality
    m = row['technique']
    attempt = m.get('release_attempt', {})
    near_flight = min(1., attempt.get('air_s', 0.)/.05) + min(1., max(0., attempt.get('gap_m', 0.))/.007)
    return 0, quality + .20 * near_flight + .25 * m.get('upward_unload', 0.)


def repair_rank(row, objective):
    m, f = row['technique'], row['flight']
    if m['passed']:
        return 2, rank(row, objective)[1]
    if not f['confirmed'] or 'first_upward_flight' in m['reasons']:
        return 0, release_rank(row, objective)[1]
    thresholds = MINIMUM | LINK_MINIMUM if row.get('linked_criteria') else MINIMUM
    deficit = sum(max(0., 1. - m[k]/threshold) for k, threshold in thresholds.items())
    if row.get('linked_criteria') and m['late_extension_s'] < LINK_MINIMUM['late_extension_s']:
        gap = m.get('last_loaded_extension_to_release_s')
        deficit += min(.5, max(0., (.6 if gap is None else gap) - .100))
    deficit += max(0., m['push_reversal_m'] - .007) / .020
    deficit += sum(k in m['reasons'] for k in ('upright_stationary_support', 'bilateral_descent'))
    return 1, -deficit + min(.008, f['com_rise_m'])


def retime_extension(parent, row, rng, scale):
    m = row['technique']
    lift = ((row['flight']['takeoff_step'] or m.get('last_support_step', 1000))-STAND_TICKS)*DT
    w = parent.copy()
    # Preserve more knee flexion for the end of the loaded hip extension.
    lead = rng.uniform(.16,.46)
    start = lift - lead
    center = lift - rng.uniform(.01,.12)
    bend = rng.uniform(.04,.32) * scale
    straight = rng.uniform(.06,.36) * scale
    knee = np.interp(GRID, [start-.10, start, center-.035, center+.012, lift+.05, lift+.125],
                     [0., bend, bend, -straight, -straight, 0.])
    w[1, :len(GRID)] += knee / SCALE[3]
    for j, gain in ((0,rng.uniform(-.65,.05)), (2,rng.uniform(-.65,.05))):
        w[j, :len(GRID)] += gain * knee / SCALE[[0,3,4][j]]
    return w


def smooth_push(parent, row, rng, amplitude, focus):
    m = row['technique']
    bottom, release = m.get('bottom_step', 705), row['flight']['takeoff_step'] or m.get('last_support_step', 915)
    peak, trough = m.get('reversal_steps', [bottom+70, release-40])
    if focus == 0:
        knots = np.linspace(bottom-130, bottom+85, 4)
    elif focus == 1 and trough > peak:
        knots = np.linspace(peak-44, trough+35, 5)
    else:
        knots = np.linspace(bottom+20, max(bottom+70, release-12), 5)
    centers = (knots-STAND_TICKS)*DT + rng.uniform(-.022,.022,len(knots))
    width = rng.uniform(.027,.12)
    basis = np.exp(-.5*((GRID[None,:]-centers[:,None])/width)**2)
    w = parent.copy()
    w[:, :len(GRID)] += amplitude*(rng.normal(size=(3, len(centers))) @ basis)
    return w


def change_release(parent, row, rng, size, focus):
    m = row['technique']
    event = row['flight']['takeoff_step'] or m.get('unload_step', m.get('bottom_step', 740)+130)
    event_time = (event - STAND_TICKS) * DT
    w = parent.copy()
    if focus == 2:
        centers = event_time + np.array([-.24, -.14, -.065, -.02, .025, .095])
        width = rng.uniform(.025, .095)
        basis = np.exp(-.5 * ((GRID[None, :] - centers[:, None]) / width) ** 2)
        w[:, :len(GRID)] += size * (rng.normal(size=(3, len(centers))) @ basis)
    else:
        onset = event_time + rng.uniform(-.095, .025)
        duration = rng.uniform(.07, .19)
        # Terminal leg retraction superimposed on the existing, loaded extension.
        # Search both ankle directions and independently shift the three reversals.
        amplitudes = np.array([rng.uniform(-.8, .9), rng.uniform(.20, 1.3), rng.uniform(-1.2, 1.2)])
        if focus == 1:
            amplitudes *= [-1., -1., -1.]
        for j, amp in enumerate(amplitudes):
            start = onset + rng.uniform(-.055, .055)
            width = rng.uniform(.012, .047)
            shape = np.interp(GRID, [start-width, start, start+duration, start+duration+.08], [0., 1., 1., 0.])
            w[j, :len(GRID)] += size * amp * shape
    return w


def run(output, generations, population, workers, rng_seed, initial=None, release=False, late_push=False,
        repair=False, connected=False, additional=None, nearby=False):
    if min(generations, workers) < 1 or population < 6:
        raise ValueError('expected positive generations and workers, and at least six candidates')
    if (release or repair) and not initial:
        raise ValueError('refinement needs an initial squat checkpoint')
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(rng_seed)
    anchors = [] if repair or release else [template(rng, nominal=i<4) for i in range(population)]
    if late_push:
        # Late-push draws followed the common template cohort in this archived search.
        anchors = [late_push_template(rng) for _ in anchors]
    scoring = repair_rank if repair else release_rank if release or late_push else rank
    run_one = partial(replay, seed=TRAIN, connected=connected)
    for source in filter(None, (initial, additional)):
        for item in json.loads((source/'training.json').read_bytes())['candidates'].values():
            weights = JumpActor.load(source/item['file'], item['sha256']).weights
            if not any(np.array_equal(weights, a) for a in anchors):
                anchors.append(weights)
    if nearby:
        anchors = [refit(w, TRAIN) for w in anchors]
    if release or repair:
        reference = anchors.copy()
        rows = [run_one(w) for w in reference]
        for i in range(population):
            j = i % len(reference)
            if connected and i%2:
                anchors.append(retime_extension(reference[j], rows[j], rng, rng.uniform(.4,1.5)))
            elif repair:
                anchors.append(smooth_push(reference[j], rows[j], rng, rng.uniform(.015,.17), i%3))
            else:
                anchors.append(change_release(reference[j], rows[j], rng, rng.uniform(.3, 1.4), i%3))
    archive = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for gen in range(generations + 1):
            if gen == 0:
                batch = anchors
            else:
                leaders = {o: sorted(archive, key=lambda entry: scoring(entry[2], o), reverse=True)[:7]
                           for o in OBJECTIVES}
                batch = []
                for i in range(population):
                    objective = OBJECTIVES[i % len(OBJECTIVES)]
                    if not (release or repair) and (i % 25 == 24 or late_push and i % 10 == 9):
                        batch.append(late_push_template(rng) if late_push else template(rng))
                        continue
                    group = leaders[objective]
                    _, parent, row = group[int(rng.integers(len(group))) if i % 4 else 0]
                    step = rng.choice([.025, .07, .14, .22, .37]) / (1. + .025*gen)
                    if connected and i%6 in (0,1) and not row['technique']['passed']:
                        batch.append(retime_extension(parent, row, rng, step*rng.uniform(1.,4.)))
                    elif repair and (not row['technique']['passed'] or i%3 == 0):
                        batch.append(smooth_push(parent, row, rng, step*rng.uniform(.15,1.), i%3))
                    elif (release or late_push or repair) and i % 5:
                        amplitude = step * (rng.uniform(1., 4.) if not row['technique']['passed'] else 1.0)
                        batch.append(change_release(parent, row, rng, amplitude, int(rng.integers(3))))
                    else:
                        batch.append(mutate(parent, row, rng, step, int(rng.integers(3))))
            rows = list(pool.map(run_one, batch))
            archive.extend((f'{gen:03}-{i:03}', w, row) for i, (w, row) in enumerate(zip(batch, rows, strict=True)))
            best = max(archive, key=lambda entry: scoring(entry[2], 'technique'))
            m, f = best[2]['technique'], best[2]['flight']
            write_json(output/f'generation-{gen:03}.json', dict(best=best[0], trials=rows))
            print(f'{gen:02} {sum(r["technique"]["passed"] for r in rows)}/{len(rows)} ordered jumps; '
                  f'{best[0]} drop {m["com_drop"]:.3f} m; push {m["push_rise"]:.3f} m; '
                  f'peak vz {m.get("peak_push_speed_m_s", 0.):.3f}; '
                  f'clearance {f["clearance_m"]*1000:.2f} mm; {m["reasons"]}', flush=True)
        shortlist = {}
        for goal in OBJECTIVES:
            ranked = sorted(archive, key=lambda entry: scoring(entry[2], goal), reverse=True)
            shortlist.update((k,(w,r)) for k,w,r in ranked[:10])
        development = {k:[r] for k, (_, r) in shortlist.items()}
        for seed in DEVELOPMENT:
            rows = pool.map(partial(replay, seed=seed, connected=connected), (w for w, _ in shortlist.values()))
            for key, row in zip(shortlist, rows, strict=True):
                development[key].append(row)
    frozen = {}
    for goal in OBJECTIVES:
        best = max(shortlist, key=lambda k: min(scoring(r, goal) for r in development[k]))
        path = output/f'{goal}.npy'
        np.save(path, shortlist[best][0], allow_pickle=False)
        frozen[goal] = dict(id=best, file=path.name, sha256=sha256(path), development=development[best])
    write_json(output/'training.json', dict(train_seed=TRAIN, development_seeds=DEVELOPMENT, rng_seed=rng_seed,
        technique_minimum=MINIMUM | LINK_MINIMUM if connected else MINIMUM, connected=connected,
        initial_sha256=sha256(initial/'training.json') if initial else None,
        additional_sha256=sha256(additional/'training.json') if additional else None,
        generations=generations, release_search=release, late_push=late_push, repair=repair, nearby=nearby,
        evaluated=len(archive),
        candidates=frozen))


def verify(directory, output, workers):
    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((directory/'training.json').read_bytes())
    item = manifest['candidates']['technique']
    connected = manifest.get('connected', False)
    models = {'previous':(PARENT, PARENT_SHA), 'squat':(directory/item['file'], item['sha256'])}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name, (path, digest) in models.items():
            actor = JumpActor.load(path, digest)
            rows = list(pool.map(partial(replay, actor.weights, connected=connected), HOLDOUT))
            trace_row = replay(actor.weights, HOLDOUT[0], trace_path=output/f'{name}-trace.npz', connected=connected)
            if trace_row != rows[0]:
                raise ValueError('held-out trace differs from independent rollout')
            full = list(pool.map(partial(trial, actor), HOLDOUT))
            write_json(output/f'{name}.json', dict(sha256=digest, technique_minimum=manifest['technique_minimum'],
                passed=sum(r['technique']['passed'] for r in rows), target=sum(r['target_passed'] for r in rows),
                trials=rows, full_replays=full))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    train = sub.add_parser('train')
    train.add_argument('output', type=Path)
    train.add_argument('--generations', type=int, default=24)
    train.add_argument('--population', type=int, default=36)
    train.add_argument('--workers', type=int, default=8)
    train.add_argument('--rng-seed', type=int, default=771801)
    train.add_argument('--initial', type=Path)
    train.add_argument('--release', action='store_true')
    train.add_argument('--late-push', action='store_true')
    train.add_argument('--repair', action='store_true')
    train.add_argument('--connected', action='store_true')
    train.add_argument('--additional', type=Path)
    train.add_argument('--nearby', action='store_true')
    train.set_defaults(fn=run)
    check = sub.add_parser('verify')
    check.add_argument('directory', type=Path)
    check.add_argument('output', type=Path)
    check.add_argument('--workers', type=int, default=8)
    check.set_defaults(fn=verify)
    args = vars(parser.parse_args())
    args.pop('fn')(**args)
