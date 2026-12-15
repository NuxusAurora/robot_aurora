"""Verify frozen weights, the full raw physical decisions, demonstrations and regressions."""
import json
from pathlib import Path
import re
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from artifacts.reports.nb12.confirm import cases as fresh_cases
from core.evaluator.level_gait import POLICY, assess, decide
from core.evaluator.walking import verdict
from core.memory.registry import sha256
from scripts.evaluate_level_gait import snapshot


def read(path):
    return json.loads(path.read_bytes())


def require(check, message):
    if not check:
        raise ValueError(message)


def physical_report(directory, digest, fresh=False):
    stored = read(directory/'decision.json')
    raw = directory/'trials.json'
    require(sha256(raw) == stored['trials_sha256'], 'raw trial checksum mismatch')
    rows = read(raw)
    if fresh:
        observations = []
        for case,row in zip(fresh_cases(),rows,strict=True):
            require(all(row[k] == v for k,v in case.items()) and row['model_sha256'] == digest
                    and row['requested_steps'] == 10 and row['surface'] == 'standard', 'wrong fresh trial')
            metrics,reasons = assess(row)
            observations.append(dict(**case,metrics=metrics,reasons=reasons,passed=not reasons))
    else:
        observations = decide(rows,digest)['observations']
    successes = sum(o['passed'] for o in observations)
    require(stored['model_sha256'] == digest and stored['policy'] == POLICY
            and stored['observations'] == observations and stored['trials'] == len(rows)
            and stored['passed_count'] == successes and stored['passed'] == (successes == len(rows)),
            'stored decision disagrees with physical evidence')
    return rows,observations


def summarize(rows, observations):
    metrics = [o['metrics'] for o in observations]
    result = dict(trials=len(rows), passed=sum(o['passed'] for o in observations),
                  valid_landings=sum(len(m['landing_leads_m']) for m in metrics),
                  guardian_stops=sum(r['control']['stop_reason'] is not None for r in rows),
                  minimum_hold_ticks=min(r['double_support_ticks'] for r in rows))
    for field in ('landing_leads_m','landing_intervals_s','cadence_steps_min','speed_between_landings_m_s','pelvis_dx_m'):
        values = [x for m in metrics for x in (m[field] if isinstance(m[field], list) else [m[field]])]
        result[field] = dict(min=min(values),mean=mean(values),max=max(values))
    return result


def main():
    candidate = ROOT/'evolution/candidates/nb12-level-r4'
    _, digest = snapshot(candidate)
    baseline = read(HERE/'baseline.json')
    require(all(sha256(ROOT/k) == v for k,v in baseline.items()), 'baseline or frozen criteria changed')
    training = read(candidate/'training.json')
    require(all(sha256(ROOT/k) == v for k,v in training['sources'].items()), 'training source changed')
    demos = HERE/'demonstrations'
    require(all(sha256(demos/k) == v for k,v in read(demos/'manifest.json')['sha256'].items()), 'original probe changed')
    for folder in ('samples','landing-samples'):
        traces = read(demos/folder/'samples.json')['traces']
        require(all(sha256(demos/folder/r['file']) == r['sha256'] for r in traces), 'training trace changed')
    require(training['samples_sha256'] == sha256(demos/'landing-samples/samples.json'), 'wrong training corpus')
    require(read(HERE/'retraining-check.json')['retrained_sha256'] == digest, 'retraining mismatch')
    _, r3 = snapshot(ROOT/'evolution/candidates/nb12-level-r3')
    _, rejected = physical_report(HERE/'qualification-6b4c22fe5c56',r3)
    require(sum(o['passed'] for o in rejected) == 15, 'third candidate rejection missing')
    primary = summarize(*physical_report(HERE/'qualification-8030a62b7a27',digest))
    fresh = summarize(*physical_report(HERE/'confirmation-r4',digest,True))
    require(primary['passed'] == 16 and fresh['passed'] == 8,'qualification incomplete')
    slow = read(HERE/'slow-baseline.json')
    seven = read(HERE/'seven-cm-regression.json')
    require(not verdict(slow['row'],10,'right',.08) and not verdict(seven['row'],3,'left',.07),'legacy walking regression')
    demo = read(HERE/'demo-r4/run.json')
    require(demo['model_sha256'] == digest and not assess(demo['row'])[1]
            and sha256(HERE/'demo-r4/ten-steps.mp4') == demo['movie_sha256'], 'recording inconsistent')
    output = (HERE/'tests.log').read_text()
    tests = re.search(r'Ran (\d+) tests.*\n\s*\nOK\s*$',output)
    require(tests is not None,'full test run incomplete')
    print(json.dumps(dict(model_sha256=digest, protected_and_baseline_files=len(baseline), primary=primary,
                     confirmation=fresh, baseline=slow['summary'], full_tests=int(tests[1]),
                     tests_sha256=sha256(HERE/'tests.log'), movie_sha256=demo['movie_sha256']),indent=2))


if __name__ == '__main__':
    main()
