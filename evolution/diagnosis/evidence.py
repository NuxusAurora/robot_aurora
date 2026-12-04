"""Extract a factual defect from an audited paired trial artifact; no invented diagnosis."""
import hashlib
import json
from pathlib import Path
from core.interfaces.brain import DefectReport

def report_from_trials(directory: Path) -> DefectReport:
    summary = json.loads((directory/'summary.json').read_bytes())
    raw = (directory/'trials.jsonl').read_bytes()
    if hashlib.sha256(raw).hexdigest() != summary['trials_sha256']:
        raise ValueError('trial evidence checksum mismatch')
    rows = [json.loads(line) for line in raw.splitlines()]
    failures = [r for r in rows if r['actor']['failure'] is not None]
    if not failures:
        raise ValueError('no recorded failure; do not fabricate a capability defect')
    first = failures[0]
    return DefectReport(target='standing_cerebellum',
        problem=f"{len(failures)} recorded actor failures; first failure: {first['actor']['failure']}",
        evidence=(f"{directory.resolve()}/trials.jsonl#seed={first['seed']};sha256={summary['trials_sha256']}",),
        priority='high', expected_improvement='reduce contact failures without losing push recovery',
        regression_requirements=('static_standing', 'push_recovery', 'guardian'))
