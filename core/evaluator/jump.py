"""Independent physical qualification for one stationary jump on a standard floor."""
import math

from core.memory.missions import write_json
from core.memory.registry import sha256
from simulation.jump import JumpActor, trial

QUALIFICATION_SEEDS = (4359, 7681, 9653)
DEFAULT_CLEARANCE_M = .005


def clearance_threshold(requested=None):
    if requested is None:
        return DEFAULT_CLEARANCE_M
    if isinstance(requested, bool) or not math.isfinite(requested) or requested <= 0:
        raise ValueError('jump clearance must be finite and positive')
    return max(DEFAULT_CLEARANCE_M, requested)


def verdict(row, min_clearance_m=None):
    threshold = clearance_threshold(min_clearance_m)
    reasons = []
    if row['safety_trip'] or row['interrupted'] or row['steps'] != 2250:
        reasons.append('仿真中断或 Guardian 停机。')
    if row['initial_quiet_ticks'] < 50:
        reasons.append('起跳前未稳定站立。')
    if row['flights'] != 1 or row['flight_ticks'] < 10:
        reasons.append('须测到一次持续至少 20 毫秒的双脚离地。')
    if row.get('first_body_contact_step') is not None:
        reasons.append('检测到双脚以外的部位接地承重。')
    if not math.isfinite(row['clearance_m']) or row['clearance_m'] < threshold:
        reasons.append(f'双脚最低足底离地须达到 {threshold:g} 米。')
    if row['corrective_step'] or not 0 <= row['drift_m'] <= .05 or row['quiet_ticks'] != 1000:
        reasons.append('落地后出现补步、原地偏移超出 5 厘米，或未连续站稳 2 秒。')
    return reasons


def qualify(actor_path, digest, directory, min_clearance_m=None):
    threshold = clearance_threshold(min_clearance_m)
    actor = JumpActor.load(actor_path, digest)
    directory.mkdir(parents=True, exist_ok=True)
    rows = [trial(actor, seed) for seed in QUALIFICATION_SEEDS]
    failures = [verdict(row, threshold) for row in rows]
    reasons = list(dict.fromkeys(reason for case in failures for reason in case))
    path = directory/'decision.json'
    write_json(path, dict(passed=not reasons, model=digest, min_clearance_m=threshold,
                          passed_trials=sum(not case for case in failures), trials=rows, reasons=reasons))
    return dict(id=directory.parent.name, passed=not reasons, report=str(path), sha256=sha256(path))
