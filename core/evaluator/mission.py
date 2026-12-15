"""Judge a completed legacy episode against the original high-level outcome."""
import json
import math
from decimal import Decimal

from core.evaluator.step_stop_metrics import FINAL_WINDOW_TICKS, HANDOFF_TICKS, HOLD_TICKS
from core.interfaces.robot_state import TelemetrySample
from core.memory.registry import sha256


def episode_verdict(directory, objective):
    report = json.loads((directory / 'run.json').read_bytes())
    traces = directory / 'states.jsonl'
    if sha256(traces) != report['states_sha256']:
        raise ValueError('mission telemetry checksum mismatch')
    samples = [TelemetrySample.model_validate_json(line) for line in traces.read_bytes().splitlines()]
    if not samples or samples[-1].step != report['last_sample_step']:
        raise ValueError('mission telemetry is incomplete')
    status, control = report['status'], report['control']
    measured = dict(episode=str(directory), status=status, control=control,
                    steps=report['steps_completed'], states_sha256=report['states_sha256'])
    kind = objective.kind
    if kind == 'emergency_stop' and status == 'emergency_stopped' and not control['actuation_enabled']:
        return 'passed', [], measured
    if status in ('viewer_closed', 'operator_stopped', 'emergency_stopped') or report.get('request_source') == 'operator':
        return 'interrupted', ['operator or viewer stopped the original task'], measured
    reasons = []
    ticks = int(Decimal(str(objective.seconds)) * 500)
    if status != 'completed' or control['stop_reason'] or not control['actuation_enabled']:
        reasons.append(report.get('reason') or report.get('error') or 'episode did not finish under control')
    if kind == 'step_in_place':
        request = min(ticks, 14999)
        contacts = [s.state.foot_contact for s in samples if s.step <= request]
        measured.update(single_support_samples=sum(c.left != c.right for c in contacts),
                        request_step=report.get('request_step'), capture_step=report.get('capture_step'),
                        double_support_hold_ticks=report.get('double_support_hold_ticks'))
        if (report.get('request_step') != request or report.get('capture_step') != request + HANDOFF_TICKS
                or measured['steps'] != request + HANDOFF_TICKS + HOLD_TICKS
                or report.get('hold_ticks') != HOLD_TICKS or report.get('double_support_hold_ticks') != HOLD_TICKS
                or report.get('final_window_ticks') != FINAL_WINDOW_TICKS or control['action'] != 'stop'
                or report.get('max_hold_drift_m', math.inf) > .015 or report.get('max_final_linear_m_s', math.inf) > .03
                or report.get('max_final_angular_rad_s', math.inf) > .10 or report.get('max_final_joint_rad_s', math.inf) > .15
                or report.get('max_final_tilt_rad', math.inf) > .10):
            reasons.append('march duration, braking transition or quiet double support failed')
        if not measured['single_support_samples']:
            reasons.append('no measured single-foot support during the requested march')
    elif kind == 'stand':
        heights = [s.state.base_height for s in samples]
        tilts = [2 * math.asin(min(1., math.hypot(*s.state.orientation[1:3]))) for s in samples]
        measured.update(min_height_m=min(heights), peak_tilt_rad=max(tilts))
        if (control['action'] != 'stand' or measured['steps'] != ticks or min(heights) < .70
                or max(tilts) > math.radians(15) or not report.get('actor', {}).get('inference_calls')):
            reasons.append('standing time, neural control or upright posture failed')
    elif kind == 'stop':
        final = samples[-1].state
        if (control['action'] != 'stop' or measured['steps'] != ticks or not final.foot_contact.left
                or not final.foot_contact.right or math.hypot(*final.linear_velocity) > .03):
            reasons.append('requested fixed stop did not settle')
    else:
        reasons.append('episode does not establish the requested outcome')
    return ('failed' if reasons else 'passed'), reasons, measured
