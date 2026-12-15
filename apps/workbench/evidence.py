"""Present recorded observations in the operator's units and keep each decision with its own evidence."""
import hashlib
import json
from pathlib import Path
import re

from apps.runtime.diagnostics import training_reference_reason

COURSES = {
    'jump_in_place': '原地双脚跳跃与落地停稳',
    'support_transfer': '双脚间的重心转移', 'clearance': '摆动脚离地高度', 'placement': '落脚位置',
    'standard': '基础站立', 'landing': '落地稳定', 'contact': '足底接触',
    'march_gait': '原地踏步', 'march_brake': '踏步后的制动', 'pivot_and_place': '原地转身与转身后落脚',
}
SIDES = {'left': '左脚', 'right': '右脚'}
REASONS = {
    'no accepted footstep pair on requested surface': '所选地面还没有通过验收的左右脚迈步模型。',
    'no accepted turn and footstep bundle on requested surface': '所选地面还没有通过验收的转身与迈步组合。',
    'no accepted standing model': '还没有通过验收的站立模型。',
    'no accepted marching and braking pair': '还没有通过验收的配套踏步和制动模型。',
    'left foot did not complete a supported forward step': '左脚未能在另一只脚支撑下完成前迈。',
    'right foot did not complete a supported forward step': '右脚未能在另一只脚支撑下完成前迈。',
    'fixed stop or final quiet double support failed': '停步或最终双脚稳定支撑未达标。',
    'insufficient forward progress or excessive lateral drift': '向前位移不足或侧向偏移过大。',
    'upright or mechanical work criterion failed': '直立姿态或机械功未达标。',
    'trial does not match the requested sequence': '测试的迈步顺序与要求不符。',
    'terrain trial did not encounter the raised surface': '地形测试中没有走到隆起处。',
    'turn did not start': '转身动作没有开始。',
    'no measured handoff from turn to forward walking': '没有测到从转身切换到前进。',
    'signed turn or post-turn heading outside tolerance': '转角或转身后的朝向超出允许偏差。',
    'incomplete independent yaw trace': '独立测量的朝向轨迹不完整。',
    'in-place pivot support, drift, work or settle criterion failed': '原地转身的支撑、位置偏移、机械功或停稳检查未通过。',
    'forward walking did not follow the measured handoff': '前进动作与测得的转身结束时刻不衔接。',
    'footfall missed the post-turn forward axis or order': '落脚方向或次序与转身后的前进要求不符。',
    'initial stance did not settle': '起步前未能站稳。',
    'pivot swing did not lift and land with continuous support': '转身时摆动脚未能在持续支撑下完成抬起和落地。',
    'pivot made insufficient measured angular progress': '实测转身角度增量不足。',
    'pivot did not regain double support': '转身后未恢复双脚支撑。',
    'turn did not settle into quiet double support': '转身后双脚未能稳定站住。',
    'turn missed the requested signed angle': '实测转身角度或方向与指令不符。',
    'independent gait or braking qualification rejected candidate': '候选模型未通过踏步和制动的联合验收。',
    'incomplete duration': '踏步没有达到规定时长。',
    'insufficient sustained lifts on both feet': '双脚持续抬起的次数不足。',
    'nonalternating foot lifts': '左右脚未能持续交替抬起。',
    'excessive displacement during stepping': '原地踏步时移动距离过大。',
    'mechanical work exceeds 500J': '机械功超过 500 焦耳。',
    'request-to-stop or hold timing failed': '制动切换或保持停止的时长不符合要求。',
    'fixed stop did not finish under actuation': '固定停止未能在执行器启用时完成。',
    'incomplete fixed stop in double support': '固定停止期间未能持续保持双脚支撑。',
    'hold displacement exceeds 0.015 m': '停稳期间的位移超过 1.5 厘米。',
    'final second exceeds quiet standing limits': '最后一秒仍未达到静止站立要求。',
    'standing time, neural control or upright posture failed': '站立时长、神经控制或直立姿态未达标。',
    'march duration, braking transition or quiet double support failed': '踏步时长、制动切换或双脚停稳未达标。',
    'no measured single-foot support during the requested march': '踏步期间没有测到单脚支撑。',
    'requested fixed stop did not settle': '执行停止后未能站稳。',
    'operator or viewer stopped the original task': '操作员或仿真窗口中断了原任务。',
    'operator interrupted walking': '操作员中断了行走。',
    'operator interrupted fallback stop': '操作员中断了安全停止。',
    'training reproduced an independently rejected model': '本轮训练生成的权重与此前未通过验收的候选完全相同。',
    'available pivot balance and landing experiments exhausted': '现有的转身平衡与落脚实验已全部尝试。',
    'available footstep curricula and support-transfer variants exhausted': '现有的迈步课程和重心转移方案已全部尝试。',
    'turn and walk curriculum covers standard level ground and 15–180 degrees': '转身后前进课程只覆盖标准平地上 15° 至 180° 的转身。',
    'walking at a requested time or cadence needs a timing curriculum': '现有行走课程还不能按指定时长或步频训练。',
    'walk curriculum supports 1–20 footfalls and 5.5–11 cm landing leads': '现有行走课程覆盖 1 至 20 步，落脚步幅为 5.5 至 11 厘米。',
    'requested duration is outside the executable 2 ms clock or 30 s horizon': '指令时长超出 2 毫秒控制节拍或 30 秒时限的可执行范围。',
    'no qualified terrain curriculum for this skill and surface': '此动作在所选地面还没有通过验收的训练课程。',
    'Design an isolated primitive and its independent physical observations.': '单独开发该动作，并设计可独立测量的物理验收指标。',
    'Extend the footstep composition or timing curriculum for the requested constraint.': '根据指令约束扩展迈步组合或步频训练课程。',
    'Develop and qualify a standing curriculum for the specified conditions.': '为指定条件开发站立课程，并进行独立验收。',
    'Develop a paired gait and braking curriculum for the specified conditions.': '为指定条件开发配套的步态和制动课程。',
}
STEP_REASONS = {
    'lift, landing or support failed': '抬脚、落地或支撑检查未通过。',
    'insufficient airborne travel': '脚在空中的持续时间或前移距离不足。',
    'incomplete or inconsistent contact timeline': '足底接触记录缺失或时间不一致。',
}


def explain(reason):
    if reason in REASONS:
        return REASONS[reason]
    if match := re.fullmatch(r'confirmed (\d+) of (\d+) requested forward steps', reason):
        return f'要求前进 {match[2]} 步，实测确认 {match[1]} 步。'
    step = re.fullmatch(r'step (\d+) (left|right): (.+)', reason)
    prefix, detail = (f'第 {step[1]} 步（{SIDES[step[2]]}）', step[3]) if step else ('', reason)
    if match := re.fullmatch(r'landing (-?\d+\.\d+) m, requested (\d+\.\d+) m', detail):
        return f'{prefix}实测步幅 {float(match[1])*100:g} 厘米，要求 {float(match[2])*100:g} 厘米。'
    if step and detail in STEP_REASONS:
        return prefix + STEP_REASONS[detail]
    if match := re.fullmatch(r'(fixed|heldout)/(static|forward|backward|left|right|random): (.+)', reason):
        split = {'fixed': '固定初态', 'heldout': '预留初态'}[match[1]]
        case = {'static': '静态站立', 'forward': '向前推', 'backward': '向后推', 'left': '向左推',
                'right': '向右推', 'random': '随机方向推力'}[match[2]]
        detail = {'incomplete suite': '测试用例不全', 'safety failure': '发生跌倒或保护停机',
                  'completion failure': '完成次数不足', 'recovery failure': '受推后的恢复次数不足',
                  'completed regression': '完成次数低于基线', 'recovered regression': '恢复次数低于基线',
                  'tilt regression': '身体倾斜超过基线允许范围', 'recovery time regression': '恢复用时超过基线允许范围'}
        if match[3] in detail:
            return f'{split}的{case}测试中，{detail[match[3]]}。'
    if detail := training_reference_reason(reason):
        return detail
    return reason  # Free-form capability descriptions and planner explanations retain their wording.


def observations(phase):
    if not phase:
        return ''
    if phase.get('stage') == 'turn':
        handoff = phase.get('handoff')
        if handoff and 'signed_degrees' in handoff and 'requested_degrees' in phase:
            return f'转身交接时实测 {handoff["signed_degrees"]:.2f}°，目标 {phase["requested_degrees"]:g}°（左转为正）。'
        return '未测到转身后的交接。' if handoff is None else ''
    if 'index' in phase and 'support_drift_m' in phase:
        lines = [f'第 {phase["index"]} 步的支撑脚最大偏移 {phase["support_drift_m"]*1000:.1f} 毫米。']
        if phase.get('support_loss_ticks'):
            lines.append(f'该步有 {phase["support_loss_ticks"]} 个物理步失去支撑。')
        return ''.join(lines)
    return ''


def defect_text(defect):
    lines = [explain(reason) for reason in defect.get('reasons', [])]
    if details := observations(defect.get('failed_phase')):
        lines.append(details)
    return '\n'.join(lines)


def verified_json(path, digest):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError('evidence checksum mismatch')
    decoded = json.loads(raw)
    if not isinstance(decoded, dict):
        raise ValueError('expected an evidence record')
    return decoded


def _march_results(decision, path):
    lines, trials = [], {}
    if not decision['passed'] and decision.get('trials_sha256'):
        try:
            trials = verified_json(Path(path).with_name('trials.json'), decision['trials_sha256'])
        except (OSError, ValueError):
            lines.append('原始测试明细无法核对，以下为验收报告中的计数。')
    for key, label in [('standard', '标准平地踏步'), ('low-friction', '低摩擦地面踏步'), ('stop', '制动停稳')]:
        if group := decision['groups'].get(key):
            lines.append(f'{label}通过 {group["passed"]}/{group["trials"]} 个用例。')
            rows = trials.get('stop', []) if key == 'stop' else trials.get('gait', {}).get(key, [])
            failed = next((row for row in rows if row.get('passed') is False and row.get('reasons')), None)
            if failed:
                lines.extend(explain(r) for r in failed['reasons'])
            for friction, support in group.get('support', {}).items():
                missing = [name for tag, name in [('left_airborne', '左脚悬空'), ('right_airborne', '右脚悬空'),
                                                  ('double', '双脚着地')] if not support.get(tag)]
                if missing:
                    lines.append(f'摩擦系数 {friction} 时缺少{"、".join(missing)}的制动切换用例。')
    return lines


def evaluation_text(evaluation, defect):
    try:
        decision = verified_json(evaluation['report'], evaluation['sha256'])
        if (decision.get('passed') is not evaluation['passed']
                or any(key in decision and decision[key] != evaluation.get('id') for key in ('evaluation', 'evaluation_id'))):
            raise ValueError('inconsistent decision')
    except (OSError, ValueError, KeyError):
        reason = defect_text(defect) if defect else ''
        return '原始验收报告无法核对。' + (f'任务当时记录的原因如下。\n{reason}' if reason else '任务记录未保存逐项原因。')

    lines = []
    if 'min_clearance_m' in decision and 'passed_trials' in decision and decision.get('trials'):
        heights_cm = [100 * row['clearance_m'] for row in decision['trials']]
        lines.append(f'预留初态通过 {decision["passed_trials"]}/{len(heights_cm)}。'
                     f'最低足底峰值 {min(heights_cm):.2f}–{max(heights_cm):.2f} 厘米，'
                     f'要求至少 {100 * decision["min_clearance_m"]:g} 厘米。')
    if 'failures' in decision:
        failures = decision['failures']
        if 'trials' in decision:
            lines.append(f'共 {decision["trials"]} 个测试用例，{len(failures)} 个未通过。')
        if failures:
            lines.append('首个未通过用例')
            lines.extend(explain(reason) for reason in failures[0]['reasons'])
            if defect and (details := observations(defect.get('failed_phase'))):
                lines.append(details)
    elif decision.get('reasons'):
        lines.extend(explain(reason) for reason in decision['reasons'])
    elif 'standard' in decision.get('groups', {}):
        lines.extend(_march_results(decision, evaluation['report']))
    if not lines:
        lines.append('独立验收通过。' if evaluation['passed'] else
                     (defect_text(defect) if defect else '验收报告没有提供分项原因。'))
    return '\n'.join(lines)
