"""Present the runtime's persisted mission and Evolver decisions."""
import json
import re
from datetime import datetime

from apps.runtime.experiment_review import review_options

from apps.runtime.diagnostics import MESSAGES
from apps.workbench.evidence import COURSES, defect_text, evaluation_text, explain, verified_json

STATUS = {
    'awaiting_approval': '实验方案待审批', 'proposal_rejected': '已拒绝 · 进化者静默',
    'training_timed_out': '训练已达一小时，任务未完成',
    'ready': '执行任务', 'needs_evolution': '能力缺口已上报', 'capability_review': '进化者拟定能力提案',
    'capability_pending': '能力待开发', 'planning': '进化者规划实验', 'training': '训练候选小脑',
    'qualifying': '独立验收中', 'evaluated': '已取得验收决定', 'completed': '任务已完成',
    'interrupted': '任务已中断', 'blocked': '任务受阻', 'runtime_error': '执行异常',
    'budget_exhausted': '本次训练轮数已用完', 'planner_unavailable': '进化者服务不可用',
    'brain_unavailable': '大脑解释服务不可用',
}
SKILLS = {
    'jump': '原地跳跃', 'jump_in_place': '原地跳跃', 'stand': '站立', 'stop': '固定停止', 'emergency_stop': '急停', 'step_in_place': '原地踏步',
    'walk': '向前行走', 'turn_then_walk': '转身后前进', 'unmodeled': '待开发动作',
    'step_left': '左脚前迈', 'step_right': '右脚前迈', 'settle_from_step': '踏步制动',
    'turn_left': '向左转', 'turn_right': '向右转', 'pivot': '转身', 'walk_forward': '向前行走', 'walk_backward': '向后行走',
}


def read_record(directory):
    return (json.loads((directory / 'request.json').read_bytes()),
            json.loads((directory / 'state.json').read_bytes()))


def objective_text(spec, state):
    objective = state.get('recovered_objective') or spec.get('objective')
    if not objective:
        return '未取得任务目标'
    kind = objective['kind']
    parts = [SKILLS.get(kind, kind)]
    if angle := objective.get('turn_degrees'):
        parts.append(f'{"左" if angle > 0 else "右"}转 {abs(angle):g}°')
    if steps := objective.get('steps'):
        parts.append(f'{steps} 步')
    if seconds := objective.get('duration_s'):
        parts.append(f'{seconds:g} 秒')
    if stride := objective.get('stride_cm'):
        parts.append(f'步幅 {stride:g} 厘米')
    if height := objective.get('min_clearance_m'):
        parts.append(f'足底离地至少 {100 * height:g} 厘米')
    return ' · '.join(parts)


STAGES = {'interpretation_retry': '重新解释指令', 'ready': '执行原指令', 'needs_evolution': '登记能力缺口',
          'capability_review': '生成能力提案', 'planning': '规划训练实验', 'training': '训练并登记候选',
          'qualifying': '独立验收', 'evaluated': '核对验收结果并发布'}


def _legacy_error(value):
    kind, _, detail = value.partition(': ')
    if detail in MESSAGES:
        return MESSAGES[detail]
    if re.fullmatch(r'[A-Za-z]{1,48}', kind):
        return (f'旧记录只保存了异常类型 {kind}，具体原因未记录。' if not detail else
                f'旧记录中的 {kind} 没有可提取的诊断说明。')
    return '旧记录未提供可核实的具体原因。'


def diagnostic_sections(spec, state):
    entries = list(state.get('diagnostics', ()))
    seen = {(entry['stage'], entry.get('round')) for entry in entries}
    legacy = [('capability_review', None, state.get('capability_planner_error')),
              ('interpretation_retry', None, state.get('brain_retry_error'))]
    for item in state.get('rounds', []):
        legacy.append(('planning', item['number'], item.get('planner_error')))
    for stage, number, error in legacy:
        if error and (stage, number) not in seen:
            entries.append(dict(stage=stage, round=number, reason=_legacy_error(error)))
    if state.get('error') and not any(e['stage'] == state.get('blocked_stage') for e in entries):
        entries.append(dict(stage=state.get('blocked_stage', ''), reason=_legacy_error(state['error'])))
    sections = []
    for entry in reversed(entries):
        prefix = f'第 {entry["round"]} 轮 · ' if entry.get('round') else ''
        stage = STAGES.get(entry['stage'], '任务运行')
        sections.append((f'{prefix}{stage}失败记录', entry['reason']))
    if spec.get('brain_error') and not spec.get('objective'):
        sections.append(('首次解释指令失败', spec.get('brain_reason') or _legacy_error(spec['brain_error'])))
    return sections


def _progress(spec, state):
    status = state.get('status')
    rounds = len(state.get('rounds', ()))
    if status == 'ready' and spec.get('brain_error') and not (spec.get('objective') or state.get('recovered_objective')):
        return '指令解释失败，正在执行安全停止。'
    if status == 'budget_exhausted':
        return f'本次允许的 {rounds} 轮训练已用完，原指令尚未完成。' if rounds else '本次训练额度为 0 轮，能力缺口已登记。'
    if status == 'capability_pending':
        if state.get('capability_proposal'):
            if review_options(spec, state)[0]:
                return '批准后最多运行一小时。实验在标准平地测量双脚离地、原地位移和落地后的连续站稳时间。'
            return '提案已保存。当前缺少适用的受限训练课程或独立验收，可拒绝此提案。'
        if state.get('capability_planner_error'):
            return '能力缺口已登记，生成提案时遇到错误。'
        if spec.get('max_rounds') == 0 and spec.get('planner') == 'codex':
            return '能力缺口已登记。本次训练额度为 0 轮，未调用进化者生成提案。'
    if status == 'completed':
        attempts = state.get('attempts') or []
        release = (attempts[-1].get('release') or {}) if attempts else {}
        if not rounds and release.get('skill') == 'jump_in_place':
            return '已直接调用通过验收的原地跳跃小脑。本次执行成功，训练 0 轮。'
        return ('原指令已通过执行验证。' if rounds or state.get('defects')
                else '原指令已通过执行验证，本次无需上报进化者。')
    if status == 'planner_unavailable' and state.get('review', {}).get('deadline'):
        return '进化者规划服务暂时不可用，一分钟后重试，沿用本次审批的截止时间。'
    if status == 'brain_unavailable':
        return '大脑未能取得有效目标，任务停在指令解释阶段。'
    if status in ('interrupted', 'runtime_error'):
        attempts = state.get('attempts', [])
        if attempts and attempts[-1]['outcome'] == status:
            try:
                last = verified_json(attempts[-1]['evidence'], attempts[-1]['sha256'])
                reasons = last.get('reasons') or []
                if reasons:
                    return '\n'.join(explain(r) for r in reasons)
            except (OSError, ValueError, KeyError):
                return '任务已中断，原始执行记录无法核对。' if status == 'interrupted' else '执行出现异常，原始执行记录无法核对。'
        return '任务收到了中断请求。' if status == 'interrupted' else '执行出现异常，记录中未给出具体原因。'
    return STATUS.get(status)


def proposal_sections(spec, state):
    """Newest round first. An independent decision owns only the evidence from its report."""
    sections = []
    if progress := _progress(spec, state):
        sections.append(('当前进展', progress))
    if state.get('status') == 'awaiting_approval':
        bounded = spec.get('explicit_round_limit') and state.get('offered_experiment') == 'jump_in_place'
        limit = f'最多 {spec["max_rounds"]} 轮，限时一小时' if bounded else '至原指令通过或满一小时'
        sections.append(('审批', f'批准后训练{limit}。拒绝后本任务进入静默。'))
    if review := state.get('review'):
        decision = '已批准' if review['decision'] == 'approve' else '已拒绝'
        if deadline := review.get('deadline'):
            decision += ' · 截止 ' + datetime.fromtimestamp(deadline).astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')
        sections.append(('审批记录', decision))
    sections.extend(diagnostic_sections(spec, state))
    defects, rounds = state.get('defects', []), state.get('rounds', [])
    if defects or rounds or sections:
        sections.append(('任务指令', spec['instruction']))
    shown = set()
    if proposal := state.get('capability_proposal'):
        needed = explain(proposal['needed_capability'])
        for index, defect in enumerate(defects):
            if proposal['needed_capability'] == ' '.join(defect['reasons'])[:2000]:
                needed = defect_text(defect)
                shown.add(index)
        sections.extend([('开发提案', explain(proposal['candidate_change'])), ('验收目标', proposal['measured_outcome']),
                         ('所需能力', needed)])

    by_evidence = {}
    for index, defect in enumerate(defects):
        if defect.get('evidence'):
            by_evidence.setdefault(defect['evidence'], index)
    round_sections = []
    for item in reversed(rounds):
        label = f'第 {item["number"]} 轮'
        if item.get('reused_from'):
            round_sections.append((f'{label} · 复用已验收技能', '开始新一轮训练前找到了已通过独立验收的原地跳跃小脑，已转回执行原指令。'))
            continue
        if evaluation := item.get('evaluation'):
            index = by_evidence.get(evaluation.get('report'))
            matched = None
            if index is not None:
                matched = defects[index]
                shown.add(index)
            result = '通过' if evaluation['passed'] else '未通过'
            round_sections.append((f'{label} · 独立验收{result}', evaluation_text(evaluation, matched)))
        if item.get('superseded'):
            round_sections.append((f'{label} · 发布结果', '验收期间正式版本发生变化，本轮候选未发布。'))
        if rejection := item.get('previous_rejection'):
            prior = next((r['number'] for r in rounds if r.get('evaluation', {}).get('id') == rejection), None)
            source = f'第 {prior} 轮' if prior is not None else '此前'
            round_sections.append((f'{label} · 训练结果', f'本轮权重与{source}被拒绝的候选完全相同，沿用该次验收决定。'))
        if failure := item.get('training_failure'):
            round_sections.append((f'{label} · 训练失败', explain(failure)))
        if plan := item.get('plan'):
            name = plan['curriculum']
            reason = plan['reason']
            index = item.get('defect')
            if name in COURSES and isinstance(index, int) and 0 <= index < len(defects):
                if reason.startswith(f'{name} selected for '):  # Local planner's recorded template.
                    reason = defect_text(defects[index])
                else:
                    reason += '\n上报依据　' + defect_text(defects[index])
                shown.add(index)
            round_sections.append((f'{label} · 实验方案', f'训练内容　{COURSES.get(name, name)}\n{reason}'))
    for index in reversed(range(len(defects))):
        if index not in shown:
            sections.append(('上报原因', defect_text(defects[index])))
    return sections + round_sections


def reported_missions(registry):
    """Recover past reports without modifying the registry or taking the execution lock."""
    records = []
    for path in (registry / 'missions').glob('*/state.json'):
        try:
            spec, state = read_record(path.parent)
            if (state.get('defects') or state.get('rounds') or state.get('capability_proposal')
                    or state.get('status') in ('brain_unavailable', 'blocked', 'runtime_error', 'planner_unavailable', 'interrupted')
                    or diagnostic_sections(spec, state)):
                records.append((path.stat().st_mtime_ns, path.parent, spec['instruction']))
        except (OSError, ValueError, KeyError):
            continue  # A partially created or unreadable mission cannot supply a proposal.
    return [(directory, instruction) for _, directory, instruction in sorted(records, reverse=True)]
