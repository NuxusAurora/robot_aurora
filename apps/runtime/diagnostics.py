"""Facts suitable for the mission journal. Provider text, prompts and validation inputs are private."""
import json
import re
import subprocess
from urllib.error import HTTPError, URLError

from pydantic import ValidationError

from apps.brain_service.codex_backend import CodexExitError
from core.memory.cognition_budget import BudgetExceeded


MESSAGES = {
    'unconfigured': '尚未配置大脑服务。',
    'unknown Brain configuration': '大脑配置指定的服务类型无效。',
    'Codex executable not found': '找不到配置的 Codex 可执行文件。',
    'Codex executable permission denied': '操作系统拒绝启动配置的 Codex 可执行文件。',
    'Codex reply file missing': 'Codex 已退出，但没有生成约定的回复文件。',
    'Codex reply is empty': 'Codex 生成了回复文件，内容为空。',
    'oversized response': '回复超过 65,536 字节的读取上限。',
    'invalid HTTPS endpoint': '配置的服务地址未通过 HTTPS 地址校验。',
    'brain redirects are forbidden': '服务返回了重定向，连接已终止。',
    'cognition prompt exceeds fixed input budget': '发送给推理服务的内容超过 32,000 字符。',
    'Codex Evolver requires its configured provider': '进化者缺少实验规划所需的 Codex 配置。',
    'capability design requires the configured Evolver': '进化者缺少生成能力提案所需的服务配置。',
    'Evolver selected an incompatible curriculum': '进化者选的训练课程不在本轮可用课程中。',
    'Brain did not preserve the original instruction': '大脑返回的指令与用户原文不一致。',
    'Brain substituted a stop for the original task': '大脑把原指令解释成了停止，目标校验未通过。',
    'Brain changed the requested step count': '大脑返回的步数与指令不符。',
    'Brain changed the requested stride': '大脑返回的步幅与指令不符。',
    'Brain changed the requested leading foot': '大脑返回的起步脚与指令不符。',
    'Brain changed the requested turn angle': '大脑返回的转角与指令不符。',
    'Brain omitted the requested turn': '大脑漏掉了指令中的转身。',
    'Brain reversed the requested turn': '大脑把转身方向解释反了。',
    'Brain reversed the requested action order': '大脑把动作先后顺序解释反了。',
    'additional requested action was omitted': '大脑遗漏了指令中的后续动作。',
    'a single turn cannot represent multiple requested turns': '指令含有多次转身，返回的目标只包含一次。',
    'walking requires an explicit number of footfalls': '行走目标缺少步数。',
    'turn then walk requires a signed nonzero angle': '转身后前进的目标缺少有效的转角和方向。',
    'describe the missing capability': '待开发动作缺少具体的能力缺口说明。',
    'mission evaluation evidence changed': '本轮验收报告与登记的校验值不一致。',
    'mission qualification trials changed': '验收明细与独立验收报告登记的校验值不一致。',
    'recorded evaluation was modified': '已登记的验收报告校验失败。',
    'mission telemetry checksum mismatch': '遥测文件的校验值与任务记录不一致。',
    'mission telemetry is incomplete': '任务遥测缺少末步记录。',
    'recorded mission attempt was modified': '执行记录的校验值与任务登记不一致。',
    'original mission request was modified': '原始指令文件与登记的校验值不一致。',
    'saved jump is outside its approved scope': '来源任务的审批范围与本次原地跳跃不符。',
    'saved jump evidence is outside its source mission': '跳跃权重或验收记录的位置与来源任务不符。',
    'saved jump lacks a passing replay of the original instruction': '来源任务的原指令重试结果未通过核验。',
    'jump candidate lacks an independent qualification': '跳跃权重与独立验收结果未通过核验。',
    'jump candidate changed': '跳跃权重的校验值与验收记录不一致。',
    'candidate checksum mismatch': '候选模型的校验值与训练记录不一致。',
    'candidate manifest checksum mismatch': '候选文件清单与登记的校验值不一致。',
    'registered artifact was modified': '已登记的模型文件校验失败。',
    'registered motion pair was modified': '已登记的踏步与制动模型校验失败。',
    'registered footstep weights were modified': '已登记的迈步模型权重校验失败。',
    'march gait parent checksum mismatch': '踏步训练所用的父模型校验失败。',
    'march training observation checksum mismatch': '踏步训练所用的示范数据校验失败。',
    'infrastructure failure in independent qualification': '独立步态验收的仿真进程遇到运行错误。',
    'infrastructure failure in turn qualification': '独立转身验收的仿真进程遇到运行错误。',
}

FIELDS = {
    'instruction': '指令原文', 'kind': '动作类型', 'turn_degrees': '转身角度', 'steps': '步数',
    'stride_cm': '步幅', 'first_foot': '起步脚', 'duration_s': '时长', 'surface': '地面类型',
    'unmet': '缺口说明', 'curriculum': '训练课程', 'reason': '选课理由', 'needed_capability': '所需能力',
    'candidate_change': '开发提案', 'measured_outcome': '验收目标', 'executable': '程序路径',
    'model': '模型名称', 'timeout_s': '超时设置', 'daily_call_limit': '每日调用上限',
}


def training_reference_reason(value):
    if match := re.fullmatch(r'unreachable training reference at (\d+(?:\.\d+)?) s', value):
        return f'训练轨迹在 {match[1]} 秒处要求了无法到达的姿态。'
    if match := re.fullmatch(r'IK reference exceeds motion action envelope at t=(\d+(?:\.\d+)?)', value):
        return f'逆运动学参考轨迹在 {match[1]} 秒处超过允许的动作范围。'
    match = re.fullmatch(r'single-step reference exceeds neural action bounds at (\d+(?:\.\d+)?) s: '
                         r'((?:left|right)_(?:hip_pitch|hip_yaw|hip_roll|knee|ankle_pitch|ankle_roll)_joint)'
                         r'=(-?\d+(?:\.\d+)?)', value)
    if match:
        return f'在 {match[1]} 秒处，关节 {match[2]} 的参考输出为 {match[3]}，超出训练允许范围。'
    return None


def _validation_reason(error):
    issues = []
    for item in error.errors(include_input=False, include_context=False, include_url=False):
        field = next((FIELDS[k] for k in item['loc'] if k in FIELDS), None)
        if item['type'] == 'json_invalid':
            issue = '收到的内容不是有效的 JSON。'
        elif item['type'] == 'extra_forbidden':
            issue = '数据含有协议以外的字段。'
        elif field:
            issue = f'缺少「{field}」字段。' if item['type'] == 'missing' else f'「{field}」未通过格式或取值校验。'
        else:
            issue = MESSAGES.get(item['msg'].removeprefix('Value error, '), '数据未通过协议校验。')
        if issue not in issues:
            issues.append(issue)
        if len(issues) == 3:
            break
    return ''.join(issues)


def _http_reason(code):
    meaning = {401: '身份验证失败', 403: '服务拒绝访问', 404: '服务未找到所请求的资源',
               429: '服务限制了本次请求'}.get(code, '请求失败')
    return f'服务返回 HTTP {code}，{meaning}。'


def failure_reason(error):
    """Never interpolate raw exception text, filenames, commands, unknown JSON keys or response bodies."""
    if isinstance(error, CodexExitError):
        detail = _http_reason(error.http_status) if error.http_status else '没有收到可核实的服务端原因。'
        if error.returncode < 0:
            return f'Codex 进程被系统信号 {-error.returncode} 终止。{detail}'
        return f'Codex 进程以退出码 {error.returncode} 结束。{detail}'
    if isinstance(error, subprocess.TimeoutExpired):
        return f'等待推理回复超过 {error.timeout:g} 秒。'
    if isinstance(error, BudgetExceeded):
        return '当天配置的推理调用额度已用完。'
    if isinstance(error, HTTPError):
        return _http_reason(error.code)
    if isinstance(error, URLError):
        return '连接推理服务超时。' if isinstance(error.reason, TimeoutError) else '未能连接到推理服务。'
    if isinstance(error, TimeoutError):
        return '等待操作完成时超时。'
    if isinstance(error, MemoryError):
        return '所需内存不足，操作未能完成。'
    if isinstance(error, ValidationError):
        return _validation_reason(error)
    if isinstance(error, json.JSONDecodeError):
        return f'第 {error.lineno} 行第 {error.colno} 列的 JSON 格式无效。'
    if isinstance(error, KeyError):
        return '缺少所需的配置项或数据字段。'
    if reason := MESSAGES.get(str(error)):
        return reason
    if isinstance(error, FileNotFoundError):
        return '找不到此阶段所需的文件。'
    if isinstance(error, PermissionError):
        return '操作系统拒绝访问此阶段所需的程序或文件。'
    if isinstance(error, OSError) and error.errno is not None:
        return f'操作系统调用失败，系统错误号 {error.errno}。'
    return '此阶段发生异常，未取得可核实的具体原因。'


def record_failure(state, stage, error, *, round_number=None):
    entry = dict(stage=stage, reason=failure_reason(error), error_type=type(error).__name__)
    if round_number is not None:
        entry['round'] = round_number
    state.setdefault('diagnostics', []).append(entry)
