"""Ask the configured Brain to analyze verified failure evidence and emit a defect report."""
import argparse
import json
import sys
from pathlib import Path
from uuid import uuid4
ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))
from apps.brain_service.factory import configured_service, DEFAULT_CONFIG
from core.interfaces.brain import BrainRequest
from evolution.diagnosis.evidence import report_from_trials
from simulation.mujoco_env import MujocoEnv

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trials', type=Path)
    parser.add_argument('--output-root', type=Path, default=ROOT/'artifacts/reports/brain')
    parser.add_argument('--brain-config', type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    facts = report_from_trials(args.trials)
    request = BrainRequest(instruction='分析已校验的失败证据，生成非空能力缺陷报告供 Evolver 训练站立小脑。'
                           '保留证据引用和全部回归要求。停止当前任务；不要声称已完成训练或修复。',
                           state=MujocoEnv('diagnosis').last_verified_sample.state,
                           experiment_summary=facts.model_dump_json())
    service = configured_service(args.brain_config)
    reply = service.plan(request)
    directory = args.output_root/uuid4().hex
    directory.mkdir(parents=True, exist_ok=False)
    (directory/'source.json').write_text(json.dumps({'backend': type(service).__name__,
                                                   'requested_model': service.config.model}, indent=2))
    (directory/'request.json').write_text(request.model_dump_json(indent=2))
    (directory/'reply.json').write_text(reply.model_dump_json(indent=2))
    if reply.defect is None:
        raise RuntimeError('Brain produced no valid defect; nothing submitted to training')
    # Require exact source citations, so hallucinated evidence cannot become a training proposal.
    if reply.defect.evidence != facts.evidence:
        raise ValueError('Brain changed the verified evidence references')
    (directory/'defect.json').write_text(reply.defect.model_dump_json(indent=2))
    print(directory/'defect.json')

if __name__ == '__main__':
    main()
