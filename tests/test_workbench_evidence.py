import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from apps.workbench.evidence import evaluation_text, explain
from apps.workbench.records import proposal_sections, read_record, reported_missions


class WorkbenchEvidenceTests(unittest.TestCase):
    def test_rejections_use_only_their_own_verified_report_then_the_matching_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = {'status': 'budget_exhausted', 'rounds': [], 'defects': [{'reasons': ['没有可用模型']}]}
            for n, count in [(1, 4), (2, 1)]:
                path = root / f'round-{n}.json'
                reason = f'confirmed {count} of 5 requested forward steps'
                path.write_text(json.dumps({'passed': False, 'trials': 12, 'failures': [{'seed': n, 'reasons': [reason]}]}))
                decision = dict(report=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                passed=False, id=f'opaque-id-{n}')
                state['rounds'].append(dict(number=n, evaluation=decision, defect=n-1,
                                            plan=dict(curriculum='placement', reason='placement selected for '+reason)))
                state['defects'].append(dict(evidence=str(path), reasons=[reason], failed_phase=dict(
                    index=5, side='left', support_drift_m=n*.001)))
            state['rounds'].append(dict(number=3, defect=2, previous_rejection='opaque-id-1'))
            spec = {'instruction': '走十步'}
            sections = dict(proposal_sections(spec, state))
            one, two = (sections[f'第 {n} 轮 · 独立验收未通过'] for n in (1, 2))
            self.assertIn('实测确认 4 步', one)
            self.assertIn('1.0 毫米', one)
            self.assertIn('实测确认 1 步', two)
            self.assertIn('2.0 毫米', two)
            self.assertIn('第 1 轮', sections['第 3 轮 · 训练结果'])
            self.assertIn('落脚位置', sections['第 1 轮 · 实验方案'])
            self.assertNotIn('opaque-id', str(sections))
            path.write_text('{"passed": false, "reasons": ["tampered"]}')
            two = dict(proposal_sections(spec, state))['第 2 轮 · 独立验收未通过']
            self.assertIn('原始验收报告无法核对', two)
            self.assertIn('实测确认 1 步', two)
            self.assertNotIn('tampered', two)
            path.unlink()
            self.assertEqual(dict(proposal_sections(spec, state))['第 2 轮 · 独立验收未通过'], two)

    def test_measurements_keep_units_phase_and_signed_direction(self):
        text = explain('step 1 left: landing 0.0807 m, requested 0.0700 m')
        self.assertIn('第 1 步（左脚）', text)
        self.assertIn('实测步幅 8.07 厘米，要求 7 厘米', text)
        self.assertIn('预留初态', explain('heldout/forward: recovery failure'))
        self.assertIn('0.42 秒', explain('unreachable training reference at 0.42 s'))
        self.assertEqual(explain('尚无上肢旋转技能'), '尚无上肢旋转技能')

    def test_legacy_errors_remain_searchable_even_without_a_defect(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/'missions'/'old'
            folder.mkdir(parents=True)
            (folder/'request.json').write_text(json.dumps(dict(instruction='转身', brain_error='ValueError')))
            (folder/'state.json').write_text(json.dumps(dict(status='brain_unavailable', brain_retry_error='TimeoutExpired')))
            self.assertEqual(reported_missions(root), [(folder, '转身')])
            sections = dict(proposal_sections(*read_record(folder)))
            self.assertIn('具体原因未记录', sections['首次解释指令失败'])
            self.assertIn('TimeoutExpired', sections['重新解释指令失败记录'])
            self.assertIn('指令解释', sections['当前进展'])
            self.assertIn('无需上报', dict(proposal_sections({'instruction': '站立'}, {'status': 'completed'}))['当前进展'])

    def test_paired_qualification_reports_observed_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'decision.json'
            trials = path.with_name('trials.json')
            trials.write_text(json.dumps({'stop': [{'passed': False, 'reasons': ['hold displacement exceeds 0.015 m']}]}))
            path.write_text(json.dumps(dict(passed=False, trials_sha256=hashlib.sha256(trials.read_bytes()).hexdigest(),
                                            groups={'standard': {'trials': 20, 'passed': 20},
                                                    'stop': {'trials': 72, 'passed': 70, 'support': {
                                                        '0.4': {'double': 18, 'right_airborne': 7}}}})))
            report = dict(report=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), passed=False)
            body = evaluation_text(report, None)
            self.assertIn('制动停稳通过 70/72', body)
            self.assertIn('缺少左脚悬空', body)
            self.assertIn('位移超过 1.5 厘米', body)
            trials.write_text('{}')
            self.assertIn('明细无法核对', evaluation_text(report, None))
