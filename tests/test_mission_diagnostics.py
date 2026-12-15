import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from apps.runtime.diagnostics import failure_reason, record_failure
from core.interfaces.mission import Objective
from scripts.run_robot import main


class MissionDiagnosticsTests(unittest.TestCase):
    def test_provider_secrets_and_unknown_validation_keys_never_enter_the_journal(self):
        private = 'private-test-marker'
        with self.assertRaises(ValueError) as validation:
            Objective.model_validate({'kind': private, 'instruction': '抬手', private: private})
        errors = [(validation.exception, '动作类型'), (subprocess.TimeoutExpired([private], 12), '12 秒'),
                  (HTTPError('https://example.invalid/'+private, 403, private, {}, None), 'HTTP 403'),
                  (ValueError(private), '未取得'), (ValueError('Brain changed the requested step count'), '步数')]
        for exc, expected in errors:
            state = {}
            record_failure(state, 'planning', exc, round_number=2)
            entry, = state['diagnostics']
            self.assertEqual((entry['stage'], entry['round']), ('planning', 2))
            self.assertIn(expected, entry['reason'])
            self.assertNotIn(private, json.dumps(state, ensure_ascii=False))

    def test_first_interpretation_failure_reaches_request_and_fallback_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch('scripts.run_robot.interpret_instruction', side_effect=subprocess.TimeoutExpired('private-test', 9)), \
                 redirect_stdout(StringIO()) as output:
                code = main(['--registry', str(root/'memory'), '--output-root', str(root/'episodes'), '抬手'])
            directory, = (root/'memory'/'missions').iterdir()
            spec = json.loads((directory/'request.json').read_bytes())
            attempt = json.loads((directory/'attempt-1.json').read_bytes())
            self.assertEqual((code, spec['brain_error'], attempt['outcome']), (2, 'TimeoutExpired', 'brain_unavailable'))
            self.assertIn('9 秒', spec['brain_reason'])
            self.assertEqual(attempt['reasons'], [spec['brain_reason']])
            self.assertNotIn('private-test', output.getvalue() + str(spec) + str(attempt))

    def test_configuration_failure_keeps_the_file_stage_and_schema_facts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'config.json'
            path.write_text('{"private-test":')
            with redirect_stdout(StringIO()) as output:
                self.assertEqual(main(['--registry', str(Path(tmp)/'memory'), '--brain-config', str(path),
                                       '--plan-only', '站立']), 2)
            spec = json.loads(output.getvalue())
            self.assertIn('读取大脑配置失败', spec['brain_reason'])
            self.assertIn('JSON', spec['brain_reason'])
            self.assertNotIn('private-test', spec['brain_reason'])
