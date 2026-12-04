import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from core.memory.registry import Registry, sha256
from core.evaluator.service import SCENARIOS, SPLITS, POLICY_VERSION, decide, evaluate_candidate

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE = ROOT/'evolution/candidates/nb03-20261204T152921Z-c6eb03ec'

def good_groups():
    return {s: {arm: {'trials': 100 if s == 'static' else 5,
                      'completed': 100 if s == 'static' else 5, 'recovered': 0 if s == 'static' else 5,
                      'guardian_stops': 0, 'falls': 0, 'mean_rms_tilt_rad': .01,
                      'median_recovery_s': None if s == 'static' else .2}
                for arm in ('actor', 'zero')} for s in SCENARIOS}

class EvaluationTests(unittest.TestCase):
    def test_reject_any_safety_failure_or_regression(self):
        good = {split: good_groups() for split in SPLITS}
        self.assertTrue(decide(good, good)[0])
        for metric, value in (('guardian_stops', 1), ('falls', 1), ('completed', 4), ('recovered', 4),
                              ('mean_rms_tilt_rad', .02), ('median_recovery_s', .5), ('trials', 4)):
            bad = copy.deepcopy(good)
            bad['heldout']['left']['actor'][metric] = value
            self.assertFalse(decide(bad, good)[0], metric)

    def test_registration_snapshot_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = Registry(Path(tmp))
            a, b = registry.register(CANDIDATE), registry.register(CANDIDATE)
            self.assertNotEqual(a, b)
            self.assertEqual(sha256(registry.model(a)/'actor.pt'), sha256(CANDIDATE/'actor.pt'))
            with self.assertRaises(ValueError):
                registry.activate('made-up-pass')
            with self.assertRaises(ValueError):
                registry.rollback()
            (registry.model(a)/'actor.pt').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'modified'):
                registry.model(a)
            self.assertIsNone(registry.active_id())

    def test_independent_evaluation_activation_staleness_rollback_and_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry = Registry(root/'memory')
            ids = [registry.register(CANDIDATE) for _ in range(3)]
            def fake_evaluate(actor, output, *args):
                output.mkdir(parents=True)
                (output/'summary.json').write_text('{}')
                (output/'trials.jsonl').write_text('{}\n')
                return output
            with patch('core.evaluator.service.evaluate', side_effect=fake_evaluate), \
                 patch('core.evaluator.service.audit_trials', return_value=good_groups()):
                first = evaluate_candidate(registry, ids[0], root/'reports')
                stale = evaluate_candidate(registry, ids[2], root/'reports')
                registry.activate(first)
                with self.assertRaisesRegex(ValueError, 'baseline changed'):
                    registry.activate(stale)
                second = evaluate_candidate(registry, ids[1], root/'reports')
                registry.activate(second)
            self.assertEqual(registry.active_id(), ids[1])
            self.assertEqual(registry.rollback(), ids[0])
            self.assertEqual(registry.rollback(), ids[1])
            # Corrupt report after assessment: it can no longer authorize activation.
            with registry.connection() as db:
                report = Path(db.execute('SELECT report_path FROM evaluations WHERE id=?', (second,)).fetchone()[0])
            report.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'report was modified'):
                registry.activate(second)
            self.assertEqual(registry.active_id(), ids[1])

    def test_rejected_candidate_cannot_activate(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = Registry(Path(tmp)/'memory')
            model = registry.register(CANDIDATE)
            def fake_evaluate(actor, output, *args):
                output.mkdir(parents=True)
                (output/'summary.json').write_text('{}')
                (output/'trials.jsonl').write_text('{}')
                return output
            bad = good_groups()
            bad['static']['actor']['guardian_stops'] = 1
            with patch('core.evaluator.service.evaluate', side_effect=fake_evaluate), \
                 patch('core.evaluator.service.audit_trials', return_value=bad):
                evaluation = evaluate_candidate(registry, model, Path(tmp)/'reports')
            with self.assertRaises(ValueError):
                registry.activate(evaluation)
            self.assertIsNone(registry.active_id())

    def test_real_audit_rejects_duplicate_missing_and_corrupt_trials(self):
        import hashlib
        from core.evaluator.service import audit_trials
        source = ROOT/'artifacts/reports/nb03/trials-20261204T153349Z-3cf8dd8d'
        self.assertEqual(audit_trials(source, CANDIDATE/'actor.pt', 90000)['static']['actor']['completed'], 100)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            summary = json.loads((source/'summary.json').read_bytes())
            raw = (source/'trials.jsonl').read_bytes()
            rows = raw.splitlines()
            for changed in (b'\n'.join(rows[:-1])+b'\n', b'\n'.join(rows[:-1]+[rows[0]])+b'\n'):
                summary['trials_sha256'] = hashlib.sha256(changed).hexdigest()
                (root/'summary.json').write_text(json.dumps(summary))
                (root/'trials.jsonl').write_bytes(changed)
                with self.assertRaisesRegex(ValueError, 'incomplete or duplicated'):
                    audit_trials(root, CANDIDATE/'actor.pt', 90000)
            summary['trials_sha256'] = 'wrong'
            (root/'summary.json').write_text(json.dumps(summary))
            with self.assertRaisesRegex(ValueError, 'checksum'):
                audit_trials(root, CANDIDATE/'actor.pt', 90000)

    def test_evidence_tamper_invalidates_activation(self):
        from core.evaluator.service import verify_evidence
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'trial.json'
            path.write_text('{}')
            report = {'evidence_sha256': {str(path): sha256(path)}}
            verify_evidence(report)
            path.write_text('{"modified":true}')
            with self.assertRaisesRegex(ValueError, 'evidence was modified'):
                verify_evidence(report)

    def test_accepted_baseline_reuse_reaudits_real_raw_evidence(self):
        import shutil
        from core.evaluator.service import accepted_baseline_evidence
        source = ROOT/'artifacts/reports/nb03/trials-20261204T153349Z-3cf8dd8d'
        # Use the archived real suite with its actual seed; production constants stay untouched.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry = Registry(root/'memory')
            model = registry.register(CANDIDATE)
            trial = root/'evaluation/candidate/fixed/trials'
            shutil.copytree(source, trial)
            groups = {'fixed': json.loads((trial/'summary.json').read_bytes())['groups']}
            evidence = {str(trial/name): sha256(trial/name) for name in ('summary.json', 'trials.jsonl')}
            report = root/'evaluation/decision.json'
            report.write_text(json.dumps({'policy_version': POLICY_VERSION, 'groups': {'candidate': groups},
                                          'evidence_sha256': evidence}))
            with registry.connection() as db:
                db.execute('INSERT INTO evaluations VALUES(?,?,?,?,?,?,?)',
                           ('accepted', model, None, 1, str(report), sha256(report), 'test'))
            with patch('core.evaluator.service.SPLITS', {'fixed': 90000}):
                reused = accepted_baseline_evidence(registry, model)
                self.assertEqual(reused[0], groups)
                self.assertEqual(reused[2], 'accepted')
                (trial/'trials.jsonl').write_text('modified')
                with self.assertRaisesRegex(ValueError, 'evidence was modified'):
                    accepted_baseline_evidence(registry, model)
