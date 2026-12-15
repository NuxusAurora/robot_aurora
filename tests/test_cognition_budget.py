import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from core.memory.cognition_budget import CallBudget, BudgetExceeded

class BudgetTests(unittest.TestCase):
    def test_unlimited_calls_continue_on_the_existing_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            budget = CallBudget(Path(tmp)/'budget.sqlite3')
            for _ in range(12):
                budget.finish(budget.reserve('sol', 12), 'failed', {})
            def call(_):
                call_id = budget.reserve('sol')
                budget.finish(call_id, 'completed', {'input_tokens': 3, 'output_tokens': 1})
                return call_id
            with ThreadPoolExecutor(max_workers=8) as pool:
                self.assertEqual(len(set(pool.map(call, range(101)))), 101)
            summary = budget.summary()
            self.assertEqual(sum(row['calls'] for row in summary), 113)
            self.assertEqual(sum(row['input_tokens'] or 0 for row in summary), 303)
            self.assertEqual(sum(row['output_tokens'] or 0 for row in summary), 101)

    def test_failed_calls_count_and_usage_is_aggregated(self):
        with tempfile.TemporaryDirectory() as tmp:
            budget = CallBudget(Path(tmp)/'budget.sqlite3')
            first = budget.reserve('sol', 2)
            budget.finish(first, 'failed', {})
            second = budget.reserve('sol', 2)
            budget.finish(second, 'completed', {'input_tokens': 123, 'output_tokens': 45})
            with self.assertRaises(BudgetExceeded):
                budget.reserve('sol', 2)
            self.assertEqual(budget.summary()[0]['calls'], 2)
            self.assertEqual(budget.summary()[0]['input_tokens'], 123)

    def test_concurrent_calls_cannot_exceed_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            budget = CallBudget(Path(tmp)/'budget.sqlite3')
            def reserve(_):
                try:
                    budget.reserve('sol', 3)
                    return 1
                except BudgetExceeded:
                    return 0
            with ThreadPoolExecutor(max_workers=8) as pool:
                self.assertEqual(sum(pool.map(reserve, range(12))), 3)
