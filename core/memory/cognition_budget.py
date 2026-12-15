"""Record every cognition call and enforce an optional shared UTC-day limit."""
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

class BudgetExceeded(RuntimeError):
    pass

class CallBudget:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.execute('CREATE TABLE IF NOT EXISTS calls (id INTEGER PRIMARY KEY, day TEXT NOT NULL, '
                       'model TEXT NOT NULL, status TEXT NOT NULL, input_tokens INTEGER, output_tokens INTEGER)')

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=10)
        try:
            with db:
                yield db
        finally:
            db.close()

    def reserve(self, model: str, limit: int | None = None) -> int:
        if limit is not None and (type(limit) is not int or not 1 <= limit <= 100):
            raise ValueError('daily call limit must be null or in [1, 100]')
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            day = datetime.now(timezone.utc).date().isoformat()
            if limit is not None:
                count = db.execute('SELECT COUNT(*) FROM calls WHERE day=?', (day,)).fetchone()[0]
                if count >= limit:
                    raise BudgetExceeded('daily cognition call budget exhausted')
            return db.execute('INSERT INTO calls(day,model,status) VALUES(?,?,?)',
                              (day, model, 'started')).lastrowid

    def finish(self, call_id: int, status: str, usage: dict):
        values = [usage.get(name) for name in ('input_tokens', 'output_tokens')]
        if any(v is not None and (type(v) is not int or v < 0) for v in values):
            raise ValueError('invalid usage counters')
        with self.connection() as db:
            db.execute('UPDATE calls SET status=?,input_tokens=?,output_tokens=? WHERE id=?',
                       (status, *values, call_id))

    def summary(self):
        with self.connection() as db:
            return [dict(zip(('day', 'model', 'calls', 'input_tokens', 'output_tokens'), row))
                    for row in db.execute('SELECT day,model,COUNT(*),SUM(input_tokens),SUM(output_tokens) '
                                          'FROM calls GROUP BY day,model ORDER BY day')]
