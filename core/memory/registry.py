"""Local SQLite audit ledger and immutable model snapshots, with atomic activation."""
import hashlib
import json
import shutil
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


def sha256(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

class Registry:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / 'models').mkdir(exist_ok=True)
        with self.connection() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS models (
                    id TEXT PRIMARY KEY, actor_sha TEXT NOT NULL, checkpoint_sha TEXT NOT NULL,
                    training_sha TEXT NOT NULL, created TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS evaluations (
                    id TEXT PRIMARY KEY, model_id TEXT NOT NULL REFERENCES models(id),
                    baseline_id TEXT REFERENCES models(id), passed INTEGER NOT NULL,
                    report_path TEXT NOT NULL, report_sha TEXT NOT NULL, created TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS active (slot INTEGER PRIMARY KEY CHECK(slot=1),
                    model_id TEXT NOT NULL REFERENCES models(id));
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, payload TEXT NOT NULL,
                    created TEXT NOT NULL);
            ''')

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.root / 'registry.sqlite3', timeout=30)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        try:
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def event(db, kind, payload):
        db.execute('INSERT INTO events(kind,payload,created) VALUES(?,?,?)',
                   (kind, json.dumps(payload, allow_nan=False), datetime.now(timezone.utc).isoformat()))

    def record(self, kind, payload):
        with self.connection() as db:
            self.event(db, kind, payload)

    def register(self, candidate: Path) -> str:
        from core.cerebellum.policy import StandingActor
        candidate = candidate.resolve()
        manifest = json.loads((candidate / 'training.json').read_bytes())
        for name in ('actor.pt', 'ppo.zip'):
            if sha256(candidate / name) != manifest['sha256'][name]:
                raise ValueError('candidate manifest checksum mismatch')
        StandingActor.load(candidate / 'actor.pt')
        model_id = uuid4().hex
        destination = self.root / 'models' / model_id
        destination.mkdir(exist_ok=False)
        for name in ('actor.pt', 'ppo.zip', 'training.json'):
            with (destination / name).open('xb') as output, (candidate / name).open('rb') as source:
                shutil.copyfileobj(source, output)
        for name in ('actor.pt', 'ppo.zip'):
            if sha256(destination / name) != manifest['sha256'][name]:
                raise ValueError('candidate changed during registration')
        if json.loads((destination / 'training.json').read_bytes()) != manifest:
            raise ValueError('manifest changed during registration')
        with self.connection() as db:
            db.execute('INSERT INTO models VALUES(?,?,?,?,?)',
                       (model_id, sha256(destination/'actor.pt'), sha256(destination/'ppo.zip'),
                        sha256(destination/'training.json'), datetime.now(timezone.utc).isoformat()))
            self.event(db, 'registered', {'model_id': model_id, 'source': str(candidate)})
        return model_id

    def model(self, model_id: str) -> Path:
        with self.connection() as db:
            row = db.execute('SELECT * FROM models WHERE id=?', (model_id,)).fetchone()
        if row is None:
            raise ValueError('unknown model')
        directory = self.root / 'models' / row['id']
        for name, column in (('actor.pt', 'actor_sha'), ('ppo.zip', 'checkpoint_sha'), ('training.json', 'training_sha')):
            if sha256(directory/name) != row[column]:
                raise ValueError('registered artifact was modified')
        return directory

    def active_id(self):
        with self.connection() as db:
            row = db.execute('SELECT model_id FROM active WHERE slot=1').fetchone()
        return row[0] if row else None

    def history(self):
        with self.connection() as db:
            return [dict(row) for row in db.execute('SELECT * FROM events ORDER BY id')]

    def activate(self, evaluation_id: str):
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            evaluation = db.execute('SELECT * FROM evaluations WHERE id=?', (evaluation_id,)).fetchone()
            if evaluation is None or not evaluation['passed']:
                raise ValueError('activation requires a passing independent evaluation')
            report_path = Path(evaluation['report_path'])
            if sha256(report_path) != evaluation['report_sha']:
                raise ValueError('evaluation report was modified')
            report = json.loads(report_path.read_bytes())
            from core.evaluator.service import POLICY_VERSION, verify_evidence, decide
            if report['policy_version'] != POLICY_VERSION or report['model_id'] != evaluation['model_id']:
                raise ValueError('incompatible evaluation')
            if (report['passed'] is not True or report['baseline_id'] != evaluation['baseline_id']
                    or not decide(report['groups']['candidate'], report['groups']['baseline'] or None)[0]):
                raise ValueError('evaluation decision is inconsistent')
            verify_evidence(report)
            model_id = evaluation['model_id']
            self.model(model_id)
            current = db.execute('SELECT model_id FROM active WHERE slot=1').fetchone()
            current = current[0] if current else None
            if current != evaluation['baseline_id']:
                raise ValueError('active baseline changed; reevaluation required')
            if current is not None:
                self.model(current)
            db.execute('INSERT INTO active VALUES(1,?) ON CONFLICT(slot) DO UPDATE SET model_id=excluded.model_id',
                       (model_id,))
            self.event(db, 'activated', {'model_id': model_id, 'previous': current, 'evaluation_id': evaluation_id})
        return model_id

    def rollback(self):
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute("SELECT payload FROM events WHERE kind IN ('activated','rollback') ORDER BY id DESC LIMIT 1").fetchone()
            if row is None or not (previous := json.loads(row[0])['previous']):
                raise ValueError('no previous accepted version')
            current = db.execute('SELECT model_id FROM active WHERE slot=1').fetchone()[0]
            self.model(previous)
            db.execute('UPDATE active SET model_id=? WHERE slot=1', (previous,))
            self.event(db, 'rollback', {'model_id': previous, 'previous': current})
        return previous
