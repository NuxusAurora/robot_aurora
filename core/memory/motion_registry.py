"""Paired gait/brake snapshots and a reversible release history for simulated locomotion."""
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
from io import BytesIO
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory

from core.memory.registry import Registry, sha256


def stepping_available(root: Path) -> bool:
    """Read only the release capability for the planner. Task startup verifies the actual snapshot."""
    uri = (root / 'registry.sqlite3').resolve().as_uri() + '?mode=ro'
    try:
        db = sqlite3.connect(uri, uri=True)
        try:
            row = db.execute('''SELECT e.passed FROM motion_active a JOIN motion_releases r ON a.release_id=r.id
                                JOIN motion_evaluations e ON r.evaluation_id=e.id WHERE a.slot=1''').fetchone()
            return row is not None and row[0] == 1
        finally:
            db.close()
    except sqlite3.OperationalError:
        return False


@dataclass(frozen=True)
class MotionPair:
    id: str
    directory: Path
    gait_sha: str
    stop_sha: str

    @property
    def gait(self):
        return self.directory / 'gait.pt'

    @property
    def stop(self):
        return self.directory / 'stop.pt'

    def load(self):
        # Both actors are decoded from the very bytes whose digests were checked.
        from core.locomotion.phase_policy import PhaseActor
        from core.locomotion.stopping import StopActor
        gait, stop = self.gait.read_bytes(), self.stop.read_bytes()
        if hashlib.sha256(gait).hexdigest() != self.gait_sha or hashlib.sha256(stop).hexdigest() != self.stop_sha:
            raise ValueError('registered motion pair was modified')
        return PhaseActor.load(BytesIO(gait)), StopActor.load(BytesIO(stop), self.gait_sha)


class MotionRegistry:
    def __init__(self, registry: Registry):
        self.registry = registry
        self.root = registry.root / 'motion'
        self.root.mkdir(exist_ok=True)
        with registry.connection() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS motion_pairs (
                    id TEXT PRIMARY KEY, gait_sha TEXT NOT NULL, stop_sha TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS motion_evaluations (
                    id TEXT PRIMARY KEY, pair_id TEXT NOT NULL REFERENCES motion_pairs(id),
                    baseline_release INTEGER REFERENCES motion_releases(id), passed INTEGER NOT NULL,
                    report_path TEXT NOT NULL, report_sha TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS motion_releases (
                    id INTEGER PRIMARY KEY, evaluation_id TEXT NOT NULL REFERENCES motion_evaluations(id),
                    previous INTEGER REFERENCES motion_releases(id));
                CREATE TABLE IF NOT EXISTS motion_active (
                    slot INTEGER PRIMARY KEY CHECK(slot=1), release_id INTEGER REFERENCES motion_releases(id));
            ''')

    def register(self, gait: Path, stop: Path) -> MotionPair:
        with TemporaryDirectory(dir=self.root, prefix='.register-') as tmp:
            staging = Path(tmp) / 'pair'
            staging.mkdir()
            shutil.copyfile(gait, staging / 'gait.pt')
            shutil.copyfile(stop, staging / 'stop.pt')
            gait_sha, stop_sha = sha256(staging / 'gait.pt'), sha256(staging / 'stop.pt')
            pair_id = hashlib.sha256(f'{gait_sha}:{stop_sha}'.encode('ascii')).hexdigest()
            MotionPair(pair_id, staging, gait_sha, stop_sha).load()
            pair = MotionPair(pair_id, self.root / pair_id, gait_sha, stop_sha)
            with self.registry.connection() as db:
                db.execute('BEGIN IMMEDIATE')
                if pair.directory.exists():
                    pair.load()
                else:
                    staging.rename(pair.directory)
                inserted = db.execute('INSERT OR IGNORE INTO motion_pairs VALUES(?,?,?)',
                                      (pair.id, gait_sha, stop_sha))
                if inserted.rowcount:
                    self.registry.event(db, 'motion_registered', {'pair_id': pair.id, 'gait_sha256': gait_sha,
                                                                  'stop_sha256': stop_sha})
            return pair

    def pair(self, pair_id):
        with self.registry.connection() as db:
            row = db.execute('SELECT * FROM motion_pairs WHERE id=?', (pair_id,)).fetchone()
        if row is None:
            raise ValueError('unknown motion pair')
        return MotionPair(row['id'], self.root / row['id'], row['gait_sha'], row['stop_sha'])

    @staticmethod
    def _current(db):
        row = db.execute('SELECT release_id FROM motion_active WHERE slot=1').fetchone()
        return row[0] if row else None

    def release_id(self):
        with self.registry.connection() as db:
            return self._current(db)

    @contextmanager
    def _release_lock(self, mode):
        # Linux releases the lock if a task or publisher exits unexpectedly.
        with (self.root / 'release.lock').open('a+b') as lock:
            fcntl.flock(lock, mode)
            yield

    def _verified_evaluation(self, db, evaluation_id):
        from core.evaluator.locomotion import verify_decision
        row = db.execute('SELECT * FROM motion_evaluations WHERE id=?', (evaluation_id,)).fetchone()
        if row is None or not row['passed']:
            raise ValueError('motion activation requires a passing independent evaluation')
        pair = self.pair(row['pair_id'])
        verify_decision(row, pair)
        return pair

    def _release_pair(self, db, release):
        evaluation_id = db.execute('SELECT evaluation_id FROM motion_releases WHERE id=?', (release,)).fetchone()[0]
        return self._verified_evaluation(db, evaluation_id)

    def active_id(self):
        with self.registry.connection() as db:
            row = db.execute('''SELECT e.pair_id FROM motion_active a JOIN motion_releases r ON a.release_id=r.id
                                JOIN motion_evaluations e ON r.evaluation_id=e.id WHERE a.slot=1''').fetchone()
            return row[0] if row else None

    @contextmanager
    def task_pair(self):
        with self._release_lock(fcntl.LOCK_SH):
            with self.registry.connection() as db:
                release = self._current(db)
                if release is None:
                    raise ValueError('no independently accepted active motion pair')
                pair = self._release_pair(db, release)
            actors = pair.load()
            yield pair, release, actors

    def activate(self, evaluation_id):
        with self._release_lock(fcntl.LOCK_EX), self.registry.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            pair = self._verified_evaluation(db, evaluation_id)
            pair.load()
            current = self._current(db)
            active = None
            if current is not None:
                active = db.execute('''SELECT r.evaluation_id, e.pair_id FROM motion_releases r
                                       JOIN motion_evaluations e ON r.evaluation_id=e.id WHERE r.id=?''',
                                    (current,)).fetchone()
                if active['evaluation_id'] == evaluation_id:
                    return pair.id
            baseline = db.execute('SELECT baseline_release FROM motion_evaluations WHERE id=?',
                                  (evaluation_id,)).fetchone()[0]
            if baseline != current:
                raise ValueError('motion release changed during evaluation; reevaluate')
            if active is not None and active['pair_id'] == pair.id:
                return pair.id
            new = db.execute('INSERT INTO motion_releases(evaluation_id,previous) VALUES(?,?)',
                             (evaluation_id, current)).lastrowid
            db.execute('INSERT INTO motion_active VALUES(1,?) ON CONFLICT(slot) DO UPDATE SET release_id=excluded.release_id',
                       (new,))
            self.registry.event(db, 'motion_activated', {'pair_id': pair.id, 'evaluation_id': evaluation_id,
                                                         'release': new, 'previous_release': current})
            return pair.id

    def rollback(self):
        with self._release_lock(fcntl.LOCK_EX), self.registry.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            current = self._current(db)
            if current is None:
                raise ValueError('no active motion release to roll back')
            previous = db.execute('SELECT previous FROM motion_releases WHERE id=?', (current,)).fetchone()[0]
            pair_id = None
            if previous is not None:
                pair = self._release_pair(db, previous)
                pair.load()
                pair_id = pair.id
            db.execute('UPDATE motion_active SET release_id=? WHERE slot=1', (previous,))
            self.registry.event(db, 'motion_rollback', {'pair_id': pair_id, 'release': previous,
                                                        'previous_release': current})
            return pair_id
