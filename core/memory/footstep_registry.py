"""Immutable foot-policy pairs, independently qualified per surface and step length."""
from contextlib import contextmanager
import fcntl
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from core.locomotion.footsteps import FootActor, SIDES
from core.memory.registry import sha256


class FootstepRegistry:
    roles = SIDES
    load_actor = staticmethod(FootActor.load)

    @staticmethod
    def verify_decision(row, stride):
        from core.evaluator.footstep_release import verify
        verify(row, stride)

    def __init__(self, registry):
        self.registry = registry
        self.root = registry.root/'footsteps'
        self.root.mkdir(exist_ok=True)
        with registry.connection() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS foot_pairs(id TEXT PRIMARY KEY, stride REAL, hashes TEXT);
                CREATE TABLE IF NOT EXISTS foot_evaluations(id TEXT PRIMARY KEY, model TEXT REFERENCES foot_pairs(id),
                    surface TEXT, baseline INTEGER, passed INTEGER, report TEXT, digest TEXT);
                CREATE TABLE IF NOT EXISTS foot_releases(id INTEGER PRIMARY KEY, evaluation TEXT REFERENCES foot_evaluations(id),
                    surface TEXT, stride REAL, previous INTEGER REFERENCES foot_releases(id));
                CREATE TABLE IF NOT EXISTS foot_active(surface TEXT, stride REAL, release INTEGER REFERENCES foot_releases(id),
                    PRIMARY KEY(surface,stride));
            ''')

    @contextmanager
    def lock(self, mode):
        with (self.root/'release.lock').open('a+b') as f:
            fcntl.flock(f, mode)
            yield

    def register(self, path):
        manifest = json.loads((path/'training.json').read_bytes())
        stride, hashes = manifest['stride_m'], manifest['sha256']
        key = hashlib.sha256(json.dumps([stride, *(hashes[s] for s in self.roles)]).encode()).hexdigest()
        with TemporaryDirectory(dir=self.root) as tmp:
            staging = Path(tmp)/'snapshot'
            staging.mkdir()
            for side in self.roles:
                data = (path/f'{side}.pt').read_bytes()
                if hashlib.sha256(data).hexdigest() != hashes[side]:
                    raise ValueError('candidate checksum mismatch')
                self.load_actor(BytesIO(data), side, stride)
                (staging/f'{side}.pt').write_bytes(data)
            with self.registry.connection() as db:
                db.execute('BEGIN IMMEDIATE')
                if not (self.root/key).exists():
                    staging.rename(self.root/key)
                inserted = db.execute('INSERT OR IGNORE INTO foot_pairs VALUES(?,?,?)',(key,stride,json.dumps(hashes)))
                if inserted.rowcount:
                    self.registry.event(db,'footsteps_registered',dict(model=key,stride_m=stride,sha256=hashes))
        self.load(key)
        return key

    def load(self, key):
        with self.registry.connection() as db:
            row = db.execute('SELECT * FROM foot_pairs WHERE id=?',(key,)).fetchone()
        if row is None:
            raise ValueError('unknown footstep pair')
        hashes = json.loads(row['hashes'])
        actors = {}
        for side in self.roles:
            payload = (self.root/row['id']/f'{side}.pt').read_bytes()
            if hashlib.sha256(payload).hexdigest() != hashes[side]:
                raise ValueError('registered footstep weights were modified')
            actors[side] = self.load_actor(BytesIO(payload), side, row['stride'])
        return actors, row['stride']

    def lookup(self, surface, stride, *, exact=False):
        with self.registry.connection() as db:
            row = db.execute('''SELECT a.surface,a.stride,a.release,e.model,e.id AS evaluation
                FROM foot_active a JOIN foot_releases r ON a.release=r.id
                JOIN foot_evaluations e ON e.id=r.evaluation
                WHERE a.surface=? AND e.passed=1 ORDER BY ABS(a.stride-?),a.release DESC LIMIT 1''',
                (surface,stride)).fetchone()
        if row is None or (exact and row['stride'] != stride):
            return None
        return dict(row)

    def verified(self, db, evaluation):
        row = db.execute('SELECT * FROM foot_evaluations WHERE id=?',(evaluation,)).fetchone()
        if row is None or not row['passed'] or sha256(Path(row['report'])) != row['digest']:
            raise ValueError('footstep release requires intact independent acceptance')
        actors, stride = self.load(row['model'])
        self.verify_decision(row, stride)
        return row, actors, stride

    @contextmanager
    def pinned(self, surface, stride, *, exact=False, optional=False):
        with self.lock(fcntl.LOCK_SH), self.registry.connection() as db:
            release = self.lookup(surface,stride,exact=exact)
            if release is None:
                if optional:
                    yield None
                    return
                raise ValueError('footstep skill is unavailable')
            _, actors, _ = self.verified(db,release['evaluation'])
            yield release, actors

    def activate(self, evaluation):
        with self.lock(fcntl.LOCK_EX), self.registry.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            ev, _, stride = self.verified(db,evaluation)
            key = (ev['surface'],stride)
            current = self.lookup(*key,exact=True)
            if current and current['evaluation'] == evaluation:
                return current['release']
            previous = current['release'] if current else None
            if ev['baseline'] != previous:
                raise ValueError('footstep baseline changed during evaluation')
            release = db.execute('INSERT INTO foot_releases(evaluation,surface,stride,previous) VALUES(?,?,?,?)',
                                 (evaluation,*key,previous)).lastrowid
            db.execute('INSERT OR REPLACE INTO foot_active VALUES(?,?,?)',(*key,release))
            self.registry.event(db,'footsteps_activated',dict(release=release,evaluation=evaluation,previous=previous))
        return release

    def rollback(self, surface, stride):
        with self.lock(fcntl.LOCK_EX), self.registry.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            current = self.lookup(surface,stride,exact=True)
            if current is None:
                raise ValueError('no active footstep release for this surface and stride')
            previous = db.execute('SELECT previous FROM foot_releases WHERE id=?',(current['release'],)).fetchone()[0]
            if previous is not None:
                ev = db.execute('SELECT evaluation FROM foot_releases WHERE id=?',(previous,)).fetchone()[0]
                self.verified(db,ev)
            db.execute('UPDATE foot_active SET release=? WHERE surface=? AND stride=?',(previous,surface,stride))
            self.registry.event(db,'footsteps_rolled_back',dict(surface=surface,stride=stride,release=previous))
        return previous


class TurnWalkRegistry(FootstepRegistry):
    """Pin the pivot and both foot policies as one release with its own acceptance ledger."""
    roles = ('pivot', *SIDES)

    def __init__(self, registry):
        from core.memory.registry import Registry
        super().__init__(Registry(registry.root / 'turn_walk'))

    @staticmethod
    def load_actor(file, role, stride):
        from core.locomotion.pivot import PivotActor
        return PivotActor.load(file) if role == 'pivot' else FootActor.load(file, role, stride)

    @staticmethod
    def verify_decision(row, stride):
        from core.evaluator.turn_release import verify
        verify(row, stride)
