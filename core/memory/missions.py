"""Immutable mission inputs and atomically checkpointed progress, serialized per mission."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
from uuid import UUID, uuid4

from core.memory.registry import sha256


def write_json(path, record):
    temp = path.with_name('.' + path.name + '-' + uuid4().hex)
    with temp.open('x') as out:
        json.dump(record, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write('\n')
        out.flush()
        os.fsync(out.fileno())
    temp.replace(path)


class MissionJournal:
    def __init__(self, registry, mission_id):
        if UUID(mission_id).hex != mission_id:
            raise ValueError('invalid mission id')
        self.registry = registry
        self.id = mission_id
        self.directory = registry.root / 'missions' / mission_id
        with registry.connection() as db:
            db.execute('CREATE TABLE IF NOT EXISTS mission_states(id TEXT PRIMARY KEY, state TEXT NOT NULL)')

    @classmethod
    def create(cls, registry, spec):
        journal = cls(registry, uuid4().hex)
        journal.directory.mkdir(parents=True, exist_ok=False)
        path = journal.directory / 'request.json'
        write_json(path, spec)
        state = dict(status='ready', attempts=[], rounds=[], defects=[])
        write_json(journal.directory / 'state.json', state)
        with registry.connection() as db:
            db.execute('INSERT INTO mission_states VALUES(?,?)', (journal.id, json.dumps(state)))
            registry.event(db, 'mission_created', dict(mission=journal.id, request_sha256=sha256(path)))
        return journal

    def original_request(self):
        raw = (self.directory / 'request.json').read_bytes()
        with self.registry.connection() as db:
            row = db.execute("""SELECT payload FROM events WHERE kind='mission_created'
                AND json_extract(payload,'$.mission')=?""", (self.id,)).fetchone()
        if not row or json.loads(row[0])['request_sha256'] != hashlib.sha256(raw).hexdigest():
            raise ValueError('original mission request was modified')
        return json.loads(raw)

    def checkpoint(self):
        with self.registry.connection() as db:
            row = db.execute('SELECT state FROM mission_states WHERE id=?', (self.id,)).fetchone()
        return json.loads(row[0])

    @contextmanager
    def locked(self, *, wait=True):
        with (self.directory / 'mission.lock').open('a+b') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
            spec = self.original_request()
            with self.registry.connection() as db:
                checkpoint = db.execute('SELECT state FROM mission_states WHERE id=?', (self.id,)).fetchone()
            mirror = self.directory / 'state.json'
            state = json.loads(checkpoint[0]) if checkpoint else json.loads(mirror.read_bytes())
            for attempt in state['attempts']:
                if sha256(Path(attempt['evidence'])) != attempt['sha256']:
                    raise ValueError('recorded mission attempt was modified')
            if checkpoint:
                # Recover a crash after the SQLite commit and before the report rename.
                write_json(mirror, state)
            self.lock_fd = lock.fileno()
            try:
                yield spec, state
            finally:
                del self.lock_fd

    def save(self, state, status):
        state['status'] = status
        with self.registry.connection() as db:
            db.execute('INSERT OR REPLACE INTO mission_states VALUES(?,?)',
                       (self.id, json.dumps(state, allow_nan=False)))
            self.registry.event(db, 'mission_transition', dict(mission=self.id, status=status,
                                attempts=len(state['attempts']), rounds=len(state['rounds'])))
            if status in ('capability_pending', 'needs_evolution') and state['defects']:
                self.registry.event(db, 'evolver_defect', dict(mission=self.id, defect=state['defects'][-1]))
        write_json(self.directory / 'state.json', state)
