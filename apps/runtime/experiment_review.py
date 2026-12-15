"""Operator decisions and the wall-clock budget for isolated simulation experiments."""
from contextlib import contextmanager
import fcntl
import hashlib
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from tempfile import NamedTemporaryFile

HOUR = 3600
JUMP = 'jump_in_place'


def jump_request(spec, objective=None):
    obj = objective if objective is not None else spec.get('objective') or {}
    from core.interfaces.mission import requested_jump_height, single_jump
    if (obj.get('kind') not in ('jump', 'unmodeled') or spec.get('surface') != 'standard'
            or obj.get('surface') not in (None, 'standard')):
        return False
    if obj.get('kind') == 'jump' and obj.get('unmet'):
        return False
    if any(obj.get(key) is not None for key in ('steps', 'turn_degrees', 'first_foot', 'stride_cm', 'duration_s')):
        return False
    return (obj.get('min_clearance_m') in (None, requested_jump_height(spec['instruction']))
            and single_jump(spec['instruction']))


def review_options(spec, state):
    """The stored plan and original constraints determine which controls are actionable."""
    if state.get('status') == 'awaiting_approval':
        if state.get('offered_experiment') == JUMP:
            return jump_request(spec, state.get('recovered_objective')), True
        return True, True
    if state.get('status') == 'capability_pending' and state.get('capability_proposal'):
        return jump_request(spec, state.get('recovered_objective')), True
    return False, False


def decide(journal, spec, state, decision, *, jump_parent=None):
    approve, reject = review_options(spec, state)
    if decision not in ('approve', 'reject') or not (approve if decision == 'approve' else reject):
        raise ValueError('proposal is no longer available for this decision')
    jump = state.get('offered_experiment') == JUMP or state['status'] == 'capability_pending'
    expected_parent = None
    if jump and decision == 'approve' and jump_parent is None:
        from core.interfaces.mission import requested_jump_height
        if requested_jump_height(spec['instruction']) is not None:
            from apps.runtime.jumps import accepted_jump
            from core.evaluator.jump import DEFAULT_CLEARANCE_M
            prior = accepted_jump(journal, DEFAULT_CLEARANCE_M)
            if prior is not None:
                jump_parent = Path(prior['candidate'])/'actor.npy'
                expected_parent = prior['model']
    if jump_parent is not None:
        if decision != 'approve' or not jump or not jump_request(spec, state.get('recovered_objective')):
            raise ValueError('a jump checkpoint requires approval of a stationary jump')
        from simulation.jump import JumpActor
        source = Path(jump_parent).resolve()
        raw = source.read_bytes()
        if expected_parent is not None and hashlib.sha256(raw).hexdigest() != expected_parent:
            raise ValueError('jump candidate changed')
        JumpActor.from_bytes(raw)
        with NamedTemporaryFile(dir=journal.directory, prefix='jump-parent-', suffix='.npy', delete=False) as snapshot:
            snapshot.write(raw)
            snapshot.flush()
            os.fsync(snapshot.fileno())
        parent = dict(file=Path(snapshot.name).name, sha256=hashlib.sha256(raw).hexdigest(), source=str(source))
    now = time.time()
    review = state['review'] = dict(decision=decision, decided_at=now)
    if decision == 'reject':
        journal.save(state, 'proposal_rejected')
        return
    if jump_parent is not None:
        review['jump_parent'] = parent
    review['approved_plan'] = (state['capability_proposal'] if jump
                               else state['rounds'][-1]['plan'])
    review['deadline'] = now + HOUR
    state['continuous'] = not (jump and spec.get('explicit_round_limit'))
    if jump:
        state['experiment'] = JUMP
        journal.save(state, 'needs_evolution')
    else:
        journal.save(state, 'training')


class ExperimentTimeout(BaseException):
    """Must unwind even through trainers that handle ordinary trial failures."""


class ExperimentInterrupted(BaseException):
    pass


@contextmanager
def deadline_timer(deadline):
    if deadline is None:
        yield
        return
    remaining = deadline - time.time()
    if remaining <= 0:
        raise ExperimentTimeout
    def expired(*_):
        raise ExperimentTimeout
    old = signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, remaining)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def isolated_stage(journal, requests, deadline):
    # The supervisor owns the mission lock. Only this worker can advance the stage.
    command = [sys.executable, '-m', 'apps.runtime.experiment_review', str(journal.registry.root), journal.id, str(journal.lock_fd)]
    remaining = deadline - time.time()
    if remaining <= 0:
        raise ExperimentTimeout
    stop_at = time.monotonic() + remaining
    with subprocess.Popen(command, cwd=Path(__file__).resolve().parents[2], start_new_session=True,
                          pass_fds=(journal.lock_fd,)) as process:
        try:
            while process.poll() is None:
                if time.monotonic() >= stop_at or time.time() >= deadline:
                    raise ExperimentTimeout
                if requests and requests(0):
                    raise ExperimentInterrupted
                time.sleep(max(0., min(.1, stop_at - time.monotonic())))
            if time.monotonic() >= stop_at or time.time() >= deadline:
                raise ExperimentTimeout
            if process.returncode != 0:
                raise RuntimeError('experiment worker failed')
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def stage_main(root, mission, lock_fd):
    from apps.runtime.diagnostics import record_failure
    from apps.runtime.missions import _advance
    from core.interfaces.mission import Objective
    from core.memory.missions import MissionJournal
    from core.memory.registry import Registry
    journal = MissionJournal(Registry(Path(root)), mission)
    if os.getpgrp() != os.getpid():
        raise ValueError('experiment worker requires a private process group')
    if not os.path.samestat(os.fstat(int(lock_fd)), (journal.directory/'mission.lock').stat()):
        raise ValueError('mission lock does not match worker')
    fcntl.flock(int(lock_fd), fcntl.LOCK_EX | fcntl.LOCK_NB)
    spec = journal.original_request()
    state = journal.checkpoint()
    if state['status'] not in ('training', 'qualifying') or state.get('review', {}).get('decision') != 'approve':
        raise ValueError('expected an approved experiment stage')
    obj = Objective.model_validate(state.get('recovered_objective') or spec['objective'])
    if state.get('recovered_objective') and obj.surface:
        spec['surface'] = obj.surface
    # An orphaned trainer and its process pool also stop at the original deadline.
    def expire_group(*_):
        os.killpg(os.getpgrp(), signal.SIGKILL)
    signal.signal(signal.SIGALRM, expire_group)
    signal.setitimer(signal.ITIMER_REAL, max(.000001, state['review']['deadline'] - time.time()))
    try:
        _advance(journal, spec, obj, state, None, False, None)
    except Exception as error:
        stage = state['blocked_stage'] = state['status']
        state['error'] = type(error).__name__
        record_failure(state, stage, error, round_number=state['rounds'][-1]['number'])
        journal.save(state, 'blocked')


if __name__ == '__main__':
    stage_main(*sys.argv[1:])
