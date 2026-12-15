"""Supervise an immutable instruction from attempted execution through evaluation and replay."""
import hashlib
import json
import time
from pathlib import Path
from uuid import uuid4

from apps.evolution_service.motor import (CurriculumExhausted, Proposal, propose_capability,
                                          propose_experiment, receive_defect, train_candidate)
from apps.runtime.experiment_review import (JUMP, ExperimentInterrupted, ExperimentTimeout, deadline_timer,
                                            decide, isolated_stage, jump_request)
from apps.runtime.diagnostics import record_failure, training_reference_reason
from apps.runtime.jumps import accepted_jump, replay_jump, reuse_before_training
from apps.runtime.qualification import activate, qualify, register_candidate
from apps.runtime.tasks import execute_goal
from core.evaluator.mission import episode_verdict
from core.evaluator.walking import verdict
from core.evaluator.turning import verdict as turn_verdict
from core.interfaces.brain import Goal
from core.interfaces.mission import Objective, check_interpretation, measurable_turn_walk, requested_jump_height, requested_turn
from core.memory.footstep_registry import FootstepRegistry, TurnWalkRegistry
from core.memory.missions import write_json
from core.memory.motion_registry import stepping_available
from core.memory.registry import sha256
from simulation.walking import walk


def limits(objective, surface):
    if objective.unmet:
        return objective.unmet
    if objective.kind == 'jump':
        if not jump_request(dict(instruction=objective.instruction, surface=surface), objective.model_dump()):
            return '已验收范围为标准平地上的一次原地双脚跳跃。'
        return None
    if objective.kind == 'turn_then_walk' and (surface != 'standard' or not 15 <= abs(objective.turn_degrees) <= 180):
        return 'turn and walk curriculum covers standard level ground and 15–180 degrees'
    if objective.kind in ('walk', 'turn_then_walk'):
        if objective.duration_s is not None:
            return 'walking at a requested time or cadence needs a timing curriculum'
        if not (1 <= objective.steps <= 20 and .055 <= objective.stride <= .11):
            return 'walk curriculum supports 1–20 footfalls and 5.5–11 cm landing leads'
    if objective.kind in ('stand', 'step_in_place', 'stop'):
        if not .002 <= objective.seconds <= 30 or abs(objective.seconds*500 - round(objective.seconds*500)) > 1e-8:
            return 'requested duration is outside the executable 2 ms clock or 30 s horizon'
    if (objective.kind in ('stand', 'stop') and surface != 'standard'
            or objective.kind == 'step_in_place' and surface == 'uneven'):
        return 'no qualified terrain curriculum for this skill and surface'
    return None


def _phase_at_failure(row, reasons):
    turn = row.get('turn')
    if turn and (turn['handoff'] is None or any('pivot' in reason or 'heading' in reason for reason in reasons)):
        bad_swing = next((s for s in turn['swings'] if s['support_loss_ticks'] or s['max_clear_ticks'] < 50), None)
        return dict(stage='turn', requested_degrees=row['requested_degrees'], handoff=turn['handoff'],
                    max_center_drift_m=turn['max_center_drift_m'], failed_swing=bad_swing)
    for i, phase in enumerate(row['phases'], 1):
        if any(reason.startswith(f'step {i} ') for reason in reasons) or (row['failure'] and i == len(row['phases'])):
            return dict(index=i, side=phase['side'], support_loss_ticks=phase['support_loss_ticks'],
                        support_drift_m=phase['support_drift_m'], ground_rise_m=row['ground_inputs_m'][i-1],
                        min_height_m=phase.get('min_height_m', row.get('min_height')),
                        peak_tilt_rad=phase.get('peak_tilt_rad', row.get('max_tilt')),
                        flights=[{k: f[k] for k in ('peak_m','airborne_dx_m','lead_m',
                                 'landing_orientation','landing_velocity_m_s') if k in f} for f in phase['flights']][:24])
    return None


def attempt(journal, spec, objective, viewer, requests):
    registry = journal.registry
    surface = spec['surface']
    if objective is None:
        fallback = Goal(skill='stop', goal='Hold safely after unavailable interpretation', max_duration=1.)
        try:
            path = execute_goal(fallback, registry, Path(spec['output_root']), viewer, requests=requests, mission_id=journal.id)
        except Exception as error:
            path = getattr(error,'episode_directory',None)
            if path and json.loads((path/'run.json').read_bytes())['status'] in ('viewer_closed','operator_stopped'):
                return dict(outcome='interrupted', reasons=['operator interrupted fallback stop'], fallback_episode=str(path))
            raise
        return dict(outcome='brain_unavailable', reasons=[spec.get('brain_reason') or spec['brain_error']],
                    fallback_episode=str(path))
    if objective.kind in ('jump', 'unmodeled') and jump_request(spec, objective.model_dump()):
        candidate = accepted_jump(journal)
        if candidate is None:
            return dict(outcome='unsupported', reasons=['本地尚无通过本次高度验收并成功重放原指令的跳跃小脑。'])
        return replay_jump(candidate, spec['seed'], viewer, requests, requested_jump_height(spec['instruction']))
    if reason := limits(objective, surface):
        return dict(outcome='unsupported', reasons=[reason])
    if objective.kind in ('walk', 'turn_then_walk'):
        turning = objective.kind == 'turn_then_walk'
        store = TurnWalkRegistry(registry) if turning else FootstepRegistry(registry)
        with store.pinned(surface, objective.stride, optional=True) as accepted:
            if accepted is None:
                missing = 'turn and footstep bundle' if turning else 'footstep pair'
                return dict(outcome='missing', reasons=[f'no accepted {missing} on requested surface'])
            release, actors = accepted
            row = walk(actors, objective.steps, objective.leading, release['stride'], surface=surface,
                       seed=spec['seed'], viewer=viewer, requests=requests,
                       **({'turn_degrees': objective.turn_degrees} if turning else {}))
        parameters = (objective.steps, objective.leading, objective.stride)
        reasons = turn_verdict(row, objective.turn_degrees, *parameters) if turning else verdict(row, *parameters)
        outcome = 'interrupted' if row['interrupted'] else 'failed' if reasons else 'passed'
        if not row['interrupted'] and row.get('failure_type') == 'runtime':
            outcome = 'runtime_error'
        return dict(outcome=outcome, reasons=reasons, release=release, measurements=row,
                    failed_phase=_phase_at_failure(row, reasons))
    if objective.kind == 'stand' and registry.active_id() is None:
        return dict(outcome='missing', reasons=['no accepted standing model'])
    if objective.kind == 'step_in_place' and not stepping_available(registry.root):
        return dict(outcome='missing', reasons=['no accepted marching and braking pair'])
    goal = Goal(goal=objective.instruction, skill=objective.kind, max_duration=objective.seconds)
    try:
        path = execute_goal(goal, registry, Path(spec['output_root']), viewer, surface=surface,
                            requests=requests, mission_id=journal.id)
    except Exception as error:
        path = getattr(error, 'episode_directory', None)
        if path is None:
            raise
    outcome, reasons, measured = episode_verdict(path, objective)
    return dict(outcome=outcome, reasons=reasons, measurements=measured)


def _finished_candidate(directory, kind):
    pattern = {'walk': 'work-*/training.json', 'turn_then_walk': 'work-*/training.json', 'stand': 'work-*/nb03-*/training.json',
               'step_in_place': 'work-*/brake/training.json'}[kind]
    for file in sorted(directory.glob(pattern)):
        return file.parents[1] if kind == 'step_in_place' else file.parent
    return None


def run_mission(journal, *, config=None, viewer=False, requests=None, additional_rounds=0,
                resume=False, interpret_again=None, continue_training=False, decision=None, jump_parent=None):
    if jump_parent is not None and decision != 'approve':
        raise ValueError('supply a jump checkpoint when approving the experiment')
    with journal.locked(wait=decision is None) as (spec, state):
        if decision:
            decide(journal, spec, state, decision, jump_parent=jump_parent)
        if state['status'] in ('proposal_rejected', 'training_timed_out'):
            return state
        raw = state.get('recovered_objective') or spec['objective']
        obj = Objective.model_validate(raw) if raw else None
        if resume and state['status'] == 'capability_pending' and obj and obj.kind == 'unmodeled':
            revised = measurable_turn_walk(obj)
            if revised is None and requested_turn(spec['instruction']) and interpret_again:
                try:
                    revised = check_interpretation(interpret_again(spec['instruction']), spec['instruction'])
                except Exception as error:
                    state['brain_retry_error'] = type(error).__name__
                    record_failure(state, 'interpretation_retry', error)
                    journal.save(state, 'capability_pending')
                    return state
            if revised and revised.kind == 'turn_then_walk' and not limits(revised, spec['surface']):
                obj = revised
                state['recovered_objective'] = obj.model_dump()
                journal.save(state, 'ready')
        if resume and state['status'] == 'brain_unavailable' and interpret_again:
            try:
                obj = check_interpretation(interpret_again(spec['instruction']), spec['instruction'])
            except Exception as error:
                state['brain_retry_error'] = type(error).__name__
                record_failure(state, 'interpretation_retry', error)
                journal.save(state, 'brain_unavailable')
                return state
            state['recovered_objective'] = obj.model_dump()
            journal.save(state, 'ready')
        if state.get('recovered_objective') and obj.surface:
            if spec.get('surface_override') and obj.surface != spec['surface_override']:
                raise ValueError('recovered task conflicts with the requested surface')
            spec['surface'] = obj.surface
        if resume and state['status'] == 'blocked' and 'blocked_stage' in state:
            journal.save(state, state['blocked_stage'])
        if continue_training:
            state['continuous'] = True
            journal.save(state, 'needs_evolution' if state['status'] == 'budget_exhausted' else state['status'])
        if additional_rounds:
            if not 1 <= additional_rounds <= 8 or state['status'] != 'budget_exhausted':
                raise ValueError('extend only an exhausted mission by 1–8 rounds')
            state['extra_rounds'] = state.get('extra_rounds', 0) + additional_rounds
            journal.save(state, 'needs_evolution')
        if resume and state['status'] == 'planner_unavailable':
            journal.save(state, 'planning')
        if resume and state['status'] == 'capability_pending' and state.get('capability_planner_error'):
            journal.save(state, 'capability_review')
        phases = {'ready', 'needs_evolution', 'capability_review', 'planning', 'training', 'qualifying', 'evaluated'}
        if state.get('review', {}).get('deadline'):
            phases.add('planner_unavailable')
        while state['status'] in phases:
            if requests and requests(0):
                journal.save(state, 'interrupted')
                break
            try:
                if state['status'] == 'capability_review' and obj and obj.kind == 'unmodeled':
                    recovered = measurable_turn_walk(obj)
                    if recovered and not limits(recovered, spec['surface']):
                        obj = check_interpretation(recovered, spec['instruction'])
                        state['recovered_objective'] = obj.model_dump()
                        journal.save(state, 'ready')
                        continue
                deadline = state.get('review', {}).get('deadline')
                if deadline and state['status'] in ('training', 'qualifying'):
                    isolated_stage(journal, requests, deadline)
                    state = journal.checkpoint()
                else:
                    with deadline_timer(deadline):
                        if state['status'] == 'planner_unavailable':
                            retry_at = state['rounds'][-1].get('retry_after', 0)
                            delay = retry_at - time.time()
                            if delay > 0:
                                time.sleep(min(.2, delay))
                            else:
                                journal.save(state, 'planning')
                        else:
                            _advance(journal, spec, obj, state, config, viewer, requests)
            except (ExperimentTimeout, ExperimentInterrupted) as stop:
                state = journal.checkpoint()
                state['stopped_stage'] = state['status']
                journal.save(state, 'training_timed_out' if isinstance(stop, ExperimentTimeout) else 'interrupted')
                break
            except KeyboardInterrupt:
                journal.save(state, 'interrupted')
                break
            except Exception as error:
                # Integrity failures and broken infrastructure must never trigger speculative training or motion.
                if requests and requests(0):
                    journal.save(state, 'interrupted')
                    break
                state['blocked_stage'] = state['status']
                state['error'] = type(error).__name__
                round_number = (state['rounds'][-1]['number'] if state['status'] in
                                ('planning', 'training', 'qualifying', 'evaluated') else None)
                record_failure(state, state['status'], error, round_number=round_number)
                journal.save(state, 'blocked')
                break
        return state


def _advance(journal, spec, obj, state, config, viewer, requests):
    phase = state['status']
    if phase == 'ready':
        path = journal.directory / f"attempt-{len(state['attempts'])+1}.json"
        if not path.exists():
            if state.get('experiment') == JUMP:
                result = replay_jump(state['rounds'][-1], spec['seed'], viewer, requests,
                                     requested_jump_height(spec['instruction']))
            else:
                result = attempt(journal, spec, obj, viewer, requests)
            write_json(path, result)
        result = json.loads(path.read_bytes())
        outcome = result['outcome']
        state['attempts'].append(dict(outcome=outcome, evidence=str(path), sha256=sha256(path),
                                      release=result.get('release')))
        if outcome in ('passed', 'interrupted', 'brain_unavailable', 'runtime_error'):
            journal.save(state, 'completed' if outcome == 'passed' else outcome)
            return
        defect = receive_defect(obj, spec['surface'], result, path, result.get('failed_phase'))
        state['defects'].append(defect)
        needs_jump_review = (outcome == 'failed' and (result.get('release') or {}).get('skill') == JUMP
                             and state.get('experiment') != JUMP)
        journal.save(state, 'capability_review' if outcome == 'unsupported' or needs_jump_review else 'needs_evolution')
        return
    if phase == 'capability_review':
        stationary_jump = jump_request(spec, state.get('recovered_objective'))
        if spec['max_rounds'] != 0 or spec['planner'] == 'local' or state.get('continuous'):
            try:
                if stationary_jump:
                    from apps.evolution_service.motor import CapabilityProposal
                    from core.evaluator.jump import clearance_threshold
                    threshold = clearance_threshold(requested_jump_height(spec['instruction']))
                    proposal = CapabilityProposal(needed_capability='标准平地原地双脚跳一次并站稳',
                        candidate_change='在受 Guardian 保护的 MuJoCo 中用实测反馈训练跳跃小脑，独立验收后重放原任务。',
                        measured_outcome=f'起跳前站稳。双脚连续离地至少 20 毫秒，最低足底的峰值间隙至少 {threshold:g} 米。'
                                         '水平位移不超过 5 厘米，落地后无补步并连续站稳 2 秒。')
                else:
                    proposal = propose_capability(obj, state['defects'][-1], spec['planner'], config)
                state['capability_proposal'] = proposal.model_dump()
                state.pop('capability_planner_error', None)
            except Exception as error:
                state['capability_planner_error'] = type(error).__name__
                record_failure(state, 'capability_review', error)
        if stationary_jump and state.get('capability_proposal'):
            state['offered_experiment'] = JUMP
            journal.save(state, 'awaiting_approval')
        else:
            journal.save(state, 'capability_pending')
        return
    if phase == 'needs_evolution':
        limit = spec['max_rounds']
        if not state.get('continuous') and limit is not None and len(state['rounds']) >= limit + state.get('extra_rounds', 0):
            journal.save(state, 'budget_exhausted')
            return
        state['rounds'].append(dict(number=len(state['rounds'])+1, defect=len(state['defects'])-1))
        journal.save(state, 'planning')
        return
    current = state['rounds'][-1]
    directory = journal.directory / f"round-{current['number']}"
    directory.mkdir(exist_ok=True)
    defect = state['defects'][current['defect']]
    if phase == 'planning':
        last_release = max((r['number'] for r in state['rounds'] if 'release' in r), default=0)
        previous = [r['plan']['curriculum'] for r in state['rounds'] if 'plan' in r
                    and (obj.kind == 'turn_then_walk' or r['number'] > last_release)]
        try:
            if state.get('experiment') == JUMP:
                proposal = Proposal(curriculum=JUMP, reason='根据受保护的物理试验选择神经候选，并在预留初态验收。')
            else:
                options = {'extended': True} if state.get('review', {}).get('deadline') else {}
                proposal = propose_experiment(obj, defect, previous, spec['planner'], config, **options)
        except CurriculumExhausted as error:
            gap = dict(outcome='unsupported', reasons=[str(error), *defect['reasons'][:3]])
            state['defects'].append(receive_defect(obj,spec['surface'],gap,defect['evidence'],defect.get('failed_phase')))
            journal.save(state,'capability_review')
            return
        except Exception as error:
            current['planner_error'] = type(error).__name__
            if state.get('review', {}).get('deadline'):
                current['retry_after'] = time.time() + 60
            record_failure(state, 'planning', error, round_number=current['number'])
            journal.save(state, 'planner_unavailable')
            return
        current['plan'] = proposal.model_dump()
        current['curriculum_revision'] = previous.count(proposal.curriculum)
        waiting = spec.get('require_approval') and not state.get('review')
        journal.save(state, 'awaiting_approval' if waiting else 'training')
    elif phase == 'training' and state.get('experiment') == JUMP:
        from core.evaluator.jump import clearance_threshold
        from evolution.training.jump import train
        threshold = clearance_threshold(requested_jump_height(spec['instruction']))
        parent = None
        digest = None
        if len(state['rounds']) > 1:
            prior = state['rounds'][-2]
            parent = Path(prior['candidate'])/'actor.npy'
            digest = prior['model']
        elif initial := state.get('review', {}).get('jump_parent'):
            parent = journal.directory/initial['file']
            digest = initial['sha256']
        seed = 875100 + current['number']
        manifest = next(iter(sorted(directory.glob('work-*/training.json'))), None)
        if manifest is None and reuse_before_training(journal, spec, state):
            return
        if manifest is None:
            progress = next(iter(sorted(directory.glob('work-*/initial.json'))), None)
            work = progress.parent if progress is not None else directory/('work-' + uuid4().hex)
            candidate = train(work, seed, parent, parent_sha256=digest, min_clearance_m=threshold,
                              workers=spec['workers'])
        else:
            candidate = manifest.parent
            training = json.loads(manifest.read_text())
            if parent is not None and sha256(parent) != digest:
                raise ValueError('jump candidate changed')
            check_parent = 'parent_sha256' in training or 'jump_parent' in state.get('review', {})
            if (training['seed'] != seed or training['sha256'] != sha256(candidate/'actor.npy')
                    or clearance_threshold(training.get('min_clearance_m')) != threshold
                    or (check_parent and training.get('parent_sha256') != digest)):
                raise ValueError('saved jump training checkpoint does not match this round')
        current.update(candidate=str(candidate), model=sha256(candidate/'actor.npy'))
        journal.save(state, 'qualifying')
    elif phase == 'qualifying' and state.get('experiment') == JUMP:
        from core.evaluator.jump import qualify as qualify_jump
        current['evaluation'] = qualify_jump(Path(current['candidate'])/'actor.npy', current['model'],
                                             directory/'evaluations', requested_jump_height(spec['instruction']))
        journal.save(state, 'evaluated')
    elif phase == 'training':
        candidate = _finished_candidate(directory, obj.kind)
        try:
            if candidate is None:
                candidate = train_candidate(obj, Proposal.model_validate(current['plan']), defect,
                                            directory/('work-' + uuid4().hex), journal.registry,
                                            spec['workers'], current['number'], current.get('curriculum_revision',0))
        except ValueError as error:
            if 'reference exceeds' not in str(error) and 'unreachable training reference' not in str(error):
                raise
            reason = training_reference_reason(str(error)) or '训练参考轨迹无法到达或超出动作范围。'
            current['training_failure'] = reason
            failure = dict(outcome='failed', reasons=[reason])
            write_json(directory/'training-failure.json', failure)
            state['defects'].append(receive_defect(obj, spec['surface'], failure, directory/'training-failure.json'))
            journal.save(state, 'needs_evolution')
            return
        current['candidate'] = str(candidate)
        current['model'] = register_candidate(journal.registry, obj.kind, candidate)
        # Reuse only a refusal for identical immutable bytes on the frozen task.
        for previous in state['rounds'][:-1]:
            decision = previous.get('evaluation')
            if decision and not decision['passed'] and previous.get('model') == current['model']:
                if sha256(Path(decision['report'])) != decision['sha256']:
                    raise ValueError('mission evaluation evidence changed')
                current['previous_rejection'] = decision['id']
                original = next((d for d in state['defects'] if d['evidence'] == decision['report']), {})
                gap = dict(outcome='failed', reasons=['training reproduced an independently rejected model',
                           *original.get('reasons', [])[:3]])
                state['defects'].append(receive_defect(obj, spec['surface'], gap, decision['report'],
                                                       original.get('failed_phase')))
                journal.save(state, 'needs_evolution')
                return
        journal.save(state, 'qualifying')
    elif phase == 'qualifying':
        current['evaluation'] = qualify(journal.registry, obj.kind, current['model'], spec['surface'],
                                        directory/'evaluations', spec['workers'],
                                        **({'objective': obj} if obj.kind == 'turn_then_walk' else {}))
        journal.save(state, 'evaluated')
    elif phase == 'evaluated':
        evaluation = current['evaluation']
        path = Path(evaluation['report'])
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != evaluation['sha256']:
            raise ValueError('mission evaluation evidence changed')
        if evaluation['passed']:
            if state.get('experiment') == JUMP:
                journal.save(state, 'ready')
                return
            try:
                current['release'] = activate(journal.registry, obj.kind, current['model'], evaluation['id'])
            except ValueError as error:
                if 'changed during evaluation' not in str(error) and 'active baseline changed' not in str(error):
                    raise
                current['superseded'] = str(error)
            journal.save(state, 'ready')
        else:
            decision = json.loads(raw)
            reasons = decision.get('reasons') or ['independent gait or braking qualification rejected candidate']
            failed_phase = None
            if obj.kind in ('walk', 'turn_then_walk'):
                failure = decision['failures'][0]
                reasons = failure['reasons']
                trials = (path.parent/'trials.json').read_bytes()
                if 'trials_sha256' in decision and hashlib.sha256(trials).hexdigest() != decision['trials_sha256']:
                    raise ValueError('mission qualification trials changed')
                row = next(r for r in json.loads(trials) if r['seed'] == failure['seed'])
                failed_phase = _phase_at_failure(row, reasons)
            state['defects'].append(receive_defect(obj, spec['surface'], dict(outcome='failed', reasons=reasons),
                                                   path, failed_phase))
            journal.save(state, 'needs_evolution')
