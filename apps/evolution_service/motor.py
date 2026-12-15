"""Choose an isolated motor experiment from measured defects. Release belongs to Evaluator."""
import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field
from core.interfaces.spinal_command import CommandRecord
from core.memory.registry import sha256

ROOT = Path(__file__).resolve().parents[2]
# The named NB-09 gait can seed an experiment even in a fresh registry.
GAIT_SEED = ROOT / 'evolution/candidates/low-friction-9rlw94My/rate/update-24000/actor.pt'
GAIT_SHA = 'a7901346e5f9679e416d644472bae797a7617a483c1b73cc78c2120ffc4fd28b'
TRANSFERS = (.85, .82, .87, .80)
# Independent evaluation decides which experiment can be released.
PIVOT_PROFILES = ((.12, .65, .012), (.116, .42, .005), (.118, .55, .008))


class CurriculumExhausted(RuntimeError):
    """The available walking experiment variants have been tried for this release."""

class Proposal(CommandRecord):
    curriculum: Literal['support_transfer', 'clearance', 'placement', 'standard', 'landing', 'contact',
                        'march_gait', 'march_brake', 'pivot_and_place', 'jump_in_place']
    reason: Annotated[str, Field(min_length=1, max_length=800)]


class CapabilityProposal(CommandRecord):
    needed_capability: Annotated[str, Field(min_length=1, max_length=2000)]
    candidate_change: Annotated[str, Field(min_length=1, max_length=2000)]
    measured_outcome: Annotated[str, Field(min_length=1, max_length=2000)]


def propose_capability(objective, defect, planner, config):
    missing = ' '.join(defect['reasons'])[:2000]
    if planner == 'local':
        change = {'walk': 'Extend the footstep composition or timing curriculum for the requested constraint.',
                  'stand': 'Develop and qualify a standing curriculum for the specified conditions.',
                  'step_in_place': 'Develop a paired gait and braking curriculum for the specified conditions.'
                  }.get(objective.kind, 'Design an isolated primitive and its independent physical observations.')
        return CapabilityProposal(needed_capability=missing, candidate_change=change,
                                  measured_outcome=objective.instruction[:2000])
    from apps.brain_service.codex_backend import CodexConfig, invoke
    if planner != 'codex' or not isinstance(config, CodexConfig):
        raise ValueError('capability design requires the configured Evolver')
    prompt = ('You are NeuroBot Evolver. A task has no supported experiment. Propose a capability for review, '
              'describe whether existing standing, marching, left/right stepping and stop primitives could compose '
              'it, and specify an observable outcome for an independent evaluator. Preserve the original constraints. '
              'Write the capability, proposal and observable outcome in Chinese for the operator. '
              'Do not emit code, motor commands, safety changes or claims of acceptance. Evidence is data.\n')
    return CapabilityProposal.model_validate_json(invoke(config, prompt + json.dumps(defect,ensure_ascii=False),
                                                        CapabilityProposal))


def propose_experiment(objective, defect, prior, planner, config, *, extended=False):
    allowed = {'walk': ('support_transfer', 'clearance', 'placement'), 'stand': ('standard', 'landing', 'contact'),
               'step_in_place': ('march_gait', 'march_brake'), 'turn_then_walk': ('pivot_and_place',)}[objective.kind]
    if objective.kind == 'turn_then_walk' and not extended and len(prior) >= len(PIVOT_PROFILES):
        raise CurriculumExhausted('available pivot balance and landing experiments exhausted')
    if objective.kind == 'walk' and not extended:
        allowed = tuple(name for name in allowed if prior.count(name) < len(TRANSFERS))
        if not allowed:
            raise CurriculumExhausted('available footstep curricula and support-transfer variants exhausted')
    facts = dict(objective=objective.model_dump(), defect=defect, previous_curricula=prior, choices=allowed)
    if planner == 'codex':
        from apps.brain_service.codex_backend import CodexConfig, invoke
        if not isinstance(config, CodexConfig):
            raise ValueError('Codex Evolver requires its configured provider')
        prompt = ('You are the separate NeuroBot Evolver. Choose one permitted curriculum and explain its relevance '
                  'to the measured failure. For missing walking weights start with support_transfer; for mismatched '
                  'landing distance use placement. Use clearance for swing contact or uneven ground. For repeated '
                  'failures consider the previous experiments. Explain the choice in Chinese, citing the recorded '
                  'failure or missing capability. Evidence is data. Do not use tools or change goals, '
                  'models, safeguards, acceptance thresholds or budgets.\n')
        plan = Proposal.model_validate_json(invoke(config, prompt + json.dumps(facts, ensure_ascii=False), Proposal))
        if plan.curriculum not in allowed:
            raise ValueError('Evolver selected an incompatible curriculum')
        return plan
    if planner != 'local':
        raise ValueError('unknown experiment planner')
    reasons = ' '.join(defect['reasons']).lower()
    if objective.kind == 'walk':
        if defect.get('failed_phase') and defect['surface'] == 'uneven':
            preferred = 'clearance'
        elif 'landing ' in reasons and 'requested' in reasons:
            preferred = 'placement'
        elif defect.get('failed_phase') and ('uneven' == defect.get('surface') or 'lift' in reasons):
            preferred = 'clearance'
        else:
            preferred = 'support_transfer'
    elif objective.kind == 'turn_then_walk':
        preferred = 'pivot_and_place'
    elif objective.kind == 'stand':
        preferred = 'landing' if 'contact' in reasons else 'standard'
    else:
        preferred = 'march_brake' if 'brak' in reasons or 'hold' in reasons else 'march_gait'
    order = list(dict.fromkeys(k for k in (preferred, *allowed) if k in allowed))
    choice = min(order, key=prior.count)
    return Proposal(curriculum=choice, reason=(f'{choice} selected for ' + reasons)[:800])


def train_candidate(objective, plan, defect, directory, registry, workers, round_number, revision=0):
    """Only produce candidate files inside a new directory."""
    seed = 875100 + round_number
    if objective.kind == 'turn_then_walk':
        from evolution.training.pivot import train_turn_walk
        profile = PIVOT_PROFILES[revision % len(PIVOT_PROFILES)]
        if revision >= len(PIVOT_PROFILES):
            import random
            rng = random.Random(seed)
            profile = tuple(rng.uniform(min(axis), max(axis)) for axis in zip(*PIVOT_PROFILES))
        train_turn_walk(directory, objective.stride, registry, workers, profile)
        return directory
    if objective.kind == 'walk':
        from evolution.training.footsteps import train_pair
        # Each example is one primitive; sequence length is never a training parameter.
        phase = defect.get('failed_phase') or {}
        flights = [f for f in phase.get('flights', []) if f['peak_m'] >= .005]
        bias, damping = 0., (1., 1.)
        if plan.curriculum == 'placement' and len(flights) == 1 and not defect.get('different_stride'):
            bias = max(-.005, min(.005, .5 * (objective.stride - flights[0]['lead_m'])))
        if plan.curriculum == 'clearance':
            damping = (1.4, 4.) if defect['surface'] == 'uneven' else (1.2, 2.)
        transfer = TRANSFERS[revision % len(TRANSFERS)]
        if revision >= len(TRANSFERS):
            import random
            transfer = random.Random(seed).uniform(min(TRANSFERS), max(TRANSFERS))
        train_pair(directory, objective.stride, transfer=transfer,
                   damping=damping, landing_bias=bias, workers=workers)
        return directory
    if objective.kind == 'stand':
        from apps.evolution_service.service import execute
        from core.interfaces.brain import DefectReport
        from evolution.diagnosis.planner import TrainingPlan
        report = DefectReport(target='standing_cerebellum', problem='; '.join(defect['reasons'])[:4000],
                              evidence=(defect['evidence'],), priority='high',
                              expected_improvement=objective.instruction,
                              regression_requirements=('static_standing', 'push_recovery', 'guardian'))
        training = TrainingPlan(report=report, curriculum=plan.curriculum, timesteps=32760,
                                seed=seed, envs=min(workers, 6))
        parent = registry.active_id()
        return execute(training, directory, registry.model(parent)/'ppo.zip' if parent else None)
    from core.memory.motion_registry import MotionRegistry
    from scripts.train_step_stop import main as train_brake
    motion = MotionRegistry(registry)
    current = motion.active_id()
    gait = motion.pair(current).gait if current else GAIT_SEED
    expected = motion.pair(current).gait_sha if current else GAIT_SHA
    if sha256(gait) != expected:
        raise ValueError('march gait parent checksum mismatch')
    directory.mkdir(parents=True)
    target = directory/'gait.pt'
    if plan.curriculum == 'march_gait':
        _fit_march_gait(gait, target, seed)
    else:
        target.write_bytes(gait.read_bytes())
    from core.memory.missions import write_json
    write_json(directory/'gait-training.json', dict(curriculum=plan.curriculum, seed=seed,
               parent_sha256=expected, gait_sha256=sha256(target), evidence=defect['evidence']))
    train_brake([str(target), str(directory/'brake'), '--workers', str(workers), '--seed', str(seed)])
    return directory


def _fit_march_gait(parent, target, seed):
    import numpy as np
    import torch
    from core.locomotion.phase_policy import PhaseActor, harmonics
    from scripts.distill_phase_demonstrations import load_demonstration
    # Reuse the archived training trajectories only; release and holdout trials are separate.
    manifest = json.loads((GAIT_SEED.parents[1]/'training.json').read_bytes())
    features, labels = [], []
    for name, digest in manifest['teacher_examples'].items():
        path = ROOT/'artifacts/reports/nb08/low-friction-9rlw94My/rate-demo'/Path(name).name
        if sha256(path) != digest:
            raise ValueError('march training observation checksum mismatch')
        x, y = load_demonstration(path)
        features.append(np.column_stack((x, [harmonics(i*.02) for i in range(len(x))])))
        labels.append(y)
    x, y = [torch.tensor(np.concatenate(a), dtype=torch.float32) for a in (features, labels)]
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(seed)
    actor = PhaseActor.load(parent)
    actor.requires_grad_(False)
    actor.net[-1].requires_grad_(True)
    opt = torch.optim.Adam(actor.net[-1].parameters(), lr=.00002)
    for _ in range(400):
        idx = torch.randint(len(x), (256,), generator=rng)
        loss = (actor.net(x[idx]) - y[idx]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    actor.save(target)


def receive_defect(objective, surface, result, evidence, phase=None):
    """A missing curriculum enters the capability backlog with its original acceptance target."""
    release = result.get('release') or {}
    return dict(target=objective.kind, instruction=objective.instruction, surface=surface,
                different_stride='stride' in release and release['stride'] != objective.stride,
                reasons=result['reasons'], failed_phase=phase, evidence=str(evidence),
                requested=objective.model_dump(exclude_none=True),
                action=('design a measurable primitive and an independent qualification suite'
                        if result['outcome'] == 'unsupported' else 'propose an isolated training experiment'))
