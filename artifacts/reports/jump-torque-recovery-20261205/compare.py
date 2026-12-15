"""Replay identical jump weights with and without target shaping under the same Guardian."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from core.locomotion.spinal import MotionSpinalCord
from core.memory.missions import write_json
from evolution.training.jump_height import _proposals
from simulation.jump import JumpActor, trial

PARENT = HERE.parent/'jump-025m-20261205/workbench/actor.npy'
PARENT_SHA = 'b8c84eebe8e46041c612f3b807b2947d54f8c73f9ba0c4d515b8b1d21d38ab64'
SEED = 875191


def proposal_without_shaping(spinal, previous, timestep, correction, _state):
    return spinal.propose_corrected(previous, timestep, correction)


def paired_replay(weights):
    actor = JumpActor.from_weights(weights)
    result = {}
    for enabled in (False, True):
        hook = nullcontext() if enabled else patch.object(MotionSpinalCord, 'propose_jump', proposal_without_shaping)
        with hook:
            result['shaped' if enabled else 'original'] = trial(actor, SEED)
    return result


def main(output):
    if output.exists():
        raise FileExistsError(output)
    parent = JumpActor.load(PARENT, PARENT_SHA).weights
    pairs = _proposals(parent, parent, 24, np.random.default_rng(SEED))
    with ProcessPoolExecutor(6) as pool:
        samples = list(pool.map(paired_replay, pairs))
    previous = json.loads((HERE/'height-search/checkpoint.json').read_text())['high']
    corrected = trial(JumpActor.from_weights(np.asarray(previous['weights'])), SEED)
    write_json(output, dict(seed=SEED, parent_sha256=PARENT_SHA, trials=samples,
                            former_height_sample=previous['measurement'],
                            corrected_height_sample=corrected))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
