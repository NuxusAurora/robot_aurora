"""Repeat the same jump probes with the two published limit profiles."""
from pathlib import Path
import argparse
import json
import sys
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
VIDEO = HERE.parent / 'jump-video-reproduction-20261205'
sys.path.insert(0, str(VIDEO))

from measure import measure
from core.evaluator.jump import qualify
from core.memory.missions import write_json
from core.memory.registry import sha256
from simulation.jump import JumpActor, trial
from simulation.robot import ASSET_DIR, SIMULATION_LIMITS


def main(output):
    output.mkdir(parents=True, exist_ok=False)
    trained = HERE.parent / 'jump-torque-recovery-20261205/verified-search'
    parent = trained / 'actor.npy'
    checkpoint = json.loads((trained / 'checkpoint.json').read_bytes())
    highest = JumpActor.from_weights(np.asarray(checkpoint['high']['weights']))
    seed = checkpoint['settings']['seed']
    frozen = JumpActor.load(parent, sha256(parent))
    video_file = VIDEO / 'search/video_timing.npy'
    video = JumpActor.load(video_file, sha256(video_file))
    profiles = {}
    for path in (ASSET_DIR / 'URDF_LIMITS.json', SIMULATION_LIMITS):
        with patch('simulation.robot.SIMULATION_LIMITS', path):
            profiles[path.name] = dict(
                profile_sha256=sha256(path),
                highest_training_candidate=trial(highest, seed),
                frozen_candidate=trial(frozen, seed),
                video_timing_platform=measure(video, 73109, platforms=True),
            )
    write_json(output / 'replays.json', dict(training_seed=seed, video_seed=73109, profiles=profiles))
    qualify(parent, sha256(parent), output / 'qualification-025m', .25)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    main(parser.parse_args().output)
