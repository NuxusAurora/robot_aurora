"""Train the G1 standing actor with PPO and save a new isolated candidate."""

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evolution.training.ppo import CANDIDATES, train
from evolution.training.standing_env import CURRICULA


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=32768, help="requested policy decisions")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--curriculum", choices=CURRICULA, default="standard")
    parser.add_argument("--initialize-from", type=Path, help="trusted local PPO checkpoint for a new candidate")
    parser.add_argument("--envs", type=int, default=1, help="parallel guarded MuJoCo environments")
    parser.add_argument("--candidates-dir", type=Path, default=CANDIDATES)
    args = parser.parse_args()
    print(train(args.candidates_dir, args.timesteps, args.seed, args.curriculum, args.envs,
                args.initialize_from), flush=True)
