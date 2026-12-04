"""Evaluate one frozen standing actor against matched zero-correction trials."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from evolution.training.standing_trials import evaluate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actor", type=Path)
    parser.add_argument("--output-root", type=Path, default=ROOT / "artifacts/reports/nb03")
    parser.add_argument("--static-trials", type=int, default=100)
    parser.add_argument("--dynamic-seeds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed-base", type=int, default=10_000)
    args = parser.parse_args()
    print(evaluate(args.actor, args.output_root, args.static_trials, args.dynamic_seeds, args.workers, args.seed_base))
