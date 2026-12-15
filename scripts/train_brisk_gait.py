"""Fit a new isolated gait, optionally rebuilding the short physical demonstrations."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from evolution.experiments.brisk_gait_teacher import Profile
from evolution.training.brisk_gait import collect, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='new candidate directory')
    parser.add_argument('--samples', type=Path, required=True)
    parser.add_argument('--collect-profile', type=Path, help='rebuild samples in a new directory from this profile')
    args = parser.parse_args()
    if args.collect_profile:
        collect(args.samples, Profile(**json.loads(args.collect_profile.read_bytes())))
    print(json.dumps(train(args.output, args.samples)))


if __name__ == '__main__':
    main()
