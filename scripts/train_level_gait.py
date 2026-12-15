"""Create an isolated standard-flat 16 cm gait candidate from frozen demonstrations."""
import argparse
import json
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from evolution.training.level_gait import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', type=Path, default=ROOT/'artifacts/reports/nb12/demonstrations/landing-samples',
                        help='directory containing the archived training sample manifest')
    parser.add_argument('--candidate', type=Path)
    parser.add_argument('--phase-profile', choices=('line-8','line-14','mean'), default='line-8',
                        help='demonstration timing used by the phase network; both profiles teach feedback')
    args = parser.parse_args()
    directory = args.candidate or ROOT/'evolution/candidates'/('nb12-level-' + uuid4().hex[:12])
    manifest = train(directory, args.samples, args.phase_profile)
    print(json.dumps(dict(candidate=str(directory), **manifest)))


if __name__ == '__main__':
    main()
