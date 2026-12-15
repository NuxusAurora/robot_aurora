"""Open the local NeuroBot desktop workbench."""
import argparse
from pathlib import Path
import sys
import tkinter as tk

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from apps.workbench.desktop import Workbench, create_root


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry', type=Path, default=ROOT/'data/memory')
    parser.add_argument('--output-root', type=Path, default=ROOT/'data/episodes')
    parser.add_argument('--brain-config', type=Path, default=ROOT/'configs/brain.json')
    parser.add_argument('--planner', choices=('codex', 'local'), default='codex')
    args = parser.parse_args(argv)
    registry = args.registry.resolve()
    options = ['--registry', str(registry), '--output-root', str(args.output_root.resolve()),
               '--brain-config', str(args.brain_config.resolve()), '--planner', args.planner]
    try:
        root = create_root()
    except tk.TclError as error:
        parser.exit(1, f'无法打开本机桌面窗口：{error}\n')
    Workbench(root, registry, options)
    root.mainloop()


if __name__ == '__main__':
    main()
