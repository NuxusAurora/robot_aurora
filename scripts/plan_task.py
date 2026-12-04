"""Run cognition separately; stdout is a validated BrainReply JSON document."""
import argparse
import sys
from pathlib import Path
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from apps.brain_service.service import BrainConfig, BrainService
from core.interfaces.brain import BrainRequest

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('request', type=Path, help='BrainRequest JSON with current RobotState')
    parser.add_argument('--backend', choices=('configured', 'http', 'codex'), default='configured')
    args = parser.parse_args()
    request = BrainRequest.model_validate_json(args.request.read_bytes())
    if args.backend == 'configured':
        from apps.brain_service.factory import configured_service
        try:
            service = configured_service()
        except Exception:
            service = BrainService(None)
        print(service.plan(request).model_dump_json())
        return
    if args.backend == 'codex':
        from apps.brain_service.codex_backend import CodexBrainService, CodexConfig
        try:
            service = CodexBrainService(CodexConfig.from_environment())
        except Exception:
            service = BrainService(None)
        print(service.plan(request).model_dump_json())
        return
    try:
        config = BrainConfig.from_environment()
    except Exception:
        config = None
    print(BrainService(config).plan(request).model_dump_json())

if __name__ == '__main__':
    main()
