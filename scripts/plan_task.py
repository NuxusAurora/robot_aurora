"""Run cognition separately; stdout is a validated BrainReply JSON document."""
import argparse
import sys
from pathlib import Path
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from apps.brain_service.service import BrainConfig, BrainService
from core.interfaces.brain import BrainRequest
from core.memory.motion_registry import stepping_available

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('request', type=Path, help='BrainRequest JSON with current RobotState')
    parser.add_argument('--registry', type=Path, default=Path(__file__).resolve().parents[1]/'data/memory')
    parser.add_argument('--backend', choices=('configured', 'http', 'codex'), default='configured')
    args = parser.parse_args()
    request = BrainRequest.model_validate_json(args.request.read_bytes())
    stepping = stepping_available(args.registry)
    if args.backend == 'configured':
        from apps.brain_service.factory import configured_service
        try:
            service = configured_service()
        except Exception:
            service = BrainService(None)
        print(service.plan(request, stepping=stepping).model_dump_json())
        return
    if args.backend == 'codex':
        from apps.brain_service.codex_backend import CodexBrainService, CodexConfig
        try:
            service = CodexBrainService(CodexConfig.from_environment())
        except Exception:
            service = BrainService(None)
        print(service.plan(request, stepping=stepping).model_dump_json())
        return
    try:
        config = BrainConfig.from_environment()
    except Exception:
        config = None
    print(BrainService(config).plan(request, stepping=stepping).model_dump_json())

if __name__ == '__main__':
    main()
