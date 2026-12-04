"""Explicit provider configuration; robot control never imports this factory."""
import json
from pathlib import Path
from apps.brain_service.service import BrainConfig, BrainService
from apps.brain_service.codex_backend import CodexConfig, CodexBrainService

DEFAULT_CONFIG = Path(__file__).resolve().parents[2]/'configs/brain.json'

def configured_service(path: Path = DEFAULT_CONFIG):
    raw = json.loads(path.read_bytes())
    backend = raw.pop('backend')
    if backend == 'codex':
        return CodexBrainService(CodexConfig.model_validate_json(json.dumps(raw)))
    if backend == 'http' and not raw:
        return BrainService(BrainConfig.from_environment())
    raise ValueError('unknown Brain configuration')
