"""Shared project modules and project asset location."""

import os
from pathlib import Path


def project_root(module_file: str) -> Path:
    """Locate project assets, allowing installed modules to use an explicit root."""
    configured = os.environ.get("QBOT_PROJECT_ROOT", "").strip()
    return Path(configured).expanduser().resolve() if configured else Path(module_file).resolve().parents[1]
