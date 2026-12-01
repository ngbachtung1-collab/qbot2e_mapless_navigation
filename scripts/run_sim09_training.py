#!/usr/bin/env python3
"""Sim09 training launcher and training-manager preflight entry points."""
from pathlib import Path
import sys

from core.training import build_bundle, launcher_main, preflight_main, source_bindings

if __name__ == "__main__":
    if Path(sys.argv[0]).name == "training_manager_preflight.py":
        preflight_main()
    elif len(sys.argv) > 1 and sys.argv[1] == "--preflight":
        sys.argv.pop(1)
        preflight_main()
    else:
        raise SystemExit(launcher_main())
