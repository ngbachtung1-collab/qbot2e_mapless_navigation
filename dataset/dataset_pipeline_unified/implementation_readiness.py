#!/usr/bin/env python3
"""Validate that explicit decisions exist before live pipeline implementation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml


BLOCKING = {"REQUIRES_USER_DECISION", "REQUIRES_SOURCE_EVIDENCE", "REQUIRES_USER_ACCEPTANCE"}


def assess(register: dict[str, Any]) -> dict[str, Any]:
    groups = {key: value for key, value in register.items() if isinstance(value, dict) and "status" in value}
    for section_name in ("decisions", "operational_bindings"):
        section = register.get(section_name, {})
        if not isinstance(section, dict):
            raise ValueError(f"{section_name} must be a mapping")
        groups.update({key: value for key, value in section.items() if isinstance(value, dict) and "status" in value})
    blockers = [{"group": key, "status": value["status"], "required": value.get("required", [])}
                for key, value in groups.items() if value["status"] in BLOCKING]
    return {
        "status": "READY_FOR_IMPLEMENTATION" if not blockers else "BLOCKED_PRE_IMPLEMENTATION",
        "blocking_group_count": len(blockers),
        "blockers": blockers,
        "rule": "Only explicit accepted/verified records may clear a group; this tool never infers approval.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--register", type=Path, default=Path(__file__).with_name("implementation_readiness.yaml"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = assess(yaml.safe_load(args.register.read_text(encoding="utf-8")))
    output = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
