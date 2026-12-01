#!/usr/bin/env python3
"""Validation protocol compatibility imports and read-only evaluation preflight."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from core.scenario_manager import (
    ValidationCase, ValidationProtocolError, load_binding,
    load_validation_protocol, select_validation_case, _resolve, _sha256,
)


def preflight(args: argparse.Namespace) -> dict[str, object]:
    protocol = load_validation_protocol(Path(args.protocol))
    case = select_validation_case(
        protocol, panel=args.panel, scenario_instance_id=args.scenario_instance_id,
        allow_final_test=args.allow_final_test,
    )
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    if not args.skip_checkpoint and not checkpoint.is_file():
        raise ValueError(f"PYTORCH_CHECKPOINT_NOT_FOUND:{checkpoint}")
    binding = load_binding(
        manifest_path=Path(protocol["_catalog_path"]),
        handoff_index_path=Path(args.handoff_index or protocol["_handoff_index_path"]),
        materialization_index_path=Path(
            args.materialization_index or protocol["_materialization_index_path"]
        ),
        scenario_instance_id=case.scenario_instance_id,
        purpose="EVAL",
        expected_world_path=Path(args.world) if args.world else None,
        require_contact_system=True,
    )
    if binding.partition != case.partition:
        raise ValueError("PREFLIGHT_PARTITION_BINDING_MISMATCH")
    return {
        "status": "READY" if not args.skip_checkpoint else "CONFIGURATION_READY_CHECKPOINT_SKIPPED",
        "authority": protocol["authority"],
        "panel": case.panel,
        "allow_model_selection": case.allow_model_selection,
        "scenario_instance_id": case.scenario_instance_id,
        "source_scenario_id": case.source_scenario_id,
        "partition": case.partition,
        "world_path": binding.runtime.world_path,
        "world_sha256": binding.runtime.world_sha256,
        "catalog_sha256": case.catalog_sha256,
        "checkpoint_path": str(checkpoint),
        "checkpoint_checked": not args.skip_checkpoint,
        "execution_started": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--panel", choices=("quick", "full_validation", "final_test"), required=True)
    parser.add_argument("--scenario-instance-id", required=True)
    parser.add_argument("--materialization-index", default="")
    parser.add_argument("--handoff-index", default="")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--world", default="")
    parser.add_argument("--allow-final-test", action="store_true")
    parser.add_argument("--skip-checkpoint", action="store_true")
    args = parser.parse_args()
    print(json.dumps(preflight(args), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
