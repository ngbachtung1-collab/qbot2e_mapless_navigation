#!/usr/bin/env python3
"""Stage and audit a versioned scenario-world migration without switching production.

The active catalog is never modified by this module.  ``snapshot`` creates an
independently usable rollback copy, ``stage`` materializes a sibling catalog,
and ``audit`` emits a promotion receipt only after every staged world has a
valid live Gazebo certificate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any

from scenario_materializer import (
    CONTACT_SYSTEM_NAME,
    SENSORS_SYSTEM_NAME,
    USER_COMMANDS_SYSTEM_NAME,
    materialize_catalog,
    verify_gazebo_evidence,
    verify_materialization,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _index(root: Path) -> tuple[Path, dict[str, Any]]:
    path = root.resolve() / "materialization_index.json"
    if not path.is_file():
        raise ValueError(f"materialization index missing: {path}")
    return path, json.loads(path.read_text(encoding="utf-8"))


def _ensure_sibling(source: Path, destination: Path) -> tuple[Path, Path]:
    source, destination = source.resolve(), destination.resolve()
    if source == destination or source.parent != destination.parent:
        raise ValueError("source and destination must be distinct sibling directories")
    return source, destination


def snapshot_active(active_root: Path, snapshot_root: Path) -> dict[str, Any]:
    """Create an operational rollback copy and rebase its internal paths."""
    active, snapshot = _ensure_sibling(active_root, snapshot_root)
    if snapshot.exists():
        raise FileExistsError(f"rollback snapshot already exists: {snapshot}")
    active_index_path, active_index = _index(active)
    shutil.copytree(active, snapshot)

    snapshot_index_path, snapshot_index = _index(snapshot)
    for entry in snapshot_index.get("entries", []):
        scenario_id = entry["scenario_instance_id"]
        manifest_path = snapshot / scenario_id / "materialization_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["generated_world_path"] = str((snapshot / scenario_id / "world.sdf").resolve())
        evidence_path = snapshot / scenario_id / "gazebo_smoke_evidence.json"
        if evidence_path.is_file():
            manifest["gazebo_evidence_path"] = str(evidence_path.resolve())
        _write_json(manifest_path, manifest)
        entry["manifest_path"] = str(manifest_path.resolve())
    _write_json(snapshot_index_path, snapshot_index)

    # Prove that rebasing metadata did not alter any certified SDF bytes.
    for active_entry, snapshot_entry in zip(active_index["entries"], snapshot_index["entries"]):
        if active_entry["scenario_instance_id"] != snapshot_entry["scenario_instance_id"]:
            raise RuntimeError("snapshot entry order/identity mismatch")
        world = Path(snapshot_entry["manifest_path"]).parent / "world.sdf"
        if _sha256(world) != active_entry["generated_world_sha256"]:
            raise RuntimeError(f"snapshot world hash mismatch: {active_entry['scenario_instance_id']}")

    receipt = {
        "schema_version": "scenario-catalog-rollback-snapshot-1.0",
        "status": "ROLLBACK_SNAPSHOT_READY",
        "active_root": str(active),
        "active_index_sha256_at_snapshot": _sha256(active_index_path),
        "snapshot_root": str(snapshot),
        "snapshot_index_sha256": _sha256(snapshot_index_path),
        "scenario_count": snapshot_index["scenario_count"],
        "status_counts": snapshot_index["status_counts"],
        "world_bytes_preserved": True,
    }
    _write_json(snapshot / "rollback_snapshot_receipt.json", receipt)
    return receipt


def stage_catalog(*, catalog_path: Path, base_world: Path, active_root: Path,
                  snapshot_root: Path, staged_root: Path) -> dict[str, Any]:
    active, staged = _ensure_sibling(active_root, staged_root)
    _, snapshot = _ensure_sibling(active, snapshot_root)
    if not (snapshot / "rollback_snapshot_receipt.json").is_file():
        raise RuntimeError("ROLLBACK_SNAPSHOT_REQUIRED")
    active_index_path, active_index = _index(active)
    result = materialize_catalog(catalog_path.resolve(), base_world.resolve(), staged)
    state = {
        "schema_version": "scenario-catalog-migration-1.0",
        "status": "STAGED_OFFLINE_NOT_PROMOTABLE",
        "production_switched": False,
        "active_root": str(active),
        "active_index_sha256": _sha256(active_index_path),
        "active_status_counts": active_index["status_counts"],
        "rollback_root": str(snapshot),
        "staged_root": str(staged),
        "staged_index_sha256": result["index_sha256"],
        "staged_status_counts": result["status_counts"],
        "source_catalog_sha256": result["source_catalog_sha256"],
        "base_world_sha256": result["base_world_sha256"],
        "promotion_requirements": [
            "all staged entries are GAZEBO_CERTIFIED",
            "every certificate validates against its staged world hash",
            "UserCommands precedes Contact, which precedes Sensors, in every staged world",
            "an explicit later action changes the configured materialization index"
        ],
    }
    _write_json(staged / "migration_state.json", state)
    return state


def audit_staged(staged_root: Path) -> dict[str, Any]:
    staged = staged_root.resolve()
    index_path, index = _index(staged)
    issues: list[str] = []
    entries = index.get("entries", [])
    if len(entries) != index.get("scenario_count"):
        issues.append("SCENARIO_COUNT_MISMATCH")
    for entry in entries:
        scenario_id = str(entry.get("scenario_instance_id"))
        manifest_path = Path(str(entry.get("manifest_path", ""))).resolve()
        expected_manifest = staged / scenario_id / "materialization_manifest.json"
        if manifest_path != expected_manifest or not manifest_path.is_file():
            issues.append(f"MANIFEST_PATH_MISMATCH:{scenario_id}")
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        offline = verify_materialization(manifest)
        if offline["status"] != "PASS_SYNTHETIC":
            issues.extend(f"{scenario_id}:{issue}" for issue in offline["issues"])
        plugins = manifest.get("preserved_interface_signature", {}).get("plugin_names", [])
        required = (USER_COMMANDS_SYSTEM_NAME, CONTACT_SYSTEM_NAME, SENSORS_SYSTEM_NAME)
        if any(name not in plugins for name in required):
            issues.append(f"CONTACT_SENSOR_SYSTEM_MISSING:{scenario_id}")
        elif [plugins.index(name) for name in required] != sorted(plugins.index(name) for name in required):
            issues.append(f"CONTACT_SYSTEM_ORDER_INVALID:{scenario_id}")
        if entry.get("status") != "GAZEBO_CERTIFIED" or manifest.get("status") != "GAZEBO_CERTIFIED":
            issues.append(f"NOT_GAZEBO_CERTIFIED:{scenario_id}")
            continue
        evidence_path = Path(str(manifest.get("gazebo_evidence_path", "")))
        if not evidence_path.is_file():
            issues.append(f"GAZEBO_EVIDENCE_MISSING:{scenario_id}")
            continue
        live = verify_gazebo_evidence(
            manifest, json.loads(evidence_path.read_text(encoding="utf-8"))
        )
        if live["status"] != "PASS_REAL":
            issues.extend(f"{scenario_id}:{issue}" for issue in live["issues"])

    status = "PROMOTION_READY" if not issues else "NOT_PROMOTABLE"
    receipt = {
        "schema_version": "scenario-catalog-promotion-audit-1.0",
        "status": status,
        "production_switched": False,
        "staged_root": str(staged),
        "staged_index_sha256": _sha256(index_path),
        "scenario_count": index.get("scenario_count"),
        "certified_count": sum(1 for item in entries if item.get("status") == "GAZEBO_CERTIFIED"),
        "issues": issues,
    }
    _write_json(staged / "promotion_audit.json", receipt)
    state_path = staged / "migration_state.json"
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        state["status"] = status
        state["production_switched"] = False
        state["promotion_audit_sha256"] = _sha256(staged / "promotion_audit.json")
        _write_json(state_path, state)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description="Versioned, non-promoting scenario catalog migration")
    commands = parser.add_subparsers(dest="command", required=True)
    snapshot = commands.add_parser("snapshot")
    snapshot.add_argument("--active-root", type=Path, required=True)
    snapshot.add_argument("--snapshot-root", type=Path, required=True)
    stage = commands.add_parser("stage")
    stage.add_argument("--catalog", type=Path, required=True)
    stage.add_argument("--base-world", type=Path, required=True)
    stage.add_argument("--active-root", type=Path, required=True)
    stage.add_argument("--snapshot-root", type=Path, required=True)
    stage.add_argument("--staged-root", type=Path, required=True)
    audit = commands.add_parser("audit")
    audit.add_argument("--staged-root", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "snapshot":
        result = snapshot_active(args.active_root, args.snapshot_root)
    elif args.command == "stage":
        result = stage_catalog(
            catalog_path=args.catalog, base_world=args.base_world,
            active_root=args.active_root, snapshot_root=args.snapshot_root,
            staged_root=args.staged_root,
        )
    else:
        result = audit_staged(args.staged_root)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
