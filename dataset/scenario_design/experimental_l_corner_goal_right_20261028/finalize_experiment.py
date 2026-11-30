#!/usr/bin/env python3
"""Bind the smoke-certified L-corner scene to one isolated Sim09 trial."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "dataset/scenario_design"))
sys.path.insert(0, str(ROOT / "dataset/scenario_design/experimental_extra_hard_20261028"))

from geometry_feasibility import resolution_sensitivity, static_preflight
from sim09_handler_binding import load_binding
from experimental_eval_contract import load_validation_protocol, select_validation_case
import scenario_handler_runtime
scenario_handler_runtime.PRIMARY_FAMILIES.add("EXPERIMENTAL_OBSTACLE_AVOIDANCE")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    candidate = json.loads((here / "candidate.json").read_text())
    manifest_path = here / "generated_compound" / candidate["scenario_instance_id"] / "materialization_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "GAZEBO_CERTIFIED":
        raise SystemExit("scene lacks a Gazebo smoke certificate")
    if len(manifest.get("obstacles", [])) != 1 or len(manifest["obstacles"][0].get("components", [])) != 2:
        raise SystemExit("materialized obstacle is not the declared two-arm L shape")

    static = static_preflight(candidate, 2.5, 0.175, 0.20)
    route = resolution_sensitivity(candidate, 2.5, 0.175, (0.05, 0.10), 0.20)
    if static["status"] != "STATIC_PREFLIGHT_PASS" or not all(item["GEOMETRIC_PATH_EXISTS"] for item in route["results"]):
        raise SystemExit("static geometry or route check failed")
    (here / "static_feasibility.json").write_text(json.dumps({
        "schema_version": "L_CORNER_STATIC_CHECK_V1",
        "status": static["status"],
        "robot_radius_m": 0.175,
        "navigation_margin_m": 0.20,
        "required_center_clearance_m": 0.375,
        "straight_start_goal_segment_blocked_by_obstacle": True,
        "path_checks": [{
            "resolution_m": item["resolution_m"],
            "GEOMETRIC_PATH_EXISTS": item["GEOMETRIC_PATH_EXISTS"],
            "reason": item["reason"],
            "explored_cell_count": item["explored_cell_count"],
            "grid_path_length_m": round(sum(
                ((b[0]-a[0])**2 + (b[1]-a[1])**2)**0.5
                for a, b in zip(item["path_xy"], item["path_xy"][1:])
            ), 3),
        } for item in route["results"]],
        "scope_note": "Grid reachability is not a guarantee that either controller will succeed.",
    }, indent=2, sort_keys=True) + "\n")

    if args.preflight_only:
        protocol_path = here / "experimental_protocol.json"
        protocol = load_validation_protocol(protocol_path)
        scenario_id = candidate["scenario_instance_id"]
        case = select_validation_case(protocol, panel="experimental", scenario_instance_id=scenario_id)
        bound = load_binding(
            manifest_path=here / "experimental_catalog.jsonl",
            handoff_index_path=here / "experimental_handoff.json",
            materialization_index_path=here / "generated_compound/materialization_index.json",
            scenario_instance_id=scenario_id,
            purpose="EVAL",
            expected_world_path=Path(manifest["generated_world_path"]),
            require_contact_system=True,
        )
        if case.catalog_sha256 != bound.runtime.catalog_sha256:
            raise SystemExit("protocol and runtime catalog identities differ")
        checkpoint = Path("training_runs/sim09_gui_training_8ge16fwl/checkpoint.pt")
        if not checkpoint.is_file():
            raise SystemExit(f"frozen actor checkpoint is missing: {checkpoint}")
        print(json.dumps({
            "preflight": "PASS",
            "scenario_instance_id": scenario_id,
            "world_sha256": bound.runtime.world_sha256,
            "obstacle_components": len(manifest["obstacles"][0]["components"]),
            "checkpoint": str(checkpoint.resolve()),
            "checkpoint_sha256": sha(checkpoint),
            "controller_modes": ["apf", "tld3"],
            "static_path_checks": route["interpretation"],
        }, indent=2, sort_keys=True))
        return

    catalog_row = dict(candidate)
    catalog_row.update({
        "approval_state": "APPROVED",
        "reviewer_status": "APPROVED",
        "reviewer_decision_id": "USER_REQUESTED_EXPERIMENT_ONLY",
        "approval_scope": "USER_REQUESTED_EXPERIMENT_ONLY",
        "live_feasibility_status": "GAZEBO_CERTIFIED",
        "live_feasibility_evidence_id": "gazebo_smoke_evidence.json",
        "feasibility_status": "STATIC_PREFLIGHT_PASS",
    })
    catalog_path = here / "experimental_catalog.jsonl"
    catalog_path.write_text(json.dumps(catalog_row, sort_keys=True) + "\n")
    catalog_hash = sha(catalog_path)

    handoff_path = here / "experimental_handoff.json"
    handoff_path.write_text(json.dumps({
        "schema_version": "EXPERIMENTAL_SCENE_HANDOFF_V1",
        "approval_scope": "USER_REQUESTED_EXPERIMENT_ONLY",
        "scenario_manifest_sha256": catalog_hash,
    }, indent=2, sort_keys=True) + "\n")

    index_path = here / "generated_compound/materialization_index.json"
    protocol_path = here / "experimental_protocol.json"
    protocol_path.write_text(json.dumps({
        "schema_version": "SIM09_EXPERIMENTAL_SCENE_V1",
        "purpose": "USER_REQUESTED_EXPERIMENT_ONLY",
        "catalog_path": str(catalog_path.resolve()),
        "catalog_sha256": catalog_hash,
        "materialization_index_path": str(index_path.resolve()),
        "materialization_index_sha256": sha(index_path),
        "handoff_index_path": str(handoff_path.resolve()),
        "handoff_index_sha256": sha(handoff_path),
        "selection_priority": ["OBSERVE_ONLY"],
    }, indent=2, sort_keys=True) + "\n")

    # Start from the installed evaluation defaults; override only this isolated
    # scene's immutable bindings and one-trial bookkeeping.
    base = yaml.safe_load((ROOT / "params/qbot2e_sim09_eval.yaml").read_text())
    params = base["qbot_tld3_evaluator"]["ros__parameters"]
    params.update({
        "approved_pool_enabled": False,
        "fixed_s8_scenario_instance_id": candidate["scenario_instance_id"],
        "fixed_s8_manifest": str(catalog_path.resolve()),
        "fixed_s8_materialization_index": str(index_path.resolve()),
        "fixed_s8_handoff_index": str(handoff_path.resolve()),
        "fixed_s8_world_path": str(Path(manifest["generated_world_path"]).resolve()),
        "fixed_s8_use_loaded_world_for_first_episode": True,
        "handler_reset_authority_enabled": True,
        "handler_readiness_evidence_enabled": True,
        "handler_readiness_only": False,
        "handler_scenario_purpose": "EVAL",
        "scenario_file": str((ROOT / "params/qbot2e_scenarios.yaml").resolve()),
        "world_name": "lab",
        "world_half_extent_m": 2.5,
        "use_gazebo_world_pose": True,
        "goal_marker_entity": "goal_marker",
        "robot_entity_name": "qbot2e",
        "goal_threshold_m": 0.15,
        "maximum_episode_steps": 600,
        "history_length": 9,
        "maximum_linear_speed_mps": 0.5,
        "maximum_angular_speed_radps": 1.57,
        "evaluation_repetitions": 1,
        "clear_previous_evaluation": True,
        "validation_protocol_path": str(protocol_path.resolve()),
        "evaluation_panel": "experimental",
        "allow_legacy_pose_transfer": False,
        "device": "auto",
        "terminal_handshake_timeout_s": 5.0,
    })
    params_path = here / "l_corner_eval_params.yaml"
    params_path.write_text(yaml.safe_dump(base, sort_keys=False))

    if not args.preflight_only:
        print(json.dumps({
            "catalog": str(catalog_path),
            "protocol": str(protocol_path),
            "params": str(params_path),
            "world": manifest["generated_world_path"],
        }, indent=2))


if __name__ == "__main__":
    main()
