#!/usr/bin/env python3
"""Fail-closed certification of a bounded fixed-S8 transition capture.

This tool is deliberately offline.  It reads artifacts produced by a future
authorized pilot, but never starts Gazebo, commands the robot, or collects data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from s8_runtime_scenario import load_s8_runtime_scenario
from raw_capture_core import read_depth_payload
from unified_ledger import canonical_sha256
from unified_traceability import build_transition_links


class PilotValidationError(ValueError):
    pass


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise PilotValidationError(f"missing artifact: {path}")
    try:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, json.JSONDecodeError) as exc:
        raise PilotValidationError(f"cannot read JSONL artifact {path}: {exc}") from exc


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _finite_vector(row: dict[str, Any], field: str, length: int) -> list[float]:
    value = row.get(field)
    if not isinstance(value, list) or len(value) != length:
        raise PilotValidationError(f"{field} must contain exactly {length} values")
    try:
        numbers = [float(item) for item in value]
    except (TypeError, ValueError) as exc:
        raise PilotValidationError(f"{field} contains a nonnumeric value") from exc
    if not all(math.isfinite(item) for item in numbers):
        raise PilotValidationError(f"{field} contains a non-finite value")
    return numbers


def _require_finite_scalars(row: dict[str, Any], fields: tuple[str, ...]) -> None:
    for field in fields:
        value = row.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise PilotValidationError(f"{field} must be a finite measured value")


def _verify_ledger_hash(row: dict[str, Any]) -> None:
    claimed = row.get("ledger_row_sha256")
    unhashed = dict(row)
    unhashed.pop("ledger_row_sha256", None)
    if not isinstance(claimed, str) or canonical_sha256(unhashed) != claimed:
        raise PilotValidationError("Level-A row hash is invalid")


def _index_observations(rows: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    result: dict[int, dict[str, Any]] = {}
    for row in rows:
        stamp = row.get("observation_source_timestamp_ns")
        if not isinstance(stamp, int):
            raise PilotValidationError("observation has no integer source timestamp")
        if stamp in result and result[stamp] != row:
            raise PilotValidationError(f"ambiguous observation timestamp: {stamp}")
        _finite_vector(row, "vector", 22)
        result[stamp] = row
    return result


def _index_and_verify_frames(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        identifier = row.get("raw_depth_frame_id")
        if not isinstance(identifier, str) or not identifier:
            raise PilotValidationError("depth frame lacks identity")
        if identifier in result and result[identifier] != row:
            raise PilotValidationError(f"ambiguous depth frame identity: {identifier}")
        path = Path(str(row.get("payload_path", ""))).expanduser().resolve()
        if not path.is_file():
            raise PilotValidationError(f"raw-depth payload missing or hash-invalid: {identifier}")
        try:
            payload = read_depth_payload(row)
        except (OSError, ValueError) as exc:
            raise PilotValidationError(
                f"raw-depth payload missing or hash-invalid: {identifier}") from exc
        if row.get("encoding") != "32FC1":
            raise PilotValidationError(f"unexpected depth encoding for {identifier}: {row.get('encoding')}")
        height, width, step = row.get("height"), row.get("width"), row.get("step_bytes")
        if not all(isinstance(value, int) and value > 0 for value in (height, width, step)):
            raise PilotValidationError(f"invalid depth dimensions for {identifier}")
        if len(payload) != height * step:
            raise PilotValidationError(f"depth payload byte count disagrees with metadata: {identifier}")
        result[identifier] = row
    return result


def validate_pilot(*, ledger_path: Path, observations_path: Path, depth_frames_path: Path,
                   manifest_path: Path, materialization_index_path: Path,
                   scenario_instance_id: str, world_path: Path, history_length: int = 9) -> dict[str, Any]:
    """Certify exactly one captured transition without executing the runtime."""
    if history_length != 9:
        raise PilotValidationError("this stage is authoritative Sim09 H9 only")
    runtime = load_s8_runtime_scenario(
        manifest_path=manifest_path,
        materialization_index_path=materialization_index_path,
        scenario_instance_id=scenario_instance_id,
        expected_world_path=world_path,
        require_train_pool=True,
    )
    ledger = _read_jsonl(ledger_path)
    if len(ledger) != 1:
        raise PilotValidationError(f"bounded pilot must contain exactly one Level-A row, found {len(ledger)}")
    row = ledger[0]
    _verify_ledger_hash(row)
    if row.get("scenario_instance_id") != runtime.scenario_instance_id:
        raise PilotValidationError("ledger scenario identity differs from selected S8 identity")
    if row.get("configuration_hash") != runtime.configuration_hash:
        raise PilotValidationError("ledger configuration hash differs from selected S8 configuration")
    if row.get("scenario_source_id") != runtime.source_scenario_id:
        raise PilotValidationError("ledger source scenario differs from selected S8 source")
    if row.get("collection_phase") != "AUTONOMOUS_EXPLORATION":
        raise PilotValidationError("this fixed-S8 pilot validator expects autonomous Sim09 control")

    observation_t = _finite_vector(row, "observation_t", 22)
    observation_tp1 = _finite_vector(row, "observation_tp1", 22)
    _finite_vector(row, "normalized_action_executed", 2)
    _require_finite_scalars(row, (
        "command_v_mps", "command_omega_radps", "measured_v_mps",
        "measured_omega_radps", "reward_total",
    ))
    start, end = row.get("control_tick_start_ns"), row.get("control_tick_end_ns")
    if not isinstance(start, int) or not isinstance(end, int) or end <= start:
        raise PilotValidationError("control interval is missing or nonpositive")
    t_stamp, tp1_stamp = row.get("observation_t_source_stamp_ns"), row.get("observation_tp1_source_stamp_ns")
    if not isinstance(t_stamp, int) or not isinstance(tp1_stamp, int) or tp1_stamp <= t_stamp:
        raise PilotValidationError("observation source timestamps are missing or nonchronological")

    history = row.get("history_source_observation_stamps_ns")
    if not isinstance(history, list) or not history or len(history) > history_length:
        raise PilotValidationError("history source references must contain between one and nine timestamps")
    if not all(isinstance(stamp, int) for stamp in history) or history != sorted(history) or history[-1] != t_stamp:
        raise PilotValidationError("history references are not chronological and ending at observation_t")
    actor_status = row.get("actor_output_status")
    if actor_status == "LIVE_ACTOR_PRE_NOISE":
        if len(history) != history_length:
            raise PilotValidationError("live H9 actor row must reference exactly nine source observations")
        _finite_vector(row, "actor_pre_noise_proposal", 2)
        _finite_vector(row, "actor_exploration_noise", 2)
        actor_evidence = "LIVE_H9_ACTOR_VERIFIED"
    elif actor_status == "ACTOR_NOT_AVAILABLE":
        if not isinstance(row.get("actor_missing_reason"), str) or not row["actor_missing_reason"]:
            raise PilotValidationError("unavailable actor requires an explicit reason")
        if row.get("actor_pre_noise_proposal") is not None:
            raise PilotValidationError("unavailable actor cannot claim a pre-noise proposal")
        actor_evidence = "NOT_EXERCISED_WARMUP_ACTION"
    else:
        raise PilotValidationError(f"unsupported actor status for autonomous pilot: {actor_status}")

    observations = _read_jsonl(observations_path)
    observation_index = _index_observations(observations)
    required_stamps = [t_stamp, tp1_stamp, *history]
    missing = [stamp for stamp in required_stamps if stamp not in observation_index]
    if missing:
        raise PilotValidationError(f"missing source observations: {missing}")
    unbound = [
        stamp for stamp in required_stamps
        if observation_index[stamp].get("depth_binding_status") != "MATCHED_EXACT_SOURCE_TIMESTAMP"
    ]
    if unbound:
        raise PilotValidationError(f"referenced observations lack exact raw-depth binding: {unbound}")
    if observation_index[t_stamp]["vector"] != observation_t:
        raise PilotValidationError("observation_t differs from its source observation record")
    if observation_index[tp1_stamp]["vector"] != observation_tp1:
        raise PilotValidationError("observation_tp1 differs from its source observation record")

    links = build_transition_links(ledger, observations)
    link = links[0]
    frames = _index_and_verify_frames(_read_jsonl(depth_frames_path))
    linked_ids = [link["observation_t_raw_depth_frame_id"], link["observation_tp1_raw_depth_frame_id"],
                  *link["history_raw_depth_frame_ids"]]
    absent_frames = [identifier for identifier in linked_ids if identifier not in frames]
    if absent_frames:
        raise PilotValidationError(f"linked raw-depth metadata is missing: {absent_frames}")

    return {
        "schema_version": "fixed-s8-transition-pilot-certification-1.0",
        "status": "PASS_REAL_SINGLE_TRANSITION",
        "execution_performed": False,
        "transition_count": 1,
        "scenario_instance_id": runtime.scenario_instance_id,
        "scenario_source_id": runtime.source_scenario_id,
        "configuration_hash": runtime.configuration_hash,
        "world_sha256": runtime.world_sha256,
        "ledger_row_id": row["ledger_row_id"],
        "ledger_row_sha256": row["ledger_row_sha256"],
        "history_length_authority": history_length,
        "history_reference_count": len(history),
        "actor_evidence": actor_evidence,
        "raw_depth_frame_ids": linked_ids,
        "transition_depth_link_sha256": link["transition_depth_link_sha256"],
        "checks": [
            "APPROVED_CERTIFIED_TRAIN_POOL_S8_IDENTITY",
            "IMMUTABLE_LEVEL_A_HASH",
            "CHRONOLOGICAL_22D_OBSERVATIONS",
            "EXECUTED_ACTION_COMMAND_MEASUREMENT_REWARD",
            "SOURCE_TRUE_H9_HISTORY_POLICY",
            "EXACT_TIMESTAMP_RAW_DEPTH_LINKS",
            "RAW_DEPTH_PAYLOAD_HASHES_AND_METADATA",
        ],
        "limitations": [] if actor_evidence == "LIVE_H9_ACTOR_VERIFIED" else [
            "H9 actor proposal was not exercised because this row is an explicit warm-up action."
        ],
        "input_sha256": {
            "ledger": _sha256(ledger_path),
            "observations": _sha256(observations_path),
            "depth_frames": _sha256(depth_frames_path),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate one future fixed-S8 transition pilot")
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--depth-frames", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--materialization-index", type=Path, required=True)
    parser.add_argument("--scenario-instance-id", required=True)
    parser.add_argument("--world", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = validate_pilot(
        ledger_path=args.ledger, observations_path=args.observations,
        depth_frames_path=args.depth_frames, manifest_path=args.manifest,
        materialization_index_path=args.materialization_index,
        scenario_instance_id=args.scenario_instance_id, world_path=args.world,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
