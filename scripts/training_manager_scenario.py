#!/usr/bin/env python3
"""Read-only Scenario Manager facade over the approved S8 scenario handoff.

It deliberately does not classify geometry, edit manifests, or start Gazebo.
Scene execution remains blocked until TM2 binds the live reset acknowledgement
interface.  This keeps the manager an owner of selection/provenance, not of the
optimizer or of a second scenario taxonomy.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
from typing import Any, Callable, Iterable


TRAIN_PARTITION = "TRAIN_POOL"
HELDOUT_PARTITIONS = frozenset({"WITHIN_FAMILY_HOLDOUT", "STRUCTURAL_HOLDOUT", "STRESS_EVAL"})


class ScenarioContractError(ValueError):
    """Raised when a frozen scenario artifact cannot safely be consumed."""


@dataclass(frozen=True)
class SceneHandle:
    scenario_instance_id: str
    configuration_hash: str
    generated_world_path: str
    generated_world_sha256: str


class LiveResetBindingError(RuntimeError):
    """A live scene did not acknowledge a manifest-bound reset."""


class LiveResetBinding:
    """Small adapter boundary for the established Gazebo reset handshake.

    The caller owns session launch and supplies an acknowledgement function;
    this manager owns immutable scene identity and fail-closed validation.
    """

    def __init__(self, acknowledge: Callable[[SceneHandle, int], dict[str, Any]]) -> None:
        self._acknowledge = acknowledge

    def reset(self, handle: SceneHandle, seed: int) -> dict[str, Any]:
        evidence = self._acknowledge(handle, int(seed))
        if not isinstance(evidence, dict) or evidence.get("service_reply") is not True:
            raise LiveResetBindingError("Gazebo reset did not acknowledge true")
        if evidence.get("generated_world_sha256") != handle.generated_world_sha256:
            raise LiveResetBindingError("live reset evidence world hash differs from selected scene")
        if not isinstance(evidence.get("ready_entities"), list) or not evidence["ready_entities"]:
            raise LiveResetBindingError("live reset has no post-reset ready entities")
        return dict(evidence)


def gazebo_world_control_binding(world_name: str, ready_entities: Iterable[str], *,
                                 environment: dict[str, str] | None = None,
                                 timeout_s: float = 5.0) -> LiveResetBinding:
    """Bind to Gazebo's existing world-control service; never starts a world."""
    required = tuple(sorted(set(ready_entities)))
    if not world_name or not required:
        raise ValueError("world_name and ready_entities are required")
    env = dict(os.environ if environment is None else environment)

    def acknowledge(handle: SceneHandle, seed: int) -> dict[str, Any]:
        control = f"/world/{world_name}/control"
        reply = subprocess.run(
            ["gz", "service", "-s", control, "--reqtype", "gz.msgs.WorldControl",
             "--reptype", "gz.msgs.Boolean", "--timeout", str(int(timeout_s * 1000)),
             "--req", "reset: {all: true}"], env=env, text=True, capture_output=True,
            timeout=timeout_s + 2.0, check=False)
        if reply.returncode != 0 or "data: true" not in reply.stdout:
            raise LiveResetBindingError(f"world reset failed: {reply.stderr[:300]}")
        poses = subprocess.run(["gz", "topic", "-e", "-t", f"/world/{world_name}/pose/info", "-n", "1"],
                               env=env, text=True, capture_output=True, timeout=timeout_s + 2.0, check=False)
        if poses.returncode != 0:
            raise LiveResetBindingError(f"post-reset pose query failed: {poses.stderr[:300]}")
        observed = [name for name in required if f'name: "{name}"' in poses.stdout]
        return {"service_reply": True, "generated_world_sha256": handle.generated_world_sha256,
                "ready_entities": observed, "reset_seed": seed, "world_name": world_name}

    return LiveResetBinding(acknowledge)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ScenarioManager:
    """Validate and select immutable approved scenarios without runtime mutation."""

    def __init__(self, manifest_path: Path, materialization_index_path: Path,
                 reset_binding: LiveResetBinding | None = None) -> None:
        self.manifest_path = manifest_path.resolve()
        self.materialization_index_path = materialization_index_path.resolve()
        self._manifest_hash = _sha256(self.manifest_path)
        rows = [json.loads(line) for line in self.manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        index = json.loads(self.materialization_index_path.read_text(encoding="utf-8"))
        by_materialization = {
            row["scenario_instance_id"]: row for row in index.get("entries", [])
        }
        if not rows:
            raise ScenarioContractError("approved scenario manifest is empty")
        self._records: dict[str, dict[str, Any]] = {}
        self._reset_binding = reset_binding
        for row in rows:
            self._validate_record(row, by_materialization)
            scenario_id = row["scenario_instance_id"]
            if scenario_id in self._records:
                raise ScenarioContractError(f"duplicate scenario_instance_id: {scenario_id}")
            self._records[scenario_id] = row

    @staticmethod
    def _validate_record(row: dict[str, Any], materializations: dict[str, dict[str, Any]]) -> None:
        required = ("scenario_instance_id", "configuration_hash", "primary_family", "partition", "reviewer_status", "approval_state", "live_feasibility_status")
        missing = [field for field in required if not isinstance(row.get(field), str) or not row[field]]
        if missing:
            raise ScenarioContractError(f"scenario is missing critical fields: {missing}")
        if row["partition"] not in {TRAIN_PARTITION, *HELDOUT_PARTITIONS}:
            raise ScenarioContractError(f"unsupported scenario partition: {row['partition']}")
        if row["reviewer_status"] != "APPROVED" or row["approval_state"] != "APPROVED":
            raise ScenarioContractError(f"scenario is not approved: {row['scenario_instance_id']}")
        if row["live_feasibility_status"] != "GAZEBO_CERTIFIED":
            raise ScenarioContractError(f"scenario lacks Gazebo certification: {row['scenario_instance_id']}")
        materialization = materializations.get(row["scenario_instance_id"])
        if materialization is None:
            raise ScenarioContractError(f"scenario has no materialization: {row['scenario_instance_id']}")
        if materialization.get("status") != "GAZEBO_CERTIFIED":
            raise ScenarioContractError(f"materialization is not Gazebo certified: {row['scenario_instance_id']}")
        if materialization.get("configuration_hash") != row["configuration_hash"]:
            raise ScenarioContractError(f"configuration hash mismatch: {row['scenario_instance_id']}")

    @property
    def catalog_hash(self) -> str:
        return self._manifest_hash

    def record(self, scenario_instance_id: str) -> dict[str, Any]:
        try:
            return dict(self._records[scenario_instance_id])
        except KeyError as exc:
            raise ScenarioContractError(f"unknown scenario_instance_id: {scenario_instance_id}") from exc

    def scene_handle(self, scenario_instance_id: str) -> SceneHandle:
        record = self.record(scenario_instance_id)
        materializations = json.loads(self.materialization_index_path.read_text(encoding="utf-8"))["entries"]
        entry = next(item for item in materializations if item["scenario_instance_id"] == scenario_instance_id)
        world = Path(entry["manifest_path"]).resolve().parent / "world.sdf"
        if not world.is_file() or _sha256(world) != entry["generated_world_sha256"]:
            raise ScenarioContractError(f"generated world hash mismatch: {scenario_instance_id}")
        return SceneHandle(scenario_instance_id, record["configuration_hash"], str(world), entry["generated_world_sha256"])

    def load(self, scenario_instance_id: str) -> dict[str, Any]:
        """Select one immutable approved asset; never mutate its geometry."""
        record = self.record(scenario_instance_id)
        return {"scenario_catalog_hash": self.catalog_hash,
                "scene_handle": self.scene_handle(scenario_instance_id).__dict__,
                "start_pose_world": record["start"], "goal_pose_world": record["goal"],
                "partition": record["partition"], "status": "READY_FOR_LIVE_RESET"}

    def select_train(self, *, seed: int, allowed_ids: Iterable[str] | None = None) -> dict[str, Any]:
        allowed = set(allowed_ids) if allowed_ids is not None else None
        candidates = [
            record for record in self._records.values()
            if record["partition"] == TRAIN_PARTITION and (allowed is None or record["scenario_instance_id"] in allowed)
        ]
        if not candidates:
            raise ScenarioContractError("no eligible TRAIN_POOL scenario for requested selection")
        candidates.sort(key=lambda row: row["scenario_instance_id"])
        return dict(random.Random(seed).choice(candidates))

    def reset_request(self, scenario_instance_id: str, reset_seed: int) -> dict[str, Any]:
        """Return an auditable reset request; do not pretend a live reset occurred."""
        handle = self.scene_handle(scenario_instance_id)
        record = self.record(scenario_instance_id)
        request = {
            "scenario_catalog_hash": self.catalog_hash,
            "scenario_instance_id": scenario_instance_id,
            "reset_seed": int(reset_seed),
            "scene_handle": handle.__dict__,
            "start_pose_world": record["start"],
            "goal_pose_world": record["goal"],
        }
        if self._reset_binding is None:
            return {**request, "status": "BLOCKED_LIVE_RESET_BINDING",
                    "reason": "no verified live reset acknowledgement binding"}
        evidence = self._reset_binding.reset(handle, int(reset_seed))
        # This acknowledges the boundary's evidence only.  Whether the
        # acknowledgement was obtained from a real Gazebo session is an
        # integration-stage fact, not something a generic callback (or a
        # unit-test double) can prove here.
        return {**request, "status": "RESET_ACKNOWLEDGED", "reset_evidence": evidence}
