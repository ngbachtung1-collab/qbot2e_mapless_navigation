"""Fail-closed runtime adapter for immutable Scenario Design manifests.

This module is deliberately independent of ROS.  It gives the existing
Sim09 node one unambiguous handoff point without pretending that a successful
Gazebo transport request proves a scene is ready.  A ROS/Gazebo backend must
implement :class:`SceneBackend` and supply measured verification before a
``ScenarioReady`` can be returned.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
import threading
from typing import Any, Iterable, Protocol


TRAINING_PURPOSES = {"EXPERT", "FREE_EXPLORE", "ONLINE_TRAINING", "BOOTSTRAP", "PILOT"}
READ_ONLY_PURPOSES = {"EVAL", "FREE_ROAMING", "INFERENCE"}
ALL_PURPOSES = TRAINING_PURPOSES | READ_ONLY_PURPOSES
PRIMARY_FAMILIES = {
    "OPEN_GOAL_APPROACH", "LATERAL_OBSTRUCTION", "FRONTAL_BLOCKAGE",
    "NARROW_PASSAGE", "MULTI_OBSTACLE_ROUTE", "MIXED", "UNKNOWN",
}


class ScenarioHandlerError(RuntimeError):
    """Concrete, safe-to-record Scenario Handler refusal."""


def canonical_json_hash(value: Any) -> str:
    """Return the stable JSON hash used for handler-owned immutable records."""
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                         allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class ScenarioRequest:
    request_id: str
    catalog_hash: str
    purpose: str
    partition_allowlist: tuple[str, ...]
    requested_scenario_instance_id: str | None = None
    selector_config_id: str | None = None
    reset_seed: int | None = None
    requested_at_monotonic_ns: int | None = None

    def validate(self) -> None:
        if not self.request_id:
            raise ScenarioHandlerError("INVALID_REQUEST_ID")
        if self.purpose not in ALL_PURPOSES:
            raise ScenarioHandlerError("INVALID_PURPOSE")
        if not self.catalog_hash:
            raise ScenarioHandlerError("MISSING_CATALOG_HASH")
        if bool(self.requested_scenario_instance_id) == bool(self.selector_config_id):
            raise ScenarioHandlerError("EXACT_ID_XOR_SELECTOR_REQUIRED")
        if not self.partition_allowlist:
            raise ScenarioHandlerError("EMPTY_PARTITION_ALLOWLIST")


@dataclass(frozen=True)
class ScenarioReady:
    request_id: str
    scenario_instance_id: str
    catalog_hash: str
    reset_generation: int
    world_name: str
    robot_start_pose_world: tuple[float, float, float]
    goal_world_xy: tuple[float, float]
    scene_verified: bool
    robot_pose_verified: bool
    obstacle_poses_verified: bool
    goal_observation_verified: bool
    clock_epoch_id: str
    ready_receipt_monotonic_ns: int
    evidence_ref: str
    # Per-scene identity is required by recorder provenance.  Keeping a
    # default preserves legacy pure-handler fixture construction; the expert
    # recorder bridge rejects an empty value.
    configuration_hash: str = ""
    scenario_source_id: str = ""
    scenario_family_id: str = ""


@dataclass(frozen=True)
class Selection:
    record: dict[str, Any]
    reason: str
    candidate_ids: tuple[str, ...]
    draw_id: str | None


class SceneBackend(Protocol):
    """The only world-changing dependency required by ``ScenarioHandler``."""

    def prepare(self, record: dict[str, Any], reset_generation: int,
                clock_epoch_id: str, request: ScenarioRequest) -> dict[str, Any]:
        """Return independently measured scene/pose/goal verification evidence."""


class CatalogAdapter:
    """Load the approved legacy S8 JSONL without rewriting its source rows."""

    def __init__(self, manifest_path: Path) -> None:
        self.path = manifest_path.resolve()
        if not self.path.is_file():
            raise ScenarioHandlerError(f"CATALOG_NOT_FOUND:{self.path}")
        self.records = self._read()
        self.by_id = {str(row["scenario_instance_id"]): row for row in self.records}
        # Hash the exact immutable file bytes.  This is the catalog identity at
        # the adapter boundary; per-row configuration hashes remain untouched.
        self.catalog_hash = hashlib.sha256(self.path.read_bytes()).hexdigest()

    def _read(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        seen: set[str] = set()
        for line_number, text in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
            if not text.strip():
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ScenarioHandlerError(f"MALFORMED_CATALOG_JSON:{line_number}") from exc
            if not isinstance(row, dict):
                raise ScenarioHandlerError(f"CATALOG_ROW_NOT_OBJECT:{line_number}")
            self._validate_row(row, line_number)
            identifier = str(row["scenario_instance_id"])
            if identifier in seen:
                raise ScenarioHandlerError(f"DUPLICATE_SCENARIO_ID:{identifier}")
            seen.add(identifier)
            rows.append(row)
        if not rows:
            raise ScenarioHandlerError("EMPTY_CATALOG")
        return sorted(rows, key=lambda row: str(row["scenario_instance_id"]))

    @staticmethod
    def _validate_row(row: dict[str, Any], line_number: int) -> None:
        required = {"scenario_instance_id", "configuration_hash", "primary_family",
                    "partition", "start", "goal", "obstacles", "schema_version"}
        missing = sorted(required - row.keys())
        if missing:
            raise ScenarioHandlerError(f"CATALOG_MISSING_FIELDS:{line_number}:{','.join(missing)}")
        if row["primary_family"] not in PRIMARY_FAMILIES:
            raise ScenarioHandlerError(f"INVALID_PRIMARY_FAMILY:{row['scenario_instance_id']}")
        if not isinstance(row["obstacles"], list) or not isinstance(row["start"], dict) or not isinstance(row["goal"], dict):
            raise ScenarioHandlerError(f"INVALID_GEOMETRY_ROW:{row['scenario_instance_id']}")

    def eligible(self, request: ScenarioRequest) -> list[dict[str, Any]]:
        requested_partitions = set(request.partition_allowlist)
        result: list[dict[str, Any]] = []
        for row in self.records:
            partition = str(row["partition"])
            if partition not in requested_partitions:
                continue
            if request.purpose in TRAINING_PURPOSES and partition != "TRAIN_POOL":
                continue
            # Evaluation/free roaming partitions are explicitly supplied by
            # their manager; the handler never quietly expands them.
            result.append(row)
        return result


class ScenarioSelector:
    """Deterministic exact lookup or explicitly seeded uniform selection."""

    @staticmethod
    def select(catalog: CatalogAdapter, request: ScenarioRequest) -> Selection:
        request.validate()
        if request.catalog_hash != catalog.catalog_hash:
            raise ScenarioHandlerError("CATALOG_HASH_MISMATCH")
        eligible = catalog.eligible(request)
        if request.requested_scenario_instance_id:
            row = catalog.by_id.get(request.requested_scenario_instance_id)
            if row is None:
                raise ScenarioHandlerError("SCENARIO_NOT_FOUND")
            if row not in eligible:
                raise ScenarioHandlerError("SCENARIO_NOT_ELIGIBLE")
            return Selection(row, "EXACT_ID", (str(row["scenario_instance_id"]),), None)
        if not eligible:
            raise ScenarioHandlerError("NO_ELIGIBLE_SCENARIOS")
        if request.reset_seed is None:
            raise ScenarioHandlerError("SELECTOR_SEED_REQUIRED")
        candidate_ids = tuple(str(row["scenario_instance_id"]) for row in eligible)
        index = random.Random(request.reset_seed).randrange(len(eligible))
        return Selection(eligible[index], "UNIFORM_SELECTOR", candidate_ids,
                         f"{request.selector_config_id}:{request.reset_seed}:{index}")


class ScenarioHandler:
    """Serializes world changes and returns only measured-ready scene tokens."""

    def __init__(self, catalog: CatalogAdapter, backend: SceneBackend) -> None:
        self.catalog = catalog
        self.backend = backend
        self._lock = threading.Lock()
        self._generation = 0
        self._completed: dict[str, ScenarioReady] = {}

    def prepare(self, request: ScenarioRequest) -> ScenarioReady:
        with self._lock:
            previous = self._completed.get(request.request_id)
            if previous is not None:
                return previous
            selection = ScenarioSelector.select(self.catalog, request)
            self._generation += 1
            generation = self._generation
            epoch = f"reset-{generation}"
            evidence = self.backend.prepare(selection.record, generation, epoch, request)
            required = {"world_name", "scene_verified", "robot_pose_verified",
                        "obstacle_poses_verified", "goal_observation_verified",
                        "robot_start_pose_world", "goal_world_xy", "evidence_ref",
                        "ready_receipt_monotonic_ns"}
            missing = required - evidence.keys()
            if missing:
                raise ScenarioHandlerError(f"BACKEND_EVIDENCE_MISSING:{','.join(sorted(missing))}")
            flags = (evidence["scene_verified"], evidence["robot_pose_verified"],
                     evidence["obstacle_poses_verified"], evidence["goal_observation_verified"])
            if not all(value is True for value in flags):
                raise ScenarioHandlerError("SETUP_FAILED_UNVERIFIED_SCENE")
            ready = ScenarioReady(
                request_id=request.request_id,
                scenario_instance_id=str(selection.record["scenario_instance_id"]),
                catalog_hash=self.catalog.catalog_hash,
                reset_generation=generation,
                world_name=str(evidence["world_name"]),
                robot_start_pose_world=tuple(float(v) for v in evidence["robot_start_pose_world"]),
                goal_world_xy=tuple(float(v) for v in evidence["goal_world_xy"]),
                scene_verified=True, robot_pose_verified=True,
                obstacle_poses_verified=True, goal_observation_verified=True,
                clock_epoch_id=epoch,
                ready_receipt_monotonic_ns=int(evidence["ready_receipt_monotonic_ns"]),
                evidence_ref=str(evidence["evidence_ref"]),
                configuration_hash=str(selection.record["configuration_hash"]),
                scenario_source_id=str(selection.record.get("source_scenario_id", "")),
                scenario_family_id=str(selection.record["primary_family"]),
            )
            self._completed[request.request_id] = ready
            return ready

    @staticmethod
    def ready_json(ready: ScenarioReady) -> str:
        return json.dumps(asdict(ready), sort_keys=True, separators=(",", ":"))
