#!/usr/bin/env python3
"""Approved scenario selection, binding and readiness evidence."""
from __future__ import annotations

if __name__ == "__main__":
    from core.scenario_manager import validation_preflight_main
    validation_preflight_main()
    raise SystemExit
from dataclasses import asdict, dataclass
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import threading
import yaml
from typing import Any, Callable, Iterable, Protocol, Optional
import xml.etree.ElementTree as ET


@dataclass(frozen=True)
class BoxFootprint:
    """One obstacle-local oriented box used by production collision checks."""

    x: float
    y: float
    yaw: float
    size_x: float
    size_y: float


@dataclass(frozen=True)
class ObstaclePose:
    name: str
    x: float
    y: float
    yaw: float = 0.0
    footprint: tuple[BoxFootprint, ...] = ()


@dataclass(frozen=True)
class DynamicPath:
    obstacle: str
    start_x: float
    start_y: float
    end_x: float
    end_y: float
    speed_mps: float

    @property
    def length_m(self) -> float:
        return math.hypot(self.end_x - self.start_x, self.end_y - self.start_y)


@dataclass(frozen=True)
class ScenarioSpec:
    scenario_id: str
    category: str
    split: str
    goal_x: float
    goal_y: float
    obstacles: tuple[ObstaclePose, ...]
    dynamic: Optional[DynamicPath] = None
    initial_yaw: float = 0.0
    starting_clearance_class: str = "unspecified"
    starting_clearance_m: float = math.inf
    variant: str = "default"
    curriculum_level: int = 0
    start_x: float = 0.0
    start_y: float = 0.0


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


class ScenarioManifestBindingError(ValueError):
    pass


def load_source_scenario_bindings(path: Path) -> dict[str, dict[str, str]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    result: dict[str, dict[str, str]] = {}
    for row in rows:
        source = row.get("source_scenario_id")
        instance = row.get("scenario_instance_id")
        config = row.get("configuration_hash")
        if not all(isinstance(value, str) and value for value in (source, instance, config)):
            raise ScenarioManifestBindingError("approved manifest row lacks source/instance/configuration identity")
        if source in result:
            raise ScenarioManifestBindingError(f"duplicate source_scenario_id: {source}")
        result[source] = {"scenario_instance_id": instance, "configuration_hash": config}
    if not result:
        raise ScenarioManifestBindingError("approved scenario manifest is empty")
    return result


def require_binding(bindings: dict[str, dict[str, str]], source_scenario_id: str) -> dict[str, str]:
    try:
        return bindings[source_scenario_id]
    except KeyError as exc:
        raise ScenarioManifestBindingError(
            f"runtime source scenario is absent from approved S8 manifest: {source_scenario_id}"
        ) from exc


class ScenarioReadyEvidenceError(RuntimeError):
    """A concrete reason that a complete ScenarioReady proof is unavailable."""


class ScenarioReadyEvidenceStore:
    """In-process, generation-keyed receipt store for a live readiness probe.

    ROS callbacks may call ``record_sensor`` and ``record_scene`` in either
    order.  ``consume`` is deliberately single-use, preventing a previous
    reset's measurements from being reused for another ScenarioReady token.
    The class performs no polling, timing inference, or request-ID generation.
    """

    def __init__(self) -> None:
        self._sensor: dict[tuple[str, int, str], dict[str, Any]] = {}
        self._scene: dict[tuple[str, int, str], dict[str, Any]] = {}

    @staticmethod
    def _key(evidence: dict[str, Any]) -> tuple[str, int, str]:
        request_id = evidence.get("request_id")
        generation = evidence.get("reset_generation")
        epoch = evidence.get("clock_epoch_id")
        if not isinstance(request_id, str) or not request_id or not isinstance(generation, int) or generation <= 0 or not isinstance(epoch, str) or not epoch:
            raise ScenarioReadyEvidenceError("EVIDENCE_BINDING_INVALID")
        return request_id, generation, epoch

    def record_sensor(self, evidence: dict[str, Any]) -> None:
        self._sensor[self._key(evidence)] = dict(evidence)

    def record_scene(self, evidence: dict[str, Any]) -> None:
        self._scene[self._key(evidence)] = dict(evidence)

    def consume(self, expected: dict[str, Any]) -> dict[str, Any]:
        key = self._key(expected)
        sensor = self._sensor.get(key)
        scene = self._scene.get(key)
        if sensor is None or scene is None:
            raise ScenarioReadyEvidenceError("WAITING_BOUND_READINESS_EVIDENCE")
        result = combine_readiness_evidence(sensor_evidence=sensor, scene_evidence=scene,
                                            expected=expected)
        del self._sensor[key]
        del self._scene[key]
        return result


def _same(source: str, evidence: dict[str, Any], expected: dict[str, Any], key: str) -> None:
    value = evidence.get(key)
    if value != expected[key]:
        raise ScenarioReadyEvidenceError(f"{source}_{key.upper()}_MISMATCH")


def combine_readiness_evidence(*, sensor_evidence: dict[str, Any],
                               scene_evidence: dict[str, Any],
                               expected: dict[str, Any]) -> dict[str, Any]:
    """Return backend-ready evidence only after a fully bound proof.

    ``expected`` is derived by the Scenario Handler from its request and
    selected immutable catalog record.  It must include ``request_id``,
    ``scenario_instance_id``, ``configuration_hash``, ``reset_generation``,
    ``clock_epoch_id``, ``world_name``, ``robot_start_pose_world`` and
    ``goal_world_xy``.  Both evidence sources must name the same request;
    legacy generated counters are insufficient by design.
    """
    if not isinstance(sensor_evidence, dict) or not isinstance(scene_evidence, dict):
        raise ScenarioReadyEvidenceError("EVIDENCE_NOT_OBJECT")
    required_expected = {
        "request_id", "scenario_instance_id", "configuration_hash", "catalog_hash",
        "reset_generation", "clock_epoch_id", "world_name",
        "robot_start_pose_world", "goal_world_xy",
    }
    missing = required_expected - expected.keys()
    if missing:
        raise ScenarioReadyEvidenceError("EXPECTED_BINDING_MISSING:" + ",".join(sorted(missing)))
    for source, evidence in (("SENSOR", sensor_evidence), ("SCENE", scene_evidence)):
        for key in ("request_id", "scenario_instance_id", "configuration_hash",
                    "reset_generation", "clock_epoch_id", "world_name"):
            _same(source, evidence, expected, key)
    for key in ("robot_pose_verified", "goal_observation_verified"):
        if sensor_evidence.get(key) is not True:
            raise ScenarioReadyEvidenceError(f"SENSOR_{key.upper()}_NOT_VERIFIED")
    for key in ("scene_verified", "robot_pose_verified", "obstacle_poses_verified"):
        if scene_evidence.get(key) is not True:
            raise ScenarioReadyEvidenceError(f"SCENE_{key.upper()}_NOT_VERIFIED")
    receipt = sensor_evidence.get("ready_receipt_monotonic_ns")
    if not isinstance(receipt, int) or receipt <= 0:
        raise ScenarioReadyEvidenceError("SENSOR_READY_RECEIPT_INVALID")
    scene_ref = scene_evidence.get("evidence_ref")
    sensor_ref = sensor_evidence.get("evidence_ref")
    if not isinstance(scene_ref, str) or not scene_ref or not isinstance(sensor_ref, str) or not sensor_ref:
        raise ScenarioReadyEvidenceError("EVIDENCE_REFERENCE_MISSING")
    return {
        "request_id": expected["request_id"],
        "scenario_instance_id": expected["scenario_instance_id"],
        "configuration_hash": expected["configuration_hash"],
        "catalog_hash": expected["catalog_hash"],
        "reset_generation": expected["reset_generation"],
        "clock_epoch_id": expected["clock_epoch_id"],
        "world_name": expected["world_name"],
        "robot_start_pose_world": list(expected["robot_start_pose_world"]),
        "goal_world_xy": list(expected["goal_world_xy"]),
        "scene_verified": True,
        "robot_pose_verified": True,
        "obstacle_poses_verified": True,
        "goal_observation_verified": True,
        "ready_receipt_monotonic_ns": receipt,
        "evidence_ref": f"scene={scene_ref};sensor={sensor_ref}",
        "sensor_source_stamp_ns": sensor_evidence.get("observation_source_stamp_ns"),
        "scene_verified_entities": scene_evidence.get("verified_entities", []),
    }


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


class S8RuntimeScenarioError(ValueError):
    pass


CONTACT_SYSTEM_NAME = "gz::sim::systems::Contact"


SENSORS_SYSTEM_NAME = "gz::sim::systems::Sensors"


@dataclass(frozen=True)
class S8RuntimeScenario:
    spec: ScenarioSpec
    scenario_instance_id: str
    source_scenario_id: str
    configuration_hash: str
    catalog_sha256: str
    world_path: str
    world_sha256: str
    materialization_manifest_path: str
    dynamic_motion: dict[str, Any] | None = None


class FixedScenarioSampler:
    """ScenarioSampler-compatible source that never invents a new identity."""

    def __init__(self, scenario: ScenarioSpec) -> None:
        self._scenario = scenario

    @property
    def categories(self) -> tuple[str, ...]:
        return (self._scenario.category,)

    @property
    def maximum_curriculum_level(self) -> int:
        return 0

    def sample_training(self, *, max_curriculum_level: int | None = None) -> ScenarioSpec:
        del max_curriculum_level
        return self._scenario


class ApprovedPoolSampler:
    """Deterministic shuffled passes over certified training assets only.

    The optional obstacle-count schedule is an explicit user-selected
    sampling rule, not an inference that obstacle count measures difficulty.
    Legacy unranked selection remains available when the rule is disabled.
    """

    def __init__(self, manifest_path: Path, index_path: Path, seed: int, *,
                 obstacle_schedule_enabled: bool = False):
        self.manager = ScenarioManager(manifest_path, index_path)
        self._materialization_index_sha256 = _sha256(self.manager.materialization_index_path)
        rows = [json.loads(line) for line in manifest_path.read_text().splitlines() if line.strip()]
        self.ids = tuple(sorted(row["scenario_instance_id"] for row in rows
                                if row["partition"] == "TRAIN_POOL"))
        self._blockage_ids = tuple(sorted(row["scenario_instance_id"] for row in rows
                                         if row["partition"] == "TRAIN_POOL"
                                         and row.get("primary_family") == "FRONTAL_BLOCKAGE"))
        self._other_ids = tuple(item for item in self.ids if item not in set(self._blockage_ids))
        self.obstacle_schedule_enabled = bool(obstacle_schedule_enabled)
        self._obstacle_counts = {row["scenario_instance_id"]: len(row.get("obstacles", []))
                                 for row in rows if row["partition"] == "TRAIN_POOL"}
        if self.obstacle_schedule_enabled and not {1, 2, 3, 4}.issubset(self._obstacle_counts.values()):
            split_path = self.manager.manifest_path.parent.parent / 'four_obstacle_validation_test/split.json'
            try:
                split = json.loads(split_path.read_text())
                valid_split = (split.get('active') is True
                               and split.get('split_manifest_sha256') == self.manager.catalog_hash
                               and split.get('split_index_sha256') == self._materialization_index_sha256
                               and {1, 2, 3}.issubset(self._obstacle_counts.values())
                               and 4 not in self._obstacle_counts.values())
            except (OSError, ValueError, TypeError):
                valid_split = False
            if not valid_split:
                raise S8RuntimeScenarioError("OBSTACLE_SCHEDULE_REQUIRES_1_2_3_AND_4_OBSTACLE_LAYOUTS")
        self._schedule_stage: int | None = None
        if not self.ids:
            raise S8RuntimeScenarioError("EMPTY_TRAIN_POOL")
        self.seed = seed
        self._rng = random.Random(seed)
        self._remaining: list[str] = []
        self.current: S8RuntimeScenario | None = None
        self.draw_index = 0

    @staticmethod
    def obstacle_schedule_stage(environment_steps: int) -> int:
        if type(environment_steps) is not int or environment_steps < 0:
            raise S8RuntimeScenarioError("INVALID_OBSTACLE_SCHEDULE_ENVIRONMENT_STEPS")
        return 0 if environment_steps < 3000 else 1 if environment_steps < 23000 else 2

    def scheduled_ids(self, environment_steps: int) -> tuple[str, ...]:
        stage = self.obstacle_schedule_stage(environment_steps)
        allowed_counts = ((1,), (1, 2), (1, 2, 3, 4))[stage]
        return tuple(item for item in self.ids if self._obstacle_counts[item] in allowed_counts)

    @staticmethod
    def schedule_boundary_after_next_transition(environment_steps: int) -> bool:
        ApprovedPoolSampler.obstacle_schedule_stage(environment_steps)
        return environment_steps + 1 in (3000, 23000)

    def _new_pass(self, rng: random.Random, last: str | None,
                  allowed_ids: tuple[str, ...] | None = None) -> list[str]:
        """Keep all training scenes, modestly boost certified frontal cases.

        With 66 other and 16 frontal scenes, a pass has 22 frontal slots out
        of 88 (25%); repeated slots rotate through shuffled frontal IDs.
        Existing single-family catalogs keep the original one-each shuffle.
        """
        remaining = list(self.ids if allowed_ids is None else allowed_ids)
        eligible = set(remaining)
        blockage_ids = tuple(item for item in self._blockage_ids if item in eligible)
        other_ids = tuple(item for item in self._other_ids if item in eligible)
        # The user's reviewed-pool schedule requests equal coverage and no
        # additional goal-behind-obstacle boost. Preserve the legacy boost
        # only for callers that have not enabled this schedule.
        if blockage_ids and other_ids and not getattr(self, "obstacle_schedule_enabled", False):
            target = max(len(blockage_ids), round(len(other_ids) / 3))
            extra = target - len(blockage_ids)
            while extra:
                batch = list(blockage_ids)
                rng.shuffle(batch)
                take = min(extra, len(batch))
                remaining.extend(batch[:take])
                extra -= take
        rng.shuffle(remaining)
        if last is not None and len(set(remaining)) > 1 and remaining[-1] == last:
            replacement = next(i for i, item in enumerate(remaining[:-1]) if item != last)
            remaining[replacement], remaining[-1] = remaining[-1], remaining[replacement]
        return remaining

    def checkpoint_state(self) -> dict[str, Any]:
        """Record enough information to reconstruct this exact shuffled pass."""
        if self.obstacle_schedule_enabled:
            return {"schema_version": "approved-pool-obstacle-schedule-v1",
                    "catalog_hash": self.manager.catalog_hash,
                    "materialization_index_sha256": self._materialization_index_sha256,
                    "seed": self.seed, "draw_index": self.draw_index,
                    "schedule_boundaries": [3000, 23000], "schedule_stage": self._schedule_stage,
                    "rng_state": self._rng.getstate(), "remaining": list(self._remaining),
                    "current_scenario_instance_id": None if self.current is None else self.current.scenario_instance_id}
        return {
            "schema_version": ("approved-pool-frontal-boost-v2" if self._blockage_ids and self._other_ids
                               else "approved-pool-shuffle-v1"),
            "catalog_hash": self.manager.catalog_hash,
            "materialization_index_sha256": self._materialization_index_sha256,
            "seed": self.seed,
            "draw_index": self.draw_index,
            "current_scenario_instance_id": (
                None if self.current is None else self.current.scenario_instance_id
            ),
        }

    def restore_checkpoint_state(self, state: dict[str, Any]) -> None:
        """Rebuild the saved shuffle, rejecting mismatched assets or identity."""
        if self.obstacle_schedule_enabled:
            if not isinstance(state, dict) or state.get("schema_version") != "approved-pool-obstacle-schedule-v1":
                raise S8RuntimeScenarioError("INVALID_POOL_SCHEDULE_CHECKPOINT_SCHEMA")
            if (state.get("catalog_hash") != self.manager.catalog_hash
                    or state.get("materialization_index_sha256") != self._materialization_index_sha256
                    or state.get("seed") != self.seed or state.get("schedule_boundaries") != [3000, 23000]):
                raise S8RuntimeScenarioError("POOL_SCHEDULE_CHECKPOINT_ASSETS_OR_POLICY_MISMATCH")
            stage, count, remaining = state.get("schedule_stage"), state.get("draw_index"), state.get("remaining")
            if stage not in (None, 0, 1, 2) or type(count) is not int or count < 0 or not isinstance(remaining, list):
                raise S8RuntimeScenarioError("INVALID_POOL_SCHEDULE_CHECKPOINT_STATE")
            allowed = set() if stage is None else set(self.scheduled_ids((0, 3000, 23000)[stage]))
            if any(item not in allowed for item in remaining):
                raise S8RuntimeScenarioError("POOL_SCHEDULE_CHECKPOINT_INELIGIBLE_REMAINING")
            selected = state.get("current_scenario_instance_id")
            if (selected is None) != (count == 0) or (selected is not None and selected not in allowed):
                raise S8RuntimeScenarioError("POOL_SCHEDULE_CHECKPOINT_IDENTITY_MISMATCH")
            def as_tuple(value: Any) -> Any:
                return tuple(as_tuple(item) for item in value) if isinstance(value, list) else value
            rng = random.Random()
            try:
                rng.setstate(as_tuple(state["rng_state"]))
            except (KeyError, TypeError, ValueError) as exc:
                raise S8RuntimeScenarioError("INVALID_POOL_SCHEDULE_RANDOM_STATE") from exc
            runtime = None if selected is None else load_s8_runtime_scenario(
                manifest_path=self.manager.manifest_path,
                materialization_index_path=self.manager.materialization_index_path,
                scenario_instance_id=selected, require_contact_system=True)
            self._rng, self._remaining, self.current, self.draw_index = rng, list(remaining), runtime, count
            self._schedule_stage = stage
            return
        expected_schema = ("approved-pool-frontal-boost-v2" if self._blockage_ids and self._other_ids
                           else "approved-pool-shuffle-v1")
        if not isinstance(state, dict) or state.get("schema_version") != expected_schema:
            raise S8RuntimeScenarioError("INVALID_POOL_SAMPLER_CHECKPOINT_SCHEMA")
        if (state.get("catalog_hash") != self.manager.catalog_hash
                or state.get("materialization_index_sha256") != self._materialization_index_sha256
                or type(state.get("seed")) is not int or state["seed"] != self.seed):
            raise S8RuntimeScenarioError("POOL_SAMPLER_CHECKPOINT_ASSETS_OR_SEED_MISMATCH")
        count = state.get("draw_index")
        if type(count) is not int or count < 0:
            raise S8RuntimeScenarioError("INVALID_POOL_SAMPLER_DRAW_INDEX")
        rng = random.Random(self.seed)
        remaining: list[str] = []
        last: str | None = None
        for _ in range(count):
            if not remaining:
                remaining = self._new_pass(rng, last)
            last = remaining.pop()
        if state.get("current_scenario_instance_id") != last:
            raise S8RuntimeScenarioError("POOL_SAMPLER_CHECKPOINT_IDENTITY_MISMATCH")
        current = None if last is None else load_s8_runtime_scenario(
            manifest_path=self.manager.manifest_path,
            materialization_index_path=self.manager.materialization_index_path,
            scenario_instance_id=last,
            require_contact_system=True,
        )
        self._rng, self._remaining, self.current, self.draw_index = rng, remaining, current, count

    def restore_recorded_selection(self, selection: dict[str, Any]) -> None:
        """Recover an older checkpoint from its last activated scene receipt."""
        if self.obstacle_schedule_enabled:
            raise S8RuntimeScenarioError("OBSTACLE_SCHEDULE_REQUIRES_FULL_CHECKPOINT_STATE")
        if not isinstance(selection, dict) or selection.get("partition") != "TRAIN_POOL":
            raise S8RuntimeScenarioError("INVALID_LEGACY_POOL_SELECTION")
        state = self.checkpoint_state()
        state.update({
            "catalog_hash": selection.get("catalog_hash"),
            "seed": selection.get("selection_seed"),
            "draw_index": selection.get("draw_index"),
            "current_scenario_instance_id": selection.get("scenario_instance_id"),
        })
        # Validate the recorded world before committing the reconstructed state.
        selected_id = state["current_scenario_instance_id"]
        if not isinstance(selected_id, str) or selected_id not in self.ids:
            raise S8RuntimeScenarioError("INVALID_LEGACY_POOL_SELECTION_ID")
        runtime = load_s8_runtime_scenario(
            manifest_path=self.manager.manifest_path,
            materialization_index_path=self.manager.materialization_index_path,
            scenario_instance_id=selected_id,
            require_contact_system=True,
        )
        if (selection.get("configuration_hash") != runtime.configuration_hash
                or selection.get("world_sha256") != runtime.world_sha256):
            raise S8RuntimeScenarioError("LEGACY_POOL_SELECTION_ASSET_MISMATCH")
        self.restore_checkpoint_state(state)

    @property
    def categories(self) -> tuple[str, ...]:
        return tuple(sorted({self.manager.record(i)["primary_family"] for i in self.ids}))

    @property
    def maximum_curriculum_level(self) -> int:
        return 0

    def sample_training(self, *, max_curriculum_level: int | None = None,
                        environment_steps: int | None = None) -> ScenarioSpec:
        if max_curriculum_level is not None:
            raise S8RuntimeScenarioError("APPROVED_POOL_HAS_NO_VALIDATED_DIFFICULTY_MAPPING")
        eligible = None
        if self.obstacle_schedule_enabled:
            stage = self.obstacle_schedule_stage(environment_steps)
            if self._schedule_stage is not None and stage < self._schedule_stage:
                raise S8RuntimeScenarioError("OBSTACLE_SCHEDULE_CANNOT_MOVE_BACKWARDS")
            if self._schedule_stage != stage:
                self._remaining = []
                self._schedule_stage = stage
            eligible = self.scheduled_ids(environment_steps)
        if not self._remaining:
            self._remaining = self._new_pass(
                self._rng, None if self.current is None else self.current.scenario_instance_id, eligible)
        selected = self._remaining[-1]
        runtime = load_s8_runtime_scenario(
            manifest_path=self.manager.manifest_path,
            materialization_index_path=self.manager.materialization_index_path,
            scenario_instance_id=selected, require_contact_system=True)
        self._remaining.pop()
        self.current = runtime
        self.draw_index += 1
        return runtime.spec


def pool_environment_signature(runtime: S8RuntimeScenario) -> bytes:
    """Invariant world content for safe in-place obstacle replacement.

    Pool switching keeps the launch world's systems loaded and imports only
    obstacle models from the selected materialization. Thus plugin ordering
    in a source materialization is not part of the replacement environment;
    plugin definitions and their positions relative to non-plugin world
    elements remain part of the signature. Contact-before-Sensors is checked
    separately for every candidate world before it can enter this path.
    """
    world = ET.parse(runtime.world_path).getroot().find("world")
    names = {o.name for o in runtime.spec.obstacles}
    for item in list(world):
        if item.tag == "model" and item.get("name") in names:
            world.remove(item)
        elif ((item.tag == "model" and item.get("name") == "goal_marker")
              or (item.tag == "include" and item.findtext("name") == "qbot2e")):
            item.find("pose").text = "0 0 0 0 0 0"

    children = list(world)
    plugins = iter(sorted((item for item in children if item.tag == "plugin"),
                          key=lambda item: item.get("name", "")))
    world[:] = [next(plugins) if item.tag == "plugin" else item for item in children]
    return ET.tostring(world)


def require_contact_system_before_sensors(world_path: Path) -> None:
    """Reject worlds whose contact sensors cannot be initialized reliably."""
    try:
        root = ET.parse(world_path).getroot()
    except (ET.ParseError, OSError) as exc:
        raise S8RuntimeScenarioError("WORLD_SDF_UNREADABLE") from exc
    plugin_names = [plugin.get("name", "") for plugin in root.iter("plugin")]
    if CONTACT_SYSTEM_NAME not in plugin_names:
        raise S8RuntimeScenarioError("CONTACT_SYSTEM_MISSING")
    if SENSORS_SYSTEM_NAME not in plugin_names:
        raise S8RuntimeScenarioError("SENSORS_SYSTEM_MISSING")
    if plugin_names.index(CONTACT_SYSTEM_NAME) > plugin_names.index(SENSORS_SYSTEM_NAME):
        raise S8RuntimeScenarioError("CONTACT_SYSTEM_MUST_PRECEDE_SENSORS")


def _nonempty_string(row: dict[str, Any], field: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value:
        raise S8RuntimeScenarioError(f"S8 row lacks {field}")
    return value


def _footprint(obstacle: dict[str, Any]) -> tuple[BoxFootprint, ...]:
    components = obstacle.get("components")
    if components:
        boxes: list[BoxFootprint] = []
        for component in components:
            if component.get("type") != "box":
                raise S8RuntimeScenarioError("only approved box components are supported")
            pose = component.get("local_pose")
            size = component.get("size_xyz")
            if not isinstance(pose, list) or len(pose) != 6 or not isinstance(size, list) or len(size) != 3:
                raise S8RuntimeScenarioError("invalid S8 compound component")
            # The approved schema has two representations in the frozen
            # catalog: L components carry yaw in local_pose[5], while V
            # components carry it in local_yaw_deg.  The materializer gives
            # local_yaw_deg precedence, so the runtime adapter must do the
            # same or its collision footprint differs from the Gazebo model.
            yaw_degrees = component.get("local_yaw_deg", pose[5])
            boxes.append(BoxFootprint(float(pose[0]), float(pose[1]), math.radians(float(yaw_degrees)),
                                      float(size[0]), float(size[1])))
        return tuple(boxes)
    dimensions = obstacle.get("dimensions_m")
    if not isinstance(dimensions, list) or len(dimensions) != 3:
        raise S8RuntimeScenarioError("S8 obstacle lacks dimensions/components")
    return (BoxFootprint(0.0, 0.0, 0.0, float(dimensions[0]), float(dimensions[1])),)


def load_s8_runtime_scenario(*, manifest_path: Path, materialization_index_path: Path,
                             scenario_instance_id: str, expected_world_path: Path | None = None,
                             require_train_pool: bool = True,
                             require_contact_system: bool = False) -> S8RuntimeScenario:
    manifest_path = manifest_path.expanduser().resolve()
    materialization_index_path = materialization_index_path.expanduser().resolve()
    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    matches = [row for row in rows if row.get("scenario_instance_id") == scenario_instance_id]
    if len(matches) != 1:
        raise S8RuntimeScenarioError(f"expected exactly one S8 scenario: {scenario_instance_id}")
    row = matches[0]
    if row.get("approval_state") != "APPROVED" or row.get("reviewer_status") != "APPROVED":
        raise S8RuntimeScenarioError("S8 scenario is not approved")
    if row.get("live_feasibility_status") != "GAZEBO_CERTIFIED":
        raise S8RuntimeScenarioError("S8 scenario is not Gazebo certified")
    if require_train_pool and row.get("partition") != "TRAIN_POOL":
        raise S8RuntimeScenarioError("fixed training mode requires TRAIN_POOL partition")

    index = json.loads(materialization_index_path.read_text(encoding="utf-8"))
    entries = [entry for entry in index.get("entries", []) if entry.get("scenario_instance_id") == scenario_instance_id]
    if len(entries) != 1:
        raise S8RuntimeScenarioError("S8 scenario has no unique materialization")
    entry = entries[0]
    configuration_hash = _nonempty_string(row, "configuration_hash")
    if entry.get("configuration_hash") != configuration_hash or entry.get("status") != "GAZEBO_CERTIFIED":
        raise S8RuntimeScenarioError("S8 materialization identity/status mismatch")
    world_path = (Path(entry["manifest_path"]).expanduser().resolve().parent / "world.sdf").resolve()
    if expected_world_path is not None and world_path != expected_world_path.expanduser().resolve():
        raise S8RuntimeScenarioError("launch world differs from selected S8 world")
    if not world_path.is_file() or _sha256(world_path) != entry.get("generated_world_sha256"):
        raise S8RuntimeScenarioError("selected S8 world hash mismatch")
    if require_contact_system:
        require_contact_system_before_sensors(world_path)
    dynamic_motion = None
    if row.get("dynamic_motion") is not None:
        # Preserve the existing expert motion contract and its certified-world
        # provenance when the same scene is selected for training.
        from core.gazebo_interface import validate_dynamic_scene
        dynamic_motion = validate_dynamic_scene(row, entry, world_path)

    obstacles: list[ObstaclePose] = []
    for obstacle in row.get("obstacles", []):
        pose = obstacle.get("pose", {})
        obstacles.append(ObstaclePose(
            name=_nonempty_string(obstacle, "object_id"),
            x=float(pose["x_m"]), y=float(pose["y_m"]), yaw=float(pose["yaw_rad"]),
            footprint=_footprint(obstacle),
        ))
    if not obstacles:
        raise S8RuntimeScenarioError("S8 scenario has no obstacles")
    start = row.get("start", {})
    goal = row.get("goal", {})
    source_id = _nonempty_string(row, "source_scenario_id")
    spec = ScenarioSpec(
        scenario_id=source_id,
        category=_nonempty_string(row, "primary_family"),
        split="train" if row.get("partition") == "TRAIN_POOL" else "eval",
        goal_x=float(goal["x"]), goal_y=float(goal["y"]),
        obstacles=tuple(obstacles), initial_yaw=float(start["yaw"]),
        variant="+".join(row.get("geometry_variants", [])) or "S8",
        curriculum_level=0, start_x=float(start["x"]), start_y=float(start["y"]),
    )
    return S8RuntimeScenario(
        spec=spec, scenario_instance_id=scenario_instance_id, source_scenario_id=source_id,
        configuration_hash=configuration_hash, catalog_sha256=_sha256(manifest_path),
        world_path=str(world_path), world_sha256=_sha256(world_path),
        materialization_manifest_path=str(Path(entry["manifest_path"]).expanduser().resolve()),
        dynamic_motion=dynamic_motion,
    )


class CurriculumError(ValueError):
    pass


class CurriculumManager:
    def __init__(self, scenario_manager: ScenarioManager, stages: list[dict[str, Any]]) -> None:
        if not stages:
            raise CurriculumError("curriculum must declare at least one stage")
        self.scenario_manager = scenario_manager
        self._stages: dict[str, dict[str, Any]] = {}
        for stage in stages:
            stage_id = stage.get("stage_id")
            if not isinstance(stage_id, str) or not stage_id or stage_id in self._stages:
                raise CurriculumError("stage_id must be unique nonempty string")
            ids = stage.get("allowed_scenario_ids")
            if not isinstance(ids, list) or not ids or not all(isinstance(item, str) for item in ids):
                raise CurriculumError(f"{stage_id}: allowed_scenario_ids must be a nonempty explicit list")
            for scenario_id in ids:
                if self.scenario_manager.record(scenario_id)["partition"] != "TRAIN_POOL":
                    raise CurriculumError(f"{stage_id}: heldout/nontrain scenario is forbidden: {scenario_id}")
            if not isinstance(stage.get("fixed_random_seed"), int):
                raise CurriculumError(f"{stage_id}: fixed_random_seed is required")
            if not isinstance(stage.get("source_sampler_config_id"), str) or not stage["source_sampler_config_id"]:
                raise CurriculumError(f"{stage_id}: source_sampler_config_id is required")
            self._stages[stage_id] = dict(stage)

    def select_world(self, stage_id: str, episode_index: int) -> dict[str, Any]:
        stage = self._stage(stage_id)
        if not isinstance(episode_index, int) or episode_index < 0:
            raise CurriculumError("episode_index must be nonnegative integer")
        ids = sorted(stage["allowed_scenario_ids"])
        selected = random.Random(stage["fixed_random_seed"] + episode_index).choice(ids)
        row = self.scenario_manager.record(selected)
        return {"stage_id": stage_id, "episode_index": episode_index, "scenario_instance_id": selected, "partition": row["partition"], "catalog_hash": self.scenario_manager.catalog_hash}

    def advancement(self, stage_id: str, evaluation: dict[str, Any] | None) -> dict[str, str]:
        stage = self._stage(stage_id)
        rule = stage.get("progression_rule")
        if not isinstance(rule, dict) or rule.get("threshold_values") in {None, "UNSET"}:
            return {"status": "BLOCKED_STAGE_GATE", "reason": "threshold_values are not owner-approved"}
        if evaluation is None or evaluation.get("protocol_id") != rule.get("metric_protocol_id"):
            return {"status": "BLOCKED_STAGE_GATE", "reason": "required evaluation protocol evidence unavailable"}
        # Metrics are deliberately not interpreted here until their definitions
        # are supplied in the immutable stage configuration.
        return {"status": "BLOCKED_STAGE_GATE", "reason": "metric comparator requires declared metric definitions"}

    def _stage(self, stage_id: str) -> dict[str, Any]:
        try:
            return self._stages[stage_id]
        except KeyError as exc:
            raise CurriculumError(f"unknown stage: {stage_id}") from exc


class Sim09HandlerBindingError(ValueError):
    pass


@dataclass(frozen=True)
class Sim09HandlerBinding:
    request: ScenarioRequest
    runtime: S8RuntimeScenario
    partition: str
    handoff_index_sha256: str


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_binding(*, manifest_path: Path, handoff_index_path: Path,
                 materialization_index_path: Path, scenario_instance_id: str,
                 purpose: str, expected_world_path: Path | None = None,
                 request_id: str = "SIM09_HANDLER_BINDING",
                 require_contact_system: bool = False) -> Sim09HandlerBinding:
    manifest = manifest_path.expanduser().resolve()
    handoff_index = handoff_index_path.expanduser().resolve()
    materializations = materialization_index_path.expanduser().resolve()
    index = json.loads(handoff_index.read_text(encoding="utf-8"))
    if index.get("scenario_manifest_sha256") != _sha(manifest):
        raise Sim09HandlerBindingError("HANDOFF_MANIFEST_HASH_MISMATCH")

    catalog = CatalogAdapter(manifest)
    row = catalog.by_id.get(scenario_instance_id)
    if row is None:
        raise Sim09HandlerBindingError("SCENARIO_NOT_IN_APPROVED_HANDOFF")
    partition = str(row["partition"])
    training = purpose in {"EXPERT", "FREE_EXPLORE", "ONLINE_TRAINING", "BOOTSTRAP", "PILOT"}
    if training and partition != "TRAIN_POOL":
        raise Sim09HandlerBindingError("TRAINING_PURPOSE_REQUIRES_TRAIN_POOL")
    if not training and purpose not in {"EVAL", "INFERENCE", "FREE_ROAMING"}:
        raise Sim09HandlerBindingError("UNSUPPORTED_PURPOSE")

    runtime = load_s8_runtime_scenario(
        manifest_path=manifest,
        materialization_index_path=materializations,
        scenario_instance_id=scenario_instance_id,
        expected_world_path=expected_world_path,
        require_train_pool=training,
        require_contact_system=require_contact_system,
    )
    if runtime.catalog_sha256 != catalog.catalog_hash:
        raise Sim09HandlerBindingError("RUNTIME_CATALOG_IDENTITY_MISMATCH")
    if runtime.source_scenario_id != row.get("source_scenario_id"):
        raise Sim09HandlerBindingError("LEGACY_SOURCE_ID_MISMATCH")
    request = ScenarioRequest(
        request_id=request_id,
        catalog_hash=catalog.catalog_hash,
        purpose=purpose,
        partition_allowlist=(partition,),
        requested_scenario_instance_id=scenario_instance_id,
    )
    request.validate()
    return Sim09HandlerBinding(
        request=request, runtime=runtime, partition=partition,
        handoff_index_sha256=_sha(handoff_index),
    )


class ValidationProtocolError(ValueError):
    pass


@dataclass(frozen=True)
class ValidationCase:
    panel: str
    scenario_instance_id: str
    source_scenario_id: str
    partition: str
    catalog_sha256: str
    allow_model_selection: bool


def _resolve(protocol_path: Path, value: str) -> Path:
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        candidate = protocol_path.parent / candidate
    return candidate.resolve()


def load_validation_protocol(path: Path) -> dict[str, Any]:
    protocol_path = path.expanduser().resolve()
    if not protocol_path.is_file():
        raise ValidationProtocolError(f"VALIDATION_PROTOCOL_NOT_FOUND:{protocol_path}")
    try:
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValidationProtocolError("VALIDATION_PROTOCOL_INVALID_JSON") from exc
    if protocol.get("schema_version") != "SIM09_VALIDATION_PROTOCOL_V1":
        raise ValidationProtocolError("VALIDATION_PROTOCOL_SCHEMA_MISMATCH")

    catalog = _resolve(protocol_path, str(protocol.get("catalog_path", "")))
    if not catalog.is_file():
        raise ValidationProtocolError(f"VALIDATION_CATALOG_NOT_FOUND:{catalog}")
    catalog_hash = _sha256(catalog)
    if catalog_hash != protocol.get("catalog_sha256"):
        raise ValidationProtocolError("VALIDATION_CATALOG_HASH_MISMATCH")

    for label in ("materialization_index", "handoff_index"):
        artifact = _resolve(protocol_path, str(protocol.get(f"{label}_path", "")))
        if not artifact.is_file():
            raise ValidationProtocolError(f"VALIDATION_{label.upper()}_NOT_FOUND:{artifact}")
        if _sha256(artifact) != protocol.get(f"{label}_sha256"):
            raise ValidationProtocolError(f"VALIDATION_{label.upper()}_HASH_MISMATCH")
        protocol[f"_{label}_path"] = str(artifact)

    rows = [json.loads(line) for line in catalog.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    by_id = {str(row["scenario_instance_id"]): row for row in rows}
    if len(by_id) != len(rows):
        raise ValidationProtocolError("VALIDATION_CATALOG_DUPLICATE_ID")

    panels = protocol.get("panels")
    if not isinstance(panels, dict):
        raise ValidationProtocolError("VALIDATION_PANELS_MISSING")
    required = {"quick", "full_validation", "final_test"}
    if set(panels) != required:
        raise ValidationProtocolError("VALIDATION_PANEL_SET_MISMATCH")

    ids_by_panel: dict[str, list[str]] = {}
    for name in sorted(required):
        panel = panels[name]
        ids = panel.get("scenario_instance_ids")
        if not isinstance(ids, list) or not ids or len(ids) != len(set(ids)):
            raise ValidationProtocolError(f"VALIDATION_PANEL_IDS_INVALID:{name}")
        partition = panel.get("partition")
        for scenario_id in ids:
            row = by_id.get(str(scenario_id))
            if row is None:
                raise ValidationProtocolError(f"VALIDATION_SCENARIO_UNKNOWN:{scenario_id}")
            if row.get("partition") != partition:
                raise ValidationProtocolError(
                    f"VALIDATION_SCENARIO_PARTITION_MISMATCH:{name}:{scenario_id}"
                )
        ids_by_panel[name] = [str(value) for value in ids]

    within = sorted(str(row["scenario_instance_id"]) for row in rows
                    if row.get("partition") == "WITHIN_FAMILY_HOLDOUT")
    structural = sorted(str(row["scenario_instance_id"]) for row in rows
                        if row.get("partition") == "STRUCTURAL_HOLDOUT")
    if sorted(ids_by_panel["full_validation"]) != within:
        raise ValidationProtocolError("FULL_VALIDATION_MUST_EQUAL_WITHIN_FAMILY_HOLDOUT")
    if sorted(ids_by_panel["final_test"]) != structural:
        raise ValidationProtocolError("FINAL_TEST_MUST_EQUAL_STRUCTURAL_HOLDOUT")
    if not set(ids_by_panel["quick"]) < set(within):
        raise ValidationProtocolError("QUICK_PANEL_MUST_BE_PROPER_WITHIN_FAMILY_SUBSET")
    if set(ids_by_panel["full_validation"]) & set(ids_by_panel["final_test"]):
        raise ValidationProtocolError("VALIDATION_AND_FINAL_PANELS_OVERLAP")

    schedule = protocol.get("schedule", {})
    if schedule.get("counter") != "ENVIRONMENT_TRANSITIONS":
        raise ValidationProtocolError("VALIDATION_SCHEDULE_COUNTER_MISMATCH")
    if schedule.get("milestone_percentages") != [20, 40, 60, 80, 100]:
        raise ValidationProtocolError("VALIDATION_SCHEDULE_MILESTONES_MISMATCH")
    if protocol.get("selection_priority") != [
        "FEWER_COLLISIONS", "MORE_SUCCESSES", "SHORTER_ELAPSED_TIME"
    ]:
        raise ValidationProtocolError("VALIDATION_SELECTION_PRIORITY_MISMATCH")
    if protocol.get("operational_failure_outcome") != "ABORTED":
        raise ValidationProtocolError("VALIDATION_ABORT_OUTCOME_MISMATCH")

    protocol["_protocol_path"] = str(protocol_path)
    protocol["_catalog_path"] = str(catalog)
    protocol["_catalog_rows"] = by_id
    return protocol


def select_validation_case(
    protocol: dict[str, Any], *, panel: str, scenario_instance_id: str,
    allow_final_test: bool = False,
) -> ValidationCase:
    panels = protocol["panels"]
    if panel not in panels:
        raise ValidationProtocolError(f"VALIDATION_PANEL_UNKNOWN:{panel}")
    if panel == "final_test" and not allow_final_test:
        raise ValidationProtocolError("FINAL_TEST_REQUIRES_EXPLICIT_ACCESS")
    panel_spec = panels[panel]
    if scenario_instance_id not in panel_spec["scenario_instance_ids"]:
        raise ValidationProtocolError(
            f"SCENARIO_NOT_IN_VALIDATION_PANEL:{panel}:{scenario_instance_id}"
        )
    row = protocol["_catalog_rows"][scenario_instance_id]
    return ValidationCase(
        panel=panel,
        scenario_instance_id=scenario_instance_id,
        source_scenario_id=str(row.get("source_scenario_id", "")),
        partition=str(row["partition"]),
        catalog_sha256=str(protocol["catalog_sha256"]),
        allow_model_selection=bool(panel_spec["allow_model_selection"]),
    )


if __name__ == "sim09_handler_binding":
    from core.scenario_manager import Sim09HandlerBinding, Sim09HandlerBindingError, load_binding
elif __name__ == "scenario_handler_runtime":
    from core.scenario_manager import PRIMARY_FAMILIES


class ScenarioSampler:
    """Sample geometry-rich training starts and fixed held-out eval cases."""

    ROBOT_RADIUS_M = 0.175
    OBSTACLE_SIZE_X_M = 1.00
    OBSTACLE_SIZE_Y_M = 0.40
    WORLD_HALF_EXTENT_M = 2.50
    MIN_START_GOAL_DISTANCE_M = 0.80
    MIN_GOAL_OBSTACLE_CLEARANCE_M = 0.20
    MAX_SAMPLE_ATTEMPTS = 10_000

    # Intervals are non-overlapping: 0.60 belongs to moderate, while exactly
    # 1.00 belongs to moderate and open begins strictly above 1.00 m.
    STARTING_CLEARANCE_CLASSES = {
        "near": (0.30, 0.60),
        "moderate": (0.60, 1.00),
        "open": (1.00, math.inf),
    }

    def __init__(self, yaml_path: str | Path, seed: int) -> None:
        self._path = Path(yaml_path).expanduser().resolve()
        data = yaml.safe_load(self._path.read_text(encoding="utf-8"))
        self._groups = list(data.get("training_groups", []))
        self._eval_cases = list(data.get("evaluation_cases", []))
        if not self._groups and not self._eval_cases:
            raise ValueError("scenario YAML contains no training_groups or evaluation_cases")
        self._rng = random.Random(int(seed))
        self._sample_index = 0

        weights = [
            float(group.get("category_weight", group.get("weight", 1.0)))
            for group in self._groups
        ]
        variant_weights = [
            float(group.get("variant_weight", 1.0)) for group in self._groups
        ]
        if any(weight <= 0.0 for weight in weights + variant_weights):
            raise ValueError("all scenario and variant weights must be positive")

        for group in self._groups:
            category = str(group.get("category", "<missing>"))
            curriculum_level = int(group.get("curriculum_level", 0))
            if curriculum_level < 0:
                raise ValueError(
                    f"training group {category} has negative curriculum_level"
                )
            region = group.get("goal_region")
            if not isinstance(region, dict) or "x" not in region or "y" not in region:
                raise ValueError(f"training group {category} requires goal_region.x/y")
            for axis in ("x", "y"):
                limits = region[axis]
                if len(limits) != 2 or float(limits[0]) >= float(limits[1]):
                    raise ValueError(
                        f"training group {category} has invalid goal_region.{axis}"
                    )
            yaw_region = group.get("initial_yaw_region_rad", [-math.pi, math.pi])
            if len(yaw_region) != 2 or float(yaw_region[0]) >= float(yaw_region[1]):
                raise ValueError(
                    f"training group {category} has invalid initial_yaw_region_rad"
                )

    @property
    def categories(self) -> tuple[str, ...]:
        # Multiple difficulty variants may share one semantic category. Keep
        # the public category list unique and stable for curriculum/logging.
        return tuple(dict.fromkeys(str(group["category"]) for group in self._groups))

    @property
    def maximum_curriculum_level(self) -> int:
        return max(int(group.get("curriculum_level", 0)) for group in self._groups)

    @staticmethod
    def _dynamic_from_mapping(mapping: Optional[dict]) -> Optional[DynamicPath]:
        if not mapping:
            return None
        start = mapping["start"]
        end = mapping["end"]
        path = DynamicPath(
            obstacle=str(mapping["obstacle"]),
            start_x=float(start[0]),
            start_y=float(start[1]),
            end_x=float(end[0]),
            end_y=float(end[1]),
            speed_mps=float(mapping["speed_mps"]),
        )
        if path.length_m <= 0.0 or path.speed_mps <= 0.0:
            raise ValueError("dynamic path must have positive length and speed")
        return path

    @staticmethod
    def _obstacles_from_mapping(mapping: dict) -> tuple[ObstaclePose, ...]:
        result: list[ObstaclePose] = []
        for name in ("obstacle_1", "obstacle_2", "obstacle_3"):
            values = mapping[name]
            result.append(
                ObstaclePose(
                    name=name,
                    x=float(values[0]),
                    y=float(values[1]),
                    yaw=float(values[2]),
                )
            )
        return tuple(result)

    @staticmethod
    def _obstacles_from_records(records: list[dict]) -> tuple[ObstaclePose, ...]:
        result: list[ObstaclePose] = []
        for index, record in enumerate(records, start=1):
            footprint = tuple(
                BoxFootprint(
                    x=float(box.get("x", 0.0)),
                    y=float(box.get("y", 0.0)),
                    yaw=float(box.get("yaw", 0.0)),
                    size_x=float(box["size_x"]),
                    size_y=float(box["size_y"]),
                )
                for box in record.get("footprint", [])
            )
            result.append(
                ObstaclePose(
                    name=str(record.get("name", f"obstacle_{index}")),
                    x=float(record["x"]),
                    y=float(record["y"]),
                    yaw=float(record.get("yaw", 0.0)),
                    footprint=footprint,
                )
            )
        return tuple(result)

    @staticmethod
    def _bounded(value: float, low: float = -2.05, high: float = 2.05) -> float:
        return max(low, min(high, value))

    @classmethod
    def _circle_to_box_clearance(
        cls,
        *,
        circle_x: float,
        circle_y: float,
        circle_radius: float,
        obstacle: ObstaclePose,
    ) -> float:
        """Signed surface clearance from a circle to an oriented obstacle box."""
        dx = circle_x - obstacle.x
        dy = circle_y - obstacle.y
        c = math.cos(obstacle.yaw)
        s = math.sin(obstacle.yaw)
        local_x = c * dx + s * dy
        local_y = -s * dx + c * dy
        outside_x = max(abs(local_x) - 0.5 * cls.OBSTACLE_SIZE_X_M, 0.0)
        outside_y = max(abs(local_y) - 0.5 * cls.OBSTACLE_SIZE_Y_M, 0.0)
        return math.hypot(outside_x, outside_y) - circle_radius

    @classmethod
    def starting_clearance(cls, obstacles: Iterable[ObstaclePose]) -> float:
        """Return initial robot-footprint clearance to the nearest obstacle."""
        return min(
            cls._circle_to_box_clearance(
                circle_x=0.0,
                circle_y=0.0,
                circle_radius=cls.ROBOT_RADIUS_M,
                obstacle=obstacle,
            )
            for obstacle in obstacles
        )

    @classmethod
    def _clearance_is_in_class(cls, clearance: float, name: str) -> bool:
        low, high = cls.STARTING_CLEARANCE_CLASSES[name]
        if name == "near":
            return low <= clearance < high
        if name == "moderate":
            return low <= clearance <= high
        return clearance > low

    def _sample_goal(self, group: dict) -> tuple[float, float]:
        region = group["goal_region"]
        return (
            self._rng.uniform(float(region["x"][0]), float(region["x"][1])),
            self._rng.uniform(float(region["y"][0]), float(region["y"][1])),
        )

    def _sample_initial_yaw(self, group: dict) -> float:
        limits = group.get("initial_yaw_region_rad", [-math.pi, math.pi])
        return self._rng.uniform(float(limits[0]), float(limits[1]))

    def _sample_obstacles(self, group: dict) -> tuple[ObstaclePose, ...]:
        jitter = float(group.get("obstacle_jitter_m", 0.0))
        return tuple(
            ObstaclePose(
                obstacle.name,
                self._bounded(obstacle.x + self._rng.uniform(-jitter, jitter)),
                self._bounded(obstacle.y + self._rng.uniform(-jitter, jitter)),
                obstacle.yaw,
            )
            for obstacle in self._obstacles_from_mapping(group["obstacles"])
        )

    def sample_training(
        self, *, max_curriculum_level: Optional[int] = None
    ) -> ScenarioSpec:
        if max_curriculum_level is None:
            eligible_groups = self._groups
        else:
            eligible_groups = [
                group
                for group in self._groups
                if int(group.get("curriculum_level", 0)) <= max_curriculum_level
            ]
        if not eligible_groups:
            raise ValueError(
                f"no training groups at curriculum level <= {max_curriculum_level}"
            )

        # Choose a category first so adding several variants does not silently
        # make that category dominate the distribution. Variant weights only
        # redistribute probability within the selected category.
        groups_by_category: dict[str, list[dict]] = {}
        category_weights: dict[str, float] = {}
        for group in eligible_groups:
            category = str(group["category"])
            groups_by_category.setdefault(category, []).append(group)
            category_weight = float(
                group.get("category_weight", group.get("weight", 1.0))
            )
            previous_weight = category_weights.setdefault(category, category_weight)
            if not math.isclose(previous_weight, category_weight):
                raise ValueError(
                    f"category {category} has inconsistent category_weight values"
                )
        categories = tuple(groups_by_category)

        # Selecting the class before rejection sampling makes the accepted
        # class distribution one-third each, independent of category weights.
        clearance_class = self._rng.choice(
            tuple(self.STARTING_CLEARANCE_CLASSES.keys())
        )
        for _ in range(self.MAX_SAMPLE_ATTEMPTS):
            category = self._rng.choices(
                categories,
                weights=[category_weights[name] for name in categories],
                k=1,
            )[0]
            variants = groups_by_category[category]
            group = self._rng.choices(
                variants,
                weights=[float(item.get("variant_weight", 1.0)) for item in variants],
                k=1,
            )[0]
            obstacles = self._sample_obstacles(group)
            start_clearance = self.starting_clearance(obstacles)
            if not self._clearance_is_in_class(start_clearance, clearance_class):
                continue

            goal_x, goal_y = self._sample_goal(group)
            scenario = ScenarioSpec(
                scenario_id=(
                    f"train_{self._sample_index + 1:06d}_{category}_"
                    f"{str(group.get('variant', 'default'))}"
                ),
                category=category,
                split="train",
                goal_x=goal_x,
                goal_y=goal_y,
                obstacles=obstacles,
                dynamic=self._dynamic_from_mapping(group.get("dynamic")),
                initial_yaw=self._sample_initial_yaw(group),
                starting_clearance_class=clearance_class,
                starting_clearance_m=start_clearance,
                variant=str(group.get("variant", "default")),
                curriculum_level=int(group.get("curriculum_level", 0)),
            )
            if not self._sampled_training_scenario_is_valid(scenario):
                continue
            self._validate_scenario(scenario)
            self._sample_index += 1
            return scenario

        raise RuntimeError(
            "unable to sample a valid training scenario for starting-clearance "
            f"class {clearance_class!r} at curriculum level "
            f"{max_curriculum_level!r} after {self.MAX_SAMPLE_ATTEMPTS} attempts"
        )

    def evaluation_cases(self) -> tuple[ScenarioSpec, ...]:
        result: list[ScenarioSpec] = []
        for case in self._eval_cases:
            goal = case["goal"]
            obstacles_data = case["obstacles"]
            obstacles = (
                self._obstacles_from_records(obstacles_data)
                if isinstance(obstacles_data, list)
                else self._obstacles_from_mapping(obstacles_data)
            )
            start = case.get("start", [0.0, 0.0, 0.0])
            scenario = ScenarioSpec(
                scenario_id=str(case["id"]),
                category=str(case["category"]),
                split="eval",
                goal_x=float(goal[0]),
                goal_y=float(goal[1]),
                obstacles=obstacles,
                dynamic=self._dynamic_from_mapping(case.get("dynamic")),
                initial_yaw=float(start[2]),
                start_x=float(start[0]),
                start_y=float(start[1]),
            )
            self._validate_scenario(scenario)
            result.append(scenario)
        return tuple(result)

    @staticmethod
    def _validate_scenario(scenario: ScenarioSpec) -> None:
        goal_distance = math.hypot(
            scenario.goal_x - scenario.start_x,
            scenario.goal_y - scenario.start_y,
        )
        if goal_distance < ScenarioSampler.MIN_START_GOAL_DISTANCE_M:
            raise ValueError(
                f"scenario {scenario.scenario_id} goal is too close to origin"
            )
        goal_limit = (
            ScenarioSampler.WORLD_HALF_EXTENT_M - ScenarioSampler.ROBOT_RADIUS_M
        )
        if max(abs(scenario.goal_x), abs(scenario.goal_y)) > goal_limit:
            raise ValueError(f"scenario {scenario.scenario_id} goal outside bounds")
        if not math.isfinite(scenario.initial_yaw):
            raise ValueError(f"scenario {scenario.scenario_id} initial yaw is invalid")
        if not scenario.obstacles:
            raise ValueError("at least one obstacle pose is required")
        for obstacle in scenario.obstacles:
            if max(abs(obstacle.x), abs(obstacle.y)) > 2.325:
                raise ValueError(
                    f"scenario {scenario.scenario_id} obstacle outside bounds"
                )
            # Keep reset configuration clear of the robot footprint.
            if (
                not obstacle.footprint
                and math.hypot(
                    obstacle.x - scenario.start_x,
                    obstacle.y - scenario.start_y,
                ) < 0.45
            ):
                raise ValueError(
                    f"scenario {scenario.scenario_id} obstacle too close to start"
                )
            for box in obstacle.footprint:
                if box.size_x <= 0.0 or box.size_y <= 0.0:
                    raise ValueError("obstacle footprint sizes must be positive")

    @classmethod
    def _goal_clearance(cls, scenario: ScenarioSpec) -> float:
        clearances = [
            cls._circle_to_box_clearance(
                circle_x=scenario.goal_x,
                circle_y=scenario.goal_y,
                circle_radius=cls.ROBOT_RADIUS_M,
                obstacle=obstacle,
            )
            for obstacle in scenario.obstacles
        ]
        if scenario.dynamic is not None:
            obstacle = next(
                item
                for item in scenario.obstacles
                if item.name == scenario.dynamic.obstacle
            )
            path = scenario.dynamic

            def clearance_at(alpha: float) -> float:
                return cls._circle_to_box_clearance(
                    circle_x=scenario.goal_x,
                    circle_y=scenario.goal_y,
                    circle_radius=cls.ROBOT_RADIUS_M,
                    obstacle=ObstaclePose(
                        obstacle.name,
                        path.start_x + alpha * (path.end_x - path.start_x),
                        path.start_y + alpha * (path.end_y - path.start_y),
                        obstacle.yaw,
                    ),
                )

            # Distance to a convex box translated along a line is convex in
            # path position. Golden-section minimization therefore checks the
            # entire continuous sweep rather than a few discrete poses.
            low = 0.0
            high = 1.0
            ratio = (math.sqrt(5.0) - 1.0) * 0.5
            left = high - ratio * (high - low)
            right = low + ratio * (high - low)
            left_value = clearance_at(left)
            right_value = clearance_at(right)
            for _ in range(64):
                if left_value <= right_value:
                    high = right
                    right = left
                    right_value = left_value
                    left = high - ratio * (high - low)
                    left_value = clearance_at(left)
                else:
                    low = left
                    left = right
                    left_value = right_value
                    right = low + ratio * (high - low)
                    right_value = clearance_at(right)
            clearances.extend(
                (
                    clearance_at(0.0),
                    clearance_at(1.0),
                    clearance_at(0.5 * (low + high)),
                )
            )
        return min(clearances)

    @classmethod
    def _matches_intended_scenario_type(cls, scenario: ScenarioSpec) -> bool:
        # Every listed navigation scenario is initially goal-forward. Sampling
        # yaw is allowed to change the approach angle, but not turn it into a
        # goal-behind-the-robot case.
        local_goal_x = (
            math.cos(scenario.initial_yaw) * scenario.goal_x
            + math.sin(scenario.initial_yaw) * scenario.goal_y
        )
        if local_goal_x < 0.50:
            return False

        obstacles = {obstacle.name: obstacle for obstacle in scenario.obstacles}
        primary = obstacles["obstacle_1"]
        if scenario.category in {"frontal_block", "left_block", "right_block"}:
            return scenario.goal_x > primary.x + 0.35
        if scenario.category == "narrow_gate":
            gate_x = max(obstacles["obstacle_1"].x, obstacles["obstacle_2"].x)
            return scenario.goal_x > gate_x + 0.35
        if scenario.category == "slalom":
            return scenario.goal_x > max(item.x for item in scenario.obstacles) + 0.05
        if scenario.category == "crossing_dynamic":
            assert scenario.dynamic is not None
            return scenario.goal_x > scenario.dynamic.start_x + 0.65
        if scenario.category == "approaching_dynamic":
            return scenario.goal_x >= 1.45 and scenario.goal_y >= 0.70
        if scenario.category == "open_space":
            return scenario.goal_x >= 1.10
        return False

    @classmethod
    def _sampled_training_scenario_is_valid(cls, scenario: ScenarioSpec) -> bool:
        goal_limit = cls.WORLD_HALF_EXTENT_M - cls.ROBOT_RADIUS_M
        if max(abs(scenario.goal_x), abs(scenario.goal_y)) > goal_limit:
            return False
        if (
            math.hypot(scenario.goal_x, scenario.goal_y)
            < cls.MIN_START_GOAL_DISTANCE_M
        ):
            return False
        if cls._goal_clearance(scenario) < cls.MIN_GOAL_OBSTACLE_CLEARANCE_M:
            return False
        if not cls._matches_intended_scenario_type(scenario):
            return False
        return True


def sample_randomized_spawn(
    *,
    scenario: ScenarioSpec,
    rng: random.Random,
    position_jitter_m: float,
    minimum_offset_m: float,
    sample_attempts: int,
    robot_radius_m: float,
    world_half_extent_m: float,
    obstacle_size_x_m: float,
    obstacle_size_y_m: float,
) -> Optional[tuple[float, float, float]]:
    """Sample a safe robot position while preserving scenario clearance class."""
    if position_jitter_m < 0.0 or minimum_offset_m < 0.0:
        raise ValueError("spawn jitter and minimum offset must be non-negative")
    if sample_attempts <= 0:
        raise ValueError("sample_attempts must be positive")

    def starting_clearance(spawn_x: float, spawn_y: float) -> float:
        clearances: list[float] = []
        for obstacle in scenario.obstacles:
            obstacle_x = obstacle.x
            obstacle_y = obstacle.y
            if (
                scenario.dynamic is not None
                and obstacle.name == scenario.dynamic.obstacle
            ):
                obstacle_x = scenario.dynamic.start_x
                obstacle_y = scenario.dynamic.start_y
            boxes = obstacle.footprint or (
                BoxFootprint(0.0, 0.0, 0.0, obstacle_size_x_m, obstacle_size_y_m),
            )
            obstacle_c = math.cos(obstacle.yaw)
            obstacle_s = math.sin(obstacle.yaw)
            for box in boxes:
                box_x = obstacle_x + obstacle_c * box.x - obstacle_s * box.y
                box_y = obstacle_y + obstacle_s * box.x + obstacle_c * box.y
                box_yaw = obstacle.yaw + box.yaw
                dx = spawn_x - box_x
                dy = spawn_y - box_y
                c = math.cos(box_yaw)
                s = math.sin(box_yaw)
                local_x = c * dx + s * dy
                local_y = -s * dx + c * dy
                outside_x = max(abs(local_x) - 0.5 * box.size_x, 0.0)
                outside_y = max(abs(local_y) - 0.5 * box.size_y, 0.0)
                clearances.append(math.hypot(outside_x, outside_y) - robot_radius_m)
        return min(clearances)

    if position_jitter_m == 0.0:
        clearance = starting_clearance(scenario.start_x, scenario.start_y)
        if (
            not all(math.isfinite(value) for value in (scenario.start_x, scenario.start_y, clearance))
            or abs(scenario.start_x) + robot_radius_m >= world_half_extent_m
            or abs(scenario.start_y) + robot_radius_m >= world_half_extent_m
            or clearance <= 0.0
        ):
            return None
        return (
            scenario.start_x,
            scenario.start_y,
            clearance,
        )

    for _ in range(sample_attempts):
        spawn_x = scenario.start_x + rng.uniform(-position_jitter_m, position_jitter_m)
        spawn_y = scenario.start_y + rng.uniform(-position_jitter_m, position_jitter_m)
        if math.hypot(spawn_x - scenario.start_x, spawn_y - scenario.start_y) < minimum_offset_m:
            continue
        if abs(spawn_x) + robot_radius_m >= world_half_extent_m:
            continue
        if abs(spawn_y) + robot_radius_m >= world_half_extent_m:
            continue
        goal_dx = scenario.goal_x - spawn_x
        goal_dy = scenario.goal_y - spawn_y
        if math.hypot(goal_dx, goal_dy) < ScenarioSampler.MIN_START_GOAL_DISTANCE_M:
            continue
        clearance = starting_clearance(spawn_x, spawn_y)
        if not math.isfinite(clearance) or clearance <= 0.0:
            continue
        if scenario.starting_clearance_class in ScenarioSampler.STARTING_CLEARANCE_CLASSES:
            if not ScenarioSampler._clearance_is_in_class(
                clearance, scenario.starting_clearance_class
            ):
                continue
        local_goal_x = (
            math.cos(scenario.initial_yaw) * goal_dx
            + math.sin(scenario.initial_yaw) * goal_dy
        )
        if local_goal_x < 0.50:
            continue
        return spawn_x, spawn_y, clearance
    return None


def nearest_dynamic_distance(
    robot_x: float,
    robot_y: float,
    scenario: ScenarioSpec,
    dynamic_xy: Optional[tuple[float, float]],
) -> Optional[float]:
    if scenario.dynamic is None or dynamic_xy is None:
        return None
    return math.hypot(robot_x - dynamic_xy[0], robot_y - dynamic_xy[1])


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


def validation_preflight_main() -> None:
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



if __name__ in {"sim09_validation_protocol", "sim09_validation_preflight"}:
    from core.scenario_manager import (ValidationCase, ValidationProtocolError, load_binding,
        load_validation_protocol, select_validation_case, _resolve, _sha256, preflight,
        validation_preflight_main as main)
