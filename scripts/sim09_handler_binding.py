"""Fail-closed binding between approved S8 handoff and Sim09 runtime inputs."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from scenario_handler_runtime import CatalogAdapter, ScenarioRequest
from s8_runtime_scenario import S8RuntimeScenario, load_s8_runtime_scenario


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
