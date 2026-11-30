"""TM7/TM8 inference firewall and immutable experiment provenance registry."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import torch


class ExperimentContractError(ValueError):
    pass


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        json.dump(value, handle, sort_keys=True, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    temporary.replace(path)


def _module_hash(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class EvaluationWriteFirewall:
    """Detect illegal mutation during inference-only evaluation."""

    def __init__(self, modules: dict[str, torch.nn.Module], protected_paths: list[Path]) -> None:
        self._modules = dict(modules)
        self._module_hashes = {name: _module_hash(module) for name, module in modules.items()}
        self._path_hashes = {str(path.resolve()): file_hash(path.resolve()) for path in protected_paths}

    def verify(self) -> None:
        changed_modules = [name for name, module in self._modules.items() if _module_hash(module) != self._module_hashes[name]]
        changed_paths = [path for path, digest in self._path_hashes.items() if file_hash(Path(path)) != digest]
        if changed_modules or changed_paths:
            raise ExperimentContractError(f"EVALUATION_WRITE_FIREWALL_BREACH modules={changed_modules} paths={changed_paths}")


class ExperimentRegistry:
    """Append-only registry. Existing manifests and checkpoint entries never overwrite."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def create_experiment(self, config: dict[str, Any]) -> dict[str, Any]:
        experiment_id = config.get("experiment_id")
        if not isinstance(experiment_id, str) or not experiment_id:
            raise ExperimentContractError("experiment_id is required")
        if not isinstance(config.get("scenario_catalog_hash"), str) or not config["scenario_catalog_hash"]:
            raise ExperimentContractError("scenario_catalog_hash is required")
        if config.get("owner_acceptance_state") not in {"NOT_STARTED", "AWAITING_USER_ACCEPTANCE", "ACCEPTED"}:
            raise ExperimentContractError("owner_acceptance_state is required")
        destination = self.root / "experiments" / experiment_id / "manifest.json"
        if destination.exists():
            raise ExperimentContractError(f"experiment already exists: {experiment_id}")
        manifest = {"schema_version": "training-manager-experiment-v1", **config}
        manifest["manifest_hash"] = canonical_hash(manifest)
        _atomic_json(destination, manifest)
        return manifest

    def register_checkpoint(self, experiment_id: str, checkpoint_id: str, path: Path, *, resumable: bool) -> dict[str, Any]:
        manifest = self._manifest(experiment_id)
        source = path.resolve()
        if not source.is_file():
            raise ExperimentContractError(f"checkpoint missing: {source}")
        destination = self.root / "experiments" / experiment_id / "checkpoints" / f"{checkpoint_id}.json"
        if destination.exists():
            raise ExperimentContractError(f"checkpoint already registered: {checkpoint_id}")
        record = {"checkpoint_id": checkpoint_id, "experiment_id": experiment_id, "path": str(source), "sha256": file_hash(source), "resumable": bool(resumable), "experiment_manifest_hash": manifest["manifest_hash"]}
        _atomic_json(destination, record)
        return record

    def resume(self, experiment_id: str, checkpoint_id: str) -> dict[str, Any]:
        checkpoint = self._checkpoint(experiment_id, checkpoint_id)
        if not checkpoint["resumable"]:
            raise ExperimentContractError("checkpoint is INFERENCE_ONLY, not resumable")
        if not Path(checkpoint["path"]).is_file() or file_hash(Path(checkpoint["path"])) != checkpoint["sha256"]:
            raise ExperimentContractError("checkpoint integrity check failed")
        return {"operation": "RESUME", "experiment_id": experiment_id, "checkpoint_id": checkpoint_id, "checkpoint_sha256": checkpoint["sha256"]}

    def branch(self, experiment_id: str, checkpoint_id: str, new_config: dict[str, Any]) -> dict[str, Any]:
        parent = self._checkpoint(experiment_id, checkpoint_id)
        child = dict(new_config)
        child["parent_experiment_id"] = experiment_id
        child["parent_checkpoint_id"] = checkpoint_id
        child["parent_checkpoint_sha256"] = parent["sha256"]
        return self.create_experiment(child)

    def register_evaluation(self, experiment_id: str, record: dict[str, Any]) -> dict[str, Any]:
        required = ("evaluation_id", "checkpoint_id", "protocol_id", "scenario_seed_hash", "write_firewall_status")
        if any(not isinstance(record.get(key), str) or not record[key] for key in required):
            raise ExperimentContractError("evaluation record misses required identity/firewall fields")
        if record["write_firewall_status"] != "PASS":
            raise ExperimentContractError("evaluation firewall did not pass")
        destination = self.root / "experiments" / experiment_id / "evaluations" / f"{record['evaluation_id']}.json"
        if destination.exists():
            raise ExperimentContractError("evaluation already registered")
        self._checkpoint(experiment_id, record["checkpoint_id"])
        payload = {"experiment_id": experiment_id, **record}
        payload["record_hash"] = canonical_hash(payload)
        _atomic_json(destination, payload)
        return payload

    def compare(self, evaluations: list[dict[str, Any]], protocol_id: str) -> dict[str, Any]:
        if len(evaluations) < 2:
            raise ExperimentContractError("comparison requires two evaluations")
        if any(item.get("protocol_id") != protocol_id for item in evaluations):
            raise ExperimentContractError("comparison protocol mismatch")
        seeds = {item.get("scenario_seed_hash") for item in evaluations}
        if len(seeds) != 1:
            raise ExperimentContractError("UNPAIRED_COMPARISON_SCENARIO_SEED_MISMATCH")
        return {"protocol_id": protocol_id, "scenario_seed_hash": seeds.pop(), "evaluation_ids": [item["evaluation_id"] for item in evaluations], "comparison_status": "MATCHED_METADATA_ONLY"}

    def _manifest(self, experiment_id: str) -> dict[str, Any]:
        path = self.root / "experiments" / experiment_id / "manifest.json"
        if not path.is_file():
            raise ExperimentContractError(f"unknown experiment: {experiment_id}")
        return json.loads(path.read_text(encoding="utf-8"))

    def _checkpoint(self, experiment_id: str, checkpoint_id: str) -> dict[str, Any]:
        path = self.root / "experiments" / experiment_id / "checkpoints" / f"{checkpoint_id}.json"
        if not path.is_file():
            raise ExperimentContractError(f"unknown checkpoint: {checkpoint_id}")
        return json.loads(path.read_text(encoding="utf-8"))
