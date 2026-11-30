"""Fail-closed mapping from runtime source scenario IDs to approved S8 IDs."""

from __future__ import annotations

import json
from pathlib import Path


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
