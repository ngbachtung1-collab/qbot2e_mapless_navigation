"""Fail-closed adapter from canonical collection Level B to manager replay.

Collection deliberately stores ``origin`` and source history references.  The
future Training Manager uses its own source and partition vocabulary.  This
module is the sole explicit boundary between them; it never guesses a scenario
partition or turns a rejected collection row into training experience.
"""

from __future__ import annotations

from typing import Any, Iterable


class CollectionReplayAdapterError(ValueError):
    pass


ORIGIN_TO_REPLAY_SOURCE = {
    "EXPERT_KEYBOARD": "EXPERT",
    "AUTONOMOUS_EXPLORATION": "FREE_EXPLORE",
}


def _catalog_index(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for row in rows:
        scenario_id = row.get("scenario_instance_id")
        partition = row.get("partition")
        family = row.get("primary_family")
        if not isinstance(scenario_id, str) or not scenario_id:
            raise CollectionReplayAdapterError("catalog row lacks scenario_instance_id")
        if scenario_id in index:
            raise CollectionReplayAdapterError(f"duplicate catalog scenario: {scenario_id}")
        if partition not in {"TRAIN_POOL", "STRUCTURAL_HOLDOUT", "WITHIN_FAMILY_HOLDOUT"}:
            raise CollectionReplayAdapterError(f"unresolved catalog partition: {scenario_id}")
        if not isinstance(family, str) or not family:
            raise CollectionReplayAdapterError(f"unresolved catalog family: {scenario_id}")
        index[scenario_id] = {"partition": partition, "primary_family": family}
    return index


def adapt_level_b_for_training(
    entries: Iterable[dict[str, Any]], scenario_catalog: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return manager records from accepted canonical Level-B references.

    Holdout membership is retained so ``SourceAwareReplay`` can enforce its
    own train-only firewall. Rejected Level-B candidates are not replay rows.
    """
    catalog = _catalog_index(scenario_catalog)
    adapted: list[dict[str, Any]] = []
    for entry in entries:
        if entry.get("schema_version") != "unified-level-b-1.0":
            raise CollectionReplayAdapterError("unsupported Level-B schema")
        if not isinstance(entry.get("accepted"), bool):
            raise CollectionReplayAdapterError("Level-B accepted flag must be boolean")
        if not entry["accepted"]:
            continue
        origin = entry.get("origin")
        if origin not in ORIGIN_TO_REPLAY_SOURCE:
            raise CollectionReplayAdapterError(f"unsupported collection origin: {origin!r}")
        scenario_id = entry.get("scenario_instance_id")
        if scenario_id not in catalog:
            raise CollectionReplayAdapterError(f"scenario missing from approved catalog: {scenario_id!r}")
        history_status = entry.get("history_reconstruction_status")
        if history_status not in {"SOURCE_TRUE", "INSUFFICIENT_HISTORY_CONTEXT"}:
            raise CollectionReplayAdapterError(f"invalid history status: {history_status!r}")
        catalog_row = catalog[scenario_id]
        recorded_family = entry.get("scenario_family_id")
        if recorded_family != catalog_row["primary_family"]:
            raise CollectionReplayAdapterError(
                f"scenario family differs from approved catalog: {scenario_id}")
        adapted.append({
            "transition_id": entry.get("transition_id"),
            "replay_source": ORIGIN_TO_REPLAY_SOURCE[origin],
            "partition": catalog_row["partition"],
            "history_status": history_status,
            "scenario_instance_id": scenario_id,
            "primary_family": catalog_row["primary_family"],
            "source_ledger_row_id": entry.get("source_ledger_row_id"),
            "level_a_row_sha256": entry.get("level_a_row_sha256"),
        })
    return adapted
