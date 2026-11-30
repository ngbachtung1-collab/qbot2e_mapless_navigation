#!/usr/bin/env python3
"""Build immutable C6 inspection indexes from an already captured collection.

This is an offline reader. It never collects, filters, samples, or trains.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from unified_ledger import canonical_sha256


class HandoffError(ValueError):
    pass


def _read(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise HandoffError(f"missing required source: {path}")
    try:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, json.JSONDecodeError) as exc:
        raise HandoffError(f"invalid JSONL source {path}: {exc}") from exc


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_chain(rows: list[dict[str, Any]], label: str) -> None:
    previous = None
    identities: set[str] = set()
    for row in rows:
        identity = row.get("ledger_row_id")
        if not isinstance(identity, str) or not identity or identity in identities:
            raise HandoffError(f"{label} has missing or duplicate ledger_row_id")
        identities.add(identity)
        if row.get("previous_ledger_row_sha256") != previous:
            raise HandoffError(f"{label} chain predecessor mismatch at {identity}")
        claimed = row.get("ledger_row_sha256")
        unhashed = dict(row)
        unhashed.pop("ledger_row_sha256", None)
        if not isinstance(claimed, str) or canonical_sha256(unhashed) != claimed:
            raise HandoffError(f"{label} row hash mismatch at {identity}")
        previous = claimed


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows),
                    encoding="utf-8")


def build_handoff(*, collection_root: Path, depth_links_path: Path, output_directory: Path) -> dict[str, Any]:
    root = collection_root.expanduser().resolve()
    sources = {
        "level_a": root / "level_a.jsonl",
        "level_b": root / "level_b.jsonl",
        "filter_decisions": root / "filter_decisions.jsonl",
        "depth_links": depth_links_path.expanduser().resolve(),
    }
    level_a, level_b = _read(sources["level_a"]), _read(sources["level_b"])
    filters, depth_links = _read(sources["filter_decisions"]), _read(sources["depth_links"])
    for label, rows in (("level_a", level_a), ("level_b", level_b), ("filter_decisions", filters)):
        _verify_chain(rows, label)
    if not level_a:
        raise HandoffError("collection is empty")

    raw_by_id = {row["ledger_row_id"]: row for row in level_a}
    if len(raw_by_id) != len(level_a):
        raise HandoffError("Level-A identities are not unique")
    replay_by_source: dict[str, dict[str, Any]] = {}
    for row in level_b:
        source_id = row.get("source_ledger_row_id")
        source = raw_by_id.get(source_id)
        if source is None or row.get("level_a_row_sha256") != source.get("ledger_row_sha256"):
            raise HandoffError(f"Level-B source/hash mismatch: {source_id}")
        if source_id in replay_by_source:
            raise HandoffError(f"duplicate Level-B source: {source_id}")
        replay_by_source[source_id] = row
    filter_by_source: dict[str, dict[str, Any]] = {}
    for row in filters:
        source_id = row.get("source_ledger_row_id")
        source = raw_by_id.get(source_id)
        if source is None or row.get("source_ledger_row_sha256") != source.get("ledger_row_sha256"):
            raise HandoffError(f"filter source/hash mismatch: {source_id}")
        filter_by_source[source_id] = row
    if set(replay_by_source) != set(raw_by_id) or set(filter_by_source) != set(raw_by_id):
        raise HandoffError("every Level-A row must have exactly one replay and filter decision")

    depth_by_source: dict[str, dict[str, Any]] = {}
    for row in depth_links:
        source_id = row.get("ledger_row_id")
        source = raw_by_id.get(source_id)
        if source is None or row.get("ledger_row_sha256") != source.get("ledger_row_sha256"):
            raise HandoffError(f"depth-link source/hash mismatch: {source_id}")
        if row.get("binding_status") != "MATCHED_EXACT_SOURCE_TIMESTAMP" or source_id in depth_by_source:
            raise HandoffError(f"invalid or duplicate depth link: {source_id}")
        depth_by_source[source_id] = row
    if set(depth_by_source) != set(raw_by_id):
        raise HandoffError("every Level-A row must have one exact depth link")

    run_keys = sorted({str(row["run_id"]) for row in level_a})
    runs = []
    for run_id in run_keys:
        selected = [row for row in level_a if str(row["run_id"]) == run_id]
        runs.append({"run_id": run_id, "origins": sorted({row["collection_phase"] for row in selected}),
                     "raw_step_count": len(selected),
                     "accepted_replay_count": sum(bool(replay_by_source[row["ledger_row_id"]].get("accepted")) for row in selected)})
    episode_keys = sorted({(str(row["run_id"]), int(row["episode_id"])) for row in level_a})
    episodes = []
    for run_id, episode_id in episode_keys:
        selected = [row for row in level_a if str(row["run_id"]) == run_id and int(row["episode_id"]) == episode_id]
        episodes.append({"run_id": run_id, "episode_id": episode_id,
                         "scenario_instance_ids": sorted({row["scenario_instance_id"] for row in selected}),
                         "origins": sorted({row["collection_phase"] for row in selected}),
                         "raw_step_count": len(selected),
                         "terminal_reasons": sorted({row.get("terminal_reason", "NONE") for row in selected})})
    raw_steps = [{"ledger_row_id": row["ledger_row_id"], "ledger_row_sha256": row["ledger_row_sha256"],
                  "run_id": row["run_id"], "episode_id": row["episode_id"], "step_id": row["step_id"],
                  "scenario_instance_id": row["scenario_instance_id"], "origin": row["collection_phase"],
                  "replay_entry_id": replay_by_source[row["ledger_row_id"]]["ledger_row_id"],
                  "depth_link_sha256": depth_by_source[row["ledger_row_id"]]["transition_depth_link_sha256"]}
                 for row in level_a]
    actor_calls = [{"ledger_row_id": row["ledger_row_id"], "scenario_instance_id": row["scenario_instance_id"],
                    "actor_output_status": row.get("actor_output_status"),
                    "actor_call_id": row.get("actor_call_id"),
                    "actor_checkpoint_id": row.get("actor_checkpoint_id"),
                    "actor_missing_reason": row.get("actor_missing_reason")}
                   for row in level_a]
    scenario_join = sorted({(row["scenario_instance_id"], row.get("configuration_hash"),
                             row.get("scenario_family_id"), row.get("scenario_source_id")) for row in level_a})
    scenario_rows = [{"scenario_instance_id": item[0], "configuration_hash": item[1],
                      "scenario_family_id": item[2], "scenario_source_id": item[3]} for item in scenario_join]
    press_intervals = [{"ledger_row_id": row["ledger_row_id"], "key_event_id": row.get("key_event_id"),
                        "control_tick_start_ns": row["control_tick_start_ns"],
                        "control_tick_end_ns": row["control_tick_end_ns"],
                        "action_interrupted": row.get("action_interrupted", False),
                        "interrupting_key_event_id": row.get("interrupting_key_event_id")}
                       for row in level_a if row["collection_phase"] == "EXPERT_KEYBOARD"]
    outputs = {
        "runs.jsonl": runs, "episodes.jsonl": episodes, "raw_steps.jsonl": raw_steps,
        "replay_entries.jsonl": level_b, "exploratory_actor_calls.jsonl": actor_calls,
        "scenario_catalog_join.jsonl": scenario_rows, "control_press_intervals.jsonl": press_intervals,
        "replay_filter_decisions.jsonl": filters, "transition_depth_links.jsonl": depth_links,
    }
    output_directory = output_directory.expanduser().resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    output_hashes = {}
    for name, rows in outputs.items():
        destination = output_directory / name
        _write(destination, rows)
        output_hashes[name] = _sha(destination)
    manifest = {
        "schema_version": "unified-collection-handoff-1.0",
        "status": "C6_HANDOFF_INDEXES_READY",
        "collection_performed_by_exporter": False,
        "source_counts": {"level_a": len(level_a), "level_b": len(level_b),
                          "filter_decisions": len(filters), "depth_links": len(depth_links)},
        "origin_counts": {origin: sum(row["collection_phase"] == origin for row in level_a)
                          for origin in sorted({row["collection_phase"] for row in level_a})},
        "accepted_counts": {origin: sum(row["collection_phase"] == origin and
                                         bool(replay_by_source[row["ledger_row_id"]].get("accepted"))
                                         for row in level_a)
                            for origin in sorted({row["collection_phase"] for row in level_a})},
        "source_sha256": {name: _sha(path) for name, path in sources.items()},
        "output_sha256": output_hashes,
        "actual_minibatch_selections_status": "NOT_OBSERVABLE_NO_SOURCE_PROVIDED",
    }
    manifest_path = output_directory / "handoff_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build verified C6 collection handoff indexes")
    parser.add_argument("--collection-root", type=Path, required=True)
    parser.add_argument("--depth-links", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build_handoff(collection_root=args.collection_root,
                                   depth_links_path=args.depth_links,
                                   output_directory=args.output), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
