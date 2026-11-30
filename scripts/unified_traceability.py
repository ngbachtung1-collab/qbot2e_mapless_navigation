#!/usr/bin/env python3
"""Create immutable raw-depth links for append-only unified ledger rows."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable


def _canonical_hash(row: dict[str, Any]) -> str:
    encoded = json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _observation_index(rows: Iterable[dict[str, Any]]) -> dict[tuple[str, int], str]:
    result: dict[tuple[str, int], str] = {}
    for row in rows:
        if row.get("depth_binding_status") != "MATCHED_EXACT_SOURCE_TIMESTAMP":
            continue
        stamp = int(row["observation_source_timestamp_ns"])
        epoch = str(row.get("source_epoch_id", "default"))
        key = (epoch, stamp)
        frame = str(row["raw_depth_frame_id"])
        if key in result and result[key] != frame:
            raise ValueError(f"ambiguous raw frame mapping for epoch/timestamp {key}")
        result[key] = frame
    return result


def build_transition_links(
    ledger_rows: Iterable[dict[str, Any]], observation_rows: Iterable[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Link source timestamps exactly; no time tolerance or nearest-frame fallback."""
    lookup = _observation_index(observation_rows)
    links: list[dict[str, Any]] = []
    for ledger in ledger_rows:
        epoch = str(ledger.get("source_epoch_id", "default"))
        stamps = [ledger.get("observation_t_source_stamp_ns"), ledger.get("observation_tp1_source_stamp_ns")]
        stamps.extend(ledger.get("history_source_observation_stamps_ns", []))
        if any(stamp is None for stamp in stamps):
            raise ValueError(f"ledger {ledger['ledger_row_id']} has missing source timestamp")
        normalized = [int(stamp) for stamp in stamps]
        missing = [stamp for stamp in normalized if (epoch, stamp) not in lookup]
        if missing:
            raise ValueError(f"ledger {ledger['ledger_row_id']} has unmatched exact timestamps: {missing}")
        link = {
            "schema_version": "unified-transition-depth-links-1.0",
            "ledger_row_id": ledger["ledger_row_id"],
            "ledger_row_sha256": ledger["ledger_row_sha256"],
            "source_epoch_id": epoch,
            "observation_t_raw_depth_frame_id": lookup[(epoch, normalized[0])],
            "observation_tp1_raw_depth_frame_id": lookup[(epoch, normalized[1])],
            "history_raw_depth_frame_ids": [lookup[(epoch, stamp)] for stamp in normalized[2:]],
            "binding_status": "MATCHED_EXACT_SOURCE_TIMESTAMP",
        }
        link["transition_depth_link_sha256"] = _canonical_hash(link)
        links.append(link)
    return links


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_transition_links(ledger_path: Path, observations_path: Path, output_path: Path) -> int:
    links = build_transition_links(_read_jsonl(ledger_path), _read_jsonl(observations_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for link in links:
            handle.write(json.dumps(link, sort_keys=True, allow_nan=False) + "\n")
    return len(links)
