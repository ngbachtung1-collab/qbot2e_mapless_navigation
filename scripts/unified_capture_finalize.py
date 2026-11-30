#!/usr/bin/env python3
"""Fail-closed finalization of Level-A rows and exact raw-depth links."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from unified_traceability import build_transition_links


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finalize(ledger_path: Path, observations_path: Path, output_directory: Path) -> dict:
    ledger, observations = _read(ledger_path), _read(observations_path)
    if not ledger:
        raise ValueError("Level-A ledger is empty")
    for row in ledger:
        if not isinstance(row.get("scenario_instance_id"), str) or not row["scenario_instance_id"]:
            raise ValueError(f"ledger row lacks approved scenario identity: {row.get('ledger_row_id')}")
        if not row.get("ledger_row_sha256"):
            raise ValueError(f"ledger row lacks immutable hash: {row.get('ledger_row_id')}")
    links = build_transition_links(ledger, observations)
    if len(links) != len(ledger):
        raise ValueError("not every Level-A row received a depth link")
    output_directory.mkdir(parents=True, exist_ok=True)
    links_path = output_directory / "transition_depth_links.jsonl"
    links_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in links), encoding="utf-8")
    summary = {
        "schema_version": "unified-capture-finalization-1.0",
        "status": "DEPTH_LINKS_COMPLETE",
        "level_a_row_count": len(ledger),
        "transition_depth_link_count": len(links),
        "ledger_sha256": _sha(ledger_path),
        "observations_sha256": _sha(observations_path),
        "links_path": str(links_path.resolve()),
        "links_sha256": _sha(links_path),
    }
    (output_directory / "capture_finalization_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Finalize exact Level-A/raw-depth links")
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(finalize(args.ledger, args.observations, args.out), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
