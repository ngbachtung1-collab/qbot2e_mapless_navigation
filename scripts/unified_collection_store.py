"""Immutable C1/C4 collection storage, deliberately independent of ROS.

The runtime controller supplies source-true rows.  This module never invents
sensor values, commands, rewards, keyboard evidence, or actor outputs.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

from unified_ledger import AppendOnlyLedger
try:
    from filter_contract import FilterConfig, decide_replay_eligibility
    from ledger_contract import validate_atomic_step
    from history_reference_contract import history_reference_status
except ModuleNotFoundError:
    # Source-tree execution keeps collection contracts under dataset/. Installed
    # execution receives these two modules alongside this script via CMake.
    source_contracts = Path(__file__).resolve().parents[1] / "dataset" / "transition_collection"
    if not source_contracts.is_dir():
        raise
    sys.path.insert(0, str(source_contracts))
    from filter_contract import FilterConfig, decide_replay_eligibility
    from ledger_contract import validate_atomic_step
    from history_reference_contract import history_reference_status


class CollectionRowError(ValueError):
    """A source row cannot be made into an immutable collection record."""


class UnifiedCollectionStore:
    """Append validated Level-A rows and hash-bound, filter-audited Level-B refs."""

    def __init__(self, root: Path, filter_config: FilterConfig | None = None) -> None:
        self.root = root.expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.level_a = AppendOnlyLedger(self.root / "level_a.jsonl")
        self.level_b = AppendOnlyLedger(self.root / "level_b.jsonl")
        self.filter_decisions = AppendOnlyLedger(self.root / "filter_decisions.jsonl")
        self.filter_config = filter_config or FilterConfig()
        self._last_accepted: dict[tuple[str, int], dict[str, Any]] = {}

    def append(self, source_row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        """Validate and persist one true control-step plus its replay decision.

        The resulting Level-B entry holds references only: it never duplicates
        transition vectors or history payloads from Level A.
        """
        row = dict(source_row)
        violations = validate_atomic_step(row)
        if violations:
            text = ", ".join(f"{v.code}:{v.detail}" for v in violations)
            raise CollectionRowError(text)
        if not isinstance(row.get("scenario_instance_id"), str) or not row["scenario_instance_id"]:
            raise CollectionRowError("scenario_instance_id must be a resolved nonempty string")
        if row.get("collection_phase") not in {"EXPERT_KEYBOARD", "AUTONOMOUS_EXPLORATION"}:
            raise CollectionRowError("collection phase is not collection-eligible")
        if row["collection_phase"] == "EXPERT_KEYBOARD" and not row.get("key_event_id"):
            raise CollectionRowError("expert row requires key_event_id")
        if row.get("control_tick_start_ns") is None:
            raise CollectionRowError("control_tick_start_ns is required")

        level_a = self.level_a.append(row)
        key = (str(level_a["run_id"]), int(level_a["episode_id"]))
        reference = self._last_accepted.get(key)
        decision = decide_replay_eligibility(level_a, reference, self.filter_config)
        decision_row = self.filter_decisions.append({
            "schema_version": "unified-filter-decision-1.0",
            "ledger_row_id": f"{level_a['ledger_row_id']}:filter",
            "source_ledger_row_id": level_a["ledger_row_id"],
            "source_ledger_row_sha256": level_a["ledger_row_sha256"],
            "accepted": decision.accepted,
            "reason": decision.reason,
            "metrics": decision.metrics,
            "filter_config_version": self.filter_config.version,
        })
        level_b = self.level_b.append({
            "schema_version": "unified-level-b-1.0",
            "ledger_row_id": f"{level_a['ledger_row_id']}:replay",
            "transition_id": f"{level_a['ledger_row_id']}:transition",
            "source_ledger_row_id": level_a["ledger_row_id"],
            "level_a_row_sha256": level_a["ledger_row_sha256"],
            "run_id": level_a["run_id"],
            "episode_id": level_a["episode_id"],
            "step_id": level_a["step_id"],
            "scenario_instance_id": level_a["scenario_instance_id"],
            "scenario_family_id": level_a.get("scenario_family_id"),
            "configuration_hash": level_a.get("configuration_hash"),
            "origin": level_a["collection_phase"],
            "replay_eligible": decision.accepted,
            "accepted": decision.accepted,
            "decision_reason": decision.reason,
            "filter_decision_row_sha256": decision_row["ledger_row_sha256"],
            "history_source_ref": level_a.get("history_source_ref"),
            "history_reconstruction_status": history_reference_status(level_a.get("history_source_ref")),
        })
        if decision.accepted:
            self._last_accepted[key] = level_a
        return level_a, level_b


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
