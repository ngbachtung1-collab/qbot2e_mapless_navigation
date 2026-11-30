"""Atomic integration-state ledger for the five-manager work graph."""

from __future__ import annotations

from datetime import UTC, datetime
import json
import os
from pathlib import Path
import tempfile
from typing import Any


STAGES = tuple(f"TM{index}" for index in range(10))
STATES = frozenset({
    "NOT_STARTED", "READY", "RUNNING", "PASS_SYNTHETIC", "PASS_REAL",
    "BLOCKED_SOURCE", "BLOCKED_AUTHORIZATION", "BLOCKED_PARAMETER",
    "NOT_OBSERVABLE", "FAILED_TEST", "PARTIAL", "READY_FOR_USER_AUDIT",
    "AWAITING_USER_ACCEPTANCE", "ACCEPTED",
})


class IntegrationStatusError(ValueError):
    pass


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    temporary.replace(path)


class IntegrationState:
    def __init__(self, path: Path) -> None:
        self.path = path.resolve()
        self._state = self._read() if self.path.exists() else {
            "schema_version": "training-manager-integration-state-v1",
            "stages": {stage: {"status": "NOT_STARTED", "history": []} for stage in STAGES},
        }

    def update(self, stage: str, status: str, *, code_version: str, inputs: dict[str, str],
               tests: list[dict[str, str]], authorization: str, unresolved: list[str],
               next_eligible_step: str) -> dict[str, Any]:
        if stage not in STAGES or status not in STATES:
            raise IntegrationStatusError("unknown stage or status")
        real_tests = [test for test in tests if test.get("kind") == "REAL"]
        if status == "PASS_REAL" and (not real_tests or any(test.get("outcome") != "PASS" for test in real_tests)):
            raise IntegrationStatusError("PASS_REAL requires explicit passing REAL tests")
        if status == "ACCEPTED" and authorization != "USER_ACCEPTED":
            raise IntegrationStatusError("ACCEPTED requires USER_ACCEPTED authorization")
        if not all(isinstance(item, str) and item for item in unresolved):
            raise IntegrationStatusError("unresolved issues must be explicit strings")
        entry = {
            "timestamp_utc": datetime.now(UTC).isoformat(), "status": status,
            "code_version": code_version, "inputs": dict(inputs), "tests": list(tests),
            "authorization": authorization, "unresolved_issues": list(unresolved),
            "next_eligible_step": next_eligible_step,
        }
        stage_state = self._state["stages"][stage]
        stage_state["status"] = status
        stage_state["history"].append(entry)
        _atomic_json(self.path, self._state)
        return entry

    def snapshot(self) -> dict[str, Any]:
        return json.loads(json.dumps(self._state))

    def _read(self) -> dict[str, Any]:
        value = json.loads(self.path.read_text(encoding="utf-8"))
        if value.get("schema_version") != "training-manager-integration-state-v1" or set(value.get("stages", {})) != set(STAGES):
            raise IntegrationStatusError("invalid integration state schema")
        return value
