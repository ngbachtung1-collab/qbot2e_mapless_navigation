"""Append-only Level-A JSONL ledger primitives for the unified dataset pipeline."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def canonical_sha256(record: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class AppendOnlyLedger:
    """Write immutable source rows with an explicit predecessor hash.

    The caller supplies source provenance.  This writer does not infer keyboard,
    actor, depth, or scenario evidence and does not alter replay behavior.
    """

    def __init__(self, path: Path) -> None:
        self.path = path.expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._previous_sha256 = self._read_tail_hash()

    def _read_tail_hash(self) -> str | None:
        if not self.path.exists() or not self.path.stat().st_size:
            return None
        with self.path.open(encoding="utf-8") as handle:
            lines = [line for line in handle if line.strip()]
        if not lines:
            return None
        return str(json.loads(lines[-1])["ledger_row_sha256"])

    def append(self, source_row: dict[str, Any]) -> dict[str, Any]:
        if "ledger_row_id" not in source_row:
            raise ValueError("ledger_row_id is required")
        row = dict(source_row)
        row["previous_ledger_row_sha256"] = self._previous_sha256
        row["ledger_row_sha256"] = canonical_sha256(row)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            handle.flush()
        self._previous_sha256 = row["ledger_row_sha256"]
        return row
