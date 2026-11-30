"""Lightweight CSV metrics utilities for simulation_09."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable, Mapping, Any


class CsvSink:
    """Append rows to one CSV file with a stable header.

    The file is line buffered so a long ROS training run keeps almost all
    recently recorded metrics even if the process is interrupted.
    """

    def __init__(
        self,
        path: str | Path,
        fieldnames: Iterable[str],
        *,
        preserve_unknown_fields: bool = False,
    ) -> None:
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames = list(fieldnames)
        self._preserve_unknown_fields = bool(preserve_unknown_fields)
        exists = self.path.exists() and self.path.stat().st_size > 0
        if exists:
            self._upgrade_header_if_needed()
        self._handle = self.path.open("a", encoding="utf-8", newline="", buffering=1)
        self._writer = csv.DictWriter(self._handle, fieldnames=self.fieldnames)
        if not exists:
            self._writer.writeheader()

    def _upgrade_header_if_needed(self) -> None:
        """Upgrade a metric schema atomically without discarding old rows.

        Normal sinks only permit appended fields. Long-lived diagnostic files
        may opt into preserving retired columns as well; new fields are then
        appended after the complete existing schema. This is useful when a
        reward definition changes and old column values no longer have the
        same meaning as their replacements.
        """
        with self.path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            existing = list(reader.fieldnames or ())
            if existing == self.fieldnames:
                return
            unknown = [name for name in existing if name not in self.fieldnames]
            if not existing or (unknown and not self._preserve_unknown_fields):
                raise ValueError(
                    f"CSV header mismatch for {self.path}: existing={existing}, "
                    f"requested={self.fieldnames}"
                )

        if self._preserve_unknown_fields:
            upgraded_fieldnames = existing + [
                name for name in self.fieldnames if name not in existing
            ]
        else:
            upgraded_fieldnames = self.fieldnames

        temporary = self.path.with_name(f".{self.path.name}.upgrade")
        try:
            with self.path.open("r", encoding="utf-8", newline="") as source, \
                    temporary.open("w", encoding="utf-8", newline="") as target:
                reader = csv.DictReader(source)
                writer = csv.DictWriter(target, fieldnames=upgraded_fieldnames)
                writer.writeheader()
                for row in reader:
                    writer.writerow(
                        {name: row.get(name, "") for name in upgraded_fieldnames}
                    )
            temporary.replace(self.path)
            self.fieldnames = upgraded_fieldnames
        finally:
            if temporary.exists():
                temporary.unlink()

    def write(self, row: Mapping[str, Any]) -> None:
        payload = {name: row.get(name, "") for name in self.fieldnames}
        self._writer.writerow(payload)

    def close(self) -> None:
        try:
            self._handle.flush()
        finally:
            self._handle.close()


def safe_mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))
