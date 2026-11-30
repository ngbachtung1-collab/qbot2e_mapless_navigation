#!/usr/bin/env python3
"""Track evidence-backed progress for a Markdown validation checklist.

The checklist is treated as read-only input. Runtime state is written to a
separate JSON file so checking an item never silently edits the approved text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


CHECKBOX = re.compile(r"^\s*-\s*\[([ xX])\]\s+(.+?)\s*$")
HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
STATUSES = (
    "NOT_STARTED",
    "READY",
    "RUNNING",
    "PASS",
    "BLOCKED",
    "FAIL",
    "NOT_APPLICABLE",
)


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def item_id(section: str, text: str) -> str:
    digest = hashlib.sha256(f"{section}\n{text}".encode("utf-8")).hexdigest()[:12]
    return f"check-{digest}"


def parse_checklist(path: Path) -> tuple[str, list[dict[str, Any]]]:
    raw = path.read_bytes()
    section = "Unsectioned"
    items: list[dict[str, Any]] = []
    for line_number, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        heading = HEADING.match(line)
        if heading:
            section = heading.group(2)
            continue
        checkbox = CHECKBOX.match(line)
        if not checkbox:
            continue
        text = checkbox.group(2)
        items.append({
            "id": item_id(section, text),
            "ordinal": len(items) + 1,
            "section": section,
            "text": text,
            "source_line": line_number,
            "source_checked": checkbox.group(1).lower() == "x",
        })
    if not items:
        raise ValueError(f"no Markdown checklist items found in {path}")
    return sha256_bytes(raw), items


def load_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != "validation-checklist-tracker-v1":
        raise ValueError(f"unsupported or invalid state file: {path}")
    return value


def synchronize(checklist: Path, state_path: Path) -> dict[str, Any]:
    source_hash, parsed = parse_checklist(checklist)
    previous = load_state(state_path)
    previous_items = {item["id"]: item for item in previous.get("items", [])}
    synchronized = []
    for source in parsed:
        old = previous_items.get(source["id"], {})
        synchronized.append({
            **source,
            "status": old.get("status", "NOT_STARTED"),
            "notes": list(old.get("notes", [])),
            "evidence": list(old.get("evidence", [])),
            "operator": old.get("operator"),
            "updated_at": old.get("updated_at"),
        })
    return {
        "schema_version": "validation-checklist-tracker-v1",
        "checklist_path": str(checklist.resolve()),
        "checklist_sha256": source_hash,
        "synchronized_at": now_utc(),
        "items": synchronized,
    }


def atomic_write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, sort_keys=True) + "\n"
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def resolve_item(state: dict[str, Any], selector: str) -> dict[str, Any]:
    for item in state["items"]:
        if selector == item["id"] or (selector.isdigit() and int(selector) == item["ordinal"]):
            return item
    raise ValueError(f"unknown checklist item: {selector}")


def print_summary(state: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(state, indent=2, sort_keys=True))
        return
    counts = {status: 0 for status in STATUSES}
    for item in state["items"]:
        counts[item["status"]] += 1
        evidence_count = len(item["evidence"])
        print(f'{item["ordinal"]:>2}  {item["status"]:<14}  {item["section"]} :: {item["text"]}  [evidence={evidence_count}]')
    print("\nSummary: " + ", ".join(f"{name}={count}" for name, count in counts.items() if count))
    print(f'Checklist SHA-256: {state["checklist_sha256"]}')


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checklist", type=Path, required=True, help="Read-only Markdown checklist")
    parser.add_argument(
        "--state", type=Path,
        default=Path("validation_artifacts/validation_checklist_state.json"),
        help="Separate JSON tracker file",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("init", help="Create or synchronize the tracker")
    show = subparsers.add_parser("show", help="Synchronize and display current state")
    show.add_argument("--json", action="store_true")
    update = subparsers.add_parser("set", help="Update one item by ordinal or stable ID")
    update.add_argument("--item", required=True)
    update.add_argument("--status", choices=STATUSES, required=True)
    update.add_argument("--note", action="append", default=[])
    update.add_argument("--evidence", action="append", default=[])
    update.add_argument("--operator")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    state = synchronize(args.checklist, args.state)
    if args.command == "set":
        item = resolve_item(state, args.item)
        item["status"] = args.status
        item["notes"].extend(args.note)
        item["evidence"].extend(args.evidence)
        if args.operator is not None:
            item["operator"] = args.operator
        item["updated_at"] = now_utc()
    atomic_write(args.state, state)
    print_summary(state, getattr(args, "json", False))


if __name__ == "__main__":
    main()
