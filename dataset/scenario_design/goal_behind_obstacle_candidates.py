#!/usr/bin/env python3
"""Reconstruct provisional candidates from the task table, not a missing JSONL.

Outputs are geometry-only drafts, never an approved or certified catalog.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from scenario_design import candidate_record, load_yaml


ROW = re.compile(
    r"^\| `(?P<id>GBL_(?P<group>[A-E])_\d\d)` \| [A-E] \| "
    r"(?P<yaw>[+-]\d+\.\d+) \| `\((?P<gx>[+-]\d+\.\d+),(?P<gy>[+-]\d+\.\d+)\)` \| "
    r"`\((?P<ox>[+-]\d+\.\d+),(?P<oy>[+-]\d+\.\d+)\)` \| (?P<oyaw>[+-]\d+\.\d+) \|$"
)
LIBRARY_KEYS = {"A": "small_box", "B": "medium_box", "C": "long_bar", "D": "large_box", "E": "l_shape"}


def build(document: Path, library_path: Path, output: Path) -> None:
    raw = document.read_bytes()
    rows = [match.groupdict() for line in raw.decode("utf-8").splitlines() if (match := ROW.fullmatch(line))]
    if len(rows) != 20 or len({row["id"] for row in rows}) != 20:
        raise ValueError("expected exactly 20 distinct GBL coordinate rows")
    library = load_yaml(library_path)["obstacles"]
    hashes = {"task_document_sha256": hashlib.sha256(raw).hexdigest(),
              "obstacle_library_sha256": hashlib.sha256(library_path.read_bytes()).hexdigest()}
    candidates = []
    for row in rows:
        scenario = {"scenario_id": row["id"], "seed": 0,
                    "start": {"x": 0.0, "y": 0.0, "yaw": float(row["yaw"])},
                    "goal": {"x": float(row["gx"]), "y": float(row["gy"])},
                    "obstacles": [{"obstacle_id": "O01", "library_key": LIBRARY_KEYS[row["group"]],
                                   "x": float(row["ox"]), "y": float(row["oy"]), "yaw": float(row["oyaw"])}]}
        candidate = candidate_record(scenario, library, hashes)
        candidate.update({"geometry_template_group": f"GBL_GROUP_{row['group']}",
                          "geometry_template_group_method": "TASK_SPECIFIED_ATOMIC_GROUP",
                          "intended_primary_family": "FRONTAL_BLOCKAGE",
                          "candidate_status": "DRAFT_NOT_GAZEBO_CERTIFIED",
                          "geometry_provenance": "TASK_TABLE_RECONSTRUCTION_COMPANION_JSONL_UNAVAILABLE"})
        candidates.append(candidate)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite draft catalog: {output}")
    with output.open("x", encoding="utf-8") as stream:
        for candidate in candidates:
            stream.write(json.dumps(candidate, sort_keys=True, allow_nan=False) + "\n")
    print(f"Wrote {len(candidates)} provisional drafts to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--document", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.document, args.library, args.output)
