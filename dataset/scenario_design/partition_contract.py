"""S-v4 partition planner; it cannot create a train split from unresolved geometry."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Any


SALT = "qbot2e_scenario_v4_holdout|"


def _rank(group: str) -> str:
    return hashlib.sha256((SALT + group).encode("utf-8")).hexdigest()


def propose_partitions(records: list[dict[str, Any]], within_fraction: float = .20) -> list[dict[str, str]]:
    if not 0.0 < within_fraction < 1.0:
        raise ValueError("within_fraction must lie strictly between zero and one")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    output: list[dict[str, str]] = []
    for record in records:
        group = record.get("geometry_template_group")
        family = record.get("primary_family")
        if not group:
            output.append({"scenario_instance_id": record["scenario_instance_id"], "partition": "UNASSIGNED",
                           "reason": "MISSING_GEOMETRY_TEMPLATE_GROUP"})
        elif family in {None, "UNKNOWN"} or record.get("feasibility_status") != "STATIC_PREFLIGHT_PASS":
            output.append({"scenario_instance_id": record["scenario_instance_id"], "partition": "EXCLUDED_PENDING_RESOLUTION",
                           "reason": "UNRESOLVED_FAMILY_OR_FEASIBILITY"})
        else:
            grouped[str(group)].append(record)
    eligible_groups = []
    for group, members in grouped.items():
        if any("V_SHAPE" in set(member.get("geometry_variants", [])) for member in members):
            for member in members:
                output.append({"scenario_instance_id": member["scenario_instance_id"], "partition": "STRUCTURAL_HOLDOUT",
                               "reason": "V_SHAPE_TEMPLATE_GROUP"})
        else:
            families = {str(member["primary_family"]) for member in members}
            if len(families) != 1:
                for member in members:
                    output.append({"scenario_instance_id": member["scenario_instance_id"], "partition": "EXCLUDED_PENDING_RESOLUTION",
                                   "reason": "MIXED_FAMILY_TEMPLATE_GROUP"})
            else:
                eligible_groups.append((group, next(iter(families)), members))
    by_family: dict[str, list[tuple[str, list[dict[str, Any]]]]] = defaultdict(list)
    for group, family, members in eligible_groups:
        by_family[family].append((group, members))
    for family, groups in by_family.items():
        ordered = sorted(groups, key=lambda item: _rank(item[0]))
        holdout_count = max(1, round(len(ordered) * within_fraction)) if len(ordered) >= 2 else 0
        held = {group for group, _ in ordered[:holdout_count]}
        for group, members in ordered:
            partition = "WITHIN_FAMILY_HOLDOUT" if group in held else "TRAIN_POOL"
            reason = "SALTED_GROUP_HASH" if len(ordered) >= 2 else "INSUFFICIENT_GROUPS"
            for member in members:
                output.append({"scenario_instance_id": member["scenario_instance_id"], "partition": partition,
                               "reason": reason})
    return sorted(output, key=lambda row: row["scenario_instance_id"])
