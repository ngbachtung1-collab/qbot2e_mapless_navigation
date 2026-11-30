"""C5 quota accounting and deterministic bank-freeze metadata."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from typing import Any


ORIGINS = {"EXPERT_KEYBOARD", "AUTONOMOUS_EXPLORATION"}


def evaluate_quotas(rows: list[dict[str, Any]], expert_target: int = 5998, autonomous_target: int = 2968) -> dict[str, Any]:
    if expert_target <= 0 or autonomous_target <= 0:
        raise ValueError("quota targets must be positive")
    accepted_ids: dict[str, list[str]] = {origin: [] for origin in ORIGINS}
    rejected = Counter()
    seen: set[str] = set()
    for row in rows:
        transition_id = str(row.get("transition_id", ""))
        origin = row.get("origin")
        if not transition_id or transition_id in seen:
            rejected["MISSING_OR_DUPLICATE_TRANSITION_ID"] += 1
            continue
        seen.add(transition_id)
        if origin not in ORIGINS:
            rejected["OUT_OF_SCOPE_ORIGIN"] += 1
            continue
        if not row.get("replay_eligible") or not row.get("accepted"):
            rejected["NOT_ACCEPTED_REPLAY_ELIGIBLE"] += 1
            continue
        if origin == "EXPERT_KEYBOARD" and (
            not row.get("expert_quality_approved") or row.get("episode_outcome") != "GOAL"
        ):
            rejected["EXPERT_QUALITY_REJECTED"] += 1
            continue
        accepted_ids[origin].append(transition_id)
    targets = {"EXPERT_KEYBOARD": expert_target, "AUTONOMOUS_EXPLORATION": autonomous_target}
    banks = {}
    all_exact = True
    for origin in sorted(ORIGINS):
        ids = sorted(accepted_ids[origin])
        count = len(ids)
        target = targets[origin]
        exact = count == target
        all_exact &= exact
        banks[origin] = {
            "accepted_count": count,
            "target": target,
            "status": "EXACT_QUOTA" if exact else "QUOTA_UNMET" if count < target else "QUOTA_EXCEEDED",
            "transition_id_sha256": hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest(),
        }
    return {
        "status": "READY_TO_FREEZE" if all_exact else "BLOCKED_QUOTA",
        "banks": banks,
        "rejected_counts": dict(sorted(rejected.items())),
        "freeze_allowed": all_exact,
        "manifest_sha256": hashlib.sha256(json.dumps(banks, sort_keys=True).encode()).hexdigest(),
    }
