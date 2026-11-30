"""D5 canonical outcome/provenance estimands with no replay reconstruction."""

from __future__ import annotations

from collections import Counter
from typing import Any

OUTCOMES = ("GOAL", "COLLISION", "TIMEOUT", "OTHER", "UNKNOWN")
ORIGINS = ("EXPERT", "NOMINAL", "UNKNOWN")


def _context(run: dict[str, Any] | None) -> dict[str, str]:
    if run is None:
        return {"primary_family": "UNKNOWN", "outcome": "UNKNOWN", "replay_origin": "UNKNOWN"}
    return {"primary_family": run.get("primary_family") or "UNKNOWN",
            "outcome": run.get("terminal_outcome") if run.get("terminal_outcome") in OUTCOMES else "UNKNOWN",
            "replay_origin": run.get("replay_origin") if run.get("replay_origin") in ORIGINS else "UNKNOWN"}


def episode_distribution(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ids = [r.get("run_id") for r in runs]
    if len(ids) != len(set(ids)) or None in ids:
        raise ValueError("run_id must be unique and present")
    contexts = [_context(r) for r in runs]
    groups = {"WHOLE_INVENTORY"} | {c["primary_family"] for c in contexts}
    output = []
    for group in sorted(groups):
        selected = contexts if group == "WHOLE_INVENTORY" else [c for c in contexts if c["primary_family"] == group]
        denominator = len(selected)
        for outcome in OUTCOMES:
            n = sum(c["outcome"] == outcome for c in selected)
            output.append({"scope": group, "primary_family": group if group != "WHOLE_INVENTORY" else None,
                           "outcome": outcome, "population_unit": "RUN", "numerator": n,
                           "denominator": denominator, "fraction": n / denominator if denominator else None,
                           "unknown_count": sum(c["outcome"] == "UNKNOWN" for c in selected),
                           "calculation_status": "OK" if denominator else "EMPTY_POPULATION"})
    return output


def transition_distribution(transitions: list[dict[str, Any]], runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    run_by_id = {r["run_id"]: r for r in runs}
    ids = [t.get("transition_id") for t in transitions]
    if len(ids) != len(set(ids)) or None in ids:
        raise ValueError("transition_id must be unique and present")
    contexts = [_context(run_by_id.get(t.get("run_id"))) for t in transitions]
    denominator = len(contexts)
    return [{"scope": "WHOLE_INVENTORY", "outcome": outcome, "population_unit": "RECORDED_TRANSITION",
             "numerator": sum(c["outcome"] == outcome for c in contexts), "denominator": denominator,
             "fraction": sum(c["outcome"] == outcome for c in contexts) / denominator if denominator else None,
             "unknown_count": sum(c["outcome"] == "UNKNOWN" for c in contexts),
             "calculation_status": "OK" if denominator else "EMPTY_POPULATION"} for outcome in OUTCOMES]


def provenance_contingency(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    contexts = [_context(r) for r in runs]
    total = len(contexts)
    output = []
    for origin in ORIGINS:
        row_total = sum(c["replay_origin"] == origin for c in contexts)
        for outcome in OUTCOMES:
            count = sum(c["replay_origin"] == origin and c["outcome"] == outcome for c in contexts)
            output.append({"replay_origin": origin, "outcome": outcome, "raw_count": count,
                           "fraction_all_units": count / total if total else None,
                           "fraction_within_origin": count / row_total if row_total else None,
                           "all_units_denominator": total, "origin_row_denominator": row_total,
                           "curation_audit_finding": origin == "EXPERT" and outcome != "GOAL" and count > 0})
    return output


def unavailable_distribution(name: str, reason: str) -> dict[str, Any]:
    return {"distribution_id": name, "calculation_status": "NOT_OBSERVABLE", "reason": reason,
            "no_inferred_histogram": True}

