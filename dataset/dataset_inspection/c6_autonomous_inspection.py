#!/usr/bin/env python3
"""Read-only partial D3--D7 inspection for a reconciled C6 autonomous bank.

The input inclusion manifest, rather than a directory scan or row count, is
the membership authority.  This deliberately refuses to inspect an ambiguous
or partially reconciled bank as if it were frozen replay membership.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any


def _canonical_sha256(record: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _finite_numbers(rows: list[dict[str, Any]], field: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        value = row.get(field)
        if isinstance(value, (int, float)) and value == value and abs(value) != float("inf"):
            values.append(float(value))
    return values


def _source_rows(project_root: Path, inclusions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Resolve every manifest entry to one hash-validated Level-A source row."""
    by_path: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for inclusion in inclusions:
        required = {"source_level_a_path", "source_ledger_row_id", "level_a_row_sha256", "run_id", "scenario_instance_id"}
        missing = required - set(inclusion)
        if missing:
            raise ValueError(f"inclusion entry missing fields: {sorted(missing)}")
        by_path[str(inclusion["source_level_a_path"])].append(inclusion)

    selected: list[dict[str, Any]] = []
    # Ledger row IDs are only unique within their immutable Level-A source
    # file; C6 membership therefore uses the source path as part of identity.
    seen: set[tuple[str, str]] = set()
    for relative, references in sorted(by_path.items()):
        source = (project_root / relative).resolve()
        if project_root not in source.parents or not source.is_file():
            raise ValueError(f"missing or out-of-root Level-A source: {relative}")
        rows = {str(row.get("ledger_row_id")): row for row in _read_jsonl(source)}
        if len(rows) != len(_read_jsonl(source)):
            raise ValueError(f"duplicate Level-A identities: {relative}")
        for inclusion in references:
            source_id = str(inclusion["source_ledger_row_id"])
            row = rows.get(source_id)
            if row is None:
                raise ValueError(f"inclusion source missing: {source_id}")
            unhashed = dict(row)
            claimed = unhashed.pop("ledger_row_sha256", None)
            if claimed != _canonical_sha256(unhashed):
                raise ValueError(f"invalid Level-A hash: {source_id}")
            if claimed != inclusion["level_a_row_sha256"]:
                raise ValueError(f"inclusion hash mismatch: {source_id}")
            if row.get("run_id") != inclusion["run_id"] or row.get("scenario_instance_id") != inclusion["scenario_instance_id"]:
                raise ValueError(f"inclusion identity mismatch: {source_id}")
            identity = (relative, source_id)
            if identity in seen:
                raise ValueError(f"duplicate inclusion identity: {identity}")
            seen.add(identity)
            selected.append(row)
    return selected


def _catalog_classes(catalog_root: Path, rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """D1B join by exact ID, configuration hash, and source ID only."""
    needed = {str(row["scenario_instance_id"]): (row.get("configuration_hash"), row.get("scenario_source_id")) for row in rows}
    matches: dict[str, list[tuple[dict[str, Any], str]]] = defaultdict(list)
    for path in sorted(catalog_root.rglob("*.jsonl")):
        for candidate in _read_jsonl(path):
            identity = str(candidate.get("scenario_instance_id", ""))
            expected = needed.get(identity)
            if expected is None or candidate.get("approval_state") != "APPROVED":
                continue
            if (candidate.get("configuration_hash"), candidate.get("source_scenario_id")) == expected:
                matches[identity].append((candidate, str(path)))
    result: dict[str, dict[str, Any]] = {}
    for identity, (configuration_hash, source_id) in needed.items():
        choices = matches.get(identity, [])
        semantic = {(row.get("primary_family"), tuple(row.get("subtype_path", [])), tuple(sorted(row.get("challenge_tags", [])))) for row, _ in choices}
        if len(semantic) != 1:
            result[identity] = {"scenario_instance_id": identity, "configuration_hash": configuration_hash,
                                "source_scenario_id": source_id, "primary_family": "UNKNOWN",
                                "subtype_path": "", "challenge_tags": "", "verification_status": "UNMATCHED_OR_CONFLICTING"}
            continue
        family, subtype, tags = next(iter(semantic))
        result[identity] = {"scenario_instance_id": identity, "configuration_hash": configuration_hash,
                            "source_scenario_id": source_id, "primary_family": family,
                            "subtype_path": "|".join(subtype), "challenge_tags": "|".join(tags),
                            "verification_status": "VERIFIED_EXACT_ID_CONFIGURATION_SOURCE"}
    return result


def build_inspection(project_root: Path, inclusion_path: Path, output: Path, catalog_root: Path | None = None,
                     collection_phase: str = "AUTONOMOUS_EXPLORATION") -> dict[str, Any]:
    """Generate phase-separated partial inspection artifacts without modifying source records."""
    root = project_root.resolve()
    inclusions = _read_jsonl(inclusion_path.resolve())
    if not inclusions:
        raise ValueError("empty inclusion manifest")
    rows = _source_rows(root, inclusions)
    if len(rows) != len(inclusions):
        raise ValueError("source resolution count mismatch")
    if {row.get("collection_phase") for row in rows} != {collection_phase}:
        raise ValueError(f"inclusion rows do not all have requested collection phase: {collection_phase}")
    classes = _catalog_classes(catalog_root.resolve(), rows) if catalog_root else {}

    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    runs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        runs[str(row["run_id"])].append(row)

    run_rows: list[dict[str, Any]] = []
    terminal_by_transition = Counter(str(row.get("terminal_reason", "UNKNOWN")) for row in rows)
    run_outcomes = Counter()
    for run_id, run_steps in sorted(runs.items()):
        terminal_values = sorted({str(row.get("terminal_reason")) for row in run_steps if row.get("terminal_reason") not in {None, "NONE"}})
        terminal = terminal_values[0] if len(terminal_values) == 1 else "NOT_OBSERVED_IN_FROZEN_SELECTION"
        run_outcomes[terminal] += 1
        rewards = _finite_numbers(run_steps, "reward_total")
        actor_statuses = sorted({str(row.get("actor_output_status", "NOT_RECORDED")) for row in run_steps})
        run_rows.append({
            "run_id": run_id,
            "scenario_instance_id": run_steps[0].get("scenario_instance_id", "UNKNOWN"),
            "recorded_family_id": run_steps[0].get("scenario_family_id", "UNKNOWN"),
            "verified_primary_family": classes.get(str(run_steps[0]["scenario_instance_id"]), {}).get("primary_family", "UNKNOWN"),
            "transition_count": len(run_steps),
            "terminal_outcome": terminal,
            "reward_sum": sum(rewards) if len(rewards) == len(run_steps) else None,
            "reward_recorded_count": len(rewards),
            "actor_output_statuses": "|".join(actor_statuses),
            "raw_depth_link_status": "EXACT_LINK_PREVIOUSLY_VERIFIED_BY_C6",
            "trajectory_status": "NOT_RECORDED_IN_LEVEL_A",
            "behavior_status": "NOT_RECORDED",
        })

    rewards = _finite_numbers(rows, "reward_total")
    proposals = [row.get("actor_pre_noise_proposal") for row in rows]
    proposal_pairs = [value for value in proposals if isinstance(value, list) and len(value) == 2 and all(isinstance(x, (int, float)) for x in value)]
    actor_status_counts = Counter(str(row.get("actor_output_status", "NOT_RECORDED")) for row in rows)
    inventory = {
        "status": f"PASS_REAL_PARTIAL_C6_{collection_phase}",
        "membership_authority": str(inclusion_path),
        "verified_transition_count": len(rows),
        "verified_run_count": len(runs),
        "verified_scenario_instance_count": len({row.get("scenario_instance_id") for row in rows}),
        "collection_phase": collection_phase,
        "source_hash_validation": "PASS_ALL_INCLUDED_LEVEL_A_ROWS",
        "raw_depth_link_status": "EXACT_LINKS_PREVIOUSLY_VERIFIED_BY_C6",
        "not_observable": ["historical_minibatch_membership", "trajectory_pose", "reviewed_behavior_segments", "training_episode_milestones"],
        "classification": {"status": "PASS_REAL_EXACT_D1B" if classes and all(c["verification_status"].startswith("VERIFIED") for c in classes.values()) else "BLOCKED_CATALOG",
                           "verified_instance_count": sum(c["verification_status"].startswith("VERIFIED") for c in classes.values()),
                           "instance_count": len({row.get("scenario_instance_id") for row in rows})},
        "limits": [
            "Family labels are used only when exact catalog verification succeeded.",
            "This report contains only the exact frozen inclusion set for its declared collection phase.",
            "It excludes all unselected source rows and all other collection phases.",
        ],
    }
    outcomes = {
        "transition_terminal_reasons": dict(sorted(terminal_by_transition.items())),
        "run_terminal_outcomes": dict(sorted(run_outcomes.items())),
        "stored_replay_membership": {"status": "PASS_REAL", "exact_selected_transition_count": len(rows)},
        "sampled_minibatches": {"status": "NOT_OBSERVABLE", "reason": "NO_SAMPLED_UPDATE_LOG"},
    }
    reward_summary = {
        "status": "PASS_REAL_PARTIAL",
        "transition_count": len(rows),
        "reward_recorded_count": len(rewards),
        "reward_missing_count": len(rows) - len(rewards),
        "sum": sum(rewards),
        "mean": fmean(rewards) if rewards else None,
        "minimum": min(rewards) if rewards else None,
        "maximum": max(rewards) if rewards else None,
        "interpretation": "Reward totals are logged transition fields; no policy-quality claim is made.",
    }
    actor_evidence = {
        "status": "PASS_REAL_PARTIAL",
        "actor_output_status_counts": dict(sorted(actor_status_counts.items())),
        "pre_noise_proposal_pair_count": len(proposal_pairs),
        "pre_noise_proposal_missing_count": len(rows) - len(proposal_pairs),
        "proposal_v_mean": fmean([float(pair[0]) for pair in proposal_pairs]) if proposal_pairs else None,
        "proposal_omega_mean": fmean([float(pair[1]) for pair in proposal_pairs]) if proposal_pairs else None,
        "warning": "Actor proposal availability is recorded evidence, not a claim that the actor commanded the robot.",
    }
    _write_json(output / "inventory.json", inventory)
    _write_json(output / "outcomes.json", outcomes)
    _write_json(output / "reward_summary.json", reward_summary)
    _write_json(output / "actor_evidence.json", actor_evidence)
    with (output / "run_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(run_rows[0]))
        writer.writeheader()
        writer.writerows(run_rows)
    if classes:
        with (output / "run_scenario_classes.csv").open("w", newline="", encoding="utf-8") as handle:
            fields = ["run_id", "scenario_instance_id", "configuration_hash", "source_scenario_id", "primary_family", "subtype_path", "challenge_tags", "verification_status"]
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for run in run_rows:
                classification = classes[str(run["scenario_instance_id"])]
                writer.writerow({"run_id": run["run_id"], **classification})
    (output / "inspection_report.md").write_text(
        f"# Partial {collection_phase} C6 inspection\n\n"
        f"This read-only report covers exactly **{len(rows)}** reconciled autonomous transitions across "
        f"**{len(runs)}** runs. It does not inspect any unselected source rows.\n\n"
        f"- Membership source: `{inclusion_path.name}`\n"
        "- Source Level-A hashes: verified for every selected transition\n"
        "- Raw-depth links: exact links were verified by C6; raw-frame rendering is outside this summary\n"
        f"- Family join: {inventory['classification']['status']}\n"
        "- Minibatch exposure and training milestones: not recorded\n",
        encoding="utf-8",
    )
    return inventory


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only D3--D7 inspection of a reconciled autonomous C6 bank")
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--inclusions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--catalog-root", type=Path)
    parser.add_argument("--collection-phase", default="AUTONOMOUS_EXPLORATION")
    args = parser.parse_args()
    print(json.dumps(build_inspection(args.project_root, args.inclusions, args.output, args.catalog_root,
                                      args.collection_phase), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
