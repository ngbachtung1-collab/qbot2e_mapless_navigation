#!/usr/bin/env python3
"""Fail-closed H9 batch materialization from the frozen C6 handoff.

The handoff index deliberately contains only immutable Level-A locators.  The
source Level-A row owns the chronological history snapshots.  This module
resolves those locators, validates the stored SOURCE_TRUE snapshots, and
materializes native TLD3 batches without rewriting or reordering collection
data.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from core.replay_buffer import SOURCE_ORDER, SourceAwareReplay
from core.reward import recorded_threshold_reward


OBSERVATION_DIM = 22
EXPERT_COUNT = 5998
AUTONOMOUS_COUNT = 2968
H9_EXPERT_COUNT = 5910
H9_AUTONOMOUS_COUNT = 2968


class FrozenC6ReplayError(ValueError):
    """The frozen handoff cannot safely provide a native H9 batch."""


@dataclass(frozen=True)
class FrozenTransition:
    transition_id: str
    replay_source: str
    state_sequence: np.ndarray
    next_state_sequence: np.ndarray
    action: np.ndarray
    reward: float
    done: float
    scenario_instance_id: str
    configuration_hash: str
    primary_family: str
    source_level_a_sha256: str


def natural_frozen_source_weights(expert_count: int = H9_EXPERT_COUNT, autonomous_count: int = H9_AUTONOMOUS_COUNT) -> dict[str, float]:
    """Use the source-true H9-eligible composition and no online rows."""
    total = expert_count + autonomous_count
    return {
        "EXPERT": expert_count / total,
        "FREE_EXPLORE": autonomous_count / total,
        "ONLINE_TRAINING": 0.0,
    }


def natural_frozen_sampler_config(expert_count: int = H9_EXPERT_COUNT, autonomous_count: int = H9_AUTONOMOUS_COUNT) -> dict[str, Any]:
    return {
        "replacement": True,
        "on_missing_stratum": "FAIL_CLOSED",
        "source_weights": natural_frozen_source_weights(expert_count, autonomous_count),
    }


def _read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    try:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise FrozenC6ReplayError(f"{path}:{line_number} is not a JSON object")
                yield value
    except OSError as exc:
        raise FrozenC6ReplayError(f"cannot read {path}: {exc}") from exc


def _array(value: Any, *, shape: tuple[int, ...], field: str, transition_id: str) -> np.ndarray:
    try:
        result = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise FrozenC6ReplayError(f"{transition_id}: invalid {field}") from exc
    if result.shape != shape or not np.isfinite(result).all():
        raise FrozenC6ReplayError(
            f"{transition_id}: {field} must be finite with shape {shape}, got {result.shape}"
        )
    return result


def _certified_training_scenarios(root: Path, scenario_ids: set[str]) -> dict[str, dict[str, str]]:
    """Resolve historical source IDs to approved TRAIN_POOL rows and certified worlds."""
    scenario_root = root / "dataset" / "scenario_design"
    approved: dict[str, set[tuple[str, str]]] = {sid: set() for sid in scenario_ids}
    holdout: set[str] = set()
    for path in scenario_root.rglob("*.jsonl"):
        try:
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    try:
                        row = json.loads(line)
                    except (ValueError, TypeError):
                        continue
                    if not isinstance(row, dict):
                        continue
                    sid = row.get("scenario_instance_id")
                    if sid not in approved or row.get("approval_state") != "APPROVED" or row.get("reviewer_status") != "APPROVED":
                        continue
                    if row.get("partition") == "TRAIN_POOL":
                        conf, family = row.get("configuration_hash"), row.get("primary_family")
                        if isinstance(conf, str) and conf and isinstance(family, str) and family:
                            approved[sid].add((conf, family))
                    elif row.get("partition") in {"WITHIN_FAMILY_HOLDOUT", "STRUCTURAL_HOLDOUT", "STRESS_EVAL"}:
                        holdout.add(sid)
        except OSError:
            continue
    certificates: dict[str, set[str]] = {sid: set() for sid in scenario_ids}
    for path in scenario_root.rglob("materialization_index.json"):
        try:
            index = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for entry in index.get("entries", []):
            sid = entry.get("scenario_instance_id")
            if sid not in certificates or entry.get("status") != "GAZEBO_CERTIFIED":
                continue
            manifest_text, expected_hash = entry.get("manifest_path"), entry.get("generated_world_sha256")
            if not isinstance(manifest_text, str) or not isinstance(expected_hash, str):
                continue
            world = Path(manifest_text).expanduser().resolve().parent / "world.sdf"
            try:
                actual_hash = hashlib.sha256(world.read_bytes()).hexdigest()
            except OSError:
                continue
            if actual_hash == expected_hash:
                certificates[sid].add(str(entry.get("configuration_hash", "")))
    result = {}
    for sid in sorted(scenario_ids):
        if sid in holdout or len(approved[sid]) != 1:
            raise FrozenC6ReplayError(f"source scenario lacks unique approved TRAIN_POOL identity: {sid}")
        conf, family = next(iter(approved[sid]))
        if conf not in certificates[sid]:
            raise FrozenC6ReplayError(f"source scenario lacks a verified certified world: {sid}")
        result[sid] = {"configuration_hash": conf, "primary_family": family, "partition": "TRAIN_POOL"}
    return result


class FrozenC6H9Replay:
    """Immutable C6 source records exposed through deterministic replay draws."""

    def __init__(
        self,
        entries: dict[str, FrozenTransition],
        snapshot_id: str,
        h9_exclusions: Counter[str],
    ) -> None:
        if not entries:
            raise FrozenC6ReplayError("frozen C6 replay is empty")
        self._entries = dict(entries)
        counts = Counter(item.replay_source for item in entries.values())
        self.sampler_config = natural_frozen_sampler_config(counts["EXPERT"], counts["FREE_EXPLORE"])
        self.h9_exclusions = dict(h9_exclusions)
        source_entries = [
            {
                "transition_id": item.transition_id,
                "replay_source": item.replay_source,
                "partition": "TRAIN_POOL",
                "history_status": "SOURCE_TRUE",
                "scenario_instance_id": item.scenario_instance_id,
                "configuration_hash": item.configuration_hash,
                "primary_family": item.primary_family,
                "source_level_a_sha256": item.source_level_a_sha256,
            }
            for item in self._entries.values()
        ]
        self.snapshot_id = snapshot_id
        self.selector = SourceAwareReplay(source_entries, snapshot_id)

    @classmethod
    def from_handoff(
        cls,
        *,
        project_root: Path,
        exact_inclusion_path: Path,
        derived_reward_path: Path,
        history_length: int = 9,
        reward_version: str = "SIMPLE_STATIC_V1",
    ) -> "FrozenC6H9Replay":
        if history_length != 9:
            raise FrozenC6ReplayError("this frozen materializer is H9-only")
        root = project_root.resolve()
        index = exact_inclusion_path.resolve()
        if not index.is_file():
            raise FrozenC6ReplayError(f"missing exact inclusion index: {index}")
        reward_path = derived_reward_path.resolve()
        if not reward_path.is_file():
            raise FrozenC6ReplayError(f"missing derived rewards: {reward_path}")
        schemas = {"SIMPLE_STATIC_V1": "c6-simple-static-reward-derived-1.0",
                   "sim09_threshold_laser_v2": "c6-threshold-laser-reward-derived-1.0",
                   "sim09_threshold_laser_v3": "c6-threshold-laser-reward-derived-1.0",
                   "sim09_threshold_laser_v4": "c6-threshold-laser-reward-derived-1.0",
                   "sim09_threshold_laser_v5": "c6-threshold-laser-reward-derived-1.0",
                   "sim09_threshold_laser_v6": "c6-threshold-laser-reward-derived-1.0",
                   "sim09_threshold_laser_v7": "c6-threshold-laser-reward-derived-1.0",
                   "sim09_threshold_laser_v8": "c6-threshold-laser-reward-derived-1.0",
                   "sim09_threshold_laser_v9": "c6-threshold-laser-reward-derived-1.0", "sim09_threshold_laser_v10": "c6-threshold-laser-reward-derived-1.0", "sim09_threshold_laser_v11": "c6-threshold-laser-reward-derived-1.0"}
        if reward_version not in schemas:
            raise FrozenC6ReplayError(f"unsupported frozen reward version: {reward_version}")
        manifest_path = index.parent / "handoff_manifest.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
        if reward_version in {"sim09_threshold_laser_v2", "sim09_threshold_laser_v3", "sim09_threshold_laser_v4", "sim09_threshold_laser_v5", "sim09_threshold_laser_v6", "sim09_threshold_laser_v7", "sim09_threshold_laser_v8", "sim09_threshold_laser_v9", "sim09_threshold_laser_v10", "sim09_threshold_laser_v11"}:
            threshold, penalty = ({"sim09_threshold_laser_v2": (0.30, 1.0), "sim09_threshold_laser_v3": (0.40, 5.0), "sim09_threshold_laser_v4": (0.30, 3.0), "sim09_threshold_laser_v5": (0.30, 0.5), "sim09_threshold_laser_v6": (0.30, 0.25), "sim09_threshold_laser_v7": (0.40, 0.5), "sim09_threshold_laser_v8": (0.40, 0.5), "sim09_threshold_laser_v9": (0.30, 0.2), "sim09_threshold_laser_v10": (0.40, 0.2), "sim09_threshold_laser_v11": (0.40, 0.2)}[reward_version])
            if (manifest.get("status") != "FROZEN_THRESHOLD_LASER_MEMBERSHIP_VERIFIED"
                    or manifest.get("reward_version") != reward_version
                    or manifest.get("laser_threshold_m") != threshold
                    or (reward_version in {"sim09_threshold_laser_v3", "sim09_threshold_laser_v4", "sim09_threshold_laser_v5", "sim09_threshold_laser_v6", "sim09_threshold_laser_v7", "sim09_threshold_laser_v8", "sim09_threshold_laser_v9", "sim09_threshold_laser_v10", "sim09_threshold_laser_v11"} and manifest.get("laser_maximum_penalty") != penalty)):
                raise FrozenC6ReplayError("threshold-laser replay requires a matching verified reward handoff")
            for path, key in ((index, "exact_inclusion_sha256"), (reward_path, "reward_relabel_sha256")):
                if hashlib.sha256(path.read_bytes()).hexdigest() != manifest.get(key):
                    raise FrozenC6ReplayError(f"frozen handoff hash mismatch: {path}")

        references = list(_read_jsonl(index))
        scenario_ids = {ref.get("scenario_instance_id") for ref in references}
        if not scenario_ids or not all(isinstance(sid, str) and sid for sid in scenario_ids):
            raise FrozenC6ReplayError("frozen C6 reference lacks scenario identity")
        certified_scenarios = _certified_training_scenarios(root, scenario_ids)

        # Relabels are deliberately external to immutable Level-A collection
        # rows.  A keyed, complete join prevents an old reward or terminal mask
        # from silently entering the optimizer.
        derived: dict[tuple[str, str], dict[str, Any]] = {}
        for label in _read_jsonl(reward_path):
            if label.get("schema_version") != schemas[reward_version]:
                raise FrozenC6ReplayError(f"derived reward schema does not match {reward_version}")
            if label.get("reward_version") != reward_version:
                raise FrozenC6ReplayError(f"derived reward version does not match {reward_version}")
            key = (label.get("source_level_a_path"), label.get("source_ledger_row_id"))
            if not all(isinstance(value, str) and value for value in key):
                raise FrozenC6ReplayError("derived reward lacks immutable Level-A identity")
            if key in derived:
                raise FrozenC6ReplayError(f"duplicate derived reward identity: {key}")
            reward = label.get("new_training_reward")
            done = label.get("td3_bootstrap_terminal")
            if not isinstance(reward, (int, float)) or not np.isfinite(reward):
                raise FrozenC6ReplayError(f"{key}: invalid derived training reward")
            if not isinstance(done, bool):
                raise FrozenC6ReplayError(f"{key}: derived TD3 terminal mask must be boolean")
            derived[key] = label

        source_rows: dict[Path, dict[str, dict[str, Any]]] = {}
        entries: dict[str, FrozenTransition] = {}
        origin_counts: Counter[str] = Counter()
        h9_eligible_counts: Counter[str] = Counter()
        h9_exclusions: Counter[str] = Counter()
        for ref in references:
            origin = ref.get("origin")
            replay_source = {
                "EXPERT_KEYBOARD": "EXPERT",
                "AUTONOMOUS_EXPLORATION": "FREE_EXPLORE",
            }.get(origin)
            if replay_source is None:
                raise FrozenC6ReplayError(f"unsupported C6 origin: {origin!r}")
            rel_path = ref.get("source_level_a_path")
            ledger_id = ref.get("source_ledger_row_id")
            claimed_sha = ref.get("level_a_row_sha256")
            if not isinstance(rel_path, str) or not isinstance(ledger_id, str) or not isinstance(claimed_sha, str):
                raise FrozenC6ReplayError("C6 inclusion reference lacks immutable Level-A identity")
            label_key = (rel_path, ledger_id)
            label = derived.pop(label_key, None)
            if label is None:
                raise FrozenC6ReplayError(f"missing derived SIMPLE_STATIC_V1 reward: {label_key}")
            if label.get("source_level_a_sha256") != claimed_sha:
                raise FrozenC6ReplayError(f"derived reward hash mismatch: {label_key}")
            source_path = (root / rel_path).resolve()
            # A recorder session label can be reused in a different retained
            # source file.  C6 identity is therefore (source path, row ID),
            # never the bare recorder row ID alone.
            transition_id = f"{rel_path}::{ledger_id}"
            if root not in source_path.parents:
                raise FrozenC6ReplayError(f"source path escapes project root: {rel_path}")
            if source_path not in source_rows:
                source_rows[source_path] = {
                    str(row.get("ledger_row_id")): row for row in _read_jsonl(source_path)
                }
            row = source_rows[source_path].get(ledger_id)
            if row is None:
                raise FrozenC6ReplayError(f"missing source Level-A row: {ledger_id}")
            if row.get("ledger_row_sha256") != claimed_sha:
                raise FrozenC6ReplayError(f"Level-A hash mismatch: {ledger_id}")
            hash_input = dict(row)
            hash_input.pop("ledger_row_sha256", None)
            actual_sha = hashlib.sha256(json.dumps(hash_input, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
            if actual_sha != claimed_sha:
                raise FrozenC6ReplayError(f"Level-A contents do not match stored hash: {ledger_id}")
            if reward_version in {"sim09_threshold_laser_v2", "sim09_threshold_laser_v3", "sim09_threshold_laser_v4", "sim09_threshold_laser_v5", "sim09_threshold_laser_v6", "sim09_threshold_laser_v7", "sim09_threshold_laser_v8", "sim09_threshold_laser_v9", "sim09_threshold_laser_v10", "sim09_threshold_laser_v11"}:
                components = row.get("reward_components") or {}
                distance = components.get("laser_minimum_range_m")
                if (components.get("laser_valid") is not True or not isinstance(distance, (int, float))
                        or not np.isfinite(distance) or distance <= 0
                        or label.get("laser_threshold_m") != threshold
                        or (reward_version in {"sim09_threshold_laser_v3", "sim09_threshold_laser_v4", "sim09_threshold_laser_v5", "sim09_threshold_laser_v6", "sim09_threshold_laser_v7", "sim09_threshold_laser_v8", "sim09_threshold_laser_v9", "sim09_threshold_laser_v10", "sim09_threshold_laser_v11"} and label.get("laser_maximum_penalty") != penalty)
                        or label.get("laser_minimum_range_m") != distance):
                    raise FrozenC6ReplayError(f"{ledger_id}: invalid threshold-laser source or label")
                try:
                    _, expected_reward = recorded_threshold_reward(
                        goal=float(components["goal"]), collision=float(components["collision"]),
                        progress=float(components["progress"]), distance=distance,
                        threshold=threshold, penalty=penalty, reward_version=reward_version,
                        terminal_reason=row.get("terminal_reason"))
                except (KeyError, TypeError, ValueError) as exc:
                    raise FrozenC6ReplayError(f"{ledger_id}: missing reward component") from exc
                if (not np.isfinite(expected_reward)
                        or not np.isclose(label["new_training_reward"], expected_reward, rtol=0, atol=1e-8)
                        or label["td3_bootstrap_terminal"] != bool(row.get("terminated"))):
                    raise FrozenC6ReplayError(f"{ledger_id}: threshold-laser reward or terminal mismatch")
            scenario_id = ref["scenario_instance_id"]
            authority = certified_scenarios[scenario_id]
            if (row.get("scenario_instance_id") != scenario_id
                    or row.get("configuration_hash") != authority["configuration_hash"]
                    or row.get("scenario_family_id") != authority["primary_family"]):
                raise FrozenC6ReplayError(f"source scenario provenance mismatch: {ledger_id}")
            history = row.get("history_source_ref")
            if not isinstance(history, dict) or history.get("status") != "SOURCE_TRUE":
                raise FrozenC6ReplayError(f"{ledger_id}: SOURCE_TRUE history is required")
            state_all = history.get("history_t_observations")
            next_all = history.get("history_tp1_observations")
            if not isinstance(state_all, list) or not isinstance(next_all, list):
                raise FrozenC6ReplayError(f"{ledger_id}: stored history arrays are required")
            if len(state_all) < history_length or len(next_all) < history_length:
                # Native OnlineSequenceReplayBuffer excludes the same early
                # post-reset rows: it never invents padding before a complete
                # contiguous H9 window exists.
                h9_exclusions[origin] += 1
                origin_counts[origin] += 1
                continue
            state = _array(state_all[-history_length:], shape=(history_length, OBSERVATION_DIM), field="history_t", transition_id=ledger_id)
            next_state = _array(next_all[-history_length:], shape=(history_length, OBSERVATION_DIM), field="history_tp1", transition_id=ledger_id)
            observation_t = _array(row.get("observation_t"), shape=(OBSERVATION_DIM,), field="observation_t", transition_id=ledger_id)
            observation_tp1 = _array(row.get("observation_tp1"), shape=(OBSERVATION_DIM,), field="observation_tp1", transition_id=ledger_id)
            if not np.array_equal(state[-1], observation_t) or not np.array_equal(next_state[-1], observation_tp1):
                raise FrozenC6ReplayError(f"{ledger_id}: stored history endpoint does not match Level-A observation")
            action = _array(row.get("normalized_action_executed"), shape=(2,), field="normalized_action_executed", transition_id=ledger_id)
            reward = label["new_training_reward"]
            done = label["td3_bootstrap_terminal"]
            if transition_id in entries:
                raise FrozenC6ReplayError(f"duplicate frozen transition ID: {transition_id}")
            entries[transition_id] = FrozenTransition(
                transition_id=transition_id,
                replay_source=replay_source,
                state_sequence=state,
                next_state_sequence=next_state,
                action=action,
                reward=float(reward),
                done=float(done),
                scenario_instance_id=scenario_id,
                configuration_hash=authority["configuration_hash"],
                primary_family=authority["primary_family"],
                source_level_a_sha256=claimed_sha,
            )
            origin_counts[origin] += 1
            h9_eligible_counts[origin] += 1
        if derived:
            raise FrozenC6ReplayError(
                f"derived reward file contains {len(derived)} labels absent from the C6 inclusion index"
            )
        expected_counts = Counter({"EXPERT_KEYBOARD": EXPERT_COUNT, "AUTONOMOUS_EXPLORATION": AUTONOMOUS_COUNT})
        expected_h9 = Counter({"EXPERT_KEYBOARD": H9_EXPERT_COUNT, "AUTONOMOUS_EXPLORATION": H9_AUTONOMOUS_COUNT})
        if manifest.get("status") in {"FROZEN_COMBINED_MEMBERSHIP_VERIFIED",
                                      "FROZEN_THRESHOLD_LASER_MEMBERSHIP_VERIFIED"}:
            for path, key in ((index, "exact_inclusion_sha256"), (reward_path, "reward_relabel_sha256")):
                if hashlib.sha256(path.read_bytes()).hexdigest() != manifest.get(key):
                    raise FrozenC6ReplayError(f"frozen handoff hash mismatch: {path}")
            expected_counts = Counter({"EXPERT_KEYBOARD": manifest["combined_expert"], "AUTONOMOUS_EXPLORATION": manifest["autonomous"]})
            expected_h9 = Counter({"EXPERT_KEYBOARD": manifest["h9_eligible"]["expert"], "AUTONOMOUS_EXPLORATION": manifest["h9_eligible"]["autonomous"]})
        if origin_counts != expected_counts:
            raise FrozenC6ReplayError(f"unexpected frozen C6 bank counts: {dict(origin_counts)}")
        if h9_eligible_counts != expected_h9:
            raise FrozenC6ReplayError(
                f"unexpected source-true H9 eligibility counts: {dict(h9_eligible_counts)}"
            )
        return cls(
            entries,
            snapshot_id=f"C6_H9_{reward_version}:{index.name}:{reward_path.name}",
            h9_exclusions=h9_exclusions,
        )

    def materialize(self, transition_ids: tuple[str, ...]) -> dict[str, np.ndarray]:
        if not transition_ids:
            raise FrozenC6ReplayError("cannot materialize an empty batch")
        try:
            selected = [self._entries[item] for item in transition_ids]
        except KeyError as exc:
            raise FrozenC6ReplayError(f"unknown frozen transition: {exc.args[0]}") from exc
        return {
            "state_sequence": np.stack([item.state_sequence for item in selected]),
            "next_state_sequence": np.stack([item.next_state_sequence for item in selected]),
            "current_state": np.stack([item.state_sequence[-1] for item in selected]),
            "action": np.stack([item.action for item in selected]),
            "reward": np.asarray([[item.reward] for item in selected], dtype=np.float32),
            "done": np.asarray([[item.done] for item in selected], dtype=np.float32),
        }
