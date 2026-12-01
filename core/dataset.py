"""Append-only Level-A JSONL ledger primitives for the unified dataset pipeline."""

from __future__ import annotations

import collections
import hashlib
import shutil
import tempfile
import json
import sys
import os
import zlib
from pathlib import Path
from core import project_root
from typing import Any, Iterable

from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class FilterConfig:
    enabled: bool = False
    feature_epsilon: float | None = None
    action_epsilon: float | None = None
    reward_epsilon: float | None = None
    maximum_skipped_steps: int | None = None
    version: str = "UNAPPROVED"


@dataclass(frozen=True)
class FilterDecision:
    accepted: bool
    reason: str
    metrics: dict[str, float]


PROTECTED_TERMINALS = {"GOAL", "COLLISION", "TIMEOUT", "OTHER"}


def decide_replay_eligibility(candidate: dict[str, Any], reference: dict[str, Any] | None, config: FilterConfig) -> FilterDecision:
    """Decide Level-B eligibility without modifying Level-A chronology."""
    if not config.enabled:
        return FilterDecision(True, "FILTER_DISABLED", {})
    if None in (config.feature_epsilon, config.action_epsilon, config.reward_epsilon, config.maximum_skipped_steps):
        return FilterDecision(True, "INSUFFICIENT_EVIDENCE_TO_DROP", {})
    if reference is None:
        return FilterDecision(True, "FIRST_ACCEPTED_STEP", {})
    if candidate.get("terminated") or candidate.get("truncated") or candidate.get("terminal_reason") in PROTECTED_TERMINALS:
        return FilterDecision(True, "PROTECTED_TERMINAL", {})
    if candidate.get("near_collision") or candidate.get("safety_event"):
        return FilterDecision(True, "PROTECTED_SAFETY_EVENT", {})
    if candidate.get("key_boundary") or candidate.get("actuator_change") or candidate.get("steering_reversal"):
        return FilterDecision(True, "PROTECTED_CONTROL_EVENT", {})
    identity = ("run_id", "episode_id", "scenario_instance_id", "collection_phase", "control_mode")
    if any(candidate.get(field) != reference.get(field) for field in identity):
        return FilterDecision(True, "SOURCE_CONTEXT_CHANGED", {})
    try:
        observation = np.asarray(candidate["observation_t"], dtype=np.float64)
        observation_ref = np.asarray(reference["observation_t"], dtype=np.float64)
        action = np.asarray(candidate["normalized_action_executed"], dtype=np.float64)
        action_ref = np.asarray(reference["normalized_action_executed"], dtype=np.float64)
        reward = float(candidate["reward_total"])
        reward_ref = float(reference["reward_total"])
    except (KeyError, TypeError, ValueError):
        return FilterDecision(True, "INSUFFICIENT_EVIDENCE_TO_DROP", {})
    if observation.shape != observation_ref.shape or action.shape != action_ref.shape or observation.size == 0 or action.size == 0:
        return FilterDecision(True, "INSUFFICIENT_EVIDENCE_TO_DROP", {})
    if not all(np.isfinite(value).all() for value in (observation, observation_ref, action, action_ref)) or not np.isfinite([reward, reward_ref]).all():
        return FilterDecision(True, "INSUFFICIENT_EVIDENCE_TO_DROP", {})
    skipped = int(candidate["step_id"]) - int(reference["step_id"]) - 1
    metrics = {
        "feature_delta_max": float(np.max(np.abs(observation - observation_ref))),
        "action_delta_max": float(np.max(np.abs(action - action_ref))),
        "reward_delta": abs(reward - reward_ref),
        "skipped_steps": float(skipped),
    }
    if skipped >= int(config.maximum_skipped_steps):
        return FilterDecision(True, "HEARTBEAT_RETAIN", metrics)
    near_duplicate = (
        metrics["feature_delta_max"] < float(config.feature_epsilon)
        and metrics["action_delta_max"] < float(config.action_epsilon)
        and metrics["reward_delta"] < float(config.reward_epsilon)
    )
    return FilterDecision(not near_duplicate, "NEAR_DUPLICATE" if near_duplicate else "SIGNIFICANT_CHANGE", metrics)


EXPLORATION_PHASES = {"EXPERT_KEYBOARD", "AUTONOMOUS_EXPLORATION"}


TERMINAL_REASONS = {"GOAL", "COLLISION", "TIMEOUT", "OTHER", "NONE"}


ACTOR_STATUSES = {
    "LIVE_ACTOR_PRE_NOISE",
    "SHADOW_FROZEN_ACTOR",
    "ACTOR_NOT_AVAILABLE",
}


@dataclass(frozen=True)
class ContractViolation:
    code: str
    detail: str


def validate_atomic_step(row: dict[str, Any], observation_dim: int = 22, action_dim: int = 2) -> list[ContractViolation]:
    """Return C1 violations without coercing absent source values to defaults."""
    violations: list[ContractViolation] = []
    required = {
        "run_id", "episode_id", "scenario_instance_id", "step_id", "collection_phase",
        "control_tick_start_ns", "control_tick_end_ns", "observation_t", "observation_tp1",
        "normalized_action_executed", "reward_total", "terminated", "truncated", "terminal_reason",
        "keyboard_pressed", "actor_output_status",
    }
    for field in sorted(required - row.keys()):
        violations.append(ContractViolation("MISSING_FIELD", field))
    if violations:
        return violations
    if row["collection_phase"] not in EXPLORATION_PHASES:
        violations.append(ContractViolation("INVALID_PHASE", str(row["collection_phase"])))
    if row["terminal_reason"] not in TERMINAL_REASONS:
        violations.append(ContractViolation("INVALID_TERMINAL_REASON", str(row["terminal_reason"])))
    if row["actor_output_status"] not in ACTOR_STATUSES:
        violations.append(ContractViolation("INVALID_ACTOR_STATUS", str(row["actor_output_status"])))
    if len(row["observation_t"]) != observation_dim or len(row["observation_tp1"]) != observation_dim:
        violations.append(ContractViolation("OBSERVATION_SHAPE", f"expected {observation_dim}"))
    if len(row["normalized_action_executed"]) != action_dim:
        violations.append(ContractViolation("ACTION_SHAPE", f"expected {action_dim}"))
    if row["control_tick_end_ns"] <= row["control_tick_start_ns"]:
        violations.append(ContractViolation("NONPOSITIVE_CONTROL_INTERVAL", "end must exceed start"))
    if row["collection_phase"] == "EXPERT_KEYBOARD" and not row["keyboard_pressed"]:
        violations.append(ContractViolation("EXPERT_WITHOUT_HELD_KEY", "new expert rows require a held valid key"))
    if row["actor_output_status"] == "ACTOR_NOT_AVAILABLE" and not row.get("actor_missing_reason"):
        violations.append(ContractViolation("ACTOR_MISSING_REASON_REQUIRED", "missing actor requires a precise reason"))
    return violations


def validate_episode_order(rows: list[dict[str, Any]]) -> list[ContractViolation]:
    """Validate chronological C1 adjacency without bridging episode or mode changes."""
    violations: list[ContractViolation] = []
    previous: dict[str, Any] | None = None
    for row in rows:
        violations.extend(validate_atomic_step(row))
        if previous is not None:
            if (row["run_id"], row["episode_id"]) == (previous["run_id"], previous["episode_id"]):
                if row["step_id"] != previous["step_id"] + 1:
                    violations.append(ContractViolation("NONCONSECUTIVE_STEP", f"{previous['step_id']}->{row['step_id']}"))
                if row["control_tick_start_ns"] < previous["control_tick_end_ns"]:
                    violations.append(ContractViolation("NONMONOTONE_CLOCK", "overlapping control intervals"))
        previous = row
    return violations


def history_reference_status(reference: Any) -> str:
    if not isinstance(reference, dict) or reference.get("status") != "SOURCE_TRUE":
        return "INSUFFICIENT_HISTORY_CONTEXT"
    maximum = reference.get("maximum_history_length")
    t_stamps = reference.get("history_t_observation_stamps_ns")
    tp1_stamps = reference.get("history_tp1_observation_stamps_ns")
    if isinstance(maximum, int) and maximum > 0 and isinstance(t_stamps, list) and isinstance(tp1_stamps, list):
        t_observations = reference.get("history_t_observations")
        tp1_observations = reference.get("history_tp1_observations")
        t_depth = reference.get("history_t_raw_depth_frame_ids")
        tp1_depth = reference.get("history_tp1_raw_depth_frame_ids")
        sequences = (t_stamps, tp1_stamps)
        if not all(sequence and len(sequence) <= maximum for sequence in sequences):
            return "INSUFFICIENT_HISTORY_CONTEXT"
        if not all(all(isinstance(value, int) for value in sequence) for sequence in sequences):
            return "INSUFFICIENT_HISTORY_CONTEXT"
        if not all(sequence == sorted(set(sequence)) for sequence in sequences):
            return "INSUFFICIENT_HISTORY_CONTEXT"
        if t_stamps[-1] >= tp1_stamps[-1]:
            return "INSUFFICIENT_HISTORY_CONTEXT"
        if not all(isinstance(values, list) and len(values) == len(stamps) for values, stamps in (
            (t_observations, t_stamps), (tp1_observations, tp1_stamps),
            (t_depth, t_stamps), (tp1_depth, tp1_stamps),
        )):
            return "INSUFFICIENT_HISTORY_CONTEXT"
        if not all(isinstance(vector, list) and len(vector) == 22
                   for vector in t_observations + tp1_observations):
            return "INSUFFICIENT_HISTORY_CONTEXT"
        if not all(isinstance(frame, str) and frame for frame in t_depth + tp1_depth):
            return "INSUFFICIENT_HISTORY_CONTEXT"
        return "SOURCE_TRUE"
    length = reference.get("history_length")
    current, following = reference.get("history_t_step_ids"), reference.get("history_tp1_step_ids")
    if not isinstance(length, int) or length <= 0 or not isinstance(current, list) or not isinstance(following, list):
        return "INSUFFICIENT_HISTORY_CONTEXT"
    if len(current) != length or len(following) != length or not all(isinstance(v, int) for v in current + following):
        return "INSUFFICIENT_HISTORY_CONTEXT"
    return "SOURCE_TRUE"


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


class CollectionRowError(ValueError):
    """A source row cannot be made into an immutable collection record."""


class UnifiedCollectionStore:
    """Append validated Level-A rows and hash-bound, filter-audited Level-B refs."""

    def __init__(self, root: Path, filter_config: FilterConfig | None = None) -> None:
        self.root = root.expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.level_a = AppendOnlyLedger(self.root / "level_a.jsonl")
        self.level_b = AppendOnlyLedger(self.root / "level_b.jsonl")
        self.filter_decisions = AppendOnlyLedger(self.root / "filter_decisions.jsonl")
        self.filter_config = filter_config or FilterConfig()
        self._last_accepted: dict[tuple[str, int], dict[str, Any]] = {}

    def append(self, source_row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        """Validate and persist one true control-step plus its replay decision.

        The resulting Level-B entry holds references only: it never duplicates
        transition vectors or history payloads from Level A.
        """
        row = dict(source_row)
        violations = validate_atomic_step(row)
        if violations:
            text = ", ".join(f"{v.code}:{v.detail}" for v in violations)
            raise CollectionRowError(text)
        if not isinstance(row.get("scenario_instance_id"), str) or not row["scenario_instance_id"]:
            raise CollectionRowError("scenario_instance_id must be a resolved nonempty string")
        if row.get("collection_phase") not in {"EXPERT_KEYBOARD", "AUTONOMOUS_EXPLORATION"}:
            raise CollectionRowError("collection phase is not collection-eligible")
        if row["collection_phase"] == "EXPERT_KEYBOARD" and not row.get("key_event_id"):
            raise CollectionRowError("expert row requires key_event_id")
        if row.get("control_tick_start_ns") is None:
            raise CollectionRowError("control_tick_start_ns is required")

        level_a = self.level_a.append(row)
        key = (str(level_a["run_id"]), int(level_a["episode_id"]))
        reference = self._last_accepted.get(key)
        decision = decide_replay_eligibility(level_a, reference, self.filter_config)
        decision_row = self.filter_decisions.append({
            "schema_version": "unified-filter-decision-1.0",
            "ledger_row_id": f"{level_a['ledger_row_id']}:filter",
            "source_ledger_row_id": level_a["ledger_row_id"],
            "source_ledger_row_sha256": level_a["ledger_row_sha256"],
            "accepted": decision.accepted,
            "reason": decision.reason,
            "metrics": decision.metrics,
            "filter_config_version": self.filter_config.version,
        })
        level_b = self.level_b.append({
            "schema_version": "unified-level-b-1.0",
            "ledger_row_id": f"{level_a['ledger_row_id']}:replay",
            "transition_id": f"{level_a['ledger_row_id']}:transition",
            "source_ledger_row_id": level_a["ledger_row_id"],
            "level_a_row_sha256": level_a["ledger_row_sha256"],
            "run_id": level_a["run_id"],
            "episode_id": level_a["episode_id"],
            "step_id": level_a["step_id"],
            "scenario_instance_id": level_a["scenario_instance_id"],
            "scenario_family_id": level_a.get("scenario_family_id"),
            "configuration_hash": level_a.get("configuration_hash"),
            "origin": level_a["collection_phase"],
            "replay_eligible": decision.accepted,
            "accepted": decision.accepted,
            "decision_reason": decision.reason,
            "filter_decision_row_sha256": decision_row["ledger_row_sha256"],
            "history_source_ref": level_a.get("history_source_ref"),
            "history_reconstruction_status": history_reference_status(level_a.get("history_source_ref")),
        })
        if decision.accepted:
            self._last_accepted[key] = level_a
        return level_a, level_b


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def frame_id(stamp_ns: int, payload: bytes, source_epoch_id: str = "default") -> str:
    prefix = "depth" if source_epoch_id == "default" else f"depth-{source_epoch_id}"
    return f"{prefix}-{stamp_ns}-{sha256(payload)[:16]}"


def read_depth_payload(record: dict[str, Any]) -> bytes:
    """Return and verify the original sensor bytes from old or compressed stores."""
    path = Path(str(record.get("payload_path", ""))).expanduser().resolve()
    stored = path.read_bytes()
    stored_digest = record.get("stored_payload_sha256")
    if stored_digest is not None and sha256(stored) != stored_digest:
        raise ValueError("stored raw-depth payload hash mismatch")
    compression = str(record.get("payload_compression", "NONE")).upper()
    if compression == "NONE":
        payload = stored
    elif compression == "ZLIB":
        payload = zlib.decompress(stored)
    else:
        raise ValueError(f"unsupported raw-depth payload compression: {compression}")
    if sha256(payload) != record.get("payload_sha256"):
        raise ValueError("raw-depth payload hash mismatch")
    expected = record.get("payload_uncompressed_bytes")
    if expected is not None and len(payload) != int(expected):
        raise ValueError("raw-depth uncompressed byte count mismatch")
    return payload


class JsonlSink:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, row: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            handle.flush()


class RawDepthStore:
    """Persist original frame payloads and bind observations by exact source time."""

    def __init__(self, root: Path) -> None:
        self.root = root.expanduser().resolve()
        self.frames_dir = self.root / "raw_depth"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.frames = JsonlSink(self.root / "depth_frames.jsonl")
        self.observations = JsonlSink(self.root / "observations.jsonl")
        self._by_stamp_ns: dict[tuple[str, int], str] = {}
        self._pending_observations: dict[tuple[str, int], list[dict[str, Any]]] = {}

    def add_frame(self, *, stamp_ns: int, encoding: str, height: int, width: int,
                  step_bytes: int, frame_id_text: str, payload: bytes,
                  source_epoch_id: str = "default",
                  is_bigendian: int | None = None) -> dict[str, Any]:
        if stamp_ns < 0 or not encoding or height <= 0 or width <= 0 or step_bytes <= 0:
            raise ValueError("invalid raw depth metadata")
        if not isinstance(source_epoch_id, str) or not source_epoch_id or not source_epoch_id.replace("_", "").replace("-", "").isalnum():
            raise ValueError("source_epoch_id must be a safe nonempty identifier")
        key = (source_epoch_id, stamp_ns)
        payload_digest = sha256(payload)
        identifier = frame_id(stamp_ns, payload, source_epoch_id)
        existing = self._by_stamp_ns.get(key)
        if existing is not None and existing != identifier:
            raise ValueError(
                f"ambiguous raw depth payloads share source timestamp {stamp_ns}"
            )
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        # Frames retain timestamp-specific identities, while identical immutable
        # byte payloads share one content-addressed file.  This avoids blocking
        # the sensor callback by rewriting an unchanged 1.2 MB image at 30 Hz.
        compressed = zlib.compress(payload, level=1)
        destination = self.frames_dir / f"payload-{payload_digest}.bin.zlib"
        if not destination.exists():
            temporary = destination.with_suffix(".part")
            temporary.write_bytes(compressed)
            os.replace(temporary, destination)
        record = {
            "raw_depth_frame_id": identifier,
            "sensor_timestamp_ns": stamp_ns,
            "source_epoch_id": source_epoch_id,
            "clock_domain": "ROS_HEADER",
            "encoding": encoding,
            "height": height,
            "width": width,
            "step_bytes": step_bytes,
            "is_bigendian": is_bigendian,
            "frame_id": frame_id_text,
            "payload_sha256": payload_digest,
            "payload_compression": "ZLIB",
            "payload_uncompressed_bytes": len(payload),
            "stored_payload_sha256": sha256(compressed),
            "stored_payload_bytes": len(compressed),
            "payload_path": str(destination),
        }
        self.frames.append(record)
        self._by_stamp_ns[key] = identifier
        for pending in self._pending_observations.pop(key, []):
            pending["raw_depth_frame_id"] = identifier
            pending["depth_binding_status"] = "MATCHED_EXACT_SOURCE_TIMESTAMP"
            self.observations.append(pending)
        return record

    def add_observation(self, *, stamp_ns: int, vector: list[float], frame_id_text: str,
                        source_epoch_id: str = "default") -> dict[str, Any]:
        if len(vector) != 22:
            raise ValueError("expected exact 22-element observation")
        key = (source_epoch_id, stamp_ns)
        depth_id = self._by_stamp_ns.get(key)
        record = {
            "observation_source_timestamp_ns": stamp_ns,
            "clock_domain": "ROS_HEADER",
            "source_epoch_id": source_epoch_id,
            "observation_frame_id": frame_id_text,
            "vector": vector,
            "raw_depth_frame_id": depth_id,
            "depth_binding_status": "MATCHED_EXACT_SOURCE_TIMESTAMP" if depth_id else "PENDING_EXACT_SOURCE_TIMESTAMP",
        }
        if depth_id:
            self.observations.append(record)
        else:
            self._pending_observations.setdefault(key, []).append(record)
        return record

    def flush_unmatched(self) -> int:
        """Persist unresolved records at shutdown without inventing a depth link."""
        count = 0
        for pending in self._pending_observations.values():
            for record in pending:
                record["depth_binding_status"] = "UNMATCHED_EXACT_SOURCE_TIMESTAMP"
                self.observations.append(record)
                count += 1
        self._pending_observations.clear()
        return count


def _canonical_hash(row: dict[str, Any]) -> str:
    encoded = json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _observation_index(rows: Iterable[dict[str, Any]]) -> dict[tuple[str, int], str]:
    result: dict[tuple[str, int], str] = {}
    for row in rows:
        if row.get("depth_binding_status") != "MATCHED_EXACT_SOURCE_TIMESTAMP":
            continue
        stamp = int(row["observation_source_timestamp_ns"])
        epoch = str(row.get("source_epoch_id", "default"))
        key = (epoch, stamp)
        frame = str(row["raw_depth_frame_id"])
        if key in result and result[key] != frame:
            raise ValueError(f"ambiguous raw frame mapping for epoch/timestamp {key}")
        result[key] = frame
    return result


def build_transition_links(
    ledger_rows: Iterable[dict[str, Any]], observation_rows: Iterable[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Link source timestamps exactly; no time tolerance or nearest-frame fallback."""
    lookup = _observation_index(observation_rows)
    links: list[dict[str, Any]] = []
    for ledger in ledger_rows:
        epoch = str(ledger.get("source_epoch_id", "default"))
        stamps = [ledger.get("observation_t_source_stamp_ns"), ledger.get("observation_tp1_source_stamp_ns")]
        stamps.extend(ledger.get("history_source_observation_stamps_ns", []))
        if any(stamp is None for stamp in stamps):
            raise ValueError(f"ledger {ledger['ledger_row_id']} has missing source timestamp")
        normalized = [int(stamp) for stamp in stamps]
        missing = [stamp for stamp in normalized if (epoch, stamp) not in lookup]
        if missing:
            raise ValueError(f"ledger {ledger['ledger_row_id']} has unmatched exact timestamps: {missing}")
        link = {
            "schema_version": "unified-transition-depth-links-1.0",
            "ledger_row_id": ledger["ledger_row_id"],
            "ledger_row_sha256": ledger["ledger_row_sha256"],
            "source_epoch_id": epoch,
            "observation_t_raw_depth_frame_id": lookup[(epoch, normalized[0])],
            "observation_tp1_raw_depth_frame_id": lookup[(epoch, normalized[1])],
            "history_raw_depth_frame_ids": [lookup[(epoch, stamp)] for stamp in normalized[2:]],
            "binding_status": "MATCHED_EXACT_SOURCE_TIMESTAMP",
        }
        link["transition_depth_link_sha256"] = _canonical_hash(link)
        links.append(link)
    return links


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_transition_links(ledger_path: Path, observations_path: Path, output_path: Path) -> int:
    links = build_transition_links(_read_jsonl(ledger_path), _read_jsonl(observations_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for link in links:
            handle.write(json.dumps(link, sort_keys=True, allow_nan=False) + "\n")
    return len(links)


class HandoffError(ValueError):
    pass


def _read(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise HandoffError(f"missing required source: {path}")
    try:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, json.JSONDecodeError) as exc:
        raise HandoffError(f"invalid JSONL source {path}: {exc}") from exc


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_chain(rows: list[dict[str, Any]], label: str) -> None:
    previous = None
    identities: set[str] = set()
    for row in rows:
        identity = row.get("ledger_row_id")
        if not isinstance(identity, str) or not identity or identity in identities:
            raise HandoffError(f"{label} has missing or duplicate ledger_row_id")
        identities.add(identity)
        if row.get("previous_ledger_row_sha256") != previous:
            raise HandoffError(f"{label} chain predecessor mismatch at {identity}")
        claimed = row.get("ledger_row_sha256")
        unhashed = dict(row)
        unhashed.pop("ledger_row_sha256", None)
        if not isinstance(claimed, str) or canonical_sha256(unhashed) != claimed:
            raise HandoffError(f"{label} row hash mismatch at {identity}")
        previous = claimed


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows),
                    encoding="utf-8")


def build_handoff(*, collection_root: Path, depth_links_path: Path, output_directory: Path) -> dict[str, Any]:
    root = collection_root.expanduser().resolve()
    sources = {
        "level_a": root / "level_a.jsonl",
        "level_b": root / "level_b.jsonl",
        "filter_decisions": root / "filter_decisions.jsonl",
        "depth_links": depth_links_path.expanduser().resolve(),
    }
    level_a, level_b = _read(sources["level_a"]), _read(sources["level_b"])
    filters, depth_links = _read(sources["filter_decisions"]), _read(sources["depth_links"])
    for label, rows in (("level_a", level_a), ("level_b", level_b), ("filter_decisions", filters)):
        _verify_chain(rows, label)
    if not level_a:
        raise HandoffError("collection is empty")

    raw_by_id = {row["ledger_row_id"]: row for row in level_a}
    if len(raw_by_id) != len(level_a):
        raise HandoffError("Level-A identities are not unique")
    replay_by_source: dict[str, dict[str, Any]] = {}
    for row in level_b:
        source_id = row.get("source_ledger_row_id")
        source = raw_by_id.get(source_id)
        if source is None or row.get("level_a_row_sha256") != source.get("ledger_row_sha256"):
            raise HandoffError(f"Level-B source/hash mismatch: {source_id}")
        if source_id in replay_by_source:
            raise HandoffError(f"duplicate Level-B source: {source_id}")
        replay_by_source[source_id] = row
    filter_by_source: dict[str, dict[str, Any]] = {}
    for row in filters:
        source_id = row.get("source_ledger_row_id")
        source = raw_by_id.get(source_id)
        if source is None or row.get("source_ledger_row_sha256") != source.get("ledger_row_sha256"):
            raise HandoffError(f"filter source/hash mismatch: {source_id}")
        filter_by_source[source_id] = row
    if set(replay_by_source) != set(raw_by_id) or set(filter_by_source) != set(raw_by_id):
        raise HandoffError("every Level-A row must have exactly one replay and filter decision")

    depth_by_source: dict[str, dict[str, Any]] = {}
    for row in depth_links:
        source_id = row.get("ledger_row_id")
        source = raw_by_id.get(source_id)
        if source is None or row.get("ledger_row_sha256") != source.get("ledger_row_sha256"):
            raise HandoffError(f"depth-link source/hash mismatch: {source_id}")
        if row.get("binding_status") != "MATCHED_EXACT_SOURCE_TIMESTAMP" or source_id in depth_by_source:
            raise HandoffError(f"invalid or duplicate depth link: {source_id}")
        depth_by_source[source_id] = row
    if set(depth_by_source) != set(raw_by_id):
        raise HandoffError("every Level-A row must have one exact depth link")

    run_keys = sorted({str(row["run_id"]) for row in level_a})
    runs = []
    for run_id in run_keys:
        selected = [row for row in level_a if str(row["run_id"]) == run_id]
        runs.append({"run_id": run_id, "origins": sorted({row["collection_phase"] for row in selected}),
                     "raw_step_count": len(selected),
                     "accepted_replay_count": sum(bool(replay_by_source[row["ledger_row_id"]].get("accepted")) for row in selected)})
    episode_keys = sorted({(str(row["run_id"]), int(row["episode_id"])) for row in level_a})
    episodes = []
    for run_id, episode_id in episode_keys:
        selected = [row for row in level_a if str(row["run_id"]) == run_id and int(row["episode_id"]) == episode_id]
        episodes.append({"run_id": run_id, "episode_id": episode_id,
                         "scenario_instance_ids": sorted({row["scenario_instance_id"] for row in selected}),
                         "origins": sorted({row["collection_phase"] for row in selected}),
                         "raw_step_count": len(selected),
                         "terminal_reasons": sorted({row.get("terminal_reason", "NONE") for row in selected})})
    raw_steps = [{"ledger_row_id": row["ledger_row_id"], "ledger_row_sha256": row["ledger_row_sha256"],
                  "run_id": row["run_id"], "episode_id": row["episode_id"], "step_id": row["step_id"],
                  "scenario_instance_id": row["scenario_instance_id"], "origin": row["collection_phase"],
                  "replay_entry_id": replay_by_source[row["ledger_row_id"]]["ledger_row_id"],
                  "depth_link_sha256": depth_by_source[row["ledger_row_id"]]["transition_depth_link_sha256"]}
                 for row in level_a]
    actor_calls = [{"ledger_row_id": row["ledger_row_id"], "scenario_instance_id": row["scenario_instance_id"],
                    "actor_output_status": row.get("actor_output_status"),
                    "actor_call_id": row.get("actor_call_id"),
                    "actor_checkpoint_id": row.get("actor_checkpoint_id"),
                    "actor_missing_reason": row.get("actor_missing_reason")}
                   for row in level_a]
    scenario_join = sorted({(row["scenario_instance_id"], row.get("configuration_hash"),
                             row.get("scenario_family_id"), row.get("scenario_source_id")) for row in level_a})
    scenario_rows = [{"scenario_instance_id": item[0], "configuration_hash": item[1],
                      "scenario_family_id": item[2], "scenario_source_id": item[3]} for item in scenario_join]
    press_intervals = [{"ledger_row_id": row["ledger_row_id"], "key_event_id": row.get("key_event_id"),
                        "control_tick_start_ns": row["control_tick_start_ns"],
                        "control_tick_end_ns": row["control_tick_end_ns"],
                        "action_interrupted": row.get("action_interrupted", False),
                        "interrupting_key_event_id": row.get("interrupting_key_event_id")}
                       for row in level_a if row["collection_phase"] == "EXPERT_KEYBOARD"]
    outputs = {
        "runs.jsonl": runs, "episodes.jsonl": episodes, "raw_steps.jsonl": raw_steps,
        "replay_entries.jsonl": level_b, "exploratory_actor_calls.jsonl": actor_calls,
        "scenario_catalog_join.jsonl": scenario_rows, "control_press_intervals.jsonl": press_intervals,
        "replay_filter_decisions.jsonl": filters, "transition_depth_links.jsonl": depth_links,
    }
    output_directory = output_directory.expanduser().resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    output_hashes = {}
    for name, rows in outputs.items():
        destination = output_directory / name
        _write(destination, rows)
        output_hashes[name] = _sha(destination)
    manifest = {
        "schema_version": "unified-collection-handoff-1.0",
        "status": "C6_HANDOFF_INDEXES_READY",
        "collection_performed_by_exporter": False,
        "source_counts": {"level_a": len(level_a), "level_b": len(level_b),
                          "filter_decisions": len(filters), "depth_links": len(depth_links)},
        "origin_counts": {origin: sum(row["collection_phase"] == origin for row in level_a)
                          for origin in sorted({row["collection_phase"] for row in level_a})},
        "accepted_counts": {origin: sum(row["collection_phase"] == origin and
                                         bool(replay_by_source[row["ledger_row_id"]].get("accepted"))
                                         for row in level_a)
                            for origin in sorted({row["collection_phase"] for row in level_a})},
        "source_sha256": {name: _sha(path) for name, path in sources.items()},
        "output_sha256": output_hashes,
        "actual_minibatch_selections_status": "NOT_OBSERVABLE_NO_SOURCE_PROVIDED",
    }
    manifest_path = output_directory / "handoff_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


class CollectionReplayAdapterError(ValueError):
    pass


ORIGIN_TO_REPLAY_SOURCE = {
    "EXPERT_KEYBOARD": "EXPERT",
    "AUTONOMOUS_EXPLORATION": "FREE_EXPLORE",
}


def _catalog_index(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for row in rows:
        scenario_id = row.get("scenario_instance_id")
        partition = row.get("partition")
        family = row.get("primary_family")
        if not isinstance(scenario_id, str) or not scenario_id:
            raise CollectionReplayAdapterError("catalog row lacks scenario_instance_id")
        if scenario_id in index:
            raise CollectionReplayAdapterError(f"duplicate catalog scenario: {scenario_id}")
        if partition not in {"TRAIN_POOL", "STRUCTURAL_HOLDOUT", "WITHIN_FAMILY_HOLDOUT"}:
            raise CollectionReplayAdapterError(f"unresolved catalog partition: {scenario_id}")
        if not isinstance(family, str) or not family:
            raise CollectionReplayAdapterError(f"unresolved catalog family: {scenario_id}")
        index[scenario_id] = {"partition": partition, "primary_family": family}
    return index


def adapt_level_b_for_training(
    entries: Iterable[dict[str, Any]], scenario_catalog: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return manager records from accepted canonical Level-B references.

    Holdout membership is retained so ``SourceAwareReplay`` can enforce its
    own train-only firewall. Rejected Level-B candidates are not replay rows.
    """
    catalog = _catalog_index(scenario_catalog)
    adapted: list[dict[str, Any]] = []
    for entry in entries:
        if entry.get("schema_version") != "unified-level-b-1.0":
            raise CollectionReplayAdapterError("unsupported Level-B schema")
        if not isinstance(entry.get("accepted"), bool):
            raise CollectionReplayAdapterError("Level-B accepted flag must be boolean")
        if not entry["accepted"]:
            continue
        origin = entry.get("origin")
        if origin not in ORIGIN_TO_REPLAY_SOURCE:
            raise CollectionReplayAdapterError(f"unsupported collection origin: {origin!r}")
        scenario_id = entry.get("scenario_instance_id")
        if scenario_id not in catalog:
            raise CollectionReplayAdapterError(f"scenario missing from approved catalog: {scenario_id!r}")
        history_status = entry.get("history_reconstruction_status")
        if history_status not in {"SOURCE_TRUE", "INSUFFICIENT_HISTORY_CONTEXT"}:
            raise CollectionReplayAdapterError(f"invalid history status: {history_status!r}")
        catalog_row = catalog[scenario_id]
        recorded_family = entry.get("scenario_family_id")
        if recorded_family != catalog_row["primary_family"]:
            raise CollectionReplayAdapterError(
                f"scenario family differs from approved catalog: {scenario_id}")
        adapted.append({
            "transition_id": entry.get("transition_id"),
            "replay_source": ORIGIN_TO_REPLAY_SOURCE[origin],
            "partition": catalog_row["partition"],
            "history_status": history_status,
            "scenario_instance_id": scenario_id,
            "primary_family": catalog_row["primary_family"],
            "source_ledger_row_id": entry.get("source_ledger_row_id"),
            "level_a_row_sha256": entry.get("level_a_row_sha256"),
        })
    return adapted


class EpisodeArtifactError(RuntimeError):
    pass


def _load(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EpisodeArtifactError(f"ARTIFACT_UNREADABLE:{path.name}") from exc


def verify_episode_artifacts(run_directory: Path) -> dict[str, Any]:
    """Verify the handler-owned files listed by ``checksum_manifest.json``."""
    directory = run_directory.resolve()
    manifest = _load(directory / "checksum_manifest.json")
    expected = manifest.get("sha256")
    if not isinstance(expected, dict) or not expected:
        raise EpisodeArtifactError("CHECKSUM_MANIFEST_INVALID")
    actual: dict[str, str] = {}
    for name, digest in expected.items():
        if not isinstance(name, str) or not isinstance(digest, str):
            raise EpisodeArtifactError("CHECKSUM_MANIFEST_INVALID")
        path = directory / name
        if not path.is_file():
            raise EpisodeArtifactError(f"ARTIFACT_MISSING:{name}")
        observed = hashlib.sha256(path.read_bytes()).hexdigest()
        if observed != digest:
            raise EpisodeArtifactError(f"ARTIFACT_CHECKSUM_MISMATCH:{name}")
        actual[name] = observed
    return {"run_id": manifest.get("run_id"), "verified_files": actual}


def reconstruct_history(run_directory: Path, *, step_index: int, history_length: int) -> list[str]:
    """Return recorded observation references for one transition, without data mutation."""
    if history_length <= 0:
        raise ValueError("history_length must be positive")
    verify_episode_artifacts(run_directory)
    directory = run_directory.resolve()
    rows = _load(directory / "transitions.json")
    observations = _load(directory / "observations_index.json")
    if not isinstance(rows, list):
        raise EpisodeArtifactError("TRANSITIONS_NOT_LIST")
    if not isinstance(observations, list):
        raise EpisodeArtifactError("OBSERVATIONS_NOT_LIST")
    matches = [row for row in rows if isinstance(row, dict) and row.get("step_index") == step_index]
    if len(matches) != 1:
        raise EpisodeArtifactError("TRANSITION_NOT_UNIQUE")
    references = matches[0].get("history_slot_refs")
    if not isinstance(references, list) or not all(isinstance(ref, str) for ref in references):
        raise EpisodeArtifactError("HISTORY_REFS_INVALID")
    observation_refs = [item.get("ref") for item in observations if isinstance(item, dict)]
    if len(observation_refs) != len(observations) or len(set(observation_refs)) != len(observation_refs):
        raise EpisodeArtifactError("OBSERVATION_INDEX_INVALID")
    if step_index < 0 or step_index >= len(observation_refs):
        raise EpisodeArtifactError("STEP_INDEX_OUT_OF_CHRONOLOGY")
    expected = observation_refs[max(0, step_index + 1 - history_length):step_index + 1]
    if references != expected:
        raise EpisodeArtifactError("HISTORY_NOT_CONTIGUOUS_SOURCE_CHRONOLOGY")
    # The writer never fabricates warm-up slots. Returning fewer than H is
    # therefore correct and preserves its original chronology.
    return references


def _finalize_read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _finalize_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finalize(ledger_path: Path, observations_path: Path, output_directory: Path) -> dict:
    ledger, observations = _finalize_read(ledger_path), _finalize_read(observations_path)
    if not ledger:
        raise ValueError("Level-A ledger is empty")
    for row in ledger:
        if not isinstance(row.get("scenario_instance_id"), str) or not row["scenario_instance_id"]:
            raise ValueError(f"ledger row lacks approved scenario identity: {row.get('ledger_row_id')}")
        if not row.get("ledger_row_sha256"):
            raise ValueError(f"ledger row lacks immutable hash: {row.get('ledger_row_id')}")
    links = build_transition_links(ledger, observations)
    if len(links) != len(ledger):
        raise ValueError("not every Level-A row received a depth link")
    output_directory.mkdir(parents=True, exist_ok=True)
    links_path = output_directory / "transition_depth_links.jsonl"
    links_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in links), encoding="utf-8")
    summary = {
        "schema_version": "unified-capture-finalization-1.0",
        "status": "DEPTH_LINKS_COMPLETE",
        "level_a_row_count": len(ledger),
        "transition_depth_link_count": len(links),
        "ledger_sha256": _finalize_sha(ledger_path),
        "observations_sha256": _finalize_sha(observations_path),
        "links_path": str(links_path.resolve()),
        "links_sha256": _finalize_sha(links_path),
    }
    (output_directory / "capture_finalization_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


FILTER_REPLAY_ROOT = project_root(__file__)

FILTER_REPLAY_VALIDATION = FILTER_REPLAY_ROOT / 'dataset/scenario_design/four_obstacle_validation_test/validation_pool/scenario_manifest.jsonl'

def _filter_replay_sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def _filter_replay_read(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]

def materialize_training_replay_view(source):
    source = source.resolve()
    validation = FILTER_REPLAY_VALIDATION.resolve()
    rows = _filter_replay_read(validation)
    forbidden = set()
    for r in rows:
        for key in ('scenario_instance_id', 'parent_scenario_instance_id'):
            if isinstance(r.get(key), str):
                forbidden.add(r[key])
    refs = _filter_replay_read(source / 'exact_inclusion.jsonl')
    labels = _filter_replay_read(source / 'reward_relabel.jsonl')
    vhash = _filter_replay_sha(validation)
    orig = _filter_replay_sha(source / 'exact_inclusion.jsonl')
    rh = _filter_replay_sha(source / 'reward_relabel.jsonl')
    out = source.parent / f'{source.name}_exclude_validation_{vhash[:16]}'
    if out.exists():
        m = json.loads((out / 'handoff_manifest.json').read_text())
        if m.get('validation_manifest_sha256') != vhash or m.get('source_inclusion_sha256') != orig or m.get('source_rewards_sha256') != rh or (_filter_replay_sha(out / 'exact_inclusion.jsonl') != m['exact_inclusion_sha256']) or (_filter_replay_sha(out / 'reward_relabel.jsonl') != m['reward_relabel_sha256']):
            raise ValueError('existing filtered replay does not match current validation or source')
        return out
    kept = [r for r in refs if r.get('scenario_instance_id') not in forbidden]
    keys = {(r['source_level_a_path'], r['source_ledger_row_id']) for r in kept}
    kept_labels = [x for x in labels if (x['source_level_a_path'], x['source_ledger_row_id']) in keys]
    if len(kept_labels) != len(kept):
        raise ValueError('filtered replay labels do not match')
    if not kept:
        raise ValueError('validation selection leaves empty frozen replay')
    cache = {}
    counts = collections.Counter()
    eligible = collections.Counter()
    for r in kept:
        path = (FILTER_REPLAY_ROOT / r['source_level_a_path']).resolve()
        if FILTER_REPLAY_ROOT not in path.parents:
            raise ValueError('source path outside project')
        if path not in cache:
            cache[path] = {str(x['ledger_row_id']): x for x in _filter_replay_read(path)}
        x = cache[path][r['source_ledger_row_id']]
        hist = x['history_source_ref']
        counts[r['origin']] += 1
        if len(hist['history_t_observations']) >= 9 and len(hist['history_tp1_observations']) >= 9:
            eligible[r['origin']] += 1
    temp = Path(tempfile.mkdtemp(prefix='.validation_replay_', dir=source.parent))
    try:
        for name, data in [('exact_inclusion.jsonl', kept), ('reward_relabel.jsonl', kept_labels)]:
            (temp / name).write_text(''.join((json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n' for x in data)))
        m = json.loads((source / 'handoff_manifest.json').read_text())
        m.update(combined_expert=counts['EXPERT_KEYBOARD'], autonomous=counts['AUTONOMOUS_EXPLORATION'], h9_eligible={'expert': eligible['EXPERT_KEYBOARD'], 'autonomous': eligible['AUTONOMOUS_EXPLORATION']}, exact_inclusion_sha256=_filter_replay_sha(temp / 'exact_inclusion.jsonl'), reward_relabel_sha256=_filter_replay_sha(temp / 'reward_relabel.jsonl'), validation_manifest_sha256=vhash, source_inclusion_sha256=orig, source_rewards_sha256=rh, excluded_validation_and_parent_ids=sorted(forbidden), excluded_transition_count=len(refs) - len(kept))
        m['counts'] = {'EXPERT_KEYBOARD_total': counts['EXPERT_KEYBOARD'], 'AUTONOMOUS_EXPLORATION_total': counts['AUTONOMOUS_EXPLORATION'], 'EXPERT_KEYBOARD_h9_eligible': eligible['EXPERT_KEYBOARD'], 'AUTONOMOUS_EXPLORATION_h9_eligible': eligible['AUTONOMOUS_EXPLORATION']}
        (temp / 'handoff_manifest.json').write_text(json.dumps(m, indent=2, sort_keys=True) + '\n')
        temp.rename(out)
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Inspect and prepare dataset views.")
    parser.add_argument("command", choices=("filter-validation",))
    parser.add_argument("source", type=Path)
    arguments = parser.parse_args()
    filtered = materialize_training_replay_view(arguments.source)
    manifest = json.loads((filtered / "handoff_manifest.json").read_text())
    print("filtered replay:", filtered, "excluded:", manifest["excluded_transition_count"])
