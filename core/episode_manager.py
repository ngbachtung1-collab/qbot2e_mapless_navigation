#!/usr/bin/env python3
"""Episode lifecycle and terminal evidence primitives."""
from __future__ import annotations

if __name__ == "__main__" and __file__.endswith("/handler_readiness_smoke.py"):
    from core.episode_manager import handler_readiness_main
    handler_readiness_main()
    raise SystemExit

if __name__ == "__main__" and __file__.endswith("/terminal_authority_node.py"):
    from core.episode_manager import terminal_authority_main
    terminal_authority_main()
    raise SystemExit

if __name__ == "__main__" and __file__.endswith("/tld3_episode_manager.py"):
    from core.episode_manager import main
    main()
    raise SystemExit

from dataclasses import asdict, dataclass, replace
from enum import Enum
from functools import lru_cache
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, Callable, Literal
import uuid
import numpy as np
from std_msgs.msg import String
from core.scenario_manager import ScenarioReady, ScenarioRequest, ScenarioHandler, ScenarioSelector, Sim09HandlerBinding, combine_readiness_evidence
from core.gazebo_interface import GazeboGoalEvidence, GazeboGoalObserver


@dataclass(frozen=True)
class TerminalEvidence:
    goal_reached: bool = False
    collision_contact: bool = False
    collision_geometric: bool = False
    timeout_limit: bool = False
    manual_abort: bool = False
    data_integrity_fault: bool = False
    source_ref: str | None = None
    timestamp_ns: int | None = None

    @property
    def collision(self) -> bool:
        return self.collision_contact or self.collision_geometric


def classify_terminal(evidence: TerminalEvidence) -> dict[str, object]:
    """Return an auditable classification without inventing reward values."""
    if evidence.data_integrity_fault:
        outcome, terminated, truncated = "ERROR", False, False
    elif evidence.manual_abort:
        outcome, terminated, truncated = "ABORTED", False, False
    elif evidence.collision:
        outcome, terminated, truncated = "COLLISION", True, False
    elif evidence.goal_reached:
        outcome, terminated, truncated = "GOAL", True, False
    elif evidence.timeout_limit:
        outcome, terminated, truncated = "TIMEOUT", False, True
    else:
        outcome, terminated, truncated = "RUNNING", False, False
    return {
        "schema_version": "episode-terminal-contract-v1",
        "event_evidence": asdict(evidence),
        "outcome": outcome,
        "terminated": terminated,
        "truncated": truncated,
        "baseline_precedence": "DATA_INTEGRITY_FAULT>MANUAL_ABORT>COLLISION>GOAL>TIMEOUT",
        "reward_status": "AUTHORITATIVE_EXISTING_REWARD_CALLER_REQUIRED",
    }


class EpisodeHandlerError(RuntimeError):
    pass


class EpisodeState(str, Enum):
    IDLE = "IDLE"
    WAIT_FRESH_OBSERVATION = "WAIT_FRESH_OBSERVATION"
    RUNNING = "RUNNING"
    TERMINATING = "TERMINATING"
    ABORTING = "ABORTING"
    CLOSED = "CLOSED"


TRAINING_SOURCES = {"EXPERT", "FREE_EXPLORE", "ONLINE_TRAINING"}


READ_ONLY_SOURCES = {"INFERENCE", "FREE_ROAMING", "PILOT"}


ALL_SOURCES = TRAINING_SOURCES | READ_ONLY_SOURCES


@dataclass(frozen=True)
class ObservationEvidence:
    ref: str
    source_stamp_ns: int
    receipt_monotonic_ns: int
    source_epoch_id: str
    vector: tuple[float, ...]
    raw_depth_ref: str | None
    goal_aware: bool = True


@dataclass(frozen=True)
class KeyGate:
    ref: str
    down_stamp_ns: int
    up_stamp_ns: int | None

    def covers(self, start_ns: int, end_ns: int) -> bool:
        return self.down_stamp_ns <= start_ns and (self.up_stamp_ns is None or end_ns <= self.up_stamp_ns)


@dataclass(frozen=True)
class ActionTicket:
    transition_id: str
    step_index: int
    observation: ObservationEvidence
    requested: tuple[float, float]
    applied: tuple[float, float] | None
    action_start_stamp_ns: int
    action_end_stamp_ns: int
    controller_source: str
    keyboard_gate_ref: str | None
    actor_proposal_normalized: tuple[float, float] | None
    actor_proposal_status: str
    command_applied_verified: bool
    command_evidence_ref: str | None = None


@dataclass(frozen=True)
class ObservedCommandEvidence:
    """A command passively observed on the established Gazebo command topic."""

    ref: str
    sequence: int
    timestamp_ns: int
    clock_domain: str
    linear_x_mps: float
    angular_z_radps: float


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, sort_keys=True, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
    # A rename is atomic, but syncing the containing directory makes the name
    # replacement durable across a host crash on the supported POSIX runtime.
    directory_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


class EpisodeHandler:
    """A strict lifecycle coordinator, usable with a fake or live SH backend."""

    def __init__(self, artifact_root: Path, history_length: int = 9) -> None:
        if history_length <= 0:
            raise ValueError("history_length must be positive")
        self.artifact_root = artifact_root.resolve()
        self.history_length = history_length
        self.state = EpisodeState.IDLE
        self.ready: ScenarioReady | None = None
        self.run_id: str | None = None
        self.controller_source: str | None = None
        self._observations: list[ObservationEvidence] = []
        self._pending: ActionTicket | None = None
        self._steps: list[dict[str, Any]] = []
        self._action_checks: list[dict[str, Any]] = []
        self._end: dict[str, Any] | None = None
        self._events: list[dict[str, Any]] = []
        self._last_command_sequence: int | None = None

    def accept_ready(self, ready: ScenarioReady, controller_source: str,
                     run_id: str | None = None) -> None:
        if self.state is not EpisodeState.IDLE:
            raise EpisodeHandlerError("EPISODE_NOT_IDLE")
        if controller_source not in ALL_SOURCES:
            raise EpisodeHandlerError("INVALID_CONTROLLER_SOURCE")
        if not all((ready.scene_verified, ready.robot_pose_verified,
                    ready.obstacle_poses_verified, ready.goal_observation_verified)):
            raise EpisodeHandlerError("SCENARIO_READY_UNVERIFIED")
        self.ready = ready
        self.controller_source = controller_source
        self.run_id = run_id or f"RUN_{uuid.uuid4().hex}"
        self._event("SCENARIO_READY_ACCEPTED", {"request_id": ready.request_id})
        self.state = EpisodeState.WAIT_FRESH_OBSERVATION

    def add_initial_observation(self, observation: ObservationEvidence) -> None:
        self._require(EpisodeState.WAIT_FRESH_OBSERVATION)
        self._validate_observation(observation)
        if observation.source_stamp_ns <= 0 or not observation.goal_aware:
            raise EpisodeHandlerError("INITIAL_OBSERVATION_NOT_FRESH_OR_GOAL_AWARE")
        self._observations.append(observation)
        self._event("EPISODE_STARTED", {"obs_ref": observation.ref})
        self.state = EpisodeState.RUNNING
        self._persist_manifest()

    def issue_action(self, *, requested: tuple[float, float], applied: tuple[float, float] | None,
                     start_stamp_ns: int, end_stamp_ns: int, command_applied_verified: bool,
                     key_gate: KeyGate | None = None,
                     actor_proposal_normalized: tuple[float, float] | None = None,
                     actor_proposal_status: str = "UNAVAILABLE",
                     command_evidence_ref: str | None = None) -> ActionTicket:
        self._require(EpisodeState.RUNNING)
        if self._pending is not None:
            raise EpisodeHandlerError("PENDING_ACTION_EXISTS")
        if end_stamp_ns <= start_stamp_ns:
            raise EpisodeHandlerError("INVALID_ACTION_INTERVAL")
        if start_stamp_ns < self._observations[-1].receipt_monotonic_ns:
            raise EpisodeHandlerError("ACTION_PRECEDES_OBSERVATION_RECEIPT")
        if command_applied_verified and not command_evidence_ref:
            # Legacy callers may still construct tickets, but a bare boolean is
            # not sufficient evidence for an applied command.
            command_applied_verified = False
        if self.controller_source == "EXPERT":
            if key_gate is None or not key_gate.covers(start_stamp_ns, end_stamp_ns):
                raise EpisodeHandlerError("EXPERT_KEY_GATE_NOT_COVERING_ACTION")
        elif key_gate is not None:
            raise EpisodeHandlerError("KEY_GATE_ONLY_VALID_FOR_EXPERT")
        index = len(self._steps)
        ticket = ActionTicket(
            transition_id=f"{self.run_id}:{index:06d}", step_index=index,
            observation=self._observations[-1], requested=tuple(map(float, requested)),
            applied=None if applied is None else tuple(map(float, applied)),
            action_start_stamp_ns=int(start_stamp_ns), action_end_stamp_ns=int(end_stamp_ns),
            controller_source=str(self.controller_source),
            keyboard_gate_ref=None if key_gate is None else key_gate.ref,
            actor_proposal_normalized=actor_proposal_normalized,
            actor_proposal_status=actor_proposal_status,
            command_applied_verified=bool(command_applied_verified),
            command_evidence_ref=command_evidence_ref,
        )
        self._pending = ticket
        self._event("ACTION_TICKET_CREATED", {"transition_id": ticket.transition_id})
        return ticket

    def issue_observed_action(
        self, *, requested: tuple[float, float], observed: ObservedCommandEvidence,
        start_stamp_ns: int, end_stamp_ns: int, key_gate: KeyGate | None = None,
        actor_proposal_normalized: tuple[float, float] | None = None,
        actor_proposal_status: str = "UNAVAILABLE", tolerance: float = 1e-6,
    ) -> ActionTicket:
        """Bind a ticket to passive evidence from TeleopEventObserver.

        This is the evidence-bearing path.  It rejects stale, reordered,
        out-of-window, wrong-clock, or value-mismatched command observations.
        """
        if not observed.ref or observed.sequence < 1:
            raise EpisodeHandlerError("INVALID_COMMAND_EVIDENCE")
        values = (*requested, observed.linear_x_mps, observed.angular_z_radps, tolerance)
        if not all(math.isfinite(float(value)) for value in values) or tolerance < 0.0:
            raise EpisodeHandlerError("INVALID_COMMAND_EVIDENCE")
        if observed.clock_domain != "STEADY_MONOTONIC_NS":
            raise EpisodeHandlerError("COMMAND_CLOCK_DOMAIN_MISMATCH")
        if self._last_command_sequence is not None and observed.sequence <= self._last_command_sequence:
            raise EpisodeHandlerError("COMMAND_EVIDENCE_NONMONOTONIC")
        if not start_stamp_ns <= observed.timestamp_ns <= end_stamp_ns:
            raise EpisodeHandlerError("COMMAND_EVIDENCE_OUTSIDE_ACTION_INTERVAL")
        applied = (float(observed.linear_x_mps), float(observed.angular_z_radps))
        if any(abs(float(wanted) - actual) > tolerance for wanted, actual in zip(requested, applied)):
            raise EpisodeHandlerError("OBSERVED_COMMAND_MISMATCH")
        ticket = self.issue_action(
            requested=requested, applied=applied,
            start_stamp_ns=start_stamp_ns, end_stamp_ns=end_stamp_ns,
            command_applied_verified=True, key_gate=key_gate,
            actor_proposal_normalized=actor_proposal_normalized,
            actor_proposal_status=actor_proposal_status,
            command_evidence_ref=observed.ref,
        )
        self._last_command_sequence = observed.sequence
        return ticket

    def complete_action(self, successor: ObservationEvidence, *, reward_total: float,
                        reward_components: dict[str, float], terminated: bool = False,
                        truncated: bool = False, outcome: str = "RUNNING",
                        eligibility_reason: str = "PENDING_REVIEW",
                        terminal_evidence: TerminalEvidence | None = None) -> dict[str, Any]:
        self._require(EpisodeState.RUNNING)
        if self._pending is None:
            raise EpisodeHandlerError("NO_PENDING_ACTION")
        self._validate_observation(successor)
        ticket = self._pending
        self._validate_successor_causality(ticket, successor)
        terminal = None
        if terminal_evidence is not None:
            terminal = classify_terminal(terminal_evidence)
            expected = (terminal["outcome"], terminal["terminated"], terminal["truncated"])
            received = (outcome, bool(terminated), bool(truncated))
            if expected != received:
                raise EpisodeHandlerError("TERMINAL_EVIDENCE_RESULT_MISMATCH")
        eligible = ticket.command_applied_verified and ticket.applied is not None
        if not eligible and eligibility_reason == "PENDING_REVIEW":
            eligibility_reason = "COMMAND_APPLICATION_UNVERIFIED"
        if self.controller_source in READ_ONLY_SOURCES:
            eligible = False
            eligibility_reason = "INFERENCE_READ_ONLY"
        row = {
            "run_id": self.run_id, "transition_id": ticket.transition_id,
            "step_index": ticket.step_index,
            "scenario_instance_id": self.ready.scenario_instance_id,
            "scenario_source_id": self.ready.scenario_source_id,
            "scenario_family_id": self.ready.scenario_family_id,
            "configuration_hash": self.ready.configuration_hash,
            "scenario_catalog_hash": self.ready.catalog_hash,
            "reset_generation": self.ready.reset_generation,
            "clock_epoch_id": self.ready.clock_epoch_id,
            "controller_source": ticket.controller_source,
            "obs_ref": ticket.observation.ref,
            "obs_source_stamp_ns": ticket.observation.source_stamp_ns,
            "history_slot_refs": self._history_refs(),
            "actor_proposal_status": ticket.actor_proposal_status,
            "actor_proposal_normalized": ticket.actor_proposal_normalized,
            "command_requested": ticket.requested, "command_applied": ticket.applied,
            "action_start_stamp_ns": ticket.action_start_stamp_ns,
            "action_end_stamp_ns": ticket.action_end_stamp_ns,
            "keyboard_gate_ref": ticket.keyboard_gate_ref,
            "command_evidence_ref": ticket.command_evidence_ref,
            "next_obs_ref": successor.ref,
            "next_obs_source_stamp_ns": successor.source_stamp_ns,
            "raw_depth_ref": successor.raw_depth_ref,
            "reward_total": float(reward_total),
            "reward_components": {str(k): float(v) for k, v in reward_components.items()},
            "terminated": bool(terminated), "truncated": bool(truncated), "outcome": outcome,
            "terminal_evidence": None if terminal is None else terminal["event_evidence"],
            "terminal_precedence": None if terminal is None else terminal["baseline_precedence"],
            "replay_eligible": eligible, "eligibility_reason": eligibility_reason,
        }
        self._steps.append(row)
        self._observations.append(successor)
        self._pending = None
        self._event("EPISODE_STEP_COMMITTED", {"transition_id": ticket.transition_id})
        self._persist_steps()
        if terminated or truncated:
            self.end(outcome=outcome, terminated=terminated, truncated=truncated)
        return row

    def verify_action_consequence(self, successor: ObservationEvidence) -> dict[str, Any]:
        """Close a PILOT ticket with causal evidence but without inventing reward.

        This path is deliberately unavailable to data-producing controllers:
        their actions require the authoritative reward/terminal result handled
        by :meth:`complete_action` before a transition may be committed.
        """
        self._require(EpisodeState.RUNNING)
        if self.controller_source != "PILOT":
            raise EpisodeHandlerError("ACTION_CHECK_ONLY_VALID_FOR_PILOT")
        if self._pending is None:
            raise EpisodeHandlerError("NO_PENDING_ACTION")
        self._validate_observation(successor)
        ticket = self._pending
        self._validate_successor_causality(ticket, successor)
        check = {
            "run_id": self.run_id,
            "transition_id": ticket.transition_id,
            "step_index": ticket.step_index,
            "controller_source": ticket.controller_source,
            "obs_ref": ticket.observation.ref,
            "obs_source_stamp_ns": ticket.observation.source_stamp_ns,
            "command_requested": ticket.requested,
            "command_applied": ticket.applied,
            "command_evidence_ref": ticket.command_evidence_ref,
            "action_start_stamp_ns": ticket.action_start_stamp_ns,
            "action_end_stamp_ns": ticket.action_end_stamp_ns,
            "next_obs_ref": successor.ref,
            "next_obs_source_stamp_ns": successor.source_stamp_ns,
            "causal_consequence_verified": True,
            "transition_committed": False,
            "replay_eligible": False,
            "reason": "PILOT_ACTION_CHECK_NO_AUTHORITATIVE_REWARD",
        }
        self._action_checks.append(check)
        self._observations.append(successor)
        self._pending = None
        self._event("ACTION_CONSEQUENCE_VERIFIED", {"transition_id": ticket.transition_id})
        self._persist_action_checks()
        return check

    def abort(self, reason: str) -> dict[str, Any]:
        if self.state in {EpisodeState.IDLE, EpisodeState.CLOSED}:
            raise EpisodeHandlerError("NO_OPEN_EPISODE")
        pending_id = None if self._pending is None else self._pending.transition_id
        self._pending = None
        if pending_id is not None:
            self._event("PENDING_ACTION_DISCARDED", {
                "transition_id": pending_id,
                "reason": "ABORTED_WITHOUT_CAUSAL_SUCCESSOR",
            })
        self.state = EpisodeState.ABORTING
        return self.end(outcome="ABORTED", terminated=False, truncated=False, reason=reason,
                        pending_action_disposition=(None if pending_id is None else
                                                    "DISCARDED_NO_CAUSAL_SUCCESSOR"))

    def fail_integrity(self, reason: str) -> dict[str, Any]:
        """Close an open episode after an evidence/transport integrity fault."""
        if self.state in {EpisodeState.IDLE, EpisodeState.CLOSED}:
            raise EpisodeHandlerError("NO_OPEN_EPISODE")
        pending_id = None if self._pending is None else self._pending.transition_id
        self._pending = None
        if pending_id is not None:
            self._event("PENDING_ACTION_DISCARDED", {
                "transition_id": pending_id,
                "reason": "INTEGRITY_FAULT_WITHOUT_CAUSAL_SUCCESSOR",
            })
        return self.end(outcome="ERROR", terminated=False, truncated=False, reason=reason,
                        pending_action_disposition=(None if pending_id is None else
                                                    "DISCARDED_INTEGRITY_FAULT"))

    def end(self, *, outcome: str, terminated: bool, truncated: bool, reason: str | None = None,
            pending_action_disposition: str | None = None) -> dict[str, Any]:
        if self._end is not None:
            return self._end
        if self.run_id is None or self.ready is None:
            raise EpisodeHandlerError("NO_OPEN_EPISODE")
        self.state = EpisodeState.TERMINATING if outcome != "ABORTED" else EpisodeState.ABORTING
        self._end = {"run_id": self.run_id, "scenario_instance_id": self.ready.scenario_instance_id,
                     "reset_generation": self.ready.reset_generation, "outcome": outcome,
                     "terminated": bool(terminated), "truncated": bool(truncated), "reason": reason,
                     "pending_action_disposition": pending_action_disposition,
                     "transition_count": len(self._steps),
                     "action_check_count": len(self._action_checks),
                     "replay_candidate_count": sum(row["replay_eligible"] for row in self._steps)}
        self._event("EPISODE_ENDED", {"outcome": outcome})
        self._persist_all()
        self.state = EpisodeState.CLOSED
        return self._end

    def _history_refs(self) -> list[str]:
        # No fabricated early slots: callers see the incomplete history plainly.
        return [item.ref for item in self._observations[-self.history_length:]]

    def _validate_observation(self, observation: ObservationEvidence) -> None:
        if self.ready is None or observation.source_epoch_id != self.ready.clock_epoch_id:
            raise EpisodeHandlerError("OBSERVATION_EPOCH_MISMATCH")
        if len(observation.vector) != 22:
            raise EpisodeHandlerError("OBSERVATION_DIMENSION_MISMATCH")
        if not observation.ref:
            raise EpisodeHandlerError("OBSERVATION_REFERENCE_REQUIRED")

    @staticmethod
    def _validate_successor_causality(ticket: ActionTicket, successor: ObservationEvidence) -> None:
        if successor.source_stamp_ns <= ticket.observation.source_stamp_ns:
            raise EpisodeHandlerError("SUCCESSOR_SOURCE_NOT_AFTER_OBSERVATION")
        if successor.receipt_monotonic_ns <= ticket.action_end_stamp_ns:
            raise EpisodeHandlerError("SUCCESSOR_NOT_CAUSALLY_AFTER_ACTION")

    def _require(self, state: EpisodeState) -> None:
        if self.state is not state:
            raise EpisodeHandlerError(f"INVALID_STATE:{self.state}:{state}")

    def _event(self, kind: str, data: dict[str, Any]) -> None:
        self._events.append({"event": kind, "monotonic_ns": time.monotonic_ns(), **data})

    @property
    def _directory(self) -> Path:
        if self.run_id is None:
            raise EpisodeHandlerError("NO_RUN_DIRECTORY")
        return self.artifact_root / self.run_id

    def _persist_manifest(self) -> None:
        self._directory.mkdir(parents=True, exist_ok=True)
        _atomic_json(self._directory / "episode_manifest.json", {
            "run_id": self.run_id, "state": self.state.value,
            "controller_source": self.controller_source, "scenario_ready": asdict(self.ready),
            "history_length": self.history_length,
        })

    def _persist_steps(self) -> None:
        self._directory.mkdir(parents=True, exist_ok=True)
        _atomic_json(self._directory / "transitions.json", self._steps)
        _atomic_json(self._directory / "observations_index.json", [asdict(item) for item in self._observations])

    def _persist_action_checks(self) -> None:
        self._directory.mkdir(parents=True, exist_ok=True)
        _atomic_json(self._directory / "action_checks.json", self._action_checks)

    def _persist_all(self) -> None:
        self._persist_manifest()
        self._persist_steps()
        self._persist_action_checks()
        _atomic_json(self._directory / "state_events.json", self._events)
        _atomic_json(self._directory / "episode_end.json", self._end)
        self._persist_checksum_manifest()

    def _persist_checksum_manifest(self) -> None:
        """Make the completed handler-owned evidence set independently auditable.

        The checksum manifest intentionally does not checksum itself, avoiding
        a recursive and unstable artifact. Raw-depth payloads remain external
        references here; their acquisition/storage is owned by the recorder.
        """
        names = ("episode_manifest.json", "observations_index.json", "transitions.json", "action_checks.json",
                 "state_events.json", "episode_end.json")
        checksums = {
            name: hashlib.sha256((self._directory / name).read_bytes()).hexdigest()
            for name in names
        }
        _atomic_json(self._directory / "checksum_manifest.json", {
            "schema_version": "episode-handler-checksums-1.0",
            "run_id": self.run_id,
            "sha256": checksums,
        })


class ReadinessGateError(RuntimeError):
    pass


@dataclass(frozen=True)
class OdomSample:
    source_stamp_ns: int
    receipt_monotonic_ns: int
    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class ObservationSample:
    source_stamp_ns: int
    receipt_monotonic_ns: int
    vector_length: int
    goal_distance_m: float
    raw_depth_ref: str | None


class EpisodeReadinessGate:
    """Prove a reset-local origin, goal publication, and fresh observation."""

    def __init__(self, *, odom_tolerance_m: float, yaw_tolerance_rad: float,
                 goal_distance_tolerance_m: float) -> None:
        if min(odom_tolerance_m, yaw_tolerance_rad, goal_distance_tolerance_m) < 0.0:
            raise ValueError("readiness tolerances must be non-negative")
        self.odom_tolerance_m = odom_tolerance_m
        self.yaw_tolerance_rad = yaw_tolerance_rad
        self.goal_distance_tolerance_m = goal_distance_tolerance_m
        self.reset_generation: int | None = None
        self.clock_epoch_id: str | None = None
        self.armed_at_ns: int | None = None
        self._origin: OdomSample | None = None
        self._goal_xy: tuple[float, float] | None = None
        self._goal_published_at_ns: int | None = None
        self._odom: OdomSample | None = None
        self._observation: ObservationSample | None = None

    def arm(self, *, reset_generation: int, clock_epoch_id: str, armed_at_ns: int) -> None:
        if reset_generation <= 0 or not clock_epoch_id or armed_at_ns <= 0:
            raise ReadinessGateError("INVALID_RESET_ARM")
        self.reset_generation = reset_generation
        self.clock_epoch_id = clock_epoch_id
        self.armed_at_ns = armed_at_ns
        self._origin = self._odom = self._observation = None
        self._goal_xy = None
        self._goal_published_at_ns = None

    def observe_odom(self, sample: OdomSample) -> None:
        self._require_armed()
        self._validate_odom(sample)
        if sample.receipt_monotonic_ns <= self.armed_at_ns:
            return
        self._odom = sample
        if self._origin is None:
            self._origin = sample

    def set_origin_from_latest_odom(self) -> None:
        """Bind the gate to the settled odometry sample used by the handler."""
        self._require_armed()
        if self._odom is None or self._odom.receipt_monotonic_ns <= self.armed_at_ns:
            raise ReadinessGateError("WAITING_FRESH_ODOMETRY")
        if self._goal_published_at_ns is not None:
            raise ReadinessGateError("ORIGIN_ALREADY_BOUND_TO_GOAL")
        self._origin = self._odom

    def publish_goal(self, goal_x: float, goal_y: float, receipt_monotonic_ns: int) -> None:
        self._require_armed()
        if self._origin is None:
            raise ReadinessGateError("GOAL_BEFORE_FRESH_ODOM_ORIGIN")
        if receipt_monotonic_ns <= self.armed_at_ns:
            raise ReadinessGateError("GOAL_PUBLISH_NOT_AFTER_ARM")
        if not all(math.isfinite(value) for value in (goal_x, goal_y)):
            raise ReadinessGateError("NONFINITE_GOAL")
        self._goal_xy = (float(goal_x), float(goal_y))
        self._goal_published_at_ns = int(receipt_monotonic_ns)

    def observe_observation(self, sample: ObservationSample) -> None:
        self._require_armed()
        if sample.source_stamp_ns <= 0:
            raise ReadinessGateError("INVALID_OBSERVATION_SOURCE_TIMESTAMP")
        if sample.receipt_monotonic_ns <= self.armed_at_ns:
            raise ReadinessGateError("OBSERVATION_RECEIVED_BEFORE_RESET_ARM")
        if sample.vector_length != 22 or not math.isfinite(sample.goal_distance_m):
            raise ReadinessGateError("INVALID_GOAL_AWARE_OBSERVATION")
        self._observation = sample

    def evidence(self) -> dict[str, Any]:
        self._require_armed()
        if self._origin is None or self._odom is None:
            raise ReadinessGateError("WAITING_FRESH_ODOMETRY")
        if self._goal_xy is None or self._goal_published_at_ns is None:
            raise ReadinessGateError("WAITING_GOAL_PUBLICATION")
        if self._observation is None:
            raise ReadinessGateError(
                "WAITING_GOAL_AWARE_OBSERVATION: no post-reset observation recorded by the gate"
            )
        if self._observation.receipt_monotonic_ns <= self._goal_published_at_ns:
            raise ReadinessGateError(
                "WAITING_GOAL_AWARE_OBSERVATION: observation receipt "
                f"{self._observation.receipt_monotonic_ns} is not after goal "
                f"publication {self._goal_published_at_ns}"
            )
        dx = self._odom.x - self._origin.x
        dy = self._odom.y - self._origin.y
        local_distance = math.hypot(dx, dy)
        local_yaw = _wrap(self._odom.yaw - self._origin.yaw)
        if local_distance > self.odom_tolerance_m or abs(local_yaw) > self.yaw_tolerance_rad:
            raise ReadinessGateError("ROBOT_NOT_SETTLED_AT_RESET_ORIGIN")
        expected_goal_distance = math.hypot(*self._goal_xy)
        if abs(self._observation.goal_distance_m - expected_goal_distance) > self.goal_distance_tolerance_m:
            raise ReadinessGateError("GOAL_NOT_REFLECTED_IN_OBSERVATION")
        return {
            "reset_generation": self.reset_generation,
            "clock_epoch_id": self.clock_epoch_id,
            "robot_pose_verified": True,
            "goal_observation_verified": True,
            "odom_source_stamp_ns": self._odom.source_stamp_ns,
            "observation_source_stamp_ns": self._observation.source_stamp_ns,
            "observation_raw_depth_ref": self._observation.raw_depth_ref,
            "source_stamp_rule": "RECORDED_WITHIN_EPOCH_NOT_COMPARED_ACROSS_EPOCHS",
        }

    def _require_armed(self) -> None:
        if self.armed_at_ns is None:
            raise ReadinessGateError("RESET_GATE_NOT_ARMED")

    @staticmethod
    def _validate_odom(sample: OdomSample) -> None:
        if sample.source_stamp_ns <= 0 or sample.receipt_monotonic_ns <= 0:
            raise ReadinessGateError("INVALID_ODOM_TIMESTAMP")
        if not all(math.isfinite(value) for value in (sample.x, sample.y, sample.yaw)):
            raise ReadinessGateError("NONFINITE_ODOMETRY")


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class HandlerSessionError(RuntimeError):
    pass


class HandlerSessionCoordinator:
    """Start at most one episode using exactly one Scenario Handler request."""

    def __init__(self, *, scenario_handler: ScenarioHandler, episode_handler: EpisodeHandler) -> None:
        self.scenario_handler = scenario_handler
        self.episode_handler = episode_handler
        self._request_id: str | None = None

    @staticmethod
    def _validate_authority(request: ScenarioRequest, controller_source: str) -> None:
        # A broad train/read-only grouping is insufficient: accepting an
        # ONLINE_TRAINING controller for an EXPERT request would destroy the
        # provenance required for replay and inspection. PILOT is explicitly
        # non-collecting even though it may use a TRAIN_POOL scene.
        expected = {
            "EXPERT": "EXPERT",
            "FREE_EXPLORE": "FREE_EXPLORE",
            "ONLINE_TRAINING": "ONLINE_TRAINING",
            "BOOTSTRAP": "ONLINE_TRAINING",
            "PILOT": "PILOT",
            "EVAL": "INFERENCE",
            "INFERENCE": "INFERENCE",
            "FREE_ROAMING": "FREE_ROAMING",
        }.get(request.purpose)
        if expected is None or controller_source != expected:
            raise HandlerSessionError(f"PURPOSE_CONTROLLER_MISMATCH:{request.purpose}:{controller_source}")

    def start(self, request: ScenarioRequest, *, controller_source: str,
              run_id: str | None = None) -> dict[str, Any]:
        """Prepare the scene once, then arm EH; no movement starts here."""
        self._validate_authority(request, controller_source)
        if self.episode_handler.state is not EpisodeState.IDLE:
            if self._request_id == request.request_id:
                ready = self.episode_handler.ready
                if ready is None:
                    raise HandlerSessionError("ACTIVE_SESSION_HAS_NO_READY_TOKEN")
                return {"status": "ALREADY_ARMED", "scenario_ready": asdict(ready)}
            raise HandlerSessionError("SESSION_ALREADY_ACTIVE")
        ready = self.scenario_handler.prepare(request)
        # If accepting the token fails, it was never an episode start; callers
        # can persist/diagnose the Scenario Handler result without fabricating
        # an EpisodeEnd record.
        self.episode_handler.accept_ready(ready, controller_source, run_id)
        self._request_id = request.request_id
        return {"status": "WAIT_FRESH_OBSERVATION", "scenario_ready": asdict(ready)}

    def status(self) -> dict[str, Any]:
        ready = self.episode_handler.ready
        return {"request_id": self._request_id, "episode_state": self.episode_handler.state.value,
                "scenario_ready": None if ready is None else asdict(ready)}

    def abort(self, reason: str) -> dict[str, Any]:
        if self.episode_handler.state is EpisodeState.IDLE:
            raise HandlerSessionError("NO_ACTIVE_SESSION")
        return self.episode_handler.abort(reason)


class Sim09HandlerAuthorityError(RuntimeError):
    pass


@dataclass(frozen=True)
class PendingHandlerReset:
    request: ScenarioRequest
    reset_generation: int
    clock_epoch_id: str
    scene_evidence: dict[str, Any]


class Sim09HandlerResetAuthority:
    """Own one immutable handler-bound reset at a time."""

    def __init__(self, binding: Sim09HandlerBinding) -> None:
        self.binding = binding
        self._generation = 0
        self._pending: PendingHandlerReset | None = None
        self._completed: dict[str, ScenarioReady] = {}

    @property
    def pending(self) -> PendingHandlerReset | None:
        return self._pending

    def begin(
        self,
        *,
        episode_sequence: int,
        prepare_scene: Callable[[dict[str, Any]], dict[str, Any]],
    ) -> PendingHandlerReset:
        if self._pending is not None:
            raise Sim09HandlerAuthorityError("HANDLER_RESET_ALREADY_PENDING")
        request_id = (
            f"SIM09:{self.binding.runtime.scenario_instance_id}:"
            f"episode-{int(episode_sequence)}"
        )
        if request_id in self._completed:
            raise Sim09HandlerAuthorityError("HANDLER_REQUEST_ALREADY_COMPLETED")
        request = replace(self.binding.request, request_id=request_id)
        request.validate()
        self._generation += 1
        generation = self._generation
        epoch = f"reset-{generation}"
        spec = self.binding.runtime.spec
        expected = {
            "request_id": request_id,
            "scenario_instance_id": self.binding.runtime.scenario_instance_id,
            "source_scenario_id": self.binding.runtime.source_scenario_id,
            "configuration_hash": self.binding.runtime.configuration_hash,
            "catalog_hash": self.binding.runtime.catalog_sha256,
            "reset_generation": generation,
            "clock_epoch_id": epoch,
            "world_name": None,
            "robot_start_pose_world": [spec.start_x, spec.start_y, spec.initial_yaw],
            "goal_world_xy": [spec.goal_x, spec.goal_y],
        }
        scene = prepare_scene(dict(expected))
        required = {
            "request_id", "scenario_instance_id", "configuration_hash", "catalog_hash",
            "reset_generation", "clock_epoch_id", "world_name", "scene_verified",
            "robot_pose_verified", "obstacle_poses_verified", "evidence_ref",
        }
        missing = required - scene.keys()
        if missing:
            raise Sim09HandlerAuthorityError(
                "HANDLER_SCENE_EVIDENCE_MISSING:" + ",".join(sorted(missing))
            )
        for key in (
            "request_id", "scenario_instance_id", "configuration_hash", "catalog_hash",
            "reset_generation", "clock_epoch_id",
        ):
            if scene.get(key) != expected[key]:
                raise Sim09HandlerAuthorityError(f"HANDLER_SCENE_{key.upper()}_MISMATCH")
        if not all(scene.get(key) is True for key in (
            "scene_verified", "robot_pose_verified", "obstacle_poses_verified"
        )):
            raise Sim09HandlerAuthorityError("HANDLER_SCENE_NOT_VERIFIED")
        self._pending = PendingHandlerReset(request, generation, epoch, dict(scene))
        return self._pending

    def complete(self, sensor_evidence: dict[str, Any]) -> ScenarioReady:
        pending = self._pending
        if pending is None:
            raise Sim09HandlerAuthorityError("NO_HANDLER_RESET_PENDING")
        scene = pending.scene_evidence
        for key, expected in (
            ("request_id", pending.request.request_id),
            ("scenario_instance_id", self.binding.runtime.scenario_instance_id),
            ("configuration_hash", self.binding.runtime.configuration_hash),
            ("catalog_hash", self.binding.runtime.catalog_sha256),
            ("reset_generation", pending.reset_generation),
            ("clock_epoch_id", pending.clock_epoch_id),
            ("world_name", scene["world_name"]),
        ):
            if sensor_evidence.get(key) != expected:
                raise Sim09HandlerAuthorityError(f"HANDLER_SENSOR_{key.upper()}_MISMATCH")
        if not all(sensor_evidence.get(key) is True for key in (
            "robot_pose_verified", "goal_observation_verified"
        )):
            raise Sim09HandlerAuthorityError("HANDLER_SENSOR_NOT_READY")
        receipt = sensor_evidence.get("ready_receipt_monotonic_ns")
        if not isinstance(receipt, int) or receipt <= 0:
            raise Sim09HandlerAuthorityError("HANDLER_READY_RECEIPT_INVALID")
        sensor_ref = sensor_evidence.get("evidence_ref")
        scene_ref = scene.get("evidence_ref")
        if not isinstance(sensor_ref, str) or not sensor_ref or not isinstance(scene_ref, str) or not scene_ref:
            raise Sim09HandlerAuthorityError("HANDLER_EVIDENCE_REF_MISSING")
        spec = self.binding.runtime.spec
        ready = ScenarioReady(
            request_id=pending.request.request_id,
            scenario_instance_id=self.binding.runtime.scenario_instance_id,
            catalog_hash=self.binding.runtime.catalog_sha256,
            reset_generation=pending.reset_generation,
            world_name=str(scene["world_name"]),
            robot_start_pose_world=(spec.start_x, spec.start_y, spec.initial_yaw),
            goal_world_xy=(spec.goal_x, spec.goal_y),
            scene_verified=True,
            robot_pose_verified=True,
            obstacle_poses_verified=True,
            goal_observation_verified=True,
            clock_epoch_id=pending.clock_epoch_id,
            ready_receipt_monotonic_ns=receipt,
            evidence_ref=f"scene={scene_ref};sensor={sensor_ref}",
            configuration_hash=self.binding.runtime.configuration_hash,
            scenario_source_id=self.binding.runtime.source_scenario_id,
            scenario_family_id=self.binding.runtime.spec.category,
        )
        self._completed[ready.request_id] = ready
        self._pending = None
        return ready

    def abort_pending(self) -> None:
        self._pending = None


Outcome = Literal["GOAL", "COLISION", "TIMEOUT"]


OUTCOMES = frozenset(("GOAL", "COLLISION", "TIMEOUT"))


@dataclass(frozen=True)
class TerminalNotice:
    event_id: str
    episode_id: int
    scenario_instance_id: str
    outcome: Outcome
    evidence_ref: str

    def __post_init__(self) -> None:
        if not all(isinstance(value, str) and value.strip() for value in
                   (self.event_id, self.scenario_instance_id, self.evidence_ref)):
            raise ValueError("terminal identity and evidence reference must be nonempty")
        if type(self.episode_id) is not int or self.episode_id < 1:
            raise ValueError("episode_id must be a positive integer")
        if self.outcome not in OUTCOMES:
            raise ValueError("unsupported terminal outcome")


@dataclass(frozen=True)
class TerminalReceipt:
    notice: TerminalNotice
    receiver_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.receiver_id, str) or not self.receiver_id.strip():
            raise ValueError("receiver_id must be nonempty")


@dataclass(frozen=True)
class ReceiptConfirmation:
    receipt: TerminalReceipt
    producer_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.producer_id, str) or not self.producer_id.strip():
            raise ValueError("producer_id must be nonempty")


class TerminalNoticeProducer:
    """Retain a terminal notice and its confirmation for transport retries.

    The physical-evidence producer owns this object. Repeated notices and
    confirmations let the transport retry lost packets without creating a new
    event or accepting a receipt for a different event.
    """

    def __init__(self, notice: TerminalNotice, *, producer_id: str,
                 receiver_id: str, deadline: float):
        if not isinstance(notice, TerminalNotice):
            raise ValueError("notice must be a TerminalNotice")
        if not all(isinstance(s, str) and s.strip() for s in (producer_id, receiver_id)):
            raise ValueError("participant identities must be nonempty")
        if not math.isfinite(deadline):
            raise ValueError("deadline must be finite")
        self.notice = notice
        self.producer_id = producer_id
        self.receiver_id = receiver_id
        self.deadline = deadline
        self.receipt: TerminalReceipt | None = None
        self.failed = False

    def _check_time(self, now: float) -> None:
        if not math.isfinite(now):
            raise ValueError("monotonic time must be finite")
        if self.failed or now > self.deadline:
            self.failed = True
            raise TimeoutError("terminal producer expired or failed")

    def receive_receipt(self, receipt: TerminalReceipt, *, now: float) -> ReceiptConfirmation:
        self._check_time(now)
        if receipt.notice != self.notice or receipt.receiver_id != self.receiver_id:
            raise ValueError("receipt does not match the producer's notice")
        if self.receipt is not None and self.receipt != receipt:
            raise ValueError("conflicting terminal receipt")
        self.receipt = receipt
        return ReceiptConfirmation(receipt, self.producer_id)

    def retry_message(self, *, now: float) -> TerminalNotice | ReceiptConfirmation:
        self._check_time(now)
        if self.receipt is None:
            return self.notice
        return ReceiptConfirmation(self.receipt, self.producer_id)

    def fail(self) -> None:
        self.failed = True


class TerminalConfirmationGate:
    """Hold one terminal notice until its receipt is confirmed by the producer.

    Times are supplied by the caller from a single monotonic clock. Repeated
    identical messages are idempotent; mismatched or expired messages never
    admit the scene. The caller must stop the robot and quarantine the episode
    while this gate is pending or failed.
    """

    def __init__(self, *, episode_id: int, scenario_instance_id: str,
                 receiver_id: str, producer_id: str, deadline: float):
        if type(episode_id) is not int or episode_id < 1:
            raise ValueError("episode_id must be a positive integer")
        if not all(isinstance(s, str) and s.strip() for s in
                   (scenario_instance_id, receiver_id, producer_id)):
            raise ValueError("scenario and participant identities must be nonempty")
        if not math.isfinite(deadline):
            raise ValueError("deadline must be finite")
        self.episode_id = episode_id
        self.scenario_instance_id = scenario_instance_id
        self.receiver_id = receiver_id
        self.producer_id = producer_id
        self.deadline = deadline
        self.notice: TerminalNotice | None = None
        self.receipt: TerminalReceipt | None = None
        self.confirmed = False
        self.failed = False

    def _check_time(self, now: float) -> None:
        if not math.isfinite(now):
            raise ValueError("monotonic time must be finite")
        if self.failed or now > self.deadline:
            self.failed = True
            raise TimeoutError("terminal handshake expired or failed")

    def receive(self, notice: TerminalNotice, *, now: float) -> TerminalReceipt:
        self._check_time(now)
        if notice.episode_id != self.episode_id or notice.scenario_instance_id != self.scenario_instance_id:
            raise ValueError("terminal notice belongs to another episode or scenario")
        if self.notice is not None and self.notice != notice:
            raise ValueError("conflicting terminal notice")
        self.notice = notice
        if self.receipt is None:
            self.receipt = TerminalReceipt(notice, self.receiver_id)
        return self.receipt

    def confirm(self, confirmation: ReceiptConfirmation, *, now: float) -> None:
        self._check_time(now)
        if (self.receipt is None or confirmation.receipt != self.receipt
                or confirmation.producer_id != self.producer_id):
            raise ValueError("confirmation does not match the pending receipt")
        self.confirmed = True

    @property
    def admitted_outcome(self) -> Outcome | None:
        return self.notice.outcome if self.confirmed and not self.failed and self.notice else None

    def fail(self) -> None:
        self.failed = True


@dataclass(frozen=True)
class TerminalCandidate:
    event_id: str
    episode_id: int
    scenario_instance_id: str
    outcome: str
    evidence_ref: str
    observation_stamp_ns: int

    def __post_init__(self) -> None:
        # Reuse the same identity and outcome validation as a delivered notice.
        TerminalNotice(self.event_id, self.episode_id, self.scenario_instance_id,
                       self.outcome, self.evidence_ref)
        if type(self.observation_stamp_ns) is not int or self.observation_stamp_ns <= 0:
            raise ValueError("candidate observation stamp must be positive")


class TerminalAuthoritySession:
    """Produce retryable terminal notices for one armed episode.

    Goal notices require a nearby Gazebo pose in the same simulation-clock
    epoch. Collision and timeout retain their existing handler's classification;
    their evidence references identify that source rather than claiming an
    independent physical check. A conflicting candidate fails closed.
    """

    def __init__(self, *, goal_observer: GazeboGoalObserver, producer_id: str,
                 receiver_id: str, deadline: float, max_goal_skew_ns: int):
        if type(max_goal_skew_ns) is not int or max_goal_skew_ns < 0:
            raise ValueError("goal timestamp skew must be a non-negative integer")
        if not math.isfinite(deadline):
            raise ValueError("deadline must be finite")
        self.goal_observer = goal_observer
        self.producer_id = producer_id
        self.receiver_id = receiver_id
        self.deadline = deadline
        self.max_goal_skew_ns = max_goal_skew_ns
        self.candidate: TerminalCandidate | None = None
        self.producer: TerminalNoticeProducer | None = None
        self.goal_evidence: GazeboGoalEvidence | None = None
        self.failed = False

    def observe_pose(self, pose_vector, *, receipt_monotonic_ns: int) -> GazeboGoalEvidence | None:
        return self.goal_observer.observe(pose_vector, receipt_monotonic_ns=receipt_monotonic_ns)

    def propose(self, candidate: TerminalCandidate, *, now: float) -> TerminalNotice | None:
        if self.failed:
            raise RuntimeError("terminal authority session failed")
        if not math.isfinite(now):
            raise ValueError("monotonic time must be finite")
        if now > self.deadline:
            self.failed = True
            raise TimeoutError("terminal authority session expired")
        if (candidate.episode_id != self.goal_observer.episode_id or
                candidate.scenario_instance_id != self.goal_observer.scenario_instance_id):
            raise ValueError("candidate belongs to another episode or scene")
        if self.candidate is not None and candidate != self.candidate:
            self.failed = True
            raise ValueError("conflicting terminal candidate")
        self.candidate = candidate
        if self.producer is None:
            evidence_ref = candidate.evidence_ref
            if candidate.outcome == "GOAL":
                evidence = self.goal_observer.evidence
                if (evidence is None or abs(evidence.source_stamp_ns - candidate.observation_stamp_ns)
                        > self.max_goal_skew_ns):
                    return None
                self.goal_evidence = evidence
                evidence_ref = f"gazebo-pose-sha256:{evidence.pose_sha256}"
            notice = TerminalNotice(candidate.event_id, candidate.episode_id,
                                    candidate.scenario_instance_id, candidate.outcome, evidence_ref)
            self.producer = TerminalNoticeProducer(
                notice, producer_id=self.producer_id, receiver_id=self.receiver_id,
                deadline=self.deadline)
        message = self.producer.retry_message(now=now)
        return message if isinstance(message, TerminalNotice) else message.receipt.notice

    def acknowledge(self, receipt: TerminalReceipt, *, now: float) -> ReceiptConfirmation:
        if self.failed or self.producer is None:
            raise ValueError("no terminal notice is pending")
        return self.producer.receive_receipt(receipt, now=now)

    def retry(self, *, now: float) -> TerminalNotice | ReceiptConfirmation:
        if self.failed or self.producer is None:
            raise ValueError("no terminal notice is pending")
        return self.producer.retry_message(now=now)


class TerminalAuthorityProtocol:
    def __init__(self, *, producer_id: str, receiver_id: str):
        if not all(isinstance(s, str) and s.strip() for s in (producer_id, receiver_id)):
            raise ValueError("participant identities must be nonempty")
        self.producer_id, self.receiver_id = producer_id, receiver_id
        self.arm: dict[str, Any] | None = None
        self.goal_observer: GazeboGoalObserver | None = None
        self.session: TerminalAuthoritySession | None = None
        self.candidate: TerminalCandidate | None = None
        self.completed = False
        self.failed = False

    def start(self, arm: dict[str, Any], *, receipt_monotonic_ns: int) -> dict[str, Any] | None:
        required = {"run_id", "arm_id", "episode_id", "scenario_instance_id", "robot_entity",
                    "goal_entity", "goal_x", "goal_y", "goal_threshold_m",
                    "goal_pose_tolerance_m", "max_goal_skew_ns", "handshake_timeout_s"}
        if not isinstance(arm, dict) or set(arm) != required:
            raise ValueError("invalid terminal arm schema")
        if not all(isinstance(arm[k], str) and arm[k].strip() for k in ("run_id", "arm_id")):
            raise ValueError("run and arm identities are required")
        if type(arm["max_goal_skew_ns"]) is not int or arm["max_goal_skew_ns"] < 0:
            raise ValueError("invalid goal timestamp skew")
        timeout = arm["handshake_timeout_s"]
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("handshake timeout must be positive")
        if self.failed:
            raise RuntimeError("failed terminal session requires inspection")
        if self.arm == arm:
            assert self.goal_observer is not None
            last = self.goal_observer.last_valid_receipt_monotonic_ns
            if not last or receipt_monotonic_ns - last > int(float(timeout) * 1_000_000_000):
                return None
            return self._envelope("armed")
        if self.arm is not None and not self.completed:
            raise ValueError("cannot replace an unconfirmed episode")
        observer = GazeboGoalObserver(
            episode_id=arm["episode_id"], scenario_instance_id=arm["scenario_instance_id"],
            robot_entity=arm["robot_entity"], goal_entity=arm["goal_entity"],
            expected_goal_xy=(arm["goal_x"], arm["goal_y"]),
            goal_threshold_m=arm["goal_threshold_m"],
            goal_pose_tolerance_m=arm["goal_pose_tolerance_m"],
            armed_at_monotonic_ns=receipt_monotonic_ns,
        )
        self.arm, self.goal_observer = dict(arm), observer
        self.session = self.candidate = None
        self.completed = False
        return None

    def _envelope(self, kind: str, **data: Any) -> dict[str, Any]:
        if self.arm is None:
            raise ValueError("terminal authority is not armed")
        return {"kind": kind, "run_id": self.arm["run_id"], "arm_id": self.arm["arm_id"],
                "episode_id": self.arm["episode_id"],
                "scenario_instance_id": self.arm["scenario_instance_id"], **data}

    def _identity(self, message: dict[str, Any]) -> None:
        if self.arm is None or any(message.get(k) != self.arm[k] for k in
                                   ("run_id", "arm_id", "episode_id", "scenario_instance_id")):
            raise ValueError("terminal message belongs to another armed episode")
        if self.failed:
            raise RuntimeError("failed terminal session requires inspection")

    def _notice_message(self, notice: TerminalNotice) -> dict[str, Any]:
        evidence = None
        if notice.outcome == "GOAL":
            assert self.session is not None and self.session.goal_evidence is not None
            evidence = asdict(self.session.goal_evidence)
        return self._envelope("notice", notice=asdict(notice), goal_evidence=evidence)

    def observe_pose(self, pose_vector: Any, *, receipt_monotonic_ns: int) -> None:
        if self.goal_observer is None or self.completed or self.failed:
            return
        self.goal_observer.observe(pose_vector, receipt_monotonic_ns=receipt_monotonic_ns)

    def propose(self, message: dict[str, Any], *, now: float) -> dict[str, Any] | None:
        self._identity(message)
        if self.completed:
            raise ValueError("episode already committed")
        if self.goal_observer is None or not self.goal_observer.last_valid_receipt_monotonic_ns:
            raise ValueError("Gazebo pose source is not ready for the active episode")
        if set(message) != {"run_id", "arm_id", "episode_id", "scenario_instance_id",
                            "event_id", "outcome", "evidence_ref", "observation_stamp_ns"}:
            raise ValueError("invalid terminal candidate schema")
        candidate = TerminalCandidate(message["event_id"], message["episode_id"],
                                      message["scenario_instance_id"], message["outcome"],
                                      message["evidence_ref"], message["observation_stamp_ns"])
        if self.candidate is not None and candidate != self.candidate:
            self.failed = True
            raise ValueError("conflicting terminal candidate")
        if self.session is None:
            assert self.arm is not None and self.goal_observer is not None
            self.session = TerminalAuthoritySession(
                goal_observer=self.goal_observer, producer_id=self.producer_id,
                receiver_id=self.receiver_id,
                deadline=now + float(self.arm["handshake_timeout_s"]),
                max_goal_skew_ns=self.arm["max_goal_skew_ns"])
        self.candidate = candidate
        try:
            notice = self.session.propose(candidate, now=now)
        except (TimeoutError, RuntimeError):
            self.failed = True
            raise
        return None if notice is None else self._notice_message(notice)

    def acknowledge(self, message: dict[str, Any], *, now: float) -> dict[str, Any]:
        self._identity(message)
        if set(message) != {"run_id", "arm_id", "episode_id", "scenario_instance_id", "receipt"}:
            raise ValueError("invalid terminal receipt schema")
        if self.session is None or not isinstance(message["receipt"], dict):
            raise ValueError("no terminal receipt is pending")
        body = message["receipt"]
        if set(body) != {"notice", "receiver_id"} or not isinstance(body["notice"], dict):
            raise ValueError("invalid terminal receipt")
        receipt = TerminalReceipt(TerminalNotice(**body["notice"]), body["receiver_id"])
        confirmation = self.session.acknowledge(receipt, now=now)
        return self._envelope("confirmation", confirmation=asdict(confirmation))

    def commit(self, message: dict[str, Any]) -> dict[str, Any]:
        self._identity(message)
        if set(message) != {"run_id", "arm_id", "episode_id", "scenario_instance_id", "event_id"}:
            raise ValueError("invalid terminal commit schema")
        if (self.session is None or self.session.producer is None or
                self.session.producer.receipt is None or self.candidate is None or
                message["event_id"] != self.candidate.event_id):
            raise ValueError("terminal receipt has not been acknowledged")
        self.completed = True
        return self._envelope("committed", event_id=message["event_id"])

    def poll(self, *, now: float) -> dict[str, Any] | None:
        if self.completed or self.failed:
            return None
        if self.candidate is None or self.session is None:
            if self.goal_observer is not None and self.goal_observer.evidence is not None:
                return self._envelope("goal_seen", goal_evidence=asdict(self.goal_observer.evidence))
            if self.arm is None or self.goal_observer is None:
                return None
            last = self.goal_observer.last_valid_receipt_monotonic_ns
            if not last or now - last / 1_000_000_000 > float(self.arm["handshake_timeout_s"]):
                return None
            return self._envelope("heartbeat", pose_evidence=asdict(self.goal_observer.latest_pose))
        try:
            if self.session.producer is None:
                notice = self.session.propose(self.candidate, now=now)
                if notice is not None:
                    return self._notice_message(notice)
                assert self.goal_observer is not None and self.goal_observer.latest_pose is not None
                return self._envelope("awaiting_goal", event_id=self.candidate.event_id,
                                      pose_evidence=asdict(self.goal_observer.latest_pose))
            outgoing = self.session.retry(now=now)
        except TimeoutError:
            self.failed = True
            raise
        if isinstance(outgoing, TerminalNotice):
            return self._notice_message(outgoing)
        return self._envelope("confirmation", confirmation=asdict(outgoing))


class EpisodeQuarantine:
    """Stage contiguous episode transitions for later admission or inspection.

    The caller owns durable storage for failed episodes. This object does not
    mutate replay, optimizer state, or the terminal confirmation gate.
    """

    def __init__(self, episode_id: int):
        if type(episode_id) is not int or episode_id < 1:
            raise ValueError("episode_id must be a positive integer")
        self.episode_id = episode_id
        self._transitions: list[Any] = []
        self._closed = False

    def stage(self, transition: Any) -> None:
        if self._closed:
            raise RuntimeError("episode quarantine is closed")
        if transition.episode_id != self.episode_id:
            raise ValueError("transition belongs to another episode")
        if transition.step_index != len(self._transitions):
            raise ValueError("episode transitions must be contiguous from step zero")
        transition.validate()
        self._transitions.append(transition)

    def admit(self, gate: TerminalConfirmationGate) -> tuple[Any, ...]:
        if self._closed:
            raise RuntimeError("episode quarantine is closed")
        if gate.episode_id != self.episode_id or gate.admitted_outcome is None:
            raise ValueError("episode terminal handshake is not confirmed")
        if not self._transitions:
            raise ValueError("cannot admit an empty episode")
        expected = {"GOAL": "success", "COLLISION": "collision", "TIMEOUT": "timeout"}
        if self._transitions[-1].outcome != expected[gate.admitted_outcome]:
            raise ValueError("terminal transition disagrees with confirmed outcome")
        if any(t.outcome != "running" for t in self._transitions[:-1]):
            raise ValueError("episode contains an earlier terminal transition")
        self._closed = True
        return tuple(self._transitions)

    def quarantine_for_inspection(self) -> tuple[Any, ...]:
        if self._closed:
            raise RuntimeError("episode quarantine is closed")
        self._closed = True
        return tuple(self._transitions)


def save_unverified_episode(root: Path, *, metadata: dict, transitions: tuple) -> Path:
    """Create a new inspection directory with numeric, non-pickled replay data.

    The directory is only exposed under its final name after both files have
    been written. Existing evidence is never overwritten.
    """
    root = Path(root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    final = root / f"unverified-{token}"
    staging = Path(tempfile.mkdtemp(prefix=f".pending-{token}-", dir=root))
    for transition in transitions:
        transition.validate()
    state = np.stack([t.state for t in transitions]) if transitions else np.empty((0, 22), dtype=np.float32)
    next_state = np.stack([t.next_state for t in transitions]) if transitions else np.empty((0, 22), dtype=np.float32)
    action = np.stack([t.action for t in transitions]) if transitions else np.empty((0, 2), dtype=np.float32)
    buffer = io.BytesIO()
    np.savez_compressed(
        buffer, state=state, next_state=next_state, action=action,
        reward=np.asarray([t.reward for t in transitions], dtype=np.float32),
        done=np.asarray([t.done for t in transitions], dtype=np.bool_),
        episode_id=np.asarray([t.episode_id for t in transitions], dtype=np.int64),
        step_index=np.asarray([t.step_index for t in transitions], dtype=np.int64),
        scenario_id=np.asarray([t.scenario_id for t in transitions], dtype=str),
        scenario_category=np.asarray([t.scenario_category for t in transitions], dtype=str),
        outcome=np.asarray([t.outcome for t in transitions], dtype=str),
    )
    (staging / "transitions.npz").write_bytes(buffer.getvalue())
    content = {**metadata, "status": "UNVERIFIED_NOT_ADMITTED", "transition_count": len(transitions),
               "transition_file": "transitions.npz"}
    (staging / "inspection.json").write_text(json.dumps(content, sort_keys=True, indent=2, allow_nan=False) + "\n")
    os.rename(staging, final)
    return final


class TerminalRosHandshakeMixin:
    def _send_terminal_command(self, payload: dict) -> None:
        message = String()
        message.data = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        self._terminal_publisher.publish(message)

    def _terminal_handshake_tick(self) -> None:
        client = self._terminal_client
        if client is None or self._terminal_failed:
            return
        now = time.monotonic()
        try:
            if self._terminal_goal_wait_deadline is not None and now > self._terminal_goal_wait_deadline:
                raise TimeoutError("no synchronized trainer observation after Gazebo goal signal")
            payload = client.outgoing(now=now)
            if payload is not None:
                self._send_terminal_command(payload)
        except Exception as exc:
            self._terminal_fail(f"handshake retry failed: {type(exc).__name__}: {exc}")

    def _on_terminal_authority_event(self, message: String) -> None:
        client = self._terminal_client
        if client is None or self._terminal_failed:
            return
        try:
            event = json.loads(message.data)
            changed = client.receive(event, now=time.monotonic())
            if not changed:
                return
            if client.state == "FAILED":
                self._terminal_fail(client.failure_reason or "terminal authority failed")
                return
            if client.state == "ACTIVE" and client.goal_signal is not None:
                if self._terminal_goal_wait_deadline is None:
                    self._publish_stop("Gazebo goal observed; waiting for matching observation")
                    self._terminal_goal_wait_deadline = time.monotonic() + self._terminal_timeout_s
                    self._log("info", "terminal", "goal-evidence", "received",
                              f"episode={self._episode_id}; waiting for synchronized observation")
            if client.state == "ACCEPTED":
                self._admit_confirmed_episode()
                return
            payload = client.outgoing(now=time.monotonic())
            if payload is not None:
                self._send_terminal_command(payload)
        except Exception as exc:
            self._terminal_fail(f"terminal event rejected: {type(exc).__name__}: {exc}")


class TerminalTrainerClient:
    """Retry arm, candidate, receipt and commit until confirmed or expired.

    A caller must stop the robot while terminal confirmation is pending. The
    client deliberately does not add transitions to replay or run the robot.
    """

    def __init__(self, arm: dict[str, Any], *, now: float,
                 producer_id: str = "gazebo-terminal-authority",
                 receiver_id: str = "sim09-trainer"):
        timeout = arm.get("handshake_timeout_s")
        if (isinstance(timeout, bool) or not isinstance(timeout, (float, int)) or
                not math.isfinite(timeout) or timeout <= 0 or not math.isfinite(now)):
            raise ValueError("invalid handshake timeout or clock")
        self.arm = dict(arm)
        self.timeout = float(timeout)
        self.producer_id, self.receiver_id = producer_id, receiver_id
        self.deadline = now + self.timeout
        self.state = "WAIT_ARM"
        self.gate: TerminalConfirmationGate | None = None
        self.candidate: dict[str, Any] | None = None
        self.receipt: TerminalReceipt | None = None
        self.goal_signal: dict[str, Any] | None = None
        self.goal_confirmation_evidence: dict[str, Any] | None = None
        self.latest_gazebo_pose: dict[str, Any] | None = None
        self.failure_reason: str | None = None
        self.last_authority_receipt_at: float | None = None

    def _identity(self) -> dict[str, Any]:
        return {k: self.arm[k] for k in ("run_id", "arm_id", "episode_id", "scenario_instance_id")}

    def _check_time(self, now: float) -> None:
        if not math.isfinite(now):
            raise ValueError("monotonic time must be finite")
        if self.state == "FAILED":
            raise RuntimeError(self.failure_reason or "terminal handshake failed")
        if (self.state == "ACTIVE" and self.last_authority_receipt_at is not None and
                now - self.last_authority_receipt_at > self.timeout):
            self.fail("terminal authority heartbeat timed out")
            raise TimeoutError(self.failure_reason)
        if self.state not in {"ACTIVE", "ACCEPTED"} and now > self.deadline:
            self.fail("terminal handshake timed out")
            raise TimeoutError(self.failure_reason)

    def fail(self, reason: str) -> None:
        self.failure_reason = str(reason)
        self.state = "FAILED"
        if self.gate is not None:
            self.gate.fail()

    def _validate_goal_evidence(self, evidence: Any, *, expected_digest: str | None = None,
                                candidate_stamp_ns: int | None = None,
                                require_goal: bool = True) -> None:
        if not isinstance(evidence, dict):
            raise ValueError("goal notice lacks the Gazebo pose details")
        digest = evidence.get("pose_sha256")
        if (not isinstance(digest, str) or len(digest) != 64 or
                any(c not in "0123456789abcdef" for c in digest) or
                (expected_digest is not None and digest != expected_digest)):
            raise ValueError("invalid Gazebo pose evidence reference")
        if (evidence.get("episode_id") != self.arm["episode_id"] or
                evidence.get("scenario_instance_id") != self.arm["scenario_instance_id"]):
            raise ValueError("Gazebo goal evidence identity mismatch")
        stamp = evidence.get("source_stamp_ns")
        if (type(stamp) is not int or stamp <= 0 or
                (candidate_stamp_ns is not None and
                 abs(stamp - candidate_stamp_ns) > self.arm["max_goal_skew_ns"])):
            raise ValueError("Gazebo goal evidence is not synchronized")
        robot_xy, goal_xy = evidence.get("robot_xy"), evidence.get("goal_xy")
        if (not isinstance(robot_xy, (tuple, list)) or not isinstance(goal_xy, (tuple, list)) or
                len(robot_xy) != 2 or len(goal_xy) != 2 or
                not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                        for v in (*robot_xy, *goal_xy))):
            raise ValueError("invalid Gazebo goal pose details")
        distance = math.dist(robot_xy, goal_xy)
        reported = evidence.get("center_distance_m")
        if (not isinstance(reported, (int, float)) or isinstance(reported, bool) or
                not math.isfinite(reported) or not math.isclose(distance, reported, rel_tol=1e-9, abs_tol=1e-9)):
            raise ValueError("Gazebo pose distance is inconsistent")
        if ((require_goal and distance > self.arm["goal_threshold_m"]) or
                math.dist(goal_xy, (self.arm["goal_x"], self.arm["goal_y"])) > self.arm["goal_pose_tolerance_m"]):
            raise ValueError("Gazebo pose does not establish the configured goal")

    def begin_terminal(self, *, event_id: str, outcome: str, evidence_ref: str,
                       observation_stamp_ns: int, now: float) -> None:
        if self.state != "ACTIVE":
            raise ValueError("episode is not armed or already has a terminal candidate")
        self.deadline = now + self.timeout
        self.gate = TerminalConfirmationGate(
            episode_id=self.arm["episode_id"], scenario_instance_id=self.arm["scenario_instance_id"],
            receiver_id=self.receiver_id, producer_id=self.producer_id, deadline=self.deadline)
        self.candidate = {**self._identity(), "event_id": event_id, "outcome": outcome,
                          "evidence_ref": evidence_ref, "observation_stamp_ns": observation_stamp_ns}
        # Validate fields before publishing.
        TerminalNotice(event_id, self.arm["episode_id"], self.arm["scenario_instance_id"],
                       outcome, evidence_ref)
        if type(observation_stamp_ns) is not int or observation_stamp_ns <= 0:
            raise ValueError("candidate observation stamp must be positive")
        self.state = "WAIT_NOTICE"

    def outgoing(self, *, now: float) -> dict[str, Any] | None:
        self._check_time(now)
        if self.state == "WAIT_ARM":
            return {"kind": "arm", "data": self.arm}
        if self.state == "WAIT_NOTICE":
            return {"kind": "candidate", "data": self.candidate}
        if self.state == "WAIT_CONFIRMATION":
            return {"kind": "receipt", "data": {**self._identity(), "receipt": asdict(self.receipt)}}
        if self.state == "WAIT_COMMIT":
            return {"kind": "commit", "data": {**self._identity(), "event_id": self.candidate["event_id"]}}
        return None

    def receive(self, message: dict[str, Any], *, now: float) -> bool:
        """Handle a source event; stale events from other episodes are ignored."""
        self._check_time(now)
        if not isinstance(message, dict) or any(message.get(k) != v for k, v in self._identity().items()):
            return False
        kind = message.get("kind")
        if kind == "fault":
            self.fail(f"terminal authority fault: {message.get('reason', 'unknown')}")
            return True
        if kind == "armed" and self.state == "WAIT_ARM":
            self.state = "ACTIVE"
            self.last_authority_receipt_at = now
            return True
        if kind == "heartbeat" and self.state == "ACTIVE":
            try:
                self._validate_goal_evidence(message.get("pose_evidence"), require_goal=False)
                self.latest_gazebo_pose = dict(message["pose_evidence"])
            except (KeyError, TypeError, ValueError) as exc:
                self.fail(str(exc))
                raise
            self.last_authority_receipt_at = now
            return True
        if kind == "awaiting_goal" and self.state == "WAIT_NOTICE":
            if self.candidate is None or message.get("event_id") != self.candidate["event_id"]:
                return False
            try:
                self._validate_goal_evidence(message.get("pose_evidence"), require_goal=False)
                self.latest_gazebo_pose = dict(message["pose_evidence"])
            except (KeyError, TypeError, ValueError) as exc:
                self.fail(str(exc))
                raise
            return True
        if kind == "goal_seen" and self.state == "ACTIVE":
            try:
                self._validate_goal_evidence(message.get("goal_evidence"))
                if (self.goal_signal is None or
                        message["goal_evidence"]["source_stamp_ns"] > self.goal_signal["source_stamp_ns"]):
                    self.goal_signal = dict(message["goal_evidence"])
                self.last_authority_receipt_at = now
                return True
            except (KeyError, TypeError, ValueError) as exc:
                self.fail(str(exc))
                raise
        if kind == "notice" and self.state in {"WAIT_NOTICE", "WAIT_CONFIRMATION"}:
            try:
                notice = TerminalNotice(**message["notice"])
                if (self.candidate is None or notice.event_id != self.candidate["event_id"] or
                        notice.outcome != self.candidate["outcome"]):
                    raise ValueError("terminal notice disagrees with candidate")
                if notice.outcome == "GOAL":
                    prefix = "gazebo-pose-sha256:"
                    digest = notice.evidence_ref.removeprefix(prefix)
                    if (not notice.evidence_ref.startswith(prefix) or len(digest) != 64 or
                            any(c not in "0123456789abcdef" for c in digest)):
                        raise ValueError("goal notice lacks Gazebo pose evidence")
                    self._validate_goal_evidence(message.get("goal_evidence"), expected_digest=digest,
                                                 candidate_stamp_ns=self.candidate["observation_stamp_ns"])
                    self.goal_confirmation_evidence = dict(message["goal_evidence"])
                assert self.gate is not None
                self.receipt = self.gate.receive(notice, now=now)
                self.state = "WAIT_CONFIRMATION"
                return True
            except (KeyError, TypeError, ValueError) as exc:
                self.fail(str(exc))
                raise
        if kind == "confirmation" and self.state in {"WAIT_CONFIRMATION", "WAIT_COMMIT"}:
            try:
                body = message["confirmation"]
                receipt_data = body["receipt"]
                receipt = TerminalReceipt(TerminalNotice(**receipt_data["notice"]),
                                          receipt_data["receiver_id"])
                confirmation = ReceiptConfirmation(receipt, body["producer_id"])
                assert self.gate is not None
                self.gate.confirm(confirmation, now=now)
                self.state = "WAIT_COMMIT"
                return True
            except (KeyError, TypeError, ValueError) as exc:
                self.fail(str(exc))
                raise
        if kind == "committed" and self.state == "WAIT_COMMIT":
            if self.candidate is None or message.get("event_id") != self.candidate["event_id"]:
                self.fail("terminal commit identity mismatch")
                raise ValueError(self.failure_reason)
            self.state = "ACCEPTED"
            return True
        return False

    @property
    def admitted_outcome(self) -> str | None:
        if self.state != "ACCEPTED" or self.gate is None:
            return None
        return self.gate.admitted_outcome


# ROS and Gazebo bindings used by the episode node.
import random
import site
import subprocess
import sys
import traceback
import xml.etree.ElementTree as ET
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Optional
_SYSTEM_DIST_PACKAGES = Path("/usr/lib/python3/dist-packages")
if _SYSTEM_DIST_PACKAGES.is_dir():
    site.addsitedir(str(_SYSTEM_DIST_PACKAGES))
try:
    from gz.transport import Node as GazeboTransportNode
except ModuleNotFoundError:
    from gz.transport13 import Node as GazeboTransportNode
try:
    from gz.msgs.boolean_pb2 import Boolean as GazeboBoolean
    from gz.msgs.pose_v_pb2 import Pose_V as GazeboPoseVector
    from gz.msgs.world_control_pb2 import WorldControl as GazeboWorldControl
    from gz.msgs.entity_pb2 import Entity as GazeboEntity
    from gz.msgs.entity_factory_pb2 import EntityFactory as GazeboEntityFactory
except ModuleNotFoundError:
    from gz.msgs10.boolean_pb2 import Boolean as GazeboBoolean
    from gz.msgs10.pose_v_pb2 import Pose_V as GazeboPoseVector
    from gz.msgs10.world_control_pb2 import WorldControl as GazeboWorldControl
    from gz.msgs10.entity_pb2 import Entity as GazeboEntity
    from gz.msgs10.entity_factory_pb2 import EntityFactory as GazeboEntityFactory
import rclpy
from geometry_msgs.msg import Point, Pose2D, Twist
from nav_msgs.msg import Odometry
from ros_gz_interfaces.msg import Contacts
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from qbot2e_sim.msg import QbotObservation
from core.gazebo_interface import ScenePoseVerificationError, verify_materialized_pose_info
from core.metrics import TrialEvent, encode_trial_event
from core.scenario_manager import ApprovedPoolSampler, FixedScenarioSampler, ScenarioSampler, sample_randomized_spawn, nearest_dynamic_distance, load_s8_runtime_scenario, pool_environment_signature, ScenarioManager, ScenarioContractError, load_binding, DynamicPath, ObstaclePose, ScenarioSpec
from core.autonomous_collection import HeldRandomExplorationPolicy
from core.reward import RewardConfig, compute_reward
from core.replay_buffer import EpisodeRecord, EpisodeReplayBuffer, Transition
from core.gazebo_interface import circle_intersects_oriented_box, contact_collision_reason, contact_matches_collision_geometry
ReadinessObservationSample = ObservationSample
ReadinessOdomSample = OdomSample


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1.0e-12 or not math.isfinite(norm):
        raise ValueError("invalid odometry quaternion")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class TLD3EpisodeManager(Node):
    """Run scenario episodes and collect episode-safe replay transitions."""

    def __init__(
        self,
        *,
        node_name: str = "qbot_tld3_episode_manager",
        training_enabled: bool = False,
        runtime_label: Optional[str] = None,
    ) -> None:
        super().__init__(node_name)
        self._runtime_label = runtime_label or (
            "simulation-08" if training_enabled else "simulation-07"
        )
        self._training_enabled = bool(training_enabled)

        self.declare_parameter("world_name", "lab")
        self.declare_parameter("scenario_file", "")
        self.declare_parameter("fixed_s8_scenario_instance_id", "")
        self.declare_parameter("fixed_s8_manifest", "")
        self.declare_parameter("fixed_s8_materialization_index", "")
        self.declare_parameter("fixed_s8_handoff_index", "")
        self.declare_parameter("fixed_s8_world_path", "")
        # Approved-pool mode selects a certified TRAIN_POOL entry through the
        # catalog.  The launch world must be that entry's immutable materialized
        # world; this process never claims to hot-swap Gazebo geometry.
        # Training must opt into the authoritative catalog explicitly.  Its
        # required paths deliberately have no guessed fallback to the legacy
        # YAML sampler.
        self.declare_parameter("approved_pool_enabled", True)
        self.declare_parameter("approved_pool_manifest", "")
        self.declare_parameter("approved_pool_materialization_index", "")
        self.declare_parameter("approved_pool_world_path", "")
        self.declare_parameter("obstacle_count_schedule_enabled", False)
        self.declare_parameter("runtime_preflight_only", False)
        self.declare_parameter("fixed_s8_use_loaded_world_for_first_episode", False)
        self.declare_parameter("handler_reset_authority_enabled", False)
        self.declare_parameter("handler_readiness_only", False)
        self.declare_parameter("handler_scenario_purpose", "PILOT")
        self.declare_parameter("observation_topic", "/qbot2e/observation")
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("goal_topic", "/qbot2e/training_goal")
        self.declare_parameter("use_gazebo_world_pose", False)
        self.declare_parameter("world_goal_topic", "/qbot2e/training_goal_world")
        self.declare_parameter("maximum_gazebo_pose_age_s", 0.5)
        self.declare_parameter("odom_origin_topic", "/qbot2e/episode_odom_origin")
        self.declare_parameter("command_topic", "/cmd_vel")
        self.declare_parameter("contact_topic", "/qbot2e/contacts")
        self.declare_parameter("goal_marker_entity", "")
        self.declare_parameter("episode_event_topic", "/qbot2e/episode_event")
        self.declare_parameter("handler_readiness_evidence_enabled", False)
        self.declare_parameter("handler_readiness_evidence_topic", "/qbot2e/scenario_readiness_evidence")
        self.declare_parameter("handler_goal_distance_tolerance_m", 0.35)
        self.declare_parameter("trial_event_topic", "/qbot2e/trial_event")
        self.declare_parameter("controller_name", "tld3")
        self.declare_parameter("success_marker_entity", "success_event_marker")
        self.declare_parameter("collision_marker_entity", "collision_event_marker")
        self.declare_parameter("timeout_marker_entity", "timeout_event_marker")
        self.declare_parameter("terminal_bell_enabled", True)
        self.declare_parameter("robot_entity_name", "qbot2e")
        self.declare_parameter("robot_reset_z_m", 0.01)
        self.declare_parameter("control_rate_hz", 10.0)
        self.declare_parameter("action_hold_steps", 5)
        self.declare_parameter("minimum_linear_speed_mps", 0.05)
        self.declare_parameter("maximum_linear_speed_mps", 0.50)
        self.declare_parameter("maximum_angular_speed_radps", 1.57)
        self.declare_parameter("goal_threshold_m", 0.15)
        self.declare_parameter("reward_goal", 30.0)
        self.declare_parameter("reward_collision", -20.0)
        self.declare_parameter("reward_progress_gain", 15.0)
        self.declare_parameter("reward_mode", "SIMPLE_STATIC_V1")
        self.declare_parameter("laser_critical_distance_m", 0.30)
        self.declare_parameter("laser_safe_distance_m", 0.80)
        self.declare_parameter("laser_maximum_penalty", 1.0)
        self.declare_parameter("reward_timeout", 0.0)
        self.declare_parameter("dynamic_clearance_gain", 0.0)
        self.declare_parameter("dynamic_influence_distance_m", 1.20)
        self.declare_parameter("maximum_episode_steps", 300)
        self.declare_parameter("robot_radius_m", 0.175)
        self.declare_parameter("world_half_extent_m", 2.50)
        self.declare_parameter("obstacle_size_x_m", 1.00)
        self.declare_parameter("obstacle_size_y_m", 0.40)
        self.declare_parameter("scenario_seed", 20260807)
        self.declare_parameter("exploration_seed", 20260807)
        self.declare_parameter("replay_capacity", 100000)
        self.declare_parameter("history_length", 6)
        self.declare_parameter("snapshot_every_episodes", 5)
        self.declare_parameter("snapshot_path", "~/.ros/qbot2e_tld3/simulation_07_replay.npz")
        self.declare_parameter("maximum_episodes", 0)
        self.declare_parameter("reset_settle_s", 1.0)
        self.declare_parameter("reset_odom_tolerance_m", 0.20)
        self.declare_parameter("reset_yaw_tolerance_rad", 0.25)
        self.declare_parameter("dynamic_update_rate_hz", 2.0)
        self.declare_parameter("inter_episode_delay_s", 0.50)
        self.declare_parameter("spawn_position_jitter_m", 0.0)
        self.declare_parameter("spawn_minimum_offset_m", 0.05)
        self.declare_parameter("spawn_sample_attempts", 200)
        self.declare_parameter("world_reset_timeout_ms", 5000)
        self.declare_parameter("world_reset_attempts", 3)
        self.declare_parameter("world_reset_retry_delay_s", 0.50)
        self.declare_parameter("pose_batch_timeout_ms", 4000)
        self.declare_parameter("pose_batch_attempts", 3)
        self.declare_parameter("pose_batch_retry_delay_s", 0.25)

        self._world = str(self.get_parameter("world_name").value)
        self._scenario_file = str(self.get_parameter("scenario_file").value).strip()
        fixed_s8_id = str(self.get_parameter("fixed_s8_scenario_instance_id").value).strip()
        fixed_s8_manifest = str(self.get_parameter("fixed_s8_manifest").value).strip()
        fixed_s8_index = str(self.get_parameter("fixed_s8_materialization_index").value).strip()
        fixed_s8_handoff_index = str(self.get_parameter("fixed_s8_handoff_index").value).strip()
        fixed_s8_world = str(self.get_parameter("fixed_s8_world_path").value).strip()
        approved_pool_enabled = bool(self.get_parameter("approved_pool_enabled").value)
        approved_pool_manifest = str(self.get_parameter("approved_pool_manifest").value).strip()
        approved_pool_index = str(self.get_parameter("approved_pool_materialization_index").value).strip()
        approved_pool_world = str(self.get_parameter("approved_pool_world_path").value).strip()
        obstacle_schedule_enabled = bool(self.get_parameter("obstacle_count_schedule_enabled").value)
        self._runtime_preflight_only = bool(
            self.get_parameter("runtime_preflight_only").value
        )
        self._fixed_s8_use_loaded_world_for_first_episode = bool(
            self.get_parameter("fixed_s8_use_loaded_world_for_first_episode").value
        )
        self._handler_reset_authority_enabled = bool(
            self.get_parameter("handler_reset_authority_enabled").value
        )
        self._handler_readiness_only = bool(
            self.get_parameter("handler_readiness_only").value
        )
        self._handler_scenario_purpose = str(
            self.get_parameter("handler_scenario_purpose").value
        ).strip().upper()
        if self._fixed_s8_use_loaded_world_for_first_episode and not fixed_s8_id:
            raise ValueError(
                "fixed_s8_use_loaded_world_for_first_episode requires fixed-S8 mode"
            )
        self._observation_topic = str(self.get_parameter("observation_topic").value)
        self._odom_topic = str(self.get_parameter("odom_topic").value)
        self._goal_topic = str(self.get_parameter("goal_topic").value)
        self._use_gazebo_world_pose = bool(self.get_parameter("use_gazebo_world_pose").value)
        self._world_goal_topic = str(self.get_parameter("world_goal_topic").value).strip()
        self._maximum_gazebo_pose_age_s = float(self.get_parameter("maximum_gazebo_pose_age_s").value)
        if (self._use_gazebo_world_pose and not self._world_goal_topic) or (
                not math.isfinite(self._maximum_gazebo_pose_age_s) or self._maximum_gazebo_pose_age_s <= 0):
            raise ValueError("Gazebo world pose requires a world goal topic and positive pose freshness limit")
        self._odom_origin_topic = str(self.get_parameter("odom_origin_topic").value)
        self._command_topic = str(self.get_parameter("command_topic").value)
        self._contact_topic = str(self.get_parameter("contact_topic").value)
        self._goal_marker_entity = str(
            self.get_parameter("goal_marker_entity").value
        ).strip()
        self._episode_event_topic = str(self.get_parameter("episode_event_topic").value)
        self._handler_readiness_evidence_enabled = bool(
            self.get_parameter("handler_readiness_evidence_enabled").value
        )
        self._handler_readiness_evidence_topic = str(
            self.get_parameter("handler_readiness_evidence_topic").value
        )
        self._handler_goal_distance_tolerance = float(
            self.get_parameter("handler_goal_distance_tolerance_m").value
        )
        self._trial_event_topic = str(
            self.get_parameter("trial_event_topic").value
        )
        self._controller_name = str(
            self.get_parameter("controller_name").value
        ).strip().lower()
        self._event_marker_entities = {
            "success": str(self.get_parameter("success_marker_entity").value).strip(),
            "collision": str(self.get_parameter("collision_marker_entity").value).strip(),
            "timeout": str(self.get_parameter("timeout_marker_entity").value).strip(),
        }
        self._terminal_bell_enabled = bool(self.get_parameter("terminal_bell_enabled").value)
        self._robot_entity_name = str(self.get_parameter("robot_entity_name").value).strip()
        self._robot_reset_z = float(self.get_parameter("robot_reset_z_m").value)
        self._control_rate = float(self.get_parameter("control_rate_hz").value)
        self._action_hold_steps = int(self.get_parameter("action_hold_steps").value)
        self._v_min = float(self.get_parameter("minimum_linear_speed_mps").value)
        self._v_max = float(self.get_parameter("maximum_linear_speed_mps").value)
        self._w_max = float(self.get_parameter("maximum_angular_speed_radps").value)
        self._goal_threshold = float(self.get_parameter("goal_threshold_m").value)
        self._max_steps = int(self.get_parameter("maximum_episode_steps").value)
        self._robot_radius = float(self.get_parameter("robot_radius_m").value)
        self._world_half_extent = float(self.get_parameter("world_half_extent_m").value)
        self._obstacle_size_x = float(self.get_parameter("obstacle_size_x_m").value)
        self._obstacle_size_y = float(self.get_parameter("obstacle_size_y_m").value)
        self._history_length = int(self.get_parameter("history_length").value)
        self._snapshot_every = int(self.get_parameter("snapshot_every_episodes").value)
        self._snapshot_path = str(self.get_parameter("snapshot_path").value)
        self._maximum_episodes = int(self.get_parameter("maximum_episodes").value)
        self._reset_settle_s = float(self.get_parameter("reset_settle_s").value)
        self._reset_odom_tolerance = float(self.get_parameter("reset_odom_tolerance_m").value)
        self._reset_yaw_tolerance = float(self.get_parameter("reset_yaw_tolerance_rad").value)
        self._dynamic_update_rate = float(self.get_parameter("dynamic_update_rate_hz").value)
        self._inter_episode_delay = float(self.get_parameter("inter_episode_delay_s").value)
        self._spawn_position_jitter = float(
            self.get_parameter("spawn_position_jitter_m").value
        )
        self._spawn_minimum_offset = float(
            self.get_parameter("spawn_minimum_offset_m").value
        )
        self._spawn_sample_attempts = int(
            self.get_parameter("spawn_sample_attempts").value
        )
        self._world_reset_timeout_ms = int(
            self.get_parameter("world_reset_timeout_ms").value
        )
        self._world_reset_attempts = int(
            self.get_parameter("world_reset_attempts").value
        )
        self._world_reset_retry_delay = float(
            self.get_parameter("world_reset_retry_delay_s").value
        )
        self._pose_batch_timeout_ms = int(
            self.get_parameter("pose_batch_timeout_ms").value
        )
        self._pose_batch_attempts = int(
            self.get_parameter("pose_batch_attempts").value
        )
        self._pose_batch_retry_delay = float(
            self.get_parameter("pose_batch_retry_delay_s").value
        )

        if not self._scenario_file and not fixed_s8_id and not approved_pool_enabled:
            raise ValueError("scenario_file parameter is required")
        if approved_pool_enabled and fixed_s8_id:
            raise ValueError("approved_pool_enabled and fixed_s8_scenario_instance_id are mutually exclusive")
        if approved_pool_enabled and not all((approved_pool_manifest, approved_pool_index, approved_pool_world)):
            raise ValueError(
                "approved_pool_enabled requires approved manifest, materialization index, and launch world path"
            )
        if fixed_s8_id and not all((fixed_s8_manifest, fixed_s8_index, fixed_s8_world)):
            raise ValueError(
                "fixed S8 mode requires manifest, materialization index, and launch world path"
            )
        if approved_pool_enabled and self._handler_reset_authority_enabled:
            raise ValueError("approved pool training does not support the fixed-S8 handler reset authority")
        if self._handler_reset_authority_enabled and not all(
            (fixed_s8_id, fixed_s8_manifest, fixed_s8_index, fixed_s8_handoff_index, fixed_s8_world)
        ):
            raise ValueError(
                "handler reset authority requires fixed S8 ID, manifest, handoff index, "
                "materialization index, and launch world"
            )
        if self._handler_reset_authority_enabled and not self._handler_readiness_evidence_enabled:
            raise ValueError("handler reset authority requires handler readiness evidence")
        if self._handler_readiness_only and not self._handler_reset_authority_enabled:
            raise ValueError("handler_readiness_only requires handler reset authority")
        active_eval_handler = (
            self._runtime_label == "simulation-09-eval"
            and self._handler_reset_authority_enabled
            and not self._handler_readiness_only
            and self._handler_scenario_purpose == "EVAL"
        )
        if self._handler_scenario_purpose != "PILOT" and not (
            (self._handler_reset_authority_enabled and self._handler_readiness_only)
            or active_eval_handler
        ):
            raise ValueError(
                "active read-only handler execution is permitted only for simulation-09-eval/EVAL"
            )
        if self._control_rate <= 0.0 or self._action_hold_steps <= 0:
            raise ValueError("control rate and action_hold_steps must be positive")
        if not 0.0 <= self._v_min <= self._v_max:
            raise ValueError("require 0 <= minimum linear speed <= maximum")
        if self._w_max <= 0.0 or self._max_steps <= 0:
            raise ValueError("angular limit and maximum_episode_steps must be positive")
        if not math.isfinite(self._goal_threshold) or self._goal_threshold <= 0.0:
            raise ValueError("goal_threshold_m must be finite and positive")
        if (not math.isfinite(self._handler_goal_distance_tolerance)
                or self._handler_goal_distance_tolerance < 0.0):
            raise ValueError("handler_goal_distance_tolerance_m must be finite and non-negative")
        if self._dynamic_update_rate <= 0.0 or self._reset_settle_s < 0.0:
            raise ValueError("dynamic update rate must be positive and reset settle time non-negative")
        if self._inter_episode_delay < 0.0 or self._spawn_position_jitter < 0.0:
            raise ValueError("episode delay and spawn jitter must be non-negative")
        if self._spawn_minimum_offset < 0.0 or self._spawn_sample_attempts <= 0:
            raise ValueError("spawn minimum offset must be non-negative and attempts positive")
        if (
            self._spawn_position_jitter > 0.0
            and self._spawn_minimum_offset >= math.sqrt(2.0) * self._spawn_position_jitter
        ):
            raise ValueError("spawn_minimum_offset_m exceeds the sampled spawn region")
        if self._world_reset_timeout_ms <= 0 or self._world_reset_attempts <= 0:
            raise ValueError("world reset timeout and attempts must be positive")
        if self._world_reset_retry_delay < 0.0:
            raise ValueError("world reset retry delay must be non-negative")
        if self._pose_batch_timeout_ms <= 0 or self._pose_batch_attempts <= 0:
            raise ValueError("pose-batch timeout and attempts must be positive")
        if self._pose_batch_retry_delay < 0.0:
            raise ValueError("pose-batch retry delay must be non-negative")

        # One persistent Gazebo Transport client serves every world-control and
        # pose-vector request for the lifetime of this training process.
        self._gz_transport_node = GazeboTransportNode()
        self._gz_request_lock = threading.Lock()
        self._gazebo_pose_condition = threading.Condition()
        self._latest_gazebo_pose_vector: Optional[GazeboPoseVector] = None
        self._latest_gazebo_pose_receipt_ns = 0

        reward_config = RewardConfig(
            reward_mode=str(self.get_parameter("reward_mode").value),
            goal_reward=float(self.get_parameter("reward_goal").value),
            collision_reward=float(self.get_parameter("reward_collision").value),
            progress_gain=float(self.get_parameter("reward_progress_gain").value),
            timeout_reward=float(self.get_parameter("reward_timeout").value),
            laser_critical_distance_m=float(self.get_parameter("laser_critical_distance_m").value),
            laser_safe_distance_m=float(self.get_parameter("laser_safe_distance_m").value),
            laser_maximum_penalty=float(self.get_parameter("laser_maximum_penalty").value),
            dynamic_clearance_gain=float(self.get_parameter("dynamic_clearance_gain").value),
            dynamic_influence_distance_m=float(
                self.get_parameter("dynamic_influence_distance_m").value
            ),
        )
        reward_config.validate()
        self._reward_config = reward_config

        scenario_seed = int(self.get_parameter("scenario_seed").value)
        self._scenario_seed = scenario_seed
        exploration_seed = int(self.get_parameter("exploration_seed").value)
        self._fixed_s8_runtime = None
        self._handler_reset_authority: Optional[Sim09HandlerResetAuthority] = None
        self._handler_scenario_ready = None
        if approved_pool_enabled:
            try:
                manager = ScenarioManager(
                    Path(approved_pool_manifest), Path(approved_pool_index)
                )
                sampler = ApprovedPoolSampler(Path(approved_pool_manifest), Path(approved_pool_index),
                                              scenario_seed, obstacle_schedule_enabled=obstacle_schedule_enabled)
                selected = manager.select_train(seed=scenario_seed,
                    allowed_ids=sampler.scheduled_ids(0) if obstacle_schedule_enabled else None)
                selected_id = str(selected["scenario_instance_id"])
                self._fixed_s8_runtime = load_s8_runtime_scenario(
                    manifest_path=Path(approved_pool_manifest),
                    materialization_index_path=Path(approved_pool_index),
                    scenario_instance_id=selected_id,
                    expected_world_path=Path(approved_pool_world),
                    require_contact_system=True,
                )
            except (OSError, KeyError, ScenarioContractError, ValueError) as exc:
                raise ValueError(f"approved TRAIN_POOL selection failed: {exc}") from exc
            self._scenario_sampler = sampler
            self._approved_pool_selection = {
                "scenario_instance_id": self._fixed_s8_runtime.scenario_instance_id,
                "configuration_hash": self._fixed_s8_runtime.configuration_hash,
                "catalog_hash": self._fixed_s8_runtime.catalog_sha256,
                "partition": "TRAIN_POOL",
                "selection_seed": scenario_seed,
            }
        elif fixed_s8_id:
            if self._handler_reset_authority_enabled:
                binding = load_binding(
                    manifest_path=Path(fixed_s8_manifest),
                    handoff_index_path=Path(fixed_s8_handoff_index),
                    materialization_index_path=Path(fixed_s8_index),
                    scenario_instance_id=fixed_s8_id,
                    purpose=self._handler_scenario_purpose,
                    expected_world_path=Path(fixed_s8_world),
                    require_contact_system=not self._handler_readiness_only,
                )
                self._fixed_s8_runtime = binding.runtime
                self._handler_reset_authority = Sim09HandlerResetAuthority(binding)
            else:
                self._fixed_s8_runtime = load_s8_runtime_scenario(
                    manifest_path=Path(fixed_s8_manifest),
                    materialization_index_path=Path(fixed_s8_index),
                    scenario_instance_id=fixed_s8_id,
                    expected_world_path=Path(fixed_s8_world),
                )
            self._scenario_sampler = FixedScenarioSampler(self._fixed_s8_runtime.spec)
        else:
            self._scenario_sampler = ScenarioSampler(self._scenario_file, scenario_seed)
        if not approved_pool_enabled:
            self._approved_pool_selection = None
        self._spawn_rng = random.Random(scenario_seed ^ 0x51A09)
        self._collection_exploration_policy = HeldRandomExplorationPolicy(
            seed=exploration_seed,
            minimum_linear_normalized=self._v_min / self._v_max,
            action_hold_steps=self._action_hold_steps)
        self._replay = EpisodeReplayBuffer(
            int(self.get_parameter("replay_capacity").value)
        )
        if self._handler_reset_authority is not None or approved_pool_enabled or self._use_gazebo_world_pose:
            self._gz_transport_node.subscribe(
                GazeboPoseVector,
                f"/world/{self._world}/pose/info",
                self._on_gazebo_pose_info,
            )

        goal_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._goal_publisher = self.create_publisher(Point, self._goal_topic, goal_qos)
        self._world_goal_publisher = (
            self.create_publisher(Point, self._world_goal_topic, goal_qos)
            if self._use_gazebo_world_pose else None
        )
        self._odom_origin_publisher = self.create_publisher(Pose2D, self._odom_origin_topic, goal_qos)
        self._episode_event_publisher = self.create_publisher(
            String, self._episode_event_topic, goal_qos
        )
        self._handler_readiness_publisher = self.create_publisher(
            String, self._handler_readiness_evidence_topic, goal_qos
        )
        self._trial_event_publisher = self.create_publisher(
            String, self._trial_event_topic, goal_qos
        )
        self._command_publisher = self.create_publisher(Twist, self._command_topic, 10)
        self._contact_collision_reason: Optional[str] = None
        self._contact_receipt_monotonic_ns: Optional[int] = None
        self._stale_contact_log_last: dict[str, float] = {}
        self._observation_subscription = self.create_subscription(
            QbotObservation,
            self._observation_topic,
            self._on_observation_guarded,
            10,
        )
        self._odom_subscription = self.create_subscription(
            Odometry,
            self._odom_topic,
            self._on_odom_guarded,
            qos_profile_sensor_data,
        )
        self._contact_subscription = self.create_subscription(
            Contacts,
            self._contact_topic,
            self._on_contact_guarded,
            qos_profile_sensor_data,
        )

        self._housekeeping_timer = None
        self._dynamic_timer = None
        if not self._runtime_preflight_only:
            self._housekeeping_timer = self.create_timer(0.10, self._housekeeping_guarded)
            self._dynamic_timer = self.create_timer(
                1.0 / self._dynamic_update_rate,
                self._dynamic_update_guarded,
            )
        # Dynamic and terminal-marker transactions remain asynchronous, but
        # share the persistent transport node created above.
        self._pose_executor = ThreadPoolExecutor(max_workers=1)
        self._dynamic_future: Optional[Future] = None
        self._feedback_future: Optional[Future] = None

        self._latest_observation: Optional[QbotObservation] = None
        self._latest_observation_receipt: Optional[float] = None
        self._odom_x: Optional[float] = None
        self._odom_y: Optional[float] = None
        self._odom_yaw: Optional[float] = None
        self._latest_odom_receipt: Optional[float] = None
        # Raw DiffDrive odometry is continuous wheel-integrated odometry.
        # Each simulation episode gets its own local origin after the robot is
        # physically reset in Gazebo.
        self._odom_origin_x: Optional[float] = None
        self._odom_origin_y: Optional[float] = None
        self._odom_origin_yaw: Optional[float] = None

        self._episode_id = 0
        self._current_scenario: Optional[ScenarioSpec] = None
        self._physical_scenario: Optional[ScenarioSpec] = None
        self._current_episode: Optional[EpisodeRecord] = None
        self._episode_active = False
        self._reset_pending = False
        self._reset_requested_at = 0.0
        self._settle_deadline = 0.0
        self._reset_warning_last = 0.0
        self._reset_goal_published_at = 0.0
        self._handler_reset_generation = 0
        self._handler_readiness_gate = (
            EpisodeReadinessGate(
                odom_tolerance_m=self._reset_odom_tolerance,
                yaw_tolerance_rad=self._reset_yaw_tolerance,
                goal_distance_tolerance_m=self._handler_goal_distance_tolerance,
            ) if self._handler_readiness_evidence_enabled else None
        )
        self._handler_observation_gate_diag_logged = False
        self._next_episode_due = time.monotonic() + 1.0
        self._episode_started_at = 0.0
        self._dynamic_xy: Optional[tuple[float, float]] = None
        self._spawn_x = 0.0
        self._spawn_y = 0.0
        self._last_collision_reason: Optional[str] = None

        self._previous_state: Optional[np.ndarray] = None
        self._previous_goal_distance: Optional[float] = None
        self._previous_dynamic_distance: Optional[float] = None
        self._previous_action: Optional[np.ndarray] = None

        self._log(
            "info",
            "startup",
            self._runtime_label,
            "ready",
            (
                f"scenario_file={self._scenario_file}, categories="
                f"{','.join(self._scenario_sampler.categories)}, "
                f"control={self._control_rate:.1f}Hz, H={self._history_length}, "
                f"replay_capacity={self._replay.capacity}"
            ),
        )
        if self._fixed_s8_runtime is not None:
            self._log(
                "info", "startup", "fixed-s8", "validated",
                (
                    f"source_id={self._fixed_s8_runtime.source_scenario_id}, "
                    f"instance_id={self._fixed_s8_runtime.scenario_instance_id}, "
                    f"configuration_hash={self._fixed_s8_runtime.configuration_hash}, "
                    f"world_sha256={self._fixed_s8_runtime.world_sha256}, "
                    f"preflight_only={self._runtime_preflight_only}"
                ),
            )
        if self._approved_pool_selection is not None:
            self._log(
                "info", "startup", "approved-pool", "selected",
                (
                    f"instance_id={self._approved_pool_selection['scenario_instance_id']}, "
                    f"configuration_hash={self._approved_pool_selection['configuration_hash']}, "
                    f"catalog_hash={self._approved_pool_selection['catalog_hash']}, "
                    f"seed={self._approved_pool_selection['selection_seed']}; "
                    "legacy scenario_file selection is disabled"
                ),
            )
        if self._handler_reset_authority is not None:
            self._log(
                "info", "startup", "scenario-handler", "single-authority",
                "fixed approved scene resets and readiness are owned by the Scenario Handler adapter; legacy sampling and pose batch are disabled",
            )
        if not self._training_enabled:
            self._log(
                "warning",
                "training",
                "optimizer",
                "disabled",
                "This stage collects warm-up replay only; TD3/TLD3 parameter updates are not running.",
            )

    def _log(self, level: str, subsystem: str, channel: str, event: str, message: str) -> None:
        if "eval" in self._runtime_label.lower():
            category = "EVALUATION"
        elif self._training_enabled:
            category = "TRAINING"
        else:
            category = "EPISODE"
        text = f"[{category}][{event.upper()}] {message}"
        logger = self.get_logger()
        if level == "debug":
            logger.debug(text)
        elif level == "info":
            logger.info(text)
        elif level in {"warning", "warn"}:
            logger.warning(text)
        elif level == "error":
            logger.error(text)
        elif level in {"fatal", "critical"}:
            logger.fatal(text)
        else:
            logger.error(f"[{category}][ERROR] unknown level={level}: {message}")

    def _log_exception(self, channel: str, error: BaseException) -> None:
        trace = " | ".join(
            line.strip()
            for line in traceback.format_exception(type(error), error, error.__traceback__)
            if line.strip()
        )
        self._log(
            "error",
            "process",
            channel,
            "exception",
            f"{type(error).__name__}: {error}; traceback={trace}",
        )

    def _on_odom_guarded(self, message: Odometry) -> None:
        try:
            p = message.pose.pose.position
            q = message.pose.pose.orientation
            values = [float(p.x), float(p.y), float(q.x), float(q.y), float(q.z), float(q.w)]
            if not all(math.isfinite(v) for v in values):
                raise ValueError("non-finite odometry")
            self._odom_x = values[0]
            self._odom_y = values[1]
            self._odom_yaw = yaw_from_quaternion(*values[2:])
            self._latest_odom_receipt = time.monotonic()
            self._record_handler_odom(message, self._latest_odom_receipt)
        except Exception as error:
            self._log_exception("odom-callback", error)

    def _on_gazebo_pose_info(self, message: GazeboPoseVector) -> None:
        """Keep one independently delivered Gazebo scene snapshot."""
        with self._gazebo_pose_condition:
            self._latest_gazebo_pose_vector = message
            self._latest_gazebo_pose_receipt_ns = time.monotonic_ns()
            self._gazebo_pose_condition.notify_all()

    def _on_observation_guarded(self, message: QbotObservation) -> None:
        try:
            self._on_observation(message)
        except Exception as error:
            self._log_exception("observation-callback", error)
            self._publish_stop("observation callback failure")

    def _on_contact_guarded(self, message: Contacts) -> None:
        try:
            self._on_contact(message)
        except Exception as error:
            self._log_exception("contact-callback", error)
            terminal_fail = getattr(self, "_terminal_fail", None)
            if getattr(self, "_training_dynamic_pose_buffer", None) is not None and callable(terminal_fail):
                terminal_fail(f"dynamic contact evidence failure: {type(error).__name__}: {error}")
            else:
                self._publish_stop("contact callback failure")

    def _on_contact(self, message: Contacts) -> None:
        # Reject startup and previous-episode traffic. Reset-pending or active
        # state is the causal window in which physical contact is meaningful.
        if not (self._reset_pending or self._episode_active) or not message.contacts:
            return
        base = f"{self._robot_entity_name}::base_link::base_collision"
        reason = contact_collision_reason(
            (
                (contact.collision1.name, contact.collision2.name)
                for contact in message.contacts
            ),
            robot_base_collision=base,
        )
        if reason is None:
            return
        # Moving-box episodes use the same time-aligned pose buffer as the
        # expert authority. Gazebo contact remains the collision authority;
        # stale static start geometry must not veto a moving-box contact.
        dynamic_buffer = getattr(self, "_training_dynamic_pose_buffer", None)
        dynamic_contact = (dynamic_buffer is not None and
                           contact_matches_collision_geometry(
                               reason, f"obstacle:{dynamic_buffer.obstacle_name}"))
        if dynamic_contact:
            stamp = int(message.header.stamp.sec) * 1_000_000_000 + int(message.header.stamp.nanosec)
            if stamp <= 0:
                raise RuntimeError("moving-box contact lacks a valid source timestamp")
            if dynamic_buffer.match(stamp) is None:
                if getattr(self, "_pending_dynamic_contact", None) is None:
                    self._pending_dynamic_contact = message
                    self._pending_dynamic_contact_deadline = time.monotonic() + self._terminal_timeout_s
                    self._publish_stop("moving-box contact awaiting synchronized pose")
                return
            geometry_reason = f"obstacle:{dynamic_buffer.obstacle_name}"
        else:
            geometry_reason = self._collision_geometry_reason_now()
        if not contact_matches_collision_geometry(reason, geometry_reason):
            now = time.monotonic()
            if now - self._stale_contact_log_last.get(reason, -math.inf) >= 1.0:
                self._stale_contact_log_last[reason] = now
                self._log(
                    "warning", "collision", "contact", "stale-ignored",
                    f"reported={reason}; current_geometry={geometry_reason}",
                )
            return
        # Gazebo publishes the same persistent contact on every physics tick.
        # Keep the first receipt as the collision evidence and publish the
        # immediate stop once; repeated identical messages must not flood logs
        # or command traffic while a terminal transition is being closed.
        if self._contact_collision_reason == reason:
            return
        self._contact_collision_reason = reason
        self._contact_receipt_monotonic_ns = time.monotonic_ns()
        # Safety stop is immediate. The next observation closes the transition
        # using the unchanged collision reward and terminal precedence.
        self._publish_stop("physical contact detected")

    def _on_observation(self, message: QbotObservation) -> None:
        now = time.monotonic()
        vector = np.asarray(message.vector, dtype=np.float32)
        if vector.shape != (22,) or not np.isfinite(vector).all():
            raise ValueError(f"invalid observation vector shape={vector.shape}")

        self._latest_observation = message
        self._latest_observation_receipt = now
        self._record_handler_observation(message, now)
        if not self._episode_active or self._current_episode is None:
            return

        current_goal_distance = float(message.goal_distance_m)
        if not math.isfinite(current_goal_distance):
            raise ValueError("goal distance is non-finite")

        if self._previous_state is None or self._previous_action is None:
            self._previous_state = vector.copy()
            self._previous_goal_distance = current_goal_distance
            self._previous_dynamic_distance = self._current_dynamic_distance()
            self._previous_action = self._choose_and_publish_action(message)
            return

        assert self._previous_goal_distance is not None
        step_index = len(self._current_episode.transitions)
        collision_reason = self._collision_reason_now()
        collision = collision_reason is not None
        self._last_collision_reason = collision_reason
        # A pose that is simultaneously inside the goal radius and colliding
        # is a collision, never a successful terminal state.
        success = current_goal_distance <= self._goal_threshold and not collision
        timeout = (step_index + 1) >= self._max_steps and not success and not collision
        episode_done = success or collision or timeout
        bootstrap_terminal = success or collision
        outcome = (
            "success" if success else "collision" if collision else "timeout" if timeout else "running"
        )

        current_dynamic_distance = self._current_dynamic_distance()
        reward = compute_reward(
            previous_goal_distance_m=self._previous_goal_distance,
            current_goal_distance_m=current_goal_distance,
            success=success,
            collision=collision,
            timeout=timeout,
            config=self._reward_config,
            previous_dynamic_distance_m=self._previous_dynamic_distance,
            current_dynamic_distance_m=current_dynamic_distance,
        )

        transition = Transition(
            state=self._previous_state.copy(),
            action=self._previous_action.copy(),
            reward=reward.total,
            next_state=vector.copy(),
            done=bootstrap_terminal,
            outcome=outcome,
            episode_id=self._current_episode.episode_id,
            scenario_id=self._current_episode.scenario.scenario_id,
            scenario_category=self._current_episode.scenario.category,
            step_index=step_index,
        )
        transition.validate()
        self._current_episode.transitions.append(transition)

        if step_index == 0 or (step_index + 1) % 25 == 0 or episode_done:
            self._log(
                "info",
                "replay",
                "transition",
                "stored",
                (
                    f"episode={self._current_episode.episode_id}, step={step_index + 1}, "
                    f"category={self._current_episode.scenario.category}, reward={reward.total:.3f}, "
                    f"progress={reward.progress:.3f}, dynamic={reward.dynamic_clearance:.3f}, "
                    f"goal_distance={current_goal_distance:.3f}m, bootstrap_terminal={bootstrap_terminal}, outcome={outcome}"
                ),
            )

        if episode_done:
            self._finish_episode(outcome)
            return

        self._previous_state = vector.copy()
        self._previous_goal_distance = current_goal_distance
        self._previous_dynamic_distance = current_dynamic_distance
        self._previous_action = self._choose_and_publish_action(message)

    def _choose_and_publish_action(self, observation: QbotObservation) -> np.ndarray:
        sampled = self._collection_exploration_policy.choose(
            float(observation.goal_angle_normalized))
        action = np.asarray(sampled.normalized, dtype=np.float32)
        command = Twist()
        command.linear.x = float(action[0] * self._v_max)
        command.angular.z = float(action[1] * self._w_max)
        self._command_publisher.publish(command)
        return action

    def _publish_stop(self, reason: str) -> None:
        self._command_publisher.publish(Twist())
        self._log("warning", "safety", "cmd-vel", "stop", reason)

    def _episode_local_pose(self) -> Optional[tuple[float, float, float]]:
        """Return the robot pose in the scenario frame using the selected source."""
        if self._use_gazebo_world_pose:
            if self._physical_scenario is None:
                return None
            with self._gazebo_pose_condition:
                vector = self._latest_gazebo_pose_vector
                receipt_ns = self._latest_gazebo_pose_receipt_ns
                if (vector is None or receipt_ns <= int(self._reset_requested_at * 1_000_000_000) or
                        time.monotonic_ns() - receipt_ns > int(self._maximum_gazebo_pose_age_s * 1_000_000_000)):
                    return None
                matches = [pose for pose in vector.pose if pose.name == self._robot_entity_name]
                if len(matches) != 1:
                    return None
                pose = matches[0]
                x, y = float(pose.position.x), float(pose.position.y)
                q = pose.orientation
                yaw = yaw_from_quaternion(float(q.x), float(q.y), float(q.z), float(q.w))
            if not math.isfinite(x) or not math.isfinite(y):
                return None
            start_yaw = self._physical_scenario.initial_yaw
            dx, dy = x - self._spawn_x, y - self._spawn_y
            c, s = math.cos(start_yaw), math.sin(start_yaw)
            return (c * dx + s * dy, -s * dx + c * dy,
                    math.atan2(math.sin(yaw - start_yaw), math.cos(yaw - start_yaw)))
        if (
            self._odom_x is None
            or self._odom_y is None
            or self._odom_yaw is None
            or self._odom_origin_x is None
            or self._odom_origin_y is None
            or self._odom_origin_yaw is None
        ):
            return None
        dx = self._odom_x - self._odom_origin_x
        dy = self._odom_y - self._odom_origin_y
        c = math.cos(self._odom_origin_yaw)
        s = math.sin(self._odom_origin_yaw)
        x_local = c * dx + s * dy
        y_local = -s * dx + c * dy
        yaw_local = math.atan2(
            math.sin(self._odom_yaw - self._odom_origin_yaw),
            math.cos(self._odom_yaw - self._odom_origin_yaw),
        )
        return x_local, y_local, yaw_local

    def _current_dynamic_distance(self) -> Optional[float]:
        if (
            self._current_scenario is None
            or self._odom_x is None
            or self._odom_y is None
        ):
            return None
        local_pose = self._episode_local_pose()
        if local_pose is None:
            return None
        return nearest_dynamic_distance(
            local_pose[0],
            local_pose[1],
            self._current_scenario,
            self._dynamic_xy,
        )

    def _episode_local_to_world(self, x: float, y: float) -> tuple[float, float]:
        """Map an episode-local point through the sampled physical start pose."""
        yaw = (
            0.0
            if self._physical_scenario is None
            else self._physical_scenario.initial_yaw
        )
        c = math.cos(yaw)
        s = math.sin(yaw)
        return (
            self._spawn_x + c * x - s * y,
            self._spawn_y + s * x + c * y,
        )

    def _collision_reason_now(self) -> Optional[str]:
        geometry_reason = self._collision_geometry_reason_now()
        if self._contact_collision_reason is None:
            return geometry_reason
        if contact_matches_collision_geometry(self._contact_collision_reason, geometry_reason):
            return self._contact_collision_reason
        # The robot or scene has moved since receipt; do not preserve a stale
        # contact as a terminal cause for the new pose.
        self._contact_collision_reason = None
        self._contact_receipt_monotonic_ns = None
        return geometry_reason

    def _collision_geometry_reason_now(self) -> Optional[str]:
        if (
            self._current_scenario is None
            or self._odom_x is None
            or self._odom_y is None
        ):
            return None

        local_pose = self._episode_local_pose()
        if local_pose is None:
            return None
        x, y, _ = local_pose
        world_x, world_y = self._episode_local_to_world(x, y)
        if world_x + self._robot_radius >= self._world_half_extent:
            return "boundary:east"
        if world_x - self._robot_radius <= -self._world_half_extent:
            return "boundary:west"
        if world_y + self._robot_radius >= self._world_half_extent:
            return "boundary:north"
        if world_y - self._robot_radius <= -self._world_half_extent:
            return "boundary:south"

        for obstacle in self._current_scenario.obstacles:
            test_pose = obstacle
            if (
                self._current_scenario.dynamic is not None
                and obstacle.name == self._current_scenario.dynamic.obstacle
                and self._dynamic_xy is not None
            ):
                test_pose = ObstaclePose(
                    obstacle.name,
                    self._dynamic_xy[0],
                    self._dynamic_xy[1],
                    obstacle.yaw,
                    obstacle.footprint,
                )
            footprint = test_pose.footprint
            if not footprint:
                tests = ((test_pose.x, test_pose.y, test_pose.yaw, self._obstacle_size_x, self._obstacle_size_y),)
            else:
                c = math.cos(test_pose.yaw)
                s = math.sin(test_pose.yaw)
                tests = tuple(
                    (
                        test_pose.x + c * box.x - s * box.y,
                        test_pose.y + s * box.x + c * box.y,
                        test_pose.yaw + box.yaw,
                        box.size_x,
                        box.size_y,
                    )
                    for box in footprint
                )
            for box_x, box_y, box_yaw, size_x, size_y in tests:
                if circle_intersects_oriented_box(
                    circle_x=x,
                    circle_y=y,
                    circle_radius=self._robot_radius,
                    box_x=box_x,
                    box_y=box_y,
                    box_yaw=box_yaw,
                    box_size_x=size_x,
                    box_size_y=size_y,
                ):
                    return f"obstacle:{test_pose.name}"
        return None

    def _collision_now(self) -> bool:
        """Compatibility wrapper for older training/evaluation nodes."""
        return self._collision_reason_now() is not None

    def _housekeeping_guarded(self) -> None:
        try:
            self._housekeeping()
        except Exception as error:
            self._log_exception("housekeeping", error)
            self._publish_stop("housekeeping failure")
            self._episode_active = False
            self._reset_pending = False
            self._next_episode_due = (math.inf if getattr(self, "_pool_switch_failed", False)
                                      else time.monotonic() + 1.0)

    def _housekeeping(self) -> None:
        now = time.monotonic()

        if self._maximum_episodes > 0 and self._episode_id >= self._maximum_episodes:
            return

        if not self._episode_active and not self._reset_pending and now >= self._next_episode_due:
            self._begin_episode_reset()
            return

        if not self._reset_pending or now < self._settle_deadline:
            return

        odom_waiting = (self._latest_odom_receipt is None or
                        self._latest_odom_receipt <= self._reset_requested_at)
        # In world-pose mode the observation node deliberately waits for the
        # episode goal and origin. Publish those references after fresh odom;
        # requiring an observation first would create a startup deadlock.
        initial_observation_waiting = (
            not self._use_gazebo_world_pose and
            (self._latest_observation_receipt is None or
             self._latest_observation_receipt <= self._reset_requested_at or
             self._latest_observation is None)
        )
        if odom_waiting or initial_observation_waiting:
            self._periodic_reset_wait("waiting for post-reset odom and observation")
            return

        assert self._odom_x is not None and self._odom_y is not None and self._odom_yaw is not None
        assert self._current_scenario is not None

        # Gazebo DiffDrive publishes wheel-integrated odometry. A physical model
        # reset / teleport does not imply raw /odom == (0, 0, 0). Capture the
        # first fresh, settled post-reset odometry as this episode's origin.
        if self._odom_origin_x is None:
            gate = getattr(self, "_handler_readiness_gate", None)
            if gate is not None:
                try:
                    gate.set_origin_from_latest_odom()
                except ReadinessGateError as error:
                    self._periodic_reset_wait(f"handler odom origin gate: {error}")
                    return
            self._odom_origin_x = self._odom_x
            self._odom_origin_y = self._odom_y
            self._odom_origin_yaw = self._odom_yaw
            self._log(
                "info",
                "episode",
                "reset",
                "odom-origin",
                (
                    f"captured fresh raw odom origin x={self._odom_origin_x:.3f}, "
                    f"y={self._odom_origin_y:.3f}, yaw={self._odom_origin_yaw:.3f}; "
                    "episode-local pose is now (0,0,0)"
                ),
            )
            # Restore the OLD goal-state semantics: the goal topic carries
            # scenario coordinates directly. Publish the odometry origin
            # separately so qbot_observation can rebase the robot pose instead
            # of translating/rotating the goal.
            self._publish_odom_origin()
            self._publish_goal(self._current_scenario)
            self._reset_goal_published_at = time.monotonic()
            self._record_handler_goal(self._current_scenario, self._reset_goal_published_at)
            return

        local_pose = self._episode_local_pose()
        if local_pose is None:
            self._periodic_reset_wait("waiting for fresh robot pose in the selected frame")
            return
        reset_pose_ok = (
            abs(local_pose[0]) <= self._reset_odom_tolerance
            and abs(local_pose[1]) <= self._reset_odom_tolerance
            and abs(local_pose[2]) <= self._reset_yaw_tolerance
        )
        if not reset_pose_ok:
            self._periodic_reset_wait(
                f"episode-local pose moved during reset: x={local_pose[0]:.3f}, "
                f"y={local_pose[1]:.3f}, yaw={local_pose[2]:.3f}"
            )
            return

        # The observation must be newer than the episode-frame + goal publication,
        # otherwise it may still contain the previous episode's frame or goal.
        if (self._latest_observation is None or self._latest_observation_receipt is None or
                self._latest_observation_receipt <= self._reset_goal_published_at):
            self._periodic_reset_wait("waiting for observation after episode origin + goal publication")
            return

        expected_goal_distance = math.hypot(
            self._current_scenario.goal_x, self._current_scenario.goal_y
        )
        reported = float(self._latest_observation.goal_distance_m)
        if abs(reported - expected_goal_distance) > 0.35:
            self._periodic_reset_wait(
                f"goal update not reflected yet: reported={reported:.3f}m, expected≈{expected_goal_distance:.3f}m"
            )
            self._publish_odom_origin()
            self._publish_goal(self._current_scenario)
            self._reset_goal_published_at = time.monotonic()
            self._record_handler_goal(self._current_scenario, self._reset_goal_published_at)
            return

        if not self._emit_handler_readiness_evidence():
            return
        if self._handler_readiness_only:
            self._publish_stop("handler readiness-only verification complete")
            self._reset_pending = False
            self._next_episode_due = math.inf
            self._publish_episode_status("handler_readiness_complete no_episode_started")
            self._log(
                "info", "episode", "scenario-handler", "readiness-only-complete",
                "ScenarioReady verified; episode activation, action, replay, and training remain disabled",
            )
            return
        self._activate_episode()

    def _periodic_reset_wait(self, message: str) -> None:
        now = time.monotonic()
        if now - self._reset_warning_last >= 1.0:
            self._reset_warning_last = now
            self._log("warning", "episode", "reset", "waiting", message)

    def _sample_training_scenario(self) -> ScenarioSpec:
        """Return the next training scenario. Simulation_08 overrides this for curriculum sampling."""
        return self._scenario_sampler.sample_training()

    def _wait_pool_entities(self, names: set[str], present: bool, after_ns: int) -> None:
        deadline = time.monotonic() + self._pose_batch_timeout_ms / 1000.0
        with self._gazebo_pose_condition:
            while True:
                vector = self._latest_gazebo_pose_vector
                if vector is not None and self._latest_gazebo_pose_receipt_ns > after_ns:
                    observed = {p.name for p in vector.pose}
                    if (names <= observed) if present else not (names & observed):
                        return
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Scene switch entities present={present}: {sorted(names)}")
                self._gazebo_pose_condition.wait(remaining)

    def _request_pool_entity_change(self, *, name: str, present: bool,
                                    request: object, request_type: type) -> None:
        """Resolve a lost service reply using a fresh observed entity state."""
        started_ns = time.monotonic_ns()
        service = f"/world/{self._world}/{'create' if present else 'remove'}"
        try:
            self._request_transport(service=service, request=request,
                                    request_type=request_type,
                                    timeout_ms=self._pose_batch_timeout_ms)
        except TimeoutError as error:
            try:
                self._wait_pool_entities({name}, present, started_ns)
            except TimeoutError as observation_error:
                raise TimeoutError(
                    f"{service} timed out and fresh Gazebo state did not confirm "
                    f"entity {name} present={present}"
                ) from observation_error
            self._log(
                "warning", "scenario", "pool", "service-reply-lost",
                f"{service} timed out ({error}); fresh Gazebo state confirmed "
                f"entity={name} present={present}",
            )

    def _install_pool_scene(self) -> None:
        """Replace certified obstacle models while keeping the GUI/world alive."""
        sampler = self._scenario_sampler
        if not isinstance(sampler, ApprovedPoolSampler):
            return
        selected = sampler.current
        assert selected is not None and self._fixed_s8_runtime is not None
        previous = self._fixed_s8_runtime
        if previous.scenario_instance_id == selected.scenario_instance_id:
            if (previous.configuration_hash != selected.configuration_hash
                    or previous.world_sha256 != selected.world_sha256):
                raise ValueError("Repeated pool scenario identity has conflicting certified assets")
            # The launch world is the seed-selected bootstrap scene. When the
            # first shuffled draw is that same immutable scene, its entities
            # are already loaded and verified; removing/recreating them adds no
            # change and can time out in Gazebo Transport.
            self._approved_pool_selection = {
                "scenario_instance_id": selected.scenario_instance_id,
                "configuration_hash": selected.configuration_hash,
                "catalog_hash": selected.catalog_sha256,
                "partition": "TRAIN_POOL",
                "selection_seed": sampler.seed,
                "draw_index": sampler.draw_index,
            }
            self._log("info", "scenario", "pool", "already-loaded",
                      f"instance_id={selected.scenario_instance_id}; draw_index={sampler.draw_index}")
            return
        if pool_environment_signature(previous) != pool_environment_signature(selected):
            self._pool_switch_failed = True
            raise ValueError("Pool worlds differ beyond obstacle/start/goal configuration")
        old_names = {o.name for o in previous.spec.obstacles}
        new_names = {o.name for o in selected.spec.obstacles}
        tree = ET.parse(selected.world_path)
        models = {m.get("name"): m for m in tree.getroot().find("world").findall("model")}
        if not new_names <= models.keys():
            raise ValueError("Selected certified world lacks obstacle models")
        # The launch world is only a bootstrap asset. Its obstacle count may
        # differ from the first randomized catalog draw, so remove exactly the
        # obstacle entities Gazebo currently reports as loaded.
        latest = self._latest_gazebo_pose_vector
        observed = set() if latest is None else {p.name for p in latest.pose}
        old_names &= observed
        # A partial mutation cannot safely be retried as if the old scene were intact.
        try:
            started = time.monotonic_ns()
            for name in sorted(old_names):
                self._log(
                    "info", "scenario", "pool", "remove-obstacle-started",
                    f"instance_id={previous.scenario_instance_id}; obstacle={name}",
                )
                request = GazeboEntity(name=name, type=GazeboEntity.MODEL)
                self._request_pool_entity_change(name=name, present=False,
                    request=request, request_type=GazeboEntity)
            self._wait_pool_entities(old_names, False, started)
            started = time.monotonic_ns()
            for name in sorted(new_names):
                sdf = ET.Element("sdf", {"version": "1.9"})
                sdf.append(models[name])
                request = GazeboEntityFactory(sdf=ET.tostring(sdf, encoding="unicode"), allow_renaming=False)
                self._request_pool_entity_change(name=name, present=True,
                    request=request, request_type=GazeboEntityFactory)
            self._wait_pool_entities(new_names, True, started)
        except Exception:
            self._pool_switch_failed = True
            raise
        self._fixed_s8_runtime = selected
        self._approved_pool_selection = {
            "scenario_instance_id": selected.scenario_instance_id,
            "configuration_hash": selected.configuration_hash,
            "catalog_hash": selected.catalog_sha256, "partition": "TRAIN_POOL",
            "selection_seed": sampler.seed, "draw_index": sampler.draw_index,
        }

    def _verify_pool_poses(self, after_ns: int) -> None:
        if not isinstance(self._scenario_sampler, ApprovedPoolSampler):
            return
        runtime = self._fixed_s8_runtime
        assert runtime is not None
        manifest = json.loads(Path(runtime.materialization_manifest_path).read_text())
        deadline = time.monotonic() + self._pose_batch_timeout_ms / 1000.0
        last_error = None
        # The service may acknowledge an asynchronous pose request before the
        # simulation publishes its new pose. Examine subsequent snapshots until
        # the full certified geometry matches, never accepting the old state.
        with self._gazebo_pose_condition:
            while True:
                receipt = self._latest_gazebo_pose_receipt_ns
                vector = self._latest_gazebo_pose_vector
                if vector is not None and receipt > after_ns:
                    after_ns = receipt
                    try:
                        verify_materialized_pose_info(
                            manifest=manifest, pose_info_text=str(vector),
                            robot_start_pose_world=(self._spawn_x, self._spawn_y, runtime.spec.initial_yaw),
                            goal_world_xy=(runtime.spec.goal_x, runtime.spec.goal_y),
                            robot_tolerance=min(self._reset_odom_tolerance, self._reset_yaw_tolerance))
                        break
                    except ScenePoseVerificationError as error:
                        last_error = error
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise TimeoutError(f"certified pool poses did not converge: {last_error}") from last_error
                self._gazebo_pose_condition.wait(remaining)
        self._log("info", "scenario", "pool", "verified",
                  json.dumps(self._approved_pool_selection, sort_keys=True))

    def _sample_spawn(
        self, scenario: ScenarioSpec
    ) -> Optional[tuple[float, float, float]]:
        """Sample a valid world spawn and its actual obstacle clearance.

        A nonzero configured jitter makes randomization mandatory: failure is
        reported to the caller so it can sample a different scenario instead
        of silently falling back to the origin.
        """
        return sample_randomized_spawn(
            scenario=scenario,
            rng=self._spawn_rng,
            position_jitter_m=(0.0 if self._fixed_s8_runtime is not None else self._spawn_position_jitter),
            minimum_offset_m=self._spawn_minimum_offset,
            sample_attempts=self._spawn_sample_attempts,
            robot_radius_m=self._robot_radius,
            world_half_extent_m=self._world_half_extent,
            obstacle_size_x_m=self._obstacle_size_x,
            obstacle_size_y_m=self._obstacle_size_y,
        )

    @staticmethod
    def _relative_scenario(
        scenario: ScenarioSpec, spawn_x: float, spawn_y: float
    ) -> ScenarioSpec:
        yaw = scenario.initial_yaw
        c = math.cos(yaw)
        s = math.sin(yaw)

        def world_to_local(x: float, y: float) -> tuple[float, float]:
            dx = x - spawn_x
            dy = y - spawn_y
            return c * dx + s * dy, -s * dx + c * dy

        dynamic = scenario.dynamic
        if dynamic is not None:
            start_x, start_y = world_to_local(dynamic.start_x, dynamic.start_y)
            end_x, end_y = world_to_local(dynamic.end_x, dynamic.end_y)
            dynamic = DynamicPath(
                obstacle=dynamic.obstacle,
                start_x=start_x,
                start_y=start_y,
                end_x=end_x,
                end_y=end_y,
                speed_mps=dynamic.speed_mps,
            )
        goal_x, goal_y = world_to_local(scenario.goal_x, scenario.goal_y)
        local_obstacles = []
        for obstacle in scenario.obstacles:
            obstacle_x, obstacle_y = world_to_local(obstacle.x, obstacle.y)
            local_obstacles.append(
                ObstaclePose(
                    obstacle.name,
                    obstacle_x,
                    obstacle_y,
                    math.atan2(
                        math.sin(obstacle.yaw - yaw),
                        math.cos(obstacle.yaw - yaw),
                    ),
                    obstacle.footprint,
                )
            )
        return ScenarioSpec(
            scenario_id=scenario.scenario_id,
            category=scenario.category,
            split=scenario.split,
            goal_x=goal_x,
            goal_y=goal_y,
            obstacles=tuple(local_obstacles),
            dynamic=dynamic,
            initial_yaw=scenario.initial_yaw,
            starting_clearance_class=scenario.starting_clearance_class,
            starting_clearance_m=scenario.starting_clearance_m,
            variant=scenario.variant,
            curriculum_level=scenario.curriculum_level,
            start_x=0.0,
            start_y=0.0,
        )

    def _begin_episode_reset(self) -> None:
        if self._feedback_future is not None:
            if not self._feedback_future.done():
                # Keep the just-finished marker visible and prevent its
                # set-pose call from racing the following world reset.
                self._next_episode_due = time.monotonic() + 0.10
                return
            try:
                self._feedback_future.result()
            except Exception as error:
                self._log(
                    "warning",
                    "episode",
                    "feedback",
                    "marker-failed",
                    f"{type(error).__name__}: {error}",
                )
            self._feedback_future = None

        if self._dynamic_future is not None:
            if not self._dynamic_future.done():
                # Never let an old episode's asynchronous obstacle pose race a
                # new world reset and make the obstacle appear to jump.
                self._next_episode_due = time.monotonic() + 0.10
                return
            try:
                self._dynamic_future.result()
            except Exception as error:
                self._log(
                    "warning",
                    "gazebo",
                    "dynamic-obstacle",
                    "pose-vector-failed",
                    f"{type(error).__name__}: {error}",
                )
            self._dynamic_future = None

        self._episode_active = False
        self._publish_stop("episode reset")
        self._collection_exploration_policy.reset_hold()
        self._previous_state = None
        self._previous_action = None
        self._previous_goal_distance = None
        self._previous_dynamic_distance = None
        self._odom_origin_x = None
        self._odom_origin_y = None
        self._odom_origin_yaw = None
        self._reset_goal_published_at = 0.0
        self._last_collision_reason = None
        self._contact_collision_reason = None
        self._contact_receipt_monotonic_ns = None
        self._handler_scenario_ready = None

        if self._handler_reset_authority is not None:
            self._begin_handler_episode_reset()
            return

        physical_scenario: Optional[ScenarioSpec] = None
        sampled_spawn: Optional[tuple[float, float, float]] = None
        for _ in range(100):
            candidate_scenario = self._sample_training_scenario()
            candidate_spawn = self._sample_spawn(candidate_scenario)
            if candidate_spawn is None and candidate_scenario.split == "eval":
                raise ValueError(
                    f"scenario {candidate_scenario.scenario_id}: unsafe robot spawn; "
                    "robot footprint must be outside obstacles and inside world boundaries"
                )
            if candidate_spawn is not None:
                physical_scenario = candidate_scenario
                sampled_spawn = candidate_spawn
                break
        if physical_scenario is None or sampled_spawn is None:
            raise RuntimeError(
                "unable to sample a valid randomized robot spawn after 100 scenarios"
            )
        self._spawn_x, self._spawn_y, actual_starting_clearance = sampled_spawn
        physical_scenario = replace(
            physical_scenario,
            starting_clearance_m=actual_starting_clearance,
        )
        scenario = self._relative_scenario(
            physical_scenario, self._spawn_x, self._spawn_y
        )
        self._physical_scenario = physical_scenario
        self._current_scenario = scenario
        self._current_episode = None
        self._install_pool_scene()

        self._log(
            "info",
            "scenario",
            scenario.category,
            "selected",
            (
                f"id={scenario.scenario_id}, local_goal=({scenario.goal_x:.2f},{scenario.goal_y:.2f}), "
                f"world_spawn=({self._spawn_x:.2f},{self._spawn_y:.2f}), "
                f"variant={scenario.variant}, level={scenario.curriculum_level}, "
                f"clearance={scenario.starting_clearance_class}/"
                f"{scenario.starting_clearance_m:.3f}m, dynamic="
                f"{scenario.dynamic is not None or bool(getattr(self._fixed_s8_runtime, 'dynamic_motion', None))}"
            ),
        )

        reset_started = time.monotonic()
        self._publish_episode_status(
            f"reset_started next_episode={self._episode_id + 1} scenario={scenario.scenario_id}"
        )
        self._log(
            "info", "episode", "reset", "started", f"next_episode={self._episode_id + 1}"
        )
        if isinstance(self._scenario_sampler, ApprovedPoolSampler):
            # Harmonic does not implement model_only reset. Keep simulation
            # time monotonic; the stopped robot and new scene are posed below.
            pass
        elif self._fixed_s8_use_loaded_world_for_first_episode and self._episode_id == 0:
            self._log(
                "info", "gazebo", "world", "reset-skipped",
                "first fixed-S8 episode uses the freshly loaded certified world; simulation time remains monotonic",
            )
        else:
            self._world_reset()
        self._apply_scenario_pose_batch(physical_scenario)
        pose_acknowledged_ns = time.monotonic_ns()
        try:
            self._verify_pool_poses(pose_acknowledged_ns)
        except Exception:
            if isinstance(self._scenario_sampler, ApprovedPoolSampler):
                self._pool_switch_failed = True
            raise

        if scenario.dynamic is not None:
            self._dynamic_xy = (
                scenario.dynamic.start_x,
                scenario.dynamic.start_y,
            )
        else:
            self._dynamic_xy = None

        # Goal is published only after a fresh post-reset odometry origin has
        # been captured. The topic carries spawn-relative episode coordinates;
        # the separate origin lets qbot_observation rebase raw /odom identically.
        self._reset_requested_at = time.monotonic()
        self._arm_handler_readiness_gate()
        self._settle_deadline = self._reset_requested_at + self._reset_settle_s
        self._reset_warning_last = 0.0
        self._reset_pending = True
        self._log(
            "info",
            "episode",
            "reset",
            "requested",
            (
                f"scenario={scenario.scenario_id}; setup_elapsed={time.monotonic()-reset_started:.2f}s; "
                f"waiting {self._reset_settle_s:.2f}s for fresh post-reset state"
            ),
        )

    def _begin_handler_episode_reset(self) -> None:
        """Delegate fixed-S8 setup to the sole Scenario Handler authority."""
        assert self._handler_reset_authority is not None
        assert self._fixed_s8_runtime is not None
        physical_scenario = self._fixed_s8_runtime.spec
        sampled_spawn = self._sample_spawn(physical_scenario)
        if sampled_spawn is None:
            raise ValueError(
                f"scenario {physical_scenario.scenario_id}: unsafe approved robot spawn"
            )
        self._spawn_x, self._spawn_y, actual_clearance = sampled_spawn
        if not (
            math.isclose(self._spawn_x, physical_scenario.start_x, abs_tol=1.0e-12)
            and math.isclose(self._spawn_y, physical_scenario.start_y, abs_tol=1.0e-12)
        ):
            raise RuntimeError("handler-owned fixed scene may not randomize robot spawn")
        physical_scenario = replace(
            physical_scenario, starting_clearance_m=actual_clearance
        )
        scenario = self._relative_scenario(
            physical_scenario, self._spawn_x, self._spawn_y
        )
        self._physical_scenario = physical_scenario
        self._current_scenario = scenario
        self._current_episode = None
        self._publish_episode_status(
            f"handler_reset_started next_episode={self._episode_id + 1} "
            f"scenario={scenario.scenario_id}"
        )
        reset_started = time.monotonic()
        pending = self._handler_reset_authority.begin(
            episode_sequence=self._episode_id + 1,
            prepare_scene=self._prepare_handler_scene,
        )
        if scenario.dynamic is not None:
            self._dynamic_xy = (scenario.dynamic.start_x, scenario.dynamic.start_y)
        else:
            self._dynamic_xy = None
        self._reset_requested_at = time.monotonic()
        self._arm_handler_readiness_gate(
            reset_generation=pending.reset_generation,
            clock_epoch_id=pending.clock_epoch_id,
        )
        self._settle_deadline = self._reset_requested_at + self._reset_settle_s
        self._reset_warning_last = 0.0
        self._reset_pending = True
        self._log(
            "info", "episode", "scenario-handler", "requested",
            (
                f"request={pending.request.request_id}; scenario={scenario.scenario_id}; "
                f"generation={pending.reset_generation}; setup_elapsed="
                f"{time.monotonic()-reset_started:.2f}s; legacy_pose_batch=disabled"
            ),
        )

    def _prepare_handler_scene(self, expected: dict[str, object]) -> dict[str, object]:
        """Perform exactly one handler-owned reset and verify live entity poses."""
        assert self._fixed_s8_runtime is not None
        started_ns = time.monotonic_ns()
        if self._fixed_s8_use_loaded_world_for_first_episode and self._episode_id == 0:
            self._log(
                "info", "gazebo", "scenario-handler", "loaded-world",
                "verifying freshly loaded certified world without a second reset",
            )
        else:
            self._world_reset()
            # A pose received while the reset request was in flight can still
            # describe the previous episode. Require a post-reply snapshot.
            started_ns = time.monotonic_ns()
        deadline = time.monotonic() + self._pose_batch_timeout_ms / 1000.0
        manifest_path = Path(self._fixed_s8_runtime.materialization_manifest_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        last_error = None
        while True:
            with self._gazebo_pose_condition:
                while self._latest_gazebo_pose_receipt_ns <= started_ns:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        raise TimeoutError(f"no matching fresh Gazebo pose after handler reset; last error: {last_error}")
                    self._gazebo_pose_condition.wait(timeout=remaining)
                pose_vector = self._latest_gazebo_pose_vector
                pose_receipt_ns = self._latest_gazebo_pose_receipt_ns
            if pose_vector is None:
                raise RuntimeError("Gazebo pose/info callback returned no pose vector")
            try:
                verification = verify_materialized_pose_info(
                    manifest=manifest, pose_info_text=str(pose_vector),
                    robot_start_pose_world=tuple(expected["robot_start_pose_world"]),
                    goal_world_xy=tuple(expected["goal_world_xy"]),
                )
                break
            except ScenePoseVerificationError as error:
                last_error = error
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"handler reset pose did not match before deadline: {error}") from error
                started_ns = pose_receipt_ns
        pose_hash = hashlib.sha256(pose_vector.SerializeToString()).hexdigest()
        return {
            **expected,
            "world_name": self._world,
            **verification,
            "pose_info_receipt_monotonic_ns": pose_receipt_ns,
            "evidence_ref": f"gazebo-pose-v-sha256:{pose_hash}",
        }

    def _activate_episode(self) -> None:
        assert self._current_scenario is not None
        assert self._latest_observation is not None
        collision_reason = self._collision_reason_now()
        if collision_reason is not None:
            raise ValueError(
                f"scenario {self._current_scenario.scenario_id}: refusing to start "
                f"with robot footprint in collision ({collision_reason})"
            )
        self._episode_id += 1
        self._current_episode = EpisodeRecord(
            episode_id=self._episode_id,
            scenario=self._current_scenario,
        )
        self._episode_active = True
        self._reset_pending = False
        self._episode_started_at = time.monotonic()
        self._previous_state = None
        self._previous_action = None
        self._previous_goal_distance = None
        self._previous_dynamic_distance = None
        self._collection_exploration_policy.reset_hold()
        self._log(
            "info",
            "episode",
            "lifecycle",
            "started",
            (
                f"episode={self._episode_id}, scenario={self._current_scenario.scenario_id}, "
                f"category={self._current_scenario.category}, max_steps={self._max_steps}"
            ),
        )
        self._publish_episode_status(
            f"episode_started episode={self._episode_id} scenario={self._current_scenario.scenario_id}"
        )
        self._publish_trial_event("TRIAL_START")

    def _finish_episode(self, outcome: str) -> None:
        assert self._current_episode is not None
        self._publish_stop(f"episode terminal: {outcome}")
        self._episode_active = False
        self._current_episode.outcome = outcome
        self._replay.add_episode(self._current_episode)
        length = self._current_episode.length
        total_reward = sum(t.reward for t in self._current_episode.transitions)

        self._log(
            "info",
            "episode",
            "lifecycle",
            "finished",
            (
                f"episode={self._current_episode.episode_id}, outcome={outcome}, "
                f"steps={length}, return={total_reward:.3f}, replay_transitions={self._replay.transition_count}"
            ),
        )
        self._log_coverage()
        self._emit_episode_feedback(outcome)

        if self._snapshot_every > 0 and self._episode_id % self._snapshot_every == 0:
            self._save_snapshot()

        self._current_episode = None
        self._current_scenario = None
        self._physical_scenario = None
        self._next_episode_due = time.monotonic() + self._inter_episode_delay

    def _log_coverage(self) -> None:
        coverage = self._replay.coverage()
        pieces = []
        for category in sorted(coverage):
            row = coverage[category]
            pieces.append(
                f"{category}:E{row['episodes']}/T{row['transitions']}/S{row['success']}/C{row['collision']}/TO{row['timeout']}"
            )
        self._log(
            "info",
            "sampling",
            "coverage",
            "report",
            " | ".join(pieces) if pieces else "empty",
        )

    def _publish_odom_origin(self) -> None:
        """Publish the fresh raw-odom origin used to reconstruct episode-local pose."""
        if (
            self._odom_origin_x is None
            or self._odom_origin_y is None
            or self._odom_origin_yaw is None
        ):
            raise RuntimeError("cannot publish episode odometry origin before capture")
        origin = Pose2D()
        origin.x = float(self._odom_origin_x)
        origin.y = float(self._odom_origin_y)
        origin.theta = float(self._odom_origin_yaw)
        self._odom_origin_publisher.publish(origin)
        self._log(
            "info",
            "pub-sub",
            "odom-origin",
            "published",
            f"raw origin=({origin.x:.3f},{origin.y:.3f},{origin.theta:.3f})",
        )

    def _publish_goal(self, scenario: ScenarioSpec) -> None:
        # The learning topic is episode-local. The physical goal marker was
        # already moved atomically with the scenario reset Pose_V transaction.
        goal = Point()
        goal.x = float(scenario.goal_x)
        goal.y = float(scenario.goal_y)
        goal.z = 0.0
        self._goal_publisher.publish(goal)
        if self._world_goal_publisher is not None:
            if self._physical_scenario is None:
                raise RuntimeError("cannot publish world goal before physical scene is bound")
            world_goal = Point()
            world_goal.x = float(self._physical_scenario.goal_x)
            world_goal.y = float(self._physical_scenario.goal_y)
            world_goal.z = 0.0
            self._world_goal_publisher.publish(world_goal)
        self._log(
            "info",
            "pub-sub",
            "training-goal",
            "published",
            f"goal=({goal.x:.3f},{goal.y:.3f})m in episode-local frame",
        )

    @staticmethod
    def _header_stamp_ns(message: object) -> int:
        header = getattr(message, "header", None)
        stamp = getattr(header, "stamp", None)
        return int(getattr(stamp, "sec", 0)) * 1_000_000_000 + int(
            getattr(stamp, "nanosec", 0)
        )

    def _arm_handler_readiness_gate(
        self,
        *,
        reset_generation: int | None = None,
        clock_epoch_id: str | None = None,
    ) -> None:
        gate = self._handler_readiness_gate
        if gate is None:
            return
        if reset_generation is None:
            self._handler_reset_generation += 1
            reset_generation = self._handler_reset_generation
            clock_epoch_id = f"legacy-reset-{reset_generation}"
        else:
            self._handler_reset_generation = reset_generation
            if not clock_epoch_id:
                raise ValueError("handler clock epoch is required")
        gate.arm(
            reset_generation=reset_generation,
            clock_epoch_id=clock_epoch_id,
            armed_at_ns=time.monotonic_ns(),
        )
        self._handler_observation_gate_diag_logged = False

    def _record_handler_odom(self, message: Odometry, receipt_monotonic: float) -> None:
        gate = self._handler_readiness_gate
        if gate is None or not self._reset_pending:
            return
        try:
            gate.observe_odom(ReadinessOdomSample(
                source_stamp_ns=self._header_stamp_ns(message),
                receipt_monotonic_ns=int(receipt_monotonic * 1_000_000_000),
                x=float(self._odom_x), y=float(self._odom_y), yaw=float(self._odom_yaw),
            ))
        except ReadinessGateError as error:
            self._periodic_reset_wait(f"handler odom gate: {error}")

    def _record_handler_goal(self, scenario: ScenarioSpec, receipt_monotonic: float) -> None:
        gate = self._handler_readiness_gate
        if gate is None:
            return
        try:
            gate.publish_goal(scenario.goal_x, scenario.goal_y,
                              int(receipt_monotonic * 1_000_000_000))
        except ReadinessGateError as error:
            self._periodic_reset_wait(f"handler goal gate: {error}")

    def _record_handler_observation(self, message: QbotObservation, receipt_monotonic: float) -> None:
        gate = self._handler_readiness_gate
        if gate is None or not self._reset_pending:
            return
        try:
            gate.observe_observation(ReadinessObservationSample(
                source_stamp_ns=self._header_stamp_ns(message),
                receipt_monotonic_ns=int(receipt_monotonic * 1_000_000_000),
                vector_length=len(message.vector), goal_distance_m=float(message.goal_distance_m),
                raw_depth_ref=None,
            ))
        except ReadinessGateError as error:
            if not self._handler_observation_gate_diag_logged:
                self._handler_observation_gate_diag_logged = True
                self._log(
                    "warning", "episode", "reset", "observation-gate-rejected",
                    f"source_stamp_ns={self._header_stamp_ns(message)}; "
                    f"receipt_ns={int(receipt_monotonic * 1_000_000_000)}; "
                    f"armed_at_ns={gate.armed_at_ns}; reason={error}",
                )

    def _emit_handler_readiness_evidence(self) -> bool:
        gate = self._handler_readiness_gate
        if gate is None:
            return True
        try:
            evidence = gate.evidence()
        except ReadinessGateError as error:
            self._periodic_reset_wait(f"handler readiness gate: {error}")
            return False
        scenario = self._current_scenario
        if scenario is None:
            return False
        if self._handler_reset_authority is not None:
            pending = self._handler_reset_authority.pending
            if pending is None:
                raise RuntimeError("handler readiness has no pending reset")
            sensor_evidence = {
                **evidence,
                "request_id": pending.request.request_id,
                "scenario_instance_id": self._fixed_s8_runtime.scenario_instance_id,
                "configuration_hash": self._fixed_s8_runtime.configuration_hash,
                "catalog_hash": self._fixed_s8_runtime.catalog_sha256,
                "world_name": self._world,
                "ready_receipt_monotonic_ns": time.monotonic_ns(),
                "evidence_ref": (
                    "reset-sensor:odom="
                    f"{evidence.get('odom_source_stamp_ns')}:observation="
                    f"{evidence.get('observation_source_stamp_ns')}"
                ),
            }
            ready = self._handler_reset_authority.complete(sensor_evidence)
            self._handler_scenario_ready = ready
            message = String()
            message.data = json.dumps({
                "schema_version": "scenario-ready-1.0",
                **asdict(ready),
            }, sort_keys=True, separators=(",", ":"))
            self._handler_readiness_publisher.publish(message)
            self._log(
                "info", "episode", "scenario-handler", "ready",
                (
                    f"request={ready.request_id}; generation={ready.reset_generation}; "
                    f"scenario={ready.scenario_instance_id}"
                ),
            )
            return True
        evidence.update({
            "schema_version": "scenario-readiness-evidence-1.0",
            "scenario_source_id": scenario.scenario_id,
            "scenario_instance_id": (
                None if self._fixed_s8_runtime is None
                else self._fixed_s8_runtime.scenario_instance_id
            ),
            "configuration_hash": (
                None if self._fixed_s8_runtime is None
                else self._fixed_s8_runtime.configuration_hash
            ),
            "world_name": self._world,
            "scene_verified": False,
            "obstacle_poses_verified": False,
            "evidence_status": "RESET_SENSOR_GATE_PASS_NOT_SCENE_BACKEND_READY",
        })
        message = String()
        message.data = json.dumps(evidence, sort_keys=True, separators=(",", ":"))
        self._handler_readiness_publisher.publish(message)
        return True

    def _publish_episode_status(self, text: str) -> None:
        message = String()
        message.data = text
        self._episode_event_publisher.publish(message)

    def _publish_trial_event(self, event_type: str) -> None:
        """Publish the shared, structured lifecycle event for metric consumers."""
        if self._current_episode is None or self._current_scenario is None:
            raise RuntimeError("cannot publish a trial event without an active episode")
        event = TrialEvent(
            trial_id=self._current_episode.episode_id,
            scenario_id=getattr(getattr(self, "_validation_case", None), "scenario_instance_id", self._current_scenario.scenario_id),
            controller_name=self._controller_name,
            seed=self._scenario_seed,
            start_time=self._episode_started_at,
            event_type=event_type,
            timestamp=time.monotonic(),
        )
        message = String()
        message.data = encode_trial_event(event)
        self._trial_event_publisher.publish(message)

    def _emit_episode_feedback(self, outcome: str) -> None:
        """Publish an explicit terminal event and place a visible world marker."""
        episode_id = 0 if self._current_episode is None else self._current_episode.episode_id
        reason = self._last_collision_reason if outcome == "collision" else None
        detail = "" if reason is None else f" reason={reason}"
        self._publish_trial_event(outcome.upper())
        self._publish_episode_status(
            f"episode_ended episode={episode_id} outcome={outcome}{detail}"
        )
        self._log(
            "info",
            "episode",
            "feedback",
            "terminal",
            f"episode={episode_id}, outcome={outcome}{detail}",
        )
        if self._terminal_bell_enabled:
            print("\a\a" if outcome == "collision" else "\a", end="", flush=True)

        entity = self._event_marker_entities.get(outcome, "")
        local_pose = self._episode_local_pose()
        if not entity or local_pose is None:
            return
        world_x, world_y = self._episode_local_to_world(
            local_pose[0], local_pose[1]
        )
        request = self._make_pose_vector(
            [(entity, world_x, world_y, 0.45, 0.0)]
        )
        self._feedback_future = self._pose_executor.submit(
            self._request_pose_vector,
            request,
            f"terminal-marker:{outcome}",
        )

    def _request_transport(
        self,
        *,
        service: str,
        request: object,
        request_type: type,
        timeout_ms: int,
    ) -> None:
        """Issue bounded Gazebo requests while pose callbacks remain active.

        Gazebo Transport's synchronous Python request can time out in a
        process receiving pose callbacks. Scene mutation requests use a
        separate Gazebo client while retaining the same services and messages.
        """
        if request_type in (GazeboPoseVector, GazeboEntity, GazeboEntityFactory):
            try:
                with self._gz_request_lock:
                    result = subprocess.run(
                        ["gz", "service", "-s", service, "--reqtype", request.DESCRIPTOR.full_name,
                         "--reptype", GazeboBoolean.DESCRIPTOR.full_name, "--timeout", str(int(timeout_ms)),
                         "--req", str(request)], capture_output=True, text=True,
                        timeout=timeout_ms / 1000.0 + 2.0, check=False)
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError(f"Gazebo service timed out: {service}") from exc
            if "timed out" in (result.stdout + result.stderr).lower():
                raise TimeoutError(f"Gazebo service timed out: {service}")
            if result.returncode != 0:
                raise RuntimeError(f"Gazebo service failed: {service}: {result.stderr[:300]}")
            from google.protobuf.text_format import Parse, ParseError
            try:
                response = Parse(result.stdout, GazeboBoolean())
            except ParseError as exc:
                raise RuntimeError(f"invalid Gazebo response from {service}: {result.stderr[:300]}") from exc
            if result.returncode != 0 or not response.data:
                raise RuntimeError(f"Gazebo service failed: {service}: {result.stderr[:300]}")
            return
        with self._gz_request_lock:
            executed, response = self._gz_transport_node.request(
                service,
                request,
                request_type,
                GazeboBoolean,
                int(timeout_ms),
            )
        if not executed:
            raise TimeoutError(
                f"Gazebo Transport request timed out after {timeout_ms}ms: {service}"
            )
        if not bool(response.data):
            raise RuntimeError(f"Gazebo Transport service returned false: {service}")

    @staticmethod
    def _make_pose_vector(
        poses: list[tuple[str, float, float, float, float]],
    ) -> GazeboPoseVector:
        request = GazeboPoseVector()
        for name, x, y, z, yaw in poses:
            if not name:
                continue
            pose = request.pose.add()
            pose.name = str(name)
            pose.position.x = float(x)
            pose.position.y = float(y)
            pose.position.z = float(z)
            half_yaw = 0.5 * float(yaw)
            pose.orientation.z = math.sin(half_yaw)
            pose.orientation.w = math.cos(half_yaw)
        return request

    def _request_pose_vector(
        self,
        request: GazeboPoseVector,
        context: str,
        timeout_ms: Optional[int] = None,
        attempts: Optional[int] = None,
    ) -> None:
        """Retry an entire Pose_V transaction, never individual entities."""
        effective_timeout_ms = (
            self._pose_batch_timeout_ms if timeout_ms is None else int(timeout_ms)
        )
        effective_attempts = (
            self._pose_batch_attempts if attempts is None else int(attempts)
        )
        if effective_timeout_ms <= 0 or effective_attempts <= 0:
            raise ValueError("pose-vector timeout and attempts must be positive")
        if not request.pose:
            raise ValueError(f"pose-vector transaction {context!r} is empty")

        service = f"/world/{self._world}/set_pose_vector"
        last_error: Optional[Exception] = None
        for attempt in range(1, effective_attempts + 1):
            try:
                self._request_transport(
                    service=service,
                    request=request,
                    request_type=GazeboPoseVector,
                    timeout_ms=effective_timeout_ms,
                )
                return
            except Exception as error:
                last_error = error
                if attempt >= effective_attempts:
                    break
                self._log(
                    "warning",
                    "gazebo",
                    "pose-vector",
                    "retrying",
                    (
                        f"context={context}; entities={len(request.pose)}; "
                        f"transaction_attempt={attempt}/{effective_attempts} "
                        f"failed: {type(error).__name__}: {error}; retrying after "
                        f"{self._pose_batch_retry_delay:.2f}s"
                    ),
                )
                if self._pose_batch_retry_delay > 0.0:
                    time.sleep(self._pose_batch_retry_delay)

        assert last_error is not None
        raise TimeoutError(
            f"Gazebo Pose_V transaction {context!r} failed after "
            f"{effective_attempts} attempts for {len(request.pose)} entities: "
            f"{type(last_error).__name__}: {last_error}"
        ) from last_error

    def _scenario_reset_pose_vector(
        self, scenario: ScenarioSpec
    ) -> GazeboPoseVector:
        """Build the one atomic entity-pose transaction for an episode reset."""
        if not self._robot_entity_name:
            raise RuntimeError("robot_entity_name is empty")

        poses_by_name: dict[str, tuple[float, float, float, float]] = {
            self._robot_entity_name: (
                self._spawn_x,
                self._spawn_y,
                self._robot_reset_z,
                scenario.initial_yaw,
            )
        }
        if self._goal_marker_entity:
            poses_by_name[self._goal_marker_entity] = (
                scenario.goal_x,
                scenario.goal_y,
                0.045,
                0.0,
            )
        for entity in self._event_marker_entities.values():
            if entity:
                poses_by_name[entity] = (0.0, 0.0, -2.0, 0.0)

        for obstacle in scenario.obstacles:
            x = obstacle.x
            y = obstacle.y
            if (
                scenario.dynamic is not None
                and obstacle.name == scenario.dynamic.obstacle
            ):
                x = scenario.dynamic.start_x
                y = scenario.dynamic.start_y
            z = 0.25  # Legacy models have geometry centered on their origin.
            if self._fixed_s8_runtime is not None:
                world = ET.parse(self._fixed_s8_runtime.world_path).getroot().find("world")
                model = next((m for m in world.findall("model")
                              if m.get("name") == obstacle.name), None)
                if model is None:
                    raise ValueError(f"Approved world lacks obstacle {obstacle.name}")
                pose = model.find("pose")
                if pose is not None and pose.get("relative_to"):
                    raise ValueError("Obstacle reset requires a world-relative model pose")
                z = float(model.findtext("pose", "0 0 0 0 0 0").split()[2])
            poses_by_name[obstacle.name] = (x, y, z, obstacle.yaw)

        return self._make_pose_vector(
            [
                (name, x, y, z, yaw)
                for name, (x, y, z, yaw) in poses_by_name.items()
            ]
        )

    def _apply_scenario_pose_batch(self, scenario: ScenarioSpec) -> None:
        request = self._scenario_reset_pose_vector(scenario)
        self._request_pose_vector(request, f"scenario-reset:{scenario.scenario_id}")
        self._log(
            "info",
            "gazebo",
            "pose-vector",
            "applied",
            (
                f"scenario={scenario.scenario_id}; entities={len(request.pose)}; "
                f"service=/world/{self._world}/set_pose_vector"
            ),
        )

    def _world_reset(self) -> None:
        service = f"/world/{self._world}/control"
        request = GazeboWorldControl()
        # Approved-pool scenes use the normal model-only reset so simulation
        # time remains monotonic for the depth/observation freshness gate.
        # Full reset is reserved for the dedicated Scenario Handler binding.
        handler_owned_reset = (
            self._fixed_s8_runtime is not None
            and self._handler_reset_authority is not None
        )
        reset_mode = "all" if handler_owned_reset else "model_only"
        if handler_owned_reset:
            setattr(request.reset, "all", True)
        else:
            request.reset.model_only = True
        last_error: Optional[Exception] = None
        for attempt in range(1, self._world_reset_attempts + 1):
            try:
                # Episode resets only need model poses and dynamics reset. Do
                # not rewind simulation time: observation timers use /clock.
                self._request_transport(
                    service=service,
                    request=request,
                    request_type=GazeboWorldControl,
                    timeout_ms=self._world_reset_timeout_ms,
                )
                self._log(
                    "info",
                    "gazebo",
                    "world",
                    "reset",
                    (
                        f"service={service}; mode={reset_mode}; "
                        f"attempt={attempt}/{self._world_reset_attempts}; request completed"
                    ),
                )
                return
            except Exception as error:
                last_error = error
                if attempt >= self._world_reset_attempts:
                    break
                self._log(
                    "warning",
                    "gazebo",
                    "world-reset",
                    "retrying",
                    (
                        f"attempt={attempt}/{self._world_reset_attempts} failed: "
                        f"{type(error).__name__}: {error}; retrying after "
                        f"{self._world_reset_retry_delay:.2f}s"
                    ),
                )
                if self._world_reset_retry_delay > 0.0:
                    time.sleep(self._world_reset_retry_delay)

        assert last_error is not None
        raise TimeoutError(
            f"Gazebo model-only world reset failed after "
            f"{self._world_reset_attempts} attempts on {service}: "
            f"{type(last_error).__name__}: {last_error}"
        ) from last_error

    def _dynamic_update_guarded(self) -> None:
        try:
            self._dynamic_update()
        except Exception as error:
            self._log_exception("dynamic-obstacle", error)

    def _dynamic_update(self) -> None:
        scenario = self._current_scenario
        physical = self._physical_scenario
        if (
            not self._episode_active
            or scenario is None
            or physical is None
            or scenario.dynamic is None
            or physical.dynamic is None
        ):
            return
        path = scenario.dynamic
        length = path.length_m
        if length <= 0.0:
            return
        elapsed = max(0.0, time.monotonic() - self._episode_started_at)
        phase = (elapsed * path.speed_mps / length) % 2.0
        alpha = phase if phase <= 1.0 else 2.0 - phase
        x = path.start_x + alpha * (path.end_x - path.start_x)
        y = path.start_y + alpha * (path.end_y - path.start_y)
        self._dynamic_xy = (x, y)

        if self._dynamic_future is not None:
            if not self._dynamic_future.done():
                return
            try:
                self._dynamic_future.result()
            except Exception as error:
                self._log(
                    "warning",
                    "gazebo",
                    "dynamic-obstacle",
                    "pose-vector-failed",
                    f"{type(error).__name__}: {error}",
                )
            self._dynamic_future = None
        physical_path = physical.dynamic
        world_x = physical_path.start_x + alpha * (
            physical_path.end_x - physical_path.start_x
        )
        world_y = physical_path.start_y + alpha * (
            physical_path.end_y - physical_path.start_y
        )
        obstacle_yaw = next(
            (
                obstacle.yaw
                for obstacle in physical.obstacles
                if obstacle.name == path.obstacle
            ),
            0.0,
        )
        pose = ObstaclePose(path.obstacle, world_x, world_y, obstacle_yaw)
        request = self._make_pose_vector(
            [(pose.name, pose.x, pose.y, 0.25, pose.yaw)]
        )
        # Dynamic motion stays separate from scenario-reset batching. Each
        # update uses the persistent client but remains a short, disposable
        # one-pose Pose_V transaction with no retry that could outlive an episode.
        self._dynamic_future = self._pose_executor.submit(
            self._request_pose_vector,
            request,
            f"dynamic-obstacle:{pose.name}",
            min(2000, self._pose_batch_timeout_ms),
            1,
        )

    def _save_snapshot(self) -> None:
        path = self._replay.save_npz(self._snapshot_path)
        self._log(
            "info",
            "replay",
            "snapshot",
            "saved",
            f"path={path}, episodes={self._replay.episode_count}, transitions={self._replay.transition_count}",
        )

    def shutdown(self) -> None:
        self._episode_active = False
        if self._handler_reset_authority is not None:
            self._handler_reset_authority.abort_pending()
        if rclpy.ok():
            self._publish_stop("episode manager shutdown")
        try:
            self._save_snapshot()
        except Exception as error:
            print(
                f"[shutdown][replay][save-error] {type(error).__name__}: {error}",
                file=sys.stderr,
                flush=True,
            )
        self._pose_executor.shutdown(wait=False, cancel_futures=True)


def main(args: Optional[list[str]] = None) -> None:
    print("[process][simulation-07][starting] episode manager entered main().", flush=True)
    node: Optional[TLD3EpisodeManager] = None
    initialized = False
    exit_code = 0
    try:
        rclpy.init(args=args)
        initialized = True
        node = TLD3EpisodeManager()
        node._log("info", "process", "executor", "spinning", "Entering rclpy.spin().")
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        print("[shutdown][simulation-07][requested] executor shutdown received.", flush=True)
    except Exception as error:
        exit_code = 1
        trace = "".join(traceback.format_exception(type(error), error, error.__traceback__))
        if node is not None and rclpy.ok():
            node.get_logger().fatal(
                f"[process][simulation-07][fatal] {type(error).__name__}: {error}\n{trace}"
            )
        else:
            print(
                f"[process][simulation-07][fatal] {type(error).__name__}: {error}\n{trace}",
                file=sys.stderr,
                flush=True,
            )
    finally:
        if node is not None:
            try:
                node.shutdown()
                node.destroy_node()
            except Exception as error:
                print(
                    f"[shutdown][simulation-07][destroy-error] {type(error).__name__}: {error}",
                    file=sys.stderr,
                    flush=True,
                )
                exit_code = 1
        if initialized and rclpy.ok():
            rclpy.shutdown()
        print(f"[shutdown][simulation-07][complete] exit_code={exit_code}", flush=True)
    if exit_code:
        raise SystemExit(exit_code)


class CollectionSessionError(RuntimeError):
    """The requested collection lifecycle transition is not safe."""


PURPOSE_TO_CONTROLLER = {
    "EXPERT": "EXPERT",
    "FREE_EXPLORE": "FREE_EXPLORE",
}


PURPOSE_TO_ORIGIN = {
    "EXPERT": "EXPERT_KEYBOARD",
    "FREE_EXPLORE": "AUTONOMOUS_EXPLORATION",
}


PURPOSE_TO_BANK = {
    "EXPERT": "expert_bank_v1",
    "FREE_EXPLORE": "free_explore_bank_v1",
}


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")).hexdigest()


def _collection_atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, sort_keys=True, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
    directory_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


@dataclass(frozen=True)
class EpisodeReview:
    """Explicit post-episode admission decision; never inferred from reward."""

    review_id: str
    reviewer_id: str
    outcome: str
    expert_quality_approved: bool = False
    note: str = ""

    def validate(self, purpose: str) -> None:
        if not self.review_id or not self.reviewer_id:
            raise CollectionSessionError("REVIEW_ID_AND_REVIEWER_ID_REQUIRED")
        if self.outcome not in {"GOAL", "COLLISION", "TIMEOUT", "ABORTED", "ERROR", "OTHER"}:
            raise CollectionSessionError("INVALID_REVIEW_OUTCOME")


@dataclass(frozen=True)
class ActiveCollectionEpisode:
    ordinal: int
    request: ScenarioRequest
    coordinator: HandlerSessionCoordinator
    run_id: str


class CollectionSessionManager:
    """Serially reuse the existing handler stack for one collection bank.

    ``start_next_episode`` performs exactly one existing SH→EH handoff.  It
    does not publish a command or fabricate an observation.  The host must
    close the returned EpisodeHandler using its established controller/reward
    path before ``review_closed_episode`` can inspect Level-B candidates.
    """

    def __init__(
        self,
        *,
        scenario_handler: ScenarioHandler,
        episode_handler_factory: Callable[[], EpisodeHandler],
        purpose: str,
        session_id: str,
        target: int,
        artifact_root: Path,
    ) -> None:
        if purpose not in PURPOSE_TO_CONTROLLER:
            raise ValueError("purpose must be EXPERT or FREE_EXPLORE")
        if not session_id or target <= 0:
            raise ValueError("session_id and positive target are required")
        self.scenario_handler = scenario_handler
        self.episode_handler_factory = episode_handler_factory
        self.purpose = purpose
        self.session_id = session_id
        self.target = int(target)
        self.artifact_root = artifact_root.expanduser().resolve()
        self._active: ActiveCollectionEpisode | None = None
        self._episode_ordinal = 0
        self._admission_sequence = 0
        self._seen_transition_ids: set[str] = set()
        self._accepted: list[dict[str, Any]] = []
        self._episode_audit: list[dict[str, Any]] = []
        self._frozen_manifest: dict[str, Any] | None = None
        bank_directory = self.artifact_root / self.session_id / PURPOSE_TO_BANK[self.purpose]
        self._progress_path = bank_directory / "progress.json"
        self._manifest_path = bank_directory / "manifest.json"
        self._load_existing_state()

    def _load_existing_state(self) -> None:
        """Resume only an exact, hash-valid session; never merge unlike runs."""
        if self._manifest_path.is_file():
            manifest = json.loads(self._manifest_path.read_text(encoding="utf-8"))
            claimed = manifest.get("manifest_sha256")
            unhashed = {key: value for key, value in manifest.items()
                        if key != "manifest_sha256"}
            if claimed != _canonical_sha256(unhashed):
                raise CollectionSessionError("FROZEN_MANIFEST_HASH_MISMATCH")
            self._validate_loaded_identity(manifest)
            self._accepted = list(manifest.get("accepted_entries", []))
            self._episode_audit = list(manifest.get("episode_audit", []))
            self._episode_ordinal = len(self._episode_audit)
            self._admission_sequence = len(self._accepted)
            self._seen_transition_ids = {
                str(row["transition_id"]) for row in self._accepted}
            self._frozen_manifest = {**manifest, "manifest_path": str(self._manifest_path)}
            return
        if not self._progress_path.is_file():
            return
        state = json.loads(self._progress_path.read_text(encoding="utf-8"))
        claimed = state.pop("state_sha256", None)
        if claimed != _canonical_sha256(state):
            raise CollectionSessionError("COLLECTION_PROGRESS_HASH_MISMATCH")
        self._validate_loaded_identity(state)
        self._episode_ordinal = int(state["episode_ordinal"])
        self._admission_sequence = int(state["admission_sequence"])
        self._accepted = list(state["accepted_entries"])
        self._episode_audit = list(state["episode_audit"])
        self._seen_transition_ids = set(str(value) for value in state["seen_transition_ids"])
        if self._admission_sequence != len(self._accepted):
            raise CollectionSessionError("COLLECTION_PROGRESS_ADMISSION_SEQUENCE_MISMATCH")

    def _validate_loaded_identity(self, value: dict[str, Any]) -> None:
        expected = (self.session_id, self.purpose, self.target,
                    self.scenario_handler.catalog.catalog_hash)
        observed = (value.get("session_id"), value.get("purpose"), value.get("target"),
                    value.get("catalog_hash", self.scenario_handler.catalog.catalog_hash))
        if observed != expected:
            raise CollectionSessionError("COLLECTION_STATE_IDENTITY_MISMATCH")

    def _persist_progress(self) -> None:
        state = {
            "schema_version": "collection-session-progress-1.0",
            "session_id": self.session_id,
            "purpose": self.purpose,
            "target": self.target,
            "catalog_hash": self.scenario_handler.catalog.catalog_hash,
            "episode_ordinal": self._episode_ordinal,
            "admission_sequence": self._admission_sequence,
            "seen_transition_ids": sorted(self._seen_transition_ids),
            "accepted_entries": self._accepted,
            "episode_audit": self._episode_audit,
        }
        state["state_sha256"] = _canonical_sha256(state)
        _collection_atomic_json(self._progress_path, state)

    @property
    def active(self) -> ActiveCollectionEpisode | None:
        return self._active

    @property
    def accepted_count(self) -> int:
        return len(self._accepted)

    @property
    def next_episode_ordinal(self) -> int:
        """Ordinal that the next durably reserved request will receive."""
        return self._episode_ordinal + 1

    @property
    def frozen(self) -> bool:
        return self._frozen_manifest is not None

    def start_next_episode(
        self, *, selector_config_id: str | None = None, reset_seed: int | None = None,
        scenario_instance_id: str | None = None,
    ) -> ActiveCollectionEpisode:
        if self.frozen:
            raise CollectionSessionError("BANK_ALREADY_FROZEN")
        if self._active is not None:
            raise CollectionSessionError("ACTIVE_EPISODE_MUST_CLOSE_FIRST")
        if self.accepted_count >= self.target:
            raise CollectionSessionError("QUOTA_REACHED_FREEZE_REQUIRED")
        if bool(scenario_instance_id) == bool(selector_config_id):
            raise CollectionSessionError("EXACT_SCENARIO_XOR_SELECTOR_REQUIRED")
        if selector_config_id and reset_seed is None:
            raise CollectionSessionError("SELECTOR_SEED_REQUIRED")
        self._episode_ordinal += 1
        # Reserve the ordinal durably before world startup. If that child is
        # interrupted, a resumed host skips its partial artifact directory.
        self._persist_progress()
        request_id = f"{self.session_id}:{self.purpose}:{self._episode_ordinal:06d}"
        request = ScenarioRequest(
            request_id=request_id,
            catalog_hash=self.scenario_handler.catalog.catalog_hash,
            purpose=self.purpose,
            partition_allowlist=("TRAIN_POOL",),
            requested_scenario_instance_id=scenario_instance_id,
            selector_config_id=selector_config_id,
            reset_seed=None if reset_seed is None else int(reset_seed),
        )
        # Resolve the deterministic choice once for failure provenance.  The
        # Scenario Handler repeats the same pure selection before loading it.
        selected = ScenarioSelector.select(self.scenario_handler.catalog, request)
        handler = self.episode_handler_factory()
        coordinator = HandlerSessionCoordinator(
            scenario_handler=self.scenario_handler, episode_handler=handler,
        )
        # This run ID deliberately matches the existing expert lifecycle-node
        # convention so the passive recorder and handler evidence agree.
        run_id = f"{PURPOSE_TO_CONTROLLER[self.purpose]}:{request_id}:{self._episode_ordinal}"
        try:
            coordinator.start(
                request, controller_source=PURPOSE_TO_CONTROLLER[self.purpose], run_id=run_id,
            )
        except Exception as exc:
            self._episode_audit.append({
                "session_id": self.session_id,
                "purpose": self.purpose,
                "request": asdict(request),
                "run_id": run_id,
                "scenario_instance_id": str(selected.record["scenario_instance_id"]),
                "setup_status": "FAILED_BEFORE_READY",
                "failure_type": type(exc).__name__,
                "failure_reason": str(exc),
                "accepted_transition_ids": [],
                "accepted_count_after_episode": self.accepted_count,
            })
            self._persist_progress()
            raise
        self._active = ActiveCollectionEpisode(
            ordinal=self._episode_ordinal, request=request,
            coordinator=coordinator, run_id=run_id,
        )
        return self._active

    def review_closed_episode(
        self, *, review: EpisodeReview, level_b_candidates: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Review one completed attempt and admit its earliest eligible refs.

        The candidates are pre-existing recorder output.  All candidates are
        retained in the returned audit record even if review rejects them or
        the bank reaches its quota mid-episode.
        """
        active = self._active
        if active is None:
            raise CollectionSessionError("NO_ACTIVE_COLLECTION_EPISODE")
        handler = active.coordinator.episode_handler
        if handler.state is not EpisodeState.CLOSED:
            raise CollectionSessionError("EPISODE_MUST_BE_CLOSED_BEFORE_REVIEW")
        review.validate(self.purpose)
        end = handler.end(outcome="ERROR", terminated=False, truncated=False)
        if end["outcome"] != review.outcome:
            raise CollectionSessionError("REVIEW_OUTCOME_DIFFERS_FROM_HANDLER_OUTCOME")
        expected_origin = PURPOSE_TO_ORIGIN[self.purpose]
        # The user-approved extension admits reviewed collision-terminal
        # keyboard demonstrations as well as goal-reaching demonstrations.
        # ``episode_outcome`` remains immutable on every admitted row, so
        # collision data can never be mistaken for a successful expert run.
        expert_qualified = (
            self.purpose != "EXPERT"
            or (review.outcome in {"GOAL", "COLLISION"} and review.expert_quality_approved)
        )
        accepted_ids: list[str] = []
        rejected: list[dict[str, str]] = []
        for candidate in level_b_candidates:
            transition_id = candidate.get("transition_id")
            if not isinstance(transition_id, str) or not transition_id:
                raise CollectionSessionError("CANDIDATE_TRANSITION_ID_REQUIRED")
            if transition_id in self._seen_transition_ids:
                raise CollectionSessionError("DUPLICATE_TRANSITION_ID")
            self._seen_transition_ids.add(transition_id)
            if candidate.get("origin") != expected_origin:
                raise CollectionSessionError("CANDIDATE_ORIGIN_MISMATCH")
            if candidate.get("run_id") != active.run_id:
                raise CollectionSessionError("CANDIDATE_RUN_ID_MISMATCH")
            if candidate.get("episode_id") != handler.ready.reset_generation:
                raise CollectionSessionError("CANDIDATE_EPISODE_ID_MISMATCH")
            if candidate.get("scenario_instance_id") != handler.ready.scenario_instance_id:
                raise CollectionSessionError("CANDIDATE_SCENARIO_MISMATCH")
            if not isinstance(candidate.get("source_ledger_row_id"), str) or not candidate["source_ledger_row_id"]:
                raise CollectionSessionError("CANDIDATE_SOURCE_LEDGER_REFERENCE_REQUIRED")
            if not isinstance(candidate.get("level_a_row_sha256"), str) or not candidate["level_a_row_sha256"]:
                raise CollectionSessionError("CANDIDATE_SOURCE_HASH_REQUIRED")
            if not (candidate.get("accepted") is True and candidate.get("replay_eligible") is True):
                rejected.append({"transition_id": transition_id, "reason": "RECORDER_REJECTED"})
                continue
            if not expert_qualified:
                rejected.append({"transition_id": transition_id, "reason": "EXPERT_REVIEW_NOT_QUALIFIED"})
                continue
            if self.accepted_count >= self.target:
                rejected.append({"transition_id": transition_id, "reason": "QUOTA_BOUNDARY"})
                continue
            self._admission_sequence += 1
            admitted = {
                "admission_sequence": self._admission_sequence,
                "transition_id": transition_id,
                "source_ledger_row_id": candidate.get("source_ledger_row_id"),
                "level_a_row_sha256": candidate.get("level_a_row_sha256"),
                "run_id": active.run_id,
                "episode_id": handler.ready.reset_generation,
                "scenario_instance_id": handler.ready.scenario_instance_id,
                "origin": expected_origin,
                "review_id": review.review_id,
                "reviewer_id": review.reviewer_id,
                "episode_outcome": review.outcome,
                "expert_quality_approved": review.expert_quality_approved,
            }
            self._accepted.append(admitted)
            accepted_ids.append(transition_id)
        audit = {
            "session_id": self.session_id,
            "purpose": self.purpose,
            "request": asdict(active.request),
            "run_id": active.run_id,
            "episode_id": handler.ready.reset_generation,
            "scenario_instance_id": handler.ready.scenario_instance_id,
            "handler_end": end,
            "review": asdict(review),
            "accepted_transition_ids": accepted_ids,
            "not_admitted": rejected,
            "accepted_count_after_episode": self.accepted_count,
        }
        self._episode_audit.append(audit)
        self._active = None
        self._persist_progress()
        return audit

    def close_active_from_terminal_receipt(self, receipt: dict[str, Any]) -> dict[str, Any]:
        """Close the local handler only from a recorder/lifecycle terminal fact.

        The receipt is produced by the passive expert lifecycle node after it
        has already checked the terminal closed-tick identity.  This method is
        intentionally unable to admit a row, make a quality decision, or
        accept a nonterminal update; those remain separate explicit steps.
        """
        active = self._active
        if active is None:
            raise CollectionSessionError("NO_ACTIVE_COLLECTION_EPISODE")
        handler = active.coordinator.episode_handler
        if handler.ready is None:
            raise CollectionSessionError("ACTIVE_EPISODE_HAS_NO_READY_TOKEN")
        required = {
            "schema_version", "run_id", "episode_id", "scenario_instance_id",
            "terminated", "truncated", "terminal_reason",
        }
        if not required.issubset(receipt):
            raise CollectionSessionError("TERMINAL_RECEIPT_FIELDS_REQUIRED")
        if receipt["schema_version"] != "expert-episode-completion-1.0":
            raise CollectionSessionError("TERMINAL_RECEIPT_SCHEMA_MISMATCH")
        if receipt["run_id"] != active.run_id:
            raise CollectionSessionError("TERMINAL_RECEIPT_RUN_ID_MISMATCH")
        if receipt["episode_id"] != handler.ready.reset_generation:
            raise CollectionSessionError("TERMINAL_RECEIPT_EPISODE_ID_MISMATCH")
        if receipt["scenario_instance_id"] != handler.ready.scenario_instance_id:
            raise CollectionSessionError("TERMINAL_RECEIPT_SCENARIO_MISMATCH")
        terminated = receipt["terminated"] is True
        truncated = receipt["truncated"] is True
        if not (terminated or truncated):
            raise CollectionSessionError("TERMINAL_RECEIPT_NOT_TERMINAL")
        terminal_reason = receipt["terminal_reason"]
        outcomes = {
            "GOAL": "GOAL", "COLLISION": "COLLISION", "TIMEOUT": "TIMEOUT",
            "OTHER": "OTHER",
        }
        if terminal_reason not in outcomes:
            raise CollectionSessionError("TERMINAL_RECEIPT_REASON_INVALID")
        if handler.state is EpisodeState.CLOSED:
            return handler.end(outcome=outcomes[terminal_reason], terminated=terminated,
                               truncated=truncated)
        return handler.end(
            outcome=outcomes[terminal_reason], terminated=terminated, truncated=truncated,
            reason="VERIFIED_EXPERT_LIFECYCLE_TERMINAL_RECEIPT",
        )

    def abandon_active_episode(self, *, reason: str,
                               failure_type: str = "RUNTIME_FAILURE") -> dict[str, Any]:
        """Close an attempt with no trusted terminal receipt; admit nothing."""
        active = self._active
        if active is None:
            raise CollectionSessionError("NO_ACTIVE_COLLECTION_EPISODE")
        handler = active.coordinator.episode_handler
        if handler.state is not EpisodeState.CLOSED:
            end = handler.fail_integrity(reason)
        else:
            end = handler.end(outcome="ERROR", terminated=False, truncated=False, reason=reason)
        audit = {
            "session_id": self.session_id, "purpose": self.purpose,
            "request": asdict(active.request), "run_id": active.run_id,
            "episode_id": None if handler.ready is None else handler.ready.reset_generation,
            "scenario_instance_id": None if handler.ready is None else handler.ready.scenario_instance_id,
            "setup_status": "FAILED_AFTER_READY", "failure_type": failure_type,
            "failure_reason": reason, "handler_end": end,
            "accepted_transition_ids": [], "accepted_count_after_episode": self.accepted_count,
        }
        self._episode_audit.append(audit)
        self._active = None
        self._persist_progress()
        return audit

    def freeze(self) -> dict[str, Any]:
        if self._active is not None:
            raise CollectionSessionError("CANNOT_FREEZE_ACTIVE_EPISODE")
        if self.frozen:
            return dict(self._frozen_manifest)
        if self.accepted_count != self.target:
            raise CollectionSessionError("EXACT_QUOTA_REQUIRED_TO_FREEZE")
        ordered = sorted(self._accepted, key=lambda row: row["admission_sequence"])
        ids = [row["transition_id"] for row in ordered]
        manifest = {
            "schema_version": "collection-session-bank-1.0",
            "bank_name": PURPOSE_TO_BANK[self.purpose],
            "session_id": self.session_id,
            "purpose": self.purpose,
            "origin": PURPOSE_TO_ORIGIN[self.purpose],
            "target": self.target,
            "accepted_count": len(ordered),
            "transition_ids": ids,
            "transition_id_sha256": hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest(),
            "accepted_entries": ordered,
            "episode_audit": self._episode_audit,
        }
        manifest["manifest_sha256"] = _canonical_sha256(manifest)
        _collection_atomic_json(self._manifest_path, manifest)
        self._frozen_manifest = {**manifest, "manifest_path": str(self._manifest_path)}
        return dict(self._frozen_manifest)

    def status(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "purpose": self.purpose,
            "target": self.target,
            "accepted_count": self.accepted_count,
            "active_request_id": None if self._active is None else self._active.request.request_id,
            "status": "FROZEN" if self.frozen else "QUOTA_REACHED" if self.accepted_count == self.target else "READY_FOR_EPISODE",
        }


class CollectionRuntimeError(RuntimeError):
    """A host supplied an unsafe lifecycle result."""


@dataclass(frozen=True)
class RuntimeEpisodeResult:
    active: ActiveCollectionEpisode
    handler_end: dict[str, Any]
    audit: dict[str, Any]


class CollectionSessionRuntime:
    """Sequence one launch → terminal fact → review → immutable admission.

    A long-running caller invokes :meth:`run_one` repeatedly.  The launcher is
    responsible for selecting/loading the exact materialized world described
    by ``active.request``; the recorder remains the sole producer of Level-B
    entries.  Teardown is called after the receipt path has completed, even if
    review or admission refuses the attempt, so a later scenario cannot share
    a ROS/Gazebo session accidentally.
    """

    def __init__(
        self,
        *,
        manager: CollectionSessionManager,
        launch: Callable[[ActiveCollectionEpisode], None],
        wait_terminal_receipt: Callable[[ActiveCollectionEpisode], dict[str, Any]],
        read_review: Callable[[ActiveCollectionEpisode], EpisodeReview],
        read_level_b_candidates: Callable[[ActiveCollectionEpisode], list[dict[str, Any]]],
        teardown: Callable[[ActiveCollectionEpisode], None],
    ) -> None:
        self.manager = manager
        self._launch = launch
        self._wait_terminal_receipt = wait_terminal_receipt
        self._read_review = read_review
        self._read_level_b_candidates = read_level_b_candidates
        self._teardown = teardown

    def run_one(
        self, *, selector_config_id: str | None = None, reset_seed: int | None = None,
        scenario_instance_id: str | None = None,
    ) -> RuntimeEpisodeResult:
        active = self.manager.start_next_episode(
            selector_config_id=selector_config_id, reset_seed=reset_seed,
            scenario_instance_id=scenario_instance_id)
        launched = False
        try:
            self._launch(active)
            launched = True
            receipt = self._wait_terminal_receipt(active)
            if not isinstance(receipt, dict):
                raise CollectionRuntimeError("TERMINAL_RECEIPT_NOT_OBJECT")
            handler_end = self.manager.close_active_from_terminal_receipt(receipt)
            review = self._read_review(active)
            if not isinstance(review, EpisodeReview):
                raise CollectionRuntimeError("EPISODE_REVIEW_TYPE_REQUIRED")
            candidates = self._read_level_b_candidates(active)
            if not isinstance(candidates, list) or not all(isinstance(row, dict) for row in candidates):
                raise CollectionRuntimeError("LEVEL_B_CANDIDATES_LIST_REQUIRED")
            audit = self.manager.review_closed_episode(
                review=review, level_b_candidates=candidates)
            return RuntimeEpisodeResult(active=active, handler_end=handler_end, audit=audit)
        finally:
            # Do not start a second world before the first session's process
            # has been torn down.  If launch itself failed there is no child
            # contract to clean up.
            if launched:
                self._teardown(active)


if __name__ == "tld3_episode_manager":
    from core.episode_manager import TLD3EpisodeManager, clamp, yaw_from_quaternion, main


@lru_cache(maxsize=1)
def _terminal_authority_bindings():
    try:
        from gz.transport import Node as GazeboTransportNode
        from gz.msgs.pose_v_pb2 import Pose_V as GazeboPoseVector
    except ModuleNotFoundError:
        from gz.transport13 import Node as GazeboTransportNode
        from gz.msgs10.pose_v_pb2 import Pose_V as GazeboPoseVector
    return GazeboTransportNode, GazeboPoseVector


@lru_cache(maxsize=1)
def _terminal_authority_node_class():
    GazeboTransportNode, GazeboPoseVector = _terminal_authority_bindings()

    class TerminalAuthorityNode(Node):
        def __init__(self):
            super().__init__("qbot_terminal_authority")
            self.declare_parameter("world_name", "lab")
            self.declare_parameter("command_topic", "/qbot2e/terminal_authority/commands")
            self.declare_parameter("event_topic", "/qbot2e/terminal_authority/events")
            self.declare_parameter("retry_interval_s", 0.1)
            interval = float(self.get_parameter("retry_interval_s").value)
            if not 0 < interval < float("inf"):
                raise ValueError("retry_interval_s must be positive and finite")
            qos = QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE)
            self._publisher = self.create_publisher(
                String, str(self.get_parameter("event_topic").value), qos)
            self._subscription = self.create_subscription(
                String, str(self.get_parameter("command_topic").value), self._on_command, qos)
            self._protocol = TerminalAuthorityProtocol(producer_id="gazebo-terminal-authority",
                                                       receiver_id="sim09-trainer")
            self._lock = threading.Lock()
            self._last_pose_error = "no fresh Gazebo pose received"
            self._fault = None
            self._transport = GazeboTransportNode()
            topic = f"/world/{self.get_parameter('world_name').value}/pose/info"
            if not self._transport.subscribe(GazeboPoseVector, topic, self._on_pose):
                raise RuntimeError(f"failed to subscribe to Gazebo pose stream {topic}")
            self._timer = self.create_timer(interval, self._retry)
            self.get_logger().info(f"Terminal authority subscribed to {topic}")

        def _publish(self, payload):
            message = String()
            message.data = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
            self._publisher.publish(message)

        def _on_pose(self, message):
            with self._lock:
                try:
                    self._protocol.observe_pose(message, receipt_monotonic_ns=time.monotonic_ns())
                    self._last_pose_error = ""
                except (ValueError, AttributeError) as error:
                    # A new or partial pose update can lack either entity. The
                    # candidate remains pending until a valid pose or timeout.
                    self._last_pose_error = f"{type(error).__name__}: {error}"

        def _on_command(self, message):
            try:
                payload = json.loads(message.data)
                if not isinstance(payload, dict) or set(payload) != {"kind", "data"}:
                    raise ValueError("invalid authority command envelope")
                kind, data = payload["kind"], payload["data"]
                if not isinstance(data, dict):
                    raise ValueError("authority command data must be an object")
                now = time.monotonic()
                with self._lock:
                    if kind == "arm":
                        result = self._protocol.start(data, receipt_monotonic_ns=time.monotonic_ns())
                    elif kind == "candidate":
                        result = self._protocol.propose(data, now=now)
                    elif kind == "receipt":
                        result = self._protocol.acknowledge(data, now=now)
                    elif kind == "commit":
                        result = self._protocol.commit(data)
                    else:
                        raise ValueError("unknown authority command")
                if result is not None:
                    self._publish(result)
            except (ValueError, TypeError, KeyError, RuntimeError, TimeoutError, json.JSONDecodeError) as error:
                self.get_logger().warning(f"Terminal authority rejected {type(error).__name__}: {error}")
                with self._lock:
                    if self._protocol.failed and self._protocol.arm is not None:
                        self._fault = self._protocol._envelope(
                            "fault", reason=f"{type(error).__name__}: {error}",
                            last_pose_error=self._last_pose_error)
                if self._fault is not None:
                    self._publish(self._fault)

        def _retry(self):
            try:
                with self._lock:
                    result = self._fault if self._fault is not None else self._protocol.poll(now=time.monotonic())
                if result is not None:
                    self._publish(result)
            except TimeoutError as error:
                with self._lock:
                    self._fault = self._protocol._envelope(
                        "fault", reason=str(error), last_pose_error=self._last_pose_error)
                self._publish(self._fault)

    TerminalAuthorityNode.__qualname__ = "TerminalAuthorityNode"
    return TerminalAuthorityNode


def terminal_authority_main():
    TerminalAuthorityNode = _terminal_authority_node_class()
    rclpy.init()
    node = None
    try:
        node = TerminalAuthorityNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()



if __name__ == "terminal_authority_node":
    from core.episode_manager import TerminalAuthorityProtocol, terminal_authority_main as main
    from core.episode_manager import _terminal_authority_bindings, _terminal_authority_node_class
    GazeboTransportNode, GazeboPoseVector = _terminal_authority_bindings()
    TerminalAuthorityNode = _terminal_authority_node_class()


def _stamp_ns(message: object) -> int:
    stamp = getattr(getattr(message, "header", None), "stamp", None)
    return int(getattr(stamp, "sec", 0)) * 1_000_000_000 + int(getattr(stamp, "nanosec", 0))


def _yaw(message: Odometry) -> float:
    q = message.pose.pose.orientation
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class HandlerReadinessSmoke(Node):
    def __init__(self) -> None:
        super().__init__("qbot_handler_readiness_smoke")
        for name, default in (
            ("scenario_manifest", ""), ("materialization_index", ""),
            ("scenario_instance_id", ""), ("world_path", ""),
            ("request_id", ""), ("run_id", ""), ("output_path", ""), ("world_name", "lab"),
            ("collection_session_mode", False),
            ("collection_controller_source", "EXPERT"),
            ("scenario_ready_topic", "/qbot2e/scenario_readiness_evidence"),
            ("reset_generation", 1),
            ("clock_epoch_id", "readiness-smoke-reset-1"),
        ):
            self.declare_parameter(name, default)
        self.declare_parameter("setup_timeout_s", 20.0)
        self.declare_parameter("pose_tolerance", 1.0e-6)
        self.declare_parameter("reset_odom_tolerance_m", 0.20)
        self.declare_parameter("reset_yaw_tolerance_rad", 0.25)
        self.declare_parameter("goal_distance_tolerance_m", 0.35)

        self._manifest_path = Path(str(self.get_parameter("scenario_manifest").value)).expanduser().resolve()
        self._index_path = Path(str(self.get_parameter("materialization_index").value)).expanduser().resolve()
        self._scenario_id = str(self.get_parameter("scenario_instance_id").value).strip()
        self._world_path = Path(str(self.get_parameter("world_path").value)).expanduser().resolve()
        self._request_id = str(self.get_parameter("request_id").value).strip()
        self._configured_run_id = str(self.get_parameter("run_id").value).strip()
        self._output = Path(str(self.get_parameter("output_path").value)).expanduser().resolve()
        self._world = str(self.get_parameter("world_name").value).strip()
        self._timeout = float(self.get_parameter("setup_timeout_s").value)
        self._collection_session_mode = bool(
            self.get_parameter("collection_session_mode").value)
        self._collection_controller_source = str(
            self.get_parameter("collection_controller_source").value).strip().upper()
        if self._collection_controller_source not in {"EXPERT", "FREE_EXPLORE"}:
            raise ValueError("collection_controller_source must be EXPERT or FREE_EXPLORE")
        self._scenario_ready_topic = str(
            self.get_parameter("scenario_ready_topic").value).strip()
        if not all((self._scenario_id, self._request_id, str(self.get_parameter("output_path").value).strip(), self._world)):
            raise ValueError("scenario_instance_id, request_id, output_path, and world_name are required")
        if self._timeout <= 0.0:
            raise ValueError("setup_timeout_s must be positive")
        if self._collection_session_mode and not self._scenario_ready_topic:
            raise ValueError("collection session mode requires scenario_ready_topic")
        if self._collection_session_mode and not self._configured_run_id:
            raise ValueError("collection session mode requires run_id")

        self._runtime = load_s8_runtime_scenario(
            manifest_path=self._manifest_path, materialization_index_path=self._index_path,
            scenario_instance_id=self._scenario_id, expected_world_path=self._world_path,
            require_train_pool=False, require_contact_system=True,
        )
        rows = [json.loads(line) for line in self._manifest_path.read_text().splitlines() if line.strip()]
        self._record = next(row for row in rows if row["scenario_instance_id"] == self._scenario_id)
        index = json.loads(self._index_path.read_text())
        entry = next(row for row in index["entries"] if row["scenario_instance_id"] == self._scenario_id)
        self._materialization = json.loads(Path(entry["manifest_path"]).read_text())

        self._generation = int(self.get_parameter("reset_generation").value)
        self._epoch = str(self.get_parameter("clock_epoch_id").value).strip()
        if self._generation < 1 or not self._epoch:
            raise ValueError("reset_generation must be positive and clock_epoch_id must be nonempty")
        self._armed_at = 0
        self._deadline = 0.0
        self._launch_deadline = time.monotonic() + self._timeout
        self._last_reset_error = "Gazebo reset service not yet attempted"
        self._last_scene_query_error = "Gazebo pose stream not yet queried"
        self._goal_sent = False
        self._finished = False
        self._episode: EpisodeHandler | None = None
        self._ready_payload: dict[str, Any] | None = None
        self._ready_observation_stamp_ns = 0
        self._gate = EpisodeReadinessGate(
            odom_tolerance_m=float(self.get_parameter("reset_odom_tolerance_m").value),
            yaw_tolerance_rad=float(self.get_parameter("reset_yaw_tolerance_rad").value),
            goal_distance_tolerance_m=float(self.get_parameter("goal_distance_tolerance_m").value),
        )
        latched = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                             reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._goal_pub = self.create_publisher(Point, "/qbot2e/training_goal", latched)
        self._origin_pub = self.create_publisher(Pose2D, "/qbot2e/episode_odom_origin", latched)
        self._scenario_ready_pub = self.create_publisher(
            String, self._scenario_ready_topic, latched) if self._collection_session_mode else None
        self.create_subscription(Odometry, "/odom", self._on_odom, qos_profile_sensor_data)
        self.create_subscription(QbotObservation, "/qbot2e/observation", self._on_observation, 10)
        self._start_timer = self.create_timer(0.25, self._start_once)
        self._timeout_timer = self.create_timer(0.25, self._check_timeout)

    def _start_once(self) -> None:
        try:
            reply = subprocess.run(
                ["gz", "service", "-s", f"/world/{self._world}/control",
                 "--reqtype", "gz.msgs.WorldControl", "--reptype", "gz.msgs.Boolean",
                 # A full world reset breaks Gazebo Harmonic's contact sensor
                 # publishing. Reset model state without resetting systems or clock.
                 "--timeout", "1000", "--req", "reset: {model_only: true}"],
                text=True, capture_output=True, timeout=2.5, check=False, env=dict(os.environ),
            )
            if reply.returncode != 0 or "data: true" not in reply.stdout:
                raise RuntimeError(f"Gazebo reset failed: {reply.stderr[:300]}")
            self._start_timer.cancel()
            self._armed_at = time.monotonic_ns()
            self._deadline = time.monotonic() + self._timeout
            self._gate.arm(reset_generation=self._generation, clock_epoch_id=self._epoch,
                           armed_at_ns=self._armed_at)
        except Exception as exc:
            self._last_reset_error = f"{type(exc).__name__}:{exc}"
            if time.monotonic() > self._launch_deadline:
                self._fail(f"RESET_SERVICE_TIMEOUT:{self._last_reset_error}")

    def _on_odom(self, message: Odometry) -> None:
        if not self._armed_at or self._finished:
            return
        receipt = time.monotonic_ns()
        position = message.pose.pose.position
        try:
            self._gate.observe_odom(OdomSample(_stamp_ns(message), receipt,
                                               float(position.x), float(position.y), _yaw(message)))
            if not self._goal_sent:
                origin = Pose2D(x=float(position.x), y=float(position.y), theta=_yaw(message))
                self._origin_pub.publish(origin)
                spec = self._runtime.spec
                self._goal_pub.publish(Point(x=float(spec.goal_x), y=float(spec.goal_y), z=0.0))
                # The observation node uses Gazebo world poses when that
                # source is enabled, so its goal distance is the world-space
                # distance from the materialized start to the materialized
                # goal.  The historical zero-start scenes made ``hypot(goal)``
                # appear equivalent.  That is false for the approved
                # scrambled-start extension, where the probe must bind its
                # expected distance to the selected scenario start instead.
                start = self._record["start"]
                self._gate.publish_goal(
                    float(spec.goal_x) - float(start["x"]),
                    float(spec.goal_y) - float(start["y"]),
                    time.monotonic_ns(),
                )
                self._goal_sent = True
        except ReadinessGateError:
            return

    def _on_observation(self, message: QbotObservation) -> None:
        if not self._goal_sent or self._finished:
            return
        if self._episode is not None:
            if self._episode.state is EpisodeState.WAIT_FRESH_OBSERVATION:
                self._accept_post_ready_observation(message)
            return
        try:
            self._gate.observe_observation(ObservationSample(
                _stamp_ns(message), time.monotonic_ns(), len(message.vector),
                float(message.goal_distance_m), None,
            ))
            sensor = self._gate.evidence()
        except ReadinessGateError:
            return
        try:
            pose = subprocess.run(
                ["gz", "topic", "-e", "-t", f"/world/{self._world}/pose/info", "-n", "1"],
                text=True, capture_output=True, timeout=7.0, check=False, env=dict(os.environ),
            )
            if pose.returncode != 0 or not pose.stdout.strip():
                # ``gz topic`` is a short-lived transport client.  On a busy
                # launch it can fail before its discovery thread is fully
                # established (and some Harmonic builds have also emitted a
                # transient pthread-priority assertion).  A failed client is
                # not negative scene evidence.  Keep the gate closed and let
                # the next fresh observation retry until the setup deadline.
                self._last_scene_query_error = (
                    f"returncode={pose.returncode}:stderr={pose.stderr[:300]}"
                )
                return
        except (subprocess.TimeoutExpired, OSError) as exc:
            self._last_scene_query_error = f"{type(exc).__name__}:{exc}"
            return
        try:
            start = self._record["start"]
            goal = self._record["goal"]
            scene = verify_materialized_pose_info(
                manifest=self._materialization, pose_info_text=pose.stdout,
                robot_start_pose_world=(float(start["x"]), float(start["y"]), float(start["yaw"])),
                goal_world_xy=(float(goal["x"]), float(goal["y"])),
                tolerance=float(self.get_parameter("pose_tolerance").value),
            )
            binding = {"request_id": self._request_id, "scenario_instance_id": self._scenario_id,
                       "configuration_hash": self._runtime.configuration_hash,
                       "reset_generation": self._generation, "clock_epoch_id": self._epoch,
                       "world_name": self._world}
            sensor.update(binding)
            sensor.update({"ready_receipt_monotonic_ns": time.monotonic_ns(),
                           "evidence_ref": f"{self._output}#sensor"})
            scene.update(binding)
            scene["evidence_ref"] = f"{self._output}#scene"
            expected = {**binding, "catalog_hash": hashlib.sha256(self._manifest_path.read_bytes()).hexdigest(),
                        "robot_start_pose_world": [start["x"], start["y"], start["yaw"]],
                        "goal_world_xy": [goal["x"], goal["y"]]}
            ready = combine_readiness_evidence(sensor_evidence=sensor, scene_evidence=scene,
                                                expected=expected)
            token = ScenarioReady(
                request_id=ready["request_id"], scenario_instance_id=ready["scenario_instance_id"],
                catalog_hash=ready["catalog_hash"], reset_generation=ready["reset_generation"],
                world_name=ready["world_name"],
                robot_start_pose_world=tuple(ready["robot_start_pose_world"]),
                goal_world_xy=tuple(ready["goal_world_xy"]), scene_verified=True,
                robot_pose_verified=True, obstacle_poses_verified=True,
                goal_observation_verified=True, clock_epoch_id=ready["clock_epoch_id"],
                ready_receipt_monotonic_ns=ready["ready_receipt_monotonic_ns"],
                evidence_ref=ready["evidence_ref"],
                configuration_hash=ready["configuration_hash"],
                scenario_source_id=self._runtime.source_scenario_id,
                scenario_family_id=self._runtime.spec.category,
            )
            self._episode = EpisodeHandler(self._episode_artifact_root())
            if self._collection_session_mode:
                # The passive recorder lifecycle node consumes this exact
                # ScenarioReady proof.  This host never publishes a command.
                ready_message = String()
                ready_message.data = json.dumps({
                    "schema_version": "scenario-ready-1.0", **token.__dict__,
                    # Exclude raw frames that were queued before the verified
                    # post-reset readiness observation.
                    "minimum_observation_source_stamp_ns": int(
                        ready["sensor_source_stamp_ns"]),
                },
                                                sort_keys=True, separators=(",", ":"))
                assert self._scenario_ready_pub is not None
                self._scenario_ready_pub.publish(ready_message)
                self._episode.accept_ready(
                    token, self._collection_controller_source,
                    run_id=self._episode_run_id())
            else:
                self._episode.accept_ready(token, "PILOT", run_id=self._episode_run_id())
            if self._episode.state is not EpisodeState.WAIT_FRESH_OBSERVATION:
                raise RuntimeError(f"unexpected Episode Handler state: {self._episode.state}")
            self._ready_payload = ready
            self._ready_observation_stamp_ns = int(ready.get("sensor_source_stamp_ns") or 0)
        except Exception as exc:
            self._fail(f"VERIFICATION_FAILED:{type(exc).__name__}:{exc}")

    def _accept_post_ready_observation(self, message: QbotObservation) -> None:
        """Start EH only from an observation later than the readiness sample."""
        source_stamp = _stamp_ns(message)
        if source_stamp <= self._ready_observation_stamp_ns:
            return
        assert self._episode is not None and self._ready_payload is not None
        receipt = time.monotonic_ns()
        try:
            observation_ref = f"ros:/qbot2e/observation@{source_stamp}"
            self._episode.add_initial_observation(ObservationEvidence(
                ref=observation_ref, source_stamp_ns=source_stamp,
                receipt_monotonic_ns=receipt, source_epoch_id=self._epoch,
                vector=tuple(float(value) for value in message.vector),
                raw_depth_ref=None, goal_aware=True,
            ))
            if self._episode.state is not EpisodeState.RUNNING:
                raise RuntimeError(f"unexpected Episode Handler state: {self._episode.state}")
            self._on_episode_running(observation_ref, source_stamp)
        except Exception as exc:
            self._fail(f"EPISODE_START_FAILED:{type(exc).__name__}:{exc}")

    def _on_episode_running(self, observation_ref: str, source_stamp: int) -> None:
        """Either retain the no-motion proof or hand a verified scene to Teleop."""
        assert self._episode is not None and self._ready_payload is not None
        if self._collection_session_mode:
            # The selected controller is external to the Scenario Handler.
            # This host only proves and announces scene readiness, then
            # remains command-passive.
            self._deadline = 0.0
            status = ("READY_FOR_COMMAND_PASSIVE_EXPERT_SESSION"
                      if self._collection_controller_source == "EXPERT"
                      else "READY_FOR_COMMAND_PASSIVE_FREE_EXPLORE_SESSION")
            self._write({"status": status,
                         "scenario_ready_evidence": self._ready_payload,
                         "episode_handoff": {
                             "state": self._episode.state.value,
                             "controller_source": self._collection_controller_source,
                             "initial_observation_ref": observation_ref,
                             "initial_observation_source_stamp_ns": source_stamp,
                             "strictly_after_ready_observation": True,
                             "motion_commands_published": 0,
                         }})
            self.get_logger().info(
                "verified ScenarioReady published; command-passive "
                f"{self._collection_controller_source} session is armed")
            return
        try:
            reached_state = self._episode.state.value
            end = self._episode.abort("NO_MOTION_SMOKE_COMPLETE")
            if self._episode.state is not EpisodeState.CLOSED:
                raise RuntimeError(f"episode did not close: {self._episode.state}")
            self._write({"status": "PASS_NO_MOTION_EPISODE_LIFECYCLE",
                         "scenario_ready_evidence": self._ready_payload,
                         "episode_handoff": {
                             "reached_state": reached_state,
                             "final_state": self._episode.state.value,
                             "controller_source": "PILOT",
                             "initial_observation_ref": observation_ref,
                             "initial_observation_source_stamp_ns": source_stamp,
                             "strictly_after_ready_observation": True,
                             "action_tickets_created": 0,
                             "motion_commands_published": 0,
                             "episode_end": end,
                         }})
            self._finished = True
            self.get_logger().info(f"no-motion episode-lifecycle proof written to {self._output}")
        except Exception as exc:
            self._fail(f"EPISODE_COMPLETION_FAILED:{type(exc).__name__}:{exc}")

    def _episode_artifact_root(self) -> Path:
        return self._output.parent / "no_motion_episode_artifacts"

    def _episode_run_id(self) -> str:
        if self._collection_session_mode:
            return self._configured_run_id
        return f"{self._request_id}-NO-MOTION"

    def _check_timeout(self) -> None:
        if not self._armed_at and not self._finished and time.monotonic() > self._launch_deadline:
            self._fail(f"RESET_SERVICE_TIMEOUT:{self._last_reset_error}")
        elif self._deadline and not self._finished and time.monotonic() > self._deadline:
            self._fail(f"SETUP_TIMEOUT:{self._last_scene_query_error}")

    def _write(self, value: dict[str, Any]) -> None:
        self._output.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._output.with_suffix(self._output.suffix + ".tmp")
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(self._output)

    def _fail(self, reason: str) -> None:
        if self._finished:
            return
        self._finished = True
        self._write({"status": "FAIL", "reason": reason, "request_id": self._request_id,
                     "scenario_instance_id": self._scenario_id})
        self.get_logger().error(reason)


def handler_readiness_main() -> None:
    rclpy.init()
    node: HandlerReadinessSmoke | None = None
    try:
        node = HandlerReadinessSmoke()
        while rclpy.ok() and not node._finished:
            rclpy.spin_once(node, timeout_sec=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()



if __name__ == "handler_readiness_smoke":
    from core.episode_manager import (
        HandlerReadinessSmoke, _stamp_ns, _yaw, handler_readiness_main as main,
        EpisodeHandler, EpisodeState, ObservationEvidence, EpisodeReadinessGate,
        ObservationSample, OdomSample, ReadinessGateError,
    )
