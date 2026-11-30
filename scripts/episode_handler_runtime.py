"""Pure, serialized one-episode coordinator for the ScenarioReady handoff.

The module deliberately does not publish commands, select scenarios, alter TD3
or admit replay.  It makes those integrations explicit inputs so that the
legacy Sim09 owner can be migrated behind a regression boundary.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any
import uuid

from scenario_handler_runtime import ScenarioReady
from episode_terminal_contract import TerminalEvidence, classify_terminal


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
