"""Source-true expert transition state machine, independent of ROS execution.

The caller supplies observed keyboard events, observations, commands and
consequences.  This core never infers release from velocity and never publishes
a command.  It opens actions only while a movement key is held, but permits an
already-open action to receive its immediate next observation after release.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any

from teleop_evidence import TeleopEvidenceGate, TeleopEvidenceSnapshot, decide_expert_step


class ExpertTransitionError(ValueError):
    pass


@dataclass(frozen=True)
class SourceObservation:
    timestamp_ns: int
    vector: tuple[float, ...]
    raw_depth_frame_id: str


@dataclass(frozen=True)
class OpenResult:
    accepted: bool
    reason: str


def _vector(value: Any, length: int, field: str) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ExpertTransitionError(f"{field} must contain exactly {length} values")
    try:
        result = tuple(float(item) for item in value)
    except (TypeError, ValueError) as exc:
        raise ExpertTransitionError(f"{field} contains a nonnumeric value") from exc
    if not all(math.isfinite(item) for item in result):
        raise ExpertTransitionError(f"{field} contains a non-finite value")
    return result


def _finite(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ExpertTransitionError(f"{field} must be finite")
    return float(value)


class ExpertTransitionCore:
    """Gate and assemble immediate one-step expert rows from source evidence."""

    def __init__(self, *, maximum_history_length: int = 18,
                 collection_phase: str = "EXPERT_KEYBOARD") -> None:
        if maximum_history_length <= 0:
            raise ValueError("maximum_history_length must be positive")
        self.maximum_history_length = maximum_history_length
        if collection_phase not in {"EXPERT_KEYBOARD", "AUTONOMOUS_EXPLORATION"}:
            raise ValueError("unsupported collection_phase")
        self.collection_phase = collection_phase
        self._gate = TeleopEvidenceGate()
        self._snapshot: TeleopEvidenceSnapshot | None = None
        self._latest_key_event_id: str | None = None
        self._history: deque[SourceObservation] = deque(maxlen=maximum_history_length)
        self._pending: dict[str, Any] | None = None
        self._last_observation_stamp: int | None = None

    @property
    def has_pending_action(self) -> bool:
        return self._pending is not None

    @property
    def awaits_first_consequence(self) -> bool:
        """Whether the open action still needs its immediate successor."""
        return self._pending is not None and self._pending["first_consequence"] is None

    def apply_key_event(self, event: dict[str, Any]) -> TeleopEvidenceSnapshot:
        snapshot = self._gate.apply_event(event)
        sequence = event.get("event_seq")
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 1:
            raise ExpertTransitionError("key event requires a positive event_seq")
        self._snapshot = snapshot
        self._latest_key_event_id = f"teleop-event:{sequence}"
        if self._pending is not None and not snapshot.expert_eligible:
            self._pending["action_interrupted"] = True
            self._pending["interrupting_key_event_id"] = self._latest_key_event_id
            self._pending["interrupt_reason"] = snapshot.eligibility_status
        return snapshot

    def add_observation(self, *, timestamp_ns: int, vector: list[float] | tuple[float, ...],
                        raw_depth_frame_id: str) -> SourceObservation:
        if isinstance(timestamp_ns, bool) or not isinstance(timestamp_ns, int) or timestamp_ns < 0:
            raise ExpertTransitionError("observation timestamp must be a nonnegative integer")
        if self._last_observation_stamp is not None and timestamp_ns <= self._last_observation_stamp:
            raise ExpertTransitionError("observation timestamps must be strictly increasing")
        if not isinstance(raw_depth_frame_id, str) or not raw_depth_frame_id:
            raise ExpertTransitionError("observation requires an exact raw-depth frame identity")
        observation = SourceObservation(timestamp_ns, _vector(vector, 22, "observation"), raw_depth_frame_id)
        if self._pending is not None:
            if self._pending["first_consequence"] is not None:
                raise ExpertTransitionError("pending action must close on the first following observation")
            self._pending["first_consequence"] = observation
        self._history.append(observation)
        self._last_observation_stamp = timestamp_ns
        return observation

    def open_action(self, *, tick_start_ns: int, identity: dict[str, Any],
                    normalized_action: list[float] | tuple[float, ...], command_v_mps: float,
                    command_omega_radps: float, actor_evidence: dict[str, Any],
                    action_source_evidence: dict[str, Any] | None = None,
                    evidence_snapshot: TeleopEvidenceSnapshot | None = None,
                    evidence_key_event_id: str | None = None,
                    action_interrupted: bool = False) -> OpenResult:
        if self._pending is not None:
            raise ExpertTransitionError("cannot open a second expert action before closing the first")
        if isinstance(tick_start_ns, bool) or not isinstance(tick_start_ns, int) or tick_start_ns < 0:
            raise ExpertTransitionError("tick_start_ns must be a nonnegative integer")
        snapshot = evidence_snapshot or self._snapshot
        key_event_id = evidence_key_event_id or self._latest_key_event_id
        if self.collection_phase == "EXPERT_KEYBOARD":
            if snapshot is None:
                return OpenResult(False, "NO_KEY_EVIDENCE")
            decision = decide_expert_step(
                snapshot, tick_start_ns=tick_start_ns, key_event_id=key_event_id
            )
            if not decision.accepted:
                return OpenResult(False, decision.reason)
            accepted_key_event_id = decision.key_event_id
            held_keys = list(snapshot.held_movement_keys)
        else:
            accepted_key_event_id = None
            held_keys = []
        if not self._history:
            return OpenResult(False, "NO_SOURCE_OBSERVATION")
        required_identity = (
            "run_id", "episode_id", "step_id", "scenario_instance_id",
            "scenario_source_id", "scenario_family_id", "configuration_hash",
            "source_epoch_id",
        )
        missing = [field for field in required_identity if identity.get(field) in (None, "")]
        if missing:
            raise ExpertTransitionError(f"missing expert action identity: {missing}")
        status = actor_evidence.get("actor_output_status")
        if status in {"SHADOW_FROZEN_ACTOR", "LIVE_ACTOR_PRE_NOISE"}:
            proposal = _vector(actor_evidence.get("actor_pre_noise_proposal"), 2, "actor_pre_noise_proposal")
            checkpoint = actor_evidence.get("actor_checkpoint_id")
            call_id = actor_evidence.get("actor_call_id")
            if not all(isinstance(value, str) and value for value in (checkpoint, call_id)):
                raise ExpertTransitionError("shadow actor requires checkpoint and call identities")
            actor_missing_reason = None
        elif status == "ACTOR_NOT_AVAILABLE":
            if actor_evidence.get("actor_pre_noise_proposal") is not None:
                raise ExpertTransitionError("unavailable actor cannot contain a proposal")
            reason = actor_evidence.get("actor_missing_reason")
            if not isinstance(reason, str) or not reason:
                raise ExpertTransitionError("unavailable actor requires an explicit reason")
            proposal, actor_missing_reason = None, reason
        else:
            raise ExpertTransitionError("expert actions require shadow actor evidence or explicit unavailability")

        observation = self._history[-1]
        history_t = tuple(self._history)
        source_evidence = None if action_source_evidence is None else dict(action_source_evidence)
        self._pending = {
            **identity,
            "tick_start_ns": tick_start_ns,
            "observation_t": observation,
            "history_t": history_t,
            "normalized_action": _vector(normalized_action, 2, "normalized_action"),
            "command_v_mps": _finite(command_v_mps, "command_v_mps"),
            "command_omega_radps": _finite(command_omega_radps, "command_omega_radps"),
            "key_event_id": accepted_key_event_id,
            "held_movement_keys": held_keys,
            "actor_output_status": status,
            "actor_pre_noise_proposal": None if proposal is None else list(proposal),
            "actor_checkpoint_id": actor_evidence.get("actor_checkpoint_id"),
            "actor_call_id": actor_evidence.get("actor_call_id"),
            "actor_missing_reason": actor_missing_reason,
            "actor_angular_saturation": actor_evidence.get("actor_angular_saturation"),
            "actor_history_source_observation_stamps_ns":
                actor_evidence.get("actor_history_source_observation_stamps_ns"),
            "actor_history_raw_depth_frame_ids":
                actor_evidence.get("actor_history_raw_depth_frame_ids"),
            "action_source_evidence": source_evidence,
            "action_interrupted": bool(action_interrupted),
            "interrupting_key_event_id": None,
            "interrupt_reason": None,
            "first_consequence": None,
        }
        return OpenResult(True, "HELD_MOVEMENT_KEY" if self.collection_phase == "EXPERT_KEYBOARD"
                          else "AUTONOMOUS_ACTION_SOURCE_VERIFIED")

    def close_action(self, *, tick_end_ns: int, consequence: SourceObservation,
                     measured_v_mps: float, measured_omega_radps: float,
                     reward_total: float, reward_components: dict[str, Any] | None,
                     terminated: bool, truncated: bool, terminal_reason: str,
                     measured_linear_acceleration_mps2: float | None = None,
                     measured_angular_acceleration_radps2: float | None = None) -> dict[str, Any]:
        if self._pending is None:
            raise ExpertTransitionError("no expert action is open")
        pending = self._pending
        if consequence is not pending["first_consequence"] or consequence is not self._history[-1]:
            raise ExpertTransitionError("consequence must be the first following source observation")
        if consequence.timestamp_ns <= pending["observation_t"].timestamp_ns:
            raise ExpertTransitionError("consequence is not the immediate later observation")
        if not isinstance(tick_end_ns, int) or tick_end_ns <= pending["tick_start_ns"]:
            raise ExpertTransitionError("control interval must be positive")
        if terminal_reason not in {"GOAL", "COLLISION", "TIMEOUT", "OTHER", "NONE"}:
            raise ExpertTransitionError("invalid terminal reason")
        history_tp1 = tuple(self._history)
        if history_tp1[-1] != consequence:
            raise ExpertTransitionError("next history does not end at consequence")
        history_t = pending["history_t"]
        row = {
            "schema_version": "unified-level-a-1.0",
            "ledger_row_id": f"{pending['run_id']}:{pending['episode_id']}:{pending['step_id']}",
            "run_id": pending["run_id"],
            "episode_id": pending["episode_id"],
            "step_id": pending["step_id"],
            "scenario_instance_id": pending["scenario_instance_id"],
            "scenario_source_id": pending["scenario_source_id"],
            "scenario_family_id": pending["scenario_family_id"],
            "configuration_hash": pending["configuration_hash"],
            "source_epoch_id": pending["source_epoch_id"],
            "collection_phase": self.collection_phase,
            "command_source": ("GAZEBO_HARMONIC_GUI_TELEOP"
                               if self.collection_phase == "EXPERT_KEYBOARD"
                               else "REPRODUCIBLE_RANDOM_EXPLORATION"),
            "control_mode": self.collection_phase,
            "clock_id": "STEADY_MONOTONIC_NS",
            "control_tick_start_ns": pending["tick_start_ns"],
            "control_tick_end_ns": tick_end_ns,
            "observation_t": list(pending["observation_t"].vector),
            "observation_tp1": list(consequence.vector),
            "observation_t_source_stamp_ns": pending["observation_t"].timestamp_ns,
            "observation_tp1_source_stamp_ns": consequence.timestamp_ns,
            "normalized_action_executed": list(pending["normalized_action"]),
            "command_v_mps": pending["command_v_mps"],
            "command_omega_radps": pending["command_omega_radps"],
            "measured_v_mps": _finite(measured_v_mps, "measured_v_mps"),
            "measured_omega_radps": _finite(measured_omega_radps, "measured_omega_radps"),
            "measured_linear_acceleration_mps2": (
                None if measured_linear_acceleration_mps2 is None else
                _finite(measured_linear_acceleration_mps2, "measured_linear_acceleration_mps2")
            ),
            "measured_angular_acceleration_radps2": (
                None if measured_angular_acceleration_radps2 is None else
                _finite(measured_angular_acceleration_radps2, "measured_angular_acceleration_radps2")
            ),
            "measured_acceleration_status": (
                "DERIVED_FROM_CONSECUTIVE_SOURCE_TIMESTAMPS"
                if measured_linear_acceleration_mps2 is not None
                and measured_angular_acceleration_radps2 is not None
                else "UNAVAILABLE"
            ),
            "reward_total": _finite(reward_total, "reward_total"),
            "reward_components": reward_components,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "terminal_reason": terminal_reason,
            "keyboard_pressed": self.collection_phase == "EXPERT_KEYBOARD",
            "key_event_id": pending["key_event_id"],
            "held_movement_keys_at_action": pending["held_movement_keys"],
            "action_interrupted": pending["action_interrupted"],
            "interrupting_key_event_id": pending["interrupting_key_event_id"],
            "interrupt_reason": pending["interrupt_reason"],
            "actor_output_status": pending["actor_output_status"],
            "actor_pre_noise_proposal": pending["actor_pre_noise_proposal"],
            "actor_checkpoint_id": pending["actor_checkpoint_id"],
            "actor_call_id": pending["actor_call_id"],
            "actor_missing_reason": pending["actor_missing_reason"],
            "actor_angular_saturation": pending["actor_angular_saturation"],
            "actor_history_source_observation_stamps_ns":
                pending["actor_history_source_observation_stamps_ns"],
            "actor_history_raw_depth_frame_ids":
                pending["actor_history_raw_depth_frame_ids"],
            "action_source_evidence": pending["action_source_evidence"],
            "raw_depth_frame_id_t": pending["observation_t"].raw_depth_frame_id,
            "raw_depth_frame_id_tp1": consequence.raw_depth_frame_id,
            "history_source_observation_stamps_ns": [item.timestamp_ns for item in history_t],
            "history_source_ref": {
                "status": "SOURCE_TRUE",
                "maximum_history_length": self.maximum_history_length,
                "history_t_observation_stamps_ns": [item.timestamp_ns for item in history_t],
                "history_tp1_observation_stamps_ns": [item.timestamp_ns for item in history_tp1],
                "history_t_raw_depth_frame_ids": [item.raw_depth_frame_id for item in history_t],
                "history_tp1_raw_depth_frame_ids": [item.raw_depth_frame_id for item in history_tp1],
                "history_t_observations": [list(item.vector) for item in history_t],
                "history_tp1_observations": [list(item.vector) for item in history_tp1],
            },
        }
        self._pending = None
        return row
