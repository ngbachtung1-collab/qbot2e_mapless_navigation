"""Runtime-neutral adapter joining expert evidence to immutable collection storage.

The future scenario manager supplies identity and authoritative reward/outcome.
This adapter owns no teleoperation and never infers key release from velocity.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

from expert_transition_core import ExpertTransitionCore, OpenResult, SourceObservation
from unified_collection_store import UnifiedCollectionStore


@dataclass(frozen=True)
class MeasuredObservation:
    source: SourceObservation
    linear_velocity_mps: float
    angular_velocity_radps: float
    goal_distance_m: float | None = None
    nearest_depth_normalized: float | None = None
    goal_angle_normalized: float | None = None


class ExpertRecorderRuntime:
    def __init__(self, root: Path, *, maximum_history_length: int = 18,
                 collection_phase: str = "EXPERT_KEYBOARD") -> None:
        self.collection_phase = collection_phase
        self.core = ExpertTransitionCore(maximum_history_length=maximum_history_length,
                                         collection_phase=collection_phase)
        self.store = UnifiedCollectionStore(root)
        self.latest: MeasuredObservation | None = None
        self.action_start_measurement: MeasuredObservation | None = None

    @property
    def has_pending_action(self) -> bool:
        return self.core.has_pending_action

    @property
    def awaits_first_consequence(self) -> bool:
        """Expose the one successor observation required to close an action."""
        return self.core.awaits_first_consequence

    def actor_history(self, history_length: int) -> list[list[float]] | None:
        """Return the latest complete source-true history for a shadow actor."""
        if history_length <= 0:
            raise ValueError("history_length must be positive")
        history = tuple(self.core._history)
        if len(history) < history_length:
            return None
        return [list(item.vector) for item in history[-history_length:]]

    def apply_key_event(self, event: dict[str, Any]):
        return self.core.apply_key_event(event)

    def add_observation(self, *, timestamp_ns: int, vector: list[float],
                        raw_depth_frame_id: str, linear_velocity_mps: float,
                        angular_velocity_radps: float, goal_distance_m: float | None = None,
                        nearest_depth_normalized: float | None = None,
                        goal_angle_normalized: float | None = None) -> MeasuredObservation:
        if not all(math.isfinite(float(v)) for v in (linear_velocity_mps, angular_velocity_radps)):
            raise ValueError("measured velocities must be finite")
        source = self.core.add_observation(
            timestamp_ns=timestamp_ns, vector=vector,
            raw_depth_frame_id=raw_depth_frame_id,
        )
        measured = MeasuredObservation(
            source, float(linear_velocity_mps), float(angular_velocity_radps),
            None if goal_distance_m is None else float(goal_distance_m),
            None if nearest_depth_normalized is None else float(nearest_depth_normalized),
            None if goal_angle_normalized is None else float(goal_angle_normalized),
        )
        self.latest = measured
        return measured

    def open_control_tick(self, *, tick_start_ns: int, identity: dict[str, Any],
                          normalized_action: list[float], command_v_mps: float,
                          command_omega_radps: float,
                          actor_evidence: dict[str, Any],
                          action_source_evidence: dict[str, Any] | None = None,
                          evidence_snapshot: Any = None,
                          evidence_key_event_id: str | None = None,
                          action_interrupted: bool = False) -> OpenResult:
        result = self.core.open_action(
            tick_start_ns=tick_start_ns, identity=identity,
            normalized_action=normalized_action, command_v_mps=command_v_mps,
            command_omega_radps=command_omega_radps, actor_evidence=actor_evidence,
            action_source_evidence=action_source_evidence,
            evidence_snapshot=evidence_snapshot,
            evidence_key_event_id=evidence_key_event_id,
            action_interrupted=action_interrupted,
        )
        if result.accepted:
            if self.latest is None:
                raise RuntimeError("accepted action lacks a measured source observation")
            self.action_start_measurement = self.latest
        return result

    def close_control_tick(self, *, tick_end_ns: int, consequence: MeasuredObservation,
                           reward_total: float, reward_components: dict[str, Any] | None,
                           terminated: bool, truncated: bool,
                           terminal_reason: str,
                           dynamic_obstacle_evidence: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        start = self.action_start_measurement
        if start is None:
            raise RuntimeError("no accepted expert action measurement")
        elapsed = (consequence.source.timestamp_ns - start.source.timestamp_ns) / 1e9
        if elapsed <= 0.0:
            raise ValueError("acceleration requires increasing source timestamps")
        linear_acceleration = (
            consequence.linear_velocity_mps - start.linear_velocity_mps
        ) / elapsed
        angular_acceleration = (
            consequence.angular_velocity_radps - start.angular_velocity_radps
        ) / elapsed
        row = self.core.close_action(
            tick_end_ns=tick_end_ns, consequence=consequence.source,
            measured_v_mps=consequence.linear_velocity_mps,
            measured_omega_radps=consequence.angular_velocity_radps,
            measured_linear_acceleration_mps2=linear_acceleration,
            measured_angular_acceleration_radps2=angular_acceleration,
            reward_total=reward_total, reward_components=reward_components,
            terminated=terminated, truncated=truncated,
            terminal_reason=terminal_reason,
        )
        if dynamic_obstacle_evidence is not None:
            row["dynamic_obstacle_evidence"] = dynamic_obstacle_evidence
        self.action_start_measurement = None
        return self.store.append(row)

    def reset_episode(self) -> None:
        if self.core.has_pending_action:
            raise RuntimeError("cannot reset while an expert action awaits its consequence")
        maximum = self.core.maximum_history_length
        self.core = ExpertTransitionCore(maximum_history_length=maximum,
                                         collection_phase=self.collection_phase)
        self.latest = None
        self.action_start_measurement = None
