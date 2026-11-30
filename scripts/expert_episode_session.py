"""Command-passive orchestration of one expert EpisodeHandler session.

The ROS-facing host supplies observations, Teleop observer evidence, and the
already-authoritative reward/terminal result. This module has no ROS imports
and no motion publisher; it joins those facts to EpisodeHandler and recorder.
"""

from __future__ import annotations

from typing import Any

from episode_expert_action_binder import EpisodeExpertActionBinder, ExpertActionBinding
from episode_handler_runtime import EpisodeHandler, ObservationEvidence
from expert_recorder_publishers import ExpertEpisodeRecorderBridge


class ExpertEpisodeSession:
    """One strict expert session; motion and reward authority stay outside."""

    def __init__(self, *, handler: EpisodeHandler, recorder: ExpertEpisodeRecorderBridge) -> None:
        if handler.controller_source != "EXPERT":
            raise ValueError("expert session requires an EXPERT EpisodeHandler")
        self.handler = handler
        self.recorder = recorder
        self.actions = EpisodeExpertActionBinder(handler)
        self._started = False
        self._closed = False

    def start_after_fresh_observation(self, observation: ObservationEvidence) -> None:
        if self._started or self._closed:
            raise RuntimeError("expert session is already started or closed")
        self.handler.add_initial_observation(observation)
        self.recorder.publish_started_after_handler()
        self._started = True

    def accept_key_event(self, payload: str) -> Any:
        if self._closed:
            raise RuntimeError("expert session is closed")
        return self.actions.accept_key_payload(payload)

    def bind_observed_command(self, payload: str, *, requested: tuple[float, float],
                              start_stamp_ns: int, end_stamp_ns: int) -> ExpertActionBinding:
        if not self._started or self._closed:
            raise RuntimeError("expert session is not running")
        return self.actions.bind_command_payload(
            payload, requested=requested, start_stamp_ns=start_stamp_ns,
            end_stamp_ns=end_stamp_ns)

    def complete_authoritative_step(
        self, successor: ObservationEvidence, *, reward_total: float,
        reward_components: dict[str, float], terminated: bool = False,
        truncated: bool = False, outcome: str = "RUNNING", **kwargs: Any,
    ) -> dict[str, Any]:
        """Commit only a result produced by the external reward authority."""
        if not self._started or self._closed:
            raise RuntimeError("expert session is not running")
        row = self.handler.complete_action(
            successor, reward_total=reward_total, reward_components=reward_components,
            terminated=terminated, truncated=truncated, outcome=outcome, **kwargs)
        self.recorder.publish_committed_after_handler(row)
        if self.handler.state.value == "CLOSED":
            self.recorder.publish_ended_after_handler()
            self._closed = True
        return row

    def abort(self, reason: str) -> dict[str, Any]:
        if not self._started or self._closed:
            raise RuntimeError("expert session is not running")
        end = self.handler.abort(reason)
        self.recorder.publish_ended_after_handler()
        self._closed = True
        return end
