"""Atomic expert authorization from key lifecycle and observed command proof."""

from __future__ import annotations

from dataclasses import dataclass

from episode_expert_gate import EpisodeExpertGate
from episode_handler_runtime import ActionTicket, EpisodeHandler
from observed_command_evidence import ObservedCommandTracker


@dataclass(frozen=True)
class ExpertActionBinding:
    accepted: bool
    reason: str
    ticket: ActionTicket | None


class EpisodeExpertActionBinder:
    def __init__(self, handler: EpisodeHandler) -> None:
        self.handler = handler
        self.keys = EpisodeExpertGate()
        self.commands = ObservedCommandTracker()

    def accept_key_payload(self, payload: str):
        return self.keys.accept_payload(payload)

    def bind_command_payload(
        self, payload: str, *, requested: tuple[float, float],
        start_stamp_ns: int, end_stamp_ns: int,
    ) -> ExpertActionBinding:
        # Parse command evidence even when disarmed, preserving monotonic source
        # sequence validation while refusing to turn motion into inferred keys.
        observed = self.commands.accept(payload)
        decision = self.keys.authorize_interval(
            start_stamp_ns=start_stamp_ns, end_stamp_ns=end_stamp_ns)
        if not decision.accepted:
            return ExpertActionBinding(False, decision.reason, None)
        ticket = self.handler.issue_observed_action(
            requested=requested, observed=observed,
            start_stamp_ns=start_stamp_ns, end_stamp_ns=end_stamp_ns,
            key_gate=decision.key_gate,
        )
        return ExpertActionBinding(True, decision.reason, ticket)
