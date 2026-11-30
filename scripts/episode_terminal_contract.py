"""Source-bound terminal classification for the Episode Handler.

This module records all independently observed terminal flags.  Its outcome
precedence matches the current Sim09 implementation: collision suppresses a
simultaneous goal, and timeout applies only when neither occurred.  It does
not compute rewards or alter TD3's done/bootstrap semantics.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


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
