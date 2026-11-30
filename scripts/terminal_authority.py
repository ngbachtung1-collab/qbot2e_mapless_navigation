"""Bind terminal notices to one scene and independent Gazebo goal evidence."""
from __future__ import annotations

from dataclasses import dataclass
import math

from terminal_confirmation import (
    ReceiptConfirmation, TerminalNotice, TerminalNoticeProducer, TerminalReceipt,
)
from core.gazebo_interface import GazeboGoalEvidence, GazeboGoalObserver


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
