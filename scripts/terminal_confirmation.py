"""Episode-bound terminal delivery handshake, independent of ROS transport.

The transport must deliver these records between an evidence producer and the
trainer. This module does not decide whether physical evidence is sufficient.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal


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
