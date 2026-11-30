"""Trainer side of the episode terminal message handshake."""
from __future__ import annotations

from dataclasses import asdict
import math
from typing import Any

from terminal_confirmation import (
    ReceiptConfirmation, TerminalConfirmationGate, TerminalNotice, TerminalReceipt,
)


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
