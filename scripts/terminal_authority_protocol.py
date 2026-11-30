"""Transport-neutral source side of the episode terminal handshake.

Every message carries a run, arm, episode and scenario identity. This class is
not itself a ROS node; its caller must serialize and retry messages over the
chosen transport and stop the robot when the handshake is pending or fails.
"""
from __future__ import annotations

from dataclasses import asdict
import math
from typing import Any

from terminal_authority import TerminalAuthoritySession, TerminalCandidate
from terminal_confirmation import TerminalNotice, TerminalReceipt
from core.gazebo_interface import GazeboGoalObserver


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
