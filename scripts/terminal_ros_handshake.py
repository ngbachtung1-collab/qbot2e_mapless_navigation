"""Shared ROS-side terminal handshake callbacks for native Sim09 nodes."""
from __future__ import annotations

import json
import time

from std_msgs.msg import String


class TerminalRosHandshakeMixin:
    def _send_terminal_command(self, payload: dict) -> None:
        message = String()
        message.data = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        self._terminal_publisher.publish(message)

    def _terminal_handshake_tick(self) -> None:
        client = self._terminal_client
        if client is None or self._terminal_failed:
            return
        now = time.monotonic()
        try:
            if self._terminal_goal_wait_deadline is not None and now > self._terminal_goal_wait_deadline:
                raise TimeoutError("no synchronized trainer observation after Gazebo goal signal")
            payload = client.outgoing(now=now)
            if payload is not None:
                self._send_terminal_command(payload)
        except Exception as exc:
            self._terminal_fail(f"handshake retry failed: {type(exc).__name__}: {exc}")

    def _on_terminal_authority_event(self, message: String) -> None:
        client = self._terminal_client
        if client is None or self._terminal_failed:
            return
        try:
            event = json.loads(message.data)
            changed = client.receive(event, now=time.monotonic())
            if not changed:
                return
            if client.state == "FAILED":
                self._terminal_fail(client.failure_reason or "terminal authority failed")
                return
            if client.state == "ACTIVE" and client.goal_signal is not None:
                if self._terminal_goal_wait_deadline is None:
                    self._publish_stop("Gazebo goal observed; waiting for matching observation")
                    self._terminal_goal_wait_deadline = time.monotonic() + self._terminal_timeout_s
                    self._log("info", "terminal", "goal-evidence", "received",
                              f"episode={self._episode_id}; waiting for synchronized observation")
            if client.state == "ACCEPTED":
                self._admit_confirmed_episode()
                return
            payload = client.outgoing(now=time.monotonic())
            if payload is not None:
                self._send_terminal_command(payload)
        except Exception as exc:
            self._terminal_fail(f"terminal event rejected: {type(exc).__name__}: {exc}")
