"""Publisher adapter from an existing EpisodeHandler to the passive recorder.

The adapter owns neither scene selection nor motion.  Its caller supplies the
already-authoritative handler lifecycle and calls the three explicit methods
at start, after a committed action, and at end.  Messages are plain JSON on
the two recorder contracts so the recorder remains the only writer of Level A.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Callable, Protocol

try:
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String
except ModuleNotFoundError:  # Keep the handler-side contract testable without ROS.
    rclpy = None
    Node = object
    String = Any


_TERMINAL_REASON = {
    "RUNNING": "NONE", "GOAL": "GOAL", "COLLISION": "COLLISION",
    "TIMEOUT": "TIMEOUT", "ABORTED": "OTHER", "ERROR": "OTHER",
}

EPISODE_EVENT_TOPIC = "/qbot2e/expert_episode_events"
STEP_RESULT_TOPIC = "/qbot2e/expert_step_results"


class _RosPublisher(Protocol):
    def publish(self, message: Any) -> None:
        ...


@dataclass(frozen=True)
class ExpertRecorderIdentity:
    run_id: str
    episode_id: int
    source_epoch_id: str
    scenario_instance_id: str
    scenario_source_id: str
    scenario_family_id: str
    configuration_hash: str

    def as_message(self, *, event: str, event_seq: int) -> dict[str, Any]:
        if event not in {"EPISODE_START", "EPISODE_END"}:
            raise ValueError("unsupported recorder episode event")
        if self.episode_id < 1:
            raise ValueError("episode_id must be positive")
        if event_seq < 1:
            raise ValueError("event_seq must be positive")
        message = {"event": event, "event_seq": event_seq}
        message.update(self.__dict__)
        if not all(isinstance(value, str) and value for name, value in message.items()
                   if name not in {"event_seq", "episode_id"}):
            raise ValueError("expert recorder identity fields must be nonempty strings")
        return message


class ExpertRecorderPublisher:
    """Serialize existing handler facts onto the two passive-recorder topics."""

    def __init__(self, *, episode_publish: Callable[[str], None], result_publish: Callable[[str], None],
                 identity: ExpertRecorderIdentity) -> None:
        self._episode_publish = episode_publish
        self._result_publish = result_publish
        self.identity = identity
        self._event_seq = 0
        self._started = False
        self._ended = False

    def publish_start(self) -> dict[str, Any]:
        if self._started or self._ended:
            raise RuntimeError("expert recorder episode is already started or closed")
        self._event_seq += 1
        message = self.identity.as_message(event="EPISODE_START", event_seq=self._event_seq)
        self._episode_publish(json.dumps(message, sort_keys=True, separators=(",", ":")))
        self._started = True
        return message

    def publish_step_result(self, committed_row: dict[str, Any]) -> dict[str, Any]:
        if not self._started or self._ended:
            raise RuntimeError("step result requires an active expert recorder episode")
        if committed_row.get("run_id") != self.identity.run_id:
            raise ValueError("committed row run_id differs from publisher identity")
        stamp = committed_row.get("next_obs_source_stamp_ns")
        if not isinstance(stamp, int) or stamp <= 0:
            raise ValueError("committed row lacks a positive successor source timestamp")
        outcome = str(committed_row.get("outcome", "RUNNING"))
        if outcome not in _TERMINAL_REASON:
            raise ValueError(f"unsupported handler outcome={outcome!r}")
        reward = committed_row.get("reward_total")
        if (not isinstance(reward, (int, float))
                or not math.isfinite(float(reward))):
            raise ValueError("committed row lacks authoritative finite reward_total")
        components = committed_row.get("reward_components")
        if not isinstance(components, dict):
            raise ValueError("committed row lacks authoritative reward_components")
        message = {
            "observation_source_stamp_ns": stamp,
            "reward_total": float(reward),
            "reward_components": components,
            "terminated": bool(committed_row.get("terminated")),
            "truncated": bool(committed_row.get("truncated")),
            "terminal_reason": _TERMINAL_REASON[outcome],
        }
        self._result_publish(json.dumps(message, sort_keys=True, separators=(",", ":")))
        return message

    def publish_end(self) -> dict[str, Any]:
        if not self._started or self._ended:
            raise RuntimeError("expert recorder end requires one active episode")
        self._event_seq += 1
        message = self.identity.as_message(event="EPISODE_END", event_seq=self._event_seq)
        self._episode_publish(json.dumps(message, sort_keys=True, separators=(",", ":")))
        self._ended = True
        return message


class ExpertRecorderRosTopics:
    """Bind the pure contract publisher to the recorder's two ROS topics.

    This small layer deliberately has no subscriptions and no timers.  The
    authoritative episode host must call ``publish_start``,
    ``publish_step_result`` and ``publish_end`` at its own lifecycle points;
    therefore this adapter cannot create actions, commands, rewards, or a
    terminal outcome on its own.
    """

    def __init__(self, *, episode_publisher: _RosPublisher,
                 result_publisher: _RosPublisher, identity: ExpertRecorderIdentity,
                 message_type: Callable[[], Any] = String) -> None:
        if message_type is Any:
            raise RuntimeError("source ROS 2 before binding recorder publishers")
        self._message_type = message_type
        self._episode_publisher = episode_publisher
        self._result_publisher = result_publisher
        self._contract = ExpertRecorderPublisher(
            episode_publish=self._publish_episode,
            result_publish=self._publish_result,
            identity=identity,
        )
        self.identity = identity

    def _message(self, payload: str) -> Any:
        message = self._message_type()
        message.data = payload
        return message

    def _publish_episode(self, payload: str) -> None:
        self._episode_publisher.publish(self._message(payload))

    def _publish_result(self, payload: str) -> None:
        self._result_publisher.publish(self._message(payload))

    def publish_start(self) -> dict[str, Any]:
        return self._contract.publish_start()

    def publish_step_result(self, committed_row: dict[str, Any]) -> dict[str, Any]:
        return self._contract.publish_step_result(committed_row)

    def publish_end(self) -> dict[str, Any]:
        return self._contract.publish_end()


class ExpertRecorderRosPublisher(Node):
    """ROS 2 publisher endpoint for an existing authoritative episode host.

    Construct it in the host that owns ``EpisodeHandler``; this class exposes
    no control loop and cannot be used as a replacement episode manager.
    """

    def __init__(self, *, identity: ExpertRecorderIdentity,
                 episode_topic: str = EPISODE_EVENT_TOPIC,
                 result_topic: str = STEP_RESULT_TOPIC) -> None:
        if rclpy is None:
            raise RuntimeError("source ROS 2 before creating recorder publishers")
        super().__init__("qbot2e_expert_recorder_publishers")
        self._topics = ExpertRecorderRosTopics(
            episode_publisher=self.create_publisher(String, episode_topic, 10),
            result_publisher=self.create_publisher(String, result_topic, 50),
            identity=identity,
        )
        self.identity = identity

    def publish_start(self) -> dict[str, Any]:
        return self._topics.publish_start()

    def publish_step_result(self, committed_row: dict[str, Any]) -> dict[str, Any]:
        return self._topics.publish_step_result(committed_row)

    def publish_end(self) -> dict[str, Any]:
        return self._topics.publish_end()


class ExpertEpisodeRecorderBridge:
    """Publish only after the existing handler has committed each lifecycle fact.

    This class never calls the handler's start, action, reward, or end methods.
    A ROS session host must call the bridge after its own successful handler
    operation, keeping the handler as the only lifecycle authority.
    """

    def __init__(self, *, handler: Any, publisher: Any) -> None:
        self._handler = handler
        self._publisher = publisher
        expected = self.identity_from_handler(handler)
        if getattr(publisher, "identity", None) != expected:
            raise ValueError("publisher identity must exactly match bound handler identity")
        self._started = False
        self._ended = False

    @staticmethod
    def identity_from_handler(handler: Any) -> ExpertRecorderIdentity:
        ready = getattr(handler, "ready", None)
        run_id = getattr(handler, "run_id", None)
        if getattr(handler, "controller_source", None) != "EXPERT":
            raise ValueError("recorder bridge only permits EXPERT handler sessions")
        values = (run_id, getattr(ready, "clock_epoch_id", None),
                  getattr(ready, "scenario_instance_id", None),
                  getattr(ready, "scenario_source_id", None),
                  getattr(ready, "scenario_family_id", None),
                  getattr(ready, "configuration_hash", None))
        if not all(isinstance(value, str) and value for value in values):
            raise ValueError("handler lacks authoritative recorder identity fields")
        # EpisodeHandler owns exactly one episode within its run directory.
        return ExpertRecorderIdentity(
            run_id=run_id, episode_id=1, source_epoch_id=ready.clock_epoch_id,
            scenario_instance_id=ready.scenario_instance_id,
            scenario_source_id=ready.scenario_source_id,
            scenario_family_id=ready.scenario_family_id,
            configuration_hash=ready.configuration_hash,
        )

    def publish_started_after_handler(self) -> dict[str, Any]:
        if self._started or self._ended:
            raise RuntimeError("handler recorder bridge episode is already started or closed")
        if getattr(getattr(self._handler, "state", None), "value", None) != "RUNNING":
            raise RuntimeError("handler must be RUNNING before recorder start publication")
        self._started = True
        return self._publisher.publish_start()

    def publish_committed_after_handler(self, committed_row: dict[str, Any]) -> dict[str, Any]:
        if not self._started or self._ended:
            raise RuntimeError("committed publication requires a started recorder bridge")
        if committed_row.get("run_id") != getattr(self._handler, "run_id", None):
            raise ValueError("committed row does not belong to bound handler run")
        return self._publisher.publish_step_result(committed_row)

    def publish_ended_after_handler(self) -> dict[str, Any]:
        if not self._started or self._ended:
            raise RuntimeError("handler recorder bridge end requires one active episode")
        if getattr(getattr(self._handler, "state", None), "value", None) != "CLOSED":
            raise RuntimeError("handler must be CLOSED before recorder end publication")
        self._ended = True
        return self._publisher.publish_end()
