#!/usr/bin/env python3
"""One-command, GUI-visible operator entry point for autonomous collection.

The collection host remains the authority for scene setup, terminal receipts,
and bank admission.  This small operator chooses one as-yet-unattempted v11
scenario and makes the resulting bank status easy to read at the terminal.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from core import project_root
import subprocess
import sys
from typing import Any


ROOT = project_root(__file__)
DEFAULT_ARTIFACT_ROOT = ROOT / "dataset/collection_runs/autonomous_exploration_v1"
DEFAULT_SESSION_ID = "autonomous-v11-remaining98"
DEFAULT_TARGET = 1891
DEFAULT_MANIFEST = (
    ROOT / "dataset/scenario_design/extensions/v11_scrambled_start_goal"
    / "autonomous_remaining_98/scenario_manifest.jsonl"
)
DEFAULT_INDEX = (
    ROOT / "dataset/scenario_design/extensions/v11_scrambled_start_goal"
    / "generated_eligible/materialization_index.json"
)
DEFAULT_SEED = 20261059


def json_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"JSON object required: {path}")
    return value


def json_lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def progress_path(artifact_root: Path, session_id: str) -> Path:
    return artifact_root / session_id / "free_explore_bank_v1" / "progress.json"


def read_progress(artifact_root: Path, session_id: str) -> dict[str, Any]:
    path = progress_path(artifact_root, session_id)
    if not path.is_file():
        return {"accepted_entries": [], "episode_audit": [], "target": DEFAULT_TARGET}
    return json_object(path)


def attempted_ids(progress: dict[str, Any]) -> set[str]:
    result: set[str] = set()
    for audit in progress.get("episode_audit", []):
        if not isinstance(audit, dict):
            continue
        # A scene whose Gazebo session failed before readiness was never
        # attempted in the collection sense.  Keep it eligible for retry.
        if (audit.get("setup_status") == "FAILED_BEFORE_READY"
                and not audit.get("accepted_transition_ids")):
            continue
        scenario_id = audit.get("scenario_instance_id")
        if isinstance(scenario_id, str):
            result.add(scenario_id)
    return result


def next_scenario(manifest: Path, progress: dict[str, Any]) -> dict[str, Any] | None:
    used = attempted_ids(progress)
    for row in json_lines(manifest):
        if row.get("partition") != "TRAIN_POOL":
            continue
        scenario_id = row.get("scenario_instance_id")
        if isinstance(scenario_id, str) and scenario_id not in used:
            return row
    return None


def status(manifest: Path, progress: dict[str, Any], target: int) -> None:
    accepted = len(progress.get("accepted_entries", []))
    next_row = next_scenario(manifest, progress)
    rows = [row for row in json_lines(manifest) if row.get("partition") == "TRAIN_POOL"]
    print("Autonomous collection status")
    print(f"  Accepted in v11 bank: {accepted} / {target}")
    print(f"  Scenarios attempted: {len(attempted_ids(progress))} / {len(rows)}")
    if next_row is None:
        print("  New scenario available: NO")
    else:
        print("  New scenario available: YES")
        print("  Next scenario: "
              f"{next_row.get('source_scenario_id')} / {next_row['scenario_instance_id']}")


def operator_main() -> None:
    parser = argparse.ArgumentParser(description="Run one reviewed autonomous GUI collection episode")
    parser.add_argument("--status", action="store_true", help="Show totals and next scenario without launching")
    parser.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACT_ROOT)
    parser.add_argument("--session-id", default=DEFAULT_SESSION_ID)
    parser.add_argument("--target", type=int, default=DEFAULT_TARGET)
    parser.add_argument("--scenario-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--materialization-index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--shadow-actor-checkpoint", type=Path, default=None,
                        help="optional trained H9 shadow actor; absent proposals are recorded explicitly")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--startup-timeout-s", type=float, default=120.0)
    parser.add_argument("--completion-timeout-s", type=float, default=900.0)
    parser.add_argument("--continuous", action="store_true", help="advance to the next scene after each successful episode")
    args = parser.parse_args()

    artifact_root = args.artifact_root.expanduser().resolve()
    manifest = args.scenario_manifest.expanduser().resolve()
    index = args.materialization_index.expanduser().resolve()
    checkpoint = None if args.shadow_actor_checkpoint is None else args.shadow_actor_checkpoint.expanduser().resolve()
    if not manifest.is_file() or not index.is_file():
        raise SystemExit("The v11 manifest or materialization index is missing.")
    progress = read_progress(artifact_root, args.session_id)
    if args.status:
        status(manifest, progress, args.target)
        return
    if len(progress.get("accepted_entries", [])) >= args.target:
        print("Autonomous v11 target already reached; no episode launched.")
        return
    if checkpoint is not None and not checkpoint.is_file():
        raise SystemExit(f"Native PyTorch checkpoint is missing: {checkpoint}")
    while True:
        row = next_scenario(manifest, progress)
        if row is None:
            print("No unattempted certified TRAIN_POOL scenario remains in this pool.")
            return

        print("Launching GUI-visible autonomous episode", flush=True)
        print(f"  Scenario: {row.get('source_scenario_id')} / {row['scenario_instance_id']}", flush=True)
        command = [
        sys.executable, str(ROOT / "scripts/autonomous_collection.py"), "--host",
        "--artifact-root", str(artifact_root),
        "--session-id", args.session_id,
        "--scenario-manifest", str(manifest),
        "--materialization-index", str(index),
        "--scenario-instance-id", str(row["scenario_instance_id"]),
        "--target", str(args.target),
        "--seed", str(args.seed),
        "--max-episodes", "1",
        "--startup-timeout-s", str(args.startup_timeout_s),
        "--completion-timeout-s", str(args.completion_timeout_s),
        "--gui",
        ]
        if checkpoint is not None:
            command.extend(["--shadow-actor-checkpoint", str(checkpoint)])
        completed = subprocess.run(command, check=False)
        updated = read_progress(artifact_root, args.session_id)
        print(f"Collection host exit code: {completed.returncode}", flush=True)
        status(manifest, updated, args.target)
        if completed.returncode or not args.continuous:
            raise SystemExit(completed.returncode)
        if len(updated.get("accepted_entries", [])) >= args.target:
            return
        if len(updated.get("accepted_entries", [])) <= len(progress.get("accepted_entries", [])):
            raise SystemExit("No transitions were admitted; continuous collection stopped for inspection.")
        progress = updated




DEFAULT_V11_AUTONOMOUS_MANIFEST = (
    ROOT / "dataset/scenario_design/extensions/v11_scrambled_start_goal"
    / "autonomous_remaining_98/scenario_manifest.jsonl")


DEFAULT_V11_INDEX = (
    ROOT / "dataset/scenario_design/extensions/v11_scrambled_start_goal"
    / "generated_eligible/materialization_index.json")


def host_main() -> None:
    from core.episode_manager import CollectionSessionManager, CollectionRuntimeError, CollectionSessionRuntime, EpisodeHandler
    from expert_collection import ExpertCollectionHostError, SubprocessExpertSceneBackend
    from core.scenario_manager import CatalogAdapter, ScenarioHandler, ScenarioHandlerError
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario-manifest", type=Path, default=DEFAULT_V11_AUTONOMOUS_MANIFEST)
    parser.add_argument("--materialization-index", type=Path, default=DEFAULT_V11_INDEX)
    parser.add_argument("--artifact-root", required=True)
    parser.add_argument("--session-id", required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--scenario-instance-id")
    selection.add_argument("--selector-config-id")
    parser.add_argument("--shadow-actor-checkpoint")
    parser.add_argument("--target", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=20261023)
    parser.add_argument("--max-episodes", type=int, default=1)
    parser.add_argument("--startup-timeout-s", type=float, default=90.0)
    parser.add_argument("--completion-timeout-s", type=float, default=900.0)
    parser.add_argument("--cancel-path")
    parser.add_argument("--gui", action="store_true",
                        help="Show Gazebo rendering; controller remains autonomous.")
    args = parser.parse_args()
    if args.target <= 0 or args.max_episodes <= 0:
        raise SystemExit("target and max-episodes must be positive")
    root = Path(args.artifact_root)
    backend = SubprocessExpertSceneBackend(
        manifest_path=Path(args.scenario_manifest),
        materialization_index_path=Path(args.materialization_index),
        artifact_root=root, review_root=root / "reviews",
        startup_timeout_s=args.startup_timeout_s,
        completion_timeout_s=args.completion_timeout_s,
        gui=args.gui,
        cancel_path=None if not args.cancel_path else Path(args.cancel_path),
        purpose="FREE_EXPLORE",
        shadow_actor_checkpoint=Path(args.shadow_actor_checkpoint) if args.shadow_actor_checkpoint else None,
        exploration_seed=args.seed)
    manager = CollectionSessionManager(
        scenario_handler=ScenarioHandler(CatalogAdapter(Path(args.scenario_manifest)), backend),
        episode_handler_factory=lambda: EpisodeHandler(root / "handler_artifacts"),
        purpose="FREE_EXPLORE", session_id=args.session_id,
        target=args.target, artifact_root=root)
    runtime = CollectionSessionRuntime(
        manager=manager, launch=lambda active: None,
        wait_terminal_receipt=backend.wait_terminal_receipt,
        read_review=backend.read_review,
        read_level_b_candidates=backend.read_level_b_candidates,
        teardown=backend.teardown)
    for _ in range(args.max_episodes):
        try:
            result = runtime.run_one(
                scenario_instance_id=args.scenario_instance_id,
                selector_config_id=args.selector_config_id,
                reset_seed=(args.seed + manager.next_episode_ordinal - 1)
                if args.selector_config_id else None)
        except ScenarioHandlerError as exc:
            print(json.dumps({"status": manager.status(), "setup_failure": str(exc)},
                             sort_keys=True), flush=True)
            continue
        except (ExpertCollectionHostError, CollectionRuntimeError) as exc:
            audit = manager.abandon_active_episode(
                reason=str(exc), failure_type=type(exc).__name__)
            print(json.dumps({"status": manager.status(), "runtime_failure": audit},
                             sort_keys=True), flush=True)
            continue
        print(json.dumps({"status": manager.status(), "audit": result.audit}, sort_keys=True))
        if manager.accepted_count >= manager.target:
            break
    if manager.accepted_count == manager.target:
        print(json.dumps({"frozen": manager.freeze()}, sort_keys=True))




# The optional controller retains a separate ROS process.
import time
try:
    import rclpy
    from geometry_msgs.msg import Twist
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import String
    from core.autonomous_collection import AUTONOMOUS_ACTION_TOPIC, AUTONOMOUS_REQUEST_TOPIC, encode_action, parse_request, HeldRandomExplorationPolicy
    from core.expert_collection import EXPERT_CLOSED_TICK_TOPIC, parse_closed_tick
except ModuleNotFoundError:
    rclpy = None
    Node = object


class AutonomousExplorationController(Node):
    def __init__(self) -> None:
        super().__init__("qbot2e_autonomous_exploration_controller")
        for name, default in (
            ("enabled", False), ("seed", 20261023),
            ("minimum_linear_speed_mps", 0.08), ("maximum_linear_speed_mps", 0.50),
            ("maximum_angular_speed_radps", 1.57),
            # Re-sample each closed transition.  Holding the same random
            # turn across several 15 Hz steps creates long circular arcs in
            # compact certified scenes and can strand the robot against an
            # obstacle.  This changes only collection exploration cadence;
            # Sim09's forward-only action range is unchanged.
            ("action_hold_steps", 1),
            # A GUI session needs a short stationary interval after the scene
            # is armed so its robot, obstacles, and goal can be inspected.
            # Keep the controller subscribed during that interval: delaying
            # process creation loses a live lifecycle event on some DDS
            # startup orderings.
            ("start_delay_s", 0.0),
            ("episode_event_topic", "/qbot2e/expert_episode_events"),
            ("safety_event_topic", "/qbot2e/expert_safety_events"),
            ("action_topic", AUTONOMOUS_ACTION_TOPIC),
            ("request_topic", AUTONOMOUS_REQUEST_TOPIC),
            ("closed_tick_topic", EXPERT_CLOSED_TICK_TOPIC),
        ):
            self.declare_parameter(name, default)
        if not bool(self.get_parameter("enabled").value):
            raise RuntimeError("autonomous exploration controller requires enabled=true")
        self._seed = int(self.get_parameter("seed").value)
        self._v_min = float(self.get_parameter("minimum_linear_speed_mps").value)
        self._v_max = float(self.get_parameter("maximum_linear_speed_mps").value)
        self._w_max = float(self.get_parameter("maximum_angular_speed_radps").value)
        if not 0.0 <= self._v_min <= self._v_max or self._w_max <= 0.0:
            raise ValueError("invalid Sim09 action range")
        self._policy = HeldRandomExplorationPolicy(
            seed=self._seed, minimum_linear_normalized=self._v_min / self._v_max,
            action_hold_steps=int(self.get_parameter("action_hold_steps").value))
        self._active = False
        self._waiting = False
        self._terminal = False
        self._last_request_sequence = 0
        self._pending_request: dict | None = None
        self._start_delay_ns = int(max(0.0, float(
            self.get_parameter("start_delay_s").value)) * 1_000_000_000)
        self._armed_at_monotonic_ns: int | None = None
        self._sequence = 0
        self._run_id: str | None = None
        self._episode_id: int | None = None
        self._cmd = self.create_publisher(Twist, "/cmd_vel", 10)
        self._actions = self.create_publisher(
            String, str(self.get_parameter("action_topic").value), 50)
        episode_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(
            String, str(self.get_parameter("episode_event_topic").value),
            self._on_episode, episode_qos)
        self.create_subscription(
            String, str(self.get_parameter("request_topic").value),
            self._on_request, episode_qos)
        self.create_subscription(
            String, str(self.get_parameter("closed_tick_topic").value),
            self._on_closed, 50)
        self.create_subscription(
            String, str(self.get_parameter("safety_event_topic").value),
            self._on_safety_event, episode_qos)
        # Release an already received request when an optional visual hold
        # expires.  This is deliberately independent of observation traffic.
        self.create_timer(0.05, self._try_publish_pending)
    def _on_episode(self, message: String) -> None:
        try:
            event = json.loads(message.data)
            if event.get("event") == "EPISODE_START":
                if not str(event.get("run_id", "")).startswith("FREE_EXPLORE:"):
                    raise ValueError("autonomous controller received non-FREE_EXPLORE episode")
                self._active, self._terminal, self._waiting = True, False, False
                self._armed_at_monotonic_ns = time.monotonic_ns()
                self._run_id = str(event["run_id"])
                self._episode_id = int(event["episode_id"])
                self._policy.reset_hold()
                self._last_request_sequence = 0
                self._try_publish_pending()
            elif event.get("event") == "EPISODE_END":
                self._active, self._terminal, self._waiting = False, True, False
                self._pending_request = None
                self._publish_stop()
        except Exception as exc:
            self.get_logger().error(f"rejected autonomous lifecycle: {type(exc).__name__}:{exc}")
            self._publish_stop()

    def _on_safety_event(self, message: String) -> None:
        """Stop immediately on authority-confirmed physical base contact.

        The lifecycle remains the sole owner of episode completion.  It closes
        the already-open action after the next source-stamped observation,
        while this controller removes motion without waiting for that frame.
        """
        try:
            event = json.loads(message.data)
            if event.get("event") not in (
                    "BASE_CONTACT_COLLISION", "BOUNDARY_COLLISION", "GEOMETRY_COLLISION", "SENSOR_SYNC_FAILURE"):
                return
            if not self._active or self._terminal:
                return
            if (event.get("run_id"), event.get("episode_id")) != (
                    self._run_id, self._episode_id):
                return
            self._terminal = True
            self._waiting = False
            self._pending_request = None
            self._publish_stop()
            self.get_logger().warning(
                "stopped immediately for %s" % event.get("collision_reason", "collision"))
        except Exception as exc:
            self.get_logger().error(f"rejected safety event: {type(exc).__name__}:{exc}")
            self._publish_stop()

    def _on_request(self, message: String) -> None:
        try:
            request = parse_request(message.data)
            sequence = int(request["sequence"])
            pending_sequence = (0 if self._pending_request is None
                                else int(self._pending_request["sequence"]))
            if sequence <= max(self._last_request_sequence, pending_sequence):
                return
            self._pending_request = request
            self._try_publish_pending()
        except Exception as exc:
            self.get_logger().error(f"rejected autonomous request: {type(exc).__name__}:{exc}")
            self._publish_stop()

    def _on_closed(self, message: String) -> None:
        try:
            closed = parse_closed_tick(message.data)
            if not self._active:
                return
            if closed["terminated"] or closed["truncated"]:
                self._terminal = True
                self._publish_stop()
                return
            self._waiting = False
            self._try_publish_pending()
        except Exception as exc:
            self.get_logger().error(f"rejected closed autonomous tick: {type(exc).__name__}:{exc}")
            self._publish_stop()

    def _try_publish_pending(self) -> None:
        if (not self._active or self._terminal or self._waiting
                or self._pending_request is None):
            return
        if (self._armed_at_monotonic_ns is not None
                and time.monotonic_ns() - self._armed_at_monotonic_ns < self._start_delay_ns):
            return
        request = self._pending_request
        self._pending_request = None
        self._last_request_sequence = int(request["sequence"])
        self._publish_action(request)

    def _publish_action(self, request: dict) -> None:
        if self._waiting:
            return
        # Forward-only Sim09 action space. Randomness is isolated in this
        # controller and identified by seed + draw index in every action.
        sampled = self._policy.choose(float(request["goal_angle_normalized"]))
        v_norm, w_norm = sampled.normalized
        v, w = v_norm * self._v_max, w_norm * self._w_max
        tick_start = time.monotonic_ns()
        self._sequence += 1
        output = String()
        output.data = encode_action(
            sequence=self._sequence, tick_start_ns=tick_start,
            request_sequence=int(request["sequence"]),
            observation_source_stamp_ns=int(request["observation_source_stamp_ns"]),
            normalized_action=[v_norm, w_norm], command_v_mps=v,
            command_omega_radps=w, seed=self._seed, draw_index=sampled.draw_index)
        command = Twist()
        command.linear.x, command.angular.z = v, w
        self._actions.publish(output)
        self._cmd.publish(command)
        self._waiting = True

    def _publish_stop(self) -> None:
        self._cmd.publish(Twist())


def controller_main() -> None:
    rclpy.init()
    node = AutonomousExplorationController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node._publish_stop()
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    command = Path(sys.argv[0]).name
    if command == "autonomous_exploration_controller.py":
        controller_main()
    elif command == "autonomous_collection_host.py":
        host_main()
    elif sys.argv[1:2] == ["--host"]:
        del sys.argv[1]
        host_main()
    elif sys.argv[1:2] == ["--controller"]:
        del sys.argv[1]
        controller_main()
    else:
        operator_main()
elif __name__ == "autonomous_exploration_controller":
    from autonomous_collection import AutonomousExplorationController, controller_main
elif __name__ == "autonomous_collection_host":
    from autonomous_collection import host_main
