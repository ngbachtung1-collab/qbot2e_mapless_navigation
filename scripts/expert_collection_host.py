#!/usr/bin/env python3
"""Opt-in host for serial, reviewed expert collection sessions.

This is deliberately a process/session adapter around the existing Scenario
Handler, passive expert launch, lifecycle receipt, recorder ledger and
CollectionSessionRuntime.  It owns no robot command, reward, action, or
transition serialization.  Each child Gazebo/ROS process receives exactly one
materialized certified world and is torn down before another may start.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from typing import Any

from collection_session_manager import (
    ActiveCollectionEpisode, CollectionSessionManager, EpisodeReview,
)
from collection_session_runtime import CollectionSessionRuntime
from episode_handler_runtime import EpisodeHandler
from scenario_handler_runtime import CatalogAdapter, ScenarioHandler, ScenarioHandlerError


class ExpertCollectionHostError(RuntimeError):
    pass


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, sort_keys=True, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExpertCollectionHostError(f"INVALID_JSON:{path}") from exc
    if not isinstance(value, dict):
        raise ExpertCollectionHostError(f"JSON_OBJECT_REQUIRED:{path}")
    return value


class SubprocessExpertSceneBackend:
    """ScenarioHandler backend that starts and verifies one child session."""

    def __init__(
        self, *, manifest_path: Path, materialization_index_path: Path,
        artifact_root: Path, review_root: Path, startup_timeout_s: float,
        completion_timeout_s: float, gui: bool, cancel_path: Path | None = None,
        purpose: str = "EXPERT", shadow_actor_checkpoint: Path | None = None,
        exploration_seed: int = 20261023,
    ) -> None:
        self.manifest_path = manifest_path.expanduser().resolve()
        self.index_path = materialization_index_path.expanduser().resolve()
        self.artifact_root = artifact_root.expanduser().resolve()
        self.review_root = review_root.expanduser().resolve()
        self.startup_timeout_s = startup_timeout_s
        self.completion_timeout_s = completion_timeout_s
        self.gui = gui
        self.cancel_path = None if cancel_path is None else cancel_path.expanduser().resolve()
        if purpose not in {"EXPERT", "FREE_EXPLORE"}:
            raise ValueError("purpose must be EXPERT or FREE_EXPLORE")
        self.purpose = purpose
        self.shadow_actor_checkpoint = (None if shadow_actor_checkpoint is None else
                                        shadow_actor_checkpoint.expanduser().resolve())
        self.exploration_seed = int(exploration_seed)
        index = _read_json(self.index_path)
        self._index = {str(row["scenario_instance_id"]): row for row in index.get("entries", [])}
        self._process: subprocess.Popen[str] | None = None
        self._log_handle: Any | None = None
        self._paths: dict[str, Path] = {}

    def _paths_for(self, request_id: str) -> dict[str, Path]:
        folder = "expert_sessions" if self.purpose == "EXPERT" else "autonomous_sessions"
        root = self.artifact_root / folder / request_id
        return {
            "root": root,
            "readiness": root / "readiness.json",
            "completion": root / "completion.json",
            "review_request": self.review_root / f"{request_id}.review-request.json",
            "review": self.review_root / f"{request_id}.review.json",
            "ledger": root / "collection" / "level_b.jsonl",
            "log": root / "session.log",
        }

    def _world_path(self, record: dict[str, Any]) -> Path:
        entry = self._index.get(str(record.get("scenario_instance_id", "")))
        if entry is None:
            raise ScenarioHandlerError("MATERIALIZATION_INDEX_ENTRY_MISSING")
        if entry.get("status") != "GAZEBO_CERTIFIED":
            raise ScenarioHandlerError("MATERIALIZATION_NOT_GAZEBO_CERTIFIED")
        if entry.get("configuration_hash") != record.get("configuration_hash"):
            raise ScenarioHandlerError("MATERIALIZATION_CONFIGURATION_HASH_MISMATCH")
        manifest_text = entry.get("manifest_path")
        if not isinstance(manifest_text, str) or not manifest_text:
            raise ScenarioHandlerError("MATERIALIZATION_MANIFEST_PATH_MISSING")
        world = Path(manifest_text).expanduser().resolve().parent / "world.sdf"
        if not world.is_file():
            raise ScenarioHandlerError("MATERIALIZED_WORLD_MISSING")
        if "gz::sim::systems::Contact" not in world.read_text(encoding="utf-8"):
            raise ScenarioHandlerError("CONTACT_SYSTEM_MISSING")
        return world

    def prepare(self, record: dict[str, Any], reset_generation: int,
                clock_epoch_id: str, request: Any) -> dict[str, Any]:
        if self._process is not None:
            raise ScenarioHandlerError("PREVIOUS_EXPERT_SESSION_NOT_TORN_DOWN")
        paths = self._paths_for(str(request.request_id))
        for path in (paths["readiness"], paths["completion"], paths["review_request"]):
            if path.exists():
                raise ScenarioHandlerError(f"SESSION_ARTIFACT_ALREADY_EXISTS:{path}")
        world = self._world_path(record)
        try:
            request_ordinal = int(str(request.request_id).rsplit(":", 1)[1])
        except (IndexError, ValueError) as exc:
            raise ScenarioHandlerError("REQUEST_ORDINAL_INVALID") from exc
        if request_ordinal < 1:
            raise ScenarioHandlerError("REQUEST_ORDINAL_INVALID")
        durable_run_id = f"{self.purpose}:{request.request_id}:{request_ordinal}"
        launch_file = ("lab_qbot2e_expert_session.launch.py" if self.purpose == "EXPERT"
                       else "lab_qbot2e_autonomous_session.launch.py")
        enable_arg = ("expert_session_enabled:=true" if self.purpose == "EXPERT"
                      else "autonomous_session_enabled:=true")
        command = [
            "ros2", "launch", "qbot2e_sim", launch_file,
            enable_arg, f"world:={world}",
            f"scenario_manifest:={self.manifest_path}", f"materialization_index:={self.index_path}",
            f"scenario_instance_id:={record['scenario_instance_id']}",
            f"request_id:={request.request_id}", f"output_path:={paths['readiness']}",
            f"run_id:={durable_run_id}",
            f"artifact_root:={paths['root']}", f"completion_receipt_path:={paths['completion']}",
            f"reset_generation:={reset_generation}", f"clock_epoch_id:={clock_epoch_id}",
            f"setup_timeout_s:={self.startup_timeout_s}",
            f"gui:={'true' if self.gui else 'false'}",
        ]
        if record.get("dynamic_motion") is not None:
            if self.purpose != "EXPERT" or not isinstance(record["dynamic_motion"], dict):
                raise ScenarioHandlerError("DYNAMIC_SCENE_REQUIRES_EXPERT_MOTION_CONTRACT")
            command.append("dynamic_scene_enabled:=true")
        if self.purpose == "FREE_EXPLORE" and self.gui:
            # Make a GUI scene observable before autonomous motion begins.
            # This changes launch timing only; readiness and admission remain
            # owned by the existing Scenario/Episode/recorder chain.
            command.append("controller_start_delay_s:=15.0")
        if self.purpose == "FREE_EXPLORE":
            if self.shadow_actor_checkpoint is not None:
                if not self.shadow_actor_checkpoint.is_file():
                    raise ScenarioHandlerError("AUTONOMOUS_SHADOW_ACTOR_CHECKPOINT_NOT_FOUND")
                command.append(f"shadow_actor_checkpoint:={self.shadow_actor_checkpoint}")
            command.extend([
                # Reset generation is process-local and returns to one after
                # host resume.  The durable request ordinal never repeats.
                f"exploration_seed:={self.exploration_seed + request_ordinal - 1}",
            ])
        paths["root"].mkdir(parents=True, exist_ok=False)
        self._log_handle = paths["log"].open("w", encoding="utf-8")
        self._process = subprocess.Popen(
            command, text=True, start_new_session=True,
            stdout=self._log_handle, stderr=subprocess.STDOUT)
        self._paths = paths
        try:
            deadline = time.monotonic() + self.startup_timeout_s
            while time.monotonic() < deadline:
                self._raise_if_cancelled()
                if self._process.poll() is not None:
                    raise ScenarioHandlerError(
                        f"EXPERT_SESSION_EXITED_BEFORE_READY:{self._process.returncode}")
                if paths["readiness"].is_file():
                    value = _read_json(paths["readiness"])
                    expected_status = ("READY_FOR_COMMAND_PASSIVE_EXPERT_SESSION"
                        if self.purpose == "EXPERT" else
                        "READY_FOR_COMMAND_PASSIVE_FREE_EXPLORE_SESSION")
                    if value.get("status") != expected_status:
                        raise ScenarioHandlerError(f"EXPERT_SESSION_NOT_READY:{value.get('status')}")
                    ready = value.get("scenario_ready_evidence")
                    if not isinstance(ready, dict):
                        raise ScenarioHandlerError("READY_EVIDENCE_MISSING")
                    if (ready.get("scenario_instance_id") != record["scenario_instance_id"]
                            or ready.get("configuration_hash") != record["configuration_hash"]
                            or ready.get("request_id") != request.request_id):
                        raise ScenarioHandlerError("READY_EVIDENCE_IDENTITY_MISMATCH")
                    # ScenarioHandler owns the final token construction and fills
                    # this reset generation/epoch; measured fields come only from
                    # the child readiness proof.
                    return dict(ready)
                time.sleep(0.1)
            raise ScenarioHandlerError("EXPERT_SESSION_READINESS_TIMEOUT")
        except BaseException:
            # Preparation occurs before CollectionSessionRuntime receives an
            # ActiveCollectionEpisode, so its normal finally block cannot own
            # this child yet. Never leave a partial ROS/Gazebo group behind.
            self._terminate_process_group()
            raise

    def wait_terminal_receipt(self, active: ActiveCollectionEpisode) -> dict[str, Any]:
        self._require_active(active)
        path = self._paths["completion"]
        deadline = time.monotonic() + self.completion_timeout_s
        while time.monotonic() < deadline:
            self._raise_if_cancelled()
            if path.is_file():
                receipt = _read_json(path)
                if receipt.get("terminal_evidence") == "DATA_INTEGRITY_FAILURE":
                    raise ExpertCollectionHostError("EPISODE_DATA_INTEGRITY_FAILURE:" + str(receipt.get("failure_reason", "UNKNOWN")))
                return receipt
            if self._process is None or self._process.poll() is not None:
                raise ExpertCollectionHostError("EXPERT_SESSION_EXITED_BEFORE_TERMINAL_RECEIPT")
            time.sleep(0.2)
        raise ExpertCollectionHostError("EXPERT_SESSION_TERMINAL_RECEIPT_TIMEOUT")

    def read_review(self, active: ActiveCollectionEpisode) -> EpisodeReview:
        self._require_active(active)
        ready = active.coordinator.episode_handler.ready
        assert ready is not None
        receipt = _read_json(self._paths["completion"])
        if self.purpose == "FREE_EXPLORE":
            outcome = str(receipt.get("terminal_reason", ""))
            if outcome not in {"GOAL", "COLLISION", "TIMEOUT", "OTHER"}:
                raise ExpertCollectionHostError("AUTONOMOUS_TERMINAL_OUTCOME_REQUIRED")
            return EpisodeReview(
                review_id=f"AUTOMATED_SOURCE_VALIDATION:{active.request.request_id}",
                reviewer_id="AUTONOMOUS_COLLECTION_HOST",
                outcome=outcome,
                expert_quality_approved=False,
                note="Autonomous episodes require source integrity, not expert quality approval.")
        _atomic_json(self._paths["review_request"], {
            "schema_version": "expert-episode-review-request-1.0",
            "request_id": active.request.request_id, "run_id": active.run_id,
            "episode_id": ready.reset_generation,
            "scenario_instance_id": ready.scenario_instance_id,
            "terminal_receipt": receipt,
            "required_review_path": str(self._paths["review"]),
        })
        deadline = time.monotonic() + self.completion_timeout_s
        while time.monotonic() < deadline:
            self._raise_if_cancelled()
            if self._paths["review"].is_file():
                value = _read_json(self._paths["review"])
                identity = (value.get("request_id"), value.get("run_id"), value.get("episode_id"),
                            value.get("scenario_instance_id"))
                expected = (active.request.request_id, active.run_id, ready.reset_generation,
                            ready.scenario_instance_id)
                if identity != expected:
                    raise ExpertCollectionHostError("REVIEW_IDENTITY_MISMATCH")
                return EpisodeReview(
                    review_id=str(value.get("review_id", "")),
                    reviewer_id=str(value.get("reviewer_id", "")),
                    outcome=str(value.get("outcome", "")),
                    expert_quality_approved=value.get("expert_quality_approved") is True,
                    note=str(value.get("note", "")),
                )
            time.sleep(0.2)
        raise ExpertCollectionHostError("EPISODE_REVIEW_TIMEOUT")

    def read_level_b_candidates(self, active: ActiveCollectionEpisode) -> list[dict[str, Any]]:
        self._require_active(active)
        path = self._paths["ledger"]
        if not path.is_file():
            return []
        ready = active.coordinator.episode_handler.ready
        assert ready is not None
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        return [row for row in rows if row.get("run_id") == active.run_id
                and row.get("episode_id") == ready.reset_generation
                and row.get("scenario_instance_id") == ready.scenario_instance_id]

    def teardown(self, active: ActiveCollectionEpisode) -> None:
        self._require_active(active)
        self._terminate_process_group()

    def _terminate_process_group(self) -> None:
        process, self._process = self._process, None
        log_handle, self._log_handle = self._log_handle, None
        self._paths = {}
        if process is None:
            if log_handle is not None:
                log_handle.close()
            return
        # A failed ``ros2 launch`` parent can exit while Gazebo and its ROS
        # children in the dedicated process group continue to run.  The
        # group, rather than the direct parent, defines the collection
        # session's ownership boundary, so it must be signalled even when the
        # parent has already exited.
        try:
            os.killpg(process.pid, signal.SIGINT)
        except ProcessLookupError:
            if log_handle is not None:
                log_handle.close()
            return
        try:
            process.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            # `ros2 launch` may have exited while descendant Gazebo/ROS
            # processes are still alive.  Killing only the direct launcher
            # leaves them publishing retained lifecycle data into the next
            # collection attempt.  The child was deliberately started in a
            # new process group, so escalate the whole group.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                if log_handle is not None:
                    log_handle.close()
                return
            process.wait(timeout=5.0)
        finally:
            if log_handle is not None:
                log_handle.close()

    def _require_active(self, active: ActiveCollectionEpisode) -> None:
        if not self._paths or self._paths.get("root") is None:
            raise ExpertCollectionHostError("NO_ACTIVE_CHILD_SESSION")
        if active.request.request_id != self._paths["root"].name:
            raise ExpertCollectionHostError("ACTIVE_CHILD_REQUEST_MISMATCH")

    def _raise_if_cancelled(self) -> None:
        if self.cancel_path is not None and self.cancel_path.is_file():
            raise ExpertCollectionHostError("OPERATOR_SKIP_REQUESTED")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a bounded serial expert collection host.")
    parser.add_argument("--scenario-manifest", required=True)
    parser.add_argument("--materialization-index", required=True)
    parser.add_argument("--artifact-root", required=True)
    parser.add_argument("--review-root", required=True)
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--target", type=int, default=5000)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--selector-config-id")
    selection.add_argument("--scenario-instance-id",
                           help="Explicit certified TRAIN_POOL scene for a bounded operator session.")
    parser.add_argument("--seed", type=int, default=0,
                        help="Used only by seeded selection; recorded for a bounded exact-ID session.")
    parser.add_argument("--max-episodes", type=int, default=1,
                        help="Bounded by default; never starts quota-scale collection implicitly.")
    parser.add_argument("--startup-timeout-s", type=float, default=60.0)
    parser.add_argument("--review-timeout-s", type=float, default=3600.0)
    parser.add_argument("--cancel-path",
                        help="Optional operator-owned file whose presence aborts and tears down this session.")
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    if args.target <= 0 or args.max_episodes <= 0 or args.startup_timeout_s <= 0 or args.review_timeout_s <= 0:
        raise SystemExit("target, max-episodes, and timeouts must be positive")
    backend = SubprocessExpertSceneBackend(
        manifest_path=Path(args.scenario_manifest), materialization_index_path=Path(args.materialization_index),
        artifact_root=Path(args.artifact_root), review_root=Path(args.review_root),
        startup_timeout_s=args.startup_timeout_s, completion_timeout_s=args.review_timeout_s,
        gui=not args.headless,
        cancel_path=None if not args.cancel_path else Path(args.cancel_path),
    )
    catalog = CatalogAdapter(Path(args.scenario_manifest))
    manager = CollectionSessionManager(
        scenario_handler=ScenarioHandler(catalog, backend),
        episode_handler_factory=lambda: EpisodeHandler(Path(args.artifact_root) / "handler_artifacts"),
        purpose="EXPERT", session_id=args.session_id, target=args.target,
        artifact_root=Path(args.artifact_root),
    )
    runtime = CollectionSessionRuntime(
        manager=manager, launch=lambda active: None,
        wait_terminal_receipt=backend.wait_terminal_receipt, read_review=backend.read_review,
        read_level_b_candidates=backend.read_level_b_candidates, teardown=backend.teardown,
    )
    for _ in range(args.max_episodes):
        if manager.frozen or manager.accepted_count >= manager.target:
            break
        try:
            result = runtime.run_one(
                selector_config_id=args.selector_config_id,
                reset_seed=(args.seed + manager.next_episode_ordinal - 1)
                if args.selector_config_id else None,
                scenario_instance_id=args.scenario_instance_id,
            )
        except ScenarioHandlerError as exc:
            print(json.dumps({"status": manager.status(), "setup_failure": str(exc)},
                             sort_keys=True), flush=True)
            continue
        print(json.dumps({"status": manager.status(), "audit": result.audit}, sort_keys=True))
    if manager.accepted_count == manager.target and not manager.frozen:
        print(json.dumps({"frozen": manager.freeze()}, sort_keys=True))


if __name__ == "__main__":
    main()
