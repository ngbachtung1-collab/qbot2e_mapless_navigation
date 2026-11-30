#!/usr/bin/env python3
"""Run bounded, collection-only FREE_EXPLORE sessions on certified worlds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from collection_session_manager import CollectionSessionManager
from collection_session_runtime import CollectionRuntimeError, CollectionSessionRuntime
from episode_handler_runtime import EpisodeHandler
from expert_collection_host import ExpertCollectionHostError, SubprocessExpertSceneBackend
from scenario_handler_runtime import CatalogAdapter, ScenarioHandler, ScenarioHandlerError


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_V11_AUTONOMOUS_MANIFEST = (
    ROOT / "dataset/scenario_design/extensions/v11_scrambled_start_goal"
    / "autonomous_remaining_98/scenario_manifest.jsonl")
DEFAULT_V11_INDEX = (
    ROOT / "dataset/scenario_design/extensions/v11_scrambled_start_goal"
    / "generated_eligible/materialization_index.json")


def main() -> None:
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


if __name__ == "__main__":
    main()
