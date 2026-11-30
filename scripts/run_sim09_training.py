#!/usr/bin/env python3
"""Prepare and launch a GUI Sim09 training continuation in a new run folder."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile

import numpy as np
import torch
import yaml


ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "training_runs"
LEGACY_RUN = RUNS / "sim09_pool_training_resume_20261027"
ACTIVE_MANIFEST = ROOT / "dataset/scenario_design/results/handoff_approved/scenario_manifest.jsonl"
ACTIVE_MATERIALIZATIONS = ROOT / "dataset/scenario_design/generated_contact_v2/materialization_index.json"
GBL_MANIFEST = ROOT / "dataset/scenario_design/goal_behind_obstacle_v1/handoff_ready_v1_20261029/scenario_manifest.jsonl"
GBL_MATERIALIZATIONS = ROOT / "dataset/scenario_design/goal_behind_obstacle_v1/handoff_ready_v1_20261029/materialization_index.json"
REVIEWED_MANIFEST = ROOT / "dataset/scenario_design/reviewed_mixed_training_pool_staged/scenario_manifest.jsonl"
REVIEWED_MATERIALIZATIONS = ROOT / "dataset/scenario_design/reviewed_mixed_training_pool_staged/materialization_index.json"
THRESHOLD_LASER_HANDOFF = ROOT / "dataset/collection_handoff/threshold_laser_v11_20261118"
FROZEN = ROOT / "dataset/collection_handoff/unified_frozen_bank_8966/exact_inclusion.jsonl"
REWARDS = ROOT / "dataset/reward_relabeling/c6_simple_static_v1/reward_relabel.jsonl"


NEW_BANK = ROOT / "dataset/collection_handoff/gbl_expert_887_20261029"


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def pool_bootstrap_world(manifest: Path, materializations: Path, seed: int, *,
                         obstacle_counts: set[int] | None = None) -> tuple[str, Path]:
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = sorted(row["scenario_instance_id"] for row in rows if row.get("partition") == "TRAIN_POOL"
                 and (obstacle_counts is None or len(row.get("obstacles", [])) in obstacle_counts))
    if not ids:
        raise ValueError("approved scenario catalog has no TRAIN_POOL rows")
    selected_id = random.Random(seed).choice(ids)
    index = json.loads(materializations.read_text(encoding="utf-8"))
    matches = [entry for entry in index.get("entries", [])
               if entry.get("scenario_instance_id") == selected_id]
    if len(matches) != 1:
        raise ValueError(f"seed-selected bootstrap scene is not uniquely materialized: {selected_id}")
    entry = matches[0]
    world = Path(entry["manifest_path"]).resolve().parent / "world.sdf"
    if not world.is_file() or digest(world) != entry.get("generated_world_sha256"):
        raise ValueError(f"seed-selected bootstrap world hash is invalid: {selected_id}")
    return selected_id, world


def prepare(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the PyTorch environment; training was not started")
    # Exercise an actual CUDA allocation and operation, not just device enumeration.
    if float((torch.ones(1, device="cuda") + 1).item()) != 2.0:
        raise RuntimeError("CUDA computation check failed")

    config = yaml.safe_load((ROOT / "params/qbot2e_sim09_training.yaml").read_text())
    if config["qbot_tld3_trainer"]["ros__parameters"]["reward_mode"] in {"sim09_threshold_laser_v2", "sim09_threshold_laser_v3", "sim09_threshold_laser_v4", "sim09_threshold_laser_v5", "sim09_threshold_laser_v6", "sim09_threshold_laser_v7", "sim09_threshold_laser_v8", "sim09_threshold_laser_v9", "sim09_threshold_laser_v10", "sim09_threshold_laser_v11"}:
        prepare_threshold_laser(args, config)
        return

    transfer_pool = bool(args.gbl_pool_transfer)
    bank_transfer = bool(args.gbl_bank_transfer)
    if bank_transfer and args.resume:
        raise ValueError("bank transfer requires fresh online replay; do not combine with --resume")
    frozen_target = NEW_BANK / "exact_inclusion.jsonl" if bank_transfer else FROZEN
    rewards_target = NEW_BANK / "reward_relabel.jsonl" if bank_transfer else REWARDS
    if transfer_pool and args.resume:
        raise ValueError("--gbl-pool-transfer starts from the baseline checkpoint; do not combine it with --resume")
    manifest_path_target = GBL_MANIFEST if transfer_pool else ACTIVE_MANIFEST
    materializations_target = GBL_MATERIALIZATIONS if transfer_pool else ACTIVE_MATERIALIZATIONS
    training_parameters = yaml.safe_load((ROOT / "params/qbot2e_sim09_training.yaml").read_text())
    scenario_seed = int(training_parameters["qbot_tld3_trainer"]["ros__parameters"]["scenario_seed"])
    bootstrap_id, world = pool_bootstrap_world(manifest_path_target, materializations_target, scenario_seed)

    source = args.resume.expanduser().resolve() if args.resume else LEGACY_RUN
    checkpoint = source / ("checkpoint.pt" if args.resume else "simulation_09_latest.pt")
    replay = source / "replay.npz" if args.resume else None
    old_metrics = source / "metrics"
    manifest_path = old_metrics / "run_manifest.json"
    selections_path = old_metrics / "scenario_selections.jsonl"
    for path in (checkpoint, manifest_path, selections_path, world, manifest_path_target,
                 materializations_target, FROZEN, REWARDS, frozen_target, rewards_target):
        if not path.is_file():
            raise FileNotFoundError(f"required training input is missing: {path}")
    if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        raise RuntimeError("No desktop display was found; the approved session requires the Gazebo GUI")

    unverified = list((old_metrics / "unverified_episodes").glob("unverified-*/inspection.json"))
    if args.resume and unverified and not args.acknowledge_unverified:
        raise RuntimeError(
            f"The source run has unverified episodes; inspect them before resuming: {unverified[0]}. "
            "After inspection, pass --acknowledge-unverified to resume from the saved checkpoint."
        )
    if args.acknowledge_unverified and not args.resume:
        raise ValueError("--acknowledge-unverified requires --resume")
    if args.resume and unverified:
        for path in unverified:
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("status") != "UNVERIFIED_NOT_ADMITTED":
                raise ValueError(f"unexpected unverified episode status in {path}")
            print(f"Inspected unverified episode {record.get('episode_id')}: "
                  f"{record.get('reason', 'reason unavailable')} ({path})", flush=True)

    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != "qbot2e_tld3_checkpoint_v1":
        raise ValueError("unsupported training checkpoint")
    extra = payload.get("extra", {})
    if not isinstance(extra, dict):
        raise ValueError("checkpoint metadata is invalid")
    source_online_fraction = extra.get("online_replay_fraction")
    if (extra.get("replay_mix_contract") != "FIXED_ONLINE_FRACTION_V1"
            or not isinstance(source_online_fraction, (int, float))):
        raise ValueError("checkpoint has no fixed online replay mix contract")
    if not transfer_pool and source_online_fraction != 0.6:
        raise ValueError("checkpoint does not use 60% online replay; use an explicit fresh catalog-transfer stage")
    if transfer_pool and source_online_fraction not in {0.3, 0.5, 0.6}:
        raise ValueError(f"unsupported source replay fraction for transfer: {source_online_fraction}")
    episode = int(payload["episode_id"])
    steps = int(payload["environment_steps"])
    if episode < 0 or steps < 0:
        raise ValueError("checkpoint counters are invalid")

    if args.resume:
        if extra.get("observation_pose_source") != "GAZEBO_WORLD" or not replay or not replay.is_file():
            raise ValueError("resume requires a Gazebo-world checkpoint and its replay.npz")
        with np.load(replay, allow_pickle=False) as data:
            size = len(data["state"])
            episode_ids = data["episode_id"]
            if size != int(extra.get("replay_size", -1)) or len(episode_ids) != size:
                raise ValueError("checkpoint and replay transition counts differ")
            if size and int(np.max(episode_ids)) > episode:
                raise ValueError("replay contains episodes newer than the checkpoint")
        replay_mode, allow_transfer = "restore", "false"
    else:
        replay_mode, allow_transfer = "fresh", "true"

    contract = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_manifest_for_contract = ACTIVE_MANIFEST if transfer_pool else manifest_path_target
    source_index_for_contract = ACTIVE_MATERIALIZATIONS if transfer_pool else materializations_target
    for key, path in (("scenario_manifest_sha256", source_manifest_for_contract),
                      ("scenario_materialization_index_sha256", source_index_for_contract),
                      ("frozen_inclusion_sha256", FROZEN),
                      ("derived_reward_sha256", REWARDS)):
        if contract.get(key) != digest(path):
            raise ValueError(f"saved training contract does not match {path} ({key})")
    if contract.get("online_replay_fraction") != source_online_fraction:
        raise ValueError("checkpoint replay mix and its saved run manifest disagree")
    if not transfer_pool and contract.get("online_replay_fraction") != 0.6:
        raise ValueError("saved training manifest does not use the requested 60% online replay mix")

    retained = []
    all_selections = []
    for line in selections_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            selection = json.loads(line)
            all_selections.append(selection)
            if int(selection["episode"]) <= episode:
                retained.append(line)
    if episode and not any(int(json.loads(line)["episode"]) == episode for line in retained):
        raise ValueError("the checkpoint episode has no scenario selection receipt")
    if not all_selections:
        raise ValueError("scenario selection history is empty; cannot recover approved-pool position")
    latest_selection = max(all_selections, key=lambda item: int(item["draw_index"]))
    checkpoint_draw = int((extra.get("approved_pool_sampler_state") or {}).get("draw_index", 0))
    latest_draw = int(latest_selection["draw_index"])
    if not transfer_pool and latest_draw < checkpoint_draw - 1:
        raise ValueError("scenario history is more than one draw behind the checkpoint; inspect before resuming")
    checkpoint_sampler = extra.get("approved_pool_sampler_state") or {}
    checkpoint_scenario_id = checkpoint_sampler.get("current_scenario_instance_id")
    if (not transfer_pool and latest_draw == checkpoint_draw
            and latest_selection.get("scenario_instance_id") != checkpoint_scenario_id):
        raise ValueError("latest scenario receipt conflicts with checkpoint sampler identity")

    print(f"CUDA: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"Starting from checkpoint: {checkpoint}", flush=True)
    print(f"Checkpoint: episode {episode}, {steps} environment steps", flush=True)
    if transfer_pool:
        print(f"Scenario transfer: old draw {checkpoint_draw}; new catalog seed selects "
              f"{bootstrap_id} with fresh sampler and online replay", flush=True)
    else:
        print(f"Scenario recovery: checkpoint draw {checkpoint_draw}, last activated draw {latest_draw}; next scenario follows "
              f"{latest_selection['source_scenario_id']} ({latest_selection['scenario_instance_id']})", flush=True)
    print(f"Live replay: {replay_mode}; target replay mix: 60% live exploration / 40% frozen training when eligible", flush=True)
    print("Scenario pool: approved unranked rotation; difficulty promotion remains blocked", flush=True)
    if args.dry_run:
        print("Preflight passed. No run folder was created and training was not started.", flush=True)
        return

    RUNS.mkdir(parents=True, exist_ok=True)
    destination = Path(tempfile.mkdtemp(prefix="sim09_gui_training_", dir=RUNS))
    metrics = destination / "metrics"
    metrics.mkdir()
    new_run_contract = dict(contract)
    new_run_contract["scenario_manifest_sha256"] = digest(manifest_path_target)
    new_run_contract["scenario_materialization_index_sha256"] = digest(materializations_target)
    new_run_contract["approved_pool_transfer_mode"] = transfer_pool
    new_run_contract["frozen_inclusion_sha256"] = digest(frozen_target)
    new_run_contract["derived_reward_sha256"] = digest(rewards_target)
    new_run_contract["frozen_bank_transfer_mode"] = bank_transfer
    if transfer_pool:
        new_run_contract["online_replay_fraction"] = 0.6
        new_run_contract["replay_mix_contract"] = "FIXED_ONLINE_FRACTION_V1"
    (metrics / "run_manifest.json").write_text(
        json.dumps(new_run_contract, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (metrics / "scenario_selections.jsonl").write_text(
        "" if transfer_pool else "\n".join(retained) + "\n", encoding="utf-8")
    recovery_path = metrics / "scenario_recovery_selection.json"
    if not transfer_pool:
        recovery_path.write_text(json.dumps(latest_selection, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    else:
        (metrics / "scenario_transfer.json").write_text(json.dumps({
            "schema_version": "sim09-approved-pool-transfer-1.0",
            "source_catalog_sha256": digest(ACTIVE_MANIFEST),
            "target_catalog_sha256": digest(manifest_path_target),
            "source_materialization_index_sha256": digest(ACTIVE_MATERIALIZATIONS),
            "target_materialization_index_sha256": digest(materializations_target),
            "sampler_seed": scenario_seed,
            "bootstrap_scenario_instance_id": bootstrap_id,
            "online_replay": "FRESH_EMPTY",
            "source_online_replay_fraction": source_online_fraction,
            "target_online_replay_fraction": 0.6,
            "source_selection_history_preserved_separately": str(selections_path),
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    origin = {
        "source_checkpoint": str(checkpoint), "source_checkpoint_sha256": digest(checkpoint),
        "source_replay": str(replay) if replay else None,
        "source_replay_sha256": digest(replay) if replay else None,
        "source_episode": episode, "source_environment_steps": steps,
        "live_replay_mode": replay_mode, "gazebo_pose_transfer": not bool(args.resume),
        "source_metrics": str(old_metrics),
        "acknowledged_unverified_inspections": [str(path) for path in unverified] if args.acknowledge_unverified else [],
        "checkpoint_scenario_draw": checkpoint_draw,
        "recovered_scenario_draw": latest_draw,
        "recovered_scenario_instance_id": latest_selection["scenario_instance_id"],
        "target_scenario_manifest": str(manifest_path_target),
        "target_scenario_manifest_sha256": digest(manifest_path_target),
        "approved_pool_transfer": transfer_pool,
        "new_pool_bootstrap_scenario_id": bootstrap_id,
        "source_checkpoint_online_replay_fraction": source_online_fraction,
        "target_online_replay_fraction": 0.6 if transfer_pool else source_online_fraction,
    }
    (destination / "launch_origin.json").write_text(json.dumps(origin, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.environ["ROS_LOG_DIR"] = str(destination / "ros_logs")
    command = [
        "ros2", "launch", "qbot2e_sim", "lab_qbot2e_sim09_train.launch.py",
        "gui:=true", f"world:={world}", "curriculum_enabled:=false",
        "maximum_episodes:=10000", "maximum_environment_steps:=500000",
        "resume_training:=true", f"resume_replay_mode:={replay_mode}",
        f"resume_checkpoint_path:={checkpoint}",
        f"resume_replay_path:={replay if replay else destination / 'unused_initial_replay.npz'}",
        f"checkpoint_path:={destination / 'checkpoint.pt'}",
        f"training_replay_path:={destination / 'replay.npz'}",
        f"metrics_directory:={metrics}", "frozen_c6_replay_enabled:=true",
        f"frozen_c6_exact_inclusion_path:={frozen_target}",
        f"frozen_c6_simple_reward_path:={rewards_target}", f"frozen_c6_project_root:={ROOT}",
        "approved_pool_enabled:=true", f"approved_pool_manifest:={manifest_path_target}",
        f"approved_pool_materialization_index:={materializations_target}",
        f"approved_pool_transfer_mode:={'true' if transfer_pool else 'false'}",
        "online_replay_fraction:=0.60", f"allow_legacy_pose_transfer:={allow_transfer}",
        "training_observer_enabled:=true",
    ]
    if not transfer_pool:
        command.append(f"approved_pool_recovery_selection_path:={recovery_path}")
    print(f"New session folder: {destination}", flush=True)
    print("Gazebo GUI will open. Press Ctrl+C in this terminal to stop the session.", flush=True)
    os.execvp(command[0], command)


def validate_threshold_resume(source: Path, settings: dict, frozen: object,
                              acknowledge_unverified: bool = False) -> dict:
    """Check a continuation against the immutable mixed-pool run contract."""
    from sim09_checkpoint_compatibility import inspect_checkpoint
    from core.scenario_manager import ApprovedPoolSampler

    source = source.expanduser().resolve()
    checkpoint, replay = source / "checkpoint.pt", source / "replay.npz"
    metrics = source / "metrics"
    manifest_path, selections_path = metrics / "run_manifest.json", metrics / "scenario_selections.jsonl"
    for path in (checkpoint, manifest_path, selections_path):
        if not path.is_file():
            raise FileNotFoundError(f"required resume input is missing: {path}")
    inspections = list((metrics / "unverified_episodes").glob("unverified-*/inspection.json"))
    if inspections and not acknowledge_unverified:
        raise ValueError(f"inspect unverified episodes before resuming: {inspections[0]}")
    for path in inspections:
        if json.loads(path.read_text()).get("status") != "UNVERIFIED_NOT_ADMITTED":
            raise ValueError(f"unexpected unverified episode status: {path}")
    compatibility = inspect_checkpoint(checkpoint, expected_history_length=9,
        expected_linear_speed_mps=float(settings["maximum_linear_speed_mps"]),
        expected_angular_speed_radps=float(settings["maximum_angular_speed_radps"]), require_trained=False)
    if not compatibility["compatible"]:
        raise ValueError("resume checkpoint is incompatible: " + ", ".join(compatibility["blockers"]))
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload.get("format") != "qbot2e_tld3_checkpoint_v1":
        raise ValueError("unsupported resume checkpoint format")
    extra = payload.get("extra") or {}
    if (extra.get("reward_version") != settings["reward_mode"]
            or extra.get("laser_critical_distance_m") != settings["laser_critical_distance_m"]
            or extra.get("laser_maximum_penalty") != settings["laser_maximum_penalty"]
            or extra.get("replay_mix_contract") != "FIXED_ONLINE_FRACTION_V1"
            or extra.get("online_replay_fraction") != 0.6
            or extra.get("observation_pose_source") != "GAZEBO_WORLD"
            or extra.get("frozen_c6_snapshot_id") != frozen.snapshot_id):
        raise ValueError("checkpoint reward, pose, frozen replay or mix differs")
    expected_replay = extra.get("replay_sha256")
    if not isinstance(expected_replay, str) or len(expected_replay) != 64:
        raise ValueError("checkpoint replay snapshot hash is missing")
    candidates = (replay, replay.with_name(replay.name + ".previous"))
    replay = next((path for path in candidates if path.is_file() and digest(path) == expected_replay), None)
    if replay is None:
        raise ValueError("checkpoint and replay snapshot hashes differ or are missing")
    steps, episode = int(payload.get("environment_steps", -1)), int(payload.get("episode_id", -1))
    if steps < 0 or episode < 0 or steps >= 500000 or episode >= 10000:
        raise ValueError("resume counters invalid or training budget finished")
    with np.load(replay, allow_pickle=False) as data:
        size, episode_ids = len(data["state"]), data["episode_id"]
        if size != int(extra.get("replay_size", -1)) or len(episode_ids) != size:
            raise ValueError("checkpoint and online replay transition counts differ")
        if size and int(np.max(episode_ids)) > episode:
            raise ValueError("online replay includes episodes newer than checkpoint")
    sampler = ApprovedPoolSampler(REVIEWED_MANIFEST, REVIEWED_MATERIALIZATIONS,
                                  int(settings["scenario_seed"]), obstacle_schedule_enabled=True)
    state = extra.get("approved_pool_sampler_state")
    sampler.restore_checkpoint_state(state)
    valid_stages = {sampler.obstacle_schedule_stage(steps)}
    if steps in (3000, 23000):
        valid_stages.add(sampler.obstacle_schedule_stage(steps) - 1)
    if steps == 0:
        valid_stages.add(None)
    if state.get("schedule_stage") not in valid_stages:
        raise ValueError("sampler stage disagrees with environment transition count")
    contract = json.loads(manifest_path.read_text())
    if contract.get("schema_version") != "sim09-training-run-manifest-1.0":
        raise ValueError("saved run manifest has an unsupported schema")
    saved_config = contract.get("td3_config")
    if not isinstance(saved_config, dict) or payload.get("config") != saved_config:
        raise ValueError("checkpoint and run manifest TD3 settings differ")
    parameter_names = {"gamma": "discount_factor", "tau": "soft_update_tau"}
    for key, value in saved_config.items():
        parameter = parameter_names.get(key, key)
        if parameter not in settings or settings[parameter] != value:
            raise ValueError(f"saved TD3 setting differs from active configuration: {parameter}")
    for key in ("reward_goal", "reward_collision", "reward_progress_gain",
                "laser_critical_distance_m", "laser_safe_distance_m", "laser_maximum_penalty",
                "goal_threshold_m", "robot_radius_m", "world_half_extent_m",
                "static_collision_distance_m", "scenario_seed", "training_seed"):
        if key not in settings or contract.get(key) != settings[key]:
            raise ValueError(f"saved run setting differs from active configuration: {key}")
    for key, path in (("scenario_manifest_sha256", REVIEWED_MANIFEST),
                      ("scenario_materialization_index_sha256", REVIEWED_MATERIALIZATIONS),
                      ("frozen_inclusion_sha256", THRESHOLD_LASER_HANDOFF / "exact_inclusion.jsonl"),
                      ("derived_reward_sha256", THRESHOLD_LASER_HANDOFF / "reward_relabel.jsonl")):
        if contract.get(key) != digest(path):
            raise ValueError(f"saved contract does not match {key}")
    schedule = {"environment_transition_boundaries": [3000, 23000],
                "eligible_obstacle_counts": [[1], [1, 2], [1, 2, 3, 4]],
                "boundary_behavior": "TRUNCATE_EPISODE_WITH_BOOTSTRAP"}
    if (contract.get("reward_version") != settings["reward_mode"]
            or contract.get("online_replay_fraction") != 0.6
            or contract.get("replay_mix_contract") != "FIXED_ONLINE_FRACTION_V1"
            or contract.get("curriculum_status") != "user-selected-obstacle-count-schedule"
            or contract.get("obstacle_count_schedule") != schedule
            or contract.get("observation_dimension") != 22
            or contract.get("approved_pool_transfer_mode") is not False
            or contract.get("validation_policy") != "CHECKPOINT_BOUND_HELDOUT_EVALUATION"
            or contract.get("draw_provenance_lookup") != {
                "frozen": "exact_inclusion.jsonl and its source Level-A rows",
                "online": "scenario_selections.jsonl joined by episode ID"}):
        raise ValueError("saved contract reward, replay mix or schedule differs")
    selections = [json.loads(line) for line in selections_path.read_text().splitlines() if line.strip()]
    retained = [row for row in selections if int(row["episode"]) <= episode]
    if episode:
        last = [row for row in retained if int(row["episode"]) == episode]
        if (len(last) != 1 or last[0].get("draw_index") != sampler.draw_index
                or last[0].get("scenario_instance_id") != state.get("current_scenario_instance_id")):
            raise ValueError("checkpoint sampler state and episode selection disagree")
    return {"checkpoint": checkpoint, "replay": replay, "contract": contract,
            "selections": retained, "steps": steps, "episode": episode}


def prepare_threshold_laser(args: argparse.Namespace, config: dict) -> None:
    """Launch a fresh run using the reviewed pool and compatible laser rewards."""
    global THRESHOLD_LASER_HANDOFF
    from filter_validation_replay import materialize as filter_validation_replay
    THRESHOLD_LASER_HANDOFF = filter_validation_replay(THRESHOLD_LASER_HANDOFF)
    if args.gbl_bank_transfer:
        raise ValueError("legacy bank transfer has incompatible reward semantics")
    if args.resume and args.fresh_laser_replay:
        raise ValueError("scheduled resume requires its saved mixed-replay contract")
    if args.acknowledge_unverified and not args.resume:
        raise ValueError("--acknowledge-unverified requires --resume")
    if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        raise RuntimeError("No desktop display was found; the approved session requires the Gazebo GUI")
    if args.gbl_pool_transfer:
        raise ValueError("threshold-laser training uses the separately reviewed training pool")
    manifest, materializations = REVIEWED_MANIFEST, REVIEWED_MATERIALIZATIONS
    settings = config["qbot_tld3_trainer"]["ros__parameters"]
    scenario_id, world = pool_bootstrap_world(manifest, materializations, int(settings["scenario_seed"]),
                                               obstacle_counts={1})
    if float(settings["discount_factor"]) != 0.9:
        raise ValueError("threshold-laser training requires discount_factor=0.9")
    use_frozen = not args.fresh_laser_replay
    inclusion = THRESHOLD_LASER_HANDOFF / "exact_inclusion.jsonl"
    rewards = THRESHOLD_LASER_HANDOFF / "reward_relabel.jsonl"
    if use_frozen:
        from frozen_c6_h9_replay import FrozenC6H9Replay
        replay = FrozenC6H9Replay.from_handoff(
            project_root=ROOT, exact_inclusion_path=inclusion, derived_reward_path=rewards,
            history_length=int(settings["history_length"]), reward_version=str(settings["reward_mode"]))
        print(f"Compatible frozen H9 transitions: {len(replay._entries)}; "
              f"excluded short histories: {replay.h9_exclusions}", flush=True)
    resume = (validate_threshold_resume(args.resume, settings, replay, args.acknowledge_unverified)
              if args.resume else None)
    if resume and resume["replay"].name.endswith(".previous"):
        print("Recovered the previous replay matching the last completed checkpoint.", flush=True)
    print(f"CUDA: {torch.cuda.get_device_name(0)}; bootstrap scenario: {scenario_id}", flush=True)
    print(f"Reward: {settings['reward_mode']} (threshold {settings['laser_critical_distance_m']} m, penalty -{settings['laser_maximum_penalty']}); replay: " +
          ("60% online / 40% frozen after online warm-up" if use_frozen else "fresh online only"), flush=True)
    if args.dry_run:
        print("Preflight passed. No run folder was created and training was not started.", flush=True)
        return
    RUNS.mkdir(parents=True, exist_ok=True)
    destination = Path(tempfile.mkdtemp(prefix="sim09_laser_training_", dir=RUNS))
    metrics = destination / "metrics"
    metrics.mkdir()
    if resume:
        (metrics / "run_manifest.json").write_text(json.dumps(resume["contract"], indent=2, sort_keys=True) + "\n")
        (metrics / "scenario_selections.jsonl").write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in resume["selections"]))
    os.environ["ROS_LOG_DIR"] = str(destination / "ros_logs")
    command = [
        "ros2", "launch", "qbot2e_sim", "lab_qbot2e_sim09_train.launch.py",
        "gui:=true", f"world:={world}", "curriculum_enabled:=false",
        "obstacle_count_schedule_enabled:=true",
        f"resume_training:={'true' if resume else 'false'}", f"frozen_c6_replay_enabled:={'true' if use_frozen else 'false'}",
        f"metrics_directory:={metrics}", f"checkpoint_path:={destination / 'checkpoint.pt'}",
        f"training_replay_path:={destination / 'replay.npz'}", "approved_pool_enabled:=true",
        f"approved_pool_manifest:={manifest}", f"approved_pool_materialization_index:={materializations}",
        "training_observer_enabled:=true",
    ]
    if use_frozen:
        command.extend([f"frozen_c6_exact_inclusion_path:={inclusion}",
                        f"frozen_c6_simple_reward_path:={rewards}",
                        f"frozen_c6_project_root:={ROOT}", "online_replay_fraction:=0.60"])
    if resume:
        command.extend(["resume_replay_mode:=restore", f"resume_checkpoint_path:={resume['checkpoint']}",
                        f"resume_replay_path:={resume['replay']}"])
    print(f"New session folder: {destination}", flush=True)
    os.execvp(command[0], command)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, help="continue from checkpoint.pt and replay.npz in a prior session folder")
    parser.add_argument("--gbl-pool-transfer", action="store_true",
                        help="use the approved GBL mixed catalog, a seed-matched bootstrap world, and fresh online replay")
    parser.add_argument("--acknowledge-unverified", action="store_true",
                        help="after inspecting unverified episodes, resume from the last saved checkpoint")
    parser.add_argument("--gbl-bank-transfer", action="store_true",
                        help="use the frozen expert bank including the new GBL demonstrations with fresh online replay")
    parser.add_argument("--fresh-laser-replay", action="store_true",
                        help="explicitly use only fresh online replay instead of the verified reward handoff")
    parser.add_argument("--dry-run", action="store_true", help="check inputs and CUDA without starting training")
    args = parser.parse_args()
    try:
        prepare(args)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f"Training was not started: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
