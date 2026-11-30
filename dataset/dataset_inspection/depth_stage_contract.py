"""D8 phase-view resolver; views are source facts, never performance inferences."""

from __future__ import annotations

from typing import Any


def build_depth_stage_index(runs: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    n = config.get("episode_interval_n")
    session = config.get("training_session_id")
    maximum = config.get("milestone_max_completed_episode")
    if not isinstance(n, int) or n <= 0:
        return {"status": "BLOCKED_EPISODE_INTERVAL_N", "rows": []}
    if not session or not isinstance(maximum, int) or maximum < 1:
        return {"status": "BLOCKED_EPISODE_COUNTER", "rows": []}
    rows: list[dict[str, Any]] = []
    unknown: list[str] = []
    training = []
    for run in runs:
        phase, rid = run.get("collection_phase"), str(run.get("run_id"))
        if phase == "TRAINING" and run.get("training_session_id") == session:
            episode = run.get("global_completed_training_episode")
            if not isinstance(episode, int) or episode < 1:
                unknown.append(rid)
            else:
                training.append(run)
        elif phase in {None, "UNKNOWN"}:
            unknown.append(rid)
    for milestone in range(n, maximum + 1, n):
        included = [r for r in training if r["global_completed_training_episode"] <= milestone]
        interval_start = milestone - n + 1
        interval = [r for r in training if interval_start <= r["global_completed_training_episode"] <= milestone]
        rows.extend(_rows(f"TRAIN_THROUGH_{milestone}", "TRAIN_CUMULATIVE", included, True, milestone))
        rows.extend(_rows(f"TRAIN_INTERVAL_{interval_start}_{milestone}", "TRAIN_INTERVAL", interval, False, milestone,
                          interval_start=interval_start))
    if maximum % n:
        rows.extend(_rows(f"TRAIN_PARTIAL_{maximum}", "TRAIN_PARTIAL", [r for r in training if r["global_completed_training_episode"] <= maximum], True, maximum))
    for run in training:
        if run.get("controller_mode") in {"RANDOM_WARMUP", "POLICY_NOISE"} or run.get("action_noise_enabled") is True:
            rows.extend(_rows("EXPLORATORY", "EXPLORATORY", [run], False, None,
                              exploration_subphase=run.get("controller_mode", "OTHER_VERIFIED")))
    for run in runs:
        phase, checkpoint = run.get("collection_phase"), run.get("checkpoint_id")
        if phase == "INFERENCE" and run.get("evaluation_protocol_id") == "STRUCTURED" and run.get("action_noise_enabled") is False:
            rows.extend(_rows(f"INFERENCE@{checkpoint or 'CHECKPOINT_UNKNOWN'}", "INFERENCE", [run], False, None))
        if phase == "FREE_ROAMING" and run.get("action_noise_enabled") is False:
            rows.extend(_rows(f"FREE_ROAMING@{checkpoint or 'CHECKPOINT_UNKNOWN'}", "FREE_ROAMING", [run], False, None))
    return {"status": "OK", "rows": rows, "phase_unknown_run_ids": sorted(set(unknown)),
            "overlap_is_intentional": True, "never_add_cumulative_view_denominators": True}


def _rows(view_id: str, kind: str, runs: list[dict[str, Any]], cumulative: bool, end: int | None,
          interval_start: int | None = None, exploration_subphase: str | None = None) -> list[dict[str, Any]]:
    return [{"phase_view_id": view_id, "phase_kind": kind, "run_id": r["run_id"],
             "training_session_id": r.get("training_session_id"),
             "episode_number": r.get("global_completed_training_episode"),
             "episode_start_inclusive": interval_start, "episode_end_inclusive": end,
             "checkpoint_id": r.get("checkpoint_id"), "view_is_cumulative": cumulative,
             "membership_source": "VERIFIED_RUN_PHASE_FIELDS",
             "exploration_subphase": exploration_subphase} for r in runs]

