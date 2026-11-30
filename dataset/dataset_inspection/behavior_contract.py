"""D7 behavior-candidate contract; candidates are never semantic ground truth."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import atan2, cos, hypot, isfinite, pi, sin
from typing import Any


def wrap_angle(value: float) -> float:
    return atan2(sin(value), cos(value))


def stable_segment_id(run_id: str, tag: str, start_step: int, end_step: int,
                      rule_version: str) -> str:
    payload = f"{run_id}|{tag}|{start_step}|{end_step}|{rule_version}"
    return sha256(payload.encode("utf-8")).hexdigest()[:24]


def derive_motion_signals(rows: list[dict[str, Any]], max_gap_s: float | None) -> list[dict[str, Any]]:
    """Derive adjacent-pair signals without bridging resets or unverifiable gaps."""
    if max_gap_s is None:
        return [{"status": "SYNC_UNVERIFIED", "reason": "MAX_GAP_NOT_VERIFIED"}]
    ordered = sorted(rows, key=lambda row: (row["run_id"], row["step"]))
    output: list[dict[str, Any]] = []
    for left, right in zip(ordered, ordered[1:]):
        if left["run_id"] != right["run_id"] or right.get("episode_reset", False):
            continue
        required = ("t_s", "x", "y", "yaw", "goal_x", "goal_y")
        if any(key not in left or key not in right for key in required):
            output.append({"run_id": left["run_id"], "step": left["step"],
                           "status": "NOT_OBSERVABLE", "reason": "MISSING_SIGNAL"})
            continue
        values = [float(left[k]) for k in required[1:]] + [float(right[k]) for k in required]
        dt = float(right["t_s"]) - float(left["t_s"])
        if not all(isfinite(v) for v in values) or not (0.0 < dt <= max_gap_s):
            output.append({"run_id": left["run_id"], "step": left["step"],
                           "status": "INVALID_PAIR", "reason": "NONFINITE_OR_TIME_GAP"})
            continue
        dx, dy = float(right["x"]) - float(left["x"]), float(right["y"]) - float(left["y"])
        yaw = float(left["yaw"])
        yaw_delta = wrap_angle(float(right["yaw"]) - yaw)
        d0 = hypot(float(left["goal_x"]) - float(left["x"]), float(left["goal_y"]) - float(left["y"]))
        d1 = hypot(float(right["goal_x"]) - float(right["x"]), float(right["goal_y"]) - float(right["y"]))
        b0 = wrap_angle(atan2(float(left["goal_y"]) - float(left["y"]), float(left["goal_x"]) - float(left["x"])) - yaw)
        b1 = wrap_angle(atan2(float(right["goal_y"]) - float(right["y"]), float(right["goal_x"]) - float(right["x"])) - float(right["yaw"]))
        measured = left.get("measured_omega_rad_s")
        output.append({
            "run_id": left["run_id"], "step": left["step"], "next_step": right["step"],
            "status": "VALID", "dt_s": dt, "step_displacement_m": hypot(dx, dy),
            "v_pose_m_s": (dx * cos(yaw) + dy * sin(yaw)) / dt,
            "yaw_delta_rad": yaw_delta, "omega_rad_s": float(measured) if measured is not None else yaw_delta / dt,
            "omega_source": "MEASURED" if measured is not None else "DERIVED_POSE_VELOCITY",
            "distance_goal_start_m": d0, "distance_goal_end_m": d1,
            "goal_progress_m": d0 - d1, "goal_bearing_start_rad": b0,
            "goal_bearing_end_rad": b1,
        })
    return output


def _candidate(tag: str, run_id: str, start: int, end: int, evidence: dict[str, Any],
               status: str = "CANDIDATE", reason: str | None = None) -> dict[str, Any]:
    result = {"segment_id": stable_segment_id(run_id, tag, start, end, "d7-v1"),
              "run_id": run_id, "tag": tag, "start_step": start, "end_step": end,
              "status": status, "rule_version": "d7-v1", "evidence": evidence,
              "review_decision": None}
    if reason:
        result["withheld_reason"] = reason
    return result


def propose_whole_run(rows: list[dict[str, Any]], thresholds: dict[str, float | None],
                      max_gap_s: float | None) -> list[dict[str, Any]]:
    """Small deterministic D7 reference over a whole synthetic run."""
    if not rows:
        return []
    run_id, start, end = str(rows[0]["run_id"]), int(rows[0]["step"]), int(rows[-1]["step"])
    signals = derive_motion_signals(rows, max_gap_s)
    if not signals or any(item.get("status") != "VALID" for item in signals):
        reason = signals[0].get("reason", "MISSING_SIGNAL") if signals else "MISSING_SIGNAL"
        return [_candidate("motion", run_id, start, end, {}, "NOT_OBSERVABLE", reason)]
    evidence = {
        "net_goal_progress_m": signals[0]["distance_goal_start_m"] - signals[-1]["distance_goal_end_m"],
        "net_displacement_m": hypot(float(rows[-1]["x"]) - float(rows[0]["x"]), float(rows[-1]["y"]) - float(rows[0]["y"])),
        "signed_turn_sum_rad": sum(s["yaw_delta_rad"] for s in signals),
        "mean_abs_omega_rad_s": sum(abs(s["omega_rad_s"]) for s in signals) / len(signals),
    }
    tags: list[dict[str, Any]] = []
    progress_t = thresholds.get("min_progress_m")
    movement_t = thresholds.get("min_displacement_m")
    turn_t = thresholds.get("min_turn_rate_rad_s")
    if progress_t is None or movement_t is None:
        tags.append(_candidate("goal_motion", run_id, start, end, evidence,
                               "CANDIDATE_UNCALIBRATED", "REQUIRES_CALIBRATION"))
    else:
        if evidence["net_goal_progress_m"] > progress_t and evidence["net_displacement_m"] > movement_t:
            tags.append(_candidate("approach", run_id, start, end, evidence))
        if evidence["net_goal_progress_m"] < -progress_t:
            tags.append(_candidate("goal_regression", run_id, start, end, evidence))
    if turn_t is None:
        tags.append(_candidate("turn_motion", run_id, start, end, evidence,
                               "CANDIDATE_UNCALIBRATED", "REQUIRES_CALIBRATION"))
    elif (evidence["mean_abs_omega_rad_s"] > turn_t and
          abs(signals[-1]["goal_bearing_end_rad"]) > abs(signals[0]["goal_bearing_start_rad"]) and
          evidence["signed_turn_sum_rad"] != 0.0):
        tags.append(_candidate("turn_away", run_id, start, end, evidence))
    outcome, source = rows[-1].get("terminal_outcome"), rows[-1].get("terminal_source")
    if outcome == "COLLISION" and source:
        tags.append(_candidate("collision", run_id, end, end, {"terminal_source": source}))
        tags.append(_candidate("collision_approach", run_id, start, end, {}, "NOT_OBSERVABLE",
                               "MISSING_CONTACT_CLEARANCE_OR_OBSTACLE_ID"))
    elif outcome == "TIMEOUT" and source:
        tags.append(_candidate("timeout", run_id, end, end, {"terminal_source": source}))
    return tags

