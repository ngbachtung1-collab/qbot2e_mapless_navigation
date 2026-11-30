"""D2 source-reference depth alignment; never invent a history/frame pairing."""

from __future__ import annotations

from typing import Any


def align_history_slots(history: dict[str, Any], frames: list[dict[str, Any]],
                        max_delta_ns: int | None) -> list[dict[str, Any]]:
    """Align each history slot independently by explicit reference or verified clock.

    `max_delta_ns=None` deliberately blocks nearest-timestamp matching because
    a tolerance is a source fact, not a default chosen by analysis.
    """
    frame_by_id = {str(frame["raw_depth_frame_id"]): frame for frame in frames}
    result: list[dict[str, Any]] = []
    for slot in history.get("slots", []):
        row = {"actor_history_id": history["actor_history_id"], "history_slot": slot["history_slot"],
               "observation_source_time_ns": slot.get("observation_source_time_ns"),
               "raw_depth_frame_id": None, "delta_t_ns": None, "match_status": None}
        explicit_id = slot.get("raw_depth_frame_id")
        if explicit_id is not None:
            frame = frame_by_id.get(str(explicit_id))
            if frame is None:
                row.update(match_status="UNMATCHED", reason="EXPLICIT_FRAME_REF_NOT_FOUND")
            elif frame.get("run_id") != history.get("run_id"):
                row.update(match_status="UNMATCHED", reason="CROSS_RUN_EXPLICIT_REF")
            else:
                delta = None if slot.get("observation_source_time_ns") is None else int(slot["observation_source_time_ns"]) - int(frame["camera_timestamp_ns"])
                row.update(raw_depth_frame_id=str(explicit_id), delta_t_ns=delta, match_status="MATCHED_EXPLICIT")
            result.append(row)
            continue
        timestamp = slot.get("observation_source_time_ns")
        if max_delta_ns is None:
            row.update(match_status="SYNC_UNVERIFIED", reason="MAX_DELTA_NOT_SOURCE_VERIFIED")
        elif timestamp is None:
            row.update(match_status="UNMATCHED", reason="MISSING_OBSERVATION_TIMESTAMP")
        else:
            candidates = [frame for frame in frames if frame.get("run_id") == history.get("run_id")
                          and frame.get("clock_domain") == history.get("clock_domain")
                          and frame.get("camera_timestamp_ns") is not None]
            candidates.sort(key=lambda frame: (abs(int(timestamp) - int(frame["camera_timestamp_ns"])),
                                               str(frame["raw_depth_frame_id"])))
            if not candidates or abs(int(timestamp) - int(candidates[0]["camera_timestamp_ns"])) > max_delta_ns:
                row.update(match_status="UNMATCHED", reason="NO_FRAME_WITHIN_VERIFIED_TOLERANCE")
            else:
                best_delta = abs(int(timestamp) - int(candidates[0]["camera_timestamp_ns"]))
                tied = [f for f in candidates if abs(int(timestamp) - int(f["camera_timestamp_ns"])) == best_delta]
                row.update(raw_depth_frame_id=str(candidates[0]["raw_depth_frame_id"]),
                           delta_t_ns=int(timestamp) - int(candidates[0]["camera_timestamp_ns"]),
                           match_status="MATCHED_NEAREST" if len(tied) == 1 else "MATCHED_NEAREST_TIE_BROKEN",
                           tie_candidate_ids=[str(f["raw_depth_frame_id"]) for f in tied])
        result.append(row)
    return result


def decode_depth_to_meters(values: Any, encoding: str) -> dict[str, Any]:
    """Return conversion metadata only for the two bound ROS encodings."""
    if encoding == "32FC1":
        return {"status": "VERIFIED", "unit_scale": 1.0, "invalid_rule": "NONFINITE_OR_LE_ZERO"}
    if encoding in {"16UC1", "MONO16"}:
        return {"status": "VERIFIED", "unit_scale": 0.001, "invalid_rule": "ZERO_OR_NONFINITE"}
    return {"status": "NOT_OBSERVABLE", "reason": "UNBOUND_DEPTH_ENCODING"}

