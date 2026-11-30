"""Capture a completed production metric; never infer an episode outcome."""
from __future__ import annotations

import csv
import fcntl
import hashlib
import math
from pathlib import Path

import yaml


OFFICIAL_FIELDS = (
    "run_id", "instance", "scenario_id", "seed", "success", "collision",
    "timeout", "deadlock", "terminal_reason", "path_length_m", "time_to_goal_s",
    "planner_compute_mean_ms", "planner_compute_p95_ms", "checkpoint_id",
    "scenario_manifest_checksum",
)
TERMINAL_FLAGS = {
    "success": ("1", "0", "0", "0"),
    "collision": ("0", "1", "0", "0"),
    "timeout": ("0", "0", "1", "0"),
    "deadlock": ("0", "0", "0", "1"),
}


def capture_result(metrics: Path, output: Path, instance: str, scenario: str) -> bool:
    """Return False until a full production terminal row is flushed to disk."""
    if not metrics.is_file():
        return False
    text = metrics.read_text(encoding="utf-8")
    if not text.endswith("\n"):
        return False
    rows = list(csv.DictReader(text.splitlines()))
    if not rows:
        return False
    if len(rows) != 1:
        raise ValueError(f"Expected one production result, received {len(rows)}")
    row = rows[0]
    if None in row or any(value is None for value in row.values()):
        raise ValueError("Incomplete production metric row")
    if row.get("scenario_id") != scenario or row.get("evaluation_episode") != "1" or row.get("repetition") != "1":
        raise ValueError("Production result does not match the selected single episode")
    if row.get("outcome") not in {"success", "collision", "timeout"}:
        raise ValueError(f"Unexpected production outcome: {row.get('outcome')}")
    result = {"instance": instance, **row}
    if output.exists():
        with output.open(newline="", encoding="utf-8") as stream:
            if list(csv.DictReader(stream)) != [result]:
                raise ValueError("Existing result conflicts with production metric")
        return True
    temporary = output.with_suffix(".csv.tmp")
    with temporary.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result))
        writer.writeheader()
        writer.writerow(result)
    temporary.replace(output)
    return True


def _one_csv_row(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1 or None in rows[0] or any(value is None for value in rows[0].values()):
        raise ValueError(f"Expected one complete production row in {path}")
    return rows[0]


def _path_length(trajectory_path: Path) -> str:
    if not trajectory_path.is_file():
        return ""
    with trajectory_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) < 2:
        return "0" if rows else ""
    try:
        positions = [(float(row["x_m"]), float(row["y_m"])) for row in rows]
    except (KeyError, ValueError) as error:
        raise ValueError("Production trajectory has invalid positions") from error
    return f"{sum(math.hypot(x1-x0, y1-y0) for (x0, y0), (x1, y1) in zip(positions, positions[1:])):.9f}"


def _scenario_seed(scenarios_path: Path, scenario_id: str) -> str:
    document = yaml.safe_load(scenarios_path.read_text(encoding="utf-8"))
    matches = [item for item in document.get("scenarios", []) if item.get("scenario_id") == scenario_id]
    if len(matches) != 1 or "seed" not in matches[0]:
        raise ValueError(f"Frozen scenario seed unavailable for {scenario_id}")
    return str(matches[0]["seed"])


def _manifest_checksum(manifest_path: Path) -> str:
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    checksum = manifest.get("scenario_manifest_checksum") if isinstance(manifest, dict) else None
    if not isinstance(checksum, str) or len(checksum) != 64:
        raise ValueError("Frozen scenario checksum unavailable")
    return checksum


def record_official_result(
    *,
    result_path: Path,
    metrics_directory: Path,
    official_path: Path,
    scenarios_path: Path,
    manifest_path: Path,
    checkpoint_path: Path,
    run_id: str,
) -> None:
    """Append one traceable official row from production-owned CSV files."""
    result = _one_csv_row(result_path)
    outcome = result.get("outcome", "")
    if outcome not in TERMINAL_FLAGS:
        raise ValueError(f"Production terminal outcome unsupported: {outcome!r}")
    instance, scenario_id = result.get("instance", ""), result.get("scenario_id", "")
    if not instance or not scenario_id:
        raise ValueError("Production result requires instance and scenario_id")
    success, collision, timeout, deadlock = TERMINAL_FLAGS[outcome]
    row = {
        "run_id": run_id,
        "instance": instance,
        "scenario_id": scenario_id,
        "seed": _scenario_seed(scenarios_path, scenario_id),
        "success": success,
        "collision": collision,
        "timeout": timeout,
        "deadlock": deadlock,
        "terminal_reason": outcome,
        "path_length_m": _path_length(metrics_directory / "evaluation_trajectory.csv"),
        "time_to_goal_s": result.get("elapsed_s", "") if outcome == "success" else "",
        "planner_compute_mean_ms": "",
        "planner_compute_p95_ms": "",
        "checkpoint_id": "sha256:" + hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "scenario_manifest_checksum": _manifest_checksum(manifest_path),
    }
    official_path.parent.mkdir(parents=True, exist_ok=True)
    with official_path.open("a+", newline="", encoding="utf-8") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        stream.seek(0)
        existing = list(csv.DictReader(stream))
        same_run = [candidate for candidate in existing if candidate.get("run_id") == run_id]
        if same_run:
            if same_run != [row]:
                raise ValueError("Official run ID conflicts with existing result")
            return
        stream.seek(0, 2)
        writer = csv.DictWriter(stream, fieldnames=OFFICIAL_FIELDS)
        if not existing:
            writer.writeheader()
        writer.writerow(row)
        stream.flush()
