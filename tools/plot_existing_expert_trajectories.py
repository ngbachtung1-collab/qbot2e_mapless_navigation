#!/usr/bin/env python3
"""Read-only plots for already-recorded expert trajectories.

The expert recorder does not save robot poses.  This utility reconstructs a
*goal-inverted estimate* from the saved 22-D observation stream.  It never
launches ROS/Gazebo, writes to a collection directory, or modifies replay
data.  When an exact scenario manifest match exists, it overlays the declared
obstacle geometry by assuming the first observed pose is the declared start.
That is useful for visual review, but is visibly labelled as an assumption,
not a measured world-pose alignment.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


MAX_GOAL_DISTANCE_M = math.sqrt(50.0)
MAX_ANGULAR_SPEED_RADPS = 1.57
MAX_GAP_S = 0.50


@dataclass
class Trace:
    session_dir: Path
    identity: dict[str, Any]
    method: str
    warning: str
    points: list[tuple[float, float, float, bool]]
    goal: tuple[float, float] | None
    usable_fraction: float
    missing_time_s: float
    clipping_fraction: float
    terminal: str


def jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: invalid JSON") from exc
            if isinstance(value, dict):
                rows.append(value)
    return rows


def session_dirs(root: Path) -> Iterable[Path]:
    # A session is defined by colocated recorder outputs, never by timestamps.
    for observation in sorted(root.rglob("capture/observations.jsonl")):
        session = observation.parent.parent
        if (session / "collection" / "level_a.jsonl").is_file():
            yield session


def scenario_catalog(paths: list[Path]) -> dict[tuple[str, str], dict[str, Any]]:
    catalog: dict[tuple[str, str], dict[str, Any]] = {}
    for path in paths:
        for row in jsonl(path):
            scenario_id = row.get("scenario_instance_id")
            configuration_hash = row.get("configuration_hash")
            if isinstance(scenario_id, str) and isinstance(configuration_hash, str):
                catalog[(scenario_id, configuration_hash)] = row
    return catalog


def first_identity(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], str]:
    first = rows[0]
    keys = ("run_id", "episode_id", "scenario_instance_id", "configuration_hash", "source_epoch_id")
    identity = {key: first.get(key) for key in keys}
    mismatches = [key for key in keys if any(row.get(key) != identity[key] for row in rows)]
    return identity, "identity changes within ledger: " + ", ".join(mismatches) if mismatches else ""


def reconstruct(session: Path) -> Trace:
    ledger = jsonl(session / "collection" / "level_a.jsonl")
    observations = jsonl(session / "capture" / "observations.jsonl")
    identity, identity_warning = first_identity(ledger)
    terminal = str(ledger[-1].get("terminal_reason", "NONE"))
    epoch = identity["source_epoch_id"]
    samples: list[tuple[int, list[float]]] = []
    for row in observations:
        vector, stamp = row.get("vector"), row.get("observation_source_timestamp_ns")
        if row.get("source_epoch_id") != epoch or not isinstance(stamp, int):
            continue
        if isinstance(vector, list) and len(vector) == 22 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in vector):
            samples.append((stamp, [float(v) for v in vector]))
    samples.sort(key=lambda item: item[0])
    # Same depth source stamp is a duplicate publication, not a second pose.
    unique: dict[int, list[float]] = {stamp: vector for stamp, vector in samples}
    samples = sorted(unique.items())
    if not samples:
        return Trace(session, identity, "INSUFFICIENT_DATA", "no valid observations in ledger epoch", [], None, 0, 0, 0, terminal)

    clipped = sum(vector[18] >= 0.999999 for _, vector in samples)
    usable = [(stamp, vector) for stamp, vector in samples if vector[18] < 0.999999]
    if len(usable) < 2:
        return Trace(session, identity, "INSUFFICIENT_DATA", "goal distance is clipped or insufficient", [], None, 0, 0, clipped / len(samples), terminal)

    first_stamp, first = usable[0]
    first_distance = first[18] * MAX_GOAL_DISTANCE_M
    first_bearing = first[19] * math.pi
    goal = (first_distance * math.cos(first_bearing), first_distance * math.sin(first_bearing))
    theta = 0.0
    previous_stamp, previous = first_stamp, first
    points: list[tuple[float, float, float, bool]] = []
    missing_time_s = 0.0
    discontinuity = False
    for stamp, vector in usable:
        dt = (stamp - previous_stamp) / 1_000_000_000.0
        if stamp != previous_stamp:
            if dt <= 0.0 or dt > MAX_GAP_S:
                missing_time_s += max(0.0, dt)
                discontinuity = True
            else:
                theta += 0.5 * (previous[21] + vector[21]) * MAX_ANGULAR_SPEED_RADPS * dt
                discontinuity = False
        distance = vector[18] * MAX_GOAL_DISTANCE_M
        bearing = vector[19] * math.pi
        x = goal[0] - distance * math.cos(theta + bearing)
        y = goal[1] - distance * math.sin(theta + bearing)
        points.append((x, y, theta, discontinuity))
        previous_stamp, previous = stamp, vector
    warning = "GOAL_INVERTED_ESTIMATE"
    if identity_warning:
        warning += "; " + identity_warning
    return Trace(session, identity, "GOAL_INVERTED_ESTIMATE", warning, points, goal,
                 len(usable) / len(samples), missing_time_s, clipped / len(samples), terminal)


def transform_to_world(trace: Trace, scenario: dict[str, Any]) -> tuple[list[tuple[float, float, float, bool]], tuple[float, float]]:
    start = scenario["start"]
    yaw, sx, sy = float(start["yaw"]), float(start["x"]), float(start["y"])
    c, s = math.cos(yaw), math.sin(yaw)
    points = [(sx + c*x - s*y, sy + s*x + c*y, yaw+t, gap) for x, y, t, gap in trace.points]
    gx, gy = trace.goal or (0.0, 0.0)
    return points, (sx + c*gx - s*gy, sy + s*gx + c*gy)


def declared_world_trace(trace: Trace, scenario: dict[str, Any] | None) -> tuple[list[tuple[float, float, float, bool]], tuple[float, float] | None, bool]:
    """Put a relative trace in the manifest's declared episode-local frame.

    This is an explicitly assumed alignment: capture begins after reset and
    has no saved ground-truth pose.  It must never be presented as measured.
    """
    if scenario is None or trace.goal is None:
        return trace.points, trace.goal, False
    points, goal = transform_to_world(trace, scenario)
    return points, goal, True


def draw_obstacles(axis: Any, scenario: dict[str, Any]) -> None:
    from matplotlib.patches import Polygon
    for obstacle in scenario.get("obstacles", []):
        dims, pose = obstacle.get("dimensions_m") or [], obstacle.get("pose") or {}
        if not isinstance(dims, list) or len(dims) < 2 or not isinstance(pose, dict):
            continue
        half_x, half_y = float(dims[0])/2, float(dims[1])/2
        yaw, ox, oy = float(pose.get("yaw_rad", 0)), float(pose["x_m"]), float(pose["y_m"])
        c, s = math.cos(yaw), math.sin(yaw)
        corners = [(-half_x,-half_y),(half_x,-half_y),(half_x,half_y),(-half_x,half_y)]
        axis.add_patch(Polygon([(ox+c*x-s*y, oy+s*x+c*y) for x,y in corners],
                               closed=True, facecolor="#616161", alpha=.25,
                               edgecolor="#212121", linewidth=1.1))


def draw_route(axis: Any, trace: Trace, scenario: dict[str, Any] | None, *, color: str = "#1769aa", labels: bool = True) -> None:
    points, goal, world = declared_world_trace(trace, scenario)
    segment: list[tuple[float, float]] = []
    for x, y, _, gap in points:
        if gap and segment:
            axis.plot(*zip(*segment), color=color, linewidth=1.4)
            segment = []
        segment.append((x, y))
    if segment:
        axis.plot(*zip(*segment), color=color, linewidth=1.4, label="estimated route" if labels else None)
    if points and labels:
        axis.plot(points[0][0], points[0][1], "o", color="#2e7d32", label="first observed pose")
    if goal is not None and labels:
        axis.plot(goal[0], goal[1], "*", color="#f9a825", markersize=14, label="goal")
    if points:
        stride = max(1, len(points)//12)
        for x, y, yaw, _ in points[::stride]:
            axis.arrow(x, y, .12*math.cos(yaw), .12*math.sin(yaw), width=.008, color=color, alpha=.8)
        marker = {"GOAL": "o", "COLLISION": "x", "TIMEOUT": "s"}.get(trace.terminal, "x")
        axis.plot(points[-1][0], points[-1][1], marker, color="#c62828", markersize=8,
                  label=f"terminal: {trace.terminal}" if labels else None)
    return world


def plot(trace: Trace, output: Path, scenario: dict[str, Any] | None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axis = plt.subplots(figsize=(7, 7), constrained_layout=True)
    world = draw_route(axis, trace, scenario)
    if world and scenario:
        draw_obstacles(axis, scenario)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("x (m)"); axis.set_ylabel("y (m)")
    frame_note = "DECLARED SCENARIO FRAME (assumed first-observation alignment)" if world else "RELATIVE FRAME (no exact scenario geometry)"
    axis.set_title(f"{trace.identity.get('scenario_instance_id')} — {trace.method}\n{frame_note}", fontsize=9)
    axis.grid(True, alpha=.25); axis.legend(loc="best", fontsize=8)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def obstacle_layout_key(scenario: dict[str, Any]) -> str:
    """Hash only actual obstacle geometry; starts/goals do not split a layout."""
    obstacles = []
    for obstacle in scenario.get("obstacles", []):
        pose = obstacle.get("pose") or {}
        obstacles.append({"shape": obstacle.get("shape"),
                          "dimensions_m": [round(float(v), 6) for v in (obstacle.get("dimensions_m") or [])],
                          "pose": {key: round(float(pose.get(key, 0.0)), 6) for key in ("x_m", "y_m", "yaw_rad")}})
    payload = json.dumps(sorted(obstacles, key=lambda item: json.dumps(item, sort_keys=True)), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def plot_layout(layout_id: str, entries: list[tuple[Trace, dict[str, Any]]], output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(13, 6.5), sharex=True, sharey=True, constrained_layout=True)
    groups = [("GOAL terminal", [(t, s) for t, s in entries if t.terminal == "GOAL"], "#1976d2"),
              ("Non-goal terminal", [(t, s) for t, s in entries if t.terminal != "GOAL"], "#b71c1c")]
    base_scenario = entries[0][1]
    for axis, (title, traces, color) in zip(axes, groups):
        draw_obstacles(axis, base_scenario)
        for trace, scenario in traces:
            draw_route(axis, trace, scenario, color=color, labels=False)
        axis.set_title(f"{title}: {len(traces)} traces")
        axis.set_aspect("equal", adjustable="box"); axis.set_xlabel("x (m)"); axis.grid(True, alpha=.25)
    axes[0].set_ylabel("y (m)")
    figure.suptitle(f"Obstacle layout {layout_id} — declared scenario frame; paths are goal-inverted estimates", fontsize=11)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path, help="output directory; must not be inside artifact root")
    parser.add_argument("--scenario-manifest", action="append", type=Path, default=[])
    parser.add_argument("--limit", type=int, default=0, help="maximum sessions (0 means all)")
    args = parser.parse_args()
    root, out = args.artifact_root.resolve(), args.out_dir.resolve()
    if out == root or root in out.parents:
        parser.error("--out-dir must be outside --artifact-root to preserve raw data")
    if not root.is_dir(): parser.error("artifact root does not exist")
    manifests = args.scenario_manifest or list(Path("dataset/scenario_design").glob("**/*manifest*.jsonl"))
    catalog = scenario_catalog([path.resolve() for path in manifests if path.is_file()])
    out.mkdir(parents=True, exist_ok=True)
    traces = [reconstruct(path) for path in session_dirs(root)]
    if args.limit: traces = traces[:args.limit]
    quality_rows = []
    layout_groups: dict[str, list[tuple[Trace, dict[str, Any]]]] = {}
    for index, trace in enumerate(traces, 1):
        key = (trace.identity.get("scenario_instance_id"), trace.identity.get("configuration_hash"))
        scenario = catalog.get(key)
        trace_id = f"{index:04d}_{str(trace.identity.get('scenario_instance_id', 'unknown')).replace('/', '_')}"
        if trace.points:
            plot(trace, out / f"{trace_id}.png", scenario)
        layout_id = obstacle_layout_key(scenario) if scenario else ""
        if scenario and trace.points:
            layout_groups.setdefault(layout_id, []).append((trace, scenario))
        quality_rows.append({"session_dir": str(trace.session_dir), **trace.identity, "method": trace.method,
                             "sample_count": len(trace.points), "usable_fraction": f"{trace.usable_fraction:.6f}",
                             "missing_time_s": f"{trace.missing_time_s:.6f}", "clipping_fraction": f"{trace.clipping_fraction:.6f}",
                             "terminal_outcome": trace.terminal, "scenario_geometry_exact_match": bool(scenario),
                             "obstacle_layout_id": layout_id, "warning": trace.warning})
    layout_dir = out / "layouts"
    layout_dir.mkdir(exist_ok=True)
    for layout_id, entries in sorted(layout_groups.items()):
        plot_layout(layout_id, entries, layout_dir / f"layout_{layout_id}.png")
    with (out / "trace_quality.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["session_dir", "run_id", "episode_id", "scenario_instance_id", "configuration_hash", "source_epoch_id", "method", "sample_count", "usable_fraction", "missing_time_s", "clipping_fraction", "terminal_outcome", "scenario_geometry_exact_match", "obstacle_layout_id", "warning"]
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(quality_rows)
    print(json.dumps({"episodes": len(traces), "plotted": sum(bool(t.points) for t in traces),
                      "layout_figures": len(layout_groups), "output": str(out),
                      "quality_csv": str(out / "trace_quality.csv"), "layouts": str(layout_dir)}, indent=2))


if __name__ == "__main__":
    main()
