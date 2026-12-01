#!/usr/bin/env python3
"""Read-only live Matplotlib dashboard for native Sim09 TLD3 metrics.

This process only tails CSV files.  It does not import ROS, PyTorch, Gazebo,
or any controller code, and cannot mutate replay, training, or robot commands.
"""
from __future__ import annotations

import argparse
import csv
import io
import math
import sys
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

FILES = {
    "episode": "episode_metrics.csv",
    "update": "update_metrics.csv",
    "evaluation": "evaluation_bound.csv",
    "probe": "actor_probe_summary.csv",
    "mix": "source_mix.csv",
}


class GrowingCsv:
    """Bounded, incremental reader that accepts complete CSV lines only."""

    def __init__(self, path: Path, max_rows: int):
        self.path = path
        self.rows: deque[dict[str, str]] = deque(maxlen=max_rows)
        self.offset = 0
        self.identity: tuple[int, int] | None = None
        self.header: list[str] | None = None
        self.pending = b""
        self.bad_rows = 0
        self.generation = 0

    def reset(self) -> None:
        self.rows.clear()
        self.offset = 0
        self.identity = None
        self.header = None
        self.pending = b""
        self.generation += 1

    def poll(self) -> int:
        try:
            stat = self.path.stat()
        except FileNotFoundError:
            if self.identity is not None:
                self.reset()
            return 0
        identity = (stat.st_dev, stat.st_ino)
        if self.identity is not None and (identity != self.identity or stat.st_size < self.offset):
            self.reset()
        self.identity = identity
        count = 0
        try:
            with self.path.open("rb") as handle:
                handle.seek(self.offset)
                while chunk := handle.read(131072):
                    lines = (self.pending + chunk).split(b"\n")
                    self.pending = lines.pop()
                    for raw in lines:
                        if not raw.strip():
                            continue
                        try:
                            values = next(csv.reader(io.StringIO(raw.rstrip(b"\r").decode("utf-8"))))
                        except (UnicodeError, csv.Error, StopIteration):
                            self.bad_rows += 1
                            continue
                        if self.header is None:
                            self.header = [item.lstrip("\ufeff").strip() for item in values]
                            if not self.header or len(set(self.header)) != len(self.header):
                                self.bad_rows += 1
                                self.header = None
                            continue
                        if len(values) != len(self.header):
                            self.bad_rows += 1
                            continue
                        self.rows.append(dict(zip(self.header, values)))
                        count += 1
                self.offset = handle.tell()
        except (OSError, PermissionError):
            pass
        if len(self.pending) > 1_000_000:
            self.pending = b""
            self.bad_rows += 1
        return count


def number(row: dict[str, str], field: str) -> float:
    try:
        value = float(row[field])
        return value if math.isfinite(value) else math.nan
    except (KeyError, TypeError, ValueError, OverflowError):
        return math.nan


def xy(rows: list[dict[str, str]], x_field: str, y_field: str) -> np.ndarray:
    values = [(number(row, x_field), number(row, y_field)) for row in rows]
    values = sorted((x, y) for x, y in values if math.isfinite(x) and math.isfinite(y))
    return np.asarray(values, dtype=float).reshape(-1, 2)


def rolling(values: np.ndarray, window: int, kind: str) -> np.ndarray:
    result = np.full(len(values), np.nan)
    for index in range(len(values)):
        section = values[max(0, index - window + 1): index + 1]
        if kind == "mean":
            result[index] = np.mean(section)
        elif kind == "median":
            result[index] = np.median(section)
        elif kind == "p10":
            result[index] = np.percentile(section, 10)
        elif kind == "p90":
            result[index] = np.percentile(section, 90)
        else:
            raise ValueError(kind)
    return result


def validation_groups(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    """Group actual held-out outcomes by checkpoint, protocol and panel."""
    grouped: dict[tuple[str, str, str, int], dict[str, object]] = {}
    for row in rows:
        checkpoint, protocol = row.get("checkpoint_sha256", ""), row.get("protocol_sha256", "")
        panel, outcome = row.get("validation_panel", ""), row.get("outcome", "").lower()
        update = number(row, "critic_update")
        if (len(checkpoint) != 64 or len(protocol) != 64 or not panel
                or row.get("partition") != "WITHIN_FAMILY_HOLDOUT"
                or not row.get("scenario_instance_id") or not math.isfinite(update)
                or update < 0 or update != int(update)
                or outcome not in {"success", "collision", "timeout", "aborted"}):
            continue
        key = (checkpoint, protocol, panel, int(update))
        item = grouped.setdefault(key, {"checkpoint": checkpoint, "protocol": protocol,
                                        "panel": panel, "critic_update": int(update),
                                        "success": 0, "collision": 0, "timeout": 0, "aborted": 0})
        item[outcome] = int(item[outcome]) + 1
    return sorted(grouped.values(), key=lambda item: (int(item["critic_update"]), str(item["panel"])))


def finish(axis, x_label: str, y_label: str, legend: bool = False) -> None:
    axis.set_xlabel(x_label)
    axis.set_ylabel(y_label)
    axis.grid(alpha=0.2)
    if legend:
        axis.legend(loc="best", fontsize=8)


def missing(axis, text: str) -> None:
    axis.text(0.5, 0.5, text, transform=axis.transAxes, ha="center", va="center", alpha=0.7)


class TrainingObserver:
    def __init__(self, directory: Path, *, max_rows: int, window: int, family: str):
        self.directory = directory
        self.window = window
        self.family = family.casefold().strip()
        self.readers = {name: GrowingCsv(directory / filename, max_rows) for name, filename in FILES.items()}
        self.new_rows = 0
        self._actor_axis = None

    def poll(self) -> None:
        self.new_rows = sum(reader.poll() for reader in self.readers.values())

    def rows(self, name: str) -> list[dict[str, str]]:
        return list(self.readers[name].rows)

    def episode_rows(self) -> list[dict[str, str]]:
        rows = self.rows("episode")
        if self.family == "all":
            return rows
        return [row for row in rows if str(row.get("primary_family", row.get("category", ""))).casefold().strip() == self.family]

    def draw(self, figure, axes) -> None:
        flat = axes.flatten()
        if self._actor_axis is not None:
            self._actor_axis.remove()
            self._actor_axis = None
        for axis in flat:
            axis.clear()
        episodes = self.episode_rows()
        updates = self.rows("update")

        # 1: train outcomes; only checkpoint-bound evaluation is allowed to
        # replace this, and that optional producer is intentionally not inferred.
        axis = flat[0]
        axis.set_title(f"1 | Navigation outcomes (TRAIN) | {self.family}")
        complete = sorted((number(row, "episode"), str(row.get("outcome", "")).lower()) for row in episodes)
        complete = [(episode, outcome) for episode, outcome in complete if math.isfinite(episode) and outcome in {"success", "collision", "timeout"}]
        if complete:
            x_values = np.asarray([pair[0] for pair in complete])
            for outcome in ("success", "collision", "timeout"):
                rate = rolling(np.asarray([float(pair[1] == outcome) for pair in complete]), self.window, "mean") * 100.0
                axis.plot(x_values, rate, label=outcome)
            axis.set_ylim(0, 100)
        else:
            missing(axis, "WAITING FOR COMPLETED TRAIN EPISODES")
        finish(axis, "Completed training episode ID", "Rolling TRAIN outcome rate (%)", bool(complete))

        # 2: episode return distribution, not a step-reward curve.
        axis = flat[1]
        axis.set_title(f"2 | Training episode returns | {self.family}")
        values = xy(episodes, "episode", "return")
        if len(values):
            axis.fill_between(values[:, 0], rolling(values[:, 1], self.window, "p10"), rolling(values[:, 1], self.window, "p90"), alpha=0.22, label="p10–p90")
            axis.plot(values[:, 0], rolling(values[:, 1], self.window, "median"), label="median")
        else:
            missing(axis, "NO COMPLETE RETURN RECORDS")
        finish(axis, "Completed training episode ID", "Undiscounted return", bool(len(values)))

        # 3: optimizer statistics are update-indexed, never episode-indexed.
        axis = flat[2]
        axis.set_title("3 | TD3 critic losses & actor objective")
        plotted = False
        for field, label in (("critic1_loss", "Q1 Bellman MSE"), ("critic2_loss", "Q2 Bellman MSE")):
            values = xy(updates, "critic_update", field)
            if len(values):
                axis.plot(values[:, 0], rolling(values[:, 1], self.window, "median"), label=label)
                plotted = True
        actor = xy(updates, "critic_update", "actor_loss")
        if len(actor):
            self._actor_axis = axis.twinx()
            self._actor_axis.plot(actor[:, 0], rolling(actor[:, 1], self.window, "median"), "--", alpha=0.55, label="actor objective")
            self._actor_axis.set_ylabel("Actor loss (−mean Q1)", color="0.4")
        if not plotted:
            missing(axis, "WAITING FOR TD3 OPTIMIZER UPDATES")
        finish(axis, "Critic optimizer update ID", "Critic MSE (rolling median)", plotted)

        axis = flat[3]
        axis.set_title("4 | Q estimates vs target (CHANGING BATCH)")
        plotted = False
        for field, label in (("q1_mean", "Q1"), ("q2_mean", "Q2"), ("target_q_mean", "Bellman target")):
            values = xy(updates, "critic_update", field)
            if len(values):
                axis.plot(values[:, 0], rolling(values[:, 1], self.window, "median"), label=label)
                plotted = True
        if not plotted:
            missing(axis, "NO SOURCE Q VALUES")
        finish(axis, "Critic optimizer update ID", "Value estimates (return units)", plotted)

        # 5/6 deliberately accept only purpose-built telemetry files.
        axis = flat[4]
        axis.set_title("5 | ACTOR PRE-NOISE saturation (fixed bank)")
        probe = self.rows("probe")
        hashes = {row.get("probe_bank_hash", "") for row in probe if row.get("probe_bank_hash")}
        eps = {number(row, "saturation_epsilon") for row in probe if math.isfinite(number(row, "saturation_epsilon"))}
        if len(hashes) == 1 and len(eps) == 1:
            plotted = False
            for field, label in (("linear_saturation_fraction", "linear v"), ("angular_saturation_fraction", "angular ω")):
                values = xy(probe, "critic_update", field)
                if len(values) and np.all((0 <= values[:, 1]) & (values[:, 1] <= 1)):
                    axis.plot(values[:, 0], values[:, 1] * 100, label=label)
                    plotted = True
            if plotted:
                axis.set_ylim(0, 100)
        else:
            plotted = False
        if not plotted:
            missing(axis, "NOT_OBSERVABLE\nNeeds pre-noise outputs from one immutable fixed probe bank")
        finish(axis, "Critic optimizer update ID", "Fraction of fixed probes (%)", plotted)

        axis = flat[5]
        axis.set_title("6 | ACTUAL optimizer minibatch source")
        records = []
        for row in self.rows("mix"):
            update, batch, expert, free, online = (number(row, field) for field in ("critic_update", "batch_size", "expert_draws", "free_explore_draws", "online_training_draws"))
            if all(math.isfinite(value) for value in (update, batch, expert, free, online)) and batch > 0 and expert >= 0 and free >= 0 and online >= 0 and expert + free + online == batch:
                records.append((update, expert / batch, free / batch, online / batch))
        if records:
            data = np.asarray(sorted(records))
            axis.stackplot(data[:, 0], data[:, 1] * 100, data[:, 2] * 100, data[:, 3] * 100, labels=("EXPERT", "FREE_EXPLORE", "ONLINE_TRAINING"), alpha=0.78)
            axis.set_ylim(0, 100)
        else:
            missing(axis, "NOT_OBSERVABLE\nNeeds actual post-sampling source labels\n(not inventory or planned weights)")
        finish(axis, "Critic optimizer update ID", "Observed draw share (%)", bool(records))

        if len(flat) >= 8:
            axis = flat[6]
            axis.set_title("7 | CHECKPOINT-BOUND held-out validation")
            groups = validation_groups(self.rows("evaluation"))
            plotted = False
            series = sorted({(str(group["panel"]), str(group["protocol"])) for group in groups})
            for panel, protocol in series:
                for outcome, style in (("success", "-o"), ("collision", "--x")):
                    points = []
                    for group in groups:
                        total = sum(int(group[key]) for key in ("success", "collision", "timeout"))
                        if group["panel"] == panel and group["protocol"] == protocol and total:
                            points.append((int(group["critic_update"]), 100 * int(group[outcome]) / total))
                    if points:
                        data = np.asarray(sorted(points))
                        axis.plot(data[:, 0], data[:, 1], style,
                                  label=f"{panel} ({protocol[:8]}): {outcome}")
                        plotted = True
            if not plotted:
                missing(axis, "NOT YET EVALUATED\nRequires checkpoint-bound held-out results")
            axis.set_ylim(0, 100)
            finish(axis, "Checkpoint critic update", "Observed validation outcome rate (%)", plotted)

            axis = flat[7]
            axis.set_title("8 | Validation evidence")
            axis.axis("off")
            if groups:
                latest = groups[-1]
                text = (f"Panel: {latest['panel']}\nCheckpoint: {str(latest['checkpoint'])[:12]}\n"
                        f"Protocol: {str(latest['protocol'])[:12]}\n"
                        f"Success: {latest['success']}   Collision: {latest['collision']}\n"
                        f"Timeout: {latest['timeout']}   Aborted: {latest['aborted']}")
                axis.text(0.05, 0.9, text, transform=axis.transAxes, va="top")
            else:
                missing(axis, "No completed held-out validation evidence")

        malformed = sum(reader.bad_rows for reader in self.readers.values())
        figure.suptitle(
            f"TLD3 training observer | source: {self.directory}\n"
            f"Recorded complete episodes: {len(episodes)}   optimizer rows: {len(updates)}   "
            f"skipped malformed CSV lines: {malformed}   |   READ-ONLY, no live control",
            fontsize=10,
        )
        figure.tight_layout(rect=(0.0, 0.04, 1.0, 0.92))


def configure_backend(headless: bool, requested: str) -> str:
    import matplotlib
    if headless:
        matplotlib.use("Agg", force=True)
        return matplotlib.get_backend()
    errors = []
    for backend in (("TkAgg", "QtAgg") if requested == "auto" else (requested,)):
        try:
            matplotlib.use(backend, force=True)
            import matplotlib.pyplot as pyplot
            pyplot.switch_backend(backend)
            return matplotlib.get_backend()
        except Exception as error:
            errors.append(f"{backend}: {error}")
    raise RuntimeError("No desktop Matplotlib backend is available: " + "; ".join(errors))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("~/.ros/qbot2e_tld3/simulation_09"))
    parser.add_argument("--refresh-seconds", type=float, default=3.0)
    parser.add_argument("--window", type=int, default=30)
    parser.add_argument("--max-rows", type=int, default=3000)
    parser.add_argument("--family", default="all")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--save", type=Path)
    parser.add_argument("--gui-backend", choices=("auto", "TkAgg", "QtAgg"), default="auto")
    args = parser.parse_args(argv)
    if args.refresh_seconds <= 0 or args.window < 1 or args.max_rows < 1:
        raise SystemExit("refresh, window, and max-rows must be positive")
    if args.headless and (not args.once or args.save is None):
        raise SystemExit("--headless requires --once and --save")
    backend = configure_backend(args.headless, args.gui_backend)
    import matplotlib.pyplot as pyplot
    observer = TrainingObserver(args.data_dir.expanduser(), max_rows=args.max_rows, window=args.window, family=args.family)
    figure, axes = pyplot.subplots(4, 2, figsize=(15, 13))

    def refresh() -> None:
        observer.poll()
        observer.draw(figure, axes)
        if args.save:
            args.save.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(args.save, dpi=120)

    refresh()
    if args.once:
        pyplot.close(figure)
        return 0
    figure.canvas.manager.set_window_title("TLD3 Live Training Observer")
    status = figure.text(0.995, 0.001, "", ha="right", va="bottom", fontsize=8, alpha=0.7)
    from matplotlib.animation import FuncAnimation
    def tick(_):
        observer.poll()
        if observer.new_rows:
            observer.draw(figure, axes)
            figure.canvas.draw_idle()
        status.set_text(f"Live poll {datetime.now().astimezone():%H:%M:%S} | new rows: {observer.new_rows} | backend: {backend} | refresh: {args.refresh_seconds:g}s")
        return []
    animation = FuncAnimation(figure, tick, interval=int(args.refresh_seconds * 1000), cache_frame_data=False)
    figure._training_observer_animation = animation
    pyplot.show(block=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
