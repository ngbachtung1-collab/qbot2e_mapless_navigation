#!/usr/bin/env python3
"""Generate simulation_09 thesis-oriented graphs from CSV metrics."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import math
from pathlib import Path
from typing import Iterable

import numpy as np


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def f(row: dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        value = row.get(key, "")
        return default if value in (None, "") else float(value)
    except (TypeError, ValueError):
        return default


def i(row: dict[str, str], key: str, default: int = 0) -> int:
    return int(round(f(row, key, float(default))))


def rolling_mean(values: Iterable[float], window: int) -> np.ndarray:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        return array
    window = max(1, min(int(window), array.size))
    kernel = np.ones(window, dtype=np.float64) / float(window)
    valid = np.convolve(array, kernel, mode="valid")
    prefix = np.full(window - 1, np.nan, dtype=np.float64)
    return np.concatenate([prefix, valid])


def save_current(plt, output: Path) -> None:
    plt.tight_layout()
    plt.savefig(output, dpi=180, bbox_inches="tight")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        default="~/.ros/qbot2e_tld3/simulation_09",
        help="Directory containing simulation_09 CSV files.",
    )
    parser.add_argument("--rolling-window", type=int, default=50)
    parser.add_argument(
        "--trajectory-episode",
        default="last",
        help="Training episode id to draw, or 'last'.",
    )
    args = parser.parse_args()

    # Imported here so merely importing this module does not require a GUI stack.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.transforms import Affine2D

    data_dir = Path(args.data_dir).expanduser().resolve()
    plots_dir = data_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    episodes = read_csv(data_dir / "episode_metrics.csv")
    updates = read_csv(data_dir / "update_metrics.csv")
    trajectory = read_csv(data_dir / "trajectory.csv")
    evaluations = read_csv(data_dir / "evaluation_metrics.csv")

    if not episodes:
        raise SystemExit(f"No episode_metrics.csv rows found in {data_dir}")

    episode_ids = np.asarray([i(row, "episode") for row in episodes])
    returns = np.asarray([f(row, "return") for row in episodes])
    real_returns = np.asarray(
        [f(row, "real_return", f(row, "return")) for row in episodes]
    )
    steps = np.asarray([f(row, "steps") for row in episodes])
    progress = np.asarray([f(row, "goal_progress_m") for row in episodes])
    cmd_v = np.asarray([f(row, "mean_command_v_mps") for row in episodes])
    cmd_w = np.asarray([f(row, "mean_abs_command_omega_radps") for row in episodes])
    outcomes = [row.get("outcome", "") for row in episodes]
    success = np.asarray([1.0 if value == "success" else 0.0 for value in outcomes])
    collision = np.asarray([1.0 if value == "collision" else 0.0 for value in outcomes])
    timeout = np.asarray([1.0 if value == "timeout" else 0.0 for value in outcomes])

    window = max(1, int(args.rolling_window))

    plt.figure(figsize=(9, 5))
    plt.plot(episode_ids, returns, alpha=0.25, label="scaled training return")
    plt.plot(episode_ids, rolling_mean(returns, window), linewidth=2.0, label=f"scaled rolling mean ({window})")
    plt.plot(
        episode_ids,
        rolling_mean(real_returns, window),
        linewidth=2.0,
        label=f"real reward rolling mean ({window})",
    )
    plt.xlabel("Episode")
    plt.ylabel("Return")
    plt.title("Training return")
    plt.legend()
    plt.grid(True, alpha=0.25)
    save_current(plt, plots_dir / "01_training_return.png")

    plt.figure(figsize=(9, 5))
    plt.plot(episode_ids, 100.0 * rolling_mean(success, window), label="success")
    plt.plot(episode_ids, 100.0 * rolling_mean(collision, window), label="collision")
    plt.plot(episode_ids, 100.0 * rolling_mean(timeout, window), label="timeout")
    plt.xlabel("Episode")
    plt.ylabel("Rolling outcome rate (%)")
    plt.ylim(0, 100)
    plt.title(f"Rolling episode outcomes ({window}-episode window)")
    plt.legend()
    plt.grid(True, alpha=0.25)
    save_current(plt, plots_dir / "02_rolling_outcomes.png")

    grouped: dict[str, dict[str, int]] = defaultdict(lambda: {"episodes": 0, "success": 0, "collision": 0, "timeout": 0})
    for row in episodes:
        category = row.get("category", "unknown")
        grouped[category]["episodes"] += 1
        outcome = row.get("outcome", "")
        if outcome in grouped[category]:
            grouped[category][outcome] += 1
    categories = sorted(grouped)
    x = np.arange(len(categories), dtype=float)
    width = 0.26
    success_pct = [100.0 * grouped[c]["success"] / max(1, grouped[c]["episodes"]) for c in categories]
    collision_pct = [100.0 * grouped[c]["collision"] / max(1, grouped[c]["episodes"]) for c in categories]
    timeout_pct = [100.0 * grouped[c]["timeout"] / max(1, grouped[c]["episodes"]) for c in categories]
    plt.figure(figsize=(11, 5.5))
    plt.bar(x - width, success_pct, width=width, label="success")
    plt.bar(x, collision_pct, width=width, label="collision")
    plt.bar(x + width, timeout_pct, width=width, label="timeout")
    plt.xticks(x, categories, rotation=30, ha="right")
    plt.ylabel("Rate (%)")
    plt.ylim(0, 100)
    plt.title("Per-scenario training outcomes")
    plt.legend()
    plt.grid(True, axis="y", alpha=0.25)
    save_current(plt, plots_dir / "03_per_scenario_outcomes.png")

    plt.figure(figsize=(9, 5))
    plt.plot(episode_ids, steps, alpha=0.35, label="episode steps")
    plt.plot(episode_ids, rolling_mean(steps, window), linewidth=2.0, label=f"rolling mean ({window})")
    plt.xlabel("Episode")
    plt.ylabel("Environment steps")
    plt.title("Episode length")
    plt.legend()
    plt.grid(True, alpha=0.25)
    save_current(plt, plots_dir / "04_episode_length.png")

    if updates:
        env_steps = np.asarray([f(row, "global_environment_steps") for row in updates])
        lq1 = np.asarray([f(row, "critic1_loss", np.nan) for row in updates])
        lq2 = np.asarray([f(row, "critic2_loss", np.nan) for row in updates])
        actor_x = []
        actor_loss = []
        actor_policy_loss = []
        actor_saturation_loss = []
        action_saturation_fraction = []
        for row in updates:
            text = row.get("actor_loss", "")
            if text not in (None, ""):
                actor_x.append(f(row, "global_environment_steps"))
                actor_loss.append(float(text))
                actor_policy_loss.append(f(row, "actor_policy_loss", np.nan))
                actor_saturation_loss.append(f(row, "actor_saturation_loss", np.nan))
                action_saturation_fraction.append(
                    f(row, "action_saturation_fraction", np.nan)
                )
        # Optimizer minibatches intentionally mix scenario categories. Their
        # losses are retained in update_metrics.csv but are not plotted here;
        # scenario-pure losses are plotted below from scenarios/<category>/loss.csv.

        q1 = np.asarray([f(row, "q1_mean", np.nan) for row in updates])
        q2 = np.asarray([f(row, "q2_mean", np.nan) for row in updates])
        target = np.asarray([f(row, "target_q_mean", np.nan) for row in updates])
        plt.figure(figsize=(9, 5))
        plt.plot(env_steps, q1, label="Q1 mean")
        plt.plot(env_steps, q2, label="Q2 mean")
        plt.plot(env_steps, target, label="Bellman target mean")
        plt.xlabel("Environment step")
        plt.ylabel("Q value")
        plt.title("Critic prediction and Bellman target")
        plt.legend()
        plt.grid(True, alpha=0.25)
        save_current(plt, plots_dir / "07_q_values.png")

        if actor_x:
            fig, actor_axis = plt.subplots(figsize=(9, 5))
            actor_axis.plot(actor_x, actor_loss, label="total actor loss")
            actor_axis.plot(actor_x, actor_policy_loss, label="policy loss")
            actor_axis.plot(
                actor_x, actor_saturation_loss, label="saturation penalty loss"
            )
            actor_axis.set_xlabel("Environment step")
            actor_axis.set_ylabel("Actor loss")
            saturation_axis = actor_axis.twinx()
            saturation_axis.plot(
                actor_x,
                action_saturation_fraction,
                color="tab:red",
                alpha=0.55,
                label="saturated action fraction",
            )
            saturation_axis.set_ylabel("Saturated action fraction")
            saturation_axis.set_ylim(0.0, 1.0)
            handles1, labels1 = actor_axis.get_legend_handles_labels()
            handles2, labels2 = saturation_axis.get_legend_handles_labels()
            actor_axis.legend(handles1 + handles2, labels1 + labels2, loc="best")
            actor_axis.grid(True, alpha=0.25)
            actor_axis.set_title("Actor objective and output saturation")
            fig.tight_layout()
            fig.savefig(
                plots_dir / "05_actor_saturation.png", dpi=180, bbox_inches="tight"
            )
            plt.close(fig)

    # Scenario-pure diagnostic losses. These are intentionally NOT the mixed
    # optimizer minibatch losses: each file is computed from a category-only
    # replay batch so weak scenario families can be inspected independently.
    scenario_root = data_dir / "scenarios"
    if scenario_root.exists():
        for category_dir in sorted(path for path in scenario_root.iterdir() if path.is_dir()):
            loss_rows = read_csv(category_dir / "loss.csv")
            if not loss_rows:
                continue
            category_plots = plots_dir / "scenarios" / category_dir.name
            category_plots.mkdir(parents=True, exist_ok=True)
            sx = np.asarray([f(row, "global_environment_steps") for row in loss_rows])
            q1_loss = np.asarray([f(row, "critic1_loss", np.nan) for row in loss_rows])
            q2_loss = np.asarray([f(row, "critic2_loss", np.nan) for row in loss_rows])
            plt.figure(figsize=(9, 5))
            plt.plot(sx, q1_loss, label="critic 1 diagnostic loss")
            plt.plot(sx, q2_loss, label="critic 2 diagnostic loss")
            plt.xlabel("Environment step")
            plt.ylabel("MSE loss")
            plt.title(f"{category_dir.name}: critic diagnostic loss")
            plt.legend()
            plt.grid(True, alpha=0.25)
            save_current(plt, category_plots / "critic_loss.png")

            actor_rows = [row for row in loss_rows if row.get("actor_loss", "") not in ("", None)]
            if actor_rows:
                ax = np.asarray([f(row, "global_environment_steps") for row in actor_rows])
                al = np.asarray([f(row, "actor_loss", np.nan) for row in actor_rows])
                plt.figure(figsize=(9, 5))
                plt.plot(ax, al)
                plt.xlabel("Environment step")
                plt.ylabel("Actor loss")
                plt.title(f"{category_dir.name}: actor diagnostic loss")
                plt.grid(True, alpha=0.25)
                save_current(plt, category_plots / "actor_loss.png")

    plt.figure(figsize=(9, 5))
    plt.plot(episode_ids, rolling_mean(progress, window), label="goal progress (m)")
    plt.plot(episode_ids, rolling_mean(cmd_v, window), label="mean commanded v (m/s)")
    plt.plot(episode_ids, rolling_mean(cmd_w, window), label="mean |commanded omega| (rad/s)")
    plt.xlabel("Episode")
    plt.ylabel("Rolling value")
    plt.title("Progress and motion diagnostics")
    plt.legend()
    plt.grid(True, alpha=0.25)
    save_current(plt, plots_dir / "08_progress_motion.png")

    if trajectory:
        available = sorted({i(row, "episode") for row in trajectory})
        if args.trajectory_episode == "last":
            selected_episode = available[-1]
        else:
            selected_episode = int(args.trajectory_episode)
        rows = [row for row in trajectory if i(row, "episode") == selected_episode]
        if rows:
            xs = [f(row, "x_m", np.nan) for row in rows]
            ys = [f(row, "y_m", np.nan) for row in rows]
            episode_row = next((row for row in episodes if i(row, "episode") == selected_episode), None)
            fig, ax = plt.subplots(figsize=(7, 7))
            ax.plot(xs, ys, marker=".", markersize=2, label="robot trajectory")
            if episode_row is not None:
                gx, gy = f(episode_row, "goal_x"), f(episode_row, "goal_y")
                ax.scatter([gx], [gy], marker="*", s=160, label="goal")
                for obstacle_index in (1, 2, 3):
                    ox = f(episode_row, f"obstacle_{obstacle_index}_x")
                    oy = f(episode_row, f"obstacle_{obstacle_index}_y")
                    yaw = f(episode_row, f"obstacle_{obstacle_index}_yaw")
                    rect = Rectangle((-0.5, -0.2), 1.0, 0.4, alpha=0.30)
                    transform = Affine2D().rotate(yaw).translate(ox, oy) + ax.transData
                    rect.set_transform(transform)
                    ax.add_patch(rect)
            ax.set_xlim(-2.6, 2.6)
            ax.set_ylim(-2.6, 2.6)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel("x (m)")
            ax.set_ylabel("y (m)")
            ax.set_title(f"Training trajectory - episode {selected_episode}")
            ax.legend()
            ax.grid(True, alpha=0.25)
            fig.tight_layout()
            fig.savefig(plots_dir / "09_training_trajectory.png", dpi=180, bbox_inches="tight")
            plt.close(fig)

    if evaluations:
        eval_group: dict[str, dict[str, int]] = defaultdict(lambda: {"episodes": 0, "success": 0, "collision": 0, "timeout": 0})
        for row in evaluations:
            key = row.get("scenario_id", "unknown")
            eval_group[key]["episodes"] += 1
            outcome = row.get("outcome", "")
            if outcome in eval_group[key]:
                eval_group[key][outcome] += 1
        names = sorted(eval_group)
        rates = [100.0 * eval_group[name]["success"] / max(1, eval_group[name]["episodes"]) for name in names]
        plt.figure(figsize=(9, 5))
        plt.bar(np.arange(len(names)), rates)
        plt.xticks(np.arange(len(names)), names, rotation=25, ha="right")
        plt.ylabel("Held-out success rate (%)")
        plt.ylim(0, 100)
        plt.title("Held-out deterministic evaluation")
        plt.grid(True, axis="y", alpha=0.25)
        save_current(plt, plots_dir / "10_held_out_success.png")

    latest_step = i(episodes[-1], "global_environment_steps")
    overall_success = 100.0 * float(np.mean(success))
    overall_collision = 100.0 * float(np.mean(collision))
    overall_timeout = 100.0 * float(np.mean(timeout))
    rolling_success = rolling_mean(success, window)
    latest_rolling_success = 100.0 * next((value for value in rolling_success[::-1] if math.isfinite(value)), float(np.mean(success)))

    lines = [
        "SIMULATION_09 ANALYSIS SUMMARY",
        f"episodes={len(episodes)}",
        f"latest_environment_step={latest_step}",
        f"mean_scaled_training_return={float(np.mean(returns)):.6f}",
        f"mean_real_return={float(np.mean(real_returns)):.6f}",
        f"overall_success_rate={overall_success:.2f}%",
        f"overall_collision_rate={overall_collision:.2f}%",
        f"overall_timeout_rate={overall_timeout:.2f}%",
        f"latest_rolling_success_rate_window_{window}={latest_rolling_success:.2f}%",
        "",
        "PER-SCENARIO TRAINING",
    ]
    for category in categories:
        row = grouped[category]
        denominator = max(1, row["episodes"])
        lines.append(
            f"{category}: episodes={row['episodes']}, success={100*row['success']/denominator:.2f}%, "
            f"collision={100*row['collision']/denominator:.2f}%, timeout={100*row['timeout']/denominator:.2f}%"
        )
    if evaluations:
        lines.extend(["", "HELD-OUT EVALUATION"])
        for name in sorted(eval_group):
            row = eval_group[name]
            denominator = max(1, row["episodes"])
            lines.append(
                f"{name}: episodes={row['episodes']}, success={100*row['success']/denominator:.2f}%, "
                f"collision={100*row['collision']/denominator:.2f}%, timeout={100*row['timeout']/denominator:.2f}%"
            )
    summary_path = data_dir / "analysis_summary.txt"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[simulation_09][analysis][PASS] plots={plots_dir}")
    print(f"[simulation_09][analysis][summary] {summary_path}")


if __name__ == "__main__":
    main()
