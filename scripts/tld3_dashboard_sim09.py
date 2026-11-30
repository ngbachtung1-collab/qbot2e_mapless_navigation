#!/usr/bin/env python3
"""Live interactive Simulation 09 diagnostics dashboard.

Reads only CSV files already produced by the trainer/evaluator. It never touches
ROS, Gazebo, replay, checkpoints, or network parameters.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    except (OSError, csv.Error):
        return []


def number(row: dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        value = row.get(key, "")
        return default if value in (None, "") else float(value)
    except (TypeError, ValueError):
        return default


def available_categories(root: Path) -> list[str]:
    scenario_root = root / "scenarios"
    if not scenario_root.exists():
        return []
    return sorted(path.name for path in scenario_root.iterdir() if path.is_dir())


def empty_figure(go, title: str, text: str):
    fig = go.Figure()
    fig.update_layout(title=title, annotations=[dict(text=text, x=0.5, y=0.5, showarrow=False)])
    return fig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="~/.ros/qbot2e_tld3/simulation_09")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--refresh-ms", type=int, default=2000)
    args = parser.parse_args()

    try:
        from dash import Dash, Input, Output, dcc, html
        import plotly.graph_objects as go
    except ImportError as error:
        raise SystemExit(
            "Dashboard dependencies are missing. Create a small venv and install: "
            "python3 -m venv ~/.venvs/qbot2e_dashboard && "
            "source ~/.venvs/qbot2e_dashboard/bin/activate && pip install dash plotly"
        ) from error

    data_dir = Path(args.data_dir).expanduser().resolve()
    app = Dash(__name__)
    graph_config = {
        "displaylogo": False,
        "scrollZoom": True,
        "responsive": True,
        "modeBarButtonsToAdd": ["drawline", "eraseshape"],
    }

    app.layout = html.Div(
        [
            html.H2("Simulation 09 — scenario diagnostics"),
            html.Div(
                [
                    html.Div(
                        [html.Label("Scenario category"), dcc.Dropdown(id="category", clearable=False)],
                        style={"minWidth": "280px", "flex": "2"},
                    ),
                    html.Div(
                        [
                            html.Label("Loss y-scale"),
                            dcc.RadioItems(
                                id="loss-scale",
                                options=[{"label": "Linear", "value": "linear"}, {"label": "Log", "value": "log"}],
                                value="linear",
                                inline=True,
                            ),
                        ],
                        style={"minWidth": "220px", "flex": "1"},
                    ),
                    html.Div(id="status", style={"minWidth": "360px", "flex": "3"}),
                ],
                style={"display": "flex", "gap": "20px", "alignItems": "end", "flexWrap": "wrap"},
            ),
            dcc.Graph(id="loss-graph", config=graph_config),
            dcc.Graph(id="actor-loss-graph", config=graph_config),
            dcc.Graph(id="episode-graph", config=graph_config),
            dcc.Graph(id="trajectory-graph", config=graph_config),
            dcc.Graph(id="evaluation-graph", config=graph_config),
            dcc.Interval(id="refresh", interval=max(250, args.refresh_ms), n_intervals=0),
        ],
        style={"maxWidth": "1500px", "margin": "0 auto", "padding": "16px"},
    )

    @app.callback(
        Output("category", "options"),
        Output("category", "value"),
        Input("refresh", "n_intervals"),
        Input("category", "value"),
    )
    def refresh_categories(_tick: int, selected: str | None):
        categories = available_categories(data_dir)
        options = [{"label": value, "value": value} for value in categories]
        if selected in categories:
            return options, selected
        return options, (categories[0] if categories else None)

    @app.callback(
        Output("loss-graph", "figure"),
        Output("actor-loss-graph", "figure"),
        Output("episode-graph", "figure"),
        Output("trajectory-graph", "figure"),
        Output("evaluation-graph", "figure"),
        Output("status", "children"),
        Input("refresh", "n_intervals"),
        Input("category", "value"),
        Input("loss-scale", "value"),
    )
    def refresh_figures(_tick: int, category: str | None, loss_scale: str):
        if not category:
            blank = empty_figure(go, "Waiting for scenario logs", "No scenario directory exists yet.")
            return blank, blank, blank, blank, blank, f"Data directory: {data_dir}"

        folder = data_dir / "scenarios" / category
        loss_rows = read_csv(folder / "loss.csv")
        episode_rows = read_csv(folder / "episodes.csv")
        trajectory_rows = read_csv(folder / "trajectory.csv")
        eval_rows = read_csv(folder / "evaluation.csv")

        # Scenario-pure diagnostic loss.
        if loss_rows:
            x = [number(row, "global_environment_steps") for row in loss_rows]
            loss_fig = go.Figure()
            loss_fig.add_trace(go.Scatter(x=x, y=[number(row, "critic1_loss") for row in loss_rows], mode="lines", name="Critic 1"))
            loss_fig.add_trace(go.Scatter(x=x, y=[number(row, "critic2_loss") for row in loss_rows], mode="lines", name="Critic 2"))
            loss_fig.update_layout(
                title=f"{category}: scenario-pure critic diagnostic loss",
                xaxis_title="Environment step",
                yaxis_title="Loss",
                yaxis_type=loss_scale,
                uirevision=f"{category}-loss",
                hovermode="x unified",
            )
            loss_fig.update_xaxes(rangeslider_visible=True)
            actor_fig = go.Figure()
            actor_fig.add_trace(go.Scatter(
                x=x,
                y=[number(row, "actor_loss") for row in loss_rows],
                mode="lines",
                name="Actor",
            ))
            actor_fig.update_layout(
                title=f"{category}: scenario-pure actor diagnostic loss",
                xaxis_title="Environment step",
                yaxis_title="Actor loss",
                uirevision=f"{category}-actor-loss",
                hovermode="x unified",
            )
            actor_fig.update_xaxes(rangeslider_visible=True)
        else:
            loss_fig = empty_figure(go, f"{category}: critic loss", "Not enough category-pure H-windows yet.")
            actor_fig = empty_figure(go, f"{category}: actor loss", "Not enough category-pure H-windows yet.")

        # Episode-level behavior.
        if episode_rows:
            ex = [number(row, "episode") for row in episode_rows]
            episode_fig = go.Figure()
            episode_fig.add_trace(go.Scatter(x=ex, y=[number(row, "return") for row in episode_rows], mode="lines+markers", name="Return"))
            if any(row.get("real_return", "") not in (None, "") for row in episode_rows):
                episode_fig.add_trace(go.Scatter(x=ex, y=[number(row, "real_return") for row in episode_rows], mode="lines+markers", name="Real return"))
            episode_fig.add_trace(go.Scatter(x=ex, y=[number(row, "final_goal_distance_m") for row in episode_rows], mode="lines+markers", name="Final goal distance (m)", yaxis="y2"))
            episode_fig.update_layout(
                title=f"{category}: episode return and final goal distance",
                xaxis_title="Episode",
                yaxis=dict(title="Return"),
                yaxis2=dict(title="Final distance (m)", overlaying="y", side="right"),
                uirevision=f"{category}-episode",
                hovermode="x unified",
            )
            episode_fig.update_xaxes(rangeslider_visible=True)
        else:
            episode_fig = empty_figure(go, f"{category}: episodes", "No completed episode in this category yet.")

        # Latest trajectory from this category.
        if trajectory_rows:
            latest_episode = max(int(number(row, "episode")) for row in trajectory_rows)
            rows = [row for row in trajectory_rows if int(number(row, "episode")) == latest_episode]
            trajectory_fig = go.Figure()
            trajectory_fig.add_trace(go.Scatter(x=[number(row, "x_m") for row in rows], y=[number(row, "y_m") for row in rows], mode="lines+markers", name=f"Episode {latest_episode}"))
            if rows:
                trajectory_fig.add_trace(go.Scatter(x=[number(rows[-1], "goal_x")], y=[number(rows[-1], "goal_y")], mode="markers", marker={"size": 14, "symbol": "star"}, name="Goal"))
            trajectory_fig.update_layout(
                title=f"{category}: latest trajectory",
                xaxis_title="x (m)", yaxis_title="y (m)",
                uirevision=f"{category}-trajectory",
            )
            trajectory_fig.update_yaxes(scaleanchor="x", scaleratio=1)
        else:
            trajectory_fig = empty_figure(go, f"{category}: trajectory", "No trajectory rows yet.")

        # Held-out evaluation for this category.
        if eval_rows:
            names = [f"{row.get('scenario_id','')} / r{row.get('repetition','')}" for row in eval_rows]
            outcomes = [row.get("outcome", "") for row in eval_rows]
            score = [1 if value == "success" else 0 for value in outcomes]
            evaluation_fig = go.Figure(go.Bar(x=names, y=score, text=outcomes))
            evaluation_fig.update_layout(
                title=f"{category}: held-out evaluation outcomes",
                xaxis_title="Case / repetition", yaxis_title="Success (1/0)",
                yaxis_range=[0, 1.1], uirevision=f"{category}-eval",
            )
        else:
            evaluation_fig = empty_figure(go, f"{category}: evaluation", "No held-out evaluation rows yet.")

        status = (
            f"Auto-refresh {args.refresh_ms/1000:.1f}s | "
            f"loss rows={len(loss_rows)} | episodes={len(episode_rows)} | "
            f"trajectory rows={len(trajectory_rows)} | eval rows={len(eval_rows)}"
        )
        return loss_fig, actor_fig, episode_fig, trajectory_fig, evaluation_fig, status

    print(f"[DASHBOARD] Reading {data_dir}")
    print(f"[DASHBOARD] Open http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
