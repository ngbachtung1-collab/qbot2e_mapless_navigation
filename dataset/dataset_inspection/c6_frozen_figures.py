#!/usr/bin/env python3
"""Read-only figures for exact C6 frozen-bank memberships."""
from __future__ import annotations

import argparse
import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("c6inspect", HERE / "c6_autonomous_inspection.py")
c6inspect = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(c6inspect)
from pilot_depth_inspection import decode_frame


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _depth_frame(root: Path, row: dict) -> np.ndarray:
    source = root / row["source_level_a_path"]
    ledger = {x["ledger_row_id"]: x for x in _read(source)}
    selected = ledger[row["source_ledger_row_id"]]
    frames = _read(source.parent.parent / "capture/depth_frames.jsonl")
    frame = next(x for x in frames if x["raw_depth_frame_id"] == selected["raw_depth_frame_id_t"]
                 and x["source_epoch_id"] == selected["source_epoch_id"])
    return decode_frame(frame)


def render_phase(root: Path, inclusions: Path, phase: str, output: Path,
                 derived_rewards: dict[tuple[str, str], dict] | None = None) -> dict:
    entries = _read(inclusions)
    rows = c6inspect._source_rows(root, entries)
    if {x.get("collection_phase") for x in rows} != {phase}:
        raise ValueError(f"phase mismatch for {phase}")
    output.mkdir(parents=True, exist_ok=True)
    # One source-selected frame is representative evidence, not a pooled image.
    entry = min(entries, key=lambda x: (x["run_id"], x["source_ledger_row_id"]))
    image = _depth_frame(root, entry)
    valid = np.isfinite(image) & (image > 0)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(np.ma.masked_where(~valid, image), cmap="gray", vmin=0.15, vmax=6.0,
                   interpolation="nearest", origin="upper", aspect="equal")
    axes[0].set_title(f"{phase} raw depth (m)"); axes[0].axis("off")
    axes[1].imshow(~valid, cmap="gray", vmin=0, vmax=1, interpolation="nearest", origin="upper")
    axes[1].set_title("Invalid-depth mask (white=invalid)"); axes[1].axis("off")
    fig.tight_layout(); fig.savefig(output / f"{phase}_representative_depth.png", dpi=150); plt.close(fig)
    if derived_rewards is None:
        rewards = [float(x["reward_total"]) for x in rows if isinstance(x.get("reward_total"), (int, float))]
        reward_version = "SOURCE_LEVEL_A"
    else:
        rewards = []
        for x in entries:
            label = derived_rewards.get((x["source_level_a_path"], x["source_ledger_row_id"]))
            if label is None:
                raise ValueError(f"missing derived reward for {x['source_ledger_row_id']}")
            rewards.append(float(label["new_training_reward"]))
        reward_version = "SIMPLE_STATIC_V1"
    terminals = Counter(str(x.get("terminal_reason", "UNKNOWN")) for x in rows)
    plt.figure(figsize=(7, 4)); plt.hist(rewards, bins=40, color="0.35", edgecolor="black")
    plt.title(f"{phase} transition rewards ({reward_version})"); plt.xlabel("Reward"); plt.ylabel("Transition count")
    plt.tight_layout(); plt.savefig(output / f"{phase}_reward_histogram.png", dpi=150); plt.close()
    labels, values = zip(*sorted(terminals.items()))
    plt.figure(figsize=(6, 4)); plt.bar(labels, values, color="0.35", edgecolor="black")
    plt.title(f"{phase} terminal reasons"); plt.ylabel("Transition count")
    plt.tight_layout(); plt.savefig(output / f"{phase}_terminal_reasons.png", dpi=150); plt.close()
    return {"phase": phase, "transitions": len(rows), "representative_run_id": entry["run_id"],
            "representative_scenario_instance_id": entry["scenario_instance_id"]}


def autonomous_actions(root: Path, inclusions: Path, output: Path) -> int:
    entries = _read(inclusions); rows = c6inspect._source_rows(root, entries)
    grouped: dict[str, list[list[float]]] = defaultdict(list)
    for row in rows:
        proposal = row.get("actor_pre_noise_proposal")
        if isinstance(proposal, list) and len(proposal) == 2:
            grouped[str(row["scenario_instance_id"])].append([float(proposal[0]), float(proposal[1])])
    output.mkdir(parents=True, exist_ok=True)
    for scenario, values in grouped.items():
        data = np.asarray(values); plt.figure(figsize=(4, 4))
        plt.scatter(data[:, 0], data[:, 1], s=8, alpha=.45, color="0.2")
        plt.xlabel("Proposed normalized v"); plt.ylabel("Proposed normalized ω")
        plt.title(f"Autonomous actor proposals: {scenario}"); plt.grid(alpha=.2); plt.tight_layout()
        plt.savefig(output / f"{scenario}.png", dpi=130); plt.close()
    return len(grouped)


def main() -> None:
    p = argparse.ArgumentParser(); p.add_argument("--project-root", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--expert", type=Path, required=True); p.add_argument("--autonomous", type=Path, required=True); a=p.parse_args()
    root=a.project_root.resolve(); out=a.out.resolve()
    derived_path = root / "dataset/reward_relabeling/c6_simple_static_v1/reward_relabel.jsonl"
    derived = {
        (item["source_level_a_path"], item["source_ledger_row_id"]): item
        for item in _read(derived_path)
    }
    report={"expert":render_phase(root,a.expert,"EXPERT_KEYBOARD",out/"expert",derived),"autonomous":render_phase(root,a.autonomous,"AUTONOMOUS_EXPLORATION",out/"autonomous",derived)}
    report["reward_version"] = "SIMPLE_STATIC_V1"
    report["autonomous_actor_scenario_plot_count"]=autonomous_actions(root,a.autonomous,out/"autonomous_actor_by_scenario")
    report["blocked"]=["pose-based behavior storyboards: trajectory pose not recorded","inference/free-roaming figures: no frozen-policy rollout"]
    (out/"figure_manifest.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(json.dumps(report,indent=2,sort_keys=True))

if __name__ == "__main__": main()
