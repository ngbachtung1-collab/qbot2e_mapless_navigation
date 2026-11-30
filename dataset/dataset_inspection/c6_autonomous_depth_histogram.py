#!/usr/bin/env python3
"""Read-only exploratory depth histogram for exact C6 autonomous membership."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot_depth_inspection import decode_frame


EDGES_M = np.asarray([0.5, 1., 2., 3., 4., 5., 6.], dtype=np.float64)


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build(project_root: Path, inclusions: Path, output: Path,
          collection_phase: str = "AUTONOMOUS_EXPLORATION") -> dict:
    root = project_root.resolve()
    by_run: dict[str, dict] = {}
    for inclusion in _rows(inclusions):
        prior = by_run.get(inclusion["run_id"])
        if prior is None or inclusion["source_ledger_row_id"] < prior["source_ledger_row_id"]:
            by_run[inclusion["run_id"]] = inclusion
    per_frame_mass, all_counts = [], np.zeros(len(EDGES_M) - 1, dtype=np.int64)
    valid_pixels = invalid_pixels = below_pixels = above_pixels = 0
    used = []
    for run_id, inclusion in sorted(by_run.items()):
        level_a = _rows(root / inclusion["source_level_a_path"])
        row = next(item for item in level_a if item["ledger_row_id"] == inclusion["source_ledger_row_id"])
        frame_index = _rows((root / inclusion["source_level_a_path"]).parent.parent / "capture/depth_frames.jsonl")
        frame = next(item for item in frame_index if item["raw_depth_frame_id"] == row["raw_depth_frame_id_t"] and item["source_epoch_id"] == row["source_epoch_id"])
        depth = decode_frame(frame)
        valid = depth[np.isfinite(depth) & (depth > 0)]
        counts, _ = np.histogram(valid, bins=EDGES_M)
        in_range = int(counts.sum())
        all_counts += counts
        valid_pixels += int(valid.size)
        invalid_pixels += int(depth.size - valid.size)
        below_pixels += int((valid < EDGES_M[0]).sum())
        above_pixels += int((valid > EDGES_M[-1]).sum())
        if in_range:
            per_frame_mass.append(counts / in_range)
        used.append({"run_id": run_id, "scenario_instance_id": inclusion["scenario_instance_id"],
                     "raw_depth_frame_id": frame["raw_depth_frame_id"], "payload_sha256": frame["payload_sha256"]})
    frame_equal = np.mean(per_frame_mass, axis=0) if per_frame_mass else np.full(len(all_counts), np.nan)
    pooled = all_counts / all_counts.sum() if all_counts.sum() else np.full(len(all_counts), np.nan)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "depth_histogram_bins.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["phase_view_id", "scope", "weighting_policy", "bin_left_m", "bin_right_m", "raw_bin_count", "probability_mass", "pixel_pooled_mass", "n_source_runs", "n_source_frames", "n_valid_frames", "n_valid_pixels", "n_invalid_pixels", "n_below_range", "n_above_range"])
        writer.writeheader()
        for i, count in enumerate(all_counts):
            writer.writerow({"phase_view_id": "EXPLORATORY", "scope": collection_phase, "weighting_policy": "FRAME_EQUAL_RUN", "bin_left_m": EDGES_M[i], "bin_right_m": EDGES_M[i + 1], "raw_bin_count": int(count), "probability_mass": float(frame_equal[i]), "pixel_pooled_mass": float(pooled[i]), "n_source_runs": len(by_run), "n_source_frames": len(used), "n_valid_frames": len(per_frame_mass), "n_valid_pixels": valid_pixels, "n_invalid_pixels": invalid_pixels, "n_below_range": below_pixels, "n_above_range": above_pixels})
    centers = (EDGES_M[:-1] + EDGES_M[1:]) / 2
    plt.figure(figsize=(8, 4.5))
    plt.bar(centers, frame_equal, width=np.diff(EDGES_M) * .9, color="0.35", edgecolor="black")
    plt.xticks(EDGES_M); plt.xlabel("Physical depth (m)"); plt.ylabel("Frame-equal probability mass")
    plt.title(f"{collection_phase}: one exact current frame per run (n={len(used)})")
    plt.tight_layout(); plt.savefig(output / "depth_raw_EXPLORATORY_INVENTORY.png", dpi=150); plt.close()
    report = {"status": "PASS_REAL_PARTIAL_D8_HISTOGRAM", "phase_view_id": "EXPLORATORY", "collection_phase": collection_phase, "membership": f"EXACT_C6_{collection_phase}_FROZEN_INCLUSIONS", "selection": "ONE_EARLIEST_SELECTED_CURRENT_OBSERVATION_FRAME_PER_RUN", "user_approved_bin_edges_m": EDGES_M.tolist(), "n_source_runs": len(by_run), "n_source_frames": len(used), "n_valid_frames": len(per_frame_mass), "n_valid_pixels": valid_pixels, "n_invalid_pixels": invalid_pixels, "n_below_range": below_pixels, "n_above_range": above_pixels, "frame_equal_probability_mass": frame_equal.tolist(), "pixel_pooled_probability_mass": pooled.tolist(), "source_frames": used, "limits": ["This is a one-frame-per-run exploratory view, not all captured frames.", "No training, inference, free-roaming, behavior, or minibatch phase is represented."]}
    (output / "depth_histogram_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--inclusions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--collection-phase", default="AUTONOMOUS_EXPLORATION")
    args = parser.parse_args()
    print(json.dumps(build(args.project_root, args.inclusions, args.output, args.collection_phase), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
