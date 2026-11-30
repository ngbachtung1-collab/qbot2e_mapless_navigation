#!/usr/bin/env python3
"""Validate and aggregate shared QBot trial and planner metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from core.metrics import aggregate_csv_files


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial_csv", type=Path)
    parser.add_argument("planner_timing_csv", type=Path)
    parser.add_argument("--output-json", type=Path)
    return parser.parse_args()


def main() -> None:
    arguments = _arguments()
    summary = aggregate_csv_files(
        arguments.trial_csv, arguments.planner_timing_csv
    )
    text = json.dumps(summary, indent=2, sort_keys=True)
    if arguments.output_json is not None:
        output = arguments.output_json.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    print(text)



if __name__ == "__main__":
    main()
