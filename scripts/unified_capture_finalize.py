#!/usr/bin/env python3
"""Command-line entry point for dataset operations."""
import argparse
import json
from pathlib import Path
from core.dataset import finalize

def main() -> None:
    parser = argparse.ArgumentParser(description="Finalize exact Level-A/raw-depth links")
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(finalize(args.ledger, args.observations, args.out), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
