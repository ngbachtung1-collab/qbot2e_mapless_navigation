#!/usr/bin/env python3
"""Command-line wrapper for exact unified transition/raw-depth linking."""
from __future__ import annotations
import argparse
from pathlib import Path
from unified_traceability import write_transition_links

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ledger", required=True, type=Path)
    parser.add_argument("--observations", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(f"linked_transitions={write_transition_links(args.ledger, args.observations, args.output)}")

if __name__ == "__main__":
    main()
