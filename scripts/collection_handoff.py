#!/usr/bin/env python3
"""Command-line entry point for dataset operations."""
import argparse
import json
from pathlib import Path
from core.dataset import build_handoff

def main() -> None:
    parser = argparse.ArgumentParser(description="Build verified C6 collection handoff indexes")
    parser.add_argument("--collection-root", type=Path, required=True)
    parser.add_argument("--depth-links", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build_handoff(collection_root=args.collection_root,
                                   depth_links_path=args.depth_links,
                                   output_directory=args.output), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
