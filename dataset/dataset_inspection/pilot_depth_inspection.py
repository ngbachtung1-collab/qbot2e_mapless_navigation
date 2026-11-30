#!/usr/bin/env python3
"""Read-only D1B/D2/D8-C inspection of a bounded unified pilot capture."""

from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from typing import Any
import zlib
import numpy as np

from depth_render import render_raw_depth_gray

def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def decode_frame(record: dict[str, Any]) -> np.ndarray:
    encoding = record.get("encoding")
    endian = record.get("is_bigendian")
    if endian not in (0, 1):
        raise ValueError("BLOCKED_DEPTH_ENDIANNESS")
    if encoding == "32FC1":
        dtype, scale = np.dtype(">f4" if endian else "<f4"), 1.0
    elif encoding in {"16UC1", "MONO16"}:
        dtype, scale = np.dtype(">u2" if endian else "<u2"), 0.001
    else:
        raise ValueError("BLOCKED_DEPTH_ENCODING")
    payload_path = Path(record["payload_path"])
    stored = payload_path.read_bytes()
    stored_sha = record.get("stored_payload_sha256")
    if stored_sha is not None and hashlib.sha256(stored).hexdigest() != stored_sha:
        raise ValueError("DEPTH_STORED_PAYLOAD_HASH_MISMATCH")
    compression = str(record.get("payload_compression", "NONE")).upper()
    if compression == "NONE":
        payload = stored
    elif compression == "ZLIB":
        payload = zlib.decompress(stored)
    else:
        raise ValueError("BLOCKED_DEPTH_PAYLOAD_COMPRESSION")
    if hashlib.sha256(payload).hexdigest() != record.get("payload_sha256"):
        raise ValueError("DEPTH_PAYLOAD_HASH_MISMATCH")
    height, width, step = int(record["height"]), int(record["width"]), int(record["step_bytes"])
    row_bytes = width * dtype.itemsize
    if len(payload) != height * step or step < row_bytes:
        raise ValueError("DEPTH_PAYLOAD_SHAPE_OR_STRIDE_MISMATCH")
    result = np.empty((height, width), dtype=np.float32)
    for row in range(height):
        result[row] = np.frombuffer(payload[row * step:row * step + row_bytes], dtype=dtype, count=width) * scale
    return result

def inspect(*, ledger_path: Path, frames_path: Path, manifest_path: Path,
            output_directory: Path, vmin_m: float = 0.15, vmax_m: float = 6.0) -> dict[str, Any]:
    ledger, frames, manifest = _rows(ledger_path), _rows(frames_path), _rows(manifest_path)
    if len(ledger) != 1:
        raise ValueError("bounded pilot inspection requires exactly one transition")
    row = ledger[0]
    matches = [item for item in manifest if item.get("scenario_instance_id") == row.get("scenario_instance_id")]
    if len(matches) != 1 or matches[0].get("configuration_hash") != row.get("configuration_hash"):
        raise ValueError("SCENARIO_JOIN_FAILED")
    stamp = int(row["observation_t_source_stamp_ns"])
    epoch = str(row.get("source_epoch_id", "default"))
    candidates = [item for item in frames if int(item["sensor_timestamp_ns"]) == stamp
                  and str(item.get("source_epoch_id", "default")) == epoch]
    report = {
        "schema_version": "bounded-pilot-depth-inspection-1.0",
        "scenario_instance_id": row["scenario_instance_id"],
        "scenario_join_status": "APPROVED_MANIFEST_MATCH",
        "transition_count": 1,
        "matched_frame_count": len(candidates),
        "collection_quota_claimed": False,
    }
    if len(candidates) != 1:
        report.update(status="BLOCKED_EXACT_FRAME_JOIN")
        return report
    try:
        depth = decode_frame(candidates[0])
    except ValueError as exc:
        report.update(status=str(exc))
        return report
    output_directory.mkdir(parents=True, exist_ok=True)
    prefix = output_directory / candidates[0]["raw_depth_frame_id"]
    gray, mask = render_raw_depth_gray(depth, vmin_m, vmax_m, prefix)
    valid = np.isfinite(depth) & (depth > 0)
    report.update(status="PASS_REAL_BOUNDED_DEPTH_PREFLIGHT",
                  raw_depth_frame_id=candidates[0]["raw_depth_frame_id"],
                  grayscale_path=str(gray), invalid_mask_path=str(mask),
                  valid_pixel_count=int(valid.sum()), invalid_pixel_count=int((~valid).sum()),
                  grayscale_vmin_m=vmin_m, grayscale_vmax_m=vmax_m)
    return report

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = inspect(ledger_path=args.ledger, frames_path=args.frames,
                     manifest_path=args.manifest, output_directory=args.out)
    print(json.dumps(report, indent=2, sort_keys=True))
    raise SystemExit(0 if report["status"].startswith("PASS") else 2)

if __name__ == "__main__": main()
