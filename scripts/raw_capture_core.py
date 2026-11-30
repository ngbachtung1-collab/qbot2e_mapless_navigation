"""Immutable raw-depth/observation capture primitives for Sim09."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any
import zlib


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def frame_id(stamp_ns: int, payload: bytes, source_epoch_id: str = "default") -> str:
    prefix = "depth" if source_epoch_id == "default" else f"depth-{source_epoch_id}"
    return f"{prefix}-{stamp_ns}-{sha256(payload)[:16]}"


def read_depth_payload(record: dict[str, Any]) -> bytes:
    """Return and verify the original sensor bytes from old or compressed stores."""
    path = Path(str(record.get("payload_path", ""))).expanduser().resolve()
    stored = path.read_bytes()
    stored_digest = record.get("stored_payload_sha256")
    if stored_digest is not None and sha256(stored) != stored_digest:
        raise ValueError("stored raw-depth payload hash mismatch")
    compression = str(record.get("payload_compression", "NONE")).upper()
    if compression == "NONE":
        payload = stored
    elif compression == "ZLIB":
        payload = zlib.decompress(stored)
    else:
        raise ValueError(f"unsupported raw-depth payload compression: {compression}")
    if sha256(payload) != record.get("payload_sha256"):
        raise ValueError("raw-depth payload hash mismatch")
    expected = record.get("payload_uncompressed_bytes")
    if expected is not None and len(payload) != int(expected):
        raise ValueError("raw-depth uncompressed byte count mismatch")
    return payload


class JsonlSink:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, row: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            handle.flush()


class RawDepthStore:
    """Persist original frame payloads and bind observations by exact source time."""

    def __init__(self, root: Path) -> None:
        self.root = root.expanduser().resolve()
        self.frames_dir = self.root / "raw_depth"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.frames = JsonlSink(self.root / "depth_frames.jsonl")
        self.observations = JsonlSink(self.root / "observations.jsonl")
        self._by_stamp_ns: dict[tuple[str, int], str] = {}
        self._pending_observations: dict[tuple[str, int], list[dict[str, Any]]] = {}

    def add_frame(self, *, stamp_ns: int, encoding: str, height: int, width: int,
                  step_bytes: int, frame_id_text: str, payload: bytes,
                  source_epoch_id: str = "default",
                  is_bigendian: int | None = None) -> dict[str, Any]:
        if stamp_ns < 0 or not encoding or height <= 0 or width <= 0 or step_bytes <= 0:
            raise ValueError("invalid raw depth metadata")
        if not isinstance(source_epoch_id, str) or not source_epoch_id or not source_epoch_id.replace("_", "").replace("-", "").isalnum():
            raise ValueError("source_epoch_id must be a safe nonempty identifier")
        key = (source_epoch_id, stamp_ns)
        payload_digest = sha256(payload)
        identifier = frame_id(stamp_ns, payload, source_epoch_id)
        existing = self._by_stamp_ns.get(key)
        if existing is not None and existing != identifier:
            raise ValueError(
                f"ambiguous raw depth payloads share source timestamp {stamp_ns}"
            )
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        # Frames retain timestamp-specific identities, while identical immutable
        # byte payloads share one content-addressed file.  This avoids blocking
        # the sensor callback by rewriting an unchanged 1.2 MB image at 30 Hz.
        compressed = zlib.compress(payload, level=1)
        destination = self.frames_dir / f"payload-{payload_digest}.bin.zlib"
        if not destination.exists():
            temporary = destination.with_suffix(".part")
            temporary.write_bytes(compressed)
            os.replace(temporary, destination)
        record = {
            "raw_depth_frame_id": identifier,
            "sensor_timestamp_ns": stamp_ns,
            "source_epoch_id": source_epoch_id,
            "clock_domain": "ROS_HEADER",
            "encoding": encoding,
            "height": height,
            "width": width,
            "step_bytes": step_bytes,
            "is_bigendian": is_bigendian,
            "frame_id": frame_id_text,
            "payload_sha256": payload_digest,
            "payload_compression": "ZLIB",
            "payload_uncompressed_bytes": len(payload),
            "stored_payload_sha256": sha256(compressed),
            "stored_payload_bytes": len(compressed),
            "payload_path": str(destination),
        }
        self.frames.append(record)
        self._by_stamp_ns[key] = identifier
        for pending in self._pending_observations.pop(key, []):
            pending["raw_depth_frame_id"] = identifier
            pending["depth_binding_status"] = "MATCHED_EXACT_SOURCE_TIMESTAMP"
            self.observations.append(pending)
        return record

    def add_observation(self, *, stamp_ns: int, vector: list[float], frame_id_text: str,
                        source_epoch_id: str = "default") -> dict[str, Any]:
        if len(vector) != 22:
            raise ValueError("expected exact 22-element observation")
        key = (source_epoch_id, stamp_ns)
        depth_id = self._by_stamp_ns.get(key)
        record = {
            "observation_source_timestamp_ns": stamp_ns,
            "clock_domain": "ROS_HEADER",
            "source_epoch_id": source_epoch_id,
            "observation_frame_id": frame_id_text,
            "vector": vector,
            "raw_depth_frame_id": depth_id,
            "depth_binding_status": "MATCHED_EXACT_SOURCE_TIMESTAMP" if depth_id else "PENDING_EXACT_SOURCE_TIMESTAMP",
        }
        if depth_id:
            self.observations.append(record)
        else:
            self._pending_observations.setdefault(key, []).append(record)
        return record

    def flush_unmatched(self) -> int:
        """Persist unresolved records at shutdown without inventing a depth link."""
        count = 0
        for pending in self._pending_observations.values():
            for record in pending:
                record["depth_binding_status"] = "UNMATCHED_EXACT_SOURCE_TIMESTAMP"
                self.observations.append(record)
                count += 1
        self._pending_observations.clear()
        return count
