"""Compatibility exports for frozen source-aware replay."""

from core.replay_buffer import (
    BatchResult,
    ReplaySamplingError,
    SOURCE_ORDER,
    TRAIN_ONLY,
    SourceAwareReplay,
    largest_remainder_quotas,
)

__all__ = [
    "BatchResult", "ReplaySamplingError", "SOURCE_ORDER", "TRAIN_ONLY",
    "SourceAwareReplay", "largest_remainder_quotas",
]
