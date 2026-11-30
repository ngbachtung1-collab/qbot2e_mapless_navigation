"""D9 numerical audit for raw-depth structures hidden by sector compression."""

from __future__ import annotations

from typing import Any

import numpy as np


def compare_compression_pair(
    raw_a_m: np.ndarray,
    raw_b_m: np.ndarray,
    sectors_a: np.ndarray,
    sectors_b: np.ndarray,
    *,
    sector_tolerance: float,
    raw_rmse_threshold_m: float,
) -> dict[str, Any]:
    if raw_a_m.shape != raw_b_m.shape or raw_a_m.ndim != 2:
        raise ValueError("raw frames must be equal-size two-dimensional arrays")
    if sectors_a.shape != sectors_b.shape or sectors_a.ndim != 1 or sectors_a.size == 0:
        raise ValueError("sector vectors must be equal-size nonempty vectors")
    if sector_tolerance < 0.0 or raw_rmse_threshold_m < 0.0:
        raise ValueError("thresholds must be nonnegative")
    raw_a = np.asarray(raw_a_m, dtype=np.float64)
    raw_b = np.asarray(raw_b_m, dtype=np.float64)
    valid = np.isfinite(raw_a) & np.isfinite(raw_b) & (raw_a > 0.0) & (raw_b > 0.0)
    if not valid.any():
        return {"status": "NOT_OBSERVABLE", "reason": "NO_SHARED_VALID_RAW_PIXELS"}
    raw_rmse = float(np.sqrt(np.mean(np.square(raw_a[valid] - raw_b[valid]))))
    sector_delta = np.abs(np.asarray(sectors_a, dtype=np.float64) - np.asarray(sectors_b, dtype=np.float64))
    if not np.isfinite(sector_delta).all():
        return {"status": "NOT_OBSERVABLE", "reason": "NONFINITE_SECTOR_VALUES"}
    sector_delta_max = float(np.max(sector_delta))
    return {
        "status": "PASS_SYNTHETIC",
        "raw_rmse_m": raw_rmse,
        "sector_delta_max": sector_delta_max,
        "compression_alias_candidate": sector_delta_max <= sector_tolerance and raw_rmse >= raw_rmse_threshold_m,
        "sufficiency_claim": False,
    }
