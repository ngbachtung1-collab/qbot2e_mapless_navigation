"""D8 grayscale rendering utilities for source-backed raw depth arrays."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def depth_to_gray(depth_m: np.ndarray, vmin_m: float, vmax_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Map physical depth to fixed grayscale intensity and return invalid mask.

    Near values are black and far values are white. Invalid values are excluded
    from the image and must be presented using the companion mask.
    """
    if depth_m.ndim != 2:
        raise ValueError("depth frame must be two-dimensional")
    if not np.isfinite(vmin_m) or not np.isfinite(vmax_m) or vmin_m >= vmax_m:
        raise ValueError("require finite vmin_m < vmax_m")
    invalid = ~np.isfinite(depth_m) | (depth_m <= 0.0)
    intensity = (np.asarray(depth_m, dtype=np.float32) - vmin_m) / (vmax_m - vmin_m)
    intensity = np.clip(intensity, 0.0, 1.0)
    intensity[invalid] = np.nan
    return intensity, invalid


def render_raw_depth_gray(depth_m: np.ndarray, vmin_m: float, vmax_m: float, output_prefix: Path) -> tuple[Path, Path]:
    """Write a grayscale raw-depth image and separate grayscale invalid mask."""
    intensity, invalid = depth_to_gray(depth_m, vmin_m, vmax_m)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    depth_path = output_prefix.with_name(output_prefix.name + "_gray.png")
    mask_path = output_prefix.with_name(output_prefix.name + "_invalid_mask.png")
    plt.imsave(depth_path, intensity, cmap="gray", vmin=0.0, vmax=1.0)
    plt.imsave(mask_path, invalid.astype(np.float32), cmap="gray", vmin=0.0, vmax=1.0)
    return depth_path, mask_path
