"""D10 read-only nearest-training-history comparison."""

from __future__ import annotations

from typing import Any

import numpy as np


def compare_histories(
    training: np.ndarray,
    inference: np.ndarray,
    *,
    training_ids: list[str],
    feature_version_train: str,
    feature_version_inference: str,
    k: int = 1,
) -> dict[str, Any]:
    if feature_version_train != feature_version_inference:
        return {"status": "NOT_COMPARABLE", "reason": "FEATURE_VERSION_MISMATCH"}
    train = np.asarray(training, dtype=np.float64)
    query = np.asarray(inference, dtype=np.float64)
    if train.ndim != 3 or query.ndim != 3 or train.shape[1:] != query.shape[1:]:
        return {"status": "NOT_COMPARABLE", "reason": "HISTORY_SHAPE_MISMATCH"}
    if train.shape[0] != len(training_ids) or train.shape[0] == 0 or query.shape[0] == 0:
        return {"status": "NOT_OBSERVABLE", "reason": "MISSING_HISTORY_TENSORS_OR_IDS"}
    if k <= 0 or k > train.shape[0]:
        raise ValueError("k must be within the training-history count")
    if not np.isfinite(train).all() or not np.isfinite(query).all():
        return {"status": "NOT_COMPARABLE", "reason": "NONFINITE_HISTORY"}
    flat_train = train.reshape(train.shape[0], -1)
    flat_query = query.reshape(query.shape[0], -1)
    scales = np.std(flat_train, axis=0)
    scales[scales == 0.0] = 1.0
    distances = np.sqrt(np.sum(np.square((flat_query[:, None, :] - flat_train[None, :, :]) / scales), axis=2))
    nearest_order = np.argsort(distances, axis=1)[:, :k]
    neighbors = []
    for query_index, indices in enumerate(nearest_order):
        neighbors.append({
            "query_index": query_index,
            "training_ids": [training_ids[index] for index in indices],
            "distances": [float(distances[query_index, index]) for index in indices],
        })
    return {
        "status": "PASS_SYNTHETIC",
        "distance": "TRAIN_STANDARDIZED_FLAT_EUCLIDEAN",
        "zero_variance_policy": "SCALE_ONE",
        "neighbors": neighbors,
        "coverage_claim": False,
        "replay_modified": False,
    }
