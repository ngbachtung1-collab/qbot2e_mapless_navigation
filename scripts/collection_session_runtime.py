"""Runtime owner for one reviewed collection episode.

The surrounding host supplies the actual certified-world launcher, terminal
receipt watcher, immutable recorder ledger reader, and human review reader.
This module owns only their safe ordering around the existing
``CollectionSessionManager``.  It deliberately cannot command the robot,
choose an outcome, or construct a transition.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from collection_session_manager import (
    ActiveCollectionEpisode,
    CollectionSessionManager,
    EpisodeReview,
)


class CollectionRuntimeError(RuntimeError):
    """A host supplied an unsafe lifecycle result."""


@dataclass(frozen=True)
class RuntimeEpisodeResult:
    active: ActiveCollectionEpisode
    handler_end: dict[str, Any]
    audit: dict[str, Any]


class CollectionSessionRuntime:
    """Sequence one launch → terminal fact → review → immutable admission.

    A long-running caller invokes :meth:`run_one` repeatedly.  The launcher is
    responsible for selecting/loading the exact materialized world described
    by ``active.request``; the recorder remains the sole producer of Level-B
    entries.  Teardown is called after the receipt path has completed, even if
    review or admission refuses the attempt, so a later scenario cannot share
    a ROS/Gazebo session accidentally.
    """

    def __init__(
        self,
        *,
        manager: CollectionSessionManager,
        launch: Callable[[ActiveCollectionEpisode], None],
        wait_terminal_receipt: Callable[[ActiveCollectionEpisode], dict[str, Any]],
        read_review: Callable[[ActiveCollectionEpisode], EpisodeReview],
        read_level_b_candidates: Callable[[ActiveCollectionEpisode], list[dict[str, Any]]],
        teardown: Callable[[ActiveCollectionEpisode], None],
    ) -> None:
        self.manager = manager
        self._launch = launch
        self._wait_terminal_receipt = wait_terminal_receipt
        self._read_review = read_review
        self._read_level_b_candidates = read_level_b_candidates
        self._teardown = teardown

    def run_one(
        self, *, selector_config_id: str | None = None, reset_seed: int | None = None,
        scenario_instance_id: str | None = None,
    ) -> RuntimeEpisodeResult:
        active = self.manager.start_next_episode(
            selector_config_id=selector_config_id, reset_seed=reset_seed,
            scenario_instance_id=scenario_instance_id)
        launched = False
        try:
            self._launch(active)
            launched = True
            receipt = self._wait_terminal_receipt(active)
            if not isinstance(receipt, dict):
                raise CollectionRuntimeError("TERMINAL_RECEIPT_NOT_OBJECT")
            handler_end = self.manager.close_active_from_terminal_receipt(receipt)
            review = self._read_review(active)
            if not isinstance(review, EpisodeReview):
                raise CollectionRuntimeError("EPISODE_REVIEW_TYPE_REQUIRED")
            candidates = self._read_level_b_candidates(active)
            if not isinstance(candidates, list) or not all(isinstance(row, dict) for row in candidates):
                raise CollectionRuntimeError("LEVEL_B_CANDIDATES_LIST_REQUIRED")
            audit = self.manager.review_closed_episode(
                review=review, level_b_candidates=candidates)
            return RuntimeEpisodeResult(active=active, handler_end=handler_end, audit=audit)
        finally:
            # Do not start a second world before the first session's process
            # has been torn down.  If launch itself failed there is no child
            # contract to clean up.
            if launched:
                self._teardown(active)
