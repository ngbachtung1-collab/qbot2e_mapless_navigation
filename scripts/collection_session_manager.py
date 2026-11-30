"""Connect one Scenario/Episode Handler session to C5 bank admission.

This is deliberately a session owner, not a Gazebo launcher, controller, or
recorder.  A caller supplies the existing :class:`ScenarioHandler` whose
backend has already loaded and verified a world, then drives the returned
``EpisodeHandler`` through the established ROS authority path.  Once that
episode is closed, this module records a human/audit review and admits only
the earliest eligible Level-B references up to the configured exact quota.

It therefore preserves three boundaries: Scenario Handler owns scene setup;
Episode Handler owns one episode; the recorder owns Level-A/Level-B writes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable

from episode_handler_runtime import EpisodeHandler, EpisodeState
from handler_session_coordinator import HandlerSessionCoordinator
from scenario_handler_runtime import ScenarioHandler, ScenarioRequest, ScenarioSelector


class CollectionSessionError(RuntimeError):
    """The requested collection lifecycle transition is not safe."""


PURPOSE_TO_CONTROLLER = {
    "EXPERT": "EXPERT",
    "FREE_EXPLORE": "FREE_EXPLORE",
}
PURPOSE_TO_ORIGIN = {
    "EXPERT": "EXPERT_KEYBOARD",
    "FREE_EXPLORE": "AUTONOMOUS_EXPLORATION",
}
PURPOSE_TO_BANK = {
    "EXPERT": "expert_bank_v1",
    "FREE_EXPLORE": "free_explore_bank_v1",
}


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")).hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, sort_keys=True, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
    directory_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


@dataclass(frozen=True)
class EpisodeReview:
    """Explicit post-episode admission decision; never inferred from reward."""

    review_id: str
    reviewer_id: str
    outcome: str
    expert_quality_approved: bool = False
    note: str = ""

    def validate(self, purpose: str) -> None:
        if not self.review_id or not self.reviewer_id:
            raise CollectionSessionError("REVIEW_ID_AND_REVIEWER_ID_REQUIRED")
        if self.outcome not in {"GOAL", "COLLISION", "TIMEOUT", "ABORTED", "ERROR", "OTHER"}:
            raise CollectionSessionError("INVALID_REVIEW_OUTCOME")


@dataclass(frozen=True)
class ActiveCollectionEpisode:
    ordinal: int
    request: ScenarioRequest
    coordinator: HandlerSessionCoordinator
    run_id: str


class CollectionSessionManager:
    """Serially reuse the existing handler stack for one collection bank.

    ``start_next_episode`` performs exactly one existing SH→EH handoff.  It
    does not publish a command or fabricate an observation.  The host must
    close the returned EpisodeHandler using its established controller/reward
    path before ``review_closed_episode`` can inspect Level-B candidates.
    """

    def __init__(
        self,
        *,
        scenario_handler: ScenarioHandler,
        episode_handler_factory: Callable[[], EpisodeHandler],
        purpose: str,
        session_id: str,
        target: int,
        artifact_root: Path,
    ) -> None:
        if purpose not in PURPOSE_TO_CONTROLLER:
            raise ValueError("purpose must be EXPERT or FREE_EXPLORE")
        if not session_id or target <= 0:
            raise ValueError("session_id and positive target are required")
        self.scenario_handler = scenario_handler
        self.episode_handler_factory = episode_handler_factory
        self.purpose = purpose
        self.session_id = session_id
        self.target = int(target)
        self.artifact_root = artifact_root.expanduser().resolve()
        self._active: ActiveCollectionEpisode | None = None
        self._episode_ordinal = 0
        self._admission_sequence = 0
        self._seen_transition_ids: set[str] = set()
        self._accepted: list[dict[str, Any]] = []
        self._episode_audit: list[dict[str, Any]] = []
        self._frozen_manifest: dict[str, Any] | None = None
        bank_directory = self.artifact_root / self.session_id / PURPOSE_TO_BANK[self.purpose]
        self._progress_path = bank_directory / "progress.json"
        self._manifest_path = bank_directory / "manifest.json"
        self._load_existing_state()

    def _load_existing_state(self) -> None:
        """Resume only an exact, hash-valid session; never merge unlike runs."""
        if self._manifest_path.is_file():
            manifest = json.loads(self._manifest_path.read_text(encoding="utf-8"))
            claimed = manifest.get("manifest_sha256")
            unhashed = {key: value for key, value in manifest.items()
                        if key != "manifest_sha256"}
            if claimed != _canonical_sha256(unhashed):
                raise CollectionSessionError("FROZEN_MANIFEST_HASH_MISMATCH")
            self._validate_loaded_identity(manifest)
            self._accepted = list(manifest.get("accepted_entries", []))
            self._episode_audit = list(manifest.get("episode_audit", []))
            self._episode_ordinal = len(self._episode_audit)
            self._admission_sequence = len(self._accepted)
            self._seen_transition_ids = {
                str(row["transition_id"]) for row in self._accepted}
            self._frozen_manifest = {**manifest, "manifest_path": str(self._manifest_path)}
            return
        if not self._progress_path.is_file():
            return
        state = json.loads(self._progress_path.read_text(encoding="utf-8"))
        claimed = state.pop("state_sha256", None)
        if claimed != _canonical_sha256(state):
            raise CollectionSessionError("COLLECTION_PROGRESS_HASH_MISMATCH")
        self._validate_loaded_identity(state)
        self._episode_ordinal = int(state["episode_ordinal"])
        self._admission_sequence = int(state["admission_sequence"])
        self._accepted = list(state["accepted_entries"])
        self._episode_audit = list(state["episode_audit"])
        self._seen_transition_ids = set(str(value) for value in state["seen_transition_ids"])
        if self._admission_sequence != len(self._accepted):
            raise CollectionSessionError("COLLECTION_PROGRESS_ADMISSION_SEQUENCE_MISMATCH")

    def _validate_loaded_identity(self, value: dict[str, Any]) -> None:
        expected = (self.session_id, self.purpose, self.target,
                    self.scenario_handler.catalog.catalog_hash)
        observed = (value.get("session_id"), value.get("purpose"), value.get("target"),
                    value.get("catalog_hash", self.scenario_handler.catalog.catalog_hash))
        if observed != expected:
            raise CollectionSessionError("COLLECTION_STATE_IDENTITY_MISMATCH")

    def _persist_progress(self) -> None:
        state = {
            "schema_version": "collection-session-progress-1.0",
            "session_id": self.session_id,
            "purpose": self.purpose,
            "target": self.target,
            "catalog_hash": self.scenario_handler.catalog.catalog_hash,
            "episode_ordinal": self._episode_ordinal,
            "admission_sequence": self._admission_sequence,
            "seen_transition_ids": sorted(self._seen_transition_ids),
            "accepted_entries": self._accepted,
            "episode_audit": self._episode_audit,
        }
        state["state_sha256"] = _canonical_sha256(state)
        _atomic_json(self._progress_path, state)

    @property
    def active(self) -> ActiveCollectionEpisode | None:
        return self._active

    @property
    def accepted_count(self) -> int:
        return len(self._accepted)

    @property
    def next_episode_ordinal(self) -> int:
        """Ordinal that the next durably reserved request will receive."""
        return self._episode_ordinal + 1

    @property
    def frozen(self) -> bool:
        return self._frozen_manifest is not None

    def start_next_episode(
        self, *, selector_config_id: str | None = None, reset_seed: int | None = None,
        scenario_instance_id: str | None = None,
    ) -> ActiveCollectionEpisode:
        if self.frozen:
            raise CollectionSessionError("BANK_ALREADY_FROZEN")
        if self._active is not None:
            raise CollectionSessionError("ACTIVE_EPISODE_MUST_CLOSE_FIRST")
        if self.accepted_count >= self.target:
            raise CollectionSessionError("QUOTA_REACHED_FREEZE_REQUIRED")
        if bool(scenario_instance_id) == bool(selector_config_id):
            raise CollectionSessionError("EXACT_SCENARIO_XOR_SELECTOR_REQUIRED")
        if selector_config_id and reset_seed is None:
            raise CollectionSessionError("SELECTOR_SEED_REQUIRED")
        self._episode_ordinal += 1
        # Reserve the ordinal durably before world startup. If that child is
        # interrupted, a resumed host skips its partial artifact directory.
        self._persist_progress()
        request_id = f"{self.session_id}:{self.purpose}:{self._episode_ordinal:06d}"
        request = ScenarioRequest(
            request_id=request_id,
            catalog_hash=self.scenario_handler.catalog.catalog_hash,
            purpose=self.purpose,
            partition_allowlist=("TRAIN_POOL",),
            requested_scenario_instance_id=scenario_instance_id,
            selector_config_id=selector_config_id,
            reset_seed=None if reset_seed is None else int(reset_seed),
        )
        # Resolve the deterministic choice once for failure provenance.  The
        # Scenario Handler repeats the same pure selection before loading it.
        selected = ScenarioSelector.select(self.scenario_handler.catalog, request)
        handler = self.episode_handler_factory()
        coordinator = HandlerSessionCoordinator(
            scenario_handler=self.scenario_handler, episode_handler=handler,
        )
        # This run ID deliberately matches the existing expert lifecycle-node
        # convention so the passive recorder and handler evidence agree.
        run_id = f"{PURPOSE_TO_CONTROLLER[self.purpose]}:{request_id}:{self._episode_ordinal}"
        try:
            coordinator.start(
                request, controller_source=PURPOSE_TO_CONTROLLER[self.purpose], run_id=run_id,
            )
        except Exception as exc:
            self._episode_audit.append({
                "session_id": self.session_id,
                "purpose": self.purpose,
                "request": asdict(request),
                "run_id": run_id,
                "scenario_instance_id": str(selected.record["scenario_instance_id"]),
                "setup_status": "FAILED_BEFORE_READY",
                "failure_type": type(exc).__name__,
                "failure_reason": str(exc),
                "accepted_transition_ids": [],
                "accepted_count_after_episode": self.accepted_count,
            })
            self._persist_progress()
            raise
        self._active = ActiveCollectionEpisode(
            ordinal=self._episode_ordinal, request=request,
            coordinator=coordinator, run_id=run_id,
        )
        return self._active

    def review_closed_episode(
        self, *, review: EpisodeReview, level_b_candidates: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Review one completed attempt and admit its earliest eligible refs.

        The candidates are pre-existing recorder output.  All candidates are
        retained in the returned audit record even if review rejects them or
        the bank reaches its quota mid-episode.
        """
        active = self._active
        if active is None:
            raise CollectionSessionError("NO_ACTIVE_COLLECTION_EPISODE")
        handler = active.coordinator.episode_handler
        if handler.state is not EpisodeState.CLOSED:
            raise CollectionSessionError("EPISODE_MUST_BE_CLOSED_BEFORE_REVIEW")
        review.validate(self.purpose)
        end = handler.end(outcome="ERROR", terminated=False, truncated=False)
        if end["outcome"] != review.outcome:
            raise CollectionSessionError("REVIEW_OUTCOME_DIFFERS_FROM_HANDLER_OUTCOME")
        expected_origin = PURPOSE_TO_ORIGIN[self.purpose]
        # The user-approved extension admits reviewed collision-terminal
        # keyboard demonstrations as well as goal-reaching demonstrations.
        # ``episode_outcome`` remains immutable on every admitted row, so
        # collision data can never be mistaken for a successful expert run.
        expert_qualified = (
            self.purpose != "EXPERT"
            or (review.outcome in {"GOAL", "COLLISION"} and review.expert_quality_approved)
        )
        accepted_ids: list[str] = []
        rejected: list[dict[str, str]] = []
        for candidate in level_b_candidates:
            transition_id = candidate.get("transition_id")
            if not isinstance(transition_id, str) or not transition_id:
                raise CollectionSessionError("CANDIDATE_TRANSITION_ID_REQUIRED")
            if transition_id in self._seen_transition_ids:
                raise CollectionSessionError("DUPLICATE_TRANSITION_ID")
            self._seen_transition_ids.add(transition_id)
            if candidate.get("origin") != expected_origin:
                raise CollectionSessionError("CANDIDATE_ORIGIN_MISMATCH")
            if candidate.get("run_id") != active.run_id:
                raise CollectionSessionError("CANDIDATE_RUN_ID_MISMATCH")
            if candidate.get("episode_id") != handler.ready.reset_generation:
                raise CollectionSessionError("CANDIDATE_EPISODE_ID_MISMATCH")
            if candidate.get("scenario_instance_id") != handler.ready.scenario_instance_id:
                raise CollectionSessionError("CANDIDATE_SCENARIO_MISMATCH")
            if not isinstance(candidate.get("source_ledger_row_id"), str) or not candidate["source_ledger_row_id"]:
                raise CollectionSessionError("CANDIDATE_SOURCE_LEDGER_REFERENCE_REQUIRED")
            if not isinstance(candidate.get("level_a_row_sha256"), str) or not candidate["level_a_row_sha256"]:
                raise CollectionSessionError("CANDIDATE_SOURCE_HASH_REQUIRED")
            if not (candidate.get("accepted") is True and candidate.get("replay_eligible") is True):
                rejected.append({"transition_id": transition_id, "reason": "RECORDER_REJECTED"})
                continue
            if not expert_qualified:
                rejected.append({"transition_id": transition_id, "reason": "EXPERT_REVIEW_NOT_QUALIFIED"})
                continue
            if self.accepted_count >= self.target:
                rejected.append({"transition_id": transition_id, "reason": "QUOTA_BOUNDARY"})
                continue
            self._admission_sequence += 1
            admitted = {
                "admission_sequence": self._admission_sequence,
                "transition_id": transition_id,
                "source_ledger_row_id": candidate.get("source_ledger_row_id"),
                "level_a_row_sha256": candidate.get("level_a_row_sha256"),
                "run_id": active.run_id,
                "episode_id": handler.ready.reset_generation,
                "scenario_instance_id": handler.ready.scenario_instance_id,
                "origin": expected_origin,
                "review_id": review.review_id,
                "reviewer_id": review.reviewer_id,
                "episode_outcome": review.outcome,
                "expert_quality_approved": review.expert_quality_approved,
            }
            self._accepted.append(admitted)
            accepted_ids.append(transition_id)
        audit = {
            "session_id": self.session_id,
            "purpose": self.purpose,
            "request": asdict(active.request),
            "run_id": active.run_id,
            "episode_id": handler.ready.reset_generation,
            "scenario_instance_id": handler.ready.scenario_instance_id,
            "handler_end": end,
            "review": asdict(review),
            "accepted_transition_ids": accepted_ids,
            "not_admitted": rejected,
            "accepted_count_after_episode": self.accepted_count,
        }
        self._episode_audit.append(audit)
        self._active = None
        self._persist_progress()
        return audit

    def close_active_from_terminal_receipt(self, receipt: dict[str, Any]) -> dict[str, Any]:
        """Close the local handler only from a recorder/lifecycle terminal fact.

        The receipt is produced by the passive expert lifecycle node after it
        has already checked the terminal closed-tick identity.  This method is
        intentionally unable to admit a row, make a quality decision, or
        accept a nonterminal update; those remain separate explicit steps.
        """
        active = self._active
        if active is None:
            raise CollectionSessionError("NO_ACTIVE_COLLECTION_EPISODE")
        handler = active.coordinator.episode_handler
        if handler.ready is None:
            raise CollectionSessionError("ACTIVE_EPISODE_HAS_NO_READY_TOKEN")
        required = {
            "schema_version", "run_id", "episode_id", "scenario_instance_id",
            "terminated", "truncated", "terminal_reason",
        }
        if not required.issubset(receipt):
            raise CollectionSessionError("TERMINAL_RECEIPT_FIELDS_REQUIRED")
        if receipt["schema_version"] != "expert-episode-completion-1.0":
            raise CollectionSessionError("TERMINAL_RECEIPT_SCHEMA_MISMATCH")
        if receipt["run_id"] != active.run_id:
            raise CollectionSessionError("TERMINAL_RECEIPT_RUN_ID_MISMATCH")
        if receipt["episode_id"] != handler.ready.reset_generation:
            raise CollectionSessionError("TERMINAL_RECEIPT_EPISODE_ID_MISMATCH")
        if receipt["scenario_instance_id"] != handler.ready.scenario_instance_id:
            raise CollectionSessionError("TERMINAL_RECEIPT_SCENARIO_MISMATCH")
        terminated = receipt["terminated"] is True
        truncated = receipt["truncated"] is True
        if not (terminated or truncated):
            raise CollectionSessionError("TERMINAL_RECEIPT_NOT_TERMINAL")
        terminal_reason = receipt["terminal_reason"]
        outcomes = {
            "GOAL": "GOAL", "COLLISION": "COLLISION", "TIMEOUT": "TIMEOUT",
            "OTHER": "OTHER",
        }
        if terminal_reason not in outcomes:
            raise CollectionSessionError("TERMINAL_RECEIPT_REASON_INVALID")
        if handler.state is EpisodeState.CLOSED:
            return handler.end(outcome=outcomes[terminal_reason], terminated=terminated,
                               truncated=truncated)
        return handler.end(
            outcome=outcomes[terminal_reason], terminated=terminated, truncated=truncated,
            reason="VERIFIED_EXPERT_LIFECYCLE_TERMINAL_RECEIPT",
        )

    def abandon_active_episode(self, *, reason: str,
                               failure_type: str = "RUNTIME_FAILURE") -> dict[str, Any]:
        """Close an attempt with no trusted terminal receipt; admit nothing."""
        active = self._active
        if active is None:
            raise CollectionSessionError("NO_ACTIVE_COLLECTION_EPISODE")
        handler = active.coordinator.episode_handler
        if handler.state is not EpisodeState.CLOSED:
            end = handler.fail_integrity(reason)
        else:
            end = handler.end(outcome="ERROR", terminated=False, truncated=False, reason=reason)
        audit = {
            "session_id": self.session_id, "purpose": self.purpose,
            "request": asdict(active.request), "run_id": active.run_id,
            "episode_id": None if handler.ready is None else handler.ready.reset_generation,
            "scenario_instance_id": None if handler.ready is None else handler.ready.scenario_instance_id,
            "setup_status": "FAILED_AFTER_READY", "failure_type": failure_type,
            "failure_reason": reason, "handler_end": end,
            "accepted_transition_ids": [], "accepted_count_after_episode": self.accepted_count,
        }
        self._episode_audit.append(audit)
        self._active = None
        self._persist_progress()
        return audit

    def freeze(self) -> dict[str, Any]:
        if self._active is not None:
            raise CollectionSessionError("CANNOT_FREEZE_ACTIVE_EPISODE")
        if self.frozen:
            return dict(self._frozen_manifest)
        if self.accepted_count != self.target:
            raise CollectionSessionError("EXACT_QUOTA_REQUIRED_TO_FREEZE")
        ordered = sorted(self._accepted, key=lambda row: row["admission_sequence"])
        ids = [row["transition_id"] for row in ordered]
        manifest = {
            "schema_version": "collection-session-bank-1.0",
            "bank_name": PURPOSE_TO_BANK[self.purpose],
            "session_id": self.session_id,
            "purpose": self.purpose,
            "origin": PURPOSE_TO_ORIGIN[self.purpose],
            "target": self.target,
            "accepted_count": len(ordered),
            "transition_ids": ids,
            "transition_id_sha256": hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest(),
            "accepted_entries": ordered,
            "episode_audit": self._episode_audit,
        }
        manifest["manifest_sha256"] = _canonical_sha256(manifest)
        _atomic_json(self._manifest_path, manifest)
        self._frozen_manifest = {**manifest, "manifest_path": str(self._manifest_path)}
        return dict(self._frozen_manifest)

    def status(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "purpose": self.purpose,
            "target": self.target,
            "accepted_count": self.accepted_count,
            "active_request_id": None if self._active is None else self._active.request.request_id,
            "status": "FROZEN" if self.frozen else "QUOTA_REACHED" if self.accepted_count == self.target else "READY_FOR_EPISODE",
        }
