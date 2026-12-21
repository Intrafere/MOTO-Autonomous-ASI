"""Owned lifecycle registry for user-triggered proof checks."""
from __future__ import annotations

import asyncio
import logging
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping, Optional

from backend.shared.chat_log_recorder import chat_log_run_scope
from backend.shared.lean_execution_gate import LEAN_PRIORITY_MANUAL, lean_check_priority
from backend.autonomous.core.proof_verification_stage import ProofVerificationStage
from backend.shared.activity import (
    fill_missing_activity_metadata,
    normalize_activity_payload,
)
from backend.shared.models import (
    ProofRunActivityEvent,
    ProofRunActivityResponse,
    ProofRunCollectionItem,
    ProofRunCollectionResponse,
    ProofRunQueueResponse,
    ProofRunSnapshot,
    ProofRunSourceLookupResponse,
)
from backend.shared.path_safety import validate_single_path_component
from backend.shared.provider_pause import (
    get_provider_reset_generation,
    wait_for_provider_reset,
)
from backend.shared.provider_route_identity import with_route_identity
from backend.shared.sleep_inhibitor import sleep_inhibitor

logger = logging.getLogger(__name__)
ProofRunWorker = Callable[["ProofRunControl"], Awaitable[None]]
ProofRunTerminalCallback = Callable[[ProofRunSnapshot], Awaitable[None]]
ProofRunEventCallback = Callable[[str, dict], Awaitable[None]]
ProofRunPayloadTransform = Callable[[dict], Mapping[str, Any]]
# Published-activity replay lets a reloaded or resumed browser tab recover
# events it never processed. It is process-local like the runs themselves.
ACTIVITY_SEQUENCE_FIELD = "proof_run_activity_sequence"
ACTIVITY_JOURNAL_LIMIT = 300
ACTIVITY_JOURNAL_TERMINAL_RUN_LIMIT = 5
ACTIVITY_REPLAY_PAGE_LIMIT = 200
TERMINAL_STATUSES = {"completed", "stopped", "error"}
DEDICATED_TERMINAL_REASONS = {
    "context_overflow",
    "proof_context_overflow",
    "proof_output_truncation_recovery_exhausted",
}
CONTINUOUS_NO_DISCOVERY_ROUND_LIMIT = 10
NO_DISCOVERY_LIMIT_TERMINAL_REASON = "consecutive_no_discovery_limit"
ROUND_OUTCOME_COMPLETED = "completed"
ROUND_OUTCOME_ERROR = "error"
ROUND_OUTCOME_FATAL_STOP = "fatal_stop"
ROUND_OUTCOMES = frozenset(
    {ROUND_OUTCOME_COMPLETED, ROUND_OUTCOME_ERROR, ROUND_OUTCOME_FATAL_STOP}
)


class ProofRunSourceInvalidError(RuntimeError):
    """The bound source disappeared and must never be recreated by the worker."""


@dataclass
class ProofRunControl:
    snapshot: ProofRunSnapshot
    stop_event: asyncio.Event = field(default_factory=asyncio.Event)
    wake_event: asyncio.Event = field(default_factory=asyncio.Event)
    task: Optional[asyncio.Task] = None
    reservation_token: str = ""
    sleep_owner: object = None
    update_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    cleanup_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    terminal_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    cleaned_up: bool = False
    pruning_coordinator: object = None
    terminal_callback: Optional[ProofRunTerminalCallback] = None
    event_callback: Optional[ProofRunEventCallback] = None
    candidate_checkpoint: Optional[dict] = None
    activity_journal_enabled: bool = True
    activity_sequence: int = 0
    activity_journal: deque = field(
        default_factory=lambda: deque(maxlen=ACTIVITY_JOURNAL_LIMIT)
    )
    # What Save & Restart needs to queue this check again after MOTO restarts:
    # the check request (with its resolved model settings) and the session the
    # source was bound to. None for runs that cannot be queued again.
    restart_request: Optional[dict] = None
    # The Autonomous session this run's source belongs to ("" when unbound), so a
    # session's brainstorm is not deleted under a check bound to it.
    source_session_id: str = ""
    # The rounds this run remembers (rule 22): seeded by Save & Restart, kept current
    # by the round driver so a later Save & Restart can carry it over again.
    round_memory: tuple = ()
    # The owner this run stamps on the master proofs it works on: its own ID, or
    # the ID of the run a Save & Restart replaced, so the replay finds its own.
    master_proof_owner: str = ""
    # Set when Save & Restart queued this run: it continues only its own master
    # proofs, never another stopped check's.
    replayed: bool = False


def _resume_progress_fields(resume_progress: Optional[dict], run_mode: str) -> dict:
    """Snapshot fields that continue a replaced run's progress (Save & Restart)."""
    if not isinstance(resume_progress, dict):
        return {}
    fields: dict = {}
    last_round = resume_progress.get("last_completed_round")
    if isinstance(last_round, int) and last_round > 0 and run_mode == "loop_with_pruning":
        # A one-round run that already finished its round would have ended, so
        # only continuous runs carry their round numbering over.
        fields["last_completed_round"] = last_round
        fields["current_round"] = last_round
    streak = resume_progress.get("consecutive_no_discovery_rounds")
    if isinstance(streak, int) and streak > 0 and run_mode == "loop_with_pruning":
        fields["consecutive_no_discovery_rounds"] = streak
    return fields


def _resume_round_memory(resume_progress: Optional[dict], run_mode: str) -> tuple:
    """The round memory a continuous run replaced by Save & Restart remembered."""
    if not isinstance(resume_progress, dict) or run_mode != "loop_with_pruning":
        return ()
    memory = resume_progress.get("round_memory")
    if not isinstance(memory, list):
        return ()
    return tuple(str(entry) for entry in memory if isinstance(entry, str) and entry.strip())


class ProofRunManager:
    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._runs: dict[str, ProofRunControl] = {}

    @staticmethod
    async def purge_legacy_state(data_root: Path) -> None:
        """Remove only obsolete manual proof-run lifecycle projections."""
        state_dir = Path(data_root) / "proof_runs"

        def _purge() -> None:
            if not state_dir.is_dir():
                return
            for pattern in ("proof-run-*.json", "proof-run-*.tmp"):
                for path in state_dir.glob(pattern):
                    if path.is_file():
                        path.unlink()
            try:
                state_dir.rmdir()
            except OSError:
                # Unknown files are deliberately preserved.
                pass

        await asyncio.to_thread(_purge)

    @staticmethod
    def _collection_item(snapshot: ProofRunSnapshot) -> ProofRunCollectionItem:
        return ProofRunCollectionItem(
            **snapshot.model_dump(
                include={
                    "proof_run_id",
                    "run_mode",
                    "scope",
                    "source_type",
                    "source_id",
                    "source_title",
                    "run_id",
                    "lifecycle_generation",
                    "status",
                    "current_round",
                    "last_completed_round",
                    "consecutive_no_discovery_rounds",
                    "no_discovery_round_limit",
                    "proof_set_revision",
                    "updated_at",
                    "terminal_reason",
                    "last_error_summary",
                    "pruning_status",
                }
            )
        )

    async def _collection_snapshots(self) -> list[ProofRunSnapshot]:
        """Return current-process run metadata only."""
        async with self._lock:
            snapshots = [
                control.snapshot.model_copy(deep=True)
                for control in self._runs.values()
            ]
        return sorted(snapshots, key=lambda snapshot: snapshot.updated_at, reverse=True)

    async def has_active_runs(self) -> bool:
        """Whether any process-local proof run has not finished terminal cleanup."""
        async with self._lock:
            return any(not control.cleaned_up for control in self._runs.values())

    async def has_active_session_source_run(
        self,
        *,
        session_id: str,
        source_type: str,
        source_id: str,
    ) -> bool:
        """Whether an unfinished run is bound to this session's source.

        A run counts whether it was queued on the plain ``source_id`` while the
        session was active or on ``{session_id}:{source_id}``.
        """
        session_id = str(session_id or "").strip()
        if not session_id:
            return False
        names = {source_id, f"{session_id}:{source_id}"}
        async with self._lock:
            return any(
                not control.cleaned_up
                and control.source_session_id == session_id
                and control.snapshot.source_type == source_type
                and control.snapshot.source_id in names
                for control in self._runs.values()
            )

    async def list_runs(
        self,
        *,
        limit: int = 20,
        scope: Optional[str] = None,
    ) -> ProofRunCollectionResponse:
        snapshots = await self._collection_snapshots()
        if scope is not None:
            snapshots = [snapshot for snapshot in snapshots if snapshot.scope == scope]
        return ProofRunCollectionResponse(
            runs=[self._collection_item(snapshot) for snapshot in snapshots[:limit]],
            count=min(len(snapshots), limit),
            limit=limit,
            truncated=len(snapshots) > limit,
        )

    async def find_by_source(
        self,
        *,
        scope: str,
        source_type: str,
        source_id: str,
        limit: int = 20,
    ) -> ProofRunSourceLookupResponse:
        snapshots = [
            snapshot
            for snapshot in await self._collection_snapshots()
            if snapshot.scope == scope
            and snapshot.source_type == source_type
            and snapshot.source_id == source_id
        ]
        active = [
            snapshot
            for snapshot in snapshots
            if snapshot.status not in TERMINAL_STATUSES
        ]
        preferred_snapshot = active[0] if active else (snapshots[0] if snapshots else None)
        bounded = snapshots[:limit]
        if (
            preferred_snapshot is not None
            and preferred_snapshot not in bounded
            and limit > 0
        ):
            bounded = [*bounded[: limit - 1], preferred_snapshot]
        return ProofRunSourceLookupResponse(
            runs=[self._collection_item(snapshot) for snapshot in bounded],
            count=len(bounded),
            limit=limit,
            truncated=len(snapshots) > limit,
            scope=scope,
            source_type=source_type,
            source_id=source_id,
            ambiguous=len(active) > 1,
            preferred_proof_run_id=(
                preferred_snapshot.proof_run_id if preferred_snapshot is not None else None
            ),
        )

    async def queue(
        self,
        *,
        scope: str,
        source_type: str,
        source_id: str,
        proof_store_id: str,
        run_id: str,
        worker: ProofRunWorker,
        run_mode: str = "one_round",
        source_title: str = "",
        source_content_fingerprint: str = "",
        source_revision: int = 0,
        proof_set_revision: int = 0,
        route_runtime_fingerprint: str = "",
        candidate_checkpoint_reference: str = "",
        terminal_callback: Optional[ProofRunTerminalCallback] = None,
        event_callback: Optional[ProofRunEventCallback] = None,
        journal_activity: bool = True,
        no_discovery_round_limit: Optional[int] = CONTINUOUS_NO_DISCOVERY_ROUND_LIMIT,
        restart_request: Optional[dict] = None,
        resume_progress: Optional[dict] = None,
        source_session_id: str = "",
    ) -> ProofRunQueueResponse:
        """Queue one proof run.

        ``source_session_id`` names the Autonomous session the source belongs to
        (see ``has_active_session_source_run``).

        ``no_discovery_round_limit`` applies to continuous runs only: the run ends
        after that many consecutive no-candidate rounds; None means no limit.
        ``restart_request`` is kept so Save & Restart can queue the check again.
        ``resume_progress`` (Save & Restart only) continues the round numbering and
        the empty-round streak of the run this one replaces.
        """
        if run_mode not in {"one_round", "loop_with_pruning"}:
            raise ValueError(f"Unsupported proof run mode: {run_mode}")
        if no_discovery_round_limit is not None and no_discovery_round_limit < 1:
            raise ValueError("no_discovery_round_limit must be positive or None")
        proof_run_id = f"proof-run-{uuid.uuid4().hex}"
        reservation_token = f"{proof_run_id}:{uuid.uuid4().hex}"
        sleep_owner = ("manual_proof_check", proof_run_id)
        await ProofVerificationStage.reserve_source(
            source_type,
            source_id,
            owner_token=reservation_token,
        )
        try:
            sleep_inhibitor.acquire(sleep_owner)
            now = datetime.now()
            snapshot = ProofRunSnapshot(
                proof_run_id=proof_run_id,
                run_mode=run_mode,
                scope=scope,
                source_type=source_type,
                source_id=source_id,
                source_title=source_title,
                proof_store_id=proof_store_id,
                run_id=run_id,
                lifecycle_generation=1,
                status="queued",
                source_content_fingerprint=source_content_fingerprint,
                source_revision=source_revision,
                proof_set_revision=proof_set_revision,
                route_runtime_fingerprint=route_runtime_fingerprint,
                candidate_checkpoint_reference=candidate_checkpoint_reference,
                round_limit=None if run_mode == "loop_with_pruning" else 1,
                unbounded=run_mode == "loop_with_pruning",
                no_discovery_round_limit=(
                    no_discovery_round_limit
                    if run_mode == "loop_with_pruning"
                    else None
                ),
                updated_at=now,
                pruning_status=(
                    "idle" if run_mode == "loop_with_pruning" else "disabled"
                ),
                **_resume_progress_fields(resume_progress, run_mode),
            )
            control = ProofRunControl(
                snapshot=snapshot,
                reservation_token=reservation_token,
                sleep_owner=sleep_owner,
                terminal_callback=terminal_callback,
                event_callback=event_callback,
                activity_journal_enabled=journal_activity,
                restart_request=restart_request,
                source_session_id=str(source_session_id or "").strip(),
                round_memory=_resume_round_memory(resume_progress, run_mode),
                master_proof_owner=(
                    str((resume_progress or {}).get("master_proof_owner") or "").strip()
                    or proof_run_id
                ),
                replayed=isinstance(resume_progress, dict),
            )
            async with self._lock:
                self._runs[proof_run_id] = control
            await self._emit(control, "proof_run_queued")
            async with self._lock:
                # The run's model calls and Lean checks are saved under this
                # run when Save chat logs is on; the task inherits the scope.
                # Its Lean checks queue behind workflow (Autonomous, Director)
                # checks.
                with chat_log_run_scope(
                    "manual_proof_check",
                    proof_run_id,
                    label=f"Proof check of {source_type} {source_id}",
                ), lean_check_priority(LEAN_PRIORITY_MANUAL):
                    control.task = asyncio.create_task(self._drive(control, worker))
            return ProofRunQueueResponse(**snapshot.model_dump(), queued=True)
        except Exception:
            await ProofVerificationStage.release_source(
                source_type,
                source_id,
                owner_token=reservation_token,
            )
            sleep_inhibitor.release(sleep_owner)
            async with self._lock:
                self._runs.pop(proof_run_id, None)
            raise

    async def _drive(self, control: ProofRunControl, worker: ProofRunWorker) -> None:
        generation = control.snapshot.lifecycle_generation
        try:
            await self.update(
                control,
                expected_generation=generation,
                status="running",
                started_at=control.snapshot.started_at or datetime.now(),
                idle_reason="",
                idle_policy=None,
            )
            await worker(control)
            if control.snapshot.status in TERMINAL_STATUSES:
                return
            if control.stop_event.is_set():
                await self._finish(
                    control,
                    generation,
                    status="stopped",
                    terminal_reason="user_stopped",
                )
            else:
                await self._finish(
                    control,
                    generation,
                    status="completed",
                )
        except asyncio.CancelledError:
            control.stop_event.set()
            await self._finish(
                control,
                generation,
                status="stopped",
                terminal_reason="cancelled",
            )
            raise
        except ProofRunSourceInvalidError as exc:
            await self._finish(
                control,
                generation,
                status="error",
                terminal_reason="source_invalid",
                last_error_summary=str(exc)[:1800],
            )
        except Exception as exc:
            logger.exception("Proof run %s failed", control.snapshot.proof_run_id)
            await self._finish(
                control,
                generation,
                status="error",
                terminal_reason="proof_check_error",
                last_error_summary=str(exc)[:1800],
            )
        finally:
            await self.cleanup(control)

    @staticmethod
    def _event_payload(snapshot: ProofRunSnapshot) -> dict:
        return {
            "proof_run_id": snapshot.proof_run_id,
            "run_mode": snapshot.run_mode,
            "scope": snapshot.scope,
            "source_type": snapshot.source_type,
            "source_id": snapshot.source_id,
            "run_id": snapshot.run_id,
            "round_index": snapshot.current_round,
            "round_limit": snapshot.round_limit,
            "unbounded": snapshot.unbounded,
            "consecutive_no_discovery_rounds": snapshot.consecutive_no_discovery_rounds,
            "no_discovery_round_limit": snapshot.no_discovery_round_limit,
            "lifecycle_generation": snapshot.lifecycle_generation,
            "status": snapshot.status,
            "idle_reason": snapshot.idle_reason,
            "terminal_reason": snapshot.terminal_reason,
            "last_error_summary": snapshot.last_error_summary,
        }

    @staticmethod
    def _route_identity_event_fields(
        route_identity: Optional[Mapping[str, Any]],
    ) -> dict:
        """Return provider route identity fields for one event payload.

        Identity is event-payload and display-text data only; the snapshot
        model has no identity fields.
        """
        return {
            key: value
            for key, value in (route_identity or {}).items()
            if value is not None
        }

    async def _emit(
        self,
        control: ProofRunControl,
        event_type: str,
        extra: Optional[dict] = None,
    ) -> None:
        if control.event_callback is None:
            return
        payload = self._event_payload(control.snapshot)
        if extra:
            payload.update(extra)
        operational = event_type == "proof_run_terminal" and control.snapshot.status in {
            "error",
            "stopped",
        }
        await self.publish_activity(
            control,
            control.event_callback,
            event_type,
            fill_missing_activity_metadata(
                payload,
                workflow="proof_run",
                run_id=control.snapshot.proof_run_id,
                generation=control.snapshot.lifecycle_generation,
                source_type=control.snapshot.source_type,
                source_id=control.snapshot.source_id,
                phase=control.snapshot.status,
                classification="operational" if operational else "informational",
                category="workflow",
                severity="error" if control.snapshot.status == "error" else "",
                outcome=(
                    "error"
                    if operational
                    else "success"
                    if control.snapshot.status == "completed"
                    else "info"
                ),
                detail=control.snapshot.last_error_summary,
            ),
        )

    @staticmethod
    async def publish_activity(
        control: ProofRunControl,
        send: ProofRunEventCallback,
        event_type: str,
        data: Mapping[str, Any],
        *,
        prepare: Optional[ProofRunPayloadTransform] = None,
    ) -> None:
        """Number, retain, then publish one activity event for this run.

        ``prepare`` finishes the payload (for example naming a check's session)
        before it is journaled, so a replayed event equals the live one.
        """
        payload = dict(data or {})
        if prepare is not None:
            payload = dict(prepare(payload))
        if control.activity_journal_enabled:
            payload.setdefault("proof_run_id", control.snapshot.proof_run_id)
            control.activity_sequence += 1
            payload[ACTIVITY_SEQUENCE_FIELD] = control.activity_sequence
            control.activity_journal.append(
                (
                    control.activity_sequence,
                    event_type,
                    datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                    payload,
                )
            )
        await send(event_type, payload)

    def activity_broadcaster(
        self,
        control: ProofRunControl,
        send: ProofRunEventCallback,
        *,
        prepare: Optional[ProofRunPayloadTransform] = None,
    ) -> ProofRunEventCallback:
        """Wrap a broadcaster so every event it publishes joins the run journal."""

        async def _broadcast(event_type: str, data: dict) -> None:
            await self.publish_activity(control, send, event_type, data, prepare=prepare)

        return _broadcast

    async def get_activity(
        self,
        proof_run_id: str,
        *,
        after_sequence: int = 0,
        limit: int = ACTIVITY_REPLAY_PAGE_LIMIT,
    ) -> Optional[ProofRunActivityResponse]:
        safe_run_id = validate_single_path_component(proof_run_id, "proof run ID")
        async with self._lock:
            control = self._runs.get(safe_run_id)
        if control is None:
            return None
        retained = list(control.activity_journal)
        latest = control.activity_sequence
        oldest = retained[0][0] if retained else 0
        after = max(0, min(int(after_sequence), latest))
        pending = [entry for entry in retained if entry[0] > after]
        page = pending[: max(0, int(limit))]
        return ProofRunActivityResponse(
            proof_run_id=safe_run_id,
            lifecycle_generation=control.snapshot.lifecycle_generation,
            latest_sequence=latest,
            oldest_retained_sequence=oldest,
            after_sequence=after,
            events=[
                ProofRunActivityEvent(
                    sequence=sequence,
                    type=event_type,
                    timestamp=timestamp,
                    data=normalize_activity_payload(event_type, payload),
                )
                for sequence, event_type, timestamp, payload in page
            ],
            gap=after < latest and (not retained or oldest > after + 1),
            truncated=len(pending) > len(page),
        )

    async def _trim_terminal_activity_journals(self) -> None:
        """Keep replay history only for the most recent finished runs."""
        async with self._lock:
            finished = sorted(
                (
                    control
                    for control in self._runs.values()
                    if control.cleaned_up and control.activity_journal
                ),
                key=lambda control: control.snapshot.updated_at,
                reverse=True,
            )
        for control in finished[ACTIVITY_JOURNAL_TERMINAL_RUN_LIMIT:]:
            control.activity_journal.clear()

    async def update(
        self,
        control: ProofRunControl,
        *,
        expected_generation: Optional[int] = None,
        **updates,
    ) -> ProofRunSnapshot:
        async with control.update_lock:
            if (
                expected_generation is not None
                and control.snapshot.lifecycle_generation != expected_generation
            ):
                return control.snapshot.model_copy(deep=True)
            requested_status = updates.get("status")
            if (
                requested_status is not None
                and control.snapshot.status in TERMINAL_STATUSES
                and requested_status != control.snapshot.status
            ):
                # A finished run's outcome is final. A later status write would
                # silently replace it after its terminal event was published.
                return control.snapshot.model_copy(deep=True)
            if (
                control.snapshot.stop_requested
                and requested_status is not None
                and requested_status not in TERMINAL_STATUSES
                and requested_status != "stopping"
            ):
                return control.snapshot.model_copy(deep=True)
            updates["updated_at"] = datetime.now()
            control.snapshot = control.snapshot.model_copy(update=updates)
            return control.snapshot

    async def _finish(
        self,
        control: ProofRunControl,
        generation: int,
        *,
        status: str,
        terminal_reason: str = "",
        terminal_event_extra: Optional[dict] = None,
        **updates,
    ) -> ProofRunSnapshot:
        effective_terminal_reason = terminal_reason or control.snapshot.terminal_reason
        snapshot = await self.update(
            control,
            expected_generation=generation,
            status=status,
            terminal_reason=effective_terminal_reason,
            idle_reason="",
            idle_policy=None,
            **updates,
        )
        async with control.terminal_lock:
            snapshot = control.snapshot
            if (
                snapshot.lifecycle_generation == generation
                and snapshot.status in TERMINAL_STATUSES
                and not snapshot.terminal_event_emitted
            ):
                if control.terminal_callback is not None:
                    await control.terminal_callback(snapshot.model_copy(deep=True))
                if snapshot.terminal_reason not in DEDICATED_TERMINAL_REASONS:
                    await self._emit(
                        control,
                        "proof_run_terminal",
                        terminal_event_extra,
                    )
                snapshot = await self.update(
                    control,
                    expected_generation=generation,
                    terminal_event_emitted=True,
                )
        return snapshot

    async def save_pruning_state(
        self,
        control: ProofRunControl,
        state: dict,
    ) -> bool:
        """Project pruning lifecycle status into the scope-neutral run record."""
        if (
            str(state.get("proof_run_id") or "")
            != control.snapshot.proof_run_id
            or int(state.get("lifecycle_generation") or 0)
            != control.snapshot.lifecycle_generation
        ):
            return False
        status = str(state.get("status") or "idle")
        await self.update(
            control,
            pruning_status=status,
            pruning_state=dict(state),
        )
        return True

    async def load_pruning_state(
        self,
        control: ProofRunControl,
    ) -> Optional[dict]:
        state = getattr(control.snapshot, "pruning_state", None)
        return dict(state) if isinstance(state, dict) else None

    async def save_candidate_checkpoint(
        self,
        control: ProofRunControl,
        payload: dict,
    ) -> bool:
        """Keep the process-local candidate checkpoint for same-round retries."""
        if not isinstance(payload, dict):
            return False
        if (
            str(payload.get("source_type") or "") != control.snapshot.source_type
            or str(payload.get("source_id") or "") != control.snapshot.source_id
        ):
            return False
        async with control.update_lock:
            control.candidate_checkpoint = dict(payload)
        return True

    async def clear_candidate_checkpoint(
        self,
        control: ProofRunControl,
    ) -> None:
        """Discard process-local candidate state after a round reaches a clean boundary."""
        async with control.update_lock:
            control.candidate_checkpoint = None

    async def load_candidate_checkpoint(
        self,
        control: ProofRunControl,
    ) -> Optional[dict]:
        async with control.update_lock:
            checkpoint = control.candidate_checkpoint
            return dict(checkpoint) if isinstance(checkpoint, dict) else None

    async def complete_round(
        self,
        control: ProofRunControl,
        *,
        round_number: int,
        valid_candidate_count: Optional[int] = None,
        summary: str = "",
        reference: str = "",
        candidate_checkpoint_reference: str = "",
        proof_set_revision: Optional[int] = None,
        round_outcome: str = ROUND_OUTCOME_COMPLETED,
    ) -> ProofRunSnapshot:
        """Persist only bounded round metadata; candidate payloads stay external.

        ``round_outcome`` says how the round ended: ``completed`` (discovery
        finished validly), ``error`` (an error checkpoint was kept), or
        ``fatal_stop`` (the run must stop). Only a completed round can lead to
        an automatic next round.
        """
        if round_outcome not in ROUND_OUTCOMES:
            raise ValueError(f"Unknown proof round outcome: {round_outcome!r}")
        consecutive_no_discovery_rounds = (
            control.snapshot.consecutive_no_discovery_rounds
        )
        terminal_reason = control.snapshot.terminal_reason
        if (
            control.snapshot.run_mode == "loop_with_pruning"
            and valid_candidate_count is not None
        ):
            if valid_candidate_count == 0:
                consecutive_no_discovery_rounds += 1
            else:
                consecutive_no_discovery_rounds = 0
            if (
                control.snapshot.no_discovery_round_limit is not None
                and consecutive_no_discovery_rounds
                >= control.snapshot.no_discovery_round_limit
            ):
                terminal_reason = NO_DISCOVERY_LIMIT_TERMINAL_REASON
        updates = {
            "current_round": round_number,
            "last_completed_round": round_number,
            "consecutive_no_discovery_rounds": consecutive_no_discovery_rounds,
            "last_round_summary": summary[:4000],
            "last_round_reference": reference[:512],
            "candidate_checkpoint_reference": candidate_checkpoint_reference[:512],
            "terminal_reason": terminal_reason,
        }
        if proof_set_revision is not None:
            updates["proof_set_revision"] = proof_set_revision
        async with control.update_lock:
            if not candidate_checkpoint_reference:
                control.candidate_checkpoint = None
            updates["updated_at"] = datetime.now()
            control.snapshot = control.snapshot.model_copy(update=updates)
            snapshot = control.snapshot.model_copy(deep=True)
        await self._emit(
            control,
            "proof_run_round_complete",
            {
                "candidate_count": valid_candidate_count,
                "consecutive_no_discovery_rounds": (
                    snapshot.consecutive_no_discovery_rounds
                ),
                "no_discovery_round_limit": snapshot.no_discovery_round_limit,
                "round_summary": summary[:4000],
                "round_outcome": round_outcome,
                "next_round_automatic": (
                    round_outcome == ROUND_OUTCOME_COMPLETED
                    and control.snapshot.run_mode == "loop_with_pruning"
                    and not control.stop_event.is_set()
                    and not control.snapshot.terminal_reason
                ),
            },
        )
        return snapshot

    async def begin_round(
        self,
        control: ProofRunControl,
        *,
        round_number: int,
    ) -> ProofRunSnapshot:
        snapshot = await self.update(
            control,
            expected_generation=control.snapshot.lifecycle_generation,
            status="running",
            current_round=round_number,
            idle_reason="",
            idle_policy=None,
        )
        await self._emit(control, "proof_run_round_started")
        return snapshot

    async def provider_paused(
        self,
        control: ProofRunControl,
        *,
        provider_state: Optional[dict] = None,
        route_identity: Optional[Mapping[str, Any]] = None,
    ) -> ProofRunSnapshot:
        control.wake_event.clear()
        durable_provider_state = dict(provider_state or {})
        durable_provider_state.setdefault(
            "observed_reset_generation",
            get_provider_reset_generation(),
        )
        snapshot = await self.update(
            control,
            expected_generation=control.snapshot.lifecycle_generation,
            status="provider_paused",
            idle_reason="provider_credit_pause",
            idle_policy="provider_reset",
            provider_state=durable_provider_state,
        )
        identity_fields = self._route_identity_event_fields(route_identity)
        if identity_fields.get("route_identity"):
            identity_fields["message"] = with_route_identity(
                "Proof run paused for provider credits.",
                identity_fields,
            )
        await self._emit(
            control,
            "proof_run_provider_paused",
            identity_fields or None,
        )
        return snapshot

    async def wait_for_provider_or_control_wake(
        self,
        control: ProofRunControl,
    ) -> None:
        observed = int(
            (control.snapshot.provider_state or {}).get(
                "observed_reset_generation",
                get_provider_reset_generation(),
            )
        )
        provider_wait = asyncio.create_task(
            wait_for_provider_reset(
                observed,
                should_stop=lambda: control.stop_event.is_set(),
            )
        )
        control_wait = asyncio.create_task(control.wake_event.wait())
        try:
            done, pending = await asyncio.wait(
                {provider_wait, control_wait},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            for task in done:
                await task
        finally:
            for task in (provider_wait, control_wait):
                if not task.done():
                    task.cancel()

    async def repair_required(
        self,
        control: ProofRunControl,
        *,
        reason: str,
        route_identity: Optional[Mapping[str, Any]] = None,
    ) -> ProofRunSnapshot:
        identity_fields = self._route_identity_event_fields(route_identity)
        if identity_fields.get("route_identity"):
            reason = with_route_identity(reason, identity_fields)
        return await self._finish(
            control,
            control.snapshot.lifecycle_generation,
            status="error",
            terminal_reason="repair_required",
            terminal_event_extra=identity_fields or None,
            last_error_summary=reason[:1800],
        )

    async def error(
        self,
        control: ProofRunControl,
        *,
        terminal_reason: str,
        reason: str = "",
    ) -> ProofRunSnapshot:
        return await self._finish(
            control,
            control.snapshot.lifecycle_generation,
            status="error",
            terminal_reason=terminal_reason,
            last_error_summary=reason[:1800],
        )

    async def resumed(
        self,
        control: ProofRunControl,
        *,
        from_provider_pause: bool = False,
        route_identity: Optional[Mapping[str, Any]] = None,
    ) -> ProofRunSnapshot:
        snapshot = await self.update(
            control,
            expected_generation=control.snapshot.lifecycle_generation,
            status="running",
            idle_reason="",
            idle_policy=None,
            provider_state=None,
        )
        identity_fields = (
            self._route_identity_event_fields(route_identity)
            if from_provider_pause
            else {}
        )
        if identity_fields.get("route_identity"):
            identity_fields["message"] = with_route_identity(
                "Proof run resumed after the provider pause.",
                identity_fields,
            )
        await self._emit(
            control,
            "proof_run_provider_resumed"
            if from_provider_pause
            else "proof_run_resumed",
            identity_fields or None,
        )
        return snapshot

    async def cleanup(self, control: ProofRunControl) -> None:
        async with control.cleanup_lock:
            if control.cleaned_up:
                return
            control.cleaned_up = True
            if control.pruning_coordinator is not None:
                try:
                    await control.pruning_coordinator.drain(preserve_pending=False)
                except Exception:
                    logger.exception(
                        "Failed to drain pruning coordinator for %s",
                        control.snapshot.proof_run_id,
                    )
            try:
                await ProofVerificationStage.release_source(
                    control.snapshot.source_type,
                    control.snapshot.source_id,
                    owner_token=control.reservation_token,
                )
            finally:
                sleep_inhibitor.release(control.sleep_owner)
                await self.update(control, cleanup_completed=True)
        await self._trim_terminal_activity_journals()

    async def get(self, proof_run_id: str) -> Optional[ProofRunSnapshot]:
        safe_run_id = validate_single_path_component(proof_run_id, "proof run ID")
        async with self._lock:
            control = self._runs.get(safe_run_id)
            if control:
                return control.snapshot.model_copy(deep=True)
        return None

    async def stop(
        self,
        proof_run_id: str,
        expected_lifecycle_generation: int,
    ) -> Optional[ProofRunSnapshot]:
        safe_run_id = validate_single_path_component(proof_run_id, "proof run ID")
        async with self._lock:
            control = self._runs.get(safe_run_id)
        if control is None:
            snapshot = await self.get(safe_run_id)
            if snapshot and snapshot.status in {"completed", "stopped", "error"}:
                if snapshot.lifecycle_generation != expected_lifecycle_generation:
                    raise RuntimeError("Proof run lifecycle changed; refresh and retry.")
                return snapshot
            return None
        if control.snapshot.lifecycle_generation != expected_lifecycle_generation:
            raise RuntimeError("Proof run lifecycle changed; refresh and retry.")
        if control.snapshot.status in {"completed", "stopped", "error"}:
            return control.snapshot.model_copy(deep=True)
        control.stop_event.set()
        control.wake_event.set()
        snapshot = await self.update(
            control,
            expected_generation=expected_lifecycle_generation,
            status="stopping",
            stop_requested=True,
            wake_generation=control.snapshot.wake_generation + 1,
        )
        # Cooperative stop checks only run between proof stages.  Actively
        # cancel the driver so an in-flight provider request is interrupted
        # immediately instead of making Stop wait for the model to return.
        task = control.task
        if (
            task is not None
            and not task.done()
            and task is not asyncio.current_task()
        ):
            task.cancel()
        return snapshot

    async def restart_requests(self) -> list[dict]:
        """Active runs Save & Restart can queue again, in the order they were queued.

        Each entry holds the saved check request plus the run's progress, so the
        new run continues its round numbering and empty-round streak.
        """
        async with self._lock:
            controls = list(self._runs.values())
        entries: list[dict] = []
        for control in controls:
            snapshot = control.snapshot
            if (
                control.restart_request is None
                or snapshot.status in TERMINAL_STATUSES
                or control.stop_event.is_set()
            ):
                continue
            entries.append({
                **control.restart_request,
                "source_title": snapshot.source_title,
                "resume_progress": {
                    "last_completed_round": snapshot.last_completed_round,
                    "consecutive_no_discovery_rounds": snapshot.consecutive_no_discovery_rounds,
                    "round_memory": list(control.round_memory),
                    "master_proof_owner": control.master_proof_owner or snapshot.proof_run_id,
                },
            })
        return entries

    async def active_master_proof_owners(self, *, exclude_run_id: str = "") -> set[str]:
        """Master proof owners of the runs still going, other than ``exclude_run_id``."""
        async with self._lock:
            controls = list(self._runs.values())
        return {
            control.master_proof_owner or control.snapshot.proof_run_id
            for control in controls
            if control.snapshot.proof_run_id != exclude_run_id
            and control.snapshot.status not in TERMINAL_STATUSES
            and not control.stop_event.is_set()
        }

    async def shutdown_all(self) -> None:
        """Stop and fully drain every current-process manual proof run."""
        async with self._lock:
            controls = list(self._runs.values())
        for control in controls:
            control.stop_event.set()
            control.wake_event.set()
            if control.task is not None and not control.task.done():
                control.task.cancel()
        tasks = [
            control.task
            for control in controls
            if control.task is not None
        ]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        for control in controls:
            await self.cleanup(control)


proof_run_manager = ProofRunManager()
