"""
Proof database, Lean 4 status, manual proof checks, and certificate export routes.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import time
import uuid
import weakref
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Awaitable, Callable, Dict, List, Literal, Optional, Tuple, get_args

from fastapi import APIRouter, HTTPException, Query, Response
from fastapi.responses import JSONResponse, PlainTextResponse

from backend.api.provider_failure_reset import defer_provider_failure_reset
from backend.api.routes import websocket
from backend.aggregator.core.coordinator import coordinator
from backend.aggregator.memory.event_log import event_log
from backend.aggregator.memory.shared_training import (
    append_proof_to_manual_shared_training,
    load_manual_aggregator_prompt,
    shared_training_memory,
)
from backend.autonomous.core.autonomous_coordinator import autonomous_coordinator
from backend.autonomous.core.proof_verification_stage import ProofVerificationStage
from backend.autonomous.core.proof_round_driver import (
    ContinuousPruningPolicy,
    OneRoundPolicy,
    ProofRoundDriver,
    summarize_round_result,
)
from backend.autonomous.core.proof_run_manager import (
    ACTIVITY_REPLAY_PAGE_LIMIT,
    CONTINUOUS_NO_DISCOVERY_ROUND_LIMIT,
    NO_DISCOVERY_LIMIT_TERMINAL_REASON,
    ROUND_OUTCOME_COMPLETED,
    ROUND_OUTCOME_ERROR,
    ROUND_OUTCOME_FATAL_STOP,
    ProofRunControl,
    ProofRunSourceInvalidError,
    proof_run_manager,
)
from backend.autonomous.core.proof_pruning_coordinator import ProofPruningCoordinator
from backend.autonomous.memory.brainstorm_memory import BrainstormMemory, brainstorm_memory
from backend.autonomous.memory.paper_library import PaperLibrary, paper_library
from backend.autonomous.memory.proof_database import ProofDatabase, manual_proof_database, proof_database
from backend.autonomous.memory.proof_database import (
    PROOF_LIBRARY_CATEGORIES,
    is_duplicate_novel_tier,
    is_not_novel_tier,
    is_prompt_injection_novel_tier,
    normalize_proof_library_category,
)
from backend.autonomous.memory.research_metadata import research_metadata
from backend.autonomous.memory.session_manager import session_manager
from backend.compiler.core.compiler_coordinator import compiler_coordinator
from backend.compiler.memory.manual_prompt import load_manual_compiler_prompt
from backend.compiler.memory.outline_memory import outline_memory
from backend.compiler.memory.paper_memory import paper_memory
from backend.shared.api_client_manager import RetryableProviderError, api_client_manager
from backend.shared.config import system_config
from backend.shared.context_overflow import (
    CONTEXT_OVERFLOW_RESOLUTION,
    CONTEXT_OVERFLOW_STOP_MESSAGE,
    CONTEXT_OVERFLOW_STOP_REASON,
    context_overflow_model_payload,
)
from backend.shared.lean4_client import (
    LeanWorkspaceRepairRequiredError,
    clear_lean4_client,
    close_lean4_client,
    get_lean4_client,
    initialize_lean4_client,
)
from backend.shared.models import (
    DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH,
    HypothesisProbeResult,
    HypothesisStatus,
    CurrentProofListResponse,
    ModelConfig,
    ProofAttemptFeedback,
    ProofCheckRequest,
    ProofCheckSourceType,
    ProofCertificateResponse,
    ProofCandidate,
    ProofLiveContextMutationRequest,
    ProofLiveContextMutationResponse,
    ProofLiveContextBulkMutationRequest,
    ProofLiveContextBulkMutationResponse,
    ProofLiveContextBulkMutationResult,
    ProofLibraryEntry,
    ProofLibraryResponse,
    MasterProofBundleDeclaration,
    MasterProofBundleResponse,
    MasterProofBundleStep,
    MasterProofSummary,
    ProofNoveltyGroupMember,
    ProofNoveltyGroupResponse,
    ProofStageResult,
    ProofRunActivityResponse,
    ProofRunQueueResponse,
    ProofRunCollectionResponse,
    ProofRunSnapshot,
    ProofRunSourceLookupResponse,
    ProofRunStopRequest,
    ProofRoleConfigSnapshot,
    ProofRuntimeConfigSnapshot,
    ProofSettingsUpdateRequest,
    ProofStatusResponse,
)
from backend.shared.manual_proof_context import get_manual_proof_context_lock
from backend.shared.model_error_utils import (
    is_non_retryable_model_error,
    is_transient_model_call_error,
)
from backend.shared.path_safety import resolve_path_within_root, validate_single_path_component
from backend.shared.openrouter_client import FreeModelExhaustedError
from backend.shared.provider_errors import ProviderRepairRequiredError
from backend.shared.provider_pause import is_provider_credit_pause_error
from backend.shared.provider_route_identity import (
    route_identity_from_error,
    with_route_identity,
)
from backend.shared.proof_search.assistant_coordinator import assistant_proof_search_coordinator
from backend.shared.proof_search.assistant_models import AssistantTargetSnapshot
from backend.shared.proof_search.search_service import proof_search_service
from backend.shared.runtime_settings import (
    RuntimeSettingsError,
    reconcile_lean4_runtime_state,
    save_proof_runtime_settings,
)
from backend.shared.sleep_inhibitor import sleep_inhibitor
from backend.shared.smt_client import clear_smt_client, get_smt_client

logger = logging.getLogger(__name__)


_HYPOTHESIS_STATUSES = frozenset(get_args(HypothesisStatus))
_HYPOTHESIS_PROBE_RESULTS = frozenset(get_args(HypothesisProbeResult))

router = APIRouter(prefix="/api/proofs", tags=["proofs"])

MANUAL_AGGREGATOR_SOURCE_ID = "manual_aggregator"
MANUAL_COMPILER_CURRENT_SOURCE_ID = "manual_compiler_current"
PROOF_SCOPE_AUTONOMOUS = "autonomous"
PROOF_SCOPE_MANUAL = "manual"
ProofLibraryCategory = Literal["novel", "duplicate_novel", "not_novel", "all"]
_manual_proof_run_lock = asyncio.Lock()
_LEAN_STATUS_STARTING_LOG_INTERVAL_SECONDS = 60.0
_last_lean_status_starting_log_at = 0.0
_LEAN_SETUP_RETRY_NOTICE = "Starting a proof check retries Lean 4 setup first, so no restart is needed."
_ASSISTANT_MANUAL_SOURCE_SUMMARY_CHARS = 8000
ProofAppendCallback = Callable[[object], Awaitable[bool]]


@dataclass(frozen=True)
class ProofSourceAdapter:
    """Resolved proof source and every storage behavior bound to its identity."""

    source_type: str
    source_id: str
    source_title: str
    source_content: str
    user_prompt: str
    canonical_user_prompt: str
    proof_database: ProofDatabase
    proof_store_id: str
    scope: str
    writable: bool
    append_to_source: bool
    append_proof_callback: Optional[ProofAppendCallback]
    source_path: Optional[Path] = None
    # The source content is the run's only proof context: no verified-proofs
    # list in its prompts and no Assistant proof memory (a proof-set source).
    isolated_proof_context: bool = False

    async def fingerprint(self) -> str:
        """Fingerprint the current physical boundary for future loop re-resolution."""
        parts = [
            self.source_type,
            self.source_id,
            self.proof_store_id,
            str(self.writable),
            hashlib.sha256(self.source_content.encode("utf-8")).hexdigest(),
        ]
        if self.source_path is not None:
            try:
                stat = await asyncio.to_thread(self.source_path.stat)
            except FileNotFoundError:
                parts.append("source:missing")
            else:
                parts.append(f"source:{stat.st_dev}:{stat.st_ino}:{stat.st_size}:{stat.st_mtime_ns}")
        return hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()


def _log_lean_status_starting_up(detail: str) -> None:
    """Avoid noisy startup warnings while Lean is bootstrapping its workspace."""
    global _last_lean_status_starting_log_at
    now = time.monotonic()
    if now - _last_lean_status_starting_log_at < _LEAN_STATUS_STARTING_LOG_INTERVAL_SECONDS:
        return
    _last_lean_status_starting_log_at = now
    logger.info(
        "Lean 4 is still starting up; proof status will become ready after workspace bootstrap completes. %s",
        detail,
    )


async def _invalidate_pruned_proof_context(
    proof_id: str,
    *,
    scoped_proof_database: ProofDatabase,
    owning_run_id: str,
) -> None:
    """Invalidate Assistant state and rebuild the derived human/search index.

    The live brainstorm refresh applies only when the pruning run is the current
    Autonomous session (or no session is active): a check pinned to an earlier
    session shares plain topic IDs with the current one.
    """
    assistant_proof_search_coordinator.invalidate_live_context_occurrence(proof_id)
    active_session_id = _active_autonomous_session_id()
    if not active_session_id or owning_run_id == active_session_id:
        try:
            updated = await scoped_proof_database.get_proof(proof_id)
        except Exception as exc:
            updated = None
            logger.warning(
                "Could not read pruned proof %s: %s",
                str(proof_id)[:120],
                type(exc).__name__,
            )
        if updated is not None:
            asyncio.create_task(
                _refresh_active_brainstorm_projection(
                    proof=updated,
                    requesting_run_id=owning_run_id,
                )
            )
    try:
        await proof_search_service.rebuild_index()
    except Exception as exc:
        logger.warning(
            "Proof-search refresh failed after automatic prune %s: %s",
            str(proof_id)[:120],
            str(exc)[:240],
        )


async def _refresh_active_brainstorm_projection(
    *,
    proof,
    requesting_run_id: str,
) -> None:
    """Refresh live Aggregator RAG when a linked inline proof changes visibility."""
    if str(getattr(proof, "source_type", "") or "") != "brainstorm":
        return
    source_id = str(getattr(proof, "source_id", "") or "").strip()
    if not source_id:
        return
    candidates = [coordinator, autonomous_coordinator._brainstorm_aggregator]
    for candidate in candidates:
        if candidate is None:
            continue
        try:
            if await candidate.refresh_live_context_projection(
                source_id=source_id,
                requesting_run_id=requesting_run_id,
            ):
                return
        except Exception as exc:
            logger.warning(
                "Brainstorm context refresh failed after proof mutation %s: %s",
                str(getattr(proof, "proof_id", ""))[:120],
                str(exc)[:240],
            )
    if source_id == MANUAL_AGGREGATOR_SOURCE_ID and compiler_coordinator.is_running:
        try:
            from backend.compiler.core.compiler_rag_manager import compiler_rag_manager
            await compiler_rag_manager.refresh_aggregator_live_context_projection()
        except Exception as exc:
            logger.warning(
                "Compiler Aggregator-context refresh failed after proof mutation %s: %s",
                str(getattr(proof, "proof_id", ""))[:120],
                str(exc)[:240],
            )


def _manual_proof_history_root() -> Path:
    return Path(system_config.data_dir) / "manual_proof_runs"


def _is_non_appending_manual_source(request: ProofCheckRequest) -> bool:
    return (
        (request.source_type == "brainstorm" and request.source_id == MANUAL_AGGREGATOR_SOURCE_ID)
        or (request.source_type == "paper" and request.source_id == MANUAL_COMPILER_CURRENT_SOURCE_ID)
    )


async def _append_manual_aggregator_proof(proof_record) -> bool:
    """Append a manual Aggregator proof to the manual DB, even if another mode moved the singleton path."""
    return await append_proof_to_manual_shared_training(proof_record)


# Two proof checks may append to the current manual Compiler paper at once; the
# read-modify-write below must not lose either proof.
_manual_compiler_proof_append_lock = asyncio.Lock()


async def _append_manual_compiler_current_proof(proof_record) -> bool:
    """Append a user-triggered proof to the current manual Compiler paper."""
    async with _manual_compiler_proof_append_lock:
        current_paper = await paper_memory.get_paper()
        if not current_paper.strip():
            return False
        updated_paper = paper_library.attach_verified_proofs_to_content(
            current_paper,
            proof_record,
            "the current manual Compiler paper",
        )
        if updated_paper == current_paper:
            return True
        await paper_memory.update_paper(updated_paper)
        return True


def _manual_append_callback(request: ProofCheckRequest):
    if request.source_type == "brainstorm" and request.source_id == MANUAL_AGGREGATOR_SOURCE_ID:
        return _append_manual_aggregator_proof
    if request.source_type == "paper" and request.source_id == MANUAL_COMPILER_CURRENT_SOURCE_ID:
        return _append_manual_compiler_current_proof
    return None


def _is_manual_aggregator_request(request: ProofCheckRequest) -> bool:
    return request.source_type == "brainstorm" and request.source_id == MANUAL_AGGREGATOR_SOURCE_ID


def _manual_aggregator_proof_event_message(event_type: str, data: dict) -> str:
    target = (
        data.get("theorem_name")
        or data.get("proof_label")
        or data.get("theorem_id")
        or data.get("proof_id")
        or "candidate"
    )

    def _compact(value: object, limit: int = 1200) -> str:
        cleaned = " ".join(str(value or "").split())
        if not cleaned:
            return ""
        return cleaned[:limit] + ("..." if len(cleaned) > limit else "")

    def _lean_response() -> str:
        if data.get("lean_response"):
            response = _compact(data.get("lean_response"))
            if "timed out after" in response.lower() and "Advanced Settings" not in response:
                response = f"{response} You can change this timeout in Advanced Settings."
            return response
        if data.get("proof_verified") is True:
            return "Lean 4 response: proof verified."
        error = _compact(
            data.get("error_summary") or data.get("error_output") or data.get("reason"),
            limit=1800,
        )
        if error and "timed out after" in error.lower() and "Advanced Settings" not in error:
            error = f"{error} You can change this timeout in Advanced Settings."
        return f"Lean 4 response: {error} - proof not verified." if error else ""

    def _attempt_message(prefix: str) -> str:
        attempt = f", attempt {data.get('attempt')}" if data.get("attempt") else ""
        response = _lean_response()
        base = f"{prefix}: {target}{attempt}"
        return f"{base} - {response}" if response else base

    if event_type == "proof_check_started":
        return "Proof check started for the manual Aggregator database"
    if event_type == "proof_check_no_candidates":
        return (
            "Proof discovery: the model searched for useful novel proof candidates and "
            "found none, so no Lean proof attempts were needed."
        )
    if event_type == "proof_check_candidates_found":
        count = int(data.get("count") or 0)
        subject = "proof candidate" if count == 1 else "proof candidates"
        masters = int(data.get("master_proof_count") or 0)
        note = ""
        if masters:
            note = f" ({masters} as master proof{'' if masters == 1 else 's'}, each built from several steps)"
        resumed = int(data.get("resumed_master_count") or 0)
        if resumed:
            note += (
                f"; {resumed} of them continue{'s' if resumed == 1 else ''} an unfinished "
                f"master proof from its saved steps"
            )
        return f"Proof discovery found {count} {subject}; {count} will be attempted{note}"
    if event_type == "proof_attempt_started":
        return f"Lean proof attempt started: {target}"
    if event_type == "proof_lean_accepted":
        return f"Lean accepted proof: {target}"
    if event_type == "proof_attempt_failed":
        return _attempt_message("Proof attempt failed")
    if event_type == "proof_attempts_exhausted":
        return _attempt_message("Proof attempts exhausted")
    if event_type == "master_proof_progress":
        feedback = _compact(data.get("validator_feedback") or data.get("error_summary"))
        base = f"{target}: {data.get('message') or 'Master proof update.'}"
        return f"{base} Feedback: {feedback}" if feedback else base
    if event_type == "proof_integrity_rejected":
        return f"Proof integrity rejected: {data.get('reason') or data.get('message') or target}"
    if event_type == "proof_verified":
        return f"Proof verified: {target}"
    if event_type == "known_proof_verified":
        return f"Known proof verified: {target}"
    if event_type == "proof_registration_duplicate":
        return f"Duplicate proof reused: {target}"
    if event_type == "novel_proof_discovered":
        return f"Novel proof discovered: {target}"
    if event_type == "proof_dependency_added":
        return f"Proof dependency added: {target}"
    if event_type == "proof_check_complete":
        if data.get("had_error") is True:
            detail = _compact(data.get("message"), limit=1800)
            prefix = "Proof verification encountered an error:"
            if detail.startswith(prefix):
                detail = detail[len(prefix):].strip()
            verified = int(data.get("verified_count") or 0)
            kept = (
                f" after {verified} verified, {data.get('novel_count') or 0} novel"
                if verified > 0
                else ""
            )
            return f"Proof check stopped on an error{kept}" + (
                f": {detail}" if detail else "."
            )
        return f"Proof check complete: {data.get('verified_count') or 0} verified, {data.get('novel_count') or 0} novel"
    round_index = int(data.get("round_index") or data.get("proof_round_index") or 0)
    round_label = f"Round {round_index}" if round_index > 0 else "Proof run"
    if event_type == "proof_run_queued":
        mode = " continuous" if data.get("run_mode") == "loop_with_pruning" else ""
        return f"{round_label} queued in{mode} mode"
    if event_type == "proof_run_round_started":
        return (
            f"{round_label} started. Proof discovery will identify prompt-relevant candidates, "
            "Lean 4 will verify each attempted proof, and accepted proofs may trigger a "
            "non-blocking pruning review."
        )
    if event_type == "proof_run_round_complete":
        round_outcome = data.get("round_outcome")
        if round_outcome == ROUND_OUTCOME_ERROR:
            return (
                f"{round_label} stopped on an error before proof discovery finished, "
                "so no next round will start. The error checkpoint is kept."
            )
        if round_outcome == ROUND_OUTCOME_FATAL_STOP:
            return (
                f"{round_label} stopped before finishing and the proof run is ending; "
                "see the stop reason in the activity."
            )
        candidate_count = data.get("candidate_count")
        if candidate_count is None and round_outcome != ROUND_OUTCOME_COMPLETED:
            return f"{round_label} ended without a usable proof discovery result."
        if candidate_count == 0:
            detail = (
                "Discovery: the model searched for useful novel proof candidates and "
                "found none, so no Lean proof attempts were needed."
            )
            no_discovery_streak = int(
                data.get("consecutive_no_discovery_rounds") or 0
            )
            no_discovery_limit = int(data.get("no_discovery_round_limit") or 0)
            if no_discovery_streak > 0 and no_discovery_limit > 0:
                detail += (
                    f" No candidates found; {no_discovery_streak}/"
                    f"{no_discovery_limit} consecutive no-discovery rounds."
                )
        elif isinstance(candidate_count, int):
            subject = "candidate" if candidate_count == 1 else "candidates"
            detail = f"Discovery found {candidate_count} {subject} for this round."
        else:
            detail = "The round finished its proof discovery and verification work."
        continuation = ""
        if (
            data.get("run_mode") == "loop_with_pruning"
            and data.get("next_round_automatic") is not False
        ):
            no_discovery_limit = int(data.get("no_discovery_round_limit") or 0)
            continuation = (
                " The next round will start automatically; the loop continues until "
                f"you press Stop or {no_discovery_limit} consecutive rounds find no candidates."
                if no_discovery_limit > 0
                else (
                    " The next round will start automatically; the loop continues "
                    "until you press Stop."
                )
            )
        return f"{round_label} complete. {detail}{continuation}"
    # Provider events keep their route identity prefix in the persisted log.
    if event_type in {"proof_retry_scheduled", "proof_retry_started"}:
        retry_message = _compact(data.get("message"), limit=1800) or (
            f"Proof retry {data.get('retry_attempt') or 1} "
            f"{'scheduled' if event_type == 'proof_retry_scheduled' else 'started'}"
        )
        return with_route_identity(retry_message, data)
    if event_type == "proof_run_provider_paused":
        return with_route_identity(f"{round_label} paused for provider credits", data)
    if event_type == "proof_run_provider_resumed":
        return with_route_identity(f"{round_label} resumed after the provider pause", data)
    if event_type == "proof_run_terminal":
        if data.get("terminal_reason") == NO_DISCOVERY_LIMIT_TERMINAL_REASON:
            limit = int(data.get("no_discovery_round_limit") or 10)
            return (
                f"Proof run completed after {limit} consecutive rounds found no useful "
                "novel proof candidates. The search finished normally; start a new loop "
                "if you want to continue searching."
            )
        error_detail = _compact(
            data.get("last_error_summary") or data.get("error_detail"),
            limit=1800,
        )
        if error_detail:
            return f"Proof run ended: {error_detail}"
        reason = data.get("terminal_reason") or "completed"
        return f"Proof run ended: {reason}"
    return f"Proof event: {event_type}"


def _candidate_count_for_no_discovery_streak(
    result: ProofStageResult,
) -> Optional[int]:
    """Reset on discovery, but count an empty round only when it completed validly."""
    if result.total_candidates > 0:
        return result.total_candidates
    if result.had_error or result.fatal_stop_reason:
        return None
    return 0


async def _broadcast_manual_aggregator_proof_event(event_type: str, data: dict) -> None:
    """Broadcast and durably log manual Aggregator proof activity."""
    enriched_data = {
        **(data or {}),
        "manual_event_id": f"manual-aggregator-proof-{uuid.uuid4().hex}",
    }
    await websocket.broadcast_event(event_type, enriched_data)
    try:
        await event_log.add_event(
            event_type,
            _manual_aggregator_proof_event_message(event_type, enriched_data),
            enriched_data,
        )
    except Exception as exc:
        logger.warning("Failed to persist manual Aggregator proof event %s: %s", event_type, exc)


def _get_scoped_proof_database(scope: str = PROOF_SCOPE_AUTONOMOUS) -> ProofDatabase:
    normalized = (scope or PROOF_SCOPE_AUTONOMOUS).strip().lower()
    if normalized == PROOF_SCOPE_MANUAL:
        return manual_proof_database
    if normalized != PROOF_SCOPE_AUTONOMOUS:
        raise HTTPException(status_code=400, detail="Proof scope must be 'autonomous' or 'manual'.")
    return proof_database


def _normalize_proof_response_provenance(proof) -> dict:
    """Normalize legacy provenance at response time without mutating stored records."""
    if hasattr(proof, "model_dump"):
        payload = proof.model_dump(mode="json")
    else:
        payload = dict(proof or {})
    run_id = str(payload.get("run_id") or payload.get("session_id") or "").strip()
    if not run_id:
        source_type = str(payload.get("source_type") or "proof").strip()
        source_id = str(payload.get("source_id") or payload.get("proof_id") or "legacy").strip()
        run_id = f"legacy:{source_type}:{source_id}"
    payload["run_id"] = run_id
    payload["user_prompt"] = str(
        payload.get("user_prompt")
        or payload.get("source_title")
        or payload.get("theorem_statement")
        or ""
    )
    tier = str(payload.get("novelty_tier") or "").strip().lower()
    if not tier:
        tier = "novel_formulation" if bool(payload.get("novel")) else "not_novel"
    payload["novelty_tier"] = tier
    payload["novelty_scope"] = str(payload.get("novelty_scope") or "standalone")
    payload["novelty_group_claim"] = str(payload.get("novelty_group_claim") or "")
    payload["novelty_group_proof_ids"] = list(
        payload.get("novelty_group_proof_ids") or []
    )
    payload["novelty_group_anchor_proof_ids"] = list(
        payload.get("novelty_group_anchor_proof_ids") or []
    )
    payload["independent_novelty_tier"] = str(
        payload.get("independent_novelty_tier") or tier
    )
    payload["independent_novelty_reasoning"] = str(
        payload.get("independent_novelty_reasoning")
        or payload.get("novelty_reasoning")
        or ""
    )
    hypothesis_status = str(payload.get("hypothesis_status") or "")
    payload["hypothesis_status"] = (
        hypothesis_status if hypothesis_status in _HYPOTHESIS_STATUSES else ""
    )
    payload["hypothesis_status_reason"] = (
        str(payload.get("hypothesis_status_reason") or "") if payload["hypothesis_status"] else ""
    )
    hypothesis_probe = str(payload.get("hypothesis_probe") or "")
    payload["hypothesis_probe"] = (
        hypothesis_probe if hypothesis_probe in _HYPOTHESIS_PROBE_RESULTS else ""
    )
    payload["live_context_status"] = str(
        payload.get("live_context_status") or "active"
    )
    payload["live_context_owner_run_id"] = str(
        payload.get("live_context_owner_run_id") or ""
    )
    payload["live_context_prune_reason"] = str(
        payload.get("live_context_prune_reason") or ""
    )
    payload["live_context_prune_validator_reasoning"] = str(
        payload.get("live_context_prune_validator_reasoning") or ""
    )
    payload["live_context_prune_trigger_reasons"] = list(
        payload.get("live_context_prune_trigger_reasons") or []
    )
    return payload


def _annotate_novelty_group_memberships(proofs: list) -> list[dict]:
    """Project group-anchor backlinks without changing independent member ranks."""
    normalized = [_normalize_proof_response_provenance(proof) for proof in proofs]
    by_run_and_id = {
        (proof["run_id"], str(proof.get("proof_id") or "")): proof
        for proof in normalized
        if str(proof.get("proof_id") or "")
    }
    for anchor in normalized:
        if anchor.get("novelty_scope") != "group":
            continue
        anchor_id = str(anchor.get("proof_id") or "")
        member_ids = list(dict.fromkeys([
            *list(anchor.get("novelty_group_proof_ids") or []),
            anchor_id,
        ]))
        anchor["novelty_group_proof_ids"] = member_ids
        for member_id in member_ids:
            member = by_run_and_id.get((anchor["run_id"], member_id))
            if member is None:
                continue
            backlinks = list(member.get("novelty_group_anchor_proof_ids") or [])
            if anchor_id not in backlinks:
                backlinks.append(anchor_id)
            member["novelty_group_anchor_proof_ids"] = backlinks
    return normalized


def _resolve_novelty_group_anchor(
    proofs: list[dict],
    requested_proof_id: str,
) -> dict:
    """Resolve a group anchor from either the anchor or one unambiguous member."""
    direct = next(
        (
            proof
            for proof in proofs
            if proof.get("proof_id") == requested_proof_id
            and proof.get("novelty_scope") == "group"
        ),
        None,
    )
    if direct is not None:
        return direct
    matches = [
        proof
        for proof in proofs
        if proof.get("novelty_scope") == "group"
        and requested_proof_id in (proof.get("novelty_group_proof_ids") or [])
    ]
    if not matches:
        raise HTTPException(
            status_code=404,
            detail="This proof has no finite novelty-ranked proof group.",
        )
    if len(matches) > 1:
        raise HTTPException(
            status_code=409,
            detail={
                "message": "This proof belongs to multiple novelty-ranked groups; select a group anchor.",
                "group_anchor_proof_ids": [
                    str(match.get("proof_id") or "") for match in matches
                ],
            },
        )
    return matches[0]


def _get_request_proof_database(request: ProofCheckRequest) -> ProofDatabase:
    if (
        (request.source_type == "brainstorm" and request.source_id == MANUAL_AGGREGATOR_SOURCE_ID)
        or (request.source_type == "paper" and request.source_id == MANUAL_COMPILER_CURRENT_SOURCE_ID)
    ):
        return manual_proof_database
    return proof_database


def _safe_path_label(path_value: str) -> str:
    """Return a display-safe basename instead of an absolute local path."""
    text = str(path_value or "").strip()
    if not text:
        return ""
    try:
        return Path(text).name or "[configured]"
    except Exception:
        return "[configured]"


async def _get_proof_or_404(proof_id: str, scoped_proof_database: ProofDatabase = proof_database):
    """Load one proof; an unknown or path-unsafe proof ID is a 404, never a 500."""
    try:
        proof = await scoped_proof_database.get_proof(proof_id)
    except ValueError:
        raise HTTPException(status_code=404, detail="Proof not found")
    if proof is None:
        raise HTTPException(status_code=404, detail="Proof not found")
    return proof


async def _get_export_lean_code(
    proof_id: str,
    scoped_proof_database: ProofDatabase = proof_database,
) -> str:
    try:
        return await scoped_proof_database.get_lean_code(proof_id)
    except ValueError:
        raise HTTPException(status_code=404, detail="Proof not found")


def _build_master_proof_bundle(proof: dict, lean_code: str) -> MasterProofBundleResponse:
    """Assemble one master proof's full export from its stored record."""
    from backend.shared.master_proof_context import build_solved_template, list_declarations

    summary = MasterProofSummary.model_validate(proof.get("master_proof") or {})
    declarations = list_declarations(lean_code)
    by_name = {declaration.name: declaration for declaration in declarations}
    step_names = {step.name for step in summary.steps}
    root_name = summary.root_theorem_name or str(proof.get("theorem_name") or "")
    return MasterProofBundleResponse(
        proof_id=str(proof.get("proof_id") or ""),
        run_id=str(proof.get("run_id") or ""),
        theorem_name=str(proof.get("theorem_name") or ""),
        theorem_statement=str(proof.get("theorem_statement") or ""),
        novelty_tier=str(proof.get("novelty_tier") or "not_novel"),
        novelty_reasoning=str(proof.get("novelty_reasoning") or ""),
        master_proof=summary,
        # The export outlines every declaration one layer deep, with no budget.
        solved_template=build_solved_template(lean_code, summary, budget_chars=0),
        steps=[
            MasterProofBundleStep(
                **step.model_dump(),
                lean_code=by_name[step.name].text if step.name in by_name else "",
            )
            for step in summary.steps
        ],
        supporting_declarations=[
            MasterProofBundleDeclaration(
                name=declaration.name, kind=declaration.kind, lean_code=declaration.text
            )
            for declaration in declarations
            if declaration.name not in step_names and declaration.name != root_name
        ],
        lean_code=lean_code,
    )


async def _master_proof_bundle_response(proof: dict, lean_code: str) -> JSONResponse:
    if str(proof.get("proof_kind") or "") != "master_proof":
        raise HTTPException(status_code=404, detail="This proof is not a master proof.")
    payload = await asyncio.to_thread(_build_master_proof_bundle, proof, lean_code)
    proof_id = str(proof.get("proof_id") or "proof")
    return JSONResponse(
        content=payload.model_dump(mode="json"),
        headers={"Content-Disposition": f'attachment; filename="{proof_id}_master_proof.json"'},
    )


async def _get_archived_export(
    session_id: str,
    proof_id: str,
    scope: str,
) -> tuple[dict, str]:
    normalized_scope = (scope or PROOF_SCOPE_AUTONOMOUS).strip().lower()
    if normalized_scope == PROOF_SCOPE_MANUAL:
        payload = await manual_proof_database.get_library_proof_from_history(
            _manual_proof_history_root(), session_id, proof_id
        )
    elif normalized_scope == PROOF_SCOPE_AUTONOMOUS:
        payload = await proof_database.get_library_proof(session_id, proof_id)
    else:
        raise HTTPException(status_code=400, detail="Proof scope must be 'autonomous' or 'manual'.")
    if payload is None:
        raise HTTPException(status_code=404, detail="Proof not found")
    normalized = _normalize_proof_response_provenance(payload)
    return normalized, str(normalized.get("lean_code") or "")


def _build_model_config(role: ProofRoleConfigSnapshot) -> ModelConfig:
    return ModelConfig(
        provider=role.provider,
        model_id=role.model_id,
        openrouter_model_id=role.model_id if role.provider == "openrouter" else None,
        openrouter_provider=role.openrouter_provider,
        openrouter_reasoning_effort=role.openrouter_reasoning_effort,
        lm_studio_fallback_id=role.lm_studio_fallback_id,
        context_window=role.context_window,
        max_output_tokens=role.max_output_tokens,
        supercharge_enabled=role.supercharge_enabled,
        supercharge_acceptance_depth=role.supercharge_acceptance_depth,
        temperature=role.temperature,
        max_call_seconds=role.max_call_seconds,
    )


def _proof_role_limits_error(role: ProofRoleConfigSnapshot, subject: str) -> Optional[str]:
    """Context/output problem of one proof role, naming it as ``subject``."""
    try:
        context_window = int(role.context_window)
        max_output_tokens = int(role.max_output_tokens)
    except (TypeError, ValueError):
        context_window = max_output_tokens = 0
    if context_window <= 0 or max_output_tokens <= 0:
        return (
            f"{subject} context window and max output tokens must be "
            "configured as positive integers."
        )
    if max_output_tokens >= context_window:
        return f"{subject} max output tokens must be smaller than its context window."
    return None


def _runtime_snapshot_validation_error(snapshot: ProofRuntimeConfigSnapshot) -> Optional[str]:
    roles = {
        "brainstorm": snapshot.brainstorm,
        "paper": snapshot.paper,
        "validator": snapshot.validator,
    }
    for label, role in roles.items():
        if not role.model_id:
            return f"Proof runtime model configuration is missing a model for {label}."
        limits_error = _proof_role_limits_error(role, f"Proof runtime {label}")
        if limits_error:
            return limits_error
    return None


def _get_request_runtime_snapshot(request: Optional[ProofCheckRequest]) -> Optional[ProofRuntimeConfigSnapshot]:
    if not request or not request.proof_runtime_config:
        return None

    try:
        snapshot = ProofRuntimeConfigSnapshot(**request.proof_runtime_config)
    except Exception as exc:
        logger.error("Manual proof runtime config from request is invalid: %s", exc)
        raise HTTPException(
            status_code=400,
            detail="Manual proof runtime model configuration is invalid.",
        )
    validation_error = _runtime_snapshot_validation_error(snapshot)
    if validation_error:
        raise HTTPException(status_code=400, detail=validation_error)
    return snapshot


def _checked_override_role(
    override: ProofRoleConfigSnapshot,
    missing_detail: str,
    subject: str,
) -> ProofRoleConfigSnapshot:
    override = override.model_copy(update={"model_id": override.model_id.strip()})
    if not override.model_id:
        raise HTTPException(status_code=400, detail=missing_detail)
    limits_error = _proof_role_limits_error(override, subject)
    if limits_error:
        raise HTTPException(status_code=400, detail=limits_error)
    return override


def _apply_proof_model_override(
    snapshot: ProofRuntimeConfigSnapshot,
    request: ProofCheckRequest,
) -> ProofRuntimeConfigSnapshot:
    """Use the request's per-run proof, selection, and Validator models.

    A proof model replaces only the brainstorm and paper slots (the Rigor &
    Proofs proof solver, which also proposes pruning); a selection model
    replaces only the selection slot (choosing which proofs to attempt); a
    Validator model replaces only the validator slot. The Assistant and any
    backup proof models stay as configured.
    """
    update: Dict[str, ProofRoleConfigSnapshot] = {}
    if request.proof_model_override is not None:
        proof_role = _checked_override_role(
            request.proof_model_override,
            "Choose a model for this proof run.",
            "This proof run's model",
        )
        update["brainstorm"] = proof_role.model_copy(deep=True)
        update["paper"] = proof_role.model_copy(deep=True)
    if request.selection_model_override is not None:
        update["selection"] = _checked_override_role(
            request.selection_model_override,
            "Choose a model to select this proof run's proofs.",
            "This proof run's proof selection model",
        ).model_copy(deep=True)
    if request.validator_model_override is not None:
        update["validator"] = _checked_override_role(
            request.validator_model_override,
            "Choose a Validator model for this proof run.",
            "This proof run's Validator model",
        ).model_copy(deep=True)
        if not snapshot.assistant.model_id:
            # Assistant falls back to the Validator slot; keep that on the usual Validator.
            update["assistant"] = snapshot.validator.model_copy(deep=True)
    if not update:
        return snapshot
    return snapshot.model_copy(update=update)


def _request_no_discovery_round_limit(request: ProofCheckRequest) -> Optional[int]:
    """Continuous-run stop limit: the default when unset, None (no limit) for 0."""
    if request.no_discovery_round_limit is None:
        return CONTINUOUS_NO_DISCOVERY_ROUND_LIMIT
    return request.no_discovery_round_limit or None


def _role_config_from_model_config(config: Optional[ModelConfig]) -> ProofRoleConfigSnapshot:
    if config is None:
        return ProofRoleConfigSnapshot()
    return ProofRoleConfigSnapshot(
        provider=config.provider,
        model_id=config.model_id,
        openrouter_provider=config.openrouter_provider,
        openrouter_reasoning_effort=config.openrouter_reasoning_effort,
        lm_studio_fallback_id=config.lm_studio_fallback_id,
        context_window=config.context_window,
        max_output_tokens=config.max_output_tokens,
        supercharge_enabled=config.supercharge_enabled,
        supercharge_acceptance_depth=config.supercharge_acceptance_depth,
        temperature=config.temperature,
        max_call_seconds=config.max_call_seconds,
    )


def _get_active_manual_runtime_snapshot(request: ProofCheckRequest) -> Optional[ProofRuntimeConfigSnapshot]:
    """Build proof runtime settings from the active manual mode, never from autonomous presets."""
    if request.source_type == "brainstorm" and request.source_id == MANUAL_AGGREGATOR_SOURCE_ID:
        if not coordinator.submitter_configs or not coordinator.validator_model:
            return None

        first_submitter = coordinator.submitter_configs[0]
        submitter_role = ProofRoleConfigSnapshot(
            provider=first_submitter.provider,
            model_id=first_submitter.model_id,
            openrouter_provider=first_submitter.openrouter_provider,
            openrouter_reasoning_effort=first_submitter.openrouter_reasoning_effort,
            lm_studio_fallback_id=first_submitter.lm_studio_fallback_id,
            context_window=first_submitter.context_window,
            max_output_tokens=first_submitter.max_output_tokens,
            supercharge_enabled=first_submitter.supercharge_enabled,
            supercharge_acceptance_depth=first_submitter.supercharge_acceptance_depth,
            temperature=first_submitter.temperature,
            max_call_seconds=first_submitter.max_call_seconds,
        )
        validator_role = ProofRoleConfigSnapshot(
            provider=coordinator.validator_provider,
            model_id=coordinator.validator_model,
            openrouter_provider=coordinator.validator_openrouter_provider,
            openrouter_reasoning_effort=coordinator.validator_openrouter_reasoning_effort,
            lm_studio_fallback_id=coordinator.validator_lm_studio_fallback,
            context_window=coordinator.validator_context_window,
            max_output_tokens=coordinator.validator_max_tokens,
            supercharge_enabled=coordinator.validator_supercharge_enabled,
            supercharge_acceptance_depth=getattr(
                coordinator, "validator_supercharge_acceptance_depth", DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH
            ),
            temperature=coordinator.validator_temperature,
            max_call_seconds=coordinator.validator_max_call_seconds,
        )
        return ProofRuntimeConfigSnapshot(
            brainstorm=submitter_role,
            paper=submitter_role,
            validator=validator_role,
            assistant=_role_config_from_model_config(
                api_client_manager.get_role_config("aggregator_assistant")
            ),
        )

    if request.source_type == "paper" and request.source_id == MANUAL_COMPILER_CURRENT_SOURCE_ID:
        rigor_submitter = compiler_coordinator.high_param_submitter
        if rigor_submitter is None or not getattr(rigor_submitter, "model_name", "") or not compiler_coordinator.validator_model:
            return None

        paper_role = ProofRoleConfigSnapshot(
            provider=compiler_coordinator.high_param_provider,
            model_id=rigor_submitter.model_name,
            openrouter_provider=compiler_coordinator.high_param_openrouter_provider,
            openrouter_reasoning_effort=compiler_coordinator.high_param_openrouter_reasoning_effort,
            lm_studio_fallback_id=compiler_coordinator.high_param_lm_studio_fallback,
            context_window=system_config.compiler_high_param_context_window,
            max_output_tokens=system_config.compiler_high_param_max_output_tokens,
            supercharge_enabled=compiler_coordinator.high_param_supercharge_enabled,
            supercharge_acceptance_depth=getattr(
                compiler_coordinator, "high_param_supercharge_acceptance_depth", DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH
            ),
            temperature=getattr(compiler_coordinator, "high_param_temperature", None),
            max_call_seconds=getattr(compiler_coordinator, "high_param_max_call_seconds", None),
        )
        validator_role = ProofRoleConfigSnapshot(
            provider=compiler_coordinator.validator_provider,
            model_id=compiler_coordinator.validator_model,
            openrouter_provider=compiler_coordinator.validator_openrouter_provider,
            openrouter_reasoning_effort=compiler_coordinator.validator_openrouter_reasoning_effort,
            lm_studio_fallback_id=compiler_coordinator.validator_lm_studio_fallback,
            context_window=compiler_coordinator.validator_context_window,
            max_output_tokens=compiler_coordinator.validator_max_tokens,
            supercharge_enabled=compiler_coordinator.validator_supercharge_enabled,
            supercharge_acceptance_depth=getattr(
                compiler_coordinator, "validator_supercharge_acceptance_depth", DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH
            ),
            temperature=getattr(compiler_coordinator, "validator_temperature", None),
            max_call_seconds=getattr(compiler_coordinator, "validator_max_call_seconds", None),
        )
        return ProofRuntimeConfigSnapshot(
            brainstorm=paper_role,
            paper=paper_role,
            validator=validator_role,
            assistant=_role_config_from_model_config(
                api_client_manager.get_role_config("compiler_assistant")
            ),
        )

    return None


async def _get_runtime_snapshot(request: Optional[ProofCheckRequest] = None) -> Optional[ProofRuntimeConfigSnapshot]:
    if request and _is_non_appending_manual_source(request):
        request_snapshot = _get_request_runtime_snapshot(request)
        # Active manual sources must not borrow autonomous proof settings.
        # Prefer the backend's live manual runtime so stale browser/localStorage
        # snapshots cannot override the roles that actually produced the source.
        active_manual_snapshot = _get_active_manual_runtime_snapshot(request)
        if active_manual_snapshot is not None:
            return active_manual_snapshot
        return request_snapshot

    request_snapshot = _get_request_runtime_snapshot(request)
    if request_snapshot is not None:
        return request_snapshot

    if request and _session_source_parts(request) is not None:
        # A historical source must never inherit the currently active session's routes.
        import json
        session_id, _ = request.source_id.split(":", 1)
        session_dir = _history_session_dir(session_id)
        if session_dir is None:
            return None
        metadata_path = session_dir / "session_metadata.json"
        try:
            metadata = json.loads(await asyncio.to_thread(metadata_path.read_text, encoding="utf-8"))
            stored = metadata.get("proof_runtime_config")
            return ProofRuntimeConfigSnapshot.model_validate(stored) if stored else None
        except (OSError, ValueError, TypeError):
            return None

    snapshot_dict = autonomous_coordinator.get_proof_runtime_config()
    if not snapshot_dict:
        snapshot_dict = await research_metadata.get_proof_runtime_config()
    if not snapshot_dict:
        return None

    try:
        return ProofRuntimeConfigSnapshot(**snapshot_dict)
    except Exception as exc:
        logger.error("Stored proof runtime config is invalid: %s", exc)
        return None


async def _get_manual_check_status() -> Tuple[bool, str]:
    if not system_config.lean4_enabled:
        return False, "Lean 4 proof checks are disabled."

    snapshot = await _get_runtime_snapshot()
    if snapshot is None:
        return False, "No proof runtime model configuration is available yet. Start autonomous research once before using manual proof checks."

    validation_error = _runtime_snapshot_validation_error(snapshot)
    if validation_error:
        return False, validation_error

    return True, ""


def _manual_proof_role_suffix(source_type: str, proof_run_id: str = "") -> str:
    from backend.autonomous.agents.proof_pruning_agent import proof_run_role_suffix

    suffix = f"manual_{source_type}"
    if proof_run_id:
        suffix = f"{suffix}_{proof_run_role_suffix('manual', proof_run_id)}"
    return suffix


_MANUAL_PROOF_ROLE_KINDS = (
    "identification",
    "lemma_search",
    "formalization",
    "novelty",
    "candidate_list_validator",
    "prune_proposer",
    "prune_validator",
)


def _manual_proof_role_ids(source_type: str, proof_run_id: str = "") -> list[str]:
    suffix = _manual_proof_role_suffix(source_type, proof_run_id)
    return [f"autonomous_proof_{kind}_{suffix}" for kind in _MANUAL_PROOF_ROLE_KINDS]


RESTART_PROOF_LOOP_REASON = "closed when a proof check was started with Restart proof loop"


async def _old_round_master_proofs(
    proof_database: Any,
    *,
    run_id: str,
    source_type: str,
    source_id: str,
    owner: str,
    replayed: bool,
    busy_owners: set[str],
) -> list[Any]:
    """The unfinished master proofs of the stopped check this one continues.

    A check queued again by Save & Restart continues only its own (``owner``).
    Otherwise it continues the most recently saved stopped check on this source:
    master proofs a still-running check owns, or saved before owners were
    recorded, are left alone. None are offered while master proofs are off.
    """
    from backend.autonomous.core.master_proof import MasterProofStore
    from backend.shared.proof_kind_policy import ProofKindPolicy

    if not ProofKindPolicy.from_config().master:
        return []
    directory_getter = getattr(proof_database, "get_master_proofs_dir", None)
    if directory_getter is None or not run_id:
        return []
    states = await MasterProofStore(directory_getter()).list_unfinished(
        run_id=run_id,
        source_type=source_type,
        source_id=source_id,
    )
    if replayed:
        return [state for state in states if state.owner_run_id == owner]
    stopped = [
        state
        for state in states
        if state.owner_run_id and state.owner_run_id not in busy_owners
    ]
    if not stopped:
        return []
    # Oldest saved first, so the last one belongs to the most recent stopped check.
    newest_owner = stopped[-1].owner_run_id
    return [state for state in stopped if state.owner_run_id == newest_owner]


async def _close_master_proofs(proof_database: Any, states: list[Any]) -> int:
    """Restart proof loop: mark the old round's master proofs failed (files kept)."""
    from backend.autonomous.core.master_proof import MasterProofStore

    if not states:
        return 0
    store = MasterProofStore(proof_database.get_master_proofs_dir())
    for state in states:
        state.status = "failed"
        state.failure_reason = RESTART_PROOF_LOOP_REASON
        await store.save(state)
    return len(states)


def _master_proof_candidates(states: list[Any]) -> list[ProofCandidate]:
    return [
        ProofCandidate(
            theorem_id=f"resumed_master_{state.master_key[:12]}",
            statement=state.statement,
            proposal_kind="master_proof",
        )
        for state in states
    ]


def _proof_selection_role(
    snapshot: ProofRuntimeConfigSnapshot,
    role_config: ProofRoleConfigSnapshot,
) -> ProofRoleConfigSnapshot:
    """The model that chooses which proofs to attempt: the selection slot, else the proof model."""
    return snapshot.selection if snapshot.selection.model_id else role_config


def _configure_manual_roles(
    source_type: str,
    snapshot: ProofRuntimeConfigSnapshot,
    *,
    proof_run_id: str = "",
) -> ProofRoleConfigSnapshot:
    role_config = snapshot.brainstorm if source_type == "brainstorm" else snapshot.paper
    if not role_config.model_id or not snapshot.validator.model_id:
        raise RuntimeError("Manual proof roles are missing a configured submitter or validator model.")
    suffix = _manual_proof_role_suffix(source_type, proof_run_id)
    api_client_manager.configure_role(
        f"autonomous_proof_identification_{suffix}",
        _build_model_config(_proof_selection_role(snapshot, role_config)),
    )
    api_client_manager.configure_role(
        f"autonomous_proof_lemma_search_{suffix}",
        _build_model_config(role_config),
    )
    api_client_manager.configure_role(
        f"autonomous_proof_formalization_{suffix}",
        _build_model_config(role_config),
    )
    api_client_manager.configure_role(
        f"autonomous_proof_novelty_{suffix}",
        _build_model_config(snapshot.validator),
    )
    api_client_manager.configure_role(
        f"autonomous_proof_candidate_list_validator_{suffix}",
        _build_model_config(snapshot.validator),
    )
    proposer_role = snapshot.paper
    api_client_manager.configure_role(
        f"autonomous_proof_prune_proposer_{suffix}",
        _build_model_config(proposer_role),
    )
    api_client_manager.configure_role(
        f"autonomous_proof_prune_validator_{suffix}",
        _build_model_config(snapshot.validator),
    )
    assistant_config = snapshot.assistant if snapshot.assistant.model_id else snapshot.validator
    api_client_manager.configure_role(
        "manual_proof_assistant",
        _build_model_config(assistant_config),
    )
    return role_config


def _manual_proof_route_identity(
    *,
    error: BaseException,
    source_type: str,
    role_config: ProofRoleConfigSnapshot,
) -> Dict[str, str]:
    """Return Live Activity route identity for a manual proof-run provider error.

    The failing role and route come from the typed error when it carries them;
    otherwise the run's proof-solving role settings describe the route under a
    manual-proof pseudo-role.
    """
    from_error = route_identity_from_error(error)
    error_role = str(from_error.get("role_id") or "")
    role_id = (
        error_role
        if error_role and error_role != "unknown"
        else f"manual_proof_{source_type}"
    )
    # Pinning the model role keeps a placeholder error role from relabelling it.
    if from_error.get("provider") or api_client_manager.get_role_config(role_id) is not None:
        return api_client_manager.route_identity_for_role(
            role_id,
            workflow_mode="manual_proof_check",
            error=error,
            model_role_id=role_id,
        )
    return api_client_manager.route_identity_for_role(
        role_id,
        workflow_mode="manual_proof_check",
        error=error,
        model_role_id=role_id,
        model=role_config.model_id,
        provider=role_config.provider,
        configured_host_provider=role_config.openrouter_provider or "",
    )


def _compact_manual_assistant_source(content: str) -> str:
    text = " ".join((content or "").split())
    if len(text) <= _ASSISTANT_MANUAL_SOURCE_SUMMARY_CHARS:
        return text
    return text[:_ASSISTANT_MANUAL_SOURCE_SUMMARY_CHARS].rstrip() + "..."


async def _refresh_manual_assistant_memory(
    *,
    source_type: str,
    source_id: str,
    source_title: str,
    source_content: str,
    user_prompt: str,
    scoped_proof_database: ProofDatabase = manual_proof_database,
) -> None:
    """Schedule Try-to-Prove Assistant memory before proof prompt preflight.

    Manual proof discovery may fail during mandatory-source context validation
    before it reaches ``api_client_manager.generate_completion()``, so the
    normal central Assistant injection hook never fires. This preflight refresh
    keeps the user-triggered proof-check button covered by Assistant memory
    without delaying mandatory proof work.
    """
    if not system_config.agent_conversation_memory_enabled:
        logger.info(
            "Assistant memory preflight skipped for manual proof check %s:%s because Agent Conversation Memory is disabled",
            source_type,
            source_id,
        )
        return

    run_id = await scoped_proof_database.get_live_context_run_id()
    snapshot = AssistantTargetSnapshot(
        workflow_mode="manual_proof_check",
        target_kind="proof_candidate",
        workflow_phase="manual_try_to_prove",
        active_mode="manual_proof_check",
        user_prompt=user_prompt,
        current_prompt_or_topic=source_title,
        current_submission_or_draft=_compact_manual_assistant_source(source_content),
        writing_goal="User-triggered Search For More Mathematical Proofs discovery over the selected source.",
        paper_or_proof_draft_summary=_compact_manual_assistant_source(source_content),
        target_statement=user_prompt or source_title or f"{source_type}:{source_id}",
        formal_sketch=_compact_manual_assistant_source(source_content),
        source_title=source_title,
        source_type=f"manual_{source_type}",
        source_id=source_id,
        run_id=run_id,
        source_titles=[source_title] if source_title else [],
        imports=["Mathlib"],
    )
    logger.info(
        "Assistant memory preflight scheduling for manual proof check %s:%s (%s)",
        source_type,
        source_id,
        source_title or "untitled source",
    )
    target_hash = assistant_proof_search_coordinator.submit_target(snapshot)
    logger.info(
        "Assistant memory preflight scheduled for manual proof check %s:%s (target=%s)",
        source_type,
        source_id,
        target_hash[:12],
    )


async def _prompt_with_verified_proof_context(
    prompt: str,
    scoped_proof_database: ProofDatabase = proof_database,
    requesting_run_id: str = "",
) -> str:
    """Apply proof-library context to a source-specific manual proof prompt."""
    source_prompt = (prompt or "").strip()
    if not source_prompt:
        source_prompt = (await research_metadata.get_user_prompt()).strip()
    if not source_prompt:
        source_prompt = (await research_metadata.get_base_user_prompt()).strip()
    if not requesting_run_id:
        run_id_getter = getattr(
            scoped_proof_database,
            "get_live_context_run_id",
            None,
        )
        if run_id_getter is not None:
            requesting_run_id = await run_id_getter()
    try:
        return scoped_proof_database.inject_into_prompt(
            source_prompt,
            requesting_run_id=requesting_run_id,
        )
    except TypeError as exc:
        if "requesting_run_id" not in str(exc):
            raise
        return scoped_proof_database.inject_into_prompt(source_prompt)


async def _proof_context_run_id(database) -> str:
    getter = getattr(database, "get_live_context_run_id", None)
    if getter is None:
        return ""
    return str(await getter() or "")


def _history_session_dir(session_id: str) -> Optional[Path]:
    """Resolve an existing autonomous history session without creating it."""
    if not session_id:
        return None
    if session_id == "legacy":
        return Path(system_config.data_dir)
    try:
        session_path = resolve_path_within_root(
            Path(system_config.auto_sessions_base_dir),
            session_id,
        )
    except Exception:
        return None
    if not session_path.is_dir():
        return None
    return session_path


# Session proof databases in use, by proofs folder and run. Weak references let
# an idle one go, so a later request reads the store fresh from disk.
_history_proof_databases: "weakref.WeakValueDictionary[Tuple[str, str], ProofDatabase]" = (
    weakref.WeakValueDictionary()
)


def _active_autonomous_session_id() -> str:
    """The Autonomous session the session-following stores point at, if any."""
    if not session_manager.is_session_active:
        return ""
    return str(session_manager.session_id or "").strip()


def _session_source_parts(request: ProofCheckRequest) -> Optional[Tuple[str, str]]:
    """Split a session-qualified ``{session_id}:{item_id}`` source, or None for a plain one."""
    if ":" not in request.source_id:
        return None
    session_id, item_id = request.source_id.split(":", 1)
    return session_id, item_id


def _history_proof_database_for_session(
    session_id: str,
    *,
    require_existing_store: bool = True,
    run_session_id: Optional[str] = None,
) -> Optional[ProofDatabase]:
    """Return a proof database fixed to one session's folder.

    It never follows a later session change, unlike the shared ``proof_database``,
    so a proof check keeps writing to the session it started in. Every object on
    one folder shares that folder's lock and notices the others' index writes.
    ``run_session_id`` is the run the store reports for model-context filtering;
    by default the session itself while it is the active one, as the shared
    store reports it.
    """
    session_dir = _history_session_dir(session_id)
    if session_dir is None:
        return None
    proofs_dir = session_dir / "proofs"
    if require_existing_store and not proofs_dir.exists():
        return None
    if run_session_id is None:
        run_session_id = session_id if session_id == _active_autonomous_session_id() else ""
    key = (str(proofs_dir.resolve(strict=False)), run_session_id)
    history_db = _history_proof_databases.get(key)
    if history_db is None:
        history_db = ProofDatabase()
        history_db.set_base_dir(proofs_dir, session_id=run_session_id)
        _history_proof_databases[key] = history_db
    return history_db


def _requested_proof_session_id(scope: str, session_id: Optional[str]) -> str:
    """Validate a proof route's ``session_id`` query; "" means the active store.

    Only Autonomous stores belong to sessions. An unsafe ID, or one naming no
    Autonomous session folder, is a 404. A route called directly passes its
    ``Query`` default, which means no session.
    """
    requested = session_id.strip() if isinstance(session_id, str) else ""
    normalized = (scope or PROOF_SCOPE_AUTONOMOUS).strip().lower()
    if requested and normalized == PROOF_SCOPE_MANUAL:
        raise HTTPException(
            status_code=400,
            detail="session_id applies only to the autonomous proof scope.",
        )
    if not requested or requested == _active_autonomous_session_id():
        return ""
    try:
        safe_session = validate_single_path_component(requested, "session ID")
        session_dir = resolve_path_within_root(
            Path(system_config.auto_sessions_base_dir), safe_session
        )
    except ValueError:
        raise HTTPException(status_code=404, detail="Session not found")
    if safe_session == "legacy" or not session_dir.is_dir():
        raise HTTPException(status_code=404, detail="Session not found")
    return safe_session


def _proof_database_for_scope(
    scope: str = PROOF_SCOPE_AUTONOMOUS,
    session_id: Optional[str] = None,
) -> ProofDatabase:
    """The proof store a current-store route reads or changes.

    An empty ``session_id``, or the active session's, is the scope's shared
    store. An earlier Autonomous session gets its own pinned store, whose live
    context belongs to that session's run.
    """
    database = _get_scoped_proof_database(scope)
    retired_session_id = _requested_proof_session_id(scope, session_id)
    if not retired_session_id:
        return database
    return _history_proof_database_for_session(
        retired_session_id,
        require_existing_store=False,
        run_session_id=retired_session_id,
    )


def _proof_store_session_id(scope: str, session_id: Optional[str]) -> str:
    """The Autonomous session a scoped store belongs to ("" for manual or none)."""
    if (scope or PROOF_SCOPE_AUTONOMOUS).strip().lower() == PROOF_SCOPE_MANUAL:
        return ""
    return _requested_proof_session_id(scope, session_id) or _active_autonomous_session_id()


async def _session_user_prompt(session_dir: Path) -> str:
    """The user's research prompt recorded in one Autonomous session's metadata."""
    import json

    metadata_path = session_dir / "session_metadata.json"
    try:
        metadata = json.loads(await asyncio.to_thread(metadata_path.read_text, encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return ""
    if not isinstance(metadata, dict):
        return ""
    return str(
        metadata.get("base_user_research_prompt")
        or metadata.get("user_research_prompt")
        or ""
    ).strip()


async def _prompt_with_history_proof_context(
    prompt: str,
    session_id: str,
    requesting_run_id: str = "",
    scoped_proof_database: Optional[ProofDatabase] = None,
) -> str:
    """Apply the selected history session's proof context when available."""
    source_prompt = (prompt or "").strip()
    if not source_prompt:
        source_prompt = (await research_metadata.get_user_prompt()).strip()
    if not source_prompt:
        source_prompt = (await research_metadata.get_base_user_prompt()).strip()

    history_db = scoped_proof_database or _history_proof_database_for_session(session_id)
    if history_db is None:
        try:
            return proof_database.inject_into_prompt(
                source_prompt,
                requesting_run_id=requesting_run_id,
            )
        except TypeError as exc:
            if "requesting_run_id" not in str(exc):
                raise
            return proof_database.inject_into_prompt(source_prompt)
    return history_db.inject_into_prompt(
        source_prompt,
        requesting_run_id=requesting_run_id,
    )


async def _augment_paper_content_with_source_brainstorms(
    paper_content: str,
    source_brainstorm_ids,
    source_brainstorm_memory=None,
    scoped_proof_database: Optional[ProofDatabase] = None,
    requesting_run_id: str = "",
) -> str:
    parts = [f"PAPER CONTENT:\n{(paper_content or '').strip()}"]
    memory = source_brainstorm_memory or brainstorm_memory
    for brainstorm_id in source_brainstorm_ids or []:
        try:
            if hasattr(memory, "get_model_context_content"):
                brainstorm_content = await memory.get_model_context_content(
                    str(brainstorm_id),
                    proof_database=scoped_proof_database,
                    requesting_run_id=requesting_run_id,
                )
            else:
                brainstorm_content = await memory.get_database_content(
                    str(brainstorm_id),
                    strip_proofs=True,
                )
        except Exception as exc:
            logger.debug("Unable to load source brainstorm %s for manual proof check: %s", brainstorm_id, exc)
            continue
        if brainstorm_content:
            parts.append(
                f"SOURCE BRAINSTORM {brainstorm_id}:\n"
                f"{brainstorm_content.strip()}"
            )
    return "\n\n---\n\n".join(part for part in parts if part.strip())


async def _read_manual_aggregator_content(*, formatted: bool = True, strip_proofs: bool = False) -> str:
    """Read the live/manual Aggregator database without mutating its run state."""
    try:
        manual_path = Path(system_config.shared_training_file)
        if Path(shared_training_memory.file_path) == manual_path:
            if strip_proofs:
                content = await shared_training_memory.get_model_context_content(
                    proof_database=manual_proof_database,
                    requesting_run_id=await manual_proof_database.get_live_context_run_id(),
                    source_id=MANUAL_AGGREGATOR_SOURCE_ID,
                    formatted=formatted,
                )
            else:
                content = (
                    await shared_training_memory.get_all_content_formatted()
                    if formatted
                    else await shared_training_memory.get_all_content()
                )
        else:
            content = ""
    except Exception as exc:
        logger.debug("Unable to read manual Aggregator memory: %s", exc)
        content = ""

    if content.strip():
        return content

    try:
        shared_path = Path(system_config.shared_training_file)
        if shared_path.exists():
            content = await asyncio.to_thread(shared_path.read_text, encoding="utf-8")
            if strip_proofs and "=== PROOFS GENERATED FROM THIS BRAINSTORM" in content:
                content = content.split("=== PROOFS GENERATED FROM THIS BRAINSTORM", 1)[0].rstrip()
            return content
    except Exception as exc:
        logger.debug("Unable to read manual Aggregator file: %s", exc)
    return ""


async def _manual_aggregator_prompt() -> str:
    try:
        prompt = (coordinator.validator.user_prompt if coordinator.validator else "") or ""
    except Exception:
        prompt = ""
    if prompt.strip():
        return prompt
    return await load_manual_aggregator_prompt()


async def _resolve_manual_aggregator_source(
    scoped_proof_database: ProofDatabase = manual_proof_database,
) -> Tuple[str, str, str]:
    content = await _read_manual_aggregator_content(formatted=True, strip_proofs=True)
    if not content.strip():
        raise HTTPException(status_code=404, detail="Manual Aggregator database is empty")
    user_prompt = await _prompt_with_verified_proof_context(
        await _manual_aggregator_prompt(),
        scoped_proof_database,
    )
    return content, "Manual Aggregator Database", user_prompt


async def _resolve_manual_compiler_current_source(
    scoped_proof_database: ProofDatabase = manual_proof_database,
) -> Tuple[str, str, str]:
    paper = paper_library.strip_verified_proofs_from_content(await paper_memory.get_paper())
    if not paper.strip():
        raise HTTPException(status_code=404, detail="Manual Compiler paper content not found")

    outline = await outline_memory.get_outline()
    source_context = await _read_manual_aggregator_content(formatted=False, strip_proofs=True)
    parts = []
    if outline.strip():
        parts.append(f"CURRENT MANUAL COMPILER OUTLINE:\n{outline.strip()}")
    parts.append(f"CURRENT MANUAL COMPILER PAPER:\n{paper.strip()}")
    if source_context.strip():
        parts.append(f"PART 1 AGGREGATOR DATABASE CONTEXT:\n{source_context.strip()}")

    persisted_prompt = compiler_coordinator.user_prompt or await load_manual_compiler_prompt()
    user_prompt = await _prompt_with_verified_proof_context(
        persisted_prompt,
        scoped_proof_database,
    )
    source_title = compiler_coordinator.paper_title or persisted_prompt or "Manual Compiler Paper"
    return "\n\n---\n\n".join(parts), source_title, user_prompt


def _history_brainstorm_memory_for_session(session_id: str) -> Optional[BrainstormMemory]:
    """Return a session-scoped brainstorm reader for manual history proof checks."""
    if session_id == "legacy":
        brainstorms_dir = Path(system_config.auto_brainstorms_dir)
    else:
        try:
            session_path = resolve_path_within_root(
                Path(system_config.auto_sessions_base_dir),
                session_id,
            )
        except Exception:
            return None
        brainstorms_dir = session_path / "brainstorms"

    if not brainstorms_dir.exists():
        return None

    scoped_memory = BrainstormMemory()
    scoped_memory._base_dir = brainstorms_dir
    return scoped_memory


async def _resolve_manual_source(
    request: ProofCheckRequest,
    scoped_proof_database: Optional[ProofDatabase] = None,
) -> Tuple[str, str, str]:
    if scoped_proof_database is None:
        scoped_proof_database = proof_database

    if request.source_type == "brainstorm":
        if request.source_id == MANUAL_AGGREGATOR_SOURCE_ID:
            return await _resolve_manual_aggregator_source(scoped_proof_database)

        metadata = await brainstorm_memory.get_metadata(request.source_id)
        if metadata is None:
            raise HTTPException(status_code=404, detail="Brainstorm not found")
        run_id = await _proof_context_run_id(scoped_proof_database)
        if hasattr(brainstorm_memory, "get_model_context_content"):
            content = await brainstorm_memory.get_model_context_content(
                request.source_id,
                proof_database=scoped_proof_database,
                requesting_run_id=run_id,
            )
        else:
            content = await brainstorm_memory.get_database_content(
                request.source_id,
                strip_proofs=True,
            )
        if not content:
            raise HTTPException(status_code=404, detail="Brainstorm content not found")
        user_prompt = await _prompt_with_verified_proof_context(
            await research_metadata.get_user_prompt(),
            scoped_proof_database,
        )
        return content, metadata.topic_prompt, user_prompt

    if request.source_id == MANUAL_COMPILER_CURRENT_SOURCE_ID:
        return await _resolve_manual_compiler_current_source(scoped_proof_database)

    metadata = await paper_library.get_metadata(request.source_id)
    if metadata is None:
        if ":" not in request.source_id:
            raise HTTPException(status_code=404, detail="Paper not found")
        session_id, paper_id = request.source_id.split(":", 1)
        history_paper = await paper_library.get_history_paper(session_id, paper_id)
        if not history_paper:
            raise HTTPException(status_code=404, detail="Paper not found")
        content = paper_library.strip_verified_proofs_from_content(
            str(history_paper.get("content", "") or "")
        )
        if not content:
            raise HTTPException(status_code=404, detail="Paper content not found")
        source_brainstorm_ids = history_paper.get("source_brainstorm_ids") or []
        history_brainstorm_memory = _history_brainstorm_memory_for_session(session_id)
        run_id = await _proof_context_run_id(scoped_proof_database)
        if source_brainstorm_ids and history_brainstorm_memory is not None:
            content = await _augment_paper_content_with_source_brainstorms(
                content,
                source_brainstorm_ids,
                source_brainstorm_memory=history_brainstorm_memory,
                scoped_proof_database=scoped_proof_database,
                requesting_run_id=run_id,
            )
        user_prompt = await _prompt_with_history_proof_context(
            str(history_paper.get("user_prompt", "") or ""),
            session_id,
        )
        return content, str(history_paper.get("title", "") or paper_id), user_prompt
    content = await paper_library.get_paper_content(
        request.source_id,
        strip_proofs=True,
    )
    if not content:
        raise HTTPException(status_code=404, detail="Paper content not found")
    content = await _augment_paper_content_with_source_brainstorms(
        content,
        metadata.source_brainstorm_ids,
        scoped_proof_database=scoped_proof_database,
        requesting_run_id=await _proof_context_run_id(scoped_proof_database),
    )
    user_prompt = await _prompt_with_verified_proof_context(
        await research_metadata.get_user_prompt(),
        scoped_proof_database,
    )
    return content, metadata.title, user_prompt


def _proof_store_id(database: ProofDatabase, fallback: str) -> str:
    """Return a stable physical store identity without exposing it publicly."""
    try:
        physical_path = str(database._base_dir.resolve(strict=False))
        digest = hashlib.sha256(physical_path.encode("utf-8")).hexdigest()[:20]
        return f"{fallback}:{digest}"
    except Exception:
        return fallback


_PROOF_SET_TITLES = {
    "novel": "Novel verified proofs",
    "duplicate_novel": "Duplicate novel verified proofs",
    "not_novel": "Not novel verified proofs",
    "all": "All verified proofs",
}


def _proof_set_source_parts(source_id: str) -> Tuple[str, str]:
    """Split and validate a proof-library collection ID, `{session_id}:{category}`."""
    session_id, separator, category = str(source_id or "").strip().partition(":")
    if not separator:
        raise ValueError("A proof collection source ID must be '{session_id}:{category}'.")
    if category not in PROOF_LIBRARY_CATEGORIES:
        raise ValueError(f"Unknown proof library category: {category!r}.")
    return validate_single_path_component(session_id, "history session ID"), category


def _validate_proof_run_source_id(source_type: str, source_id: str) -> str:
    """Validate source IDs accepted by proof-run lookup.

    Brainstorms and papers of a particular Autonomous session (an earlier
    Director episode, or Stage 2 history) use the composite
    `{session_id}:{item_id}` key. Each side is still a path component, but the
    separator itself is part of the public source identity. A proof-library
    collection is always `{session_id}:{category}`.
    """
    raw_source_id = str(source_id or "").strip()
    if source_type == "proof_set":
        session_id, category = _proof_set_source_parts(raw_source_id)
        return f"{session_id}:{category}"
    if ":" in raw_source_id:
        session_id, item_id = raw_source_id.split(":", 1)
        item_label = "history topic ID" if source_type == "brainstorm" else "history paper ID"
        return (
            f"{validate_single_path_component(session_id, 'history session ID')}:"
            f"{validate_single_path_component(item_id, item_label)}"
        )
    return validate_single_path_component(raw_source_id, "proof source ID")


def _session_bound_append(source_path: Path, append: Callable[[Any], Awaitable[bool]]):
    async def _append(proof_record) -> bool:
        # Re-check the original source boundary immediately before mutation.
        if not source_path.is_file():
            return False
        return await append(proof_record)

    return _append


async def _resolve_session_brainstorm_source(
    request: ProofCheckRequest,
    session_id: str,
    topic_id: str,
    *,
    run_session_id: Optional[str],
) -> ProofSourceAdapter:
    """Bind a brainstorm check to one session's brainstorm file and proof store.

    Proof records, failed targets, and the appended proof section use the plain
    topic ID inside that session's store, as the session's own Autonomous run does.
    """
    try:
        validate_single_path_component(session_id, "history session ID")
        validate_single_path_component(topic_id, "history topic ID")
    except ValueError:
        raise HTTPException(status_code=404, detail="Brainstorm not found")
    session_dir = _history_session_dir(session_id)
    scoped_memory = _history_brainstorm_memory_for_session(session_id)
    if session_dir is None or scoped_memory is None:
        raise HTTPException(status_code=404, detail="Brainstorm not found")
    try:
        metadata = await scoped_memory.get_metadata(topic_id)
        source_path = Path(scoped_memory.get_database_path(topic_id))
    except ValueError:
        raise HTTPException(status_code=404, detail="Brainstorm not found")
    if metadata is None or not source_path.is_file():
        raise HTTPException(status_code=404, detail="Brainstorm not found")

    scoped_database = _history_proof_database_for_session(
        session_id,
        require_existing_store=False,
        run_session_id=run_session_id,
    )
    if scoped_database is None:
        raise HTTPException(status_code=404, detail="Research session not found")
    await scoped_database.initialize()
    run_id = await scoped_database.get_live_context_run_id()
    content = await scoped_memory.get_model_context_content(
        topic_id,
        proof_database=scoped_database,
        requesting_run_id=run_id,
    )
    if not content:
        raise HTTPException(status_code=404, detail="Brainstorm content not found")
    canonical_prompt = await _session_user_prompt(session_dir) or metadata.topic_prompt
    user_prompt = await _prompt_with_history_proof_context(
        canonical_prompt,
        session_id,
        requesting_run_id=run_id,
        scoped_proof_database=scoped_database,
    )
    return ProofSourceAdapter(
        source_type=request.source_type,
        source_id=topic_id,
        source_title=metadata.topic_prompt,
        source_content=content,
        user_prompt=user_prompt,
        canonical_user_prompt=canonical_prompt,
        proof_database=scoped_database,
        proof_store_id=_proof_store_id(
            scoped_database,
            f"autonomous:session:{session_id}",
        ),
        scope=PROOF_SCOPE_AUTONOMOUS,
        writable=True,
        append_to_source=False,
        append_proof_callback=_session_bound_append(
            source_path,
            lambda record: scoped_memory.append_proofs_section(topic_id, record),
        ),
        source_path=source_path,
    )


async def _resolve_session_paper_source(
    request: ProofCheckRequest,
    session_id: str,
    paper_id: str,
) -> ProofSourceAdapter:
    """Bind a check started on a current-session paper to that session for its whole run."""
    session_dir = _history_session_dir(session_id)
    papers_dir = paper_library.get_history_papers_dir(session_id)
    if session_dir is None or papers_dir is None:
        raise HTTPException(status_code=404, detail="Paper not found")
    scoped_library = PaperLibrary._build_scoped_library(papers_dir)
    try:
        metadata = await scoped_library.get_metadata(paper_id)
        source_path = Path(scoped_library.get_paper_path(paper_id))
    except ValueError:
        raise HTTPException(status_code=404, detail="Paper not found")
    if metadata is None:
        raise HTTPException(status_code=404, detail="Paper not found")
    if not source_path.is_file():
        raise HTTPException(status_code=404, detail="Paper content not found")

    scoped_database = _history_proof_database_for_session(
        session_id,
        require_existing_store=False,
        run_session_id=session_id,
    )
    if scoped_database is None:
        raise HTTPException(status_code=404, detail="Research session not found")
    await scoped_database.initialize()
    content = await scoped_library.get_paper_content(paper_id, strip_proofs=True)
    if not content:
        raise HTTPException(status_code=404, detail="Paper content not found")
    run_id = await scoped_database.get_live_context_run_id()
    history_brainstorm_memory = _history_brainstorm_memory_for_session(session_id)
    if metadata.source_brainstorm_ids and history_brainstorm_memory is not None:
        content = await _augment_paper_content_with_source_brainstorms(
            content,
            metadata.source_brainstorm_ids,
            source_brainstorm_memory=history_brainstorm_memory,
            scoped_proof_database=scoped_database,
            requesting_run_id=run_id,
        )
    canonical_prompt = await _session_user_prompt(session_dir) or metadata.title or paper_id
    user_prompt = await _prompt_with_history_proof_context(
        canonical_prompt,
        session_id,
        requesting_run_id=run_id,
        scoped_proof_database=scoped_database,
    )
    return ProofSourceAdapter(
        source_type=request.source_type,
        source_id=paper_id,
        source_title=metadata.title or paper_id,
        source_content=content,
        user_prompt=user_prompt,
        canonical_user_prompt=canonical_prompt,
        proof_database=scoped_database,
        proof_store_id=_proof_store_id(
            scoped_database,
            f"autonomous:session:{session_id}",
        ),
        scope=PROOF_SCOPE_AUTONOMOUS,
        writable=True,
        append_to_source=False,
        append_proof_callback=_session_bound_append(
            source_path,
            lambda record: scoped_library.append_proofs_section(paper_id, record),
        ),
        source_path=source_path,
    )


async def _resolve_session_proof_set_source(
    request: ProofCheckRequest,
    *,
    run_session_id: Optional[str],
) -> ProofSourceAdapter:
    """Bind a check to one session's verified proofs of one proof-library category.

    The source is only those proofs, rendered as they enter model context, less
    any pruned for this run; no brainstorm or paper text joins them. Nothing is
    appended to a source file, and the user prompt carries no proofs list.
    """
    try:
        session_id, category = _proof_set_source_parts(request.source_id)
    except ValueError:
        raise HTTPException(status_code=404, detail="Proof collection not found")
    session_dir = _history_session_dir(session_id)
    scoped_database = _history_proof_database_for_session(
        session_id,
        require_existing_store=True,
        run_session_id=run_session_id,
    )
    if session_dir is None or scoped_database is None:
        raise HTTPException(status_code=404, detail="Research session not found")
    await scoped_database.initialize()
    run_id = await scoped_database.get_live_context_run_id()
    content = scoped_database.get_library_proofs_for_context(category, requesting_run_id=run_id)
    if not content:
        raise HTTPException(status_code=404, detail="No verified proofs in this collection")
    source_title = _PROOF_SET_TITLES[category]
    # Legacy (pre-session) stores have no session metadata; their proofs keep
    # the prompt they were proved for.
    canonical_prompt = await _session_user_prompt(session_dir) or next(
        (
            proof.user_prompt.strip()
            for proof in await scoped_database.get_all_proofs()
            if proof.user_prompt.strip()
        ),
        source_title,
    )
    return ProofSourceAdapter(
        source_type=request.source_type,
        source_id=category,
        source_title=source_title,
        source_content=content,
        user_prompt=canonical_prompt,
        canonical_user_prompt=canonical_prompt,
        proof_database=scoped_database,
        proof_store_id=_proof_store_id(
            scoped_database,
            f"autonomous:session:{session_id}",
        ),
        scope=PROOF_SCOPE_AUTONOMOUS,
        writable=True,
        append_to_source=False,
        append_proof_callback=None,
        isolated_proof_context=True,
    )


@dataclass(frozen=True)
class ProofSourceSessionBinding:
    """Which session a check's source and model-context run stay bound to.

    Decided when the check is queued and kept for every round: a later session
    (a new 24/7 Director episode) reuses the same topic and paper IDs, the shared
    stores follow it, and its activation must not change the run whose pruned
    proofs this check's context leaves out.
    """

    pinned_session_id: str = ""
    run_session_id: Optional[str] = None


def _session_binding_for_request(request: ProofCheckRequest) -> ProofSourceSessionBinding:
    """Bind a check to its session at queue time.

    A plain current-session Autonomous source is pinned to the active session.
    A ``{session_id}:{item_id}`` source always reports that session as its run,
    active or not, so the check shares the run (and the pruned proofs) of that
    session's own proof routes. Manual sources and legacy (no-session) sources
    are unbound.
    """
    parts = _session_source_parts(request)
    if parts is not None:
        session_id = parts[0]
        return ProofSourceSessionBinding(
            run_session_id="" if session_id == "legacy" else session_id,
        )
    active_session_id = _active_autonomous_session_id()
    if _is_non_appending_manual_source(request) or not active_session_id:
        return ProofSourceSessionBinding()
    return ProofSourceSessionBinding(
        pinned_session_id=active_session_id,
        run_session_id=active_session_id,
    )


def _check_session_id(
    request: ProofCheckRequest, binding: ProofSourceSessionBinding
) -> str:
    """The Autonomous session a check reads and writes, or "" when unbound."""
    parts = _session_source_parts(request)
    return parts[0] if parts is not None else binding.pinned_session_id


def _session_bound_event_payload(
    request: ProofCheckRequest,
    binding: Optional[ProofSourceSessionBinding],
) -> Optional[Callable[[dict], dict]]:
    """Name a session-bound check's session on every event it publishes.

    Inside a session's own store a source is named by its plain ID, which
    another episode reuses, so events name the request's source and carry
    ``session_id`` for clients showing several sessions at once. The returned
    transform runs before the run journals an event, so a replayed event equals
    the live one. None when the check is not bound to a session.
    """
    if binding is None:
        return None
    session_id = _check_session_id(request, binding)
    if not session_id:
        return None
    parts = _session_source_parts(request)
    store_source_id = parts[1] if parts is not None else request.source_id

    def _prepare(data: dict) -> dict:
        payload = dict(data or {})
        payload.setdefault("session_id", session_id)
        if (
            request.source_id != store_source_id
            and payload.get("source_type") == request.source_type
            and payload.get("source_id") == store_source_id
        ):
            payload["source_id"] = request.source_id
        return payload

    return _prepare


def _check_uses_active_solution_path(
    request: ProofCheckRequest, binding: ProofSourceSessionBinding
) -> bool:
    """Whether a check's session is still the active Autonomous session."""
    check_session_id = _check_session_id(request, binding)
    return not check_session_id or check_session_id == _active_autonomous_session_id()


async def _resolve_proof_source_adapter(
    request: ProofCheckRequest,
    *,
    binding: Optional[ProofSourceSessionBinding] = None,
) -> ProofSourceAdapter:
    """Resolve source content and bind it to the only store/append target it may use."""
    if binding is None:
        binding = _session_binding_for_request(request)
    if request.source_type == "proof_set":
        return await _resolve_session_proof_set_source(
            request,
            run_session_id=binding.run_session_id,
        )
    pinned_session_id = binding.pinned_session_id
    if pinned_session_id:
        if request.source_type == "brainstorm":
            return await _resolve_session_brainstorm_source(
                request,
                pinned_session_id,
                request.source_id,
                run_session_id=pinned_session_id,
            )
        return await _resolve_session_paper_source(
            request,
            pinned_session_id,
            request.source_id,
        )
    if request.source_type == "brainstorm" and ":" in request.source_id:
        session_id, topic_id = request.source_id.split(":", 1)
        return await _resolve_session_brainstorm_source(
            request,
            session_id,
            topic_id,
            run_session_id=binding.run_session_id,
        )
    if request.source_type == "paper" and ":" in request.source_id:
        session_id, paper_id = request.source_id.split(":", 1)
        history_paper = await paper_library.get_history_paper(session_id, paper_id)
        if not history_paper:
            raise HTTPException(status_code=404, detail="Paper not found")

        session_dir = _history_session_dir(session_id)
        papers_dir = paper_library.get_history_papers_dir(session_id)
        if session_dir is None or papers_dir is None:
            raise HTTPException(status_code=404, detail="Paper not found")
        scoped_library = PaperLibrary._build_scoped_library(papers_dir)
        source_path = Path(scoped_library.get_paper_path(paper_id))
        if not source_path.is_file():
            raise HTTPException(status_code=404, detail="Paper content not found")

        scoped_database = _history_proof_database_for_session(
            session_id,
            require_existing_store=False,
            run_session_id=binding.run_session_id,
        )
        if scoped_database is None:
            raise HTTPException(status_code=404, detail="Research session not found")
        await scoped_database.initialize()

        content = paper_library.strip_verified_proofs_from_content(
            str(history_paper.get("content", "") or "")
        )
        if not content:
            raise HTTPException(status_code=404, detail="Paper content not found")
        source_brainstorm_ids = history_paper.get("source_brainstorm_ids") or []
        history_brainstorm_memory = _history_brainstorm_memory_for_session(session_id)
        run_id = await scoped_database.get_live_context_run_id()
        if source_brainstorm_ids and history_brainstorm_memory is not None:
            content = await _augment_paper_content_with_source_brainstorms(
                content,
                source_brainstorm_ids,
                source_brainstorm_memory=history_brainstorm_memory,
                scoped_proof_database=scoped_database,
                requesting_run_id=run_id,
            )
        canonical_prompt = str(
            history_paper.get("user_prompt", "")
            or history_paper.get("title", "")
            or paper_id
        )
        user_prompt = await _prompt_with_history_proof_context(
            canonical_prompt,
            session_id,
            requesting_run_id=run_id,
            scoped_proof_database=scoped_database,
        )

        return ProofSourceAdapter(
            source_type=request.source_type,
            # Inside the session's own store the paper is named as its run named it.
            source_id=paper_id,
            source_title=str(history_paper.get("title", "") or paper_id),
            source_content=content,
            user_prompt=user_prompt,
            canonical_user_prompt=canonical_prompt,
            proof_database=scoped_database,
            proof_store_id=_proof_store_id(
                scoped_database,
                f"autonomous:session:{session_id}",
            ),
            scope=PROOF_SCOPE_AUTONOMOUS,
            writable=True,
            append_to_source=False,
            append_proof_callback=_session_bound_append(
                source_path,
                lambda record: scoped_library.append_proofs_section(paper_id, record),
            ),
            source_path=source_path,
        )

    scoped_database = _get_request_proof_database(request)
    content, title, user_prompt = await _resolve_manual_source(
        request,
        scoped_database,
    )
    if request.source_id == MANUAL_AGGREGATOR_SOURCE_ID:
        canonical_prompt = await _manual_aggregator_prompt()
    elif request.source_id == MANUAL_COMPILER_CURRENT_SOURCE_ID:
        canonical_prompt = compiler_coordinator.user_prompt or await load_manual_compiler_prompt()
    else:
        canonical_prompt = await research_metadata.get_user_prompt()
    is_manual = scoped_database is manual_proof_database
    return ProofSourceAdapter(
        source_type=request.source_type,
        source_id=request.source_id,
        source_title=title,
        source_content=content,
        user_prompt=user_prompt,
        canonical_user_prompt=canonical_prompt,
        proof_database=scoped_database,
        proof_store_id=(
            "manual:active" if is_manual else "autonomous:active"
        ),
        scope=PROOF_SCOPE_MANUAL if is_manual else PROOF_SCOPE_AUTONOMOUS,
        writable=True,
        append_to_source=not _is_non_appending_manual_source(request),
        append_proof_callback=_manual_append_callback(request),
    )


async def _reuse_run_reservation(run_control: ProofRunControl) -> str:
    return run_control.reservation_token


async def _keep_run_reservation() -> None:
    """The manager, not the round driver, owns manual-run cleanup."""


async def _run_manual_proof_check(
    request: ProofCheckRequest,
    run_control: ProofRunControl | object,
    runtime_snapshot: Optional[ProofRuntimeConfigSnapshot] = None,
    *,
    binding: Optional[ProofSourceSessionBinding] = None,
) -> None:
    source_title = ""
    legacy_sleep_owner = None
    manual_role_ids: list[str] = []
    assistant_excluded_role_ids: list[str] = []
    manager_owned_run = isinstance(run_control, ProofRunControl)
    if not isinstance(run_control, ProofRunControl):
        legacy_sleep_owner = run_control
        sleep_inhibitor.acquire(legacy_sleep_owner)
        run_control = ProofRunControl(
            snapshot=ProofRunSnapshot(
                proof_run_id="legacy-manual-proof-check",
                run_mode="one_round",
                scope="manual",
                source_type=request.source_type,
                source_id=request.source_id,
                proof_store_id="legacy-manual",
                run_id="legacy-manual",
                lifecycle_generation=1,
                status="running",
            ),
            sleep_owner=legacy_sleep_owner,
            # Unregistered legacy runs have no replay endpoint.
            activity_journal_enabled=False,
        )
    try:
        if binding is None:
            binding = _session_binding_for_request(request)
        source = await _resolve_proof_source_adapter(request, binding=binding)
        source_title = source.source_title
        snapshot = runtime_snapshot or await _get_runtime_snapshot(request)
        if snapshot is None:
            if _is_non_appending_manual_source(request):
                raise RuntimeError(
                    "No manual proof runtime model configuration is available for this source. "
                    "Start the manual Aggregator or Single Paper Writer with configured proof roles, "
                    "or retry from a browser session with complete manual role settings."
                )
            raise RuntimeError("No proof runtime model configuration is available yet.")

        async with _manual_proof_run_lock:
            role_config = _configure_manual_roles(
                request.source_type,
                snapshot,
                proof_run_id=run_control.snapshot.proof_run_id,
            )
            # Provider activity from this run's roles names its source so the UI
            # can route it to the feed that owns the check.
            manual_role_ids = _manual_proof_role_ids(
                request.source_type,
                run_control.snapshot.proof_run_id,
            )
            api_client_manager.set_role_activity_source(
                manual_role_ids,
                source_type=request.source_type,
                source_id=request.source_id,
                proof_run_id=run_control.snapshot.proof_run_id,
            )
        stage = autonomous_coordinator._proof_verification_stage
        broadcast_fn = proof_run_manager.activity_broadcaster(
            run_control,
            _broadcast_manual_aggregator_proof_event
            if _is_manual_aggregator_request(request)
            else websocket.broadcast_event,
            prepare=_session_bound_event_payload(request, binding),
        )
        scoped_proof_database = source.proof_database
        active_run_id = await scoped_proof_database.get_live_context_run_id()
        pruning_coordinator = ProofPruningCoordinator(
            proof_database=scoped_proof_database,
            runtime_snapshot=snapshot,
            proof_run_id=run_control.snapshot.proof_run_id,
            run_mode=run_control.snapshot.run_mode,
            run_id=active_run_id,
            lifecycle_generation=run_control.snapshot.lifecycle_generation,
            scope="manual",
            source_type=request.source_type,
            source_id=source.source_id,
            canonical_user_prompt=source.canonical_user_prompt,
            proof_store_id=source.proof_store_id,
            broadcast_fn=broadcast_fn,
            persist_fn=lambda state: proof_run_manager.save_pruning_state(run_control, state),
            load_fn=lambda: proof_run_manager.load_pruning_state(run_control),
            invalidate_fn=lambda proof_id: _invalidate_pruned_proof_context(
                proof_id,
                scoped_proof_database=scoped_proof_database,
                owning_run_id=active_run_id,
            ),
            should_stop=run_control.stop_event.is_set,
        )
        run_control.pruning_coordinator = pruning_coordinator
        if source.isolated_proof_context:
            # Every model call of this run, its pruning review included, sees
            # only the session's own proofs: no Assistant memory from other runs.
            review_service = pruning_coordinator.review_service
            assistant_excluded_role_ids = [
                *manual_role_ids,
                review_service.proposer.role_id,
                review_service.validator.role_id,
            ]
            api_client_manager.set_assistant_memory_excluded_roles(
                assistant_excluded_role_ids, True
            )
        try:
            await pruning_coordinator.restore()
        except Exception:
            logger.exception("Noncritical pruning restore failure for %s", run_control.snapshot.proof_run_id)

        expected_store_id = source.proof_store_id
        persisted_fingerprint = run_control.snapshot.source_content_fingerprint
        current_fingerprint = await source.fingerprint()
        if persisted_fingerprint and persisted_fingerprint != current_fingerprint:
            await proof_run_manager.clear_candidate_checkpoint(run_control)
            await proof_run_manager.update(
                run_control,
                source_revision=run_control.snapshot.source_revision + 1,
                candidate_checkpoint_reference="",
                last_round_summary="",
                last_round_reference="",
            )
        assistant_boundary_keys: set[tuple[int, str]] = set()
        retry_activity_payload: Optional[Dict[str, Any]] = None
        await proof_run_manager.update(
            run_control,
            source_title=source.source_title,
            source_content_fingerprint=current_fingerprint,
            proof_set_revision=await scoped_proof_database.get_proof_set_revision(),
        )

        # Master proofs this run works on are stamped with its owner, so the
        # next check (or this one again after Save & Restart) continues them.
        from backend.autonomous.core.master_proof import master_proof_owner

        master_owner = (
            run_control.master_proof_owner or run_control.snapshot.proof_run_id
            if manager_owned_run
            else ""
        )
        replayed_run = bool(manager_owned_run and run_control.replayed)
        master_proof_owner.set(master_owner)
        first_round_pending = True

        async def execute_round(
            round_index: int,
            round_trigger: str,
            prior_round_results: Tuple[str, ...],
            reservation_token: str,
        ):
            nonlocal source_title, current_fingerprint, retry_activity_payload, first_round_pending
            if legacy_sleep_owner is not None and round_index == 1:
                refreshed = source
            else:
                try:
                    refreshed = await _resolve_proof_source_adapter(
                        request,
                        binding=binding,
                    )
                except HTTPException as exc:
                    if exc.status_code == 404:
                        raise ProofRunSourceInvalidError(str(exc.detail)) from exc
                    raise
            if refreshed.proof_store_id != expected_store_id:
                raise ProofRunSourceInvalidError("The proof source storage boundary changed.")
            refreshed_fingerprint = await refreshed.fingerprint()
            source_changed = refreshed_fingerprint != current_fingerprint
            if source_changed:
                current_fingerprint = refreshed_fingerprint
                await proof_run_manager.clear_candidate_checkpoint(run_control)
                await proof_run_manager.update(
                    run_control,
                    source_content_fingerprint=current_fingerprint,
                    source_revision=run_control.snapshot.source_revision + 1,
                    candidate_checkpoint_reference="",
                    last_round_summary="",
                    last_round_reference="",
                )
            source_title = refreshed.source_title
            await proof_run_manager.begin_round(
                run_control,
                round_number=round_index,
            )
            await proof_run_manager.update(run_control, source_title=source_title)
            assistant_boundary_key = (round_index, refreshed_fingerprint)
            if (
                not refreshed.isolated_proof_context
                and assistant_boundary_key not in assistant_boundary_keys
            ):
                assistant_boundary_keys.add(assistant_boundary_key)
                await _refresh_manual_assistant_memory(
                    source_type=request.source_type,
                    source_id=refreshed.source_id,
                    source_title=source_title,
                    source_content=refreshed.source_content,
                    user_prompt=refreshed.user_prompt,
                    scoped_proof_database=scoped_proof_database,
                )
            checkpoint_status = ""
            checkpoint_candidates: List[ProofCandidate] = []
            proof_candidate_indexes: Dict[str, int] = {}
            checkpoint_attempts: Dict[str, List[ProofAttemptFeedback]] = {}
            checkpoint_theorem_names: Dict[str, str] = {}
            checkpoint_truncation_streak: List[Dict[str, Any]] = []
            checkpoint_result: Optional[ProofStageResult] = None
            checkpoint_processed_candidate_ids: List[str] = []
            checkpoint_candidate_list_state: Dict[str, Any] = {}
            saved_checkpoint = await proof_run_manager.load_candidate_checkpoint(
                run_control
            )
            if saved_checkpoint:
                checkpoint_candidate_list_state = dict(
                    saved_checkpoint.get("candidate_list_review") or {}
                )
                (
                    checkpoint_candidates,
                    proof_candidate_indexes,
                    checkpoint_attempts,
                    checkpoint_theorem_names,
                    checkpoint_truncation_streak,
                    checkpoint_result,
                    checkpoint_processed_candidate_ids,
                ) = autonomous_coordinator._deserialize_proof_checkpoint(
                    saved_checkpoint
                )
                if checkpoint_candidates:
                    logger.info(
                        "Resuming manual proof run %s round %s from checkpoint with %s remaining candidate(s)",
                        run_control.snapshot.proof_run_id,
                        round_index,
                        len(checkpoint_candidates),
                    )
            # This run's first round continues only the stopped check's
            # unfinished master proofs from their saved steps, proposing nothing
            # new; Restart proof loop closes them instead and starts fresh.
            resumed_master_candidates: List[ProofCandidate] = []
            if first_round_pending:
                first_round_pending = False
                old_round = await _old_round_master_proofs(
                    scoped_proof_database,
                    run_id=active_run_id,
                    source_type=request.source_type,
                    source_id=refreshed.source_id,
                    owner=master_owner,
                    replayed=replayed_run,
                    busy_owners=(
                        await proof_run_manager.active_master_proof_owners(
                            exclude_run_id=run_control.snapshot.proof_run_id,
                        )
                        if manager_owned_run
                        else set()
                    ),
                )
                if request.restart_master_proofs:
                    closed = await _close_master_proofs(scoped_proof_database, old_round)
                    if closed:
                        logger.info(
                            "Proof run %s restarted: closed %s unfinished master proof(s) of the old round",
                            run_control.snapshot.proof_run_id,
                            closed,
                        )
                else:
                    resumed_master_candidates = _master_proof_candidates(old_round)

            async def save_manual_checkpoint(payload: dict) -> None:
                nonlocal checkpoint_status
                checkpoint_status = str(payload.get("status") or "")
                reference = (
                    f"{run_control.snapshot.proof_run_id}:"
                    f"{round_index}:{int(payload.get('checkpoint_revision') or 0)}"
                )
                await proof_run_manager.save_candidate_checkpoint(
                    run_control,
                    payload,
                )
                await proof_run_manager.update(
                    run_control,
                    candidate_checkpoint_reference=reference,
                )

            try:
                result = await stage.run_manual(
                    content=refreshed.source_content,
                    source_type=request.source_type,
                    source_id=refreshed.source_id,
                    user_prompt=refreshed.user_prompt,
                    canonical_user_prompt=refreshed.canonical_user_prompt,
                    run_id=active_run_id,
                    submitter_model=role_config.model_id,
                    submitter_context=role_config.context_window,
                    submitter_max_tokens=role_config.max_output_tokens,
                    selection_model=_proof_selection_role(snapshot, role_config).model_id,
                    selection_context=_proof_selection_role(snapshot, role_config).context_window,
                    selection_max_tokens=_proof_selection_role(snapshot, role_config).max_output_tokens,
                    resumed_master_candidates=resumed_master_candidates or None,
                    validator_model=snapshot.validator.model_id,
                    validator_context=snapshot.validator.context_window,
                    validator_max_tokens=snapshot.validator.max_output_tokens,
                    broadcast_fn=broadcast_fn,
                    novel_proofs_db=scoped_proof_database,
                    source_title=source_title,
                    theorem_candidates=checkpoint_candidates or None,
                    source_reserved=True,
                    source_reservation_token=reservation_token or run_control.reservation_token,
                    append_to_source=refreshed.append_to_source,
                    append_proof_callback=refreshed.append_proof_callback,
                    should_stop=run_control.stop_event.is_set,
                    release_source_on_exit=False,
                    # A check bound to another session must not read the current
                    # Autonomous run's solution path.
                    use_solution_path=_check_uses_active_solution_path(request, binding),
                    max_parallel_candidates=request.max_parallel_candidates,
                    inject_proof_library=not refreshed.isolated_proof_context,
                    competition_config=(snapshot.proof_competition if refreshed.scope == PROOF_SCOPE_AUTONOMOUS else None),
                    checkpoint_competition_state=(saved_checkpoint or {}).get("competition_state"),
                    proof_run_context={
                        "proof_run_id": run_control.snapshot.proof_run_id,
                        "run_mode": run_control.snapshot.run_mode,
                        "lifecycle_generation": run_control.snapshot.lifecycle_generation,
                        "proof_run_unbounded": run_control.snapshot.run_mode == "loop_with_pruning",
                        "round_index": round_index,
                        "round_trigger": round_trigger,
                        "prior_round_results": prior_round_results,
                        "scope": refreshed.scope,
                        "proof_competition": (
                            snapshot.proof_competition.model_dump(mode="json")
                            if refreshed.scope == PROOF_SCOPE_AUTONOMOUS
                            else {"enabled": False, "secondaries": []}
                        ),
                    },
                    proof_pruning_registered_callback=pruning_coordinator.notify_proof_registered,
                    proof_pruning_pressure_callback=pruning_coordinator.notify_context_pressure,
                    proof_pruning_route_fingerprint=pruning_coordinator.route_config_fingerprint(snapshot),
                    proof_round_index=round_index,
                    proof_max_rounds=(
                        0
                        if run_control.snapshot.run_mode == "loop_with_pruning"
                        else 1
                    ),
                    prior_round_results=prior_round_results,
                    proof_candidate_indexes=proof_candidate_indexes,
                    checkpoint_attempts_by_candidate=checkpoint_attempts,
                    checkpoint_theorem_names_by_candidate=checkpoint_theorem_names,
                    checkpoint_truncation_streak=checkpoint_truncation_streak,
                    checkpoint_result=checkpoint_result,
                    checkpoint_candidate_list_state=checkpoint_candidate_list_state,
                    checkpoint_processed_candidate_ids=checkpoint_processed_candidate_ids,
                    checkpoint_callback=save_manual_checkpoint,
                )
                if retry_activity_payload is not None:
                    await broadcast_fn(
                        "proof_run_provider_resumed",
                        {
                            **retry_activity_payload,
                            "proof_run_id": run_control.snapshot.proof_run_id,
                            "run_mode": run_control.snapshot.run_mode,
                            "lifecycle_generation": run_control.snapshot.lifecycle_generation,
                            "scope": run_control.snapshot.scope,
                            "source_type": run_control.snapshot.source_type,
                            "source_id": run_control.snapshot.source_id,
                            "round_index": round_index,
                            "proof_round_index": round_index,
                            "message": with_route_identity(
                                f"{retry_activity_payload.get('provider_label') or 'Provider'} "
                                f"retry {retry_activity_payload.get('retry_attempt') or 1} "
                                "succeeded; the preserved proof round resumed.",
                                retry_activity_payload,
                            ),
                        },
                    )
                    retry_activity_payload = None
                if result is None:
                    return "completed", None
            except Exception as exc:
                if isinstance(exc, LeanWorkspaceRepairRequiredError):
                    await proof_run_manager.repair_required(
                        run_control,
                        reason=f"{exc.title}: {exc.message} {exc.terminal_guidance}",
                    )
                    return "stopped", None
                if is_provider_credit_pause_error(exc):
                    pause_route_identity = _manual_proof_route_identity(
                        error=exc,
                        source_type=request.source_type,
                        role_config=role_config,
                    )
                    await proof_run_manager.provider_paused(
                        run_control,
                        route_identity=pause_route_identity,
                    )
                    await proof_run_manager.wait_for_provider_or_control_wake(run_control)
                    if run_control.stop_event.is_set():
                        return "stopped", None
                    await proof_run_manager.resumed(
                        run_control,
                        from_provider_pause=True,
                        route_identity=pause_route_identity,
                    )
                    return "retry_same_round", None
                if isinstance(exc, FreeModelExhaustedError):
                    exhausted_identity = _manual_proof_route_identity(
                        error=exc,
                        source_type=request.source_type,
                        role_config=role_config,
                    )
                    await api_client_manager.emit_and_wait_for_retry(
                        {
                            **exhausted_identity,
                            "provider": "openrouter",
                            "provider_label": "OpenRouter free models",
                            "retry_attempt": max(1, run_control.snapshot.current_round),
                            "retry_after_seconds": 120,
                            "reason": "free_models_exhausted",
                            "error_summary": str(exc),
                            "source_type": request.source_type,
                            "source_id": request.source_id,
                            "proof_run_id": run_control.snapshot.proof_run_id,
                        },
                        role_id=exhausted_identity["role_id"],
                        should_stop=run_control.stop_event.is_set,
                        error=exc,
                    )
                    if run_control.stop_event.is_set():
                        return "stopped", None
                    return "retry_same_round", None
                if isinstance(exc, RetryableProviderError):
                    async def broadcast_retry_activity(
                        state: str,
                        payload: Dict[str, Any],
                    ) -> None:
                        nonlocal retry_activity_payload
                        if state == "waiting":
                            retry_activity_payload = dict(payload)
                        provider_message = str(payload.get("message") or "").strip()
                        # The composed message also carries the retry sentence, so
                        # the resume detail comes from the bounded error summary.
                        error_summary = str(payload.get("error_summary") or "").strip()
                        resume_detail = ""
                        detail_marker = " Detail: "
                        if detail_marker in error_summary:
                            detail_text = error_summary.split(detail_marker, 1)[1]
                            for wait_marker in (" Waiting ", " Retrying "):
                                if wait_marker in detail_text:
                                    detail_text = detail_text.split(wait_marker, 1)[0]
                            detail_text = detail_text.strip()
                            if detail_text:
                                resume_detail = f" Last error: {detail_text}"
                        event_payload = {
                            **payload,
                            "proof_run_id": run_control.snapshot.proof_run_id,
                            "run_mode": run_control.snapshot.run_mode,
                            "lifecycle_generation": run_control.snapshot.lifecycle_generation,
                            "scope": run_control.snapshot.scope,
                            "source_type": run_control.snapshot.source_type,
                            "source_id": run_control.snapshot.source_id,
                            "round_index": round_index,
                            "proof_round_index": round_index,
                            "proof_run_unbounded": (
                                run_control.snapshot.run_mode == "loop_with_pruning"
                            ),
                            "message": (
                                provider_message
                                if state == "waiting"
                                else with_route_identity(
                                    f"Retry {payload.get('retry_attempt') or 1} is starting now "
                                    f"from the preserved proof-round checkpoint.{resume_detail}",
                                    payload,
                                )
                            ),
                        }
                        await broadcast_fn(
                            "proof_retry_scheduled"
                            if state == "waiting"
                            else "proof_retry_started",
                            event_payload,
                        )

                    await api_client_manager.wait_for_retryable_provider_error(
                        exc,
                        role_id=exc.role_id or f"manual_proof_{request.source_type}",
                        should_stop=run_control.stop_event.is_set,
                        activity_callback=broadcast_retry_activity,
                        workflow_mode="manual_proof_check",
                    )
                    if run_control.stop_event.is_set():
                        return "stopped", None
                    return "retry_same_round", None
                if is_transient_model_call_error(exc):
                    retry_identity = _manual_proof_route_identity(
                        error=exc,
                        source_type=request.source_type,
                        role_config=role_config,
                    )
                    await api_client_manager.emit_and_wait_for_retry(
                        {
                            **retry_identity,
                            "retry_attempt": max(1, run_control.snapshot.current_round),
                            "retry_after_seconds": 5,
                            "reason": "transient_model_error",
                            "error_summary": str(exc),
                            "source_type": request.source_type,
                            "source_id": request.source_id,
                            "proof_run_id": run_control.snapshot.proof_run_id,
                        },
                        role_id=retry_identity["role_id"],
                        should_stop=run_control.stop_event.is_set,
                        error=exc,
                    )
                    if run_control.stop_event.is_set():
                        return "stopped", None
                    return "retry_same_round", None
                if isinstance(exc, ProviderRepairRequiredError) or is_non_retryable_model_error(exc):
                    repair_detail = (
                        getattr(exc, "error_detail", "")
                        or getattr(exc, "safe_message", "")
                        or str(exc)
                    )
                    await proof_run_manager.repair_required(
                        run_control,
                        reason=ProofVerificationStage._summarize_error(
                            repair_detail,
                            limit=1800,
                        ),
                        route_identity=_manual_proof_route_identity(
                            error=exc,
                            source_type=request.source_type,
                            role_config=role_config,
                        ),
                    )
                    return "stopped", None
                raise

            # A set-aside candidate never ends the run while other work reached
            # the model; only a round where nothing could submit does.
            blocked_context_overflow = bool(result.context_overflow_blocked)
            if result.context_overflow_payload:
                overflow_detail = (
                    result.context_overflow_payload.get("error_detail")
                    or result.context_overflow_payload.get("message")
                    or result.error_message
                )
                if overflow_detail:
                    await proof_run_manager.update(
                        run_control,
                        last_error_summary=ProofVerificationStage._summarize_error(
                            str(overflow_detail),
                            limit=1800,
                        ),
                    )
            if blocked_context_overflow:
                overflow_payload = dict(result.context_overflow_payload or {})
                overflow_payload.update(
                    {
                        "proof_run_id": run_control.snapshot.proof_run_id,
                        "run_mode": run_control.snapshot.run_mode,
                        "lifecycle_generation": run_control.snapshot.lifecycle_generation,
                        "scope": run_control.snapshot.scope,
                        "source_type": run_control.snapshot.source_type,
                        "source_id": run_control.snapshot.source_id,
                        "source_title": source_title,
                        "run_id": run_control.snapshot.run_id,
                        "round_index": round_index,
                        "proof_round_index": round_index,
                        "workflow_mode": "manual_proof_check",
                        "fatal": True,
                        "status": "error",
                        "terminal_reason": CONTEXT_OVERFLOW_STOP_REASON,
                        "reason": CONTEXT_OVERFLOW_STOP_REASON,
                        "message": CONTEXT_OVERFLOW_STOP_MESSAGE,
                        "resolution": CONTEXT_OVERFLOW_RESOLUTION,
                        "deferred_candidate_ids": list(
                            result.deferred_candidate_ids
                        ),
                    }
                )
                if not any(
                    overflow_payload.get(key)
                    for key in (
                        "configured_model",
                        "configured_provider",
                        "effective_model",
                        "effective_provider",
                    )
                ):
                    overflow_payload.update(
                        context_overflow_model_payload(
                            _build_model_config(role_config)
                        )
                    )
                result.fatal_stop_reason = CONTEXT_OVERFLOW_STOP_REASON
                result.fatal_stop_payload = overflow_payload
                await proof_run_manager.update(
                    run_control,
                    terminal_reason=CONTEXT_OVERFLOW_STOP_REASON,
                )

            summary = summarize_round_result(round_index, result)
            if result.fatal_stop_reason:
                await proof_run_manager.update(
                    run_control,
                    terminal_reason=result.fatal_stop_reason,
                )
                round_outcome = ROUND_OUTCOME_FATAL_STOP
            elif result.had_error:
                round_outcome = ROUND_OUTCOME_ERROR
                if not result.context_overflow_payload:
                    error_detail = ProofVerificationStage._summarize_error(
                        result.error_message or "unknown error",
                        limit=1700,
                    )
                    await proof_run_manager.update(
                        run_control,
                        last_error_summary=(
                            f"Round {round_index} stopped on an error: {error_detail}"
                        ),
                    )
            else:
                round_outcome = ROUND_OUTCOME_COMPLETED
            round_snapshot = await proof_run_manager.complete_round(
                run_control,
                round_number=round_index,
                valid_candidate_count=_candidate_count_for_no_discovery_streak(result),
                summary=summary,
                candidate_checkpoint_reference=(
                    ""
                    if checkpoint_status in {"complete", "no_candidates"}
                    else run_control.snapshot.candidate_checkpoint_reference
                ),
                proof_set_revision=await scoped_proof_database.get_proof_set_revision(),
                round_outcome=round_outcome,
            )
            if (
                round_snapshot.terminal_reason
                == NO_DISCOVERY_LIMIT_TERMINAL_REASON
            ):
                return "completed", result
            if result.fatal_stop_reason:
                if result.fatal_stop_reason == CONTEXT_OVERFLOW_STOP_REASON:
                    await proof_run_manager.error(
                        run_control,
                        terminal_reason=CONTEXT_OVERFLOW_STOP_REASON,
                        reason=CONTEXT_OVERFLOW_STOP_MESSAGE,
                    )
                    await broadcast_fn(
                        "context_overflow_error",
                        dict(result.fatal_stop_payload),
                    )
                return "fatal_stop", result
            if (
                run_control.snapshot.run_mode == "loop_with_pruning"
                and result.total_candidates == 0
                and not result.had_error
                and not result.fatal_stop_reason
            ):
                if run_control.stop_event.is_set():
                    return "stopped", result
                await asyncio.sleep(0)
                if run_control.stop_event.is_set():
                    return "stopped", result
                return "continue_empty", None
            return "completed", result

        driver = ProofRoundDriver(
            policy=(
                ContinuousPruningPolicy()
                if run_control.snapshot.run_mode == "loop_with_pruning"
                else OneRoundPolicy()
            ),
            source_type=request.source_type,
            source_id=request.source_id,
            base_trigger="manual",
            execute_round=execute_round,
            should_stop=run_control.stop_event.is_set,
            reserve_source=lambda _source_type, _source_id: _reuse_run_reservation(run_control),
            release_source=lambda _source_type, _source_id, _token: _keep_run_reservation(),
            initial_round_index=max(1, run_control.snapshot.last_completed_round + 1),
            initial_round_memory=run_control.round_memory,
            round_memory_observer=lambda memory: setattr(run_control, "round_memory", memory),
        )
        driver_status = await driver.run()
        if driver_status == "error_preserved":
            await proof_run_manager.error(
                run_control,
                terminal_reason="proof_stage_error",
                reason=(
                    run_control.snapshot.last_error_summary
                    or (
                        "Proof verification preserved an error checkpoint. Review proof "
                        "activity for details, then repair settings or retry."
                    )
                ),
            )
            return
        if driver_status == "fatal_stop":
            if run_control.snapshot.status == "error":
                return
            terminal_reason = (
                run_control.snapshot.terminal_reason
                or "proof_output_truncation_recovery_exhausted"
            )
            if terminal_reason == CONTEXT_OVERFLOW_STOP_REASON:
                reason = CONTEXT_OVERFLOW_STOP_MESSAGE
            else:
                reason = "Proof output truncation recovery was exhausted for this manual proof run."
            await proof_run_manager.error(
                run_control,
                terminal_reason=terminal_reason,
                reason=reason,
            )
            return
        if driver_status == "stopped":
            await proof_run_manager.update(
                run_control,
                status="stopping",
                stop_requested=True,
            )
            return
    except Exception as exc:
        logger.exception("Manual proof check failed for %s %s", request.source_type, request.source_id)
        broadcast_fn = proof_run_manager.activity_broadcaster(
            run_control,
            _broadcast_manual_aggregator_proof_event
            if _is_manual_aggregator_request(request)
            else websocket.broadcast_event,
            prepare=_session_bound_event_payload(request, binding),
        )
        if api_client_manager.is_provider_failure(exc):
            logger.warning(
                "Manual proof check left pending after provider failure for %s %s; "
                "provider notification owns user repair guidance",
                request.source_type,
                request.source_id,
            )
        else:
            await broadcast_fn(
                "proof_check_complete",
                {
                    "source_type": request.source_type,
                    "source_id": request.source_id,
                    "source_title": source_title,
                    "trigger": "manual",
                    "novel_count": 0,
                    "verified_count": 0,
                    "total_candidates": 0,
                    "had_error": True,
                    "message": (
                        "Proof verification encountered an error: "
                        f"{ProofVerificationStage._summarize_error(str(exc), limit=1800)}"
                    ),
                },
            )
        if manager_owned_run:
            raise
    finally:
        api_client_manager.clear_role_activity_source(manual_role_ids)
        api_client_manager.set_assistant_memory_excluded_roles(assistant_excluded_role_ids, False)
        try:
            await assistant_proof_search_coordinator.stop_all(
                broadcast=True,
                reason="manual_proof_check_complete",
            )
        except Exception:
            logger.exception(
                "Unable to stop Assistant memory after manual proof check %s %s",
                request.source_type,
                request.source_id,
            )
        if legacy_sleep_owner is not None:
            try:
                await ProofVerificationStage.release_source(
                    request.source_type,
                    request.source_id,
                )
            finally:
                sleep_inhibitor.release(legacy_sleep_owner)


@router.get("", response_model=CurrentProofListResponse)
async def list_proofs(
    response: Response,
    scope: str = Query(default=PROOF_SCOPE_AUTONOMOUS),
    session_id: Optional[str] = Query(default=None),
):
    """Return all verified proofs plus aggregate counts."""
    response.headers["Cache-Control"] = "no-store"
    scoped_proof_database = _proof_database_for_scope(scope, session_id)
    proofs = await scoped_proof_database.get_all_proofs()
    return {
        "proofs": _annotate_novelty_group_memberships(proofs),
        "counts": scoped_proof_database.count_proofs(),
        "scope": (scope or PROOF_SCOPE_AUTONOMOUS).strip().lower(),
        "proof_set_revision": await scoped_proof_database.get_proof_set_revision(),
    }


@router.get("/novel")
async def list_novel_proofs(
    scope: str = Query(default=PROOF_SCOPE_AUTONOMOUS),
    session_id: Optional[str] = Query(default=None),
):
    """Return only novel verified proofs."""
    scoped_proof_database = _proof_database_for_scope(scope, session_id)
    proofs = await scoped_proof_database.get_all_proofs(novel_only=True)
    return {
        "proofs": _annotate_novelty_group_memberships(proofs),
        "counts": scoped_proof_database.count_proofs(),
        "scope": (scope or PROOF_SCOPE_AUTONOMOUS).strip().lower(),
    }


@router.get("/known")
async def list_known_proofs(
    scope: str = Query(default=PROOF_SCOPE_AUTONOMOUS),
    session_id: Optional[str] = Query(default=None),
):
    """Return only known (non-novel) verified proofs."""
    scoped_proof_database = _proof_database_for_scope(scope, session_id)
    proofs = await scoped_proof_database.get_all_proofs(novel_only=False)
    return {
        "proofs": _annotate_novelty_group_memberships(proofs),
        "counts": scoped_proof_database.count_proofs(),
        "scope": (scope or PROOF_SCOPE_AUTONOMOUS).strip().lower(),
    }


async def _strip_known_proofs_from_files() -> dict:
    """Utility: strip non-novel proof entries from brainstorm and paper files on disk.

    Iterates all brainstorm and paper files in the current session and removes
    entries marked ``Status: Verified (Known)`` from their proof sections while
    preserving entries marked ``Status: Verified (Novel)``.  Returns a summary
    dict with counts of files modified and proof entries removed.

    This is safe to run mid-session; the proof data is not lost — every proof
    (novel or known) remains in ProofDatabase (the JSON index files).
    """
    import re as _re
    def _clean_content(content: str, proof_header: str) -> tuple[str, int]:
        """Return (cleaned_content, removed_count).  Removes Known entries only."""
        if proof_header not in content:
            return content, 0

        before, _, after = content.partition(proof_header)
        # Split the proof section into individual proof blocks
        # Each block starts with "Proof N:" and ends before the next "Proof N:" or EOF
        block_pattern = _re.compile(r'(?=^Proof \d+:)', _re.MULTILINE)
        blocks = _re.split(block_pattern, after)

        kept = []
        removed = 0
        for block in blocks:
            stripped = block.strip()
            if not stripped:
                continue
            # Remove blocks that are explicitly marked as Known
            if 'Status: Verified (Known)' in block:
                removed += 1
            else:
                kept.append(block)

        if removed == 0:
            return content, 0

        if kept:
            new_after = "\n".join(kept)
            new_content = before + proof_header + "\n\n" + new_after
        else:
            # All proofs in this section were Known — remove the header too
            new_content = before.rstrip()

        return new_content, removed

    def _strip_sync() -> dict:
        files_checked = 0
        files_modified = 0
        entries_removed = 0
        path_groups = (
            (
                list(brainstorm_memory._base_dir.rglob("brainstorm_*.txt"))
                if hasattr(brainstorm_memory, "_base_dir")
                else [],
                "=== PROOFS GENERATED FROM THIS BRAINSTORM (Lean 4 Verified) ===",
                "brainstorm",
            ),
            (
                list(paper_library._base_dir.rglob("paper_*.txt"))
                if hasattr(paper_library, "_base_dir")
                else [],
                "=== PROOFS GENERATED FROM THIS PAPER (Lean 4 Verified) ===",
                "paper",
            ),
        )
        for paths, proof_header, source_label in path_groups:
            for path in paths:
                try:
                    files_checked += 1
                    text = path.read_text(encoding="utf-8")
                    cleaned, removed = _clean_content(text, proof_header)
                    if removed > 0:
                        path.write_text(cleaned, encoding="utf-8")
                        files_modified += 1
                        entries_removed += removed
                        logger.info(
                            "Stripped %s known proof(s) from %s file: %s",
                            removed,
                            source_label,
                            path.name,
                        )
                except Exception as exc:
                    logger.warning("Skipped %s file %s: %s", source_label, path, exc)

        return {
            "files_checked": files_checked,
            "files_modified": files_modified,
            "entries_removed": entries_removed,
            "message": (
                f"Removed {entries_removed} non-novel proof entries from {files_modified} file(s). "
                "Proof data is retained in ProofDatabase."
            ),
        }

    return await asyncio.to_thread(_strip_sync)


@router.post("/cleanup-known-from-files")
async def cleanup_known_proofs_from_files(confirm: bool = Query(default=False)):
    """One-time cleanup: strip non-novel proof entries from brainstorm/paper files.

    Non-novel proofs are stored in ProofDatabase (no data loss).  This endpoint
    removes their raw Lean 4 code from brainstorm and paper .txt files so that
    compiler and RAG context is no longer polluted by standard known results.

    Requires explicit confirmation because it mutates brainstorm/paper files.
    Novel proof entries are preserved.
    """
    if system_config.generic_mode:
        raise HTTPException(
            status_code=501,
            detail={
                "lean4_enabled": False,
                "message": "Proof file cleanup is unavailable in hosted mode.",
            },
        )
    if not system_config.lean4_enabled:
        raise HTTPException(
            status_code=501,
            detail={
                "lean4_enabled": False,
                "message": "Proof file cleanup is unavailable while Lean 4 is disabled.",
            },
        )
    if not confirm:
        raise HTTPException(
            status_code=400,
            detail="Pass ?confirm=true to strip known proof entries from brainstorm and paper files.",
        )

    result = await _strip_known_proofs_from_files()
    return result


@router.get("/status", response_model=ProofStatusResponse)
async def get_proofs_status():
    """Return cached Lean 4 availability and proof-database status."""
    version = ""
    workspace_ready = False
    mathlib_commit = ""
    lsp_active = False
    z3_version = ""
    smt_available = False
    workspace_state = "disabled" if not system_config.lean4_enabled else "not_started"
    workspace_error = ""
    workspace_failure_kind = ""
    workspace_retry_available = False
    manual_check_ready, manual_check_message = await _get_manual_check_status()
    if system_config.lean4_enabled:
        try:
            client = get_lean4_client()
            workspace_status = client.get_workspace_status()
            workspace_state = str(workspace_status.get("state") or "not_started")
            workspace_ready = bool(workspace_status.get("ready"))
            workspace_error = str(workspace_status.get("error") or "")
            workspace_failure_kind = str(workspace_status.get("failure_kind") or "")
            workspace_retry_available = bool(workspace_status.get("retry_available"))
            version = client.get_cached_version()
            if workspace_ready:
                mathlib_commit = client.get_mathlib_commit()
            lsp_active = client.is_server_active()
        except Exception as exc:
            workspace_state = "failed"
            workspace_error = str(exc)
        if manual_check_ready:
            version_text = (version or "").strip().lower()
            version_unavailable = (
                bool(version_text)
                and ("not found" in version_text
                or "no such file" in version_text
                or "not recognized" in version_text)
            )
            if version_unavailable:
                manual_check_ready = False
                manual_check_message = "Lean 4 executable is not available."
            elif workspace_state == "failed" and workspace_retry_available:
                # Queuing a check restarts setup, so the controls stay usable.
                manual_check_message = (
                    f"{workspace_error or 'Lean 4 workspace preparation failed.'} "
                    f"{_LEAN_SETUP_RETRY_NOTICE}"
                )
            elif workspace_state == "failed":
                manual_check_ready = False
                manual_check_message = workspace_error or "Lean 4 workspace preparation failed."
            elif not workspace_ready:
                manual_check_message = "Lean 4 will finish preparing before verification."

    if system_config.smt_enabled:
        try:
            z3_version = await asyncio.wait_for(get_smt_client().get_version(), timeout=3.0)
            lowered_version = z3_version.lower()
            smt_available = bool(z3_version) and "not found" not in lowered_version and "no such file" not in lowered_version
        except Exception as exc:
            logger.warning("Failed to resolve Z3 status: %s", exc)

    return {
        "lean4_enabled": system_config.lean4_enabled,
        "lean4_runtime_available": bool(system_config.lean4_runtime_available),
        "lean4_user_enabled": bool(system_config.lean4_user_enabled),
        "lean4_unavailable_reason": system_config.lean4_unavailable_reason,
        "lean4_lsp_enabled": system_config.lean4_lsp_enabled,
        "lean4_path": _safe_path_label(system_config.lean4_path),
        "lean4_path_configured": bool(system_config.lean4_path),
        "lean4_workspace_dir": _safe_path_label(system_config.lean4_workspace_dir),
        "lean4_workspace_configured": bool(system_config.lean4_workspace_dir),
        "runtime_paths_redacted": True,
        "lean_version": version,
        "lean4_version": version,
        "lean4_proof_timeout": system_config.lean4_proof_timeout,
        "lean4_lsp_idle_timeout": system_config.lean4_lsp_idle_timeout,
        "proof_max_parallel_candidates": system_config.proof_max_parallel_candidates,
        "proof_single_shot_enabled": bool(system_config.proof_single_shot_enabled),
        "proof_master_proofs_enabled": bool(system_config.proof_master_proofs_enabled),
        "lsp_available": bool(system_config.lean4_enabled and system_config.lean4_lsp_enabled),
        "lsp_active": lsp_active,
        "workspace_ready": workspace_ready,
        "workspace_state": workspace_state,
        "workspace_error": workspace_error,
        "workspace_failure_kind": workspace_failure_kind,
        "workspace_retry_available": workspace_retry_available,
        "mathlib_commit": mathlib_commit,
        "smt_enabled": system_config.smt_enabled,
        "smt_available": smt_available,
        "z3_path": _safe_path_label(system_config.z3_path),
        "z3_path_configured": bool(system_config.z3_path),
        "smt_timeout": system_config.smt_timeout,
        "z3_version": z3_version,
        "manual_check_ready": manual_check_ready,
        "manual_check_message": manual_check_message,
        "proof_counts": proof_database.count_proofs_cached(),
        "manual_proof_counts": manual_proof_database.count_proofs_cached(),
    }


@router.post("/settings", response_model=ProofStatusResponse)
async def update_proof_settings(request: ProofSettingsUpdateRequest):
    """Update runtime Lean 4 proof settings for the current backend process."""
    if system_config.generic_mode:
        raise HTTPException(status_code=501, detail={"lean4_enabled": False, "message": "Lean 4 settings are unavailable in hosted mode."})

    next_single_shot = (
        bool(request.single_shot_proofs_enabled)
        if request.single_shot_proofs_enabled is not None
        else bool(system_config.proof_single_shot_enabled)
    )
    next_master = (
        bool(request.master_proofs_enabled)
        if request.master_proofs_enabled is not None
        else bool(system_config.proof_master_proofs_enabled)
    )
    if not (next_single_shot or next_master):
        raise HTTPException(
            status_code=400,
            detail="Keep at least one proof type on: single-shot proofs or master proofs.",
        )

    previous_lean_settings = (
        system_config.lean4_enabled,
        system_config.lean4_lsp_enabled,
        system_config.lean4_lsp_idle_timeout,
        system_config.lean4_path,
        system_config.lean4_workspace_dir,
    )
    previous_smt_settings = (
        system_config.smt_enabled,
        system_config.smt_timeout,
    )

    system_config.lean4_user_enabled = bool(request.enabled)
    reconcile_lean4_runtime_state()
    system_config.lean4_proof_timeout = int(request.timeout)
    if request.lean4_lsp_enabled is not None:
        system_config.lean4_lsp_enabled = bool(request.lean4_lsp_enabled)
    if request.lean4_lsp_idle_timeout is not None:
        system_config.lean4_lsp_idle_timeout = int(request.lean4_lsp_idle_timeout)
    if request.max_parallel_candidates is not None:
        system_config.proof_max_parallel_candidates = int(request.max_parallel_candidates)
    system_config.proof_single_shot_enabled = next_single_shot
    system_config.proof_master_proofs_enabled = next_master
    if request.smt_enabled is not None:
        system_config.smt_enabled = bool(request.smt_enabled)
    if request.smt_timeout is not None:
        system_config.smt_timeout = int(request.smt_timeout)

    lean_settings_changed = previous_lean_settings != (
        system_config.lean4_enabled,
        system_config.lean4_lsp_enabled,
        system_config.lean4_lsp_idle_timeout,
        system_config.lean4_path,
        system_config.lean4_workspace_dir,
    )
    smt_settings_changed = previous_smt_settings != (
        system_config.smt_enabled,
        system_config.smt_timeout,
    )

    if lean_settings_changed:
        await close_lean4_client()
        clear_lean4_client()
        if system_config.lean4_enabled:
            initialize_lean4_client()

    if smt_settings_changed:
        clear_smt_client()

    try:
        save_proof_runtime_settings()
    except RuntimeSettingsError as exc:
        logger.error("Failed to persist proof runtime settings: %s", exc)
        raise HTTPException(status_code=500, detail="Failed to persist proof runtime settings")

    return await get_proofs_status()


@router.post("/check", response_model=ProofRunQueueResponse)
async def run_manual_proof_check(request: ProofCheckRequest):
    """Queue a user-triggered proof check for one brainstorm or paper."""
    defer_provider_failure_reset("proof_check_start")
    return await queue_manual_proof_check(request)


async def queue_manual_proof_check(
    request: ProofCheckRequest,
    *,
    resume_progress: Optional[dict] = None,
) -> ProofRunQueueResponse:
    """Queue a proof check; Save & Restart also uses this to queue a check again.

    ``resume_progress`` continues the round numbering and empty-round streak of
    the run a Save & Restart replaces.
    """
    if not system_config.lean4_enabled:
        raise HTTPException(status_code=501, detail={"lean4_enabled": False, "message": "Lean 4 proof checks are disabled."})
    from backend.api.save_and_restart import RESTARTING_MESSAGE, save_and_restart

    if save_and_restart.restart_pending:
        raise HTTPException(status_code=409, detail=RESTARTING_MESSAGE)

    snapshot = await _get_runtime_snapshot(request)
    if snapshot is None:
        if _is_non_appending_manual_source(request):
            raise HTTPException(
                status_code=409,
                detail=(
                    "No manual proof runtime model configuration is available for this source. "
                    "Start the manual Aggregator or Single Paper Writer with configured proof roles, "
                    "or retry from a browser session with complete manual role settings."
                ),
            )
        raise HTTPException(
            status_code=409,
            detail="No proof runtime model configuration is available yet. Start autonomous research once before using manual proof checks.",
        )
    resolved_runtime_config = snapshot.model_dump(mode="json")
    snapshot = _apply_proof_model_override(snapshot, request)
    selected_role = snapshot.brainstorm if request.source_type == "brainstorm" else snapshot.paper
    if not selected_role.model_id or not snapshot.validator.model_id:
        raise HTTPException(
            status_code=409,
            detail="Proof runtime model configuration is incomplete. Select models for the proof role and validator, then try again.",
        )

    async with get_manual_proof_context_lock():
        binding = _session_binding_for_request(request)
        source = await _resolve_proof_source_adapter(request, binding=binding)
        run_id = await source.proof_database.get_live_context_run_id()
        source_fingerprint = await source.fingerprint()
        response = await proof_run_manager.queue(
            scope=source.scope,
            source_type=request.source_type,
            source_id=request.source_id,
            proof_store_id=source.proof_store_id,
            run_id=run_id,
            worker=lambda control: _run_manual_proof_check(
                request,
                control,
                snapshot,
                binding=binding,
            ),
            run_mode=request.run_mode,
            source_title=source.source_title,
            source_content_fingerprint=source_fingerprint,
            proof_set_revision=await source.proof_database.get_proof_set_revision(),
            event_callback=(
                _broadcast_manual_aggregator_proof_event
                if _is_manual_aggregator_request(request)
                else websocket.broadcast_event
            ),
            # Manual Aggregator proof activity is already durable in the
            # Aggregator event log, which its feed re-reads directly.
            journal_activity=not _is_manual_aggregator_request(request),
            no_discovery_round_limit=_request_no_discovery_round_limit(request),
            restart_request={
                # The model settings this check resolved, so the check queued
                # again after a restart uses them even before its workflow is back.
                # Queued again after a restart, it continues its own master
                # proofs rather than closing them a second time.
                "request": request.model_copy(
                    update={
                        "proof_runtime_config": resolved_runtime_config,
                        "restart_master_proofs": False,
                    }
                ).model_dump(mode="json"),
                "pinned_session_id": binding.pinned_session_id,
            },
            resume_progress=resume_progress,
            source_session_id=_check_session_id(request, binding),
        )
        get_lean4_client().start_workspace_bootstrap()
        return response


@router.get("/runs", response_model=ProofRunCollectionResponse)
async def list_proof_runs(
    response: Response,
    scope: Optional[Literal["autonomous", "manual"]] = Query(default=None),
    limit: int = Query(default=20, ge=1, le=50),
):
    """Return a bounded metadata-only proof-run collection for reconnect recovery."""
    response.headers["Cache-Control"] = "no-store"
    return await proof_run_manager.list_runs(limit=limit, scope=scope)


@router.get("/runs/by-source", response_model=ProofRunSourceLookupResponse)
async def lookup_proof_runs_by_source(
    response: Response,
    scope: Literal["autonomous", "manual"] = Query(...),
    source_type: ProofCheckSourceType = Query(...),
    source_id: str = Query(..., min_length=1, max_length=512),
    limit: int = Query(default=20, ge=1, le=50),
):
    """Resolve recent runs for one validated source when a queue response was lost."""
    response.headers["Cache-Control"] = "no-store"
    try:
        safe_source_id = _validate_proof_run_source_id(source_type, source_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return await proof_run_manager.find_by_source(
        scope=scope,
        source_type=source_type,
        source_id=safe_source_id,
        limit=limit,
    )


@router.get("/runs/{proof_run_id}", response_model=ProofRunSnapshot)
async def get_proof_run(proof_run_id: str, response: Response):
    response.headers["Cache-Control"] = "no-store"
    try:
        safe_proof_run_id = validate_single_path_component(
            proof_run_id,
            "proof run ID",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    snapshot = await proof_run_manager.get(safe_proof_run_id)
    if snapshot is None:
        raise HTTPException(status_code=404, detail="Proof run not found")
    return snapshot


@router.get("/runs/{proof_run_id}/activity", response_model=ProofRunActivityResponse)
async def get_proof_run_activity(
    proof_run_id: str,
    response: Response,
    after_sequence: int = Query(default=0, ge=0),
    limit: int = Query(default=ACTIVITY_REPLAY_PAGE_LIMIT, ge=0, le=ACTIVITY_REPLAY_PAGE_LIMIT),
):
    """Replay retained Live Activity a reloaded or resumed tab did not process."""
    response.headers["Cache-Control"] = "no-store"
    try:
        safe_proof_run_id = validate_single_path_component(
            proof_run_id,
            "proof run ID",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    activity = await proof_run_manager.get_activity(
        safe_proof_run_id,
        after_sequence=after_sequence,
        limit=limit,
    )
    if activity is None:
        raise HTTPException(status_code=404, detail="Proof run not found")
    return activity


@router.post("/runs/{proof_run_id}/stop", response_model=ProofRunSnapshot)
async def stop_proof_run(proof_run_id: str, request: ProofRunStopRequest):
    try:
        safe_proof_run_id = validate_single_path_component(
            proof_run_id,
            "proof run ID",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    defer_provider_failure_reset("proof_check_stop")
    try:
        snapshot = await proof_run_manager.stop(
            safe_proof_run_id,
            request.expected_lifecycle_generation,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    if snapshot is None:
        raise HTTPException(status_code=404, detail="Proof run not found")
    return snapshot


@router.patch(
    "/{proof_id}/live-context",
    response_model=ProofLiveContextMutationResponse,
)
async def update_proof_live_context(
    proof_id: str,
    request: ProofLiveContextMutationRequest,
    scope: Literal["autonomous", "manual"] = Query(default=PROOF_SCOPE_AUTONOMOUS),
    session_id: Optional[str] = Query(default=None),
):
    scoped_database = _proof_database_for_scope(scope, session_id)
    store_session_id = _proof_store_session_id(scope, session_id)
    try:
        proof = await scoped_database.get_proof(proof_id)
    except ValueError:
        proof = None
    if proof is None:
        raise HTTPException(status_code=404, detail="Proof not found")

    warnings = []
    dependents = await scoped_database.get_proofs_depending_on(proof_id)
    if dependents:
        warnings.append(f"{len(dependents)} stored proof(s) depend on this occurrence.")
    if proof.source_type in {"leanoj_final"}:
        warnings.append("This occurrence is a verified final-solution proof.")
    try:
        owning_run_id = await scoped_database.get_live_context_run_id()
        updated, revision = await scoped_database.set_live_context_status(
            proof_id=proof_id,
            status=request.status,
            expected_run_id=request.expected_run_id,
            expected_proof_set_revision=request.expected_proof_set_revision,
            actor=request.actor,
            reason=request.reason,
            owning_run_id=owning_run_id,
            expected_theorem_hash=request.expected_theorem_hash,
            expected_lean_hash=request.expected_lean_hash,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Proof not found")
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc))

    assistant_proof_search_coordinator.invalidate_live_context_occurrence(proof_id)

    async def _refresh_proof_search_after_live_context_update() -> None:
        try:
            await proof_search_service.rebuild_index()
        except Exception as exc:
            logger.warning(
                "Proof-search refresh failed after live-context update for %s: %s",
                str(proof_id)[:120],
                str(exc)[:240],
            )

    asyncio.create_task(_refresh_proof_search_after_live_context_update())
    normalized_scope = (scope or PROOF_SCOPE_AUTONOMOUS).strip().lower()
    await websocket.broadcast_event(
        "proof_live_context_updated",
        {
            "scope": normalized_scope,
            "session_id": store_session_id,
            "proof_id": proof_id,
            "run_id": request.expected_run_id,
            "live_context_status": updated.live_context_status,
            "proof_set_revision": revision,
        },
    )
    return ProofLiveContextMutationResponse(
        scope=normalized_scope,
        proof_id=proof_id,
        run_id=request.expected_run_id,
        live_context_status=updated.live_context_status,
        live_context_pruned_at=updated.live_context_pruned_at,
        proof_search_refresh_scheduled=True,
        proof_set_revision=revision,
        warnings=warnings,
    )


@router.patch(
    "/live-context/bulk",
    response_model=ProofLiveContextBulkMutationResponse,
)
async def update_proof_live_context_bulk(
    request: ProofLiveContextBulkMutationRequest,
    scope: Literal["autonomous", "manual"] = Query(default=PROOF_SCOPE_AUTONOMOUS),
    session_id: Optional[str] = Query(default=None),
):
    scoped_database = _proof_database_for_scope(scope, session_id)
    store_session_id = _proof_store_session_id(scope, session_id)
    try:
        owning_run_id = await scoped_database.get_live_context_run_id()
        updated_records, changed_proof_ids, revision = (
            await scoped_database.set_live_context_status_bulk(
                items=[item.model_dump() for item in request.items],
                expected_proof_set_revision=request.expected_proof_set_revision,
                owning_run_id=owning_run_id,
            )
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Proof not found")
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc))

    normalized_scope = (scope or PROOF_SCOPE_AUTONOMOUS).strip().lower()
    changed_ids = set(changed_proof_ids)
    results = []
    for updated in updated_records:
        warnings = []
        dependents = await scoped_database.get_proofs_depending_on(updated.proof_id)
        if dependents:
            warnings.append(f"{len(dependents)} stored proof(s) depend on this occurrence.")
        if updated.source_type in {"leanoj_final"}:
            warnings.append("This occurrence is a verified final-solution proof.")
        results.append(
            ProofLiveContextBulkMutationResult(
                proof_id=updated.proof_id,
                run_id=str(updated.run_id or f"legacy:{updated.source_type}:{updated.source_id}"),
                live_context_status=updated.live_context_status,
                live_context_pruned_at=updated.live_context_pruned_at,
                warnings=warnings,
            )
        )

    if changed_proof_ids:
        for proof_id in changed_proof_ids:
            assistant_proof_search_coordinator.invalidate_live_context_occurrence(proof_id)
        # An earlier session's topic IDs repeat the current session's, so its
        # proofs never refresh the live brainstorm context.
        refreshes_live_brainstorm = scoped_database is _get_scoped_proof_database(scope)
        for updated in updated_records:
            if refreshes_live_brainstorm and updated.proof_id in changed_ids:
                asyncio.create_task(
                    _refresh_active_brainstorm_projection(
                        proof=updated,
                        requesting_run_id=owning_run_id,
                    )
                )

        async def _refresh_proof_search_after_bulk_live_context_update() -> None:
            try:
                await proof_search_service.rebuild_index()
            except Exception as exc:
                logger.warning(
                    "Proof-search refresh failed after bulk live-context update for %s: %s",
                    ",".join(changed_proof_ids)[:240],
                    str(exc)[:240],
                )

        asyncio.create_task(_refresh_proof_search_after_bulk_live_context_update())

        for result in results:
            if result.proof_id not in changed_ids:
                continue
            await websocket.broadcast_event(
                "proof_live_context_updated",
                {
                    "scope": normalized_scope,
                    "session_id": store_session_id,
                    "proof_id": result.proof_id,
                    "run_id": result.run_id,
                    "live_context_status": result.live_context_status,
                    "proof_set_revision": revision,
                },
            )

    return ProofLiveContextBulkMutationResponse(
        scope=normalized_scope,
        results=results,
        changed_proof_ids=changed_proof_ids,
        proof_search_refresh_scheduled=bool(changed_proof_ids),
        proof_set_revision=revision,
    )


@router.get("/library", response_model=ProofLibraryResponse)
async def get_proof_library(
    novel_only: Optional[bool] = None,
    category: Optional[ProofLibraryCategory] = Query(default=None),
    scope: str = Query(default=PROOF_SCOPE_AUTONOMOUS),
):
    """Return archived proofs for the selected proof-library scope."""
    normalized_scope = (scope or PROOF_SCOPE_AUTONOMOUS).strip().lower()
    normalized_category = normalize_proof_library_category(category, novel_only)
    if normalized_scope == PROOF_SCOPE_MANUAL:
        all_proofs = await manual_proof_database.list_proof_library_from_history(
            _manual_proof_history_root(),
            novel_only=None,
            category="all",
        )
        proofs = await manual_proof_database.list_proof_library_from_history(
            _manual_proof_history_root(),
            novel_only=novel_only,
            category=normalized_category,
        )
    elif normalized_scope == PROOF_SCOPE_AUTONOMOUS:
        all_proofs = await proof_database.list_proof_library(
            novel_only=None,
            category="all",
        )
        proofs = await proof_database.list_proof_library(
            novel_only=novel_only,
            category=normalized_category,
        )
    else:
        raise HTTPException(status_code=400, detail="Proof scope must be 'autonomous' or 'manual'.")
    novel_count = sum(
        1 for p in all_proofs
        if p.get("novel") and is_prompt_injection_novel_tier(p.get("novelty_tier", ""))
    )
    duplicate_novel_count = sum(
        1 for p in all_proofs if is_duplicate_novel_tier(p.get("novelty_tier", ""))
    )
    not_novel_count = sum(
        1 for p in all_proofs if is_not_novel_tier(p.get("novelty_tier", "not_novel"))
    )
    normalized_all = _annotate_novelty_group_memberships(all_proofs)
    listed_ids = {
        (str(proof.get("run_id") or proof.get("session_id") or ""), str(proof.get("proof_id") or ""))
        for proof in proofs
    }
    normalized_proofs = [
        proof
        for proof in normalized_all
        if (
            str(proof.get("run_id") or proof.get("session_id") or ""),
            str(proof.get("proof_id") or ""),
        ) in listed_ids
    ]
    return {
        "proofs": normalized_proofs,
        "counts": {
            "total": len(normalized_all),
            "listed": len(normalized_proofs),
            "novel": novel_count,
            "duplicate_novel": duplicate_novel_count,
            "not_novel": not_novel_count,
            "live_context_active": sum(
                1
                for proof in normalized_all
                if proof.get("live_context_status", "active") != "pruned"
            ),
            "live_context_pruned": sum(
                1
                for proof in normalized_all
                if proof.get("live_context_status", "active") == "pruned"
            ),
        },
        "scope": normalized_scope,
        "category": normalized_category,
    }


@router.get("/library/{session_id}/{proof_id}", response_model=ProofLibraryEntry)
async def get_library_proof(
    session_id: str,
    proof_id: str,
    scope: str = Query(default=PROOF_SCOPE_AUTONOMOUS),
):
    """Return one archived proof's full record, Lean code included.

    Novelty-group backlinks come from that session's own proofs: proof and run
    IDs repeat across sessions.
    """
    normalized_scope = (scope or PROOF_SCOPE_AUTONOMOUS).strip().lower()
    try:
        if normalized_scope == PROOF_SCOPE_MANUAL:
            proof = await manual_proof_database.get_library_proof_from_history(
                _manual_proof_history_root(),
                session_id,
                proof_id,
            )
            session_proofs = await manual_proof_database.list_library_run_proofs_from_history(
                _manual_proof_history_root(),
                session_id,
            )
        elif normalized_scope == PROOF_SCOPE_AUTONOMOUS:
            proof = await proof_database.get_library_proof(session_id, proof_id)
            session_proofs = await proof_database.list_library_session_proofs(session_id)
        else:
            raise HTTPException(
                status_code=400, detail="Proof scope must be 'autonomous' or 'manual'."
            )
    except ValueError:
        raise HTTPException(status_code=404, detail="Proof not found")
    if proof is None:
        raise HTTPException(status_code=404, detail="Proof not found")
    normalized = _normalize_proof_response_provenance(proof)
    annotated = next(
        (
            item
            for item in _annotate_novelty_group_memberships(session_proofs)
            if item.get("session_id") == normalized.get("session_id")
            and item.get("run_id") == normalized.get("run_id")
            and item.get("proof_id") == normalized.get("proof_id")
        ),
        None,
    )
    if annotated is not None:
        for key in ("novelty_group_proof_ids", "novelty_group_anchor_proof_ids"):
            normalized[key] = list(annotated.get(key) or [])
    return normalized


@router.get(
    "/library/{session_id}/{proof_id}/master-proof",
    response_model=MasterProofBundleResponse,
)
async def get_library_master_proof_bundle(
    session_id: str,
    proof_id: str,
    scope: str = Query(default=PROOF_SCOPE_AUTONOMOUS),
):
    """Download an archived master proof with its solved template and every step."""
    proof, lean_code = await _get_archived_export(session_id, proof_id, scope)
    return await _master_proof_bundle_response(dict(proof), lean_code)


@router.get("/library/{session_id}/{proof_id}/certificate", response_model=ProofCertificateResponse)
async def get_library_proof_certificate(
    session_id: str,
    proof_id: str,
    scope: str = Query(default=PROOF_SCOPE_AUTONOMOUS),
):
    """Export an archived proof certificate keyed by its validated run and proof IDs."""
    proof, lean_code = await _get_archived_export(session_id, proof_id, scope)
    return await _certificate_response(proof, lean_code)


@router.get("/library/{session_id}/{proof_id}/certificate.lean")
async def get_library_proof_certificate_lean(
    session_id: str,
    proof_id: str,
    scope: str = Query(default=PROOF_SCOPE_AUTONOMOUS),
):
    """Export archived Lean source keyed by its validated run and proof IDs."""
    proof, lean_code = await _get_archived_export(session_id, proof_id, scope)
    return PlainTextResponse(
        content=lean_code,
        headers={"Content-Disposition": f'attachment; filename="{proof["proof_id"]}.lean"'},
    )


@router.get(
    "/library/{session_id}/{proof_id}/novelty-group",
    response_model=ProofNoveltyGroupResponse,
)
async def get_library_proof_novelty_group(
    session_id: str,
    proof_id: str,
    scope: str = Query(default=PROOF_SCOPE_AUTONOMOUS),
):
    """Download an archived finite proof group used for one novelty ranking."""
    normalized_scope = (scope or PROOF_SCOPE_AUTONOMOUS).strip().lower()
    if normalized_scope == PROOF_SCOPE_MANUAL:
        archived_proofs = await manual_proof_database.list_proof_library_from_history(
            _manual_proof_history_root(),
            novel_only=None,
            category="all",
        )
    elif normalized_scope == PROOF_SCOPE_AUTONOMOUS:
        archived_proofs = await proof_database.list_proof_library(
            novel_only=None,
            category="all",
        )
        archived_proofs = [
            proof
            for proof in archived_proofs
            if str(proof.get("session_id") or proof.get("run_id") or "") == session_id
        ]
    else:
        raise HTTPException(status_code=400, detail="Proof scope must be 'autonomous' or 'manual'.")
    normalized_anchor = _resolve_novelty_group_anchor(
        _annotate_novelty_group_memberships(archived_proofs),
        proof_id,
    )
    anchor_id = str(normalized_anchor.get("proof_id") or "")
    requested_ids = list(normalized_anchor.get("novelty_group_proof_ids") or [])
    if anchor_id not in requested_ids:
        requested_ids.append(anchor_id)
    members = []
    missing = []
    for member_id in requested_ids:
        try:
            member, lean_code = await _get_archived_export(session_id, member_id, scope)
        except HTTPException as exc:
            if exc.status_code == 404:
                missing.append(member_id)
                continue
            raise
        normalized_member = _normalize_proof_response_provenance(member)
        if normalized_member["run_id"] != normalized_anchor["run_id"]:
            raise HTTPException(
                status_code=409,
                detail={
                    "message": "The stored novelty group references a proof occurrence from another run.",
                    "proof_id": member_id,
                    "expected_run_id": normalized_anchor["run_id"],
                    "actual_run_id": normalized_member["run_id"],
                },
            )
        members.append(
            ProofNoveltyGroupMember(
                proof_id=normalized_member["proof_id"],
                theorem_name=normalized_member.get("theorem_name", ""),
                theorem_statement=normalized_member["theorem_statement"],
                lean_code=lean_code,
                run_id=normalized_member["run_id"],
                novelty_tier=normalized_member["novelty_tier"],
            )
        )
    if missing:
        raise HTTPException(
            status_code=409,
            detail={
                "message": "The stored novelty group references unavailable archived proof occurrences.",
                "missing_proof_ids": missing,
            },
        )
    payload = ProofNoveltyGroupResponse(
        anchor_proof_id=anchor_id,
        run_id=normalized_anchor["run_id"],
        novelty_tier=normalized_anchor["novelty_tier"],
        group_claim=normalized_anchor.get("novelty_group_claim", ""),
        group_proof_ids=requested_ids,
        proofs=members,
    )
    return JSONResponse(
        content=payload.model_dump(mode="json"),
        headers={
            "Content-Disposition": f'attachment; filename="{anchor_id}_novelty_group.json"'
        },
    )


async def _certificate_response(proof, lean_code: str) -> JSONResponse:
    """Build the common typed certificate payload for live and archived proofs."""
    normalized = _normalize_proof_response_provenance(proof)
    compile_receipt = normalized.get("compile_receipt")
    if compile_receipt and hasattr(compile_receipt, "model_dump"):
        compile_receipt_payload = compile_receipt
    elif compile_receipt:
        from backend.shared.models import LeanCompileReceipt
        compile_receipt_payload = LeanCompileReceipt.model_validate(compile_receipt)
    else:
        compile_receipt_payload = None
    payload = ProofCertificateResponse(
        proof_id=normalized["proof_id"],
        theorem_statement=normalized["theorem_statement"],
        theorem_name=normalized.get("theorem_name", ""),
        lean_code=lean_code,
        solver=normalized.get("solver") or "Lean 4",
        proof_kind=(
            "master_proof" if normalized.get("proof_kind") == "master_proof" else "individual"
        ),
        master_proof=(
            normalized.get("master_proof")
            if normalized.get("proof_kind") == "master_proof"
            else None
        ),
        lean_version=(compile_receipt_payload.lean_version if compile_receipt_payload else ""),
        mathlib_commit=(
            compile_receipt_payload.mathlib_revision if compile_receipt_payload else ""
        ),
        verified_at=(
            compile_receipt_payload.completed_at.isoformat()
            if compile_receipt_payload
            else None
        ),
        source_type=normalized.get("source_type", ""),
        source_id=normalized.get("source_id", ""),
        source_title=normalized.get("source_title", ""),
        run_id=normalized["run_id"],
        user_prompt=normalized["user_prompt"],
        novel=bool(normalized.get("novel")),
        novelty_tier=normalized["novelty_tier"],
        novelty_reasoning=normalized.get("novelty_reasoning", ""),
        novelty_scope=normalized.get("novelty_scope", "standalone"),
        novelty_group_claim=normalized.get("novelty_group_claim", ""),
        novelty_group_proof_ids=list(
            normalized.get("novelty_group_proof_ids") or []
        ),
        independent_novelty_tier=normalized["independent_novelty_tier"],
        independent_novelty_reasoning=normalized["independent_novelty_reasoning"],
        hypothesis_status=normalized["hypothesis_status"],
        hypothesis_status_reason=normalized["hypothesis_status_reason"],
        hypothesis_probe=normalized["hypothesis_probe"],
        exact_duplicate_proof_id=normalized.get("exact_duplicate_proof_id", ""),
        exact_duplicate_run_id=normalized.get("exact_duplicate_run_id", ""),
        artifact_purpose=normalized.get("artifact_purpose") or "verified_occurrence",
        canonical_identity_version=normalized.get("canonical_identity_version", ""),
        canonical_theorem_statement_hash=normalized.get(
            "canonical_theorem_statement_hash",
            "",
        ),
        canonical_lean_code_hash=normalized.get("canonical_lean_code_hash", ""),
        client_proof_id=normalized.get("client_proof_id", ""),
        canonical_locator=normalized.get("canonical_locator"),
        canonical_locator_digest=normalized.get("canonical_locator_digest", ""),
        compile_receipt=compile_receipt_payload,
        verification_evidence_status=normalized.get(
            "verification_evidence_status", "legacy_unrecorded"
        ),
        portable_dependencies=list(normalized.get("portable_dependencies") or []),
        attempt_count=normalized.get("attempt_count") or 0,
        solver_hints=list(normalized.get("solver_hints") or []),
        dependencies=list(normalized.get("dependencies") or []),
        live_context_status=normalized.get("live_context_status", "active"),
        live_context_owner_run_id=normalized.get("live_context_owner_run_id", ""),
        live_context_pruned_at=normalized.get("live_context_pruned_at"),
        live_context_pruned_by=normalized.get("live_context_pruned_by"),
        live_context_prune_reason=normalized.get("live_context_prune_reason", ""),
        live_context_prune_validator_reasoning=normalized.get(
            "live_context_prune_validator_reasoning", ""
        ),
        live_context_prune_snapshot_revision=normalized.get(
            "live_context_prune_snapshot_revision"
        ),
        live_context_prune_trigger_reasons=list(
            normalized.get("live_context_prune_trigger_reasons") or []
        ),
    )
    return JSONResponse(content=payload.model_dump(mode="json"))


@router.get("/{proof_id}/certificate", response_model=ProofCertificateResponse)
async def get_proof_certificate(
    proof_id: str,
    scope: str = Query(default=PROOF_SCOPE_AUTONOMOUS),
    session_id: Optional[str] = Query(default=None),
):
    """Return a machine-readable proof certificate JSON payload."""
    scoped_proof_database = _proof_database_for_scope(scope, session_id)
    proof = await _get_proof_or_404(proof_id, scoped_proof_database)

    lean_code = await _get_export_lean_code(proof_id, scoped_proof_database)
    response = await _certificate_response(proof, lean_code)
    response.headers["Content-Disposition"] = f'attachment; filename="{proof_id}_certificate.json"'
    return response


@router.get("/{proof_id}/certificate.lean")
async def get_proof_certificate_lean(
    proof_id: str,
    scope: str = Query(default=PROOF_SCOPE_AUTONOMOUS),
    session_id: Optional[str] = Query(default=None),
):
    """Return the raw saved Lean file for a proof."""
    scoped_proof_database = _proof_database_for_scope(scope, session_id)
    proof = await _get_proof_or_404(proof_id, scoped_proof_database)

    lean_code = await _get_export_lean_code(proof_id, scoped_proof_database)
    return PlainTextResponse(
        content=lean_code or proof.lean_code,
        headers={
            "Content-Disposition": f'attachment; filename="{proof_id}.lean"',
        },
    )


@router.get("/{proof_id}/master-proof", response_model=MasterProofBundleResponse)
async def get_master_proof_bundle(
    proof_id: str,
    scope: str = Query(default=PROOF_SCOPE_AUTONOMOUS),
    session_id: Optional[str] = Query(default=None),
):
    """Download a master proof with its solved template and every step."""
    proof = await _get_proof_or_404(proof_id, _proof_database_for_scope(scope, session_id))
    return await _master_proof_bundle_response(proof.model_dump(mode="json"), proof.lean_code)


@router.get("/{proof_id}/novelty-group", response_model=ProofNoveltyGroupResponse)
async def get_proof_novelty_group(
    proof_id: str,
    scope: str = Query(default=PROOF_SCOPE_AUTONOMOUS),
    session_id: Optional[str] = Query(default=None),
):
    """Download the finite verified proof group used for a group-scoped novelty rank."""
    scoped_proof_database = _proof_database_for_scope(scope, session_id)
    all_proofs = await scoped_proof_database.get_all_proofs()
    normalized_anchor = _resolve_novelty_group_anchor(
        _annotate_novelty_group_memberships(all_proofs),
        proof_id,
    )
    anchor_id = str(normalized_anchor.get("proof_id") or "")
    run_id = normalized_anchor["run_id"]
    requested_ids = list(normalized_anchor.get("novelty_group_proof_ids") or [])
    if anchor_id not in requested_ids:
        requested_ids.append(anchor_id)
    by_id = {
        proof.proof_id: proof
        for proof in all_proofs
        if str(proof.run_id or f"{proof.source_type}:{proof.source_id}") == run_id
    }
    missing = [member_id for member_id in requested_ids if member_id not in by_id]
    if missing:
        raise HTTPException(
            status_code=409,
            detail={
                "message": "The stored novelty group references unavailable proof occurrences.",
                "missing_proof_ids": missing,
            },
        )
    members = [
        ProofNoveltyGroupMember(
            proof_id=member.proof_id,
            theorem_name=member.theorem_name,
            theorem_statement=member.theorem_statement,
            lean_code=member.lean_code,
            run_id=run_id,
            novelty_tier=member.novelty_tier,
        )
        for member_id in requested_ids
        for member in [by_id[member_id]]
    ]
    payload = ProofNoveltyGroupResponse(
        anchor_proof_id=anchor_id,
        run_id=run_id,
        novelty_tier=normalized_anchor["novelty_tier"],
        group_claim=normalized_anchor.get("novelty_group_claim", ""),
        group_proof_ids=requested_ids,
        proofs=members,
    )
    return JSONResponse(
        content=payload.model_dump(mode="json"),
        headers={
            "Content-Disposition": f'attachment; filename="{anchor_id}_novelty_group.json"'
        },
    )


@router.get("/{proof_id}/dependencies")
async def get_proof_dependencies(
    proof_id: str,
    scope: str = Query(default=PROOF_SCOPE_AUTONOMOUS),
    session_id: Optional[str] = Query(default=None),
):
    """Return one proof's dependency edges plus reverse MOTO ancestry."""
    if not system_config.lean4_enabled:
        raise HTTPException(status_code=501, detail={"lean4_enabled": False, "message": "Proof dependency data is unavailable while Lean 4 is disabled."})

    scoped_proof_database = _proof_database_for_scope(scope, session_id)
    proof = await _get_proof_or_404(proof_id, scoped_proof_database)

    dependencies = await scoped_proof_database.get_dependencies(proof_id)
    reverse_dependencies = await scoped_proof_database.get_proofs_depending_on(proof_id)
    mathlib_reverse_usage = []
    seen_mathlib_names = set()
    for dependency in dependencies:
        if dependency.kind != "mathlib" or not dependency.name or dependency.name in seen_mathlib_names:
            continue
        seen_mathlib_names.add(dependency.name)
        dependents = [
            dependent
            for dependent in await scoped_proof_database.get_proofs_using_mathlib(dependency.name)
            if dependent.proof_id != proof.proof_id
        ]
        if not dependents:
            continue
        mathlib_reverse_usage.append(
            {
                "name": dependency.name,
                "source_ref": dependency.source_ref,
                "dependents": [
                    {
                        "proof_id": dependent.proof_id,
                        "theorem_name": dependent.theorem_name,
                        "theorem_statement": dependent.theorem_statement,
                        "source_type": dependent.source_type,
                        "source_id": dependent.source_id,
                        "live_context_status": dependent.live_context_status,
                        "live_context_owner_run_id": dependent.live_context_owner_run_id,
                    }
                    for dependent in dependents
                ],
            }
        )
    return {
        "proof_id": proof.proof_id,
        "depends_on": [dependency.model_dump(mode="json") for dependency in dependencies],
        "depended_on_by": [
            {
                "proof_id": dependent.proof_id,
                "theorem_name": dependent.theorem_name,
                "theorem_statement": dependent.theorem_statement,
                "source_type": dependent.source_type,
                "source_id": dependent.source_id,
                "live_context_status": dependent.live_context_status,
                "live_context_owner_run_id": dependent.live_context_owner_run_id,
            }
            for dependent in reverse_dependencies
        ],
        "mathlib_depended_on_by": mathlib_reverse_usage,
    }


@router.get("/graph")
async def get_proof_graph(
    scope: str = Query(default=PROOF_SCOPE_AUTONOMOUS),
    session_id: Optional[str] = Query(default=None),
):
    """Return the full proof dependency graph in one payload."""
    if not system_config.lean4_enabled:
        raise HTTPException(status_code=501, detail={"lean4_enabled": False, "message": "Proof dependency data is unavailable while Lean 4 is disabled."})

    scoped_proof_database = _proof_database_for_scope(scope, session_id)
    graph = await scoped_proof_database.get_graph()
    return {
        **graph,
        "proof_counts": scoped_proof_database.count_proofs(),
        "scope": (scope or PROOF_SCOPE_AUTONOMOUS).strip().lower(),
    }


@router.get("/mathlib/{lemma_name}/dependents")
async def get_mathlib_dependents(
    lemma_name: str,
    scope: str = Query(default=PROOF_SCOPE_AUTONOMOUS),
    session_id: Optional[str] = Query(default=None),
):
    """Return proofs that depend on one Mathlib declaration."""
    if not system_config.lean4_enabled:
        raise HTTPException(status_code=501, detail={"lean4_enabled": False, "message": "Proof dependency data is unavailable while Lean 4 is disabled."})

    scoped_proof_database = _proof_database_for_scope(scope, session_id)
    dependents = await scoped_proof_database.get_proofs_using_mathlib(lemma_name)
    return {
        "name": lemma_name,
        "dependents": [
            {
                "proof_id": dependent.proof_id,
                "theorem_name": dependent.theorem_name,
                "theorem_statement": dependent.theorem_statement,
                "source_type": dependent.source_type,
                "source_id": dependent.source_id,
                "live_context_status": dependent.live_context_status,
                "live_context_owner_run_id": dependent.live_context_owner_run_id,
            }
            for dependent in dependents
        ],
    }


@router.get("/{proof_id}")
async def get_proof(
    proof_id: str,
    scope: str = Query(default=PROOF_SCOPE_AUTONOMOUS),
    session_id: Optional[str] = Query(default=None),
):
    """Return a single proof record with full Lean code."""
    proof = await _get_proof_or_404(proof_id, _proof_database_for_scope(scope, session_id))
    return _normalize_proof_response_provenance(proof)
