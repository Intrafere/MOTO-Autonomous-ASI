"""
Autonomous Research API Routes - REST endpoints for autonomous research mode.
Includes Tier 1 (Brainstorm), Tier 2 (Paper Writing), and Tier 3 (Final Answer) endpoints.
"""
import asyncio
import logging
import hashlib
import shutil
import tempfile
from contextlib import AsyncExitStack
from datetime import datetime
from pathlib import Path
from typing import Optional, Any, Dict, List
from fastapi import APIRouter, HTTPException, Response

from backend.api.provider_failure_reset import (
    defer_provider_failure_reset,
    reset_provider_failures_for_user_action,
)
from backend.shared.cli_control import remember_start_request
from backend.api.autonomous_auto_resume import (
    AUTO_START_CANCELLED_STATUS,
    autonomous_auto_resume,
)
from backend.autonomous.core.autonomous_director import autonomous_director
from backend.shared.models import (
    DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH,
    AutonomousResearchStartRequest,
    AutonomousResearchStatusResponse,
    AutonomousTerminalEvent,
    CritiqueRequest,
    DirectAnswerResponse,
    DirectorControlRequest,
    DirectorOptionsRequest,
    PaperPruneBatchRequest,
    PaperPruneBatchResponse,
    PaperPruneBatchResult,
)
from backend.shared.path_safety import (
    resolve_path_within_root,
    validate_single_path_component,
)
from backend.autonomous.core.autonomous_coordinator import autonomous_coordinator
from backend.autonomous.memory.research_metadata import research_metadata, ResearchMetadata
from backend.autonomous.memory.brainstorm_memory import brainstorm_memory, BrainstormMemory
from backend.autonomous.memory.paper_library import paper_library, PaperLibrary
from backend.autonomous.memory.final_answer_memory import final_answer_memory, FinalAnswerMemory
from backend.autonomous.memory.session_manager import session_manager
from backend.autonomous.memory.direct_answer_memory import direct_answer_memory
from backend.autonomous.memory.session_write_authority import autonomous_session_write
from backend.autonomous.memory.autonomous_api_logger import autonomous_api_logger
from backend.aggregator.core.coordinator import coordinator
from backend.aggregator.memory.shared_training import shared_training_memory
from backend.compiler.core.compiler_coordinator import compiler_coordinator
from backend.leanoj.core.leanoj_coordinator import leanoj_coordinator
from backend.shared.boost_logger import boost_logger
from backend.shared.config import system_config
from backend.shared.embedding_readiness import require_embedding_provider_ready
from backend.shared.log_redaction import redact_log_text
from backend.shared.workflow_start_guard import WorkflowLease, workflow_start_guard
from backend.shared.proof_search.assistant_coordinator import assistant_proof_search_coordinator
from backend.shared.translation.service import translation_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/auto-research", tags=["autonomous"])
AUTONOMOUS_WORKFLOW_OWNER = "autonomous"
_autonomous_workflow_lease: WorkflowLease | None = None


def _release_autonomous_workflow_lease() -> None:
    global _autonomous_workflow_lease
    workflow_start_guard.release(_autonomous_workflow_lease)
    _autonomous_workflow_lease = None


def _on_autonomous_terminal() -> None:
    _release_autonomous_workflow_lease()
    terminal_event = autonomous_coordinator._terminal_event
    # A run the 24/7 Director owns is the Director's to continue, never auto-resume's.
    if autonomous_director.note_terminal(terminal_event):
        return
    autonomous_auto_resume.note_terminal(terminal_event)


autonomous_coordinator.top_level_terminal_callback = _on_autonomous_terminal
workflow_start_guard.add_commit_observer(autonomous_auto_resume.note_workflow_committed)
workflow_start_guard.add_commit_observer(autonomous_director.note_workflow_committed)


def _get_active_autonomous_session_id() -> str:
    """Return the active autonomous session identifier, falling back to legacy mode."""
    return session_manager.session_id if session_manager.is_session_active else "legacy"


def _validate_history_session_id(session_id: str) -> None:
    """Reject malformed history session identifiers before building any filesystem paths."""
    if not session_id:
        raise HTTPException(status_code=400, detail="Session ID is required")


def _parse_api_log_timestamp(timestamp: Optional[str]) -> datetime:
    """Parse log timestamps for sorting and deduplication."""
    if not timestamp:
        return datetime.min

    try:
        return datetime.fromisoformat(timestamp)
    except ValueError:
        return datetime.min


def _infer_api_log_workflow(entry: Dict[str, Any]) -> str:
    """Infer workflow namespace for legacy API log entries."""
    workflow = str(entry.get("workflow") or "").strip().lower()
    if workflow:
        return workflow

    role_id = str(entry.get("role_id") or "")
    task_id = str(entry.get("task_id") or "")
    if role_id.startswith("leanoj_") or task_id.startswith("leanoj_"):
        return "leanoj"
    return "autonomous"


def _normalize_autonomous_api_log(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize autonomous log entries into the combined API log shape."""
    return {
        **entry,
        "source": "api",
        "boosted": bool(entry.get("boosted", False)),
        "boost_mode": entry.get("boost_mode"),
        "provider": entry.get("provider") or "unknown",
        "phase": entry.get("phase") or "unknown",
        "workflow": _infer_api_log_workflow(entry),
        "prompt_preview": entry.get("prompt_preview") or "",
        "prompt_full": entry.get("prompt_full") or "",
        "response_preview": entry.get("response_preview") or "",
        "response_full": entry.get("response_full") or "",
    }


def _normalize_boost_api_log(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize boost log entries so they can be shown in the main API log view."""
    prompt_preview = entry.get("prompt_preview") or ""
    response_preview = entry.get("response_preview") or ""
    response_full = entry.get("response_full") or ""

    return {
        **entry,
        "source": "boost",
        "boosted": True,
        "provider": entry.get("provider") or "openrouter",
        "phase": entry.get("phase") or "boost",
        "workflow": _infer_api_log_workflow(entry),
        "prompt_preview": prompt_preview,
        "prompt_full": entry.get("prompt_full") or "",
        "response_preview": response_preview,
        "response_full": response_full,
    }


def _build_api_log_match_key(entry: Dict[str, Any]) -> tuple:
    """Build a stable key used to deduplicate boost entries already logged elsewhere."""
    return (
        entry.get("task_id") or "",
        entry.get("role_id") or "",
        entry.get("model") or "",
        bool(entry.get("success", True)),
    )


def _merge_combined_api_logs(
    autonomous_logs: List[Dict[str, Any]],
    boost_logs: List[Dict[str, Any]],
    limit: int,
) -> List[Dict[str, Any]]:
    """
    Combine autonomous and boost logs into one list.

    Autonomous boosted calls are often already mirrored into the autonomous logger,
    so boost entries are merged into matching autonomous entries when possible.
    """
    combined_logs = [_normalize_autonomous_api_log(entry) for entry in autonomous_logs]
    candidate_map: Dict[tuple, List[int]] = {}

    for index, entry in enumerate(combined_logs):
        candidate_map.setdefault(_build_api_log_match_key(entry), []).append(index)

    for raw_boost_entry in boost_logs:
        boost_entry = _normalize_boost_api_log(raw_boost_entry)
        boost_timestamp = _parse_api_log_timestamp(boost_entry.get("timestamp"))
        matching_indices = candidate_map.get(_build_api_log_match_key(boost_entry), [])
        merged = False

        for index in matching_indices:
            existing_entry = combined_logs[index]
            if existing_entry.get("_boost_merged"):
                continue

            existing_timestamp = _parse_api_log_timestamp(existing_entry.get("timestamp"))
            if abs((existing_timestamp - boost_timestamp).total_seconds()) > 2:
                continue

            existing_entry["source"] = "api+boost"
            existing_entry["boosted"] = True
            existing_entry["boost_mode"] = boost_entry.get("boost_mode")
            existing_entry["_boost_merged"] = True

            if not existing_entry.get("prompt_full"):
                existing_entry["prompt_full"] = boost_entry.get("prompt_full") or ""
            if not existing_entry.get("prompt_preview"):
                existing_entry["prompt_preview"] = boost_entry.get("prompt_preview") or ""
            if not existing_entry.get("response_full"):
                existing_entry["response_full"] = boost_entry.get("response_full") or ""
            if not existing_entry.get("response_preview"):
                existing_entry["response_preview"] = boost_entry.get("response_preview") or ""

            merged = True
            break

        if not merged:
            combined_logs.append(boost_entry)

    combined_logs.sort(
        key=lambda entry: _parse_api_log_timestamp(entry.get("timestamp")),
        reverse=True,
    )

    for entry in combined_logs:
        entry.pop("_boost_merged", None)

    return combined_logs[:limit]


def _build_combined_api_stats(logs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Build summary stats for the merged API log view."""
    if not logs:
        return {
            "total_calls": 0,
            "successful_calls": 0,
            "failed_calls": 0,
            "success_rate": 0.0,
            "boosted_calls": 0,
            "by_phase": {},
            "by_model": {},
            "by_provider": {},
            "by_source": {},
            "by_boost_mode": {},
        }

    successful_calls = sum(1 for log in logs if log.get("success", True))
    boosted_calls = sum(1 for log in logs if log.get("boosted"))
    by_phase: Dict[str, int] = {}
    by_model: Dict[str, int] = {}
    by_provider: Dict[str, int] = {}
    by_source: Dict[str, int] = {}
    by_boost_mode: Dict[str, int] = {}

    for log in logs:
        phase = log.get("phase") or "unknown"
        model = log.get("model") or "unknown"
        provider = log.get("provider") or "unknown"
        source = log.get("source") or "unknown"

        by_phase[phase] = by_phase.get(phase, 0) + 1
        by_model[model] = by_model.get(model, 0) + 1
        by_provider[provider] = by_provider.get(provider, 0) + 1
        by_source[source] = by_source.get(source, 0) + 1

        if log.get("boosted"):
            boost_mode = log.get("boost_mode") or "unknown"
            by_boost_mode[boost_mode] = by_boost_mode.get(boost_mode, 0) + 1

    total_calls = len(logs)

    return {
        "total_calls": total_calls,
        "successful_calls": successful_calls,
        "failed_calls": total_calls - successful_calls,
        "success_rate": successful_calls / total_calls if total_calls else 0.0,
        "boosted_calls": boosted_calls,
        "by_phase": by_phase,
        "by_model": by_model,
        "by_provider": by_provider,
        "by_source": by_source,
        "by_boost_mode": by_boost_mode,
    }


def _normalize_api_log_workflow_filter(workflow: Optional[str]) -> Optional[str]:
    if workflow is None:
        return None

    normalized = workflow.strip().lower()
    if not normalized:
        return None
    if normalized not in {"autonomous", "leanoj"}:
        raise HTTPException(status_code=400, detail="Invalid workflow filter")
    return normalized


def _get_api_log_key(entry: Dict[str, Any]) -> str:
    """Build a stable opaque key for a combined API log entry."""
    parts = [
        str(entry.get("timestamp") or ""),
        str(entry.get("task_id") or ""),
        str(entry.get("role_id") or ""),
        str(entry.get("model") or ""),
        str(entry.get("source") or ""),
        str(entry.get("boost_mode") or ""),
    ]
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:24]


def _summarize_api_log_entry(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Return a UI-safe log-list entry without large prompt/response bodies."""
    prompt_full = str(entry.get("prompt_full") or "")
    response_full = str(entry.get("response_full") or "")
    prompt_size = int(entry.get("prompt_size") or len(prompt_full))
    response_size = int(entry.get("response_size") or len(response_full))
    summary = {
        **entry,
        "log_key": _get_api_log_key(entry),
        "prompt_full": "",
        "response_full": "",
        "prompt_size": prompt_size,
        "response_size": response_size,
        "has_full_prompt": bool(entry.get("has_full_prompt", bool(prompt_full))),
        "has_full_response": bool(entry.get("has_full_response", bool(response_full))),
    }
    return summary


async def _get_combined_api_logs(
    limit: int = 100,
    workflow: Optional[str] = None,
    include_full: bool = True,
) -> Dict[str, Any]:
    """Fetch, deduplicate, and summarize the combined autonomous + boost API logs."""
    fetch_limit = max(limit * 3, 300)
    autonomous_logs = await autonomous_api_logger.get_logs(limit=fetch_limit, include_full=include_full)
    boost_logs = await boost_logger.get_logs(limit=fetch_limit, include_full=include_full)
    all_combined_logs = _merge_combined_api_logs(
        autonomous_logs,
        boost_logs,
        limit=max(fetch_limit, len(autonomous_logs) + len(boost_logs)),
    )
    if workflow:
        all_combined_logs = [
            log for log in all_combined_logs
            if log.get("workflow") == workflow
        ]
    return {
        "logs": all_combined_logs[:limit],
        "stats": _build_combined_api_stats(all_combined_logs),
    }


def _get_start_conflict() -> Optional[str]:
    """Return a user-facing conflict message if another workflow is active."""
    if workflow_start_guard.start_block_reason:
        return workflow_start_guard.start_block_reason
    if workflow_start_guard.active_owner:
        if workflow_start_guard.active_owner == AUTONOMOUS_WORKFLOW_OWNER:
            return "Autonomous research is already running"
        return "Cannot start Autonomous Research while another workflow is running. Stop it first."
    autonomous_state = autonomous_coordinator.get_state()
    if autonomous_state.is_running or autonomous_coordinator.is_active:
        return "Autonomous research is already running"

    if coordinator.is_running:
        return "Cannot start Autonomous Research while Aggregator is running. Stop Aggregator first."

    if compiler_coordinator.is_running:
        return "Cannot start Autonomous Research while Compiler is running. Stop Compiler first."

    if leanoj_coordinator.is_active:
        return "Cannot start Autonomous Research while Proof Solver is running. Stop Proof Solver first."

    return None


def _legacy_history_paths() -> Dict[str, Path]:
    """Paths of the legacy (pre-session) Autonomous storage."""
    from backend.shared.config import system_config

    return {
        "papers_dir": Path(system_config.auto_papers_dir),
        "brainstorms_dir": Path(system_config.auto_brainstorms_dir),
        "metadata_path": Path(system_config.auto_research_metadata_file),
        "stats_path": Path(system_config.auto_research_stats_file),
        "workflow_state_path": Path(system_config.auto_workflow_state_file),
    }


def _session_history_paths(session_root: Path) -> Dict[str, Path]:
    """Paths of one Autonomous session folder's storage."""
    return {
        "papers_dir": session_root / "papers",
        "brainstorms_dir": session_root / "brainstorms",
        "metadata_path": session_root / "session_metadata.json",
        "stats_path": session_root / "session_stats.json",
        "workflow_state_path": session_root / "workflow_state.json",
    }


def _resolve_history_session_paths(session_id: str) -> Dict[str, Path]:
    """Resolve all session-specific paths needed for Stage 2 paper history operations."""
    from backend.shared.config import system_config

    _validate_history_session_id(session_id)

    if session_id == "legacy":
        paths = _legacy_history_paths()
    else:
        try:
            session_root = resolve_path_within_root(
                Path(system_config.auto_sessions_base_dir),
                validate_single_path_component(session_id, "session ID"),
            )
        except ValueError:
            raise HTTPException(status_code=400, detail=f"Invalid session ID: {session_id}")

        if not session_root.exists():
            raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")

        paths = _session_history_paths(session_root)

    if not paths["papers_dir"].exists():
        raise HTTPException(
            status_code=404,
            detail=f"No Stage 2 papers directory found for session: {session_id}"
        )

    return paths


def _resolve_final_answer_dir(answer_id: str) -> Path:
    """Resolve a legacy or session-based final answer directory safely."""
    from backend.shared.config import system_config

    if answer_id == "legacy":
        base_dir = Path(system_config.data_dir) / "auto_final_answer"
    else:
        try:
            session_dir = resolve_path_within_root(
                Path(system_config.auto_sessions_base_dir),
                validate_single_path_component(answer_id, "final answer ID"),
            )
        except ValueError:
            raise HTTPException(status_code=400, detail=f"Invalid final answer ID: {answer_id}")

        base_dir = session_dir / "final_answer"

    if not base_dir.exists():
        raise HTTPException(status_code=404, detail=f"Final answer not found: {answer_id}")

    return base_dir


def _build_scoped_final_answer_memory(answer_id: str) -> FinalAnswerMemory:
    """Create a temporary FinalAnswerMemory rooted at one validated answer directory."""
    return FinalAnswerMemory.build_scoped_memory(_resolve_final_answer_dir(answer_id))


def _build_scoped_paper_library(paths: Dict[str, Path]) -> PaperLibrary:
    """Create a temporary PaperLibrary rooted at one legacy/session papers directory."""
    scoped_library = PaperLibrary()
    scoped_library._base_dir = paths["papers_dir"]
    scoped_library._archive_dir = paths["papers_dir"] / "archive"
    scoped_library._pruned_dir = paths["papers_dir"] / "pruned"
    return scoped_library


def _build_scoped_brainstorm_memory(paths: Dict[str, Path]) -> BrainstormMemory:
    """Create a temporary BrainstormMemory rooted at one legacy/session brainstorms directory."""
    scoped_memory = BrainstormMemory()
    scoped_memory._base_dir = paths["brainstorms_dir"]
    return scoped_memory


async def _ensure_history_paper_is_visible(
    scoped_paper_library: PaperLibrary,
    *,
    session_id: str,
    paper_id: str,
) -> Any:
    """Ensure a history paper matches the completed/non-archived contract of the history UI."""
    metadata = await scoped_paper_library.get_metadata(paper_id)
    if not metadata or metadata.status != "complete":
        raise HTTPException(
            status_code=404,
            detail=f"Paper not found in history: session={session_id}, paper={paper_id}"
        )

    if not await scoped_paper_library.is_paper_complete(paper_id):
        raise HTTPException(
            status_code=404,
            detail=f"Paper is not available in history: session={session_id}, paper={paper_id}"
        )

    return metadata


async def _build_scoped_research_metadata(paths: Dict[str, Path]) -> ResearchMetadata:
    """Create a temporary ResearchMetadata instance rooted at one legacy/session metadata set."""
    scoped_metadata = ResearchMetadata()
    scoped_metadata._metadata_path = paths["metadata_path"]
    scoped_metadata._stats_path = paths["stats_path"]
    scoped_metadata._workflow_state_path = paths["workflow_state_path"]
    await scoped_metadata.initialize()
    return scoped_metadata


async def _history_scope_stores(
    session_id: str,
    paths: Dict[str, Path],
) -> tuple[PaperLibrary, BrainstormMemory, ResearchMetadata, bool]:
    """Return the paper, brainstorm, and metadata stores for one history scope.

    The active session is served by the live stores. A separate metadata instance
    would be overwritten by the live store's cached copy on its next save, and only
    the active session's papers are in the process-current RAG index.
    """
    if (
        session_id == _get_active_autonomous_session_id()
        and Path(paper_library._base_dir).resolve() == Path(paths["papers_dir"]).resolve()
    ):
        return paper_library, brainstorm_memory, research_metadata, True
    return (
        _build_scoped_paper_library(paths),
        _build_scoped_brainstorm_memory(paths),
        await _build_scoped_research_metadata(paths),
        False,
    )


def _resolve_validator_config(request: Optional[CritiqueRequest]) -> Dict[str, Any]:
    """Resolve critique validator settings from the request or the active coordinator."""
    validator_model = None
    validator_context_window = None
    validator_max_tokens = None
    validator_provider = None
    validator_openrouter_provider = None
    validator_openrouter_reasoning_effort = "auto"
    validator_supercharge_enabled = False
    validator_supercharge_acceptance_depth = DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH
    validator_temperature = None
    validator_max_call_seconds = None
    custom_prompt = None

    if request:
        custom_prompt = request.custom_prompt
        validator_supercharge_enabled = bool(request.validator_supercharge_enabled)
        validator_supercharge_acceptance_depth = request.validator_supercharge_acceptance_depth
        if request.validator_model:
            validator_model = request.validator_model
            validator_context_window = request.validator_context_window
            validator_max_tokens = request.validator_max_tokens
            validator_provider = request.validator_provider or "lm_studio"
            validator_openrouter_provider = request.validator_openrouter_provider
            validator_openrouter_reasoning_effort = request.validator_openrouter_reasoning_effort
            validator_temperature = request.validator_temperature
            validator_max_call_seconds = request.validator_max_call_seconds

    if not validator_model:
        coordinator_config = autonomous_coordinator.get_validator_config()
        if coordinator_config:
            validator_model = coordinator_config["validator_model"]
            validator_context_window = coordinator_config["validator_context_window"]
            validator_max_tokens = coordinator_config["validator_max_tokens"]
            validator_provider = coordinator_config["validator_provider"]
            validator_openrouter_provider = coordinator_config.get("validator_openrouter_provider")
            validator_openrouter_reasoning_effort = coordinator_config.get("validator_openrouter_reasoning_effort", "auto")
            validator_supercharge_enabled = bool(coordinator_config.get("validator_supercharge_enabled", False))
            validator_supercharge_acceptance_depth = (
                coordinator_config.get("validator_supercharge_acceptance_depth") or DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH
            )
            validator_temperature = coordinator_config.get("validator_temperature")
            validator_max_call_seconds = coordinator_config.get("validator_max_call_seconds")

    if not validator_model:
        raise HTTPException(
            status_code=400,
            detail="No validator model configured. Please configure a validator model in Autonomous Research Settings."
        )
    if int(validator_context_window or 0) <= 0 or int(validator_max_tokens or 0) <= 0:
        raise HTTPException(
            status_code=400,
            detail="Validator context window and max output tokens must be configured in Autonomous Research Settings."
        )

    return {
        "custom_prompt": custom_prompt,
        "validator_model": validator_model,
        "validator_context_window": validator_context_window,
        "validator_max_tokens": validator_max_tokens,
        "validator_provider": validator_provider,
        "validator_openrouter_provider": validator_openrouter_provider,
        "validator_openrouter_reasoning_effort": validator_openrouter_reasoning_effort,
        "validator_supercharge_enabled": validator_supercharge_enabled,
        "validator_supercharge_acceptance_depth": validator_supercharge_acceptance_depth,
        "validator_temperature": validator_temperature,
        "validator_max_call_seconds": validator_max_call_seconds,
    }


async def _generate_autonomous_paper_critique(
    *,
    paper_id: str,
    paper_title: str,
    content: str,
    base_dir: Path,
    request: Optional[CritiqueRequest] = None,
) -> Dict[str, Any]:
    """Generate and persist a critique for an autonomous Stage 2 paper."""
    from backend.shared.critique_memory import save_critique
    from backend.shared.critique_prompts import (
        DEFAULT_CRITIQUE_PROMPT,
        build_critique_prompt,
        critique_contract_failure_detail,
        generate_validated_paper_critique,
    )
    from backend.shared.model_output_contract import ModelOutputContractError
    from backend.shared.api_client_manager import api_client_manager
    from backend.shared.models import ModelConfig, PaperCritique
    from backend.shared.utils import count_tokens
    from datetime import datetime
    import uuid

    config = _resolve_validator_config(request)
    prompt_to_use = config["custom_prompt"] or DEFAULT_CRITIQUE_PROMPT
    full_prompt = build_critique_prompt(content, paper_title, prompt_to_use)
    prompt_tokens = count_tokens(full_prompt)

    output_reserve = config["validator_max_tokens"]
    safety_margin = int(config["validator_context_window"] * 0.1)
    from backend.shared.token_calibration import token_calibration

    available_input = (
        token_calibration.adjusted_context_window(config["validator_context_window"])
        - output_reserve
        - safety_margin
    )

    if prompt_tokens > available_input:
        excess_tokens = prompt_tokens - available_input
        raise HTTPException(
            status_code=400,
            detail=(
                f"Paper is too long for the validator's context window. "
                f"The paper requires {prompt_tokens:,} tokens, but the validator can only accept {available_input:,} tokens "
                f"(context window: {config['validator_context_window']:,}, output reserve: {output_reserve:,}, safety margin: {safety_margin:,}). "
                f"The paper exceeds the limit by {excess_tokens:,} tokens. "
                f"A complete and honest review requires direct context injection - please select a validator with a larger context window."
            )
        )

    api_client_manager.configure_role(
        "paper_critic",
        ModelConfig(
            provider=config["validator_provider"],
            model_id=config["validator_model"],
            openrouter_model_id=config["validator_model"] if config["validator_provider"] == "openrouter" else None,
            openrouter_provider=config["validator_openrouter_provider"],
            openrouter_reasoning_effort=config["validator_openrouter_reasoning_effort"],
            lm_studio_fallback_id=None,
            context_window=config["validator_context_window"],
            max_output_tokens=config["validator_max_tokens"],
            supercharge_enabled=bool(config.get("validator_supercharge_enabled", False)),
            supercharge_acceptance_depth=config.get("validator_supercharge_acceptance_depth") or DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH,
            temperature=config.get("validator_temperature"),
            max_call_seconds=config.get("validator_max_call_seconds"),
        )
    )

    logger.info(
        "Requesting critique for paper %s from validator model %s",
        redact_log_text(paper_id, 120),
        redact_log_text(config["validator_model"], 160),
    )

    try:
        critique_data = await generate_validated_paper_critique(
            prompt=full_prompt,
            task_id=f"paper_critique_{paper_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            model=config["validator_model"],
            context_window=config["validator_context_window"],
            max_output_tokens=config["validator_max_tokens"],
        )
    except ModelOutputContractError as exc:
        raise HTTPException(status_code=502, detail=critique_contract_failure_detail(exc)) from exc
    critique = PaperCritique(
        critique_id=str(uuid.uuid4()),
        model_id=config["validator_model"],
        provider=config["validator_provider"],
        host_provider=config["validator_openrouter_provider"],
        date=datetime.now(),
        prompt_used=prompt_to_use,
        critique_source="user_request",
        novelty_rating=critique_data.get("novelty_rating", 0),
        novelty_feedback=critique_data.get("novelty_feedback", ""),
        correctness_rating=critique_data.get("correctness_rating", 0),
        correctness_feedback=critique_data.get("correctness_feedback", ""),
        impact_rating=critique_data.get("impact_rating", 0),
        impact_feedback=critique_data.get("impact_feedback", ""),
        full_critique=critique_data.get("full_critique", ""),
    )

    saved_critique = await save_critique("autonomous_paper", critique, paper_id, base_dir)
    return {
        "success": True,
        "critique": saved_critique.model_dump(),
        "paper_id": paper_id,
        "paper_title": paper_title,
    }


async def _get_autonomous_paper_critiques_response(
    *,
    paper_id: str,
    paper_title: str,
    base_dir: Path,
) -> Dict[str, Any]:
    """Load critique history for an autonomous Stage 2 paper."""
    from backend.shared.critique_memory import get_critiques

    critiques = await get_critiques("autonomous_paper", paper_id, base_dir)
    return {
        "success": True,
        "paper_id": paper_id,
        "paper_title": paper_title,
        "critiques": [critique.model_dump() for critique in critiques],
        "count": len(critiques),
    }


async def _delete_autonomous_paper_from_scope(
    *,
    session_id: str,
    scoped_paper_library: PaperLibrary,
    scoped_brainstorm_memory: BrainstormMemory,
    scoped_research_metadata: ResearchMetadata,
    paper_id: str,
    remove_from_rag: bool = True,
) -> Dict[str, Any]:
    """Soft-prune a Stage 2 paper and remove it from future model context."""
    state = autonomous_coordinator.get_state()
    active_session_id = _get_active_autonomous_session_id()
    if (
        state.is_running
        and state.current_tier == "tier2_paper_writing"
        and autonomous_coordinator._current_paper_id == paper_id
        and active_session_id == session_id
    ):
        raise HTTPException(
            status_code=400,
            detail="Cannot delete active paper while it's being compiled. Stop autonomous research first."
        )

    metadata = await scoped_paper_library.get_metadata(paper_id)
    if not metadata:
        raise HTTPException(status_code=404, detail=f"Paper not found: {paper_id}")

    source_brainstorms = metadata.source_brainstorm_ids or []

    prune_reason = "The user removed this paper from model context accumulation."
    success = await scoped_paper_library.prune_paper(
        paper_id,
        reason=prune_reason,
        pruned_by="user",
    )
    if not success:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to prune paper files for {paper_id}"
        )

    await scoped_research_metadata.prune_paper(
        paper_id,
        reason=prune_reason,
        pruned_by="user",
    )

    for topic_id in source_brainstorms:
        try:
            await scoped_brainstorm_memory.remove_paper_reference(topic_id, paper_id)
        except Exception as e:
            logger.warning(
                "Failed to remove paper %s from brainstorm metadata %s: %s",
                redact_log_text(paper_id, 120),
                redact_log_text(topic_id, 120),
                redact_log_text(e, 240),
            )

    if remove_from_rag:
        try:
            from backend.autonomous.core.autonomous_rag_manager import autonomous_rag_manager
            await autonomous_rag_manager.remove_paper_from_rag(paper_id)
        except Exception as e:
            logger.warning(
                "Failed to remove pruned paper %s from RAG: %s",
                redact_log_text(paper_id, 120),
                redact_log_text(e, 240),
            )

    logger.info(
        "Pruned paper %s from session %s (from brainstorms: %s)",
        redact_log_text(paper_id, 120),
        redact_log_text(session_id, 160),
        redact_log_text(", ".join(source_brainstorms), 240),
    )

    return {
        "success": True,
        "message": f"Paper {paper_id} was pruned from model context and preserved for download",
        "paper_id": paper_id,
        "session_id": session_id,
        "source_brainstorms": source_brainstorms,
        "pruned": True,
    }


def _copy_path_for_paper_batch(source: Path, destination: Path) -> None:
    """Copy one mutable paper-batch path into or out of a rollback snapshot."""
    if source.is_dir():
        shutil.copytree(source, destination)
    elif source.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def _restore_path_for_paper_batch(snapshot: Path, destination: Path) -> None:
    """Restore one path exactly, including its prior absence."""
    if destination.is_dir():
        shutil.rmtree(destination)
    elif destination.exists():
        destination.unlink()
    if snapshot.is_dir():
        shutil.copytree(snapshot, destination)
    elif snapshot.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(snapshot, destination)


def _paper_batch_mutation_paths(
    paths: Dict[str, Path],
    library: PaperLibrary,
    brainstorms: BrainstormMemory,
    targets: List[tuple[str, List[str]]],
) -> List[Path]:
    """Return only paths the selected paper transaction can mutate."""
    selected: set[Path] = {paths["metadata_path"], paths["stats_path"]}
    for paper_id, topic_ids in targets:
        selected.update(
            {
                library._get_paper_path(paper_id),
                library._get_abstract_path(paper_id),
                library._get_outline_path(paper_id),
                library._get_source_brainstorm_path(paper_id),
                library._get_rejections_path(paper_id),
                library._get_metadata_path(paper_id),
                library._get_pruned_paper_path(paper_id),
                library._get_pruned_abstract_path(paper_id),
                library._get_pruned_outline_path(paper_id),
                library._get_pruned_source_brainstorm_path(paper_id),
                library._get_pruned_rejections_path(paper_id),
                library._get_pruned_metadata_path(paper_id),
            }
        )
        selected.update(brainstorms._get_metadata_path(topic_id) for topic_id in topic_ids)
    return sorted(selected, key=lambda item: str(item).casefold())


async def _finish_transaction_task(
    task: asyncio.Task,
    *,
    propagate_cancellation: bool = True,
) -> Any:
    """Finish rollback/cleanup even if the request receives repeated cancellation."""
    cancelled = False
    while True:
        try:
            result = await asyncio.shield(task)
            if cancelled and propagate_cancellation:
                raise asyncio.CancelledError
            return result
        except asyncio.CancelledError:
            cancelled = True
            if task.done():
                result = task.result()
                if propagate_cancellation:
                    raise
                return result
            current = asyncio.current_task()
            if current is not None:
                current.uncancel()


async def _restore_paper_batch(
    entries: List[tuple[Path, Path, bool]],
) -> None:
    for snapshot, destination, existed in reversed(entries):
        if existed:
            await asyncio.to_thread(
                _restore_path_for_paper_batch,
                snapshot,
                destination,
            )
        elif destination.is_dir():
            await asyncio.to_thread(shutil.rmtree, destination)
        elif destination.exists():
            await asyncio.to_thread(destination.unlink)


async def _publish_paper_batch_commit(
    *,
    committed: List[tuple[str, str]],
    active_session_id: str,
    rag_generation: int,
    scoped: Dict[str, tuple[Any, ...]],
) -> None:
    """Finish cache and RAG publication after the durable paper commit."""
    from backend.autonomous.core.autonomous_rag_manager import autonomous_rag_manager

    for session_id, paper_id in committed:
        if (
            session_id == active_session_id
            and _get_active_autonomous_session_id() == active_session_id
        ):
            await autonomous_rag_manager.remove_paper_from_rag(
                paper_id,
                expected_generation=rag_generation,
            )
    if (
        active_session_id in scoped
        and _get_active_autonomous_session_id() == active_session_id
    ):
        research_metadata._data = None
        research_metadata._stats = None
        await research_metadata.initialize()


@router.post(
    "/papers/prune-batch",
    response_model=PaperPruneBatchResponse,
)
async def prune_papers_batch(request: PaperPruneBatchRequest):
    """Atomically prune selected session-qualified Stage 2 papers."""
    normalized_targets = []
    seen = set()
    for target in request.targets:
        try:
            session_id = (
                "legacy"
                if target.session_id == "legacy"
                else validate_single_path_component(target.session_id, "session ID")
            )
            paper_id = validate_single_path_component(target.paper_id, "paper ID")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        identity = (session_id, paper_id)
        if identity in seen:
            raise HTTPException(status_code=409, detail="Duplicate paper target in batch.")
        seen.add(identity)
        normalized_targets.append(identity)

    session_paths = {
        session_id: _resolve_history_session_paths(session_id)
        for session_id, _ in normalized_targets
    }
    async with AsyncExitStack() as stack:
        for session_id in sorted(session_paths):
            await stack.enter_async_context(
                autonomous_session_write(session_paths[session_id]["papers_dir"])
            )
        scoped = {}
        state = autonomous_coordinator.get_state()
        active_session_id = _get_active_autonomous_session_id()
        from backend.autonomous.core.autonomous_rag_manager import autonomous_rag_manager
        rag_generation = autonomous_rag_manager.lifecycle_snapshot()
        session_targets: Dict[str, List[tuple[str, List[str]]]] = {}
        for session_id, paper_id in normalized_targets:
            if session_id not in scoped:
                paths = session_paths[session_id]
                scoped[session_id] = (
                    paths,
                    _build_scoped_paper_library(paths),
                    _build_scoped_brainstorm_memory(paths),
                    await _build_scoped_research_metadata(paths),
                )
            _, library, _, _ = scoped[session_id]
            metadata = await library.get_metadata(paper_id)
            if metadata is None or metadata.status != "complete":
                raise HTTPException(
                    status_code=409,
                    detail=f"Paper is no longer eligible for pruning: {session_id}/{paper_id}",
                )
            if (
                state.is_running
                and state.current_tier == "tier2_paper_writing"
                and autonomous_coordinator._current_paper_id == paper_id
                and active_session_id == session_id
            ):
                raise HTTPException(
                    status_code=409,
                    detail="The active paper cannot be pruned while it is being compiled.",
                )
            session_targets.setdefault(session_id, []).append(
                (paper_id, list(metadata.source_brainstorm_ids or []))
            )

        rollback_root = Path(await asyncio.to_thread(tempfile.mkdtemp, prefix="moto-paper-prune-"))
        committed = []
        try:
            snapshot_entries = []
            for index, session_id in enumerate(sorted(scoped)):
                paths, library, brainstorms, _ = scoped[session_id]
                mutation_paths = _paper_batch_mutation_paths(
                    paths,
                    library,
                    brainstorms,
                    session_targets[session_id],
                )
                for path_index, source in enumerate(mutation_paths):
                    snapshot = rollback_root / str(index) / str(path_index)
                    existed = source.exists()
                    if existed:
                        await asyncio.to_thread(_copy_path_for_paper_batch, source, snapshot)
                    snapshot_entries.append((snapshot, source, existed))

            try:
                for session_id, paper_id in normalized_targets:
                    _, library, brainstorms, metadata = scoped[session_id]
                    await _delete_autonomous_paper_from_scope(
                        session_id=session_id,
                        scoped_paper_library=library,
                        scoped_brainstorm_memory=brainstorms,
                        scoped_research_metadata=metadata,
                        paper_id=paper_id,
                        remove_from_rag=False,
                    )
                    committed.append((session_id, paper_id))
            except BaseException as exc:
                rollback_task = asyncio.create_task(
                    _restore_paper_batch(snapshot_entries),
                    name="paper-prune-batch-rollback",
                )
                await _finish_transaction_task(rollback_task)
                for _, _, _, metadata in scoped.values():
                    metadata._data = None
                    metadata._stats = None
                if isinstance(exc, HTTPException):
                    raise
                if isinstance(exc, asyncio.CancelledError):
                    raise
                raise HTTPException(
                    status_code=500,
                    detail="Paper batch pruning failed; no selected papers were changed.",
                ) from exc
        finally:
            cleanup_task = asyncio.create_task(
                asyncio.to_thread(shutil.rmtree, rollback_root, True),
                name="paper-prune-batch-snapshot-cleanup",
            )
            await _finish_transaction_task(
                cleanup_task,
                propagate_cancellation=not bool(committed),
            )

        # Complete process-current publication before cancellation may escape.
        try:
            publication_task = asyncio.create_task(
                _publish_paper_batch_commit(
                    committed=committed,
                    active_session_id=active_session_id,
                    rag_generation=rag_generation,
                    scoped=scoped,
                ),
                name="paper-prune-batch-publication",
            )
            await _finish_transaction_task(
                publication_task,
                propagate_cancellation=False,
            )
        except Exception as exc:
            logger.warning(
                "Post-commit paper batch RAG cleanup failed: %s",
                redact_log_text(exc, 240),
            )

        translation_service.note_outputs_changed("autonomous_papers_pruned")
        return PaperPruneBatchResponse(
            pruned_count=len(committed),
            results=[
                PaperPruneBatchResult(session_id=session_id, paper_id=paper_id)
                for session_id, paper_id in committed
            ],
        )


@router.post("/start")
async def start_autonomous_research(request: AutonomousResearchStartRequest):
    """Start autonomous research mode."""
    global _autonomous_workflow_lease
    try:
        from backend.shared.config import system_config

        async with workflow_start_guard.reserve():
            if autonomous_auto_resume.auto_start_cancelled():
                raise HTTPException(
                    status_code=AUTO_START_CANCELLED_STATUS,
                    detail="The automatic resume was cancelled.",
                )
            conflict = _get_start_conflict()
            if conflict:
                raise HTTPException(status_code=400, detail=conflict)

            if request.autonomous_director_enabled:
                if system_config.generic_mode:
                    raise HTTPException(
                        status_code=501,
                        detail="The 24/7 Director is available in the desktop app only.",
                    )
                if request.direct_answer_enabled:
                    raise HTTPException(
                        status_code=400,
                        detail="The 24/7 Director cannot be combined with a direct answer.",
                    )
            if (
                not request.allow_mathematical_proofs
                and not request.allow_research_papers
                and not request.direct_answer_enabled
            ):
                raise HTTPException(
                    status_code=400,
                    detail="At least one allowed output must be enabled.",
                )
            if system_config.generic_mode and request.proof_competition.enabled:
                if any(route.provider != "openrouter" or route.lm_studio_fallback_id
                       for route in request.proof_competition.secondaries):
                    raise HTTPException(status_code=400, detail="Hosted proof competitors must use OpenRouter without a local fallback.")
            if system_config.generic_mode and request.proof_selection is not None and (
                request.proof_selection.provider != "openrouter"
                or request.proof_selection.lm_studio_fallback_id
            ):
                raise HTTPException(status_code=400, detail="The hosted proof selection model must use OpenRouter without a local fallback.")
            effective_allow_mathematical_proofs = bool(
                request.allow_mathematical_proofs and not system_config.generic_mode
            )
            if request.allow_mathematical_proofs and not system_config.lean4_enabled:
                if not (system_config.generic_mode and request.allow_research_papers):
                    raise HTTPException(
                        status_code=501,
                        detail={
                            "lean4_enabled": False,
                            "message": "Mathematical proof output requires Lean 4 proof verification to be enabled.",
                        },
                    )

            # Validate submitter configs
            num_submitters = len(request.submitter_configs)
            if not (system_config.min_submitters <= num_submitters <= system_config.max_submitters):
                raise HTTPException(
                    status_code=400,
                    detail=f"Number of submitters must be {system_config.min_submitters}-{system_config.max_submitters}, got {num_submitters}"
                )
            for index, config in enumerate(request.submitter_configs, start=1):
                config.submitter_id = index
            await require_embedding_provider_ready()

            # Log submitter configurations
            for config in request.submitter_configs:
                label = "(Main Submitter)" if config.submitter_id == 1 else ""
                logger.info(
                    "Brainstorm Submitter %s %s: model=%s, context=%s, max_tokens=%s",
                    config.submitter_id,
                    label,
                    redact_log_text(config.model_id, 160),
                    redact_log_text(config.context_window, 40),
                    redact_log_text(config.max_output_tokens, 40),
                )
            logger.info(
                "Validator: model=%s, context=%s, max_tokens=%s",
                redact_log_text(request.validator_model, 160),
                redact_log_text(request.validator_context_window, 40),
                redact_log_text(request.validator_max_tokens, 40),
            )

            # Initialize coordinator
            await autonomous_coordinator.initialize(
                user_research_prompt=request.user_research_prompt,
                submitter_configs=request.submitter_configs,
                validator_model=request.validator_model,
                validator_context_window=request.validator_context_window,
                validator_max_tokens=request.validator_max_tokens,
                writer_model=request.writer_model,
                writer_context_window=request.writer_context_window,
                writer_max_tokens=request.writer_max_tokens,
                high_param_model=request.high_param_model,
                high_param_context_window=request.high_param_context_window,
                high_param_max_tokens=request.high_param_max_tokens,
                critique_submitter_model=request.high_param_model,
                critique_submitter_context_window=request.high_param_context_window,
                critique_submitter_max_tokens=request.high_param_max_tokens,
                # OpenRouter provider configs for each role
                validator_provider=request.validator_provider,
                validator_openrouter_provider=request.validator_openrouter_provider,
                validator_openrouter_reasoning_effort=request.validator_openrouter_reasoning_effort,
                validator_lm_studio_fallback=request.validator_lm_studio_fallback,
                writer_provider=request.writer_provider,
                writer_openrouter_provider=request.writer_openrouter_provider,
                writer_openrouter_reasoning_effort=request.writer_openrouter_reasoning_effort,
                writer_lm_studio_fallback=request.writer_lm_studio_fallback,
                high_param_provider=request.high_param_provider,
                high_param_openrouter_provider=request.high_param_openrouter_provider,
                high_param_openrouter_reasoning_effort=request.high_param_openrouter_reasoning_effort,
                high_param_lm_studio_fallback=request.high_param_lm_studio_fallback,
                critique_submitter_provider=request.high_param_provider,
                critique_submitter_openrouter_provider=request.high_param_openrouter_provider,
                critique_submitter_openrouter_reasoning_effort=request.high_param_openrouter_reasoning_effort,
                critique_submitter_lm_studio_fallback=request.high_param_lm_studio_fallback,
                assistant_provider=(
                    request.assistant_provider
                    if request.assistant_model
                    else request.validator_provider
                ),
                assistant_model=request.assistant_model or request.validator_model,
                assistant_openrouter_provider=(
                    request.assistant_openrouter_provider
                    if request.assistant_model
                    else request.validator_openrouter_provider
                ),
                assistant_openrouter_reasoning_effort=(
                    request.assistant_openrouter_reasoning_effort
                    if request.assistant_model
                    else request.validator_openrouter_reasoning_effort
                ),
                assistant_lm_studio_fallback=(
                    request.assistant_lm_studio_fallback
                    if request.assistant_model
                    else request.validator_lm_studio_fallback
                ),
                assistant_context_window=(
                    request.assistant_context_window
                    if request.assistant_model
                    else request.validator_context_window
                ),
                assistant_max_tokens=(
                    request.assistant_max_tokens
                    if request.assistant_model
                    else request.validator_max_tokens
                ),
                tier3_enabled=request.tier3_enabled,
                creativity_emphasis_boost_enabled=request.creativity_emphasis_boost_enabled,
                allow_mathematical_proofs=effective_allow_mathematical_proofs,
                proof_competition=request.proof_competition,
                proof_selection=request.proof_selection,
                allow_research_papers=request.allow_research_papers,
                validator_supercharge_enabled=request.validator_supercharge_enabled,
                validator_supercharge_acceptance_depth=request.validator_supercharge_acceptance_depth,
                validator_temperature=request.validator_temperature,
                validator_max_call_seconds=request.validator_max_call_seconds,
                writer_supercharge_enabled=request.writer_supercharge_enabled,
                writer_supercharge_acceptance_depth=request.writer_supercharge_acceptance_depth,
                writer_temperature=request.writer_temperature,
                writer_max_call_seconds=request.writer_max_call_seconds,
                high_param_supercharge_enabled=request.high_param_supercharge_enabled,
                high_param_supercharge_acceptance_depth=request.high_param_supercharge_acceptance_depth,
                high_param_temperature=request.high_param_temperature,
                high_param_max_call_seconds=request.high_param_max_call_seconds,
                critique_submitter_supercharge_enabled=request.high_param_supercharge_enabled,
                critique_submitter_supercharge_acceptance_depth=request.high_param_supercharge_acceptance_depth,
                critique_submitter_temperature=request.high_param_temperature,
                critique_submitter_max_call_seconds=request.high_param_max_call_seconds,
                assistant_supercharge_enabled=(
                    request.assistant_supercharge_enabled
                    if request.assistant_model
                    else request.validator_supercharge_enabled
                ),
                assistant_supercharge_acceptance_depth=(
                    request.assistant_supercharge_acceptance_depth
                    if request.assistant_model
                    else request.validator_supercharge_acceptance_depth
                ),
                assistant_temperature=(
                    request.assistant_temperature
                    if request.assistant_model
                    else request.validator_temperature
                ),
                assistant_max_call_seconds=(
                    request.assistant_max_call_seconds
                    if request.assistant_model
                    else request.validator_max_call_seconds
                ),
            )

            autonomous_coordinator.set_direct_answer_enabled(request.direct_answer_enabled)

            await reset_provider_failures_for_user_action("autonomous_start")
            # Start in background with a retained task handle so Stop can cancel it.
            try:
                _autonomous_workflow_lease = workflow_start_guard.commit(
                    AUTONOMOUS_WORKFLOW_OWNER
                )
                if not autonomous_coordinator.start_in_background():
                    raise HTTPException(status_code=400, detail="Autonomous research is already running")
            except BaseException:
                if autonomous_coordinator.is_active:
                    await autonomous_coordinator.stop()
                _release_autonomous_workflow_lease()
                raise
            if not autonomous_coordinator.is_active:
                _release_autonomous_workflow_lease()
            elif effective_allow_mathematical_proofs:
                from backend.shared.lean4_client import start_lean4_workspace_bootstrap
                start_lean4_workspace_bootstrap()

            # A runtime limit belongs to this Start only: a Start without one
            # clears any earlier limit, and the limit is never saved for reuse.
            autonomous_coordinator.arm_runtime_limit(
                request.max_runtime_seconds if autonomous_coordinator.is_active else None
            )
            # Direct-answer starts (`moto think`) and Director starts keep their own
            # saved settings so they never change what a plain start reuses.
            if not autonomous_director.is_director_start():
                remember_start_request(
                    "director" if request.autonomous_director_enabled
                    else "think" if request.direct_answer_enabled
                    else "autonomous",
                    request.model_copy(update={"max_runtime_seconds": None}),
                )
            if autonomous_coordinator.is_active:
                if request.autonomous_director_enabled:
                    # The Director continues its own runs; auto-resume stands aside.
                    autonomous_auto_resume.note_cleared()
                    autonomous_director.note_episode_started(request)
                else:
                    autonomous_director.note_plain_start()
                    autonomous_auto_resume.note_started(
                        "think" if request.direct_answer_enabled else "autonomous"
                    )
            return {
                "success": True,
                "message": f"Autonomous research started with {num_submitters} brainstorm submitters",
                "num_submitters": num_submitters,
                "max_runtime_seconds": request.max_runtime_seconds,
                "direct_answer_enabled": request.direct_answer_enabled,
            }
        
    except HTTPException:
        raise
    except ValueError as e:
        logger.error("Autonomous research configuration error: %s", redact_log_text(e, 1000), exc_info=True)
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        import traceback
        error_details = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
        logger.error("Failed to start autonomous research: %s", redact_log_text(error_details, 1000))
        raise HTTPException(status_code=500, detail="Failed to start autonomous research")


@router.post("/stop")
async def stop_autonomous_research():
    """Stop autonomous research mode gracefully."""
    # Start performs substantial coordinator and RAG initialization while holding
    # this process-wide lifecycle reservation. A Stop that overlaps that work can
    # otherwise tear down coordinator state while Chroma is still being reset.
    async with workflow_start_guard.reserve():
        stopped_cleanly = False
        # Record the user's Stop first: it cancels a due automatic resume (the
        # run is idle then) and wins over any ending reported while it stops.
        autonomous_auto_resume.note_user_stopped()
        autonomous_director.note_user_stopped()
        defer_provider_failure_reset("autonomous_stop")
        try:
            state = autonomous_coordinator.get_state()
            if not state.is_running and not autonomous_coordinator.is_active:
                return {
                    "success": True,
                    "message": "Autonomous research was not running"
                }

            await autonomous_coordinator.stop()
            await assistant_proof_search_coordinator.stop_all(
                broadcast=True,
                reason="autonomous_stopped",
            )

            # Get final stats
            stats = await research_metadata.get_stats()
            stopped_cleanly = not autonomous_coordinator.is_active

            return {
                "success": True,
                "message": "Autonomous research stopped",
                "final_stats": stats
            }

        except Exception as e:
            logger.error(f"Failed to stop autonomous research: {e}")
            raise HTTPException(status_code=500, detail="Internal server error")
        finally:
            if stopped_cleanly or not autonomous_coordinator.is_active:
                _release_autonomous_workflow_lease()
            else:
                logger.error(
                    "Autonomous stop did not reach a terminal state; retaining workflow ownership"
                )


# A run that reaches its user-set maximum runtime stops the same way Stop does.
autonomous_coordinator.runtime_limit_stop_callback = stop_autonomous_research


async def finish_autonomous_with_direct_answer(reason: str) -> bool:
    """End the exploration now and write the direct answer as the run's last step.

    The exploration is stopped exactly like Stop (progress is kept), then the
    same run writes its answer as a tracked task, so Start still sees it as
    running and Stop can still cancel it. Returns False when nothing was started.
    """
    global _autonomous_workflow_lease
    async with workflow_start_guard.reserve():
        if not autonomous_coordinator.is_active or not autonomous_coordinator.direct_answer_enabled:
            return False
        if autonomous_coordinator.direct_answer_writing:
            return True  # the answer is already being written
        await autonomous_coordinator.stop(announce=False)
        await assistant_proof_search_coordinator.stop_all(
            broadcast=True,
            reason="autonomous_stopped",
        )
        _release_autonomous_workflow_lease()
        _autonomous_workflow_lease = workflow_start_guard.commit(AUTONOMOUS_WORKFLOW_OWNER)
        if not autonomous_coordinator.start_direct_answer_in_background(reason):
            _release_autonomous_workflow_lease()
            return False
        # The exploration's ending marked the run idle; the answer phase is live.
        autonomous_auto_resume.note_started("think")
        return True


autonomous_coordinator.direct_answer_finish_callback = finish_autonomous_with_direct_answer


@router.post("/direct-answer/finish")
async def finish_with_direct_answer():
    """Stop exploring now and answer the question from what was explored so far."""
    if not autonomous_coordinator.is_active:
        raise HTTPException(status_code=400, detail="Autonomous research is not running.")
    if not autonomous_coordinator.direct_answer_enabled:
        raise HTTPException(
            status_code=400,
            detail="This run was not started with a direct answer.",
        )
    try:
        started = await finish_autonomous_with_direct_answer("finish_requested")
    except Exception as e:
        logger.error("Failed to finish with a direct answer: %s", redact_log_text(e, 1000), exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to finish with a direct answer")
    if not started:
        raise HTTPException(status_code=400, detail="The run ended before the answer could be started.")
    return {
        "success": True,
        "message": "Exploration stopped; the direct answer is being written.",
    }


@router.get("/direct-answer", response_model=DirectAnswerResponse)
async def get_direct_answer(response: Response):
    """The newest direct answer for the current session, if one has been written."""
    response.headers["Cache-Control"] = "no-store"
    try:
        answer = await direct_answer_memory.latest()
    except Exception as e:
        logger.error(f"Failed to read the direct answer: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")
    return {
        "has_answer": answer is not None,
        "writing": autonomous_coordinator.direct_answer_writing,
        "answer": answer,
    }


@router.post("/clear")
async def clear_autonomous_research(confirm: bool = False):
    """Serialize clear against pending top-level lifecycle transitions."""
    async with workflow_start_guard.reserve():
        result = await _clear_autonomous_research_impl(confirm)
        defer_provider_failure_reset("autonomous_clear")
        return result


async def _clear_autonomous_research_impl(confirm: bool = False):
    """Clear all autonomous research data.
    
    Returns success even with non-critical warnings.
    Only fails if critical operations (brainstorms, papers, RAG) fail.
    """
    try:
        if not confirm:
            raise HTTPException(
                status_code=400,
                detail="Must confirm with confirm=true"
            )
        
        if autonomous_coordinator.is_active:
            raise HTTPException(
                status_code=400,
                detail="Cannot clear data while autonomous research is active or still stopping. Please wait for Stop to finish."
            )
        
        logger.info("Starting autonomous research data clear...")
        autonomous_auto_resume.note_cleared()
        autonomous_director.note_cleared()
        
        try:
            await autonomous_coordinator.clear_all_data()
            await direct_answer_memory.clear_latest()
            await assistant_proof_search_coordinator.stop_all(
                broadcast=True,
                reason="autonomous_cleared",
            )
            await assistant_proof_search_coordinator.clear_cooldown_state()
            translation_service.note_outputs_changed("autonomous_cleared")
            logger.info("Autonomous research data clear completed successfully")
            
            return {
                "success": True,
                "message": "All autonomous research data cleared successfully"
            }
        
        except RuntimeError as e:
            # RuntimeError from clear_all_data - check if message indicates partial success
            error_msg = str(e)
            if "Failed to clear critical data" in error_msg:
                # Critical operations failed - this is a real failure
                logger.error(f"Critical errors during clear: {error_msg}")
                raise HTTPException(
                    status_code=500, 
                    detail="Failed to clear critical data (brainstorms/papers/RAG)"
                )
            else:
                # Generic RuntimeError - treat as failure
                logger.error(f"Error during clear: {error_msg}")
                raise HTTPException(status_code=500, detail="Failed to clear autonomous research data")
        
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        error_details = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
        logger.error(f"Failed to clear autonomous research data: {error_details}")
        raise HTTPException(
            status_code=500, 
            detail="Failed to clear autonomous research data"
        )


async def _direct_answer_status() -> Optional[dict]:
    """Compact direct-answer state for status; None when this session has no part in it."""
    answer = await direct_answer_memory.latest()
    enabled = autonomous_coordinator.is_active and autonomous_coordinator.direct_answer_enabled
    if answer is None and not enabled:
        return None
    return {
        "enabled": enabled,
        "state": (
            "writing" if autonomous_coordinator.direct_answer_writing
            else "ready" if answer is not None else "pending"
        ),
        "answer_id": answer.get("answer_id") if answer else None,
        "reason": answer.get("reason") if answer else None,
        "exploration_complete": bool(answer.get("exploration_complete")) if answer else False,
        "created_at": answer.get("created_at") if answer else None,
    }


@router.get("/prompt")
async def get_prompt():
    """Get the durable Autonomous Research prompt for restart recovery."""
    try:
        if session_manager.is_session_active:
            prompt = await research_metadata.get_base_user_prompt()
            if prompt.strip():
                return {"prompt": prompt}

        interrupted_session = await session_manager.find_interrupted_session(
            system_config.auto_sessions_base_dir
        )
        if interrupted_session:
            workflow_state = interrupted_session.get("workflow_state") or {}
            return {
                "prompt": (
                    interrupted_session.get("user_prompt")
                    or workflow_state.get("base_user_research_prompt")
                    or ""
                )
            }

        return {"prompt": await research_metadata.get_base_user_prompt()}
    except Exception as e:
        logger.error(f"Failed to get autonomous research prompt: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/status", response_model=AutonomousResearchStatusResponse)
async def get_autonomous_status(response: Response):
    """Get current status and metrics."""
    try:
        response.headers["Cache-Control"] = "no-store"
        state = autonomous_coordinator.get_state()
        stats = await research_metadata.get_stats()
        workflow_state = await research_metadata.get_workflow_state()
        terminal_payload = workflow_state.get("terminal_event")
        terminal_event = (
            AutonomousTerminalEvent.model_validate(terminal_payload)
            if isinstance(terminal_payload, dict)
            else None
        )
        
        # Get current brainstorm info if available
        current_brainstorm = None
        if stats.get("current_brainstorm_id"):
            metadata = await brainstorm_memory.get_metadata(stats["current_brainstorm_id"])
            if metadata:
                # Get queue size and acceptance/rejection counts from coordinator
                queue_size = 0
                acceptance_count = 0
                rejection_count = 0
                
                # Try to get aggregator queue size
                if autonomous_coordinator._brainstorm_aggregator:
                    try:
                        aggregator_status = await autonomous_coordinator._brainstorm_aggregator.get_status()
                        queue_size = aggregator_status.queue_size
                        aggregator_offset = autonomous_coordinator._brainstorm_aggregator.acceptance_count_offset
                        acceptance_count = max(
                            acceptance_count,
                            aggregator_offset + aggregator_status.total_acceptances,
                            aggregator_status.shared_training_size,
                        )
                    except Exception:
                        from backend.aggregator.core.queue_manager import queue_manager
                        try:
                            queue_size = await queue_manager.size()
                        except Exception as queue_exc:
                            logger.debug("Unable to read autonomous aggregator queue size fallback: %s", queue_exc)
                
                # Get counts from autonomous coordinator internal state
                acceptance_count = max(
                    acceptance_count,
                    autonomous_coordinator._acceptance_count,
                    metadata.submission_count or 0,
                )
                rejection_count = autonomous_coordinator._rejection_count
                cleanup_removals = autonomous_coordinator._cleanup_removals
                
                current_brainstorm = {
                    "topic_id": metadata.topic_id,
                    "topic_prompt": metadata.topic_prompt,
                    "submission_count": metadata.submission_count,
                    "queue_size": queue_size,
                    "acceptance_count": acceptance_count,
                    "rejection_count": rejection_count,
                    "cleanup_removals": cleanup_removals  # Actual pruned/cleanup count
                }
        
        # Get current paper info if available
        current_paper = None
        if stats.get("current_paper_id"):
            paper_meta = await paper_library.get_metadata(stats["current_paper_id"])
            if paper_meta:
                current_paper = {
                    "paper_id": paper_meta.paper_id,
                    "title": paper_meta.title,
                    "word_count": paper_meta.total_word_count,
                    "proof_count": paper_meta.proof_count,
                    "paper_word_count": paper_meta.paper_word_count,
                    "proof_word_count": paper_meta.proof_word_count,
                    "total_word_count": paper_meta.total_word_count,
                    "paper_character_count": paper_meta.paper_character_count,
                    "proof_character_count": paper_meta.proof_character_count,
                    "total_character_count": paper_meta.total_character_count,
                }
        
        # Get Tier 3 final answer info if available
        tier3_status = None
        tier3_state = final_answer_memory.get_state()
        if tier3_state.is_active or tier3_state.status == "complete":
            tier3_status = {
                "is_active": tier3_state.is_active,
                "status": tier3_state.status,
                "answer_format": tier3_state.answer_format,
                "certainty_level": tier3_state.certainty_assessment.certainty_level if tier3_state.certainty_assessment else None
            }
        
        return {
            "is_running": state.is_running,
            "run_id": str(
                workflow_state.get("run_id")
                or getattr(session_manager, "session_id", "")
                or "legacy"
            ),
            "lifecycle_generation": int(
                workflow_state.get("lifecycle_generation") or 0
            ),
            "resume_available": research_metadata.has_interrupted_workflow(),
            "current_tier": state.current_tier,
            "current_brainstorm": current_brainstorm,
            "current_paper": current_paper,
            "tier3_status": tier3_status,
            "stats": stats,
            "terminal_event": terminal_event,
            "runtime_limit": autonomous_coordinator.get_runtime_limit(),
            "direct_answer": await _direct_answer_status(),
            "director": autonomous_director.status_payload(),
        }

    except Exception as e:
        logger.error(f"Failed to get autonomous status: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


def _require_director_available() -> None:
    if not autonomous_director.available:
        raise HTTPException(status_code=501, detail="The 24/7 Director is available in the desktop app only.")


@router.get("/director")
async def get_director(response: Response):
    """The 24/7 Director's state, decision history, and verified solution (if any)."""
    response.headers["Cache-Control"] = "no-store"
    _require_director_available()
    return {
        "director": autonomous_director.status_payload(),
        "history": autonomous_director.history_payload(),
        "solution": autonomous_director.solution_payload(),
    }


@router.get("/director/episodes")
async def get_director_episodes(response: Response):
    """Earlier Director episodes of the current goal and what each one's session produced.

    Each episode runs in its own session; a new episode retires the previous session
    without deleting it, so its brainstorms, papers, and proofs stay readable here.
    """
    response.headers["Cache-Control"] = "no-store"
    _require_director_available()
    from backend.autonomous.memory import director_episode_archive

    episodes = []
    for item in autonomous_director.earlier_episode_sessions():
        session_id = str(item.get("session_id") or "")
        if director_episode_archive.session_dir(session_id) is None:
            continue
        episodes.append({
            "episode": int(item.get("episode") or 0),
            "session_id": session_id,
            "sub_goal": item.get("sub_goal") or "",
            "started_at": item.get("started_at"),
            "retired_at": item.get("retired_at"),
            **(await director_episode_archive.episode_listing(session_id)),
        })
    return {"episodes": episodes}


@router.get("/director/episodes/{session_id}/brainstorm/{topic_id}")
async def get_director_episode_brainstorm(session_id: str, topic_id: str):
    """One brainstorm of an earlier Director episode's session (the reader's shape plus ``session_id``)."""
    _require_director_available()
    from backend.autonomous.memory import director_episode_archive

    known = {str(item.get("session_id") or "") for item in autonomous_director.earlier_episode_sessions()}
    if session_id not in known:
        raise HTTPException(status_code=404, detail="Not an earlier Director episode's session")
    detail = await director_episode_archive.brainstorm_detail(session_id, topic_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Brainstorm not found in that episode")
    return detail


@router.post("/director/options")
async def set_director_options(request: DirectorOptionsRequest):
    """Change the Director's no-progress threshold or resume-on-restart choice."""
    _require_director_available()
    return {
        "director": autonomous_director.set_options(
            no_progress_seconds=request.no_progress_seconds,
            resume_on_restart=request.resume_on_restart,
        )
    }


@router.post("/director/control")
async def control_director(request: DirectorControlRequest):
    """Ask for a review now, or stop after the current episode."""
    _require_director_available()
    try:
        return {"director": autonomous_director.control(request.action)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/brainstorms")
async def get_all_brainstorms():
    """Get list of all brainstorm topics with metadata."""
    try:
        from backend.autonomous.memory import director_episode_archive

        brainstorms = await brainstorm_memory.get_all_brainstorms()
        return {"brainstorms": [director_episode_archive.brainstorm_list_entry(b) for b in brainstorms]}
        
    except Exception as e:
        logger.error(f"Failed to get brainstorms: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/papers")
async def get_all_papers():
    """Get list of all completed papers with abstracts and critique ratings."""
    try:
        from backend.shared.critique_memory import get_latest_critique
        from pathlib import Path
        
        papers = await paper_library.get_all_papers()
        
        # Build response with critique ratings
        paper_responses = []
        for p in papers:
            # Get latest critique for this paper
            paper_path = paper_library.get_paper_path(p.paper_id)
            base_dir = None
            if paper_path:
                base_dir = Path(paper_path).parent
            
            latest_critique = await get_latest_critique(
                paper_type="autonomous_paper",
                paper_id=p.paper_id,
                base_dir=base_dir
            )
            
            # Calculate average rating if critique exists
            critique_avg = None
            if latest_critique:
                critique_avg = round(
                    (latest_critique.novelty_rating + 
                     latest_critique.correctness_rating + 
                     latest_critique.impact_rating) / 3.0,
                    1
                )
            
            paper_responses.append({
                "paper_id": p.paper_id,
                "title": p.title,
                "abstract": p.abstract,
                "word_count": p.word_count,
                "proof_count": p.proof_count,
                "paper_word_count": p.paper_word_count,
                "proof_word_count": p.proof_word_count,
                "total_word_count": p.total_word_count,
                "paper_character_count": p.paper_character_count,
                "proof_character_count": p.proof_character_count,
                "total_character_count": p.total_character_count,
                "source_brainstorm_ids": p.source_brainstorm_ids,
                "referenced_papers": p.referenced_papers,
                "status": p.status,
                "created_at": p.created_at.isoformat() if p.created_at else None,
                "model_usage": p.model_usage,
                "critique_avg": critique_avg
            })
        
        return {
            "papers": paper_responses
        }
        
    except Exception as e:
        logger.error(f"Failed to get papers: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


def _brainstorm_session_paths(session_id: str) -> Optional[Dict[str, Path]]:
    """Paths of the session a brainstorm route addresses, or None for the active store.

    An empty session ID, or the active session's, means the active store; ``legacy``
    means the pre-session storage. Any other must name an existing Autonomous
    session folder (404 otherwise).
    """
    from backend.autonomous.memory import director_episode_archive

    if not session_id or session_id == _get_active_autonomous_session_id():
        return None
    if session_id == "legacy":
        return _legacy_history_paths()
    session_root = director_episode_archive.session_dir(session_id)
    if session_root is None:
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
    return _session_history_paths(session_root)


@router.get("/brainstorm/{topic_id}")
async def get_brainstorm(topic_id: str, session_id: str = ""):
    """Get specific brainstorm database content.

    ``session_id`` reads the brainstorm from another Autonomous session (an earlier
    Director episode's); empty or the active session reads the active store.
    """
    try:
        from backend.autonomous.memory import director_episode_archive

        paths = _brainstorm_session_paths(session_id)
        store = brainstorm_memory if paths is None else _build_scoped_brainstorm_memory(paths)
        view = await director_episode_archive.brainstorm_view(store, topic_id)
        if view is None:
            raise HTTPException(
                status_code=404,
                detail=f"Brainstorm not found: {topic_id}"
            )
        return view

    except HTTPException:
        raise
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid brainstorm topic ID")
    except Exception as e:
        logger.error(
            "Failed to get brainstorm %s: %s",
            redact_log_text(topic_id, 120),
            redact_log_text(e, 240),
        )
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/brainstorm-history")
async def get_brainstorm_history():
    """Get every Stage 1 brainstorm from legacy and session history."""
    try:
        from backend.autonomous.memory import director_episode_archive

        brainstorms = await director_episode_archive.list_history_brainstorms()
        return {
            "success": True,
            "brainstorms": brainstorms,
            "total_count": len(brainstorms),
        }
    except Exception as e:
        logger.error("Failed to get Stage 1 brainstorm history: %s", redact_log_text(e, 240))
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/paper/{paper_id}")
async def get_paper(paper_id: str):
    """Get specific paper content."""
    try:
        metadata = await paper_library.get_metadata(paper_id)
        
        if metadata is None:
            raise HTTPException(
                status_code=404,
                detail=f"Paper not found: {paper_id}"
            )
        
        content = await paper_library.get_paper_content(paper_id)
        outline = await paper_library.get_outline(paper_id)
        from backend.shared.paper_proofs import analyze_paper_content
        analysis = analyze_paper_content(content)
        
        return {
            "paper_id": metadata.paper_id,
            "title": metadata.title,
            "abstract": metadata.abstract,
            "word_count": metadata.word_count,
            "proof_count": metadata.proof_count,
            "paper_word_count": metadata.paper_word_count,
            "proof_word_count": metadata.proof_word_count,
            "total_word_count": metadata.total_word_count,
            "paper_character_count": metadata.paper_character_count,
            "proof_character_count": metadata.proof_character_count,
            "total_character_count": metadata.total_character_count,
            "source_brainstorm_ids": metadata.source_brainstorm_ids,
            "referenced_papers": metadata.referenced_papers,
            "status": metadata.status,
            "created_at": metadata.created_at.isoformat() if metadata.created_at else None,
            "model_usage": metadata.model_usage,
            "content": content,
            "outline": outline,
            "paper_content": analysis["paper_content"],
            "proofs": analysis["proofs"],
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "Failed to get paper %s: %s",
            redact_log_text(paper_id, 120),
            redact_log_text(e, 240),
        )
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/paper-history")
async def get_paper_history():
    """Get all completed, non-archived Stage 2 papers from legacy and session history."""
    try:
        papers = await paper_library.list_history_papers()
        return {
            "success": True,
            "papers": papers,
            "total_count": len(papers)
        }
    except Exception as e:
        logger.error(f"Failed to get Stage 2 paper history: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/paper-history/pruned")
async def get_pruned_paper_history():
    """Get all pruned Stage 2 papers from legacy and session history."""
    try:
        papers = await paper_library.list_pruned_history_papers()
        return {
            "success": True,
            "papers": papers,
            "total_count": len(papers)
        }
    except Exception as e:
        logger.error(f"Failed to get pruned Stage 2 paper history: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/paper-history/pruned/{session_id}/{paper_id}")
async def get_pruned_history_paper(session_id: str, paper_id: str):
    """Get one pruned Stage 2 paper from legacy/session history."""
    try:
        paper = await paper_library.get_pruned_history_paper(session_id, paper_id)
        if not paper:
            raise HTTPException(
                status_code=404,
                detail=f"Pruned paper not found in history: session={session_id}, paper={paper_id}"
            )

        return {
            "success": True,
            **paper
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "Failed to get pruned history paper %s/%s: %s",
            redact_log_text(session_id, 160),
            redact_log_text(paper_id, 120),
            redact_log_text(e, 240),
        )
        raise HTTPException(status_code=500, detail="Internal server error")


@router.delete("/paper-history/pruned/{session_id}")
async def delete_pruned_history_papers(session_id: str, confirm: bool = False):
    """Permanently delete all pruned Stage 2 paper files in one legacy/session scope."""
    try:
        if not confirm:
            raise HTTPException(
                status_code=400,
                detail="Must confirm deletion with confirm=true"
            )
        paths = _resolve_history_session_paths(session_id)
        (
            scoped_paper_library,
            _scoped_brainstorm_memory,
            scoped_research_metadata,
            _is_active_session,
        ) = await _history_scope_stores(session_id, paths)
        pruned_papers = await scoped_paper_library._list_pruned_history_papers_from_directory(
            paths["papers_dir"],
            session_id,
        )
        deleted_count = await scoped_paper_library.delete_all_pruned_papers()
        for paper in pruned_papers:
            await scoped_research_metadata.delete_paper(paper["paper_id"])
        translation_service.note_outputs_changed("autonomous_pruned_papers_deleted")
        return {
            "success": True,
            "session_id": session_id,
            "deleted_count": deleted_count,
            "message": f"Deleted {deleted_count} pruned paper records"
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "Failed to delete pruned history papers for %s: %s",
            redact_log_text(session_id, 160),
            redact_log_text(e, 240),
        )
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/paper-history/{session_id}/{paper_id}")
async def get_history_paper(session_id: str, paper_id: str):
    """Get one completed, non-archived Stage 2 paper from legacy/session history."""
    try:
        paper = await paper_library.get_history_paper(session_id, paper_id)
        if not paper:
            raise HTTPException(
                status_code=404,
                detail=f"Paper not found in history: session={session_id}, paper={paper_id}"
            )

        return {
            "success": True,
            **paper
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "Failed to get history paper %s/%s: %s",
            redact_log_text(session_id, 160),
            redact_log_text(paper_id, 120),
            redact_log_text(e, 240),
        )
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/current-paper-progress")
async def get_current_paper_progress():
    """Get current paper being compiled (if any).
    
    Works for both Tier 2 (regular paper writing) and Tier 3 (final answer chapters).
    Returns the in-progress compiler memory content regardless of which tier.
    """
    try:
        state = autonomous_coordinator.get_state()
        
        # Check if in paper writing tier (either Tier 2 or Tier 3)
        is_tier2 = state.current_tier == "tier2_paper_writing"
        is_tier3 = state.current_tier == "tier3_final_answer"
        
        if not is_tier2 and not is_tier3:
            return {
                "is_compiling": False,
                "paper_id": None,
                "title": None,
                "content": "",
                "word_count": 0,
                "proof_count": 0,
                "paper_word_count": 0,
                "proof_word_count": 0,
                "total_word_count": 0,
                "paper_character_count": 0,
                "proof_character_count": 0,
                "total_character_count": 0,
                "tier": None
            }
        
        # Get paper content from compiler memory (used by both Tier 2 and Tier 3)
        from backend.compiler.memory.paper_memory import paper_memory as compiler_paper_memory
        from backend.compiler.memory.outline_memory import outline_memory
        
        content = await compiler_paper_memory.get_paper()
        outline = await outline_memory.get_outline()
        from backend.shared.paper_proofs import analyze_paper_content
        analysis = analyze_paper_content(content)
        metrics = {
            key: value
            for key, value in analysis.items()
            if key not in {"paper_content", "proofs"}
        }
        
        # Build response based on tier
        if is_tier2:
            # Tier 2: Regular paper writing
            current_paper_id = autonomous_coordinator._current_paper_id
            title = autonomous_coordinator._current_paper_title or "Untitled Paper"
            
            return {
                "is_compiling": True,
                "paper_id": current_paper_id,
                "title": title,
                "content": content,
                "paper_content": analysis["paper_content"],
                "proofs": analysis["proofs"],
                "outline": outline,
                "word_count": metrics["total_word_count"],
                **metrics,
                "tier": "tier2"
            }
        else:
            # Tier 3: Final answer chapter writing
            tier3_state = final_answer_memory.get_state()
            
            # Determine what's being written
            chapter_info = None
            title = "Final Answer"
            
            if tier3_state.answer_format == "short_form":
                title = "Final Answer (Short Form)"
            elif tier3_state.answer_format == "long_form" and tier3_state.volume_organization:
                vol = tier3_state.volume_organization
                title = vol.volume_title or "Final Answer Volume"
                
                # Find current chapter being written
                if tier3_state.current_writing_chapter:
                    for ch in vol.chapters:
                        if ch.order == tier3_state.current_writing_chapter:
                            chapter_info = {
                                "order": ch.order,
                                "title": ch.title,
                                "type": ch.chapter_type,
                                "status": ch.status
                            }
                            break
            
            return {
                "is_compiling": True,
                "paper_id": f"tier3_chapter_{tier3_state.current_writing_chapter}" if tier3_state.current_writing_chapter else "tier3",
                "title": title,
                "content": content,
                "paper_content": analysis["paper_content"],
                "proofs": analysis["proofs"],
                "outline": outline,
                "word_count": metrics["total_word_count"],
                **metrics,
                "tier": "tier3",
                "tier3_format": tier3_state.answer_format,
                "tier3_status": tier3_state.status,
                "tier3_chapter": chapter_info
            }
        
    except Exception as e:
        logger.error(f"Failed to get current paper progress: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/stats")
async def get_stats():
    """Get autonomous research statistics."""
    try:
        stats = await research_metadata.get_stats()
        paper_counts = await paper_library.count_papers()
        
        return {
            **stats,
            "paper_counts": paper_counts
        }
        
    except Exception as e:
        logger.error(f"Failed to get stats: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/sessions")
async def list_sessions():
    """
    List all research sessions organized by user prompt.
    Each session contains brainstorms, papers, and final answers.
    """
    try:
        from backend.shared.config import system_config
        
        sessions = await session_manager.list_all_sessions(system_config.auto_sessions_base_dir)
        
        return {
            "sessions": sessions,
            "current_session_id": session_manager.session_id if session_manager.is_session_active else None,
            "total_sessions": len(sessions)
        }
        
    except Exception as e:
        logger.error(f"Failed to list sessions: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/current-session")
async def get_current_session():
    """Get information about the current active session."""
    try:
        if not session_manager.is_session_active:
            return {
                "is_active": False,
                "session_id": None,
                "path": None
            }
        
        return {
            "is_active": True,
            "session_id": session_manager.session_id,
            "path": session_manager.session_id
        }
        
    except Exception as e:
        logger.error(f"Failed to get current session: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/force-paper-writing")
async def force_paper_writing():
    """
    Manual override to force current brainstorm to transition to paper writing.
    Bypasses automatic completion review - user acts as special submitter reviewer.
    """
    try:
        state = autonomous_coordinator.get_state()
        
        # Validate state
        if not state.is_running:
            raise HTTPException(
                status_code=400,
                detail="Autonomous research is not running"
            )
        
        if state.current_tier != "tier1_aggregation":
            raise HTTPException(
                status_code=400,
                detail=f"Can only force paper writing during brainstorm aggregation (tier1). Current tier: {state.current_tier}"
            )
        
        # Get current brainstorm info
        topic_id = autonomous_coordinator._current_topic_id
        if not topic_id:
            raise HTTPException(
                status_code=400,
                detail="No active brainstorm found"
            )
        
        metadata = await brainstorm_memory.get_metadata(topic_id)
        if not metadata:
            raise HTTPException(
                status_code=400,
                detail=f"Brainstorm metadata not found: {topic_id}"
            )
        
        # Log manual override
        logger.info(f"Manual override: Forcing paper writing for brainstorm {topic_id}")
        
        # Trigger manual transition
        success = await autonomous_coordinator.force_paper_writing()
        
        if not success:
            raise HTTPException(
                status_code=500,
                detail="Failed to transition to paper writing"
            )
        
        return {
            "success": True,
            "message": f"Brainstorm {topic_id} will now transition to paper writing",
            "topic_id": topic_id,
            "topic_prompt": metadata.topic_prompt,
            "submission_count": metadata.submission_count
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to force paper writing: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/reset-current-paper")
async def reset_current_paper(confirm: bool = False):
    """
    Reset the current paper being written and restart from appropriate phase.
    
    Requires confirmation parameter to prevent accidental resets.
    
    Behavior:
    - Tier 3 Short-Form: Reset to title selection
    - Tier 3 Long-Form: Reset current chapter only
    - Tier 2 (during autonomous): Reset to outline creation
    
    Args:
        confirm: Must be True to proceed with reset (prevents accidental resets)
    """
    if not confirm:
        raise HTTPException(
            status_code=400,
            detail="Confirmation required. Pass confirm=true to reset paper."
        )
    
    if not autonomous_coordinator._running:
        raise HTTPException(
            status_code=400,
            detail="Autonomous research not running"
        )
    
    try:
        result = await autonomous_coordinator.reset_current_paper()
        return {
            "success": True,
            "message": "Paper reset successfully",
            **result
        }
    except Exception as e:
        logger.error(f"Failed to reset paper: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/force-tier3")
async def force_tier3(mode: str = "complete_current"):
    """
    Force transition to Tier 3 final answer generation.
    
    Modes:
    - complete_current: Finish current brainstorm->paper cycle first, then trigger Tier 3
    - skip_incomplete: Skip incomplete work, proceed to Tier 3 with completed papers only
    
    Returns current state info and mode selected.
    """
    try:
        state = autonomous_coordinator.get_state()
        
        # Validate state
        if not state.is_running:
            raise HTTPException(
                status_code=400,
                detail="Autonomous research is not running"
            )
        
        # Validate mode
        if mode not in ["complete_current", "skip_incomplete"]:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid mode: {mode}. Must be 'complete_current' or 'skip_incomplete'"
            )
        
        # Check if already in Tier 3
        if state.current_tier == "tier3_final_answer":
            raise HTTPException(
                status_code=400,
                detail="Already in Tier 3 final answer generation"
            )
        
        # Get context info for response
        context_info = {
            "current_tier": state.current_tier,
            "current_topic_id": autonomous_coordinator._current_topic_id,
            "current_paper_id": None,
        }
        
        # Get additional context based on current tier
        if state.current_tier == "tier1_aggregation":
            topic_id = autonomous_coordinator._current_topic_id
            if topic_id:
                metadata = await brainstorm_memory.get_metadata(topic_id)
                if metadata:
                    context_info["brainstorm_submissions"] = metadata.submission_count
                    context_info["brainstorm_prompt"] = metadata.topic_prompt[:100] + "..." if len(metadata.topic_prompt) > 100 else metadata.topic_prompt
        
        elif state.current_tier == "tier2_paper_writing":
            # Get current paper info from compiler if available
            try:
                from backend.compiler.core.compiler_coordinator import compiler_coordinator
                compiler_state = await compiler_coordinator.get_status()
                context_info["compiler_mode"] = compiler_state.current_mode or "unknown"
            except Exception as compiler_exc:
                logger.debug("Unable to include compiler mode in force Tier 3 context: %s", compiler_exc)
        
        # Get count of completed papers
        all_papers = await paper_library.get_all_papers()
        context_info["completed_papers_count"] = len(all_papers)
        
        # Require at least 1 completed paper for Tier 3
        if len(all_papers) == 0:
            raise HTTPException(
                status_code=400,
                detail="Cannot trigger Tier 3 without any completed papers. At least 1 paper is required."
            )
        
        # Log the force action
        logger.info(f"Force Tier 3 requested with mode: {mode}, current tier: {state.current_tier}")
        
        # Trigger the force Tier 3 method on coordinator
        result = await autonomous_coordinator.force_tier3_final_answer(mode)
        
        # Handle the result dict from coordinator
        if not result.get("success", False):
            # Actual failure to initiate/run Tier 3
            raise HTTPException(
                status_code=500,
                detail="Failed to trigger Tier 3 final answer generation"
            )
        
        # Success cases: "initiated", "no_answer_known", or "complete"
        tier3_result = result.get("result", "initiated")
        message = result.get("message", f"Tier 3 final answer generation initiated with mode: {mode}")
        
        return {
            "success": True,
            "result": tier3_result,  # "initiated" | "no_answer_known" | "complete"
            "message": message,
            "mode": mode,
            "context": context_info
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to force Tier 3: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/save-current-compiler-paper")
async def save_current_compiler_paper():
    """
    Endpoint to save the current compiler paper to the autonomous library.
    Useful for recovering papers that got stuck before abstract was written.
    """
    try:
        import re
        from backend.compiler.memory.paper_memory import paper_memory as compiler_paper_memory
        from backend.compiler.memory.outline_memory import outline_memory as compiler_outline_memory
        from backend.autonomous.memory.brainstorm_memory import brainstorm_memory
        from backend.autonomous.memory.research_metadata import research_metadata
        from backend.autonomous.memory.proof_database import proof_database
        
        # Get current paper from compiler memory
        current_paper = await compiler_paper_memory.get_paper()
        current_outline = await compiler_outline_memory.get_outline()
        
        if not current_paper:
            raise HTTPException(status_code=404, detail="No paper in compiler memory")
        
        # Generate paper ID
        paper_id = await research_metadata.generate_paper_id()
        
        # Extract title from paper or use default
        title_match = re.search(r"^#\s+(.+)$", current_paper, re.MULTILINE)
        title = title_match.group(1) if title_match else "Recovered Paper - Langlands Correspondence"
        
        # Get brainstorm content (if available)
        topic_id = autonomous_coordinator._current_topic_id if autonomous_coordinator else None
        brainstorm_content = ""
        if topic_id:
            brainstorm_content = await brainstorm_memory.get_database_content(topic_id)

            novel_source_proofs = [
                proof
                for proof in await proof_database.get_all_proofs(novel_only=True)
                if proof.source_type == "brainstorm" and proof.source_id == topic_id
            ]
            if novel_source_proofs:
                current_paper = paper_library.attach_verified_proofs_to_content(
                    current_paper,
                    novel_source_proofs,
                    f"source brainstorm {topic_id}",
                )
        
        # Save paper
        metadata = await paper_library.save_paper(
            paper_id=paper_id,
            title=title,
            content=current_paper,
            outline=current_outline or "[Outline not available]",
            abstract="[Abstract not completed - paper recovered from compiler memory]",
            source_brainstorm_ids=[topic_id] if topic_id else [],
            source_brainstorm_content=brainstorm_content,
            referenced_papers=[]
        )
        
        # Register in metadata
        await research_metadata.register_paper(metadata)
        
        # Update brainstorm to reference this paper
        if topic_id:
            await brainstorm_memory.add_paper_reference(topic_id, paper_id)
        
        logger.info(f"Paper save successful: {paper_id}")
        
        return {
            "success": True,
            "paper_id": paper_id,
            "title": title,
            "word_count": metadata.word_count,
            "message": "Paper successfully recovered and saved to library"
        }
        
    except Exception as e:
        logger.error(f"Failed to save current compiler paper: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


async def _refuse_brainstorm_delete_during_proof_check(session_id: str, topic_id: str) -> None:
    """Refuse deleting a session's brainstorm while a proof check is bound to it.

    A check names it as ``{session_id}:{topic_id}``, or as the plain topic ID
    when it was queued while the session was active (that check stays pinned to
    the session after another one starts). The plain reservation is not
    consulted: a check pinned to an earlier episode holds the same plain name.
    """
    from backend.autonomous.core.proof_run_manager import proof_run_manager
    from backend.autonomous.core.proof_verification_stage import ProofVerificationStage

    if not session_id:
        return
    running = await ProofVerificationStage.is_source_running(
        "brainstorm", f"{session_id}:{topic_id}"
    ) or await proof_run_manager.has_active_session_source_run(
        session_id=session_id,
        source_type="brainstorm",
        source_id=topic_id,
    )
    if running:
        raise HTTPException(
            status_code=400,
            detail="Cannot delete this brainstorm while a proof check is running on it. Stop the proof check first."
        )


async def _delete_session_brainstorm(session_id: str, paths: Dict[str, Path], topic_id: str) -> Dict[str, Any]:
    """Delete a brainstorm of a session that is not the active one.

    Only that session's own files and metadata change; the active session's stores,
    metadata, and RAG are never touched.
    """
    await _refuse_brainstorm_delete_during_proof_check(session_id, topic_id)
    scoped_memory = _build_scoped_brainstorm_memory(paths)
    metadata = await scoped_memory.get_metadata(topic_id)
    if not metadata:
        raise HTTPException(status_code=404, detail=f"Brainstorm not found: {topic_id}")
    associated_papers = metadata.papers_generated or []
    if not await scoped_memory.delete_brainstorm(topic_id):
        raise HTTPException(status_code=500, detail=f"Failed to delete brainstorm files for {topic_id}")
    scoped_metadata = await _build_scoped_research_metadata(paths)
    await scoped_metadata.delete_brainstorm(topic_id)
    if (await scoped_metadata.get_stats()).get("current_brainstorm_id") == topic_id:
        await scoped_metadata.set_current_brainstorm(None)
    logger.info(
        "Deleted brainstorm %s of session %s (had %s associated papers)",
        redact_log_text(topic_id, 120),
        redact_log_text(session_id, 160),
        len(associated_papers),
    )
    translation_service.note_outputs_changed("autonomous_brainstorm_deleted")
    return {
        "success": True,
        "message": f"Brainstorm {topic_id} deleted successfully",
        "topic_id": topic_id,
        "session_id": session_id,
        "associated_papers": associated_papers,
    }


@router.delete("/brainstorm/{topic_id}")
async def delete_brainstorm(topic_id: str, confirm: bool = False, session_id: str = ""):
    """
    Delete a brainstorm. Papers written from it stay in the library.
    
    Query params:
        confirm: Must be True to execute deletion (safety check)
        session_id: Another Autonomous session (an earlier Director episode's) to
            delete from; empty or the active session deletes from the active store
    """
    try:
        if not confirm:
            raise HTTPException(
                status_code=400,
                detail="Must confirm deletion with confirm=true"
            )

        paths = _brainstorm_session_paths(session_id)
        if paths is not None:
            return await _delete_session_brainstorm(session_id, paths, topic_id)
        
        # Check if this brainstorm is still owned by the running coordinator.
        # The live aggregator keeps a direct file handle path through shared_training_memory;
        # deleting it while active can recreate an unlisted "invisible" brainstorm DB.
        active_topic_id = autonomous_coordinator._current_topic_id
        active_aggregator = autonomous_coordinator._brainstorm_aggregator
        aggregator_running = bool(active_aggregator and active_aggregator.is_running)
        try:
            target_db_path = Path(brainstorm_memory.get_database_path(topic_id)).resolve()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        active_shared_path = Path(shared_training_memory.file_path).resolve()
        active_shared_path_matches = active_shared_path == target_db_path
        if (
            (active_topic_id == topic_id or active_shared_path_matches)
            and (autonomous_coordinator.is_active or aggregator_running)
        ):
            raise HTTPException(
                status_code=400,
                detail="Cannot delete the active brainstorm while autonomous research is running. Stop autonomous research first."
            )
        await _refuse_brainstorm_delete_during_proof_check(
            session_manager.session_id if session_manager.is_session_active else "",
            topic_id,
        )

        # Get brainstorm metadata
        metadata = await brainstorm_memory.get_metadata(topic_id)
        if not metadata:
            raise HTTPException(
                status_code=404,
                detail=f"Brainstorm not found: {topic_id}"
            )
        
        # Get associated papers
        associated_papers = metadata.papers_generated or []
        
        # Delete brainstorm files
        success = await brainstorm_memory.delete_brainstorm(topic_id)
        if not success:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to delete brainstorm files for {topic_id}"
            )
        
        # Remove from central metadata
        await research_metadata.delete_brainstorm(topic_id)
        if active_topic_id == topic_id:
            await autonomous_coordinator.clear_deleted_brainstorm_reference(
                topic_id,
                "brainstorm deleted through API while coordinator was stopped"
            )
        else:
            stats = await research_metadata.get_stats()
            if stats.get("current_brainstorm_id") == topic_id:
                await research_metadata.set_current_brainstorm(None)
        
        logger.info(
            "Deleted brainstorm %s (had %s associated papers)",
            redact_log_text(topic_id, 120),
            len(associated_papers),
        )
        translation_service.note_outputs_changed("autonomous_brainstorm_deleted")
        
        return {
            "success": True,
            "message": f"Brainstorm {topic_id} deleted successfully",
            "topic_id": topic_id,
            "associated_papers": associated_papers
        }
        
    except HTTPException:
        raise
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid brainstorm topic ID")
    except Exception as e:
        logger.error(
            "Failed to delete brainstorm %s: %s",
            redact_log_text(topic_id, 120),
            redact_log_text(e, 240),
        )
        raise HTTPException(status_code=500, detail="Internal server error")


@router.delete("/paper/{paper_id}")
async def delete_paper(paper_id: str, confirm: bool = False):
    """
    Prune a paper from model context while preserving it for user download.
    
    Query params:
        confirm: Must be True to execute deletion (safety check)
    """
    try:
        if not confirm:
            raise HTTPException(
                status_code=400,
                detail="Must confirm deletion with confirm=true"
            )

        result = await _delete_autonomous_paper_from_scope(
            session_id=_get_active_autonomous_session_id(),
            scoped_paper_library=paper_library,
            scoped_brainstorm_memory=brainstorm_memory,
            scoped_research_metadata=research_metadata,
            paper_id=paper_id,
        )
        translation_service.note_outputs_changed("autonomous_paper_pruned")
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "Failed to delete paper %s: %s",
            redact_log_text(paper_id, 120),
            redact_log_text(e, 240),
        )
        raise HTTPException(status_code=500, detail="Internal server error")


@router.delete("/pruned-papers")
async def delete_current_pruned_papers(confirm: bool = False):
    """Permanently delete all pruned papers in the active autonomous paper scope."""
    try:
        if not confirm:
            raise HTTPException(
                status_code=400,
                detail="Must confirm deletion with confirm=true"
            )

        pruned_papers = await paper_library._list_pruned_history_papers_from_directory(
            paper_library._base_dir,
            _get_active_autonomous_session_id(),
        )
        deleted_count = await paper_library.delete_all_pruned_papers()
        for paper in pruned_papers:
            await research_metadata.delete_paper(paper["paper_id"])
        translation_service.note_outputs_changed("autonomous_pruned_papers_deleted")
        return {
            "success": True,
            "session_id": _get_active_autonomous_session_id(),
            "deleted_count": deleted_count,
            "message": f"Deleted {deleted_count} pruned paper records"
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete current pruned papers: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.delete("/paper-history/{session_id}/{paper_id}")
async def delete_history_paper(session_id: str, paper_id: str, confirm: bool = False):
    """Prune a completed Stage 2 history paper from a specific legacy/session scope."""
    try:
        if not confirm:
            raise HTTPException(
                status_code=400,
                detail="Must confirm deletion with confirm=true"
            )

        paths = _resolve_history_session_paths(session_id)
        (
            scoped_paper_library,
            scoped_brainstorm_memory,
            scoped_research_metadata,
            is_active_session,
        ) = await _history_scope_stores(session_id, paths)
        await _ensure_history_paper_is_visible(
            scoped_paper_library,
            session_id=session_id,
            paper_id=paper_id,
        )

        result = await _delete_autonomous_paper_from_scope(
            session_id=session_id,
            scoped_paper_library=scoped_paper_library,
            scoped_brainstorm_memory=scoped_brainstorm_memory,
            scoped_research_metadata=scoped_research_metadata,
            paper_id=paper_id,
            # Paper IDs repeat across sessions; another session's paper is not in
            # the active run's RAG index.
            remove_from_rag=is_active_session,
        )
        translation_service.note_outputs_changed("autonomous_paper_pruned")
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "Failed to delete history paper %s/%s: %s",
            redact_log_text(session_id, 160),
            redact_log_text(paper_id, 120),
            redact_log_text(e, 240),
        )
        raise HTTPException(status_code=500, detail="Internal server error")


# ============================================================================
# TIER 3: FINAL ANSWER ENDPOINTS
# ============================================================================


@router.get("/tier3/status")
async def get_tier3_status():
    """
    Get current Tier 3 final answer status.
    Returns state, progress, and volume/paper information.
    """
    try:
        # Ensure final answer memory is initialized (loads state from disk)
        await final_answer_memory.initialize()
        state = final_answer_memory.get_state()
        
        # Get volume info if long form
        volume_info = None
        if state.volume_organization:
            vol = state.volume_organization
            volume_info = {
                "title": vol.volume_title,
                "total_chapters": len(vol.chapters),
                "chapters_complete": len([ch for ch in vol.chapters if ch.status == "complete"]),
                "outline_complete": vol.outline_complete,
                "chapters": [
                    {
                        "order": ch.order,
                        "title": ch.title,
                        "type": ch.chapter_type,
                        "status": ch.status,
                        "paper_id": ch.paper_id
                    }
                    for ch in sorted(vol.chapters, key=lambda x: x.order)
                ]
            }
        
        # Get certainty info if available
        certainty_info = None
        if state.certainty_assessment:
            certainty_info = {
                "level": state.certainty_assessment.certainty_level,
                "summary": state.certainty_assessment.known_certainties_summary[:500] + "..." if len(state.certainty_assessment.known_certainties_summary) > 500 else state.certainty_assessment.known_certainties_summary
            }
        
        return {
            "is_active": state.is_active,
            "status": state.status,
            "answer_format": state.answer_format,
            "certainty_assessment": certainty_info,
            "short_form_paper_id": state.short_form_paper_id,
            "short_form_references": state.short_form_reference_papers,
            "volume": volume_info,
            "current_writing_chapter": state.current_writing_chapter,
            "rejections": {
                "assessment": state.tier3_assessment_rejections,
                "format": state.tier3_format_rejections,
                "volume": state.tier3_volume_rejections,
                "writing": state.tier3_writing_rejections
            },
            "timestamp": state.timestamp.isoformat() if state.timestamp else None
        }
        
    except Exception as e:
        logger.error(f"Failed to get Tier 3 status: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/tier3/final-answer")
async def get_final_answer():
    """
    Get the final answer content.
    Returns either the short form paper or the assembled volume.
    """
    try:
        from backend.shared.paper_proofs import analyze_paper_content, paper_metric_fields
        # Ensure final answer memory is initialized (loads state from disk)
        await final_answer_memory.initialize()
        state = final_answer_memory.get_state()
        
        if not state.is_active and state.status != "complete":
            return {
                "has_final_answer": False,
                "format": None,
                "content": "",
                "message": "No final answer available yet. Tier 3 has not completed."
            }
        
        if state.answer_format == "short_form":
            # Get short form paper
            if state.short_form_paper_id:
                content = await paper_library.get_paper_content(state.short_form_paper_id)
                metadata = await paper_library.get_metadata(state.short_form_paper_id)
                metrics = paper_metric_fields(content)
                analysis = analyze_paper_content(content)
                
                return {
                    "has_final_answer": True,
                    "format": "short_form",
                    "paper_id": state.short_form_paper_id,
                    "title": metadata.title if metadata else "Final Answer",
                    "content": content,
                    "paper_content": analysis["paper_content"],
                    "proofs": analysis["proofs"],
                    "word_count": metrics["total_word_count"],
                    **metrics,
                    "status": state.status
                }
            else:
                return {
                    "has_final_answer": False,
                    "format": "short_form",
                    "content": "",
                    "message": "Short form paper not yet written"
                }
        
        elif state.answer_format == "long_form":
            # Get assembled volume
            volume_content = await final_answer_memory.get_final_volume()
            volume_org = state.volume_organization
            
            if volume_content:
                metrics = paper_metric_fields(volume_content)
                analysis = analyze_paper_content(volume_content)
                return {
                    "has_final_answer": True,
                    "format": "long_form",
                    "title": volume_org.volume_title if volume_org else "Research Volume",
                    "content": volume_content,
                    "paper_content": analysis["paper_content"],
                    "proofs": analysis["proofs"],
                    "word_count": metrics["total_word_count"],
                    **metrics,
                    "chapters": [
                        {
                            "order": ch.order,
                            "title": ch.title,
                            "type": ch.chapter_type
                        }
                        for ch in sorted(volume_org.chapters, key=lambda x: x.order)
                    ] if volume_org else [],
                    "status": state.status
                }
            else:
                return {
                    "has_final_answer": False,
                    "format": "long_form",
                    "content": "",
                    "message": "Volume not yet assembled",
                    "is_writing": state.current_writing_chapter is not None
                }
        
        return {
            "has_final_answer": False,
            "format": None,
            "content": "",
            "message": "Format not yet selected"
        }
        
    except Exception as e:
        logger.error(f"Failed to get final answer: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/tier3/volume-progress")
async def get_volume_progress():
    """
    Get current volume writing progress (for long form answers).
    Returns detailed status of each chapter.
    """
    try:
        from backend.shared.paper_proofs import analyze_paper_content
        state = final_answer_memory.get_state()
        
        if state.answer_format != "long_form" or not state.volume_organization:
            return {
                "is_long_form": False,
                "volume": None
            }
        
        vol = state.volume_organization
        
        # Get chapter contents
        chapters_data = []
        for ch in sorted(vol.chapters, key=lambda x: x.order):
            content = ""
            chapter_data = {
                "order": ch.order,
                "title": ch.title,
                "type": ch.chapter_type,
                "status": ch.status,
                "paper_id": ch.paper_id,
                "description": ch.description,
                "content_preview": ""
            }
            
            # Get preview of content
            if ch.chapter_type == "existing_paper" and ch.paper_id:
                content = await paper_library.get_paper_content(ch.paper_id)
                chapter_data["content_preview"] = content[:500] + "..." if content and len(content) > 500 else content or ""
            elif ch.status == "complete":
                content = await final_answer_memory.get_chapter_paper(ch.order)
                chapter_data["content_preview"] = content[:500] + "..." if content and len(content) > 500 else content or ""
            analysis = analyze_paper_content(content or "")
            chapter_data.update({
                key: value
                for key, value in analysis.items()
                if key != "paper_content"
            })
            
            chapters_data.append(chapter_data)
        
        return {
            "is_long_form": True,
            "volume_title": vol.volume_title,
            "outline_complete": vol.outline_complete,
            "current_writing_chapter": state.current_writing_chapter,
            "total_chapters": len(vol.chapters),
            "completed_chapters": len([ch for ch in vol.chapters if ch.status == "complete"]),
            "chapters": chapters_data
        }
        
    except Exception as e:
        logger.error(f"Failed to get volume progress: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/tier3/rejections")
async def get_tier3_rejections(phase: str = None):
    """
    Get Tier 3 rejection logs.
    
    Query params:
        phase: Optional filter - "assessment", "format", "volume", or "writing"
    """
    try:
        rejections = await final_answer_memory.get_rejections(phase)
        
        return {
            "rejections": rejections,
            "count": len(rejections),
            "phase_filter": phase
        }
        
    except Exception as e:
        logger.error(f"Failed to get Tier 3 rejections: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/tier3/clear")
async def clear_tier3_data(confirm: bool = False):
    """
    Clear Tier 3 final answer data.
    Does NOT affect Tier 1 brainstorms or Tier 2 papers.
    """
    try:
        if not confirm:
            raise HTTPException(
                status_code=400,
                detail="Must confirm with confirm=true"
            )
        
        state = autonomous_coordinator.get_state()
        if state.is_running and autonomous_coordinator._tier3_active:
            raise HTTPException(
                status_code=400,
                detail="Cannot clear Tier 3 data while final answer generation is in progress"
            )
        
        await final_answer_memory.clear()
        await assistant_proof_search_coordinator.stop_all(
            broadcast=True,
            reason="tier3_cleared",
        )
        await assistant_proof_search_coordinator.clear_cooldown_state()
        translation_service.note_outputs_changed("tier3_cleared")
        
        # Also clear any final answer critiques
        from backend.shared.critique_memory import clear_critiques
        try:
            await clear_critiques("final_answer")
            logger.info("Cleared final answer critiques")
        except Exception as e:
            logger.warning(f"Failed to clear final answer critiques: {e}")
        
        return {
            "success": True,
            "message": "Tier 3 final answer data cleared"
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to clear Tier 3 data: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


# ============================================================================
# FINAL ANSWER LIBRARY - Browse all completed volumes/papers
# ============================================================================

@router.get("/final-answer-library")
async def get_final_answer_library():
    """
    Get a list of ALL completed final answers from all sessions (legacy + session-based).
    
    Returns a library of all finished volumes and papers with metadata:
    - answer_id: Unique identifier
    - format: "short_form" or "long_form"
    - title: Volume/paper title
    - user_prompt: Research question
    - certainty_level: Assessment result
    - word_count: Total words
    - chapter_count: Number of chapters (long form only)
    - completion_date: When it was completed
    - location: Path to the answer
    - session_id: Session identifier
    """
    try:
        await final_answer_memory.initialize()
        final_answers = await final_answer_memory.list_all_final_answers()
        
        return {
            "success": True,
            "final_answers": final_answers,
            "total_count": len(final_answers)
        }
    except Exception as e:
        logger.error(f"Failed to get final answer library: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/final-answer-library/{answer_id}")
async def get_final_answer_by_id(answer_id: str):
    """
    Get full content of a specific final answer by its ID.
    
    Args:
        answer_id: Either "legacy" or a session folder name
    
    Returns:
        - metadata: Title, format, word count, etc.
        - content: Full text of the volume/paper
        - chapters: List of chapter details (long form only)
    """
    try:
        await final_answer_memory.initialize()
        final_answer = await final_answer_memory.get_final_answer_by_id(answer_id)
        
        if not final_answer:
            raise HTTPException(
                status_code=404,
                detail=f"Final answer '{answer_id}' not found"
            )
        
        return {
            "success": True,
            **final_answer
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "Failed to get final answer %s: %s",
            redact_log_text(answer_id, 160),
            redact_log_text(e, 240),
        )
        raise HTTPException(status_code=500, detail="Internal server error")


# =============================================================================
# FINAL ANSWER ARCHIVE ENDPOINTS (Papers & Brainstorms)
# =============================================================================

@router.get("/final-answer/{answer_id}/archive/papers")
async def get_final_answer_archived_papers(answer_id: str):
    """
    Get list of archived papers for a final answer.
    
    Args:
        answer_id: Either "legacy" or session folder name
    
    Returns:
        List of paper metadata
    """
    try:
        memory = _build_scoped_final_answer_memory(answer_id)
        papers = await memory.get_archived_papers_list()
        return {"papers": papers}
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(
            "Failed to get archived papers for %s: %s",
            redact_log_text(answer_id, 160),
            redact_log_text(e, 240),
        )
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/final-answer/{answer_id}/archive/papers/{paper_id}")
async def get_final_answer_archived_paper(answer_id: str, paper_id: str):
    """
    Get full archived paper content.
    
    Args:
        answer_id: Either "legacy" or session folder name
        paper_id: Paper ID
    
    Returns:
        Paper content, abstract, outline, metadata
    """
    try:
        memory = _build_scoped_final_answer_memory(answer_id)
        paper = await memory.get_archived_paper(paper_id)
        if paper is None:
            raise HTTPException(status_code=404, detail=f"Archived paper {paper_id} not found")
        
        return paper
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(
            "Failed to get archived paper %s for %s: %s",
            redact_log_text(paper_id, 120),
            redact_log_text(answer_id, 160),
            redact_log_text(e, 240),
        )
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/final-answer/{answer_id}/archive/brainstorms")
async def get_final_answer_archived_brainstorms(answer_id: str):
    """
    Get list of archived brainstorms for a final answer.
    
    Args:
        answer_id: Either "legacy" or session folder name
    
    Returns:
        List of brainstorm metadata
    """
    try:
        memory = _build_scoped_final_answer_memory(answer_id)
        brainstorms = await memory.get_archived_brainstorms_list()
        return {"brainstorms": brainstorms}
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(
            "Failed to get archived brainstorms for %s: %s",
            redact_log_text(answer_id, 160),
            redact_log_text(e, 240),
        )
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/final-answer/{answer_id}/archive/brainstorms/{topic_id}")
async def get_final_answer_archived_brainstorm(answer_id: str, topic_id: str):
    """
    Get full archived brainstorm content.
    
    Args:
        answer_id: Either "legacy" or session folder name
        topic_id: Brainstorm topic ID
    
    Returns:
        Brainstorm content and metadata
    """
    try:
        memory = _build_scoped_final_answer_memory(answer_id)
        brainstorm = await memory.get_archived_brainstorm(topic_id)
        if brainstorm is None:
            raise HTTPException(status_code=404, detail=f"Archived brainstorm {topic_id} not found")
        
        return brainstorm
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(
            "Failed to get archived brainstorm %s for %s: %s",
            redact_log_text(topic_id, 120),
            redact_log_text(answer_id, 160),
            redact_log_text(e, 240),
        )
        raise HTTPException(status_code=500, detail="Internal server error")


# ============================================================================
# PAPER CRITIQUE ENDPOINTS (Validator Critique Feature)
# ============================================================================


@router.post("/paper/{paper_id}/critique")
async def request_paper_critique(paper_id: str, request: CritiqueRequest = None):
    """
    Request a critique of a paper from the user's validator model.
    
    The paper is direct-injected into the validator model for an honest critique.
    If the paper exceeds the validator's context window, an error is returned.
    
    Validator config can be provided in request body (allows critiques without starting research),
    or falls back to the autonomous coordinator's stored config if research is running.
    
    Args:
        paper_id: The paper ID to critique
        request: Optional request body with custom_prompt and/or validator config
    
    Returns:
        The critique with ratings and feedback
    """
    try:
        metadata = await paper_library.get_metadata(paper_id)
        if not metadata:
            raise HTTPException(status_code=404, detail=f"Paper not found: {paper_id}")

        content = await paper_library.get_paper_content(paper_id)
        if not content:
            raise HTTPException(status_code=404, detail=f"Paper content not found: {paper_id}")

        paper_path = paper_library.get_paper_path(paper_id)
        base_dir = Path(paper_path).parent

        return await _generate_autonomous_paper_critique(
            paper_id=paper_id,
            paper_title=metadata.title,
            content=content,
            base_dir=base_dir,
            request=request,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "Failed to request paper critique for %s: %s",
            redact_log_text(paper_id, 120),
            redact_log_text(e, 240),
        )
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/paper/{paper_id}/critiques")
async def get_paper_critiques(paper_id: str):
    """
    Get all critiques for a paper.
    
    Args:
        paper_id: The paper ID
    
    Returns:
        List of critiques for the paper
    """
    try:
        metadata = await paper_library.get_metadata(paper_id)
        if not metadata:
            raise HTTPException(status_code=404, detail=f"Paper not found: {paper_id}")

        paper_path = paper_library.get_paper_path(paper_id)
        base_dir = Path(paper_path).parent

        return await _get_autonomous_paper_critiques_response(
            paper_id=paper_id,
            paper_title=metadata.title,
            base_dir=base_dir,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "Failed to get critiques for paper %s: %s",
            redact_log_text(paper_id, 120),
            redact_log_text(e, 240),
        )
        raise HTTPException(status_code=500, detail="Internal server error")


@router.delete("/paper/{paper_id}/critiques")
async def delete_paper_critiques(paper_id: str, confirm: bool = False):
    """
    Delete all critiques for a paper.
    
    Args:
        paper_id: The paper ID
        confirm: Must be True to confirm deletion
    
    Returns:
        Success status
    """
    from backend.shared.critique_memory import clear_critiques
    import os
    
    try:
        if not confirm:
            raise HTTPException(
                status_code=400,
                detail="Must confirm deletion with confirm=true"
            )
        
        # Verify paper exists
        metadata = await paper_library.get_metadata(paper_id)
        if not metadata:
            raise HTTPException(status_code=404, detail=f"Paper not found: {paper_id}")
        
        base_dir = Path(paper_library.get_paper_path(paper_id)).parent
        
        await clear_critiques("autonomous_paper", paper_id, base_dir)
        
        return {
            "success": True,
            "message": f"Critiques cleared for paper {paper_id}",
            "paper_id": paper_id
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "Failed to delete critiques for paper %s: %s",
            redact_log_text(paper_id, 120),
            redact_log_text(e, 240),
        )
        raise HTTPException(status_code=500, detail="Internal server error")


# ============================================================================
# STAGE 2 PAPER HISTORY CRITIQUE ENDPOINTS
# ============================================================================


@router.post("/paper-history/{session_id}/{paper_id}/critique")
async def request_history_paper_critique(
    session_id: str,
    paper_id: str,
    request: CritiqueRequest = None,
):
    """Request a validator critique for a Stage 2 history paper from a specific session."""
    try:
        paths = _resolve_history_session_paths(session_id)
        scoped_paper_library = _build_scoped_paper_library(paths)
        metadata = await _ensure_history_paper_is_visible(
            scoped_paper_library,
            session_id=session_id,
            paper_id=paper_id,
        )

        content = await scoped_paper_library.get_paper_content(paper_id)
        if not content:
            raise HTTPException(
                status_code=404,
                detail=f"Paper content not found: session={session_id}, paper={paper_id}"
            )

        return await _generate_autonomous_paper_critique(
            paper_id=paper_id,
            paper_title=metadata.title,
            content=content,
            base_dir=paths["papers_dir"],
            request=request,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "Failed to request history critique for %s/%s: %s",
            redact_log_text(session_id, 160),
            redact_log_text(paper_id, 120),
            redact_log_text(e, 240),
        )
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/paper-history/{session_id}/{paper_id}/critiques")
async def get_history_paper_critiques(session_id: str, paper_id: str):
    """Get all validator critiques for a Stage 2 history paper from a specific session."""
    try:
        paths = _resolve_history_session_paths(session_id)
        scoped_paper_library = _build_scoped_paper_library(paths)
        metadata = await _ensure_history_paper_is_visible(
            scoped_paper_library,
            session_id=session_id,
            paper_id=paper_id,
        )

        return await _get_autonomous_paper_critiques_response(
            paper_id=paper_id,
            paper_title=metadata.title,
            base_dir=paths["papers_dir"],
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "Failed to get history critiques for %s/%s: %s",
            redact_log_text(session_id, 160),
            redact_log_text(paper_id, 120),
            redact_log_text(e, 240),
        )
        raise HTTPException(status_code=500, detail="Internal server error")


# ============================================================================
# FINAL ANSWER CRITIQUE ENDPOINTS
# ============================================================================


@router.post("/final-answer-library/{answer_id}/critique")
async def request_final_answer_critique(answer_id: str, request: CritiqueRequest = None):
    """
    Request a critique of a final answer from the user's validator model.
    
    The final answer is direct-injected into the validator model for an honest critique.
    If the content exceeds the validator's context window, an error is returned.
    
    Validator config can be provided in request body (allows critiques without starting research),
    or falls back to the autonomous coordinator's stored config if research is running.
    
    Args:
        answer_id: The final answer ID to critique (either "legacy" or a session folder name)
        request: Optional request body with custom_prompt and/or validator config
    
    Returns:
        The critique with ratings and feedback
    """
    from backend.shared.critique_prompts import build_critique_prompt, DEFAULT_CRITIQUE_PROMPT
    from backend.shared.critique_memory import save_critique
    from backend.shared.models import PaperCritique, CritiqueRequest
    from backend.shared.api_client_manager import api_client_manager
    from backend.shared.utils import count_tokens
    import uuid
    from datetime import datetime
    
    try:
        # Get final answer content
        await final_answer_memory.initialize()
        final_answer = await final_answer_memory.get_final_answer_by_id(answer_id)
        
        if not final_answer:
            raise HTTPException(status_code=404, detail=f"Final answer not found: {answer_id}")
        
        content = final_answer.get("content", "")
        title = final_answer.get("title", "Final Answer")
        
        if not content:
            raise HTTPException(status_code=404, detail=f"Final answer content not found: {answer_id}")
        
        base_dir = _resolve_final_answer_dir(answer_id)
        
        # Try to get validator config from request body first (allows critiques without starting research)
        # Then fall back to autonomous coordinator's stored config
        validator_model = None
        validator_context_window = None
        validator_max_tokens = None
        validator_provider = None
        validator_openrouter_provider = None
        validator_openrouter_reasoning_effort = "auto"
        validator_supercharge_enabled = False
        validator_supercharge_acceptance_depth = DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH
        validator_temperature = None
        validator_max_call_seconds = None
        custom_prompt = None
        
        if request:
            custom_prompt = request.custom_prompt
            validator_supercharge_enabled = bool(request.validator_supercharge_enabled)
            validator_supercharge_acceptance_depth = request.validator_supercharge_acceptance_depth
            # Check if request provides validator config
            if request.validator_model:
                validator_model = request.validator_model
                validator_context_window = request.validator_context_window
                validator_max_tokens = request.validator_max_tokens
                validator_provider = request.validator_provider or "lm_studio"
                validator_openrouter_provider = request.validator_openrouter_provider
                validator_openrouter_reasoning_effort = request.validator_openrouter_reasoning_effort
                validator_temperature = request.validator_temperature
                validator_max_call_seconds = request.validator_max_call_seconds
        
        # If no validator config from request, try coordinator
        if not validator_model:
            coordinator_config = autonomous_coordinator.get_validator_config()
            if coordinator_config:
                validator_model = coordinator_config["validator_model"]
                validator_context_window = coordinator_config["validator_context_window"]
                validator_max_tokens = coordinator_config["validator_max_tokens"]
                validator_provider = coordinator_config["validator_provider"]
                validator_openrouter_provider = coordinator_config.get("validator_openrouter_provider")
                validator_openrouter_reasoning_effort = coordinator_config.get("validator_openrouter_reasoning_effort", "auto")
                validator_supercharge_enabled = bool(coordinator_config.get("validator_supercharge_enabled", False))
                validator_supercharge_acceptance_depth = (
                    coordinator_config.get("validator_supercharge_acceptance_depth") or DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH
                )
                validator_temperature = coordinator_config.get("validator_temperature")
                validator_max_call_seconds = coordinator_config.get("validator_max_call_seconds")
        
        # If still no config, error
        if not validator_model:
            raise HTTPException(
                status_code=400,
                detail="No validator model configured. Please configure a validator model in Autonomous Research Settings."
            )
        if int(validator_context_window or 0) <= 0 or int(validator_max_tokens or 0) <= 0:
            raise HTTPException(
                status_code=400,
                detail="Validator context window and max output tokens must be configured in Autonomous Research Settings."
            )
        
        # Build the critique prompt
        prompt_to_use = custom_prompt if custom_prompt else DEFAULT_CRITIQUE_PROMPT
        full_prompt = build_critique_prompt(content, title, prompt_to_use)
        
        # Count tokens in the prompt
        prompt_tokens = count_tokens(full_prompt)
        
        # Calculate available input tokens
        output_reserve = validator_max_tokens
        safety_margin = int(validator_context_window * 0.1)
        from backend.shared.token_calibration import token_calibration

        available_input = (
            token_calibration.adjusted_context_window(validator_context_window) - output_reserve - safety_margin
        )
        
        # Check if content fits in context window
        if prompt_tokens > available_input:
            excess_tokens = prompt_tokens - available_input
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Final answer is too long for the validator's context window. "
                    f"The content requires {prompt_tokens:,} tokens, but the validator can only accept {available_input:,} tokens "
                    f"(context window: {validator_context_window:,}, output reserve: {output_reserve:,}, safety margin: {safety_margin:,}). "
                    f"The content exceeds the limit by {excess_tokens:,} tokens. "
                    f"A complete and honest review requires direct context injection - please select a validator with a larger context window."
                )
            )
        
        # Configure the paper_critic role with the validator settings BEFORE making the API call
        # This ensures routing goes to the correct provider (OpenRouter vs LM Studio)
        from backend.shared.models import ModelConfig
        
        api_client_manager.configure_role(
            "paper_critic",
            ModelConfig(
                provider=validator_provider,
                model_id=validator_model,
                openrouter_model_id=validator_model if validator_provider == "openrouter" else None,
                openrouter_provider=validator_openrouter_provider,
                openrouter_reasoning_effort=validator_openrouter_reasoning_effort,
                lm_studio_fallback_id=None,  # No fallback for direct critique calls
                context_window=validator_context_window,
                max_output_tokens=validator_max_tokens,
                supercharge_enabled=validator_supercharge_enabled,
                supercharge_acceptance_depth=validator_supercharge_acceptance_depth,
                temperature=validator_temperature,
                max_call_seconds=validator_max_call_seconds,
            )
        )
        
        # Make the API call
        logger.info(
            "Requesting critique for final answer %s from validator model %s",
            redact_log_text(answer_id, 160),
            redact_log_text(validator_model, 160),
        )
        
        from backend.shared.critique_prompts import (
            critique_contract_failure_detail,
            generate_validated_paper_critique,
        )
        from backend.shared.model_output_contract import ModelOutputContractError

        try:
            critique_data = await generate_validated_paper_critique(
                prompt=full_prompt,
                task_id=f"final_answer_critique_{answer_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                model=validator_model,
                context_window=validator_context_window,
                max_output_tokens=validator_max_tokens,
            )
        except ModelOutputContractError as exc:
            raise HTTPException(status_code=502, detail=critique_contract_failure_detail(exc)) from exc

        # Create critique object with correct field names
        critique = PaperCritique(
            critique_id=str(uuid.uuid4()),
            model_id=validator_model,
            provider=validator_provider,
            host_provider=validator_openrouter_provider,
            date=datetime.now(),
            prompt_used=prompt_to_use,
            critique_source="user_request",
            novelty_rating=critique_data.get("novelty_rating", 0),
            novelty_feedback=critique_data.get("novelty_feedback", ""),
            correctness_rating=critique_data.get("correctness_rating", 0),
            correctness_feedback=critique_data.get("correctness_feedback", ""),
            impact_rating=critique_data.get("impact_rating", 0),
            impact_feedback=critique_data.get("impact_feedback", ""),
            full_critique=critique_data.get("full_critique", "")
        )
        
        # Save the critique with session-aware path
        saved_critique = await save_critique("final_answer", critique, answer_id, base_dir)
        
        return {
            "success": True,
            "critique": saved_critique.model_dump(),
            "answer_id": answer_id,
            "title": title
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "Failed to request final answer critique for %s: %s",
            redact_log_text(answer_id, 160),
            redact_log_text(e, 240),
        )
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/final-answer-library/{answer_id}/critiques")
async def get_final_answer_critiques(answer_id: str):
    """
    Get all critiques for a final answer.
    
    Args:
        answer_id: The final answer ID (either "legacy" or a session folder name)
    
    Returns:
        List of critiques for the final answer
    """
    from backend.shared.critique_memory import get_critiques
    
    try:
        # Verify final answer exists
        await final_answer_memory.initialize()
        final_answer = await final_answer_memory.get_final_answer_by_id(answer_id)
        
        if not final_answer:
            raise HTTPException(status_code=404, detail=f"Final answer not found: {answer_id}")
        
        base_dir = _resolve_final_answer_dir(answer_id)
        
        title = final_answer.get("title", "Final Answer")
        critiques = await get_critiques("final_answer", answer_id, base_dir)
        
        return {
            "success": True,
            "answer_id": answer_id,
            "title": title,
            "critiques": [c.model_dump() for c in critiques],
            "count": len(critiques)
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "Failed to get critiques for final answer %s: %s",
            redact_log_text(answer_id, 160),
            redact_log_text(e, 240),
        )
        raise HTTPException(status_code=500, detail="Internal server error")


@router.delete("/final-answer-library/{answer_id}/critiques")
async def delete_final_answer_critiques(answer_id: str, confirm: bool = False):
    """
    Delete all critiques for a final answer.
    
    Args:
        answer_id: The final answer ID (either "legacy" or a session folder name)
        confirm: Must be True to confirm deletion
    
    Returns:
        Success status
    """
    from backend.shared.critique_memory import clear_critiques
    
    try:
        if not confirm:
            raise HTTPException(
                status_code=400,
                detail="Must confirm deletion with confirm=true"
            )
        
        # Verify final answer exists
        await final_answer_memory.initialize()
        final_answer = await final_answer_memory.get_final_answer_by_id(answer_id)
        
        if not final_answer:
            raise HTTPException(status_code=404, detail=f"Final answer not found: {answer_id}")
        
        base_dir = _resolve_final_answer_dir(answer_id)
        
        await clear_critiques("final_answer", answer_id, base_dir)
        
        return {
            "success": True,
            "message": f"Critiques cleared for final answer {answer_id}",
            "answer_id": answer_id
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "Failed to delete critiques for final answer %s: %s",
            redact_log_text(answer_id, 160),
            redact_log_text(e, 240),
        )
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/default-critique-prompt")
async def get_default_critique_prompt():
    """
    Get the default critique prompt text.
    
    Returns:
        The default critique prompt that can be customized by users.
    """
    from backend.shared.critique_prompts import DEFAULT_CRITIQUE_PROMPT
    
    return {
        "success": True,
        "prompt": DEFAULT_CRITIQUE_PROMPT
    }


# ============================================================================
# API CALL LOGGING ENDPOINTS
# ============================================================================

@router.get("/api-logs")
async def get_autonomous_api_logs(limit: int = 100, workflow: Optional[str] = None):
    """
    Get autonomous research API call logs.
    
    Args:
        limit: Maximum number of log entries to return (default 100)
        
    Returns:
        Dict with logs and statistics
    """
    try:
        safe_limit = max(1, min(limit, 100))
        workflow_filter = _normalize_api_log_workflow_filter(workflow)
        combined = await _get_combined_api_logs(
            limit=safe_limit,
            workflow=workflow_filter,
            include_full=False,
        )
        
        return {
            "success": True,
            "logs": [_summarize_api_log_entry(log) for log in combined["logs"]],
            "stats": combined["stats"],
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get autonomous API logs: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/api-logs/detail/{log_key}")
async def get_autonomous_api_log_detail(log_key: str, workflow: Optional[str] = None):
    """Get one full API log entry by key for explicit user inspection/copy."""
    try:
        if not log_key or len(log_key) > 128:
            raise HTTPException(status_code=400, detail="Invalid API log key")

        workflow_filter = _normalize_api_log_workflow_filter(workflow)
        combined = await _get_combined_api_logs(limit=1000, workflow=workflow_filter)
        for log in combined["logs"]:
            if _get_api_log_key(log) == log_key:
                return {
                    "success": True,
                    "log": {
                        **log,
                        "log_key": log_key,
                        "prompt_size": int(
                            log.get("prompt_size")
                            or len(str(log.get("prompt_full") or ""))
                        ),
                        "response_size": int(
                            log.get("response_size")
                            or len(str(log.get("response_full") or ""))
                        ),
                    },
                }

        raise HTTPException(status_code=404, detail="API log entry not found")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get autonomous API log detail: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/api-logs/clear")
async def clear_autonomous_api_logs(workflow: Optional[str] = None):
    """
    Clear all autonomous API logs.
    
    Returns:
        Success status
    """
    try:
        workflow_filter = _normalize_api_log_workflow_filter(workflow)
        await autonomous_api_logger.clear_logs(workflow=workflow_filter)
        await boost_logger.clear_logs(workflow=workflow_filter)
        
        return {
            "success": True,
            "message": "Combined API logs cleared successfully"
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to clear autonomous API logs: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/api-logs/stats")
async def get_autonomous_api_stats(workflow: Optional[str] = None):
    """
    Get statistics about autonomous API calls.
    
    Returns:
        Statistics dict (total calls, by phase, by model, success rate, etc.)
    """
    try:
        workflow_filter = _normalize_api_log_workflow_filter(workflow)
        combined = await _get_combined_api_logs(
            limit=1000,
            workflow=workflow_filter,
            include_full=False,
        )
        
        return {
            "success": True,
            "stats": combined["stats"]
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get autonomous API stats: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")