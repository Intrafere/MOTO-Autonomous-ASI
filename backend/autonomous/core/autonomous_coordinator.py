"""
Autonomous Coordinator - Main orchestrator for autonomous research mode.
Manages the Tier 1 -> Tier 2 -> Tier 3 autonomous workflow.
"""
import asyncio
import hashlib
import json
import logging
import os
import re
from typing import Optional, Dict, Any, List, Callable, Tuple
from datetime import datetime
from pathlib import Path

import aiofiles

from backend.shared.config import rag_config, system_config
from backend.shared.models import (
    DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH,
    AutonomousTerminalEvent,
    AutonomousResearchState,
    BrainstormMetadata,
    ProofAttemptFeedback,
    ProofAttemptResult,
    ProofCandidate,
    ProofStageResult,
    ProofRoleConfigSnapshot,
    ProofCompetitionConfig,
    ProofRoleRuntimeConfig,
    ProofRuntimeConfigSnapshot,
    TopicSelectionSubmission,
    SubmitterConfig,
    WorkflowTask,
    ModelConfig
)
from backend.shared.api_client_manager import RetryableProviderError, api_client_manager
from backend.shared.openrouter_client import FreeModelExhaustedError
from backend.shared.free_model_manager import free_model_manager
from backend.shared.token_tracker import token_tracker
from backend.shared.response_extraction import extract_message_text
from backend.shared.log_redaction import redact_log_text
from backend.shared.path_safety import resolve_path_within_root, validate_single_path_component
from backend.shared.context_overflow import (
    CONTEXT_OVERFLOW_RESOLUTION,
    CONTEXT_OVERFLOW_STOP_MESSAGE,
    CONTEXT_OVERFLOW_STOP_REASON,
    context_overflow_model_payload,
    context_overflow_token_payload,
)
from backend.shared.provider_pause import (
    is_provider_credit_pause_error,
    mark_provider_paused,
    wait_for_provider_resume,
)
from backend.shared.lean4_client import (
    LEAN_WORKSPACE_REPAIR_REQUIRED_REASON,
    LEAN_WORKSPACE_REPAIR_TITLE,
    LeanWorkspaceRepairRequiredError,
)
from backend.shared.provider_errors import ProviderContextLengthError, ProviderRepairRequiredError
from backend.shared.provider_route_identity import (
    is_model_provider,
    merge_route_identity,
    route_identity_fields,
    route_identity_from_error,
    with_route_identity,
)

# Memory managers
from backend.autonomous.memory.brainstorm_memory import brainstorm_memory
from backend.autonomous.memory.paper_library import paper_library
from backend.autonomous.memory.research_metadata import research_metadata
from backend.autonomous.memory.autonomous_rejection_logs import autonomous_rejection_logs
from backend.autonomous.memory.session_manager import session_manager
from backend.autonomous.memory.autonomous_api_logger import autonomous_api_logger
from backend.autonomous.memory.proof_database import proof_database

# RAG manager
from backend.autonomous.core.autonomous_rag_manager import autonomous_rag_manager

# Agents
from backend.autonomous.agents.topic_selector import TopicSelectorAgent
from backend.autonomous.agents.topic_validator import TopicValidatorAgent
from backend.autonomous.agents.completion_reviewer import CompletionReviewerAgent
from backend.autonomous.agents.reference_selector import ReferenceSelectorAgent
from backend.autonomous.agents.paper_title_selector import PaperTitleSelectorAgent
from backend.autonomous.agents.output_contract import (
    ContractFailurePacer,
    json_object,
    optional_text,
    parse_contract_reply,
    parse_with_contract_retry,
    report_model_output_contract_failure,
    require_bool,
    require_choice,
    require_string_list,
    require_text,
    response_text,
)
from backend.shared.model_output_contract import (
    ModelOutputContractError,
    report_model_output_normalizations,
)
from backend.autonomous.prompts.proof_prompts import (
    PROOF_FRAMING_CONTEXT,
    build_proof_framing_gate_prompt,
)
from backend.autonomous.agents.proof_pruning_agent import proof_run_role_suffix
from backend.autonomous.core.proof_verification_stage import (
    AUTONOMOUS_WORKFLOW_PROOF_OWNER,
    ProofVerificationProviderPause,
    ProofVerificationStage,
)
from backend.autonomous.core.proof_pruning_coordinator import ProofPruningCoordinator
from backend.autonomous.core.proof_round_driver import (
    ROUND_MEMORY_MAX_ENTRIES,
    AutomaticMultiRoundPolicy,
    OneRoundPolicy,
    ProofRoundDriver,
    normalize_round_memory,
    round_memory_entry,
)
from backend.shared.proof_search.assistant_coordinator import (
    assistant_proof_search_coordinator,
)
from backend.shared.proof_search.search_service import proof_search_service
from backend.shared.wolfram_tool import WOLFRAM_USE_RESEARCH

# Validation
from backend.autonomous.validation.paper_redundancy_checker import PaperRedundancyChecker

# Tier 3: Final Answer Agents
from backend.autonomous.agents.final_answer.certainty_assessor import CertaintyAssessor
from backend.autonomous.agents.final_answer.answer_format_selector import AnswerFormatSelector
from backend.autonomous.agents.final_answer.volume_organizer import VolumeOrganizer
from backend.autonomous.memory.final_answer_memory import final_answer_memory
from backend.autonomous.memory.paper_model_tracker import PaperModelTracker

# Part 1 Aggregator Integration
from backend.aggregator.core.coordinator import Coordinator as AggregatorCoordinator
from backend.aggregator.memory.shared_training import shared_training_memory

# Part 2 Compiler Integration
from backend.compiler.core.compiler_coordinator import CompilerCoordinator
from backend.compiler.memory.paper_memory import paper_memory as compiler_paper_memory
from backend.compiler.memory.outline_memory import outline_memory

# RAG manager for document loading
from backend.aggregator.core.rag_manager import rag_manager

logger = logging.getLogger(__name__)

MAX_RUNTIME_STOP_REASON = "max_runtime_reached"
DIRECT_ANSWER_COMPLETE_STOP_REASON = "direct_answer_complete"
DIRECT_ANSWER_FAILED_STOP_REASON = "direct_answer_failed"
# Unexpected errors that used to end a run without saying why. Both keep the
# saved checkpoint, so Start (or opt-in auto-resume at boot) continues the run.
INTERNAL_ERROR_STOP_REASON = "internal_error"
PROOF_STAGE_ERROR_STOP_REASON = "proof_stage_error"
# Why a direct answer was written; stored with the answer.
DIRECT_ANSWER_REASON_EXPLORATION_COMPLETE = "exploration_complete"
DIRECT_ANSWER_REASON_TIME_LIMIT = "time_limit"
DIRECT_ANSWER_REASON_FINISH_REQUESTED = "finish_requested"
_DIRECT_ANSWER_ASSEMBLY_MARGIN = 200
_DIRECT_ANSWER_MIN_TOPIC_TOKENS = 1000
_DIRECT_ANSWER_MAX_CHARS = 2_000_000

PROOF_FRAMING_GATE_ROLE_ID = "autonomous_proof_framing_gate"
PROOF_FRAMING_UNRESOLVED_MESSAGE = (
    "The proof framing decision could not be read after one retry, so proof framing "
    "is on for this run; the decision is asked again if the run resumes."
)
_PROOF_FRAMING_SHAPE = """{
  "is_proof_amenable": true | false,
  "reasoning": "string"
}"""

CONTINUATION_ROLE_ID = "autonomous_topic_selector"
_CONTINUATION_SHAPE = """{
  "decision": "write_another_paper | move_on",
  "reasoning": "string"
}"""

_BRAINSTORM_REFERENCE_ROLE_ID = "autonomous_reference_selector"


def _parse_proof_framing_decision(data: Any, *, role: str) -> tuple[bool, str]:
    """Strictly read the gate decision; a non-boolean is a contract failure."""
    data = json_object(data, role=role)
    return require_bool(data, "is_proof_amenable", role=role), optional_text(
        data, "reasoning", role=role
    )


def _parse_continuation_decision(data: Any, *, role: str) -> Dict[str, str]:
    data = json_object(data, role=role)
    return {
        "decision": require_choice(
            data, "decision", ("write_another_paper", "move_on"), role=role
        ),
        "reasoning": require_text(data, "reasoning", role=role),
    }


def _parse_brainstorm_reference_selection(data: Any, *, role: str) -> List[str]:
    data = json_object(data, role=role)
    selected = require_string_list(data, "selected_brainstorms", role=role)
    optional_text(data, "reasoning", role=role)
    return selected


def _format_runtime_limit(seconds: int) -> str:
    """Render a runtime limit the way a person would say it (for example 1h 30m)."""
    parts = []
    for size, unit in ((86400, "d"), (3600, "h"), (60, "m"), (1, "s")):
        count, seconds = divmod(seconds, size)
        if count:
            parts.append(f"{count}{unit}")
    return " ".join(parts) or "0s"


def _proof_recovery_config_fingerprint(config: Dict[str, Any]) -> str:
    """Return a stable identity for every proof-route setting that changes recovery."""
    return hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _supercharge_depth_fingerprint(enabled: bool, depth: int) -> Dict[str, Any]:
    """The Acceptance Depth fingerprint entry, empty when it changes nothing saved fingerprints knew."""
    if enabled and depth != DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH:
        return {"supercharge_acceptance_depth": depth}
    return {}


def _merge_route_fields(payload: Dict[str, Any], fields: Dict[str, Any]) -> Dict[str, Any]:
    """Fill missing route identity keys without overriding producer-supplied values.

    ``configured_host_provider`` keeps ``""`` (OpenRouter auto routing) distinct
    from an absent or ``None`` host, so only those are filled.
    """
    merged = merge_route_identity(payload, fields)
    host = fields.get("configured_host_provider")
    if host is not None and merged.get("configured_host_provider") is None:
        merged["configured_host_provider"] = host
    return merged


def _terminal_route_identity(details: Dict[str, Any]) -> Dict[str, str]:
    """Compose Autonomous route identity from a terminal payload's model-route keys.

    Only payloads naming a role and a model provider qualify, so workflow-loop
    terminals never gain a fabricated model or host. Composed host fields from a
    child payload are mapped back to raw inputs so the upstream host survives.
    """
    role_id = str(details.get("role_id") or "")
    provider = str(details.get("effective_provider") or details.get("provider") or "")
    if details.get("route_identity") or not role_id or not is_model_provider(provider):
        return {}
    host_routing = str(details.get("host_routing") or "")
    configured_host = details.get("configured_host_provider")
    effective_host = str(details.get("effective_host_provider") or "")
    upstream_host = str(details.get("upstream_host_provider") or "")
    if not upstream_host and effective_host and (
        host_routing in ("auto", "auto_fallback")
        or (configured_host and effective_host != configured_host)
    ):
        upstream_host = effective_host
    auto_fallback_from = str(details.get("auto_fallback_from_host") or "")
    if host_routing == "auto_fallback" and not auto_fallback_from:
        auto_fallback_from = str(configured_host or "")
    return route_identity_fields(
        workflow_mode="autonomous",
        role_id=role_id,
        model_role_id=details.get("model_role_id") or "",
        model=details.get("effective_model") or details.get("model") or "",
        provider=provider,
        provider_label_text=details.get("provider_label") or "",
        route_kind=details.get("route_kind") or "",
        task_id=details.get("task_id") or "",
        configured_model=details.get("configured_model") or "",
        configured_provider=details.get("configured_provider") or "",
        configured_host_provider=None if configured_host is None else str(configured_host),
        upstream_host_provider=upstream_host,
        auto_fallback_from_host=auto_fallback_from,
        provider_request_id=details.get("provider_request_id") or "",
    )


_PARENT_PHASE_SHUTDOWN_TIMEOUT_SECONDS = 60 * 60
_WORKFLOW_PHASE_UNSET = object()
_BRAINSTORM_ACCEPTANCE_HARD_LIMIT = 30
_BRAINSTORM_MIN_ACCEPTANCES_BEFORE_HANDOFF = 7
_AUTOMATIC_PROOF_NOVELTY_ROLE_IDS = (
    "autonomous_proof_novelty",
    "autonomous_proof_novelty_brainstorm",
    "autonomous_proof_novelty_paper",
)
_AUTOMATIC_PROOF_LIST_VALIDATOR_ROLE_IDS = (
    "autonomous_proof_candidate_list_validator_brainstorm",
    "autonomous_proof_candidate_list_validator_paper",
)
_COMPILER_SECTION_PHASES = {"body", "conclusion", "introduction", "abstract"}

_TIER2_RESUME_PHASES = {
    "outline",
    "body",
    "conclusion",
    "introduction",
    "abstract",
    "pre_paper_compilation",
    "brainstorm_proof_verification",
    "paper_proof_verification",
    "paper_title_exploration",
    # A paper finished; the write-another-or-move-on decision comes next.
    "brainstorm_continuation",
}


def _brainstorm_rejection_handoff_allowed(
    consecutive_rejections: int,
    acceptance_count: int,
) -> bool:
    return (
        consecutive_rejections >= 10
        and acceptance_count >= _BRAINSTORM_MIN_ACCEPTANCES_BEFORE_HANDOFF
    )
_TIER1_RESUME_PHASES = {
    "topic_exploration",
    # A topic was chosen; its pre-brainstorm reference selection comes next.
    "reference_selection",
}

class AutonomousCoordinator:
    """
    Main orchestrator for autonomous research mode.
    Manages topic selection, brainstorm aggregation, and paper compilation.
    """
    
    def __init__(self):
        # State
        self._running = False
        self._state = AutonomousResearchState()
        self._stop_event = asyncio.Event()
        self._main_task: Optional[asyncio.Task] = None
        self.top_level_terminal_callback: Optional[Callable[[], Any]] = None
        # Set by the 24/7 Director while it owns the run: awaited at each topic-cycle
        # boundary; returns None to keep going, or {"reason", "message", "payload"}
        # to end this episode's run with that terminal event.
        self.director_boundary_callback: Optional[Callable[[], Any]] = None
        self._stop_broadcast_sent = False
        self._terminal_event: Optional[AutonomousTerminalEvent] = None
        self._run_id: str = ""
        self._lifecycle_generation: int = 0
        self.solution_path_manager = None
        self._ownership_handoff_active = False
        # Optional user-set maximum runtime for the current Start (None = no limit).
        self.runtime_limit_stop_callback: Optional[Callable[[], Any]] = None
        self._runtime_limit_task: Optional[asyncio.Task] = None
        self._runtime_limit: Optional[Dict[str, Any]] = None
        # Optional direct answer: one model call that answers the user's question
        # when the exploration ends on its own, at its time limit, or on request.
        self.direct_answer_finish_callback: Optional[Callable[[str], Any]] = None
        self._direct_answer_enabled = False
        self._direct_answer_writing = False
        # Why the direct answer now being prepared or written was asked for (empty otherwise).
        self._direct_answer_reason = ""
        self._direct_answer_baseline_topics: set = set()
        self._direct_answer_sequence = 0
        self._api_log_callback: Optional[Callable[..., Any]] = None

        # Configuration (set during initialize)
        self._user_research_prompt: str = ""
        self._submitter_configs: List[SubmitterConfig] = []  # Per-submitter configs for brainstorm aggregation
        self._validator_model: str = ""
        self._validator_context: int = 0
        self._validator_max_tokens: int = 0
        self._validator_provider: str = "lm_studio"
        self._validator_openrouter_provider: Optional[str] = None
        self._validator_openrouter_reasoning_effort: str = "auto"
        self._validator_lm_studio_fallback: Optional[str] = None
        self._validator_supercharge_enabled: bool = False
        self._validator_supercharge_acceptance_depth: int = DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH
        self._validator_temperature: Optional[float] = None
        self._validator_max_call_seconds: Optional[int] = None
        
        # Compiler models (separate from aggregator submitters)
        self._writer_model: str = ""
        self._high_param_model: str = ""
        self._writer_context: int = 0
        self._high_param_context: int = 0
        self._writer_max_tokens: int = 0
        self._high_param_max_tokens: int = 0
        self._writer_provider: str = "lm_studio"
        self._writer_openrouter_provider: Optional[str] = None
        self._writer_openrouter_reasoning_effort: str = "auto"
        self._writer_lm_studio_fallback: Optional[str] = None
        self._writer_supercharge_enabled: bool = False
        self._writer_supercharge_acceptance_depth: int = DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH
        self._writer_temperature: Optional[float] = None
        self._writer_max_call_seconds: Optional[int] = None
        self._high_param_provider: str = "lm_studio"
        self._high_param_openrouter_provider: Optional[str] = None
        self._high_param_openrouter_reasoning_effort: str = "auto"
        self._high_param_lm_studio_fallback: Optional[str] = None
        self._high_param_supercharge_enabled: bool = False
        self._high_param_supercharge_acceptance_depth: int = DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH
        self._high_param_temperature: Optional[float] = None
        self._high_param_max_call_seconds: Optional[int] = None
        self._critique_submitter_model: str = ""
        self._critique_submitter_context: int = 0
        self._critique_submitter_max_tokens: int = 0
        self._critique_submitter_provider: str = "lm_studio"
        self._critique_submitter_openrouter_provider: Optional[str] = None
        self._critique_submitter_openrouter_reasoning_effort: str = "auto"
        self._critique_submitter_lm_studio_fallback: Optional[str] = None
        self._critique_submitter_supercharge_enabled: bool = False
        self._critique_submitter_supercharge_acceptance_depth: int = DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH
        self._critique_submitter_temperature: Optional[float] = None
        self._critique_submitter_max_call_seconds: Optional[int] = None
        self._assistant_provider: str = "lm_studio"
        self._assistant_model: str = ""
        self._assistant_openrouter_provider: Optional[str] = None
        self._assistant_openrouter_reasoning_effort: str = "auto"
        self._assistant_lm_studio_fallback: Optional[str] = None
        self._assistant_context: int = 0
        self._assistant_max_tokens: int = 0
        self._assistant_supercharge_enabled: bool = False
        self._assistant_supercharge_acceptance_depth: int = DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH
        self._assistant_temperature: Optional[float] = None
        self._assistant_max_call_seconds: Optional[int] = None
        
        # Agents (initialized during setup)
        self._topic_selector: Optional[TopicSelectorAgent] = None
        self._topic_validator: Optional[TopicValidatorAgent] = None
        self._completion_reviewer: Optional[CompletionReviewerAgent] = None
        self._reference_selector: Optional[ReferenceSelectorAgent] = None
        self._title_selector: Optional[PaperTitleSelectorAgent] = None
        self._redundancy_checker: Optional[PaperRedundancyChecker] = None
        
        # Tier 3: Final Answer Agents
        self._certainty_assessor: Optional[CertaintyAssessor] = None
        self._format_selector: Optional[AnswerFormatSelector] = None
        self._volume_organizer: Optional[VolumeOrganizer] = None
        
        # Part 1 & 2 Integration
        self._brainstorm_aggregator: Optional[AggregatorCoordinator] = None
        self._paper_compiler: Optional[CompilerCoordinator] = None
        self._active_child_aggregators: List[AggregatorCoordinator] = []
        
        # Callbacks
        self._broadcast_callback: Optional[Callable] = None
        
        # Workflow tracking
        self._current_topic_id: Optional[str] = None
        self._current_paper_id: Optional[str] = None
        self._current_paper_title: Optional[str] = None
        self._current_reference_papers: List[str] = []  # Reference papers for current topic cycle
        self._current_reference_brainstorms: List[str] = []  # Reference brainstorms for proof-only cycles
        self._acceptance_count: int = 0
        # Session-wide real Tier 1 acceptances; unlike _acceptance_count this
        # never resets when topic ownership advances.
        self._solution_path_acceptance_count: int = 0
        self._rejection_count: int = 0
        self._cleanup_removals: int = 0  # Track actual cleanup/pruning removals from aggregator
        self._consecutive_rejections: int = 0
        self._exhaustion_signals: int = 0
        self._papers_completed_count: int = 0
        self._last_redundancy_check_at: int = 0
        self._last_completion_review_at: int = 0  # Acceptance count at last completion review
        self._manual_paper_writing_triggered: bool = False
        self._manual_paper_writing_task: Optional[asyncio.Task] = None
        self._brainstorm_start_stop_lock = asyncio.Lock()
        self._brainstorm_hard_limit_triggered: bool = False
        self._last_exhaustion_signals: List[Tuple[int, str, str]] = []
        self._resume_paper_phase: Optional[str] = None  # Saved phase for resume (body/conclusion/intro/abstract)
        self._brainstorm_missing_during_paper: bool = False
        
        # Brainstorm multi-paper continuation tracking
        self._brainstorm_paper_count: int = 0  # Papers written from current brainstorm (max 3)
        self._current_brainstorm_paper_ids: List[str] = []  # Paper IDs from current brainstorm cycle
        self._last_completed_paper_id: Optional[str] = None  # Persists after _current_paper_id is cleared
        self._base_user_research_prompt: str = ""
        self._proof_framing_active: bool = False
        self._proof_framing_context: str = ""
        self._proof_framing_reasoning: str = ""
        # True when the framing gate's reply could not be read: framing defaulted
        # on (rule 7f) and a resumed run asks the gate again.
        self._proof_framing_unresolved: bool = False
        self._proof_framing_gate_pending: bool = False
        self._proof_verification_stage = ProofVerificationStage()
        self._proof_pruning_coordinator: Optional[ProofPruningCoordinator] = None
        
        # Tier 3 Final Answer tracking
        self._last_tier3_check_at: int = 0  # Paper count at last Tier 3 check
        self._tier3_active: bool = False  # Is Tier 3 final answer generation active
        # The user forced the current Tier 3, so it resumes even with automatic Tier 3 off
        self._tier3_forced: bool = False
        self._tier3_enabled: bool = False  # User setting: allow automatic Tier 3 triggering (default OFF)
        self._creativity_emphasis_boost_enabled: bool = False
        self._allow_mathematical_proofs: bool = True
        self._allow_research_papers: bool = True
        self._proof_competition = ProofCompetitionConfig()
        # Optional model that chooses which proofs to attempt; None: Rigor & Proofs chooses.
        self._proof_selection: Optional[ProofRoleRuntimeConfig] = None
        self._force_tier3_after_paper: bool = False  # Force Tier 3 after current paper completes
        self._force_tier3_immediate: bool = False  # Force Tier 3 immediately (skip incomplete work)
        
        # Per-paper model tracking (tracks API calls for current paper being built)
        self._current_paper_tracker: Optional[PaperModelTracker] = None
        
        # Workflow task tracking (for WorkflowPanel)
        self.workflow_tasks: List['WorkflowTask'] = []
        self.completed_task_ids: set = set()
        self.current_task_sequence: int = 0
        self.current_task_id: Optional[str] = None
    
    def set_broadcast_callback(self, callback: Callable) -> None:
        """Set callback for broadcasting WebSocket events."""
        self._broadcast_callback = callback
    
    async def _broadcast(self, event: str, data: Dict[str, Any] = None) -> None:
        """Broadcast an event through WebSocket."""
        if self._broadcast_callback:
            # broadcast_event expects (event_type, data) as separate arguments
            payload = dict(data or {})
            payload.setdefault("activity_workflow", "autonomous")
            payload.setdefault(
                "run_id",
                self._run_id or getattr(session_manager, "session_id", "") or "",
            )
            payload.setdefault("lifecycle_generation", self._lifecycle_generation)
            payload.setdefault("phase", str(self._state.current_tier or ""))
            await self._broadcast_callback(event, payload)

    def _build_terminal_event(
        self,
        *,
        reason: str,
        message: str,
        payload: Optional[Dict[str, Any]] = None,
    ) -> AutonomousTerminalEvent:
        details = dict(payload or {})
        child_mode = str(details.get("workflow_mode") or "").strip().lower()
        if child_mode and child_mode != "autonomous":
            # A child Aggregator/Compiler payload may name its own workflow surface;
            # the terminal event is always Autonomous-owned, so its identity is
            # recomposed for this run instead of copied.
            details.pop("workflow_mode", None)
            child_identity = str(details.pop("route_identity", "") or "").strip()
            if child_identity and message.startswith(child_identity):
                message = message[len(child_identity):].lstrip()
        if reason != CONTEXT_OVERFLOW_STOP_REASON:
            # Overflow terminals keep their dedicated route-identity contract.
            details = _merge_route_fields(details, _terminal_route_identity(details))
            message = with_route_identity(message, details)
        run_id = self._run_id or getattr(session_manager, "session_id", "") or "legacy"
        event_seed = (
            f"{run_id}:{self._lifecycle_generation}:{reason}:"
            f"{self._state.current_tier}:{self._current_topic_id}:{self._current_paper_id}"
        )
        accepted_fields = set(AutonomousTerminalEvent.model_fields)
        canonical_fields = {
            "terminal_event_id",
            "run_id",
            "lifecycle_generation",
            "reason",
            "message",
            "current_tier",
            "current_topic_id",
            "current_paper_id",
        }
        model_details = {
            key: value
            for key, value in details.items()
            if (
                key in accepted_fields
                and key not in canonical_fields
                and value is not None
            )
        }
        return AutonomousTerminalEvent(
            **model_details,
            terminal_event_id=hashlib.sha256(event_seed.encode("utf-8")).hexdigest()[:24],
            run_id=run_id,
            lifecycle_generation=self._lifecycle_generation,
            reason=reason,
            message=message,
            current_tier=self._state.current_tier,
            current_topic_id=self._current_topic_id,
            current_paper_id=self._current_paper_id,
        )

    def _mark_context_overflow_stop(self, payload: Optional[Dict[str, Any]] = None) -> None:
        """Remember that the next stopped event should explain the fatal overflow."""
        details = dict(payload or {})
        details["fatal"] = True
        details.setdefault("notification_kind", "model_error")
        details.setdefault(
            "terminal_guidance",
            str(details.get("resolution") or CONTEXT_OVERFLOW_RESOLUTION),
        )
        self._mark_terminal_stop(
            reason=CONTEXT_OVERFLOW_STOP_REASON,
            message=CONTEXT_OVERFLOW_STOP_MESSAGE,
            payload=details,
        )

    def _mark_context_overflow_error_stop(self, error: ProviderContextLengthError) -> None:
        """Explain a mandatory-context overflow that ended the research loop."""
        role_id = error.route.role_id
        config = api_client_manager.get_role_config(role_id) if role_id else None
        self._mark_context_overflow_stop({
            "role_id": role_id or None,
            **context_overflow_model_payload(config, route=error.route),
            **context_overflow_token_payload(error, config=config),
            "error_detail": redact_log_text(error, 1000),
        })

    def _mark_lean_workspace_repair_stop(self, payload: Optional[Dict[str, Any]] = None) -> None:
        """Explain that Lean must be repaired; Start resumes the saved proof checkpoint."""
        details = dict(payload or {})
        details["fatal"] = True
        details["recoverable"] = True
        details.setdefault("notification_kind", "model_error")
        details.setdefault("resolution", details.get("terminal_guidance"))
        # Child Aggregator/Compiler payloads compose their own "stopped" message;
        # the terminal event names the underlying problem once.
        problem = str(details.get("problem") or details.get("message") or "").strip()
        self._mark_terminal_stop(
            reason=LEAN_WORKSPACE_REPAIR_REQUIRED_REASON,
            message=(
                "Autonomous research stopped because Lean 4 cannot check proofs. "
                f"{problem}"
            ).strip(),
            payload=details,
        )

    def _mark_terminal_stop(
        self,
        *,
        reason: str,
        message: str,
        payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Set one canonical terminal event for the active lifecycle."""
        self._terminal_event = self._build_terminal_event(
            reason=reason,
            message=message,
            payload=payload,
        )

    def _mark_internal_error_stop(self, error: BaseException) -> None:
        """Name an unexpected error that ended the run, unless a cause is already set.

        Only the exception type is shown; its text may name local paths. An error
        raised while a requested stop or an ownership handoff tears the run down is
        not an unexpected stop.
        """
        if (
            self._terminal_event is not None
            or self._stop_event.is_set()
            or self._ownership_handoff_active
        ):
            return
        self._mark_terminal_stop(
            reason=INTERNAL_ERROR_STOP_REASON,
            message=(
                "Autonomous research stopped because of an unexpected error "
                f"({type(error).__name__}). Progress is saved."
            ),
            payload={
                "title": "Unexpected error",
                "recoverable": True,
                "fatal": False,
                "error_detail": type(error).__name__,
                "terminal_guidance": (
                    "Start Autonomous Research again to continue from the last saved "
                    "checkpoint. If the same error keeps returning, check the backend log."
                ),
            },
        )

    def _mark_proof_stage_error_stop(self, detail: str) -> None:
        """Name a proof-stage error that stopped the run, unless a cause is already set."""
        if self._terminal_event is not None:
            return
        self._mark_terminal_stop(
            reason=PROOF_STAGE_ERROR_STOP_REASON,
            message=(
                f"Autonomous research stopped because {detail}. "
                "The proof checkpoint is saved."
            ),
            payload={
                "title": "Proof check error",
                "recoverable": True,
                "fatal": False,
                "terminal_guidance": (
                    "Start Autonomous Research again to resume the proof check from its "
                    "checkpoint. If the same error keeps returning, check the backend log."
                ),
            },
        )

    def _notify_top_level_terminal(self) -> None:
        """Tell the route layer the run ended (releases the lease, informs auto-resume)."""
        if self.top_level_terminal_callback is None:
            return
        try:
            self.top_level_terminal_callback()
        except Exception:
            logger.exception("Autonomous top-level terminal callback failed")

    def _stop_for_proof_stage_error(self, detail: str) -> None:
        """Stop the run for a preserved proof-stage error that no stop request caused."""
        if self._stop_event.is_set():
            return
        self._mark_proof_stage_error_stop(detail)
        self._stop_event.set()

    def _mark_provider_repair_stop(
        self,
        error: ProviderRepairRequiredError,
    ) -> None:
        """Preserve a definitive model-route failure for UI and reconnect recovery."""
        model = error.model or "the configured model"
        role_id = error.role_id or "the active model role"
        message = (
            f"Research stopped because {error.provider_label} could not serve "
            f"model '{model}' for role '{role_id}'."
        )
        route = api_client_manager.route_identity_for_role(
            error.role_id,
            workflow_mode="autonomous",
            error=error,
        )
        self._mark_terminal_stop(
            reason=error.reason or "provider_repair_required",
            message=message,
            payload={
                "notification_kind": "model_error",
                "role_id": role_id,
                "role_label": route.get("role_label"),
                "configured_model": error.configured_model or model,
                "configured_provider": error.configured_provider or error.provider,
                "configured_host_provider": route.get("configured_host_provider"),
                "effective_model": model,
                "effective_provider": error.provider,
                "effective_host_provider": (
                    error.effective_host_provider
                    or route.get("effective_host_provider")
                    or None
                ),
                "host_routing": route.get("host_routing"),
                "route_kind": error.route_kind or None,
                "route_identity": route.get("route_identity"),
                "resolution": error.terminal_guidance,
                "terminal_guidance": error.terminal_guidance,
                "error_detail": error.safe_message,
            },
        )

    def _track_child_aggregator(self, aggregator: AggregatorCoordinator) -> None:
        """Track local child aggregators so parent phase changes can stop them."""
        if aggregator not in self._active_child_aggregators:
            self._active_child_aggregators.append(aggregator)

    def _untrack_child_aggregator(self, aggregator: Optional[AggregatorCoordinator]) -> None:
        if aggregator in self._active_child_aggregators:
            self._active_child_aggregators.remove(aggregator)

    async def _stop_child_aggregator_on_phase_exit(
        self,
        aggregator: Optional[AggregatorCoordinator],
        phase: str,
    ) -> None:
        """Stop a child aggregator that is still alive when its phase exits.

        A phase can exit through an exception from the parent's own work (for
        example a provider failure during completion review) while its child
        keeps running. An unstopped child would keep calling providers, could
        not be reached by Stop once replaced, and would write through the shared
        training memory after that memory is pointed back at another database.
        A child that already stopped is left alone.
        """
        if aggregator is None or not getattr(aggregator, "has_live_work", False):
            return
        try:
            async with self._brainstorm_start_stop_lock:
                await aggregator.stop()
        except Exception as exc:
            logger.warning("Error stopping child aggregator after %s exit: %s", phase, exc)

    async def _await_parent_phase_shutdown(
        self,
        label: str,
        awaitable,
        *,
        timeout: float = _PARENT_PHASE_SHUTDOWN_TIMEOUT_SECONDS,
    ) -> bool:
        task = asyncio.create_task(awaitable)
        try:
            await asyncio.wait_for(task, timeout=timeout)
            return True
        except asyncio.TimeoutError:
            logger.warning(
                "Timed out waiting %.0fs for %s; cancelling so parent phase can continue",
                timeout,
                label,
            )
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            return False

    async def _stop_active_child_aggregators(
        self,
        reason: str,
        *,
        timeout: float = _PARENT_PHASE_SHUTDOWN_TIMEOUT_SECONDS,
    ) -> None:
        for aggregator in list(self._active_child_aggregators):
            try:
                if await self._await_parent_phase_shutdown(
                    f"child aggregator shutdown for {reason}",
                    aggregator.stop(),
                    timeout=timeout,
                ):
                    logger.info("Stopped child aggregator for %s", reason)
            except Exception as exc:
                logger.warning("Error stopping child aggregator for %s: %s", reason, exc)
            finally:
                self._untrack_child_aggregator(aggregator)

    def _append_proof_framing(self, prompt: str) -> str:
        """Append the persisted proof-framing context when active."""
        effective_prompt = prompt or ""
        if (
            getattr(self, "_allow_mathematical_proofs", True)
            and self._proof_framing_active
            and self._proof_framing_context
        ):
            if self._proof_framing_context not in effective_prompt:
                effective_prompt = f"{effective_prompt}\n\n{self._proof_framing_context}".strip()
        return effective_prompt

    def _apply_proof_context(self, prompt: str) -> str:
        """Append proof framing context and inject verified novel proofs."""
        effective_prompt = self._append_proof_framing(prompt)
        if not self._allow_mathematical_proofs:
            return effective_prompt
        requesting_run_id = (
            self._run_id
            or getattr(session_manager, "session_id", "")
            or ""
        )
        return proof_database.inject_into_prompt(
            effective_prompt,
            requesting_run_id=requesting_run_id,
        )

    def _get_effective_user_research_prompt(self) -> str:
        """Return the current research prompt with all proof context applied."""
        return self._apply_proof_context(self._user_research_prompt)

    def _enable_paper_model_tracking(self) -> None:
        """Credit completed model calls to the current paper (and to Tier 3 while active)."""

        async def paper_model_tracking_callback(model_id: str) -> None:
            if self._current_paper_tracker:
                self._current_paper_tracker.track_call(model_id)
            if self._tier3_active:
                await final_answer_memory.track_model_call(model_id)

        api_client_manager.set_model_tracking_callback(paper_model_tracking_callback)

    async def _get_brainstorm_model_context(self, topic_id: str) -> str:
        """Read the run projection, retaining compatibility with scoped adapters."""
        getter = getattr(brainstorm_memory, "get_model_context_content", None)
        if getter is not None:
            return await getter(topic_id)
        return await brainstorm_memory.get_database_content(
            topic_id,
            strip_proofs=True,
        )

    async def _get_effective_brainstorm_prompt(self, topic_prompt: str) -> str:
        """Return the brainstorm prompt with proof context applied."""
        effective_prompt = self._apply_proof_context(topic_prompt)
        if not self._allow_mathematical_proofs:
            return effective_prompt
        effective_prompt = await proof_database.inject_failure_hints_into_prompt(
            effective_prompt,
            self._current_topic_id or "",
        )
        # Append a compact summary of known (non-novel) proofs scoped to this
        # brainstorm topic so the system can avoid re-proving standard results.
        # Theorem statements only — no Lean code — to keep token cost low.
        known_summary = proof_database.get_known_proofs_summary_for_browsing(
            source_id=self._current_topic_id or None,
            limit=15,
            requesting_run_id=(
                self._run_id
                or getattr(session_manager, "session_id", "")
                or ""
            ),
        )
        if known_summary:
            effective_prompt = f"{effective_prompt}\n\n{known_summary}"
        return effective_prompt

    def _get_effective_compiler_prompt(self, paper_title: str) -> str:
        """Return the Tier 2 compiler context with the original objective."""
        original_objective = (
            self._base_user_research_prompt or self._user_research_prompt
        ).strip()
        return self._apply_proof_context(
            f"Original User Research Objective:\n{original_objective}\n\n"
            f"Paper Title and Instructions:\n"
            f"Write a rigorous solution paper titled: {paper_title}\n\n"
            "Aggressively pursue the strongest credible and genuinely novel solution "
            "to the user's exact objective. Use the solution form and verification "
            "standard appropriate to the problem's domain and claim types. "
            "Mathematical reasoning, theorem "
            "discovery, and formal proof remain first-class whenever relevant."
        )

    def _build_tier3_compiler_prompt(
        self,
        paper_title: str,
        findings_summary: str,
        writing_context: str = "",
    ) -> str:
        """Build the proof-aware final-answer paper or chapter prompt."""
        chapter_context = (
            f"\nTier 3 Chapter Role and Required Scope: {writing_context}\n"
            if writing_context
            else ""
        )
        role_instruction = (
            "IMPORTANT: This paper directly advances the final answer by fulfilling "
            "the exact volume-chapter role below.\n"
            if writing_context
            else "IMPORTANT: This paper directly answers the research question.\n"
        )
        return self._apply_proof_context(
            f"Write a rigorous final-answer solution paper titled: {paper_title}\n\n"
            f"{role_instruction}"
            "Aggressively pursue the strongest credible and genuinely novel "
            "solution using domain- and claim-appropriate rigor. Mathematical "
            "reasoning, theorems, and formal proof remain first-class whenever "
            "relevant. Preserve the evidence status of every claim; do not "
            "present proposals or hypotheses as demonstrated results.\n"
            f"Defensible Findings and Evidence Status: {findings_summary}"
            f"{chapter_context}"
        )

    def _proof_outputs_enabled(self) -> bool:
        """Return whether this run may produce Lean/proof outputs."""
        return bool(self._allow_mathematical_proofs and system_config.lean4_enabled)

    async def _save_proofs_only_next_topic_state(self) -> None:
        """Persist a clean topic-selection boundary after a proofs-only cycle."""
        self._state.current_tier = "tier1_aggregation"
        self._current_topic_id = None
        self._current_paper_id = None
        self._current_paper_title = None
        self._current_paper_tracker = None
        self._resume_paper_phase = None
        await self._save_workflow_state(tier="tier1_aggregation", phase="topic_exploration")

    async def _handle_papers_disabled_after_brainstorm(self) -> None:
        """Finish a proofs-only brainstorm handoff without entering paper compilation."""
        await self._broadcast("research_papers_disabled_brainstorm_complete", {
            "topic_id": self._current_topic_id,
            "message": "Research paper output is disabled; returning to topic selection after brainstorm proof work."
        })
        self._brainstorm_paper_count = 0
        self._current_brainstorm_paper_ids = []
        self._last_completed_paper_id = None
        self._current_reference_papers = []
        self._current_reference_brainstorms = []
        logger.info("Research paper output disabled; skipping Tier 2 paper compilation")
        await self._save_proofs_only_next_topic_state()

    def _proof_selection_model_config(self) -> Optional[ModelConfig]:
        """Route config of the model that chooses proofs, when one is set."""
        selection = self._proof_selection
        if selection is None:
            return None
        return ModelConfig(
            provider=selection.provider,
            model_id=selection.model_id,
            openrouter_model_id=selection.model_id if selection.provider == "openrouter" else None,
            openrouter_provider=selection.openrouter_provider,
            openrouter_reasoning_effort=selection.openrouter_reasoning_effort,
            lm_studio_fallback_id=selection.lm_studio_fallback_id,
            context_window=selection.context_window,
            max_output_tokens=selection.max_output_tokens,
            supercharge_enabled=selection.supercharge_enabled,
            supercharge_acceptance_depth=selection.supercharge_acceptance_depth,
            temperature=selection.temperature,
            max_call_seconds=selection.max_call_seconds,
        )

    def _build_proof_runtime_config_snapshot(self) -> Dict[str, Any]:
        """Build the persisted runtime snapshot used by proof routes/manual checks."""
        rigor_config = ProofRoleConfigSnapshot(
            provider=self._high_param_provider,
            model_id=self._high_param_model,
            openrouter_provider=self._high_param_openrouter_provider,
            openrouter_reasoning_effort=self._high_param_openrouter_reasoning_effort,
            lm_studio_fallback_id=self._high_param_lm_studio_fallback,
            context_window=self._high_param_context,
            max_output_tokens=self._high_param_max_tokens,
            supercharge_enabled=self._high_param_supercharge_enabled,
            supercharge_acceptance_depth=self._high_param_supercharge_acceptance_depth,
            temperature=self._high_param_temperature,
            max_call_seconds=self._high_param_max_call_seconds,
        )
        validator_config = ProofRoleConfigSnapshot(
            provider=self._validator_provider,
            model_id=self._validator_model,
            openrouter_provider=self._validator_openrouter_provider,
            openrouter_reasoning_effort=self._validator_openrouter_reasoning_effort,
            lm_studio_fallback_id=self._validator_lm_studio_fallback,
            context_window=self._validator_context,
            max_output_tokens=self._validator_max_tokens,
            supercharge_enabled=self._validator_supercharge_enabled,
            supercharge_acceptance_depth=self._validator_supercharge_acceptance_depth,
            temperature=self._validator_temperature,
            max_call_seconds=self._validator_max_call_seconds,
        )
        assistant_config = ProofRoleConfigSnapshot(
            provider=self._assistant_provider,
            model_id=self._assistant_model or self._validator_model,
            openrouter_provider=self._assistant_openrouter_provider,
            openrouter_reasoning_effort=self._assistant_openrouter_reasoning_effort,
            lm_studio_fallback_id=self._assistant_lm_studio_fallback,
            context_window=self._assistant_context,
            max_output_tokens=self._assistant_max_tokens,
            supercharge_enabled=self._assistant_supercharge_enabled,
            supercharge_acceptance_depth=self._assistant_supercharge_acceptance_depth,
            temperature=self._assistant_temperature,
            max_call_seconds=self._assistant_max_call_seconds,
        )
        return ProofRuntimeConfigSnapshot(
            brainstorm=rigor_config,
            paper=rigor_config,
            validator=validator_config,
            assistant=assistant_config,
            proof_competition=(
                getattr(self, "_proof_competition", ProofCompetitionConfig())
                if self._allow_mathematical_proofs else ProofCompetitionConfig()
            ),
            selection=(
                ProofRoleConfigSnapshot.model_validate(self._proof_selection.model_dump())
                if getattr(self, "_proof_selection", None) is not None
                else ProofRoleConfigSnapshot()
            ),
        ).model_dump(mode="json")

    async def _create_proof_pruning_coordinator(
        self,
        *,
        source_type: str,
        source_id: str,
        proof_round_index: int,
    ) -> ProofPruningCoordinator:
        """Create the bounded automatic-checkpoint pruning owner."""
        if self._proof_pruning_coordinator is not None:
            await self._proof_pruning_coordinator.drain(preserve_pending=True)
        runtime_snapshot = ProofRuntimeConfigSnapshot.model_validate(
            self._build_proof_runtime_config_snapshot()
        )
        proof_run_id = (
            f"auto-proof-{self._run_id or getattr(session_manager, 'session_id', '')}-"
            f"{source_type}-{source_id}"
        )

        async def persist(state: Dict[str, Any]) -> Optional[bool]:
            saver = getattr(research_metadata, "save_proof_pruning_state", None)
            if saver is not None:
                return await saver(
                    state,
                    expected_run_id=self._run_id,
                    expected_generation=self._lifecycle_generation,
                )
            return True

        async def load() -> Optional[Dict[str, Any]]:
            loader = getattr(research_metadata, "get_proof_pruning_state", None)
            if loader is None:
                return None
            return await loader(proof_run_id=proof_run_id)

        async def invalidate(proof_id: str) -> None:
            assistant_proof_search_coordinator.invalidate_live_context_occurrence(
                proof_id
            )
            try:
                await proof_search_service.rebuild_index()
            except Exception as exc:
                logger.warning(
                    "Proof-search refresh failed after automatic prune %s: %s",
                    proof_id[:120],
                    str(exc)[:240],
                )

        coordinator = ProofPruningCoordinator(
            proof_database=proof_database,
            runtime_snapshot=runtime_snapshot,
            proof_run_id=proof_run_id,
            run_mode="one_round",
            run_id=(
                getattr(session_manager, "session_id", "")
                or self._run_id
                or f"{source_type}:{source_id}"
            ),
            lifecycle_generation=max(1, self._lifecycle_generation),
            scope="autonomous",
            source_type=source_type,
            source_id=source_id,
            canonical_user_prompt=self._base_user_research_prompt,
            proof_store_id=str(
                getattr(
                    proof_database,
                    "_base_dir",
                    f"autonomous:{getattr(session_manager, 'session_id', '') or self._run_id}",
                )
            ),
            session_id=getattr(session_manager, "session_id", "") or "",
            round_index=proof_round_index,
            broadcast_fn=self._broadcast,
            persist_fn=persist,
            load_fn=load,
            invalidate_fn=invalidate,
            should_stop=self._stop_event.is_set,
        )
        await coordinator.restore()
        self._proof_pruning_coordinator = coordinator
        return coordinator

    async def _run_proof_framing_gate(self) -> None:
        """Run the one-time proof-framing decision before research begins.

        Provider failures propagate to the main loop's shared provider recovery,
        which retries the gate. A reply that does not match the gate's contract
        gets one bounded retry; if it still fails, proof framing is ON for this
        run (rule 7f eager-true bias), the decision is shown as unresolved, and
        the unresolved marker is persisted so a resumed run asks the gate again.
        """
        self._proof_framing_gate_pending = False
        if not self._allow_mathematical_proofs:
            self._proof_framing_active = False
            self._proof_framing_context = ""
            self._proof_framing_reasoning = "Mathematical proof outputs are disabled for this run."
            self._proof_framing_unresolved = False
            logger.info("Proof framing gate skipped: mathematical proof outputs disabled")
            return
        if not self._submitter_configs:
            logger.warning("Proof framing gate skipped: no submitter configuration available")
            return

        base_prompt = self._base_user_research_prompt or self._user_research_prompt
        prompt = build_proof_framing_gate_prompt(base_prompt)
        first_submitter = self._submitter_configs[0]
        task_id = "proof_framing_gate_000"

        self._proof_framing_gate_pending = True
        response = await api_client_manager.generate_completion(
            task_id=task_id,
            role_id=PROOF_FRAMING_GATE_ROLE_ID,
            model=first_submitter.model_id,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=first_submitter.max_output_tokens,
        )
        unresolved = False
        try:
            is_proof_amenable, reasoning = await parse_with_contract_retry(
                response_text(response),
                lambda parsed: _parse_proof_framing_decision(
                    parsed, role=PROOF_FRAMING_GATE_ROLE_ID
                ),
                prompt=prompt,
                task_id=task_id,
                role_id=PROOF_FRAMING_GATE_ROLE_ID,
                model=first_submitter.model_id,
                context_window=first_submitter.context_window,
                max_output_tokens=first_submitter.max_output_tokens,
                response_noun="proof framing decision",
                response_shape=_PROOF_FRAMING_SHAPE,
            )
        except ModelOutputContractError as exc:
            unresolved = True
            is_proof_amenable = True
            reasoning = PROOF_FRAMING_UNRESOLVED_MESSAGE
            await report_model_output_contract_failure(
                PROOF_FRAMING_GATE_ROLE_ID,
                exc,
                task_id=task_id,
                model=first_submitter.model_id,
                outcome=PROOF_FRAMING_UNRESOLVED_MESSAGE,
            )
        self._proof_framing_gate_pending = False

        self._proof_framing_active = is_proof_amenable
        self._proof_framing_context = PROOF_FRAMING_CONTEXT if is_proof_amenable else ""
        self._proof_framing_reasoning = reasoning
        self._proof_framing_unresolved = unresolved
        self._user_research_prompt = base_prompt

        await research_metadata.set_proof_framing_state(
            base_user_prompt=base_prompt,
            effective_user_prompt=self._user_research_prompt,
            active=self._proof_framing_active,
            context=self._proof_framing_context,
            reasoning=self._proof_framing_reasoning,
        )
        await self._save_workflow_state()
        decided_payload: Dict[str, Any] = {
            "is_proof_amenable": self._proof_framing_active,
            "reasoning": self._proof_framing_reasoning,
            "unresolved": unresolved,
        }
        if unresolved:
            decided_payload["message"] = PROOF_FRAMING_UNRESOLVED_MESSAGE
            decided_payload["activity_classification"] = "operational"
        await self._broadcast("proof_framing_decided", decided_payload)

    def _restored_proof_round_memory(
        self,
        checkpoint: Optional[Dict[str, Any]],
        *,
        base_trigger: str,
    ) -> tuple[str, ...]:
        """Rebuild proof-round memory from this source's saved checkpoint.

        The checkpoint keeps the memory its round started with; a finished
        round also adds its own entry. Checkpoints of another trigger family
        restore nothing.
        """
        if not checkpoint:
            return ()
        checkpoint_trigger = str(checkpoint.get("trigger") or "")
        if checkpoint_trigger != base_trigger and not checkpoint_trigger.startswith(
            f"{base_trigger}_round_"
        ):
            return ()
        memory = list(normalize_round_memory(checkpoint.get("prior_round_results")))
        if checkpoint.get("status") in {"complete", "trigger_complete"}:
            checkpoint_result = self._deserialize_proof_checkpoint(checkpoint)[-2]
            entry = round_memory_entry(
                max(1, int(checkpoint.get("proof_round_index") or 1)),
                checkpoint_result,
            )
            if entry:
                memory.append(entry)
        return tuple(memory[-ROUND_MEMORY_MAX_ENTRIES:])

    def _deserialize_proof_checkpoint(
        self,
        checkpoint: Dict[str, Any],
    ) -> tuple[
        List[ProofCandidate],
        Dict[str, int],
        Dict[str, List[ProofAttemptFeedback]],
        Dict[str, str],
        List[Dict[str, Any]],
        ProofStageResult,
        List[str],
    ]:
        """Return remaining candidates, original indexes, and prior Lean attempts."""
        processed_ids = set(checkpoint.get("processed_candidate_ids") or [])
        candidates: List[ProofCandidate] = []
        candidate_indexes: Dict[str, int] = {}

        for fallback_index, item in enumerate(checkpoint.get("candidates") or [], start=1):
            if not isinstance(item, dict):
                continue
            raw_candidate = item.get("candidate") if "candidate" in item else item
            if not isinstance(raw_candidate, dict):
                continue
            try:
                candidate = ProofCandidate.model_validate(raw_candidate)
            except Exception as exc:
                logger.debug("Skipping invalid proof checkpoint candidate: %s", exc)
                continue
            candidate_indexes[candidate.theorem_id] = int(item.get("index") or fallback_index)
            if candidate.theorem_id not in processed_ids:
                candidates.append(candidate)

        attempts_by_candidate: Dict[str, List[ProofAttemptFeedback]] = {}
        raw_attempts = checkpoint.get("attempts_by_candidate") or {}
        if isinstance(raw_attempts, dict):
            for theorem_id, attempts in raw_attempts.items():
                if not isinstance(attempts, list):
                    continue
                parsed_attempts: List[ProofAttemptFeedback] = []
                for attempt in attempts:
                    if not isinstance(attempt, dict):
                        continue
                    try:
                        parsed_attempts.append(ProofAttemptFeedback.model_validate(attempt))
                    except Exception as exc:
                        logger.debug("Skipping invalid proof checkpoint attempt: %s", exc)
                if parsed_attempts:
                    attempts_by_candidate[str(theorem_id)] = parsed_attempts

        raw_names = checkpoint.get("theorem_names_by_candidate") or {}
        theorem_names_by_candidate: Dict[str, str] = {}
        if isinstance(raw_names, dict):
            theorem_names_by_candidate = {
                str(theorem_id): str(theorem_name)
                for theorem_id, theorem_name in raw_names.items()
                if theorem_name
            }

        truncation_streak = [
            dict(item)
            for item in (checkpoint.get("truncation_streak") or [])
            if isinstance(item, dict)
        ]
        checkpoint_results: List[ProofAttemptResult] = []
        for raw_result in checkpoint.get("results") or []:
            if not isinstance(raw_result, dict):
                continue
            try:
                checkpoint_results.append(ProofAttemptResult.model_validate(raw_result))
            except Exception as exc:
                logger.debug("Skipping invalid proof checkpoint result: %s", exc)

        checkpoint_result = ProofStageResult(
            source_type=str(checkpoint.get("source_type") or "brainstorm"),
            source_id=str(checkpoint.get("source_id") or ""),
            total_candidates=max(
                int(checkpoint.get("total_candidates") or 0),
                len(checkpoint.get("candidates") or []),
            ),
            verified_count=int(checkpoint.get("verified_count") or 0),
            novel_count=int(checkpoint.get("novel_count") or 0),
            results=checkpoint_results,
            deferred_candidate_ids=[
                str(candidate_id)
                for candidate_id in (checkpoint.get("deferred_candidate_ids") or [])
                if candidate_id
            ],
            context_overflow_payload=dict(
                checkpoint.get("context_overflow_payload") or {}
            ),
        )
        return (
            candidates,
            candidate_indexes,
            attempts_by_candidate,
            theorem_names_by_candidate,
            truncation_streak,
            checkpoint_result,
            sorted(str(item) for item in processed_ids if item),
        )

    async def _run_proof_verification(
        self,
        content: str,
        source_type: str,
        source_id: str,
        source_title: str = "",
        theorem_candidates: Optional[List[ProofCandidate]] = None,
        trigger: str = "automatic",
        role_suffix_override: Optional[str] = None,
        open_target_source_ids: Optional[List[str]] = None,
    ) -> str:
        """Run the Lean 4 proof verification stage for a completed brainstorm or paper."""
        if not self._proof_outputs_enabled():
            logger.info(
                "Proof verification skipped for %s %s: proofs_allowed=%s lean4_enabled=%s",
                source_type,
                source_id,
                self._allow_mathematical_proofs,
                system_config.lean4_enabled,
            )
            return "complete"
        if not content or not source_id:
            return "complete"

        submitter_model = self._high_param_model
        submitter_context = self._high_param_context
        submitter_max_tokens = self._high_param_max_tokens
        proof_role_fingerprint = _proof_recovery_config_fingerprint(
            {
                "provider": self._high_param_provider,
                "model": submitter_model,
                "openrouter_provider": self._high_param_openrouter_provider,
                "openrouter_reasoning_effort": self._high_param_openrouter_reasoning_effort,
                "lm_studio_fallback": self._high_param_lm_studio_fallback,
                "context": submitter_context,
                "max_output": submitter_max_tokens,
                "supercharge_enabled": self._high_param_supercharge_enabled,
                # Left out unless it changes what a Supercharged call does, so earlier fingerprints still match.
                **_supercharge_depth_fingerprint(
                    self._high_param_supercharge_enabled, self._high_param_supercharge_acceptance_depth
                ),
                # Left out when blank so fingerprints saved before roles had a temperature still match.
                **({"temperature": self._high_param_temperature} if self._high_param_temperature is not None else {}),
                "recovery_policy_version": "proof-truncation-v1",
            }
        )
        validator_role_fingerprint = _proof_recovery_config_fingerprint(
            {
                "provider": self._validator_provider,
                "model": self._validator_model,
                "openrouter_provider": self._validator_openrouter_provider,
                "openrouter_reasoning_effort": self._validator_openrouter_reasoning_effort,
                "lm_studio_fallback": self._validator_lm_studio_fallback,
                "context": self._validator_context,
                "max_output": self._validator_max_tokens,
                "supercharge_enabled": self._validator_supercharge_enabled,
                # Left out unless it changes what a Supercharged call does, so earlier fingerprints still match.
                **_supercharge_depth_fingerprint(
                    self._validator_supercharge_enabled, self._validator_supercharge_acceptance_depth
                ),
                # Left out when blank so fingerprints saved before roles had a temperature still match.
                **({"temperature": self._validator_temperature} if self._validator_temperature is not None else {}),
            }
        )

        async def save_proof_checkpoint(checkpoint: Dict[str, Any]) -> None:
            checkpoint["proof_role_fingerprint"] = proof_role_fingerprint
            checkpoint["validator_role_fingerprint"] = validator_role_fingerprint
            await research_metadata.save_proof_checkpoint(checkpoint)

        automatic_checkpoint = (
            trigger == "automatic"
            and theorem_candidates is None
            and source_type in {"brainstorm", "paper"}
        )
        if automatic_checkpoint and not self._allow_research_papers:
            round_policy = AutomaticMultiRoundPolicy(max_rounds=4)
        elif automatic_checkpoint and source_type == "brainstorm":
            round_policy = AutomaticMultiRoundPolicy(max_rounds=2)
        else:
            round_policy = OneRoundPolicy()
        proof_max_rounds = round_policy.max_rounds or 1
        automatic_followup_rounds = round_policy.holds_source_reservation
        pruning_coordinator = await self._create_proof_pruning_coordinator(
            source_type=source_type,
            source_id=source_id,
            proof_round_index=1,
        )

        async def run_single_proof_round(
            proof_round_index: int,
            round_trigger: str,
            prior_round_results: tuple[str, ...],
            source_reservation_token: str,
        ):
            automatic_role_base = (
                "brainstorm" if source_type == "brainstorm" else "paper"
            )
            automatic_role_suffix = (
                f"{automatic_role_base}_"
                f"{proof_run_role_suffix('autonomous', self._run_id)}"
            )
            # Choosing proofs (identification) may use its own model; solving
            # (lemma search, formalization) always uses the proof-solving model.
            proof_selection_config = api_client_manager.get_role_config(
                f"autonomous_proof_identification_{automatic_role_base}"
            )
            proof_submitter_config = api_client_manager.get_role_config(
                f"autonomous_proof_formalization_{automatic_role_base}"
            ) or proof_selection_config
            proof_validator_config = api_client_manager.get_role_config(
                f"autonomous_proof_candidate_list_validator_{automatic_role_base}"
            )
            if (
                proof_selection_config is None
                or proof_submitter_config is None
                or proof_validator_config is None
            ):
                raise RuntimeError(
                    "Automatic proof roles are missing configured submitter or Validator models."
                )
            api_client_manager.configure_role(
                f"autonomous_proof_identification_{automatic_role_suffix}",
                proof_selection_config,
            )
            for role_name in (
                "lemma_search",
                "formalization",
            ):
                api_client_manager.configure_role(
                    f"autonomous_proof_{role_name}_{automatic_role_suffix}",
                    proof_submitter_config,
                )
            api_client_manager.configure_role(
                f"autonomous_proof_lemma_search_{automatic_role_suffix}_dep",
                proof_submitter_config,
            )
            for role_name in ("novelty", "candidate_list_validator"):
                api_client_manager.configure_role(
                    f"autonomous_proof_{role_name}_{automatic_role_suffix}",
                    proof_validator_config,
                )

            checkpoint = await research_metadata.get_proof_checkpoint(source_type, source_id)
            proof_candidate_indexes: Dict[str, int] = {}
            checkpoint_attempts: Dict[str, List[ProofAttemptFeedback]] = {}
            checkpoint_theorem_names: Dict[str, str] = {}
            checkpoint_truncation_streak: List[Dict[str, Any]] = []
            checkpoint_result: Optional[ProofStageResult] = None
            checkpoint_processed_candidate_ids: List[str] = []
            checkpoint_candidate_list_state: Dict[str, Any] = {}
            retry_candidates = theorem_candidates if proof_round_index == 1 else None

            if checkpoint:
                completed_triggers = set(checkpoint.get("completed_triggers") or [])
                same_round_checkpoint = checkpoint.get("trigger") == round_trigger
                proof_config_matches = (
                    checkpoint.get("proof_role_fingerprint") == proof_role_fingerprint
                    and checkpoint.get("recovery_policy_version") == "proof-truncation-v1"
                )
                fatal_payload = dict(checkpoint.get("fatal_stop_payload") or {})
                fatal_role_id = str(fatal_payload.get("role_id") or "")
                validator_config_matches = (
                    checkpoint.get("validator_role_fingerprint")
                    == validator_role_fingerprint
                )
                fatal_config_matches = (
                    proof_config_matches
                    and (
                        "candidate_list_validator" not in fatal_role_id
                        or validator_config_matches
                    )
                )
                if (
                    same_round_checkpoint
                    and checkpoint.get("fatal_stop_reason")
                    and fatal_config_matches
                ):
                    fatal_reason = str(checkpoint.get("fatal_stop_reason"))
                    if fatal_reason == CONTEXT_OVERFLOW_STOP_REASON:
                        self._mark_context_overflow_stop(fatal_payload)
                    else:
                        self._mark_terminal_stop(
                            reason=fatal_reason,
                            message=(
                                "Autonomous research remains stopped because proof output-truncation "
                                "recovery was exhausted. Change the proof model settings before restarting."
                            ),
                            payload=fatal_payload,
                        )
                    self._stop_event.set()
                    return "fatal_stop", None
                if round_trigger in completed_triggers:
                    logger.info(
                        "Skipping completed proof checkpoint for %s %s trigger=%s",
                        source_type,
                        source_id,
                        round_trigger,
                    )
                    if same_round_checkpoint and int(checkpoint.get("total_candidates") or 0) == 0:
                        return "no_candidates_skipped", None
                    return "skipped", None

                if same_round_checkpoint and checkpoint.get("status") in {"complete", "trigger_complete"}:
                    logger.info(
                        "Skipping completed proof checkpoint for %s %s trigger=%s",
                        source_type,
                        source_id,
                        round_trigger,
                    )
                    if int(checkpoint.get("total_candidates") or 0) == 0:
                        return "no_candidates_skipped", None
                    return "skipped", None

                if same_round_checkpoint and checkpoint.get("status") != "trigger_complete":
                    retrying_changed_fatal_checkpoint = bool(
                        checkpoint.get("fatal_stop_reason")
                        and not fatal_config_matches
                    )
                    checkpoint_candidate_list_state = dict(
                        checkpoint.get("candidate_list_review") or {}
                    )
                    (
                        checkpoint_candidates,
                        proof_candidate_indexes,
                        checkpoint_attempts,
                        checkpoint_theorem_names,
                        checkpoint_truncation_streak,
                        checkpoint_result,
                        checkpoint_processed_candidate_ids,
                    ) = self._deserialize_proof_checkpoint(checkpoint)
                    if checkpoint_candidates:
                        retry_candidates = checkpoint_candidates
                        if retrying_changed_fatal_checkpoint:
                            for candidate in checkpoint_candidates:
                                checkpoint_attempts.pop(candidate.theorem_id, None)
                            checkpoint_result.deferred_candidate_ids = []
                            checkpoint_result.context_overflow_payload = {}
                            checkpoint_result.error_message = ""
                            if "candidate_list_validator" in fatal_role_id:
                                checkpoint_candidate_list_state = {}
                        logger.info(
                            "Resuming proof checkpoint for %s %s trigger=%s with %s remaining candidate(s)",
                            source_type,
                            source_id,
                            round_trigger,
                            len(checkpoint_candidates),
                        )

            while not self._stop_event.is_set():
                try:
                    proof_result = await self._proof_verification_stage.run(
                        content=content,
                        source_type=source_type,
                        source_id=source_id,
                        user_prompt=self._get_effective_user_research_prompt(),
                        canonical_user_prompt=self._base_user_research_prompt,
                        run_id=getattr(session_manager, "session_id", "") or "",
                        submitter_model=submitter_model,
                        submitter_context=submitter_context,
                        submitter_max_tokens=submitter_max_tokens,
                        selection_model=(
                            self._proof_selection.model_id if self._proof_selection else ""
                        ),
                        selection_context=(
                            self._proof_selection.context_window if self._proof_selection else 0
                        ),
                        selection_max_tokens=(
                            self._proof_selection.max_output_tokens if self._proof_selection else 0
                        ),
                        validator_model=self._validator_model,
                        validator_context=self._validator_context,
                        validator_max_tokens=self._validator_max_tokens,
                        broadcast_fn=self._broadcast,
                        novel_proofs_db=proof_database,
                        source_title=source_title,
                        theorem_candidates=retry_candidates,
                        role_suffix_override=role_suffix_override,
                        trigger=round_trigger,
                        source_reserved=automatic_followup_rounds,
                        source_reservation_token=source_reservation_token,
                        release_source_on_exit=not automatic_followup_rounds,
                        should_stop=self._stop_event.is_set,
                        proof_candidate_indexes=proof_candidate_indexes,
                        checkpoint_attempts_by_candidate=checkpoint_attempts,
                        checkpoint_theorem_names_by_candidate=checkpoint_theorem_names,
                        checkpoint_truncation_streak=checkpoint_truncation_streak,
                        checkpoint_result=checkpoint_result,
                        checkpoint_processed_candidate_ids=checkpoint_processed_candidate_ids,
                        checkpoint_candidate_list_state=checkpoint_candidate_list_state,
                        checkpoint_callback=save_proof_checkpoint,
                        proof_round_index=proof_round_index,
                        proof_max_rounds=proof_max_rounds,
                        prior_round_results=prior_round_results,
                        open_target_source_ids=open_target_source_ids,
                        competition_config=self._proof_competition,
                        checkpoint_competition_state=(
                            checkpoint.get("competition_state")
                            if checkpoint and checkpoint.get("trigger") == round_trigger else None
                        ),
                        proof_run_context={
                            "proof_run_id": self._run_id,
                            "lifecycle_generation": self._lifecycle_generation,
                            "scope": "autonomous",
                            "owner": AUTONOMOUS_WORKFLOW_PROOF_OWNER,
                            "round_index": proof_round_index,
                            "round_trigger": round_trigger,
                            "proof_competition": self._proof_competition.model_dump(mode="json"),
                        },
                        proof_pruning_registered_callback=(
                            pruning_coordinator.notify_proof_registered
                        ),
                        proof_pruning_pressure_callback=(
                            pruning_coordinator.notify_context_pressure
                        ),
                        proof_pruning_route_fingerprint=(
                            pruning_coordinator.route_config_fingerprint(
                                pruning_coordinator.runtime_snapshot
                            )
                        ),
                    )
                    if getattr(proof_result, "fatal_stop_reason", ""):
                        fatal_payload = dict(proof_result.fatal_stop_payload or {})
                        if proof_result.fatal_stop_reason == CONTEXT_OVERFLOW_STOP_REASON:
                            self._mark_context_overflow_stop(fatal_payload)
                        else:
                            self._mark_terminal_stop(
                                reason=proof_result.fatal_stop_reason,
                                message=(
                                    "Autonomous research stopped because two distinct proof candidates "
                                    "exhausted all bounded output-truncation recovery attempts. Lean 4 "
                                    "was not run for those truncated attempts."
                                ),
                                payload=fatal_payload,
                            )
                        self._stop_event.set()
                        await self._save_workflow_state(phase=f"{source_type}_proof_verification")
                        return "fatal_stop", proof_result
                    # Candidates set aside for context overflow were settled as
                    # open targets by the stage, so the round is complete and the
                    # next round may run; only a blocked round stops (above).
                    if (
                        not self._stop_event.is_set()
                        and not getattr(proof_result, "had_error", False)
                    ):
                        await research_metadata.mark_proof_checkpoint_trigger_complete(
                            source_type,
                            source_id,
                            round_trigger,
                            source_title,
                        )
                    elif getattr(proof_result, "had_error", False):
                        logger.warning(
                            "Proof verification for %s %s trigger=%s returned an error; preserving checkpoint",
                            source_type,
                            source_id,
                            round_trigger,
                        )
                    if getattr(proof_result, "had_error", False):
                        return "error_preserved", proof_result
                    return "completed", proof_result
                except LeanWorkspaceRepairRequiredError as exc:
                    logger.error(
                        "Autonomous proof verification stopped because Lean 4 needs repair (%s %s): %s",
                        source_type,
                        source_id,
                        exc,
                    )
                    self._mark_lean_workspace_repair_stop(exc.to_payload())
                    self._stop_event.set()
                    await self._save_workflow_state(phase=f"{source_type}_proof_verification")
                    return "fatal_stop", None
                except ProofVerificationProviderPause as exc:
                    retry_candidates = exc.remaining_candidates or retry_candidates
                    checkpoint = await research_metadata.get_proof_checkpoint(source_type, source_id)
                    if checkpoint and checkpoint.get("trigger") == round_trigger:
                        checkpoint_candidate_list_state = dict(
                            checkpoint.get("candidate_list_review") or {}
                        )
                        (
                            checkpoint_candidates,
                            proof_candidate_indexes,
                            checkpoint_attempts,
                            checkpoint_theorem_names,
                            checkpoint_truncation_streak,
                            checkpoint_result,
                            checkpoint_processed_candidate_ids,
                        ) = self._deserialize_proof_checkpoint(checkpoint)
                        retry_candidates = checkpoint_candidates or retry_candidates
                    message = str(exc)
                    logger.warning(
                        "Autonomous proof verification paused for provider credits (%s %s): %s",
                        source_type,
                        source_id,
                        message,
                    )
                    mark_provider_paused()
                    await self._save_workflow_state(phase=f"{source_type}_proof_verification")
                    pause_route = api_client_manager.route_identity_for_role(
                        route_identity_from_error(exc).get("role_id") or "autonomous_proof",
                        workflow_mode="autonomous",
                        error=exc,
                    )
                    await self._broadcast(
                        "autonomous_proof_provider_paused",
                        _merge_route_fields(
                            {
                                "source_type": source_type,
                                "source_id": source_id,
                                "source_title": source_title,
                                "trigger": round_trigger,
                                "proof_round_index": proof_round_index,
                                "proof_max_rounds": proof_max_rounds,
                                "reason": "openrouter_credit_exhaustion",
                                "message": message,
                            },
                            pause_route,
                        ),
                    )
                    await wait_for_provider_resume(self._stop_event.is_set)
                    if self._stop_event.is_set():
                        return "stopped", None
                    await self._broadcast(
                        "autonomous_proof_provider_resumed",
                        _merge_route_fields(
                            {
                                "source_type": source_type,
                                "source_id": source_id,
                                "source_title": source_title,
                                "trigger": round_trigger,
                                "proof_round_index": proof_round_index,
                                "proof_max_rounds": proof_max_rounds,
                                "reason": "openrouter_credit_exhaustion",
                            },
                            pause_route,
                        ),
                    )
                except (RetryableProviderError, FreeModelExhaustedError) as exc:
                    # The stage turns account-credit exhaustion into the credit
                    # pause above; what arrives here is a timed cooldown.
                    pause_reason = getattr(exc, "reason", "") or (
                        "free_models_exhausted"
                        if isinstance(exc, FreeModelExhaustedError)
                        else "transient_provider_error"
                    )
                    checkpoint = await research_metadata.get_proof_checkpoint(source_type, source_id)
                    if checkpoint and checkpoint.get("trigger") == round_trigger:
                        checkpoint_candidate_list_state = dict(
                            checkpoint.get("candidate_list_review") or {}
                        )
                        (
                            checkpoint_candidates,
                            proof_candidate_indexes,
                            checkpoint_attempts,
                            checkpoint_theorem_names,
                            checkpoint_truncation_streak,
                            checkpoint_result,
                            checkpoint_processed_candidate_ids,
                        ) = self._deserialize_proof_checkpoint(checkpoint)
                        retry_candidates = checkpoint_candidates or retry_candidates
                    message = str(exc)
                    logger.warning(
                        "Autonomous proof verification paused for retryable provider failure (%s %s): %s",
                        source_type,
                        source_id,
                        message,
                    )
                    await self._save_workflow_state(phase=f"{source_type}_proof_verification")
                    pause_route = api_client_manager.route_identity_for_role(
                        route_identity_from_error(exc).get("role_id") or "autonomous_proof",
                        workflow_mode="autonomous",
                        error=exc,
                    )
                    await self._broadcast(
                        "autonomous_proof_provider_paused",
                        _merge_route_fields(
                            {
                                "source_type": source_type,
                                "source_id": source_id,
                                "source_title": source_title,
                                "trigger": round_trigger,
                                "proof_round_index": proof_round_index,
                                "proof_max_rounds": proof_max_rounds,
                                "reason": pause_reason,
                                "message": message,
                            },
                            pause_route,
                        ),
                    )
                    if isinstance(exc, FreeModelExhaustedError):
                        await self._wait_after_free_models_exhausted(exc, "autonomous_proof")
                    else:
                        await api_client_manager.wait_for_retryable_provider_error(
                            exc,
                            role_id=exc.role_id or role_suffix_override or "autonomous_proof",
                            should_stop=self._stop_event.is_set,
                        )
                    if self._stop_event.is_set():
                        return "stopped", None
                    await self._broadcast(
                        "autonomous_proof_provider_resumed",
                        _merge_route_fields(
                            {
                                "source_type": source_type,
                                "source_id": source_id,
                                "source_title": source_title,
                                "trigger": round_trigger,
                                "proof_round_index": proof_round_index,
                                "proof_max_rounds": proof_max_rounds,
                                "reason": pause_reason,
                            },
                            pause_route,
                        ),
                    )
                except Exception as exc:
                    if not is_provider_credit_pause_error(exc):
                        raise
                    checkpoint = await research_metadata.get_proof_checkpoint(source_type, source_id)
                    if checkpoint and checkpoint.get("trigger") == round_trigger:
                        checkpoint_candidate_list_state = dict(
                            checkpoint.get("candidate_list_review") or {}
                        )
                        (
                            checkpoint_candidates,
                            proof_candidate_indexes,
                            checkpoint_attempts,
                            checkpoint_theorem_names,
                            checkpoint_truncation_streak,
                            checkpoint_result,
                            checkpoint_processed_candidate_ids,
                        ) = self._deserialize_proof_checkpoint(checkpoint)
                        retry_candidates = checkpoint_candidates or retry_candidates
                    message = str(exc)
                    logger.warning(
                        "Autonomous proof verification paused for provider credits (%s %s): %s",
                        source_type,
                        source_id,
                        message,
                    )
                    mark_provider_paused()
                    await self._save_workflow_state(phase=f"{source_type}_proof_verification")
                    pause_route = api_client_manager.route_identity_for_role(
                        route_identity_from_error(exc).get("role_id") or "autonomous_proof",
                        workflow_mode="autonomous",
                        error=exc,
                    )
                    await self._broadcast(
                        "autonomous_proof_provider_paused",
                        _merge_route_fields(
                            {
                                "source_type": source_type,
                                "source_id": source_id,
                                "source_title": source_title,
                                "trigger": round_trigger,
                                "proof_round_index": proof_round_index,
                                "proof_max_rounds": proof_max_rounds,
                                "reason": "openrouter_credit_exhaustion",
                                "message": message,
                            },
                            pause_route,
                        ),
                    )
                    await wait_for_provider_resume(self._stop_event.is_set)
                    if self._stop_event.is_set():
                        return "stopped", None
                    await self._broadcast(
                        "autonomous_proof_provider_resumed",
                        _merge_route_fields(
                            {
                                "source_type": source_type,
                                "source_id": source_id,
                                "source_title": source_title,
                                "trigger": round_trigger,
                                "proof_round_index": proof_round_index,
                                "proof_max_rounds": proof_max_rounds,
                                "reason": "openrouter_credit_exhaustion",
                            },
                            pause_route,
                        ),
                    )
            return "stopped", None

        async def reserve_source(
            reserved_source_type: str,
            reserved_source_id: str,
        ) -> str:
            # A user-started proof check may run on this source too; both go ahead.
            return await ProofVerificationStage.reserve_source(
                reserved_source_type,
                reserved_source_id,
            )

        async def release_source(
            reserved_source_type: str,
            reserved_source_id: str,
            owner_token: str,
        ) -> None:
            await ProofVerificationStage.release_source(
                reserved_source_type,
                reserved_source_id,
                owner_token=owner_token,
            )

        driver = ProofRoundDriver(
            policy=round_policy,
            source_type=source_type,
            source_id=source_id,
            base_trigger=trigger,
            execute_round=run_single_proof_round,
            should_stop=self._stop_event.is_set,
            reserve_source=reserve_source,
            release_source=release_source,
            initial_round_memory=self._restored_proof_round_memory(
                await research_metadata.get_proof_checkpoint(source_type, source_id),
                base_trigger=trigger,
            ),
        )
        try:
            return await driver.run()
        finally:
            await pruning_coordinator.drain(preserve_pending=True)

    async def _run_brainstorm_completion_proofs(self) -> str:
        """Run proof verification for the current completed brainstorm."""
        if self._manual_paper_writing_triggered:
            task = self._manual_paper_writing_task
            prepared = task is None or await asyncio.shield(task)
            self._manual_paper_writing_triggered = False
            self._manual_paper_writing_task = None
            if not prepared:
                if self._running:
                    self._stop_for_proof_stage_error(
                        "the forced paper-writing handoff could not be prepared"
                    )
                return "error_preserved"
            if not self._running or self._stop_event.is_set():
                return "stopped"
        if not self._current_topic_id:
            return "complete"

        # Entering Lean proof verification is already past brainstorm aggregation.
        # Persist that handoff before the potentially long proof stage so a restart
        # cannot fall back to a fresh 0-count brainstorm loop.
        self._state.current_tier = "tier2_paper_writing"
        await self._recover_brainstorm_acceptance_count(self._current_topic_id)
        await self._save_workflow_state(
            tier="tier2_paper_writing",
            phase="brainstorm_proof_verification",
        )

        metadata = await brainstorm_memory.get_metadata(self._current_topic_id)
        brainstorm_content = await self._get_brainstorm_model_context(
            self._current_topic_id,
        )
        proof_status = await self._run_proof_verification(
            brainstorm_content,
            "brainstorm",
            self._current_topic_id,
            source_title=metadata.topic_prompt if metadata else "",
        )

        if proof_status != "complete":
            if proof_status == "error_preserved":
                self._stop_for_proof_stage_error(
                    "the proof check of the completed brainstorm ran into an error"
                )
            return proof_status

        if self._stop_event.is_set():
            return "stopped"

        await research_metadata.clear_proof_checkpoint("brainstorm", self._current_topic_id)
        await self._save_workflow_state(
            tier="tier2_paper_writing",
            phase="pre_paper_compilation",
        )
        return "complete"

    @staticmethod
    def _brainstorm_accepted_event_total(metadata: BrainstormMetadata) -> int:
        """Monotonic accepted-event count for a brainstorm topic.

        ``submission_count`` is the post-cleanup database size; legacy metadata
        may lack a maintained ``total_acceptances``, so never report less than
        what the database still retains.
        """
        return max(
            0,
            int(getattr(metadata, "total_acceptances", 0) or 0),
            int(metadata.submission_count or 0),
        )

    async def _recover_brainstorm_acceptance_count(self, topic_id: Optional[str]) -> int:
        """Recover a non-zero brainstorm acceptance count from durable files.

        Older workflow states can be stale around the proof handoff.  Use the
        current workflow count when present, but fall back to the monotonic
        accepted-event total in brainstorm metadata and finally to the database
        file so resume/status never shows a completed brainstorm as starting
        from zero.
        """
        if not topic_id:
            return self._acceptance_count

        recovered_count = max(0, int(self._acceptance_count or 0))
        metadata = await brainstorm_memory.get_metadata(topic_id)
        if metadata is not None:
            recovered_count = max(recovered_count, self._brainstorm_accepted_event_total(metadata))

        file_count = 0
        try:
            content = await self._get_brainstorm_model_context(topic_id)
            file_count = len(
                re.findall(r"^SUBMISSION\s+#\d+\s*\|", content or "", flags=re.MULTILINE)
            )
            recovered_count = max(recovered_count, file_count)
        except Exception as exc:
            logger.debug("Failed to recover brainstorm count for %s from file: %s", topic_id, exc)

        if recovered_count > (self._acceptance_count or 0):
            logger.info(
                "Recovered brainstorm acceptance count for %s: %s -> %s",
                topic_id,
                self._acceptance_count,
                recovered_count,
            )
            self._acceptance_count = recovered_count

        if metadata is not None:
            updates: Dict[str, int] = {}
            if recovered_count > int(getattr(metadata, "total_acceptances", 0) or 0):
                updates["total_acceptances"] = recovered_count
            # submission_count is the retained database size, never an event total.
            if file_count > int(metadata.submission_count or 0):
                updates["submission_count"] = file_count
            if updates:
                try:
                    await brainstorm_memory.update_metadata(topic_id, **updates)
                except Exception as exc:
                    logger.debug("Failed to update recovered brainstorm count for %s: %s", topic_id, exc)

        return self._acceptance_count

    async def _trigger_brainstorm_hard_limit(self, acceptance_count: int) -> None:
        """Record the brainstorm hard-limit transition exactly once."""
        self._acceptance_count = max(self._acceptance_count, int(acceptance_count or 0))
        if self._brainstorm_hard_limit_triggered:
            return

        self._brainstorm_hard_limit_triggered = True
        logger.info(
            "Hard limit of %s acceptances reached for %s. Forcing paper writing transition.",
            _BRAINSTORM_ACCEPTANCE_HARD_LIMIT,
            self._current_topic_id,
        )

        shared_training_size = 0
        try:
            shared_training_size = await shared_training_memory.get_insights_count()
        except Exception as exc:
            logger.debug("Failed to read live brainstorm size at hard limit: %s", exc)

        if self._current_topic_id:
            try:
                await brainstorm_memory.update_metadata(
                    self._current_topic_id,
                    submission_count=shared_training_size or self._acceptance_count,
                    total_acceptances=self._acceptance_count,
                )
            except Exception as exc:
                logger.debug("Failed to update hard-limit brainstorm metadata: %s", exc)

            await self._broadcast("brainstorm_hard_limit_reached", {
                "topic_id": self._current_topic_id,
                "acceptance_count": self._acceptance_count,
                "message": (
                    f"Brainstorm hard limit of {_BRAINSTORM_ACCEPTANCE_HARD_LIMIT} "
                    "acceptances reached. Forcing paper writing."
                )
            })

            await brainstorm_memory.mark_complete(self._current_topic_id)
            await research_metadata.mark_brainstorm_complete(self._current_topic_id)

        await self._save_workflow_state(tier="tier1_aggregation")
    
    async def initialize(
        self,
        user_research_prompt: str,
        submitter_configs: List[SubmitterConfig],
        validator_model: str,
        validator_context_window: int = 0,
        validator_max_tokens: int = 0,
        writer_model: str = "",
        writer_context_window: int = 0,
        writer_max_tokens: int = 0,
        high_param_model: str = "",
        high_param_context_window: int = 0,
        high_param_max_tokens: int = 0,
        critique_submitter_model: str = "",
        critique_submitter_context_window: int = 0,
        critique_submitter_max_tokens: int = 0,
        # OpenRouter provider configs for validator
        validator_provider: str = "lm_studio",
        validator_openrouter_provider: Optional[str] = None,
        validator_openrouter_reasoning_effort: str = "auto",
        validator_lm_studio_fallback: Optional[str] = None,
        # OpenRouter provider configs for writing submitter
        writer_provider: str = "lm_studio",
        writer_openrouter_provider: Optional[str] = None,
        writer_openrouter_reasoning_effort: str = "auto",
        writer_lm_studio_fallback: Optional[str] = None,
        # OpenRouter provider configs for Rigor & Proofs submitter
        high_param_provider: str = "lm_studio",
        high_param_openrouter_provider: Optional[str] = None,
        high_param_openrouter_reasoning_effort: str = "auto",
        high_param_lm_studio_fallback: Optional[str] = None,
        # Deprecated critique compatibility fields mirror Rigor & Proofs
        critique_submitter_provider: str = "lm_studio",
        critique_submitter_openrouter_provider: Optional[str] = None,
        critique_submitter_openrouter_reasoning_effort: str = "auto",
        critique_submitter_lm_studio_fallback: Optional[str] = None,
        # OpenRouter provider configs for Assistant proof retrieval/ranking
        assistant_provider: str = "lm_studio",
        assistant_model: str = "",
        assistant_openrouter_provider: Optional[str] = None,
        assistant_openrouter_reasoning_effort: str = "auto",
        assistant_lm_studio_fallback: Optional[str] = None,
        assistant_context_window: int = 0,
        assistant_max_tokens: int = 0,
        # Tier 3 Final Answer setting
        tier3_enabled: bool = False,
        creativity_emphasis_boost_enabled: bool = False,
        allow_mathematical_proofs: bool = True,
        allow_research_papers: bool = True,
        proof_competition: Optional[ProofCompetitionConfig] = None,
        proof_selection: Optional[ProofRoleRuntimeConfig] = None,
        validator_supercharge_enabled: bool = False,
        validator_supercharge_acceptance_depth: int = DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH,
        validator_temperature: Optional[float] = None,
        validator_max_call_seconds: Optional[int] = None,
        writer_supercharge_enabled: bool = False,
        writer_supercharge_acceptance_depth: int = DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH,
        writer_temperature: Optional[float] = None,
        writer_max_call_seconds: Optional[int] = None,
        high_param_supercharge_enabled: bool = False,
        high_param_supercharge_acceptance_depth: int = DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH,
        high_param_temperature: Optional[float] = None,
        high_param_max_call_seconds: Optional[int] = None,
        critique_submitter_supercharge_enabled: bool = False,
        critique_submitter_supercharge_acceptance_depth: int = DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH,
        critique_submitter_temperature: Optional[float] = None,
        critique_submitter_max_call_seconds: Optional[int] = None,
        assistant_supercharge_enabled: bool = False,
        assistant_supercharge_acceptance_depth: int = DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH,
        assistant_temperature: Optional[float] = None,
        assistant_max_call_seconds: Optional[int] = None,
    ) -> None:
        """Initialize the coordinator with configuration."""
        # Use first submitter config for autonomous agents (topic selector, etc.)
        # These agents are single-instance, not parallel like brainstorm submitters
        first_submitter_model = submitter_configs[0].model_id if submitter_configs else ""
        first_submitter_context = submitter_configs[0].context_window if submitter_configs else 0
        first_submitter_max_tokens = submitter_configs[0].max_output_tokens if submitter_configs else 0

        role_limits = {
            "brainstorm submitter": (first_submitter_context, first_submitter_max_tokens),
            "validator": (validator_context_window, validator_max_tokens),
            "Writing Submitter": (writer_context_window, writer_max_tokens),
            "Rigor & Proofs submitter": (high_param_context_window, high_param_max_tokens),
            "assistant": (assistant_context_window, assistant_max_tokens),
        }
        missing_limits = []
        invalid_limits = []
        for role, (context_window, max_tokens) in role_limits.items():
            context = int(context_window or 0)
            output = int(max_tokens or 0)
            if context <= 0 or output <= 0:
                missing_limits.append(role)
            elif output >= context:
                invalid_limits.append(role)
        if missing_limits:
            raise ValueError(
                "Autonomous research requires explicit positive context window and max output token settings for: "
                + ", ".join(missing_limits)
            )
        if invalid_limits:
            raise ValueError(
                "Autonomous research max output tokens must be smaller than the context window for: "
                + ", ".join(invalid_limits)
            )

        # Store configuration only after role limits validate, so failed starts do
        # not leave stale partial coordinator state behind.
        self._user_research_prompt = user_research_prompt
        self._submitter_configs = submitter_configs
        self._validator_model = validator_model
        self._validator_context = validator_context_window
        self._validator_max_tokens = validator_max_tokens
        
        # Compiler settings (separate from aggregator submitters)
        # Fallback to first submitter model if compiler models not specified
        self._writer_model = writer_model if writer_model else first_submitter_model
        self._high_param_model = high_param_model if high_param_model else first_submitter_model
        self._writer_context = writer_context_window
        self._high_param_context = high_param_context_window
        self._writer_max_tokens = writer_max_tokens
        self._high_param_max_tokens = high_param_max_tokens
        # Deprecated critique role fields are compatibility aliases. Critique
        # generation now runs on the Rigor & Proofs submitter settings.
        self._critique_submitter_model = self._high_param_model
        self._critique_submitter_context = self._high_param_context
        self._critique_submitter_max_tokens = self._high_param_max_tokens
        
        # Store OpenRouter provider configs for all roles
        self._validator_provider = validator_provider
        self._validator_openrouter_provider = validator_openrouter_provider
        self._validator_openrouter_reasoning_effort = validator_openrouter_reasoning_effort
        self._validator_lm_studio_fallback = validator_lm_studio_fallback
        self._writer_provider = writer_provider
        self._writer_openrouter_provider = writer_openrouter_provider
        self._writer_openrouter_reasoning_effort = writer_openrouter_reasoning_effort
        self._writer_lm_studio_fallback = writer_lm_studio_fallback
        self._high_param_provider = high_param_provider
        self._high_param_openrouter_provider = high_param_openrouter_provider
        self._high_param_openrouter_reasoning_effort = high_param_openrouter_reasoning_effort
        self._high_param_lm_studio_fallback = high_param_lm_studio_fallback
        self._critique_submitter_provider = self._high_param_provider
        self._critique_submitter_openrouter_provider = self._high_param_openrouter_provider
        self._critique_submitter_openrouter_reasoning_effort = self._high_param_openrouter_reasoning_effort
        self._critique_submitter_lm_studio_fallback = self._high_param_lm_studio_fallback
        self._assistant_provider = assistant_provider or validator_provider
        self._assistant_model = assistant_model or validator_model
        self._assistant_openrouter_provider = (
            assistant_openrouter_provider if assistant_model else validator_openrouter_provider
        )
        self._assistant_openrouter_reasoning_effort = (
            assistant_openrouter_reasoning_effort if assistant_model else validator_openrouter_reasoning_effort
        )
        self._assistant_lm_studio_fallback = (
            assistant_lm_studio_fallback if assistant_model else validator_lm_studio_fallback
        )
        self._assistant_context = assistant_context_window if assistant_model else validator_context_window
        self._assistant_max_tokens = assistant_max_tokens if assistant_model else validator_max_tokens
        self._assistant_supercharge_enabled = (
            assistant_supercharge_enabled if assistant_model else validator_supercharge_enabled
        )
        self._assistant_supercharge_acceptance_depth = (
            assistant_supercharge_acceptance_depth if assistant_model else validator_supercharge_acceptance_depth
        )
        self._assistant_temperature = (
            assistant_temperature if assistant_model else validator_temperature
        )
        self._assistant_max_call_seconds = (
            assistant_max_call_seconds if assistant_model else validator_max_call_seconds
        )
        self._allow_mathematical_proofs = bool(allow_mathematical_proofs)
        self._proof_competition = (
            ProofCompetitionConfig.model_validate(proof_competition or {}).model_copy(deep=True)
            if self._allow_mathematical_proofs else ProofCompetitionConfig()
        )
        self._proof_selection = (
            ProofRoleRuntimeConfig.model_validate(proof_selection).model_copy(deep=True)
            if proof_selection is not None and self._allow_mathematical_proofs
            else None
        )
        if not self._allow_mathematical_proofs:
            # The coordinator is a singleton, so a new papers-only run must not
            # inherit proof emphasis from a prior proof-enabled run.
            self._proof_framing_active = False
            self._proof_framing_context = ""
            self._proof_framing_reasoning = "Mathematical proof outputs are disabled for this run."
        self._allow_research_papers = bool(allow_research_papers)
        self._tier3_enabled = bool(tier3_enabled and self._allow_research_papers)
        self._creativity_emphasis_boost_enabled = creativity_emphasis_boost_enabled
        self._validator_supercharge_enabled = validator_supercharge_enabled
        self._validator_supercharge_acceptance_depth = validator_supercharge_acceptance_depth
        self._validator_temperature = validator_temperature
        self._validator_max_call_seconds = validator_max_call_seconds
        self._writer_supercharge_enabled = writer_supercharge_enabled
        self._writer_supercharge_acceptance_depth = writer_supercharge_acceptance_depth
        self._writer_temperature = writer_temperature
        self._writer_max_call_seconds = writer_max_call_seconds
        self._high_param_supercharge_enabled = high_param_supercharge_enabled
        self._high_param_supercharge_acceptance_depth = high_param_supercharge_acceptance_depth
        self._high_param_temperature = high_param_temperature
        self._high_param_max_call_seconds = high_param_max_call_seconds
        self._critique_submitter_supercharge_enabled = self._high_param_supercharge_enabled
        self._critique_submitter_supercharge_acceptance_depth = self._high_param_supercharge_acceptance_depth
        self._critique_submitter_temperature = self._high_param_temperature
        self._critique_submitter_max_call_seconds = self._high_param_max_call_seconds
        
        logger.info(f"Autonomous coordinator initializing with {len(submitter_configs)} submitters")
        for config in submitter_configs:
            label = "(Main Submitter)" if config.submitter_id == 1 else ""
            logger.info(f"  Submitter {config.submitter_id} {label}: model={config.model_id}, context={config.context_window}")
        
        # PRIORITY 1: Check for interrupted session in auto_sessions/
        # This takes precedence over legacy paths and new session creation
        interrupted_session = await session_manager.find_interrupted_session(system_config.auto_sessions_base_dir)

        # Chroma is derived state. Windows startup replaces prior-process native
        # state before any workflow opens it; session resume then lazily indexes
        # the durable sources it needs. A new run also requests an empty
        # in-process cache so no previous active workflow sources remain. This
        # happens before any new session folder is created, so a failed reset
        # leaves no empty session behind.
        await autonomous_rag_manager.reset()
        if interrupted_session:
            logger.info("Autonomous session resume will rebuild required RAG sources lazily")
        else:
            logger.info("Preparing fresh atomic RAG cache for new autonomous session...")
            await rag_manager.clear_all_documents_async()
            logger.info("Fresh autonomous RAG cache prepared")

        metadata_prompt = user_research_prompt
        if interrupted_session:
            session_id = interrupted_session["session_id"]
            logger.info(f"Found interrupted session: {session_id}")
            logger.info(f"  User prompt: {interrupted_session['user_prompt'][:100]}...")
            logger.info(f"  Last updated: {interrupted_session['last_updated']}")
            logger.info(f"  Tier: {interrupted_session['workflow_state'].get('current_tier')}")
            logger.info(f"  Topic: {interrupted_session['workflow_state'].get('current_topic_id')}")
            logger.info(f"  Acceptances: {interrupted_session['workflow_state'].get('acceptance_count', 0)}")
            
            # Resume the interrupted session
            await session_manager.resume_session(session_id, system_config.auto_sessions_base_dir)
            logger.info(f"Session resumed: {session_manager.session_id}")
            
            # Configure memory systems to use session paths
            brainstorm_memory.set_session_manager(session_manager)
            paper_library.set_session_manager(session_manager)
            research_metadata.set_session_manager(session_manager)
            final_answer_memory.set_session_manager(session_manager)
            proof_database.set_session_manager(session_manager)
            
            # Override the user_research_prompt with the one from the interrupted session
            # This ensures we continue with the same research goal
            self._user_research_prompt = interrupted_session["user_prompt"]
            # The session metadata is already the source of truth on resume.
            # Loading without a prompt avoids overwriting proof-framed prompt state
            # with a fresh Start request or base-only browser draft.
            metadata_prompt = ""
        else:
            # PRIORITY 2: Check for existing legacy data 
            # If legacy data exists, use it instead of creating empty new session
            legacy_papers_dir = Path(system_config.auto_papers_dir)
            legacy_brainstorms_dir = Path(system_config.auto_brainstorms_dir)
            
            # Count existing papers and brainstorms in legacy locations
            legacy_paper_count = len(list(legacy_papers_dir.glob("paper_*.txt"))) if legacy_papers_dir.exists() else 0
            legacy_brainstorm_count = len(list(legacy_brainstorms_dir.glob("brainstorm_*.txt"))) if legacy_brainstorms_dir.exists() else 0
            
            use_legacy_paths = legacy_paper_count > 0 or legacy_brainstorm_count > 0
            
            if use_legacy_paths:
                logger.info(f"Found existing legacy data: {legacy_paper_count} papers, {legacy_brainstorm_count} brainstorms")
                logger.info("Using legacy paths instead of creating new session (to preserve existing work)")
                # Don't set session manager - memory modules will use default legacy paths
                # Clear any previous session manager state
                await session_manager.clear()
                proof_database.set_session_manager(None)
            else:
                # PRIORITY 3: No interrupted session, no legacy data - create new session folder
                await session_manager.initialize(user_research_prompt, system_config.auto_sessions_base_dir)
                logger.info(f"New session initialized: {session_manager.session_id}")
                
                # Configure memory systems to use session paths
                brainstorm_memory.set_session_manager(session_manager)
                paper_library.set_session_manager(session_manager)
                research_metadata.set_session_manager(session_manager)
                final_answer_memory.set_session_manager(session_manager)
                proof_database.set_session_manager(session_manager)
        
        # Initialize memory systems
        await brainstorm_memory.initialize()
        await paper_library.initialize()
        await research_metadata.initialize(metadata_prompt)
        await proof_database.initialize()
        await autonomous_rejection_logs.initialize()

        self._base_user_research_prompt = await research_metadata.get_base_user_prompt()
        if not self._base_user_research_prompt:
            self._base_user_research_prompt = self._user_research_prompt

        # Now initialize with fresh state
        await autonomous_rag_manager.initialize()
        
        # Initialize agents (use first submitter for single-instance agents)
        self._topic_selector = TopicSelectorAgent(
            model_id=first_submitter_model,
            context_window=first_submitter_context,
            max_output_tokens=first_submitter_max_tokens
        )
        
        self._topic_validator = TopicValidatorAgent(
            model_id=validator_model,
            context_window=validator_context_window,
            max_output_tokens=validator_max_tokens
        )
        
        self._completion_reviewer = CompletionReviewerAgent(
            model_id=first_submitter_model,  # Same model for self-validation
            context_window=first_submitter_context,
            max_output_tokens=first_submitter_max_tokens
        )
        
        self._reference_selector = ReferenceSelectorAgent(
            model_id=first_submitter_model,
            context_window=first_submitter_context,
            max_output_tokens=first_submitter_max_tokens
        )
        
        self._title_selector = PaperTitleSelectorAgent(
            model_id=first_submitter_model,
            validator_model_id=validator_model,
            context_window=first_submitter_context,
            max_output_tokens=first_submitter_max_tokens,
            validator_context_window=validator_context_window,
            validator_max_output_tokens=validator_max_tokens,
        )
        
        self._redundancy_checker = PaperRedundancyChecker(
            model_id=validator_model,
            context_window=validator_context_window,
            max_output_tokens=validator_max_tokens
        )
        
        # Initialize Tier 3 Final Answer Agents
        self._certainty_assessor = CertaintyAssessor(
            submitter_model=first_submitter_model,
            validator_model=validator_model,
            context_window=first_submitter_context,
            max_output_tokens=first_submitter_max_tokens,
            validator_context_window=validator_context_window,
            validator_max_output_tokens=validator_max_tokens,
        )
        
        self._format_selector = AnswerFormatSelector(
            submitter_model=first_submitter_model,
            validator_model=validator_model,
            context_window=first_submitter_context,
            max_output_tokens=first_submitter_max_tokens,
            validator_context_window=validator_context_window,
            validator_max_output_tokens=validator_max_tokens,
        )
        
        self._volume_organizer = VolumeOrganizer(
            submitter_model=first_submitter_model,
            validator_model=validator_model,
            context_window=first_submitter_context,
            max_output_tokens=first_submitter_max_tokens,
            validator_context_window=validator_context_window,
            validator_max_output_tokens=validator_max_tokens,
        )
        await self._initialize_solution_path_manager()
        for agent in (self._certainty_assessor, self._format_selector, self._volume_organizer):
            agent.should_stop = self._stop_event.is_set
        for agent in (
            self._topic_selector, self._topic_validator, self._completion_reviewer,
            self._reference_selector, self._title_selector, self._redundancy_checker,
            self._certainty_assessor, self._format_selector, self._volume_organizer,
        ):
            setattr(agent, "solution_path_manager", self.solution_path_manager)
        self._proof_verification_stage.solution_path_manager = self.solution_path_manager
        
        # Initialize Tier 3 memory
        await final_answer_memory.initialize()
        
        # CRITICAL: Configure roles with api_client_manager so routing works correctly
        # Configure first submitter (used by topic selector, completion reviewer, reference selector, title selector)
        first_config = submitter_configs[0] if submitter_configs else SubmitterConfig(submitter_id=1, model_id=first_submitter_model)
        first_supercharge_enabled = first_config.supercharge_enabled if hasattr(first_config, 'supercharge_enabled') else False
        first_supercharge_acceptance_depth = getattr(
            first_config, "supercharge_acceptance_depth", DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH
        )
        first_temperature = getattr(first_config, 'temperature', None)
        first_max_call_seconds = getattr(first_config, 'max_call_seconds', None)
        first_reasoning_effort = getattr(first_config, "openrouter_reasoning_effort", "auto")
        api_client_manager.configure_role(
            "autonomous_topic_selector",
            ModelConfig(
                provider=first_config.provider if hasattr(first_config, 'provider') else "lm_studio",
                model_id=first_submitter_model,
                openrouter_model_id=first_config.openrouter_model_id if hasattr(first_config, 'openrouter_model_id') else None,
                openrouter_provider=first_config.openrouter_provider if hasattr(first_config, 'openrouter_provider') else None,
                openrouter_reasoning_effort=first_reasoning_effort,
                lm_studio_fallback_id=first_config.lm_studio_fallback_id if hasattr(first_config, 'lm_studio_fallback_id') else None,
                context_window=first_submitter_context,
                max_output_tokens=first_submitter_max_tokens,
                supercharge_enabled=first_supercharge_enabled,
                supercharge_acceptance_depth=first_supercharge_acceptance_depth,
                temperature=first_temperature,
                max_call_seconds=first_max_call_seconds,
            )
        )
        
        api_client_manager.configure_role(
            "autonomous_completion_reviewer",
            ModelConfig(
                provider=first_config.provider if hasattr(first_config, 'provider') else "lm_studio",
                model_id=first_submitter_model,
                openrouter_model_id=first_config.openrouter_model_id if hasattr(first_config, 'openrouter_model_id') else None,
                openrouter_provider=first_config.openrouter_provider if hasattr(first_config, 'openrouter_provider') else None,
                openrouter_reasoning_effort=first_reasoning_effort,
                lm_studio_fallback_id=first_config.lm_studio_fallback_id if hasattr(first_config, 'lm_studio_fallback_id') else None,
                context_window=first_submitter_context,
                max_output_tokens=first_submitter_max_tokens,
                supercharge_enabled=first_supercharge_enabled,
                supercharge_acceptance_depth=first_supercharge_acceptance_depth,
                temperature=first_temperature,
                max_call_seconds=first_max_call_seconds,
            )
        )
        
        api_client_manager.configure_role(
            "autonomous_reference_selector",
            ModelConfig(
                provider=first_config.provider if hasattr(first_config, 'provider') else "lm_studio",
                model_id=first_submitter_model,
                openrouter_model_id=first_config.openrouter_model_id if hasattr(first_config, 'openrouter_model_id') else None,
                openrouter_provider=first_config.openrouter_provider if hasattr(first_config, 'openrouter_provider') else None,
                openrouter_reasoning_effort=first_reasoning_effort,
                lm_studio_fallback_id=first_config.lm_studio_fallback_id if hasattr(first_config, 'lm_studio_fallback_id') else None,
                context_window=first_submitter_context,
                max_output_tokens=first_submitter_max_tokens,
                supercharge_enabled=first_supercharge_enabled,
                supercharge_acceptance_depth=first_supercharge_acceptance_depth,
                temperature=first_temperature,
                max_call_seconds=first_max_call_seconds,
            )
        )
        
        api_client_manager.configure_role(
            "autonomous_paper_title_selector",
            ModelConfig(
                provider=first_config.provider if hasattr(first_config, 'provider') else "lm_studio",
                model_id=first_submitter_model,
                openrouter_model_id=first_config.openrouter_model_id if hasattr(first_config, 'openrouter_model_id') else None,
                openrouter_provider=first_config.openrouter_provider if hasattr(first_config, 'openrouter_provider') else None,
                openrouter_reasoning_effort=first_reasoning_effort,
                lm_studio_fallback_id=first_config.lm_studio_fallback_id if hasattr(first_config, 'lm_studio_fallback_id') else None,
                context_window=first_submitter_context,
                max_output_tokens=first_submitter_max_tokens,
                supercharge_enabled=first_supercharge_enabled,
                supercharge_acceptance_depth=first_supercharge_acceptance_depth,
                temperature=first_temperature,
                max_call_seconds=first_max_call_seconds,
            )
        )
        api_client_manager.configure_role(
            "autonomous_paper_title_validator",
            ModelConfig(
                provider=validator_provider,
                model_id=validator_model,
                openrouter_model_id=validator_model if validator_provider == "openrouter" else None,
                openrouter_provider=validator_openrouter_provider,
                openrouter_reasoning_effort=validator_openrouter_reasoning_effort,
                lm_studio_fallback_id=validator_lm_studio_fallback,
                context_window=validator_context_window,
                max_output_tokens=validator_max_tokens,
                supercharge_enabled=validator_supercharge_enabled,
                supercharge_acceptance_depth=validator_supercharge_acceptance_depth,
                temperature=validator_temperature,
                max_call_seconds=validator_max_call_seconds,
            )
        )
        
        # Configure validator
        api_client_manager.configure_role(
            "autonomous_topic_validator",
            ModelConfig(
                provider=validator_provider,
                model_id=validator_model,
                openrouter_model_id=validator_model if validator_provider == "openrouter" else None,
                openrouter_provider=validator_openrouter_provider,
                openrouter_reasoning_effort=validator_openrouter_reasoning_effort,
                lm_studio_fallback_id=validator_lm_studio_fallback,
                context_window=validator_context_window,
                max_output_tokens=validator_max_tokens,
                supercharge_enabled=validator_supercharge_enabled,
                supercharge_acceptance_depth=validator_supercharge_acceptance_depth,
                temperature=validator_temperature,
                max_call_seconds=validator_max_call_seconds,
            )
        )
        
        api_client_manager.configure_role(
            "autonomous_paper_redundancy_checker",
            ModelConfig(
                provider=validator_provider,
                model_id=validator_model,
                openrouter_model_id=validator_model if validator_provider == "openrouter" else None,
                openrouter_provider=validator_openrouter_provider,
                openrouter_reasoning_effort=validator_openrouter_reasoning_effort,
                lm_studio_fallback_id=validator_lm_studio_fallback,
                context_window=validator_context_window,
                max_output_tokens=validator_max_tokens,
                supercharge_enabled=validator_supercharge_enabled,
                supercharge_acceptance_depth=validator_supercharge_acceptance_depth,
                temperature=validator_temperature,
                max_call_seconds=validator_max_call_seconds,
            )
        )

        autonomous_assistant_config = ModelConfig(
            provider=self._assistant_provider,
            model_id=self._assistant_model,
            openrouter_model_id=self._assistant_model if self._assistant_provider == "openrouter" else None,
            openrouter_provider=self._assistant_openrouter_provider,
            openrouter_reasoning_effort=self._assistant_openrouter_reasoning_effort,
            lm_studio_fallback_id=self._assistant_lm_studio_fallback,
            context_window=self._assistant_context,
            max_output_tokens=self._assistant_max_tokens,
            supercharge_enabled=self._assistant_supercharge_enabled,
            supercharge_acceptance_depth=self._assistant_supercharge_acceptance_depth,
            temperature=self._assistant_temperature,
            max_call_seconds=self._assistant_max_call_seconds,
        )
        api_client_manager.configure_role("autonomous_assistant", autonomous_assistant_config)
        # Autonomous topic/title/Tier 1 brainstorm phases use child Aggregator
        # submitters, and Tier 2 paper writing uses a child Compiler. Alias
        # both Assistant roles to the run-level Assistant model.
        api_client_manager.configure_role("aggregator_assistant", autonomous_assistant_config)
        api_client_manager.configure_role("compiler_assistant", autonomous_assistant_config)

        api_client_manager.configure_role(
            "autonomous_proof_identification_brainstorm",
            self._proof_selection_model_config() or ModelConfig(
                provider=high_param_provider,
                model_id=self._high_param_model,
                openrouter_model_id=self._high_param_model if high_param_provider == "openrouter" else None,
                openrouter_provider=high_param_openrouter_provider,
                openrouter_reasoning_effort=high_param_openrouter_reasoning_effort,
                lm_studio_fallback_id=high_param_lm_studio_fallback,
                context_window=self._high_param_context,
                max_output_tokens=self._high_param_max_tokens,
                supercharge_enabled=high_param_supercharge_enabled,
                supercharge_acceptance_depth=high_param_supercharge_acceptance_depth,
                temperature=high_param_temperature,
                max_call_seconds=high_param_max_call_seconds,
            )
        )

        api_client_manager.configure_role(
            "autonomous_proof_lemma_search_brainstorm",
            ModelConfig(
                provider=high_param_provider,
                model_id=self._high_param_model,
                openrouter_model_id=self._high_param_model if high_param_provider == "openrouter" else None,
                openrouter_provider=high_param_openrouter_provider,
                openrouter_reasoning_effort=high_param_openrouter_reasoning_effort,
                lm_studio_fallback_id=high_param_lm_studio_fallback,
                context_window=self._high_param_context,
                max_output_tokens=self._high_param_max_tokens,
                supercharge_enabled=high_param_supercharge_enabled,
                supercharge_acceptance_depth=high_param_supercharge_acceptance_depth,
                temperature=high_param_temperature,
                max_call_seconds=high_param_max_call_seconds,
            )
        )

        api_client_manager.configure_role(
            "autonomous_proof_framing_gate",
            ModelConfig(
                provider=first_config.provider if hasattr(first_config, 'provider') else "lm_studio",
                model_id=first_submitter_model,
                openrouter_model_id=first_config.openrouter_model_id if hasattr(first_config, 'openrouter_model_id') else None,
                openrouter_provider=first_config.openrouter_provider if hasattr(first_config, 'openrouter_provider') else None,
                openrouter_reasoning_effort=first_reasoning_effort,
                lm_studio_fallback_id=first_config.lm_studio_fallback_id if hasattr(first_config, 'lm_studio_fallback_id') else None,
                context_window=first_submitter_context,
                max_output_tokens=first_submitter_max_tokens,
                supercharge_enabled=first_supercharge_enabled,
                supercharge_acceptance_depth=first_supercharge_acceptance_depth,
                temperature=first_temperature,
                max_call_seconds=first_max_call_seconds,
            )
        )

        api_client_manager.configure_role(
            "autonomous_proof_formalization_brainstorm",
            ModelConfig(
                provider=high_param_provider,
                model_id=self._high_param_model,
                openrouter_model_id=self._high_param_model if high_param_provider == "openrouter" else None,
                openrouter_provider=high_param_openrouter_provider,
                openrouter_reasoning_effort=high_param_openrouter_reasoning_effort,
                lm_studio_fallback_id=high_param_lm_studio_fallback,
                context_window=self._high_param_context,
                max_output_tokens=self._high_param_max_tokens,
                supercharge_enabled=high_param_supercharge_enabled,
                supercharge_acceptance_depth=high_param_supercharge_acceptance_depth,
                temperature=high_param_temperature,
                max_call_seconds=high_param_max_call_seconds,
            )
        )

        api_client_manager.configure_role(
            "autonomous_proof_identification_paper",
            self._proof_selection_model_config() or ModelConfig(
                provider=high_param_provider,
                model_id=self._high_param_model,
                openrouter_model_id=self._high_param_model if high_param_provider == "openrouter" else None,
                openrouter_provider=high_param_openrouter_provider,
                openrouter_reasoning_effort=high_param_openrouter_reasoning_effort,
                lm_studio_fallback_id=high_param_lm_studio_fallback,
                context_window=self._high_param_context,
                max_output_tokens=self._high_param_max_tokens,
                supercharge_enabled=high_param_supercharge_enabled,
                supercharge_acceptance_depth=high_param_supercharge_acceptance_depth,
                temperature=high_param_temperature,
                max_call_seconds=high_param_max_call_seconds,
            )
        )

        api_client_manager.configure_role(
            "autonomous_proof_lemma_search_paper",
            ModelConfig(
                provider=high_param_provider,
                model_id=self._high_param_model,
                openrouter_model_id=self._high_param_model if high_param_provider == "openrouter" else None,
                openrouter_provider=high_param_openrouter_provider,
                openrouter_reasoning_effort=high_param_openrouter_reasoning_effort,
                lm_studio_fallback_id=high_param_lm_studio_fallback,
                context_window=self._high_param_context,
                max_output_tokens=self._high_param_max_tokens,
                supercharge_enabled=high_param_supercharge_enabled,
                supercharge_acceptance_depth=high_param_supercharge_acceptance_depth,
                temperature=high_param_temperature,
                max_call_seconds=high_param_max_call_seconds,
            )
        )

        api_client_manager.configure_role(
            "autonomous_proof_formalization_paper",
            ModelConfig(
                provider=high_param_provider,
                model_id=self._high_param_model,
                openrouter_model_id=self._high_param_model if high_param_provider == "openrouter" else None,
                openrouter_provider=high_param_openrouter_provider,
                openrouter_reasoning_effort=high_param_openrouter_reasoning_effort,
                lm_studio_fallback_id=high_param_lm_studio_fallback,
                context_window=self._high_param_context,
                max_output_tokens=self._high_param_max_tokens,
                supercharge_enabled=high_param_supercharge_enabled,
                supercharge_acceptance_depth=high_param_supercharge_acceptance_depth,
                temperature=high_param_temperature,
                max_call_seconds=high_param_max_call_seconds,
            )
        )

        proof_novelty_config = ModelConfig(
            provider=validator_provider,
            model_id=validator_model,
            openrouter_model_id=validator_model if validator_provider == "openrouter" else None,
            openrouter_provider=validator_openrouter_provider,
            openrouter_reasoning_effort=validator_openrouter_reasoning_effort,
            lm_studio_fallback_id=validator_lm_studio_fallback,
            context_window=validator_context_window,
            max_output_tokens=validator_max_tokens,
            supercharge_enabled=validator_supercharge_enabled,
            supercharge_acceptance_depth=validator_supercharge_acceptance_depth,
            temperature=validator_temperature,
            max_call_seconds=validator_max_call_seconds,
        )
        # ProofVerificationStage scopes automatic validator calls by source type.
        # Configure every ID it can emit so a scoped call cannot silently fall
        # through to the API router's unconfigured-role LM Studio default.
        for proof_novelty_role_id in _AUTOMATIC_PROOF_NOVELTY_ROLE_IDS:
            api_client_manager.configure_role(
                proof_novelty_role_id,
                proof_novelty_config,
            )
        for proof_list_validator_role_id in _AUTOMATIC_PROOF_LIST_VALIDATOR_ROLE_IDS:
            api_client_manager.configure_role(
                proof_list_validator_role_id,
                proof_novelty_config,
            )

        api_client_manager.configure_role(
            "autonomous_proof_identification_manual_brainstorm",
            self._proof_selection_model_config() or ModelConfig(
                provider=high_param_provider,
                model_id=self._high_param_model,
                openrouter_model_id=self._high_param_model if high_param_provider == "openrouter" else None,
                openrouter_provider=high_param_openrouter_provider,
                openrouter_reasoning_effort=high_param_openrouter_reasoning_effort,
                lm_studio_fallback_id=high_param_lm_studio_fallback,
                context_window=self._high_param_context,
                max_output_tokens=self._high_param_max_tokens,
                supercharge_enabled=high_param_supercharge_enabled,
                supercharge_acceptance_depth=high_param_supercharge_acceptance_depth,
                temperature=high_param_temperature,
                max_call_seconds=high_param_max_call_seconds,
            )
        )

        api_client_manager.configure_role(
            "autonomous_proof_lemma_search_manual_brainstorm",
            ModelConfig(
                provider=high_param_provider,
                model_id=self._high_param_model,
                openrouter_model_id=self._high_param_model if high_param_provider == "openrouter" else None,
                openrouter_provider=high_param_openrouter_provider,
                openrouter_reasoning_effort=high_param_openrouter_reasoning_effort,
                lm_studio_fallback_id=high_param_lm_studio_fallback,
                context_window=self._high_param_context,
                max_output_tokens=self._high_param_max_tokens,
                supercharge_enabled=high_param_supercharge_enabled,
                supercharge_acceptance_depth=high_param_supercharge_acceptance_depth,
                temperature=high_param_temperature,
                max_call_seconds=high_param_max_call_seconds,
            )
        )

        api_client_manager.configure_role(
            "autonomous_proof_formalization_manual_brainstorm",
            ModelConfig(
                provider=high_param_provider,
                model_id=self._high_param_model,
                openrouter_model_id=self._high_param_model if high_param_provider == "openrouter" else None,
                openrouter_provider=high_param_openrouter_provider,
                openrouter_reasoning_effort=high_param_openrouter_reasoning_effort,
                lm_studio_fallback_id=high_param_lm_studio_fallback,
                context_window=self._high_param_context,
                max_output_tokens=self._high_param_max_tokens,
                supercharge_enabled=high_param_supercharge_enabled,
                supercharge_acceptance_depth=high_param_supercharge_acceptance_depth,
                temperature=high_param_temperature,
                max_call_seconds=high_param_max_call_seconds,
            )
        )

        api_client_manager.configure_role(
            "autonomous_proof_identification_manual_paper",
            self._proof_selection_model_config() or ModelConfig(
                provider=high_param_provider,
                model_id=self._high_param_model,
                openrouter_model_id=self._high_param_model if high_param_provider == "openrouter" else None,
                openrouter_provider=high_param_openrouter_provider,
                openrouter_reasoning_effort=high_param_openrouter_reasoning_effort,
                lm_studio_fallback_id=high_param_lm_studio_fallback,
                context_window=self._high_param_context,
                max_output_tokens=self._high_param_max_tokens,
                supercharge_enabled=high_param_supercharge_enabled,
                supercharge_acceptance_depth=high_param_supercharge_acceptance_depth,
                temperature=high_param_temperature,
                max_call_seconds=high_param_max_call_seconds,
            )
        )

        api_client_manager.configure_role(
            "autonomous_proof_lemma_search_manual_paper",
            ModelConfig(
                provider=high_param_provider,
                model_id=self._high_param_model,
                openrouter_model_id=self._high_param_model if high_param_provider == "openrouter" else None,
                openrouter_provider=high_param_openrouter_provider,
                openrouter_reasoning_effort=high_param_openrouter_reasoning_effort,
                lm_studio_fallback_id=high_param_lm_studio_fallback,
                context_window=self._high_param_context,
                max_output_tokens=self._high_param_max_tokens,
                supercharge_enabled=high_param_supercharge_enabled,
                supercharge_acceptance_depth=high_param_supercharge_acceptance_depth,
                temperature=high_param_temperature,
                max_call_seconds=high_param_max_call_seconds,
            )
        )

        api_client_manager.configure_role(
            "autonomous_proof_formalization_manual_paper",
            ModelConfig(
                provider=high_param_provider,
                model_id=self._high_param_model,
                openrouter_model_id=self._high_param_model if high_param_provider == "openrouter" else None,
                openrouter_provider=high_param_openrouter_provider,
                openrouter_reasoning_effort=high_param_openrouter_reasoning_effort,
                lm_studio_fallback_id=high_param_lm_studio_fallback,
                context_window=self._high_param_context,
                max_output_tokens=self._high_param_max_tokens,
                supercharge_enabled=high_param_supercharge_enabled,
                supercharge_acceptance_depth=high_param_supercharge_acceptance_depth,
                temperature=high_param_temperature,
                max_call_seconds=high_param_max_call_seconds,
            )
        )

        await research_metadata.set_proof_runtime_config(self._build_proof_runtime_config_snapshot())
        
        # Configure Tier 3 Final Answer agents (certainty assessor, format selector, volume organizer)
        # These use the first submitter model configuration
        api_client_manager.configure_role(
            "autonomous_certainty_assessor",
            ModelConfig(
                provider=first_config.provider if hasattr(first_config, 'provider') else "lm_studio",
                model_id=first_submitter_model,
                openrouter_model_id=first_config.openrouter_model_id if hasattr(first_config, 'openrouter_model_id') else None,
                openrouter_provider=first_config.openrouter_provider if hasattr(first_config, 'openrouter_provider') else None,
                openrouter_reasoning_effort=first_reasoning_effort,
                lm_studio_fallback_id=first_config.lm_studio_fallback_id if hasattr(first_config, 'lm_studio_fallback_id') else None,
                context_window=first_submitter_context,
                max_output_tokens=first_submitter_max_tokens,
                supercharge_enabled=first_supercharge_enabled,
                supercharge_acceptance_depth=first_supercharge_acceptance_depth,
                temperature=first_temperature,
                max_call_seconds=first_max_call_seconds,
            )
        )
        tier3_validator_config = ModelConfig(
            provider=validator_provider,
            model_id=validator_model,
            openrouter_model_id=validator_model if validator_provider == "openrouter" else None,
            openrouter_provider=validator_openrouter_provider,
            openrouter_reasoning_effort=validator_openrouter_reasoning_effort,
            lm_studio_fallback_id=validator_lm_studio_fallback,
            context_window=validator_context_window,
            max_output_tokens=validator_max_tokens,
            supercharge_enabled=validator_supercharge_enabled,
            supercharge_acceptance_depth=validator_supercharge_acceptance_depth,
            temperature=validator_temperature,
            max_call_seconds=validator_max_call_seconds,
        )
        api_client_manager.configure_role(
            "autonomous_certainty_assessor_validator",
            tier3_validator_config,
        )
        
        api_client_manager.configure_role(
            "autonomous_format_selector",
            ModelConfig(
                provider=first_config.provider if hasattr(first_config, 'provider') else "lm_studio",
                model_id=first_submitter_model,
                openrouter_model_id=first_config.openrouter_model_id if hasattr(first_config, 'openrouter_model_id') else None,
                openrouter_provider=first_config.openrouter_provider if hasattr(first_config, 'openrouter_provider') else None,
                openrouter_reasoning_effort=first_reasoning_effort,
                lm_studio_fallback_id=first_config.lm_studio_fallback_id if hasattr(first_config, 'lm_studio_fallback_id') else None,
                context_window=first_submitter_context,
                max_output_tokens=first_submitter_max_tokens,
                supercharge_enabled=first_supercharge_enabled,
                supercharge_acceptance_depth=first_supercharge_acceptance_depth,
                temperature=first_temperature,
                max_call_seconds=first_max_call_seconds,
            )
        )
        api_client_manager.configure_role(
            "autonomous_format_selector_validator",
            tier3_validator_config,
        )
        
        api_client_manager.configure_role(
            "autonomous_volume_organizer",
            ModelConfig(
                provider=first_config.provider if hasattr(first_config, 'provider') else "lm_studio",
                model_id=first_submitter_model,
                openrouter_model_id=first_config.openrouter_model_id if hasattr(first_config, 'openrouter_model_id') else None,
                openrouter_provider=first_config.openrouter_provider if hasattr(first_config, 'openrouter_provider') else None,
                openrouter_reasoning_effort=first_reasoning_effort,
                lm_studio_fallback_id=first_config.lm_studio_fallback_id if hasattr(first_config, 'lm_studio_fallback_id') else None,
                context_window=first_submitter_context,
                max_output_tokens=first_submitter_max_tokens,
                supercharge_enabled=first_supercharge_enabled,
                supercharge_acceptance_depth=first_supercharge_acceptance_depth,
                temperature=first_temperature,
                max_call_seconds=first_max_call_seconds,
            )
        )
        api_client_manager.configure_role(
            "autonomous_volume_organizer_validator",
            tier3_validator_config,
        )
        
        logger.info("Configured Tier 3 Final Answer agents with api_client_manager")
        
        # Set up task tracking callbacks for workflow panel integration
        self._topic_selector.set_task_tracking_callback(self._handle_task_event)
        self._topic_validator.set_task_tracking_callback(self._handle_task_event)
        self._completion_reviewer.set_task_tracking_callback(self._handle_task_event)
        self._reference_selector.set_task_tracking_callback(self._handle_task_event)
        self._title_selector.set_task_tracking_callback(self._handle_task_event)
        self._redundancy_checker.set_task_tracking_callback(self._handle_task_event)
        self._certainty_assessor.set_task_tracking_callback(self._handle_task_event)
        self._format_selector.set_task_tracking_callback(self._handle_task_event)
        self._volume_organizer.set_task_tracking_callback(self._handle_task_event)
        
        # Load existing stats
        stats = await research_metadata.get_stats()
        self._papers_completed_count = stats.get("total_papers_completed", 0)
        self._last_redundancy_check_at = self._papers_completed_count
        
        # Check for interrupted workflow (crash recovery) BEFORE initializing tier3 tracking
        # This ensures we restore the saved value if it exists
        has_crash_recovery = research_metadata.has_interrupted_workflow()
        self._proof_framing_unresolved = False
        await self._check_resume_state()
        
        # Initialize Tier 3 check tracking from actual library count
        # (only if not restored from crash recovery, or if restored value was 0)
        if not has_crash_recovery or self._last_tier3_check_at == 0:
            paper_counts = await paper_library.count_papers()
            self._last_tier3_check_at = paper_counts["active"]
        
        logger.info("AutonomousCoordinator initialized")
        
        # Initialize workflow predictions
        await self.refresh_workflow_predictions()
    
    async def _check_resume_state(self) -> None:
        """Check if there's an interrupted workflow to resume."""
        if research_metadata.has_interrupted_workflow():
            raw_workflow_state = await research_metadata.get_workflow_state()
            workflow_state = await self._normalize_resume_state(raw_workflow_state)
            if workflow_state != raw_workflow_state:
                await research_metadata.save_workflow_state(workflow_state)
            logger.info(f"Found interrupted workflow state: tier={workflow_state.get('current_tier')}")
            
            # Restore internal state from saved workflow state
            self._current_topic_id = workflow_state.get("current_topic_id")
            self._current_paper_id = workflow_state.get("current_paper_id")
            self._current_reference_papers = workflow_state.get("reference_paper_ids", [])
            self._current_reference_brainstorms = workflow_state.get("reference_brainstorm_ids", [])
            self._current_paper_title = workflow_state.get("current_paper_title")
            self._acceptance_count = workflow_state.get("acceptance_count", 0)
            self._solution_path_acceptance_count = workflow_state.get(
                "solution_path_acceptance_count",
                self._acceptance_count,
            )
            if self._current_topic_id:
                await self._recover_brainstorm_acceptance_count(self._current_topic_id)
            self._rejection_count = workflow_state.get("rejection_count", 0)
            self._consecutive_rejections = workflow_state.get("consecutive_rejections", 0)
            self._exhaustion_signals = workflow_state.get("exhaustion_signals", 0)
            self._papers_completed_count = workflow_state.get("papers_completed_count", 0)
            self._last_redundancy_check_at = workflow_state.get("last_redundancy_check_at", 0)
            self._last_completion_review_at = workflow_state.get("last_completion_review_at", 0)
            self._last_tier3_check_at = workflow_state.get("last_tier3_check_at", 0)
            
            # Restore brainstorm multi-paper continuation tracking
            self._brainstorm_paper_count = workflow_state.get("brainstorm_paper_count", 0)
            self._current_brainstorm_paper_ids = workflow_state.get("current_brainstorm_paper_ids", [])

            # Allowed Outputs is authoritative on resume. A papers-only restart
            # must not revive proof emphasis persisted by an earlier run config.
            if self._allow_mathematical_proofs:
                self._proof_framing_active = workflow_state.get("proof_framing_active", False)
                self._proof_framing_context = workflow_state.get("proof_framing_context", "")
                self._proof_framing_reasoning = workflow_state.get("proof_framing_reasoning", "")
                self._proof_framing_unresolved = (
                    workflow_state.get("proof_framing_unresolved") is True
                )
            else:
                self._proof_framing_active = False
                self._proof_framing_context = ""
                self._proof_framing_reasoning = (
                    "Mathematical proof outputs are disabled for this run."
                )
            self._base_user_research_prompt = await research_metadata.get_base_user_prompt()
            if not self._base_user_research_prompt:
                self._base_user_research_prompt = (
                    workflow_state.get("base_user_research_prompt")
                    or self._user_research_prompt
                )
            self._user_research_prompt = self._base_user_research_prompt
            if not self._allow_mathematical_proofs:
                await research_metadata.set_proof_framing_state(
                    base_user_prompt=self._base_user_research_prompt,
                    effective_user_prompt=self._user_research_prompt,
                    active=False,
                    context="",
                    reasoning=self._proof_framing_reasoning,
                )
            
            # Restore Tier 3 flags for proper resume
            self._tier3_active = (
                workflow_state.get("current_tier") == "tier3_final_answer"
                and bool(workflow_state.get("tier3_active", False))
            )
            self._tier3_forced = bool(workflow_state.get("tier3_forced", False))
            # The Tier 3 and Creativity Emphasis choices are not restored: this
            # Start's own settings are authoritative, like Allowed Outputs.
            
            # CRITICAL: Restore paper phase for proper resume
            # This ensures the compiler continues from the correct phase (body/conclusion/intro/abstract)
            self._resume_paper_phase = workflow_state.get("paper_phase")
            
            # Get Tier 3 specific info for logging
            tier3_phase = workflow_state.get("tier3_phase")
            tier3_format = workflow_state.get("tier3_format")
            
            logger.info(f"Workflow state restored: topic={self._current_topic_id}, "
                       f"paper={self._current_paper_id}, phase={self._resume_paper_phase}, "
                       f"acceptances={self._acceptance_count}, "
                       f"reference_papers={len(self._current_reference_papers)}, "
                       f"tier3_active={self._tier3_active}, tier3_phase={tier3_phase}, "
                       f"tier3_format={tier3_format}")
        else:
            self._resume_paper_phase = None
            logger.info("No interrupted workflow found - checking for incomplete papers")
            
            # Check for incomplete papers that were saved mid-construction
            # This handles the case where a paper was saved but not completed
            await self._check_for_incomplete_papers()
    
    async def _check_for_incomplete_papers(self) -> None:
        """
        Check for incomplete papers (papers with placeholders that need to be resumed).
        
        This handles the scenario where:
        1. A paper was being written
        2. The system was stopped/crashed
        3. The paper was saved (to prevent data loss)
        4. But the paper is incomplete (has placeholders)
        
        In this case, we set up the resume state to continue writing the incomplete paper.
        """
        while True:
            incomplete_paper = await paper_library.get_most_recent_incomplete_paper()
            if not incomplete_paper:
                return

            logger.info(f"Found incomplete paper: {incomplete_paper.paper_id} "
                       f"(title: {incomplete_paper.title}, "
                       f"from brainstorm: {incomplete_paper.source_brainstorm_ids})")

            topic_id = incomplete_paper.source_brainstorm_ids[0] if incomplete_paper.source_brainstorm_ids else None
            if not topic_id:
                await self._delete_stale_incomplete_paper(
                    incomplete_paper.paper_id,
                    topic_id,
                    "missing source brainstorm id for incomplete paper resume"
                )
                continue

            metadata = await brainstorm_memory.get_metadata(topic_id)
            brainstorm_db_path = brainstorm_memory.get_database_path(topic_id)
            if metadata is None or not os.path.exists(brainstorm_db_path):
                await self._delete_stale_incomplete_paper(
                    incomplete_paper.paper_id,
                    topic_id,
                    f"source brainstorm not found at {brainstorm_db_path}"
                )
                continue

            # Set up resume state for the incomplete paper
            self._current_paper_id = incomplete_paper.paper_id
            self._current_paper_title = incomplete_paper.title
            self._current_topic_id = topic_id

            # Restore reference papers
            self._current_reference_papers = incomplete_paper.referenced_papers or []

            # Detect which phase the paper needs to resume from based on content
            paper_content = await self._get_paper_content_for_resume(incomplete_paper.paper_id)
            self._resume_paper_phase = self._detect_paper_phase(paper_content)

            logger.info(f"Will resume incomplete paper {incomplete_paper.paper_id} "
                       f"from phase: {self._resume_paper_phase}")

            # Save workflow state so the resume logic kicks in
            await self._save_workflow_state(tier="tier2_paper_writing", phase=self._resume_paper_phase)
            return
    
    async def _unregistered_paper_is_resumable(
        self,
        paper_id: str,
        topic_id: Optional[str],
        paper_title: Optional[str],
        saved_phase: Optional[str],
    ) -> bool:
        """Whether a paper id without library metadata is an in-progress paper to resume.

        An in-progress paper is only written to the paper library when it completes,
        so its id, title, and phase live in workflow state while its outline and body
        live in compiler memory. The id is stale when the saved phase precedes paper
        writing (a brainstorm proof checkpoint, the pre-compilation handoff, or title
        exploration), when the paper was registered (completed, pruned, or archived)
        or already belongs to the brainstorm's generated papers, or when nothing of it
        is left to resume.
        """
        if saved_phase is not None and saved_phase not in _COMPILER_SECTION_PHASES | {"outline"}:
            return False
        if await research_metadata.get_paper_entry(paper_id) is not None:
            return False
        if topic_id:
            brainstorm = await brainstorm_memory.get_metadata(topic_id)
            if brainstorm is None or paper_id in (brainstorm.papers_generated or []):
                return False
        if paper_title and paper_title.strip():
            return True
        current_paper = await compiler_paper_memory.get_paper()
        current_outline = await outline_memory.get_outline()
        return bool((current_paper or "").strip() or (current_outline or "").strip())

    async def _unregistered_paper_section_phase(self, saved_phase: Optional[str]) -> str:
        """Compiler section phase to resume an unregistered in-progress paper from.

        The saved section phase is authoritative while compiler memory still holds the
        paper; a pre-section phase such as ``outline`` falls back to what compiler
        memory holds. With no paper text there is nothing past the body to resume, and
        the compiler rebuilds from its outline (or a fresh one) in the body phase.
        """
        current_paper = await compiler_paper_memory.get_paper()
        if not (current_paper and current_paper.strip()):
            return "body"
        if saved_phase in _COMPILER_SECTION_PHASES:
            return saved_phase
        return self._detect_paper_phase(current_paper)

    async def _get_paper_content_for_resume(self, paper_id: str) -> str:
        """Get paper content for detecting resume phase."""
        try:
            paper_path = paper_library._get_paper_path(paper_id)
            if paper_path.exists():
                async with aiofiles.open(paper_path, 'r', encoding='utf-8') as f:
                    return await f.read()
        except Exception as e:
            logger.error(f"Failed to read paper content for {paper_id}: {e}")
        return ""
    
    def _detect_paper_phase(self, paper_content: str) -> str:
        """
        Detect which phase a paper is in based on its content.
        
        Phase order: body -> conclusion -> introduction -> abstract
        
        Returns the phase that needs to be written next.
        
        Uses actual section existence as source of truth, with placeholder checks
        as fallback for robustness against file corruption.
        """
        # Check for actual sections (source of truth)
        has_abstract = self._has_section(paper_content, "Abstract")
        has_intro = self._has_section(paper_content, "Introduction")
        has_conclusion = self._has_section(paper_content, "Conclusion")
        
        # Also check placeholders as fallback indicator
        has_abstract_placeholder = "[HARD CODED PLACEHOLDER FOR THE ABSTRACT SECTION" in paper_content
        has_intro_placeholder = "[HARD CODED PLACEHOLDER FOR INTRODUCTION SECTION" in paper_content
        has_conclusion_placeholder = "[HARD CODED PLACEHOLDER FOR THE CONCLUSION SECTION" in paper_content
        
        # Check for body content (Roman numeral sections like II., III., IV., etc.)
        # This helps distinguish between "body incomplete" vs "body done, need conclusion"
        has_body_content = bool(re.search(r'^[IVX]+\.\s+\w', paper_content, re.MULTILINE))
        
        # Determine phase based on what sections actually exist
        # Order: body -> conclusion -> introduction -> abstract
        
        # Use actual content as primary indicator, placeholder as secondary
        conclusion_missing = not has_conclusion or has_conclusion_placeholder
        intro_missing = not has_intro or has_intro_placeholder
        abstract_missing = not has_abstract or has_abstract_placeholder
        
        if conclusion_missing:
            # Conclusion not written yet
            if has_body_content:
                # Body content exists, ready to write conclusion
                return "conclusion"
            else:
                # No body content yet, need to write body first
                return "body"
        elif intro_missing:
            # Conclusion written, ready to write introduction
            return "introduction"
        elif abstract_missing:
            # Introduction written, ready to write abstract
            return "abstract"
        else:
            # All sections present, paper is complete
            return "abstract"
    
    def _has_section(self, content: str, section_name: str) -> bool:
        """
        Check if a section exists in the paper content.
        
        Handles different section naming conventions:
        - Abstract: Never numbered (just "Abstract")
        - Introduction: Always numbered as "I. Introduction"
        - Conclusion: Can be numbered (e.g., "VI. Conclusion") or plain
        - Body sections: Numbered with Roman numerals (II, III, IV, etc.)
        """
        # Base patterns that work for all sections
        base_patterns = [
            rf"##\s*{section_name}",       # Markdown heading
            rf"#\s*{section_name}",        # Markdown heading
            rf"\*\*{section_name}\*\*",    # Bold text
            rf"^{section_name}\s*$",       # Plain section name
            rf"^\\(?:section|chapter)\*?\{{{section_name}\}}\s*$",  # LaTeX heading
        ]
        
        # Add section-specific patterns
        if section_name == "Introduction":
            # Introduction is always numbered as "I."
            base_patterns.append(rf"^I\.\s*{section_name}")
            base_patterns.append(rf"^\\(?:section|chapter)\*?\{{I\.?\s*{section_name}\}}\s*$")
        elif section_name == "Conclusion":
            # Conclusion can have Roman numeral (variable position in paper)
            base_patterns.append(rf"^[IVXLC]+\.\s*{section_name}")
        # Abstract never has a number, so no additional pattern needed
        
        for pattern in base_patterns:
            if re.search(pattern, content, re.IGNORECASE | re.MULTILINE):
                return True
        return False
    
    async def _load_saved_paper_to_compiler(self, paper_id: str) -> None:
        """
        Load a saved paper from the library back into compiler memory.
        
        This is used when resuming an incomplete paper after a system restart.
        The paper content needs to be loaded from the paper library files
        back into the compiler's paper_memory and outline_memory.
        """
        try:
            # Load paper content from library
            paper_path = paper_library._get_paper_path(paper_id)
            if paper_path.exists():
                async with aiofiles.open(paper_path, 'r', encoding='utf-8') as f:
                    paper_content = await f.read()
                
                # Strip the attribution header if present (starts with ===)
                # The attribution is added at save time, we don't want it in compiler memory
                if paper_content.startswith("=" * 80):
                    # Find the end of the attribution block
                    lines = paper_content.split("\n")
                    content_start = 0
                    for i, line in enumerate(lines):
                        if line.startswith("=" * 80) and i > 0:
                            # Found end of header block
                            content_start = i + 1
                            break
                    
                    if content_start > 0:
                        paper_content = "\n".join(lines[content_start:]).strip()
                        logger.info(f"Stripped attribution header from saved paper ({content_start} lines)")
                
                # Also strip model credits footer if present
                if "=" * 80 + "\nMODEL CREDITS" in paper_content:
                    idx = paper_content.find("=" * 80 + "\nMODEL CREDITS")
                    paper_content = paper_content[:idx].strip()
                    logger.info("Stripped model credits footer from saved paper")
                
                # Save to compiler paper memory
                await compiler_paper_memory.update_paper(paper_content)
                logger.info(f"Loaded saved paper to compiler memory ({len(paper_content)} chars)")
            else:
                logger.warning(f"Saved paper not found: {paper_path}")
            
            # Load outline from library
            outline_path = paper_library._get_outline_path(paper_id)
            if outline_path.exists():
                async with aiofiles.open(outline_path, 'r', encoding='utf-8') as f:
                    outline_content = await f.read()
                
                await outline_memory.update_outline(outline_content)
                logger.info(f"Loaded saved outline to compiler memory ({len(outline_content)} chars)")
            else:
                logger.warning(f"Saved outline not found: {outline_path}")
                
        except Exception as e:
            logger.error(
                "Failed to load saved paper %s to compiler: %s",
                redact_log_text(paper_id, 120),
                redact_log_text(e, 240),
            )

    async def _delete_stale_incomplete_paper(
        self,
        paper_id: Optional[str],
        topic_id: Optional[str],
        reason: str
    ) -> None:
        """Delete an orphaned incomplete paper so it cannot be resurrected on restart."""
        if not paper_id:
            return

        logger.warning(
            "Deleting stale incomplete paper %s for brainstorm %s: %s",
            redact_log_text(paper_id, 120),
            redact_log_text(topic_id, 120),
            redact_log_text(reason, 240),
        )

        paper_metadata = await paper_library.get_metadata(paper_id)
        if paper_metadata and paper_metadata.status == "complete":
            logger.warning(
                "Skipping stale-paper deletion for %s: paper is already complete",
                redact_log_text(paper_id, 120),
            )
            return

        await paper_library.delete_paper(paper_id)
        await research_metadata.delete_paper(paper_id)
        if topic_id:
            await brainstorm_memory.remove_paper_reference(topic_id, paper_id)

    async def _clear_stale_paper_writing_state(
        self,
        topic_id: Optional[str],
        reason: str,
        paper_id: Optional[str] = None,
        mark_missing: bool = True
    ) -> None:
        """Clear a paper-writing resume point when its source brainstorm no longer exists.

        IMPORTANT: We save (not delete) the workflow state so that the session remains
        visible to find_interrupted_session(). The session finder requires a
        workflow_state.json with a current_tier + papers_completed_count to detect
        the session as resumable. Deleting the file hides the session.
        """
        logger.warning(
            "Clearing stale paper-writing state for brainstorm %s: %s",
            redact_log_text(topic_id, 120),
            redact_log_text(reason, 240),
        )
        stale_paper_id = paper_id if paper_id is not None else self._current_paper_id
        await self._delete_stale_incomplete_paper(stale_paper_id, topic_id, reason)
        self._current_topic_id = None
        self._current_paper_id = None
        self._current_paper_title = None
        self._current_reference_papers = []
        self._current_reference_brainstorms = []
        self._resume_paper_phase = None
        self._brainstorm_paper_count = 0
        self._current_brainstorm_paper_ids = []
        self._last_completed_paper_id = None
        self._brainstorm_missing_during_paper = mark_missing
        # Save workflow state at tier1 with no topic/paper so the session stays
        # discoverable for resume while the stale Tier 2 pointer is gone.
        await self._save_workflow_state(tier="tier1_aggregation")

    async def _current_brainstorm_available_for_paper(self) -> bool:
        """Return False and clear paper-writing state if the current brainstorm was deleted."""
        if not self._current_topic_id:
            await self._clear_stale_paper_writing_state(
                self._current_topic_id,
                "no current brainstorm id is set"
            )
            return False

        metadata = await brainstorm_memory.get_metadata(self._current_topic_id)
        brainstorm_db_path = brainstorm_memory.get_database_path(self._current_topic_id)
        if metadata is None or not os.path.exists(brainstorm_db_path):
            await self._clear_stale_paper_writing_state(
                self._current_topic_id,
                f"brainstorm database not found at {brainstorm_db_path}"
            )
            return False

        return True

    async def clear_deleted_brainstorm_reference(self, topic_id: str, reason: str) -> None:
        """Clear stale coordinator pointers after a stopped brainstorm is deleted."""
        if self._current_topic_id != topic_id:
            return

        logger.warning(
            "Clearing current brainstorm reference for %s: %s",
            redact_log_text(topic_id, 120),
            redact_log_text(reason, 240),
        )
        stale_paper_id = self._current_paper_id
        if stale_paper_id:
            await self._delete_stale_incomplete_paper(stale_paper_id, topic_id, reason)

        self._current_topic_id = None
        self._current_paper_id = None
        self._current_paper_title = None
        self._resume_paper_phase = None
        self._acceptance_count = 0
        self._rejection_count = 0
        self._cleanup_removals = 0
        self._consecutive_rejections = 0
        self._exhaustion_signals = 0
        self._brainstorm_hard_limit_triggered = False
        self._current_reference_papers = []
        self._current_reference_brainstorms = []
        self._brainstorm_paper_count = 0
        self._current_brainstorm_paper_ids = []
        self._last_completed_paper_id = None
        await research_metadata.set_current_brainstorm(None)
        await self._save_workflow_state(tier="tier1_aggregation")

    async def _current_brainstorm_available_for_aggregation(self, db_path: Path) -> bool:
        """Return False if the active brainstorm was deleted during aggregation."""
        if not self._current_topic_id:
            return False

        metadata = await brainstorm_memory.get_metadata(self._current_topic_id)
        if metadata is None or not db_path.exists():
            logger.warning(
                f"Stopping aggregation for missing brainstorm {self._current_topic_id}: "
                f"metadata_exists={metadata is not None}, db_path={db_path}, "
                f"db_exists={db_path.exists()}"
            )
            if self._brainstorm_aggregator and self._brainstorm_aggregator.is_running:
                await self._brainstorm_aggregator.stop()

            if metadata is None and db_path.exists():
                try:
                    db_path.unlink()
                    logger.info(f"Deleted orphaned brainstorm database: {db_path}")
                except Exception as e:
                    logger.warning(f"Failed to delete orphaned brainstorm database {db_path}: {e}")

            await self.clear_deleted_brainstorm_reference(
                self._current_topic_id,
                "brainstorm metadata or database disappeared during aggregation"
            )
            return False

        return True

    async def _preserve_failed_paper_state(self, paper_id: str, paper_title: str) -> None:
        """
        Preserve in-progress paper state after a compiler failure so retries resume.

        This keeps the current paper ID/title and stores the best-known phase in the
        workflow state. The next compilation attempt will then skip title generation
        and continue from the current paper/outline instead of restarting from scratch.
        """
        current_paper = await compiler_paper_memory.get_paper()
        current_outline = await outline_memory.get_outline()

        resume_phase = None
        if current_paper and current_paper.strip():
            resume_phase = self._detect_paper_phase(current_paper)
        elif current_outline and current_outline.strip():
            resume_phase = "body"
        else:
            resume_phase = self._resume_paper_phase or "body"

        self._current_paper_id = paper_id
        self._current_paper_title = paper_title
        self._resume_paper_phase = resume_phase

        await self._save_workflow_state(
            tier="tier2_paper_writing",
            phase=resume_phase
        )

        logger.info(
            f"Preserved failed paper state for resume: paper={paper_id}, "
            f"phase={resume_phase}, paper_chars={len(current_paper or '')}, "
            f"outline_chars={len(current_outline or '')}"
        )

    @staticmethod
    def _phase_allowed_for_tier(tier: Optional[str], phase: Optional[str]) -> bool:
        if not phase:
            return True
        if tier == "tier1_aggregation":
            return phase in _TIER1_RESUME_PHASES
        if tier == "tier2_paper_writing":
            return phase in _TIER2_RESUME_PHASES
        if tier == "tier3_final_answer":
            return True
        return False

    def _normalize_workflow_state_fields(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Remove stale ids/phases that would replay completed work on resume."""
        normalized = dict(state)
        tier = normalized.get("current_tier")
        phase = normalized.get("paper_phase")

        if tier == "tier3_final_answer" and phase in {
            "topic_exploration",
            "reference_selection",
            "brainstorm_continuation",
        }:
            # Left over from the research a forced Tier 3 interrupted; it must
            # not turn the Tier 3 checkpoint back into a new topic cycle.
            phase = None
            normalized["paper_phase"] = None

        if not self._phase_allowed_for_tier(tier, phase):
            phase = None
            normalized["paper_phase"] = None

        if (
            phase in {"reference_selection", "brainstorm_continuation"}
            and not normalized.get("current_topic_id")
        ):
            # Both phases continue a chosen topic; without one, start a new cycle.
            phase = "topic_exploration"
            normalized["paper_phase"] = phase

        if phase == "topic_exploration":
            if normalized.get("current_topic_id"):
                normalized["paper_phase"] = None
            else:
                normalized["current_tier"] = "tier1_aggregation"
                normalized["current_topic_id"] = None
                normalized["current_paper_id"] = None
                normalized["current_paper_title"] = None
                normalized["reference_paper_ids"] = []
        elif phase == "paper_proof_verification" and not normalized.get("current_paper_id"):
            normalized["paper_phase"] = None
        elif phase == "paper_title_exploration":
            if tier != "tier3_final_answer":
                normalized["current_tier"] = "tier2_paper_writing"
                normalized["current_paper_id"] = None
                normalized["current_paper_title"] = None

        return normalized

    async def _normalize_resume_state(self, state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Validate persisted workflow state before the resume state machine sees it."""
        normalized = self._normalize_workflow_state_fields(state)
        topic_id = normalized.get("current_topic_id")
        phase = normalized.get("paper_phase")
        tier = normalized.get("current_tier")

        if phase == "topic_exploration":
            return normalized

        if tier == "tier1_aggregation" and topic_id:
            metadata = await brainstorm_memory.get_metadata(topic_id)
            if metadata and metadata.status == "complete" and (metadata.papers_generated or []):
                logger.info(
                    "Ignoring stale Tier 1 resume topic %s because it is complete and already has papers; "
                    "resuming at topic exploration instead.",
                    topic_id,
                )
                normalized["current_topic_id"] = None
                normalized["current_paper_id"] = None
                normalized["current_paper_title"] = None
                normalized["reference_paper_ids"] = []
                normalized["paper_phase"] = "topic_exploration"
                normalized["current_tier"] = "tier1_aggregation"

        return normalized

    async def _enter_topic_exploration_boundary(self) -> None:
        """Start a new topic cycle without carrying stale completed topic/paper state."""
        self._state.current_tier = "tier1_aggregation"
        self._current_topic_id = None
        self._current_paper_id = None
        self._current_paper_title = None
        self._current_reference_papers = []
        self._current_reference_brainstorms = []
        self._resume_paper_phase = "topic_exploration"
        await research_metadata.set_current_brainstorm(None)
        await self._save_workflow_state(
            tier="tier1_aggregation",
            phase="topic_exploration",
        )

    async def _select_brainstorm_references(self) -> None:
        """Choose the pre-brainstorm references for the topic just selected.

        The ``reference_selection`` checkpoint is saved first, so a provider
        pause or a restart during selection repeats it for this same topic
        instead of leaving the topic without a brainstorm.
        """
        self._state.current_tier = "tier1_aggregation"
        self._resume_paper_phase = "reference_selection"
        await self._save_workflow_state(
            tier="tier1_aggregation",
            phase="reference_selection",
        )
        # Paper-enabled runs keep today's paper-reference behavior; proof-only
        # runs use prior brainstorms instead.
        self._current_reference_papers = []
        self._current_reference_brainstorms = []
        if self._allow_research_papers:
            self._current_reference_papers = await self._pre_brainstorm_reference_selection()
            logger.info(f"Selected {len(self._current_reference_papers)} reference papers for brainstorm")
        else:
            self._current_reference_brainstorms = await self._pre_brainstorm_reference_brainstorm_selection()
            logger.info(f"Selected {len(self._current_reference_brainstorms)} reference brainstorms for brainstorm")

        if self._stop_event.is_set():
            return
        # Topic and references are chosen: the brainstorm itself comes next.
        await self._save_workflow_state(tier="tier1_aggregation", phase=None)

    async def _record_brainstorm_paper_done(self) -> None:
        """Count a finished paper for this brainstorm and checkpoint what follows.

        The ``brainstorm_continuation`` checkpoint makes a provider pause or a
        restart ask again whether to write another paper, instead of compiling
        one without that decision.
        """
        self._brainstorm_paper_count += 1
        if self._last_completed_paper_id:
            self._current_brainstorm_paper_ids.append(self._last_completed_paper_id)
        self._state.current_tier = "tier2_paper_writing"
        await self._save_workflow_state(
            tier="tier2_paper_writing",
            phase="brainstorm_continuation",
        )
        await self._check_paper_redundancy()

    async def _save_workflow_state(self, tier: str = None, phase: Any = _WORKFLOW_PHASE_UNSET) -> None:
        """Save current workflow state for crash recovery."""
        if phase is None:
            self._resume_paper_phase = None

        current_tier = tier or self._state.current_tier
        if phase is _WORKFLOW_PHASE_UNSET:
            phase_to_store = self._resume_paper_phase
            try:
                existing_state = await research_metadata.get_workflow_state()
                existing_phase = existing_state.get("paper_phase")
                if not phase_to_store and self._phase_allowed_for_tier(current_tier, existing_phase):
                    phase_to_store = existing_phase
                if current_tier == "tier1_aggregation" and self._current_topic_id and phase_to_store == "topic_exploration":
                    phase_to_store = None
            except Exception:
                phase_to_store = phase_to_store or None
        else:
            phase_to_store = phase

        # Serialize submitter configs for storage
        submitter_configs_data = [
            {
                "submitter_id": config.submitter_id,
                "model_id": config.model_id,
                "context_window": config.context_window,
                "max_output_tokens": config.max_output_tokens
            }
            for config in self._submitter_configs
        ]
        
        # Get Tier 3 state for crash recovery
        tier3_state = final_answer_memory.get_state()
        tier3_format = final_answer_memory.get_answer_format()
        
        state = {
            "is_running": self._running,
            "run_id": self._run_id,
            "lifecycle_generation": self._lifecycle_generation,
            "current_tier": current_tier,
            "current_topic_id": self._current_topic_id,
            "current_paper_id": self._current_paper_id,
            "current_paper_title": self._current_paper_title,
            "paper_phase": phase_to_store,
            "base_user_research_prompt": self._base_user_research_prompt or self._user_research_prompt,
            "reference_paper_ids": self._current_reference_papers,  # Persist reference papers across restarts
            "reference_brainstorm_ids": self._current_reference_brainstorms,
            "acceptance_count": self._acceptance_count,
            "solution_path_acceptance_count": self._solution_path_acceptance_count,
            "rejection_count": self._rejection_count,
            "consecutive_rejections": self._consecutive_rejections,
            "exhaustion_signals": self._exhaustion_signals,
            "papers_completed_count": self._papers_completed_count,
            "last_redundancy_check_at": self._last_redundancy_check_at,
            "last_completion_review_at": self._last_completion_review_at,
            "last_tier3_check_at": self._last_tier3_check_at,
            # Brainstorm multi-paper continuation tracking
            "brainstorm_paper_count": self._brainstorm_paper_count,
            "current_brainstorm_paper_ids": self._current_brainstorm_paper_ids,
            "proof_framing_active": self._proof_framing_active,
            "proof_framing_context": self._proof_framing_context,
            "proof_framing_reasoning": self._proof_framing_reasoning,
            "proof_framing_unresolved": self._proof_framing_unresolved,
            "allow_mathematical_proofs": self._allow_mathematical_proofs,
            "allow_research_papers": self._allow_research_papers,
            # Tier 3 Final Answer crash recovery fields
            "tier3_active": self._tier3_active,
            "tier3_enabled": self._tier3_enabled,
            "tier3_forced": self._tier3_forced,
            "creativity_emphasis_boost_enabled": self._creativity_emphasis_boost_enabled,
            "tier3_format": tier3_format,
            # A finished answer stays active for display but is no phase to resume.
            "tier3_phase": (
                tier3_state.status
                if tier3_state and tier3_state.is_active and tier3_state.status != "complete"
                else None
            ),
            "model_config": {
                "submitter_configs": submitter_configs_data,
                "validator_model": self._validator_model,
                "validator_context_window": self._validator_context,
                "validator_max_tokens": self._validator_max_tokens,
                "writer_model": self._writer_model,
                "high_param_model": self._high_param_model,
                "writer_context_window": self._writer_context,
                "high_param_context_window": self._high_param_context,
                "writer_max_tokens": self._writer_max_tokens,
                "high_param_max_tokens": self._high_param_max_tokens
            }
        }
        state = self._normalize_workflow_state_fields(state)
        await research_metadata.save_workflow_state(state)
    
    @property
    def is_active(self) -> bool:
        """Return True when autonomous research is running or its task is still alive."""
        return (
            self._running
            or self._state.is_running
            or (self._main_task is not None and not self._main_task.done())
        )

    def arm_runtime_limit(self, max_runtime_seconds: Optional[float]) -> None:
        """Apply the user's maximum runtime to the run that was just started.

        ``None`` means no limit. The limit belongs to one Start: a later Start
        replaces it, and it follows the run across internal phase handoffs.
        """
        self._cancel_runtime_limit()
        if not max_runtime_seconds or max_runtime_seconds <= 0:
            return
        started_at = datetime.now()
        loop = asyncio.get_running_loop()
        self._runtime_limit = {
            "max_runtime_seconds": int(max_runtime_seconds),
            "started_at": started_at,
            "deadline_at": datetime.fromtimestamp(started_at.timestamp() + max_runtime_seconds),
            "deadline_monotonic": loop.time() + max_runtime_seconds,
        }
        self._runtime_limit_task = asyncio.create_task(
            self._enforce_runtime_limit(float(max_runtime_seconds)),
            name="autonomous-runtime-limit",
        )

    def _cancel_runtime_limit(self) -> None:
        task = self._runtime_limit_task
        self._runtime_limit_task = None
        self._runtime_limit = None
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()

    def get_runtime_limit(self) -> Optional[Dict[str, Any]]:
        """The active run's runtime limit for status, or None when there is none."""
        limit = self._runtime_limit
        if limit is None or not self.is_active:
            return None
        remaining = limit["deadline_monotonic"] - asyncio.get_running_loop().time()
        return {
            "max_runtime_seconds": limit["max_runtime_seconds"],
            "started_at": limit["started_at"],
            "deadline_at": limit["deadline_at"],
            "remaining_seconds": max(0, int(remaining)),
        }

    async def _enforce_runtime_limit(self, max_runtime_seconds: float) -> None:
        """Stop the run once its user-set maximum runtime has passed."""
        limit = self._runtime_limit
        await asyncio.sleep(max_runtime_seconds)
        if self._runtime_limit is not limit or not self.is_active:
            return
        label = _format_runtime_limit(int(max_runtime_seconds))
        logger.info("Autonomous research reached its maximum runtime of %s; stopping", label)
        if self._direct_answer_enabled and self.direct_answer_finish_callback is not None:
            # A direct-answer run ends its exploration here and answers from it.
            self._runtime_limit_task = None
            self._runtime_limit = None
            try:
                if await self.direct_answer_finish_callback(
                    f"{DIRECT_ANSWER_REASON_TIME_LIMIT}:{label}"
                ):
                    return
            except Exception:
                logger.exception("Failed to hand the run to its direct answer at the maximum runtime")
            if not self.is_active:
                return
        self._mark_terminal_stop(
            reason=MAX_RUNTIME_STOP_REASON,
            message=(
                f"Autonomous research stopped because it reached the maximum runtime of {label} "
                "set when it was started. Progress is saved."
            ),
            payload={
                "title": "Maximum runtime reached",
                "recoverable": True,
                "fatal": False,
                "terminal_guidance": (
                    "Start Autonomous Research again to continue from where it stopped."
                ),
            },
        )
        self._runtime_limit_task = None
        self._runtime_limit = None
        try:
            if self.runtime_limit_stop_callback is not None:
                await self.runtime_limit_stop_callback()
            else:
                await self.stop()
        except Exception:
            logger.exception("Failed to stop Autonomous research at its maximum runtime")

    # ------------------------------------------------------------------
    # Direct answer (one model call that answers the user's question)
    # ------------------------------------------------------------------

    def director_role_configs(self) -> Optional[Dict[str, Any]]:
        """Main Submitter 1, Validator and Rigor & Proofs settings, for the 24/7 Director."""
        primary = next(
            (config for config in self._submitter_configs if config.submitter_id == 1), None
        )
        if primary is None or not self._validator_model:
            return None

        def model_config(provider, model_id, openrouter_provider, effort, fallback,
                         context, max_tokens, supercharge, supercharge_depth, temperature,
                         max_call_seconds):
            return ModelConfig(
                provider=provider,
                model_id=model_id,
                openrouter_model_id=model_id if provider == "openrouter" else None,
                openrouter_provider=openrouter_provider,
                openrouter_reasoning_effort=effort,
                lm_studio_fallback_id=fallback,
                context_window=context,
                max_output_tokens=max_tokens,
                supercharge_enabled=supercharge,
                supercharge_acceptance_depth=supercharge_depth,
                temperature=temperature,
                max_call_seconds=max_call_seconds,
            )

        return {
            "director": model_config(
                primary.provider, primary.model_id, primary.openrouter_provider,
                primary.openrouter_reasoning_effort, primary.lm_studio_fallback_id,
                primary.context_window, primary.max_output_tokens, primary.supercharge_enabled,
                primary.supercharge_acceptance_depth, primary.temperature, primary.max_call_seconds,
            ),
            "verifier": model_config(
                self._validator_provider, self._validator_model,
                self._validator_openrouter_provider, self._validator_openrouter_reasoning_effort,
                self._validator_lm_studio_fallback, self._validator_context,
                self._validator_max_tokens, self._validator_supercharge_enabled,
                self._validator_supercharge_acceptance_depth, self._validator_temperature, self._validator_max_call_seconds,
            ),
            "adversary": model_config(
                self._high_param_provider, self._high_param_model,
                self._high_param_openrouter_provider, self._high_param_openrouter_reasoning_effort,
                self._high_param_lm_studio_fallback, self._high_param_context,
                self._high_param_max_tokens, self._high_param_supercharge_enabled,
                self._high_param_supercharge_acceptance_depth, self._high_param_temperature, self._high_param_max_call_seconds,
            ),
        }

    def director_run_context(self) -> Dict[str, Any]:
        """What the Director needs to know about the run it is directing."""
        return {
            "run_id": self._run_id or getattr(session_manager, "session_id", "") or "",
            "allow_mathematical_proofs": bool(self._allow_mathematical_proofs),
            "allow_research_papers": bool(self._allow_research_papers),
            "current_topic_id": self._current_topic_id,
            "current_tier": getattr(self._state, "current_tier", None),
        }

    def set_direct_answer_enabled(self, enabled: bool) -> None:
        """Choose whether this Start ends with a direct answer to the user's question."""
        self._direct_answer_enabled = bool(enabled)

    @property
    def direct_answer_enabled(self) -> bool:
        return self._direct_answer_enabled

    @property
    def direct_answer_writing(self) -> bool:
        return self._direct_answer_writing

    @property
    def direct_answer_reason(self) -> str:
        """The reason of the direct answer being prepared or written, else empty."""
        return self._direct_answer_reason

    async def _completed_brainstorm_ids(self) -> set:
        return {
            item.topic_id
            for item in await brainstorm_memory.get_all_brainstorms()
            if item.status == "complete"
        }

    async def _direct_answer_due(self, resume_state: Optional[Dict[str, Any]]) -> bool:
        """True at a topic boundary once this run has finished exploring one topic."""
        if not self._direct_answer_enabled:
            return False
        if resume_state and resume_state.get("paper_phase") != "topic_exploration":
            return False  # saved work from the current topic still has to finish
        return bool(await self._completed_brainstorm_ids() - self._direct_answer_baseline_topics)

    async def _direct_answer_exploration_results(self, question: str, token_budget: int) -> tuple:
        """Collect what the exploration produced, direct first and retrieval when too large."""
        from backend.shared.utils import count_tokens

        blocks: List[str] = []
        basis: Dict[str, Any] = {
            "topics": [], "topics_left_out": [], "papers": 0, "proofs_included": False,
            "used_retrieval": False,
        }
        remaining = token_budget

        async def add_block(text: str) -> bool:
            nonlocal remaining
            tokens = await asyncio.to_thread(count_tokens, text)
            if tokens > remaining:
                return False
            blocks.append(text)
            remaining -= tokens
            return True

        if self._allow_research_papers:
            papers = await paper_library.get_all_papers()
            if papers:
                listing = "\n\n".join(
                    f"Paper: {paper.title}\nAbstract: {paper.abstract or '(none)'}" for paper in papers
                )
                if await add_block(f"PAPERS WRITTEN DURING THE EXPLORATION (abstracts):\n{listing}"):
                    basis["papers"] = len(papers)

        if self._allow_mathematical_proofs:
            run_id = self._run_id or getattr(session_manager, "session_id", "") or ""
            proofs_block = proof_database.get_novel_proofs_for_injection(run_id)
            if proofs_block and await add_block(proofs_block):
                basis["proofs_included"] = True

        topics = await brainstorm_memory.get_all_brainstorms()
        topics.sort(key=lambda item: item.topic_id != self._current_topic_id)  # current topic first
        for topic in topics:
            if not topic.submission_count:
                continue
            header = f"EXPLORATION TOPIC: {topic.topic_prompt}\nACCEPTED IDEAS:\n"
            room = remaining - await asyncio.to_thread(count_tokens, header)
            if room < _DIRECT_ANSWER_MIN_TOPIC_TOKENS:
                basis["topics_left_out"].append(topic.topic_id)
                continue
            content, used_retrieval = await autonomous_rag_manager.get_brainstorm_context(
                topic.topic_id,
                room,
                query=question,
                include_sources=[f"brainstorm_{topic.topic_id}"],
                requesting_run_id=self._run_id or getattr(session_manager, "session_id", "") or "",
            )
            if not content.strip() or not await add_block(header + content):
                basis["topics_left_out"].append(topic.topic_id)
                continue
            basis["topics"].append(topic.topic_id)
            basis["used_retrieval"] = basis["used_retrieval"] or used_retrieval
        return "\n\n".join(blocks), basis

    async def _write_direct_answer(self, reason: str) -> Dict[str, Any]:
        """Ask Main Submitter 1 once to answer the user's question, then save the answer."""
        self._direct_answer_reason = reason
        try:
            return await self._write_direct_answer_now(reason)
        finally:
            self._direct_answer_reason = ""

    async def _write_direct_answer_now(self, reason: str) -> Dict[str, Any]:
        from backend.autonomous.memory.direct_answer_memory import direct_answer_memory
        from backend.autonomous.prompts.direct_answer_prompts import (
            build_direct_answer_messages,
        )
        from backend.shared.json_parser import (
            RETRY_CONTEXT_EMPTY_PLACEHOLDER,
            sanitize_model_output_for_retry_context,
        )
        from backend.shared.utils import count_tokens

        primary = next(
            (config for config in self._submitter_configs if config.submitter_id == 1), None
        )
        if primary is None:
            raise ValueError("Autonomous Main Submitter 1 is required to write the direct answer.")
        role_id = "autonomous_direct_answer"
        api_client_manager.configure_role(
            role_id,
            ModelConfig(
                provider=primary.provider,
                model_id=primary.model_id,
                openrouter_model_id=primary.model_id if primary.provider == "openrouter" else None,
                openrouter_provider=primary.openrouter_provider,
                openrouter_reasoning_effort=primary.openrouter_reasoning_effort,
                lm_studio_fallback_id=primary.lm_studio_fallback_id,
                context_window=primary.context_window,
                max_output_tokens=primary.max_output_tokens,
                supercharge_enabled=primary.supercharge_enabled,
                supercharge_acceptance_depth=primary.supercharge_acceptance_depth,
                temperature=primary.temperature,
                max_call_seconds=primary.max_call_seconds,
            ),
        )
        question = self._base_user_research_prompt or self._user_research_prompt
        ended_early = reason != DIRECT_ANSWER_REASON_EXPLORATION_COMPLETE
        available = rag_config.get_available_input_tokens(
            primary.context_window, primary.max_output_tokens
        )
        fixed = build_direct_answer_messages(question, "", ended_early=ended_early)
        fixed_tokens = await asyncio.to_thread(
            count_tokens, "\n".join(message["content"] for message in fixed)
        )
        budget = available - fixed_tokens - _DIRECT_ANSWER_ASSEMBLY_MARGIN
        if budget < 0:
            raise ValueError(
                "The question does not fit Main Submitter 1's context window, so the direct "
                "answer cannot be written. Raise that model's context window or shorten the question."
            )
        results, basis = await self._direct_answer_exploration_results(question, budget)
        messages = build_direct_answer_messages(question, results, ended_early=ended_early)

        self._direct_answer_writing = True
        await self._broadcast("direct_answer_started", {
            "reason": reason,
            "message": "Writing the direct answer to the question from what was explored.",
        })
        try:
            answer_text = ""
            for _attempt in range(2):  # one bounded retry when the model returns no answer
                self._direct_answer_sequence += 1
                response = await api_client_manager.generate_completion(
                    task_id=f"agg_sub1_direct_answer_{self._direct_answer_sequence:03d}",
                    role_id=role_id,
                    model=primary.model_id,
                    messages=messages,
                    max_tokens=primary.max_output_tokens,
                    _moto_wolfram_use=WOLFRAM_USE_RESEARCH,
                )
                answer_text = sanitize_model_output_for_retry_context(
                    extract_message_text(response["choices"][0]["message"]),
                    max_chars=_DIRECT_ANSWER_MAX_CHARS,
                ).strip()
                if answer_text == RETRY_CONTEXT_EMPTY_PLACEHOLDER:
                    answer_text = ""  # only private reasoning or nothing came back
                if answer_text:
                    break
            if not answer_text:
                raise RuntimeError("The model returned no answer text.")
        finally:
            self._direct_answer_writing = False

        record = {
            "answer_id": hashlib.sha256(
                f"{self._run_id}:{self._lifecycle_generation}:{self._direct_answer_sequence}".encode("utf-8")
            ).hexdigest()[:16],
            "run_id": self._run_id or getattr(session_manager, "session_id", "") or "legacy",
            "question": question,
            "answer": answer_text,
            "word_count": len(answer_text.split()),
            "reason": reason,
            "exploration_complete": not ended_early,
            "created_at": datetime.now().isoformat(),
            "model": primary.model_id,
            "provider": primary.provider,
            "basis": basis,
        }
        await direct_answer_memory.save(record)
        await self._broadcast("direct_answer_ready", {
            "answer_id": record["answer_id"],
            "reason": reason,
            "word_count": record["word_count"],
            "message": "The direct answer to the question is ready.",
        })
        return record

    def _mark_direct_answer_stop(self, reason: str) -> None:
        """Explain the stop that follows a written direct answer."""
        kind, _, limit_label = reason.partition(":")
        if kind == DIRECT_ANSWER_REASON_TIME_LIMIT:
            self._mark_terminal_stop(
                reason=MAX_RUNTIME_STOP_REASON,
                message=(
                    "Autonomous research reached its maximum runtime"
                    + (f" of {limit_label}" if limit_label else "")
                    + " and wrote its direct answer from what it explored. Progress is saved."
                ),
                payload={
                    "title": "Maximum runtime reached",
                    "recoverable": True,
                    "fatal": False,
                    "terminal_guidance": "Start Autonomous Research again to keep exploring.",
                },
            )
            return
        self._mark_terminal_stop(
            reason=DIRECT_ANSWER_COMPLETE_STOP_REASON,
            message=(
                "Autonomous research finished exploring and wrote its direct answer."
                if kind == DIRECT_ANSWER_REASON_EXPLORATION_COMPLETE
                else "Autonomous research stopped exploring on request and wrote its direct answer. "
                     "Progress is saved."
            ),
            payload={
                "title": "Direct answer ready",
                "recoverable": kind != DIRECT_ANSWER_REASON_EXPLORATION_COMPLETE,
                "fatal": False,
            },
        )

    async def _finish_exploration_with_direct_answer(self) -> None:
        """End a run whose exploration finished on its own: answer, then retire the session."""
        await self._write_direct_answer(DIRECT_ANSWER_REASON_EXPLORATION_COMPLETE)
        await self._retire_answered_session()
        self._mark_direct_answer_stop(DIRECT_ANSWER_REASON_EXPLORATION_COMPLETE)

    async def _retire_answered_session(self) -> None:
        """A finished exploration was answered: the session is complete, not resumable."""
        try:
            await research_metadata.clear_workflow_state()
            if session_manager.is_session_active:
                await session_manager.update_metadata({"status": "complete"})
        except Exception:
            logger.exception("Could not mark the answered session as complete")

    def start_direct_answer_in_background(self, reason: str) -> bool:
        """After a Stop, write the direct answer as the run's tracked final task."""
        if self._main_task and not self._main_task.done():
            return False
        self._running = True
        self._state.is_running = True
        self._stop_event.clear()
        self._stop_broadcast_sent = False
        self._terminal_event = None
        self._main_task = asyncio.create_task(
            self._direct_answer_phase(reason), name="autonomous-direct-answer"
        )
        self._main_task.add_done_callback(self._on_main_task_done)
        return True

    async def _direct_answer_phase(self, reason: str) -> None:
        """Write the direct answer after the exploration was ended early, then stop."""
        api_client_manager.set_autonomous_logger_callback(self._api_log_callback)
        try:
            while not self._stop_event.is_set():
                try:
                    await self._write_direct_answer(reason)
                    if reason == DIRECT_ANSWER_REASON_EXPLORATION_COMPLETE:
                        # A Save & Restart interrupted the answer to a finished exploration.
                        await self._retire_answered_session()
                    self._mark_direct_answer_stop(reason)
                    break
                except RetryableProviderError as error:
                    await api_client_manager.wait_for_retryable_provider_error(
                        error,
                        role_id=error.role_id or "autonomous_direct_answer",
                        should_stop=self._stop_event.is_set,
                    )
        except asyncio.CancelledError:
            raise
        except ProviderRepairRequiredError as error:
            logger.error("Direct answer stopped for provider repair: %s", error)
            self._mark_provider_repair_stop(error)
        except Exception as error:
            logger.exception("Direct answer failed")
            self._mark_terminal_stop(
                reason=DIRECT_ANSWER_FAILED_STOP_REASON,
                message=(
                    "Autonomous research stopped exploring, but the direct answer could not be "
                    f"written ({type(error).__name__}). Progress is saved."
                ),
                payload={
                    "title": "Direct answer could not be written",
                    "recoverable": True,
                    "fatal": False,
                    "error_detail": redact_log_text(error, 600),
                    "terminal_guidance": (
                        "Fix the cause (for example provider access or Main Submitter 1's context "
                        "window), then start again and ask for the answer."
                    ),
                },
            )
        finally:
            api_client_manager.set_autonomous_logger_callback(None)
            self._running = False
            self._state.is_running = False
            await self._broadcast_stopped_once()
            if not self._ownership_handoff_active and self.top_level_terminal_callback is not None:
                try:
                    self.top_level_terminal_callback()
                except Exception:
                    logger.exception("Autonomous top-level terminal callback failed")

    def start_in_background(self) -> bool:
        """Launch the autonomous loop and retain a task handle for cancellation."""
        if self._main_task and not self._main_task.done():
            logger.warning("AutonomousCoordinator task already running")
            return False

        self._main_task = asyncio.create_task(self.start())
        self._main_task.add_done_callback(self._on_main_task_done)
        return True

    def _on_main_task_done(self, task: asyncio.Task) -> None:
        """Log background task failures and clear the retained task handle."""
        try:
            if task.cancelled():
                logger.info("AutonomousCoordinator background task cancelled")
            else:
                exc = task.exception()
                if exc:
                    logger.error(
                        "AutonomousCoordinator background task failed",
                        exc_info=(type(exc), exc, exc.__traceback__)
                    )
        finally:
            if self._main_task is task:
                self._main_task = None

    async def _broadcast_stopped_once(self) -> None:
        """Notify clients once that autonomous research is stopped."""
        if self._stop_broadcast_sent:
            return

        self._stop_broadcast_sent = True
        stats = await research_metadata.get_stats()
        payload = {
            "final_stats": stats
        }
        if self._terminal_event is not None:
            terminal_payload = self._terminal_event.model_dump(mode="json")
            payload.update(terminal_payload)
            await research_metadata.save_terminal_event(
                terminal_payload,
                expected_run_id=self._terminal_event.run_id,
                expected_generation=self._terminal_event.lifecycle_generation,
            )
            is_context_overflow = (
                self._terminal_event.reason == CONTEXT_OVERFLOW_STOP_REASON
            )
            is_lean_workspace = (
                self._terminal_event.reason == LEAN_WORKSPACE_REPAIR_REQUIRED_REASON
            )
            is_provider_repair = (
                self._terminal_event.notification_kind == "model_error"
                and self._terminal_event.reason not in {
                    "proof_output_truncation_recovery_exhausted",
                    CONTEXT_OVERFLOW_STOP_REASON,
                    LEAN_WORKSPACE_REPAIR_REQUIRED_REASON,
                }
            )
            if (
                self._terminal_event.reason == "proof_output_truncation_recovery_exhausted"
                or is_context_overflow
                or is_provider_repair
                or is_lean_workspace
            ):
                from backend.shared.provider_notification_store import record_provider_notification

                run_id = self._terminal_event.run_id or "current"
                configured_route_provider = (
                    self._terminal_event.effective_provider
                    or self._terminal_event.configured_provider
                    or "model_provider"
                )
                if is_provider_repair:
                    notification_key = (
                        f"{configured_route_provider}:"
                        f"{self._terminal_event.role_id or 'autonomous'}:"
                        f"{self._terminal_event.reason}:"
                        f"{self._terminal_event.effective_model or self._terminal_event.configured_model or '*'}"
                    )
                    provider = configured_route_provider
                    role_id = self._terminal_event.role_id
                    title = self._terminal_event.title or "Model configuration requires repair"
                elif is_context_overflow:
                    notification_key = f"proof-context-overflow:{run_id}"
                    provider = configured_route_provider
                    role_id = self._terminal_event.role_id
                    title = "Proof context limit reached"
                elif is_lean_workspace:
                    notification_key = f"lean-workspace:{run_id}"
                    provider = "lean4"
                    role_id = "autonomous_proof_formalization"
                    title = self._terminal_event.title or LEAN_WORKSPACE_REPAIR_TITLE
                else:
                    notification_key = f"proof-truncation:{run_id}"
                    provider = "proof_model"
                    role_id = "autonomous_proof_formalization"
                    title = "Proof model output repeatedly truncated"
                stored = await asyncio.to_thread(
                    record_provider_notification,
                    "auto_research_stopped",
                    {
                        **payload,
                        "notification_key": notification_key,
                        "notification_kind": "model_error",
                        "run_id": run_id,
                        "provider": provider,
                        "role_id": role_id,
                        "model": (
                            self._terminal_event.effective_model
                            or self._terminal_event.configured_model
                            or ""
                        ),
                        "reason": self._terminal_event.reason,
                        "title": title,
                        "recoverable": True,
                        "terminal_guidance": self._terminal_event.terminal_guidance or "",
                    },
                )
                payload.update(stored)
                payload["notification_key"] = stored.get("notification_key", notification_key)
        await self._broadcast("auto_research_stopped", payload)

    async def _initialize_solution_path_manager(self) -> None:
        """Create one persistent manager shared by every autonomous phase."""
        from backend.shared.solution_path import (
            build_review_prompt,
            compact_review_prompt,
            review_with_json_retry,
            solution_path_registry,
        )

        primary = next(
            (
                config
                for config in self._submitter_configs
                if config.submitter_id == 1
            ),
            None,
        )
        if primary is None:
            raise ValueError(
                "Autonomous Main Submitter 1 is required for solution-path review."
            )
        reviewer_role_id = "autonomous_solution_path_reviewer"
        api_client_manager.configure_role(
            reviewer_role_id,
            ModelConfig(
                provider=primary.provider,
                model_id=primary.model_id,
                openrouter_model_id=(
                    primary.model_id if primary.provider == "openrouter" else None
                ),
                openrouter_provider=primary.openrouter_provider,
                openrouter_reasoning_effort=primary.openrouter_reasoning_effort,
                lm_studio_fallback_id=primary.lm_studio_fallback_id,
                context_window=primary.context_window,
                max_output_tokens=primary.max_output_tokens,
                supercharge_enabled=primary.supercharge_enabled,
                supercharge_acceptance_depth=primary.supercharge_acceptance_depth,
                temperature=primary.temperature,
                max_call_seconds=primary.max_call_seconds,
            ),
        )

        async def reviewer(proposal, current_plan):
            prompt = build_review_prompt(
                user_prompt=self._base_user_research_prompt,
                proposal=proposal,
                current_plan=current_plan,
            )
            task_id = f"agg_sub1_solution_path_{proposal.review_count:03d}"

            async def call(messages):
                return await api_client_manager.generate_completion(
                    task_id=task_id,
                    role_id=reviewer_role_id,
                    model=primary.model_id,
                    messages=messages,
                    max_tokens=primary.max_output_tokens,
                )

            return await review_with_json_retry(
                prompt=prompt,
                call_completion=call,
                extract_text=lambda response: extract_message_text(
                    response["choices"][0]["message"]
                ),
                context_window=primary.context_window,
                max_output_tokens=primary.max_output_tokens,
                compact_prompt=compact_review_prompt(
                    user_prompt=self._base_user_research_prompt,
                    proposal=proposal,
                    current_plan=current_plan,
                ),
            )

        run_id = getattr(session_manager, "session_id", "") or "autonomous"
        root = Path(system_config.data_dir) / "solution_paths"
        self.solution_path_manager = await solution_path_registry.acquire(
            root,
            workflow_mode="autonomous",
            user_prompt=self._base_user_research_prompt,
            stable_run_id=run_id,
            reviewer=reviewer,
        )
        cumulative = max(
            self._solution_path_acceptance_count,
            self.solution_path_manager.state.acceptance_count,
        )
        self._solution_path_acceptance_count = cumulative
        await self.solution_path_manager.set_acceptance_count(cumulative)
        if getattr(self.solution_path_manager.state, "plan", None) is None:
            # A new Director episode continues the goal's approved path.
            try:
                from backend.autonomous.core.autonomous_director import autonomous_director

                carried = await autonomous_director.carry_over_solution_plan()
                if carried is not None:
                    await self.solution_path_manager.adopt_plan(carried)
            except Exception:
                logger.exception("Could not carry the solution path into this session")
        try:
            from backend.autonomous.core.autonomous_director import autonomous_director
            from backend.shared.solution_path.integration import enqueue_optional_update

            # A proposal the Director made while deciding this episode is reviewed here.
            pending = autonomous_director.take_pending_solution_path_update()
            if pending is not None:
                await enqueue_optional_update(
                    {"solution_path_update": pending},
                    self.solution_path_manager,
                    proposer_role="director",
                    source_phase="director_review",
                )
        except Exception:
            logger.exception("Could not queue the Director's solution path proposal")

    async def start(self) -> None:
        """Start the autonomous research loop."""
        if self._running:
            logger.warning("AutonomousCoordinator already running")
            return
        
        self._running = True
        self._stop_event.clear()
        self._state.is_running = True
        self._run_id = getattr(session_manager, "session_id", "") or "legacy"
        api_client_manager.set_assistant_memory_suppressed(
            "autonomous_allowed_outputs",
            not self._allow_mathematical_proofs,
        )
        self._stop_broadcast_sent = False
        self._terminal_event = None
        try:
            self._lifecycle_generation = await research_metadata.begin_lifecycle(
                self._run_id
            )
            free_model_manager.reset()

            async def log_callback(task_id, role_id, model, provider, prompt, response,
                                  tokens_used, duration_ms, success, error, phase):
                """Callback for logging autonomous API calls."""
                try:
                    await autonomous_api_logger.log_api_call(
                        task_id=task_id,
                        role_id=role_id,
                        model=model,
                        provider=provider,
                        prompt=prompt,
                        response_content=response,
                        tokens_used=tokens_used,
                        duration_ms=duration_ms,
                        success=success,
                        error=error,
                        phase=phase
                    )
                except Exception as e:
                    logger.error(f"Failed to log API call in autonomous logger: {e}")

            api_client_manager.set_autonomous_logger_callback(log_callback)
            self._api_log_callback = log_callback
            logger.info("Autonomous API logging enabled")
            token_tracker.reset()
            token_tracker.start_timer()
            await self.refresh_workflow_predictions()
            await self._broadcast("auto_research_started")
            logger.info("AutonomousCoordinator started")

            resume_state = await self._get_resume_point()
            # A direct answer is due once this run finishes a topic of its own;
            # topics already complete before a fresh start do not count.
            self._direct_answer_baseline_topics = (
                await self._completed_brainstorm_ids()
                if self._direct_answer_enabled and not resume_state
                else set()
            )
            # The gate runs inside the main loop so its provider failures use the
            # shared provider recovery; an unresolved earlier gate runs again.
            self._proof_framing_gate_pending = (
                not resume_state or self._proof_framing_unresolved
            )

            await self._run_research_loop(resume_state)

        except ProviderRepairRequiredError as e:
            logger.error("AutonomousCoordinator stopped for provider repair: %s", e)
            self._mark_provider_repair_stop(e)
            await self._save_workflow_state()
            raise
        except ProviderContextLengthError as e:
            logger.error("AutonomousCoordinator stopped for context overflow: %s", e)
            self._mark_context_overflow_error_stop(e)
            await self._save_workflow_state()
            raise
        except LeanWorkspaceRepairRequiredError as e:
            logger.error("AutonomousCoordinator stopped because Lean 4 needs repair: %s", e)
            self._mark_lean_workspace_repair_stop(e.to_payload())
            await self._save_workflow_state()
            raise
        except Exception as e:
            logger.error(f"AutonomousCoordinator error: {e}")
            self._mark_internal_error_stop(e)
            await self._save_workflow_state()
            raise
        finally:
            api_client_manager.set_assistant_memory_suppressed(
                "autonomous_allowed_outputs",
                False,
            )
            if self._proof_pruning_coordinator is not None:
                try:
                    await self._proof_pruning_coordinator.drain(
                        preserve_pending=True
                    )
                except Exception:
                    logger.exception(
                        "Failed to drain proof pruning during terminal cleanup"
                    )
            self._running = False
            self._state.is_running = False
            if self.solution_path_manager is not None:
                try:
                    await self.solution_path_manager.stop()
                except Exception:
                    logger.exception(
                        "Failed to stop Autonomous solution-path worker during terminal cleanup"
                    )
            token_tracker.stop_timer()
            await self._broadcast_stopped_once()
            if not self._running and not self._ownership_handoff_active:
                if self.top_level_terminal_callback is not None:
                    try:
                        self.top_level_terminal_callback()
                    except Exception:
                        logger.exception("Autonomous top-level terminal callback failed")
            logger.info("AutonomousCoordinator stopped")
    
    async def _get_resume_point(self) -> Optional[Dict[str, Any]]:
        """Get resume point if there's an interrupted workflow."""
        if research_metadata.has_interrupted_workflow():
            workflow_state = await research_metadata.get_workflow_state()
            normalized_state = await self._normalize_resume_state(workflow_state)
            if normalized_state != workflow_state:
                await research_metadata.save_workflow_state(normalized_state)
            return normalized_state
        recovered_state = await self._recover_resume_point_from_current_metadata()
        if recovered_state:
            await research_metadata.save_workflow_state(recovered_state)
            logger.info(
                "Recovered resume point from saved metadata: tier=%s topic=%s paper=%s",
                recovered_state.get("current_tier"),
                recovered_state.get("current_topic_id"),
                recovered_state.get("current_paper_id"),
            )
            return recovered_state
        return None

    async def _recover_resume_point_from_current_metadata(self) -> Optional[Dict[str, Any]]:
        """Synthesize a resume point from durable stats/metadata when workflow state is stale."""
        try:
            stats = await research_metadata.get_stats()
            topic_id = stats.get("current_brainstorm_id")
            paper_id = stats.get("current_paper_id")
            if not topic_id and not paper_id:
                return None

            paper_title = None
            reference_paper_ids: List[str] = []
            paper_phase = None
            if paper_id:
                paper_metadata = await paper_library.get_metadata(paper_id)
                if paper_metadata is None:
                    logger.info("Ignoring stale current_paper_id %s during resume recovery: metadata missing", paper_id)
                    paper_id = None
                else:
                    paper_is_complete = await paper_library.is_paper_complete(paper_id)
                    paper_title = paper_metadata.title
                    reference_paper_ids = paper_metadata.referenced_papers or []
                    if not topic_id and paper_metadata.source_brainstorm_ids:
                        topic_id = paper_metadata.source_brainstorm_ids[0]
                    if paper_metadata.status == "in_progress" or not paper_is_complete:
                        paper_content = await self._get_paper_content_for_resume(paper_id)
                        paper_phase = self._detect_paper_phase(paper_content)
                    else:
                        logger.info(
                            "Ignoring stale current_paper_id %s during resume recovery: paper is already complete",
                            paper_id,
                        )
                        paper_id = None
                        paper_title = None
                        reference_paper_ids = []

            metadata = await brainstorm_memory.get_metadata(topic_id) if topic_id else None
            if topic_id and metadata is None:
                return None

            current_tier = "tier2_paper_writing" if paper_id else "tier1_aggregation"
            if (
                metadata is not None
                and metadata.status == "complete"
                and not paper_id
                and not (metadata.papers_generated or [])
            ):
                current_tier = "tier2_paper_writing"
                paper_phase = "brainstorm_proof_verification"
            elif metadata is not None and metadata.status == "complete" and not paper_id:
                return None

            acceptance_count = await self._recover_brainstorm_acceptance_count(topic_id)
            workflow_state = await research_metadata.get_workflow_state()
            workflow_state.update(
                {
                    "is_running": False,
                    "current_tier": current_tier,
                    "current_topic_id": topic_id,
                    "current_paper_id": paper_id,
                    "current_paper_title": paper_title,
                    "paper_phase": paper_phase,
                    "reference_paper_ids": reference_paper_ids,
                    "acceptance_count": acceptance_count,
                    "papers_completed_count": stats.get("total_papers_completed", 0),
                }
            )
            return workflow_state
        except Exception as exc:
            logger.debug("Failed to recover resume point from metadata: %s", exc)
            return None
    
    async def stop(self, announce: bool = True) -> None:
        """Stop the autonomous research gracefully.
        
        IMPORTANT: This method preserves workflow state for resume capability.
        The user can resume their session by pressing Start again.
        Only the clear_all_data() method should delete workflow state.

        ``announce=False`` is used when the run goes on to write its direct
        answer: that final phase announces the stop instead.
        """
        logger.info("Stopping AutonomousCoordinator...")
        self._cancel_runtime_limit()
        self._stop_event.set()
        self._running = False
        self._state.is_running = False
        if self.solution_path_manager is not None:
            await self.solution_path_manager.stop()
        if self._proof_pruning_coordinator is not None:
            await self._proof_pruning_coordinator.drain(preserve_pending=True)
        if announce:
            await self._broadcast_stopped_once()
        else:
            self._stop_broadcast_sent = True

        async def _run_shutdown_step(label: str, awaitable, timeout: float = 5.0) -> bool:
            task = asyncio.create_task(awaitable)
            done, _ = await asyncio.wait({task}, timeout=timeout)
            if task in done:
                await asyncio.gather(task)
                return True

            task.cancel()
            def _consume_shutdown_exception(done_task: asyncio.Task) -> None:
                if done_task.cancelled():
                    return
                try:
                    exc = done_task.exception()
                except Exception as callback_exc:
                    logger.debug("Shutdown task exception retrieval failed: %s", callback_exc)
                    return
                if exc is not None:
                    logger.debug("Shutdown task completed after timeout with exception: %s", exc)

            task.add_done_callback(_consume_shutdown_exception)
            logger.warning("Timed out stopping %s; continuing shutdown", label)
            return False
        
        # A pending force request owns the child's drain; do not race its queue
        # cleanup against another stop or leave it alive across a later Start.
        handoff_task = self._manual_paper_writing_task
        if handoff_task is not None:
            await asyncio.shield(handoff_task)
            self._manual_paper_writing_task = None
            self._manual_paper_writing_triggered = False

        # Stop any running aggregator or compiler to prevent orphan tasks
        await self._stop_active_child_aggregators("autonomous stop", timeout=5.0)

        if self._brainstorm_aggregator:
            try:
                if await _run_shutdown_step("brainstorm aggregator", self._brainstorm_aggregator.stop()):
                    logger.info("Stopped brainstorm aggregator")
            except Exception as e:
                logger.warning(f"Error stopping aggregator: {e}")
        
        if self._paper_compiler:
            try:
                if await _run_shutdown_step("paper compiler", self._paper_compiler.stop()):
                    logger.info("Stopped paper compiler")
            except Exception as e:
                logger.warning(f"Error stopping compiler: {e}")
        
        # Clear autonomous API logging callback
        api_client_manager.set_autonomous_logger_callback(None)
        token_tracker.stop_timer()
        logger.info("Autonomous API logging disabled")
        
        # SAVE workflow state for resume (NOT clear it)
        # The user should be able to resume by pressing Start again
        # Only clear_all_data() should delete the workflow state
        try:
            # Determine current tier based on state
            current_tier = None
            if self._state.current_tier:
                current_tier = self._state.current_tier
            
            # Save the state with is_running=False but preserve all other data
            await self._save_workflow_state(tier=current_tier)
            logger.info(f"Workflow state saved for resume (tier={current_tier}, topic={self._current_topic_id})")
        except Exception as e:
            logger.warning(f"Could not save workflow state on stop: {e}")

        main_task = self._main_task
        if main_task and not main_task.done() and main_task is not asyncio.current_task():
            main_task.cancel()
            done, _ = await asyncio.wait({main_task}, timeout=5)
            if main_task not in done:
                raise RuntimeError("AutonomousCoordinator background task did not stop")
        
        logger.info("Autonomous research stopped - press Start to resume from last state")
    
    async def reset_current_paper(self) -> Dict[str, Any]:
        """
        Reset current paper being written and restart from appropriate phase.
        
        Behavior varies by context:
        - Tier 3 Short-Form: Reset to title selection phase (clear paper, outline, title)
        - Tier 3 Long-Form: Reset only current chapter being written (gap/intro/conclusion)
        - Tier 2 Paper (during autonomous): Delegate to compiler coordinator
        
        Returns:
            Dict with reset details (phase, what was cleared, restart point)
        """
        logger.info("Resetting current paper...")
        
        # Check if Tier 3 is active
        if self._tier3_active:
            answer_format = self._state.tier3_answer_format
            
            if answer_format == "short_form":
                # Tier 3 Short-Form: Reset to title selection
                logger.info("Tier 3 short-form reset: clearing paper, outline, and title")
                
                # Stop compiler if running
                if self._paper_compiler and self._paper_compiler.is_running:
                    await self._paper_compiler.stop()
                    logger.info("Stopped compiler for reset")
                
                # Clear paper and outline via compiler coordinator
                if self._paper_compiler:
                    await self._paper_compiler.clear_paper()
                
                # Reset title selection in final_answer_memory
                await final_answer_memory.reset_title_selection()
                
                # Broadcast reset event
                await self._broadcast("tier3_paper_reset", {
                    "format": "short_form",
                    "message": "Short-form paper reset to title selection phase"
                })
                
                return {
                    "reset_type": "tier3_short_form",
                    "cleared": ["paper", "outline", "title"],
                    "restart_phase": "title_selection",
                    "message": "Paper reset to title selection. Will select new title and rebuild from scratch."
                }
            
            elif answer_format == "long_form":
                # Tier 3 Long-Form: Reset only current chapter
                logger.info("Tier 3 long-form reset: clearing current chapter only")
                
                # Stop compiler if running
                if self._paper_compiler and self._paper_compiler.is_running:
                    await self._paper_compiler.stop()
                    logger.info("Stopped compiler for chapter reset")
                
                # Get current chapter index
                volume_org = self._state.volume_organization
                if not volume_org:
                    raise ValueError("No volume organization found for long-form reset")
                
                current_chapter_idx = None
                for idx, chapter in enumerate(volume_org.chapters):
                    if chapter.status == "writing":
                        current_chapter_idx = idx
                        break
                
                if current_chapter_idx is None:
                    raise ValueError("No chapter currently being written")
                
                # Clear current chapter
                await final_answer_memory.reset_current_chapter(current_chapter_idx)
                
                # Clear compiler paper and outline
                if self._paper_compiler:
                    await self._paper_compiler.clear_paper()
                
                chapter_type = volume_org.chapters[current_chapter_idx].chapter_type
                chapter_title = volume_org.chapters[current_chapter_idx].title
                
                # Broadcast reset event
                await self._broadcast("tier3_chapter_reset", {
                    "format": "long_form",
                    "chapter_index": current_chapter_idx,
                    "chapter_type": chapter_type,
                    "chapter_title": chapter_title,
                    "message": f"Chapter {current_chapter_idx} ({chapter_title}) reset to pending"
                })
                
                return {
                    "reset_type": "tier3_long_form_chapter",
                    "cleared": [f"chapter_{current_chapter_idx}_paper", f"chapter_{current_chapter_idx}_outline"],
                    "chapter_index": current_chapter_idx,
                    "chapter_title": chapter_title,
                    "restart_phase": "chapter_writing",
                    "message": f"Chapter {current_chapter_idx} ({chapter_title}) reset. Will rebuild this chapter from scratch."
                }
            
            else:
                raise ValueError(f"Unknown answer format: {answer_format}")
        
        else:
            # Tier 2 paper writing during autonomous (not Tier 3)
            logger.info("Tier 2 reset during autonomous: delegating to compiler coordinator")
            
            if not self._paper_compiler:
                raise ValueError("No compiler active to reset")
            
            # Delegate to compiler clear_paper
            await self._paper_compiler.clear_paper()
            
            # Broadcast reset event
            await self._broadcast("tier2_paper_reset", {
                "message": "Tier 2 paper reset to outline creation"
            })
            
            return {
                "reset_type": "tier2_autonomous",
                "cleared": ["paper", "outline", "rejection_logs"],
                "restart_phase": "outline_creation",
                "message": "Paper reset to outline creation. Will rebuild outline and paper from scratch."
            }
    
    async def _run_research_loop(
        self,
        resume_state: Optional[Dict[str, Any]],
        *,
        fallback_role_id: str = "autonomous",
    ) -> None:
        """Run the Tier 1 -> Tier 2 -> Tier 3 research loop until it stops.

        ``resume_state`` is the saved checkpoint to continue from, or ``None``
        to start at topic exploration. Start and the return to research after
        a Tier 3 ``no_answer_known`` both use this one loop.
        """
        while self._running and not self._stop_event.is_set():
          try:
            if self._proof_framing_gate_pending:
                await self._run_proof_framing_gate()
                if self._stop_event.is_set():
                    break

            if await self._direct_answer_due(resume_state):
                # The exploration finished on its own: answer the question and end.
                await self._finish_exploration_with_direct_answer()
                break

            if self.director_boundary_callback is not None and (
                not resume_state or resume_state.get("paper_phase") == "topic_exploration"
            ):
                director_action = await self.director_boundary_callback()
                if self._stop_event.is_set():
                    break
                if director_action:
                    # The Director ends this episode (new focus, new session, or solved).
                    self._mark_terminal_stop(
                        reason=str(director_action["reason"]),
                        message=str(director_action["message"]),
                        payload=director_action.get("payload"),
                    )
                    break

            # Check if resuming from interrupted state (CHECK THIS FIRST)
            if resume_state:
                resume_tier = resume_state.get("current_tier")
                resume_topic = resume_state.get("current_topic_id")
                resume_paper = resume_state.get("current_paper_id")

                logger.info(f"Resuming from interrupted workflow: tier={resume_tier}, "
                           f"topic={resume_topic}, paper={resume_paper}")

                await self._broadcast("auto_research_resumed", {
                    "tier": resume_tier,
                    "topic_id": resume_topic,
                    "paper_id": resume_paper
                })

                # DEFENSIVE: Check for Tier 3 state mismatch
                # If tier says "tier2_paper_writing" but tier3_phase is set, this was actually Tier 3
                if resume_tier == "tier2_paper_writing" and resume_state.get("tier3_phase"):
                    logger.warning(
                        f"⚠️ DETECTED TIER 3 STATE MISMATCH: "
                        f"tier={resume_tier} but tier3_phase={resume_state.get('tier3_phase')}. "
                        f"Correcting to tier3_final_answer for proper resume."
                    )
                    resume_tier = "tier3_final_answer"

                if resume_state.get("paper_phase") == "topic_exploration":
                    logger.info("Resuming topic exploration phase (restarting fresh)")
                    resume_state = None
                    self._resume_paper_phase = None
                    self._current_topic_id = None
                    self._current_paper_id = None
                    self._current_paper_title = None

                    candidate_questions = await self._topic_exploration_phase()

                    if self._stop_event.is_set():
                        break

                    if not candidate_questions.strip():
                        logger.warning("Topic exploration produced no validated candidates; restarting exploration")
                        continue

                    topic_result = await self._topic_selection_loop(candidate_questions)

                    if self._stop_event.is_set():
                        break

                    if not topic_result:
                        logger.warning("Topic selection ended without selecting a topic; restarting topic exploration")
                        continue

                    await self._select_brainstorm_references()

                    if self._stop_event.is_set():
                        break

                    write_paper = await self._brainstorm_aggregation_loop()

                    if self._stop_event.is_set():
                        break

                    if write_paper:
                        if not self._allow_research_papers:
                            await self._handle_papers_disabled_after_brainstorm()
                            continue

                        while not self._stop_event.is_set():
                            if await self._paper_compilation_workflow():
                                break
                            if self._brainstorm_missing_during_paper:
                                break
                            await api_client_manager.emit_and_wait_for_retry(
                                {
                                    "provider": "unknown",
                                    "provider_label": "Autonomous paper compiler",
                                    "role_id": "autonomous_paper_compiler",
                                    "retry_attempt": 1,
                                    "retry_after_seconds": 5,
                                    "reason": "paper_compilation_retry",
                                },
                                role_id="autonomous_paper_compiler",
                                should_stop=self._stop_event.is_set,
                            )

                        if self._stop_event.is_set():
                            break

                        if self._brainstorm_missing_during_paper:
                            self._brainstorm_missing_during_paper = False
                            continue

                        await self._record_brainstorm_paper_done()

                        while (self._brainstorm_paper_count < 3
                               and not self._stop_event.is_set()):
                            cont_decision = await self._brainstorm_continuation_decision()
                            if cont_decision != "write_another_paper":
                                break
                            self._current_paper_tracker = PaperModelTracker(
                                user_prompt=self._user_research_prompt,
                                paper_title=""
                            )
                            next_ok = False
                            while not self._stop_event.is_set():
                                next_ok = await self._paper_compilation_workflow(skip_reference_selection=True)
                                if next_ok or self._stop_event.is_set() or self._brainstorm_missing_during_paper:
                                    break
                                await api_client_manager.emit_and_wait_for_retry(
                                    {
                                        "provider": "unknown",
                                        "provider_label": "Autonomous paper compiler",
                                        "role_id": "autonomous_paper_compiler",
                                        "retry_attempt": self._brainstorm_paper_count + 1,
                                        "retry_after_seconds": 5,
                                        "reason": "paper_compilation_retry",
                                    },
                                    role_id="autonomous_paper_compiler",
                                    should_stop=self._stop_event.is_set,
                                )
                            if self._brainstorm_missing_during_paper:
                                break
                            if not next_ok or self._stop_event.is_set():
                                break
                            await self._record_brainstorm_paper_done()

                        if self._brainstorm_missing_during_paper:
                            self._brainstorm_missing_during_paper = False
                            continue

                        self._brainstorm_paper_count = 0
                        self._current_brainstorm_paper_ids = []
                        self._last_completed_paper_id = None

                        if self._stop_event.is_set():
                            break
                        if await self._run_tier3_check_after_brainstorm_cycle():
                            break

                    continue

                if resume_tier == "tier2_paper_writing" and resume_topic:
                    # If the user deleted the brainstorm while a paper was paused,
                    # the saved paper-writing resume point is no longer valid.
                    metadata = await brainstorm_memory.get_metadata(resume_topic)
                    brainstorm_db_path = brainstorm_memory.get_database_path(resume_topic)
                    if metadata is None or not os.path.exists(brainstorm_db_path):
                        await self._clear_stale_paper_writing_state(
                            resume_topic,
                            "saved Tier 2 resume references a deleted brainstorm",
                            paper_id=resume_paper,
                            mark_missing=False
                        )
                        resume_state = None
                        continue

                    # Resume paper writing - skip to compilation
                    # CRITICAL: Restore paper_id so compilation workflow knows to resume
                    self._current_topic_id = resume_topic
                    self._current_paper_id = resume_paper  # FIX: Restore paper_id
                    await self._recover_brainstorm_acceptance_count(resume_topic)

                    if resume_paper and resume_state.get("paper_phase") != "paper_proof_verification":
                        resume_paper_metadata = await paper_library.get_metadata(resume_paper)
                        if resume_paper_metadata and resume_paper_metadata.status == "complete":
                            if await paper_library.is_paper_complete(resume_paper):
                                logger.info(
                                    "Recovered completed paper %s from stale Tier 2 resume state; "
                                    "running paper proof checkpoint instead of recompiling.",
                                    resume_paper,
                                )
                                resume_state["paper_phase"] = "paper_proof_verification"
                        elif resume_paper and resume_paper_metadata is None:
                            resume_title = (
                                resume_state.get("current_paper_title")
                                or self._current_paper_title
                            )
                            if await self._unregistered_paper_is_resumable(
                                resume_paper,
                                resume_topic,
                                resume_title,
                                resume_state.get("paper_phase"),
                            ):
                                logger.info(
                                    "Resuming in-progress paper %s from workflow state "
                                    "(not yet saved to the paper library)",
                                    resume_paper,
                                )
                                self._current_paper_title = resume_title
                                self._resume_paper_phase = await self._unregistered_paper_section_phase(
                                    resume_state.get("paper_phase")
                                )
                                resume_state["paper_phase"] = self._resume_paper_phase
                            else:
                                logger.warning(
                                    "Ignoring stale current_paper_id %s during resume: metadata missing",
                                    resume_paper,
                                )
                                self._current_paper_id = None
                                resume_paper = None

                    paper_resume_completed = False
                    if (
                        resume_state.get("paper_phase") == "paper_proof_verification"
                        and resume_paper
                        and self._proof_outputs_enabled()
                    ):
                        logger.info(
                            "Resuming paper proof verification before continuing: %s",
                            resume_paper,
                        )
                        paper_metadata = await paper_library.get_metadata(resume_paper)
                        paper_content = await paper_library.get_paper_content(
                            resume_paper,
                            strip_proofs=True,
                        )
                        if paper_metadata and paper_content:
                            self._current_paper_title = paper_metadata.title
                            self._current_reference_papers = paper_metadata.referenced_papers or self._current_reference_papers
                            proof_status = await self._run_completed_paper_proof_checks(
                                paper_id=resume_paper,
                                title=paper_metadata.title,
                                content=paper_content,
                                source_brainstorm_ids=paper_metadata.source_brainstorm_ids,
                            )
                            if proof_status != "complete":
                                if proof_status == "error_preserved":
                                    self._stop_for_proof_stage_error(
                                        "the proof check of the completed paper ran into an error"
                                    )
                                break
                            if self._stop_event.is_set():
                                break
                            await self._schedule_auto_paper_critique_if_missing(
                                paper_id=resume_paper,
                                paper_title=paper_metadata.title,
                            )
                            self._last_completed_paper_id = resume_paper
                            self._current_paper_id = None
                            self._current_paper_title = None
                            self._current_paper_tracker = None
                            self._resume_paper_phase = None
                            await self._save_workflow_state(tier=None, phase=None)
                            paper_resume_completed = True
                        else:
                            logger.warning(
                                "Cannot resume paper proof verification for %s; saved paper metadata/content is missing",
                                resume_paper,
                            )
                            self._current_paper_id = None

                    if resume_state.get("paper_phase") == "brainstorm_proof_verification":
                        logger.info(
                            "Resuming brainstorm proof verification before paper compilation: %s",
                            resume_topic,
                        )
                        self._resume_paper_phase = None
                        proof_status = await self._run_brainstorm_completion_proofs()
                        if self._stop_event.is_set() or proof_status != "complete":
                            break

                    continuation_pending = (
                        resume_state.get("paper_phase") == "brainstorm_continuation"
                    )
                    if continuation_pending:
                        # This cycle's paper is already written; only the
                        # write-another-or-move-on decision is left.
                        logger.info(
                            "Resuming brainstorm continuation decision for %s",
                            resume_topic,
                        )
                        self._resume_paper_phase = None
                        self._brainstorm_paper_count = max(
                            self._brainstorm_paper_count,
                            len(metadata.papers_generated or []),
                        )

                    resume_state = None  # Clear resume state before retry loop

                    if not self._allow_research_papers:
                        logger.info("Research paper output disabled; skipping resumed Tier 2 paper compilation")
                        await self._handle_papers_disabled_after_brainstorm()
                        continue

                    # A resumed brainstorm MUST produce a paper - retry until success or stop
                    _resume_paper_attempt = 0
                    if not paper_resume_completed and not continuation_pending:
                        while not self._stop_event.is_set():
                            _resume_paper_attempt += 1
                            if _resume_paper_attempt > 1:
                                logger.warning(
                                    f"Resume paper compilation attempt {_resume_paper_attempt} "
                                    f"for brainstorm {self._current_topic_id} - retrying..."
                                )
                                await api_client_manager.emit_and_wait_for_retry(
                                    {
                                        "provider": "unknown",
                                        "provider_label": "Autonomous paper compiler",
                                        "role_id": "autonomous_paper_compiler",
                                        "retry_attempt": _resume_paper_attempt,
                                        "retry_after_seconds": 5,
                                        "reason": "paper_compilation_retry",
                                    },
                                    role_id="autonomous_paper_compiler",
                                    should_stop=self._stop_event.is_set,
                                )
                            if await self._paper_compilation_workflow(
                                emit_resume_event=(_resume_paper_attempt == 1)
                            ):
                                break
                            if self._brainstorm_missing_during_paper:
                                break

                    if self._brainstorm_missing_during_paper:
                        self._brainstorm_missing_during_paper = False
                        continue

                    if not self._stop_event.is_set():
                        if continuation_pending:
                            # Counted before the pause; the redundancy check may not have run.
                            await self._check_paper_redundancy()
                        else:
                            await self._record_brainstorm_paper_done()

                        # Continuation loop for resumed tier2 paper
                        while (self._brainstorm_paper_count < 3
                               and not self._stop_event.is_set()):
                            cont_decision = await self._brainstorm_continuation_decision()
                            if cont_decision != "write_another_paper":
                                break
                            logger.info(f"Writing paper {self._brainstorm_paper_count + 1}/3 from resumed brainstorm {self._current_topic_id}")
                            self._current_paper_tracker = PaperModelTracker(
                                user_prompt=self._user_research_prompt,
                                paper_title=""
                            )
                            next_ok = False
                            while not self._stop_event.is_set():
                                next_ok = await self._paper_compilation_workflow(skip_reference_selection=True)
                                if next_ok or self._stop_event.is_set() or self._brainstorm_missing_during_paper:
                                    break
                                await api_client_manager.emit_and_wait_for_retry(
                                    {
                                        "provider": "unknown",
                                        "provider_label": "Autonomous paper compiler",
                                        "role_id": "autonomous_paper_compiler",
                                        "retry_attempt": self._brainstorm_paper_count + 1,
                                        "retry_after_seconds": 5,
                                        "reason": "paper_compilation_retry",
                                    },
                                    role_id="autonomous_paper_compiler",
                                    should_stop=self._stop_event.is_set,
                                )
                            if self._brainstorm_missing_during_paper:
                                break
                            if not next_ok or self._stop_event.is_set():
                                break
                            await self._record_brainstorm_paper_done()

                        if self._brainstorm_missing_during_paper:
                            self._brainstorm_missing_during_paper = False
                            continue

                        self._brainstorm_paper_count = 0
                        self._current_brainstorm_paper_ids = []
                        self._last_completed_paper_id = None

                        if self._stop_event.is_set():
                            break
                        if await self._run_tier3_check_after_brainstorm_cycle():
                            break

                    continue
                elif resume_tier == "tier1_aggregation" and resume_topic:
                    # Resume brainstorm aggregation
                    self._current_topic_id = resume_topic

                    # Verify topic still exists; if missing, clear resume state
                    metadata = await brainstorm_memory.get_metadata(resume_topic)
                    if metadata is None:
                        logger.warning(f"Resume state references missing brainstorm {resume_topic}; clearing resume state")
                        self._current_topic_id = None
                        await self._save_workflow_state(tier="tier1_aggregation")
                        resume_state = None
                        continue
                    await self._recover_brainstorm_acceptance_count(resume_topic)
                    if metadata.status == "complete":
                        if metadata.papers_generated:
                            logger.info(
                                "Completed brainstorm %s already has generated paper(s); "
                                "starting a fresh topic exploration instead of replaying proof/paper handoff.",
                                resume_topic,
                            )
                            self._current_topic_id = None
                            self._current_paper_id = None
                            self._current_paper_title = None
                            self._current_reference_papers = []
                            self._current_reference_brainstorms = []
                            await self._save_workflow_state(
                                tier="tier1_aggregation",
                                phase="topic_exploration",
                            )
                            resume_state = {
                                **resume_state,
                                "current_tier": "tier1_aggregation",
                                "current_topic_id": None,
                                "current_paper_id": None,
                                "current_paper_title": None,
                                "paper_phase": "topic_exploration",
                            }
                            continue
                        logger.info(
                            "Recovered completed brainstorm %s from Tier 1 resume state; "
                            "continuing at proof/paper handoff instead of aggregation.",
                            resume_topic,
                        )
                        await self._save_workflow_state(
                            tier="tier2_paper_writing",
                            phase="brainstorm_proof_verification",
                        )
                        resume_state = {
                            **resume_state,
                            "current_tier": "tier2_paper_writing",
                            "paper_phase": "brainstorm_proof_verification",
                            "acceptance_count": self._acceptance_count,
                        }
                        continue

                    if resume_state.get("paper_phase") == "reference_selection":
                        logger.info(
                            "Resuming pre-brainstorm reference selection for %s",
                            resume_topic,
                        )
                        await self._select_brainstorm_references()
                        if self._stop_event.is_set():
                            break

                    write_paper = await self._brainstorm_aggregation_loop()
                    resume_state = None  # Clear resume state after handling

                    if self._stop_event.is_set():
                        break

                    if write_paper:
                        if not self._allow_research_papers:
                            await self._handle_papers_disabled_after_brainstorm()
                            continue

                        # A completed brainstorm MUST produce a paper - retry until success or stop
                        _resume_paper_attempt = 0
                        while not self._stop_event.is_set():
                            _resume_paper_attempt += 1
                            if _resume_paper_attempt > 1:
                                logger.warning(
                                    f"Resume paper compilation attempt {_resume_paper_attempt} "
                                    f"for brainstorm {self._current_topic_id} - retrying..."
                                )
                                await api_client_manager.emit_and_wait_for_retry(
                                    {
                                        "provider": "unknown",
                                        "provider_label": "Autonomous paper compiler",
                                        "role_id": "autonomous_paper_compiler",
                                        "retry_attempt": _resume_paper_attempt,
                                        "retry_after_seconds": 5,
                                        "reason": "paper_compilation_retry",
                                    },
                                    role_id="autonomous_paper_compiler",
                                    should_stop=self._stop_event.is_set,
                                )
                            if await self._paper_compilation_workflow():
                                break
                            if self._brainstorm_missing_during_paper:
                                break

                        if self._stop_event.is_set():
                            break

                        if self._brainstorm_missing_during_paper:
                            self._brainstorm_missing_during_paper = False
                            continue

                        await self._record_brainstorm_paper_done()

                        # Continuation loop for resumed brainstorm
                        while (self._brainstorm_paper_count < 3
                               and not self._stop_event.is_set()):
                            cont_decision = await self._brainstorm_continuation_decision()
                            if cont_decision != "write_another_paper":
                                break
                            logger.info(f"Writing paper {self._brainstorm_paper_count + 1}/3 from resumed brainstorm {self._current_topic_id}")
                            self._current_paper_tracker = PaperModelTracker(
                                user_prompt=self._user_research_prompt,
                                paper_title=""
                            )
                            next_ok = False
                            while not self._stop_event.is_set():
                                next_ok = await self._paper_compilation_workflow(skip_reference_selection=True)
                                if next_ok or self._stop_event.is_set() or self._brainstorm_missing_during_paper:
                                    break
                                await api_client_manager.emit_and_wait_for_retry(
                                    {
                                        "provider": "unknown",
                                        "provider_label": "Autonomous paper compiler",
                                        "role_id": "autonomous_paper_compiler",
                                        "retry_attempt": self._brainstorm_paper_count + 1,
                                        "retry_after_seconds": 5,
                                        "reason": "paper_compilation_retry",
                                    },
                                    role_id="autonomous_paper_compiler",
                                    should_stop=self._stop_event.is_set,
                                )
                            if self._brainstorm_missing_during_paper:
                                break
                            if not next_ok or self._stop_event.is_set():
                                break
                            await self._record_brainstorm_paper_done()

                        if self._brainstorm_missing_during_paper:
                            self._brainstorm_missing_during_paper = False
                            continue

                        self._brainstorm_paper_count = 0
                        self._current_brainstorm_paper_ids = []
                        self._last_completed_paper_id = None

                        if self._stop_event.is_set():
                            break
                        if await self._run_tier3_check_after_brainstorm_cycle():
                            break

                    continue
                elif resume_tier == "tier3_final_answer":
                    # Resume Tier 3 final answer generation only if tier3 is
                    # enabled or the user forced this one
                    if not self._tier3_enabled and not self._tier3_forced:
                        logger.info("Tier 3 disabled — skipping Tier 3 resume, returning to topic selection")
                        if final_answer_memory.get_state().status != "complete":
                            await final_answer_memory.set_active(False)
                        self._tier3_active = False
                        resume_state = None
                        continue

                    tier3_state = final_answer_memory.get_state()

                    logger.info(f"Resuming Tier 3 final answer: format={tier3_state.answer_format}, "
                               f"status={tier3_state.status}, is_active={tier3_state.is_active}")

                    if tier3_state and tier3_state.is_active:
                        # Resume Tier 3 from saved state
                        completed = await self._resume_tier3_workflow(tier3_state)
                        resume_state = None  # Clear resume state after handling
                        if completed:
                            await self._record_tier3_completion()
                        else:
                            await self._deactivate_unfinished_tier3()

                        if completed:
                            # Final answer complete - system should stop
                            logger.info("Tier 3 resumed and completed - autonomous research complete")
                            await self._broadcast("final_answer_complete", {
                                "resumed": True,
                                "format": tier3_state.answer_format
                            })
                            break
                        else:
                            # no_answer_known - continue research
                            logger.info("Tier 3 resumed but needs more research - continuing")
                            continue
                    else:
                        # Tier 3 state not active or invalid - start fresh
                        logger.warning("Tier 3 state not active, starting fresh topic selection")
                        self._tier3_active = False
                        resume_state = None
                        continue
                else:
                    # Unknown resume state, start fresh
                    resume_state = None

            # CRITICAL: Check if there's an unsaved paper from previous topic
            # Skip this check if we were resuming tier2 (paper is intentionally "unsaved" during resume)
            if self._current_paper_id and not await self._is_paper_saved(self._current_paper_id):
                logger.warning(f"Unsaved paper detected: {self._current_paper_id}. Saving before starting new topic.")

                # Get current paper content
                current_paper = await compiler_paper_memory.get_paper()
                current_outline = await outline_memory.get_outline()

                if current_paper:
                    # Save paper without marking as complete (it's still in progress)
                    await self._handle_paper_completion(
                        paper_id=self._current_paper_id,
                        title=self._current_paper_title or "Untitled Paper",
                        content=current_paper,
                        outline=current_outline or "[Outline not available]",
                        reference_paper_ids=getattr(self, '_current_reference_papers', []),
                        mark_complete=False  # Keep paper state for resume
                    )
                    logger.info(f"Saved incomplete paper {self._current_paper_id} before topic switch")


            # Check for forced immediate Tier 3 (skip_incomplete mode)
            if self._force_tier3_immediate:
                logger.info("Forced Tier 3 (skip_incomplete): Triggering immediately")
                self._force_tier3_immediate = False  # Clear flag
                self._tier3_forced = True

                # Verify we have papers to work with
                all_papers = await paper_library.get_all_papers()
                if len(all_papers) > 0:
                    completed = await self._tier3_final_answer_workflow()

                    if completed:
                        await self._record_tier3_completion()
                        logger.info("FINAL ANSWER COMPLETE - Autonomous research finished")
                        await self._broadcast("final_answer_complete", {
                            "format": final_answer_memory.get_answer_format(),
                            "status": final_answer_memory.get_state().status
                        })
                        break
                    else:
                        logger.info("Tier 3 returned no_answer_known - continuing research")
                else:
                    logger.warning("Cannot run forced Tier 3: no completed papers")

            # Phase 0: Topic Exploration (mini-brainstorm of candidate questions)
            candidate_questions = await self._topic_exploration_phase()

            if self._stop_event.is_set():
                break

            if not candidate_questions.strip():
                logger.warning("Topic exploration produced no validated candidates; restarting exploration")
                continue

            # Phase 1: Topic selection (informed by exploration candidates)
            topic_result = await self._topic_selection_loop(candidate_questions)

            if self._stop_event.is_set():
                break

            if not topic_result:
                logger.warning("Topic selection ended without selecting a topic; restarting topic exploration")
                continue

            # Phase 1.5: Pre-brainstorm reference selection.
            await self._select_brainstorm_references()

            if self._stop_event.is_set():
                break

            # Phase 2: Brainstorm aggregation (with reference papers)
            write_paper = await self._brainstorm_aggregation_loop()

            if self._stop_event.is_set():
                break

            if not write_paper:
                # Continue with brainstorm, loop back
                continue

            if not self._allow_research_papers:
                await self._handle_papers_disabled_after_brainstorm()
                continue

            # Phase 3: Paper compilation
            # A completed brainstorm MUST produce a paper.
            # Retry indefinitely until success or user stops - no skipping allowed.
            await self._save_workflow_state(tier="tier2_paper_writing")

            paper_success = False
            _paper_attempt = 0
            while not self._stop_event.is_set():
                _paper_attempt += 1
                if _paper_attempt > 1:
                    logger.warning(
                        f"Paper compilation attempt {_paper_attempt} for brainstorm "
                        f"{self._current_topic_id} (previous attempt failed) - retrying..."
                    )
                    await api_client_manager.emit_and_wait_for_retry(
                        {
                            "provider": "unknown",
                            "provider_label": "Autonomous paper compiler",
                            "role_id": "autonomous_paper_compiler",
                            "retry_attempt": _paper_attempt,
                            "retry_after_seconds": 5,
                            "reason": "paper_compilation_retry",
                        },
                        role_id="autonomous_paper_compiler",
                        should_stop=self._stop_event.is_set,
                    )

                paper_success = await self._paper_compilation_workflow()

                if paper_success or self._stop_event.is_set() or self._brainstorm_missing_during_paper:
                    break

            if self._stop_event.is_set():
                break

            if self._brainstorm_missing_during_paper:
                self._brainstorm_missing_during_paper = False
                continue

            # Only check redundancy and log completion if paper was successful
            if paper_success:
                await self._record_brainstorm_paper_done()

                # Brainstorm multi-paper continuation loop (max 3 papers per brainstorm)
                while (self._brainstorm_paper_count < 3
                       and not self._stop_event.is_set()):
                    decision = await self._brainstorm_continuation_decision()
                    if decision != "write_another_paper":
                        break

                    logger.info(f"Writing paper {self._brainstorm_paper_count + 1}/3 from brainstorm {self._current_topic_id}")
                    self._current_paper_tracker = PaperModelTracker(
                        user_prompt=self._user_research_prompt,
                        paper_title=""
                    )
                    next_paper_success = False
                    _next_attempt = 0
                    while not self._stop_event.is_set():
                        _next_attempt += 1
                        if _next_attempt > 1:
                            await api_client_manager.emit_and_wait_for_retry(
                                {
                                    "provider": "unknown",
                                    "provider_label": "Autonomous paper compiler",
                                    "role_id": "autonomous_paper_compiler",
                                    "retry_attempt": _next_attempt,
                                    "retry_after_seconds": 5,
                                    "reason": "paper_compilation_retry",
                                },
                                role_id="autonomous_paper_compiler",
                                should_stop=self._stop_event.is_set,
                            )
                        next_paper_success = await self._paper_compilation_workflow(
                            skip_reference_selection=True
                        )
                        if next_paper_success or self._stop_event.is_set() or self._brainstorm_missing_during_paper:
                            break

                    if self._brainstorm_missing_during_paper:
                        break

                    if not next_paper_success or self._stop_event.is_set():
                        break

                    await self._record_brainstorm_paper_done()

                if self._brainstorm_missing_during_paper:
                    self._brainstorm_missing_during_paper = False
                    continue

                if self._brainstorm_paper_count >= 3:
                    logger.info("Brainstorm paper limit reached (3/3)")
                    await self._broadcast("brainstorm_paper_limit_reached", {
                        "topic_id": self._current_topic_id,
                        "paper_count": self._brainstorm_paper_count
                    })

                self._brainstorm_paper_count = 0
                self._current_brainstorm_paper_ids = []
                self._last_completed_paper_id = None

                if self._stop_event.is_set():
                    break

                if await self._run_tier3_check_after_brainstorm_cycle():
                    break

                logger.info("Brainstorm cycle complete, returning to topic selection")

          except FreeModelExhaustedError as e:
            # All free models exhausted after retries - wait briefly and retry
            logger.warning(f"AutonomousCoordinator: all free models exhausted: {e}")
            await self._save_workflow_state()
            await self._wait_after_free_models_exhausted(e, fallback_role_id)
            resume_state = await self._resume_point_after_provider_pause()
          except RetryableProviderError as e:
            logger.warning("AutonomousCoordinator paused for retryable provider failure: %s", e)
            await self._save_workflow_state()
            await api_client_manager.wait_for_retryable_provider_error(
                e,
                role_id=e.role_id or fallback_role_id,
                should_stop=self._stop_event.is_set,
            )
            resume_state = await self._resume_point_after_provider_pause()

    async def _wait_after_free_models_exhausted(
        self,
        error: FreeModelExhaustedError,
        fallback_role_id: str,
    ) -> None:
        """Announce an all-free-models cooldown and wait before trying again."""
        # The exhausted role is named only when the error carries it;
        # otherwise the event stays at mode and role level.
        exhausted_route = api_client_manager.route_identity_for_role(
            route_identity_from_error(error).get("role_id") or fallback_role_id,
            workflow_mode="autonomous",
            error=error,
            provider="openrouter",
        )
        exhausted_role = exhausted_route.get("role_id") or fallback_role_id
        await self._broadcast("free_models_exhausted", _merge_route_fields({
            "role_id": exhausted_role,
            "message": "All free models exhausted, waiting to retry",
        }, exhausted_route))
        await api_client_manager.emit_and_wait_for_retry(
            _merge_route_fields({
                "provider": "openrouter",
                "provider_label": "OpenRouter free models",
                "role_id": exhausted_role,
                "retry_after_seconds": 120,
                "reason": "free_models_exhausted",
            }, exhausted_route),
            role_id=exhausted_role,
            should_stop=self._stop_event.is_set,
            error=error,
        )

    async def _resume_point_after_provider_pause(self) -> Optional[Dict[str, Any]]:
        """Return the saved checkpoint so the loop carries on where it paused.

        The pause saved the workflow state first. Continuing from it keeps the
        selected topic, the paper in progress or the Tier 3 step, instead of
        abandoning them and starting a new topic cycle.
        """
        if self._stop_event.is_set():
            return None
        return await self._get_resume_point()

    async def _resume_research_loop_after_tier3(
        self,
        resume_state: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Resume the main research loop after a forced Tier 3 run hands back.
        
        This method is called as a background task when Tier 3 determines that
        more research is needed, or with ``resume_state`` when a provider failure
        interrupted Tier 3 and the loop must continue that Tier 3 step under its
        shared provider recovery.
        """
        logger.info(
            "Resuming research loop after Tier 3 %s",
            "provider interruption" if resume_state else "no_answer_known",
        )
        # This loop reports its own ending, as a new Start would.
        self._terminal_event = None
        self._stop_broadcast_sent = False

        # Broadcast resume event
        if not resume_state:
            await self._broadcast("auto_research_resumed", {
                "tier": "tier1_aggregation",
                "topic_id": None,  # Will select new topic
                "paper_id": None,
                "reason": "tier3_no_answer_known"
            })
        
        try:
            await self._run_research_loop(resume_state, fallback_role_id="autonomous_resumed")

        except ProviderRepairRequiredError as e:
            logger.error("Resumed Autonomous research stopped for provider repair: %s", e)
            self._mark_provider_repair_stop(e)
            await self._save_workflow_state()
        except ProviderContextLengthError as e:
            logger.error("Resumed Autonomous research stopped for context overflow: %s", e)
            self._mark_context_overflow_error_stop(e)
            await self._save_workflow_state()
        except LeanWorkspaceRepairRequiredError as e:
            logger.error("Resumed Autonomous research stopped because Lean 4 needs repair: %s", e)
            self._mark_lean_workspace_repair_stop(e.to_payload())
            await self._save_workflow_state()
        except Exception as e:
            logger.error(f"Error in resumed research loop: {e}")
            self._mark_internal_error_stop(e)
            await self._save_workflow_state()
        finally:
            if self._proof_pruning_coordinator is not None:
                try:
                    await self._proof_pruning_coordinator.drain(
                        preserve_pending=True
                    )
                except Exception:
                    logger.exception(
                        "Failed to drain proof pruning during resumed-run cleanup"
                    )
            self._running = False
            self._state.is_running = False
            token_tracker.stop_timer()

            shared_training_memory.insights.clear()
            shared_training_memory.submission_count = 0
            shared_training_memory.last_ragged_submission_count = 0
            logger.info("Cleared shared_training_memory in-memory data (will reload from file when needed)")
            
            await self._broadcast_stopped_once()
            if not self._running and not self._ownership_handoff_active:
                self._notify_top_level_terminal()
            logger.info("Resumed research loop completed")
    
    def get_state(self) -> AutonomousResearchState:
        """Get current state."""
        return self._state
    
    def get_validator_config(self) -> Optional[Dict[str, Any]]:
        """
        Get the current validator configuration.
        Returns None if not initialized.
        
        Returns:
            Dict with validator model/runtime settings, or None if not initialized.
        """
        if not self._validator_model:
            return None
        
        return {
            "validator_model": self._validator_model,
            "validator_context_window": self._validator_context,
            "validator_max_tokens": self._validator_max_tokens,
            "validator_provider": self._validator_provider,
            "validator_openrouter_provider": self._validator_openrouter_provider,
            "validator_openrouter_reasoning_effort": self._validator_openrouter_reasoning_effort,
            "validator_supercharge_enabled": self._validator_supercharge_enabled,
            "validator_supercharge_acceptance_depth": self._validator_supercharge_acceptance_depth,
            "validator_temperature": self._validator_temperature,
            "validator_max_call_seconds": self._validator_max_call_seconds,
        }

    def get_proof_runtime_config(self) -> Optional[Dict[str, Any]]:
        """Return the current proof runtime snapshot when initialized."""
        if not self._validator_model:
            return None
        return self._build_proof_runtime_config_snapshot()

    # ========================================================================
    # PHASE 0: TOPIC EXPLORATION (Pre-Selection Candidate Brainstorm)
    # ========================================================================
    
    async def _topic_exploration_phase(self) -> str:
        """
        Topic exploration phase using the full Part 1 aggregator infrastructure.
        All configured submitters run in parallel, batch validation up to 3 at a time.
        Collects 5 accepted candidate brainstorm questions before topic selection.
            
        Returns:
            Formatted candidate questions DB for injection into topic selection prompt.
        """
        api_client_manager.set_autonomous_phase("topic_exploration")
        await self._enter_topic_exploration_boundary()
        
        TARGET_CANDIDATES = 5
        
        await self._broadcast("topic_exploration_started", {
            "target": TARGET_CANDIDATES,
            "resumed_count": 0
        })
        
        logger.info(f"Starting topic exploration phase (target: {TARGET_CANDIDATES} candidates)")
        
        # Build the exploration user prompt for the aggregator
        from backend.autonomous.prompts.topic_exploration_prompts import build_exploration_user_prompt
        
        brainstorms_summary = await autonomous_rag_manager.get_all_brainstorms_summary()
        papers_summary = await autonomous_rag_manager.get_all_papers_summary()
        
        exploration_prompt = build_exploration_user_prompt(
            user_research_prompt=self._get_effective_user_research_prompt(),
            brainstorms_summary=brainstorms_summary,
            papers_summary=papers_summary
        )
        
        # Create a temp exploration database file in the brainstorms directory
        exploration_db_path = brainstorm_memory._base_dir / "exploration_candidates.txt"
        exploration_db_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Clear any stale exploration DB
        if exploration_db_path.exists():
            exploration_db_path.unlink()
        
        # Override shared training memory path for exploration
        original_shared_path = system_config.shared_training_file
        system_config.shared_training_file = str(exploration_db_path)
        original_memory_path = shared_training_memory.file_path
        shared_training_memory.file_path = exploration_db_path
        await shared_training_memory.reload_insights_from_current_path()
        
        exploration_aggregator = None
        exploration_completed = False
        
        try:
            exploration_aggregator = AggregatorCoordinator()
            self._track_child_aggregator(exploration_aggregator)
            
            await exploration_aggregator.initialize(
                user_prompt=exploration_prompt,
                submitter_configs=self._submitter_configs,
                validator_model=self._validator_model,
                user_files=[],
                skip_stats_load=True,
                validator_context_window=self._validator_context,
                validator_max_tokens=self._validator_max_tokens,
                validator_provider=self._validator_provider,
                validator_openrouter_provider=self._validator_openrouter_provider,
                validator_openrouter_reasoning_effort=self._validator_openrouter_reasoning_effort,
                validator_lm_studio_fallback=self._validator_lm_studio_fallback,
                validator_supercharge_enabled=self._validator_supercharge_enabled,
                validator_supercharge_acceptance_depth=self._validator_supercharge_acceptance_depth,
                validator_temperature=self._validator_temperature,
                validator_max_call_seconds=self._validator_max_call_seconds,
                creativity_emphasis_boost_enabled=self._creativity_emphasis_boost_enabled,
                enable_cleanup_review=False,
                # Candidate questions and titles need no calculations.
                enable_wolfram_tool=False,
                proof_database_store=proof_database,
                proof_context_requesting_run_id=(
                    self._run_id or getattr(session_manager, "session_id", "") or ""
                ),
                solution_path_manager=self.solution_path_manager,
                solution_path_acceptance_count_owner=False,
                local_rejection_log_dir=str(brainstorm_memory._base_dir),
                local_rejection_log_template="topic_exploration_submitter_{submitter_id}_rejections.txt",
                reset_local_rejection_logs_on_start=True,
                assistant_workflow_mode_override="autonomous",
            )
            
            # Set WebSocket broadcaster so aggregator events flow through
            if self._broadcast_callback:
                exploration_aggregator.websocket_broadcaster = self._broadcast
            
            # Start the aggregator (parallel submitters + batch validator)
            await exploration_aggregator.start()
            logger.info("Exploration aggregator started with parallel submitters")
            
            last_acceptances = 0
            last_rejections = 0
            
            while self._running and not self._stop_event.is_set():
                status = await exploration_aggregator.get_status()
                child_fatal_type = getattr(exploration_aggregator, "fatal_error_type", None)
                if child_fatal_type == LEAN_WORKSPACE_REPAIR_REQUIRED_REASON:
                    self._mark_lean_workspace_repair_stop(
                        getattr(exploration_aggregator, "fatal_error_payload", None)
                    )
                    self._stop_event.set()
                    return ""
                if child_fatal_type == "provider_repair_required":
                    payload = getattr(exploration_aggregator, "fatal_error_payload", None) or {}
                    self._mark_terminal_stop(
                        reason="provider_repair_required",
                        message=str(payload.get("message") or "Research stopped for provider repair."),
                        payload=payload,
                    )
                    self._stop_event.set()
                    return ""
                if child_fatal_type == "context_overflow":
                    logger.error(
                        "Topic exploration stopped for context overflow: %s",
                        getattr(exploration_aggregator, "fatal_error_message", ""),
                    )
                    self._mark_context_overflow_stop(
                        getattr(exploration_aggregator, "fatal_error_payload", None)
                    )
                    self._stop_event.set()
                    return ""
                if not status.is_running:
                    logger.warning("Topic exploration aggregator stopped unexpectedly")
                    return ""
                current_acceptances = status.total_acceptances
                current_rejections = status.total_rejections
                
                # Track new acceptances
                if current_acceptances > last_acceptances:
                    last_acceptances = current_acceptances
                    
                    await self._broadcast("topic_exploration_progress", {
                        "accepted": current_acceptances,
                        "target": TARGET_CANDIDATES,
                        "total_attempts": current_acceptances + current_rejections
                    })
                    
                    await self._save_workflow_state(
                        tier="tier1_aggregation",
                        phase="topic_exploration"
                    )
                    
                    logger.info(f"TopicExploration: {current_acceptances}/{TARGET_CANDIDATES} candidates accepted")
                    
                    if current_acceptances >= TARGET_CANDIDATES:
                        logger.info(f"TopicExploration: Target of {TARGET_CANDIDATES} candidates reached")
                        break
                
                # Track rejections for progress totals. Rejections do not end
                # exploration; this phase runs until enough candidates are accepted.
                if current_rejections > last_rejections:
                    last_rejections = current_rejections
                
                await asyncio.sleep(2)
            
            # Stop the exploration aggregator
            await exploration_aggregator.stop()

            if last_acceptances < TARGET_CANDIDATES:
                logger.warning(
                    "Topic exploration ended before target: %s/%s candidates accepted",
                    last_acceptances,
                    TARGET_CANDIDATES,
                )
                return ""
            
            # Read accepted candidates from the exploration database
            candidates_text = ""
            if exploration_db_path.exists():
                async with aiofiles.open(exploration_db_path, 'r', encoding='utf-8') as f:
                    raw_content = await f.read()
                
                if raw_content.strip():
                    # Format into the candidate DB structure expected by topic selector
                    entries = shared_training_memory.parse_submission_contents(raw_content)
                    lines = [
                        "ACCEPTED CANDIDATE BRAINSTORM QUESTIONS:",
                        "=" * 60
                    ]
                    for i, entry in enumerate(entries, 1):
                        lines.append(f"\nCandidate #{i}:")
                        lines.append(f"  {entry}")
                        lines.append("-" * 40)
                    candidates_text = "\n".join(lines)
            
            if not candidates_text.strip():
                logger.warning(
                    "Topic exploration reached target count but no candidate text was available; restarting exploration"
                )
                return ""

            await self._broadcast("topic_exploration_complete", {
                "accepted_count": last_acceptances,
                "total_attempts": last_acceptances + last_rejections
            })
            
            logger.info(f"Topic exploration complete: {last_acceptances} candidates accepted")
            exploration_completed = True
            
            return candidates_text
            
        except FreeModelExhaustedError:
            # Stop aggregator if running
            if exploration_aggregator:
                try:
                    await exploration_aggregator.stop()
                except Exception as stop_exc:
                    logger.warning("Error stopping topic exploration aggregator after free-model exhaustion: %s", stop_exc)
            raise
        except Exception as e:
            if api_client_manager.is_provider_failure(e):
                raise
            logger.error(f"Topic exploration phase error: {e}")
            if exploration_aggregator:
                try:
                    await exploration_aggregator.stop()
                except Exception as stop_exc:
                    logger.warning("Error stopping topic exploration aggregator after phase error: %s", stop_exc)
            return ""
        finally:
            try:
                await self._stop_child_aggregator_on_phase_exit(
                    exploration_aggregator, "topic exploration"
                )
            finally:
                self._untrack_child_aggregator(exploration_aggregator)

                # Restore original shared training path
                system_config.shared_training_file = original_shared_path
                shared_training_memory.file_path = original_memory_path
            
                # Clear in-memory data to prevent cross-contamination
                async with shared_training_memory._lock:
                    shared_training_memory.insights.clear()
                    shared_training_memory.submission_count = 0
                    shared_training_memory.last_ragged_submission_count = 0
                logger.info("Exploration: Restored shared_training_memory state")
            
                # Clean up only after the target is reached; interrupted/failed runs
                # must not masquerade as completed candidate exploration.
                if exploration_completed and exploration_db_path.exists():
                    try:
                        exploration_db_path.unlink()
                    except OSError as cleanup_exc:
                        logger.debug("Failed to remove topic exploration database %s: %s", exploration_db_path, cleanup_exc)
    
    # ========================================================================
    # PHASE 1: TOPIC SELECTION
    # ========================================================================
    
    async def _topic_selection_loop(self, candidate_questions: str = "") -> Optional[str]:
        """
        Topic selection with validation. Retries indefinitely with rejection
        feedback until a topic is accepted or stop event is set.
        
        Returns:
            topic_id if successful, None only if stopped
        """
        self._state.current_tier = "tier1_aggregation"
        
        api_client_manager.set_autonomous_phase("topic_selection")
        
        attempt = 0
        # A proposal whose validator reply was unusable is validated again rather
        # than regenerated or recorded as a rejection.
        pending_submission: Optional[TopicSelectionSubmission] = None
        contract_pacer = ContractFailurePacer(self._stop_event.is_set)
        while not self._stop_event.is_set():
            attempt += 1
            logger.info(f"Topic selection attempt {attempt}")

            brainstorms_summary = await autonomous_rag_manager.get_all_brainstorms_summary()
            papers_summary = await autonomous_rag_manager.get_all_papers_summary()

            submission = pending_submission
            pending_submission = None
            if submission is None:
                try:
                    submission = await self._topic_selector.select_topic(
                        user_research_prompt=self._get_effective_user_research_prompt(),
                        brainstorms_summary=brainstorms_summary,
                        papers_summary=papers_summary,
                        candidate_questions=candidate_questions
                    )
                except ModelOutputContractError as exc:
                    await report_model_output_contract_failure(
                        self._topic_selector.role_id,
                        exc,
                        model=self._topic_selector.model_id,
                        outcome="No topic was proposed; topic selection runs again.",
                    )
                    await contract_pacer.after_failure(self._topic_selector.role_id)
                    continue
                contract_pacer.reset()

            if submission is None:
                logger.warning("Failed to generate topic selection")
                await api_client_manager.emit_and_wait_for_retry(
                    {
                        "provider": "unknown",
                        "provider_label": "Autonomous topic selector",
                        "role_id": "autonomous_topic_selector",
                        "retry_attempt": attempt,
                        "retry_after_seconds": 5,
                        "reason": "empty_topic_selection_retry",
                    },
                    role_id="autonomous_topic_selector",
                    should_stop=self._stop_event.is_set,
                )
                continue
            
            try:
                validation = await self._topic_validator.validate(
                    submission=submission,
                    user_research_prompt=self._get_effective_user_research_prompt(),
                    brainstorms_summary=brainstorms_summary,
                    papers_summary=papers_summary
                )
            except ModelOutputContractError as exc:
                await report_model_output_contract_failure(
                    self._topic_validator.role_id,
                    exc,
                    model=self._topic_validator.model_id,
                    outcome=(
                        "The proposed topic was not judged and will be validated again; "
                        "no rejection was recorded."
                    ),
                )
                pending_submission = submission
                await contract_pacer.after_failure(self._topic_validator.role_id)
                continue
            contract_pacer.reset()

            if validation.decision == "accept":
                if self._stop_event.is_set():
                    logger.info("Topic selection cancelled - stop event set after validation")
                    return None
                
                topic_id = await self._execute_topic_selection(submission)
                
                if topic_id:
                    await self._broadcast("topic_selected", {
                        "action": submission.action,
                        "topic_id": topic_id,
                        "topic_prompt": submission.topic_prompt or submission.topic_id
                    })
                    return topic_id
            else:
                await self._topic_selector.handle_rejection(submission, validation.reasoning)
                await research_metadata.increment_stat("topic_selection_rejections")
                await self._broadcast("topic_selection_rejected", {
                    "reasoning": validation.reasoning,
                })
                
                logger.info(f"Topic selection rejected: {validation.reasoning[:100]}...")
        
        return None
    
    def _reset_brainstorm_counters(self, *, acceptance_count: int) -> None:
        """Start the per-brainstorm counters for the topic just selected.

        Nothing may carry over from the previous topic: a leftover rejection
        count made a new brainstorm look like a resume, which kept the previous
        topic's completion-review checkpoint and skipped this topic's reviews.
        A continued topic keeps its accepted submissions, and its reviews stay
        on the same every-interval cadence.
        """
        interval = max(1, int(system_config.autonomous_completion_review_interval))
        self._acceptance_count = acceptance_count
        self._rejection_count = 0
        self._cleanup_removals = 0
        self._consecutive_rejections = 0
        self._exhaustion_signals = 0
        self._last_completion_review_at = (acceptance_count // interval) * interval
        self._brainstorm_hard_limit_triggered = False

    async def _execute_topic_selection(
        self, 
        submission: TopicSelectionSubmission
    ) -> Optional[str]:
        """Execute the topic selection action."""
        # Early return if stopped
        if self._stop_event.is_set():
            logger.info("Topic execution cancelled - stop event set")
            return None
        
        try:
            if submission.action == "new_topic":
                # Create new brainstorm
                topic_id = await research_metadata.generate_topic_id()
                metadata = await brainstorm_memory.create_brainstorm(
                    topic_id=topic_id,
                    topic_prompt=submission.topic_prompt
                )
                await research_metadata.register_brainstorm(metadata)
                
                self._current_topic_id = topic_id
                self._reset_brainstorm_counters(acceptance_count=0)
                
                logger.info(f"Created new brainstorm: {topic_id}")
                return topic_id
                
            elif submission.action == "continue_existing":
                # Continue existing brainstorm
                topic_id = submission.topic_id
                metadata = await brainstorm_memory.get_metadata(topic_id)
                
                if metadata is None:
                    logger.error(f"Brainstorm not found: {topic_id}")
                    return None
                
                # HARD GUARD: Completed brainstorms cannot be re-opened.
                # The spec says continue_existing is for INCOMPLETE brainstorms only.
                # LLMs sometimes ignore the "complete" status in the prompt context.
                if metadata.status == "complete":
                    logger.warning(
                        f"Rejected continue_existing for {topic_id}: brainstorm is already complete "
                        f"({metadata.submission_count} submissions, papers: {metadata.papers_generated}). "
                        f"Forcing re-selection."
                    )
                    await self._broadcast("topic_selection_rejected", {
                        "reasoning": f"Cannot continue brainstorm {topic_id} — it is already marked complete. "
                                     f"Select a new topic or continue an incomplete brainstorm.",
                    })
                    return None
                
                self._current_topic_id = topic_id
                # The 30-cap and review cadence count accepted events, not the
                # post-cleanup database size.
                self._reset_brainstorm_counters(
                    acceptance_count=self._brainstorm_accepted_event_total(metadata)
                )
                
                logger.info(f"Continuing brainstorm: {topic_id}")
                return topic_id
            
            return None
            
        except Exception as e:
            logger.error(f"Error executing topic selection: {e}")
            return None
    
    async def _brainstorm_continuation_decision(self) -> str:
        """
        Decide whether to write another paper from the current brainstorm or move on.
        Uses topic selector model for submission and topic validator for validation.
        
        NO RAG BY DESIGN: This is a strategic decision using only brainstorm SUMMARY
        (not full DB) and prior paper titles/abstracts/outlines from this brainstorm.
        Full brainstorm content is not needed to decide "write another or move on" —
        the summary + completed paper metadata is sufficient context.
        
        Returns:
            "write_another_paper" or "move_on"
        """
        from backend.autonomous.prompts.paper_continuation_prompts import (
            build_continuation_decision_prompt,
            build_continuation_validation_prompt
        )
        from backend.shared.prompt_feedback_budget import fit_prompt_with_feedback

        api_client_manager.set_autonomous_phase("brainstorm_continuation")
        
        await self._broadcast("brainstorm_continuation_started", {
            "topic_id": self._current_topic_id,
            "papers_written": self._brainstorm_paper_count
        })
        
        metadata = await brainstorm_memory.get_metadata(self._current_topic_id)
        topic_prompt = metadata.topic_prompt if metadata else ""
        
        brainstorm_summary = await autonomous_rag_manager.get_brainstorm_summary(
            self._current_topic_id
        )
        
        papers_from_brainstorm = await research_metadata.get_papers_by_brainstorm(
            self._current_topic_id
        )
        papers_context = []
        for p in papers_from_brainstorm:
            paper_id = p.get("paper_id")
            outline_text = ""
            if paper_id:
                outline_path = paper_library.get_outline_path(paper_id)
                if os.path.exists(outline_path):
                    async with aiofiles.open(outline_path, "r", encoding="utf-8") as f:
                        outline_text = await f.read()
            papers_context.append({
                "title": p.get("title", "N/A"),
                "abstract": p.get("abstract", "N/A"),
                "outline": outline_text
            })
        
        attempt = 0
        rejection_history = []
        # A decision whose validator reply was unusable is validated again rather
        # than regenerated or recorded as a rejection.
        pending_decision: Optional[Dict[str, str]] = None
        contract_pacer = ContractFailurePacer(self._stop_event.is_set)

        while not self._stop_event.is_set():
            attempt += 1

            logger.info(f"Brainstorm continuation decision attempt {attempt}")
            
            max_input = rag_config.get_available_input_tokens(
                self._topic_selector.context_window,
                self._topic_selector.max_output_tokens,
            )
            from backend.shared.solution_path.integration import with_budgeted_solver_plan

            def build_prompt(entries):
                prompt = build_continuation_decision_prompt(
                    user_research_prompt=self._get_effective_user_research_prompt(),
                    topic_prompt=topic_prompt,
                    brainstorm_summary=brainstorm_summary,
                    papers_from_brainstorm=papers_context,
                    papers_written_count=self._brainstorm_paper_count,
                    rejection_context="\n\n".join(entries),
                )
                return with_budgeted_solver_plan(
                    prompt, self.solution_path_manager, max_input
                )

            fit = fit_prompt_with_feedback(
                rejection_history,
                build_prompt=build_prompt,
                available_tokens=max_input,
            )
            prompt = fit.prompt
            retained_rejections = fit.retained_entries
            if not fit.fits:
                raise ValueError(
                    "Brainstorm continuation decision prompt exceeds context limit "
                    "with newest rejection feedback retained."
                )
            
            task_id = self._topic_selector.get_current_task_id()

            try:
                if pending_decision is not None:
                    proposed = pending_decision
                    pending_decision = None
                else:
                    self._topic_selector.task_sequence += 1
                    if self._topic_selector.task_tracking_callback:
                        self._topic_selector.task_tracking_callback("started", task_id)
                    proposed = None
                    try:
                        while True:
                            try:
                                response = await api_client_manager.generate_completion(
                                    task_id=task_id,
                                    role_id=CONTINUATION_ROLE_ID,
                                    model=self._topic_selector.model_id,
                                    messages=[{"role": "user", "content": prompt}],
                                    max_tokens=self._topic_selector.max_output_tokens,
                                    _moto_context_shed_pending=len(retained_rejections) > 1,
                                )
                                break
                            except ProviderContextLengthError:
                                if len(retained_rejections) <= 1:
                                    raise
                                retained_rejections = retained_rejections[1:]
                                prompt = build_prompt(retained_rejections)

                        proposed = await parse_with_contract_retry(
                            response_text(response),
                            lambda parsed: _parse_continuation_decision(
                                parsed, role=CONTINUATION_ROLE_ID
                            ),
                            prompt=prompt,
                            task_id=task_id,
                            role_id=CONTINUATION_ROLE_ID,
                            model=self._topic_selector.model_id,
                            context_window=self._topic_selector.context_window,
                            max_output_tokens=self._topic_selector.max_output_tokens,
                            response_noun="continuation decision",
                            response_shape=_CONTINUATION_SHAPE,
                        )
                    except ModelOutputContractError as exc:
                        await report_model_output_contract_failure(
                            CONTINUATION_ROLE_ID,
                            exc,
                            task_id=task_id,
                            model=self._topic_selector.model_id,
                            outcome="No continuation decision was made; the decision is asked again.",
                        )
                    finally:
                        if self._topic_selector.task_tracking_callback:
                            self._topic_selector.task_tracking_callback("completed", task_id)
                    if proposed is None:
                        await contract_pacer.after_failure(CONTINUATION_ROLE_ID)
                        continue
                    contract_pacer.reset()

                decision = proposed["decision"]
                reasoning = proposed["reasoning"]
                try:
                    validation = await self._topic_validator.validate(
                        submission=TopicSelectionSubmission(
                            action="new_topic",
                            topic_prompt=f"[CONTINUATION DECISION: {decision}]",
                            reasoning=reasoning[:200]
                        ),
                        user_research_prompt=self._get_effective_user_research_prompt(),
                        brainstorms_summary=await autonomous_rag_manager.get_all_brainstorms_summary(),
                        papers_summary=await autonomous_rag_manager.get_all_papers_summary(),
                        override_prompt=build_continuation_validation_prompt(
                            user_research_prompt=self._get_effective_user_research_prompt(),
                            topic_prompt=topic_prompt,
                            brainstorm_summary=brainstorm_summary,
                            papers_from_brainstorm=papers_context,
                            papers_written_count=self._brainstorm_paper_count,
                            proposed_decision=proposed
                        )
                    )
                except ModelOutputContractError as exc:
                    await report_model_output_contract_failure(
                        self._topic_validator.role_id,
                        exc,
                        model=self._topic_validator.model_id,
                        outcome=(
                            "The continuation decision was not judged and will be validated "
                            "again; no rejection was recorded."
                        ),
                    )
                    pending_decision = proposed
                    await contract_pacer.after_failure(self._topic_validator.role_id)
                    continue
                contract_pacer.reset()

                if validation.decision == "accept":
                    logger.info(f"Brainstorm continuation decision accepted: {decision}")
                    await self._broadcast("brainstorm_continuation_decided", {
                        "topic_id": self._current_topic_id,
                        "decision": decision,
                        "paper_count": self._brainstorm_paper_count,
                        "reasoning": reasoning[:300]
                    })
                    return decision
                else:
                    rejection_history.append(validation.reasoning)
                    logger.info(f"Continuation decision rejected: {validation.reasoning[:100]}...")
                    
            except FreeModelExhaustedError:
                raise
            except Exception as e:
                if api_client_manager.is_provider_failure(e):
                    raise
                logger.error(f"Error in continuation decision attempt {attempt}: {e}")
                await api_client_manager.emit_and_wait_for_retry(
                    {
                        "provider": "unknown",
                        "provider_label": "Autonomous continuation decision",
                        "role_id": "autonomous_continuation",
                        "retry_attempt": attempt,
                        "retry_after_seconds": 3,
                        "reason": "continuation_decision_retry",
                        "error_summary": str(e),
                    },
                    role_id="autonomous_continuation",
                    should_stop=self._stop_event.is_set,
                    error=e,
                )
        
        return "move_on"
    
    async def _select_references_or_report(self, **kwargs: Any) -> List[str]:
        """Run reference selection; an unusable model reply adds no references.

        A reply that still does not match its JSON contract after one retry is
        reported as operational activity, and work continues with the references
        already selected (none are added). It is never treated as a selection.
        """
        try:
            return await self._reference_selector.select_references(**kwargs)
        except ModelOutputContractError as exc:
            await report_model_output_contract_failure(
                self._reference_selector.role_id,
                exc,
                model=self._reference_selector.model_id,
                outcome=(
                    "No references were added from this selection; work continues with "
                    "the references already selected."
                ),
            )
            return []

    async def _pre_brainstorm_reference_selection(self) -> List[str]:
        """
        Select reference papers BEFORE brainstorming begins.
        
        This is the crucial mechanism that enables compounding knowledge across research cycles.
        By selecting reference papers before brainstorming, submitters can:
        - Build upon promising mathematical frameworks from prior AI-generated papers while independently re-checking their claims
        - Avoid re-exploring territory already covered in depth
        - Identify novel connections between new topics and previously explored results
        - Accelerate convergence on valuable insights by standing on prior work
        
        Returns:
            List of selected paper_ids for the topic-cycle base reference cap
        """
        max_reference_papers = system_config.autonomous_topic_cycle_max_reference_papers

        # Get available papers
        papers_summary = await autonomous_rag_manager.get_all_papers_summary()
        
        if not papers_summary:
            logger.info("No papers available for pre-brainstorm reference selection")
            return []
        
        # Get topic metadata
        metadata = await brainstorm_memory.get_metadata(self._current_topic_id)
        topic_prompt = metadata.topic_prompt if metadata else ""
        
        # For pre-brainstorm selection, we don't have a brainstorm summary yet
        # Use the topic prompt as the main context
        brainstorm_summary = f"[Brainstorm not yet started]\nTopic: {topic_prompt}"
        
        await self._broadcast("reference_selection_started", {
            "topic_id": self._current_topic_id,
            "mode": "pre_brainstorm",
            "already_selected": 0,  # No papers selected yet in pre-brainstorm mode
            "available_papers": len(papers_summary)
        })
        
        # Run reference selection in "initial" mode (before brainstorm)
        selected_ids = await self._select_references_or_report(
            user_research_prompt=self._get_effective_user_research_prompt(),
            topic_prompt=topic_prompt,
            brainstorm_summary=brainstorm_summary,
            available_papers=papers_summary,
            mode="initial",  # Pre-brainstorm mode
            already_selected=[],  # No papers selected yet
            max_total_papers=max_reference_papers,
        )
        
        await self._broadcast("reference_selection_complete", {
            "topic_id": self._current_topic_id,
            "mode": "pre_brainstorm",
            "selected_count": len(selected_ids),
            "newly_added": len(selected_ids),  # For pre_brainstorm, all are new
            "selected_papers": selected_ids
        })
        
        logger.info(f"Pre-brainstorm reference selection: selected {len(selected_ids)} papers")
        return selected_ids

    async def _pre_brainstorm_reference_brainstorm_selection(self) -> List[str]:
        """Select up to three prior brainstorms for proof-only autonomous runs."""
        from backend.shared.utils import count_tokens

        max_reference_brainstorms = system_config.autonomous_topic_cycle_max_reference_papers
        all_brainstorms = await autonomous_rag_manager.get_all_brainstorms_summary()
        available = [
            item for item in all_brainstorms
            if item.get("topic_id") != self._current_topic_id
            and item.get("status") == "complete"
            and int(item.get("submission_count") or 0) > 0
        ]
        if not available:
            logger.info("No completed brainstorms available for proof-only reference selection")
            return []

        metadata = await brainstorm_memory.get_metadata(self._current_topic_id)
        topic_prompt = metadata.topic_prompt if metadata else ""
        max_input_tokens = max(
            1000,
            int((self._submitter_configs[0].context_window if self._submitter_configs else self._writer_context) or 0)
            - int((self._submitter_configs[0].max_output_tokens if self._submitter_configs else self._writer_max_tokens) or 0)
            - 1000,
        )

        def build_prompt(candidates: List[Dict[str, Any]], retry_feedback: str = "") -> str:
            prompt_parts = [
                "Select up to 3 prior brainstorm databases that would be most useful as reference context for the next brainstorm.",
                "Use only brainstorms that directly help the user's goal and current topic. It is valid to select none.",
                "Return strict JSON with fields: selected_brainstorms (array of topic_id strings) and reasoning (string).",
                "\nUSER RESEARCH GOAL:\n" + self._get_effective_user_research_prompt(),
                "\nCURRENT BRAINSTORM TOPIC:\n" + topic_prompt,
            ]
            if retry_feedback:
                prompt_parts.append("\nRETRY FEEDBACK:\n" + retry_feedback)
            prompt_parts.append("\nAVAILABLE COMPLETED BRAINSTORMS:\n")
            for item in candidates:
                prompt_parts.append(
                    f"- topic_id: {item.get('topic_id')}\n"
                    f"  topic: {item.get('topic_prompt')}\n"
                    f"  accepted submissions: {item.get('submission_count', 0)}\n"
                    f"  papers generated: {item.get('papers_generated') or []}\n"
                )
            return "\n".join(prompt_parts)

        prompt_candidates = available[:50]
        prompt = build_prompt(prompt_candidates)
        while count_tokens(prompt) > max_input_tokens and len(prompt_candidates) > 1:
            prompt_candidates = prompt_candidates[: max(1, len(prompt_candidates) // 2)]
            prompt = build_prompt(prompt_candidates)
        reference_task_id = self._reference_selector.get_current_task_id() if self._reference_selector else "agg_sub1_000"
        await api_client_manager.prewarm_assistant_memory_context(
            task_id=reference_task_id,
            role_id="autonomous_reference_selector",
            prompt=prompt,
        )
        if count_tokens(prompt) > max_input_tokens:
            await self._broadcast("brainstorm_reference_selection_failed", {
                "topic_id": self._current_topic_id,
                "reason": "prompt_too_large",
                "available_brainstorms": len(available),
            })
            logger.warning("Brainstorm reference selection prompt exceeds context budget; proceeding without references")
            return []

        await self._broadcast("brainstorm_reference_selection_started", {
            "topic_id": self._current_topic_id,
            "available_brainstorms": len(available),
        })

        selected_ids: List[str] = []
        last_error: Optional[ModelOutputContractError] = None
        reference_model = (
            self._submitter_configs[0].model_id if self._submitter_configs else self._writer_model
        )
        for attempt in range(1, 3):
            task_id = (
                self._reference_selector.get_current_task_id()
                if self._reference_selector else "agg_sub1_000"
            )
            response = await api_client_manager.generate_completion(
                task_id=task_id,
                role_id=_BRAINSTORM_REFERENCE_ROLE_ID,
                model=reference_model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=self._submitter_configs[0].max_output_tokens if self._submitter_configs else self._writer_max_tokens,
            )
            if self._reference_selector:
                self._reference_selector.task_sequence += 1
            try:
                requested, repairs = parse_contract_reply(
                    response_text(response),
                    lambda parsed: _parse_brainstorm_reference_selection(
                        parsed, role=_BRAINSTORM_REFERENCE_ROLE_ID
                    ),
                    role=_BRAINSTORM_REFERENCE_ROLE_ID,
                )
            except ModelOutputContractError as exc:
                last_error = exc
                logger.warning("Brainstorm reference selection attempt %s failed: %s", attempt, exc)
                prompt = build_prompt(prompt_candidates, retry_feedback=f"Previous response was invalid: {exc}")
                continue
            await report_model_output_normalizations(
                _BRAINSTORM_REFERENCE_ROLE_ID,
                repairs,
                task_id=task_id,
                model=reference_model,
            )
            allowed_ids = {str(item.get("topic_id")) for item in available}
            for topic_id in requested:
                if topic_id in allowed_ids and topic_id not in selected_ids:
                    selected_ids.append(topic_id)
                if len(selected_ids) >= max_reference_brainstorms:
                    break
            last_error = None
            break

        if last_error is not None:
            await report_model_output_contract_failure(
                _BRAINSTORM_REFERENCE_ROLE_ID,
                last_error,
                model=reference_model,
                outcome="No reference brainstorms were chosen; the brainstorm starts without them.",
            )
            await self._broadcast("brainstorm_reference_selection_failed", {
                "topic_id": self._current_topic_id,
                "reason": "model_output_contract_failed",
                "error_summary": str(last_error)[:300],
                "available_brainstorms": len(available),
            })

        await self._broadcast("brainstorm_reference_selection_complete", {
            "topic_id": self._current_topic_id,
            "selected_count": len(selected_ids),
            "selected_brainstorms": selected_ids,
        })
        logger.info("Proof-only brainstorm reference selection: selected %s brainstorm(s)", len(selected_ids))
        return selected_ids

    async def _get_reference_brainstorm_contexts(self) -> Dict[str, str]:
        """Return proof-stripped reference brainstorm content for Aggregator direct/RAG context."""
        contexts: Dict[str, str] = {}
        for topic_id in self._current_reference_brainstorms:
            metadata = await brainstorm_memory.get_metadata(topic_id)
            if not metadata or metadata.status != "complete":
                logger.info("Skipping non-complete reference brainstorm %s", topic_id)
                continue
            content = await self._get_brainstorm_model_context(topic_id)
            if not content.strip():
                logger.info("Skipping empty reference brainstorm %s after proof stripping", topic_id)
                continue
            source_name = f"reference_brainstorm_{topic_id}.txt"
            contexts[source_name] = (
                f"REFERENCE BRAINSTORM: {metadata.topic_prompt}\n"
                f"Topic ID: {topic_id}\n\n"
                f"{content}"
            )
        return contexts
    
    async def _get_reference_paper_paths(self) -> List[str]:
        """
        Get file paths for currently selected reference papers.
        Uses session-based paths if session manager is active.
        
        Returns:
            List of file paths to reference paper files
        """
        paths = []
        for paper_id in self._current_reference_papers:
            metadata = await paper_library.get_metadata(paper_id)
            if metadata and metadata.status != "complete":
                logger.info(f"Skipping pruned/non-complete reference paper {paper_id}")
                continue
            # Use paper_library to get session-aware path
            # paper_library handles both legacy flat structure and session-based paths
            paper_path = paper_library._get_paper_path(paper_id)
            if os.path.exists(paper_path):
                paths.append(str(paper_path))
            else:
                logger.warning(f"Reference paper not found: {paper_path}")
        return paths

    async def _get_reference_paper_details(
        self,
        paper_ids: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """
        Get compact metadata summaries for reference papers used in title prompts.
        """
        reference_details: List[Dict[str, Any]] = []

        for paper_id in paper_ids or []:
            metadata = await paper_library.get_metadata(paper_id)
            if not metadata:
                logger.warning(f"Reference paper metadata not found: {paper_id}")
                continue
            if metadata.status != "complete":
                logger.info(f"Skipping non-complete reference paper metadata: {paper_id} ({metadata.status})")
                continue

            reference_title_display = await paper_library.get_reference_title_display(
                paper_id,
                metadata.title,
            )

            reference_details.append({
                "paper_id": paper_id,
                "title": metadata.title,
                "reference_title_display": reference_title_display,
                "abstract": metadata.abstract
            })

        return reference_details
    
    # ========================================================================
    # PHASE 2: BRAINSTORM AGGREGATION
    # ========================================================================
    
    async def _brainstorm_aggregation_loop(self) -> bool:
        """
        Brainstorm aggregation loop.
        Uses actual Part 1 aggregator infrastructure.
        
        Returns:
            True if should write paper, False if should continue
        """
        self._state.current_tier = "tier1_aggregation"
        # Do not let a force request capture the previous topic's stopped child
        # while this topic's metadata is still loading.
        self._brainstorm_aggregator = None
        
        # Set phase for API logging
        api_client_manager.set_autonomous_phase("brainstorm")
        
        # Get brainstorm metadata
        metadata = await brainstorm_memory.get_metadata(self._current_topic_id)
        if metadata is None:
            logger.error(f"Cannot start aggregation: brainstorm {self._current_topic_id} not found")
            return False

        self._brainstorm_hard_limit_triggered = False
        self._last_exhaustion_signals = []
        
        # Initialize per-paper model tracker for this brainstorm/paper cycle
        self._current_paper_tracker = PaperModelTracker(
            user_prompt=self._user_research_prompt,
            paper_title=""  # Will be set later when paper title is selected
        )
        
        self._enable_paper_model_tracking()
        logger.info(f"Per-paper model tracking enabled for brainstorm {self._current_topic_id}")
        
        # Initialize aggregator for this brainstorm
        self._brainstorm_aggregator = AggregatorCoordinator()
        
        # Override shared training memory path to brainstorm-specific
        # Use brainstorm_memory to get correct path (respects session manager)
        brainstorm_db_path = brainstorm_memory._get_database_path(self._current_topic_id)
        if not brainstorm_db_path.exists():
            logger.error(
                f"Cannot start aggregation: brainstorm database not found at {brainstorm_db_path}"
            )
            await self.clear_deleted_brainstorm_reference(
                self._current_topic_id,
                "brainstorm database missing before aggregation start"
            )
            return False
        brainstorm_db_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Temporarily override shared training path
        original_shared_path = system_config.shared_training_file
        system_config.shared_training_file = str(brainstorm_db_path)
        
        # CRITICAL: Also update the shared_training_memory file path
        # since it's a global singleton that was initialized with the original path
        original_memory_path = shared_training_memory.file_path
        shared_training_memory.file_path = brainstorm_db_path
        
        # CRITICAL FIX: Reload insights from the brainstorm-specific file
        # This prevents data loss from overwriting the brainstorm file with insights
        # from the previous file (rag_shared_training.txt)
        await shared_training_memory.reload_insights_from_current_path()
        
        try:
            # Get reference paper paths for brainstorm context
            # This enables compounding knowledge - brainstorm submitters can build on prior papers
            reference_paper_paths = await self._get_reference_paper_paths()
            if reference_paper_paths:
                logger.info(f"Loading {len(reference_paper_paths)} reference papers for brainstorm aggregation")
            reference_brainstorm_contexts = await self._get_reference_brainstorm_contexts()
            if reference_brainstorm_contexts:
                logger.info(
                    "Loading %s proof-stripped reference brainstorms for brainstorm aggregation",
                    len(reference_brainstorm_contexts),
                )

            async def hard_limit_callback(total_acceptances: int) -> None:
                await self._trigger_brainstorm_hard_limit(total_acceptances)

            brainstorm_topic_id = self._current_topic_id

            async def completion_review_guidance() -> Tuple[str, ...]:
                return await autonomous_rejection_logs.get_submitter_completion_guidance(
                    brainstorm_topic_id
                )
            
            # Initialize aggregator with topic prompt
            # CRITICAL: skip_stats_load=True to prevent loading manual aggregator stats
            # CRITICAL: Pass per-submitter configs for multi-submitter support
            # CRITICAL: Pass reference papers as user_files to enable compounding knowledge
            await self._brainstorm_aggregator.initialize(
                user_prompt=await self._get_effective_brainstorm_prompt(metadata.topic_prompt),
                submitter_configs=self._submitter_configs,  # Per-submitter configs (1-10 submitters)
                validator_model=self._validator_model,
                user_files=reference_paper_paths,  # Reference papers for compounding knowledge
                skip_stats_load=True,  # Start fresh for each brainstorm (don't load manual mode stats)
                validator_context_window=self._validator_context,
                validator_max_tokens=self._validator_max_tokens,
                # Pass OpenRouter provider configs for validator
                validator_provider=self._validator_provider,
                validator_openrouter_provider=self._validator_openrouter_provider,
                validator_openrouter_reasoning_effort=self._validator_openrouter_reasoning_effort,
                validator_lm_studio_fallback=self._validator_lm_studio_fallback,
                validator_supercharge_enabled=self._validator_supercharge_enabled,
                validator_supercharge_acceptance_depth=self._validator_supercharge_acceptance_depth,
                validator_temperature=self._validator_temperature,
                validator_max_call_seconds=self._validator_max_call_seconds,
                creativity_emphasis_boost_enabled=self._creativity_emphasis_boost_enabled,
                max_total_acceptances=_BRAINSTORM_ACCEPTANCE_HARD_LIMIT,
                acceptance_count_offset=max(0, self._acceptance_count),
                acceptance_cap_callback=hard_limit_callback,
                allow_trusted_context_files=True,
                trusted_context_texts=reference_brainstorm_contexts,
                proof_database_store=proof_database,
                proof_context_requesting_run_id=(
                    self._run_id or getattr(session_manager, "session_id", "") or ""
                ),
                solution_path_manager=self.solution_path_manager,
                solution_path_acceptance_count_owner=False,
                local_rejection_log_dir=str(brainstorm_memory._base_dir),
                local_rejection_log_template=(
                    f"brainstorm_{brainstorm_memory._safe_topic_id(self._current_topic_id)}"
                    "_submitter_{submitter_id}_rejections.txt"
                ),
                assistant_workflow_mode_override="autonomous",
                completion_review_guidance_provider=completion_review_guidance,
            )
            
            # CRITICAL FIX: Re-ingest existing submissions into RAG after resume
            # When resuming, shared_training_memory has loaded submissions from file
            # but they're not in RAG because we cleared RAG during _reset_rag_state()
            # We need to re-ingest them so submitters can retrieve context
            if len(shared_training_memory.insights) > 0:
                logger.info(f"Re-ingesting {len(shared_training_memory.insights)} existing submissions into RAG...")
                
                # Write current insights to temp file for RAG ingestion
                temp_db_path = brainstorm_db_path.with_suffix('.tmp')
                try:
                    async with aiofiles.open(temp_db_path, 'w', encoding='utf-8') as f:
                        # Extract content from dict (insights are now dicts with metadata)
                        insight_contents = [insight['content'] if isinstance(insight, dict) else insight for insight in shared_training_memory.insights]
                        await f.write('\n\n'.join(insight_contents))
                    
                    # Ingest into RAG with all 4 chunk configs (for cyclic variation)
                    from backend.shared.config import rag_config
                    await rag_manager.add_document(
                        str(temp_db_path),
                        chunk_sizes=rag_config.submitter_chunk_intervals,  # [256, 512, 768, 1024]
                        is_user_file=False  # This is dynamic content (subject to eviction)
                    )
                    logger.info(f"Successfully re-ingested {len(shared_training_memory.insights)} submissions into RAG")
                finally:
                    # Clean up temp file
                    if temp_db_path.exists():
                        temp_db_path.unlink()
            
            # Set WebSocket broadcaster for aggregator events
            if self._broadcast_callback:
                self._brainstorm_aggregator.websocket_broadcaster = self._broadcast
            
            # Check if manual override was triggered during initialization
            # (force_paper_writing() can fire while RAG ingestion is in progress)
            async with self._brainstorm_start_stop_lock:
                if not self._manual_paper_writing_triggered and self._running and not self._stop_event.is_set():
                    await self._brainstorm_aggregator.start()
            if self._manual_paper_writing_triggered:
                logger.info("Manual override detected during initialization - skipping aggregator start")
                proof_status = await self._run_brainstorm_completion_proofs()
                return proof_status == "complete"
            if not self._running or self._stop_event.is_set():
                await self._brainstorm_aggregator.stop()
                return False
            logger.info(f"Aggregator started for brainstorm {self._current_topic_id}")
            
            # Monitor aggregator progress
            # CRITICAL: Start from current aggregator stats (0 for new brainstorm), not metadata
            # The aggregator's total_acceptances starts at 0 since we passed skip_stats_load=True
            status = await self._brainstorm_aggregator.get_status()
            last_acceptances = status.total_acceptances  # Should be 0 for new brainstorm
            last_rejections = status.total_rejections  # Track rejections for stat increments
            
            # Base offset for continue_existing: fresh aggregator counts from 0 but topic
            # already has prior submissions.  The 30-cap must apply to the TOTAL across
            # all rounds, so we track the offset and add it to every aggregator reading.
            resume_acceptance_base = 0
            
            # CRITICAL BUG FIX: Don't reset counters if resuming from workflow state
            # Check if counters were already restored (non-zero means we're resuming)
            is_resuming = self._acceptance_count > 0 or self._rejection_count > 0
            
            if is_resuming:
                # Resuming / continue_existing: The aggregator starts at 0 but the topic
                # already has self._acceptance_count prior acceptances.  We store that as
                # the base so every comparison uses total = base + aggregator_count.
                resume_acceptance_base = self._acceptance_count
                logger.info(f"Resuming brainstorm with {self._acceptance_count} prior acceptances "
                           f"(base offset={resume_acceptance_base}), "
                           f"{self._rejection_count} rejections from workflow state")
                # Reset last_* to 0 so we track the fresh aggregator's output correctly
                last_acceptances = 0
                last_rejections = 0
            else:
                # Fresh brainstorm: Initialize counters from aggregator stats (should be 0)
                self._acceptance_count = last_acceptances
                self._rejection_count = 0  # Reset rejection count for this brainstorm
                self._cleanup_removals = 0  # Reset cleanup removals for this brainstorm
                self._consecutive_rejections = 0
                self._exhaustion_signals = 0
                self._last_completion_review_at = 0  # Reset completion review checkpoint
                logger.info(f"Starting fresh brainstorm with {last_acceptances} acceptances")
            
            # Safety check: if topic already at or past hard cap (e.g. resume of
            # already-complete brainstorm that slipped past the code guard), skip
            # aggregation entirely and go straight to paper writing.
            if self._acceptance_count >= _BRAINSTORM_ACCEPTANCE_HARD_LIMIT:
                logger.info(
                    f"Topic {self._current_topic_id} already at {self._acceptance_count} "
                    f"acceptances (>= {_BRAINSTORM_ACCEPTANCE_HARD_LIMIT} cap). "
                    f"Skipping aggregation, forcing paper writing."
                )
                await self._trigger_brainstorm_hard_limit(self._acceptance_count)
                await self._brainstorm_aggregator.stop()
                proof_status = await self._run_brainstorm_completion_proofs()
                return proof_status == "complete"
            
            while self._running and not self._stop_event.is_set():
                if not await self._current_brainstorm_available_for_aggregation(brainstorm_db_path):
                    await self._brainstorm_aggregator.stop()
                    return False

                async def handle_manual_override() -> bool:
                    logger.info("Manual override detected - transitioning to paper writing")
                    proof_status = await self._run_brainstorm_completion_proofs()
                    return proof_status == "complete"

                # Get current aggregator stats
                status = await self._brainstorm_aggregator.get_status()
                child_fatal_type = getattr(self._brainstorm_aggregator, "fatal_error_type", None)
                if child_fatal_type == LEAN_WORKSPACE_REPAIR_REQUIRED_REASON:
                    self._mark_lean_workspace_repair_stop(
                        getattr(self._brainstorm_aggregator, "fatal_error_payload", None)
                    )
                    self._stop_event.set()
                    return False
                if child_fatal_type == "provider_repair_required":
                    payload = getattr(self._brainstorm_aggregator, "fatal_error_payload", None) or {}
                    self._mark_terminal_stop(
                        reason="provider_repair_required",
                        message=str(payload.get("message") or "Research stopped for provider repair."),
                        payload=payload,
                    )
                    self._stop_event.set()
                    return
                if child_fatal_type == "context_overflow":
                    logger.error(
                        "Brainstorm aggregation stopped for context overflow: %s",
                        getattr(self._brainstorm_aggregator, "fatal_error_message", ""),
                    )
                    self._mark_context_overflow_stop(
                        getattr(self._brainstorm_aggregator, "fatal_error_payload", None)
                    )
                    self._stop_event.set()
                    return False
                if self._manual_paper_writing_triggered:
                    return await handle_manual_override()
                current_acceptances = status.total_acceptances
                current_rejections = status.total_rejections
                current_cleanup_removals = status.removals_executed  # Track actual cleanup/pruning removals

                if not status.is_running:
                    total_acceptances = resume_acceptance_base + current_acceptances
                    cap_reached = bool(
                        getattr(self._brainstorm_aggregator, "_acceptance_cap_reached", False)
                        or self._brainstorm_hard_limit_triggered
                        or (
                            getattr(self._brainstorm_aggregator, "max_total_acceptances", None) is not None
                            and total_acceptances >= getattr(self._brainstorm_aggregator, "max_total_acceptances")
                        )
                    )
                    if cap_reached:
                        self._acceptance_count = max(self._acceptance_count, total_acceptances)
                        if not self._brainstorm_hard_limit_triggered:
                            await self._trigger_brainstorm_hard_limit(self._acceptance_count)
                        proof_status = await self._run_brainstorm_completion_proofs()
                        return proof_status == "complete"

                    logger.warning("Brainstorm aggregator stopped unexpectedly")
                    return False
                
                # Track cleanup removals for status display
                if current_cleanup_removals != self._cleanup_removals:
                    self._cleanup_removals = current_cleanup_removals
                    # Update brainstorm metadata with live count (accounts for prune)
                    await brainstorm_memory.update_metadata(
                        self._current_topic_id,
                        submission_count=status.shared_training_size
                    )
                
                # Track new acceptances/rejections
                if current_acceptances > last_acceptances:
                    new_acceptances = current_acceptances - last_acceptances
                    self._acceptance_count = resume_acceptance_base + current_acceptances
                    self._solution_path_acceptance_count += new_acceptances
                    if self.solution_path_manager is not None:
                        await self.solution_path_manager.set_acceptance_count(
                            self._solution_path_acceptance_count
                        )
                    self._consecutive_rejections = 0
                    last_acceptances = current_acceptances
                    
                    # Increment total submissions accepted stat for acceptance rate calculation
                    await research_metadata.increment_stat("total_submissions_accepted", new_acceptances)
                    
                    # Update brainstorm metadata with the live retained size (accounts
                    # for prune) and the monotonic accepted-event total.
                    await brainstorm_memory.update_metadata(
                        self._current_topic_id,
                        submission_count=status.shared_training_size,
                        total_acceptances=self._acceptance_count,
                    )

                    # NOTE: Don't broadcast here - the aggregator already broadcasts 
                    # individual 'submission_accepted' events with submitter_id per submission
                    
                    # Reset consecutive rejections counter on acceptance
                    self._consecutive_rejections = 0
                    
                    # Save workflow state periodically (every 5 acceptances)
                    if current_acceptances % 5 == 0:
                        await self._save_workflow_state(tier="tier1_aggregation")
                    
                    # Check for hard limit of 30 acceptances (FORCE paper writing, skip completion review)
                    if self._acceptance_count >= _BRAINSTORM_ACCEPTANCE_HARD_LIMIT:
                        await self._trigger_brainstorm_hard_limit(self._acceptance_count)
                        await self._brainstorm_aggregator.stop()
                        proof_status = await self._run_brainstorm_completion_proofs()
                        return proof_status == "complete"
                    
                    # Model-driven completion handoff is only allowed after the
                    # minimum accepted brainstorm size. Manual overrides and the
                    # hard cap are handled separately above/below.
                    handoff_minimum_met = (
                        self._acceptance_count >= _BRAINSTORM_MIN_ACCEPTANCES_BEFORE_HANDOFF
                    )
                    early_trigger = False
                    if handoff_minimum_met:
                        early_trigger = await self._check_early_completion_triggers()
                    
                    # Check for completion review trigger (regular interval OR early trigger)
                    if handoff_minimum_met and (self._should_run_completion_review() or early_trigger):
                        if early_trigger:
                            logger.info("EARLY completion trigger detected - bypassing interval check")
                        
                        write_paper = await self._run_completion_review()
                        if self._manual_paper_writing_triggered:
                            return await handle_manual_override()
                        
                        if write_paper:
                            # Stop aggregator
                            await self._brainstorm_aggregator.stop()
                            proof_status = await self._run_brainstorm_completion_proofs()
                            return proof_status == "complete"

                        if self._brainstorm_hard_limit_triggered:
                            await self._brainstorm_aggregator.stop()
                            proof_status = await self._run_brainstorm_completion_proofs()
                            return proof_status == "complete"
                
                # Check for manual override trigger (before checking stop event)
                if self._manual_paper_writing_triggered:
                    return await handle_manual_override()
                
                # Track consecutive rejections and increment total rejections stat
                if current_rejections > last_rejections:
                    new_rejections = current_rejections - last_rejections
                    self._rejection_count = current_rejections
                    last_rejections = current_rejections
                    self._consecutive_rejections += new_rejections
                    
                    # Increment total submissions rejected stat for acceptance rate calculation
                    await research_metadata.increment_stat("total_submissions_rejected", new_rejections)
                    
                    # NOTE: Don't broadcast here - the aggregator already broadcasts 
                    # individual 'submission_rejected' events with submitter_id per submission
                    
                    # Check for hard limit of 10 consecutive rejections (with minimum 7 acceptances)
                    # This FORCES paper writing, similar to the 30 acceptance hard limit
                    if _brainstorm_rejection_handoff_allowed(
                        self._consecutive_rejections,
                        self._acceptance_count,
                    ):
                        logger.info(f"Hard limit: {self._consecutive_rejections} consecutive rejections with {self._acceptance_count} acceptances. Forcing paper writing.")
                        
                        # Broadcast rejection hard limit event
                        await self._broadcast("brainstorm_rejection_limit_reached", {
                            "topic_id": self._current_topic_id,
                            "consecutive_rejections": self._consecutive_rejections,
                            "acceptance_count": self._acceptance_count,
                            "message": "10 consecutive rejections reached. Forcing paper writing."
                        })
                        
                        # Mark brainstorm complete
                        await brainstorm_memory.mark_complete(self._current_topic_id)
                        await research_metadata.mark_brainstorm_complete(self._current_topic_id)
                        
                        # Stop aggregator
                        await self._brainstorm_aggregator.stop()
                        proof_status = await self._run_brainstorm_completion_proofs()
                        
                        # Force transition to paper writing (skip completion review)
                        return proof_status == "complete"
                
                # Brief pause between checks
                await asyncio.sleep(2)
            
            # Stop aggregator on exit
            await self._brainstorm_aggregator.stop()
            return False
            
        finally:
            try:
                await self._stop_child_aggregator_on_phase_exit(
                    self._brainstorm_aggregator, "brainstorm aggregation"
                )
            finally:
                # Restore original shared training path
                system_config.shared_training_file = original_shared_path
                shared_training_memory.file_path = original_memory_path
            
                # CRITICAL: Clear in-memory data that was loaded from brainstorm database
                # This prevents cross-contamination if Part 1 manual mode starts after autonomous mode
                # Part 1 will re-initialize and reload its own database from the original path
                async with shared_training_memory._lock:
                    shared_training_memory.insights.clear()
                    shared_training_memory.submission_count = 0
                    shared_training_memory.last_ragged_submission_count = 0
                logger.info("Cleared shared_training_memory in-memory data (will reload from file when needed)")
    
    async def _check_early_completion_triggers(self) -> bool:
        """
        Check whether 2+ submitters' newest rejections signal exhaustion.

        One set of signals triggers one early review; the same rejections never
        trigger another. (The consecutive-rejection limit is handled separately.)
        
        Returns:
            True if early trigger detected
        """
        # Check for exhaustion signals in recent rejection logs
        # Parse last 5 rejections from each submitter for exhaustion keywords
        exhaustion_keywords = [
            "cannot identify new high-impact content",
            "brainstorm topic appears thoroughly explored",
            "all major solution avenues have been covered",
            "exhausted",
            "no new insights"
        ]
        
        signals = []
        for submitter in getattr(self._brainstorm_aggregator, "submitters", None) or []:
            rejections = await submitter.local_memory.get_rejection_entries()
            if not rejections:
                continue
            newest = rejections[-1]
            reasoning = str(newest.get("validator_summary") or "").lower()
            if any(keyword in reasoning for keyword in exhaustion_keywords):
                signals.append((
                    submitter.submitter_id,
                    reasoning,
                    str(newest.get("submission_preview") or ""),
                ))
                logger.info(f"Submitter {submitter.submitter_id} signaled exhaustion")

        if len(signals) < 2 or all(signal in self._last_exhaustion_signals for signal in signals):
            return False
        self._last_exhaustion_signals = signals
        logger.info(f"Early completion trigger: {len(signals)} submitters signaled exhaustion")
        return True
    
    async def force_paper_writing(self) -> bool:
        """
        Manual override to force transition to paper writing.
        User acts as special submitter reviewer and decides brainstorm is ready.
        
        Returns:
            True if transition successful, False otherwise
        """
        try:
            # Validate state
            if not self._running or self._state.current_tier != "tier1_aggregation":
                logger.error("Cannot force paper writing: invalid state")
                return False
            
            if not self._current_topic_id:
                logger.error("Cannot force paper writing: no active brainstorm")
                return False
            
            if not self._brainstorm_aggregator:
                logger.error("Cannot force paper writing: no aggregator running")
                return False
            
            logger.info(f"MANUAL OVERRIDE: Forcing paper writing for brainstorm {self._current_topic_id}")
            
            # Publish ownership before any await: stop() exposes is_running=False
            # before it finishes draining tasks and clearing the shared queue.
            if self._manual_paper_writing_triggered:
                return await asyncio.shield(self._manual_paper_writing_task)
            self._manual_paper_writing_triggered = True
            self._manual_paper_writing_task = asyncio.create_task(
                self._prepare_manual_paper_handoff(
                    self._brainstorm_aggregator, self._current_topic_id
                )
            )
            return await asyncio.shield(self._manual_paper_writing_task)
            
        except Exception as e:
            logger.error(f"Error forcing paper writing: {e}")
            return False
    
    async def _prepare_manual_paper_handoff(self, aggregator, topic_id: str) -> bool:
        """Drain the captured child before publishing the durable proof handoff."""
        try:
            async with self._brainstorm_start_stop_lock:
                await aggregator.stop()
            if (
                not self._running or self._stop_event.is_set()
                or self._brainstorm_aggregator is not aggregator
                or self._current_topic_id != topic_id
            ):
                return False
            await brainstorm_memory.mark_complete(topic_id)
            await research_metadata.mark_brainstorm_complete(topic_id)
            if not self._running or self._stop_event.is_set():
                return False
            self._state.current_tier = "tier2_paper_writing"
            await self._save_workflow_state(
                tier="tier2_paper_writing", phase="brainstorm_proof_verification"
            )
            await self._broadcast("manual_paper_writing_triggered", {
                "topic_id": topic_id,
                "submission_count": self._acceptance_count,
            })
            return True
        except Exception:
            logger.exception("Failed to prepare manual paper-writing handoff")
            return False

    async def _finish_forced_tier3_repair_stop(self) -> None:
        """End a forced Tier 3 run that a child stopped for repair.

        The child already recorded why; this saves the resumable state and
        announces the stop, as the research loop does for its own children.
        """
        await self._save_workflow_state(tier="tier3_final_answer")
        self._running = False
        self._state.is_running = False
        token_tracker.stop_timer()
        await self._broadcast_stopped_once()
        self._notify_top_level_terminal()

    async def force_tier3_final_answer(self, mode: str = "complete_current") -> dict:
        """
        Force transition to Tier 3 final answer generation.
        
        Args:
            mode: Either "complete_current" or "skip_incomplete"
                - complete_current: Finish current brainstorm->paper cycle first
                - skip_incomplete: Skip incomplete work, use completed papers only
        
        Returns:
            Dict with:
                - success: True if Tier 3 was initiated/ran successfully
                - result: "initiated" | "no_answer_known" | "complete" | "error"
                - message: Human-readable description
        """
        try:
            # Validate state
            if not self._running:
                logger.error("Cannot force Tier 3: autonomous research not running")
                return {"success": False, "result": "error", "message": "Autonomous research not running"}
            
            if self._state.current_tier == "tier3_final_answer":
                logger.error("Cannot force Tier 3: already in Tier 3")
                return {"success": False, "result": "error", "message": "Already in Tier 3"}
            
            # Check we have at least one completed paper
            all_papers = await paper_library.get_all_papers()
            if len(all_papers) == 0:
                logger.error("Cannot force Tier 3: no completed papers")
                return {"success": False, "result": "error", "message": "No completed papers"}
            
            logger.info(f"MANUAL OVERRIDE: Forcing Tier 3 with mode={mode}, current_tier={self._state.current_tier}")
            
            # Broadcast force event
            await self._broadcast("tier3_forced", {
                "mode": mode,
                "current_tier": self._state.current_tier,
                "completed_papers": len(all_papers)
            })
            
            if mode == "complete_current":
                # Complete current work first, then trigger Tier 3
                if self._state.current_tier == "tier1_aggregation":
                    # Force paper writing, then Tier 3 will be triggered after paper completes
                    logger.info("Force Tier 3 (complete_current): Forcing paper writing first")
                    
                    # Set flag to trigger Tier 3 after paper is done. It is set before
                    # the handoff so the research loop cannot pass its check first.
                    already_armed = self._force_tier3_after_paper
                    self._force_tier3_after_paper = True
                    
                    # Trigger paper writing
                    paper_result = await self.force_paper_writing()
                    if paper_result:
                        return {"success": True, "result": "initiated", "message": "Tier 3 will start after paper writing completes"}
                    else:
                        self._force_tier3_after_paper = already_armed
                        return {"success": False, "result": "error", "message": "Failed to initiate paper writing"}
                    
                elif self._state.current_tier == "tier2_paper_writing":
                    # Set flag to trigger Tier 3 after current paper completes
                    logger.info("Force Tier 3 (complete_current): Will trigger after current paper")
                    self._force_tier3_after_paper = True
                    return {"success": True, "result": "initiated", "message": "Tier 3 will start after current paper completes"}
                    
            elif mode == "skip_incomplete":
                # Skip incomplete work, go directly to Tier 3
                logger.info("Force Tier 3 (skip_incomplete): Stopping current work and triggering Tier 3")
                
                # CRITICAL: Stop the main loop FIRST - this prevents race conditions
                # where the main loop continues creating new brainstorms while Tier 3 runs
                self._running = False
                self._stop_event.set()
                self._ownership_handoff_active = True
                logger.info("Force Tier 3: Main loop stopped")
                
                # Stop current aggregator if it exists (don't check tier - state is unreliable)
                await self._stop_active_child_aggregators("forced Tier 3")

                if self._brainstorm_aggregator:
                    try:
                        if await self._await_parent_phase_shutdown(
                            "brainstorm aggregator shutdown for forced Tier 3",
                            self._brainstorm_aggregator.stop(),
                        ):
                            logger.info("Aggregator stopped for forced Tier 3")
                    except Exception as e:
                        logger.warning(f"Error stopping aggregator: {e}")
                    
                    # Mark current brainstorm as complete if we have one
                    if self._current_topic_id:
                        try:
                            await brainstorm_memory.mark_complete(self._current_topic_id)
                            logger.info(f"Marked brainstorm {self._current_topic_id} as complete (forced Tier 3)")
                        except Exception as e:
                            logger.warning(f"Error marking brainstorm complete: {e}")
                
                # Stop compiler if it exists (don't check tier - state is unreliable)
                if self._paper_compiler:
                    try:
                        if await self._await_parent_phase_shutdown(
                            "paper compiler shutdown for forced Tier 3",
                            self._paper_compiler.stop(),
                        ):
                            logger.info("Compiler stopped for forced Tier 3")
                    except Exception as e:
                        logger.warning(f"Error stopping compiler: {e}")
                
                # CRITICAL: Wait for the old main loop to actually exit before
                # resetting flags for Tier 3. Otherwise a child branch can see the
                # cleared stop flag and continue under the parent final phase.
                current_task = asyncio.current_task()
                main_task = self._main_task
                if main_task and main_task is not current_task and not main_task.done():
                    try:
                        await asyncio.wait_for(
                            asyncio.shield(main_task),
                            timeout=_PARENT_PHASE_SHUTDOWN_TIMEOUT_SECONDS,
                        )
                        logger.info("Force Tier 3: Main loop exited cleanly")
                    except asyncio.TimeoutError:
                        logger.warning("Force Tier 3: Main loop did not exit in time; cancelling it")
                        main_task.cancel()
                        await asyncio.gather(main_task, return_exceptions=True)
                else:
                    await asyncio.sleep(0)
                
                # CRITICAL: Reset flags for Tier 3 execution
                # Now that the main loop has exited, we can reset flags for Tier 3's internal loops
                # (chapter writing, paper compilation monitoring)
                self._running = True
                self._stop_event.clear()
                # The interrupted loop announced its own stop; a later stop of
                # this run is a new one and must be announced and saved too.
                self._stop_broadcast_sent = False
                self._tier3_forced = True
                logger.info("Force Tier 3: Flags reset for Tier 3 execution")
                
                # Run Tier 3 as the tracked main task so Stop can cancel it,
                # Start cannot overlap it, and Clear sees it as active. The
                # request still waits for the outcome.
                logger.info("Force Tier 3: Starting Tier 3 workflow as the tracked main task")
                tier3_task = asyncio.create_task(
                    self._tier3_final_answer_workflow(),
                    name="autonomous-forced-tier3",
                )
                self._main_task = tier3_task
                tier3_task.add_done_callback(self._on_main_task_done)
                try:
                    result = await asyncio.shield(tier3_task)
                except asyncio.CancelledError:
                    if not tier3_task.cancelled():
                        # The HTTP request was cancelled; the tracked run continues.
                        raise
                    # Stop cancelled the forced run; stop() already reset the flags.
                    self._ownership_handoff_active = False
                    logger.info("Force Tier 3: Tier 3 workflow was stopped before completion")
                    return {
                        "success": False,
                        "result": "stopped",
                        "message": "Tier 3 was stopped before a final answer was produced",
                    }
                except Exception as e:
                    if not self._tier3_error_must_propagate(e):
                        raise
                    # The research loop owns provider recovery: it continues this
                    # Tier 3 step, waits out an outage that persists, or stops for repair.
                    logger.warning("Force Tier 3: interrupted (%s); continuing under the research loop", e)
                    await self._save_workflow_state(tier="tier3_final_answer")
                    resume_state = await self._resume_point_after_provider_pause()
                    if self._stop_event.is_set():
                        self._ownership_handoff_active = False
                        return {
                            "success": False,
                            "result": "stopped",
                            "message": "Tier 3 was stopped before a final answer was produced",
                        }
                    self._main_task = asyncio.create_task(
                        self._resume_research_loop_after_tier3(resume_state)
                    )
                    self._main_task.add_done_callback(self._on_main_task_done)
                    self._ownership_handoff_active = False
                    return {
                        "success": True,
                        "result": "initiated",
                        "message": (
                            "Tier 3 was interrupted by a provider or setup problem and continues "
                            "from its saved step. Live Activity shows any wait or repair needed."
                        ),
                    }
                
                if not result and self._stop_event.is_set():
                    # A user Stop, or a child that needs a repair, ended the run.
                    # Tier 3 keeps its state, so the next Start continues it.
                    self._ownership_handoff_active = False
                    if self._running:
                        await self._finish_forced_tier3_repair_stop()
                    return {
                        "success": False,
                        "result": "stopped",
                        "message": "Tier 3 was stopped before a final answer was produced",
                    }
                self._tier3_forced = False

                # Handle Tier 3 result
                if result:
                    # Tier 3 completed successfully with a final answer
                    # Reset flags to stopped state - research is complete
                    self._running = False
                    self._stop_event.set()
                    self._ownership_handoff_active = False
                    self._notify_top_level_terminal()
                    logger.info("Force Tier 3: Flags reset to stopped state after successful completion")
                    
                    try:
                        await research_metadata.clear_workflow_state()
                        logger.info("Force Tier 3: Workflow state cleared after successful completion")
                    except Exception as e:
                        logger.warning(f"Failed to clear workflow state after forced Tier 3: {e}")
                    
                    # Broadcast completion event for forced Tier 3
                    await self._broadcast("tier3_complete", {
                        "format": final_answer_memory.get_state().answer_format or "unknown",
                        "forced": True
                    })
                    return {"success": True, "result": "complete", "message": "Tier 3 completed with final answer generated"}
                else:
                    # Tier 3 ran successfully but determined no_answer_known
                    # This is a VALID outcome - it means more research is needed
                    # Per spec: "returns to normal research" when no_answer_known
                    logger.info("Force Tier 3: Tier 3 completed but determined more research is needed (no_answer_known)")
                    logger.info("Force Tier 3: Restarting main research loop to generate more papers")
                    
                    # Flags are already in running state (set at lines 1737-1738)
                    # Create a tracked background task to resume the main research loop.
                    self._main_task = asyncio.create_task(self._resume_research_loop_after_tier3())
                    self._main_task.add_done_callback(self._on_main_task_done)
                    self._ownership_handoff_active = False
                    
                    return {
                        "success": True, 
                        "result": "no_answer_known", 
                        "message": "Tier 3 ran successfully but determined more research is needed. Resuming autonomous research to generate more papers."
                    }
            
            return {"success": False, "result": "error", "message": "Invalid mode or state"}
            
        except Exception as e:
            self._ownership_handoff_active = False
            if not self.is_active:
                self._notify_top_level_terminal()
            logger.error(f"Error forcing Tier 3: {e}", exc_info=True)
            return {"success": False, "result": "error", "message": "An internal error occurred during Tier 3 processing"}
    
    def _should_run_completion_review(self) -> bool:
        """Check if completion review should run.
        
        Uses threshold-based check instead of exact modulo to prevent skipping
        when multiple acceptances land between polling cycles (2s interval).
        With parallel submitters, acceptance count can jump e.g. 9→12, skipping
        the exact modulo-10 alignment entirely.
        """
        interval = system_config.autonomous_completion_review_interval
        if self._acceptance_count <= 0:
            return False
        return (self._acceptance_count - self._last_completion_review_at) >= interval
    
    async def _run_completion_review(self) -> bool:
        """
        Run completion review with self-validation.
        
        Returns:
            True if should write paper, False if should continue
        """
        # Record checkpoint so threshold-based trigger doesn't re-fire until next interval
        self._last_completion_review_at = self._acceptance_count
        
        logger.info(f"Running completion review at {self._acceptance_count} acceptances")
        
        await self._broadcast("completion_review_started", {
            "topic_id": self._current_topic_id,
            "submission_count": self._acceptance_count
        })
        
        await research_metadata.increment_stat("completion_reviews_run")
        
        # Get brainstorm content
        metadata = await brainstorm_memory.get_metadata(self._current_topic_id)
        if metadata is None:
            logger.error("Cannot run completion review: brainstorm not found")
            return False
        
        brainstorm_content = await self._get_brainstorm_model_context(
            self._current_topic_id,
        )
        
        # Run completion review with self-validation
        result, is_validated = await self._completion_reviewer.review_completion(
            user_research_prompt=self._get_effective_user_research_prompt(),
            topic_id=self._current_topic_id,
            topic_prompt=metadata.topic_prompt,
            brainstorm_database=brainstorm_content,
            submission_count=self._acceptance_count
        )
        
        if result is None:
            logger.error("Completion review failed")
            return False
        
        await self._broadcast("completion_review_result", {
            "topic_id": self._current_topic_id,
            "decision": result.decision,
            "reasoning": result.reasoning[:500]
        })
        
        if result.decision == "write_paper":
            logger.info("Completion review: WRITE PAPER")
            
            # Mark brainstorm complete
            await brainstorm_memory.mark_complete(self._current_topic_id)
            await research_metadata.mark_brainstorm_complete(self._current_topic_id)
            
            return True
        else:
            logger.info("Completion review: CONTINUE BRAINSTORM")
            return False
    
    # ========================================================================
    # PHASE 3: PAPER COMPILATION
    # ========================================================================
    
    async def _paper_compilation_workflow(
        self,
        skip_reference_selection: bool = False,
        emit_resume_event: bool = False
    ) -> bool:
        """
        Complete paper compilation workflow.
        Order: Reference selection -> Title -> Body -> Conclusion -> Intro -> Abstract
        
        Supports RESUME: If self._current_paper_id is already set, skips title/reference
        selection and continues paper compilation where it left off.
        
        Args:
            skip_reference_selection: If True, skip reference selection (for paper 2/3 
                from same brainstorm - reuses existing references).
            emit_resume_event: If True, broadcast `paper_writing_resumed` for a true
                interrupted-workflow resume. Automatic in-process retries should keep
                retrying silently and must not be mislabeled as resumed.
        
        Returns:
            True if paper was successfully compiled, False otherwise.
        """
        self._state.current_tier = "tier2_paper_writing"
        
        # Set phase for API logging
        api_client_manager.set_autonomous_phase("paper_compilation")
        
        logger.info(f"Starting paper compilation for brainstorm {self._current_topic_id}")

        if not await self._current_brainstorm_available_for_paper():
            logger.info("Paper compilation skipped because the source brainstorm is unavailable")
            return False
        
        # Check if we're resuming an in-progress paper
        # This flag tracks whether we're resuming (for passing to _compile_paper)
        is_resuming_paper = False
        
        if self._current_paper_id:
            # RESUME MODE: Skip title/reference selection, continue with existing paper
            paper_id = self._current_paper_id
            is_resuming_paper = True
            
            # Prefer the in-memory/workflow-state title for retries of unsaved papers.
            paper_metadata = await research_metadata.get_paper_entry(paper_id)
            if self._current_paper_title:
                paper_title = self._current_paper_title
            elif paper_metadata:
                paper_title = paper_metadata.get("title", f"Paper {paper_id}")
                self._current_paper_title = paper_title
            else:
                # Fallback - try to get title from compiler outline
                from backend.compiler.memory.outline_memory import outline_memory as compiler_outline_memory
                outline = await compiler_outline_memory.get_outline()
                if outline and outline.strip():
                    # Use first line as title or generate default
                    paper_title = f"Paper {paper_id}"
                    self._current_paper_title = paper_title
                else:
                    paper_title = f"Paper {paper_id}"
                    self._current_paper_title = paper_title
            
            # Use already-selected reference papers
            reference_paper_ids = self._current_reference_papers
            
            logger.info(f"RESUME: Continuing paper {paper_id} compilation (title: {paper_title[:50]}...)")
            
            if emit_resume_event:
                await self._broadcast("paper_writing_resumed", {
                    "paper_id": paper_id,
                    "title": paper_title,
                    "source_brainstorm_id": self._current_topic_id
                })
        else:
            # FRESH START: Run full title/reference selection workflow
            # Step 1: Reference selection (if papers exist) - skip for continuation papers
            if skip_reference_selection:
                reference_paper_ids = self._current_reference_papers
                logger.info(f"Skipping reference selection (continuation paper), using {len(reference_paper_ids)} existing references")
            else:
                reference_paper_ids = await self._reference_selection_workflow()
            
            if self._stop_event.is_set():
                return False
            
            # Step 2: Paper title exploration (collect 5 candidate titles)
            metadata = await brainstorm_memory.get_metadata(self._current_topic_id)
            topic_prompt = metadata.topic_prompt if metadata else ""
            brainstorm_summary = await autonomous_rag_manager.get_brainstorm_summary(
                self._current_topic_id
            )
            existing_papers = await research_metadata.get_papers_by_brainstorm(
                self._current_topic_id
            )
            reference_details = await self._get_reference_paper_details(reference_paper_ids)
            
            candidate_titles = await self._paper_title_exploration_phase(
                topic_prompt=topic_prompt,
                brainstorm_summary=brainstorm_summary,
                existing_papers=existing_papers,
                reference_papers=reference_details
            )
            
            if self._stop_event.is_set():
                return False

            if not candidate_titles.strip():
                logger.warning("Paper title exploration produced no validated candidates; retrying title exploration")
                return False
            
            # Step 3: Final title selection (informed by candidate titles)
            paper_title = await self._paper_title_selection(
                candidate_titles=candidate_titles,
                reference_papers=reference_details
            )
            
            if paper_title is None:
                logger.error("Paper title selection failed")
                return False
            
            if self._stop_event.is_set():
                return False
            
            # Generate paper ID
            paper_id = await research_metadata.generate_paper_id()
            self._current_paper_id = paper_id
            self._current_paper_title = paper_title
            
            # Update paper tracker with title
            if self._current_paper_tracker:
                self._current_paper_tracker.paper_title = paper_title
            
            await self._broadcast("paper_writing_started", {
                "paper_id": paper_id,
                "title": paper_title,
                "source_brainstorm_id": self._current_topic_id
            })
        
        # Save workflow state with paper details
        await self._save_workflow_state(
            tier="tier2_paper_writing",
            phase=(self._resume_paper_phase or "body") if is_resuming_paper else "outline"
        )
        
        # Step 3: Paper compilation (using Part 2 compiler infrastructure)
        # Pass is_resume flag and phase to preserve existing paper content when resuming
        paper_content = await self._compile_paper(
            paper_id=paper_id,
            paper_title=paper_title,
            reference_paper_ids=reference_paper_ids,
            is_resume=is_resuming_paper,
            resume_phase=self._resume_paper_phase if is_resuming_paper else None
        )
        
        if paper_content is None:
            logger.error("Paper compilation failed")
            if self._brainstorm_missing_during_paper:
                logger.info("Not preserving failed paper state because the source brainstorm was deleted")
                return False
            await self._preserve_failed_paper_state(paper_id, paper_title)
            return False

        # Clear resume state after a successful compilation attempt.
        self._resume_paper_phase = None
        
        # Get final outline
        from backend.compiler.memory.outline_memory import outline_memory as compiler_outline_memory
        final_outline = await compiler_outline_memory.get_outline()
        
        # Step 4: Save completed paper
        await self._handle_paper_completion(
            paper_id=paper_id,
            title=paper_title,
            content=paper_content,
            outline=final_outline or "[Outline not available]",
            reference_paper_ids=reference_paper_ids + self._current_brainstorm_paper_ids
        )
        
        return True
    
    async def _reference_selection_workflow(self) -> List[str]:
        """
        Run additional reference paper selection workflow before paper writing.
        
        This allows the AI to select ADDITIONAL references discovered to be relevant
        during brainstorming, while staying within the topic-cycle base reference cap.
        
        The papers already selected during pre-brainstorm reference selection are
        preserved and shown as "ALREADY SELECTED" to the AI.
        
        Returns:
            Combined list of all selected paper_ids for this topic cycle
        """
        max_reference_papers = system_config.autonomous_topic_cycle_max_reference_papers

        # Start with papers already selected during pre-brainstorm
        already_selected = self._current_reference_papers.copy()
        
        # Check how many more we can select
        remaining_slots = max_reference_papers - len(already_selected)
        if remaining_slots <= 0:
            logger.info(
                f"Already have {len(already_selected)} reference papers "
                f"(max {max_reference_papers}), skipping additional selection"
            )
            return already_selected
        
        # Get available papers
        papers_summary = await autonomous_rag_manager.get_all_papers_summary()
        
        if not papers_summary:
            logger.info("No papers available for additional reference selection")
            return already_selected
        
        # Filter out already selected papers from available list
        available_for_selection = [
            p for p in papers_summary 
            if p.get("paper_id") not in already_selected
        ]
        already_selected_details = [
            p for p in papers_summary
            if p.get("paper_id") in already_selected
        ]
        
        if not available_for_selection:
            logger.info("All available papers already selected, skipping additional selection")
            return already_selected
        
        # Get brainstorm summary
        brainstorm_summary = await autonomous_rag_manager.get_brainstorm_summary(
            self._current_topic_id
        )
        
        metadata = await brainstorm_memory.get_metadata(self._current_topic_id)
        topic_prompt = metadata.topic_prompt if metadata else ""
        
        await self._broadcast("reference_selection_started", {
            "topic_id": self._current_topic_id,
            "mode": "additional",
            "already_selected": len(already_selected),
            "available_papers": len(available_for_selection)
        })
        
        # Run reference selection in "additional" mode
        additional_ids = await self._select_references_or_report(
            user_research_prompt=self._get_effective_user_research_prompt(),
            topic_prompt=topic_prompt,
            brainstorm_summary=brainstorm_summary,
            available_papers=available_for_selection,
            mode="additional",  # Additional selection mode
            already_selected=already_selected,  # Papers already selected
            already_selected_papers=already_selected_details,
            max_total_papers=max_reference_papers,
        )
        
        # Combine with already selected (respecting the topic-cycle cap)
        combined = already_selected + additional_ids
        if len(combined) > max_reference_papers:
            logger.warning(
                f"Combined references ({len(combined)}) exceeds limit, "
                f"truncating to {max_reference_papers}"
            )
            combined = combined[:max_reference_papers]
        
        # Update current reference papers
        self._current_reference_papers = combined
        
        await self._broadcast("reference_selection_complete", {
            "topic_id": self._current_topic_id,
            "mode": "additional",
            "selected_count": len(combined),  # Total count after adding new papers
            "newly_added": len(additional_ids),
            "selected_papers": combined
        })
        
        logger.info(f"Additional reference selection: {len(additional_ids)} new + {len(already_selected)} existing = {len(combined)} total")
        return combined
    
    async def _paper_title_selection(
        self,
        candidate_titles: str = "",
        reference_papers: Optional[List[Dict[str, Any]]] = None
    ) -> Optional[str]:
        """Select paper title, optionally informed by candidate titles and references."""
        metadata = await brainstorm_memory.get_metadata(self._current_topic_id)
        if metadata is None:
            return None

        if reference_papers is None and self._current_reference_papers:
            reference_papers = await self._get_reference_paper_details(self._current_reference_papers)
        
        # Get brainstorm summary
        brainstorm_summary = await autonomous_rag_manager.get_brainstorm_summary(
            self._current_topic_id
        )
        
        # Get existing papers from this brainstorm
        existing_papers = await research_metadata.get_papers_by_brainstorm(
            self._current_topic_id
        )
        
        # Select title (pass stop_event so user stop is honoured mid-loop)
        title = await self._title_selector.select_title(
            user_research_prompt=self._get_effective_user_research_prompt(),
            topic_prompt=metadata.topic_prompt,
            brainstorm_summary=brainstorm_summary,
            existing_papers_from_brainstorm=existing_papers,
            reference_papers=reference_papers,
            candidate_titles=candidate_titles,
            stop_event=self._stop_event
        )
        
        return title
    
    async def _paper_title_exploration_phase(
        self,
        topic_prompt: str = "",
        brainstorm_summary: str = "",
        existing_papers: list = None,
        reference_papers: list = None
    ) -> str:
        """
        Paper title exploration phase using the full Part 1 aggregator infrastructure.
        Collects 5 validated candidate titles before final title selection.
        Mirrors _topic_exploration_phase() structure exactly.

        Args:
            topic_prompt: Brainstorm topic, Tier 3 context, or chapter brief.
            brainstorm_summary: Summary of the source material the paper will draw from.
            existing_papers: Completed papers that new title must not duplicate.
            reference_papers: Reference papers informing this paper.

        Returns:
            Formatted candidate titles string for injection into the final title selection prompt.
        """
        api_client_manager.set_autonomous_phase("paper_title_exploration")
        await self._save_workflow_state(
            tier=self._state.current_tier or "tier2_paper_writing",
            phase="paper_title_exploration",
        )
        
        TARGET_CANDIDATES = 5
        
        # Build the exploration user prompt for the aggregator
        from backend.autonomous.prompts.paper_title_exploration_prompts import build_title_exploration_user_prompt
        
        exploration_prompt = build_title_exploration_user_prompt(
            user_research_prompt=self._get_effective_user_research_prompt(),
            topic_prompt=topic_prompt,
            brainstorm_summary=brainstorm_summary,
            existing_papers_from_brainstorm=existing_papers or [],
            reference_papers=reference_papers
        )
        
        # Create a temp title candidates database file in the brainstorms directory
        topic_suffix = self._current_topic_id or "tier3"
        title_db_path = brainstorm_memory._base_dir / f"title_candidates_{topic_suffix}.txt"
        title_db_path.parent.mkdir(parents=True, exist_ok=True)
        
        # CRASH-RESUME: Preserve any prior validated candidates.
        # If a previous run was interrupted mid-exploration, the finally-block cleanup
        # never ran, so the file still contains accepted candidates. We reuse them and
        # only top up to TARGET_CANDIDATES instead of restarting from zero.
        # Override shared training memory path BEFORE counting so the reload reads this file.
        original_shared_path = system_config.shared_training_file
        system_config.shared_training_file = str(title_db_path)
        original_memory_path = shared_training_memory.file_path
        shared_training_memory.file_path = title_db_path
        await shared_training_memory.reload_insights_from_current_path()
        
        resumed_count = len(shared_training_memory.insights)
        if resumed_count > 0:
            logger.info(
                f"TitleExploration: Resuming with {resumed_count} previously-accepted "
                f"candidate(s) from {title_db_path.name}"
            )
        
        await self._broadcast("paper_title_exploration_started", {
            "target": TARGET_CANDIDATES,
            "resumed_count": resumed_count
        })
        
        logger.info(
            f"Starting paper title exploration phase (target: {TARGET_CANDIDATES} candidates, "
            f"resumed: {resumed_count})"
        )
        
        exploration_aggregator = None
        exploration_completed = False
        
        try:
            # Short-circuit: if we already have enough candidates from a prior run,
            # skip the aggregator entirely and proceed directly to reading them.
            if resumed_count >= TARGET_CANDIDATES:
                logger.info(
                    f"TitleExploration: Already have {resumed_count} candidates from "
                    f"prior run (>= target {TARGET_CANDIDATES}); skipping aggregator."
                )
                last_acceptances = resumed_count
                last_rejections = 0
            else:
                exploration_aggregator = AggregatorCoordinator()
                self._track_child_aggregator(exploration_aggregator)
                
                await exploration_aggregator.initialize(
                    user_prompt=exploration_prompt,
                    submitter_configs=self._submitter_configs,
                    validator_model=self._validator_model,
                    user_files=[],
                    skip_stats_load=True,
                    validator_context_window=self._validator_context,
                    validator_max_tokens=self._validator_max_tokens,
                    validator_provider=self._validator_provider,
                    validator_openrouter_provider=self._validator_openrouter_provider,
                    validator_openrouter_reasoning_effort=self._validator_openrouter_reasoning_effort,
                    validator_lm_studio_fallback=self._validator_lm_studio_fallback,
                    validator_supercharge_enabled=self._validator_supercharge_enabled,
                    validator_supercharge_acceptance_depth=self._validator_supercharge_acceptance_depth,
                    validator_temperature=self._validator_temperature,
                    validator_max_call_seconds=self._validator_max_call_seconds,
                    creativity_emphasis_boost_enabled=self._creativity_emphasis_boost_enabled,
                    enable_cleanup_review=False,
                    # Candidate questions and titles need no calculations.
                    enable_wolfram_tool=False,
                    proof_database_store=proof_database,
                    proof_context_requesting_run_id=(
                        self._run_id or getattr(session_manager, "session_id", "") or ""
                    ),
                    solution_path_manager=self.solution_path_manager,
                    solution_path_acceptance_count_owner=False,
                    local_rejection_log_dir=str(brainstorm_memory._base_dir),
                    local_rejection_log_template=(
                        f"title_candidates_{re.sub(r'[^A-Za-z0-9_-]+', '_', topic_suffix)}"
                        "_submitter_{submitter_id}_rejections.txt"
                    ),
                    reset_local_rejection_logs_on_start=True,
                    assistant_workflow_mode_override="autonomous",
                )
                
                if self._broadcast_callback:
                    exploration_aggregator.websocket_broadcaster = self._broadcast
                
                await exploration_aggregator.start()
                logger.info("Title exploration aggregator started with parallel submitters")
                
                # Aggregator starts at 0 acceptances even though the file may already
                # contain resumed candidates. We track the aggregator's own counter for
                # delta detection, but report the sum (resumed + new) as progress.
                last_aggregator_acceptances = 0
                last_acceptances = resumed_count
                last_rejections = 0
                
                while self._running and not self._stop_event.is_set():
                    status = await exploration_aggregator.get_status()
                    child_fatal_type = getattr(exploration_aggregator, "fatal_error_type", None)
                    if child_fatal_type == LEAN_WORKSPACE_REPAIR_REQUIRED_REASON:
                        self._mark_lean_workspace_repair_stop(
                            getattr(exploration_aggregator, "fatal_error_payload", None)
                        )
                        self._stop_event.set()
                        return ""
                    if child_fatal_type == "provider_repair_required":
                        payload = getattr(exploration_aggregator, "fatal_error_payload", None) or {}
                        self._mark_terminal_stop(
                            reason="provider_repair_required",
                            message=str(payload.get("message") or "Research stopped for provider repair."),
                            payload=payload,
                        )
                        self._stop_event.set()
                        return ""
                    if child_fatal_type == "context_overflow":
                        logger.error(
                            "Paper title exploration stopped for context overflow: %s",
                            getattr(exploration_aggregator, "fatal_error_message", ""),
                        )
                        self._mark_context_overflow_stop(
                            getattr(exploration_aggregator, "fatal_error_payload", None)
                        )
                        self._stop_event.set()
                        return ""
                    if not status.is_running:
                        logger.warning("Paper title exploration aggregator stopped unexpectedly")
                        return ""
                    current_aggregator_acceptances = status.total_acceptances
                    current_acceptances = resumed_count + current_aggregator_acceptances
                    current_rejections = status.total_rejections
                    
                    if current_aggregator_acceptances > last_aggregator_acceptances:
                        last_aggregator_acceptances = current_aggregator_acceptances
                        last_acceptances = current_acceptances
                        
                        await self._broadcast("paper_title_exploration_progress", {
                            "accepted": current_acceptances,
                            "target": TARGET_CANDIDATES,
                            "total_attempts": current_acceptances + current_rejections
                        })
                        
                        await self._save_workflow_state(
                            tier=self._state.current_tier,
                            phase="paper_title_exploration"
                        )
                        
                        logger.info(f"TitleExploration: {current_acceptances}/{TARGET_CANDIDATES} candidates accepted")
                        
                        if current_acceptances >= TARGET_CANDIDATES:
                            logger.info(f"TitleExploration: Target of {TARGET_CANDIDATES} candidates reached")
                            break
                    
                    if current_rejections > last_rejections:
                        last_rejections = current_rejections
                    
                    await asyncio.sleep(2)
                
                await exploration_aggregator.stop()

                if last_acceptances < TARGET_CANDIDATES:
                    logger.warning(
                        "Paper title exploration ended before target: %s/%s candidates accepted",
                        last_acceptances,
                        TARGET_CANDIDATES,
                    )
                    return ""
            
            # Read accepted candidates from the title candidates database
            candidates_text = ""
            if title_db_path.exists():
                async with aiofiles.open(title_db_path, 'r', encoding='utf-8') as f:
                    raw_content = await f.read()
                
                if raw_content.strip():
                    entries = shared_training_memory.parse_submission_contents(raw_content)
                    lines = [
                        "VALIDATED CANDIDATE TITLES:",
                        "=" * 60
                    ]
                    for i, entry in enumerate(entries, 1):
                        lines.append(f"\nCandidate Title #{i}:")
                        lines.append(f"  {entry}")
                        lines.append("-" * 40)
                    candidates_text = "\n".join(lines)
            
            if not candidates_text.strip():
                logger.warning(
                    "Paper title exploration reached target count but no candidate text was available; retrying title exploration"
                )
                return ""

            await self._broadcast("paper_title_exploration_complete", {
                "accepted_count": last_acceptances,
                "total_attempts": last_acceptances + last_rejections
            })
            
            logger.info(f"Paper title exploration complete: {last_acceptances} candidates accepted")
            exploration_completed = True
            
            return candidates_text
            
        except FreeModelExhaustedError:
            if exploration_aggregator:
                try:
                    await exploration_aggregator.stop()
                except Exception as stop_exc:
                    logger.warning("Error stopping paper title exploration aggregator after free-model exhaustion: %s", stop_exc)
            raise
        except Exception as e:
            if api_client_manager.is_provider_failure(e):
                raise
            logger.error(f"Paper title exploration phase error: {e}")
            if exploration_aggregator:
                try:
                    await exploration_aggregator.stop()
                except Exception as stop_exc:
                    logger.warning("Error stopping paper title exploration aggregator after phase error: %s", stop_exc)
            return ""
        finally:
            try:
                await self._stop_child_aggregator_on_phase_exit(
                    exploration_aggregator, "paper title exploration"
                )
            finally:
                self._untrack_child_aggregator(exploration_aggregator)

                system_config.shared_training_file = original_shared_path
                shared_training_memory.file_path = original_memory_path
            
                async with shared_training_memory._lock:
                    shared_training_memory.insights.clear()
                    shared_training_memory.submission_count = 0
                    shared_training_memory.last_ragged_submission_count = 0
                logger.info("TitleExploration: Restored shared_training_memory state")
            
                if exploration_completed and title_db_path.exists():
                    try:
                        title_db_path.unlink()
                    except OSError as cleanup_exc:
                        logger.debug("Failed to remove paper title exploration database %s: %s", title_db_path, cleanup_exc)
    
    async def _compile_paper(
        self,
        paper_id: str,
        paper_title: str,
        reference_paper_ids: List[str],
        is_resume: bool = False,
        resume_phase: Optional[str] = None
    ) -> Optional[str]:
        """
        Compile paper using Part 2 compiler infrastructure.
        Order: Body -> Conclusion -> Introduction -> Abstract
        
        Integrates with actual compiler coordinator.
        
        Args:
            paper_id: Unique paper identifier
            paper_title: Title of the paper
            reference_paper_ids: List of reference paper IDs to include in RAG
            is_resume: If True, continue from existing paper content instead of starting fresh
            resume_phase: If resuming, the phase to continue from (body/conclusion/introduction/abstract)
        """
        if is_resume:
            logger.info(f"RESUME: Continuing paper compilation: {paper_title} (phase: {resume_phase})")
        else:
            logger.info(f"Compiling paper: {paper_title}")
        
        # Propagate compiler context/token settings to system_config BEFORE creating CompilerCoordinator.
        # The compiler modules read from system_config at init time; only the manual /api/compiler/start
        # route sets these, so autonomous mode must do it explicitly.
        system_config.compiler_validator_context_window = self._validator_context
        system_config.compiler_validator_max_output_tokens = self._validator_max_tokens
        system_config.compiler_writer_context_window = self._writer_context
        system_config.compiler_writer_max_output_tokens = self._writer_max_tokens
        system_config.compiler_high_param_context_window = self._high_param_context
        system_config.compiler_high_param_max_output_tokens = self._high_param_max_tokens
        system_config.compiler_critique_submitter_context_window = self._critique_submitter_context
        system_config.compiler_critique_submitter_max_tokens = self._critique_submitter_max_tokens
        
        # Initialize compiler for this paper
        self._paper_compiler = CompilerCoordinator()
        self._paper_compiler.solution_path_manager = self.solution_path_manager
        
        try:
            # CRITICAL: Clear RAG before autonomous paper compilation to prevent cross-contamination
            # This removes any old user uploads, previous session data, or Part 1 aggregator content
            # Even on resume, we need to reload RAG since it's not persisted across restarts
            logger.info("Clearing RAG for autonomous paper compilation...")
            await rag_manager.clear_all_documents_async()
            logger.info("RAG cleared successfully")
            
            # A resumed paper reaches here without the brainstorm phase that
            # normally creates and installs its credit tracking.
            if self._current_paper_tracker is None:
                self._current_paper_tracker = PaperModelTracker(
                    user_prompt=self._user_research_prompt,
                    paper_title=paper_title,
                )
            self._enable_paper_model_tracking()

            # Initialize compiler with paper title as prompt
            # CRITICAL: skip_aggregator_db=True prevents loading Part 1 aggregator database
            # Autonomous mode should ONLY use the brainstorm database for this topic
            await self._paper_compiler.initialize(
                compiler_prompt=self._get_effective_compiler_prompt(paper_title),
                validator_model=self._validator_model,
                writer_model=self._writer_model,
                high_param_model=self._high_param_model,
                critique_submitter_model=self._critique_submitter_model,
                skip_aggregator_db=True,  # Don't load Part 1 aggregator - use brainstorm DB only
                # Pass OpenRouter provider configs for all compiler roles
                validator_provider=self._validator_provider,
                validator_openrouter_provider=self._validator_openrouter_provider,
                validator_openrouter_reasoning_effort=self._validator_openrouter_reasoning_effort,
                validator_lm_studio_fallback=self._validator_lm_studio_fallback,
                writer_provider=self._writer_provider,
                writer_openrouter_provider=self._writer_openrouter_provider,
                writer_openrouter_reasoning_effort=self._writer_openrouter_reasoning_effort,
                writer_lm_studio_fallback=self._writer_lm_studio_fallback,
                high_param_provider=self._high_param_provider,
                high_param_openrouter_provider=self._high_param_openrouter_provider,
                high_param_openrouter_reasoning_effort=self._high_param_openrouter_reasoning_effort,
                high_param_lm_studio_fallback=self._high_param_lm_studio_fallback,
                critique_submitter_provider=self._critique_submitter_provider,
                critique_submitter_openrouter_provider=self._critique_submitter_openrouter_provider,
                critique_submitter_openrouter_reasoning_effort=self._critique_submitter_openrouter_reasoning_effort,
                critique_submitter_lm_studio_fallback=self._critique_submitter_lm_studio_fallback,
                validator_supercharge_enabled=self._validator_supercharge_enabled,
                validator_supercharge_acceptance_depth=self._validator_supercharge_acceptance_depth,
                validator_temperature=self._validator_temperature,
                validator_max_call_seconds=self._validator_max_call_seconds,
                writer_supercharge_enabled=self._writer_supercharge_enabled,
                writer_supercharge_acceptance_depth=self._writer_supercharge_acceptance_depth,
                writer_temperature=self._writer_temperature,
                writer_max_call_seconds=self._writer_max_call_seconds,
                high_param_supercharge_enabled=self._high_param_supercharge_enabled,
                high_param_supercharge_acceptance_depth=self._high_param_supercharge_acceptance_depth,
                high_param_temperature=self._high_param_temperature,
                high_param_max_call_seconds=self._high_param_max_call_seconds,
                critique_submitter_supercharge_enabled=self._critique_submitter_supercharge_enabled,
                critique_submitter_supercharge_acceptance_depth=self._critique_submitter_supercharge_acceptance_depth,
                critique_submitter_temperature=self._critique_submitter_temperature,
                critique_submitter_max_call_seconds=self._critique_submitter_max_call_seconds,
                proof_context_requesting_run_id=(
                    self._run_id or getattr(session_manager, "session_id", "") or ""
                ),
                allow_mathematical_proofs=self._allow_mathematical_proofs,
                proof_competition=self._proof_competition,
                autonomous_proof_owner=True,
            )
            
            # Set WebSocket broadcaster for compiler events
            if self._broadcast_callback:
                self._paper_compiler.websocket_broadcaster = self._broadcast
            
            # Enable autonomous section order constraint
            self._paper_compiler.enable_autonomous_mode()
            self._paper_compiler.set_rigor_proof_source(paper_id, paper_title)
            self._paper_compiler._current_paper_tracker = self._current_paper_tracker
            self._paper_compiler._current_topic_id = self._current_topic_id
            self._paper_compiler._current_reference_paper_ids = list(dict.fromkeys(
                reference_paper_ids + self._current_brainstorm_paper_ids
            ))
            # enable_autonomous_mode() sets phase to "body" by default
            # But when resuming, we need to continue from where we left off
            if is_resume and resume_phase:
                self._paper_compiler.autonomous_section_phase = resume_phase
                logger.info(f"RESUME: Restored compiler phase to '{resume_phase}'")
            
            # CRITICAL FIX: Only clear paper for fresh starts, NOT for resume
            # When resuming, the paper content in compiler_paper.txt should be preserved
            if not is_resume:
                # Clear paper and outline from any previous paper before starting new one
                # This is critical because paper_memory and outline_memory are global singletons
                # that persist content across paper compilations
                await self._paper_compiler.clear_paper()
                logger.info(f"Cleared previous paper/outline for fresh paper {paper_id}")
            else:
                # On resume, check if compiler memory has the paper content
                # If not (e.g., after system restart), load it from the saved paper in library
                existing_paper = await compiler_paper_memory.get_paper()
                existing_outline = await outline_memory.get_outline()
                paper_len = len(existing_paper) if existing_paper else 0
                outline_len = len(existing_outline) if existing_outline else 0
                
                if paper_len == 0:
                    # Compiler memory is empty - need to load from saved paper in library
                    logger.info(f"RESUME: Compiler memory empty, loading saved paper {paper_id} from library")
                    await self._load_saved_paper_to_compiler(paper_id)
                    # Re-check lengths after loading
                    existing_paper = await compiler_paper_memory.get_paper()
                    existing_outline = await outline_memory.get_outline()
                    paper_len = len(existing_paper) if existing_paper else 0
                    outline_len = len(existing_outline) if existing_outline else 0
                
                logger.info(f"RESUME: Paper state - paper ({paper_len} chars), outline ({outline_len} chars)")
            
            # Load brainstorm database into compiler RAG
            # This is now the ONLY aggregator content loaded (no Part 1 pollution)
            # Proof sections (both novel and non-novel) are stripped before indexing
            # so RAG chunks contain only ordinary brainstorm submission content.
            # Novel proofs reach the compiler via proof_database.inject_into_prompt().
            brainstorm_db_path = brainstorm_memory.get_database_path(self._current_topic_id)
            if os.path.exists(brainstorm_db_path):
                logger.info(f"Loading brainstorm database into compiler RAG: {brainstorm_db_path}")
                brainstorm_content_for_rag = (
                    await self._get_brainstorm_model_context(
                        self._current_topic_id
                    )
                )
                if brainstorm_content_for_rag:
                    await rag_manager.add_text(
                        brainstorm_content_for_rag,
                        f"brainstorm_{self._current_topic_id}.txt",
                        chunk_sizes=[512],
                        is_permanent=True
                    )
                    logger.info("Brainstorm database loaded into compiler RAG (proof sections stripped)")
                else:
                    logger.warning("Brainstorm database was empty after proof stripping")
            else:
                logger.warning(f"Brainstorm database not found: {brainstorm_db_path}")
                logger.error("Aborting paper compilation: brainstorm database is required")
                try:
                    await self._paper_compiler.stop()
                except Exception as stop_exc:
                    logger.warning(f"Failed to stop compiler after missing brainstorm abort: {stop_exc}")
                await self._clear_stale_paper_writing_state(
                    self._current_topic_id,
                    f"brainstorm database not found at {brainstorm_db_path}"
                )
                return None
            
            # Load reference papers into compiler RAG (if any)
            if reference_paper_ids:
                logger.info(f"Loading {len(reference_paper_ids)} reference papers into compiler RAG")
                for ref_paper_id in reference_paper_ids:
                    ref_metadata = await paper_library.get_metadata(ref_paper_id)
                    if not ref_metadata or ref_metadata.status != "complete":
                        logger.info(f"Skipping non-complete compiler reference paper {ref_paper_id}")
                        continue
                    # IMPORTANT: Use paper_library.get_paper_path() for session-aware path resolution
                    paper_path = paper_library.get_paper_path(ref_paper_id)
                    if os.path.exists(paper_path):
                        ref_content = await paper_library.get_paper_content(ref_paper_id, strip_proofs=True)
                        if ref_content:
                            await rag_manager.add_text(
                                ref_content,
                                f"reference_paper_{ref_paper_id}.txt",
                                chunk_sizes=[512],
                                is_permanent=False
                            )
                            logger.info(f"Reference paper loaded: {ref_paper_id}")
                        else:
                            logger.warning(f"Reference paper was empty after proof stripping: {ref_paper_id}")
                    else:
                        logger.warning(f"Reference paper not found: {paper_path}")
                logger.info("All reference papers loaded into compiler RAG")
            
            # Load prior brainstorm papers as auto-references (for paper 2/3 from same brainstorm)
            if self._current_brainstorm_paper_ids:
                logger.info(f"Loading {len(self._current_brainstorm_paper_ids)} prior brainstorm papers as auto-references")
                for bp_id in self._current_brainstorm_paper_ids:
                    bp_metadata = await paper_library.get_metadata(bp_id)
                    if not bp_metadata or bp_metadata.status != "complete":
                        logger.info(f"Skipping non-complete prior brainstorm paper {bp_id}")
                        continue
                    bp_path = paper_library.get_paper_path(bp_id)
                    if os.path.exists(bp_path):
                        bp_content = await paper_library.get_paper_content(bp_id, strip_proofs=True)
                        if bp_content:
                            await rag_manager.add_text(
                                bp_content,
                                f"prior_paper_{bp_id}.txt",
                                chunk_sizes=[512],
                                is_permanent=True
                            )
                            logger.info(f"Prior brainstorm paper loaded as auto-reference: {bp_id}")
                        else:
                            logger.warning(f"Prior brainstorm paper was empty after proof stripping: {bp_id}")
                    else:
                        logger.warning(f"Prior brainstorm paper not found: {bp_path}")
            
            # Start compiler
            await self._paper_compiler.start()
            logger.info(f"Compiler started for paper {paper_id}")
            
            # Monitor compiler progress
            # The compiler runs its full workflow:
            # 1. Create and validate outline
            # 2. Write body sections in order
            # 3. Write conclusion
            # 4. Write introduction
            # 5. Write abstract (signals completion)
            
            abstract_written = False
            last_tracked_phase = None
            while self._running and not self._stop_event.is_set():
                # Get current paper content
                current_paper = await compiler_paper_memory.get_paper()
                
                # Sync compiler phase to workflow state (fix for phase tracking bug)
                # This ensures the workflow state accurately reflects compiler progress
                compiler_phase = self._paper_compiler.autonomous_section_phase
                if compiler_phase and compiler_phase != last_tracked_phase:
                    logger.info(f"Phase updated: {last_tracked_phase} → {compiler_phase}")
                    last_tracked_phase = compiler_phase
                    await self._save_workflow_state(tier="tier2_paper_writing", phase=compiler_phase)
                
                # Stop only after the child accepts abstract completion and verifies
                # the required final structure. A heading can appear before that.
                if self._child_compiler_confirmed_completion(current_paper):
                    logger.info("Child compiler confirmed paper completion")
                    abstract_written = True
                    break
                
                # Check if compiler has stopped (error or other reason)
                if not self._paper_compiler.is_running:
                    child_fatal_type = getattr(self._paper_compiler, "fatal_error_type", None)
                    child_payload = getattr(self._paper_compiler, "fatal_error_payload", None) or {}
                    if child_fatal_type == "provider_repair_required":
                        self._mark_terminal_stop(
                            reason=str(child_payload.get("reason") or "provider_repair_required"),
                            message=str(
                                child_payload.get("message")
                                or "Research stopped for compiler provider repair."
                            ),
                            payload=child_payload,
                        )
                        self._stop_event.set()
                    elif child_fatal_type == LEAN_WORKSPACE_REPAIR_REQUIRED_REASON:
                        self._mark_lean_workspace_repair_stop(child_payload)
                        self._stop_event.set()
                    elif child_fatal_type == CONTEXT_OVERFLOW_STOP_REASON:
                        logger.error(
                            "Paper compiler stopped for context overflow: %s",
                            getattr(self._paper_compiler, "fatal_error_message", ""),
                        )
                        self._mark_context_overflow_stop(child_payload)
                        self._stop_event.set()
                    logger.warning("Compiler stopped unexpectedly")
                    break
                
                # Brief pause between checks
                await asyncio.sleep(3)
            
            # Stop compiler
            await self._paper_compiler.stop()
            
            if not abstract_written:
                logger.error("Paper compilation did not complete (no abstract)")
                return None
            
            # Get final paper content
            final_paper = await compiler_paper_memory.get_paper()
            
            return final_paper
            
        except Exception as e:
            if api_client_manager.is_provider_failure(e):
                raise
            logger.error(f"Error during paper compilation: {e}")
            if self._paper_compiler:
                await self._paper_compiler.stop()
            return None
    
    def _has_abstract(self, paper_content: str) -> bool:
        """Check if paper contains an abstract section."""
        # Look for common abstract section markers
        abstract_patterns = [
            r"##\s*Abstract",
            r"#\s*Abstract",
            r"\*\*Abstract\*\*",
            r"\\(?:section|chapter)\*?\{Abstract\}",
            r"\\begin\{abstract\}",
            r"Abstract\s*\n",
        ]
        
        for pattern in abstract_patterns:
            if re.search(pattern, paper_content, re.IGNORECASE):
                return True
        
        return False

    def _child_compiler_confirmed_completion(self, paper_content: str) -> bool:
        """Return whether the child accepted and structurally verified completion."""
        return bool(
            paper_content
            and self._paper_compiler
            and self._paper_compiler.autonomous_paper_complete
        )
    
    def _extract_abstract(self, paper_content: str) -> str:
        """Extract the paper's full abstract text."""
        def clean_abstract(abstract_text: str) -> Optional[str]:
            abstract_text = "\n".join(
                line
                for line in abstract_text.splitlines()
                if not line.lstrip().startswith("[HARD CODED")
            ).strip()
            if not abstract_text or abstract_text.lower() == "abstract":
                return None
            return abstract_text

        begin_match = re.search(
            r"\\begin\{abstract\}\s*(.*?)\s*\\end\{abstract\}",
            paper_content,
            re.IGNORECASE | re.DOTALL,
        )
        if begin_match:
            abstract = clean_abstract(begin_match.group(1))
            if abstract:
                return abstract

        heading_pattern = re.compile(
            r"(?im)^\s*(?:#{1,6}\s*)?(?:\*\*)?Abstract(?:\*\*)?\s*$|"
            r"^\s*\\(?:section|chapter)\*?\{Abstract\}\s*$"
        )
        # A named section must look like a heading (a short line), so an abstract
        # sentence that starts with "Background" does not end the abstract.
        next_section_pattern = re.compile(
            r"(?im)^\s*(?:#{1,6}\s*)?(?:\*\*)?"
            r"(?:[IVXLCDM]+\.|\d+\.)?\s*"
            r"(?:Introduction|Background|Preliminaries|Body|Conclusion|References|Bibliography|Appendix)\b[^\n]{0,80}$"
            r"|^[ \t]*#{1,6}[ \t]+\S"
            r"|^[ \t]*(?:\*\*)?(?-i:[IVXLCDM]+)\.[ \t]+\S[^\n]{0,100}$"
            r"|^\s*\\(?:section|chapter)\*?\{(?!Abstract\})[^}]+\}\s*$"
        )

        for match in heading_pattern.finditer(paper_content):
            section_start = match.end()
            next_match = next_section_pattern.search(paper_content, section_start)
            if next_match:
                section_end = next_match.start()
            else:
                # No later heading marks the end: only the first paragraph is
                # certain to be the abstract.
                first_paragraph = re.match(r"\s*\S.*?(?=\n\s*\n|\Z)", paper_content[section_start:], re.DOTALL)
                section_end = section_start + (first_paragraph.end() if first_paragraph else 0)
            abstract = clean_abstract(paper_content[section_start:section_end])
            if abstract:
                return abstract

        # Fallback: first content line after title/header metadata, skipping section headings.
        lines = paper_content.split('\n')
        heading_line_pattern = re.compile(
            r"^\s*(?:#{1,6}\s*)?(?:\*\*)?"
            r"(?:Abstract|Introduction|Conclusion|References|Bibliography|Appendix)"
            r"(?:\*\*)?\s*$",
            re.IGNORECASE,
        )
        for line in lines:
            stripped = line.strip()
            if (
                stripped
                and not stripped.startswith(("#", "[HARD CODED"))
                and not heading_line_pattern.match(stripped)
            ):
                return stripped
        
        return "[Abstract not found]"
    
    async def _handle_paper_completion(
        self,
        paper_id: str,
        title: str,
        content: str,
        outline: str,
        reference_paper_ids: List[str],
        mark_complete: bool = True,
        is_final_answer: bool = False,
    ) -> None:
        """
        Handle paper save - optionally mark as complete.
        
        Args:
            mark_complete: If True, clears paper state and marks as finished.
                          If False, keeps paper state (for mid-progress saves).
            is_final_answer: True for the Tier 3 short-form answer. It is written
                from papers only, so it belongs to no brainstorm, and its content
                already carries the Tier 3 attribution and credits.
        """
        if is_final_answer:
            source_topic_id = None
            self._current_paper_tracker = None
        else:
            source_topic_id = self._current_topic_id

        # Get brainstorm content for caching
        brainstorm_content = (
            "" if is_final_answer
            else await brainstorm_memory.get_database_content(source_topic_id)
        )
        
        # Read from this paper itself, so no other paper's abstract can be stored.
        abstract = self._extract_abstract(content)
        
        # Get model usage from per-paper tracker
        model_usage = None
        generation_date = None
        wolfram_calls = None
        if self._current_paper_tracker:
            model_usage = self._current_paper_tracker.get_models_dict()
            generation_date = self._current_paper_tracker.generation_date
            wolfram_calls = self._current_paper_tracker.get_wolfram_call_count()
            logger.info(f"Paper {paper_id}: tracked {len(model_usage)} models, {self._current_paper_tracker.total_calls} API calls, {wolfram_calls} Wolfram calls")
        
        # Get reference paper model usage for "Possible Models Used for Additional Reference" section
        reference_paper_models = None
        if reference_paper_ids:
            reference_model_usages = []
            for ref_paper_id in reference_paper_ids:
                ref_metadata = await paper_library.get_metadata(ref_paper_id)
                if ref_metadata and ref_metadata.model_usage:
                    reference_model_usages.append(ref_metadata.model_usage)
            
            if reference_model_usages:
                reference_paper_models = PaperModelTracker.aggregate_reference_models(reference_model_usages)
                logger.info(f"Aggregated reference models from {len(reference_model_usages)} papers: {len(reference_paper_models)} unique models")
        
        # Generate author attribution header and model credits footer
        final_content = content
        if self._current_paper_tracker:
            # Generate attribution header
            attribution_header = self._current_paper_tracker.generate_author_attribution(
                user_prompt=self._user_research_prompt,
                paper_title=title,
                reference_paper_models=reference_paper_models
            )
            
            # Generate model credits footer
            model_credits = self._current_paper_tracker.generate_model_credits()
            
            # Combine: header + content + footer
            final_content = attribution_header + "\n" + content
            if model_credits:
                final_content = final_content + "\n" + model_credits
            
            logger.info("Added author attribution and model credits to paper")

        if mark_complete and source_topic_id and self._allow_mathematical_proofs:
            try:
                novel_source_proofs = [
                    proof
                    for proof in await proof_database.get_all_proofs(novel_only=True)
                    if proof.source_type == "brainstorm"
                    and proof.source_id == source_topic_id
                ]
                if novel_source_proofs:
                    final_content = paper_library.attach_verified_proofs_to_content(
                        final_content,
                        novel_source_proofs,
                        f"source brainstorm {source_topic_id}",
                    )
                    logger.info(
                        "Attached %s novel source-brainstorm proof(s) to paper %s",
                        len(novel_source_proofs),
                        paper_id,
                    )
            except Exception as exc:
                logger.warning(
                    "Failed to attach source-brainstorm proofs to paper %s: %s",
                    paper_id,
                    exc,
                )
        
        # Save paper with appropriate status
        paper_metadata = await paper_library.save_paper(
            paper_id=paper_id,
            title=title,
            content=final_content,
            outline=outline,
            abstract=abstract,
            source_brainstorm_ids=[] if is_final_answer else [source_topic_id],
            source_brainstorm_content=brainstorm_content,
            referenced_papers=reference_paper_ids,
            model_usage=model_usage,
            generation_date=generation_date,
            status="complete" if mark_complete else "in_progress",
            wolfram_calls=wolfram_calls
        )
        
        # Register in central metadata
        await research_metadata.register_paper(paper_metadata)
        
        # Add paper reference to brainstorm
        if source_topic_id:
            await brainstorm_memory.add_paper_reference(source_topic_id, paper_id)
        
        if mark_complete:
            # Update counts
            self._papers_completed_count += 1

            await self._broadcast("paper_completed", {
                "paper_id": paper_id,
                "title": title,
                "word_count": paper_metadata.word_count
            })

            if self._proof_outputs_enabled():
                await self._save_workflow_state(
                    tier="tier2_paper_writing",
                    phase="paper_proof_verification",
                )
                proof_status = await self._run_completed_paper_proof_checks(
                    paper_id=paper_id,
                    title=title,
                    content=content,
                    source_brainstorm_ids=paper_metadata.source_brainstorm_ids,
                )
                if proof_status != "complete":
                    if proof_status == "error_preserved":
                        self._stop_for_proof_stage_error(
                            "the proof check of the completed paper ran into an error"
                        )
                    logger.info(
                        "Paper proof verification for %s did not complete (%s); preserving paper state",
                        paper_id,
                        proof_status,
                    )
                    return
                if self._stop_event.is_set():
                    logger.info(
                        "Stop requested during paper proof verification for %s; preserving proof checkpoint",
                        paper_id,
                    )
                    return
            else:
                logger.info("Skipping completed paper proof checks for %s", paper_id)

            # Trigger auto-critique generation in background (only if marking as complete)
            await self._schedule_auto_paper_critique_if_missing(
                paper_id=paper_id,
                paper_title=title,
            )
        
        # Only clear paper state if marking as complete
        if mark_complete:
            self._last_completed_paper_id = self._current_paper_id
            self._current_paper_id = None
            self._current_paper_title = None
            self._current_paper_tracker = None
            
            await self._save_workflow_state(tier=None, phase=None)
            
            logger.info(f"Paper completed: {paper_id} ({paper_metadata.word_count} words)")
        else:
            # Paper saved but still in progress - keep state
            logger.info(f"Paper saved (in progress): {paper_id} ({paper_metadata.word_count} words)")

    async def _schedule_auto_paper_critique_if_missing(
        self,
        *,
        paper_id: str,
        paper_title: str,
    ) -> None:
        """Schedule the post-completion validator review/rating unless it already exists."""
        from backend.shared.critique_memory import get_critiques

        try:
            paper_path = paper_library.get_paper_path(paper_id)
            base_dir = Path(paper_path).parent if paper_path else None
            existing_critiques = await get_critiques(
                "autonomous_paper",
                paper_id,
                base_dir,
            )
            if any(critique.critique_source == "system_auto" for critique in existing_critiques):
                logger.info("Auto-critique already exists for paper %s; skipping", paper_id)
                return
        except Exception as exc:
            logger.warning(
                "Could not check existing auto-critiques for paper %s before scheduling: %s",
                paper_id,
                exc,
            )

        asyncio.create_task(self._auto_generate_paper_critique(
            paper_id=paper_id,
            paper_title=paper_title,
        ))

    async def _run_completed_paper_proof_checks(
        self,
        paper_id: str,
        title: str,
        content: str,
        source_brainstorm_ids: List[str],
    ) -> str:
        """Run proof checks for a completed paper, offering its brainstorms' open targets."""
        proof_source_content = paper_library.strip_verified_proofs_from_content(content or "")
        self._state.current_tier = "tier2_paper_writing"
        await self._save_workflow_state(
            tier="tier2_paper_writing",
            phase="paper_proof_verification",
        )

        proof_status = await self._run_proof_verification(
            proof_source_content,
            "paper",
            paper_id,
            source_title=title,
            trigger="automatic",
            open_target_source_ids=(
                source_brainstorm_ids
                or ([self._current_topic_id] if self._current_topic_id else [])
            ),
        )

        if self._stop_event.is_set() or proof_status != "complete":
            if proof_status == "error_preserved":
                self._stop_for_proof_stage_error(
                    "the proof check of the completed paper ran into an error"
                )
            return "stopped" if self._stop_event.is_set() else proof_status

        await research_metadata.clear_proof_checkpoint("paper", paper_id)
        return "complete"
    
    async def _auto_generate_paper_critique(
        self,
        paper_id: str,
        paper_title: str
    ) -> None:
        """
        Automatically generate a critique for a completed paper.
        If the average rating is >= 6.25, emit a WebSocket event for popup notification.
        
        This runs in the background and failures are logged but don't affect paper completion.
        """
        from backend.shared.critique_prompts import build_critique_prompt
        from backend.shared.critique_memory import save_critique
        from backend.shared.utils import count_tokens
        from backend.shared.models import PaperCritique
        import uuid
        
        try:
            logger.info(f"Auto-generating critique for paper {paper_id}: {paper_title}")
            
            # Check if validator config exists
            if not self._validator_model:
                logger.warning(f"Cannot auto-generate critique: No validator model configured")
                return
            
            # Get paper content
            paper_content = await paper_library.get_paper_content(paper_id)
            if not paper_content:
                logger.error(f"Cannot auto-generate critique: Paper {paper_id} content not found")
                return
            
            # Build critique prompt string (returns str, not messages list)
            from backend.shared.critique_prompts import DEFAULT_CRITIQUE_PROMPT
            
            prompt = build_critique_prompt(
                paper_content=paper_content,
                paper_title=paper_title,
                custom_prompt=None  # Use default prompt
            )
            # Check context window (attribute is _validator_context, not _validator_context_window)
            available_tokens = self._validator_context - self._validator_max_tokens - 500
            from backend.shared.solution_path.integration import with_validator_hook
            prompt = with_validator_hook(
                prompt, self.solution_path_manager, max_input_tokens=available_tokens
            )
            prompt_tokens = count_tokens(prompt)
            
            if prompt_tokens > available_tokens:
                logger.error(
                    f"Cannot auto-generate critique for paper {paper_id}: "
                    f"Content too large ({prompt_tokens} tokens > {available_tokens} available)"
                )
                return
            
            # Configure the paper_critic role before making the API call
            # This ensures proper routing to OpenRouter or LM Studio
            api_client_manager.configure_role(
                "paper_critic",
                ModelConfig(
                    provider=self._validator_provider,
                    model_id=self._validator_model,
                    openrouter_model_id=self._validator_model if self._validator_provider == "openrouter" else None,
                    openrouter_provider=self._validator_openrouter_provider,
                    openrouter_reasoning_effort=self._validator_openrouter_reasoning_effort,
                    lm_studio_fallback_id=self._validator_lm_studio_fallback,
                    context_window=self._validator_context,
                    max_output_tokens=self._validator_max_tokens,
                    supercharge_enabled=self._validator_supercharge_enabled,
                    supercharge_acceptance_depth=self._validator_supercharge_acceptance_depth,
                    temperature=self._validator_temperature,
                    max_call_seconds=self._validator_max_call_seconds,
                )
            )
            
            # Generate critique
            critique_task_id = (
                f"auto_paper_critique_{paper_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            )
            from backend.shared.critique_prompts import generate_validated_paper_critique
            from backend.shared.model_output_contract import ModelOutputContractError
            from backend.autonomous.agents.output_contract import (
                report_model_output_contract_failure,
            )

            try:
                critique_data = await generate_validated_paper_critique(
                    prompt=prompt,
                    task_id=critique_task_id,
                    model=self._validator_model,
                    context_window=self._validator_context,
                    max_output_tokens=self._validator_max_tokens,
                )
            except ModelOutputContractError as exc:
                await report_model_output_contract_failure(
                    "paper_critic",
                    exc,
                    task_id=critique_task_id,
                    model=self._validator_model,
                    outcome="The automatic critique for this paper was skipped.",
                )
                return
            from backend.shared.solution_path.integration import enqueue_optional_update
            await enqueue_optional_update(
                critique_data,
                self.solution_path_manager,
                proposer_role="paper_critic",
                source_task_id=critique_task_id,
                source_phase="completed_paper_auto_critique",
                source_decision="accept",
            )
            
            # Extract ratings
            novelty = critique_data.get("novelty_rating", 0)
            correctness = critique_data.get("correctness_rating", 0)
            impact = critique_data.get("impact_rating", 0)
            
            # Calculate average rating
            average_rating = (novelty + correctness + impact) / 3.0
            
            # Create critique object
            critique = PaperCritique(
                critique_id=str(uuid.uuid4()),
                model_id=self._validator_model,
                provider=self._validator_provider,
                host_provider=self._validator_openrouter_provider,
                date=datetime.now(),
                prompt_used=DEFAULT_CRITIQUE_PROMPT,  # Always uses default for auto-critiques
                critique_source="system_auto",
                novelty_rating=novelty,
                novelty_feedback=critique_data.get("novelty_feedback", ""),
                correctness_rating=correctness,
                correctness_feedback=critique_data.get("correctness_feedback", ""),
                impact_rating=impact,
                impact_feedback=critique_data.get("impact_feedback", ""),
                full_critique=critique_data.get("full_critique", "")
            )
            
            # Save critique
            paper_path = paper_library.get_paper_path(paper_id)  # Synchronous, returns str
            if paper_path:
                paper_dir = Path(paper_path).parent
                await save_critique(
                    paper_type="autonomous_paper",
                    critique=critique,
                    paper_id=paper_id,
                    base_dir=paper_dir
                )
                logger.info(
                    f"Auto-critique saved for paper {paper_id}: "
                    f"avg={average_rating:.1f} (N={novelty}, C={correctness}, I={impact})"
                )
                
                # Always emit critique completion event (for badge refresh)
                await self._broadcast("paper_critique_completed", {
                    "paper_id": paper_id,
                    "average_rating": round(average_rating, 1)
                })
                
                # If average rating >= 6.25, also emit high-score event for popup notification
                if average_rating >= 6.25:
                    await self._broadcast("high_score_critique", {
                        "paper_id": paper_id,
                        "paper_title": paper_title,
                        "average_rating": round(average_rating, 1),
                        "novelty_rating": novelty,
                        "correctness_rating": correctness,
                        "impact_rating": impact,
                        "timestamp": datetime.now().isoformat()
                    })
                    logger.info(f"High-score critique notification sent for paper {paper_id} (avg={average_rating:.1f})")
            else:
                logger.error(f"Cannot save critique: Paper path not found for {paper_id}")
        
        except Exception as e:
            # Log but don't crash - auto-critique is non-critical
            logger.error(f"Auto-critique generation failed for paper {paper_id}: {e}", exc_info=True)
    
    # ========================================================================
    # PAPER REDUNDANCY CHECK
    # ========================================================================
    
    async def _check_paper_redundancy(self) -> None:
        """Check paper library for redundancy (every 3 papers)."""
        # CRITICAL: Skip redundancy check if Tier 3 is active
        # This prevents accidentally purging papers that are being used in the final volume
        if self._tier3_active:
            logger.debug("Skipping paper redundancy check: Tier 3 is active")
            return
        
        if not self._redundancy_checker.should_check(
            self._papers_completed_count,
            self._last_redundancy_check_at
        ):
            return
        
        logger.info("Running paper redundancy check")
        await research_metadata.increment_stat("paper_redundancy_reviews_run")
        
        # Get papers summary
        papers_summary = await autonomous_rag_manager.get_all_papers_summary()
        
        # Check for redundancy
        result = await self._redundancy_checker.check_redundancy(
            user_research_prompt=self._get_effective_user_research_prompt(),
            papers_summary=papers_summary
        )
        
        if result and result.should_remove and result.paper_id:
            # Execute removal
            success = await self._redundancy_checker.execute_removal(
                result.paper_id,
                reason=result.reasoning,
            )
            if success:
                await autonomous_rag_manager.remove_paper_from_rag(result.paper_id)
            
            await self._broadcast("paper_redundancy_review", {
                "should_remove": True,
                "paper_id": result.paper_id,
                "reasoning": result.reasoning,
                "removed": success
            })
        else:
            await self._broadcast("paper_redundancy_review", {
                "should_remove": False,
                "paper_id": None,
                "reasoning": result.reasoning if result else "Check failed"
            })
        
        # Update tracking
        self._last_redundancy_check_at = self._papers_completed_count
    
    # ========================================================================
    # TIER 3: FINAL ANSWER GENERATION
    # ========================================================================
    
    async def _run_tier3_check_after_brainstorm_cycle(self) -> bool:
        """Run Tier 3 when it is due after a finished brainstorm cycle, fresh or resumed.

        Returns True when the final answer is complete and research must stop.
        """
        if not await self._should_trigger_tier3():
            return False

        logger.info("Tier 3 trigger: Attempting final answer generation")
        if not await self._tier3_final_answer_workflow():
            logger.info("Tier 3: More research needed, returning to topic selection")
            return False

        await self._record_tier3_completion()
        logger.info("FINAL ANSWER COMPLETE - Autonomous research finished")
        await self._broadcast("final_answer_complete", {
            "format": final_answer_memory.get_answer_format(),
            "status": final_answer_memory.get_state().status
        })
        return True

    async def _should_trigger_tier3(self) -> bool:
        """
        Check if Tier 3 final answer generation should be triggered.
        Triggers every 5 papers in the library, or if manually forced.
        Uses actual paper library count, not internal counters.
        """
        # Check force flags first (always respected regardless of tier3_enabled)
        if self._force_tier3_immediate:
            logger.info("Tier 3 trigger: Force immediate flag set")
            self._force_tier3_immediate = False  # Clear flag
            return True
        
        if self._force_tier3_after_paper:
            self._tier3_forced = True
            logger.info("Tier 3 trigger: Force after paper flag set")
            self._force_tier3_after_paper = False  # Clear flag
            return True
        
        # Automatic trigger disabled unless user enabled Tier 3
        if not self._tier3_enabled:
            return False
        
        # Normal trigger: every 5 papers in library
        interval = 5  # Check every 5 papers
        # Get actual paper count from library (not internal counter)
        paper_counts = await paper_library.count_papers()
        actual_paper_count = paper_counts["active"]
        
        papers_since_last_check = actual_paper_count - self._last_tier3_check_at
        return papers_since_last_check >= interval
    
    # ========================================================================
    # TIER 3 CRASH RECOVERY METHODS
    # ========================================================================
    
    @staticmethod
    def _tier3_error_must_propagate(error: Exception) -> bool:
        """Whether the research loop, not Tier 3, must handle this failure.

        Provider and Lean setup failures leave the Tier 3 state active, so the
        loop's wait, or the next Start after a repair, continues the same step.
        """
        return isinstance(
            error, LeanWorkspaceRepairRequiredError
        ) or api_client_manager.is_provider_failure(error)

    async def _deactivate_unfinished_tier3(self) -> None:
        """End an unsuccessful Tier 3 attempt, unless the run is stopping.

        A Stop or a repair stop keeps the state so the next Start resumes it.
        """
        if not self._stop_event.is_set():
            self._tier3_forced = False
            await final_answer_memory.set_active(False)

    async def _record_tier3_completion(self) -> None:
        """Mark the final answer complete, so a later Start does not write it again."""
        await final_answer_memory.set_status("complete")
        self._tier3_forced = False
        await self._save_workflow_state()

    async def _resume_tier3_workflow(self, tier3_state) -> bool:
        """
        Resume Tier 3 from saved state after a crash or restart.
        
        Args:
            tier3_state: The FinalAnswerState loaded from persistence
            
        Returns:
            True if final answer was successfully generated and system should stop,
            False if more research is needed (no_answer_known) and should continue.
        """
        logger.info("=" * 60)
        logger.info("TIER 3: RESUMING FROM SAVED STATE")
        logger.info(f"Status: {tier3_state.status}, Format: {tier3_state.answer_format}")
        logger.info("=" * 60)
        
        # Re-initialize Tier 3 context
        self._state.current_tier = "tier3_final_answer"
        self._tier3_active = True
        
        # Set phase for API logging
        api_client_manager.set_autonomous_phase("tier3")
        
        # Keep the calls already counted before the interruption
        await final_answer_memory.ensure_model_tracking(self._user_research_prompt)
        
        # Set up model tracking callback
        async def tier3_model_tracking_callback(model_id: str) -> None:
            await final_answer_memory.track_model_call(model_id)
            if self._current_paper_tracker:
                self._current_paper_tracker.track_call(model_id)
        
        api_client_manager.set_model_tracking_callback(tier3_model_tracking_callback)
        logger.info("Tier 3: Model tracking re-enabled for resume")
        
        await self._broadcast("tier3_resumed", {
            "status": tier3_state.status,
            "format": tier3_state.answer_format
        })
        
        try:
            status = tier3_state.status
            
            if status in ["idle", "phase1_assessment", "assessing"]:
                # Assessment not completed - restart Tier 3 from beginning
                logger.info("Tier 3 resume: Starting from beginning (assessment incomplete)")
                return await self._tier3_final_answer_workflow()
            
            elif status in ["phase2_format", "format_selecting"]:
                # Assessment complete but format not selected - resume from format selection
                logger.info("Tier 3 resume: Starting from format selection")
                return await self._resume_tier3_from_format_selection(tier3_state)
            
            elif status in ["phase3a_short_form", "selecting_references", "writing"]:
                # Short form workflow was in progress
                if tier3_state.answer_format == "short_form":
                    logger.info("Tier 3 resume: Resuming short form workflow")
                    return await self._resume_tier3_short_form(tier3_state)
                else:
                    # Status mismatch - restart Tier 3
                    logger.warning("Tier 3 resume: Status/format mismatch, restarting")
                    return await self._tier3_final_answer_workflow()
            
            elif status in ["phase3b_long_form", "organizing_volume"]:
                # Long form workflow was in progress
                if tier3_state.answer_format == "long_form":
                    logger.info("Tier 3 resume: Resuming long form workflow")
                    return await self._resume_tier3_long_form(tier3_state)
                else:
                    # Status mismatch - restart Tier 3
                    logger.warning("Tier 3 resume: Status/format mismatch, restarting")
                    return await self._tier3_final_answer_workflow()
            
            elif status == "complete":
                # Already complete - just return True
                logger.info("Tier 3 resume: Already complete")
                return True
            
            else:
                # Unknown status - start fresh
                logger.warning(f"Tier 3 resume: Unknown status '{status}', starting fresh")
                return await self._tier3_final_answer_workflow()
                
        except Exception as e:
            if self._tier3_error_must_propagate(e):
                raise
            logger.error(f"Tier 3 resume error: {e}")
            await final_answer_memory.set_active(False)
            return False
        
        finally:
            # Always clear model tracking callback when Tier 3 ends
            api_client_manager.set_model_tracking_callback(None)
            self._tier3_active = False
    
    async def _resume_tier3_from_format_selection(self, tier3_state) -> bool:
        """
        Resume Tier 3 from format selection phase.
        Certainty assessment is already saved. If format was already selected and saved,
        use it; otherwise re-select format and proceed.
        """
        try:
            # Get saved certainty assessment with validation
            assessment = tier3_state.certainty_assessment
            if assessment is None:
                logger.error("Tier 3 resume: No certainty assessment found, restarting")
                return await self._tier3_final_answer_workflow()
            
            # Validate assessment has required fields
            if not hasattr(assessment, 'certainty_level') or not assessment.certainty_level:
                logger.error("Tier 3 resume: Certainty assessment incomplete (missing certainty_level), restarting")
                return await self._tier3_final_answer_workflow()
            
            # Get all papers for answer construction
            all_papers = await autonomous_rag_manager.get_all_papers_summary()
            if not all_papers:
                logger.error("Tier 3 resume: No papers available")
                await final_answer_memory.set_active(False)
                return False
            
            # Check if format was already selected and saved
            saved_format = tier3_state.answer_format
            if saved_format:
                # Format already selected - use saved format directly
                logger.info(f"Tier 3 resume: Using saved format '{saved_format}' (skipping format selection)")
                
                await self._broadcast("tier3_format_selected", {
                    "format": saved_format,
                    "reasoning": "[Resumed from saved state]"
                })
                
                # Proceed directly to answer construction
                if saved_format == "short_form":
                    success = await self._tier3_short_form_workflow(assessment, all_papers)
                else:
                    success = await self._tier3_long_form_workflow(assessment, all_papers)
            else:
                # Format not yet selected - need to select it
                await final_answer_memory.set_status("phase2_format")
                
                await self._broadcast("tier3_phase_changed", {
                    "phase": "format_selection",
                    "description": "Resuming format selection"
                })
                
                format_selection = await self._format_selector.select_format(
                    user_research_prompt=self._get_effective_user_research_prompt(),
                    certainty_assessment=assessment,
                    all_papers=all_papers
                )
                
                if format_selection is None:
                    if self._stop_event.is_set():
                        # Stopped mid-step: keep Tier 3 state so the next Start resumes it.
                        return False
                    logger.error("Tier 3 resume: Format selection failed")
                    await final_answer_memory.set_active(False)
                    return False
                
                await self._broadcast("tier3_format_selected", {
                    "format": format_selection.answer_format,
                    "reasoning": format_selection.reasoning
                })
                
                # Save workflow state after format selection
                await self._save_workflow_state(tier="tier3_final_answer")
                
                # Proceed to answer construction
                if format_selection.answer_format == "short_form":
                    success = await self._tier3_short_form_workflow(assessment, all_papers)
                else:
                    success = await self._tier3_long_form_workflow(assessment, all_papers)
            
            if success:
                await final_answer_memory.set_status("complete")
                return True
            else:
                await self._deactivate_unfinished_tier3()
                return False
                
        except Exception as e:
            if self._tier3_error_must_propagate(e):
                raise
            logger.error(f"Tier 3 resume from format selection error: {e}")
            await final_answer_memory.set_active(False)
            return False
    
    async def _resume_tier3_short_form(self, tier3_state) -> bool:
        """
        Resume Tier 3 short form workflow.
        
        Since resuming mid-compilation is complex and error-prone (the compiler
        auto-detects existing paper but Tier 3 paper compilation clears the paper),
        we restart the short form workflow from the beginning. The certainty
        assessment is preserved, so we only need to redo reference selection,
        title selection, and paper compilation.
        """
        try:
            # Get saved state with validation
            assessment = tier3_state.certainty_assessment
            
            if assessment is None:
                logger.error("Tier 3 resume: No certainty assessment, restarting Tier 3 entirely")
                return await self._tier3_final_answer_workflow()
            
            # Validate assessment has required fields
            if not hasattr(assessment, 'certainty_level') or not assessment.certainty_level:
                logger.error("Tier 3 resume: Certainty assessment incomplete (missing certainty_level), restarting")
                return await self._tier3_final_answer_workflow()
            
            # Validate format is short_form (sanity check)
            if tier3_state.answer_format and tier3_state.answer_format != "short_form":
                logger.error(f"Tier 3 resume: Format mismatch - expected short_form, got {tier3_state.answer_format}")
                return await self._tier3_final_answer_workflow()
            
            # Get all papers
            all_papers = await autonomous_rag_manager.get_all_papers_summary()
            if not all_papers:
                logger.error("Tier 3 resume: No papers available")
                await final_answer_memory.set_active(False)
                return False
            
            await self._broadcast("tier3_phase_changed", {
                "phase": "short_form_writing",
                "description": "Resuming short form workflow (restarting from reference selection)"
            })
            
            # Restart short form workflow - assessment is preserved so we just need to
            # redo reference selection, title, and paper compilation
            logger.info("Tier 3 resume: Restarting short form workflow with preserved assessment")
            return await self._tier3_short_form_workflow(assessment, all_papers)
            
        except Exception as e:
            if self._tier3_error_must_propagate(e):
                raise
            logger.error(f"Tier 3 resume short form error: {e}")
            await final_answer_memory.set_active(False)
            return False
    
    async def _resume_tier3_long_form(self, tier3_state) -> bool:
        """
        Resume Tier 3 long form workflow.
        Resume from the last completed chapter.
        """
        try:
            # Get saved state with validation
            assessment = tier3_state.certainty_assessment
            volume_org = tier3_state.volume_organization
            completed_chapters = tier3_state.completed_chapters or []
            
            if assessment is None:
                logger.error("Tier 3 resume: No certainty assessment, restarting")
                return await self._tier3_final_answer_workflow()
            
            # Validate assessment has required fields
            if not hasattr(assessment, 'certainty_level') or not assessment.certainty_level:
                logger.error("Tier 3 resume: Certainty assessment incomplete (missing certainty_level), restarting")
                return await self._tier3_final_answer_workflow()
            
            # Validate format is long_form (sanity check)
            if tier3_state.answer_format and tier3_state.answer_format != "long_form":
                logger.error(f"Tier 3 resume: Format mismatch - expected long_form, got {tier3_state.answer_format}")
                return await self._tier3_final_answer_workflow()
            
            # Get all papers
            all_papers = await autonomous_rag_manager.get_all_papers_summary()
            if not all_papers:
                logger.error("Tier 3 resume: No papers available")
                await final_answer_memory.set_active(False)
                return False
            
            # Check if volume was organized
            if volume_org is None:
                # Volume not organized - restart long form from beginning
                logger.info("Tier 3 resume: Volume not organized, restarting long form workflow")
                return await self._tier3_long_form_workflow(assessment, all_papers)
            
            # Validate volume organization has required fields
            if not hasattr(volume_org, 'volume_title') or not volume_org.volume_title:
                logger.error("Tier 3 resume: Volume organization incomplete (missing title), restarting long form")
                return await self._tier3_long_form_workflow(assessment, all_papers)
            
            if not hasattr(volume_org, 'chapters') or not volume_org.chapters:
                logger.error("Tier 3 resume: Volume organization incomplete (no chapters), restarting long form")
                return await self._tier3_long_form_workflow(assessment, all_papers)
            
            await final_answer_memory.set_status("phase3b_long_form")
            
            await self._broadcast("tier3_phase_changed", {
                "phase": "long_form_organization",
                "description": f"Resuming long form volume (chapters completed: {len(completed_chapters)})"
            })
            
            logger.info(f"Tier 3 resume: Volume '{volume_org.volume_title}' with "
                       f"{len(completed_chapters)} chapters already complete")
            
            # Get chapters that still need to be written
            chapters_to_write = self._volume_organizer.get_writing_order(volume_org)
            remaining_chapters = [
                ch for ch in chapters_to_write 
                if ch.order not in completed_chapters
            ]
            
            if not remaining_chapters:
                # All chapters complete - just assemble the volume
                logger.info("Tier 3 resume: All chapters complete, assembling volume")
                await final_answer_memory.assemble_final_volume()
                
                await self._broadcast("tier3_long_form_complete", {
                    "title": volume_org.volume_title,
                    "total_chapters": len(volume_org.chapters),
                    "resumed": True
                })
                
                await self._broadcast("tier3_complete", {
                    "format": "long_form",
                    "title": volume_org.volume_title
                })
                
                logger.info(f"Tier 3 LONG FORM RESUMED AND COMPLETE: {volume_org.volume_title}")
                return True
            
            logger.info(f"Tier 3 resume: {len(remaining_chapters)} chapters remaining")
            
            # Continue writing remaining chapters
            for chapter in remaining_chapters:
                if self._stop_event.is_set():
                    return False
                
                await final_answer_memory.set_current_writing_chapter(chapter.order)
                
                await self._broadcast("tier3_chapter_started", {
                    "chapter_order": chapter.order,
                    "chapter_type": chapter.chapter_type,
                    "title": chapter.title,
                    "resumed": True
                })
                
                success = await self._write_volume_chapter(chapter, volume_org, assessment)
                
                if not success:
                    logger.error(f"Tier 3 resume: Failed to write chapter {chapter.order}: {chapter.title}")
                    return False
                
                await final_answer_memory.update_chapter_status(chapter.order, "complete")
                
                # Save workflow state after each chapter
                await self._save_workflow_state(tier="tier3_final_answer")
                
                await self._broadcast("tier3_chapter_complete", {
                    "chapter_order": chapter.order,
                    "title": chapter.title
                })

            if self._stop_event.is_set():
                return False
            
            # Assemble final volume
            await final_answer_memory.assemble_final_volume()
            
            await self._broadcast("tier3_long_form_complete", {
                "title": volume_org.volume_title,
                "total_chapters": len(volume_org.chapters)
            })
            
            await self._broadcast("tier3_complete", {
                "format": "long_form",
                "title": volume_org.volume_title
            })
            
            logger.info(f"Tier 3 LONG FORM RESUMED AND COMPLETE: {volume_org.volume_title}")
            return True
            
        except Exception as e:
            if self._tier3_error_must_propagate(e):
                raise
            logger.error(f"Tier 3 resume long form error: {e}")
            await final_answer_memory.set_active(False)
            return False
    
    async def _tier3_final_answer_workflow(self) -> bool:
        """
        Complete Tier 3 final answer generation workflow.
        
        Returns:
            True if final answer was successfully generated and system should stop,
            False if more research is needed (no_answer_known) and should continue.
        """
        logger.info("=" * 60)
        logger.info("TIER 3: FINAL ANSWER GENERATION STARTED")
        logger.info("=" * 60)
        
        # Set current tier to Tier 3 for UI/state
        self._state.current_tier = "tier3_final_answer"
        
        # Set phase for API logging
        api_client_manager.set_autonomous_phase("tier3")
        
        # CRITICAL: Mark Tier 3 as active to disable paper redundancy checks
        # This prevents purging papers that are being used in the final volume
        self._tier3_active = True
        
        # Update tracking - use actual library count
        paper_counts = await paper_library.count_papers()
        self._last_tier3_check_at = paper_counts["active"]
        
        # Initialize Tier 3 memory for this session
        await final_answer_memory.set_active(True)
        await final_answer_memory.set_status("phase1_assessment")
        # From here a restart resumes Tier 3, not the work it replaced.
        await self._save_workflow_state(tier="tier3_final_answer")
        
        # Initialize model usage tracking for Tier 3
        # This tracks all models used and their API call counts for author attribution
        await final_answer_memory.initialize_model_tracking(self._user_research_prompt)
        
        # Set up model tracking callback - will be called after each API call
        # Track to BOTH global Tier 3 tracker AND per-paper tracker (if active)
        async def tier3_model_tracking_callback(model_id: str) -> None:
            # Always track to global Tier 3 tracker
            await final_answer_memory.track_model_call(model_id)
            # Also track to per-paper tracker if one is active (for gap/intro/conclusion papers)
            if self._current_paper_tracker:
                self._current_paper_tracker.track_call(model_id)
        
        api_client_manager.set_model_tracking_callback(tier3_model_tracking_callback)
        logger.info("Tier 3: Model tracking enabled (global + per-paper)")
        
        await self._broadcast("tier3_started", {
            "papers_count": self._papers_completed_count
        })
        
        try:
            # Get all papers for assessment
            all_papers = await autonomous_rag_manager.get_all_papers_summary()
            
            if not all_papers:
                logger.warning("Tier 3: No papers available for assessment")
                await final_answer_memory.set_active(False)
                return False
            
            # ============================================================
            # PHASE 1: Certainty Assessment
            # ============================================================
            logger.info("Tier 3 Phase 1: Assessing certainty")
            await final_answer_memory.set_status("phase1_assessment")
            
            await self._broadcast("tier3_phase_changed", {
                "phase": "assessment",
                "description": "Assessing what can be answered with certainty"
            })
            
            assessment = await self._certainty_assessor.assess_certainty(
                user_research_prompt=self._get_effective_user_research_prompt(),
                all_papers=all_papers
            )
            
            if assessment is None:
                if self._stop_event.is_set():
                    # Stopped mid-step: keep Tier 3 state so the next Start resumes it.
                    return False
                logger.error("Tier 3: Certainty assessment failed")
                await final_answer_memory.set_active(False)
                return False
            
            # Check if we should continue research
            if assessment.certainty_level == "no_answer_known":
                logger.info("Tier 3: No answer known yet - continuing research")
                await self._broadcast("tier3_result", {
                    "result": "continue_research",
                    "certainty_level": assessment.certainty_level,
                    "reasoning": assessment.reasoning
                })
                # Return to normal workflow
                self._state.current_tier = "tier1_aggregation"
                await final_answer_memory.set_active(False)
                return False
            
            logger.info(f"Tier 3 certainty level: {assessment.certainty_level}")
            
            # Save workflow state after Phase 1 completion for crash recovery
            await self._save_workflow_state(tier="tier3_final_answer")
            
            # ============================================================
            # PHASE 2: Format Selection
            # ============================================================
            logger.info("Tier 3 Phase 2: Selecting answer format")
            await final_answer_memory.set_status("phase2_format")
            
            await self._broadcast("tier3_phase_changed", {
                "phase": "format_selection",
                "description": "Selecting short form (paper) or long form (volume)"
            })
            
            format_selection = await self._format_selector.select_format(
                user_research_prompt=self._get_effective_user_research_prompt(),
                certainty_assessment=assessment,
                all_papers=all_papers
            )
            
            if format_selection is None:
                if self._stop_event.is_set():
                    # Stopped mid-step: keep Tier 3 state so the next Start resumes it.
                    return False
                logger.error("Tier 3: Format selection failed")
                await final_answer_memory.set_active(False)
                return False
            
            logger.info(f"Tier 3 format selected: {format_selection.answer_format}")
            
            await self._broadcast("tier3_format_selected", {
                "format": format_selection.answer_format,
                "reasoning": format_selection.reasoning
            })
            
            # Save workflow state after Phase 2 completion for crash recovery
            await self._save_workflow_state(tier="tier3_final_answer")
            
            # ============================================================
            # PHASE 3: Answer Construction
            # ============================================================
            if format_selection.answer_format == "short_form":
                # Phase 3A: Short Form - Single Paper
                success = await self._tier3_short_form_workflow(assessment, all_papers)
            else:
                # Phase 3B: Long Form - Volume
                success = await self._tier3_long_form_workflow(assessment, all_papers)
            
            if success:
                await final_answer_memory.set_status("complete")
                # DO NOT set is_active=False - keep state as "complete" so it persists for API access
                # The frontend needs to see the complete state to display the final answer
                return True
            else:
                await self._deactivate_unfinished_tier3()
                return False
            
        except Exception as e:
            if self._tier3_error_must_propagate(e):
                raise
            logger.error(f"Tier 3 workflow error: {e}")
            await final_answer_memory.set_active(False)
            return False
        
        finally:
            # Always clear model tracking callback when Tier 3 ends
            api_client_manager.set_model_tracking_callback(None)
            logger.info("Tier 3: Model tracking disabled")
            
            # Always reset Tier 3 active flag to re-enable redundancy checks
            # (though if Tier 3 succeeded, the system stops anyway)
            self._tier3_active = False
    
    async def _tier3_short_form_workflow(
        self,
        assessment,
        all_papers: List[Dict[str, Any]]
    ) -> bool:
        """
        Tier 3 Short Form workflow - write a single paper answering the user's question.
        """
        logger.info("Tier 3 Phase 3A: Short Form - Writing final answer paper")
        await final_answer_memory.set_status("phase3a_short_form")
        
        await self._broadcast("tier3_phase_changed", {
            "phase": "short_form_writing",
            "description": "Writing final answer as single paper"
        })
        
        try:
            # Step 1: Select reference papers for the final answer
            # Uses the same reference selection as Tier 2, but with ALL papers available
            reference_papers = await self._tier3_reference_selection(all_papers)
            await final_answer_memory.set_short_form_references(reference_papers)
            
            logger.info(f"Tier 3: Selected {len(reference_papers)} reference papers for final answer")
            
            # Save workflow state after reference selection for crash recovery
            await self._save_workflow_state(tier="tier3_final_answer")
            
            # Step 2: Select paper title that directly answers the question
            paper_title = await self._tier3_title_selection(assessment, reference_papers)
            
            if not paper_title:
                logger.error("Tier 3: Failed to select final paper title")
                return False
            
            # Generate paper ID (use special prefix for final answer)
            paper_id = f"FINAL_ANSWER_{await research_metadata.generate_paper_id()}"
            await final_answer_memory.set_short_form_paper_id(paper_id)
            
            logger.info(f"Tier 3: Writing final answer paper: {paper_title}")
            
            # Save workflow state after title selection for crash recovery
            await self._save_workflow_state(tier="tier3_final_answer")
            
            await self._broadcast("tier3_paper_started", {
                "paper_id": paper_id,
                "title": paper_title,
                "is_final_answer": True
            })
            
            # Step 3: Compile the paper using Part 2 infrastructure
            # CRITICAL: We pass reference papers, NOT brainstorm database
            # Tier 3 operates ONLY on Tier 2 papers
            paper_content = await self._compile_tier3_paper(
                paper_id=paper_id,
                paper_title=paper_title,
                reference_paper_ids=reference_papers,
                assessment=assessment
            )
            
            if paper_content is None:
                logger.error("Tier 3: Failed to compile final answer paper")
                return False
            
            # Step 4: Assemble the final paper with author attribution and model credits
            assembled_paper = await final_answer_memory.assemble_short_form_paper(
                paper_content=paper_content,
                paper_title=paper_title
            )
            
            # Step 5: Save the final answer paper
            final_outline = await outline_memory.get_outline()
            
            await self._handle_paper_completion(
                paper_id=paper_id,
                title=paper_title,
                content=assembled_paper,
                outline=final_outline or "[Outline not available]",
                reference_paper_ids=reference_papers,
                is_final_answer=True,
            )
            
            await self._broadcast("tier3_short_form_complete", {
                "paper_id": paper_id,
                "title": paper_title
            })
            
            # Notify frontend that Tier 3 is complete
            await self._broadcast("tier3_complete", {
                "format": "short_form",
                "title": paper_title
            })
            
            logger.info(f"Tier 3 SHORT FORM COMPLETE: {paper_title}")
            return True
            
        except Exception as e:
            if self._tier3_error_must_propagate(e):
                raise
            logger.error(f"Tier 3 short form error: {e}")
            return False
    
    async def _tier3_long_form_workflow(
        self,
        assessment,
        all_papers: List[Dict[str, Any]]
    ) -> bool:
        """
        Tier 3 Long Form workflow - create a volume collection of papers.
        """
        logger.info("Tier 3 Phase 3B: Long Form - Creating volume collection")
        await final_answer_memory.set_status("phase3b_long_form")
        
        await self._broadcast("tier3_phase_changed", {
            "phase": "long_form_organization",
            "description": "Organizing volume structure"
        })
        
        try:
            # Step 1: Organize volume structure
            volume = await self._volume_organizer.organize_volume(
                user_research_prompt=self._get_effective_user_research_prompt(),
                certainty_assessment=assessment,
                all_papers=all_papers
            )
            
            if volume is None:
                logger.error("Tier 3: Failed to organize volume")
                return False
            
            logger.info(f"Tier 3: Volume organized: {volume.volume_title} ({len(volume.chapters)} chapters)")
            
            await self._broadcast("tier3_volume_organized", {
                "title": volume.volume_title,
                "chapters": [ch.model_dump() for ch in volume.chapters]
            })
            
            # Save workflow state after volume organization for crash recovery
            await self._save_workflow_state(tier="tier3_final_answer")
            
            # Step 2: Write chapters in order
            # Order: Gap papers -> Conclusion -> Introduction
            chapters_to_write = self._volume_organizer.get_writing_order(volume)
            
            for chapter in chapters_to_write:
                if self._stop_event.is_set():
                    return False
                
                await final_answer_memory.set_current_writing_chapter(chapter.order)
                
                await self._broadcast("tier3_chapter_started", {
                    "chapter_order": chapter.order,
                    "chapter_type": chapter.chapter_type,
                    "title": chapter.title
                })
                
                success = await self._write_volume_chapter(chapter, volume, assessment)
                
                if not success:
                    logger.error(f"Tier 3: Failed to write chapter {chapter.order}: {chapter.title}")
                    return False
                
                await final_answer_memory.update_chapter_status(chapter.order, "complete")
                
                # Save workflow state after each chapter completion for crash recovery
                await self._save_workflow_state(tier="tier3_final_answer")
                
                await self._broadcast("tier3_chapter_complete", {
                    "chapter_order": chapter.order,
                    "title": chapter.title
                })

            if self._stop_event.is_set():
                return False
            
            # Step 3: Assemble final volume
            await final_answer_memory.assemble_final_volume()
            
            await self._broadcast("tier3_long_form_complete", {
                "title": volume.volume_title,
                "total_chapters": len(volume.chapters)
            })
            
            # Notify frontend that Tier 3 is complete
            await self._broadcast("tier3_complete", {
                "format": "long_form",
                "title": volume.volume_title
            })
            
            logger.info(f"Tier 3 LONG FORM COMPLETE: {volume.volume_title}")
            return True
            
        except Exception as e:
            if self._tier3_error_must_propagate(e):
                raise
            logger.error(f"Tier 3 long form error: {e}")
            return False
    
    async def _tier3_reference_selection(
        self,
        all_papers: List[Dict[str, Any]]
    ) -> List[str]:
        """
        Select reference papers for Tier 3 final answer.
        Directly selects papers without brainstorm context.
        """
        max_reference_papers = system_config.autonomous_tier3_short_form_max_reference_papers

        # For Tier 3, we browse ALL papers and select those most useful for answering
        selected_ids = await self._select_references_or_report(
            user_research_prompt=self._get_effective_user_research_prompt(),
            topic_prompt="[Tier 3 Final Answer - selecting papers to answer the research question]",
            brainstorm_summary="[No brainstorm - Tier 3 operates on completed papers only]",
            available_papers=all_papers,
            mode="initial",  # Fresh selection for Tier 3
            already_selected=[],
            max_total_papers=max_reference_papers,
        )
        
        return selected_ids
    
    async def _tier3_title_selection(
        self,
        assessment,
        reference_papers: List[str]
    ) -> Optional[str]:
        """
        Select a title for the Tier 3 final answer paper.
        The title should directly and transparently answer the user's question.
        Runs paper title exploration first to collect 5 candidate titles.
        """
        # Get reference paper details
        reference_details = await self._get_reference_paper_details(reference_papers)
        
        # Run title exploration phase for Tier 3
        topic_prompt = f"[TIER 3 FINAL ANSWER] Certainty: {assessment.certainty_level}"
        brainstorm_summary = (
            "Defensible Findings and Evidence Status:\n"
            f"{assessment.known_certainties_summary}"
        )
        
        candidate_titles = await self._paper_title_exploration_phase(
            topic_prompt=topic_prompt,
            brainstorm_summary=brainstorm_summary,
            existing_papers=[],
            reference_papers=reference_details
        )
        
        if self._stop_event.is_set():
            return None

        if not candidate_titles.strip():
            logger.warning("Tier 3 title exploration produced no validated candidates; retrying title selection later")
            return None
        
        # Use the existing title selector with special context + candidate titles
        title = await self._title_selector.select_title(
            user_research_prompt=self._get_effective_user_research_prompt(),
            topic_prompt=topic_prompt,
            brainstorm_summary=brainstorm_summary,
            existing_papers_from_brainstorm=[],
            reference_papers=reference_details,
            candidate_titles=candidate_titles,
            stop_event=self._stop_event
        )
        
        return title
    
    async def _compile_tier3_paper(
        self,
        paper_id: str,
        paper_title: str,
        reference_paper_ids: List[str],
        assessment,
        writing_context: str = "",
        generated_chapter_context: str = "",
    ) -> Optional[str]:
        """
        Compile Tier 3 final answer paper.
        CRITICAL: Uses ONLY reference papers, NOT brainstorm databases.
        """
        logger.info(f"Compiling Tier 3 paper: {paper_title}")
        
        # Propagate compiler context/token settings to system_config BEFORE creating CompilerCoordinator.
        # Same as in _compile_paper_from_brainstorm — compiler modules read from system_config at init.
        system_config.compiler_validator_context_window = self._validator_context
        system_config.compiler_validator_max_output_tokens = self._validator_max_tokens
        system_config.compiler_writer_context_window = self._writer_context
        system_config.compiler_writer_max_output_tokens = self._writer_max_tokens
        system_config.compiler_high_param_context_window = self._high_param_context
        system_config.compiler_high_param_max_output_tokens = self._high_param_max_tokens
        system_config.compiler_critique_submitter_context_window = self._critique_submitter_context
        system_config.compiler_critique_submitter_max_tokens = self._critique_submitter_max_tokens
        
        # Initialize compiler for this paper
        self._paper_compiler = CompilerCoordinator()
        self._paper_compiler.solution_path_manager = self.solution_path_manager
        
        try:
            # Clear RAG for fresh Tier 3 compilation
            logger.info("Clearing RAG for Tier 3 paper compilation...")
            await rag_manager.clear_all_documents_async()
            
            # Initialize compiler
            await self._paper_compiler.initialize(
                compiler_prompt=self._build_tier3_compiler_prompt(
                    paper_title=paper_title,
                    findings_summary=assessment.known_certainties_summary,
                    writing_context=writing_context,
                ),
                validator_model=self._validator_model,
                writer_model=self._writer_model,
                high_param_model=self._high_param_model,
                critique_submitter_model=self._critique_submitter_model,
                skip_aggregator_db=True,  # CRITICAL: Don't load any aggregator database
                # Pass OpenRouter provider configs for all compiler roles
                validator_provider=self._validator_provider,
                validator_openrouter_provider=self._validator_openrouter_provider,
                validator_openrouter_reasoning_effort=self._validator_openrouter_reasoning_effort,
                validator_lm_studio_fallback=self._validator_lm_studio_fallback,
                writer_provider=self._writer_provider,
                writer_openrouter_provider=self._writer_openrouter_provider,
                writer_openrouter_reasoning_effort=self._writer_openrouter_reasoning_effort,
                writer_lm_studio_fallback=self._writer_lm_studio_fallback,
                high_param_provider=self._high_param_provider,
                high_param_openrouter_provider=self._high_param_openrouter_provider,
                high_param_openrouter_reasoning_effort=self._high_param_openrouter_reasoning_effort,
                high_param_lm_studio_fallback=self._high_param_lm_studio_fallback,
                critique_submitter_provider=self._critique_submitter_provider,
                critique_submitter_openrouter_provider=self._critique_submitter_openrouter_provider,
                critique_submitter_openrouter_reasoning_effort=self._critique_submitter_openrouter_reasoning_effort,
                critique_submitter_lm_studio_fallback=self._critique_submitter_lm_studio_fallback,
                validator_supercharge_enabled=self._validator_supercharge_enabled,
                validator_supercharge_acceptance_depth=self._validator_supercharge_acceptance_depth,
                validator_temperature=self._validator_temperature,
                validator_max_call_seconds=self._validator_max_call_seconds,
                writer_supercharge_enabled=self._writer_supercharge_enabled,
                writer_supercharge_acceptance_depth=self._writer_supercharge_acceptance_depth,
                writer_temperature=self._writer_temperature,
                writer_max_call_seconds=self._writer_max_call_seconds,
                high_param_supercharge_enabled=self._high_param_supercharge_enabled,
                high_param_supercharge_acceptance_depth=self._high_param_supercharge_acceptance_depth,
                high_param_temperature=self._high_param_temperature,
                high_param_max_call_seconds=self._high_param_max_call_seconds,
                critique_submitter_supercharge_enabled=self._critique_submitter_supercharge_enabled,
                critique_submitter_supercharge_acceptance_depth=self._critique_submitter_supercharge_acceptance_depth,
                critique_submitter_temperature=self._critique_submitter_temperature,
                critique_submitter_max_call_seconds=self._critique_submitter_max_call_seconds,
                proof_context_requesting_run_id=(
                    self._run_id or getattr(session_manager, "session_id", "") or ""
                ),
                allow_mathematical_proofs=self._allow_mathematical_proofs,
                proof_competition=self._proof_competition,
                autonomous_proof_owner=True,
            )
            
            # Set WebSocket broadcaster
            if self._broadcast_callback:
                self._paper_compiler.websocket_broadcaster = self._broadcast
            
            # Enable autonomous mode
            self._paper_compiler.enable_autonomous_mode()
            self._paper_compiler.set_rigor_proof_source(paper_id, paper_title)
            self._paper_compiler._current_reference_paper_ids = list(reference_paper_ids)
            
            # Clear any previous paper/outline
            await self._paper_compiler.clear_paper()
            
            # Load reference papers ONLY (no brainstorm database for Tier 3)
            if reference_paper_ids:
                logger.info(f"Loading {len(reference_paper_ids)} reference papers for Tier 3 compilation")
                for ref_paper_id in reference_paper_ids:
                    # IMPORTANT: Use paper_library.get_paper_path() for session-aware path resolution
                    paper_path = paper_library.get_paper_path(ref_paper_id)
                    if os.path.exists(paper_path):
                        ref_content = await paper_library.get_paper_content(ref_paper_id, strip_proofs=True)
                        if ref_content:
                            await rag_manager.add_text(
                                ref_content,
                                f"tier3_reference_paper_{ref_paper_id}.txt",
                                chunk_sizes=[512],
                                is_permanent=True,
                            )
                            logger.info(f"Tier 3 reference loaded with proof sections stripped: {ref_paper_id}")
                        else:
                            logger.warning(f"Tier 3 reference paper was empty after proof stripping: {ref_paper_id}")

            if generated_chapter_context.strip():
                await rag_manager.add_text(
                    generated_chapter_context,
                    f"tier3_generated_chapter_context_{paper_id}.txt",
                    chunk_sizes=[512],
                    is_permanent=True,
                )
            
            # Start compiler
            await self._paper_compiler.start()
            logger.info(f"Tier 3 compiler started for {paper_id}")
            
            # Monitor for authoritative child completion (same as Tier 2).
            abstract_written = False
            while self._running and not self._stop_event.is_set():
                current_paper = await compiler_paper_memory.get_paper()
                
                if self._child_compiler_confirmed_completion(current_paper):
                    abstract_written = True
                    break
                
                if not self._paper_compiler.is_running:
                    child_fatal_type = getattr(self._paper_compiler, "fatal_error_type", None)
                    child_payload = getattr(self._paper_compiler, "fatal_error_payload", None) or {}
                    if child_fatal_type == "provider_repair_required":
                        self._mark_terminal_stop(
                            reason=str(child_payload.get("reason") or "provider_repair_required"),
                            message=str(
                                child_payload.get("message")
                                or "Research stopped for compiler provider repair."
                            ),
                            payload=child_payload,
                        )
                        self._stop_event.set()
                    elif child_fatal_type == LEAN_WORKSPACE_REPAIR_REQUIRED_REASON:
                        self._mark_lean_workspace_repair_stop(child_payload)
                        self._stop_event.set()
                    elif child_fatal_type == CONTEXT_OVERFLOW_STOP_REASON:
                        logger.error(
                            "Tier 3 compiler stopped for context overflow: %s",
                            getattr(self._paper_compiler, "fatal_error_message", ""),
                        )
                        self._mark_context_overflow_stop(child_payload)
                        self._stop_event.set()
                    break
                
                await asyncio.sleep(3)
            
            await self._paper_compiler.stop()
            
            if not abstract_written:
                logger.error("Tier 3 paper compilation did not complete")
                return None
            
            return await compiler_paper_memory.get_paper()
            
        except Exception as e:
            logger.error(f"Tier 3 paper compilation error: {e}")
            if self._paper_compiler:
                await self._paper_compiler.stop()
            if self._tier3_error_must_propagate(e):
                raise
            return None
    
    async def _write_volume_chapter(
        self,
        chapter,
        volume,
        assessment
    ) -> bool:
        """
        Write a single chapter for the long form volume.
        
        Gap papers, introduction, and conclusion are written using the compiler.
        Existing papers are already complete (just linked).
        """
        if chapter.chapter_type == "existing_paper":
            # Existing paper - already written, just mark complete
            logger.info(f"Chapter {chapter.order} uses existing paper {chapter.paper_id}")
            return True
        
        logger.info(f"Writing chapter {chapter.order}: {chapter.title} ({chapter.chapter_type})")
        
        # Determine context based on chapter type
        if chapter.chapter_type == "introduction":
            context = (
                "Write the INTRODUCTION for this volume. Frame the direct solution, "
                "its dependency structure, and the evidence status of each component "
                "using the available existing-paper chapter references. "
                "Use domain-appropriate rigor and retain mathematical foundations or "
                "formal proofs when relevant."
            )
        elif chapter.chapter_type == "conclusion":
            context = (
                "Write the CONCLUSION for this volume. Synthesize the strongest "
                "defensible direct answer from the available existing-paper chapter "
                "references, distinguishing "
                "demonstrated results from proposals and required validation. Use "
                "domain-appropriate rigor and retain mathematical results when relevant."
            )
        else:
            context = (
                "Write a rigorous direct-solution paper that closes this necessary "
                "proof, design, implementation, evidence, evaluation, validation, "
                f"safety, risk, or other solution gap: {chapter.description}"
            )
        
        # Get reference papers (existing papers in the volume)
        reference_ids = [
            ch.paper_id for ch in volume.chapters 
            if ch.chapter_type == "existing_paper" and ch.paper_id
        ]
        
        # Run title exploration for this chapter
        ref_details = await self._get_reference_paper_details(reference_ids)
        
        candidate_titles = await self._paper_title_exploration_phase(
            topic_prompt=f"[VOLUME CHAPTER: {chapter.chapter_type}] {context}",
            brainstorm_summary=(
                "Defensible Findings and Evidence Status:\n"
                f"{assessment.known_certainties_summary}"
            ),
            existing_papers=[],
            reference_papers=ref_details
        )
        
        if self._stop_event.is_set():
            return False

        if not candidate_titles.strip():
            logger.warning("Volume chapter title exploration produced no validated candidates; retrying chapter later")
            return False
        
        # Select chapter title from candidates
        chapter_title = await self._title_selector.select_title(
            user_research_prompt=self._get_effective_user_research_prompt(),
            topic_prompt=f"[VOLUME CHAPTER: {chapter.chapter_type}] {context}",
            brainstorm_summary=(
                "Defensible Findings and Evidence Status:\n"
                f"{assessment.known_certainties_summary}"
            ),
            existing_papers_from_brainstorm=[],
            reference_papers=ref_details,
            candidate_titles=candidate_titles,
            stop_event=self._stop_event
        )
        
        if chapter_title:
            chapter.title = chapter_title
        else:
            logger.warning(
                "Volume chapter final title selection failed; preserving chapter for retry"
            )
            return False
        
        # Compile the chapter paper
        chapter_paper_id = f"volume_ch{chapter.order:02d}_{chapter.chapter_type}"

        generated_context_parts = []
        for prior_chapter in sorted(volume.chapters, key=lambda item: item.order):
            if prior_chapter.order == chapter.order:
                continue
            if prior_chapter.chapter_type not in {
                "gap_paper",
                "conclusion",
                "introduction",
            }:
                continue
            prior_content = await final_answer_memory.get_chapter_paper(
                prior_chapter.order
            )
            if prior_content.strip():
                generated_context_parts.append(
                    f"GENERATED VOLUME CHAPTER {prior_chapter.order} "
                    f"({prior_chapter.chapter_type}) — {prior_chapter.title}\n"
                    f"{prior_content}"
                )
        generated_chapter_context = "\n\n".join(generated_context_parts)
        
        paper_content = await self._compile_tier3_paper(
            paper_id=chapter_paper_id,
            paper_title=chapter.title,
            reference_paper_ids=reference_ids,
            assessment=assessment,
            writing_context=(
                f"Chapter type: {chapter.chapter_type}. {context} "
                + (
                    f"Organized chapter requirement: {chapter.description}"
                    if chapter.description
                    and chapter.description not in context
                    else ""
                )
            ),
            generated_chapter_context=generated_chapter_context,
        )
        
        if paper_content:
            # Save chapter content
            chapter_outline = await outline_memory.get_outline()
            await final_answer_memory.save_chapter_paper(
                chapter_order=chapter.order,
                content=paper_content,
                outline=chapter_outline or ""
            )
            return True
        
        return False
    
    # ========================================================================
    # CLEAR DATA
    # ========================================================================
    
    async def clear_all_data(self) -> None:
        """Clear all autonomous research data.
        
        Clears brainstorms, papers, metadata, API logs, RAG state, and session data.
        Uses graceful degradation: distinguishes critical vs non-critical failures.
        """
        # Check both internal flag and state object
        if self._running or self._state.is_running:
            raise RuntimeError("Cannot clear data while running")
        if self._proof_pruning_coordinator is not None:
            await self._proof_pruning_coordinator.clear(
                max(1, self._lifecycle_generation + 1)
            )
            self._proof_pruning_coordinator = None
        await research_metadata.clear_proof_pruning_state()
        if self.solution_path_manager is not None:
            from backend.shared.solution_path import solution_path_registry
            await solution_path_registry.clear_manager(self.solution_path_manager)
            self.solution_path_manager = None
        else:
            from backend.shared.solution_path import solution_path_registry
            run_id = getattr(session_manager, "session_id", "") or ""
            if run_id:
                await solution_path_registry.clear_run(
                    Path(system_config.data_dir) / "solution_paths", run_id
                )
        
        import json
        import shutil
        from backend.aggregator.core.queue_manager import queue_manager
        
        # Wait briefly for any pending async file operations to complete
        await asyncio.sleep(0.3)
        
        errors = []
        critical_errors = []  # Track critical errors separately
        successes = []  # Track successful operations
        
        async def safe_rmtree(path: Path, max_retries: int = 5) -> bool:
            """Safely remove directory tree with retries for Windows file locking.

            The removal and its backoff run off the event loop so status,
            health, and WebSocket traffic keep flowing during a large clear.
            """
            for attempt in range(max_retries):
                try:
                    if await asyncio.to_thread(path.exists):
                        await asyncio.to_thread(shutil.rmtree, path)
                    return True
                except PermissionError as e:
                    if attempt < max_retries - 1:
                        # Exponential backoff: 0.5s, 1s, 2s, 4s
                        delay = 0.5 * (2 ** attempt)
                        logger.warning(f"Retry {attempt + 1}/{max_retries} for {path}: {e}")
                        await asyncio.sleep(delay)
                    else:
                        raise
                except Exception as e:
                    logger.error(f"Unexpected error removing {path}: {type(e).__name__}: {e}")
                    raise
            return False
        
        # Step 0: Make existing sessions history-only so completed work stays
        # browsable but durable recovery will not restart it as live work.
        try:
            sessions_dir = Path(system_config.auto_sessions_base_dir)
            cleared_session_count = 0
            session_mark_failures = []
            if sessions_dir.exists():
                for session_dir in sessions_dir.iterdir():
                    if session_dir.is_dir():
                        now = datetime.now().isoformat()
                        metadata_path = session_dir / "session_metadata.json"
                        metadata = {}
                        if metadata_path.exists():
                            try:
                                async with aiofiles.open(metadata_path, 'r', encoding='utf-8') as f:
                                    raw_metadata = await f.read()
                                metadata = json.loads(raw_metadata) if raw_metadata.strip() else {}
                            except Exception as e:
                                logger.warning(f"Could not read session metadata for {session_dir.name}: {e}")

                        metadata.setdefault("session_id", session_dir.name)
                        if not metadata.get("user_prompt") and metadata.get("user_research_prompt"):
                            metadata["user_prompt"] = metadata.get("user_research_prompt")
                        metadata["status"] = "cleared"
                        metadata["resume_disabled"] = True
                        metadata["cleared_at"] = now
                        metadata["last_updated"] = now

                        try:
                            async with aiofiles.open(metadata_path, 'w', encoding='utf-8') as f:
                                await f.write(json.dumps(metadata, indent=2))
                            cleared_session_count += 1
                        except Exception as e:
                            message = f"Could not mark session as cleared for {session_dir.name}: {e}"
                            session_mark_failures.append(message)
                            logger.error(message)

                        stats_path = session_dir / "session_stats.json"
                        if stats_path.exists():
                            try:
                                async with aiofiles.open(stats_path, 'r', encoding='utf-8') as f:
                                    raw_stats = await f.read()
                                stats = json.loads(raw_stats) if raw_stats.strip() else {}
                                stats["current_brainstorm_id"] = None
                                stats["current_paper_id"] = None
                                stats["last_updated"] = now
                                async with aiofiles.open(stats_path, 'w', encoding='utf-8') as f:
                                    await f.write(json.dumps(stats, indent=2))
                            except Exception as e:
                                logger.warning(f"Could not clear active stats for {session_dir.name}: {e}")

                        workflow_state_file = session_dir / "workflow_state.json"
                        if workflow_state_file.exists():
                            try:
                                workflow_state_file.unlink()
                                logger.info(f"Cleared workflow state from session: {session_dir.name}")
                            except Exception as e:
                                # Non-critical: workflow state files are small
                                logger.warning(f"Could not clear workflow state for {session_dir.name}: {e}")

                        try:
                            safe_session_name = validate_single_path_component(
                                session_dir.name, "session ID"
                            )
                            failed_proof_hints_dir = resolve_path_within_root(
                                sessions_dir, safe_session_name, "proofs", "failed"
                            )
                            if failed_proof_hints_dir.exists():
                                await safe_rmtree(failed_proof_hints_dir)
                                logger.info(f"Cleared failed proof retry hints from session: {session_dir.name}")
                        except Exception as e:
                            logger.warning(f"Could not clear failed proof retry hints for {session_dir.name}: {e}")
            if session_mark_failures:
                critical_errors.append(
                    "Failed to mark one or more sessions non-resumable: "
                    + "; ".join(session_mark_failures)
                )
            else:
                successes.append(f"Marked {cleared_session_count} session(s) as history-only")
                logger.info("Marked session histories as non-resumable and cleared workflow states")
        except Exception as e:
            critical_errors.append(f"Failed to mark sessions history-only: {e}")
            logger.error(critical_errors[-1])

        # Step 0b: Reset live path bindings before clearing legacy state.
        # Session files remain as history; current Stage 1/2 views should read
        # from the empty legacy roots until the next Start creates a new session.
        try:
            await session_manager.clear()
            brainstorm_memory.set_session_manager(None)
            paper_library.set_session_manager(None)
            research_metadata.set_session_manager(None)
            final_answer_memory.set_session_manager(None)
            proof_database.set_session_manager(None)
            await proof_database.clear_failed_candidates()
            successes.append("Reset live session path bindings")
            logger.info("Reset live session path bindings after clear")
        except Exception as e:
            errors.append(f"Failed to reset live session path bindings: {e}")
            logger.warning(errors[-1])
        
        # Step 1: Clear brainstorms directory
        try:
            brainstorms_dir = Path(system_config.auto_brainstorms_dir)
            await safe_rmtree(brainstorms_dir)
            brainstorms_dir.mkdir(parents=True, exist_ok=True)
            successes.append("Cleared brainstorms directory")
            logger.info(f"Cleared brainstorms directory: {brainstorms_dir}")
        except Exception as e:
            critical_errors.append(f"Failed to clear brainstorms directory: {e}")
            logger.error(critical_errors[-1])
        
        # Step 2: Clear papers directory
        try:
            papers_dir = Path(system_config.auto_papers_dir)
            await safe_rmtree(papers_dir)
            papers_dir.mkdir(parents=True, exist_ok=True)
            (papers_dir / "archive").mkdir(exist_ok=True)
            successes.append("Cleared papers directory")
            logger.info(f"Cleared papers directory: {papers_dir}")
        except Exception as e:
            critical_errors.append(f"Failed to clear papers directory: {e}")
            logger.error(critical_errors[-1])
        
        # Step 3: Clear metadata and stats files
        try:
            await research_metadata.clear_all()
            successes.append("Cleared research metadata and stats")
            logger.info("Cleared research metadata and stats")
        except Exception as e:
            # Non-critical: metadata can be regenerated
            errors.append(f"Failed to clear research metadata: {e}")
            logger.warning(errors[-1])
        
        # Step 4: Clear topic selection rejections file
        try:
            topic_rejections_path = Path(system_config.auto_research_topic_rejections_file)
            if topic_rejections_path.exists():
                topic_rejections_path.unlink()
            successes.append("Cleared topic rejections")
            logger.info(f"Cleared topic rejections file: {topic_rejections_path}")
        except Exception as e:
            # Non-critical: rejection logs are not essential data
            errors.append(f"Failed to clear topic rejections file: {e}")
            logger.warning(errors[-1])
        
        # Step 5: Clear autonomous rejection logs state (all logs)
        try:
            await autonomous_rejection_logs.clear_all()
            successes.append("Cleared autonomous rejection logs")
            logger.info("Cleared autonomous rejection logs")
        except Exception as e:
            # Non-critical: rejection logs can be regenerated
            errors.append(f"Failed to clear autonomous rejection logs: {e}")
            logger.warning(errors[-1])
        
        # Step 6: Clear autonomous API logs
        try:
            await autonomous_api_logger.clear_logs()
            successes.append("Cleared autonomous API logs")
            logger.info("Cleared autonomous API logs")
        except Exception as e:
            # Non-critical: API logs can be regenerated
            errors.append(f"Failed to clear autonomous API logs: {e}")
            logger.warning(errors[-1])
        
        # Step 7: Clear RAG state (removes indexed brainstorm/paper content)
        try:
            # Wait a moment for any pending RAG operations to complete
            await asyncio.sleep(0.5)
            
            await autonomous_rag_manager.reset()
            await rag_manager.clear_all_documents_async()
            successes.append("Cleared RAG state")
            logger.info("Cleared RAG state (ChromaDB collections)")
        except Exception as e:
            # Critical: RAG state affects future operations
            critical_errors.append(f"Failed to clear RAG state: {e}")
            logger.error(critical_errors[-1])

        # Step 7b: Clear any queued submissions left by cancelled child aggregators.
        try:
            await queue_manager.clear()
            successes.append("Cleared pending submission queue")
            logger.info("Cleared pending submission queue")
        except Exception as e:
            errors.append(f"Failed to clear pending submission queue: {e}")
            logger.warning(errors[-1])
        
        # Step 8: Reset internal state
        self._current_topic_id = None
        self._current_paper_id = None
        self._current_paper_title = None
        self._current_reference_papers = []
        self._current_reference_brainstorms = []
        self._acceptance_count = 0
        self._solution_path_acceptance_count = 0
        self._rejection_count = 0
        self._cleanup_removals = 0
        self._consecutive_rejections = 0
        self._exhaustion_signals = 0
        self._papers_completed_count = 0
        self._last_redundancy_check_at = 0
        self._last_completion_review_at = 0
        self._manual_paper_writing_triggered = False
        self._brainstorm_hard_limit_triggered = False
        self._tier3_forced = False
        self._force_tier3_after_paper = False
        self._force_tier3_immediate = False
        self._tier3_active = False
        self._last_tier3_check_at = 0
        self._brainstorm_paper_count = 0
        self._current_brainstorm_paper_ids = []
        self._last_completed_paper_id = None
        
        # Step 9: Reset state object
        self._state = AutonomousResearchState()
        self._terminal_event = None
        self._run_id = ""
        self._lifecycle_generation = 0
        
        # Report results with graceful degradation
        success_count = len(successes)
        error_count = len(errors)
        critical_count = len(critical_errors)
        
        if critical_count > 0:
            # Critical errors prevent full clear
            error_msg = "; ".join(critical_errors)
            logger.error(f"CRITICAL ERRORS during clear ({critical_count} critical, {error_count} non-critical): {error_msg}")
            raise RuntimeError(f"Failed to clear critical data: {error_msg}")
        
        if error_count > 0:
            # Non-critical errors: partial success
            error_msg = "; ".join(errors)
            logger.warning(f"Clear completed with {success_count} successes, {error_count} non-critical warnings: {error_msg}")
            # Don't raise - this is still a success
        
        logger.info(f"Autonomous research data cleared successfully ({success_count} operations completed, {error_count} non-critical warnings)")
    
    # ==================== WORKFLOW TRACKING METHODS ====================
    
    async def refresh_workflow_predictions(self) -> None:
        """Refresh workflow task predictions based on actual agent state."""
        try:
            from backend.shared.boost_manager import boost_manager
            
            tier = self._state.current_tier or "idle"
            tasks = []
            
            if tier == "tier1_aggregation" and self._brainstorm_aggregator:
                # Get tasks from the managed aggregator coordinator
                await self._brainstorm_aggregator.refresh_workflow_predictions()
                tasks = list(self._brainstorm_aggregator.workflow_tasks)
                
            elif tier == "tier2_paper_writing" and self._paper_compiler:
                # Get tasks from the managed compiler coordinator
                await self._paper_compiler.refresh_workflow_predictions()
                tasks = list(self._paper_compiler.workflow_tasks)
                
            else:
                # Topic selection phase (exploration uses aggregator with its own predictions)
                ts_seq = self._topic_selector.task_sequence if self._topic_selector else 0
                tv_seq = self._topic_validator.task_sequence if self._topic_validator else 0
                
                # 20 slots: topic selection (submit/validate pairs)
                for i in range(20):
                    if i % 2 == 0:
                        task_id = f"agg_sub1_{ts_seq:03d}"
                        role = "Topic Selector"
                        mode = "Topic Selection"
                        ts_seq += 1
                    else:
                        task_id = f"agg_val_{tv_seq:03d}"
                        role = "Topic Validator"
                        mode = "Topic Validation"
                        tv_seq += 1
                    
                    tasks.append(WorkflowTask(
                        task_id=task_id,
                        sequence_number=i + 1,
                        role=role,
                        mode=mode,
                        provider="lm_studio",
                        using_boost=boost_manager.should_use_boost(task_id)
                    ))
            
            self.workflow_tasks = tasks
            
            # Broadcast update
            await self._broadcast("workflow_updated", {
                "tasks": [task.dict() for task in self.workflow_tasks],
                "mode": "autonomous"
            })
            
            logger.debug(f"Refreshed autonomous workflow predictions: {len(self.workflow_tasks)} tasks, tier={tier}")
            
        except Exception as e:
            logger.error(f"Failed to refresh workflow predictions: {e}")
            self.workflow_tasks = []
    
    async def get_next_task(self) -> Optional['WorkflowTask']:
        """Get the next uncompleted task from workflow queue."""
        for task in self.workflow_tasks:
            if not task.completed:
                return task
        return None
    
    async def mark_task_completed(self, task_id: str) -> None:
        """Mark a task as completed."""
        self.completed_task_ids.add(task_id)
        
        # Update task in workflow_tasks
        for task in self.workflow_tasks:
            if task.task_id == task_id:
                task.completed = True
                break
        
        self.current_task_sequence += 1
        
        # Broadcast completion
        await self._broadcast("task_completed", {
            "task_id": task_id,
            "sequence": self.current_task_sequence
        })
        
        # Refresh predictions after each completion to keep workflow panel updated
        await self.refresh_workflow_predictions()
    
    async def mark_task_started(self, task_id: str) -> None:
        """Mark a task as actively running."""
        self.current_task_id = task_id
        
        # Update active status in workflow_tasks
        for task in self.workflow_tasks:
            task.active = (task.task_id == task_id)
        
        # Broadcast start
        await self._broadcast("task_started", {
            "task_id": task_id
        })
    
    def _handle_task_event(self, event_type: str, task_id: str) -> None:
        """
        Handle task events from agents (callback pattern).
        Called synchronously by agents; schedules async work on event loop.
        """
        if event_type == "started":
            # Schedule async task start on event loop
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    asyncio.create_task(self.mark_task_started(task_id))
                else:
                    loop.run_until_complete(self.mark_task_started(task_id))
            except Exception as e:
                logger.debug(f"Could not mark task started: {e}")
        elif event_type == "completed":
            # Schedule async task completion on event loop
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    asyncio.create_task(self.mark_task_completed(task_id))
                else:
                    loop.run_until_complete(self.mark_task_completed(task_id))
            except Exception as e:
                logger.debug(f"Could not mark task completed: {e}")
    
    # ==================== END WORKFLOW TRACKING ====================
    
    async def _is_paper_saved(self, paper_id: str) -> bool:
        """Check if paper is already saved in library."""
        try:
            metadata = await paper_library.get_metadata(paper_id)
            return metadata is not None
        except Exception as exc:
            logger.debug("Unable to check whether paper %s is saved: %s", paper_id, exc)
            return False


# Global instance
autonomous_coordinator = AutonomousCoordinator()

